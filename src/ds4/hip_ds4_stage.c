/* DS4 discrete-GPU double-buffered VRAM expert staging ring (ds4_impl.h):
   stages pinned HostSlots experts into two 96 MiB VRAM slabs on a non-blocking H2D copy stream overlapped with
   compacted mm_x16_rows + mm_group_runs + ops_swiglu_x16_rows on the compute stream (0-ULP identical to direct). */
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/mem/moe_stage.h"

static inline uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static int cmp_u64_stage(const void *a, const void *b)
{
  const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

static inline uint64_t tab_need_bytes(uint64_t ne, uint64_t slots)
{
  const uint64_t room = ne ? ne : 1ull;
  return 3ull * room * sizeof(void *) + 5ull * room * 4ull + 2ull * (slots ? slots : 1ull) * 4ull + 16ull * 16ull;
}

bool ds4_stage_ring_create(Ds4StageRing *r, OsmosLedger *ledger, const PoolUnit *units, uint32_t layer_lo,
                           uint32_t layer_hi, uint32_t E, uint32_t max_entries_hint, char err[OSMOS_ERR])
{
  if (!r)
    return false;
  memset(r, 0, sizeof *r);
  if (!ledger || !units || layer_lo >= layer_hi || !E || !ledger_is_discrete(ledger))
    return true; /* gracefully inactive on APUs / empty ranges */

  uint64_t max_ex = 0;
  for (uint32_t l = layer_lo; l < layer_hi; l++)
    for (uint32_t e = 0; e < E; e++)
    {
      const PoolUnit *u = &units[(size_t)l * E + e];
      if (u->n_parts < 3)
        continue;
      const uint64_t p0 = u->part[0].bytes, p1 = u->part[1].bytes, p2 = u->part[2].bytes;
      if (p0 > (UINT64_MAX >> 3) || p1 > (UINT64_MAX >> 3) || p2 > (UINT64_MAX >> 3))
        return true; /* impossibly huge expert: leave gracefully inactive */
      const uint64_t tot = align256(p0) + align256(p1) + align256(p2);
      if (tot > max_ex)
        max_ex = tot;
    }
  if (!max_ex)
    return true;

  const uint64_t max_ent = max_entries_hint ? (uint64_t)max_entries_hint : 64ull;
  const uint64_t max_slots = max_ent * MM_MAX_TOKENS;
  const uint64_t tab_cap = align256(tab_need_bytes(max_ent, max_slots));
  const uint64_t avail = ledger_vram_left_settled(ledger);
  const uint64_t ram_avail = ledger_ram_left_settled(ledger);
  const uint64_t reserve = DS4_STAGE_VRAM_KEEP + 2ull * tab_cap;
  if (avail <= reserve || (avail - reserve) / 2ull < max_ex || ram_avail < 2ull * tab_cap + DS4_STAGE_RAM_KEEP)
    return true; /* tight VRAM or host RAM: gracefully inactive, 0 leaks */

  uint64_t sb = (avail - reserve) / 2ull;
  if (sb > DS4_STAGE_SLAB_MAX)
    sb = DS4_STAGE_SLAB_MAX;
  sb &= ~255ull;
  if (sb < max_ex)
    sb = max_ex;

  r->ledger = ledger;
  r->max_expert_bytes = max_ex;
  r->tab_cap = tab_cap;
  for (int s = 0; s < 2; s++)
  {
    if (ledger_malloc(ledger, (void **)&r->slab[s], sb) != hipSuccess ||
        ledger_malloc(ledger, (void **)&r->tab_d[s], tab_cap) != hipSuccess ||
        ledger_host_malloc(ledger, (void **)&r->tab_h[s], tab_cap, hipHostMallocPortable) != hipSuccess)
    {
      (void)hipGetLastError();
      ds4_stage_ring_destroy(r);
      return true; /* optional accelerator: degrade cleanly without aborting model load */
    }
  }
  if (hipStreamCreateWithFlags(&r->copy_st, hipStreamNonBlocking) != hipSuccess ||
      hipEventCreateWithFlags(&r->copied[0], hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&r->copied[1], hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&r->used[0], hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&r->used[1], hipEventDisableTiming) != hipSuccess)
  {
    ds4_stage_ring_destroy(r);
    return osmos_fail(err, "ds4 stage ring: stream/event creation failed");
  }
  r->slab_bytes = sb;
  return true;
}

void ds4_stage_ring_destroy(Ds4StageRing *r)
{
  if (!r)
    return;
  if (r->copy_st)
    (void)hipStreamSynchronize(r->copy_st);
  if (r->armed[0] || r->armed[1])
    (void)hipStreamSynchronize(NULL);
  for (int s = 0; s < 2; s++)
  {
    if (r->copied[s])
      (void)hipEventDestroy(r->copied[s]);
    if (r->used[s])
      (void)hipEventDestroy(r->used[s]);
  }
  if (r->copy_st)
    (void)hipStreamDestroy(r->copy_st);
  if (r->ledger)
  {
    for (int s = 0; s < 2; s++)
    {
      if (r->slab[s])
        (void)ledger_free(r->ledger, r->slab[s]);
      if (r->tab_d[s])
        (void)ledger_free(r->ledger, r->tab_d[s]);
      if (r->tab_h[s])
        (void)ledger_host_free(r->ledger, r->tab_h[s]);
    }
  }
  memset(r, 0, sizeof *r);
}

bool ds4_stage_ring_run(Ds4StageRing *r, const Ds4StageJob *job, const uint32_t *exp_idx, const void *const *wg,
                        const void *const *wu, const void *const *wd, uint32_t n_exp, bool stage_h2d,
                        uint32_t *cur_slot, char err[OSMOS_ERR])
{
  if (!n_exp)
    return true;
  if (!r || !job || !exp_idx || !wg || !wu || !wd || !r->tab_cap)
    return osmos_fail(err, "ds4 stage ring: invalid arguments");

  const uint64_t ga_b = align256(job->g_bytes), ua_b = align256(job->u_bytes), da_b = align256(job->d_bytes);
  const uint64_t ex_b = ga_b + ua_b + da_b;
  if (stage_h2d && (!r->slab_bytes || !ex_b || ex_b > r->slab_bytes))
    return osmos_fail(err, "ds4 stage ring: expert size exceeds slab capacity");

  const uint32_t D = job->D, FF = job->FF;
  uint32_t *const slot_p = cur_slot ? cur_slot : &r->cur_slot;
  enum { MAX_SUB_ENT = OPS_MAX_EXPERTS + FWD_MAX_STEP * OPS_MAX_TOPK / MM_MAX_TOKENS };
  uint64_t key[MAX_SUB_ENT];
  uint32_t local_slot0[OPS_MAX_EXPERTS];
  const void *dev_g[OPS_MAX_EXPERTS], *dev_u[OPS_MAX_EXPERTS], *dev_d[OPS_MAX_EXPERTS];

  uint32_t i0 = 0;
  while (i0 < n_exp)
  {
    uint32_t i1 = i0, sub_ne = 0, sub_slots = 0;
    uint64_t slab_used = 0;
    while (i1 < n_exp && (i1 - i0) < OPS_MAX_EXPERTS)
    {
      const uint32_t j = exp_idx[i1];
      const uint32_t cj = (uint32_t)job->cnt[j];
      const uint32_t ej = (cj + MM_MAX_TOKENS - 1u) / MM_MAX_TOKENS;
      const uint32_t sj = (cj + MM_TILE - 1u) / MM_TILE * MM_TILE;
      if (stage_h2d && slab_used + ex_b > r->slab_bytes)
        break;
      if (sub_ne + ej > MAX_SUB_ENT || tab_need_bytes((uint64_t)sub_ne + ej, (uint64_t)sub_slots + sj) > r->tab_cap)
        break;
      slab_used += ex_b;
      sub_ne += ej;
      sub_slots += sj;
      i1++;
    }
    if (i1 == i0)
      return osmos_fail(err, "ds4 stage ring: single expert exceeds descriptor capacity");

    const uint32_t sub_n = i1 - i0;
    const uint32_t s = (*slot_p) & 1u;
    /* Synchronize only the slot being reused (2 slabs ago): slab s^1 stays fully in flight on GPU/DMA,
       guaranteeing zero race on both tab_h[s] and slab[s] while saturating PCIe H2D overlap. */
    if (r->armed[s] && hipEventSynchronize(r->used[s]) != hipSuccess)
      return osmos_fail(err, "ds4 stage ring: event sync failed");

    if (stage_h2d)
    {
      uint64_t off = 0;
      for (uint32_t k = 0; k < sub_n; k++)
      {
        uint8_t *dg = r->slab[s] + off;
        uint8_t *du = dg + ga_b;
        uint8_t *dd = du + ua_b;
        off += ex_b;
        if (hipMemcpyAsync(dg, wg[i0 + k], (size_t)job->g_bytes, hipMemcpyHostToDevice, r->copy_st) != hipSuccess ||
            hipMemcpyAsync(du, wu[i0 + k], (size_t)job->u_bytes, hipMemcpyHostToDevice, r->copy_st) != hipSuccess ||
            hipMemcpyAsync(dd, wd[i0 + k], (size_t)job->d_bytes, hipMemcpyHostToDevice, r->copy_st) != hipSuccess)
          return osmos_fail(err, "ds4 stage ring: H2D async copy failed");
        dev_g[k] = dg, dev_u[k] = du, dev_d[k] = dd;
      }
      if (hipEventRecord(r->copied[s], r->copy_st) != hipSuccess)
        return osmos_fail(err, "ds4 stage ring: copy event record failed");
    }
    else
    {
      for (uint32_t k = 0; k < sub_n; k++)
        dev_g[k] = wg[i0 + k], dev_u[k] = wu[i0 + k], dev_d[k] = wd[i0 + k];
    }

    MoeStage c = {r->tab_h[s], r->tab_d[s], 0, r->tab_cap};
    const void **tab, **dtab;
    int32_t *cnt, *dcnt, *gidx, *dgidx, *hidx, *dhidx;
    uint32_t *xg, *yg, *xd, *yd, *dxg, *dyg, *dxd, *dyd;
    tab = moe_stage_carve(&c, 3ull * sub_ne * sizeof *tab, (void **)&dtab);
    cnt = moe_stage_carve(&c, (uint64_t)sub_ne * 4ull, (void **)&dcnt);
    gidx = moe_stage_carve(&c, (uint64_t)sub_slots * 4ull, (void **)&dgidx);
    hidx = moe_stage_carve(&c, (uint64_t)sub_slots * 4ull, (void **)&dhidx);
    xg = moe_stage_carve(&c, (uint64_t)sub_ne * 4ull, (void **)&dxg);
    yg = moe_stage_carve(&c, (uint64_t)sub_ne * 4ull, (void **)&dyg);
    xd = moe_stage_carve(&c, (uint64_t)sub_ne * 4ull, (void **)&dxd);
    yd = moe_stage_carve(&c, (uint64_t)sub_ne * 4ull, (void **)&dyd);
    if (!tab || !cnt || !gidx || !hidx || !xg || !yg || !xd || !yd)
      return osmos_fail(err, "ds4 stage ring: descriptor buffer overflowed");

    uint32_t cur_sl = 0, np = 0;
    for (uint32_t k = 0; k < sub_n; k++)
    {
      const uint32_t j = exp_idx[i0 + k];
      const uint32_t cj = (uint32_t)job->cnt[j];
      const uint32_t sj = (cj + MM_TILE - 1u) / MM_TILE * MM_TILE;
      local_slot0[k] = cur_sl;
      memcpy(gidx + cur_sl, job->gidx + job->slot0[j], (size_t)sj * sizeof(int32_t));
      memcpy(hidx + cur_sl, job->hidx + job->slot0[j], (size_t)sj * sizeof(int32_t));
      cur_sl += sj;
      for (uint32_t q = 0; q * MM_MAX_TOKENS < cj; q++)
      {
        const uint32_t left = cj - q * MM_MAX_TOKENS;
        const uint32_t pc = left < MM_MAX_TOKENS ? left : MM_MAX_TOKENS;
        key[np++] = ((uint64_t)pc << 40) | ((uint64_t)k << 16) | q;
      }
    }
    qsort(key, np, sizeof *key, cmp_u64_stage);
    for (uint32_t p = 0; p < np; p++)
    {
      const uint32_t k = (uint32_t)((key[p] >> 16) & 0xFFFFFFu);
      const uint32_t q = (uint32_t)(key[p] & 0xFFFFu);
      const uint32_t j = exp_idx[i0 + k];
      const uint32_t off_p = q * MM_MAX_TOKENS;
      const uint32_t s0 = local_slot0[k] + off_p;
      const uint32_t r0 = job->base[j] + off_p;
      tab[p] = dev_g[k], tab[np + p] = dev_u[k], tab[2u * np + p] = dev_d[k];
      cnt[p] = (int32_t)(key[p] >> 40);
      xg[p] = s0 * D, yg[p] = r0 * FF, xd[p] = s0 * FF, yd[p] = r0 * D;
    }

    const bool ok =
        (!stage_h2d || hipStreamWaitEvent(NULL, r->copied[s], 0) == hipSuccess) &&
        hipMemcpyAsync(r->tab_d[s], r->tab_h[s], (size_t)c.used, hipMemcpyHostToDevice, NULL) == hipSuccess &&
        mm_x16_rows(job->xf, D, dgidx, sub_slots, D, job->xe16, job->ovf, NULL) &&
        mm_group_runs(job->q_gate, dtab, cnt, dcnt, np, FF, D, job->xe16, dxg, job->ga, dyg, FF, NULL) &&
        mm_group_runs(job->q_up, dtab + np, cnt, dcnt, np, FF, D, job->xe16, dxg, job->upr, dyg, FF, NULL) &&
        ops_swiglu_x16_rows(job->ga, job->upr, FF, job->clamp, job->rwp, dhidx, sub_slots, job->xe16, job->ovf, NULL) &&
        mm_group_runs(job->q_down, dtab + 2u * np, cnt, dcnt, np, D, FF, job->xe16, dxd, job->ye, dyd, D, NULL) &&
        hipEventRecord(r->used[s], NULL) == hipSuccess;
    if (!ok)
      return osmos_fail(err, "ds4 stage ring: GPU compute launch failed");
    r->armed[s] = true;
    (*slot_p)++;
    i0 = i1;
  }
  return true;
}

static inline uint64_t lane_tab_need_bytes(uint64_t ne, uint64_t n_ptrs)
{
  const uint64_t room = ne ? ne : 1ull;
  return n_ptrs * room * sizeof(void *) + 2ull * room * 4ull + 8ull * 16ull;
}

bool ds4_stage_ring_lane(Ds4StageRing *r, const Ds4StageLaneJob *job, Ds4StageLaneMode mode, const void *const *wg,
                         const void *const *wu, const void *const *wd, const int32_t *cnt, const int32_t *xrow,
                         uint32_t n_ent, char err[OSMOS_ERR])
{
  if (!n_ent)
    return true;
  if (!r || !job || !cnt || !xrow || !r->slab_bytes || !r->tab_cap)
    return osmos_fail(err, "ds4 stage lane: invalid arguments");
  const bool need_gu = (mode == DS4_STAGE_LANE_GU || mode == DS4_STAGE_LANE_FULL);
  const bool need_dn = (mode == DS4_STAGE_LANE_DN || mode == DS4_STAGE_LANE_FULL);
  if ((!need_gu && !need_dn) || (need_gu && (!wg || !wu)) || (need_dn && !wd))
    return osmos_fail(err, "ds4 stage lane: missing weight table for mode");

  const uint64_t ga_b = need_gu ? align256(job->g_bytes) : 0ull;
  const uint64_t ua_b = need_gu ? align256(job->u_bytes) : 0ull;
  const uint64_t da_b = need_dn ? align256(job->d_bytes) : 0ull;
  const uint64_t ex_b = ga_b + ua_b + da_b;
  const uint32_t n_ptrs = (need_gu ? 2u : 0u) + (need_dn ? 1u : 0u);
  if (!ex_b || ex_b > r->slab_bytes)
    return osmos_fail(err, "ds4 stage lane: expert size exceeds slab capacity");

  const void *dev_g[LANE_PAIRS], *dev_u[LANE_PAIRS], *dev_d[LANE_PAIRS];
  /* Stream <= 1-2 experts per slab during decode so copy_st H2D of slab s^1 overlaps compute of slab s instead of
     serializing all decode experts into one giant slab before launching q8_experts. */
  const uint64_t slab_lim = (n_ent >= 2u && r->slab_bytes >= 2ull * ex_b)
                                ? ((n_ent <= 4u ? 1ull : 2ull) * ex_b)
                                : r->slab_bytes;
  uint32_t i0 = 0;
  while (i0 < n_ent)
  {
    uint32_t i1 = i0;
    uint64_t slab_used = 0;
    while (i1 < n_ent && (i1 - i0) < LANE_PAIRS)
    {
      const bool dup = i1 > i0 && (!need_gu || (wg[i1] == wg[i1 - 1] && wu[i1] == wu[i1 - 1])) &&
                       (!need_dn || wd[i1] == wd[i1 - 1]);
      const uint64_t add_b = dup ? 0ull : ex_b;
      if (slab_used > 0 && slab_used + add_b > slab_lim)
        break;
      if (slab_used + add_b > r->slab_bytes)
        break;
      if (lane_tab_need_bytes((uint64_t)(i1 - i0 + 1u), n_ptrs) > r->tab_cap)
        break;
      slab_used += add_b;
      i1++;
    }
    if (i1 == i0)
      return osmos_fail(err, "ds4 stage lane: single entry exceeds descriptor capacity");

    const uint32_t sub_n = i1 - i0;
    const uint32_t s = r->cur_slot & 1u;
    if (r->armed[s] && hipEventSynchronize(r->used[s]) != hipSuccess)
      return osmos_fail(err, "ds4 stage lane: event sync failed");

    uint64_t off = 0;
    bool copy_ok = true;
    for (uint32_t k = 0; copy_ok && k < sub_n; k++)
    {
      const uint32_t idx = i0 + k;
      const bool dup = k > 0 && (!need_gu || (wg[idx] == wg[idx - 1] && wu[idx] == wu[idx - 1])) &&
                       (!need_dn || wd[idx] == wd[idx - 1]);
      if (dup)
      {
        dev_g[k] = dev_g[k - 1], dev_u[k] = dev_u[k - 1], dev_d[k] = dev_d[k - 1];
        continue;
      }
      uint8_t *base = r->slab[s] + off;
      off += ex_b;
      if (need_gu)
      {
        uint8_t *dg = base;
        uint8_t *du = dg + ga_b;
        copy_ok = hipMemcpyAsync(dg, wg[idx], (size_t)job->g_bytes, hipMemcpyHostToDevice, r->copy_st) == hipSuccess &&
                  hipMemcpyAsync(du, wu[idx], (size_t)job->u_bytes, hipMemcpyHostToDevice, r->copy_st) == hipSuccess;
        dev_g[k] = dg, dev_u[k] = du;
        base = du + ua_b;
      }
      if (copy_ok && need_dn)
      {
        uint8_t *dd = base;
        copy_ok = hipMemcpyAsync(dd, wd[idx], (size_t)job->d_bytes, hipMemcpyHostToDevice, r->copy_st) == hipSuccess;
        dev_d[k] = dd;
      }
    }
    if (!copy_ok || hipEventRecord(r->copied[s], r->copy_st) != hipSuccess)
    {
      (void)hipStreamSynchronize(r->copy_st);
      return osmos_fail(err, "ds4 stage lane: H2D async copy failed");
    }

    MoeStage c = {r->tab_h[s], r->tab_d[s], 0, r->tab_cap};
    const void **tab, **dtab;
    int32_t *hcnt, *dcnt, *hxrow, *dxrow;
    tab = moe_stage_carve(&c, (uint64_t)n_ptrs * sub_n * sizeof *tab, (void **)&dtab);
    hcnt = moe_stage_carve(&c, (uint64_t)sub_n * 4ull, (void **)&dcnt);
    hxrow = moe_stage_carve(&c, (uint64_t)sub_n * 4ull, (void **)&dxrow);
    if (!tab || !hcnt || !hxrow)
    {
      (void)hipStreamSynchronize(r->copy_st);
      return osmos_fail(err, "ds4 stage lane: descriptor buffer overflowed");
    }
    uint32_t p_off = 0;
    const void *const *dwg = NULL, *const *dwu = NULL, *const *dwd = NULL;
    if (need_gu)
    {
      memcpy(tab + p_off, dev_g, (size_t)sub_n * sizeof(void *));
      dwg = dtab + p_off;
      p_off += sub_n;
      memcpy(tab + p_off, dev_u, (size_t)sub_n * sizeof(void *));
      dwu = dtab + p_off;
      p_off += sub_n;
    }
    if (need_dn)
    {
      memcpy(tab + p_off, dev_d, (size_t)sub_n * sizeof(void *));
      dwd = dtab + p_off;
    }
    memcpy(hcnt, cnt + i0, (size_t)sub_n * sizeof(int32_t));
    memcpy(hxrow, xrow + i0, (size_t)sub_n * sizeof(int32_t));

    uint32_t max_c = 0;
    for (uint32_t k = 0; k < sub_n; k++)
      if ((uint32_t)cnt[i0 + k] > max_c)
        max_c = (uint32_t)cnt[i0 + k];

    bool ok = hipStreamWaitEvent(NULL, r->copied[s], 0) == hipSuccess &&
              hipMemcpyAsync(r->tab_d[s], r->tab_h[s], (size_t)c.used, hipMemcpyHostToDevice, NULL) == hipSuccess;
    if (ok)
    {
      if (job->q8)
      {
        const Q8Experts e = {.gate_type = job->gate_type,
                             .up_type = job->up_type,
                             .down_type = job->down_type,
                             .wg = dwg,
                             .wu = dwu,
                             .wd = dwd,
                             .cnt = dcnt,
                             .xrow = dxrow,
                             .xin = job->xin,
                             .n = sub_n,
                             .max_cnt = max_c,
                             .h_cnt = cnt + i0,
                             .d = job->D,
                             .ff = job->FF,
                             .xq = job->xq,
                             .xqd = job->xqd,
                             .scale = job->scale,
                             .win = job->win,
                             .lim = job->clamp,
                             .ga = job->ga,
                             .up = job->upr,
                             .h = job->fuse_h ? NULL : job->hh,
                             .h_rows = job->picks,
                             .hq = job->hq,
                             .hqd = job->hqd,
                             .y = job->ye};
        if (mode == DS4_STAGE_LANE_GU)
          ok = q8_experts_gu(&e, NULL);
        else if (mode == DS4_STAGE_LANE_DN)
          ok = q8_experts_dn(&e, NULL);
        else
          ok = q8_experts(&e, NULL);
      }
      else
      {
        for (uint32_t a = 0, z; ok && a < sub_n; a = z)
        {
          for (z = a + 1; z < sub_n && cnt[i0 + z] == cnt[i0 + a];)
            z++;
          const uint32_t cc = (uint32_t)cnt[i0 + a];
          ok = mv_group_tok(job->gate_type, dwg + a, dcnt + a, dxrow + a, z - a, cc, job->FF, job->D, job->lane_x,
                            job->D, job->ga, job->FF, NULL) &&
               mv_group_tok(job->up_type, dwu + a, dcnt + a, dxrow + a, z - a, cc, job->FF, job->D, job->lane_x,
                            job->D, job->upr, job->FF, NULL);
        }
        ok = ok && ops_swiglu_lane(job->ga, job->upr, job->FF, job->clamp, job->lane_w, job->picks, job->hh, NULL);
        for (uint32_t a = 0, z; ok && a < sub_n; a = z)
        {
          for (z = a + 1; z < sub_n && cnt[i0 + z] == cnt[i0 + a];)
            z++;
          ok = mv_group_tok(job->down_type, dwd + a, dcnt + a, dxrow + a, z - a, (uint32_t)cnt[i0 + a], job->D, job->FF,
                            job->hh, job->FF, job->ye, job->D, NULL);
        }
      }
    }
    ok = ok && hipEventRecord(r->used[s], NULL) == hipSuccess;
    if (!ok)
    {
      (void)hipStreamSynchronize(r->copy_st);
      return osmos_fail(err, "ds4 stage lane: GPU compute launch failed");
    }
    r->armed[s] = true;
    r->cur_slot++;
    i0 = i1;
  }
  return true;
}
