/* the hy4 latent MoE (hy4_impl.h's hy4_moe) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>

#include "hy4_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"

static MoeHostScratch host_scratch(Hy4Forward *f)
{
  MoeHostScratch sc = f->moe_sc;
  sc.moe_dev = f->moe_dev, sc.h_ex = f->h_ex;
  return sc;
}

static uint32_t moe_local_slot(const Hy4Forward *f, int l)
{
  return (uint32_t)(l - f->w->geo.n_dense) - f->moe_slot0;
}

static void count_host_picks(Hy4Forward *f, int l, uint32_t nk, uint32_t E)
{
  const uint32_t ml = moe_local_slot(f, l);
  if (!f->picks_all || ml >= f->n_moe_slots || !f->moe_sc.pin_idx)
    return;
  uint64_t *dst = f->picks_all + (size_t)ml * E;
  for (uint32_t i = 0; i < nk; i++)
    if ((uint32_t)f->moe_sc.pin_idx[i] < E)
      dst[(uint32_t)f->moe_sc.pin_idx[i]]++;
}

static bool route(Hy4Forward *f, int l, uint32_t n, uint32_t *entries, uint32_t *slots, MoeReadTab *out)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, true, &rt, NULL))
    return false;
  count_host_picks(f, l, nk, E);
  if (!moe_stage_read(f->ex.mem, f->whole, f->h_tab, moe_local_slot(f, l), E, nk, (uint32_t)g->latent,
                      (uint32_t)g->ff_exp, &rt, &sc, f->st, entries, out, NULL))
    return false;
  *slots = rt.slots;
  return true;
}

static bool mv_experts(const GgufTensor *t, const void *const *w, const int32_t *cnt, const int32_t *xrow,
                       const Hy4Forward *f, uint32_t entries, uint32_t chunk, uint32_t rows, uint32_t cols,
                       const float *x, float *y)
{
  return mv_group_tok(t->type, w, cnt, xrow, entries, chunk, rows, cols, x, cols, y, rows, f->st);
}

static bool decode_tables(Hy4Forward *f, int l, uint32_t n, uint32_t chunk, MoeDecTab *out)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt, NULL))
    return false;
  count_host_picks(f, l, nk, E);
  return moe_stage_decode(f->ex.mem, f->whole, f->h_tab, moe_local_slot(f, l), E, nk, K, chunk, &rt, &sc, f->st, out,
                          NULL);
}

static bool seen_experts(Hy4Forward *f, int l, uint32_t nk, const float *wsel, const int32_t *rows)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t ffe = (uint32_t)g->ff_exp;
  return !f->probe || (ops_swiglu(f->eg_g, f->eg_u, ffe, g->clamp[l], wsel, nk, f->eg_h, f->st) &&
                       hy4_seen(f, "route_idx", l, f->idx, nk, true) &&
                       hy4_seen(f, "route_rows", l, (void *)rows, nk, true) &&
                       hy4_seen(f, "exp_h", l, f->eg_h, (uint64_t)nk * ffe, false));
}

static bool moe_can_prestage(const Hy4Forward *f, uint32_t n, int l)
{
  const Hy4Geometry *g = &f->w->geo;
  if (l < g->n_dense || l < f->layer_lo || l >= f->layer_hi)
    return false;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp;
  const uint32_t ml = moe_local_slot(f, l);
  if (!f->whole || f->w4a4_experts || f->probe || n > f->x16_tokens ||
      L->exp_gate->type != L->exp_up->type || !mm_group_swiglu_ok(L->exp_gate->type, ffe, lat) ||
      (uint64_t)n * K < E || !f->copy_st || !f->ram_batches || f->ram_batch_cnt[ml] == 0u)
    return false;
  Q4xExpertBounds bd;
  q4x_expert_bounds(n * K, E, &bd);
  return bd.entries <= f->stage_entries;
}

static int moe_next_prestage_layer(const Hy4Forward *f, uint32_t n, int from_layer)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp;
  for (int nl = from_layer; nl < f->layer_hi; nl++)
  {
    if (moe_can_prestage(f, n, nl))
      return nl;
    /* Stop priming past an intervening non-fused_gu MoE layer: its fallback writes f->eg_u (== moe_stage_vram[0]). */
    if (nl >= g->n_dense && !f->w4a4_experts)
    {
      const Hy4Layer *L = &f->w->layer[nl];
      if (f->probe || n > f->x16_tokens || L->exp_gate->type != L->exp_up->type ||
          !mm_group_swiglu_ok(L->exp_gate->type, ffe, lat))
        return -1;
    }
  }
  return -1;
}

static void stage_runs_init(Hy4StageRuns *sr, const Q4xExpertBounds *bd, uint32_t batch_exp)
{
  _Static_assert(Q4X_TILE_RUNS == 4, "Hy4StageRuns holds Q4X_TILE_RUNS buckets");
  sr->n_runs = Q4X_TILE_RUNS;
  for (uint32_t r = 0; r < Q4X_TILE_RUNS; r++)
  {
    sr->first[r] = bd->first[r];
    sr->count[r] = bd->count[r];
    /* Runs 0..Q4X_TILE_RUNS-2 hold at most 1 remainder entry per expert; the last run splits hot experts into
       multiple 128-token chunks, so keep bd->count[r] there to never drop split entries. */
    sr->cap[r] = (r + 1u < Q4X_TILE_RUNS && batch_exp < bd->count[r]) ? batch_exp : bd->count[r];
  }
}

void hy4_moe_abort_stage(Hy4Forward *f)
{
  if (!f)
    return;
  if (f->copy_st)
    (void)gpu_stream_drain(f->copy_st);
  f->staged_layer = -1;
  f->staged_slot0 = 0;
}

bool hy4_moe_prime_step(Hy4Forward *f, uint32_t n, bool read)
{
  f->staged_layer = -1;
  f->staged_slot0 = 0;
  if (!read || !f->stage_disjoint || !f->copy_st)
    return true;
  const int l0 = moe_next_prestage_layer(f, n, f->layer_lo);
  if (l0 < 0)
    return true;
  const uint32_t ml = moe_local_slot(f, l0);
  const uint32_t nb = f->ram_batch_cnt[ml];
  const Hy4RamBatch *bs = f->ram_batches + f->ram_batch_off[ml];
  const uint32_t prime = nb < 2u ? nb : 2u;
  if (hipEventRecord((hipEvent_t)f->stage_start_ev, (hipStream_t)f->st) != hipSuccess ||
      hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->stage_start_ev, 0) != hipSuccess)
    return false;
  for (uint32_t bi = 0; bi < prime; bi++)
  {
    if (hipMemcpyAsync(f->moe_stage_vram[bi], (const void *)(uintptr_t)bs[bi].lo,
                       (size_t)(bs[bi].hi - bs[bi].lo), hipMemcpyHostToDevice, (hipStream_t)f->copy_st) !=
            hipSuccess ||
        hipEventRecord((hipEvent_t)f->copy_done_ev[bi], (hipStream_t)f->copy_st) != hipSuccess)
    {
      hy4_moe_abort_stage(f);
      return false;
    }
  }
  f->staged_layer = l0;
  f->staged_slot0 = 0u;
  return true;
}

static bool routed(Hy4Forward *f, int l, uint32_t n, bool read, bool pre_staged, uint32_t base_slot,
                   const float *logit, const float *rin, const int32_t **sidx_out)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp;
  const uint32_t ml = moe_local_slot(f, l);
  uint32_t *picks_slot = f->picks_d ? f->picks_d + (uint64_t)ml * E : NULL;
  if (f->w4a4_experts)
  {
    const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
    const uint32_t max_ent = w4a4_route_max_entries(nk, E, chunk);
    const void *const *tab = f->exp_tab + (uint64_t)ml * 3 * E;
    const W4a4Act x_act = {f->w4_x_q, f->w4_x_sx, lat, f->chunk_tokens};
    const W4a4Act h_act = {f->w4_q, f->w4_sx, ffe, f->chunk_tokens * K};
    double t = f->pf.on > 1 ? osmos_now_s() : 0;
    *sidx_out = f->sidx;
    if (!w4a4_route(f->idx, f->wtok, n, K, E, chunk, tab, NULL, f->w4_gidx, f->sidx, f->wsel, NULL, NULL,
                    f->w4_cnt, f->w4_xrow, f->w4_wptr, f->fault, picks_slot, f->st) ||
        !hy4_part_done(f, 17, &t) || !w4a4_quant_x(rin, lat, n, lat, &x_act, f->st))
      return false;
    const bool gu_ok =
        f->probe ? (w4a4_group(f->w4_wptr, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, ffe, lat, &x_act,
                               f->eg_g, ffe, f->st) &&
                    hy4_part_done(f, 18, &t) &&
                    w4a4_group(f->w4_wptr + max_ent, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, ffe, lat,
                               &x_act, f->eg_u, ffe, f->st) &&
                    hy4_part_done(f, 19, &t) && seen_experts(f, l, nk, f->wsel, f->sidx) &&
                    ops_swiglu(f->eg_g, f->eg_u, ffe, g->clamp[l], f->wsel, nk, f->eg_h, f->st) &&
                    w4a4_quant_x(f->eg_h, ffe, nk, ffe, &h_act, f->st))
                 : (w4a4_group_gate_up_swiglu(f->w4_wptr, f->w4_wptr + max_ent, f->w4_cnt, f->w4_xrow, f->w4_gidx,
                                              max_ent, chunk, ffe, lat, &x_act, g->clamp[l], f->wsel, &h_act, f->st) &&
                    hy4_part_done(f, 18, &t));
    return gu_ok &&
           w4a4_group(f->w4_wptr + 2 * (uint64_t)max_ent, f->w4_cnt, f->w4_xrow, NULL, max_ent, chunk, lat, ffe,
                      &h_act, f->eg_y, lat, f->st) &&
           hy4_part_done(f, 20, &t);
  }
  if (!read)
  {
    const bool use_q8 = f->q8 && q8_enabled() && !(lat % 32) && !(ffe % 32) && q8_takes(L->exp_gate->type) &&
                        q8_takes(L->exp_up->type) && q8_takes(L->exp_down->type);
    const uint32_t chunk = use_q8 ? q8_decode_chunk(n) : (n < MV_MAX_TOKENS ? n : MV_MAX_TOKENS);
    const void *const *tab = f->exp_tab + (uint64_t)ml * 3 * E;
    double t = f->pf.on > 1 ? osmos_now_s() : 0;
    MoeDecTab dt = {(const void **)f->wptr, (const void **)f->wptr + nk, (const void **)f->wptr + 2 * nk,
                    f->gidx, f->sidx, f->cnt, f->xrow, f->wsel, nk};
    const bool fused_route = f->whole && !f->probe;
    const bool tables = fused_route
                            ? route_tok_scored_q8(logit, hy4_fv(f, L->router_bias), n, K, E, g->expert_scale,
                                                  OPS_SCORE_SIGMOID, chunk, tab, nk > ROUTE_MAX_EXPERTS ? f->idx : NULL,
                                                  nk > ROUTE_MAX_EXPERTS ? f->wtok : NULL, f->gidx, f->sidx, f->wsel,
                                                  f->cnt, f->xrow, dt.wg, f->fault, picks_slot, use_q8 ? rin : NULL, lat,
                                                  f->xq, f->xqd, f->st)
                            : f->whole ? route_tok(f->idx, f->wtok, n, K, E, chunk, tab, f->gidx, f->sidx, f->wsel,
                                                   f->cnt, f->xrow, dt.wg, f->fault, f->st)
                                       : decode_tables(f, l, n, chunk, &dt);
    *sidx_out = dt.sidx;
    if (use_q8)
    {
      const bool fused_round = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, lat, ffe, Q8_ACT_LANE);
      const Q8Experts e = {.gate_type = L->exp_gate->type, .up_type = L->exp_up->type, .down_type = L->exp_down->type,
                           .wg = dt.wg, .wu = dt.wu, .wd = dt.wd, .cnt = dt.cnt, .xrow = dt.xrow, .xin = dt.gidx,
                           .n = dt.ne, .max_cnt = chunk, .max_entries = f->whole ? route_tok_max_entries(nk, E, chunk) : 0,
                           .by_count = f->whole, .h_cnt = f->whole ? NULL : f->moe_sc.h_rcnt,
                           .d = lat, .ff = ffe, .x = fused_route ? NULL : rin, .x_rows = n, .xq = f->xq, .xqd = f->xqd,
                           .scale = dt.wsel, .lim = g->clamp[l], .ga = f->eg_g, .up = f->eg_u,
                           .h = fused_round ? NULL : f->eg_h, .h_rows = nk, .hq = f->hq, .hqd = f->hqd, .y = f->eg_y};
      return tables && hy4_part_done(f, 17, &t) && q8_experts(&e, f->st) && hy4_part_done(f, 20, &t);
    }
    return tables &&
           ops_gather_rows(f->xg, rin, dt.gidx, nk, lat, f->st) && hy4_part_done(f, 17, &t) &&
           mv_experts(L->exp_gate, dt.wg, dt.cnt, dt.xrow, f, dt.ne, chunk, ffe, lat, f->xg, f->eg_g) && hy4_part_done(f, 18, &t) &&
           mv_experts(L->exp_up, dt.wu, dt.cnt, dt.xrow, f, dt.ne, chunk, ffe, lat, f->xg, f->eg_u) && hy4_part_done(f, 19, &t) &&
           ops_swiglu(f->eg_g, f->eg_u, ffe, g->clamp[l], dt.wsel, nk, f->eg_h, f->st) &&
           mv_experts(L->exp_down, dt.wd, dt.cnt, dt.xrow, f, dt.ne, chunk, lat, ffe, f->eg_h, f->eg_y) && hy4_part_done(f, 20, &t);
  }
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  if (f->whole)
  {
    Q4xExpertBounds bd;
    q4x_expert_bounds(nk, E, &bd);
    Q4xExpertTiles et = {.where = f->sidx, .wtok = f->wtok, .wsel = f->wsel, .fault = f->fault, .picks = picks_slot};
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
      et.tab[j] = f->exp_tab + ((uint64_t)ml * 3 + (uint64_t)j) * E;
    MoeStage st = {NULL, f->moe_dev, 0, f->moe_dev_cap};
    if (!moe_stage_carve_tiles(&st, &bd, E, &et))
      return false;
    *sidx_out = f->sidx;
    const bool fused_gu = !f->probe && n <= f->x16_tokens && L->exp_gate->type == L->exp_up->type &&
                          mm_group_swiglu_ok(L->exp_gate->type, ffe, lat);
    if (fused_gu)
    {
      if (pre_staged)
      {
        const uint32_t nb = f->ram_batch_cnt[ml];
        const Hy4RamBatch *bs = f->ram_batches + f->ram_batch_off[ml];
        if (!q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) ||
            !mm_x16_whole(rin, lat, n, lat, f->x16, f->overflow, f->st) || !hy4_part_done(f, 17, &t))
          return false;
        /* Run compacted Tier-0 VRAM experts first while copy_st DMAs RAM batches into disjoint staging slots */
        if (f->ram_vram_cnt[ml] > 0u)
        {
          Hy4StageRuns sr;
          stage_runs_init(&sr, &bd, f->ram_vram_cnt[ml]);
          if (!hy4_moe_stage_remap(et.ptr[0], et.ptr[1], et.ptr[2], et.cnt, et.xg, et.yg, et.xd, et.yd, &sr, 0, 0, NULL,
                                   true, f->ram_lo, f->ram_hi, f->stage_ptr_d[0], f->stage_ptr_d[1], f->stage_ptr_d[2],
                                   f->stage_cnt_d, f->stage_xg_d, f->stage_yg_d, f->stage_xd_d, f->stage_yd_d, f->st) ||
              !mm_group_tile_runs_swiglu_vram(L->exp_gate->type, f->stage_ptr_d[0], f->stage_ptr_d[1], f->stage_cnt_d,
                                              sr.first, sr.cap, Q4X_TILE_RUNS, n, ffe, lat, f->x16, f->stage_xg_d,
                                              et.gidx, f->wsel, f->stage_yg_d, g->clamp[l], f->xe16, f->overflow,
                                              f->st) ||
              !hy4_part_done(f, 18, &t) ||
              !mm_group_tile_runs_vram(L->exp_down->type, f->stage_ptr_d[2], f->stage_cnt_d, sr.first, sr.cap,
                                       Q4X_TILE_RUNS, n, lat, ffe, f->xe16, f->stage_xd_d, f->eg_y, f->stage_yd_d,
                                       f->st) ||
              !hy4_part_done(f, 20, &t))
            return false;
        }
        /* When staging slots do not alias attention, prime the next MoE layer's first 1..2 batches on copy_st as soon
           as this layer's last 1..2 ping-pong slots finish compute — overlapping next layer's entire attention. */
        const int l_next = f->stage_disjoint ? moe_next_prestage_layer(f, n, l + 1) : -1;
        const uint32_t next_ml = l_next >= 0 ? moe_local_slot(f, l_next) : 0u;
        const uint32_t next_nb = l_next >= 0 ? f->ram_batch_cnt[next_ml] : 0u;
        const Hy4RamBatch *next_bs = l_next >= 0 ? f->ram_batches + f->ram_batch_off[next_ml] : NULL;
        const uint32_t next_prime = next_nb < 2u ? next_nb : 2u;
        uint32_t next_kicked = 0u;
        /* Consume double-buffered RAM batches, pipelining bi+2 (or next layer's batches 0..1) on copy_st */
        for (uint32_t bi = 0; bi < nb; bi++)
        {
          const uint32_t slot = (base_slot + bi) & 1u;
          Hy4StageRuns sr;
          stage_runs_init(&sr, &bd, bs[bi].n_exp);
          if (hipStreamWaitEvent((hipStream_t)f->st, (hipEvent_t)f->copy_done_ev[slot], 0) != hipSuccess ||
              !hy4_moe_stage_remap(et.ptr[0], et.ptr[1], et.ptr[2], et.cnt, et.xg, et.yg, et.xd, et.yd, &sr, bs[bi].lo,
                                   bs[bi].hi, f->moe_stage_vram[slot], false, f->ram_lo, f->ram_hi, f->stage_ptr_d[0],
                                   f->stage_ptr_d[1], f->stage_ptr_d[2], f->stage_cnt_d, f->stage_xg_d, f->stage_yg_d,
                                   f->stage_xd_d, f->stage_yd_d, f->st) ||
              !hy4_part_done(f, 19, &t) ||
              !mm_group_tile_runs_swiglu_vram(L->exp_gate->type, f->stage_ptr_d[0], f->stage_ptr_d[1], f->stage_cnt_d,
                                              sr.first, sr.cap, Q4X_TILE_RUNS, n, ffe, lat, f->x16, f->stage_xg_d,
                                              et.gidx, f->wsel, f->stage_yg_d, g->clamp[l], f->xe16, f->overflow,
                                              f->st) ||
              !hy4_part_done(f, 18, &t) ||
              !mm_group_tile_runs_vram(L->exp_down->type, f->stage_ptr_d[2], f->stage_cnt_d, sr.first, sr.cap,
                                       Q4X_TILE_RUNS, n, lat, ffe, f->xe16, f->stage_xd_d, f->eg_y, f->stage_yd_d,
                                       f->st) ||
              !hy4_part_done(f, 20, &t))
            return false;
          if (bi + 2u < nb)
          {
            const Hy4RamBatch nxt = bs[bi + 2u];
            if (hipEventRecord((hipEvent_t)f->comp_done_ev[slot], (hipStream_t)f->st) != hipSuccess ||
                hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->comp_done_ev[slot], 0) != hipSuccess ||
                hipMemcpyAsync(f->moe_stage_vram[slot], (const void *)(uintptr_t)nxt.lo, (size_t)(nxt.hi - nxt.lo),
                               hipMemcpyHostToDevice, (hipStream_t)f->copy_st) != hipSuccess ||
                hipEventRecord((hipEvent_t)f->copy_done_ev[slot], (hipStream_t)f->copy_st) != hipSuccess)
              return false;
          }
          else if (l_next >= 0 && next_kicked < next_prime)
          {
            const Hy4RamBatch nxt = next_bs[next_kicked];
            if (hipEventRecord((hipEvent_t)f->comp_done_ev[slot], (hipStream_t)f->st) != hipSuccess ||
                hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->comp_done_ev[slot], 0) != hipSuccess ||
                hipMemcpyAsync(f->moe_stage_vram[slot], (const void *)(uintptr_t)nxt.lo, (size_t)(nxt.hi - nxt.lo),
                               hipMemcpyHostToDevice, (hipStream_t)f->copy_st) != hipSuccess ||
                hipEventRecord((hipEvent_t)f->copy_done_ev[slot], (hipStream_t)f->copy_st) != hipSuccess)
              return false;
            if (next_kicked == 0u)
            {
              f->staged_layer = l_next;
              f->staged_slot0 = slot;
            }
            next_kicked++;
            if (nb == 1u && next_kicked < next_prime)
            {
              const uint32_t other = slot ^ 1u;
              const Hy4RamBatch nxt2 = next_bs[next_kicked];
              if (hipMemcpyAsync(f->moe_stage_vram[other], (const void *)(uintptr_t)nxt2.lo,
                                 (size_t)(nxt2.hi - nxt2.lo), hipMemcpyHostToDevice, (hipStream_t)f->copy_st) !=
                      hipSuccess ||
                  hipEventRecord((hipEvent_t)f->copy_done_ev[other], (hipStream_t)f->copy_st) != hipSuccess)
                return false;
              next_kicked++;
            }
          }
        }
        return true;
      }
      const bool vram_exp = f->ram_batch_cnt[ml] == 0u && f->ram_vram_cnt[ml] == E;
      return q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) && hy4_part_done(f, 17, &t) &&
             mm_x16_whole(rin, lat, n, lat, f->x16, f->overflow, f->st) &&
             (vram_exp
                  ? mm_group_tile_runs_swiglu_vram(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                                   Q4X_TILE_RUNS, n, ffe, lat, f->x16, et.xg, et.gidx, f->wsel, et.yg,
                                                   g->clamp[l], f->xe16, f->overflow, f->st)
                  : mm_group_tile_runs_swiglu(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                              Q4X_TILE_RUNS, n, ffe, lat, f->x16, et.xg, et.gidx, f->wsel, et.yg,
                                              g->clamp[l], f->xe16, f->overflow, f->st)) &&
             hy4_part_done(f, 18, &t) &&
             (vram_exp
                  ? mm_group_tile_runs_vram(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n,
                                            lat, ffe, f->xe16, et.xd, f->eg_y, et.yd, f->st)
                  : mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, lat,
                                       ffe, f->xe16, et.xd, f->eg_y, et.yd, f->st)) &&
             hy4_part_done(f, 20, &t);
    }
    const bool pair_gu = L->exp_gate->type == L->exp_up->type;
    return q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) && hy4_part_done(f, 17, &t) &&
           mm_x16_rows(rin, lat, et.gidx, bd.slots, lat, f->xe16, f->overflow, f->st) &&
           (pair_gu ? mm_group_tile_runs_pair(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                              Q4X_TILE_RUNS, nk, ffe, lat, f->xe16, et.xg, f->eg_g, f->eg_u, et.yg,
                                              f->st) &&
                          hy4_part_done(f, 18, &t)
                    : mm_group_tile_runs(L->exp_gate->type, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk,
                                         ffe, lat, f->xe16, et.xg, f->eg_g, et.yg, f->st) &&
                          hy4_part_done(f, 18, &t) &&
                          mm_group_tile_runs(L->exp_up->type, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk,
                                             ffe, lat, f->xe16, et.xg, f->eg_u, et.yg, f->st)) &&
           hy4_part_done(f, 19, &t) && seen_experts(f, l, nk, f->wsel, f->sidx) &&
           ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, g->clamp[l], f->wsel, et.hidx, bd.slots, f->xe16, f->overflow,
                               f->st) &&
           mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, lat, ffe,
                              f->xe16, et.xd, f->eg_y, et.yd, f->st) &&
           hy4_part_done(f, 20, &t);
  }
  uint32_t entries = 0, slots = 0;
  MoeReadTab rt = {0};
  if (!route(f, l, n, &entries, &slots, &rt))
    return false;
  *sidx_out = rt.sidx;
  return hy4_part_done(f, 17, &t) && mm_x16_rows(rin, lat, rt.rgidx, slots, lat, f->xe16, f->overflow, f->st) &&
         mm_group_runs(L->exp_gate->type, rt.wg, f->moe_sc.h_rcnt, rt.rcnt, entries, ffe, lat, f->xe16, rt.rx, f->eg_g,
                       rt.ry, ffe, f->st) &&
         hy4_part_done(f, 18, &t) &&
         mm_group_runs(L->exp_up->type, rt.wu, f->moe_sc.h_rcnt, rt.rcnt, entries, ffe, lat, f->xe16, rt.rx, f->eg_u,
                       rt.ry, ffe, f->st) &&
         hy4_part_done(f, 19, &t) && seen_experts(f, l, nk, rt.wsel, rt.sidx) &&
         ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, g->clamp[l], rt.wsel, rt.rhidx, slots, f->xe16, f->overflow,
                             f->st) &&
         mm_group_runs(L->exp_down->type, rt.wd, f->moe_sc.h_rcnt, rt.rcnt, entries, lat, ffe, f->xe16, rt.rxd,
                       f->eg_y, rt.ryd, lat, f->st) &&
         hy4_part_done(f, 20, &t);
}

bool hy4_moe(Hy4Forward *f, uint32_t n, int l, bool read, bool on_xn, const float *next_fn, uint32_t next_rows)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent, ffe = (uint32_t)g->ff_exp, sh = ffe * (uint32_t)g->n_shexp;
  f->x16 = f->x16_moe;
  const uint32_t ml = moe_local_slot(f, l);
  bool pre_staged = false;
  uint32_t base_slot = 0u;
  if (read && f->staged_layer == l)
  {
    pre_staged = true;
    base_slot = f->staged_slot0;
    f->staged_layer = -1;
  }
  else if (read && moe_can_prestage(f, n, l))
  {
    /* Fallback when staging wasn't cross-layer primed: kick off first 1..2 RAM->VRAM H2D DMAs now */
    const uint32_t nb = f->ram_batch_cnt[ml];
    const Hy4RamBatch *bs = f->ram_batches + f->ram_batch_off[ml];
    const uint32_t prime = nb < 2u ? nb : 2u;
    if (hipEventRecord((hipEvent_t)f->stage_start_ev, (hipStream_t)f->st) != hipSuccess ||
        hipStreamWaitEvent((hipStream_t)f->copy_st, (hipEvent_t)f->stage_start_ev, 0) != hipSuccess)
      return false;
    for (uint32_t bi = 0; bi < prime; bi++)
    {
      if (hipMemcpyAsync(f->moe_stage_vram[bi], (const void *)(uintptr_t)bs[bi].lo,
                         (size_t)(bs[bi].hi - bs[bi].lo), hipMemcpyHostToDevice, (hipStream_t)f->copy_st) !=
              hipSuccess ||
          hipEventRecord((hipEvent_t)f->copy_done_ev[bi], (hipStream_t)f->copy_st) != hipSuccess)
      {
        hy4_moe_abort_stage(f);
        return false;
      }
    }
    pre_staged = true;
  }
  const bool joint1 = n == 1 && !read, joint_n = n > 1 && !read;
  const GpuJoint *J = &f->j_ffn[l];
  float *logit = joint1 ? f->jo_ffn + J->off[0] : f->logit_r, *rin = joint1 ? f->jo_ffn + J->off[1] : f->rin;
  float *ga = joint1 ? f->jo_ffn + J->off[2] : f->sh_ga, *up = joint1 ? f->jo_ffn + J->off[3] : f->sh_up;
  float *dsts[4] = {logit, rin, ga, up};
  const bool fused_route = !read && f->whole && !f->probe && !f->w4a4_experts;
  const bool rup_mm = read && n <= f->x16_tokens && !(lat % MM_TILE) && hy4_mm_ok(f, L->routed_up, D, lat);
  const bool sh_mm = read && n <= f->x16_tokens && !(sh % MM_TILE) && hy4_mm_ok(f, L->sh_down, D, sh);
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const bool sh_fused = sh_mm && on_xn && !f->probe && n16 * 2u <= (uint64_t)f->chunk_tokens * 4u &&
                        hy4_type(f, L->sh_gate) == hy4_type(f, L->sh_up) &&
                        mm_swiglu_x16_ok(hy4_type(f, L->sh_gate), sh, D);
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  const bool on_x =
      joint1    ? hy4_joint(f, J, D, f->xn, f->jo_ffn)
      : joint_n ? hy4_joint_n(f, J, D, f->xn, n, dsts)
                : hy4_mat_on(f, L->router, E, logit, f->xn, D, n, read, &on_xn) &&
                      hy4_mat_pair(f, L->routed_down, lat, rin, NULL, 0, NULL, f->xn, D, n, read, &on_xn) &&
                      (sh_fused ? mm_tokens_swiglu_x16(hy4_type(f, L->sh_gate), hy4_dev(f, L->sh_gate),
                                                       hy4_dev(f, L->sh_up), sh, D, f->x16, n, INFINITY, f->sh_ga,
                                                       f->overflow, f->st) &&
                                      mm_tokens_x16(hy4_mm_type(f, L->sh_down), hy4_dev(f, L->sh_down), D, f->sh, D, NULL,
                                                    0, NULL, 0, sh, f->sh_ga, n, f->st)
                                : hy4_mat_pair(f, L->sh_gate, sh, ga, L->sh_up, sh, up, f->xn, D, n, read, &on_xn));
  const int32_t *sidx = f->sidx;
  const bool routed_ok =
      on_x && hy4_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
      hy4_seen(f, "rin", l, rin, (uint64_t)n * lat, false) && hy4_part_done(f, 15, &t) &&
      (fused_route || ops_router_scored(logit, hy4_fv(f, L->router_bias), E, K, g->expert_scale, OPS_SCORE_SIGMOID, n,
                                        f->idx, f->wtok, f->st)) &&
      hy4_part_done(f, 16, &t) && routed(f, l, n, read, pre_staged, base_slot, logit, rin, &sidx);
  if (!routed_ok)
  {
    if (pre_staged || f->staged_layer >= 0)
      hy4_moe_abort_stage(f);
    return false;
  }
  return (t = f->pf.on > 1 ? osmos_now_s() : 0, true) &&
         (rup_mm ? ops_gather_sum_x16(f->probe ? f->rsum : NULL, f->eg_y, sidx, K, n, lat, f->x16, f->overflow, f->st)
                 : ops_gather_sum(f->rsum, f->eg_y, sidx, K, n, lat, f->st)) &&
         hy4_part_done(f, 23, &t) && hy4_seen(f, "routed_up_x", l, f->rsum, (uint64_t)n * lat, false) &&
         (rup_mm ? mm_tokens_x16(hy4_mm_type(f, L->routed_up), hy4_dev(f, L->routed_up), D, f->out_moe, D, NULL, 0, NULL,
                                 0, lat, f->x16, n, f->st)
                 : hy4_mat(f, L->routed_up, D, lat, f->rsum, n, f->out_moe, read)) &&
         (!(f->ad.sites & OSMOS_ADAPTER_FFN) ||
          osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->out_moe, n, D, f->st)) &&
         hy4_part_done(f, 21, &t) &&
         (sh_fused ||
          ((sh_mm ? ops_swiglu_x16(ga, up, sh, INFINITY, NULL, n, f->probe ? f->sh_act : NULL, f->x16, f->overflow,
                                   f->st)
                  : ops_swiglu(ga, up, sh, INFINITY, NULL, n, f->sh_act, f->st)) &&
           hy4_seen(f, "sh_down_x", l, f->sh_act, (uint64_t)n * sh, false) &&
           (sh_mm ? mm_tokens_x16(hy4_mm_type(f, L->sh_down), hy4_dev(f, L->sh_down), D, f->sh, D, NULL, 0, NULL, 0, sh,
                                  f->x16, n, f->st)
                  : hy4_mat(f, L->sh_down, D, sh, f->sh_act, n, f->sh, read)))) &&
         (!(f->ad.sites & (OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_FFN_SHEXP)) ||
          osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->sh, n, D, f->st)) &&
         (next_fn ? hy4_rms_hc_post_dot_r(f->h, f->out_moe, f->sh, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                          (uint32_t)g->hc, D, n, next_fn, next_rows, f->hcs, f->hc_r, f->st)
                  : hy4_rms_hc_post(f->h, f->out_moe, f->sh, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                    (uint32_t)g->hc, D, n, f->st)) &&
         hy4_part_done(f, 22, &t);
}
