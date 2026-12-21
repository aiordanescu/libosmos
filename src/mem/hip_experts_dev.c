/* Bandwidth-ranked discrete-GPU expert placement (Tier 0 VRAM -> Tier 1 Pinned RAM -> Tier 2 NVMe membrane) */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/tier.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/gguf.h"
#include "osmos/run/gpu.h"

#define DEV_PART_ALIGN 256ull
#define DEV_SLAB_MAX (512ull << 20)
#define DEV_STAGE_MAX (64ull << 20)
#define DEV_EXPERT_DEFAULT_SLACK (256ull << 20)
#define DEV_RAM_SLACK (64ull << 20)
#define DEV_HOST_BW_GBPS 32.0

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

static uint64_t dev_unit_bytes(const PoolUnit *u)
{
  uint64_t b = 0;
  for (int p = 0; p < u->n_parts && p < POOL_PARTS; p++)
    b += align_up(u->part[p].bytes, DEV_PART_ALIGN);
  return b;
}

static bool pread_full(int fd, uint8_t *dst, uint64_t len, uint64_t off)
{
  uint64_t got = 0;
  while (got < len)
  {
    const ssize_t r = pread(fd, dst + got, (size_t)(len - got), (off_t)(off + got));
    if (r < 0)
    {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (r == 0)
      return false;
    got += (uint64_t)r;
  }
  return true;
}

static int cmp_unit_disk(const void *pa, const void *pb, void *ctx)
{
  const PoolUnit *units = ctx;
  const uint32_t ua = *(const uint32_t *)pa, ub = *(const uint32_t *)pb;
  const PoolRange *ra = &units[ua].part[0], *rb = &units[ub].part[0];
  if (ra->fd != rb->fd)
    return (ra->fd > rb->fd) - (ra->fd < rb->fd);
  if (ra->offset != rb->offset)
    return (ra->offset > rb->offset) - (ra->offset < rb->offset);
  return (ua > ub) - (ua < ub);
}

static void record_parts(const void **h_tab, const ExpertTensors *tensors, uint32_t E, uint32_t u,
                         const void *const ptrs[POOL_PARTS], int n_parts)
{
  const uint32_t l = u / E, e = u % E;
  const size_t base = (size_t)l * 3u * E + e;
  for (int p = 0; p < n_parts && p < POOL_PARTS; p++)
    h_tab[base + (size_t)p * E] = ptrs[p];
  if (tensors[l].no_gate && n_parts >= 2)
    h_tab[base + 2u * E] = ptrs[1]; /* mirror down into slot 2 so 3-slot routers never fault */
}

void dev_experts_destroy(DevExperts *de)
{
  if (!de)
    return;
  if (de->slabs)
  {
    for (uint32_t i = 0; i < de->n_slabs; i++)
      if (de->slabs[i])
        ledger_free(de->ledger, de->slabs[i]);
    free(de->slabs);
  }
  memset(de, 0, sizeof *de);
}

float experts_resident_frac(const Experts *e, bool whole)
{
  if (!e)
    return 0.0f;
  if (whole || !e->mem)
    return 1.0f;
  const float mf = membrane_resident_frac(e->mem);
  if (!e->dev.n_units || !e->dev.total_units || e->dev.n_units >= e->dev.total_units)
    return mf;
  const double vf = (double)e->dev.n_units / (double)e->dev.total_units;
  return (float)(vf + (1.0 - vf) * (double)mf);
}

/* Stream Tier 0 units from regular fds into <= DEV_SLAB_MAX device VRAM slabs (0 internal waste) */
static bool load_vram_slabs(OsmosLedger *ledger, const PoolUnit *units, uint32_t E, const ExpertTensors *tensors,
                            const uint32_t *list, size_t cnt, const void **h_tab, bool *in_vram, DevExperts *de,
                            char err[OSMOS_ERR])
{
  if (!cnt)
    return true;
  de->ledger = ledger;
  uint32_t n_slabs = 0;
  for (size_t i = 0; i < cnt;)
  {
    uint64_t sb = 0;
    while (i < cnt)
    {
      const uint64_t ub = dev_unit_bytes(&units[list[i]]);
      if (sb && sb + ub > DEV_SLAB_MAX)
        break;
      sb += ub, i++;
    }
    n_slabs++;
  }
  uint8_t *stage = malloc(DEV_STAGE_MAX);
  de->slabs = calloc(n_slabs, sizeof *de->slabs);
  if (!stage || !de->slabs)
    return free(stage), dev_experts_destroy(de), osmos_fail(err, "out of memory (VRAM expert staging)"), false;
  de->n_slabs = n_slabs;

  uint32_t si = 0;
  for (size_t i = 0; i < cnt;)
  {
    const size_t i0 = i;
    uint64_t sb = 0;
    while (i < cnt)
    {
      const uint64_t ub = dev_unit_bytes(&units[list[i]]);
      if (sb && sb + ub > DEV_SLAB_MAX)
        break;
      sb += ub, i++;
    }
    void *slab = NULL;
    const hipError_t he = ledger_malloc(ledger, &slab, sb);
    if (he != hipSuccess)
    {
      free(stage), dev_experts_destroy(de);
      return ledger_check(ledger, he, err, "VRAM expert slab");
    }
    de->slabs[si++] = slab;
    de->bytes += sb;
    uint64_t off = 0;
    for (size_t j = i0; j < i; j++)
    {
      const uint32_t u = list[j];
      const PoolUnit *pu = &units[u];
      const void *ptrs[POOL_PARTS] = {NULL, NULL, NULL};
      for (int p = 0; p < pu->n_parts; p++)
      {
        uint8_t *dst = (uint8_t *)slab + off;
        ptrs[p] = dst;
        uint64_t done = 0;
        while (done < pu->part[p].bytes)
        {
          const uint64_t chunk = pu->part[p].bytes - done < DEV_STAGE_MAX ? pu->part[p].bytes - done : DEV_STAGE_MAX;
          if (!pread_full(pu->part[p].fd, stage, chunk, pu->part[p].offset + done))
          {
            free(stage), dev_experts_destroy(de);
            return osmos_fail(err, "VRAM experts: failed reading expert unit %u", u), false;
          }
          if (hipMemcpy(dst + done, stage, (size_t)chunk, hipMemcpyHostToDevice) != hipSuccess)
          {
            free(stage), dev_experts_destroy(de);
            return osmos_fail(err, "VRAM experts: H2D upload failed on unit %u", u), false;
          }
          done += chunk;
        }
        off += align_up(pu->part[p].bytes, DEV_PART_ALIGN);
      }
      if (tensors)
        record_parts(h_tab, tensors, E, u, ptrs, pu->n_parts);
      else
      {
        const uint32_t l = u / E, e = u % E;
        const size_t base = (size_t)l * 3u * E + e;
        for (int p = 0; p < pu->n_parts && p < POOL_PARTS; p++)
          h_tab[base + (size_t)p * E] = ptrs[p];
        if (pu->n_parts == 2)
          h_tab[base + 2u * E] = ptrs[1];
      }
      if (in_vram)
        in_vram[u] = true;
    }
  }
  free(stage);
  de->n_units = cnt;
  return true;
}

static bool load_vram_tier(const ExpertsSetup *s, const PoolUnit *units, const uint32_t *list, size_t cnt,
                           const void **h_tab, DevExperts *de, char err[OSMOS_ERR])
{
  return load_vram_slabs(s->ledger, units, s->n_experts, s->tensors, list, cnt, h_tab, NULL, de, err);
}

bool dev_experts_load_tier0(OsmosLedger *ledger, const PoolUnit *units, uint32_t layers, uint32_t experts,
                            const uint32_t *order, const bool *live, uint64_t budget_cap, uint64_t vram_reserve,
                            DevExperts *de, const void **vram_tab, bool *in_vram, char err[OSMOS_ERR])
{
  if (!de || !units || !order || !vram_tab || !in_vram || !layers || !experts)
    return osmos_fail(err, "dev_experts_load_tier0: invalid arguments"), false;
  memset(de, 0, sizeof *de);
  const size_t n = (size_t)layers * experts;
  memset(in_vram, 0, n * sizeof *in_vram);
  memset((void *)vram_tab, 0, n * 3u * sizeof *vram_tab);
  if (!ledger_is_discrete(ledger) || !budget_cap)
    return true;
  int dev_id = 0;
  GpuDeviceInfo info = {0};
  double vbw = 1000.0;
  if (hipGetDevice(&dev_id) == hipSuccess && gpu_device_info(dev_id, &info) && info.bw_gbps > 0.0)
    vbw = info.bw_gbps;
  const uint64_t vl = ledger_vram_left_settled(ledger);
  const uint64_t vres = vram_reserve ? vram_reserve : DEV_EXPERT_DEFAULT_SLACK;
  const uint64_t v_avail = vl > vres ? vl - vres : 0;
  const uint64_t v_cap = v_avail < budget_cap ? v_avail : budget_cap;
  if (!v_cap)
    return true;

  uint32_t *live_order = malloc(n * sizeof *live_order);
  int *tier_of = malloc(n * sizeof *tier_of);
  uint32_t *vlist = malloc(n * sizeof *vlist);
  if (!live_order || !tier_of || !vlist)
    return free(live_order), free(tier_of), free(vlist), osmos_fail(err, "out of memory (VRAM tier0 plan)"), false;
  size_t n_live = 0;
  for (size_t i = 0; i < n; i++)
    if (!live || live[order[i]])
      live_order[n_live++] = order[i];
  MemTier vtier = {.kind = MEM_TIER_VRAM, .device = dev_id, .bw_gbps = vbw, .capacity = v_cap};
  uint64_t used = 0;
  (void)mem_tier_assign(units, n, live_order, n_live, DEV_PART_ALIGN, &vtier, 1u, tier_of, &used);
  size_t vcnt = 0;
  for (size_t u = 0; u < n; u++)
    if (tier_of[u] == 0)
      vlist[vcnt++] = (uint32_t)u;
  if (vcnt > 1)
    qsort_r(vlist, vcnt, sizeof *vlist, cmp_unit_disk, (void *)units);
  const bool ok = load_vram_slabs(ledger, units, experts, NULL, vlist, vcnt, vram_tab, in_vram, de, err);
  if (ok)
    de->total_units = n_live;
  free(live_order), free(tier_of), free(vlist);
  return ok;
}

/* Load Tier 1 units sequentially into a single UVA pinned HostSlots region (whole-resident overflow) */
static bool load_ram_tier_whole(const ExpertsSetup *s, const PoolUnit *units, const uint32_t *list, size_t cnt,
                                const void **h_tab, HostSlots **slots_out, char err[OSMOS_ERR])
{
  if (!cnt)
    return true;
  uint64_t total = 0;
  for (size_t i = 0; i < cnt; i++)
    total += dev_unit_bytes(&units[list[i]]);
  char perr[OSMOS_ERR] = "";
  HostSlots *hs = host_slots_create(s->ledger, total, false, perr);
  if (!hs)
    return osmos_fail(err, "pinned RAM experts refused: %s", perr), false;
  uint8_t *base = host_slots_base(hs);
  uint64_t off = 0;
  for (size_t i = 0; i < cnt; i++)
  {
    const uint32_t u = list[i];
    const PoolUnit *pu = &units[u];
    const void *ptrs[POOL_PARTS] = {NULL, NULL, NULL};
    for (int p = 0; p < pu->n_parts; p++)
    {
      uint8_t *dst = base + off;
      ptrs[p] = dst;
      if (!pread_full(pu->part[p].fd, dst, pu->part[p].bytes, pu->part[p].offset))
      {
        host_slots_destroy(hs);
        return osmos_fail(err, "pinned RAM experts: failed reading expert unit %u", u), false;
      }
      off += align_up(pu->part[p].bytes, DEV_PART_ALIGN);
    }
    record_parts(h_tab, s->tensors, s->n_experts, u, ptrs, pu->n_parts);
  }
  *slots_out = hs;
  return true;
}

static void close_fds(int *fds, int n)
{
  for (int i = 0; fds && i < n; i++)
    if (fds[i] >= 0)
      close(fds[i]);
  free(fds);
}

bool experts_setup_discrete(const ExpertsSetup *s, char err[OSMOS_ERR])
{
  const Gguf *m = s->model;
  const uint32_t ML = s->n_moe_layers, E = s->n_experts;
  const size_t n = (size_t)ML * E;
  const uint64_t exp_budget = s->budget > s->fixed_bytes ? s->budget - s->fixed_bytes : 0;

  PoolUnit *units = calloc(n, sizeof *units);
  uint32_t *order = experts_order(ML, E, s->picks, s->picks_per_layer);
  int *tier_of = malloc(n * sizeof *tier_of);
  int *rfds = malloc((size_t)m->n_files * sizeof *rfds);
  const void **h_tab = calloc(n * 3u, sizeof *h_tab);
  uint32_t *vlist = malloc(n * sizeof *vlist);
  uint32_t *rlist = malloc(n * sizeof *rlist);
  if (rfds)
    for (int i = 0; i < m->n_files; i++)
      rfds[i] = -1;
  bool ok = units && order && tier_of && rfds && h_tab && vlist && rlist;
  for (int i = 0; ok && i < m->n_files; i++)
    ok = (rfds[i] = open(m->paths[i], O_RDONLY)) >= 0;
  ok = (ok && expert_units(s->tensors, ML, E, rfds, units, n) == n) ||
       osmos_fail(err, "out of memory, model file open failed, or invalid expert tensors");

  size_t vcnt = 0, rcnt = 0;
  MemTier tiers[2] = {0};
  if (ok)
  {
    int dev_id = 0;
    GpuDeviceInfo info = {0};
    double vbw = 1000.0;
    if (hipGetDevice(&dev_id) == hipSuccess && gpu_device_info(dev_id, &info) && info.bw_gbps > 0.0)
      vbw = info.bw_gbps;
    const uint64_t vl = ledger_vram_left_settled(s->ledger);
    const uint64_t rl = ledger_ram_left_settled(s->ledger);
    const uint64_t vres = s->vram_reserve ? s->vram_reserve : DEV_EXPERT_DEFAULT_SLACK;
    const uint64_t v_avail = vl > vres ? vl - vres : 0;
    const uint64_t r_avail = rl > DEV_RAM_SLACK ? rl - DEV_RAM_SLACK : 0;
    const uint64_t v_cap = v_avail < exp_budget ? v_avail : exp_budget;

    tiers[0] = (MemTier){.kind = MEM_TIER_VRAM, .device = dev_id, .bw_gbps = vbw, .capacity = v_cap};
    tiers[1] = (MemTier){.kind = MEM_TIER_RAM, .device = -1, .bw_gbps = DEV_HOST_BW_GBPS, .capacity = 0};
    uint64_t used[2] = {0, 0};
    (void)mem_tier_assign(units, n, order, n, DEV_PART_ALIGN, tiers, 1u, tier_of, used);
    const uint64_t rem_budget = exp_budget > used[0] ? exp_budget - used[0] : 0;
    tiers[1].capacity = r_avail < rem_budget ? r_avail : rem_budget;
    mem_tier_sort(tiers, 2u);
    (void)mem_tier_assign(units, n, order, n, DEV_PART_ALIGN, tiers, 2u, tier_of, used);

    for (size_t u = 0; u < n; u++)
    {
      if (tier_of[u] >= 0 && tiers[tier_of[u]].kind == MEM_TIER_VRAM)
        vlist[vcnt++] = (uint32_t)u;
      else if (tier_of[u] >= 0 && tiers[tier_of[u]].kind == MEM_TIER_RAM)
        rlist[rcnt++] = (uint32_t)u;
    }
    if (vcnt > 1)
      qsort_r(vlist, vcnt, sizeof *vlist, cmp_unit_disk, units);
    if (rcnt > 1)
      qsort_r(rlist, rcnt, sizeof *rlist, cmp_unit_disk, units);
  }

  ok = ok && load_vram_tier(s, units, vlist, vcnt, h_tab, &s->ex->dev, err);
  if (ok)
    s->ex->dev.total_units = n;

  const bool all_in_ram_vram = ok && (vcnt + rcnt == n);
  if (all_in_ram_vram)
  {
    ok = load_ram_tier_whole(s, units, rlist, rcnt, h_tab, &s->ex->slots, err);
    close_fds(rfds, m->n_files), rfds = NULL;
    if (ok)
    {
      *s->whole = true;
      *s->pinned_bytes = s->ex->dev.bytes + host_slots_bytes(s->ex->slots);
      ok = (gpu_bufs_one(s->bufs, s->ledger, s->exp_tab, n * 3u * sizeof *h_tab) &&
            hipMemcpy((void *)*s->exp_tab, h_tab, n * 3u * sizeof *h_tab, hipMemcpyHostToDevice) == hipSuccess) ||
           osmos_fail(err, "the experts' address table not made");
    }
  }
  else if (ok)
  {
    /* Tier 2 NVMe spill: membrane serves non-VRAM units over O_DIRECT fds; VRAM units stay in h_tab */
    close_fds(rfds, m->n_files), rfds = NULL;
    ok = (*s->xfds = malloc((size_t)m->n_files * sizeof **s->xfds)) != NULL;
    for (int i = 0; ok && i < m->n_files; i++)
      (*s->xfds)[i] = -1;
    for (int i = 0; ok && i < m->n_files; i++)
      ok = ((*s->xfds)[i] = open(m->paths[i], O_RDONLY | O_DIRECT)) >= 0;
    ok = (ok && expert_units(s->tensors, ML, E, *s->xfds, units, n) == n) ||
         osmos_fail(err, "out of memory or a model file not opened O_DIRECT");
    bool *live_mem = calloc(n, sizeof *live_mem);
    uint32_t *order_mem = malloc(n * sizeof *order_mem);
    ok = ok && ((live_mem && order_mem) || osmos_fail(err, "out of memory"));
    if (ok)
    {
      size_t k = 0;
      for (size_t i = 0; i < n; i++)
        if (tier_of[order[i]] < 0 || tiers[tier_of[order[i]]].kind != MEM_TIER_VRAM)
          live_mem[order[i]] = true, order_mem[k++] = order[i];
      for (size_t i = 0; i < n; i++)
        if (tier_of[order[i]] >= 0 && tiers[tier_of[order[i]]].kind == MEM_TIER_VRAM)
          order_mem[k++] = order[i];
      const uint64_t rl = ledger_ram_left_settled(s->ledger);
      const uint64_t r_cap = rl > DEV_RAM_SLACK ? rl - DEV_RAM_SLACK : 1;
      const uint64_t rem_b = exp_budget > s->ex->dev.bytes ? exp_budget - s->ex->dev.bytes : 1;
      const uint64_t mb = rem_b < r_cap ? rem_b : r_cap;
      ExpertsPlan plan;
      Experts mem_ex;
      char merr[OSMOS_ERR] = "";
      ok = (experts_plan(units, ML, E, order_mem, live_mem, 0, mb, 0, ARENA_GRAIN, &plan) ||
            osmos_fail(err, "the experts' plan refused")) &&
           (experts_create(s->ledger, units, ML, E, order_mem, &plan, ARENA_GRAIN, s->readers, experts_host_copy, NULL,
                           0, true, &mem_ex, merr) ||
            osmos_fail(err, "%s", merr[0] ? merr : "the experts' membrane refused"));
      if (ok)
      {
        s->ex->mem = mem_ex.mem, s->ex->slots = mem_ex.slots, s->ex->stream = mem_ex.stream;
        *s->pinned_bytes = s->ex->dev.bytes + host_slots_bytes(s->ex->slots) + host_slots_bytes(s->ex->stream);
        if ((*s->whole = membrane_whole(s->ex->mem)))
        {
          for (size_t u = 0; ok && u < n; u++)
          {
            if (tier_of[u] >= 0 && tiers[tier_of[u]].kind == MEM_TIER_VRAM)
              continue;
            const void *dev[POOL_PARTS] = {NULL, NULL, NULL};
            ok = membrane_ready(s->ex->mem, (uint32_t)u, dev);
            if (ok)
              record_parts(h_tab, s->tensors, E, (uint32_t)u, dev, units[u].n_parts);
          }
          ok = (ok && gpu_bufs_one(s->bufs, s->ledger, s->exp_tab, n * 3u * sizeof *h_tab) &&
                hipMemcpy((void *)*s->exp_tab, h_tab, n * 3u * sizeof *h_tab, hipMemcpyHostToDevice) == hipSuccess) ||
               osmos_fail(err, "the experts' address table not made");
        }
      }
    }
    free(live_mem), free(order_mem);
  }

  close_fds(rfds, m->n_files);
  free(units), free(order), free(tier_of), free(vlist), free(rlist);
  if (ok)
  {
    *s->h_tab = (*s->whole || vcnt > 0) ? h_tab : (free((void *)h_tab), NULL);
    ok = (*s->h_ex = calloc(E, sizeof **s->h_ex)) != NULL || osmos_fail(err, "out of memory");
  }
  else
  {
    free((void *)h_tab);
    experts_destroy(s->ex);
  }
  return ok;
}
