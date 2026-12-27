/* the experts' store built from a plan (osmos/mem/experts.h): its pool's and stream's pinned host slots, then the
   membrane over them */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/gpu/bufs.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/host_slots.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/gguf.h"
#include "osmos/run/fit.h"

#include <hip/hip_runtime_api.h>
#include "osmos/err.h"

bool experts_create(OsmosLedger *l, const PoolUnit *units, uint32_t layers, uint32_t experts, const uint32_t *order,
                    const ExpertsPlan *p, uint64_t grain, int readers, membrane_copy_fn copy, void *copy_ctx,
                    uint64_t ahead_limit, bool warm_now, Experts *out, char err[OSMOS_ERR])
{
  if (!p || !out || p->largest > UINT64_MAX / 2 || p->room > UINT64_MAX - 2 * p->largest ||
      p->stream_room > UINT64_MAX - 2 * p->largest)
    return osmos_fail(err, "the experts' memory plan overflowed"), false;
  memset(out, 0, sizeof *out);
  char perr[OSMOS_ERR] = "";
  if (!(out->slots = host_slots_create(l, p->room + 2 * p->largest, p->huge_pages, perr)) ||
      !(out->stream = host_slots_create(l, p->stream_room + 2 * p->largest, p->huge_pages, perr)))
  {
    osmos_fail(err, "the experts' memory refused: %s", perr);
    return experts_destroy(out), false;
  }
  const MembraneOptions mo = {units, layers, experts, p->room, p->stream_room, host_slots(out->slots),
                              host_slots(out->stream), grain, readers, order, p->n_warm, copy, copy_ctx, ahead_limit,
                              p->live};
  if (!(out->mem = membrane_create(&mo, err)) || (warm_now && !membrane_warm(out->mem, err)))
    return experts_destroy(out), false;
  return true;
}

void experts_destroy(Experts *e)
{
  if (!e)
    return;
  membrane_destroy(e->mem); /* its readers stopped, then its memory */
  host_slots_destroy(e->stream), host_slots_destroy(e->slots);
  dev_experts_destroy(&e->dev);
  w4a4_experts_destroy(&e->w4);
  memset(e, 0, sizeof *e);
}

bool experts_setup_tensors(const ExpertsSetup *s, char err[OSMOS_ERR])
{
  const Gguf *m = s->model;
  const uint32_t ML = s->n_moe_layers, E = s->n_experts;
  if (!ML)
    return true;
  if (ledger_is_discrete(s->ledger) && s->budget > s->fixed_bytes)
    return experts_setup_discrete(s, err);
  const size_t n = (size_t)ML * E;
  PoolUnit *units = calloc(n, sizeof *units);
  uint32_t *order = experts_order(ML, E, s->picks, s->picks_per_layer);
  bool ok = units && order && (*s->xfds = malloc((size_t)m->n_files * sizeof **s->xfds));
  for (int i = 0; ok && i < m->n_files; i++)
    (*s->xfds)[i] = -1;
  for (int i = 0; ok && i < m->n_files; i++)
    ok = ((*s->xfds)[i] = open(m->paths[i], O_RDONLY | O_DIRECT)) >= 0;
  ok = (ok && expert_units(s->tensors, ML, E, *s->xfds, units, n) == n) ||
       osmos_fail(err, "out of memory, a model file not opened O_DIRECT, or the experts not n_experts equal slices");
  ExpertsPlan plan;
  char merr[OSMOS_ERR] = "";
  ok = ok && (experts_plan(units, ML, E, order, NULL, 0, s->budget, s->fixed_bytes, ARENA_GRAIN, &plan) ||
              osmos_fail(err, "the experts' plan refused"));
  if (ok)
    plan.huge_pages = s->huge_pages && plan.n_warm == plan.n_live;
  ok = ok && (experts_create(s->ledger, units, ML, E, order, &plan, ARENA_GRAIN, s->readers, experts_host_copy, NULL, 0,
                             true, s->ex, merr) ||
              osmos_fail(err, "%s", merr[0] ? merr : "the experts' membrane refused"));
  if (ok)
    *s->pinned_bytes = host_slots_bytes(s->ex->slots) + host_slots_bytes(s->ex->stream);
  if (ok && (*s->whole = membrane_whole(s->ex->mem)))
  {
    const void **tab = experts_ready_tab(s->ex->mem, ML, E, 3);
    if (tab)
    {
      /* 2-part (no_gate) units hold [up, down] in slots 0..1; duplicate down into slot 2 so 3-slot routers never fault */
      for (uint32_t l = 0; l < ML; l++)
        if (s->tensors[l].no_gate)
          for (uint32_t e = 0; e < E; e++)
            tab[((size_t)l * 3 + 2) * E + e] = tab[((size_t)l * 3 + 1) * E + e];
    }
    ok = (tab && gpu_bufs_one(s->bufs, s->ledger, s->exp_tab, n * 3 * sizeof *tab) &&
          hipMemcpy((void *)*s->exp_tab, tab, n * 3 * sizeof *tab, hipMemcpyHostToDevice) == hipSuccess) ||
         osmos_fail(err, "the experts' address table not made");
    *s->h_tab = tab;
  }
  ok = ok && ((*s->h_ex = calloc(E, sizeof **s->h_ex)) || osmos_fail(err, "out of memory"));
  free(units), free(order);
  return ok;
}

uint64_t experts_fit_now(OsmosLedger *l, uint64_t fixed) { return experts_fit_now_ram(l, fixed, UINT64_MAX); }

uint64_t experts_fit_now_ram(OsmosLedger *l, uint64_t fixed, uint64_t ram_cap)
{
  char err[OSMOS_ERR] = "";
  OsmosLedger *own = l ? NULL : ledger_create(FIT_RAM_FREE, err); /* (a caller with none: the machine as it stands) */
  if (!l && !own)
    return 1;
  OsmosLedger *use = l ? l : own;
  uint64_t avail = 0;
  if (ledger_is_discrete(use))
  {
    const uint64_t vl = ledger_vram_left_settled(use);
    const uint64_t rl = ledger_ram_left_settled(use);
    const uint64_t vu = vl > FIT_SLACK ? vl - FIT_SLACK : 0;
    const uint64_t ru0 = rl > FIT_SLACK ? rl - FIT_SLACK : 0;
    const uint64_t ru = ru0 < ram_cap ? ru0 : ram_cap;
    avail = vu <= UINT64_MAX - ru ? vu + ru : UINT64_MAX;
  }
  else
  {
    const uint64_t left = ledger_left_settled(use);
    avail = left > FIT_SLACK ? left - FIT_SLACK : 0;
  }
  ledger_destroy(own);
  if (!avail)
    return 1;
  /* leave FIT_SLACK past FIT_HEADROOM: hipHostRegister page tables (~5 MiB/GiB) plus MemAvailable wobble */
  return fixed <= UINT64_MAX - avail ? fixed + avail : UINT64_MAX;
}

void experts_fit_now_split(OsmosLedger *const *ls, const uint64_t *moe, uint32_t n, uint64_t *ram_caps)
{
  /* the machine's host RAM, read once before any stage pins its share (each stage's ledger re-reads the machine, so
     a stage sized alone sees all of it and the first takes everything) */
  const uint64_t rl = n && ls[0] ? ledger_ram_left_settled(ls[0]) : 0;
  const uint64_t ram = rl > FIT_SLACK ? rl - FIT_SLACK : 0;
  uint64_t need_sum = 0, moe_sum = 0;
  for (uint32_t d = 0; d < n; d++)
  {
    const uint64_t vl = ledger_vram_left_settled(ls[d]);
    const uint64_t vu = vl > FIT_SLACK ? vl - FIT_SLACK : 0;
    ram_caps[d] = moe[d] > vu ? moe[d] - vu : 0; /* what this stage's experts spill past its GPU */
    need_sum += ram_caps[d], moe_sum += moe[d];
  }
  for (uint32_t d = 0; d < n; d++)
  {
    const uint64_t w = need_sum ? ram_caps[d] : moe[d], sum = need_sum ? need_sum : moe_sum;
    ram_caps[d] = sum ? (uint64_t)((__uint128_t)ram * w / sum) : ram / (n ? n : 1);
  }
}
