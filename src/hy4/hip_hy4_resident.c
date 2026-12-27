/* Hy4's forward, its weights made resident (hy4_impl.h): dense tensors, routed experts, joints, rope tables, Engram */
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/host_slots.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

bool hy4_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool hy4_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

void hy4_forward_tap(Hy4Forward *f, hy4_tap_fn fn, void *arg)
{
  if (!f)
    return;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      f->stages[d]->tap = fn, f->stages[d]->tap_arg = arg;
}

void hy4_forward_probe(Hy4Forward *f, OsmosProbe fn, void *arg)
{
  if (!f)
    return;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      f->stages[d]->probe = fn, f->stages[d]->probe_arg = arg;
}

bool hy4_seen(Hy4Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain((void *)f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

static bool resident(const Hy4Weights *w, const GgufTensor *t)
{
  if (t == w->engram_table)
    return false;
  return !hy4_is_nextn_tensor(t->name, w->geo.n_layers, w->geo.n_nextn);
}

static bool routed_expert(const Hy4Weights *w, const GgufTensor *t)
{
  for (int l = w->geo.n_dense; l < w->geo.n_layers; l++)
    if (t == w->layer[l].exp_gate || t == w->layer[l].exp_up || t == w->layer[l].exp_down)
      return true;
  return false;
}

bool hy4_tensor_in_layer(const Hy4Layer *L, const GgufTensor *t)
{
  const GgufTensor *const *p = (const GgufTensor *const *)L;
  const size_t n = sizeof(*L) / sizeof(*p);
  for (size_t i = 0; i < n; i++)
    if (p[i] == t)
      return true;
  return false;
}

uint64_t hy4_stage_moe_bytes(const Hy4Forward *f)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  uint64_t b = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (l >= g->n_dense)
    {
      const Hy4Layer *L = &w->layer[l];
      if (L->exp_gate)
        b += L->exp_gate->bytes;
      if (L->exp_up)
        b += L->exp_up->bytes;
      if (L->exp_down)
        b += L->exp_down->bytes;
    }
  return b;
}

static bool not_resident(const GgufTensor *t, void *arg)
{
  const Hy4Forward *f = (const Hy4Forward *)arg;
  const Hy4Weights *w = f->w;
  if (!resident(w, t) || routed_expert(w, t))
    return true;
  if (t == w->embed)
    return !(f->is_primary || (f->is_last && f->want_dfly));
  if (t == w->output)
    return f->skip_output || !(f->is_primary || (f->is_last && f->want_dfly));
  if (t == w->out_hc_fn || t == w->out_hc_scale || t == w->out_hc_base || t == w->output_norm)
    return !f->is_last;
  for (int l = 0; l < w->geo.n_layers; l++)
    if (hy4_tensor_in_layer(&w->layer[l], t))
      return l < f->layer_lo || l >= f->layer_hi;
  return !f->is_primary;
}

static int ram_span_cmp(const void *a, const void *b)
{
  const Hy4RamBatch *sa = (const Hy4RamBatch *)a, *sb = (const Hy4RamBatch *)b;
  if (sa->lo != sb->lo)
    return sa->lo < sb->lo ? -1 : 1;
  return sa->hi < sb->hi ? -1 : (sa->hi > sb->hi ? 1 : 0);
}

static void destroy_stage_sync(Hy4Forward *f)
{
  if (f->stage_start_ev)
    (void)hipEventDestroy((hipEvent_t)f->stage_start_ev), f->stage_start_ev = NULL;
  for (int i = 0; i < 2; i++)
  {
    if (f->copy_done_ev[i])
      (void)hipEventDestroy((hipEvent_t)f->copy_done_ev[i]), f->copy_done_ev[i] = NULL;
    if (f->comp_done_ev[i])
      (void)hipEventDestroy((hipEvent_t)f->comp_done_ev[i]), f->comp_done_ev[i] = NULL;
  }
  if (f->copy_st)
    (void)hipStreamDestroy((hipStream_t)f->copy_st), f->copy_st = NULL;
}

/* Precompute contiguous per-layer [lo, hi) DMA batches covering every Tier-1 pinned RAM expert on discrete GPUs.
   Every batch fits inside f->moe_stage_vram_cap (each of 2 ping-pong slots), preserves 256 B alignment, and never
   splits an expert's 3 parts. */
static void build_ram_batches(Hy4Forward *f, uint32_t ML, uint32_t E)
{
  if (!ledger_is_discrete(f->ledger) || !f->whole || f->w4a4_experts || !ML || !E)
    return;
  const uint64_t rlo = f->ex.slots ? (uint64_t)(uintptr_t)host_slots_base(f->ex.slots) : 0;
  const uint64_t rlen = f->ex.slots ? host_slots_bytes(f->ex.slots) : 0;
  if (!rlo || !rlen)
  {
    /* All experts fit in Tier-0 VRAM on this discrete GPU (zero Tier-1 host RAM spill). */
    for (uint32_t ml = 0; ml < ML; ml++)
      f->ram_vram_cnt[ml] = E;
    return;
  }
  if (!f->h_tab || !f->moe_stage_vram[0] || !f->moe_stage_vram[1] || !f->moe_stage_vram_cap ||
      rlo > UINT64_MAX - rlen)
    return;
  const uint64_t rhi = rlo + rlen;
  const uint64_t cap = f->moe_stage_vram_cap;
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  const uint32_t D0 = (uint32_t)g->n_dense, K = (uint32_t)g->n_used;

  Hy4RamBatch *spans = malloc((size_t)E * sizeof *spans);
  Hy4RamBatch *layer_b = malloc((size_t)E * sizeof *layer_b);
  Hy4RamBatch *all_b = NULL;
  uint32_t all_n = 0, all_cap = 0;
  if (!spans || !layer_b)
  {
    free(spans), free(layer_b);
    return;
  }

  f->ram_lo = rlo, f->ram_hi = rhi;
  for (uint32_t ml = 0; ml < ML; ml++)
  {
    const Hy4Layer *L = &w->layer[D0 + f->moe_slot0 + ml];
    if (!L->exp_gate || !L->exp_up || !L->exp_down || (L->exp_gate->bytes % E) || (L->exp_up->bytes % E) ||
        (L->exp_down->bytes % E))
      continue;
    const uint64_t pb[3] = {L->exp_gate->bytes / E, L->exp_up->bytes / E, L->exp_down->bytes / E};
    const size_t base = (size_t)ml * 3u * E;
    uint32_t ns = 0, nv = 0;
    bool ok_layer = true;
    for (uint32_t e = 0; e < E; e++)
    {
      const uint64_t p0 = (uint64_t)(uintptr_t)f->h_tab[base + e];
      const uint64_t p1 = (uint64_t)(uintptr_t)f->h_tab[base + E + e];
      const uint64_t p2 = (uint64_t)(uintptr_t)f->h_tab[base + 2u * E + e];
      const bool in0 = p0 >= rlo && p0 < rhi;
      const bool in1 = p1 >= rlo && p1 < rhi;
      const bool in2 = p2 >= rlo && p2 < rhi;
      if (!in0 && !in1 && !in2)
      {
        nv++;
        continue;
      }
      if (!(in0 && in1 && in2))
      {
        ok_layer = false;
        break;
      }
      uint64_t lo = p0 < p1 ? p0 : p1;
      if (p2 < lo)
        lo = p2;
      lo = rlo + ((lo - rlo) & ~255ull);
      uint64_t hi = p0 + pb[0];
      if (p1 + pb[1] > hi)
        hi = p1 + pb[1];
      if (p2 + pb[2] > hi)
        hi = p2 + pb[2];
      if (hi > rhi || hi - lo > cap)
      {
        ok_layer = false;
        break;
      }
      spans[ns++] = (Hy4RamBatch){lo, hi, 1u};
    }
    if (!ok_layer || !ns)
    {
      if (ok_layer && !ns && nv == E)
        f->ram_vram_cnt[ml] = nv;
      continue;
    }
    qsort(spans, ns, sizeof *spans, ram_span_cmp);
    uint32_t nb = 0;
    uint64_t cur_lo = spans[0].lo, cur_hi = spans[0].hi;
    uint32_t cur_n = spans[0].n_exp;
    for (uint32_t i = 1; i < ns; i++)
    {
      const uint64_t next_hi = spans[i].hi > cur_hi ? spans[i].hi : cur_hi;
      const uint64_t gap = spans[i].lo > cur_hi ? spans[i].lo - cur_hi : 0;
      if (next_hi - cur_lo <= cap && gap <= (16ull << 20))
      {
        cur_hi = next_hi;
        cur_n += spans[i].n_exp;
      }
      else if (spans[i].lo >= cur_hi)
      {
        layer_b[nb++] = (Hy4RamBatch){cur_lo, cur_hi, cur_n};
        cur_lo = spans[i].lo, cur_hi = spans[i].hi, cur_n = spans[i].n_exp;
      }
      else
      {
        ok_layer = false;
        break;
      }
    }
    if (!ok_layer)
      continue;
    layer_b[nb++] = (Hy4RamBatch){cur_lo, cur_hi, cur_n};

    /* Verify every RAM expert in layer ml lands in exactly one batch with all 3 parts fully contained */
    for (uint32_t e = 0; e < E && ok_layer; e++)
    {
      const uint64_t p0 = (uint64_t)(uintptr_t)f->h_tab[base + e];
      if (p0 < rlo || p0 >= rhi)
        continue;
      const uint64_t p1 = (uint64_t)(uintptr_t)f->h_tab[base + E + e];
      const uint64_t p2 = (uint64_t)(uintptr_t)f->h_tab[base + 2u * E + e];
      uint32_t hits = 0;
      for (uint32_t bi = 0; bi < nb; bi++)
        if (p0 >= layer_b[bi].lo && p0 < layer_b[bi].hi)
        {
          hits++;
          if (p0 + pb[0] > layer_b[bi].hi || p1 < layer_b[bi].lo || p1 + pb[1] > layer_b[bi].hi ||
              p2 < layer_b[bi].lo || p2 + pb[2] > layer_b[bi].hi)
            ok_layer = false;
        }
      if (hits != 1u)
        ok_layer = false;
    }
    if (!ok_layer)
      continue;
    if (all_n + nb > all_cap)
    {
      const uint32_t nc = (all_n + nb) < 64u ? 64u : (all_n + nb) * 2u;
      Hy4RamBatch *tmp = realloc(all_b, (size_t)nc * sizeof *all_b);
      if (!tmp)
        break;
      all_b = tmp, all_cap = nc;
    }
    f->ram_batch_off[ml] = all_n;
    f->ram_batch_cnt[ml] = nb;
    f->ram_vram_cnt[ml] = nv;
    memcpy(all_b + all_n, layer_b, (size_t)nb * sizeof *layer_b);
    all_n += nb;
  }
  free(spans), free(layer_b);
  if (!all_n)
  {
    free(all_b);
    return;
  }
  Q4xExpertBounds max_bd;
  q4x_expert_bounds(f->chunk_tokens * K, E, &max_bd);
  const uint32_t ent = max_bd.entries;
  bool sync_ok = ent > 0u &&
                 hipStreamCreateWithFlags((hipStream_t *)&f->copy_st, hipStreamNonBlocking) == hipSuccess &&
                 hipEventCreateWithFlags((hipEvent_t *)&f->stage_start_ev, hipEventDisableTiming) == hipSuccess;
  for (int i = 0; sync_ok && i < 2; i++)
    sync_ok = hipEventCreateWithFlags((hipEvent_t *)&f->copy_done_ev[i], hipEventDisableTiming) == hipSuccess &&
              hipEventCreateWithFlags((hipEvent_t *)&f->comp_done_ev[i], hipEventDisableTiming) == hipSuccess;
  if (!sync_ok || !hy4_alloc(&f->bufs, &f->stage_ptr_d[0], (uint64_t)ent * sizeof(void *)) ||
      !hy4_alloc(&f->bufs, &f->stage_ptr_d[1], (uint64_t)ent * sizeof(void *)) ||
      !hy4_alloc(&f->bufs, &f->stage_ptr_d[2], (uint64_t)ent * sizeof(void *)) ||
      !hy4_alloc(&f->bufs, &f->stage_cnt_d, (uint64_t)ent * sizeof(int32_t)) ||
      !hy4_alloc(&f->bufs, &f->stage_xg_d, (uint64_t)ent * sizeof(uint32_t)) ||
      !hy4_alloc(&f->bufs, &f->stage_yg_d, (uint64_t)ent * sizeof(uint32_t)) ||
      !hy4_alloc(&f->bufs, &f->stage_xd_d, (uint64_t)ent * sizeof(uint32_t)) ||
      !hy4_alloc(&f->bufs, &f->stage_yd_d, (uint64_t)ent * sizeof(uint32_t)))
  {
    destroy_stage_sync(f);
    ledger_clear_why(f->ledger);
    (void)hipGetLastError();
    free(all_b);
    for (uint32_t ml = 0; ml < ML; ml++)
      if (f->ram_batch_cnt[ml] > 0u)
        f->ram_batch_cnt[ml] = 0u, f->ram_vram_cnt[ml] = 0u;
    return;
  }
  f->ram_batches = all_b;
  f->stage_entries = ent;
}

/* Routed experts behind the membrane; budget == 0 requests the minimum (one layer's experts) per forward.h */
bool hy4_experts(Hy4Forward *f, uint64_t budget, char *err)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  const uint32_t E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used, D0 = (uint32_t)g->n_dense;
  const uint32_t total_ml = g->n_layers > g->n_dense ? (uint32_t)(g->n_layers - g->n_dense) : 0u;
  const int lo = f->layer_lo > g->n_dense ? f->layer_lo : g->n_dense;
  const int hi = f->layer_hi > lo ? f->layer_hi : lo;
  const uint32_t ML = (uint32_t)(hi - lo);
  f->n_moe_slots = ML;
  f->moe_slot0 = lo > g->n_dense ? (uint32_t)(lo - g->n_dense) : 0u;
  if (!ML)
  {
    f->whole = true;
    if (f->is_primary && total_ml > 0u)
    {
      if (!(f->picks_all = calloc((size_t)total_ml * E, sizeof *f->picks_all)))
        return osmos_fail(err, "out of memory (expert pick counters)");
    }
    return true;
  }
  ExpertTensors t[HY4_MAX_LAYERS];
  for (uint32_t l = 0; l < ML; l++)
  {
    const Hy4Layer *L = &w->layer[D0 + f->moe_slot0 + l];
    t[l] = (ExpertTensors){L->exp_gate, L->exp_up, L->exp_down, false, false};
  }
  const uint64_t *stage_picks = f->picks ? f->picks + (size_t)f->moe_slot0 * E : NULL;
  bool ok = true;
  if (f->int4 && !f->int4_dense)
  {
    const uint64_t picks_b = (uint64_t)ML * (uint64_t)E * 4u + GPU_BUFS_PAD;
    ok = experts_try_w4a4_tensors(w->model, t, ML, E, K, 0, budget, f->fixed_bytes, picks_b, f->ledger, &f->bufs, f->st,
                                  &f->ex.w4, &f->exp_tab, NULL, &f->w4a4_experts, err);
    if (ok && f->w4a4_experts)
    {
      f->whole = true;
      f->pinned_bytes = 0;
    }
  }
  if (ok && !f->w4a4_experts)
  {
    const uint32_t nl = f->lanes ? f->lanes : 1u;
    const uint64_t vres = (uint64_t)nl * hy4_seq_vram_bytes(f) + (256ull << 20);
    const ExpertsSetup s = {w->model, t, ML, E, budget, f->fixed_bytes, OSMOS_EXPERT_READERS, f->ledger, &f->bufs,
                            &f->xfds, &f->ex, &f->pinned_bytes, &f->whole, &f->exp_tab, &f->h_tab, &f->h_ex,
                            stage_picks, false, vres, false};
    ok = experts_setup_tensors(&s, err);
  }
  if (!ok)
    return false;
  const size_t np_host = f->is_primary ? (size_t)total_ml * E : (size_t)ML * E;
  const size_t np_dev = (size_t)ML * E;
  if (!(f->picks_all = calloc(np_host ? np_host : 1u, sizeof *f->picks_all)))
    return osmos_fail(err, "out of memory (expert pick counters)");
  if (f->whole && (!hy4_alloc(&f->bufs, &f->picks_d, np_dev * 4u) || hipMemset(f->picks_d, 0, np_dev * 4u) != hipSuccess))
    return gpu_fail_alloc(f->ledger, err, "hy4: GPU memory refused (expert pick counters)");
  build_ram_batches(f, ML, E);
  return true;
}

static bool hy4_w4_will_take(const Hy4Forward *f, const GgufTensor *t)
{
  if (!f->int4 || !t || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX ||
      !w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return false;
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const Hy4Layer *L = &w->layer[l];
    if (t == L->q_a || t == L->gate || t == L->q_b)
      return true;
    if (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down))
      return true;
    if (l >= g->n_dense &&
        (t == L->routed_down || t == L->routed_up || t == L->sh_gate || t == L->sh_up || t == L->sh_down))
      return true;
  }
  return false;
}

/* Keep MLA KV/absorption/indexer weights (kv_a, k_b, v_b, ix_*), HC/Engram, routers, routed_down, embed, and norms
   in source precision; quantize q_a, q_b, gate, out, dense/shared FFN, routed_up, and output. */
static bool hy4_dq_eligible(const Hy4Forward *f, const GgufTensor *t)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  if (!t || t->n_dims != 2 || t == w->embed)
    return false;
  if (!f->skip_output && (f->is_primary || (f->is_last && f->want_dfly)) && t == w->output)
    return true;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const Hy4Layer *L = &w->layer[l];
    if (t == L->q_a || t == L->q_b || t == L->gate || t == L->out)
      return true;
    if (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down))
      return true;
    if (l >= g->n_dense && (t == L->routed_up || t == L->sh_gate || t == L->sh_up || t == L->sh_down))
      return true;
  }
  return false;
}

static uint32_t hy4_dq_policy(const GgufTensor *t, void *arg)
{
  const Hy4Forward *f = (const Hy4Forward *)arg;
  if (f->dq_mode == OSMOS_DQ_NONE || !hy4_dq_eligible(f, t) || hy4_w4_will_take(f, t))
    return 0u;
  return osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]);
}

static void mark_w4(const Hy4Forward *f, const Gguf *m, bool *want, const GgufTensor *t)
{
  if (t && t >= m->tensors && t < m->tensors + m->n_tensors && !hy4_dq_type(f, t))
    want[t - m->tensors] = true;
}

static bool repack_dense_w4a4(Hy4Forward *f, char *err)
{
  if (!f->int4)
    return true;
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  const Gguf *m = w->model;
  bool *want = calloc(m->n_tensors ? m->n_tensors : 1, sizeof *want);
  f->w4_m = calloc(m->n_tensors ? m->n_tensors : 1, 1);
  if (!want || !f->w4_m)
    return free(want), osmos_fail(err, "out of memory (W4A4 dense mask)");
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const Hy4Layer *L = &w->layer[l];
    /* Keep state-boundary projections (MLA KV writer kv_a, post-attention out, and sparse indexer ix_k/ix_q_b)
       in source precision; run q_a/q_b/gate and dense/MoE FFN in W4A4 */
    mark_w4(f, m, want, L->q_a), mark_w4(f, m, want, L->gate), mark_w4(f, m, want, L->q_b);
    if (l < g->n_dense)
      mark_w4(f, m, want, L->ffn_gate), mark_w4(f, m, want, L->ffn_up), mark_w4(f, m, want, L->ffn_down);
    else
    {
      mark_w4(f, m, want, L->routed_down), mark_w4(f, m, want, L->routed_up);
      mark_w4(f, m, want, L->sh_gate), mark_w4(f, m, want, L->sh_up), mark_w4(f, m, want, L->sh_down);
    }
  }
  const bool ok = gpu_repack_w4a4_table(f->ledger, m, f->dev, want, NULL, f->w4_m, &f->w4_dense_delta, f->st, err);
  free(want);
  return ok;
}

bool hy4_upload(Hy4Forward *f, char *err)
{
  const bool ok = gpu_upload_table_dq(f->ledger, f->w->model, GPU_READ_PIECE, not_resident, f,
                                      f->dq_mode != OSMOS_DQ_NONE ? hy4_dq_policy : NULL, f, f->dq_calib, f->st,
                                      &f->dev, &f->dq_m, &f->dq_stats, err);
  f->dq_calib = NULL;
  return ok && repack_dense_w4a4(f, err);
}

bool hy4_joints_make(Hy4Forward *f, uint32_t *most)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t ql = (uint32_t)g->q_lora, row = (uint32_t)(g->kv_lora + g->rope_dim), vd = (uint32_t)g->v_dim;
  const uint32_t qk = (uint32_t)(g->nope_dim + g->rope_dim);
  const uint32_t ID = (uint32_t)g->ix_dim, IH = (uint32_t)g->ix_heads, E = (uint32_t)g->n_experts;
  const uint32_t lat = (uint32_t)g->latent, sh = (uint32_t)(g->ff_exp * g->n_shexp), ff = (uint32_t)g->n_ff;
  if (!(f->joints = calloc(3 * (size_t)g->n_layers * GPU_JOINT_MAX, sizeof *f->joints)))
    return false;
  uint32_t n_joints = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const Hy4Layer *L = &f->w->layer[l];
    const bool sw = g->sliding[l];
    const uint32_t H = (uint32_t)g->n_heads[l];
    const GgufTensor *a[5] = {L->q_a, L->kv_a, L->gate, sw ? NULL : L->ix_k, sw ? NULL : L->ix_proj};
    const uint32_t ar[5] = {ql, row, H * vd, ID, IH};
    const GgufTensor *qb[2] = {L->q_b, L->ix_q_b};
    const uint32_t qbr[2] = {H * qk, IH * ID};
    const GgufTensor *d[4] = {L->router, L->routed_down, L->sh_gate, L->sh_up};
    const uint32_t dr[4] = {E, lat, sh, sh};
    const GgufTensor *dd[2] = {L->ffn_gate, L->ffn_up};
    const uint32_t ddr[2] = {ff, ff};
    if (!gpu_joint_build_dq(&f->bufs, f->ledger, f->w->model, f->dev, f->in_joint, f->w4_m, f->dq_m, a, ar, 5,
                            &f->j_attn[l], f->joints, &n_joints) ||
        (!sw && !gpu_joint_build_dq(&f->bufs, f->ledger, f->w->model, f->dev, f->in_joint, f->w4_m, f->dq_m, qb, qbr, 2,
                                    &f->j_qb[l], f->joints, &n_joints)) ||
        !(l < g->n_dense
              ? gpu_joint_build_dq(&f->bufs, f->ledger, f->w->model, f->dev, f->in_joint, f->w4_m, f->dq_m, dd, ddr, 2,
                                   &f->j_ffn[l], f->joints, &n_joints)
              : gpu_joint_build_dq(&f->bufs, f->ledger, f->w->model, f->dev, f->in_joint, f->w4_m, f->dq_m, d, dr, 4,
                                   &f->j_ffn[l], f->joints, &n_joints)))
      return false;
    *most = f->j_attn[l].total > *most ? f->j_attn[l].total : *most;
    *most = f->j_ffn[l].total > *most ? f->j_ffn[l].total : *most;
  }
  return true;
}

/* Adopt already-F32 iHC mixes directly (zero D2D copy / sync); dequantize quantized mixes asynchronously on f->st */
bool hy4_as_f32(Hy4Forward *f, const GgufTensor *t, float **out, bool *needs_sync)
{
  if (t->type == QTYPE_F32)
  {
    *out = (float *)hy4_dev(f, t);
    return *out != NULL;
  }
  const uint64_t n = t->dims[0] * t->dims[1];
  if (!hy4_alloc(&f->bufs, out, n * F))
    return false;
  if (!quant_dequant(t->type, hy4_dev(f, t), n, *out, f->st))
    return false;
  *needs_sync = true;
  return true;
}

bool hy4_freqs(Hy4Forward *f, float base, uint32_t dim, float **out)
{
  float h[HY4_GEO_MAX_ROPE];
  if (!dim || (dim & 1u) || dim / 2 > HY4_GEO_MAX_ROPE || !(base > 0.0f) || !isfinite(base))
    return false;
  for (uint32_t i = 0; i < dim / 2; i++)
  {
    const float p = powf(base, (float)(2 * i) / (float)dim);
    h[i] = p > 0.0f ? 1.0f / p : INFINITY;
    if (!isfinite(h[i]))
      return false;
  }
  return hy4_alloc(&f->bufs, out, dim / 2 * F) && hipMemcpy(*out, h, dim / 2 * F, hipMemcpyHostToDevice) == hipSuccess;
}

bool hy4_engram_reader(Hy4Forward *f, const int *fds, char *err)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  EngramShape shape;
  char eerr[OSMOS_ERR] = "";
  if (!hy4_engram_shape(w, &shape, err))
    return false;
  if (!(f->eg = engram_create_shape(&shape, eerr)))
    return osmos_fail(err, "%s", eerr);
  const GgufKv *offs = gguf_kv(w->model, "hy_v4_flash.ple.head_offsets");
  const int cols = (g->engram_ngram - 1) * g->engram_heads;
  for (int e = 0; e < g->n_engram; e++)
  {
    int64_t v = 0;
    if (!offs || !gguf_int(offs, (size_t)e * cols, &v) || v < 0)
      return osmos_fail(err, "hy_v4_flash.ple.head_offsets: an Engram layer's first row");
    f->eg_first[e] = (uint64_t)v;
  }
  const GgufTensor *t = w->engram_table;
  const int fd = fds[t->file];
  if (fd < 0 || !t->dims[1] || (t->bytes % t->dims[1]) != 0)
    return osmos_fail(err, "hy4: invalid Engram table descriptor or row stride");
  f->eg_row_bytes = t->bytes / t->dims[1];
  if (f->eg_row_bytes > UINT32_MAX)
    return osmos_fail(err, "hy4: Engram row bytes overflow uint32");
  const uint64_t one = (uint64_t)f->max_tokens * (uint64_t)cols;
  const uint64_t rows = one * (uint64_t)g->n_engram;
  const bool ok =
      (f->eg_read = rowread_create_cached(HY4_ROW_THREADS, (uint32_t)f->eg_row_bytes, ROWREAD_CACHE_DEFAULT)) &&
      (f->eg_off = malloc(rows * 8)) &&
      gpu_bufs_host_portable(&f->bufs, f->ledger, &f->eg_stage, rows * f->eg_row_bytes);
  f->eg_rs = (RowStream){f->eg_read, fd, f->eg_off, f->eg_stage, f->eg_row_bytes, 0, 0, false};
  if (!ok)
    return gpu_fail_alloc(f->ledger, err, "out of memory (the Engram rows' buffers)");
  return true;
}

void hy4_engram_advise_random(const Hy4Forward *f)
{
#if defined(__linux__)
  if (!f || !f->eg_read || f->eg_rs.fd < 0 || !f->w || !f->w->engram_table)
    return;
  for (uint32_t d = 0; d < f->n_stages; d++)
    if (!f->stages[d] || !f->stages[d]->whole)
      return;
  const GgufTensor *t = f->w->engram_table;
  (void)posix_fadvise(f->eg_rs.fd, (off_t)t->offset, (off_t)t->bytes, POSIX_FADV_RANDOM);
#else
  (void)f;
#endif
}
