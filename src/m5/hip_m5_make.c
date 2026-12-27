/* Mistral 5 forward lifecycle (osmos/m5/forward.h): creation, experts, identity, stats & teardown */
#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "lane.h"
#include "m5_impl.h"
#include "osmos/cpu/q8.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/host_slots.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

bool m5_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool m5_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

void m5_forward_probe(M5Forward *f, OsmosProbe fn, void *arg)
{
  if (f)
    f->probe = fn, f->probe_arg = arg;
}

void m5_forward_tap(M5Forward *f, m5_tap_fn fn, void *arg)
{
  if (!f)
    return;
  f->tap = fn, f->tap_arg = arg;
  for (uint32_t s = 0; s < f->n_stages; s++)
    if (f->stages[s])
      f->stages[s]->tap = fn, f->stages[s]->tap_arg = arg;
}

bool m5_seen(M5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain(f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

void m5_stage_init_fields(M5Forward *f, const M5Weights *w, const M5Options *o, OsmosLedger *ledger, int dev, int lo,
                          int hi, bool primary, bool last)
{
  const M5Geometry *g = &w->geo;
  f->w = w, f->ledger = ledger, f->bufs.ledger = ledger;
  f->device_id = dev, f->layer_lo = lo, f->layer_hi = hi;
  f->is_primary = primary, f->is_last = last;
  f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx, f->lanes = o->lanes;
  f->logit_rows = primary ? (o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens) : 0u;
  f->x16_tokens = o->max_tokens < MM_X16_ROWS_MAX ? o->max_tokens : MM_X16_ROWS_MAX;
  f->int4 = o->int4, f->int4_dense = o->int4_dense;
  f->dq_mode = o->dense_quant;
  f->dq_calib = o->calib;
  f->has_calib = o->calib != NULL;
  f->calib_id = o->calib ? o->calib->identity : 0ull;
  f->q8 = !o->no_int8 && q8_enabled();
  if (ledger)
    f->is_discrete = ledger_is_discrete(ledger);
  else
  {
    GpuDeviceInfo info;
    f->is_discrete = gpu_device_info(dev, &info) && !info.integrated;
  }
  /* On unified APUs (ROCm HSA AQL queues), eager dispatch already overlaps on coherent host-mapped queues while
     hipGraphInstantiate (~30-50 ms per verify shape) and graph node barriers regress multi-lane decode (-1.4% to -3.5%).
     Keep the 64-entry LRU graph cache active for discrete GPUs (PCIe launch latency). */
  if (ledger && !ledger_is_discrete(ledger))
    f->graphs_off = true;
  f->cpu_threads = o->cpu_threads;
  f->vision = primary && o->vision;
  f->kv_q4 = o->kv_q4;
  f->kv_fmt = o->kv_q4 ? M5_KV_Q4_0 : (g->fp8_kv_cache ? M5_KV_FP8 : M5_KV_BF16);
  f->mtp_kv_fmt = o->kv_q4 ? M5_KV_Q4_0 : (g->mtp_fp8_kv ? M5_KV_FP8 : M5_KV_BF16);
  f->has_mtp = primary && !o->no_mtp && g->mtp_layers > 0 && g->mtp_depth > 0;
  f->draft_depth = !o->no_draft_depth;
  f->mtp_depth = f->has_mtp ? M5_MTP_BLOCK : 0u;
  f->d_conv = (uint32_t)(g->gdp_qk_heads * g->gdp_qk_dim + g->gdp_qk_heads * g->gdp_householder * g->gdp_qk_dim +
                         g->gdp_v_heads * g->gdp_householder * g->gdp_v_dim);
  const bool w4_exp = f->int4 && !f->int4_dense;
  uint32_t base = UINT32_MAX, n_moe_local = 0;
  uint64_t moe_b = 0;
  for (int l = lo; l < hi; l++)
    if (g->ffn_kind[l] == M5_FFN_MOE)
    {
      if (base == UINT32_MAX)
        base = (uint32_t)g->moe_idx[l];
      n_moe_local++;
      const GgufTensor *up = w->layer[l].moe.exp_up, *dn = w->layer[l].moe.exp_down;
      moe_b += m5_w4_tensor_bytes(up, w4_exp) + m5_w4_tensor_bytes(dn, w4_exp);
    }
  f->moe_slot_base = base == UINT32_MAX ? 0u : base;
  f->mtp_moe_slot = n_moe_local;
  if (f->has_mtp)
  {
    const GgufTensor *up = w->mtp.moe.exp_up, *dn = w->mtp.moe.exp_down;
    moe_b += m5_w4_tensor_bytes(up, w4_exp) + m5_w4_tensor_bytes(dn, w4_exp);
  }
  f->stage_moe_bytes = moe_b;
}

bool m5_stage_setup_experts(M5Forward *f, uint64_t budget, const uint64_t *picks, char *err)
{
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  const uint32_t E = (uint32_t)g->n_experts;
  ExpertTensors t[M5_MAX_LAYERS + 1];
  uint32_t k = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (g->ffn_kind[l] == M5_FFN_MOE)
      t[k++] = (ExpertTensors){NULL, w->layer[l].moe.exp_up, w->layer[l].moe.exp_down, false, true};
  if (f->has_mtp)
    t[k++] = (ExpertTensors){NULL, w->mtp.moe.exp_up, w->mtp.moe.exp_down, false, true};
  const uint32_t ml = k;
  f->n_moe_slots = ml;
  if (!ml)
  {
    f->whole = true;
    /* Primary still aggregates secondary-stage MoE pick counts even when stage 0 holds only dense/mixer layers */
    if (f->is_primary && (g->n_moe > 0 || f->has_mtp))
    {
      const size_t np_host = (size_t)((uint32_t)g->n_moe + (f->has_mtp ? 1u : 0u)) * E;
      if (!(f->picks_all = calloc(np_host ? np_host : 1u, sizeof *f->picks_all)))
        return osmos_fail(err, "out of memory (expert pick counters)");
    }
    return true;
  }

  uint64_t *stage_picks_own = NULL;
  const uint64_t *stage_picks = picks;
  if (picks && (!f->is_primary || !f->is_last))
  {
    if (!(stage_picks_own = calloc((size_t)ml * E, sizeof *stage_picks_own)))
      return osmos_fail(err, "out of memory (stage expert picks)");
    uint32_t s = 0;
    for (int l = f->layer_lo; l < f->layer_hi; l++)
      if (g->ffn_kind[l] == M5_FFN_MOE)
      {
        memcpy(stage_picks_own + (size_t)s * E, picks + (size_t)g->moe_idx[l] * E, (size_t)E * sizeof(uint64_t));
        s++;
      }
    if (f->has_mtp)
      memcpy(stage_picks_own + (size_t)s * E, picks + (size_t)g->n_moe * E, (size_t)E * sizeof(uint64_t));
    stage_picks = stage_picks_own;
  }

  bool ok = true;
  if (f->int4 && !f->int4_dense)
  {
    const uint64_t picks_b = (uint64_t)ml * (uint64_t)E * 4u + GPU_BUFS_PAD;
    ok = experts_try_w4a4_tensors(w->model, t, ml, E, (uint32_t)g->n_used, 0, budget, f->fixed_bytes, picks_b,
                                  f->ledger, &f->bufs, f->st, &f->ex.w4, &f->exp_tab, &f->h_tab, &f->w4a4_experts, err);
    if (ok && f->w4a4_experts)
      f->whole = true;
  }
  if (ok && !f->w4a4_experts)
  {
    const uint32_t nl = f->lanes ? f->lanes : 1u;
    const uint64_t vres = (uint64_t)nl * m5_seq_vram_bytes(f) + (128ull << 20);
    const bool planes = m5_takes_planes(f, t);
    const ExpertsSetup s = {w->model, t, ml, E, budget, f->fixed_bytes, OSMOS_EXPERT_READERS, f->ledger, &f->bufs,
                            &f->xfds, &f->ex, &f->pinned_bytes, &f->whole, &f->exp_tab, &f->h_tab, &f->h_ex,
                            stage_picks, false, vres, planes};
    ok = experts_setup_tensors(&s, err) && (!planes || !f->whole || m5_pack_down(f, err));
  }
  free(stage_picks_own);
  if (!ok)
    return false;
  const size_t np_host = f->is_primary ? (size_t)((uint32_t)g->n_moe + (f->has_mtp ? 1u : 0u)) * E : (size_t)ml * E;
  const size_t np_dev = (size_t)ml * E;
  if (!(f->picks_all = calloc(np_host ? np_host : 1u, sizeof *f->picks_all)))
    return osmos_fail(err, "out of memory (expert pick counters)");
  if (f->whole && (!m5_alloc(&f->bufs, &f->picks_d, np_dev * 4u) || hipMemset(f->picks_d, 0, np_dev * 4u) != hipSuccess))
    return gpu_fail_alloc(f->ledger, err, "m5: GPU memory refused (expert pick counters)");

  /* Optional CPU offload lane for Tier-1 pinned-RAM routed experts on discrete GPUs (--cpu-threads N) */
  if (f->cpu_threads > 0 && ledger_is_discrete(f->ledger) && f->whole && f->ex.slots && f->h_tab && f->q8 &&
      !f->w4a4_experts && (uint32_t)g->latent_dim % 256u == 0u && (uint32_t)g->ff_exp % 256u == 0u && cpu_q8_ready())
  {
    const uintptr_t rlo = (uintptr_t)host_slots_base(f->ex.slots);
    const uintptr_t rhi = rlo + (uintptr_t)host_slots_bytes(f->ex.slots);
    uint32_t max_t = g->n_used > 0 ? M5_CPU_MAX_ROWS / (uint32_t)g->n_used : 0u;
    if (max_t > M5_CPU_MAX_TOKENS)
      max_t = M5_CPU_MAX_TOKENS;
    if (max_t > f->max_tokens)
      max_t = f->max_tokens;
    const uint32_t max_r = max_t * (uint32_t)g->n_used;
    uint8_t *cslot = (max_r > 0 && max_r <= M5_CPU_MAX_ROWS) ? calloc(ml, 1u) : NULL;
    bool any_cpu = false;
    uint64_t cpu_ex = 0;
    for (uint32_t s = 0; cslot && s < ml; s++)
    {
      if (!lane_q8_type(t[s].up->type) || !lane_q8_type(t[s].down->type))
        continue;
      const void *const *stab = f->h_tab + (size_t)s * 3u * E;
      for (uint32_t e = 0; e < E; e++)
      {
        const uintptr_t addr = (uintptr_t)stab[e];
        if (addr >= rlo && addr < rhi)
          cslot[s] = 1u, any_cpu = true, cpu_ex++;
      }
    }
    if (!any_cpu)
      free(cslot);
    else
    {
      const uint32_t lat = (uint32_t)g->latent_dim, ffe = (uint32_t)g->ff_exp;
      int cores[CPU_LANE_THREADS_MAX];
      const int *pin = cpu_lane_pick_cores(f->cpu_threads, cores) ? cores : NULL;
      f->cpu_slot = cslot;
      f->cpu = cpu_lane_create(f->cpu_threads, pin, max_r, lat, ffe);
      if (!f->cpu)
        return osmos_fail(err, "m5: CPU offload pool failed (%d threads)", f->cpu_threads);
      f->ram_lo = rlo, f->ram_hi = rhi;
      f->cpu_max_tokens = max_t, f->cpu_max_rows = max_r;
      f->cpu_frac = (ml && E) ? (float)((double)cpu_ex / (double)((uint64_t)ml * E)) : 0.0f;
      const bool cok = m5_alloc(&f->bufs, &f->cpu_logit_r, (uint64_t)max_t * E * M5_F) &&
                       m5_alloc(&f->bufs, &f->cpu_rin_d, (uint64_t)max_t * lat * M5_F) &&
                       m5_alloc(&f->bufs, &f->cpu_xq_d, (uint64_t)max_t * lat) &&
                       m5_alloc(&f->bufs, &f->cpu_xqd_d, (uint64_t)max_t * (lat / 32u) * M5_F) &&
                       gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->cpu_idx, &f->cpu_idx_d, (uint64_t)max_r * 4u) &&
                       gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->cpu_wtok, &f->cpu_wtok_d,
                                           (uint64_t)max_r * M5_F) &&
                       m5_pinned(&f->bufs, &f->cpu_rin, (uint64_t)max_t * lat * M5_F) &&
                       gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->cpu_y, &f->cpu_y_dev,
                                           (uint64_t)max_r * lat * M5_F) &&
                       gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->cpu_seq, &f->cpu_seq_dev, sizeof(uint32_t)) &&
                       m5_pinned(&f->bufs, &f->cpu_tab_h, sizeof(M5CpuGpuTab)) &&
                       m5_alloc(&f->bufs, &f->cpu_tab_d, sizeof(M5CpuGpuTab)) &&
                       (f->cpu_x = malloc((size_t)max_r * lat * sizeof(float))) != NULL &&
                       (f->cpu_w = malloc((size_t)max_r * sizeof(float))) != NULL &&
                       (f->cpu_e = malloc((size_t)max_r * sizeof *f->cpu_e)) != NULL;
      if (!cok)
        return gpu_fail_alloc(f->ledger, err, "m5: memory refused (CPU offload lane buffers)");
      *f->cpu_seq = 0u, f->cpu_value = 0u;
    }
  }
  return true;
}

static uint64_t compute_identity(const M5Forward *f)
{
  const M5Geometry *g = &f->w->geo;
  uint64_t h = FNV_SEED;
  h = fnv_u64((uint64_t)g->n_layers, h), h = fnv_u64((uint64_t)g->n_embd, h);
  h = fnv_u64((uint64_t)g->n_vocab, h), h = fnv_u64((uint64_t)g->n_streams, h);
  h = fnv_u64((uint64_t)g->n_heads, h), h = fnv_u64((uint64_t)g->head_dim, h);
  h = fnv_u64((uint64_t)g->ix_heads, h), h = fnv_u64((uint64_t)g->ix_dim, h);
  h = fnv_u64((uint64_t)g->ix_topk, h), h = fnv_u64((uint64_t)g->fp8_kv_cache, h);
  h = fnv_u64((uint64_t)g->gdp_qk_heads, h), h = fnv_u64((uint64_t)g->gdp_qk_dim, h);
  h = fnv_u64((uint64_t)g->gdp_v_dim, h), h = fnv_u64((uint64_t)g->gdp_conv, h);
  h = fnv_u64((uint64_t)g->gdp_householder, h), h = fnv_u64((uint64_t)f->has_mtp, h);
  if (f->mtp_bands) /* the ring's row (hip_m5_state.c) carries its picks */
    h = fnv_u64(((uint64_t)f->mtp_prefix << 32) | f->mtp_bands, h);
  uint32_t dmin_bits = 0;
  memcpy(&dmin_bits, &g->gdp_decay_min, 4);
  h = fnv_u64((uint64_t)dmin_bits, h);
  h = fnv_u64((uint64_t)((g->router_logit_bias ? 1u : 0u) | (g->mtp_shortcut_moe ? 2u : 0u)), h);
  for (int l = 0; l < g->n_layers; l++)
    h = fnv_u64((uint64_t)((g->is_gdp[l] ? 1u : 0u) | ((uint32_t)g->ffn_kind[l] << 2)), h);
  for (int i = 0; i < f->w->model->n_files; i++)
    h = fnv_file(f->w->model->paths[i], h);
  if (f->w->overlay)
  {
    h = fnv_u64((uint64_t)f->w->overlay->n_tensors, h);
    for (int i = 0; i < f->w->overlay->n_files; i++)
      h = fnv_file(f->w->overlay->paths[i], h);
    for (int l = 0; l < g->n_layers; l++)
    {
      const M5Layer *L = &f->w->layer[l];
      if (g->is_gdp[l])
        h = fnv_u64(((uint64_t)L->gdp_decay->type << 16) | ((uint64_t)L->gdp_beta->type << 8) | L->gdp_out->type, h);
      if (g->ffn_kind[l] == M5_FFN_MOE)
        h = fnv_u64(((uint64_t)L->moe.lat_down->type << 8) | L->moe.lat_up->type, h);
    }
  }
  if (f->int4)
    h = fnv_u64(0x5734413400000001ull | (f->w4a4_experts ? 2ull : 0ull), h);
  if (f->kv_q4)
    h = fnv_u64(0x51344B5600000001ull, h);
  if (f->dq_mode != OSMOS_DQ_NONE)
  {
    uint32_t nq5 = 0, nq8 = 0, hits = 0;
    for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
      if (f->stages[d])
        nq5 += f->stages[d]->dq_stats.n_q5k, nq8 += f->stages[d]->dq_stats.n_q8,
            hits += f->stages[d]->dq_stats.calib_hits;
    if (nq5 || nq8)
    {
      h = fnv_u64(0x4451000000000000ull | ((uint64_t)f->dq_mode << 32) | ((uint64_t)nq5 << 16) | nq8, h);
      if (f->has_calib && hits > 0)
        h = fnv_u64(f->calib_id, h);
    }
  }
  if (f->ad.dev_rows)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

void m5_stage_destroy_body(M5Forward *f)
{
  if (!f)
    return;
  if (f->st)
    (void)gpu_stream_drain(f->st);
  cpu_lane_destroy(f->cpu);
  f->cpu = NULL;
  free(f->cpu_x), free(f->cpu_w), free(f->cpu_e), free(f->cpu_slot);
  f->cpu_x = NULL, f->cpu_w = NULL, f->cpu_e = NULL, f->cpu_slot = NULL;
#ifdef OSMOS_HAS_CUDA_GRAPHS
  for (uint32_t i = 0; i < f->n_graphs; i++)
    if (f->graphs[i].exec)
      (void)hipGraphExecDestroy((hipGraphExec_t)f->graphs[i].exec), f->graphs[i].exec = NULL;
  f->n_graphs = 0;
  for (uint32_t i = 0; i < f->n_mtp_graphs; i++)
    if (f->mtp_graphs[i].exec)
      (void)hipGraphExecDestroy((hipGraphExec_t)f->mtp_graphs[i].exec), f->mtp_graphs[i].exec = NULL;
  f->n_mtp_graphs = 0;
#endif
  gpu_event_destroy(f->wait_ev);
  if (f->st)
    hipStreamDestroy((hipStream_t)f->st), f->st = NULL;
  experts_destroy(&f->ex);
  for (int i = 0; f->xfds && i < f->w->model->n_files; i++)
    if (f->xfds[i] >= 0)
      close(f->xfds[i]);
  free(f->xfds);
  free((void *)f->h_tab), free(f->h_ex), free(f->picks_all);
  gpu_free_table(f->ledger, f->w->model, f->dev, f->in_joint);
  if (f->w->overlay)
    gpu_free_table(f->ledger, f->w->overlay, f->ov_dev, f->in_joint_ov);
  free(f->in_joint), free(f->in_joint_ov), free(f->w4_m), free(f->w4_ov);
  free(f->dq_m), free(f->dq_ov);
  f->dq_m = NULL, f->dq_ov = NULL;
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  kv_pool_destroy(f->kv_pool);
  gpu_bufs_free(&f->bufs);
  free(f->slot), free(f->last_tok), free(f->last_spans);
  moe_stage_host_free(&f->moe_sc);
}

void m5_forward_destroy(M5Forward *f)
{
  if (!f)
    return;
  m5_mgpu_destroy_stages(f);
  m5_stage_destroy_body(f);
  free(f);
}

M5Forward *m5_forward_create_with(const M5Weights *w, const M5Options *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !o)
    return osmos_fail(err, "m5: missing weights or options"), NULL;
  const M5Geometry *g = &w->geo;
  if (!o->max_tokens || !o->max_ctx || o->max_tokens > o->max_ctx || o->max_ctx > (uint32_t)INT32_MAX)
    return osmos_fail(err, "m5: invalid max_tokens or max_ctx"), NULL;
  if (g->n_used && (uint64_t)o->max_tokens > (uint64_t)INT32_MAX / (uint64_t)g->n_used)
    return osmos_fail(err, "m5: max_tokens * n_used overflows int32"), NULL;
  if (!m5_geo_kernels_ok(g, err))
    return NULL;
  if (o->int4 && o->no_int8)
    return osmos_fail(err, "m5: --int4 cannot be combined with --no-int8"), NULL;
  if (o->adapter && (o->adapter->n_embd != g->n_embd || o->adapter->n_layers != g->n_layers))
    return osmos_fail(err, "m5: an adapter made for other weights"), NULL;

  M5Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;

  int dev0 = 0;
  if (o->n_devices >= 1u)
  {
    dev0 = o->devices[0];
    if (hipSetDevice(dev0) != hipSuccess)
      return free(f), osmos_fail(err, "m5: hipSetDevice(%d) failed", dev0), NULL;
  }
  else
    (void)hipGetDevice(&dev0);

  const uint32_t n_stages = o->n_devices >= 2u ? o->n_devices : 1u;
  uint32_t layer_lo[OSMOS_MAX_GPUS] = {0}, layer_hi[OSMOS_MAX_GPUS] = {(uint32_t)g->n_layers};
  m5_stage_init_fields(f, w, o, o->ledger, dev0, 0, g->n_layers, true, n_stages == 1u);

  uint32_t kvt = o->kv_tokens;
  if (o->kv_bytes && !kv_tokens_from_bytes(o->kv_bytes, m5_kv_page_bytes_fmt(g, f->has_mtp, f->kv_q4), &kvt, err))
    return m5_forward_destroy(f), NULL;
  const uint32_t kv_pages = kv_pages_for(kvt ? kvt : f->max_ctx, KV_PAGE_TOKENS);

  if (n_stages > 1u)
  {
    if (!m5_mgpu_plan(f, o, kv_pages, layer_lo, layer_hi, err))
      return m5_forward_destroy(f), NULL;
    m5_stage_init_fields(f, w, o, o->ledger, dev0, (int)layer_lo[0], (int)layer_hi[0], true, false);
  }
  f->n_stages = n_stages;
  f->stages[0] = f;

  /* default stream flags (0): synchronizes with stream-0 hipMemset/hipMemcpy in gpu_bufs/gpu_upload/state_parts */
  bool ok = (hipStreamCreateWithFlags((hipStream_t *)&f->st, 0) == hipSuccess ||
             osmos_fail(err, "m5: stream not created")) &&
            ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "m5: wait event not created")) &&
            m5_resident_load(f, err) && m5_bufs_make(f, kvt, err);
  if (ok)
  {
    const uint64_t raw_fixed = gpu_table_bytes_dq(w->model, f->dev, f->in_joint, f->dq_m) +
                               (w->overlay ? gpu_table_bytes_dq(w->overlay, f->ov_dev, f->in_joint_ov, f->dq_ov) : 0) +
                               f->repack_extra + f->bufs.bytes;
    f->fixed_bytes = (uint64_t)((int64_t)raw_fixed + f->w4_dense_delta);
  }
  if (ok && n_stages > 1u)
    ok = m5_mgpu_create_stages(f, o, kvt, layer_lo, layer_hi, err);
  for (uint32_t d = 0; ok && o->adapter && d < n_stages; d++)
  {
    M5Forward *st = f->stages[d];
    if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      ok = osmos_fail(err, "m5: hipSetDevice(%d) failed", st->device_id);
    else if ((ok = osmos_adapter_gpu_upload(o->adapter, &o->adapter_ov, st->ledger, &st->ad, err)))
      st->fixed_bytes += st->ad.bytes;
  }
  if (n_stages > 1u)
    (void)hipSetDevice(f->device_id);

  if (ok)
  {
    uint64_t total_fixed = 0, total_moe = 0;
    for (uint32_t d = 0; d < n_stages; d++)
      total_fixed += f->stages[d]->fixed_bytes, total_moe += f->stages[d]->stage_moe_bytes;
    /* fit-now over several GPUs: each stage's ledger reads the machine's whole host RAM, so the first stage sized
       alone would pin it all and leave the next none - the RAM split between them up front */
    uint64_t ram_cap[OSMOS_MAX_GPUS];
    for (uint32_t d = 0; d < n_stages; d++)
      ram_cap[d] = UINT64_MAX;
    if (o->budget == FIT_BUDGET_NOW && n_stages > 1u)
    {
      OsmosLedger *sl[OSMOS_MAX_GPUS];
      uint64_t sm[OSMOS_MAX_GPUS];
      for (uint32_t d = 0; d < n_stages; d++)
        sl[d] = f->stages[d]->ledger, sm[d] = f->stages[d]->stage_moe_bytes;
      experts_fit_now_split(sl, sm, n_stages, ram_cap);
    }
    for (uint32_t d = 0; ok && d < n_stages; d++)
    {
      M5Forward *st = f->stages[d];
      if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      {
        ok = osmos_fail(err, "m5: hipSetDevice(%d) failed", st->device_id);
        break;
      }
      uint64_t sb = 0;
      if (o->budget == FIT_BUDGET_NOW)
        sb = experts_fit_now_ram(st->ledger, st->fixed_bytes, ram_cap[d]);
      else if (n_stages == 1u)
        sb = o->budget;
      else if (o->budget > 0u)
      {
        const uint64_t extra = o->budget > total_fixed ? o->budget - total_fixed : 0u;
        sb = st->fixed_bytes +
             (total_moe ? (uint64_t)((__uint128_t)extra * st->stage_moe_bytes / total_moe) : 0u);
      }
      const uint64_t bufs_before = st->bufs.bytes;
      ok = m5_stage_setup_experts(st, sb, o->picks, err) && m5_stream_bufs_make(st, err);
      if (ok)
        st->fixed_bytes += (st->bufs.bytes - bufs_before) + st->ex.w4.bytes;
      const uint64_t head_before = st->bufs.bytes;
      ok = ok && m5_head_make(st, sb, err);
      st->fixed_bytes += st->bufs.bytes - head_before;
    }
    if (n_stages > 1u)
      (void)hipSetDevice(f->device_id);
  }
  if (ok)
    f->identity = compute_identity(f);
  if (!ok)
    return m5_forward_destroy(f), (err && !*err ? osmos_fail(err, "m5: forward creation failed") : false), NULL;
  return f;
}

M5Forward *m5_forward_create(const M5Weights *w, uint32_t max_ctx, uint32_t max_tokens, char err[OSMOS_ERR])
{
  const M5Options o = {.max_ctx = max_ctx, .max_tokens = max_tokens, .budget = FIT_BUDGET_NOW};
  return m5_forward_create_with(w, &o, err);
}

uint64_t m5_forward_bytes(const M5Forward *f)
{
  if (!f)
    return 0;
  uint64_t tot = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      tot += f->stages[d]->fixed_bytes + f->stages[d]->pinned_bytes;
  return tot;
}
void m5_forward_adapter_note(const M5Forward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}
uint64_t m5_forward_kv_bytes(const M5Forward *f)
{
  if (!f)
    return 0;
  uint64_t tot = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      tot += f->stages[d]->kv_bytes;
  return tot;
}
uint32_t m5_forward_kv_pages(const M5Forward *f) { return f && f->kv_pool ? kv_pool_total(f->kv_pool) : 0; }
uint32_t m5_forward_kv_used(const M5Forward *f) { return f && f->kv_pool ? kv_pool_used(f->kv_pool) : 0; }
bool m5_forward_kv_full(const M5Forward *f) { return f && f->kv_full; }
bool m5_forward_whole(const M5Forward *f)
{
  if (!f)
    return false;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d] && !f->stages[d]->whole)
      return false;
  return true;
}
float m5_forward_resident_frac(const M5Forward *f)
{
  if (!f)
    return 0.0f;
  if (f->n_stages <= 1u)
    return experts_resident_frac(&f->ex, f->whole);
  double num = 0.0, den = 0.0;
  for (uint32_t d = 0; d < f->n_stages; d++)
  {
    const M5Forward *st = f->stages[d];
    if (!st || !st->n_moe_slots)
      continue;
    num += (double)st->n_moe_slots * (double)experts_resident_frac(&st->ex, st->whole);
    den += (double)st->n_moe_slots;
  }
  return den > 0.0 ? (float)(num / den) : 1.0f;
}
bool m5_forward_has_mtp(const M5Forward *f) { return f && f->has_mtp; }
uint32_t m5_forward_mtp_depth(const M5Forward *f) { return f ? f->mtp_depth : 0; }
uint64_t m5_identity(const M5Forward *f) { return f ? f->identity : 0; }

void m5_forward_extra_mem(const M5Forward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note,
                          size_t note_cap)
{
  MgpuStageMem st[OSMOS_MAX_GPUS];
  const uint32_t ns = f && f->n_stages > 1u ? f->n_stages : 0u;
  for (uint32_t d = 0; d < ns; d++)
  {
    const M5Forward *s = f->stages[d];
    st[d] = (MgpuStageMem){s ? s->device_id : 0, s ? s->layer_lo : 0, s ? s->layer_hi : 0, s ? s->ledger : NULL};
  }
  mgpu_extra_mem(st, ns, vram, ram, held, note, note_cap);
}

void m5_forward_dq_note(const M5Forward *f, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  uint32_t nq5 = 0, nq8 = 0, hits = 0;
  int64_t delta = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
    {
      nq5 += f->stages[d]->dq_stats.n_q5k;
      nq8 += f->stages[d]->dq_stats.n_q8;
      hits += f->stages[d]->dq_stats.calib_hits;
      delta += f->stages[d]->dq_stats.delta_bytes;
    }
  osmos_dq_note(f->dq_mode, nq5, nq8, delta, hits, f->has_calib, out, cap);
}

bool m5_calib_register(const M5Forward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "m5: invalid calibration register arguments");
  if (f->n_stages > 1u)
    return osmos_fail(err, "m5: activation calibration requires a single GPU");
  const M5Weights *w = f->w;
  for (size_t i = 0; i < w->model->n_tensors; i++)
  {
    const GgufTensor *t = &w->model->tensors[i];
    if (!f->dev || !f->dev[i] || t->n_dims != 2 || t == w->embed || t->dims[0] > UINT32_MAX)
      continue;
    if (!calib_tap_add_tensor(tap, t->name, f->dev[i], (uint32_t)t->dims[0], err))
      return false;
  }
  if (w->overlay && f->ov_dev)
    for (size_t i = 0; i < w->overlay->n_tensors; i++)
    {
      const GgufTensor *t = &w->overlay->tensors[i];
      if (!f->ov_dev[i] || t->n_dims != 2 || t == w->embed || t->dims[0] > UINT32_MAX)
        continue;
      if (!calib_tap_add_tensor(tap, t->name, f->ov_dev[i], (uint32_t)t->dims[0], err))
        return false;
    }
  return true;
}

const uint64_t *m5_forward_picks(const M5Forward *f)
{
  if (!f || !f->picks_all)
    return NULL;
  const M5Geometry *g = &f->w->geo;
  const uint32_t E = (uint32_t)g->n_experts;
  const uint32_t n_total = (uint32_t)g->n_moe + (f->has_mtp ? 1u : 0u);
  if (!n_total)
    return NULL;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
  {
    const M5Forward *st = f->stages[d];
    if (!st || !st->n_moe_slots)
      continue;
    if (f->n_stages > 1u && d > 0u)
      (void)hipSetDevice(st->device_id);
    if (st->whole && st->picks_d)
    {
      const size_t np = (size_t)st->n_moe_slots * E;
      uint32_t *tmp = malloc(np * sizeof *tmp);
      if (tmp && gpu_stream_drain(st->st) &&
          hipMemcpy(tmp, st->picks_d, np * sizeof *tmp, hipMemcpyDeviceToHost) == hipSuccess)
      {
        uint32_t s = 0;
        for (int l = st->layer_lo; l < st->layer_hi; l++)
          if (g->ffn_kind[l] == M5_FFN_MOE)
          {
            for (uint32_t e = 0; e < E; e++)
              f->picks_all[(size_t)g->moe_idx[l] * E + e] += tmp[(size_t)s * E + e];
            s++;
          }
        if (st->has_mtp)
          for (uint32_t e = 0; e < E; e++)
            f->picks_all[(size_t)g->n_moe * E + e] += tmp[(size_t)s * E + e];
        (void)hipMemset(st->picks_d, 0, np * sizeof *tmp);
      }
      free(tmp);
    }
    if (d > 0u && st->picks_all)
    {
      uint32_t s = 0;
      for (int l = st->layer_lo; l < st->layer_hi; l++)
        if (g->ffn_kind[l] == M5_FFN_MOE)
        {
          for (uint32_t e = 0; e < E; e++)
          {
            f->picks_all[(size_t)g->moe_idx[l] * E + e] += st->picks_all[(size_t)s * E + e];
            st->picks_all[(size_t)s * E + e] = 0;
          }
          s++;
        }
    }
  }
  if (f->n_stages > 1u)
    (void)hipSetDevice(f->device_id);
  return f->picks_all;
}

void m5_forward_waits(const M5Forward *f, uint64_t waits[2], uint64_t wait_ns[2])
{
  uint64_t w[2] = {0}, ns[2] = {0};
  if (f)
    for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
      if (f->stages[d] && f->stages[d]->ex.mem)
      {
        MembraneStats st = {0};
        membrane_stats(f->stages[d]->ex.mem, &st);
        w[0] += st.waits[0], w[1] += st.waits[1];
        ns[0] += st.wait_ns[0], ns[1] += st.wait_ns[1];
      }
  if (waits)
    waits[0] = w[0], waits[1] = w[1];
  if (wait_ns)
    wait_ns[0] = ns[0], wait_ns[1] = ns[1];
}

void m5_forward_streamed(const M5Forward *f, uint64_t *streamed, uint64_t *guessed, uint64_t *guess_read)
{
  uint64_t s = 0, gu = 0, gr = 0;
  if (f)
    for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
      if (f->stages[d] && f->stages[d]->ex.mem)
      {
        MembraneStats st = {0};
        membrane_stats(f->stages[d]->ex.mem, &st);
        s += st.streamed, gu += st.guessed, gr += st.guess_read;
      }
  if (streamed)
    *streamed = s;
  if (guessed)
    *guessed = gu;
  if (guess_read)
    *guess_read = gr;
}
