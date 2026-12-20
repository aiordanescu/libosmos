/* Mistral 5 forward lifecycle (osmos/m5/forward.h): creation, experts, identity, stats & teardown */
#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/upload.h"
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

bool m5_seen(M5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain(f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

static bool setup_experts(M5Forward *f, uint64_t budget, const uint64_t *picks, char *err)
{
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  const uint32_t E = (uint32_t)g->n_experts;
  const uint32_t ml = (uint32_t)g->n_moe + (f->has_mtp ? 1u : 0u);
  f->n_moe_slots = ml;
  if (!ml)
    return f->whole = true, true;
  ExpertTensors t[M5_MAX_LAYERS + 1];
  uint32_t k = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (g->ffn_kind[l] == M5_FFN_MOE)
      t[k++] = (ExpertTensors){NULL, w->layer[l].moe.exp_up, w->layer[l].moe.exp_down, false, true};
  if (f->has_mtp)
    t[k++] = (ExpertTensors){NULL, w->mtp.moe.exp_up, w->mtp.moe.exp_down, false, true};
  if (f->int4 && !f->int4_dense)
  {
    const uint64_t picks_b = (uint64_t)ml * (uint64_t)E * 4u + GPU_BUFS_PAD;
    if (!experts_try_w4a4_tensors(w->model, t, ml, E, (uint32_t)g->n_used, 0, budget, f->fixed_bytes, picks_b, f->ledger, &f->bufs, f->st,
                                  &f->ex.w4, &f->exp_tab, &f->h_tab, &f->w4a4_experts, err))
      return false;
    if (f->w4a4_experts)
      f->whole = true;
  }
  if (!f->w4a4_experts)
  {
    const ExpertsSetup s = {w->model, t, ml, E, budget, f->fixed_bytes, M5_EXPERT_READERS, f->ledger, &f->bufs,
                            &f->xfds, &f->ex, &f->pinned_bytes, &f->whole, &f->exp_tab, &f->h_tab, &f->h_ex, picks,
                            false};
    if (!experts_setup_tensors(&s, err))
      return false;
  }
  const size_t np = (size_t)ml * E;
  if (!(f->picks_all = calloc(np, sizeof *f->picks_all)))
    return osmos_fail(err, "out of memory (expert pick counters)");
  if (f->whole && (!m5_alloc(&f->bufs, &f->picks_d, np * 4u) || hipMemset(f->picks_d, 0, np * 4u) != hipSuccess))
    return gpu_fail_alloc(f->ledger, err, "m5: GPU memory refused (expert pick counters)");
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
  }
  if (f->int4)
    h = fnv_u64(0x5734413400000001ull | (f->w4a4_experts ? 2ull : 0ull), h);
  return h;
}

void m5_forward_destroy(M5Forward *f)
{
  if (!f)
    return;
  if (f->st)
    (void)gpu_stream_drain(f->st);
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
  kv_pool_destroy(f->kv_pool);
  gpu_bufs_free(&f->bufs);
  free(f->slot), free(f->last_tok), free(f->last_spans), free(f->h_sidx), free(f->h_rcnt), free(f->rkey);
  free(f->h_rgidx), free(f->h_rhidx), free(f->moe_build);
  free(f->h_estart), free(f->h_by), free(f->h_run), free(f->h_ent);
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

  M5Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->w = w, f->ledger = o->ledger, f->bufs.ledger = o->ledger;
  f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  f->x16_tokens = o->max_tokens < MM_X16_ROWS_MAX ? o->max_tokens : MM_X16_ROWS_MAX;
  f->int4 = o->int4;
  f->int4_dense = o->int4_dense;
  f->q8 = !o->no_int8 && q8_enabled();
  f->vision = o->vision;
  f->has_mtp = !o->no_mtp && g->mtp_layers > 0 && g->mtp_depth > 0;
  f->draft_depth = !o->no_draft_depth;
  f->mtp_depth = f->has_mtp ? M5_MTP_BLOCK : 0u;
  f->d_conv = (uint32_t)(g->gdp_qk_heads * g->gdp_qk_dim + g->gdp_qk_heads * g->gdp_householder * g->gdp_qk_dim +
                         g->gdp_v_heads * g->gdp_householder * g->gdp_v_dim);

  uint32_t kvt = o->kv_tokens;
  if (o->kv_bytes && !kv_tokens_from_bytes(o->kv_bytes, m5_kv_page_bytes(g, f->has_mtp), &kvt, err))
    return m5_forward_destroy(f), NULL;

  /* default stream flags (0): synchronizes with stream-0 hipMemset/hipMemcpy in gpu_bufs/gpu_upload/state_parts */
  bool ok = (hipStreamCreateWithFlags((hipStream_t *)&f->st, 0) == hipSuccess ||
             osmos_fail(err, "m5: stream not created")) &&
            ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "m5: wait event not created")) &&
            m5_resident_load(f, err) && m5_bufs_make(f, kvt, err);
  if (ok)
  {
    const uint64_t raw_fixed = gpu_table_bytes(w->model, f->dev, f->in_joint) +
                               (w->overlay ? gpu_table_bytes(w->overlay, f->ov_dev, f->in_joint_ov) : 0) +
                               f->repack_extra + f->bufs.bytes;
    f->fixed_bytes = (uint64_t)((int64_t)raw_fixed + f->w4_dense_delta);
  }
  const uint64_t bufs_before = f->bufs.bytes;
  const uint64_t budget = o->budget == FIT_BUDGET_NOW ? experts_fit_now(f->ledger, f->fixed_bytes) : o->budget;
  ok = ok && setup_experts(f, budget, o->picks, err) && m5_stream_bufs_make(f, err);
  if (ok)
  {
    f->fixed_bytes += (f->bufs.bytes - bufs_before) + f->ex.w4.bytes;
    f->identity = compute_identity(f);
  }
  if (!ok)
    return m5_forward_destroy(f), (err && !*err ? osmos_fail(err, "m5: forward creation failed") : false), NULL;
  return f;
}

M5Forward *m5_forward_create(const M5Weights *w, uint32_t max_ctx, uint32_t max_tokens, char err[OSMOS_ERR])
{
  const M5Options o = {.max_ctx = max_ctx, .max_tokens = max_tokens, .budget = FIT_BUDGET_NOW};
  return m5_forward_create_with(w, &o, err);
}

uint64_t m5_forward_bytes(const M5Forward *f) { return f ? f->fixed_bytes + f->pinned_bytes : 0; }
uint64_t m5_forward_kv_bytes(const M5Forward *f) { return f ? f->kv_bytes : 0; }
uint32_t m5_forward_kv_pages(const M5Forward *f) { return f && f->kv_pool ? kv_pool_total(f->kv_pool) : 0; }
uint32_t m5_forward_kv_used(const M5Forward *f) { return f && f->kv_pool ? kv_pool_used(f->kv_pool) : 0; }
bool m5_forward_kv_full(const M5Forward *f) { return f && f->kv_full; }
bool m5_forward_whole(const M5Forward *f) { return f && f->whole; }
float m5_forward_resident_frac(const M5Forward *f)
{
  return !f ? 0.0f : (f->whole || !f->ex.mem) ? 1.0f : membrane_resident_frac(f->ex.mem);
}
bool m5_forward_has_mtp(const M5Forward *f) { return f && f->has_mtp; }
uint32_t m5_forward_mtp_depth(const M5Forward *f) { return f ? f->mtp_depth : 0; }
uint64_t m5_identity(const M5Forward *f) { return f ? f->identity : 0; }

const uint64_t *m5_forward_picks(const M5Forward *f)
{
  if (!f || !f->picks_all || !f->n_moe_slots)
    return NULL;
  if (f->whole && f->picks_d)
  {
    const size_t np = (size_t)f->n_moe_slots * (size_t)f->w->geo.n_experts;
    uint32_t *tmp = malloc(np * sizeof *tmp);
    if (tmp && gpu_stream_drain(f->st) && hipMemcpy(tmp, f->picks_d, np * sizeof *tmp, hipMemcpyDeviceToHost) == hipSuccess)
    {
      for (size_t i = 0; i < np; i++)
        f->picks_all[i] += tmp[i];
      (void)hipMemset(f->picks_d, 0, np * sizeof *tmp);
    }
    free(tmp);
  }
  return f->picks_all;
}

void m5_forward_waits(const M5Forward *f, uint64_t waits[2], uint64_t wait_ns[2])
{
  MembraneStats st = {0};
  if (f && f->ex.mem)
    membrane_stats(f->ex.mem, &st);
  if (waits)
    waits[0] = st.waits[0], waits[1] = st.waits[1];
  if (wait_ns)
    wait_ns[0] = st.wait_ns[0], wait_ns[1] = st.wait_ns[1];
}

void m5_forward_streamed(const M5Forward *f, uint64_t *streamed, uint64_t *guessed, uint64_t *guess_read)
{
  MembraneStats st = {0};
  if (f && f->ex.mem)
    membrane_stats(f->ex.mem, &st);
  if (streamed)
    *streamed = st.streamed;
  if (guessed)
    *guessed = st.guessed;
  if (guess_read)
    *guess_read = st.guess_read;
}
