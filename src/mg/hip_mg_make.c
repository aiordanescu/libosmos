/* Muse-Glimmer-1.5 forward creation, GPU uniform-Q4_K -> FQ4 repack, identity, and reverse-order teardown */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "mg_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

static uint64_t compute_identity(const MgForward *f)
{
  const MgWeights *w = f->w;
  const MgGeometry *g = &w->geo;
  const uint64_t fields[] = {
      (uint64_t)g->n_layers, (uint64_t)g->n_embd,   (uint64_t)g->n_vocab,    (uint64_t)g->n_ff,
      (uint64_t)g->native_ctx,(uint64_t)g->n_heads, (uint64_t)g->n_kv_heads, (uint64_t)g->head_dim,
      (uint64_t)g->rope_dim, (uint64_t)g->window,   (uint64_t)g->n_swa,      (uint64_t)g->n_global,
      (uint64_t)f->kv_type,  (uint64_t)(f->int4 ? (f->w4a8 ? 3u : 2u) : f->w4a8 ? 1u : 0u),
  };
  uint64_t h = fnv(fields, sizeof fields, FNV_SEED);
  uint32_t fb[5];
  memcpy(&fb[0], &g->rms_eps, 4);
  memcpy(&fb[1], &g->post_norm_eps, 4);
  memcpy(&fb[2], &g->rope_base, 4);
  memcpy(&fb[3], &g->logit_scale, 4);
  memcpy(&fb[4], &g->softcap, 4);
  h = fnv(fb, sizeof fb, h);
  h = fnv(g->is_swa, (size_t)g->n_layers * sizeof g->is_swa[0], h);
  if (f->w4a8)
    h = fnv_u64(FQ4_ACT_NUMERICS, h);
  if (f->dq_mode != OSMOS_DQ_NONE && (f->dq_stats.n_q5k || f->dq_stats.n_q8))
  {
    h = fnv_u64(0x4451000000000000ull | ((uint64_t)f->dq_mode << 32) | ((uint64_t)f->dq_stats.n_q5k << 16) |
                    f->dq_stats.n_q8,
                h);
    if (f->has_calib && f->dq_stats.calib_hits > 0)
      h = fnv_u64(f->calib_hash, h);
  }
  for (int i = 0; i < w->model->n_files; i++)
    h = fnv_file(w->model->paths[i], h);
  if (f->ad.dev_rows)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

typedef struct MgDqCtx
{
  const Gguf *m;
  const bool *dq_want;
  const bool *w4_want;
  bool int4;
  OsmosDenseQuant mode;
} MgDqCtx;

static void mg_mark(const Gguf *m, bool *want, const GgufTensor *t)
{
  if (t && t >= m->tensors && t < m->tensors + m->n_tensors)
    want[t - m->tensors] = true;
}

static uint32_t mg_dq_policy(const GgufTensor *t, void *arg)
{
  const MgDqCtx *c = arg;
  if (!c || c->mode == OSMOS_DQ_NONE || !t || t->n_dims != 2)
    return 0;
  const size_t idx = (size_t)(t - c->m->tensors);
  if (!c->dq_want[idx])
    return 0;
  if (c->int4 && c->w4_want[idx] && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
      w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return 0;
  return osmos_dq_target_type(c->mode, t->type, t->dims[1], t->dims[0]);
}

static bool try_repack_one(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, int32_t *d_unif,
                           int32_t *h_unif, bool *repacked, char *err)
{
  *repacked = false;
  if (!t || mg_dq_type(f, t) || t->type != QTYPE_Q4_K || (rows % FQ4_TILE_ROWS) || (cols % FQ4_GROUP))
    return true;
  const size_t idx = (size_t)(t - f->w->model->tensors);
  if (!f->dev[idx])
    return true;
  *h_unif = 1;
  if (!fq4_check_q4k(f->dev[idx], rows, cols, d_unif, f->st) || !gpu_stream_drain(f->st))
    return osmos_fail(err, "mg: FQ4 uniformity check failed on %s", t->name);
  if (*h_unif == 0)
    return true; /* non-uniform Q4_K: keep original Q4_K weight for W4A16 fallback */
  if (!mg_alloc(&f->bufs, &f->fq4[idx], FQ4_MAT_BYTES(rows, cols)))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (FQ4 repack)");
  if (!fq4_repack_q4k(f->dev[idx], rows, cols, f->fq4[idx], f->st) || !gpu_stream_drain(f->st))
    return osmos_fail(err, "mg: FQ4 repack failed on %s", t->name);
  ledger_free(f->ledger, f->dev[idx]);
  f->dev[idx] = NULL;
  f->in_fq4[idx] = true;
  *repacked = true;
  return true;
}

static bool try_repack_w4a4_one(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, bool *repacked,
                                char *err)
{
  *repacked = false;
  if (!t || mg_dq_type(f, t) || !w4a4_takes(t->type, rows, cols))
    return true;
  const size_t idx = (size_t)(t - f->w->model->tensors);
  if (!f->dev[idx])
    return true;
  if (!mg_alloc(&f->bufs, &f->w4a4[idx], w4a4_mat_bytes(rows, cols)))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (W4A4 repack)");
  if (!w4a4_repack(t->type, f->dev[idx], rows, cols, f->w4a4[idx], f->st) || !gpu_stream_drain(f->st))
    return osmos_fail(err, "mg: W4A4 repack failed on %s", t->name);
  ledger_free(f->ledger, f->dev[idx]);
  f->dev[idx] = NULL;
  f->in_fq4[idx] = true;
  *repacked = true;
  return true;
}

static bool repack_weights(MgForward *f, bool want_int4, bool no_w4a8, char *err)
{
  const MgGeometry *g = &f->w->geo;
  const size_t nt = f->w->model->n_tensors ? f->w->model->n_tensors : 1;
  if (!(f->fq4 = calloc(nt, sizeof *f->fq4)) || !(f->w4a4 = calloc(nt, sizeof *f->w4a4)) ||
      !(f->in_fq4 = calloc(nt, sizeof *f->in_fq4)))
    return osmos_fail(err, "out of memory (repack table)");
  if (want_int4)
  {
    const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
    const uint32_t qdim = (uint32_t)(g->n_heads * g->head_dim);
    bool any_w4 = false, all_ffn = g->n_layers > 0, ok = true;
    for (int l = 0; ok && l < g->n_layers; l++)
    {
      const MgLayer *L = &f->w->layer[l];
      /* Keep state-boundary projections (KV writers k/v and post-attention out) out of W4A4 so they keep source
         precision (or lossless FQ4 W4A8 below when uniform Q4_K) */
      const struct
      {
        const GgufTensor *t;
        uint32_t r, c;
        bool is_ffn;
      } mats[] = {
          {L->q, qdim, D, false},        {L->gate, qdim, D, false},     {L->ffn_gate, ff, D, true},
          {L->ffn_up, ff, D, true},      {L->ffn_down, D, ff, true},
      };
      for (size_t i = 0; ok && i < sizeof mats / sizeof *mats; i++)
      {
        bool rep = false;
        ok = try_repack_w4a4_one(f, mats[i].t, mats[i].r, mats[i].c, &rep, err);
        if (rep)
          any_w4 = true;
        else if (mats[i].is_ffn)
          all_ffn = false;
      }
    }
    if (!ok)
      return false;
    /* Keep output (lm_head) and embed high-precision under --int4; fall through so skipped uniform-Q4_K tensors
       (k/v/out/output) repack to lossless FQ4 (W4A8) rather than raw W4A16 */
    f->int4 = any_w4;
    f->all_ffn_w4a4 = all_ffn;
  }
  if (no_w4a8)
  {
    f->w4a8 = false, f->all_ffn_fq4 = false;
    return true;
  }
  int32_t *h_unif = NULL, *d_unif = NULL;
  if (ledger_host_malloc(f->ledger, (void **)&h_unif, 4u, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
      hipHostGetDevicePointer((void **)&d_unif, h_unif, 0) != hipSuccess)
  {
    if (h_unif)
      ledger_host_free(f->ledger, h_unif);
    return gpu_fail_alloc(f->ledger, err, "mapped host memory refused (FQ4 check)");
  }

  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  const uint32_t qdim = (uint32_t)(g->n_heads * g->head_dim), kvdim = (uint32_t)(g->n_kv_heads * g->head_dim);
  bool any_fq4 = false, all_ffn = g->n_layers > 0, ok = true;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const MgLayer *L = &f->w->layer[l];
    const struct
    {
      const GgufTensor *t;
      uint32_t r, c;
      bool is_ffn;
    } mats[] = {
        {L->q, qdim, D, false},        {L->k, kvdim, D, false},      {L->v, kvdim, D, false},
        {L->gate, qdim, D, false},     {L->out, D, qdim, false},     {L->ffn_gate, ff, D, true},
        {L->ffn_up, ff, D, true},      {L->ffn_down, D, ff, true},
    };
    for (size_t i = 0; ok && i < sizeof mats / sizeof *mats; i++)
    {
      bool rep = false;
      ok = try_repack_one(f, mats[i].t, mats[i].r, mats[i].c, d_unif, h_unif, &rep, err);
      if (rep)
        any_fq4 = true;
      else if (mats[i].is_ffn)
        all_ffn = false;
    }
  }
  /* Also repack output head if it is uniform Q4_K (stock Muse INT4 uses Q8_0, so this is a fast skip) */
  bool out_rep = false;
  ok = ok && try_repack_one(f, f->w->output, (uint32_t)g->n_vocab, D, d_unif, h_unif, &out_rep, err);
  ledger_host_free(f->ledger, h_unif);
  if (!ok)
    return false;
  if (out_rep)
    any_fq4 = true;
  f->w4a8 = any_fq4;
  f->all_ffn_fq4 = all_ffn;
  return true;
}

static bool adapter_make(MgForward *f, const OsmosAdapter *ad, const OsmosAdapterOverride *ov, char *err)
{
  if (!ad)
    return true;
  const MgGeometry *g = &f->w->geo;
  if (ad->n_embd != g->n_embd || ad->n_layers != g->n_layers)
    return osmos_fail(err, "mg: an adapter made for other weights");
  return osmos_adapter_gpu_upload(ad, ov, f->ledger, &f->ad, err);
}

static void print_profile(const MgForward *f)
{
  if (f->pf.on <= 0 || (!f->pf.dec_steps && !f->pf.read_steps))
    return;
  fprintf(stderr, "mg profile (MG_PROFILE=%d, int4=%d, w4a8=%d, kv=%d):\n", f->pf.on, f->int4 ? 1 : 0,
          f->w4a8 ? 1 : 0, (int)f->kv_type);
  if (f->pf.dec_steps)
    fprintf(stderr, "  decode steps: %llu, avg %.3f ms\n", (unsigned long long)f->pf.dec_steps,
            1e3 * f->pf.dec_wall_s / (double)f->pf.dec_steps);
  if (f->pf.read_steps)
    fprintf(stderr, "  read steps:   %llu, avg %.3f ms\n", (unsigned long long)f->pf.read_steps,
            1e3 * f->pf.read_wall_s / (double)f->pf.read_steps);
  if (f->pf.seed_calls)
    fprintf(stderr, "  dflash seed:  %llu, avg %.3f ms\n", (unsigned long long)f->pf.seed_calls,
            1e3 * f->pf.seed_wall_s / (double)f->pf.seed_calls);
  if (f->pf.draft_calls)
    fprintf(stderr, "  dflash draft: %llu, avg %.3f ms\n", (unsigned long long)f->pf.draft_calls,
            1e3 * f->pf.draft_wall_s / (double)f->pf.draft_calls);
  if (f->pf.on < 2)
    return;
  static const char *const names[MG_PARTS] = {"embed+norm", "attn qkvg", "qk rope+kv", "attention",
                                              "attn out",   "post+pre",  "ffn",        "head"};
  const uint64_t tot = f->pf.dec_steps + f->pf.read_steps;
  double sum = 0.0;
  for (int i = 0; i < MG_PARTS; i++)
    sum += f->pf.part_s[i];
  if (sum > 0.0 && tot > 0)
    for (int i = 0; i < MG_PARTS; i++)
      fprintf(stderr, "    %-14s %7.3f ms (%4.1f%%)\n", names[i], 1e3 * f->pf.part_s[i] / (double)tot,
              100.0 * f->pf.part_s[i] / sum);
}

void mg_forward_destroy(MgForward *f)
{
  if (!f)
    return;
  if (f->st)
    (void)gpu_stream_drain(f->st);
#ifdef OSMOS_HAS_CUDA_GRAPHS
  for (uint32_t i = 0; i < f->n_graphs; i++)
    if (f->graphs[i].exec)
      (void)hipGraphExecDestroy((hipGraphExec_t)f->graphs[i].exec);
  f->n_graphs = 0;
#endif
  if (f->st)
    hipStreamDestroy((hipStream_t)f->st);
  print_profile(f);
  gpu_event_destroy(f->wait_ev);
  attn_core_destroy(f->attn_swa);
  attn_core_destroy(f->attn_glob);
  df_buffers_free(&f->d);
  if (f->df)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, f->df_in_joint);
  if (f->w)
    gpu_free_table(f->ledger, f->w->model, f->dev, f->in_fq4);
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  kv_pool_destroy(f->kv_pool);
  gpu_bufs_free(&f->bufs);
  free(f->dq_m), free(f->fq4), free(f->w4a4), free(f->in_fq4), free(f->df_fq4), free(f->df_in_joint), free(f->slot);
  free(f);
}

MgForward *mg_forward_create(const MgWeights *w, const MgOptions *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !o || !o->max_tokens || !o->max_ctx || o->max_tokens > o->max_ctx)
    return osmos_fail(err, "mg: no weights or options, or max_tokens past max_ctx"), NULL;
  if (o->int4 && o->no_w4a8)
    return osmos_fail(err, "mg: both int4 and no_w4a8 given"), NULL;
  if (o->kv_type != MG_KV_Q4_1 && o->kv_type != MG_KV_Q8_0 && o->kv_type != MG_KV_F16)
    return osmos_fail(err, "mg: unknown kv_type"), NULL;
  const MgGeometry *g = &w->geo;
  if (o->max_ctx > OPS_ATTN_MAX_KEYS || o->max_ctx > g->native_ctx)
    return osmos_fail(err, "mg: max_ctx past model native_ctx or OPS_ATTN_MAX_KEYS"), NULL;

  MgForward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->ledger = o->ledger, f->bufs.ledger = o->ledger, f->w = w;
  f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  f->kv_type = o->kv_type, f->vision = o->vision;
  f->dq_mode = o->dense_quant;
  f->has_calib = o->calib != NULL;
  f->calib_hash = o->calib ? o->calib->identity : 0;
  f->pf.on = osmos_env_int("MG_PROFILE", 0, 0, 2);
  /* On unified APUs (68 ms dense steps), HIP graph capture (~30 ms) outweighs <0.5 ms launch savings; keep discrete */
  f->graphs_off = (f->ledger && !ledger_is_discrete(f->ledger)) || osmos_env_int("OSMOS_NO_GRAPHS", 0, 0, 1) != 0;
  const uint32_t pad_ring = o->max_tokens > MG_MAX_BACK ? o->max_tokens : MG_MAX_BACK;
  f->swa_ring = (uint32_t)g->window + pad_ring;

  int si = 0, gi = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    f->tap_of[l] = -1;
    if (g->is_swa[l])
      f->swa_of[l] = si++, f->glob_of[l] = -1;
    else
      f->swa_of[l] = -1, f->glob_of[l] = gi++;
  }

  Q4xDflashGeometry df_gw = {0};
  uint64_t df_scratch = 0;
  bool ok = mg_df_validate(f, o->dflash, o->dflash_window, &df_gw, &df_scratch, err);
  ok = ok && (hipStreamCreate((hipStream_t *)&f->st) == hipSuccess || osmos_fail(err, "mg: stream not created"));
  ok = ok && ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "mg: wait event not created"));
  if (ok)
  {
    const Gguf *m = w->model;
    const size_t nt = m->n_tensors ? m->n_tensors : 1;
    bool *dq_want = calloc(nt, sizeof *dq_want);
    bool *w4_want = calloc(nt, sizeof *w4_want);
    if (!dq_want || !w4_want)
      ok = osmos_fail(err, "out of memory");
    else
    {
      mg_mark(m, dq_want, w->output);
      for (int l = 0; l < g->n_layers; l++)
      {
        const MgLayer *L = &w->layer[l];
        mg_mark(m, dq_want, L->q);
        if (osmos_dq_takes_sensitive(f->dq_mode))
          mg_mark(m, dq_want, L->k), mg_mark(m, dq_want, L->v);
        mg_mark(m, dq_want, L->gate), mg_mark(m, dq_want, L->out);
        mg_mark(m, dq_want, L->ffn_gate), mg_mark(m, dq_want, L->ffn_up), mg_mark(m, dq_want, L->ffn_down);
        mg_mark(m, w4_want, L->q), mg_mark(m, w4_want, L->gate);
        mg_mark(m, w4_want, L->ffn_gate), mg_mark(m, w4_want, L->ffn_up), mg_mark(m, w4_want, L->ffn_down);
      }
      MgDqCtx dq_ctx = {m, dq_want, w4_want, o->int4, f->dq_mode};
      const gpu_dq_policy pol = f->dq_mode != OSMOS_DQ_NONE ? mg_dq_policy : NULL;
      ok = gpu_upload_table_dq(f->ledger, m, GPU_READ_PIECE, NULL, NULL, pol, &dq_ctx, o->calib, f->st, &f->dev,
                               &f->dq_m, &f->dq_stats, err);
    }
    free(dq_want), free(w4_want);
  }
  ok = ok && repack_weights(f, o->int4, o->no_w4a8, err);
  ok = ok && adapter_make(f, o->adapter, &o->adapter_ov, err);
  ok = ok && mg_kv_make(f, o->kv_tokens, o->kv_bytes, err);
  ok = ok && mg_bufs_make(f, o->dflash ? &df_gw : NULL, df_scratch, err);
  ok = ok && mg_df_make(f, o->dflash, &df_gw, !o->no_w4a8, err);
  ok = ok && (hipDeviceSynchronize() == hipSuccess || osmos_fail(err, "mg: GPU sync failed at create"));
  if (ok)
  {
    f->identity = compute_identity(f);
    f->fixed_bytes = gpu_table_bytes_dq(w->model, f->dev, f->in_fq4, f->dq_m) + f->bufs.bytes + f->d.bufs.bytes +
                     f->df_bytes + f->ad.bytes;
  }
  if (!ok)
    return mg_forward_destroy(f), (err && !*err ? osmos_fail(err, "mg: forward not created") : false), NULL;
  return f;
}

uint64_t mg_forward_bytes(const MgForward *f) { return f ? f->fixed_bytes : 0; }
uint64_t mg_forward_kv_bytes(const MgForward *f) { return f ? f->kv_bytes : 0; }
uint32_t mg_forward_kv_pages(const MgForward *f) { return f && f->kv_pool ? (uint32_t)kv_pool_total(f->kv_pool) : 0; }
uint32_t mg_forward_kv_used(const MgForward *f) { return f && f->kv_pool ? kv_pool_used(f->kv_pool) : 0; }
bool mg_forward_kv_full(const MgForward *f) { return f && f->kv_full; }
bool mg_forward_w4a8(const MgForward *f) { return f && f->w4a8; }
bool mg_forward_int4(const MgForward *f) { return f && f->int4; }
uint64_t mg_identity(const MgForward *f) { return f ? f->identity : 0; }
void mg_forward_dq_note(const MgForward *f, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  osmos_dq_note(f->dq_mode, f->dq_stats.n_q5k, f->dq_stats.n_q8, f->dq_stats.delta_bytes, f->dq_stats.calib_hits,
                f->has_calib, out, cap);
}

bool mg_calib_register(const MgForward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "mg: invalid calibration register arguments");
  const Gguf *m = f->w->model;
  size_t added = 0;
  for (size_t i = 0; i < m->n_tensors; i++)
  {
    const GgufTensor *t = &m->tensors[i];
    if (!f->dev || !f->dev[i] || t->n_dims != 2 || t == f->w->embed || t->dims[0] > UINT32_MAX)
      continue;
    if (!calib_tap_add_tensor(tap, t->name, f->dev[i], (uint32_t)t->dims[0], err))
      return false;
    added++;
  }
  if (added == 0 && f->w4a8)
    return osmos_fail(err, "mg: all 2-D matrices are already Q4_K/FQ4 (use --no-int8 to calibrate Q4_K or a BF16/Q8_0 pack)");
  return true;
}

void mg_forward_adapter_note(const MgForward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}
