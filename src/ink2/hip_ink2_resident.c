/* Inkling-2 resident weights upload, Q5_K->Q5_KR repack, experts membrane, and whole-build GPU tables (ink2_impl.h) */
#define _GNU_SOURCE
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/experts.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/tensor.h"
#include "osmos/run/gpu.h"

#define INK2_UPLOAD_PIECE (256ull << 20)

bool ink2_up_host(Ink2Forward *f, const float *v, uint64_t n, float **out)
{
  return ink2_dalloc(f, (void **)out, n * 4) && hipMemcpy(*out, v, n * 4, hipMemcpyHostToDevice) == hipSuccess;
}

bool ink2_up_f32_of(Ink2Forward *f, const Gguf *g, const GgufTensor *t, float **out)
{
  *out = NULL;
  if (!t)
    return true;
  uint64_t n = 0;
  float *v = tensor_f32(g, t, &n);
  const bool ok = v && ink2_up_host(f, v, n, out);
  free(v);
  return ok;
}

/* Upload a single raw tensor (used by MTP drafter); repacks Q5_K -> Q5_KR only when allow_repack && ink2_repacks_q5k */
bool ink2_up_raw_of(Ink2Forward *f, const Gguf *g, const GgufTensor *t, bool allow_repack, void **out)
{
  *out = NULL;
  if (!t)
    return true;
  const bool q5 = allow_repack && ink2_repacks_q5k(t);
  void *b = malloc(t->bytes), *stage = NULL;
  const uint64_t rows = t->n_dims == 2 ? t->dims[1] : 1;
  const uint64_t packed = q5 ? t->bytes / QUANT_Q5_K_BYTES * QUANT_Q5_KR_BYTES_A_BLOCK : t->bytes;
  bool ok = b && tensor_read(g, t, b) && ink2_dalloc(f, out, packed);
  if (ok && q5)
  {
    ok = ledger_malloc(f->ledger, &stage, t->bytes) == hipSuccess &&
         hipMemcpy(stage, b, t->bytes, hipMemcpyHostToDevice) == hipSuccess &&
         quant_repack_q5k(stage, (uint32_t)rows, (uint32_t)t->dims[0], *out, NULL) &&
         hipDeviceSynchronize() == hipSuccess;
    if (!ok)
      (void)hipDeviceSynchronize();
  }
  else if (ok)
    ok = hipMemcpy(*out, b, t->bytes, hipMemcpyHostToDevice) == hipSuccess;
  if (stage)
    ledger_free(f->ledger, stage);
  free(b);
  return ok;
}

static bool up_f32(Ink2Forward *f, const GgufTensor *t, float **out, char *err)
{
  if (ink2_up_f32_of(f, f->w->model, t, out))
    return true;
  return osmos_fail(err, "%s: not read or uploaded", t ? t->name : "tensor");
}

static bool up_conv_static(Ink2Forward *f, const GgufTensor *t, float **out, char *err)
{
  uint64_t n = 0;
  float *v = tensor_f32(f->w->model, t, &n);
  if (!v)
    return osmos_fail(err, "%s: not read", t->name);
  const uint32_t taps = (uint32_t)f->w->geo.conv;
  if (f->w->geo.keys != INK2_KEYS_OURS)
  {
    float *tw = malloc(n * 4);
    if (!tw)
      return free(v), osmos_fail(err, "out of memory (%s)", t->name);
    const uint64_t ch = n / taps;
    for (uint64_t c = 0; c < ch; c++)
      for (uint32_t j = 0; j < taps; j++)
        tw[(uint64_t)j * ch + c] = v[c * taps + (taps - 1 - j)];
    free(v), v = tw;
  }
  const bool ok = ink2_up_host(f, v, n, out);
  free(v);
  return ok || osmos_fail(err, "%s: GPU memory refused", t->name);
}

static bool up_rel_proj(Ink2Forward *f, const GgufTensor *t, float **out, char *err)
{
  if (f->w->geo.keys != INK2_KEYS_UPSTREAM && f->w->geo.keys != INK2_KEYS_UPSTREAM_LOOP)
    return up_f32(f, t, out, err);
  uint64_t n = 0;
  float *v = tensor_f32(f->w->model, t, &n);
  if (!v)
    return osmos_fail(err, "%s: not read", t->name);
  const uint64_t R = t->dims[0], E = t->dims[1];
  float *tr = n == R * E ? malloc(n * 4) : NULL;
  if (!tr)
    return free(v), osmos_fail(err, "out of memory (%s)", t->name);
  for (uint64_t e = 0; e < E; e++)
    for (uint64_t r = 0; r < R; r++)
      tr[r * E + e] = v[e * R + r];
  free(v);
  const bool ok = ink2_up_host(f, tr, n, out);
  free(tr);
  return ok || osmos_fail(err, "%s: GPU memory refused", t->name);
}

/* Predicate marking which main-model tensors belong in f->dense_dev (raw GPU upload via gpu_upload_table):
   embed, output, layer matmuls, and core loop controls. Experts, scales, F32 vectors/convs, and mtp.* are skipped */
static void mark_raw(const Gguf *m, bool *want, const GgufTensor *t)
{
  if (t && t >= m->tensors && t < m->tensors + m->n_tensors)
    want[t - m->tensors] = true;
}

typedef struct RawMask
{
  const Gguf *m;
  const bool *want;
} RawMask;

static bool skip_non_raw(const GgufTensor *t, void *arg)
{
  const RawMask *rm = arg;
  return !rm->want[t - rm->m->tensors];
}

static void *raw_ptr(const Ink2Forward *f, const GgufTensor *t)
{
  return t ? f->dense_dev[t - f->w->model->tensors] : NULL;
}

/* In-place W4H32 repack for eligible dense transformer projections (skips embed, output, router, sink, conv_proj) */
static bool repack_dense_w4a4(Ink2Forward *f, const bool *w4_want, char *err)
{
  if (!f->int4)
    return true;
  const Gguf *m = f->w->model;
  f->w4_m = calloc(m->n_tensors ? m->n_tensors : 1, 1);
  if (!f->w4_m)
    return osmos_fail(err, "out of memory (W4A4 dense mask)");
  int64_t delta = 0;
  if (!gpu_repack_w4a4_table(f->ledger, m, f->dense_dev, w4_want, NULL, f->w4_m, &delta, f->st, err))
    return false;
  f->dense_bytes = (uint64_t)((int64_t)f->dense_bytes + delta);
  return true;
}

typedef struct Ink2DqCtx
{
  const Gguf *m;
  const bool *dq_want;
  const bool *w4_want;
  bool int4;
  OsmosDenseQuant mode;
} Ink2DqCtx;

static uint32_t ink2_dq_policy(const GgufTensor *t, void *arg)
{
  const Ink2DqCtx *c = arg;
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

/* Single-stage Q5_K -> Q5_KR repack over dense_dev (skips w->embed, W4H32 tensors, DQ tensors, and non-16-row Q5_K tensors) */
static bool repack_dense_q5k(Ink2Forward *f, const bool *want, char *err)
{
  const Gguf *m = f->w->model;
  int64_t delta = 0;
  for (size_t i = 0; i < m->n_tensors; i++)
  {
    const GgufTensor *t = &m->tensors[i];
    if (!want[i] || (f->w4_m && f->w4_m[i]) || (f->dq_m && f->dq_m[i]) || t == f->w->embed || !ink2_repacks_q5k(t))
      continue;
    if (!gpu_repack_q5k_one(f->ledger, m, f->dense_dev, t, &delta, f->st, err))
      return false;
  }
  f->dense_bytes = (uint64_t)((int64_t)f->dense_bytes + delta);
  return true;
}

static bool up_loop(Ink2Forward *f, char *err)
{
  const Ink2Weights *w = f->w;
  const Ink2Geometry *g = &w->geo;
  if (!g->loop.passes)
    return true;
  if (g->keys == INK2_KEYS_UPSTREAM_LOOP)
  {
    for (int l = g->loop.start; l < g->loop.end; l++)
    {
      Ink2Dev *d = &f->L[l];
      const Ink2Layer *L = &w->layer[l];
      if (!up_f32(f, L->loop_msg_query, &d->msg_q, err))
        return false;
      for (int c = 0; c < INK2_CTRLS; c++)
      {
        d->ctrl_down[c] = raw_ptr(f, L->ctrl_down[c]);
        d->ctrl_gain[c] = raw_ptr(f, L->ctrl_gain[c]);
        d->ctrl_forget[c] = raw_ptr(f, L->ctrl_forget[c]);
      }
    }
    return true;
  }
  const uint64_t C = (uint64_t)g->n_embd, core = (uint64_t)(g->loop.end - g->loop.start);
  uint64_t nq = 0, nk = 0;
  float *q = tensor_f32(w->model, w->loop_query, &nq), *kv = tensor_f32(w->model, w->loop_kv_query, &nk),
        *four = malloc(INK2_CTRLS * C * 4);
  bool ok = q && kv && four && nq == 2 * core * C && nk == 2 * core * C;
  for (int l = g->loop.start; ok && l < g->loop.end; l++)
  {
    const uint64_t i = (uint64_t)(l - g->loop.start);
    const float *col[INK2_CTRLS] = {q + 2 * i * C, kv + 2 * i * C, kv + (2 * i + 1) * C, q + (2 * i + 1) * C};
    for (int c = 0; c < INK2_CTRLS; c++)
      memcpy(four + c * C, col[c], C * 4);
    Ink2Dev *d = &f->L[l];
    const Ink2Layer *L = &w->layer[l];
    ok = ink2_up_host(f, four, INK2_CTRLS * C, &d->msg_q);
    for (int c = 0; c < INK2_CTRLS; c++)
    {
      d->ctrl_down[c] = raw_ptr(f, L->ctrl_down[c]);
      d->ctrl_gain[c] = raw_ptr(f, L->ctrl_gain[c]);
      d->ctrl_forget[c] = raw_ptr(f, L->ctrl_forget[c]);
    }
  }
  free(q), free(kv), free(four);
  return ok || osmos_fail(err, "loop message queries not read or uploaded");
}

bool ink2_upload(Ink2Forward *f, char *err)
{
  const Ink2Weights *w = f->w;
  const Ink2Geometry *g = &w->geo;
  const Gguf *m = w->model;
  const uint32_t E = (uint32_t)g->n_experts;
  bool *want = calloc(m->n_tensors ? m->n_tensors : 1, sizeof *want);
  bool *w4_want = calloc(m->n_tensors ? m->n_tensors : 1, sizeof *w4_want);
  bool *dq_want = calloc(m->n_tensors ? m->n_tensors : 1, sizeof *dq_want);
  if (!want || !w4_want || !dq_want)
    return free(want), free(w4_want), free(dq_want), osmos_fail(err, "out of memory");
  mark_raw(m, want, w->embed);
  mark_raw(m, want, w->output);
  mark_raw(m, dq_want, w->output);
  for (int l = 0; l < g->n_layers; l++)
  {
    const Ink2Layer *L = &w->layer[l];
    mark_raw(m, want, L->q), mark_raw(m, want, L->k), mark_raw(m, want, L->v);
    mark_raw(m, want, L->rel), mark_raw(m, want, L->out), mark_raw(m, want, L->gate);
    mark_raw(m, want, L->sink), mark_raw(m, want, L->router);
    mark_raw(m, want, L->k_conv_proj), mark_raw(m, want, L->v_conv_proj);
    /* Eligible for dynamic dense quant: q/out/gate + output, and k/v under Q8_0 only (keep embed, router, rel, sink, conv_proj, ctrl_* in source precision) */
    mark_raw(m, dq_want, L->q);
    if (osmos_dq_takes_sensitive(f->dq_mode))
      mark_raw(m, dq_want, L->k), mark_raw(m, dq_want, L->v);
    mark_raw(m, dq_want, L->out), mark_raw(m, dq_want, L->gate);
    /* Keep state-boundary projections (KV writers k/v, post-attention out, and loop ctrl_*) in source precision */
    mark_raw(m, w4_want, L->q), mark_raw(m, w4_want, L->rel), mark_raw(m, w4_want, L->gate);
    for (int c = 0; c < INK2_CTRLS; c++)
    {
      mark_raw(m, want, L->ctrl_down[c]);
      mark_raw(m, want, L->ctrl_gain[c]);
      mark_raw(m, want, L->ctrl_forget[c]);
    }
  }
  RawMask rm = {m, want};
  Ink2DqCtx dq_ctx = {m, dq_want, w4_want, f->int4, f->dq_mode};
  const gpu_dq_policy pol = f->dq_mode != OSMOS_DQ_NONE ? ink2_dq_policy : NULL;
  bool ok = gpu_upload_table_dq(f->ledger, m, INK2_UPLOAD_PIECE, skip_non_raw, &rm, pol, &dq_ctx, f->dq_calib, f->st,
                                &f->dense_dev, &f->dq_m, &f->dq_stats, err);
  if (ok)
  {
    f->dense_bytes = gpu_table_bytes_dq(m, f->dense_dev, NULL, f->dq_m);
    if (f->dq_m)
      for (size_t i = 0; i < m->n_tensors; i++)
        if (f->dq_m[i])
          w4_want[i] = false;
    ok = repack_dense_w4a4(f, w4_want, err) && repack_dense_q5k(f, want, err);
  }
  free(want), free(w4_want), free(dq_want);
  if (!ok)
    return false;

  f->embed = raw_ptr(f, w->embed);
  f->output = raw_ptr(f, w->output);
  ok = up_f32(f, w->embed_norm, &f->embed_norm, err) && up_f32(f, w->output_res_query, &f->out_res_q, err) &&
       up_f32(f, w->output_norm, &f->out_norm, err);
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Ink2Layer *L = &w->layer[l];
    Ink2Dev *d = &f->L[l];
    d->q = raw_ptr(f, L->q), d->k = raw_ptr(f, L->k), d->v = raw_ptr(f, L->v);
    d->rel = raw_ptr(f, L->rel), d->out = raw_ptr(f, L->out), d->gate = raw_ptr(f, L->gate);
    d->sink = raw_ptr(f, L->sink), d->router = raw_ptr(f, L->router);
    d->k_conv_proj = raw_ptr(f, L->k_conv_proj), d->v_conv_proj = raw_ptr(f, L->v_conv_proj);
    ok = up_f32(f, L->attn_res_query, &d->attn_res_q, err) && up_f32(f, L->ffn_res_query, &d->ffn_res_q, err) &&
         up_f32(f, L->attn_norm, &d->attn_norm, err) && up_f32(f, L->q_norm, &d->q_norm, err) &&
         up_f32(f, L->k_norm, &d->k_norm, err) && up_f32(f, L->v_norm, &d->v_norm, err) &&
         up_f32(f, L->ffn_norm, &d->ffn_norm, err) && up_f32(f, L->q_clip, &d->q_clip, err) &&
         up_f32(f, L->rel_clip, &d->rel_clip, err) && up_rel_proj(f, L->rel_proj, &d->rel_proj, err) &&
         up_f32(f, L->router_bias, &d->router_bias, err) && up_f32(f, L->out_conv, &d->out_conv, err) &&
         up_f32(f, L->ffn_out_conv, &d->ffn_out_conv, err);
    if (ok && g->sliding[l])
      ok = up_f32(f, L->k_conv, &d->k_conv, err) && up_f32(f, L->v_conv, &d->v_conv, err);
    else if (ok)
      ok = up_conv_static(f, L->k_conv_static, &d->k_conv, err) &&
           up_conv_static(f, L->v_conv_static, &d->v_conv, err);
    const GgufTensor *sc[3] = {L->exp_gate_scale, L->exp_up_scale, L->exp_down_scale};
    for (int k = 0; ok && k < 3; k++)
    {
      uint64_t n = E;
      d->scale[k] = sc[k] ? tensor_f32(m, sc[k], &n) : malloc(E * sizeof(float));
      if (!d->scale[k] || n != E)
        return osmos_fail(err, "%s: scale not read", sc[k] ? sc[k]->name : "expert scale");
      for (uint32_t e = 0; e < E; e++)
      {
        if (!sc[k])
          d->scale[k][e] = 1.0f;
        else if (!isfinite(d->scale[k][e]))
          return osmos_fail(err, "%s: non-finite expert scale", sc[k]->name);
      }
    }
  }
  return ok && up_loop(f, err);
}

bool ink2_experts(Ink2Forward *f, uint64_t room, uint64_t budget, const uint64_t *picks, char *err)
{
  const Ink2Weights *w = f->w;
  const Gguf *m = w->model;
  const uint32_t E = (uint32_t)w->geo.n_experts, L = (uint32_t)w->geo.n_layers, K = (uint32_t)w->geo.n_used;
  if (f->int4 && !f->int4_dense)
  {
    ExpertTensors et[INK2_MAX_LAYERS];
    for (uint32_t l = 0; l < L; l++)
    {
      const Ink2Layer *Ly = &w->layer[l];
      et[l] = (ExpertTensors){Ly->exp_gate, Ly->exp_up, Ly->exp_down, Ly->exp_fused, false};
    }
    const uint64_t w4_post = (uint64_t)L * 4 * E * 4 + 2 * GPU_BUFS_PAD;
    if (!experts_try_w4a4_tensors(m, et, L, E, K, room, budget, f->fixed_bytes, w4_post, f->ledger, &f->bufs, f->st,
                                  &f->w4_ex, &f->exp_tab, NULL, &f->w4a4_experts, err))
      return false;
    if (f->w4a4_experts)
    {
      f->whole = true;
      f->pinned_bytes = 0;
      return true;
    }
  }
  const size_t n = ink2_weights_experts(w, NULL, NULL, 0);
  if (!n)
    return osmos_fail(err, "the experts' tensors not n_experts equal slices");
  PoolUnit *units = calloc(n, sizeof *units);
  uint32_t *warm = experts_order(L, E, picks, false);
  bool ok = units && warm && (f->fds = malloc((size_t)m->n_files * sizeof *f->fds));
  for (int i = 0; ok && i < m->n_files; i++)
    f->fds[i] = -1;
  for (int i = 0; ok && i < m->n_files; i++)
    ok = (f->fds[i] = open(m->paths[i], O_RDONLY | O_DIRECT)) >= 0;
  if (!ok)
    return free(units), free(warm), osmos_fail(err, "out of memory, or a model file not opened O_DIRECT");
  ok = ink2_weights_experts(w, f->fds, units, n) == n;

  /* Reserve post-plan GPU/pinned table bytes (whole exp_tab/scale_tab/picks_d vs streamed staging) inside fixed */
  const uint64_t P = (uint64_t)f->max_tokens * K;
  const uint64_t whole_post = (uint64_t)L * 3 * E * sizeof(void *) + (uint64_t)L * 4 * E * 4 + 3 * GPU_BUFS_PAD;
  const uint64_t stream_post = 2 * ink2_table_bytes(P, E) + (P >= E ? 5 * P * 4 : 2 * P * 4) + 6 * GPU_BUFS_PAD;
  const uint64_t post = whole_post > stream_post ? whole_post : stream_post;

  ExpertsPlan plan;
  Experts ex;
  char merr[OSMOS_ERR] = "";
  if (ok && !experts_plan(units, L, E, warm, NULL, room, budget, f->fixed_bytes + post, ARENA_GRAIN, &plan))
    ok = osmos_fail(err, "the experts' plan refused");
  if (ok && !experts_create(f->ledger, units, L, E, warm, &plan, ARENA_GRAIN, OSMOS_EXPERT_READERS, experts_host_copy,
                            NULL, 0, true, &ex, merr))
    ok = osmos_fail(err, "%s", merr[0] ? merr : "the experts' membrane refused");
  if (ok)
  {
    f->mem = ex.mem, f->slots = ex.slots, f->stream = ex.stream;
    f->pinned_bytes = host_slots_bytes(f->slots) + host_slots_bytes(f->stream);
  }
  free(units), free(warm);
  return ok;
}

bool ink2_whole_tables(Ink2Forward *f, char *err)
{
  const Ink2Geometry *g = &f->w->geo;
  if (!f->w4a4_experts && !(f->whole = membrane_whole(f->mem)))
    return true;
  const uint64_t L = (uint64_t)g->n_layers, E = (uint64_t)g->n_experts;
  const void **tab = f->w4a4_experts ? NULL : experts_ready_tab(f->mem, (uint32_t)L, (uint32_t)E, 3);
  float *sc = malloc(L * 3 * E * sizeof *sc);
  bool ok = (f->w4a4_experts || tab != NULL) && sc != NULL;
  for (uint64_t u = 0; ok && u < L * E; u++)
    for (int k = 0; k < 3; k++)
      sc[((u / E) * 3 + (uint64_t)k) * E + u % E] = f->L[u / E].scale[k][u % E];
  if (ok && !f->w4a4_experts)
    ok = ink2_dalloc(f, (void **)&f->exp_tab, L * 3 * E * sizeof *tab) &&
         hipMemcpy(f->exp_tab, tab, L * 3 * E * sizeof *tab, hipMemcpyHostToDevice) == hipSuccess;
  ok = ok && ink2_dalloc(f, (void **)&f->scale_tab, L * 3 * E * 4) &&
       ink2_dalloc(f, (void **)&f->picks_d, L * E * 4) &&
       hipMemcpy(f->scale_tab, sc, L * 3 * E * 4, hipMemcpyHostToDevice) == hipSuccess &&
       hipMemset(f->picks_d, 0, L * E * 4) == hipSuccess && (f->picks_all = calloc(L * E, sizeof *f->picks_all));
  free(tab), free(sc);
  if (ok) /* host copies of expert scales are no longer needed once uploaded on whole builds */
    for (uint64_t l = 0; l < L; l++)
      for (int k = 0; k < 3; k++)
        free(f->L[l].scale[k]), f->L[l].scale[k] = NULL;
  return ok || gpu_fail_alloc(f->ledger, err, "GPU memory refused (the experts' tables on the GPU)");
}
