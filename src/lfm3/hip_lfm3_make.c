/* LFM3 forward lifecycle (osmos/lfm3/forward.h): option validation, weight upload, joints, Q8_0 head, LSA maps,
   NPU registration, cached identity, and SCOPE.md-ordered teardown */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/fnv.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

#define STATE_VERSION 2u
#define LFM3_ID_NPU_TAG 0x4e50553200000000ull  /* "NPU2" identity salt */
#define LFM3_ID_W4A4_TAG 0x5734413400000001ull /* "W4A4" identity salt */

static bool lfm3_w4_will_take(const Lfm3Forward *f, const GgufTensor *t)
{
  if (!f->want_int4 || !t || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX ||
      !w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return false;
  const Lfm3Geometry *g = &f->w->geo;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &f->w->layer[l];
    if (g->kind[l] == LFM3_CONV && t == L->in_proj)
      return true;
    if (g->kind[l] != LFM3_CONV && (t == L->q || t == L->gate))
      return true;
    if (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down)
      return true;
  }
  return false;
}

static bool lfm3_dq_eligible(const Lfm3Forward *f, const GgufTensor *t)
{
  const Lfm3Weights *w = f->w;
  const Lfm3Geometry *g = &w->geo;
  if (!t || t->n_dims != 2 || t == w->embd)
    return false;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &w->layer[l];
    if (g->kind[l] == LFM3_CONV && (t == L->in_proj || t == L->out_proj))
      return true;
    if (g->kind[l] != LFM3_CONV && (t == L->q || t == L->gate || t == L->out))
      return true;
    if (g->kind[l] != LFM3_CONV && (t == L->k || t == L->v))
      return osmos_dq_takes_sensitive(f->dq_mode);
    if (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down)
      return true;
  }
  return false;
}

static uint32_t lfm3_dq_policy(const GgufTensor *t, void *arg)
{
  const Lfm3Forward *f = (const Lfm3Forward *)arg;
  if (f->dq_mode == OSMOS_DQ_NONE || !lfm3_dq_eligible(f, t) || lfm3_w4_will_take(f, t))
    return 0u;
  return osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]);
}

static const void *join(Lfm3Forward *f, const GgufTensor *const *t, int k, bool *ok)
{
  if (k < 2 || !t[0] || !lfm3_dev(f, t[0]))
    return NULL;
  const uint32_t ty = lfm3_type(f, t[0]);
  if (ty == QUANT_Q5_KR)
    return NULL;
  for (int i = 1; i < k; i++)
    if (!t[i] || !lfm3_dev(f, t[i]) || lfm3_type(f, t[i]) != ty)
      return NULL;
  void *buf = gpu_joint_concat_dq(&f->bufs, f->ledger, f->w->model, f->dev, f->in_joint, f->dq_m, t, k,
                                  &f->joints[f->n_joints++]);
  if (!buf)
    *ok = false;
  return buf;
}

static bool repack_w4a4_one(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, bool *repacked, char *err)
{
  *repacked = false;
  if (!t || lfm3_dq_type(f, t) || !w4a4_takes(t->type, rows, cols))
    return true;
  const size_t idx = (size_t)(t - f->w->model->tensors);
  if (!f->dev[idx])
    return true;
  if (!lfm3_alloc(&f->bufs, &f->w4a4[idx], w4a4_mat_bytes(rows, cols)))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (W4A4 repack)");
  if (!w4a4_repack(t->type, f->dev[idx], rows, cols, f->w4a4[idx], f->st) || !gpu_stream_drain(f->st))
    return osmos_fail(err, "lfm3: W4A4 repack failed on %s", t->name);
  ledger_free(f->ledger, f->dev[idx]);
  f->dev[idx] = NULL;
  f->in_joint[idx] = true;
  *repacked = true;
  return true;
}

static bool repack_w4a4(Lfm3Forward *f, bool want_int4, char *err)
{
  const size_t nt = f->w->model->n_tensors ? f->w->model->n_tensors : 1;
  if (!(f->in_joint = calloc(nt, sizeof *f->in_joint)))
    return osmos_fail(err, "out of memory (tensor ownership table)");
  if (!want_int4)
    return true;
  if (!(f->w4a4 = calloc(nt, sizeof *f->w4a4)))
    return osmos_fail(err, "out of memory (W4A4 table)");
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  const uint32_t H = (uint32_t)g->n_heads, q = H * (uint32_t)g->head_dim;
  bool any_w4 = false, all_ffn = g->n_layers > 0, ok = true;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &f->w->layer[l];
    bool rep = false;
    /* Keep state-boundary projections (KV writers k/v and post-mixer out/out_proj) in source precision */
    if (g->kind[l] == LFM3_CONV)
    {
      ok = repack_w4a4_one(f, L->in_proj, 3 * D, D, &rep, err);
      any_w4 = any_w4 || rep;
    }
    else
    {
      const struct
      {
        const GgufTensor *t;
        uint32_t r, c;
      } am[] = {{L->q, q, D}, {L->gate, H, D}};
      for (size_t i = 0; ok && i < sizeof am / sizeof *am; i++)
      {
        ok = repack_w4a4_one(f, am[i].t, am[i].r, am[i].c, &rep, err);
        any_w4 = any_w4 || rep;
      }
    }
    const struct
    {
      const GgufTensor *t;
      uint32_t r, c;
    } fm[] = {{L->ffn_gate, ff, D}, {L->ffn_up, ff, D}, {L->ffn_down, D, ff}};
    for (size_t i = 0; ok && i < sizeof fm / sizeof *fm; i++)
    {
      ok = repack_w4a4_one(f, fm[i].t, fm[i].r, fm[i].c, &rep, err);
      if (rep)
        any_w4 = true;
      else
        all_ffn = false;
    }
  }
  if (!ok)
    return false;
  f->int4 = any_w4;
  f->all_ffn_w4a4 = all_ffn;
  return true;
}

static bool joints(Lfm3Forward *f, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  bool ok = true;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &f->w->layer[l];
    const GgufTensor *ffn[2] = {L->ffn_gate, L->ffn_up}, *att[4] = {L->q, L->k, L->v, L->gate};
    /* Skip FFN joint concat only when fused mv_gate_up_swiglu handles ALL decode token counts (Q8_0 uses j_ffn at n=1..4) */
    const uint32_t gt = L->ffn_gate ? lfm3_type(f, L->ffn_gate) : 0u;
    const bool skip_ffn_joint =
        L->ffn_gate && L->ffn_up && gt == lfm3_type(f, L->ffn_up) && gt != QTYPE_Q8_0 && mv_gate_up_swiglu_ok(gt);
    if (!skip_ffn_joint)
      f->j_ffn[l] = join(f, ffn, 2, &ok);
    if (ok && g->kind[l] != LFM3_CONV)
      f->j_attn[l] = join(f, att, 4, &ok);
  }
  return ok || gpu_fail_alloc(f->ledger, err, "the joints not made (GPU memory)");
}

/* Transpose each ShortConv layer's conv weight from GGUF [D, TAPS] to [TAPS, D] once at load for coalesced warp reads */
static bool transpose_conv_weights(Lfm3Forward *f, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, taps = (uint32_t)g->conv_taps;
  const uint64_t n = (uint64_t)D * taps;
  float *src = malloc(n * F), *dst = malloc(n * F);
  if (!src || !dst)
    return free(src), free(dst), osmos_fail(err, "out of memory (ShortConv weight transpose)");
  bool ok = true;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    if (g->kind[l] != LFM3_CONV)
      continue;
    void *dev = f->dev[f->w->layer[l].conv - f->w->model->tensors];
    if (hipMemcpy(src, dev, n * F, hipMemcpyDeviceToHost) != hipSuccess)
    {
      ok = osmos_fail(err, "GPU read failed (ShortConv weight transpose)");
      break;
    }
    for (uint32_t c = 0; c < D; c++)
      for (uint32_t k = 0; k < taps; k++)
        dst[(uint64_t)k * D + c] = src[(uint64_t)c * taps + k];
    if (hipMemcpy(dev, dst, n * F, hipMemcpyHostToDevice) != hipSuccess)
      ok = osmos_fail(err, "GPU upload failed (ShortConv weight transpose)");
  }
  free(src), free(dst);
  return ok;
}

static bool head_q8(Lfm3Forward *f, char *err)
{
  const GgufTensor *t = f->w->embd;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  if (f->dq_mode == OSMOS_DQ_Q5K)
  {
    const uint32_t target = osmos_dq_target_type(OSMOS_DQ_Q5K, t->type, V, D);
    if (target == OSMOS_DQ_TYPE_Q5_KR || target == QTYPE_Q5_K)
    {
      const uint64_t q5_bytes = osmos_dq_bytes(target, V, D);
      if (ledger_malloc(f->ledger, &f->head_q8, q5_bytes) != hipSuccess)
        return gpu_fail_alloc(f->ledger, err, "the head's Q5_K copy not made (GPU memory)");
      const float *im = f->dq_calib ? osmos_calib_lookup(f->dq_calib, t->name, D) : NULL;
      float *d_im = NULL;
      bool ok = true, oom = false;
      if (im)
      {
        if (ledger_malloc(f->ledger, (void **)&d_im, (uint64_t)D * sizeof(float)) != hipSuccess)
          ok = false, oom = true;
        else if (hipMemcpyAsync(d_im, im, (uint64_t)D * sizeof(float), hipMemcpyHostToDevice, (hipStream_t)f->st) !=
                 hipSuccess)
          ok = false;
      }
      if (ok)
        ok = (target == OSMOS_DQ_TYPE_Q5_KR
                  ? quant_pack_q5kr(t->type, lfm3_dev(f, t), V, D, d_im, f->head_q8, f->st)
                  : quant_pack_q5k(t->type, lfm3_dev(f, t), V, D, d_im, f->head_q8, f->st)) &&
             gpu_stream_drain(f->st);
      if (!ok)
        (void)gpu_stream_drain(f->st);
      if (d_im)
        (void)ledger_free(f->ledger, d_im);
      if (!ok)
      {
        (void)ledger_free(f->ledger, f->head_q8);
        f->head_q8 = NULL;
        return oom ? gpu_fail_alloc(f->ledger, err, "the head's Q5_K calibration copy not made (GPU memory)")
                   : osmos_fail(err, "the head's Q5_K quantization failed");
      }
      if (!gpu_bufs_adopt(&f->bufs, f->ledger, &f->head_q8, q5_bytes))
      {
        (void)ledger_free(f->ledger, f->head_q8);
        f->head_q8 = NULL;
        return osmos_fail(err, "out of memory (tracking Q5_K head)");
      }
      f->head = f->head_q8, f->head_type = target;
      f->dq_stats.n_q5k++;
      if (im)
        f->dq_stats.calib_hits++;
      const uint64_t q8_ref = t->type == QTYPE_Q8_0 ? 0u : (uint64_t)V * q4x_kv_row_bytes(D);
      f->dq_stats.delta_bytes += (int64_t)q5_bytes - (int64_t)q8_ref;
      return true;
    }
  }
  if (t->type == QTYPE_Q8_0)
    return f->head = lfm3_dev(f, t), f->head_type = QTYPE_Q8_0, true;
  if (!gpu_q8_rows(f->ledger, t->type, lfm3_dev(f, t), t->bytes / V, V, D, &f->head_q8))
    return gpu_fail_alloc(f->ledger, err, "the head's Q8_0 not made (GPU memory, or a launch)");
  const uint64_t q8_bytes = (uint64_t)V * q4x_kv_row_bytes(D);
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &f->head_q8, q8_bytes))
  {
    ledger_free(f->ledger, f->head_q8);
    f->head_q8 = NULL;
    return osmos_fail(err, "out of memory (tracking Q8_0 head)");
  }
  f->head = f->head_q8, f->head_type = QTYPE_Q8_0;
  return true;
}

static uint64_t compute_identity(const Lfm3Forward *f)
{
  const Lfm3Geometry *g = &f->w->geo;
  uint64_t h = fnv_u64(STATE_VERSION, FNV_SEED);
  h = fnv_u64((uint64_t)g->n_layers, h);
  h = fnv_u64((uint64_t)g->n_embd, h);
  h = fnv_u64((uint64_t)g->n_ff, h);
  h = fnv_u64((uint64_t)g->n_vocab, h);
  h = fnv_u64((uint64_t)g->n_heads, h);
  h = fnv_u64((uint64_t)g->n_kv_heads, h);
  h = fnv_u64((uint64_t)g->head_dim, h);
  h = fnv_u64((uint64_t)g->conv_taps, h);
  h = fnv_u64((uint64_t)g->window, h);
  h = fnv_u64((uint64_t)g->rope_pairs, h);
  h = fnv_u64(g->native_ctx, h);
  uint32_t fb[3];
  memcpy(&fb[0], &g->rms_eps, 4);
  memcpy(&fb[1], &g->rope_base, 4);
  memcpy(&fb[2], &g->rope_base_swa, 4);
  h = fnv(fb, sizeof fb, h);
  for (int l = 0; l < g->n_layers; l++)
    h = fnv_u64((uint64_t)g->kind[l], h);
  h = fnv_u64(f->ring, h);
  h = fnv_u64(f->lsa ? 1u : 0u, h);
  h = fnv_u64(f->lsa_id, h);
  if (f->lsa)
    h = fnv_u64(f->sparse_from, h);
  h = fnv_u64(f->yarn_from, h);
  h = fnv_u64(f->stages, h);
  h = fnv_u64(f->yarn_static_ctx, h);
  for (uint32_t s = 0; s < f->stages; s++)
    h = fnv_u64(f->stage[s].from, h), h = fnv_u64(f->stage[s].factor, h);
  for (int i = 0; i < f->w->model->n_files; i++)
    h = fnv_file(f->w->model->paths[i], h);
  if (f->npu)
    h = fnv_u64(LFM3_ID_NPU_TAG | NPU_DENSE_LFM3_COLS, h);
  if (f->int4)
    h = fnv_u64(LFM3_ID_W4A4_TAG, h);
  if (f->dq_mode != OSMOS_DQ_NONE && (f->dq_stats.n_q5k || f->dq_stats.n_q8))
  {
    h = fnv_u64(0x4451000000000000ull | ((uint64_t)f->dq_mode << 32) | ((uint64_t)f->dq_stats.n_q5k << 16) |
                    f->dq_stats.n_q8,
                h);
    if (f->has_calib && f->dq_stats.calib_hits > 0)
      h = fnv_u64(f->calib_id, h);
  }
  if (f->ad.identity)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

static bool stages_ok(const Lfm3Stage *t, uint32_t n)
{
  if (!t || !n || n > LFM3_MAX_STAGES || t[0].from)
    return false;
  for (uint32_t s = 0; s < n; s++)
    if (t[s].factor < 1 || t[s].factor > LFM3_YARN_MAX_FACTOR || (s && t[s].from <= t[s - 1].from))
      return false;
  return true;
}

static bool npu_make(Lfm3Forward *f, const Lfm3Options *o, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  if (!isfinite(o->npu_share) || o->npu_share < 0.0f || o->npu_share >= 1.0f)
    return osmos_fail(err, "the NPU: invalid npu_share (must be 0 or in (0, 1))");
  if (g->n_embd != LFM3_NPU_D || g->n_ff != LFM3_NPU_FF)
    return osmos_fail(err, "the NPU: dense Q8_0 kernels are osmos1.7b's (2048 -> 7680)");
  if (!f->w->layer[0].ffn_gate || lfm3_type(f, f->w->layer[0].ffn_gate) != QTYPE_Q8_0)
    return osmos_fail(err, "the NPU: dense Q8_0 kernels require Q8_0 model weights");
  const uint64_t n_ga = ((uint64_t)f->max_tokens + NPU_DENSE_TOKENS - 1) / NPU_DENSE_TOKENS * NPU_DENSE_TOKENS;
  const uint32_t slices = (uint32_t)(n_ga / NPU_DENSE_TOKENS);
  const uint64_t D = (uint64_t)g->n_embd, ff = (uint64_t)g->n_ff;
  char nerr[OSMOS_ERR] = "";
  if (!(f->npu = npu_open(f->ledger, o->npu, (uint32_t)D, (uint32_t)ff, slices, nerr)) ||
      !npu_has(f->npu, NPU_DENSE_GU, QTYPE_Q8_0) ||
      !npu_device(f->npu, f->ga, n_ga * ff * F, nerr) ||
      !npu_device(f->npu, f->up, n_ga * ff * F, nerr))
    return osmos_fail(err, "%s", nerr[0] ? nerr : "the NPU: no q8-dense-gu kernel found");
  for (int l = 0; l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &f->w->layer[l];
    const uint64_t gb = gpu_tensor_bytes_dq(L->ffn_gate, lfm3_dq_type(f, L->ffn_gate));
    const uint64_t ub = gpu_tensor_bytes_dq(L->ffn_up, lfm3_dq_type(f, L->ffn_up));
    if (f->j_ffn[l])
    {
      if (!npu_device(f->npu, (void *)f->j_ffn[l], gb + ub, nerr))
        return osmos_fail(err, "%s", nerr);
    }
    else if (!npu_device(f->npu, (void *)lfm3_dev(f, L->ffn_gate), gb, nerr) ||
             !npu_device(f->npu, (void *)lfm3_dev(f, L->ffn_up), ub, nerr))
      return osmos_fail(err, "%s", nerr);
  }
  f->npu_slices = slices;
  if (!(f->npu_wg = malloc(slices * sizeof *f->npu_wg)) || !(f->npu_wu = malloc(slices * sizeof *f->npu_wu)) ||
      !(f->npu_c0 = malloc(slices * sizeof *f->npu_c0)) || !(f->npu_c1 = malloc(slices * sizeof *f->npu_c1)) ||
      hipStreamCreateWithFlags(&f->npu_st, hipStreamNonBlocking) != hipSuccess ||
      hipEventCreateWithFlags(&f->npu_ready, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->npu_packed, hipEventDisableTiming) != hipSuccess)
    return osmos_fail(err, "the NPU: out of memory");
  return true;
}

static void prof_dump(const Lfm3Forward *f)
{
  const Lfm3Prof *p = &f->prof;
  if (!p->level)
    return;
  if (p->dec_steps)
    fprintf(stderr, "[lfm3 prof] decode: %llu steps, %llu toks, %.2f ms (%.1f us/step, %.1f tok/s)\n",
            (unsigned long long)p->dec_steps, (unsigned long long)p->dec_toks, p->dec_us / 1e3,
            p->dec_us / (double)p->dec_steps, (double)p->dec_toks * 1e6 / (p->dec_us > 0 ? p->dec_us : 1.0));
  if (p->rd_steps)
    fprintf(stderr, "[lfm3 prof] read:   %llu steps, %llu toks, %.2f ms (%.1f ms/step, %.1f tok/s)\n",
            (unsigned long long)p->rd_steps, (unsigned long long)p->rd_toks, p->rd_us / 1e3,
            p->rd_us / 1e3 / (double)p->rd_steps, (double)p->rd_toks * 1e6 / (p->rd_us > 0 ? p->rd_us : 1.0));
  if (p->level >= 2)
    fprintf(stderr,
            "[lfm3 prof] parts (ms): emb=%.2f conv=%.2f qkv=%.2f qk=%.2f lsa=%.2f attn=%.2f out=%.2f ffn=%.2f "
            "norm=%.2f head=%.2f wait=%.2f\n",
            p->t_emb / 1e3, p->t_conv / 1e3, p->t_attn_qkv / 1e3, p->t_attn_qk / 1e3, p->t_attn_lsa / 1e3,
            p->t_attn_core / 1e3, p->t_attn_out / 1e3, p->t_ffn / 1e3, p->t_norm / 1e3, p->t_head / 1e3,
            p->t_wait / 1e3);
}

void lfm3_forward_destroy(Lfm3Forward *f)
{
  if (!f)
    return;
  prof_dump(f);
  /* SCOPE.md teardown order: drain ALL streams & background workers FIRST, before destroying events or buffers */
  if (f->npu_st)
    (void)gpu_stream_drain(f->npu_st);
  if (f->st)
    (void)gpu_stream_drain((void *)f->st);
  f->st_busy = false;
  lsa_closer_destroy(f->closer);
  for (uint32_t i = 0; f->lsa_work && i < f->close_max; i++)
    lsa_work_destroy(f->lsa_work[i]);
  free(f->lsa_work);
  if (f->npu_st)
    (void)hipStreamDestroy(f->npu_st), f->npu_st = NULL;
  npu_close(f->npu), f->npu = NULL;
  if (f->npu_ready)
    (void)hipEventDestroy(f->npu_ready), f->npu_ready = NULL;
  if (f->npu_packed)
    (void)hipEventDestroy(f->npu_packed), f->npu_packed = NULL;
  free(f->npu_wg), free(f->npu_wu), free(f->npu_c0), free(f->npu_c1);
  if (f->wait_ev)
    gpu_event_destroy(f->wait_ev);
  if (f->st)
    (void)hipStreamDestroy((hipStream_t)f->st);
  gpu_free_table(f->ledger, f->w->model, f->dev, f->in_joint);
  free(f->in_joint);
  free(f->dq_m);
  attn_core_destroy(f->attn[0]), attn_core_destroy(f->attn[1]);
  kv_pool_destroy(f->kv_pool);
  df_buffers_free(&f->d); /* before gpu_bufs_free (f->d borrows f->scratch) */
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  gpu_bufs_free(&f->bufs);
  free(f->w4a4);
  free(f->slot);
  if (f->df)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, f->df_in_joint);
  free(f->df_in_joint);
  free(f);
}

Lfm3Forward *lfm3_forward_create(const Lfm3Weights *w, const Lfm3Options *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !o || !o->max_tokens || !o->max_ctx || o->max_tokens > o->max_ctx || o->max_ctx > LFM3_MAX_CTX)
    return osmos_fail(err, "no weights or options, a step past the context, or a context past LFM3_MAX_CTX"), NULL;
  if (o->yarn_static_ctx && (o->stages || o->n_stages))
    return osmos_fail(err, "yarn_static_ctx cannot be combined with stages"), NULL;
  if (!o->yarn_static_ctx && !o->stages && o->n_stages != 0)
    return osmos_fail(err, "n_stages set without stages array"), NULL;
  if (o->int4 && o->npu)
    return osmos_fail(err, "lfm3: int4 cannot be combined with NPU dense Q8_0 offload"), NULL;
  const Lfm3Geometry *g = &w->geo;
  const uint64_t ring64 = (uint64_t)g->window + (uint64_t)o->max_tokens + LFM3_MAX_BACK;
  if (ring64 > OPS_ATTN_MAX_KEYS)
    return osmos_fail(err, "sliding window ring exceeds OPS_ATTN_MAX_KEYS"), NULL;

  Lfm3Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->prof.level = osmos_env_int("LFM3_PROFILE", 0, 0, 2);

  f->bf16_mm = w->layer[0].ffn_gate && w->layer[0].ffn_gate->type == QTYPE_BF16;
  f->want_int4 = o->int4;
  f->dq_mode = o->dense_quant, f->dq_calib = o->calib, f->has_calib = o->calib != NULL,
  f->calib_id = o->calib ? o->calib->identity : 0ull;
  f->w = w, f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx, f->ledger = o->ledger, f->bufs.ledger = o->ledger;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  f->ring = (uint32_t)ring64;
  f->yarn_from = o->yarn_from ? o->yarn_from : g->native_ctx;
  f->sparse_from = o->lsa_sparse_from ? o->lsa_sparse_from : LFM3_LSA_SPARSE_FROM;

  const Lfm3Stage *table = o->stages ? o->stages : lfm3_stages_default;
  const uint32_t nt = o->stages ? o->n_stages : lfm3_stages_default_n;
  bool ok = (o->yarn_static_ctx || stages_ok(table, nt) ||
             osmos_fail(err, "the YaRN stages: none, past LFM3_MAX_STAGES, not from 0, out of order, or a factor not 1-64"));
  f->yarn_static_ctx = o->yarn_static_ctx;
  if (ok && o->yarn_static_ctx)
    f->stages = 1, f->stage[0] = (Lfm3Stage){0, 0},
    ok = q4x_rope((uint32_t)g->head_dim, (uint32_t)g->rope_pairs, g->rope_base, f->yarn_from, o->yarn_static_ctx,
                  Q4X_THETA_HF, &f->rope_full[0]);
  for (uint32_t s = 0; ok && !o->yarn_static_ctx && s < nt; s++)
    f->stage[s] = table[s], f->stages = s + 1,
    ok = f->yarn_from <= UINT32_MAX / table[s].factor &&
         q4x_rope((uint32_t)g->head_dim, (uint32_t)g->rope_pairs, g->rope_base, f->yarn_from,
                  f->yarn_from * table[s].factor, Q4X_THETA_HF, &f->rope_full[s]);
  ok = ok && q4x_rope((uint32_t)g->head_dim, (uint32_t)g->head_dim / 2, g->rope_base_swa, g->native_ctx, g->native_ctx,
                      Q4X_THETA_HF, &f->rope_swa);
  if (!ok && (!err || !err[0]))
    osmos_fail(err, "the ropes refused (their shape, or a context past YaRN's reach)");

  Q4xDflashGeometry df_gw = {0};
  uint64_t df_scratch = 0;
  ok = ok && lfm3_df_validate(f, o->dflash, &df_gw, &df_scratch, err);
  ok = ok && (hipStreamCreate((hipStream_t *)&f->st) == hipSuccess || osmos_fail(err, "the step's stream not made"));
  ok = ok && ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "the step's wait event not made"));
  ok = ok && gpu_upload_table_dq(f->ledger, f->w->model, GPU_READ_PIECE, NULL, NULL,
                                 f->dq_mode != OSMOS_DQ_NONE ? lfm3_dq_policy : NULL, f, f->dq_calib, f->st, &f->dev,
                                 &f->dq_m, &f->dq_stats, err);
  ok = ok && transpose_conv_weights(f, err) && repack_w4a4(f, o->int4, err) && joints(f, err) &&
       (!o->lsa || lfm3_lsa_load(f, o->lsa, err)) && lfm3_kv_pool_make(f, o->kv_tokens, err);
  if (ok)
    f->head = lfm3_dev(f, w->embd), f->head_type = w->embd->type;
  ok = ok && (o->head == LFM3_HEAD_FILE || o->head == LFM3_HEAD_Q8_0 || osmos_fail(err, "a head this build does not make")) &&
       (o->head == LFM3_HEAD_FILE || head_q8(f, err));
  f->dq_calib = NULL;
  ok = ok && lfm3_bufs_make(f, o->dflash ? &df_gw : NULL, df_scratch, o->npu != NULL, err);
  ok = ok && lfm3_df_make(f, o->dflash, &df_gw, err);
  ok = ok && (!o->adapter || (o->adapter->n_embd == g->n_embd && o->adapter->n_layers == g->n_layers) ||
              osmos_fail(err, "adapter dimensions (%d x %d) mismatch model (%d x %d)", o->adapter->n_embd,
                         o->adapter->n_layers, g->n_embd, g->n_layers));
  ok = ok && osmos_adapter_gpu_upload(o->adapter, &o->adapter_ov, f->ledger, &f->ad, err);
  ok = ok && (!o->npu || npu_make(f, o, err));
  ok = ok && (hipDeviceSynchronize() == hipSuccess || osmos_fail(err, "GPU sync failed during forward create"));
  if (!ok)
    return lfm3_forward_destroy(f), (err && !*err ? osmos_fail(err, "the forward not made") : false), NULL;
  f->identity = compute_identity(f);
  return f;
}

uint64_t lfm3_identity(const Lfm3Forward *f) { return f ? f->identity : 0; }
void lfm3_forward_adapter_note(const Lfm3Forward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}

void lfm3_forward_npu_stats(const Lfm3Forward *f, uint64_t *calls, uint64_t *parts, double *wait_us)
{
  const NpuStats st = npu_stats(f ? f->npu : NULL);
  if (calls) *calls = st.calls;
  if (parts) *parts = st.parts;
  if (wait_us) *wait_us = st.wait_us;
}

void lfm3_forward_tap(Lfm3Forward *f, lfm3_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

uint64_t lfm3_forward_kv_bytes(const Lfm3Forward *f) { return f ? f->kv_bytes : 0; }
uint32_t lfm3_forward_kv_pages(const Lfm3Forward *f) { return f && f->kv_pool ? kv_pool_total(f->kv_pool) : 0; }
uint32_t lfm3_forward_kv_used(const Lfm3Forward *f) { return f && f->kv_pool ? kv_pool_used(f->kv_pool) : 0; }
bool lfm3_forward_kv_full(const Lfm3Forward *f) { return f ? f->kv_full : false; }
bool lfm3_forward_int4(const Lfm3Forward *f) { return f && f->int4; }
bool lfm3_forward_reads_apart(const Lfm3Forward *f) { return !f || !f->int4 || f->lsa; }
void lfm3_forward_kv_shuffle(Lfm3Forward *f, uint64_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, seed);
}

void lfm3_forward_dq_note(const Lfm3Forward *f, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  osmos_dq_note(f->dq_mode, f->dq_stats.n_q5k, f->dq_stats.n_q8, f->dq_stats.delta_bytes, f->dq_stats.calib_hits,
                f->has_calib, out, cap);
}

bool lfm3_calib_register(const Lfm3Forward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "lfm3: invalid calibration register arguments");
  const Lfm3Weights *w = f->w;
  if (w->embd && f->head && w->embd->n_dims == 2 && w->embd->dims[0] <= UINT32_MAX)
    if (!calib_tap_add_tensor(tap, w->embd->name, f->head, (uint32_t)w->embd->dims[0], err))
      return false;
  for (size_t i = 0; i < w->model->n_tensors; i++)
  {
    const GgufTensor *t = &w->model->tensors[i];
    if (!f->dev || !f->dev[i] || t->n_dims != 2 || t == w->embd || t->dims[0] > UINT32_MAX)
      continue;
    if (!calib_tap_add_tensor(tap, t->name, f->dev[i], (uint32_t)t->dims[0], err))
      return false;
  }
  return true;
}
