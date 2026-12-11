/* DFlash2's drafter for any target (osmos/dflash/dflash_core.h): z-lab/dflash's DFlash2DraftModel - the context's
   taps through fc and a norm into each layer's keys and values; a block (the anchor and masks, the target's embedding)
   through its layers (a dynamic convolution before and after the attention and the MLP), a norm, the target's output
   head, the candidate selector's greedy path. the target's calls through its DfHost (q4x's, Ink2's, LFM3's: each its
   own matrices' path and stream) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/dflash/dflash_core.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/run/draft.h"
#include "osmos/run/gpu.h"

#define F sizeof(float)

static const float *f32(const DfHost *h, const GgufTensor *t) { return (const float *)h->dev(h->ctx, t); }

static uint32_t ty(const DfHost *h, const GgufTensor *t) { return h->type ? h->type(h->ctx, t) : t->type; }

static uint32_t kv_of(const Q4xDflashGeometry *g) { return (uint32_t)(g->n_kv_heads * g->head_dim); }

static bool mat2(const DfHost *h, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                 uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  return h->mat2 ? h->mat2(h->ctx, t0, rows0, y0, ys0, t1, rows1, y1, ys1, cols, x, xs, n)
                 : h->mat(h->ctx, t0, rows0, cols, x, xs, n, y0, ys0) && h->mat(h->ctx, t1, rows1, cols, x, xs, n, y1, ys1);
}

bool df_buffers(DfBuf *d, OsmosLedger *l, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx,
                uint32_t ring)
{
  const uint64_t n = max_tokens, B = (uint64_t)g->block, D = (uint64_t)g->n_embd,
                 V = (uint64_t)(g->valid_vocab ? g->valid_vocab : g->n_vocab);
  const uint64_t kv = (uint64_t)g->n_kv_heads * g->head_dim, q = (uint64_t)g->n_heads * g->head_dim;
  const uint64_t rows = n > B ? n : B, dyn = g->conv_group ? 2ull * Q4X_DFLASH_CONV * (D / (uint64_t)g->conv_group) : 1;
  const uint64_t R = (uint64_t)g->sel_rank;
  const uint64_t ff = (uint64_t)g->ff, k = (uint64_t)g->sel_top_k, iota = (uint64_t)max_ctx + B;
  const uint64_t amax_b = ops_argmax_scratch((uint32_t)B), mk_b = q4x_df_markov_scratch((uint32_t)B);
  const uint64_t amax_bytes = amax_b > mk_b ? amax_b : mk_b;
  const GpuWant want[] = {
      {&d->th, rows * D * F},  {&d->k, rows * kv * F},  {&d->v, rows * kv * F},    {&d->h, B * D * F},
      {&d->x, B * D * F},      {&d->xc, B * D * F},     {&d->dyn, B * dyn * F},    {&d->q, B * q * F},
      {&d->att, B * q * F},    {&d->a, B * D * F},      {&d->gate, B * ff * F},    {&d->up, B * ff * F},
      {&d->hn, B * D * F},     {&d->logits, B * V * F}, {&d->hp, B * (uint64_t)g->sel_rank * F},
      {&d->val, B * k * F},    {&d->idx, B * k * 4},    {&d->top_p, B * F},        {&d->top_part, q4x_top_scratch((uint32_t)B)},
      {&d->path, B * 4},       {&d->top_id, B * 4},     {&d->tok, B * 4},          {&d->iota, iota * 4},
      {&d->mrow, B * R * F},   {&d->mlog, B * V * F},   {&d->c1, B * F},           {&d->c2, B * F},
      {&d->amax, amax_bytes},  {&d->lpos, B * 4},       {&d->yl, B * 4},           {&d->spos, rows * 4},
  };
  d->seed_cap = (uint32_t)rows;
  d->mlog_floats = B * V;
  bool ok = gpu_bufs_alloc(&d->bufs, l, want, sizeof want / sizeof *want) && gpu_bufs_host(&d->bufs, l, &d->pin_tok, B * 4) &&
            gpu_bufs_host(&d->bufs, l, &d->pin_path, B * 4) && gpu_bufs_host(&d->bufs, l, &d->pin_idx, B * k * 4) &&
            gpu_bufs_host(&d->bufs, l, &d->pin_val, B * k * F) && gpu_bufs_host(&d->bufs, l, &d->pin_p, B * F) &&
            gpu_bufs_host(&d->bufs, l, &d->pin_c1, B * F) && gpu_bufs_host(&d->bufs, l, &d->pin_c2, B * F) &&
            gpu_bufs_host(&d->bufs, l, &d->pin_bias, F) && gpu_bufs_host(&d->bufs, l, &d->pin_lpos, B * 4) &&
            gpu_bufs_host(&d->bufs, l, &d->pin_yl, B * 4) && gpu_bufs_host(&d->bufs, l, &d->pin_spos, rows * 4);
  int32_t *h = ok ? malloc(iota * 4) : NULL;
  for (uint64_t i = 0; h && i < iota; i++)
    h[i] = (int32_t)i;
  for (uint64_t i = 1; h && i < B; i++) /* the block's tokens after its anchor: the mask */
    d->pin_tok[i] = g->mask_token;
  ok = h && hipMemcpy(d->iota, h, iota * 4, hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(d->tok, d->pin_tok, B * 4, hipMemcpyHostToDevice) == hipSuccess;
  free(h);
  const uint32_t ring_fmt = df_ring_f16(g) ? ATTN_ROWS_F16 : ATTN_ROWS_F32;
  const AttnCoreDesc ad = {.heads = (uint32_t)g->n_heads, .kv_heads = (uint32_t)g->n_kv_heads, .dk = (uint32_t)g->head_dim,
                           .dv = (uint32_t)g->head_dim, .k_rows = ring_fmt, .v_rows = ring_fmt,
                           .window = (uint32_t)g->window, .scaling = 1.0f / sqrtf((float)Q4X_DF_HEAD),
                           .term = ATTN_TERM_NONE, .sink = ATTN_SINK_NONE, .gate = ATTN_GATE_NONE,
                           .block = ATTN_BLOCK_DRAFT, .slots = ring, .max_tokens = (uint32_t)B,
                           .max_keys = ring + (uint32_t)B, .causal = g->causal};
  const uint64_t sb = attn_core_scratch(&ad);
  if (ok && sb)
    ok = gpu_bufs_one(&d->bufs, l, &d->attn_scratch, sb);
  char err[OSMOS_ERR];
  return ok && (d->attn = attn_core_create(&ad, d->attn_scratch, sb, err)) != NULL &&
         (d->wait_ev = gpu_event_create()) != NULL && (d->seed_ev = gpu_event_create()) != NULL;
}

void df_buffers_free(DfBuf *d)
{
  gpu_event_destroy(d->seed_ev);
  gpu_event_destroy(d->wait_ev);
  attn_core_destroy(d->attn);
  gpu_bufs_free(&d->bufs); /* (its device and pinned buffers alike: the record's) */
  memset(d, 0, sizeof *d);
}

/* a layer's keys (normed a head, rotated) and values of n rows of x at positions pos into d.k, d.v */
static bool keys(const DfHost *h, const Q4xDflash *df, const Q4xDflashLayer *L, DfBuf *d, const float *x, uint32_t n,
                 const int32_t *pos)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads;
  return mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, x, D, n) &&
         ops_rms(d->k, Q4X_DF_HEAD, Q4X_DF_HEAD, f32(h, L->k_norm), g->eps, n * kh, d->k, Q4X_DF_HEAD, h->stream) &&
         q4x_df_rope(d->k, n, kh, kv, pos, g->rope_base, h->stream);
}

bool df_seed(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, const float *taps, int32_t from,
             uint32_t n)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads, T = (uint32_t)g->n_taps * D;
  const int32_t *pos = d->iota + from;
  const bool f16 = df_ring_f16(g);
  const bool th_x16 = h->x16 && h->overflow && h->mat_n && n <= MM_MAX_TOKENS;
  bool ok = h->mat(h->ctx, df->fc, D, T, taps, T, n, d->th, D) &&
            (th_x16 ? ops_rms_x16(d->th, D, D, f32(h, df->hidden_norm), g->eps, n, d->th, D, h->x16, h->overflow,
                                  h->stream)
                    : ops_rms(d->th, D, D, f32(h, df->hidden_norm), g->eps, n, d->th, D, h->stream));
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    if (f16)
    {
      const GgufTensor *ts[2] = {L->k, L->v};
      const uint32_t rs[2] = {kv, kv};
      float *const ys[2] = {d->k, d->v};
      const Q4xDfRingRun rr = {r->k[l], r->v[l], r->ring, 0u, n, from};
      ok = (th_x16 ? h->mat_n(h->ctx, ts, rs, ys, rs, 2, D, d->th, D, n, true)
                   : mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, d->th, D, n)) &&
           q4x_df_k_rms_rope_ring_f16(&rr, 1, d->k, d->v, kh, kv, f32(h, L->k_norm), g->eps, g->rope_base, h->stream);
    }
    else
    {
      ok = keys(h, df, L, d, d->th, n, pos) && q4x_df_ring(r->k[l], r->ring, d->k, n, kv, from, h->stream) &&
           q4x_df_ring(r->v[l], r->ring, d->v, n, kv, from, h->stream);
    }
  }
  return ok;
}

bool df_seed_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes,
                   const float *taps, const int32_t *from, const uint32_t *n)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads, T = (uint32_t)g->n_taps * D;
  if (!lanes)
    return true;
  uint64_t total64 = 0;
  for (uint32_t i = 0; i < lanes; i++)
    total64 += n[i];
  if (!total64 || total64 > d->seed_cap)
    return false;
  const uint32_t total = (uint32_t)total64;
  hipStream_t s = (hipStream_t)h->stream;
  const bool f16 = df_ring_f16(g);
  bool ok = true;
  if (!f16)
  {
    if (!gpu_event_wait(d->seed_ev, false))
      return false;
    for (uint32_t i = 0, at = 0; i < lanes; i++)
      for (uint32_t j = 0; j < n[i]; j++)
        d->pin_spos[at++] = from[i] + (int32_t)j;
    ok = hipMemcpyAsync(d->spos, d->pin_spos, (uint64_t)total * 4, hipMemcpyHostToDevice, s) == hipSuccess &&
         hipEventRecord((hipEvent_t)d->seed_ev, s) == hipSuccess;
  }
  ok = ok && h->mat(h->ctx, df->fc, D, T, taps, T, total, d->th, D) &&
       ops_rms(d->th, D, D, f32(h, df->hidden_norm), g->eps, total, d->th, D, s);
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    ok = f16 ? mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, d->th, D, total)
             : keys(h, df, L, d, d->th, total, d->spos);
    for (uint32_t i0 = 0, t0 = 0; ok && i0 < lanes; i0 += Q4X_DF_RING_RUNS)
    {
      Q4xDfRingRun rr[Q4X_DF_RING_RUNS];
      const uint32_t m = lanes - i0 < Q4X_DF_RING_RUNS ? lanes - i0 : Q4X_DF_RING_RUNS;
      for (uint32_t j = 0; j < m; j++)
      {
        const uint32_t i = i0 + j;
        rr[j] = (Q4xDfRingRun){r[i].k[l], r[i].v[l], r[i].ring, t0, n[i], from[i]};
        t0 += n[i];
      }
      ok = f16 ? q4x_df_k_rms_rope_ring_f16(rr, m, d->k, d->v, kh, kv, f32(h, L->k_norm), g->eps, g->rope_base, s)
               : q4x_df_ring_runs(rr, m, d->k, d->v, kv, s);
    }
  }
  return ok;
}

/* x convolved (its dynamic kernel's half `which`, its base kernel's) into y: a block's B tokens */
static bool conv(const DfHost *h, const Q4xDflash *df, DfBuf *d, const GgufTensor *base, const float *x, int which,
                 float *y, uint32_t B)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, groups = D / (uint32_t)g->conv_group, half = Q4X_DFLASH_CONV * groups;
  return q4x_df_conv(x, B, D, (uint32_t)g->conv_group, f32(h, base) + (uint64_t)which * Q4X_DFLASH_CONV * D,
                     d->dyn + (uint64_t)which * half, 2 * half, y, h->stream);
}

/* DSpark's layer (no convolutions): Qwen3's pre-norm block on the block's B tokens, the context's keys from ctx_from.
   d->x (and h->x16 when use_x16) already holds attn_norm(d->h); exits with next_w norm in next_dst (and h->x16). */
static bool plain_layer(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int l, uint32_t B,
                        int32_t pos0, int32_t ctx_from, bool use_x16, const GgufTensor *next_w, float *next_dst)
{
  const Q4xDflashGeometry *g = &df->geo;
  const Q4xDflashLayer *L = &df->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim), ff = (uint32_t)g->ff;
  const uint32_t H = (uint32_t)g->n_heads, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads;
  void *s = h->stream;
  const GgufTensor *qkv_t[3] = {L->q, L->k, L->v};
  const uint32_t qkv_r[3] = {q, kv, kv};
  float *const qkv_y[3] = {d->q, d->k, d->v};
  const GgufTensor *gu_t[2] = {L->gate, L->up};
  const uint32_t gu_r[2] = {ff, ff};
  float *const gu_y[2] = {d->gate, d->up};
  const Q4xX16 sw_side = {h->x16, h->overflow, ff, 0u};
  const bool att_x16 = use_x16 && df_ring_f16(g);
  return (h->mat_n ? h->mat_n(h->ctx, qkv_t, qkv_r, qkv_y, qkv_r, 3, D, d->x, D, B, use_x16)
                   : h->mat(h->ctx, L->q, q, D, d->x, D, B, d->q, q) &&
                         mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, d->x, D, B)) &&
         q4x_df_qk_rms_rope(d->q, d->k, B, H, kh, q, kv, f32(h, L->q_norm), f32(h, L->k_norm), g->eps, NULL, pos0,
                            g->rope_base, s) &&
         attn_core_run(d->attn,
                       &(AttnStep){.q = d->q, .n_tok = B, .pos0 = (uint32_t)pos0, .out = d->att,
                                   .x16 = att_x16 ? h->x16 : NULL, .overflow = att_x16 ? h->overflow : NULL,
                                   .keys = {.k = r->k[l], .v = r->v[l], .key0 = (uint32_t)ctx_from, .own_k = d->k,
                                            .own_v = d->v}},
                       s) &&
         (h->mat_n ? h->mat_n(h->ctx, &L->out, &D, &d->a, &D, 1, q, d->att, q, B, att_x16)
                   : h->mat(h->ctx, L->out, D, q, d->att, q, B, d->a, D)) &&
         (use_x16 ? ops_rms_add_rms_x16(d->h, d->a, NULL, f32(h, L->ffn_norm), g->eps, D, B, d->x, h->x16, h->overflow,
                                        s)
                  : ops_rms_add_rms(d->h, d->a, NULL, f32(h, L->ffn_norm), g->eps, D, B, d->x, s)) &&
         (h->mat_n ? h->mat_n(h->ctx, gu_t, gu_r, gu_y, gu_r, 2, D, d->x, D, B, use_x16)
                   : mat2(h, L->gate, ff, d->gate, ff, L->up, ff, d->up, ff, D, d->x, D, B)) &&
         q4x_swiglu(d->gate, d->up, (uint64_t)B * ff, use_x16 ? NULL : d->gate, use_x16 ? &sw_side : NULL, s) &&
         (h->mat_n ? h->mat_n(h->ctx, &L->down, &D, &d->a, &D, 1, ff, d->gate, ff, B, use_x16)
                   : h->mat(h->ctx, L->down, D, ff, d->gate, ff, B, d->a, D)) &&
         (use_x16 ? ops_rms_add_rms_x16(d->h, d->a, NULL, next_w ? f32(h, next_w) : NULL, g->eps, D, B, next_dst,
                                        next_w ? h->x16 : NULL, h->overflow, s)
                  : ops_rms_add_rms(d->h, d->a, NULL, next_w ? f32(h, next_w) : NULL, g->eps, D, B, next_dst, s));
}

/* a layer on the block's B tokens of d.h at positions pos0 .., the context's keys from ctx_from */
static bool block_layer(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int l, uint32_t B,
                        int32_t pos0, int32_t ctx_from)
{
  const Q4xDflashGeometry *g = &df->geo;
  const Q4xDflashLayer *L = &df->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim), ff = (uint32_t)g->ff;
  const uint32_t dyn = 2 * Q4X_DFLASH_CONV * (D / (uint32_t)g->conv_group), H = (uint32_t)g->n_heads;
  const int32_t *pos = d->iota + pos0;
  void *s = h->stream;
  return ops_rms(d->h, D, D, f32(h, L->attn_norm), g->eps, B, d->x, D, s) &&
         h->mat(h->ctx, L->attn_conv_proj, dyn, D, d->x, D, B, d->dyn, dyn) &&
         conv(h, df, d, L->attn_conv, d->x, 0, d->xc, B) && h->mat(h->ctx, L->q, q, D, d->xc, D, B, d->q, q) &&
         ops_rms(d->q, Q4X_DF_HEAD, Q4X_DF_HEAD, f32(h, L->q_norm), g->eps, B * H, d->q, Q4X_DF_HEAD, s) &&
         q4x_df_rope(d->q, B, H, q, pos, g->rope_base, s) && keys(h, df, L, d, d->xc, B, pos) &&
         attn_core_run(d->attn,
                       &(AttnStep){.q = d->q, .n_tok = B, .pos0 = (uint32_t)pos0, .out = d->att,
                                   .keys = {.k = r->k[l], .v = r->v[l], .key0 = (uint32_t)ctx_from, .own_k = d->k,
                                            .own_v = d->v}},
                       s) &&
         h->mat(h->ctx, L->out, D, q, d->att, q, B, d->a, D) && conv(h, df, d, L->attn_conv, d->a, 1, d->x, B) &&
         ops_add(d->h, d->x, (uint64_t)B * D, s) && ops_rms(d->h, D, D, f32(h, L->ffn_norm), g->eps, B, d->x, D, s) &&
         h->mat(h->ctx, L->ffn_conv_proj, dyn, D, d->x, D, B, d->dyn, dyn) &&
         conv(h, df, d, L->ffn_conv, d->x, 0, d->xc, B) &&
         mat2(h, L->gate, ff, d->gate, ff, L->up, ff, d->up, ff, D, d->xc, D, B) &&
         q4x_swiglu(d->gate, d->up, (uint64_t)B * ff, d->gate, NULL, s) &&
         h->mat(h->ctx, L->down, D, ff, d->gate, ff, B, d->a, D) && conv(h, df, d, L->ffn_conv, d->a, 1, d->x, B) &&
         ops_add(d->h, d->x, (uint64_t)B * D, s);
}

/* DSpark's heads on the block's output (d.h): its norm, the target's head at every place from the anchor's, the
   markov chain on the GPU (each pick the next place's prev, never the host's), the confidence head's two dots - then
   one wait, the picks and confidences read, cut by the floors */
static int spark_heads(const DfHost *h, const Q4xDflash *df, DfBuf *d, uint32_t n, bool hn_ready, bool x16_ready,
                       float conf_min, float cum_min, int32_t *drafts, float *conf, char *err)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab, R = (uint32_t)g->sel_rank;
  const GgufTensor *w1 = df->sel_pred, *w2 = df->sel_succ, *cp = df->conf_proj;
  const uint64_t cp_value = cp->bytes / (uint64_t)(D + R); /* (a type of one value a block: the loader's check) */
  hipStream_t s = (hipStream_t)h->stream;
  bool ok = hn_ready || ops_rms(d->h, D, D, f32(h, df->output_norm), g->eps, n, d->hn, D, s);
  if (ok && h->seen)
    h->seen(h->ctx, d->hn, (uint64_t)n * D);
  ok = ok && (h->head_ready ? h->head_ready(h->ctx, d->hn, D, n, d->logits, x16_ready)
                            : h->head(h->ctx, d->hn, D, n, d->logits));
  const bool fused_mk = q4x_df_markov_takes(ty(h, w2), R, 1);
  for (uint32_t i = 0; ok && i < n; i++)
  {
    float *row = d->logits + (uint64_t)i * V;
    const int32_t *prev = i ? d->path + i - 1 : d->tok; /* the anchor, then the pick before */
    float *mr = d->mrow + (uint64_t)i * R;
    ok = ops_embed(ty(h, w1), h->dev(h->ctx, w1), R, prev, 1, 1, mr, s) &&
         (fused_mk ? q4x_df_markov_pick(ty(h, w2), h->dev(h->ctx, w2), mr, row, V, V, R, 1, d->path + i, d->amax, s)
                   : mv_strided(ty(h, w2), h->dev(h->ctx, w2), V, R, mr, R, 1, d->mlog, V, s) &&
                         ops_add(row, d->mlog, V, s) && ops_argmax(row, V, 1, V, d->path + i, d->amax, s));
  }
  const uint8_t *cpw = h->dev(h->ctx, cp);
  ok = ok && mv_strided(cp->type, cpw, 1, D, d->hn, D, n, d->c1, 1, s) &&
       mv_strided(cp->type, cpw + cp_value * D, 1, R, d->mrow, R, n, d->c2, 1, s) &&
       hipMemcpyAsync(d->pin_path, d->path, n * 4, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_c1, d->c1, n * F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_c2, d->c2, n * F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_bias, f32(h, df->conf_bias), F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       (!h->before_sync || h->before_sync(h->ctx)) && gpu_stream_wait(d->wait_ev, s, true);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (a draft)"), -1;
  if (h->after_sync && !h->after_sync(h->ctx, err))
    return -1;
  float cum = 1;
  uint32_t kept = 0;
  for (; kept < n && d->pin_path[kept] >= 0; kept++) /* (a NaN row's pick -1: the drafts end there) */
  {
    const float p = 1.0f / (1.0f + expf(-(d->pin_c1[kept] + d->pin_c2[kept] + *d->pin_bias)));
    if (!draft_accept(p, conf_min, cum_min, &cum))
      break;
    drafts[kept] = d->pin_path[kept], conf[kept] = p;
  }
  return (int)kept;
}

int df_draft(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int32_t y, int32_t pos0,
             int32_t ctx_from, uint32_t n, float conf_min, float cum_min, int32_t *drafts, float *conf, char *err)
{
  if (!n)
    return 0;
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t B = (uint32_t)g->block, D = (uint32_t)g->n_embd,
                 V = (uint32_t)(g->valid_vocab ? g->valid_vocab : g->n_vocab), R = (uint32_t)g->sel_rank;
  const uint32_t K = (uint32_t)g->sel_top_k;
  hipStream_t s = (hipStream_t)h->stream;
  d->pin_tok[0] = y; /* (the pinned row free: the draft before synchronized at its end) */
  const bool plain = !g->conv_group;
  const bool use_x16 = plain && h->x16 && h->overflow && h->mat_n && B <= MM_MAX_TOKENS;
  bool ok = hipMemcpyAsync(d->tok, d->pin_tok, 4, hipMemcpyHostToDevice, s) == hipSuccess &&
            h->embed(h->ctx, d->tok, B, d->h);
  if (ok && plain && g->n_layers > 0)
    ok = use_x16 ? ops_rms_x16(d->h, D, D, f32(h, df->layer[0].attn_norm), g->eps, B, d->x, D, h->x16, h->overflow, s)
                 : ops_rms(d->h, D, D, f32(h, df->layer[0].attn_norm), g->eps, B, d->x, D, s);
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    if (plain)
    {
      const bool last = l + 1 == g->n_layers;
      const GgufTensor *next_w = last ? (g->confidence ? df->output_norm : NULL) : df->layer[l + 1].attn_norm;
      float *next_dst = last ? d->hn : d->x;
      ok = plain_layer(h, df, d, r, l, B, pos0, ctx_from, use_x16, next_w, next_dst);
    }
    else
    {
      ok = block_layer(h, df, d, r, l, B, pos0, ctx_from);
    }
  }
  if (g->confidence)
  {
    const bool hn_ready = plain && g->n_layers > 0;
    return ok ? spark_heads(h, df, d, n, hn_ready, hn_ready && use_x16 && n == B, conf_min, cum_min, drafts, conf, err)
              : (osmos_fail(err, "a GPU call failed (a draft)"), -1);
  }
  /* the block's places after the anchor: the norm, the head, the selector (only the n requested rows) */
  ok = ok && ops_rms(d->h, D, D, f32(h, df->output_norm), g->eps, B, d->hn, D, s);
  if (ok && h->seen)
    h->seen(h->ctx, d->hn, (uint64_t)B * D);
  ok = ok && h->head(h->ctx, d->hn + D, D, n, d->logits);
  if (ok && g->softcap > 0.0f && !g->softcap_after)
    ok = ops_softcap(d->logits, (uint64_t)n * V, g->softcap, s);
  ok = ok && q4x_df_topk(d->logits, n, V, K, d->val, d->idx, s) &&
       h->mat(h->ctx, df->sel_proj, R, D, d->hn + D, D, n, d->hp, R) &&
       q4x_df_select(d->val, d->idx, n, K, d->hp, R, h->dev(h->ctx, df->sel_pred), h->dev(h->ctx, df->sel_succ),
                     (uint32_t)g->n_vocab, y, g->softcap_after ? g->softcap : 0.0f, d->path, s);
  if (ok && g->softcap > 0.0f && g->softcap_after)
    ok = ops_softcap(d->logits, (uint64_t)n * V, g->softcap, s);
  ok = ok && q4x_top_fast(d->logits, V, n, V, d->top_id, d->top_p, d->top_part, s) &&
       hipMemcpyAsync(d->pin_path, d->path, n * 4, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_idx, d->idx, n * K * 4, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_val, d->val, n * K * F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_p, d->top_p, n * F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       (!h->before_sync || h->before_sync(h->ctx)) && gpu_stream_wait(d->wait_ev, s, true);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (a draft)"), -1;
  if (h->after_sync && !h->after_sync(h->ctx, err))
    return -1;
  /* a draft's confidence: the head's probability of it at its place - the greatest's (q4x_top) scaled by its logit
     below the greatest's (both the top-k's: the pick is one of its candidates, the greatest its first) */
  float cum = 1;
  uint32_t kept = 0;
  for (; kept < n; kept++)
  {
    const int32_t *ids = d->pin_idx + (uint64_t)kept * K;
    const float *val = d->pin_val + (uint64_t)kept * K;
    if (d->pin_path[kept] < 0)
      break; /* selector saw NaN or no valid candidate: drop this suffix (0 drafts if kept == 0) */
    uint32_t c = 0;
    while (c < K && ids[c] != d->pin_path[kept])
      c++;
    if (c == K)
      return osmos_fail(err, "the selector's pick not one of its candidates"), -1;
    const float vc = g->softcap_after && g->softcap > 0.0f ? g->softcap * tanhf(val[c] / g->softcap) : val[c];
    const float v0 = g->softcap_after && g->softcap > 0.0f ? g->softcap * tanhf(val[0] / g->softcap) : val[0];
    const float p = d->pin_p[kept] * expf(vc - v0);
    if (!draft_accept(p, conf_min, cum_min, &cum))
      break;
    drafts[kept] = d->pin_path[kept], conf[kept] = p;
  }
  return (int)kept;
}

/* DSpark's layer over several lanes' blocks (lane-major rows, B a lane's): every matrix, norm and rotation on all
   rows at once (each row its own position: d.lpos), each lane's attention over its own rings. d->x (and h->x16 when
   use_x16) already holds attn_norm(d->h); exits with next_w norm in next_dst (and h->x16). */
static bool plain_layer_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int l, uint32_t lanes,
                              uint32_t B, const int32_t *pos0, const int32_t *ctx_from, bool use_x16,
                              const GgufTensor *next_w, float *next_dst)
{
  const Q4xDflashGeometry *g = &df->geo;
  const Q4xDflashLayer *L = &df->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim), ff = (uint32_t)g->ff;
  const uint32_t H = (uint32_t)g->n_heads, kv = kv_of(g), kh = (uint32_t)g->n_kv_heads, N = lanes * B;
  void *s = h->stream;
  const GgufTensor *qkv_t[3] = {L->q, L->k, L->v};
  const uint32_t qkv_r[3] = {q, kv, kv};
  float *const qkv_y[3] = {d->q, d->k, d->v};
  const GgufTensor *gu_t[2] = {L->gate, L->up};
  const uint32_t gu_r[2] = {ff, ff};
  float *const gu_y[2] = {d->gate, d->up};
  const Q4xX16 sw_side = {h->x16, h->overflow, ff, 0u};
  const bool att_x16 = use_x16 && df_ring_f16(g);
  bool ok = (h->mat_n ? h->mat_n(h->ctx, qkv_t, qkv_r, qkv_y, qkv_r, 3, D, d->x, D, N, use_x16)
                      : h->mat(h->ctx, L->q, q, D, d->x, D, N, d->q, q) &&
                            mat2(h, L->k, kv, d->k, kv, L->v, kv, d->v, kv, D, d->x, D, N)) &&
            q4x_df_qk_rms_rope(d->q, d->k, N, H, kh, q, kv, f32(h, L->q_norm), f32(h, L->k_norm), g->eps, d->lpos, 0,
                               g->rope_base, s);
  for (uint32_t i0 = 0; ok && i0 < lanes; i0 += 16)
  {
    AttnStep st[16];
    const uint32_t m = lanes - i0 < 16 ? lanes - i0 : 16;
    for (uint32_t j = 0; j < m; j++)
    {
      const uint32_t i = i0 + j;
      st[j] = (AttnStep){.q = d->q + (uint64_t)i * B * q, .n_tok = B, .pos0 = (uint32_t)pos0[i],
                         .out = d->att + (uint64_t)i * B * q,
                         .x16 = att_x16 ? h->x16 : NULL, .overflow = att_x16 ? h->overflow : NULL,
                         .x16_row0 = att_x16 ? i * B : 0u,
                         .keys = {.k = r[i].k[l], .v = r[i].v[l], .key0 = (uint32_t)ctx_from[i],
                                  .own_k = d->k + (uint64_t)i * B * kv, .own_v = d->v + (uint64_t)i * B * kv}};
    }
    ok = attn_core_run_many(d->attn, st, m, s);
  }
  return ok &&
         (h->mat_n ? h->mat_n(h->ctx, &L->out, &D, &d->a, &D, 1, q, d->att, q, N, att_x16)
                   : h->mat(h->ctx, L->out, D, q, d->att, q, N, d->a, D)) &&
         (use_x16 ? ops_rms_add_rms_x16(d->h, d->a, NULL, f32(h, L->ffn_norm), g->eps, D, N, d->x, h->x16, h->overflow,
                                        s)
                  : ops_rms_add_rms(d->h, d->a, NULL, f32(h, L->ffn_norm), g->eps, D, N, d->x, s)) &&
         (h->mat_n ? h->mat_n(h->ctx, gu_t, gu_r, gu_y, gu_r, 2, D, d->x, D, N, use_x16)
                   : mat2(h, L->gate, ff, d->gate, ff, L->up, ff, d->up, ff, D, d->x, D, N)) &&
         q4x_swiglu(d->gate, d->up, (uint64_t)N * ff, use_x16 ? NULL : d->gate, use_x16 ? &sw_side : NULL, s) &&
         (h->mat_n ? h->mat_n(h->ctx, &L->down, &D, &d->a, &D, 1, ff, d->gate, ff, N, use_x16)
                   : h->mat(h->ctx, L->down, D, ff, d->gate, ff, N, d->a, D)) &&
         (use_x16 ? ops_rms_add_rms_x16(d->h, d->a, NULL, next_w ? f32(h, next_w) : NULL, g->eps, D, N, next_dst,
                                        next_w ? h->x16 : NULL, h->overflow, s)
                  : ops_rms_add_rms(d->h, d->a, NULL, next_w ? f32(h, next_w) : NULL, g->eps, D, N, next_dst, s));
}

bool df_draft_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes, const int32_t *y,
                    const int32_t *pos0, const int32_t *ctx_from, const uint32_t *n, float conf_min, float cum_min,
                    int32_t *drafts, float *conf, uint32_t stride, int *counts, char *err)
{
  const Q4xDflashGeometry *g = &df->geo;
  const uint32_t B = (uint32_t)g->block, D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab, R = (uint32_t)g->sel_rank;
  if (!g->confidence || g->conv_group || !lanes)
    return osmos_fail(err, "df_draft_lanes: DSpark's drafter (no convolutions), one lane or more");
  uint32_t most = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!n[i] || n[i] > B)
      return osmos_fail(err, "df_draft_lanes: a lane's drafts 1 .. the block");
    most = n[i] > most ? n[i] : most;
  }
  const uint32_t N = lanes * B;
  hipStream_t s = (hipStream_t)h->stream;
  for (uint32_t i = 0; i < lanes; i++) /* (the pinned rows free: the draft before synchronized at its end) */
  {
    d->pin_yl[i] = y[i];
    for (uint32_t j = 0; j < B; j++)
      d->pin_tok[i * B + j] = j ? g->mask_token : y[i], d->pin_lpos[i * B + j] = pos0[i] + (int32_t)j;
  }
  const bool use_x16 = h->x16 && h->overflow && h->mat_n && N <= MM_MAX_TOKENS;
  bool ok = hipMemcpyAsync(d->tok, d->pin_tok, N * 4, hipMemcpyHostToDevice, s) == hipSuccess &&
            hipMemcpyAsync(d->lpos, d->pin_lpos, N * 4, hipMemcpyHostToDevice, s) == hipSuccess &&
            hipMemcpyAsync(d->yl, d->pin_yl, lanes * 4, hipMemcpyHostToDevice, s) == hipSuccess &&
            h->embed(h->ctx, d->tok, N, d->h);
  if (ok && g->n_layers > 0)
    ok = use_x16 ? ops_rms_x16(d->h, D, D, f32(h, df->layer[0].attn_norm), g->eps, N, d->x, D, h->x16, h->overflow, s)
                 : ops_rms(d->h, D, D, f32(h, df->layer[0].attn_norm), g->eps, N, d->x, D, s);
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const bool last = l + 1 == g->n_layers;
    ok = plain_layer_lanes(h, df, d, r, l, lanes, B, pos0, ctx_from, use_x16,
                           last ? df->output_norm : df->layer[l + 1].attn_norm, last ? d->hn : d->x);
  }
  /* the heads: every row's norm and logits (lane-major), then the chain a place at a time over every lane - place
     i's prevs the lanes' anchors, then their picks at i - 1 (the picks place-major: d.path[i * lanes + lane]) */
  const GgufTensor *w1 = df->sel_pred, *w2 = df->sel_succ, *cp = df->conf_proj;
  const uint64_t cp_value = cp->bytes / (uint64_t)(D + R);
  const bool hn_ready = g->n_layers > 0;
  ok = ok && (hn_ready || ops_rms(d->h, D, D, f32(h, df->output_norm), g->eps, N, d->hn, D, s));
  if (ok && h->seen)
    h->seen(h->ctx, d->hn, (uint64_t)N * D);
  ok = ok && (h->head_ready ? h->head_ready(h->ctx, d->hn, D, N, d->logits, hn_ready && use_x16)
                            : h->head(h->ctx, d->hn, D, N, d->logits));
  const bool fused_mk = q4x_df_markov_takes(ty(h, w2), R, lanes);
  for (uint32_t i = 0; ok && i < most; i++)
  {
    const int32_t *prev = i ? d->path + (uint64_t)(i - 1) * lanes : d->yl;
    float *mrow = d->mrow + (uint64_t)i * lanes * R;
    float *lrow = d->logits + (uint64_t)i * V;
    int32_t *prow = d->path + (uint64_t)i * lanes;
    ok = ops_embed(ty(h, w1), h->dev(h->ctx, w1), R, prev, lanes, 1, mrow, s) &&
         (fused_mk ? q4x_df_markov_pick(ty(h, w2), h->dev(h->ctx, w2), mrow, lrow, B * V, V, R, lanes, prow, d->amax, s)
                   : mv_strided(ty(h, w2), h->dev(h->ctx, w2), V, R, mrow, R, lanes, d->mlog, V, s) &&
                         ops_add_strided(lrow, B * V, d->mlog, V, V, lanes, s) &&
                         ops_argmax(lrow, V, lanes, B * V, prow, d->amax, s));
  }
  const uint8_t *cpw = h->dev(h->ctx, cp);
  ok = ok && mv_strided(cp->type, cpw, 1, D, d->hn, D, N, d->c1, 1, s) &&
       mv_strided(cp->type, cpw + cp_value * D, 1, R, d->mrow, R, most * lanes, d->c2, 1, s) &&
       hipMemcpyAsync(d->pin_path, d->path, (uint64_t)most * lanes * 4, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_c1, d->c1, (uint64_t)N * F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_c2, d->c2, (uint64_t)most * lanes * F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       hipMemcpyAsync(d->pin_bias, f32(h, df->conf_bias), F, hipMemcpyDeviceToHost, s) == hipSuccess &&
       (!h->before_sync || h->before_sync(h->ctx)) && gpu_stream_wait(d->wait_ev, s, true);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (a draft)");
  if (h->after_sync && !h->after_sync(h->ctx, err))
    return false;
  for (uint32_t j = 0; j < lanes; j++) /* each lane's floors as df_draft's */
  {
    float cum = 1;
    uint32_t kept = 0;
    for (; kept < n[j]; kept++)
    {
      const int32_t pick = d->pin_path[(uint64_t)kept * lanes + j];
      if (pick < 0)
        break;
      const float p = 1.0f / (1.0f + expf(-(d->pin_c1[(uint64_t)j * B + kept] +
                                            d->pin_c2[(uint64_t)kept * lanes + j] + *d->pin_bias)));
      if (!draft_accept(p, conf_min, cum_min, &cum))
        break;
      drafts[(uint64_t)j * stride + kept] = pick, conf[(uint64_t)j * stride + kept] = p;
    }
    counts[j] = (int)kept;
  }
  return true;
}

bool df_validate_taps(const Q4xDflashGeometry *dg, int n_layers, bool final_tap, int *tap_of, int tap_of_cap,
                      char *err)
{
  for (int l = 0; tap_of && l < tap_of_cap; l++)
    tap_of[l] = -1;
  if (!dg)
    return true;
  if (dg->n_taps < 1)
    return osmos_fail(err, "a drafter with no taps");
  for (int i = 0; i < dg->n_taps; i++)
  {
    const bool last_final = final_tap && i + 1 == dg->n_taps;
    if (last_final ? dg->taps[i] != n_layers : (dg->taps[i] < 0 || dg->taps[i] >= n_layers))
      return osmos_fail(err, "a drafter's tap past the model's layers");
    if (tap_of && !last_final && dg->taps[i] < tap_of_cap)
      tap_of[dg->taps[i]] = i;
  }
  return true;
}

bool df_rings_alloc(GpuBufs *bufs, OsmosLedger *l, const Q4xDflashGeometry *dg, uint32_t ring_rows, float **dk,
                    float **dv)
{
  if (!dg)
    return true;
  const uint64_t elem = df_ring_f16(dg) ? 2u : F;
  const uint64_t bytes = (uint64_t)ring_rows * (uint64_t)dg->n_kv_heads * (uint64_t)dg->head_dim * elem;
  for (int i = 0; i < dg->n_layers; i++)
  {
    const bool ok = bufs ? gpu_bufs_one(bufs, l, &dk[i], bytes) && gpu_bufs_one(bufs, l, &dv[i], bytes)
                         : ledger_malloc(l, (void **)&dk[i], bytes) == hipSuccess &&
                               ledger_malloc(l, (void **)&dv[i], bytes) == hipSuccess;
    if (!ok)
      return false;
  }
  return true;
}

void df_rings_free(OsmosLedger *l, float **dk, float **dv)
{
  for (int i = 0; i < Q4X_DFLASH_MAX_LAYERS; i++)
  {
    if (dk[i])
      ledger_free(l, dk[i]), dk[i] = NULL;
    if (dv[i])
      ledger_free(l, dv[i]), dv[i] = NULL;
  }
}

bool df_seed_bounds_ok(uint64_t step_id, uint64_t f_steps, uint32_t step_n, int32_t step_pos0, int32_t pos,
                       int32_t from, int32_t to, char *err)
{
  if (step_n && step_id != f_steps)
    return osmos_fail(err, "the drafter's taps another step's: seed right after the sequence's step");
  if (from >= to || !step_n || from < step_pos0 || to > step_pos0 + (int32_t)step_n || to > pos)
    return osmos_fail(err, "positions not of the sequence's last step, or past its position");
  return true;
}
