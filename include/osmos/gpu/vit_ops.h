#ifndef OSMOS_GPU_VIT_OPS_H
#define OSMOS_GPU_VIT_OPS_H

/* a vision transformer's own steps (src/vision), queued on `stream`: the patch embedding, LayerNorm, the MLP's bias
   and GELU, the residual, the 2-D rotary and the bidirectional attention. each value's sums in one fixed order, so
   an image's bits are the same every run; the matrices are mm's (osmos/gpu/mm.h), fed the tiled f16 these write */

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VIT_TILE 16       /* a WMMA tile's side: a head's dims and the rows padded to it */
#define VIT_QUERIES 64    /* the attention's queries a block (its keys a chunk the same): the rows padded to it */
#define VIT_HEAD_MAX 128  /* a head's dims at most */

typedef enum VitAct
{
  VIT_GELU_TANH, /* transformers' gelu_pytorch_tanh */
  VIT_GELU_ERF,  /* nn.GELU() */
} VitAct;

/* h[t][o] = (sum over k of w[o][k] px[t][k]) + b[o] + ((pos[i0][o] w0 + pos[i1][o] w1) + pos[i2][o] w2) + pos[i3][o]
   w3 (taps[4 t ..] and wts[4 t ..]: the learned positions' bilinear taps), for t < n, o < dim */
bool vit_patch_embed(const float *px, uint32_t n, uint32_t k, const float *w, const float *b, uint32_t dim,
                     const int32_t *taps, const float *wts, const float *pos, float *h, void *stream);
/* LayerNorm of x's rows (n of dim): (x - mean) / sqrt(var + eps) w + b, into y (NULL: not) and as mm's tiled f16
   into x16 (NULL: not) - row t's at x16 row t / group, columns (t % group) dim .. (a merger's group rows one wide
   row), x16's rows to a whole VIT_TILE past n / group zero; *overflow set past f16 */
bool vit_layernorm(const float *x, uint32_t n, uint32_t dim, const float *w, const float *b, float eps, float *y,
                   void *x16, uint32_t group, int32_t *overflow, void *stream);
/* y's rows (n of cols, ys apart) plus b, through act, as tiled f16 into x16 (xts columns, xts >= cols: the columns
   past cols zero, the rows to a whole VIT_TILE past n zero); x16_lo (NULL: not) each value's remainder past its f16,
   the same layout - a matmul run on both and summed takes the F32 value to ~2^-22, not f16's 2^-11 */
bool vit_bias_act(const float *y, uint32_t n, uint32_t cols, uint32_t ys, const float *b, VitAct act, void *x16,
                  void *x16_lo, uint32_t xts, int32_t *overflow, void *stream);
/* h[t][c] = h[t][c] + (((y[t][c] + y2[t][c]) * s) + b[c]) - a block's residual; y2 NULL: y alone, b NULL: no bias,
   row_scale NULL: s = 1.0f (else s = row_scale[t]) */
bool vit_residual(float *h, const float *y, const float *y2, const float *b, const float *row_scale, uint32_t n,
                  uint32_t dim, void *stream);
/* the attention's operands from qkv (n rows of 3 heads head_dim: q, k, v) plus b: q and k turned by the 2-D rotary
   (the first quarter of a head's dims by its row's angles, the second by its column's, each pair (i, i + head_dim /
   2)), all three as f16 in the attention's tiles - n_pad rows (a multiple of VIT_QUERIES), head_dim padded to
   VIT_TILE, the padding zero; q16 and k16 two parts each, vit_head_bytes apart: the f16, then the remainder's f16
   (the scores' q k exact to ~2^-22: the encoder's few attention-sink-driven tokens move with f16's 2^-11); a value
   past f16's range sets *overflow. row and column of patch t: qwen3vl_patch_at's (gw patches wide, merge); cos_t /
   sin_t [position][head_dim / 4] */
bool vit_qkv_rope(const float *qkv, const float *b, uint32_t n, uint32_t n_pad, uint32_t heads, uint32_t head_dim,
                  uint32_t gw, uint32_t merge, const float *cos_t, const float *sin_t, void *q16, void *k16,
                  void *vt16, int32_t *overflow, void *stream);
/* softmax(q k^T scale) v over all n keys for each of n queries, every head - in key order, a chunk of VIT_QUERIES
   keys at a time (an online softmax, F32), q k from both parts (three WMMAs: the remainders' then the f16s'), p and
   v f16 on the matrix cores - into x16 (row t, columns h head_dim ..: the projection's tiled input, xts = heads
   head_dim; rows to a whole VIT_TILE past n zero) */
bool vit_attn(const void *q16, const void *k16, const void *vt16, uint32_t n, uint32_t n_pad, uint32_t heads,
              uint32_t head_dim, float scale, void *x16, int32_t *overflow, void *stream);
/* fused BF16 attn_out matmul + bias + residual (cols < 2048, cols % 64 == 0, mm's Short<kBF16> order):
   h[t][r] += (w * x16)[t][r] + b[r] (bit-exact with mm_tokens_x16 + vit_residual) */
bool vit_out_residual(const void *w, uint32_t rows, uint32_t cols, const void *x16, uint32_t n, const float *b,
                      float *h, void *stream);
/* fused BF16 ffn_up matmul + bias + GELU + dual-part tiled f16 output (cols < 2048, cols % 64 == 0, Short<kBF16>):
   (x16, x16_lo) = act((w * x16_in) + b) (bit-exact with mm_tokens_x16 + vit_bias_act, zero F32 intermediate write) */
bool vit_up_bias_act(const void *w, uint32_t rows, uint32_t cols, const void *x16_in, uint32_t n, const float *b,
                     VitAct act, void *x16_out, void *x16_lo, uint32_t xts, int32_t *overflow, void *stream);
/* fused BF16 ffn_down dual-input matmul + optional per-token scale + bias + residual:
   h[t][r] += (((w * x16)[t][r] + (w * x16_lo)[t][r]) * s) + b[r], reading w (rows x cols BF16, rows % 16 == 0,
   cols % 128 == 0) once and summing in mm's Shape<128, 8, 8> partition order (bit-exact with two mm_tokens_x16
   calls + vit_residual); row_scale NULL: s = 1.0f (else s = row_scale[t]) */
bool vit_down_residual(const void *w, uint32_t rows, uint32_t cols, const void *x16, const void *x16_lo, uint32_t n,
                       const float *b, const float *row_scale, float *h, void *stream);
/* RMSNorm of x's rows (n of dim): x * rsqrt(mean(x^2) + eps) * w, into y (NULL: not) and tiled f16 x16 (NULL: not);
   group merges group consecutive rows into one wide x16 row (Pixtral pre_ln, ln1, ln2, post_ln) */
bool vit_rmsnorm(const float *x, uint32_t n, uint32_t dim, const float *w, float eps, float *y, void *x16,
                 uint32_t group, int32_t *overflow, void *stream);
/* silu(g) * u -> dual-part tiled f16 (x16, x16_lo) of width xts (Pixtral SwiGLU FFN); row_scale (NULL: unscaled,
   values past f16 set *overflow): per-token exact power-of-two scale (1.0f when row max <= f16 max, else 2^k mapping
   row max into [16384, 32768)); non-finite values always set *overflow */
bool vit_swiglu(const float *g, const float *u, uint32_t n, uint32_t cols, void *x16, void *x16_lo, uint32_t xts,
                float *row_scale, int32_t *overflow, void *stream);
/* vit_qkv_rope with optional bias (b may be NULL) and separate height/width rotary tables (Pixtral 2-D RoPE) */
bool vit_qkv_rope_2d(const float *qkv, const float *b, uint32_t n, uint32_t n_pad, uint32_t heads, uint32_t head_dim,
                     uint32_t gw, uint32_t merge, const float *cos_h, const float *sin_h, const float *cos_w,
                     const float *sin_w, void *q16, void *k16, void *vt16, int32_t *overflow, void *stream);
/* y[t][c] += b[c] */
bool vit_bias(float *y, const float *b, uint32_t n, uint32_t dim, void *stream);
/* Muse-Glimmer-1.5 separate Q/K/V + biases + adjacent-pair 2-D RoPE (first half W from rpos_w, second half H from
   rpos_h, 1-indexed into cos_t/sin_t [pos][head_dim / 4]) -> dual-part tiled q16/k16 and transposed vt16 */
bool vit_qkv_rope_muse(const float *q, const float *k, const float *v, const float *qb, const float *kb,
                       const float *vb, uint32_t n, uint32_t n_pad, uint32_t heads, uint32_t head_dim,
                       const int32_t *rpos_w, const int32_t *rpos_h, const float *cos_t, const float *sin_t, void *q16,
                       void *k16, void *vt16, int32_t *overflow, void *stream);
/* vit_attn restricted to contiguous monotonic key windows [win_lo[t], win_hi[t]) per query token t */
bool vit_attn_windows(const void *q16, const void *k16, const void *vt16, uint32_t n, uint32_t n_pad, uint32_t heads,
                      uint32_t head_dim, float scale, const int32_t *win_lo, const int32_t *win_hi, void *x16,
                      int32_t *overflow, void *stream);
/* Muse-Glimmer-1.5 un-permute (inv_perm) + merge x merge channel-outer pixel shuffle [n, dim] -> tiled f16
   x16 [(gh/merge)*(gw/merge), dim * merge * merge], rows padded to VIT_TILE with zeros */
bool vit_muse_shuffle(const float *x, const int32_t *inv_perm, uint32_t gh, uint32_t gw, uint32_t merge, uint32_t dim,
                      void *x16, int32_t *overflow, void *stream);

/* the bytes a part of vit_qkv_rope's q16 takes for n_pad rows (q16 and k16 two parts, vt16 one) */
static inline uint64_t vit_head_bytes(uint32_t n_pad, uint32_t heads, uint32_t head_dim)
{
  return (uint64_t)n_pad * heads * ((head_dim + VIT_TILE - 1) / VIT_TILE * VIT_TILE) * 2;
}

#ifdef __cplusplus
}
#endif

#endif
