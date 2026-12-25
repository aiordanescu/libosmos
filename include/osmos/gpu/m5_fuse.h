#ifndef M5_FUSE_H
#define M5_FUSE_H

#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"

/* Mistral 5: a decode's merged launches (DESIGN.md, "the decode step's launches"). each is the separate launches it names
   in one grid: the same bits in every buffer they write. what one side writes the other must not read. *_ok: whether
   this build has the kernel for these types, shapes and tokens; false on CUDA. false, nothing queued, where *_ok is, or
   an argument is refused */

#define M5_SCAN_MAX_TOKENS 64u /* fused GDP scan supports all decode/verify batches; router stays <= 8 */

/* a decode's route_tok_scored_q8 (osmos/gpu/route.h: the same tables, the same bits; chunk = n_tok) as blocks of another
   launch's grid. m5_route_few_ok: whether it fits - n_tok <= 8, 512 experts; false on CUDA */
typedef struct M5RouteFew
{
  const float *logits, *bias;
  uint32_t n_tok, k, n_exp;
  float scale;
  OpsScore score;
  const void *const *tab;
  int32_t *gidx, *sidx;
  float *wsel;
  int32_t *cnt, *xrow;
  const void **wptr;
  int32_t *fault;
  uint32_t *picks; /* NULL: not counted */
  const float *x;  /* [n_tok][x_cols], rounded to xq, xqd */
  uint32_t x_cols;
  int8_t *xq;
  float *xqd;
} M5RouteFew;
bool m5_route_few_ok(const M5RouteFew *r);

/* conv_norm_gates (in place) + recur (prenorm) + o_gate_norm of a decode's n_tok rows in one launch, and a router's
   blocks beside them if r: the bits of the separate ones, every buffer they write included. r must read and write
   nothing of g's. false on CUDA */
typedef struct M5GdpScan
{
  const float *qkv_in, *conv_w, *a_log, *dt_bias, *z, *norm_w;
  float *qkv, *decay, *beta, *o, *og;
  uint32_t d_conv, n_heads;
  float decay_min, eps;
} M5GdpScan;
bool m5_gdp_scan_ok(uint32_t n_tok, uint32_t d_conv, uint32_t k_conv, uint32_t n_heads, uint32_t k_dim, uint32_t v_dim,
                    uint32_t n_hh);
bool m5_gdp_scan(const M5GdpBatch *b, const M5GdpScan *g, uint32_t n_tok, const M5RouteFew *r, void *stream);

/* a decode's routed experts of one weight, as q8_group_by_count takes them (tables by count, the most first): MXFP4, IQ1_M, IQ2_XS */
typedef struct M5Experts
{
  uint32_t type;
  const void *const *w;
  const int32_t *cnt, *xrow, *xin;
  uint32_t n, max_cnt, max_entries;
  uint32_t rows, cols;
  const int8_t *q;
  const float *d;
} M5Experts;

/* q8_group_crelu2_q8 (up, the activation, its rounding) beside mv_joint of s: BF16 of 1 .. 6 tokens, MXFP8 of 2 .. 4 */
bool m5_experts_up_slab_ok(const M5Experts *e, const MvSlab *s, uint32_t n_tok);
bool m5_experts_up_slab(const M5Experts *e, float clamp_scale, const float *scale, int8_t *hq, float *hqd,
                        const MvSlab *s, uint32_t n_tok, void *stream);

/* q8_group_by_count (down) beside m5_wide_write_read_norm of one read, 3 streams of at most 3,072 */
typedef struct M5Wide
{
  float *R;
  const float *u, *extra_u, *write, *ret;
  float max_forget;
  const float *read, *gamma;
  float eps;
  uint32_t streams, dim;
  float *out;
} M5Wide;
bool m5_experts_down_wide_ok(const M5Experts *e, const M5Wide *a, uint32_t n_tok);
bool m5_experts_down_wide(const M5Experts *e, float *y, uint32_t ys, const M5Wide *a, uint32_t n_tok, void *stream);

/* mv_strided_crelu2, MXFP8, beside m5_gather_sum_rms of at most 1,024 columns */
typedef struct M5Gather
{
  const float *src;
  const int32_t *sidx;
  uint32_t K, dim;
  const float *gamma;
  float eps;
  float *out;
} M5Gather;
bool m5_crelu2_gather_ok(uint32_t type, uint32_t cols, const M5Gather *g, uint32_t n_tok);
bool m5_crelu2_gather(uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t xs,
                      uint32_t n_tok, float clamp_scale, float *y, uint32_t ys, const M5Gather *g, void *stream);

#endif
