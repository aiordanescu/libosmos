#ifndef OSMOS_GPU_HY4_OPS_H
#define OSMOS_GPU_HY4_OPS_H

/* Hy4-flash's small steps on the GPU (kernels/hy4.hip): its iHC and Engram's ends, each the reference's
   (modeling_hy_v4_flash.py) in F32. ops.h's conventions: queued on `stream`,
   not waited for; false - nothing queued - for arguments they cannot run; a token's rows contiguous; reductions in a
   fixed order, so a token's bits are the same whatever the others beside it */

#include <stdbool.h>
#include <stdint.h>

#define HY4_HC_MAX 4                    /* the streams (hy4/weights.h's HY4_MAX_HC) */
#define HY4_ENGRAM_EPS 1.1920929e-07f   /* Engram's RMSNorms' eps: the reference's eps unset, F32's machine epsilon */
#define HY4_MLA_MAX_KEYS 4096           /* the keys a query reads at most (a window's 512; the indexer's 2,048) */
#define HY4_MLA_MAX_LATENT 512          /* the latent's width at most (Hy4-flash's kv_lora) */
#define HY4_RUNS_MAX 16                 /* hy4_*_runs' most runs in one launch (chunked past it) */

typedef struct Hy4KvRun
{
  const float *kva;
  const int32_t *pos;
  void *cache;
  uint32_t n_tok;
  const int32_t *block_table; /* NULL: contiguous (or sliding ring when slots > 0) */
  uint32_t page_size;         /* power-of-2 tokens/page when block_table != NULL */
} Hy4KvRun;

typedef struct Hy4RowsAtRun
{
  float *dst;
  const float *src;
  const int32_t *pos;
  uint32_t n_tok;
} Hy4RowsAtRun;

typedef struct Hy4IxPoolRun
{
  const float *keys;
  const int32_t *pos;
  float *groups;
  uint32_t n_tok;
  const int32_t *block_table; /* NULL: contiguous groups */
  uint32_t page_size;         /* power-of-2 tokens/page (>= pool, pool power-of-2) when block_table != NULL */
} Hy4IxPoolRun;

typedef struct Hy4IxSelectRun
{
  const float *q, *w, *groups;
  const int32_t *pos;
  int32_t *sel, *n_sel;
  uint32_t n_tok;
  uint32_t max_groups;
  const int32_t *block_table; /* NULL: contiguous groups */
  uint32_t page_size;         /* power-of-2 tokens/page (>= pool, pool power-of-2) when block_table != NULL */
} Hy4IxSelectRun;

uint64_t hy4_hc_scratch(uint32_t n_tok); /* hy4_hc_pre's scratch: floats for n_tok tokens */
bool hy4_hc_pre(const float *h, const float *fn, const float *scale, const float *base, uint32_t rows, uint32_t hc,
                uint32_t dim, float eps, float hc_eps, float magnitude, const float *norm_w, uint32_t n_tok, float *x,
                float *post, float *scratch, void *stream);
bool hy4_hc_pre_x16(const float *h, const float *fn, const float *scale, const float *base, uint32_t rows, uint32_t hc,
                    uint32_t dim, float eps, float hc_eps, float magnitude, const float *norm_w, uint32_t n_tok,
                    float *x, float *post, float *scratch, void *x16, int32_t *overflow, void *stream);
bool hy4_hc_pre_from_dot(const float *h, const float *scale, const float *base, uint32_t rows, uint32_t hc,
                         uint32_t dim, float eps, float hc_eps, float magnitude, const float *norm_w, uint32_t n_tok,
                         float *x, float *post, const float *scratch, void *stream);
bool hy4_hc_pre_from_dot_x16(const float *h, const float *scale, const float *base, uint32_t rows, uint32_t hc,
                             uint32_t dim, float eps, float hc_eps, float magnitude, const float *norm_w,
                             uint32_t n_tok, float *x, float *post, const float *scratch, void *x16, int32_t *overflow,
                             void *stream);
bool hy4_hc_post(float *h, const float *y, const float *post, uint32_t hc, uint32_t dim, uint32_t n_tok,
                 void *stream);
bool hy4_rms_hc_post(float *h, const float *x, const float *add, const float *norm_w, float eps, const float *post,
                     uint32_t hc, uint32_t dim, uint32_t n_tok, void *stream);
bool hy4_rms_hc_post_dot(float *h, const float *x, const float *add, const float *norm_w, float eps, const float *post,
                         uint32_t hc, uint32_t dim, uint32_t n_tok, const float *next_fn, uint32_t next_rows,
                         float *next_scratch, void *stream);
bool hy4_rms_hc_post_dot_r(float *h, const float *x, const float *add, const float *norm_w, float eps,
                           const float *post, uint32_t hc, uint32_t dim, uint32_t n_tok, const float *next_fn,
                           uint32_t next_rows, float *next_scratch, float *rms_tmp, void *stream);
bool hy4_head_meta(int32_t *cnt, uint32_t *xo, uint32_t heads, int32_t n, uint32_t stride, void *stream);
bool hy4_scatter_f32(float *dst, const float *src, const int32_t *where, uint32_t n, void *stream);
typedef struct Hy4StageRuns
{
  uint32_t first[4];
  uint32_t count[4];
  uint32_t cap[4];
  uint32_t n_runs;
} Hy4StageRuns;

bool hy4_moe_stage_remap(const void *const *in0, const void *const *in1, const void *const *in2, const int32_t *in_cnt,
                         const uint32_t *in_xg, const uint32_t *in_yg, const uint32_t *in_xd, const uint32_t *in_yd,
                         const Hy4StageRuns *runs, uint64_t b_lo, uint64_t b_hi, void *dst_vram, bool include_vram,
                         uint64_t ram_lo, uint64_t ram_hi, const void **out0, const void **out1, const void **out2,
                         int32_t *out_cnt, uint32_t *out_xg, uint32_t *out_yg, uint32_t *out_xd, uint32_t *out_yd,
                         void *stream);
bool hy4_engram_rows(const float *rows, const float *norm_w, uint32_t cols, uint32_t row_dim, uint32_t n_tok,
                     float *emb, void *stream);
bool hy4_engram_rows_bf16(const void *rows_bf16, const float *norm_w, uint32_t cols, uint32_t row_dim, uint32_t n_tok,
                          float *emb, void *stream);
bool hy4_engram_update(float *h, const float *kv, const float *kv_b, const float *gate, const float *hc_scale,
                       const float *pre_gamma, uint32_t hc, uint32_t dim, uint32_t n_tok, void *stream);
uint64_t hy4_mla_row_bytes(uint32_t latent, uint32_t rope_dim, bool q8); /* a cache row's bytes */
bool hy4_mla_kv(const float *kva, const float *norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                const float *freqs, const int32_t *pos, uint32_t n_tok, void *cache, uint32_t slots, bool q8,
                void *stream);
bool hy4_mla_kv_paged(const float *kva, const float *norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                      const float *freqs, const int32_t *pos, uint32_t n_tok, void *cache, const int32_t *block_table,
                      uint32_t page_size, bool q8, void *stream);
bool hy4_mla_kv_runs(const Hy4KvRun *runs, uint32_t n_runs, const float *norm_w, uint32_t latent, uint32_t rope_dim,
                     float eps, const float *freqs, uint32_t slots, bool q8, void *stream);
bool hy4_mla_q(const float *q, const void *k_b, uint32_t heads, uint32_t nope, uint32_t latent, uint32_t rope_dim,
               const float *freqs, const int32_t *pos, uint32_t n_tok, float *qa, void *stream);
bool hy4_mla_qrope(const float *q, uint32_t heads, uint32_t qk, uint32_t row, uint32_t rope_dim, const float *freqs,
                   const int32_t *pos, uint32_t n_tok, float *qa, void *stream);
/* hy4_mla_qrope's values rounded to f16, into f16 rows (rope_dim / 2 at most 64, a multiple of 4) */
bool hy4_mla_qrope16(const float *q, uint32_t heads, uint32_t qk, uint32_t row, uint32_t rope_dim, const float *freqs,
                     const int32_t *pos, uint32_t n_tok, void *qa, void *stream);
bool hy4_gate_mul(float *out, const float *gate, uint64_t n, void *stream);
bool hy4_gate_mul_x16(const float *in, const float *gate, uint32_t cols, uint32_t n_tok, float *out, void *x16,
                      int32_t *overflow, void *stream);
bool hy4_mla_out(const float *o_lat, const void *v_b, const float *gate, uint32_t heads, uint32_t latent,
                 uint32_t v_dim, uint32_t n_tok, float *out, void *stream);
bool hy4_mla_out_x16(const float *o_lat, const void *v_b, const float *gate, uint32_t heads, uint32_t latent,
                     uint32_t v_dim, uint32_t n_tok, void *x16, int32_t *overflow, void *stream);
bool hy4_ix_pool(const float *keys, const void *w_value, const void *w_gate, const float *ape, const float *norm_w,
                 uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps, const float *freqs, uint32_t g0,
                 uint32_t n_groups, float *groups, void *stream);
bool hy4_ix_pool_at(const float *keys, uint32_t slots, const void *w_value, const void *w_gate, const float *ape,
                    const float *norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps, const float *freqs,
                    const int32_t *pos, uint32_t n_tok, float *groups, void *stream);
bool hy4_ix_pool_at_paged(const float *keys, uint32_t slots, const void *w_value, const void *w_gate, const float *ape,
                          const float *norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps,
                          const float *freqs, const int32_t *pos, uint32_t n_tok, float *groups,
                          const int32_t *block_table, uint32_t page_size, void *stream);
bool hy4_ix_pool_at_runs(const Hy4IxPoolRun *runs, uint32_t n_runs, uint32_t slots, const void *w_value,
                         const void *w_gate, const float *ape, const float *norm_w, uint32_t dim, uint32_t pool,
                         uint32_t rope_dim, float eps, const float *freqs, void *stream);
bool hy4_rows_at(float *dst, const float *src, const int32_t *pos, uint32_t n, uint32_t len, uint32_t slots,
                 void *stream);
bool hy4_rows_at_runs(const Hy4RowsAtRun *runs, uint32_t n_runs, uint32_t len, uint32_t slots, void *stream);
bool hy4_ix_k_norm_put_runs(const Hy4RowsAtRun *runs, uint32_t n_runs, const float *norm_w, uint32_t dim, float eps,
                            uint32_t slots, void *stream);
bool hy4_ix_query(float *q, float *w, uint32_t heads, uint32_t dim, uint32_t rope_dim, const float *freqs,
                  const int32_t *pos, uint32_t n_tok, void *stream);
bool hy4_ix_select(const float *q, const float *w, const float *groups, uint32_t heads, uint32_t dim, uint32_t pool,
                   uint32_t top, const int32_t *pos, uint32_t n_tok, uint32_t max_groups, float *scores, int32_t *sel,
                   int32_t *n_sel, bool read, void *spread_scratch, void *stream);
bool hy4_ix_select_paged(const float *q, const float *w, const float *groups, uint32_t heads, uint32_t dim,
                         uint32_t pool, uint32_t top, const int32_t *pos, uint32_t n_tok, uint32_t max_groups,
                         float *scores, int32_t *sel, int32_t *n_sel, bool read, void *spread_scratch,
                         const int32_t *block_table, uint32_t page_size, void *stream);
bool hy4_ix_select_runs(const Hy4IxSelectRun *runs, uint32_t n_runs, uint32_t heads, uint32_t dim, uint32_t pool,
                        uint32_t top, float *scores, uint64_t score_floats, bool read, void *spread_scratch,
                        void *stream);
size_t hy4_ix_spread_bytes(void);

/* DFly2's draft block */
#define HY4_DFLY_MAX_ROWS 8   /* a draft block's rows at most (the anchor and its masks) */
#define HY4_DFLY_SNAP_MAX 32  /* snapshot rows kept per sequence at most (HY4_DFLY_KEEP <= 32) */
typedef struct Hy4DflySelRun
{
  const int32_t *snap, *snap_n;
  int32_t anchor;
  int32_t *sel, *n_sel;
} Hy4DflySelRun;
typedef struct Hy4DflySnapSelRun
{
  int32_t *dst_sel, *dst_n;
  const int32_t *src_sel, *src_n;
  uint32_t keep;
} Hy4DflySnapSelRun;
typedef struct Hy4DflySnapHidRun
{
  float *dst;
  const float *src;
  uint32_t keep;
  int32_t slots[HY4_DFLY_SNAP_MAX];
} Hy4DflySnapHidRun;
bool hy4_dfly_snap_sel_runs(const Hy4DflySnapSelRun *runs, uint32_t n_runs, uint32_t top, void *stream);
bool hy4_dfly_snap_hid_runs(const Hy4DflySnapHidRun *runs, uint32_t n_runs, uint32_t dim, void *stream);
bool hy4_dfly_sel(const int32_t *snap, const int32_t *snap_n, int32_t anchor, uint32_t pool, uint32_t top,
                  uint32_t rows, uint32_t cap, int32_t *sel, int32_t *n_sel, void *stream);
bool hy4_dfly_sel_runs(const Hy4DflySelRun *runs, uint32_t n_runs, uint32_t pool, uint32_t top, uint32_t rows,
                       uint32_t cap, void *stream);
bool hy4_dfly_pick(const float *logits, uint32_t n, int32_t *id, float *p, void *stream);
bool hy4_dfly_pick_many(const float *logits, uint32_t n, uint32_t rows, int32_t *id, float *p, void *stream);
uint64_t hy4_dfly_pick_scratch(uint32_t rows);
bool hy4_dfly_pick_fast(const float *logits, uint32_t n, uint32_t rows, int32_t *id, float *p, void *scratch,
                        void *stream);
bool hy4_dfly_add_pick_fast(const float *base, uint32_t base_stride, const float *delta, uint32_t n, uint32_t rows,
                            int32_t *id, float *p, void *scratch, void *stream);
bool hy4_dfly_add_argmax_fast(const float *base, uint32_t base_stride, const float *delta, uint32_t n, uint32_t rows,
                              int32_t *id, void *scratch, void *stream);
bool hy4_dfly_cat_rms(const float *a, uint32_t a_stride, const float *const *a_ptrs, const float *b, uint32_t b_stride,
                      const float *const *b_ptrs, const float *wa, const float *wb, float eps, uint32_t dim,
                      uint32_t lanes, float *cat, void *stream);
bool hy4_dfly_fuse012_add(float *h, uint32_t rows, const float *fused, const float *g0, const float *g1, const float *g2,
                          uint32_t dim, uint32_t lanes, void *stream);
bool hy4_dfly_lc_scale_conf(float *lc_low, uint32_t rank, const float *slot_scale, const float *z, uint32_t z_stride,
                            uint32_t dim, const float *conf_w, float conf_b, bool conf_with_lc, uint32_t lanes,
                            float *out_conf, void *stream);

#endif

/*
hy4_hc_pre
  iHC before a sublayer (HYV4FlashHyperConnection), or the head's collapse (HYV4FlashHyperHead): token t's hc streams
  h[t] ([hc][dim], flat hc * dim) mixed by fn's `rows` rows (F32, [rows][hc * dim]): mix_r = (fn_r . flat) *
  rsqrt(mean(flat^2) + eps); pre_k = sigmoid(mix_k * scale[0] + base[k]) + hc_eps; then x = rms(sum over k of pre_k
  h_k, norm_w) (eps again: the sublayer's norm, HYV4FlashRMSNorm). rows 2 hc: post_k = magnitude sigmoid(mix_{hc+k} *
  scale[1] + base[hc + k]) + hc_eps into post ([n_tok][hc]); rows hc (the head): no post (NULL). hc HY4_HC_MAX,
  hc * dim a multiple of 32. the dots in 32 fixed slices of the flat streams (a block each), summed in order: a
  token's bits whatever the step. scratch: hy4_hc_scratch(n_tok) floats.

hy4_hc_post
  the sublayer's output y ([n_tok][dim]) back into the streams: h_k = post_k y + h_k (the reference's order, F32).

hy4_engram_rows
  Engram's lookups to the projection's input: each of a token's `cols` rows (rows [n_tok][cols][row_dim], the table's,
  dequantised) through the fp8 round trip the reference trains with (_fp8_round_trip: scale = max(amax, 1e-12) / 448,
  E4M3 nearest-even of x / scale clamped to +-448, times the scale; x + (that - x), as it adds it), then its head's
  RMSNorm (HY4_ENGRAM_EPS) times norm_w's row ([cols][row_dim]) - emb [n_tok][cols * row_dim].

hy4_engram_update
  Engram's residual into the streams (HYV4FlashEngramLayer.forward from its projection on): kv the fused projection's
  output ([n_tok][hc + 1][dim]: a key a stream, then the value) plus kv_b ([hc + 1][dim]); gate_k = sigmoid(signed
  sqrt(max(|g|, 1e-6))), g = sum(rms(key_k) rms(h_k) gate_k) / sqrt(dim) (gate [hc][dim]: the file's key and query
  norms' weights multiplied); v = pre_gamma * rms(value) (no weight); h_k = h_k + (gate_k v + hc_scale_k * v)
  (hc_scale [hc][dim]). every norm HY4_ENGRAM_EPS. h in place.

gated MLA, absorbed (HYV4FlashAttention, its kv_b_proj split as the file keeps it: k_b [heads][latent][nope] and v_b
[heads][v_dim][latent], Q8_0 - read as stored). a cache row a position, hy4_mla_kv's; rope the reference's: rope_dim / 2
adjacent pairs, pair i by pos * freqs[i] (freqs: the layer kind's base^(-2i / rope_dim)), on the rope part's values in
place.

hy4_mla_kv
  the latent and its key from kv_a's output (kva [n_tok][latent + rope_dim]): the latent RMSNorm'd (norm_w, eps), the
  key's rope part roped at pos[t]; the row into cache row pos[t] - or, slots given (a sliding layer's ring), row
  pos[t] % slots. a row hy4_mla_row_bytes: F32 [latent | rope], or q8 the latent Q8_0 (ggml's: an f16 d = amax / 127
  a 32 values, codes round(x / d); latent a multiple of 32) then the rope part F32.

hy4_mla_q
  q_b's output (q [n_tok][heads][nope + rope_dim]) to the queries the cache is read with: each head's nope part
  through its k_b (qa_h[j] = sum_i k_b[h][j][i] q_h[i], j < latent) and its rope part roped at pos[t] - qa
  [n_tok][heads][latent + rope_dim]. the absorption a matvec a (token, head): mv_group_tok's (its Q8_0 sums, a
  token's own), its table in `table` (hy4_mla_table_bytes, the device's).

hy4_mla_attn
  moved into the attention core (osmos/gpu/attn_core.h's MLA rows: kernels/attn_core_mla.h, its bits) - a desc of
  kv_heads 1, dk the latent and the rope part, dv the latent, ATTN_SINK_HEAD, unit 32, apart; groups its ratio (pool)

hy4_mla_qrope / hy4_gate_mul
  hy4_mla_q's and hy4_mla_out's ends alone (a read's absorptions on the matrix cores: mm_group a head): each head's
  rope part of q (its last rope_dim of qk) roped at pos[t] into qa's (its last rope_dim of row); out *= sigmoid(gate).

hy4_mla_out
  each head's latent through its v_b (v_dim values), times sigmoid of the gate's (gate_proj's output, [n_tok][heads *
  v_dim]) - out [n_tok][heads * v_dim], o_proj's input. the matvecs mv_group_tok's, as hy4_mla_q's (its table).

the sparse layers' compressed indexer (HYV4FlashCompressedIndexer): a token key a position (rms(ix_k x): ops_rms),
groups of `pool` of them pooled into a key each, a query's heads scoring the complete groups before its own.

hy4_ix_pool_at / hy4_rows_at (slots: the keys a ring - a position's row its place mod slots, slots a multiple of
  pool: a group's keys read from it while the ring holds them; 0 a row a position)
  a step's own, its positions on the GPU (pos[t], t < n_tok: a decode replayed without the host): hy4_ix_pool of the
  group each token completes (pos[t] + 1 a multiple of pool: group pos[t] / pool; the rest nothing) - hy4_ix_pool's
  bits; dst's row pos[t] = src's row t (len floats a row).

hy4_ix_pool
  groups g0 .. g0 + n_groups - 1 of the token keys (keys [position][dim]; group g positions g pool .. g pool + pool -
  1, every one present): each key's value W_v k and gate W_g k + ape[slot] (w_value, w_gate Q8_0 [dim][dim]; ape
  [pool][dim]), a softmax over the group's slots each dimension, the values summed by it, then RMSNorm (norm_w, eps)
  - pool_groups' - and roped on its last rope_dim at the group's first position (freqs NULL: not roped) - groups
  [g][dim] (g from 0: row g0 the first written).

hy4_ix_query
  the indexer's query and its heads' weights in place: q [n_tok][heads][dim] roped on each head's last rope_dim at
  pos[t]; w [n_tok][heads] times heads^-1/2 dim^-1/2.

hy4_ix_select
  each token's groups: C = pos[t] / pool complete groups before its own (group C). C < top: all of them and its own
  (the reference's top-k picks masked groups then, the causal mask dropping them: the same keys). else the top - 1
  with the greatest score_g = sum over the heads of w_h relu(q_h . groups[g]) (each a fixed order), ties to the
  lower group - an exact selection (the score's k-th greatest by its bits), any C - then its own: sel[t * top ..]
  ascending, n_sel[t] how many. scores: scratch for n_tok x max_groups (C at most max_groups). spread_scratch: the
  caller's, hy4_ix_spread_bytes() of it (the selection spread over a token's groups: its state and blocks' counts) -
  the forward's own, made when it is built.
  read (a prompt's step) past 16 tokens: the scores on the matrix cores (f16 inputs, F32 sums: a near-tie at the
  511th group may swap; env HY4_IX_F32 set: the F32 loop's)

hy4_dfly_sel
  a DFly2 draft block's rows' groups (the MLA core's sel / npick, stride cap apart): row j (position anchor + j, j < rows)
  the snapshot's snap_n groups (a target layer's picks for position anchor - 1, ascending, the last its own group),
  then every group after that one through (anchor + j) / pool - the target's keys for the last accepted token and the
  block's own rows up to the row's. false, nothing queued, for anchor < 1, rows 0 or past HY4_DFLY_MAX_ROWS, or a cap
  under top plus the block's groups.

hy4_dfly_pick
  a logits row's greatest (the lowest index among equal values) into *id and its softmax probability into *p (the
  sum of exp(x - max) by a fixed tree) - a draft token and its confidence, one launch.
*/
