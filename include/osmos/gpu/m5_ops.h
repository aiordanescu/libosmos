#ifndef OSMOS_GPU_M5_OPS_H
#define OSMOS_GPU_M5_OPS_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/q4x_ops.h" /* Q4xX16 optional tiled f16 side output */

/* ---- Wide Residual (S streams, max_forget f_max) ---- */

/* R[t, s, d] = x[t, d] for t < n, s < streams, d < dim */
bool m5_wide_init(const float *x, float *R, uint32_t n, uint32_t streams, uint32_t dim, void *stream);

/* mix = sum_s sigmoid(read_logit[s]) * R[t, s, d]; out = RMSNorm(mix, gamma, eps); optional tiled f16 side output */
bool m5_wide_read_norm(const float *R, const float *read_logit, const float *gamma, float eps, uint32_t n,
                       uint32_t streams, uint32_t dim, float *out, const Q4xX16 *side, void *stream);

/* fused double read from the same R (e.g. attention input + pre-mixer shortcut MoE input) in one pass over R */
bool m5_wide_read_norm2(const float *R, const float *r1, const float *g1, const float *r2, const float *g2, float eps,
                        uint32_t n, uint32_t streams, uint32_t dim, float *out1, const Q4xX16 *side1, float *out2,
                        const Q4xX16 *side2, void *stream);

/* w_s = 2*sigmoid(write_logit[s]); rho_s = 1 - max_forget*sigmoid(-ret_logit[s]);
   R[t,s,d] = fmaf(u[t,d] (+ extra_u[t,d]), w_s, R[t,s,d] * rho_s); extra_u may be NULL */
bool m5_wide_write(float *R, const float *u, const float *extra_u, const float *write_logit, const float *ret_logit,
                   float max_forget, uint32_t n, uint32_t streams, uint32_t dim, void *stream);

/* fused wide_write(R, u, extra_u) + next sublayer's wide_read_norm[2](R_new) in a single pass over R (0-ULP exact) */
bool m5_wide_write_read_norm(float *R, const float *u, const float *extra_u, const float *write_logit,
                             const float *ret_logit, float max_forget, const float *r1, const float *g1,
                             const float *r2, const float *g2, float eps, uint32_t n, uint32_t streams, uint32_t dim,
                             float *out1, const Q4xX16 *side1, float *out2, const Q4xX16 *side2, void *stream);

/* ---- Activations, LayerNorm & Normalized-Sigmoid Router ---- */

/* y = (max(0, clamp * tanh(x / clamp)))^2 * (scale ? scale[r] : 1); optional tiled f16 side output */
bool m5_clamped_relu2(const float *x, uint32_t n, uint32_t cols, float clamp_scale, const float *scale, float *y,
                      const Q4xX16 *side, void *stream);

/* fused clamped_relu2(x) * scale -> Q8_0 (int8 q + F32 block scales d per 32 vals) for MXFP4 MoE decode */
bool m5_clamped_relu2_q8(const float *x, uint32_t rows, uint32_t cols, uint32_t xs, float clamp_scale,
                         const float *scale, int8_t *q, float *d, void *stream);

/* fused clamped_relu2(u) * scale gathered by idx[0..slots) directly into tiled f16 x16 for MXFP4 MoE prefill */
bool m5_clamped_relu2_x16_rows(const float *u, uint32_t cols, float clamp_scale, const float *scale,
                               const int32_t *idx, uint32_t slots, void *x16, int32_t *overflow, void *stream);

/* LayerNorm(x, w, b, eps); if bf16_round is true, rounds output to BF16 grid; optional x16 side output */
bool m5_layernorm(const float *x, const float *w, const float *b, float eps, uint32_t n, uint32_t dim, bool bf16_round,
                  float *y, const Q4xX16 *side, void *stream);

/* Normalized-sigmoid top-K router with score-space bias (matches moe.py:sigmoid_bias_routing):
   scores = sigmoid(logits), keys = scores + bias, top-K (tie-break lowest id), w = (scores[top] / sum) * scale */
bool m5_route_sigmoid(const float *logits, const float *bias, uint32_t n, uint32_t n_experts, uint32_t topk,
                      float routed_scale, int32_t *out_ids, float *out_w, void *stream);

/* fused gather-sum over K expert rows + RMSNorm (+ optional tiled f16 side output) for M5 Latent MoE */
bool m5_gather_sum_rms(const float *src, const int32_t *sidx, uint32_t K, uint32_t n, uint32_t dim, const float *gamma,
                       float eps, float *out, const Q4xX16 *side, void *stream);

/* copy vision span rows [n_rows][dim] into embedding buffer x starting at row t0 */
bool m5_embed_overwrite(float *x, uint32_t t0, const float *rows, uint32_t n_rows, uint32_t dim, void *stream);

/* batch copy up to M5_TAIL_BATCH_MAX single rows of `dim` floats in one GPU launch (MTP pend_h ring saves) */
#define M5_TAIL_BATCH_MAX 64u
typedef struct M5TailCopy
{
  float *dst;
  const float *src;
} M5TailCopy;
bool m5_copy_rows(const M5TailCopy *copies, uint32_t count, uint32_t dim, void *stream);

/* concat [e, h] -> cat [n, 2*dim] for MTP input projection */
bool m5_concat2(const float *a, const float *b, uint32_t n, uint32_t dim, float *out, const Q4xX16 *side, void *stream);

/* ---- GDP (Gated DeltaProduct) Householder-3 Linear Attention ---- */

/* batched sequence descriptor for GDP conv & recurrence (device-accessible arrays of length n_seqs) */
typedef struct M5GdpBatch
{
  uint32_t n_seqs;
  const uint32_t *tok_off;   /* starting token index in batch for sequence s */
  const uint32_t *tok_len;   /* number of tokens in sequence s */
  const int32_t *pos0;       /* committed position before this step (-1 for fresh seq; first token at pos0+1) */
  uint32_t n_slots;          /* ring buffer slots per sequence (M5_MAX_BACK + 1 = 9) */
  float *const *conv_states; /* per-seq device ptr: [n_slots][d_conv][k_conv - 1] F32 */
  float *const *ssm_states;  /* per-seq device ptr: [n_slots][H][V][K] F32 */
  uint32_t max_len;          /* optional upper bound on max_s tok_len[s] (0: single-chunk serial conv) */
} M5GdpBatch;

/* causal depthwise conv1d (k=4, tap 0 oldest .. tap 3 newest, raw pre-conv F32 state) + SiLU */
bool m5_gdp_conv_silu(const M5GdpBatch *b, const float *qkv_in, const float *conv_w, uint32_t d_conv, uint32_t k_conv,
                      float *qkv_out, void *stream);

/* causal depthwise conv1d (k=4) + SiLU + fused Q/K L2-norm + decay/beta gate prep (0-ULP with split path).
   If db_packed != NULL, reads packed [total_tokens][H + H*P] raw decay+beta and writes decay_out / beta_out;
   otherwise transforms decay_out and beta_out in-place. */
bool m5_gdp_conv_norm_gates(const M5GdpBatch *b, const float *qkv_in, const float *conv_w, uint32_t d_conv,
                            uint32_t k_conv, float *qkv_out, const float *db_packed, float *decay_out, float *beta_out,
                            const float *a_log, const float *dt_bias, float decay_min, uint32_t n_heads, uint32_t k_dim,
                            uint32_t v_dim, uint32_t n_hh, uint32_t total_tokens, void *stream);

/* Householder-P recurrence: FP32 L2-norm(q, k, 1e-6), q *= 1/sqrt(K),
   g = max(-exp(A_log)*softplus(decay + dt_bias), decay_min), beta = sigmoid(b_raw),
   decay ONCE before p=0, P sequential Householder updates, readout ONCE after p=P-1.
   If prenorm=true, qkv already holds L2-normed q/k and decay_raw/beta_raw hold final decay/beta. */
bool m5_gdp_recur(const M5GdpBatch *b, const float *qkv, const float *decay_raw, const float *beta_raw,
                  const float *a_log, const float *dt_bias, float decay_min, uint32_t n_heads, uint32_t k_dim,
                  uint32_t v_dim, uint32_t n_hh, bool prenorm, float *out, void *stream);

/* Mamba2 gated per-head RMSNorm: RMSNorm_{v_dim}(o * silu(z), eps) * o_norm_w; optional x16 side output */
bool m5_gdp_o_gate_norm(const float *o, const float *z, const float *w, float eps, uint32_t n, uint32_t n_heads,
                        uint32_t v_dim, float *out, const Q4xX16 *side, void *stream);

/* Chunked single-sequence prefill GDP: on HIP runs conv_norm_gates + recur + o_gate_norm in MALL-resident 256-token
   slices (reusing qkv_out[0..255] and o_scr[0..255] with 1-slot SSM ring handoff between non-final slices); on CUDA
   runs unchunked across all total_tokens rows (callers must supply full total_tokens-row qkv_out and o_scr). 0-ULP. */
bool m5_gdp_prefill_chunked(const M5GdpBatch *b, const float *qkv_in, const float *conv_w, uint32_t d_conv,
                            uint32_t k_conv, float *qkv_out, const float *db_packed, float *decay_out, float *beta_out,
                            const float *a_log, const float *dt_bias, float decay_min, uint32_t n_heads, uint32_t k_dim,
                            uint32_t v_dim, uint32_t n_hh, const float *z, const float *o_norm_w, float rms_eps,
                            uint32_t total_tokens, float *o_scr, float *og_out, const Q4xX16 *og_side, void *stream);

/* ---- DSA (Sparse MQA Attention + 4-Head FP8 Lightning Indexer) ---- */

typedef enum M5KvFmt
{
  M5_KV_FP8 = 0,  /* 528 B/tok: 256 B K_e4m3 + 256 B V_e4m3 + 16 B (4 x F32 UE8M0 scales) */
  M5_KV_BF16 = 1, /* 1024 B/tok: 256 x BF16 K + 256 x BF16 V */
  M5_KV_Q4_0 = 2, /* 288 B/tok: planar 8 x 32-val ggml Q4_0 K + V (128 B K_nib + 128 B V_nib + 16 B K_d + 16 B V_d) */
} M5KvFmt;

static inline uint32_t m5_kv_row_bytes(M5KvFmt fmt, uint32_t head_dim)
{
  return fmt == M5_KV_Q4_0 ? 288u : fmt == M5_KV_FP8 ? 528u : head_dim * 4u;
}

/* per-sequence paged cache descriptor (device arrays of length n_seqs) */
typedef struct M5DsaBatch
{
  uint32_t n_seqs;
  uint32_t n_tokens;         /* total tokens across batch */
  uint32_t page_shift;       /* log2(KV_PAGE_TOKENS) = 9 */
  uint64_t kv_page_stride;   /* bytes per physical page in kv_base */
  uint64_t ix_page_stride;   /* bytes per physical page in ix_base */
  uint8_t *kv_base;          /* paged KV cache base (528 B FP8, 1024 B BF16, or 288 B Q4_0 per token) */
  uint8_t *ix_base;          /* paged indexer K cache base (132 B/tok FP8) */
  const uint32_t *seq_of;    /* [n_tokens] sequence index of token t */
  const uint32_t *pos_of;    /* [n_tokens] absolute position of token t */
  const int32_t *const *pages; /* [n_seqs] device pointer to each seq's page table */
  /* Optional batch hints (0 / NULL = safe conservative fallback): */
  uint32_t min_pos;          /* min pos_of[t] in batch (when >= topk, skips dense2 prefill kernel) */
  uint32_t max_pos;          /* max pos_of[t] in batch (when > 0, sizes split-K chunks to ceil(min(max_pos+1,topk)/128)) */
  const uint32_t *tok_off;   /* optional [n_seqs] starting token index per seq (for sequence-aligned indexer scoring) */
  const uint32_t *tok_len;   /* optional [n_seqs] token count per seq */
  uint32_t max_len;          /* optional upper bound on max_s tok_len[s] (used with tok_off/tok_len) */
  int32_t *overflow;         /* optional device overflow flag for prefill WMMA FP16 Q*scale conversion */
} M5DsaBatch;

/* quantize & store K, V into paged KV cache (M5_KV_FP8=528 B, M5_KV_BF16=1024 B, M5_KV_Q4_0=288 B per token) */
bool m5_dsa_kv_store(const M5DsaBatch *b, const float *k, const float *v, uint32_t head_dim, M5KvFmt kv_fmt,
                     void *stream);

/* indexer K LayerNorm + BF16 round + FP8 UE8M0 quant (amax_floor=1e-10) -> paged ix_base (132 B/tok) */
bool m5_dsa_ix_k_store(const M5DsaBatch *b, const float *ik_raw, const float *kn_w, const float *kn_b, float ix_eps,
                       uint32_t ix_dim, void *stream);

/* indexer Q FP8 UE8M0 quant (amax_floor=1e-10) -> dequantized FP8 Q [n_tokens, ix_heads, ix_dim] + scaled weights */
bool m5_dsa_ix_q_prep(const float *iq_raw, const float *iw_raw, uint32_t n_tokens, uint32_t ix_heads, uint32_t ix_dim,
                      float *iq_deq, float *iw_scaled, void *stream);

/* scratch bytes required by m5_dsa_ix_select for up to max_tokens tokens and max_ctx context length */
uint64_t m5_dsa_ix_scratch(uint32_t max_tokens, uint32_t max_ctx);

/* compute causal ReLU-dot indexer scores & deterministic ascending top-K indices for tokens with pos + 1 > topk
   (writes npick[t] = 0 when pos + 1 <= topk, else topk, and sel[t * topk .. +topk); read=true uses tiled WMMA) */
bool m5_dsa_ix_select(const M5DsaBatch *b, const float *iq_deq, const float *iw_scaled, uint32_t ix_heads,
                      uint32_t ix_dim, uint32_t topk, uint32_t max_ctx, bool read, int32_t *sel, int32_t *npick,
                      void *scratch, void *stream);

/* scratch bytes for split-K sparse MQA attention (max_tokens * max_chunks * n_heads * (head_dim + 2) * 4) */
uint64_t m5_dsa_attn_scratch(uint32_t max_tokens, uint32_t n_heads, uint32_t head_dim);

/* Sparse MQA attention (HQ=16 or 32, HKV=1, HD=256; M5_KV_FP8, M5_KV_BF16, or M5_KV_Q4_0; NoPE; read=true uses tiled WMMA) */
bool m5_dsa_attn(const M5DsaBatch *b, const float *q, const int32_t *sel, const int32_t *npick, uint32_t n_heads,
                 uint32_t head_dim, uint32_t topk, M5KvFmt kv_fmt, bool read, float *out, const Q4xX16 *side,
                 void *scratch, void *stream);

#endif
