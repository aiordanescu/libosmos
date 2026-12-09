#ifndef OSMOS_RECUR_FOLD_H
#define OSMOS_RECUR_FOLD_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/model/gguf.h"
#include "osmos/recur/spec.h"

/* a gated or depth-attention adapter's values in the kernels' layouts (osmos/gpu/recur_bridge_ops.h, recur_ops.h),
   on the host: what the runtime uploads (R5-A's are uploaded as stored). a bridge's weights are the same every pass; its gates (and Loop4-HC's query offset and slot
   biases) are folded per pass of T; a LoRA's B carries its pass's gate. every array malloc'd, the struct's own */

/* a tensor's values as F32 (BF16 widened), gguf_values(t) of them, read from the adapter's file */
bool recur_tensor_f32(const Gguf *f, const GgufTensor *t, float *out, char err[OSMOS_ERR]);
/* the GGUF (tiled) position of the checkpoint's (grouped) value head v: k_heads key heads, v_heads value heads */
uint32_t recur_vhead_tiled(uint32_t v, uint32_t k_heads, uint32_t v_heads);
/* the model's row (or input) of the checkpoint's index i of a site (its perm; i itself outside the permuted part) */
uint32_t recur_perm_index(const RecurSite *s, uint32_t i);

typedef struct RecurBridgeHost
{
  float *norm1, *norm2;   /* [hc d] as the kernels multiply: v3's as stored (1-centred), Loop4-HC's 1 + w */
  float *a, *b;           /* [in][rank], [rank][hc d]: the file's [rank][in] and [hc d][rank] transposed */
  float *q_proj, *k_proj; /* Loop4-HC: [hc][d][query], as stored */
} RecurBridgeHost;

typedef struct RecurPassHost
{
  float *g1, *g2;  /* [hc d]: base + pass[slot(p - 1)] + rem[slot(T - 1 - p)], tanh'd where the bridge's form says */
  float *q_hor;    /* Loop4-HC: [hc][query], q_pass_emb[slot(p - 1)] + q_rem_emb[slot(T - 1 - p)] */
  float *bias;     /* Loop4-HC: [K][hc], K = p + 1 candidates: the anchor's / self's, then slot_bias[slot(j - 1)] */
  uint32_t K;
} RecurPassHost;

typedef struct RecurLoraHost
{
  float *a, *b; /* [in][rank], [rank][out]: the GGUF's order (Gated DeltaNet value heads tiled), B gated by the pass */
  uint32_t in, out, rank;
  float scale;
} RecurLoraHost;

bool recur_fold_bridge(const RecurSpec *ad, int bridge, RecurBridgeHost *out, char err[OSMOS_ERR]);
bool recur_fold_pass(const RecurSpec *ad, int bridge, int T, int pass, RecurPassHost *out, char err[OSMOS_ERR]);
/* a core LoRA on pass 1 .. T-1, a coda LoRA with pass 0; *zero (nothing allocated) when its B is all zeros: the
   runtime skips it (Titus's 342) */
bool recur_fold_lora(const RecurSpec *ad, int lora, const RecurModel *m, int T, int pass, RecurLoraHost *out,
                     bool *zero, char err[OSMOS_ERR]);
void recur_bridge_host_free(RecurBridgeHost *h);
void recur_pass_host_free(RecurPassHost *p);
void recur_lora_host_free(RecurLoraHost *l);

#endif

/*
recur_fold_pass
  the pass rows (p - 1, T - 1 - p) each clamped by recur_slot (the adapter's slot_cap: alesha-v3's min(rows - 1,
  max_trained_passes - 2), Loop4-HC's rows - 1), the references' sums in their order ((base + pass) + rem), then tanh
  where the bridge's form has it (alesha-v3's entry: g1 always, g2 with delta_rms_match; its mixers: both with
  delta_rms_match; Loop4-HC: both). false for pass outside 1 .. T-1, T past RECUR_PASSES_MAX.

recur_fold_lora
  HorizonLoRALinear's eval with fp32 (loop_math.py): delta = scale ((x A^T) (1 + pass_delta[p] + rem_delta[r])) B^T
  as x a' b' with a' = A^T and b'[r][o] = B[o][r] (1 + pass[r]) + rem[r]); a coda LoRA no gate. a site's permuted
  part (the model's RecurSite perm: Qwen's Gated DeltaNet value-head rows - qkv's V block, z, a, b - or out_proj's
  value-head inputs) moved to the GGUF's tiled order (recur_perm_index)
  (llama.cpp's converter: GGUF head r k_heads + k holds the checkpoint's k R + r, R = v_heads / k_heads; the kernels
  pair value head h with key head h % k_heads, kernels/q4x_ssm.hip:365, :442) - moves only, the values' bits kept.
*/
