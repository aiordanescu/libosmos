#ifndef OSMOS_M5_WEIGHTS_H
#define OSMOS_M5_WEIGHTS_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/mem/pool.h"
#include "osmos/model/gguf.h"

#define M5_MAX_LAYERS 128
#define M5_MAX_STREAMS 8
#define M5_MAX_HOUSEHOLDER 8
#define M5_MAX_CONV 8
#define M5_MTP_MAX_DEPTH 8
#define M5_KV_FP8_GROUP 128
#define M5_KV_FP8_BYTES 528  /* 256 B K_e4m3 + 256 B V_e4m3 + 16 B (4 x F32 power-of-2 scales) */
#define M5_KV_Q4_0_BYTES 288 /* 128 B K_q4 + 128 B V_q4 + 16 B K_f16_d + 16 B V_f16_d (8 x 32-val ggml Q4_0 blocks each) */
#define M5_IX_FP8_BYTES 132  /* 128 B K_e4m3 + 4 B F32 power-of-2 scale */

/* the shapes the m5 GPU kernels are built for (kernels/m5_{dsa,gdp}.hip): a model past them is refused at
   m5_forward_create, not at its first step */
#define M5_KERNEL_HEADS 16      /* sparse MQA query heads (dsa_attn kHQ: 16 for Nano, 32 for Flash) */
#define M5_KERNEL_HEADS_MAX 32
#define M5_KERNEL_HEAD_DIM 256  /* sparse MQA head dim (kHD; the FP8 KV row's 528 B) */
#define M5_KERNEL_IX_DIM 128    /* Lightning Indexer head dim (the 132 B FP8 row, the WMMA tile's 128 columns) */
#define M5_KERNEL_IX_HEADS 8    /* Lightning Indexer heads at most */
#define M5_KERNEL_TOPK 2048     /* indexer top-k at most (16 attention chunks of 128) */
#define M5_KERNEL_GDP_K 128     /* GDP q/k head dim (register-resident recurrence) */
#define M5_KERNEL_GDP_V 64      /* GDP v head dim */

typedef enum M5FfnKind
{
  M5_FFN_NONE = 0,  /* '.' mixer-only block */
  M5_FFN_DENSE = 1, /* '-' dense clamped squared-ReLU FFN */
  M5_FFN_MOE = 2,   /* 'E' shortcut latent MoE + shared expert */
} M5FfnKind;

/* Mistral 5 (general.architecture = "mistral5") model geometry read from GGUF metadata */
typedef struct M5Geometry
{
  int n_layers, n_embd, n_vocab;
  uint32_t native_ctx;
  float rms_eps;

  /* hybrid block layout (40 blocks for Nano: 32 GDP + 8 DSA; 4 dense + 28 MoE + 8 mixer-only) */
  bool is_gdp[M5_MAX_LAYERS];
  uint8_t ffn_kind[M5_MAX_LAYERS];
  int n_gdp, n_dsa, n_moe, n_dense;
  int gdp_idx[M5_MAX_LAYERS];
  int dsa_idx[M5_MAX_LAYERS];
  int moe_idx[M5_MAX_LAYERS];

  /* wide residual streams */
  int n_streams;
  float max_forget;

  /* DSA sparse MQA attention (NoPE, FP8 KV + 4-head FP8 indexer) */
  int n_heads, n_kv_heads, head_dim;
  int ix_heads, ix_dim, ix_topk;
  float ix_eps;
  bool fp8_kv_cache;

  /* GDP (Gated DeltaProduct) Householder linear attention */
  int gdp_qk_heads, gdp_v_heads, gdp_qk_dim, gdp_v_dim, gdp_conv, gdp_householder;
  float gdp_decay_min; /* lower bound on log-decay g (-INFINITY when unbounded, e.g. Nano; -20.0 for Flash) */

  /* FFN / Shortcut Latent MoE (clamped squared-ReLU) */
  int n_ff;
  float clamp_scale;
  int n_experts, n_used, ff_exp, n_shared, latent_dim;
  float routed_scale;
  bool router_logit_bias; /* false = score-space bias (Nano), true = logit-space bias (Flash) */

  /* built-in sequential MTP drafter (mtp.layer_count = 0 or 1, depth = 3) */
  int mtp_layers, mtp_depth;
  bool mtp_fp8_kv;
  bool mtp_shortcut_moe; /* true = pre-attn shortcut MoE (Nano), false = post-attn ffn_norm MoE (Flash) */
} M5Geometry;

/* DSA attention + independent lightning indexer tensors (shared by trunk '*' blocks and MTP) */
typedef struct M5DsaTensors
{
  const GgufTensor *q, *k, *v, *out;
  const GgufTensor *ix_q_norm_w, *ix_q_norm_b, *ix_q;
  const GgufTensor *ix_k, *ix_k_norm_w, *ix_k_norm_b, *ix_w;
} M5DsaTensors;

/* Shortcut latent MoE tensors (shared by trunk 'E' blocks and MTP) */
typedef struct M5MoeTensors
{
  const GgufTensor *sc_norm;
  const GgufTensor *router, *router_bias;
  const GgufTensor *lat_down, *lat_norm, *lat_up;
  const GgufTensor *exp_up, *exp_down;
  const GgufTensor *sh_up, *sh_down;
} M5MoeTensors;

/* One decoder block's tensors; unused roles are NULL */
typedef struct M5Layer
{
  const GgufTensor *attn_norm, *attn_res_read, *attn_res_write, *attn_res_ret;

  /* GDP mixer (when is_gdp[i]) */
  const GgufTensor *gdp_qkv, *gdp_qkv_conv, *gdp_o_gate, *gdp_decay, *gdp_beta;
  const GgufTensor *gdp_a_log, *gdp_dt_bias, *gdp_o_norm, *gdp_out;

  /* DSA mixer (when !is_gdp[i]) */
  M5DsaTensors dsa;

  /* optional FFN / MoE (when ffn_kind[i] != M5_FFN_NONE) */
  const GgufTensor *ffn_norm, *ffn_res_read, *ffn_res_write, *ffn_res_ret;
  const GgufTensor *ffn_up, *ffn_down; /* M5_FFN_DENSE */
  const GgufTensor *sc_res_read;       /* M5_FFN_MOE wide residual read before mixer */
  M5MoeTensors moe;                    /* M5_FFN_MOE */
} M5Layer;

/* Inline MTP drafter layer (mtp_layers.0): single residual stream, DSA + Shortcut Latent MoE */
typedef struct M5MtpLayer
{
  const GgufTensor *norm_e, *norm_h, *linear, *output_norm;
  const GgufTensor *attn_norm, *ffn_norm;
  M5DsaTensors dsa;
  M5MoeTensors moe;
} M5MtpLayer;

typedef struct M5Weights
{
  M5Geometry geo;
  const Gguf *model;
  const Gguf *overlay;    /* optional tensor overlay (--overlay, e.g. Q8_0 dense + lm_head) */
  uint32_t ov_kept_base;  /* count of quantized overlay tensors kept in base floating precision */
  uint64_t ov_kept_delta; /* extra bytes retained in base vs those skipped quantized overlay tensors */
  const GgufTensor *embed, *output_norm, *output_res_read, *output;
  M5Layer layer[M5_MAX_LAYERS];
  M5MtpLayer mtp;
} M5Weights;

M5Weights *m5_weights_create(const Gguf *model, char err[OSMOS_ERR]);
M5Weights *m5_weights_create_with(const Gguf *model, const Gguf *overlay, char err[OSMOS_ERR]);
void m5_weights_destroy(M5Weights *w);
/* geometry the m5 GPU kernels run (the M5_KERNEL_* shapes; false, why said: the first one it is past) */
bool m5_geo_kernels_ok(const M5Geometry *g, char err[OSMOS_ERR]);
/* routed experts as pool units: moe_slot * n_experts + expert, covering trunk MoE blocks (0..n_moe-1)
   and inline MTP MoE (slot n_moe, if mtp_layers > 0); 2 parts per unit (exp_up, exp_down) */
size_t m5_weights_experts(const M5Weights *w, const int *model_fds, PoolUnit *units, size_t cap);

#endif
