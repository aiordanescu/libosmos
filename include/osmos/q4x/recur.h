#ifndef OSMOS_Q4X_RECUR_H
#define OSMOS_Q4X_RECUR_H

#include "osmos/q4x/weights.h"
#include "osmos/recur/spec.h"

/* Qwen4's and Qwen3.8-Flash-Next's adaptable projections (the plan's 13 sites), the order a layer meets them: the index
   is the site's in its model */
typedef enum Q4xSite
{
  Q4X_SITE_LIN_QKV,    /* lin.qkv: the Gated DeltaNet's q | k | v (attn_qkv, or rows of attn_qkv_gate) */
  Q4X_SITE_LIN_Z,      /* lin.z: its output gate (attn_gate, or the rest of attn_qkv_gate) */
  Q4X_SITE_LIN_A,      /* lin.a: alpha a value head (ssm_alpha, or rows of ssm_beta_alpha) */
  Q4X_SITE_LIN_B,      /* lin.b: beta a value head */
  Q4X_SITE_LIN_OUT,    /* lin.out: the value heads back to the residual (ssm_out) */
  Q4X_SITE_ATTN_Q,     /* attn.q: each head's query, then its gate (attn_q) */
  Q4X_SITE_ATTN_K,     /* attn.k, attn.v: the KV heads' (attn_k, attn_v) */
  Q4X_SITE_ATTN_V,
  Q4X_SITE_ATTN_O,     /* attn.o: the heads back to the residual (attn_output) */
  Q4X_SITE_ROUTER,     /* moe.router: the experts' logits (ffn_gate_inp) */
  Q4X_SITE_SH_GATE,    /* shexp.gate, shexp.up: the shared expert's (before its SwiGLU); shexp.down its down */
  Q4X_SITE_SH_UP,
  Q4X_SITE_SH_DOWN,
  Q4X_SITES
} Q4xSite;

typedef struct Q4xRecurModel
{
  RecurSite site[Q4X_SITES];
  const Q4xGeometry *g;
  RecurModel m;
} Q4xRecurModel;

void q4x_recur_model(const Q4xGeometry *g, Q4xRecurModel *out);

#endif

/*
q4x_recur_model
  out->m: qwen4exp, g's layers (each RECUR_KIND_RECURRENT for a Gated DeltaNet, RECUR_KIND_ATTENTION for QSA), hc
  streams of n_embd, its routed experts; the sites (canonical names) with their widths from g: lin.qkv n_embd to 2
  key dims + the value heads' inner, lin.z n_embd to inner, lin.a / lin.b n_embd to the value heads, lin.out inner to
  n_embd (Gated DeltaNet layers); attn.q n_embd to 2 heads head_dim (each head's query then gate), attn.k / attn.v
  n_embd to the KV heads', attn.o heads head_dim to n_embd (attention layers); moe.router n_embd to the experts,
  shexp.gate / shexp.up n_embd to ff_shexp, shexp.down back (every layer). each fused GGUF matrix is sliced into its
  own output buffer at column 0 (hip_q4x_layers.c's dev_at), so no site is fused here. the value heads are tiled in
  the GGUF (llama.cpp's converter; the kernels pair value head h with key head h % key heads) and grouped in an HF
  checkpoint: lin.qkv's rows from 2 key dims on, lin.z's, lin.a's and lin.b's rows and lin.out's inputs carry the
  permutation (RecurSite perm). a core is repeatable when it does not hold the Engram's layer (its n-gram history is
  one ring a sequence, not a slot's). g is borrowed: it outlives out; out->m points into out (not copied).
*/
