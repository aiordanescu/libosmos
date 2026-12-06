/* the q4x family's LoRA sites (osmos/recur/adapter.h): names, widths from the model's geometry, the layers they live on */
#include "osmos/recur/adapter.h"

static const char *const kName[RECUR_Q4X_SITES] = {
    [RECUR_LIN_QKV] = "lin.qkv",       [RECUR_LIN_Z] = "lin.z",           [RECUR_LIN_A] = "lin.a",
    [RECUR_LIN_B] = "lin.b",           [RECUR_LIN_OUT] = "lin.out",       [RECUR_ATTN_Q] = "attn.q",
    [RECUR_ATTN_K] = "attn.k",         [RECUR_ATTN_V] = "attn.v",         [RECUR_ATTN_O] = "attn.o",
    [RECUR_MOE_ROUTER] = "moe.router", [RECUR_SHEXP_GATE] = "shexp.gate", [RECUR_SHEXP_UP] = "shexp.up",
    [RECUR_SHEXP_DOWN] = "shexp.down",
};

const char *recur_q4x_site_name(RecurQ4xSite s) { return (unsigned)s < RECUR_Q4X_SITES ? kName[s] : "(no site)"; }

bool recur_q4x_site_dims(const Q4xGeometry *g, RecurQ4xSite s, uint32_t *in, uint32_t *out)
{
  const uint32_t D = (uint32_t)g->n_embd, KD = (uint32_t)(g->ssm_groups * g->ssm_state), VD = (uint32_t)g->ssm_inner;
  const uint32_t Q = (uint32_t)(g->n_heads * g->head_dim), KV = (uint32_t)(g->n_kv_heads * g->head_dim);
  switch (s)
  {
  case RECUR_LIN_QKV: *in = D, *out = 2 * KD + VD; break; /* q | k (key heads), v (value heads) */
  case RECUR_LIN_Z: *in = D, *out = VD; break;
  case RECUR_LIN_A:
  case RECUR_LIN_B: *in = D, *out = (uint32_t)g->ssm_v_heads; break;
  case RECUR_LIN_OUT: *in = VD, *out = D; break;
  case RECUR_ATTN_Q: *in = D, *out = 2 * Q; break; /* each head's query, then its gate */
  case RECUR_ATTN_K:
  case RECUR_ATTN_V: *in = D, *out = KV; break;
  case RECUR_ATTN_O: *in = Q, *out = D; break;
  case RECUR_MOE_ROUTER: *in = D, *out = (uint32_t)g->n_experts; break;
  case RECUR_SHEXP_GATE:
  case RECUR_SHEXP_UP: *in = D, *out = (uint32_t)g->ff_shexp; break;
  case RECUR_SHEXP_DOWN: *in = (uint32_t)g->ff_shexp, *out = D; break;
  default: return false;
  }
  return *in && *out;
}

bool recur_q4x_site_on(const Q4xGeometry *g, RecurQ4xSite s, int l)
{
  if (l < 0 || l >= g->n_layers || (unsigned)s >= RECUR_Q4X_SITES)
    return false;
  if (s <= RECUR_LIN_OUT)
    return g->recurrent[l];
  if (s <= RECUR_ATTN_O)
    return !g->recurrent[l];
  return true;
}
