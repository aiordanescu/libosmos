/* Mistral 5 streamed next-MoE-layer prompt read-ahead (m5_impl.h) */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "m5_impl.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/ops.h"

/* On prompt passes (n * K >= E), overlap next MoE layer's router-predicted cold experts with this layer's WMMA MoE.
   Decode already gets 100%-exact zero-waste prefetch from Shortcut MoE (m5_moe_prefetch) over mixer + shared expert. */
#define M5_AHEAD_PROMPT_K 6u

static int next_moe_layer(const M5Forward *f, int l)
{
  const M5Geometry *g = &f->w->geo;
  if (l < 0)
    return -1;
  for (int nl = l + 1; nl < f->layer_hi; nl++)
    if (g->ffn_kind[nl] == M5_FFN_MOE)
      return nl;
  return -1;
}

bool m5_ahead_queue(M5Forward *f, int layer_id, uint32_t n, uint32_t *gk_out)
{
  *gk_out = 0;
  if (f->whole)
    return true;
  const M5Geometry *g = &f->w->geo;
  const uint32_t E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  if (n * K < E)
    return true;
  const int nl = next_moe_layer(f, layer_id);
  if (nl < 0)
    return true;
  const uint32_t gk = M5_AHEAD_PROMPT_K < K ? M5_AHEAD_PROMPT_K : K;
  if (!gk)
    return true;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  const M5Layer *NL = &f->w->layer[nl];
  const M5LayerF32 *NF = &f->lf[nl];
  const OpsScore rscore = g->router_logit_bias ? OPS_SCORE_SIGMOID_LOGIT_BIAS : OPS_SCORE_SIGMOID;
  f->x16 = f->x16_moe;
  if (!m5_wide_read_norm(f->R, NF->sc_res_read, NF->sc_norm, g->rms_eps, n, S, D, f->out_moe, NULL, f->st) ||
      !m5_mat(f, NL->moe.router, E, D, f->out_moe, n, f->logit_r, true) ||
      !ops_router_scored(f->logit_r, NF->router_bias, E, gk, g->routed_scale, rscore, n, f->gidx, f->wsel, f->st) ||
      hipMemcpyAsync(f->pin_gidx, f->gidx, (size_t)n * gk * 4, hipMemcpyDeviceToHost, (hipStream_t)f->st) !=
          hipSuccess)
    return false;
  *gk_out = gk;
  return true;
}

void m5_ahead_issue(M5Forward *f, int layer_id, uint32_t n, uint32_t gk)
{
  if (f->whole || !gk)
    return;
  const M5Geometry *g = &f->w->geo;
  const int nl = next_moe_layer(f, layer_id);
  if (nl < 0)
    return;
  const uint32_t E = (uint32_t)g->n_experts;
  if (E > OPS_MAX_EXPERTS)
    return;
  const uint32_t next_base = ((uint32_t)g->moe_idx[nl] - f->moe_slot_base) * E;
  bool seen[OPS_MAX_EXPERTS];
  memset(seen, 0, E * sizeof *seen);
  const uint32_t total = n * gk;
  for (uint32_t i = 0; i < total; i++)
  {
    const int32_t e = f->pin_gidx[i];
    if (e >= 0 && (uint32_t)e < E)
      seen[(uint32_t)e] = true;
  }
  for (uint32_t e = 0; e < E; e++)
    if (seen[e])
      membrane_ahead(f->ex.mem, next_base + e);
}
