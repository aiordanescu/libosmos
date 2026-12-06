/* Qwen4's and Qwen3.8-Flash-Next's model as the recur module checks an adapter against it (osmos/q4x/recur.h) */
#include <string.h>

#include "osmos/q4x/recur.h"

static bool repeatable(const void *fam, int start, int end, char err[OSMOS_ERR])
{
  const Q4xRecurModel *qm = fam;
  if (qm->g->ple_layer >= start && qm->g->ple_layer < end)
    return osmos_fail(err, "holds layer %d, the Engram's: its history is one a sequence", qm->g->ple_layer);
  return true;
}

void q4x_recur_model(const Q4xGeometry *g, Q4xRecurModel *out)
{
  memset(out, 0, sizeof *out);
  const uint32_t D = (uint32_t)g->n_embd, KD = (uint32_t)(g->ssm_groups * g->ssm_state), VD = (uint32_t)g->ssm_inner;
  const uint32_t KH = (uint32_t)g->ssm_groups, VH = (uint32_t)g->ssm_v_heads, W = VH ? VD / VH : 0;
  const uint32_t Q = (uint32_t)(g->n_heads * g->head_dim), KV = (uint32_t)(g->n_kv_heads * g->head_dim);
  const uint32_t FF = (uint32_t)g->ff_shexp, E = (uint32_t)g->n_experts;
  const uint8_t LIN = RECUR_KIND_RECURRENT, ATT = RECUR_KIND_ATTENTION;
  RecurSite *s = out->site;
  s[Q4X_SITE_LIN_QKV] = (RecurSite){.name = "lin.qkv", .in = D, .out = 2 * KD + VD, .groups = 1, .kinds = LIN,
                                    .perm = RECUR_PERM_VHEAD_TILED, .perm_at = 2 * KD, .perm_k = KH, .perm_v = VH,
                                    .perm_w = W};
  s[Q4X_SITE_LIN_Z] = (RecurSite){.name = "lin.z", .in = D, .out = VD, .groups = 1, .kinds = LIN,
                                  .perm = RECUR_PERM_VHEAD_TILED, .perm_k = KH, .perm_v = VH, .perm_w = W};
  s[Q4X_SITE_LIN_A] = (RecurSite){.name = "lin.a", .in = D, .out = VH, .groups = 1, .kinds = LIN,
                                  .perm = RECUR_PERM_VHEAD_TILED, .perm_k = KH, .perm_v = VH, .perm_w = 1};
  s[Q4X_SITE_LIN_B] = (RecurSite){.name = "lin.b", .in = D, .out = VH, .groups = 1, .kinds = LIN,
                                  .perm = RECUR_PERM_VHEAD_TILED, .perm_k = KH, .perm_v = VH, .perm_w = 1};
  s[Q4X_SITE_LIN_OUT] = (RecurSite){.name = "lin.out", .in = VD, .out = D, .groups = 1, .kinds = LIN,
                                    .perm = RECUR_PERM_VHEAD_TILED_IN, .perm_k = KH, .perm_v = VH, .perm_w = W};
  s[Q4X_SITE_ATTN_Q] = (RecurSite){.name = "attn.q", .in = D, .out = 2 * Q, .groups = 1, .kinds = ATT};
  s[Q4X_SITE_ATTN_K] = (RecurSite){.name = "attn.k", .in = D, .out = KV, .groups = 1, .kinds = ATT};
  s[Q4X_SITE_ATTN_V] = (RecurSite){.name = "attn.v", .in = D, .out = KV, .groups = 1, .kinds = ATT};
  s[Q4X_SITE_ATTN_O] = (RecurSite){.name = "attn.o", .in = Q, .out = D, .groups = 1, .kinds = ATT};
  s[Q4X_SITE_ROUTER] = (RecurSite){.name = "moe.router", .in = D, .out = E, .groups = 1};
  s[Q4X_SITE_SH_GATE] = (RecurSite){.name = "shexp.gate", .in = D, .out = FF, .groups = 1};
  s[Q4X_SITE_SH_UP] = (RecurSite){.name = "shexp.up", .in = D, .out = FF, .groups = 1};
  s[Q4X_SITE_SH_DOWN] = (RecurSite){.name = "shexp.down", .in = FF, .out = D, .groups = 1};
  out->g = g;
  out->m = (RecurModel){.arch = "qwen4exp", .n_layers = g->n_layers, .hc = (uint32_t)g->hc, .d = D, .n_experts = E,
                        .n_sites = Q4X_SITES, .site = out->site, .fam = out, .repeatable = repeatable};
  for (int l = 0; l < g->n_layers && l < RECUR_LAYERS_MAX; l++)
    out->m.kind[l] = g->recurrent[l] ? LIN : ATT;
}
