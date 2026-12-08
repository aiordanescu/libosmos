/* DeepSeek-V4.1's model as the recur module checks an adapter against it (osmos/ds4/recur.h) */
#include <string.h>

#include "osmos/ds4/recur.h"

static bool repeatable(const void *fam, int start, int end, char err[OSMOS_ERR])
{
  const Ds4RecurModel *dm = fam;
  const Geometry *g = dm->g;
  if (end - start < 2)
    return osmos_fail(err, "a 1-layer core visits the same layer twice in a row (the membrane holds a layer's experts across one visit)");
  if (dm->dec >= start)
    return osmos_fail(err, "the decoder's first layer %d in or past it", dm->dec);
  if (g->cand_source >= start)
    return osmos_fail(err, "the candidate blocks' source (layer %d) inside or past it", g->cand_source);
  bool has_ix = false;
  for (int l = start; l < end; l++)
  {
    if (g->kv_source[l] || g->engram[l] || (g->compress[l] && g->kv_from[l] >= start))
      return osmos_fail(err, "layer %d keeps state of its own (a KV source, Engram's, or its compressed KV from "
                        "inside the core) - a pass cannot repeat it", l);
    has_ix |= g->ix_source[l];
  }
  if (has_ix && g->compress[start] && !g->ix_source[start])
    return osmos_fail(err, "layer %d reuses an earlier indexer selection overwritten inside the core", start);
  return true;
}

void ds4_recur_model(const Geometry *g, int dec, Ds4RecurModel *out)
{
  const uint32_t D = (uint32_t)g->n_embd, HQ = (uint32_t)(g->n_heads * g->head_dim), FF = (uint32_t)g->expert_ff;
  const uint32_t OG = (uint32_t)g->o_groups, OL = (uint32_t)g->o_lora, QL = (uint32_t)g->q_lora;
  memset(out, 0, sizeof *out);
  out->site[DS4_SITE_Q_A] = (RecurSite){.name = "attn.q_a", .in = D, .out = QL, .groups = 1};
  out->site[DS4_SITE_KV] = (RecurSite){.name = "attn.kv", .in = D, .out = (uint32_t)g->head_dim, .groups = 1};
  out->site[DS4_SITE_Q_B] = (RecurSite){.name = "attn.q_b", .in = QL, .out = HQ, .groups = 1};
  out->site[DS4_SITE_O_A] = (RecurSite){.name = "attn.o_a", .in = OG ? HQ / OG : 0, .out = OL, .groups = OG};
  out->site[DS4_SITE_O_B] = (RecurSite){.name = "attn.o_b", .in = OG * OL, .out = D, .groups = 1};
  out->site[DS4_SITE_SH_GATE] = (RecurSite){.name = "shexp.gate", .in = D, .out = FF, .groups = 1};
  out->site[DS4_SITE_SH_UP] = (RecurSite){.name = "shexp.up", .in = D, .out = FF, .groups = 1};
  out->site[DS4_SITE_SH_DOWN] = (RecurSite){.name = "shexp.down", .in = FF, .out = D, .groups = 1};
  out->g = g, out->dec = dec;
  out->m = (RecurModel){.arch = "deepseek41", .n_layers = g->n_layers, .hc = (uint32_t)g->hc, .d = D,
                        .n_sites = DS4_SITES, .site = out->site, .fam = out, .repeatable = repeatable};
}
