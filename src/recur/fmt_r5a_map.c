/* R5-A's tensors (fmt_r5a.c's files) into the spec: the entries' per-pass gates and rank, each part's LoRAs on the
   model's sites - every tensor one role, every role filled, shapes from the model's sites */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "recur_impl.h"

#define R5A_SITES 8

/* each of R5-A's sites: its tensor path in an adapter (`blocks.<layer>.<path>[.g<group>].lora_{a,b}`), its target's
   name in loop.json and adapter_config.json, and the canonical site it adapts */
static const struct
{
  const char *path, *target, *site;
} kSite[R5A_SITES] = {
    {"attn.linears.wq_a", "wq_a", "attn.q_a"},
    {"attn.linears.wkv", "wkv", "attn.kv"},
    {"attn.linears.wq_b", "wq_b", "attn.q_b"},
    {"attn.linears.wo_a", "wo_a", "attn.o_a"},
    {"attn.linears.wo_b", "wo_b", "attn.o_b"},
    {"ffn.shared_experts.w1", "shexp_w1", "shexp.gate"},
    {"ffn.shared_experts.w3", "shexp_w3", "shexp.up"},
    {"ffn.shared_experts.w2", "shexp_w2", "shexp.down"},
};

bool recur_r5a_sites(const RecurModel *m, const char *file, char *err)
{
  for (int i = 0; i < R5A_SITES; i++)
    if (recur_site_of(m, kSite[i].site) < 0 || m->site[recur_site_of(m, kSite[i].site)].groups > RECUR_GROUPS_MAX)
      return osmos_fail(err, "%s: %s: the model (%s) has no %s site", file, kSite[i].target, m->arch, kSite[i].site);
  return true;
}

bool recur_r5a_targets(const Json *x, const char *file, const char *key, char *err)
{
  bool seen[R5A_SITES] = {false};
  if (!x || x->type != JSON_ARRAY || x->n != R5A_SITES)
    return osmos_fail(err, "%s: %s: the %d targets (wq_a, wkv, wq_b, wo_a, wo_b, shexp_w1, shexp_w3, shexp_w2)", file,
                      key, R5A_SITES);
  for (size_t i = 0; i < x->n; i++)
  {
    int s = 0;
    while (s < R5A_SITES && (x->item[i]->type != JSON_STRING || strcmp(x->item[i]->s, kSite[s].target)))
      s++;
    if (s == R5A_SITES || seen[s])
      return osmos_fail(err, "%s: %s: %s: not a target this build adapts, or given twice", file, key,
                        x->item[i]->type == JSON_STRING ? x->item[i]->s : "(not a string)");
    seen[s] = true;
  }
  return true;
}

/* non-negative decimal integer up to max (digits only, followed by sep): no whitespace or sign accepted */
static bool uint_prefix(const char *s, char sep, int max, int *out, const char **after)
{
  if (*s < '0' || *s > '9')
    return false;
  int v = 0;
  while (*s >= '0' && *s <= '9')
  {
    v = v * 10 + (*s++ - '0');
    if (v > max)
      return false;
  }
  if (*s != sep)
    return false;
  *out = v, *after = s + 1;
  return true;
}

bool recur_r5a_entry(RecurSpec *s, const Gguf *f, int rank, const char *file, char *err)
{
  const uint64_t D = s->d, hc = s->hc, r = (uint64_t)rank;
  RecurBridge *b = &s->bridge[0];
  *b = (RecurBridge){.kind = RECUR_ENTRY_R5A, .layer = s->core_start, .rank = (uint32_t)rank, .n_slots = s->trained - 1};
  for (uint64_t i = 0; i < f->n_tensors; i++)
  {
    const GgufTensor *t = &f->tensors[i];
    int q = 0;
    const char *part = NULL;
    if (strncmp(t->name, "entry.p", 7) || !uint_prefix(t->name + 7, '.', s->trained - 1, &q, &part) || q < 1)
      return osmos_fail(err, "%s: %s: not a tensor of the loop's entries (entry.p1 .. p%d)", file, t->name,
                        s->trained - 1);
    const int p = !strcmp(part, "gs") ? RECUR_R5A_GS
                  : !strcmp(part, "gm") ? RECUR_R5A_GM
                  : !strcmp(part, "a")  ? RECUR_R5A_A
                  : !strcmp(part, "b")  ? RECUR_R5A_B
                                        : -1;
    RecurTensor *slot = p >= 0 ? &b->part[q - 1][p] : NULL;
    if (!slot || slot->t)
      return osmos_fail(err, "%s: %s: not an entry's gs, gm, a or b, or given twice", file, t->name);
    const bool gate = p == RECUR_R5A_GS || p == RECUR_R5A_GM;
    if (!recur_shaped(t, gate ? hc : p == RECUR_R5A_A ? 2 * D : r, gate || p == RECUR_R5A_B ? D : r, file, err))
      return false;
    *slot = (RecurTensor){f, t};
  }
  for (int q = 1; q < s->trained; q++)
    for (int p = 0; p < RECUR_R5A_PARTS; p++)
      if (!b->part[q - 1][p].t)
        return osmos_fail(err, "%s: entry.p%d: gs, gm, a and b needed", file, q);
  s->n_bridges = 1;
  return true;
}

/* blocks.<layer>.<site>[.g<group>].lora_{a,b} */
bool recur_r5a_adapter(RecurSpec *s, const RecurModel *m, const Gguf *f, const bool *layers, bool coda, int rank,
                       float scale, const char *file, char *err)
{
  int at[RECUR_LAYERS_MAX][R5A_SITES] = {{0}}, n = 0;
  for (int l = 0; l < m->n_layers; l++)
    n += layers[l] ? R5A_SITES : 0;
  RecurLora *grown = realloc(s->lora, (size_t)(s->n_lora + n) * sizeof *grown);
  if (!grown)
    return osmos_fail(err, "out of memory");
  s->lora = grown;
  for (int l = 0; l < m->n_layers; l++) /* a LoRA a layer and site, the layers in order, R5-A's sites in order */
    for (int i = 0; layers[l] && i < R5A_SITES; i++)
    {
      const RecurSite *site = &m->site[recur_site_of(m, kSite[i].site)];
      at[l][i] = s->n_lora;
      s->lora[s->n_lora++] = (RecurLora){.layer = l, .site = (uint32_t)recur_site_of(m, kSite[i].site), .coda = coda,
                                         .rank = (uint32_t)rank, .groups = site->groups, .scale = scale};
      s->adapted[l] = true;
    }
  for (uint64_t i = 0; i < f->n_tensors; i++)
  {
    const GgufTensor *t = &f->tensors[i];
    int l = -1;
    const char *rest = NULL;
    if (strncmp(t->name, "blocks.", 7) || !uint_prefix(t->name + 7, '.', m->n_layers - 1, &l, &rest) || !layers[l])
      return osmos_fail(err, "%s: %s: not a tensor of this part's layers", file, t->name);
    int k = 0;
    size_t len = 0;
    for (; k < R5A_SITES; k++)
      if (!strncmp(rest, kSite[k].path, len = strlen(kSite[k].path)) && rest[len] == '.')
        break;
    if (k == R5A_SITES)
      return osmos_fail(err, "%s: %s: not a site this build adapts", file, t->name);
    RecurLora *lo = &s->lora[at[l][k]];
    const RecurSite *site = &m->site[lo->site];
    rest += len + 1;
    int grp = 0;
    if (lo->groups > 1 && (*rest != 'g' || !uint_prefix(rest + 1, '.', (int)lo->groups - 1, &grp, &rest)))
      return osmos_fail(err, "%s: %s: a group g0 .. g%u of the site expected", file, t->name, lo->groups - 1);
    const bool a = !strcmp(rest, "lora_a"), b = !strcmp(rest, "lora_b");
    RecurTensor *slot = a ? &lo->a[grp] : b ? &lo->b[grp] : NULL;
    if (!slot || slot->t)
      return osmos_fail(err, "%s: %s: not lora_a or lora_b, or given twice", file, t->name);
    if (!recur_shaped(t, a ? site->in : (uint64_t)rank, a ? (uint64_t)rank : site->out, file, err))
      return false;
    *slot = (RecurTensor){f, t};
  }
  for (int l = 0; l < m->n_layers; l++)
    for (int i = 0; layers[l] && i < R5A_SITES; i++)
    {
      const RecurLora *lo = &s->lora[at[l][i]];
      for (uint32_t g = 0; g < lo->groups; g++)
        if (!lo->a[g].t || !lo->b[g].t)
          return osmos_fail(err, "%s: blocks.%d.%s%s: lora_a and lora_b needed", file, l, kSite[i].path,
                            lo->groups > 1 ? " (every group)" : "");
    }
  return true;
}
