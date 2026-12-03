/* the R5-A loop adapter's tensors (osmos/ds4/loop.h): each site's shapes from the model's geometry, and the
   safetensors files mapped against them - every tensor one role, every role filled */
#include <stdio.h>
#include <string.h>

#include "loop_impl.h"
#include "osmos/model/qtype.h"
#include "osmos/model/safetensors.h"

/* each site's tensor path in an adapter (`blocks.<layer>.<path>[.g<group>].lora_{a,b}`) and its target's name */
static const struct
{
  const char *path, *target;
} kSite[DS4_LORA_SITES] = {
    [DS4_LORA_Q_A] = {"attn.linears.wq_a", "wq_a"},
    [DS4_LORA_KV] = {"attn.linears.wkv", "wkv"},
    [DS4_LORA_Q_B] = {"attn.linears.wq_b", "wq_b"},
    [DS4_LORA_O_A] = {"attn.linears.wo_a", "wo_a"},
    [DS4_LORA_O_B] = {"attn.linears.wo_b", "wo_b"},
    [DS4_LORA_SH_GATE] = {"ffn.shared_experts.w1", "shexp_w1"},
    [DS4_LORA_SH_UP] = {"ffn.shared_experts.w3", "shexp_w3"},
    [DS4_LORA_SH_DOWN] = {"ffn.shared_experts.w2", "shexp_w2"},
};

const char *loop_site_target(Ds4LoraSite site) { return kSite[site].target; }

bool ds4_lora_dims(const Geometry *g, Ds4LoraSite site, uint32_t *in, uint32_t *out, uint32_t *groups)
{
  const uint32_t D = (uint32_t)g->n_embd, HQ = (uint32_t)(g->n_heads * g->head_dim), FF = (uint32_t)g->expert_ff;
  const uint32_t OG = (uint32_t)g->o_groups, OL = (uint32_t)g->o_lora;
  *groups = 1;
  switch (site)
  {
  case DS4_LORA_Q_A: *in = D, *out = (uint32_t)g->q_lora; break;
  case DS4_LORA_KV: *in = D, *out = (uint32_t)g->head_dim; break;
  case DS4_LORA_Q_B: *in = (uint32_t)g->q_lora, *out = HQ; break;
  case DS4_LORA_O_A: *in = OG ? HQ / OG : 0, *out = OL, *groups = OG; break;
  case DS4_LORA_O_B: *in = OG * OL, *out = D; break;
  case DS4_LORA_SH_GATE:
  case DS4_LORA_SH_UP: *in = D, *out = FF; break;
  case DS4_LORA_SH_DOWN: *in = FF, *out = D; break;
  default: return false;
  }
  return *groups >= 1 && *groups <= DS4_LOOP_GROUPS_MAX;
}


/* a tensor's dims (ggml's: the row first) [rows][cols] and type (F32 or BF16) */
static bool shaped(const GgufTensor *t, uint64_t rows, uint64_t cols, const char *file, char *err)
{
  if (t->type != QTYPE_F32 && t->type != QTYPE_BF16)
    return osmos_fail(err, "%s: %s: F32 or BF16, not type %u", file, t->name, t->type);
  if (t->n_dims != 2 || t->dims[0] != cols || t->dims[1] != rows)
    return osmos_fail(err, "%s: %s: [%llu, %llu] expected", file, t->name, (unsigned long long)rows,
                      (unsigned long long)cols);
  return true;
}

Gguf *loop_open_st(const char *dir, const char *name, char *err)
{
  char path[PATH_MAX_LEN], serr[OSMOS_ERR] = "";
  if (!loop_join(path, dir, name, err))
    return NULL;
  Gguf *g = st_create(path, serr);
  if (!g) /* (st_create's why names the file) */
    osmos_fail(err, "%s", serr);
  return g;
}

bool loop_map_entry(Ds4Loop *lp, const Geometry *g, const char *file, char *err)
{
  const Gguf *f = lp->entry_file;
  const uint64_t D = (uint64_t)g->n_embd, hc = (uint64_t)g->hc, r = (uint64_t)lp->entry_rank;
  for (uint64_t i = 0; i < f->n_tensors; i++)
  {
    const GgufTensor *t = &f->tensors[i];
    int q = 0, end = 0;
    char part[3] = "";
    if (sscanf(t->name, "entry.p%d.%2[a-z]%n", &q, part, &end) != 2 || t->name[end] || q < 1 || q >= lp->passes)
      return osmos_fail(err, "%s: %s: not a tensor of the loop's entries (entry.p1 .. p%d)", file, t->name,
                        lp->passes - 1);
    Ds4LoopEntry *e = &lp->entry[q];
    const GgufTensor **slot = !strcmp(part, "gs")  ? &e->gs
                              : !strcmp(part, "gm") ? &e->gm
                              : !strcmp(part, "a")  ? &e->a
                              : !strcmp(part, "b")  ? &e->b
                                                    : NULL;
    if (!slot || *slot)
      return osmos_fail(err, "%s: %s: not an entry's gs, gm, a or b, or given twice", file, t->name);
    const bool gate = slot == &e->gs || slot == &e->gm;
    if (!shaped(t, gate ? hc : slot == &e->a ? 2 * D : r, gate || slot == &e->b ? D : r, file, err))
      return false;
    *slot = t;
  }
  for (int q = 1; q < lp->passes; q++)
    if (!lp->entry[q].gs || !lp->entry[q].gm || !lp->entry[q].a || !lp->entry[q].b)
      return osmos_fail(err, "%s: entry.p%d: gs, gm, a and b needed", file, q);
  return true;
}

/* blocks.<layer>.<site>[.g<group>].lora_{a,b} */
bool loop_map_adapter(Ds4Loop *lp, const Geometry *g, const Gguf *f, const bool *layers, const char *file, char *err)
{
  for (uint64_t i = 0; i < f->n_tensors; i++)
  {
    const GgufTensor *t = &f->tensors[i];
    int l = -1, at = 0;
    if (sscanf(t->name, "blocks.%d.%n", &l, &at) != 1 || !at || l < 0 || l >= g->n_layers || !layers[l])
      return osmos_fail(err, "%s: %s: not a tensor of this part's layers", file, t->name);
    const char *rest = t->name + at;
    int s = 0;
    size_t n = 0;
    for (; s < DS4_LORA_SITES; s++)
      if (!strncmp(rest, kSite[s].path, n = strlen(kSite[s].path)) && (rest[n] == '.'))
        break;
    uint32_t in = 0, out = 0, groups = 0;
    if (s == DS4_LORA_SITES || !ds4_lora_dims(g, (Ds4LoraSite)s, &in, &out, &groups))
      return osmos_fail(err, "%s: %s: not a site this build adapts", file, t->name);
    rest += n + 1;
    int grp = 0, gn = 0;
    if (groups > 1 && (sscanf(rest, "g%d.%n", &grp, &gn) != 1 || !gn || grp < 0 || grp >= (int)groups))
      return osmos_fail(err, "%s: %s: a group g0 .. g%u of the site expected", file, t->name, groups - 1);
    rest += gn;
    const bool a = !strcmp(rest, "lora_a"), b = !strcmp(rest, "lora_b");
    Ds4Lora *site = &lp->layer[l].site[s];
    const GgufTensor **slot = a ? &site->a[grp] : b ? &site->b[grp] : NULL;
    if (!slot || *slot)
      return osmos_fail(err, "%s: %s: not lora_a or lora_b, or given twice", file, t->name);
    if (!shaped(t, a ? in : (uint64_t)lp->rank, a ? (uint64_t)lp->rank : out, file, err))
      return false;
    *slot = t;
    lp->layer[l].file = f;
  }
  for (int l = 0; l < g->n_layers; l++)
    for (int s = 0; layers[l] && s < DS4_LORA_SITES; s++)
    {
      uint32_t in, out, groups;
      (void)ds4_lora_dims(g, (Ds4LoraSite)s, &in, &out, &groups);
      for (uint32_t k = 0; k < groups; k++)
        if (!lp->layer[l].site[s].a[k] || !lp->layer[l].site[s].b[k])
          return osmos_fail(err, "%s: blocks.%d.%s%s: lora_a and lora_b needed", file, l, kSite[s].path,
                            groups > 1 ? " (every group)" : "");
    }
  return true;
}
