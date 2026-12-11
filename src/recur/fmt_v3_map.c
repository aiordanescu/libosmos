/* alesha-v3's tensors (recur_v3_read): each given exactly one role - the workspace entry's
   parts, a core step's mixer part or LoRA leaf, a coda layer's LoRA leaf, or a named unused one (dflash_bridges.*) -
   every role's shape the model's (its sites, on the layer's kind), and every part of a present bridge or LoRA there */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fmt_v3.h"

#define LEAF_A 0
#define LEAF_B 1
#define LEAF_PASS 2
#define LEAF_REM 3
#define LEAVES 4
#define CODA_MAX RECUR_CORE_MAX /* a coda's adapted layers at most */
#define V3_SITES 13
#define V3_ROUTER 9 /* mlp.gate's index below */

/* the HF projections alesha-v3 adapts, and the canonical site each is (the model's RecurSite by that name) */
static const char *const kSitePath[V3_SITES][2] = {
    {"linear_attn.in_proj_qkv", "lin.qkv"},  {"linear_attn.in_proj_z", "lin.z"},
    {"linear_attn.in_proj_a", "lin.a"},      {"linear_attn.in_proj_b", "lin.b"},
    {"linear_attn.out_proj", "lin.out"},     {"self_attn.q_proj", "attn.q"},
    {"self_attn.k_proj", "attn.k"},          {"self_attn.v_proj", "attn.v"},
    {"self_attn.o_proj", "attn.o"},          {"mlp.gate", "moe.router"},
    {"mlp.shared_expert.gate_proj", "shexp.gate"}, {"mlp.shared_expert.up_proj", "shexp.up"},
    {"mlp.shared_expert.down_proj", "shexp.down"},
};
static const char *const kLeaf[LEAVES] = {"lora_a", "lora_b", "pass_delta", "rem_delta"};

/* the entry's and a mixer's parts by their v3 names (NULL: none of that kind) */
static const char *const kEntryPart[RECUR_PARTS] = {
    [RECUR_NORM1] = "norm_s.weight", [RECUR_NORM2] = "norm_a.weight", [RECUR_A] = "entry_a", [RECUR_B] = "entry_b",
    [RECUR_G1] = "g_state_base",     [RECUR_G1_PASS] = "g_state_pass", [RECUR_G1_REM] = "g_state_rem",
    [RECUR_G2] = "g_mix_base",       [RECUR_G2_PASS] = "g_mix_pass",   [RECUR_G2_REM] = "g_mix_rem",
};
static const char *const kMixerPart[RECUR_PARTS] = {
    [RECUR_NORM1] = "norm.weight", [RECUR_A] = "mix_a",            [RECUR_B] = "mix_b",
    [RECUR_G1] = "delta_kappa",    [RECUR_G1_PASS] = "dkappa_pass", [RECUR_G1_REM] = "dkappa_rem",
    [RECUR_G2] = "gamma",          [RECUR_G2_PASS] = "gamma_pass",  [RECUR_G2_REM] = "gamma_rem",
};

typedef struct Map
{
  const GgufTensor *entry[RECUR_PARTS], *mixer[RECUR_CORE_MAX][RECUR_PARTS];
  const GgufTensor *core[RECUR_CORE_MAX][V3_SITES][LEAVES], *coda[CODA_MAX][V3_SITES][LEAVES];
} Map;

static bool part_of(const char *const names[RECUR_PARTS], const char *s, int *part)
{
  for (int p = 0; p < RECUR_PARTS; p++)
    if (names[p] && !strcmp(s, names[p]))
      return *part = p, true;
  return false;
}

/* "<site path>.<leaf>" */
static bool site_leaf(const char *s, int *site, int *leaf)
{
  for (int k = 0; k < V3_SITES; k++)
  {
    const size_t n = strlen(kSitePath[k][0]);
    if (strncmp(s, kSitePath[k][0], n) || s[n] != '.')
      continue;
    for (int f = 0; f < LEAVES; f++)
      if (!strcmp(s + n + 1, kLeaf[f]))
        return *site = k, *leaf = f, true;
  }
  return false;
}

static bool claim(const GgufTensor **slot, const GgufTensor *t, char *err)
{
  if (*slot)
    return osmos_fail(err, "%s: given twice", t->name);
  *slot = t;
  return true;
}

/* one tensor's role, by its name */
static bool place(Map *m, const GgufTensor *t, const V3Cfg *c, int *unused, char *err)
{
  const char *s = t->name;
  int i = 0, part = 0, site = 0, leaf = 0;
  const int core = c->core_end - c->core_start;
  if (!strncmp(s, "dflash_bridges.", 15))
    return ++*unused, true;
  if (!strncmp(s, "workspace_entry.", 16) && part_of(kEntryPart, s + 16, &part))
    return claim(&m->entry[part], t, err);
  if (!strncmp(s, "core_steps.", 11))
  {
    const char *p = s + 11;
    if (!recur_index(&p, core - 1, &i))
      return osmos_fail(err, "%s: not a core step of the core's %d", s, core);
    if (!strncmp(p, ".mixer.", 7) && part_of(kMixerPart, p + 7, &part))
      return claim(&m->mixer[i][part], t, err);
    if (!strncmp(p, ".layer.", 7) && site_leaf(p + 7, &site, &leaf))
      return claim(&m->core[i][site][leaf], t, err);
  }
  if (!strncmp(s, "coda.", 5))
  {
    const char *p = s + 5;
    if (!recur_index(&p, c->coda_layers - 1, &i))
      return osmos_fail(err, "%s: not one of the coda's %d adapted layers (coda_lora_layers)", s, c->coda_layers);
    if (*p == '.' && site_leaf(p + 1, &site, &leaf) && leaf <= LEAF_B)
      return claim(&m->coda[i][site][leaf], t, err);
  }
  return osmos_fail(err, "%s: not a tensor of alesha-v3 this build reads", s);
}

/* t's torch shape [d0] or [d0, d1], else refused naming both shapes and what the wanted one is */
static bool shaped(const GgufTensor *t, uint32_t n_dims, uint64_t d0, uint64_t d1, const char *what, char *err)
{
  const uint64_t s[2] = {d0, d1};
  char buf[64], want[64];
  if (n_dims == 1)
    snprintf(want, sizeof want, "[%llu]", (unsigned long long)d0);
  else
    snprintf(want, sizeof want, "[%llu, %llu]", (unsigned long long)d0, (unsigned long long)d1);
  return recur_shape(t, n_dims, s) ||
         osmos_fail(err, "%s: %s, not %s (%s)", t->name, recur_shape_str(t, buf), want, what);
}

static bool pow2_rank(uint64_t r) { return r >= 1 && r <= RECUR_RANK_MAX && !(r & (r - 1)); }

/* a bridge's parts: every one its kind has, shaped; rank from A, rows from the first pass part */
static bool bridge(RecurSpec *a, const GgufTensor *const part[RECUR_PARTS], const char *const names[RECUR_PARTS],
                   const char *where, RecurBridgeKind kind, int layer, uint32_t *rows, char *err)
{
  const uint64_t D = (uint64_t)a->hc * a->d;
  for (int p = 0; p < RECUR_PARTS; p++)
    if (names[p] && !part[p])
      return osmos_fail(err, "%s%s: missing", where, names[p]);
  const uint64_t rank = part[RECUR_A]->n_dims == 2 ? part[RECUR_A]->dims[1] : 0;
  const uint64_t in = kind == RECUR_ENTRY_GATED ? 2 * D : D;
  if (!pow2_rank(rank))
    return osmos_fail(err, "%s%s: rank %llu: a power of two to %d", where, names[RECUR_A], (unsigned long long)rank,
                      RECUR_RANK_MAX);
  if (!shaped(part[RECUR_A], 2, rank, in, "rank, the bridge's input", err) ||
      !shaped(part[RECUR_B], 2, D, rank, "[hc hidden, rank]", err))
    return false;
  if (!*rows)
    *rows = part[RECUR_G1_PASS]->n_dims == 2 ? (uint32_t)part[RECUR_G1_PASS]->dims[1] : 0;
  for (int p = 0; p < RECUR_PARTS; p++)
  {
    const bool pass = p == RECUR_G1_PASS || p == RECUR_G1_REM || p == RECUR_G2_PASS || p == RECUR_G2_REM;
    if (!names[p] || p == RECUR_A || p == RECUR_B)
      continue;
    if (pass ? !*rows || !shaped(part[p], 2, *rows, D, "[the pass rows, hc hidden]", err)
             : !shaped(part[p], 1, D, 0, "[hc hidden]", err))
      return pass && !*rows ? osmos_fail(err, "%s%s: no pass rows", where, names[p]) : false;
  }
  if (a->n_bridges == RECUR_BRIDGES_MAX)
    return osmos_fail(err, "%s: past %d bridges", where, RECUR_BRIDGES_MAX);
  RecurBridge *b = &a->bridge[a->n_bridges++];
  b->kind = kind, b->layer = layer, b->after = false, b->rank = (uint32_t)rank, b->in = (uint32_t)in, b->rows = *rows;
  b->n_slots = 1;
  for (int p = 0; p < RECUR_PARTS; p++)
    b->part[0][p] = (RecurTensor){part[p] ? a->file[0] : NULL, part[p]};
  return true;
}

/* a LoRA's leaves at layer l: a and b both, the pass gates both (core) or neither (coda), shaped, its rank the key's */
static bool lora(RecurSpec *a, const GgufTensor *const leaf[LEAVES], const RecurModel *m, const V3Cfg *c, int l,
                 int site, bool core, uint32_t rows, char *err)
{
  const GgufTensor *any = leaf[LEAF_A] ? leaf[LEAF_A] : leaf[LEAF_B] ? leaf[LEAF_B] : leaf[LEAF_PASS] ? leaf[LEAF_PASS] : leaf[LEAF_REM];
  if (!any)
    return true;
  const int k = recur_site_of(m, kSitePath[site][1]);
  if (k < 0 || m->site[k].groups != 1)
    return osmos_fail(err, "%s: %s: not a site of this model (%s)", any->name, kSitePath[site][1], m->arch);
  if (!recur_site_on(m, (uint32_t)k, l))
    return osmos_fail(err, "%s: layer %d is %s: no %s there", any->name, l,
                      m->kind[l] & RECUR_KIND_RECURRENT ? "a Gated DeltaNet" : "an attention layer",
                      kSitePath[site][1]);
  const uint32_t in = m->site[k].in, out = m->site[k].out;
  for (int f = 0; f < (core ? LEAVES : 2); f++)
    if (!leaf[f])
      return osmos_fail(err, "%s: its %s is missing", any->name, kLeaf[f]);
  const uint64_t rank = leaf[LEAF_A]->n_dims == 2 ? leaf[LEAF_A]->dims[1] : 0;
  if (!pow2_rank(rank) || !shaped(leaf[LEAF_A], 2, rank, in, "[rank, the projection's input]", err) ||
      !shaped(leaf[LEAF_B], 2, out, rank, "[the projection's output, rank]", err) ||
      (core && (!shaped(leaf[LEAF_PASS], 2, rows, rank, "[the pass rows, rank]", err) ||
                !shaped(leaf[LEAF_REM], 2, rows, rank, "[the pass rows, rank]", err))))
    return pow2_rank(rank) ? false : osmos_fail(err, "%s: rank %llu: a power of two to %d", any->name,
                                                (unsigned long long)rank, RECUR_RANK_MAX);
  const bool router = site == V3_ROUTER;
  const int64_t want = core ? (router ? c->router_rank : c->lora_rank) : (router ? c->coda_router_rank : c->coda_rank);
  if (want != V3_UNSET && (uint64_t)want != rank)
    return osmos_fail(err, "%s: rank %llu, the sidecar's %s%srank %lld", any->name, (unsigned long long)rank,
                      core ? "" : "coda_", router ? "router_lora_" : "lora_", (long long)want);
  if (a->n_lora == RECUR_LORAS_MAX)
    return osmos_fail(err, "%s: past %d LoRAs", any->name, RECUR_LORAS_MAX);
  RecurLora *r = &a->lora[a->n_lora++];
  const Gguf *f = a->file[0];
  *r = (RecurLora){.layer = l, .site = (uint32_t)k, .coda = !core, .rank = (uint32_t)rank, .groups = 1,
                   .scale = c->alpha / (float)rank};
  r->a[0] = (RecurTensor){f, leaf[LEAF_A]}, r->b[0] = (RecurTensor){f, leaf[LEAF_B]};
  if (core)
    r->pass_gate = (RecurTensor){f, leaf[LEAF_PASS]}, r->rem_gate = (RecurTensor){f, leaf[LEAF_REM]};
  a->adapted[l] = true;
  return true;
}

/* a rank key against the tensors: 0 means none of them, more means some */
static bool rank_seen(int64_t key, bool seen, const char *name, const char *file, char *err)
{
  return key == V3_UNSET || (key > 0) == seen ||
         osmos_fail(err, "%s: %s %lld, but the file has %s", file, name, (long long)key, seen ? "them" : "none");
}

bool recur_v3_map(RecurSpec *a, const RecurModel *model, const V3Cfg *c, const char *file, char *err)
{
  const int core = c->core_end - c->core_start, coda = c->coda_layers;
  const Gguf *f = a->file[0];
  if (coda > CODA_MAX || c->core_end + coda > model->n_layers)
    return osmos_fail(err, "%s: coda_lora_layers %d: past the model's layers", file, coda);
  Map *m = calloc(1, sizeof *m);
  if (!m || !(a->lora = calloc(RECUR_LORAS_MAX, sizeof *a->lora)))
    return free(m), osmos_fail(err, "recur: out of memory");
  a->hc = model->hc, a->d = model->d, a->core_start = c->core_start, a->core_end = c->core_end;
  a->cd = c->cd;
  bool ok = c->num_tensors == V3_UNSET || (size_t)c->num_tensors == f->n_tensors ||
            osmos_fail(err, "%s: num_tensors %lld, the file has %zu", file, (long long)c->num_tensors, f->n_tensors);
  for (size_t k = 0; ok && k < f->n_tensors; k++)
    ok = place(m, &f->tensors[k], c, &a->n_unused, err);
  a->unused_as = a->n_unused ? "dflash_bridges.*" : NULL; /* (Flash-Next's DFlash2 bridges, not wired: q4x_recur_make
                                                              refuses a drafter's taps beside them) */
  uint32_t rows = 0;
  ok = ok && bridge(a, m->entry, kEntryPart, "workspace_entry.", RECUR_ENTRY_GATED, c->core_start, &rows, err);
  for (int i = 0; ok && i < core; i++)
  {
    bool any = false;
    for (int p = 0; p < RECUR_PARTS; p++)
      any = any || m->mixer[i][p];
    char where[64];
    snprintf(where, sizeof where, "core_steps.%d.mixer.", i);
    if (c->mixers_given && any != c->mixer_on[i])
      ok = osmos_fail(err, "%s: mixer_layers %s layer %d, whose %s* tensors %s", file,
                      any ? "does not list" : "lists", c->core_start + i, where, any ? "are there" : "are not");
    else if (!any && !c->mixers_given)
      ok = osmos_fail(err, "%s*: missing (no mixer_layers: a mixer every core step, the v3 default)", where);
    else if (any)
      ok = bridge(a, m->mixer[i], kMixerPart, where, RECUR_MIXER_GATED, c->core_start + i, &rows, err);
  }
  if (ok && c->max_passes != V3_UNSET && rows != (uint32_t)(c->max_passes - 1))
    ok = osmos_fail(err, "%s: max_passes %lld, the pass gates' rows %u", file, (long long)c->max_passes, rows);
  for (int i = 0; ok && i < core; i++)
    for (int s = 0; ok && s < V3_SITES; s++)
      ok = lora(a, m->core[i][s], model, c, c->core_start + i, s, true, rows, err);
  for (int j = 0; ok && j < coda; j++)
    for (int s = 0; ok && s < V3_SITES; s++)
      ok = lora(a, m->coda[j][s], model, c, c->core_end + j, s, false, rows, err);
  bool seen[4] = {false}; /* core LoRAs, coda LoRAs, core routers, coda routers */
  const int router = recur_site_of(model, kSitePath[V3_ROUTER][1]);
  for (int k = 0; k < a->n_lora; k++)
    seen[(a->lora[k].coda ? 1 : 0) + ((int)a->lora[k].site == router ? 2 : 0)] = true;
  ok = ok && rank_seen(c->lora_rank, seen[0], "lora_rank", file, err) &&
       rank_seen(c->coda_rank, seen[1], "coda_lora_rank", file, err) &&
       rank_seen(c->router_rank, seen[2], "router_lora_rank", file, err) &&
       rank_seen(c->coda_router_rank, seen[3], "coda_router_lora_rank", file, err) &&
       rank_seen(c->lora_moe_router, seen[2] || seen[3], "lora_moe_router", file, err);
  if (ok && c->entry_rank != V3_UNSET && (uint32_t)c->entry_rank != a->bridge[0].rank)
    ok = osmos_fail(err, "%s: entry_rank %lld, workspace_entry.entry_a's %u", file, (long long)c->entry_rank,
                    a->bridge[0].rank);
  for (int k = 1; ok && k < a->n_bridges; k++)
    if (c->mixer_rank != V3_UNSET && (uint32_t)c->mixer_rank != a->bridge[k].rank)
      ok = osmos_fail(err, "%s: mixer_rank %lld, layer %d's mixer's %u", file, (long long)c->mixer_rank,
                      a->bridge[k].layer, a->bridge[k].rank);
  free(m);
  if (!ok)
    return false;
  /* the forms: v3's entry passes g_state through tanh, g_mix only with delta_rms_match; its mixers both, then */
  for (int k = 0; k < a->n_bridges; k++)
  {
    RecurBridge *b = &a->bridge[k];
    b->s_hat_rms = c->s_hat_rms, b->delta_rms = c->delta_rms;
    b->tanh_g1 = b->kind == RECUR_ENTRY_GATED || c->delta_rms, b->tanh_g2 = c->delta_rms;
  }
  const int64_t mtp = c->max_trained != V3_UNSET ? c->max_trained : (c->max_passes != V3_UNSET ? c->max_passes : 8) + 1;
  a->slot_cap = (int)(mtp - 2 < (int64_t)rows - 1 ? mtp - 2 : (int64_t)rows - 1);
  a->slot_cap = a->slot_cap < 0 ? 0 : a->slot_cap;
  a->trained = c->trained != V3_UNSET ? c->trained : (int)(mtp < RECUR_PASSES_MAX ? mtp : RECUR_PASSES_MAX);
  return true;
}
