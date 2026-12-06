/* alesha-v3's tensors (osmos/recur/adapter.h's recur_v3_open): each given exactly one role - the workspace entry's
   parts, a core step's mixer part or LoRA leaf, a coda layer's LoRA leaf, or a named unused one (dflash_bridges.*) -
   every role's shape the model's, and every part of a present bridge or LoRA there */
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

static const char *const kSitePath[RECUR_Q4X_SITES] = {
    [RECUR_LIN_QKV] = "linear_attn.in_proj_qkv",  [RECUR_LIN_Z] = "linear_attn.in_proj_z",
    [RECUR_LIN_A] = "linear_attn.in_proj_a",      [RECUR_LIN_B] = "linear_attn.in_proj_b",
    [RECUR_LIN_OUT] = "linear_attn.out_proj",     [RECUR_ATTN_Q] = "self_attn.q_proj",
    [RECUR_ATTN_K] = "self_attn.k_proj",          [RECUR_ATTN_V] = "self_attn.v_proj",
    [RECUR_ATTN_O] = "self_attn.o_proj",          [RECUR_MOE_ROUTER] = "mlp.gate",
    [RECUR_SHEXP_GATE] = "mlp.shared_expert.gate_proj", [RECUR_SHEXP_UP] = "mlp.shared_expert.up_proj",
    [RECUR_SHEXP_DOWN] = "mlp.shared_expert.down_proj",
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
  const GgufTensor *core[RECUR_CORE_MAX][RECUR_Q4X_SITES][LEAVES], *coda[CODA_MAX][RECUR_Q4X_SITES][LEAVES];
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
  for (int k = 0; k < RECUR_Q4X_SITES; k++)
  {
    const size_t n = strlen(kSitePath[k]);
    if (strncmp(s, kSitePath[k], n) || s[n] != '.')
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
static bool bridge(RecurAdapter *a, const GgufTensor *const part[RECUR_PARTS], const char *const names[RECUR_PARTS],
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
  memcpy(b->part, part, sizeof b->part);
  return true;
}

/* a LoRA's leaves at layer l: a and b both, the pass gates both (core) or neither (coda), shaped, its rank the key's */
static bool lora(RecurAdapter *a, const GgufTensor *const leaf[LEAVES], const Q4xGeometry *g, const V3Cfg *c, int l,
                 RecurQ4xSite site, bool core, uint32_t rows, char *err)
{
  const GgufTensor *any = leaf[LEAF_A] ? leaf[LEAF_A] : leaf[LEAF_B] ? leaf[LEAF_B] : leaf[LEAF_PASS] ? leaf[LEAF_PASS] : leaf[LEAF_REM];
  if (!any)
    return true;
  uint32_t in = 0, out = 0;
  if (!recur_q4x_site_on(g, site, l) || !recur_q4x_site_dims(g, site, &in, &out))
    return osmos_fail(err, "%s: layer %d is %s: no %s there", any->name, l,
                      g->recurrent[l] ? "a Gated DeltaNet" : "an attention layer", recur_q4x_site_name(site));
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
  const bool router = site == RECUR_MOE_ROUTER;
  const int64_t want = core ? (router ? c->router_rank : c->lora_rank) : (router ? c->coda_router_rank : c->coda_rank);
  if (want != V3_UNSET && (uint64_t)want != rank)
    return osmos_fail(err, "%s: rank %llu, the sidecar's %s%srank %lld", any->name, (unsigned long long)rank,
                      core ? "" : "coda_", router ? "router_lora_" : "lora_", (long long)want);
  if (a->n_lora == RECUR_LORAS_MAX)
    return osmos_fail(err, "%s: past %d LoRAs", any->name, RECUR_LORAS_MAX);
  RecurLora *r = &a->lora[a->n_lora++];
  *r = (RecurLora){.layer = l, .site = site, .core = core, .rank = (uint32_t)rank, .in = in, .out = out,
                   .scale = c->alpha / (float)rank, .a = leaf[LEAF_A], .b = leaf[LEAF_B]};
  r->pass_gate = core ? leaf[LEAF_PASS] : NULL, r->rem_gate = core ? leaf[LEAF_REM] : NULL;
  return true;
}

/* a rank key against the tensors: 0 means none of them, more means some */
static bool rank_seen(int64_t key, bool seen, const char *name, const char *file, char *err)
{
  return key == V3_UNSET || (key > 0) == seen ||
         osmos_fail(err, "%s: %s %lld, but the file has %s", file, name, (long long)key, seen ? "them" : "none");
}

bool recur_v3_map(RecurAdapter *a, const V3Cfg *c, const Q4xGeometry *g, char *err)
{
  const int core = c->core_end - c->core_start, coda = c->coda_layers;
  if (coda > CODA_MAX || c->core_end + coda > g->n_layers)
    return osmos_fail(err, "%s: coda_lora_layers %d: past the model's layers", a->sidecar, coda);
  Map *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "recur: out of memory");
  a->hc = (uint32_t)g->hc, a->d = (uint32_t)g->n_embd, a->core_start = c->core_start, a->core_end = c->core_end;
  a->cd = c->cd;
  bool ok = c->num_tensors == V3_UNSET || (size_t)c->num_tensors == a->file->n_tensors ||
            osmos_fail(err, "%s: num_tensors %lld, the file has %zu", a->sidecar, (long long)c->num_tensors,
                       a->file->n_tensors);
  for (size_t k = 0; ok && k < a->file->n_tensors; k++)
    ok = place(m, &a->file->tensors[k], c, &a->n_unused, err);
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
      ok = osmos_fail(err, "%s: mixer_layers %s layer %d, whose %s* tensors %s", a->sidecar,
                      any ? "does not list" : "lists", c->core_start + i, where, any ? "are there" : "are not");
    else if (!any && !c->mixers_given)
      ok = osmos_fail(err, "%s*: missing (no mixer_layers: a mixer every core step, the v3 default)", where);
    else if (any)
      ok = bridge(a, m->mixer[i], kMixerPart, where, RECUR_MIXER_GATED, c->core_start + i, &rows, err);
  }
  if (ok && c->max_passes != V3_UNSET && rows != (uint32_t)(c->max_passes - 1))
    ok = osmos_fail(err, "%s: max_passes %lld, the pass gates' rows %u", a->sidecar, (long long)c->max_passes, rows);
  for (int i = 0; ok && i < core; i++)
    for (int s = 0; ok && s < RECUR_Q4X_SITES; s++)
      ok = lora(a, m->core[i][s], g, c, c->core_start + i, (RecurQ4xSite)s, true, rows, err);
  for (int j = 0; ok && j < coda; j++)
    for (int s = 0; ok && s < RECUR_Q4X_SITES; s++)
      ok = lora(a, m->coda[j][s], g, c, c->core_end + j, (RecurQ4xSite)s, false, rows, err);
  bool seen[4] = {false}; /* core LoRAs, coda LoRAs, core routers, coda routers */
  for (int k = 0; k < a->n_lora; k++)
    seen[(a->lora[k].core ? 0 : 1) + (a->lora[k].site == RECUR_MOE_ROUTER ? 2 : 0)] = true;
  ok = ok && rank_seen(c->lora_rank, seen[0], "lora_rank", a->sidecar, err) &&
       rank_seen(c->coda_rank, seen[1], "coda_lora_rank", a->sidecar, err) &&
       rank_seen(c->router_rank, seen[2], "router_lora_rank", a->sidecar, err) &&
       rank_seen(c->coda_router_rank, seen[3], "coda_router_lora_rank", a->sidecar, err) &&
       rank_seen(c->lora_moe_router, seen[2] || seen[3], "lora_moe_router", a->sidecar, err);
  if (ok && c->entry_rank != V3_UNSET && (uint32_t)c->entry_rank != a->bridge[0].rank)
    ok = osmos_fail(err, "%s: entry_rank %lld, workspace_entry.entry_a's %u", a->sidecar, (long long)c->entry_rank,
                    a->bridge[0].rank);
  for (int k = 1; ok && k < a->n_bridges; k++)
    if (c->mixer_rank != V3_UNSET && (uint32_t)c->mixer_rank != a->bridge[k].rank)
      ok = osmos_fail(err, "%s: mixer_rank %lld, layer %d's mixer's %u", a->sidecar, (long long)c->mixer_rank,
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
