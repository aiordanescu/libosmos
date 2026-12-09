/* Loop4-HC v3.0 (osmos/recur/spec.h's recur_spec_open): 0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B's sidecar, every key
   allowlisted, and its 16 entry and 15 a mixer tensors by name and shape (loop4hc/modules.py's parameters) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/gpu/recur_bridge_ops.h"
#include "recur_impl.h"

#define SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define L4HC_VERSION "loop4-hc-v3.0-zero-lora"
#define L4HC_TAG 0x524355524c340000ull /* "RCURL4": the identity's seed (its low 16 bits T and the reference's) */

static const RecurKey kKeys[] = {
    {"version", RECUR_KEY_USED, L4HC_VERSION},
    {"num_hidden_layers", RECUR_KEY_CHECKED, "the model's"},
    {"hidden_size", RECUR_KEY_CHECKED, "the model's"},
    {"hc_count", RECUR_KEY_CHECKED, "the model's"},
    {"num_experts", RECUR_KEY_CHECKED, "the model's"},
    {"core_start", RECUR_KEY_USED, ""},
    {"core_end", RECUR_KEY_USED, ""},
    {"mixer_layers", RECUR_KEY_USED, "the layers a mixer runs after"},
    {"entry_rank", RECUR_KEY_CHECKED, "the entry's tensors"},
    {"mixer_rank", RECUR_KEY_CHECKED, "the mixers' tensors"},
    {"query_dim", RECUR_KEY_CHECKED, "64"},
    {"max_trained_passes", RECUR_KEY_USED, "the pass rows + 1"},
    {"rms_eps", RECUR_KEY_CHECKED, "1e-6"},
    {"lora_rank", RECUR_KEY_CHECKED, "0: the zero-LoRA export"},
    {"coda_lora_rank", RECUR_KEY_CHECKED, "0: the zero-LoRA export"},
    {"router_lora_rank", RECUR_KEY_CHECKED, "0: the zero-LoRA export"},
    {"per_pass_conditioning", RECUR_KEY_CHECKED, "true"},
    {"loop_cd_omega", RECUR_KEY_USED, "LoopCD's default"},
    {"base_model_id", RECUR_KEY_INFO, "the model's id: layers, widths and experts check the model"},
    {"anchor_logit_init", RECUR_KEY_INFO, "the bias's value at initialization; the tensor holds the trained one"},
    {"coda_lora_layers", RECUR_KEY_INFO, "the coda's LoRA layers: every LoRA rank is 0"},
    {"lora_alpha", RECUR_KEY_INFO, "a LoRA scale: every LoRA rank is 0"},
    {"router_lora_alpha", RECUR_KEY_INFO, "a LoRA scale: every LoRA rank is 0"},
};

typedef struct L4Part
{
  RecurPart part;
  const char *entry, *mixer; /* its name in each (NULL: not in that one) */
  int shape;                 /* 0 [hc][d][q], 1 [rows][hc][q], 2 [hc], 3 [rows][hc], 4 [hc][d], 5 [rows][hc][d], 6 A, 7 B */
} L4Part;

static const L4Part kPart[] = {
    {RECUR_Q_PROJ, "q_proj", "q_proj", 0},           {RECUR_K_PROJ, "k_proj", "k_proj", 0},
    {RECUR_Q_PASS, "q_pass_emb", "q_pass_emb", 1},   {RECUR_Q_REM, "q_rem_emb", "q_rem_emb", 1},
    {RECUR_BIAS0, "anchor_logit_bias", "self_logit_bias", 2}, {RECUR_SLOT_BIAS, "slot_bias", "slot_bias", 3},
    {RECUR_G1, "g_open_base", "g_state_base", 4},    {RECUR_G1_PASS, "g_open_pass", "g_state_pass", 5},
    {RECUR_G1_REM, "g_open_rem", "g_state_rem", 5},  {RECUR_G2, "g_mix_base", "gamma_base", 4},
    {RECUR_G2_PASS, "g_mix_pass", "gamma_pass", 5},  {RECUR_G2_REM, "g_mix_rem", "gamma_rem", 5},
    {RECUR_NORM1, "norm_s.weight", "norm.weight", 4}, {RECUR_NORM2, "norm_a.weight", NULL, 4},
    {RECUR_A, "entry_a", "mix_a", 6},                {RECUR_B, "entry_b", "mix_b", 7},
};

typedef struct L4Cfg
{
  int64_t rank_entry, rank_mixer, rows;
  int n_mixers, mixer[RECUR_CORE_MAX];
} L4Cfg;

static bool need_int(const Json *o, const char *key, int64_t lo, int64_t hi, int64_t *v, const char *file, char *err)
{
  bool have = false;
  return recur_key_int(o, key, &have, lo, hi, v, file, err) && (have || osmos_fail(err, "%s: %s: missing", file, key));
}

static bool sidecar(const Json *o, const RecurModel *m, const char *file, RecurSpec *a, L4Cfg *c, char *err)
{
  if (!recur_keys_allowed(o, kKeys, SIZE(kKeys), NULL, 0, file, "", err))
    return false;
  const char *ver = json_str(o, "version");
  if (!ver || strcmp(ver, L4HC_VERSION))
    return osmos_fail(err, "%s: version: %s", file, L4HC_VERSION);
  int64_t v = 0, cs = 0, ce = 0, qd = 0, mt = 0;
  if (!need_int(o, "num_hidden_layers", m->n_layers, m->n_layers, &v, file, err) ||
      !need_int(o, "hidden_size", m->d, m->d, &v, file, err) || !need_int(o, "hc_count", m->hc, m->hc, &v, file, err) ||
      !need_int(o, "num_experts", m->n_experts, m->n_experts, &v, file, err))
    return false; /* the range is the model's value alone: a mismatch reads "an integer N .. N" */
  if (!need_int(o, "core_start", 1, m->n_layers - 1, &cs, file, err) ||
      !need_int(o, "core_end", cs + 1, cs + RECUR_CORE_MAX < m->n_layers ? cs + RECUR_CORE_MAX : m->n_layers, &ce,
                file, err) ||
      !need_int(o, "query_dim", RECUR_QUERY, RECUR_QUERY, &qd, file, err) ||
      !need_int(o, "max_trained_passes", 2, RECUR_PASSES_MAX + 1, &mt, file, err) ||
      !need_int(o, "entry_rank", 1, RECUR_RANK_MAX, &c->rank_entry, file, err) ||
      !need_int(o, "mixer_rank", 1, RECUR_RANK_MAX, &c->rank_mixer, file, err))
    return false;
  char why[OSMOS_ERR] = "";
  if (m->repeatable && !m->repeatable(m->fam, (int)cs, (int)ce, why))
    return osmos_fail(err, "%s: core [%lld, %lld): %s", file, (long long)cs, (long long)ce, why);
  for (const char *const *k = (const char *const[]){"lora_rank", "coda_lora_rank", "router_lora_rank", NULL}; *k; k++)
    if (!need_int(o, *k, 0, 0, &v, file, err))
      return false;
  bool have = false, pp = true;
  double eps = 0, omega = 0;
  if (!recur_key_num(o, "rms_eps", &have, &eps, file, err) || !have || fabs(eps - (double)RECUR_EPS) > 1e-12)
    return have ? osmos_fail(err, "%s: rms_eps %g: only 1e-6 is implemented", file, eps)
                : osmos_fail(err, "%s: rms_eps: missing", file);
  if (!recur_key_bool(o, "per_pass_conditioning", &have, &pp, file, err) || (have && !pp))
    return have ? osmos_fail(err, "%s: per_pass_conditioning false: not implemented", file) : false;
  if (!recur_key_num(o, "loop_cd_omega", &have, &omega, file, err))
    return false;
  const Json *ml = json_get(o, "mixer_layers");
  if (!ml || ml->type != JSON_ARRAY || !ml->n || ml->n > RECUR_CORE_MAX)
    return osmos_fail(err, "%s: mixer_layers: a non-empty array of core layers", file);
  for (size_t i = 0; i < ml->n; i++)
  {
    const Json *e = ml->item[i];
    const int l = e->type == JSON_INT && strlen(e->s) < 10 ? (int)atoll(e->s) : -1;
    if (l < cs || l >= ce || (i && l <= c->mixer[i - 1]))
      return osmos_fail(err, "%s: mixer_layers: core layers ascending, each in %lld .. %lld", file, (long long)cs,
                        (long long)ce - 1);
    c->mixer[c->n_mixers++] = l;
  }
  a->core_start = (int)cs, a->core_end = (int)ce, a->trained = (int)mt, a->slot_cap = (int)mt - 2;
  c->rows = mt - 1;
  a->cd = (RecurCd){.omega = have ? (float)omega : 0.0f, .ref_first = true, .rms = RECUR_CD_RMS_STREAM};
  a->prompt_split_ok = true, a->query = RECUR_QUERY;
  return true;
}

/* a part's torch shape */
static void shape_of(int kind, const RecurSpec *a, int64_t rows, int64_t rank, bool entry, uint32_t *nd,
                     uint64_t s[3])
{
  const uint64_t HC = a->hc, d = a->d, Q = RECUR_QUERY, D = HC * d;
  switch (kind)
  {
  case 0: *nd = 3, s[0] = HC, s[1] = d, s[2] = Q; break;
  case 1: *nd = 3, s[0] = (uint64_t)rows, s[1] = HC, s[2] = Q; break;
  case 2: *nd = 1, s[0] = HC; break;
  case 3: *nd = 2, s[0] = (uint64_t)rows, s[1] = HC; break;
  case 4: *nd = 2, s[0] = HC, s[1] = d; break;
  case 5: *nd = 3, s[0] = (uint64_t)rows, s[1] = HC, s[2] = d; break;
  case 6: *nd = 2, s[0] = (uint64_t)rank, s[1] = entry ? 2 * D : D; break;
  default: *nd = 2, s[0] = D, s[1] = (uint64_t)rank; break;
  }
}

/* one bridge: every part by name and shape (the prefix's tensors only; extras are found by the caller's count) */
static bool bridge(RecurSpec *a, const L4Cfg *c, bool entry, int layer, int *claimed, const char *file, char *err)
{
  char pfx[64], name[128], have[64], want[64];
  if (entry)
    snprintf(pfx, sizeof pfx, "workspace_entry.");
  else
    snprintf(pfx, sizeof pfx, "cross_pass_mixers.%d.", layer);
  RecurBridge *b = &a->bridge[a->n_bridges++];
  const int64_t rank = entry ? c->rank_entry : c->rank_mixer;
  *b = (RecurBridge){.kind = entry ? RECUR_ENTRY_HIST : RECUR_MIXER_HIST, .layer = layer, .after = !entry,
                     .rank = (uint32_t)rank, .rows = (uint32_t)c->rows, .s_hat_rms = false, .delta_rms = true,
                     .tanh_g1 = true, .tanh_g2 = true, .norm_offset = true};
  b->in = (entry ? 2 : 1) * a->hc * a->d, b->n_slots = 1;
  if (rank & (rank - 1))
    return osmos_fail(err, "%s: %s_rank %lld: a power of two", file, entry ? "entry" : "mixer", (long long)rank);
  for (size_t k = 0; k < SIZE(kPart); k++)
  {
    const char *leaf = entry ? kPart[k].entry : kPart[k].mixer;
    if (!leaf)
      continue;
    snprintf(name, sizeof name, "%s%s", pfx, leaf);
    const GgufTensor *t = gguf_tensor(a->file[0], name);
    if (!t)
      return osmos_fail(err, "%s: missing", name);
    uint32_t nd = 0;
    uint64_t s[3] = {0};
    shape_of(kPart[k].shape, a, c->rows, rank, entry, &nd, s);
    if (!recur_shape(t, nd, s))
    {
      int at = snprintf(want, sizeof want, "[");
      for (uint32_t i = 0; i < nd; i++)
        at += snprintf(want + at, sizeof want - at, "%s%llu", i ? ", " : "", (unsigned long long)s[i]);
      snprintf(want + at, sizeof want - at, "]");
      return osmos_fail(err, "%s: %s, not %s", name, recur_shape_str(t, have), want);
    }
    b->part[0][kPart[k].part] = (RecurTensor){a->file[0], t};
    ++*claimed;
  }
  return true;
}

bool recur_l4hc_read(RecurSpec *s, const RecurModel *m, const char *st_path, char *err)
{
  char name[RECUR_PATH_MAX], side[RECUR_PATH_MAX], file[RECUR_PATH_MAX];
  Json *root = recur_sidecar(s, st_path, name, side, err);
  if (!root)
    return false;
  L4Cfg c = {0};
  s->hc = m->hc, s->d = m->d;
  bool ok = recur_join(file, s->dir, side, err) && sidecar(root, m, file, s, &c, err);
  json_free(root);
  if (!ok || !recur_open_st(s, s->dir, name, err))
    return false;
  if (strlen(name) >= RECUR_NAME_MAX || strlen(side) >= RECUR_NAME_MAX)
    return osmos_fail(err, "%s: a file name past %d bytes", st_path, RECUR_NAME_MAX - 1);
  s->format = RECUR_FMT_L4HC, s->tag = L4HC_TAG, s->n_ident = 2;
  snprintf(s->version, sizeof s->version, L4HC_VERSION);
  snprintf(s->ident[0], RECUR_NAME_MAX, "%.*s", RECUR_NAME_MAX - 1, name); /* (both checked to fit, above) */
  snprintf(s->ident[1], RECUR_NAME_MAX, "%.*s", RECUR_NAME_MAX - 1, side);
  const Gguf *f = s->file[0];
  int claimed = 0;
  ok = bridge(s, &c, true, s->core_start, &claimed, file, err);
  for (int i = 0; ok && i < c.n_mixers; i++)
    ok = bridge(s, &c, false, c.mixer[i], &claimed, file, err);
  if (ok && (size_t)claimed != f->n_tensors)
    for (size_t k = 0; ok && k < f->n_tensors; k++)
    {
      bool known = false;
      for (int b = 0; !known && b < s->n_bridges; b++)
        for (int p = 0; !known && p < RECUR_PARTS; p++)
          known = s->bridge[b].part[0][p].t == &f->tensors[k];
      if (!known)
        ok = osmos_fail(err, "%s: not a tensor of Loop4-HC v3.0 (for these mixer_layers)", f->tensors[k].name);
    }
  return ok;
}
