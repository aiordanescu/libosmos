/* R5-A's adapter (sushi-dsv41-loop-v1, jasontitus/dsv41-loop-eval's export of sliderforthewin's
   Looped-DeepSeek-V4.1-Flash) into a RecurSpec: loop.json and each part's adapter_config.json, every key allowlisted
   and checked against the model, then the three safetensors files (fmt_r5a_map.c) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "recur_impl.h"

#define R5A_FORMAT "sushi-dsv41-loop-v1"
#define R5A_TAG 0x4c4f4f5035410000ull /* "LOOP5A": #93's, so a state's identity is the one it had there */

/* loop.json's keys: used; checked against the model (hidden, hc_mult) or for the one value this build implements
   (control, delta_rms_match, lora_round); informational - the exporter's notes, no math of the adapter's (entry: the
   formula in words, *_sha256, source, zero_gates: the gates' values are read, not this note of them) */
static const char *const kLoopKeys[] = {"format", "core", "coda", "passes", "entry_rank", "lora_rank", "lora_scale",
                                        "adapters", "coda_lora_layers", "hidden", "hc_mult", "control",
                                        "delta_rms_match", "lora_round", "entry", "entry_sha256", "source",
                                        "zero_gates", NULL};
static const char *const kAdaptersKeys[] = {"core", "coda", NULL};
static const char *const kPartKeys[] = {"layers", "targets", "adapter_sha256", NULL};
/* adapter_config.json's: used and checked; the trainer's notes (activation_*, adapter_sha256, base_identity,
   engine_semantics, format: the exporter's, max_seq_length, training) */
static const char *const kConfigKeys[] = {"rank", "alpha", "wo_a_groups", "adapter_layers", "targets",
                                          "expert_adapter_layers", "activation_mode", "activation_quantization",
                                          "adapter_sha256", "base_identity", "engine_semantics", "format",
                                          "max_seq_length", "training", NULL};
static const char *const kIdent[] = {"loop.json", "entry.safetensors", "core/adapter.safetensors",
                                     "core/adapter_config.json", "coda/adapter.safetensors", "coda/adapter_config.json"};

static bool pow2_rank(int64_t r) { return r >= 1 && r <= RECUR_RANK_MAX && !(r & (r - 1)); }

/* a part (core/ or coda/): its adapter_config.json agreeing with loop.json, then its tensors */
static bool part(RecurSpec *s, const RecurModel *m, const char *name, const Json *spec, int rank, float scale,
                 char *err)
{
  const char *dir = s->dir;
  char sub[RECUR_PATH_MAX], cfg_name[RECUR_PATH_MAX], key[32];
  if (!recur_join(sub, dir, name, err) || !recur_join(cfg_name, sub, "adapter_config.json", err))
    return false;
  bool layers[RECUR_LAYERS_MAX] = {false}, cfg_layers[RECUR_LAYERS_MAX] = {false};
  int n = 0, cn = 0;
  snprintf(key, sizeof key, "adapters.%s", name);
  if (!spec || spec->type != JSON_OBJECT)
    return osmos_fail(err, "%s/loop.json: %s: an object (layers, targets)", dir, key);
  if (!recur_keys(spec, kPartKeys, "loop.json", R5A_FORMAT, err))
    return false;
  const bool core = !strcmp(name, "core");
  const int lo = core ? s->core_start : s->core_end, hi = core ? s->core_end : m->n_layers;
  if (!recur_jlayers(json_get(spec, "layers"), lo, hi, layers, &n, "loop.json",
                     core ? "adapters.core.layers" : "adapters.coda.layers", err) ||
      !recur_r5a_targets(json_get(spec, "targets"), "loop.json", core ? "adapters.core.targets"
                                                                      : "adapters.coda.targets", err))
    return false;
  if (core && n != s->core_end - s->core_start)
    return osmos_fail(err, "%s/loop.json: adapters.core.layers: the core's every layer", dir);
  Json *c = recur_read_json(sub, "adapter_config.json", err);
  if (!c)
    return false;
  int64_t r = 0, groups = 0;
  double alpha = 0;
  const Json *ex = json_get(c, "expert_adapter_layers");
  const int oa = recur_site_of(m, "attn.o_a");
  bool ok = recur_keys(c, kConfigKeys, cfg_name, R5A_FORMAT, err) &&
            recur_jint(c, "rank", 1, RECUR_RANK_MAX, &r, cfg_name, err) && recur_jnum(c, "alpha", &alpha, cfg_name, err) &&
            recur_jint(c, "wo_a_groups", 1, RECUR_GROUPS_MAX, &groups, cfg_name, err) &&
            recur_jlayers(json_get(c, "adapter_layers"), lo, hi, cfg_layers, &cn, cfg_name, "adapter_layers", err) &&
            recur_r5a_targets(json_get(c, "targets"), cfg_name, "targets", err);
  if (ok && r != rank)
    ok = osmos_fail(err, "%s: rank: %lld, loop.json's lora_rank %d", cfg_name, (long long)r, rank);
  if (ok && (float)(alpha / (double)r) != scale)
    ok = osmos_fail(err, "%s: alpha / rank: %g, loop.json's lora_scale %g", cfg_name, alpha / (double)r, scale);
  if (ok && groups != (int64_t)m->site[oa].groups)
    ok = osmos_fail(err, "%s: wo_a_groups: %lld, the model's %u", cfg_name, (long long)groups, m->site[oa].groups);
  if (ok && memcmp(layers, cfg_layers, sizeof layers))
    ok = osmos_fail(err, "%s: adapter_layers: not loop.json's adapters.%s.layers", cfg_name, name);
  if (ok && ex && (ex->type != JSON_ARRAY || ex->n))
    ok = osmos_fail(err, "%s: expert_adapter_layers: routed experts adapted - not what this build implements", cfg_name);
  json_free(c);
  const Gguf *f = ok ? recur_open_st(s, sub, "adapter.safetensors", err) : NULL;
  return f && recur_r5a_adapter(s, m, f, layers, !core, rank, scale, cfg_name, err);
}

/* loop.json's scalars: the format, passes, the model's width and streams, ranks, scale, the options implemented */
static bool scalars(RecurSpec *s, const RecurModel *m, const Json *j, int64_t *er, int64_t *r, double *scale, char *err)
{
  const char *dir = s->dir, *fmt = json_str(j, "format"), *round = json_str(j, "lora_round");
  const Json *control = json_get(j, "control"), *rms = json_get(j, "delta_rms_match");
  int64_t passes = 0, hidden = 0, hc = 0;
  if (!fmt || strcmp(fmt, R5A_FORMAT))
    return osmos_fail(err, "%s/loop.json: format: %s, not " R5A_FORMAT, dir, fmt ? fmt : "(none)");
  if (!recur_keys(j, kLoopKeys, "loop.json", R5A_FORMAT, err) ||
      !recur_jint(j, "passes", 2, RECUR_PASSES_MAX, &passes, "loop.json", err) ||
      !recur_jint(j, "hidden", m->d, m->d, &hidden, "loop.json", err) ||
      !recur_jint(j, "hc_mult", m->hc, m->hc, &hc, "loop.json", err) ||
      !recur_jint(j, "entry_rank", 1, RECUR_RANK_MAX, er, "loop.json", err) ||
      !recur_jint(j, "lora_rank", 1, RECUR_RANK_MAX, r, "loop.json", err) ||
      !recur_jnum(j, "lora_scale", scale, "loop.json", err))
    return false;
  if (!pow2_rank(*er) || !pow2_rank(*r))
    return osmos_fail(err, "%s/loop.json: entry_rank, lora_rank: powers of two (the kernels' split of a block)", dir);
  if (!(*scale > 0))
    return osmos_fail(err, "%s/loop.json: lora_scale: a positive number", dir);
  if (!control || control->type != JSON_FALSE)
    return osmos_fail(err, "%s/loop.json: control: false (adapters on the first pass: not what this build implements)",
                      dir);
  if (rms && rms->type != JSON_FALSE)
    return osmos_fail(err, "%s/loop.json: delta_rms_match: false, or left out (the entry's delta matched to the "
                      "anchor's RMS: not what this build implements)", dir);
  if (!round || strcmp(round, "trainer"))
    return osmos_fail(err, "%s/loop.json: lora_round: \"trainer\" (the one rounding this build implements)", dir);
  s->trained = (int)passes, s->slot_cap = (int)passes - 2, s->hc = m->hc, s->d = m->d;
  return true;
}

/* the core [start, end): two layers' integers, inside the model past its first, a pass able to repeat it */
static bool core_of(RecurSpec *s, const RecurModel *m, const Json *core, char *err)
{
  if (!core || core->type != JSON_ARRAY || core->n != 2 || core->item[0]->type != JSON_INT ||
      core->item[1]->type != JSON_INT || strlen(core->item[0]->s) > 4 || strlen(core->item[1]->s) > 4)
    return osmos_fail(err, "%s/loop.json: core: [start, end)", s->dir);
  s->core_start = atoi(core->item[0]->s), s->core_end = atoi(core->item[1]->s);
  return recur_core_fits(s, m, "loop.json", err);
}

bool recur_r5a_read(RecurSpec *s, const RecurModel *m, char *err)
{
  const char *dir = s->dir;
  Json *j = recur_read_json(dir, "loop.json", err);
  if (!j)
    return false;
  const Json *adapters = json_get(j, "adapters"), *coda_n = json_get(j, "coda_lora_layers");
  int64_t er = 0, r = 0;
  double scale = 0;
  bool ok = recur_r5a_sites(m, "loop.json", err) && scalars(s, m, j, &er, &r, &scale, err) &&
            core_of(s, m, json_get(j, "core"), err);
  if (ok && (!adapters || adapters->type != JSON_OBJECT || adapters->n != 2))
    ok = osmos_fail(err, "%s/loop.json: adapters: an object of core and coda alone", dir);
  ok = ok && recur_keys(adapters, kAdaptersKeys, "loop.json", R5A_FORMAT, err);
  const Gguf *entry = ok ? recur_open_st(s, dir, "entry.safetensors", err) : NULL;
  char ename[RECUR_PATH_MAX];
  ok = ok && entry && recur_join(ename, dir, "entry.safetensors", err) && recur_r5a_entry(s, entry, (int)er, ename, err) &&
       part(s, m, "core", json_get(adapters, "core"), (int)r, (float)scale, err) &&
       part(s, m, "coda", json_get(adapters, "coda"), (int)r, (float)scale, err);
  bool coda[RECUR_LAYERS_MAX] = {false};
  int n_coda = 0;
  ok = ok && recur_jlayers(json_get(j, "coda"), s->core_end, m->n_layers, coda, &n_coda, "loop.json", "coda", err);
  for (int l = s->core_end; ok && l < m->n_layers; l++)
    if (coda[l] != s->adapted[l])
      ok = osmos_fail(err, "%s/loop.json: coda: not adapters.coda.layers (layer %d)", dir, l);
  if (ok && coda_n && (coda_n->type != JSON_INT || strlen(coda_n->s) > 4 || atoi(coda_n->s) != n_coda))
    ok = osmos_fail(err, "%s/loop.json: coda_lora_layers: not the coda's %d layers", dir, n_coda);
  json_free(j);
  if (!ok)
    return false;
  s->format = RECUR_FMT_R5A, s->tag = R5A_TAG;
  snprintf(s->version, sizeof s->version, "%s", R5A_FORMAT);
  s->cd = (RecurCd){0.0f, false, RECUR_CD_RMS_ROW, false}; /* (R5-A ships no omega: the build's option sets it) */
  s->n_ident = (int)(sizeof kIdent / sizeof *kIdent);
  for (int i = 0; i < s->n_ident; i++)
    snprintf(s->ident[i], sizeof s->ident[i], "%s", kIdent[i]);
  return true;
}
