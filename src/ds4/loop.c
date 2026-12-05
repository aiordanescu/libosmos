/* the R5-A loop's adapter (osmos/ds4/loop.h): loop.json and the parts' adapter_config.json, each key checked against
   the model, then the three safetensors files (loop_map.c) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "loop_impl.h"
#include "osmos/text/json.h"

#define CONFIG_BYTES_MAX (1u << 20) /* a loop.json or adapter_config.json at most (the R5-A's: under 2 KB) */

static bool pow2_rank(int64_t r) { return r >= 1 && r <= DS4_LOOP_RANK_MAX && !(r & (r - 1)); }

/* a JSON file of the directory, whole: NULL, why in err, for none or not a JSON object */
static Json *read_json(const char *dir, const char *name, char *err)
{
  char path[PATH_MAX_LEN];
  if (!loop_join(path, dir, name, err))
    return NULL;
  FILE *f = fopen(path, "rb");
  if (!f)
    return osmos_fail(err, "%s: could not be opened", path), NULL;
  char *text = malloc(CONFIG_BYTES_MAX);
  const size_t n = text ? fread(text, 1, CONFIG_BYTES_MAX, f) : 0;
  fclose(f);
  char jerr[OSMOS_ERR] = "";
  Json *j = n && n < CONFIG_BYTES_MAX ? json_parse(text, n, jerr) : NULL;
  free(text);
  if (!j || j->type != JSON_OBJECT)
    return json_free(j), osmos_fail(err, "%s: not a JSON object of at most 1 MiB%s%s", path, jerr[0] ? ": " : "", jerr),
           NULL;
  return j;
}

/* an integer key in lo .. hi */
static bool jint(const Json *o, const char *key, int64_t lo, int64_t hi, int64_t *v, const char *file, char *err)
{
  const Json *x = json_get(o, key);
  if (!x || x->type != JSON_INT || strlen(x->s) > 18 || (*v = atoll(x->s)) < lo || *v > hi)
    return osmos_fail(err, "%s: %s: an integer %lld .. %lld", file, key, (long long)lo, (long long)hi);
  return true;
}

static bool jnum(const Json *o, const char *key, double *v, const char *file, char *err)
{
  const Json *x = json_get(o, key);
  if (!x || (x->type != JSON_INT && x->type != JSON_FLOAT))
    return osmos_fail(err, "%s: %s: a number", file, key);
  *v = x->type == JSON_INT ? atof(x->s) : x->f;
  return isfinite(*v) || osmos_fail(err, "%s: %s: a finite number", file, key);
}

/* an array of ascending distinct layers within lo .. hi - 1, into on[] */
static bool jlayers(const Json *x, int lo, int hi, bool *on, int *n, const char *file, const char *key, char *err)
{
  *n = 0;
  if (!x || x->type != JSON_ARRAY || !x->n)
    return osmos_fail(err, "%s: %s: a non-empty array of layers", file, key);
  int64_t last = -1;
  for (size_t i = 0; i < x->n; i++)
  {
    const Json *e = x->item[i];
    const int64_t l = e->type == JSON_INT && strlen(e->s) < 10 ? atoll(e->s) : -1;
    if (l < lo || l >= hi || l <= last)
      return osmos_fail(err, "%s: %s: layers ascending, each in %d .. %d", file, key, lo, hi - 1);
    on[l] = true, last = l, (*n)++;
  }
  return true;
}

/* the eight targets, each once (the order the file's) */
static bool jtargets(const Json *x, const char *file, const char *key, char *err)
{
  bool seen[DS4_LORA_SITES] = {false};
  if (!x || x->type != JSON_ARRAY || x->n != DS4_LORA_SITES)
    return osmos_fail(err, "%s: %s: the %d targets (wq_a, wkv, wq_b, wo_a, wo_b, shexp_w1, shexp_w3, shexp_w2)", file,
                      key, DS4_LORA_SITES);
  for (size_t i = 0; i < x->n; i++)
  {
    int s = 0;
    while (s < DS4_LORA_SITES &&
           (x->item[i]->type != JSON_STRING || strcmp(x->item[i]->s, loop_site_target((Ds4LoraSite)s))))
      s++;
    if (s == DS4_LORA_SITES || seen[s])
      return osmos_fail(err, "%s: %s: %s: not a target this build adapts, or given twice", file, key,
                        x->item[i]->type == JSON_STRING ? x->item[i]->s : "(not a string)");
    seen[s] = true;
  }
  return true;
}

/* a part (core/ or coda/): its adapter_config.json agreeing with loop.json, then its tensors */
static bool part(Ds4Loop *lp, const Geometry *g, const char *dir, const char *name, const Json *spec, Gguf **file,
                 char *err)
{
  char sub[PATH_MAX_LEN], cfg_name[PATH_MAX_LEN];
  if (!loop_join(sub, dir, name, err) || !loop_join(cfg_name, sub, "adapter_config.json", err))
    return false;
  bool layers[WEIGHTS_MAX_LAYERS] = {false}, cfg_layers[WEIGHTS_MAX_LAYERS] = {false};
  int n = 0, cn = 0;
  if (!spec || spec->type != JSON_OBJECT)
    return osmos_fail(err, "%s/loop.json: adapters.%s: an object (layers, targets)", dir, name);
  const bool core = !strcmp(name, "core");
  const int lo = core ? lp->core_start : lp->core_end, hi = core ? lp->core_end : g->n_layers;
  if (!jlayers(json_get(spec, "layers"), lo, hi, layers, &n, "loop.json", core ? "adapters.core.layers"
                                                                                  : "adapters.coda.layers", err) ||
      !jtargets(json_get(spec, "targets"), "loop.json", core ? "adapters.core.targets" : "adapters.coda.targets", err))
    return false;
  if (core && n != lp->core_end - lp->core_start)
    return osmos_fail(err, "%s/loop.json: adapters.core.layers: the core's every layer", dir);
  Json *c = read_json(sub, "adapter_config.json", err);
  if (!c)
    return false;
  int64_t rank = 0, groups = 0;
  double alpha = 0;
  const Json *ex = json_get(c, "expert_adapter_layers");
  bool ok = jint(c, "rank", 1, DS4_LOOP_RANK_MAX, &rank, cfg_name, err) && jnum(c, "alpha", &alpha, cfg_name, err) &&
            jint(c, "wo_a_groups", 1, DS4_LOOP_GROUPS_MAX, &groups, cfg_name, err) &&
            jlayers(json_get(c, "adapter_layers"), lo, hi, cfg_layers, &cn, cfg_name, "adapter_layers", err) &&
            jtargets(json_get(c, "targets"), cfg_name, "targets", err);
  if (ok && rank != lp->rank)
    ok = osmos_fail(err, "%s: rank: %lld, loop.json's lora_rank %d", cfg_name, (long long)rank, lp->rank);
  if (ok && (float)(alpha / (double)rank) != lp->scale)
    ok = osmos_fail(err, "%s: alpha / rank: %g, loop.json's lora_scale %g", cfg_name, alpha / (double)rank, lp->scale);
  if (ok && groups != g->o_groups)
    ok = osmos_fail(err, "%s: wo_a_groups: %lld, the model's %d", cfg_name, (long long)groups, g->o_groups);
  if (ok && memcmp(layers, cfg_layers, sizeof layers))
    ok = osmos_fail(err, "%s: adapter_layers: not loop.json's adapters.%s.layers", cfg_name, name);
  if (ok && ex && (ex->type != JSON_ARRAY || ex->n))
    ok = osmos_fail(err, "%s: expert_adapter_layers: routed experts adapted - not what this build implements", cfg_name);
  json_free(c);
  return ok && (*file = loop_open_st(sub, "adapter.safetensors", err)) &&
         loop_map_adapter(lp, g, *file, layers, cfg_name, err);
}

/* the core: inside the layers, every core layer a pass can repeat - no KV source, no Engram, compressed KV and the
   candidate blocks from before the core */
static bool core_fits(const Ds4Loop *lp, const Geometry *g, const char *dir, char *err)
{
  if (g->cand_source >= lp->core_start)
    return osmos_fail(err, "%s/loop.json: core: the candidate blocks' source (layer %d) inside or past it", dir,
                      g->cand_source);
  for (int l = lp->core_start; l < lp->core_end; l++)
    if (g->kv_source[l] || g->engram[l] || (g->compress[l] && g->kv_from[l] >= lp->core_start))
      return osmos_fail(err, "%s/loop.json: core: layer %d keeps state of its own (a KV source, Engram's, or its "
                        "compressed KV from inside the core) - a pass cannot repeat it", dir, l);
  return true;
}

int ds4_loop_visit(int n_layers, int core_start, int core_end, int T, int v, int *pass)
{
  (void)n_layers;
  *pass = 0;
  if (T <= 1 || v < core_end)
    return v;
  const int core = core_end - core_start, again = v - core_end;
  if (again >= (T - 1) * core)
    return v - (T - 1) * core;
  *pass = 1 + again / core;
  return core_start + again % core;
}

Ds4Loop *ds4_loop_create(const char *dir, const Geometry *g, char err[OSMOS_ERR])
{
  if (!dir || !g)
    return osmos_fail(err, "no directory or no model"), NULL;
  Json *j = read_json(dir, "loop.json", err);
  if (!j)
    return NULL;
  Ds4Loop *lp = calloc(1, sizeof *lp);
  const char *fmt = json_str(j, "format"), *round = json_str(j, "lora_round");
  const Json *core = json_get(j, "core"), *control = json_get(j, "control"), *adapters = json_get(j, "adapters");
  const Json *rms = json_get(j, "delta_rms_match"), *coda_n = json_get(j, "coda_lora_layers");
  int64_t passes = 0, hidden = 0, hc = 0, er = 0, r = 0;
  double scale = 0;
  bool ok = lp != NULL || osmos_fail(err, "out of memory");
  if (ok && (!fmt || strcmp(fmt, DS4_LOOP_FORMAT)))
    ok = osmos_fail(err, "%s/loop.json: format: %s, not " DS4_LOOP_FORMAT, dir, fmt ? fmt : "(none)");
  ok = ok && jint(j, "passes", 2, DS4_LOOP_PASSES_MAX, &passes, "loop.json", err) &&
       jint(j, "hidden", g->n_embd, g->n_embd, &hidden, "loop.json", err) &&
       jint(j, "hc_mult", g->hc, g->hc, &hc, "loop.json", err) &&
       jint(j, "entry_rank", 1, DS4_LOOP_RANK_MAX, &er, "loop.json", err) &&
       jint(j, "lora_rank", 1, DS4_LOOP_RANK_MAX, &r, "loop.json", err) &&
       jnum(j, "lora_scale", &scale, "loop.json", err);
  if (ok && (!pow2_rank(er) || !pow2_rank(r)))
    ok = osmos_fail(err, "%s/loop.json: entry_rank, lora_rank: powers of two (the kernels' split of a block)", dir);
  if (ok && !(scale > 0))
    ok = osmos_fail(err, "%s/loop.json: lora_scale: a positive number", dir);
  if (ok && (!control || control->type != JSON_FALSE))
    ok = osmos_fail(err, "%s/loop.json: control: false (adapters on the first pass: not what this build implements)",
                    dir);
  if (ok && rms && rms->type != JSON_FALSE)
    ok = osmos_fail(err, "%s/loop.json: delta_rms_match: false, or left out (the entry's delta matched to the "
                    "anchor's RMS: not what this build implements)", dir);
  if (ok && (!round || strcmp(round, "trainer")))
    ok = osmos_fail(err, "%s/loop.json: lora_round: \"trainer\" (the one rounding this build implements)", dir);
  if (ok && (!core || core->type != JSON_ARRAY || core->n != 2 || core->item[0]->type != JSON_INT ||
             core->item[1]->type != JSON_INT))
    ok = osmos_fail(err, "%s/loop.json: core: [start, end)", dir);
  if (ok)
  {
    lp->core_start = atoi(core->item[0]->s), lp->core_end = atoi(core->item[1]->s);
    lp->passes = (int)passes, lp->entry_rank = (int)er, lp->rank = (int)r, lp->scale = (float)scale;
    if (lp->core_start < 1 || lp->core_end <= lp->core_start || lp->core_end > g->n_layers ||
        strlen(core->item[0]->s) > 4 || strlen(core->item[1]->s) > 4)
      ok = osmos_fail(err, "%s/loop.json: core: [%d, %d) not inside the model's %d layers past the first", dir,
                      lp->core_start, lp->core_end, g->n_layers);
  }
  ok = ok && core_fits(lp, g, dir, err);
  if (ok && (!adapters || adapters->type != JSON_OBJECT || adapters->n != 2))
    ok = osmos_fail(err, "%s/loop.json: adapters: an object of core and coda alone", dir);
  if (ok)
  {
    char ename[PATH_MAX_LEN];
    ok = loop_join(ename, dir, "entry.safetensors", err) &&
         (lp->entry_file = loop_open_st(dir, "entry.safetensors", err)) && loop_map_entry(lp, g, ename, err) &&
         part(lp, g, dir, "core", json_get(adapters, "core"), &lp->core_file, err) &&
         part(lp, g, dir, "coda", json_get(adapters, "coda"), &lp->coda_file, err);
  }
  bool coda[WEIGHTS_MAX_LAYERS] = {false};
  int n_coda = 0;
  ok = ok && jlayers(json_get(j, "coda"), lp->core_end, g->n_layers, coda, &n_coda, "loop.json", "coda", err);
  for (int l = lp->core_end; ok && l < g->n_layers; l++)
    if (coda[l] != (lp->layer[l].file != NULL))
      ok = osmos_fail(err, "%s/loop.json: coda: not adapters.coda.layers (layer %d)", dir, l);
  if (ok && coda_n && (coda_n->type != JSON_INT || strlen(coda_n->s) > 4 || atoi(coda_n->s) != n_coda))
    ok = osmos_fail(err, "%s/loop.json: coda_lora_layers: not the coda's %d layers", dir, n_coda);
  json_free(j);
  if (!ok)
    return ds4_loop_destroy(lp), NULL;
  return lp;
}

void ds4_loop_destroy(Ds4Loop *l)
{
  if (!l)
    return;
  gguf_destroy(l->entry_file);
  gguf_destroy(l->core_file);
  gguf_destroy(l->coda_file);
  free(l);
}
