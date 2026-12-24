/* osmos.json top-level reader & validator (config.h, config_impl.h): strict unique-key JSON, NUL-free strings,
   k/m suffixes, directory auto-resolution (<dir>/osmos.json), relative path resolution, and cross-field checks */
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "api_util.h"
#include "config_impl.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/adapter.h"
#include "osmos/run/engine.h"
#include "request.h"

#define CONFIG_MAX (1u << 20)
#define CONFIG_GIB_MAX 1e6
#define CONFIG_CPU_THREADS_MAX 64
#define CONFIG_CTX_MAX 10000000ull
#define CONFIG_MAX_TOKENS_CAP 10000000LL
#define CONFIG_TEMP_MAX 100.0
#define CONFIG_INT_CAP 999999999LL

bool config_fail(char *err, const char *what, const char *key)
{
  osmos_fail(err, "osmos.json: %s%s%s", key ? key : "", key ? ": " : "", what);
  return false;
}

bool config_str_val(const Json *v, char *out, size_t cap, const char *key, char *err)
{
  if (v->type != JSON_STRING || !v->len || v->len >= cap || json_has_nul(v))
    return config_fail(err, "a non-empty string without NUL bytes", key);
  memcpy(out, v->s, v->len + 1);
  return true;
}

static bool resolve_path(const char *cfg_dir, char *out, size_t cap, bool is_drafter, const char *key, char *err)
{
  if (!out[0] || out[0] == '/' || !cfg_dir[0] || !strcmp(cfg_dir, "."))
    return true;
  if (is_drafter && !strcmp(out, "inline"))
    return true;
  char joined[PATH_MAX];
  const int w = snprintf(joined, sizeof joined, "%s/%s", cfg_dir, out);
  if (w <= 0 || (size_t)w >= cap)
    return config_fail(err, "resolved path too long", key);
  if (access(joined, F_OK) == 0 || !strncmp(out, "./", 2) || !strncmp(out, "../", 3) || access(out, F_OK) != 0)
    memcpy(out, joined, (size_t)w + 1);
  return true;
}

bool config_path_val(const Json *v, const char *cfg_dir, char *out, size_t cap, bool is_drafter, const char *key,
                     char *err)
{
  if (!config_str_val(v, out, cap, key, err))
    return false;
  return resolve_path(cfg_dir, out, cap, is_drafter, key, err);
}

bool config_num_val(const Json *v, double *out, const char *key, char *err)
{
  if (!json_num_f64(v, out))
    return config_fail(err, "a number", key);
  if (*out <= 0)
    return config_fail(err, "a positive number", key);
  return true;
}

bool config_key_has_nul(const Json *obj, size_t i, char *err)
{
  if (memchr(obj->key[i], '\0', obj->klen[i]))
    return config_fail(err, "a setting name holds a NUL byte", NULL), true;
  return false;
}

/* integer or string with explicit k/m suffix (e.g. "64k", "1m"); bare numeric strings like "4096" remain refused */
static bool scaled_u32(const Json *v, unsigned long long lo, unsigned long long hi, unsigned *out, const char *key,
                       const char *msg, char *err)
{
  unsigned long long n = 0;
  if (v->type == JSON_INT)
  {
    if (!api_parse_scaled_u64(v->s, v->len, true, lo, hi, &n))
      return config_fail(err, msg, key);
  }
  else if (v->type == JSON_STRING)
  {
    if (!api_parse_scaled_u64(v->s, v->len, false, lo, hi, &n))
      return config_fail(err, msg, key);
  }
  else
    return config_fail(err, msg, key);
  *out = (unsigned)n;
  return true;
}

static bool bool_field(const Json *v, bool *out, bool invert, const char *k, char *err)
{
  if (v->type != JSON_TRUE && v->type != JSON_FALSE)
    return config_fail(err, "true or false", k);
  *out = invert ? (v->type == JSON_FALSE) : (v->type == JSON_TRUE);
  return true;
}

static bool field(Config *c, const char *cfg_dir, const char *k, const Json *v, char *err)
{
  if (!strcmp(k, "pack"))
    return config_str_val(v, c->pack, sizeof c->pack, k, err);
  if (!strcmp(k, "served_name"))
    return config_served_name(c, v, err);
  if (!strcmp(k, "ignore_fields"))
    return config_ignore_fields(c, v, err);
  if (!strcmp(k, "title"))
    return (v->type == JSON_STRING && !json_has_nul(v)) || config_fail(err, "a string", k);
  if (!strcmp(k, "model"))
    return config_path_val(v, cfg_dir, c->model, sizeof c->model, false, k, err);
  if (!strcmp(k, "engram"))
    return config_path_val(v, cfg_dir, c->engram, sizeof c->engram, false, k, err);
  if (!strcmp(k, "picks"))
    return config_path_val(v, cfg_dir, c->picks, sizeof c->picks, false, k, err);
  if (!strcmp(k, "drafter"))
    return config_path_val(v, cfg_dir, c->drafter, sizeof c->drafter, true, k, err);
  if (!strcmp(k, "drafter_feature")) /* (a DFlash2 drafter's feature where its file records none) */
    return v->type == JSON_STRING && (json_eq(v->s, v->len, "mean") || json_eq(v->s, v->len, "hc_mixed"))
               ? config_str_val(v, c->drafter_feature, sizeof c->drafter_feature, k, err)
               : config_fail(err, "mean or hc_mixed", k);
  if (!strcmp(k, "overlay"))
    return config_path_val(v, cfg_dir, c->overlay, sizeof c->overlay, false, k, err);
  if (!strcmp(k, "adapter"))
    return config_path_val(v, cfg_dir, c->adapter, sizeof c->adapter, false, k, err);
  if (!strcmp(k, "adapter_strength"))
    return json_num_f64(v, &c->adapter_strength) && c->adapter_strength >= (double)FLT_MIN &&
                   c->adapter_strength <= (double)OSMOS_ADAPTER_STRENGTH_MAX
               ? true
               : config_fail(err, "a float strictly above 0, 2 at most", k);
  if (!strcmp(k, "adapter_rank"))
  {
    long long ar = 0;
    return json_num_i64(v, 1, OSMOS_ADAPTER_MAX_RANK, &ar)
               ? (c->adapter_rank = (unsigned)ar, true)
               : config_fail(err, "an integer from 1 to 8", k);
  }
  if (!strcmp(k, "adapter_layers"))
  {
    if (!config_str_val(v, c->adapter_layers, sizeof c->adapter_layers, k, err))
      return false;
    int alo = 0, ahi = 0;
    char lerr[OSMOS_ERR] = "";
    return osmos_adapter_parse_layers(c->adapter_layers, INT_MAX, &alo, &ahi, lerr) ||
           config_fail(err, lerr, k);
  }
  if (!strcmp(k, "lsa"))
    return config_path_val(v, cfg_dir, c->lsa, sizeof c->lsa, false, k, err);
  if (!strcmp(k, "npu"))
    return config_path_val(v, cfg_dir, c->npu, sizeof c->npu, false, k, err);
  if (!strcmp(k, "budget_gib"))
    return config_num_val(v, &c->budget_gib, k, err) &&
           (c->budget_gib <= CONFIG_GIB_MAX || config_fail(err, "a positive number of GiB", k));
  if (!strcmp(k, "drafted_budget_gib"))
    return config_num_val(v, &c->drafted_budget_gib, k, err) &&
           (c->drafted_budget_gib <= CONFIG_GIB_MAX || config_fail(err, "a positive number of GiB", k));
  if (!strcmp(k, "fill_gib"))
  {
    c->fill_set = true;
    return (json_num_f64(v, &c->fill_gib) && c->fill_gib >= 0 && c->fill_gib <= CONFIG_GIB_MAX) ||
           config_fail(err, "a number of GiB, 0 or more", k);
  }
  if (!strcmp(k, "preserve_thinking"))
    return bool_field(v, &c->preserve_thinking, false, k, err) && (c->preserve_set = true);
  if (!strcmp(k, "fill_orphans"))
    return bool_field(v, &c->fill_orphans, false, k, err);
  if (!strcmp(k, "cache_prompt"))
    return bool_field(v, &c->no_cache_prompt, true, k, err);
  if (!strcmp(k, "no_guess"))
    return bool_field(v, &c->no_guess, false, k, err);
  if (!strcmp(k, "stream_ngram"))
    return bool_field(v, &c->stream_ngram, false, k, err) && (c->stream_ngram_set = true);
  if (!strcmp(k, "kv_q8"))
    return bool_field(v, &c->kv_q8, false, k, err);
  if (!strcmp(k, "kv_q4"))
    return bool_field(v, &c->kv_q4, false, k, err);
  if (!strcmp(k, "devices"))
    return config_str_val(v, c->devices, sizeof c->devices, k, err);
  if (!strcmp(k, "cpu_threads"))
  {
    long long nt = 0;
    if (!json_num_i64(v, 0, CONFIG_CPU_THREADS_MAX, &nt))
      return osmos_fail(err, "osmos.json: %s: an integer from 0 (off) to %d", k, CONFIG_CPU_THREADS_MAX);
    c->cpu_threads = (unsigned)nt;
    return true;
  }
  if (!strcmp(k, "int8"))
    return bool_field(v, &c->no_int8, true, k, err);
  if (!strcmp(k, "int4")) /* true: --int4 (a MoE's routed experts too); "dense": --int4-dense */
  {
    c->int4_dense = v->type == JSON_STRING && v->len == 5 && !memcmp(v->s, "dense", 5);
    if (c->int4_dense)
      return c->int4 = true, true;
    return v->type == JSON_STRING ? config_fail(err, "true, false or \"dense\"", k) : bool_field(v, &c->int4, false, k, err);
  }
  if (!strcmp(k, "dense_quant"))
  {
    char s[16] = "";
    if (!config_str_val(v, s, sizeof s, k, err) || !osmos_dq_parse(s, &c->dense_quant))
      return config_fail(err, "\"q8\" or \"q5k\"", k);
    return true;
  }
  if (!strcmp(k, "calib"))
    return config_path_val(v, cfg_dir, c->calib, sizeof c->calib, false, k, err);
  if (!strcmp(k, "draft_depth"))
    return bool_field(v, &c->no_draft_depth, true, k, err);
  if (!strcmp(k, "stats"))
    return bool_field(v, &c->stats, false, k, err);
  if (!strcmp(k, "profile"))
    return bool_field(v, &c->profile, false, k, err);
  if (!strcmp(k, "npu_share"))
    return json_num_f64(v, &c->npu_share) && c->npu_share > 0 && c->npu_share < 1
               ? true
               : config_fail(err, "a share between 0 and 1", k);
  if (!strcmp(k, "temperature"))
    return json_num_f64(v, &c->temperature) && c->temperature >= 0 && c->temperature <= CONFIG_TEMP_MAX &&
                   (c->temperature == 0 || c->temperature >= (double)FLT_MIN)
               ? true
               : config_fail(err, "0 (greedy) or a positive float (>= 1.2e-38, <= 100)", k);
  if (!strcmp(k, "top_p"))
    return json_num_f64(v, &c->top_p) && c->top_p >= (double)FLT_MIN && c->top_p <= 1
               ? true
               : config_fail(err, "a float above 0 (>= 1.2e-38), 1 at most", k);
  if (!strcmp(k, "top_k"))
  {
    long long tk = 0;
    return json_num_i64(v, 0, CONFIG_INT_CAP, &tk)
               ? (c->top_k = (unsigned)tk, true)
               : config_fail(err, "an integer, 0 (every token) or more", k);
  }
  if (!strcmp(k, "min_p"))
    return json_num_f64(v, &c->min_p) && c->min_p >= 0 && c->min_p <= 1
               ? true
               : config_fail(err, "a float in [0, 1] (0 off)", k);
  if (!strcmp(k, "keep"))
  {
    long long kv = 0;
    return json_num_i64(v, 1, CONFIG_INT_CAP, &kv)
               ? (snprintf(c->keep, sizeof c->keep, "%lld", kv), true)
               : config_fail(err, "a whole count of experts a layer, 1 or more", k);
  }
  if (!strcmp(k, "slots"))
    return config_slots(c, cfg_dir, v, err);
  if (!strcmp(k, "recur"))
    return config_recur(c, cfg_dir, v, err);
  if (!strcmp(k, "vision"))
    return config_vision(c, cfg_dir, v, err);
  if (!strcmp(k, "rope_stages"))
    return config_str_val(v, c->rope_stages, sizeof c->rope_stages, k, err);
  if (!strcmp(k, "reasoning_effort"))
    return config_str_val(v, c->reasoning_effort, sizeof c->reasoning_effort, k, err);
  if (!strcmp(k, "kv_gb"))
    return config_num_val(v, &c->kv_gb, k, err) &&
           (c->kv_gb <= CONFIG_GIB_MAX || config_fail(err, "a positive number of GiB", k));
  if (!strcmp(k, "kv_tokens"))
    return scaled_u32(v, KV_PAGE_TOKENS, UINT32_MAX, &c->kv_tokens, k,
                      "an integer (or Nk/Nm string) from 512 (one KV page) to 4294967295", err);
  if (!strcmp(k, "max_context"))
    return scaled_u32(v, 1, CONFIG_CTX_MAX, &c->max_context, k, "a positive integer (or Nk/Nm string)", err);
  if (!strcmp(k, "max_body_mb"))
  {
    long long mb = 0;
    if (!json_num_i64(v, 1, (long long)(API_BODY_MAX_CAP >> 20), &mb))
      return osmos_fail(err, "osmos.json: %s: an integer MiB cap from 1 to %u", k, (unsigned)(API_BODY_MAX_CAP >> 20));
    c->max_body_mb = (unsigned)mb;
    return true;
  }
  if (!strcmp(k, "parallel") || !strcmp(k, "max_tokens"))
  {
    long long n = 0;
    if (!json_num_i64(v, 1, CONFIG_MAX_TOKENS_CAP, &n))
      return config_fail(err, "a positive integer", k);
    if (!strcmp(k, "parallel") && n > OSMOS_MAX_LANES)
      return osmos_fail(err, "osmos.json: %s: 1 to %d (osmos-serve's lanes at most)", k, OSMOS_MAX_LANES);
    *(!strcmp(k, "parallel") ? &c->parallel : &c->max_tokens) = (unsigned)n;
    return true;
  }
  return config_fail(err, "not a setting osmos-api knows", k);
}

bool config_read(const char *path, Config *c, char err[OSMOS_ERR])
{
  memset(c, 0, sizeof *c);
  c->parallel = 1, c->top_p = 1;
  char resolved[PATH_MAX], cfg_dir[PATH_MAX] = "";
  struct stat st;
  if (stat(path, &st) == 0 && S_ISDIR(st.st_mode))
  {
    size_t plen = strlen(path);
    while (plen > 1 && path[plen - 1] == '/')
      plen--;
    if (snprintf(resolved, sizeof resolved, "%.*s/osmos.json", (int)plen, path) >= (int)sizeof resolved)
      return osmos_fail(err, "%s: path too long", path);
    snprintf(cfg_dir, sizeof cfg_dir, "%.*s", (int)plen, path);
  }
  else
  {
    if (snprintf(resolved, sizeof resolved, "%s", path) >= (int)sizeof resolved)
      return osmos_fail(err, "%s: path too long", path);
    const char *sl = strrchr(resolved, '/');
    if (sl)
      snprintf(cfg_dir, sizeof cfg_dir, "%.*s", sl == resolved ? 1 : (int)(sl - resolved), resolved);
  }
  FILE *f = fopen(resolved, "rb");
  if (!f)
    return osmos_fail(err, "%s: %s", resolved, strerror(errno));
  char *text = malloc(CONFIG_MAX);
  if (!text)
    return fclose(f), osmos_fail(err, "%s: out of memory", resolved);
  const size_t n = fread(text, 1, CONFIG_MAX, f);
  const int rerr = ferror(f) ? errno : 0;
  fclose(f);
  if (rerr)
    return free(text), osmos_fail(err, "%s: read failed: %s", resolved, strerror(rerr));
  if (n == CONFIG_MAX)
    return free(text), osmos_fail(err, "%s: file too large (over %u bytes)", resolved, CONFIG_MAX);
  if (!n)
    return free(text), osmos_fail(err, "%s: empty file", resolved);
  char jerr[OSMOS_ERR] = "";
  Json *j = json_parse_unique(text, n, jerr);
  free(text);
  if (!j || j->type != JSON_OBJECT)
    return json_free(j), osmos_fail(err, "%s: %s", resolved, !j && jerr[0] ? jerr : "not a JSON object");
  bool ok = true;
  for (size_t i = 0; ok && i < j->n; i++)
    ok = !config_key_has_nul(j, i, err) && field(c, cfg_dir, j->key[i], j->item[i], err);
  json_free(j);
  if (ok && (!c->pack[0] || !c->model[0] || !c->max_context))
    return config_fail(err, "pack, model and max_context are needed", NULL);
  if (ok && c->npu_share > 0 && !c->npu[0])
    return config_fail(err, "is nothing without npu (its kernels' directory)", "npu_share");
  if (ok && c->keep[0] && !c->picks[0])
    return config_fail(err, "needs picks (experts are ranked by picks)", "keep");
  if (ok && c->drafter_feature[0] && (!c->drafter[0] || !strcmp(c->drafter, "inline")))
    return config_fail(err, "needs a drafter file (a DFlash2 drafter's taps)", "drafter_feature");
  if (ok && c->kv_tokens && c->kv_gb > 0)
    return config_fail(err, "cannot both be set with kv_gb", "kv_tokens");
  if (ok && c->kv_q8 && c->kv_q4)
    return config_fail(err, "cannot both be set with kv_q4", "kv_q8");
  if (ok && c->int4 && c->no_int8)
    return config_fail(err, "cannot be true when int8 is false", "int4");
  if (ok && c->int4 && c->npu[0])
    return config_fail(err, "cannot be combined with npu (W4A4 runs on the GPU alone)", "int4");
  if (ok && c->calib[0] && c->dense_quant == OSMOS_DQ_NONE)
    return config_fail(err, "requires dense_quant (\"q8\" or \"q5k\")", "calib");
  if (ok && (c->adapter_strength > 0 || c->adapter_rank > 0 || c->adapter_layers[0]) && !c->adapter[0])
    return config_fail(err, "adapter_strength, adapter_rank and adapter_layers require adapter", NULL);
  return ok;
}
