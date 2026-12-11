#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/mem/kv_pool.h"
#include "osmos/run/engine.h" /* (OSMOS_MAX_LANES: osmos-serve's lanes at most) */
#include "config.h"
#include "request.h"
#include "osmos/err.h"

/* osmos.json read whole and checked: a field of the wrong type, or one this reader does not know, refused by name
   (a misspelt setting is not silently its default) */

#define CONFIG_MAX (1u << 20)

static bool fail(char *err, const char *what, const char *key)
{
  osmos_fail(err, "osmos.json: %s%s%s", key ? key : "", key ? ": " : "", what);
  return false;
}

static bool str(const Json *v, char *out, size_t cap, const char *key, char *err)
{
  if (v->type != JSON_STRING || !v->len || v->len >= cap)
    return fail(err, "a non-empty path (string)", key);
  memcpy(out, v->s, v->len + 1);
  return true;
}

static bool num(const Json *v, double *out, const char *key, char *err)
{
  if (v->type != JSON_INT && v->type != JSON_FLOAT)
    return fail(err, "a number", key);
  *out = v->type == JSON_INT ? atof(v->s) : v->f;
  if (!isfinite(*out) || *out <= 0)
    return fail(err, "a positive number", key);
  return true;
}

/* osmos.json's slots object: keep (a bool), dir (a path), cap / min (whole counts), gb / ram_gb / days (numbers) -
   each its type, past 0; another key refused */
static bool slots(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return fail(err, "an object (keep, dir, cap, gb, ram_gb, min, days)", "slots");
  for (size_t i = 0; i < v->n; i++)
  {
    const char *k = v->key[i];
    const Json *x = v->item[i];
    double d = 0;
    if (!strcmp(k, "keep"))
    {
      if (x->type != JSON_TRUE && x->type != JSON_FALSE)
        return fail(err, "true or false", "slots.keep");
      c->slots_off = x->type == JSON_FALSE;
      continue;
    }
    if (!strcmp(k, "dir"))
    {
      if (!str(x, c->slot_dir, sizeof c->slot_dir, "slots.dir", err))
        return false;
      continue;
    }
    double *at = !strcmp(k, "cap") ? &c->slot_cap : !strcmp(k, "gb") ? &c->slot_gb : !strcmp(k, "ram_gb") ? &c->slot_ram_gb
               : !strcmp(k, "min") ? &c->slot_min : !strcmp(k, "days") ? &c->slot_days : NULL;
    char name[48];
    snprintf(name, sizeof name, "slots.%.32s", k);
    if (!at)
      return fail(err, "a key slots does not take (keep, dir, cap, gb, ram_gb, min, days)", name);
    const bool count = !strcmp(k, "cap") || !strcmp(k, "min");
    const bool zero_ok = !strcmp(k, "ram_gb") || !strcmp(k, "days");
    const double lo = !strcmp(k, "gb") ? 0.001 : zero_ok ? 0.0 : 1.0;
    const double hi = !strcmp(k, "min") ? 1e9 : !strcmp(k, "days") ? 1e5 : 1e6;
    if (zero_ok)
    {
      if (x->type != JSON_INT && x->type != JSON_FLOAT)
        return fail(err, "a number, 0 or more", name);
      d = x->type == JSON_INT ? atof(x->s) : x->f;
      if (!isfinite(d) || !(d >= lo) || d > hi)
        return fail(err, "a number in range", name);
      if (!strcmp(k, "ram_gb"))
        c->slot_ram_gb_set = true;
      else
        c->slot_days_set = true;
    }
    else if ((count && x->type != JSON_INT) || !num(x, &d, name, err) || !(d >= lo) || d > hi)
      return fail(err, count ? "a whole count in range" : "a number in range", name);
    *at = d;
  }
  return true;
}

/* osmos.json's recur object (a looped adapter: osmos-serve's --recur flags): path and passes (a whole count, 1 or
   more) needed, cd (LoopCD-Hidden's omega, any number; 0 off), cd_ref ("prev" or "first") and prompt_split (true or
   false) not; another key refused */
static bool recur(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return fail(err, "an object (path, passes, cd, cd_ref, prompt_split)", "recur");
  for (size_t i = 0; i < v->n; i++)
  {
    const char *k = v->key[i];
    const Json *x = v->item[i];
    if (!strcmp(k, "path"))
    {
      if (!str(x, c->recur, sizeof c->recur, "recur.path", err))
        return false;
    }
    else if (!strcmp(k, "passes"))
    {
      if (x->type != JSON_INT || x->s[0] == '-' || strlen(x->s) > 9 || !(c->recur_passes = (unsigned)atol(x->s)))
        return fail(err, "a whole count of the core's passes, 1 or more", "recur.passes");
    }
    else if (!strcmp(k, "cd"))
    {
      if (x->type != JSON_INT && x->type != JSON_FLOAT)
        return fail(err, "a number (LoopCD-Hidden's omega; 0 off)", "recur.cd");
      c->recur_cd = x->type == JSON_INT ? atof(x->s) : x->f;
      if (!isfinite(c->recur_cd) || fabs(c->recur_cd) > (double)FLT_MAX)
        return fail(err, "a finite number (LoopCD-Hidden's omega; 0 off)", "recur.cd");
    }
    else if (!strcmp(k, "cd_ref"))
    {
      if (x->type != JSON_STRING || (strcmp(x->s, "prev") && strcmp(x->s, "first")))
        return fail(err, "\"prev\" or \"first\"", "recur.cd_ref");
      c->recur_cd_first = !strcmp(x->s, "first");
    }
    else if (!strcmp(k, "prompt_split"))
    {
      if (x->type != JSON_TRUE && x->type != JSON_FALSE)
        return fail(err, "true or false (Prompt-Split: Loop4-HC's)", "recur.prompt_split");
      c->recur_prompt_split = x->type == JSON_TRUE;
    }
    else
      return fail(err, "a key recur does not take (path, passes, cd, cd_ref, prompt_split)", "recur");
  }
  return c->recur[0] && c->recur_passes ? true : fail(err, "path and passes are needed", "recur");
}

/* osmos.json's served_name: the model's id as clients list and name it (vLLM's --served-model-name) - printable
   ASCII, no space or quote, under 128 bytes */
static bool served_name(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_STRING || !v->len || v->len >= sizeof c->served_name)
    return fail(err, "a model id (1 to 127 characters)", "served_name");
  for (size_t i = 0; i < v->len; i++)
    if (v->s[i] <= ' ' || v->s[i] > '~' || v->s[i] == '"' || v->s[i] == '\\')
      return fail(err, "a model id of printable ASCII, no space, quote or backslash", "served_name");
  memcpy(c->served_name, v->s, v->len + 1);
  return true;
}

/* osmos.json's ignore_fields: a list of request field names (each 1 to 63 bytes, [A-Za-z0-9_.-]) or "*" - each an
   unknown field dropped unread rather than refused; the list at most API_IGNORE_MAX names */
static bool ignore_fields(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_ARRAY || !v->n || v->n > API_IGNORE_MAX)
    return fail(err, "a list of 1 to 32 request field names, or [\"*\"] (every field osmos-api does not know)",
                "ignore_fields");
  memset(&c->ignore, 0, sizeof c->ignore); /* (a key given twice: the last) */
  for (size_t i = 0; i < v->n; i++)
  {
    const Json *x = v->item[i];
    if (x->type != JSON_STRING || !x->len || x->len >= API_IGNORE_NAME)
      return fail(err, "each a field name (1 to 63 characters) or \"*\"", "ignore_fields");
    if (x->len == 1 && x->s[0] == '*')
    {
      c->ignore.any = true;
      continue;
    }
    for (size_t k = 0; k < x->len; k++)
    {
      const char ch = x->s[k];
      if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' ||
            ch == '-' || ch == '.'))
        return fail(err, "each a field name of letters, digits, '_', '-' or '.', or \"*\"", "ignore_fields");
    }
    if (request_field_known(x->s))
      return fail(err, "a known field osmos-api handles (cannot be ignored by name)", "ignore_fields");
    memcpy(c->ignore.name[c->ignore.n++], x->s, x->len + 1);
  }
  return true;
}

/* osmos.json's vision object: the image source - mmproj (the model's projector: osmos-serve's native encoder,
   --vision; tokens its merged rows an image at most, 64 .. 16384) or rows (an encoder's rows kept by hash: the
   oracle's directory, --vision-rows), one of them; max_images / max_bytes / max_pixels (whole counts above 0);
   fetch_urls false alone (no URL is fetched here: no TLS client) - another key refused */
static bool vision(Config *c, const Json *v, char *err)
{
  if (v->type != JSON_OBJECT)
    return fail(err, "an object (mmproj or rows, tokens, max_images, max_bytes, max_pixels, fetch_urls)", "vision");
  for (size_t i = 0; i < v->n; i++)
  {
    const char *k = v->key[i];
    const Json *x = v->item[i];
    char name[48];
    snprintf(name, sizeof name, "vision.%.32s", k);
    if (!strcmp(k, "rows"))
    {
      if (!str(x, c->vision_rows, sizeof c->vision_rows, name, err))
        return false;
      continue;
    }
    if (!strcmp(k, "mmproj"))
    {
      if (!str(x, c->vision_mmproj, sizeof c->vision_mmproj, name, err))
        return false;
      continue;
    }
    if (!strcmp(k, "tokens"))
    {
      double t = 0;
      if (x->type != JSON_INT || !num(x, &t, name, err) || t < 64 || t > 16384)
        return fail(err, "an image's merged rows at most, 64 to 16384", name);
      c->vision_tokens = (unsigned)t;
      continue;
    }
    if (!strcmp(k, "fetch_urls"))
    {
      if (x->type != JSON_FALSE)
        return fail(err, "false (image URLs are not fetched here: send data: URLs)", name);
      continue;
    }
    double *at = !strcmp(k, "max_images") ? &c->vision_max_images
                 : !strcmp(k, "max_bytes") ? &c->vision_max_bytes
                 : !strcmp(k, "max_pixels") ? &c->vision_max_pixels
                                            : NULL;
    if (!at)
      return fail(err, "a key vision does not take (mmproj, rows, tokens, max_images, max_bytes, max_pixels, "
                       "fetch_urls)", name);
    if (x->type != JSON_INT || !num(x, at, name, err) || *at > 1e12)
      return fail(err, "a whole count above 0", name);
  }
  if (!c->vision_rows[0] == !c->vision_mmproj[0])
    return fail(err, "one image source: mmproj (the model's projector, encoded here) or rows (an encoder's rows by "
                     "each image's hash)", "vision");
  if (c->vision_tokens && !c->vision_mmproj[0])
    return fail(err, "the encoder's (mmproj): rows kept come at their own size", "vision.tokens");
  return true;
}

static bool field(Config *c, const char *k, const Json *v, char *err)
{
  double x;
  if (!strcmp(k, "pack"))
    return str(v, c->pack, sizeof c->pack, k, err);
  if (!strcmp(k, "served_name"))
    return served_name(c, v, err);
  if (!strcmp(k, "ignore_fields"))
    return ignore_fields(c, v, err);
  if (!strcmp(k, "title"))
    return v->type == JSON_STRING || fail(err, "a string", k);
  if (!strcmp(k, "model"))
    return str(v, c->model, sizeof c->model, k, err);
  if (!strcmp(k, "engram"))
    return str(v, c->engram, sizeof c->engram, k, err);
  if (!strcmp(k, "picks"))
    return str(v, c->picks, sizeof c->picks, k, err);
  if (!strcmp(k, "drafter"))
    return str(v, c->drafter, sizeof c->drafter, k, err);
  if (!strcmp(k, "drafter_feature")) /* (a DFlash2 drafter's feature where its file records none) */
    return v->type == JSON_STRING && (!strcmp(v->s, "mean") || !strcmp(v->s, "hc_mixed"))
               ? str(v, c->drafter_feature, sizeof c->drafter_feature, k, err)
               : fail(err, "mean or hc_mixed", k);
  if (!strcmp(k, "overlay"))
    return str(v, c->overlay, sizeof c->overlay, k, err);
  if (!strcmp(k, "lsa"))
    return str(v, c->lsa, sizeof c->lsa, k, err);
  if (!strcmp(k, "budget_gib"))
    return num(v, &c->budget_gib, k, err);
  if (!strcmp(k, "drafted_budget_gib"))
    return num(v, &c->drafted_budget_gib, k, err);
  if (!strcmp(k, "fill_gib")) /* 0 or more: osmos-serve's --fill */
  {
    if (v->type != JSON_INT && v->type != JSON_FLOAT)
      return fail(err, "a number of GiB, 0 or more", k);
    c->fill_gib = v->type == JSON_INT ? atof(v->s) : v->f, c->fill_set = true;
    return (isfinite(c->fill_gib) && c->fill_gib >= 0) || fail(err, "a number of GiB, 0 or more", k);
  }
  if (!strcmp(k, "preserve_thinking"))
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->preserve_thinking = v->type == JSON_TRUE, c->preserve_set = true, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "fill_orphans"))
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->fill_orphans = v->type == JSON_TRUE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "no_guess"))
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->no_guess = v->type == JSON_TRUE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "npu")) /* the NPU beside the GPU (forward_npu) */
    return str(v, c->npu, sizeof c->npu, k, err);
  if (!strcmp(k, "npu_share"))
    return (v->type == JSON_INT || v->type == JSON_FLOAT) && (c->npu_share = v->type == JSON_INT ? atof(v->s) : v->f) > 0 &&
                   isfinite(c->npu_share) && c->npu_share < 1
               ? true
               : fail(err, "a share between 0 and 1", k);
  if (!strcmp(k, "stream_ngram"))
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->stream_ngram = v->type == JSON_TRUE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "temperature")) /* 0: greedy; non-zero finite normal float <= 100 */
    return (v->type == JSON_INT || v->type == JSON_FLOAT) &&
                   isfinite(c->temperature = v->type == JSON_INT ? atof(v->s) : v->f) && c->temperature >= 0 &&
                   c->temperature <= 100 && (c->temperature == 0 || c->temperature >= (double)FLT_MIN)
               ? true
               : fail(err, "0 (greedy) or a positive float (>= 1.2e-38, <= 100)", k);
  if (!strcmp(k, "top_p"))
    return (v->type == JSON_INT || v->type == JSON_FLOAT) &&
                   isfinite(c->top_p = v->type == JSON_INT ? atof(v->s) : v->f) && c->top_p >= (double)FLT_MIN &&
                   c->top_p <= 1
               ? true
               : fail(err, "a float above 0 (>= 1.2e-38), 1 at most", k);
  if (!strcmp(k, "top_k")) /* 0: every token */
    return v->type == JSON_INT && v->s[0] != '-' && strlen(v->s) <= 9 ? (c->top_k = (unsigned)atol(v->s), true)
                                                                         : fail(err, "an integer, 0 (every token) or more", k);
  if (!strcmp(k, "kv_q8"))
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->kv_q8 = v->type == JSON_TRUE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "keep")) /* a pruned build (osmos/run/engine.h's keep): experts a layer, 1 or more */
    return v->type == JSON_INT && v->s[0] != '-' && v->s[0] != '0' && strlen(v->s) <= 9
               ? (snprintf(c->keep, sizeof c->keep, "%s", v->s), true)
               : fail(err, "a whole count of experts a layer, 1 or more", k);
  if (!strcmp(k, "int8")) /* the routed experts' int8 decode: true (the default) or false */
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->no_int8 = v->type == JSON_FALSE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "draft_depth")) /* Qwen's MTP head's drafts a round by their cost: true (the default) or false */
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->no_draft_depth = v->type == JSON_FALSE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "slots"))
    return slots(c, v, err);
  if (!strcmp(k, "recur"))
    return recur(c, v, err);
  if (!strcmp(k, "vision"))
    return vision(c, v, err);
  if (!strcmp(k, "stats"))
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->stats = v->type == JSON_TRUE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "profile"))
    return v->type == JSON_TRUE || v->type == JSON_FALSE ? c->profile = v->type == JSON_TRUE, true
                                                         : fail(err, "true or false", k);
  if (!strcmp(k, "rope_stages")) /* (its form osmos-serve's to refuse: lfm3_stages_parse) */
    return v->type == JSON_STRING && v->s[0] ? str(v, c->rope_stages, sizeof c->rope_stages, k, err)
                                             : fail(err, "a string, from:factor,...", k);
  if (!strcmp(k, "kv_gb"))
    return num(v, &c->kv_gb, k, err) && (c->kv_gb <= 1e6 || fail(err, "a positive number of GiB", k));
  if (!strcmp(k, "kv_tokens"))
  {
    if (v->type != JSON_INT || !num(v, &x, k, err) || x < KV_PAGE_TOKENS || x > UINT32_MAX)
      return fail(err, "an integer from 512 (one KV page) to 4294967295", k);
    c->kv_tokens = (unsigned)x;
    return true;
  }
  if (!strcmp(k, "max_context") || !strcmp(k, "parallel") || !strcmp(k, "max_tokens"))
  {
    if (v->type != JSON_INT || !num(v, &x, k, err) || x > 1e7)
      return fail(err, "a positive integer", k);
    if (!strcmp(k, "parallel") && (x < 1 || x > OSMOS_MAX_LANES)) /* (osmos-serve's bound: refused here, at start) */
      return fail(err, "1 to 64 (osmos-serve's lanes at most)", k);
    *(!strcmp(k, "max_context") ? &c->max_context : !strcmp(k, "parallel") ? &c->parallel : &c->max_tokens) =
        (unsigned)x;
    return true;
  }
  return fail(err, "not a setting osmos-api knows", k);
}

bool config_read(const char *path, Config *c, char err[OSMOS_ERR])
{
  memset(c, 0, sizeof *c);
  c->parallel = 1, c->top_p = 1;
  FILE *f = fopen(path, "rb");
  if (!f)
    return osmos_fail(err, "%s: could not be opened", path), false;
  char *text = malloc(CONFIG_MAX);
  const size_t n = text ? fread(text, 1, CONFIG_MAX, f) : 0;
  fclose(f);
  char jerr[OSMOS_ERR] = "";
  Json *j = n && n < CONFIG_MAX ? json_parse(text, n, jerr) : NULL;
  free(text);
  if (!j || j->type != JSON_OBJECT)
    return json_free(j), fail(err, !j && n == CONFIG_MAX ? "file too large"
                                   : !j && jerr[0]       ? jerr
                                                         : "not a JSON object",
                              NULL);
  bool ok = true;
  for (size_t i = 0; ok && i < j->n; i++)
    ok = field(c, j->key[i], j->item[i], err);
  json_free(j);
  if (ok && (!c->pack[0] || !c->model[0] || !c->max_context))
    return fail(err, "pack, model and max_context are needed", NULL);
  if (ok && c->npu_share > 0 && !c->npu[0])
    return fail(err, "is nothing without npu (its kernels' directory)", "npu_share");
  if (ok && c->kv_tokens && c->kv_gb > 0)
    return fail(err, "cannot both be set with kv_gb", "kv_tokens");
  return ok;
}

static bool push(char *argv[CONFIG_ARGS_MAX], int *n, char *arg)
{
  if (*n + 1 >= CONFIG_ARGS_MAX)
    return false;
  argv[(*n)++] = arg;
  return true;
}

static bool push2(char *argv[CONFIG_ARGS_MAX], int *n, char *a, char *b)
{
  return push(argv, n, a) && push(argv, n, b);
}

bool config_argv(Config *c, const char *engine, int eos, const char *answer_after, char *argv[CONFIG_ARGS_MAX],
                 char err[OSMOS_ERR])
{
  int n = 0;
  bool ok = true;
  snprintf(c->eng, sizeof c->eng, "%s", engine);
  snprintf(c->num[0], sizeof c->num[0], "%u", c->max_context);
  const double b = c->drafter[0] ? c->drafted_budget_gib : c->budget_gib; /* 0: auto (osmos-serve sizes it) */
  snprintf(c->num[1], sizeof c->num[1], b > 0 ? "%g" : "auto", b);
  snprintf(c->num[2], sizeof c->num[2], "%d", eos);
  snprintf(c->num[3], sizeof c->num[3], "%u", c->parallel);
  ok = ok && push(argv, &n, c->eng) && push2(argv, &n, "--model", c->model);
  if (ok && c->engram[0])
    ok = push2(argv, &n, "--engram", c->engram);
  if (ok && c->picks[0])
    ok = push2(argv, &n, "--picks", c->picks);
  if (ok && c->drafter[0])
    ok = push2(argv, &n, "--dspark", c->drafter);
  if (ok && c->overlay[0])
    ok = push2(argv, &n, "--overlay", c->overlay);
  if (ok && c->lsa[0])
    ok = push2(argv, &n, "--lsa", c->lsa);
  ok = ok && push2(argv, &n, "--max-context", c->num[0]);
  ok = ok && push2(argv, &n, "--budget", c->num[1]);
  ok = ok && push2(argv, &n, "--eos", c->num[2]);
  if (ok && answer_after)
    ok = push2(argv, &n, "--answer-after", (char *)answer_after);
  ok = ok && push2(argv, &n, "--parallel", c->num[3]);
  if (ok && c->max_tokens)
  {
    snprintf(c->num[4], sizeof c->num[4], "%u", c->max_tokens);
    ok = push2(argv, &n, "--max-tokens", c->num[4]);
  }
  if (ok && c->no_guess)
    ok = push(argv, &n, "--no-guess");
  if (ok && c->stream_ngram)
    ok = push(argv, &n, "--stream-ngram");
  if (ok && c->kv_q8)
    ok = push(argv, &n, "--kv-q8");
  if (ok && c->no_int8)
    ok = push(argv, &n, "--no-int8");
  if (ok && c->no_draft_depth)
    ok = push(argv, &n, "--no-draft-depth");
  if (ok && c->drafter_feature[0])
    ok = push2(argv, &n, "--drafter-feature", c->drafter_feature);
  if (ok && c->keep[0])
    ok = push2(argv, &n, "--keep", c->keep);
  if (ok && c->profile)
    ok = push(argv, &n, "--profile");
  if (ok && c->stats)
    ok = push(argv, &n, "--stats");
  if (ok && c->slots_off)
    ok = push(argv, &n, "--no-slots");
  if (ok && c->slot_dir[0])
    ok = push2(argv, &n, "--slot-dir", c->slot_dir);
  const struct
  {
    const char *flag;
    double v;
    bool set;
    bool whole;
  } slot_nums[] = {{"--slot-cap", c->slot_cap, c->slot_cap > 0, true},
                   {"--slot-gb", c->slot_gb, c->slot_gb > 0, false},
                   {"--slot-ram-gb", c->slot_ram_gb, c->slot_ram_gb_set || c->slot_ram_gb > 0, false},
                   {"--slot-min", c->slot_min, c->slot_min > 0, true},
                   {"--slot-days", c->slot_days, c->slot_days_set || c->slot_days > 0, false}};
  for (size_t i = 0; ok && i < sizeof slot_nums / sizeof *slot_nums; i++)
    if (slot_nums[i].set)
    {
      snprintf(c->num[7 + i], sizeof c->num[7 + i], slot_nums[i].whole ? "%.0f" : "%g", slot_nums[i].v);
      ok = push2(argv, &n, (char *)slot_nums[i].flag, c->num[7 + i]);
    }
  if (ok && c->rope_stages[0])
    ok = push2(argv, &n, "--rope-stages", c->rope_stages);
  if (ok && c->vision_rows[0])
    ok = push2(argv, &n, "--vision-rows", c->vision_rows);
  if (ok && c->vision_mmproj[0])
    ok = push2(argv, &n, "--vision", c->vision_mmproj);
  if (ok && c->vision_tokens)
  {
    snprintf(c->num[15], sizeof c->num[15], "%u", c->vision_tokens);
    ok = push2(argv, &n, "--vision-tokens", c->num[15]);
  }
  if (ok && c->npu[0])
    ok = push2(argv, &n, "--npu", c->npu);
  if (ok && c->npu[0] && c->npu_share > 0)
  {
    snprintf(c->num[6], sizeof c->num[6], "%g", c->npu_share);
    ok = push2(argv, &n, "--npu-share", c->num[6]);
  }
  if (ok && c->fill_set)
  {
    snprintf(c->num[5], sizeof c->num[5], "%g", c->fill_gib);
    ok = push2(argv, &n, "--fill", c->num[5]);
  }
  if (ok && c->kv_tokens)
  {
    snprintf(c->num[12], sizeof c->num[12], "%u", c->kv_tokens);
    ok = push2(argv, &n, "--kv-tokens", c->num[12]);
  }
  else if (ok && c->kv_gb > 0)
  {
    snprintf(c->num[12], sizeof c->num[12], "%g", c->kv_gb);
    ok = push2(argv, &n, "--kv-gb", c->num[12]);
  }
  if (ok && c->recur[0])
  {
    snprintf(c->num[13], sizeof c->num[13], "%u", c->recur_passes);
    ok = push2(argv, &n, "--recur", c->recur) && push2(argv, &n, "--recur-passes", c->num[13]);
    if (ok && c->recur_cd != 0)
    {
      snprintf(c->num[14], sizeof c->num[14], "%.9g", c->recur_cd);
      ok = push2(argv, &n, "--recur-cd", c->num[14]);
    }
    if (ok && c->recur_cd_first)
      ok = push2(argv, &n, "--recur-cd-ref", "first");
    if (ok && c->recur_prompt_split)
      ok = push(argv, &n, "--recur-prompt-split");
  }
  if (!ok)
    return osmos_fail(err, "osmos-serve argv exceeded %d entries", CONFIG_ARGS_MAX), false;
  argv[n] = NULL;
  return true;
}
