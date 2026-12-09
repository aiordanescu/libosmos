#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <time.h>

#include "dialect.h"
#include "osmos/err.h"
#include "api.h"

/* an OpenAI chat request: what every family reads alike - thinking on or off, the tokens asked, streaming - and what
   this server refuses by name rather than ignore (stop strings, several choices, the penalties); then the family's
   reader (dialect.h) its messages, tools and effort (DESIGN.md, "osmos-api: the mapping") */

const Json *request_effort(const Json *body)
{
  const Json *eff = json_get(body, "reasoning_effort");
  return eff && eff->type != JSON_NULL ? eff : json_get(json_get(body, "chat_template_kwargs"), "reasoning_effort");
}

bool request_tools(const Json *body, Json **out, char err[OSMOS_ERR])
{
  *out = NULL;
  const Json *tools = json_get(body, "tools");
  if (!tools || tools->type == JSON_NULL)
    return true;
  if (tools->type != JSON_ARRAY)
    return osmos_fail(err, "tools: an array");
  if (!tools->n)
    return true;
  size_t rem = API_TREE_MAX;
  bool budget_hit = false;
  Json *arr = json_new_container(JSON_ARRAY, tools->n, &rem, &budget_hit);
  if (!arr)
    return osmos_fail(err, "tools: %s", budget_hit ? "json: past its memory budget" : "out of memory");
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *it = tools->item[i];
    if (!it || it->type != JSON_OBJECT)
      return json_free(arr), osmos_fail(err, "tools: each an object");
    const Json *ty = json_get(it, "type");
    if (ty && !(ty->type == JSON_STRING && json_eq(ty->s, ty->len, "function")))
      return json_free(arr), osmos_fail(err, "tools: function tools only");
    const Json *fn = json_get(it, "function");
    if (fn)
    {
      const Json *nm = fn->type == JSON_OBJECT ? json_get(fn, "name") : NULL;
      if (fn->type != JSON_OBJECT || !nm || nm->type != JSON_STRING || !nm->len)
        return json_free(arr), osmos_fail(err, "tools: function must be an object with a non-empty name");
      arr->item[i] = json_clone_within(it, &rem, &budget_hit);
    }
    else
    {
      const Json *nm = json_get(it, "name");
      if (!nm || nm->type != JSON_STRING || !nm->len)
        return json_free(arr), osmos_fail(err, "tools: each tool needs a non-empty name");
      Json *wrap = json_new_container(JSON_OBJECT, 2, &rem, &budget_hit);
      if (wrap)
      {
        wrap->key[0] = json_dup_key("type", 4, &rem, &budget_hit), wrap->klen[0] = 4;
        wrap->item[0] = wrap->key[0] ? json_new_string("function", 8, &rem, &budget_hit) : NULL;
        if (wrap->item[0])
          wrap->n = 1;
        else
          free(wrap->key[0]), wrap->key[0] = NULL;
        if (wrap->n == 1)
        {
          wrap->key[1] = json_dup_key("function", 8, &rem, &budget_hit), wrap->klen[1] = 8;
          wrap->item[1] = wrap->key[1] ? json_clone_within(it, &rem, &budget_hit) : NULL;
          if (wrap->item[1])
            wrap->n = 2;
          else
            free(wrap->key[1]), wrap->key[1] = NULL;
        }
        if (wrap->n != 2)
          json_free(wrap), wrap = NULL;
      }
      arr->item[i] = wrap;
    }
    if (!arr->item[i])
      return json_free(arr), osmos_fail(err, "tools: %s", budget_hit ? "json: past its memory budget" : "out of memory");
    arr->n = i + 1;
  }
  *out = arr;
  return true;
}

/* the body's response_format as the schema a template is told to answer by, its JSON into out: nothing for none
   (absent, null, text), json_schema's schema, json_object's any object ({"type": "object"}); false for anything else
   (refused by name, never ignored) */
bool request_format(const Json *body, JsonBuf *out, char err[OSMOS_ERR])
{
  const Json *rf = json_get(body, "response_format");
  const Json *tv = json_get(rf, "type");
  const bool has_t = tv && tv->type == JSON_STRING;
  if (!rf || rf->type == JSON_NULL || (has_t && json_eq(tv->s, tv->len, "text")))
    return true;
  if (has_t && json_eq(tv->s, tv->len, "json_object"))
    return json_puts(out, "{\"type\": \"object\"}"), !out->oom || osmos_fail(err, "out of memory");
  const bool is_js = has_t && json_eq(tv->s, tv->len, "json_schema");
  const Json *schema = is_js ? json_get(json_get(rf, "json_schema"), "schema") : NULL;
  if (!schema || schema->type != JSON_OBJECT)
    return osmos_fail(err, "%s", is_js ? "response_format: json_schema needs its schema (an object)"
                                       : "response_format: text, json_object or json_schema");
  return json_dump(out, schema), !out->oom || osmos_fail(err, "out of memory");
}

void request_free(Request *r)
{
  json_free(r->messages), json_free(r->tools), json_free(r->effort_value);
  r->messages = r->tools = r->effort_value = NULL;
}

/* a field present and not the value greedy decoding means */
static bool sampled(const Json *v, double greedy)
{
  if (!v || v->type == JSON_NULL)
    return false;
  const double x = v->type == JSON_INT ? atof(v->s) : v->type == JSON_FLOAT ? v->f : -1;
  return x != greedy;
}

/* a number field: absent or null keeps *x; else a finite number in [lo, hi] (lo_open: above lo) */
static bool number(const Json *v, double lo, bool lo_open, double hi, double *x)
{
  if (!v || v->type == JSON_NULL)
    return true;
  if (v->type != JSON_INT && v->type != JSON_FLOAT)
    return false;
  const double y = v->type == JSON_INT ? atof(v->s) : v->f;
  if (!isfinite(y) || !(lo_open ? y > lo : y >= lo) || !(y <= hi))
    return false;
  return *x = y, true;
}

/* a seed for a request that names none: 53 bits (a client's JSON number holds it exactly, to send it back) */
static unsigned long long drawn_seed(void)
{
  unsigned long long s = 0;
  if (getrandom(&s, sizeof s, 0) != (ssize_t)sizeof s)
    s = (unsigned long long)time(NULL) * 0x9E3779B97F4A7C15ull ^ (unsigned long long)clock();
  return s & ((1ull << 53) - 1);
}

/* the request's fields an allowlist (an unknown one refused: a misspelled max_token would run unbounded): what it
   reads, what it refuses past a default (n, stop, the penalties, logit_bias, logprobs), and a client's own labels it
   has nothing to do with (model, user - rig sends both - parallel_tool_calls, metadata, store when false) */
static const char *const kFields[] = {
    "messages",       "temperature",     "top_p",      "top_k",        "seed",           "stop",
    "n",              "presence_penalty", "frequency_penalty", "top_logprobs", "repetition_penalty", "logit_bias",
    "logprobs",       "tools",           "tool_choice", "thinking",    "reasoning_effort", "chat_template_kwargs",
    "osmos",          "max_tokens",      "max_completion_tokens", "stream", "stream_options", "response_format",
    "model",          "user",            "parallel_tool_calls", "metadata", "store",
};

bool request_field_known(const char *name)
{
  if (!name)
    return false;
  for (size_t k = 0; k < sizeof kFields / sizeof *kFields; k++)
    if (!strcmp(name, kFields[k]))
      return true;
  return false;
}

/* an unknown field the operator named in ignore_fields (or "*"): dropped unread, said once a name on stderr (the
   first API_IGNORE_MAX names; past them silently) */
static bool ignored(const ApiIgnore *ig, const char *key, size_t klen)
{
  bool hit = ig && ig->any;
  for (unsigned i = 0; ig && !hit && i < ig->n; i++)
    hit = json_eq(key, klen, ig->name[i]);
  if (!hit)
    return false;
  static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
  static char said[API_IGNORE_MAX][API_IGNORE_NAME];
  static unsigned n_said;
  bool new_name = true;
  pthread_mutex_lock(&mu);
  for (unsigned i = 0; new_name && i < n_said; i++)
    new_name = strncmp(said[i], key, API_IGNORE_NAME - 1) != 0;
  if (new_name && n_said < API_IGNORE_MAX)
  {
    snprintf(said[n_said++], API_IGNORE_NAME, "%.*s", (int)(klen < API_IGNORE_NAME - 1 ? klen : API_IGNORE_NAME - 1), key);
    fprintf(stderr, "osmos-api: a request's field %.63s ignored (osmos.json ignore_fields)\n", said[n_said - 1]);
  }
  pthread_mutex_unlock(&mu);
  return true;
}

static bool fields_known(const Json *body, const ApiIgnore *ig, char *err)
{
  for (size_t i = 0; i < body->n; i++)
  {
    if (memchr(body->key[i], '\0', body->klen[i]))
      return osmos_fail(err, "a request field name holds a NUL byte");
    bool known = false;
    for (size_t k = 0; !known && k < sizeof kFields / sizeof *kFields; k++)
      known = json_eq(body->key[i], body->klen[i], kFields[k]);
    if (!known && !ignored(ig, body->key[i], body->klen[i]))
      return osmos_fail(err, "%.64s: a field osmos does not take (refused, not ignored)", body->key[i]);
  }
  const Json *store = json_get(body, "store");
  if (store && store->type != JSON_NULL && store->type != JSON_FALSE)
    return osmos_fail(err, "store: osmos keeps no completions (false or absent)");
  return true;
}

bool request_read(const Json *body, const Dialect *d, bool fill_orphans, bool preserve_default, double temperature,
                  double top_p, unsigned top_k, const ApiIgnore *ignore, Request *r, char err[OSMOS_ERR])
{
  memset(r, 0, sizeof *r);
  if (!body || body->type != JSON_OBJECT)
    return osmos_fail(err, "the body: a JSON object");
  if (!fields_known(body, ignore, err))
    return false;
  r->preserve = true, r->preserve_default = preserve_default;
  const Json *msgs = json_get(body, "messages");
  if (!msgs || msgs->type != JSON_ARRAY || !msgs->n)
    return osmos_fail(err, "messages: a non-empty list is needed");
  for (size_t i = 0; i < msgs->n; i++)
  {
    if (msgs->item[i]->type != JSON_OBJECT)
      return osmos_fail(err, "messages: each an object");
    const Json *rv = json_get(msgs->item[i], "role");
    if (rv && rv->type == JSON_STRING && memchr(rv->s, '\0', rv->len))
      return osmos_fail(err, "messages: a role holds a NUL byte");
  }
  /* sampling - as asked, else the pack's (temperature 0 greedy); reject subnormal non-zero floats that strtof flags */
  r->temperature = temperature, r->top_p = top_p;
  if (!number(json_get(body, "temperature"), 0, false, 100, &r->temperature) ||
      (r->temperature > 0 && r->temperature < (double)FLT_MIN))
    return osmos_fail(err, "temperature: 0 (greedy) or a positive float (at least 1.2e-38, 100 at most)");
  if (!number(json_get(body, "top_p"), (double)FLT_MIN, false, 1, &r->top_p))
    return osmos_fail(err, "top_p: a float above 0 (at least 1.2e-38), 1 at most");
  r->top_k = top_k; /* an integer; 0 or -1 (vLLM's, a client's default) every token */
  const Json *tk = json_get(body, "top_k");
  if (tk && tk->type != JSON_NULL)
  {
    if (tk->type != JSON_INT || strlen(tk->s) > 9 || atol(tk->s) < -1)
      return osmos_fail(err, "top_k: an integer, 0 or -1 (every token) or more");
    r->top_k = atol(tk->s) > 0 ? (unsigned)atol(tk->s) : 0;
  }
  const Json *seed = json_get(body, "seed");
  if (seed && seed->type != JSON_NULL && (seed->type != JSON_INT || seed->s[0] == '-' || strlen(seed->s) > 19))
    return osmos_fail(err, "seed: an integer, 0 or more");
  r->seed = seed && seed->type == JSON_INT ? strtoull(seed->s, NULL, 10) : drawn_seed();
  r->sampled = r->temperature > 0;
  const Json *stop = json_get(body, "stop"), *n = json_get(body, "n"), *choice = json_get(body, "tool_choice");
  if (stop && stop->type != JSON_NULL && !(stop->type == JSON_ARRAY && !stop->n))
    return osmos_fail(err, "stop: stop strings are not built (the model's own end of turn ends it)");
  if (n && n->type != JSON_NULL && sampled(n, 1)) /* (2.0, a float, is not one) */
    return osmos_fail(err, "n: one choice a request");
  /* sampling's other fields: their default values taken (a client's defaults), any other refused by name */
  const char *const zero[] = {"presence_penalty", "frequency_penalty", "top_logprobs"};
  for (size_t k = 0; k < sizeof zero / sizeof *zero; k++)
    if (sampled(json_get(body, zero[k]), 0))
      return osmos_fail(err, "%s: penalties and log-probabilities are not built", zero[k]), false;
  if (sampled(json_get(body, "repetition_penalty"), 1))
    return osmos_fail(err, "repetition_penalty: penalties are not built");
  const Json *bias = json_get(body, "logit_bias"), *lp = json_get(body, "logprobs");
  if (bias && bias->type != JSON_NULL && !(bias->type == JSON_OBJECT && !bias->n))
    return osmos_fail(err, "logit_bias: a bias is not built");
  if (lp && lp->type != JSON_NULL && lp->type != JSON_FALSE)
    return osmos_fail(err, "logprobs: log-probabilities are not built");
  const Json *tl = json_get(body, "tools");
  const bool no_tools = !tl || tl->type == JSON_NULL || (tl->type == JSON_ARRAY && !tl->n);
  if (choice && !(choice->type == JSON_STRING && json_eq(choice->s, choice->len, "auto")) && choice->type != JSON_NULL &&
      !(no_tools && choice->type == JSON_STRING && json_eq(choice->s, choice->len, "none"))) /* (none with no tools: asks nothing) */
    return osmos_fail(err, "tool_choice: auto only (a forced or a disabled call is not built)");
  const Json *th = json_get(body, "thinking"), *kw = json_get(body, "chat_template_kwargs");
  if (th && th->type != JSON_NULL && th->type != JSON_OBJECT)
    return osmos_fail(err, "thinking: an object (e.g. {\"type\": \"disabled\"})");
  const Json *tt = th && th->type == JSON_OBJECT ? json_get(th, "type") : NULL;
  if (tt && tt->type != JSON_NULL && tt->type != JSON_STRING)
    return osmos_fail(err, "thinking.type: a string");
  if (kw && kw->type != JSON_NULL && kw->type != JSON_OBJECT)
    return osmos_fail(err, "chat_template_kwargs: an object");
  const Json *eff = request_effort(body);
  const Json *et = json_get(kw, "enable_thinking");
  if (et && et->type != JSON_TRUE && et->type != JSON_FALSE && et->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.enable_thinking: true or false");
  r->mode = CHAT_THINKING;
  if ((et && et->type == JSON_FALSE) || (eff && eff->type == JSON_STRING && json_eq(eff->s, eff->len, "none")) ||
      (tt && tt->type == JSON_STRING && json_eq(tt->s, tt->len, "disabled")))
    r->mode = CHAT_PLAIN;
  if (!d->has_format)
  {
    JsonBuf rf = {0};
    const bool rf_ok = request_format(body, &rf, err), formatted = rf.n > 0;
    free(rf.p);
    if (!rf_ok)
      return false;
    if (formatted)
      return osmos_fail(err, "response_format: %s's template has no response format (text only)", d->arch);
  }
  /* the history's loop signals; its orphaned calls given a placeholder result only when asked (the
     request's osmos.fill_orphans, else the pack's) - else the prompt is the template's of what was sent */
  loop_read(msgs, &r->loop);
  const Json *os = json_get(body, "osmos"), *fo = json_get(os, "fill_orphans");
  if (os && os->type != JSON_OBJECT && os->type != JSON_NULL)
    return osmos_fail(err, "osmos: an object (its fill_orphans)");
  if (os && os->type == JSON_OBJECT)
    for (size_t i = 0; i < os->n; i++)
      if (!json_eq(os->key[i], os->klen[i], "fill_orphans"))
        return osmos_fail(err, "osmos.%.64s: a key osmos does not take (fill_orphans)", os->key[i]);
  if (fo && fo->type != JSON_TRUE && fo->type != JSON_FALSE && fo->type != JSON_NULL)
    return osmos_fail(err, "osmos.fill_orphans: true or false");
  const bool fill = fo && fo->type != JSON_NULL ? fo->type == JSON_TRUE : fill_orphans;
  Json *filled = NULL;
  if (fill && r->loop.n_orphan_calls)
  {
    char jerr[OSMOS_ERR] = "";
    JsonBuf b = {0};
    filled = loop_fill(body, &b) ? json_parse_within(b.p, b.n, API_TREE_MAX, NULL, jerr) : NULL;
    free(b.p);
    if (!filled)
      return osmos_fail(err, "%s", jerr[0] ? jerr : "out of memory (the orphans' results)");
    r->loop.filled = true;
  }
  const bool read = d->read(filled ? filled : body, r, err);
  json_free(filled);
  if (!read)
    return request_free(r), false;
  const Json *mt = json_get(body, "max_completion_tokens");
  if (!mt || mt->type == JSON_NULL)
    mt = json_get(body, "max_tokens");
  if (mt && mt->type == JSON_INT && mt->s[0] != '-' && mt->len > 9) /* past 999,999,999: as many as the context's room
                                                                       (4294967295 too) */
    r->max_tokens = 999999999u;
  else if (mt && mt->type == JSON_INT && mt->s[0] != '-' && mt->len <= 9 && atol(mt->s) > 0)
    r->max_tokens = (unsigned)atol(mt->s);
  else if (mt && mt->type != JSON_NULL)
    return request_free(r), osmos_fail(err, "max_tokens: a positive integer");
  const Json *st = json_get(body, "stream"), *so = json_get(body, "stream_options");
  if (st && st->type != JSON_NULL && st->type != JSON_TRUE && st->type != JSON_FALSE)
    return request_free(r), osmos_fail(err, "stream: true or false");
  if (so && so->type != JSON_NULL && so->type != JSON_OBJECT)
    return request_free(r), osmos_fail(err, "stream_options: an object");
  r->stream = st && st->type == JSON_TRUE;
  const Json *iu = json_get(so, "include_usage");
  if (iu && iu->type != JSON_NULL && iu->type != JSON_TRUE && iu->type != JSON_FALSE)
    return request_free(r), osmos_fail(err, "stream_options.include_usage: true or false");
  r->usage = iu && iu->type == JSON_TRUE;
  return true;
}
