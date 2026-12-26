/* OpenAI chat request validation (request.h): strict allowlist with actionable ignore_fields hint, thinking.type
   allowlist, centralized preserve_thinking fail-closed checks, and zero-serialize orphan-fill overlay */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <time.h>

#include "api.h"
#include "dialect.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"

#define REQ_TEMP_MAX 100.0
#define REQ_MAX_TOKENS_CAP 999999999u

const Json *request_effort(const Json *body, const Request *r)
{
  const Json *eff = json_get(body, "reasoning_effort");
  if (eff && eff->type != JSON_NULL)
    return eff;
  const Json *kw = json_get(json_get(body, "chat_template_kwargs"), "reasoning_effort");
  if (kw && kw->type != JSON_NULL)
    return kw;
  return r->reasoning_ignored ? NULL : json_get(json_get(body, "reasoning"), "effort");
}

static bool keys_allowed(const Json *obj, const char *parent, const char *const *allowed, size_t n_allowed, char *err)
{
  if (!obj || obj->type != JSON_OBJECT)
    return true;
  for (size_t i = 0; i < obj->n; i++)
  {
    if (memchr(obj->key[i], '\0', obj->klen[i]))
      return osmos_fail(err, "%s: a field name holds a NUL byte", parent);
    bool ok = false;
    for (size_t k = 0; !ok && k < n_allowed; k++)
      ok = json_eq(obj->key[i], obj->klen[i], allowed[k]);
    if (!ok)
      return osmos_fail(err, "%s.%.64s: a key %s does not take", parent, obj->key[i], parent);
  }
  return true;
}

bool request_tools(const Json *body, size_t budget, Json **out, char err[OSMOS_ERR])
{
  *out = NULL;
  const Json *tools = json_get(body, "tools");
  if (!tools || tools->type == JSON_NULL)
    return true;
  if (tools->type != JSON_ARRAY)
    return osmos_fail(err, "tools: an array");
  if (!tools->n)
    return true;
  size_t rem = budget ? budget : API_TREE_MAX;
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
      if (fn->type != JSON_OBJECT || !nm || nm->type != JSON_STRING || !nm->len || json_has_nul(nm))
        return json_free(arr), osmos_fail(err, "tools: function must be an object with a non-empty name");
      arr->item[i] = json_clone_within(it, &rem, &budget_hit);
    }
    else
    {
      const Json *nm = json_get(it, "name");
      if (!nm || nm->type != JSON_STRING || !nm->len || json_has_nul(nm))
        return json_free(arr), osmos_fail(err, "tools: each tool needs a non-empty name");
      Json *wrap = json_new_container(JSON_OBJECT, 2, &rem, &budget_hit);
      if (wrap &&
          (!json_obj_put(wrap, "type", 4, json_new_string("function", 8, &rem, &budget_hit), &rem, &budget_hit) ||
           !json_obj_put(wrap, "function", 8, json_clone_within(it, &rem, &budget_hit), &rem, &budget_hit)))
        json_free(wrap), wrap = NULL;
      arr->item[i] = wrap;
    }
    if (!arr->item[i])
      return json_free(arr), osmos_fail(err, "tools: %s", budget_hit ? "json: past its memory budget" : "out of memory");
    arr->n = i + 1;
  }
  *out = arr;
  return true;
}

bool request_format(const Json *body, JsonBuf *out, char err[OSMOS_ERR])
{
  const Json *rf = json_get(body, "response_format");
  const Json *tv = json_get(rf, "type");
  const bool has_t = tv && tv->type == JSON_STRING && !json_has_nul(tv);
  if (!rf || rf->type == JSON_NULL || (has_t && json_eq(tv->s, tv->len, "text")))
    return true;
  if (has_t && json_eq(tv->s, tv->len, "json_object"))
    return json_puts(out, "{\"type\": \"object\"}"), !out->oom || osmos_fail(err, "out of memory");
  const bool is_js = has_t && json_eq(tv->s, tv->len, "json_schema");
  const Json *schema = is_js ? json_get(json_get(rf, "json_schema"), "schema") : NULL;
  if (!schema || schema->type != JSON_OBJECT)
    return osmos_fail(err, "%s",
                      is_js ? "response_format: json_schema needs its schema (an object)"
                            : "response_format: text, json_object or json_schema");
  return json_dump(out, schema), !out->oom || osmos_fail(err, "out of memory");
}

void request_free(Request *r)
{
  json_free(r->messages), json_free(r->tools), json_free(r->effort_value), json_free(r->response_format);
  r->messages = r->tools = r->effort_value = r->response_format = NULL;
}

static bool sampled(const Json *v, double greedy)
{
  if (!v || v->type == JSON_NULL)
    return false;
  double x = 0;
  return !json_num_f64(v, &x) || x != greedy;
}

static bool number(const Json *v, double lo, bool lo_open, double hi, double *x)
{
  if (!v || v->type == JSON_NULL)
    return true;
  double y = 0;
  if (!json_num_f64(v, &y) || !(lo_open ? y > lo : y >= lo) || !(y <= hi))
    return false;
  return *x = y, true;
}

static unsigned long long drawn_seed(void)
{
  unsigned long long s = 0;
  if (getrandom(&s, sizeof s, 0) != (ssize_t)sizeof s)
    s = (unsigned long long)time(NULL) * 0x9E3779B97F4A7C15ull ^ (unsigned long long)clock();
  return s & ((1ull << 53) - 1);
}

static const char *const kFields[] = {
    "messages",          "temperature",          "top_p",       "top_k",         "min_p",        "seed",
    "stop",              "n",                    "presence_penalty", "frequency_penalty", "top_logprobs",
    "repetition_penalty", "logit_bias",          "logprobs",    "tools",         "tool_choice",
    "thinking",          "reasoning_effort",     "reasoning",   "reasoning_budget_tokens", "chat_template_kwargs",
    "osmos",             "max_tokens",           "max_completion_tokens", "stream",        "stream_options",
    "response_format",   "model",                "user",        "safety_identifier",       "prompt_cache_key",
    "service_tier",      "modalities",           "parallel_tool_calls", "metadata",        "store",
    "cache_prompt",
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

bool request_field_passive(const char *name)
{
  if (!name)
    return false;
  return !strcmp(name, "user") || !strcmp(name, "metadata") || !strcmp(name, "safety_identifier") ||
         !strcmp(name, "prompt_cache_key") || !strcmp(name, "service_tier") || !strcmp(name, "modalities") ||
         !strcmp(name, "reasoning");
}

static void sanitize_key(const char *key, size_t klen, char out[API_IGNORE_NAME])
{
  const size_t lim = klen < API_IGNORE_NAME - 1 ? klen : API_IGNORE_NAME - 1;
  for (size_t i = 0; i < lim; i++)
  {
    const unsigned char c = (unsigned char)key[i];
    out[i] = (c >= 0x20 && c <= 0x7e) ? (char)c : '?';
  }
  out[lim] = 0;
}

static bool ignored(const ApiIgnore *ig, ApiIgnoreLog *ig_log, const char *key, size_t klen)
{
  bool hit = ig && ig->any;
  for (unsigned i = 0; ig && !hit && i < ig->n; i++)
    hit = json_eq(key, klen, ig->name[i]);
  if (!hit)
    return false;
  if (!ig_log)
    return true;
  char clean[API_IGNORE_NAME];
  sanitize_key(key, klen, clean);
  bool new_name = true;
  pthread_mutex_lock(&ig_log->mu);
  for (unsigned i = 0; new_name && i < ig_log->n_said; i++)
    new_name = strcmp(ig_log->said[i], clean) != 0;
  if (new_name && ig_log->n_said < API_IGNORE_MAX)
  {
    snprintf(ig_log->said[ig_log->n_said++], API_IGNORE_NAME, "%s", clean);
    fprintf(stderr, "osmos-api: a request's field %s ignored (osmos.json ignore_fields)\n", clean);
  }
  pthread_mutex_unlock(&ig_log->mu);
  return true;
}

/* a field known since 0.36.2, NULL when ignore_fields drops it: an osmos.json written when it was unknown keeps working */
static const Json *unless_ignored(const Json *body, const char *key, const ApiIgnore *ig, ApiIgnoreLog *ig_log)
{
  const Json *v = json_get(body, key);
  return v && ignored(ig, ig_log, key, strlen(key)) ? NULL : v;
}

static bool fields_known(const Json *body, const ApiIgnore *ig, ApiIgnoreLog *ig_log, char *err)
{
  for (size_t i = 0; i < body->n; i++)
  {
    if (memchr(body->key[i], '\0', body->klen[i]))
      return osmos_fail(err, "a request field name holds a NUL byte");
    bool known = false;
    for (size_t k = 0; !known && k < sizeof kFields / sizeof *kFields; k++)
      known = json_eq(body->key[i], body->klen[i], kFields[k]);
    if (!known && !ignored(ig, ig_log, body->key[i], body->klen[i]))
    {
      char clean[API_IGNORE_NAME];
      sanitize_key(body->key[i], body->klen[i], clean);
      return osmos_fail(
          err, "%s: a field osmos does not take (refused, not ignored; add it to osmos.json ignore_fields to drop it)",
          clean);
    }
  }
  const Json *store = json_get(body, "store");
  if (store && store->type != JSON_NULL && store->type != JSON_FALSE)
    return osmos_fail(err, "store: osmos keeps no completions (false or absent)");
  const Json *model = json_get(body, "model"), *user = json_get(body, "user");
  const Json *sid = unless_ignored(body, "safety_identifier", ig, ig_log);
  const Json *pck = unless_ignored(body, "prompt_cache_key", ig, ig_log);
  const Json *tier = unless_ignored(body, "service_tier", ig, ig_log);
  const Json *mod = unless_ignored(body, "modalities", ig, ig_log);
  const Json *meta = json_get(body, "metadata"), *ptc = json_get(body, "parallel_tool_calls");
  if (model && model->type != JSON_NULL && (model->type != JSON_STRING || json_has_nul(model)))
    return osmos_fail(err, "model: a string");
  if (user && user->type != JSON_NULL && (user->type != JSON_STRING || json_has_nul(user)))
    return osmos_fail(err, "user: a string");
  if (sid && sid->type != JSON_NULL && (sid->type != JSON_STRING || json_has_nul(sid)))
    return osmos_fail(err, "safety_identifier: a string");
  if (pck && pck->type != JSON_NULL && (pck->type != JSON_STRING || json_has_nul(pck)))
    return osmos_fail(err, "prompt_cache_key: a string");
  if (tier && tier->type != JSON_NULL &&
      !(tier->type == JSON_STRING && (json_eq(tier->s, tier->len, "auto") || json_eq(tier->s, tier->len, "default"))))
    return osmos_fail(err, "service_tier: auto or default only (other service tiers are not built)");
  if (mod && mod->type != JSON_NULL &&
      !(mod->type == JSON_ARRAY && mod->n == 1 && mod->item[0]->type == JSON_STRING &&
        json_eq(mod->item[0]->s, mod->item[0]->len, "text")))
    return osmos_fail(err, "modalities: text output only ([\"text\"] or absent)");
  if (meta && meta->type != JSON_NULL && meta->type != JSON_OBJECT)
    return osmos_fail(err, "metadata: an object");
  if (ptc && ptc->type != JSON_NULL && ptc->type != JSON_TRUE && ptc->type != JSON_FALSE)
    return osmos_fail(err, "parallel_tool_calls: true or false");
  return true;
}

static bool parse_max_tokens(const Json *v, const char *name, unsigned *out, bool *has_val, char *err)
{
  if (!v || v->type == JSON_NULL)
    return true;
  if (v->type == JSON_INT && v->s[0] != '-')
  {
    long long x = 0;
    if (json_num_i64(v, 1, REQ_MAX_TOKENS_CAP, &x))
      return *out = (unsigned)x, *has_val = true, true;
    /* positive integer above REQ_MAX_TOKENS_CAP (e.g. INT_MAX) saturates to REQ_MAX_TOKENS_CAP */
    if (v->len > 9 || (json_num_i64(v, (long long)REQ_MAX_TOKENS_CAP + 1, INT64_MAX, &x)))
      return *out = REQ_MAX_TOKENS_CAP, *has_val = true, true;
  }
  return osmos_fail(err, "%s: a positive integer", name);
}

static bool effort_is_off(const Dialect *d, const Json *eff)
{
  if (!eff || eff->type == JSON_NULL)
    return false;
  const bool ink = !strcmp(d->arch, "inkling2") || !strcmp(d->arch, "inkling2_loop");
  if (eff->type == JSON_STRING)
  {
    const char *p = eff->s;
    size_t len = eff->len;
    if (ink)
    {
      const size_t lead = qchat_space_lead(p, len);
      p += lead, len -= lead;
      len -= qchat_space_trail(p, len);
    }
    return json_eq(p, len, "none") || (d->off_effort && json_eq(p, len, d->off_effort));
  }
  double v = 0;
  return ink && json_num_f64(eff, &v) && v == 0.0;
}

/* centralized thinking / preserve_thinking validation across all dialects (fail closed) */
static bool validate_thinking(const Json *body, const Dialect *d, const ApiIgnore *ig, Request *r, char *err)
{
  const Json *th = json_get(body, "thinking"), *kw = json_get(body, "chat_template_kwargs");
  if (th && th->type != JSON_NULL && th->type != JSON_OBJECT)
    return osmos_fail(err, "thinking: an object (e.g. {\"type\": \"disabled\"})");
  static const char *const kThinkingKeys[] = {"type", "budget_tokens"};
  if (!keys_allowed(th, "thinking", kThinkingKeys, 2, err))
    return false;
  const Json *tt = th && th->type == JSON_OBJECT ? json_get(th, "type") : NULL;
  const Json *tbt = th && th->type == JSON_OBJECT ? json_get(th, "budget_tokens") : NULL;
  const Json *rbt = json_get(body, "reasoning_budget_tokens");
  unsigned budget_v = 0;
  bool has_tbt = false, has_rbt = false;
  if (tbt && tbt->type != JSON_NULL)
  {
    long long bv = 0;
    if (!json_num_i64(tbt, 1, REQ_MAX_TOKENS_CAP, &bv))
      return osmos_fail(err, "thinking.budget_tokens: a positive integer (1..%u)", REQ_MAX_TOKENS_CAP);
    budget_v = (unsigned)bv, has_tbt = true;
  }
  if (rbt && rbt->type != JSON_NULL)
  {
    long long bv = 0;
    if (!json_num_i64(rbt, 1, REQ_MAX_TOKENS_CAP, &bv))
      return osmos_fail(err, "reasoning_budget_tokens: a positive integer (1..%u)", REQ_MAX_TOKENS_CAP);
    if (has_tbt)
      return osmos_fail(err, "conflict thinking settings: set reasoning_budget_tokens or thinking.budget_tokens, not both");
    budget_v = (unsigned)bv, has_rbt = true;
  }
  bool tt_en = false, tt_dis = false;
  if (tt && tt->type != JSON_NULL)
  {
    if (tt->type != JSON_STRING || json_has_nul(tt))
      return osmos_fail(err, "thinking.type: enabled or disabled");
    tt_en = json_eq(tt->s, tt->len, "enabled");
    tt_dis = json_eq(tt->s, tt->len, "disabled");
    if (!tt_en && !tt_dis)
      return osmos_fail(err, "thinking.type: enabled or disabled");
  }
  if (kw && kw->type != JSON_NULL && kw->type != JSON_OBJECT)
    return osmos_fail(err, "chat_template_kwargs: an object");
  static const char *const kKwKeys[] = {"enable_thinking", "reasoning_effort", "preserve_thinking",
                                        "preserved_thinking"};
  if (!keys_allowed(kw, "chat_template_kwargs", kKwKeys, 4, err))
    return false;
  const Json *rs = r->reasoning_ignored ? NULL : json_get(body, "reasoning");
  if (rs && rs->type != JSON_NULL && rs->type != JSON_OBJECT)
    return osmos_fail(err, "reasoning: an object (e.g. {\"effort\": \"high\"})");
  static const char *const kReasoningKeys[] = {"effort"};
  if (!(ig && ig->any) && !keys_allowed(rs, "reasoning", kReasoningKeys, 1, err))
    return false;
  const Json *re_top = json_get(body, "reasoning_effort");
  const Json *re_kw = json_get(kw, "reasoning_effort");
  const Json *re_obj = rs && rs->type == JSON_OBJECT ? json_get(rs, "effort") : NULL;
  if (((re_top && re_top->type != JSON_NULL) || (re_kw && re_kw->type != JSON_NULL)) && re_obj &&
      re_obj->type != JSON_NULL)
    return osmos_fail(err, "conflict thinking settings: set reasoning_effort or reasoning.effort, not both");
  const Json *eff = request_effort(body, r);
  if (json_has_nul(eff))
    return osmos_fail(err, "reasoning_effort holds a NUL byte");
  const Json *et = json_get(kw, "enable_thinking");
  if (et && et->type != JSON_TRUE && et->type != JSON_FALSE && et->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.enable_thinking: true or false");
  if ((tt_en && et && et->type == JSON_FALSE) || (tt_dis && et && et->type == JSON_TRUE))
    return osmos_fail(err, "conflict thinking settings: thinking.type and chat_template_kwargs.enable_thinking disagree");
  const Json *pa = json_get(kw, "preserve_thinking"), *pb = json_get(kw, "preserved_thinking");
  if (pa && pa->type != JSON_TRUE && pa->type != JSON_FALSE && pa->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.preserve_thinking: true or false");
  if (pb && pb->type != JSON_TRUE && pb->type != JSON_FALSE && pb->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.preserved_thinking: true or false");
  const bool ha = pa && pa->type != JSON_NULL, hb = pb && pb->type != JSON_NULL;
  if (ha && hb && pa->type != pb->type)
    return osmos_fail(err, "chat_template_kwargs: preserve_thinking and preserved_thinking disagree");
  if ((ha || hb) && !d->has_preserve)
    return osmos_fail(err, "chat_template_kwargs.preserve_thinking: %s's template has no preserve_thinking option",
                      d->arch);
  r->preserve_given = ha || hb;
  r->preserve = r->preserve_given ? (ha ? pa->type == JSON_TRUE : pb->type == JSON_TRUE) : r->preserve_default;
  const bool forced_on = tt_en || (et && et->type == JSON_TRUE);
  const bool forced_off = tt_dis || (et && et->type == JSON_FALSE);
  if (eff && eff->type != JSON_NULL)
  {
    r->effort_given = true;
    if (effort_is_off(d, eff))
    {
      if (forced_on)
        return osmos_fail(err, "conflict thinking settings: thinking enabled with reasoning_effort=%.*s",
                          eff->type == JSON_STRING ? (int)(eff->len < 32 ? eff->len : 32) : 1,
                          eff->type == JSON_STRING ? eff->s : "0");
      r->mode = CHAT_PLAIN;
    }
    else
    {
      if (forced_off)
        return osmos_fail(err, "conflict thinking settings: thinking disabled with reasoning_effort=%.*s",
                          eff->type == JSON_STRING ? (int)(eff->len < 32 ? eff->len : 32) : 5,
                          eff->type == JSON_STRING ? eff->s : "(set)");
      r->mode = CHAT_THINKING;
    }
  }
  else
    r->mode = forced_off ? CHAT_PLAIN : CHAT_THINKING;
  if ((has_tbt || has_rbt) && r->mode == CHAT_PLAIN)
    return osmos_fail(err, "conflict thinking settings: thinking budget set while thinking is disabled");
  r->reasoning_budget_tokens = budget_v;
  return true;
}

bool request_read_with(const Json *body, const Dialect *d, bool fill_orphans, bool preserve_default, bool preserve_set,
                       double temperature, double top_p, unsigned top_k, double min_p, size_t tree_budget,
                       const ApiIgnore *ignore, ApiIgnoreLog *ig_log, Request *r, char err[OSMOS_ERR])
{
  memset(r, 0, sizeof *r);
  if (!body || body->type != JSON_OBJECT)
    return osmos_fail(err, "the body: a JSON object");
  if (!fields_known(body, ignore, ig_log, err))
    return false;
  for (unsigned i = 0; ignore && i < ignore->n; i++) /* by name alone: under "*" its effort is read, as a known field's */
    r->reasoning_ignored = r->reasoning_ignored || !strcmp(ignore->name[i], "reasoning");
  r->preserve = true, r->preserve_default = preserve_default, r->preserve_set = preserve_set;
  r->tree_budget = tree_budget ? tree_budget : API_TREE_MAX;
  const Json *msgs = json_get(body, "messages");
  if (!msgs || msgs->type != JSON_ARRAY || !msgs->n)
    return osmos_fail(err, "messages: a non-empty list is needed");
  for (size_t i = 0; i < msgs->n; i++)
  {
    const Json *m = msgs->item[i];
    if (m->type != JSON_OBJECT)
      return osmos_fail(err, "messages: each an object");
    for (size_t k = 0; k < m->n; k++)
      if (memchr(m->key[k], '\0', m->klen[k]))
        return osmos_fail(err, "messages: a key holds a NUL byte");
    if (json_has_nul(json_get(m, "role")))
      return osmos_fail(err, "messages: a role holds a NUL byte");
  }
  r->temperature = temperature, r->top_p = top_p;
  if (!number(json_get(body, "temperature"), 0, false, REQ_TEMP_MAX, &r->temperature) ||
      (r->temperature > 0 && r->temperature < (double)FLT_MIN))
    return osmos_fail(err, "temperature: 0 (greedy) or a positive float (at least 1.2e-38, 100 at most)");
  if (!number(json_get(body, "top_p"), (double)FLT_MIN, false, 1, &r->top_p))
    return osmos_fail(err, "top_p: a float above 0 (at least 1.2e-38), 1 at most");
  r->top_k = top_k;
  const Json *tk = json_get(body, "top_k");
  if (tk && tk->type != JSON_NULL)
  {
    long long tkv = 0;
    if (!json_num_i64(tk, -1, REQ_MAX_TOKENS_CAP, &tkv))
      return osmos_fail(err, "top_k: an integer, 0 or -1 (every token) or more");
    r->top_k = tkv > 0 ? (unsigned)tkv : 0;
  }
  r->min_p = min_p;
  if (!number(json_get(body, "min_p"), 0, false, 1, &r->min_p))
    return osmos_fail(err, "min_p: a float in [0, 1] (0 off)");
  const Json *seed = json_get(body, "seed");
  long long seed_v = 0;
  if (seed && seed->type != JSON_NULL && !json_num_i64(seed, 0, INT64_MAX, &seed_v))
    return osmos_fail(err, "seed: an integer, 0 or more");
  r->seed = seed && seed->type == JSON_INT ? (unsigned long long)seed_v : drawn_seed();
  r->sampled = r->temperature > 0;
  const Json *stop = json_get(body, "stop"), *n = json_get(body, "n"), *choice = json_get(body, "tool_choice");
  if (stop && stop->type != JSON_NULL && !(stop->type == JSON_ARRAY && !stop->n))
    return osmos_fail(err, "stop: stop strings are not built (the model's own end of turn ends it)");
  if (n && n->type != JSON_NULL && sampled(n, 1))
    return osmos_fail(err, "n: one choice a request");
  const char *const zero[] = {"presence_penalty", "frequency_penalty", "top_logprobs"};
  for (size_t k = 0; k < sizeof zero / sizeof *zero; k++)
    if (sampled(json_get(body, zero[k]), 0))
      return osmos_fail(err, "%s: penalties and log-probabilities are not built", zero[k]);
  if (sampled(json_get(body, "repetition_penalty"), 1))
    return osmos_fail(err, "repetition_penalty: penalties are not built");
  const Json *bias = json_get(body, "logit_bias"), *lp = json_get(body, "logprobs");
  if (bias && bias->type != JSON_NULL && !(bias->type == JSON_OBJECT && !bias->n))
    return osmos_fail(err, "logit_bias: a bias is not built");
  if (lp && lp->type != JSON_NULL && lp->type != JSON_FALSE)
    return osmos_fail(err, "logprobs: log-probabilities are not built");
  const Json *tl = json_get(body, "tools");
  const bool no_tools = !tl || tl->type == JSON_NULL || (tl->type == JSON_ARRAY && !tl->n);
  if (choice && !(choice->type == JSON_STRING && json_eq(choice->s, choice->len, "auto")) &&
      choice->type != JSON_NULL &&
      !(no_tools && choice->type == JSON_STRING && json_eq(choice->s, choice->len, "none")))
    return osmos_fail(err, "tool_choice: auto only (a forced or a disabled call is not built)");
  if (!validate_thinking(body, d, ignore, r, err))
    return false;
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
  loop_read_with(msgs, !no_tools, r->tree_budget, &r->loop);
  const Json *os = json_get(body, "osmos"), *fo = json_get(os, "fill_orphans");
  if (os && os->type != JSON_OBJECT && os->type != JSON_NULL)
    return osmos_fail(err, "osmos: an object (its fill_orphans)");
  static const char *const kOsmosKeys[] = {"fill_orphans"};
  if (!keys_allowed(os, "osmos", kOsmosKeys, 1, err))
    return false;
  if (fo && fo->type != JSON_TRUE && fo->type != JSON_FALSE && fo->type != JSON_NULL)
    return osmos_fail(err, "osmos.fill_orphans: true or false");
  const bool fill = fo && fo->type != JSON_NULL ? fo->type == JSON_TRUE : fill_orphans;
  LoopFillView fview;
  bool use_view = false;
  if (fill && r->loop.n_orphan_calls)
  {
    if (!loop_fill_view_create(body, r->tree_budget, &fview, err))
      return false;
    use_view = true;
    r->loop.filled = true;
  }
  const bool read = d->read(d, use_view ? &fview.body : body, r, err);
  if (use_view)
    loop_fill_view_destroy(&fview);
  if (!read)
    return request_free(r), false;
  /* validate both max_tokens and max_completion_tokens; max_completion_tokens takes precedence if set */
  unsigned mt_v = 0, mct_v = 0;
  bool has_mt = false, has_mct = false;
  if (!parse_max_tokens(json_get(body, "max_tokens"), "max_tokens", &mt_v, &has_mt, err) ||
      !parse_max_tokens(json_get(body, "max_completion_tokens"), "max_completion_tokens", &mct_v, &has_mct, err))
    return request_free(r), false;
  r->max_tokens = has_mct ? mct_v : has_mt ? mt_v : 0;
  const Json *st = json_get(body, "stream"), *so = json_get(body, "stream_options");
  if (st && st->type != JSON_NULL && st->type != JSON_TRUE && st->type != JSON_FALSE)
    return request_free(r), osmos_fail(err, "stream: true or false");
  if (so && so->type != JSON_NULL && so->type != JSON_OBJECT)
    return request_free(r), osmos_fail(err, "stream_options: an object");
  static const char *const kStreamOptKeys[] = {"include_usage", "include_obfuscation"};
  if (!keys_allowed(so, "stream_options", kStreamOptKeys, 2, err))
    return request_free(r), false;
  r->stream = st && st->type == JSON_TRUE;
  const Json *iu = json_get(so, "include_usage");
  if (iu && iu->type != JSON_NULL && iu->type != JSON_TRUE && iu->type != JSON_FALSE)
    return request_free(r), osmos_fail(err, "stream_options.include_usage: true or false");
  const Json *io = json_get(so, "include_obfuscation");
  if (io && io->type != JSON_NULL && io->type != JSON_FALSE)
    return request_free(r),
           osmos_fail(err, "stream_options.include_obfuscation: stream obfuscation is not built (false or absent)");
  r->usage = iu && iu->type == JSON_TRUE;
  const Json *cp = json_get(body, "cache_prompt");
  if (cp && cp->type != JSON_NULL && cp->type != JSON_TRUE && cp->type != JSON_FALSE)
    return request_free(r), osmos_fail(err, "cache_prompt: true or false");
  r->no_cache = cp && cp->type == JSON_FALSE;
  return true;
}

bool request_read(const Json *body, const Dialect *d, bool fill_orphans, bool preserve_default, double temperature,
                  double top_p, unsigned top_k, const ApiIgnore *ignore, Request *r, char err[OSMOS_ERR])
{
  return request_read_with(body, d, fill_orphans, preserve_default, false, temperature, top_p, top_k, 0.0,
                           API_TREE_MAX, ignore, NULL, r, err);
}
