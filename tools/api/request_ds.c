#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dialect.h"
#include "osmos/err.h"
#include "api.h"

/* DeepSeek's reader: tools and the response format's schema (the encoding's
   response_format) onto the first system message, an empty one put first if none; the reasoning effort as the
   encoding's budget (DESIGN.md, "osmos-api: the mapping"). built directly as an owned Json tree */

static int effort_of(const Json *v, char *err)
{
  if (v && v->type == JSON_STRING)
  {
    const char *names[] = {"minimal", "low", "medium", "high", "xhigh", "max"};
    const int budget[] = {50, 50, 75, 75, 100, 100};
    for (int i = 0; i < 6; i++)
      if (json_eq(v->s, v->len, names[i]))
        return budget[i];
    return osmos_fail(err, "reasoning_effort: minimal, low, medium, high, xhigh, max, none or 1-100"), -1;
  }
  char cerr[OSMOS_ERR] = "";
  const int e = chat_effort(v, cerr);
  if (e < 0)
    osmos_fail(err, "reasoning_effort: an integer 1-100 or a level's name");
  return e;
}

static bool obj_put(Json *o, const char *k, size_t kl, Json *v, size_t *rem, bool *budget_hit)
{
  if (!v)
    return false;
  const size_t at = o->n;
  o->key[at] = json_dup_key(k, kl, rem, budget_hit);
  if (!o->key[at])
    return json_free(v), false;
  o->klen[at] = kl, o->item[at] = v, o->n = at + 1;
  return true;
}

/* clone message with role DeepSeek's (developer: system) and `reasoning` as reasoning_content; takes ownership of
   *tools_io and *rf_io (setting them to NULL on transfer or freeing on error) */
static Json *clone_ds_message(const Json *m, Json **tools_io, Json **rf_io, size_t *rem, bool *budget_hit)
{
  const bool take_tools = tools_io && *tools_io;
  const bool take_rf = rf_io && *rf_io;
  const Json *rv = json_get(m, "role");
  const Json *rc = json_get(m, "reasoning_content");
  const bool has_rc = rc && rc->type != JSON_NULL && !(rc->type == JSON_STRING && !rc->len);
  const bool drop_rc = !has_rc && rc && json_get(m, "reasoning") != NULL;
  size_t count = 1 + (take_tools ? 1 : 0) + (take_rf ? 1 : 0);
  for (size_t i = 0; i < m->n; i++)
  {
    const char *k = m->key[i];
    const size_t kl = m->klen[i];
    if (json_eq(k, kl, "role") || (json_eq(k, kl, "reasoning") && has_rc) ||
        (drop_rc && json_eq(k, kl, "reasoning_content")) || (take_tools && json_eq(k, kl, "tools")) ||
        (take_rf && json_eq(k, kl, "response_format")))
      continue;
    count++;
  }
  Json *o = json_new_container(JSON_OBJECT, count, rem, budget_hit);
  if (!o)
    return NULL;
  Json *role_v = rv && rv->type == JSON_STRING && json_eq(rv->s, rv->len, "developer")
                     ? json_new_string("system", 6, rem, budget_hit)
                 : rv && rv->type == JSON_STRING ? json_new_string(rv->s, rv->len, rem, budget_hit)
                                                 : json_new_string("", 0, rem, budget_hit);
  if (!obj_put(o, "role", 4, role_v, rem, budget_hit))
    return json_free(o), NULL;
  for (size_t i = 0; i < m->n; i++)
  {
    const char *k = m->key[i];
    const size_t kl = m->klen[i];
    if (json_eq(k, kl, "role") || (json_eq(k, kl, "reasoning") && has_rc) ||
        (drop_rc && json_eq(k, kl, "reasoning_content")) || (take_tools && json_eq(k, kl, "tools")) ||
        (take_rf && json_eq(k, kl, "response_format")))
      continue;
    const bool is_r = json_eq(k, kl, "reasoning");
    Json *val = json_clone_within(m->item[i], rem, budget_hit);
    if (!obj_put(o, is_r ? "reasoning_content" : k, is_r ? 17 : kl, val, rem, budget_hit))
      return json_free(o), NULL;
  }
  if (take_tools)
  {
    Json *t = *tools_io;
    *tools_io = NULL;
    if (!obj_put(o, "tools", 5, t, rem, budget_hit))
      return json_free(o), NULL;
  }
  if (take_rf)
  {
    Json *r = *rf_io;
    *rf_io = NULL;
    if (!obj_put(o, "response_format", 15, r, rem, budget_hit))
      return json_free(o), NULL;
  }
  return o;
}

static bool system_role(const Json *m)
{
  const Json *rv = json_get(m, "role");
  return rv && rv->type == JSON_STRING && (json_eq(rv->s, rv->len, "system") || json_eq(rv->s, rv->len, "developer"));
}

bool request_ds(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *msgs = json_get(body, "messages");
  JsonBuf rf_buf = {0};
  if (!request_format(body, &rf_buf, err))
    return free(rf_buf.p), false;
  Json *tl = NULL;
  if (!request_tools(body, &tl, err))
    return free(rf_buf.p), false;
  size_t rem = API_TREE_MAX;
  bool budget_hit = false;
  Json *rf = NULL;
  if (rf_buf.n > 0)
  {
    char jerr[OSMOS_ERR] = "";
    size_t used = 0;
    rf = rf_buf.oom ? NULL : json_parse_within(rf_buf.p, rf_buf.n, rem, &used, jerr);
    free(rf_buf.p), rf_buf.p = NULL;
    if (!rf)
      return json_free(tl), osmos_fail(err, "%s", jerr[0] ? jerr : "out of memory");
    rem = used <= rem ? rem - used : 0;
  }
  else
    free(rf_buf.p);
  const bool has_rf = rf != NULL, head = tl || has_rf, first = head && system_role(msgs->item[0]);
  const size_t extra = (head && !first) ? 1 : 0;
  Json *arr = json_new_container(JSON_ARRAY, msgs->n + extra, &rem, &budget_hit);
  if (!arr)
    return json_free(tl), json_free(rf),
           osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
  if (extra)
  {
    Json *sys = json_new_container(JSON_OBJECT, 2 + (tl ? 1 : 0) + (rf ? 1 : 0), &rem, &budget_hit);
    bool ok = sys && obj_put(sys, "role", 4, json_new_string("system", 6, &rem, &budget_hit), &rem, &budget_hit) &&
              obj_put(sys, "content", 7, json_new_string("", 0, &rem, &budget_hit), &rem, &budget_hit);
    if (ok && tl)
    {
      Json *t = tl;
      tl = NULL;
      ok = obj_put(sys, "tools", 5, t, &rem, &budget_hit);
    }
    if (ok && rf)
    {
      Json *f = rf;
      rf = NULL;
      ok = obj_put(sys, "response_format", 15, f, &rem, &budget_hit);
    }
    if (!ok)
      return json_free(sys), json_free(arr), json_free(tl), json_free(rf),
             osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
    arr->item[arr->n++] = sys;
  }
  for (size_t i = 0; i < msgs->n; i++)
  {
    Json *cm = clone_ds_message(msgs->item[i], i == 0 && first ? &tl : NULL, i == 0 && first ? &rf : NULL, &rem,
                                &budget_hit);
    if (!cm)
      return json_free(arr), json_free(tl), json_free(rf),
             osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
    arr->item[arr->n++] = cm;
  }
  json_free(tl), json_free(rf);
  r->messages = arr;
  const Json *eff = request_effort(body);
  const bool eff_none = eff && eff->type == JSON_STRING && json_eq(eff->s, eff->len, "none");
  if (eff && eff->type != JSON_NULL && !eff_none && effort_of(eff, err) < 0)
    return false;
  r->effort = r->mode == CHAT_PLAIN ? 75 : effort_of(eff, err);
  return r->effort >= 0;
}
