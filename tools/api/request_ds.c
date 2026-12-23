/* DeepSeek's request reader (dialect.h): attaches validated top-level tools/response_format to first system message,
   unconditionally validates client-supplied messages[*].{tools,response_format} regardless of top-level fields */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "dialect.h"
#include "osmos/err.h"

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
    osmos_fail(err, "reasoning_effort: an integer 1-100 or a level's name (minimal, low, medium, high, xhigh, max, none)");
  return e;
}

static bool system_role(const Json *m)
{
  const Json *rv = json_get(m, "role");
  return rv && rv->type == JSON_STRING && (json_eq(rv->s, rv->len, "system") || json_eq(rv->s, rv->len, "developer"));
}

bool request_ds(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *msgs = json_get(body, "messages");
  const size_t budget = r->tree_budget ? r->tree_budget : API_TREE_MAX;
  JsonBuf rf_buf = {0};
  if (!request_format(body, &rf_buf, err))
    return free(rf_buf.p), false;
  Json *tl = NULL;
  if (!request_tools(body, budget, &tl, err))
    return free(rf_buf.p), false;
  /* unconditionally validate client-supplied messages[*].{tools,response_format} even when top-level fields exist */
  for (size_t i = 0; i < msgs->n; i++)
  {
    const Json *m = msgs->item[i];
    const Json *mt = json_get(m, "tools");
    if (mt && mt->type != JSON_NULL)
    {
      if (i > 0 || !system_role(m))
        return free(rf_buf.p), json_free(tl),
               osmos_fail(err, "messages[%zu].tools: pass top-level tools instead", i);
      Json *mt_valid = NULL;
      if (!request_tools(m, budget, &mt_valid, err))
        return free(rf_buf.p), json_free(tl), false;
      if (!tl)
        tl = mt_valid;
      else
        json_free(mt_valid);
    }
    const Json *mrf = json_get(m, "response_format");
    if (mrf && mrf->type != JSON_NULL)
    {
      if (i > 0 || !system_role(m) || mrf->type != JSON_OBJECT)
        return free(rf_buf.p), json_free(tl),
               osmos_fail(err, "messages[%zu].response_format: must be a JSON object on leading system message", i);
    }
  }
  size_t rem = budget;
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
    bool ok = sys && json_obj_put(sys, "role", 4, json_new_string("system", 6, &rem, &budget_hit), &rem, &budget_hit) &&
              json_obj_put(sys, "content", 7, json_new_string("", 0, &rem, &budget_hit), &rem, &budget_hit);
    if (ok && tl)
    {
      Json *t = tl;
      tl = NULL;
      ok = json_obj_put(sys, "tools", 5, t, &rem, &budget_hit);
    }
    if (ok && rf)
    {
      Json *f = rf;
      rf = NULL;
      ok = json_obj_put(sys, "response_format", 15, f, &rem, &budget_hit);
    }
    if (!ok)
      return json_free(sys), json_free(arr), json_free(tl), json_free(rf),
             osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
    arr->item[arr->n++] = sys;
  }
  for (size_t i = 0; i < msgs->n; i++)
  {
    const bool keep_native_rf = (i == 0 && !has_rf && system_role(msgs->item[0]));
    const JsonMsgClone opt = {.ensure_role = true,
                              .skip_tools = true,
                              .skip_rf = !keep_native_rf,
                              .attach_tools = i == 0 && first ? &tl : NULL,
                              .attach_rf = i == 0 && first ? &rf : NULL};
    Json *cm = json_clone_message(msgs->item[i], &opt, &rem, &budget_hit, err);
    if (!cm)
      return json_free(arr), json_free(tl), json_free(rf),
             osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
    arr->item[arr->n++] = cm;
  }
  json_free(tl), json_free(rf);
  r->messages = arr;
  r->effort = r->mode == CHAT_PLAIN ? 75 : effort_of(request_effort(body, r), err);
  return r->effort >= 0;
}
