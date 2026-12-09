#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dialect.h"
#include "osmos/err.h"
#include "api.h"

/* DeepSeek's reader: tools and the response format's schema (the encoding's
   response_format) onto the first system message, an empty one put first if none; the reasoning effort as the
   encoding's budget (DESIGN.md, "osmos-api: the mapping") */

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

/* a message written back with its role DeepSeek's (developer: system) and `reasoning` as reasoning_content; tools
   and a response format's schema (JSON text, rf) given in place of its own */
static void message(JsonBuf *b, const Json *m, const Json *tools, const JsonBuf *rf)
{
  const Json *rv = json_get(m, "role");
  const Json *rc = json_get(m, "reasoning_content");
  const bool has_rc = rc && rc->type != JSON_NULL && !(rc->type == JSON_STRING && !rc->len);
  const bool drop_rc = !has_rc && rc && json_get(m, "reasoning") != NULL;
  json_puts(b, "{\"role\": ");
  if (rv && rv->type == JSON_STRING && json_eq(rv->s, rv->len, "developer"))
    json_puts(b, "\"system\"");
  else if (rv && rv->type == JSON_STRING)
    json_dump_string(b, rv->s, rv->len);
  else
    json_puts(b, "\"\"");
  for (size_t i = 0; i < m->n; i++)
  {
    const char *k = m->key[i];
    const size_t kl = m->klen[i];
    if (json_eq(k, kl, "role") || (json_eq(k, kl, "reasoning") && has_rc) ||
        (drop_rc && json_eq(k, kl, "reasoning_content")) || (tools && json_eq(k, kl, "tools")) ||
        (rf && json_eq(k, kl, "response_format")))
      continue;
    json_puts(b, ", ");
    if (json_eq(k, kl, "reasoning"))
      json_puts(b, "\"reasoning_content\"");
    else
      json_dump_string(b, k, kl);
    json_puts(b, ": "), json_dump(b, m->item[i]);
  }
  if (tools)
    json_puts(b, ", \"tools\": "), json_dump(b, tools);
  if (rf)
    json_puts(b, ", \"response_format\": "), json_put(b, rf->p, rf->n);
  json_puts(b, "}");
}

static bool system_role(const Json *m)
{
  const Json *rv = json_get(m, "role");
  return rv && rv->type == JSON_STRING && (json_eq(rv->s, rv->len, "system") || json_eq(rv->s, rv->len, "developer"));
}

bool request_ds(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *msgs = json_get(body, "messages");
  JsonBuf rf = {0};
  if (!request_format(body, &rf, err))
    return free(rf.p), false;
  Json *tl = NULL;
  if (!request_tools(body, &tl, err))
    return free(rf.p), false;
  const bool has_rf = rf.n > 0, head = tl || has_rf, first = head && system_role(msgs->item[0]);
  JsonBuf b = {0};
  char jerr[OSMOS_ERR] = "";
  json_puts(&b, "[");
  if (head && !first)
  {
    json_puts(&b, "{\"role\": \"system\", \"content\": \"\"");
    if (tl)
      json_puts(&b, ", \"tools\": "), json_dump(&b, tl);
    if (has_rf)
      json_puts(&b, ", \"response_format\": "), json_put(&b, rf.p, rf.n);
    json_puts(&b, "}, ");
  }
  for (size_t i = 0; i < msgs->n; i++)
  {
    json_puts(&b, i ? ", " : "");
    message(&b, msgs->item[i], i == 0 && first ? tl : NULL, i == 0 && first && has_rf ? &rf : NULL);
  }
  json_puts(&b, "]");
  json_free(tl);
  if (rf.oom)
    b.oom = true;
  free(rf.p);
  r->messages = b.oom ? NULL : json_parse_within(b.p, b.n, API_TREE_MAX, NULL, jerr);
  free(b.p);
  if (!r->messages)
    return osmos_fail(err, "%s", jerr[0] ? jerr : "out of memory");
  const Json *eff = request_effort(body);
  const bool eff_none = eff && eff->type == JSON_STRING && json_eq(eff->s, eff->len, "none");
  if (eff && eff->type != JSON_NULL && !eff_none && effort_of(eff, err) < 0)
    return false;
  r->effort = r->mode == CHAT_PLAIN ? 75 : effort_of(eff, err);
  return r->effort >= 0;
}
