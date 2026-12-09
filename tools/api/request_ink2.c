#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dialect.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"
#include "api.h"

/* Inkling's reader: the messages as its template takes them (request_messages: a call's arguments an object, as it
   asks; a developer message a system one, as DeepSeek's and Qwen's readers take it - the template knows no other) -
   the tools apart, the reasoning effort as asked (a name or a number: its template names and bounds them). thinking
   off (enable_thinking false, thinking disabled) is the template's "none" - effort 0, its only off */

bool request_ink2(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *msgs = json_get(body, "messages"), *eff = request_effort(body);
  if (eff && eff->type != JSON_NULL)
  {
    if (eff->type == JSON_STRING)
    {
      const char *p = eff->s + qchat_space_lead(eff->s, eff->len), *q = eff->s + eff->len;
      q -= q > p ? qchat_space_trail(p, (size_t)(q - p)) : 0;
      static const char *const names[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
      bool ok = false;
      for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        ok = ok || json_eq(p, (size_t)(q - p), names[i]);
      if (!ok)
        return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
    }
    else if (eff->type == JSON_INT || eff->type == JSON_FLOAT)
    {
      const double v = eff->type == JSON_INT ? strtod(eff->s, NULL) : eff->f;
      if (!isfinite(v) || v < 0.0 || v > 0.99)
        return osmos_fail(err, "reasoning_effort must be in [0.0, 0.99]");
    }
    else
      return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
  }
  static const Json off = {.type = JSON_STRING, .s = (char *)"none", .len = 4};
  if (r->mode == CHAT_PLAIN)
    eff = &off;
  if (eff && eff->type != JSON_NULL)
  {
    JsonBuf b = {0};
    char jerr[OSMOS_ERR] = "";
    json_dump(&b, eff);
    r->effort_value = b.oom ? NULL : json_parse_within(b.p, b.n, API_TREE_MAX, NULL, jerr);
    free(b.p);
    if (!r->effort_value)
      return osmos_fail(err, "out of memory");
  }
  if (!request_messages(msgs, &r->messages, err))
    return false;
  return request_tools(body, &r->tools, err);
}
