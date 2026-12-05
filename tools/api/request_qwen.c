#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dialect.h"
#include "osmos/err.h"

/* Qwen's reader: the messages as its template takes them (request_messages) - the tools apart, the reasoning
   effort's word as asked (the template names the ones it takes), preserve_thinking */

bool request_qwen(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *msgs = json_get(body, "messages"), *eff = request_effort(body);
  const Json *pt = json_get(json_get(body, "chat_template_kwargs"), "preserve_thinking");
  JsonBuf rf = {0};
  const bool rf_ok = request_format(body, &rf, err), formatted = rf.n > 0;
  free(rf.p);
  if (!rf_ok)
    return false;
  if (formatted)
    return osmos_fail(err, "response_format: Qwen's template has no response format (text only)");
  if (eff && eff->type != JSON_NULL && (eff->type != JSON_STRING || eff->len >= sizeof r->level))
    return osmos_fail(err, "reasoning_effort: low, medium, high, xhigh or none");
  if (pt && pt->type != JSON_TRUE && pt->type != JSON_FALSE && pt->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.preserve_thinking: true or false");
  if (eff && eff->type == JSON_STRING && r->mode == CHAT_THINKING)
    memcpy(r->level, eff->s, eff->len + 1);
  r->preserve = !pt || pt->type != JSON_FALSE;
  if (!request_messages(msgs, &r->messages, err))
    return false;
  return request_tools(body, &r->tools, err);
}

/* Qwen4's reader: supports xhigh / high (default) / low / off (plus OpenAI's "none" -> off, and its "medium" ->
   high, "minimal" -> low: clients send them by default, the template names neither), checks conflicts with
   chat_template_kwargs.enable_thinking and thinking.type="disabled" (encoding_qwen4.py's THINKING_MAPPING);
   preserve_thinking the request's, else the pack's (osmos.json's, else the template's: on) */
bool request_qwen4(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *msgs = json_get(body, "messages"), *eff = request_effort(body);
  const Json *kw = json_get(body, "chat_template_kwargs");
  const Json *pt = json_get(kw, "preserve_thinking"), *et = json_get(kw, "enable_thinking");
  JsonBuf rf = {0};
  const bool rf_ok = request_format(body, &rf, err), formatted = rf.n > 0;
  free(rf.p);
  if (!rf_ok)
    return false;
  if (formatted)
    return osmos_fail(err, "response_format: Qwen4's template has no response format (text only)");
  if (et && et->type != JSON_TRUE && et->type != JSON_FALSE && et->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.enable_thinking: true or false");
  if (pt && pt->type != JSON_TRUE && pt->type != JSON_FALSE && pt->type != JSON_NULL)
    return osmos_fail(err, "chat_template_kwargs.preserve_thinking: true or false");
  if (eff && eff->type != JSON_NULL && (eff->type != JSON_STRING || eff->len >= sizeof r->level))
    return osmos_fail(err, "reasoning_effort: xhigh, high, medium, low, minimal, off or none");
  if (eff && eff->type == JSON_STRING)
  {
    const bool off = !strcmp(eff->s, "off") || !strcmp(eff->s, "none");
    if (off)
    {
      if (et && et->type == JSON_TRUE)
        return osmos_fail(err, "conflict thinking settings: enable_thinking=true with reasoning_effort=%s", eff->s);
      r->mode = CHAT_PLAIN;
      r->level[0] = 0;
    }
    else
    {
      if (r->mode == CHAT_PLAIN)
        return osmos_fail(err, "conflict thinking settings: thinking disabled with reasoning_effort=%s", eff->s);
      const char *word = !strcmp(eff->s, "medium") ? "high" : !strcmp(eff->s, "minimal") ? "low" : eff->s;
      snprintf(r->level, sizeof r->level, "%s", word);
    }
  }
  r->preserve = pt && pt->type != JSON_NULL ? pt->type == JSON_TRUE : r->preserve_default;
  if (!request_messages(msgs, &r->messages, err))
    return false;
  return request_tools(body, &r->tools, err);
}
