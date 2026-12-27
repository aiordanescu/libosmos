#define _GNU_SOURCE
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_parse_impl.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/err.h"

/* a completion read back as the message the template renders it from (osmos/text/chat_hy4.h): the reasoning before
   the think block's end, the content before the calls, each call's arguments typed by its tool's schema. the
   template writes no whitespace between its tags: none read */

/* one call from rest: its JSON into calls */
static bool call(Span *rest, const Json *tools, const HchatTokens *t, const char *const *refused, JsonBuf *calls,
                 const char *shape, const char *text, bool *oom_out, char *err)
{
  Span fn;
  if (!cspan_take(rest, t->call))
    return osmos_fail(err, "a tool call not opened");
  const char *k = memmem(rest->p, rest->n, t->key, strlen(t->key));
  const char *c = memmem(rest->p, rest->n, t->call_end, strlen(t->call_end));
  if (!c)
    return osmos_fail(err, "a tool call not closed");
  fn = (Span){rest->p, (size_t)((k && k < c ? k : c) - rest->p)};
  *rest = cspan_past(*rest, fn.n);
  Span rfn = cspan_on(fn, shape, text);
  while (rfn.n && *rfn.p == ' ')
    rfn.p++, rfn.n--;
  while (rfn.n && rfn.p[rfn.n - 1] == ' ')
    rfn.n--;
  if (!rfn.n || memchr(rfn.p, '<', rfn.n) || memchr(rfn.p, '\0', rfn.n) || !cspan_clean(fn, refused))
    return osmos_fail(err, "a tool call's name empty, or holding '<', NUL or a special token");
  JsonBuf args = {0};
  ChatParams seen;
  chat_params_init(&seen, false);
  json_puts(&args, "{");
  while (cspan_take(rest, t->key))
  {
    Span key, raw;
    bool ok = cspan_upto(rest, t->key_end, &key) && cspan_take(rest, t->value) && cspan_upto(rest, t->value_end, &raw) &&
              cspan_clean(key, refused) && cspan_clean(raw, refused);
    const Span rkey = ok ? cspan_on(key, shape, text) : (Span){"", 0};
    const Span rraw = ok ? cspan_on(raw, shape, text) : (Span){"", 0};
    ok = ok && !memchr(rkey.p, '<', rkey.n) && !memchr(rkey.p, '\0', rkey.n);
    const int dup = ok ? chat_params_add(&seen, rkey.p, rkey.n) : 0;
    if (!ok || dup <= 0)
    {
      if (dup < 0 && oom_out)
        *oom_out = true;
      return chat_params_free(&seen), free(args.p),
             osmos_fail(err, "%s", dup < 0 ? "out of memory" : "a tool call's argument malformed or repeated");
    }
    json_puts(&args, seen.n > 1 ? ", " : ""), json_dump_string(&args, rkey.p, rkey.n), json_puts(&args, ": ");
    chat_arg_value(&args, rraw.p, rraw.n, chat_arg_schema(tools, rfn.p, rfn.n, rkey.p, rkey.n));
  }
  chat_params_free(&seen);
  json_puts(&args, "}");
  if (!cspan_take(rest, t->call_end))
    return free(args.p), osmos_fail(err, "a tool call not closed after its arguments");
  chat_emit_call(calls, rfn.p, rfn.n, args.p, args.n);
  const bool oom = args.oom || calls->oom;
  free(args.p);
  if (oom && oom_out)
    *oom_out = true;
  return !oom || osmos_fail(err, "out of memory");
}

bool hchat_parse(const char *text, size_t len, bool thinking, const Json *tools, const HchatTokens *t, JsonBuf *out,
                 char err[OSMOS_ERR])
{
  return hchat_parse_shaped(text, text, len, thinking, tools, t, out, err);
}

bool hchat_parse_shaped(const char *text, const char *shape, size_t len, bool thinking, const Json *tools,
                        const HchatTokens *t, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !t || !out)
    return osmos_fail(err, "no completion, tokens or output");
  const size_t en = strlen(t->end);
  if (len < en || memcmp(shape + len - en, t->end, en))
    return osmos_fail(err, "no end of turn");
  const char *refused[HCHAT_REFUSED + 1];
  hchat_refused(t, refused);
  if (tools && tools->type != JSON_ARRAY)
    tools = NULL;
  Span body = {shape, len - en}, reasoning = {"", 0}, content;
  if (thinking && !cspan_upto(&body, t->think_end, &reasoning))
    return osmos_fail(err, "no end of the think block in a thinking completion");
  const char *at = memmem(body.p, body.n, t->calls, strlen(t->calls));
  content = (Span){body.p, at ? (size_t)(at - body.p) : body.n};
  Span rest = cspan_past(body, content.n);
  if (!cspan_clean(reasoning, refused) || !cspan_clean(content, refused))
    return osmos_fail(err, "a special token's text in the reasoning or the content");
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  if (cspan_take(&rest, t->calls))
  {
    for (size_t k = 0; !cspan_take(&rest, t->calls_end); k++)
    {
      json_puts(&calls, k ? ", " : "");
      if (!call(&rest, tools, t, refused, &calls, shape, text, NULL, err))
        return free(calls.p), false;
    }
    Span rrest = cspan_on(rest, shape, text);
    while (rest.n && (*rest.p == ' ' || *rest.p == '\t' || *rest.p == '\n' || *rest.p == '\r') &&
           (*rrest.p == ' ' || *rrest.p == '\t' || *rrest.p == '\n' || *rrest.p == '\r'))
      rest.p++, rest.n--, rrest.p++, rrest.n--;
    if (rest.n)
      return free(calls.p), osmos_fail(err, "text after the tool calls");
  }
  json_puts(&calls, "]");
  content = cspan_on(content, shape, text), reasoning = cspan_on(reasoning, shape, text);
  chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  const bool oom = calls.oom || out->oom;
  free(calls.p);
  return !oom || osmos_fail(err, "out of memory");
}

void hchat_loose(const char *text, const char *shape, size_t len, bool thinking, const Json *tools,
                 const HchatTokens *t, JsonBuf *out)
{
  if (!out)
    return;
  if (!text || !shape || !t)
  {
    out->oom = true;
    return;
  }
  const size_t en = strlen(t->end);
  if (len >= en && !memcmp(shape + len - en, t->end, en))
    len -= en;
  const char *refused[HCHAT_REFUSED + 1];
  hchat_refused(t, refused);
  if (tools && tools->type != JSON_ARRAY)
    tools = NULL;
  Span body = {shape, len}, reasoning = {"", 0};
  if (thinking && !cspan_upto(&body, t->think_end, &reasoning))
  {
    reasoning = body;
    body = (Span){shape + len, 0};
  }
  const char *at = body.n ? memmem(body.p, body.n, t->calls, strlen(t->calls)) : NULL;
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n};
  Span rest = cspan_past(body, content.n);
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  bool oom = false;
  if (cspan_take(&rest, t->calls))
  {
    for (size_t k = 0; rest.n && !cspan_take(&rest, t->calls_end);)
    {
      JsonBuf one = {0};
      char ignored[OSMOS_ERR] = "";
      if (!call(&rest, tools, t, refused, &one, shape, text, &oom, ignored))
      {
        free(one.p);
        break;
      }
      json_puts(&calls, k++ ? ", " : "");
      json_put(&calls, one.p ? one.p : "", one.n);
      oom |= one.oom;
      free(one.p);
      if (oom)
        break;
    }
  }
  json_puts(&calls, "]");
  content = cspan_on(content, shape, text);
  reasoning = reasoning.n ? cspan_on(reasoning, shape, text) : (Span){"", 0};
  if (calls.oom || oom)
    out->oom = true;
  else
    chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  free(calls.p);
}
