#define _GNU_SOURCE
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_qwen_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen4.h"

/* a completion read back as the message the template would render it from (osmos/text/chat_qwen.h): the reasoning
   before </think>, the content before the first <tool_call>, each call's parameters typed by its tool's schema */

const char *const qchat_refused[] = {"<|im_start|>",   QCHAT_EOS,        "<|endoftext|>",   "<|vision_start|>",
                                     "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>",   "<|video_pad|>",
                                     "<tool_response>", "</tool_response>", "<|audio_start|>", "<|audio_end|>",
                                     "<|audio_pad|>",  NULL};

/* rest past lit (after whitespace), or false */
static bool take_ws(Span *rest, const char *lit)
{
  Span r = cspan_lstrip(*rest);
  if (!cspan_take(&r, lit))
    return false;
  *rest = r;
  return true;
}

/* one <tool_call> block from rest: its call's JSON into calls */
static bool call(Span *rest, const Json *tools, JsonBuf *calls, const char *text, const char *shape, bool *oom_out,
                 char *err)
{
  Span fn;
  if (!take_ws(rest, QCHAT_CALL_OPEN) || !take_ws(rest, "<function=") || !cspan_upto(rest, ">", &fn))
    return osmos_fail(err, "a tool call's <tool_call><function=name> malformed");
  fn = cspan_on(fn, shape, text);
  while (fn.n && *fn.p == ' ')
    fn.p++, fn.n--;
  while (fn.n && fn.p[fn.n - 1] == ' ')
    fn.n--;
  if (!qchat_name_ok(fn.p, fn.n))
    return osmos_fail(err, "a tool call's <tool_call><function=name> malformed");
  JsonBuf args = {0};
  ChatParams seen;
  chat_params_init(&seen, false);
  json_puts(&args, "{");
  for (Span r = cspan_lstrip(*rest); cspan_starts(r, "<parameter="); r = cspan_lstrip(*rest))
  {
    Span name, raw;
    *rest = cspan_past(r, strlen("<parameter="));
    bool ok = cspan_upto(rest, ">", &name) && cspan_upto(rest, "</parameter>", &raw);
    if (ok)
      name = cspan_on(name, shape, text), raw = cspan_on(raw, shape, text), ok = qchat_name_ok(name.p, name.n);
    const int dup = ok ? chat_params_add(&seen, name.p, name.n) : 0;
    if (!ok || dup <= 0)
    {
      if (dup < 0 && oom_out)
        *oom_out = true;
      return chat_params_free(&seen), free(args.p),
             osmos_fail(err, "%s", dup < 0 ? "out of memory" : "a tool call's parameter malformed or repeated");
    }
    if (raw.n && raw.p[0] == '\n')
      raw.p++, raw.n--;
    if (raw.n && raw.p[raw.n - 1] == '\n')
      raw.n--;
    json_puts(&args, seen.n > 1 ? ", " : ""), json_dump_string(&args, name.p, name.n), json_puts(&args, ": ");
    chat_arg_value(&args, raw.p, raw.n, chat_arg_schema(tools, fn.p, fn.n, name.p, name.n));
  }
  chat_params_free(&seen);
  json_puts(&args, "}");
  if (!take_ws(rest, "</function>") || !take_ws(rest, "</tool_call>"))
    return free(args.p), osmos_fail(err, "a tool call not closed by </function></tool_call>");
  chat_emit_call(calls, fn.p, fn.n, args.p, args.n);
  const bool oom = args.oom || calls->oom;
  free(args.p);
  if (oom && oom_out)
    *oom_out = true;
  return !oom || osmos_fail(err, "out of memory");
}

bool qchat_parse_with_refused(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                              const char *eos2, const char *const *refused, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t en = strlen(QCHAT_EOS), en2 = eos2 ? strlen(eos2) : 0;
  size_t body_len = 0;
  if (len >= en && !memcmp(shape + len - en, QCHAT_EOS, en))
    body_len = len - en;
  else if (en2 && len >= en2 && !memcmp(shape + len - en2, eos2, en2))
    body_len = len - en2;
  else if (eos2)
    return osmos_fail(err, "no end of turn (" QCHAT_EOS " or %s)", eos2);
  else
    return osmos_fail(err, "%s", "no end of turn (" QCHAT_EOS ")");
  Span body = {shape, body_len}, reasoning = {shape, 0};
  if (!cspan_clean(body, refused))
    return osmos_fail(err, "a special token in the completion's text");
  if (mode == CHAT_THINKING && !cspan_upto(&body, QCHAT_THINK_END, &reasoning))
    return osmos_fail(err, "%s", "no " QCHAT_THINK_END " in a thinking completion");
  const char *at = memmem(body.p, body.n, QCHAT_CALL_OPEN, strlen(QCHAT_CALL_OPEN));
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n};
  Span rest = cspan_past(body, content.n);
  content = cspan_on(qchat_trim(content), shape, text);
  reasoning = reasoning.n ? cspan_on(qchat_trim(reasoning), shape, text) : (Span){"", 0};
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  for (size_t k = 0; cspan_lstrip(rest).n; k++)
  {
    json_puts(&calls, k ? ", " : "");
    if (!call(&rest, tools && tools->type == JSON_ARRAY ? tools : NULL, &calls, text, shape, NULL, err))
      return free(calls.p), false;
  }
  json_puts(&calls, "]");
  chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  const bool oom = calls.oom || out->oom;
  free(calls.p);
  return !oom || osmos_fail(err, "out of memory");
}

void qchat_loose_with_refused(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                              const char *eos2, const char *const *refused, JsonBuf *out)
{
  if (!out)
    return;
  if (!text || !shape)
  {
    out->oom = true;
    return;
  }
  const size_t en = strlen(QCHAT_EOS), en2 = eos2 ? strlen(eos2) : 0;
  if (len >= en && !memcmp(shape + len - en, QCHAT_EOS, en))
    len -= en;
  else if (en2 && len >= en2 && !memcmp(shape + len - en2, eos2, en2))
    len -= en2;
  Span body = {shape, len}, reasoning = {"", 0};
  bool think_closed = false;
  if (mode == CHAT_THINKING)
  {
    if (cspan_upto(&body, QCHAT_THINK_END, &reasoning))
      think_closed = true;
    else
    {
      reasoning = body;
      body = (Span){shape + len, 0};
    }
  }
  const char *at = body.n ? memmem(body.p, body.n, QCHAT_CALL_OPEN, strlen(QCHAT_CALL_OPEN)) : NULL;
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n};
  Span rest = cspan_past(body, content.n);
  if (reasoning.n)
  {
    const size_t lead = qchat_space_lead(reasoning.p, reasoning.n);
    reasoning.p += lead, reasoning.n -= lead;
    if (think_closed)
      reasoning.n -= qchat_space_trail(reasoning.p, reasoning.n);
    reasoning = cspan_on(reasoning, shape, text);
  }
  {
    const size_t lead = qchat_space_lead(content.p, content.n);
    content.p += lead, content.n -= lead;
    if (at)
      content.n -= qchat_space_trail(content.p, content.n);
    content = cspan_on(content, shape, text);
  }
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  bool oom = false;
  const Json *tl = tools && tools->type == JSON_ARRAY ? tools : NULL;
  for (size_t k = 0; at && cspan_lstrip(rest).n;)
  {
    const Span before = rest;
    JsonBuf one = {0};
    char ignored[OSMOS_ERR] = "";
    if (!call(&rest, tl, &one, text, shape, &oom, ignored))
    {
      free(one.p);
      break;
    }
    const Span consumed = {before.p, (size_t)(rest.p - before.p)};
    if (refused && !cspan_clean(consumed, refused))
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
  json_puts(&calls, "]");
  if (calls.oom || oom)
    out->oom = true;
  else
    chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  free(calls.p);
}

void qchat_loose(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools, JsonBuf *out)
{
  qchat_loose_with_refused(text, shape, len, mode, tools, NULL, qchat_refused, out);
}

bool qchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return qchat_parse_shaped(text, text, len, mode, tools, out, err);
}

bool qchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR])
{
  return qchat_parse_with_refused(text, shape, len, mode, tools, NULL, qchat_refused, out, err);
}

void q4chat_loose(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools, JsonBuf *out)
{
  qchat_loose_with_refused(text, shape, len, mode, tools, Q4CHAT_EOS2, qchat_refused, out);
}

bool q4chat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return q4chat_parse_shaped(text, text, len, mode, tools, out, err);
}

bool q4chat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                         JsonBuf *out, char err[OSMOS_ERR])
{
  return qchat_parse_with_refused(text, shape, len, mode, tools, Q4CHAT_EOS2, qchat_refused, out, err);
}
