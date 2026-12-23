#define _GNU_SOURCE /* memmem */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_qwen_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_mc5.h"

/* a completion read back as the message the template would render it from (osmos/text/chat_mc5.h): the reasoning
   before </think>, the content before the first <function, each call's params - CDATA verbatim, else unescaped -
   typed by its tool's schema */

#define CALL_OPEN MCHAT_CALL_OPEN
#define PARAM_OPEN "<param name=\""

/* the tokenizer's special tokens but <|im_end|> (the turn's end, checked apart); "/think" and "/no_think" left out: a
   path's text, never their tokens in a completion's text */
const char *const mchat_refused[] = {"<|im_start|>", MCHAT_BOS, MCHAT_EOS2, "<tool_call>", "</tool_call>", "<|im_sep|>",
                                     "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<tool_response>",
                                     "</tool_response>", "<tools>", "</tools>", "<arguments>", "</arguments>",
                                     "<parameters>", "</parameters>", "<unk>", "<|thought_begin|>", "<|thought_end|>",
                                     "<|tool_call|>", "<|execute_start|>", "<|execute_end|>", NULL};

/* name"> from rest: extract raw attribute span (name validity checked on real text after cspan_on) */
static bool attr(Span *rest, Span *name)
{
  const char *q = memchr(rest->p, '"', rest->n);
  if (!q)
    return false;
  *name = (Span){rest->p, (size_t)(q - rest->p)};
  *rest = cspan_past(*rest, name->n + 1);
  return cspan_take(rest, ">");
}

static bool take_ws(Span *rest, const char *lit)
{
  Span r = cspan_lstrip(*rest);
  if (!cspan_take(&r, lit))
    return false;
  *rest = r;
  return true;
}

static bool mc5_name_ok(Span s) { return qchat_name_ok(s.p, s.n) && !memchr(s.p, '"', s.n); }

static bool call(Span *rest, const Json *tools, JsonBuf *calls, const char *shape, const char *text, bool *oom_out,
                 char *err)
{
  Span fn;
  if (!take_ws(rest, CALL_OPEN) || !attr(rest, &fn))
    return osmos_fail(err, "a tool call's <function name=\"..\"> malformed (a call with no name)");
  fn = cspan_on(fn, shape, text);
  while (fn.n && *fn.p == ' ')
    fn.p++, fn.n--;
  while (fn.n && fn.p[fn.n - 1] == ' ')
    fn.n--;
  if (!mc5_name_ok(fn))
    return osmos_fail(err, "a tool call's <function name=\"..\"> malformed (a call with no name)");
  JsonBuf args = {0};
  ChatParams seen;
  chat_params_init(&seen, false);
  bool ok = true, oom = false;
  json_puts(&args, "{");
  while (ok && take_ws(rest, PARAM_OPEN))
  {
    Span key, raw;
    JsonBuf u = {0};
    ok = attr(rest, &key);
    if (ok)
      key = cspan_on(key, shape, text), ok = mc5_name_ok(key);
    if (ok)
    {
      const int dup = chat_params_add(&seen, key.p, key.n);
      if (dup < 0)
        oom = true, ok = false;
      else if (dup == 0)
        ok = false;
    }
    if (ok && cspan_take(rest, "<![CDATA["))
    {
      Span inner;
      ok = cspan_upto(rest, "]]>", &inner) && cspan_take(rest, "</param>");
      if (ok)
        raw = cspan_on(inner, shape, text);
    }
    else if (ok)
    {
      Span inner;
      ok = cspan_upto(rest, "</param>", &inner);
      if (ok)
        raw = cspan_unescape_xml(cspan_on(inner, shape, text), &u, false);
    }
    if (ok && u.oom)
      oom = true, ok = false;
    if (ok)
    {
      json_puts(&args, seen.n > 1 ? ", " : ""), json_dump_string(&args, key.p, key.n), json_puts(&args, ": ");
      chat_arg_value(&args, raw.p, raw.n, chat_arg_schema(tools, fn.p, fn.n, key.p, key.n));
    }
    free(u.p);
  }
  chat_params_free(&seen);
  if (!ok)
  {
    if (oom && oom_out)
      *oom_out = true;
    return free(args.p), osmos_fail(err, "%s",
                                    oom ? "out of memory"
                                        : "a tool call's param malformed, unclosed (a param or a CDATA), or repeated");
  }
  json_puts(&args, "}");
  if (!take_ws(rest, "</function>"))
    return free(args.p), osmos_fail(err, "a tool call not closed by </function>");
  if (args.oom)
  {
    if (oom_out)
      *oom_out = true;
    return free(args.p), osmos_fail(err, "out of memory");
  }
  chat_emit_call(calls, fn.p, fn.n, args.p, args.n);
  free(args.p);
  if (calls->oom && oom_out)
    *oom_out = true;
  return !calls->oom || osmos_fail(err, "out of memory");
}

bool mchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t en = strlen(MCHAT_EOS), en2 = strlen(MCHAT_EOS2);
  size_t body_len = 0;
  if (len >= en && !memcmp(shape + len - en, MCHAT_EOS, en))
    body_len = len - en;
  else if (len >= en2 && !memcmp(shape + len - en2, MCHAT_EOS2, en2))
    body_len = len - en2;
  else
    return osmos_fail(err, "%s", "no end of turn (" MCHAT_EOS " or " MCHAT_EOS2 ")");
  Span body = {shape, body_len}, reasoning = {"", 0};
  if (memmem(body.p, body.n, MCHAT_EOS, en) || !cspan_clean(body, mchat_refused))
    return osmos_fail(err, "a special token in the completion's text");
  if (mode == CHAT_THINKING && !cspan_upto(&body, "</think>", &reasoning))
    return osmos_fail(err, "no </think> in a thinking completion");
  const char *at = memmem(body.p, body.n, CALL_OPEN, strlen(CALL_OPEN));
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n}, rest = cspan_past(body, content.n);
  content = cspan_on(qchat_trim(content), shape, text), reasoning = cspan_on(qchat_trim(reasoning), shape, text);
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  for (size_t k = 0; (rest = cspan_lstrip(rest)).n; k++)
  {
    if (k && !cspan_starts(rest, CALL_OPEN))
      return free(calls.p), osmos_fail(err, "text after the tool calls");
    json_puts(&calls, k ? ", " : "");
    if (!call(&rest, tools && tools->type == JSON_ARRAY ? tools : NULL, &calls, shape, text, NULL, err))
      return free(calls.p), false;
  }
  json_puts(&calls, "]");
  if (calls.oom)
    return free(calls.p), osmos_fail(err, "out of memory");
  chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  free(calls.p);
  return !out->oom || osmos_fail(err, "out of memory");
}

bool mchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return mchat_parse_shaped(text, text, len, mode, tools, out, err);
}

void mchat_loose(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools, JsonBuf *out)
{
  if (!out)
    return;
  if (!text || !shape)
  {
    out->oom = true;
    return;
  }
  const size_t en = strlen(MCHAT_EOS), en2 = strlen(MCHAT_EOS2);
  if (len >= en && !memcmp(shape + len - en, MCHAT_EOS, en))
    len -= en;
  else if (len >= en2 && !memcmp(shape + len - en2, MCHAT_EOS2, en2))
    len -= en2;
  Span body = {shape, len}, reasoning = {"", 0};
  bool think_closed = false;
  if (mode == CHAT_THINKING)
  {
    if (cspan_upto(&body, "</think>", &reasoning))
      think_closed = true;
    else
    {
      reasoning = body;
      body = (Span){shape + len, 0};
    }
  }
  const char *at = body.n ? memmem(body.p, body.n, CALL_OPEN, strlen(CALL_OPEN)) : NULL;
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n}, rest = cspan_past(body, content.n);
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
  for (size_t k = 0; at && (rest = cspan_lstrip(rest)).n;)
  {
    if (!cspan_starts(rest, CALL_OPEN))
      break;
    const Span before = rest;
    JsonBuf one = {0};
    char ignored[OSMOS_ERR] = "";
    if (!call(&rest, tl, &one, shape, text, &oom, ignored))
    {
      free(one.p);
      break;
    }
    const Span consumed = {before.p, (size_t)(rest.p - before.p)};
    if (memmem(consumed.p, consumed.n, MCHAT_EOS, en) || !cspan_clean(consumed, mchat_refused))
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
