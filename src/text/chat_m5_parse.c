#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "chat_m5_impl.h"
#include "chat_parse_impl.h"

/* Mistral 5 (v15) completion parser, streaming header classifier, and loose fallback (osmos/text/chat_m5.h) */

const char *const m5chat_refused[] = {
    M5CHAT_BOS,      M5CHAT_EOS,         M5CHAT_INST,      M5CHAT_INST_END,     M5CHAT_SYS,    M5CHAT_SYS_END,
    M5CHAT_TOOLS,    M5CHAT_TOOLS_END,   M5CHAT_SETTINGS,  M5CHAT_SETTINGS_END, M5CHAT_RESULTS, M5CHAT_RESULTS_END,
    "[TOOL_CONTENT]", M5CHAT_IMAGE_PAD,  "[IMG_BREAK]",    "[IMG_END]",         "<pad>",       "[PREFIX]",
    "[MIDDLE]",      "[SUFFIX]",         "[AUDIO]",        "[BEGIN_AUDIO]",     M5CHAT_THINK,  M5CHAT_ARGS,
    M5CHAT_CALL_ID,  M5CHAT_CALLS,       NULL};

long m5chat_header(const char *p, size_t n, M5chatBlock *kind)
{
  if (!n)
    return M5CHAT_HOLD;
  if (!p || !kind)
    return 0;
  if (cspan_starts_at(p, n, M5CHAT_EOS))
    return *kind = M5CHAT_BLOCK_END, 0;
  if (cspan_begins(p, n, M5CHAT_EOS))
    return M5CHAT_HOLD;
  size_t ws = 0;
  while (ws < n && cspan_is_ws(p[ws]))
    ws++;
  if (ws == n)
    return M5CHAT_HOLD;
  const char *q = p + ws;
  const size_t rem = n - ws;
  if (cspan_starts_at(q, rem, M5CHAT_THINK))
    return *kind = M5CHAT_BLOCK_THINKING, (long)(ws + strlen(M5CHAT_THINK));
  if (cspan_begins(q, rem, M5CHAT_THINK))
    return M5CHAT_HOLD;
  if (cspan_starts_at(q, rem, M5CHAT_CALLS))
    return *kind = M5CHAT_BLOCK_CALL, 0;
  if (cspan_begins(q, rem, M5CHAT_CALLS))
    return M5CHAT_HOLD;
  return *kind = M5CHAT_BLOCK_TEXT, 0;
}

/* scan one complete JSON object {...} starting at s[0..n), respecting JSON strings and escapes; returns length or 0 */
static size_t scan_json_object(const char *s, size_t n)
{
  size_t i = 0;
  while (i < n && cspan_is_ws(s[i]))
    i++;
  if (i >= n || s[i] != '{')
    return 0;
  size_t depth = 0;
  bool in_str = false, esc = false;
  for (; i < n; i++)
  {
    const char c = s[i];
    if (in_str)
    {
      if (esc)
        esc = false;
      else if (c == '\\')
        esc = true;
      else if (c == '"')
        in_str = false;
      continue;
    }
    if (c == '"')
      in_str = true;
    else if (c == '{')
      depth++;
    else if (c == '}')
    {
      if (--depth == 0)
        return i + 1;
    }
  }
  return 0;
}

static bool parse_one_call(Span *sp, const char *shape, const char *text, JsonBuf *calls, size_t *n_calls,
                           bool *oom_out, char err[OSMOS_ERR])
{
  Span s = *sp;
  if (!cspan_take(&s, M5CHAT_CALLS))
    return osmos_fail(err, "trailing text after tool call");
  const char *at_args = memmem(s.p, s.n, M5CHAT_ARGS, strlen(M5CHAT_ARGS));
  if (!at_args)
    return osmos_fail(err, "tool call missing " M5CHAT_ARGS);
  const char *at_id = memmem(s.p, (size_t)(at_args - s.p), M5CHAT_CALL_ID, strlen(M5CHAT_CALL_ID));
  Span name_sh = {s.p, (size_t)((at_id ? at_id : at_args) - s.p)};
  while (name_sh.n && *name_sh.p == ' ')
    name_sh.p++, name_sh.n--;
  while (name_sh.n && name_sh.p[name_sh.n - 1] == ' ')
    name_sh.n--;
  const Span name_tx = cspan_on(name_sh, shape, text);
  if (!name_sh.n || !cspan_clean(name_sh, m5chat_refused) || !m5chat_name_ok(name_tx.p, name_tx.n))
    return osmos_fail(err, "invalid tool call name");
  if (at_id)
  {
    const Span id_sh = {at_id + strlen(M5CHAT_CALL_ID), (size_t)(at_args - (at_id + strlen(M5CHAT_CALL_ID)))};
    if (!cspan_clean(id_sh, m5chat_refused))
      return osmos_fail(err, "invalid tool call id");
  }
  s = cspan_past(s, (size_t)(at_args - s.p) + strlen(M5CHAT_ARGS));
  const Span arg_src = cspan_on(s, shape, text);
  const size_t obj_n = scan_json_object(arg_src.p, arg_src.n);
  if (!obj_n)
    return osmos_fail(err, "tool call arguments must be a valid JSON object");
  const Span obj_sh = {s.p, obj_n};
  if (!cspan_clean(obj_sh, m5chat_refused))
    return osmos_fail(err, "a special token in tool call arguments");
  char jerr[OSMOS_ERR] = "";
  Json *v = json_parse_within(arg_src.p, obj_n, CHAT_ARGS_BUDGET, NULL, jerr);
  if (!v || v->type != JSON_OBJECT)
  {
    if (!v && oom_out && strstr(jerr, "out of memory"))
      *oom_out = true;
    json_free(v);
    return osmos_fail(err, "%s",
                      !v && strstr(jerr, "out of memory") ? "out of memory"
                                                          : "tool call arguments JSON does not parse as an object");
  }
  JsonBuf dumped = {0};
  json_dump(&dumped, v);
  json_free(v);
  if (dumped.oom)
  {
    if (oom_out)
      *oom_out = true;
    return free(dumped.p), osmos_fail(err, "out of memory");
  }
  json_puts(calls, (*n_calls)++ ? ", " : "");
  chat_emit_call(calls, name_tx.p, name_tx.n, dumped.p, dumped.n);
  free(dumped.p);
  if (calls->oom)
  {
    if (oom_out)
      *oom_out = true;
    return osmos_fail(err, "out of memory");
  }
  *sp = cspan_lstrip(cspan_past(s, obj_n));
  return true;
}

static bool parse_calls(Span s, const char *shape, const char *text, JsonBuf *calls, char err[OSMOS_ERR])
{
  size_t n_calls = 0;
  while (s.n)
    if (!parse_one_call(&s, shape, text, calls, &n_calls, NULL, err))
      return false;
  return true;
}

bool m5chat_parse_shaped(const char *text, const char *shape, size_t len, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t ne = strlen(M5CHAT_EOS);
  if (len < ne || memcmp(shape + len - ne, M5CHAT_EOS, ne))
    return osmos_fail(err, "no end of turn (" M5CHAT_EOS ")");
  Span s = {shape, len - ne};
  const Span ws_s = cspan_lstrip(s);
  if (cspan_starts(ws_s, M5CHAT_THINK) || cspan_starts(ws_s, M5CHAT_CALLS))
    s = ws_s;
  Span reason = {"", 0};
  if (cspan_take(&s, M5CHAT_THINK))
  {
    Span r_sh;
    if (!cspan_upto(&s, M5CHAT_THINK_END, &r_sh))
      return osmos_fail(err, "unclosed " M5CHAT_THINK " block");
    if (!cspan_clean(r_sh, m5chat_refused))
      return osmos_fail(err, "a special token in reasoning text");
    reason = cspan_on(r_sh, shape, text);
  }
  const char *at_call = memmem(s.p, s.n, M5CHAT_CALLS, strlen(M5CHAT_CALLS));
  const Span content_sh = {s.p, at_call ? (size_t)(at_call - s.p) : s.n};
  if (!cspan_clean(content_sh, m5chat_refused))
    return osmos_fail(err, "a special token in completion text");
  const Span content = cspan_on(content_sh, shape, text);

  JsonBuf calls = {0};
  json_puts(&calls, "[");
  if (at_call)
  {
    const Span tail = cspan_past(s, (size_t)(at_call - s.p));
    if (!parse_calls(tail, shape, text, &calls, err))
      return free(calls.p), false;
  }
  json_puts(&calls, "]");
  chat_emit_assistant(out, content.p, content.n, reason.p, reason.n, calls.p, calls.n);
  const bool oom = calls.oom || out->oom;
  free(calls.p);
  return oom ? osmos_fail(err, "out of memory") : true;
}

bool m5chat_parse(const char *text, size_t len, JsonBuf *out, char err[OSMOS_ERR])
{
  return m5chat_parse_shaped(text, text, len, out, err);
}

void m5chat_loose(const char *text, const char *shape, size_t len, JsonBuf *out)
{
  if (!out)
    return;
  if (!text || !shape)
  {
    out->oom = true;
    return;
  }
  const size_t ne = strlen(M5CHAT_EOS);
  if (len >= ne && !memcmp(shape + len - ne, M5CHAT_EOS, ne))
    len -= ne;
  Span s = {shape, len};
  const Span ws_s = cspan_lstrip(s);
  if (cspan_starts(ws_s, M5CHAT_THINK) || cspan_starts(ws_s, M5CHAT_CALLS))
    s = ws_s;
  Span reason = {"", 0}, content = {"", 0};
  if (cspan_take(&s, M5CHAT_THINK))
  {
    Span r_sh;
    if (cspan_upto(&s, M5CHAT_THINK_END, &r_sh))
      reason = cspan_on(r_sh, shape, text);
    else
    {
      reason = cspan_on(s, shape, text);
      s.n = 0;
    }
  }
  const char *at_call = s.n ? memmem(s.p, s.n, M5CHAT_CALLS, strlen(M5CHAT_CALLS)) : NULL;
  const Span c_sh = {s.p, at_call ? (size_t)(at_call - s.p) : s.n};
  content = cspan_on(c_sh, shape, text);
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  bool oom = false;
  if (at_call)
  {
    Span tail = cspan_past(s, (size_t)(at_call - s.p));
    size_t n_calls = 0;
    char ignored[OSMOS_ERR] = "";
    while (tail.n && parse_one_call(&tail, shape, text, &calls, &n_calls, &oom, ignored))
      ;
  }
  json_puts(&calls, "]");
  if (calls.oom || oom)
    out->oom = true;
  else
    chat_emit_assistant(out, content.p, content.n, reason.p, reason.n, calls.p, calls.n);
  free(calls.p);
}
