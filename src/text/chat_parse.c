#define _GNU_SOURCE
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "chat_impl.h"
#include "chat_parse_impl.h"

/* encoding.py's parse_message_from_completion_text and parse_tool_calls, step for step */

/* (NULL-terminated) encoding.py's check of the reasoning, content, and DSML calls */
const char *const chat_refused[] = {CHAT_BOS, CHAT_EOS, CHAT_THINK, CHAT_THINK_END, CHAT_DSML, NULL};

/* _read_until_stop: from i, the text before the earliest of the stops; *i past it; the stop's index or -1 (to the
   end) */
static int until(const char *t, size_t len, size_t *i, const char *const *stops, int n, Span *before)
{
  size_t best = len;
  int hit = -1;
  for (int k = 0; k < n; k++)
  {
    const char *f = memmem(t + *i, len - *i, stops[k], strlen(stops[k]));
    if (f && (size_t)(f - t) < best)
      best = (size_t)(f - t), hit = k;
  }
  *before = (Span){t + *i, best - *i};
  *i = hit < 0 ? len : best + strlen(stops[hit]);
  return hit;
}

static bool is(Span s, const char *lit) { return s.n == strlen(lit) && memcmp(s.p, lit, s.n) == 0; }

/* a regex's `lit$` as Python matches it (no MULTILINE: `$` is the end, or before a newline that ends the text): where
   lit starts in s - at its end, or one '\n' before it - or -1 */
static long tail_at(Span s, const char *lit)
{
  const size_t l = strlen(lit);
  for (size_t nl = 0; nl <= 1; nl++)
    if (s.n >= l + nl && (!nl || s.p[s.n - 1] == '\n') && memcmp(s.p + s.n - nl - l, lit, l) == 0)
      return (long)(s.n - nl - l);
  return -1;
}

typedef struct Param
{
  Span name, value;
  bool string;
} Param;

/* ^ name="(.*?)" string="(true|false)">(.*?)<$ - the name to the first '" string="..">', the value to the '<' (tail_at) */
static bool param(Span s, Param *p)
{
  const char *open = " name=\"";
  const long end = tail_at(s, "<"); /* the value's end */
  if (s.n < strlen(open) || memcmp(s.p, open, strlen(open)) || end < 0)
    return false;
  const size_t from = strlen(open);
  for (size_t i = from; i < s.n; i++)
    for (int t = 1; t >= 0; t--)
    {
      const char *tail = t ? "\" string=\"true\">" : "\" string=\"false\">";
      const size_t tl = strlen(tail);
      if (i + tl <= (size_t)end && memcmp(s.p + i, tail, tl) == 0)
      {
        *p = (Param){{s.p + from, i - from}, {s.p + i + tl, (size_t)end - (i + tl)}, t == 1};
        return true;
      }
    }
  return false;
}

/* one DSML call into out (OpenAI's form): {"type": "function", "function": {"name", "arguments"}[, "namespace"]} */
static bool call(JsonBuf *out, Span name_sh, const Param *ps, size_t np, const char *shape, const char *text, char *err)
{
  if (!cspan_clean(name_sh, chat_refused))
    return chat_fail(err, "a tool call", "a special token in its name");
  const Span name = cspan_on(name_sh, shape, text);
  if (cspan_has(name, CHAT_IMAGE))
    return chat_fail(err, "a tool call", "the image placeholder in its name");
  JsonBuf q = {0};
  const bool ok = chat_tool_name(name.p, name.n, NULL, 0, &q, err); /* validates: non-empty, no markup/NUL, <=1 '::' */
  const bool qoom = q.oom;
  free(q.p);
  if (!ok)
    return false;
  if (qoom)
    return chat_fail(err, "a tool call", "out of memory");
  const char *sep = memmem(name.p, name.n, "::", 2);
  JsonBuf args = {0};
  json_puts(&args, "{");
  for (size_t i = 0; i < np; i++)
  {
    if (!cspan_clean(ps[i].name, chat_refused) || !cspan_clean(ps[i].value, chat_refused))
      return free(args.p), chat_fail(err, "a tool call", "a special token in its parameters");
    const Span pn = cspan_on(ps[i].name, shape, text), pv = cspan_on(ps[i].value, shape, text);
    if (cspan_has(pn, CHAT_IMAGE) || cspan_has(pv, CHAT_IMAGE))
      return free(args.p), chat_fail(err, "a tool call", "the image placeholder in its parameters");
    json_puts(&args, i ? ", " : "");
    json_dump_string(&args, pn.p, pn.n), json_puts(&args, ": ");
    if (ps[i].string)
      json_dump_string(&args, pv.p, pv.n);
    else
    {
      char jerr[OSMOS_ERR] = "";
      Json *parsed = json_parse_within(pv.p, pv.n, CHAT_ARGS_BUDGET, NULL, jerr);
      if (!parsed)
        return free(args.p), chat_fail(err, "a tool call", "a non-string parameter not valid JSON");
      json_free(parsed);
      json_put(&args, pv.p, pv.n); /* valid JSON: written verbatim (decode_dsml_to_arguments) */
    }
  }
  json_puts(&args, "}");
  if (args.oom)
    return free(args.p), chat_fail(err, "a tool call", "out of memory");
  json_puts(out, "{\"type\": \"function\", \"function\": {\"name\": ");
  if (sep)
    json_dump_string(out, sep + 2, name.n - (size_t)(sep - name.p) - 2);
  else
    json_dump_string(out, name.p, name.n);
  json_puts(out, ", \"arguments\": "), json_dump_string(out, args.p ? args.p : "", args.n), json_puts(out, "}");
  if (sep)
    json_puts(out, ", \"namespace\": "), json_dump_string(out, name.p, (size_t)(sep - name.p));
  json_puts(out, "}");
  free(args.p);
  return true;
}

static bool calls(const char *shape, const char *text, size_t len, size_t *i, int *last, JsonBuf *out, char *err)
{
  const char *outer[] = {CHAT_INVOKE_OPEN, CHAT_CALLS_CLOSE}, *inner[] = {CHAT_PARAM_OPEN, CHAT_INVOKE_CLOSE};
  const char *pend[] = {"/" CHAT_DSML " parameter"};
  Span s;
  json_puts(out, "[");
  for (int k = 0; *i < len; k++)
  {
    const int stop = until(shape, len, i, outer, 2, &s);
    if (!is(s, ">\n"))
      return chat_fail(err, "a tool call", "not '>\\n' before it");
    if (stop == 1)
    {
      *last = 1;
      break;
    }
    if (stop < 0)
      return chat_fail(err, "tool calls", "a missing special token");
    int at = until(shape, len, i, inner, 2, &s); /* ^\s*name="(.*?)">\n$ (tail_at) */
    size_t w = 0;
    while (w < s.n && (s.p[w] == ' ' || (s.p[w] >= '\t' && s.p[w] <= '\r')))
      w++;
    const long nend = tail_at(s, "\">\n"); /* the name's end: a blank line after it the reference's too */
    if (s.n - w < 6 || memcmp(s.p + w, "name=\"", 6) || nend < (long)(w + 6))
      return chat_fail(err, "a tool call", "its name not name=\"..\"");
    const Span name = {s.p + w + 6, (size_t)nend - w - 6};
    Param ps_stk[64], *ps = ps_stk;
    size_t np = 0, pcap = 64;
    ChatParams seen;
    chat_params_init(&seen, false);
    bool ok = true;
    while (ok && at == 0)
    {
      if (np == pcap)
      {
        const size_t nc = pcap * 2;
        Param *nv = ps == ps_stk ? malloc(nc * sizeof *nv) : realloc(ps, nc * sizeof *nv);
        if (!nv)
        {
          ok = chat_fail(err, "a tool call", "out of memory");
          break;
        }
        if (ps == ps_stk)
          memcpy(nv, ps_stk, np * sizeof *nv);
        ps = nv, pcap = nc;
      }
      if (until(shape, len, i, pend, 1, &s) != 0 || !param(s, &ps[np]))
      {
        ok = chat_fail(err, "a tool call", "a malformed parameter");
        break;
      }
      const Span rn = cspan_on(ps[np].name, shape, text);
      const int dup = chat_params_add(&seen, rn.p, rn.n);
      if (dup <= 0)
      {
        ok = chat_fail(err, "a tool call", dup < 0 ? "out of memory" : "a parameter twice");
        break;
      }
      np++;
      at = until(shape, len, i, inner, 2, &s);
      if (!is(s, ">\n"))
        ok = chat_fail(err, "a tool call", "not '>\\n' after a parameter");
    }
    chat_params_free(&seen);
    if (ok)
    {
      json_puts(out, k ? ", " : "");
      ok = call(out, name, ps, np, shape, text, err);
    }
    if (ps != ps_stk)
      free(ps);
    if (!ok)
      return false;
    *last = at < 0 ? -1 : 2;
  }
  json_puts(out, "]");
  return true;
}

bool chat_parse(const char *text, size_t len, ChatMode mode, JsonBuf *out, char err[OSMOS_ERR])
{
  return chat_parse_shaped(text, text, len, mode, out, err);
}

bool chat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return chat_fail(err, "the completion", "no text, shape or output");
  const char *start = CHAT_CALLS_START;
  const char *think_stops[] = {CHAT_THINK_END, start}, *body_stops[] = {CHAT_EOS, start}, *eos[] = {CHAT_EOS};
  Span reasoning = {"", 0}, content, rest;
  size_t i = 0;
  if (mode == CHAT_THINKING && until(shape, len, &i, think_stops, 2, &reasoning) != 0)
    return chat_fail(err, "the completion", "no </think>");
  const int stop = until(shape, len, &i, body_stops, 2, &content);
  JsonBuf tc = {0};
  int last = stop;
  if (stop == 1)
  {
    if (!calls(shape, text, len, &i, &last, &tc, err))
      return free(tc.p), false;
    last = until(shape, len, &i, eos, 1, &rest);
    if (rest.n)
      return free(tc.p), chat_fail(err, "the completion", "text after its tool calls");
    if (last != 0)
      return free(tc.p), chat_fail(err, "the completion", "no EOS");
  }
  else if (stop != 0)
    return chat_fail(err, "the completion", "no EOS");
  if (i != len || last > 0)
    return free(tc.p), chat_fail(err, "the completion", "text after its end");
  if (!cspan_clean(content, chat_refused) || !cspan_clean(reasoning, chat_refused))
    return free(tc.p), chat_fail(err, "the completion", "a special token in its text");
  content = cspan_on(content, shape, text), reasoning = cspan_on(reasoning, shape, text);
  /* the image placeholder's text (its token, or its text in plain pieces): encoding.py refuses it in a message's
     content and reasoning (chat_read's check, as its), so an answer holding it could never be sent back - refused
     here, the completion with the error */
  if (cspan_has(content, CHAT_IMAGE) || cspan_has(reasoning, CHAT_IMAGE))
    return free(tc.p), chat_fail(err, "the completion", "the image placeholder in its text");
  chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, tc.p, tc.n);
  const bool oom = tc.oom || out->oom;
  free(tc.p);
  return !oom || chat_fail(err, "the message", "out of memory");
}
