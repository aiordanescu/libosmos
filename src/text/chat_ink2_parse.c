#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "chat_parse_impl.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/err.h"

/* a completion's blocks read back (osmos/text/chat_ink2.h): the markers read in shape, the bytes taken from text */

const char *const ichat_refused[] = {"<|endoftext|>",         "<|begin_of_text|>",    "<|message_user|>",
                                     "<|message_system|>",    "<|message_tool|>",     "<|content_xml|>",
                                     "<|content_tool_error|>", "<|content_image|>",    "<|content_invoke_tool_text|>",
                                     ICHAT_MODEL,             ICHAT_THINKING,         ICHAT_TEXT,
                                     ICHAT_CALL,              NULL};

long ichat_header(const char *p, size_t n, IchatBlock *kind)
{
  if (!n)
    return ICHAT_HOLD;
  if (!p || !kind)
    return 0;
  static const struct
  {
    const char *lit;
    IchatBlock kind;
  } heads[] = {{ICHAT_MODEL ICHAT_THINKING, ICHAT_BLOCK_THINKING}, {ICHAT_MODEL ICHAT_TEXT, ICHAT_BLOCK_TEXT}};
  for (size_t i = 0; i < 2; i++)
  {
    if (cspan_starts_at(p, n, heads[i].lit))
      return *kind = heads[i].kind, (long)strlen(heads[i].lit);
    if (cspan_begins(p, n, heads[i].lit))
      return ICHAT_HOLD;
  }
  if (cspan_starts_at(p, n, ICHAT_EOS) || cspan_begins(p, n, ICHAT_EOS))
    return cspan_starts_at(p, n, ICHAT_EOS) ? (*kind = ICHAT_BLOCK_END, 0) : ICHAT_HOLD;
  if (cspan_starts_at(p, n, ICHAT_MODEL) && n > strlen(ICHAT_MODEL)) /* a name: a call's header (or none the model writes) */
    return *kind = p[strlen(ICHAT_MODEL)] == '<' ? ICHAT_BLOCK_OTHER : ICHAT_BLOCK_CALL, 0;
  if (cspan_starts_at(p, n, ICHAT_MODEL) || cspan_begins(p, n, ICHAT_MODEL))
    return ICHAT_HOLD;
  return *kind = ICHAT_BLOCK_OTHER, 0;
}

/* any special token's text in [p, p + n) of shape: a real one (the plain pieces' spellings defused) */
static bool special_in(const char *p, size_t n)
{
  static const char *const structural[] = {ICHAT_EOS, ICHAT_END};
  for (int k = 0; ichat_refused[k]; k++)
    if (memmem(p, n, ichat_refused[k], strlen(ichat_refused[k])))
      return true;
  for (int k = 0; k < 2; k++)
    if (memmem(p, n, structural[k], strlen(structural[k])))
      return true;
  return false;
}

/* validate and emit one tool call body {"name": ..., "args": {...}} matching header name */
static bool parse_call_json(const char *name, size_t name_n, const char *body, size_t body_n, JsonBuf *calls,
                            size_t *n_calls, bool *oom_out, char err[OSMOS_ERR])
{
  if (!chat_name_clean(name, name_n))
    return osmos_fail(err, "a call's header name holds control chars or '<'/'>'");
  char jerr[OSMOS_ERR] = "";
  Json *v = json_parse_within(body, body_n, CHAT_ARGS_BUDGET, NULL, jerr);
  if (!v)
  {
    if (oom_out && strstr(jerr, "out of memory"))
      *oom_out = true;
    return osmos_fail(err, "%s", strstr(jerr, "out of memory") ? "out of memory" : "a call's JSON does not parse");
  }
  const Json *nm_v = json_get(v, "name"), *args = json_get(v, "args");
  if (v->type != JSON_OBJECT || v->n != 2 || !nm_v || nm_v->type != JSON_STRING || !args || args->type != JSON_OBJECT ||
      nm_v->len != name_n || memcmp(nm_v->s, name, name_n))
    return json_free(v), osmos_fail(err, "a call's JSON not {name, args} of its header's name");
  JsonBuf a = {0};
  json_dump(&a, args);
  json_free(v);
  if (a.oom)
  {
    if (oom_out)
      *oom_out = true;
    return free(a.p), osmos_fail(err, "out of memory");
  }
  json_puts(calls, (*n_calls)++ ? ", " : "");
  chat_emit_call(calls, name, name_n, a.p, a.n);
  free(a.p);
  if (calls->oom && oom_out)
    *oom_out = true;
  return !calls->oom || osmos_fail(err, "out of memory");
}

bool ichat_parse_shaped(const char *text, const char *shape, size_t len, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t ne = strlen(ICHAT_EOS), nm = strlen(ICHAT_MODEL);
  if (len < ne || memcmp(shape + len - ne, ICHAT_EOS, ne))
    return osmos_fail(err, "no end of turn");
  const size_t end = len - ne;
  JsonBuf reasoning = {0}, content = {0}, calls = {0};
  json_puts(&calls, "[");
  size_t at = 0, n_calls = 0;
  bool ok = true, called = false;
  while (ok && at < end)
  {
    if (!cspan_starts_at(shape + at, end - at, ICHAT_MODEL))
    {
      ok = osmos_fail(err, "a block without its header");
      break;
    }
    at += nm;
    const char *k = memmem(shape + at, end - at, "<|content_", 10);
    if (!k)
    {
      ok = osmos_fail(err, "a block without its kind");
      break;
    }
    const size_t name0 = at, name_n = (size_t)(k - (shape + at));
    at = (size_t)(k - shape);
    const char *kinds[3] = {ICHAT_THINKING, ICHAT_TEXT, ICHAT_CALL};
    int kind = -1;
    for (int i = 0; i < 3; i++)
      if (cspan_starts_at(shape + at, end - at, kinds[i]))
        kind = i;
    if (kind < 0)
    {
      ok = osmos_fail(err, "a block of a kind the model does not write");
      break;
    }
    at += strlen(kinds[kind]);
    const char *e = memmem(shape + at, end - at, ICHAT_END, strlen(ICHAT_END));
    if (!e)
    {
      ok = osmos_fail(err, "a block without its end");
      break;
    }
    const size_t body0 = at, body_n = (size_t)(e - (shape + at));
    at = body0 + body_n + strlen(ICHAT_END);
    if (special_in(shape + body0, body_n) || special_in(shape + name0, name_n))
      ok = osmos_fail(err, "a special token in the text");
    else if ((kind == 2) != (name_n > 0))
      ok = osmos_fail(err, "a call's header names it; no other block's does");
    else if (called && kind != 2)
      continue; /* the stream stops at the first call: text past it reaches neither reply, the calls reach both */
    else if (kind == 0)
      json_put(&reasoning, text + body0, body_n);
    else if (kind == 1)
      json_put(&content, text + body0, body_n);
    else
      ok = parse_call_json(text + name0, name_n, text + body0, body_n, &calls, &n_calls, NULL, err), called = true;
  }
  if (ok)
  {
    json_puts(&calls, "]");
    chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
    ok = !(out->oom || reasoning.oom || content.oom || calls.oom) || osmos_fail(err, "out of memory");
  }
  free(reasoning.p), free(content.p), free(calls.p);
  return ok;
}

bool ichat_parse(const char *text, size_t len, JsonBuf *out, char err[OSMOS_ERR])
{
  return ichat_parse_shaped(text, text, len, out, err);
}

void ichat_loose(const char *text, const char *shape, size_t len, JsonBuf *out)
{
  if (!out)
    return;
  if (!text || !shape)
  {
    out->oom = true;
    return;
  }
  JsonBuf reasoning = {0}, content = {0}, calls = {0};
  json_puts(&calls, "[");
  const size_t ne = strlen(ICHAT_EOS), nm = strlen(ICHAT_MODEL), nc = strlen(ICHAT_CALL), nend = strlen(ICHAT_END);
  if (len >= ne && !memcmp(shape + len - ne, ICHAT_EOS, ne))
    len -= ne;
  size_t at = 0, n_calls = 0;
  bool oom = false;
  while (at < len)
  {
    IchatBlock kind;
    const long h = ichat_header(shape + at, len - at, &kind);
    if (h <= 0 || (kind != ICHAT_BLOCK_THINKING && kind != ICHAT_BLOCK_TEXT))
      break;
    at += (size_t)h;
    const char *e = memmem(shape + at, len - at, ICHAT_END, nend);
    const size_t n = e ? (size_t)(e - (shape + at)) : len - at;
    json_put(kind == ICHAT_BLOCK_THINKING ? &reasoning : &content, text + at, n);
    at += n + (e ? nend : 0);
  }
  while (at < len)
  {
    IchatBlock kind;
    const long h = ichat_header(shape + at, len - at, &kind);
    if (h > 0 && (kind == ICHAT_BLOCK_THINKING || kind == ICHAT_BLOCK_TEXT))
    {
      /* a block past a call: dropped, as in ichat_parse_shaped */
      const char *e = memmem(shape + at + h, len - at - (size_t)h, ICHAT_END, nend);
      if (!e || special_in(shape + at + h, (size_t)(e - (shape + at + h))))
        break;
      at = (size_t)(e - shape) + nend;
      continue;
    }
    if (h != 0 || kind != ICHAT_BLOCK_CALL)
      break;
    if (!cspan_starts_at(shape + at, len - at, ICHAT_MODEL))
      break;
    const size_t name0 = at + nm;
    const char *k = memmem(shape + name0, len - name0, "<|content_", 10);
    if (!k)
      break;
    const size_t name_n = (size_t)(k - (shape + name0));
    const size_t kpos = (size_t)(k - shape);
    if (!name_n || !cspan_starts_at(shape + kpos, len - kpos, ICHAT_CALL))
      break;
    const size_t body0 = kpos + nc;
    const char *e = memmem(shape + body0, len - body0, ICHAT_END, nend);
    if (!e)
      break;
    const size_t body_n = (size_t)(e - (shape + body0));
    if (special_in(shape + body0, body_n) || special_in(shape + name0, name_n))
      break;
    char ignored[OSMOS_ERR] = "";
    if (!parse_call_json(text + name0, name_n, text + body0, body_n, &calls, &n_calls, &oom, ignored))
      break;
    at = body0 + body_n + nend;
  }
  json_puts(&calls, "]");
  if (reasoning.oom || content.oom || calls.oom || oom)
    out->oom = true;
  else
    chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, calls.p, calls.n);
  free(reasoning.p), free(content.p), free(calls.p);
}
