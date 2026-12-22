#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "chat_parse_impl.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/err.h"

/* a completion's blocks read back (osmos/text/chat_ink2.h): the markers read in shape, the bytes taken from text */

const char *const ichat_refused[] = {"<|message_user|>", "<|message_system|>", "<|message_tool|>", "<|content_xml|>",
                                     "<|content_tool_error|>", "<|content_image|>", ICHAT_MODEL, ICHAT_THINKING,
                                     ICHAT_TEXT, ICHAT_CALL, NULL};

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
  bool ok = true;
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
    else if (kind == 0)
      json_put(&reasoning, text + body0, body_n);
    else if (kind == 1)
      json_put(&content, text + body0, body_n);
    else
    {
      if (!chat_name_clean(text + name0, name_n))
      {
        ok = osmos_fail(err, "a call's header name holds control chars or '<'/'>'");
        break;
      }
      char jerr[OSMOS_ERR] = "";
      Json *v = json_parse_within(text + body0, body_n, CHAT_ARGS_BUDGET, NULL, jerr);
      const Json *nm_v = v ? json_get(v, "name") : NULL, *args = v ? json_get(v, "args") : NULL;
      if (!v || v->type != JSON_OBJECT || v->n != 2 || !nm_v || nm_v->type != JSON_STRING || !args ||
          args->type != JSON_OBJECT || nm_v->len != name_n || memcmp(nm_v->s, text + name0, name_n))
        ok = osmos_fail(err, "%s", v ? "a call's JSON not {name, args} of its header's name" : "a call's JSON does not parse");
      else
      {
        json_puts(&calls, n_calls++ ? ", " : "");
        JsonBuf a = {0};
        json_dump(&a, args);
        chat_emit_call(&calls, text + name0, name_n, a.p, a.n);
        calls.oom |= a.oom;
        free(a.p);
      }
      json_free(v);
    }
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
  JsonBuf reasoning = {0}, content = {0};
  const size_t ne = strlen(ICHAT_EOS);
  if (len >= ne && !memcmp(shape + len - ne, ICHAT_EOS, ne))
    len -= ne;
  for (size_t at = 0; at < len;)
  {
    IchatBlock kind;
    const long h = ichat_header(shape + at, len - at, &kind);
    if (h <= 0 || (kind != ICHAT_BLOCK_THINKING && kind != ICHAT_BLOCK_TEXT))
      break;
    at += (size_t)h;
    const char *e = memmem(shape + at, len - at, ICHAT_END, strlen(ICHAT_END));
    const size_t n = e ? (size_t)(e - (shape + at)) : len - at;
    json_put(kind == ICHAT_BLOCK_THINKING ? &reasoning : &content, text + at, n);
    at += n + (e ? strlen(ICHAT_END) : 0);
  }
  if (reasoning.oom || content.oom)
    out->oom = true;
  else
    chat_emit_assistant(out, content.p, content.n, reasoning.p, reasoning.n, NULL, 0);
  free(reasoning.p), free(content.p);
}
