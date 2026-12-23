/* Meta Muse-Glimmer-1.5 ATEM Harmony completion parser, streaming header classifier, and loose fallback */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_common.h"
#include "chat_parse_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_muse.h"

#define MUSE_HDR_FIRST " to="
#define MUSE_HDR_NEXT MUSECHAT_START "assistant to="
enum { MUSE_RECIP_MAX = 256 }; /* max streaming recipient header length before fallback */

const char *const musechat_refused[] = {
    MUSECHAT_BOS, MUSECHAT_EOS, MUSECHAT_START, MUSECHAT_MSG, MUSECHAT_EOM, MUSECHAT_EOT, MUSECHAT_IMAGE_START,
    MUSECHAT_IMAGE_END, MUSECHAT_IMAGE_PAD, MUSECHAT_VIDEO_PAD, NULL};

/* Streaming boundary classifier: accepts either turn-initial " to=<recip><|message|>" or post-<|eom|>
   "<|start|>assistant to=<recip><|message|>", plus <|eot|>/<|end_of_text|>. Holds on any incomplete prefix. */
long musechat_header(const char *p, size_t n, MuseBlock *kind)
{
  if (!n)
    return MUSECHAT_HOLD;
  if (!p || !kind)
    return 0;
  if (cspan_starts_at(p, n, MUSECHAT_EOT) || cspan_starts_at(p, n, MUSECHAT_EOS))
    return *kind = MUSE_BLOCK_END, 0;
  if (cspan_begins(p, n, MUSECHAT_EOT) || cspan_begins(p, n, MUSECHAT_EOS))
    return MUSECHAT_HOLD;

  size_t off = 0;
  if (cspan_starts_at(p, n, MUSE_HDR_FIRST))
    off = strlen(MUSE_HDR_FIRST);
  else if (cspan_starts_at(p, n, MUSE_HDR_NEXT))
    off = strlen(MUSE_HDR_NEXT);
  else if (cspan_begins(p, n, MUSE_HDR_FIRST) || cspan_begins(p, n, MUSE_HDR_NEXT))
    return MUSECHAT_HOLD;
  else
    return *kind = MUSE_BLOCK_END, 0;

  const size_t rem = n - off, ml = strlen(MUSECHAT_MSG);
  const char *r = p + off;
  const char *msg = memmem(r, rem, MUSECHAT_MSG, ml);
  if (!msg)
  {
    if (rem > MUSE_RECIP_MAX + ml)
      return *kind = MUSE_BLOCK_END, 0;
    for (size_t i = 0; i < rem; i++)
    {
      const unsigned char c = (unsigned char)r[i];
      if (c < 0x20u || c == '>')
        return *kind = MUSE_BLOCK_END, 0;
      if (c == '<')
      {
        const size_t tail = rem - i;
        if (tail < ml && !memcmp(r + i, MUSECHAT_MSG, tail))
          return MUSECHAT_HOLD;
        return *kind = MUSE_BLOCK_END, 0;
      }
    }
    return MUSECHAT_HOLD;
  }
  const size_t rlen = (size_t)(msg - r);
  if (!rlen || rlen > MUSE_RECIP_MAX || !chat_name_clean(r, rlen))
    return *kind = MUSE_BLOCK_END, 0;
  const long consumed = (long)((size_t)(msg - p) + ml);
  if (rlen == 4 && !memcmp(r, "self", 4))
    return *kind = MUSE_BLOCK_SELF, consumed;
  if (rlen == 10 && !memcmp(r, "commentary", 10))
    return *kind = MUSE_BLOCK_COMMENTARY, consumed;
  if (rlen == 4 && !memcmp(r, "user", 4))
    return *kind = MUSE_BLOCK_USER, consumed;
  return *kind = MUSE_BLOCK_TOOL, 0;
}

/* raw XML attribute value: muse_esc_attr escapes '"', '<', '>' and replaces CR/LF, so none appear unescaped */
static bool raw_attr_ok(Span s)
{
  for (size_t i = 0; i < s.n; i++)
  {
    const unsigned char c = (unsigned char)s.p[i];
    if (c < 0x20u || c == '"' || c == '<' || c == '>')
      return false;
  }
  return s.n > 0;
}

/* Lookup parameter schema across both flat OpenAI tools and Muse namespace tools ("ns.fn") */
static const Json *muse_arg_schema(const Json *tools, const char *fn, size_t fn_n, const char *param, size_t param_n)
{
  const Json *s = chat_arg_schema(tools, fn, fn_n, param, param_n);
  if (s || !tools || tools->type != JSON_ARRAY)
    return s;
  const char *dot = memchr(fn, '.', fn_n);
  if (!dot)
    return NULL;
  const size_t ns_n = (size_t)(dot - fn), m_n = fn_n - ns_n - 1;
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!is_jstr(json_get(t, "type"), "namespace"))
      continue;
    const Json *nm = json_get(t, "name");
    if (nm && nm->type == JSON_STRING && nm->len == ns_n && !memcmp(nm->s, fn, ns_n))
      return chat_arg_schema(json_get(t, "tools"), dot + 1, m_n, param, param_n);
  }
  return NULL;
}

static void emit_param_val(JsonBuf *args, const char *raw, size_t n, const Json *schema)
{
  if (schema)
  {
    chat_arg_value(args, raw, n, schema);
    return;
  }
  /* Without schema: parse JSON arrays/objects (ATEM spec), keep scalars/strings verbatim without stripping spaces */
  if (n >= 2 && ((raw[0] == '{' && raw[n - 1] == '}') || (raw[0] == '[' && raw[n - 1] == ']')))
  {
    char jerr[OSMOS_ERR] = "";
    Json *v = json_parse_within(raw, n, CHAT_ARGS_BUDGET, NULL, jerr);
    if (v && (v->type == JSON_OBJECT || v->type == JSON_ARRAY))
    {
      json_dump(args, v);
      json_free(v);
      return;
    }
    json_free(v);
  }
  json_dump_string(args, raw, n);
}

static bool parse_atem_body(Span body, const char *recip, size_t recip_n, const Json *tools, JsonBuf *calls,
                            size_t *n_calls, bool loose, bool *oom_out, char err[OSMOS_ERR])
{
  body = cspan_lstrip(body);
  while (body.n && cspan_is_ws(body.p[body.n - 1]))
    body.n--;
  const size_t cl_n = strlen(MUSECHAT_CALLS_CLOSE);
  if (!cspan_take(&body, MUSECHAT_CALLS_OPEN))
    return osmos_fail(err, "tool block missing <atem:function_calls> wrapper");
  if (!loose)
  {
    if (body.n < cl_n || memcmp(body.p + body.n - cl_n, MUSECHAT_CALLS_CLOSE, cl_n))
      return osmos_fail(err, "tool block missing <atem:function_calls> wrapper");
    body.n -= cl_n;
  }
  const bool generic_tool = recip_n == 4 && !memcmp(recip, "tool", 4);
  size_t invoked = 0;
  while (body.n)
  {
    body = cspan_lstrip(body);
    if (!body.n)
      break;
    if (loose && cspan_take(&body, MUSECHAT_CALLS_CLOSE))
      break;
    if (!cspan_take(&body, MUSECHAT_INVOKE_OPEN))
      return loose ? (invoked > 0) : osmos_fail(err, "expected <atem:invoke name=\"...\">");
    Span raw_name;
    if (!cspan_upto(&body, "\">", &raw_name) || !raw_attr_ok(raw_name))
      return loose ? (invoked > 0) : osmos_fail(err, "unclosed or malformed <atem:invoke> tag");
    JsonBuf fn_buf = {0};
    const Span fn = cspan_unescape_xml(raw_name, &fn_buf, true);
    if (fn_buf.oom)
    {
      if (oom_out)
        *oom_out = true;
      return free(fn_buf.p), osmos_fail(err, "out of memory");
    }
    if (!fn.n || !chat_name_clean(fn.p, fn.n) || (!generic_tool && (fn.n != recip_n || memcmp(fn.p, recip, recip_n))))
      return free(fn_buf.p), loose ? (invoked > 0) : osmos_fail(err, "ATEM invoke name does not match recipient");

    JsonBuf args = {0};
    ChatParams seen;
    chat_params_init(&seen, true);
    json_puts(&args, "{");
    size_t np = 0;
    bool ok = true, closed = false, oom = false;
    while (ok)
    {
      body = cspan_lstrip(body);
      if (cspan_take(&body, MUSECHAT_INVOKE_CLOSE))
      {
        closed = true;
        break;
      }
      if (!body.n)
      {
        ok = osmos_fail(err, "unclosed </atem:invoke>");
        break;
      }
      if (!cspan_take(&body, MUSECHAT_PARAM_OPEN))
      {
        ok = osmos_fail(err, "expected <atem:parameter name=\"...\">");
        break;
      }
      Span raw_pn, val;
      if (!cspan_upto(&body, "\">", &raw_pn) || !raw_attr_ok(raw_pn) || !cspan_upto(&body, MUSECHAT_PARAM_CLOSE, &val))
      {
        ok = osmos_fail(err, "malformed or unclosed <atem:parameter>");
        break;
      }
      JsonBuf pn_buf = {0};
      const Span pn = cspan_unescape_xml(raw_pn, &pn_buf, true);
      if (pn_buf.oom)
        oom = true, ok = osmos_fail(err, "out of memory");
      else if (!pn.n)
        ok = osmos_fail(err, "invalid ATEM parameter name");
      else
      {
        const int dup = chat_params_add(&seen, pn.p, pn.n);
        if (dup <= 0)
        {
          if (dup < 0)
            oom = true;
          ok = osmos_fail(err, "%s", dup < 0 ? "out of memory" : "duplicate ATEM parameter name");
        }
        else
        {
          if (np++)
            json_puts(&args, ", ");
          json_dump_string(&args, pn.p, pn.n);
          json_puts(&args, ": ");
          emit_param_val(&args, val.p, val.n, muse_arg_schema(tools, fn.p, fn.n, pn.p, pn.n));
        }
      }
      free(pn_buf.p);
    }
    chat_params_free(&seen);
    if (!ok || !closed)
    {
      if (oom && oom_out)
        *oom_out = true;
      free(fn_buf.p), free(args.p);
      return (!oom && loose) ? (invoked > 0) : false;
    }
    json_puts(&args, "}");
    if (args.oom)
    {
      if (oom_out)
        *oom_out = true;
      return free(fn_buf.p), free(args.p), osmos_fail(err, "out of memory");
    }
    json_puts(calls, (*n_calls)++ ? ", " : "");
    chat_emit_call(calls, fn.p, fn.n, args.p, args.n);
    free(fn_buf.p), free(args.p);
    if (calls->oom)
    {
      if (oom_out)
        *oom_out = true;
      return osmos_fail(err, "out of memory");
    }
    invoked++;
  }
  return invoked > 0 || osmos_fail(err, "empty <atem:function_calls> block");
}

bool musechat_parse_shaped(const char *text, const char *shape, size_t len, const Json *tools, JsonBuf *out,
                           char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!text || !shape || !out)
    return osmos_fail(err, "no completion or output");
  const size_t eot_n = strlen(MUSECHAT_EOT), eos_n = strlen(MUSECHAT_EOS);
  size_t end = 0;
  if (len >= eot_n && !memcmp(shape + len - eot_n, MUSECHAT_EOT, eot_n))
    end = len - eot_n;
  else if (len >= eos_n && !memcmp(shape + len - eos_n, MUSECHAT_EOS, eos_n))
    end = len - eos_n;
  else
    return osmos_fail(err, "no end of turn (" MUSECHAT_EOT ")");

  Span s = {shape, end};
  JsonBuf reason = {0}, content = {0}, calls = {0};
  json_puts(&calls, "[");
  size_t n_calls = 0;
  bool ok = true, first = true, called = false;
  while (ok && s.n)
  {
    const char *hdr = first ? MUSE_HDR_FIRST : MUSE_HDR_NEXT;
    first = false;
    if (!cspan_take(&s, hdr))
    {
      ok = osmos_fail(err, "a block without its recipient header");
      break;
    }
    Span rec_sh;
    if (!cspan_upto(&s, MUSECHAT_MSG, &rec_sh) || !rec_sh.n || !cspan_clean(rec_sh, musechat_refused) ||
        !chat_name_clean(text + (size_t)(rec_sh.p - shape), rec_sh.n))
    {
      ok = osmos_fail(err, "invalid or missing block recipient");
      break;
    }
    const Span rec_tx = cspan_on(rec_sh, shape, text);
    Span body_sh;
    if (!cspan_upto(&s, MUSECHAT_EOM, &body_sh))
      body_sh = s, s.n = 0;
    if (!cspan_clean(body_sh, musechat_refused))
    {
      ok = osmos_fail(err, "a special token in completion text");
      break;
    }
    const Span body_tx = cspan_on(body_sh, shape, text);
    const bool self = rec_tx.n == 4 && !memcmp(rec_tx.p, "self", 4);
    const bool said = (rec_tx.n == 4 && !memcmp(rec_tx.p, "user", 4)) ||
                      (rec_tx.n == 10 && !memcmp(rec_tx.p, "commentary", 10));
    /* the template's turn is [self] [commentary] call...call: the stream stops at the first call (its header's DONE),
       so a self/commentary/user block past a call is refused here rather than said only in the whole answer */
    if (called && (self || said))
    {
      ok = osmos_fail(err, "a block past a tool call other than another call");
      break;
    }
    if (self)
      json_put(&reason, body_tx.p, body_tx.n);
    else if (said)
      json_put(&content, body_tx.p, body_tx.n);
    else
      ok = parse_atem_body(body_tx, rec_tx.p, rec_tx.n, tools, &calls, &n_calls, false, NULL, err), called = true;
  }
  if (ok)
  {
    json_puts(&calls, "]");
    chat_emit_assistant(out, content.p, content.n, reason.p, reason.n, calls.p, calls.n);
    ok = !(out->oom || reason.oom || content.oom || calls.oom) || osmos_fail(err, "out of memory");
  }
  free(reason.p), free(content.p), free(calls.p);
  return ok;
}

bool musechat_parse(const char *text, size_t len, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return musechat_parse_shaped(text, text, len, tools, out, err);
}

void musechat_loose_with(const char *text, const char *shape, size_t len, const Json *tools, JsonBuf *out)
{
  if (!out)
    return;
  if (!text || !shape)
  {
    out->oom = true;
    return;
  }
  const size_t eot_n = strlen(MUSECHAT_EOT), eos_n = strlen(MUSECHAT_EOS), eom_n = strlen(MUSECHAT_EOM);
  if (len >= eot_n && !memcmp(shape + len - eot_n, MUSECHAT_EOT, eot_n))
    len -= eot_n;
  else if (len >= eos_n && !memcmp(shape + len - eos_n, MUSECHAT_EOS, eos_n))
    len -= eos_n;
  JsonBuf reason = {0}, content = {0}, calls = {0};
  json_puts(&calls, "[");
  size_t at = 0, n_calls = 0;
  bool oom = false;
  while (at < len)
  {
    MuseBlock kind;
    const long h = musechat_header(shape + at, len - at, &kind);
    if (h <= 0 || (kind != MUSE_BLOCK_SELF && kind != MUSE_BLOCK_COMMENTARY && kind != MUSE_BLOCK_USER))
      break;
    at += (size_t)h;
    const char *e = memmem(shape + at, len - at, MUSECHAT_EOM, eom_n);
    const size_t n = e ? (size_t)(e - (shape + at)) : len - at;
    json_put(kind == MUSE_BLOCK_SELF ? &reason : &content, text + at, n);
    at += n + (e ? eom_n : 0);
  }
  while (at < len)
  {
    MuseBlock kind;
    if (musechat_header(shape + at, len - at, &kind) != 0 || kind != MUSE_BLOCK_TOOL)
      break;
    Span s = {shape + at, len - at};
    if (!cspan_take(&s, at == 0 ? MUSE_HDR_FIRST : MUSE_HDR_NEXT))
      break;
    Span rec_sh;
    if (!cspan_upto(&s, MUSECHAT_MSG, &rec_sh) || !rec_sh.n || !cspan_clean(rec_sh, musechat_refused) ||
        !chat_name_clean(text + (size_t)(rec_sh.p - shape), rec_sh.n))
      break;
    const Span rec_tx = cspan_on(rec_sh, shape, text);
    Span body_sh;
    const bool has_eom = cspan_upto(&s, MUSECHAT_EOM, &body_sh);
    if (!has_eom)
      body_sh = s, s.n = 0;
    if (!cspan_clean(body_sh, musechat_refused))
      break;
    const Span body_tx = cspan_on(body_sh, shape, text);
    char ignored[OSMOS_ERR] = "";
    const bool ok = parse_atem_body(body_tx, rec_tx.p, rec_tx.n, tools, &calls, &n_calls, !has_eom, &oom, ignored);
    if (!ok || oom || !has_eom)
      break;
    at = (size_t)(s.p - shape);
  }
  json_puts(&calls, "]");
  if (reason.oom || content.oom || calls.oom || oom)
    out->oom = true;
  else
    chat_emit_assistant(out, content.p, content.n, reason.p, reason.n, calls.p, calls.n);
  free(reason.p), free(content.p), free(calls.p);
}

void musechat_loose(const char *text, const char *shape, size_t len, JsonBuf *out)
{
  musechat_loose_with(text, shape, len, NULL, out);
}
