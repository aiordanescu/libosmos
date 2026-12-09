#define _GNU_SOURCE /* memmem */
#include <stdlib.h>
#include <string.h>

#include "chat_qwen_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_mc5.h"

/* MiniCPM5's template's render (osmos/text/chat_mc5.h), its branches in its order */

#define IM_START "<|im_start|>"
#define TOOLS_HEAD "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
#define TOOLS_TAIL                                                                                                    \
  "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, "   \
  "just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML " \
  "object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">"     \
  "param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap " \
  "it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
#define DEF_SEP "<tool_def_sep>"

static bool is(const char *s, const char *lit) { return s && !strcmp(s, lit); }
static const char *role_of(const Json *m) { return json_str(m, "role"); }
static bool has(Span s, const char *lit) { return memmem(s.p, s.n, lit, strlen(lit)) != NULL; }

/* a call's name or key as its markup can hold it: not empty, no newline, '"' or '<' */
static bool name_ok(const char *p, size_t n) { return qchat_name_ok(p, n) && !memchr(p, '"', n); }

/* a message's content as the template reads it, text parts joined (osmos's): *s its text, *str whether it is a
   string to the template (a list joined counts; null or another value not) */
static bool text_of(const Json *c, JsonBuf *joined, Span *s, bool *str, char *err)
{
  *s = (Span){"", 0}, *str = false;
  if (!c || c->type == JSON_NULL)
    return true;
  if (c->type == JSON_STRING)
    return *s = (Span){c->s, c->len}, *str = true;
  if (c->type != JSON_ARRAY)
    return true;
  for (size_t i = 0; i < c->n; i++)
  {
    const Json *p = c->item[i], *t = json_get(p, "text");
    if (p->type != JSON_OBJECT || !is(json_str(p, "type"), "text") || !t || t->type != JSON_STRING)
      return osmos_fail(err, "a content part not text: osmos reads text parts only (no image or other part)");
    json_put(joined, t->s, t->len);
  }
  return *s = (Span){joined->p ? joined->p : "", joined->n}, *str = true;
}

static void put(JsonBuf *b, Span s) { json_put(b, s.p, s.n); }

static Span lstrip_nl(Span s)
{
  while (s.n && *s.p == '\n')
    s.p++, s.n--;
  return s;
}

static Span rstrip_nl(Span s)
{
  while (s.n && s.p[s.n - 1] == '\n')
    s.n--;
  return s;
}

/* the system turn, the tools' block in it (the template's tool_definitions) */
static bool system_turn(JsonBuf *b, const Json *ms, const Json *br, const Json *tools, char *err)
{
  const bool sys = is(role_of(ms->item[0]), "system");
  if (!tools && !sys)
    return true;
  JsonBuf joined = {0}, bjoined = {0}, defs = {0};
  Span c = {"", 0}, bc = {"", 0};
  bool str = false, bstr = false, ok = !sys || text_of(json_get(ms->item[0], "content"), &joined, &c, &str, err);
  if (ok && sys && br && br != ms)
    ok = text_of(json_get(br->item[0], "content"), &bjoined, &bc, &bstr, err);
  else
    bc = c;
  if (ok && sys && !str)
    ok = osmos_fail(err, "a leading system message's content: a string (the template adds it to text)");
  json_puts(b, IM_START "system\n");
  if (ok && tools)
  {
    json_puts(&defs, TOOLS_HEAD);
    for (size_t i = 0; i < tools->n; i++)
      json_puts(&defs, "\n"), json_dump(&defs, tools->item[i]);
    json_puts(&defs, TOOLS_TAIL);
    if (!sys)
      json_put(b, defs.p, defs.n); /* (its lstrip: it starts "# Tools") */
    else if (bc.n != c.n || !has(bc, DEF_SEP))
      put(b, c), json_puts(b, "\n\n"), json_put(b, defs.p, defs.n);
    else /* str.replace: every <tool_def_sep> (offsets from bc so shape keeps text's splits) */
      for (size_t at = 0; at <= bc.n;)
      {
        const char *k = memmem(bc.p + at, bc.n - at, DEF_SEP, strlen(DEF_SEP));
        const size_t end = k ? (size_t)(k - bc.p) : bc.n;
        json_put(b, c.p + at, end - at);
        if (!k)
          break;
        json_put(b, defs.p, defs.n);
        at = end + strlen(DEF_SEP);
      }
  }
  else if (ok)
    put(b, c);
  json_puts(b, MCHAT_EOS "\n");
  free(joined.p), free(bjoined.p), free(defs.p);
  return ok;
}

/* a param's value: a string as given, any other its JSON; CDATA around one holding '<', '&' or a newline (decided from
   branch bv so defused '<' -> '=' keeps identical framing) */
static bool param(JsonBuf *b, const char *key, size_t klen, const Json *v, const Json *bv, char *err)
{
  if (!name_ok(key, klen))
    return osmos_fail(err, "a tool call's argument key holds a newline, '\"' or '<' (the format's own markup)");
  JsonBuf j = {0}, bj = {0};
  Span s = v->type == JSON_STRING ? (Span){v->s, v->len} : (json_dump(&j, v), (Span){j.p ? j.p : "", j.n});
  Span bs = s;
  if (bv && bv != v)
    bs = bv->type == JSON_STRING ? (Span){bv->s, bv->len} : (json_dump(&bj, bv), (Span){bj.p ? bj.p : "", bj.n});
  const bool cdata = memchr(bs.p, '<', bs.n) || memchr(bs.p, '&', bs.n) || memchr(bs.p, '\n', bs.n);
  if (cdata && has(bs, "]]>"))
    return free(j.p), free(bj.p), osmos_fail(err, "a tool call's argument value holds ]]> where it would be CDATA (the section's end)");
  json_puts(b, "<param name=\""), json_put(b, key, klen), json_puts(b, "\">");
  if (cdata)
    json_puts(b, "<![CDATA["), put(b, s), json_puts(b, "]]>");
  else
    put(b, s);
  json_puts(b, "</param>");
  free(j.p), free(bj.p);
  return true;
}

static bool calls(JsonBuf *b, const Json *list, const Json *blist, bool content, char *err)
{
  for (size_t k = 0; k < list->n; k++)
  {
    const Json *tc = list->item[k];
    const Json *btc = blist && blist->type == JSON_ARRAY && k < blist->n ? blist->item[k] : tc;
    if (json_get(tc, "function"))
      tc = json_get(tc, "function");
    if (json_get(btc, "function"))
      btc = json_get(btc, "function");
    const Json *name = json_get(tc, "name"), *args = json_get(tc, "arguments");
    const Json *bargs = json_get(btc, "arguments");
    if (!name || name->type != JSON_STRING || !name_ok(name->s, name->len))
      return osmos_fail(err, "a tool call's function name: a string, without a newline, '\"' or '<' (its markup)");
    if (args && args->type == JSON_STRING && qchat_trim((Span){args->s, args->len}).n)
      return osmos_fail(err, "tool_call.arguments must be a dict/mapping, got a string — please json.loads() it "
                             "before calling apply_chat_template.");
    json_puts(b, (k || content) ? "\n" : ""), json_puts(b, "<function name=\""), json_put(b, name->s, name->len);
    json_puts(b, "\">");
    for (size_t i = 0; args && args->type == JSON_OBJECT && i < args->n; i++)
    {
      const Json *bv = bargs && bargs->type == JSON_OBJECT && i < bargs->n ? bargs->item[i] : args->item[i];
      if (!param(b, args->key[i], args->klen[i], args->item[i], bv, err))
        return false;
    }
    json_puts(b, "</function>");
  }
  return true;
}

static bool assistant(JsonBuf *b, const Json *m, const Json *bm, char *err)
{
  JsonBuf joined = {0}, bjoined = {0};
  Span content, bcontent = {"", 0}, reasoning = {"", 0};
  bool str, bstr = false, ok = text_of(json_get(m, "content"), &joined, &content, &str, err);
  if (ok && bm != m)
    ok = text_of(json_get(bm, "content"), &bjoined, &bcontent, &bstr, err);
  else
    bcontent = content;
  const Json *rc = json_get(m, "reasoning_content");
  if (rc && rc->type == JSON_STRING)
    reasoning = (Span){rc->s, rc->len};
  else if (ok && bcontent.n == content.n && has(bcontent, "</think>"))
  {
    const char *first = memmem(bcontent.p, bcontent.n, "</think>", 8), *last = first;
    for (const char *k = first; (k = memmem(k + 8, bcontent.n - (size_t)(k + 8 - bcontent.p), "</think>", 8));)
      last = k;
    Span before = rstrip_nl((Span){bcontent.p, (size_t)(first - bcontent.p)});
    for (const char *k = before.p; (k = memmem(k, before.n - (size_t)(k - before.p), "<think>", 7)); k += 7)
      before = (Span){k + 7, before.n - (size_t)(k + 7 - before.p)};
    before = lstrip_nl(before);
    reasoning = (Span){content.p + (size_t)(before.p - bcontent.p), before.n};
    Span after = lstrip_nl((Span){last + 8, bcontent.n - (size_t)(last + 8 - bcontent.p)});
    content = (Span){content.p + (size_t)(after.p - bcontent.p), after.n};
    bcontent = after;
  }
  json_puts(b, IM_START "assistant\n");
  if (reasoning.n)
    json_puts(b, "<think>\n"), put(b, rstrip_nl(lstrip_nl(reasoning))), json_puts(b, "\n</think>\n\n"),
        put(b, lstrip_nl(content));
  else if (!has(bcontent, "<think>") && !has(bcontent, "</think>"))
    json_puts(b, "<think>\n\n</think>\n\n"), put(b, lstrip_nl(content));
  else
    put(b, content);
  const Json *tc = json_get(m, "tool_calls"), *btc = json_get(bm, "tool_calls");
  if (ok && tc && tc->type == JSON_ARRAY && tc->n)
    ok = calls(b, tc, btc ? btc : tc, content.n > 0, err);
  json_puts(b, MCHAT_EOS "\n");
  free(joined.p), free(bjoined.p);
  return ok;
}

static bool turns(const Json *ms, const Json *br, JsonBuf *b, char *err)
{
  bool ok = true;
  for (size_t i = 0; ok && i < ms->n; i++)
  {
    const Json *m = ms->item[i], *bm = br ? br->item[i] : m;
    const char *role = role_of(m);
    JsonBuf joined = {0};
    Span c;
    bool str;
    if (is(role, "user") || (is(role, "system") && i))
    {
      if ((ok = text_of(json_get(m, "content"), &joined, &c, &str, err)))
        json_puts(b, IM_START), json_puts(b, role), json_puts(b, "\n"), put(b, c), json_puts(b, MCHAT_EOS "\n");
    }
    else if (is(role, "assistant"))
      ok = assistant(b, m, bm, err);
    else if (is(role, "tool"))
    {
      const Json *v = json_get(m, "content");
      if (!i || !is(role_of(ms->item[i - 1]), "tool"))
        json_puts(b, IM_START "user");
      json_puts(b, "\n<tool_response>\n");
      if ((ok = text_of(v, &joined, &c, &str, err)) && str)
        put(b, c);
      else if (ok)
        v ? json_dump(b, v) : json_puts(b, "null");
      json_puts(b, "\n</tool_response>");
      if (i + 1 == ms->n || !is(role_of(ms->item[i + 1]), "tool"))
        json_puts(b, MCHAT_EOS "\n");
    }
    else if (!is(role, "system"))
      ok = osmos_fail(err, "a message's role: system, user, assistant or tool (the template renders no other)");
    free(joined.p);
  }
  return ok;
}

bool mchat_render_with(const Json *messages, const Json *branch, const Json *tools, ChatMode mode, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  if (!messages || messages->type != JSON_ARRAY || !messages->n)
    return osmos_fail(err, "No messages provided.");
  if (branch && (branch->type != JSON_ARRAY || branch->n != messages->n))
    return osmos_fail(err, "branch: messages of another length");
  for (size_t i = 0; i < messages->n; i++)
    if (messages->item[i]->type != JSON_OBJECT || (branch && branch->item[i]->type != JSON_OBJECT))
      return osmos_fail(err, "messages: each an object");
  if (tools && tools->type != JSON_ARRAY && tools->type != JSON_NULL)
    return osmos_fail(err, "tools: a list of function tools");
  const Json *t = tools && tools->type == JSON_ARRAY && tools->n ? tools : NULL;
  json_puts(out, MCHAT_BOS);
  bool ok = system_turn(out, messages, branch, t, err) && turns(messages, branch, out, err);
  if (ok)
    json_puts(out, mode == CHAT_THINKING ? IM_START "assistant\n<think>\n" : IM_START "assistant\n<think>\n\n</think>\n\n");
  if (ok && out->oom)
    return osmos_fail(err, "out of memory");
  return ok;
}

bool mchat_render(const Json *messages, const Json *tools, ChatMode mode, JsonBuf *out, char err[OSMOS_ERR])
{
  return mchat_render_with(messages, NULL, tools, mode, out, err);
}
