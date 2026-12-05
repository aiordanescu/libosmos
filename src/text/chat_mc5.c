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
static bool system_turn(JsonBuf *b, const Json *ms, const Json *tools, char *err)
{
  const bool sys = is(role_of(ms->item[0]), "system");
  if (!tools && !sys)
    return true;
  JsonBuf joined = {0}, defs = {0};
  Span c;
  bool str, ok = !sys || text_of(json_get(ms->item[0], "content"), &joined, &c, &str, err);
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
    else if (!has(c, DEF_SEP))
      put(b, c), json_puts(b, "\n\n"), json_put(b, defs.p, defs.n);
    else /* str.replace: every <tool_def_sep> */
      for (const char *p = c.p, *e = c.p + c.n, *k; p <= e; p = k + strlen(DEF_SEP))
      {
        k = memmem(p, (size_t)(e - p), DEF_SEP, strlen(DEF_SEP));
        json_put(b, p, (size_t)((k ? k : e) - p));
        if (!k)
          break;
        json_put(b, defs.p, defs.n);
      }
  }
  else if (ok)
    put(b, c);
  json_puts(b, MCHAT_EOS "\n");
  free(joined.p), free(defs.p);
  return ok;
}

/* a param's value: a string as given, any other its JSON; CDATA around one holding '<', '&' or a newline */
static bool param(JsonBuf *b, const char *key, size_t klen, const Json *v, char *err)
{
  if (!name_ok(key, klen))
    return osmos_fail(err, "a tool call's argument key holds a newline, '\"' or '<' (the format's own markup)");
  JsonBuf j = {0};
  Span s = v->type == JSON_STRING ? (Span){v->s, v->len} : (json_dump(&j, v), (Span){j.p ? j.p : "", j.n});
  const bool cdata = memchr(s.p, '<', s.n) || memchr(s.p, '&', s.n) || memchr(s.p, '\n', s.n);
  if (cdata && has(s, "]]>"))
    return free(j.p), osmos_fail(err, "a tool call's argument value holds ]]> where it would be CDATA (the section's end)");
  json_puts(b, "<param name=\""), json_put(b, key, klen), json_puts(b, "\">");
  if (cdata)
    json_puts(b, "<![CDATA["), put(b, s), json_puts(b, "]]>");
  else
    put(b, s);
  json_puts(b, "</param>");
  free(j.p);
  return true;
}

static bool calls(JsonBuf *b, const Json *list, bool content, char *err)
{
  for (size_t k = 0; k < list->n; k++)
  {
    const Json *tc = list->item[k];
    if (json_get(tc, "function"))
      tc = json_get(tc, "function");
    const Json *name = json_get(tc, "name"), *args = json_get(tc, "arguments");
    if (!name || name->type != JSON_STRING || !name_ok(name->s, name->len))
      return osmos_fail(err, "a tool call's function name: a string, without a newline, '\"' or '<' (its markup)");
    if (args && args->type == JSON_STRING && qchat_trim((Span){args->s, args->len}).n)
      return osmos_fail(err, "tool_call.arguments must be a dict/mapping, got a string — please json.loads() it "
                             "before calling apply_chat_template.");
    json_puts(b, (k || content) ? "\n" : ""), json_puts(b, "<function name=\""), json_put(b, name->s, name->len);
    json_puts(b, "\">");
    for (size_t i = 0; args && args->type == JSON_OBJECT && i < args->n; i++)
      if (!param(b, args->key[i], args->klen[i], args->item[i], err))
        return false;
    json_puts(b, "</function>");
  }
  return true;
}

static bool assistant(JsonBuf *b, const Json *m, char *err)
{
  JsonBuf joined = {0};
  Span content, reasoning = {"", 0};
  bool str, ok = text_of(json_get(m, "content"), &joined, &content, &str, err);
  const Json *rc = json_get(m, "reasoning_content");
  if (rc && rc->type == JSON_STRING)
    reasoning = (Span){rc->s, rc->len};
  else if (ok && has(content, "</think>"))
  {
    const char *first = memmem(content.p, content.n, "</think>", 8), *last = first;
    for (const char *k = first; (k = memmem(k + 8, content.n - (size_t)(k + 8 - content.p), "</think>", 8));)
      last = k;
    Span before = rstrip_nl((Span){content.p, (size_t)(first - content.p)});
    for (const char *k = before.p; (k = memmem(k, before.n - (size_t)(k - before.p), "<think>", 7)); k += 7)
      before = (Span){k + 7, before.n - (size_t)(k + 7 - before.p)};
    reasoning = lstrip_nl(before);
    content = lstrip_nl((Span){last + 8, content.n - (size_t)(last + 8 - content.p)});
  }
  json_puts(b, IM_START "assistant\n");
  if (reasoning.n)
    json_puts(b, "<think>\n"), put(b, rstrip_nl(lstrip_nl(reasoning))), json_puts(b, "\n</think>\n\n"),
        put(b, lstrip_nl(content));
  else if (!has(content, "<think>") && !has(content, "</think>"))
    json_puts(b, "<think>\n\n</think>\n\n"), put(b, lstrip_nl(content));
  else
    put(b, content);
  const Json *tc = json_get(m, "tool_calls");
  if (ok && tc && tc->type == JSON_ARRAY && tc->n)
    ok = calls(b, tc, content.n > 0, err);
  json_puts(b, MCHAT_EOS "\n");
  free(joined.p);
  return ok;
}

static bool turns(const Json *ms, JsonBuf *b, char *err)
{
  bool ok = true;
  for (size_t i = 0; ok && i < ms->n; i++)
  {
    const Json *m = ms->item[i];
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
      ok = assistant(b, m, err);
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

bool mchat_render(const Json *messages, const Json *tools, ChatMode mode, JsonBuf *out, char err[OSMOS_ERR])
{
  if (!messages || messages->type != JSON_ARRAY || !messages->n)
    return osmos_fail(err, "No messages provided.");
  for (size_t i = 0; i < messages->n; i++)
    if (messages->item[i]->type != JSON_OBJECT)
      return osmos_fail(err, "messages: each an object");
  if (tools && tools->type != JSON_ARRAY && tools->type != JSON_NULL)
    return osmos_fail(err, "tools: a list of function tools");
  const Json *t = tools && tools->type == JSON_ARRAY && tools->n ? tools : NULL;
  json_puts(out, MCHAT_BOS);
  bool ok = system_turn(out, messages, t, err) && turns(messages, out, err);
  if (ok)
    json_puts(out, mode == CHAT_THINKING ? IM_START "assistant\n<think>\n" : IM_START "assistant\n<think>\n\n</think>\n\n");
  if (ok && out->oom)
    return osmos_fail(err, "out of memory");
  return ok;
}
