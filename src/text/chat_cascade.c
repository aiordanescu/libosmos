#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "chat_qwen_impl.h"
#include "osmos/text/chat_cascade.h"

/* the template's render (osmos/text/chat_cascade.h), its branches in its order */

#define IM_START "<|im_start|>"

static bool key_in(const char *key, size_t n, const char *const *list)
{
  for (; *list; list++)
    if (strlen(*list) == n && !memcmp(key, *list, n))
      return true;
  return false;
}

/* Python's str of a value: a string as it is, a list of strings (a type's ["string", "null"]) with single quotes */
static bool py_str(JsonBuf *b, const Json *v, char *err)
{
  if (v->type == JSON_STRING)
    return json_put(b, v->s, v->len), true;
  if (v->type == JSON_TRUE || v->type == JSON_FALSE || v->type == JSON_NULL)
    return json_puts(b, v->type == JSON_TRUE ? "True" : v->type == JSON_FALSE ? "False" : "None"), true;
  if (v->type != JSON_ARRAY)
    return v->type == JSON_OBJECT ? osmos_fail(err, "a tool's type or description: an object") : (json_dump(b, v), true);
  json_puts(b, "[");
  for (size_t i = 0; i < v->n; i++)
  {
    const Json *s = v->item[i];
    if (s->type != JSON_STRING || memchr(s->s, '\'', s->len) || memchr(s->s, '\\', s->len))
      return osmos_fail(err, "a tool's type or description: a list of anything but plain names");
    json_puts(b, i ? ", '" : "'"), json_put(b, s->s, s->len), json_puts(b, "'");
  }
  json_puts(b, "]");
  return true;
}

typedef enum
{
  AS_STR,
  AS_TRIMMED,
  AS_JSON
} FieldAs;

static bool field(JsonBuf *b, const char *key, size_t n, const Json *v, FieldAs as, char *err)
{
  if (!v)
    return true;
  if (!qchat_name_ok(key, n))
    return osmos_fail(err, "a tool's schema key holds a newline, '<' or '>' (the format's own markup)");
  json_puts(b, "\n<"), json_put(b, key, n), json_puts(b, ">");
  if (as == AS_JSON)
    json_dump(b, v);
  else if (as == AS_TRIMMED && v->type == JSON_STRING)
    cspan_put(b, qchat_trim((Span){v->s, v->len}));
  else if (!py_str(b, v, err))
    return false;
  json_puts(b, "</"), json_put(b, key, n), json_puts(b, ">");
  return true;
}

/* render_extra_keys: the keys the template has no line of its own for, in the client's order */
static bool extra_keys(JsonBuf *b, const Json *obj, const char *const *handled, char *err)
{
  for (size_t i = 0; obj && obj->type == JSON_OBJECT && i < obj->n; i++)
  {
    const Json *v = obj->item[i];
    const FieldAs as = v->type == JSON_OBJECT || v->type == JSON_ARRAY ? AS_JSON : AS_STR;
    if (!key_in(obj->key[i], obj->klen[i], handled) && !field(b, obj->key[i], obj->klen[i], v, as, err))
      return false;
  }
  return true;
}

static bool parameter(JsonBuf *b, const char *name, size_t n, const Json *v, char *err)
{
  static const char *const handled[] = {"name", "type", "description", "enum", NULL};
  if (!qchat_name_ok(name, n) || v->type != JSON_OBJECT)
    return osmos_fail(err, "a tool's parameter: a name without the format's markup, and an object");
  json_puts(b, "\n<parameter>\n<name>"), json_put(b, name, n), json_puts(b, "</name>");
  if (!field(b, "type", 4, json_get(v, "type"), AS_STR, err) ||
      !field(b, "description", 11, json_get(v, "description"), AS_TRIMMED, err) ||
      !field(b, "enum", 4, json_get(v, "enum"), AS_JSON, err) || !extra_keys(b, v, handled, err))
    return false;
  json_puts(b, "\n</parameter>");
  return true;
}

static bool definition(JsonBuf *b, const Json *fn, char *err)
{
  static const char *const of_params[] = {"type", "properties", "required", NULL};
  static const char *const of_fn[] = {"type", "name", "description", "parameters", NULL};
  const Json *name = json_get(fn, "name"), *params = json_get(fn, "parameters"), *props = json_get(params, "properties");
  if (!name || name->type != JSON_STRING || !qchat_name_ok(name->s, name->len))
    return osmos_fail(err, "a tool's function name: a string without the format's markup");
  json_puts(b, "\n<function>");
  if (!field(b, "name", 4, name, AS_STR, err) ||
      !field(b, "description", 11, json_get(fn, "description"), AS_TRIMMED, err))
    return false;
  json_puts(b, "\n<parameters>");
  for (size_t i = 0; props && props->type == JSON_OBJECT && i < props->n; i++)
    if (!parameter(b, props->key[i], props->klen[i], props->item[i], err))
      return false;
  if (!extra_keys(b, params, of_params, err) || !field(b, "required", 8, json_get(params, "required"), AS_JSON, err))
    return false;
  json_puts(b, "\n</parameters>");
  if (!extra_keys(b, fn, of_fn, err))
    return false;
  json_puts(b, "\n</function>");
  return true;
}

/* a message's text and its branch's (the client's own, the same length), text parts joined into *own */
typedef struct
{
  Span text, branch;
  JsonBuf own, branch_own;
} Said;

static bool text_of(const Json *c, bool may_be_null, JsonBuf *own, Span *s, char *err)
{
  *s = (Span){"", 0};
  if (may_be_null && (!c || c->type == JSON_NULL))
    return true;
  if (c && c->type == JSON_STRING)
    return *s = (Span){c->s, c->len}, true;
  if (!c || c->type != JSON_ARRAY)
    return osmos_fail(err, "a message's content: a string or text parts");
  for (size_t i = 0; i < c->n; i++)
  {
    const Json *t = json_get(c->item[i], "text");
    if (!is_jstr(json_get(c->item[i], "type"), "text") || !t || t->type != JSON_STRING)
      return osmos_fail(err, "a content part not text: Cascade 3 reads text only");
    json_put(own, t->s, t->len);
  }
  if (own->oom)
    return osmos_fail(err, "out of memory");
  return *s = (Span){own->p ? own->p : "", own->n}, true;
}

static bool said(const Json *m, const Json *bm, const char *key, Said *s, char *err)
{
  const bool assistant = is_jstr(chat_role_of(m), "assistant");
  if (!text_of(json_get(m, key), assistant, &s->own, &s->text, err))
    return false;
  if (!text_of(json_get(bm, key), assistant, &s->branch_own, &s->branch, err))
    return false;
  return s->text.n == s->branch.n || osmos_fail(err, "branch: a content of another length");
}

/* s with the spaces the client's text has at its ends taken off */
static Span trimmed(const Said *s, bool lead)
{
  const size_t from = lead ? qchat_space_lead(s->branch.p, s->branch.n) : 0;
  return (Span){s->text.p + from, s->text.n - from - qchat_space_trail(s->branch.p + from, s->branch.n - from)};
}

static bool call_args(JsonBuf *b, const Json *args, const char *fn, char *err)
{
  if (args && args->type == JSON_STRING && !qchat_trim((Span){args->s, args->len}).n)
    return true;
  if (args && args->type != JSON_OBJECT && args->type != JSON_NULL)
    return osmos_fail(err, "Tool call arguments for function \"%s\" must be an object.", fn);
  for (size_t i = 0; args && i < args->n; i++)
  {
    const Json *v = args->item[i];
    if (!qchat_name_ok(args->key[i], args->klen[i]))
      return osmos_fail(err, "a tool call's argument name holds a newline or '<' (the format's own markup)");
    json_puts(b, "<parameter="), json_put(b, args->key[i], args->klen[i]), json_puts(b, ">\n");
    if (v->type == JSON_OBJECT || v->type == JSON_ARRAY)
      json_dump(b, v);
    else if (!py_str(b, v, err))
      return false;
    json_puts(b, "\n</parameter>\n");
  }
  return true;
}

static bool assistant(JsonBuf *b, const Json *m, const Json *bm, char *err)
{
  Said c = {0}, r = {0};
  const Json *reasoning = json_get(m, "reasoning_content"), *calls = json_get(m, "tool_calls");
  bool ok = said(m, bm, "content", &c, err);
  if (ok && reasoning && reasoning->type == JSON_STRING)
    ok = said(m, bm, "reasoning_content", &r, err);
  if (ok && calls && calls->type != JSON_ARRAY && calls->type != JSON_NULL)
    ok = osmos_fail(err, "tool_calls: a list of tool calls is needed");
  if (ok)
  {
    const Span why = trimmed(&r, true);
    json_puts(b, IM_START "assistant\n");
    if (why.n)
      json_puts(b, "<think>"), cspan_put(b, why), json_puts(b, "</think>"), cspan_put(b, trimmed(&c, true));
    else if (cspan_has(c.branch, "<think>") || cspan_has(c.branch, "</think>"))
      cspan_put(b, trimmed(&c, true));
    else
      json_puts(b, "<think></think>"), cspan_put(b, trimmed(&c, false));
    if (calls && calls->type == JSON_ARRAY && calls->n)
      ok = qchat_emit_calls(b, calls, "\n", "\n", false, call_args, err), json_puts(b, "\n");
    json_puts(b, QCHAT_EOS "\n");
  }
  free(c.own.p), free(c.branch_own.p), free(r.own.p), free(r.branch_own.p);
  return ok;
}

static bool plain(JsonBuf *b, const char *open, const Json *m, const char *close, char *err)
{
  JsonBuf own = {0};
  Span s;
  const bool ok = text_of(json_get(m, "content"), false, &own, &s, err);
  if (ok)
    json_puts(b, open), cspan_put(b, s), json_puts(b, close);
  free(own.p);
  return ok;
}

static bool is_tool(const Json *ms, size_t i) { return i < ms->n && is_jstr(chat_role_of(ms->item[i]), "tool"); }
static bool is_system(const Json *m) { return is_jstr(chat_role_of(m), "system") || is_jstr(chat_role_of(m), "developer"); }

static bool turn(JsonBuf *b, const Json *ms, const Json *branch, size_t i, size_t first, char *err)
{
  const Json *m = ms->item[i];
  if (is_jstr(chat_role_of(m), "assistant"))
    return assistant(b, m, branch->item[i], err);
  if (is_system(m))
    return plain(b, IM_START "system\n", m, QCHAT_EOS "\n", err);
  if (is_jstr(chat_role_of(m), "user"))
    return plain(b, IM_START "user\n", m, QCHAT_EOS "\n", err);
  if (!is_tool(ms, i))
    return osmos_fail(err, "a message's role: system, user, assistant or tool");
  if (i > first && !is_tool(ms, i - 1)) /* (a chat's first message has no turn before it: the template opens none) */
    json_puts(b, IM_START "tool\n");
  return plain(b, "<tool_response>\n", m, is_tool(ms, i + 1) ? "\n</tool_response>\n" : "\n</tool_response>\n" QCHAT_EOS "\n",
               err);
}

bool cchat_render_with(const Json *messages, const Json *branch, const Json *tools, ChatMode mode, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  if (!chat_validate_render(messages, branch, tools, false, NULL, out, err))
    return false;
  const size_t first = is_system(messages->item[0]);
  const size_t at = out->n;
  if (!(first ? plain(out, IM_START "system\n", messages->item[0], "", err) : (json_puts(out, IM_START "system\n"), true)))
    return false;
  if (tools && tools->type == JSON_ARRAY && tools->n)
  {
    if (out->n > at + strlen(IM_START "system\n"))
      json_puts(out, "\n\n");
    json_puts(out, qchat_tools_head);
    for (size_t i = 0; i < tools->n; i++)
      if (!definition(out, chat_fn_of(tools->item[i]), err))
        return false;
    json_puts(out, qchat_tools_tail);
  }
  json_puts(out, QCHAT_EOS "\n");
  for (size_t i = first; i < messages->n; i++)
    if (!turn(out, messages, branch ? branch : messages, i, first, err))
      return false;
  json_puts(out, mode == CHAT_THINKING ? IM_START "assistant\n<think>" : IM_START "assistant\n<think></think>");
  return !out->oom || osmos_fail(err, "out of memory");
}

bool cchat_render(const Json *messages, const Json *tools, ChatMode mode, JsonBuf *out, char err[OSMOS_ERR])
{
  return cchat_render_with(messages, messages, tools, mode, out, err);
}
