#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_qwen_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen4.h"

/* Qwen4's chat encoder (osmos/text/chat_qwen4.h, encoding_qwen4.py):
   - always emits a leading system turn with "Reasoning effort is set to {xhigh|high|low|off}." (+ tools block if given)
   - user-supplied system/developer turns render separately and verbatim (allowed anywhere)
   - user turns render verbatim; tool turns render individually as <|im_start|>tool\n{content}\n<|im_end|>\n, with
     consecutive tool runs reordered by tool_call_id to match the preceding assistant's tool_calls[].id
   - assistant turns render tight: <|im_start|>assistant\n<think>{reasoning}</think>{content}{tool_calls}<|im_end|>\n
   - generation prompt: <|im_start|>assistant\n<think> (thinking on) or <|im_start|>assistant\n<think></think> (off) */

#define IM_START "<|im_start|>"

static const char kToolsHead[] =
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n";

static const char kToolsTail[] =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n"
    "<function={function-name}>\n"
    "<parameter={parameter-name}>\n"
    "{parameter-value}\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>";

static bool is(const char *s, const char *lit) { return s && !strcmp(s, lit); }
static const char *role_of(const Json *m) { return json_str(m, "role"); }
static void put(JsonBuf *b, Span s) { json_put(b, s.p, s.n); }

static bool effort_word(ChatMode mode, const char *effort, const char **word, char *err)
{
  const bool given = effort && effort[0];
  if (mode == CHAT_PLAIN)
  {
    if (given && !is(effort, "off") && !is(effort, "none"))
      return osmos_fail(err, "conflict thinking settings: thinking disabled with reasoning_effort %s", effort);
    *word = "off";
    return true;
  }
  const char *e = given ? effort : "high";
  if (!is(e, "xhigh") && !is(e, "high") && !is(e, "low"))
    return osmos_fail(err, "Unexpected reasoning effort %s. Supported types are xhigh, high (default), low, and off.", e);
  *word = e;
  return true;
}

static bool render_tools_block(JsonBuf *b, const Json *tools, char *err)
{
  json_puts(b, kToolsHead);
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (t->type != JSON_OBJECT)
      return osmos_fail(err, "tools: each tool must be an object");
    const Json *fn = json_get(t, "function");
    if (is(json_str(t, "type"), "function") && fn)
      json_dump(b, t);
    else if (fn)
      json_puts(b, "{\"type\": \"function\", \"function\": "), json_dump(b, fn), json_puts(b, "}");
    else
      json_puts(b, "{\"type\": \"function\", \"function\": "), json_dump(b, t), json_puts(b, "}");
    json_puts(b, "\n");
  }
  json_puts(b, kToolsTail);
  return true;
}

static bool content_to(const Json *c, bool system, JsonBuf *t, char *err)
{
  if (!c || c->type == JSON_NULL)
    return true;
  if (c->type == JSON_STRING)
    return json_put(t, c->s, c->len), true;
  if (c->type != JSON_ARRAY)
    return json_dump(t, c), true;
  for (size_t i = 0; i < c->n; i++)
  {
    const Json *it = c->item[i];
    if (it->type == JSON_STRING)
    {
      json_put(t, it->s, it->len);
      continue;
    }
    if (it->type != JSON_OBJECT)
      return osmos_fail(err, "Unexpected item type in content.");
    const char *type = json_str(it, "type");
    if (is(type, "image") || is(type, "image_url")) /* (by its type, as encoding_qwen4.py: any role's) */
    {
      json_puts(t, QCHAT_IMAGE);
      continue;
    }
    if (is(type, "video") || is(type, "video_url") || json_get(it, "video") || json_get(it, "video_url"))
      return osmos_fail(err, "%s",
                        system ? "System message cannot contain videos."
                               : "a video: osmos reads text only (no vision placeholder rendered)");
    if (is(type, "audio") || is(type, "audio_url") || json_get(it, "audio") || json_get(it, "audio_url"))
      return osmos_fail(err, "%s",
                        system ? "System message cannot contain audio."
                               : "an audio: osmos reads text only (no audio placeholder rendered)");
    if (!is(type, "text"))
      return osmos_fail(err, "Unexpected content part type.");
    const Json *text = json_get(it, "text");
    if (!text || text->type == JSON_NULL)
      continue;
    if (text->type != JSON_STRING)
      return osmos_fail(err, "a text part's text: a string is needed");
    json_put(t, text->s, text->len);
  }
  return true;
}

static void reasoning_to(const Json *r, JsonBuf *t)
{
  if (!r || r->type == JSON_NULL)
    return;
  if (r->type == JSON_STRING)
    return json_put(t, r->s, r->len);
  if (r->type != JSON_ARRAY)
    return json_dump(t, r);
  for (size_t i = 0; i < r->n; i++)
  {
    const Json *it = r->item[i];
    if (it->type == JSON_STRING)
      json_put(t, it->s, it->len);
    else if (it->type == JSON_OBJECT && (!json_get(it, "type") || json_get(it, "type")->type == JSON_NULL ||
                                         is(json_str(it, "type"), "text")))
    {
      const Json *text = json_get(it, "text");
      if (text && text->type == JSON_STRING)
        json_put(t, text->s, text->len);
    }
    else
      json_dump(t, it);
  }
}

static bool param_object(JsonBuf *b, const Json *obj, char *err)
{
  for (size_t i = 0; i < obj->n; i++)
  {
    if (!qchat_name_ok(obj->key[i], obj->klen[i]))
      return osmos_fail(err, "a tool call's argument name holds a newline or '<' (the format's own markup)");
    json_puts(b, "<parameter="), json_put(b, obj->key[i], obj->klen[i]), json_puts(b, ">\n");
    const Json *v = obj->item[i];
    if (v->type == JSON_STRING)
      json_put(b, v->s, v->len);
    else
      json_dump(b, v);
    json_puts(b, "\n</parameter>\n");
  }
  return true;
}

static bool call_args(JsonBuf *b, const Json *args, const char *fn_name, char *err)
{
  if (!args || args->type == JSON_NULL)
    return true;
  if (args->type == JSON_STRING)
  {
    if (!qchat_trim((Span){args->s, args->len}).n)
      return true;
    char jerr[OSMOS_ERR] = "";
    Json *parsed = json_parse(args->s, args->len, jerr);
    if (!parsed)
      return osmos_fail(err, "Tool call arguments for function \"%s\" are not valid JSON.", fn_name);
    const bool ok = parsed->type != JSON_STRING && call_args(b, parsed, fn_name, err);
    json_free(parsed);
    return ok || osmos_fail(err, "Tool call arguments for function \"%s\" must be an object or list of objects.", fn_name);
  }
  if (args->type == JSON_OBJECT)
    return param_object(b, args, err);
  if (args->type == JSON_ARRAY)
  {
    for (size_t i = 0; i < args->n; i++)
    {
      if (args->item[i]->type != JSON_OBJECT)
        return osmos_fail(err, "Tool call list argument element for function \"%s\" must be an object.", fn_name);
      if (!param_object(b, args->item[i], err))
        return false;
    }
    return true;
  }
  return osmos_fail(err, "Tool call arguments for function \"%s\" must be an object/mapping or a JSON string.", fn_name);
}

static bool calls(JsonBuf *b, const Json *list, char *err)
{
  for (size_t k = 0; k < list->n; k++)
  {
    const Json *tc = list->item[k];
    if (tc->type != JSON_OBJECT)
      return osmos_fail(err, "Tool call must be an object.");
    const Json *fn = json_get(tc, "function");
    if (fn && fn->type == JSON_OBJECT)
      tc = fn;
    const Json *name = json_get(tc, "name");
    if (!name || name->type != JSON_STRING)
      return osmos_fail(err, "Tool call is missing a function name.");
    if (!qchat_name_ok(name->s, name->len))
      return osmos_fail(err, "a tool call's function name holds a newline or '<' (the format's own markup)");
    json_puts(b, "<tool_call>\n<function="), json_put(b, name->s, name->len), json_puts(b, ">\n");
    if (!call_args(b, json_get(tc, "arguments"), name->s, err))
      return false;
    json_puts(b, "</function>\n</tool_call>");
  }
  return true;
}

/* Python str(id) for matching tool_call_id against assistant tool_calls[].id */
static void id_text(const Json *v, JsonBuf *b)
{
  b->n = 0;
  if (v->type == JSON_STRING || v->type == JSON_INT)
    json_put(b, v->s, v->len);
  else if (v->type == JSON_TRUE)
    json_puts(b, "True");
  else if (v->type == JSON_FALSE)
    json_puts(b, "False");
  else
    json_dump(b, v);
}

static size_t id_position(const Json *tool_calls, const Json *cid, JsonBuf *a, JsonBuf *b)
{
  if (!tool_calls || tool_calls->type != JSON_ARRAY || !cid || cid->type == JSON_NULL)
    return 0;
  id_text(cid, a);
  for (size_t p = 0; p < tool_calls->n; p++)
  {
    const Json *tc = tool_calls->item[p];
    const Json *id = tc && tc->type == JSON_OBJECT ? json_get(tc, "id") : NULL;
    if (!id || id->type == JSON_NULL)
      continue;
    id_text(id, b);
    if (a->n == b->n && (!a->n || !memcmp(a->p, b->p, a->n)))
      return p + 1; /* 1-based; duplicate ids keep their first occurrence */
  }
  return 0;
}

/* compute output message indices in `order` (size branch->n), reordering each consecutive run of `tool` messages
   whose every entry matches an id in the preceding assistant's tool_calls[] (encoding_qwen4.py:_reorder_tool_results) */
static bool reorder_tools(const Json *branch, size_t *order, char *err)
{
  const size_t n = branch->n;
  size_t *pos = calloc(n ? n : 1, sizeof *pos);
  if (!pos)
    return osmos_fail(err, "out of memory");
  JsonBuf a = {0}, b = {0};
  const Json *tcs = NULL;
  for (size_t i = 0; i < n; i++)
    order[i] = i;
  for (size_t i = 0; i < n;)
  {
    const char *role = role_of(branch->item[i]);
    if (is(role, "assistant"))
    {
      tcs = json_get(branch->item[i], "tool_calls");
      i++;
      continue;
    }
    if (!is(role, "tool"))
    {
      i++;
      continue;
    }
    const size_t start = i;
    bool unresolved = false;
    for (; i < n && is(role_of(branch->item[i]), "tool"); i++)
    {
      const Json *tm = branch->item[i];
      const Json *cid = json_get(tm, "tool_call_id");
      if (!cid)
        cid = json_get(tm, "id");
      const size_t p = id_position(tcs, cid, &a, &b);
      if (!p)
        unresolved = true;
      pos[i] = p;
    }
    if (!unresolved) /* stable insertion sort of order[start..i-1] by pos[] */
      for (size_t j = start + 1; j < i; j++)
      {
        const size_t idx = order[j], p = pos[idx];
        size_t k = j;
        while (k > start && pos[order[k - 1]] > p)
          order[k] = order[k - 1], k--;
        order[k] = idx;
      }
  }
  const bool oom = a.oom || b.oom;
  free(a.p), free(b.p), free(pos);
  return !oom || osmos_fail(err, "out of memory");
}

static bool render(const Json *ms, const Json *branch, const Json *tools, ChatMode mode, const char *effort,
                   bool preserve, JsonBuf *b, JsonBuf *buf, char *err)
{
  const char *eword = NULL;
  if (!effort_word(mode, effort, &eword, err))
    return false;
  for (size_t i = 0; i < ms->n; i++)
  {
    const char *role = role_of(branch->item[i]);
    if (!is(role, "system") && !is(role, "developer") && !is(role, "user") && !is(role, "assistant") && !is(role, "tool"))
      return osmos_fail(err, "Unexpected message role.");
  }
  size_t *order = malloc((ms->n ? ms->n : 1) * sizeof *order);
  if (!order)
    return osmos_fail(err, "out of memory");
  if (!reorder_tools(branch, order, err))
    return free(order), false;

  /* leading system turn: reasoning effort + optional tools block */
  json_puts(b, IM_START "system\nReasoning effort is set to "), json_puts(b, eword), json_puts(b, ".");
  if (tools)
  {
    json_puts(b, "\n\n");
    if (!render_tools_block(b, tools, err))
      return free(order), false;
  }
  json_puts(b, QCHAT_EOS "\n");

  /* with preserve_thinking=false, reasoning survives only on and after the last user turn */
  ptrdiff_t last_user = -1;
  if (!preserve)
    for (size_t i = 0; i < ms->n; i++)
      if (is(role_of(branch->item[order[i]]), "user"))
        last_user = (ptrdiff_t)i;

  JsonBuf rbuf = {0};
  bool ok = true;
  for (size_t i = 0; ok && i < ms->n; i++)
  {
    const Json *m = ms->item[order[i]];
    const char *role = role_of(branch->item[order[i]]);
    const bool is_sys = is(role, "system") || is(role, "developer");
    buf->n = 0;
    if (!content_to(json_get(m, "content"), is_sys, buf, err))
    {
      ok = false;
      break;
    }
    const Span raw = {buf->p ? buf->p : "", buf->n};
    if (is_sys)
      json_puts(b, IM_START "system\n"), put(b, raw), json_puts(b, QCHAT_EOS "\n");
    else if (is(role, "user"))
      json_puts(b, IM_START "user\n"), put(b, raw), json_puts(b, QCHAT_EOS "\n");
    else if (is(role, "tool"))
      json_puts(b, IM_START "tool\n"), put(b, raw), json_puts(b, "\n" QCHAT_EOS "\n");
    else /* assistant */
    {
      rbuf.n = 0;
      if (preserve || last_user < 0 || (ptrdiff_t)i >= last_user)
      {
        const Json *rc = json_get(m, "reasoning_content");
        if (!rc)
          rc = json_get(m, "reasoning");
        reasoning_to(rc, &rbuf);
      }
      const Span r = qchat_trim((Span){rbuf.p ? rbuf.p : "", rbuf.n});
      const Span c = qchat_trim(raw);
      json_puts(b, IM_START "assistant\n<think>"), put(b, r), json_puts(b, "</think>"), put(b, c);
      const Json *tc = json_get(m, "tool_calls");
      if (tc && tc->type == JSON_ARRAY && !calls(b, tc, err))
      {
        ok = false;
        break;
      }
      json_puts(b, QCHAT_EOS "\n");
    }
  }
  if (rbuf.oom)
    ok = osmos_fail(err, "out of memory");
  free(rbuf.p), free(order);
  if (ok)
    json_puts(b, mode == CHAT_THINKING ? IM_START "assistant\n<think>" : IM_START "assistant\n<think></think>");
  return ok;
}

bool q4chat_render(const Json *messages, const Json *tools, ChatMode mode, const char *effort, bool preserve,
                   JsonBuf *out, char err[OSMOS_ERR])
{
  return q4chat_render_with(messages, messages, tools, mode, effort, preserve, out, err);
}

bool q4chat_render_with(const Json *messages, const Json *branch, const Json *tools, ChatMode mode, const char *effort,
                        bool preserve, JsonBuf *out, char err[OSMOS_ERR])
{
  if (!branch || branch->type != JSON_ARRAY || !messages || messages->type != JSON_ARRAY || branch->n != messages->n)
    return osmos_fail(err, "a branch's messages not the messages' count");
  if (!messages->n)
    return osmos_fail(err, "No messages provided.");
  for (size_t i = 0; i < messages->n; i++)
    if (messages->item[i]->type != JSON_OBJECT || branch->item[i]->type != JSON_OBJECT)
      return osmos_fail(err, "messages: each an object");
  if (tools && tools->type != JSON_ARRAY && tools->type != JSON_NULL)
    return osmos_fail(err, "tools: a list of function tools");
  JsonBuf buf = {0};
  const bool ok = render(messages, branch, tools && tools->type == JSON_ARRAY && tools->n ? tools : NULL, mode, effort,
                         preserve, out, &buf, err);
  free(buf.p);
  if (ok && (out->oom || buf.oom))
    return osmos_fail(err, "out of memory");
  return ok;
}
