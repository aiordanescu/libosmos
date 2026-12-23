#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "osmos/err.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_qwen.h"

/* Inkling-2's template render (osmos/text/chat_ink2.h): direct-dumped tools block, indexed call-id lookup,
   shared O(N log N) json_sort_keys, and strict header-name sanitization against special-token injection */

static bool is_str(const Json *j) { return j && j->type == JSON_STRING; }
static bool is_obj(const Json *j) { return j && j->type == JSON_OBJECT; }
static void put_str(JsonBuf *b, const Json *s) { json_put(b, s->s, s->len); }

static const JsonStyle kCompact = {true, false}, kSorted = {true, true};

/* "Thinking effort level: " and the effort: a name (trimmed) the map's, else the value as Python's float() */
static bool effort_line(const Json *e, JsonBuf *out, char *err)
{
  static const struct
  {
    const char *name;
    double v;
  } map[] = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7}, {"high", 0.9}, {"xhigh", 0.99},
             {"max", 0.99}};
  double v = 0.9;
  if (e && e->type != JSON_NULL)
  {
    if (e->type == JSON_STRING)
    {
      const char *p = e->s + qchat_space_lead(e->s, e->len), *q = e->s + e->len;
      q -= q > p ? qchat_space_trail(p, (size_t)(q - p)) : 0;
      size_t i = 0;
      for (; i < sizeof map / sizeof *map; i++)
        if ((size_t)(q - p) == strlen(map[i].name) && !memcmp(p, map[i].name, (size_t)(q - p)))
          break;
      if (i == sizeof map / sizeof *map)
        return osmos_fail(err, "Unknown reasoning_effort: %.*s", (int)e->len, e->s);
      v = map[i].v;
    }
    else if (e->type == JSON_INT)
      v = strtod(e->s, NULL);
    else if (e->type == JSON_FLOAT)
      v = e->f;
    else if (e->type == JSON_TRUE || e->type == JSON_FALSE)
      v = e->type == JSON_TRUE;
    else
      return osmos_fail(err, "reasoning_effort: a name or a number");
  }
  if (!(v >= 0.0 && v <= 0.99))
    return osmos_fail(err, "reasoning_effort must be in [0.0, 0.99]");
  json_puts(out, "<|message_system|><|content_text|>Thinking effort level: ");
  if (v == 0.0)
    json_puts(out, "0");
  else
  {
    const Json f = {.type = JSON_FLOAT, .f = v};
    json_dump(out, &f);
  }
  json_puts(out, ICHAT_END);
  return true;
}

/* direct-dump tool declarations without allocating a temporary Json tree (keys already in code-point order) */
static bool tools_block(const Json *tools, const Json *btools, JsonBuf *out, char *err)
{
  if (tools->type != JSON_ARRAY)
    return osmos_fail(err, "tools: an array");
  const Json *bt = btools && btools->type == JSON_ARRAY && btools->n == tools->n ? btools : tools;
  static const Json empty_str = {.type = JSON_STRING, .s = "", .len = 0};
  static const Json empty_obj = {.type = JSON_OBJECT};
  static const Json function = {.type = JSON_STRING, .s = "function", .len = 8};
  json_puts(out, "<|message_system|>tool_declare<|content_xml|>[");
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *tool = tools->item[i], *btool = bt->item[i];
    if (!is_obj(tool))
      return osmos_fail(err, "a tool: an object");
    const Json *fn = chat_fn_of(tool);
    const Json *bfn = is_obj(btool) ? chat_fn_of(btool) : btool;
    if (!is_obj(fn))
      return osmos_fail(err, "a tool's function: an object");
    const Json *name = json_get(fn, "name");
    if (!name)
      return osmos_fail(err, "a tool's function without a name");
    const Json *d = json_get(fn, "description"), *p = json_get(fn, "parameters"), *t = json_get(tool, "type");
    const Json *bd = is_obj(bfn) ? json_get(bfn, "description") : NULL;
    const Json *bp = is_obj(bfn) ? json_get(bfn, "parameters") : NULL;
    const Json *bt_v = is_obj(btool) ? json_get(btool, "type") : NULL;
    json_puts(out, i ? ",{\"description\":" : "{\"description\":");
    json_dump_with_branch(out, json_truthy(d) ? d : &empty_str, json_truthy(bd) ? bd : &empty_str, kSorted);
    json_puts(out, ",\"name\":");
    json_dump_with_branch(out, name, is_obj(bfn) ? json_get(bfn, "name") : name, kSorted);
    json_puts(out, ",\"parameters\":");
    json_dump_with_branch(out, json_truthy(p) ? p : &empty_obj, json_truthy(bp) ? bp : &empty_obj, kSorted);
    json_puts(out, ",\"type\":");
    json_dump_with_branch(out, json_truthy(t) ? t : &function, json_truthy(bt_v) ? bt_v : &function, kSorted);
    json_puts(out, "}");
  }
  json_puts(out, "]" ICHAT_END);
  return true;
}

typedef struct CallRef
{
  const Json *id; /* branch id (for exact matching) */
  const Json *tc; /* message tool_call object (for name extraction & validation) */
  size_t ord;
} CallRef;

typedef struct CallIndex
{
  CallRef *v;
  size_t n;
  bool built;
} CallIndex;

static int cmp_id(const Json *a, const Json *b)
{
  const size_t n = a->len < b->len ? a->len : b->len;
  const int c = n ? memcmp(a->s, b->s, n) : 0;
  return c ? c : (a->len > b->len) - (a->len < b->len);
}

static int cmp_call_ref(const void *pa, const void *pb)
{
  const CallRef *a = pa, *b = pb;
  const int c = cmp_id(a->id, b->id);
  return c ? c : (a->ord > b->ord) - (a->ord < b->ord);
}

static bool build_call_index(const Json *messages, const Json *branch, CallIndex *idx, char *err)
{
  if (idx->built)
    return true;
  size_t total = 0;
  for (size_t i = 0; i < messages->n; i++)
  {
    const Json *prev = messages->item[i], *bprev = branch->item[i], *calls = json_get(prev, "tool_calls");
    if (!is_jstr(json_get(bprev, "role"), "assistant") || !json_truthy(calls))
      continue;
    if (calls->type != JSON_ARRAY)
      return osmos_fail(err, "tool_calls: an array");
    total += calls->n;
  }
  idx->built = true;
  if (!total)
    return true;
  idx->v = malloc(total * sizeof *idx->v);
  if (!idx->v)
    return osmos_fail(err, "out of memory");
  size_t ord = 0;
  for (size_t i = 0; i < messages->n; i++)
  {
    const Json *prev = messages->item[i], *bprev = branch->item[i];
    const Json *calls = json_get(prev, "tool_calls"), *bcalls = json_get(bprev, "tool_calls");
    if (!is_jstr(json_get(bprev, "role"), "assistant") || !json_truthy(calls))
      continue;
    const Json *id_calls = bcalls && bcalls->type == JSON_ARRAY && bcalls->n == calls->n ? bcalls : calls;
    for (size_t k = 0; k < calls->n; k++)
    {
      const Json *tc = calls->item[k], *btc = id_calls->item[k];
      const Json *tid = is_obj(btc) ? json_get(btc, "id") : NULL;
      if (is_str(tid))
        idx->v[idx->n++] = (CallRef){tid, tc, ord++};
    }
  }
  if (idx->n > 1)
    qsort(idx->v, idx->n, sizeof *idx->v, cmp_call_ref);
  return true;
}

/* a tool result's header name: the name of each call (of every assistant's) whose id is its tool_call_id */
static bool result_names(const Json *messages, const Json *branch, CallIndex *idx, const Json *id, JsonBuf *head,
                         char *err)
{
  if (!is_str(id))
    return osmos_fail(err, "a tool message's tool_call_id: a string");
  if (!build_call_index(messages, branch, idx, err))
    return false;
  /* lower_bound for id in idx->v */
  size_t lo = 0, hi = idx->n;
  while (lo < hi)
  {
    const size_t mid = lo + (hi - lo) / 2;
    if (cmp_id(idx->v[mid].id, id) < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  for (size_t k = lo; k < idx->n && cmp_id(idx->v[k].id, id) == 0; k++)
  {
    const Json *tc = idx->v[k].tc, *fn = is_obj(tc) ? json_get(tc, "function") : NULL;
    if (!fn)
      return osmos_fail(err, "a tool call without its function");
    const Json *name = is_obj(fn) ? json_get(fn, "name") : NULL;
    if (name && !is_str(name))
      return osmos_fail(err, "a tool call's name: a string");
    if (name)
    {
      if (!chat_name_clean(name->s, name->len))
        return osmos_fail(err, "a tool call's name empty or holding control chars or '<'/'>'");
      put_str(head, name);
    }
  }
  return true;
}

static void block(JsonBuf *out, const JsonBuf *head, const char *kind, const char *body, size_t n)
{
  json_put(out, head->p, head->n), json_puts(out, kind), json_put(out, body, n), json_puts(out, ICHAT_END);
}

static bool parts(const Json *content, const char *role, const JsonBuf *head, JsonBuf *out, char *err)
{
  if (content->type != JSON_ARRAY)
    return osmos_fail(err, "%s", content->type == JSON_OBJECT ? "content an object: a string or a list of parts"
                                                              : "content: a string or a list of parts");
  for (size_t i = 0; i < content->n; i++)
  {
    const Json *part = content->item[i];
    if (is_str(part))
    {
      block(out, head, ICHAT_TEXT, part->s, part->len);
      continue;
    }
    if (!is_obj(part))
      return osmos_fail(err, "a content part: a string or an object");
    const Json *type = json_get(part, "type");
    if (!type || is_jstr(type, "text") || is_jstr(type, "input_text"))
    {
      const Json *text = json_get(part, "text");
      if (is_str(text))
        block(out, head, ICHAT_TEXT, text->s, text->len);
      else
        block(out, head, ICHAT_TEXT, "", 0);
    }
    else if (is_jstr(type, "image") || is_jstr(type, "input_image") || is_jstr(type, "image_url"))
      return osmos_fail(err, "%s", strcmp(role, "user") && strcmp(role, "tool")
                                       ? "Image content is only supported for user and tool messages"
                                       : "an image part: this build reads text alone");
    else if (is_jstr(type, "audio") || is_jstr(type, "input_audio") || is_jstr(type, "audio_url"))
      return osmos_fail(err, "Inkling 2 does not accept audio input");
    else if (is_str(type))
      return osmos_fail(err, "Unsupported content part type: %.*s", (int)type->len, type->s);
    else
      return osmos_fail(err, "a content part's type: a string");
  }
  return true;
}

static bool calls_blocks(const Json *msg, const Json *calls, const Json *bcalls, JsonBuf *out, char *err)
{
  if (calls->type != JSON_ARRAY)
    return osmos_fail(err, "tool_calls: an array");
  const Json *mname = json_get(msg, "name");
  for (size_t i = 0; i < calls->n; i++)
  {
    const Json *tc = calls->item[i], *fn = is_obj(tc) ? json_get(tc, "function") : NULL;
    const Json *btc = bcalls && bcalls->type == JSON_ARRAY && i < bcalls->n ? bcalls->item[i] : tc;
    const Json *bfn = is_obj(btc) ? json_get(btc, "function") : NULL;
    const Json *name = is_obj(fn) ? json_get(fn, "name") : NULL;
    if (!is_str(name))
      return osmos_fail(err, "tool call function name must be a string");
    if (!chat_name_clean(name->s, name->len))
      return osmos_fail(err, "tool call function name must be non-empty without control chars or '<'/'>'");
    if (json_truthy(mname) && (!is_str(mname) || mname->len != name->len || memcmp(mname->s, name->s, name->len)))
      return osmos_fail(err, "assistant name %.*s does not match its tool call %.*s",
                        is_str(mname) ? (int)mname->len : 0, is_str(mname) ? mname->s : "", (int)name->len, name->s);
    const Json *args = json_get(fn, "arguments"), *bargs = is_obj(bfn) ? json_get(bfn, "arguments") : NULL;
    static const Json none = {.type = JSON_OBJECT};
    if (!json_truthy(args))
      args = &none;
    if (is_str(args))
      return osmos_fail(err, "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream");
    if (!is_obj(args))
      return osmos_fail(err, "tool call arguments must be an object");
    json_puts(out, ICHAT_MODEL), put_str(out, name), json_puts(out, ICHAT_CALL "{\"name\":");
    json_dump_with(out, name, kSorted);
    json_puts(out, ",\"args\":{");
    if (args->n)
    {
      const Json *key_src = is_obj(bargs) && bargs->n == args->n ? bargs : args;
      size_t stack[64], *order = args->n <= 64 ? stack : malloc(args->n * sizeof *order);
      if (!order || !json_sort_keys(key_src, order))
      {
        if (order && order != stack)
          free(order);
        return osmos_fail(err, "out of memory");
      }
      for (size_t k = 0; k < args->n; k++)
      {
        if (k)
          json_puts(out, ",");
        json_dump_string(out, args->key[order[k]], args->klen[order[k]]);
        json_puts(out, ":");
        json_dump_with(out, args->item[order[k]], kCompact);
      }
      if (order != stack)
        free(order);
    }
    json_puts(out, "}}" ICHAT_END);
  }
  return true;
}

static bool message(const Json *messages, const Json *branch, CallIndex *idx, const Json *msg, const Json *bmsg,
                    const char *role, JsonBuf *out, char *err)
{
  static const char *const tokens[][2] = {{"user", "<|message_user|>"},
                                          {"assistant", ICHAT_MODEL},
                                          {"system", "<|message_system|>"},
                                          {"tool", "<|message_tool|>"}};
  JsonBuf head = {0};
  for (size_t i = 0; i < 4; i++)
    if (!strcmp(role, tokens[i][0]))
      json_puts(&head, tokens[i][1]);
  const bool assistant = !strcmp(role, "assistant");
  const Json *name = json_get(msg, "name"), *id = json_get(bmsg, "tool_call_id");
  if (!json_truthy(id))
    id = json_get(bmsg, "call_id");
  bool ok = true;
  if (!strcmp(role, "tool") && json_truthy(name))
    ok = is_str(name) && chat_name_clean(name->s, name->len)
             ? (put_str(&head, name), true)
             : osmos_fail(err, "a tool message's name: a non-empty string without control chars or '<'/'>'");
  else if (!strcmp(role, "tool") && json_truthy(id))
    ok = result_names(messages, branch, idx, id, &head, err);
  else if (assistant && json_truthy(name))
    ok = is_str(name) && chat_name_clean(name->s, name->len)
             ? (put_str(&head, name), true)
             : osmos_fail(err, "an assistant's name: a non-empty string without control chars or '<'/'>'");
  const Json *reasoning = json_get(msg, "reasoning_content"), *content = json_get(msg, "content");
  const Json *calls = json_get(msg, "tool_calls"), *bcalls = json_get(bmsg, "tool_calls");
  if (ok && assistant && calls && calls->type != JSON_NULL && calls->type != JSON_ARRAY)
    ok = osmos_fail(err, "tool_calls: an array");
  if (ok && assistant && json_truthy(reasoning))
  {
    if (is_str(reasoning))
      block(out, &head, ICHAT_THINKING, reasoning->s, reasoning->len);
    else
      ok = osmos_fail(err, "reasoning_content: a string");
  }
  if (ok && is_str(content) && (json_truthy(content) || !(assistant && (json_truthy(calls) || json_truthy(reasoning)))))
    block(out, &head, ICHAT_TEXT, content->s, content->len);
  else if (ok && !is_str(content) && json_truthy(content))
    ok = parts(content, role, &head, out, err);
  if (ok && assistant && json_truthy(calls))
    ok = calls_blocks(msg, calls, bcalls, out, err);
  if (ok && assistant)
    json_puts(out, ICHAT_EOS);
  free(head.p);
  return ok && (!head.oom || osmos_fail(err, "out of memory"));
}

bool ichat_render_with(const Json *messages, const Json *branch, const Json *tools, const Json *branch_tools,
                       const Json *effort, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!chat_validate_render(messages, branch, NULL, false,
                            "Cannot apply chat template to an empty conversation. Provide at least one message.", out,
                            err))
    return false;
  const Json *br = branch ? branch : messages;
  if (tools && json_truthy(tools) && !tools_block(tools, branch_tools, out, err))
    return false;
  CallIndex idx = {0};
  bool effort_done = false, ok = true;
  for (size_t i = 0; ok && i < messages->n; i++)
  {
    const Json *msg = messages->item[i], *bmsg = br->item[i];
    const Json *role = json_get(bmsg, "role");
    if (!is_jstr(role, "user") && !is_jstr(role, "assistant") && !is_jstr(role, "system") && !is_jstr(role, "tool"))
    {
      if (is_str(role))
        ok = osmos_fail(err, "Unknown message role: %.*s", (int)role->len, role->s);
      else
        ok = osmos_fail(err, "Unknown message role");
      break;
    }
    if (!effort_done && !is_jstr(role, "system"))
    {
      if (!effort_line(effort, out, err))
      {
        ok = false;
        break;
      }
      effort_done = true;
    }
    ok = message(messages, br, &idx, msg, bmsg, role->s, out, err);
  }
  free(idx.v);
  if (ok && !effort_done && !effort_line(effort, out, err))
    return false;
  return ok && (!out->oom || osmos_fail(err, "out of memory"));
}

bool ichat_render(const Json *messages, const Json *tools, const Json *effort, JsonBuf *out, char err[OSMOS_ERR])
{
  return ichat_render_with(messages, NULL, tools, NULL, effort, out, err);
}
