#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "chat_impl.h"

/* encoding.py's TOOLS_TEMPLATE, its tokens and tag names in place */
static const char kToolsHead[] =
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing "
    "a \"" CHAT_CALLS_OPEN "\" block like the following:\n\n" CHAT_CALLS_OPEN "\n" CHAT_INVOKE_OPEN
    " name=\"$TOOL_NAME\">\n" CHAT_PARAM_OPEN " name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE"
    CHAT_PARAM_CLOSE "\n...\n" CHAT_INVOKE_CLOSE ">\n" CHAT_INVOKE_OPEN " name=\"$TOOL_NAME2\">\n...\n"
    CHAT_INVOKE_CLOSE ">\n" CHAT_CALLS_CLOSE "\n\nString parameters should be specified as is and set "
    "`string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and "
    "set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by " CHAT_THINK "), you MUST output your "
    "complete reasoning inside " CHAT_THINK "..." CHAT_THINK_END " BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after " CHAT_THINK_END " with tool calls or final response.\n\n### Available Tool "
    "Schemas\n\n";
static const char kToolsTail[] =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

/* DSML attribute value: non-empty, no control chars (< 0x20, incl. NUL/CR/LF), '"', '<' or '>' */
static bool dsml_attr_ok(const char *s, size_t n)
{
  return chat_name_clean(s, n) && !memchr(s, '"', n);
}

bool chat_tool_name(const char *name, size_t nlen, const char *ns, size_t nslen, JsonBuf *out, char *err)
{
  if (!name || !nlen || !dsml_attr_ok(name, nlen))
    return chat_fail(err, "a tool", "no name, or its name holds control chars, '\"', '<' or '>'");
  if (ns && nslen && !dsml_attr_ok(ns, nslen))
    return chat_fail(err, "a tool", "invalid characters in its namespace");
  if (ns && !nslen)
    ns = NULL;
  const char *sep = memmem(name, nlen, "::", 2);
  if (sep)
  {
    const size_t plen = (size_t)(sep - name), rlen = nlen - plen - 2;
    if (!plen || !rlen)
      return chat_fail(err, "a tool", "empty tool namespace or name around '::'");
    if (ns && (nslen != plen || memcmp(ns, name, plen)))
      return chat_fail(err, name, "conflicting tool namespaces");
    if (memmem(sep + 2, rlen, "::", 2))
      return chat_fail(err, name, "a tool name with '::' in it");
    json_put(out, name, plen), json_puts(out, "::"), json_put(out, sep + 2, rlen);
    return true;
  }
  if (ns && memmem(ns, nslen, "::", 2))
    return chat_fail(err, ns, "a tool namespace with '::' in it");
  if (ns)
    json_put(out, ns, nslen), json_puts(out, "::");
  json_put(out, name, nlen);
  return true;
}

/* one function as tools_from_openai_format leaves it, to_json: its keys in order, "name" qualified, "namespace"
   gone, a namespace object's description before its own (appended last if it had none) */
static bool function(JsonBuf *b, const Json *tool, char *err)
{
  const Json *fn = json_get(tool, "function");
  if (!fn || fn->type != JSON_OBJECT)
    return chat_fail(err, "a tool", "no function object");
  const Json *ns = json_get(tool, "namespace");
  if (!ns || ns->type == JSON_NULL)
    ns = json_get(fn, "namespace");
  const Json *ns_name = !ns                       ? NULL
                        : ns->type == JSON_STRING ? ns
                        : ns->type == JSON_OBJECT ? json_get(ns, "name")
                                                  : NULL;
  if (ns_name && (ns_name->type != JSON_STRING || !ns_name->len))
    ns_name = NULL;
  const Json *ns_desc = ns && ns->type == JSON_OBJECT ? json_get(ns, "description") : NULL;
  if (ns_desc && (ns_desc->type != JSON_STRING || !ns_desc->len))
    ns_desc = NULL;
  const Json *fn_name = json_get(fn, "name");
  JsonBuf q = {0};
  if (!fn_name || fn_name->type != JSON_STRING ||
      !chat_tool_name(fn_name->s, fn_name->len, ns_name ? ns_name->s : NULL, ns_name ? ns_name->len : 0, &q, err))
    return free(q.p), (!err || !err[0]) ? chat_fail(err, "a tool", "no name") : false;
  if (q.oom)
    return free(q.p), chat_fail(err, "a tool", "out of memory");
  json_puts(b, "{");
  bool first = true, had_desc = false, oom = false;
  for (size_t i = 0; i < fn->n; i++)
  {
    const char *k = fn->key[i];
    if (fn->klen[i] == 9 && !memcmp(k, "namespace", 9))
      continue;
    json_puts(b, first ? "" : ", "), first = false;
    json_dump_string(b, k, fn->klen[i]), json_puts(b, ": ");
    if (fn->klen[i] == 4 && !memcmp(k, "name", 4))
      json_dump_string(b, q.p, q.n);
    else if (fn->klen[i] == 11 && !memcmp(k, "description", 11) && ns_desc)
    {
      JsonBuf d = {0};
      json_put(&d, ns_desc->s, ns_desc->len), json_puts(&d, "\n");
      if (fn->item[i]->type == JSON_STRING)
        json_put(&d, fn->item[i]->s, fn->item[i]->len);
      oom |= d.oom;
      json_dump_string(b, d.p ? d.p : "", d.n), free(d.p), had_desc = true;
    }
    else
      json_dump(b, fn->item[i]);
  }
  if (ns_desc && !had_desc)
  {
    JsonBuf d = {0};
    json_put(&d, ns_desc->s, ns_desc->len), json_puts(&d, "\n");
    oom |= d.oom;
    json_puts(b, first ? "" : ", "), json_puts(b, "\"description\": "), json_dump_string(b, d.p ? d.p : "", d.n),
        free(d.p);
  }
  json_puts(b, "}");
  free(q.p);
  return !oom || chat_fail(err, "a tool", "out of memory");
}

bool chat_tools(JsonBuf *b, const Json *tools, char *err)
{
  if (tools->type != JSON_ARRAY)
    return chat_fail(err, "tools", "not a list");
  json_puts(b, kToolsHead);
  for (size_t i = 0; i < tools->n; i++)
  {
    if (i)
      json_puts(b, "\n");
    if (!function(b, tools->item[i], err))
      return false;
  }
  json_puts(b, kToolsTail);
  return true;
}

/* a call's arguments as encode_arguments_to_dsml takes them: an object, or a JSON string of one (read twice, for a
   double-encoded one), else {"arguments": as given}; bounded to CHAT_ARGS_BUDGET (chat_common.h), failing closed on
   budget/OOM or DSML markup in parameter names */
static bool arguments(JsonBuf *b, const Json *args, char *err)
{
  Json *own = NULL;
  const Json *a = args;
  char jerr[OSMOS_ERR] = "";
  for (int i = 0; i < 2 && a && a->type == JSON_STRING; i++)
  {
    jerr[0] = 0;
    Json *next = json_parse_within(a->s, a->len, CHAT_ARGS_BUDGET, NULL, jerr);
    if (!next)
    {
      if (strstr(jerr, "memory budget") || strstr(jerr, "out of memory"))
        return json_free(own), chat_fail(err, "a tool call", jerr);
      break;
    }
    json_free(own);
    a = own = next;
  }
  const bool obj = a && a->type == JSON_OBJECT;
  const size_t n = obj ? a->n : 1;
  for (size_t i = 0; i < n; i++)
  {
    const Json *v = obj ? a->item[i] : args;
    if (obj && !dsml_attr_ok(a->key[i], a->klen[i]))
      return json_free(own), chat_fail(err, "a tool call", "a parameter name holds control chars, '\"', '<' or '>'");
    if (i)
      json_puts(b, "\n");
    json_puts(b, CHAT_PARAM_OPEN " name=\"");
    if (obj)
      json_put(b, a->key[i], a->klen[i]);
    else
      json_puts(b, "arguments");
    json_puts(b, v->type == JSON_STRING ? "\" string=\"true\">" : "\" string=\"false\">");
    if (v->type == JSON_STRING)
      json_put(b, v->s, v->len);
    else
      json_dump(b, v);
    json_puts(b, CHAT_PARAM_CLOSE);
  }
  json_free(own);
  return true;
}

bool chat_calls(JsonBuf *b, const Json *calls, char *err)
{
  if (calls->type != JSON_ARRAY)
    return chat_fail(err, "tool_calls", "not a list");
  json_puts(b, "\n\n" CHAT_CALLS_OPEN "\n");
  for (size_t i = 0; i < calls->n; i++)
  {
    const Json *c = calls->item[i], *fn = json_get(c, "function"), *args = json_get(fn, "arguments");
    const Json *ns = json_get(c, "namespace");
    if (!ns || ns->type != JSON_STRING || !ns->len)
      ns = json_get(fn, "namespace");
    if (ns && (ns->type != JSON_STRING || !ns->len))
      ns = NULL;
    const Json *fn_name = json_get(fn, "name");
    if (!fn || !args)
      return chat_fail(err, "a tool call", "no function or no arguments");
    if (i)
      json_puts(b, "\n");
    json_puts(b, CHAT_INVOKE_OPEN " name=\"");
    if (!fn_name || fn_name->type != JSON_STRING ||
        !chat_tool_name(fn_name->s, fn_name->len, ns ? ns->s : NULL, ns ? ns->len : 0, b, err))
      return (!err || !err[0]) ? chat_fail(err, "a tool call", "no name") : false;
    json_puts(b, "\">\n");
    if (!arguments(b, args, err))
      return false;
    json_puts(b, "\n" CHAT_INVOKE_CLOSE ">");
  }
  json_puts(b, "\n" CHAT_CALLS_CLOSE);
  return true;
}
