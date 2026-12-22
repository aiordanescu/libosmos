/* Qwen's chat template's shared pieces (osmos/text/chat_qwen.h): chat_qwen.c / chat_qwen4.c render,
   chat_qwen_parse.c parses */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "chat_common.h"
#include "chat_parse_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"

/* s with what Python's str.strip takes off each end (str.isspace's code points: the template's `trim`) */
Span qchat_trim(Span s);

/* a call's function name or parameter key as the format can hold it: not empty, no NUL/CR/LF/'<'/'>' - the parse's
   rule, and the render's (a client's "f<|im_end|" and the template's '>' after it would make a special token) */
static inline bool qchat_name_ok(const char *p, size_t n)
{
  return n && !memchr(p, '\0', n) && !memchr(p, '\n', n) && !memchr(p, '\r', n) && !memchr(p, '<', n) &&
         !memchr(p, '>', n);
}

/* render a JSON object's keys/values as <parameter=key>\nvalue\n</parameter>\n (shared by Qwen3.8, Qwen4, LFM3) */
static inline bool qchat_emit_params(JsonBuf *b, const Json *obj, char *err)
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

/* shared <tool_call><function=...> loop across Qwen3.8, Qwen4, and LFM3 */
static inline bool qchat_emit_calls(JsonBuf *b, const Json *list, const char *first_sep, const char *next_sep,
                                    bool unwrap_obj_only,
                                    bool (*emit_args)(JsonBuf *, const Json *, const char *, char *), char *err)
{
  for (size_t k = 0; k < list->n; k++)
  {
    const Json *tc = list->item[k];
    if (!tc || tc->type != JSON_OBJECT)
      return osmos_fail(err, "Tool call must be an object.");
    tc = unwrap_obj_only ? chat_fn_obj(tc) : chat_fn_of(tc);
    const Json *name = json_get(tc, "name");
    if (!name || name->type != JSON_STRING)
      return osmos_fail(err, "Tool call is missing a function name.");
    if (!qchat_name_ok(name->s, name->len))
      return osmos_fail(err, "a tool call's function name holds a newline or '<' (the format's own markup)");
    json_puts(b, k ? next_sep : first_sep);
    json_puts(b, "<tool_call>\n<function="), json_put(b, name->s, name->len), json_puts(b, ">\n");
    if (!emit_args(b, json_get(tc, "arguments"), name->s, err))
      return false;
    json_puts(b, "</function>\n</tool_call>");
  }
  return true;
}

/* single-pass Qwen/Qwen4/LFM3 completion parser parameterized by optional alternate EOS and dialect refused table */
bool qchat_parse_with_refused(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                              const char *eos2, const char *const *refused, JsonBuf *out, char err[OSMOS_ERR]);
void qchat_loose_with_refused(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                              const char *eos2, const char *const *refused, JsonBuf *out);

/* the tools' block before its definitions and after them (Qwen's, and Cascade 3's) */
extern const char qchat_tools_head[], qchat_tools_tail[];
