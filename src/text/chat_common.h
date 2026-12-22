/* shared chat-template helpers and limits across all 9 templates / 8 families in src/text/ */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/text/json.h"

/* memory budget for parsing nested JSON inside tool-call arguments (matches osmos-api's default API_TREE_MAX) */
#define CHAT_ARGS_BUDGET (34u << 20)

/* length-safe exact JSON string match (prevents embedded NUL truncation via strcmp) */
static inline bool is_jstr(const Json *v, const char *lit)
{
  const size_t n = strlen(lit);
  return v && v->type == JSON_STRING && v->len == n && memcmp(v->s, lit, n) == 0;
}

static inline bool chat_is(const char *s, const char *lit) { return s && !strcmp(s, lit); }
static inline const Json *chat_role_of(const Json *m) { return json_get(m, "role"); }

/* unwrap tool/call {"function": ...} if present (passing non-object function through for caller validation) */
static inline const Json *chat_fn_of(const Json *t)
{
  const Json *f = (t && t->type == JSON_OBJECT) ? json_get(t, "function") : NULL;
  return f ? f : t;
}

/* unwrap tool/call {"function": {...}} only when function is an object, else return t */
static inline const Json *chat_fn_obj(const Json *t)
{
  const Json *f = (t && t->type == JSON_OBJECT) ? json_get(t, "function") : NULL;
  return f && f->type == JSON_OBJECT ? f : t;
}

/* non-empty header/call/role name without control chars (< 0x20, including NUL/CR/LF) or '<' / '>' */
static inline bool chat_name_clean(const char *p, size_t n)
{
  if (!p || !n)
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)p[i];
    if (c < 0x20u || c == '<' || c == '>')
      return false;
  }
  return true;
}

static inline bool chat_role_ok(const Json *v)
{
  return v && v->type == JSON_STRING && chat_name_clean(v->s, v->len);
}

/* shared render-entry validation preamble across all chat templates */
static inline bool chat_validate_render(const Json *messages, const Json *branch, const Json *tools, bool allow_empty,
                                        const char *empty_msg, JsonBuf *out, char err[OSMOS_ERR])
{
  if (!out)
    return osmos_fail(err, "no output");
  if (!messages || messages->type != JSON_ARRAY || (!allow_empty && !messages->n))
    return osmos_fail(err, "%s", empty_msg ? empty_msg : "No messages provided.");
  if (branch && (branch->type != JSON_ARRAY || branch->n != messages->n))
    return osmos_fail(err, "branch: messages of another length");
  for (size_t i = 0; i < messages->n; i++)
    if (!messages->item[i] || messages->item[i]->type != JSON_OBJECT ||
        (branch && (!branch->item[i] || branch->item[i]->type != JSON_OBJECT)))
      return osmos_fail(err, "messages: each an object");
  if (tools && tools->type != JSON_ARRAY && tools->type != JSON_NULL)
    return osmos_fail(err, "tools must be an array");
  return true;
}

/* dump JSON_OBJECT keys/values in original order, omitting any key listed in skip[0..n_skip-1] */
static inline void chat_dump_obj_except(JsonBuf *b, const Json *obj, const char *const *skip, size_t n_skip)
{
  json_puts(b, "{");
  bool first = true;
  for (size_t i = 0; i < obj->n; i++)
  {
    bool drop = false;
    for (size_t s = 0; !drop && s < n_skip; s++)
    {
      const size_t sl = strlen(skip[s]);
      drop = obj->klen[i] == sl && !memcmp(obj->key[i], skip[s], sl);
    }
    if (drop)
      continue;
    json_puts(b, first ? "" : ", "), first = false;
    json_dump_string(b, obj->key[i], obj->klen[i]), json_puts(b, ": "), json_dump(b, obj->item[i]);
  }
  json_puts(b, "}");
}
