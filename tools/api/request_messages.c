#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "request.h"
#include "osmos/err.h"
#include "api.h"

/* the messages as Qwen's and Inkling's templates take them: `reasoning` as reasoning_content, a tool call's arguments
   given as a JSON string parsed into the object the templates need (as llama.cpp's server does; Inkling's template
   asks it: "canonicalize upstream"). constructed directly as an owned Json tree (no serialize+reparse round-trip),
   strictly budgeted within API_TREE_MAX */

static bool spend(size_t *rem, size_t n, bool *budget_hit)
{
  if (n > *rem)
  {
    if (budget_hit)
      *budget_hit = true;
    return false;
  }
  *rem -= n;
  return true;
}

char *json_dup_key(const char *s, size_t len, size_t *rem, bool *budget_hit)
{
  if (!spend(rem, len + 1, budget_hit))
    return NULL;
  char *p = malloc(len + 1);
  if (!p)
    return NULL;
  memcpy(p, s, len);
  p[len] = 0;
  return p;
}

Json *json_new_string(const char *s, size_t len, size_t *rem, bool *budget_hit)
{
  if (!spend(rem, sizeof(Json) + len + 1, budget_hit))
    return NULL;
  Json *j = calloc(1, sizeof *j);
  char *p = j ? malloc(len + 1) : NULL;
  if (!j || !p)
    return free(j), free(p), NULL;
  j->type = JSON_STRING, j->s = p, j->len = len;
  if (len)
    memcpy(p, s, len);
  p[len] = 0;
  return j;
}

Json *json_new_container(JsonType type, size_t n, size_t *rem, bool *budget_hit)
{
  const size_t each = sizeof(Json *) + (type == JSON_OBJECT ? sizeof(char *) + sizeof(size_t) : 0);
  if (n && each > SIZE_MAX / n)
    return (budget_hit ? (*budget_hit = true) : false), NULL;
  if (!spend(rem, sizeof(Json) + n * each, budget_hit))
    return NULL;
  Json *j = calloc(1, sizeof *j);
  if (!j)
    return NULL;
  j->type = type;
  if (!n)
    return j;
  j->item = calloc(n, sizeof *j->item);
  if (type == JSON_OBJECT)
    j->key = calloc(n, sizeof *j->key), j->klen = calloc(n, sizeof *j->klen);
  if (!j->item || (type == JSON_OBJECT && (!j->key || !j->klen)))
    return json_free(j), NULL;
  return j;
}

Json *json_clone_within(const Json *j, size_t *rem, bool *budget_hit)
{
  if (!j)
    return NULL;
  if (j->type == JSON_ARRAY || j->type == JSON_OBJECT)
  {
    Json *c = json_new_container(j->type, j->n, rem, budget_hit);
    if (!c)
      return NULL;
    for (size_t i = 0; i < j->n; i++)
    {
      if (j->type == JSON_OBJECT)
      {
        c->key[i] = json_dup_key(j->key[i], j->klen[i], rem, budget_hit);
        c->klen[i] = j->klen[i];
        if (!c->key[i])
          return json_free(c), NULL;
      }
      c->item[i] = json_clone_within(j->item[i], rem, budget_hit);
      if (!c->item[i])
      {
        if (j->type == JSON_OBJECT)
          free(c->key[i]), c->key[i] = NULL;
        return json_free(c), NULL;
      }
      c->n = i + 1;
    }
    return c;
  }
  const size_t need = sizeof(Json) + (j->s ? j->len + 1 : 0);
  if (!spend(rem, need, budget_hit))
    return NULL;
  Json *c = calloc(1, sizeof *c);
  if (!c)
    return NULL;
  *c = (Json){.type = j->type, .len = j->len, .f = j->f};
  if (j->s)
  {
    c->s = malloc(j->len + 1);
    if (!c->s)
      return free(c), NULL;
    memcpy(c->s, j->s, j->len + 1);
  }
  return c;
}

static bool blank(const Json *s)
{
  for (size_t i = 0; i < s->len; i++)
  {
    const char c = s->s[i];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n')
      return false;
  }
  return true;
}

/* a call's arguments: an object, or a JSON string of one parsed (a blank string as an empty object {}) */
static Json *clone_arguments(const Json *a, size_t *rem, bool *budget_hit, char *err)
{
  if (a->type != JSON_STRING)
    return json_clone_within(a, rem, budget_hit);
  if (blank(a))
    return json_new_container(JSON_OBJECT, 0, rem, budget_hit);
  char jerr[OSMOS_ERR] = "";
  size_t used = 0;
  Json *o = json_parse_within(a->s, a->len, *rem, &used, jerr);
  if (!o)
    return osmos_fail(err, "tool_calls: a call's arguments: %s", jerr), NULL;
  *rem = used <= *rem ? *rem - used : 0;
  if (o->type != JSON_OBJECT)
    return json_free(o), osmos_fail(err, "tool_calls: a call's arguments are not a JSON object"), NULL;
  return o;
}

typedef Json *(*Transform)(const Json *v, size_t *rem, bool *budget_hit, char *err);

/* clone object o, replacing field `key` via fn */
static Json *clone_object_key(const Json *o, const char *key, Transform fn, size_t *rem, bool *budget_hit, char *err)
{
  Json *c = json_new_container(JSON_OBJECT, o->n, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t i = 0; i < o->n; i++)
  {
    c->key[i] = json_dup_key(o->key[i], o->klen[i], rem, budget_hit);
    c->klen[i] = o->klen[i];
    if (!c->key[i])
      return json_free(c), NULL;
    c->item[i] = json_eq(o->key[i], o->klen[i], key) ? fn(o->item[i], rem, budget_hit, err)
                                                      : json_clone_within(o->item[i], rem, budget_hit);
    if (!c->item[i])
      return free(c->key[i]), c->key[i] = NULL, json_free(c), NULL;
    c->n = i + 1;
  }
  return c;
}

static Json *clone_function(const Json *f, size_t *rem, bool *budget_hit, char *err)
{
  return f->type != JSON_OBJECT ? json_clone_within(f, rem, budget_hit)
                                : clone_object_key(f, "arguments", clone_arguments, rem, budget_hit, err);
}

static Json *clone_one_call(const Json *c, size_t *rem, bool *budget_hit, char *err)
{
  if (c->type != JSON_OBJECT)
    return json_clone_within(c, rem, budget_hit);
  return json_get(c, "function") ? clone_object_key(c, "function", clone_function, rem, budget_hit, err)
                                 : clone_object_key(c, "arguments", clone_arguments, rem, budget_hit, err);
}

static Json *clone_calls(const Json *list, size_t *rem, bool *budget_hit, char *err)
{
  if (list->type != JSON_ARRAY)
    return json_clone_within(list, rem, budget_hit);
  Json *arr = json_new_container(JSON_ARRAY, list->n, rem, budget_hit);
  if (!arr)
    return NULL;
  for (size_t i = 0; i < list->n; i++)
  {
    arr->item[i] = clone_one_call(list->item[i], rem, budget_hit, err);
    if (!arr->item[i])
      return json_free(arr), NULL;
    arr->n = i + 1;
  }
  return arr;
}

/* a message cloned: role "developer" as "system", `reasoning` as reasoning_content (unless a non-null, non-empty
   reasoning_content is given too), its calls' arguments objects */
static Json *clone_message(const Json *m, size_t *rem, bool *budget_hit, char *err)
{
  const Json *rc = json_get(m, "reasoning_content");
  const bool has_rc = rc && rc->type != JSON_NULL && !(rc->type == JSON_STRING && !rc->len);
  const bool drop_rc = !has_rc && rc && json_get(m, "reasoning") != NULL;
  size_t count = 0;
  for (size_t i = 0; i < m->n; i++)
  {
    const bool reasoning = json_eq(m->key[i], m->klen[i], "reasoning");
    if ((reasoning && has_rc) || (drop_rc && json_eq(m->key[i], m->klen[i], "reasoning_content")))
      continue;
    count++;
  }
  Json *c = json_new_container(JSON_OBJECT, count, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t i = 0; i < m->n; i++)
  {
    const bool reasoning = json_eq(m->key[i], m->klen[i], "reasoning");
    if ((reasoning && has_rc) || (drop_rc && json_eq(m->key[i], m->klen[i], "reasoning_content")))
      continue;
    const size_t at = c->n;
    const char *k = reasoning ? "reasoning_content" : m->key[i];
    const size_t kl = reasoning ? 17 : m->klen[i];
    c->key[at] = json_dup_key(k, kl, rem, budget_hit);
    c->klen[at] = kl;
    if (!c->key[at])
      return json_free(c), NULL;
    if (json_eq(m->key[i], m->klen[i], "role") && m->item[i]->type == JSON_STRING &&
        json_eq(m->item[i]->s, m->item[i]->len, "developer"))
      c->item[at] = json_new_string("system", 6, rem, budget_hit);
    else if (json_eq(m->key[i], m->klen[i], "tool_calls"))
      c->item[at] = clone_calls(m->item[i], rem, budget_hit, err);
    else
      c->item[at] = json_clone_within(m->item[i], rem, budget_hit);
    if (!c->item[at])
      return free(c->key[at]), c->key[at] = NULL, json_free(c), NULL;
    c->n = at + 1;
  }
  return c;
}

bool request_messages(const Json *msgs, Json **out, char err[OSMOS_ERR])
{
  size_t rem = API_TREE_MAX;
  bool budget_hit = false;
  Json *arr = json_new_container(JSON_ARRAY, msgs->n, &rem, &budget_hit);
  if (!arr)
    return *out = NULL, osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
  for (size_t i = 0; i < msgs->n; i++)
  {
    arr->item[i] = clone_message(msgs->item[i], &rem, &budget_hit, err);
    if (!arr->item[i])
    {
      json_free(arr), *out = NULL;
      return err[0] ? false : osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
    }
    arr->n = i + 1;
  }
  *out = arr;
  return true;
}
