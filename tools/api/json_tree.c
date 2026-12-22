/* Budget-bounded generic Json tree builders, deep cloner, and shared message cloner (request.h) */
#include <stdlib.h>
#include <string.h>

#include "request.h"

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

bool json_obj_put(Json *o, const char *k, size_t kl, Json *v, size_t *rem, bool *budget_hit)
{
  if (!v)
    return false;
  const size_t at = o->n;
  o->key[at] = json_dup_key(k, kl, rem, budget_hit);
  if (!o->key[at])
    return json_free(v), false;
  o->klen[at] = kl, o->item[at] = v, o->n = at + 1;
  return true;
}

/* append one owned string entry to an already-constructed JSON_OBJECT (used by reply_message for call IDs) */
bool json_obj_append_str(Json *o, const char *k, size_t kl, const char *v, size_t vl)
{
  if (!o || o->type != JSON_OBJECT)
    return false;
  Json **item = realloc(o->item, (o->n + 1) * sizeof *item);
  if (item)
    o->item = item;
  char **key = realloc(o->key, (o->n + 1) * sizeof *key);
  if (key)
    o->key = key;
  size_t *klen = realloc(o->klen, (o->n + 1) * sizeof *klen);
  if (klen)
    o->klen = klen;
  if (!item || !key || !klen)
    return false;
  size_t rem = SIZE_MAX;
  Json *val = json_new_string(v, vl, &rem, NULL);
  return json_obj_put(o, k, kl, val, &rem, NULL);
}

void json_msg_reasoning_flags(const Json *m, bool *has_rc, bool *drop_rc)
{
  const Json *rc = json_get(m, "reasoning_content");
  *has_rc = rc && rc->type != JSON_NULL && !(rc->type == JSON_STRING && !rc->len);
  *drop_rc = !*has_rc && rc && json_get(m, "reasoning") != NULL;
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
      Json *child = json_clone_within(j->item[i], rem, budget_hit);
      if (j->type == JSON_OBJECT)
      {
        if (!json_obj_put(c, j->key[i], j->klen[i], child, rem, budget_hit))
          return json_free(c), NULL;
      }
      else
      {
        if (!child)
          return json_free(c), NULL;
        c->item[c->n++] = child;
      }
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

static bool skip_msg_key(const char *k, size_t kl, bool has_rc, bool drop_rc, const JsonMsgClone *opt)
{
  if (opt->ensure_role && json_eq(k, kl, "role"))
    return true;
  if ((has_rc && json_eq(k, kl, "reasoning")) || (drop_rc && json_eq(k, kl, "reasoning_content")))
    return true;
  if (opt->skip_tools && json_eq(k, kl, "tools"))
    return true;
  if (opt->skip_rf && json_eq(k, kl, "response_format"))
    return true;
  return false;
}

/* shared canonical message cloner (developer->system, reasoning->reasoning_content, optional tools/rf attach) */
Json *json_clone_message(const Json *m, const JsonMsgClone *opt, size_t *rem, bool *budget_hit, char *err)
{
  const bool take_tools = opt->attach_tools && *opt->attach_tools;
  const bool take_rf = opt->attach_rf && *opt->attach_rf;
  bool has_rc = false, drop_rc = false;
  json_msg_reasoning_flags(m, &has_rc, &drop_rc);
  size_t count = (opt->ensure_role ? 1u : 0u) + (take_tools ? 1u : 0u) + (take_rf ? 1u : 0u);
  for (size_t i = 0; i < m->n; i++)
    if (!skip_msg_key(m->key[i], m->klen[i], has_rc, drop_rc, opt))
      count++;
  Json *c = json_new_container(JSON_OBJECT, count, rem, budget_hit);
  if (!c)
    return NULL;
  if (opt->ensure_role)
  {
    const Json *rv = json_get(m, "role");
    Json *role_v = rv && rv->type == JSON_STRING && json_eq(rv->s, rv->len, "developer")
                       ? json_new_string("system", 6, rem, budget_hit)
                   : rv && rv->type == JSON_STRING ? json_new_string(rv->s, rv->len, rem, budget_hit)
                                                   : json_new_string("", 0, rem, budget_hit);
    if (!json_obj_put(c, "role", 4, role_v, rem, budget_hit))
      return json_free(c), NULL;
  }
  for (size_t i = 0; i < m->n; i++)
  {
    const char *mk = m->key[i];
    const size_t mkl = m->klen[i];
    if (skip_msg_key(mk, mkl, has_rc, drop_rc, opt))
      continue;
    const bool is_r = json_eq(mk, mkl, "reasoning");
    const char *k = is_r ? "reasoning_content" : mk;
    const size_t kl = is_r ? 17 : mkl;
    Json *val = NULL;
    if (!opt->ensure_role && json_eq(mk, mkl, "role") && m->item[i]->type == JSON_STRING &&
        json_eq(m->item[i]->s, m->item[i]->len, "developer"))
      val = json_new_string("system", 6, rem, budget_hit);
    else if (!opt->on_field || !opt->on_field(mk, mkl, m->item[i], &val, rem, budget_hit, err))
      val = json_clone_within(m->item[i], rem, budget_hit);
    if (!json_obj_put(c, k, kl, val, rem, budget_hit))
      return json_free(c), NULL;
  }
  if (take_tools)
  {
    Json *t = *opt->attach_tools;
    *opt->attach_tools = NULL;
    if (!json_obj_put(c, "tools", 5, t, rem, budget_hit))
      return json_free(c), NULL;
  }
  if (take_rf)
  {
    Json *rf = *opt->attach_rf;
    *opt->attach_rf = NULL;
    if (!json_obj_put(c, "response_format", 15, rf, rem, budget_hit))
      return json_free(c), NULL;
  }
  return c;
}
