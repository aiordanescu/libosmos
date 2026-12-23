/* Non-DeepSeek message canonicalization (request.h): `reasoning` -> `reasoning_content`, `developer` -> `system`,
   JSON-string tool arguments parsed into objects, and null media key stripping on non-media parts */
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "api_util.h"
#include "osmos/err.h"
#include "request.h"

static Json *clone_arguments(const Json *a, size_t *rem, bool *budget_hit, char *err)
{
  if (a->type != JSON_STRING)
    return json_clone_within(a, rem, budget_hit);
  if (api_all_ascii_ws(a->s, a->len))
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

static Json *clone_object_key(const Json *o, const char *key, Transform fn, size_t *rem, bool *budget_hit, char *err)
{
  Json *c = json_new_container(JSON_OBJECT, o->n, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t i = 0; i < o->n; i++)
  {
    Json *val = json_eq(o->key[i], o->klen[i], key) ? fn(o->item[i], rem, budget_hit, err)
                                                    : json_clone_within(o->item[i], rem, budget_hit);
    if (!json_obj_put(c, o->key[i], o->klen[i], val, rem, budget_hit))
      return json_free(c), NULL;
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

/* strip null media keys (image/video/audio: null) serialized by typed OpenAI SDKs on non-media parts */
static bool drop_null_media_key(const Json *o, size_t i)
{
  const Json *v = o->item[i];
  if (!v || v->type != JSON_NULL)
    return false;
  const char *k = o->key[i];
  const size_t kl = o->klen[i];
  if (!json_eq(k, kl, "image") && !json_eq(k, kl, "image_url") && !json_eq(k, kl, "video") &&
      !json_eq(k, kl, "video_url") && !json_eq(k, kl, "audio") && !json_eq(k, kl, "audio_url"))
    return false;
  const Json *t = json_get(o, "type");
  return !(t && t->type == JSON_STRING &&
           (json_eq(t->s, t->len, "image") || json_eq(t->s, t->len, "image_url") ||
            json_eq(t->s, t->len, "input_image") || json_eq(t->s, t->len, "video") ||
            json_eq(t->s, t->len, "video_url") || json_eq(t->s, t->len, "audio") ||
            json_eq(t->s, t->len, "audio_url") || json_eq(t->s, t->len, "input_audio")));
}

static Json *clone_content_part(const Json *p, size_t *rem, bool *budget_hit)
{
  if (!p || p->type != JSON_OBJECT)
    return json_clone_within(p, rem, budget_hit);
  size_t count = 0;
  for (size_t i = 0; i < p->n; i++)
    if (!drop_null_media_key(p, i))
      count++;
  if (count == p->n)
    return json_clone_within(p, rem, budget_hit);
  Json *c = json_new_container(JSON_OBJECT, count, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t i = 0; i < p->n; i++)
    if (!drop_null_media_key(p, i) &&
        !json_obj_put(c, p->key[i], p->klen[i], json_clone_within(p->item[i], rem, budget_hit), rem, budget_hit))
      return json_free(c), NULL;
  return c;
}

static Json *clone_content(const Json *v, size_t *rem, bool *budget_hit)
{
  if (!v || v->type != JSON_ARRAY)
    return json_clone_within(v, rem, budget_hit);
  Json *arr = json_new_container(JSON_ARRAY, v->n, rem, budget_hit);
  if (!arr)
    return NULL;
  for (size_t i = 0; i < v->n; i++)
  {
    arr->item[i] = clone_content_part(v->item[i], rem, budget_hit);
    if (!arr->item[i])
      return json_free(arr), NULL;
    arr->n = i + 1;
  }
  return arr;
}

static bool clone_msg_field(const char *k, size_t kl, const Json *v, Json **val_out, size_t *rem, bool *budget_hit,
                            char *err)
{
  if (json_eq(k, kl, "tool_calls"))
    return *val_out = clone_calls(v, rem, budget_hit, err), true;
  if (json_eq(k, kl, "content"))
    return *val_out = clone_content(v, rem, budget_hit), true;
  return false;
}

bool request_messages(const Json *msgs, size_t budget, Json **out, char err[OSMOS_ERR])
{
  size_t rem = budget ? budget : API_TREE_MAX;
  bool budget_hit = false;
  Json *arr = json_new_container(JSON_ARRAY, msgs->n, &rem, &budget_hit);
  if (!arr)
    return *out = NULL, osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
  const JsonMsgClone opt = {.on_field = clone_msg_field};
  for (size_t i = 0; i < msgs->n; i++)
  {
    arr->item[i] = json_clone_message(msgs->item[i], &opt, &rem, &budget_hit, err);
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
