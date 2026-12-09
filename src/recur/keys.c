/* the q4x formats' shared pieces (recur_impl.h): a sidecar's keys allowlisted by role and read by type and range, the
   checkpoint and its sidecar opened into the spec, tensor shapes as torch writes them */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/qtype.h"
#include "recur_impl.h"

static const RecurKey *find(const RecurKey *keys, size_t n, const char *name)
{
  for (size_t i = 0; i < n; i++)
    if (!strcmp(keys[i].name, name))
      return &keys[i];
  return NULL;
}

bool recur_keys_allowed(const Json *obj, const RecurKey *keys, size_t n, const RecurKey *more, size_t n_more,
                        const char *file, const char *where, char *err)
{
  for (size_t i = 0; i < obj->n; i++)
  {
    const RecurKey *k = find(keys, n, obj->key[i]);
    if (!k && more)
      k = find(more, n_more, obj->key[i]);
    if (!k)
      return osmos_fail(err, "%s: %s%s: not a key this build reads", file, where, obj->key[i]);
    if (k->role == RECUR_KEY_REFUSED)
      return osmos_fail(err, "%s: %s%s: not implemented (%s)", file, where, obj->key[i], k->why);
  }
  return true;
}

bool recur_key_num(const Json *obj, const char *key, bool *have, double *v, const char *file, char *err)
{
  const Json *x = json_get(obj, key);
  *have = x && x->type != JSON_NULL;
  if (!*have)
    return true;
  if (x->type == JSON_INT)
    *v = strtod(x->s, NULL);
  else if (x->type == JSON_FLOAT)
    *v = x->f;
  else
    return osmos_fail(err, "%s: %s: a number", file, key);
  return isfinite(*v) || osmos_fail(err, "%s: %s: a finite number", file, key);
}

bool recur_key_int(const Json *obj, const char *key, bool *have, int64_t lo, int64_t hi, int64_t *v, const char *file,
                   char *err)
{
  const Json *x = json_get(obj, key);
  *have = x && x->type != JSON_NULL;
  if (!*have)
    return true;
  if (x->type != JSON_INT || strlen(x->s) > 18 || (*v = atoll(x->s)) < lo || *v > hi)
    return osmos_fail(err, "%s: %s: an integer %lld .. %lld", file, key, (long long)lo, (long long)hi);
  return true;
}

bool recur_key_bool(const Json *obj, const char *key, bool *have, bool *v, const char *file, char *err)
{
  const Json *x = json_get(obj, key);
  *have = x && x->type != JSON_NULL;
  if (!*have)
    return true;
  if (x->type != JSON_TRUE && x->type != JSON_FALSE)
    return osmos_fail(err, "%s: %s: true or false", file, key);
  *v = x->type == JSON_TRUE;
  return true;
}

bool recur_key_pick(const Json *obj, const char *key, bool *have, const char *const *alts, int *v, const char *file,
                    char *err)
{
  const Json *x = json_get(obj, key);
  *have = x && x->type != JSON_NULL;
  if (!*have)
    return true;
  for (int i = 0; x->type == JSON_STRING && alts[i]; i++)
    if (!strcmp(x->s, alts[i]))
      return *v = i, true;
  char list[128] = "";
  for (int i = 0; alts[i]; i++)
    snprintf(list + strlen(list), sizeof list - strlen(list), "%s%s", i ? ", " : "", alts[i]);
  return osmos_fail(err, "%s: %s: %s: not one this build implements (%s)", file, key,
                    x->type == JSON_STRING ? x->s : "(not a string)", list);
}

Json *recur_sidecar(RecurSpec *s, const char *st_path, char name[RECUR_PATH_MAX], char side[RECUR_PATH_MAX], char *err)
{
  const char *ext = ".safetensors", *slash = strrchr(st_path, '/');
  const size_t n = strlen(st_path), e = strlen(ext);
  if (n <= e || strcmp(st_path + n - e, ext) || n >= RECUR_PATH_MAX)
    return osmos_fail(err, "%s: not a .safetensors path of at most %d bytes", st_path, RECUR_PATH_MAX - 1), NULL;
  const char *base = slash ? slash + 1 : st_path;
  snprintf(s->dir, sizeof s->dir, "%.*s", slash ? (int)(slash - st_path) : 1, slash ? st_path : ".");
  snprintf(name, RECUR_PATH_MAX, "%s", base);
  snprintf(side, RECUR_PATH_MAX, "%.*s.json", (int)(strlen(base) - e), base);
  if (!s->dir[0]) /* (a file at the root) */
    snprintf(s->dir, sizeof s->dir, "/");
  return recur_read_json(s->dir, side, err);
}

bool recur_shape(const GgufTensor *t, uint32_t n_dims, const uint64_t *torch_shape)
{
  if (t->n_dims != n_dims || (t->type != QTYPE_F32 && t->type != QTYPE_BF16))
    return false;
  for (uint32_t i = 0; i < n_dims; i++)
    if (t->dims[i] != torch_shape[n_dims - 1 - i])
      return false;
  return true;
}

const char *recur_shape_str(const GgufTensor *t, char buf[64])
{
  if (t->type != QTYPE_F32 && t->type != QTYPE_BF16)
    return snprintf(buf, 64, "type %u, not F32 or BF16", t->type), buf;
  int at = snprintf(buf, 64, "[");
  for (uint32_t i = 0; i < t->n_dims && at < 60; i++)
    at += snprintf(buf + at, 64 - at, "%s%llu", i ? ", " : "", (unsigned long long)t->dims[t->n_dims - 1 - i]);
  snprintf(buf + at, 64 - at, "]");
  return buf;
}

bool recur_index(const char **p, int max, int *v)
{
  const char *s = *p;
  if (*s < '0' || *s > '9' || (s[0] == '0' && s[1] >= '0' && s[1] <= '9'))
    return false;
  long x = 0;
  while (*s >= '0' && *s <= '9' && x <= max)
    x = x * 10 + (*s++ - '0');
  if (x > max)
    return false;
  *v = (int)x, *p = s;
  return true;
}
