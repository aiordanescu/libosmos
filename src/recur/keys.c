/* the q4x loaders' shared pieces (src/recur/recur_impl.h) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/safetensors.h"
#include "recur_impl.h"

#define SIDECAR_BYTES_MAX (1u << 20) /* a sidecar at most (the largest, xupremix's, is 7.3 KB) */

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

bool recur_jnum(const Json *obj, const char *key, bool *have, double *v, const char *file, char *err)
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

bool recur_jint(const Json *obj, const char *key, bool *have, int64_t lo, int64_t hi, int64_t *v, const char *file,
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

bool recur_jbool(const Json *obj, const char *key, bool *have, bool *v, const char *file, char *err)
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

bool recur_jpick(const Json *obj, const char *key, bool *have, const char *const *alts, int *v, const char *file,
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

Json *recur_sidecar(const char *st_path, char out_path[1024], char *err)
{
  const char *ext = ".safetensors";
  const size_t n = strlen(st_path), e = strlen(ext);
  if (n <= e || strcmp(st_path + n - e, ext) || n - e + 6 > 1024)
    return osmos_fail(err, "%s: not a .safetensors path of at most 1 KiB", st_path), NULL;
  snprintf(out_path, 1024, "%.*s.json", (int)(n - e), st_path);
  FILE *f = fopen(out_path, "rb");
  if (!f)
    return osmos_fail(err, "%s: its sidecar %s could not be opened", st_path, out_path), NULL;
  char *text = malloc(SIDECAR_BYTES_MAX);
  const size_t got = text ? fread(text, 1, SIDECAR_BYTES_MAX, f) : 0;
  fclose(f);
  char jerr[OSMOS_ERR] = "";
  Json *j = got && got < SIDECAR_BYTES_MAX ? json_parse(text, got, jerr) : NULL;
  free(text);
  if (!j || j->type != JSON_OBJECT)
    return json_free(j),
           osmos_fail(err, "%s: not a JSON object of at most 1 MiB%s%s", out_path, jerr[0] ? ": " : "", jerr), NULL;
  return j;
}

RecurAdapter *recur_adapter_new(const char *st_path, const char *sidecar, RecurFormat f, char *err)
{
  RecurAdapter *a = calloc(1, sizeof *a);
  if (!a)
    return osmos_fail(err, "recur: out of memory"), NULL;
  a->format = f;
  snprintf(a->path, sizeof a->path, "%s", st_path);
  snprintf(a->sidecar, sizeof a->sidecar, "%s", sidecar);
  if (!(a->file = st_create(st_path, err)))
    return free(a), NULL;
  return a;
}

void recur_adapter_close(RecurAdapter *a)
{
  if (!a)
    return;
  gguf_destroy(a->file);
  free(a);
}

bool recur_shape(const GgufTensor *t, uint32_t n_dims, const uint64_t *torch_shape)
{
  if (t->n_dims != n_dims)
    return false;
  for (uint32_t i = 0; i < n_dims; i++)
    if (t->dims[i] != torch_shape[n_dims - 1 - i])
      return false;
  return true;
}

const char *recur_shape_str(const GgufTensor *t, char buf[64])
{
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
