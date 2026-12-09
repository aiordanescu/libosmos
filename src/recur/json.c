/* the loaders' config files and keys (recur_impl.h): read whole, each key allowlisted, numbers and layer lists
   checked, the safetensors files opened and kept by the spec */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "recur_impl.h"
#include "osmos/model/qtype.h"
#include "osmos/model/safetensors.h"

bool recur_join(char out[RECUR_PATH_MAX], const char *dir, const char *name, char *err)
{
  const int n = snprintf(out, RECUR_PATH_MAX, "%s/%s", dir, name);
  return (n >= 0 && n < RECUR_PATH_MAX) || osmos_fail(err, "%s/%s: a path past %d bytes", dir, name, RECUR_PATH_MAX - 1);
}

Json *recur_read_json(const char *dir, const char *name, char *err)
{
  char path[RECUR_PATH_MAX];
  if (!recur_join(path, dir, name, err))
    return NULL;
  FILE *f = fopen(path, "rb");
  if (!f)
    return osmos_fail(err, "%s: could not be opened", path), NULL;
  char *text = malloc(RECUR_CONFIG_BYTES_MAX + 1);
  const size_t n = text ? fread(text, 1, RECUR_CONFIG_BYTES_MAX + 1, f) : 0;
  fclose(f);
  char jerr[OSMOS_ERR] = "";
  Json *j = n && n <= RECUR_CONFIG_BYTES_MAX ? json_parse(text, n, jerr) : NULL;
  free(text);
  if (!j || j->type != JSON_OBJECT)
    return json_free(j), osmos_fail(err, "%s: not a JSON object of at most 1 MiB%s%s", path, jerr[0] ? ": " : "", jerr),
           NULL;
  return j;
}

bool recur_keys(const Json *o, const char *const *known, const char *file, const char *format, char *err)
{
  for (size_t i = 0; i < o->n; i++)
  {
    const char *const *k = known;
    while (*k && strcmp(*k, o->key[i]))
      k++;
    if (!*k)
      return osmos_fail(err, "%s: %s: not a key this build reads (format %s)", file, o->key[i], format);
  }
  return true;
}

bool recur_jint(const Json *o, const char *key, int64_t lo, int64_t hi, int64_t *v, const char *file, char *err)
{
  const Json *x = json_get(o, key);
  if (!x || x->type != JSON_INT || strlen(x->s) > 18 || (*v = atoll(x->s)) < lo || *v > hi)
    return osmos_fail(err, "%s: %s: an integer %lld .. %lld", file, key, (long long)lo, (long long)hi);
  return true;
}

bool recur_jnum(const Json *o, const char *key, double *v, const char *file, char *err)
{
  const Json *x = json_get(o, key);
  if (!x || (x->type != JSON_INT && x->type != JSON_FLOAT))
    return osmos_fail(err, "%s: %s: a number", file, key);
  *v = x->type == JSON_INT ? atof(x->s) : x->f;
  return isfinite(*v) || osmos_fail(err, "%s: %s: a finite number", file, key);
}

bool recur_jlayers(const Json *x, int lo, int hi, bool *on, int *n, const char *file, const char *key, char *err)
{
  *n = 0;
  if (!x || x->type != JSON_ARRAY || !x->n)
    return osmos_fail(err, "%s: %s: a non-empty array of layers", file, key);
  int64_t last = -1;
  for (size_t i = 0; i < x->n; i++)
  {
    const Json *e = x->item[i];
    const int64_t l = e->type == JSON_INT && strlen(e->s) < 10 ? atoll(e->s) : -1;
    if (l < lo || l >= hi || l <= last)
      return osmos_fail(err, "%s: %s: layers ascending, each in %d .. %d", file, key, lo, hi - 1);
    on[l] = true, last = l, (*n)++;
  }
  return true;
}

Gguf *recur_open_st(RecurSpec *s, const char *dir, const char *name, char *err)
{
  char path[RECUR_PATH_MAX], serr[OSMOS_ERR] = "";
  if (!recur_join(path, dir, name, err))
    return NULL;
  if (s->n_files >= RECUR_FILES_MAX)
    return osmos_fail(err, "%s: past an adapter's %d files", path, RECUR_FILES_MAX), NULL;
  Gguf *g = st_create(path, serr);
  if (!g) /* (st_create's why names the file) */
    return osmos_fail(err, "%s", serr), NULL;
  return s->file[s->n_files++] = g;
}

bool recur_shaped(const GgufTensor *t, uint64_t rows, uint64_t cols, const char *file, char *err)
{
  if (t->type != QTYPE_F32 && t->type != QTYPE_BF16)
    return osmos_fail(err, "%s: %s: F32 or BF16, not type %u", file, t->name, t->type);
  if (t->n_dims != 2 || t->dims[0] != cols || t->dims[1] != rows)
    return osmos_fail(err, "%s: %s: [%llu, %llu] expected", file, t->name, (unsigned long long)rows,
                      (unsigned long long)cols);
  return true;
}
