/* the loaders' config files, sidecars, and keys (recur_impl.h): read whole, each key allowlisted, numbers and layer
   lists checked, safetensors files opened and kept by the spec, tensor shapes as torch writes them */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "osmos/model/qtype.h"
#include "osmos/model/safetensors.h"
#include "recur_impl.h"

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
  struct stat st;
  if (!f || fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode))
  {
    if (f)
      fclose(f);
    return osmos_fail(err, "%s: could not be opened", path), NULL;
  }
  char *text = malloc(RECUR_CONFIG_BYTES_MAX + 1);
  const size_t n = text ? fread(text, 1, RECUR_CONFIG_BYTES_MAX + 1, f) : 0;
  fclose(f);
  char jerr[OSMOS_ERR] = "";
  Json *j = n && n <= RECUR_CONFIG_BYTES_MAX
                ? json_parse_unique_within(text, n, (size_t)RECUR_CONFIG_BYTES_MAX * 16u, NULL, jerr)
                : NULL;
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

static const RecurKey *find_key(const RecurKey *keys, size_t n, const char *name)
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
    const RecurKey *k = find_key(keys, n, obj->key[i]);
    if (!k && more)
      k = find_key(more, n_more, obj->key[i]);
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

bool recur_jint(const Json *o, const char *key, int64_t lo, int64_t hi, int64_t *v, const char *file, char *err)
{
  bool have = false;
  return recur_key_int(o, key, &have, lo, hi, v, file, err) &&
         (have || osmos_fail(err, "%s: %s: an integer %lld .. %lld", file, key, (long long)lo, (long long)hi));
}

bool recur_jnum(const Json *o, const char *key, double *v, const char *file, char *err)
{
  bool have = false;
  return recur_key_num(o, key, &have, v, file, err) && (have || osmos_fail(err, "%s: %s: a number", file, key));
}

bool recur_jlayers_list(const Json *x, int lo, int hi, bool allow_empty, const char *what, int *list, int cap, int *n,
                        const char *file, const char *key, char *err)
{
  *n = 0;
  if (!x || x->type != JSON_ARRAY || (!allow_empty && !x->n) || (cap > 0 && x->n > (size_t)cap))
    return osmos_fail(err, "%s: %s: %s array of %s", file, key, allow_empty ? "an" : "a non-empty", what);
  int64_t last = -1;
  for (size_t i = 0; i < x->n; i++)
  {
    const Json *e = x->item[i];
    const int64_t l = e->type == JSON_INT && strlen(e->s) < 10 ? atoll(e->s) : -1;
    if (l < lo || l >= hi || l <= last)
      return osmos_fail(err, "%s: %s: %s ascending, each in %d .. %d", file, key, what, lo, hi - 1);
    if (list)
      list[*n] = (int)l;
    last = l, (*n)++;
  }
  return true;
}

bool recur_jlayers(const Json *x, int lo, int hi, bool *on, int *n, const char *file, const char *key, char *err)
{
  int list[RECUR_LAYERS_MAX];
  if (!recur_jlayers_list(x, lo, hi, false, "layers", list, RECUR_LAYERS_MAX, n, file, key, err))
    return false;
  for (int i = 0; i < *n; i++)
    on[list[i]] = true;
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

const char *recur_dims_str(const uint64_t *dims, uint32_t nd, bool rev, char buf[64])
{
  size_t at = (size_t)snprintf(buf, 64, "[");
  if (nd > GGUF_MAX_DIMS)
    nd = GGUF_MAX_DIMS;
  for (uint32_t i = 0; i < nd && at < 62; i++)
  {
    const uint64_t d = dims[rev ? nd - 1 - i : i];
    const int w = snprintf(buf + at, 63 - at, "%s%llu", i ? ", " : "", (unsigned long long)d);
    if (w < 0)
      break;
    at = at + (size_t)w < 62 ? at + (size_t)w : 62;
  }
  buf[at++] = ']';
  buf[at] = '\0';
  return buf;
}

const char *recur_shape_str(const GgufTensor *t, char buf[64])
{
  if (t->type != QTYPE_F32 && t->type != QTYPE_BF16)
    return snprintf(buf, 64, "type %u, not F32 or BF16", t->type), buf;
  return recur_dims_str(t->dims, t->n_dims, true, buf);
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
