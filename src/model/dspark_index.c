#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "osmos/model/dspark.h"
#include "osmos/model/qtype.h"
#include "osmos/err.h"

/* dspark.json's keys the index reads: "tensors": [[name, type, offset, bytes, [dims ...]], ...] and, if there,
   "target_layers": [layer, ...] - a reader of just those shapes: strings without escapes, unsigned integers */


typedef struct Cur
{
  const char *p, *end;
} Cur;

static void ws(Cur *c)
{
  while (c->p < c->end && (*c->p == ' ' || *c->p == '\n' || *c->p == '\r' || *c->p == '\t'))
    c->p++;
}

static bool eat(Cur *c, char ch)
{
  ws(c);
  if (c->p >= c->end || *c->p != ch)
    return false;
  c->p++;
  return true;
}

static bool string(Cur *c, char *out, size_t cap)
{
  if (!eat(c, '"'))
    return false;
  size_t n = 0;
  while (c->p < c->end && *c->p != '"')
  {
    if (*c->p == '\\' || n + 1 >= cap)
      return false;
    out[n++] = *c->p++;
  }
  out[n] = 0;
  return eat(c, '"');
}

static bool number(Cur *c, uint64_t *v)
{
  ws(c);
  if (c->p >= c->end || *c->p < '0' || *c->p > '9')
    return false;
  *v = 0;
  while (c->p < c->end && *c->p >= '0' && *c->p <= '9')
  {
    const uint64_t d = (uint64_t)(*c->p++ - '0');
    if (*v > (UINT64_MAX - d) / 10) /* past 64 bits: refused, not wrapped */
      return false;
    *v = *v * 10 + d;
  }
  return true;
}

/* a type's id and its block: values a block, bytes a block (the type table's: a drafter's experts requantized to the
   trunk's types among them) */
static bool type_of(const char *s, uint32_t *id, uint64_t *values, uint64_t *bytes)
{
  const QTypeInfo *t = qtype_named(s);
  if (!t)
    return false;
  *id = t->id, *values = t->values, *bytes = t->bytes;
  return true;
}

static bool entry(Cur *c, DsparkTensor *t, uint64_t file_bytes, char *err)
{
  char type[16];
  uint64_t values = 1, per_block, block_bytes;
  if (!eat(c, '[') || !string(c, t->name, sizeof t->name) || !eat(c, ',') || !string(c, type, sizeof type) ||
      !eat(c, ',') || !number(c, &t->offset) || !eat(c, ',') || !number(c, &t->bytes) || !eat(c, ',') ||
      !eat(c, '['))
    return osmos_fail(err, "dspark.json: a tensor entry it cannot read");
  if (!type_of(type, &t->type, &per_block, &block_bytes))
    return osmos_fail(err, "dspark.json: a tensor of a type it does not know");
  t->n_dims = 0;
  do
  {
    if (t->n_dims == DSPARK_MAX_DIMS || !number(c, &t->dims[t->n_dims]))
      return osmos_fail(err, "dspark.json: a tensor's dims it cannot read");
    if (!t->dims[t->n_dims] || values > UINT64_MAX / t->dims[t->n_dims]) /* (past 64 bits: refused) */
      return osmos_fail(err, "dspark.json: a tensor's dims of 0, or more values than 64 bits count");
    values *= t->dims[t->n_dims++];
  } while (eat(c, ','));
  if (!eat(c, ']') || !eat(c, ']'))
    return osmos_fail(err, "dspark.json: a tensor entry it cannot read");
  if (values % per_block || values / per_block > UINT64_MAX / block_bytes || values / per_block * block_bytes != t->bytes)
    return osmos_fail(err, "dspark.json: a tensor's bytes are not its type's for its dims");
  if (t->offset > file_bytes || t->bytes > file_bytes - t->offset)
    return osmos_fail(err, "dspark.json: a tensor past the end of dspark.bin");
  return true;
}

/* "target_layers": a list of ascending layers, at most DSPARK_MAX_TARGETS; absent, none */
static bool targets(const char *text, const char *end, DsparkIndex *x, char *err)
{
  const char *key = strstr(text, "\"target_layers\"");
  if (!key)
    return true;
  Cur c = {key + strlen("\"target_layers\""), end};
  if (!eat(&c, ':') || !eat(&c, '['))
    return osmos_fail(err, "dspark.json: target_layers is not a list");
  do
  {
    uint64_t v;
    if (x->n_targets == DSPARK_MAX_TARGETS || !number(&c, &v) || v > UINT32_MAX ||
        (x->n_targets && v <= x->targets[x->n_targets - 1]))
      return osmos_fail(err, "dspark.json: target_layers is not a list of ascending layers");
    x->targets[x->n_targets++] = (uint32_t)v;
  } while (eat(&c, ','));
  return eat(&c, ']') || osmos_fail(err, "dspark.json: target_layers is not a list");
}

DsparkIndex *dspark_index(const char *dir, char err[OSMOS_ERR])
{
  if (!dir)
    return osmos_fail(err, "no dspark directory"), NULL;
  char path[4096];
  struct stat st;
  DsparkIndex *x = calloc(1, sizeof *x);
  char *text = NULL;
  bool ok = x != NULL || osmos_fail(err, "out of memory");
  if (ok)
  {
    snprintf(path, sizeof path, "%s/dspark.bin", dir);
    ok = (stat(path, &st) == 0 && (x->bin = strdup(path))) || osmos_fail(err, "no dspark.bin");
  }
  FILE *f = NULL;
  long len = 0;
  if (ok)
  {
    snprintf(path, sizeof path, "%s/dspark.json", dir);
    f = fopen(path, "rb");
    ok = (f && fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
          (text = malloc((size_t)len + 1)) && fread(text, 1, (size_t)len, f) == (size_t)len) ||
         osmos_fail(err, "dspark.json could not be read");
  }
  if (f)
    fclose(f);
  if (ok)
    text[len] = 0;
  ok = ok && targets(text, text + len, x, err);
  const char *key = ok ? strstr(text, "\"tensors\"") : NULL;
  if (ok && !key)
    ok = osmos_fail(err, "dspark.json has no tensors");
  Cur c = {key ? key + strlen("\"tensors\"") : NULL, text + len};
  uint32_t cap = 0;
  if (ok && (!eat(&c, ':') || !eat(&c, '[')))
    ok = osmos_fail(err, "dspark.json: tensors is not a list");
  while (ok && !eat(&c, ']'))
  {
    if (x->n && !eat(&c, ','))
    {
      ok = osmos_fail(err, "dspark.json: tensors is not a list");
      break;
    }
    if (x->n == cap)
    {
      DsparkTensor *grown = realloc(x->t, (cap = cap ? cap * 2 : 256) * sizeof *grown);
      if (!grown)
      {
        ok = osmos_fail(err, "out of memory");
        break;
      }
      x->t = grown;
    }
    memset(&x->t[x->n], 0, sizeof x->t[x->n]);
    ok = entry(&c, &x->t[x->n], (uint64_t)st.st_size, err);
    x->n += ok;
  }
  free(text);
  if (!ok)
  {
    dspark_index_destroy(x);
    return NULL;
  }
  return x;
}

void dspark_index_destroy(DsparkIndex *x)
{
  if (!x)
    return;
  free(x->bin);
  free(x->t);
  free(x);
}

const DsparkTensor *dspark_tensor(const DsparkIndex *x, const char *name)
{
  for (uint32_t i = 0; x && i < x->n; i++)
    if (!strcmp(x->t[i].name, name))
      return &x->t[i];
  return NULL;
}
