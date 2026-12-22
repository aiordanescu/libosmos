/* small adapters for the loaders' tests (tests/test_recur_v3.c, test_recur_l4hc.c): a toy q4x shape, a tensor list
   written as a safetensors file (each value its index's pattern, so a fold's moves can be checked) and a sidecar */
#ifndef TESTS_RECUR_ADAPTERS_H
#define TESTS_RECUR_ADAPTERS_H

#include <assert.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/q4x/recur.h"
#include "osmos/recur/fold.h"

#define TA_MAX 96

/* the toy model: 8 layers of 2 streams of 16, attention at 3 and 7, 2 heads of 8 over 1 KV head, a Gated DeltaNet of
   2 key heads and 4 value heads of 4 (state 4), 8 experts, the shared expert 8 wide, the Engram at layer 1 */
static inline Q4xGeometry ta_geo(void)
{
  Q4xGeometry g;
  memset(&g, 0, sizeof g);
  g.n_layers = 8, g.n_embd = 16, g.hc = 2, g.attn_interval = 4;
  for (int l = 0; l < g.n_layers; l++)
    g.recurrent[l] = (l + 1) % 4 != 0;
  g.n_heads = 2, g.n_kv_heads = 1, g.head_dim = 8;
  g.ssm_state = 4, g.ssm_groups = 2, g.ssm_v_heads = 4, g.ssm_inner = 16;
  g.n_experts = 8, g.n_used = 2, g.ff_shexp = 8, g.ple_layer = 1;
  return g;
}

typedef struct TaTensor
{
  char name[128];
  int nd;
  uint64_t shape[4]; /* torch's order */
  int bf16, zero;    /* stored BF16; all zeros */
} TaTensor;

typedef struct TaList
{
  int n;
  TaTensor t[TA_MAX];
} TaList;

static inline void ta_add(TaList *l, const char *name, int nd, uint64_t a, uint64_t b, uint64_t c)
{
  assert(l->n < TA_MAX);
  TaTensor *t = &l->t[l->n++];
  memset(t, 0, sizeof *t);
  snprintf(t->name, sizeof t->name, "%s", name);
  t->nd = nd, t->shape[0] = a, t->shape[1] = b, t->shape[2] = c;
}

static inline TaTensor *ta_find(TaList *l, const char *name)
{
  for (int i = 0; i < l->n; i++)
    if (!strcmp(l->t[i].name, name))
      return &l->t[i];
  return NULL;
}

static inline void ta_drop(TaList *l, const char *name)
{
  TaTensor *t = ta_find(l, name);
  assert(t);
  *t = l->t[--l->n];
}

static inline uint64_t ta_count(const TaTensor *t)
{
  uint64_t n = 1;
  for (int i = 0; i < t->nd; i++)
    n *= t->shape[i];
  return n;
}

/* tensor k's value i: distinct across tensors and positions, never zero (unless zeroed), exact binary F32 (FMA-invariant) */
static inline float ta_value(int k, uint64_t i) { return (float)(k + 1) * 0.5f + (float)(i % 1000) * (1.0f / 2048.0f); }

static char ta_dir[] = "/tmp/test_recur_XXXXXX";

/* the list as <dir>/<stem>.safetensors and the sidecar's text as <stem>.json: the safetensors path */
static inline const char *ta_write(const TaList *l, const char *stem, const char *sidecar)
{
  static char path[512];
  char json[16384];
  int at = snprintf(json, sizeof json, "{");
  uint64_t off = 0;
  for (int k = 0; k < l->n; k++)
  {
    const TaTensor *t = &l->t[k];
    const uint64_t bytes = ta_count(t) * (t->bf16 ? 2 : 4);
    at += snprintf(json + at, sizeof json - at, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[", k ? "," : "", t->name,
                   t->bf16 ? "BF16" : "F32");
    for (int i = 0; i < t->nd; i++)
      at += snprintf(json + at, sizeof json - at, "%s%llu", i ? "," : "", (unsigned long long)t->shape[i]);
    at += snprintf(json + at, sizeof json - at, "],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off,
                   (unsigned long long)(off + bytes));
    off += bytes;
  }
  at += snprintf(json + at, sizeof json - at, "}");
  assert(at < (int)sizeof json);
  snprintf(path, sizeof path, "%s/%s.json", ta_dir, stem);
  FILE *f = fopen(path, "wb");
  assert(f && fputs(sidecar, f) >= 0);
  fclose(f);
  snprintf(path, sizeof path, "%s/%s.safetensors", ta_dir, stem);
  f = fopen(path, "wb");
  assert(f);
  const uint64_t n = (uint64_t)at;
  for (int i = 0; i < 8; i++)
    fputc((int)(n >> (8 * i)) & 0xff, f);
  fwrite(json, 1, n, f);
  for (int k = 0; k < l->n; k++)
    for (uint64_t i = 0; i < ta_count(&l->t[k]); i++)
    {
      const float v = l->t[k].zero ? 0.0f : ta_value(k, i);
      uint32_t bits;
      memcpy(&bits, &v, 4);
      if (l->t[k].bf16)
      {
        const uint16_t h = (uint16_t)(bits >> 16);
        fwrite(&h, 2, 1, f);
      }
      else
        fwrite(&v, 4, 1, f);
    }
  fclose(f);
  return path;
}

/* printf into a static buffer: a sidecar's text */
static inline const char *ta_fmt(const char *fmt, ...)
{
  static char s[8192];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(s, sizeof s, fmt, ap);
  va_end(ap);
  return s;
}

/* replace one exact substring in src (asserting it appears), for test sidecars without duplicate JSON keys */
static inline const char *ta_replace(const char *src, const char *from, const char *to)
{
  static char s[8192];
  const char *p = strstr(src, from);
  assert(p);
  const int n = snprintf(s, sizeof s, "%.*s%s%s", (int)(p - src), src, to, p + strlen(from));
  assert(n >= 0 && (size_t)n < sizeof s);
  return s;
}

#define TA_CHECK(x)                                                                                                    \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(x))                                                                                                          \
    {                                                                                                                  \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x);                                           \
      exit(1);                                                                                                         \
    }                                                                                                                  \
  } while (0)

#endif
