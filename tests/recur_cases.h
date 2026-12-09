/* the q4x loop adapters' reference cases (tools/convert/recur_q4x_cases.py, ~/osmos-oracle/recur-cases): read, their
   adapters opened and folded (osmos/recur/fold.h) into the ops' arguments, results held to the references'. shared by
   tests/test_recur_ref_q4x.c (the CPU reference) and tests/gpu/test_recur_bridges_gpu.hip (the kernels); C and C++ alike */
#ifndef TESTS_RECUR_CASES_H
#define TESTS_RECUR_CASES_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif
#include "osmos/q4x/recur.h"
#include "osmos/recur/fold.h"
#include "osmos/recur/ref.h"
#ifdef __cplusplus
}
#endif

#define RC_CHECK(x)                                                                                                    \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(x))                                                                                                          \
    {                                                                                                                  \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x);                                           \
      exit(1);                                                                                                         \
    }                                                                                                                  \
  } while (0)

/* F32 against F32 in other summation orders (the references' torch ops): relative L2 within RC_EXACT_REL of the
   reference's output, as #93's ds4 loop cases (kExactRel); a case's mutation off by RC_MUTATION_FACTOR times that at
   least, so the case tells a wrong formula from a right one */
#define RC_EXACT_REL 1e-5
#define RC_MUTATION_FACTOR 100.0
/* a bridge's error against its own effect (out - base), which can be a small part of h (Titus's): a sum of 2 hc d =
   16,384 terms rounds by about sqrt(16384) 2^-24 = 7.6e-6 of its size, so 5e-5 leaves room for the order's
   differences and still sees a wrong formula on an adapter whose bridges barely move h */
#define RC_EFFECT_REL 5e-5
#define RC_TOKENS_MAX 8

/* cases that failed: RECUR_TEST_ALL=1 runs every case (a broken build's each fails) and the test fails at its end */
static int rc_failed;

/* Qwen4-35B-A3B's shape (DESIGN.md 0.24.0; src/q4x/geo.c reads it from the GGUF): 40 layers of 4 streams of 2048,
   attention every 4th layer, 16 heads of 256 over 2 KV heads, a Gated DeltaNet of 16 key heads and 32 value heads of
   128, 256 experts, the shared expert 512 wide, the Engram at layer 1 */
static inline Q4xGeometry rc_qwen4(void)
{
  Q4xGeometry g;
  memset(&g, 0, sizeof g);
  g.n_layers = 40, g.n_embd = 2048, g.hc = 4, g.attn_interval = 4;
  for (int l = 0; l < g.n_layers; l++)
    g.recurrent[l] = (l + 1) % g.attn_interval != 0;
  g.n_heads = 16, g.n_kv_heads = 2, g.head_dim = 256;
  g.ssm_state = 128, g.ssm_groups = 16, g.ssm_v_heads = 32, g.ssm_inner = 4096;
  g.n_experts = 256, g.n_used = 8, g.ff_shexp = 512, g.ple_layer = 1;
  return g;
}

/* Qwen3.8-Flash-Next's shape (the qwen4exp family at D 2560: 48 layers, 24 heads over 2 KV heads, 48 value heads over
   16 key heads, 512 experts; tests/test_q4x_weights.c reads it from the GGUF) */
static inline Q4xGeometry rc_qwen38(void)
{
  Q4xGeometry g;
  memset(&g, 0, sizeof g);
  g.n_layers = 48, g.n_embd = 2560, g.hc = 4, g.attn_interval = 4;
  for (int l = 0; l < g.n_layers; l++)
    g.recurrent[l] = (l + 1) % g.attn_interval != 0;
  g.n_heads = 24, g.n_kv_heads = 2, g.head_dim = 256;
  g.ssm_state = 128, g.ssm_groups = 16, g.ssm_v_heads = 48, g.ssm_inner = 6144;
  g.n_experts = 512, g.n_used = 10, g.ff_shexp = 640, g.ple_layer = 1;
  return g;
}

static inline const char *rc_home(void) { return getenv("HOME") ? getenv("HOME") : ""; }

/* the cases' directory: OSMOS_TEST_RECUR_CASES, else ~/osmos-oracle/recur-cases */
static inline const char *rc_dir(void)
{
  static char d[1024];
  const char *e = getenv("OSMOS_TEST_RECUR_CASES");
  snprintf(d, sizeof d, "%s", e ? e : "");
  if (!e)
    snprintf(d, sizeof d, "%s/osmos-oracle/recur-cases", rc_home());
  return d;
}

/* the real adapters' root: OSMOS_TEST_RECUR, else ~/osmos-recur-adapters (titus/, xupremix/, loop4hc/) */
static inline const char *rc_real(void)
{
  static char d[1024];
  const char *e = getenv("OSMOS_TEST_RECUR");
  if (e)
    snprintf(d, sizeof d, "%s", e);
  else
    snprintf(d, sizeof d, "%s/osmos-recur-adapters", rc_home());
  return d;
}

/* Qwen3.8-Flash-Next's real adapters' root: OSMOS_TEST_RECUR_Q38, else rc_real()'s qwen38/ (alesha/, titus/) */
static inline const char *rc_real_q38(void)
{
  static char d[1100];
  const char *e = getenv("OSMOS_TEST_RECUR_Q38");
  if (e)
    snprintf(d, sizeof d, "%s", e);
  else
    snprintf(d, sizeof d, "%s/qwen38", rc_real());
  return d;
}

typedef struct RcArray
{
  float *v;
  long long ne[4];
  size_t n;
} RcArray;

/* <case>/<name>.bin (QDMP), or v NULL where it is not there */
static inline RcArray rc_array(const char *c, const char *name)
{
  RcArray a;
  memset(&a, 0, sizeof a);
  char p[2048];
  snprintf(p, sizeof p, "%s/%s/%s.bin", rc_dir(), c, name);
  FILE *f = fopen(p, "rb");
  if (!f)
    return a;
  char magic[4];
  unsigned dims = 0;
  RC_CHECK(fread(magic, 1, 4, f) == 4 && !memcmp(magic, "QDMP", 4) && fread(&dims, 4, 1, f) == 1);
  RC_CHECK(fread(a.ne, 8, 4, f) == 4);
  a.n = (size_t)(a.ne[0] * a.ne[1] * a.ne[2] * a.ne[3]);
  a.v = (float *)malloc(a.n * 4);
  RC_CHECK(a.v && fread(a.v, 4, a.n, f) == a.n);
  fclose(f);
  return a;
}

typedef struct RcCase
{
  char kind[16], name[128], path[2100], what[64];
  int T, p;
  float omega;
} RcCase;

/* the next line of cases.txt: "kind name adapter what T p [omega]" */
static inline bool rc_next(FILE *f, RcCase *c)
{
  char line[2048], path[1024];
  memset(c, 0, sizeof *c);
  if (!fgets(line, sizeof line, f))
    return false;
  const int n = sscanf(line, "%15s %127s %1023s %63s %d %d %f", c->kind, c->name, path, c->what, &c->T, &c->p, &c->omega);
  RC_CHECK(n >= 6);
  if (!strncmp(path, "@real/", 6))
    snprintf(c->path, sizeof c->path, "%s/%s", rc_real(), path + 6);
  else
    snprintf(c->path, sizeof c->path, "%s/%s", rc_dir(), path);
  return true;
}

/* got against the reference: relative L2 within bound (the error and its worst printed) */
static inline double rc_rel(const float *got, const float *ref, size_t n)
{
  double num = 0, den = 0;
  for (size_t i = 0; i < n; i++)
  {
    RC_CHECK(isfinite(got[i]));
    const double d = (double)got[i] - ref[i];
    num += d * d, den += (double)ref[i] * ref[i];
  }
  return sqrt(num / (den > 0 ? den : 1));
}

/* the case held: within RC_EXACT_REL of out, and its mutation far from it. effect: the reference's change (out -
   base, NULL: none) - the error printed against it too */
static inline void rc_held(const char *what, const float *got, const RcArray *out, const RcArray *mut, const float *base)
{
  const double rel = rc_rel(got, out->v, out->n);
  double eff = 0;
  if (base)
  {
    double num = 0, den = 0;
    for (size_t i = 0; i < out->n; i++)
    {
      const double e = (double)out->v[i] - base[i], d = (double)got[i] - out->v[i];
      num += d * d, den += e * e;
    }
    eff = sqrt(num / (den > 0 ? den : 1));
  }
  const double off = mut && mut->v ? rc_rel(got, mut->v, mut->n) : 0;
  const bool ok = rel <= RC_EXACT_REL && eff <= RC_EFFECT_REL &&
                  (!mut || !mut->v || off > RC_MUTATION_FACTOR * RC_EXACT_REL);
  printf("  %-36s rel L2 %.2e  (of the effect %.2e)  mutation off by %.2e%s\n", what, rel, eff, off, ok ? "" : "  FAILED");
  rc_failed += !ok;
  RC_CHECK(ok || getenv("RECUR_TEST_ALL"));
}

/* the adapter of a case, opened (its format told by its sidecar) against the model m */
static inline RecurSpec *rc_open(const RcCase *c, const RecurModel *m)
{
  char err[OSMOS_ERR] = "";
  RecurSpec *a = recur_spec_open(c->path, m, err);
  if (!a)
    fprintf(stderr, "  %s: %s\n", c->name, err);
  RC_CHECK(a);
  return a;
}

/* "layer:site" of a lora case: its LoRA's index */
static inline int rc_lora(const RecurSpec *a, const RecurModel *m, const char *what)
{
  int layer = -1;
  char site[32] = "";
  RC_CHECK(sscanf(what, "%d:%31s", &layer, site) == 2);
  for (int k = 0; k < a->n_lora; k++)
    if (a->lora[k].layer == layer && !strcmp(m->site[a->lora[k].site].name, site))
      return k;
  RC_CHECK(!"the case's LoRA is in its adapter");
  return -1;
}

/* a folded bridge as the ops take it (pointers of the folds': host memory) */
static inline RecurGatedDev rc_gated(const RecurSpec *a, int bi, const RecurBridgeHost *w, const RecurPassHost *p)
{
  RecurGatedDev e;
  memset(&e, 0, sizeof e);
  e.norm1 = w->norm1, e.norm2 = w->norm2, e.a = w->a, e.b = w->b, e.g1 = p->g1, e.g2 = p->g2;
  e.hc = a->hc, e.d = a->d, e.rank = a->bridge[bi].rank;
  e.s_hat_rms = a->bridge[bi].s_hat_rms, e.delta_rms = a->bridge[bi].delta_rms;
  return e;
}

static inline RecurHistDev rc_hist(const RecurSpec *a, int bi, const RecurBridgeHost *w, const RecurPassHost *p)
{
  RecurHistDev h;
  memset(&h, 0, sizeof h);
  h.q_proj = w->q_proj, h.k_proj = w->k_proj, h.q_hor = p->q_hor, h.bias = p->bias;
  h.norm1 = w->norm1, h.norm2 = w->norm2, h.a = w->a, h.b = w->b, h.g1 = p->g1, h.g2 = p->g2;
  h.hc = a->hc, h.d = a->d, h.rank = a->bridge[bi].rank;
  return h;
}

#endif
