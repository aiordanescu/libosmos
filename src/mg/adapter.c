/* a residual-direction adapter read, and its unit vector at every site that writes into the residual stream */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/mg/adapter.h"
#include "osmos/model/qtype.h"
#include "osmos/model/tensor.h"

#define KIND "residual-direction"
#define UNIT_SLACK 1e-3 /* |r|^2 of a unit vector rounded to F32, with room */

static bool text_is(const Gguf *g, const char *key, const char *want)
{
  const GgufKv *kv = gguf_kv(g, key);
  return kv && kv->type == GGUF_STRING && !strcmp(kv->v.s, want);
}

static bool read_strength(const Gguf *g, float *out, char *err)
{
  const GgufKv *kv = gguf_kv(g, "adapter.strength");
  if (!kv || kv->type != GGUF_FLOAT32 || !isfinite(kv->v.f) || !(kv->v.f > 0.0) || kv->v.f > MG_ADAPTER_STRENGTH_MAX)
    return osmos_fail(err, "adapter.strength: missing, or not a float above 0 and at most %g",
                      (double)MG_ADAPTER_STRENGTH_MAX);
  *out = (float)kv->v.f;
  return true;
}

static bool read_direction(const Gguf *g, int n_embd, float *r, char *err)
{
  const GgufTensor *t = gguf_tensor(g, "direction");
  if (!t || g->n_tensors != 1 || t->type != QTYPE_F32 || t->n_dims != 1 || t->dims[0] != (uint64_t)n_embd)
    return osmos_fail(err, "an adapter's one tensor is \"direction\", F32 of the model's %d values", n_embd);
  if (!tensor_read(g, t, r))
    return osmos_fail(err, "direction: its file's read failed");
  double ss = 0.0;
  for (int i = 0; i < n_embd; i++)
    ss += (double)r[i] * (double)r[i];
  return fabs(ss - 1.0) <= UNIT_SLACK || osmos_fail(err, "direction: not of unit length");
}

/* u = r p / |r p| */
static bool site_row(const Gguf *model, const GgufTensor *post_norm, const float *r, int n_embd, float *u, char *err)
{
  if (!tensor_read(model, post_norm, u))
    return osmos_fail(err, "%s: its file's read failed", post_norm->name);
  double ss = 0.0;
  for (int i = 0; i < n_embd; i++)
  {
    u[i] *= r[i];
    ss += (double)u[i] * (double)u[i];
  }
  if (!isfinite(ss) || !(ss > 0.0))
    return osmos_fail(err, "%s: leaves the adapter's direction no length", post_norm->name);
  const double inv = 1.0 / sqrt(ss);
  for (int i = 0; i < n_embd; i++)
    u[i] = (float)((double)u[i] * inv);
  return true;
}

void mg_adapter_destroy(MgAdapter *a)
{
  if (!a)
    return;
  free(a->rows);
  free(a);
}

MgAdapter *mg_adapter_create(const Gguf *file, const MgWeights *w, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!file || !w)
    return osmos_fail(err, "mg_adapter_create: no file or weights"), NULL;
  if (!text_is(file, "general.architecture", "muse-glimmer") || !text_is(file, "general.type", "adapter"))
    return osmos_fail(err, "not a muse-glimmer adapter"), NULL;
  if (text_is(file, "adapter.type", "lora"))
    return osmos_fail(err, "a LoRA file: tools/install/adapter_mg.py makes a " KIND " adapter of it"), NULL;
  if (!text_is(file, "adapter.type", KIND))
    return osmos_fail(err, "adapter.type: not \"" KIND "\""), NULL;
  const int D = w->geo.n_embd, L = w->geo.n_layers;
  MgAdapter *a = calloc(1, sizeof *a);
  if (!a || !(a->rows = malloc((size_t)mg_adapter_rows(L) * (size_t)D * sizeof *a->rows)))
    return mg_adapter_destroy(a), osmos_fail(err, "out of memory"), NULL;
  a->n_embd = D, a->n_layers = L;
  bool ok = read_strength(file, &a->strength, err) && read_direction(file, D, a->rows, err);
  for (int l = 0; ok && l < L; l++)
    ok = site_row(w->model, w->layer[l].attn_post_norm, a->rows, D,
                  a->rows + (size_t)mg_adapter_row(l, MG_SITE_ATTN) * (size_t)D, err) &&
         site_row(w->model, w->layer[l].ffn_post_norm, a->rows, D,
                  a->rows + (size_t)mg_adapter_row(l, MG_SITE_FFN) * (size_t)D, err);
  if (!ok)
    return mg_adapter_destroy(a), NULL;
  return a;
}
