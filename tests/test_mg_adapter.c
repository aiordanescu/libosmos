/* the residual-direction adapter (osmos/mg/adapter.h): a file read, each site's unit vector, and every refusal - on a
   two-layer model's post-norms written by hand */
#include <assert.h>
#include <math.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/err.h"
#include "osmos/mg/adapter.h"
#include "osmos/model/qtype.h"

enum { D = 256, L = 2 };

static void kv_str(Buf *w, uint64_t *n, const char *k, const char *v) { str(w, k), u32(w, GGUF_STRING), str(w, v), (*n)++; }
static void kv_f32(Buf *w, uint64_t *n, const char *k, float v)
{
  str(w, k), u32(w, GGUF_FLOAT32), put(w, &v, 4), (*n)++;
}

static Gguf *open_with(const char *name, const Spec *t, int nt, const Buf *kv, uint64_t n_kv, const float *data)
{
  Buf b = model(t, nt, 0, 0, 0, kv, n_kv);
  const size_t bytes = (size_t)nt * D * 4;
  memcpy(b.b + b.len - bytes, data, bytes);
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(write_file(name, &b), err);
  if (!g)
    fprintf(stderr, "  %s: %s\n", name, err);
  assert(g);
  free(b.b);
  return g;
}

typedef struct File
{
  const char *arch, *kind, *type, *tensor;
  float strength;
  uint32_t dim;
  float scale;
} File;

static const File GOOD = {"muse-glimmer", "adapter", "residual-direction", "direction", 1.1f, D, 1.0f};

static void direction(float *r, float scale)
{
  double ss = 0;
  for (int i = 0; i < D; i++)
    r[i] = sinf((float)i * 0.37f) + 0.1f, ss += (double)r[i] * r[i];
  for (int i = 0; i < D; i++)
    r[i] = (float)(r[i] / sqrt(ss)) * scale;
}

static MgAdapter *made(const File *f, const MgWeights *w, char *err)
{
  float r[2 * D];
  direction(r, f->scale), memcpy(r + D, r, sizeof r / 2);
  Buf kv = {0};
  uint64_t n = 0;
  kv_str(&kv, &n, "general.architecture", f->arch);
  kv_str(&kv, &n, "general.type", f->kind);
  kv_str(&kv, &n, "adapter.type", f->type);
  if (!isnan(f->strength))
    kv_f32(&kv, &n, "adapter.strength", f->strength);
  const Spec t[2] = {{f->tensor, QTYPE_F32, 1, {f->dim}, D * 4}, {"another", QTYPE_F32, 1, {D}, D * 4}};
  Gguf *g = open_with("adapter.gguf", t, f->dim == D ? 1 : 2, &kv, n, r);
  MgAdapter *a = mg_adapter_create(g, w, err);
  gguf_destroy(g);
  free(kv.b);
  return a;
}

static void refused(File f, const MgWeights *w, const char *why)
{
  char err[OSMOS_ERR] = "";
  MgAdapter *a = made(&f, w, err);
  if (a || !strstr(err, why))
    fprintf(stderr, "  %s (err \"%s\", wanted \"%s\")\n", a ? "ACCEPTED" : "wrong reason", err, why), exit(1);
}

int main(void)
{
  printf("[test_mg_adapter] start\n");
  assert(mkdtemp(dir));
  float p[2 * L * D];
  for (int s = 0; s < 2 * L; s++)
    for (int i = 0; i < D; i++)
      p[s * D + i] = (i % 3 ? 0.5f : -2.0f) + 0.25f * (float)s;
  const Spec t[2 * L] = {{"blk.0.post_attention_norm.weight", QTYPE_F32, 1, {D}, D * 4},
                         {"blk.0.post_ffw_norm.weight", QTYPE_F32, 1, {D}, D * 4},
                         {"blk.1.post_attention_norm.weight", QTYPE_F32, 1, {D}, D * 4},
                         {"blk.1.post_ffw_norm.weight", QTYPE_F32, 1, {D}, D * 4}};
  Gguf *g = open_with("model.gguf", t, 2 * L, NULL, 0, p);
  MgWeights w = {.geo = {.n_layers = L, .n_embd = D}, .model = g};
  for (int l = 0; l < L; l++)
    w.layer[l].attn_post_norm = gguf_tensor(g, t[2 * l].name), w.layer[l].ffn_post_norm = gguf_tensor(g, t[2 * l + 1].name);

  char err[OSMOS_ERR] = "";
  MgAdapter *a = made(&GOOD, &w, err);
  assert(a && a->n_embd == D && a->n_layers == L && a->strength == 1.1f);
  float r[D];
  direction(r, 1.0f);
  assert(!memcmp(a->rows, r, sizeof r)); /* the embedding's: the direction itself */
  for (int s = 0; s < 2 * L; s++)
  { /* a write y with its part along u gone is, through the post-norm p, at right angles to r */
    const float *u = a->rows + mg_adapter_row(s / 2, (MgSite)(s % 2)) * D, *ps = p + s * D;
    double uu = 0, uy = 0, along = 0, size = 0;
    for (int i = 0; i < D; i++)
      uu += (double)u[i] * u[i], uy += (double)u[i] * cos(i * 1.7);
    for (int i = 0; i < D; i++)
    {
      const double h = (cos(i * 1.7) - uy * u[i]) * ps[i];
      along += h * r[i], size += h * h;
    }
    assert(fabs(uu - 1.0) < 1e-6 && fabs(uy) > 1e-3 && fabs(along) < 1e-6 * sqrt(size));
  }
  mg_adapter_destroy(a);
  mg_adapter_destroy(NULL);

  File f = GOOD;
  f.arch = "qwen3", refused(f, &w, "not a muse-glimmer adapter"), f = GOOD;
  f.kind = "model", refused(f, &w, "not a muse-glimmer adapter"), f = GOOD;
  f.type = "lora", refused(f, &w, "adapter_mg.py"), f = GOOD;
  f.type = "ia3", refused(f, &w, "adapter.type"), f = GOOD;
  f.tensor = "dir", refused(f, &w, "\"direction\""), f = GOOD;
  f.dim = D / 2, refused(f, &w, "\"direction\""), f = GOOD;
  f.scale = 0.5f, refused(f, &w, "unit length"), f = GOOD;
  const float bad[] = {0.0f, -1.0f, 2.5f, INFINITY, NAN}; /* (NAN: none written) */
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
    f.strength = bad[i], refused(f, &w, "adapter.strength"), f = GOOD;
  assert(!mg_adapter_create(NULL, &w, err) && !mg_adapter_create(g, NULL, err));

  gguf_destroy(g);
  memset(p, 0, sizeof p);
  w.model = g = open_with("flat.gguf", t, 2 * L, NULL, 0, p); /* a post-norm of zeros: no direction through it */
  for (int l = 0; l < L; l++)
    w.layer[l].attn_post_norm = gguf_tensor(g, t[2 * l].name), w.layer[l].ffn_post_norm = gguf_tensor(g, t[2 * l + 1].name);
  refused(GOOD, &w, "no length");
  gguf_destroy(g);
  char path[600];
  const char *const files[] = {"adapter.gguf", "model.gguf", "flat.gguf"};
  for (size_t i = 0; i < 3; i++)
    snprintf(path, sizeof path, "%s/%s", dir, files[i]), unlink(path);
  rmdir(dir);
  printf("[test_mg_adapter] passed\n");
  return 0;
}
