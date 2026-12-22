/* a projector's GGUF read and checked (osmos/vision/mmproj.h), on files written here (tests/gguf_writer.h): a small
   qwen3vl_merger taken whole, its shape read; each departure refused with its name - another projector, a deepstack
   layer, another GELU, a tensor missing, one extra, a matrix of another type, a head not a multiple of 4, a position
   table not square, another architecture */
#include <stdlib.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/model/qtype.h"
#include "osmos/vision/mmproj.h"

enum
{
  E = 32,
  FF = 48,
  HEADS = 2,
  LAYERS = 2,
  PATCH = 4,
  SIDE = 4,
  PROJ = 24
};

static void kv_key(Buf *w, const char *k, uint32_t type)
{
  str(w, k);
  u32(w, type);
}
static void kv_str(Buf *w, const char *k, const char *v) { kv_key(w, k, GGUF_STRING), str(w, v); }
static void kv_u32(Buf *w, const char *k, uint32_t v) { kv_key(w, k, GGUF_UINT32), u32(w, v); }
static void kv_f32(Buf *w, const char *k, float v) { kv_key(w, k, GGUF_FLOAT32), put(w, &v, 4); }
static void kv_bool(Buf *w, const char *k, uint8_t v) { kv_key(w, k, GGUF_BOOL), put(w, &v, 1); }
static void kv_f32s(Buf *w, const char *k, const float *v, uint64_t n)
{
  kv_key(w, k, GGUF_ARRAY), u32(w, GGUF_FLOAT32), u64(w, n), put(w, v, n * 4);
}
static void kv_bools(Buf *w, const char *k, const uint8_t *v, uint64_t n)
{
  kv_key(w, k, GGUF_ARRAY), u32(w, GGUF_BOOL), u64(w, n), put(w, v, n);
}

typedef struct Variant
{
  const char *arch, *projector, *drop, *extra, *f16;
  uint8_t gelu, deep_last;
  uint32_t heads, pos_rows;
  float eps;
  uint32_t embd;
} Variant;

static Spec spec(const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3)
{
  Spec s = {strdup(name), type, nd, {d0, d1, d2, d3}, 0};
  uint64_t n = 1;
  for (uint32_t i = 0; i < nd; i++)
    n *= s.dims[i];
  s.bytes = n * (type == QTYPE_F32 ? 4 : 2);
  return s;
}

static const char *write_mmproj(const Variant *v)
{
  Buf kv = {0};
  const float mean[3] = {0.5f, 0.5f, 0.5f};
  uint8_t deep[LAYERS] = {0, v->deep_last};
  const uint32_t e = v->embd ? v->embd : E;
  kv_str(&kv, "general.architecture", v->arch);
  kv_bool(&kv, "clip.has_vision_encoder", 1);
  kv_str(&kv, "clip.projector_type", v->projector);
  kv_bool(&kv, "clip.use_gelu", v->gelu);
  kv_u32(&kv, "clip.vision.embedding_length", e);
  kv_u32(&kv, "clip.vision.feed_forward_length", FF);
  kv_u32(&kv, "clip.vision.block_count", LAYERS);
  kv_u32(&kv, "clip.vision.attention.head_count", v->heads);
  kv_u32(&kv, "clip.vision.patch_size", PATCH);
  kv_u32(&kv, "clip.vision.spatial_merge_size", 2);
  kv_u32(&kv, "clip.vision.projection_dim", PROJ);
  kv_f32(&kv, "clip.vision.attention.layer_norm_epsilon", v->eps);
  kv_f32s(&kv, "clip.vision.image_mean", mean, 3);
  kv_f32s(&kv, "clip.vision.image_std", mean, 3);
  kv_bools(&kv, "clip.vision.is_deepstack_layers", deep, LAYERS);
  Spec t[64];
  int n = 0;
  t[n++] = spec("v.patch_embd.weight", QTYPE_F32, 4, PATCH, PATCH, 3, e);
  t[n++] = spec("v.patch_embd.weight.1", QTYPE_F32, 4, PATCH, PATCH, 3, e);
  t[n++] = spec("v.patch_embd.bias", QTYPE_F32, 1, e, 0, 0, 0);
  t[n++] = spec("v.position_embd.weight", QTYPE_F32, 2, e, v->pos_rows, 0, 0);
  for (int l = 0; l < LAYERS; l++)
  {
    char b[64];
#define T(part, type, nd, a, c)                          \
  snprintf(b, sizeof b, "v.blk.%d.%s", l, part);         \
  t[n++] = spec(b, strcmp(b, v->f16 ? v->f16 : "") ? type : QTYPE_F16, nd, a, c, 0, 0);
    T("ln1.weight", QTYPE_F32, 1, e, 0) T("ln1.bias", QTYPE_F32, 1, e, 0)
    T("attn_qkv.weight", QTYPE_BF16, 2, e, 3 * e) T("attn_qkv.bias", QTYPE_F32, 1, 3 * e, 0)
    T("attn_out.weight", QTYPE_BF16, 2, e, e) T("attn_out.bias", QTYPE_F32, 1, e, 0)
    T("ln2.weight", QTYPE_F32, 1, e, 0) T("ln2.bias", QTYPE_F32, 1, e, 0)
    T("ffn_up.weight", QTYPE_BF16, 2, e, FF) T("ffn_up.bias", QTYPE_F32, 1, FF, 0)
    T("ffn_down.weight", QTYPE_BF16, 2, FF, e) T("ffn_down.bias", QTYPE_F32, 1, e, 0)
#undef T
  }
  t[n++] = spec("v.post_ln.weight", QTYPE_F32, 1, e, 0, 0, 0);
  t[n++] = spec("v.post_ln.bias", QTYPE_F32, 1, e, 0, 0, 0);
  t[n++] = spec("mm.0.weight", QTYPE_BF16, 2, 4 * e, 4 * e, 0, 0);
  t[n++] = spec("mm.0.bias", QTYPE_F32, 1, 4 * e, 0, 0, 0);
  t[n++] = spec("mm.2.weight", QTYPE_BF16, 2, 4 * e, PROJ, 0, 0);
  t[n++] = spec("mm.2.bias", QTYPE_F32, 1, PROJ, 0, 0, 0);
  if (v->extra)
    t[n++] = spec(v->extra, QTYPE_F32, 1, e, 0, 0, 0);
  int m = 0;
  for (int i = 0; i < n; i++)
    if (!v->drop || strcmp(t[i].name, v->drop))
      t[m++] = t[i];
    else
      free((char *)t[i].name);
  Buf file = model(t, m, 32, 0, 0, &kv, 15);
  const char *path = write_file("mmproj.gguf", &file);
  for (int i = 0; i < m; i++)
    free((char *)t[i].name);
  free(kv.b), free(file.b);
  return path;
}

static const Variant kGood = {"clip", "qwen3vl_merger", NULL, NULL, NULL, 1, 0, HEADS, SIDE * SIDE, 1e-6f, 0};

static void refused(Variant v, const char *want, const char *what)
{
  char err[OSMOS_ERR] = "";
  Mmproj *m = mmproj_create(write_mmproj(&v), err);
  if (m || !strstr(err, want))
    printf("  %s: %s (wanted \"%s\")\n", what, m ? "taken" : err, want), assert(0);
}

int main(void)
{
  printf("[test_vision_mmproj] start\n");
  assert(mkdtemp(dir));
  char err[OSMOS_ERR] = "";
  Mmproj *m = mmproj_create(write_mmproj(&kGood), err);
  if (!m)
    printf("  the good file: %s\n", err), assert(0);
  const MmprojShape *s = &m->s;
  assert(s->n_embd == E && s->n_ff == FF && s->n_head == HEADS && s->head_dim == E / HEADS && s->n_layer == LAYERS);
  assert(s->patch == PATCH && s->merge == 2 && s->pos_side == SIDE && s->proj_dim == PROJ && s->eps == 1e-6f);
  assert(s->mean[2] == 0.5f && s->std[0] == 0.5f && m->layer[1].down_w && m->fc2_b && m->patch_w1);
  mmproj_destroy(m);
  printf("  qwen3vl_merger: taken whole, its shape read\n");
  Variant v = kGood;
  v.projector = "qwen2vl_merger", refused(v, "clip.projector_type", "another projector");
  v = kGood, v.deep_last = 1, refused(v, "deepstack", "a deepstack layer");
  v = kGood, v.gelu = 0, refused(v, "clip.use_gelu", "another GELU");
  v = kGood, v.drop = "v.blk.1.ffn_down.bias", refused(v, "v.blk.1.ffn_down.bias: missing", "a tensor missing");
  v = kGood, v.extra = "v.blk.0.attn_q.weight", refused(v, "a tensor this projector does not have", "an extra tensor");
  v = kGood, v.f16 = "v.blk.0.attn_qkv.weight", refused(v, "a type its reader does not take", "an F16 matrix");
  v = kGood, v.heads = 16, refused(v, "a multiple of 4", "16 heads of 2 dims");
  v = kGood, v.pos_rows = 15, refused(v, "not a square grid", "a position table of 15 rows");
  v = kGood, v.arch = "llama", refused(v, "not a projector", "another architecture");
  v = kGood, v.eps = -1e-6f, refused(v, "layer_norm_epsilon", "negative layer_norm_epsilon");
  v = kGood, v.embd = 144, v.heads = 1, refused(v, "head_dim", "head_dim > VIT_HEAD_MAX");
  printf("  refused by name: another projector, a deepstack layer, another GELU, a tensor missing, one extra, an F16 "
         "matrix, a head not a multiple of 4, a non-square position table, another architecture\n");
  char path[512];
  snprintf(path, sizeof path, "%s/mmproj.gguf", dir);
  unlink(path);
  rmdir(dir);
  printf("[test_vision_mmproj] ok\n");
  return 0;
}
