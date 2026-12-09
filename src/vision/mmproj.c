/* osmos/vision/mmproj.h: a projector's GGUF, checked whole */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf_meta.h"
#include "osmos/model/qtype.h"
#include "osmos/vision/mmproj.h"

#define F32_ONLY (1ull << QTYPE_F32)
#define BF16_ONLY (1ull << QTYPE_BF16)

static bool floats3(GgufMeta *m, const char *key, float out[3])
{
  const GgufKv *kv = meta_find(m, key, GGUF_ARRAY);
  if (!kv)
    return false;
  if (kv->item != GGUF_FLOAT32 || kv->n != 3)
    return meta_fail(m, key, "not 3 floats");
  memcpy(out, kv->v.items, 3 * sizeof(float));
  for (int c = 0; c < 3; c++)
    if (!isfinite(out[c]))
      return meta_fail(m, key, "not finite");
  return true;
}

static bool shape(GgufMeta *m, MmprojShape *s)
{
  int e = 0, ff = 0, h = 0, l = 0, p = 0, mg = 0, pd = 0;
  bool deep[MMPROJ_MAX_LAYERS] = {0};
  if (!meta_flag_set(m, "clip.has_vision_encoder") || !meta_text_is(m, "clip.projector_type", MMPROJ_QWEN3VL) ||
      !meta_flag_set(m, "clip.use_gelu") || !meta_uint_in(m, "clip.vision.embedding_length", 16, 8192, &e) ||
      !meta_uint_in(m, "clip.vision.feed_forward_length", 16, 65536, &ff) ||
      !meta_uint_in(m, "clip.vision.block_count", 1, MMPROJ_MAX_LAYERS, &l) ||
      !meta_uint_in(m, "clip.vision.attention.head_count", 1, 256, &h) ||
      !meta_uint_in(m, "clip.vision.patch_size", 1, 64, &p) || !meta_uint_in(m, "clip.vision.spatial_merge_size", 2, 2, &mg) ||
      !meta_uint_in(m, "clip.vision.projection_dim", 16, 65536, &pd) ||
      !meta_real(m, "clip.vision.attention.layer_norm_epsilon", &s->eps) ||
      !floats3(m, "clip.vision.image_mean", s->mean) || !floats3(m, "clip.vision.image_std", s->std))
    return false;
  if (meta_present(m, "clip.vision.is_deepstack_layers"))
  {
    if (!meta_flags(m, "clip.vision.is_deepstack_layers", (size_t)l, deep))
      return false;
    for (int i = 0; i < l; i++)
      if (deep[i])
        return meta_fail(m, "clip.vision.is_deepstack_layers", "a deepstack layer: not supported");
  }
  if (!isfinite(s->eps))
    return meta_fail(m, "clip.vision.attention.layer_norm_epsilon", "not finite");
  for (int c = 0; c < 3; c++)
    if (!(s->std[c] > 0))
      return meta_fail(m, "clip.vision.image_std", "not positive");
  if (e % h || (e / h) % 4)
    return meta_fail(m, "clip.vision.attention.head_count", "a head's dims not a multiple of 4");
  s->n_embd = (uint32_t)e, s->n_ff = (uint32_t)ff, s->n_head = (uint32_t)h, s->head_dim = (uint32_t)(e / h);
  s->n_layer = (uint32_t)l, s->patch = (uint32_t)p, s->merge = (uint32_t)mg, s->proj_dim = (uint32_t)pd;
  return true;
}

typedef struct Claim
{
  Mmproj *m;
  bool *taken;
  char *err;
} Claim;

static const GgufTensor *vec(Claim *c, const char *name, uint64_t n)
{
  return gguf_claim_tensor(c->m->g, c->taken, name, (uint64_t[]){n}, 1, 0, F32_ONLY, c->err);
}

static const GgufTensor *mat(Claim *c, const char *name, uint64_t cols, uint64_t rows)
{
  return gguf_claim_tensor(c->m->g, c->taken, name, (uint64_t[]){cols, rows}, 2, 0, BF16_ONLY, c->err);
}

static bool layer(Claim *c, uint32_t i)
{
  const MmprojShape *s = &c->m->s;
  MmprojLayer *L = &c->m->layer[i];
  char n[12][64];
  static const char *const part[12] = {"ln1.weight",      "ln1.bias",       "attn_qkv.weight", "attn_qkv.bias",
                                       "attn_out.weight", "attn_out.bias",  "ln2.weight",      "ln2.bias",
                                       "ffn_up.weight",   "ffn_up.bias",    "ffn_down.weight", "ffn_down.bias"};
  for (int k = 0; k < 12; k++)
    snprintf(n[k], sizeof n[k], "v.blk.%u.%s", i, part[k]);
  return (L->ln1_w = vec(c, n[0], s->n_embd)) && (L->ln1_b = vec(c, n[1], s->n_embd)) &&
         (L->qkv_w = mat(c, n[2], s->n_embd, 3ull * s->n_embd)) && (L->qkv_b = vec(c, n[3], 3ull * s->n_embd)) &&
         (L->out_w = mat(c, n[4], s->n_embd, s->n_embd)) && (L->out_b = vec(c, n[5], s->n_embd)) &&
         (L->ln2_w = vec(c, n[6], s->n_embd)) && (L->ln2_b = vec(c, n[7], s->n_embd)) &&
         (L->up_w = mat(c, n[8], s->n_embd, s->n_ff)) && (L->up_b = vec(c, n[9], s->n_ff)) &&
         (L->down_w = mat(c, n[10], s->n_ff, s->n_embd)) && (L->down_b = vec(c, n[11], s->n_embd));
}

static bool tensors(Claim *c)
{
  Mmproj *m = c->m;
  MmprojShape *s = &m->s;
  const GgufTensor *pos = gguf_tensor(m->g, "v.position_embd.weight");
  if (!pos || pos->n_dims != 2)
    return osmos_fail(c->err, "v.position_embd.weight: %s", pos ? "of another number of dims" : "missing");
  const uint32_t side = (uint32_t)sqrt((double)pos->dims[1]);
  if (!side || side > 1024 || (uint64_t)side * side != pos->dims[1])
    return osmos_fail(c->err, "v.position_embd.weight: %llu rows, not a square grid", (unsigned long long)pos->dims[1]);
  s->pos_side = side;
  const uint64_t pd[4] = {s->patch, s->patch, 3, s->n_embd};
  const uint64_t wide = 4ull * s->n_embd;
  if (!(m->patch_w0 = gguf_claim_tensor(m->g, c->taken, "v.patch_embd.weight", pd, 4, 0, F32_ONLY, c->err)) ||
      !(m->patch_w1 = gguf_claim_tensor(m->g, c->taken, "v.patch_embd.weight.1", pd, 4, 0, F32_ONLY, c->err)) ||
      !(m->patch_b = vec(c, "v.patch_embd.bias", s->n_embd)) ||
      !(m->pos = gguf_claim_tensor(m->g, c->taken, "v.position_embd.weight",
                                   (uint64_t[]){s->n_embd, (uint64_t)side * side}, 2, 0, F32_ONLY, c->err)))
    return false;
  for (uint32_t i = 0; i < s->n_layer; i++)
    if (!layer(c, i))
      return false;
  return (m->post_w = vec(c, "v.post_ln.weight", s->n_embd)) && (m->post_b = vec(c, "v.post_ln.bias", s->n_embd)) &&
         (m->fc1_w = mat(c, "mm.0.weight", wide, wide)) && (m->fc1_b = vec(c, "mm.0.bias", wide)) &&
         (m->fc2_w = mat(c, "mm.2.weight", wide, s->proj_dim)) && (m->fc2_b = vec(c, "mm.2.bias", s->proj_dim)) &&
         gguf_check_unclaimed(m->g, c->taken, NULL, NULL, "a tensor this projector does not have", c->err);
}

Mmproj *mmproj_create(const char *path, char err[OSMOS_ERR])
{
  Gguf *g = gguf_create(path, err);
  if (!g)
    return NULL;
  Mmproj *m = calloc(1, sizeof *m);
  bool *taken = calloc(g->n_tensors ? g->n_tensors : 1, sizeof *taken);
  if (!m || !taken)
  {
    free(m), free(taken), gguf_destroy(g);
    osmos_fail(err, "mmproj: out of memory");
    return NULL;
  }
  m->g = g;
  const char *arch = gguf_arch(g);
  GgufMeta meta = {g, err, NULL, 0};
  Claim c = {m, taken, err};
  const bool ok = arch && strcmp(arch, "clip") == 0 ? shape(&meta, &m->s) && tensors(&c)
                                                    : osmos_fail(err, "general.architecture %s: not a projector (clip)",
                                                                 arch ? arch : "missing");
  free(taken);
  if (!ok)
  {
    osmos_context(err, "mmproj");
    mmproj_destroy(m);
    return NULL;
  }
  return m;
}

void mmproj_destroy(Mmproj *m)
{
  if (!m)
    return;
  gguf_destroy(m->g);
  free(m);
}
