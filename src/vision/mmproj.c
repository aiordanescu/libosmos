/* osmos/vision/mmproj.h: a projector's GGUF (qwen3vl_merger, pixtral, or muse-glimmer-1.5), checked whole */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf_meta.h"
#include "osmos/gpu/vit_ops.h"
#include "osmos/model/qtype.h"
#include "osmos/vision/mmproj.h"

#define F32_ONLY (1ull << QTYPE_F32)
#define BF16_ONLY (1ull << QTYPE_BF16)
#define MUSE_MAT_PATH (QTYPE_MV | QTYPE_DECODE) /* every mm_tokens_x16 quant type + BF16 (refuses F16/F32) */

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
  int e = 0, ff = 0, h = 0, l = 0, p = 0, mg = 0, pd = 0, isz = 0;
  bool deep[MMPROJ_MAX_LAYERS] = {0};
  if (!meta_flag_set(m, "clip.has_vision_encoder"))
    return false;
  const char *pt_key = meta_present(m, "clip.projector_type") ? "clip.projector_type" : "clip.vision.projector_type";
  const GgufKv *pt = meta_find(m, pt_key, GGUF_STRING);
  if (!pt)
    return false;
  if (strcmp(pt->v.s, MMPROJ_QWEN3VL) == 0)
    s->kind = MMPROJ_KIND_QWEN3VL;
  else if (strcmp(pt->v.s, MMPROJ_PIXTRAL) == 0)
    s->kind = MMPROJ_KIND_PIXTRAL;
  else if (strcmp(pt->v.s, MMPROJ_MUSE) == 0)
    s->kind = MMPROJ_KIND_MUSE;
  else
    return osmos_fail(m->err, "%s: \"%s\", not \"%s\", \"%s\", or \"%s\"", pt_key, pt->v.s, MMPROJ_QWEN3VL,
                      MMPROJ_PIXTRAL, MMPROJ_MUSE);

  if (((s->kind != MMPROJ_KIND_MUSE || meta_present(m, "clip.use_gelu")) && !meta_flag_set(m, "clip.use_gelu")) ||
      !meta_uint_in(m, "clip.vision.embedding_length", 16, 8192, &e) ||
      !meta_uint_in(m, "clip.vision.feed_forward_length", 16, 65536, &ff) ||
      !meta_uint_in(m, "clip.vision.block_count", 1, MMPROJ_MAX_LAYERS, &l) ||
      !meta_uint_in(m, "clip.vision.attention.head_count", 1, 256, &h) ||
      !meta_uint_in(m, "clip.vision.patch_size", 1, 64, &p) ||
      !meta_uint_in(m, "clip.vision.spatial_merge_size", 2, 2, &mg) ||
      !meta_uint_in(m, "clip.vision.projection_dim", 16, 65536, &pd) ||
      !meta_real(m, "clip.vision.attention.layer_norm_epsilon", &s->eps) ||
      !floats3(m, "clip.vision.image_mean", s->mean) || !floats3(m, "clip.vision.image_std", s->std))
    return false;
  if (s->kind == MMPROJ_KIND_PIXTRAL)
  {
    if (!meta_uint_in(m, "clip.vision.image_size", p * mg, 16384, &isz))
      return false;
    if (!meta_real(m, "clip.vision.rope.freq_base", &s->rope_theta))
      return meta_fail(m, "clip.vision.rope.freq_base", "missing or invalid for pixtral");
    s->image_size = (uint32_t)isz;
  }
  else if (s->kind == MMPROJ_KIND_MUSE)
  {
    s->rope_theta = MMPROJ_ROPE_THETA;
    if (meta_present(m, "clip.vision.rope.freq_base") && !meta_real(m, "clip.vision.rope.freq_base", &s->rope_theta))
      return meta_fail(m, "clip.vision.rope.freq_base", "invalid for muse-glimmer-1.5");
    if (meta_present(m, "clip.vision.image_size"))
    {
      if (!meta_uint_in(m, "clip.vision.image_size", p * mg, 16384, &isz))
        return false;
      s->image_size = (uint32_t)isz;
    }
  }
  else
  {
    s->rope_theta = MMPROJ_ROPE_THETA;
    if (meta_present(m, "clip.vision.is_deepstack_layers"))
    {
      if (!meta_flags(m, "clip.vision.is_deepstack_layers", (size_t)l, deep))
        return false;
      for (int i = 0; i < l; i++)
        if (deep[i])
          return meta_fail(m, "clip.vision.is_deepstack_layers", "a deepstack layer: not supported");
    }
  }
  for (int c = 0; c < 3; c++)
    if (!(s->std[c] > 0))
      return meta_fail(m, "clip.vision.image_std", "not positive");
  if (e % h || (e / h) % 4)
    return meta_fail(m, "clip.vision.attention.head_count", "a head's dims not a multiple of 4");
  if (e / h > VIT_HEAD_MAX)
    return meta_fail(m, "clip.vision.attention.head_count", "head_dim past VIT_HEAD_MAX");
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

static const GgufTensor *vec_bf16(Claim *c, const char *name, uint64_t n)
{
  return gguf_claim_tensor(c->m->g, c->taken, name, (uint64_t[]){n}, 1, 0, BF16_ONLY, c->err);
}

static const GgufTensor *mat(Claim *c, const char *name, uint64_t cols, uint64_t rows)
{
  return gguf_claim_tensor(c->m->g, c->taken, name, (uint64_t[]){cols, rows}, 2, 0, BF16_ONLY, c->err);
}

static const GgufTensor *mat_muse(Claim *c, const char *name, uint64_t cols, uint64_t rows)
{
  return gguf_claim_tensor(c->m->g, c->taken, name, (uint64_t[]){cols, rows}, 2, MUSE_MAT_PATH, 0, c->err);
}

static bool pos_grid(Claim *c, uint32_t *side_out)
{
  const GgufTensor *pos = gguf_tensor(c->m->g, "v.position_embd.weight");
  if (!pos || pos->n_dims != 2)
    return osmos_fail(c->err, "v.position_embd.weight: %s", pos ? "of another number of dims" : "missing");
  if (!pos->dims[1] || pos->dims[1] > 1024ull * 1024ull)
    return osmos_fail(c->err, "v.position_embd.weight: %llu rows, not a square grid", (unsigned long long)pos->dims[1]);
  const uint32_t side = (uint32_t)sqrt((double)pos->dims[1]);
  if (!side || side > 1024 || (uint64_t)side * side != pos->dims[1])
    return osmos_fail(c->err, "v.position_embd.weight: %llu rows, not a square grid", (unsigned long long)pos->dims[1]);
  *side_out = side;
  return true;
}

static bool layer_qwen(Claim *c, uint32_t i)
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

static bool layer_pixtral(Claim *c, uint32_t i)
{
  const MmprojShape *s = &c->m->s;
  MmprojLayer *L = &c->m->layer[i];
  char n[7][64];
  static const char *const part[7] = {"ln1.weight",      "attn_qkv.weight", "attn_out.weight", "ln2.weight",
                                      "ffn_gate.weight", "ffn_up.weight",   "ffn_down.weight"};
  for (int k = 0; k < 7; k++)
    snprintf(n[k], sizeof n[k], "v.blk.%u.%s", i, part[k]);
  return (L->ln1_w = vec(c, n[0], s->n_embd)) && (L->qkv_w = mat(c, n[1], s->n_embd, 3ull * s->n_embd)) &&
         (L->out_w = mat(c, n[2], s->n_embd, s->n_embd)) && (L->ln2_w = vec(c, n[3], s->n_embd)) &&
         (L->gate_w = mat(c, n[4], s->n_embd, s->n_ff)) && (L->up_w = mat(c, n[5], s->n_embd, s->n_ff)) &&
         (L->down_w = mat(c, n[6], s->n_ff, s->n_embd));
}

static bool layer_muse(Claim *c, uint32_t i)
{
  const MmprojShape *s = &c->m->s;
  MmprojLayer *L = &c->m->layer[i];
  char n[16][64];
  static const char *const part[16] = {"ln1.weight",      "ln1.bias",        "attn_q.weight",   "attn_q.bias",
                                       "attn_k.weight",   "attn_k.bias",     "attn_v.weight",   "attn_v.bias",
                                       "attn_out.weight", "attn_out.bias",   "ln2.weight",      "ln2.bias",
                                       "ffn_up.weight",   "ffn_up.bias",     "ffn_down.weight", "ffn_down.bias"};
  for (int k = 0; k < 16; k++)
    snprintf(n[k], sizeof n[k], "v.blk.%u.%s", i, part[k]);
  return (L->ln1_w = vec(c, n[0], s->n_embd)) && (L->ln1_b = vec(c, n[1], s->n_embd)) &&
         (L->q_w = mat_muse(c, n[2], s->n_embd, s->n_embd)) && (L->q_b = vec(c, n[3], s->n_embd)) &&
         (L->k_w = mat_muse(c, n[4], s->n_embd, s->n_embd)) && (L->k_b = vec(c, n[5], s->n_embd)) &&
         (L->v_w = mat_muse(c, n[6], s->n_embd, s->n_embd)) && (L->v_b = vec(c, n[7], s->n_embd)) &&
         (L->out_w = mat_muse(c, n[8], s->n_embd, s->n_embd)) && (L->out_b = vec(c, n[9], s->n_embd)) &&
         (L->ln2_w = vec(c, n[10], s->n_embd)) && (L->ln2_b = vec(c, n[11], s->n_embd)) &&
         (L->up_w = mat_muse(c, n[12], s->n_embd, s->n_ff)) && (L->up_b = vec(c, n[13], s->n_ff)) &&
         (L->down_w = mat_muse(c, n[14], s->n_ff, s->n_embd)) && (L->down_b = vec(c, n[15], s->n_embd));
}

static bool tensors_pixtral(Claim *c)
{
  Mmproj *m = c->m;
  const MmprojShape *s = &m->s;
  const uint64_t pd[4] = {s->patch, s->patch, 3, s->n_embd};
  const uint64_t wide = 4ull * s->n_embd;
  if (!(m->patch_w0 = gguf_claim_tensor(m->g, c->taken, "v.patch_embd.weight", pd, 4, 0, F32_ONLY, c->err)) ||
      !(m->pre_w = vec(c, "v.pre_ln.weight", s->n_embd)))
    return false;
  for (uint32_t i = 0; i < s->n_layer; i++)
    if (!layer_pixtral(c, i))
      return false;
  return (m->post_w = vec(c, "v.post_ln.weight", s->n_embd)) &&
         (m->merger_w = mat(c, "mm.patch_merger.weight", wide, s->n_embd)) &&
         (m->fc1_w = mat(c, "mm.0.weight", s->n_embd, s->proj_dim)) &&
         (m->fc2_w = mat(c, "mm.2.weight", s->proj_dim, s->proj_dim)) &&
         (m->img_break = vec_bf16(c, "v.token_embd.img_break", s->proj_dim)) &&
         (m->img_end = vec_bf16(c, "v.token_embd.img_end", s->proj_dim)) &&
         gguf_check_unclaimed(m->g, c->taken, NULL, NULL, "a tensor this projector does not have", c->err);
}

static bool tensors_muse(Claim *c)
{
  Mmproj *m = c->m;
  MmprojShape *s = &m->s;
  if (!pos_grid(c, &s->pos_side))
    return false;
  const GgufTensor *mm0 = gguf_tensor(m->g, "mm.0.weight");
  if (!mm0 || mm0->n_dims != 2 || !mm0->dims[1] || mm0->dims[1] > 65536)
    return osmos_fail(c->err, "mm.0.weight: %s", mm0 ? "of another shape" : "missing");
  s->mm_mid = (uint32_t)mm0->dims[1];
  const uint64_t pd[4] = {s->patch, s->patch, 3, s->n_embd};
  const uint64_t wide = 4ull * s->n_embd;
  if (!(m->patch_w0 = gguf_claim_tensor(m->g, c->taken, "v.patch_embd.weight", pd, 4, 0, F32_ONLY, c->err)) ||
      (gguf_tensor(m->g, "v.patch_embd.weight.1") &&
       !(m->patch_w1 = gguf_claim_tensor(m->g, c->taken, "v.patch_embd.weight.1", pd, 4, 0, F32_ONLY, c->err))) ||
      !(m->pos = gguf_claim_tensor(m->g, c->taken, "v.position_embd.weight",
                                   (uint64_t[]){s->n_embd, (uint64_t)s->pos_side * s->pos_side}, 2, 0, F32_ONLY,
                                   c->err)) ||
      !(m->pre_w = vec(c, "v.pre_ln.weight", s->n_embd)) || !(m->pre_b = vec(c, "v.pre_ln.bias", s->n_embd)))
    return false;
  for (uint32_t i = 0; i < s->n_layer; i++)
    if (!layer_muse(c, i))
      return false;
  return (m->post_w = vec(c, "v.post_ln.weight", s->n_embd)) && (m->post_b = vec(c, "v.post_ln.bias", s->n_embd)) &&
         (m->fc1_w = mat_muse(c, "mm.0.weight", wide, s->mm_mid)) &&
         (m->fc1b_w = mat_muse(c, "mm.1.weight", s->mm_mid, s->mm_mid)) &&
         (m->fc2_w = mat_muse(c, "mm.2.weight", s->mm_mid, s->proj_dim)) &&
         gguf_check_unclaimed(m->g, c->taken, NULL, NULL, "a tensor this projector does not have", c->err);
}

static bool tensors_qwen(Claim *c)
{
  Mmproj *m = c->m;
  MmprojShape *s = &m->s;
  if (!pos_grid(c, &s->pos_side))
    return false;
  const uint64_t pd[4] = {s->patch, s->patch, 3, s->n_embd};
  const uint64_t wide = 4ull * s->n_embd;
  if (!(m->patch_w0 = gguf_claim_tensor(m->g, c->taken, "v.patch_embd.weight", pd, 4, 0, F32_ONLY, c->err)) ||
      !(m->patch_w1 = gguf_claim_tensor(m->g, c->taken, "v.patch_embd.weight.1", pd, 4, 0, F32_ONLY, c->err)) ||
      !(m->patch_b = vec(c, "v.patch_embd.bias", s->n_embd)) ||
      !(m->pos = gguf_claim_tensor(m->g, c->taken, "v.position_embd.weight",
                                   (uint64_t[]){s->n_embd, (uint64_t)s->pos_side * s->pos_side}, 2, 0, F32_ONLY,
                                   c->err)))
    return false;
  for (uint32_t i = 0; i < s->n_layer; i++)
    if (!layer_qwen(c, i))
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
  const bool ok =
      arch && strcmp(arch, "clip") == 0
          ? shape(&meta, &m->s) &&
                (m->s.kind == MMPROJ_KIND_PIXTRAL ? tensors_pixtral(&c)
                 : m->s.kind == MMPROJ_KIND_MUSE  ? tensors_muse(&c)
                                                  : tensors_qwen(&c))
          : osmos_fail(err, "general.architecture %s: not a projector (clip)", arch ? arch : "missing");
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
