#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "gguf_meta.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/mc5/weights.h"

#define ARCH "minicpm5_moe"
#define SIGMOID_GATING 2 /* llama.cpp's expert_gating_func: 1 softmax, 2 sigmoid */

/* the heads q4x_qk and the attention core read: a head 128 wide (key and value), the query heads a multiple of the
   key heads, at most Q4X_GQA_MAX of them a key head; the rope over the whole head */
static bool attention(GgufMeta *m, Mc5Geometry *g)
{
  const bool ok =
      meta_uint_in(m, ARCH ".attention.head_count", 1, INT_MAX / Q4X_QK_HEAD_NARROW, &g->n_heads) &&
      meta_uint_in(m, ARCH ".attention.head_count_kv", 1, g->n_heads, &g->n_kv_heads) &&
      (g->n_heads % g->n_kv_heads == 0 || meta_fail(m, ARCH ".attention.head_count_kv", "not a heads' divisor")) &&
      (g->n_heads / g->n_kv_heads <= Q4X_GQA_MAX ||
       meta_fail(m, ARCH ".attention.head_count_kv", "more query heads a key head than the attention's tile")) &&
      meta_uint_is(m, ARCH ".attention.key_length", Q4X_QK_HEAD_NARROW) && (g->head_dim = Q4X_QK_HEAD_NARROW) &&
      meta_uint_is(m, ARCH ".attention.value_length", (uint64_t)g->head_dim) &&
      meta_uint_is(m, ARCH ".rope.dimension_count", (uint64_t)g->head_dim) && (g->rope_dim = g->head_dim) &&
      meta_rope_base_for(m, ARCH ".rope.freq_base", g->rope_dim, &g->rope_base);
  return ok;
}

/* the MLP: dense first, the MoE after (at least one layer) - the sigmoid router, the picked weights normalized */
static bool mlp(GgufMeta *m, Mc5Geometry *g)
{
  int gating = 0;
  return meta_uint_in(m, ARCH ".leading_dense_block_count", 0, g->n_layers - 1, &g->n_dense) &&
         (!g->n_dense || g->n_ff % 16 == 0 ||
          meta_fail(m, ARCH ".feed_forward_length", "not a multiple of 16 (kernel tile alignment)")) &&
         meta_uint_in(m, ARCH ".expert_count", 1, OPS_MAX_EXPERTS, &g->n_experts) &&
         meta_uint_in(m, ARCH ".expert_used_count", 1, g->n_experts < OPS_MAX_TOPK ? g->n_experts : OPS_MAX_TOPK,
                      &g->n_used) &&
         meta_uint_in(m, ARCH ".expert_feed_forward_length", 1, GGUF_DIM_MAX, &g->ff_exp) &&
         (g->ff_exp % 32 == 0 ||
          meta_fail(m, ARCH ".expert_feed_forward_length", "not a multiple of 32 (Q8_0 block alignment)")) &&
         meta_uint_in(m, ARCH ".expert_shared_count", 1, GGUF_DIM_MAX, &g->n_shexp) &&
         ((uint64_t)g->ff_exp * (uint64_t)g->n_shexp <= (uint64_t)INT_MAX ||
          meta_fail(m, ARCH ".expert_shared_count", "shared expert width overflows 32-bit int")) &&
         meta_uint_in(m, ARCH ".expert_gating_func", 0, GGUF_DIM_MAX, &gating) &&
         (gating == SIGMOID_GATING || meta_fail(m, ARCH ".expert_gating_func", "not the sigmoid router")) &&
         (meta_flag_set(m, ARCH ".expert_weights_norm") ||
          meta_fail(m, ARCH ".expert_weights_norm", "the picked experts' weights not normalized")) &&
         meta_real(m, ARCH ".expert_weights_scale", &g->expert_scale);
}

bool mc5_geometry(const Gguf *model, Mc5Geometry *g, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!model || !g)
    return osmos_fail(err, "mc5_geometry: no model or geometry output");
  GgufMeta m = {model, err, NULL, 0};
  memset(g, 0, sizeof *g);
  int ctx = 0;
  const bool ok = meta_text_is(&m, "general.architecture", ARCH) &&
                  meta_uint_in(&m, ARCH ".block_count", 2, MC5_MAX_LAYERS, &g->n_layers) &&
                  meta_uint_in(&m, ARCH ".embedding_length", 1, OPS_RMS_ADD_MAX_DIM, &g->n_embd) &&
                  (g->n_embd % 32 == 0 ||
                   meta_fail(&m, ARCH ".embedding_length", "not a multiple of 32 (Q8_0 block alignment)")) &&
                  meta_uint_in(&m, ARCH ".feed_forward_length", 1, GGUF_DIM_MAX, &g->n_ff) &&
                  meta_uint_in(&m, ARCH ".context_length", 1, OPS_ATTN_MAX_KEYS, &ctx) &&
                  meta_real(&m, ARCH ".attention.layer_norm_rms_epsilon", &g->rms_eps) && attention(&m, g) &&
                  mlp(&m, g);
  if (!ok)
    return false;
  /* the vocabulary the embedding's rows (no vocab_size key in llama.cpp's minicpm5_moe): its shape checked again by
     its role */
  const GgufTensor *e = gguf_tensor(model, "token_embd.weight");
  if (!e || e->n_dims != 2 || e->dims[0] != (uint64_t)g->n_embd || e->dims[1] < 1 || e->dims[1] > GGUF_DIM_MAX)
    return osmos_fail(err, "%s: %s", "token_embd.weight", "missing, or not n_embd x the vocabulary");
  g->n_vocab = (int)e->dims[1];
  g->native_ctx = (uint32_t)ctx;
  return true;
}
