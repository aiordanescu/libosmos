#include <math.h>
#include <stdio.h>
#include <string.h>

#include "gguf_meta.h"
#include "osmos/err.h"
#include "osmos/hy4/weights.h"

#define ARCH "hy_v4_flash"
#define CTX_MAX (1 << 30)
#define SIGMOID_GATING 2 /* llama.cpp's expert_gating_func: 1 softmax, 2 sigmoid */
#define HY4_GEO_MAX_EMBD 9984      /* hc_dot_kernel LDS: 2*4*(4*D/32)*4 + 9*256*4 <= 48 KiB (multiple of 32) */
#define HY4_GEO_MAX_HEADS 128      /* HY4_MAX_HEADS */
#define HY4_GEO_MAX_LATENT 512     /* HY4_MLA_MAX_LATENT */
#define HY4_GEO_MAX_KEYS 4096      /* HY4_MLA_MAX_KEYS */
#define HY4_GEO_MAX_IX_HEADS 16    /* hy4.hip ix_score* */
#define HY4_GEO_MAX_IX_DIM 128     /* hy4.hip kIxDim */
#define HY4_GEO_MAX_IX_POOL 8      /* hy4.hip kIxPoolMax */
#define HY4_GEO_MAX_EXPERTS 1024   /* OPS_MAX_EXPERTS */
#define HY4_GEO_MAX_USED 16        /* OPS_MAX_TOPK */
#define HY4_GEO_MAX_ENGRAM_DIM 128 /* hy4.hip kRowThreads */
#define HY4_GEO_MAX_NGRAM 3        /* HY4_STATE_HISTORY + 1 */
_Static_assert(HY4_MAX_LAYERS <= GGUF_META_LIST_MAX, "the readers' buffers");

static bool rope_base_ok(float base, int rope_dim)
{
  if (!(base > 0.0f) || !isfinite(base))
    return false;
  const float p = powf(base, (float)(rope_dim - 2) / (float)rope_dim);
  return p > 0.0f && isfinite(p) && isfinite(1.0f / p);
}

/* a float a layer, at least n of them and at most blocks (the list covers block_count: trunk and nextn layers) */
static bool floats(GgufMeta *m, const char *key, int n, int blocks, float *out)
{
  const GgufKv *k = meta_find(m, key, GGUF_ARRAY);
  if (!k)
    return false;
  if (k->item != GGUF_FLOAT32 || k->n < (uint64_t)n || k->n > (uint64_t)blocks)
    return meta_fail(m, key, "not a float a layer");
  for (int i = 0; i < n; i++)
  {
    const float v = ((const float *)k->v.items)[i];
    if (!isfinite(v) || !(v > 0.0f))
      return meta_fail(m, key, "a clamp not a positive finite float");
    out[i] = v;
  }
  return true;
}

/* a layer's heads, the attention kinds and the indexer's layers: a sliding layer's window, a sparse one's indexer -
   one or the other, every trunk layer */
static bool layer_kinds(GgufMeta *m, Hy4Geometry *g, int blocks)
{
  int64_t heads[HY4_MAX_LAYERS];
  bool sliding[HY4_MAX_LAYERS], indexed[HY4_MAX_LAYERS];
  size_t n = 0;
  if (!meta_ints(m, ARCH ".attention.head_count", (size_t)blocks, (size_t)blocks, heads, &n) ||
      !meta_flags(m, ARCH ".attention.sliding_window_pattern", (size_t)blocks, sliding))
    return false;
  const GgufKv *ix = meta_find(m, ARCH ".attention.indexer.types", GGUF_ARRAY);
  if (!ix)
    return false;
  if (ix->item != GGUF_BOOL || ix->n < (uint64_t)g->n_layers || ix->n > (uint64_t)blocks)
    return meta_fail(m, ARCH ".attention.indexer.types", "not a flag a trunk layer");
  for (int l = 0; l < g->n_layers; l++)
  {
    indexed[l] = ((const uint8_t *)ix->v.items)[l] != 0;
    if (heads[l] < 1 || heads[l] > HY4_GEO_MAX_HEADS ||
        (uint64_t)heads[l] * (uint64_t)g->v_dim > (uint64_t)GGUF_DIM_MAX ||
        (uint64_t)heads[l] * (uint64_t)(g->nope_dim + g->rope_dim) > (uint64_t)GGUF_DIM_MAX)
      return meta_fail(m, ARCH ".attention.head_count", "a layer's heads out of range");
    if (indexed[l] == sliding[l])
      return meta_fail(m, ARCH ".attention.indexer.types", "a layer both sliding and indexed, or neither");
    g->n_heads[l] = (int)heads[l];
    g->sliding[l] = sliding[l];
  }
  return true;
}

static bool engram(GgufMeta *m, Hy4Geometry *g)
{
  int pad = 0;
  if (!meta_layers(m, ARCH ".ple.layers", g->n_layers, g->engram, &g->n_engram) ||
      !meta_uint_in(m, ARCH ".ple.ngram_size", 2, HY4_GEO_MAX_NGRAM, &g->engram_ngram) ||
      !meta_uint_in(m, ARCH ".ple.heads_per_ngram", 1, HY4_MAX_ENGRAM_COLS, &g->engram_heads) ||
      !meta_uint_in(m, ARCH ".embedding_length_per_layer_input", 1, HY4_GEO_MAX_ENGRAM_DIM, &g->engram_dim) ||
      !meta_uint_in(m, ARCH ".engram.pad_token_id", 0, g->n_vocab - 1, &pad))
    return false;
  if ((uint64_t)(g->engram_ngram - 1) * (uint64_t)g->engram_heads > HY4_MAX_ENGRAM_COLS)
    return meta_fail(m, ARCH ".ple.heads_per_ngram", "engram columns exceed HY4_MAX_ENGRAM_COLS");
  if (g->n_engram < 1 || g->n_engram > HY4_MAX_ENGRAM)
    return meta_fail(m, ARCH ".ple.layers", "no Engram layer, or more than this build keeps");
  g->engram_pad = pad;
  return true;
}

bool hy4_geometry(const Gguf *model, Hy4Geometry *g, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!model || !g)
    return osmos_fail(err, "hy4_geometry: no model or geometry");
  GgufMeta m = {model, err, NULL, 0};
  memset(g, 0, sizeof *g);
  int blocks = 0, ctx = 0, key = 0, key_mla = 0, gating = 0;
  if (!meta_text_is(&m, "general.architecture", ARCH) ||
      !meta_uint_in(&m, ARCH ".block_count", 2, HY4_MAX_LAYERS, &blocks) ||
      (meta_present(&m, ARCH ".nextn_predict_layers") &&
       !meta_uint_in(&m, ARCH ".nextn_predict_layers", 0, blocks - 1, &g->n_nextn)))
    return false;
  g->n_layers = blocks - g->n_nextn;
  const bool ok =
      meta_uint_in(&m, ARCH ".embedding_length", 1, HY4_GEO_MAX_EMBD, &g->n_embd) &&
      meta_uint_in(&m, ARCH ".vocab_size", 1, GGUF_DIM_MAX, &g->n_vocab) &&
      meta_uint_in(&m, ARCH ".feed_forward_length", 1, GGUF_DIM_MAX, &g->n_ff) &&
      meta_uint_in(&m, ARCH ".context_length", 1, CTX_MAX, &ctx) &&
      meta_real(&m, ARCH ".attention.layer_norm_rms_epsilon", &g->rms_eps) &&
      meta_uint_in(&m, ARCH ".hyper_connection.count", HY4_MAX_HC, HY4_MAX_HC, &g->hc) &&
      (((uint64_t)g->hc * (uint64_t)g->n_embd) % 32 == 0 ||
       meta_fail(&m, ARCH ".embedding_length", "hc * embedding_length not a multiple of 32")) &&
      meta_real(&m, ARCH ".hyper_connection.epsilon", &g->hc_eps) &&
      meta_real(&m, ARCH ".hyper_connection.magnitude", &g->hc_magnitude) &&
      /* MLA: one latent geometry, the cache's row the latent and its rope (MQA: one KV head) */
      meta_uint_is(&m, ARCH ".attention.head_count_kv", 1) &&
      meta_uint_in(&m, ARCH ".attention.q_lora_rank", 1, GGUF_DIM_MAX, &g->q_lora) &&
      meta_uint_in(&m, ARCH ".attention.kv_lora_rank", 64, HY4_GEO_MAX_LATENT, &g->kv_lora) &&
      (g->kv_lora % 64 == 0 || meta_fail(&m, ARCH ".attention.kv_lora_rank", "not a multiple of 64")) &&
      meta_uint_in(&m, ARCH ".rope.dimension_count", 4, HY4_GEO_MAX_ROPE, &g->rope_dim) &&
      (g->rope_dim % 4 == 0 || meta_fail(&m, ARCH ".rope.dimension_count", "not a multiple of 4")) &&
      meta_uint_in(&m, ARCH ".attention.key_length", 1, GGUF_DIM_MAX, &key) &&
      (key == g->kv_lora + g->rope_dim || meta_fail(&m, ARCH ".attention.key_length", "not the latent and its rope")) &&
      meta_uint_is(&m, ARCH ".attention.value_length", (uint64_t)g->kv_lora) &&
      meta_uint_in(&m, ARCH ".attention.key_length_mla", g->rope_dim + 1, GGUF_DIM_MAX, &key_mla) &&
      meta_uint_in(&m, ARCH ".attention.value_length_mla", 8, GGUF_DIM_MAX, &g->v_dim) &&
      (g->v_dim % 8 == 0 || meta_fail(&m, ARCH ".attention.value_length_mla", "not a multiple of 8")) &&
      (g->nope_dim = key_mla - g->rope_dim) > 0 &&
      (g->nope_dim % 32 == 0 || meta_fail(&m, ARCH ".attention.key_length_mla", "nope_dim not a multiple of 32")) &&
      ((g->nope_dim + g->rope_dim) % 8 == 0 ||
       meta_fail(&m, ARCH ".attention.key_length_mla", "nope_dim + rope_dim not a multiple of 8")) &&
      meta_uint_in(&m, ARCH ".attention.sliding_window", 1, HY4_GEO_MAX_KEYS, &g->window) &&
      meta_real(&m, ARCH ".rope.freq_base", &g->rope_base) &&
      (rope_base_ok(g->rope_base, g->rope_dim) ||
       meta_fail(&m, ARCH ".rope.freq_base", "out of range (frequencies underflow)")) &&
      meta_real(&m, ARCH ".rope.freq_base_swa", &g->rope_base_swa) &&
      (rope_base_ok(g->rope_base_swa, g->rope_dim) ||
       meta_fail(&m, ARCH ".rope.freq_base_swa", "out of range (frequencies underflow)")) &&
      layer_kinds(&m, g, blocks) &&
      /* the indexer: its queries' and keys' rope on their last rope_dim dims; a pooled group dividing its keys */
      meta_uint_in(&m, ARCH ".attention.indexer.head_count", 1, HY4_GEO_MAX_IX_HEADS, &g->ix_heads) &&
      meta_uint_in(&m, ARCH ".attention.indexer.key_length", g->rope_dim, HY4_GEO_MAX_IX_DIM, &g->ix_dim) &&
      (g->ix_dim % 32 == 0 || meta_fail(&m, ARCH ".attention.indexer.key_length", "not a multiple of 32")) &&
      meta_uint_in(&m, ARCH ".attention.indexer.top_k", 4, HY4_GEO_MAX_KEYS, &g->ix_topk) &&
      meta_uint_in(&m, ARCH ".attention.indexer.kpool", 2,
                   g->ix_topk < HY4_GEO_MAX_IX_POOL ? g->ix_topk : HY4_GEO_MAX_IX_POOL, &g->ix_pool) &&
      ((g->ix_pool & (g->ix_pool - 1)) == 0 ||
       meta_fail(&m, ARCH ".attention.indexer.kpool", "not a power of two")) &&
      (g->ix_topk % g->ix_pool == 0 ||
       meta_fail(&m, ARCH ".attention.indexer.kpool", "a pooled group not dividing the indexer's keys")) &&
      (g->ix_topk / g->ix_pool >= 2 ||
       meta_fail(&m, ARCH ".attention.indexer.top_k", "fewer than two pooled groups")) &&
      /* the MLP: dense first, the latent MoE after - sigmoid routing, the picked weights normalized */
      meta_uint_in(&m, ARCH ".leading_dense_block_count", 0, g->n_layers, &g->n_dense) &&
      meta_uint_in(&m, ARCH ".expert_count", 1, HY4_GEO_MAX_EXPERTS, &g->n_experts) &&
      meta_uint_in(&m, ARCH ".expert_used_count", 1,
                   g->n_experts < HY4_GEO_MAX_USED ? g->n_experts : HY4_GEO_MAX_USED, &g->n_used) &&
      meta_uint_in(&m, ARCH ".expert_feed_forward_length", 1, GGUF_DIM_MAX, &g->ff_exp) &&
      meta_uint_in(&m, ARCH ".expert_latent_length", 1, GGUF_DIM_MAX, &g->latent) &&
      meta_uint_in(&m, ARCH ".expert_shared_count", 1, GGUF_DIM_MAX, &g->n_shexp) &&
      ((uint64_t)g->ff_exp * (uint64_t)g->n_shexp <= (uint64_t)GGUF_DIM_MAX ||
       meta_fail(&m, ARCH ".expert_shared_count", "shared expert width overflows")) &&
      meta_uint_in(&m, ARCH ".expert_gating_func", 0, GGUF_DIM_MAX, &gating) &&
      (gating == SIGMOID_GATING || meta_fail(&m, ARCH ".expert_gating_func", "not the sigmoid router")) &&
      (meta_flag_set(&m, ARCH ".expert_weights_norm") ||
       meta_fail(&m, ARCH ".expert_weights_norm", "the picked experts' weights not normalized")) &&
      meta_real(&m, ARCH ".expert_weights_scale", &g->expert_scale) &&
      floats(&m, ARCH ".swiglu_clamp_exp", g->n_layers, blocks, g->clamp) &&
      engram(&m, g);
  if (!ok)
    return false;
  g->native_ctx = (uint32_t)ctx;
  return true;
}
