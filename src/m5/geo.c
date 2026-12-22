#include <math.h>
#include <string.h>

#include "../model/gguf_meta.h"
#include "m5_geo.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"

/* Mistral 5 GGUF metadata reader (m5_geo.h): fail-closed validation of all dimensions and hybrid block layout */

#define ARCH "mistral5"
#define DIM_MAX 65536
#define CTX_MAX 4194304
#define VOCAB_MAX 1048576

static bool read_bool(GgufMeta *m, const char *key, bool *out)
{
  const GgufKv *kv = meta_find(m, key, GGUF_BOOL);
  if (!kv)
    return false;
  *out = kv->v.u != 0;
  return true;
}

static bool parse_layout(GgufMeta *m, M5Geometry *g)
{
  const GgufKv *mix = meta_find(m, ARCH ".block_mixer", GGUF_STRING);
  const GgufKv *ffn = meta_find(m, ARCH ".block_ffn", GGUF_STRING);
  if (!mix || !ffn)
    return false;
  if ((int)strlen(mix->v.s) != g->n_layers)
    return meta_fail(m, ARCH ".block_mixer", "length does not match block_count");
  if ((int)strlen(ffn->v.s) != g->n_layers)
    return meta_fail(m, ARCH ".block_ffn", "length does not match block_count");
  g->n_gdp = g->n_dsa = g->n_moe = g->n_dense = 0;
  for (int i = 0; i < g->n_layers; i++)
  {
    const char mc = mix->v.s[i], fc = ffn->v.s[i];
    if (mc == 'M')
    {
      g->is_gdp[i] = true;
      g->gdp_idx[i] = g->n_gdp++;
      g->dsa_idx[i] = -1;
    }
    else if (mc == '*')
    {
      g->is_gdp[i] = false;
      g->gdp_idx[i] = -1;
      g->dsa_idx[i] = g->n_dsa++;
    }
    else
      return meta_fail(m, ARCH ".block_mixer", "expected only 'M' (GDP) or '*' (DSA)");

    if (fc == '.')
      g->ffn_kind[i] = M5_FFN_NONE, g->moe_idx[i] = -1;
    else if (fc == '-')
      g->ffn_kind[i] = M5_FFN_DENSE, g->moe_idx[i] = -1, g->n_dense++;
    else if (fc == 'E')
      g->ffn_kind[i] = M5_FFN_MOE, g->moe_idx[i] = g->n_moe++;
    else
      return meta_fail(m, ARCH ".block_ffn", "expected only '.' (none), '-' (dense), or 'E' (MoE)");
  }
  return true;
}

bool m5_geo_read(const Gguf *model, M5Geometry *g, char err[OSMOS_ERR])
{
  memset(g, 0, sizeof *g);
  osmos_clear(err);
  if (!model)
    return osmos_fail(err, "no model");
  const char *arch = gguf_arch(model);
  if (!arch || strcmp(arch, ARCH) != 0)
    return osmos_fail(err, "general.architecture %s: not %s", arch ? arch : "missing", ARCH);

  GgufMeta m = {model, err, NULL, 0};
  int ctx = 0;
  if (!meta_uint_in(&m, ARCH ".block_count", 1, M5_MAX_LAYERS, &g->n_layers) ||
      !meta_uint_in(&m, ARCH ".embedding_length", 32, DIM_MAX, &g->n_embd) ||
      !meta_uint_in(&m, ARCH ".context_length", 1, CTX_MAX, &ctx) ||
      !meta_uint_in(&m, ARCH ".vocab_size", 1, VOCAB_MAX, &g->n_vocab) ||
      !meta_real(&m, ARCH ".attention.layer_norm_rms_epsilon", &g->rms_eps) || !parse_layout(&m, g) ||
      !meta_uint_in(&m, ARCH ".wide_residual.streams", 1, M5_MAX_STREAMS, &g->n_streams) ||
      !meta_real(&m, ARCH ".wide_residual.max_forget", &g->max_forget) ||
      !meta_uint_in(&m, ARCH ".attention.head_count", 1, 256, &g->n_heads) ||
      !meta_uint_in(&m, ARCH ".attention.head_count_kv", 1, 64, &g->n_kv_heads) ||
      !meta_uint_in(&m, ARCH ".attention.key_length", 32, 1024, &g->head_dim) ||
      !meta_uint_is(&m, ARCH ".attention.value_length", (uint64_t)g->head_dim) ||
      !meta_uint_in(&m, ARCH ".dsa.topk", 1, CTX_MAX, &g->ix_topk) ||
      !meta_uint_in(&m, ARCH ".dsa.head_count", 1, 64, &g->ix_heads) ||
      !meta_uint_in(&m, ARCH ".dsa.head_dim", 32, 512, &g->ix_dim) ||
      !meta_real(&m, ARCH ".dsa.norm_eps", &g->ix_eps) ||
      !read_bool(&m, ARCH ".dsa.fp8_kv_cache", &g->fp8_kv_cache) ||
      !meta_uint_in(&m, ARCH ".gdp.qk_head_count", 1, 256, &g->gdp_qk_heads) ||
      !meta_uint_in(&m, ARCH ".gdp.v_head_count", 1, 256, &g->gdp_v_heads) ||
      !meta_uint_in(&m, ARCH ".gdp.qk_head_dim", 16, 512, &g->gdp_qk_dim) ||
      !meta_uint_in(&m, ARCH ".gdp.v_head_dim", 16, 512, &g->gdp_v_dim) ||
      !meta_uint_in(&m, ARCH ".gdp.conv_kernel", 2, M5_MAX_CONV, &g->gdp_conv) ||
      !meta_uint_in(&m, ARCH ".gdp.num_householder", 1, M5_MAX_HOUSEHOLDER, &g->gdp_householder) ||
      !meta_uint_in(&m, ARCH ".feed_forward_length", 32, DIM_MAX, &g->n_ff) ||
      !meta_real(&m, ARCH ".ffn.clamp_scale", &g->clamp_scale) ||
      !meta_uint_in(&m, ARCH ".expert_count", 1, OPS_MAX_EXPERTS, &g->n_experts) ||
      !meta_uint_in(&m, ARCH ".expert_used_count", 1, OPS_MAX_TOPK, &g->n_used) ||
      !meta_uint_in(&m, ARCH ".expert_feed_forward_length", 32, DIM_MAX, &g->ff_exp) ||
      !meta_uint_in(&m, ARCH ".expert_shared_count", 1, 16, &g->n_shared) ||
      !meta_uint_in(&m, ARCH ".expert_latent_dim", 32, DIM_MAX, &g->latent_dim) ||
      !meta_real(&m, ARCH ".expert_weights_scale", &g->routed_scale) ||
      !meta_uint_in(&m, ARCH ".mtp.layer_count", 0, 1, &g->mtp_layers) ||
      !meta_uint_in(&m, ARCH ".mtp.depth", 0, M5_MTP_MAX_DEPTH, &g->mtp_depth) ||
      !read_bool(&m, ARCH ".mtp.dsa.fp8_kv_cache", &g->mtp_fp8_kv))
    return false;

  /* Optional backward-compatible Mistral 5.1 / Flash metadata (defaults preserve v0.32.0 Nano GGUFs) */
  g->gdp_decay_min = -INFINITY;
  if (meta_present(&m, ARCH ".gdp.decay_lower_bound"))
  {
    const GgufKv *kv = gguf_kv(model, ARCH ".gdp.decay_lower_bound");
    if (!kv || (kv->type != GGUF_FLOAT32 && kv->type != GGUF_FLOAT64))
      return meta_fail(&m, ARCH ".gdp.decay_lower_bound", "expected float");
    const float v = (float)kv->v.f;
    if (!isfinite(v))
      return meta_fail(&m, ARCH ".gdp.decay_lower_bound", "must be finite");
    g->gdp_decay_min = v;
  }
  g->router_logit_bias = false;
  if (meta_present(&m, ARCH ".moe.router_bias_space"))
  {
    const GgufKv *kv = meta_find(&m, ARCH ".moe.router_bias_space", GGUF_STRING);
    if (!kv)
      return false;
    if (strcmp(kv->v.s, "score") == 0)
      g->router_logit_bias = false;
    else if (strcmp(kv->v.s, "logit") == 0)
      g->router_logit_bias = true;
    else
      return meta_fail(&m, ARCH ".moe.router_bias_space", "expected \"score\" or \"logit\"");
  }
  g->mtp_shortcut_moe = true;
  if (meta_present(&m, ARCH ".mtp.shortcut_moe") && !read_bool(&m, ARCH ".mtp.shortcut_moe", &g->mtp_shortcut_moe))
    return false;

  g->native_ctx = (uint32_t)ctx;
  if (g->n_embd % 32 || g->latent_dim % 32 || g->ff_exp % 32 || g->n_ff % 32)
    return osmos_fail(err, ARCH ": embedding, latent, and FFN widths must be multiples of 32");
  if (g->n_heads % g->n_kv_heads)
    return osmos_fail(err, ARCH ".attention.head_count: not a multiple of head_count_kv");
  if (g->n_kv_heads != 1)
    return osmos_fail(err, ARCH ".attention.head_count_kv: sparse MQA expects 1 KV head");
  if (g->fp8_kv_cache && g->head_dim % M5_KV_FP8_GROUP)
    return osmos_fail(err, ARCH ".attention.key_length: not a multiple of FP8 KV group size 128");
  if (g->gdp_qk_heads != g->gdp_v_heads)
    return osmos_fail(err, ARCH ".gdp: qk_head_count and v_head_count must match");
  if (g->n_used > g->n_experts)
    return osmos_fail(err, ARCH ".expert_used_count: exceeds expert_count");
  if (g->max_forget > 1.0f)
    return osmos_fail(err, ARCH ".wide_residual.max_forget: exceeds 1");
  if (g->mtp_layers > 0 && g->mtp_depth < 1)
    return osmos_fail(err, ARCH ".mtp.depth: must be >= 1 when mtp.layer_count > 0");
  return true;
}

bool m5_geo_kernels_ok(const M5Geometry *g, char err[OSMOS_ERR])
{
  if (!g)
    return osmos_fail(err, "m5: no geometry");
  if ((g->n_heads != M5_KERNEL_HEADS && g->n_heads != M5_KERNEL_HEADS_MAX) || g->head_dim != M5_KERNEL_HEAD_DIM)
    return osmos_fail(err, ARCH ".attention: %d heads of %d (the kernels run %d or %d of %d)", g->n_heads,
                      g->head_dim, M5_KERNEL_HEADS, M5_KERNEL_HEADS_MAX, M5_KERNEL_HEAD_DIM);
  if (g->ix_dim != M5_KERNEL_IX_DIM || g->ix_heads > M5_KERNEL_IX_HEADS)
    return osmos_fail(err, ARCH ".dsa: %d heads of %d (the kernels run at most %d of %d)", g->ix_heads, g->ix_dim,
                      M5_KERNEL_IX_HEADS, M5_KERNEL_IX_DIM);
  if (g->ix_topk > M5_KERNEL_TOPK)
    return osmos_fail(err, ARCH ".dsa.topk %d: past the kernels' %d", g->ix_topk, M5_KERNEL_TOPK);
  if (g->n_gdp && (g->gdp_qk_dim != M5_KERNEL_GDP_K || g->gdp_v_dim != M5_KERNEL_GDP_V))
    return osmos_fail(err, ARCH ".gdp: head dims %d / %d (the kernels run %d / %d)", g->gdp_qk_dim, g->gdp_v_dim,
                      M5_KERNEL_GDP_K, M5_KERNEL_GDP_V);
  if (g->n_moe && (g->n_experts < 1 || g->n_experts > OPS_MAX_EXPERTS || g->n_used < 1 || g->n_used > OPS_MAX_TOPK))
    return osmos_fail(err, ARCH ".moe: %d experts / top-%d past router kernel bounds (%d / %d)", g->n_experts,
                      g->n_used, OPS_MAX_EXPERTS, OPS_MAX_TOPK);
  return true;
}
