/* LFM3's geometry and YaRN stage table parser (osmos/lfm3/forward.h): metadata read and validated against kernel bounds */
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "gguf_meta.h"
#include "osmos/err.h"
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/lfm3/forward.h"

#define ARCH "lfm3"

_Static_assert(LFM3_MAX_LAYERS <= GGUF_META_LIST_MAX, "the readers' buffers");
_Static_assert(LFM3_CONV_TAPS_MAX == Q4X_CONV_TAPS_MAX, "conv taps max aligned");

static bool gqa_apart_ok(int g) { return g == 1 || g == 2 || g == 4 || g == 6 || g == 8; }

bool lfm3_geometry(const Gguf *model, Lfm3Geometry *g, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!model || !g)
    return osmos_fail(err, "%s: no model or geometry", ARCH);
  GgufMeta m = {model, err, NULL, 0};
  memset(g, 0, sizeof *g);
  int ctx = 0;
  if (!meta_text_is(&m, "general.architecture", ARCH) ||
      !meta_uint_in(&m, ARCH ".block_count", 1, LFM3_MAX_LAYERS, &g->n_layers))
    return false;
  const int L = g->n_layers;
  int64_t kv[LFM3_MAX_LAYERS];
  bool sliding[LFM3_MAX_LAYERS];
  size_t n_kv = 0;
  bool ok =
      meta_uint_in(&m, ARCH ".embedding_length", 1, OPS_RMS_ADD_MAX_DIM, &g->n_embd) &&
      (g->n_embd % 32 == 0 || meta_fail(&m, ARCH ".embedding_length", "not a multiple of 32")) &&
      meta_uint_in(&m, ARCH ".feed_forward_length", 1, GGUF_DIM_MAX, &g->n_ff) &&
      (g->n_ff % 32 == 0 || meta_fail(&m, ARCH ".feed_forward_length", "not a multiple of 32")) &&
      meta_uint_in(&m, ARCH ".context_length", 1, OPS_ATTN_MAX_KEYS, &ctx) &&
      meta_real(&m, ARCH ".attention.layer_norm_rms_epsilon", &g->rms_eps) &&
      ((isfinite(g->rms_eps) && g->rms_eps > 0.0f) ||
       meta_fail(&m, ARCH ".attention.layer_norm_rms_epsilon", "must be finite and > 0")) &&
      meta_uint_in(&m, ARCH ".attention.head_count", 1, INT_MAX / LFM3_HEAD_DIM, &g->n_heads) &&
      meta_uint_is(&m, ARCH ".attention.key_length", LFM3_HEAD_DIM) && (g->head_dim = LFM3_HEAD_DIM) &&
      meta_uint_is(&m, ARCH ".attention.value_length", LFM3_HEAD_DIM) &&
      meta_uint_is(&m, ARCH ".rope.dimension_count", LFM3_HEAD_DIM) &&
      meta_rope_base_for(&m, ARCH ".rope.freq_base", LFM3_HEAD_DIM, &g->rope_base) &&
      meta_rope_base_for(&m, ARCH ".rope.freq_base_swa", LFM3_HEAD_DIM, &g->rope_base_swa) &&
      meta_uint_in(&m, ARCH ".attention.sliding_window", 1, OPS_ATTN_MAX_KEYS, &g->window) &&
      meta_uint_in(&m, ARCH ".shortconv.l_cache", 2, GGUF_DIM_MAX, &g->conv_taps) &&
      (g->conv_taps <= LFM3_CONV_TAPS_MAX ||
       meta_fail(&m, ARCH ".shortconv.l_cache", "more taps than the convolution's kernel (LFM3_CONV_TAPS_MAX)")) &&
      meta_ints(&m, ARCH ".attention.head_count_kv", (size_t)L, (size_t)L, kv, &n_kv) &&
      meta_flags(&m, ARCH ".attention.sliding_window_pattern", (size_t)L, sliding);
  for (int l = 0; ok && l < L; l++)
  {
    if (kv[l] < 0 || kv[l] > g->n_heads)
    {
      ok = meta_fail(&m, ARCH ".attention.head_count_kv", "out of range (negative or > head_count)");
      break;
    }
    if (kv[l] == 0)
    {
      ok = !sliding[l] || meta_fail(&m, ARCH ".attention.sliding_window_pattern", "a convolution layer's a window");
      g->kind[l] = LFM3_CONV;
      continue;
    }
    if (!g->n_kv_heads)
      g->n_kv_heads = (int)kv[l];
    ok = (kv[l] == g->n_kv_heads ||
          meta_fail(&m, ARCH ".attention.head_count_kv", "the attention layers' key heads not one count")) &&
         (g->n_heads % g->n_kv_heads == 0 || meta_fail(&m, ARCH ".attention.head_count_kv", "not a heads' divisor")) &&
         (gqa_apart_ok(g->n_heads / g->n_kv_heads) ||
          meta_fail(&m, ARCH ".attention.head_count_kv", "GQA ratio not supported by apart attention (1, 2, 4, 6, 8)"));
    g->kind[l] = sliding[l] ? LFM3_SLIDING : LFM3_FULL;
  }
  ok = ok && (g->n_kv_heads > 0 || meta_fail(&m, ARCH ".attention.head_count_kv", "no attention layer"));
  g->native_ctx = (uint32_t)ctx;
  return ok;
}

/* osmos1.7b's default stage table: native rotation throughout */
const Lfm3Stage lfm3_stages_default[] = {{0, 1}};
const uint32_t lfm3_stages_default_n = sizeof lfm3_stages_default / sizeof lfm3_stages_default[0];

/* (osmos/lfm3/forward.h) "from:factor,from:factor,..." - each a decimal of 32 bits, LFM3_MAX_STAGES at most, nothing
   else: a malformed string refused whole */
bool lfm3_stages_parse(const char *c, Lfm3Stage t[LFM3_MAX_STAGES], uint32_t *n)
{
  if (!c || !t || !n)
    return false;
  uint32_t m = 0;
  for (;;)
  {
    unsigned long long v[2];
    for (int i = 0; i < 2; i++) /* from, then factor: a ':' between them */
    {
      if (*c < '0' || *c > '9')
        return false;
      char *e;
      v[i] = strtoull(c, &e, 10);
      if (v[i] > UINT32_MAX || (i == 0 && *e != ':'))
        return false;
      c = i == 0 ? e + 1 : e;
    }
    if (m == LFM3_MAX_STAGES)
      return false;
    t[m++] = (Lfm3Stage){(uint32_t)v[0], (uint32_t)v[1]};
    if (!*c)
      return *n = m, true;
    if (*c++ != ',')
      return false;
  }
}
