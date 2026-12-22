#include <stdio.h>
#include <string.h>

#include "../model/gguf_meta.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/ink2/weights.h"

#define ARCH "inkling2"
#define ARCH_LOOP "inkling2_loop"
#define CTX_MAX (1 << 30)
#define PASSES_MAX 64
#define GATING_SIGMOID 2 /* llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID */
_Static_assert(INK2_MAX_LAYERS <= GGUF_META_LIST_MAX, "the readers' buffers");

static const char *kname(char buf[96], const char *arch, const char *suffix)
{
  snprintf(buf, 96, "%s.%s", arch, suffix);
  return buf;
}

/* a value a slot - one integer, or an array of one a slot (upstream inkling2) or one a physical layer
   (upstream inkling2_loop): each slot's its layer's, every layer's the same (one count implemented) */
static bool slot_uint(GgufMeta *m, const Ink2Geometry *g, const char *arch, bool loop_arch, const char *suffix,
                      int lo, int hi, int *out)
{
  char key[96];
  kname(key, arch, suffix);
  const GgufKv *kv = gguf_kv(m->g, key);
  if (!kv || kv->type != GGUF_ARRAY)
    return meta_uint_in(m, key, lo, hi, out);
  const int n_want = loop_arch ? g->n_layers : g->n_slots;
  int64_t v[INK2_MAX_LAYERS];
  size_t n = 0;
  if (!meta_ints(m, key, (size_t)n_want, (size_t)n_want, v, &n))
    return false;
  for (int s = 0; s < n_want; s++)
  {
    if (v[s] != v[ink2_slot_layer(g, s)])
      return meta_fail(m, key, "a slot's value not its layer's");
    if (v[s] != v[0])
      return meta_fail(m, key, "not the same in every layer: one count implemented");
  }
  if (v[0] < lo || v[0] > hi)
    return meta_fail(m, key, "out of range");
  *out = (int)v[0];
  return true;
}

/* the sliding layers a flag a slot (or a layer on inkling2_loop), a slot's its layer's; at least one full (the log
   scaling and the long relative bias are theirs) */
static bool slot_flags(GgufMeta *m, Ink2Geometry *g, const char *arch, bool loop_arch)
{
  char key[96];
  kname(key, arch, "attention.sliding_window_pattern");
  const int n_want = loop_arch ? g->n_layers : g->n_slots;
  bool sw[INK2_MAX_LAYERS] = {0};
  int full = 0;
  if (!meta_flags(m, key, (size_t)n_want, sw))
    return false;
  for (int s = 0; s < n_want; s++)
    if (sw[s] != sw[ink2_slot_layer(g, s)])
      return meta_fail(m, key, "a slot another kind than its layer");
  for (int l = 0; l < g->n_layers; l++)
    g->sliding[l] = sw[l], full += !sw[l];
  return full || meta_fail(m, key, "every layer sliding: no full layer");
}

/* the loop (unsloth's keys: inkling2.num_loops, inkling2.loop.*): block_count its slots, the core whole attn_res
   blocks within the layers. none: the slots the layers */
static bool loop(GgufMeta *m, Ink2Geometry *g)
{
  Ink2Loop *p = &g->loop;
  if (!meta_present(m, ARCH ".num_loops"))
    return g->n_layers = g->n_slots, true;
  if (!meta_uint_in(m, ARCH ".num_loops", 2, PASSES_MAX, &p->passes) ||
      !meta_uint_in(m, ARCH ".loop.core_start", 1, g->n_slots, &p->start) ||
      !meta_uint_in(m, ARCH ".loop.core_end", p->start + 1, g->n_slots, &p->end) ||
      !meta_uint_in(m, ARCH ".loop.gate_rank", 1, GGUF_DIM_MAX, &p->gate_rank))
    return false;
  const int more = (p->passes - 1) * (p->end - p->start);
  if (more >= g->n_slots)
    return meta_fail(m, ARCH ".block_count", "fewer slots than the passes after the first need");
  g->n_layers = g->n_slots - more;
  if (p->end > g->n_layers)
    return meta_fail(m, ARCH ".loop.core_end", "past the layers");
  if (p->start % g->res_block || p->end % g->res_block)
    return meta_fail(m, p->start % g->res_block ? ARCH ".loop.core_start" : ARCH ".loop.core_end",
                     "not on an attn_res block's edge");
  return true;
}

/* upstream llama.cpp's inkling2_loop: block_count is the physical layers; loop.{count,start,end,gate_rank,varying}
   define the core passes, expanding n_slots = n_layers + (passes - 1) * core */
static bool loop_upstream(GgufMeta *m, Ink2Geometry *g)
{
  Ink2Loop *p = &g->loop;
  if (!meta_uint_in(m, ARCH_LOOP ".loop.count", 2, PASSES_MAX, &p->passes) ||
      !meta_uint_in(m, ARCH_LOOP ".loop.start", 1, g->n_layers, &p->start) ||
      !meta_uint_in(m, ARCH_LOOP ".loop.end", p->start + 1, g->n_layers, &p->end) ||
      !meta_uint_in(m, ARCH_LOOP ".loop.gate_rank", 1, GGUF_DIM_MAX, &p->gate_rank))
    return false;
  if (meta_present(m, ARCH_LOOP ".loop.varying"))
  {
    const GgufKv *v = meta_find(m, ARCH_LOOP ".loop.varying", GGUF_BOOL);
    if (!v)
      return false;
    if (v->v.u != 0)
      return meta_fail(m, ARCH_LOOP ".loop.varying", "a variable loop: not what this build implements");
  }
  if (p->start % g->res_block || p->end % g->res_block)
    return meta_fail(m, p->start % g->res_block ? ARCH_LOOP ".loop.start" : ARCH_LOOP ".loop.end",
                     "not on an attn_res block's edge");
  const int64_t slots = (int64_t)g->n_layers + (int64_t)(p->passes - 1) * (int64_t)(p->end - p->start);
  if (slots > INK2_MAX_LAYERS)
    return meta_fail(m, ARCH_LOOP ".loop.count", "cache slots past this build's limit");
  g->n_slots = (int)slots;
  return true;
}

/* the router: sigmoid scores, the picked ones' weights normalized - what the MoE implements, nothing else */
static bool router(GgufMeta *m, Ink2Geometry *g)
{
  return meta_uint_is(m, ARCH ".expert_gating_func", GATING_SIGMOID) &&
         (meta_flag_set(m, ARCH ".expert_weights_norm") ||
          meta_fail(m, ARCH ".expert_weights_norm", "not set: the picked experts' weights not normalized")) &&
         meta_real(m, ARCH ".expert_weights_scale", &g->route_scale);
}

/* unsloth's Inkling-2-Small keys: the sliding layers a flag a layer, the relative bias's sizes and clips their own
   names, q's and k's clip one threshold; the router's sigmoid and normalized weights the architecture's (no keys) - a
   full layer's extent theirs, a sliding layer's its window's (rel_extent_swa: refused if not) */
static bool unsloth_small_keys(GgufMeta *m, Ink2Geometry *g)
{
  int ext_swa = 0;
  g->keys = INK2_KEYS_UNSLOTH_SMALL;
  const bool ok = slot_flags(m, g, ARCH, false) && meta_uint_in(m, ARCH ".unpadded_vocab_size", 1, GGUF_DIM_MAX, &g->n_vocab) &&
         meta_uint_in(m, ARCH ".d_rel", 1, GGUF_DIM_MAX, &g->d_rel) &&
         meta_uint_in(m, ARCH ".rel_extent", 1, CTX_MAX, &g->rel_extent) &&
         meta_uint_in(m, ARCH ".rel_extent_swa", 1, CTX_MAX, &ext_swa) &&
         (ext_swa == g->window || meta_fail(m, ARCH ".rel_extent_swa", "not the sliding window's")) &&
         meta_uint_in(m, ARCH ".log_scaling_n_floor", 1, CTX_MAX, &g->log_floor) &&
         meta_real(m, ARCH ".log_scaling_alpha", &g->log_alpha) && meta_real(m, ARCH ".qk_clip_threshold", &g->q_clip) &&
         meta_real(m, ARCH ".rel_clip_threshold", &g->rel_clip) &&
         meta_uint_in(m, ARCH ".shortconv_kernel", 2, INK2_CONV_TAPS_MAX, &g->conv) &&
         meta_real(m, ARCH ".expert_weights_scale", &g->route_scale) &&
         meta_real(m, ARCH ".mlp_gate_softcap", &g->gate_softcap) &&
         meta_real(m, ARCH ".mlp_up_softcap", &g->up_softcap) &&
         (meta_flag_set(m, ARCH ".attn_res_normalize_values") ||
          meta_fail(m, ARCH ".attn_res_normalize_values", "not set: attn_res's values not normalized")) &&
         (meta_flag_set(m, ARCH ".value_norm") || meta_fail(m, ARCH ".value_norm", "not set: v not normalized"));
  g->k_clip = g->q_clip;
  return ok;
}

/* upstream llama.cpp's keys (unsloth's Inkling-2-Mini inkling2 and upstream inkling2_loop): the relative bias's sizes,
   the log scale and the clips under attention., q's and k's clip one; the MoE's activation SiTU, its betas the softcaps
   (beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb)); the router's sigmoid and normalized weights, the normalized
   values the architecture's (no keys); no RoPE; one head width for the sliding and the full layers */
static bool upstream_keys(GgufMeta *m, Ink2Geometry *g, const char *arch, bool loop_arch)
{
  char k[96];
  g->keys = loop_arch ? INK2_KEYS_UPSTREAM_LOOP : INK2_KEYS_UPSTREAM;
  const bool ok = slot_flags(m, g, arch, loop_arch) &&
         meta_uint_in(m, kname(k, arch, "vocab_size_unpadded"), 1, GGUF_DIM_MAX, &g->n_vocab) &&
         meta_uint_in(m, kname(k, arch, "attention.relative_length"), 1, GGUF_DIM_MAX, &g->d_rel) &&
         meta_uint_in(m, kname(k, arch, "attention.relative_extent"), 1, CTX_MAX, &g->rel_extent) &&
         meta_uint_in(m, kname(k, arch, "attention.log_scale_floor"), 1, CTX_MAX, &g->log_floor) &&
         meta_real(m, kname(k, arch, "attention.log_scale_alpha"), &g->log_alpha) &&
         meta_real(m, kname(k, arch, "attention.qk_clip"), &g->q_clip) &&
         meta_real(m, kname(k, arch, "attention.relative_clip"), &g->rel_clip) &&
         meta_uint_in(m, kname(k, arch, "shortconv.l_cache"), 2, INK2_CONV_TAPS_MAX, &g->conv) &&
         meta_real(m, kname(k, arch, "activation.situ_beta"), &g->gate_softcap) &&
         meta_real(m, kname(k, arch, "activation.situ_linear_beta"), &g->up_softcap) &&
         meta_real(m, kname(k, arch, "expert_weights_scale"), &g->route_scale) &&
         (!meta_present(m, kname(k, arch, "rope.dimension_count")) ||
          meta_uint_is(m, kname(k, arch, "rope.dimension_count"), 0)) &&
         (!meta_present(m, kname(k, arch, "attention.key_length_swa")) ||
          meta_uint_is(m, kname(k, arch, "attention.key_length_swa"), (uint64_t)g->head_dim)) &&
         (!meta_present(m, kname(k, arch, "attention.value_length_swa")) ||
          meta_uint_is(m, kname(k, arch, "attention.value_length_swa"), (uint64_t)g->head_dim));
  g->k_clip = g->q_clip;
  return ok;
}

static bool ours(GgufMeta *m, Ink2Geometry *g);

static bool gqa_ratio_ok(int ratio)
{
  return ratio == 1 || ratio == 2 || ratio == 3 || ratio == 4 || ratio == 6 || ratio == 8;
}

bool ink2_geometry(const Gguf *model, Ink2Geometry *g, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!model || !g)
    return osmos_fail(err, "ink2_geometry: no model or geometry");
  GgufMeta m = {model, err, NULL, 0};
  memset(g, 0, sizeof *g);
  const GgufKv *ak = meta_find(&m, "general.architecture", GGUF_STRING);
  if (!ak)
    return false;
  const bool loop_arch = !strcmp(ak->v.s, ARCH_LOOP);
  if (!loop_arch && strcmp(ak->v.s, ARCH))
    return meta_fail(&m, "general.architecture", "a value this build does not run");
  const char *arch = loop_arch ? ARCH_LOOP : ARCH;
  char k[96];
  int ctx = 0;
  if (loop_arch)
  {
    if (!meta_uint_in(&m, kname(k, arch, "block_count"), 1, INK2_MAX_LAYERS, &g->n_layers) ||
        !meta_uint_in(&m, kname(k, arch, "attn_res.block_size"), 1, g->n_layers, &g->res_block) ||
        !loop_upstream(&m, g))
      return false;
  }
  else
  {
    if (!meta_uint_in(&m, ARCH ".block_count", 1, INK2_MAX_LAYERS, &g->n_slots) ||
        !meta_uint_in(&m, ARCH ".attn_res.block_size", 1, g->n_slots, &g->res_block) || !loop(&m, g))
      return false;
  }
  const bool common =
      meta_uint_in(&m, kname(k, arch, "embedding_length"), 1, GGUF_DIM_MAX, &g->n_embd) &&
      meta_uint_in(&m, kname(k, arch, "context_length"), 1, CTX_MAX, &ctx) &&
      meta_real(&m, kname(k, arch, "attention.layer_norm_rms_epsilon"), &g->rms_eps) &&
      slot_uint(&m, g, arch, loop_arch, "attention.head_count", 1, GGUF_DIM_MAX, &g->n_heads) &&
      slot_uint(&m, g, arch, loop_arch, "attention.head_count_kv", 1, g->n_heads, &g->n_kv_heads) &&
      (g->n_heads % g->n_kv_heads == 0 ||
       meta_fail(&m, kname(k, arch, "attention.head_count_kv"), "not a heads' divisor")) &&
      (gqa_ratio_ok(g->n_heads / g->n_kv_heads) ||
       meta_fail(&m, kname(k, arch, "attention.head_count_kv"), "GQA ratio not implemented by attention kernels")) &&
      meta_uint_in(&m, kname(k, arch, "attention.key_length"), INK2_MAX_HEAD, INK2_MAX_HEAD, &g->head_dim) &&
      meta_uint_is(&m, kname(k, arch, "attention.value_length"), (uint64_t)g->head_dim) &&
      meta_uint_in(&m, kname(k, arch, "attention.sliding_window"), ATTN_TILE, INK2_MAX_EXTENT, &g->window) &&
      (g->window % ATTN_TILE == 0 ||
       meta_fail(&m, kname(k, arch, "attention.sliding_window"), "not a multiple of ATTN_TILE")) &&
      (g->res_block <= g->n_layers || meta_fail(&m, kname(k, arch, "attn_res.block_size"), "past the layers")) &&
      ((g->n_layers + g->res_block - 1) / g->res_block + 1 <= INK2_MAX_RES ||
       meta_fail(&m, kname(k, arch, "attn_res.block_size"), "attn_res states past INK2_MAX_RES")) &&
      meta_uint_in(&m, kname(k, arch, "expert_count"), 1, Q4X_EXPERTS_MAX, &g->n_experts) &&
      meta_uint_in(&m, kname(k, arch, "expert_used_count"), 1,
                   g->n_experts < OPS_MAX_TOPK ? g->n_experts : OPS_MAX_TOPK, &g->n_used) &&
      meta_uint_in(&m, kname(k, arch, "expert_feed_forward_length"), 1, GGUF_DIM_MAX, &g->ff_exp) &&
      meta_real(&m, kname(k, arch, "final_logit_softcapping"), &g->logit_softcap);
  const bool ok = common &&
                  (loop_arch || meta_present(&m, ARCH ".attention.relative_length")
                       ? upstream_keys(&m, g, arch, loop_arch)
                   : meta_present(&m, ARCH ".d_rel") ? unsloth_small_keys(&m, g)
                                                     : ours(&m, g)) &&
                  (g->d_rel == ATTN_REL || meta_fail(&m, "d_rel", "not ATTN_REL (16)")) &&
                  (g->rel_extent <= INK2_MAX_EXTENT || meta_fail(&m, "rel_extent", "past INK2_MAX_EXTENT"));
  g->native_ctx = (uint32_t)ctx;
  return ok;
}

/* the sliding layers a list; the rest full - at least one */
static bool kinds(GgufMeta *m, Ink2Geometry *g)
{
  int n = 0;
  if (!meta_layers(m, ARCH ".attention.sliding_layers", g->n_layers, g->sliding, &n))
    return false;
  return n < g->n_layers || meta_fail(m, ARCH ".attention.sliding_layers", "every layer sliding: no full layer");
}

/* ink2_ref_gguf.py's keys */
static bool ours(GgufMeta *m, Ink2Geometry *g)
{
  g->keys = INK2_KEYS_OURS;
  return meta_uint_in(m, ARCH ".vocab_size", 1, GGUF_DIM_MAX, &g->n_vocab) && kinds(m, g) &&
      meta_uint_in(m, ARCH ".attention.relative_dim", 1, GGUF_DIM_MAX, &g->d_rel) &&
      meta_uint_in(m, ARCH ".attention.relative_extent", 1, CTX_MAX, &g->rel_extent) &&
      meta_uint_in(m, ARCH ".attention.log_scaling_floor", 1, CTX_MAX, &g->log_floor) &&
      meta_real(m, ARCH ".attention.log_scaling_alpha", &g->log_alpha) &&
      meta_real(m, ARCH ".attention.q_clip", &g->q_clip) && meta_real(m, ARCH ".attention.k_clip", &g->k_clip) &&
      meta_real(m, ARCH ".attention.relative_clip", &g->rel_clip) &&
      meta_uint_in(m, ARCH ".conv_kernel", 2, INK2_CONV_TAPS_MAX, &g->conv) &&
      router(m, g) && meta_real(m, ARCH ".expert_gate_softcap", &g->gate_softcap) &&
      meta_real(m, ARCH ".expert_up_softcap", &g->up_softcap);
}
