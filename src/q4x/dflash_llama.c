#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/qtype.h"
#include "osmos/q4x/dflash_llama.h"
#include "../model/gguf_meta.h"
#include "osmos/err.h"

/* llama.cpp's DFlash2 GGUF (architecture dflash, its candidate selector: unsloth's and gufo-org's Qwen4-35B-A3B
   drafters) read into Q4xDflash: llama.cpp's keys and names mapped to the roles dflash.c gives
   tools/convert/dflash2_gguf.py's (the names: llama.cpp's gguf-py tensor_mapping and conversion/qwen.py's
   DFlash2DraftModel, MIT; the target_feature key: gufo-org's tools/models/qwen4_35b_a3b/convert_dflash2.py, MIT) */

#define SP(s) "dflash." s
#define MAT (QTYPE_MV | QTYPE_MM) /* a matrix: a decode-sized step's matvec, a prompt's (the taps' fc) matmul */
#define ROWS QTYPE_EMBED          /* the codebooks: a token's row gathered */
#define F32 0                     /* read as its F32 values */
#define T_F32 0
#define NAME_MAX_LEN 64

typedef enum Dim { D_NONE, D_EMBD, D_TAPS, D_Q, D_KV, D_HEAD, D_FF, D_CONV, D_CONV_PROJ, D_RANK, D_VOCAB, D_TWO } Dim;

typedef struct Role
{
  const char *name;
  size_t field;
  uint32_t path;
  Dim dims[3];
} Role;

#define TOP(f) offsetof(Q4xDflash, f)
#define LAY(f) offsetof(Q4xDflashLayer, f)

/* llama.cpp's name -> the role (dflash2_gguf.py's name) */
static const Role tops[] = {
    {"fc.weight", TOP(fc), MAT, {D_TAPS, D_EMBD}},
    {"enc.output_norm.weight", TOP(hidden_norm), F32, {D_EMBD}},       /* hidden_norm.weight */
    {"output_norm.weight", TOP(output_norm), F32, {D_EMBD}},
    {"selector_hidden.weight", TOP(sel_proj), MAT, {D_EMBD, D_RANK}},  /* sel_proj.weight */
    {"selector_predecessor.weight", TOP(sel_pred), ROWS, {D_RANK, D_VOCAB}}, /* sel_pred.weight */
    {"selector_successor.weight", TOP(sel_succ), ROWS, {D_RANK, D_VOCAB}},   /* sel_succ.weight */
};

static const Role layers[] = {
    {"attn_norm.weight", LAY(attn_norm), F32, {D_EMBD}},
    {"attn_q.weight", LAY(q), MAT, {D_EMBD, D_Q}},
    {"attn_k.weight", LAY(k), MAT, {D_EMBD, D_KV}},
    {"attn_v.weight", LAY(v), MAT, {D_EMBD, D_KV}},
    {"attn_output.weight", LAY(out), MAT, {D_Q, D_EMBD}},
    {"attn_q_norm.weight", LAY(q_norm), F32, {D_HEAD}},
    {"attn_k_norm.weight", LAY(k_norm), F32, {D_HEAD}},
    {"ffn_norm.weight", LAY(ffn_norm), F32, {D_EMBD}},
    {"ffn_gate.weight", LAY(gate), MAT, {D_EMBD, D_FF}},
    {"ffn_up.weight", LAY(up), MAT, {D_EMBD, D_FF}},
    {"ffn_down.weight", LAY(down), MAT, {D_FF, D_EMBD}},
    {"attn_conv_base", LAY(attn_conv), F32, {D_EMBD, D_CONV, D_TWO}}, /* attn_conv.weight: [side][tap][hidden] both */
    {"attn_conv_proj.weight", LAY(attn_conv_proj), MAT, {D_EMBD, D_CONV_PROJ}},
    {"ffn_conv_base", LAY(ffn_conv), F32, {D_EMBD, D_CONV, D_TWO}},   /* ffn_conv.weight */
    {"ffn_conv_proj.weight", LAY(ffn_conv_proj), MAT, {D_EMBD, D_CONV_PROJ}},
};

static uint64_t dim(const Q4xDflashGeometry *g, Dim d)
{
  switch (d)
  {
  case D_EMBD: return (uint64_t)g->n_embd;
  case D_TAPS: return (uint64_t)g->n_taps * (uint64_t)g->n_embd;
  case D_Q: return (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  case D_KV: return (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  case D_HEAD: return (uint64_t)g->head_dim;
  case D_FF: return (uint64_t)g->ff;
  case D_CONV: return Q4X_DFLASH_CONV;
  case D_CONV_PROJ: return 2ull * Q4X_DFLASH_CONV * (uint64_t)(g->n_embd / g->conv_group); /* prepare's, finish's */
  case D_RANK: return (uint64_t)g->sel_rank;
  case D_VOCAB: return (uint64_t)g->n_vocab;
  case D_TWO: return 2; /* before and after its block (prepare, finish) */
  default: return 0;
  }
}

static const GgufTensor *claim(const Gguf *g, bool *taken, const Q4xDflashGeometry *geo, const Role *r, const char *name,
                               char *err)
{
  uint64_t want[3];
  int n = 0;
  for (; n < 3 && r->dims[n] != D_NONE; n++)
    want[n] = dim(geo, r->dims[n]);
  return gguf_claim_tensor(g, taken, name, want, n, r->path, 1ull << T_F32, err);
}

/* an integer key in lo .. hi, else `why` */
static bool in(GgufMeta *m, const char *key, int lo, int hi, const char *why, int *out)
{
  int v;
  if (!meta_uint_in(m, key, 0, INT_MAX, &v))
    return false;
  if (v < lo || v > hi)
    return meta_fail(m, key, why);
  *out = v;
  return true;
}

/* a float key, if present, equal to want (a scale the kernels do not apply) */
static bool unit(GgufMeta *m, const char *key, float want, const char *why)
{
  if (!meta_present(m, key))
    return true;
  const GgufKv *kv = meta_find(m, key, GGUF_FLOAT32);
  return kv && (kv->v.f == want || meta_fail(m, key, why));
}

/* a bool key, absent false */
static bool flag(GgufMeta *m, const char *key, bool *out)
{
  *out = false;
  if (!meta_present(m, key))
    return true;
  const GgufKv *kv = meta_find(m, key, GGUF_BOOL);
  return kv && ((*out = kv->v.u != 0), true);
}

bool q4x_dflash_llama_is(const Gguf *g)
{
  const char *arch = g ? gguf_arch(g) : NULL;
  return arch && !strcmp(arch, "dflash") && gguf_tensor(g, "selector_hidden.weight");
}

static bool geometry(const Gguf *gg, const Q4xDflashTarget *t, int feature, Q4xDflashGeometry *g, char *err)
{
  GgufMeta m = {gg, err, NULL, 0};
  int embd = 0, kernel = 0, rot = 0;
  const int valid = t->valid_vocab ? t->valid_vocab : t->n_vocab;
  if (valid < 1 || valid > t->n_vocab)
    return osmos_fail(err, "q4x_dflash_llama_create: target valid_vocab past n_vocab");
  if (!meta_text_is(&m, "general.architecture", "dflash"))
    return false;
  if (!gguf_tensor(gg, "selector_hidden.weight"))
    return osmos_fail(err, "%s: %s", "selector_hidden.weight", "missing: not llama.cpp's DFlash2 (DSpark's file?)");
  if (!in(&m, SP("block_count"), 1, Q4X_DFLASH_MAX_LAYERS, "its layers past Q4X_DFLASH_MAX_LAYERS", &g->n_layers) ||
      !in(&m, SP("embedding_length"), t->n_embd, t->n_embd, "not the target's width", &embd) ||
      !in(&m, SP("feed_forward_length"), 1, INT_MAX, "no width", &g->ff) ||
      !in(&m, SP("attention.head_count"), 1, INT_MAX, "no heads", &g->n_heads) ||
      !in(&m, SP("attention.head_count_kv"), 1, INT_MAX, "no heads", &g->n_kv_heads) ||
      !in(&m, SP("attention.key_length"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM, "not the kernel's head dim (128)",
          &g->head_dim) ||
      !meta_uint_is(&m, SP("attention.value_length"), Q4X_DFLASH_HEAD_DIM) ||
      (meta_present(&m, SP("rope.dimension_count")) &&
       !in(&m, SP("rope.dimension_count"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM,
           "not the head dim (the kernel ropes the whole head)", &rot)) ||
      !in(&m, SP("attention.sliding_window"), 1, Q4X_DFLASH_WINDOW_MAX, "a window past Q4X_DFLASH_WINDOW_MAX",
          &g->window) ||
      !in(&m, SP("block_size"), 2, Q4X_DFLASH_BLOCK_MAX, "a block past Q4X_DFLASH_BLOCK_MAX", &g->block) ||
      !in(&m, "tokenizer.ggml.mask_token_id", 0, valid - 1, "not a token of the vocabulary", &g->mask_token) ||
      !in(&m, SP("conv_kernel_size"), Q4X_DFLASH_CONV, Q4X_DFLASH_CONV, "not the kernel's taps (2)", &kernel) ||
      !in(&m, SP("conv_group_size"), 1, t->n_embd, "no group", &g->conv_group) ||
      !in(&m, SP("selector_rank"), 1, INT_MAX, "no rank", &g->sel_rank) ||
      !in(&m, SP("selector_top_k"), 1, Q4X_DFLASH_TOPK_MAX, "more candidates than Q4X_DFLASH_TOPK_MAX", &g->sel_top_k) ||
      !meta_real(&m, SP("attention.layer_norm_rms_epsilon"), &g->eps) || !meta_real(&m, SP("rope.freq_base"), &g->rope_base))
    return false;
  if (g->n_heads % g->n_kv_heads)
    return meta_fail(&m, SP("attention.head_count_kv"), "the heads not a multiple of it");
  if (embd % g->conv_group)
    return meta_fail(&m, SP("conv_group_size"), "does not divide the width");
  if (g->sel_rank % 32) /* (q4x_df_select's: its codebooks' rows Q8_0, 32 a block) */
    return meta_fail(&m, SP("selector_rank"), "not a multiple of 32 (its codebooks' Q8_0 blocks)");
  if (g->window < g->block) /* (q4x_df_attn's: a block's queries within its window) */
    return meta_fail(&m, SP("attention.sliding_window"), "below the block size");
  if (meta_present(&m, SP("attention.sliding_window_pattern")))
  {
    bool swa[Q4X_DFLASH_MAX_LAYERS];
    if (!meta_flags(&m, SP("attention.sliding_window_pattern"), (size_t)g->n_layers, swa))
      return false;
    for (int l = 0; l < g->n_layers; l++)
      if (!swa[l])
        return meta_fail(&m, SP("attention.sliding_window_pattern"), "a layer not sliding: the kernel windows every one");
  }
  /* scales the kernels do not apply: absent or 1 (llama.cpp writes logit_scale 1 from output_multiplier) */
  if (!unit(&m, SP("logit_scale"), 1.0f, "not 1: the head's logits are not scaled here") ||
      !unit(&m, SP("embedding_scale"), 1.0f, "not 1: the borrowed embedding is not scaled here") ||
      !unit(&m, SP("attention.value_scale"), 1.0f, "not 1: the attention's values are not scaled here"))
    return false;
  int64_t taps[Q4X_MAX_TAPS];
  size_t n = 0;
  if (!meta_ints(&m, SP("target_layers"), 1, Q4X_MAX_TAPS, taps, &n))
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const int64_t out = taps[i] - 1; /* the layer before's output: the house's tap, the checkpoint's id */
    if (out < 0 || out >= t->n_layers || (i && out <= g->taps[i - 1]))
      return meta_fail(&m, SP("target_layers"), "a tap at the embedding or past the target's layers, or out of order");
    g->taps[i] = (int32_t)out;
  }
  g->softcap = 0.0f;
  if (meta_present(&m, SP("final_logit_softcapping")) && !meta_real(&m, SP("final_logit_softcapping"), &g->softcap))
    return false;
  if (!flag(&m, SP("selector_softcap_after_correction"), &g->softcap_after) || !flag(&m, SP("attention.causal"), &g->causal))
    return false;
  if (g->softcap_after && !(g->softcap > 0.0f))
    return meta_fail(&m, SP("selector_softcap_after_correction"), "set without final_logit_softcapping");
  if (feature != Q4X_DF_FEATURE_FILE && feature != Q4X_DF_FEATURE_MEAN && feature != Q4X_DF_FEATURE_HC_MIXED)
    return osmos_fail(err, "q4x_dflash_llama_create: a feature neither mean nor hc_mixed (%d)", feature);
  g->feature = Q4X_DF_FEATURE_MEAN; /* absent: the streams' mean (llama.cpp's Qwen4 target's, gufo's reading) */
  if (meta_present(&m, SP("target_feature")))
  {
    const GgufKv *f = meta_find(&m, SP("target_feature"), GGUF_STRING);
    if (!f)
      return false;
    if (!strcmp(f->v.s, "hc_mixed"))
      g->feature = Q4X_DF_FEATURE_HC_MIXED;
    else if (strcmp(f->v.s, "stream_mean") != 0)
      return meta_fail(&m, SP("target_feature"), "must be stream_mean or hc_mixed");
    if (feature != Q4X_DF_FEATURE_FILE && feature != g->feature) /* (a pack's setting against the file's own) */
      return meta_fail(&m, SP("target_feature"), feature == Q4X_DF_FEATURE_HC_MIXED
                                                      ? "stream_mean, but the drafter's feature given is hc_mixed"
                                                      : "hc_mixed, but the drafter's feature given is mean");
  }
  else if (feature != Q4X_DF_FEATURE_FILE) /* (none recorded: the pack's) */
    g->feature = feature;
  if (g->feature == Q4X_DF_FEATURE_HC_MIXED && g->taps[n - 1] + 1 >= t->n_layers) /* (read in layer taps[i] + 1) */
    return meta_fail(&m, SP("target_feature"), "hc_mixed with a tap at the last layer: no layer after it to mix");
  g->n_taps = (int)n, g->n_embd = embd, g->n_vocab = t->n_vocab, g->valid_vocab = valid, g->final_tap = false;
  g->sel_hidden = true, g->from_anchor = false, g->confidence = false;
  return true;
}

Q4xDflash *q4x_dflash_llama_create(const Gguf *g, const Q4xWeights *target, int feature, char err[OSMOS_ERR])
{
  if (!target)
    return osmos_fail(err, "%s: %s", "q4x_dflash_llama_create", "no drafter or no target"), NULL;
  const Q4xDflashTarget t = {target->geo.n_embd, target->geo.n_vocab, target->geo.n_layers, 0, false};
  return q4x_dflash_llama_create_for(g, &t, feature, err);
}

Q4xDflash *q4x_dflash_llama_create_for(const Gguf *g, const Q4xDflashTarget *target, int feature, char err[OSMOS_ERR])
{
  if (!g || !target)
    return osmos_fail(err, "%s: %s", "q4x_dflash_llama_create", "no drafter or no target"), NULL;
  if (target->final_tap)
    return osmos_fail(err, "%s: %s", "q4x_dflash_llama_create", "a final-norm tap: llama.cpp's layout records none"),
           NULL;
  Q4xDflash *d = calloc(1, sizeof *d);
  bool *taken = calloc(g->n_tensors ? g->n_tensors : 1, sizeof *taken);
  if (!d || !taken)
    return free(d), free(taken), osmos_fail(err, "%s: %s", "q4x_dflash_llama_create", "out of memory"), NULL;
  d->model = g;
  bool ok = geometry(g, target, feature, &d->geo, err);
  for (size_t i = 0; ok && i < sizeof tops / sizeof *tops; i++)
    ok = (*(const GgufTensor **)((char *)d + tops[i].field) = claim(g, taken, &d->geo, &tops[i], tops[i].name, err));
  char name[NAME_MAX_LEN];
  for (int l = 0; ok && l < d->geo.n_layers; l++)
    for (size_t i = 0; ok && i < sizeof layers / sizeof *layers; i++)
    {
      snprintf(name, sizeof name, "blk.%d.%s", l, layers[i].name);
      ok = (*(const GgufTensor **)((char *)&d->layer[l] + layers[i].field) = claim(g, taken, &d->geo, &layers[i], name, err));
    }
  /* (q4x_df_select reads Q8_0 codebook rows alone: hip_q4x_make's check, named here before a forward is built) */
  if (ok && d->sel_pred->type != QTYPE_Q8_0)
    ok = osmos_fail(err, "%s: %s", "selector_predecessor.weight", "not Q8_0 (the selector's codebook rows: the Q8_0 file)");
  if (ok && d->sel_succ->type != QTYPE_Q8_0)
    ok = osmos_fail(err, "%s: %s", "selector_successor.weight", "not Q8_0 (the selector's codebook rows: the Q8_0 file)");
  ok = ok && gguf_check_unclaimed(g, taken, NULL, NULL, "a tensor no role of the drafter takes", err);
  free(taken);
  if (!ok)
    return free(d), NULL;
  return d;
}
