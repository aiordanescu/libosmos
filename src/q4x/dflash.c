#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/q4x/dflash.h"
#include "../model/gguf_meta.h"
#include "osmos/err.h"

/* DFlash2's GGUF (tools/convert/dflash2_gguf.py) read and checked: its keys against the target and its kernels' fixed
   shapes, its tensors each a role (q4x_weights_create's checks), none left over */

#define KEY(s) "dflash2." s
#define MAT (QTYPE_MV | QTYPE_MM) /* a matrix: a decode-sized step's matvec, a prompt's (the taps' fc) matmul */
#define ROWS QTYPE_EMBED          /* the codebooks: a token's row gathered */
#define F32 0                     /* read as its F32 values */
#define T_F32 0
#define NAME_MAX_LEN 64

typedef enum Dim { D_NONE, D_EMBD, D_TAPS, D_Q, D_KV, D_HEAD, D_FF, D_CONV, D_CONV_PROJ, D_RANK, D_VOCAB, D_TWO, D_ONE, D_CONF } Dim;

typedef struct Role
{
  const char *name;
  size_t field;
  uint32_t path;
  Dim dims[3];
} Role;

#define TOP(f) offsetof(Q4xDflash, f)
#define LAY(f) offsetof(Q4xDflashLayer, f)

static const Role tops[] = {
    {"fc.weight", TOP(fc), MAT, {D_TAPS, D_EMBD}},        {"hidden_norm.weight", TOP(hidden_norm), F32, {D_EMBD}},
    {"output_norm.weight", TOP(output_norm), F32, {D_EMBD}}, {"sel_proj.weight", TOP(sel_proj), MAT, {D_EMBD, D_RANK}},
    {"sel_pred.weight", TOP(sel_pred), ROWS, {D_RANK, D_VOCAB}}, {"sel_succ.weight", TOP(sel_succ), ROWS, {D_RANK, D_VOCAB}},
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
    {"attn_conv.weight", LAY(attn_conv), F32, {D_EMBD, D_CONV, D_TWO}},
    {"attn_conv_proj.weight", LAY(attn_conv_proj), MAT, {D_EMBD, D_CONV_PROJ}},
    {"ffn_conv.weight", LAY(ffn_conv), F32, {D_EMBD, D_CONV, D_TWO}},
    {"ffn_conv_proj.weight", LAY(ffn_conv_proj), MAT, {D_EMBD, D_CONV_PROJ}},
};

/* DSpark's (llama.cpp's architecture dflash): its matrices BF16 - any type the GPU decodes (the family holds them in
   its own format), its markov head's rows a row gather's, no convolutions */
#define DECODED QTYPE_DECODE
static const Role sp_tops[] = {
    {"fc.weight", TOP(fc), DECODED, {D_TAPS, D_EMBD}},          {"enc.output_norm.weight", TOP(hidden_norm), F32, {D_EMBD}},
    {"output_norm.weight", TOP(output_norm), F32, {D_EMBD}},    {"markov_w1.weight", TOP(sel_pred), ROWS, {D_RANK, D_VOCAB}},
    {"markov_w2.weight", TOP(sel_succ), ROWS, {D_RANK, D_VOCAB}}, {"conf_proj.weight", TOP(conf_proj), DECODED, {D_CONF, D_ONE}},
    {"conf_proj.bias", TOP(conf_bias), F32, {D_ONE}},
};

static const Role sp_layers[] = {
    {"attn_norm.weight", LAY(attn_norm), F32, {D_EMBD}},       {"attn_q.weight", LAY(q), DECODED, {D_EMBD, D_Q}},
    {"attn_k.weight", LAY(k), DECODED, {D_EMBD, D_KV}},        {"attn_v.weight", LAY(v), DECODED, {D_EMBD, D_KV}},
    {"attn_output.weight", LAY(out), DECODED, {D_Q, D_EMBD}},  {"attn_q_norm.weight", LAY(q_norm), F32, {D_HEAD}},
    {"attn_k_norm.weight", LAY(k_norm), F32, {D_HEAD}},        {"ffn_norm.weight", LAY(ffn_norm), F32, {D_EMBD}},
    {"ffn_gate.weight", LAY(gate), DECODED, {D_EMBD, D_FF}},   {"ffn_up.weight", LAY(up), DECODED, {D_EMBD, D_FF}},
    {"ffn_down.weight", LAY(down), DECODED, {D_FF, D_EMBD}},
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
  case D_ONE: return 1;
  case D_CONF: return (uint64_t)g->n_embd + (uint64_t)g->sel_rank; /* [h ; the markov row of the previous token] */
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

#define SP(s) "dflash." s

/* DSpark's keys (llama.cpp's dflash.*): its taps the layers' inputs (one past the house's outputs), no window in the
   file (the forward's), its markov rank its rows', a block drafted from the anchor, a confidence head - both required */
static bool dspark_geometry(const Gguf *gg, const Q4xDflashTarget *t, int valid, Q4xDflashGeometry *g, char *err)
{
  GgufMeta m = {gg, err, NULL, 0};
  int embd = 0;
  if (!in(&m, SP("block_count"), 1, Q4X_DFLASH_MAX_LAYERS, "its layers past Q4X_DFLASH_MAX_LAYERS", &g->n_layers) ||
      !in(&m, SP("embedding_length"), t->n_embd, t->n_embd, "not the target's width", &embd) ||
      !in(&m, SP("feed_forward_length"), 1, INT_MAX, "no width", &g->ff) ||
      !in(&m, SP("attention.head_count"), 1, INT_MAX, "no heads", &g->n_heads) ||
      !in(&m, SP("attention.head_count_kv"), 1, INT_MAX, "no heads", &g->n_kv_heads) ||
      !in(&m, SP("attention.key_length"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM, "not the kernel's head dim (128)",
          &g->head_dim) ||
      !meta_uint_is(&m, SP("attention.value_length"), Q4X_DFLASH_HEAD_DIM) ||
      !in(&m, SP("block_size"), 2, Q4X_DFLASH_BLOCK_MAX, "a block past Q4X_DFLASH_BLOCK_MAX", &g->block) ||
      !in(&m, "tokenizer.ggml.mask_token_id", 0, valid - 1, "not a token of the vocabulary", &g->mask_token) ||
      !meta_real(&m, SP("attention.layer_norm_rms_epsilon"), &g->eps) || !meta_real(&m, SP("rope.freq_base"), &g->rope_base))
    return false;
  if (!meta_flag_set(&m, SP("sample_from_anchor")))
    return meta_fail(&m, SP("sample_from_anchor"), "false or missing: this build drafts from the anchor alone");
  if (!meta_flag_set(&m, SP("has_confidence_head")))
    return meta_fail(&m, SP("has_confidence_head"), "false or missing: this build reads DSpark's confidence head");
  if (g->n_heads % g->n_kv_heads)
    return meta_fail(&m, SP("attention.head_count_kv"), "the heads not a multiple of it");
  const GgufTensor *w1 = gguf_tensor(gg, "markov_w1.weight");
  if (w1 && w1->n_dims == 2 && w1->dims[1] != (uint64_t)t->n_vocab)
    return osmos_fail(err, "%s: %s", "markov_w1.weight", "its markov head not the target's vocabulary");
  g->sel_rank = w1 && w1->n_dims == 2 && w1->dims[0] <= INT_MAX ? (int)w1->dims[0] : 0;
  if (!g->sel_rank || g->sel_rank % 32) /* (q4x_df_select's: its rows Q8_0, 32 a block) */
    return osmos_fail(err, "%s: %s", "markov_w1.weight", "missing, or its rank not a multiple of 32");
  int64_t taps[Q4X_MAX_TAPS];
  size_t n = 0;
  if (!meta_ints(&m, SP("target_layers"), 1, Q4X_MAX_TAPS, taps, &n))
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const int64_t out = taps[i] - 1; /* the layer before's output: the house's tap */
    if (out < 0 || out >= t->n_layers || (i && out <= g->taps[i - 1]))
      return meta_fail(&m, SP("target_layers"), "a tap at the embedding or past the target's layers, or out of order");
    g->taps[i] = (int32_t)out;
  }
  g->n_taps = (int)n, g->n_embd = embd, g->n_vocab = t->n_vocab, g->valid_vocab = valid, g->final_tap = false;
  g->window = Q4X_DFLASH_WINDOW_MAX, g->conv_group = 0, g->sel_top_k = Q4X_DFLASH_TOPK_MAX;
  g->sel_hidden = false, g->from_anchor = true, g->confidence = true, g->softcap = 0.0f, g->softcap_after = false;
  g->causal = false, g->feature = Q4X_DF_FEATURE_MEAN;
  return true;
}

static bool geometry(const Gguf *gg, const Q4xDflashTarget *t, Q4xDflashGeometry *g, char *err)
{
  GgufMeta m = {gg, err, NULL, 0};
  int embd = 0, vocab = 0, target_layers = 0, kernel = 0;
  const int valid = t->valid_vocab ? t->valid_vocab : t->n_vocab;
  if (valid < 1 || valid > t->n_vocab)
    return osmos_fail(err, "q4x_dflash_create: target valid_vocab past n_vocab");
  const GgufKv *arch = gguf_kv(gg, "general.architecture");
  if (arch && arch->type == GGUF_STRING && !strcmp(arch->v.s, "dflash"))
    return dspark_geometry(gg, t, valid, g, err);
  if (!meta_text_is(&m, "general.architecture", "dflash2"))
    return false;
  if (!in(&m, KEY("block_count"), 1, Q4X_DFLASH_MAX_LAYERS, "its layers past Q4X_DFLASH_MAX_LAYERS", &g->n_layers) ||
      !in(&m, KEY("embedding_length"), t->n_embd, t->n_embd, "not the target's width", &embd) ||
      !in(&m, KEY("vocab_size"), t->n_vocab, t->n_vocab, "not the target's vocabulary", &vocab) ||
      !in(&m, KEY("target_block_count"), t->n_layers, t->n_layers, "not the target's layers", &target_layers) ||
      !in(&m, KEY("feed_forward_length"), 1, INT_MAX, "no width", &g->ff) ||
      !in(&m, KEY("attention.head_count"), 1, INT_MAX, "no heads", &g->n_heads) ||
      !in(&m, KEY("attention.head_count_kv"), 1, INT_MAX, "no heads", &g->n_kv_heads) ||
      !in(&m, KEY("attention.key_length"), Q4X_DFLASH_HEAD_DIM, Q4X_DFLASH_HEAD_DIM, "not the kernel's head dim (128)",
          &g->head_dim) ||
      !meta_uint_is(&m, KEY("attention.value_length"), Q4X_DFLASH_HEAD_DIM) ||
      !in(&m, KEY("attention.sliding_window"), 1, Q4X_DFLASH_WINDOW_MAX, "a window past Q4X_DFLASH_WINDOW_MAX",
          &g->window) ||
      !in(&m, KEY("block_size"), 2, Q4X_DFLASH_BLOCK_MAX, "a block past Q4X_DFLASH_BLOCK_MAX", &g->block) ||
      !in(&m, KEY("mask_token_id"), 0, valid - 1, "not a token of the vocabulary", &g->mask_token) ||
      !in(&m, KEY("conv.kernel"), Q4X_DFLASH_CONV, Q4X_DFLASH_CONV, "not the kernel's taps (2)", &kernel) ||
      !in(&m, KEY("conv.group"), 1, t->n_embd, "no group", &g->conv_group) ||
      !in(&m, KEY("selector.rank"), 1, INT_MAX, "no rank", &g->sel_rank) ||
      !in(&m, KEY("selector.top_k"), 1, Q4X_DFLASH_TOPK_MAX, "more candidates than Q4X_DFLASH_TOPK_MAX", &g->sel_top_k) ||
      !meta_real(&m, KEY("attention.layer_norm_rms_epsilon"), &g->eps) || !meta_real(&m, KEY("rope.freq_base"), &g->rope_base))
    return false;
  if (g->n_heads % g->n_kv_heads)
    return meta_fail(&m, KEY("attention.head_count_kv"), "the heads not a multiple of it");
  if (embd % g->conv_group)
    return meta_fail(&m, KEY("conv.group"), "does not divide the width");
  if (g->sel_rank % 32) /* (q4x_df_select's: its codebooks' rows Q8_0, 32 a block) */
    return meta_fail(&m, KEY("selector.rank"), "not a multiple of 32 (its codebooks' Q8_0 blocks)");
  if (g->window < g->block) /* (q4x_df_attn's: a block's queries within its window) */
    return meta_fail(&m, KEY("attention.sliding_window"), "below the block size");
  int64_t taps[Q4X_MAX_TAPS];
  size_t n = 0;
  if (!meta_ints(&m, KEY("target_layers"), 1, Q4X_MAX_TAPS, taps, &n))
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const bool last_final = t->final_tap && i + 1 == n;
    const bool bad = last_final ? taps[i] != t->n_layers : (taps[i] < 0 || taps[i] >= t->n_layers);
    if (bad || (i && taps[i] <= taps[i - 1]))
      return meta_fail(&m, KEY("target_layers"), "a tap past the target's layers, or out of order");
    g->taps[i] = (int32_t)taps[i];
  }
  g->softcap = 0.0f, g->softcap_after = false;
  if (gguf_kv(gg, KEY("final_logit_softcapping")))
  {
    if (!meta_real(&m, KEY("final_logit_softcapping"), &g->softcap))
      return false;
  }
  const GgufKv *mode = gguf_kv(gg, KEY("selector_softcap_mode"));
  if (mode)
  {
    if (mode->type != GGUF_STRING || !mode->v.s)
      return meta_fail(&m, KEY("selector_softcap_mode"), "not a string");
    if (!strcmp(mode->v.s, "after_correction"))
      g->softcap_after = true;
    else if (strcmp(mode->v.s, "before_correction") != 0)
      return meta_fail(&m, KEY("selector_softcap_mode"), "must be after_correction or before_correction");
    if (!(g->softcap > 0.0f))
      return meta_fail(&m, KEY("selector_softcap_mode"), "set without final_logit_softcapping");
  }
  g->causal = false, g->feature = Q4X_DF_FEATURE_MEAN; /* absent: both ways, the streams' mean (today's) */
  if (meta_present(&m, KEY("attention.causal")))
  {
    const GgufKv *c = meta_find(&m, KEY("attention.causal"), GGUF_BOOL);
    if (!c)
      return false;
    g->causal = c->v.u != 0;
  }
  if (meta_present(&m, KEY("target_feature")))
  {
    const GgufKv *f = meta_find(&m, KEY("target_feature"), GGUF_STRING);
    if (!f)
      return false;
    if (!strcmp(f->v.s, "hc_mixed"))
      g->feature = Q4X_DF_FEATURE_HC_MIXED;
    else if (strcmp(f->v.s, "mean") != 0)
      return meta_fail(&m, KEY("target_feature"), "must be mean or hc_mixed");
  }
  if (g->feature == Q4X_DF_FEATURE_HC_MIXED && n && taps[n - 1] + 1 >= t->n_layers) /* (read in layer taps[i] + 1) */
    return meta_fail(&m, KEY("target_feature"), "hc_mixed with a tap at the last layer: no layer after it to mix");
  g->n_taps = (int)n, g->n_embd = embd, g->n_vocab = vocab, g->valid_vocab = valid, g->final_tap = t->final_tap;
  g->sel_hidden = true, g->from_anchor = false, g->confidence = false;
  return true;
}

Q4xDflash *q4x_dflash_create(const Gguf *g, const Q4xWeights *target, char err[OSMOS_ERR])
{
  if (!target)
    return osmos_fail(err, "%s: %s", "q4x_dflash_create", "no drafter or no target"), NULL;
  const Q4xDflashTarget t = {target->geo.n_embd, target->geo.n_vocab, target->geo.n_layers, 0, false};
  return q4x_dflash_create_for(g, &t, err);
}

Q4xDflash *q4x_dflash_create_for(const Gguf *g, const Q4xDflashTarget *target, char err[OSMOS_ERR])
{
  if (!g || !target)
    return osmos_fail(err, "%s: %s", "q4x_dflash_create", "no drafter or no target"), NULL;
  Q4xDflash *d = calloc(1, sizeof *d);
  bool *taken = calloc(g->n_tensors ? g->n_tensors : 1, sizeof *taken);
  if (!d || !taken)
    return free(d), free(taken), osmos_fail(err, "%s: %s", "q4x_dflash_create", "out of memory"), NULL;
  d->model = g;
  bool ok = geometry(g, target, &d->geo, err);
  const bool sp = d->geo.confidence; /* DSpark's tables, else DFlash2's */
  const Role *top = sp ? sp_tops : tops, *lay = sp ? sp_layers : layers;
  const size_t n_top = sp ? sizeof sp_tops / sizeof *sp_tops : sizeof tops / sizeof *tops;
  const size_t n_lay = sp ? sizeof sp_layers / sizeof *sp_layers : sizeof layers / sizeof *layers;
  for (size_t i = 0; ok && i < n_top; i++)
    ok = (*(const GgufTensor **)((char *)d + top[i].field) = claim(g, taken, &d->geo, &top[i], top[i].name, err));
  char name[NAME_MAX_LEN];
  for (int l = 0; ok && l < d->geo.n_layers; l++)
    for (size_t i = 0; ok && i < n_lay; i++)
    {
      snprintf(name, sizeof name, "blk.%d.%s", l, lay[i].name);
      ok = (*(const GgufTensor **)((char *)&d->layer[l] + lay[i].field) = claim(g, taken, &d->geo, &lay[i], name, err));
    }
  if (ok && sp && d->conf_proj->type != QTYPE_BF16 && d->conf_proj->type != QTYPE_F32) /* (read at a value's offset) */
    ok = osmos_fail(err, "%s: %s", "conf_proj.weight", "not BF16 or F32 (the confidence head's dots read it by value)");
  if (ok && !d->geo.conv_group && d->geo.n_embd > OPS_RMS_ADD_MAX_DIM) /* its blocks' norms one launch each */
    ok = osmos_fail(err, "%s: %s", "embedding_length", "past the 6,144 a drafter's fused norms take");
  ok = ok && gguf_check_unclaimed(g, taken, NULL, NULL, "a tensor no role of the drafter takes", err);
  free(taken);
  if (!ok)
    return free(d), NULL;
  return d;
}

void q4x_dflash_destroy(Q4xDflash *d) { free(d); }
