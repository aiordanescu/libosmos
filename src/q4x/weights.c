#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/qtype.h"
#include "../model/gguf_meta.h"
#include "q4x_geo.h"
#include "osmos/err.h"

/* a role's types: a mask of the table's ids (qtype.h), or any type its path reads */
#define TY(name) (1ull << QTYPE_##name)
#define MAT QTYPE_MV        /* a matrix a token reads: the matvec */
#define EXPERTS QTYPE_MV_TOK /* the experts, by their tokens */
#define EMBED QTYPE_EMBED   /* a token's row */
#define ROWS QTYPE_DECODE   /* the n-gram table's rows, decoded a row at a time */
#define RAW 0               /* read as its bytes: `types` */
#define NAME_MAX_LEN 96

typedef enum Dim
{
  D_NONE, D_EMBD, D_VOCAB, D_HC, D_HC_EMBD, D_HC_RANK, D_HC_RANK_INJ, D_EXPERTS, D_FF, D_SH_FF, D_QKV, D_INNER,
  D_QKV_GATE, D_CONV, D_VHEADS, D_2VHEADS, D_STATE, D_Q2, D_Q, D_KV, D_HEAD, D_IX_Q, D_IX_DIM, D_PLE_CONV, D_PLE_DIM,
  D_PLE_ROWS, D_2EMBD,
} Dim;

typedef enum When { ALL, DELTANET, ATTENTION, PLE } When;

typedef struct Role
{
  const char *name;
  size_t field;
  When when;
  uint32_t path;
  uint64_t types;
  Dim dims[GGUF_MAX_DIMS];
} Role;

/* a pair of matrices that may sit apart (Qwen3.8) or concatenated along rows in one tensor (Qwen4): either a and b,
   or fused (stored into both a.field and b.field so the forward slices by offset) */
typedef struct Pair
{
  When when;
  Role a, b, fused;
} Pair;

#define TOP(f) offsetof(Q4xWeights, f)
#define LAY(f) offsetof(Q4xLayer, f)

static const Role tops[] = {
  {"token_embd.weight", TOP(embed), ALL, EMBED, 0, {D_EMBD, D_VOCAB}},
  {"output.weight", TOP(output), ALL, MAT, 0, {D_EMBD, D_VOCAB}},
  {"output_hc_norm.weight", TOP(out_hc_norm), ALL, RAW, TY(F32), {D_HC_EMBD}},
  {"output_hc_down.weight", TOP(out_hc_down), ALL, MAT, 0, {D_HC_EMBD, D_HC_RANK}},
  {"output_hc_up.weight", TOP(out_hc_up), ALL, MAT, 0, {D_HC_RANK, D_HC_EMBD}},
  {GGUF_ENGRAM_TABLE, TOP(ple_table), ALL, RAW, Q4X_ROWS_TYPES, {D_PLE_DIM, D_PLE_ROWS}}, /* q4x_rows' types */
};

static const Role roles[] = {
  {"hc_attn_norm.weight", LAY(hc_attn_norm), ALL, RAW, TY(F32), {D_HC_EMBD}},
  {"hc_attn_up.weight", LAY(hc_attn_up), ALL, MAT, 0, {D_HC_RANK, D_HC_EMBD}},
  {"hc_ffn_norm.weight", LAY(hc_ffn_norm), ALL, RAW, TY(F32), {D_HC_EMBD}},
  {"hc_ffn_up.weight", LAY(hc_ffn_up), ALL, MAT, 0, {D_HC_RANK, D_HC_EMBD}},
  {"attn_q.weight", LAY(q), ATTENTION, MAT, 0, {D_EMBD, D_Q2}},
  {"attn_k.weight", LAY(k), ATTENTION, MAT, 0, {D_EMBD, D_KV}},
  {"attn_v.weight", LAY(v), ATTENTION, MAT, 0, {D_EMBD, D_KV}},
  {"attn_output.weight", LAY(out), ATTENTION, MAT, 0, {D_Q, D_EMBD}},
  {"attn_q_norm.weight", LAY(q_norm), ATTENTION, RAW, TY(F32), {D_HEAD}},
  {"attn_k_norm.weight", LAY(k_norm), ATTENTION, RAW, TY(F32), {D_HEAD}},
  {"indexer.q_proj.weight", LAY(ix_q), ATTENTION, MAT, 0, {D_EMBD, D_IX_Q}},
  {"indexer.k_proj.weight", LAY(ix_k), ATTENTION, MAT, 0, {D_EMBD, D_IX_DIM}},
  {"indexer.q_norm.weight", LAY(ix_q_norm), ATTENTION, RAW, TY(F32), {D_IX_DIM}},
  {"indexer.k_norm.weight", LAY(ix_k_norm), ATTENTION, RAW, TY(F32), {D_IX_DIM}},
  {"ssm_conv1d.weight", LAY(conv), DELTANET, RAW, TY(F32), {D_CONV, D_QKV}},
  {"ssm_dt.bias", LAY(dt), DELTANET, RAW, TY(F32), {D_VHEADS}},
  {"ssm_a", LAY(a), DELTANET, RAW, TY(F32), {D_VHEADS}},
  {"ssm_norm.weight", LAY(ssm_norm), DELTANET, RAW, TY(F32), {D_STATE}},
  {"ssm_out.weight", LAY(ssm_out), DELTANET, MAT, 0, {D_INNER, D_EMBD}},
  {"ple_key.weight", LAY(ple_key), PLE, MAT, 0, {D_EMBD, D_HC_EMBD}},
  {"ple_value.weight", LAY(ple_value), PLE, MAT, 0, {D_EMBD, D_EMBD}},
  {"ple_norm_key.weight", LAY(ple_norm_key), PLE, RAW, TY(F32), {D_HC_EMBD}},
  {"ple_norm_query.weight", LAY(ple_norm_query), PLE, RAW, TY(F32), {D_HC_EMBD}},
  {"ple_norm_conv.weight", LAY(ple_norm_conv), PLE, RAW, TY(F32), {D_HC_EMBD}},
  {"ple_conv1d.weight", LAY(ple_conv), PLE, RAW, TY(F32) | TY(F16) | TY(BF16), {D_PLE_CONV, D_HC_EMBD}},
  {"ffn_gate_inp.weight", LAY(router), ALL, MAT, 0, {D_EMBD, D_EXPERTS}},
  {"ffn_gate_exps.weight", LAY(exp_gate), ALL, EXPERTS, 0, {D_EMBD, D_FF, D_EXPERTS}},
  {"ffn_up_exps.weight", LAY(exp_up), ALL, EXPERTS, 0, {D_EMBD, D_FF, D_EXPERTS}},
  {"ffn_down_exps.weight", LAY(exp_down), ALL, EXPERTS, 0, {D_FF, D_EMBD, D_EXPERTS}},
  {"ffn_gate_inp_shexp.weight", LAY(sh_gate_inp), ALL, RAW, TY(F32), {D_EMBD}},
  {"ffn_gate_shexp.weight", LAY(sh_gate), ALL, MAT, 0, {D_EMBD, D_SH_FF}},
  {"ffn_up_shexp.weight", LAY(sh_up), ALL, MAT, 0, {D_EMBD, D_SH_FF}},
  {"ffn_down_shexp.weight", LAY(sh_down), ALL, MAT, 0, {D_SH_FF, D_EMBD}},
};

static const Pair pairs[] = {
  {ALL,
   {"hc_attn_down.weight", LAY(hc_attn_down), ALL, MAT, 0, {D_HC_EMBD, D_HC_RANK}},
   {"hc_attn_inject.weight", LAY(hc_attn_inject), ALL, MAT, 0, {D_HC_EMBD, D_HC}},
   {"hc_attn_down_inject.weight", 0, ALL, MAT, 0, {D_HC_EMBD, D_HC_RANK_INJ}}},
  {ALL,
   {"hc_ffn_down.weight", LAY(hc_ffn_down), ALL, MAT, 0, {D_HC_EMBD, D_HC_RANK}},
   {"hc_ffn_inject.weight", LAY(hc_ffn_inject), ALL, MAT, 0, {D_HC_EMBD, D_HC}},
   {"hc_ffn_down_inject.weight", 0, ALL, MAT, 0, {D_HC_EMBD, D_HC_RANK_INJ}}},
  {DELTANET,
   {"attn_qkv.weight", LAY(qkv), DELTANET, MAT, 0, {D_EMBD, D_QKV}},
   {"attn_gate.weight", LAY(gate), DELTANET, MAT, 0, {D_EMBD, D_INNER}},
   {"attn_qkv_gate.weight", 0, DELTANET, MAT, 0, {D_EMBD, D_QKV_GATE}}},
  {DELTANET,
   {"ssm_alpha.weight", LAY(alpha), DELTANET, MAT, 0, {D_EMBD, D_VHEADS}},
   {"ssm_beta.weight", LAY(beta), DELTANET, MAT, 0, {D_EMBD, D_VHEADS}},
   {"ssm_beta_alpha.weight", 0, DELTANET, MAT, 0, {D_EMBD, D_2VHEADS}}},
};

#define NEXTN(f) offsetof(Q4xMtp, f)

/* the MTP head's own, after its layer's (blk.<n_layers>.nextn.*) */
static const Role nextn[] = {
  {"nextn.eh_proj.weight", NEXTN(eh_proj), ALL, MAT, 0, {D_2EMBD, D_EMBD}},
  {"nextn.enorm.weight", NEXTN(enorm), ALL, RAW, TY(F32), {D_EMBD}},
  {"nextn.hnorm.weight", NEXTN(hnorm), ALL, RAW, TY(F32), {D_HC_EMBD}},
  {"nextn.hc_head_norm.weight", NEXTN(head_norm), ALL, RAW, TY(F32), {D_HC_EMBD}},
  {"nextn.hc_head_down.weight", NEXTN(head_down), ALL, MAT, 0, {D_HC_EMBD, D_HC_RANK}},
  {"nextn.hc_head_up.weight", NEXTN(head_up), ALL, MAT, 0, {D_HC_RANK, D_HC_EMBD}},
};

#define N_TOPS (sizeof tops / sizeof *tops)
#define N_NEXTN (sizeof nextn / sizeof *nextn)
#define N_ROLES (sizeof roles / sizeof *roles)
#define N_PAIRS (sizeof pairs / sizeof *pairs)

/* the most rows the n-gram heads reach: the table holds at least these (the converter pads it) */
static uint64_t ple_rows(const Q4xGeometry *g)
{
  return g->ple_offset[g->ple_heads - 1] + g->ple_rows[g->ple_heads - 1];
}

static uint64_t dim(const Q4xGeometry *g, Dim d)
{
  const uint64_t hc_embd = (uint64_t)g->hc * (uint64_t)g->n_embd;
  const uint64_t qkv = 2ull * (uint64_t)g->ssm_groups * (uint64_t)g->ssm_state + (uint64_t)g->ssm_inner;
  switch (d)
  {
  case D_EMBD: return (uint64_t)g->n_embd;
  case D_VOCAB: return (uint64_t)g->n_vocab;
  case D_HC: return (uint64_t)g->hc;
  case D_HC_EMBD: return hc_embd;
  case D_HC_RANK: return (uint64_t)g->hc_rank;
  case D_HC_RANK_INJ: return (uint64_t)g->hc_rank + (uint64_t)g->hc;
  case D_EXPERTS: return (uint64_t)g->n_experts;
  case D_FF: return (uint64_t)g->ff_exp;
  case D_SH_FF: return (uint64_t)g->ff_shexp;
  case D_QKV: return qkv;
  case D_INNER: return (uint64_t)g->ssm_inner;
  case D_QKV_GATE: return qkv + (uint64_t)g->ssm_inner;
  case D_CONV: return (uint64_t)g->ssm_conv;
  case D_VHEADS: return (uint64_t)g->ssm_v_heads;
  case D_2VHEADS: return 2ull * (uint64_t)g->ssm_v_heads;
  case D_STATE: return (uint64_t)g->ssm_state;
  case D_Q2: return 2ull * (uint64_t)g->n_heads * (uint64_t)g->head_dim; /* each head's q, then its gate */
  case D_Q: return (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  case D_KV: return (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  case D_HEAD: return (uint64_t)g->head_dim;
  case D_IX_Q: return (uint64_t)g->ix_heads * (uint64_t)g->ix_dim;
  case D_IX_DIM: return (uint64_t)g->ix_dim;
  case D_PLE_CONV: return (uint64_t)g->ple_conv;
  case D_PLE_DIM: return (uint64_t)g->ple_dim;
  case D_PLE_ROWS: return ple_rows(g);
  case D_2EMBD: return 2ull * (uint64_t)g->n_embd;
  default: return 0;
  }
}

static bool applies(const Q4xGeometry *g, When w, int l)
{
  switch (w)
  {
  case ALL: return true;
  case DELTANET: return g->recurrent[l];
  case ATTENTION: return !g->recurrent[l];
  case PLE: return l == g->ple_layer;
  }
  return false;
}

/* the tensor of that name checked against its role - an overlay's where it has one (standing in for the model's of
   its name, which must be there), else the model's; taken[] marks the model's (the overlay's: taken_ov[]) */
typedef struct Claim
{
  const Gguf *model, *overlay;
  bool *taken, *taken_ov;
} Claim;

static bool check_role(const GgufTensor *t, const Q4xGeometry *g, const Role *r, const char *name, char *err)
{
  uint64_t want[GGUF_MAX_DIMS];
  int n = 0, min_idx = -1;
  for (; n < GGUF_MAX_DIMS && r->dims[n] != D_NONE; n++)
  {
    want[n] = dim(g, r->dims[n]);
    if (r->dims[n] == D_PLE_ROWS)
      min_idx = n;
  }
  return gguf_check_tensor(t, name, want, n, min_idx, "fewer rows than the n-gram heads reach", r->path, r->types, err);
}

static const GgufTensor *claim(const Claim *c, const Q4xGeometry *g, const Role *r, const char *name, char *err)
{
  const GgufTensor *mt = gguf_tensor(c->model, name), *ot = c->overlay ? gguf_tensor(c->overlay, name) : NULL;
  if (!mt)
    return osmos_fail(err, "%s: %s", name, ot ? "an overlay tensor the model has none of" : "missing"), NULL;
  if (ot)
    c->taken[mt - c->model->tensors] = true; /* shadowed: the overlay's is read */
  const GgufTensor *t = ot ? ot : mt;
  if (!check_role(t, g, r, name, err))
    return NULL;
  if (ot)
    c->taken_ov[ot - c->overlay->tensors] = true;
  else
    c->taken[mt - c->model->tensors] = true;
  return t;
}

static bool claim_pair(const Claim *c, const Q4xGeometry *g, const Pair *p, Q4xLayer *L, int l, char *err)
{
  char name[NAME_MAX_LEN];
  snprintf(name, sizeof name, "blk.%d.%s", l, p->fused.name);
  if (gguf_tensor(c->model, name))
  {
    const GgufTensor *t = claim(c, g, &p->fused, name, err);
    if (!t)
      return false;
    *(const GgufTensor **)((char *)L + p->a.field) = t;
    *(const GgufTensor **)((char *)L + p->b.field) = t;
    return true;
  }
  snprintf(name, sizeof name, "blk.%d.%s", l, p->a.name);
  const GgufTensor *ta = claim(c, g, &p->a, name, err);
  if (!ta)
    return false;
  snprintf(name, sizeof name, "blk.%d.%s", l, p->b.name);
  const GgufTensor *tb = claim(c, g, &p->b, name, err);
  if (!tb)
    return false;
  *(const GgufTensor **)((char *)L + p->a.field) = ta;
  *(const GgufTensor **)((char *)L + p->b.field) = tb;
  return true;
}

static bool claim_layer(const Claim *c, const Q4xGeometry *g, Q4xLayer *L, int l, bool mtp_layer, char *err)
{
  char name[NAME_MAX_LEN];
  for (size_t i = 0; i < N_ROLES; i++)
    if (mtp_layer ? (roles[i].when == ALL || roles[i].when == ATTENTION) : applies(g, roles[i].when, l))
    {
      snprintf(name, sizeof name, "blk.%d.%s", l, roles[i].name);
      if (!(*(const GgufTensor **)((char *)L + roles[i].field) = claim(c, g, &roles[i], name, err)))
        return false;
    }
  for (size_t i = 0; i < N_PAIRS; i++)
    if (mtp_layer ? (pairs[i].when == ALL || pairs[i].when == ATTENTION) : applies(g, pairs[i].when, l))
      if (!claim_pair(c, g, &pairs[i], L, l, err))
        return false;
  return true;
}

static bool claim_nextn(const Claim *c, const Q4xGeometry *g, Q4xMtp *m, int l, char *err)
{
  char name[NAME_MAX_LEN];
  for (size_t i = 0; i < N_NEXTN; i++)
  {
    snprintf(name, sizeof name, "blk.%d.%s", l, nextn[i].name);
    if (!(*(const GgufTensor **)((char *)m + nextn[i].field) = claim(c, g, &nextn[i], name, err)))
      return false;
  }
  return true;
}

void q4x_weights_destroy(Q4xWeights *w) { free(w); }

Q4xWeights *q4x_weights_create_with(const Gguf *model, const Gguf *table, const Gguf *overlay, char err[OSMOS_ERR])
{
  if (!model)
    return osmos_fail(err, "%s: %s", "q4x_weights_create", "no model"), NULL;
  if (table && (table->n_tensors != 1 || !gguf_tensor(table, GGUF_ENGRAM_TABLE)))
    return osmos_fail(err, "%s: an Engram table holds %s alone",
                      table->n_files && table->paths[0] ? table->paths[0] : "table", GGUF_ENGRAM_TABLE),
           NULL;
  Q4xWeights *w = calloc(1, sizeof *w);
  bool *taken = calloc(model->n_tensors ? model->n_tensors : 1, sizeof *taken);
  bool *taken_ov = calloc(overlay && overlay->n_tensors ? overlay->n_tensors : 1, sizeof *taken_ov);
  if (!w || !taken || !taken_ov)
    return free(w), free(taken), free(taken_ov), osmos_fail(err, "%s: %s", "q4x_weights_create", "out of memory"), NULL;
  w->model = model, w->table = table, w->overlay = overlay;
  const Claim c = {model, overlay, taken, taken_ov};
  Q4xGeometry *g = &w->geo;
  const GgufTensor *embed = gguf_tensor(model, "token_embd.weight");
  bool ok = q4x_geometry(model, g, err) &&
            (embed && embed->n_dims == 2 ? (g->n_vocab = (int)embed->dims[1]) > 0 : osmos_fail(err, "%s: %s", "token_embd.weight", "missing"));
  for (size_t i = 0; ok && i < N_TOPS; i++)
  {
    if (table && !strcmp(tops[i].name, GGUF_ENGRAM_TABLE))
    {
      const GgufTensor *tt = gguf_tensor(table, GGUF_ENGRAM_TABLE), *mt = gguf_tensor(model, GGUF_ENGRAM_TABLE);
      ok = check_role(tt, g, &tops[i], tops[i].name, err);
      if (ok)
      {
        w->ple_table = tt;
        if (mt)
          taken[mt - model->tensors] = true; /* shadowed by the external Engram table */
      }
      continue;
    }
    ok = (*(const GgufTensor **)((char *)w + tops[i].field) = claim(&c, g, &tops[i], tops[i].name, err));
  }
  for (int l = 0; ok && l < g->n_layers; l++)
    ok = claim_layer(&c, g, &w->layer[l], l, false, err);
  if (ok && g->has_mtp)
  {
    Q4xMtp tmp = {0}; /* validate and claim the inline MTP layer (blk.<n_layers>.*) */
    ok = claim_layer(&c, g, &tmp.layer, g->n_layers, true, err) && claim_nextn(&c, g, &tmp, g->n_layers, err);
  }
  for (size_t i = 0; ok && i < model->n_tensors; i++)
    if (!taken[i])
      ok = osmos_fail(err, "%s: %s", model->tensors[i].name, "a tensor no role of this layer's kind takes");
  for (size_t i = 0; ok && overlay && i < overlay->n_tensors; i++)
    if (!taken_ov[i])
      ok = osmos_fail(err, "%s: %s", overlay->tensors[i].name, "an overlay tensor no role reads");
  free(taken), free(taken_ov);
  if (!ok)
    return free(w), NULL;
  return w;
}

Q4xWeights *q4x_weights_create(const Gguf *model, const Gguf *overlay, char err[OSMOS_ERR])
{
  return q4x_weights_create_with(model, NULL, overlay, err);
}

/* a tensor of the model's own (not an overlay's standing in for it): its file one of the model's */
static bool models(const Q4xWeights *w, const GgufTensor *t)
{
  return t >= w->model->tensors && t < w->model->tensors + w->model->n_tensors;
}

size_t q4x_weights_experts(const Q4xWeights *w, const int *model_fds, PoolUnit *units, size_t cap)
{
  if (!w || w->geo.n_layers > Q4X_MAX_LAYERS)
    return 0;
  ExpertTensors t[Q4X_MAX_LAYERS];
  for (int l = 0; l < w->geo.n_layers; l++) /* (an overlay's expert tensor not the model's file: not units) */
  {
    const Q4xLayer *L = &w->layer[l];
    t[l] = (ExpertTensors){L->exp_gate, L->exp_up, L->exp_down, false};
    for (int k = 0; k < POOL_PARTS; k++)
      if (!(&t[l].gate)[k] || !models(w, (&t[l].gate)[k]))
        return 0;
  }
  return expert_units(t, (uint32_t)w->geo.n_layers, (uint32_t)w->geo.n_experts, model_fds, units, cap);
}

void q4x_mtp_destroy(Q4xMtp *m) { free(m); }

/* a Qwen4 model (its pre-tokenizer's name): its MTP head borrows the model's embedding and output
   (mtp_use_dedicated_embeddings false), whatever copies of them a standalone head's file carries */
static bool qwen4_model(const Gguf *model)
{
  const GgufKv *pre = gguf_kv(model, "tokenizer.ggml.pre");
  return pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "qwen4");
}

/* the head's metadata against the model's geometry: its keys the model's widths, its one layer after the model's;
   nextn_shared_target_tensors set, or left out by a head that shares by its model's design (the model's own inline
   layer, or a Qwen4 model's): a head carrying its own embedding and output refused */
static bool mtp_meta(const Gguf *mtp, const Q4xWeights *w, char *err)
{
  GgufMeta m = {mtp, err, NULL, 0};
  const Q4xGeometry *g = &w->geo;
  const struct
  {
    const char *key;
    int want;
  } same[] = {
      {"qwen4exp.block_count", g->n_layers + 1},
      {"qwen4exp.nextn_predict_layers", 1},
      {"qwen4exp.embedding_length", g->n_embd},
      {"qwen4exp.hyper_connection.count", g->hc},
      {"qwen4exp.hyper_connection.low_rank", g->hc_rank},
      {"qwen4exp.attention.head_count", g->n_heads},
      {"qwen4exp.attention.head_count_kv", g->n_kv_heads},
      {"qwen4exp.attention.key_length", g->head_dim},
      {"qwen4exp.rope.dimension_count", g->rope_dim},
      {"qwen4exp.expert_count", g->n_experts},
      {"qwen4exp.expert_used_count", g->n_used},
      {"qwen4exp.expert_feed_forward_length", g->ff_exp},
      {"qwen4exp.expert_shared_feed_forward_length", g->ff_shexp},
  };
  if (!meta_text_is(&m, "general.architecture", "qwen4exp"))
    return false;
  if (!meta_present(&m, "qwen4exp.nextn_predict_layers"))
    return meta_fail(&m, "qwen4exp.nextn_predict_layers", "missing: not an MTP (nextn) head");
  for (size_t i = 0; i < sizeof same / sizeof *same; i++)
    if (!meta_uint_is(&m, same[i].key, (uint64_t)same[i].want))
      return false;
  const bool shares_by_design = mtp == w->model || qwen4_model(w->model);
  if ((meta_present(&m, "qwen4exp.nextn_shared_target_tensors") || !shares_by_design) &&
      !meta_flag_set(&m, "qwen4exp.nextn_shared_target_tensors"))
    return meta_fail(&m, "qwen4exp.nextn_shared_target_tensors",
                     "not set: a head carrying its own embedding and output (the shared variant borrows the model's)");
  return true;
}

Q4xMtp *q4x_mtp_create(const Gguf *mtp, const Q4xWeights *w, char err[OSMOS_ERR])
{
  if (!mtp || !w)
    return osmos_fail(err, "%s: %s", "q4x_mtp_create", "no head or no model"), NULL;
  Q4xMtp *m = calloc(1, sizeof *m);
  bool *taken = calloc(mtp->n_tensors ? mtp->n_tensors : 1, sizeof *taken);
  if (!m || !taken)
    return free(m), free(taken), osmos_fail(err, "%s: %s", "q4x_mtp_create", "out of memory"), NULL;
  m->model = mtp;
  const Claim c = {mtp, NULL, taken, NULL}; /* the head's own file: no overlay */
  const Q4xGeometry *g = &w->geo;
  const int l = g->n_layers;
  bool ok = mtp_meta(mtp, w, err) && claim_layer(&c, g, &m->layer, l, true, err) && claim_nextn(&c, g, m, l, err);
  if (ok && mtp != w->model)
  {
    /* Qwen4 standalone MTP files carry copies of token_embd.weight and output.weight (mtp_use_dedicated_embeddings:
       false) and omit nextn_shared_target_tensors: validate their shapes and skip them (runtime borrows w's) */
    if (!gguf_kv(mtp, "qwen4exp.nextn_shared_target_tensors"))
      for (size_t i = 0; ok && i < 2; i++) /* tops[0] token_embd, tops[1] output */
        if (gguf_tensor(mtp, tops[i].name))
          ok = claim(&c, g, &tops[i], tops[i].name, err) != NULL;
    for (size_t i = 0; ok && i < mtp->n_tensors; i++)
      if (!taken[i])
        ok = osmos_fail(err, "%s: %s", mtp->tensors[i].name, "a tensor no role of the MTP head takes");
  }
  free(taken);
  if (!ok)
    return free(m), NULL;
  return m;
}
