#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/mc5/weights.h"
#include "osmos/model/qtype.h"
#include "../model/gguf_meta.h"

/* a role's types: a mask of the table's ids (qtype.h), or any type its path reads */
#define TY(name) (1u << QTYPE_##name)
#define MAT QTYPE_MV         /* a matrix a token reads: the matvec */
#define EXPERTS QTYPE_MV_TOK /* the routed experts, by their tokens */
#define EMBED QTYPE_EMBED    /* a token's row of the embedding */
#define RAW 0                /* read as its bytes: `types` */
#define F32 TY(F32)          /* a norm, the router and its bias: F32 in every reference */
#define NAME_MAX_LEN 64

typedef enum Dim { D_NONE, D_EMBD, D_VOCAB, D_FF, D_Q, D_KV, D_EXPERTS, D_FFEXP, D_FFSH } Dim;

/* which layers have a role */
typedef enum When { ALL, DENSE, MOE } When;

typedef struct Role
{
  const char *name;
  size_t field;
  When when;
  uint32_t path;
  uint32_t types;
  Dim dims[GGUF_MAX_DIMS];
} Role;

#define TOP(f) offsetof(Mc5Weights, f)
#define LAY(f) offsetof(Mc5Layer, f)

/* dims as GGUF writes them: the row's values first (a checkpoint's [rows, cols] is {cols, rows}) */
static const Role tops[] = {
  {"token_embd.weight", TOP(embed), ALL, EMBED, 0, {D_EMBD, D_VOCAB}},
  {"output_norm.weight", TOP(output_norm), ALL, RAW, F32, {D_EMBD}},
  {"output.weight", TOP(output), ALL, MAT, 0, {D_EMBD, D_VOCAB}},
};

static const Role roles[] = {
  {"attn_norm.weight", LAY(attn_norm), ALL, RAW, F32, {D_EMBD}},
  {"attn_q.weight", LAY(q), ALL, MAT, 0, {D_EMBD, D_Q}},
  {"attn_gate.weight", LAY(gate), ALL, MAT, 0, {D_EMBD, D_Q}},
  {"attn_k.weight", LAY(k), ALL, MAT, 0, {D_EMBD, D_KV}},
  {"attn_v.weight", LAY(v), ALL, MAT, 0, {D_EMBD, D_KV}},
  {"attn_output.weight", LAY(out), ALL, MAT, 0, {D_Q, D_EMBD}},
  {"ffn_norm.weight", LAY(ffn_norm), ALL, RAW, F32, {D_EMBD}},
  {"ffn_gate.weight", LAY(ffn_gate), DENSE, MAT, 0, {D_EMBD, D_FF}},
  {"ffn_up.weight", LAY(ffn_up), DENSE, MAT, 0, {D_EMBD, D_FF}},
  {"ffn_down.weight", LAY(ffn_down), DENSE, MAT, 0, {D_FF, D_EMBD}},
  {"ffn_gate_inp.weight", LAY(router), MOE, RAW, F32, {D_EMBD, D_EXPERTS}},
  {"exp_probs_b.bias", LAY(router_bias), MOE, RAW, F32, {D_EXPERTS}},
  {"ffn_gate_exps.weight", LAY(exp_gate), MOE, EXPERTS, 0, {D_EMBD, D_FFEXP, D_EXPERTS}},
  {"ffn_up_exps.weight", LAY(exp_up), MOE, EXPERTS, 0, {D_EMBD, D_FFEXP, D_EXPERTS}},
  {"ffn_down_exps.weight", LAY(exp_down), MOE, EXPERTS, 0, {D_FFEXP, D_EMBD, D_EXPERTS}},
  {"ffn_gate_shexp.weight", LAY(sh_gate), MOE, MAT, 0, {D_EMBD, D_FFSH}},
  {"ffn_up_shexp.weight", LAY(sh_up), MOE, MAT, 0, {D_EMBD, D_FFSH}},
  {"ffn_down_shexp.weight", LAY(sh_down), MOE, MAT, 0, {D_FFSH, D_EMBD}},
};

#define N_TOPS (sizeof tops / sizeof *tops)
#define N_ROLES (sizeof roles / sizeof *roles)

static uint64_t dim(const Mc5Geometry *g, Dim d)
{
  switch (d)
  {
  case D_EMBD: return (uint64_t)g->n_embd;
  case D_VOCAB: return (uint64_t)g->n_vocab;
  case D_FF: return (uint64_t)g->n_ff;
  case D_Q: return (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  case D_KV: return (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  case D_EXPERTS: return (uint64_t)g->n_experts;
  case D_FFEXP: return (uint64_t)g->ff_exp;
  case D_FFSH: return (uint64_t)g->ff_exp * (uint64_t)g->n_shexp;
  default: return 0;
  }
}

static bool applies(const Mc5Geometry *g, When w, int l)
{
  return w == ALL || (w == DENSE) == (l < g->n_dense);
}

/* the tensor of that name checked against its role; taken[] marks it */
static const GgufTensor *claim(const Gguf *model, const Mc5Geometry *g, bool *taken, const Role *r, const char *name,
                               char *err)
{
  const GgufTensor *t = gguf_tensor(model, name);
  if (!t)
    return osmos_fail(err, "%s: %s", name, "missing"), NULL;
  uint64_t want[GGUF_MAX_DIMS];
  int n = 0;
  for (; n < GGUF_MAX_DIMS && r->dims[n] != D_NONE; n++)
    want[n] = dim(g, r->dims[n]);
  if (!gguf_check_tensor(t, name, want, n, -1, NULL, r->path, r->types, err))
    return NULL;
  taken[t - model->tensors] = true;
  return t;
}

void mc5_weights_destroy(Mc5Weights *w) { free(w); }

Mc5Weights *mc5_weights_create(const Gguf *model, char err[OSMOS_ERR])
{
  if (!model)
    return osmos_fail(err, "%s: %s", "mc5_weights_create", "no model"), NULL;
  Mc5Weights *w = calloc(1, sizeof *w);
  bool *taken = calloc(model->n_tensors ? model->n_tensors : 1, sizeof *taken);
  if (!w || !taken)
    return free(w), free(taken), osmos_fail(err, "%s: %s", "mc5_weights_create", "out of memory"), NULL;
  w->model = model;
  const Mc5Geometry *g = &w->geo;
  bool ok = mc5_geometry(model, &w->geo, err);
  for (size_t i = 0; ok && i < N_TOPS; i++)
    ok = (*(const GgufTensor **)((char *)w + tops[i].field) = claim(model, g, taken, &tops[i], tops[i].name, err));
  char name[NAME_MAX_LEN];
  for (int l = 0; ok && l < g->n_layers; l++)
    for (size_t i = 0; ok && i < N_ROLES; i++)
      if (applies(g, roles[i].when, l))
      {
        snprintf(name, sizeof name, "blk.%d.%s", l, roles[i].name);
        ok = (*(const GgufTensor **)((char *)&w->layer[l] + roles[i].field) =
                  claim(model, g, taken, &roles[i], name, err));
      }
  for (size_t i = 0; ok && i < model->n_tensors; i++)
    if (!taken[i])
      ok = osmos_fail(err, "%s: %s", model->tensors[i].name, "a tensor no role of this layer's kind takes");
  free(taken);
  if (!ok)
    return free(w), NULL;
  return w;
}
