#ifndef OSMOS_DS4_RECUR_H
#define OSMOS_DS4_RECUR_H

#include "osmos/model/weights.h"
#include "osmos/recur/spec.h"

/* DeepSeek-V4.1's adaptable projections, the order the forward meets them: the index is the site's in its model */
typedef enum Ds4Site
{
  DS4_SITE_Q_A,     /* attn.q_a: attn_x to the query's latent (before q_a_norm) */
  DS4_SITE_KV,      /* attn.kv: attn_x to the window's key (before kv_norm) */
  DS4_SITE_Q_B,     /* attn.q_b: the normed latent to the heads' queries (before RoPE) */
  DS4_SITE_O_A,     /* attn.o_a: each group's heads (rotated back, FP8, f16: wo_a's own input) to its o_lora */
  DS4_SITE_O_B,     /* attn.o_b: the groups' outputs to the attention's output */
  DS4_SITE_SH_GATE, /* shexp.gate, shexp.up: the shared expert's w1, w3 (before the SwiGLU); shexp.down its w2 */
  DS4_SITE_SH_UP,
  DS4_SITE_SH_DOWN,
  DS4_SITES
} Ds4Site;

/* the family's side of an adapter's load: its sites' shapes from the geometry, its rule for a repeatable core (the
   geometry's, and the forward's decoder skip: dec its first layer, -1 none) */
typedef struct Ds4RecurModel
{
  RecurSite site[DS4_SITES];
  const Geometry *g;
  int dec;
  RecurModel m;
} Ds4RecurModel;

void ds4_recur_model(const Geometry *g, int dec, Ds4RecurModel *out);

#endif

/*
ds4_recur_model
  out->m: deepseek41, g's layers, hc streams of n_embd; the sites (canonical names) attn.q_a n_embd to q_lora, attn.kv
  n_embd to head_dim, attn.q_b q_lora to n_heads head_dim, attn.o_a n_heads head_dim / o_groups to o_lora in o_groups
  groups, attn.o_b o_groups o_lora to n_embd, shexp.gate and shexp.up n_embd to expert_ff, shexp.down expert_ff to
  n_embd. a core is repeatable when the candidate blocks' source is before it and no core layer keeps state of its
  own a pass would write twice: neither a KV source nor Engram's, its compressed KV a source's before the core - a
  pass then reads the prelude's state and writes only its own windows (its slots) - and the decoder skip's first
  layer (dec, -1 none) before the core. g is borrowed: it outlives out; out->m points into out (not copied).
*/
