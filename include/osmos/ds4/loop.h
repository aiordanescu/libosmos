#ifndef OSMOS_DS4_LOOP_H
#define OSMOS_DS4_LOOP_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/ds4_loop_ops.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"

#define DS4_LOOP_PASSES_MAX 8   /* a core's passes T at most: the depths the reference evaluates (1 .. 8) */
#define DS4_LOOP_GROUPS_MAX 64  /* a site's groups at most: wo_a's (the forward's FWD_MAX_GROUPS) */
#define DS4_LOOP_FORMAT "sushi-dsv41-loop-v1" /* loop.json's format: the one export this build reads */

/* LoopCD-Hidden's reference: the output of the pass before the last, or of the first */
typedef enum Ds4LoopRef { DS4_LOOP_REF_PREV, DS4_LOOP_REF_FIRST } Ds4LoopRef;

/* the loop as a build asks for it (ForwardOptions'): the adapter's directory (NULL: none), the core's passes T (1: the
   stock model), LoopCD-Hidden's omega (0: off) and reference */
typedef struct Ds4LoopOptions
{
  const char *dir;
  uint32_t passes;
  float cd_omega;
  Ds4LoopRef cd_ref;
} Ds4LoopOptions;

/* a layer's eight adapted projections, the order the forward meets them */
typedef enum Ds4LoraSite
{
  DS4_LORA_Q_A,     /* wq_a: attn_x to the query's latent (before q_a_norm) */
  DS4_LORA_KV,      /* wkv: attn_x to the window's key (before kv_norm) */
  DS4_LORA_Q_B,     /* wq_b: the normed latent to the heads' queries (before RoPE) */
  DS4_LORA_O_A,     /* wo_a: each group's heads (rotated back, FP8, f16: wo_a's own input) to its o_lora */
  DS4_LORA_O_B,     /* wo_b: the groups' outputs to the attention's output */
  DS4_LORA_SH_GATE, /* the shared expert's w1, w3 (before the SwiGLU) and w2 (after it) */
  DS4_LORA_SH_UP,
  DS4_LORA_SH_DOWN,
  DS4_LORA_SITES
} Ds4LoraSite;

/* a site's adapter: each group's A ([in][rank]) and B ([rank][out]) - one group but wo_a's */
typedef struct Ds4Lora
{
  const GgufTensor *a[DS4_LOOP_GROUPS_MAX], *b[DS4_LOOP_GROUPS_MAX];
} Ds4Lora;

/* a layer's adapters, in `file` (NULL: the layer not adapted) */
typedef struct Ds4LoopLayer
{
  const Gguf *file;
  Ds4Lora site[DS4_LORA_SITES];
} Ds4LoopLayer;

/* WorkspaceEntry's weights before pass q (1 .. passes - 1): its gates gs, gm ([hc][D]) and its rank's a ([2 D][rank])
   and b ([rank][D]), in the loop's entry file */
typedef struct Ds4LoopEntry
{
  const GgufTensor *gs, *gm, *a, *b;
} Ds4LoopEntry;

typedef struct Ds4Loop
{
  Gguf *entry_file, *core_file, *coda_file;
  int core_start, core_end; /* the core [start, end): run `passes` times */
  int passes;               /* the passes it was trained for: entries 1 .. passes - 1 */
  int entry_rank, rank;
  float scale; /* the adapters' alpha / rank */
  Ds4LoopEntry entry[DS4_LOOP_PASSES_MAX];
  Ds4LoopLayer layer[WEIGHTS_MAX_LAYERS];
} Ds4Loop;

/* a site's shape in the model: its input and output a group, and its groups */
bool ds4_lora_dims(const Geometry *g, Ds4LoraSite site, uint32_t *in, uint32_t *out, uint32_t *groups);
Ds4Loop *ds4_loop_create(const char *dir, const Geometry *g, char err[OSMOS_ERR]);
void ds4_loop_destroy(Ds4Loop *l);

/* a forward's visits with the core [core_start, core_end) run T times, and visit v's layer (its pass in *pass) */
static inline int ds4_loop_visits(int n_layers, int core_start, int core_end, int T)
{
  return n_layers + (T > 1 ? (T - 1) * (core_end - core_start) : 0);
}
int ds4_loop_visit(int n_layers, int core_start, int core_end, int T, int v, int *pass);

/* a ring slot (a sequence's window of a layer in a pass): the layers' own, then each pass after the first's core */
static inline int ds4_loop_slot(int n_layers, int core_start, int core_end, int layer, int pass)
{
  return pass ? n_layers + (pass - 1) * (core_end - core_start) + (layer - core_start) : layer;
}

#endif

/*
Ds4Loop
  a recurrent-depth adapter of DeepSeek-V4.1-Flash-1017 (DESIGN.md, "the R5-A loop"): sliderforthewin's
  Looped-DeepSeek-V4.1-Flash (R5-A), exported by jasontitus/dsv41-loop-eval (MIT) as `sushi-dsv41-loop-v1` - a
  directory of loop.json, entry.safetensors and an adapter a part (core/, coda/: adapter_config.json,
  adapter.safetensors). the math is that repository's (vllm_loop/dsv41_loop/math_ops.py, plugin.py): the prelude
  (layers before core_start) once; the core T passes, the first the stock one, each pass after it entered by
  WorkspaceEntry from the prelude's output (the anchor) and the pass before's, its own window a layer, its rank-16
  adapters on; LoopCD-Hidden (omega, its reference) on the last pass's output; the coda (core_end on) with its
  adapters when T > 1 - on the layers the adapter lists (r5a: every one, 36-39; v41-000060: 36-37, the rest the stock
  layers). T = 1 is the stock model: nothing of the loop runs.

ds4_lora_dims
  wq_a: n_embd to q_lora; wkv: n_embd to head_dim; wq_b: q_lora to n_heads head_dim; wo_a: n_heads head_dim / o_groups
  to o_lora, o_groups of them; wo_b: o_groups o_lora to n_embd; the shared expert's w1, w3: n_embd to expert_ff, w2:
  expert_ff to n_embd. false for a site past DS4_LORA_SITES or groups past DS4_LOOP_GROUPS_MAX.

ds4_loop_create
  the adapter in `dir` as this build knows it, or nothing: loop.json of DS4_LOOP_FORMAT - its core inside the
  model's layers and past what a pass cannot repeat (every core layer neither a KV source nor Engram's, its compressed
  KV a source's before the core, the candidate blocks' source before it: a pass then reads the prelude's state and
  writes only its own windows); 2 .. DS4_LOOP_PASSES_MAX trained passes; hidden and hc_mult the model's; both ranks
  powers of two to DS4_LOOP_RANK_MAX; the adapters' scale a positive number; `control` false (adapters on the first
  pass: not implemented); `delta_rms_match` false or left out (true: the entry's delta scaled to the anchor's RMS and
  gated by tanh(gm) - not implemented; the entry here is `gm delta`); lora_round "trainer"; the core's adapter layers
  the core's, the coda's one or more of those past it (`coda` and adapters.coda.layers the same list, and
  `coda_lora_layers`, when given, its count; a layer past the core not listed runs stock) - each part's
  adapter_config.json agreeing (its rank, alpha / rank the scale, its layers, wo_a's groups the model's, its targets,
  no routed experts adapted). every tensor of the three files given its role and checked - its name, its dims (the
  model's: ds4_lora_dims; an entry's [hc][n_embd] gates, [2 n_embd][entry_rank] a, [entry_rank][n_embd] b), F32 or
  BF16 - and every role filled once: a tensor no role takes, one missing, of another shape or type refused. NULL with
  the file, key or tensor and why in err. the files' headers are read, not their values (the forward reads them).

ds4_loop_destroy
  the loop and its files. NULL is nothing to do.

ds4_loop_visits, ds4_loop_visit
  the prelude and the core's pass 0 (visits 0 .. core_end - 1: layer v, pass 0), then pass p = 1 .. T - 1's core
  (layers core_start .. core_end - 1 again), then the coda (pass 0). T 1 or below: visit v layer v, pass 0 - the
  stock forward's order. n_layers + (T - 1) (core_end - core_start) visits.

ds4_loop_slot
  pass 0's slot its layer's; pass p > 0's core layer l at n_layers + (p - 1) (core_end - core_start) + l - core_start -
  a sequence keeps n_layers + (T - 1) (core_end - core_start) windows.
*/
