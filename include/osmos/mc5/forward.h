#ifndef OSMOS_MC5_FORWARD_H
#define OSMOS_MC5_FORWARD_H

/* MiniCPM5's forward on one GPU: the weights in its memory (the routed experts whole, or through the membrane past
   the budget); a sequence's state its layers' Q8_0 keys and values in the paged pool, nothing else - a rollback is a
   position. two maths, each a token's bits however its sequence is split into steps: a prompt's (mc5_step_read) the
   matrix cores', a decode's (mc5_step_runs) the matvecs' */

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/kept.h"
#include "osmos/mc5/weights.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/state_io.h"
#include "osmos/run/fit.h"
#include "osmos/run/probe.h"

#define MC5_MAX_BACK 8  /* the tokens a sequence can drop (a drafted round's) */
#define MC5_MAX_RUNS 64 /* a step's sequences at most */

typedef struct Mc5Forward Mc5Forward;
typedef struct Mc5Seq Mc5Seq;
struct Q4xDflash;

typedef struct Mc5Options
{
  uint32_t max_tokens; /* a step's tokens at most */
  uint32_t max_ctx;    /* a sequence's positions at most */
  uint32_t logit_rows; /* the logits' rows a step keeps at most (0: max_tokens) */
  uint64_t budget;     /* the build's bytes, the routed experts' room what the rest leaves (experts_plan): streamed
                          through the membrane past it; 0 the least; FIT_BUDGET_NOW this machine's room as it stands */
  struct OsmosLedger *ledger;      /* every allocation of the forward, its sequences and its drafter counted in it
                                      (borrowed: outlives the forward); NULL counts nothing */
  bool no_int8;                    /* the routed experts' int8 decode off (a pack's "int8": false) */
  uint32_t kv_tokens;              /* the paged KV pool's capacity in tokens (0: max_ctx) */
  const struct Q4xDflash *dspark;  /* the drafter (q4x_dflash_create_for against these weights), or NULL: its taps
                                      kept by every step, its rings a sequence's; borrowed, outlives the forward */
  uint32_t dspark_window;          /* the drafter's context ring, positions back (0: Q4X_DFLASH_WINDOW_MAX) */
  bool dspark_q8;                  /* its matrices and markov rows held Q8_0 (ggml's rounding of the file's BF16, made
                                      at load): half their reads; a draft's precision moves its acceptance, never the
                                      tokens */
  bool int4;                       /* opt-in W4A4 (--int4): repack eligible dense + resident routed MoE experts to W4H32 */
  bool int4_dense; /* with int4: the routed experts kept in source precision (--int4-dense); without it every one is
                     W4H32 or the build refused - the maths never depend on the budget */
  OsmosDenseQuant dense_quant;     /* opt-in dynamic GPU dense quantization (--q8-dense / --q5k-dense) */
  const OsmosCalib *calib;         /* optional borrowed imatrix calibration weights for Q5_K */
  const OsmosAdapter *adapter;     /* optional runtime residual-direction adapter (borrowed) */
  OsmosAdapterOverride adapter_ov; /* runtime adapter overrides (0/NULL = file defaults) */
} Mc5Options;

/* the weights to the GPU, a step's buffers; NULL and err for a model refused, memory the GPU refuses */
Mc5Forward *mc5_forward_create(const Mc5Weights *w, const Mc5Options *o, char err[OSMOS_ERR]);
void mc5_forward_destroy(Mc5Forward *f);
uint64_t mc5_forward_bytes(const Mc5Forward *f);
bool mc5_forward_whole(const Mc5Forward *f);
float mc5_forward_resident_frac(const Mc5Forward *f);
uint64_t mc5_forward_kv_bytes(const Mc5Forward *f);
uint32_t mc5_forward_kv_pages(const Mc5Forward *f);
uint32_t mc5_forward_kv_used(const Mc5Forward *f);
bool mc5_forward_kv_full(const Mc5Forward *f);
void mc5_forward_kv_shuffle(Mc5Forward *f, uint64_t seed);
struct OsmosCalibTap;
void mc5_forward_dq_note(const Mc5Forward *f, char *out, size_t cap);
bool mc5_calib_register(const Mc5Forward *f, struct OsmosCalibTap *tap, char err[OSMOS_ERR]);

Mc5Seq *mc5_seq_create(Mc5Forward *f, char err[OSMOS_ERR]);
void mc5_seq_destroy(Mc5Seq *s);
bool mc5_seq_reset(Mc5Seq *s, char err[OSMOS_ERR]); /* oseq_reset's contract (osmos/run/engine.h) */
int32_t mc5_seq_position(const Mc5Seq *s);
uint32_t mc5_seq_pages(const Mc5Seq *s);

/* runs sequences' tokens in one step (seqs[i] the next lens[i] tokens, consecutive; each once): every matrix read once
   for all of them, each sequence's cache its own - a token's bits the same however the sequences share the step or a
   sequence's tokens are split into steps. the kept rows' logits (mc5_row_logits): a row kept unless its token is
   before its sequence's prompt end - 1 (mc5_seq_prompt). false with why, every sequence unchanged, for a refusal
   before the work; false after it began (a GPU call failed): the step's sequences refused (mc5_seq_fail's) until a
   load */
bool mc5_step_runs(Mc5Forward *f, Mc5Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR]);
/* the same step in a prompt's math (the matrices and experts on the matrix cores), its bits a prompt's however it is
   split - not a decode's. false as mc5_step_runs, and for an activation past f16's range (the step refused) */
bool mc5_step_read(Mc5Forward *f, Mc5Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR]);
/* one sequence, its last `rows` rows' logits on the host (mc5_logits: rows x n_vocab) - the checks' form: a step past
   MC5_MV_TOKENS tokens a prompt's math, the rest a decode's */
#define MC5_MV_TOKENS 4
bool mc5_step(Mc5Forward *f, Mc5Seq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[OSMOS_ERR]);
const float *mc5_logits(const Mc5Forward *f);
void mc5_kept(const Mc5Forward *f, KeptView *k);
const float *mc5_row_logits(const Mc5Forward *f, uint32_t row);
bool mc5_greedy(Mc5Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR]);
/* a tap, when set: every layer's residual after it (n x n_embd, the GPU's) - the checks against the reference */
typedef void (*mc5_tap_fn)(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t dim);
void mc5_forward_tap(Mc5Forward *f, mc5_tap_fn fn, void *arg);
/* the forward's named steps (OsmosProbe): "attn_x" (q, gate, k, v's input), "attn_out_x" (the output's: the gated
   attention), "ffn_x" (a dense layer's gate and up; a MoE layer's router, shared gate and up), "ffn_down_x",
   "sh_down_x", "head_x" (layer -1). NULL stops it */
void mc5_forward_probe(Mc5Forward *f, OsmosProbe fn, void *arg);

bool mc5_seq_prompt(Mc5Seq *s, uint32_t end);
bool mc5_seq_draft_ready(const Mc5Seq *s);
uint32_t mc5_seq_reach(const Mc5Seq *s);
bool mc5_seq_rollback(Mc5Seq *s, uint32_t n);
void mc5_seq_fail(Mc5Seq *s);
uint64_t mc5_identity(const Mc5Forward *f);
void mc5_forward_adapter_note(const Mc5Forward *f, char *out, size_t cap);

/* DSpark (a forward made with Mc5Options' dspark): seed the drafter's context at positions from .. to - 1 from the
   sequence's last step's taps, and draft up to max tokens after y (the token at the sequence's position) -
   q4x_dflash_seed / q4x_dflash_draft's contracts (osmos/dflash/dflash_core.h), the drafts capped where their verify
   would leave the reach. mc5_dspark_draft_all: up to MC5_DRAFT_LANES sequences (each once), a block each, each lane's
   drafts the bits of drafting it alone */
#define MC5_DRAFT_LANES 8
bool mc5_dspark_seed(Mc5Forward *f, Mc5Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR]);
bool mc5_dspark_seed_all(Mc5Forward *f, Mc5Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                         char err[OSMOS_ERR]);
int mc5_dspark_draft(Mc5Forward *f, Mc5Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min,
                     int32_t *drafts, float *conf, char err[OSMOS_ERR]);
bool mc5_dspark_draft_all(Mc5Forward *f, Mc5Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                          float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                          char err[OSMOS_ERR]);

/* a sequence as one byte string (a header, the layers' rows below the position, then a sum) - load refuses another
   identity or format, a size not its position's, a damaged string: the sequence then empty. a mark: the position
   alone (the rows below it only grow) */
uint64_t mc5_seq_state_bytes(const Mc5Seq *s);
bool mc5_seq_save_to(const Mc5Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR]);
bool mc5_seq_load_from(Mc5Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR]);
uint64_t mc5_seq_mark_bytes(const Mc5Seq *s);
bool mc5_seq_mark_save(const Mc5Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool mc5_seq_mark_load(Mc5Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR]);

#endif
