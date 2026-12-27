#ifndef OSMOS_HY4_FORWARD_H
#define OSMOS_HY4_FORWARD_H

/* Hy4-flash's forward on one GPU: the weights whole in its memory but the Engram table, whose rows come from the SSD
   a step at a time; a sequence's state its sparse layers' latent cache, token keys and pooled groups, its sliding
   layers' rings, its last tokens (the next step's n-grams). two maths, each a token's bits however its sequence is
   split into steps: a prompt's (hy4_step_read) the matrix cores', a decode's (hy4_step_runs) the matvecs' */

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/hy4/weights.h"
#include "osmos/gpu/kept.h"
#include "osmos/mem/tier.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/state_io.h"
#include "osmos/run/fit.h"
#include "osmos/run/probe.h"

#define HY4_MAX_BACK 8                 /* the tokens a sequence can drop (a drafted round's) */
#define HY4_IX_SPREAD "the indexer's spread scratch" /* its allocation's name (osmos_hip: the fault seam's too) */
#define HY4_MAX_RUNS 64                /* a step's sequences at most */

typedef struct Hy4Forward Hy4Forward;
typedef struct Hy4Seq Hy4Seq;

typedef struct Hy4Options
{
  uint32_t max_tokens; /* a step's tokens at most */
  uint32_t max_ctx;    /* a sequence's positions at most (its state sized for them) */
  uint32_t logit_rows; /* the logits' rows a step keeps at most (0: max_tokens) */
  bool kv_f32;         /* MLA's cache rows F32 (the reference's checks); else the latent Q8_0 and the rope part F32
                          (hy4_mla_row_bytes) */
  bool head_q8;        /* a BF16 head read as its Q8_0 copy (ggml's rounding, made at load): half its reads */
  uint64_t budget;     /* the build's bytes, the routed experts' room what the rest leaves (experts_plan): streamed
                          through the membrane past it; 0 the least (a layer's experts); FIT_BUDGET_NOW this
                          machine's room as it stands (experts_fit_now) - a test's, a bench's */
  struct OsmosLedger *ledger; /* the forward's, its sequences' and its drafter's every allocation counted in it
                                 (osmos/mem/ledger.h: borrowed - the engine's, outliving the forward); NULL nothing */
  const char *dfly; /* DFly2, the drafter (below), made with the forward: its safetensors' path, or NULL */
  bool dfly_q8;     /* its matrices and the drafts' head Q8_0 (ggml's rounding of the BF16): half the reads */
  bool no_int8;     /* the routed experts' int8 decode off (OsmosOptions' no_int8: a pack's "int8": false) - their f16 / F32 path at
                            every step */
  bool int4;        /* opt-in W4A4 (--int4): RHT32 + gs=32 symmetric signed INT4 resident dense & routed experts */
  bool int4_dense; /* with int4: the routed experts kept in source precision (--int4-dense); without it every one is
                     W4H32 or the build refused - the maths never depend on the budget */
  uint32_t kv_tokens; /* shared sparse-layer KV+groups pool capacity in tokens (0: max_ctx) */
  OsmosDenseQuant dense_quant;     /* opt-in dynamic GPU dense quantization (--q8-dense / --q5k-dense) */
  const OsmosCalib *calib;         /* optional borrowed imatrix calibration weights for Q5_K */
  const OsmosAdapter *adapter;     /* optional runtime residual-direction adapter (borrowed) */
  OsmosAdapterOverride adapter_ov; /* runtime adapter overrides (0/NULL = file defaults) */
  uint32_t lanes;                  /* concurrent sequences reserved past experts on discrete GPUs (0: 1) */
  const uint64_t *picks;           /* optional [(n_layers - n_dense) * n_experts] hot-expert ranking counts */
  int devices[OSMOS_MAX_GPUS];     /* GPU device IDs for multi-GPU pipeline split (n_devices <= 1: single GPU) */
  uint32_t n_devices;              /* 0 or 1: current device; 2..OSMOS_MAX_GPUS: pipeline layer split */
} Hy4Options;

/* the weights to the GPU (every tensor but the Engram table, read from `fds`' files as the step needs its rows: the
   model's open descriptors, by file), a step's buffers; NULL and err for a model refused, memory the GPU refuses */
Hy4Forward *hy4_forward_create(const Hy4Weights *w, const int *fds, const Hy4Options *o, char err[OSMOS_ERR]);
void hy4_forward_destroy(Hy4Forward *f);
/* the build's bytes (its fixed part - weights, buffers - and its experts' pinned host slots), and whether every expert
   is resident (decode's tables then the GPU's) */
uint64_t hy4_forward_bytes(const Hy4Forward *f);
bool hy4_forward_whole(const Hy4Forward *f);
float hy4_forward_resident_frac(const Hy4Forward *f);
const uint64_t *hy4_forward_picks(const Hy4Forward *f);
uint64_t hy4_forward_kv_bytes(const Hy4Forward *f);
uint64_t hy4_kv_page_bytes(const Hy4Geometry *g, bool kv_f32);
uint32_t hy4_forward_kv_pages(const Hy4Forward *f);
uint32_t hy4_forward_kv_used(const Hy4Forward *f);
bool hy4_forward_kv_full(const Hy4Forward *f);
void hy4_forward_kv_shuffle(Hy4Forward *f, uint64_t seed);
struct OsmosCalibTap;
void hy4_forward_dq_note(const Hy4Forward *f, char *out, size_t cap);
void hy4_forward_extra_mem(const Hy4Forward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note,
                           size_t note_cap);
bool hy4_calib_register(const Hy4Forward *f, struct OsmosCalibTap *tap, char err[OSMOS_ERR]);

Hy4Seq *hy4_seq_create(Hy4Forward *f, char err[OSMOS_ERR]);
void hy4_seq_destroy(Hy4Seq *s);
bool hy4_seq_reset(Hy4Seq *s, char err[OSMOS_ERR]); /* oseq_reset's contract (osmos/run/engine.h) */
int32_t hy4_seq_position(const Hy4Seq *s);
bool hy4_seq_broken(const Hy4Seq *s);
uint32_t hy4_seq_pages(const Hy4Seq *s);

/* runs sequences' tokens in one step (seqs[i] the next lens[i] tokens, consecutive; each once): every matrix read once
   for all of them, each sequence's caches, keys, rings and n-grams its own - a token's bits the same however the
   sequences share the step or a sequence's tokens are split into steps. the kept rows' logits (hy4_row_logits): a
   row kept unless its token is before its sequence's prompt end - 1 (hy4_seq_prompt). false with why, every sequence
   unchanged, for a refusal before the work; false after it began (a GPU call or a read failed): the step's sequences
   refused from then on (hy4_seq_fail's), until a load */
bool hy4_step_runs(Hy4Forward *f, Hy4Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR]);
/* the same step in a prompt's math (the engine's read): the matrices and the experts on the matrix cores (mm), its
   bits a prompt's however it is split - not a decode's (two maths, as DeepSeek's and q35's: DESIGN.md). false past
   it as hy4_step_runs, and for an activation past f16's range (the step refused) */
bool hy4_step_read(Hy4Forward *f, Hy4Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR]);
/* one sequence, its last `rows` rows' logits on the host (hy4_logits: rows x n_vocab) - the checks' form: a step past
   HY4_MV_TOKENS tokens a prompt's math, the rest a decode's */
#define HY4_MV_TOKENS 4
bool hy4_step(Hy4Forward *f, Hy4Seq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[OSMOS_ERR]);
const float *hy4_logits(const Hy4Forward *f);
/* the last step's kept rows (osmos/gpu/kept.h): the engine reads and picks a row through it */
void hy4_kept(const Hy4Forward *f, KeptView *k);
/* row's logits (device, n_vocab floats) of the last hy4_step_runs, NULL for a row not kept */
const float *hy4_row_logits(const Hy4Forward *f, uint32_t row);
/* the greatest token of each of rows row0 .. row0 + rows - 1 (the lowest among equals); false for a row not kept */
bool hy4_greedy(Hy4Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR]);
/* a tap, when set: every layer's streams after it (n x hc x n_embd, the GPU's) - the checks against the reference */
typedef void (*hy4_tap_fn)(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t hc, uint32_t dim);
void hy4_forward_tap(Hy4Forward *f, hy4_tap_fn fn, void *arg);
/* the forward's named steps (OsmosProbe, osmos/run/probe.h), a calibration's sums - each dense matrix's input, n rows:
   "eg_x" (the Engram's kv), "attn_x" (q_a, kv_a, gate, the indexer's k and weights), "q_x" (q_b, the indexer's q),
   "attn_out_x" (the output), "ffn_x" (a dense layer's gate and up; a MoE layer's router, routed_down, shared gate and
   up), "ffn_down_x" (a dense layer's down), "rin" (the routed experts' gate and up, a token's row), "routed_up_x",
   "sh_down_x"; a prompt's (a read) MoE layer also "route_idx" (n x K picks, ints), "route_rows" (each pick's row,
   ints) and "exp_h" (the experts' down input by row, F32: the weighted SwiGLU, made apart under a probe - the read
   writes it f16 by slot); "head_x" (layer -1: the kept rows' head input). the absorptions (k_b, v_b) not seen.
   NULL stops it */
void hy4_forward_probe(Hy4Forward *f, OsmosProbe fn, void *arg);

/* the prompt ends at end (its last token end - 1): rows before it not kept (the head not run for them) */
bool hy4_seq_prompt(Hy4Seq *s, uint32_t end);
/* the tokens a sequence can drop (HY4_MAX_BACK at most; 0 after a load or a new one), and the drop: every state as
   before them - the bits of never having run them (a group their keys completed pooled again when its keys land
   again). false past the reach, unchanged */
uint32_t hy4_seq_reach(const Hy4Seq *s);
bool hy4_seq_rollback(Hy4Seq *s, uint32_t n);
/* a sequence refused (every step, rollback, save) until a load: an engine's batch that failed past its step */
void hy4_seq_fail(Hy4Seq *s);
/* a 64-bit key of what a saved state depends on (its format, the geometry, the model's files) */
uint64_t hy4_identity(const Hy4Forward *f);
void hy4_forward_adapter_note(const Hy4Forward *f, char *out, size_t cap);
/* DFly2 / DFly2.1, the release's drafter: its five layers read from the release's own safetensors
   (Hy4-flash DFly2: model-00148-of-00148.safetensors, block=6 / 5 drafts, slot0 fusion, hidden_correction;
    Hy4.1-flash DFly2.1: model-00132-of-00132.safetensors, block=8 / 7 drafts, fuse012, sample_from_anchor,
    low-rank logit_correction + confidence_head) onto the GPU beside the forward; each layer attends causally to its
   target sparse layer's keys for the last accepted token (that layer's indexer picks, kept by every step) and the
   block's own rows (written into that layer's cache past the position: a verify's step writes its own over them).
   made with the forward (Hy4Options' dfly): the forward refused, err said, for a file not the drafter or not this
   model's shapes. dfly_q8: its matrices (and BF16 target heads) quantized to Q8_0 (ggml's rounding of the BF16) - half
   the reads; a draft's precision moves how many are accepted, never the tokens. hy4_dfly_max_drafts returns the loaded
   drafter's maximum drafts per pass (5 for DFly2, 7 for DFly2.1, 0 without a drafter). hy4_seq_draft: up to `most`
   drafts after y (hy4_dfly_max_drafts(f) at most), each kept while its confidence is at least conf_min and their
   product at least cum_min - the count; 0 when the last step kept no snapshot of the position before (a load, a prompt
   not run to its end) or the block would pass max_ctx; -1 with why on a GPU failure. hy4_seq_draft_all: up to
   HY4_DRAFT_LANES sequences (each once) in one pass, each of them a block of `most` drafts (hy4_seq_draft_most's, the
   same for every lane: refused otherwise) - every lane's rows through the layers' matrices together (each lane's keys,
   target picks and attention its own), the correction and the head once a chain step for them all; lane i's drafts at
   drafts / conf + i * stride, its count counts[i], each the bits of drafting it alone (hy4_seq_draft: draft_all of
   one); false with why */
#define HY4_DFLY_DRAFTS 5
#define HY4_DFLY_MAX_DRAFTS 7
#define HY4_DFLY_LAYERS 5
#define HY4_DRAFT_LANES 8 /* a draft pass's most sequences: MV_MAX_TOKENS, the head's and correction's one-row matvecs'
                             rows a launch (their weights read once for them all) */
uint32_t hy4_dfly_max_drafts(const Hy4Forward *f);
bool hy4_dfly_has_conf(const Hy4Forward *f);
int hy4_seq_draft(Hy4Forward *f, Hy4Seq *s, int32_t y, uint32_t most, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR]);
uint32_t hy4_seq_draft_most(const Hy4Forward *f, const Hy4Seq *s, int32_t y, uint32_t most);
bool hy4_seq_draft_ready(const Hy4Seq *s);
bool hy4_seq_draft_all(Hy4Forward *f, Hy4Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t most,
                       float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR]);

/* a sequence as one byte string (a header, every layer's rows below the position, the rings, the last tokens, then a
   sum) - load refuses another identity or format, a size not its position's, a damaged string: the sequence then
   empty */
uint64_t hy4_seq_state_bytes(const Hy4Seq *s);
bool hy4_seq_save_to(const Hy4Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR]);
bool hy4_seq_load_from(Hy4Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR]);

/* a lightweight mark of the same sequence: only its O(1) sliding rings and sparse key rings (skipping the sparse
   layers' paged MLA cache and pooled groups, which only grow past pos). hy4_seq_mark_load rewinds to h.pos <= s->pos
   and trims any physical KV pages past h.pos back to the shared pool */
uint64_t hy4_seq_mark_bytes(const Hy4Seq *s);
uint64_t hy4_seq_mark_bytes_back(const Hy4Seq *s, uint32_t back);
bool hy4_seq_mark_save(const Hy4Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool hy4_seq_mark_save_back(const Hy4Seq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool hy4_seq_mark_load(Hy4Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR]);

#endif
