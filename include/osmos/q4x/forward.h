#ifndef OSMOS_Q4X_FORWARD_H
#define OSMOS_Q4X_FORWARD_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/kept.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/mrope.h"
#include "osmos/model/state_io.h"
#include "osmos/run/fit.h"
#include "osmos/run/probe.h"
#include "osmos/q4x/weights.h"
#include "osmos/recur/recur.h"

/* a sequence's states kept behind its latest: a rollback's reach - a drafter's most drafts a round (OSMOS_MAX_BLOCK,
   the engine's), each a DeltaNet layer's S a slot */
#define Q4X_MAX_BACK 8
/* the MTP head's most drafts a round */
#define Q4X_MTP_BLOCK 8
/* the MTP head's draft scored over the vocabulary's first ids alone (BPE's order: the frequent first, matching
   Q4X_DF_VOCAB's 96K English/code shortlist). a draft is a proposal: the answer's bits are the verify step's */
#define Q4X_MTP_VOCAB 98304
/* DFlash2's shortlist: 96K rows (2.53x smaller than Qwen4's 248K vocab) recovers full-vocab English/code acceptance
   that falls in [65536, 98304) while cutting LM head + topk/softmax latency */
#define Q4X_DF_VOCAB 98304
/* the MTP head's drafts a round by their cost (draft_depth_*, osmos/run/draft.h; Q4xOptions' no_draft_depth: the
   floors alone): a verified draft's row and a head step, each a part of a one-token step, and the head's calibration
   (a draft taken at confidence c ^ gamma) - measured on Qwen4-35B-A3B-FP8 (default and --int4) with Q4_0 96K shortlist
   head (step 1.34 ms vs 2.06 ms BF16R) and per-lane verify fanout buckets (<=4, <=8, >8 lanes; keeping 1..4 lanes on
   the same bucket preserves exact oseq_draft == oseq_draft_all parity up to 4 concurrent sequences) */
#define Q4X_MTP_DEPTH {Q4X_MTP_ROW, Q4X_MTP_STEP, Q4X_MTP_GAMMA}
#define Q4X_MTP_ROW 0.10f
#define Q4X_MTP_STEP 0.042f
#define Q4X_MTP_GAMMA 1.4f
#define Q4X_MTP_LANES {4u, 8u}
#define Q4X_MTP_ROW_FP8 {0.10f, 0.13f, 0.16f}
#define Q4X_MTP_ROW_INT4 {0.10f, 0.13f, 0.16f}
#define Q4X_MTP_STEP_FP8_Q4 0.042f
#define Q4X_MTP_STEP_FP8_RAW 0.064f
#define Q4X_MTP_STEP_INT4_Q4 0.059f
#define Q4X_MTP_STEP_INT4_RAW 0.090f
#define Q4X_MTP_GAMMA_FP8 1.4f
#define Q4X_MTP_GAMMA_INT4 1.9f

static inline void q4x_mtp_depth_costs(uint32_t n_lanes, bool is_int4, bool q4_head, float *row_out, float *step_out,
                                       float *gamma_out)
{
  static const uint32_t lanes[] = Q4X_MTP_LANES;
  static const float row_fp8[] = Q4X_MTP_ROW_FP8, row_int4[] = Q4X_MTP_ROW_INT4;
  size_t bucket = 0;
  while (bucket < sizeof lanes / sizeof *lanes && n_lanes > lanes[bucket])
    bucket++;
  if (row_out)
    *row_out = is_int4 ? row_int4[bucket] : row_fp8[bucket];
  if (step_out)
    *step_out = is_int4 ? (q4_head ? Q4X_MTP_STEP_INT4_Q4 : Q4X_MTP_STEP_INT4_RAW)
                        : (q4_head ? Q4X_MTP_STEP_FP8_Q4 : Q4X_MTP_STEP_FP8_RAW);
  if (gamma_out)
    *gamma_out = is_int4 ? Q4X_MTP_GAMMA_INT4 : Q4X_MTP_GAMMA_FP8;
}
#define Q4X_MAX_TAPS 8 /* Q4xOptions' tap layers at most */

typedef struct Q4xForward Q4xForward;
typedef struct Q4xSeq Q4xSeq;
typedef struct Q4xDflash Q4xDflash; /* osmos/q4x/dflash.h */


typedef struct Q4xOptions
{
  uint32_t max_ctx;    /* a sequence's most positions */
  uint32_t max_tokens; /* a step's most tokens */
  bool stream_ngram;   /* the n-gram table read from its file a step's rows at a time, not held in GPU memory */
  const int32_t *tap_layers; /* layers whose output a step keeps (q4x_taps: a drafter's features), ascending */
  uint32_t n_taps;           /* how many (Q4X_MAX_TAPS at most); 0: none */
  const Q4xDflash *dflash;   /* a DFlash2 drafter (q4x_dflash_*), its taps the step's; NULL: none */
  uint64_t budget;           /* the build's bytes, the routed experts' room what the rest leaves (experts_plan): streamed
                                through the membrane past it; 0 the least (a layer's experts); FIT_BUDGET_NOW this
                                machine's room as it stands (experts_fit_now) */
  struct OsmosLedger *ledger; /* every allocation of the forward and its sequences counted in it; borrowed, outlives
                                 the forward; NULL counts nothing */
  const char *npu; /* the NPU beside the GPU, made with the forward: its kernels' directory (npu_open's), or NULL. its
                      bits are another forward's (q4x_identity tells them apart) */
  float npu_share; /* the part of an eligible layer's prompt picks it takes, in (0, 1) (whole 128-token entries; an
                      IQ2_S layer's scaled by its cost) */
  bool no_int8;    /* the routed experts' int8 decode off (OsmosOptions' no_int8: a pack's "int8": false) - their f16 / F32 path at
                            every step */
  uint32_t kv_tokens; /* total tokens in the shared GPU KV cache pool across all sequences (0: max_ctx) */
  bool no_draft_depth; /* the MTP head's drafts a round under the floors alone, not by their cost (Q4X_MTP_DEPTH) */
  uint64_t kv_bytes;  /* or the pool's bytes at most (0: kv_tokens): its whole pages, a page every attention slot's */
  RecurOptions recur; /* a recurrent-depth ("looped") adapter (osmos/recur/recur.h): its path and passes - {0}: none */
  bool vision; /* steps take image rows (q4x_step_spans): their rotary tables' and rows' buffers made with it */
  uint32_t df_vocab; /* DFlash2 shortlist vocab rows scored by the head (0: full valid_vocab; engine sets Q4X_DF_VOCAB) */
  uint32_t logit_rows; /* logits rows allocated on device (0: max_tokens; < max_tokens caps kept rows per step) */
  bool int4;         /* opt-in W4A4 (--int4): repack eligible dense + resident routed MoE experts to W4H32 */
  bool int4_dense; /* with int4: the routed experts kept in source precision (--int4-dense); without it every one is
                     W4H32 or the build refused - the maths never depend on the budget */
  uint32_t lanes;  /* planned concurrent sequence lanes for discrete-GPU VRAM reserve sizing (0: 1 lane) */
  int devices[8];  /* explicit GPU device IDs for multi-GPU layer split (n_devices <= 1: single current device) */
  uint32_t n_devices;
  OsmosDenseQuant dense_quant; /* opt-in dynamic GPU dense quantization (--q8-dense / --q5k-dense) */
  const OsmosCalib *calib;     /* optional borrowed imatrix calibration weights for Q5_K */
  const OsmosAdapter *adapter; /* engine-wide residual-direction adapter (osmos/model/adapter.h; NULL: none) */
  OsmosAdapterOverride adapter_ov;
} Q4xOptions;

/* a step's image rows (osmos/run/engine.h's OsmosSpan): the step's tokens t .. t + n - 1 take rows [n][n_embd] F32
   (an image's from its row `from`) in place of their embeddings, at their grid's rotary positions (mrope_run) */
typedef struct Q4xSpan
{
  uint32_t t, n, from;
  MropeGrid grid;
  const float *rows;
} Q4xSpan;

Q4xForward *q4x_forward_create(const Q4xWeights *w, const Q4xMtp *mtp, uint32_t max_ctx, uint32_t max_tokens,
                               char err[OSMOS_ERR]);
Q4xForward *q4x_forward_create_with(const Q4xWeights *w, const Q4xMtp *mtp, const Q4xOptions *o, char err[OSMOS_ERR]);
void q4x_forward_destroy(Q4xForward *f);
void q4x_forward_probe(Q4xForward *f, OsmosProbe fn, void *arg);
typedef void (*q4x_tap_fn)(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t hc, uint32_t dim);
void q4x_forward_tap(Q4xForward *f, q4x_tap_fn fn, void *arg);
/* the build's bytes (its fixed part and its experts' pinned host slots) */
uint64_t q4x_kv_page_bytes(const Q4xGeometry *g, bool has_mtp, uint32_t attn_slots);
uint64_t q4x_forward_bytes(const Q4xForward *f);
uint64_t q4x_forward_kv_bytes(const Q4xForward *f);
uint32_t q4x_forward_kv_pages(const Q4xForward *f);
uint32_t q4x_forward_kv_used(const Q4xForward *f);
const char *q4x_forward_recur_line(const Q4xForward *f); /* the looped adapter's load line (recur_line), "" none */
void q4x_forward_adapter_note(const Q4xForward *f, char *out, size_t cap);
bool q4x_forward_kv_full(const Q4xForward *f);
bool q4x_forward_can_mark_back(const Q4xForward *f);
void q4x_forward_kv_shuffle(Q4xForward *f, uint32_t seed);
bool q4x_forward_whole(const Q4xForward *f);
float q4x_forward_resident_frac(const Q4xForward *f);
void q4x_forward_extra_mem(const Q4xForward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note,
                           size_t note_cap);
struct OsmosCalibTap;
void q4x_forward_dq_note(const Q4xForward *f, char *out, size_t cap);
bool q4x_calib_register(const Q4xForward *f, struct OsmosCalibTap *tap, char err[OSMOS_ERR]);
void q4x_forward_side_spin(Q4xForward *f, uint32_t us);
/* npu_run's calls, launches and the host's time in them; the parts wanted, and those the tables' whole entries gave */
void q4x_forward_npu_stats(const Q4xForward *f, uint64_t *calls, uint64_t *parts, double *wait_us, uint64_t *wanted,
                           uint64_t *taken);

Q4xSeq *q4x_seq_create(Q4xForward *f, char err[OSMOS_ERR]);
bool q4x_seq_reset_to(Q4xSeq *s, char err[OSMOS_ERR]); /* oseq_reset's (osmos/run/engine.h) */
void q4x_seq_destroy(Q4xSeq *s);
int32_t q4x_seq_position(const Q4xSeq *s);
uint32_t q4x_seq_pages(const Q4xSeq *s);
bool q4x_seq_draft_ready(const Q4xSeq *s);
uint32_t q4x_seq_reach(const Q4xSeq *s);
bool q4x_seq_rollback(Q4xSeq *s, uint32_t n);
bool q4x_seq_prompt(Q4xSeq *s, uint32_t end);
void q4x_seq_fail(Q4xSeq *s);
uint64_t q4x_identity(const Q4xForward *f);
uint64_t q4x_seq_state_bytes(const Q4xSeq *s);
bool q4x_seq_save_to(const Q4xSeq *s, StateSink sink, void *ctx, char err[OSMOS_ERR]);
bool q4x_seq_load_from(Q4xSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR]);
uint64_t q4x_seq_mark_bytes(const Q4xSeq *s);
bool q4x_seq_mark_save(const Q4xSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool q4x_seq_mark_save_back(const Q4xSeq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool q4x_seq_mark_load(Q4xSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR]);

#define Q4X_MAX_RUNS 64 /* a step's sequences at most (q4x_step) */
void q4x_forward_reading(Q4xForward *f, bool on);
bool q4x_forward_int8(const Q4xForward *f);
/* whether its looped adapter runs Prompt-Split (osmos/recur/recur.h): the engine then reads apart - a prompt's steps
   read (q4x_forward_reading), every row of them unbridged */
bool q4x_forward_split(const Q4xForward *f);
bool q4x_step(Q4xForward *f, Q4xSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
              uint32_t row0, char err[OSMOS_ERR]);
bool q4x_step_spans(Q4xForward *f, Q4xSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                    uint32_t row0, const Q4xSpan *spans, uint32_t n_spans, char err[OSMOS_ERR]);
bool q4x_vision(const Q4xGeometry *g, uint8_t *axis);
void q4x_seq_positions(const Q4xSeq *s, int32_t c0, uint32_t n, MropePos *out);
bool q4x_batch(Q4xForward *f, Q4xSeq *s, const int32_t *tokens, uint32_t n, uint32_t row0, char err[OSMOS_ERR]);
const float *q4x_logits(const Q4xForward *f);
bool q4x_kept(const Q4xForward *f, uint32_t row);
const float *q4x_taps(const Q4xForward *f);
/* the last step's kept rows (osmos/gpu/kept.h): the engine reads and picks a row through it */
void q4x_kept_view(const Q4xForward *f, KeptView *k);
bool q4x_greedy(Q4xForward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR]);

bool q4x_mtp_seed(Q4xForward *f, Q4xSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR]);
bool q4x_mtp_seed_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *from, const int32_t *to, uint32_t n,
                      char err[OSMOS_ERR]);
int q4x_mtp_draft(Q4xForward *f, Q4xSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR]);
bool q4x_mtp_draft_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *y, uint32_t n, uint32_t max, float conf_min,
                       float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR]);

#define Q4X_DF_DRAFT_LANES 16 /* max sequences drafted together in one q4x_dflash_draft_all pass */
bool q4x_dflash_seed(Q4xForward *f, Q4xSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR]);
bool q4x_dflash_seed_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                         char err[OSMOS_ERR]);
int q4x_dflash_draft(Q4xForward *f, Q4xSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                     float *conf, char err[OSMOS_ERR]);
bool q4x_dflash_draft_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                          float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                          char err[OSMOS_ERR]);

#endif

/*
Q4xForward
  Qwen3.8-Flash-Next's forward on the GPU: every weight resident, its steps the kernels q4x_ops.h names, F32 between
  them. the attention dense over every position below OPS_Q4X_MAX_KEYS (QSA's selection not built: dense is its
  equal).

q4x_forward_create, q4x_forward_create_with
  the weights uploaded and the step's buffers for max_tokens tokens; NULL with why where the GPU's memory or a read
  refuses. max_ctx: a sequence's most positions (at most OPS_Q4X_MAX_KEYS). create is create_with's held table
  (stream_ngram false). stream_ngram: the n-gram layer's table (per_layer_token_embd) stays in its file - a step's
  rows (its tokens' ple_heads each) read at its start by rowread's workers into a pinned stage while the GPU runs the
  layers before the n-gram layer, copied in and gathered as the held table's: the same bits. tap_layers: each layer's
  output (its residual's hc streams'
  mean, q4x_tap) kept for every token of a step (q4x_taps); NULL with why for a layer past the model's, out of order,
  or more than Q4X_MAX_TAPS. taking them changes no bit of the step's logits. dflash: the drafter's buffers, its
  weights uploaded, each sequence its rings; its taps the step's (tap_layers then NULL, or the
  drafter's own); NULL with why for a drafter not of these weights (q4x_dflash_create's) or its codebooks not Q8_0.
  recur: a looped adapter (osmos/recur/recur.h), made before the KV pool and the experts (which take what is left):
  its schedule's visits in place of the layers, each core layer's pass p >= 1 its own state slot (DeltaNet state,
  QSA ring, paged KV slabs under the sequence's page IDs), the module's bridges around the visits; refused by name
  beside a DFlash2 drafter (its taps a layer's one visit) or the NPU. T = 1 or none: the stock forward, its slots its
  layers. kv_bytes: kv_tokens from the pool's bytes, a page every attention slot's slabs.

q4x_taps
  the last step's taps on the device, [token][n_taps][n_embd] F32 (the step's tokens in its order); NULL for a forward
  made with none.

q4x_forward_side_spin
  a test's: each small step's shared expert (the second stream's: q4x_moe_shared) after ~us of that stream's time -
  so the routed experts end first, and anything that read the shared expert without waiting would read it stale.
  0 (the default): none.

q4x_forward_probe
  fn sees each named step's output (the dump's names: l_last a layer, result_norm) on the device, n floats,
  synchronized: a test's window - and may write it, the step going on from what it wrote (a reference's values stood
  in: a layer's error alone). NULL stops it.

q4x_seq_create .. q4x_seq_position
  a sequence: its DeltaNet states and conv histories, the n-gram layer's conv history, its attention caches (max_ctx
  rows, Q8_0: q4x_kv_put), its last tokens; its position the tokens it holds.

q4x_seq_fail
  the sequence refused as after a failed step (q4x_step) - every step, rollback, save and draft until a load: for a
  caller whose batch failed past the sequence's own step (the engine's batch of more than Q4X_MAX_RUNS sequences, run
  as several steps), so its tokens are never fed twice.

q4x_seq_reach, q4x_seq_rollback
  how many of its last tokens a sequence can drop (its states kept behind: Q4X_MAX_BACK at most, 0 when new or just
  loaded) - and the drop: its last n tokens gone, every state as it was before them (the bits of never having run
  them). false for n past the reach, the sequence unchanged.

q4x_identity
  a 64-bit key of what a saved sequence depends on: the state's format, the geometry, the model's files (each one's
  name and size) - a state saved under another is refused.

q4x_seq_state_bytes .. q4x_seq_load_from
  a sequence as one byte string: a header (format, identity, position, last tokens), the n-gram conv history, each
  DeltaNet layer's state and conv history, each attention layer's cache rows below the position, then a 64-bit
  sum (StatePartsHash) of everything before it - its bytes, save (to a sink in pieces of at most STATE_CHUNK:
  osmos/model/state_io.h), load (from a source, the same). load refuses another identity or format, a size not the
  state's of its position, a position past max_ctx, a damaged state (the checksum read last, the parts sent as they
  come): the sequence then empty, position 0 (never part one state and part another).

q4x_seq_mark_bytes .. q4x_seq_mark_load
  a point the sequence goes back to (a conversation's prompt end): what a later token changes -
  the position and last tokens, the n-gram conv history, each DeltaNet layer's state and conv history, each attention
  layer's raw keys' ring - not the attention rows and pooled keys below the position, which only grow. so a mark is
  the sequence's own while it holds the same tokens below the mark's position (no load, reset or rollback under it
  since): load refuses a mark past the position or of another sequence's size, a broken sequence; the caller keeps
  the tokens. a mark's size is the same whatever the position.

q4x_step
  runs sequences' tokens in one step (seqs[i] the next lens[i] tokens, consecutive; each sequence once, runs 1 ..
  Q4X_MAX_RUNS): every weight read once for all of them (the matmuls and the experts on the step's tokens; each
  sequence's own - its n-gram history, conv histories, DeltaNet state, rotation, cache and attention - on its tokens
  alone), the logits at rows row0 .. in the tokens' order (a sequence told its prompt's end: q4x_seq_prompt's rows
  alone). each sequence as a q4x_batch of its tokens: the same bits, however the sequences share the step. false with
  why - every sequence then unchanged in position - for no runs, a
  run of no tokens, a sequence twice or of another forward, the tokens past max_tokens or a sequence past max_ctx.
  false after its work began (a GPU call failed, an activation past f16's range): its sequences' DeltaNet and n-gram
  rings part written, so each is refused from then on - every step, rollback, save and draft - until a state is
  loaded into it (or another sequence is made), never read on from a half-written state.

q4x_step_spans
  q4x_step with image rows (a forward made with vision): each span's tokens take its rows at the embedding, their n-gram
  rows the model's image token's (ple.image_token_id, else its EOS: llama.cpp's for an embedding's), and every token of
  a run whose positions are not text's alone (an image in it or before it) is rotated at its (t, h, w) - interleaved
  M-RoPE on the attention's q and k, the QSA indexer's q and its pooled keys (a block's at its first member's). a
  sequence's last cells' positions are its state's (Q4xSeq.mring: saved, loaded, marked, rolled back with it), and the
  MTP head's seed reads the step's rows and positions back. no span: q4x_step, the same bits (no table: each token at
  its cell). refused before any work: spans without vision, a span past its run, its positions refused (mrope_run).

q4x_vision
  whether the model takes image rows: its rotation's sections all interleaved M-RoPE's t, h and w (mrope_imrope: axis,
  rope_dim / 2 of them or NULL, each pair's), its QSA block within a position ring's reach (mrope_fits).

q4x_seq_positions
  cells c0 .. c0 + n - 1's rotary positions (each within the last MROPE_RING below the position): a test's window.

q4x_batch
  q4x_step of one sequence: n tokens (1 .. max_tokens) of it at its next positions; the logits of every one of them
  after it, rows row0 .. row0 + n - 1 of q4x_logits ([max_tokens][vocab] on the device: the rows outside left as they
  were - several sequences' steps one after another fill one table, row0 + n at most max_tokens). a token's results
  are the same bits however its sequence's tokens are split into batches. false with why for n out of range or past
  max_ctx; the sequence then unchanged in position (its state not to be read on: a refusal before any step runs).

q4x_forward_whole
  the forward's experts are a membrane's units, every one in memory and none to be evicted (membrane_whole): read
  from the model's files O_DIRECT into memory the GPU reads in place, their addresses a table on the device the MoE's
  entries are made from (q4x_expert_tiles' tab) - written once, a step asks the membrane nothing. false for a
  forward whose experts lie in their tensors as uploaded: a model an overlay's expert tensor stands in for.

q4x_seq_prompt, q4x_kept
  q4x_seq_prompt: the sequence's prompt ends at position end (its last token end - 1; 0, a new sequence's: none).
  the caller reads no logits before end - 1: from then on a step leaves its tokens' rows at positions before end - 1
  as they were (the output head not run for them - a server reads a prompt's last row alone), and writes those at
  end - 1 and later, the bits of a run never told. nothing of the sequence's state reads it: any
  end up to max_ctx is taken, lower than the last too; not saved, cleared by a load or a refused one. false for no
  sequence or an end past max_ctx.
  q4x_kept: whether row's logits are its last step's - false for a row whose token was before its prompt's end - 1
  (or past max_tokens, or of no step yet).

q4x_greedy
  rows row0 .. row0 + rows - 1's greatest token each (ops_argmax's: the lowest among equals). false for a row not
  kept (q4x_kept).

q4x_mtp_seed, q4x_mtp_draft (a forward built with an MTP head)
  seed: the head's cache at positions from .. to - 1, of the sequence's last step (its rows, read before another
  step): position p's row from its token and the main model's h of p - 1 (the step's row before it, or the pending h -
  zeros when none is held: a load, a first step) - only what the cache reads (eh_proj, the attention's mixer, k and
  v); the pending h then position to - 1's. draft: up to max tokens after y (the token at the sequence's position),
  greedily: draft i the head's greatest among the first Q4X_MTP_VOCAB tokens at position pos + i from token i (y, then
  draft i - 1) and h (the pending, then the head's own residual), each kept while its probability (q4x_top's) is at
  least conf_min and their product at least cum_min, and while each pays for its row and its head step
  (Q4X_MTP_DEPTH, draft_depth_*: a forward built with no_draft_depth the floors alone) - the count, or -1 with why. neither moves a bit of the sequence's
  own state. draft_all: n sequences' (1 .. min(max_tokens, Q4X_MAX_RUNS), each once), y[i] sequence i's, its drafts
  and confidences at row i (stride apart), its count counts[i] - each the bits of its q4x_mtp_draft: a draft's depth
  one head step for the sequences still drafting (the head's weights read once for all). false with why.

q4x_dflash_seed, q4x_dflash_draft (a forward built with Q4xOptions' dflash)
  seed: the drafter's context at positions from .. to - 1 from the sequence's last step's taps (its rows of that
  step, below the sequence's position: a rollback's dropped tokens refused) - each through the drafter's fc and hidden
  norm, then each layer's k (normed, rotated) and v into the sequence's rings (the window's rows, position p at
  p % rows). the context is the positions seeded since the last gap: a seed past where the context reaches starts it
  over at from (a prompt's window, a load - which keeps none - or a rollback below it), one before it seeds those
  positions again and the context ends at to. draft: a block at the sequence's position - y (the token there) and the
  mask token after it - through the drafter's layers (attention over the context within its window, and the block's
  own, not causal), Qwen's output head at the block's places after y, the selector's greedy path from y: up to
  min(max, block - 1) drafts, each kept while its confidence (the head's probability of it there) is at least
  conf_min and their product at least cum_min - the count, or -1 with why. the context must reach the sequence's
  position. neither moves a bit of the sequence's own state; a draft is a proposal (the verify step's bits are the
  answer's).
*/
