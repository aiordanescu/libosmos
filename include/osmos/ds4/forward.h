#ifndef FORWARD_H
#define FORWARD_H

#include "osmos/err.h"
#include <stdbool.h>

#define SEQ_STATE_VERSION 4 /* seq_save's format or meaning: raised when it changes (forward_identity has it) - 4,
                               0.25.0: has_dring only for rings holding the whole window before pos */
#include <stdint.h>

#include "osmos/gpu/mm.h"
#include "osmos/gpu/kept.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/state_io.h"
#include "osmos/model/weights.h"
#include "osmos/recur/recur.h"
#include "osmos/run/probe.h"

/* a batch's sub-batches of MM_MAX_TOKENS: each layer runs them all before the next, so the experts it streams are
   read once for all of them (DESIGN.md, "the memory, revised") */
#define FORWARD_SUBS 4
#define FORWARD_MAX_TOKENS (FORWARD_SUBS * MM_MAX_TOKENS)
#define SEQ_MAX_BACK 16 /* seq_rollback's deepest: a verify's rejected drafts */

typedef struct Forward Forward;
typedef struct Seq Seq;


typedef struct ForwardOptions
{
  int n_layers;
  uint32_t max_ctx;
  uint64_t budget;
  const uint64_t *picks; /* forward_create_ranked's, or NULL */
  uint32_t max_tokens;   /* a step's most tokens: 0 FORWARD_MAX_TOKENS; below MM_MAX_TOKENS a step's buffers its size */
  bool no_guess;         /* no experts guessed a layer ahead (forward_guesses): for a model whose misses are few */
  bool fill_set;         /* fill given (osmos-serve's --fill); else the RAM kept free is FIT_RAM_FREE */
  uint64_t fill;         /* bytes of system RAM a build leaves free, forward_room's (0: every byte past the headroom) */
  uint64_t ahead_limit;  /* the membrane's: the most bytes of reads ahead read at once (0: no bound) */
  uint32_t logit_rows;   /* a step's last rows whose logits are kept (forward_logit_rows); 0: its every row */
  struct OsmosLedger *ledger; /* the forward's, its sequences' and its drafter's every allocation counted in it
                                 (osmos/mem/ledger.h: borrowed - the engine's, outliving the forward); NULL nothing */
  /* made with the forward, never attached after */
  bool lane;             /* a decode's order the lane's from the first step (below: "lane"; forward_lane_mode moves it):
                            every engine's */
  int cpu_threads;       /* the lane's CPU threads (0: every expert on the GPU; at most CPU_LANE_THREADS_MAX) */
  const int *cpu_cores;  /* the cores they are pinned to, cpu_threads of them, or NULL */
  const char *npu;       /* the NPU's kernels' directory (below: "npu"), or NULL: the GPU alone */
  float npu_share;       /* its share of an eligible layer's pairs, in (0, 1) */
  const char *drafter;   /* a DSpark drafter's directory (osmos/ds4/drafter.h): made with the forward, its own - its
                            taps the forward's from its first step (forward_drafter) - or NULL: none */
  bool no_int8;          /* the routed experts' int8 decode off (OsmosOptions' no_int8: a pack's "int8": false) - their f16 / F32 path at
                            every step */
  uint32_t kv_tokens;    /* shared compressed-KV + indexer pool capacity in tokens (0: max_ctx) */
  uint32_t keep;         /* a pruned build (below: "keep"): each layer's keep most-picked experts the router's alone; 0
                            every expert */
  RecurOptions recur;    /* a recurrent-depth adapter (osmos/recur/recur.h): its path and passes - {0}: none */
  bool no_draft_depth;   /* DSpark drafts under the floors alone, without margin-calibrated cost-table gating */
  bool int4;             /* opt-in W4A4 (--int4): RHT32 + gs=32 symmetric signed INT4 resident dense & routed experts */
  bool int4_dense; /* with int4: the routed experts kept in source precision (--int4-dense); without it every one is
                     W4H32 or the build refused - the maths never depend on the budget */
  int devices[8];  /* explicit GPU device IDs for multi-GPU pipeline split (n_devices <= 1: single current device) */
  uint32_t n_devices;
  OsmosDenseQuant dense_quant; /* opt-in dynamic GPU dense quantization (--q8-dense / --q5k-dense) */
  const OsmosCalib *calib;     /* optional borrowed imatrix calibration weights for Q5_K */
  const OsmosAdapter *adapter; /* engine-wide residual-direction adapter (osmos/model/adapter.h; NULL: none) */
  OsmosAdapterOverride adapter_ov;
} ForwardOptions;

Forward *forward_create(const Weights *w, int n_layers, uint32_t max_ctx, uint64_t budget, char err[OSMOS_ERR]);
Forward *forward_create_ranked(const Weights *w, int n_layers, uint32_t max_ctx, uint64_t budget,
                               const uint64_t *picks, char err[OSMOS_ERR]);
Forward *forward_create_with(const Weights *w, const ForwardOptions *o, char err[OSMOS_ERR]);
void forward_destroy(Forward *f);
void forward_probe(Forward *f, OsmosProbe fn, void *arg);
typedef void (*ds4_tap_fn)(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t hc, uint32_t dim);
void forward_tap(Forward *f, ds4_tap_fn fn, void *arg);
uint64_t forward_kv_bytes(const Forward *f);
uint32_t forward_kv_pages(const Forward *f);
uint32_t forward_kv_used(const Forward *f);
const char *forward_recur_line(const Forward *f); /* the looped adapter's load line (recur_line), "" none */
void forward_adapter_note(const Forward *f, char *out, size_t cap);
bool forward_kv_full(const Forward *f);
void forward_kv_shuffle(Forward *f, uint64_t seed);

Seq *seq_create(Forward *f, char err[OSMOS_ERR]);
void seq_destroy(Seq *s);
bool seq_reset(Seq *s, char err[OSMOS_ERR]); /* oseq_reset's contract (osmos/run/engine.h) */
bool seq_prompt(Seq *s, uint32_t end);
bool seq_rollback(Seq *s, uint32_t n);
uint32_t seq_reach(const Seq *s);
int32_t seq_position(const Seq *s);
uint32_t seq_pages(const Seq *s);
uint64_t forward_identity(const Forward *f);
uint64_t seq_state_bytes(const Seq *s);
bool seq_draft_ready(const Seq *s);
bool seq_save_to(const Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR]);
bool seq_load_from(Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR]);
uint64_t seq_mark_bytes(const Seq *s);
bool seq_mark_save(const Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool seq_mark_load(Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR]);
void forward_reading(Forward *f, bool on);
void forward_lane_mode(Forward *f, bool on); /* a decode's order: the lane's, or the matmul's (nothing made: a mode) */
struct Drafter *forward_drafter(const Forward *f); /* ForwardOptions' drafter, the forward's (NULL: none) */
void forward_npu_stats(const Forward *f, uint64_t *calls, uint64_t *parts, double *wait_us, double *gpu_idle_ms,
                       uint64_t *gpu_outlasted);

bool forward_step(Forward *f, Seq *s, int32_t token, char err[OSMOS_ERR]);
bool forward_batch(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR]);
const float *forward_stream(const Forward *f);
const float *forward_logits(const Forward *f);
uint32_t forward_logit_rows(const Forward *f);
/* the last step's kept rows - those its head computed (osmos/gpu/kept.h): the engine reads and picks a row through it;
   forward_greedy picks the batch's rows through it */
void forward_kept_view(const Forward *f, KeptView *k);
bool forward_greedy(Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR]);
const uint64_t *forward_picks(const Forward *f);
uint64_t forward_budget(const Forward *f);
bool forward_whole(const Forward *f);
bool forward_apart(const Forward *f);
float forward_resident_frac(const Forward *f);
uint32_t forward_keep(const Forward *f);
bool forward_room(const Forward *f, uint64_t *bytes);
void forward_guesses(const Forward *f, uint64_t *streamed, uint64_t *guessed, uint64_t *read);
uint64_t forward_cpu_picks(const Forward *f);
void forward_waits(const Forward *f, uint64_t n[2], uint64_t ns[2]);
void forward_extra_mem(const Forward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note, size_t note_cap);
struct OsmosCalibTap;
void forward_dq_note(const Forward *f, char *out, size_t cap);
bool forward_calib_register(const Forward *f, struct OsmosCalibTap *tap, char err[OSMOS_ERR]);

#endif

/*
Forward
  DeepSeek-V4.1-Flash's forward on the GPU, a token at a time (the decode), its first `n_layers` layers (all of them,
  or fewer for a test). the weights are copies in GPU memory, read from their files straight in: a resident set
  (osmos/mem/resident.h) of every tensor the layers use but the routed experts and as many experts as the budget
  holds, about an equal share of each layer's (its most-picked first: forward_create_ranked); the other experts
  streamed by the pool (osmos/mem/pool.h), held when the router picks them and let go, the one wanted furthest
  ahead first, when it needs the room. the quantized weights' products are mm's (WMMA over f16 activations, one
  kernel for 1 .. 16 tokens), the F32 and BF16 weights' the matvec's. `budget` is the GPU memory of the resident set
  (the pool's own room is two layers' streamed experts). the Engram rows are read from the Engram file a position at
  a time (pread). `max_ctx` bounds a sequence: its compressed rows and indexer keys are held for that many positions.

forward_create
  NULL, with why in err, for a model or a size it cannot run: n_layers outside 1 .. the model's, max_ctx 0, the
  layers' weights more than the budget, a GPU allocation refused, a weight's read failed.

forward_create_ranked
  forward_create, the resident experts chosen by picks ([layer][expert] for the n_layers layers, n_experts a layer:
  the router's picks counted on calibration text, forward_picks's) - a rank at a time, each layer's most-picked
  first, ties to the lower id. picks NULL: by id, as forward_create. which experts are resident changes no bit. they
  are read from their files at the first step (forward_batch), not here: a forward built and let go (a sizing's,
  osmos/run/fit.h) reads its dense weights alone; the first step's err names an expert's failed read.

forward_create_with forward_create_ranked with a step's most tokens its own (max_tokens, at most FORWARD_MAX_TOKENS):
  the buffers a step's experts take for all its sub-batches at once sized to it, and below MM_MAX_TOKENS every buffer a
  step's tokens take - the head's logits, the attention's, the streams', a sequence's window - a decode's server gives
  that memory to the resident experts (a smaller step, a larger budget: a prompt then in more steps); forward_batch
  refuses a batch past it. the bits are
  not the step's size's. NULL o: as forward_create with no weights.

forward_budget
  the resident set's budget the forward was built with: ForwardOptions' budget, or for a budget of 0 its dense
  weights' bytes (no expert resident: every one streamed) - the first build of osmos/run/fit.h's sizing.

forward_room
  the GPU memory free past what this forward will still take - the free memory less the expert pool's room, which the
  pool takes as experts first stream: read before the first step (fit_budget's free_after; 0 when the room is not
  there). false when the runtime cannot say.

forward_destroy
  everything it allocated (its Seqs first: seq_destroy). NULL is nothing to do.

forward_probe
  fn is called after each step the forward names - "h_in" (the stream into a layer, after Engram), "a_pre", "a_post",
  "a_comb", "attn_x", "q", "kv" (the window's new row), "ckv" (a new compressed row, index = its row), "sel" (the
  compressed rows a position attends, ints), "o", "attn_out", "h_mid", "f_pre", "f_post", "f_comb", "ffn_x",
  "router_logits", "route_idx" (ints), "route_w", "moe_out", "h_out", "logits" (layer -1) - with the layer, the
  position (or the row), the device buffer and its length. a float step's buffer is what the forward reads next: a
  probe may overwrite it (a test's teacher forcing: each step then runs on the oracle's input). the GPU is waited for
  before each call, so a probe slows the forward; NULL (the default) none.

Seq
  one sequence's state: its position, its last tokens (Engram's hash), each layer's window of keys (a ring of window +
  MV_MAX_TOKENS rows), each KV source's compressed rows and indexer keys and the positions it has not yet compressed.

seq_create / seq_destroy
  a sequence at position 0 / its state freed (NULL nothing to do). a Seq is its Forward's and goes before it.

seq_prompt
  the sequence's prompt ends at position end (its last token end - 1): the caller reads no logits before end - 1 and
  steps nothing from before it. its tokens before that, beyond the decoder's reach of the end - the last token's
  windows through the layers past the model's last KV source, (those layers) (window - 1) + 1 positions - then skip
  those layers (DeepSeek-V4.1's decoder, whose state of a prompt token is its windows); the last KV source still runs
  for every token. the logits of every token from end - 1 on, and every stream and logit after, are the bits of the
  whole run. raised as the prompt grows (a later turn's); false for no sequence, an end past max_ctx, one lower
  than before, or one whose reach takes in a token that skipped them (a state saved part-way through a longer prompt).

seq_reach
  the most seq_rollback takes now: SEQ_MAX_BACK less what rollbacks since its last step took (back to back, no step
  between, SEQ_MAX_BACK together), the tokens it holds and its positions past the prompt's end, the least of them.

seq_rollback
  the sequence's last n positions undone: its next position n back, its last tokens (Engram's n-gram) as they were
  there - the state a forward of those positions leaves (each its window row, its compressor's pending row, a
  compressed row it completed) is rewritten when the positions are stepped again, before anything reads it, so the
  rows after are the bits of a run that never stepped them (a verify's rejected drafts). false, nothing changed, for
  n past seq_reach.

seq_position
  the sequence's next position: the tokens it holds (0 for none, or NULL).

forward_identity
  what a saved sequence's state must match to be loaded here: SEQ_STATE_VERSION, the geometry the state's rows are
  laid out by (layers, widths, window, each layer's compress ratio and its KV and indexer sources, the n-gram's
  length) and the model's files (their names and sizes) - a 64-bit hash of them. the same model and build: the same
  identity, whatever the budget, max_tokens or the step's size (rows are saved by position, not by slot).

seq_state_bytes / seq_save_to / seq_load_from
  a sequence's whole state as one byte string, and back - a conversation set aside (another runs in its place) and
  taken back later, in this process or another: its position and prompt's end, its last tokens (the Engram n-gram
  and seq_rollback's depth), the decoder's first kept position, and by position each layer's window rows, each KV
  source's compressed rows and indexer keys (rows 0 .. pos / ratio), each compressor's positions not yet in a row,
  and a drafter's rings where drafter_seed made them. a state loaded continues as the sequence never set aside: the
  same bits (the engine's contract), whichever forward of the same identity loads it - another max_tokens, budget or
  process. seq_state_bytes: the bytes seq_save_to gives now (0 for NULL); seq_save_to: to sink in order, a piece at
  most STATE_CHUNK (osmos/model/state_io.h: a state of any size through that much host memory), false when the sink
  refuses one. seq_load_from: bytes of it from src, the same pieces; false for a state of another identity or
  version, a size that does not agree, a position past this forward's max_ctx or a damaged state (its checksum, read
  last - the rows go to the GPU as they come) - and the sequence then reset to position 0, never left part one
  conversation and part another. the format: little-endian, a header (magic, version,
  identity, the fields above), the rows, a trailing 64-bit FNV-1a of everything before it.

npu (ForwardOptions' npu, npu_share)
  the NPU (npu.h; built with NPU=1) beside the GPU in a prompt step's routed experts - dir its kernel's xclbin and
  instruction stream; share the part of an eligible layer's pairs (gate and up one format it has a kernel for, or a
  down it has one for: IQ2_XXS, IQ1_S) it takes, in whole parts of 128 tokens of the layer's most-picked experts,
  chosen from the routing alone. its sums are not the GPU's (bfp16 inputs, f32 sums): on, another forward_identity;
  the same prompt the same bits. the forward refused, why said: not built, no NPU, another model's shape, a share not
  in (0, 1). a layer's down goes to the NPU too where it has the down's format's kernel.
  forward_npu_stats: its calls (a layer's gate + up or down each), launches and the host's time waiting on them so
  far; the GPU's time idle waiting for the NPU (all but the last call's), and the calls the GPU's own rows outlasted
  the NPU's (zeros when off).

forward_reading
  on: the steps after it a prompt's read - each the large steps' math at any size (mm's routed experts, not the
  lane's int8 ones), so a prompt read in pieces from any point is the bits of one read whole; off: a step under
  n_experts / n_used tokens the lane's again (decode, a draft's verify). osmos_read sets it around its batch.

lane (ForwardOptions' lane, cpu_threads, cpu_cores; forward_lane_mode)
  its tables made with every forward, its CPU half with cpu_threads; the order a mode, the lane's from the first step
  with lane, moved by forward_lane_mode (as forward_reading moves a prompt's). a decode's mode: a step that picks fewer
  experts than a layer has (a decode's, a verify's) takes its routed experts in the matvec's order (F32 sums, an
  expert's rows each lane's chunks in turn, then a fixed tree; kernels/lane.h's activation) - the order the CPU repeats,
  so an expert gives the same bits on either, and which one runs it, or whether it is resident, changes none. a prompt's
  steps keep the matmul's (WMMA): in this mode a token's bits depend on whether its step was small (determinism's rule 2
  relaxed there; rule 1 kept). cpu_threads 0: every expert on the GPU. cpu_threads > 0 (at most CPU_LANE_THREADS_MAX; a
  CPU with AVX-512 VNNI): a small step's experts not in GPU memory (neither resident nor in the pool) are computed by
  that many CPU threads from the model's files (osmos/cpu/lane.h: the GPU's bits), while the GPU runs the others; it
  waits for their rows before the sum. the forward refused, why said, for a count it does not take.

forward_step
  forward_batch of one: the token at the sequence's next position through the layers; the stream out in
  forward_stream. false with why in err for a token outside the vocabulary, a sequence at max_ctx, a context past
  what this build selects from (more candidate blocks than the model's candidate_topk_blocks: the candidate masking
  is not built), a GPU call that failed, or an expert the budget cannot hold - the sequence is then not to be
  stepped again.

forward_batch n tokens (1 .. FORWARD_MAX_TOKENS, or the forward's max_tokens) at once, token i at seqs[i]'s next
  position: a sequence may be given several times, its tokens then at its next positions in the order given (a chunk of
  its prompt, or drafts to verify), each seeing the ones before it. a token's results are the same bits however it is
  batched - alone, beside other sequences, or in a chunk of its own: every step a token takes is summed in an order of
  its own, never the batch's. past MM_MAX_TOKENS the batch runs as sub-batches of MM_MAX_TOKENS (the last the rest),
  each layer for every one of them in turn before the next layer - the same bits as a step a sub-batch, the experts read
  once a layer. false, with why, as forward_step, for a batch of 0 or more than FORWARD_MAX_TOKENS tokens, or a sequence
  of another forward; on
  a refusal no sequence has moved. probes see a sub-batch at a time (its rows; index: its first token's position).

keep
  each layer's keep experts most picked (picks' counts, ties to the lower expert: experts_keep's) the only ones its
  router can pick - every other expert's bias far below any score, so the top k is taken among the kept and their
  weights renormalize as an unpruned build's do - and the only ones read: the membrane's live units, the budget's
  whole (forward_whole) when it holds them.
  refused, why said, before anything is built: keep without picks, under the experts a token takes, or past a
  layer's. forward_keep: the experts a layer kept, 0 where none is pruned.

forward_picks
  each expert's picks by the router since forward_create, [layer][expert] (n_layers x n_experts): a profile for
  forward_create_ranked. the host's; valid until forward_destroy.

forward_guesses
  in steps that pick fewer experts than a layer has (a decode's, a verify's): the picks of experts not resident so
  far, and of them those guessed a layer ahead - each layer's next experts guessed by the next layer's router on its
  own FFN input and their reads begun then, under the layer's experts and the next one's attention - and (read, if
  not NULL) the reads the guess began: guessed > read's share picked, the rest bytes the SSD read for nothing.
  with ForwardOptions' no_guess, nothing is guessed (guessed and read 0): the guess's router pass and its reads are
  work a model with few misses does not repay. it changes no bit.

forward_waits
  the experts' reads the host has waited for so far (each picked, its read not done when its layer's experts were
  launched) and the time it waited, in ns: [0] those not guessed, [1] those guessed a layer ahead (forward_guesses).
  the host's wait, not the GPU's idle: the GPU may run the layer's ready experts meanwhile.

forward_cpu_picks
  the routed picks the lane's CPU half has computed (forward_lane's cpu_threads; 0 without it).

forward_stream
  the device buffer of the last step's stream out ([n][hc][n_embd] F32) - the last sub-batch's rows, for a batch
  past MM_MAX_TOKENS; a token that skipped the decoder (seq_prompt): its row unspecified.

forward_logits
  the device buffer of the last step's logits ([n][n_vocab] F32) - the last sub-batch's rows, for a batch past
  MM_MAX_TOKENS: the head over the stream, when n_layers is all of the model's (else not computed); a token before its
  sequence's prompt end - 1 (seq_prompt): its row not computed. with ForwardOptions' logit_rows, a sub-batch of
  more rows keeps its last logit_rows alone: row r at slot r - (rows - logit_rows), the rows before them not
  computed, the buffer logit_rows rows.

forward_logit_rows
  the slots of forward_logits the last step filled: its last sub-batch's rows, logit_rows at most where that is
  set; 0 for none (no forward, no step, no head).

forward_kept_view, forward_greedy
  the last step's kept rows - the batch's rows its head computed (a prompt marked: its last alone; logit_rows set: the
  last sub-batch's last ones at most), each at its slot of forward_logits - and the greedy picks of the batch's rows
  row0 .. row0 + rows through them (osmos/gpu/kept.h: ops_argmax, the greatest, the lowest token among equals - what a
  scan of the row in order picks - the ids through pinned memory, the forward's own wait). false with why for a row
  its head did not compute (it ran none: n_layers not the model's, or no token left) or a row with a NaN.
*/
