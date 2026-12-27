#ifndef OSMOS_RUN_ENGINE_H
#define OSMOS_RUN_ENGINE_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/state_io.h"

#define OSMOS_MAX_BLOCK 16 /* a drafter's most drafts a round, any family's */
#define OSMOS_MAX_LANES 64 /* a round's most sequences at once (osmos-serve's round.c) */
#define OSMOS_MAX_RUNS 64  /* a step's most sequences, every family's (osmos_batch refuses more, whole: a step's logits
                              one step's) */
#define OSMOS_MAX_DEVICES 8 /* maximum GPUs in a multi-GPU pipeline split (--devices) */
/* a draft kept while each confidence is at least this and their product too (oseq_draft's floors), swept for energy.
   the bits are the model's whatever they are */
#define OSMOS_DRAFT_CONF_MIN 0.1f
#define OSMOS_DRAFT_CUM_MIN 0.1f

typedef struct OsmosModel OsmosModel;
typedef struct Osmos Osmos;
typedef struct OsmosSeq OsmosSeq;

/* the files a model is read from: its first shard, and the family's own extras (NULL when not given) */
typedef struct OsmosFiles
{
  const char *model;
  const char *table;   /* DeepSeek's Engram table: a file of its own beside the shards */
  const char *overlay; /* a patch's tensors in place of the model's (an abliteration) */
  const char *lsa;     /* latent sparse attention's maps (LFM3's), NULL dense */
  const char *adapter; /* residual-direction adapter applied at runtime across any family (osmos/model/adapter.h) */
} OsmosFiles;

/* what the server sizes itself by, before any build */
typedef struct OsmosFacts
{
  const char *family;     /* general.architecture: "deepseek41" */
  uint32_t vocab;         /* the logits' row */
  uint32_t native_ctx;    /* the model's own longest context */
  uint32_t round_tokens;  /* a decode step's most tokens: past it, a prompt's step */
  uint32_t seed_window;   /* the positions a drafter's seed reads back from a prompt's end */
  bool streams;           /* experts streamed under a budget (sized to the GPU); false: every weight resident */
  uint32_t experts, experts_used; /* an MoE layer's routed experts and the ones a token takes (keep's bounds); 0, 0
                                     for a dense model */
  bool keeps;                     /* whether this family implements keep (OSMOS_TAKES_KEEP) */
  bool vision;                    /* whether this model takes image rows (OSMOS_TAKES_VISION, its rotation's axes) */
  uint32_t embd;                  /* an image row's floats: the model's embedding width (0 without vision) */
  uint64_t model_bytes;           /* total on-disk shard bytes of the model (0 if unknown) */
  uint64_t int4_bytes;            /* conservative weight byte estimate under --int4 W4H32 repack (0 if unknown) */
  uint64_t kv_page_bytes;         /* conservative bytes per KV_PAGE_TOKENS shared KV pool page (0 if unknown) */
  uint64_t kv_q4_page_bytes;      /* bytes per KV_PAGE_TOKENS shared KV pool page under --kv-q4 (0 if unsupported) */
  uint64_t lane_state_bytes;      /* conservative non-KV per-lane GPU state bytes (recurrent/SSM/scratch; 0 if minor) */
  uint32_t read_batch_cap;        /* max tokens in a multi-lane batched prefill when drafting (0: no extra cap) */
  uint32_t n_layers;              /* transformer block count (for adapter validation & extraction) */
  uint32_t d_model;               /* residual stream width n_embd (always populated across every family) */
  uint64_t engram_bytes;          /* optional Qwen4 Engram table bytes eligible for resident/SSD-streamed placement */
} OsmosFacts;

typedef struct OsmosOptions
{
  uint32_t max_ctx;
  uint32_t max_tokens;  /* a step's most tokens: 0 the family's most */
  uint64_t budget;      /* the GPU memory streamed experts may hold: bytes, given (the server sizes it) */
  const char *picks;    /* a ranking file for the resident set, or NULL */
  bool no_guess;        /* no experts guessed a layer ahead */
  const char *drafter;  /* the drafter's path, or NULL: no drafting - a file (Qwen's and osmos1.7b's GGUF: DFlash2,
                           or Qwen's MTP head; Hy4's DFly2 safetensors) or a directory (DeepSeek's DSpark: dspark.json,
                           dspark.bin; Inkling's: one holding ink2-mtp.gguf, or the file) - the family refuses another */
  bool fill_set;        /* fill given; else the RAM a sizing keeps free is FIT_RAM_FREE (osmos/run/fit.h) */
  uint64_t fill;        /* the system's RAM a sizing leaves free, bytes (osmos-serve's --fill; 0: all of it the cache's) */
  bool stream_ngram;    /* Qwen's n-gram table read from its file a step at a time, not held in GPU memory (DeepSeek's
                           Engram always is) */
  const char *npu;      /* the NPU's kernels' directory (forward_npu), or NULL: the GPU alone */
  float npu_share;      /* its share of a prompt step's layer's pairs: 0 the model's default (OSMOS_NPU_SHARE_*) */
  bool kv_q8;           /* Inkling's full layers' cached values Q8, not Q5 (osmos-serve's --kv-q8; the others refuse it) */
  bool profile;         /* a measurement's build: a step's sections timed, said at its destroy (osmos-serve's --profile;
                           Inkling's - the others refuse it) */
  const char *rope_stages; /* osmos1.7b's YaRN stages, "from:factor,..." (osmos-serve's --rope-stages; the others
                              refuse it; NULL the model's) */
  bool no_int8; /* the routed experts' int8 decode off (osmos-serve's --no-int8: a pack's "int8": false, where it
                   measured slower): each family's f16 / F32 path at every step. OSMOS_Q8=0 the engine-wide switch */
  bool int4;    /* opt-in whole-engine W4A4 execution (osmos-serve's --int4, osmos.json's "int4": true; mutually
                   exclusive with no_int8): resident linear projections repacked on GPU via deterministic RHT32 to
                   W4H32 (4.50 bpw) with 0-ULP M=1..4096 invariance via native iu4 WMMA. A MoE's routed experts too:
                   every one W4H32 or the build refused (their bytes past the budget, a type or shape W4H32 cannot
                   take) - never a budget-dependent mix of maths */
  bool int4_dense; /* with int4: the routed experts kept in source precision (streamed or resident, as the budget
                      gives), the rest W4A4 (osmos-serve's --int4-dense, osmos.json's "int4": "dense"): the same
                      bits on any budget, for a MoE whose W4H32 experts do not fit */
  uint32_t kv_tokens; /* total tokens in the shared GPU KV cache pool across all sequences (0: max_ctx; osmos-serve's auto: max(max_ctx, lanes * KV_PAGE_TOKENS)) */
  uint64_t kv_bytes;  /* optional shared GPU KV pool cap in bytes (0: unset; mutually exclusive with kv_tokens) */
  uint32_t keep;      /* a pruned build (below: "keep"): each layer's keep most-picked experts, the router's alone and
                         the only ones read; 0 every expert (osmos-serve's --keep, osmos.json's keep) */
  bool no_draft_depth; /* Qwen's MTP head's drafts a round under the floors alone, not by their cost
                          (osmos-serve's --no-draft-depth, osmos.json's "draft_depth": false: an A/B's; the others
                          refuse it) */
  /* a recurrent-depth ("looped") adapter (osmos/recur/recur.h; osmos-serve's --recur, --recur-passes, --recur-cd,
     --recur-cd-ref, --recur-prompt-split): its path (NULL: none), the core's passes T (1: the stock model, the adapter
     checked), LoopCD-Hidden's omega (0: off) and its reference (false: the pass before the last, true: the first),
     Prompt-Split (a prompt's rows every pass with the bridges off, the coda reading the first pass's exit; the
     generated rows' bridges on - Loop4-HC's; the family then reads apart). DeepSeek-V4.1 takes it (R5-A), Qwen4 and
     Qwen3.8-Flash-Next too (alesha-v3, Loop4-HC); the other families refuse it */
  const char *recur;
  uint32_t recur_passes;
  float recur_cd;
  bool recur_cd_first;
  bool recur_prompt_split;
  bool vision; /* a build that takes image rows (below: "vision"): its step's rows' buffers made with it; the others
                  refuse it */
  const char *drafter_feature; /* a DFlash2 drafter's taps' feature where its file records none, "mean" or "hc_mixed"
                                  (osmos-serve's --drafter-feature, osmos.json's drafter_feature: a pack's setting for
                                  the published Qwen4 Q8_0, llama.cpp's layout); NULL the file's, absent the streams'
                                  mean. a file that states another refused; Qwen's alone, with such a drafter */
  bool kv_q4;                  /* native Q4_0 KV cache (osmos-serve's --kv-q4; Mistral 5's - others refuse it) */
  const char *devices;         /* multi-GPU device list ("auto" or "0,1,..."; NULL = single default GPU; Mistral 5's) */
  uint32_t lanes;              /* planned concurrent sequence lanes for VRAM reserve sizing (0: 1 lane) */
  int cpu_threads;             /* CPU offload worker threads for RAM-resident experts (0: off, GPU only) */
  OsmosDenseQuant dense_quant; /* on-the-fly GPU dense quantization (--q8-dense / --q5k-dense, engine-wide) */
  const char *calib;           /* optional GGUF imatrix path (--calib; requires dense_quant != OSMOS_DQ_NONE) */
  /* runtime overrides for OsmosFiles.adapter (0 / NULL: keep adapter file defaults; refused without an adapter) */
  float adapter_strength;     /* (0, OSMOS_ADAPTER_STRENGTH_MAX] (osmos-serve's --adapter-strength) */
  uint32_t adapter_rank;      /* 1..file_rank (osmos-serve's --adapter-rank) */
  const char *adapter_layers; /* "lo:hi" half-open layer range (osmos-serve's --adapter-layers) */
} OsmosOptions;

/*
keep - a pruned build, every MoE family's one contract
  OsmosOptions' keep (n > 0): each MoE layer's n experts most picked on the pack's calibration text (picks: the
  ranking, required) are its router's only choices, and the only experts read - the rest never routed to, never
  loaded, never counted in the build's memory, so a pruned model that fits is wholly resident. a given n is one model:
  the same bits on every machine and every start (no sizing moves it). refused, why said, before anything is built:
  keep without picks, n under the experts a token takes or past a layer's (OsmosFacts' experts_used, experts: a
  server may check them before it sizes a build), or a family that does not take it (OSMOS_TAKES_KEEP: refused by
  name).
  a family that takes it gives three things: its live experts the shared ranking's (experts_keep: osmos/mem/experts.h),
  handed to the experts' plan and membrane (a pruned expert never read; one asked for refused - fail closed); its
  router's mask, so the top k is taken among the live alone and weighted as an unpruned build's (DeepSeek's and every
  score + bias router: the dead experts' bias -INFINITY); and its own measurement against its own bar before a pack
  sets it (DESIGN.md, "0.26.0").
  implemented: DeepSeek-V4.1 (osmos-evo-1017-fast). the others refuse it until each has its mask and its numbers.
*/

/* an image as a step reads it (below: "vision"): an encoder's rows, [rows][embd] F32, the merged grid's (t, h, w) in
   raster order - Qwen-VL's after its merger (qwen3vl_merger: embd the model's n_embd); a grid of 0, 0, 0 none (1-D:
   each row at a text position) */
typedef struct OsmosImage
{
  uint32_t t, h, w;
  uint32_t rows, embd;
  const float *data;
} OsmosImage;

/* a step's image rows: its tokens at .. at + n - 1 (one sequence's) take the image's rows from .. from + n - 1 in
   place of their embeddings (from 0: the image begins at `at`; else it goes on from a step before) */
typedef struct OsmosSpan
{
  uint32_t at, n, from;
  const OsmosImage *image;
} OsmosSpan;

/*
vision - image input, every family's one contract
  OsmosOptions' vision: a build that takes image rows (OsmosFacts' vision, embd: the model's own, known before a build);
  a family that does not take it refuses it by name (OSMOS_TAKES_VISION), as an engine built without it refuses a
  step with rows. osmos_read_spans / osmos_batch_spans: osmos_read / osmos_batch with spans - each span's tokens'
  embeddings the image's rows, their rotary positions the image's (t, h, w) about its origin, the text position its
  first row would have had (osmos/model/mrope.h: Qwen-VL's get_rope_index, llama.cpp's mtmd); the text after an image
  goes on at the origin + max(t, h, w). every layer after the embedding runs as it would on tokens - a family's keep,
  recur, drafter, whatever it is. a sequence's positions are its state's: saved, loaded, marked, rolled back and
  seeded with it, so a conversation set aside and taken back reads on as the one never set aside. a step with no span
  is osmos_read / osmos_batch, the same bits (no rotary table: each token at its cell). the tokens at a span's rows are
  the caller's (the dialect's image pad: a family's n-gram layer hashes them as its reference does). refused, the
  step untouched: spans out of order, overlapping, past the batch or a sequence's run, rows past the image's or not
  embd wide, a continuation not after its image's row before.
  the encoder is not here: rows in, as an encoder made them (osmos-serve's image source).
  implemented: Qwen4-35B-A3B and Qwen3.8-Flash-Next (q4x: interleaved M-RoPE, sections 11 / 11 / 10, on the
  attention's and the QSA indexer's q and k).
*/

/* the NPU's default shares: each model's best measured */
#define OSMOS_NPU_SHARE_DS 0.08f
#define OSMOS_NPU_SHARE_QWEN 0.06f

/* the counters a bench and the server's stats read: zeros where a family has none */
typedef struct OsmosStats
{
  uint64_t budget, cpu_picks;
  uint64_t streamed, guessed, guess_read;
  uint64_t waits[2], wait_ns[2]; /* reads waited for: [not guessed, guessed] */
  uint64_t held;                 /* the bytes the engine's ledger holds (osmos/mem/ledger.h): its tree's memory */
  uint64_t vram_held, ram_held;  /* discrete-GPU pool breakdown (0 on unified APU) */
  uint64_t draft_passes;         /* the drafter's passes: one an oseq_draft_all, whatever its sequences */
  uint64_t kv_bytes;             /* shared GPU KV cache pool slabs, bytes */
  uint32_t kv_pages;             /* total physical pages in the shared KV pool */
  uint32_t kv_used;              /* currently allocated physical pages across all sequences */
  uint32_t kv_page_tokens;       /* tokens per KV page (KV_PAGE_TOKENS) */
  uint32_t keep, keep_of;        /* the experts a layer kept (OsmosOptions' keep, as built) of a layer's: 0, 0 where
                                    none are pruned */
  float resident_frac;           /* expert cache pool room / live expert bytes (0..1; 1.0 when whole/non-streaming) */
  char recur[256];               /* the looped adapter as built (recur_line): "" without one, or at T = 1 */
  char adapter[128];             /* residual-direction adapter summary ("" when none) */
  char devices_note[128];        /* multi-GPU stage layout summary ("" on single-GPU) */
  char dense_quant[128];         /* dynamic dense quantization summary ("" when off) */
} OsmosStats;

OsmosModel *osmos_open(const OsmosFiles *files, char err[OSMOS_ERR]);
void osmos_close(OsmosModel *m);
OsmosFacts osmos_facts(const OsmosModel *m);

Osmos *osmos_create(const OsmosModel *m, const OsmosOptions *o, char err[OSMOS_ERR]);
void osmos_destroy(Osmos *e);
uint64_t osmos_identity(const Osmos *e);
bool osmos_room(const Osmos *e, uint64_t *bytes);
bool osmos_machine_room(uint64_t ram_kept, uint64_t *bytes);
void osmos_stats(const Osmos *e, OsmosStats *s);
/* Optional per-layer residual tap after layer `layer` (0..n_layers-1). `dev_h` is a device buffer on the current GPU
   holding `[n][n_streams][dim]` F32 (n_streams == 1 for standard residual, hc/W for HC/Wide-Residual). NULL disables. */
typedef void (*OsmosTapFn)(void *ctx, int layer, const float *dev_h, uint32_t n, uint32_t n_streams, uint32_t dim);
void osmos_tap(Osmos *e, OsmosTapFn fn, void *ctx);

/* On-device activation calibration: attach a zero-overhead observer to all resident 2-D linear weights, run
   osmos_read() / osmos_batch() on calibration text, then save a llama.cpp-compatible GGUF v3 imatrix file. */
bool osmos_calib_begin(Osmos *e, char err[OSMOS_ERR]);
bool osmos_calib_save(Osmos *e, const char *path, uint32_t samples, size_t *n_written, char err[OSMOS_ERR]);
void osmos_calib_end(Osmos *e);

bool osmos_batch(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR]);
bool osmos_read(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR]);
bool osmos_read_spans(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, const OsmosSpan *spans,
                      uint32_t n_spans, char err[OSMOS_ERR]);
bool osmos_reads_apart(const Osmos *e);
bool osmos_can_mark_back(const Osmos *e);
bool osmos_whole(const Osmos *e);
bool osmos_discrete(const Osmos *e);
uint32_t osmos_round_tokens(const Osmos *e);
uint32_t osmos_seed_window(const Osmos *e);
bool osmos_kv_full(const Osmos *e);
const float *osmos_logits(const Osmos *e, uint32_t row);
bool osmos_greedy(Osmos *e, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR]);
bool osmos_greedy_except(Osmos *e, uint32_t row, const int32_t *except, uint32_t n, int32_t *id, char err[OSMOS_ERR]);
/* a request's sampling: temperature 0 greedy (the family's pick, the bits as ever); top_p 1 every token; top_k 0
   every token; min_p 0 off (else tokens with p_i >= min_p * p_max kept, combined with top_k before top_p) */
typedef struct OsmosSampling
{
  float temperature, top_p;
  uint64_t seed;
  uint32_t top_k;
  float min_p;
} OsmosSampling;
bool osmos_sampled(const OsmosSampling *s);
bool osmos_sample_batch(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, uint64_t pos0, int32_t *ids,
                        char err[OSMOS_ERR]);
/* sample rows row0 .. row0 + rows - 1 with shared (temperature, top_p, top_k, min_p) and per-row (seeds[i], pos[i])
   (0-ULP identical to calling osmos_sample_batch per lane) */
bool osmos_sample_rows(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, const uint64_t *seeds,
                       const uint64_t *pos, int32_t *ids, char err[OSMOS_ERR]);
bool osmos_sample_except(Osmos *e, uint32_t row, const OsmosSampling *s, uint64_t position, const int32_t *except,
                         uint32_t n, int32_t *id, char err[OSMOS_ERR]);

OsmosSeq *oseq_create(Osmos *e, char err[OSMOS_ERR]);
void oseq_destroy(OsmosSeq *s);
bool oseq_reset(OsmosSeq *s, char err[OSMOS_ERR]);
bool oseq_prompt(OsmosSeq *s, uint32_t end);
bool oseq_rollback(OsmosSeq *s, uint32_t n);
uint32_t oseq_reach(const OsmosSeq *s);
int32_t oseq_position(const OsmosSeq *s);
uint32_t oseq_pages(const OsmosSeq *s);
uint64_t oseq_state_bytes(const OsmosSeq *s);
bool oseq_save(const OsmosSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool oseq_load(OsmosSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR]);
bool oseq_save_to(const OsmosSeq *s, StateSink sink, void *ctx, char err[OSMOS_ERR]);
uint64_t oseq_mark_bytes(const OsmosSeq *s);
uint64_t oseq_mark_bytes_back(const OsmosSeq *s, uint32_t back);
bool oseq_mark_save(const OsmosSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool oseq_mark_save_back(const OsmosSeq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool oseq_mark_load(OsmosSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR]);
bool oseq_load_from(OsmosSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR]);

uint32_t osmos_block(const Osmos *e);
bool oseq_draft_ready(const OsmosSeq *s);
bool oseq_seed(OsmosSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR]);
bool oseq_seed_all(OsmosSeq *const *s, const int32_t *from, const int32_t *to, uint32_t n, char err[OSMOS_ERR]);
int oseq_draft(OsmosSeq *s, int32_t y, float conf_min, float cum_min, int32_t drafts[OSMOS_MAX_BLOCK],
               float conf[OSMOS_MAX_BLOCK], char err[OSMOS_ERR]);
bool oseq_draft_all(OsmosSeq *const *s, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                    int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                    char err[OSMOS_ERR]);

#endif

/*
engine
  the one shape the server, the bench and the tools run a model through, whatever its family: a family is chosen by
  the file's general.architecture, and each call is that family's - its
  bits, its errors. a family's own headers (osmos/ds4/forward.h, drafter.h) stay for its tests; this header names no
  family's types.

osmos_open
  the model's files read and checked (no GPU memory taken): NULL with why for a missing file, an architecture no
  family runs (named in err), or a family's refusal of an extra it has no use for. the model outlives every engine
  built from it.

osmos_facts
  the family, its vocabulary, its native context, a decode step's most tokens, a drafter seed's window and whether
  its experts stream under a budget: the server's sizing, known before a build (a family that does not stream builds
  once, its budget 0).

osmos_create
  the forward built from the model: its GPU memory, its resident set (picks ranked, else the family's order), its
  drafter when o->drafter names one. NULL with why for a build that does not fit, or an option the family refuses.
  every engine call after it is the family's own, unchanged: the bits of the family's forward called directly.

osmos_identity
  a 64-bit key of what a saved sequence depends on (the model's files and the state's format): oseq_load refuses a
  state saved under another.

osmos_room
  the GPU memory left after the build (the server's sizing reads it); false when it cannot be read.

osmos_machine_room
  the same measure with no build (fit_room of the GPU's free memory and the RAM past ram_kept): the room a start
  begins from, a sizing hint's (osmos/run/fit.h); false when it cannot be read.

osmos_stats
  the build's budget and the counters a bench reads; zeros for a family without them.

osmos_batch
  one step: token i fed to seqs[i] at its next position (a sequence's tokens in order, consecutive), the logits of
  every row after it - or of its last rows only: a family may keep a step's last part (DeepSeek: the last
  round_tokens rows of its last sub-batch of MM_MAX_TOKENS - a decode round's most), always the batch's last row. rows
  are the batch's own numbers: osmos_logits(row) its vocab floats (device memory), NULL for a row not kept;
  osmos_greedy: rows row0 .. row0 + rows - 1's greatest token each, the lowest id among equals, false for a row not
  kept.

osmos_read
  osmos_batch for a prompt's tokens: a family whose small steps compute otherwise than its large ones (DeepSeek: the
  lane's int8 experts under n_experts / n_used tokens) reads them with its large steps' math at any size, so a
  prompt read in pieces - from a reused prefix, a conversation taken back - is the bits of one read whole.
  osmos_reads_apart: whether the family does (its decoded tokens' state then not a prompt's: osmos-serve keeps each
  conversation's state at its prompt's end and reads a turn's earlier answer again, never continues on it). false:
  one math for both (Qwen's), osmos_read osmos_batch.

osmos_discrete
  whether the engine's GPU has its own VRAM (ledger_is_discrete); false on a unified APU, or without an engine.

osmos_whole, osmos_round_tokens, osmos_seed_window
  whether every routed expert of this build is resident in GPU memory (false when experts stream from SSD), this
  build's decode round token limit (a resident MoE build can verify full multi-lane draft blocks without hitting the
  streamed P < E threshold), and this build's drafter seed window (families supporting multiple drafter kinds - e.g.
  Qwen's full-context MTP head vs sliding-window DFlash2 - return the built drafter's actual context window).

osmos_greedy_except
  row's greatest token among those not in `except` (osmos/text/answer.h's answer_best: ties to the lower id, NaNs
  never), from its logits copied to the host - osmos-serve's pick where an end is not taken (the answer rule). false
  with why: a row not kept, a GPU call failed, every token excepted.

osmos_sample_batch, osmos_sample_except, osmos_sampled
  row's token drawn as s says (ops_sample: temperature, top-p, the inverse CDF at ops_draw_uniform(seed, position)) -
  position the drawn token's in its sequence, so a token's draw is its row's bits and (seed, position) alone: a drafted
  round's row and a plain step's at one position the same token. _except: the draw among the tokens not in
  except (theirs -inf in a copy of the row). osmos_sampled: s names a temperature above 0 (NULL, or 0: greedy -
  osmos_greedy's / osmos_greedy_except's pick exactly). false with why: a row not kept, a NaN or +inf in it, a GPU
  call failed, s's numbers out of range (temperature not finite, top_p not in (0, 1]).

oseq_reset
  the sequence a new one: position 0, every state a new sequence's (its next step the bits of a new one's), its memory
  kept - a conversation's restart allocates nothing. false with why: the sequence then broken until a reset holds or a
  load. a sequence's broken state, every family's: a step refused by its checks (before any work) leaves its sequences
  as they were; a step that fails partway leaves them broken - their steps, drafts and saves refused - until
  oseq_reset or oseq_load holds.

oseq_create .. oseq_load
  a sequence: its position (tokens it holds), oseq_prompt (its prompt ends at end: the family may skip work no later
  logit reads; false for an end that would read what it skipped, told a farther one), oseq_rollback (its last n tokens dropped: n at most oseq_reach), oseq_reach (how far back a rollback
  can go now: a cache a position indexes reaches SEQ_MAX_BACK; a recurrent state, the snapshots it holds), its saved
  state's bytes, save and load (load refuses another identity, size or a damaged state - the sequence then empty,
  position 0, never part one conversation and part another). oseq_save_to / oseq_load_from: the same bytes in
  pieces of at most STATE_CHUNK (osmos/model/state_io.h) - a state of any size through that much host memory;
  oseq_save / oseq_load are them over one buffer.

oseq_mark_bytes .. oseq_mark_load
  a point the sequence goes back to (osmos-serve's prompt ends): the sequence as oseq_load would leave it, for
  as long as it holds the same tokens below the mark's position - no load, reset or rollback under it since; the
  caller keeps the tokens. a family's mark is its whole state (DeepSeek's), or the part a later token changes (Qwen's:
  its recurrent layers' states and rings, one size at any position). load refuses a mark past
  the position or not its size.

osmos_block, oseq_seed, oseq_seed_all, oseq_draft, oseq_draft_all
  the drafter, when the engine has one (osmos_block 0 when not: oseq_seed, oseq_seed_all and oseq_draft then refuse).
  oseq_seed: the drafter's own state from the sequence's positions from .. to (a step's rows, read after the step that
  ran them); oseq_seed_all: n distinct sequences of one engine seeded together in one batched drafter pass (each
  sequence i's positions from[i] .. to[i]), bit-for-bit identical to calling oseq_seed on each alone; oseq_draft: up to
  osmos_block drafts after token y, each kept while its confidence is at least conf_min
  and their product at least cum_min - the count, or -1 with why. drafts are proposals: a batched step verifies
  them, and they change no bit of the sequence's. oseq_draft_all: n sequences of one engine (each once), sequence i's
  after y[i] at drafts[i] / conf[i], its count counts[i] - each its oseq_draft's, bit for bit; the family's drafter one
  pass for them all (OsmosStats' draft_passes: one a call), oseq_draft that of one. false with why.
*/
