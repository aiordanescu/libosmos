/* the engine's families (osmos/run/engine.h): one table of a family's calls, its model, engine and sequence behind
   the public shapes. hip_engine.c dispatches through it; hip_engine_<family>.c fills one */
#pragma once

#include "osmos/mem/kv_pool.h"
#include "osmos/mem/ledger.h"
#include "osmos/mem/tier.h"
#include "osmos/model/gguf.h"
#include "osmos/gpu/kept.h"
#include "osmos/run/engine.h"

/* a build's step: max_tokens, or the family's own at 0 - never past the context (every family's one rule) */
static inline uint32_t osmos_step_tokens(const OsmosOptions *o, uint32_t family_default)
{
  const uint32_t t = o->max_tokens ? o->max_tokens : family_default;
  return t < o->max_ctx ? t : o->max_ctx;
}

/* streamed decode round token cap: below reading every expert (clamped >= 1) */
static inline uint32_t osmos_stream_round_tokens(int64_t n_experts, int64_t n_used)
{
  if (n_experts <= 1 || n_used <= 0)
    return 1u;
  const uint64_t cap = (uint64_t)(n_experts - 1) / (uint64_t)n_used;
  return cap < 1u ? 1u : (cap > UINT32_MAX ? UINT32_MAX : (uint32_t)cap);
}

/* decode round token cap: whole builds use min(max_rows, step); streamed MoE caps below reading every expert */
static inline uint32_t osmos_round_tokens_for(bool whole, int64_t n_experts, int64_t n_used, uint32_t max_rows,
                                              uint32_t step)
{
  const uint32_t cap = whole || n_experts <= 1 || n_used <= 0 ? max_rows : osmos_stream_round_tokens(n_experts, n_used);
  const uint32_t r = cap < max_rows ? cap : max_rows;
  return step && r > step ? step : r;
}

/* optional sidecar files a family accepts at osmos_open (OsmosFamily's files; refused centrally otherwise) */
enum
{
  OSMOS_FILES_TABLE = 1u << 0,
  OSMOS_FILES_OVERLAY = 1u << 1,
  OSMOS_FILES_LSA = 1u << 2,
  OSMOS_FILES_ADAPTER = 1u << 3,
};

/* the options a family takes (OsmosFamily's takes): one set past the family's refused by osmos_create, the option
   named - never ignored. max_ctx, max_tokens and fill every family's */
enum
{
  OSMOS_TAKES_BUDGET = 1u << 0,
  OSMOS_TAKES_PICKS = 1u << 1,
  OSMOS_TAKES_NO_GUESS = 1u << 2,
  OSMOS_TAKES_DRAFTER = 1u << 3,
  OSMOS_TAKES_STREAM_NGRAM = 1u << 4,
  OSMOS_TAKES_NPU = 1u << 5,
  OSMOS_TAKES_KV_Q8 = 1u << 6,
  OSMOS_TAKES_PROFILE = 1u << 7,
  OSMOS_TAKES_ROPE_STAGES = 1u << 8,
  OSMOS_TAKES_KEEP = 1u << 9,
  OSMOS_TAKES_DRAFT_DEPTH = 1u << 10,
  OSMOS_TAKES_RECUR = 1u << 11,
  OSMOS_TAKES_DRAFTER_FEATURE = 1u << 13, /* a llama.cpp-layout DFlash2 drafter's feature (Qwen's) */
  OSMOS_TAKES_VISION = 1u << 12, /* image rows (osmos/run/engine.h's vision): its step_spans, its facts' vision */
  OSMOS_TAKES_INT4 = 1u << 14,   /* opt-in whole-engine W4A4 execution (osmos/gpu/w4a4.h) */
  OSMOS_TAKES_KV_Q4 = 1u << 15,  /* native Q4_0 KV cache (Mistral 5) */
  OSMOS_TAKES_DEVICES = 1u << 16, /* multi-GPU pipeline split (--devices, Mistral 5) */
  OSMOS_TAKES_CPU_THREADS = 1u << 17, /* CPU offload worker threads (--cpu-threads, DeepSeek & Mistral 5) */
};

struct OsmosCalibTap;

typedef struct OsmosFamily
{
  const char *arch; /* general.architecture */
  uint32_t takes;   /* the options it takes (OSMOS_TAKES_*) */
  uint32_t files;   /* optional sidecar files it accepts (OSMOS_FILES_*) */
  void *(*open)(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR]);
  void (*close)(void *model);
  void *(*create)(const void *model, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR]);
  void (*destroy)(void *eng);
  uint64_t (*identity)(const void *eng);
  void (*stats)(const void *eng, OsmosStats *s);
  /* a step: runs[r] (a family sequence) the next len[r] tokens, consecutive - the engine's checks made, its runs
     built (OSMOS_MAX_RUNS at most: hip_engine.c); read a prompt's (the large steps' math), where reads_apart */
  bool (*step)(void *eng, void *const *runs, const uint32_t *len, uint32_t n_runs, const int32_t *tokens, bool read,
               char err[OSMOS_ERR]);
  void (*kept)(const void *eng, KeptView *k); /* the last step's kept rows (osmos/gpu/kept.h): the engine reads and
                                                 picks every family's rows through it */
  uint32_t (*block)(const void *eng);
  void *(*seq_create)(void *eng, char err[OSMOS_ERR]);
  void (*seq_destroy)(void *seq);
  bool (*seq_reset)(void *seq, char err[OSMOS_ERR]);
  bool (*prompt)(void *seq, uint32_t end);
  bool (*rollback)(void *seq, uint32_t n);
  uint32_t (*reach)(const void *seq);
  int32_t (*position)(const void *seq);
  uint64_t (*state_bytes)(const void *seq);
  bool (*save_to)(const void *seq, StateSink sink, void *ctx, char err[OSMOS_ERR]);
  bool (*load_from)(void *seq, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR]);
  bool (*seed)(void *eng, void *seq, int32_t from, int32_t to, char err[OSMOS_ERR]);
  /* the drafter's one way in (oseq_draft is it of one): n sequences' drafts, the drafter one pass for them all -
     OsmosStats' draft_passes counts them; a family without a drafter NULL (and seed NULL) */
  bool (*draft_all)(void *eng, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                    int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                    char err[OSMOS_ERR]);
  bool reads_apart; /* a prompt's read another math than a decode's (step's read): osmos_reads_apart; false one math
                       unless apart says otherwise */
  /* a mark (oseq_mark_save), or NULL: the whole state */
  uint64_t (*mark_bytes)(const void *seq);
  bool (*mark_save)(const void *seq, void *out, uint64_t bytes, char err[OSMOS_ERR]);
  bool (*mark_load)(void *seq, const void *in, uint64_t bytes, char err[OSMOS_ERR]);
  bool (*apart)(const void *eng); /* or NULL: whether this engine reads apart though its family need not (Qwen's,
                                     Inkling's: their int8 decode on; Qwen's Prompt-Split) - read then honored, a
                                     prompt's math at any size */
  bool (*whole)(const void *eng); /* or NULL: !facts.streams (every routed expert resident in GPU memory) */
  uint32_t (*round_tokens)(const void *eng); /* or NULL: facts.round_tokens (decode round's most tokens) */
  bool (*kv_full)(const void *eng); /* true iff the last step/load/draft failed due to shared KV pool exhaustion */
  uint32_t (*seq_pages)(const void *seq); /* physical KV pages currently held by seq */
  /* optional batched drafter seeding for n distinct sequences (NULL: loops seed per sequence) */
  bool (*seed_all)(void *eng, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                   char err[OSMOS_ERR]);
  /* optional check whether seq's drafter context is ready for drafting (NULL: ready whenever block() > 0) */
  bool (*seq_draft_ready)(const void *seq);
  /* a step with image rows (osmos_read_spans): step's, the spans the engine checked (each within its run, at the
     step's token indices, the engine built with vision); NULL for a family without OSMOS_TAKES_VISION */
  bool (*step_spans)(void *eng, void *const *runs, const uint32_t *len, uint32_t n_runs, const int32_t *tokens,
                     bool read, const OsmosSpan *spans, uint32_t n_spans, char err[OSMOS_ERR]);
  /* or NULL: facts.seed_window (built drafter's seed window when a family supports multiple drafter kinds) */
  uint32_t (*seed_window)(const void *eng);
  /* optional registration of all resident 2-D dense tensors for on-device activation calibration (osmos_calib_begin) */
  bool (*calib_register)(const void *eng, struct OsmosCalibTap *tap, char err[OSMOS_ERR]);
  /* optional per-layer residual tap (NULL disables; zero overhead when unset) */
  void (*tap)(void *eng, OsmosTapFn fn, void *ctx);
  /* optional rollback-ring mark save (osmos_can_mark_back / oseq_mark_save_back): saves a mark `back` tokens behind
     s->pos without splitting a prompt read at n - 1 (NULL: unsupported, falls back to the (n - 1) + 1 read split).
     mark_bytes_back is optional for families whose mark size varies with position (NULL: falls back to mark_bytes) */
  bool (*can_mark_back)(const void *eng);
  bool (*mark_save_back)(const void *seq, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR]);
  uint64_t (*mark_bytes_back)(const void *seq, uint32_t back);
} OsmosFamily;

/* a sequence's family half (a family's batch reads its sequences' through it) */
void *oseq_impl(const OsmosSeq *s);

/* the families' shared glue (hip_engine_runs.c). a batch's runs: osmos_runs_consecutive - every sequence's tokens
   together (false with why: "a sequence's tokens not consecutive in the batch"); osmos_runs - from token at, the
   next OSMOS_FAMILY_RUNS runs at most (each a sequence's consecutive tokens: first[r] its first, len[r] its count),
   their count in *runs, the tokens they take returned (n - at when every run fit). a family's step its own: refused
   past its runs, or split over several steps (q4x's). osmos_gpu_room: hipMemGetInfo's free bytes */
#define OSMOS_FAMILY_RUNS OSMOS_MAX_RUNS /* every family's step's sequences at most (LFM3_MAX_RUNS, Q4X_MAX_RUNS, ...) */
#define OSMOS_LOGIT_ROWS_FOR(blk) (OSMOS_MAX_LANES * ((blk) + 1u)) /* kept rows for a family's max draft block */
#define OSMOS_LOGIT_ROWS OSMOS_LOGIT_ROWS_FOR(8u) /* legacy default (8-draft families; zero VRAM bloat) */
bool osmos_runs_consecutive(OsmosSeq *const *seqs, uint32_t n, char err[OSMOS_ERR]);

/* uniform OsmosFamily sequence wrappers for families whose Eng holds `f` and whose sequence API uses <pfx><op> */
#define OSMOS_SEQ_WRAPPERS(pfx, reset_fn)                                                                      \
  static void *s_create(void *p, char err[OSMOS_ERR]) { return pfx##create(((Eng *)p)->f, err); }              \
  static void s_destroy(void *s) { pfx##destroy(s); }                                                          \
  static bool s_reset(void *s, char err[OSMOS_ERR]) { return reset_fn(s, err); }                               \
  static bool s_prompt(void *s, uint32_t end) { return pfx##prompt(s, end); }                                  \
  static bool s_rollback(void *s, uint32_t n) { return pfx##rollback(s, n); }                                  \
  static uint32_t s_reach(const void *s) { return pfx##reach(s); }                                             \
  static int32_t s_position(const void *s) { return pfx##position(s); }                                        \
  static uint64_t s_state_bytes(const void *s) { return pfx##state_bytes(s); }                                 \
  static bool s_save_to(const void *s, StateSink sink, void *ctx, char err[OSMOS_ERR])                         \
  {                                                                                                            \
    return pfx##save_to(s, sink, ctx, err);                                                                    \
  }                                                                                                            \
  static bool s_load_from(void *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])            \
  {                                                                                                            \
    return pfx##load_from(s, bytes, src, ctx, err);                                                            \
  }                                                                                                            \
  static uint64_t s_mark_bytes(const void *s) { return pfx##mark_bytes(s); }                                   \
  static bool s_mark_save(const void *s, void *out, uint64_t bytes, char err[OSMOS_ERR])                       \
  {                                                                                                            \
    return pfx##mark_save(s, out, bytes, err);                                                                 \
  }                                                                                                            \
  static bool s_mark_load(void *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])                        \
  {                                                                                                            \
    return pfx##mark_load(s, in, bytes, err);                                                                  \
  }                                                                                                            \
  static uint32_t s_pages(const void *s) { return pfx##pages(s); }

/* chunked batched seed / draft over OsmosSeq*: unwraps typed family pointers without aliasing casts */
#define OSMOS_SEED_BATCH(SeqT, cap, fn, ctx, seqs, from, to, n, err)                                           \
  do                                                                                                           \
  {                                                                                                            \
    SeqT *_s[cap];                                                                                             \
    for (uint32_t _at = 0; _at < (n); _at += (cap))                                                            \
    {                                                                                                          \
      const uint32_t _k = (n) - _at < (cap) ? (n) - _at : (cap);                                               \
      for (uint32_t _i = 0; _i < _k; _i++)                                                                     \
        _s[_i] = oseq_impl((seqs)[_at + _i]);                                                                  \
      if (!fn((ctx), _s, (from) + _at, (to) + _at, _k, (err)))                                                 \
        return false;                                                                                          \
    }                                                                                                          \
  } while (0)

#define OSMOS_DRAFT_BATCH(SeqT, cap, fn, ctx, block, seqs, y, n, conf_min, cum_min, drafts, conf, counts,      \
                          passes, err)                                                                         \
  do                                                                                                           \
  {                                                                                                            \
    SeqT *_s[cap];                                                                                             \
    for (uint32_t _at = 0; _at < (n); _at += (cap))                                                            \
    {                                                                                                          \
      const uint32_t _k = (n) - _at < (cap) ? (n) - _at : (cap);                                               \
      for (uint32_t _i = 0; _i < _k; _i++)                                                                     \
        _s[_i] = oseq_impl((seqs)[_at + _i]);                                                                  \
      if (!fn((ctx), _s, (y) + _at, _k, (block), (conf_min), (cum_min), (drafts)[_at], (conf)[_at],            \
              OSMOS_MAX_BLOCK, (counts) + _at, (err)))                                                         \
        return false;                                                                                          \
      (*(passes))++;                                                                                           \
    }                                                                                                          \
  } while (0)
uint32_t osmos_runs(OsmosSeq *const *seqs, uint32_t n, uint32_t at, uint32_t first[OSMOS_FAMILY_RUNS],
                    uint32_t len[OSMOS_FAMILY_RUNS], uint32_t *runs);
bool osmos_gpu_room(uint64_t *bytes);
uint64_t *osmos_read_picks(const char *path, size_t n, char err[OSMOS_ERR]);
void osmos_gguf_bytes(const Gguf *g, const Gguf *extra, uint64_t *raw_out, uint64_t *int4_out);
uint64_t osmos_file_bytes(const char *path);
bool osmos_resolve_devices(const char *spec, uint64_t need, int out_devs[OSMOS_MAX_GPUS], uint32_t *out_n,
                           char err[OSMOS_ERR]);

extern const OsmosFamily osmos_ds4, osmos_q4x, osmos_ink2, osmos_lfm3, osmos_hy4, osmos_mc5, osmos_m5, osmos_mg;


/* the engine's handles (hip_engine.c the engine's calls, hip_engine_seq.c a sequence's) */
struct OsmosModel
{
  const OsmosFamily *fam;
  void *impl;
  OsmosFacts facts;
  bool has_adapter;
};

struct Osmos
{
  uint32_t last_n; /* the last batch's tokens (0: none, or it failed): the kept view's rows at most */
  const OsmosFamily *fam;
  void *impl;
  uint32_t vocab; /* a logits row's floats (osmos_greedy_except) */
  float *row;     /* [vocab], a row copied out */
  float *drow;    /* [vocab] device: a row's copy, its excepted tokens -inf (osmos_sample_except) */
  int32_t *dpick; /* device: [OSMOS_SAMPLE_MAX] drawn tokens */
  int32_t *hpick; /* pinned host: [OSMOS_SAMPLE_MAX] drawn tokens */
  void *samp_scr; /* device: ops_sample_scratch(OSMOS_SAMPLE_MAX) */
  OsmosLedger *ledger; /* the engine's memory, one count (osmos/mem/ledger.h): its own, every family's build borrowing it */
  uint64_t ram_kept; /* the system's RAM a build leaves free: OsmosOptions' fill, else FIT_RAM_FREE */
  bool apart;        /* reads apart: its family's, or its build's (OsmosFamily's apart) */
  bool kv_refused;   /* the last step refused for the KV pool's free pages (osmos_kv_full): no earlier failure's */
  bool streams;      /* facts.streams: fallback for osmos_whole when fam->whole is NULL */
  uint32_t round_tokens; /* facts.round_tokens: fallback for osmos_round_tokens when fam->round_tokens is NULL */
  uint32_t seed_window;  /* facts.seed_window: fallback for osmos_seed_window when fam->seed_window is NULL */
  uint32_t step_cap;     /* min(o->max_tokens, o->max_ctx): upper bound on osmos_round_tokens across every family */
  bool vision;           /* built with OsmosOptions' vision: its steps take spans of embd-wide rows */
  uint32_t embd;
  struct OsmosCalibTap *calib_tap; /* active on-device activation calibration collector, or NULL */
};

struct OsmosSeq
{
  Osmos *e;
  void *impl;
};

/* hip_engine.c's, for hip_engine_seq.c */
bool engine_named(const OsmosFamily *fam, char err[OSMOS_ERR], bool ok);
