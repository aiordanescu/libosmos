#ifndef OSMOS_RECUR_SPEC_H
#define OSMOS_RECUR_SPEC_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/model/gguf.h"

#define RECUR_PASSES_MAX 8   /* a core's passes T at most: the depths every reference evaluates (1 .. 8) */
#define RECUR_LAYERS_MAX 64  /* a model's layers at most: every family's (WEIGHTS_MAX_LAYERS, Q4X_MAX_LAYERS) */
#define RECUR_GROUPS_MAX 64  /* a site's groups at most: DeepSeek's wo_a (the forward's FWD_MAX_GROUPS) */
#define RECUR_RANK_MAX 256   /* a low rank at most, a power of two: one block's threads (kernels/recur.hip) */
#define RECUR_SITES_MAX 16   /* a family's adaptable projections at most (DeepSeek 8, Qwen4 13) */
#define RECUR_BRIDGES_MAX 34 /* an entry, a mixer a core layer (a core of 32 at most), one spare */
#define RECUR_SLOTS_MAX (RECUR_PASSES_MAX - 1) /* a bridge's per-pass weights at most: passes 1 .. T - 1 */
#define RECUR_PARTS_MAX 16   /* a bridge's named tensors at most (Loop4-HC's entry: 14) */
#define RECUR_FILES_MAX 8    /* an adapter's files at most (R5-A: 6) */
#define RECUR_NAME_MAX 64
#define RECUR_PATH_MAX 4096

/* the on-disk formats a loader reads (2.1 of DESIGN.md's "the recur module"); one in-memory spec for all */
typedef enum RecurFormat
{
  RECUR_FMT_R5A,  /* sushi-dsv41-loop-v1: loop.json, entry.safetensors, core/ and coda/ (DeepSeek-V4.1's R5-A) */
  RECUR_FMT_V3,   /* alesha-v3: ckpt.safetensors + ckpt.json (Qwen4, Qwen3.8-Flash-Next) - not read by this build */
  RECUR_FMT_L4HC, /* Loop4-HC v3.0: *.safetensors + its .json (Qwen4) - not read by this build */
} RecurFormat;

typedef enum RecurBridgeKind
{
  RECUR_ENTRY_R5A,   /* R5-A's WorkspaceEntry (recur_entry_r5a): before core_start on passes >= 1 */
  RECUR_ENTRY_GATED, /* alesha-v3's gated workspace entry */
  RECUR_MIXER_GATED, /* alesha-v3's cross-pass mixer, before its core step, its source the previous pass's exit */
  RECUR_ENTRY_HIST,  /* Loop4-HC's entry: depth attention over [anchor, earlier passes' exits] */
  RECUR_MIXER_HIST,  /* Loop4-HC's mixer after its layer: depth attention over its earlier passes' outputs */
  RECUR_BRIDGE_KINDS
} RecurBridgeKind;

/* an R5-A entry's parts (entry.p<q>.{gs, gm, a, b}): gates [hc][d], a [2 d][rank], b [rank][d] */
enum { RECUR_R5A_GS, RECUR_R5A_GM, RECUR_R5A_A, RECUR_R5A_B, RECUR_R5A_PARTS };

/* LoopCD-Hidden's RMS: a row's (R5-A), the whole hidden's (alesha-v3), each hc stream's (Titus, Loop4-HC) */
typedef enum RecurCdRms { RECUR_CD_RMS_ROW, RECUR_CD_RMS_GLOBAL, RECUR_CD_RMS_STREAM } RecurCdRms;

/* the layout of a site's output rows against the checkpoint's (Qwen's GDN value heads: the GGUF's tiled order) */
typedef enum RecurPerm { RECUR_PERM_NONE, RECUR_PERM_VHEAD_TILED } RecurPerm;

/* a tensor of one of the adapter's files (t NULL: none) */
typedef struct RecurTensor
{
  const Gguf *file;
  const GgufTensor *t;
} RecurTensor;

typedef struct RecurBridge
{
  RecurBridgeKind kind;
  int layer;      /* the core layer it runs at: before its input, or (after) past its output */
  bool after;
  uint32_t rank, in, rows; /* the low rank, its input's width, the pass gates' rows (0: none) */
  bool s_hat_rms, delta_rms, tanh_g1, tanh_g2, norm_offset; /* alesha-v3's and Loop4-HC's forms (R5-A: none) */
  int n_slots;    /* its per-pass weight sets: 1 (every pass's), or one a trained pass past the first (R5-A) */
  RecurTensor part[RECUR_SLOTS_MAX][RECUR_PARTS_MAX]; /* [slot][the kind's part] */
} RecurBridge;

/* one site's low-rank adapter on one layer: each group's a ([in][rank]) and b ([rank][out]) */
typedef struct RecurLora
{
  int layer;
  uint32_t site;  /* the family's site index (RecurModel's) */
  bool coda;      /* past the core (runs on the coda's one visit when T > 1), else the core's (passes >= 1) */
  uint32_t rank, groups;
  float scale;    /* alpha / rank */
  RecurTensor a[RECUR_GROUPS_MAX], b[RECUR_GROUPS_MAX];
  RecurTensor pass_gate, rem_gate; /* alesha-v3's per-pass scales of b (folded at upload); none for R5-A */
} RecurLora;

/* LoopCD-Hidden as the adapter ships it (the build's options choose omega and the reference) */
typedef struct RecurCd
{
  float omega;
  bool ref_first;    /* the first pass's exit, else the pass's before the last */
  RecurCdRms rms;
  bool thinking_only;
} RecurCd;

typedef struct RecurSpec
{
  RecurFormat format;
  char version[RECUR_NAME_MAX]; /* the format's own version string ("sushi-dsv41-loop-v1") */
  char dir[RECUR_PATH_MAX];
  int core_start, core_end;     /* the core [start, end): run T times */
  int trained;                  /* the passes it was trained for, 2 .. RECUR_PASSES_MAX */
  int slot_cap;                 /* the last pass-gate row a pass reads (alesha-v3, Loop4-HC; R5-A: trained - 2) */
  uint32_t hc, d;
  int n_bridges;
  RecurBridge bridge[RECUR_BRIDGES_MAX];
  int n_lora;
  RecurLora *lora;
  bool adapted[RECUR_LAYERS_MAX]; /* the layers a LoRA of the adapter is on */
  RecurCd cd;
  bool prompt_split_ok;         /* Prompt-Split is the format's (Loop4-HC) */
  uint32_t query;               /* Loop4-HC's depth attention's query width, else 0 */
  int n_unused;                 /* tensors accepted unused, by name (Flash-Next's dflash_bridges.*) */
  uint64_t tag;                 /* the format's identity tag (recur_identity's seed) */
  int n_files;
  Gguf *file[RECUR_FILES_MAX];  /* the safetensors files, open (their headers; values read at upload) */
  int n_ident;
  char ident[RECUR_FILES_MAX][RECUR_NAME_MAX]; /* the files the identity hashes, in order, under dir */
} RecurSpec;

/* one projection a family can adapt: its input and output a group, and its groups */
typedef struct RecurSite
{
  const char *name;             /* canonical: "attn.q_a", "shexp.down", "lin.qkv", ... */
  uint32_t in, out, groups;
  uint32_t out_at, out_w;       /* its rows in a fused output buffer (0, 0: not fused) */
  RecurPerm perm;
} RecurSite;

/* a family's model as a loader checks an adapter against it */
typedef struct RecurModel
{
  const char *arch;             /* general.architecture: "deepseek41" */
  int n_layers;
  uint32_t hc, d;               /* the streams: [token][hc][d] F32 */
  uint32_t n_sites;
  const RecurSite *site;
  const void *fam;
  /* whether a pass can repeat the core [start, end) (state of its own a pass would write twice): false, why in err */
  bool (*repeatable)(const void *fam, int start, int end, char err[OSMOS_ERR]);
} RecurModel;

RecurSpec *recur_spec_open(const char *path, const RecurModel *m, char err[OSMOS_ERR]);
void recur_spec_close(RecurSpec *s);
int recur_site_of(const RecurModel *m, const char *name);

#endif

/*
recur
  recurrent-depth ("looped") adapters on a stock model (DESIGN.md, "the recur module"): the prelude (layers before
  core_start) once, the core [core_start, core_end) T times - each pass after the first entered through a bridge, its
  layers adapted (LoRA) and its own state slots - then the coda (core_end on), adapted when T > 1. T = 1 is the stock
  model whatever the adapter: it is read and checked, then dropped.

RecurSpec
  an adapter as every part after its loader sees it, whatever its format: the core, the passes it was trained for,
  its bridges (kind, layer, per-pass weights), its LoRAs (layer, the family's site, rank, groups, scale; core or
  coda), LoopCD's defaults, the files its identity hashes. tensors are references into the open files (their headers
  read, their values at upload). a loader fills it whole or refuses: every key of the format's files allowlisted (used,
  checked, or informational), every tensor one role, every role filled once, shapes the model's.

RecurBridge
  part[slot][p]: R5-A's entry has one slot a trained pass past the first (entry.p<q>: slot q - 1, a pass p >= 1 reading
  slot min(p, trained - 1) - 1), its parts RECUR_R5A_*; the other kinds keep one slot, their parts named with their
  loaders, their per-pass gates as rows folded at upload (row min(p - 1, slot_cap) and min(T - 1 - p, slot_cap)).

RecurModel
  the family's side of a load: its layers and streams, the sites it can adapt (canonical names, shapes from its
  geometry, fused rows, row layout) and whether a core is repeatable (DeepSeek: no KV source, Engram or compressed KV
  from inside the core, the candidate blocks' source before it). recur_site_of: a site's index by its canonical name,
  or -1.

recur_spec_open
  the adapter at path, its format told by a fixed rule list: a directory holding loop.json is R5-A's; a safetensors
  file whose sibling .json says "version": 3 is alesha-v3's, "version": "loop4-hc-..." Loop4-HC's (both refused by
  name: not read by this build); anything else refused, the rules named. then the format's loader, then the checks
  every format shares (the core inside the model's layers past the first and repeatable, hc and d the model's, the
  trained passes 2 .. RECUR_PASSES_MAX). NULL with the file, key or tensor and why in err.

recur_spec_close
  the spec and its files. NULL is nothing to do.
*/
