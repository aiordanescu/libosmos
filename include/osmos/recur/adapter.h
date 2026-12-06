#ifndef OSMOS_RECUR_ADAPTER_H
#define OSMOS_RECUR_ADAPTER_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/model/gguf.h"
#include "osmos/q4x/weights.h"

/* a recurrent-depth ("looped") adapter of the q4x family, as its format's loader read it: the plan's RecurSpec fields
   (docs/recur-q4x-notes.md) for the two q4x formats - alesha-v3 (alesha-pro, Titus, xupremix) and Loop4-HC v3.0 -
   so that the module's own spec takes it over field for field. headers only: names, shapes, types and the sidecar's
   keys are checked here, values are read by the fold (osmos/recur/fold.h) */

#define RECUR_PASSES_MAX 8      /* T at most: the passes every reference evaluates (1 .. 8) */
#define RECUR_RANK_MAX 256      /* a low rank at most: one block's threads (osmos/gpu/recur_v3_ops.h) */
#define RECUR_CORE_MAX 32       /* a core's layers at most (Flash-Next's 16, Qwen4's 16, twice over) */
#define RECUR_BRIDGES_MAX (2 + RECUR_CORE_MAX) /* an entry and a mixer a core layer */
#define RECUR_LORAS_MAX 640     /* LoRA sites at most: 13 a layer over a core and a coda of 24 layers, rounded up */

typedef enum RecurFormat
{
  RECUR_FMT_V3 = 1,   /* alesha-v3: ckpt.safetensors + its sibling ckpt.json, sidecar "version": 3 */
  RECUR_FMT_L4HC = 2, /* Loop4-HC v3.0: *.safetensors + its sibling .json, "version": "loop4-hc-v3.0-zero-lora" */
} RecurFormat;

typedef enum RecurBridgeKind
{
  RECUR_ENTRY_GATED, /* alesha-v3 workspace entry: before core_start on pass >= 1 */
  RECUR_MIXER_GATED, /* alesha-v3 cross-pass mixer: before its core layer on pass >= 1, source the core exit */
  RECUR_ENTRY_HIST,  /* Loop4-HC entry: depth attention over [anchor, the earlier passes' core exits] */
  RECUR_MIXER_HIST,  /* Loop4-HC mixer: after its layer, depth attention over its own earlier outputs */
} RecurBridgeKind;

/* a bridge's named parts; NULL where its kind has none */
typedef enum RecurPart
{
  RECUR_NORM1,              /* norm_s (entries) / norm (mixers): [hc d] */
  RECUR_NORM2,              /* norm_a (entries) */
  RECUR_A,                  /* [rank][in] as stored: entry in = 2 hc d ([s | anchor]), mixer hc d */
  RECUR_B,                  /* [hc d][rank] as stored */
  RECUR_G1, RECUR_G1_PASS, RECUR_G1_REM, /* the gate on (s - base) / the mixer's base: base [hc d], pass/rem [rows][hc d] */
  RECUR_G2, RECUR_G2_PASS, RECUR_G2_REM, /* the gate on the low-rank delta */
  RECUR_Q_PROJ, RECUR_K_PROJ,            /* Loop4-HC: [hc][d][q] */
  RECUR_Q_PASS, RECUR_Q_REM,             /* Loop4-HC: [rows][hc][q] */
  RECUR_BIAS0, RECUR_SLOT_BIAS,          /* Loop4-HC: [hc] (anchor / self), [rows][hc] */
  RECUR_PARTS
} RecurPart;

typedef struct RecurBridge
{
  RecurBridgeKind kind;
  int layer;       /* entries: core_start; v3 mixers: the layer they run before; Loop4-HC mixers: the one after */
  bool after;      /* runs after the layer's output (Loop4-HC's mixers), else before its input */
  uint32_t rank, in, rows; /* the low rank, A's input width, the pass gates' rows */
  bool s_hat_rms;  /* v3 entry: s_hat = rms_match(norm_s(s), a) ("rms_match"), else norm_s(s) rms(a) ("mul_ref_rms") */
  bool delta_rms;  /* delta RMS-matched a stream to the base (v3 delta_rms_match; Loop4-HC always) */
  bool tanh_g1, tanh_g2; /* the gates through tanh (folded at upload) */
  bool norm_offset;      /* the norms' weights zero-centred: (1 + w) (Loop4-HC); else as stored (v3: 1-centred) */
  const GgufTensor *part[RECUR_PARTS];
} RecurBridge;

/* the q4x sites a LoRA adapts, in the plan's canonical names (osmos/recur/adapter.h's recur_q4x_site_name) */
typedef enum RecurQ4xSite
{
  RECUR_LIN_QKV, RECUR_LIN_Z, RECUR_LIN_A, RECUR_LIN_B, RECUR_LIN_OUT, /* Gated DeltaNet layers */
  RECUR_ATTN_Q, RECUR_ATTN_K, RECUR_ATTN_V, RECUR_ATTN_O,             /* QSA (attention) layers */
  RECUR_MOE_ROUTER,                                                    /* mlp.gate */
  RECUR_SHEXP_GATE, RECUR_SHEXP_UP, RECUR_SHEXP_DOWN,                  /* mlp.shared_expert */
  RECUR_Q4X_SITES
} RecurQ4xSite;

typedef struct RecurLora
{
  int layer;                 /* physical */
  RecurQ4xSite site;
  bool core;                 /* core (passes >= 1, gated by pass) or coda (T > 1, no pass gate) */
  uint32_t rank, in, out;
  float scale;               /* lora_alpha / rank */
  const GgufTensor *a, *b;   /* lora_a [rank][in], lora_b [out][rank], as stored (HF order) */
  const GgufTensor *pass_gate, *rem_gate; /* core: [rows][rank], folded into B per pass; coda: NULL */
} RecurLora;

typedef enum RecurCdRms
{
  RECUR_CD_RMS_GLOBAL, /* a token's hc streams together (v3's default) */
  RECUR_CD_RMS_STREAM, /* each stream (Titus's "per_stream", Loop4-HC's) */
} RecurCdRms;

typedef struct RecurCd
{
  float omega;         /* the adapter's default (0: off) */
  bool ref_first;      /* pass 0's core exit, else the pass before the last's ("prev") */
  RecurCdRms rms;
  bool thinking_only;  /* xupremix's loop_cd_thinking: the runtime refuses it with omega != 0 until rows carry it */
} RecurCd;

typedef struct RecurAdapter
{
  RecurFormat format;
  char version[48];        /* the sidecar's: "3" or "loop4-hc-v3.0-zero-lora" */
  int core_start, core_end;
  int trained;             /* the passes it was trained for (num_passes / max_trained_passes) */
  int slot_cap;            /* the last pass-gate row any pass reads (the clamp of every (p - 1, T - 1 - p)) */
  uint32_t hc, d;
  int n_bridges;
  RecurBridge bridge[RECUR_BRIDGES_MAX];
  int n_lora;
  RecurLora lora[RECUR_LORAS_MAX];
  RecurCd cd;
  bool prompt_split_ok;    /* Loop4-HC: Prompt-Split is the format's */
  uint32_t query;          /* Loop4-HC's query width (64), 0 else */
  int n_unused;            /* tensors accepted as unused by name (Flash-Next's dflash_bridges.*) */
  Gguf *file;              /* the safetensors (st_create), owned */
  char path[1024], sidecar[1024];
} RecurAdapter;

/* the passes' rows a bridge or LoRA reads on extra pass p of T: (p - 1, T - 1 - p), each clamped to slot_cap */
static inline int recur_slot(const RecurAdapter *a, int idx) { return idx < 0 ? 0 : idx > a->slot_cap ? a->slot_cap : idx; }

const char *recur_q4x_site_name(RecurQ4xSite s);
/* a site's input and output widths in a q4x model (its layer's kind aside); false past RECUR_Q4X_SITES */
bool recur_q4x_site_dims(const Q4xGeometry *g, RecurQ4xSite s, uint32_t *in, uint32_t *out);
/* whether a site exists on layer l: lin.* on Gated DeltaNet layers, attn.* on attention layers, the rest on both */
bool recur_q4x_site_on(const Q4xGeometry *g, RecurQ4xSite s, int l);

RecurAdapter *recur_v3_open(const char *st_path, const Q4xGeometry *g, char err[OSMOS_ERR]);
RecurAdapter *recur_l4hc_open(const char *st_path, const Q4xGeometry *g, char err[OSMOS_ERR]);
void recur_adapter_close(RecurAdapter *a);

#endif

/*
RecurAdapter
  what a q4x adapter is, format aside: the core [core_start, core_end) repeated T times, its bridges (where they run,
  their forms, their parts), its LoRAs (site, layer, rank, scale, the pass gates folded into B per pass), LoopCD's
  defaults. the tensors stay in the file; the fold (osmos/recur/fold.h) reads their values per T into what the kernels
  take. the plan's RecurSpec (docs/plans: "3.2 the spec") absorbs it: format, version, core, trained, slot_cap, hc, d,
  bridges, loras, cd and prompt_split_ok are its fields by name.

recur_v3_open
  st_path and its sidecar (the same stem, .json) as alesha-v3: "version" 3, "arch" qwen4_exp where given, the loop's
  keys in "loop_config" when it is there (the top level then holds only informational keys, as the reference reads
  it), else at the top level. every key allowlisted - used, checked against the model or the tensors, informational
  (named in fmt_v3.c with why), or refused by name (mixer_source other than core_exit, mode other than
  gated_workspace, loop_cd_rms_match false, per_pass_conditioning false); any other key refused by name. every tensor
  given one role (workspace_entry.*, core_steps.<i>.mixer.*, core_steps.<i>.layer.<site>.*, coda.<j>.<site>.*,
  dflash_bridges.* unused) and checked against the model's widths and the layer's kind; a tensor no role takes, a
  missing part, a misshapen or mistyped one refused by name. the forms default as the reference's v3 reader does
  (mul_ref_rms, global LoopCD RMS, ref prev, no delta RMS match, a mixer every core step); a sidecar's mixer_layers
  must be the layers with mixer tensors. slot_cap: min(rows - 1, max_trained_passes - 2), max_trained_passes the
  loop_config's, else T_max / t_max (top level first; null: none), else max_passes + 1. NULL with why in err.

recur_l4hc_open
  st_path and its sidecar as Loop4-HC v3.0: "version" loop4-hc-v3.0-zero-lora; layers, hidden size, streams and
  experts the model's; query_dim 64, rms_eps 1e-6, every LoRA rank 0 (only the zero-LoRA export exists); mixers after
  the listed layers, inside the core; the 16 entry and 15 a mixer tensors by name and shape, F32 or BF16. slot_cap
  max_trained_passes - 2 (the pass rows' last). LoopCD: ref first, per-stream RMS, omega the sidecar's loop_cd_omega
  or 0. NULL with why in err.

recur_adapter_close
  the adapter and its file. NULL is nothing to do.
*/
