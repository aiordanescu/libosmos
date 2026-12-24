/* the Qwen forward's shapes (osmos/q4x/forward.h): its weights on the device, a step's buffers, a sequence's state */
#pragma once

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/graph.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/npu_pack.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/tier.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/npu_moe.h"
#include "osmos/mem/rowread.h"
#include "osmos/mem/rowstream.h"
#include "osmos/npu/npu.h"
#include "osmos/q4x/dflash.h"
#include "osmos/q4x/forward.h"
#include "osmos/model/moe_route.h"
#include "osmos/dflash/dflash_core.h"
#include "osmos/gpu/overflow.h"
#include "osmos/model/mrope.h"
#include "osmos/q4x/recur.h"
#include "osmos/recur/recur.h"
#include "osmos/run/adapter_gpu.h"

/* a sequence's state slots at most: each layer's own, and a looped core's extra passes' (osmos/recur/schedule.h) */
#define Q4X_MAX_STATES (Q4X_MAX_LAYERS + (RECUR_PASSES_MAX - 1) * RECUR_CORE_MAX)

/* a step's buffers, for max_tokens tokens */
typedef struct Q4xBuf
{
  float *h, *xn, *lo, *gate, *mixed, *inj, *out, *x;                  /* the residual, a mixer's, a block's output */
  float *qkv, *z, *al, *be, *g, *b, *cv, *qkn, *ro, *fo;              /* a DeltaNet's (aliased in part_scratch) */
  float *qf, *kr, *vr, *q, *gt, *ao, *fa; /* an attention's (vr: v to the cache; k fused in qk_kv_put; fa: its chunks') */
  float *iqr, *iq, *ikr, *ixs; /* QSA's indexer: q raw then normed and roped, the raw keys, a piece's scores */
  int32_t *sel, *npick;        /* its picks: a token's blocks (q4x_ix_pick), their count */
  float *rl, *w, *ga, *up, *y, *shg, *shu, *sh, *sl;                  /* the MoE's (shg, shu aliased in part_scratch) */
  uint8_t *part_scratch; /* shared layer_part & MTP transient scratch pool (sized to max mutually exclusive phase) */
  uint64_t part_scratch_bytes;
  int32_t *ids, *rows, *cnt, *gidx, *hidx, *where; /* the picks, mm_group's tables (q4x_expert_tiles) */
  int32_t *eoff;                                   /* their experts' offsets (q4x_expert_tiles' scratch) */
  uint32_t *xg, *yg, *xd, *yd;
  const void **ptr;                                /* Q4X_GROUP_TENSORS tables of entries */
  void *x16, *xe16;                                /* mm's f16 activations: a matrix's, the experts' tiles */
  uint64_t x16_bytes, xe16_bytes;                  /* allocated bytes of b.x16 and b.xe16 */
  void *x16b; /* a small step's mixer's down's silu as f16 for its up (mm_run_silu: x16 still read), MM_SILU_MAX_TOKENS rows */
  int32_t *overflow;                               /* an activation past f16's: the step refused */
  /* a decode's int8 experts (q8_experts; resident experts, q8_enabled): route_tok's tables over the step's picks, x
     and the activations rounded (MV_MAX_TOKENS tokens at most) */
  int32_t *q_gidx, *q_sidx, *q_cnt, *q_xrow;
  float *q_wsel, *q_xd, *q_hd;
  const void **q_wptr;
  int8_t *q_x, *q_h;
  /* opt-in W4A4 (--int4) activation & MoE routing scratch (NULL when !f->int4) */
  uint8_t *w4_q, *w4_hq, *w4_sq, *w4_shq;
  float *w4_sx, *w4_hsx, *w4_ssx, *w4_shsx;
  int32_t *w4_gidx, *w4_sidx, *w4_cnt, *w4_xrow;
  const void **w4_wptr;
  float *emb, *key, *val, *gated, *nrm, *conv;                        /* the n-gram layer's (aliased in part_scratch) */
  int32_t *ple_rows, *tok;                                            /* device: its rows, the step's tokens */
  uint8_t *ple_sbuf; /* device: a streamed n-gram table's step rows, a token's ple_heads (stream_ngram) */
  int32_t *ple_iota; /* their places 0 .. : q4x_rows' row indices over ple_sbuf */
  float *taps;       /* device: the step's taps, [token][n_taps][n_embd] (Q4xOptions' tap_layers; NULL: none) */
  void *top_part;                                                     /* q4x_greedy's slices' bests (ops_argmax) */
  int32_t *pin_rows, *pin_tok, *pin_ids, *pin_overflow;               /* their pinned host copies */
  float *logits;
  int32_t *slot; /* host, [max_tokens]: a row's logits slot (its own row), or -1 - its last step's (osmos/gpu/kept.h) */
  /* a vision build's (Q4xOptions' vision; NULL without): a step's rotary tables, each run's cells from its first
     pooled block's first member (Q4X_POS_ROWS rows of (t, h, w)) and their pinned copy; the step's image rows
     ([max_tokens][n_embd], at the step's token rows: the MTP head's seed reads them back) */
  int32_t *mpos, *pin_mpos;
  float *vrow;
} Q4xBuf; /* its buffers the forward's record's: never freed as an array of its first pointers */

/* the MTP head's buffers (with a head): a step's hidden rows, a draft's inputs and logits */
typedef struct Q4xMtpBuf
{
  float *hid;   /* [max_tokens][hc n_embd]: each step's final residual (the head's h) at its rows */
  float *hin;   /* [part_tokens][hc n_embd]: the head's h rows (aliased in b.part_scratch) */
  float *emb;   /* [part_tokens][n_embd]: the head's tokens' embedding (aliased in b.part_scratch) */
  float *join;  /* [part_tokens][hc][2 n_embd]: eh_proj's input when not using side x16 (aliased in b.part_scratch) */
  float *logits; /* [min(max_tokens, Q4X_MAX_RUNS)][the shortlist]: a draft step's, a sequence a row */
  void *top_part; /* q4x_top_fast's scratch */
  /* coherent mapped host/device control buffers for synchronous draft steps (zero SDMA H2D/D2H copies) */
  int32_t *tok_host, *tok_dev;
  int32_t *hrow_host, *hrow_dev; /* active row gather indices into b.h on round >= 1 (avoids D2D compaction) */
  int32_t *id_host, *id_dev;
  float *p_host, *p_dev;
  int32_t *dpos_host, *dpos_dev; /* vision draft rotary tables (NULL when !f->vision) */
} Q4xMtpBuf;

/* the DFlash2 drafter's buffers (with a drafter): a seed's context rows, then a block's */
typedef DfBuf Q4xDfBuf; /* the drafter's buffers: the DFlash2 core's (dflash_core.h) */

#define Q4X_SIDE_STEP 64 /* a step this small or smaller: the second stream (decode, multi-lane verify) */
#define Q4X_GRAPH_MAX_RUNS 16u
#define Q4X_GRAPH_MAX_TOK Q4X_SIDE_STEP
#define Q4X_GRAPH_MAX_LEN 9u
#define Q4X_GRAPH_CAP 64u
#define Q4X_GRAPH_WARM_CAP 32u
/* Break-even capture amortization (measured ~4 ms capture vs ~0.4 ms/replay -> ~10 replays):
   steady 1-tok/lane decode warms lazy per-device rings and skips 3-step dense->sparse transitions;
   variable-n verify shapes capture only after repeating past break-even. */
#define Q4X_GRAPH_WARM_DEC 4u
#define Q4X_GRAPH_WARM_VER 12u
/* 2-stage multi-GPU causal micro-batch prefill pipeline: activates on whole-resident 2-GPU prefill steps where
   compute dominates per-stage weight reads (c * n >> 2 * T_weight), keeping both GPUs busy concurrently at 0-ULP. */
#define Q4X_PIPE_MIN_TOK 1024u
#define Q4X_PIPE_MAX_CHUNKS 4u

/* Per-step mutable descriptors copied into VRAM before CUDA Graph replay (0-ULP identical to eager *_runs). */
typedef struct Q4xStepCtrl
{
  int32_t pos0[Q4X_GRAPH_MAX_RUNS];
  uint32_t off[Q4X_GRAPH_MAX_RUNS];
  uint32_t len[Q4X_GRAPH_MAX_RUNS];
  uint32_t cur[Q4X_GRAPH_MAX_RUNS];
  uint32_t nv_last[Q4X_GRAPH_MAX_RUNS];
  uint32_t run_of[Q4X_GRAPH_MAX_TOK];
  uint32_t tok_in[Q4X_GRAPH_MAX_TOK];
  uint64_t score_off[Q4X_GRAPH_MAX_RUNS];
  const int32_t *pages[Q4X_GRAPH_MAX_RUNS];
  /* state[l][0]: DeltaNet conv ring or QSA ixr ring; state[l][1]: DeltaNet ssm state ring */
  float *state[Q4X_MAX_LAYERS][2][Q4X_GRAPH_MAX_RUNS];
} Q4xStepCtrl;

typedef struct Q4xGraphShape
{
  uint32_t runs;
  uint32_t n;
  uint32_t max_len;
  uint32_t attn_chunks;
  uint32_t ix_nv_cap;
  uint8_t sparse;
  uint8_t ix_chunked;
  uint8_t step_q8;
  uint8_t pending_in;
} Q4xGraphShape;

typedef struct Q4xGraphEntry
{
  Q4xGraphShape shape;
  void *exec;
} Q4xGraphEntry;

typedef struct Q4xGraphWarm
{
  Q4xGraphShape shape;
  uint32_t hits;
} Q4xGraphWarm;
/* a step's rotary table's rows: its tokens and each run's members of its first pooled block before its position */
#define Q4X_POS_ROWS(f) ((uint64_t)(f)->max_tokens + (uint64_t)Q4X_MAX_RUNS * (uint32_t)(f)->w->geo.ix_ratio)

/* a step's image rows (a vision build's): its tokens t .. t + n - 1, b.vrow's rows from row */
typedef struct Q4xVspan
{
  uint32_t t, n, row;
} Q4xVspan;
#define Q4X_ROW_BUFS 96 /* b's buffers at most (hip_q4x_make.c's table) */
#define Q4X_ROW_THREADS 64 /* stream_ngram's readers */

struct Q4xForward
{
  OsmosLedger *ledger; /* borrowed (Q4xOptions'): every allocation of the forward and its sequences */
  GpuBufs bufs;        /* every GPU and pinned buffer of the forward, recorded as made (alloc, osmos/gpu/bufs.h) -
                          freed from the record, the last made first */
  OverflowFlag ovf;    /* main step's f16 overflow flag (osmos/gpu/overflow.h) */
  int32_t *main_overflow; /* canonical main overflow device slot (b.overflow temporarily swaps to df_overflow in drafters) */
  int32_t *df_overflow, *df_pin_overflow; /* isolated drafter (MTP / DFlash2) overflow slot: never poisons target seqs */
  OverflowFlag df_ovf;
  DfOvfTracker df_ovf_tr, mtp_ovf_tr; /* async-seed F16 overflow window trackers for DFlash2 and MTP */
  bool df_all_mm;      /* true when every DFlash2 layer matrix is taken by q4x_mm_takes */
  bool sub_step;       /* true inside sub-batched layer() loop (n > MM_MAX_TOKENS): disables s2 overlap on tail chunks */
  uint64_t steps; /* q4x_step's calls: b.taps the last one's (a batch past Q4X_MAX_RUNS is several: Q4xSeq.step_id) */
  const Q4xWeights *w;
  const Q4xMtp *mtp; /* or NULL */
  const Q4xDflash *df; /* or NULL */
  void **df_dev;       /* its tensors' bytes on the device (its file's table) */
  uint32_t df_ring;    /* a sequence's drafter rings' rows: the drafter's window and Q4X_SLOTS (max_ctx at most) */
  uint32_t df_vocab;   /* DFlash2 shortlist vocab rows scored by the head (valid_vocab when o->df_vocab == 0) */
  uint64_t df_gen_next; /* monotonic per-forward lineage counter for sequence DFlash2 ring preservation across marks */
  Q4xDfBuf d;
  void **dev, **tab_dev, **mtp_dev, **ov_dev; /* a tensor's bytes on the device, by its index in its file's table (the
                                                 model's - none where the overlay or external table stands in for it -,
                                                 the external Engram table's, the MTP head's, the overlay's) */
  float *ple_conv_f32; /* ple_conv1d.weight widened from F16/BF16 to F32 on device (NULL when stored as F32) */
  uint32_t max_ctx, max_tokens, logit_rows;
  Q4xRope rope; /* every rotation's: plain to the native context, YaRN past it (q4x_rope) */
  Q4xBuf b;
  AttnCore *attn; /* the full layers' attention (attn_core: its scratch b.fa, borrowed) */
  KvPool *kv_pool; /* shared physical KV page pool across all sequences */
  /* a looped adapter's module (osmos/recur/recur.h; NULL: the stock forward) and the state slots its schedule visits:
     n_slots of them, slot s < n_layers layer s's own, past it a core layer's on a pass >= 1 (q4x_slot_layer) */
  Recur *recur;
  const RecurVisit *visit; /* the visit a step's layer runs (q4x_lora's), NULL outside a step's layers (the MTP head) */
  OsmosAdapterGpu ad;
  int n_slots, core_start, core;
  uint8_t *kc_pool[Q4X_MAX_STATES], *vc_pool[Q4X_MAX_STATES]; /* attention slots' paged Q8_0 KV slabs */
  float *ixk_pool[Q4X_MAX_STATES]; /* attention slots' paged QSA pooled indexer keys */
  uint8_t *mkc_pool, *mvc_pool; /* MTP head's paged Q8_0 KV slabs (when mtp != NULL) */
  float *mixk_pool; /* MTP head's paged QSA pooled indexer keys (when mtp != NULL) */
  uint64_t kv_bytes; /* total bytes of physical KV pool slabs (counted in fixed_bytes / bufs) */
  bool kv_full; /* true when last step or load was refused due to KV pool exhaustion */
  Q4xMtpBuf m;
  OsmosProbe probe;
  void *probe_arg;
  q4x_tap_fn tap;
  void *tap_arg;
  /* primary stream s0 (flags=0: serializes with Stream 0 hipMemset and supports CUDA Graph capture) and second
     stream s2 (non-blocking: overlaps small inject / gates / QSA / shared expert beside s0); f->st holds the stream
     currently targeted by q4x_mat* / q4x_lora (s0 or s2) */
  void *st;
  hipStream_t s0, s2;
  Q4xStepCtrl *pin_ctrl, *dev_ctrl;
  const Q4xGraphShape *gs; /* non-NULL only while capturing a CUDA Graph on this stage */
  Q4xGraphEntry graphs[Q4X_GRAPH_CAP];
  Q4xGraphWarm graph_warm[Q4X_GRAPH_WARM_CAP];
  uint32_t n_graphs, n_graph_warm;
  bool graphs_off;
  hipEvent_t e_in, e_out;
  hipEvent_t e_mix, e_inj; /* a small step's inject on s2: the norm's output ready, the inject's done */
  hipEvent_t e_gates;      /* a small step's DeltaNet gates on s2 (alpha, beta, their gates): done */
  hipEvent_t e_ix;         /* a small step's QSA indexer on s2 (its keys and picks): done */
  bool inj_side;           /* an inject on s2 not yet waited for (q4x_inj_wait) */
  bool moe_side;           /* a shared expert on s2 not yet waited for (q4x_moe) */
  bool sh_x16_ready;       /* fused shared expert preserved b.x16 (b.mixed's f16) for q4x_moe at n <= MM_MAX_TOKENS */
  bool sh_w4_ready;        /* W4A4 shared expert already quantized b.mixed into (b.w4_q, b.w4_sx) for q4x_moe */
  bool st_busy;            /* true while async work (MTP/DFlash seed) may still be in flight on NULL/s2 */
  hipEvent_t pin_free; /* the pinned buffers' last copy to the GPU done (q4x_pin_wait, q4x_pin_sent) */
  void *wait_ev;       /* spin-wait on decode/draft steps, blocking sleep on prompt reads (osmos/run/gpu.h) */
  /* stream_ngram: the n-gram table's file and readers, a step's rows read into ple_stage (pinned) at its embed, copied
     to b.ple_sbuf at the n-gram layer; ple_copied that copy's end (the next step's reads wait for it) */
  int32_t tap_layer[Q4X_MAX_TAPS]; /* Q4xOptions' tap_layers, ascending; n_taps of them */
  uint32_t n_taps;
  int tap_feature; /* what a tap is (Q4X_DF_FEATURE_*): the drafter's geo.feature; MEAN without one. HC_MIXED: the rows
                      q4x_tap_mixed keeps in layer tap_layer[k] + 1 */
  bool stream_ngram;
  bool bf16_mm; /* route BF16 dense matrices through mm (WMMA) when the model's dense weights are BF16 */
  uint8_t *bf16r_m, *bf16r_ov, *bf16r_mtp; /* 1 per tensor repacked in place to QUANT_BF16R (q4x_type) */
  bool int4;         /* opt-in W4A4 (--int4) enabled */
  bool int4_dense;   /* --int4-dense: the routed experts in source precision */
  bool w4a4_experts; /* true when routed MoE experts were stream-repacked to resident W4H32 GPU slabs */
  uint8_t *w4_m, *w4_ov; /* 1 per dense tensor repacked in place to W4H32 */
  int64_t w4_dense_delta; /* net byte delta from replacing raw dense tensors with W4H32 */
  W4a4Experts w4_ex; /* resident GPU W4H32 slabs for routed experts (owned, freed in destroy) */
  OsmosDenseQuant dq_mode;
  const OsmosCalib *dq_calib; /* borrowed only during resident upload */
  uint64_t calib_id;
  bool has_calib;
  uint32_t *dq_m, *dq_ov;
  GpuDqStats dq_stats;
  bool no_int8; /* the experts' int8 decode off (Q4xOptions') */
  bool q8_ok[Q4X_MAX_LAYERS]; /* cached static Q8 eligibility per layer (types + dims + table/membrane) */
  bool mtp_q8_ok, q8_any;     /* cached static Q8 eligibility for MTP layer and across model layers */
  bool step_q8;               /* !no_int8 && q8_enabled(), sampled once per step / MTP draft */
  uint64_t identity;          /* cached q4x_compute_identity(f) (inputs immutable after creation) */
  bool draft_depth; /* the MTP head's drafts a round by their cost (Q4X_MTP_DEPTH; Q4xOptions' no_draft_depth off) */
  bool reading; /* the steps a prompt's read (q4x_forward_reading): the matrix cores at any size, never int8 */
  int ple_fd;
  /* the experts' store (q4x_forward_whole): Tier-0 VRAM slabs + Tier-1/2 pinned host slots & membrane, the model's
     files opened O_DIRECT when streamed, and the device/host tables [layer][gate, up, down][expert] of their addresses */
  Experts ex;
  int *exp_fds;
  const void **exp_tab;         /* every expert resident: their addresses' device table [layer][tensor][expert] */
  const void **h_tab;           /* host mirror of exp_tab (whole, or Tier-0 VRAM pointers when streamed) */
  const void **mtp_exp_tab;     /* MTP head's experts' device table [tensor][expert] (for route_tok + q8_experts) */
  void *mtp_head;               /* optional Q4_0 shortlist draft-only lm_head (NULL: use w->output) */
  uint32_t mtp_head_type;
  bool exp_units;               /* the experts behind the store (q4x_weights_experts: none an overlay's) */
  bool whole;                   /* every expert resident in GPU/RAM (no NVMe membrane streaming) */
  uint32_t lanes;               /* planned concurrent sequence lanes (Q4xOptions.lanes; 0: 1) */
  const void *(*h_ex)[POOL_PARTS]; /* streamed: a step's runs' experts' addresses (the membrane's) */
  uint32_t *h_by, *h_row, *h_run, *h_est; /* their routing (moe_route): picks, rows, runs, the sort's scratch */
  int32_t *h_gidx, *h_hidx, *h_cnt;       /* moe_route's slot scratch and the step's entry counts */
  MoeEntry *h_ent;                         /* an int8 decode's entries (moe_q8_entries) */
  int32_t *h_pin_ids;                     /* pinned D2H router picks (streamed) */
  uint8_t *moe_build, *moe_pin, *moe_dev; /* compact MoE staging (cached host, pinned host, device) */
  uint64_t moe_cap;
  uint64_t fixed_bytes, pinned_bytes;
  Rowread *ple_read;
  uint8_t *ple_stage;
  uint64_t *ple_off;
  RowStream ple_rs; /* the step's rows read under the GPU's work (osmos/mem/rowstream.h): ple_read, ple_off, ple_stage */
  uint32_t ple_n;
  hipEvent_t ple_copied;
  uint32_t side_spin; /* q4x_forward_side_spin: a delay before the shared expert, on s2 (0: none) */
  /* a vision build (Q4xOptions' vision): the last step's image rows in b.vrow (n_vspan of them, Q4X_MAX_RUNS at
     most a run: a seed's from them) */
  bool vision;
  Q4xVspan *vspan;
  uint32_t n_vspan;
  int32_t *vtok;    /* host [max_tokens]: a step's tokens as its n-gram layer reads them (an image row's the image token) */
  MropeSpan *mspan; /* host [max_tokens]: a run's spans as mrope_run reads them */
  /* a step past MM_MAX_TOKENS (hip_q4x_step.c): b's buffers a token a row (each one's field and row bytes), moved to a
     sub-batch's rows; and its runs' sequences at a sub-batch's start (their rings' cur and positions moved on) */
  struct
  {
    void *p;
    uint64_t row;
  } rows[Q4X_ROW_BUFS];
  uint32_t n_rows;
  Q4xSeq *sub_seq; /* Q4X_MAX_RUNS of them */
  /* the NPU beside the GPU (Q4xOptions' npu, hip_q4x_npu.c): a prompt step's statically assigned experts
     (npu_owns_expert(e, E, share)) — all full and partial parts go to the NPU, GPU mm_group skips them (cnt zeroed);
     partial (< 128) parts stage safely through npu_tail_c0/c1 + npu_copy_tail for 100% split & batch invariance */
  Npu *npu;
  float npu_share;                 /* the share of a layer's experts statically assigned to the NPU */
  bool npu_layer[Q4X_MAX_LAYERS];  /* a kernel for each of its experts' formats */
  uint32_t npu_exp_k[Q4X_MAX_LAYERS]; /* static NPU expert count per layer (scaled by format speed) */
  uint32_t npu_batch;              /* per-chunk A buffer capacity (parts) */
  NpuPart *npu_sel;                /* mapped [NPU_SELECT_MAX]: the parts taken (npu_select_q4x_static) */
  uint32_t *npu_nsel, npu_pack0;   /* mapped: their count; chunk 0 pre-packed count */
  int32_t *npu_tok, *npu_slot;     /* device [NPU_SELECT_MAX * NPU_TOKENS]: rows of b.mixed and slots of b.xe16 */
  NpuMoeTail npu_tail;             /* shared tail staging buffers + per-part c0/c1 output pointers */
  hipEvent_t npu_packed;           /* the parts packed: the NPU may read them */
  const void **npu_w0, **npu_w1;   /* host [npu_batch] */
  uint64_t npu_bytes;              /* GPU + mapped host bytes allocated in q4x_npu_make (counted in fixed_bytes) */
  uint64_t npu_wanted, npu_taken;  /* summed: parts pre-packed, and parts statically selected */
  /* multi-GPU pipeline layer split (hip_q4x_mgpu.c; single-GPU: n_stages 1, layer_lo 0, layer_hi n_layers) */
  int device_id;
  int layer_lo, layer_hi;
  bool is_primary;
  uint32_t n_stages;
  Q4xForward *stages[OSMOS_MAX_GPUS];
  OsmosLedger *stage_ledger; /* owned ledger on secondary stages (d >= 1); NULL on stage 0 */
  uint64_t stage_moe_bytes;
  float *h_bounce_h;    /* pinned [max_tokens][hc][D] on stage 0 for inter-stage residual bounce */
  float *h_bounce_taps; /* pinned [n_taps][max_tokens][D] on stage 0 for secondary-stage DFlash2 taps */
  hipEvent_t pipe_ev[Q4X_PIPE_MAX_CHUNKS]; /* per-chunk completion events for 2-GPU pipelined prefill */
};

#define Q4X_SLOTS (Q4X_MAX_BACK + 1) /* a ring's states: the latest and those behind it */

struct Q4xSeq
{
  GpuBufs bufs; /* its GPU buffers, recorded as made (its forward's ledger's) */
  Q4xForward *f;
  int32_t pos;
  int32_t prompt_end; /* q4x_seq_prompt's: no logits for its tokens before prompt_end - 1 (0: none) */
  MropeRing mring; /* its last cells' rotary positions (osmos/model/mrope.h: text's (c, c, c) while no image came) */
  const int32_t *step_mpos; /* its last step's table at cell step_pos0 (b.mpos), or NULL: text's (the seed's) */
  float *ssm[Q4X_MAX_STATES], *conv[Q4X_MAX_STATES]; /* a DeltaNet slot's S and conv history, Q4X_SLOTS each */
  float *ixr[Q4X_MAX_STATES];                        /* an attention slot's raw indexer keys' O(1) ring */
  KvSeqPages kv;                                     /* shared KV pool page table (target QSA + MTP head) */
  float *ple_hist;                                   /* the n-gram layer's conv history, Q4X_SLOTS of them */
  uint32_t cur, back;                                /* the rings' latest slot, and the states kept behind it */
  int32_t last[Q4X_MAX_NGRAM + Q4X_MAX_BACK];        /* its last tokens, the latest first (a rollback's too) */
  int n_last;
  /* with an MTP head: its raw keys' O(1) ring, the main model's h of position pend_pos (-1: none), last step's place */
  float *mixr;
  float *pend;
  int32_t pend_pos, step_pos0;
  int32_t mtp_own;       /* the head's cache rows [0, mtp_own) this conversation's: seeded, loaded or zeroed (no other lane's) */
  int32_t mtp_seed_from; /* start of last seeded range for this step (-1: not seeded yet for current step) */
  uint64_t mtp_seed_gen; /* async-seed overflow window generation (0: verified clean) */
  uint32_t step_row0, step_n, step_t0; /* step_t0: its first token's place in the step (its taps' row) */
  uint64_t step_id;                     /* the forward's step it was in (Q4xForward.steps): DFlash's taps its own */
  /* with a drafter: each layer's key and value rings (df_ring rows of kv floats, position p at p % df_ring), the
     context positions they hold (df.lo .. df.pos - 1, high-water df.hi, lineage df.gen) */
  float *dk[Q4X_DFLASH_MAX_LAYERS], *dv[Q4X_DFLASH_MAX_LAYERS];
  DfCursor df;
  int32_t *step_tok; /* [max_tokens], host */
  /* a step failed after its GPU work began (q4x_step): its DeltaNet and n-gram rings part written - refused by every
     step, rollback, save and draft until a load (q4x_seq_reset: refuse() and a new sequence clear it) */
  bool broken;
  Q4xSeq *stage_seq[OSMOS_MAX_GPUS]; /* stage 0: self; stages 1..n_stages-1: per-stage KV page table & recurrent rings */
  uint32_t kv_synced;                /* secondary stage: how many kv.h_pages entries have been synced to kv.d_pages */
};

/* a sequence's buffers' bytes: a DeltaNet layer's state and conv history, an attention cache's row, the n-gram
   layer's conv history */
typedef struct Q4xSeqBytes
{
  uint64_t ssm, conv, kv_row, ple;
  uint64_t ix_block, ix_ring; /* QSA's: a pooled key's (a block's), the raw keys' ring (q4x_ix_ring rows) */
} Q4xSeqBytes;
/* the raw keys' ring: a partial block's members plus rollback reach and MTP speculative draft headroom (q4x_ix_pool) */
#define Q4X_IX_RING(ratio) ((uint32_t)(ratio) - 1u + 2u * Q4X_MAX_BACK)

Q4xSeqBytes q4x_seq_bytes(const Q4xGeometry *g);
/* the physical layer of state slot s (its weights' and kind's): s itself below n_layers, else its core layer */
static inline int q4x_slot_layer(const Q4xForward *f, int s)
{
  return s < f->w->geo.n_layers || !f->core ? s : f->core_start + (s - f->w->geo.n_layers) % f->core;
}
/* hip_q4x_recur.c: the module made for Q4xOptions' recur (none: the stock forward, n_slots n_layers), and gone */
bool q4x_recur_make(Q4xForward *f, const RecurOptions *o, char err[OSMOS_ERR]);
void q4x_recur_destroy(Q4xForward *f);
/* the module around a visit over the step's n rows (b.h): before its layer (a bridge, LoopCD) and after (the anchor,
   a pass's exit, LoopCD's reference) - *pending the layer before's MoE output, combined into b.h first where a bridge
   reads it (and then false) */
bool q4x_recur_in(Q4xForward *f, const RecurVisit *v, uint32_t n, bool *pending, char err[OSMOS_ERR]);
bool q4x_recur_out(Q4xForward *f, const RecurVisit *v, uint32_t n, bool *pending, char err[OSMOS_ERR]);
/* y (rows ys apart) += the running visit's LoRA of site (osmos/q4x/recur.h's Q4xSite) for n rows of F32 x (xs
   apart), on the stream the matmuls launch on now (f->st) - right after the site's projection, before anything reads
   y; nothing without a module, outside a visit or where the site is not adapted */
bool q4x_lora(Q4xForward *f, int site, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys);
bool q4x_seq_reset(Q4xSeq *s); /* hip_q4x_seq.c: empty, position 0 (its recurrent states and histories zeroed) */

/* y = W x for n tokens (rows xs, ys apart): mm (f16 activations, WMMA) for a matrix it tiles, else the matvec - by the
   matrix alone, so a token's bits are its own whatever its batch (hip_q4x_layers.c). `ready`: b.x16 is this x's already
   (the call before made it); q4x_mat2: two matrices on one x, one launch when mm takes both (mm_run2: each the bits it
   takes alone) */
/* the pinned host buffers (b.pin_tok, b.pin_rows) are read by copies queued, not done: before the host writes them
   again, the last copy waited for (else a seed's copy queued behind a busy GPU reads the next draft's tokens); after a
   copy from them, its end marked */
bool q4x_pin_wait(Q4xForward *f);
bool q4x_pin_sent(Q4xForward *f);
/* the mixer's inject (hc rows: latency, not bandwidth) beside the rest of the mixer on s2, a small step's: b.inj its
   output, b.xn its input - waited for before either is touched again (the next mixer, an hc_combine) */
bool q4x_inj_wait(Q4xForward *f);
bool q4x_mat(Q4xForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs,
             uint32_t n, float *y, uint32_t ys, bool ready);
bool q4x_mat2(Q4xForward *f, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
              uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
              bool ready);
/* k (MM_BATCH_MAX at most for one launch) matrices on one x: one mm_batch when mm takes every one and they share a
   type, else each its own call - `ready` (b.x16 holds x; x itself may be stale: the DFlash2 core's fused conv) carried
   to every one */
bool q4x_mat_n(Q4xForward *f, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
               uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready);
/* the step's mm activations all within f16: coherent mapped flag checked after step sync (false with why, the flag
   reset, when set) */
bool q4x_overflow_ok(Q4xForward *f, char *err);
bool q4x_overflow_settle_all(Q4xForward *f, char *err);
void q4x_overflow_reset_all(Q4xForward *f);
const void *q4x_dev(const Q4xForward *f, const GgufTensor *t);
uint32_t q4x_dq_type(const Q4xForward *f, const GgufTensor *t);
uint32_t q4x_dq_target(const Q4xForward *f, const GgufTensor *t);
uint32_t q4x_type(const Q4xForward *f, const GgufTensor *t);
bool q4x_is_w4a4(const Q4xForward *f, const GgufTensor *t);
bool q4x_repack_w4a4(Q4xForward *f, char *err);
bool q4x_repack_bf16r(Q4xForward *f, char *err);
uint64_t q4x_mtp_head_bytes(const Q4xForward *f);
bool q4x_build_mtp_head(Q4xForward *f, char *err);
/* the NPU's (hip_q4x_npu.c): a layer's share of n tokens' picks taken from its tables and packed (0: none); its gate and
   up, then its down, once the GPU's of each are queued */
int q4x_npu_take(Q4xForward *f, const Q4xLayer *L, uint32_t n, const Q4xExpertBounds *bd, const Q4xExpertTiles *et,
                 uint32_t D, uint32_t ff);
bool q4x_npu_gate_up(Q4xForward *f, const Q4xLayer *L, uint32_t D, uint32_t ff, char err[OSMOS_ERR]);
bool q4x_npu_pack_down(Q4xForward *f, uint32_t ff);
bool q4x_npu_down(Q4xForward *f, const Q4xLayer *L, uint32_t D, uint32_t ff, char err[OSMOS_ERR]);
void q4x_npu_destroy(Q4xForward *f);
bool q4x_npu_make(Q4xForward *f, const char *dir, float share, char err[OSMOS_ERR]); /* Q4xOptions' npu */
void q4x_seen(const Q4xForward *f, const char *step, int layer, float *dev, uint64_t n);
/* hip_q4x_step.c: an HC_MIXED tap (f->tap_feature) - layer l's hc-mixed attention input, b.mixed's n rows right after
   its hc_attn mix (a sub-batch's: the step's rows k0 .. k0 + n), into b.taps where layer l - 1 is a tap; nothing for
   another layer or a MEAN forward. a looped core's visit: only its layer's last (f->visit->later false) */
bool q4x_tap_mixed(Q4xForward *f, int l, uint32_t k0, uint32_t n);

/* hip_q4x_layers.c: a layer's blocks on n tokens of b.h (the residual), its output into b.h */
/* combine: the block before's output (b.out, b.inj) into b.h first, in its norm's launch (q4x_hc_combine_norm);
   need_x16: also write b.mixed's f16 copy into b.x16 when a downstream projection uses mm */
bool q4x_mix(Q4xForward *f, const GgufTensor *norm, const GgufTensor *down, const GgufTensor *up,
             const GgufTensor *inject, uint32_t n, bool combine, bool need_x16);
/* a step's sequence: its tokens t0 .. t0 + n - 1 of the step's (q4x_step); an attention's, its cache and position */
typedef struct Q4xRun
{
  Q4xSeq *s;
  uint32_t t0, n;
  const int32_t *mpos; /* its rotary table at its first token's cell (q4x_ops.h's), or NULL: text's */
} Q4xRun;
typedef struct Q4xCache
{
  uint8_t *kc, *vc;
  float *ixk, *ixr;           /* its indexer's pooled keys and ring (QSA) */
  const int32_t *block_table; /* sequence's device physical page table */
  int32_t pos;
  uint32_t t0, n;
  const int32_t *mpos; /* its run's (Q4xRun's) */
} Q4xCache;
/* the blocks with a sequence's own: the step's n tokens through the weights at once, each run's through its own */
bool q4x_deltanet(Q4xForward *f, const Q4xRun *r, uint32_t runs, int l, int slot, uint32_t n);
bool q4x_attention(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n);
bool q4x_attention_kv(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n);
bool q4x_moe_shared(Q4xForward *f, const Q4xLayer *L, uint32_t n); /* b.sh, b.sl: before q4x_moe, which reads them */
bool q4x_moe(Q4xForward *f, const Q4xLayer *L, uint32_t n, char err[OSMOS_ERR]);
bool q4x_ple(Q4xForward *f, const Q4xRun *r, uint32_t runs, int l, uint32_t n);
bool q4x_ple_issue(Q4xForward *f, uint32_t n); /* stream_ngram: the step's n tokens' rows begun (b.pin_rows') */

/* hip_q4x_resident.c & hip_q4x_bufs.c's, for hip_q4x_make.c */
bool q4x_alloc(Q4xForward *f, void *p, uint64_t bytes);
bool q4x_pinned(Q4xForward *f, void *p, uint64_t bytes);
uint64_t q4x_ple_row_bytes(const Q4xForward *f);
bool q4x_buffers(Q4xForward *f, char *err);
/* the pool's bytes for kv_tokens with attn_slots attention slots (the model's attention layers and a looped core's
   extra passes'), and a page's */
uint64_t q4x_kv_pool_bytes(const Q4xGeometry *g, bool has_mtp, uint32_t attn_slots, uint32_t kv_tokens);
uint64_t q4x_kv_page_bytes(const Q4xGeometry *g, bool has_mtp, uint32_t attn_slots);
uint32_t q4x_attn_slots(const Q4xForward *f);
bool q4x_kv_pool_make(Q4xForward *f, uint32_t kv_tokens, char *err);
bool q4x_experts(Q4xForward *f, uint64_t budget, bool huge_pages, char *err);
void q4x_free_table(Q4xForward *f, const Gguf *g, void **dev);
bool q4x_mtp_buffers(Q4xForward *f, char *err);
bool q4x_ple_stream(Q4xForward *f, char *err);
bool q4x_ple_conv(Q4xForward *f, char *err);
bool q4x_df_buffers(Q4xForward *f, char *err);
bool q4x_room_left(Q4xForward *f, const char *after, char *err);
bool q4x_room_left_past(Q4xForward *f, uint64_t more, const char *after, char *err);
bool q4x_seq_alloc(Q4xSeq *s, void *p, uint64_t bytes);
bool q4x_skip_model(const Q4xForward *f, const GgufTensor *t);
bool q4x_skip_overlay(const Q4xForward *f, const GgufTensor *t, const GgufTensor *skip);
bool q4x_skip_mtp(const GgufTensor *t);
bool q4x_upload(OsmosLedger *l, Q4xForward *f, const Gguf *g, const Gguf *shadow, const GgufTensor *skip, void ***dev, char *err);
bool q4x_upload_overlay(OsmosLedger *l, Q4xForward *f, const Gguf *g, const GgufTensor *skip, void ***dev, char *err);
bool q4x_upload_mtp(OsmosLedger *l, const Gguf *g, void ***dev, char *err);
bool q4x_mtp_own_rows(Q4xForward *f, Q4xSeq *s, int32_t from);
bool q4x_drain_streams(const Q4xForward *f);

static inline void q4x_clamp_kv_synced(Q4xSeq *s)
{
  if (!s || !s->f)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
}
uint64_t q4x_compute_identity(const Q4xForward *f);
bool q4x_stage_has_taps(const Q4xForward *f);
void q4x_stage_destroy_body(Q4xForward *f);
void q4x_sub_rows_begin(Q4xForward *f, uint32_t k0, Q4xBuf *saved);
void q4x_sub_end(Q4xForward *f, const Q4xBuf *saved);
bool q4x_layer_run(Q4xForward *f, const Q4xRun *r, uint32_t runs, const RecurVisit *v, uint32_t n, bool *pending,
                   char err[OSMOS_ERR]);
bool q4x_graph_stage(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, int start_l, int end_l,
                     bool pending_in, bool with_tail, bool *ran, char err[OSMOS_ERR]);
bool q4x_mgpu_plan(const Q4xForward *f, const Q4xOptions *o, uint32_t kv_pages, uint32_t layer_lo[OSMOS_MAX_GPUS],
                   uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR]);
bool q4x_mgpu_create_stages(Q4xForward *f, const Q4xOptions *o, uint32_t kv_tokens,
                            const uint32_t layer_lo[OSMOS_MAX_GPUS], const uint32_t layer_hi[OSMOS_MAX_GPUS],
                            char err[OSMOS_ERR]);
void q4x_mgpu_destroy_stages(Q4xForward *f);
const Q4xForward *q4x_mgpu_stage_for_layer(const Q4xForward *f, int l, uint32_t *idx_out);
bool q4x_mgpu_seq_create(Q4xForward *f, Q4xSeq *s, char err[OSMOS_ERR]);
void q4x_mgpu_seq_destroy(Q4xSeq *s);
bool q4x_mgpu_step(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, uint64_t pos_rows, char err[OSMOS_ERR]);
bool q4x_mgpu_step_piped(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, uint64_t pos_rows,
                         char err[OSMOS_ERR]);

/* hip_q4x_layers.c's, for hip_q4x_moe.c, hip_q4x_attn.c, hip_q4x_step.c, drafters */
const float *q4x_fv(const Q4xForward *f, const GgufTensor *t);
bool q4x_mm_takes(const Q4xForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, uint32_t xs, uint32_t ys);
bool q4x_beside(const Q4xForward *f, const GgufTensor *const *ts, const uint32_t *rows, const uint32_t *cols,
                int nt, uint32_t n);
bool q4x_to_side(Q4xForward *f);
const Q4xX16 *q4x_side(Q4xForward *f, uint32_t n, uint32_t cols, Q4xX16 *s);
bool q4x_embed_rows(const Q4xForward *f, const int32_t *tok, uint32_t n, float *out);
