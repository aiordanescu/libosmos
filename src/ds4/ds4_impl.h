#ifndef DS4_IMPL_H
#define DS4_IMPL_H

#include "osmos/gpu/bufs.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <pthread.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/kvfmt.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/membrane.h"
#include "osmos/mem/npu_moe.h"
#include "osmos/mem/pool.h"
#include "osmos/mem/hip_slots.h"
#include "osmos/mem/resident.h"
#include "osmos/mem/rowread.h"
#include "osmos/mem/rowstream.h"
#include "osmos/mem/tier.h"
#include "osmos/cpu/lane.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/npu_pack.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/engram.h"
#include "osmos/npu/npu.h"
#include "osmos/ds4/forward.h"
#include "osmos/gpu/overflow.h"
#include "osmos/model/dspark.h"
#include "osmos/ds4/recur.h"
#include "osmos/recur/recur.h"
#include "osmos/run/adapter_gpu.h"

#define FWD_MAX_FILES WEIGHTS_MAX_FILES
#define FWD_SCORE_BYTES (512ull << 20) /* the indexer's scores at most: past it a step is scored in chunks of
                                          tokens (a token's scores a row of score_stride) */
#define FWD_CKV_F32_ROWS 32768 /* a prompt's compressed rows unpacked once at most (a 128K context at
                                  ratio 4); past it the attention reads them packed */
#define FWD_MAX_BATCH MM_MAX_TOKENS                 /* a step's tokens: the matmul's */
#define FWD_MAX_SUBS FORWARD_SUBS
/* a ratio r source's pending positions a sequence: a step's and the r - 1 before them, each row's r all held */
#define FWD_PEND_ROWS(step, r) ((step) + (r) - 1)
#define FWD_MAX_STEP FORWARD_MAX_TOKENS             /* the experts' tokens: a layer's every sub-batch at once */
#define FWD_MAX_GROUPS 64                           /* a layer's wo_a groups */
#define LANE_PAIRS OPS_MAX_EXPERTS             /* a small step's pairs (the lane's): fewer than a layer's experts */
#define LANE_ROWS (LANE_PAIRS + MV_MAX_TOKENS) /* the lane's rows' buffers: an entry's rows past it read, not used */
/* a sequence's window rings at most: a layer's, and a looped core's layers' again for each pass past the first (the
   recur module's slots: osmos/recur/schedule.h) */
#define FWD_MAX_RINGS (WEIGHTS_MAX_LAYERS * RECUR_PASSES_MAX)
#define FWD_GUESS_K 6 /* max next-layer experts guessed per token (clamped to g->n_used) */
#define FWD_LOOK_MAX_TOK 15 /* max batch tokens for stall-time GPU lookahead (< attn_ds4::kSmallTok) */
#define DS4_TYPE_W4A4 0x77346134u /* sentinel type for dense weights repacked in-place to W4H32 */
/* the experts' slots at most: each distinct expert's tokens padded to whole tiles */
#define FWD_MAX_SLOTS(pairs, experts) \
  ((uint64_t)(pairs) + ((uint64_t)(pairs) < (uint64_t)(experts) ? (uint64_t)(pairs) : (uint64_t)(experts)) * (MM_TILE - 1))

#define DS4_STAGE_SLAB_MAX (64ull << 20)   /* 64 MiB/slab x 2 = 128 MiB (6-7 DS4 experts/slab, saturates PCIe DMA) */
#define DS4_STAGE_VRAM_KEEP (320ull << 20) /* preserve >= 320 MiB VRAM headroom for multi-lane Seq window rings */
#define DS4_STAGE_RAM_KEEP (16ull << 20)   /* keep at least 16 MiB free host RAM headroom for stage descriptors */

/* Double-buffered VRAM expert staging ring for discrete-GPU large-step MoE prefill (hip_ds4_stage.c):
   copies pinned-RAM experts (Tier-1 / cold Tier-2) on copy_st at ~56 GB/s PCIe DMA overlapped with compute on NULL. */
typedef struct Ds4StageRing
{
  OsmosLedger *ledger;
  uint8_t *slab[2];
  uint64_t slab_bytes;
  uint64_t max_expert_bytes;
  uint8_t *tab_h[2];
  uint8_t *tab_d[2];
  uint64_t tab_cap;
  hipStream_t copy_st;
  hipEvent_t copied[2];
  hipEvent_t used[2];
  bool armed[2];
  uint32_t cur_slot;
} Ds4StageRing;

typedef struct Ds4StageJob
{
  uint32_t q_gate, q_up, q_down;
  uint32_t D, FF;
  float clamp;
  uint64_t g_bytes, u_bytes, d_bytes;
  const float *xf, *rwp;
  void *xe16;
  float *ga, *upr, *ye;
  int32_t *ovf;
  const int32_t *gidx, *hidx;
  const uint32_t *base, *slot0;
  const int32_t *cnt;
} Ds4StageJob;

typedef enum Ds4StageLaneMode
{
  DS4_STAGE_LANE_GU = 1,
  DS4_STAGE_LANE_DN = 2,
  DS4_STAGE_LANE_FULL = 3,
} Ds4StageLaneMode;

typedef struct Ds4StageLaneJob
{
  uint32_t gate_type, up_type, down_type;
  uint32_t D, FF, picks;
  uint64_t g_bytes, u_bytes, d_bytes;
  float clamp;
  bool q8, fused, fuse_h;
  const int32_t *xin, *win;
  const float *scale, *lane_x, *lane_w;
  int8_t *xq, *hq;
  float *xqd, *hqd;
  float *ga, *upr, *hh, *ye;
} Ds4StageLaneJob;

/* exact staging capacity for MoeStage across host-routed, whole_large (Q4xExpertTiles), and whole_small */
static inline uint64_t fwd_up_bytes(uint64_t pairs, uint32_t experts, bool has_npu)
{
  const uint64_t nd = pairs < (uint64_t)experts ? pairs : (uint64_t)experts;
  const uint64_t ne = nd + pairs / MM_MAX_TOKENS + 1;
  const uint64_t slots = FWD_MAX_SLOTS(pairs, experts);
  const uint64_t host_b = ne * (3 * 8 + 5 * 4) + 2 * pairs * 4 + 2 * slots * 4 +
                          (has_npu ? ne * (3 * 8 + 6 * 4) : 0) + 18 * 16;
  const uint64_t r1 = pairs / 17 < (uint64_t)experts ? pairs / 17 : (uint64_t)experts;
  const uint64_t r2 = pairs / 33 < (uint64_t)experts ? pairs / 33 : (uint64_t)experts;
  const uint64_t te = nd + r1 + r2 + pairs / 65;
  const uint64_t tiles_b = pairs * 4 + te * (5 * 4 + 3 * 8) + 2 * slots * 4 + 3 * (uint64_t)experts * 4 + 13 * 16;
  const uint64_t small_b = nd * (4 * 4 + 3 * 8) + 6 * 16;
  const uint64_t w4_ne = pairs <= (uint64_t)experts ? pairs : (uint64_t)experts + (pairs - (uint64_t)experts) / W4A4_GROUP_CHUNK;
  const uint64_t w4_b = 2 * pairs * 4 + w4_ne * (2 * 4 + 3 * 8) + 8 * 16;
  uint64_t m = host_b > tiles_b ? host_b : tiles_b;
  if (small_b > m)
    m = small_b;
  return w4_b > m ? w4_b : m;
}

/* a sub-batch's own: all its tokens carry from one layer to the next - swapped into the Forward and its Scratch to
   run one of its layers (hip_ds4_step.c's enter and leave) */
typedef struct Sub
{
  float *h, *f_pre;
  int32_t *pos, *sel, *n_sel, *oa_cnt, *keep, *back;
  uint32_t *cand; /* the candidate blocks' bits a token (ops_cand_blocks; Forward.cand_words), or NULL */
  bool cand_on;   /* built at this step's candidate source layer: its later index sources masked by them */
  struct Pinned *pin;
  const int32_t *pos_h; /* pin->pos before compaction, pin->pos_comp after (B1: zero DMA race) */
  int64_t *rows;
  uint32_t n, n_all, n_keep;
  uint32_t oa_cnt_val; /* cached oa_cnt value on GPU for this sub-batch (0: uninitialized) */
  uint32_t xrow; /* its first row in the step's experts' input and output (Forward's xf0, moe0): a layer's */
  int32_t at;
  Seq *bs[FWD_MAX_BATCH];
  int32_t row[FWD_MAX_BATCH];
  bool want[FWD_MAX_BATCH];
} Sub;

/* the step's device buffers, each [FWD_MAX_BATCH][...] a token - but the experts' (the FFN's input xf and output
   moe, the router's, the shared and routed experts'), a layer's every sub-batch at once: [max_tokens][...] a token,
   [max_tokens * n_used][...] a pair; and mid, f_post, f_comb [n_subs][FWD_MAX_BATCH][...], a sub-batch's
   own across its layer's experts. xf, moe, mid, f_post and f_comb point at the running sub-batch's (Forward's xf0 ..
   the whole) */
typedef struct Scratch
{
  float *h, *hcp, *a_pre, *a_post, *a_comb, *f_pre, *f_post, *f_comb, *pre0;
  float *x, *qa, *q, *kv, *o, *oa, *y, *mid, *xf;
  float *logits, *rw, *vocab, *ga, *upr, *hh, *ye, *moe;
  float *sga, *sup, *shh, *sye; /* the shared expert's, beside the routed ones' [n_used][...] */
  void *up;                     /* a layer's routing tables, sent in one copy from Pinned's up */
  float *rwp;                   /* a pair's routing weight, in its row's order */
  void *x16, *xe16;             /* f16 activations: a matmul's [16][cols]; the experts' [expert][16][cols] */
  float *lat, *kvc, *scg, *ikr, *qix, *wix, *score;
  uint8_t *kv_p, *lat_p, *ikr_p; /* the step's rows packed as a sequence keeps them (kvfmt.h): keys, latents, ix keys */
  float *row_f;                  /* a kept row read back for a probe, and packed again after it */
  float *ckv_f;                  /* a prompt step's compressed rows unpacked once for its attention (hip_ds4_attn.c), up
                                    to ckv_f_rows of them */
  float *ring_f;                 /* and the window's ring (the forward's slots) */
  float *att;                   /* the attention's scores, then their denominators (the latent core borrows it) */
  float *erow_f, *ekv;
  uint8_t *erow;
  int32_t *ids, *pos, *rpos, *ridx, *sel, *n_sel, *oa_cnt;
  uint32_t *cand;  /* the running sub-batch's candidate bits (Sub's) */
  uint32_t *clist; /* a scored chunk's tokens' candidate blocks, listed (ops_cand_list: score_rows x cand_blocks) */
  uint32_t *clist_n;
  float *bmax;    /* the candidate source's blocks' highest scores (ops_cand_blocks_max: score_rows x blocks) */
  void *sel_chunk; /* optional chunked-selection scratch (ops_select_scratch; NULL unless context needs it) */
  int32_t *keep, *back; /* the decoder's tokens (hip_ds4_skip.c): kept, compacted; then each back at its row */
  float *gw;            /* the next layer's guessed experts' weights (hip_ds4_guess.c: the router's, unread) */
} Scratch;

/* host memory the GPU copies to and from on the stream (pinned: the copies are asynchronous). each is written only
   after the stream has passed the copy that read it last (the next routing event, or the step's end) */
typedef struct Pinned
{
  int32_t tok[FWD_MAX_BATCH];
  int32_t pos[FWD_MAX_BATCH];
  int32_t pos_comp[FWD_MAX_BATCH]; /* fwd_compact's compacted positions (disjoint from begin()'s async pos DMA) */
  int32_t oa_cnt[FWD_MAX_GROUPS]; /* each wo_a group's tokens: the step's */
  int32_t oa_cnt_comp[FWD_MAX_GROUPS]; /* fwd_compact's compacted oa_cnt (disjoint from begin()'s async oa_cnt DMA) */
  int32_t rpos[WEIGHTS_MAX_LAYERS][FWD_MAX_BATCH];
  int32_t keep[FWD_MAX_BATCH], back[FWD_MAX_BATCH]; /* hip_ds4_skip.c's: the kept tokens' rows, and back */
  int32_t greedy[FWD_MAX_BATCH];                    /* forward_greedy's picks */
} Pinned;

struct Forward
{
  OsmosLedger *ledger; /* borrowed (ForwardOptions'): every allocation of the forward, its sequences and drafter */
  GpuBufs bufs;        /* every GPU and pinned buffer of the forward, recorded as made (fwd_alloc, fwd_pinned) -
                          freed from the record at its destroy, the views put back first */
  const Weights *w;
  const Geometry *g;
  int n_layers;
  uint32_t max_ctx;
  uint64_t budget;       /* the expert budget built with (forward_budget: ForwardOptions' or fitted) */
  uint32_t score_stride; /* a token's indexer scores: the most rows visible at max_ctx (the smallest ratio) */
  uint32_t score_rows;   /* the tokens scored at once: the step's, at most FWD_SCORE_BYTES of scores */
  uint32_t cand_words;   /* a token's candidate bits' words, when max_ctx can pass the candidate blocks; else 0 */
  uint64_t sel_chunk_bytes; /* chunked-selection scratch bytes when context reaches the chunked threshold; else 0 */
  uint32_t ckv_f_rows;   /* b.ckv_f's rows: score_stride, at most FWD_CKV_F32_ROWS */
  const Seq *ckv_f_seq;  /* cross-layer b.ckv_f cache key (NULL: invalid) */
  int ckv_f_src;
  uint32_t ckv_f_valid;
  int clist_sub;         /* cross-layer b.clist cache key (-1: invalid) */
  uint32_t clist_c0, clist_cn;
  uint64_t identity;     /* cached forward_identity() hash (computed once at forward_create_with) */
  int32_t *ovf_host, *ovf_dev; /* mapped coherent host/device views of overflow[2] (zero D2H copy per step) */
  bool use_q8;           /* per-step cached (!f->no_int8 && q8_enabled()) */
  uint32_t slots;
  int fds[FWD_MAX_FILES];
  int dfds[FWD_MAX_FILES]; /* the same files O_DIRECT: the pool's reads, straight into host_slots */
  HostSlots *hs;           /* the membrane's memory: registered host pages an O_DIRECT read DMAs into */
  HostSlots *hs_stream;    /* the stream's */
  Membrane *mem; /* every expert's cache and a prompt's stream (membrane.h) */
  DevExperts dev_ex;       /* Tier-0 resident VRAM slabs for hottest routed experts on discrete GPUs */
  Ds4StageRing stage_ring; /* Double-buffered VRAM staging ring for discrete-GPU prefill experts */
  const void **vram_tab;   /* [n_layers][3][n_experts] host table of Tier-0 VRAM part pointers (NULL if non-VRAM) */
  Resident *res;            /* the layers' tensors and a share of the experts, in GPU memory (resident.h) */
  HipSlots *gpu_slots;      /* res's memory (hip_slots.h): made before it, destroyed after */
  uint32_t n_expert_units;  /* the pool's units: layer * n_experts + expert */
  uint64_t *picks;          /* each unit's picks by the router so far (forward_picks) */
  uint32_t keep;            /* the experts a layer kept (forward_keep), 0: none pruned */
  bool *live;               /* keep's live units (the membrane's: outlives it), or NULL: every unit */
  bool whole, whole_checked; /* every live expert permanently in memory: GPU-side routing (zero host syncs) */
  const void **exp_tab;     /* [n_layers][3][n_experts] device pointers (NULL for pruned experts), made once whole */
  uint32_t *picks_d;        /* [n_layers][n_experts] GPU pick counters when whole */
  uint32_t *picks_tmp;      /* host scratch for forward_picks(f) D2H copy (pre-allocated in fwd_whole_init) */
  uint64_t *picks_all;      /* host merge buffer for forward_picks(f) when whole */
  hipStream_t s2;           /* non-blocking side stream: shared expert overlapped with routed experts on decode */
  hipEvent_t e_sh_in, e_sh_out;
  PoolUnit *units;          /* each expert unit's file ranges (the CPU lane's parts) */
  const uint8_t **tdev;     /* a tensor's device pointer (index: weights_tensor_index), resident ones only */
  uint32_t *ttype;          /* its type as the GPU reads it when not the file's (QUANT_Q5_KR: repacked), else 0 */
  const void **oa_tab;      /* each layer's wo_a groups for mm_group: [layer][o_groups], on the device */
  uint32_t *oa_xoff, *oa_yoff; /* group k: x at k * its 4,096 (of a token's attention), y at k * o_lora */
  int eg_fd;
  Rowread *eg_read; /* Engram's rows, read many at once */
  uint64_t *eg_off; /* a step's rows' places in the Engram file: [sub-batch][Engram layer][token][col] */
  uint64_t eg_at[FWD_MAX_SUBS][WEIGHTS_MAX_LAYERS];  /* where each sub-batch's nth Engram layer's rows start (rows) */
  uint32_t eg_cnt[FWD_MAX_SUBS][WEIGHTS_MAX_LAYERS]; /* how many rows (s->n * cols) in each (k, nth) Engram job */
  uint32_t eg_n_jobs, eg_issued, eg_done;            /* split rowstream_issue progress across (nth, k) jobs */
  uint64_t eg_rb;                                    /* bytes per Engram row for current step */
  RowStream eg_rs;                                   /* the step's rows read under the GPU's work (osmos/mem/rowstream.h) */
  Engram *hash;
  float *eg_gate[WEIGHTS_MAX_LAYERS]; /* each Engram layer's gate, F32 q k on the device (ops_engram_gate) */
  uint16_t *guess_router[WEIGHTS_MAX_LAYERS]; /* an F32 router's BF16 copy for the guess alone (hip_ds4_guess.c), or NULL */
  bool no_guess;                              /* ForwardOptions': nothing guessed, no router copy made */
  float *freqs_win, *freqs_comp;
  Scratch b;
  /* DS4_PROFILE=2: a step's parts each timed to a device sync (the lane's and the GPU's work both), summed by the
     step's kind (0: a small step - a decode or a verify; 1: a prompt's) - printed at destroy */
  struct
  {
    bool on;
    int kind;
    uint64_t steps[2], tokens[2];
    double s[2][8], step_s[2];
  } pf;
  AttnCore *latent[OPS_MAX_RATIO + 1]; /* [0] window-only, [r] paged compressed KV (page_size = KV_PAGE_TOKENS / r) */
  KvPool *kv_pool;                     /* shared physical page pool for compressed KV & indexer keys */
  uint32_t kv_pages;
  uint64_t kv_bytes;
  bool kv_full;
  uint8_t *ckv_pool[WEIGHTS_MAX_LAYERS]; /* KV sources: kv_pages * (KV_PAGE_TOKENS / r) * KV_FP4_E4M3 row bytes */
  uint8_t *ik_pool[WEIGHTS_MAX_LAYERS];  /* KV+IX sources: kv_pages * (KV_PAGE_TOKENS / r) * KV_FP4_POW2 row bytes */
  OverflowFlag ovf; /* b.overflow's reset (osmos/gpu/overflow.h): owed when one failed */
  float *xf0, *moe0, *mid0, *f_post0, *f_comb0; /* Scratch's xf .. f_comb whole (the sub-batches' views of them) */
  /* the experts' routing, a layer's every sub-batch at once: pinned, the picks [token][slot] and the tables
     (hip_ds4_ffn.c's carve, one copy to Scratch's up); on the host, the pairs' by-expert order and places */
  int32_t *r_ids;         /* mapped and coherent: the router writes the picks here (r_ids_dev) - no copy kernel */
  int32_t *r_guess;       /* mapped and coherent: the next layer's guessed experts, [token][FWD_GUESS_K] */
  int32_t *r_ids_dev, *r_guess_dev;
  /* deterministic stall-time GPU lookahead (hip_ds4_guess.c): allocated only on streamed models (<100% resident) */
  bool look_on; /* stall-time GPU lookahead active (partial-FFN + read-only layer l+1 attention) */
  float *look_mid, *look_f_pre, *look_f_post, *look_f_comb, *look_xf;
  int32_t *look_ovf, *r_guess_look, *r_guess_look_dev;
  hipEvent_t look_ev;
  bool look_in_pool[OPS_MAX_EXPERTS]; /* deterministic pre-hold m->pool residency snapshot for current layer */
  uint64_t ram_kept;       /* the system's RAM a build leaves free: ForwardOptions' fill, else FIT_RAM_FREE */
  uint64_t up_cap;         /* b.up and r_up capacity in bytes (fwd_up_bytes) */
  uint64_t x16_bytes;      /* b.x16 capacity in bytes (for fused whole-step f16 reuse across shared + routed MoE) */
  uint64_t xe16_bytes;     /* b.xe16 capacity in bytes */
  uint8_t *r_up;
  uint32_t *m_by, *m_row, *m_base, *m_slot0; /* a layer's routing (moe_route): sorted rows' pairs, pairs' rows, runs */
  int32_t *m_gidx, *m_hidx;                  /* its slots' tokens and rows (FWD_MAX_SLOTS), then carved */
  /* the lane's (ForwardOptions' lane): on, its CPU threads (0: every expert on the GPU, in the order the CPU
     would sum it), and a small step's tables - pinned, [gate, up, down][pair] pointers then each token's pairs in
     ascending expert id */
  /* the NPU beside the GPU (npu.h; forward_npu): a prompt step's statically assigned experts' gate, up and down
     (npu_owns_expert(e, E, share)), full 128-token parts written in place and partial (< 128) tails staged safely
     through npu_tail_c0/c1 + npu_copy_tail — 100% split-invariant and batch-invariant */
  Npu *npu;
  float npu_share;         /* the share of a layer's experts statically assigned to the NPU */
  uint32_t npu_max;        /* per-chunk A buffer capacity (parts) */
  uint32_t npu_cap;        /* max total parts per layer (host descriptor capacity) */
  uint32_t npu_pack0;      /* parts packed in chunk 0 by fwd_npu_pack */
  int32_t *npu_tok;        /* mapped and coherent: chunk's token rows ([npu_max][NPU_TOKENS]) */
  uint32_t *npu_row;       /* host [npu_cap]: part p's first row in ga / upr / ye */
  uint32_t *npu_valid;     /* host [npu_cap]: part p's valid token count in [1, NPU_TOKENS] */
  uint32_t *npu_s0;        /* host [npu_cap]: part p's first slot in gidx (for overflow chunk packing) */
  const int32_t *npu_gidx; /* borrowed from r_up during fwd_moe for overflow chunk packing */
  const void **npu_wg, **npu_wu; /* host [npu_cap]: part p's weights: gate (or down) and up */
  NpuMoeTail npu_tail;     /* shared tail staging buffers and per-part output pointers */
  hipEvent_t npu_packed;         /* the layer's parts packed: the NPU may read them */
  hipEvent_t npu_gpu_done;       /* stream past the GPU's own rows (tracks gpu_outlasted) */
  uint64_t npu_gpu_outlasted;    /* count of NPU calls where the GPU work outlasted the NPU */
  uint64_t ahead_limit; /* ForwardOptions': the membrane's bound on reads ahead in flight */
  uint32_t logit_rows;  /* ForwardOptions': a step's last rows whose logits are kept (0: every row) */
  uint32_t lane_pairs, lane_rows; /* small-step lane buffer capacities */
  bool lane;
  bool reading; /* forward_reading: a prompt's read - its steps the large steps' math whatever their size */
  int lane_threads;
  bool no_int8; /* the experts' int8 decode off (ForwardOptions'; the lane's CPU half its own: lane_q8_types) */
  bool int4, int4_dense, w4a4_experts;
  OsmosDenseQuant dq_mode;
  const OsmosCalib *dq_calib; /* borrowed only during fwd_dense */
  uint64_t calib_id;
  bool has_calib;
  GpuDqStats dq_stats;
  W4a4Experts w4_ex;
  uint8_t *w4_x_q, *w4_s2_q, *w4_moe_q;
  float *w4_x_sx, *w4_s2_sx, *w4_moe_sx;
  bool draft_depth; /* DSpark margin-calibrated cost-table depth gating (ForwardOptions' no_draft_depth off) */
  uint8_t *lane_up;
  void *lane_dev; /* lane_up's device address (mapped: the kernels read the tables where the host wrote them) */
  float *lane_x, *lane_w; /* a small step's rows' FFN inputs and weights, gathered by expert */
  int8_t *lane_q;         /* the rows' activations to int8 (q8_round), and their blocks' scales (down's input) */
  float *lane_qd;
  int8_t *lane_xq;        /* the step's tokens' FFN inputs to int8, a row a token - once, however many experts it
                             picked; gate and up read a row's by its token (xin) - and their scales */
  float *lane_xqd;
  /* the lane's CPU half (hip_ds4_cpu_lane.c; lane_threads > 0): the experts of a small step that are not in GPU memory
     computed by a pool of threads from the model's files mapped read-only, their rows handed back in host memory the
     GPU maps, cpu_seq posted with cpu_value when they are there (the stream waits on it) */
  CpuLane *cpu;
  CpuLaneExpert cpu_e[LANE_PAIRS]; /* the job's experts (the pool reads them till it posts) */
  const uint8_t *map[FWD_MAX_FILES];
  uint64_t map_len[FWD_MAX_FILES];
  float *cpu_xf, *cpu_rw;  /* pinned: a small step's FFN inputs and routing weights, copied with its picks */
  float *cpu_x, *cpu_w;    /* the job's rows (the lane's: by expert) and their weights */
  float *cpu_y, *cpu_y_dev;          /* host memory the GPU maps: the job's rows out, the lane's rows */
  uint32_t *cpu_seq, *cpu_seq_dev;   /* and the job's posted value */
  uint32_t cpu_value;
  uint64_t *on_cpu;        /* a unit's last visit computed on the CPU (the visit it is picked in: this one) */
  uint64_t cpu_picks;      /* the routed picks the CPU has computed */
  uint8_t *stage; /* pinned: the Engram rows, [sub-batch][Engram layer][token]: a sub-batch's copy may still be
                     queued when the next one's rows are read (a layer's sub-batches run to its experts unwaited) */
  uint32_t eg_layers;      /* Engram layers in [0, n_layers) (0: no Engram buffers, rows, or reader threads) */
  uint32_t eg_hash_layers; /* Engram layers in f->hash (stride of rows[] per token when eg_layers > 0) */
  /* DSpark's taps (fwd_taps_on, the drafter's): the streams' mean entering each target layer, [row][tap][D], for the
     layer's last FWD_MAX_BATCH rows of the step, whichever sub-batches hold them (a sequence's last ones: the
     drafter's ring holds 128); their positions and sequences. NULL: none taken. tapped: the target layers the drafter
     gave; tap_rows: the layer's rows, every sub-batch's (the cut's) */
  void *argmax_part; /* forward_greedy's slices' bests (ops_argmax_scratch of a step's rows) */
  float *taps;
  int n_tap, tap_of[WEIGHTS_MAX_LAYERS];
  struct Drafter *drafter; /* ForwardOptions' drafter: the forward's own, destroyed first in forward_destroy */
  bool tapped[WEIGHTS_MAX_LAYERS];
  uint32_t tap_n, tap_rows;
  int32_t tap_pos[FWD_MAX_BATCH];
  Seq *tap_bs[FWD_MAX_BATCH];
  uint32_t cur;   /* the running sub-batch (enter's) */
  Pinned *pin;
  const int32_t *pos_h; /* current sub-batch's host positions (pin->pos or pin->pos_comp) */
  hipEvent_t routed;                /* the router's picks are on the host */
  hipEvent_t passed;                /* fwd_wait's: the stream past the work queued so far */
  uint32_t step_n;                  /* the step's tokens (forward_batch's n): a wait's spin or sleep (hip_ds4_wait.c) */
  Sub sub[FWD_MAX_SUBS];            /* the step's sub-batches; the Forward's own fields the one running */
  uint32_t n_subs, max_tokens;      /* the most sub-batches a step takes (ForwardOptions' max_tokens), and its tokens */
  uint32_t step;                    /* a sub-batch's most tokens: FWD_MAX_BATCH, or max_tokens (to 16s) below it - every
                                       per-token device buffer's rows */
  uint32_t n_sub;
  bool xf_x16; /* the layer's FFN input's x16 in b.x16 (layer_in's mix wrote it: a one-sub-batch step) */
  bool xf_q8;  /* and its int8 in lane_xq / lane_xqd (the same launch: the lane's q8_round of it skipped) */
  bool hcp_next; /* the next layer's attention hc_dot partial in b.hcp (layer_out's ops_hc_post_dot wrote it) */
  int64_t *rows;  /* each token's Engram rows, every Engram layer's: [token][layer][col] */
  uint32_t n;
  Seq **bs;                      /* pointer view into current Sub's bs[] (zero enter/leave memcpy) */
  int32_t at;                    /* the step's first position (the probes' index) */
  int dec;                       /* the decoder's first layer: its KV the only one past it (-1: none) */
  uint32_t reach;                /* how far back the decoder past dec reads: (layers past dec) (window - 1) + 1 */
  uint32_t n_all, n_keep;        /* the step's tokens before the decoder's compaction, and those it keeps */
  int32_t *row;                  /* pointer view into current Sub's row[] */
  bool *want;                    /* pointer view into current Sub's want[] */
  uint32_t vocab_rows;           /* the last step's logits rows (its head's; 0 when it ran none) */
  /* host, [max_tokens]: a batch row's slot in b.vocab, or -1 - the rows its head computed, not a step's last
     vocab_rows (osmos/gpu/kept.h) */
  int32_t *slot;
  OsmosProbe probe;
  void *probe_arg;
  ds4_tap_fn tap;
  void *tap_arg;
  /* the visits (hip_ds4_recur.c): a layer's once, or with a looped adapter its core's T times (the recur module's
     schedule). next: the layer the next visit runs (n_layers past the last), ring: this visit's window ring (its
     slot), visit: the module's (NULL: the stock layer). recur NULL: none, every visit the stock forward's */
  int n_visits, n_rings, next, ring;
  const RecurVisit *visit;
  Recur *recur;
  OsmosAdapterGpu ad;
  /* Multi-GPU pipeline layer split (single-GPU: root=self, is_primary=is_last=true, layer_lo=0, layer_hi=n_layers,
     n_stages=1, stages[0]=self) */
  struct Forward *root;
  int device_id;
  int layer_lo, layer_hi;
  bool is_primary, is_last;
  uint32_t n_stages;
  struct Forward *stages[OSMOS_MAX_GPUS];
  OsmosLedger *stage_ledger; /* owned by secondary stages; NULL on primary */
  float *h_bounce_h, *h_bounce_fpre, *h_bounce_taps;
  uint32_t bounce_rows;
  hipEvent_t bounce_ev[2];
};

struct Seq
{
  Forward *f;
  struct Seq *root_seq;                  /* primary Seq (self on primary; owning Seq on secondary stages) */
  struct Seq *stage_seq[OSMOS_MAX_GPUS]; /* stage_seq[0] = self; secondary GPU stages' sequence state */
  uint32_t kv_synced;                    /* pages synced to this secondary stage's kv.d_pages */
  GpuBufs bufs;  /* its GPU buffers, recorded as made (its forward's ledger's) */
  KvSeqPages kv; /* logical-to-physical page map into f->kv_pool (compressed KV & indexer keys) */
  int32_t pos;
  int32_t prompt_end; /* seq_prompt's end (0: none) */
  int32_t staged;     /* its tokens placed so far in the step being placed */
  int32_t dec_from;   /* the first position whose decoder state is kept: every one from it to pos */
  int32_t last[ENGRAM_MAX_NGRAM + SEQ_MAX_BACK]; /* last[0] the newest: the n-gram's, and seq_rollback's depth */
  int n_last;
  /* the furthest position its steps wrote (one past it): hi - pos the positions a rollback left behind, still in the
     window's ring and the compressors' pending rows - seq_rollback's depth since then, so rollbacks back to back count
     whole */
  int32_t hi;
  bool broken; /* a step that failed once placed: last[] its tokens, pos not - refused until reset or loaded */
  uint8_t *ring[FWD_MAX_RINGS]; /* KV_FP8 rows (kvfmt.h): a layer's, then the loop's passes' (Forward's n_rings) */
  float *pend_kvc[WEIGHTS_MAX_LAYERS], *pend_sc[WEIGHTS_MAX_LAYERS];
  uint8_t *dring; /* a drafter's rings, [block][window] KV_FP8 rows - made with the sequence */
  int32_t dlo, dhi; /* contiguous seeded range [dlo, dhi) in dring (dseeded true iff covers [max(0, pos-W), pos)) */
  bool dseeded;   /* dring holds this sequence's full window context */
};

static inline bool fwd_mm_takes(uint32_t type, uint32_t rows, uint32_t cols)
{
  return mm_known(type) && mm_fits(type, rows, cols);
}

/* a small step's routed experts the lane's (int8, the matvec's order): a step of `picks` under n_experts, the lane
   set, and not a prompt's read - which takes the large steps' (mm's) math at any size, so a prompt's bits are its
   own however it is split and wherever its read began */
static inline bool fwd_small(const Forward *f, uint32_t picks)
{
  return f->lane && !f->reading && picks < (uint32_t)f->g->n_experts;
}

static inline bool fwd_vram_ready(const Forward *f, uint32_t unit, const void *ex[POOL_PARTS])
{
  if (!f->vram_tab)
    return false;
  const uint32_t E = (uint32_t)f->g->n_experts, l = unit / E, e = unit % E;
  const size_t base = (size_t)l * 3u * E + e;
  if (!f->vram_tab[base])
    return false;
  if (ex)
    ex[0] = f->vram_tab[base], ex[1] = f->vram_tab[base + E], ex[2] = f->vram_tab[base + 2u * E];
  return true;
}

/* a resident tensor's bytes as the GPU reads them (its copy in the resident set) */
static inline const uint8_t *fwd_dev(const Forward *f, const GgufTensor *t)
{
  return f->tdev[weights_tensor_index(f->w, t)];
}

static inline const float *fwd_f32(const Forward *f, const GgufTensor *t)
{
  return (const float *)fwd_dev(f, t);
}

/* the type the kernels read a resident tensor as (the file's, or QUANT_Q5_KR once repacked), and its bytes so */
static inline uint32_t fwd_type(const Forward *f, const GgufTensor *t)
{
  const uint32_t k = f->ttype[weights_tensor_index(f->w, t)];
  return k ? k : t->type;
}

static inline uint64_t fwd_bytes(const Forward *f, const GgufTensor *t)
{
  const uint32_t ty = fwd_type(f, t);
  if (ty == DS4_TYPE_W4A4)
    return w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  if (ty == QUANT_Q5_KR && t->type == QUANT_Q5_K)
    return t->bytes / QUANT_Q5_K_BYTES * QUANT_Q5_KR_BYTES_A_BLOCK;
  if (ty != t->type)
    return gpu_tensor_bytes_dq(t, ty);
  return t->bytes;
}

void fwd_probe(const Forward *f, const char *step, int layer, int index, void *dev, uint64_t n, bool ints);
bool fwd_put(void *dev, const void *host, uint64_t bytes);
bool fwd_put_async(void *dev, const void *pinned, uint64_t bytes);
bool fwd_copy(void *dst, const void *src, uint64_t bytes); /* device to device, on the stream */
/* *(void **)dev = zeroed device memory, recorded in b (its owner's: the forward's, a sequence's, the drafter's - b's
   ledger the forward's), freed from it at the owner's destroy; fwd_pinned / fwd_mapped pinned host memory alike */
bool fwd_alloc(GpuBufs *b, void *dev, uint64_t bytes);
bool fwd_pinned(GpuBufs *b, void *host, uint64_t bytes);
bool fwd_mapped(GpuBufs *b, void *host, uint64_t bytes);
bool fwd_wait(Forward *f, hipEvent_t ev); /* the GPU past `ev`: spun on in a decode-sized step, slept on in a prompt's */
bool fwd_settle(Forward *f);              /* the GPU past everything queued (fwd_wait on `passed`) */
bool fwd_settle_spin(Forward *f);         /* short-wait spin settle (drafter rounds after large prompt steps) */
/* the taps at target layers `at` taken from the next step on (a drafter's): false if none, or they cannot be held,
   or taps are on already at other layers */
/* the taps planned (the target layers at[]: f->tapped, tap_of, n_tap), before the step's buffers are made (taps' with
   them) - ForwardOptions' drafter's */
void fwd_taps_plan(Forward *f, const bool *at);
/* hip_ds4_lane.c, hip_ds4_npu.c, hip_ds4_draft.c: what forward_create_with makes last (ForwardOptions' lane, npu, drafter) */
bool fwd_lane_make(Forward *f, int cpu_threads, const int *cpu_cores, char *err);
bool fwd_lane_make_stage(Forward *f, char *err);
/* whether layer l's routed experts take the int8 path: with the lane's CPU half, the types both sides decode
   (lane_q8_types: the CPU's bits the GPU's); without it, every type the GPU's lane takes (q8_takes), unless OSMOS_Q8 0 */
bool fwd_lane_q8(const Forward *f, int l);
bool fwd_npu_make(Forward *f, const char *dir, float share, char *err);
/* the drafter's plan, read before the forward's GPU memory (its index, its target layers checked: at[]), and the
   drafter made from it at the forward's end (ix its from then on); destroyed with the forward */
/* hip_ds4_recur.c: the forward on the recur module (DESIGN.md, "the recur module"). fwd_recur_make: o's adapter read,
   checked against the forward and kept on the GPU (F32) - before the experts, which take what is left; at T = 1 the
   adapter checked, then dropped: nothing made, every visit the stock forward's. fwd_visit: visit v's layer and pass
   (and Forward's next, ring and visit for it). fwd_recur_in, fwd_recur_out: the running sub-batch's streams before a
   visit's layer_in (the entry, LoopCD-Hidden) and after its layer_out (the anchor, LoopCD's reference). fwd_lora: y +=
   the visit's site's delta, nothing without one */
bool fwd_recur_make(Forward *f, const RecurOptions *o, char *err);
void fwd_recur_destroy(Forward *f);
int fwd_visit(Forward *f, int v, int *pass);
bool fwd_recur_edge(const Forward *f); /* the streams change between this visit's end and the next's start */
bool fwd_recur_in(Forward *f, char *err);
bool fwd_recur_out(Forward *f, char *err);
bool fwd_lora_on(const Forward *f, Ds4Site site);
bool fwd_lora_at(Forward *f, Ds4Site site, const float *x, uint32_t xs, const void *x16, uint32_t n, float *y,
                 uint32_t ys, void *stream);
bool fwd_lora(Forward *f, Ds4Site site, const float *x, uint32_t xs, const void *x16, uint32_t n, float *y, uint32_t ys);
uint64_t fwd_recur_identity(const Forward *f, uint64_t h);
bool fwd_drafter_plan(const Forward *f, const char *dir, DsparkIndex **ix, bool *at, char *err);
struct Drafter *fwd_drafter_make(Forward *f, DsparkIndex *ix, char *err);
void fwd_drafter_destroy(struct Drafter *d);
uint64_t fwd_drafter_bytes(const struct Drafter *d); /* what it holds (its buffers, its resident weights): 0 for none */

bool fwd_attention(Forward *f, int l, char *err);
/* a weight's product over n tokens (token t's x at x + t * xs, its y at y + t * ys; n up to FWD_MAX_STEP): mm for
   the quantized types (MM_MAX_TOKENS a launch), the matvec for F32 and BF16 - a row the same sums either way */
bool fwd_mat(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t xs,
             uint32_t n, float *y, uint32_t ys);
bool fwd_mat2(Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
              const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
              const float *x, uint32_t xs, uint32_t n, bool ready);
bool fwd_mat2_on(Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
                 const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
                 const float *x, uint32_t xs, uint32_t n, bool ready, void *stream);
bool fwd_mat_ready(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready);
bool fwd_mat_ready_on(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                      uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready, void *stream);
/* hip_ds4_state.c: identity hash computed once at forward_create_with */
uint64_t fwd_compute_identity(const Forward *f);
void fwd_decoder(Forward *f);
void fwd_plan(Forward *f);
bool fwd_compact(Forward *f, char *err);
bool fwd_head(Forward *f, bool compact_head, char *err);
bool fwd_moe(Forward *f, int l, char *err);
bool ds4_stage_ring_create(Ds4StageRing *r, OsmosLedger *ledger, const PoolUnit *units, uint32_t layer_lo,
                           uint32_t layer_hi, uint32_t E, uint32_t max_entries_hint, char err[OSMOS_ERR]);
void ds4_stage_ring_destroy(Ds4StageRing *r);
bool ds4_stage_ring_run(Ds4StageRing *r, const Ds4StageJob *job, const uint32_t *exp_idx, const void *const *wg,
                        const void *const *wu, const void *const *wd, uint32_t n_exp, bool stage_h2d,
                        uint32_t *cur_slot, char err[OSMOS_ERR]);
bool ds4_stage_ring_lane(Ds4StageRing *r, const Ds4StageLaneJob *job, Ds4StageLaneMode mode, const void *const *wg,
                         const void *const *wu, const void *const *wd, const int32_t *cnt, const int32_t *xrow,
                         uint32_t n_ent, char err[OSMOS_ERR]);
/* hip_ds4_guess.c: a small step's next-layer experts guessed from this layer's FFN input - the guess queued before the
   routing event (its copy beside the picks'), its streamed experts wanted after it, the picks scored against it */
bool fwd_guess_queue(Forward *f, int l);
bool fwd_prompt_ahead(const Forward *f, int l); /* a prompt's step: its read ahead the guess's union */
void fwd_guess_want(Forward *f, int l);
void fwd_guess_want_from(Forward *f, int l, const int32_t *r_guess, uint32_t k_max);
void fwd_lookahead_make(Forward *f, bool streamed);
bool fwd_lookahead_ready(const Forward *f, int l, uint32_t picks, uint64_t cold_bytes);
bool fwd_lookahead_queue(Forward *f, int l, uint32_t picks, const int32_t *look_order_dev);
/* hip_ds4_lane.c: a small step's routed experts in the matvec's order (the lane's), into b->moe (the shared one added) */
bool fwd_lane_experts(Forward *f, int l, const int32_t *ids, uint32_t picks, bool lookahead, char *err);
/* hip_ds4_cpu_lane.c: the CPU half's pool, maps and buffers (the lane's CPU half), their end; whether a small step's unit goes to
   the CPU (not in GPU memory: neither resident nor read into the pool); a unit's parts in the mapped files */
bool fwd_cpu_create(Forward *f, int threads, const int *cores, char *err);
void fwd_cpu_destroy(Forward *f);
/* the NPU's (hip_ds4_npu.c) */
void fwd_npu_destroy(Forward *f);
uint32_t fwd_npu_layer(const Forward *f, int l, uint32_t pairs);
uint32_t fwd_npu_pick(const Forward *f, const uint32_t *expert, const int32_t *cnt, uint32_t nd, uint32_t *nq);
bool fwd_npu_pack(Forward *f, NpuKind kind, uint32_t parts, const uint32_t *nq, const int32_t *cnt, uint32_t nd,
                  const uint32_t *base, const uint32_t *slot0, const int32_t *gidx, const void *const *w0,
                  const void *const *w1);
bool fwd_npu_run(Forward *f, NpuKind kind, int l, uint32_t parts, char *err);
bool fwd_cpu_takes(const Forward *f, uint32_t unit, uint32_t picks);
bool fwd_cpu_parts(const Forward *f, uint32_t unit, const void *part[POOL_PARTS]);
/* the layer's CPU experts (cpu_e, cpu_unit: nc of them, their rows among the step's picks rows by expert, row r's
   token tok[r] and pair pair[r]) given to the pool, cpu_value its post */
bool fwd_cpu_submit(Forward *f, int l, uint32_t picks, uint32_t nc, const int32_t *tok, const int32_t *pair,
                    char *err);


/* hip_ds4_make.c / hip_ds4_mgpu.c: per-stage buffer init/teardown and multi-GPU pipeline split */
bool fwd_stage_init_bufs(Forward *f, bool has_npu, uint32_t kv_tokens, char *err);
void fwd_stage_destroy_body(Forward *f);
bool ds4_mgpu_plan(const Weights *w, int n_layers, const ForwardOptions *o, uint32_t kv_pages,
                   uint32_t layer_lo[OSMOS_MAX_GPUS], uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR]);
bool ds4_mgpu_create_stages(Forward *f, const ForwardOptions *o, uint32_t kv_tokens,
                            const uint32_t layer_lo[OSMOS_MAX_GPUS], const uint32_t layer_hi[OSMOS_MAX_GPUS],
                            char err[OSMOS_ERR]);
void ds4_mgpu_destroy_stages(Forward *f);
bool ds4_mgpu_drain_all(const Forward *f);
const Forward *ds4_mgpu_stage_for_layer(const Forward *f, int l, uint32_t *idx_out);
bool ds4_mgpu_seq_create(Forward *f, Seq *s, char err[OSMOS_ERR]);
void ds4_mgpu_seq_destroy(Seq *s);
bool ds4_mgpu_handoff_to(Forward *root, uint32_t prev_d, uint32_t cur_d, char err[OSMOS_ERR]);
bool ds4_mgpu_handoff_back(Forward *root, uint32_t last_d, char err[OSMOS_ERR]);

/* hip_ds4_engram.c: Engram shard validation, gate folding, async row prefetch, and per-layer gating */
int fwd_engram_fd(const Forward *f, const Weights *w);
uint32_t fwd_engram_layers(const Weights *w, int n_layers);
uint64_t fwd_engram_row_bytes(const Weights *w, int n_layers);
bool fwd_gates(Forward *f, const Weights *w, char *err);
bool fwd_engram_issue(Forward *f, char *err);
bool fwd_engram(Forward *f, int l, int nth, char *err);
/* hip_ds4_seq.c: sequence lifecycle reset and tap-scrub helpers shared with hip_ds4_state.c */
void fwd_seq_reset(Seq *s);
void fwd_scrub_taps(Forward *f, const Seq *s, int32_t from_pos);
/* hip_ds4_resident.c's, for hip_ds4_make.c and hip_ds4_draft_make.c: VRAM resident slots + dense/experts setup */
Slots fwd_vram_slots(OsmosLedger *ledger);
bool fwd_vram_upload(void *dev, const void *host, uint64_t bytes, void *ctx);
bool fwd_dense(Forward *f, char *err);
bool fwd_experts(Forward *f, uint64_t budget, const uint64_t *picks, uint32_t keep, bool huge_pages, char *err);
bool fwd_whole_init(Forward *f, char *err); /* lazy setup after membrane_warm: builds GPU expert table + side stream if whole */

static inline void ds4_clamp_kv_synced(Seq *s)
{
  if (!s || !s->f)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
}
/* keep (hip_ds4_keep.c; engine.h's contract): forward.h's checks before a build; a build's live experts, then their
   routers masked once the resident set holds the biases */
bool fwd_keep_check(const Weights *w, uint32_t keep, const uint64_t *picks, char *err);
bool fwd_keep(Forward *f, uint32_t keep, const uint64_t *picks, char *err);
bool fwd_keep_routers(Forward *f, char *err);
uint64_t fwd_guess_router_bytes(const Forward *f);
bool fwd_guess_routers(Forward *f, const Weights *w, char *err);
bool fwd_oa_tables(Forward *f, char *err);
/* DS4_PROFILE: the part just queued, to a device sync, into its sum (its kind's) */
#include "osmos/gpu/step_common.h"
static inline bool fwd_part(Forward *f, int k, double *t)
{
  if (!f->pf.on)
    return true;
  const bool ok = hipDeviceSynchronize() == hipSuccess;
  const double now = osmos_now_s();
  f->pf.s[f->pf.kind][k] += now - *t, *t = now;
  return ok;
}

#endif
