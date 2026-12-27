/* the hy4 forward's and sequence's insides (hip_hy4_make.c: lifecycle; hip_hy4_bufs.c: phase-aliased scratch & KV
   pool; hip_hy4_resident.c: weights/experts; hip_hy4_mat.c: dense/joint/head GEMMs; hip_hy4_layer.c: layer blocks;
   hip_hy4_moe.c: latent MoE; hip_hy4_step.c: step & kept; hip_hy4_seq.c / hip_hy4_state.c: sequence & state/marks;
   hip_hy4_draft_make.c / hip_hy4_draft.c: DFly2 drafter) */
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/joint.h"
#include "osmos/gpu/mat_dispatch.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/step_common.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/hy4/forward.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/mem/rowread.h"
#include "osmos/mem/rowstream.h"
#include "osmos/model/engram.h"
#include "osmos/model/moe_route.h"
#include "osmos/model/qtype.h"
#include "osmos/run/adapter_gpu.h"
#include "osmos/run/gpu.h"

#define F sizeof(float)
#define HY4_ROW_THREADS 64 /* Engram SSD readers (rowread threads) */
#define HY4_MAX_HEADS 128
#define HY4_STATE_HISTORY 2
#define HY4_TOK_RING 16 /* power-of-2 ring holding >= HY4_STATE_HISTORY + HY4_MAX_BACK tokens */
#define HY4_TOK_MASK (HY4_TOK_RING - 1u)
#define HY4_SCORE_ROWS 256
#define HY4_ATTN_CHUNK 2048u     /* max tokens per attention sub-chunk (bounds H=64 MLA scratch <= ~500 MiB at 4K steps) */
#define HY4_DFLY_KEEP (HY4_MAX_BACK + 1)
#define HY4_PIPE_MIN_TOK 4097u   /* min tokens for Tier-1 RAM 2-GPU pipelining (<=4K runs 1x DMA; >4K pipelines in 4K VRAM) */
#define HY4_PIPE_CHUNK_CAP 4096u /* max per-chunk GPU scratch tokens on 2-GPU forwards (8K+ steps run in 4K VRAM) */
#define HY4_PIPE_MAX_CHUNKS 8u   /* max causal micro-batches in one hy4_mgpu_step_piped call */

typedef struct Hy4RamBatch
{
  uint64_t lo, hi; /* contiguous [lo, hi) byte range inside f->ex.slots for one bulk H2D DMA staging pass */
  uint32_t n_exp;  /* exact count of distinct experts contained in [lo, hi) (upper bound per tile-run bucket) */
} Hy4RamBatch;

struct Hy4Forward
{
  OsmosLedger *ledger;
  const Hy4Weights *w;
  int device_id;
  int layer_lo, layer_hi; /* [layer_lo, layer_hi) owned by this stage (0..n_layers on single GPU) */
  bool is_primary;        /* stage 0: embed, output/head8, logits, kept, kv_pool, Engram RowStream */
  bool is_last;           /* stage n_stages-1: out_hc/output_norm + DFly2/DFly2.1 drafter */
  bool want_dfly;         /* true when DFly2/DFly2.1 is requested (is_last also keeps embed + output/head8) */
  uint32_t n_stages;      /* 1 on single GPU, 2..OSMOS_MAX_GPUS on root */
  struct Hy4Forward *stages[OSMOS_MAX_GPUS];
  struct Hy4Forward *root;
  OsmosLedger *stage_ledger; /* owned by secondary stages d >= 1 (shares primary's RAM pool) */
  uint32_t n_moe_slots;      /* MoE layers owned by this stage */
  uint32_t moe_slot0;        /* global MoE index of this stage's local slot 0 */
  uint64_t stage_moe_bytes;  /* raw routed expert bytes owned by this stage */
  float *h_bounce_h;         /* root portable pinned [max_tokens * hc * D] inter-stage activation bounce */
  float *h_bounce_xn;        /* root portable pinned [logit_rows * D] stage-last -> primary kept hidden bounce */
  struct Hy4PipeWorker *pipe; /* persistent stage-1 worker thread for 2-GPU pipelined prefill */
  uint32_t max_tokens, chunk_tokens, max_ctx, logit_rows, ring, kring, lanes;
  uint32_t x16_tokens; /* min(max_tokens, MM_X16_ROWS_MAX) */
  uint32_t joint_most;
  bool kv8, skip_output, whole, q8, kv_full, int4, int4_dense, w4a4_experts;
  uint8_t *w4_m;         /* [w->model->n_tensors]: 1 if f->dev[i] is repacked in-place to W4H32 */
  int64_t w4_dense_delta;
  OsmosDenseQuant dq_mode;
  const OsmosCalib *dq_calib;
  uint64_t calib_id;
  bool has_calib;
  uint32_t *dq_m;
  GpuDqStats dq_stats;
  uint8_t *w4_x_q;       /* persistent dense W4A4 activation nibbles */
  float *w4_x_sx;        /* persistent dense W4A4 activation scales */
  uint8_t *w4_h_q;       /* Phase 3 dense FFN fused gate_up_swiglu output nibbles */
  float *w4_h_sx;        /* Phase 3 dense FFN fused gate_up_swiglu output scales */
  /* Phase 5 MoE W4A4 scratch (carved from f->scratch) */
  uint8_t *w4_q;
  float *w4_sx;
  int32_t *w4_gidx, *w4_cnt, *w4_xrow;
  const void **w4_wptr;
  uint64_t identity;
  void *head8;
  const void **kb_tab, **vb_tab;
  uint32_t *kb_yo, *vb_yo, *head_xo;
  int32_t *hcnt;
  void *wait_ev;
  void *st;
  void **dev;
  float *fn_attn[HY4_MAX_LAYERS], *fn_ffn[HY4_MAX_LAYERS], *fn_out;
  float *freqs_swa, *freqs_sparse;

  /* Engram streaming */
  Engram *eg;
  uint64_t eg_row_bytes, eg_first[HY4_MAX_ENGRAM];
  Rowread *eg_read;
  uint64_t *eg_off;
  uint8_t *eg_stage;
  RowStream eg_rs;
  /* Lock-free preloaded Engram slice view during 2-GPU pipelined prefill (NULL outside pipeline) */
  const uint8_t *eg_preloaded;
  uint32_t eg_stride_n, eg_tok_off, eg_pipe_e0_end;
  bool eg_pipe_c0;

  /* Persistent step buffers (live across sublayers / after step) */
  float *h, *xn, *post, *hcs, *hc_r;
  float *logits, *pin_logits;
  int32_t *slot, *ids, *pin_ids, *argmax;
  /* Coherent mapped host/device step controls (zero H2D/D2H SDMA copies) */
  int32_t *pin_tok, *tok;
  int32_t *pin_pos, *pos;
  int32_t *pin_flags, *overflow, *fault;
  OverflowFlag ovf;

  /* Phase-aliased device scratch arena (single allocation; sublayers mutually exclusive on f->st) */
  uint8_t *scratch;
  uint64_t scratch_bytes;
  /* Phase 1: Engram */
  void *eg_raw;
  float *eg_rows, *emb, *ekv;
  /* Phase 2 / 5: Head */
  float *hx;
  void *x16_head;
  /* Phase 3: Dense FFN */
  float *dense_ga, *dense_up, *dense_act, *dense_out, *jo_dense;
  void *x16_dense;
  /* Phase 4a: Sliding Attention */
  float *gt_sw, *qa_sw, *ao_sw, *out_sw, *q_sw, *qr_sw, *qres_sw, *kva_sw, *jo_attn_sw, *olat_sw, *attn_part_sw;
  void *x16_sw1, *x16_sw3;
  uint64_t attn_part_sw_bytes;
  /* Phase 4b: Sparse Attention */
  float *gt_sp, *qa_sp, *ao_sp, *out_sp, *q_sp, *qr_sp, *qres_sp, *kva_sp, *jo_attn_sp, *olat_sp, *attn_part_sp;
  float *ixk, *ixq, *ixw, *scores;
  int32_t *sel, *n_sel;
  void *x16_sp1, *x16_sp3;
  uint64_t attn_part_sp_off, attn_part_sp_end, attn_part_sp_bytes;
  /* Phase 5: MoE */
  float *sh_ga, *sh_up, *sh_act, *logit_r, *wtok, *rin, *wsel, *rsum, *out_moe, *sh, *jo_ffn;
  float *eg_y, *eg_g, *eg_u, *eg_h, *xg;
  int8_t *xq, *hq;
  float *xqd, *hqd;
  int32_t *idx, *gidx, *sidx, *cnt, *xrow;
  void **wptr;
  void *x16_moe, *xe16;
  uint8_t *moe_dev;
  uint64_t moe_dev_cap;
  /* Tier-1 pinned RAM -> VRAM double-buffered async DMA staging for MoE prefill */
  uint8_t *moe_stage_vram[2];
  uint64_t moe_stage_vram_cap;
  bool stage_disjoint; /* true on discrete GPUs: moe_stage_vram[0..1] do not alias attention/engram/dense */
  int staged_layer;    /* global layer index whose batches 0..prime-1 are already primed on copy_st (-1: none) */
  uint32_t staged_slot0;
  void *copy_st;
  void *stage_start_ev;
  void *copy_done_ev[2];
  void *comp_done_ev[2];
  const void **stage_ptr_d[3];
  int32_t *stage_cnt_d;
  uint32_t *stage_xg_d, *stage_yg_d, *stage_xd_d, *stage_yd_d;
  uint32_t stage_entries;
  uint64_t ram_lo, ram_hi;
  Hy4RamBatch *ram_batches;
  uint32_t ram_batch_off[HY4_MAX_LAYERS];
  uint32_t ram_batch_cnt[HY4_MAX_LAYERS];
  uint32_t ram_vram_cnt[HY4_MAX_LAYERS];
  /* Active x16 pointer set per phase for hy4_mat* / hy4_heads_mm */
  void *x16;

  void *ix_spread; /* standalone ledger-named HY4_IX_SPREAD allocation (SCOPE.md fault seam) */
  AttnCore *mla[HY4_MAX_LAYERS];

  GpuJoint j_attn[HY4_MAX_LAYERS], j_qb[HY4_MAX_LAYERS], j_ffn[HY4_MAX_LAYERS];
  void **joints;
  bool *in_joint;

  /* Streamed-MoE host/pinned buffers (allocated ONLY when !f->whole) */
  MoeHostScratch moe_sc;
  uint64_t moe_cap;

  /* Routed experts behind membrane */
  Experts ex;
  int *xfds;
  const void **exp_tab, **h_tab;
  const void *(*h_ex)[POOL_PARTS];
  const uint64_t *picks; /* transient during hy4_experts (borrowed from Hy4Options) */
  uint32_t *picks_d;     /* [(n_layers - n_dense) * E] device pick counters (when whole) */
  uint64_t *picks_all;   /* [(n_layers - n_dense) * E] host cumulative pick counters */
  uint64_t fixed_bytes, pinned_bytes;

  struct
  {
    int on;
    bool read;
    uint64_t dsteps, drafts, steps, tokens, rows, bytes;
    double part_s[28];
    double step_s, rowread_s, copy_s;
  } pf;

  uint32_t rows;
  hy4_tap_fn tap;
  void *tap_arg;
  OsmosProbe probe;
  void *probe_arg;
  struct Hy4Dfly *dfly;
  int dfly_slot[HY4_MAX_LAYERS];

  /* Shared paged KV + indexer-group pool (sparse layers) */
  KvPool *kv_pool;
  uint64_t kv_bytes;
  void *cache_pool[HY4_MAX_LAYERS];
  float *groups_pool[HY4_MAX_LAYERS];
  uint32_t hm_heads[4], hm_c[4], hm_stride[4], hm_next; /* 4-slot hy4_head_meta cache (sw/sp x kb/vb) */
  GpuBufs bufs;
  OsmosAdapterGpu ad;
};

struct Hy4Seq
{
  GpuBufs bufs;
  Hy4Forward *f;
  KvSeqPages kv;
  struct Hy4Seq *stage_seq[OSMOS_MAX_GPUS]; /* stage_seq[0] == self; secondary stages hold their own GPU slabs */
  uint32_t kv_synced;                       /* secondary stage: entries of root->kv.h_pages synced to kv.d_pages */
  int32_t pos;
  uint32_t back, prompt_end;
  bool broken;
  int32_t tokens[HY4_TOK_RING]; /* embedded ring of last <= 16 tokens (n-gram history + rollback) */
  uint8_t *sw_slab, *sp_slab, *df_slab; /* backing GPU slabs tracked by s->bufs */
  void *cache[HY4_MAX_LAYERS];  /* sliding layers' MLA rings (contiguous slab) */
  float *keys[HY4_MAX_LAYERS];  /* sparse layers' token-key rings (contiguous slab) */
  int32_t *dsel, *dn;           /* DFly2 snapshots (allocated ONLY when f->dfly != NULL) */
  float *dhid;
  int32_t dpos0;
  uint32_t dkeep;
  bool dhid_ok[HY4_DFLY_KEEP];
};

typedef struct Hy4Run
{
  Hy4Seq *s;
  uint32_t off, len;
} Hy4Run;

/* Allocation helpers (hip_hy4_resident.c / hip_hy4_bufs.c) */
bool hy4_alloc(GpuBufs *b, void *p, uint64_t bytes);
bool hy4_pinned(GpuBufs *b, void *p, uint64_t bytes);
bool hy4_bufs_make(Hy4Forward *f, uint32_t kv_tokens, char *err);
bool hy4_stream_bufs_make(Hy4Forward *f, char *err);
AttnCoreDesc hy4_mla_desc(const Hy4Forward *f, int l);

/* Dense / joint / per-head matmuls (hip_hy4_mat.c) */
bool hy4_is_w4(const Hy4Forward *f, const GgufTensor *t);
bool hy4_mm_ok(const Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols);
bool hy4_mat(Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read);
bool hy4_mat_on(Hy4Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
                bool read, bool *ready);
bool hy4_mat_raw(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                 float *y, bool read);
bool hy4_mat_pair(Hy4Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready);
bool hy4_joint(Hy4Forward *f, const GpuJoint *j, uint32_t cols, const float *x, float *out);
bool hy4_joint_n(Hy4Forward *f, const GpuJoint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts);
/* a prompt slice's per-head matrices on f16 rows, a head's together (x [heads][n][cols]; mm_group_put_ok): the queries'
   keys part to f16 rows; the attention's output to the values, gated, in f->x16 - hy4_heads_mm's bits on x's F32s, then
   rounded, or then hy4_gate_mul_x16 */
bool hy4_heads_q16(Hy4Forward *f, const void *const *tab, uint32_t heads, uint32_t rows, uint32_t cols, const void *x,
                   uint32_t n, void *y, uint32_t ys, const uint32_t *yo);
bool hy4_heads_gate(Hy4Forward *f, const void *const *tab, uint32_t heads, uint32_t rows, uint32_t cols,
                    const void *x, uint32_t n, const float *gate, uint32_t ys, const uint32_t *yo);
bool hy4_heads_mm(Hy4Forward *f, const void *const *tab, uint32_t heads, uint32_t rows, uint32_t cols, const float *x,
                  uint32_t xs, uint32_t xh, uint32_t n, float *y, uint32_t ys, const uint32_t *yo);

/* Engram, layers, MoE */
bool hy4_embed(Hy4Forward *f, uint32_t n);
bool hy4_engram_offsets(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, const int32_t *tokens,
                        bool issue_first);
bool hy4_engram_layer(Hy4Forward *f, int e, uint32_t n);
bool hy4_layer(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, bool read, bool dot_ready,
               const float *next_fn, uint32_t next_rows);
bool hy4_moe(Hy4Forward *f, uint32_t n, int l, bool read, bool on_xn, const float *next_fn, uint32_t next_rows);
bool hy4_moe_prime_step(Hy4Forward *f, uint32_t n, bool read);
void hy4_moe_abort_stage(Hy4Forward *f);

/* DFly2 (hip_hy4_draft_make.c / hip_hy4_draft.c) */
void hy4_dfly_free(Hy4Forward *f);
uint64_t hy4_dfly_bytes(const Hy4Forward *f);
bool hy4_dfly_load(Hy4Forward *f, const char *path, bool q8, char err[OSMOS_ERR]);

static inline const void *hy4_dev(const Hy4Forward *f, const GgufTensor *t)
{
  return f->dev[t - f->w->model->tensors];
}
static inline const float *hy4_fv(const Hy4Forward *f, const GgufTensor *t) { return (const float *)hy4_dev(f, t); }
static inline uint32_t hy4_dq_type(const Hy4Forward *f, const GgufTensor *t)
{
  return (f && f->dq_m && t && t >= f->w->model->tensors &&
          (size_t)(t - f->w->model->tensors) < f->w->model->n_tensors)
             ? f->dq_m[t - f->w->model->tensors]
             : 0u;
}
static inline uint32_t hy4_type(const Hy4Forward *f, const GgufTensor *t)
{
  const uint32_t dqt = hy4_dq_type(f, t);
  return dqt ? dqt : t->type;
}
/* its type for the calls that take MM_BF16_SPLIT (hy4_mat_ctx's bf16_split: the same bits) */
static inline uint32_t hy4_mm_type(const Hy4Forward *f, const GgufTensor *t)
{
  const uint32_t ty = hy4_type(f, t);
  return ty == QTYPE_BF16 ? MM_BF16_SPLIT : ty;
}

/* Resident weights & setup (hip_hy4_resident.c / hip_hy4_seq.c / hip_hy4_make.c / hip_hy4_mgpu.c) */
uint64_t hy4_seq_vram_bytes(const Hy4Forward *f);
bool hy4_as_f32(Hy4Forward *f, const GgufTensor *t, float **out, bool *needs_sync);
bool hy4_engram_reader(Hy4Forward *f, const int *fds, char *err);
void hy4_engram_advise_random(const Hy4Forward *f);
bool hy4_experts(Hy4Forward *f, uint64_t budget, char *err);
bool hy4_freqs(Hy4Forward *f, float base, uint32_t dim, float **out);
bool hy4_joints_make(Hy4Forward *f, uint32_t *most);
bool hy4_upload(Hy4Forward *f, char *err);
bool hy4_tensor_in_layer(const Hy4Layer *L, const GgufTensor *t);
uint64_t hy4_stage_moe_bytes(const Hy4Forward *f);
void hy4_stage_init_fields(Hy4Forward *f, Hy4Forward *root, const Hy4Weights *w, const Hy4Options *o,
                           OsmosLedger *ledger, int device_id, int layer_lo, int layer_hi, bool is_primary,
                           bool is_last);
bool hy4_stage_build_resident(Hy4Forward *f, const int *fds, const Hy4Options *o, char *err);
void hy4_stage_destroy_body(Hy4Forward *f);
bool hy4_mgpu_plan(const Hy4Forward *f, const Hy4Options *o, uint32_t kv_pages, uint32_t layer_lo[OSMOS_MAX_GPUS],
                   uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR]);
bool hy4_mgpu_create_stages(Hy4Forward *f, const int *fds, const Hy4Options *o, const uint32_t layer_lo[OSMOS_MAX_GPUS],
                            const uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR]);
void hy4_mgpu_destroy_stages(Hy4Forward *f);
bool hy4_mgpu_drain_all(const Hy4Forward *f);
const Hy4Forward *hy4_mgpu_stage_for_layer(const Hy4Forward *f, int l, uint32_t *idx_out);
bool hy4_mgpu_seq_create(Hy4Forward *f, Hy4Seq *s, char err[OSMOS_ERR]);
void hy4_mgpu_seq_destroy(Hy4Seq *s);
bool hy4_mgpu_step(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, uint32_t kept, bool read,
                   char err[OSMOS_ERR]);
bool hy4_mgpu_step_piped(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, uint32_t kept,
                         const int32_t *tokens, char err[OSMOS_ERR]);
static inline Hy4Forward *hy4_dfly_stage(const Hy4Forward *f)
{
  if (!f)
    return NULL;
  return f->n_stages > 1u ? f->stages[f->n_stages - 1u] : (Hy4Forward *)f;
}

bool hy4_seen(Hy4Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints);

static inline bool hy4_part_done(Hy4Forward *f, int k, double *t)
{
  if (f->pf.on < 2 || f->pf.read != (f->pf.on > 2))
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = osmos_now_s();
  f->pf.part_s[k] += now - *t, *t = now;
  return ok;
}

static inline bool hy4_draft_part(Hy4Forward *f, int k, double *t)
{
  if (f->pf.on < 2)
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = osmos_now_s();
  f->pf.part_s[k] += now - *t, *t = now;
  return ok;
}
