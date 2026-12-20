/* the hy4 forward's and sequence's insides (hip_hy4_make.c: lifecycle; hip_hy4_bufs.c: phase-aliased scratch & KV
   pool; hip_hy4_resident.c: weights/experts; hip_hy4_mat.c: dense/joint/head GEMMs; hip_hy4_layer.c: layer blocks;
   hip_hy4_moe.c: latent MoE; hip_hy4_step.c: step & kept; hip_hy4_seq.c / hip_hy4_state.c: sequence & state/marks;
   hip_hy4_draft_make.c / hip_hy4_draft.c: DFly2 drafter) */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <time.h>

#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/overflow.h"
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
#include "osmos/run/gpu.h"

#define F sizeof(float)
#define HY4_ROW_THREADS 64 /* Engram SSD readers (rowread threads) */
#define HY4_MAX_HEADS 128
#define HY4_STATE_HISTORY 2
#define HY4_TOK_RING 16 /* power-of-2 ring holding >= HY4_STATE_HISTORY + HY4_MAX_BACK tokens */
#define HY4_TOK_MASK (HY4_TOK_RING - 1u)
#define HY4_SCORE_ROWS 256
#define HY4_DFLY_KEEP (HY4_MAX_BACK + 1)

/* matrices sharing one input on decode (concatenated by type into one matrix per run) */
#define HY4_JOINT_MAX 6
#define HY4_TYPE_W4A4 0x77346134u
typedef struct Hy4Joint
{
  uint32_t n_runs, total;
  struct
  {
    uint32_t type, rows, off;
    const void *w;
    uint32_t n_mem;
    uint8_t mem[HY4_JOINT_MAX];
    uint32_t m_rows[HY4_JOINT_MAX];
    const void *m_w[HY4_JOINT_MAX]; /* per-member weights for HY4_TYPE_W4A4 (zero concat copy) */
  } run[HY4_JOINT_MAX];
  uint32_t off[HY4_JOINT_MAX];
} Hy4Joint;

struct Hy4Forward
{
  OsmosLedger *ledger;
  const Hy4Weights *w;
  uint32_t max_tokens, max_ctx, logit_rows, ring, kring;
  uint32_t x16_tokens; /* min(max_tokens, MM_X16_ROWS_MAX) */
  uint32_t joint_most;
  bool kv8, skip_output, whole, q8, kv_full, int4, int4_dense, w4a4_experts;
  uint8_t *w4_m;         /* [w->model->n_tensors]: 1 if f->dev[i] is repacked in-place to W4H32 */
  int64_t w4_dense_delta;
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

  /* Persistent step buffers (live across sublayers / after step) */
  float *h, *xn, *post, *hcs;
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
  /* Active x16 pointer set per phase for hy4_mat* / hy4_heads_mm */
  void *x16;

  void *ix_spread; /* standalone ledger-named HY4_IX_SPREAD allocation (SCOPE.md fault seam) */
  AttnCore *mla[HY4_MAX_LAYERS];

  Hy4Joint j_attn[HY4_MAX_LAYERS], j_qb[HY4_MAX_LAYERS], j_ffn[HY4_MAX_LAYERS];
  void **joints;
  bool *in_joint;

  /* Streamed-MoE host/pinned buffers (allocated ONLY when !f->whole) */
  int32_t *h_rgidx, *h_rhidx, *h_rcnt, *h_sidx;
  uint64_t *rkey;
  uint32_t *h_estart, *h_by, *h_run;
  MoeEntry *h_ent;
  uint8_t *moe_build, *moe_pin;
  uint64_t moe_cap;
  int32_t *pin_idx;
  float *pin_w;

  /* Routed experts behind membrane */
  Experts ex;
  int *xfds;
  const void **exp_tab, **h_tab;
  const void *(*h_ex)[POOL_PARTS];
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
  uint32_t hm_heads, hm_c, hm_stride; /* cached hy4_head_meta params for f->hcnt / f->head_xo */
  GpuBufs bufs;
};

struct Hy4Seq
{
  GpuBufs bufs;
  Hy4Forward *f;
  KvSeqPages kv;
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
uint32_t hy4_mat_type(const Hy4Forward *f, const GgufTensor *t);
bool hy4_mat(Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read);
bool hy4_mat_on(Hy4Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
                bool read, bool *ready);
bool hy4_mat_raw(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                 float *y, bool read);
bool hy4_mat_pair(Hy4Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready);
bool hy4_joint(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, float *out);
bool hy4_joint_n(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts);
bool hy4_heads_mm(Hy4Forward *f, const void *const *tab, uint32_t heads, uint32_t rows, uint32_t cols, const float *x,
                  uint32_t xs, uint32_t xh, uint32_t n, float *y, uint32_t ys, const uint32_t *yo);

/* Engram, layers, MoE */
bool hy4_engram_offsets(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, const int32_t *tokens);
bool hy4_engram_layer(Hy4Forward *f, int e, uint32_t n);
bool hy4_layer(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, bool read, bool dot_ready,
               const float *next_fn, uint32_t next_rows);
bool hy4_moe(Hy4Forward *f, uint32_t n, int l, bool read, bool on_xn, const float *next_fn, uint32_t next_rows);

/* DFly2 (hip_hy4_draft_make.c / hip_hy4_draft.c) */
void hy4_dfly_free(Hy4Forward *f);
uint64_t hy4_dfly_bytes(const Hy4Forward *f);
bool hy4_dfly_load(Hy4Forward *f, const char *path, bool q8, char err[OSMOS_ERR]);

static inline const void *hy4_dev(const Hy4Forward *f, const GgufTensor *t)
{
  return f->dev[t - f->w->model->tensors];
}
static inline const float *hy4_fv(const Hy4Forward *f, const GgufTensor *t) { return (const float *)hy4_dev(f, t); }

/* Resident weights & setup (hip_hy4_resident.c) */
bool hy4_as_f32(Hy4Forward *f, const GgufTensor *t, float **out, bool *needs_sync);
bool hy4_engram_reader(Hy4Forward *f, const int *fds, char *err);
bool hy4_experts(Hy4Forward *f, uint64_t budget, char *err);
bool hy4_freqs(Hy4Forward *f, float base, uint32_t dim, float **out);
bool hy4_joints_make(Hy4Forward *f, uint32_t *most);
bool hy4_upload(Hy4Forward *f, char *err);

bool hy4_seen(Hy4Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints);

static inline double hy4_now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static inline bool hy4_part_done(Hy4Forward *f, int k, double *t)
{
  if (f->pf.on < 2 || f->pf.read != (f->pf.on > 2))
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = hy4_now();
  f->pf.part_s[k] += now - *t, *t = now;
  return ok;
}

static inline bool hy4_draft_part(Hy4Forward *f, int k, double *t)
{
  if (f->pf.on < 2)
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = hy4_now();
  f->pf.part_s[k] += now - *t, *t = now;
  return ok;
}
