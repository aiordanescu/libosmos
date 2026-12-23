#ifndef OSMOS_LFM3_IMPL_H
#define OSMOS_LFM3_IMPL_H

/* LFM3 forward state & internal module boundaries (osmos/lfm3/forward.h):
   geo.c / weights.c        — GGUF metadata, stage parser, strict weight validation
   hip_lfm3_bufs.c          — KV pool, persistent buffers, coherent mapped controls, phase-aliased scratch arena
   hip_lfm3_draft_make.c    — DFlash2 validation, upload, arena-borrowed DfBuf setup
   hip_lfm3_make.c          — forward create/destroy, cached identity, weight joints, Q8_0 head, conv transpose
   hip_lfm3_mat.c           — matrix/FFN/NPU dispatch helpers
   hip_lfm3_lsa.c           — LSA map loading, prefill/decode sparse read, and async block closing
   hip_lfm3_layer.c         — shortconv, attention, paged KV put, FFN & fused taps
   hip_lfm3_step.c          — step orchestration, kept-row gather, head, greedy, LFM3_PROFILE=1/2
   hip_lfm3_seq.c           — sequence lifecycle, reset, rollback, reach
   hip_lfm3_state.c         — full state & checksummed lightweight mark save/load
   hip_lfm3_draft.c         — DFlash2 seed & draft */

#include <hip/hip_runtime_api.h>
#include <stdbool.h>
#include <stdint.h>

#include "osmos/dflash/dflash_core.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/lsa_close.h"
#include "osmos/gpu/lsa_ops.h"
#include "osmos/gpu/npu_pack.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/step_common.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/lfm3/forward.h"
#include "osmos/lsa.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/npu/npu.h"
#include "osmos/q4x/dflash.h"
#include "osmos/run/adapter_gpu.h"

#define F 4ull                               /* a float's bytes */
#define LFM3_X16_ROWS_MAX MM_X16_ROWS_MAX    /* cap x16 slab at mm's max tiled rows */
#define LFM3_YARN_MAX_FACTOR 64u             /* maximum YaRN scaling factor per stage */
#define LFM3_NPU_D 2048                      /* osmos1.7b dense Q8_0 NPU width */
#define LFM3_NPU_FF 7680                     /* osmos1.7b dense Q8_0 NPU FFN width */

typedef DfBuf Lfm3DfBuf;

/* Optional zero-sync / per-part profiler (LFM3_PROFILE=1: total step time, =2: per-sublayer breakdown) */
typedef struct Lfm3Prof
{
  int level;
  uint64_t dec_steps, dec_toks, rd_steps, rd_toks;
  double dec_us, rd_us;
  double t_emb, t_conv, t_attn_qkv, t_attn_qk, t_attn_lsa, t_attn_core, t_attn_out, t_ffn, t_norm, t_head, t_wait;
} Lfm3Prof;

struct Lfm3Forward
{
  OsmosLedger *ledger; /* borrowed (Lfm3Options'): every allocation of the forward and its sequences */
  const Lfm3Weights *w;
  void **dev; /* each tensor's device copy, by the model's index */
  uint32_t max_tokens, max_ctx, logit_rows, x16_rows;
  uint32_t ring; /* a sliding layer's cache rows: window + max_tokens + LFM3_MAX_BACK */
  uint64_t identity; /* cached once at create (no re-stat per call; includes sparse_from) */
  Q4xRope rope_full[LFM3_MAX_STAGES], rope_swa;
  uint32_t stages, yarn_from;
  Lfm3Stage stage[LFM3_MAX_STAGES];
  uint32_t yarn_static_ctx;
  const void *head; /* tied head: head_q8 (LFM3_HEAD_Q8_0) or embedding table */
  uint32_t head_type;
  void *head_q8; /* adopted into f->bufs when allocated */
  const void *j_attn[LFM3_MAX_LAYERS], *j_ffn[LFM3_MAX_LAYERS];
  void *joints[2 * LFM3_MAX_LAYERS];
  uint32_t n_joints;
  bool *in_joint;
  bool int4, all_ffn_w4a4;
  void **w4a4; /* repacked W4H32 buffers (owned in f->bufs); NULL if tensor stays in dev */
  OsmosDenseQuant dq_mode;
  const OsmosCalib *dq_calib;
  uint64_t calib_id;
  bool has_calib;
  bool want_int4;
  uint32_t *dq_m;
  GpuDqStats dq_stats;
  void *x16;
  uint8_t *scratch;       /* single phase-aliased device scratch arena */
  uint64_t scratch_bytes;
  uint64_t fa_scratch_bytes;
  float *fa_scratch;      /* carved from f->scratch (Phase B) */
  AttnCore *attn[2];      /* [0] full layer, [1] sliding layer */
  /* latent sparse attention (Lfm3Options' lsa) */
  bool lsa;
  bool lsa_sparse_bufs;   /* true when f->lsa && f->max_ctx > f->sparse_from */
  bool bf16_mm;
  uint64_t lsa_id;
  uint32_t lsa_in;
  float *wq[LFM3_MAX_LAYERS], *wk[LFM3_MAX_LAYERS];
  LsaCloser *closer;
  bool closer_dirty; /* true only when deferred block close was queued (skips closer mutex on 511/512 decode steps) */
  uint32_t sparse_from, sub_n, max_buckets;
  float *iqb, *lsa_sc;    /* carved from f->scratch (Phase B) when lsa_sparse_bufs */
  uint32_t *lists;        /* carved from f->scratch (Phase B) when lsa_sparse_bufs */
  int32_t *counts;        /* carved from f->scratch (Phase B) when lsa_sparse_bufs */
  float *h_ik, *h_cent;   /* pinned host staging via gpu_bufs_host */
  uint32_t close_max;
  int32_t *h_mem;         /* pinned host staging via gpu_bufs_host */
  LsaWork **lsa_work;     /* close_max reusable Ward workspaces (zero per-block mmap/munmap churn) */
  /* coherent mapped step controls */
  OverflowFlag ovf;
  int32_t *overflow, *pin_overflow;
  int32_t *tok, *pin_tok;
  void *st;
  void *wait_ev;
  bool st_busy; /* true after async work on f->st (e.g., lfm3_dflash_seed); drained before seq destroy/reset/rollback/load */
  bool tok_busy; /* true while an unsynchronized lfm3_step may still be reading coherent mapped f->pin_tok */
  /* persistent step buffers */
  float *h, *xn;
  W4a4Act w4_d, w4_q, w4_ff; /* W4A4 RHT32+i4 activations (w4_d persistent; w4_q/w4_ff phase-aliased in scratch) */
  float *logits, *pin_logits;
  int32_t *slot;
  uint32_t rows;
  int32_t *ids, *pin_ids;
  void *argmax;
  /* phase-aliased scratch pointers carved from f->scratch (ga/up live in persist[] when f->npu != NULL) */
  float *y, *jo;
  float *bcx, *u;
  float *qf, *kf, *vf, *g, *att;
  float *ga, *up;
  float *hk, *xf;
  lfm3_tap_fn tap;
  void *tap_arg;
  /* DFlash2 drafter */
  const Q4xDflash *df;
  void **df_dev;
  bool *df_in_joint;
  void *df_joints[2 * Q4X_DFLASH_MAX_LAYERS];
  void *df_head; /* Q4_0 copy of tied head for DFlash2 only (halves drafter head read; target keeps Q8_0) */
  float *taps;
  int tap_of[LFM3_MAX_LAYERS];
  uint32_t df_ring;
  uint64_t steps;
  uint64_t df_gen;
  bool df_all_mm;
  OverflowFlag df_ovf;
  DfOvfTracker df_ovf_trk;
  int32_t *df_overflow, *df_pin_overflow;
  Lfm3DfBuf d;
  /* optional XDNA 2 dense Q8_0 FFN gate+up offload */
  Npu *npu;
  hipStream_t npu_st;
  hipEvent_t npu_ready, npu_packed;
  uint32_t npu_slices;
  const void **npu_wg, **npu_wu;
  void **npu_c0, **npu_c1;
  /* shared paged KV + LSA pool (LFM3_FULL layers only; 1 page == LSA_WINDOW == 512 tokens) */
  KvPool *kv_pool;
  uint64_t kv_bytes;
  bool kv_full;
  void *kc_pool[LFM3_MAX_LAYERS], *vc_pool[LFM3_MAX_LAYERS];
  float *ik_pool[LFM3_MAX_LAYERS], *cent_pool[LFM3_MAX_LAYERS];
  int32_t *mem_pool[LFM3_MAX_LAYERS];
  GpuBufs bufs;
  OsmosAdapterGpu ad;
  Lfm3Prof prof;
};

struct Lfm3Seq
{
  GpuBufs bufs;
  Lfm3Forward *f;
  KvSeqPages kv;
  int32_t pos;
  uint32_t stage;
  uint32_t back, prompt_end, cur;
  bool broken;
  float *conv[LFM3_MAX_LAYERS];
  void *kc[LFM3_MAX_LAYERS], *vc[LFM3_MAX_LAYERS];
  uint32_t closed;
  int32_t step_pos0;
  uint32_t step_n, step_t0;
  uint64_t step_id;
  float *dk[Q4X_DFLASH_MAX_LAYERS], *dv[Q4X_DFLASH_MAX_LAYERS];
  DfCursor df;
};

typedef struct Lfm3Run
{
  Lfm3Seq *s;
  uint32_t off, len;
} Lfm3Run;

static inline LsaDims lfm3_free_dims(const Lfm3Geometry *g)
{
  const uint32_t half = (uint32_t)g->head_dim / 2, p = (uint32_t)g->rope_pairs;
  return (LsaDims){p, half, half + p, (uint32_t)g->head_dim};
}

static inline const void *lfm3_dev(const Lfm3Forward *f, const GgufTensor *t)
{
  return f->dev[t - f->w->model->tensors];
}
static inline const float *lfm3_fv(const Lfm3Forward *f, const GgufTensor *t) { return (const float *)lfm3_dev(f, t); }
static inline const void *lfm3_w4a4(const Lfm3Forward *f, const GgufTensor *t)
{
  return f->w4a4 && t ? f->w4a4[t - f->w->model->tensors] : NULL;
}
static inline uint32_t lfm3_dq_type(const Lfm3Forward *f, const GgufTensor *t)
{
  return (f && f->dq_m && t && t >= f->w->model->tensors &&
          (size_t)(t - f->w->model->tensors) < f->w->model->n_tensors)
             ? f->dq_m[t - f->w->model->tensors]
             : 0u;
}
static inline uint32_t lfm3_type(const Lfm3Forward *f, const GgufTensor *t)
{
  const uint32_t dqt = lfm3_dq_type(f, t);
  return dqt ? dqt : t->type;
}

static inline uint32_t lfm3_conv_ring(const Lfm3Geometry *g)
{
  return (uint32_t)(g->conv_taps - 1) + LFM3_MAX_BACK;
}
static inline uint64_t lfm3_conv_ring_bytes(const Lfm3Geometry *g)
{
  return (uint64_t)lfm3_conv_ring(g) * (uint64_t)g->n_embd * F;
}
static inline void lfm3_join_closer(Lfm3Forward *f)
{
  if (f && f->closer_dirty)
  {
    (void)lsa_closer_join(f->closer);
    f->closer_dirty = false;
  }
}

/* hip_lfm3_bufs.c */
bool lfm3_alloc(GpuBufs *b, void *p, uint64_t bytes);
bool lfm3_pinned(GpuBufs *b, void *p, uint64_t bytes);
bool lfm3_mapped(GpuBufs *b, void *host_p, void *dev_p, uint64_t bytes);
bool lfm3_drain_st(Lfm3Forward *f);
AttnCoreDesc lfm3_attn_desc(const Lfm3Forward *f, bool sliding);
bool lfm3_kv_pool_make(Lfm3Forward *f, uint32_t kv_tokens, char *err);
bool lfm3_bufs_make(Lfm3Forward *f, const Q4xDflashGeometry *df_gw, uint64_t df_scratch, bool has_npu, char *err);

/* hip_lfm3_draft_make.c */
bool lfm3_df_validate(Lfm3Forward *f, const Q4xDflash *df, Q4xDflashGeometry *gw_out, uint64_t *scratch_out, char *err);
bool lfm3_df_make(Lfm3Forward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, char *err);

/* hip_lfm3_mat.c */
bool lfm3_mm_takes(const Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols);
bool lfm3_op_takes(const Lfm3Forward *f, int l, uint32_t D);
void lfm3_op_w4a4(const Lfm3Forward *f, int l, bool *all_w4, bool *any_w4);
bool lfm3_mat(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
              bool read);
bool lfm3_x16_once(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   bool read);
bool lfm3_mat16(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
                bool read, bool have16);
bool lfm3_mat2_16(Lfm3Forward *f, const GgufTensor *t0, uint32_t r0, float *y0, const GgufTensor *t1, uint32_t r1,
                  float *y1, uint32_t cols, const float *x, uint32_t n, bool read, bool have16);
bool lfm3_ffn_in(Lfm3Forward *f, const Lfm3Layer *L, uint32_t ff, uint32_t D, uint32_t n, float *ga, float *up,
                 bool read, bool have16, char *err);

/* hip_lfm3_lsa.c */
bool lfm3_lsa_load(Lfm3Forward *f, const char *path, char *err);
bool lfm3_lsa_read_attention(Lfm3Forward *f, const Lfm3Run *R, int l, const float *qf, const float *kf,
                             const float *gt, bool att_x16, uint32_t *dense);
bool lfm3_lsa_decode_runs(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, const float *qf, const float *kf,
                          const float *gt, AttnStep *dsteps, uint32_t *n_dense);

/* hip_lfm3_layer.c */
bool lfm3_layer(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool fuse_out,
                bool *xn16, char *err);

/* hip_lfm3_seq.c */
uint64_t lfm3_conv_bytes(const Lfm3Geometry *g);
uint64_t lfm3_kv_row_bytes(const Lfm3Geometry *g);

/* hip_lfm3_draft.c */
bool lfm3_dflash_ready(const Lfm3Seq *s);

#endif
