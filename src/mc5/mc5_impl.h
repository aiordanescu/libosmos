/* the mc5 forward's and sequence's insides (hip_mc5_make.c: the forward made; hip_mc5_bufs.c: phase-aliased buffers &
   KV pool; hip_mc5_mat.c: matmul/joint/probe helpers; hip_mc5_step.c: its step; hip_mc5_layer.c: a layer's blocks;
   hip_mc5_moe.c: its MoE; hip_mc5_seq.c: a sequence; hip_mc5_draft_make.c / hip_mc5_draft.c: DSpark) */
#pragma once
#include <hip/hip_runtime_api.h>
#include <stdbool.h>
#include <stdint.h>

#include "osmos/dflash/dflash_core.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/joint.h"
#include "osmos/gpu/mat_dispatch.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/step_common.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mc5/forward.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/moe_route.h"
#include "osmos/q4x/dflash.h"
#include "osmos/run/adapter_gpu.h"
#include "osmos/run/gpu.h"

#define F sizeof(float)
#define MC5_PARTS 11 /* MC5_PROFILE=2 part buckets (hip_mc5_make.c names them) */
#define MC5_X16_ROWS_MAX 4096u /* cap x16 row slab to prevent blowup on huge max_tokens */
/* a decode / verify step's tokens up to which its attention writes the output projection's f16 rows itself (fa_dec16's
   side output) - past it they are rounded from att: 0.25.2's bound, a speed choice (the same f16 either way) */
#define MC5_ATT_X16_DECODE 64
#define MC5_W4_SIDE_TOKENS 64u /* max tokens for overlapped W4A4 shared-expert s2 side stream (scratch cap) */

struct Mc5Forward
{
  OsmosLedger *ledger; /* borrowed (Mc5Options'): every allocation of the forward, its sequences and its drafter */
  const Mc5Weights *w;
  uint32_t max_tokens, max_ctx, logit_rows;
  uint64_t identity; /* cached FNV64 over explicit geometry fields + model files */
  void **dev;        /* the model's dense tensors on the GPU, by index in its table (the routed experts the membrane's) */
  GpuJoint j_ffn[MC5_MAX_LAYERS]; /* non-WMMA MoE shared-expert gate+up joints (empty when WMMA takes them) */
  void **joints;                  /* their concatenated buffers (the record's), n_joints of them */
  uint32_t n_joints;
  bool *in_joint; /* a tensor's device bytes inside a joint (not freed alone) */
  Q4xRope rope;   /* the whole head's, base the file's, plain to the native context */
  void *st;       /* the step's stream */
  bool st_busy;   /* true while async GPU work (dspark_seed) may still be in flight on f->st */
  void *s2;       /* decode shared-expert side stream (non-blocking), overlapped with routed experts */
  hipEvent_t e_sh_in, e_sh_out;
  void *wait_ev;  /* spin-wait on a decode, a blocking sleep on a read (osmos/run/gpu.h) */
  AttnCore *attn; /* GQA over the paged Q8_0 rows, the value gate: spans on reads, dec16 chunks on decodes */
  float *attn_scratch;
  uint64_t attn_scratch_bytes;
  /* the paged KV: every layer's K and V slabs over one pool's pages */
  KvPool *kv_pool;
  uint64_t kv_bytes;
  bool kv_full;
  void *kc[MC5_MAX_LAYERS], *vc[MC5_MAX_LAYERS];
  /* the routed experts (experts.h): units [MoE layer][expert]; every one resident (whole): their addresses' device
     table [MoE layer][gate, up, down][expert] (route_tok's) and its host copy; else the membrane's per step */
  Experts ex;
  int *xfds;
  bool whole, q8, int4, int4_dense, w4a4_experts;
  uint8_t *w4_m;
  int64_t w4_dense_delta;
  OsmosDenseQuant dq_mode;
  const OsmosCalib *dq_calib;
  uint64_t calib_id;
  bool has_calib;
  uint32_t *dq_m;
  GpuDqStats dq_stats;
  uint8_t *w4_q, *w4_hq, *w4_sq, *w4_shq;
  float *w4_sx, *w4_hsx, *w4_ssx, *w4_shsx;
  const void **exp_tab, **h_tab;
  const void *(*h_ex)[POOL_PARTS];
  uint64_t fixed_bytes, pinned_bytes;
  /* streamed-MoE host/pinned routing tables (allocated ONLY when !f->whole via mc5_stream_bufs_make) */
  MoeHostScratch moe_sc;
  uint8_t *moe_dev;
  uint64_t moe_cap, moe_dev_cap;
  /* persistent activation & control buffers */
  void *x16;
  uint32_t x16_rows;
  int32_t *overflow, *fault, *pin_flags; /* coherent mapped: pin_flags host, overflow device alias, fault = overflow + 1 */
  OverflowFlag ovf;
  int32_t *tok, *pin_tok; /* coherent mapped: pin_tok host, tok device alias */
  float *h, *xn;
  int8_t *xq; /* persistent across residual -> decode_experts */
  float *xqd;
  float *logits, *pin_logits; /* kept rows' logits (device + lazy pinned host for mc5_step) */
  int32_t *slot, *ids, *pin_ids;
  void *argmax;
  uint32_t rows;
  /* single phase-aliased device scratch arena (Attn / Dense / MoE / Head / borrowed DfBuf) */
  uint8_t *scratch;
  uint64_t scratch_bytes;
  /* carved phase-aliased pointers into f->scratch */
  float *y; /* offset 0: output of attention / dense / moe, consumed by residual before next phase */
  float *q, *gate, *k, *v, *att; /* Phase A (attention; in-place RoPE on q, no qr/kr) */
  float *ga, *up, *act;          /* Phase B (dense FFN) */
  float *sh, *ga_sh, *up_sh, *act_sh, *logit_r, *wtok, *wsel; /* Phase C common */
  float *eg_y, *xg, *eg_g_rd, *eg_u_rd; /* Phase C eg_y slab (aliases xg on !q8 decode, eg_g_rd/eg_u_rd on !fused_gu read) */
  void *xe16;                           /* Phase C1 (prefill routed experts) */
  float *eg_g, *eg_u, *eg_h;            /* Phase C2 (decode routed experts; eg_h == eg_g in-place) */
  int8_t *hq;                           /* Phase C2 (decode q8 experts; aliases eg_u) */
  float *hqd;
  int32_t *idx, *gidx, *sidx, *cnt, *xrow;
  void **wptr;
  float *hk, *xf; /* Phase D (head) */
  mc5_tap_fn tap;
  void *tap_arg;
  /* DSpark (Mc5Options' dspark), or none */
  const Q4xDflash *df;
  void **df_dev;
  uint32_t *df_type; /* each drafter tensor's type as held (Mc5Options' dspark_q8: its matrices' Q8_0) */
  bool *df_in_joint; /* drafter tensor's bytes inside a joint in f->bufs (not freed alone in gpu_free_table) */
  void *df_joints[2 * Q4X_DFLASH_MAX_LAYERS]; /* contiguous (k, v) and (gate, up) joint buffers in f->bufs */
  bool df_all_mm;    /* true when every drafter layer matrix fits matrix cores (cached at create) */
  float *taps;
  int tap_of[MC5_MAX_LAYERS];
  uint32_t df_ring, df_window;
  uint64_t df_bytes; /* actual device bytes of the drafter's tensors (BF16 or Q8_0) */
  int32_t *df_overflow, *df_pin_overflow; /* coherent mapped */
  OverflowFlag df_ovf;
  DfOvfTracker df_ovf_trk;
  uint64_t df_gen;
  uint64_t steps; /* the steps run: a sequence's taps its last step's (Mc5Seq.step_id) */
  DfBuf d;
  OsmosProbe probe;
  void *probe_arg;
  /* MC5_PROFILE=1: zero-sync wall summary (preserves side=true); MC5_PROFILE=2: per-part sync breakdown (decode + read + DSpark) */
  struct
  {
    int on;
    bool read;
    uint64_t dec_steps, read_steps, seed_calls, draft_calls;
    double dec_wall_s, read_wall_s, seed_wall_s, draft_wall_s;
    double dec_part_s[MC5_PARTS], read_part_s[MC5_PARTS];
  } pf;
  GpuBufs bufs; /* every GPU and pinned buffer of the forward, recorded as made; freed from it */
  OsmosAdapterGpu ad;
};

struct Mc5Seq
{
  GpuBufs bufs;
  Mc5Forward *f;
  KvSeqPages kv; /* its pages in the forward's pool */
  int32_t pos;
  uint32_t back, prompt_end;
  bool broken;
  /* the last step's rows (its taps': positions step_pos0 .., rows step_t0 .. of step step_id), and with a drafter
     each of its layers' key and value rings (df_ring rows, position p at p % df_ring) holding df_lo .. df_pos - 1 */
  int32_t step_pos0;
  uint32_t step_n, step_t0;
  uint64_t step_id;
  float *dk[Q4X_DFLASH_MAX_LAYERS], *dv[Q4X_DFLASH_MAX_LAYERS];
  DfCursor df;
};

/* a step's runs: each sequence's tokens at rows off .. off + len - 1 of the step */
typedef struct Mc5Run
{
  Mc5Seq *s;
  uint32_t off, len;
} Mc5Run;

/* hip_mc5_bufs.c */
bool mc5_alloc(GpuBufs *b, void *p, uint64_t bytes);
bool mc5_pinned(GpuBufs *b, void *p, uint64_t bytes);
bool mc5_mapped(GpuBufs *b, void *host_p, void *dev_p, uint64_t bytes);
AttnCoreDesc mc5_attn_desc(const Mc5Forward *f);
bool mc5_kv_make(Mc5Forward *f, uint32_t kv_tokens, char *err);
bool mc5_bufs_make(Mc5Forward *f, const Q4xDflashGeometry *df_gw, uint64_t df_scratch, char *err);
bool mc5_stream_bufs_make(Mc5Forward *f, char *err);

/* hip_mc5_mat.c */
bool mc5_is_w4a4(const Mc5Forward *f, const GgufTensor *t);
bool mc5_repack_w4a4(Mc5Forward *f, char *err);
bool mc5_mm_takes(const Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols);
bool mc5_attn_x16(const Mc5Forward *f, int l);
bool mc5_attn_all_mm(const Mc5Forward *f, int l);
bool mc5_ffn_x16(const Mc5Forward *f, int l);
bool mc5_dense_all_mm(const Mc5Forward *f, int l);
bool mc5_mat(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y);
bool mc5_mat_ready(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   float *y, bool ready);
bool mc5_mat_ready_on(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                      float *y, bool ready, void *st);
bool mc5_mat_pair(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool *ready);
bool mc5_mat_pair_on(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1,
                     uint32_t rows1, float *y1, const float *x, uint32_t cols, uint32_t n, bool *ready, void *st);
bool mc5_joints_make(Mc5Forward *f);
bool mc5_joint_on(const GpuJoint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts, void *st);
bool mc5_seen(Mc5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints);

/* hip_mc5_layer.c & hip_mc5_moe.c */
bool mc5_layer(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read, bool fuse_out,
               bool head_x16, bool head_rem, bool *tap_done);
bool mc5_moe(Mc5Forward *f, uint32_t n, int l, bool read, bool xq_prepared, const GgufTensor *next_w, float *next_xn,
             bool next_x16, float *tap_dst, uint32_t tap_stride, bool *post_done);
bool mc5_moe_q8(const Mc5Forward *f, int l);
/* true iff decode_experts runs overlapped s2 side stream (shared predicate between residual defer_q8 and mc5_moe) */
static inline bool mc5_moe_side(const Mc5Forward *f, uint32_t n, bool read)
{
  return !read && !f->probe && f->pf.on < 2 && (!f->int4 || n <= MC5_W4_SIDE_TOKENS);
}
uint64_t mc5_read_entries(uint64_t n, const Mc5Geometry *g);
uint64_t mc5_read_slots(uint64_t n, const Mc5Geometry *g);

/* hip_mc5_make.c & hip_mc5_draft_make.c */
bool mc5_experts(Mc5Forward *f, uint64_t budget, char *err);
bool mc5_df_validate(Mc5Forward *f, const Q4xDflash *df, uint32_t window, Q4xDflashGeometry *gw_out,
                     uint64_t *scratch_out, char *err);
bool mc5_df_make(Mc5Forward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, bool q8, char *err);

static inline const void *mc5_dev(const Mc5Forward *f, const GgufTensor *t)
{
  return f->dev[t - f->w->model->tensors];
}
static inline const float *mc5_fv(const Mc5Forward *f, const GgufTensor *t) { return (const float *)mc5_dev(f, t); }
static inline uint32_t mc5_dq_type(const Mc5Forward *f, const GgufTensor *t)
{
  return (f && f->dq_m && t && t >= f->w->model->tensors &&
          (size_t)(t - f->w->model->tensors) < f->w->model->n_tensors)
             ? f->dq_m[t - f->w->model->tensors]
             : 0u;
}
static inline uint32_t mc5_type(const Mc5Forward *f, const GgufTensor *t)
{
  const uint32_t dqt = mc5_dq_type(f, t);
  return dqt ? dqt : t->type;
}

/* MC5_PROFILE=2: time the part just queued to a stream sync (both decode and prefill read steps) */
static inline bool mc5_part(Mc5Forward *f, int k, double *t)
{
  if (f->pf.on < 2)
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = osmos_now_s();
  (f->pf.read ? f->pf.read_part_s : f->pf.dec_part_s)[k] += now - *t;
  *t = now;
  return ok;
}
