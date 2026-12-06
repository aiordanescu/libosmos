/* the mc5 forward's and sequence's insides (hip_mc5_make.c: the forward made; hip_mc5_step.c: its step;
   hip_mc5_layer.c: a layer's blocks; hip_mc5_moe.c: its MoE; hip_mc5_seq.c: a sequence) */
#pragma once
#include <hip/hip_runtime_api.h>
#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/dflash/dflash_core.h"
#include "osmos/q4x/dflash.h"
#include "osmos/mc5/forward.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/moe_route.h"
#include "osmos/run/gpu.h"

#define F sizeof(float)
#define MC5_EXPERT_READERS 12
#define MC5_PARTS 12 /* MC5_PROFILE's parts (hip_mc5_make.c names them) */
#define MC5_JOINT_MAX 4 /* a joint's members at most (q, gate, k, v) */
/* a decode / verify step's tokens up to which its attention writes the output projection's f16 rows itself (fa_dec16's
   side output) - past it they are rounded from att: 0.25.2's bound, a speed choice (the same f16 either way) */
#define MC5_ATT_X16_DECODE 32

/* matrices on one input, for a decode: each type's members one matrix (their rows concatenated at load: a row's sums
   its own, the same bits) and one launch (mv_joint), each member's output its own buffer */
typedef struct Mc5Joint
{
  uint32_t n_runs;
  struct
  {
    uint32_t type, n_mem;
    const void *w;
    uint8_t mem[MC5_JOINT_MAX];
    uint32_t rows[MC5_JOINT_MAX];
  } run[MC5_JOINT_MAX];
} Mc5Joint;

struct Mc5Forward
{
  OsmosLedger *ledger; /* borrowed (Mc5Options'): every allocation of the forward, its sequences and its drafter */
  const Mc5Weights *w;
  uint32_t max_tokens, max_ctx, logit_rows;
  void **dev;     /* the model's dense tensors on the GPU, by index in its table (the routed experts the membrane's) */
  Mc5Joint j_attn[MC5_MAX_LAYERS], j_ffn[MC5_MAX_LAYERS]; /* q, gate, k, v; the shared (or dense) gate and up -
                                                           j_attn's runs unread since 0.25.2 (mm_batch / mat_pair
                                                           take its members), its buffer their layout still */
  void **joints;  /* their concatenated buffers (the record's), n_joints of them */
  uint32_t n_joints;
  bool *in_joint; /* a tensor's device bytes inside a joint (not freed alone) */
  Q4xRope rope;   /* the whole head's, base the file's, plain to the native context */
  void *st;       /* the step's stream */
  void *s2;       /* decode shared-expert side stream (non-blocking), overlapped with routed experts */
  hipEvent_t e_sh_in, e_sh_out;
  void *wait_ev;  /* spin-wait on a decode, a blocking sleep on a read (osmos/run/gpu.h) */
  AttnCore *attn; /* GQA over the paged Q8_0 rows, the value gate: spans on reads, dec16 chunks on decodes */
  float *attn_scratch;
  /* the paged KV: every layer's K and V slabs over one pool's pages */
  KvPool *kv_pool;
  uint64_t kv_bytes;
  bool kv_full;
  void *kc[MC5_MAX_LAYERS], *vc[MC5_MAX_LAYERS];
  /* the routed experts (experts.h): units [MoE layer][expert]; every one resident (whole): their addresses' device
     table [MoE layer][gate, up, down][expert] (route_tok's) and its host copy; else the membrane's per step */
  Experts ex;
  int *xfds;
  bool whole, q8;
  const void **exp_tab, **h_tab;
  const void *(*h_ex)[POOL_PARTS];
  uint64_t fixed_bytes, pinned_bytes;
  /* a read's routing on the host (moe_route) and the MoE tables' staging */
  uint32_t *h_estart, *h_by, *h_run;
  int32_t *h_sidx, *h_rgidx, *h_rhidx, *h_rcnt;
  uint64_t *rkey;
  MoeEntry *h_ent;
  uint8_t *moe_build, *moe_pin, *moe_dev;
  uint64_t moe_cap;
  int32_t *pin_idx;
  float *pin_w;
  /* the read math's f16 inputs (the widest matrix input, x16_rows rows), the experts' gathered slots, f16's
     overflow and the router's fault (one buffer: fault = overflow + 1), read with one copy */
  void *x16, *xe16;
  uint32_t x16_rows;
  int32_t *overflow, *fault, *pin_flags;
  OverflowFlag ovf;
  /* a step's buffers (max_tokens rows) */
  int32_t *tok, *pin_tok;
  float *h, *xn, *y, *q, *gate, *k, *v, *qr, *kr, *att;
  float *ga, *up, *act, *logit_r, *wtok, *xg, *eg_g, *eg_u, *eg_h, *eg_y, *wsel, *sh;
  int8_t *xq, *hq; /* a decode's int8 experts: rows rounded, codes and block scales */
  float *xqd, *hqd;
  int32_t *idx, *gidx, *sidx, *cnt, *xrow;
  void **wptr;
  float *hk, *xf, *logits, *pin_logits; /* the kept rows' residuals, final norm, logits */
  int32_t *slot, *ids;
  void *argmax;
  uint32_t rows;
  mc5_tap_fn tap;
  void *tap_arg;
  /* DSpark (Mc5Options' dspark), or none: its tensors on the device (its file's table), its taps' rows of every step
     ([token][n_taps][n_embd]), a layer's place among them (-1 none), the core's buffers, a sequence's ring rows */
  const Q4xDflash *df;
  void **df_dev;
  uint32_t *df_type; /* each drafter tensor's type as held (Mc5Options' dspark_q8: its matrices' Q8_0) */
  float *taps;
  int tap_of[MC5_MAX_LAYERS];
  uint32_t df_ring, df_window;
  uint64_t df_bytes; /* actual device bytes of the drafter's tensors (BF16 or Q8_0) */
  int32_t *df_overflow, *df_pin_overflow;
  OverflowFlag df_ovf;
  uint64_t steps; /* the steps run: a sequence's taps its last step's (Mc5Seq.step_id) */
  DfBuf d;
  OsmosProbe probe;
  void *probe_arg;
  /* MC5_PROFILE=2 (Hy4's HY4_PROFILE's way): a decode step's parts, each timed to a stream sync (the syncs' own cost
     in them), summed - printed at destroy */
  struct
  {
    int on;
    bool read;
    uint64_t steps;
    double part_s[MC5_PARTS];
  } pf;
  GpuBufs bufs; /* every GPU and pinned buffer of the forward, recorded as made; freed from it */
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
  int32_t df_lo, df_pos;
};

/* a step's runs: each sequence's tokens at rows off .. off + len - 1 of the step */
typedef struct Mc5Run
{
  Mc5Seq *s;
  uint32_t off, len;
} Mc5Run;

bool mc5_alloc(GpuBufs *b, void *p, uint64_t bytes);
bool mc5_pinned(GpuBufs *b, void *p, uint64_t bytes);
/* y = W x for n tokens, a decode's and a read's alike: the matrix cores where mm takes the type and shape (x's f16
   already in f->x16 when ready), else the matvec */
bool mc5_mat(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y);
bool mc5_mat_ready(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   float *y, bool ready);
bool mc5_mat_pair(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool *ready);
bool mc5_attn_x16(const Mc5Forward *f, int l);
bool mc5_ffn_x16(const Mc5Forward *f, int l);
bool mc5_moe_q8(const Mc5Forward *f, int l);
/* a named step to the probe, the stream waited for: true without one */
bool mc5_seen(Mc5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints);
/* layer l's blocks on the step's residual h, its input normed into xn before (the layer's attention norm) and the
   next layer's attention norm (or none past the last) into xn after */
bool mc5_layer(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read);
/* the MoE layer's router, routed experts and shared expert on xn, their sum into y */
bool mc5_moe(Mc5Forward *f, uint32_t n, int l, bool read);
uint64_t mc5_read_entries(uint64_t n, const Mc5Geometry *g);
uint64_t mc5_read_slots(uint64_t n, const Mc5Geometry *g);
bool mc5_experts(Mc5Forward *f, uint64_t budget, char *err);
/* every layer's joints made (hip_mc5_layer.c); a joint's launches over n tokens of x, member m's output into dsts[m] */
bool mc5_joints_make(Mc5Forward *f);
bool mc5_joint_on(const Mc5Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts, void *st);
/* the drafter made (hip_mc5_draft.c): its taps checked against these layers, its file uploaded, its buffers */
bool mc5_df_make(Mc5Forward *f, const Q4xDflash *df, uint32_t window, bool q8, char *err);

static inline const void *mc5_dev(const Mc5Forward *f, const GgufTensor *t)
{
  return f->dev[t - f->w->model->tensors];
}
static inline const float *mc5_fv(const Mc5Forward *f, const GgufTensor *t) { return (const float *)mc5_dev(f, t); }

#include <time.h>
static inline double mc5_now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
/* MC5_PROFILE=2, a decode's step: the part just queued, to a sync, into its sum (the GPU's event times read 0 on this
   box: its timestamps unread, rocprofv3's too) */
static inline bool mc5_part(Mc5Forward *f, int k, double *t)
{
  if (f->pf.on < 2 || f->pf.read)
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = mc5_now();
  f->pf.part_s[k] += now - *t, *t = now;
  return ok;
}
