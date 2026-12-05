/* the hy4 forward's and sequence's insides (hip_hy4_make.c: the forward made; hip_hy4_step.c: its step; hip_hy4_layer.c: a
   layer's blocks; hip_hy4_seq.c: a sequence) */
#pragma once
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/moe_route.h"

#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include <stdbool.h>
#include <stdint.h>
#include <time.h>

#include "osmos/hy4/forward.h"
#include "osmos/mem/rowread.h"
#include "osmos/mem/rowstream.h"
#include "osmos/model/engram.h"
#include "osmos/gpu/overflow.h"
#include "osmos/run/gpu.h"

#define F sizeof(float)
#define HY4_ROW_THREADS 64  /* the Engram rows' readers (rowread's threads): a cold prompt step's ~50,000 random rows SSD-bound - 64 deep (8: 305 ms a 1,024-token step on wiki, 153 on code; 32: 124 / 92; 64: 71 on code) */
#define HY4_MAX_HEADS 128   /* a layer's heads at most (the per-head tables' room) */
#define HY4_STATE_HISTORY 2 /* the tokens before the position a saved state keeps (a trigram's) */
#define HY4_SCORE_ROWS 256 /* the indexer's score scratch's tokens: a longer run's selection in sub-batches of these (a
                              block a token, the same bits) */
#define HY4_DFLY_KEEP (HY4_MAX_BACK + 1) /* a step's last rows whose drafting snapshot a sequence keeps (a verify's) */

/* matrices that read the same input (a layer's normed attention or FFN input), for a one-token step: each type's
   members one matrix (their rows concatenated at load: a row's sums its own, the same bits) and one launch, every
   member's output at its offset of one buffer */
#define HY4_JOINT_MAX 6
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
  } run[HY4_JOINT_MAX];
  uint32_t off[HY4_JOINT_MAX]; /* member k's output offset (members in the builder's order) */
} Hy4Joint;

struct Hy4Forward
{
  OsmosLedger *ledger; /* borrowed (Hy4Options'): every allocation of the forward, its sequences and its drafter */
  const Hy4Weights *w;
  uint32_t max_tokens, max_ctx, logit_rows, ring; /* ring: a sliding layer's rows (its window, a step, the reach) */
  bool kv8;                                       /* MLA's cache rows Q8_0 (Hy4Options' kv_f32 not set) */
  bool skip_output;                               /* skip uploading BF16 output.weight when head_q8 replaces it */
  void *head8;                                    /* Hy4Options' head_q8: the head's Q8_0 copy (NULL: the file's) */
  const void **kb_tab, **vb_tab;                  /* a read's k_b / v_b: each layer's heads' matrices (mm_group's) */
  uint32_t *kb_yo, *vb_yo, *head_xo;              /* a head's y offsets and per-chunk packed x16 offsets */
  int32_t *hcnt;                                  /* every head's token count (a chunk's) */
  void *wait_ev;                                  /* spin-wait event for streamed decode_tables */
  uint32_t kring;    /* a sparse layer's token keys a ring of this many (a step's, a pool's and the reach: a key is
                        read only when its group completes) */
  void **dev;                                     /* the model's tensors on the GPU, by index in its table */
  float *fn_attn[HY4_MAX_LAYERS], *fn_ffn[HY4_MAX_LAYERS], *fn_out; /* iHC's mixes, F32 (the file's, or decoded) */
  float *freqs_swa, *freqs_sparse;                                  /* the ropes' frequencies */
  /* Engram: the hash, the table's file, its rows' bytes and each Engram layer's first row; a step's offsets, rows */
  Engram *eg;
  int eg_fd;
  uint64_t eg_row_bytes, eg_first[HY4_MAX_ENGRAM];
  Rowread *eg_read;
  uint64_t *eg_off;  /* host: the step's rows' offsets, layer-major */
  uint8_t *eg_stage; /* pinned: the rows read */
  RowStream eg_rs;   /* the step's rows read under the GPU's work (eg_read, eg_fd, eg_off, eg_stage): an Engram
                        layer's batch at a time, the next issued as one is waited for */
  uint32_t eg_n;     /* the step's tokens (each Engram layer's batch n x cols rows) */
  void *eg_raw;      /* device: the rows as stored */
  float *eg_rows;    /* device: the rows decoded ([layer][token][cols][dim]) */
  /* a step's buffers */
  float *h, *xn, *y, *post;            /* the streams, a sublayer's input, its output, iHC's post */
  float *hcs;                          /* iHC's dots' slices (hy4_hc_scratch) */
  void *table;                         /* MLA's per-head matvecs' table (hy4_mla_table_bytes) */
  float *attn_part;                    /* MLA's attention's partials (attn_core_scratch: the layers' cores borrow it) */
  AttnCore *mla[HY4_MAX_LAYERS];       /* a layer's MLA attention (a sliding one's window and ring, a sparse one's groups) */
  /* the read math's: the f16 activations an mm reads (MM_MAX_TOKENS of the widest input), the experts' gathered
     slots, f16's overflow; the experts' read tables (mm_group's: entries, slots) */
  void *x16, *xe16;
  int32_t *overflow;
  OverflowFlag ovf; /* the flags' reset (osmos/gpu/overflow.h): owed when one failed */
  void *st;                   /* the step's stream (every launch) */
  Hy4Joint j_attn[HY4_MAX_LAYERS], j_ffn[HY4_MAX_LAYERS];
  float *jo_attn, *jo_ffn;    /* their outputs (a token's) */
  void **joints;              /* the concatenated matrices (freed whole), n_joints of them */
  uint32_t n_joints;
  bool *in_joint;             /* a tensor's device bytes inside one (not freed alone) */
  int32_t *fault;             /* a decode's routing saw a pick out of range or twice (route_tok): the step refused */
  int32_t *pin_flags;         /* overflow and fault (one buffer on the GPU: fault = overflow + 1) read with one copy */
  int32_t *h_rgidx, *h_rhidx, *h_rcnt; /* moe_route's slot scratch and the step's entry counts (host) */
  uint64_t *rkey;             /* the entries' sort keys (count, then build order) */
  /* the routed experts behind the membrane (experts.h): units [MoE layer][expert], a MoE layer l - n_dense; their own
     O_DIRECT descriptors; every one resident (whole): their addresses' device table [MoE layer][gate, up, down][expert]
     (route_tok's), else decode's tables the host's; the fixed bytes (GPU memory before them) and their pinned */
  Experts ex;
  int *xfds;
  bool whole;
  /* HY4_PROFILE set: a step's wall time and its Engram read's parts, summed - printed at destroy; HY4_PROFILE=2 also
     a layer's parts, each timed to a stream sync (the syncs' own cost in them) */
  struct
  {
    int on;
    bool read;        /* the step a prompt's (its parts not timed) */
    uint64_t dsteps;  /* the decode steps (the parts' divisor) */
    uint64_t drafts;  /* the drafts (hy4_seq_draft's calls: its parts' divisor) */
    double part_s[32]; /* hy4_layer's: Engram's update, iHC before attention, attention, iHC before the FFN, experts,
                         the dense FFN; then the embedding and the head (launches'); then attention's own parts
                         (its projections in, q_b, the kv rows and q's absorption, the indexer, the MLA attention, the
                         values' absorption, the projection out) */
    uint64_t steps, tokens, rows, bytes;
    double step_s, rowread_s, copy_s; /* the whole step; the rows' preads; their copy to the GPU and decode */
  } pf;
  const void **exp_tab, **h_tab;        /* (h_tab: its host copy, a read's) */
  const void *(*h_ex)[POOL_PARTS];      /* a step's runs' experts' addresses (n_experts of them) */
  uint64_t fixed_bytes, pinned_bytes;
  /* a read's routing (moe_route): the sort's scratch (n_experts + 1), each sorted row's pick, the runs' expert /
     start / count / slot0 (4 x n_experts), the entries (moe_entries) */
  uint32_t *h_estart, *h_by, *h_run;
  MoeEntry *h_ent;
  uint8_t *moe_build, *moe_pin, *moe_dev; /* compact MoE routing staging (cached host, pinned host, device) */
  uint64_t moe_cap;
  int32_t *pin_idx;           /* pinned D2H router picks (n * K) */
  float *pin_w;               /* pinned D2H router weights (n * K) */

  float *qr, *qres, *q, *kva, *gt, *qa, *olat, *ao, *out;
  float *ixk, *ixkn, *ixq, *ixw, *scores; /* the indexer (ixkn: the step's keys normed, before their rows) */
  void *ix_spread;                        /* its spread selection's scratch (hy4_ix_spread_bytes): the forward's own */
  int32_t *sel, *n_sel;
  float *emb, *ekv;                    /* Engram's projection's input and output */
  float *ga, *up, *act;                /* the MLPs */
  float *logit_r, *wtok, *rin, *xg, *eg_g, *eg_u, *eg_h, *eg_y, *wsel, *rsum, *sh;
  /* a decode's experts over int8 inputs (q8_experts; q8 set): rin's rows and eg_h's rounded, codes and block scales */
  bool q8;
  int8_t *xq, *hq;
  float *xqd, *hqd;
  int32_t *idx, *gidx, *sidx, *cnt, *xrow; /* the router's picks; the experts' order and back; mv_group_tok's table */
  void **wptr;                             /* mv_group_tok's matrices (device), a table of three */
  int32_t *h_sidx; /* moe_route's row scratch (host) */
  int32_t *tok, *pos, *pin_tok, *pin_pos;
  float *hx, *logits, *pin_logits;
  int32_t *slot, *ids, *argmax;
  uint32_t rows;
  hy4_tap_fn tap;
  void *tap_arg;
  OsmosProbe probe; /* hy4_forward_probe's (NULL: none) */
  void *probe_arg;
  struct Hy4Dfly *dfly;                /* DFly2, when loaded (hip_hy4_draft.c) */
  int dfly_slot[HY4_MAX_LAYERS];       /* a target layer's draft layer reading it, -1 none */
  KvPool *kv_pool;                     /* shared physical page pool for sparse layers' MLA cache & indexer groups */
  uint32_t kv_tokens, kv_pages;
  uint64_t kv_bytes;
  bool kv_full;
  void *cache_pool[HY4_MAX_LAYERS];    /* sparse layers (!g->sliding[l]): kv_pages * KV_PAGE_TOKENS * row_bytes */
  float *groups_pool[HY4_MAX_LAYERS];  /* sparse layers (!g->sliding[l]): kv_pages * (KV_PAGE_TOKENS / ix_pool) * ix_dim */
  GpuBufs bufs; /* every GPU and pinned buffer of the forward, recorded as made (hy4_alloc, the step's want[]) -
                   freed from the record at its destroy, the last made first */
};

struct Hy4Seq
{
  GpuBufs bufs; /* its GPU buffers, recorded as made (its forward's ledger's) */
  Hy4Forward *f;
  KvSeqPages kv; /* logical-to-physical page map into f->kv_pool (sparse layers' MLA cache & indexer groups) */
  int32_t pos;
  uint32_t back, prompt_end;
  bool broken;
  int32_t *tokens;              /* host: every token so far (the n-grams' history) */
  float *cache[HY4_MAX_LAYERS]; /* sliding layers' MLA rings only (NULL for sparse layers: f->cache_pool) */
  float *keys[HY4_MAX_LAYERS];  /* sparse layers' token keys (O(1) ring of f->kring rows) */
  /* DFly2's snapshot of the last step's last rows (positions dpos0 .. dpos0 + dkeep - 1): each draft layer's target
     picks ([HY4_DFLY_LAYERS][HY4_DFLY_KEEP][top] and their counts) and the head's normed input (dhid_ok: kept) */
  int32_t *dsel, *dn;
  float *dhid;
  int32_t dpos0;
  uint32_t dkeep;
  bool dhid_ok[HY4_DFLY_KEEP];
};

/* a step's runs: each sequence's tokens at rows off .. off + len - 1 of the step */
typedef struct Hy4Run
{
  Hy4Seq *s;
  uint32_t off, len;
} Hy4Run;

/* a GPU buffer, or a pinned host one, recorded in b (its ledger's: the forward's, a sequence's or the drafter's
   record - each freed from it at its owner's destroy) */
bool hy4_alloc(GpuBufs *b, void *p, uint64_t bytes);
bool hy4_pinned(GpuBufs *b, void *p, uint64_t bytes);
/* y = W x for n tokens (W the tensor on the GPU, any type the matvec reads): a token's sums its own */
bool hy4_mat(Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read);
/* a read's two matrices on one x (t1 NULL: one) - one launch where mm takes both, x's f16 made once a run of them
   (ready: f->x16 holds x's; in and out); else each hy4_mat's. every matrix's sums its own: the same bits */
bool hy4_mat_pair(Hy4Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready);
/* the step's Engram rows read and decoded (f->eg_rows), the runs' tokens already in their sequences' histories */
bool hy4_engram_offsets(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n);
bool hy4_engram_layer(Hy4Forward *f, int e, uint32_t n);
/* layer l's blocks on the step's streams */
bool hy4_layer(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, bool read);
/* a joint's launches over a token's x into out (its members at their offsets), or n tokens into each member's buffer */
bool hy4_joint(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, float *out);
bool hy4_joint_n(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts);

/* y = W x for a matrix by its pointer and type (hy4_mat's math) */
bool hy4_mat_raw(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                 float *y, bool read);
/* a BF16 tensor's values as F32 on the host (read from its file; NULL on failure), an F32 matrix [rows][cols] as Q8_0
   on the GPU (ggml's rounding) - hip_hy4_draft.c's */
bool hy4_q8_up(GpuBufs *b, const float *x, uint64_t rows, uint32_t cols, void **dev);
/* DFly2's weights and buffers freed (hip_hy4_draft.c; none loaded: nothing) */
void hy4_dfly_free(Hy4Forward *f);
uint64_t hy4_dfly_bytes(const Hy4Forward *f); /* what DFly2 holds (its record): 0 none */
bool hy4_dfly_load(Hy4Forward *f, const char *path, bool q8, char err[OSMOS_ERR]); /* Hy4Options' dfly: create's */

/* the latent MoE (hip_hy4_moe.c): the router, the experts (the matvecs, or read: the matrix cores), the shared
   expert, the combine norm - into f->y */
bool hy4_moe(Hy4Forward *f, uint32_t n, int l, bool read);
/* the read tables' room: entries and slots for n tokens */
uint64_t hy4_read_entries(uint64_t n, const Hy4Geometry *g);
uint64_t hy4_read_slots(uint64_t n, const Hy4Geometry *g);

static inline const void *hy4_dev(const Hy4Forward *f, const GgufTensor *t)
{
  return f->dev[t - f->w->model->tensors];
}
static inline const float *hy4_fv(const Hy4Forward *f, const GgufTensor *t) { return (const float *)hy4_dev(f, t); }

/* hip_hy4_resident.c's, for hip_hy4_make.c */
bool hy4_as_f32(Hy4Forward *f, const GgufTensor *t, float **out);
bool hy4_engram_reader(Hy4Forward *f, const int *fds, char *err);
bool hy4_experts(Hy4Forward *f, uint64_t budget, char *err);
bool hy4_freqs(Hy4Forward *f, float base, uint32_t dim, float **out);
bool hy4_joints_make(Hy4Forward *f, uint32_t *most);
bool hy4_upload(Hy4Forward *f, char *err);

/* a monotonic clock in seconds (HY4_PROFILE's) */
static inline double hy4_now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* HY4_PROFILE=2: the part just queued, to a sync, into its sum */
/* a named step to the probe, the stream waited for: true without one; false when the wait fails */
bool hy4_seen(Hy4Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints);
static inline bool hy4_part_done(Hy4Forward *f, int k, double *t)
{
  if (f->pf.on < 2)
    return true;
  if (f->pf.read != (f->pf.on > 2))  /* the steps timed: a decode's (2), a prompt's (3) - never both, so no
                                         unsynced part of the other kind lands in a timed one */
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = hy4_now();
  f->pf.part_s[k] += now - *t, *t = now;
  return ok;
}

/* HY4_PROFILE=2: a draft's part (hy4_seq_draft's), to a sync, into its sum (whatever the last step) */
static inline bool hy4_draft_part(Hy4Forward *f, int k, double *t)
{
  if (f->pf.on < 2)
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  const double now = hy4_now();
  f->pf.part_s[k] += now - *t, *t = now;
  return ok;
}
