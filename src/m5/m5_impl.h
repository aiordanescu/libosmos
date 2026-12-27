/* Mistral 5 (general.architecture = "mistral5") internal forward and sequence definitions */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "osmos/cpu/lane.h"
#include "osmos/gpu/bands.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/graph.h"
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/m5_down.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/m5_fuse.h"
#include "osmos/gpu/mat_dispatch.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/step_common.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/m5/forward.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/mem/tier.h"
#include "osmos/model/moe_route.h"
#include "osmos/model/qtype.h"
#include "osmos/run/adapter_gpu.h"
#include "osmos/run/gpu.h"

/* m5 enables WMMA matrix cores for BF16 as well as QTYPE_MM types (MXFP8, MXFP4, etc.) */
#define M5_TYPE_W4A4 0x7FFFF001u
static inline bool m5_mm_known(uint32_t type) { return type == QTYPE_BF16 || mm_known(type); }

#define M5_F sizeof(float)
#define M5_RING_SLOTS (M5_MAX_BACK + 1u) /* 9 ring slots for GDP rollback */
#define M5_MV_TOKENS 8u /* <= 8 tokens uses decode path; > 8 uses WMMA prefill */
#define M5_CPU_MAX_TOKENS 64u /* max decode/verify tokens for CPU-offload lane (covers S=8 drafted verify) */
#define M5_CPU_MAX_ROWS 512u  /* max decode/verify (token * topk) rows for CPU-offload lane */
#define M5_PIPE_MIN_TOK 1920u /* min tokens for 2-GPU causal micro-batch pipelined prefill (full 2K steps) */
#define M5_PIPE_MAX_CHUNKS 2u /* 2 causal micro-batches (1024+ tok/chunk) minimize MXFP4 weight re-reads */

typedef struct M5CpuGpuTab
{
  const void *wg[M5_CPU_MAX_ROWS], *wu[M5_CPU_MAX_ROWS];
  int32_t cnt[M5_CPU_MAX_ROWS], xrow[M5_CPU_MAX_ROWS];
  int32_t gidx[M5_CPU_MAX_ROWS], sidx[M5_CPU_MAX_ROWS];
  float wsel[M5_CPU_MAX_ROWS];
  int32_t cpu_row[M5_CPU_MAX_ROWS];
} M5CpuGpuTab;
#define M5_IX_SCORE_CAP_BYTES (128ull << 20)
#define M5_ATTN_SCR_CAP_BYTES (512ull << 20)

/* F32 device pointers for one decoder block's 1D norms/scales/conv weights (dequantized from BF16 if needed) */
typedef struct M5LayerF32
{
  const float *attn_norm, *attn_res_read, *attn_res_write, *attn_res_ret;
  const float *gdp_qkv_conv, *gdp_a_log, *gdp_dt_bias, *gdp_o_norm;
  const float *ix_q_norm_w, *ix_q_norm_b, *ix_k_norm_w, *ix_k_norm_b;
  const float *ffn_norm, *ffn_res_read, *ffn_res_write, *ffn_res_ret;
  const float *sc_res_read, *sc_norm, *router_bias, *lat_norm;
} M5LayerF32;

/* F32 device pointers for inline MTP layer */
typedef struct M5MtpF32
{
  const float *norm_e, *norm_h, *output_norm, *attn_norm, *ffn_norm;
  const float *ix_q_norm_w, *ix_q_norm_b, *ix_k_norm_w, *ix_k_norm_b;
  const float *sc_norm, *router_bias, *lat_norm;
} M5MtpF32;

/* A decode's routed experts, of at most MV_MAX_TOKENS rows: apart from the phases' arena, as they are live beside the
   mixer's (base NULL: not made) */
typedef struct M5FewBufs
{
  uint8_t *base;
  float *logit, *rin, *wsel, *xqd, *hqd, *eg_y;
  int32_t *gidx, *sidx, *cnt, *xrow;
  void **wptr;
  int8_t *xq, *hq;
} M5FewBufs;

/* What a MoE block's mixer takes along in its launches, and what it leaves for the experts' */
typedef struct M5Ride
{
  MvSlab in;        /* router + lat_down: beside the mixer's inputs */
  M5RouteFew route; /* beside the mixer's next launch */
  MvSlab out;       /* the mixer's output projection, left by the mixer for the experts' up */
  MvOut in_to[2], out_to[1];
} M5Ride;

/* the target head by need (hip_m5_head.c): its Q4_0 copy and bounds (NULL: every row the full head's, in the step) */
typedef struct M5Head
{
  void *q4, *slab, *bounds, *scratch; /* q4: mtp_head itself when that is every row (mtp_bands) */
  uint8_t *best;               /* [M5_HEAD_MAX_ROWS][V / BANDS_IDS] a screened row's picks (mtp_bands, else NULL) */
  uint32_t rows;               /* the last step's kept rows left to their readers, or 0 */
  float have[M5_HEAD_MAX_ROWS]; /* a row's scores so far: HEAD_NONE, HEAD_ROUGH, the margin it is exact to (inf: all) */
} M5Head;

struct M5Forward
{
  OsmosLedger *ledger;
  const M5Weights *w;
  uint32_t max_tokens, max_ctx, logit_rows, x16_tokens, lanes;
  uint32_t d_conv;        /* GDP conv channels: H*K + H*P*K + H*P*V = 11264 */
  uint32_t ix_chunk;      /* max tokens per m5_dsa_ix_select chunk */
  uint32_t attn_chunk;    /* max tokens per m5_dsa_attn chunk (caps split-K scratch <= M5_ATTN_SCR_CAP_BYTES) */
  bool down_planes; /* every live expert, drafter included, has its down in value planes */
  bool whole, q8, kv_full, has_mtp, draft_depth, vision, kv_q4, is_discrete;
  M5KvFmt kv_fmt, mtp_kv_fmt;
  bool int4, int4_dense, w4a4_experts;
  uint8_t *w4_m, *w4_ov;
  int64_t w4_dense_delta;
  OsmosDenseQuant dq_mode;
  const OsmosCalib *dq_calib; /* borrowed only during resident upload */
  uint64_t calib_id;
  bool has_calib;
  uint32_t *dq_m, *dq_ov;
  GpuDqStats dq_stats;
  uint8_t *w4_q, *w4_hq;
  float *w4_sx, *w4_hsx;
  int32_t *w4_gidx, *w4_cnt, *w4_xrow;
  const void **w4_wptr;
  uint32_t mtp_depth;
  uint64_t identity;
  OsmosAdapterGpu ad;

  void *st;
  void *wait_ev;
  void **dev, **ov_dev; /* per-GgufTensor device pointers (model + optional overlay) */
  bool *in_joint, *in_joint_ov;
  void *j_gdp[M5_MAX_LAYERS];    /* concatenated [gdp_qkv, gdp_o_gate, gdp_decay, gdp_beta] (indexed by gdp_idx) */
  void *j_gdp_qo[M5_MAX_LAYERS]; /* concatenated [gdp_qkv, gdp_o_gate] when 4-way join splits on precision */
  void *j_gdp_db[M5_MAX_LAYERS]; /* contiguous [gdp_decay, gdp_beta] (H + H*P rows) for prefill WMMA & decode */
  void *j_dsa[M5_MAX_LAYERS]; /* concatenated [q, k, v] (indexed by dsa_idx) */
  void *j_moe[M5_MAX_LAYERS]; /* concatenated [router, lat_down] when same qtype (indexed by moe_idx) */
  void *j_mtp_dsa, *j_mtp_moe;
  void *mtp_head;         /* quantized draft-only lm_head: [mtp_prefix, D], or every row with mtp_bands */
  uint32_t mtp_prefix;    /* the draft row: the first mtp_prefix ids, */
  uint32_t mtp_bands;     /* then one candidate a band past them (osmos/gpu/bands.h; 0: none) */
  uint32_t mtp_head_type; /* QTYPE_Q4_0 or QTYPE_Q8_0 (0 = use full w->output) */
  M5Head head;
  M5LayerF32 lf[M5_MAX_LAYERS];
  M5MtpF32 mf;
  const float *out_norm_f, *out_res_read_f;

  /* Persistent step buffers (live across sublayers / after step) */
  float *R;          /* [max_tokens][S][D] wide residual streams */
  float *xn;         /* [max_tokens][D] active normalized input */
  float *x_sc;       /* [max_tokens][D] pre-mixer shortcut MoE input */
  float *h_out;      /* [max_tokens][D] post-output-norm hidden states (for head & MTP seeding) */
  float *logits;     /* [logit_rows][V] device logits */
  float *pin_logits; /* lazy pinned host mirror for m5_logits */
  int32_t *slot, *ids, *pin_ids;
  void *argmax;

  /* Step controls: mapped host/device on unified APUs; pinned + VRAM mirror on discrete GPUs */
  uint8_t *pin_ctrl, *dev_ctrl;
  uint64_t ctrl_bytes;
  int32_t *pin_tok, *tok;
  uint32_t *pin_seq_of, *seq_of;
  uint32_t *pin_pos_of, *pos_of;
  uint32_t *pin_tok_off, *tok_off;
  uint32_t *pin_tok_len, *tok_len;
  int32_t *pin_pos0, *pos0;
  const int32_t **pin_pages, **d_pages;
  float **pin_conv_ptrs, **d_conv_ptrs; /* [n_gdp][M5_MAX_RUNS] per-layer seq conv state ptrs */
  float **pin_ssm_ptrs, **d_ssm_ptrs;   /* [n_gdp][M5_MAX_RUNS] per-layer seq ssm state ptrs */
  int32_t *pin_flags, *overflow, *fault;
  uint32_t *run_live_h, *run_live_d;
  OverflowFlag ovf;

  /* Optional vision span staging & last-step span metadata (for multimodal MTP seeding) */
  float *vis_dev;
  uint64_t vis_cap_rows;
  struct M5StepSpan *last_spans;
  uint32_t last_n_spans, last_spans_cap;
  int32_t *last_tok; /* [max_tokens] host copy of last step's tokens (for MTP seeding) */
  uint64_t step_id;
  bool last_read;
  bool stream_idle; /* true once f->st is known synchronized; skips redundant drains on sequential rollbacks */

  /* Phase-aliased device scratch arena */
  uint8_t *scratch;
  uint64_t scratch_bytes;
  void *x16; /* active x16 pointer set per phase */

  /* Phase: Head */
  float *hx;
  void *x16_head;

  /* Phase: GDP */
  float *gdp_qkv_in, *gdp_qkv_out, *gdp_z, *gdp_decay, *gdp_beta, *gdp_o, *gdp_og, *gdp_out;
  void *x16_gdp;

  /* Phase: DSA (also used by MTP) */
  float *dsa_q, *dsa_k, *dsa_v, *dsa_ik, *dsa_iw, *dsa_iqn, *dsa_iq, *dsa_iq_deq, *dsa_iw_sc, *dsa_ao, *dsa_out;
  int32_t *dsa_sel, *dsa_npick;
  void *dsa_ix_scr, *dsa_attn_scr, *x16_dsa;
  uint64_t dsa_ix_scr_bytes, dsa_attn_scr_bytes;

  /* Phase: Dense FFN */
  float *ff_u, *ff_a, *ff_o;
  void *x16_dense;

  /* Phase: Shortcut Latent MoE (also used by MTP) */
  float *sh_u, *sh_a, *sh_o, *logit_r, *wtok, *rin, *wsel, *rnorm, *out_moe;
  float *eg_u, *eg_h, *eg_y, *xg;
  int8_t *xq, *hq;
  float *xqd, *hqd;
  int32_t *idx, *gidx, *sidx, *cnt, *xrow;
  void **wptr;
  void *x16_moe, *xe16, *x16_mtp;
  uint8_t *moe_dev;
  uint64_t moe_dev_cap;

  /* A decode's MoE beside its mixer (hip_m5_fuse.c) */
  M5FewBufs few;
  M5Ride *ride; /* the running block's (NULL: its launches are apart) */

  /* Phase: MTP input/residual & top-1 confidence readback */
  float *mtp_h, *mtp_e, *mtp_cat, *mtp_x, *mtp_tmp;
  float *mtp_in_h, *mtp_out_h; /* [M5_MAX_RUNS][D] chained draft hidden ping-pong */
  int32_t *mtp_id_host, *mtp_id_dev;
  float *mtp_p_host, *mtp_p_dev;
  void *mtp_top_scr;

  /* Streamed-MoE host/pinned buffers (allocated ONLY when !f->whole) */
  MoeHostScratch moe_sc;
  uint64_t moe_cap;
  int32_t *pin_gidx;

  /* Routed experts behind membrane (trunk n_moe slots + optional MTP slot n_moe) */
  Experts ex;
  int *xfds;
  const void **exp_tab, **h_tab;
  const void *(*h_ex)[POOL_PARTS];
  uint32_t n_moe_slots;
  uint32_t *picks_d;   /* [n_moe_slots * E] device pick counters (when whole) */
  uint64_t *picks_all; /* [n_moe_slots * E] host cumulative pick counters */
  uint64_t fixed_bytes, pinned_bytes, repack_extra;

  /* Shared paged KV + indexer K pool (n_dsa trunk layers + optional 1 MTP layer) */
  KvPool *kv_pool;
  uint64_t kv_bytes;
  uint64_t kv_page_stride, ix_page_stride, mtp_kv_page_stride;
  uint8_t *kv_pool_dev[M5_MAX_LAYERS]; /* indexed by dsa_idx [0..n_dsa-1] */
  uint8_t *ix_pool_dev[M5_MAX_LAYERS]; /* indexed by dsa_idx [0..n_dsa-1] */
  uint8_t *mtp_kv_pool, *mtp_ix_pool;

  uint32_t rows, kept_rows;
  OsmosProbe probe;
  void *probe_arg;
  m5_tap_fn tap;
  void *tap_arg;
  GpuBufs bufs;

  /* Per-stage GPU Graph cache for decode (whole=yes, !read; dense ix_bucket=0 and power-of-2 sparse buckets) */
#define M5_GRAPH_CAP 64
  struct M5GraphEntry
  {
    uint32_t k0, k1, k2, ix_bucket, hits;
    bool flag;
    void *exec; /* hipGraphExec_t */
  } graphs[M5_GRAPH_CAP], mtp_graphs[M5_GRAPH_CAP];
  uint32_t n_graphs, n_mtp_graphs;
  /* a capture or instantiate refused once: this stage runs eagerly from then on (the same kernels, the same bits) */
  bool graphs_off;

  /* Multi-GPU pipeline layer split (single-GPU: is_primary=is_last=true, layer_lo=0, layer_hi=n_layers, n_stages=1) */
  int device_id;
  int layer_lo, layer_hi;
  bool is_primary, is_last;
  uint32_t moe_slot_base, mtp_moe_slot;
  uint32_t n_stages;
  struct M5Forward *stages[OSMOS_MAX_GPUS];
  float *h_bounce_R, *h_bounce_h;
  struct M5PipeWorker *pipe; /* persistent stage-1 worker thread for 2-GPU pipelined prefill (NULL unless n_stages==2) */
  OsmosLedger *stage_ledger;
  uint64_t stage_moe_bytes;

  /* Optional CPU-offload lane for Tier-1 pinned-RAM routed experts on discrete GPUs (--cpu-threads N) */
  int cpu_threads;
  CpuLane *cpu;
  uintptr_t ram_lo, ram_hi;
  uint32_t cpu_max_tokens, cpu_max_rows, cpu_value;
  float cpu_frac; /* fraction of routed experts in Tier-1 host RAM [0..1] */
  int32_t *cpu_idx, *cpu_idx_d;
  float *cpu_wtok, *cpu_wtok_d, *cpu_rin, *cpu_rin_d, *cpu_logit_r;
  int8_t *cpu_xq_d;
  float *cpu_xqd_d;
  float *cpu_x, *cpu_w;
  float *cpu_y, *cpu_y_dev;
  uint32_t *cpu_seq, *cpu_seq_dev;
  CpuLaneExpert *cpu_e;
  M5CpuGpuTab *cpu_tab_h, *cpu_tab_d;
  uint8_t *cpu_slot; /* [n_moe_slots]: true iff slot supports CPU Q8 and has >= 1 Tier-1 RAM expert */
};

struct M5Seq
{
  GpuBufs bufs;
  M5Forward *f;
  KvSeqPages kv;
  int32_t pos;          /* committed trunk token count (0 = empty; last token at pos - 1) */
  int32_t mtp_pos;      /* committed MTP KV slot count (synchronized to pos - 1 by m5_mtp_seed_all) */
  int32_t mtp_pend_pos; /* trunk position whose hidden state sits in mtp_pend (-1 = none) */
  int32_t mtp_seed_from;
  uint64_t mtp_seed_step;
  uint64_t step_id;   /* f->step_id of the last step that included this sequence */
  int32_t step_pos0;  /* trunk pos of token 0 in that step */
  uint32_t step_off;  /* row offset in f->h_out / f->last_tok of that step */
  uint32_t step_n;    /* token count of that step */
  uint32_t back, prompt_end;
  bool broken, mtp_ready;
  uint8_t *conv_slab, *ssm_slab;
  float *conv_st[M5_MAX_LAYERS]; /* indexed by gdp_idx [0..n_gdp-1]: [M5_RING_SLOTS][d_conv][k_conv-1] */
  float *ssm_st[M5_MAX_LAYERS];  /* indexed by gdp_idx [0..n_gdp-1]: [M5_RING_SLOTS][H][V][K] */
  uint8_t *mtp_pend; /* [M5_RING_SLOTS][m5_mtp_slot_bytes] ring at pos % M5_RING_SLOTS: a position's trunk post-norm
                        hidden [D], then its logits' picks [mtp_bands] */
  int32_t mtp_pend_slot[M5_RING_SLOTS]; /* trunk position stored in each mtp_pend ring slot (-1 = empty) */
  struct M5Seq *stage_seq[OSMOS_MAX_GPUS]; /* stage_seq[0] = self; secondary GPU stages' sequence state */
  uint32_t kv_synced;            /* secondary stage: pages already synced to kv.d_pages */
};

typedef struct M5StepSpan
{
  uint32_t t, n;
  uint64_t vis_off;
} M5StepSpan;

typedef struct M5Run
{
  M5Seq *s;
  uint32_t off, len;
} M5Run;

static inline uint64_t m5_mtp_slot_bytes(const M5Forward *f)
{
  return (uint64_t)f->w->geo.n_embd * M5_F + (((uint64_t)f->mtp_bands + 15u) & ~15ull); /* 16: the row copies' float4s */
}
static inline float *m5_mtp_slot_h(const M5Seq *s, int32_t pos)
{
  return (float *)(s->mtp_pend + (uint64_t)((uint32_t)pos % M5_RING_SLOTS) * m5_mtp_slot_bytes(s->f));
}
static inline uint8_t *m5_mtp_slot_at(const M5Seq *s, int32_t pos)
{
  return (uint8_t *)(m5_mtp_slot_h(s, pos) + s->f->w->geo.n_embd);
}

static inline bool m5_d2d(void *dst, const void *src, uint64_t bytes, void *st)
{
  return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, (hipStream_t)st) == hipSuccess;
}

static inline void m5_gdp_slab_bytes(const M5Forward *f, uint64_t *conv_each, uint64_t *ssm_each)
{
  const M5Geometry *g = &f->w->geo;
  if (conv_each)
    *conv_each =
        gpu_arena_align((uint64_t)M5_RING_SLOTS * (uint64_t)f->d_conv * (uint64_t)(g->gdp_conv - 1) * M5_F);
  if (ssm_each)
    *ssm_each = gpu_arena_align((uint64_t)M5_RING_SLOTS * (uint64_t)g->gdp_v_heads * (uint64_t)g->gdp_v_dim *
                                (uint64_t)g->gdp_qk_dim * M5_F);
}

static inline uint64_t m5_w4_tensor_bytes(const GgufTensor *t, bool use_w4)
{
  if (!t)
    return 0;
  if (use_w4 && t->n_dims >= 2 && w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
  {
    const uint64_t slices = t->n_dims >= 3 ? (uint64_t)t->dims[2] : 1u;
    return slices * w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  }
  return t->bytes;
}

static inline void m5_clamp_kv_synced(M5Seq *s)
{
  if (!s || !s->f)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
}

static inline bool m5_is_w4a4(const M5Forward *f, const GgufTensor *t)
{
  if (!f || !t || !f->int4)
    return false;
  return gpu_tensor_flagged(f->w->overlay, f->w4_ov, t) || gpu_tensor_flagged(f->w->model, f->w4_m, t);
}

static inline bool m5_in_joint(const M5Forward *f, const GgufTensor *t)
{
  if (!f || !t)
    return false;
  const Gguf *o = f->w->overlay;
  if (f->in_joint_ov && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->in_joint_ov[t - o->tensors];
  const Gguf *m = f->w->model;
  if (f->in_joint && m && t >= m->tensors && t < m->tensors + m->n_tensors)
    return f->in_joint[t - m->tensors];
  return false;
}

static inline uint32_t m5_dq_type(const M5Forward *f, const GgufTensor *t)
{
  if (!f || !t)
    return 0u;
  const Gguf *o = f->w->overlay;
  if (f->dq_ov && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->dq_ov[t - o->tensors];
  const Gguf *m = f->w->model;
  if (f->dq_m && m && t >= m->tensors && t < m->tensors + m->n_tensors)
    return f->dq_m[t - m->tensors];
  return 0u;
}

/* Q5_K dense matrices whose rows are whole MM_TILEs (and cols whole Q5_K blocks) are repacked at upload to Q5_KR
   for coalesced tiled decode/prefill; token_embd.weight and joint-concatenated tensors stay row-major */
static inline bool m5_repacks_q5k(const M5Forward *f, const GgufTensor *t)
{
  return t && t != f->w->embed && !m5_is_w4a4(f, t) && !m5_dq_type(f, t) && !m5_in_joint(f, t) &&
         t->type == QUANT_Q5_K && t->n_dims == 2 && t->dims[1] % MM_TILE == 0 && t->dims[0] % QUANT_Q5_K_VALUES == 0;
}

#ifdef OSMOS_HAS_CUDA_GRAPHS
/* Lookup, warm-up gate, capture-and-cache (LRU eviction at M5_GRAPH_CAP), or launch a GPU Graph on st.
   On capture refusal, sets *graphs_off = true, clears hipGetLastError, sets *graphed = false, and returns true so
   the caller falls back cleanly to eager execution on the same step. */
static inline bool m5_graph_exec(struct M5GraphEntry *cache, uint32_t *n_cache, bool *graphs_off, void *st,
                                 struct M5GraphEntry key, uint32_t warm_need, bool (*capture)(void *ctx), void *ctx,
                                 bool *graphed)
{
  *graphed = false;
  uint32_t hit = UINT32_MAX;
  for (uint32_t i = 0; i < *n_cache; i++)
    if (cache[i].k0 == key.k0 && cache[i].k1 == key.k1 && cache[i].k2 == key.k2 &&
        cache[i].ix_bucket == key.ix_bucket && cache[i].flag == key.flag)
    {
      hit = i;
      break;
    }
  if (hit != UINT32_MAX)
  {
    struct M5GraphEntry e = cache[hit];
    if (hit + 1u < *n_cache)
      memmove(&cache[hit], &cache[hit + 1u], (*n_cache - 1u - hit) * sizeof cache[0]);
    cache[*n_cache - 1u] = e;
    hit = *n_cache - 1u;
    if (cache[hit].exec)
    {
      *graphed = true;
      return hipGraphLaunch((hipGraphExec_t)cache[hit].exec, (hipStream_t)st) == hipSuccess;
    }
    cache[hit].hits++;
    if (cache[hit].hits < warm_need)
      return true;
  }
  else if (warm_need > 1u)
  {
    if (*n_cache == M5_GRAPH_CAP)
    {
      uint32_t ev = 0u;
      for (uint32_t i = 0; i < M5_GRAPH_CAP; i++)
        if (!cache[i].exec)
        {
          ev = i;
          break;
        }
      if (cache[ev].exec)
        (void)hipGraphExecDestroy((hipGraphExec_t)cache[ev].exec);
      if (ev + 1u < M5_GRAPH_CAP)
        memmove(&cache[ev], &cache[ev + 1u], (M5_GRAPH_CAP - 1u - ev) * sizeof cache[0]);
      (*n_cache)--;
    }
    key.hits = 1u;
    key.exec = NULL;
    cache[(*n_cache)++] = key;
    return true;
  }
  bool ok = false;
  if (hipStreamBeginCapture((hipStream_t)st, hipStreamCaptureModeThreadLocal) == hipSuccess)
  {
    ok = capture(ctx);
    hipGraph_t gr = NULL;
    const hipError_t eend = hipStreamEndCapture((hipStream_t)st, &gr);
    hipGraphExec_t ge = NULL;
    if (ok && eend == hipSuccess && gr && osmos_graph_instantiate(&ge, gr) == hipSuccess)
    {
      if (hit != UINT32_MAX)
      {
        cache[hit].exec = (void *)ge;
      }
      else
      {
        if (*n_cache == M5_GRAPH_CAP)
        {
          uint32_t ev = 0u;
          for (uint32_t i = 0; i < M5_GRAPH_CAP; i++)
            if (!cache[i].exec)
            {
              ev = i;
              break;
            }
          if (cache[ev].exec)
            (void)hipGraphExecDestroy((hipGraphExec_t)cache[ev].exec);
          if (ev + 1u < M5_GRAPH_CAP)
            memmove(&cache[ev], &cache[ev + 1u], (M5_GRAPH_CAP - 1u - ev) * sizeof cache[0]);
          (*n_cache)--;
        }
        key.hits = warm_need ? warm_need : 1u;
        key.exec = (void *)ge;
        cache[(*n_cache)++] = key;
      }
      *graphed = true;
      ok = hipGraphLaunch(ge, (hipStream_t)st) == hipSuccess;
    }
    if (gr)
      (void)hipGraphDestroy(gr);
  }
  if (!*graphed)
  {
    *graphs_off = true;
    (void)hipGetLastError();
    return true;
  }
  return ok;
}
#endif
static inline uint32_t m5_type(const M5Forward *f, const GgufTensor *t)
{
  if (m5_is_w4a4(f, t))
    return M5_TYPE_W4A4;
  const uint32_t dqt = m5_dq_type(f, t);
  if (dqt)
    return dqt;
  return m5_repacks_q5k(f, t) ? QUANT_Q5_KR : t->type;
}
static inline bool m5_side_fits_d(const M5Forward *f, uint32_t n)
{
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) & ~(uint64_t)(MM_TILE - 1u);
  return n <= f->x16_tokens && (f->w->geo.n_embd % MM_TILE) == 0 && n16 * 2u <= (uint64_t)f->max_tokens * M5_F;
}
static inline bool m5_sc_side_ok(const M5Forward *f, int nl, uint32_t n, bool read)
{
  const M5Geometry *g = &f->w->geo;
  if (!read || g->ffn_kind[nl] != M5_FFN_MOE || !m5_side_fits_d(f, n))
    return false;
  const M5MoeTensors *mt = &f->w->layer[nl].moe;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, lat = (uint32_t)g->latent_dim;
  const uint32_t rt = m5_type(f, mt->router), lt = m5_type(f, mt->lat_down);
  return m5_mm_known(rt) && mm_fits(rt, E, D) && m5_mm_known(lt) && mm_fits(lt, lat, D);
}

static inline const void *m5_dev(const M5Forward *f, const GgufTensor *t)
{
  const Gguf *o = f->w->overlay;
  if (o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->ov_dev[t - o->tensors];
  return f->dev[t - f->w->model->tensors];
}

/* Lifecycle, resident upload & buffers (hip_m5_make.c / hip_m5_resident.c / hip_m5_bufs.c) */
bool m5_alloc(GpuBufs *b, void *p, uint64_t bytes);
bool m5_pinned(GpuBufs *b, void *p, uint64_t bytes);
bool m5_resident_load(M5Forward *f, char *err);
uint64_t m5_kv_page_bytes_fmt(const M5Geometry *g, bool has_mtp, bool kv_q4);
bool m5_bufs_make(M5Forward *f, uint32_t kv_tokens, char *err);
bool m5_ctrl_sync(const M5Forward *f);
bool m5_stream_bufs_make(M5Forward *f, char *err);
bool m5_seen(M5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints);

/* Matrix multiplications (hip_m5_mat.c) */
bool m5_mat(M5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
            bool read);
bool m5_mat_on(M5Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
               bool read, bool *ready);
bool m5_mat_pair(M5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                 float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready);

/* Target head by need (hip_m5_head.c): the copy, made once the experts are placed and only in what the budget leaves;
   a decode step's rows left to their readers (false: score them now); KeptView's need */
bool m5_head_make(M5Forward *f, uint64_t budget, char *err);
bool m5_head_defer(M5Forward *f, uint32_t kept, bool read);
bool m5_head_need(void *ctx, uint32_t slot, uint32_t n, float margin);
/* where kept row `slot`'s draft picks come from: *y its scores, or *best the picks its screening made (a screened row's own
   scores are mostly -inf). a row nobody read is scored whole first */
bool m5_head_picks(M5Forward *f, uint32_t slot, const float **y, const uint8_t **best);

typedef struct M5MoePrefetch
{
  bool active;
  bool cpu_pre; /* Shortcut MoE decode: router + lat_down + D2H + wait_ev already queued before mixer */
  uint32_t guess_k;
  MoeRoute rt;
} M5MoePrefetch;

/* A decode's merged launches (hip_m5_fuse.c; DESIGN.md, "the decode step's launches") */
bool m5_merges(const M5Forward *f);
bool m5_few_make(M5Forward *f);
bool m5_ride_make(M5Forward *f, int l, uint32_t n, bool read, M5Ride *r);
bool m5_inputs(M5Forward *f, const MvSlab *a, const MvSlab *b, uint32_t n);
bool m5_ride_route(M5Forward *f, uint32_t n);
bool m5_ride_moe(M5Forward *f, int l, uint32_t n, const float *mix_out);

/* Streamed next-MoE-layer prompt read-ahead (hip_m5_ahead.c) */
bool m5_ahead_queue(M5Forward *f, int layer_id, uint32_t n, uint32_t *gk_out);
void m5_ahead_issue(M5Forward *f, int layer_id, uint32_t n, uint32_t gk);

/* Layers & MoE (hip_m5_layer.c / hip_m5_moe.c) */
bool m5_dsa_run(M5Forward *f, const M5DsaTensors *dt, const float *ix_qnw, const float *ix_qnb, const float *ix_knw,
                const float *ix_knb, uint8_t *kv_base, uint8_t *ix_base, uint64_t kv_page_stride, M5KvFmt kv_fmt,
                uint32_t n_seqs, uint32_t n, uint32_t min_pos, uint32_t max_pos, uint32_t max_len, const float *x_in,
                bool on_x, bool read, float *out, int layer_id);
bool m5_moe_prefetch(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, uint32_t moe_slot, int layer_id,
                     uint32_t n, bool read, const float *x_sc, M5MoePrefetch *pf);
bool m5_moe_cpu_prefetch(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, uint32_t moe_slot,
                         int layer_id, uint32_t n, const float *x_sc, M5MoePrefetch *pf);
bool m5_moe_run(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, const float *lat_norm, uint32_t moe_slot,
                uint32_t n, bool read, const float *x_ffn, bool on_ffn, const float *x_sc, bool on_sc, float *out_moe,
                float *out_sh, int layer_id, const M5MoePrefetch *pf);
uint64_t m5_seq_vram_bytes(const M5Forward *f);
bool m5_layer_prep_at(M5Forward *f, int l, uint32_t n, bool read, bool *on_x);
bool m5_layer_prep0(M5Forward *f, uint32_t n, bool read, bool *on_x);
bool m5_layer(M5Forward *f, uint32_t n_seqs, uint32_t n, uint32_t min_pos, uint32_t max_pos, uint32_t max_len, int l,
              bool read, bool *on_x);

/* Multi-GPU pipeline layer split (hip_m5_mgpu.c / hip_m5_make.c) */
/* Power-of-2 sparse DSA indexer context bucket for CUDA Graph caching (0 = dense <= ix_topk) */
static inline uint32_t m5_ix_bucket(const M5Forward *f, uint32_t max_pos)
{
  const uint32_t topk = (uint32_t)f->w->geo.ix_topk;
  const uint32_t need = max_pos + 1u;
  if (need <= topk)
    return 0u;
  uint32_t b = topk << 1;
  while (b < need && b < f->max_ctx)
    b <<= 1;
  if (b > f->max_ctx)
    b = f->max_ctx;
  return b >= need ? b : need;
}
bool m5_stage_owns_tensor(const M5Forward *f, const GgufTensor *t);
void m5_stage_init_fields(M5Forward *s, const M5Weights *w, const M5Options *o, OsmosLedger *ledger, int dev, int lo,
                          int hi, bool primary, bool last);
struct ExpertTensors;
bool m5_takes_planes(const M5Forward *f, const struct ExpertTensors *t);
bool m5_pack_down(M5Forward *f, char *err);
bool m5_stage_setup_experts(M5Forward *f, uint64_t budget, const uint64_t *picks, char *err);
void m5_stage_destroy_body(M5Forward *f);
bool m5_mgpu_plan(const M5Forward *f, const M5Options *o, uint32_t kv_pages, uint32_t layer_lo[OSMOS_MAX_GPUS],
                  uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR]);
bool m5_mgpu_create_stages(M5Forward *f, const M5Options *o, uint32_t kvt, const uint32_t layer_lo[OSMOS_MAX_GPUS],
                           const uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR]);
void m5_mgpu_destroy_stages(M5Forward *f);
bool m5_mgpu_step(M5Forward *f, const M5Run *run, uint32_t n_seqs, uint32_t n, uint32_t min_pos, uint32_t max_pos,
                  uint32_t max_len, bool read, bool *on_x, char err[OSMOS_ERR]);
bool m5_embed_plain(M5Forward *f, uint32_t n, char *err);
bool m5_mgpu_step_piped(M5Forward *f, const M5Run *run, uint32_t n_seqs, uint32_t n, const int32_t *tokens,
                        char err[OSMOS_ERR]);
bool m5_mgpu_seq_create(M5Forward *f, M5Seq *s, char err[OSMOS_ERR]);
void m5_mgpu_seq_destroy(M5Seq *s);
bool m5_mgpu_drain_all(const M5Forward *f);
const M5Forward *m5_mgpu_stage_for_layer(const M5Forward *f, int l, uint32_t *idx_out);
