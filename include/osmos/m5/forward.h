#ifndef OSMOS_M5_FORWARD_H
#define OSMOS_M5_FORWARD_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/kept.h"
#include "osmos/m5/weights.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/state_io.h"
#include "osmos/run/fit.h"
#include "osmos/run/probe.h"

#define M5_MAX_BACK 8      /* rollback ring depth behind latest committed position (OSMOS_MAX_BLOCK) */
#define M5_MAX_RUNS 64     /* maximum concurrent sequences per step */
#define M5_MTP_BLOCK 6     /* max inline MTP drafts per round (adaptive via DraftDepth, <= M5_MAX_BACK) */
#define M5_MTP_VOCAB 131072 /* Tekken v15 BPE-frequency shortlist for MTP lm_head (2x wider than 64K, cuts OOV & false-miss confidence) */
#define M5_MTP_PREFIX 32768 /* on unified memory: the first ids, then one candidate a 32-id band (osmos/gpu/bands.h; DESIGN.md) */
/* measured marginal verify row cost / 1-token step on gfx1151 (pos=2048..3378, read=false), by lanes: 1, 2, <= 4, <= 8, > 8 */
#define M5_MTP_LANES {1u, 2u, 4u, 8u}
#define M5_MTP_ROW_BF16 {0.09f, 0.17f, 0.33f, 0.50f, 0.57f} /* lossless (BF16 dense/head) */
#define M5_MTP_ROW_Q8 {0.11f, 0.24f, 0.35f, 0.44f, 0.60f}   /* --q8-dense (Q8_0 dense overlay) */
#define M5_MTP_ROW_INT4 {0.12f, 0.16f, 0.29f, 0.38f, 0.44f} /* --int4 (W4H32 dense+experts, BF16 head) */
#define M5_MTP_STEP 0.046f      /* MTP draft step cost / 1-token step, Q4_0 128K shortlist head, lossless */
#define M5_MTP_STEP_Q8 0.037f   /* the same under the Q8_0 dense overlay, the band head: 1.115 / 30.15 ms */
#define M5_MTP_STEP_INT4 0.071f /* the same under --int4 */
/* measured marginal verify row cost / 1-token step on discrete Blackwell sm_120 (1x/2x RTX 5090, pos=2048, read=false):
   1.8 TB/s GDDR7 makes 1-token steps much faster while multi-lane S>=4 active-expert fanout raises marginal row cost */
#define M5_MTP_ROW_BF16_DEV {0.14f, 0.22f, 0.40f, 0.51f, 0.60f}
#define M5_MTP_ROW_Q8_DEV {0.16f, 0.27f, 0.47f, 0.57f, 0.59f}
#define M5_MTP_ROW_Q8_MGPU {0.15f, 0.23f, 0.44f, 0.44f, 0.58f} /* 2x5090 Q8: 2x GDDR7 cuts S=2,8 verify cost */
#define M5_MTP_ROW_INT4_DEV {0.14f, 0.25f, 0.31f, 0.48f, 0.48f}
#define M5_MTP_STEP_DEV 0.051f
#define M5_MTP_STEP_Q8_DEV 0.061f
#define M5_MTP_STEP_INT4_DEV 0.074f
/* measured marginal verify row cost / 1-token step on discrete Blackwell 1x RTX 5090 + 24T CPU offload (pos=2048):
   active only when >= 15% of routed experts reside in Tier-1 host RAM (avoids tightening near-resident 2x5090 runs);
   quad-channel DDR5-6400 (~130 GB/s) CPU expert traffic scales sharply with active expert fanout at S>=4 lanes */
#define M5_CPU_OFFLOAD_MIN_FRAC 0.15f
#define M5_MTP_ROW_CPU_OFFLOAD {0.14f, 0.24f, 0.46f, 0.86f, 0.95f}
#define M5_MTP_STEP_CPU_OFFLOAD 0.058f
#define M5_MTP_GAMMA 1.3f       /* draft confidence calibration exponent */

static inline void m5_mtp_depth_costs(uint32_t n_lanes, bool discrete, uint32_t n_gpus, bool is_int4, bool quant_dense,
                                      bool cpu_offload, float *row_out, float *step_out)
{
  static const uint32_t lanes[] = M5_MTP_LANES;
  static const float row_bf16[] = M5_MTP_ROW_BF16, row_q8[] = M5_MTP_ROW_Q8, row_int4[] = M5_MTP_ROW_INT4;
  static const float row_bf16_dev[] = M5_MTP_ROW_BF16_DEV, row_q8_dev[] = M5_MTP_ROW_Q8_DEV,
                     row_q8_mgpu[] = M5_MTP_ROW_Q8_MGPU, row_int4_dev[] = M5_MTP_ROW_INT4_DEV,
                     row_cpu_dev[] = M5_MTP_ROW_CPU_OFFLOAD;
  size_t bucket = 0;
  while (bucket < sizeof lanes / sizeof *lanes && n_lanes > lanes[bucket])
    bucket++;
  if (discrete && cpu_offload)
  {
    if (row_out)
      *row_out = row_cpu_dev[bucket];
    if (step_out)
      *step_out = M5_MTP_STEP_CPU_OFFLOAD;
  }
  else if (discrete)
  {
    const float *rq8 = n_gpus >= 2u ? row_q8_mgpu : row_q8_dev;
    if (row_out)
      *row_out = is_int4 ? row_int4_dev[bucket] : (quant_dense ? rq8[bucket] : row_bf16_dev[bucket]);
    if (step_out)
      *step_out = is_int4 ? M5_MTP_STEP_INT4_DEV : (quant_dense ? M5_MTP_STEP_Q8_DEV : M5_MTP_STEP_DEV);
  }
  else
  {
    if (row_out)
      *row_out = is_int4 ? row_int4[bucket] : (quant_dense ? row_q8[bucket] : row_bf16[bucket]);
    if (step_out)
      *step_out = is_int4 ? M5_MTP_STEP_INT4 : (quant_dense ? M5_MTP_STEP_Q8 : M5_MTP_STEP);
  }
}

typedef struct M5Forward M5Forward;
typedef struct M5Seq M5Seq;

typedef struct M5Options
{
  uint32_t max_ctx;
  uint32_t max_tokens;
  uint64_t budget;            /* 0 = minimum, FIT_BUDGET_NOW = auto-fit available memory */
  struct OsmosLedger *ledger; /* borrowed, outlives forward; NULL counts nothing */
  bool no_int8;               /* disable int8/Q8 expert decode fast path */
  uint32_t kv_tokens;         /* shared KV pool capacity in tokens (0: max_ctx) */
  uint64_t kv_bytes;          /* or byte cap for shared KV pool (0: kv_tokens) */
  bool no_mtp;                /* disable inline MTP drafter even if checkpoint carries one */
  bool no_draft_depth;        /* draft up to M5_MTP_BLOCK under floors alone (skip the M5_MTP_ROW_* / M5_MTP_STEP* cost table) */
  bool vision;                /* enable vision embedding spans in steps */
  uint32_t logit_rows;        /* kept logits rows on device (0: max_tokens) */
  const uint64_t *picks;      /* optional [(n_moe + has_mtp) * n_experts] hot-expert ranking counts (NULL: default) */
  bool int4;                  /* opt-in W4A4 (--int4): repack eligible dense + resident routed MoE experts to W4H32 */
  bool int4_dense; /* with int4: the routed experts kept in source precision (--int4-dense); without it every one is
                     W4H32 or the build refused - the maths never depend on the budget */
  bool kv_q4;      /* store trunk & MTP DSA KV cache in native planar ggml Q4_0 (288 B/tok: 3.69 GiB @ 1M ctx) */
  int devices[8];  /* explicit GPU device IDs for multi-GPU layer split (n_devices <= 1: single current device) */
  uint32_t n_devices;
  uint32_t lanes;  /* planned concurrent sequence lanes for VRAM reserve sizing (0: 1 lane) */
  int cpu_threads; /* CPU offload worker threads for Tier-1 pinned-RAM experts (0: off, GPU only) */
  OsmosDenseQuant dense_quant; /* opt-in dynamic GPU dense quantization (--q8-dense / --q5k-dense) */
  const OsmosCalib *calib;     /* optional borrowed imatrix calibration weights for Q5_K */
  const OsmosAdapter *adapter; /* engine-wide residual-direction adapter (osmos/model/adapter.h; NULL: none) */
  OsmosAdapterOverride adapter_ov;
} M5Options;

/* image rows replacing token embeddings at step tokens [t, t + n) (NoPE: no rotary grid needed) */
typedef struct M5Span
{
  uint32_t t, n;
  const float *rows; /* [n][n_embd] F32 host pointer */
} M5Span;

M5Forward *m5_forward_create(const M5Weights *w, uint32_t max_ctx, uint32_t max_tokens, char err[OSMOS_ERR]);
M5Forward *m5_forward_create_with(const M5Weights *w, const M5Options *o, char err[OSMOS_ERR]);
void m5_forward_destroy(M5Forward *f);
void m5_forward_probe(M5Forward *f, OsmosProbe fn, void *arg);
typedef void (*m5_tap_fn)(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t streams, uint32_t dim);
void m5_forward_tap(M5Forward *f, m5_tap_fn fn, void *arg);

uint64_t m5_kv_page_bytes(const M5Geometry *g, bool has_mtp);
uint64_t m5_kv_page_bytes_fmt(const M5Geometry *g, bool has_mtp, bool kv_q4);
uint64_t m5_forward_bytes(const M5Forward *f);
void m5_forward_adapter_note(const M5Forward *f, char *out, size_t cap);
uint64_t m5_forward_kv_bytes(const M5Forward *f);
uint32_t m5_forward_kv_pages(const M5Forward *f);
uint32_t m5_forward_kv_used(const M5Forward *f);
bool m5_forward_kv_full(const M5Forward *f);
bool m5_forward_whole(const M5Forward *f);
float m5_forward_resident_frac(const M5Forward *f);
bool m5_forward_has_mtp(const M5Forward *f);
uint32_t m5_forward_mtp_depth(const M5Forward *f);
void m5_forward_extra_mem(const M5Forward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note,
                          size_t note_cap);
struct OsmosCalibTap;
void m5_forward_dq_note(const M5Forward *f, char *out, size_t cap);
bool m5_calib_register(const M5Forward *f, struct OsmosCalibTap *tap, char err[OSMOS_ERR]);

M5Seq *m5_seq_create(M5Forward *f, char err[OSMOS_ERR]);
bool m5_seq_reset_to(M5Seq *s, char err[OSMOS_ERR]);
void m5_seq_destroy(M5Seq *s);
int32_t m5_seq_position(const M5Seq *s);
uint32_t m5_seq_pages(const M5Seq *s);
uint32_t m5_seq_reach(const M5Seq *s);
bool m5_seq_rollback(M5Seq *s, uint32_t n);
bool m5_seq_prompt(M5Seq *s, uint32_t end);
bool m5_seq_draft_ready(const M5Seq *s);
void m5_seq_fail(M5Seq *s);

uint64_t m5_identity(const M5Forward *f);
uint64_t m5_seq_state_bytes(const M5Seq *s);
bool m5_seq_save_to(const M5Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR]);
bool m5_seq_load_from(M5Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR]);
uint64_t m5_seq_mark_bytes(const M5Seq *s);
bool m5_seq_mark_save(const M5Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool m5_seq_mark_save_back(const M5Seq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR]);
bool m5_seq_mark_load(M5Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR]);

/* forward step over n_seqs sequences; keep[r] requests logits for token row r (NULL = keep all rows past prompt_end) */
bool m5_step(M5Forward *f, M5Seq *const *seqs, const uint32_t *lens, uint32_t n_seqs, const int32_t *tokens,
             const bool *keep, char err[OSMOS_ERR]);
bool m5_step_spans(M5Forward *f, M5Seq *const *seqs, const uint32_t *lens, uint32_t n_seqs, const int32_t *tokens,
                   const M5Span *spans, uint32_t n_spans, const bool *keep, char err[OSMOS_ERR]);
bool m5_step_mode(M5Forward *f, M5Seq *const *seqs, const uint32_t *lens, uint32_t n_seqs, const int32_t *tokens,
                  const M5Span *spans, uint32_t n_spans, const bool *keep, bool read, char err[OSMOS_ERR]);
const float *m5_logits(const M5Forward *f, uint32_t row);
bool m5_greedy(M5Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR]);
KeptView m5_kept(const M5Forward *f);
void *m5_stream(const M5Forward *f);

/* 3-step sequential MTP drafter: seed committed ranges [from, to) from last step's hidden states, then draft */
bool m5_mtp_seed_seq(M5Forward *f, M5Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR]);
bool m5_mtp_seed_all(M5Forward *f, M5Seq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n_seqs,
                     char err[OSMOS_ERR]);
bool m5_mtp_draft_all(M5Forward *f, M5Seq *const *seqs, const int32_t *y, uint32_t n_seqs, uint32_t max_depth,
                      float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                      char err[OSMOS_ERR]);
/* device pointer to last step's trunk post-norm hidden states [n_tokens, n_embd] F32 (for parity tests) */
const float *m5_step_hidden(const M5Forward *f);
/* cumulative routed-expert pick counts [(n_moe + has_mtp) * n_experts] across steps/drafts (NULL when no MoE) */
const uint64_t *m5_forward_picks(const M5Forward *f);
/* streamed-mode membrane wait and miss counters (zeros when whole) */
void m5_forward_waits(const M5Forward *f, uint64_t waits[2], uint64_t wait_ns[2]);
void m5_forward_streamed(const M5Forward *f, uint64_t *streamed, uint64_t *guessed, uint64_t *guess_read);

#endif
