/* DFly2 / DFly2.1 internal layout shared by hip_hy4_draft_make.c and hip_hy4_draft.c */
#pragma once

#include "hy4_impl.h"

/* the release's config.json: dfly_target_kv_layers (= dfly_target_index_layer), dfly_mask_token_id */
static const int HY4_DFLY_TARGETS[HY4_DFLY_LAYERS] = {25, 29, 33, 37, 41};
#define HY4_DFLY_MASK_TOKEN 120009

typedef struct Hy4DflyLayer
{
  const void *q_a, *q_b, *kv_a, *gate, *o, *ffn_gate, *ffn_up, *ffn_down; /* BF16 or Q8_0 on the GPU */
  void *k_b, *v_b;                                                       /* Q8_0, built from kv_b */
  float *in_norm, *q_a_norm, *kv_a_norm, *post_proj_norm, *ffn_norm, *sinks; /* F32 on the GPU */
} Hy4DflyLayer;

struct Hy4Dfly
{
  GpuBufs bufs; /* every GPU and mapped buffer owned by the drafter */
  Gguf *st;
  bool q8;                 /* matrices Q8_0 (ggml's rounding of the file's BF16), else BF16 */
  bool lc;                 /* DFly2.1 low-rank logit_correction (vs DFly2 hidden_correction) */
  bool sample_from_anchor; /* true for DFly2.1: block has R = most rows, draft k sampled from slot k (0..most-1) */
  bool fuse012;            /* true when mtp_fusion has gate1/gate2: fuse anchor into slots 0, 1, 2 */
  bool conf_with_lc;       /* confidence_head input is [z; lc_low] (D + lc_rank), else z (D) */
  uint32_t max_drafts;     /* maximum drafts per pass (5 for DFly2, 7 for DFly2.1) */
  uint32_t max_rows;       /* maximum block rows per lane (6 for DFly2, 7 for DFly2.1) */
  uint32_t lc_rank;        /* logit_correction bottleneck rank (128 for DFly2.1, 0 for DFly2) */
  uint32_t wtype;          /* layers' and correction's matrix type: QTYPE_Q8_0 or QTYPE_BF16 */
  uint32_t ehtype;         /* fusion matrix type: QTYPE_Q8_0 / QTYPE_BF16 (fuse012) or QTYPE_Q8_0 / QTYPE_F32 (slot0) */
  void *head4;             /* q8: the drafts' head as Q4_0 (NULL: f->head8 or target's output) */
  void **dev;              /* the file's tensors on the GPU, by index (matrices alone) */
  Hy4DflyLayer layer[HY4_DFLY_LAYERS];
  const void *eh; /* slot0: eh_proj with gate folded in; fuse012: raw eh_proj (gated per slot at runtime) */
  void *eh_own;   /* heap-lived storage for slot0 folded eh_proj (registered in d->bufs) */
  float *gate0, *gate1, *gate2; /* fuse012 per-slot gates (F32 [D], NULL for slot0) */
  float *enorm, *hnorm, *final_norm, *hidden_norm, *embed_norm;
  void *corr_gu; /* [corr_gate; corr_up] concatenated for one mv_joint launch per draft step */
  const void *corr_down;
  const void *lc_out; /* DFly2.1 logit_correction.out_proj ([V, lc_rank] in wtype, NULL for DFly2) */
  float *slot_scale;  /* DFly2.1 logit_correction.slot_scale (F32 [max_drafts], optional) */
  float *conf_w;      /* DFly2.1 confidence_head.proj.weight (F32 [D + (conf_with_lc ? lc_rank : 0)], optional) */
  float conf_b;       /* DFly2.1 confidence_head.proj.bias */
  uint32_t ff, corr_ff, cap;
  /* Transient device scratch (carved from f->scratch outside attn_part_sp, or fallback scratch_own) */
  uint8_t *scratch_own;
  int32_t *sel, *n_sel;
  float *h, *xn, *cat, *y, *qr, *qres, *q, *kva, *gt, *qa, *olat, *ao, *out, *ga, *up, *act, *z, *e, *c;
  float *lc_low, *lc_delta, *prob_soft;
  float *logits;
  void *x16, *pick_scr, *ev;
  /* Coherent mapped host/device controls (zero H2D/D2H copies per pass) */
  int32_t *pin_ids, *ids;
  int32_t *pin_pos, *pos;
  int32_t *pin_y, *y_ids;
  int32_t *pin_pick, *pick;
  float *pin_prob, *prob;
  int32_t *pin_overflow, *overflow;
  OverflowFlag ovf;
};
