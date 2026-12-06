#ifndef OSMOS_DFLASH_CORE_H
#define OSMOS_DFLASH_CORE_H

/* DFlash2's drafter for any target (src/dflash/hip_dflash_core.c: z-lab's DFlash2DraftModel on the q4x_df_* kernels):
   its buffers, its context's seed and its block's draft - the math one, the target's own calls (its matrices, its
   embedding and head, its stream, its checks) through a DfHost: q4x's (src/q4x/hip_q4x_draft_dflash.c), Ink2's
   (src/ink2/hip_ink2_dflash.c), and LFM3's (src/lfm3/hip_lfm3_draft.c) */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/q4x/dflash.h"

/* the drafter's buffers: a seed's max_tokens context rows, a block's, the selector's, pinned copies out - each made
   through one ledger and freed by name, never as an array of the struct's first pointers */
typedef struct DfBuf
{
  float *th;            /* [max_tokens][n_embd]: the context's taps through fc, then its hidden norm */
  float *k, *v;         /* [max(max_tokens, block)][kv]: a layer's keys and values (the context's, the block's) */
  float *h, *x, *xc, *dyn, *q, *att, *a, *gate, *up, *hn; /* the block's: residual, normed, convolved, .. its out */
  float *logits, *hp, *val; /* the head's at the block's drafts' places, the selector's projection, the top-k */
  float *top_p;             /* each place's greatest token's probability (q4x_top: a draft's confidence's) */
  /* DSpark's (geo.confidence): each place's markov row W1[prev] (F32), its W2 term, the confidence head's two dots;
     the argmax's scratch; the confidences' parts and bias out */
  float *mrow, *mlog, *c1, *c2;
  void *amax;
  /* lanes (df_draft_lanes: block buffers sized for g.block rows in all - lanes x the drafter's block): a row's
     position (each lane's from its anchor) and each lane's anchor, on the device and pinned */
  int32_t *lpos, *pin_lpos, *yl, *pin_yl;
  int32_t *spos, *pin_spos; /* batched seed positions (seed_cap entries) */
  uint32_t seed_cap;
  uint64_t mlog_floats; /* d->mlog capacity in floats (B * V) */
  float *pin_c1, *pin_c2, *pin_bias;
  void *top_part;           /* q4x_top_fast's scratch */
  int32_t *idx, *path, *top_id;
  int32_t *tok, *iota; /* device: the block's tokens (y, then masks); 0 .. max_ctx + block (a run's positions) */
  int32_t *pin_tok, *pin_path, *pin_idx; /* pinned: the block's anchor in; its path, the top-k's ids, values, p out */
  float *pin_val, *pin_p;
  GpuBufs bufs;        /* the device buffers' record (osmos/gpu/bufs.h: its ledger the pinned ones' too) */
  float *attn_scratch; /* split-K scratch for DSpark's GQA-16 attention, or NULL (DFlash2 uses LDS) */
  AttnCore *attn;      /* the layers' attention (the core's draft block: the rings' ring rows, the window) */
  void *wait_ev;       /* spin-wait event for low-latency draft completion (osmos/run/gpu.h) */
  void *seed_ev;       /* completion event for pin_spos -> spos copy (df_seed_lanes) */
} DfBuf;

/* a target's calls the drafter's math goes through - each on its own stream, its own matrices' path */
typedef struct DfHost
{
  void *ctx;
  void *stream;
  const void *(*dev)(void *ctx, const GgufTensor *t); /* a drafter tensor's bytes on the device */
  bool (*mat)(void *ctx, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
              float *y, uint32_t ys);
  /* two matrices on one x (a fused call where the target has one), or NULL: two mats */
  bool (*mat2)(void *ctx, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
               uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n);
  bool (*embed)(void *ctx, const int32_t *tok, uint32_t n, float *h);                 /* the target's embedding */
  bool (*head)(void *ctx, const float *x, uint32_t xs, uint32_t n, float *logits);    /* the target's head */
  void (*seen)(void *ctx, const float *hn, uint64_t n);   /* the block's normed output (a probe), or NULL */
  bool (*before_sync)(void *ctx);                         /* queued before the draft's sync, or NULL */
  bool (*after_sync)(void *ctx, char *err);               /* checked after it (an overflow's), or NULL */
  uint32_t (*type)(void *ctx, const GgufTensor *t);       /* a drafter tensor's type as held (a copy's: MiniCPM5's
                                                             Q8_0), or NULL: the file's */
  void *x16;                                              /* caller's shared f16 activation buffer (mm), or NULL */
  int32_t *overflow;                                      /* caller's f16 overflow flag paired with x16, or NULL */
  bool (*mat_n)(void *ctx, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready);
  bool (*head_ready)(void *ctx, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready);
} DfHost;

/* a sequence's drafter rings: each layer's keys and values (ring rows, position p at p % ring) */
typedef struct DfRings
{
  float *const *k, *const *v;
  uint32_t ring;
} DfRings;

bool df_buffers(DfBuf *d, OsmosLedger *l, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx,
                uint32_t ring);
void df_buffers_free(DfBuf *d);
bool df_seed(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, const float *taps, int32_t from,
             uint32_t n);
bool df_seed_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes,
                   const float *taps, const int32_t *from, const uint32_t *n);
int df_draft(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, int32_t y, int32_t pos0,
             int32_t ctx_from, uint32_t n, float conf_min, float cum_min, int32_t *drafts, float *conf, char *err);
/* DSpark's draft for `lanes` sequences in one pass (each lane its rings r[i], anchor y[i] at pos0[i], context from
   ctx_from[i], up to n[i] drafts - each n[i] at least 1); lane i's drafts at drafts + i * stride, its confidences at
   conf + i * stride, its count counts[i]: the bits of df_draft on it alone. the buffers' block rows at least lanes x
   the drafter's block (df_buffers' g.block). false with why */
bool df_draft_lanes(const DfHost *h, const Q4xDflash *df, DfBuf *d, const DfRings *r, uint32_t lanes, const int32_t *y,
                    const int32_t *pos0, const int32_t *ctx_from, const uint32_t *n, float conf_min, float cum_min,
                    int32_t *drafts, float *conf, uint32_t stride, int *counts, char *err);

/* shared drafter setup, ring allocation, and cursor/bounds helpers */
bool df_validate_taps(const Q4xDflashGeometry *dg, int n_layers, bool final_tap, int *tap_of, int tap_of_cap,
                      char *err);
bool df_rings_alloc(GpuBufs *bufs, OsmosLedger *l, const Q4xDflashGeometry *dg, uint32_t ring_rows, float **dk,
                    float **dv);
void df_rings_free(OsmosLedger *l, float **dk, float **dv);
bool df_seed_bounds_ok(uint64_t step_id, uint64_t f_steps, uint32_t step_n, int32_t step_pos0, int32_t pos,
                       int32_t from, int32_t to, char *err);

/* DSpark GQA-16 HD=128 rings store f16 directly (fa_df16 casts every ring element to f16 on load: 0-ULP identical) */
static inline bool df_ring_f16(const Q4xDflashGeometry *g)
{
  return g && g->confidence && !g->conv_group && g->head_dim == 128 && g->n_kv_heads > 0 &&
         g->n_heads / g->n_kv_heads == 16;
}

static inline uint32_t df_ring_size(uint32_t window, uint32_t margin, uint32_t max_ctx)
{
  const uint64_t want = (uint64_t)window + margin;
  return want < max_ctx ? (uint32_t)want : max_ctx;
}

/* advance a sequence's drafter cursor after seeding [from, to): a gap resets df_lo to from */
static inline void df_cursor_advance(int32_t *df_lo, int32_t *df_pos, int32_t from, int32_t to)
{
  *df_lo = from > *df_pos ? from : from < *df_lo ? from : *df_lo;
  *df_pos = to;
}

/* drop drafter context past a rolled-back position */
static inline void df_cursor_rollback(int32_t *df_lo, int32_t *df_pos, int32_t pos)
{
  if (*df_pos > pos)
    *df_pos = pos, *df_lo = *df_lo < pos ? *df_lo : pos;
}

/* drafts a round can propose at pos0 within block, max_ctx, caller max, and an optional extra reach cap */
static inline uint32_t df_draft_count(uint32_t block, uint32_t max_ctx, int32_t pos0, uint32_t max_req,
                                      uint32_t extra_cap)
{
  const int32_t room = (int32_t)max_ctx - 1 - pos0; /* a draft's position below max_ctx */
  uint32_t n = block - 1 < max_req ? block - 1 : max_req;
  n = room <= 0 ? 0 : (uint32_t)room < n ? (uint32_t)room : n;
  return extra_cap < n ? extra_cap : n;
}

/* earliest ring position visible to a block starting at pos0 */
static inline int32_t df_ctx_from(int32_t pos0, uint32_t window, int32_t df_lo)
{
  const int32_t lo = pos0 - (int32_t)window;
  return lo > df_lo ? lo : df_lo;
}

#endif

/*
df_buffers, df_buffers_free
  every buffer for a drafter of geometry g on a forward of max_tokens a step and max_ctx positions, its sequences'
  rings of ring rows (the attention's core made for them; the block's
  tokens after its anchor the mask, iota 0 .. max_ctx + block on the device); false where the GPU refused one (the
  caller's message). free: each NULL or freed, the struct then zeros.

df_seed
  the context at positions from .. from + n - 1 from their taps (n rows of n_taps x n_embd): fc and the hidden norm,
  then each layer's k (normed, rotated) and v into the rings - the GPU's part of q4x_dflash_seed's contract, its
  caller's checks and context bounds its own. false for a GPU call failed.

df_draft
  a block at pos0 - y and the mask after it - through the drafter's layers (attention over the rings from ctx_from
  within its window, and the block's own), the target's head at the block's places after y, the selector's greedy
  path from y: up to n drafts (n at most block - 1, the caller's caps applied), each kept while its confidence is at
  least conf_min and their product at least cum_min - the count, or -1 with why. DSpark's (geo.confidence): no
  convolutions; the head at every place from y's (n at most block); the markov chain over the whole vocabulary on the
  GPU - place i's logits plus W2 W1[prev] (prev y, then the pick before), its argmax the pick (a NaN row ends the
  drafts there); a draft's confidence the confidence head's, sigmoid(conf [h_i ; W1[prev]] + b).

df_draft_lanes
  DSpark's df_draft for several sequences at once: the lanes' blocks one set of rows (lane-major) through every matrix,
  norm, rotation (each row its own position) and the head - each row's arithmetic its own, whatever the rows beside
  it - each lane's attention over its own rings; the markov chain a place at a time over every lane (the picks
  place-major: a place's prevs together), one wait. a lane's drafts, confidences and count the bits of its df_draft.
*/
