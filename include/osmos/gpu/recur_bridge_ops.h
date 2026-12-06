#ifndef OSMOS_GPU_RECUR_BRIDGE_OPS_H
#define OSMOS_GPU_RECUR_BRIDGE_OPS_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/recur_ops.h" /* RECUR_EPS, the LoRA add and LoopCD */

/* the q4x adapters' bridges (osmos/recur/spec.h's gated and depth-attention kinds), F32 on the GPU, queued on
   `stream`: alesha-v3's gated workspace entry and cross-pass mixer, Loop4-HC's depth-attention entry and mixer. a row
   is a token's hc streams of d ([n][hc d]); each row's sums are its own, in the order below, so a token's bits do not
   depend on what it is batched with - and osmos/recur/ref.h repeats that order on the CPU bit for bit */

#define RECUR_THREADS 256 /* every kernel's block; a reduction is a thread's strided fmaf run, then the block's tree */
#define RECUR_CHUNK 1024  /* the low-rank A product's inputs a block: its parts' sums added in chunk order */
#define RECUR_TILE 8      /* rows a block (weights read once a tile) */
#define RECUR_QUERY 64    /* Loop4-HC's query width, the only one its export has */
#define RECUR_CAND_MAX 8  /* Loop4-HC's candidates at most: the base and 7 earlier passes (T <= 8) */

/* one gated (alesha-v3) bridge on one pass: its weights as uploaded (osmos/recur/fold.h) */
typedef struct RecurGatedDev
{
  const float *norm1, *norm2; /* [hc d]: norm_s and norm_a (entry), norm (mixer), as the norms multiply */
  const float *a, *b;         /* [in][rank] (entry in 2 hc d, mixer hc d), [rank][hc d] */
  const float *g1, *g2;       /* [hc d], the pass's, tanh folded where the form has it */
  uint32_t hc, d, rank;
  bool s_hat_rms, delta_rms;
} RecurGatedDev;

/* one depth-attention (Loop4-HC) bridge on one pass */
typedef struct RecurHistDev
{
  const float *q_proj, *k_proj; /* [hc][d][RECUR_QUERY], as stored */
  const float *q_hor;           /* [hc][RECUR_QUERY]: q_pass_emb[p - 1] + q_rem_emb[T - 1 - p] */
  const float *bias;            /* [K][hc]: the anchor's / self's bias, then slot_bias[clamped j - 1] */
  const float *norm1, *norm2;   /* [hc d]: 1 + w (norm_s / norm, norm_a) */
  const float *a, *b;           /* [in][rank], [rank][hc d] */
  const float *g1, *g2;         /* [hc d], tanh folded */
  uint32_t hc, d, rank;
} RecurHistDev;

/* scratch floats for n rows of a bridge of rank over inputs of in */
uint64_t recur_bridge_scratch(uint32_t n, uint32_t hc, uint32_t d, uint32_t in, uint32_t rank);

/* alesha-v3 entry before extra pass p: out = a + g1 (s_hat - a) + g2 delta', delta = B A [norm_s(s) | norm_a(a)] */
bool recur_v3_entry(const RecurGatedDev *e, const float *anchor, const float *s, uint32_t n, float *scratch,
                    float *out, void *stream);
/* alesha-v3 mixer before a core layer: out = x + g1 x + g2 delta', delta = B A norm(m) */
bool recur_v3_mixer(const RecurGatedDev *m, const float *x, const float *m_prev, uint32_t n, float *scratch,
                    float *out, void *stream);
/* Loop4-HC bridge over K - 1 earlier states prev[0 .. K-2]: entry (two norms) or mixer (norm2 NULL). prompt (one
   int a row, may be NULL): rows with != 0 get out = base */
bool recur_hist(const RecurHistDev *h, const float *base, const float *const *prev, uint32_t K, uint32_t n,
                const int32_t *prompt, float *scratch, float *out, void *stream);

#endif

/*
the order every bridge keeps (and recur_ref_* repeats):
  a row-stream sum over d: thread i of RECUR_THREADS adds v[i], v[i + RECUR_THREADS], ... by fmaf from 0, then the
  block's tree (lds[i] += lds[i + s], s = RECUR_THREADS / 2 .. 1). mean = sum / d; rms = sqrtf(mean + RECUR_EPS); a
  norm's inverse 1 / rms.
  the low-rank product: mid[t][r] = the chunks' sums in chunk order (from 0), each chunk's its parts' in part order
  (from 0), part p (of RECUR_THREADS / rank) an fmaf run over the chunk's inputs i = p, p + parts, ...; then
  delta[t][o] = an fmaf run over r = 0 .. rank-1 of mid[t][r] b[r][o]. rank a power of two at most RECUR_THREADS.

recur_v3_entry
  loopedqwen-next's FourStreamWorkspaceEntry (src/looped_qwen_next/loop_math.py, MIT) at its eval: per stream, ns =
  (s / rms(s)) norm_s, na = (a / rms(a)) norm_a; delta = B A [ns | na]; s_hat = ns (rms(a) / rms(ns)) (s_hat_rms) or
  ns rms(a); delta' = delta (rms(a) / rms(delta)) (delta_rms) or delta; out = (a + g1 (s_hat - a)) + g2 delta'. the
  caller skips it where g1 and g2 are all zero (the reference's short circuit: the anchor itself). out may be s or
  anchor. false - nothing queued - for a size 0, a rank not a power of two at most RECUR_THREADS, a pointer missing.

recur_v3_mixer
  loop_math.py's GroupedCrossPassMixer: u = (m / rms(m)) norm; delta = B A u; delta' = delta (rms(x) / rms(delta))
  (delta_rms) or delta; out = (x + g1 x) + g2 delta'. out may be x.

recur_hist
  Loop4-HC v3.0's DepthAttnResWorkspaceEntry / DepthAttnResCrossPassMixer (0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B,
  loop4hc/modules.py, Apache-2.0) per row and stream: C_0 = base, C_j = prev[j-1] (rms(base) / rms(prev[j-1])); unit(x)
  = x / rms(x) (rms of C_j's own values); q = unit(base) q_proj + q_hor (a 4-part run over d a query value, parts in
  order); k_j = unit(C_j) k_proj (likewise); logit_j = (q . k_j, an fmaf run over the query) 0.125 + bias[j]; alpha =
  softmax (lane.h's lane_exp of logit - max, the sum in j order, then a division); s = an fmaf run over j of alpha_j
  C_j; ns = (s / rms(s)) norm1, na = (base / rms(base)) norm2 (entry); delta = B A [ns | na] or B A ns; out = (base +
  g1 (s - base)) + g2 (delta (rms(base) / rms(delta))). K 1 .. RECUR_CAND_MAX. out may be base.
*/
