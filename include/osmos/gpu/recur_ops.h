#ifndef OSMOS_GPU_RECUR_OPS_H
#define OSMOS_GPU_RECUR_OPS_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/recur/spec.h"

/* the recur module's steps (osmos/recur/recur.h), F32 on the GPU, queued on `stream`: R5-A's held to its reference's
   math_ops.py (tools/convert/recur_cases.py's cases) and to src/recur/ref.c (osmos/recur/ref.h), which sums in the
   same order. every row's sums its own, in a fixed order: a token's bits whatever it is batched with */

#define RECUR_EPS 1e-6f /* R5-A's reference's ENTRY_EPS: its rms(x) = sqrt(mean(x^2) + eps), the entry's and LoopCD's */

/* a low-rank adapter of one site (osmos/recur/spec.h's RecurLora, on the device): each group's a ([in][rank]) then b
   ([rank][out]), the groups one after another */
typedef struct RecurLoraDev
{
  const float *a, *b;
  uint32_t in, out, rank, groups;
  float scale;
} RecurLoraDev;

/* y[t][g out + o] += scale (x_t,g a_g b_g)[o] for n tokens: x row t at x + t xs (group g's at g in), or - x NULL - the
   tiled f16 x16 (mm.h's layout, rows groups in wide); y row t at y + t ys. mid: n groups rank floats of the caller's;
   recur_lora_add_cap takes mid's capacity in floats (at least n groups rank; when >= n groups RECUR_RANK_MAX, small
   decode steps split across workgroups with the same bit-exact summation order) */
bool recur_lora_add(const RecurLoraDev *l, const float *x, uint32_t xs, const void *x16, uint32_t n, float *mid, float *y,
                    uint32_t ys, void *stream);
bool recur_lora_add_cap(const RecurLoraDev *l, const float *x, uint32_t xs, const void *x16, uint32_t n, float *mid,
                        uint64_t mid_cap, float *y, uint32_t ys, void *stream);
/* R5-A's WorkspaceEntry: n tokens' hc streams of d, each row out = anchor + tanh(gs) (s_hat - anchor) + gm (pair a b), pair
   = [s / rms(s), anchor / rms(anchor)], s_hat = (s / rms(s)) rms(anchor) / rms(s / rms(s)) - gs, gm [hc][d], a
   [2 d][rank], b [rank][d]. out may be s. scratch: recur_entry_r5a_scratch(n hc, rank) floats */
bool recur_entry_r5a(const float *anchor, const float *s, const float *gs, const float *gm, const float *a,
                     const float *b, uint32_t hc, uint32_t d, uint32_t rank, uint32_t n, float *scratch, float *out,
                     void *stream);
uint64_t recur_entry_r5a_scratch(uint64_t rows, uint32_t rank);
/* LoopCD-Hidden: rows of d, pushed = fin + omega (fin - ref), out = pushed rms(fin) / rms(pushed). out may be fin */
bool recur_cd(const float *fin, const float *ref, float omega, uint64_t rows, uint32_t d, float *out, void *stream);

#endif

/*
recur_lora_add
  math_ops.py's lora_delta (and grouped_wo_a_lora_delta: groups > 1), in F32 and added to y in place: mid = x a (each
  rank value a fixed order's sum: the block's parts, each a strided run over the input, then the parts in order), then
  y += scale (mid b) (rank values in order). the reference rounds its delta to the projection's dtype (BF16) before
  the add; osmos's projections are F32, so is the delta. false - nothing queued - for a rank not a power of two at most
  RECUR_RANK_MAX, in or out 0, groups 0, n 0, a pointer missing, or an x16 whose width (groups in) is not whole
  tiles.

recur_entry_r5a
  math_ops.py's entry_apply on F32 streams (osmos's: the reference rounds once to the anchor's BF16): three launches -
  each row's rms(anchor), rms(s), rms(s / rms(s)) into scratch; the row's rank values of pair a (pair read in place,
  never stored); then the row out. false for rank not a power of two at most RECUR_RANK_MAX, a size 0 or a pointer
  missing. the caller skips it where gs and gm are all zero (the reference's short circuit: the anchor itself).

recur_cd
  math_ops.py's loop_cd: one block a row, its two sums of squares by a fixed tree, then the row. omega 0 is the
  caller's to skip (the reference returns fin). false for rows or d 0 or a pointer missing.
*/
