#ifndef OSMOS_GPU_RECUR_BASE_OPS_H
#define OSMOS_GPU_RECUR_BASE_OPS_H

#include <stdbool.h>
#include <stdint.h>

/* the loop's LoRA add and LoopCD-Hidden, F32 on the GPU, queued on `stream`: #93's ds4_lora_add and ds4_loop_cd
   (kernels/ds4_loop.hip on feat/r5a-loop) under the plan's names, the same code and bits - M1's kernels/recur.hip
   takes their place (this file goes then). every row's sums its own, in a fixed order: a token's bits whatever it is
   batched with; osmos/recur/ref.h repeats them on the CPU */

#define RECUR_LORA_RANK_MAX 256 /* a low rank's values at most: one block's threads */
#define RECUR_CD_EPS 1e-6f      /* rms(x) = sqrt(mean(x^2) + eps), both references' */

/* a low-rank adapter of one site on the device: each group's a ([in][rank]) then b ([rank][out]), the groups one
   after another; scale alpha / rank */
typedef struct RecurLoraDev
{
  const float *a, *b;
  uint32_t in, out, rank, groups;
  float scale;
} RecurLoraDev;

/* y[t][g out + o] += scale (x_t,g a_g b_g)[o] for n tokens: x row t at x + t xs (group g's at g in), or - x NULL - the
   tiled f16 x16 (mm.h's layout, rows groups in wide); y row t at y + t ys. mid: n groups rank floats of the caller's */
bool recur_lora_add(const RecurLoraDev *l, const float *x, uint32_t xs, const void *x16, uint32_t n, float *mid,
                    float *y, uint32_t ys, void *stream);
/* LoopCD-Hidden: rows of d, pushed = fin + omega (fin - ref), out = pushed rms(fin) / rms(pushed). out may be fin.
   d = hc n_embd: RMS over a token's streams ("global"); d = n_embd, rows n hc: per stream */
bool recur_cd(const float *fin, const float *ref, float omega, uint64_t rows, uint32_t d, float *out, void *stream);

#endif

/*
recur_lora_add
  mid = x a (each rank value a fixed order's sum: the block's parts - RECUR_LORA_RANK_MAX / rank of them - each a
  strided run over the input, then the parts in order), then y += scale (mid b) (rank values in order). false -
  nothing queued - for a rank not a power of two at most RECUR_LORA_RANK_MAX, in or out 0, groups 0, n 0, a pointer
  missing, or an x16 whose width (groups in) is not whole tiles.

recur_cd
  one block a row, its two sums of squares by a fixed tree, then the row. omega 0 is the caller's to skip (the
  references return fin). false for rows or d 0 or a pointer missing.
*/
