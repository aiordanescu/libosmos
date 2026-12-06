#ifndef OSMOS_RECUR_REF_H
#define OSMOS_RECUR_REF_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/recur_ops.h"

/* the recur module's ops (osmos/gpu/recur_ops.h) on the CPU, each summing in its kernel's order: the host tests'
   arithmetic and the GPU tests' first oracle */

#define RECUR_REF_THREADS 256 /* the kernels' block (launch.h's kThreads): the parts and trees a sum is split into */

/* y[t][g out + o] += scale (x_t,g a_g b_g)[o] (recur_lora_add; l's a and b host memory): x row t at x + t xs (group
   g's at g in, the values the kernel reads: f16-rounded for an x16 input), y row t at y + t ys */
bool recur_ref_lora_add(const RecurLoraDev *l, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys);
/* R5-A's WorkspaceEntry of n tokens' hc streams of d (recur_entry_r5a) */
bool recur_ref_entry_r5a(const float *anchor, const float *s, const float *gs, const float *gm, const float *a,
                         const float *b, uint32_t hc, uint32_t d, uint32_t rank, uint32_t n, float *out);
/* LoopCD-Hidden of rows of d (recur_cd) */
bool recur_ref_cd(const float *fin, const float *ref, float omega, uint64_t rows, uint32_t d, float *out);

#endif

/*
recur_ref_lora_add, recur_ref_entry_r5a, recur_ref_cd
  the kernels' arithmetic in their order: a low-rank product's value j the sum of RECUR_REF_THREADS / rank parts (part
  p over inputs p, p + parts, ... by fmaf), the parts added in order; a row's sum of squares each thread's strided fmaf
  run, then block_sum's tree (half the threads adding the other half's, 128 down to 1). F32 throughout, no contraction
  but the kernels' fmaf. lora_add and cd use +, *, / and sqrtf alone, correctly rounded on both sides: the GPU's bits.
  the entry's tanhf is each side's library's (ocml, libm): its gates an ulp apart at most, the entry's rows within a
  rel L2 of 1e-8 on the adapter's weights, not its bits. false - nothing
  written - for the shapes the kernels refuse (a rank not a power of two at most RECUR_RANK_MAX, a size 0, a pointer
  missing).
*/
