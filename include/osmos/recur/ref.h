#ifndef OSMOS_RECUR_REF_H
#define OSMOS_RECUR_REF_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/recur_bridge_ops.h"
#include "osmos/gpu/recur_ops.h"

/* the recur module's ops (osmos/gpu/recur_ops.h, recur_bridge_ops.h) on the CPU, each summing in its kernel's order:
   the host tests' arithmetic and the GPU tests' first oracle. the Dev structs' pointers are host memory here */

#define RECUR_REF_THREADS 256 /* the kernels' block (launch.h's kThreads): the parts and trees a sum is split into */

/* y[t][g out + o] += scale (x_t,g a_g b_g)[o] (recur_lora_add; l's a and b host memory): x row t at x + t xs (group
   g's at g in, the values the kernel reads: f16-rounded for an x16 input), y row t at y + t ys */
bool recur_ref_lora_add(const RecurLoraDev *l, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys);
/* R5-A's WorkspaceEntry of n tokens' hc streams of d (recur_entry_r5a) */
bool recur_ref_entry_r5a(const float *anchor, const float *s, const float *gs, const float *gm, const float *a,
                         const float *b, uint32_t hc, uint32_t d, uint32_t rank, uint32_t n, float *out);
/* LoopCD-Hidden of rows of d (recur_cd) */
bool recur_ref_cd(const float *fin, const float *ref, float omega, uint64_t rows, uint32_t d, float *out);

/* the q4x bridges (recur_v3_entry, recur_v3_mixer, recur_hist) */
bool recur_ref_v3_entry(const RecurGatedDev *e, const float *anchor, const float *s, uint32_t n, float *out);
bool recur_ref_v3_mixer(const RecurGatedDev *m, const float *x, const float *m_prev, uint32_t n, float *out);
bool recur_ref_hist(const RecurHistDev *h, const float *base, const float *const *prev, uint32_t K, uint32_t n,
                    const int32_t *prompt, float *out);
/* the bridges' shared pieces, for the ops above and the tests: a row-stream's sum of squares, and delta = B (A xin) */
float recur_ref_sumsq(const float *v, uint32_t d);
bool recur_ref_lowrank(const float *xin, uint32_t in, const float *a, const float *b, uint32_t rank, uint32_t out,
                       uint32_t n, float *delta);

#endif

/*
recur_ref_lora_add, recur_ref_entry_r5a, recur_ref_cd
  the kernels' arithmetic in their order (kernels/recur.hip): a low-rank product's value j the sum of
  RECUR_REF_THREADS / rank parts (part p over inputs p, p + parts, ... by fmaf), the parts added in order; a row's sum
  of squares each thread's strided fmaf run, then block_sum's tree (half the threads adding the other half's, 128 down
  to 1). F32 throughout, no contraction but the kernels' fmaf. lora_add and cd use +, *, / and sqrtf alone, correctly
  rounded on both sides: the GPU's bits. the entry's tanhf is each side's library's (ocml, libm): its gates an ulp
  apart at most, the entry's rows within a rel L2 of 1e-8 on the adapter's weights, not its bits. false - nothing
  written - for the shapes the kernels refuse (a rank not a power of two at most RECUR_RANK_MAX, a size 0, a pointer
  missing).

recur_ref_v3_entry, recur_ref_v3_mixer, recur_ref_hist, recur_ref_sumsq, recur_ref_lowrank
  each op of its kernel (kernels/recur_v3.hip, recur_hc.hip), the kernel's order kept step for step: a thread's
  strided fmaf run (RECUR_THREADS of them), then block_sum's tree; the low-rank product's parts and chunks; the depth
  attention's 4-part runs; lane.h's exp. so the GPU test compares bits, and the PyTorch fixtures
  (tools/convert/recur_q4x_cases.py) hold both to the references' math within F32's rounding. built with
  -ffp-contract=off (the Makefile's rule for src/recur), as the kernels are. RECUR_BREAK_FOR_TEST breaks them as it
  breaks the kernels, so a broken build fails the fixtures here too.
*/
