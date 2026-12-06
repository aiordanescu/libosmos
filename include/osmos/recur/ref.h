#ifndef OSMOS_RECUR_REF_H
#define OSMOS_RECUR_REF_H

#include <stdbool.h>
#include <stdint.h>

#include "osmos/gpu/recur_base_ops.h"
#include "osmos/gpu/recur_bridge_ops.h"

/* the bridges' and the loop's ops on the CPU, each sum in its kernel's order (osmos/gpu/recur_bridge_ops.h,
   recur_base_ops.h): the same bits as the GPU's, so the GPU tests' first oracle and the host tests' subject. the Dev
   structs' pointers are host memory here. false for what the kernel refuses, or out of memory */

bool recur_ref_v3_entry(const RecurGatedDev *e, const float *anchor, const float *s, uint32_t n, float *out);
bool recur_ref_v3_mixer(const RecurGatedDev *m, const float *x, const float *m_prev, uint32_t n, float *out);
bool recur_ref_hist(const RecurHistDev *h, const float *base, const float *const *prev, uint32_t K, uint32_t n,
                    const int32_t *prompt, float *out);
/* recur_lora_add with an F32 x (x16 is the GPU's alone) */
bool recur_ref_lora_add(const RecurLoraDev *l, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys);
bool recur_ref_cd(const float *fin, const float *ref, float omega, uint64_t rows, uint32_t d, float *out);

/* the shared pieces, for the ops above and the tests: a row-stream's sum of squares, and delta = B (A xin) */
float recur_ref_sumsq(const float *v, uint32_t d);
bool recur_ref_lowrank(const float *xin, uint32_t in, const float *a, const float *b, uint32_t rank, uint32_t out,
                       uint32_t n, float *delta);

#endif

/*
recur_ref_*
  each op of its kernel, the kernel's order kept step for step: a thread's strided fmaf run (RECUR_THREADS of them),
  then block_sum's tree; the low-rank product's parts and chunks; the depth attention's 4-part runs; lane.h's exp. so
  the GPU test compares bits, and the PyTorch fixtures (tools/convert/recur_cases.py) hold both to the references'
  math within F32's rounding. built with -ffp-contract=off (the Makefile's rule for src/recur), as the kernels are.
  RECUR_BREAK_FOR_TEST breaks them as it breaks the kernels, so a broken build fails the fixtures here too.
*/
