/* the bridges' scalar steps, the same on the GPU and the CPU (kernels/recur_*.hip, src/recur/ref*.c): IEEE operations
   only (+ - * / sqrtf, and lane.h's exp), so a row's bits are the same wherever it runs (the C side built with
   -ffp-contract=off, as the HIP side is) */
#ifndef RECUR_MATH_H
#define RECUR_MATH_H

#include "lane.h"
#include "osmos/gpu/recur_bridge_ops.h"

#define RECUR_INV_SQRT_QUERY 0.125f /* 1 / sqrt(RECUR_QUERY): the depth attention's logit scale, exact */
#define RECUR_EXP_FLOOR -87.0f      /* below it lane_exp's result would be subnormal: the softmax weight is 0 there */

/* rms from a row-stream's sum of squares: sqrt(mean + eps), as both references */
LANE_FN float recur_rms(float sum, unsigned d) { return sqrtf(sum / (float)d + RECUR_EPS); }
/* e^x for x <= 0 (a logit less the row's greatest) */
LANE_FN float recur_softmax_exp(float x) { return x < RECUR_EXP_FLOOR ? 0.0f : lane_exp(x); }

#endif
