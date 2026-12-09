// the bridges' shared pieces (kernels/recur_v3.hip, kernels/recur_hc.hip): the fixed-order low-rank product and the
// softmax's exp - the order include/osmos/gpu/recur_bridge_ops.h states, which src/recur/ref.c repeats on the CPU
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

extern "C" {
#include "osmos/gpu/recur_bridge_ops.h"
}

namespace recur {

// scratch: the normalized inputs [n][in], the chunks' parts [chunks][n][rank], mid [n][rank], delta [n][hc d], s [n][hc d]
struct Scratch {
  float *xin, *parts, *mid, *delta, *s;
};
Scratch carve(float* scratch, uint32_t n, uint32_t hc, uint32_t d, uint32_t in, uint32_t rank);
inline uint32_t chunks(uint32_t in) { return (in + RECUR_CHUNK - 1) / RECUR_CHUNK; }
inline bool rank_ok(uint32_t r) { return r && r <= RECUR_THREADS && !(r & (r - 1)); }

// delta = B (A xin) for n rows: xin [n][in], a [in][rank], b [rank][out]
void lowrank(const float* xin, uint32_t in, const float* a, const float* b, uint32_t rank, uint32_t out, uint32_t n,
             const Scratch& s, hipStream_t stream);

}  // namespace recur
