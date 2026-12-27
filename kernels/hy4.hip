// Hy4-flash's small steps (include/osmos/gpu/hy4_ops.h): iHC and Engram's ends, the reference's order in F32
#include <cmath>
#include <cstdlib>

#include <hip/hip_fp16.h>

#include "port.h"

#include "block.h"
#include "launch.h"
#include "mv.h"
#include "paged.h"
#include "round.h"
#include "select.h"
#include "mla_row.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr int kThreads = 256;
constexpr int kRowThreads = 128;               // an Engram row's values, a thread each (a row at most this)
constexpr float kFp8Max = 448.0f;              // torch.finfo(float8_e4m3fn).max
constexpr float kAmaxFloor = 1e-12f;           // _fp8_round_trip's clamp(min=1e-12)
constexpr float kGateFloor = 1e-6f;            // the gate's clamp_min(1e-6) before its square root

// iHC's mixes in two launches: each token's dots with fn's rows and its sum of squares over kHcParts fixed slices of
// its flat streams (a block a slice: fn read by every block at once, not one), then a block a token sums the slices
// in order - pre, post, the pre-weighted sum, the sublayer's RMSNorm. the slices fixed: a token's bits whatever the step
constexpr uint32_t kHcParts = 32;

// a block a slice and kHcTok tokens: the slice's fn rows in LDS once (fn read a block, not a token), each token's
// dots and sum of squares the same thread's terms in the same order, the same block sums - a token's bits its own.
// All (rows + 1) reductions share a single LDS pass (exact binary tree order of block_sum<kThreads>: waves 0..7
// reduced in exact (0+4, 1+5, 2+6, 3+7) -> (+2) -> (+1) order, then shfl_down 16..1 -> 2 barriers/token instead of 90).
constexpr uint32_t kHcTok = 32;
template <uint32_t rows>
__global__ __launch_bounds__(kThreads) void hc_dot_kernel(const float* __restrict__ h, const float* __restrict__ fn,
                                                          uint32_t len, uint32_t n_tok, float* __restrict__ partial) {
  extern __shared__ float fs[];  // [rows][seg]
  __shared__ float rlds[rows + 1][kThreads];
  const uint32_t p = blockIdx.x, seg = len / kHcParts, i0 = p * seg;
  for (uint32_t k = threadIdx.x; k < rows * seg; k += kThreads) fs[k] = fn[(uint64_t) (k / seg) * len + i0 + k % seg];
  __syncthreads();
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (uint32_t t0 = blockIdx.y * kHcTok; t0 < n_tok; t0 += gridDim.y * kHcTok) {
    for (uint32_t t = t0; t < t0 + kHcTok && t < n_tok; t++) {
      const float* ht = h + (uint64_t) t * len;
      float dot[rows] = {}, sq = 0;
      for (uint32_t i = threadIdx.x; i < seg; i += kThreads) {
        const float v = ht[i0 + i];
        sq = fmaf(v, v, sq);
#pragma unroll
        for (uint32_t r = 0; r < rows; r++) dot[r] = fmaf(fs[r * seg + i], v, dot[r]);
      }
#pragma unroll
      for (uint32_t r = 0; r < rows; r++) rlds[r][threadIdx.x] = dot[r];
      rlds[rows][threadIdx.x] = sq;
      __syncthreads();
      float* out = partial + (uint64_t) t * (rows + 1) * kHcParts;
      for (uint32_t r = wave; r <= rows; r += kThreads / 32) {
        const float* row = rlds[r];
        const float a0 = row[lane] + row[lane + 128];
        const float a1 = row[lane + 32] + row[lane + 160];
        const float a2 = row[lane + 64] + row[lane + 192];
        const float a3 = row[lane + 96] + row[lane + 224];
        float v = (a0 + a2) + (a1 + a3);
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (lane == 0) out[r * kHcParts + p] = v;
      }
      __syncthreads();
    }
  }
}

template <uint32_t hc, uint32_t rows>
__global__ __launch_bounds__(kThreads) void hc_pre_kernel(const float* __restrict__ h, const float* __restrict__ partial,
                                                          const float* __restrict__ scale,
                                                          const float* __restrict__ base, uint32_t dim, float eps,
                                                          float hc_eps, float magnitude,
                                                          const float* __restrict__ norm_w, uint32_t n_tok,
                                                          float* __restrict__ x, float* __restrict__ post,
                                                          _Float16* __restrict__ x16, int32_t* overflow) {
  __shared__ float lds[kThreads];
  __shared__ float pre[hc], r_norm;
  const uint32_t t = blockIdx.x, len = hc * dim;
  if (t >= n_tok) {
    if (x16) {
      for (uint32_t d = threadIdx.x; d < dim; d += kThreads) x16[mm::x16_at(t, d, dim)] = (_Float16) 0.0f;
    }
    return;
  }
  const float* ht = h + (uint64_t) t * len;
  if (threadIdx.x < 32) {
    float a = 0;
    if (threadIdx.x <= rows) {
      const float* pt = partial + (uint64_t) t * (rows + 1) * kHcParts + (uint64_t) threadIdx.x * kHcParts;
      for (uint32_t p = 0; p < kHcParts; p++) a += pt[p];
    }
    const float sum_sq = __shfl(a, (int) rows, 32);
    const float inv = 1.0f / sqrtf(sum_sq / (float) len + eps);
    if (threadIdx.x < hc)
      pre[threadIdx.x] = sigmoid(a * inv * scale[0] + base[threadIdx.x]) + hc_eps;
    else if constexpr (rows == 2 * hc) {
      if (threadIdx.x < 2 * hc)
        post[(uint64_t) t * hc + (threadIdx.x - hc)] =
            magnitude * sigmoid(a * inv * scale[1] + base[threadIdx.x]) + hc_eps;
    }
  }
  __syncthreads();
  float* xt = x ? x + (uint64_t) t * dim : nullptr;
  float xs = 0;
  bool over = false;
  constexpr uint32_t kPreRegs = 16;
  if (dim <= kPreRegs * kThreads) {
    float reg[kPreRegs];
#pragma unroll
    for (uint32_t j = 0; j < kPreRegs; j++) {
      const uint32_t d = threadIdx.x + j * kThreads;
      if (d < dim) {
        float v = pre[0] * ht[d];
        for (uint32_t k = 1; k < hc; k++) v += pre[k] * ht[(uint64_t) k * dim + d];
        reg[j] = v;
        xs = fmaf(v, v, xs);
      }
    }
    xs = block_sum<kThreads>(xs, lds);
    const float rn = 1.0f / sqrtf(xs / (float) dim + eps);
#pragma unroll
    for (uint32_t j = 0; j < kPreRegs; j++) {
      const uint32_t d = threadIdx.x + j * kThreads;
      if (d < dim) {
        float o = norm_w[d] * (reg[j] * rn);
        if (xt) xt[d] = o;
        if (x16) {
          osmos_keep(o);
          over |= !(fabsf(o) <= mm::kF16Max);
          x16[mm::x16_at(t, d, dim)] = (_Float16) o;
        }
      }
    }
  } else {
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      float v = pre[0] * ht[d];
      for (uint32_t k = 1; k < hc; k++) v += pre[k] * ht[(uint64_t) k * dim + d];
      if (xt) xt[d] = v;
      xs = fmaf(v, v, xs);
    }
    xs = block_sum<kThreads>(xs, lds);
    if (threadIdx.x == 0) r_norm = 1.0f / sqrtf(xs / (float) dim + eps);
    __syncthreads();
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      float v;
      if (xt) {
        v = xt[d];
      } else {
        v = pre[0] * ht[d];
        for (uint32_t k = 1; k < hc; k++) v += pre[k] * ht[(uint64_t) k * dim + d];
      }
      float o = norm_w[d] * (v * r_norm);
      if (xt) xt[d] = o;
      if (x16) {
        osmos_keep(o);
        over |= !(fabsf(o) <= mm::kF16Max);
        x16[mm::x16_at(t, d, dim)] = (_Float16) o;
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

__global__ __launch_bounds__(kThreads) void hc_post_kernel(float* h, const float* y, const float* post, uint32_t hc,
                                                           uint32_t dim, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const uint32_t d = i % dim;
  const uint64_t tk = i / dim, t = tk / hc;
  h[i] = post[tk] * y[t * dim + d] + h[i];
}

// Fused (optional ops_add) + ops_rms + hy4_hc_post: exact bits of the 2-3 launches, reading x (and add) once into
// registers for dim <= 4096 (Hy4 D = 3072) and eliminating y DRAM write+read.
constexpr uint32_t kRmsHcRegs = 16;
__global__ __launch_bounds__(kThreads) void rms_hc_post_kernel(float* __restrict__ h, const float* __restrict__ x,
                                                               const float* __restrict__ add,
                                                               const float* __restrict__ norm_w, float eps,
                                                               const float* __restrict__ post, uint32_t hc,
                                                               uint32_t dim) {
  __shared__ float lds[kThreads];
  const uint32_t t = blockIdx.x;
  const float* xr = x + (uint64_t) t * dim;
  const float* ar = add ? add + (uint64_t) t * dim : nullptr;
  float ss = 0;
  if (dim <= kRmsHcRegs * kThreads) {
    float reg[kRmsHcRegs];
#pragma unroll
    for (uint32_t j = 0; j < kRmsHcRegs; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) {
        const float v = ar ? xr[i] + ar[i] : xr[i];
        reg[j] = v;
        ss += v * v;
      }
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    float pk[HY4_HC_MAX];
    for (uint32_t k = 0; k < hc; k++) pk[k] = post[(uint64_t) t * hc + k];
#pragma unroll
    for (uint32_t j = 0; j < kRmsHcRegs; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) {
        const float o = (reg[j] * r) * norm_w[i];
        for (uint32_t k = 0; k < hc; k++) {
          float* hk = h + ((uint64_t) t * hc + k) * dim + i;
          *hk = pk[k] * o + *hk;
        }
      }
    }
  } else {
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) {
      const float v = ar ? xr[i] + ar[i] : xr[i];
      ss += v * v;
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    float pk[HY4_HC_MAX];
    for (uint32_t k = 0; k < hc; k++) pk[k] = post[(uint64_t) t * hc + k];
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) {
      const float v = ar ? xr[i] + ar[i] : xr[i];
      const float o = (v * r) * norm_w[i];
      for (uint32_t k = 0; k < hc; k++) {
        float* hk = h + ((uint64_t) t * hc + k) * dim + i;
        *hk = pk[k] * o + *hk;
      }
    }
  }
}

// Fused hy4_rms_hc_post + next hc_dot_kernel<rows>: exact bits of both launches (each slice p = 0..31 updates
// its non-overlapping 1/32 slice of h[t] and accumulates the exact kHcParts=32 dot & sq partials without re-reading h).
template <uint32_t rows>
__global__ __launch_bounds__(kThreads) void rms_hc_post_dot_kernel(
    float* __restrict__ h, const float* __restrict__ x, const float* __restrict__ add, const float* __restrict__ norm_w,
    float eps, const float* __restrict__ post, uint32_t dim, uint32_t n_tok, uint32_t tok_step,
    const float* __restrict__ fn, float* __restrict__ partial) {
  extern __shared__ float fs[];
  __shared__ float rlds[rows + 1][kThreads];
  __shared__ float rms_lds[kThreads];
  constexpr uint32_t hc = HY4_HC_MAX;
  const uint32_t len = hc * dim, seg = len / kHcParts, p = blockIdx.x, i0 = p * seg;
  const uint32_t k = p / (kHcParts / hc), d0 = (p % (kHcParts / hc)) * seg;
  for (uint32_t q = threadIdx.x; q < rows * seg; q += kThreads) fs[q] = fn[(uint64_t) (q / seg) * len + i0 + q % seg];
  __syncthreads();
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (uint32_t t0 = blockIdx.y * tok_step; t0 < n_tok; t0 += gridDim.y * tok_step) {
    for (uint32_t t = t0; t < t0 + tok_step && t < n_tok; t++) {
      const float* xr = x + (uint64_t) t * dim;
      const float* ar = add ? add + (uint64_t) t * dim : nullptr;
      float ss = 0.0f;
      for (uint32_t i = threadIdx.x; i < dim; i += kThreads) {
        const float v = ar ? xr[i] + ar[i] : xr[i];
        ss += v * v;
      }
      const float rms_r = 1.0f / sqrtf(block_sum<kThreads>(ss, rms_lds) / (float) dim + eps);
      const float pk = post[(uint64_t) t * hc + k];
      float* ht = h + (uint64_t) t * len + i0;
      float dot[rows] = {}, sq = 0.0f;
      for (uint32_t i = threadIdx.x; i < seg; i += kThreads) {
        const uint32_t d = d0 + i;
        const float v = ar ? xr[d] + ar[d] : xr[d];
        const float o = (v * rms_r) * norm_w[d];
        const float hv = pk * o + ht[i];
        ht[i] = hv;
        sq = fmaf(hv, hv, sq);
#pragma unroll
        for (uint32_t r = 0; r < rows; r++) dot[r] = fmaf(fs[r * seg + i], hv, dot[r]);
      }
#pragma unroll
      for (uint32_t r = 0; r < rows; r++) rlds[r][threadIdx.x] = dot[r];
      rlds[rows][threadIdx.x] = sq;
      __syncthreads();
      float* out = partial + (uint64_t) t * (rows + 1) * kHcParts;
      for (uint32_t r = wave; r <= rows; r += kThreads / 32) {
        const float* row = rlds[r];
        const float a0 = row[lane] + row[lane + 128];
        const float a1 = row[lane + 32] + row[lane + 160];
        const float a2 = row[lane + 64] + row[lane + 192];
        const float a3 = row[lane + 96] + row[lane + 224];
        float v = (a0 + a2) + (a1 + a3);
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (lane == 0) out[r * kHcParts + p] = v;
      }
      __syncthreads();
    }
  }
}

// Step 1 of large-N fused post+dot on CUDA: compute per-token RMS reciprocal once (16 KB for N=4096, STACK:0).
__global__ __launch_bounds__(kThreads) void rms_inv_kernel(const float* __restrict__ x, const float* __restrict__ add,
                                                           float eps, uint32_t dim, float* __restrict__ out_r) {
  __shared__ float lds[kThreads];
  const uint32_t t = blockIdx.x;
  const float* xr = x + (uint64_t) t * dim;
  const float* ar = add ? add + (uint64_t) t * dim : nullptr;
  float ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    const float v = ar ? xr[i] + ar[i] : xr[i];
    ss += v * v;
  }
  const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
  if (threadIdx.x == 0u) out_r[t] = r;
}

// Step 2 of large-N fused post+dot on CUDA: updates each 1/32 slice of h in-place and accumulates exact kHcParts=32
// dot+sq partials without re-reading h from DRAM (eliminates 192 MB round-trip at N=4096, 0-ULP bit-exact).
template <uint32_t rows>
__global__ __launch_bounds__(kThreads, 2) void rms_hc_post_dot_pre_r_kernel(
    float* __restrict__ h, const float* __restrict__ x, const float* __restrict__ add, const float* __restrict__ norm_w,
    const float* __restrict__ rms_r, const float* __restrict__ post, uint32_t dim, uint32_t n_tok,
    const float* __restrict__ fn, float* __restrict__ partial) {
  extern __shared__ float fs[];
  __shared__ float rlds[rows + 1][kThreads];
  constexpr uint32_t hc = HY4_HC_MAX;
  const uint32_t len = hc * dim, seg = len / kHcParts, p = blockIdx.x, i0 = p * seg;
  const uint32_t k = p / (kHcParts / hc), d0 = (p % (kHcParts / hc)) * seg;
  for (uint32_t q = threadIdx.x; q < rows * seg; q += kThreads) fs[q] = fn[(uint64_t) (q / seg) * len + i0 + q % seg];
  __syncthreads();
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (uint32_t t0 = blockIdx.y * kHcTok; t0 < n_tok; t0 += gridDim.y * kHcTok) {
    for (uint32_t t = t0; t < t0 + kHcTok && t < n_tok; t++) {
      const float rms_rv = rms_r[t];
      const float pk = post[(uint64_t) t * hc + k];
      const float* xr = x + (uint64_t) t * dim + d0;
      const float* ar = add ? add + (uint64_t) t * dim + d0 : nullptr;
      float* ht = h + (uint64_t) t * len + i0;
      float dot[rows] = {}, sq = 0.0f;
      for (uint32_t i = threadIdx.x; i < seg; i += kThreads) {
        const float v = ar ? xr[i] + ar[i] : xr[i];
        const float o = (v * rms_rv) * norm_w[d0 + i];
        const float hv = pk * o + ht[i];
        ht[i] = hv;
        sq = fmaf(hv, hv, sq);
#pragma unroll
        for (uint32_t r = 0; r < rows; r++) dot[r] = fmaf(fs[r * seg + i], hv, dot[r]);
      }
#pragma unroll
      for (uint32_t r = 0; r < rows; r++) rlds[r][threadIdx.x] = dot[r];
      rlds[rows][threadIdx.x] = sq;
      __syncthreads();
      float* out = partial + (uint64_t) t * (rows + 1) * kHcParts;
      for (uint32_t r = wave; r <= rows; r += kThreads / 32) {
        const float* row = rlds[r];
        const float a0 = row[lane] + row[lane + 128];
        const float a1 = row[lane + 32] + row[lane + 160];
        const float a2 = row[lane + 64] + row[lane + 192];
        const float a3 = row[lane + 96] + row[lane + 224];
        float v = (a0 + a2) + (a1 + a3);
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (lane == 0) out[r * kHcParts + p] = v;
      }
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(256) void head_meta_kernel(int32_t* cnt, uint32_t* xo, uint32_t heads, int32_t n,
                                                        uint32_t stride) {
  const uint32_t h = threadIdx.x;
  if (h < heads) cnt[h] = n, xo[h] = h * stride;
}

__global__ __launch_bounds__(kThreads) void scatter_f32_kernel(float* dst, const float* src, const int32_t* where,
                                                               uint32_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) {
    const int32_t w = where[i];
    if (w >= 0) dst[w] = src[i];
  }
}

// Compact and remap MoE grouped-GEMM tables for one Tier-1 RAM -> VRAM bulk-DMA staging batch (or Tier-0 VRAM pass):
// 1 block per tile-run bucket compacts matching live entries into dense [first[r] .. first[r] + live) slots and zeroes
// [live .. cap[r]) so grouped GEMM launches shrink grid.y from E (512) to min(count[r], batch_n_exp) with zero host sync.
// Every expert writes to disjoint output slices, so compacted order is strictly 0-ULP identical.
__global__ __launch_bounds__(kThreads) void moe_stage_remap_kernel(
    const void* const* __restrict__ in0, const void* const* __restrict__ in1, const void* const* __restrict__ in2,
    const int32_t* __restrict__ in_cnt, const uint32_t* __restrict__ in_xg, const uint32_t* __restrict__ in_yg,
    const uint32_t* __restrict__ in_xd, const uint32_t* __restrict__ in_yd, Hy4StageRuns runs, uint64_t b_lo,
    uint64_t b_hi, uint64_t dst_vram, bool include_vram, uint64_t ram_lo, uint64_t ram_hi,
    const void** __restrict__ out0, const void** __restrict__ out1, const void** __restrict__ out2,
    int32_t* __restrict__ out_cnt, uint32_t* __restrict__ out_xg, uint32_t* __restrict__ out_yg,
    uint32_t* __restrict__ out_xd, uint32_t* __restrict__ out_yd) {
  const uint32_t r = blockIdx.x;
  if (r >= runs.n_runs) return;
  const uint32_t base = runs.first[r], in_n = runs.count[r], lim = runs.cap[r];
  if (!lim) return;
  __shared__ uint32_t s_cnt;
  if (threadIdx.x == 0u) s_cnt = 0u;
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < in_n; i += kThreads) {
    const uint32_t src = base + i;
    const int32_t c = in_cnt[src];
    if (c <= 0) continue;
    const void *vp0 = in0[src], *vp1 = in1[src], *vp2 = in2[src];
    if (!vp0 || !vp1 || !vp2) continue;
    const uint64_t p0 = (uint64_t) (uintptr_t) vp0;
    const uint64_t p1 = (uint64_t) (uintptr_t) vp1;
    const uint64_t p2 = (uint64_t) (uintptr_t) vp2;
    const bool in_batch = p0 >= b_lo && p0 < b_hi && p1 >= b_lo && p1 < b_hi && p2 >= b_lo && p2 < b_hi;
    const bool in_vram = !in_batch && include_vram && (p0 < ram_lo || p0 >= ram_hi) && (p1 < ram_lo || p1 >= ram_hi) &&
                         (p2 < ram_lo || p2 >= ram_hi);
    if (!in_batch && !in_vram) continue;
    const uint32_t d = atomicAdd(&s_cnt, 1u);
    if (d >= lim) continue;
    const uint32_t dst = base + d;
    if (in_batch) {
      out0[dst] = (const void*) (uintptr_t) (dst_vram + (p0 - b_lo));
      out1[dst] = (const void*) (uintptr_t) (dst_vram + (p1 - b_lo));
      out2[dst] = (const void*) (uintptr_t) (dst_vram + (p2 - b_lo));
    } else {
      out0[dst] = vp0;
      out1[dst] = vp1;
      out2[dst] = vp2;
    }
    out_cnt[dst] = c;
    out_xg[dst] = in_xg[src];
    out_yg[dst] = in_yg[src];
    out_xd[dst] = in_xd[src];
    out_yd[dst] = in_yd[src];
  }
  __syncthreads();
  const uint32_t live = s_cnt < lim ? s_cnt : lim;
  for (uint32_t i = live + threadIdx.x; i < lim; i += kThreads) out_cnt[base + i] = 0;
}

// a row a block: optional fused BF16 decode, then fp8 round trip (its amax a fixed tree), then its head's RMSNorm
template <bool IsBf16>
__global__ __launch_bounds__(kRowThreads) void engram_rows_kernel(const void* rows, const float* norm_w,
                                                                  uint32_t cols, uint32_t row_dim, float* emb) {
  __shared__ float lds[kRowThreads];
  const uint64_t r = blockIdx.x;
  const uint32_t c = r % cols, d = threadIdx.x;
  const bool live = d < row_dim;
  float x = 0.0f;
  if (live) {
    if constexpr (IsBf16)
      x = __uint_as_float((uint32_t) ((const uint16_t*) rows)[r * row_dim + d] << 16);
    else
      x = ((const float*) rows)[r * row_dim + d];
  }
  const float amax = block_max<kRowThreads>(fabsf(x), lds);
  const float s = fmaxf(amax, kAmaxFloor) / kFp8Max;
  const float q = rnd::e4m3(fminf(fmaxf(x / s, -kFp8Max), kFp8Max)) * s;
  const float v = x + (q - x);
  const float ss = block_sum<kRowThreads>(live ? v * v : 0.0f, lds);
  const float inv = 1.0f / sqrtf(ss / (float) row_dim + HY4_ENGRAM_EPS);
  if (live) emb[r * row_dim + d] = (v * inv) * norm_w[(uint64_t) c * row_dim + d];
}

// a block a (stream, token): single-pass register-cached (dim <= 4096) with 4-row 2-barrier wave reduction
// matching block_sum<kThreads> exact binary-tree order (saves 6 barriers/tok and eliminates 2nd read of h, value, vb)
constexpr uint32_t kEngRegs = 16;
__global__ __launch_bounds__(kThreads) void engram_update_kernel(float* __restrict__ h, const float* __restrict__ kv,
                                                                 const float* __restrict__ kv_b,
                                                                 const float* __restrict__ gate,
                                                                 const float* __restrict__ hc_scale,
                                                                 const float* __restrict__ pre_gamma, uint32_t n_tok,
                                                                 uint32_t hc, uint32_t dim) {
  __shared__ float rlds[4][kThreads];
  __shared__ float sums[4];
  const uint32_t k = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* kb = kv_b + (uint64_t) k * dim;
  const float* vb = kv_b + (uint64_t) hc * dim;
  const float* g = gate + (uint64_t) k * dim;
  const float* s = hc_scale + (uint64_t) k * dim;
  auto reduce4 = [&](float sk, float sh, float sv, float dot) {
    rlds[0][threadIdx.x] = sk;
    rlds[1][threadIdx.x] = sh;
    rlds[2][threadIdx.x] = sv;
    rlds[3][threadIdx.x] = dot;
    __syncthreads();
    if (wave < 4) {
      const float* row = rlds[wave];
      const float a0 = row[lane] + row[lane + 128];
      const float a1 = row[lane + 32] + row[lane + 160];
      const float a2 = row[lane + 64] + row[lane + 192];
      const float a3 = row[lane + 96] + row[lane + 224];
      float v = (a0 + a2) + (a1 + a3);
      v += __shfl_down(v, 16, 32);
      v += __shfl_down(v, 8, 32);
      v += __shfl_down(v, 4, 32);
      v += __shfl_down(v, 2, 32);
      v += __shfl_down(v, 1, 32);
      if (lane == 0) sums[wave] = v;
    }
    __syncthreads();
  };
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float* hk = h + ((uint64_t) t * hc + k) * dim;
    const float* key = kv + ((uint64_t) t * (hc + 1) + k) * dim;
    const float* value = kv + ((uint64_t) t * (hc + 1) + hc) * dim;
    float sk = 0, sh = 0, sv = 0, dot = 0;
    if (dim <= kEngRegs * kThreads) {
      float reg_h[kEngRegs], reg_v[kEngRegs];
#pragma unroll
      for (uint32_t j = 0; j < kEngRegs; j++) {
        const uint32_t d = threadIdx.x + j * kThreads;
        if (d < dim) {
          const float kd = key[d] + kb[d], hd = hk[d], vd = value[d] + vb[d];
          reg_h[j] = hd, reg_v[j] = vd;
          sk = fmaf(kd, kd, sk), sh = fmaf(hd, hd, sh), sv = fmaf(vd, vd, sv);
          dot = fmaf(kd * hd, g[d], dot);
        }
      }
      reduce4(sk, sh, sv, dot);
      const float rk = 1.0f / sqrtf(sums[0] / (float) dim + HY4_ENGRAM_EPS);
      const float rh = 1.0f / sqrtf(sums[1] / (float) dim + HY4_ENGRAM_EPS);
      const float rv = 1.0f / sqrtf(sums[2] / (float) dim + HY4_ENGRAM_EPS);
      const float x = sums[3] * rk * rh / sqrtf((float) dim);
      const float ax = fabsf(x);
      const float gk = sigmoid(x == 0.0f ? 0.0f : copysignf(sqrtf(ax < kGateFloor ? kGateFloor : ax), x));
#pragma unroll
      for (uint32_t j = 0; j < kEngRegs; j++) {
        const uint32_t d = threadIdx.x + j * kThreads;
        if (d < dim) {
          const float v = pre_gamma[d] * (reg_v[j] * rv);
          hk[d] = reg_h[j] + (gk * v + s[d] * v);
        }
      }
    } else {
      for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
        const float kd = key[d] + kb[d], hd = hk[d], vd = value[d] + vb[d];
        sk = fmaf(kd, kd, sk), sh = fmaf(hd, hd, sh), sv = fmaf(vd, vd, sv);
        dot = fmaf(kd * hd, g[d], dot);
      }
      reduce4(sk, sh, sv, dot);
      const float rk = 1.0f / sqrtf(sums[0] / (float) dim + HY4_ENGRAM_EPS);
      const float rh = 1.0f / sqrtf(sums[1] / (float) dim + HY4_ENGRAM_EPS);
      const float rv = 1.0f / sqrtf(sums[2] / (float) dim + HY4_ENGRAM_EPS);
      const float x = sums[3] * rk * rh / sqrtf((float) dim);
      const float ax = fabsf(x);
      const float gk = sigmoid(x == 0.0f ? 0.0f : copysignf(sqrtf(ax < kGateFloor ? kGateFloor : ax), x));
      for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
        const float v = pre_gamma[d] * ((value[d] + vb[d]) * rv);
        hk[d] = hk[d] + (gk * v + s[d] * v);
      }
    }
  }
}

// gated MLA, absorbed: a cache row's layout mla_row.h's
using namespace mla;
using paged::ctz_u32;
using paged::phys_row;
inline bool pow2(uint32_t x) { return paged::is_pow2(x); }

// pair i of x (x[2i], x[2i + 1]) rotated by angle pos * freqs[i]: the reference's x cos + rotate_half(x) sin
__device__ inline void rope_pair(const float* in, float* out, uint32_t i, int32_t pos, const float* freqs) {
  const float a = (float) pos * freqs[i], c = cosf(a), s = sinf(a);
  const float x0 = in[2 * i], x1 = in[2 * i + 1];
  out[2 * i] = x0 * c + (-x1) * s;
  out[2 * i + 1] = x1 * c + x0 * s;
}

__device__ inline void mla_kv_body(const float* in, const float* norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                                   const float* freqs, int32_t p, uint8_t* cache, uint32_t slots,
                                   const int32_t* block_table, uint32_t page_shift, bool q8) {
  if (p < 0) return;
  __shared__ float lds[kThreads];
  const uint64_t dst_row =
      block_table ? phys_row((uint32_t) p, block_table, page_shift) : (uint64_t) (slots ? (uint32_t) p % slots : (uint32_t) p);
  uint8_t* out = cache + dst_row * mla_row_bytes(latent, rope_dim, q8);
  float ss = 0;
  for (uint32_t d = threadIdx.x; d < latent; d += kThreads) ss = fmaf(in[d], in[d], ss);
  ss = block_sum<kThreads>(ss, lds);
  const float r = 1.0f / sqrtf(ss / (float) latent + eps);
  float* rope_out = (float*) (out + (q8 ? (uint64_t) latent / 32 * 34 : (uint64_t) latent * 4));
  if (!q8) {
    for (uint32_t d = threadIdx.x; d < latent; d += kThreads) ((float*) out)[d] = norm_w[d] * (in[d] * r);
  } else {
    const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nblk = latent >> 5;
    for (uint32_t bl = wave; bl < nblk; bl += kThreads / 32) {
      const uint32_t d = bl * 32 + lane;
      const float v = norm_w[d] * (in[d] * r);
      q8_0_wave_store(v, out + (uint64_t) bl * 34, lane);
    }
  }
  for (uint32_t i = threadIdx.x; i < rope_dim / 2; i += kThreads) rope_pair(in + latent, rope_out, i, p, freqs);
}

__global__ __launch_bounds__(kThreads) void mla_kv_kernel(const float* kva, const float* norm_w, uint32_t latent,
                                                          uint32_t rope_dim, float eps, const float* freqs,
                                                          const int32_t* pos, uint8_t* cache, uint32_t slots,
                                                          const int32_t* block_table, uint32_t page_shift, bool q8) {
  const uint32_t t = blockIdx.x, row = latent + rope_dim;
  mla_kv_body(kva + (uint64_t) t * row, norm_w, latent, rope_dim, eps, freqs, pos[t], cache, slots, block_table,
              page_shift, q8);
}

// Fused Q8_0 per-head matvec + rope (hy4_mla_q) and per-head matvec + sigmoid gate (hy4_mla_out):
// 1..8 tokens via mv::rows_of_out; > 8 tokens via mv::wide_body (NW = 12/16/20/24, reading weights 3x fewer times)
struct GatedOut {
  float* y;
  const float* gate;
  uint32_t ys;
  struct Row {
    float* y;
    const float* g;
    uint32_t ys;
    __device__ inline void put(uint32_t t, float s) const {
      const uint64_t o = (uint64_t) t * ys;
      y[o] = s * sigmoid(g[o]);
    }
  };
  __device__ inline Row at(uint32_t r) const { return {y + r, gate + r, ys}; }
};

struct GatedX16Out {
  _Float16* x16;
  const float* gate;
  uint32_t col0, ys;
  int32_t* overflow;
  struct Row {
    _Float16* x16;
    const float* g;
    uint32_t col, ys;
    int32_t* overflow;
    __device__ inline void put(uint32_t t, float s) const {
      float v = s * sigmoid(g[(uint64_t) t * ys]);
      osmos_keep(v);
      if (!(fabsf(v) <= mm::kF16Max)) atomicOr(overflow, 1);
      x16[mm::x16_at(t, col, ys)] = (_Float16) v;
    }
  };
  __device__ inline Row at(uint32_t r) const { return {x16, gate + r, col0 + r, ys, overflow}; }
};

template <int NT, int R, int U>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void heads_mv_q_kernel(
    const uint8_t* __restrict__ base, uint64_t head_bytes, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t xh, uint32_t xs, float* __restrict__ y, uint32_t yh, uint32_t ys, uint32_t rope_dim,
    const float* __restrict__ freqs, const int32_t* __restrict__ pos) {
  const uint32_t h = blockIdx.y;
  mv::rows_of<quant::kQ8_0, NT, R, U>(base + (uint64_t) h * head_bytes, rows, cols, x + (uint64_t) h * xh, xs,
                                      y + (uint64_t) h * yh, ys);
  if (blockIdx.x == 0) {
    const uint32_t half_rd = rope_dim >> 1;
    for (uint32_t idx = threadIdx.x; idx < (uint32_t) NT * half_rd; idx += mv::kWave * mv::kWavesPerBlock) {
      const uint32_t t = idx / half_rd, i = idx % half_rd;
      const float* in = x + (uint64_t) t * xs + (uint64_t) h * xh + cols;
      float* out = y + (uint64_t) t * ys + (uint64_t) h * yh + rows;
      rope_pair(in, out, i, pos[t], freqs);
    }
  }
}

template <int R, int NW>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void heads_mv_q_wide_kernel(
    const uint8_t* __restrict__ base, uint64_t head_bytes, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t xh, uint32_t xs, uint32_t n_tok, float* __restrict__ y, uint32_t yh, uint32_t ys, uint32_t rope_dim,
    const float* __restrict__ freqs, const int32_t* __restrict__ pos) {
  __shared__ float4 xl[NW][2][mv::kWave];
  const uint32_t h = blockIdx.z;
  mv::wide_body<quant::kQ8_0, R, NW, mv::PlainOut>(base + (uint64_t) h * head_bytes, rows, cols, x + (uint64_t) h * xh,
                                                  xs, n_tok, mv::PlainOut{y + (uint64_t) h * yh, ys}, xl);
  if (blockIdx.x == 0) {
    const uint32_t t0 = blockIdx.y * NW, nt = n_tok - t0 < (uint32_t) NW ? n_tok - t0 : (uint32_t) NW;
    const uint32_t half_rd = rope_dim >> 1;
    for (uint32_t idx = threadIdx.x; idx < nt * half_rd; idx += mv::kWave * mv::kWavesPerBlock) {
      const uint32_t t = t0 + idx / half_rd, i = idx % half_rd;
      const float* in = x + (uint64_t) t * xs + (uint64_t) h * xh + cols;
      float* out = y + (uint64_t) t * ys + (uint64_t) h * yh + rows;
      rope_pair(in, out, i, pos[t], freqs);
    }
  }
}

template <int NT, int R, int U>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void heads_mv_out_kernel(
    const uint8_t* __restrict__ base, uint64_t head_bytes, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t xh, uint32_t xs, float* __restrict__ y, const float* __restrict__ gate, uint32_t yh, uint32_t ys) {
  const uint32_t h = blockIdx.y;
  mv::rows_of_out<quant::kQ8_0, NT, R, U, mv::kWavesPerBlock, GatedOut>(
      base + (uint64_t) h * head_bytes, rows, cols, x + (uint64_t) h * xh, xs,
      GatedOut{y + (uint64_t) h * yh, gate + (uint64_t) h * yh, ys});
}

template <int R, int NW>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void heads_mv_out_wide_kernel(
    const uint8_t* __restrict__ base, uint64_t head_bytes, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t xh, uint32_t xs, uint32_t n_tok, float* __restrict__ y, const float* __restrict__ gate, uint32_t yh,
    uint32_t ys) {
  __shared__ float4 xl[NW][2][mv::kWave];
  const uint32_t h = blockIdx.z;
  mv::wide_body<quant::kQ8_0, R, NW, GatedOut, !osmos_cuda>(
      base + (uint64_t) h * head_bytes, rows, cols, x + (uint64_t) h * xh, xs, n_tok,
      GatedOut{y + (uint64_t) h * yh, gate + (uint64_t) h * yh, ys}, xl);
}

template <int NT, int R, int U>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void heads_mv_out_x16_kernel(
    const uint8_t* __restrict__ base, uint64_t head_bytes, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t xh, uint32_t xs, _Float16* __restrict__ x16, const float* __restrict__ gate, uint32_t yh, uint32_t ys,
    int32_t* overflow) {
  const uint32_t h = blockIdx.y;
  mv::rows_of_out<quant::kQ8_0, NT, R, U, mv::kWavesPerBlock, GatedX16Out>(
      base + (uint64_t) h * head_bytes, rows, cols, x + (uint64_t) h * xh, xs,
      GatedX16Out{x16, gate + (uint64_t) h * yh, h * yh, ys, overflow});
  if ((threadIdx.x & (mv::kWave - 1)) == 0) {
    const uint32_t r0 = (blockIdx.x * mv::kWavesPerBlock + (threadIdx.x / mv::kWave)) * (uint32_t) R;
    const uint32_t pad = ((uint32_t) NT + mm::kTile - 1u) / mm::kTile * mm::kTile;
    for (int q = 0; q < R; q++) {
      if (r0 + (uint32_t) q < rows) {
        const uint32_t col = h * yh + r0 + (uint32_t) q;
        for (uint32_t t = (uint32_t) NT; t < pad; t++) x16[mm::x16_at(t, col, ys)] = (_Float16) 0.0f;
      }
    }
  }
}

template <int R, int NW>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void heads_mv_out_x16_wide_kernel(
    const uint8_t* __restrict__ base, uint64_t head_bytes, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t xh, uint32_t xs, uint32_t n_tok, _Float16* __restrict__ x16, const float* __restrict__ gate, uint32_t yh,
    uint32_t ys, int32_t* overflow) {
  __shared__ float4 xl[NW][2][mv::kWave];
  const uint32_t h = blockIdx.z;
  mv::wide_body<quant::kQ8_0, R, NW, GatedX16Out, !osmos_cuda>(
      base + (uint64_t) h * head_bytes, rows, cols, x + (uint64_t) h * xh, xs, n_tok,
      GatedX16Out{x16, gate + (uint64_t) h * yh, h * yh, ys, overflow}, xl);
  const uint32_t pad = (n_tok + mm::kTile - 1u) / mm::kTile * mm::kTile;
  if ((blockIdx.y + 1u) * (uint32_t) NW >= n_tok && n_tok < pad && (threadIdx.x & (mv::kWave - 1)) == 0) {
    const uint32_t r0 = (blockIdx.x * mv::kWavesPerBlock + (threadIdx.x / mv::kWave)) * (uint32_t) R;
    for (int q = 0; q < R; q++) {
      if (r0 + (uint32_t) q < rows) {
        const uint32_t col = h * yh + r0 + (uint32_t) q;
        for (uint32_t t = n_tok; t < pad; t++) x16[mm::x16_at(t, col, ys)] = (_Float16) 0.0f;
      }
    }
  }
}

template <int NT>
bool launch_heads_out_x16(const uint8_t* base, uint64_t head_bytes, uint32_t heads, uint32_t rows, uint32_t cols,
                          const float* x, uint32_t xh, uint32_t xs, _Float16* x16, const float* gate, uint32_t yh,
                          uint32_t ys, int32_t* overflow, hipStream_t s) {
  constexpr int R = NT > 4 ? 2 : 1;
  constexpr uint32_t per_block = mv::kWavesPerBlock * R;
  heads_mv_out_x16_kernel<NT, R, 1><<<dim3((rows + per_block - 1) / per_block, heads), mv::kWave * mv::kWavesPerBlock,
                                      0, s>>>(base, head_bytes, rows, cols, x, xh, xs, x16, gate, yh, ys, overflow);
  return ok();
}

template <int R, int NW>
bool launch_heads_out_x16_wide(const uint8_t* base, uint64_t head_bytes, uint32_t heads, uint32_t rows, uint32_t cols,
                               const float* x, uint32_t xh, uint32_t xs, uint32_t n_tok, _Float16* x16,
                               const float* gate, uint32_t yh, uint32_t ys, int32_t* overflow, hipStream_t s) {
  constexpr uint32_t per_block = mv::kWavesPerBlock * R;
  const uint32_t rb = (rows + per_block - 1) / per_block;
  const uint32_t ty = (n_tok + (uint32_t) NW - 1u) / (uint32_t) NW;
  heads_mv_out_x16_wide_kernel<R, NW><<<dim3(rb, ty, heads), mv::kWave * mv::kWavesPerBlock, 0, s>>>(
      base, head_bytes, rows, cols, x, xh, xs, n_tok, x16, gate, yh, ys, overflow);
  return ok();
}

constexpr int pick_heads_wide(uint32_t n_tok) {
  if (n_tok <= 12) return 12;
  if (n_tok <= 16) return 16;
  if (n_tok <= 20) return 20;
  if (n_tok <= 24) return 24;
  if (n_tok <= 32) return 16;
  if (n_tok <= 40) return 20;
  if (n_tok <= 48) return 24;
  if (n_tok <= 60) return 20;
  if (n_tok <= 64) return 16;
  return (n_tok + 19) / 20 < (n_tok + 15) / 16 ? 20 : 16;
}

template <int NT>
bool launch_heads_q(const uint8_t* base, uint64_t head_bytes, uint32_t heads, uint32_t rows, uint32_t cols,
                    const float* x, uint32_t xh, uint32_t xs, float* y, uint32_t yh, uint32_t ys, uint32_t rope_dim,
                    const float* freqs, const int32_t* pos, hipStream_t s) {
  constexpr int R = (!osmos_cuda && NT == 1) ? 2 : (NT > 4 ? 2 : 1);
  constexpr uint32_t per_block = mv::kWavesPerBlock * R;
  heads_mv_q_kernel<NT, R, 1><<<dim3((rows + per_block - 1) / per_block, heads), mv::kWave * mv::kWavesPerBlock, 0, s>>>(
      base, head_bytes, rows, cols, x, xh, xs, y, yh, ys, rope_dim, freqs, pos);
  return ok();
}

template <int R, int NW>
bool launch_heads_q_wide(const uint8_t* base, uint64_t head_bytes, uint32_t heads, uint32_t rows, uint32_t cols,
                         const float* x, uint32_t xh, uint32_t xs, uint32_t n_tok, float* y, uint32_t yh, uint32_t ys,
                         uint32_t rope_dim, const float* freqs, const int32_t* pos, hipStream_t s) {
  constexpr uint32_t per_block = mv::kWavesPerBlock * R;
  const uint32_t rb = (rows + per_block - 1) / per_block;
  const uint32_t chunk = launches::kMaxGridY * (uint32_t) NW;
  for (uint32_t t0 = 0; t0 < n_tok; t0 += chunk) {
    const uint32_t nt = n_tok - t0 < chunk ? n_tok - t0 : chunk;
    const uint32_t tb = (nt + (uint32_t) NW - 1) / (uint32_t) NW;
    heads_mv_q_wide_kernel<R, NW><<<dim3(rb, tb, heads), mv::kWave * mv::kWavesPerBlock, 0, s>>>(
        base, head_bytes, rows, cols, x + (uint64_t) t0 * xs, xh, xs, nt, y + (uint64_t) t0 * ys, yh, ys, rope_dim,
        freqs, pos + t0);
    if (!ok()) return false;
  }
  return true;
}

template <int NT>
bool launch_heads_out(const uint8_t* base, uint64_t head_bytes, uint32_t heads, uint32_t rows, uint32_t cols,
                      const float* x, uint32_t xh, uint32_t xs, float* y, const float* gate, uint32_t yh, uint32_t ys,
                      hipStream_t s) {
  constexpr int R = NT > 4 ? 2 : 1;
  constexpr int U = (!osmos_cuda && NT <= 4) ? 2 : 1;
  constexpr uint32_t per_block = mv::kWavesPerBlock * R;
  heads_mv_out_kernel<NT, R, U><<<dim3((rows + per_block - 1) / per_block, heads), mv::kWave * mv::kWavesPerBlock, 0,
                                  s>>>(base, head_bytes, rows, cols, x, xh, xs, y, gate, yh, ys);
  return ok();
}

template <int R, int NW>
bool launch_heads_out_wide(const uint8_t* base, uint64_t head_bytes, uint32_t heads, uint32_t rows, uint32_t cols,
                           const float* x, uint32_t xh, uint32_t xs, uint32_t n_tok, float* y, const float* gate,
                           uint32_t yh, uint32_t ys, hipStream_t s) {
  constexpr uint32_t per_block = mv::kWavesPerBlock * R;
  const uint32_t rb = (rows + per_block - 1) / per_block;
  const uint32_t chunk = launches::kMaxGridY * (uint32_t) NW;
  for (uint32_t t0 = 0; t0 < n_tok; t0 += chunk) {
    const uint32_t nt = n_tok - t0 < chunk ? n_tok - t0 : chunk;
    const uint32_t tb = (nt + (uint32_t) NW - 1) / (uint32_t) NW;
    heads_mv_out_wide_kernel<R, NW><<<dim3(rb, tb, heads), mv::kWave * mv::kWavesPerBlock, 0, s>>>(
        base, head_bytes, rows, cols, x + (uint64_t) t0 * xs, xh, xs, nt, y + (uint64_t) t0 * ys,
        gate + (uint64_t) t0 * ys, yh, ys);
    if (!ok()) return false;
  }
  return true;
}

struct KvItem {
  Hy4KvRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct KvBatch {
  KvItem r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void mla_kv_runs_kernel(KvBatch<N> b, const float* norm_w, uint32_t latent,
                                                               uint32_t rope_dim, float eps, const float* freqs,
                                                               uint32_t slots, bool q8) {
  const KvItem& item = b.r[blockIdx.y];
  const Hy4KvRun& run = item.r;
  const uint32_t t = blockIdx.x, row = latent + rope_dim;
  if (t >= run.n_tok) return;
  mla_kv_body(run.kva + (uint64_t) t * row, norm_w, latent, rope_dim, eps, freqs, run.pos[t], (uint8_t*) run.cache,
              slots, run.block_table, item.page_shift, q8);
}

template <uint32_t N>
bool launch_mla_kv_n(const Hy4KvRun* runs, uint32_t m, const float* norm_w, uint32_t latent, uint32_t rope_dim,
                     float eps, const float* freqs, uint32_t slots, bool q8, hipStream_t s) {
  KvBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = {runs[i], runs[i].block_table ? ctz_u32(runs[i].page_size) : 0u};
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
  }
  mla_kv_runs_kernel<N><<<dim3(max_tok, m), kThreads, 0, s>>>(b, norm_w, latent, rope_dim, eps, freqs, slots, q8);
  return ok();
}

// each head's rope part of q (its last rope_dim) roped at pos[t] into qa's: 1 block/token caches cos/sin across heads
constexpr uint32_t kRopeCacheMax = 64;
__global__ __launch_bounds__(kThreads) void q_rope_kernel(const float* __restrict__ q, uint32_t n_tok, uint32_t heads,
                                                          uint32_t qk, uint32_t row, uint32_t rope_dim,
                                                          const float* __restrict__ freqs, const int32_t* __restrict__ pos,
                                                          float* __restrict__ qa) {
  __shared__ float cs[kRopeCacheMax], sn[kRopeCacheMax];
  const uint32_t half = rope_dim >> 1, total = heads * half;
  const bool cached = half <= kRopeCacheMax;
  for (uint32_t t = blockIdx.x; t < n_tok; t += gridDim.x) {
    const int32_t p = pos[t];
    if (cached) {
      if (threadIdx.x < half) {
        const float a = (float) p * freqs[threadIdx.x];
        cs[threadIdx.x] = cosf(a), sn[threadIdx.x] = sinf(a);
      }
      __syncthreads();
    }
    for (uint32_t j = threadIdx.x; j < total; j += kThreads) {
      const uint32_t h = j / half, i = j % half;
      const float* in = q + ((uint64_t) t * heads + h) * qk + qk - rope_dim;
      float* out = qa + ((uint64_t) t * heads + h) * row + row - rope_dim;
      if (cached) {
        const float c = cs[i], s = sn[i], x0 = in[2 * i], x1 = in[2 * i + 1];
        out[2 * i] = x0 * c + (-x1) * s;
        out[2 * i + 1] = x1 * c + x0 * s;
      } else {
        rope_pair(in, out, i, p, freqs);
      }
    }
    if (cached && t + gridDim.x < n_tok) __syncthreads();
  }
}

// q_rope_kernel's values as f16 rows (qa f16): a thread 4 pairs, its two float4s in and one 16-byte store out
constexpr uint32_t kRope16Pairs = 4;
__global__ __launch_bounds__(kThreads) void q_rope16_kernel(const float* __restrict__ q, uint32_t n_tok, uint32_t heads,
                                                            uint32_t qk, uint32_t row, uint32_t rope_dim,
                                                            const float* __restrict__ freqs,
                                                            const int32_t* __restrict__ pos,
                                                            _Float16* __restrict__ qa) {
  __shared__ float cs[kRopeCacheMax], sn[kRopeCacheMax];
  const uint32_t half = rope_dim >> 1, per = half / kRope16Pairs, total = heads * per;
  for (uint32_t t = blockIdx.x; t < n_tok; t += gridDim.x) {
    const int32_t p = pos[t];
    if (threadIdx.x < half) {
      const float a = (float) p * freqs[threadIdx.x];
      cs[threadIdx.x] = cosf(a), sn[threadIdx.x] = sinf(a);
    }
    __syncthreads();
    for (uint32_t j = threadIdx.x; j < total; j += kThreads) {
      const uint32_t h = j / per, i = j % per * kRope16Pairs;
      const float4* in = (const float4*) (q + ((uint64_t) t * heads + h) * qk + qk - rope_dim + 2 * i);
      const float4 a = in[0], b = in[1];
      const float x[2 * kRope16Pairs] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      __attribute__((aligned(16))) _Float16 o[2 * kRope16Pairs];
#pragma unroll
      for (uint32_t k = 0; k < kRope16Pairs; k++) {
        const float c = cs[i + k], s = sn[i + k], x0 = x[2 * k], x1 = x[2 * k + 1];
        float y0 = x0 * c + (-x1) * s, y1 = x1 * c + x0 * s;
        osmos_keep(y0);
        osmos_keep(y1);
        o[2 * k] = (_Float16) y0, o[2 * k + 1] = (_Float16) y1;
      }
      *(uint4*) (qa + ((uint64_t) t * heads + h) * row + row - rope_dim + 2 * i) = *(const uint4*) o;
    }
    if (t + gridDim.x < n_tok) __syncthreads();
  }
}

// out *= sigmoid(gate), elementwise (scalar + float4 vectorized)
__global__ __launch_bounds__(kThreads) void gate_kernel(float* __restrict__ out, const float* __restrict__ gate,
                                                        uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) out[i] = out[i] * sigmoid(gate[i]);
}

__global__ __launch_bounds__(kThreads) void gate4_kernel(float4* __restrict__ out, const float4* __restrict__ gate,
                                                         uint64_t n4) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n4) {
    const float4 o = out[i], g = gate[i];
    out[i] = make_float4(o.x * sigmoid(g.x), o.y * sigmoid(g.y), o.z * sigmoid(g.z), o.w * sigmoid(g.w));
  }
}

// Fused hy4_gate_mul + mm_x16 (out may be NULL to skip F32 write, or == in): 8 cols/thread in tiled x16 order
constexpr uint32_t kGateRun = 8;
__global__ __launch_bounds__(kThreads) void gate_mul_x16_kernel(const float* __restrict__ in,
                                                                const float* __restrict__ gate, uint32_t cols,
                                                                uint32_t n_tok, float* __restrict__ out,
                                                                _Float16* __restrict__ x16, int32_t* overflow) {
  const uint64_t o = ((uint64_t) blockIdx.x * kThreads + threadIdx.x) * kGateRun;
  const uint64_t tile = (uint64_t) mm::kTile * cols;
  const uint32_t in_off = (uint32_t) (o % tile), frag = in_off % mm::kFrag;
  const uint32_t t = (uint32_t) (o / tile) * mm::kTile + frag / mm::kTile;
  const uint32_t pad = (n_tok + mm::kTile - 1u) / mm::kTile * mm::kTile;
  if (t >= pad) return;
  const uint32_t c = in_off / mm::kFrag * mm::kTile + frag % mm::kTile;
  _Float16 h[kGateRun];
  bool over = false;
  if (t < n_tok) {
    const uint64_t base = (uint64_t) t * cols + c;
    const float4* ip = (const float4*) (in + base);
    const float4* gp = (const float4*) (gate + base);
    const float4 ia = ip[0], ib = ip[1], ga = gp[0], gb = gp[1];
    float v[kGateRun] = {ia.x * sigmoid(ga.x), ia.y * sigmoid(ga.y), ia.z * sigmoid(ga.z), ia.w * sigmoid(ga.w),
                         ib.x * sigmoid(gb.x), ib.y * sigmoid(gb.y), ib.z * sigmoid(gb.z), ib.w * sigmoid(gb.w)};
    if (out) {
      float4* op = (float4*) (out + base);
      op[0] = make_float4(v[0], v[1], v[2], v[3]);
      op[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
#pragma unroll
    for (uint32_t j = 0; j < kGateRun; j++) {
      osmos_keep(v[j]);
      over |= !(fabsf(v[j]) <= mm::kF16Max);
      h[j] = (_Float16) v[j];
    }
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kGateRun; j++) h[j] = (_Float16) 0.0f;
  }
  if (over) atomicOr(overflow, 1);
  __builtin_memcpy(x16 + o, h, sizeof h);
}

// the compressed indexer. a group's keys pooled: a thread a dimension (dim at most kIxDim)
constexpr uint32_t kIxDim = 128, kIxPoolMax = 8;

__device__ inline void ix_pool_body(const float* keys, const uint8_t* w_value, const uint8_t* w_gate, const float* ape,
                                    const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps,
                                    const float* freqs, uint32_t g, float* groups, uint32_t slots,
                                    const int32_t* block_table, uint32_t gpp_shift) {
  __shared__ float ks[kIxPoolMax][kIxDim], out[kIxDim], lds[kIxDim], roped[kIxDim];
  const uint32_t i = threadIdx.x;
  const bool live = i < dim;
  for (uint32_t s = 0; s < pool; s++) {  // (slots: the keys a ring, a position's row its place mod slots)
    const uint64_t p = (uint64_t) g * pool + s;
    ks[s][i] = live ? keys[(slots ? p % slots : p) * dim + i] : 0.0f;
  }
  __syncthreads();
  float v[kIxPoolMax], gt[kIxPoolMax], m = -INFINITY;
  const uint64_t row_bytes = dim / kQ8Block * kQ8Bytes;
  if (live) {
    for (uint32_t s = 0; s < pool; s++) v[s] = 0.0f, gt[s] = 0.0f;
    const uint8_t* wv_row = w_value + (uint64_t) i * row_bytes;
    const uint8_t* wg_row = w_gate + (uint64_t) i * row_bytes;
    for (uint32_t b = 0; b < dim / kQ8Block; b++) {
      const uint8_t* bv = wv_row + (uint64_t) b * kQ8Bytes;
      const uint8_t* bg = wg_row + (uint64_t) b * kQ8Bytes;
      uint16_t dv16, dg16;
      __builtin_memcpy(&dv16, bv, 2);
      __builtin_memcpy(&dg16, bg, 2);
      const float dv = __half2float(__ushort_as_half(dv16)), dg = __half2float(__ushort_as_half(dg16));
#pragma unroll
      for (uint32_t k = 0; k < kQ8Block; k++) {
        const uint32_t j = b * kQ8Block + k;
        const float wv = __fmul_rn((float) (int8_t) bv[2 + k], dv);
        const float wg = __fmul_rn((float) (int8_t) bg[2 + k], dg);
#pragma unroll
        for (uint32_t s = 0; s < kIxPoolMax; s++) {
          if (s >= pool) break;
          const float ks_val = ks[s][j];
          v[s] = fmaf(wv, ks_val, v[s]);
          gt[s] = fmaf(wg, ks_val, gt[s]);
        }
      }
    }
    for (uint32_t s = 0; s < pool; s++) {
      gt[s] += ape[(uint64_t) s * dim + i];
      m = fmaxf(m, gt[s]);
    }
  }
  float z = 0, x = 0;
  for (uint32_t s = 0; live && s < pool; s++) z += (gt[s] = expf(gt[s] - m));
  for (uint32_t s = 0; live && s < pool; s++) x += v[s] * (gt[s] / z);
  const float ss = block_sum<kIxDim>(live ? x * x : 0.0f, lds);
  const float r = 1.0f / sqrtf(ss / (float) dim + eps);
  if (live) out[i] = roped[i] = norm_w[i] * (x * r);
  __syncthreads();
  if (freqs && i < rope_dim / 2) rope_pair(out + dim - rope_dim, roped + dim - rope_dim, i, (int32_t) (g * pool), freqs);
  __syncthreads();
  if (live) groups[phys_row(g, block_table, gpp_shift) * dim + i] = roped[i];
}

__global__ __launch_bounds__(kIxDim) void ix_pool_kernel(const float* keys, const uint8_t* w_value,
                                                         const uint8_t* w_gate, const float* ape, const float* norm_w,
                                                         uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps,
                                                         const float* freqs, uint32_t g0, const int32_t* pos,
                                                         float* groups, uint32_t slots, const int32_t* block_table,
                                                         uint32_t gpp_shift) {
  // pos given: the group this block's token completes, or none (a whole block's return: no barrier passed)
  if (pos) {
    const int32_t p = pos[blockIdx.x];
    if (p < 0 || ((uint32_t) p + 1) % pool) return;
  }
  const uint32_t g = pos ? (uint32_t) pos[blockIdx.x] / pool : g0 + blockIdx.x;
  ix_pool_body(keys, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs, g, groups, slots, block_table,
               gpp_shift);
}

__global__ __launch_bounds__(kThreads) void ix_query_kernel(float* __restrict__ q, float* __restrict__ w,
                                                            uint32_t heads, uint32_t dim, uint32_t rope_dim,
                                                            const float* __restrict__ freqs,
                                                            const int32_t* __restrict__ pos, float scale) {
  __shared__ float cs[kRopeCacheMax], sn[kRopeCacheMax];
  const uint32_t t = blockIdx.x, half = rope_dim >> 1;
  const int32_t p = pos[t];
  const bool cached = half <= kRopeCacheMax;
  if (cached) {
    if (threadIdx.x < half) {
      const float a = (float) p * freqs[threadIdx.x];
      cs[threadIdx.x] = cosf(a), sn[threadIdx.x] = sinf(a);
    }
    __syncthreads();
  }
  for (uint32_t j = threadIdx.x; j < heads * half; j += kThreads) {
    const uint32_t i = j % half;
    float* r = q + ((uint64_t) t * heads + j / half) * dim + dim - rope_dim;
    const float x0 = r[2 * i], x1 = r[2 * i + 1];
    float c, s;
    if (cached) {
      c = cs[i], s = sn[i];
    } else {
      const float a = (float) p * freqs[i];
      c = cosf(a), s = sinf(a);
    }
    r[2 * i] = x0 * c + (-x1) * s;
    r[2 * i + 1] = x1 * c + x0 * s;
  }
  for (uint32_t h = threadIdx.x; h < heads; h += kThreads) w[(uint64_t) t * heads + h] *= scale;
}

// a float's order as an unsigned key (the greater float, the greater key; -0.0f canonicalized to +0.0f)
__device__ inline uint32_t order_key(float x) {
  if (isnan(x)) return 0u;
  if (x == 0.0f) x = 0.0f;
  const uint32_t u = __float_as_uint(x);
  return u & 0x80000000u ? ~u : u | 0x80000000u;
}

__device__ inline uint32_t clamped_own(int32_t p, uint32_t pool, uint32_t max_groups) {
  if (p < 0) return 0u;
  const uint32_t o = (uint32_t) p / pool;
  return o < max_groups ? o : max_groups;
}

// a block a token: its complete groups' scores (a thread a group, the heads in order), then the top - 1 greatest by
// the scores' bits (select.h's 8-wave radix select + LDS candidate cache + ballot emit), written ascending, own last
constexpr uint32_t kIxSpreadTokens = 16;  // a step's tokens at most whose scores chunked top-k spreads
constexpr uint32_t kIxChunkMaxK = 1024;   // max (top - 1) supported by 2-launch chunked spread scratch

// each token's groups' scores, kIxTile groups a block: their keys loaded once into LDS (coalesced - a thread a group
// reading its own key once a head would read 512-byte strides 16 times), a
// thread a (group, head)'s dot over the dims in their order, then a group's sum over the heads in theirs: score_g =
// sum_h w_h relu(q_h . g) - the bits the select kernel's own loop gives
constexpr uint32_t kIxTile = 32;
constexpr uint32_t kIxRow = kIxDim + 4;  // a key's and a query's row in LDS: whole float4s, the 16 heads' rows 4 banks apart
__device__ inline void ix_score_body(const float* q, const float* w, const float* groups, uint32_t heads, uint32_t dim,
                                     uint32_t pool, uint32_t top, const int32_t* pos, uint32_t n_tok,
                                     uint32_t max_groups, const int32_t* block_table, uint32_t gpp_shift,
                                     float* scores) {
  // a tile's keys once for every token of the step (a verify's 6 read them once, not 6 times), each token's query in
  // turn
  // (qs's rows padded too: a wave's 32 threads are 2 groups x 16 heads, so unpadded its heads' rows 512 bytes apart
  // read one bank - a 16-way conflict every term; ds padded to 17 for conflict-free per-group head reduction)
  __shared__ __attribute__((aligned(16))) float qs[kIxRow * 16], ks[kIxTile][kIxRow];
  __shared__ float ws[16], ds[kIxTile][17];
  const uint32_t g0 = blockIdx.x * kIxTile;
  uint32_t most = 0;
  for (uint32_t t = 0; t < n_tok; t++) {
    const uint32_t own = clamped_own(pos[t], pool, max_groups);
    if (own >= top && own > most) most = own;
  }
  if (g0 >= most) return;
  const uint32_t nk = most - g0 < kIxTile ? most - g0 : kIxTile;
  for (uint32_t i = threadIdx.x; i < nk * dim; i += kThreads) {
    const uint32_t r = i / dim, c = i % dim;
    ks[r][c] = groups[phys_row(g0 + r, block_table, gpp_shift) * dim + c];
  }
  for (uint32_t t = 0; t < n_tok; t++) {
    const uint32_t own = clamped_own(pos[t], pool, max_groups);
    if (own < top || g0 >= own) continue;
    const uint32_t n = own - g0 < kIxTile ? own - g0 : kIxTile;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < heads * dim; i += kThreads) qs[i / dim * kIxRow + i % dim] = q[(uint64_t) t * heads * dim + i];
    for (uint32_t h = threadIdx.x; h < heads; h += kThreads) ws[h] = w[(uint64_t) t * heads + h];
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < n * heads; e += kThreads) {
      const uint32_t gl = e / heads, h = e % heads;
      // 4 sums a dot, the terms i % 4 apart, added (0 + 1) + (2 + 3): a dependent chain a quarter long (the scores
      // latency-bound, not the keys' bytes) - every step's the same
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      const float4 *qh = (const float4*) (qs + h * kIxRow), *kg = (const float4*) ks[gl];
      for (uint32_t i = 0; i < dim / 4; i++) {
        const float4 a = qh[i], b = kg[i];
        d0 = fmaf(a.x, b.x, d0), d1 = fmaf(a.y, b.y, d1), d2 = fmaf(a.z, b.z, d2), d3 = fmaf(a.w, b.w, d3);
      }
      ds[gl][h] = (d0 + d1) + (d2 + d3);
    }
    __syncthreads();
    if (threadIdx.x < n) {
      float sc = 0;
      for (uint32_t h = 0; h < heads; h++) sc = fmaf(ws[h], fmaxf(ds[threadIdx.x][h], 0.0f), sc);
      scores[(uint64_t) t * max_groups + g0 + threadIdx.x] = sc;
    }
  }
}

__global__ __launch_bounds__(kThreads) void ix_score_kernel(const float* q, const float* w, const float* groups,
                                                            uint32_t heads, uint32_t dim, uint32_t pool, uint32_t top,
                                                            const int32_t* pos, uint32_t n_tok, uint32_t max_groups,
                                                            const int32_t* block_table, uint32_t gpp_shift,
                                                            float* scores) {
  ix_score_body(q, w, groups, heads, dim, pool, top, pos, n_tok, max_groups, block_table, gpp_shift, scores);
}

// the same scores (each dot's 4 sums, the heads' fmaf in order: ix_score_kernel's bits) from a few blocks each over
// many tiles - the step's queries in LDS once a block (4 tokens a pass), the next tile's keys loaded into registers
// under this one's math. ix_score_kernel's a block a tile: its keys' load, then the queries' (8 KB a token, read by
// every one of 8,192 blocks at 1M), then the math, serial - latency-bound, not the bytes
constexpr uint32_t kIxPTok = osmos_cuda ? 2u : 4u, kIxPBlocks = 160, kIxPLoads = kIxTile * kIxDim / 4 / kThreads;
__device__ inline __attribute__((always_inline)) void ix_score_persist_body(
    const float* q, const float* w, const float* groups, uint32_t pool, uint32_t top, const int32_t* pos,
    uint32_t n_tok, uint32_t max_groups, const int32_t* block_table, uint32_t gpp_shift, float* scores) {
  __shared__ __attribute__((aligned(16))) float qs[kIxPTok][16 * kIxRow], ks[kIxTile][kIxRow];
  __shared__ float ws[kIxPTok][16], ds[kIxTile][17];
  uint32_t most = 0;
  for (uint32_t t = 0; t < n_tok; t++) {
    const uint32_t own = clamped_own(pos[t], pool, max_groups);
    if (own >= top && own > most) most = own;
  }
  const uint32_t tiles = (most + kIxTile - 1) / kIxTile;
  if (blockIdx.x >= tiles) return;
  auto fetch = [&](float4* r, uint32_t tile) {
#pragma unroll
    for (uint32_t j = 0; j < kIxPLoads; j++) {
      const uint32_t i = threadIdx.x + kThreads * j, g = tile * kIxTile + i / (kIxDim / 4);
      r[j] = g < most ? ((const float4*) (groups + phys_row(g, block_table, gpp_shift) * kIxDim))[i % (kIxDim / 4)]
                      : make_float4(0, 0, 0, 0);
    }
  };
  for (uint32_t t0 = 0; t0 < n_tok; t0 += kIxPTok) {
    const uint32_t nt = n_tok - t0 < kIxPTok ? n_tok - t0 : kIxPTok;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < nt * 16 * kIxDim; i += kThreads) {
      const uint32_t tt = i / (16 * kIxDim), r = i % (16 * kIxDim);
      qs[tt][r / kIxDim * kIxRow + r % kIxDim] = q[(uint64_t) (t0 + tt) * 16 * kIxDim + r];
    }
    for (uint32_t i = threadIdx.x; i < nt * 16; i += kThreads) ws[i / 16][i % 16] = w[(uint64_t) t0 * 16 + i];
    float4 pre[kIxPLoads];
    fetch(pre, blockIdx.x);
    for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
#pragma unroll
      for (uint32_t j = 0; j < kIxPLoads; j++) {
        const uint32_t i = threadIdx.x + kThreads * j;
        *(float4*) &ks[i / (kIxDim / 4)][4 * (i % (kIxDim / 4))] = pre[j];
      }
      __syncthreads();
      if (tile + gridDim.x < tiles) fetch(pre, tile + gridDim.x);
      const uint32_t g0 = tile * kIxTile;
      for (uint32_t tt = 0; tt < nt; tt++) {
        const uint32_t own = clamped_own(pos[t0 + tt], pool, max_groups);
        if (own < top || g0 >= own) continue;  // (block-uniform)
        const uint32_t n = own - g0 < kIxTile ? own - g0 : kIxTile;
        for (uint32_t e = threadIdx.x; e < n * 16; e += kThreads) {
          const uint32_t gl = e / 16, h = e % 16;
          float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          const float4 *qh = (const float4*) (qs[tt] + h * kIxRow), *kg = (const float4*) ks[gl];
#pragma unroll 4
          for (uint32_t i = 0; i < kIxDim / 4; i++) {
            const float4 a = qh[i], b = kg[i];
            d0 = fmaf(a.x, b.x, d0), d1 = fmaf(a.y, b.y, d1), d2 = fmaf(a.z, b.z, d2), d3 = fmaf(a.w, b.w, d3);
          }
          ds[gl][h] = (d0 + d1) + (d2 + d3);
        }
        __syncthreads();
        if (threadIdx.x < n) {
          float sc = 0;
          for (uint32_t h = 0; h < 16; h++) sc = fmaf(ws[tt][h], fmaxf(ds[threadIdx.x][h], 0.0f), sc);
          scores[(uint64_t) (t0 + tt) * max_groups + g0 + threadIdx.x] = sc;
        }
        __syncthreads();
      }
    }
  }
}

__global__ __launch_bounds__(kThreads) void ix_score_persist_kernel(const float* q, const float* w, const float* groups,
                                                                    uint32_t pool, uint32_t top, const int32_t* pos,
                                                                    uint32_t n_tok, uint32_t max_groups,
                                                                    const int32_t* block_table, uint32_t gpp_shift,
                                                                    float* scores) {
  ix_score_persist_body(q, w, groups, pool, top, pos, n_tok, max_groups, block_table, gpp_shift, scores);
}

// a prompt's scores on the matrix cores: a block 16 tokens x 64 groups, a wave 16 of the groups; each head's 16 x 16
// tile 8 WMMAs over the 128 dims (f16 in, F32 sums - the prompt's other matrices' read math), its weighted relu
// summed into the score in registers, the heads in order. the keys f16 in LDS once a block, a head's queries in turn.
// not the F32 loop's bits (f16 inputs): a prompt's selections checked against the reference's (test_hy4_indexer_gpu)
constexpr uint32_t kMmTok = 16, kMmGroups = 64, kMmPad = 8, kMmRow = kIxDim + kMmPad;
__global__ __launch_bounds__(128) void ix_score_mm_kernel(const float* q, const float* w, const float* groups,
                                                          uint32_t heads, uint32_t pool, uint32_t top,
                                                          const int32_t* pos, uint32_t n_tok, uint32_t max_groups,
                                                          const int32_t* block_table, uint32_t gpp_shift,
                                                          float* scores) {
  __shared__ __attribute__((aligned(32))) _Float16 gk[kMmGroups * kMmRow], qh[kMmTok * kMmRow];
  __shared__ float ws[kMmTok][16];
  const uint32_t t0 = blockIdx.y * kMmTok, g0 = blockIdx.x * kMmGroups, nt = n_tok - t0 < kMmTok ? n_tok - t0 : kMmTok;
  uint32_t most = 0;
  for (uint32_t t = 0; t < nt; t++) {
    const uint32_t own = clamped_own(pos[t0 + t], pool, max_groups);
    if (own >= top && own > most) most = own;
  }
  if (g0 >= most) return;
  const uint32_t ng = most - g0 < kMmGroups ? most - g0 : kMmGroups;
  for (uint32_t i = threadIdx.x; i < kMmGroups * kIxDim; i += 128) {
    const uint32_t r = i / kIxDim, c = i % kIxDim;
    gk[r * kMmRow + c] = (_Float16) (r < ng ? groups[phys_row(g0 + r, block_table, gpp_shift) * kIxDim + c] : 0.0f);
  }
  for (uint32_t i = threadIdx.x; i < kMmTok * 16; i += 128) {
    const uint32_t t = i / 16, h = i % 16;
    ws[t][h] = t < nt && h < heads ? w[(uint64_t) (t0 + t) * heads + h] : 0.0f;
  }
  const uint32_t wave = threadIdx.x / 32;
  osmos_f8 sc = {};
  for (uint32_t h = 0; h < heads; h++) {
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < kMmTok * kIxDim; i += 128) {
      const uint32_t t = i / kIxDim, c = i % kIxDim;
      qh[t * kMmRow + c] = (_Float16) (t < nt ? q[((uint64_t) (t0 + t) * heads + h) * kIxDim + c] : 0.0f);
    }
    __syncthreads();
    osmos_f8 acc = {};
#pragma unroll
    for (uint32_t kc = 0; kc < kIxDim / 16; kc++)
      acc = osmos_mma(osmos_load_a(qh + kc * 16, kMmRow), osmos_load_b_s(gk + wave * 16 * kMmRow + kc * 16, kMmRow), acc);
#pragma unroll
    for (int j = 0; j < 8; j++) sc[j] = fmaf(ws[osmos_acc_row(j)][h], fmaxf(acc[j], 0.0f), sc[j]);
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t t = (uint32_t) osmos_acc_row(j), g = g0 + wave * 16 + (uint32_t) osmos_acc_col(j);
    if (t < nt && g < clamped_own(pos[t0 + t], pool, max_groups)) scores[(uint64_t) (t0 + t) * max_groups + g] = sc[j];
  }
}

#if !defined(__CUDACC__)
// a prompt's scores, a wave a token (8 waves = 8 tokens): its 16 heads the 16 rows of a WMMA tile (its queries f16 in
// registers ONCE across span consecutive 64-group tiles, 8 fragments over 128 dims), over a block's 64 groups in 17.4 KB
// LDS (f16, 4 tiles of 16) - lifts WGP occupancy ~3x and cuts q DRAM reloads up to 16x; exact same instruction order
// per (token, group) -> 0-ULP identical.
constexpr uint32_t kM2Tok = 8, kM2Groups = 64, kM2Row = kIxDim + 8, kM2Threads = 256;
__global__ __launch_bounds__(kM2Threads) void ix_score_mm2_kernel(const float* q, const float* w, const float* groups,
                                                                  uint32_t pool, uint32_t top, const int32_t* pos,
                                                                  uint32_t n_tok, uint32_t max_groups, uint32_t span,
                                                                  const int32_t* block_table, uint32_t gpp_shift,
                                                                  float* scores) {
  __shared__ __attribute__((aligned(32))) _Float16 gk[kM2Groups * kM2Row];
  const uint32_t t0 = blockIdx.y * kM2Tok;
  const uint32_t nt = n_tok - t0 < kM2Tok ? n_tok - t0 : kM2Tok, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint32_t most = 0;
  for (uint32_t t = 0; t < nt; t++) {
    const uint32_t own = clamped_own(pos[t0 + t], pool, max_groups);
    if (own >= top && own > most) most = own;
  }
  const uint32_t g_start = blockIdx.x * span * kM2Groups;
  if (g_start >= most) return;
  const uint32_t g_end = g_start + span * kM2Groups < most ? g_start + span * kM2Groups : most;
  const uint32_t t = t0 + wave;
  const uint32_t own = wave < nt ? clamped_own(pos[t], pool, max_groups) : 0u;
  const bool active = wave < nt && own >= top && g_start < own;
  osmos_fa a[kIxDim / 16];
  float wr[8];
  if (active) {
    const float* qr = q + ((uint64_t) t * 16 + lane % 16) * kIxDim;
#pragma unroll
    for (uint32_t kc = 0; kc < kIxDim / 16; kc++) {
      osmos_h16 v;
#pragma unroll
      for (int e = 0; e < 16; e += 4) {
        const float4 x = *(const float4*) (qr + kc * 16 + e);
        v[e] = (_Float16) x.x, v[e + 1] = (_Float16) x.y, v[e + 2] = (_Float16) x.z, v[e + 3] = (_Float16) x.w;
      }
      a[kc] = v;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) wr[j] = w[(uint64_t) t * 16 + osmos_acc_row(j)];
  }
  for (uint32_t g0 = g_start; g0 < g_end; g0 += kM2Groups) {
    const uint32_t ng = g_end - g0 < kM2Groups ? g_end - g0 : kM2Groups;
#pragma unroll
    for (uint32_t i = threadIdx.x; i < kM2Groups * kIxDim / 4; i += kM2Threads) {
      const uint32_t r = i / (kIxDim / 4), c = 4 * (i % (kIxDim / 4));
      const float4 v = r < ng ? *(const float4*) (groups + phys_row(g0 + r, block_table, gpp_shift) * kIxDim + c)
                              : make_float4(0, 0, 0, 0);
      _Float16* o = gk + r * kM2Row + c;
      o[0] = (_Float16) v.x, o[1] = (_Float16) v.y, o[2] = (_Float16) v.z, o[3] = (_Float16) v.w;
    }
    __syncthreads();
    if (active && g0 < own) {
      const uint32_t mine = own - g0 < kM2Groups ? own - g0 : kM2Groups;
      for (uint32_t gt = 0; gt * 16 < mine; gt++) {
        osmos_f8 acc = {};
#pragma unroll
        for (uint32_t kc = 0; kc < kIxDim / 16; kc++)
          acc = osmos_mma(a[kc], osmos_load_b_s(gk + gt * 16 * kM2Row + kc * 16, kM2Row), acc);
        float sc = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) sc = fmaf(wr[j], fmaxf(acc[j], 0.0f), sc);
        sc += __shfl_xor(sc, 16, 32);
        const uint32_t g = gt * 16 + (uint32_t) osmos_acc_col(0);
        if (lane < 16 && g < mine) scores[(uint64_t) t * max_groups + g0 + g] = sc;
      }
    }
    if (g0 + kM2Groups < g_end) __syncthreads();
  }
}
#endif

// the selection: a block a token (select.h's 1024-thread 8-wave radix select + LDS candidate cache + ballot emit)
__device__ inline void ix_select_body(uint32_t t, const int32_t* pos, uint32_t pool, uint32_t top, uint32_t max_groups,
                                      const float* scores, int32_t* sel, int32_t* n_sel) {
  const int32_t p = pos[t];
  if (p < 0) {
    if (threadIdx.x == 0) n_sel[t] = 0;
    return;
  }
  const uint32_t own = clamped_own(p, pool, max_groups);
  int32_t* out = sel + (uint64_t) t * top;
  if (own < top) {  // every complete group, and its own
    for (uint32_t g = threadIdx.x; g <= own; g += sel::kSelectThreads) out[g] = (int32_t) g;
    if (threadIdx.x == 0) n_sel[t] = (int32_t) own + 1;
    return;
  }
  const float* sc = scores + (uint64_t) t * max_groups;
  const uint32_t want = top - 1;
  sel::select_core(
      own, want, [&](uint32_t g) { return order_key(sc[g]); },
      [&](uint32_t g, uint32_t slot) { out[slot] = (int32_t) g; });
  if (threadIdx.x == 0) out[want] = (int32_t) own, n_sel[t] = (int32_t) top;
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_select_kernel(const int32_t* pos, uint32_t pool, uint32_t top,
                                                                        uint32_t max_groups, const float* scores,
                                                                        int32_t* sel, int32_t* n_sel) {
  ix_select_body(blockIdx.x, pos, pool, top, max_groups, scores, sel, n_sel);
}

// 2-launch chunked top-k for long contexts (replaces 12-launch ix_wide_*): exact same bit order as ix_select_body
__global__ __launch_bounds__(sel::kSelectThreads) void ix_chunk_select_kernel(const float* scores, const int32_t* pos,
                                                                              uint32_t pool, uint32_t top,
                                                                              uint32_t max_groups, uint32_t* ckey,
                                                                              uint32_t* citem, uint32_t* ccount) {
  const uint32_t m = blockIdx.x, t = blockIdx.y;
  const int32_t p = pos[t];
  if (p < 0) return;
  const uint32_t own = clamped_own(p, pool, max_groups);
  if (own < top) return;
  const uint32_t want = top - 1;
  const uint32_t lo = (uint32_t) ((uint64_t) m * own / sel::kChunks);
  const uint32_t hi = (uint32_t) ((uint64_t) (m + 1u) * own / sel::kChunks);
  const uint64_t off = ((uint64_t) t * sel::kChunks + m) * want;
  const float* sc = scores + (uint64_t) t * max_groups;
  const uint32_t got = sel::select_core(
      hi - lo, want, [&](uint32_t i) { return order_key(sc[lo + i]); },
      [&](uint32_t i, uint32_t slot) {
        ckey[off + slot] = order_key(sc[lo + i]);
        citem[off + slot] = lo + i;
      });
  if (threadIdx.x == 0) ccount[(uint64_t) t * sel::kChunks + m] = got;
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_merge_select_kernel(const int32_t* pos, uint32_t pool,
                                                                              uint32_t top, uint32_t max_groups,
                                                                              const uint32_t* ckey,
                                                                              const uint32_t* citem,
                                                                              const uint32_t* ccount, int32_t* sel,
                                                                              int32_t* n_sel) {
  const uint32_t t = blockIdx.x;
  const int32_t p = pos[t];
  if (p < 0) {
    if (threadIdx.x == 0) n_sel[t] = 0;
    return;
  }
  const uint32_t own = clamped_own(p, pool, max_groups);
  int32_t* out = sel + (uint64_t) t * top;
  if (own < top) {
    for (uint32_t g = threadIdx.x; g <= own; g += sel::kSelectThreads) out[g] = (int32_t) g;
    if (threadIdx.x == 0) n_sel[t] = (int32_t) own + 1;
    return;
  }
  __shared__ uint32_t off[sel::kChunks + 1];
  if (threadIdx.x == 0) {
    uint32_t acc = 0;
    for (uint32_t m = 0; m < sel::kChunks; m++) off[m] = acc, acc += ccount[(uint64_t) t * sel::kChunks + m];
    off[sel::kChunks] = acc;
  }
  __syncthreads();
  const uint32_t tot = off[sel::kChunks], want = top - 1;
  const uint32_t* tk = ckey + (uint64_t) t * sel::kChunks * want;
  const uint32_t* ti = citem + (uint64_t) t * sel::kChunks * want;
  sel::select_core(
      tot, want, [&](uint32_t i) { return tk[sel::chunk_slot(off, want, i)]; },
      [&](uint32_t i, uint32_t slot) { out[slot] = (int32_t) ti[sel::chunk_slot(off, want, i)]; });
  if (threadIdx.x == 0) out[want] = (int32_t) own, n_sel[t] = (int32_t) top;
}

template <uint32_t N>
struct RowsAtBatch {
  Hy4RowsAtRun r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void rows_at_runs_kernel(RowsAtBatch<N> b, uint32_t len, uint32_t slots) {
  const Hy4RowsAtRun& run = b.r[blockIdx.z];
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    const int32_t p = run.pos[t];
    if (p < 0) continue;
    const uint64_t r = slots ? (uint32_t) p % slots : (uint32_t) p;
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < len; i += gridDim.x * kThreads)
      run.dst[r * len + i] = run.src[(uint64_t) t * len + i];
  }
}

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void ix_k_norm_put_runs_kernel(RowsAtBatch<N> b, const float* __restrict__ norm_w,
                                                                      uint32_t dim, float eps, uint32_t slots) {
  __shared__ float lds[kThreads];
  const Hy4RowsAtRun& run = b.r[blockIdx.y];
  for (uint32_t t = blockIdx.x; t < run.n_tok; t += gridDim.x) {
    const int32_t p = run.pos[t];
    if (p < 0) continue;
    const float* xr = run.src + (uint64_t) t * dim;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) ss += xr[i] * xr[i];
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    const uint64_t dst_row = slots ? (uint32_t) p % slots : (uint32_t) p;
    float* yr = run.dst + dst_row * dim;
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) yr[i] = (xr[i] * r) * norm_w[i];
  }
}

template <uint32_t N>
bool launch_ix_k_norm_put_n(const Hy4RowsAtRun* runs, uint32_t m, const float* norm_w, uint32_t dim, float eps,
                            uint32_t slots, hipStream_t s) {
  RowsAtBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  ix_k_norm_put_runs_kernel<N><<<dim3(launches::grid_y(max_tok), m), kThreads, 0, s>>>(b, norm_w, dim, eps, slots);
  return ok();
}

template <uint32_t N>
struct DflySnapSelBatch {
  Hy4DflySnapSelRun r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void dfly_snap_sel_runs_kernel(DflySnapSelBatch<N> b, uint32_t top) {
  const Hy4DflySnapSelRun& run = b.r[blockIdx.y];
  const uint32_t total = run.keep * top;
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < total; i += gridDim.x * kThreads)
    run.dst_sel[i] = run.src_sel[i];
  if (blockIdx.x == 0) {
    for (uint32_t i = threadIdx.x; i < run.keep; i += kThreads) run.dst_n[i] = run.src_n[i];
  }
}

template <uint32_t N>
bool launch_dfly_snap_sel_n(const Hy4DflySnapSelRun* runs, uint32_t m, uint32_t top, hipStream_t s) {
  DflySnapSelBatch<N> b{};
  uint32_t max_keep = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].keep > max_keep) max_keep = b.r[i].keep;
  }
  const uint32_t bx = (max_keep * top + kThreads - 1) / kThreads;
  dfly_snap_sel_runs_kernel<N><<<dim3(bx < 64 ? bx : 64, m), kThreads, 0, s>>>(b, top);
  return ok();
}

template <uint32_t N>
struct DflySnapHidBatch {
  Hy4DflySnapHidRun r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void dfly_snap_hid_runs_kernel(DflySnapHidBatch<N> b, uint32_t dim) {
  const Hy4DflySnapHidRun& run = b.r[blockIdx.z];
  const uint32_t i = blockIdx.y;
  if (i >= run.keep) return;
  const int32_t sl = run.slots[i];
  if (sl < 0) return;
  const float* src = run.src + (uint64_t) sl * dim;
  float* dst = run.dst + (uint64_t) i * dim;
  for (uint32_t d = blockIdx.x * kThreads + threadIdx.x; d < dim; d += gridDim.x * kThreads) dst[d] = src[d];
}

template <uint32_t N>
bool launch_dfly_snap_hid_n(const Hy4DflySnapHidRun* runs, uint32_t m, uint32_t dim, hipStream_t s) {
  DflySnapHidBatch<N> b{};
  uint32_t max_keep = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].keep > max_keep) max_keep = b.r[i].keep;
  }
  const uint32_t bx = (dim + kThreads - 1) / kThreads;
  dfly_snap_hid_runs_kernel<N><<<dim3(bx < 32 ? bx : 32, max_keep, m), kThreads, 0, s>>>(b, dim);
  return ok();
}

template <uint32_t N>
bool launch_rows_at_n(const Hy4RowsAtRun* runs, uint32_t m, uint32_t len, uint32_t slots, hipStream_t s) {
  RowsAtBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  const uint32_t bx = (len + kThreads - 1) / kThreads;
  rows_at_runs_kernel<N><<<dim3(bx < 64 ? bx : 64, launches::grid_y(max_tok), m), kThreads, 0, s>>>(b, len, slots);
  return ok();
}

struct IxPoolItem {
  Hy4IxPoolRun r;
  uint32_t gpp_shift;
};

template <uint32_t N>
struct IxPoolBatch {
  IxPoolItem r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kIxDim) void ix_pool_at_runs_kernel(IxPoolBatch<N> b, uint32_t slots,
                                                                 const uint8_t* w_value, const uint8_t* w_gate,
                                                                 const float* ape, const float* norm_w, uint32_t dim,
                                                                 uint32_t pool, uint32_t rope_dim, float eps,
                                                                 const float* freqs) {
  const IxPoolItem& item = b.r[blockIdx.y];
  const Hy4IxPoolRun& run = item.r;
  if (blockIdx.x >= run.n_tok) return;
  const int32_t p = run.pos[blockIdx.x];
  if (p < 0 || ((uint32_t) p + 1) % pool) return;
  ix_pool_body(run.keys, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs, (uint32_t) p / pool, run.groups,
               slots, run.block_table, item.gpp_shift);
}

template <uint32_t N>
bool launch_ix_pool_at_n(const Hy4IxPoolRun* runs, uint32_t m, uint32_t slots, const void* w_value, const void* w_gate,
                         const float* ape, const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim,
                         float eps, const float* freqs, hipStream_t s) {
  IxPoolBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = {runs[i], runs[i].block_table ? ctz_u32(runs[i].page_size / pool) : 0u};
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
  }
  ix_pool_at_runs_kernel<N><<<dim3(max_tok, m), kIxDim, 0, s>>>(
      b, slots, (const uint8_t*) w_value, (const uint8_t*) w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs);
  return ok();
}

struct IxSelItem {
  Hy4IxSelectRun r;
  uint64_t score_off;
  uint32_t gpp_shift;
};

template <uint32_t N>
struct IxSelBatch {
  IxSelItem r[N];
};

// batched F32 indexer scoring across m runs (blockIdx.y = run): persistent q-resident + fallback
template <uint32_t N>
__global__ __launch_bounds__(kThreads) void ix_score_runs_kernel(IxSelBatch<N> b, uint32_t heads, uint32_t dim,
                                                                 uint32_t pool, uint32_t top, float* scores) {
  const IxSelItem& item = b.r[blockIdx.y];
  const Hy4IxSelectRun& run = item.r;
  ix_score_body(run.q, run.w, run.groups, heads, dim, pool, top, run.pos, run.n_tok, run.max_groups, run.block_table,
                item.gpp_shift, scores + item.score_off);
}

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void ix_score_persist_runs_kernel(IxSelBatch<N> b, uint32_t pool, uint32_t top,
                                                                         float* scores) {
  const IxSelItem& item = b.r[blockIdx.y];
  const Hy4IxSelectRun& run = item.r;
  ix_score_persist_body(run.q, run.w, run.groups, pool, top, run.pos, run.n_tok, run.max_groups, run.block_table,
                        item.gpp_shift, scores + item.score_off);
}

template <uint32_t N>
__global__ __launch_bounds__(sel::kSelectThreads) void ix_select_runs_kernel(IxSelBatch<N> b, uint32_t pool,
                                                                             uint32_t top, const float* scores) {
  const IxSelItem& item = b.r[blockIdx.y];
  const Hy4IxSelectRun& run = item.r;
  if (blockIdx.x >= run.n_tok) return;
  ix_select_body(blockIdx.x, run.pos, pool, top, run.max_groups, scores + item.score_off, run.sel, run.n_sel);
}

template <uint32_t N>
bool launch_ix_select_n(const IxSelItem* items, uint32_t m, uint32_t max_tok, uint32_t max_groups_scored,
                        uint32_t heads, uint32_t dim, uint32_t pool, uint32_t top, float* scores, hipStream_t s) {
  IxSelBatch<N> b{};
  bool all_aligned = heads == 16 && dim == kIxDim;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = items[i];
    if (((uintptr_t) items[i].r.q % 16) || ((uintptr_t) items[i].r.groups % 16)) all_aligned = false;
  }
  if (max_groups_scored > 0) {
    const uint32_t max_tiles = (max_groups_scored + kIxTile - 1) / kIxTile;
    if (all_aligned) {
      const uint32_t per = kIxPBlocks / m ? kIxPBlocks / m : 1u;
      const uint32_t bx = max_tiles < per ? max_tiles : per;
      ix_score_persist_runs_kernel<N><<<dim3(bx, m), kThreads, 0, s>>>(b, pool, top, scores);
    } else {
      ix_score_runs_kernel<N><<<dim3(max_tiles, m), kThreads, 0, s>>>(b, heads, dim, pool, top, scores);
    }
    if (!ok()) return false;
  }
  ix_select_runs_kernel<N><<<dim3(max_tok, m), sel::kSelectThreads, 0, s>>>(b, pool, top, scores);
  return ok();
}
}  // namespace

extern "C" uint64_t hy4_hc_scratch(uint32_t n_tok) { return (uint64_t) n_tok * (2 * HY4_HC_MAX + 1) * kHcParts; }

static bool hc_pre_impl(const float* h, const float* fn, const float* scale, const float* base, uint32_t rows,
                        uint32_t hc, uint32_t dim, float eps, float hc_eps, float magnitude, const float* norm_w,
                        uint32_t n_tok, float* x, float* post, float* scratch, void* x16, int32_t* overflow,
                        void* stream) {
  if (!h || !scale || !base || !norm_w || (!x && !x16) || !scratch || !dim || !n_tok ||
      n_tok > (uint32_t) INT32_MAX || hc != HY4_HC_MAX || !launches::eps_ok(eps) ||
      !std::isfinite(hc_eps) || !std::isfinite(magnitude))
    return false;
  if (x16 && (!overflow || (dim % mm::kTile) || n_tok > MM_X16_ROWS_MAX)) return false;
  if (rows == 2 * hc ? !post : rows != hc) return false;
  const hipStream_t s = st(stream);
  if (fn) {
    const uint64_t len64 = (uint64_t) hc * dim;
    if (len64 > UINT32_MAX || len64 % kHcParts) return false;
    if ((uint64_t) rows * (len64 / kHcParts) * 4 + (uint64_t) (rows + 1) * kThreads * 4 > 48 * 1024) return false;
    const uint32_t len = (uint32_t) len64;
    const uint32_t gy = launches::grid_y((uint32_t) (((uint64_t) n_tok + kHcTok - 1) / kHcTok));
    if (rows == 2 * hc)
      hc_dot_kernel<2 * HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, 2 * HY4_HC_MAX * (len / kHcParts) * 4, s>>>(
          h, fn, len, n_tok, scratch);
    else
      hc_dot_kernel<HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, HY4_HC_MAX * (len / kHcParts) * 4, s>>>(
          h, fn, len, n_tok, scratch);
    if (!ok()) return false;
  }
  const uint32_t gx = x16 ? (n_tok + mm::kTile - 1u) / mm::kTile * mm::kTile : n_tok;
  if (rows == 2 * hc)
    hc_pre_kernel<HY4_HC_MAX, 2 * HY4_HC_MAX><<<gx, kThreads, 0, s>>>(
        h, scratch, scale, base, dim, eps, hc_eps, magnitude, norm_w, n_tok, x, post, (_Float16*) x16, overflow);
  else
    hc_pre_kernel<HY4_HC_MAX, HY4_HC_MAX><<<gx, kThreads, 0, s>>>(
        h, scratch, scale, base, dim, eps, hc_eps, magnitude, norm_w, n_tok, x, nullptr, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool hy4_hc_pre(const float* h, const float* fn, const float* scale, const float* base, uint32_t rows,
                           uint32_t hc, uint32_t dim, float eps, float hc_eps, float magnitude, const float* norm_w,
                           uint32_t n_tok, float* x, float* post, float* scratch, void* stream) {
  if (!fn || !x) return false;
  return hc_pre_impl(h, fn, scale, base, rows, hc, dim, eps, hc_eps, magnitude, norm_w, n_tok, x, post, scratch,
                     nullptr, nullptr, stream);
}

extern "C" bool hy4_hc_pre_x16(const float* h, const float* fn, const float* scale, const float* base, uint32_t rows,
                               uint32_t hc, uint32_t dim, float eps, float hc_eps, float magnitude, const float* norm_w,
                               uint32_t n_tok, float* x, float* post, float* scratch, void* x16, int32_t* overflow,
                               void* stream) {
  if (!fn || !x16) return false;
  return hc_pre_impl(h, fn, scale, base, rows, hc, dim, eps, hc_eps, magnitude, norm_w, n_tok, x, post, scratch, x16,
                     overflow, stream);
}

extern "C" bool hy4_hc_post(float* h, const float* y, const float* post, uint32_t hc, uint32_t dim, uint32_t n_tok,
                            void* stream) {
  if (!h || !y || !post || !hc || hc > HY4_HC_MAX || !dim || !n_tok) return false;
  const uint64_t n = (uint64_t) n_tok * hc * dim;
  if (!launches::grid_ok(n)) return false;
  hc_post_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(h, y, post, hc, dim, n);
  return ok();
}

extern "C" bool hy4_hc_pre_from_dot(const float* h, const float* scale, const float* base, uint32_t rows, uint32_t hc,
                                    uint32_t dim, float eps, float hc_eps, float magnitude, const float* norm_w,
                                    uint32_t n_tok, float* x, float* post, const float* scratch, void* stream) {
  if (!x) return false;
  return hc_pre_impl(h, nullptr, scale, base, rows, hc, dim, eps, hc_eps, magnitude, norm_w, n_tok, x, post,
                     (float*) scratch, nullptr, nullptr, stream);
}

extern "C" bool hy4_hc_pre_from_dot_x16(const float* h, const float* scale, const float* base, uint32_t rows,
                                        uint32_t hc, uint32_t dim, float eps, float hc_eps, float magnitude,
                                        const float* norm_w, uint32_t n_tok, float* x, float* post,
                                        const float* scratch, void* x16, int32_t* overflow, void* stream) {
  if (!x16) return false;
  return hc_pre_impl(h, nullptr, scale, base, rows, hc, dim, eps, hc_eps, magnitude, norm_w, n_tok, x, post,
                     (float*) scratch, x16, overflow, stream);
}

extern "C" bool hy4_rms_hc_post(float* h, const float* x, const float* add, const float* norm_w, float eps,
                                const float* post, uint32_t hc, uint32_t dim, uint32_t n_tok, void* stream) {
  if (!h || !x || !norm_w || !post || !hc || hc > HY4_HC_MAX || !dim || !n_tok || n_tok > (uint32_t) INT32_MAX ||
      !launches::eps_ok(eps))
    return false;
  rms_hc_post_kernel<<<n_tok, kThreads, 0, st(stream)>>>(h, x, add, norm_w, eps, post, hc, dim);
  return ok();
}

extern "C" bool hy4_rms_hc_post_dot_r(float* h, const float* x, const float* add, const float* norm_w, float eps,
                                      const float* post, uint32_t hc, uint32_t dim, uint32_t n_tok,
                                      const float* next_fn, uint32_t next_rows, float* next_scratch, float* rms_tmp,
                                      void* stream) {
  if (!h || !x || !norm_w || !post || !next_fn || !next_scratch || hc != HY4_HC_MAX || !dim || !n_tok ||
      n_tok > (uint32_t) INT32_MAX || !launches::eps_ok(eps))
    return false;
  const uint64_t len64 = (uint64_t) hc * dim;
  if (len64 > UINT32_MAX || len64 % kHcParts) return false;
  if (next_rows != hc && next_rows != 2 * hc) return false;
  const uint32_t len = (uint32_t) len64, seg = len / kHcParts;
  if ((uint64_t) next_rows * seg * 4 + (uint64_t) (next_rows + 1) * kThreads * 4 > 48 * 1024) return false;
  const hipStream_t s = st(stream);
  constexpr uint32_t kFusedMaxTok = osmos_cuda ? 8u : 32u;
  const bool fuse = n_tok <= kFusedMaxTok &&
                    (uint64_t) next_rows * seg * 4 + (uint64_t) (next_rows + 2) * kThreads * 4 <= 48 * 1024;
  if (fuse) {
    const uint32_t tok_step = osmos_cuda ? kHcTok : (n_tok <= 16u ? 1u : 2u);
    const uint32_t gy = launches::grid_y((uint32_t) (((uint64_t) n_tok + tok_step - 1) / tok_step));
    if (next_rows == 2 * hc)
      rms_hc_post_dot_kernel<2 * HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, 2 * HY4_HC_MAX * seg * 4, s>>>(
          h, x, add, norm_w, eps, post, dim, n_tok, tok_step, next_fn, next_scratch);
    else
      rms_hc_post_dot_kernel<HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, HY4_HC_MAX * seg * 4, s>>>(
          h, x, add, norm_w, eps, post, dim, n_tok, tok_step, next_fn, next_scratch);
    return ok();
  }
  const uint32_t gy = launches::grid_y((uint32_t) (((uint64_t) n_tok + kHcTok - 1) / kHcTok));
  if (rms_tmp) {
    rms_inv_kernel<<<n_tok, kThreads, 0, s>>>(x, add, eps, dim, rms_tmp);
    if (!ok()) return false;
    if (next_rows == 2 * hc)
      rms_hc_post_dot_pre_r_kernel<2 * HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, 2 * HY4_HC_MAX * seg * 4, s>>>(
          h, x, add, norm_w, rms_tmp, post, dim, n_tok, next_fn, next_scratch);
    else
      rms_hc_post_dot_pre_r_kernel<HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, HY4_HC_MAX * seg * 4, s>>>(
          h, x, add, norm_w, rms_tmp, post, dim, n_tok, next_fn, next_scratch);
    return ok();
  }
  rms_hc_post_kernel<<<n_tok, kThreads, 0, s>>>(h, x, add, norm_w, eps, post, hc, dim);
  if (!ok()) return false;
  if (next_rows == 2 * hc)
    hc_dot_kernel<2 * HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, 2 * HY4_HC_MAX * seg * 4, s>>>(h, next_fn, len, n_tok,
                                                                                                 next_scratch);
  else
    hc_dot_kernel<HY4_HC_MAX><<<dim3(kHcParts, gy), kThreads, HY4_HC_MAX * seg * 4, s>>>(h, next_fn, len, n_tok,
                                                                                         next_scratch);
  return ok();
}

extern "C" bool hy4_rms_hc_post_dot(float* h, const float* x, const float* add, const float* norm_w, float eps,
                                    const float* post, uint32_t hc, uint32_t dim, uint32_t n_tok, const float* next_fn,
                                    uint32_t next_rows, float* next_scratch, void* stream) {
  return hy4_rms_hc_post_dot_r(h, x, add, norm_w, eps, post, hc, dim, n_tok, next_fn, next_rows, next_scratch, nullptr,
                               stream);
}

extern "C" bool hy4_head_meta(int32_t* cnt, uint32_t* xo, uint32_t heads, int32_t n, uint32_t stride, void* stream) {
  if (!cnt || !xo || !heads || heads > 256 || n <= 0 || (uint64_t) (heads - 1) * stride > UINT32_MAX) return false;
  head_meta_kernel<<<1, heads <= 64 ? 64 : 256, 0, st(stream)>>>(cnt, xo, heads, n, stride);
  return ok();
}

extern "C" bool hy4_scatter_f32(float* dst, const float* src, const int32_t* where, uint32_t n, void* stream) {
  if (!dst || !src || !where || !n || !launches::grid_ok(n)) return false;
  scatter_f32_kernel<<<(uint32_t) (((uint64_t) n + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
      dst, src, where, n);
  return ok();
}

extern "C" bool hy4_engram_rows(const float* rows, const float* norm_w, uint32_t cols, uint32_t row_dim,
                                uint32_t n_tok, float* emb, void* stream) {
  const uint64_t blocks = (uint64_t) n_tok * cols;
  if (!rows || !norm_w || !emb || !cols || !row_dim || row_dim > (uint32_t) kRowThreads || !n_tok ||
      blocks > (uint64_t) INT32_MAX)
    return false;
  engram_rows_kernel<false><<<(uint32_t) blocks, kRowThreads, 0, st(stream)>>>(rows, norm_w, cols, row_dim, emb);
  return ok();
}

extern "C" bool hy4_engram_rows_bf16(const void* rows_bf16, const float* norm_w, uint32_t cols, uint32_t row_dim,
                                     uint32_t n_tok, float* emb, void* stream) {
  const uint64_t blocks = (uint64_t) n_tok * cols;
  if (!rows_bf16 || !norm_w || !emb || !cols || !row_dim || row_dim > (uint32_t) kRowThreads || !n_tok ||
      blocks > (uint64_t) INT32_MAX)
    return false;
  engram_rows_kernel<true><<<(uint32_t) blocks, kRowThreads, 0, st(stream)>>>(rows_bf16, norm_w, cols, row_dim, emb);
  return ok();
}

extern "C" bool hy4_engram_update(float* h, const float* kv, const float* kv_b, const float* gate,
                                  const float* hc_scale, const float* pre_gamma, uint32_t hc, uint32_t dim,
                                  uint32_t n_tok, void* stream) {
  if (!h || !kv || !kv_b || !gate || !hc_scale || !pre_gamma || !hc || hc > HY4_HC_MAX || !dim || !n_tok)
    return false;
  engram_update_kernel<<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      h, kv, kv_b, gate, hc_scale, pre_gamma, n_tok, hc, dim);
  return ok();
}

extern "C" uint64_t hy4_mla_row_bytes(uint32_t latent, uint32_t rope_dim, bool q8) {
  return mla_row_bytes(latent, rope_dim, q8);
}

static bool mla_kv_args_ok(uint32_t latent, uint32_t rope_dim, float eps, bool q8) {
  return latent && latent <= HY4_MLA_MAX_LATENT && rope_dim && !(rope_dim % 2) &&
         launches::eps_ok(eps) && (!q8 || !(latent % 64));
}

extern "C" bool hy4_mla_kv(const float* kva, const float* norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                           const float* freqs, const int32_t* pos, uint32_t n_tok, void* cache, uint32_t slots,
                           bool q8, void* stream) {
  if (!kva || !norm_w || !freqs || !pos || !cache || !n_tok || n_tok > (uint32_t) INT32_MAX ||
      (uintptr_t) cache % 4 || !mla_kv_args_ok(latent, rope_dim, eps, q8))
    return false;
  mla_kv_kernel<<<n_tok, kThreads, 0, st(stream)>>>(kva, norm_w, latent, rope_dim, eps, freqs, pos, (uint8_t*) cache,
                                                    slots, nullptr, 0, q8);
  return ok();
}

extern "C" bool hy4_mla_kv_paged(const float* kva, const float* norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                                 const float* freqs, const int32_t* pos, uint32_t n_tok, void* cache,
                                 const int32_t* block_table, uint32_t page_size, bool q8, void* stream) {
  if (!kva || !norm_w || !freqs || !pos || !cache || !n_tok || n_tok > (uint32_t) INT32_MAX ||
      (uintptr_t) cache % 4 || !mla_kv_args_ok(latent, rope_dim, eps, q8) || (block_table && !pow2(page_size)))
    return false;
  mla_kv_kernel<<<n_tok, kThreads, 0, st(stream)>>>(kva, norm_w, latent, rope_dim, eps, freqs, pos, (uint8_t*) cache, 0,
                                                    block_table, block_table ? ctz_u32(page_size) : 0u, q8);
  return ok();
}

extern "C" bool hy4_mla_kv_runs(const Hy4KvRun* runs, uint32_t n_runs, const float* norm_w, uint32_t latent,
                                uint32_t rope_dim, float eps, const float* freqs, uint32_t slots, bool q8,
                                void* stream) {
  if (!runs || !n_runs || !norm_w || !freqs || !mla_kv_args_ok(latent, rope_dim, eps, q8))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].kva || !runs[i].pos || !runs[i].cache || (uintptr_t) runs[i].cache % 4 || !runs[i].n_tok ||
        runs[i].n_tok > (uint32_t) INT32_MAX || (runs[i].block_table && (slots || !pow2(runs[i].page_size))))
      return false;
  if (n_runs == 1)
    return runs[0].block_table
               ? hy4_mla_kv_paged(runs[0].kva, norm_w, latent, rope_dim, eps, freqs, runs[0].pos, runs[0].n_tok,
                                  runs[0].cache, runs[0].block_table, runs[0].page_size, q8, stream)
               : hy4_mla_kv(runs[0].kva, norm_w, latent, rope_dim, eps, freqs, runs[0].pos, runs[0].n_tok,
                            runs[0].cache, slots, q8, stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l =
        m == 1 ? (runs[r0].block_table
                      ? hy4_mla_kv_paged(runs[r0].kva, norm_w, latent, rope_dim, eps, freqs, runs[r0].pos,
                                         runs[r0].n_tok, runs[r0].cache, runs[r0].block_table, runs[r0].page_size, q8,
                                         stream)
                      : hy4_mla_kv(runs[r0].kva, norm_w, latent, rope_dim, eps, freqs, runs[r0].pos, runs[r0].n_tok,
                                   runs[r0].cache, slots, q8, stream))
        : m <= 8 ? launch_mla_kv_n<8>(runs + r0, m, norm_w, latent, rope_dim, eps, freqs, slots, q8, s)
                 : launch_mla_kv_n<HY4_RUNS_MAX>(runs + r0, m, norm_w, latent, rope_dim, eps, freqs, slots, q8, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_mla_q(const float* q, const void* k_b, uint32_t heads, uint32_t nope, uint32_t latent,
                          uint32_t rope_dim, const float* freqs, const int32_t* pos, uint32_t n_tok, float* qa,
                          void* stream) {
  if (!q || !k_b || !freqs || !pos || !qa || !heads || heads > launches::kMaxGridY || !nope || nope % kQ8Block ||
      !latent || !rope_dim || rope_dim % 2 || (nope + rope_dim) % 8 || !n_tok || (uintptr_t) q % 16)
    return false;
  const uint64_t qk64 = (uint64_t) nope + rope_dim, row64 = (uint64_t) latent + rope_dim;
  if (qk64 > UINT32_MAX || row64 > UINT32_MAX || (uint64_t) heads * qk64 > UINT32_MAX ||
      (uint64_t) heads * row64 > UINT32_MAX)
    return false;
  const hipStream_t s = st(stream);
  const uint32_t qk = (uint32_t) qk64, row = (uint32_t) row64, xs = heads * qk, ys = heads * row;
  const uint64_t hb = (uint64_t) latent * nope / kQ8Block * kQ8Bytes;
  const uint8_t* kb = (const uint8_t*) k_b;
  if (n_tok > MV_MAX_TOKENS) {
    switch (pick_heads_wide(n_tok)) {
      case 24: return launch_heads_q_wide<3, 24>(kb, hb, heads, latent, nope, q, qk, xs, n_tok, qa, row, ys, rope_dim, freqs, pos, s);
      case 20: return launch_heads_q_wide<5, 20>(kb, hb, heads, latent, nope, q, qk, xs, n_tok, qa, row, ys, rope_dim, freqs, pos, s);
      case 16: return launch_heads_q_wide<4, 16>(kb, hb, heads, latent, nope, q, qk, xs, n_tok, qa, row, ys, rope_dim, freqs, pos, s);
      default: return launch_heads_q_wide<3, 12>(kb, hb, heads, latent, nope, q, qk, xs, n_tok, qa, row, ys, rope_dim, freqs, pos, s);
    }
  }
  switch (n_tok) {
    case 1: return launch_heads_q<1>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    case 2: return launch_heads_q<2>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    case 3: return launch_heads_q<3>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    case 4: return launch_heads_q<4>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    case 5:
      if constexpr (!osmos_cuda)
        return launch_heads_q_wide<2, 5>(kb, hb, heads, latent, nope, q, qk, xs, 5, qa, row, ys, rope_dim, freqs, pos, s);
      return launch_heads_q<5>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    case 6:
      if constexpr (!osmos_cuda)
        return launch_heads_q_wide<2, 6>(kb, hb, heads, latent, nope, q, qk, xs, 6, qa, row, ys, rope_dim, freqs, pos, s);
      return launch_heads_q<6>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    case 7:
      if constexpr (!osmos_cuda)
        return launch_heads_q_wide<2, 7>(kb, hb, heads, latent, nope, q, qk, xs, 7, qa, row, ys, rope_dim, freqs, pos, s);
      return launch_heads_q<7>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    case 8:
      if constexpr (!osmos_cuda)
        return launch_heads_q_wide<2, 8>(kb, hb, heads, latent, nope, q, qk, xs, 8, qa, row, ys, rope_dim, freqs, pos, s);
      return launch_heads_q<8>(kb, hb, heads, latent, nope, q, qk, xs, qa, row, ys, rope_dim, freqs, pos, s);
    default: return false;
  }
}

extern "C" bool hy4_mla_out(const float* o_lat, const void* v_b, const float* gate, uint32_t heads, uint32_t latent,
                            uint32_t v_dim, uint32_t n_tok, float* out, void* stream) {
  if (!o_lat || !v_b || !gate || !out || !heads || heads > launches::kMaxGridY || !latent || latent % kQ8Block ||
      latent % 8 || !v_dim || v_dim % 8 || !n_tok || (uintptr_t) o_lat % 16 ||
      (uint64_t) heads * latent > UINT32_MAX || (uint64_t) heads * v_dim > UINT32_MAX)
    return false;
  const hipStream_t s = st(stream);
  const uint32_t xs = heads * latent, ys = heads * v_dim;
  const uint64_t hb = (uint64_t) v_dim * latent / kQ8Block * kQ8Bytes;
  const uint8_t* vb = (const uint8_t*) v_b;
  if (n_tok > MV_MAX_TOKENS) {
    if constexpr (!osmos_cuda) {
      if (n_tok <= 12u) return launch_heads_out_wide<3, 12>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
      if (n_tok <= 16u) return launch_heads_out_wide<4, 16>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
      if (n_tok <= 24u) return launch_heads_out_wide<3, 24>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
      if (n_tok <= 32u) return launch_heads_out_wide<4, 16>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
    }
    switch (pick_heads_wide(n_tok)) {
      case 24: return launch_heads_out_wide<3, 24>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
      case 20: return launch_heads_out_wide<5, 20>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
      case 16: return launch_heads_out_wide<4, 16>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
      default: return launch_heads_out_wide<3, 12>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, out, gate, v_dim, ys, s);
    }
  }
  switch (n_tok) {
    case 1: return launch_heads_out<1>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    case 2: return launch_heads_out<2>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    case 3: return launch_heads_out<3>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    case 4: return launch_heads_out<4>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    case 5:
      if constexpr (!osmos_cuda)
        return launch_heads_out_wide<2, 5>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 5, out, gate, v_dim, ys, s);
      return launch_heads_out<5>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    case 6:
      if constexpr (!osmos_cuda)
        return launch_heads_out_wide<2, 6>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 6, out, gate, v_dim, ys, s);
      return launch_heads_out<6>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    case 7:
      if constexpr (!osmos_cuda)
        return launch_heads_out_wide<2, 7>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 7, out, gate, v_dim, ys, s);
      return launch_heads_out<7>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    case 8:
      if constexpr (!osmos_cuda)
        return launch_heads_out_wide<2, 8>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 8, out, gate, v_dim, ys, s);
      return launch_heads_out<8>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, out, gate, v_dim, ys, s);
    default: return false;
  }
}

extern "C" bool hy4_mla_out_x16(const float* o_lat, const void* v_b, const float* gate, uint32_t heads, uint32_t latent,
                                uint32_t v_dim, uint32_t n_tok, void* x16, int32_t* overflow, void* stream) {
  if (!o_lat || !v_b || !gate || !x16 || !overflow || !heads || heads > launches::kMaxGridY || !latent ||
      latent % kQ8Block || latent % 8 || !v_dim || v_dim % 8 || !n_tok || n_tok > MM_X16_ROWS_MAX ||
      (uintptr_t) o_lat % 16 || (uint64_t) heads * latent > UINT32_MAX || (uint64_t) heads * v_dim > UINT32_MAX ||
      ((heads * v_dim) % mm::kTile))
    return false;
  const hipStream_t s = st(stream);
  const uint32_t xs = heads * latent, ys = heads * v_dim;
  const uint64_t hb = (uint64_t) v_dim * latent / kQ8Block * kQ8Bytes;
  const uint8_t* vb = (const uint8_t*) v_b;
  _Float16* x16p = (_Float16*) x16;
  if (n_tok > MV_MAX_TOKENS) {
    if constexpr (!osmos_cuda) {
      if (n_tok <= 12u) return launch_heads_out_x16_wide<3, 12>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
      if (n_tok <= 16u) return launch_heads_out_x16_wide<4, 16>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
      if (n_tok <= 24u) return launch_heads_out_x16_wide<3, 24>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
      if (n_tok <= 32u) return launch_heads_out_x16_wide<4, 16>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
    }
    switch (pick_heads_wide(n_tok)) {
      case 24: return launch_heads_out_x16_wide<3, 24>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
      case 20: return launch_heads_out_x16_wide<5, 20>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
      case 16: return launch_heads_out_x16_wide<4, 16>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
      default: return launch_heads_out_x16_wide<3, 12>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, n_tok, x16p, gate, v_dim, ys, overflow, s);
    }
  }
  switch (n_tok) {
    case 1: return launch_heads_out_x16<1>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    case 2: return launch_heads_out_x16<2>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    case 3: return launch_heads_out_x16<3>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    case 4: return launch_heads_out_x16<4>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    case 5:
      if constexpr (!osmos_cuda)
        return launch_heads_out_x16_wide<2, 5>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 5, x16p, gate, v_dim, ys, overflow, s);
      return launch_heads_out_x16<5>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    case 6:
      if constexpr (!osmos_cuda)
        return launch_heads_out_x16_wide<2, 6>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 6, x16p, gate, v_dim, ys, overflow, s);
      return launch_heads_out_x16<6>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    case 7:
      if constexpr (!osmos_cuda)
        return launch_heads_out_x16_wide<2, 7>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 7, x16p, gate, v_dim, ys, overflow, s);
      return launch_heads_out_x16<7>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    case 8:
      if constexpr (!osmos_cuda)
        return launch_heads_out_x16_wide<2, 8>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, 8, x16p, gate, v_dim, ys, overflow, s);
      return launch_heads_out_x16<8>(vb, hb, heads, v_dim, latent, o_lat, latent, xs, x16p, gate, v_dim, ys, overflow, s);
    default: return false;
  }
}

extern "C" bool hy4_ix_pool(const float* keys, const void* w_value, const void* w_gate, const float* ape,
                            const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps,
                            const float* freqs, uint32_t g0, uint32_t n_groups, float* groups, void* stream) {
  if (!keys || !w_value || !w_gate || !ape || !norm_w || !groups || !dim || dim > kIxDim || dim % kQ8Block || !pool ||
      pool > kIxPoolMax || rope_dim % 2 || rope_dim > dim || !n_groups || n_groups > (uint32_t) INT32_MAX ||
      (uint64_t) g0 + n_groups > UINT32_MAX || !launches::eps_ok(eps))
    return false;
  ix_pool_kernel<<<n_groups, kIxDim, 0, st(stream)>>>(keys, (const uint8_t*) w_value, (const uint8_t*) w_gate, ape,
                                                      norm_w, dim, pool, rope_dim, eps, freqs, g0, nullptr, groups, 0,
                                                      nullptr, 0);
  return ok();
}

extern "C" bool hy4_ix_pool_at_paged(const float* keys, uint32_t slots, const void* w_value, const void* w_gate,
                                     const float* ape, const float* norm_w, uint32_t dim, uint32_t pool,
                                     uint32_t rope_dim, float eps, const float* freqs, const int32_t* pos,
                                     uint32_t n_tok, float* groups, const int32_t* block_table, uint32_t page_size,
                                     void* stream) {
  if (!keys || !w_value || !w_gate || !ape || !norm_w || !groups || !pos || !dim || dim > kIxDim || dim % kQ8Block ||
      !pool || pool > kIxPoolMax || rope_dim % 2 || rope_dim > dim || !n_tok || n_tok > (uint32_t) INT32_MAX ||
      !launches::eps_ok(eps) || (slots && (slots < pool || slots % pool)) ||
      (block_table && (!pow2(pool) || !pow2(page_size) || page_size < pool)))
    return false;
  ix_pool_kernel<<<n_tok, kIxDim, 0, st(stream)>>>(keys, (const uint8_t*) w_value, (const uint8_t*) w_gate, ape, norm_w,
                                                   dim, pool, rope_dim, eps, freqs, 0, pos, groups, slots, block_table,
                                                   block_table ? ctz_u32(page_size / pool) : 0u);
  return ok();
}

extern "C" bool hy4_ix_pool_at(const float* keys, uint32_t slots, const void* w_value, const void* w_gate,
                               const float* ape, const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim,
                               float eps, const float* freqs, const int32_t* pos, uint32_t n_tok, float* groups,
                               void* stream) {
  return hy4_ix_pool_at_paged(keys, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs, pos, n_tok,
                              groups, nullptr, 0, stream);
}

extern "C" bool hy4_ix_pool_at_runs(const Hy4IxPoolRun* runs, uint32_t n_runs, uint32_t slots, const void* w_value,
                                    const void* w_gate, const float* ape, const float* norm_w, uint32_t dim,
                                    uint32_t pool, uint32_t rope_dim, float eps, const float* freqs, void* stream) {
  if (!runs || !n_runs || !w_value || !w_gate || !ape || !norm_w || !dim || dim > kIxDim || dim % kQ8Block || !pool ||
      pool > kIxPoolMax || rope_dim % 2 || rope_dim > dim || !launches::eps_ok(eps) ||
      (slots && (slots < pool || slots % pool)))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].keys || !runs[i].pos || !runs[i].groups || !runs[i].n_tok ||
        runs[i].n_tok > (uint32_t) INT32_MAX ||
        (runs[i].block_table && (!pow2(pool) || !pow2(runs[i].page_size) || runs[i].page_size < pool)))
      return false;
  if (n_runs == 1)
    return hy4_ix_pool_at_paged(runs[0].keys, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs,
                                runs[0].pos, runs[0].n_tok, runs[0].groups, runs[0].block_table, runs[0].page_size,
                                stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l =
        m == 1   ? hy4_ix_pool_at_paged(runs[r0].keys, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps,
                                        freqs, runs[r0].pos, runs[r0].n_tok, runs[r0].groups, runs[r0].block_table,
                                        runs[r0].page_size, stream)
        : m <= 8 ? launch_ix_pool_at_n<8>(runs + r0, m, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps,
                                          freqs, s)
                 : launch_ix_pool_at_n<HY4_RUNS_MAX>(runs + r0, m, slots, w_value, w_gate, ape, norm_w, dim, pool,
                                                     rope_dim, eps, freqs, s);
    if (!ok_l) return false;
  }
  return true;
}

__global__ __launch_bounds__(kThreads) void rows_at_kernel(float* dst, const float* src, const int32_t* pos,
                                                           uint32_t n, uint32_t len, uint32_t slots) {
  for (uint32_t t = blockIdx.y; t < n; t += gridDim.y) {
    const int32_t p = pos[t];
    if (p < 0) continue;
    const uint64_t r = slots ? (uint32_t) p % slots : (uint32_t) p;
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < len; i += gridDim.x * kThreads)
      dst[r * len + i] = src[(uint64_t) t * len + i];
  }
}

extern "C" bool hy4_rows_at(float* dst, const float* src, const int32_t* pos, uint32_t n, uint32_t len, uint32_t slots,
                            void* stream) {
  if (!dst || !src || !pos || !n || !len) return false;
  const uint32_t bx = (len + kThreads - 1) / kThreads;
  rows_at_kernel<<<dim3(bx < 64 ? bx : 64, launches::grid_y(n)), kThreads, 0, st(stream)>>>(dst, src, pos, n, len,
                                                                                            slots);
  return ok();
}

extern "C" bool hy4_rows_at_runs(const Hy4RowsAtRun* runs, uint32_t n_runs, uint32_t len, uint32_t slots,
                                 void* stream) {
  if (!runs || !n_runs || !len) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].dst || !runs[i].src || !runs[i].pos || !runs[i].n_tok) return false;
  if (n_runs == 1) return hy4_rows_at(runs[0].dst, runs[0].src, runs[0].pos, runs[0].n_tok, len, slots, stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l = m == 1   ? hy4_rows_at(runs[r0].dst, runs[r0].src, runs[r0].pos, runs[r0].n_tok, len, slots, stream)
                      : m <= 8 ? launch_rows_at_n<8>(runs + r0, m, len, slots, s)
                               : launch_rows_at_n<HY4_RUNS_MAX>(runs + r0, m, len, slots, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_ix_k_norm_put_runs(const Hy4RowsAtRun* runs, uint32_t n_runs, const float* norm_w, uint32_t dim,
                                       float eps, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !norm_w || !dim || !launches::eps_ok(eps)) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].dst || !runs[i].src || !runs[i].pos || !runs[i].n_tok) return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_ix_k_norm_put_n<1>(runs + r0, 1, norm_w, dim, eps, slots, s)
                      : m <= 8 ? launch_ix_k_norm_put_n<8>(runs + r0, m, norm_w, dim, eps, slots, s)
                               : launch_ix_k_norm_put_n<HY4_RUNS_MAX>(runs + r0, m, norm_w, dim, eps, slots, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_dfly_snap_sel_runs(const Hy4DflySnapSelRun* runs, uint32_t n_runs, uint32_t top, void* stream) {
  if (!runs || !n_runs || !top) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].dst_sel || !runs[i].dst_n || !runs[i].src_sel || !runs[i].src_n || !runs[i].keep ||
        runs[i].keep > HY4_DFLY_SNAP_MAX)
      return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_dfly_snap_sel_n<1>(runs + r0, 1, top, s)
                      : m <= 8 ? launch_dfly_snap_sel_n<8>(runs + r0, m, top, s)
                               : launch_dfly_snap_sel_n<HY4_RUNS_MAX>(runs + r0, m, top, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_dfly_snap_hid_runs(const Hy4DflySnapHidRun* runs, uint32_t n_runs, uint32_t dim, void* stream) {
  if (!runs || !n_runs || !dim) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].dst || !runs[i].src || !runs[i].keep || runs[i].keep > HY4_DFLY_SNAP_MAX) return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_dfly_snap_hid_n<1>(runs + r0, 1, dim, s)
                      : m <= 8 ? launch_dfly_snap_hid_n<8>(runs + r0, m, dim, s)
                               : launch_dfly_snap_hid_n<HY4_RUNS_MAX>(runs + r0, m, dim, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_ix_query(float* q, float* w, uint32_t heads, uint32_t dim, uint32_t rope_dim, const float* freqs,
                             const int32_t* pos, uint32_t n_tok, void* stream) {
  if (!q || !w || !freqs || !pos || !heads || !dim || rope_dim % 2 || rope_dim > dim || !n_tok) return false;
  const float scale = (float) (1.0 / sqrt((double) heads) * (1.0 / sqrt((double) dim)));
  ix_query_kernel<<<n_tok, kThreads, 0, st(stream)>>>(q, w, heads, dim, rope_dim, freqs, pos, scale);
  return ok();
}

// the spread selection's scratch: 2-launch chunked top-k (select.h's ckey, citem, ccount for up to kIxChunkMaxK)
extern "C" size_t hy4_ix_spread_bytes(void) {
  return (size_t) sel::chunk_words(kIxSpreadTokens, kIxChunkMaxK) * sizeof(uint32_t);
}

extern "C" bool hy4_ix_select_paged(const float* q, const float* w, const float* groups, uint32_t heads, uint32_t dim,
                                    uint32_t pool, uint32_t top, const int32_t* pos, uint32_t n_tok,
                                    uint32_t max_groups, float* scores, int32_t* sel, int32_t* n_sel, bool read,
                                    void* spread_scratch, const int32_t* block_table, uint32_t page_size,
                                    void* stream) {
  if (!q || !w || !groups || !pos || !scores || !sel || !n_sel || !heads || heads > 16 || !dim || dim > kIxDim ||
      (dim % 4) || !pool || top < 2 || !n_tok || n_tok > (uint32_t) INT32_MAX || !max_groups ||
      (block_table && (!pow2(pool) || !pow2(page_size) || page_size < pool)))
    return false;
  // every token's own < top (guaranteed when max_groups < top): dense prefix only, skip scoring and spread
  if (max_groups < top) {
    ix_select_kernel<<<n_tok, sel::kSelectThreads, 0, st(stream)>>>(pos, pool, top, max_groups, scores, sel, n_sel);
    return ok();
  }
  const uint32_t gpp_shift = block_table ? ctz_u32(page_size / pool) : 0u;
  constexpr uint32_t kIxSpreadMinGroups = 4096;
  const bool spread = n_tok <= kIxSpreadTokens && max_groups > kIxSpreadMinGroups && top - 1u <= kIxChunkMaxK;
  if (spread && !spread_scratch) return false;
  const bool aligned16 = ((uintptr_t) q % 16 == 0) && ((uintptr_t) groups % 16 == 0);
  const hipStream_t s = st(stream);
#if !defined(__CUDACC__)
  if (read && dim == kIxDim && heads == 16 && aligned16) {
    const uint32_t chunk_tok = launches::kMaxGridY * kM2Tok;
    const uint32_t n_gtiles = (max_groups + kM2Groups - 1u) / kM2Groups;
    for (uint32_t t0 = 0; t0 < n_tok; t0 += chunk_tok) {
      const uint32_t nt = n_tok - t0 < chunk_tok ? n_tok - t0 : chunk_tok;
      const uint32_t gy = (nt + kM2Tok - 1u) / kM2Tok;
      uint32_t span = 16u;
      while (span > 1u && ((n_gtiles + span - 1u) / span) * gy < 320u) span >>= 1;
      const uint32_t gx = (n_gtiles + span - 1u) / span;
      ix_score_mm2_kernel<<<dim3(gx, gy), kM2Threads, 0, s>>>(
          q + (uint64_t) t0 * heads * dim, w + (uint64_t) t0 * heads, groups, pool, top, pos + t0, nt, max_groups, span,
          block_table, gpp_shift, scores + (uint64_t) t0 * max_groups);
      if (!ok()) return false;
    }
  } else
#endif
  if (read && dim == kIxDim && heads <= 16) {
    const uint32_t chunk_tok = launches::kMaxGridY * kMmTok;
    for (uint32_t t0 = 0; t0 < n_tok; t0 += chunk_tok) {
      const uint32_t nt = n_tok - t0 < chunk_tok ? n_tok - t0 : chunk_tok;
      ix_score_mm_kernel<<<dim3((max_groups + kMmGroups - 1) / kMmGroups, (nt + kMmTok - 1) / kMmTok), 128, 0, s>>>(
          q + (uint64_t) t0 * heads * dim, w + (uint64_t) t0 * heads, groups, heads, pool, top, pos + t0, nt,
          max_groups, block_table, gpp_shift, scores + (uint64_t) t0 * max_groups);
      if (!ok()) return false;
    }
  } else if (!read && heads == 16 && dim == kIxDim && aligned16) {
    ix_score_persist_kernel<<<kIxPBlocks, kThreads, 0, s>>>(q, w, groups, pool, top, pos, n_tok, max_groups,
                                                            block_table, gpp_shift, scores);
    if (!ok()) return false;
  } else {
    ix_score_kernel<<<(max_groups + kIxTile - 1) / kIxTile, kThreads, 0, s>>>(
        q, w, groups, heads, dim, pool, top, pos, n_tok, max_groups, block_table, gpp_shift, scores);
    if (!ok()) return false;
  }
  if (!spread) {
    ix_select_kernel<<<n_tok, sel::kSelectThreads, 0, s>>>(pos, pool, top, max_groups, scores, sel, n_sel);
    return ok();
  }
  const uint32_t want = top - 1u;
  const uint64_t n_cand = (uint64_t) n_tok * sel::kChunks * want;
  uint32_t* ckey = (uint32_t*) spread_scratch;
  uint32_t* citem = ckey + n_cand;
  uint32_t* ccount = citem + n_cand;
  ix_chunk_select_kernel<<<dim3(sel::kChunks, n_tok), sel::kSelectThreads, 0, s>>>(
      scores, pos, pool, top, max_groups, ckey, citem, ccount);
  if (!ok()) return false;
  ix_merge_select_kernel<<<n_tok, sel::kSelectThreads, 0, s>>>(pos, pool, top, max_groups, ckey, citem, ccount, sel,
                                                               n_sel);
  return ok();
}

extern "C" bool hy4_ix_select(const float* q, const float* w, const float* groups, uint32_t heads, uint32_t dim,
                              uint32_t pool, uint32_t top, const int32_t* pos, uint32_t n_tok, uint32_t max_groups,
                              float* scores, int32_t* sel, int32_t* n_sel, bool read, void* spread_scratch,
                              void* stream) {
  return hy4_ix_select_paged(q, w, groups, heads, dim, pool, top, pos, n_tok, max_groups, scores, sel, n_sel, read,
                             spread_scratch, nullptr, 0, stream);
}

extern "C" bool hy4_ix_select_runs(const Hy4IxSelectRun* runs, uint32_t n_runs, uint32_t heads, uint32_t dim,
                                   uint32_t pool, uint32_t top, float* scores, uint64_t score_floats, bool read,
                                   void* spread_scratch, void* stream) {
  if (!runs || !n_runs || !scores || !heads || heads > 16 || !dim || dim > kIxDim || (dim % 4) || !pool || top < 2)
    return false;
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].q || !runs[i].w || !runs[i].groups || !runs[i].pos || !runs[i].sel || !runs[i].n_sel ||
        !runs[i].n_tok || runs[i].n_tok > (uint32_t) INT32_MAX || !runs[i].max_groups ||
        (runs[i].block_table && (!pow2(pool) || !pow2(runs[i].page_size) || runs[i].page_size < pool)))
      return false;
    const uint64_t need = runs[i].max_groups >= top ? (uint64_t) runs[i].n_tok * runs[i].max_groups : 0;
    if (need > score_floats) return false;
  }
  if (n_runs == 1 || read) {
    for (uint32_t i = 0; i < n_runs; i++)
      if (!hy4_ix_select_paged(runs[i].q, runs[i].w, runs[i].groups, heads, dim, pool, top, runs[i].pos, runs[i].n_tok,
                               runs[i].max_groups, scores, runs[i].sel, runs[i].n_sel, read, spread_scratch,
                               runs[i].block_table, runs[i].page_size, stream))
        return false;
    return true;
  }
  const hipStream_t s = st(stream);
  constexpr uint32_t kMaxBatchedGroups = 16384;
  uint32_t i = 0;
  while (i < n_runs) {
    IxSelItem items[HY4_RUNS_MAX];
    uint32_t m = 0, max_tok = 0, max_groups_scored = 0;
    uint64_t used = 0;
    while (i < n_runs && m < HY4_RUNS_MAX && runs[i].max_groups <= kMaxBatchedGroups) {
      const bool needs_score = runs[i].max_groups >= top;
      const uint64_t need = needs_score ? (uint64_t) runs[i].n_tok * runs[i].max_groups : 0;
      if (need > score_floats) break;
      if (m > 0 && used + need > score_floats) break;
      items[m] = {runs[i], used, runs[i].block_table ? ctz_u32(runs[i].page_size / pool) : 0u};
      used += need;
      if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
      if (needs_score && runs[i].max_groups > max_groups_scored) max_groups_scored = runs[i].max_groups;
      m++, i++;
    }
    if (m == 0) {
      if (!hy4_ix_select_paged(runs[i].q, runs[i].w, runs[i].groups, heads, dim, pool, top, runs[i].pos, runs[i].n_tok,
                               runs[i].max_groups, scores, runs[i].sel, runs[i].n_sel, read, spread_scratch,
                               runs[i].block_table, runs[i].page_size, stream))
        return false;
      i++;
      continue;
    }
    const bool ok_l = m == 1   ? hy4_ix_select_paged(items[0].r.q, items[0].r.w, items[0].r.groups, heads, dim, pool,
                                                     top, items[0].r.pos, items[0].r.n_tok, items[0].r.max_groups,
                                                     scores, items[0].r.sel, items[0].r.n_sel, read, spread_scratch,
                                                     items[0].r.block_table, items[0].r.page_size, stream)
                      : m <= 8 ? launch_ix_select_n<8>(items, m, max_tok, max_groups_scored, heads, dim, pool, top,
                                                       scores, s)
                               : launch_ix_select_n<HY4_RUNS_MAX>(items, m, max_tok, max_groups_scored, heads, dim,
                                                                  pool, top, scores, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_mla_qrope(const float* q, uint32_t heads, uint32_t qk, uint32_t row, uint32_t rope_dim,
                              const float* freqs, const int32_t* pos, uint32_t n_tok, float* qa, void* stream) {
  if (!q || !freqs || !pos || !qa || !heads || heads > launches::kMaxGridY || !n_tok || !rope_dim || rope_dim % 2 ||
      rope_dim > qk || rope_dim > row)
    return false;
  q_rope_kernel<<<launches::grid_y(n_tok), kThreads, 0, st(stream)>>>(q, n_tok, heads, qk, row, rope_dim, freqs, pos,
                                                                      qa);
  return ok();
}

extern "C" bool hy4_mla_qrope16(const float* q, uint32_t heads, uint32_t qk, uint32_t row, uint32_t rope_dim,
                                const float* freqs, const int32_t* pos, uint32_t n_tok, void* qa, void* stream) {
  constexpr uint32_t kRun = 2 * kRope16Pairs;
  if (!q || !freqs || !pos || !qa || !heads || heads > launches::kMaxGridY || !n_tok || !rope_dim ||
      rope_dim % kRun || rope_dim / 2 > kRopeCacheMax || rope_dim > qk || rope_dim > row || qk % 4 || row % kRun ||
      (uintptr_t) q % 16 || (uintptr_t) qa % 16)
    return false;
  q_rope16_kernel<<<launches::grid_y(n_tok), kThreads, 0, st(stream)>>>(q, n_tok, heads, qk, row, rope_dim, freqs, pos,
                                                                        (_Float16*) qa);
  return ok();
}

extern "C" bool hy4_gate_mul(float* out, const float* gate, uint64_t n, void* stream) {
  if (!out || !gate || !n || !launches::grid_ok(n)) return false;
  if (!(n % 4) && !((uintptr_t) out % 16) && !((uintptr_t) gate % 16)) {
    const uint64_t n4 = n >> 2;
    gate4_kernel<<<(unsigned) ((n4 + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
        (float4*) out, (const float4*) gate, n4);
    return ok();
  }
  gate_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(out, gate, n);
  return ok();
}

extern "C" bool hy4_gate_mul_x16(const float* in, const float* gate, uint32_t cols, uint32_t n_tok, float* out,
                                 void* x16, int32_t* overflow, void* stream) {
  if (!in || !gate || !cols || cols % mm::kTile || !n_tok || n_tok > MM_X16_ROWS_MAX || !x16 || !overflow ||
      (uintptr_t) in % 16 || (uintptr_t) gate % 16 || (out && (uintptr_t) out % 16))
    return false;
  const uint64_t pad = ((uint64_t) n_tok + mm::kTile - 1u) / mm::kTile * mm::kTile;
  const uint64_t runs = pad * cols / kGateRun;
  if (!launches::grid_ok(runs)) return false;
  gate_mul_x16_kernel<<<(unsigned) ((runs + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
      in, gate, cols, n_tok, out, (_Float16*) x16, overflow);
  return ok();
}

// DFly2's draft block: each draft row's groups - the target layer's picks for the last accepted token (its
// snapshot: snap_n groups ascending, the last the token's own) and every group after that one through the row's own
// position (the block's rows, written at anchor ..): a thread a row
__device__ inline void dfly_sel_body(const int32_t* snap, const int32_t* snap_n, int32_t anchor, uint32_t pool,
                                     uint32_t rows, uint32_t cap, int32_t* sel, int32_t* n_sel) {
  const uint32_t j = threadIdx.x;
  if (j >= rows) return;
  int32_t n = *snap_n;
  if (n < 0) n = 0;
  if ((uint32_t) n > cap) n = (int32_t) cap;
  const int32_t own = (anchor - 1) / (int32_t) pool, last = (anchor + (int32_t) j) / (int32_t) pool;
  int32_t* out = sel + (uint64_t) j * cap;
  for (int32_t i = 0; i < n; i++) out[i] = snap[i];
  int32_t k = n;
  for (int32_t g = own + 1; g <= last && (uint32_t) k < cap; g++) out[k++] = g;
  n_sel[j] = k;
}

__global__ __launch_bounds__(64) void dfly_sel_kernel(const int32_t* snap, const int32_t* snap_n, int32_t anchor,
                                                      uint32_t pool, uint32_t rows, uint32_t cap, int32_t* sel,
                                                      int32_t* n_sel) {
  dfly_sel_body(snap, snap_n, anchor, pool, rows, cap, sel, n_sel);
}

static bool dfly_sel_cap_ok(uint32_t pool, uint32_t top, uint32_t rows, uint32_t cap) {
  if (!pool || pool > (uint32_t) INT32_MAX || !rows || rows > HY4_DFLY_MAX_ROWS) return false;
  const uint64_t need = (uint64_t) top + ((uint64_t) rows + pool - 1) / pool + 1;
  return (uint64_t) cap >= need;
}

extern "C" bool hy4_dfly_sel(const int32_t* snap, const int32_t* snap_n, int32_t anchor, uint32_t pool, uint32_t top,
                             uint32_t rows, uint32_t cap, int32_t* sel, int32_t* n_sel, void* stream) {
  if (!snap || !snap_n || anchor < 1 || (uint64_t) anchor + rows > (uint64_t) INT32_MAX ||
      !dfly_sel_cap_ok(pool, top, rows, cap) || !sel || !n_sel)
    return false;
  dfly_sel_kernel<<<1, 64, 0, st(stream)>>>(snap, snap_n, anchor, pool, rows, cap, sel, n_sel);
  return ok();
}

struct DflySelBatch {
  Hy4DflySelRun r[HY4_RUNS_MAX];
};
__global__ __launch_bounds__(64) void dfly_sel_runs_kernel(DflySelBatch b, uint32_t pool, uint32_t rows, uint32_t cap) {
  const Hy4DflySelRun& run = b.r[blockIdx.x];
  dfly_sel_body(run.snap, run.snap_n, run.anchor, pool, rows, cap, run.sel, run.n_sel);
}

extern "C" bool hy4_dfly_sel_runs(const Hy4DflySelRun* runs, uint32_t n_runs, uint32_t pool, uint32_t top,
                                  uint32_t rows, uint32_t cap, void* stream) {
  if (!runs || !n_runs || !dfly_sel_cap_ok(pool, top, rows, cap)) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].snap || !runs[i].snap_n || runs[i].anchor < 1 ||
        (uint64_t) runs[i].anchor + rows > (uint64_t) INT32_MAX || !runs[i].sel || !runs[i].n_sel)
      return false;
  if (n_runs == 1)
    return hy4_dfly_sel(runs[0].snap, runs[0].snap_n, runs[0].anchor, pool, top, rows, cap, runs[0].sel, runs[0].n_sel,
                        stream);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += HY4_RUNS_MAX) {
    const uint32_t c = n_runs - a < HY4_RUNS_MAX ? n_runs - a : HY4_RUNS_MAX;
    DflySelBatch b{};
    for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
    dfly_sel_runs_kernel<<<c, 64, 0, ss>>>(b, pool, rows, cap);
    if (!ok()) return false;
  }
  return true;
}

// a row's greatest logit (the lowest index among equal ones) and its softmax probability: max, then sum exp(x - max)
// by a fixed tree, p = 1 / sum
constexpr int kPickThreads = 1024;
__global__ __launch_bounds__(kPickThreads) void dfly_pick_kernel(const float* x, uint32_t n, int32_t* id, float* p) {
  __shared__ float lds[kPickThreads];
  __shared__ int ldi[kPickThreads];
  const float* row = x + (uint64_t) blockIdx.x * n;
  float m = -INFINITY;
  int mi = 0;
  for (uint32_t i = threadIdx.x; i < n; i += kPickThreads)
    if (row[i] > m) m = row[i], mi = (int) i;
  const int best = block_argmax<kPickThreads>(&m, mi, lds, ldi);
  float s = 0;
  for (uint32_t i = threadIdx.x; i < n; i += kPickThreads) s += expf(row[i] - m);
  s = block_sum<kPickThreads>(s, lds);
  const bool valid = isfinite(m) && s > 0.0f && isfinite(s);
  if (threadIdx.x == 0) id[blockIdx.x] = valid ? best : -1, p[blockIdx.x] = valid ? 1.0f / s : 0.0f;
}

extern "C" bool hy4_dfly_pick(const float* logits, uint32_t n, int32_t* id, float* p, void* stream) {
  if (!logits || !n || n > (uint32_t) INT32_MAX || !id || !p) return false;
  dfly_pick_kernel<<<1, kPickThreads, 0, st(stream)>>>(logits, n, id, p);
  return ok();
}

extern "C" bool hy4_dfly_pick_many(const float* logits, uint32_t n, uint32_t rows, int32_t* id, float* p,
                                   void* stream) {
  if (!logits || !n || n > (uint32_t) INT32_MAX || !rows || rows > (uint32_t) INT32_MAX || !id || !p) return false;
  dfly_pick_kernel<<<rows, kPickThreads, 0, st(stream)>>>(logits, n, id, p);
  return ok();
}

// 2-launch single-pass DFly2 argmax + softmax probability (64 blocks x 256 threads per row):
// reads logits ONCE into registers (vocab <= 262,144), computes exact block (max, argmax, sum_exp), merges in 1 block.
constexpr uint32_t kPickSplit = 64;
constexpr uint32_t kPickBlock = 256;
constexpr uint32_t kPickRegs = 16;  // 16 * 256 = 4096 values/block -> covers vocab <= 262,144 in 1 DRAM pass

template <bool HasAdd>
__global__ __launch_bounds__(kPickBlock) void dfly_pick_part_kernel(const float* __restrict__ x,
                                                                    const float* __restrict__ add, uint32_t add_stride,
                                                                    uint32_t n, uint32_t rows, float* __restrict__ pv,
                                                                    int32_t* __restrict__ pi,
                                                                    float* __restrict__ ps) {
  __shared__ float lds[kPickBlock];
  __shared__ int ldi[kPickBlock];
  const uint32_t b = blockIdx.x;
  const uint32_t per = (n + kPickSplit - 1) / kPickSplit;
  const uint32_t lo = b * per, hi = lo + per < n ? lo + per : n;
  const bool in_regs = per <= kPickRegs * kPickBlock;
  for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const float* row = x + (uint64_t) r * n;
    const float* arow = HasAdd ? add + (uint64_t) r * add_stride : nullptr;
    float bv = -INFINITY;
    int bi = 0;
    if (in_regs) {
      float reg[kPickRegs];
#pragma unroll
      for (uint32_t j = 0; j < kPickRegs; j++) {
        const uint32_t i = lo + threadIdx.x + j * kPickBlock;
        if (i < hi) {
          const float v = HasAdd ? row[i] + arow[i] : row[i];
          reg[j] = v;
          if (v > bv) bv = v, bi = (int) i;
        }
      }
      const int best = block_argmax<kPickBlock>(&bv, bi, lds, ldi);
      const float m = bv;
      float s = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kPickRegs; j++) {
        const uint32_t i = lo + threadIdx.x + j * kPickBlock;
        if (i < hi) s += m == -INFINITY ? (isnan(reg[j]) ? NAN : 0.0f) : expf(reg[j] - m);
      }
      s = block_sum<kPickBlock>(s, lds);
      if (!threadIdx.x) {
        pv[(uint64_t) r * kPickSplit + b] = m;
        pi[(uint64_t) r * kPickSplit + b] = best;
        ps[(uint64_t) r * kPickSplit + b] = s;
      }
    } else {
      for (uint32_t i = lo + threadIdx.x; i < hi; i += kPickBlock) {
        const float v = HasAdd ? row[i] + arow[i] : row[i];
        if (v > bv) bv = v, bi = (int) i;
      }
      const int best = block_argmax<kPickBlock>(&bv, bi, lds, ldi);
      const float m = bv;
      float s = 0.0f;
      for (uint32_t i = lo + threadIdx.x; i < hi; i += kPickBlock) {
        const float v = HasAdd ? row[i] + arow[i] : row[i];
        s += m == -INFINITY ? (isnan(v) ? NAN : 0.0f) : expf(v - m);
      }
      s = block_sum<kPickBlock>(s, lds);
      if (!threadIdx.x) {
        pv[(uint64_t) r * kPickSplit + b] = m;
        pi[(uint64_t) r * kPickSplit + b] = best;
        ps[(uint64_t) r * kPickSplit + b] = s;
      }
    }
  }
}

__global__ __launch_bounds__(kPickSplit) void dfly_pick_merge_kernel(const float* __restrict__ pv,
                                                                     const int32_t* __restrict__ pi,
                                                                     const float* __restrict__ ps,
                                                                     int32_t* __restrict__ id,
                                                                     float* __restrict__ p) {
  __shared__ float lds[kPickSplit];
  __shared__ int ldi[kPickSplit];
  const uint32_t r = blockIdx.x, t = threadIdx.x;
  const float mv = pv[(uint64_t) r * kPickSplit + t];
  float v = mv;
  const int best = block_argmax<kPickSplit>(&v, pi[(uint64_t) r * kPickSplit + t], lds, ldi);
  const float psv = ps[(uint64_t) r * kPickSplit + t];
  const float scaled = isnan(psv) ? NAN : (mv == -INFINITY || v == -INFINITY) ? 0.0f : psv * expf(mv - v);
  const float s = block_sum<kPickSplit>(scaled, lds);
  const bool valid = isfinite(v) && s > 0.0f && isfinite(s);
  if (!t) id[r] = valid ? best : -1, p[r] = valid ? 1.0f / s : 0.0f;
}

extern "C" uint64_t hy4_dfly_pick_scratch(uint32_t rows) {
  return (uint64_t) rows * kPickSplit * (sizeof(float) + sizeof(int32_t) + sizeof(float));
}

extern "C" bool hy4_dfly_pick_fast(const float* logits, uint32_t n, uint32_t rows, int32_t* id, float* p,
                                   void* scratch, void* stream) {
  if (!logits || !n || n > (uint32_t) INT32_MAX || !rows || rows > (uint32_t) INT32_MAX || !id || !p || !scratch)
    return false;
  const hipStream_t ss = st(stream);
  float* pv = (float*) scratch;
  int32_t* pi = (int32_t*) (pv + (uint64_t) rows * kPickSplit);
  float* ps = (float*) (pi + (uint64_t) rows * kPickSplit);
  dfly_pick_part_kernel<false><<<dim3(kPickSplit, launches::grid_y(rows)), kPickBlock, 0, ss>>>(
      logits, nullptr, 0, n, rows, pv, pi, ps);
  if (!ok()) return false;
  dfly_pick_merge_kernel<<<rows, kPickSplit, 0, ss>>>(pv, pi, ps, id, p);
  return ok();
}

extern "C" bool hy4_dfly_add_pick_fast(const float* base, uint32_t base_stride, const float* delta, uint32_t n,
                                       uint32_t rows, int32_t* id, float* p, void* scratch, void* stream) {
  if (!base || !delta || !n || n > (uint32_t) INT32_MAX || base_stride < n || !rows || rows > (uint32_t) INT32_MAX ||
      !id || !p || !scratch)
    return false;
  const hipStream_t ss = st(stream);
  float* pv = (float*) scratch;
  int32_t* pi = (int32_t*) (pv + (uint64_t) rows * kPickSplit);
  float* ps = (float*) (pi + (uint64_t) rows * kPickSplit);
  dfly_pick_part_kernel<true><<<dim3(kPickSplit, launches::grid_y(rows)), kPickBlock, 0, ss>>>(
      delta, base, base_stride, n, rows, pv, pi, ps);
  if (!ok()) return false;
  dfly_pick_merge_kernel<<<rows, kPickSplit, 0, ss>>>(pv, pi, ps, id, p);
  return ok();
}

// Argmax-only DFly2.1 base + delta picker when confidence_head supplies prob: skips V expf() softmax calls per step
// while preserving exact NaN/Inf fail-closed semantics (any NaN or non-finite max -> id = -1, lowest-index tie-break).
__global__ __launch_bounds__(kPickBlock) void dfly_argmax_part_kernel(const float* __restrict__ delta,
                                                                      const float* __restrict__ base,
                                                                      uint32_t base_stride, uint32_t n, uint32_t rows,
                                                                      float* __restrict__ pv, int32_t* __restrict__ pi,
                                                                      float* __restrict__ pnan) {
  __shared__ float lds[kPickBlock];
  __shared__ int ldi[kPickBlock];
  __shared__ uint32_t any_nan;
  const uint32_t b = blockIdx.x;
  const uint32_t per = (n + kPickSplit - 1) / kPickSplit;
  const uint32_t lo = b * per, hi = lo + per < n ? lo + per : n;
  for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
    if (!threadIdx.x) any_nan = 0u;
    __syncthreads();
    const float* drow = delta + (uint64_t) r * n;
    const float* brow = base + (uint64_t) r * base_stride;
    float bv = -INFINITY;
    int bi = 0;
    bool local_nan = false;
    for (uint32_t i = lo + threadIdx.x; i < hi; i += kPickBlock) {
      const float v = drow[i] + brow[i];
      if (isnan(v)) local_nan = true;
      else if (v > bv) bv = v, bi = (int) i;
    }
    if (local_nan) atomicOr(&any_nan, 1u);
    const int best = block_argmax<kPickBlock>(&bv, bi, lds, ldi);
    if (!threadIdx.x) {
      pv[(uint64_t) r * kPickSplit + b] = bv;
      pi[(uint64_t) r * kPickSplit + b] = best;
      pnan[(uint64_t) r * kPickSplit + b] = any_nan ? NAN : 1.0f;
    }
    if (r + gridDim.y < rows) __syncthreads();
  }
}

__global__ __launch_bounds__(kPickSplit) void dfly_argmax_merge_kernel(const float* __restrict__ pv,
                                                                       const int32_t* __restrict__ pi,
                                                                       const float* __restrict__ pnan,
                                                                       int32_t* __restrict__ id) {
  __shared__ float lds[kPickSplit];
  __shared__ int ldi[kPickSplit];
  const uint32_t r = blockIdx.x, t = threadIdx.x;
  float v = pv[(uint64_t) r * kPickSplit + t];
  const int best = block_argmax<kPickSplit>(&v, pi[(uint64_t) r * kPickSplit + t], lds, ldi);
  const float nf = block_sum<kPickSplit>(pnan[(uint64_t) r * kPickSplit + t], lds);
  const bool valid = isfinite(v) && isfinite(nf);
  if (!t) id[r] = valid ? best : -1;
}

extern "C" bool hy4_dfly_add_argmax_fast(const float* base, uint32_t base_stride, const float* delta, uint32_t n,
                                         uint32_t rows, int32_t* id, void* scratch, void* stream) {
  if (!base || !delta || !n || n > (uint32_t) INT32_MAX || base_stride < n || !rows || rows > (uint32_t) INT32_MAX ||
      !id || !scratch)
    return false;
  const hipStream_t ss = st(stream);
  float* pv = (float*) scratch;
  int32_t* pi = (int32_t*) (pv + (uint64_t) rows * kPickSplit);
  float* pnan = (float*) (pi + (uint64_t) rows * kPickSplit);
  dfly_argmax_part_kernel<<<dim3(kPickSplit, launches::grid_y(rows)), kPickBlock, 0, ss>>>(
      delta, base, base_stride, n, rows, pv, pi, pnan);
  if (!ok()) return false;
  dfly_argmax_merge_kernel<<<rows, kPickSplit, 0, ss>>>(pv, pi, pnan, id);
  return ok();
}

// DFly2.1 fuse012: add per-slot gated anchor fusion into slots 0..min(rows,3)-1 of each lane's block
__global__ __launch_bounds__(kThreads) void dfly_fuse012_add_kernel(
    float* __restrict__ h, uint32_t rows, const float* __restrict__ fused, const float* __restrict__ g0,
    const float* __restrict__ g1, const float* __restrict__ g2, uint32_t dim) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= dim) return;
  const uint32_t slot = blockIdx.y, lane = blockIdx.z;
  const float* g = slot == 0 ? g0 : (slot == 1 ? g1 : g2);
  const float f = fused[(uint64_t) lane * dim + i];
  float* dst = h + ((uint64_t) lane * rows + slot) * dim + i;
  *dst = fmaf(g[i], f, *dst);
}

extern "C" bool hy4_dfly_fuse012_add(float* h, uint32_t rows, const float* fused, const float* g0, const float* g1,
                                     const float* g2, uint32_t dim, uint32_t lanes, void* stream) {
  if (!h || !fused || !g0 || !g1 || !g2 || !rows || !dim || !lanes || lanes > HY4_RUNS_MAX || !launches::grid_ok(dim))
    return false;
  const uint32_t n_slots = rows < 3u ? rows : 3u;
  dfly_fuse012_add_kernel<<<dim3(launches::grid(dim), n_slots, lanes), kThreads, 0, st(stream)>>>(
      h, rows, fused, g0, g1, g2, dim);
  return ok();
}

// DFly2.1 logit correction slot_scale (in-place on lc_low) + confidence_head sigmoid(dot(conf_w, [z; lc_low]) + conf_b)
__global__ __launch_bounds__(kThreads) void dfly_lc_scale_conf_kernel(
    float* __restrict__ lc_low, uint32_t rank, const float* __restrict__ slot_scale, const float* __restrict__ z,
    uint32_t z_stride, uint32_t dim, const float* __restrict__ conf_w, float conf_b, bool conf_with_lc,
    float* __restrict__ out_conf) {
  __shared__ float lds[kThreads];
  const uint32_t lane = blockIdx.x, t = threadIdx.x;
  const float sc = slot_scale ? *slot_scale : 1.0f;
  float* low = lc_low + (uint64_t) lane * rank;
  float acc = 0.0f;
  if (conf_w) {
    const float* zr = z + (uint64_t) lane * z_stride;
    for (uint32_t i = t; i < dim; i += kThreads) acc = fmaf(zr[i], conf_w[i], acc);
  }
  for (uint32_t j = t; j < rank; j += kThreads) {
    const float v = slot_scale ? low[j] * sc : low[j];
    if (slot_scale) low[j] = v;
    if (conf_w && conf_with_lc) acc = fmaf(v, conf_w[(uint64_t) dim + j], acc);
  }
  if (conf_w) {
    const float s = block_sum<kThreads>(acc, lds) + conf_b;
    if (t == 0) out_conf[lane] = isfinite(s) ? 1.0f / (1.0f + expf(-s)) : NAN;
  }
}

extern "C" bool hy4_dfly_lc_scale_conf(float* lc_low, uint32_t rank, const float* slot_scale, const float* z,
                                       uint32_t z_stride, uint32_t dim, const float* conf_w, float conf_b,
                                       bool conf_with_lc, uint32_t lanes, float* out_conf, void* stream) {
  if (!lc_low || !rank || !lanes || lanes > HY4_RUNS_MAX) return false;
  if (conf_w && (!z || !dim || z_stride < dim || !out_conf || !std::isfinite(conf_b))) return false;
  if (!slot_scale && !conf_w) return true;
  dfly_lc_scale_conf_kernel<<<lanes, kThreads, 0, st(stream)>>>(lc_low, rank, slot_scale, z, z_stride, dim, conf_w,
                                                                conf_b, conf_with_lc, out_conf);
  return ok();
}

// Fused dual-half RMSNorm into concatenated [2 * dim] row (used by DFly2 fusion + 5 correction steps, 0-ULP exact)
struct DflyPtrs {
  const float* p[HY4_RUNS_MAX];
};
__global__ __launch_bounds__(kThreads) void dfly_cat_rms_kernel(const float* a, uint32_t a_stride, DflyPtrs ap,
                                                                bool a_use_ptrs, const float* b, uint32_t b_stride,
                                                                DflyPtrs bp, bool b_use_ptrs,
                                                                const float* __restrict__ wa,
                                                                const float* __restrict__ wb, float eps, uint32_t dim,
                                                                float* __restrict__ cat) {
  __shared__ float lds[kThreads];
  const uint32_t half = blockIdx.x, lane = blockIdx.y;
  const float* src = half == 0 ? (a_use_ptrs ? ap.p[lane] : a + (uint64_t) lane * a_stride)
                               : (b_use_ptrs ? bp.p[lane] : b + (uint64_t) lane * b_stride);
  const float* w = half == 0 ? wa : wb;
  float* dst = cat + (uint64_t) lane * 2 * dim + (uint64_t) half * dim;
  float ss = 0.0f;
  constexpr uint32_t kRegs = 16;
  if (dim <= kRegs * kThreads) {
    float reg[kRegs];
#pragma unroll
    for (uint32_t j = 0; j < kRegs; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) {
        const float v = src[i];
        reg[j] = v;
        ss += v * v;
      }
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
#pragma unroll
    for (uint32_t j = 0; j < kRegs; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) dst[i] = (reg[j] * r) * w[i];
    }
  } else {
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) ss += src[i] * src[i];
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) dst[i] = (src[i] * r) * w[i];
  }
}

extern "C" bool hy4_dfly_cat_rms(const float* a, uint32_t a_stride, const float* const* a_ptrs, const float* b,
                                 uint32_t b_stride, const float* const* b_ptrs, const float* wa, const float* wb,
                                 float eps, uint32_t dim, uint32_t lanes, float* cat, void* stream) {
  if ((!a && !a_ptrs) || (!b && !b_ptrs) || !wa || !wb || !cat || !dim || !lanes || lanes > HY4_RUNS_MAX ||
      !launches::eps_ok(eps))
    return false;
  DflyPtrs ap{}, bp{};
  if (a_ptrs) {
    for (uint32_t i = 0; i < lanes; i++) {
      if (!a_ptrs[i]) return false;
      ap.p[i] = a_ptrs[i];
    }
  }
  if (b_ptrs) {
    for (uint32_t i = 0; i < lanes; i++) {
      if (!b_ptrs[i]) return false;
      bp.p[i] = b_ptrs[i];
    }
  }
  dfly_cat_rms_kernel<<<dim3(2, lanes), kThreads, 0, st(stream)>>>(a, a_stride, ap, a_ptrs != nullptr, b, b_stride, bp,
                                                                   b_ptrs != nullptr, wa, wb, eps, dim, cat);
  return ok();
}

extern "C" bool hy4_moe_stage_remap(const void* const* in0, const void* const* in1, const void* const* in2,
                                    const int32_t* in_cnt, const uint32_t* in_xg, const uint32_t* in_yg,
                                    const uint32_t* in_xd, const uint32_t* in_yd, const Hy4StageRuns* runs,
                                    uint64_t b_lo, uint64_t b_hi, void* dst_vram, bool include_vram, uint64_t ram_lo,
                                    uint64_t ram_hi, const void** out0, const void** out1, const void** out2,
                                    int32_t* out_cnt, uint32_t* out_xg, uint32_t* out_yg, uint32_t* out_xd,
                                    uint32_t* out_yd, void* stream) {
  const bool vram_only = (b_lo == 0 && b_hi == 0 && include_vram);
  if (!in0 || !in1 || !in2 || !in_cnt || !in_xg || !in_yg || !in_xd || !in_yd || !runs || !runs->n_runs ||
      runs->n_runs > 4u || (!vram_only && (b_lo >= b_hi || !dst_vram)) || (include_vram && ram_lo > ram_hi) ||
      !out0 || !out1 || !out2 || !out_cnt || !out_xg || !out_yg || !out_xd || !out_yd)
    return false;
  for (uint32_t r = 0; r < runs->n_runs; r++) {
    const uint32_t f0 = runs->first[r], c0 = runs->count[r], cap0 = runs->cap[r];
    if (cap0 > c0 || c0 > UINT32_MAX - kThreads || f0 > UINT32_MAX - c0) return false;
    for (uint32_t q = 0; q < r; q++) {
      const uint32_t f1 = runs->first[q], cap1 = runs->cap[q];
      if (cap0 && cap1 && f0 < f1 + cap1 && f1 < f0 + cap0) return false;
    }
  }
  moe_stage_remap_kernel<<<runs->n_runs, kThreads, 0, st(stream)>>>(
      in0, in1, in2, in_cnt, in_xg, in_yg, in_xd, in_yd, *runs, b_lo, b_hi, (uint64_t) (uintptr_t) dst_vram,
      include_vram, ram_lo, ram_hi, out0, out1, out2, out_cnt, out_xg, out_yg, out_xd, out_yd);
  return ok();
}
