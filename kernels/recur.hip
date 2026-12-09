// the recur module's steps (include/osmos/gpu/recur_ops.h), F32: R5-A's reference's math_ops.py
// (jasontitus/dsv41-loop-eval, MIT) - entry_apply, loop_cd, lora_delta - each a row's sums in a fixed order, the
// order src/recur/ref.c sums in.
// decode splits the parts across workgroups and reuses weights across n <= 4 tokens; prefill tiles tokens through LDS
// and registers so A, B, x16, and entry weights are reused across tiles with the exact same per-row FMA order (0-ULP).
#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/recur_ops.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kTile = 16;   // mm.h's x16 tile: a 16 x 16 fragment contiguous
constexpr int kEntryScalars = 4; // a row's rms(anchor), rms(s), rms(s / rms(s)) (and a pad: a row 16 bytes)
static_assert(RECUR_RANK_MAX == kThreads, "a rank's values one block's threads");

// a row's input value i: a low-rank product's x, wherever it is
struct RowsF32 {  // row t at x + t xs, group g's at g in
  const float* x;
  uint32_t xs, in;
  __device__ float operator()(uint32_t t, uint32_t g, uint32_t i) const {
    return x[(uint64_t) t * xs + (uint64_t) g * in + i];
  }
};
struct RowsX16 {  // mm.h's tiled f16: token t's column c at (t / 16) 16 xts + (c / 16) 256 + (t % 16) 16 + c % 16
  const _Float16* x;
  uint32_t xts, in;
  __device__ float operator()(uint32_t t, uint32_t g, uint32_t i) const {
    const uint32_t c = g * in + i;
    return (float) x[(uint64_t) (t / kTile) * kTile * xts + (uint64_t) (c / kTile) * kTile * kTile +
                     (t % kTile) * kTile + c % kTile];
  }
};
struct EntryPair {  // [s / rms(s), anchor / rms(anchor)] of row t, never stored
  const float *s, *anchor, *scal;
  uint32_t d;
  __device__ float operator()(uint32_t t, uint32_t, uint32_t i) const {
    const float* sc = scal + (uint64_t) t * kEntryScalars;
    return i < d ? s[(uint64_t) t * d + i] / sc[1] : anchor[(uint64_t) t * d + i - d] / sc[0];
  }
};

// general fallback: mid[t][g][j] = sum over i of x(t, g, i) a_g[i][j] (parts strided runs, then parts in order)
template <class X>
__global__ __launch_bounds__(kThreads) void lowrank_mid_kernel(X x, const float* a, uint32_t in, uint32_t rank,
                                                               uint32_t groups, float* mid) {
  __shared__ float part[kThreads];
  const uint32_t t = blockIdx.x, g = blockIdx.y, parts = kThreads / rank;
  const uint32_t j = threadIdx.x % rank, p = threadIdx.x / rank;
  const float* ag = a + (uint64_t) g * in * rank;
  float acc = 0.0f;
  uint32_t i = p;
  for (; i + 3 * parts < in; i += 4 * parts) {
    const float x0 = x(t, g, i), a0 = ag[(uint64_t) i * rank + j];
    const float x1 = x(t, g, i + parts), a1 = ag[(uint64_t) (i + parts) * rank + j];
    const float x2 = x(t, g, i + 2 * parts), a2 = ag[(uint64_t) (i + 2 * parts) * rank + j];
    const float x3 = x(t, g, i + 3 * parts), a3 = ag[(uint64_t) (i + 3 * parts) * rank + j];
    acc = fmaf(x0, a0, acc);
    acc = fmaf(x1, a1, acc);
    acc = fmaf(x2, a2, acc);
    acc = fmaf(x3, a3, acc);
  }
  for (; i < in; i += parts) acc = fmaf(x(t, g, i), ag[(uint64_t) i * rank + j], acc);
  part[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x < rank) {
    float s = 0.0f;
    for (uint32_t q = 0; q < parts; q++) s += part[q * rank + threadIdx.x];
    mid[((uint64_t) t * groups + g) * rank + threadIdx.x] = s;
  }
}

// decode split-parts: splits `parts` across workgroups (dim3(split, n, groups) -> 16/32/64 CUs for n=1/2/4, hitting L2
// for A); writes unreduced partials [t][g][p][j] into mid (stride kThreads), reduced in exact order by lowrank_add_split
template <class X>
__global__ void lowrank_mid_split_kernel(X x, const float* a, uint32_t in, uint32_t rank, uint32_t groups, uint32_t pb,
                                         float* mid) {
  const uint32_t t = blockIdx.y, g = blockIdx.z, parts = kThreads / rank;
  const uint32_t j = threadIdx.x % rank, p = blockIdx.x * pb + threadIdx.x / rank;
  const float* ag = a + (uint64_t) g * in * rank;
  float acc = 0.0f;
  uint32_t i = p;
  for (; i + 7 * parts < in; i += 8 * parts) {
    const float a0 = ag[(uint64_t) i * rank + j];
    const float a1 = ag[(uint64_t) (i + parts) * rank + j];
    const float a2 = ag[(uint64_t) (i + 2 * parts) * rank + j];
    const float a3 = ag[(uint64_t) (i + 3 * parts) * rank + j];
    const float a4 = ag[(uint64_t) (i + 4 * parts) * rank + j];
    const float a5 = ag[(uint64_t) (i + 5 * parts) * rank + j];
    const float a6 = ag[(uint64_t) (i + 6 * parts) * rank + j];
    const float a7 = ag[(uint64_t) (i + 7 * parts) * rank + j];
    const float x0 = x(t, g, i), x1 = x(t, g, i + parts), x2 = x(t, g, i + 2 * parts), x3 = x(t, g, i + 3 * parts);
    const float x4 = x(t, g, i + 4 * parts), x5 = x(t, g, i + 5 * parts), x6 = x(t, g, i + 6 * parts),
                x7 = x(t, g, i + 7 * parts);
    acc = fmaf(x0, a0, acc);
    acc = fmaf(x1, a1, acc);
    acc = fmaf(x2, a2, acc);
    acc = fmaf(x3, a3, acc);
    acc = fmaf(x4, a4, acc);
    acc = fmaf(x5, a5, acc);
    acc = fmaf(x6, a6, acc);
    acc = fmaf(x7, a7, acc);
  }
  for (; i < in; i += parts) acc = fmaf(x(t, g, i), ag[(uint64_t) i * rank + j], acc);
  mid[((uint64_t) t * groups + g) * kThreads + (uint64_t) p * rank + j] = acc;
}

// decode add + inline parts reduction: reduces mid[k][g][0..parts-1][j] in exact order into LDS, then reuses B across
// all n <= TN tokens
template <int TN, uint32_t B>
__global__ __launch_bounds__(B) void lowrank_add_split_kernel(const float* mid, const float* b, uint32_t rank,
                                                              uint32_t out, uint32_t groups, uint32_t n, float scale,
                                                              float* y, uint32_t ys) {
  __shared__ float m_sm[TN][RECUR_RANK_MAX];
  const uint32_t g = blockIdx.y, parts = kThreads / rank;
  const uint32_t total = n * rank;
  for (uint32_t idx = threadIdx.x; idx < total; idx += B) {
    const uint32_t k = idx / rank, j = idx % rank;
    const float* mp = mid + ((uint64_t) k * groups + g) * kThreads;
    float s = 0.0f;
    for (uint32_t q = 0; q < parts; q++) s += mp[(uint64_t) q * rank + j];
    m_sm[k][j] = s;
  }
  __syncthreads();
  const uint32_t o = blockIdx.x * B + threadIdx.x;
  if (o >= out) return;
  const float* bg = b + (uint64_t) g * rank * out;
  float acc[TN];
  #pragma unroll
  for (int k = 0; k < TN; k++) acc[k] = 0.0f;
  uint32_t j = 0;
  for (; j + 3 < rank; j += 4) {
    const float b0 = bg[(uint64_t) j * out + o];
    const float b1 = bg[(uint64_t) (j + 1) * out + o];
    const float b2 = bg[(uint64_t) (j + 2) * out + o];
    const float b3 = bg[(uint64_t) (j + 3) * out + o];
    #pragma unroll
    for (int k = 0; k < TN; k++) {
      if ((uint32_t) k < n) {
        acc[k] = fmaf(m_sm[k][j], b0, acc[k]);
        acc[k] = fmaf(m_sm[k][j + 1], b1, acc[k]);
        acc[k] = fmaf(m_sm[k][j + 2], b2, acc[k]);
        acc[k] = fmaf(m_sm[k][j + 3], b3, acc[k]);
      }
    }
  }
  for (; j < rank; j++) {
    const float bv = bg[(uint64_t) j * out + o];
    #pragma unroll
    for (int k = 0; k < TN; k++)
      if ((uint32_t) k < n) acc[k] = fmaf(m_sm[k][j], bv, acc[k]);
  }
  #pragma unroll
  for (int k = 0; k < TN; k++) {
    if ((uint32_t) k < n) {
      float* yo = y + (uint64_t) k * ys + (uint64_t) g * out + o;
      *yo = *yo + scale * acc[k];
    }
  }
}

// prefill token-tiled mid for RowsF32 rank == 16 (parts == 16): TN=8 tokens x KCHUNK=1024 cols (4 KB per row); waves
// load 256-byte (64-float) sub-chunks via float4 in rotated order (q + wr + blockIdx.x) & 15 to eliminate power-of-two
// stride DRAM/L2 channel camping (e.g. wo_b xs=8192 = 32 KB), then compute in exact sequential i order (0-ULP exact)
__global__ __launch_bounds__(kThreads) void lowrank_mid_f32_tiled8_kernel(RowsF32 x, const float* a, uint32_t in,
                                                                          uint32_t groups, uint32_t n, float* mid) {
  constexpr uint32_t kChunk = 1024u, kSub = 64u, kSubs = kChunk / kSub;  // 16 sub-chunks of 64 floats (256 B each)
  __shared__ union {
    float xs[8][kChunk + 4];
    float part[4][kThreads];
  } sm;
  const uint32_t t0 = blockIdx.x * 8u, g = blockIdx.y;
  const uint32_t j = threadIdx.x & 15u, p = threadIdx.x >> 4;
  const uint32_t wr = threadIdx.x >> 5, lane = threadIdx.x & 31u;  // wave wr (0..7) loads row wr
  const uint32_t rot = (wr + blockIdx.x) & (kSubs - 1u);
  const bool row_ok = t0 + wr < n;
  const float* row_x = row_ok ? x.x + (uint64_t) (t0 + wr) * x.xs + (uint64_t) g * x.in : nullptr;
  const bool vec_ok = row_ok && ((((uintptr_t) row_x) & 15u) == 0);
  const float* ag = a + (uint64_t) g * in * 16u;
  float acc[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) acc[k] = 0.0f;
  for (uint32_t i_base = 0; i_base < in; i_base += kChunk) {
    if (vec_ok && i_base + kChunk <= in) {
      // each wave loads 2 contiguous float4s per 64-float sub-chunk (lane 0..15 -> sub s0, lane 16..31 -> sub s1)
      const uint32_t half = lane >> 4, l16 = (lane & 15u) * 4u;
      #pragma unroll
      for (uint32_t q = 0; q < kSubs; q += 2u) {
        const uint32_t s = (q + half + rot) & (kSubs - 1u);
        const uint32_t col = s * kSub + l16;
        const float4 v = *reinterpret_cast<const float4*>(row_x + i_base + col);
        sm.xs[wr][col] = v.x, sm.xs[wr][col + 1u] = v.y, sm.xs[wr][col + 2u] = v.z, sm.xs[wr][col + 3u] = v.w;
      }
    } else if (row_ok) {
      for (uint32_t col = lane; col < kChunk; col += 32u)
        sm.xs[wr][col] = i_base + col < in ? row_x[i_base + col] : 0.0f;
    } else {
      for (uint32_t col = lane; col < kChunk; col += 32u) sm.xs[wr][col] = 0.0f;
    }
    __syncthreads();
    if (i_base + kChunk <= in) {
      #pragma unroll 4
      for (uint32_t u = 0; u < kChunk / 16u; u++) {
        const uint32_t col = u * 16u + p;
        const float av = ag[(uint64_t) (i_base + col) * 16u + j];
        #pragma unroll
        for (int k = 0; k < 8; k++) acc[k] = fmaf(sm.xs[k][col], av, acc[k]);
      }
    } else {
      for (uint32_t u = 0; u < kChunk / 16u; u++) {
        const uint32_t col = u * 16u + p, i = i_base + col;
        if (i < in) {
          const float av = ag[(uint64_t) i * 16u + j];
          #pragma unroll
          for (int k = 0; k < 8; k++) acc[k] = fmaf(sm.xs[k][col], av, acc[k]);
        }
      }
    }
    __syncthreads();
  }
  for (uint32_t kb = 0; kb < 8u; kb += 4u) {
    #pragma unroll
    for (uint32_t r = 0; r < 4u; r++) sm.part[r][threadIdx.x] = acc[kb + r];
    __syncthreads();
    if (threadIdx.x < 64u) {
      const uint32_t r = threadIdx.x >> 4, tj = threadIdx.x & 15u;
      if (t0 + kb + r < n) {
        float s = 0.0f;
        #pragma unroll
        for (uint32_t q = 0; q < 16u; q++) s += sm.part[r][q * 16u + tj];
        mid[((uint64_t) (t0 + kb + r) * groups + g) * 16u + tj] = s;
      }
    }
    __syncthreads();
  }
}

// cooperative tile load of 16 tokens x 64 columns into xs[16][65] for lowrank_mid_tiled16 (RowsX16)
__device__ __forceinline__ void load_tile16x64(const RowsX16& x, uint32_t t0, uint32_t n, uint32_t g, uint32_t i_base,
                                               uint32_t in, float xs[16][65]) {
  const uint32_t c_base = g * in + i_base;
  if ((c_base & (kTile - 1)) == 0 && i_base + 64 <= in) {
    // t0 is a multiple of 16 and c_base is a multiple of 16: 4 contiguous 16x16 x16 tiles (256 _Float16s each)
    const uint32_t k = threadIdx.x >> 4, col16 = threadIdx.x & 15;
    const bool t_ok = t0 + k < n;
    const uint64_t base = (uint64_t) (t0 / kTile) * kTile * x.xts + (uint64_t) (c_base / kTile) * 256u + threadIdx.x;
    #pragma unroll
    for (uint32_t q = 0; q < 4; q++)
      xs[k][q * 16 + col16] = t_ok ? (float) x.x[base + (uint64_t) q * 256u] : 0.0f;
    return;
  }
  const uint32_t r0 = threadIdx.x >> 6, col = threadIdx.x & 63;
  const uint32_t i = i_base + col;
  const bool in_ok = i < in;
  #pragma unroll
  for (uint32_t r = 0; r < 16; r += 4) {
    const uint32_t k = r + r0;
    xs[k][col] = (t0 + k < n && in_ok) ? x(t0 + k, g, i) : 0.0f;
  }
}

// prefill token-tiled mid for rank == 16 (parts == 16): 16 tokens share every A load and load x16/F32 coalesced into LDS
template <class X>
__global__ __launch_bounds__(kThreads) void lowrank_mid_tiled16_kernel(X x, const float* a, uint32_t in,
                                                                       uint32_t groups, uint32_t n, float* mid) {
  __shared__ union {
    float xs[16][65];
    float part[4][kThreads];
  } sm;
  const uint32_t t0 = blockIdx.x * 16u, g = blockIdx.y;
  const uint32_t j = threadIdx.x & 15u, p = threadIdx.x >> 4;
  const float* ag = a + (uint64_t) g * in * 16u;
  float acc[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) acc[k] = 0.0f;
  for (uint32_t i_base = 0; i_base < in; i_base += 64u) {
    load_tile16x64(x, t0, n, g, i_base, in, sm.xs);
    __syncthreads();
    if (i_base + 64u <= in) {
      #pragma unroll
      for (uint32_t u = 0; u < 4; u++) {
        const uint32_t col = u * 16u + p;
        const float av = ag[(uint64_t) (i_base + col) * 16u + j];
        #pragma unroll
        for (int k = 0; k < 16; k++) acc[k] = fmaf(sm.xs[k][col], av, acc[k]);
      }
    } else {
      for (uint32_t u = 0; u < 4; u++) {
        const uint32_t col = u * 16u + p, i = i_base + col;
        if (i < in) {
          const float av = ag[(uint64_t) i * 16u + j];
          #pragma unroll
          for (int k = 0; k < 16; k++) acc[k] = fmaf(sm.xs[k][col], av, acc[k]);
        }
      }
    }
    __syncthreads();
  }
  for (uint32_t kb = 0; kb < 16; kb += 4) {
    #pragma unroll
    for (uint32_t r = 0; r < 4; r++) sm.part[r][threadIdx.x] = acc[kb + r];
    __syncthreads();
    if (threadIdx.x < 64u) {
      const uint32_t r = threadIdx.x >> 4, tj = threadIdx.x & 15u;
      if (t0 + kb + r < n) {
        float s = 0.0f;
        #pragma unroll
        for (uint32_t q = 0; q < 16; q++) s += sm.part[r][q * 16u + tj];
        mid[((uint64_t) (t0 + kb + r) * groups + g) * 16u + tj] = s;
      }
    }
    __syncthreads();
  }
}

// token-tiled add for general n >= 2 (tight mid): TN tokens share every B load and broadcast mid via LDS
template <int TN>
__global__ __launch_bounds__(kThreads) void lowrank_add_tiled_kernel(const float* mid, const float* b, uint32_t rank,
                                                                     uint32_t out, uint32_t groups, uint32_t n,
                                                                     float scale, float* y, uint32_t ys) {
  __shared__ float m_sm[TN][RECUR_RANK_MAX];
  const uint32_t t0 = blockIdx.y * (uint32_t) TN, g = blockIdx.z;
  const uint32_t kn = n - t0 < (uint32_t) TN ? n - t0 : (uint32_t) TN;
  const uint32_t total = kn * rank;
  for (uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
    const uint32_t k = idx / rank, j = idx % rank;
    m_sm[k][j] = mid[((uint64_t) (t0 + k) * groups + g) * rank + j];
  }
  __syncthreads();
  const uint32_t bx = (blockIdx.x + blockIdx.y) % gridDim.x;
  const uint32_t o = bx * kThreads + threadIdx.x;
  if (o >= out) return;
  const float* bg = b + (uint64_t) g * rank * out;
  float acc[TN];
  #pragma unroll
  for (int k = 0; k < TN; k++) acc[k] = 0.0f;
  if (kn == (uint32_t) TN) {
    for (uint32_t j = 0; j < rank; j++) {
      const float bv = bg[(uint64_t) j * out + o];
      #pragma unroll
      for (int k = 0; k < TN; k++) acc[k] = fmaf(m_sm[k][j], bv, acc[k]);
    }
    #pragma unroll
    for (int k = 0; k < TN; k++) {
      float* yo = y + (uint64_t) (t0 + k) * ys + (uint64_t) g * out + o;
      *yo = *yo + scale * acc[k];
    }
  } else {
    for (uint32_t j = 0; j < rank; j++) {
      const float bv = bg[(uint64_t) j * out + o];
      for (uint32_t k = 0; k < kn; k++) acc[k] = fmaf(m_sm[k][j], bv, acc[k]);
    }
    for (uint32_t k = 0; k < kn; k++) {
      float* yo = y + (uint64_t) (t0 + k) * ys + (uint64_t) g * out + o;
      *yo = *yo + scale * acc[k];
    }
  }
}

// single-token add (tight mid, n == 1): broadcast mid via LDS
__global__ void lowrank_add_kernel(const float* mid, const float* b, uint32_t rank, uint32_t out, uint32_t groups,
                                   float scale, float* y, uint32_t ys) {
  __shared__ float m_sm[RECUR_RANK_MAX];
  const uint32_t t = blockIdx.y, g = blockIdx.z;
  const float* m = mid + ((uint64_t) t * groups + g) * rank;
  for (uint32_t j = threadIdx.x; j < rank; j += blockDim.x) m_sm[j] = m[j];
  __syncthreads();
  const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  const float* bg = b + (uint64_t) g * rank * out;
  float acc = 0.0f;
  for (uint32_t j = 0; j < rank; j++) acc = fmaf(m_sm[j], bg[(uint64_t) j * out + o], acc);
  float* yo = y + (uint64_t) t * ys + (uint64_t) g * out + o;
  *yo = *yo + scale * acc;
}

// a row's rms(anchor), rms(s), rms(s / rms(s)): the reference's _rms, sqrt(mean(x^2) + eps)
__global__ __launch_bounds__(kThreads) void entry_rms_kernel(const float* anchor, const float* s, uint32_t d,
                                                             float* scal) {
  __shared__ float lds[kThreads];
  const float *a = anchor + (uint64_t) blockIdx.x * d, *x = s + (uint64_t) blockIdx.x * d;
  float sa = 0.0f, ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) sa = fmaf(a[i], a[i], sa), ss = fmaf(x[i], x[i], ss);
  sa = block_sum<kThreads>(sa, lds), ss = block_sum<kThreads>(ss, lds);
  const float ra = sqrtf(sa / (float) d + RECUR_EPS), rs = sqrtf(ss / (float) d + RECUR_EPS);
  float sn = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float v = x[i] / rs;
    sn = fmaf(v, v, sn);
  }
  sn = block_sum<kThreads>(sn, lds);
  if (threadIdx.x == 0) {
    float* sc = scal + (uint64_t) blockIdx.x * kEntryScalars;
    sc[0] = ra, sc[1] = rs, sc[2] = sqrtf(sn / (float) d + RECUR_EPS), sc[3] = 0.0f;
  }
}

// entry mid for rank == 128 (parts == 2): splits j into BJ-wide tiles across workgroups and tiles TN rows in registers
// + LDS so entry.A (5.2 MB) and [s/rs, anchor/ra] are reused across TN rows and BJ columns (0-ULP exact with mid_of)
template <int TN, uint32_t BJ>
__global__ __launch_bounds__(BJ * 2) void entry_mid_tiled128_kernel(const float* s, const float* anchor,
                                                                    const float* scal, const float* a, uint32_t d,
                                                                    uint32_t rows, float* mid) {
  constexpr uint32_t kParts = 2u, kChunk = 32u, kB = BJ * kParts;
  __shared__ union {
    float xs[TN][kChunk + 1];
    float part[kParts][TN][BJ];
  } sm;
  const uint32_t j0 = blockIdx.x * BJ, r0 = blockIdx.y * (uint32_t) TN;
  const uint32_t j_loc = threadIdx.x % BJ, p = threadIdx.x / BJ, j = j0 + j_loc;
  const uint32_t in = 2u * d;
  float ra[TN], rs[TN], acc[TN];
  #pragma unroll
  for (int k = 0; k < TN; k++) {
    acc[k] = 0.0f;
    if (r0 + (uint32_t) k < rows) {
      const float* sc = scal + (uint64_t) (r0 + (uint32_t) k) * kEntryScalars;
      ra[k] = sc[0], rs[k] = sc[1];
    } else {
      ra[k] = 1.0f, rs[k] = 1.0f;
    }
  }
  for (uint32_t i_base = 0; i_base < in; i_base += kChunk) {
    const bool all_s = i_base + kChunk <= d, all_a = i_base >= d && i_base + kChunk <= in;
    for (uint32_t idx = threadIdx.x; idx < (uint32_t) TN * kChunk; idx += kB) {
      const uint32_t k = idx / kChunk, col = idx % kChunk, i = i_base + col;
      float v = 0.0f;
      if (r0 + k < rows) {
        if (all_s)
          v = s[(uint64_t) (r0 + k) * d + i] / rs[k];
        else if (all_a)
          v = anchor[(uint64_t) (r0 + k) * d + (i - d)] / ra[k];
        else if (i < d)
          v = s[(uint64_t) (r0 + k) * d + i] / rs[k];
        else if (i < in)
          v = anchor[(uint64_t) (r0 + k) * d + (i - d)] / ra[k];
      }
      sm.xs[k][col] = v;
    }
    __syncthreads();
    if (i_base + kChunk <= in) {
      #pragma unroll
      for (uint32_t u = 0; u < kChunk / kParts; u++) {
        const uint32_t col = u * kParts + p;
        const float av = a[(uint64_t) (i_base + col) * 128u + j];
        #pragma unroll
        for (int k = 0; k < TN; k++) acc[k] = fmaf(sm.xs[k][col], av, acc[k]);
      }
    } else {
      for (uint32_t u = 0; u < kChunk / kParts; u++) {
        const uint32_t col = u * kParts + p, i = i_base + col;
        if (i < in) {
          const float av = a[(uint64_t) i * 128u + j];
          #pragma unroll
          for (int k = 0; k < TN; k++) acc[k] = fmaf(sm.xs[k][col], av, acc[k]);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int k = 0; k < TN; k++) sm.part[p][k][j_loc] = acc[k];
  __syncthreads();
  if (p == 0) {
    #pragma unroll
    for (int k = 0; k < TN; k++)
      if (r0 + (uint32_t) k < rows)
        mid[(uint64_t) (r0 + (uint32_t) k) * 128u + j] = sm.part[0][k][j_loc] + sm.part[1][k][j_loc];
  }
}

// out = anchor + tanh(gs) (s_hat - anchor) + gm (mid b): tiled over TN tokens of stream h so b, tanhf(gs), gm load once
template <int TN>
__global__ __launch_bounds__(kThreads) void entry_out_tiled_kernel(const float* anchor, const float* s, const float* gs,
                                                                   const float* gm, const float* b, const float* scal,
                                                                   const float* mid, uint32_t hc, uint32_t d,
                                                                   uint32_t rank, uint32_t n, float* out) {
  __shared__ float m_sm[TN][RECUR_RANK_MAX];
  __shared__ float sc_sm[TN][kEntryScalars];
  const uint32_t t0 = blockIdx.y * (uint32_t) TN, h = blockIdx.z;
  const uint32_t kn = n - t0 < (uint32_t) TN ? n - t0 : (uint32_t) TN;
  const uint32_t m_tot = kn * rank;
  for (uint32_t idx = threadIdx.x; idx < m_tot; idx += kThreads) {
    const uint32_t k = idx / rank, j = idx % rank;
    m_sm[k][j] = mid[(uint64_t) ((t0 + k) * hc + h) * rank + j];
  }
  if (threadIdx.x < kn * kEntryScalars) {
    const uint32_t k = threadIdx.x / kEntryScalars, q = threadIdx.x % kEntryScalars;
    sc_sm[k][q] = scal[(uint64_t) ((t0 + k) * hc + h) * kEntryScalars + q];
  }
  __syncthreads();
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= d) return;
  float delta[TN];
  #pragma unroll
  for (int k = 0; k < TN; k++) delta[k] = 0.0f;
  if (kn == (uint32_t) TN) {
    for (uint32_t j = 0; j < rank; j++) {
      const float bv = b[(uint64_t) j * d + i];
      #pragma unroll
      for (int k = 0; k < TN; k++) delta[k] = fmaf(m_sm[k][j], bv, delta[k]);
    }
  } else {
    for (uint32_t j = 0; j < rank; j++) {
      const float bv = b[(uint64_t) j * d + i];
      for (uint32_t k = 0; k < kn; k++) delta[k] = fmaf(m_sm[k][j], bv, delta[k]);
    }
  }
  const uint64_t w = (uint64_t) h * d + i;
  const float tgs = tanhf(gs[w]), gmw = gm[w];
  for (uint32_t k = 0; k < kn; k++) {
    const uint64_t row = (uint64_t) (t0 + k) * hc + h;
    const uint64_t at = row * d + i;
    const float af = anchor[at], ns = s[at] / sc_sm[k][1], s_hat = ns * (sc_sm[k][0] / sc_sm[k][2]);
    out[at] = af + tgs * (s_hat - af) + gmw * delta[k];
  }
}

// pushed = fin + omega (fin - ref), out = pushed rms(fin) / rms(pushed): a block a row
__global__ __launch_bounds__(kThreads) void cd_kernel(const float* fin, const float* ref, float omega, uint32_t d,
                                                      float* out) {
  __shared__ float lds[kThreads];
  const uint64_t r0 = (uint64_t) blockIdx.x * d;
  float sf = 0.0f, sp = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float m = fin[r0 + i], p = m + omega * (m - ref[r0 + i]);
    sf = fmaf(m, m, sf), sp = fmaf(p, p, sp);
  }
  sf = block_sum<kThreads>(sf, lds), sp = block_sum<kThreads>(sp, lds);
  const float k = sqrtf(sf / (float) d + RECUR_EPS) / sqrtf(sp / (float) d + RECUR_EPS);
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float m = fin[r0 + i], p = m + omega * (m - ref[r0 + i]);
    out[r0 + i] = p * k;
  }
}

bool rank_ok(uint32_t r) { return r && r <= RECUR_RANK_MAX && !(r & (r - 1)); }

template <class X>
void launch_split_decode(X x, const RecurLoraDev* l, uint32_t n, float* mid, float* y, uint32_t ys, void* stream) {
  const uint32_t parts = kThreads / l->rank;
  // target >= 16 threads/block (64-byte coalesced lines of A for rank=16 -> 16*n*groups blocks across CUs)
  uint32_t pb = l->rank >= 16u ? 1u : 16u / l->rank;
  if (pb > parts) pb = parts;
  const uint32_t split = parts / pb, mb = pb * l->rank;
  lowrank_mid_split_kernel<X><<<dim3(split, n, l->groups), mb, 0, st(stream)>>>(x, l->a, l->in, l->rank, l->groups, pb,
                                                                                mid);
  const bool narrow_add = l->out < 8192u;
  const uint32_t ab = narrow_add ? 64u : kThreads;
  const dim3 ag((l->out + ab - 1u) / ab, l->groups);
  if (n == 1u) {
    if (narrow_add)
      lowrank_add_split_kernel<1, 64><<<ag, 64, 0, st(stream)>>>(mid, l->b, l->rank, l->out, l->groups, 1, l->scale, y,
                                                                 ys);
    else
      lowrank_add_split_kernel<1, kThreads><<<ag, kThreads, 0, st(stream)>>>(mid, l->b, l->rank, l->out, l->groups, 1,
                                                                             l->scale, y, ys);
  } else if (n == 2u) {
    if (narrow_add)
      lowrank_add_split_kernel<2, 64><<<ag, 64, 0, st(stream)>>>(mid, l->b, l->rank, l->out, l->groups, 2, l->scale, y,
                                                                 ys);
    else
      lowrank_add_split_kernel<2, kThreads><<<ag, kThreads, 0, st(stream)>>>(mid, l->b, l->rank, l->out, l->groups, 2,
                                                                             l->scale, y, ys);
  } else {
    if (narrow_add)
      lowrank_add_split_kernel<4, 64><<<ag, 64, 0, st(stream)>>>(mid, l->b, l->rank, l->out, l->groups, n, l->scale, y,
                                                                 ys);
    else
      lowrank_add_split_kernel<4, kThreads><<<ag, kThreads, 0, st(stream)>>>(mid, l->b, l->rank, l->out, l->groups, n,
                                                                             l->scale, y, ys);
  }
}

}  // namespace

extern "C" bool recur_lora_add_cap(const RecurLoraDev* l, const float* x, uint32_t xs, const void* x16, uint32_t n,
                                   float* mid, uint64_t mid_cap, float* y, uint32_t ys, void* stream) {
  if (!l || !l->a || !l->b || !rank_ok(l->rank) || !l->in || !l->out || !l->groups || !n || !mid || !y ||
      !std::isfinite(l->scale) || (!x == !x16) || n > 65535u || l->groups > 65535u)
    return false;
  const uint64_t xw = (uint64_t) l->groups * l->in, yw = (uint64_t) l->groups * l->out;
  const uint64_t need_mid = (uint64_t) n * l->groups * l->rank;
  if (xw > UINT32_MAX || yw > UINT32_MAX || (x && (uint64_t) xs < xw) || (uint64_t) ys < yw || mid_cap < need_mid)
    return false;
  const uint32_t xts = (uint32_t) xw;
  if (!x && (xts % kTile)) return false;

  const uint32_t parts = kThreads / l->rank;
  if (n <= 4u && parts >= 2u && mid_cap >= (uint64_t) n * l->groups * kThreads) {
    if (x)
      launch_split_decode(RowsF32{x, xs, l->in}, l, n, mid, y, ys, stream);
    else
      launch_split_decode(RowsX16{(const _Float16*) x16, xts, l->in}, l, n, mid, y, ys, stream);
    return ok();
  }

  if (n >= 8u && l->rank == 16u) {
    if (x)
      lowrank_mid_f32_tiled8_kernel<<<dim3((n + 7u) / 8u, l->groups), kThreads, 0, st(stream)>>>(
          RowsF32{x, xs, l->in}, l->a, l->in, l->groups, n, mid);
    else
      lowrank_mid_tiled16_kernel<<<dim3((n + 15u) / 16u, l->groups), kThreads, 0, st(stream)>>>(
          RowsX16{(const _Float16*) x16, xts, l->in}, l->a, l->in, l->groups, n, mid);
  } else {
    const dim3 rows(n, l->groups);
    if (x)
      lowrank_mid_kernel<<<rows, kThreads, 0, st(stream)>>>(RowsF32{x, xs, l->in}, l->a, l->in, l->rank, l->groups,
                                                            mid);
    else
      lowrank_mid_kernel<<<rows, kThreads, 0, st(stream)>>>(RowsX16{(const _Float16*) x16, xts, l->in}, l->a, l->in,
                                                            l->rank, l->groups, mid);
  }

  if (n >= 8u) {
    lowrank_add_tiled_kernel<8><<<dim3(grid(l->out), (n + 7u) / 8u, l->groups), kThreads, 0, st(stream)>>>(
        mid, l->b, l->rank, l->out, l->groups, n, l->scale, y, ys);
  } else if (n >= 2u) {
    lowrank_add_tiled_kernel<4><<<dim3(grid(l->out), (n + 3u) / 4u, l->groups), kThreads, 0, st(stream)>>>(
        mid, l->b, l->rank, l->out, l->groups, n, l->scale, y, ys);
  } else {
    const uint32_t ab = l->out < 8192u ? 64u : kThreads;
    lowrank_add_kernel<<<dim3((l->out + ab - 1u) / ab, n, l->groups), ab, 0, st(stream)>>>(
        mid, l->b, l->rank, l->out, l->groups, l->scale, y, ys);
  }
  return ok();
}

extern "C" bool recur_lora_add(const RecurLoraDev* l, const float* x, uint32_t xs, const void* x16, uint32_t n,
                               float* mid, float* y, uint32_t ys, void* stream) {
  if (!l) return false;
  return recur_lora_add_cap(l, x, xs, x16, n, mid, (uint64_t) n * l->groups * l->rank, y, ys, stream);
}

extern "C" uint64_t recur_entry_r5a_scratch(uint64_t rows, uint32_t rank) { return rows * (kEntryScalars + rank); }

extern "C" bool recur_entry_r5a(const float* anchor, const float* s, const float* gs, const float* gm, const float* a,
                                const float* b, uint32_t hc, uint32_t d, uint32_t rank, uint32_t n, float* scratch,
                                float* out, void* stream) {
  if (!anchor || !s || !gs || !gm || !a || !b || !hc || !d || !rank_ok(rank) || !n || !scratch || !out) return false;
  const uint64_t rows64 = (uint64_t) n * hc;
  if (rows64 > 65535u || d > UINT32_MAX / 2u) return false;
  const uint32_t rows = (uint32_t) rows64;
  float *scal = scratch, *mid = scratch + (uint64_t) rows * kEntryScalars;
  entry_rms_kernel<<<rows, kThreads, 0, st(stream)>>>(anchor, s, d, scal);
  if (rank == 128u) {
    if (rows <= 16u)
      entry_mid_tiled128_kernel<1, 16><<<dim3(8u, rows), 32, 0, st(stream)>>>(s, anchor, scal, a, d, rows, mid);
    else if (rows < 32u)
      entry_mid_tiled128_kernel<4, 16><<<dim3(8u, (rows + 3u) / 4u), 32, 0, st(stream)>>>(s, anchor, scal, a, d, rows,
                                                                                          mid);
    else
      entry_mid_tiled128_kernel<8, 32><<<dim3(4u, (rows + 7u) / 8u), 64, 0, st(stream)>>>(s, anchor, scal, a, d, rows,
                                                                                          mid);
  } else {
    lowrank_mid_kernel<<<dim3(rows, 1), kThreads, 0, st(stream)>>>(EntryPair{s, anchor, scal, d}, a, 2 * d, rank, 1,
                                                                   mid);
  }
  if (n >= 4u)
    entry_out_tiled_kernel<8><<<dim3(grid(d), (n + 7u) / 8u, hc), kThreads, 0, st(stream)>>>(
        anchor, s, gs, gm, b, scal, mid, hc, d, rank, n, out);
  else
    entry_out_tiled_kernel<1><<<dim3(grid(d), n, hc), kThreads, 0, st(stream)>>>(anchor, s, gs, gm, b, scal, mid, hc, d,
                                                                                 rank, n, out);
  return ok();
}

extern "C" bool recur_cd(const float* fin, const float* ref, float omega, uint64_t rows, uint32_t d, float* out,
                         void* stream) {
  if (!fin || !ref || !std::isfinite(omega) || !rows || !d || !out || rows > UINT32_MAX) return false;
  cd_kernel<<<(unsigned) rows, kThreads, 0, st(stream)>>>(fin, ref, omega, d, out);
  return ok();
}
