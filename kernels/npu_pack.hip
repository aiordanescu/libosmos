// the NPU's routed-expert kernel's input and output on the GPU's side (include/osmos/gpu/npu_pack.h)
#include <cstdint>

#include <hip/hip_runtime.h>

#include "launch.h"
#include "mm.h"

extern "C" {
#include "osmos/gpu/npu_pack.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kPiece = 64 * 128 * 9 / 8; // a 64 x 128 piece's bytes

// x's value (row, column): f32 rows, or mm's tiled f16 activations (mm::x16_at - the experts' x16, as WMMA reads it)
__device__ inline float at(const float* x, int32_t row, uint32_t c, uint32_t K) { return x[(uint64_t) row * K + c]; }
__device__ inline float at(const _Float16* x, int32_t row, uint32_t c, uint32_t K) {
  return (float) x[mm::x16_at((uint32_t) row, c, K)];
}

// a thread a block of 8 values: part p, token row m, block kb along K. rows[p * NPU_TOKENS + m] the part's token m's
// row of x (-1 a zero row); halves: the pieces [K half][token half] (Qwen's down: K no whole 256), else
// [K-step][token half][K half]
template <typename T>
__global__ void pack_kernel(const T* x, uint32_t K, const int32_t* rows, uint32_t parts, bool halves, uint8_t* dst) {
  const uint32_t nb = K / 8;
  const uint64_t id = blockIdx.x * (uint64_t) kThreads + threadIdx.x;
  if (id >= (uint64_t) parts * NPU_TOKENS * nb) return;
  const uint32_t kb = (uint32_t) (id % nb), m = (uint32_t) (id / nb % NPU_TOKENS), p = (uint32_t) (id / nb / NPU_TOKENS);
  const int32_t row = rows[p * NPU_TOKENS + m];
  float v[8];
  uint32_t e = 0;
  for (int j = 0; j < 8; j++) {
    v[j] = row < 0 ? 0.0f : at(x, row, kb * 8 + j, K);
    const uint32_t ej = (__float_as_uint(v[j]) >> 23) & 0xFF;
    e = ej > e ? ej : e;
  }
  // mantissa m_j = rint(v_j / 2^(e - 133)); a carry past 127 raises e (the block requantized)
  int32_t q[8];
  for (int pass = 0; pass < 2; pass++) {
    bool carry = false;
    for (int j = 0; j < 8; j++) {
      q[j] = (int32_t) rintf(ldexpf(v[j], 133 - (int) e));
      carry |= q[j] > 127;
    }
    if (!carry || e >= 255u) break;
    e++;
  }
  const uint32_t s = kb / 32, kq = kb % 32 / 16, sx = kb % 16, h = m / 64, sy = m % 64 / 8, i = m % 8;
  const uint32_t piece = halves ? (kb / 16) * 2 + h : (s * 2 + h) * 2 + kq;
  uint8_t* o = dst + (uint64_t) p * NPU_TOKENS * K * 9 / 8 + piece * (uint64_t) kPiece + ((sy * 16 + sx) * 8 + i) * 9;
  o[0] = (uint8_t) e;
  for (int j = 0; j < 8; j++) o[1 + j] = (uint8_t) (int8_t) (q[j] < -128 ? -128 : q[j] > 127 ? 127 : q[j]);
}

// Qwen's parts: the first `want` entries of the 128-token run (its tables' last: [first, first + count)) that are
// whole (cnt 128), in table order - one thread scans, the block fills; each taken entry's count zeroed (mm_group then
// skips it), its weights and offsets written to the host's sel, its tokens' rows (gidx) and its slots for the down
__global__ void select_kernel(int32_t* cnt, uint32_t first, uint32_t count, uint32_t want, const void* const* ptr,
                              uint32_t entries, const uint32_t* xg, const uint32_t* yg, const uint32_t* xd,
                              const uint32_t* yd, const int32_t* gidx, uint32_t D, uint32_t ff, NpuPart* sel,
                              uint32_t* n_sel, int32_t* tok, int32_t* slot) {
  __shared__ uint32_t take[NPU_SELECT_MAX], n;
  if (threadIdx.x == 0) {
    n = 0;
    for (uint32_t e = first; e < first + count && n < want && n < NPU_SELECT_MAX; e++)
      if (cnt[e] == (int32_t) NPU_TOKENS) take[n++] = e;
    *n_sel = n;
  }
  __syncthreads();
  for (uint32_t p = 0; p < n; p++) {
    const uint32_t e = take[p], s0 = xg[e] / D, d0 = xd[e] / ff;
    for (uint32_t t = threadIdx.x; t < NPU_TOKENS; t += blockDim.x)
      tok[p * NPU_TOKENS + t] = gidx[s0 + t], slot[p * NPU_TOKENS + t] = (int32_t) (d0 + t);
    if (threadIdx.x == 0)
      sel[p] = NpuPart{ptr[e], ptr[entries + e], ptr[2 * entries + e], yg[e], yd[e], NPU_TOKENS};
  }
  // the parts past those taken, to `want`: zero rows (-1) - packed with the rest, the count n_sel's to the host
  for (uint32_t i = n * NPU_TOKENS + threadIdx.x; i < want * NPU_TOKENS; i += blockDim.x) tok[i] = slot[i] = -1;
  __syncthreads();
  if (threadIdx.x == 0)
    for (uint32_t p = 0; p < n; p++) cnt[take[p]] = 0;
}

__device__ inline bool owns_expert_dev(uint32_t e, uint32_t n_exp, uint32_t k) {
  if (!k || e >= n_exp) return false;
  if (k >= n_exp) return true;
  return ((uint64_t) (e + 1) * k) / n_exp > ((uint64_t) e * k) / n_exp;
}

__device__ inline uint32_t expert_of_row(const int32_t* off, uint32_t n_exp, uint32_t row) {
  uint32_t lo = 0, hi = n_exp;
  while (lo + 1 < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if ((uint32_t) off[mid] <= row) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Static expert-ID selection over ALL entries [0, entries) of Qwen's expert tables (all 4 runs: 1..128 tokens).
// Pure function of (expert_id, n_exp, k) — 100% split-invariant and batch-invariant!
__global__ void select_static_kernel(int32_t* cnt, uint32_t entries, const int32_t* off, uint32_t n_exp, uint32_t k,
                                     uint32_t pad_parts, uint32_t cap, const void* const* ptr, const uint32_t* xg,
                                     const uint32_t* yg, const uint32_t* xd, const uint32_t* yd, const int32_t* gidx,
                                     uint32_t D, uint32_t ff, NpuPart* sel, uint32_t* n_sel, int32_t* tok,
                                     int32_t* slot) {
  __shared__ uint32_t take[NPU_SELECT_MAX], n;
  if (threadIdx.x == 0) {
    uint32_t got = 0;
    for (uint32_t en = 0; en < entries; en++) {
      const int32_t m = cnt[en];
      if (m <= 0) continue;
      const uint32_t row = yg[en] / ff;
      const uint32_t ex = expert_of_row(off, n_exp, row);
      if (owns_expert_dev(ex, n_exp, k)) {
        if (got < cap && got < NPU_SELECT_MAX) take[got] = en;
        got++;
      }
    }
    n = got < cap && got < NPU_SELECT_MAX ? got : (cap < NPU_SELECT_MAX ? cap : NPU_SELECT_MAX);
    *n_sel = got;
  }
  __syncthreads();
  for (uint32_t p = 0; p < n; p++) {
    const uint32_t en = take[p], m = (uint32_t) cnt[en], s0 = xg[en] / D, d0 = xd[en] / ff;
    for (uint32_t t = threadIdx.x; t < NPU_TOKENS; t += blockDim.x) {
      tok[p * NPU_TOKENS + t] = t < m ? gidx[s0 + t] : -1;
      slot[p * NPU_TOKENS + t] = t < m ? (int32_t) (d0 + t) : -1;
    }
    if (threadIdx.x == 0)
      sel[p] = NpuPart{ptr[en], ptr[entries + en], ptr[2 * entries + en], yg[en], yd[en], m};
  }
  const uint32_t fill_to = pad_parts > n ? (pad_parts < cap ? pad_parts : cap) : n;
  for (uint32_t i = n * NPU_TOKENS + threadIdx.x; i < fill_to * NPU_TOKENS; i += blockDim.x) tok[i] = slot[i] = -1;
  __syncthreads();
  if (threadIdx.x == 0)
    for (uint32_t p = 0; p < n; p++) cnt[take[p]] = 0;
}

// Copy ONLY the `rows` valid rows of each partial (< NPU_TOKENS) NPU part from its tail staging slot into ga/upr/ye.
// 1 block per copy, vectorized float4 when cols % 4 == 0.
__global__ void copy_tail_kernel(const NpuTailCopy* copies, uint32_t cols) {
  const NpuTailCopy cp = copies[blockIdx.x];
  const uint64_t total = (uint64_t) cp.rows * cols;
  if (cols % 4 == 0) {
    const uint64_t n4 = total / 4;
    const float4* s0 = (const float4*) cp.src0;
    float4* d0 = (float4*) cp.dst0;
    const float4* s1 = (const float4*) cp.src1;
    float4* d1 = (float4*) cp.dst1;
    for (uint64_t i = threadIdx.x; i < n4; i += blockDim.x) {
      d0[i] = s0[i];
      if (d1) d1[i] = s1[i];
    }
  } else {
    for (uint64_t i = threadIdx.x; i < total; i += blockDim.x) {
      cp.dst0[i] = cp.src0[i];
      if (cp.dst1) cp.dst1[i] = cp.src1[i];
    }
  }
}

// Dense Q8_0 NPU input pack: n contiguous rows -> ceil(n / 256) slices of 256 x K bfp16ebs8
// Layout per 256-row slice: [K/128 steps][256/m_tile chunks][m_tile/8 z][16 i][8 rows][9 bytes]
__global__ void pack_dense_kernel(const float* __restrict__ x, uint32_t n, uint32_t K, uint32_t m_tile,
                                  uint8_t* __restrict__ dst) {
  const uint32_t nb = K / 8;
  const uint32_t m_pad = ((n + 255u) / 256u) * 256u;
  const uint64_t id = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (id >= (uint64_t) m_pad * nb) return;
  const uint32_t kb = (uint32_t) (id % nb), m = (uint32_t) (id / nb);
  float v[8];
  uint32_t e = 0;
  for (int j = 0; j < 8; j++) {
    v[j] = m < n ? x[(uint64_t) m * K + kb * 8 + j] : 0.0f;
    const uint32_t ej = (__float_as_uint(v[j]) >> 23) & 0xFFu;
    e = ej > e ? ej : e;
  }
  int32_t q[8];
  for (int pass = 0; pass < 2; pass++) {
    bool carry = false;
    for (int j = 0; j < 8; j++) {
      q[j] = (int32_t) rintf(ldexpf(v[j], 133 - (int) e));
      carry |= q[j] > 127;
    }
    if (!carry || e >= 255u) break;
    e++;
  }
  const uint32_t slice = m / 256u, mr = m % 256u;
  const uint32_t ch = mr / m_tile, mc = mr % m_tile;
  const uint32_t z = mc / 8u, r = mc % 8u;
  const uint32_t step = kb / 16u, i = kb % 16u;
  const uint32_t halves = 256u / m_tile;
  const uint64_t slice_bytes = (uint64_t) 256u * K * 9u / 8u;
  const uint64_t piece_bytes = (uint64_t) m_tile * 128u * 9u / 8u;
  const uint64_t piece = (uint64_t) step * halves + ch;
  uint8_t* o = dst + (uint64_t) slice * slice_bytes + piece * piece_bytes + ((z * 16u + i) * 8u + r) * 9u;
  o[0] = (uint8_t) e;
  for (int j = 0; j < 8; j++) o[1 + j] = (uint8_t) (int8_t) (q[j] < -128 ? -128 : q[j] > 127 ? 127 : q[j]);
}

}  // namespace

extern "C" bool npu_pack_a(const float* x, uint32_t K, const int32_t* tok, uint32_t parts, uint8_t* dst, void* stream) {
  if (!parts || !K || K % 256) return false;
  pack_kernel<float><<<grid((uint64_t) parts * NPU_TOKENS * (K / 8)), kThreads, 0, st(stream)>>>(x, K, tok, parts, false, dst);
  return ok();
}

extern "C" bool npu_pack_a_x16(const void* x16, uint32_t K, const int32_t* rows, uint32_t parts, bool halves,
                               uint8_t* dst, void* stream) {
  if (!parts || !K || K % (halves ? 128 : 256)) return false;
  pack_kernel<_Float16><<<grid((uint64_t) parts * NPU_TOKENS * (K / 8)), kThreads, 0, st(stream)>>>(
      (const _Float16*) x16, K, rows, parts, halves, dst);
  return ok();
}

extern "C" bool npu_select_q4x(int32_t* cnt, uint32_t first, uint32_t count, uint32_t want, const void* const* ptr,
                               uint32_t entries, const uint32_t* xg, const uint32_t* yg, const uint32_t* xd,
                               const uint32_t* yd, const int32_t* gidx, uint32_t D, uint32_t ff, NpuPart* sel,
                               uint32_t* n_sel, int32_t* tok, int32_t* slot, void* stream) {
  if (want > NPU_SELECT_MAX || !D || !ff) return false;
  select_kernel<<<1, kThreads, 0, st(stream)>>>(cnt, first, count, want, ptr, entries, xg, yg, xd, yd, gidx, D, ff, sel,
                                                n_sel, tok, slot);
  return ok();
}

extern "C" bool npu_select_q4x_static(int32_t* cnt, uint32_t entries, const int32_t* off, uint32_t n_exp, uint32_t k,
                                      uint32_t pad_parts, uint32_t cap, const void* const* ptr, const uint32_t* xg,
                                      const uint32_t* yg, const uint32_t* xd, const uint32_t* yd, const int32_t* gidx,
                                      uint32_t D, uint32_t ff, NpuPart* sel, uint32_t* n_sel, int32_t* tok,
                                      int32_t* slot, void* stream) {
  if (!entries || !off || !n_exp || !cap || cap > NPU_SELECT_MAX || !D || !ff) return false;
  select_static_kernel<<<1, kThreads, 0, st(stream)>>>(cnt, entries, off, n_exp, k, pad_parts, cap, ptr, xg, yg, xd, yd,
                                                       gidx, D, ff, sel, n_sel, tok, slot);
  return ok();
}

extern "C" bool npu_copy_tail(const NpuTailCopy* copies, uint32_t n_copies, uint32_t cols, void* stream) {
  if (!n_copies) return true;
  if (!copies || !cols) return false;
  copy_tail_kernel<<<n_copies, kThreads, 0, st(stream)>>>(copies, cols);
  return ok();
}

extern "C" bool npu_pack_a_dense(const float* x, uint32_t n, uint32_t K, uint32_t m_tile, uint8_t* dst, void* stream) {
  if (!x || !dst || !n || !K || K % 128u || !m_tile || m_tile % 8u || 256u % m_tile) return false;
  const uint32_t m_pad = ((n + 255u) / 256u) * 256u;
  pack_dense_kernel<<<grid((uint64_t) m_pad * (K / 8u)), kThreads, 0, st(stream)>>>(x, n, K, m_tile, dst);
  return ok();
}
