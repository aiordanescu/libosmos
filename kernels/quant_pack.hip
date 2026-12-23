// On-the-fly GPU dense weight quantizers (Q8_0, Q5_K, tiled Q5_KR) and activation calibration accumulators.
// Zero-spill design: every Q5_K block runs on 256 threads (8 warps x 32 lanes, 1 weight/thread), keeping the entire
// ggml make_qkx3_quants importance search in warp registers with zero local stack arrays (0 register spills on gfx1151
// and sm_120).
#include <cmath>
#include <cstdint>

#include "port.h"
#include "quant.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/quant.h"
}

namespace {

constexpr int kPackThreads = 256;
constexpr uint64_t kMaxGrid = 1ull << 16;

__device__ inline float warp_sum32(float v) {
  v += osmos_shfl_xor_f(v, 16);
  v += osmos_shfl_xor_f(v, 8);
  v += osmos_shfl_xor_f(v, 4);
  v += osmos_shfl_xor_f(v, 2);
  v += osmos_shfl_xor_f(v, 1);
  return v;
}

__device__ inline float warp_max32(float v) {
  v = fmaxf(v, osmos_shfl_xor_f(v, 16));
  v = fmaxf(v, osmos_shfl_xor_f(v, 8));
  v = fmaxf(v, osmos_shfl_xor_f(v, 4));
  v = fmaxf(v, osmos_shfl_xor_f(v, 2));
  v = fmaxf(v, osmos_shfl_xor_f(v, 1));
  return v;
}

__device__ inline float warp_min32(float v) {
  v = fminf(v, osmos_shfl_xor_f(v, 16));
  v = fminf(v, osmos_shfl_xor_f(v, 8));
  v = fminf(v, osmos_shfl_xor_f(v, 4));
  v = fminf(v, osmos_shfl_xor_f(v, 2));
  v = fminf(v, osmos_shfl_xor_f(v, 1));
  return v;
}

// Pure 32-bit IEEE-754 RTNE float32 -> float16 bit conversion (0-ULP identical to (_Float16)v, avoids ROCm 7.2 True16
// lo16/hi16 subregister packing bugs in LLVM codegen).
__device__ inline uint32_t f32_to_f16_bits(float v) {
  const uint32_t u = __builtin_bit_cast(uint32_t, v);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0xFFu) return sign | 0x7C00u | (mant ? 0x0200u : 0u);
  const int e = (int) exp - 127 + 15;
  if (e >= 31) return sign | 0x7C00u;
  if (e <= 0) {
    if (e < -10) return sign;
    const uint32_t m = mant | 0x800000u;
    const uint32_t shift = (uint32_t) (14 - e);
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t q = m >> shift;
    if (rem > half || (rem == half && (q & 1u))) q++;
    return sign | q;
  }
  const uint32_t round_bit = mant & 0x1FFFu;
  uint32_t res = ((uint32_t) e << 10) | (mant >> 13);
  if (round_bit > 0x1000u || (round_bit == 0x1000u && (res & 1u))) res++;
  return sign | res;
}

// Warp-parallel Q8_0 packer: 8 warps/block, 1 warp per 32-value Q8_0 block (matches ggml quantize_row_q8_0_ref).
template <quant::Type T>
__global__ void pack_q8_0_kernel(const uint8_t* __restrict__ src, uint32_t rows, uint32_t cols,
                                 uint8_t* __restrict__ dst) {
  using B = quant::Block<T>;
  constexpr int kPer = B::values / quant::kChunk;
  __shared__ float s_x[kPackThreads];
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t nb_q8 = cols / quant::kQ32;
  const uint64_t total_blocks = (uint64_t) rows * nb_q8;
  const uint64_t src_row_bytes = (uint64_t) (cols / B::values) * B::bytes;
  const uint64_t warps_per_grid = (uint64_t) gridDim.x * (kPackThreads / 32);

  for (uint64_t blk = (uint64_t) blockIdx.x * (kPackThreads / 32) + warp; blk < total_blocks; blk += warps_per_grid) {
    const uint32_t row = (uint32_t) (blk / nb_q8);
    const uint32_t b = (uint32_t) (blk % nb_q8);
    const uint8_t* srow = src + (uint64_t) row * src_row_bytes;
    if (lane < 4u) {
      const uint32_t c = b * 4u + lane;
      float v[quant::kChunk];
      quant::decode<T>(srow + (uint64_t) (c / kPer) * B::bytes, (int) (c % kPer), v);
      float* dst_s = s_x + warp * 32u + lane * 8u;
#pragma unroll
      for (int j = 0; j < quant::kChunk; j++) dst_s[j] = v[j];
    }
    osmos_wave_barrier();

    const float raw = s_x[warp * 32u + lane];
    const float ax = isfinite(raw) ? fabsf(raw) : 0.0f;
    const float amax = warp_max32(ax);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const float id = (d != 0.0f && isfinite(1.0f / d)) ? (1.0f / d) : 0.0f;
    const float s = raw * id;
    int q = isfinite(s) ? (int) roundf(s) : 0;
    q = q < -127 ? -127 : (q > 127 ? 127 : q);

    uint8_t* out = dst + blk * quant::Block<quant::kQ8_0>::bytes;
    if (lane == 0u) {
      const uint32_t db = f32_to_f16_bits(id != 0.0f ? d : 0.0f);
      out[0] = (uint8_t) (db & 0xFFu);
      out[1] = (uint8_t) ((db >> 8) & 0xFFu);
    }
    out[2 + lane] = (uint8_t) (int8_t) q;
    osmos_wave_barrier();
  }
}

// Exact ggml make_qp_quants(n=8, nmax=63) operating on __shared__ arrays (zero local stack arrays).
__device__ inline float make_qp_quants8(const float* x, uint8_t* L, const float* qw) {
  float xmax = 0.0f;
  for (int i = 0; i < 8; i++) xmax = fmaxf(xmax, x[i]);
  if (xmax < 1e-15f) {
    for (int i = 0; i < 8; i++) L[i] = 0u;
    return 0.0f;
  }
  float iscale = 63.0f / xmax;
  for (int i = 0; i < 8; i++) {
    int l = (int) rintf(iscale * x[i]);
    L[i] = (uint8_t) (l < 0 ? 0 : (l > 63 ? 63 : l));
  }
  float scale = 1.0f / iscale;
  float best_mse = 0.0f;
  for (int i = 0; i < 8; i++) {
    const float diff = x[i] - scale * (float) L[i];
    best_mse += qw[i] * diff * diff;
  }
  for (int is = -4; is <= 4; is++) {
    if (is == 0) continue;
    const float iscale_is = (0.1f * (float) is + 63.0f) / xmax;
    const float scale_is = 1.0f / iscale_is;
    float mse = 0.0f;
    for (int i = 0; i < 8; i++) {
      int l = (int) rintf(iscale_is * x[i]);
      l = l < 0 ? 0 : (l > 63 ? 63 : l);
      const float diff = x[i] - scale_is * (float) l;
      mse += qw[i] * diff * diff;
    }
    if (mse < best_mse) {
      best_mse = mse;
      iscale = iscale_is;
    }
  }
  float sumlx = 0.0f, suml2 = 0.0f;
  for (int i = 0; i < 8; i++) {
    int l = (int) rintf(iscale * x[i]);
    l = l < 0 ? 0 : (l > 63 ? 63 : l);
    L[i] = (uint8_t) l;
    const float w = qw[i];
    sumlx += w * x[i] * (float) l;
    suml2 += w * (float) l * (float) l;
  }
  for (int itry = 0; itry < 5; itry++) {
    int n_changed = 0;
    for (int i = 0; i < 8; i++) {
      const float w = qw[i];
      const float li = (float) L[i];
      const float slx = sumlx - w * x[i] * li;
      const float sl2 = suml2 - w * li * li;
      if (slx > 0.0f && sl2 > 0.0f) {
        int new_l = (int) rintf(x[i] * sl2 / slx);
        new_l = new_l < 0 ? 0 : (new_l > 63 ? 63 : new_l);
        if (new_l != (int) L[i]) {
          const float nslx = slx + w * x[i] * (float) new_l;
          const float nsl2 = sl2 + w * (float) new_l * (float) new_l;
          if (nslx * nslx * suml2 > sumlx * sumlx * nsl2) {
            L[i] = (uint8_t) new_l;
            sumlx = nslx;
            suml2 = nsl2;
            n_changed++;
          }
        }
      }
    }
    if (!n_changed) break;
  }
  return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

// Exact ggml Q5_K quantizer (optional per-column imatrix) writing either canonical Q5_K or tiled QUANT_Q5_KR.
template <quant::Type T, bool kRepack>
__global__ void pack_q5k_kernel(const uint8_t* __restrict__ src, uint32_t rows, uint32_t cols,
                                const float* __restrict__ imatrix, uint8_t* __restrict__ dst) {
  using B = quant::Block<T>;
  constexpr int kPer = B::values / quant::kChunk;
  __shared__ float s_x[256];
  __shared__ float s_scales[8], s_mins[8], s_sw[8], s_x2[8];
  __shared__ float s_d_blk, s_m_blk;
  __shared__ uint8_t s_ls[8], s_lm[8], s_L[256];

  const uint32_t tid = threadIdx.x;
  const uint32_t g = tid >> 5, lane = tid & 31u;
  const uint32_t nb = cols / quant::kQK;
  const uint64_t total_blocks = (uint64_t) rows * nb;
  const uint64_t src_row_bytes = (uint64_t) (cols / B::values) * B::bytes;

  for (uint64_t blk = blockIdx.x; blk < total_blocks; blk += gridDim.x) {
    const uint32_t row = (uint32_t) (blk / nb);
    const uint32_t b = (uint32_t) (blk % nb);
    const uint8_t* srow = src + (uint64_t) row * src_row_bytes;

    // 1. Decode 256 weights of block (row, b) via 32 threads x 8 values/chunk.
    if (tid < 32u) {
      const uint32_t c = b * 32u + tid;
      float v[quant::kChunk];
      quant::decode<T>(srow + (uint64_t) (c / kPer) * B::bytes, (int) (c % kPer), v);
#pragma unroll
      for (int j = 0; j < quant::kChunk; j++) s_x[tid * 8u + j] = isfinite(v[j]) ? v[j] : 0.0f;
    }
    __syncthreads();

    // 2. Compute block-level sigma2 and av_x deterministically.
    const float x = s_x[tid];
    const float wx2 = warp_sum32(x * x);
    if (lane == 0u) s_x2[g] = wx2;
    __syncthreads();

    float sum_x2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) sum_x2 += s_x2[i];
    const float sigma2 = 2.0f * sum_x2 / 256.0f;
    const float av_x = sqrtf(sigma2);

    // 3. Per-weight importance weight (ggml quantize_row_q5_K_impl: imatrix * sqrt(sigma2 + x^2) or av_x + |x|).
    const float w = imatrix ? imatrix[b * 256u + tid] * sqrtf(sigma2 + x * x) : (av_x + fabsf(x));
    const float sum_w = warp_sum32(w);
    if (lane == 0u) s_sw[g] = sum_w;

    // 4. Exact in-warp make_qkx3_quants(n=32, nmax=31, rmin=-0.9f, rdelta=0.05f, nstep=36, use_mad=false).
    float xmin = warp_min32(x);
    const float xmax = warp_max32(x);
    const float sum_x = warp_sum32(w * x);
    if (xmin > 0.0f) xmin = 0.0f;

    float scale = 0.0f;
    float cur_min = xmin;
    uint8_t best_L = 0u;

    if (xmax > xmin) {
      const float range = xmax - xmin;
      const float iscale0 = 31.0f / range;
      scale = 1.0f / iscale0;
      int l0 = (int) rintf(iscale0 * (x - xmin));
      best_L = (uint8_t) (l0 < 0 ? 0 : (l0 > 31 ? 31 : l0));
      const float diff0 = scale * (float) best_L + xmin - x;
      float best_mad = warp_sum32(w * diff0 * diff0);

      for (int is = 0; is <= 36; is++) {
        const float denom = xmax - cur_min;
        const float isc = denom > 0.0f ? (-0.9f + 0.05f * (float) is + 31.0f) / denom : 0.0f;
        const float v = isc * (x - cur_min);
        const int l = v > 0.0f ? (int) rintf(fminf(v, 31.0f)) : 0;
        const float fl = (float) l;
        const float wl = w * fl;
        const float sum_l = warp_sum32(wl);
        const float sum_l2 = warp_sum32(wl * fl);
        const float sum_xl = warp_sum32(wl * x);
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
          float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
          float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
          if (this_min > 0.0f) {
            this_min = 0.0f;
            this_scale = sum_xl / sum_l2;
          }
          const float d2 = this_scale * fl + this_min - x;
          const float mad = warp_sum32(w * d2 * d2);
          if (mad < best_mad) {
            best_L = (uint8_t) l;
            best_mad = mad;
            scale = this_scale;
            cur_min = this_min;
          }
        }
      }
    }
    if (lane == 0u) {
      s_scales[g] = scale;
      s_mins[g] = -cur_min;
    }
    s_L[tid] = best_L;
    __syncthreads();

    // 5. Quantize the 8 sub-block scales & mins to 6 bits in parallel on tid 0 and tid 1.
    if (tid == 0u) s_d_blk = make_qp_quants8(s_scales, s_ls, s_sw);
    if (tid == 1u) s_m_blk = make_qp_quants8(s_mins, s_lm, s_sw);
    __syncthreads();

    // 6. Final 5-bit quantization using the actual f16-rounded block scales (matching decoder exactly).
    const uint32_t d_bits = f32_to_f16_bits(fminf(fmaxf(s_d_blk, 0.0f), 65504.0f));
    const uint32_t m_bits = f32_to_f16_bits(fminf(fmaxf(s_m_blk, 0.0f), 65504.0f));
    const float df = quant::f16((uint16_t) d_bits);
    const float mf = quant::f16((uint16_t) m_bits);
    const uint8_t sc = s_ls[g] > 63u ? 63u : s_ls[g];
    const uint8_t mn = s_lm[g] > 63u ? 63u : s_lm[g];
    const float dg = df * (float) sc;
    if (dg != 0.0f) {
      const float dm = mf * (float) mn;
      int l = (int) rintf((x + dm) / dg);
      l = l < 0 ? 0 : (l > 31 ? 31 : l);
      s_L[tid] = (uint8_t) l;
    }
    __syncthreads();

    // 7. Pack directly into canonical Q5_K or tiled QUANT_Q5_KR (zero extra DRAM pass).
    if constexpr (!kRepack) {
      uint8_t* out = dst + blk * quant::Block<quant::kQ5_K>::bytes;
      if (tid == 0u) {
        out[0] = (uint8_t) (d_bits & 0xFFu);
        out[1] = (uint8_t) (d_bits >> 8);
        out[2] = (uint8_t) (m_bits & 0xFFu);
        out[3] = (uint8_t) (m_bits >> 8);
        uint8_t scb[12];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint8_t ls0 = s_ls[j] > 63u ? 63u : s_ls[j];
          const uint8_t lm0 = s_lm[j] > 63u ? 63u : s_lm[j];
          const uint8_t ls4 = s_ls[j + 4] > 63u ? 63u : s_ls[j + 4];
          const uint8_t lm4 = s_lm[j + 4] > 63u ? 63u : s_lm[j + 4];
          scb[j] = (uint8_t) ((ls0 & 0x3Fu) | ((ls4 >> 4) << 6));
          scb[j + 4] = (uint8_t) ((lm0 & 0x3Fu) | ((lm4 >> 4) << 6));
          scb[j + 8] = (uint8_t) ((ls4 & 0x0Fu) | ((lm4 & 0x0Fu) << 4));
        }
#pragma unroll
        for (int j = 0; j < 12; j++) out[4 + j] = scb[j];
      }
      if (tid < 32u) {
        uint8_t qh = 0u;
#pragma unroll
        for (int p = 0; p < 4; p++) {
          const uint8_t l1 = s_L[64 * p + tid];
          const uint8_t l2 = s_L[64 * p + 32 + tid];
          if (l1 > 15u) qh |= (uint8_t) (1u << (2 * p));
          if (l2 > 15u) qh |= (uint8_t) (1u << (2 * p + 1));
          out[48 + 32 * p + tid] = (uint8_t) ((l1 & 0x0Fu) | ((l2 & 0x0Fu) << 4));
        }
        out[16 + tid] = qh;
      }
    } else {
      const uint64_t tile = row / quant::kQ5rRows;
      const uint32_t r = row % quant::kQ5rRows;
      uint8_t* out = dst + (tile * nb + b) * quant::kQ5rTile;
      if (tid == 0u) {
        out[r * 4u + 0u] = (uint8_t) (d_bits & 0xFFu);
        out[r * 4u + 1u] = (uint8_t) (d_bits >> 8);
        out[r * 4u + 2u] = (uint8_t) (m_bits & 0xFFu);
        out[r * 4u + 3u] = (uint8_t) (m_bits >> 8);
      }
      if (tid < 8u) {
        uint8_t* seg = out + quant::kQ5rHead + tid * quant::kQ5rSeg;
        seg[quant::kQ5rSm + r * 2u] = s_ls[tid] > 63u ? 63u : s_ls[tid];
        seg[quant::kQ5rSm + r * 2u + 1u] = s_lm[tid] > 63u ? 63u : s_lm[tid];
      }
      if (tid < 16u) {
        const uint32_t sg = tid >> 1, half = tid & 1u;
        uint8_t* seg = out + quant::kQ5rHead + sg * quant::kQ5rSeg;
        uint64_t qs = 0ull;
        uint32_t qh = 0u;
#pragma unroll
        for (int v = 0; v < 16; v++) {
          const uint32_t l0 = (2u * (uint32_t) (v / 8) + half) * 8u;
          const uint32_t q = s_L[32u * sg + l0 + (uint32_t) (v % 8)];
          qs |= (uint64_t) (q & 0x0Fu) << (4 * v);
          qh |= (uint32_t) (q >> 4) << v;
        }
        const uint32_t slot = half * quant::kQ5rRows + r;
#pragma unroll
        for (int j = 0; j < 8; j++) seg[slot * 8u + j] = (uint8_t) (qs >> (8 * j));
        seg[quant::kQ5rQh + slot * 2u] = (uint8_t) (qh & 0xFFu);
        seg[quant::kQ5rQh + slot * 2u + 1u] = (uint8_t) (qh >> 8);
      }
    }
    __syncthreads();
  }
}

__global__ void calib_accum_f32_kernel(const float* __restrict__ x, uint32_t xs, uint32_t n, uint32_t cols,
                                       float* __restrict__ sum_x2) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float acc = sum_x2[c];
  for (uint32_t t = 0; t < n; t++) {
    const float v = x[(uint64_t) t * xs + c];
    const float v2 = v * v;
    if (isfinite(v2)) {
      const float next = acc + v2;
      acc = isfinite(next) ? next : 3.402823466e+38f;
    }
  }
  sum_x2[c] = acc;
}

__global__ void calib_accum_x16_kernel(const _Float16* __restrict__ x16, uint32_t n, uint32_t cols,
                                       float* __restrict__ sum_x2) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float acc = sum_x2[c];
  for (uint32_t t = 0; t < n; t++) {
    const float v = (float) x16[mm::x16_at(t, c, cols)];
    const float v2 = v * v;
    if (isfinite(v2)) {
      const float next = acc + v2;
      acc = isfinite(next) ? next : 3.402823466e+38f;
    }
  }
  sum_x2[c] = acc;
}

template <quant::Type T>
bool launch_pack_q8(const void* src, uint32_t rows, uint32_t cols, void* dst, hipStream_t s) {
  if (cols % quant::Block<T>::values || cols % quant::kQ32) return false;
  const uint64_t blocks_q8 = (uint64_t) rows * (cols / quant::kQ32);
  const uint64_t wpb = kPackThreads / 32;
  const uint64_t grid = (blocks_q8 + wpb - 1u) / wpb;
  pack_q8_0_kernel<T><<<(unsigned) (grid < kMaxGrid ? grid : kMaxGrid), kPackThreads, 0, s>>>(
      (const uint8_t*) src, rows, cols, (uint8_t*) dst);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, bool kRepack>
bool launch_pack_q5k(const void* src, uint32_t rows, uint32_t cols, const float* imatrix, void* dst, hipStream_t s) {
  if (cols % quant::Block<T>::values || cols % quant::kQK) return false;
  if (kRepack && (rows % quant::kQ5rRows)) return false;
  const uint64_t total = (uint64_t) rows * (cols / quant::kQK);
  pack_q5k_kernel<T, kRepack><<<(unsigned) (total < kMaxGrid ? total : kMaxGrid), kPackThreads, 0, s>>>(
      (const uint8_t*) src, rows, cols, imatrix, (uint8_t*) dst);
  return hipGetLastError() == hipSuccess;
}

#define PACK_SRC_TYPES(X) X(kF32) X(kBF16) X(kMXFP8) X(kFP8_128) X(kF8_E4M3) X(kQ8_0) X(kQ6_K)

}  // namespace

extern "C" bool quant_pack_q8_0(uint32_t src_type, const void* src, uint32_t rows, uint32_t cols, void* dst,
                                void* stream) {
  if (!src || !dst || src == dst || !rows || !cols || cols % quant::kQ32) return false;
  const hipStream_t s = (hipStream_t) stream;
  switch (src_type) {
#define CASE(T) case quant::T: return launch_pack_q8<quant::T>(src, rows, cols, dst, s);
    PACK_SRC_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool quant_pack_q5k(uint32_t src_type, const void* src, uint32_t rows, uint32_t cols, const float* imatrix,
                               void* dst, void* stream) {
  if (!src || !dst || src == dst || !rows || !cols || cols % quant::kQK) return false;
  const hipStream_t s = (hipStream_t) stream;
  switch (src_type) {
#define CASE(T) case quant::T: return launch_pack_q5k<quant::T, false>(src, rows, cols, imatrix, dst, s);
    PACK_SRC_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool quant_pack_q5kr(uint32_t src_type, const void* src, uint32_t rows, uint32_t cols, const float* imatrix,
                                void* dst, void* stream) {
  if (!src || !dst || src == dst || !rows || rows % quant::kQ5rRows || !cols || cols % quant::kQK) return false;
  const hipStream_t s = (hipStream_t) stream;
  switch (src_type) {
#define CASE(T) case quant::T: return launch_pack_q5k<quant::T, true>(src, rows, cols, imatrix, dst, s);
    PACK_SRC_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool quant_calib_accum_f32(const float* x, uint32_t xs, uint32_t n, uint32_t cols, float* sum_x2,
                                      void* stream) {
  if (!x || !sum_x2 || !n || !cols || (n > 1u && xs < cols)) return false;
  const uint32_t blocks = (cols + kPackThreads - 1u) / kPackThreads;
  calib_accum_f32_kernel<<<blocks, kPackThreads, 0, (hipStream_t) stream>>>(x, xs, n, cols, sum_x2);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool quant_calib_accum_x16(const void* x16, uint32_t n, uint32_t cols, float* sum_x2, void* stream) {
  if (!x16 || !sum_x2 || !n || !cols || cols % mm::kTile) return false;
  const uint32_t blocks = (cols + kPackThreads - 1u) / kPackThreads;
  calib_accum_x16_kernel<<<blocks, kPackThreads, 0, (hipStream_t) stream>>>((const _Float16*) x16, n, cols, sum_x2);
  return hipGetLastError() == hipSuccess;
}
