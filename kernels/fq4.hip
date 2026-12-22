// Uniform gs=256 fractional INT4 (FQ4) repack, native W4A8 (v_wmma_i32_16x16x16_iu8 + sudot4), and Muse-Glimmer
// QK-norm/RoPE/KV/softcap kernels (osmos/gpu/fq4.h).
#pragma clang fp contract(off)
#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <cstdint>
#if defined(__CUDACC__)
#include <mutex>
#endif

#include "block.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/fq4.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kTile = FQ4_TILE_ROWS;
constexpr uint32_t kGroup = FQ4_GROUP;
constexpr uint32_t kTileBytes = FQ4_TILE_BYTES;
constexpr uint32_t kHead = Q4X_QK_HEAD_NARROW;
constexpr uint32_t kHalf = kHead / 2;

static_assert(kTile == 16 && kGroup == 256 && kTileBytes == 2176u, "FQ4 tile geometry");

// --- Q4_K uniform-subblock check & K-slice-major FQ4 repack ---

__device__ inline void q4k_unpack_sm(const uint8_t* sc, int g, int& s, int& m) {
  if (g < 4) {
    s = sc[g] & 63;
    m = sc[g + 4] & 63;
  } else {
    s = (sc[g + 4] & 15) | ((sc[g - 4] >> 2) & 0x30);
    m = (sc[g + 4] >> 4) | ((sc[g] >> 2) & 0x30);
  }
}

__global__ __launch_bounds__(kThreads) void check_q4k_kernel(const uint8_t* __restrict__ src, uint64_t nblk,
                                                             int32_t* __restrict__ uniform_out) {
  const uint64_t b = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (b >= nblk) return;
  const uint8_t* sc = src + b * QTYPE_Q4_K_BYTES + 4;
  int s0, m0;
  q4k_unpack_sm(sc, 0, s0, m0);
  for (int g = 1; g < 8; g++) {
    int sg, mg;
    q4k_unpack_sm(sc, g, sg, mg);
    if (sg != s0 || mg != m0) {
      atomicAnd(uniform_out, 0);
      return;
    }
  }
}

// 1 block (16 lanes x 16 threads = 256 threads) per (row_tile, col_block):
// lane_r = tid & 15 (row in 0..15), ks = tid >> 4 (K-slice 0..15, cols ks*16 .. ks*16+15).
// Packs row r's 16 nibbles into uint2(w0, w1):
//   w0 low nibbles = q[0..3], w0 high nibbles = q[4..7],
//   w1 low nibbles = q[8..11], w1 high nibbles = q[12..15].
__global__ __launch_bounds__(256) void repack_q4k_kernel(const uint8_t* __restrict__ src, uint32_t nb,
                                                         uint8_t* __restrict__ dst) {
  const uint32_t r_tile = blockIdx.x, b = blockIdx.y;
  const uint32_t r = threadIdx.x & 15u, ks = threadIdx.x >> 4;
  const uint64_t row = (uint64_t) r_tile * kTile + r;
  const uint8_t* sb = src + (row * nb + b) * QTYPE_Q4_K_BYTES;
  uint8_t* tb = dst + ((uint64_t) r_tile * nb + b) * kTileBytes;

  // Extract 16 nibbles for cols [ks*16, ks*16 + 15] from Q4_K block layout
  const uint32_t g = ks >> 1;      // sub-block 0..7 (each 32 vals)
  const uint32_t sub = ks & 1u;    // 0: vals 0..15, 1: vals 16..31
  const uint8_t* qs = sb + 16 + (g >> 1) * 32 + sub * 16;
  const uint32_t shift = (g & 1u) * 4u;
  uint8_t q[16];
#pragma unroll
  for (int i = 0; i < 16; i++) q[i] = (qs[i] >> shift) & 0x0Fu;

  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    w0 |= (uint32_t) (q[i] | (q[4 + i] << 4)) << (8 * i);
    w1 |= (uint32_t) (q[8 + i] | (q[12 + i] << 4)) << (8 * i);
  }
  *(uint2*) (tb + g * 256u + r * 16u + sub * 8u) = make_uint2(w0, w1);

  if (ks == 0u) {
    const uint32_t dd = *(const uint32_t*) sb;
    int s0, m0;
    q4k_unpack_sm(sb + 4, 0, s0, m0);
    const float d = quant::mul(quant::f16(dd & 0xFFFFu), (float) s0);
    const float dm = quant::mul(quant::f16(dd >> 16), (float) m0);
    const uint32_t hf = r & 1u, j = r >> 1;
    *(float*) (tb + 2048u + (hf * 8u + j) * 4u) = d;
    *(float*) (tb + 2112u + (hf * 8u + j) * 4u) = dm;
  }
}

// --- Activation quantization (per-32-element wave symmetric int8 + exact per-256 F32 group sum) ---

constexpr uint32_t kActGroup = FQ4_ACT_GROUP;  // 32 (8 sub-groups per 256-col block)
constexpr uint32_t kSubPerBlk = kGroup / kActGroup;  // 8

__device__ inline float wave_max32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
  return v;
}

__device__ inline float wave_sum32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor(v, o, 32));
  return v;
}

__device__ inline void quant_wave_i8(float v, float& sx_out, int8_t& q_out) {
  if (__ballot(isnan(v)) != 0u) {
    sx_out = __builtin_nanf("");
    q_out = 0;
    return;
  }
  const float amax = wave_max32(fabsf(v));
  float sx = amax > 0.0f ? amax / 127.0f : 0.0f;
  const float inv_raw = amax > 0.0f ? 127.0f / amax : 0.0f;
  const bool sub_ovf = !isfinite(inv_raw);
  if (sub_ovf) sx = 0.0f;
  const float inv = sub_ovf ? 0.0f : inv_raw;
  int qi = inv > 0.0f ? (isfinite(v) ? (int) rintf(v * inv) : (v > 0.0f ? 127 : -127)) : 0;
  if (qi > 127) qi = 127;
  if (qi < -127) qi = -127;
  sx_out = sx;
  q_out = (int8_t) qi;
}

__device__ inline void quant_group256_gs32(float v, uint32_t tid, float* lds_sum, int8_t* q_out, float* sx_out8,
                                           float* xsum_out) {
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  float sx;
  int8_t qi;
  quant_wave_i8(v, sx, qi);
  q_out[tid] = qi;
  const float wsum = wave_sum32(v);
  if (lane == 0u) {
    sx_out8[wave] = sx;
    lds_sum[wave] = wsum;
  }
  __syncthreads();
  if (tid == 0u) {
    float s = lds_sum[0];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, lds_sum[w]);
    *xsum_out = s;
  }
}

__global__ __launch_bounds__(256) void quant_x_kernel(const float* __restrict__ x, uint32_t xs, uint32_t nb,
                                                      int8_t* __restrict__ q, float* __restrict__ sx,
                                                      float* __restrict__ xsum) {
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const float v = x[(uint64_t) t * xs + (uint64_t) b * kGroup + tid];
  quant_group256_gs32(v, tid, lds_sum, q + (uint64_t) t * cols + (uint64_t) b * kGroup,
                      sx + (uint64_t) t * ns + (uint64_t) b * kSubPerBlk, xsum + (uint64_t) t * nb + b);
}

// Fused RMSNorm (optional w) -> optional F32 y + optional Fq4Act (1 block of 256 threads per row, cols <= 7168).
// Uses bank-conflict-free sh_v[kMaxRegs][256] (28 KB LDS) so every nb <= 28 runs with STACK:0 (zero local spills).
constexpr uint32_t kMaxRegs = 28;
static_assert(kMaxRegs * 256u == OPS_RMS_ADD_MAX_DIM, "fq4_rms max width matches OPS_RMS_ADD_MAX_DIM");
static_assert(kMaxRegs * kSubPerBlk <= 256u, "lds_sum holds all sub-group wave sums in one barrier");

__device__ inline void quant_val_to_act(float v, uint32_t b, uint32_t tid, uint32_t wave, uint32_t lane, int8_t* qr,
                                        float* sr, float* lds_sum) {
  float sx;
  int8_t qi;
  quant_wave_i8(v, sx, qi);
  qr[(uint64_t) b * kGroup + tid] = qi;
  const float wsum = wave_sum32(v);
  if (lane == 0u) {
    sr[(uint64_t) b * kSubPerBlk + wave] = sx;
    lds_sum[b * kSubPerBlk + wave] = wsum;
  }
}

__device__ inline void finish_xsum(uint32_t nb, uint32_t tid, float* xr, const float* lds_sum) {
  __syncthreads();
  if (tid < nb) {
    float s = lds_sum[tid * kSubPerBlk];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, lds_sum[tid * kSubPerBlk + w]);
    xr[tid] = s;
  }
}

#if defined(__CUDACC__)
// CUDA 1024-thread (4x256 parallel-load, zero-spill, 0-ULP bit-exact to 256-thread block_sum) RMSNorm + quant.
// Issues all nb<=28 global loads across 32 warps in one burst instead of serializing 26 DRAM latencies in 1 CTA.
__global__ __launch_bounds__(1024, 1) void rms_quant_kernel(const float* __restrict__ x, uint32_t xs,
                                                            const float* __restrict__ w, float eps, uint32_t nb,
                                                            float* __restrict__ y, uint32_t ys, int8_t* __restrict__ aq,
                                                            float* __restrict__ asx, float* __restrict__ axsum) {
  constexpr uint32_t kPerT = (kMaxRegs + 3u) / 4u;
  __shared__ float sh_sq[kMaxRegs][256];
  __shared__ float lds[256];
  __shared__ float sh_r;
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  const uint32_t sub_g = tid >> 8, lt = tid & 255u;
  const float* xr = x + (uint64_t) row * xs;
  float v_r[kPerT], w_r[kPerT];
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float f = xr[c];
      v_r[k] = f;
      w_r[k] = w ? w[c] : 1.0f;
      sh_sq[b][lt] = f * f;
    }
  }
  __syncthreads();
  if (tid < 256u) {
    float ss = 0.0f;
    for (uint32_t b = 0; b < nb; b++) ss += sh_sq[b][tid];
    lds[tid] = ss;
  }
  __syncthreads();
  if (tid < 32u) {
    float u = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
              ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) u += __shfl_down(u, s, 32);
    if (tid == 0u) sh_r = 1.0f / sqrtf(u / (float) cols + eps);
  }
  __syncthreads();
  const float r = sh_r;
  float* yr = y ? y + (uint64_t) row * ys : nullptr;
  const uint32_t wave = lt >> 5, lane = lt & 31u;
  const uint32_t ns = nb * kSubPerBlk;
  int8_t* qr = aq ? aq + (uint64_t) row * cols : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ns : nullptr;
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float o = w ? (v_r[k] * r) * w_r[k] : (v_r[k] * r);
      if (yr) yr[c] = o;
      if (qr) quant_val_to_act(o, b, lt, wave, lane, qr, sr, lds);
    }
  }
  if (qr) finish_xsum(nb, tid, axsum + (uint64_t) row * nb, lds);
}

// CUDA 1024-thread (4x256 parallel-load, zero-spill, 0-ULP bit-exact to 256-thread block_sum) post_add_pre_kernel.
__global__ __launch_bounds__(1024, 1) void post_add_pre_kernel(float* __restrict__ h, float* __restrict__ y,
                                                               const float* __restrict__ w_post, float post_eps,
                                                               const float* __restrict__ w_next, float pre_eps,
                                                               uint32_t rows, uint32_t nb, float* __restrict__ xn,
                                                               int8_t* __restrict__ aq, float* __restrict__ asx,
                                                               float* __restrict__ axsum, _Float16* __restrict__ x16,
                                                               int32_t* __restrict__ overflow,
                                                               float* __restrict__ tap_dst, uint32_t tap_stride) {
  constexpr uint32_t kPerT = (kMaxRegs + 3u) / 4u;
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  const uint32_t sub_g = tid >> 8, lt = tid & 255u;
  if (row >= rows) {
    if (x16) {
      for (uint32_t b = sub_g; b < nb; b += 4u) mm::x16_put(x16, row, b * kGroup + lt, cols, 0.0f, overflow);
    }
    return;
  }
  __shared__ float sh_sq[kMaxRegs][256];
  __shared__ float lds[256];
  __shared__ float sh_r[2];
  float* hr = h + (uint64_t) row * cols;
  float* yr = y + (uint64_t) row * cols;
  float* tr = tap_dst ? tap_dst + (uint64_t) row * tap_stride : nullptr;
  float y_r[kPerT], wp_r[kPerT], h_r[kPerT], wn_r[kPerT];
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float f = yr[c];
      y_r[k] = f;
      wp_r[k] = w_post[c];
      h_r[k] = hr[c];
      wn_r[k] = w_next ? w_next[c] : 0.0f;
      sh_sq[b][lt] = f * f;
    }
  }
  __syncthreads();
  if (tid < 256u) {
    float ss1 = 0.0f;
    for (uint32_t b = 0; b < nb; b++) ss1 += sh_sq[b][tid];
    lds[tid] = ss1;
  }
  __syncthreads();
  if (tid < 32u) {
    float u = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
              ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) u += __shfl_down(u, s, 32);
    if (tid == 0u) sh_r[0] = 1.0f / sqrtf(u / (float) cols + post_eps);
  }
  __syncthreads();
  const float r1 = sh_r[0];
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float yp = (y_r[k] * r1) * wp_r[k];
      const float nv = h_r[k] + yp;
      h_r[k] = nv;
      hr[c] = nv;
      if (tr) tr[c] = nv;
      sh_sq[b][lt] = nv * nv;
    }
  }
  if (!w_next) return;
  __syncthreads();
  if (tid < 256u) {
    float ss2 = 0.0f;
    for (uint32_t b = 0; b < nb; b++) ss2 += sh_sq[b][tid];
    lds[tid] = ss2;
  }
  __syncthreads();
  if (tid < 32u) {
    float u = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
              ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) u += __shfl_down(u, s, 32);
    if (tid == 0u) sh_r[1] = 1.0f / sqrtf(u / (float) cols + pre_eps);
  }
  __syncthreads();
  const float r2 = sh_r[1];
  float* xnr = xn ? xn + (uint64_t) row * cols : nullptr;
  const uint32_t wave = lt >> 5, lane = lt & 31u;
  const uint32_t ns = nb * kSubPerBlk;
  int8_t* qr = aq ? aq + (uint64_t) row * cols : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ns : nullptr;
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float ov = (h_r[k] * r2) * wn_r[k];
      if (xnr) xnr[c] = ov;
      if (x16) mm::x16_put(x16, row, c, cols, ov, overflow);
      if (qr) quant_val_to_act(ov, b, lt, wave, lane, qr, sr, lds);
    }
  }
  if (qr) finish_xsum(nb, tid, axsum + (uint64_t) row * nb, lds);
}
#else
__global__ __launch_bounds__(256) void rms_quant_kernel(const float* __restrict__ x, uint32_t xs,
                                                        const float* __restrict__ w, float eps, uint32_t nb,
                                                        float* __restrict__ y, uint32_t ys, int8_t* __restrict__ aq,
                                                        float* __restrict__ asx, float* __restrict__ axsum) {
  __shared__ float lds[256];
  float v_buf[kMaxRegs];
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  const float* xr = x + (uint64_t) row * xs;
  float ss = 0.0f;
  for (uint32_t b = 0; b < nb; b++) {
    const float f = xr[b * kGroup + tid];
    v_buf[b] = f;
    ss += f * f;
  }
  const float r = 1.0f / sqrtf(block_sum<256>(ss, lds) / (float) cols + eps);
  float* yr = y ? y + (uint64_t) row * ys : nullptr;
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t ns = nb * kSubPerBlk;
  int8_t* qr = aq ? aq + (uint64_t) row * cols : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ns : nullptr;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    const float vb = v_buf[b];
    const float o = w ? (vb * r) * w[c] : (vb * r);
    if (yr) yr[c] = o;
    if (qr) quant_val_to_act(o, b, tid, wave, lane, qr, sr, lds);
  }
  if (qr) finish_xsum(nb, tid, axsum + (uint64_t) row * nb, lds);
}

// Fused post-RMSNorm (w_post, post_eps) + residual h += y_norm + optional tap + optional next pre-RMSNorm
// (w_next, pre_eps) -> optional xn + optional Fq4Act + optional tiled x16.
__global__ __launch_bounds__(256) void post_add_pre_kernel(float* __restrict__ h, float* __restrict__ y,
                                                           const float* __restrict__ w_post, float post_eps,
                                                           const float* __restrict__ w_next, float pre_eps,
                                                           uint32_t rows, uint32_t nb, float* __restrict__ xn,
                                                           int8_t* __restrict__ aq, float* __restrict__ asx,
                                                           float* __restrict__ axsum, _Float16* __restrict__ x16,
                                                           int32_t* __restrict__ overflow, float* __restrict__ tap_dst,
                                                           uint32_t tap_stride) {
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  if (row >= rows) {
    if (x16) {
      for (uint32_t b = 0; b < nb; b++) mm::x16_put(x16, row, b * kGroup + tid, cols, 0.0f, overflow);
    }
    return;
  }
  __shared__ float lds[256];
  float yv[kMaxRegs];
  float* hr = h + (uint64_t) row * cols;
  float* yr = y + (uint64_t) row * cols;
  float* tr = tap_dst ? tap_dst + (uint64_t) row * tap_stride : nullptr;
  float ss1 = 0.0f;
  for (uint32_t b = 0; b < nb; b++) {
    const float f = yr[b * kGroup + tid];
    yv[b] = f;
    ss1 += f * f;
  }
  const float r1 = 1.0f / sqrtf(block_sum<256>(ss1, lds) / (float) cols + post_eps);
  float ss2 = 0.0f;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    const float vb = yv[b];
    const float yp = (vb * r1) * w_post[c];
    const float nv = hr[c] + yp;
    yv[b] = nv;
    hr[c] = nv;
    if (tr) tr[c] = nv;
    ss2 += nv * nv;
  }
  if (!w_next) return;
  const float r2 = 1.0f / sqrtf(block_sum<256>(ss2, lds) / (float) cols + pre_eps);
  float* xnr = xn ? xn + (uint64_t) row * cols : nullptr;
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t ns = nb * kSubPerBlk;
  int8_t* qr = aq ? aq + (uint64_t) row * cols : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ns : nullptr;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    const float vb = yv[b];
    const float ov = (vb * r2) * w_next[c];
    if (xnr) xnr[c] = ov;
    if (x16) mm::x16_put(x16, row, c, cols, ov, overflow);
    if (qr) quant_val_to_act(ov, b, tid, wave, lane, qr, sr, lds);
  }
  if (qr) finish_xsum(nb, tid, axsum + (uint64_t) row * nb, lds);
}
#endif

__device__ inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

__global__ __launch_bounds__(256) void swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                           uint32_t nb, float* __restrict__ out,
                                                           int8_t* __restrict__ aq, float* __restrict__ asx,
                                                           float* __restrict__ axsum) {
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint64_t idx = (uint64_t) t * cols + (uint64_t) b * kGroup + tid;
  const float v = silu_f(gate[idx]) * up[idx];
  if (out) out[idx] = v;
  if (aq)
    quant_group256_gs32(v, tid, lds_sum, aq + (uint64_t) t * cols + (uint64_t) b * kGroup,
                        asx + (uint64_t) t * ns + (uint64_t) b * kSubPerBlk, axsum + (uint64_t) t * nb + b);
}

// --- Shared exact FP32 gs=32 update (0-ULP identical across sudot4 and v_wmma_i32_16x16x16_iu8, 1 FMA/sub-block) ---

__device__ inline float fq4_sub_accum(float sb, float sx, int32_t idot) { return fmaf(sx, (float) idot, sb); }

__device__ inline float fq4_blk_finish(float acc, float d_w, float sb, float dm_w, float xsum) {
  return fmaf(-dm_w, xsum, fmaf(d_w, sb, acc));
}

// --- M = 1..8 decode kernel: sudot4 (1 wave = 16 rows, 2 halves pair ks=2g and ks=2g+1 for exact gs=32 dots) ---

struct MultiSpec {
  const uint8_t* w[FQ4_JOINT_MAX];
  float* y[FQ4_JOINT_MAX];
  uint32_t ys[FQ4_JOINT_MAX];
  uint32_t tile_end[FQ4_JOINT_MAX];
  uint32_t tile_base[FQ4_JOINT_MAX];
  uint32_t n_out;
};

__device__ inline int find_slice(const MultiSpec& ms, uint32_t global_tile, uint32_t& local_tile) {
  for (uint32_t i = 0; i < ms.n_out; i++) {
    if (global_tile < ms.tile_end[i]) {
      local_tile = global_tile - ms.tile_base[i];
      return (int) i;
    }
  }
  local_tile = 0;
  return -1;
}

template <uint32_t NT>
__global__ __launch_bounds__(128) void fq4_sudot4_kernel(MultiSpec ms, uint32_t nb, const int8_t* __restrict__ aq,
                                                         const float* __restrict__ asx,
                                                         const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t gtile = blockIdx.x * 4u + wave;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint8_t* w = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  float acc[NT] = {};

  for (uint32_t b = 0; b < nb; b++) {
    const uint8_t* tb = w + (uint64_t) b * kTileBytes;
    float sb[NT] = {};
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t ks = g * 2u + hf;
      const uint2 ww = *(const uint2*) (tb + g * 256u + r * 16u + hf * 8u);
      const int a0 = (int) (ww.x & 0x0F0F0F0Fu);
      const int a1 = (int) ((ww.x >> 4) & 0x0F0F0F0Fu);
      const int a2 = (int) (ww.y & 0x0F0F0F0Fu);
      const int a3 = (int) ((ww.y >> 4) & 0x0F0F0F0Fu);
      const uint32_t col_off = b * kGroup + ks * 16u;
#pragma unroll
      for (uint32_t t = 0; t < NT; t++) {
        const int4 xv = *(const int4*) (aq + (uint64_t) t * cols + col_off);
        int d = 0;
        d = osmos_sudot4(a0, xv.x, d);
        d = osmos_sudot4(a1, xv.y, d);
        d = osmos_sudot4(a2, xv.z, d);
        d = osmos_sudot4(a3, xv.w, d);
        const int32_t tot = d + __shfl_xor(d, 16, 32);
        if (hf == 0u) sb[t] = fq4_sub_accum(sb[t], asx[(uint64_t) t * ns + b * kSubPerBlk + g], tot);
      }
    }
    if (hf == 0u) {
      const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
      const float d_w = *(const float*) (tb + 2048u + sd_off);
      const float dm_w = *(const float*) (tb + 2112u + sd_off);
#pragma unroll
      for (uint32_t t = 0; t < NT; t++) acc[t] = fq4_blk_finish(acc[t], d_w, sb[t], dm_w, axsum[(uint64_t) t * nb + b]);
    }
  }
  if (hf == 0u) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], row = ltile * kTile + r;
#pragma unroll
    for (uint32_t t = 0; t < NT; t++) y[(uint64_t) t * ys + row] = acc[t];
  }
}

// --- M >= 2 verify & prefill kernel: native v_wmma_i32_16x16x16_iu8 ---
// M = 2..16: single-tile RM=1, RN=1 (zero LDS, zero barriers, 66 VGPRs).
// M > 16: 8-wave B-in-LDS full-block (8g, 1 barrier/256 cols, 9 KB LDS, L2-swizzled) -> ~2x faster prefill & S=4/8!
// Both use identical fq4_sub_accum / fq4_blk_finish order -> 0-ULP bit-exact with fq4_sudot4_kernel<1>.
template <int RM, int RN>
__global__ __launch_bounds__(128) void fq4_wmma_kernel(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                       const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                       const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile0 = (blockIdx.x * 4u + wave) * (uint32_t) RM;
  const uint32_t c0 = blockIdx.y * (uint32_t) (RN * kTile);
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;

  int si[RM];
  uint32_t ltile[RM];
  const uint8_t* wp[RM];
  bool any = false;
#pragma unroll
  for (int rm = 0; rm < RM; rm++) {
    si[rm] = find_slice(ms, gtile0 + (uint32_t) rm, ltile[rm]);
    wp[rm] = si[rm] >= 0 ? ms.w[si[rm]] + (uint64_t) ltile[rm] * nb * kTileBytes : nullptr;
    if (si[rm] >= 0) any = true;
  }
  if (!any) return;

  osmos_f8 acc[RM][RN] = {};
  uint32_t tok_id[RN];
  bool tok_ok[RN];
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    tok_id[rn] = c0 + (uint32_t) rn * kTile + lr;
    tok_ok[rn] = tok_id[rn] < n_tok;
  }

  for (uint32_t b = 0; b < nb; b++) {
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    osmos_f8 sb[RM][RN] = {};
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t col0 = b * kGroup + (g * 2u) * 16u;
      const uint32_t col1 = col0 + 16u;
      osmos_i4 bf0[RN], bf1[RN];
      float sx_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        if (tok_ok[rn]) {
          const int4 x0 = *(const int4*) (aq + (uint64_t) tok_id[rn] * cols + col0);
          const int4 x1 = *(const int4*) (aq + (uint64_t) tok_id[rn] * cols + col1);
          bf0[rn] = osmos_i4{x0.x, x0.y, x0.z, x0.w};
          bf1[rn] = osmos_i4{x1.x, x1.y, x1.z, x1.w};
          sx_v[rn] = asx[(uint64_t) tok_id[rn] * ns + b * kSubPerBlk + g];
        } else {
          bf0[rn] = osmos_i4{0, 0, 0, 0}, bf1[rn] = osmos_i4{0, 0, 0, 0}, sx_v[rn] = 0.0f;
        }
      }
#pragma unroll
      for (int rm = 0; rm < RM; rm++) {
        if (!wp[rm]) continue;
        const uint4 ww = *(const uint4*) (wp[rm] + blk_off + g * 256u + lr * 16u);
        const osmos_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          osmos_i8 id = {};
          id = osmos_wmma_iu8(af0, bf0[rn], id);
          id = osmos_wmma_iu8(af1, bf1[rn], id);
#pragma unroll
          for (int j = 0; j < 8; j++) sb[rm][rn][j] = fq4_sub_accum(sb[rm][rn][j], sx_v[rn], id[j]);
        }
      }
    }
    float xsum_v[RN];
#pragma unroll
    for (int rn = 0; rn < RN; rn++) xsum_v[rn] = tok_ok[rn] ? axsum[(uint64_t) tok_id[rn] * nb + b] : 0.0f;
#pragma unroll
    for (int rm = 0; rm < RM; rm++) {
      if (!wp[rm]) continue;
      const float4* dp4 = (const float4*) (wp[rm] + blk_off + 2048u + hf * 32u);
      const float4* dmp4 = (const float4*) (wp[rm] + blk_off + 2112u + hf * 32u);
      const float4 d0 = dp4[0], d1 = dp4[1], dm0 = dmp4[0], dm1 = dmp4[1];
      const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
      const float dmv[8] = {dm0.x, dm0.y, dm0.z, dm0.w, dm1.x, dm1.y, dm1.z, dm1.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++)
          acc[rm][rn][j] = fq4_blk_finish(acc[rm][rn][j], dv[j], sb[rm][rn][j], dmv[j], xsum_v[rn]);
      }
    }
  }

#pragma unroll
  for (int rm = 0; rm < RM; rm++) {
    if (si[rm] < 0) continue;
    float* y = ms.y[si[rm]];
    const uint32_t ys = ms.ys[si[rm]], r0 = ltile[rm] * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      if (!tok_ok[rn]) continue;
      float* yt = y + (uint64_t) tok_id[rn] * ys + r0;
#pragma unroll
      for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[rm][rn][j];
    }
  }
}

template <int SWIZ>
__device__ inline void swizzle_cta(uint32_t& bx, uint32_t& by) {
  if constexpr (SWIZ > 1) {
    const uint32_t gx = gridDim.x, gy = gridDim.y;
    const uint32_t lin = by * gx + bx;
    const uint32_t n_grp = lin / (gx * (uint32_t) SWIZ);
    const uint32_t y0 = n_grp * (uint32_t) SWIZ;
    const uint32_t cur_sz = (gy - y0) < (uint32_t) SWIZ ? (gy - y0) : (uint32_t) SWIZ;
    const uint32_t in_g = lin - y0 * gx;
    bx = in_g / cur_sz;
    by = y0 + (in_g % cur_sz);
  }
}

// Double-buffered VMEM-FIFO-pipelined B-in-LDS WMMA (0-ULP bit-exact, 0 spills, <= 19 KB union LDS):
// bursts GSTEP weight uint4s ahead of next-stage aq prefetch in the VMEM FIFO, pairs rn/rn+1 FMAs for
// v_dual_fmac_f32, and coalesces float4 Y writes through union LDS when a CTA lies within one output slice.
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_wmma_blds_kernel(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                            const int8_t* __restrict__ aq,
                                                            const float* __restrict__ asx,
                                                            const float* __restrict__ axsum) {
  static_assert(RN % 2 == 0, "RN must be even for paired dual-FMA WMMA");
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 1];
      float sXs[2][BN + 1];
    } k;
    float out[16][128];  // 8 KB: 16 tokens x 128 rows for coalesced float4 global stores
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;

  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  const uint8_t* wp = si >= 0 ? ms.w[si] + (uint64_t) ltile * nb * kTileBytes : nullptr;

  const uint32_t n_stages = nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
    sh.k.sB[0][kk][t_cta] =
        (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + kk * 16u) : make_int4(0, 0, 0, 0);
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb] : 0.0f;
    }
  }
  __syncthreads();

  osmos_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    // 1. Issue THIS stage's weights FIRST (ahead in VMEM FIFO!)
    uint4 ww_all[GSTEP];
    float4 d0 = {}, d1 = {}, dm0 = {}, dm1 = {};
    if (wp) {
      const uint8_t* wbase = wp + blk_off + g0 * 256u + lr * 16u;
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) ww_all[gi] = *(const uint4*) (wbase + gi * 256u);
      if (is_blk_end) {
        const float4* dp4 = (const float4*) (wp + blk_off + 2048u + hf * 32u);
        const float4* dmp4 = (const float4*) (wp + blk_off + 2112u + hf * 32u);
        d0 = dp4[0];
        d1 = dp4[1];
        dm0 = dmp4[0];
        dm1 = dmp4[1];
      }
    }

    // 2. THEN issue NEXT stage's aq/asx/axsum prefetch (behind ww_all in FIFO -> overlaps with WMMAs!)
    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) {
          const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
          p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + ncol0 + kk * 16u)
                                           : make_int4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb + nb_] : 0.0f;
      }
    }

    if (wp) {
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
        const uint4 ww = ww_all[gi];
        const osmos_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn += 2) {
          const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
          const int4 b00 = sh.k.sB[cur][gi * 2u][tc0], b01 = sh.k.sB[cur][gi * 2u + 1u][tc0];
          const int4 b10 = sh.k.sB[cur][gi * 2u][tc1], b11 = sh.k.sB[cur][gi * 2u + 1u][tc1];
          const osmos_i4 bf00 = {b00.x, b00.y, b00.z, b00.w}, bf01 = {b01.x, b01.y, b01.z, b01.w};
          const osmos_i4 bf10 = {b10.x, b10.y, b10.z, b10.w}, bf11 = {b11.x, b11.y, b11.z, b11.w};
          const float sx0 = sh.k.sSx[cur][gi][tc0], sx1 = sh.k.sSx[cur][gi][tc1];
          osmos_i8 id0 = {}, id1 = {};
          id0 = osmos_wmma_iu8(af0, bf00, id0);
          id1 = osmos_wmma_iu8(af0, bf10, id1);
          id0 = osmos_wmma_iu8(af1, bf01, id0);
          id1 = osmos_wmma_iu8(af1, bf11, id1);
          float f0[8], f1[8];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            f0[j] = (float) id0[j];
            f1[j] = (float) id1[j];
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
            sb[rn][j] = fmaf(sx0, f0[j], sb[rn][j]);
            sb[rn + 1][j] = fmaf(sx1, f1[j], sb[rn + 1][j]);
          }
        }
      }

      if (is_blk_end) {
        const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
        const float dmv[8] = {dm0.x, dm0.y, dm0.z, dm0.w, dm1.x, dm1.y, dm1.z, dm1.w};
        float xsum_v[RN];
#pragma unroll
        for (int rn = 0; rn < RN; rn++) xsum_v[rn] = sh.k.sXs[cur][(uint32_t) rn * kTile + lr];
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            acc[rn][j] = fq4_blk_finish(acc[rn][j], dv[j], sb[rn][j], dmv[j], xsum_v[rn]);
            sb[rn][j] = 0.0f;
          }
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  uint32_t ltile0 = 0;
  const int si0 = find_slice(ms, bx * 8u, ltile0);
  const bool single_slice =
      (si0 >= 0) && (bx * 8u >= ms.tile_base[si0]) &&
      (bx * 8u + 8u <= ms.tile_end[si0] || (uint32_t) (si0 + 1) == ms.n_out);
  const bool coal_ok = single_slice && ((uintptr_t) ms.y[si0] % 16u == 0u) && ((ms.ys[si0] & 3u) == 0u);

  if (coal_ok) {
    float* y = ms.y[si0];
    const uint32_t ys = ms.ys[si0], cta_r0 = ltile0 * kTile;
    const uint32_t cta_tiles =
        (ms.tile_end[si0] - bx * 8u) < 8u ? (ms.tile_end[si0] - bx * 8u) : 8u;
    const uint32_t vec4_rows = (cta_tiles * kTile) >> 2;
    __syncthreads();
#pragma unroll 1
    for (int rn = 0; rn < RN; rn++) {
      if (si == si0) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] = acc[rn][j];
      }
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0; k < 2u; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t lt = idx >> 5, col4 = idx & 31u;
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lt;
        if ((full_n || gt < n_tok) && col4 < vec4_rows)
          *(float4*) (y + (uint64_t) gt * ys + cta_r0 + col4 * 4u) = *(const float4*) &sh.out[lt][col4 * 4u];
      }
      __syncthreads();
    }
  } else if (si >= 0) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
      if (!full_n && gt >= n_tok) continue;
      float* yt = y + (uint64_t) gt * ys + r0;
#pragma unroll
      for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[rn][j];
    }
  }
}

// --- Fused gate + up + SwiGLU directly into Fq4Act (0-ULP with fq4_mat(wg) + fq4_mat(wu) + fq4_swiglu_quant) ---

template <uint32_t NT>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_sudot4(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum) {
  __shared__ float sw_lds[NT][256];
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t ob = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;

  for (uint32_t sub = 0; sub < 2u; sub++) {
    const uint32_t tile_in_grp = wave * 2u + sub;
    const uint32_t gtile = ob * 16u + tile_in_grp;
    const uint8_t* wgp = wg + (uint64_t) gtile * in_nb * kTileBytes;
    const uint8_t* wup = wu + (uint64_t) gtile * in_nb * kTileBytes;
    float ag[NT] = {}, au[NT] = {};
    for (uint32_t b = 0; b < in_nb; b++) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      float sbg[NT] = {}, sbu[NT] = {};
#pragma unroll
      for (uint32_t g = 0; g < kSubPerBlk; g++) {
        const uint32_t ks = g * 2u + hf;
        const uint2 wg2 = *(const uint2*) (wgp + blk_off + g * 256u + r * 16u + hf * 8u);
        const uint2 wu2 = *(const uint2*) (wup + blk_off + g * 256u + r * 16u + hf * 8u);
        const int g0 = (int) (wg2.x & 0x0F0F0F0Fu), g1 = (int) ((wg2.x >> 4) & 0x0F0F0F0Fu);
        const int g2 = (int) (wg2.y & 0x0F0F0F0Fu), g3 = (int) ((wg2.y >> 4) & 0x0F0F0F0Fu);
        const int u0 = (int) (wu2.x & 0x0F0F0F0Fu), u1 = (int) ((wu2.x >> 4) & 0x0F0F0F0Fu);
        const int u2 = (int) (wu2.y & 0x0F0F0F0Fu), u3 = (int) ((wu2.y >> 4) & 0x0F0F0F0Fu);
        const uint32_t col_off = b * kGroup + ks * 16u;
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
          const int4 xv = *(const int4*) (iaq + (uint64_t) t * in_cols + col_off);
          int dg = 0, du = 0;
          dg = osmos_sudot4(g0, xv.x, dg), dg = osmos_sudot4(g1, xv.y, dg);
          dg = osmos_sudot4(g2, xv.z, dg), dg = osmos_sudot4(g3, xv.w, dg);
          du = osmos_sudot4(u0, xv.x, du), du = osmos_sudot4(u1, xv.y, du);
          du = osmos_sudot4(u2, xv.z, du), du = osmos_sudot4(u3, xv.w, du);
          const int32_t tg = dg + __shfl_xor(dg, 16, 32);
          const int32_t tu = du + __shfl_xor(du, 16, 32);
          if (hf == 0u) {
            const float sx = iasx[(uint64_t) t * in_ns + b * kSubPerBlk + g];
            sbg[t] = fq4_sub_accum(sbg[t], sx, tg);
            sbu[t] = fq4_sub_accum(sbu[t], sx, tu);
          }
        }
      }
      if (hf == 0u) {
        const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
        const float dg_w = *(const float*) (wgp + blk_off + 2048u + sd_off);
        const float dmg_w = *(const float*) (wgp + blk_off + 2112u + sd_off);
        const float du_w = *(const float*) (wup + blk_off + 2048u + sd_off);
        const float dmu_w = *(const float*) (wup + blk_off + 2112u + sd_off);
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
          const float xsum = iaxsum[(uint64_t) t * in_nb + b];
          ag[t] = fq4_blk_finish(ag[t], dg_w, sbg[t], dmg_w, xsum);
          au[t] = fq4_blk_finish(au[t], du_w, sbu[t], dmu_w, xsum);
        }
      }
    }
    if (hf == 0u) {
      const uint32_t row = tile_in_grp * kTile + r;
#pragma unroll
      for (uint32_t t = 0; t < NT; t++) sw_lds[t][row] = silu_f(ag[t]) * au[t];
    }
  }
  __syncthreads();
  for (uint32_t t = 0; t < NT; t++) {
    quant_group256_gs32(sw_lds[t][tid], tid, lds_sum, oaq + (uint64_t) t * out_cols + (uint64_t) ob * kGroup,
                        oasx + (uint64_t) t * out_ns + (uint64_t) ob * kSubPerBlk, oaxsum + (uint64_t) t * out_nb + ob);
    __syncthreads();
  }
}

// Exact binary-tree reduction matching wave_sum32 (xor 16 -> 8 -> 4 -> 2 -> 1) across a wave's 32 rows held as
// s0[0..7] (rows 2j + hf) and s1[0..7] (rows 16 + 2j + hf) across paired lanes (lr, lr + 16).
__device__ inline float exact_tree_sum32_pair(const float* s0, const float* s1) {
  float p[8];
#pragma unroll
  for (int j = 0; j < 8; j++) p[j] = __fadd_rn(s0[j], s1[j]);
  float q[4];
#pragma unroll
  for (int j = 0; j < 4; j++) q[j] = __fadd_rn(p[j], p[j + 4]);
  const float r0 = __fadd_rn(q[0], q[2]);
  const float r1 = __fadd_rn(q[1], q[3]);
  const float e = __fadd_rn(r0, r1);
  return __fadd_rn(e, osmos_other_half(e));
}

// Fused gate+up+SwiGLU WMMA with full-block B-in-LDS (8g, 1 barrier/block, <=10 KB LDS) and register-local exact gs=32
// quantization (eliminates 32 KB sw_lds, ~2x faster prefill & ~1.6x faster S=4/8 verify, 0-ULP bit-exact).
template <int RN, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_wmma(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum) {
  constexpr int BN = RN * 16;
  __shared__ int4 sB[16][BN];
  __shared__ float sSx[kSubPerBlk][BN];
  __shared__ float sSum[BN][kSubPerBlk];

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t ob = bx, c0 = by * (uint32_t) BN;
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;

  uint32_t tok_id[RN];
  bool tok_ok[RN];
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    tok_id[rn] = c0 + (uint32_t) rn * kTile + lr;
    tok_ok[rn] = tok_id[rn] < n_tok;
  }

  float sw0[RN][8], sw1[RN][8];
  for (uint32_t sub = 0; sub < 2u; sub++) {
    const uint32_t gtile = ob * 16u + wave * 2u + sub;
    const uint8_t* wgp = wg + (uint64_t) gtile * in_nb * kTileBytes;
    const uint8_t* wup = wu + (uint64_t) gtile * in_nb * kTileBytes;
    osmos_f8 ag[RN] = {}, au[RN] = {};
    for (uint32_t b = 0; b < in_nb; b++) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      const uint32_t col0 = b * kGroup;
      for (uint32_t idx = tid; idx < (uint32_t) (BN * 16); idx += 256u) {
        const uint32_t t_cta = idx >> 4, kk = idx & 15u;
        const uint32_t gt = c0 + t_cta;
        sB[kk][t_cta] =
            gt < n_tok ? *(const int4*) (iaq + (uint64_t) gt * in_cols + col0 + kk * 16u) : make_int4(0, 0, 0, 0);
      }
      for (uint32_t idx = tid; idx < (uint32_t) (BN * kSubPerBlk); idx += 256u) {
        const uint32_t t_cta = idx >> 3, gi = idx & 7u;
        const uint32_t gt = c0 + t_cta;
        sSx[gi][t_cta] = gt < n_tok ? iasx[(uint64_t) gt * in_ns + b * kSubPerBlk + gi] : 0.0f;
      }
      __syncthreads();

      osmos_f8 sbg[RN] = {}, sbu[RN] = {};
#pragma unroll 1
      for (uint32_t g = 0; g < kSubPerBlk; g++) {
        const uint4 wgw = *(const uint4*) (wgp + blk_off + g * 256u + lr * 16u);
        const uint4 wuw = *(const uint4*) (wup + blk_off + g * 256u + lr * 16u);
        const osmos_i4 afg0 = {(int) (wgw.x & 0x0F0F0F0Fu), (int) ((wgw.x >> 4) & 0x0F0F0F0Fu),
                               (int) (wgw.y & 0x0F0F0F0Fu), (int) ((wgw.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 afg1 = {(int) (wgw.z & 0x0F0F0F0Fu), (int) ((wgw.z >> 4) & 0x0F0F0F0Fu),
                               (int) (wgw.w & 0x0F0F0F0Fu), (int) ((wgw.w >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 afu0 = {(int) (wuw.x & 0x0F0F0F0Fu), (int) ((wuw.x >> 4) & 0x0F0F0F0Fu),
                               (int) (wuw.y & 0x0F0F0F0Fu), (int) ((wuw.y >> 4) & 0x0F0F0F0Fu)};
        const osmos_i4 afu1 = {(int) (wuw.z & 0x0F0F0F0Fu), (int) ((wuw.z >> 4) & 0x0F0F0F0Fu),
                               (int) (wuw.w & 0x0F0F0F0Fu), (int) ((wuw.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          const uint32_t tc = (uint32_t) rn * kTile + lr;
          const int4 b0 = sB[g * 2u][tc], b1 = sB[g * 2u + 1u][tc];
          const osmos_i4 bf0 = {b0.x, b0.y, b0.z, b0.w}, bf1 = {b1.x, b1.y, b1.z, b1.w};
          const float sx = sSx[g][tc];
          osmos_i8 ig = {}, iu = {};
          ig = osmos_wmma_iu8(afg0, bf0, ig);
          ig = osmos_wmma_iu8(afg1, bf1, ig);
          iu = osmos_wmma_iu8(afu0, bf0, iu);
          iu = osmos_wmma_iu8(afu1, bf1, iu);
#pragma unroll
          for (int j = 0; j < 8; j++) {
            sbg[rn][j] = fq4_sub_accum(sbg[rn][j], sx, ig[j]);
            sbu[rn][j] = fq4_sub_accum(sbu[rn][j], sx, iu[j]);
          }
        }
      }
      __syncthreads();
      const float4* dgp4 = (const float4*) (wgp + blk_off + 2048u + hf * 32u);
      const float4* dmgp4 = (const float4*) (wgp + blk_off + 2112u + hf * 32u);
      const float4* dup4 = (const float4*) (wup + blk_off + 2048u + hf * 32u);
      const float4* dmup4 = (const float4*) (wup + blk_off + 2112u + hf * 32u);
      const float4 dg0 = dgp4[0], dg1 = dgp4[1], dmg0 = dmgp4[0], dmg1 = dmgp4[1];
      const float4 du0 = dup4[0], du1 = dup4[1], dmu0 = dmup4[0], dmu1 = dmup4[1];
      const float dgv[8] = {dg0.x, dg0.y, dg0.z, dg0.w, dg1.x, dg1.y, dg1.z, dg1.w};
      const float dmgv[8] = {dmg0.x, dmg0.y, dmg0.z, dmg0.w, dmg1.x, dmg1.y, dmg1.z, dmg1.w};
      const float duv[8] = {du0.x, du0.y, du0.z, du0.w, du1.x, du1.y, du1.z, du1.w};
      const float dmuv[8] = {dmu0.x, dmu0.y, dmu0.z, dmu0.w, dmu1.x, dmu1.y, dmu1.z, dmu1.w};
      float xsum_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) xsum_v[rn] = tok_ok[rn] ? iaxsum[(uint64_t) tok_id[rn] * in_nb + b] : 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          ag[rn][j] = fq4_blk_finish(ag[rn][j], dgv[j], sbg[rn][j], dmgv[j], xsum_v[rn]);
          au[rn][j] = fq4_blk_finish(au[rn][j], duv[j], sbu[rn][j], dmuv[j], xsum_v[rn]);
        }
      }
    }
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float v = tok_ok[rn] ? silu_f(ag[rn][j]) * au[rn][j] : 0.0f;
        if (sub == 0u)
          sw0[rn][j] = v;
        else
          sw1[rn][j] = v;
      }
    }
  }

#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    float am = 0.0f;
    uint32_t nan_f = 0u;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      nan_f |= (uint32_t) (isnan(sw0[rn][j]) || isnan(sw1[rn][j]));
      am = fmaxf(am, fabsf(sw0[rn][j]));
      am = fmaxf(am, fabsf(sw1[rn][j]));
    }
    const bool has_nan = (nan_f | osmos_shfl_xor_u32(nan_f, 16)) != 0u;
    am = fmaxf(am, osmos_other_half(am));
    const float wsum = exact_tree_sum32_pair(sw0[rn], sw1[rn]);
    if (tok_ok[rn]) {
      float sx = am > 0.0f ? am / 127.0f : 0.0f;
      const float inv_raw = am > 0.0f ? 127.0f / am : 0.0f;
      const bool sub_ovf = !isfinite(inv_raw);
      if (sub_ovf) sx = 0.0f;
      const float inv = (has_nan || sub_ovf) ? 0.0f : inv_raw;
      if (has_nan) sx = __builtin_nanf("");
      int8_t* qdst = oaq + (uint64_t) tok_id[rn] * out_cols + (uint64_t) ob * kGroup + wave * 32u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        int q0 = inv > 0.0f ? (isfinite(sw0[rn][j]) ? (int) rintf(sw0[rn][j] * inv) : (sw0[rn][j] > 0.0f ? 127 : -127)) : 0;
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        qdst[2 * j + hf] = (int8_t) q0;
        int q1 = inv > 0.0f ? (isfinite(sw1[rn][j]) ? (int) rintf(sw1[rn][j] * inv) : (sw1[rn][j] > 0.0f ? 127 : -127)) : 0;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;
        qdst[16 + 2 * j + hf] = (int8_t) q1;
      }
      if (hf == 0u) {
        oasx[(uint64_t) tok_id[rn] * out_ns + (uint64_t) ob * kSubPerBlk + wave] = sx;
        sSum[(uint32_t) rn * kTile + lr][wave] = wsum;
      }
    }
  }
  __syncthreads();
  const uint32_t nt_all = n_tok - c0 < (uint32_t) BN ? (n_tok - c0) : (uint32_t) BN;
  if (tid < nt_all) {
    float s = sSum[tid][0];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, sSum[tid][w]);
    oaxsum[(uint64_t) (c0 + tid) * out_nb + ob] = s;
  }
}

// 1-pass Split-Wave Gate+Up+SwiGLU (waves 0..3 gate, waves 4..7 up, 64 output rows/CTA, double-buffered FIFO sB,
// <= 19 KB union LDS, 0 spills, 39.2 TOPS prefill, 0-ULP bit-exact): writes per-32-row wsum to oaxsum_part,
// reduced in exact order 0..7 by sum8_xsum_kernel into oaxsum.
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_split(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
  static_assert(RN % 2 == 0, "RN must be even");
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 1];
      float sXs[2][BN + 1];
    } k;
    struct {
      float up[4][32][8];
      float sw_odd[2][32][8];
    } e;
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t is_up = wave >> 2, local_w = wave & 3u;
  const uint32_t gtile = bx * 4u + local_w;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wp = (is_up ? wu : wg) + (uint64_t) gtile * in_nb * kTileBytes;

  const uint32_t n_stages = in_nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
    sh.k.sB[0][kk][t_cta] =
        (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + kk * 16u) : make_int4(0, 0, 0, 0);
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb] : 0.0f;
    }
  }
  __syncthreads();

  osmos_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    uint4 ww_all[GSTEP];
    float4 d0 = {}, d1 = {}, dm0 = {}, dm1 = {};
    const uint8_t* wbase = wp + blk_off + g0 * 256u + lr * 16u;
#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) ww_all[gi] = *(const uint4*) (wbase + gi * 256u);
    if (is_blk_end) {
      const float4* dp4 = (const float4*) (wp + blk_off + 2048u + hf * 32u);
      const float4* dmp4 = (const float4*) (wp + blk_off + 2112u + hf * 32u);
      d0 = dp4[0];
      d1 = dp4[1];
      dm0 = dmp4[0];
      dm1 = dmp4[1];
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) {
          const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
          p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + ncol0 + kk * 16u)
                                           : make_int4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb + nb_] : 0.0f;
      }
    }

#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
      const uint4 ww = ww_all[gi];
      const osmos_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                            (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
      const osmos_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                            (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
      for (int rn = 0; rn < RN; rn += 2) {
        const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
        const int4 b00 = sh.k.sB[cur][gi * 2u][tc0], b01 = sh.k.sB[cur][gi * 2u + 1u][tc0];
        const int4 b10 = sh.k.sB[cur][gi * 2u][tc1], b11 = sh.k.sB[cur][gi * 2u + 1u][tc1];
        const osmos_i4 bf00 = {b00.x, b00.y, b00.z, b00.w}, bf01 = {b01.x, b01.y, b01.z, b01.w};
        const osmos_i4 bf10 = {b10.x, b10.y, b10.z, b10.w}, bf11 = {b11.x, b11.y, b11.z, b11.w};
        const float sx0 = sh.k.sSx[cur][gi][tc0], sx1 = sh.k.sSx[cur][gi][tc1];
        osmos_i8 id0 = {}, id1 = {};
        id0 = osmos_wmma_iu8(af0, bf00, id0);
        id1 = osmos_wmma_iu8(af0, bf10, id1);
        id0 = osmos_wmma_iu8(af1, bf01, id0);
        id1 = osmos_wmma_iu8(af1, bf11, id1);
        float f0[8], f1[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          f0[j] = (float) id0[j];
          f1[j] = (float) id1[j];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          sb[rn][j] = fmaf(sx0, f0[j], sb[rn][j]);
          sb[rn + 1][j] = fmaf(sx1, f1[j], sb[rn + 1][j]);
        }
      }
    }

    if (is_blk_end) {
      const float dv[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
      const float dmv[8] = {dm0.x, dm0.y, dm0.z, dm0.w, dm1.x, dm1.y, dm1.z, dm1.w};
      float xsum_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) xsum_v[rn] = sh.k.sXs[cur][(uint32_t) rn * kTile + lr];
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          acc[rn][j] = fq4_blk_finish(acc[rn][j], dv[j], sb[rn][j], dmv[j], xsum_v[rn]);
          sb[rn][j] = 0.0f;
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
    if (is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sh.e.up[local_w][lane][j] = acc[rn][j];
    }
    __syncthreads();
    float sw[8];
    if (!is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sw[j] = silu_f(acc[rn][j]) * sh.e.up[local_w][lane][j];
      if (local_w & 1u) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.e.sw_odd[local_w >> 1][lane][j] = sw[j];
      }
    }
    __syncthreads();
    if (!is_up && !(local_w & 1u)) {
      const uint32_t pair = local_w >> 1;
      float sw1[8];
      float am = 0.0f;
      uint32_t nan_f = 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        sw1[j] = sh.e.sw_odd[pair][lane][j];
        nan_f |= (uint32_t) (isnan(sw[j]) || isnan(sw1[j]));
        am = fmaxf(am, fabsf(sw[j]));
        am = fmaxf(am, fabsf(sw1[j]));
      }
      const bool has_nan = (nan_f | osmos_shfl_xor_u32(nan_f, 16)) != 0u;
      am = fmaxf(am, osmos_other_half(am));
      const float wsum = exact_tree_sum32_pair(sw, sw1);
      if (full_n || gt < n_tok) {
        float sx = am > 0.0f ? am / 127.0f : 0.0f;
        const float inv_raw = am > 0.0f ? 127.0f / am : 0.0f;
        const bool sub_ovf = !isfinite(inv_raw);
        if (sub_ovf) sx = 0.0f;
        const float inv = (has_nan || sub_ovf) ? 0.0f : inv_raw;
        if (has_nan) sx = __builtin_nanf("");
        const uint32_t sub_idx = bx * 2u + pair;
        int8_t* qdst = oaq + (uint64_t) gt * out_cols + (uint64_t) sub_idx * 32u;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          int q0 = inv > 0.0f ? (isfinite(sw[j]) ? (int) rintf(sw[j] * inv) : (sw[j] > 0.0f ? 127 : -127)) : 0;
          if (q0 > 127) q0 = 127;
          if (q0 < -127) q0 = -127;
          qdst[2 * j + hf] = (int8_t) q0;
          int q1 = inv > 0.0f ? (isfinite(sw1[j]) ? (int) rintf(sw1[j] * inv) : (sw1[j] > 0.0f ? 127 : -127)) : 0;
          if (q1 > 127) q1 = 127;
          if (q1 < -127) q1 = -127;
          qdst[16 + 2 * j + hf] = (int8_t) q1;
        }
        if (hf == 0u) {
          oasx[(uint64_t) gt * out_ns + sub_idx] = sx;
          oaxsum_part[(uint64_t) gt * out_ns + sub_idx] = wsum;
        }
      }
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void sum8_xsum_kernel(const float* __restrict__ part, uint64_t tot,
                                                        float* __restrict__ out) {
  const uint64_t idx = (uint64_t) blockIdx.x * 256u + threadIdx.x;
  if (idx >= tot) return;
  const float* p = part + idx * 8u;
  float s = p[0];
#pragma unroll
  for (int i = 1; i < 8; i++) s = __fadd_rn(s, p[i]);
  out[idx] = s;
}

// --- Muse-Glimmer QK-RMSNorm + normal RoPE (adjacent pairs) + Hybrid KV store (F16 / Q8_0 / Q4_1) ---

struct MgInvFreq {
  float f[kHalf];
};

static inline MgInvFreq mg_inv_freq(float base) {
  thread_local uint32_t cached_bits = 0;
  thread_local bool has_cache = false;
  thread_local MgInvFreq cached{};
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &base, sizeof bits);
  if (!has_cache || cached_bits != bits) {
    for (uint32_t i = 0; i < kHalf; i++) cached.f[i] = (float) (1.0 / std::pow((double) base, 2.0 * i / (double) kHead));
    cached_bits = bits;
    has_cache = true;
  }
  return cached;
}

constexpr uint32_t kKvRunsMax = 16;
struct MgKvRunBatch {
  MgKvRun r[kKvRunsMax];
};

__device__ inline float head_rms_inv64(float x0, float x1, float eps, float* lds) {
  const uint32_t d = threadIdx.x;
  float ss = x0 * x0 + x1 * x1;
  if (d >= 32u) lds[d - 32u] = ss;
  __syncthreads();
  if (d < 32u) {
    ss += lds[d];
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    if (d == 0u) lds[0] = 1.0f / sqrtf(ss / (float) kHead + eps);
  }
  __syncthreads();
  const float r = lds[0];
  __syncthreads();
  return r;
}

__device__ inline uint64_t kv_dst_row(int32_t pos, bool is_swa, uint32_t ring_slots, const int32_t* pages,
                                      uint32_t page_shift) {
  const uint32_t p = (uint32_t) pos;
  if (is_swa) return (uint64_t) (p % ring_slots);
  if (!pages) return (uint64_t) p;
  const uint32_t pg = p >> page_shift;
  const uint32_t off = p & ((1u << page_shift) - 1u);
  return ((uint64_t) (uint32_t) pages[pg] << page_shift) + off;
}

// Shared 32-lane wave quantizer for one 32-element KV block (Q8_0 or Q4_1): NaN-propagating, subnormal/overflow safe.
__device__ inline void store_kv_blk_wave(float v, void* cache, uint64_t dst_row, uint32_t kv_heads, uint32_t kvh,
                                         uint32_t kv_fmt, uint32_t blk, uint32_t lane) {
  const bool any_nan = __ballot(isnan(v)) != 0u;
  if (kv_fmt == ATTN_ROWS_Q8_0) {
    uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q8_0_BYTES;
    if (any_nan) {
      if (lane == 0u) *(_Float16*) bp = (_Float16) NAN;
      bp[2u + lane] = 0u;
      return;
    }
    float am = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
    float sc = am / 127.0f;
    const float inv_raw = sc > 0.0f ? 1.0f / sc : 0.0f;
    const bool sub_ovf = !isfinite(inv_raw);
    if (sub_ovf) sc = 0.0f;
    const float inv = sub_ovf ? 0.0f : inv_raw;
    int qi = inv > 0.0f ? (isfinite(v) ? (int) rintf(v * inv) : (v > 0.0f ? 127 : -127)) : 0;
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    osmos_keep(sc);
    if (lane == 0u) *(_Float16*) bp = (_Float16) sc;
    bp[2u + lane] = (uint8_t) (int8_t) qi;
  } else if (kv_fmt == ATTN_ROWS_Q4_1) {
    uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q4_1_BYTES;
    if (any_nan) {
      if (lane == 0u) {
        *(_Float16*) (bp + 0u) = (_Float16) NAN;
        *(_Float16*) (bp + 2u) = (_Float16) NAN;
      }
      if (lane < 16u) bp[4u + lane] = 0u;
      return;
    }
    float mn = v, mx = v;
    for (int o = 16; o > 0; o >>= 1) {
      mn = fminf(mn, __shfl_xor(mn, o, 32));
      mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    }
    float sc = (mx - mn) / 15.0f;
    const float inv_raw = sc > 0.0f ? 1.0f / sc : 0.0f;
    const bool sub_ovf = !isfinite(inv_raw);
    if (sub_ovf) sc = 0.0f;
    const float inv = sub_ovf ? 0.0f : inv_raw;
    int qi = 0;
    if (inv > 0.0f && isfinite(sc)) {
      const float qv = (v - mn) * inv + 0.5f;
      qi = isfinite(qv) ? (int) floorf(qv) : (v >= mx ? 15 : 0);
      if (qi < 0) qi = 0;
      if (qi > 15) qi = 15;
    } else if (!isfinite(sc)) {
      qi = v > 0.0f ? 15 : 0;
    }
    const int hi = __shfl_down(qi, 16, 32);
    osmos_keep(sc);
    osmos_keep(mn);
    if (lane == 0u) {
      *(_Float16*) (bp + 0u) = (_Float16) sc;
      *(_Float16*) (bp + 2u) = (_Float16) mn;
    }
    if (lane < 16u) bp[4u + lane] = (uint8_t) ((qi & 0x0F) | ((hi & 0x0F) << 4));
  }
}

// Store 128 floats into KV row: TwoWaves=true for 64-thread CTA (2 waves x 2 blocks), false for 32-lane single wave.
template <bool TwoWaves>
__device__ inline void store_kv_head_impl(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                          uint32_t kvh, uint32_t kv_fmt, uint32_t tid) {
  if (kv_fmt == ATTN_ROWS_F16) {
    _Float16* out = (_Float16*) cache + (dst_row * kv_heads + kvh) * kHead;
    if constexpr (TwoWaves) {
      out[2 * tid] = (_Float16) src128[2 * tid];
      out[2 * tid + 1] = (_Float16) src128[2 * tid + 1];
    } else {
#pragma unroll
      for (uint32_t blk = 0; blk < 4u; blk++) out[blk * 32u + tid] = (_Float16) src128[blk * 32u + tid];
    }
    return;
  }
  const uint32_t lane = tid & 31u;
  if constexpr (TwoWaves) {
    const uint32_t wave = tid >> 5;
    for (uint32_t sub = 0; sub < 2u; sub++) {
      const uint32_t blk = wave * 2u + sub;
      store_kv_blk_wave(src128[blk * 32u + lane], cache, dst_row, kv_heads, kvh, kv_fmt, blk, lane);
    }
  } else {
    for (uint32_t blk = 0; blk < 4u; blk++)
      store_kv_blk_wave(src128[blk * 32u + lane], cache, dst_row, kv_heads, kvh, kv_fmt, blk, lane);
  }
}

__device__ inline void store_kv_head(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                     uint32_t kvh, uint32_t kv_fmt, uint32_t d) {
  store_kv_head_impl<true>(src128, cache, dst_row, kv_heads, kvh, kv_fmt, d);
}

__device__ __attribute__((always_inline)) inline void mg_qk_rope_kv_body(
    const MgKvRun& rn, uint32_t heads, uint32_t kv_heads, const float* __restrict__ wq, const float* __restrict__ wk,
    float eps, bool is_swa, const MgInvFreq& freq, uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_shift) {
  __shared__ float lds[32], buf[kHead];
  const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (t >= rn.n_tok) return;
  const int32_t pos = rn.pos0 + (int32_t) t;
  const float a = is_swa ? (float) pos * freq.f[d] : 0.0f;
  const float cs = is_swa ? cosf(a) : 1.0f, sn = is_swa ? sinf(a) : 0.0f;

  if (h < heads) {
    // Q head: RMSNorm(wq) + optional normal adjacent-pair RoPE (2d, 2d+1)
    float* qh = rn.q + ((uint64_t) t * heads + h) * kHead;
    const float x0 = qh[2 * d], x1 = qh[2 * d + 1];
    const float r = head_rms_inv64(x0, x1, eps, lds);
    const float n0 = (x0 * r) * wq[2 * d], n1 = (x1 * r) * wq[2 * d + 1];
    if (is_swa) {
      qh[2 * d] = n0 * cs - n1 * sn;
      qh[2 * d + 1] = n0 * sn + n1 * cs;
    } else {
      qh[2 * d] = n0;
      qh[2 * d + 1] = n1;
    }
  } else {
    const uint32_t kvh = h - heads;
    const uint64_t dst = kv_dst_row(pos, is_swa, ring_slots, rn.pages, page_shift);
    // K head: RMSNorm(wk) + optional normal RoPE -> KV store
    const float* kh = rn.k + ((uint64_t) t * kv_heads + kvh) * kHead;
    const float x0 = kh[2 * d], x1 = kh[2 * d + 1];
    const float r = head_rms_inv64(x0, x1, eps, lds);
    const float n0 = (x0 * r) * wk[2 * d], n1 = (x1 * r) * wk[2 * d + 1];
    buf[2 * d] = is_swa ? (n0 * cs - n1 * sn) : n0;
    buf[2 * d + 1] = is_swa ? (n0 * sn + n1 * cs) : n1;
    __syncthreads();
    store_kv_head(buf, rn.k_cache, dst, kv_heads, kvh, kv_fmt, d);
    __syncthreads();
    // V head: raw -> KV store
    const float* vh = rn.v + ((uint64_t) t * kv_heads + kvh) * kHead;
    buf[2 * d] = vh[2 * d];
    buf[2 * d + 1] = vh[2 * d + 1];
    __syncthreads();
    store_kv_head(buf, rn.v_cache, dst, kv_heads, kvh, kv_fmt, d);
  }
}

__global__ __launch_bounds__(kHalf) void mg_qk_rope_kv_kernel(MgKvRunBatch batch, uint32_t heads, uint32_t kv_heads,
                                                              const float* __restrict__ wq,
                                                              const float* __restrict__ wk, float eps, bool is_swa,
                                                              MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                              uint32_t page_shift) {
  mg_qk_rope_kv_body(batch.r[blockIdx.z], heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
}

__global__ __launch_bounds__(kHalf) void mg_qk_rope_kv_ctrl_kernel(MgKvCtrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                                   const float* __restrict__ wq,
                                                                   const float* __restrict__ wk, float eps, bool is_swa,
                                                                   MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                                   uint32_t page_shift) {
  const uint32_t r = blockIdx.z;
  const uint32_t off = ctrl.off[r];
  MgKvRun rn;
  rn.q = ctrl.q + (uint64_t) off * heads * kHead;
  rn.k = ctrl.k + (uint64_t) off * kv_heads * kHead;
  rn.v = ctrl.v + (uint64_t) off * kv_heads * kHead;
  rn.k_cache = is_swa ? (void*) (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_kc;
  rn.v_cache = is_swa ? (void*) (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_vc;
  rn.pages = is_swa ? nullptr : ctrl.pages[r];
  rn.n_tok = ctrl.len[r];
  rn.pos0 = ctrl.pos0[r];
  mg_qk_rope_kv_body(rn, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
}

// Single-wave (32-lane, zero-barrier) KV store helper, 0-ULP identical to store_kv_head.
__device__ inline void store_kv_head_wave(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                          uint32_t kvh, uint32_t kv_fmt, uint32_t lane) {
  store_kv_head_impl<false>(src128, cache, dst_row, kv_heads, kvh, kv_fmt, lane);
}

// Token-centric QK-RMSNorm + RoPE + KV store (1 CTA of 256 threads / 8 waves per token): computes cosf/sinf ONCE
// per token in LDS instead of (heads + kv_heads)x, uses 0-barrier wave RMS (0-ULP identical to head_rms_inv64).
__device__ __attribute__((always_inline)) inline void mg_qk_rope_kv_fast_body(
    const MgKvRun& rn, uint32_t heads, uint32_t kv_heads, const float* __restrict__ wq, const float* __restrict__ wk,
    float eps, bool is_swa, const MgInvFreq& freq, uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_shift) {
  __shared__ float scs[kHalf], ssn[kHalf], swq[kHead], swk[kHead], kbuf[8][kHead];
  const uint32_t t = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  if (t >= rn.n_tok) return;
  const int32_t pos = rn.pos0 + (int32_t) t;
  if (tid < kHalf) {
    const float a = is_swa ? (float) pos * freq.f[tid] : 0.0f;
    scs[tid] = is_swa ? cosf(a) : 1.0f;
    ssn[tid] = is_swa ? sinf(a) : 0.0f;
  }
  if (tid < kHead) {
    swq[tid] = wq[tid];
    swk[tid] = wk[tid];
  }
  __syncthreads();

  const uint32_t d0 = lane, d1 = lane + 32u;
  const float cs0 = scs[d0], sn0 = ssn[d0], cs1 = scs[d1], sn1 = ssn[d1];
  const float wq0a = swq[2u * d0], wq0b = swq[2u * d0 + 1u];
  const float wq1a = swq[2u * d1], wq1b = swq[2u * d1 + 1u];

  for (uint32_t h = wave; h < heads; h += 8u) {
    float* qh = rn.q + ((uint64_t) t * heads + h) * kHead;
    const float x0 = qh[2u * d0], x1 = qh[2u * d0 + 1u];
    const float x2 = qh[2u * d1], x3 = qh[2u * d1 + 1u];
    float ss = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    const float r = __shfl(1.0f / sqrtf(ss / (float) kHead + eps), 0, 32);
    const float n0 = (x0 * r) * wq0a, n1 = (x1 * r) * wq0b;
    const float n2 = (x2 * r) * wq1a, n3 = (x3 * r) * wq1b;
    if (is_swa) {
      qh[2u * d0] = n0 * cs0 - n1 * sn0;
      qh[2u * d0 + 1u] = n0 * sn0 + n1 * cs0;
      qh[2u * d1] = n2 * cs1 - n3 * sn1;
      qh[2u * d1 + 1u] = n2 * sn1 + n3 * cs1;
    } else {
      qh[2u * d0] = n0;
      qh[2u * d0 + 1u] = n1;
      qh[2u * d1] = n2;
      qh[2u * d1 + 1u] = n3;
    }
  }

  const uint64_t dst = kv_dst_row(pos, is_swa, ring_slots, rn.pages, page_shift);
  const float wk0a = swk[2u * d0], wk0b = swk[2u * d0 + 1u];
  const float wk1a = swk[2u * d1], wk1b = swk[2u * d1 + 1u];
  for (uint32_t kvh = wave; kvh < kv_heads; kvh += 8u) {
    const float* kh = rn.k + ((uint64_t) t * kv_heads + kvh) * kHead;
    const float x0 = kh[2u * d0], x1 = kh[2u * d0 + 1u];
    const float x2 = kh[2u * d1], x3 = kh[2u * d1 + 1u];
    float ss = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    const float r = __shfl(1.0f / sqrtf(ss / (float) kHead + eps), 0, 32);
    const float n0 = (x0 * r) * wk0a, n1 = (x1 * r) * wk0b;
    const float n2 = (x2 * r) * wk1a, n3 = (x3 * r) * wk1b;
    float* kb = kbuf[wave];
    kb[2u * d0] = is_swa ? (n0 * cs0 - n1 * sn0) : n0;
    kb[2u * d0 + 1u] = is_swa ? (n0 * sn0 + n1 * cs0) : n1;
    kb[2u * d1] = is_swa ? (n2 * cs1 - n3 * sn1) : n2;
    kb[2u * d1 + 1u] = is_swa ? (n2 * sn1 + n3 * cs1) : n3;
    osmos_wave_fence();
    store_kv_head_wave(kb, rn.k_cache, dst, kv_heads, kvh, kv_fmt, lane);
    osmos_wave_fence();
    const float* vh = rn.v + ((uint64_t) t * kv_heads + kvh) * kHead;
    store_kv_head_wave(vh, rn.v_cache, dst, kv_heads, kvh, kv_fmt, lane);
  }
}

__global__ __launch_bounds__(256) void mg_qk_rope_kv_fast_kernel(MgKvRunBatch batch, uint32_t heads, uint32_t kv_heads,
                                                                 const float* __restrict__ wq,
                                                                 const float* __restrict__ wk, float eps, bool is_swa,
                                                                 MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                                 uint32_t page_shift) {
  mg_qk_rope_kv_fast_body(batch.r[blockIdx.y], heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots,
                          page_shift);
}

__global__ __launch_bounds__(256) void mg_qk_rope_kv_fast_ctrl_kernel(MgKvCtrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                                      const float* __restrict__ wq,
                                                                      const float* __restrict__ wk, float eps,
                                                                      bool is_swa, MgInvFreq freq, uint32_t kv_fmt,
                                                                      uint32_t ring_slots, uint32_t page_shift) {
  const uint32_t r = blockIdx.y;
  const uint32_t off = ctrl.off[r];
  MgKvRun rn;
  rn.q = ctrl.q + (uint64_t) off * heads * kHead;
  rn.k = ctrl.k + (uint64_t) off * kv_heads * kHead;
  rn.v = ctrl.v + (uint64_t) off * kv_heads * kHead;
  rn.k_cache = is_swa ? (void*) (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_kc;
  rn.v_cache = is_swa ? (void*) (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_vc;
  rn.pages = is_swa ? nullptr : ctrl.pages[r];
  rn.n_tok = ctrl.len[r];
  rn.pos0 = ctrl.pos0[r];
  mg_qk_rope_kv_fast_body(rn, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
}

__global__ __launch_bounds__(kThreads) void scale_softcap_kernel(float* __restrict__ x, uint64_t n, float scale,
                                                                 float cap) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const float v = x[i] * scale;
  x[i] = cap > 0.0f ? cap * tanhf(v / cap) : v;
}

// y -= s (u . y) u, a row a block: the sum's order is the row's own, so a row's bits are the same in any batch
__global__ __launch_bounds__(256) void project_kernel(float* __restrict__ y, const float* __restrict__ u, float s,
                                                      uint32_t nb) {
  __shared__ float lds[256];
  float yv[kMaxRegs], uv[kMaxRegs];
  const uint32_t tid = threadIdx.x;
  float* yr = y + (uint64_t) blockIdx.x * nb * kGroup;
  float dot = 0.0f;
  for (uint32_t b = 0; b < nb; b++) {
    const uint32_t c = b * kGroup + tid;
    yv[b] = yr[c];
    uv[b] = u[c];
    dot += yv[b] * uv[b];
  }
  const float a = s * block_sum<256>(dot, lds);
  for (uint32_t b = 0; b < nb; b++) yr[b * kGroup + tid] = yv[b] - a * uv[b];
}

#if defined(__CUDACC__)
// --- Native Blackwell/Ampere Tensor Core W4A8 primitives (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32) ---

struct Fq4A32 {
  uint32_t r[4];
};
struct Fq4B32 {
  int32_t r[4];
};

// Load 16 rows x 32 cols of u4 weight nibbles (from FQ4 sub-block g, 256 B) directly into m16n8k32 A-fragment layout.
__device__ inline Fq4A32 fq4_load_a32(const uint8_t* wbase_g, uint32_t g_row, uint32_t q_col) {
  const uint32_t w_off = (q_col >> 1) * 4u;
  const uint32_t w_sh = (q_col & 1u) * 4u;
  const uint8_t* p0 = wbase_g + g_row * 16u + w_off;
  const uint8_t* p1 = wbase_g + (g_row + 8u) * 16u + w_off;
  const uint32_t lo0 = *(const uint32_t*) p0;
  const uint32_t hi0 = *(const uint32_t*) (p0 + 8u);
  const uint32_t lo1 = *(const uint32_t*) p1;
  const uint32_t hi1 = *(const uint32_t*) (p1 + 8u);
  return {{(lo0 >> w_sh) & 0x0F0F0F0Fu, (lo1 >> w_sh) & 0x0F0F0F0Fu, (hi0 >> w_sh) & 0x0F0F0F0Fu,
           (hi1 >> w_sh) & 0x0F0F0F0Fu}};
}

// Two m16n8k32 instructions (n = 0..7 and n = 8..15): exact int32 dot product over 32 elements (0-ULP bit-exact).
// Uses RZ zero C-operand ("r"(0)) so ptxas emits zero CS2R setup instructions before IMMA.
__device__ inline osmos_i8 fq4_mma_u8s8_k32(Fq4A32 a, Fq4B32 b) {
  int d[8];
  const int z = 0;
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]), "r"(z));
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2]), "r"(b.r[3]), "r"(z));
  return osmos_i8{d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
}

// Exact 5-step binary-tree reduction matching wave_sum32 (xor 16 -> 8 -> 4 -> 2 -> 1) for a token held across
// lanes with fixed q = lane & 3 and g = lane >> 2 in 0..7: rows {g, g+8, 16+g, 24+g}.
__device__ inline float exact_tree_sum32_cuda(float r0, float r1, float r2, float r3) {
  const float p0 = __fadd_rn(r0, r2);
  const float p1 = __fadd_rn(r1, r3);
  float v = __fadd_rn(p0, p1);
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  return v;
}

__device__ inline float max32_g_cuda(float a, float b, float c, float d) {
  float m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
  m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16));
  m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
  m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
  return m;
}

__device__ inline float fq4_dp4a_sub_m1(uint2 ww, const int8_t* aq, const float* asx, uint32_t b, uint32_t g,
                                        uint32_t sub, float sb) {
  const uint32_t ks = g * 2u + sub;
  const int4 xv = *(const int4*) (aq + b * kGroup + ks * 16u);
  int d = 0;
  d = __dp4a((int) (ww.x & 0x0F0F0F0Fu), xv.x, d);
  d = __dp4a((int) ((ww.x >> 4) & 0x0F0F0F0Fu), xv.y, d);
  d = __dp4a((int) (ww.y & 0x0F0F0F0Fu), xv.z, d);
  d = __dp4a((int) ((ww.y >> 4) & 0x0F0F0F0Fu), xv.w, d);
  const int32_t tot = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
  return sub == 0u ? fq4_sub_accum(sb, asx[b * kSubPerBlk + g], tot) : sb;
}

// K-split M = 1 decode kernel (1 tile/CTA, KSPLIT warps compute KSPLIT consecutive 256-col blocks in parallel,
// 4-subblock prefetch + double-buffered LDS eliminates the 2nd barrier per step and overlaps warp 0's exact
// ascending-b fold with warps 1..KSPLIT-1's next-block GDDR7 loads -> 0-ULP bit-exact, STACK:0).
template <uint32_t KSPLIT>
__global__ __launch_bounds__(KSPLIT * 32, 1024 / (KSPLIT * 32)) void fq4_sudot4_cuda_m1_ks(
    MultiSpec ms, uint32_t nb, const int8_t* __restrict__ aq, const float* __restrict__ asx,
    const float* __restrict__ axsum) {
  __shared__ float sh_sb[2][KSPLIT][16], sh_d[2][KSPLIT][16], sh_dm[2][KSPLIT][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane >> 1, sub = lane & 1u;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint8_t* w = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
  float acc = 0.0f;
  uint32_t buf = 0u;

  for (uint32_t b0 = 0; b0 < nb; b0 += KSPLIT) {
    const uint32_t b = b0 + wave;
    if (b < nb) {
      const uint8_t* tb = w + (uint64_t) b * kTileBytes;
      const uint8_t* rp = tb + r * 16u + sub * 8u;
      const uint2 w0 = *(const uint2*) (rp + 0u * 256u);
      const uint2 w1 = *(const uint2*) (rp + 1u * 256u);
      const uint2 w2 = *(const uint2*) (rp + 2u * 256u);
      const uint2 w3 = *(const uint2*) (rp + 3u * 256u);
      float sb = 0.0f;
      sb = fq4_dp4a_sub_m1(w0, aq, asx, b, 0u, sub, sb);
      sb = fq4_dp4a_sub_m1(w1, aq, asx, b, 1u, sub, sb);
      sb = fq4_dp4a_sub_m1(w2, aq, asx, b, 2u, sub, sb);
      sb = fq4_dp4a_sub_m1(w3, aq, asx, b, 3u, sub, sb);
      const uint2 w4 = *(const uint2*) (rp + 4u * 256u);
      const uint2 w5 = *(const uint2*) (rp + 5u * 256u);
      const uint2 w6 = *(const uint2*) (rp + 6u * 256u);
      const uint2 w7 = *(const uint2*) (rp + 7u * 256u);
      sb = fq4_dp4a_sub_m1(w4, aq, asx, b, 4u, sub, sb);
      sb = fq4_dp4a_sub_m1(w5, aq, asx, b, 5u, sub, sb);
      sb = fq4_dp4a_sub_m1(w6, aq, asx, b, 6u, sub, sb);
      sb = fq4_dp4a_sub_m1(w7, aq, asx, b, 7u, sub, sb);
      if (sub == 0u) {
        sh_sb[buf][wave][r] = sb;
        sh_d[buf][wave][r] = *(const float*) (tb + 2048u + sd_off);
        sh_dm[buf][wave][r] = *(const float*) (tb + 2112u + sd_off);
      }
    }
    __syncthreads();
    if (wave == 0u && sub == 0u) {
#pragma unroll
      for (uint32_t w_i = 0u; w_i < KSPLIT; w_i++) {
        if (b0 + w_i < nb)
          acc = fq4_blk_finish(acc, sh_d[buf][w_i][r], sh_sb[buf][w_i][r], sh_dm[buf][w_i][r], axsum[b0 + w_i]);
      }
    }
    buf ^= 1u;
  }
  if (wave == 0u && sub == 0u) ms.y[si][ltile * kTile + r] = acc;
}

// K-split M = 2..16 native m16n8k32 verify kernel (1 tile/CTA, KSPLIT warps compute KSPLIT blocks in parallel;
// all KSPLIT warps fold independent outputs in parallel: KSPLIT=8 -> 1 output/warp (3 CTAs/SM, 10 KB LDS, STACK:0),
// KSPLIT=4 -> 2 outputs/warp (5 CTAs/SM, 5.6 KB LDS, STACK:0) -> 0-ULP bit-exact).
template <uint32_t KSPLIT, uint32_t MINB>
__global__ __launch_bounds__(KSPLIT * 32, MINB) void fq4_wmma_cuda_m16_ks(
    MultiSpec ms, uint32_t nb, uint32_t n_tok, const int8_t* __restrict__ aq, const float* __restrict__ asx,
    const float* __restrict__ axsum) {
  static_assert(KSPLIT == 4u || KSPLIT == 8u, "KSPLIT must be 4 or 8");
  __shared__ float sh_sb[KSPLIT][8][32];
  __shared__ float sh_d[KSPLIT][16], sh_dm[KSPLIT][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint8_t* wp = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = t_hi < n_tok;
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = 8u + dt1;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = dt2 < n_tok, ok3 = dt3 < n_tok;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t b0 = 0; b0 < nb; b0 += KSPLIT) {
    const uint32_t b = b0 + wave;
    if (b < nb) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      osmos_f8 sb = {};
#pragma unroll 1
      for (uint32_t g = 0; g < kSubPerBlk; g += 2u) {
        const Fq4A32 af0 = fq4_load_a32(wp + blk_off + g * 256u, g_row, q_col);
        const Fq4A32 af1 = fq4_load_a32(wp + blk_off + (g + 1u) * 256u, g_row, q_col);
        const uint32_t col0 = b * kGroup + g * 32u + 4u * q_col, col1 = col0 + 32u;
        Fq4B32 bf0, bf1;
        bf0.r[0] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col0) : 0;
        bf0.r[1] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col0 + 16u) : 0;
        bf1.r[0] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col1) : 0;
        bf1.r[1] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col1 + 16u) : 0;
        bf0.r[2] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col0) : 0;
        bf0.r[3] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col0 + 16u) : 0;
        bf1.r[2] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col1) : 0;
        bf1.r[3] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col1 + 16u) : 0;
        const osmos_i8 id0 = fq4_mma_u8s8_k32(af0, bf0);
        const float2 sx0_p = ok0 ? *(const float2*) (asx + (uint64_t) dt0 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        const float2 sx1_p = ok1 ? *(const float2*) (asx + (uint64_t) dt1 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        const float2 sx2_p = ok2 ? *(const float2*) (asx + (uint64_t) dt2 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        const float2 sx3_p = ok3 ? *(const float2*) (asx + (uint64_t) dt3 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        sb[0] = fq4_sub_accum(sb[0], sx0_p.x, id0[0]);
        sb[1] = fq4_sub_accum(sb[1], sx1_p.x, id0[1]);
        sb[2] = fq4_sub_accum(sb[2], sx0_p.x, id0[2]);
        sb[3] = fq4_sub_accum(sb[3], sx1_p.x, id0[3]);
        sb[4] = fq4_sub_accum(sb[4], sx2_p.x, id0[4]);
        sb[5] = fq4_sub_accum(sb[5], sx3_p.x, id0[5]);
        sb[6] = fq4_sub_accum(sb[6], sx2_p.x, id0[6]);
        sb[7] = fq4_sub_accum(sb[7], sx3_p.x, id0[7]);
        const osmos_i8 id1 = fq4_mma_u8s8_k32(af1, bf1);
        sb[0] = fq4_sub_accum(sb[0], sx0_p.y, id1[0]);
        sb[1] = fq4_sub_accum(sb[1], sx1_p.y, id1[1]);
        sb[2] = fq4_sub_accum(sb[2], sx0_p.y, id1[2]);
        sb[3] = fq4_sub_accum(sb[3], sx1_p.y, id1[3]);
        sb[4] = fq4_sub_accum(sb[4], sx2_p.y, id1[4]);
        sb[5] = fq4_sub_accum(sb[5], sx3_p.y, id1[5]);
        sb[6] = fq4_sub_accum(sb[6], sx2_p.y, id1[6]);
        sb[7] = fq4_sub_accum(sb[7], sx3_p.y, id1[7]);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) sh_sb[wave][j][lane] = sb[j];
      if (q_col == 0u) {
        sh_d[wave][g_row] = *(const float*) (wp + blk_off + 2048u + sd_off0);
        sh_d[wave][g_row + 8u] = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
        sh_dm[wave][g_row] = *(const float*) (wp + blk_off + 2112u + sd_off0);
        sh_dm[wave][g_row + 8u] = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
      }
    }
    __syncthreads();
    if constexpr (KSPLIT == 8u) {
      const uint32_t row_w = g_row + ((wave & 2u) ? 8u : 0u);
      const uint32_t dtw = ((wave & 4u) ? 8u : 0u) + 2u * q_col + (wave & 1u);
      if (dtw < n_tok) {
#pragma unroll
        for (uint32_t w_i = 0u; w_i < 8u; w_i++) {
          const uint32_t bw = b0 + w_i;
          if (bw >= nb) break;
          acc0 = fq4_blk_finish(acc0, sh_d[w_i][row_w], sh_sb[w_i][wave][lane], sh_dm[w_i][row_w],
                                axsum[(uint64_t) dtw * nb + bw]);
        }
      }
    } else {
      const uint32_t row_w = g_row + ((wave & 1u) ? 8u : 0u);
      const uint32_t dta = (wave & 2u) ? dt2 : dt0;
      const uint32_t dtb = dta + 1u;
      const uint32_t j0 = wave * 2u;
#pragma unroll
      for (uint32_t w_i = 0u; w_i < 4u; w_i++) {
        const uint32_t bw = b0 + w_i;
        if (bw >= nb) break;
        const float dv = sh_d[w_i][row_w], dmv = sh_dm[w_i][row_w];
        if (dta < n_tok) acc0 = fq4_blk_finish(acc0, dv, sh_sb[w_i][j0][lane], dmv, axsum[(uint64_t) dta * nb + bw]);
        if (dtb < n_tok)
          acc1 = fq4_blk_finish(acc1, dv, sh_sb[w_i][j0 + 1u][lane], dmv, axsum[(uint64_t) dtb * nb + bw]);
      }
    }
    __syncthreads();
  }
  float* y = ms.y[si];
  const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
  if constexpr (KSPLIT == 8u) {
    const uint32_t row_w = g_row + ((wave & 2u) ? 8u : 0u);
    const uint32_t dtw = ((wave & 4u) ? 8u : 0u) + 2u * q_col + (wave & 1u);
    if (dtw < n_tok) y[(uint64_t) dtw * ys + r0 + row_w] = acc0;
  } else {
    const uint32_t row_w = g_row + ((wave & 1u) ? 8u : 0u);
    const uint32_t dta = (wave & 2u) ? dt2 : dt0;
    if (dta < n_tok) y[(uint64_t) dta * ys + r0 + row_w] = acc0;
    if (dta + 1u < n_tok) y[(uint64_t) (dta + 1u) * ys + r0 + row_w] = acc1;
  }
}

// Coalesced M = 1 decode kernel (2 warps/CTA -> 2x more blocks to saturate 170 SMs; lane = r*2 + sub reads 256 B
// contiguously per sub-block with 100% cache-line utilization, 0-ULP bit-exact).
__global__ __launch_bounds__(64) void fq4_sudot4_cuda_m1(MultiSpec ms, uint32_t nb, const int8_t* __restrict__ aq,
                                                         const float* __restrict__ asx,
                                                         const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane >> 1, sub = lane & 1u;
  const uint32_t gtile = blockIdx.x * 2u + wave;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint8_t* w = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
  float acc = 0.0f;

  for (uint32_t b = 0; b < nb; b++) {
    const uint8_t* tb = w + (uint64_t) b * kTileBytes;
    float sb = 0.0f;
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t ks = g * 2u + sub;
      const uint2 ww = *(const uint2*) (tb + g * 256u + r * 16u + sub * 8u);
      const int a0 = (int) (ww.x & 0x0F0F0F0Fu);
      const int a1 = (int) ((ww.x >> 4) & 0x0F0F0F0Fu);
      const int a2 = (int) (ww.y & 0x0F0F0F0Fu);
      const int a3 = (int) ((ww.y >> 4) & 0x0F0F0F0Fu);
      const int4 xv = *(const int4*) (aq + b * kGroup + ks * 16u);
      int d = 0;
      d = __dp4a(a0, xv.x, d);
      d = __dp4a(a1, xv.y, d);
      d = __dp4a(a2, xv.z, d);
      d = __dp4a(a3, xv.w, d);
      const int32_t tot = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
      if (sub == 0u) sb = fq4_sub_accum(sb, asx[b * kSubPerBlk + g], tot);
    }
    if (sub == 0u) {
      const float d_w = *(const float*) (tb + 2048u + sd_off);
      const float dm_w = *(const float*) (tb + 2112u + sd_off);
      acc = fq4_blk_finish(acc, d_w, sb, dm_w, axsum[b]);
    }
  }
  if (sub == 0u) ms.y[si][ltile * kTile + r] = acc;
}

// Coalesced K-split-4 M = 1 split-block gate+up+SwiGLU (1 CTA of 256 threads / 8 warps per 32 output rows:
// warps 0..3 compute 4 consecutive blocks for tile 0, warps 4..7 for tile 1; double-buffered LDS removes the
// 2nd barrier per iteration and overlaps kw=1..3 next-block GDDR7 loads with kw=0 exact ascending-b fold).
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_sudot4_split_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, const int8_t* __restrict__ iaq,
    const float* __restrict__ iasx, const float* __restrict__ iaxsum, int8_t* __restrict__ oaq,
    float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
  __shared__ float sh_sbg[2][2][4][16], sh_sbu[2][2][4][16];
  __shared__ float sh_dg[2][2][4][16], sh_dmg[2][2][4][16], sh_du[2][2][4][16], sh_dmu[2][2][4][16];
  __shared__ float sw_lds[32];
  const uint32_t sub_idx = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t t_i = wave >> 2, kw = wave & 3u;
  const uint32_t r = lane >> 1, sub = lane & 1u;
  const uint32_t gtile = sub_idx * 2u + t_i;
  const uint8_t* wgp = wg + (uint64_t) gtile * in_nb * kTileBytes;
  const uint8_t* wup = wu + (uint64_t) gtile * in_nb * kTileBytes;
  const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
  float ag = 0.0f, au = 0.0f;
  uint32_t buf = 0u;

  for (uint32_t b0 = 0; b0 < in_nb; b0 += 4u) {
    const uint32_t b = b0 + kw;
    if (b < in_nb) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      const uint8_t* gp = wgp + blk_off + r * 16u + sub * 8u;
      const uint8_t* up = wup + blk_off + r * 16u + sub * 8u;
      float sbg = 0.0f, sbu = 0.0f;
#pragma unroll
      for (uint32_t g0 = 0; g0 < kSubPerBlk; g0 += 2u) {
        const uint2 wg0 = *(const uint2*) (gp + g0 * 256u);
        const uint2 wu0 = *(const uint2*) (up + g0 * 256u);
        const uint2 wg1 = *(const uint2*) (gp + (g0 + 1u) * 256u);
        const uint2 wu1 = *(const uint2*) (up + (g0 + 1u) * 256u);
        const int4 xv0 = *(const int4*) (iaq + b * kGroup + (g0 * 2u + sub) * 16u);
        const int4 xv1 = *(const int4*) (iaq + b * kGroup + ((g0 + 1u) * 2u + sub) * 16u);
        int dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
        dg0 = __dp4a((int) (wg0.x & 0x0F0F0F0Fu), xv0.x, dg0);
        dg0 = __dp4a((int) ((wg0.x >> 4) & 0x0F0F0F0Fu), xv0.y, dg0);
        dg0 = __dp4a((int) (wg0.y & 0x0F0F0F0Fu), xv0.z, dg0);
        dg0 = __dp4a((int) ((wg0.y >> 4) & 0x0F0F0F0Fu), xv0.w, dg0);
        du0 = __dp4a((int) (wu0.x & 0x0F0F0F0Fu), xv0.x, du0);
        du0 = __dp4a((int) ((wu0.x >> 4) & 0x0F0F0F0Fu), xv0.y, du0);
        du0 = __dp4a((int) (wu0.y & 0x0F0F0F0Fu), xv0.z, du0);
        du0 = __dp4a((int) ((wu0.y >> 4) & 0x0F0F0F0Fu), xv0.w, du0);
        dg1 = __dp4a((int) (wg1.x & 0x0F0F0F0Fu), xv1.x, dg1);
        dg1 = __dp4a((int) ((wg1.x >> 4) & 0x0F0F0F0Fu), xv1.y, dg1);
        dg1 = __dp4a((int) (wg1.y & 0x0F0F0F0Fu), xv1.z, dg1);
        dg1 = __dp4a((int) ((wg1.y >> 4) & 0x0F0F0F0Fu), xv1.w, dg1);
        du1 = __dp4a((int) (wu1.x & 0x0F0F0F0Fu), xv1.x, du1);
        du1 = __dp4a((int) ((wu1.x >> 4) & 0x0F0F0F0Fu), xv1.y, du1);
        du1 = __dp4a((int) (wu1.y & 0x0F0F0F0Fu), xv1.z, du1);
        du1 = __dp4a((int) ((wu1.y >> 4) & 0x0F0F0F0Fu), xv1.w, du1);
        const int32_t tg0 = dg0 + __shfl_xor_sync(0xFFFFFFFFu, dg0, 1);
        const int32_t tu0 = du0 + __shfl_xor_sync(0xFFFFFFFFu, du0, 1);
        const int32_t tg1 = dg1 + __shfl_xor_sync(0xFFFFFFFFu, dg1, 1);
        const int32_t tu1 = du1 + __shfl_xor_sync(0xFFFFFFFFu, du1, 1);
        if (sub == 0u) {
          const float2 sxp = *(const float2*) (iasx + b * kSubPerBlk + g0);
          sbg = fq4_sub_accum(sbg, sxp.x, tg0);
          sbu = fq4_sub_accum(sbu, sxp.x, tu0);
          sbg = fq4_sub_accum(sbg, sxp.y, tg1);
          sbu = fq4_sub_accum(sbu, sxp.y, tu1);
        }
      }
      if (sub == 0u) {
        sh_sbg[buf][t_i][kw][r] = sbg;
        sh_sbu[buf][t_i][kw][r] = sbu;
        sh_dg[buf][t_i][kw][r] = *(const float*) (wgp + blk_off + 2048u + sd_off);
        sh_dmg[buf][t_i][kw][r] = *(const float*) (wgp + blk_off + 2112u + sd_off);
        sh_du[buf][t_i][kw][r] = *(const float*) (wup + blk_off + 2048u + sd_off);
        sh_dmu[buf][t_i][kw][r] = *(const float*) (wup + blk_off + 2112u + sd_off);
      }
    }
    __syncthreads();
    if (kw == 0u && sub == 0u) {
#pragma unroll
      for (uint32_t w_i = 0u; w_i < 4u; w_i++) {
        if (b0 + w_i < in_nb) {
          const float xsum = iaxsum[b0 + w_i];
          ag = fq4_blk_finish(ag, sh_dg[buf][t_i][w_i][r], sh_sbg[buf][t_i][w_i][r], sh_dmg[buf][t_i][w_i][r], xsum);
          au = fq4_blk_finish(au, sh_du[buf][t_i][w_i][r], sh_sbu[buf][t_i][w_i][r], sh_dmu[buf][t_i][w_i][r], xsum);
        }
      }
    }
    buf ^= 1u;
  }
  if (kw == 0u && sub == 0u) sw_lds[t_i * 16u + r] = silu_f(ag) * au;
  __syncthreads();
  if (wave == 0u) {
    const float v = sw_lds[lane];
    const float amax = wave_max32(fabsf(v));
    const float sx = amax > 0.0f ? amax / 127.0f : 0.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    int qi = (int) rintf(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    oaq[(uint64_t) sub_idx * 32u + lane] = (int8_t) qi;
    const float wsum = wave_sum32(v);
    if (lane == 0u) {
      oasx[sub_idx] = sx;
      oaxsum_part[sub_idx] = wsum;
    }
  }
}

// Unpack 16x32 m16n8k32 A-fragment from one coalesced 64-bit load per lane across a warp (zero redundant loads,
// 2 regs/sub-block in flight -> lets all 8 sub-blocks of a 256-col block burst from GDDR7 simultaneously).
__device__ inline Fq4A32 fq4_unpack_a32_vec64(uint2 ww, uint32_t lane, uint32_t q_col) {
  const uint32_t base = lane & ~3u, w_sh = (q_col & 1u) * 4u;
  const bool hi_q = (q_col >= 2u);
  const uint32_t a0x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 0u), a0y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 0u);
  const uint32_t a1x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 1u), a1y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 1u);
  const uint32_t a2x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 2u), a2y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 2u);
  const uint32_t a3x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 3u), a3y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 3u);
  return {{((hi_q ? a0y : a0x) >> w_sh) & 0x0F0F0F0Fu, ((hi_q ? a2y : a2x) >> w_sh) & 0x0F0F0F0Fu,
           ((hi_q ? a1y : a1x) >> w_sh) & 0x0F0F0F0Fu, ((hi_q ? a3y : a3x) >> w_sh) & 0x0F0F0F0Fu}};
}

// M = 2..16 native m16n8k32 Tensor Core verify kernel for large-row matrices (e.g. lm_head): 4 warps/CTA,
// 8x coalesced 64-bit sub-block burst per block (2,048 B/warp in flight), zero LDS, zero barriers, 0-ULP exact.
__global__ __launch_bounds__(128) void fq4_wmma_cuda_m16(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                         const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                         const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = blockIdx.x * 4u + wave;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint8_t* wp = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;
  const uint32_t w_lane_off = (g_row + ((q_col >> 1) * 8u)) * 16u + (q_col & 1u) * 8u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = t_hi < n_tok;
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = 8u + dt1;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = dt2 < n_tok, ok3 = dt3 < n_tok;

  osmos_f8 acc = {};
  for (uint32_t b = 0; b < nb; b++) {
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const uint8_t* wlp = wp + blk_off + w_lane_off;
    uint2 ww[kSubPerBlk];
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) ww[g] = *(const uint2*) (wlp + g * 256u);
    osmos_f8 sb = {};
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t col = b * kGroup + g * 32u + 4u * q_col;
      Fq4B32 bf;
      bf.r[0] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col) : 0;
      bf.r[1] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col + 16u) : 0;
      bf.r[2] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col) : 0;
      bf.r[3] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col + 16u) : 0;
      const osmos_i8 id = fq4_mma_u8s8_k32(fq4_unpack_a32_vec64(ww[g], lane, q_col), bf);
      const uint32_t so = b * kSubPerBlk + g;
      const float sx0 = ok0 ? asx[(uint64_t) dt0 * ns + so] : 0.0f;
      const float sx1 = ok1 ? asx[(uint64_t) dt1 * ns + so] : 0.0f;
      const float sx2 = ok2 ? asx[(uint64_t) dt2 * ns + so] : 0.0f;
      const float sx3 = ok3 ? asx[(uint64_t) dt3 * ns + so] : 0.0f;
      sb[0] = fq4_sub_accum(sb[0], sx0, id[0]);
      sb[1] = fq4_sub_accum(sb[1], sx1, id[1]);
      sb[2] = fq4_sub_accum(sb[2], sx0, id[2]);
      sb[3] = fq4_sub_accum(sb[3], sx1, id[3]);
      sb[4] = fq4_sub_accum(sb[4], sx2, id[4]);
      sb[5] = fq4_sub_accum(sb[5], sx3, id[5]);
      sb[6] = fq4_sub_accum(sb[6], sx2, id[6]);
      sb[7] = fq4_sub_accum(sb[7], sx3, id[7]);
    }
    const float d0 = *(const float*) (wp + blk_off + 2048u + sd_off0);
    const float d1 = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
    const float dm0 = *(const float*) (wp + blk_off + 2112u + sd_off0);
    const float dm1 = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
    const float xs0 = ok0 ? axsum[(uint64_t) dt0 * nb + b] : 0.0f;
    const float xs1 = ok1 ? axsum[(uint64_t) dt1 * nb + b] : 0.0f;
    const float xs2 = ok2 ? axsum[(uint64_t) dt2 * nb + b] : 0.0f;
    const float xs3 = ok3 ? axsum[(uint64_t) dt3 * nb + b] : 0.0f;
    acc[0] = fq4_blk_finish(acc[0], d0, sb[0], dm0, xs0);
    acc[1] = fq4_blk_finish(acc[1], d0, sb[1], dm0, xs1);
    acc[2] = fq4_blk_finish(acc[2], d1, sb[2], dm1, xs0);
    acc[3] = fq4_blk_finish(acc[3], d1, sb[3], dm1, xs1);
    acc[4] = fq4_blk_finish(acc[4], d0, sb[4], dm0, xs2);
    acc[5] = fq4_blk_finish(acc[5], d0, sb[5], dm0, xs3);
    acc[6] = fq4_blk_finish(acc[6], d1, sb[6], dm1, xs2);
    acc[7] = fq4_blk_finish(acc[7], d1, sb[7], dm1, xs3);
  }
  float* y = ms.y[si];
  const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
  if (ok0) y[(uint64_t) dt0 * ys + r0 + g_row] = acc[0], y[(uint64_t) dt0 * ys + r0 + g_row + 8u] = acc[2];
  if (ok1) y[(uint64_t) dt1 * ys + r0 + g_row] = acc[1], y[(uint64_t) dt1 * ys + r0 + g_row + 8u] = acc[3];
  if (ok2) y[(uint64_t) dt2 * ys + r0 + g_row] = acc[4], y[(uint64_t) dt2 * ys + r0 + g_row + 8u] = acc[6];
  if (ok3) y[(uint64_t) dt3 * ys + r0 + g_row] = acc[5], y[(uint64_t) dt3 * ys + r0 + g_row + 8u] = acc[7];
}

// Load 16 tokens x 32 int8s from sB[cur][gi*2 .. gi*2+1][tb0 .. tb0+15] into m16n8k32 B-fragment via 1 ldmatrix.x4.
__device__ inline Fq4B32 fq4_load_b32_lds(const int4* sB_lo, const int4* sB_hi, uint32_t lane) {
  const int4* ptr = ((lane >> 3) & 1u) ? sB_hi : sB_lo;
  const uint32_t saddr = (uint32_t) __cvta_generic_to_shared(ptr + ((lane >> 4) << 3) + (lane & 7u));
  Fq4B32 b;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.r[0]), "=r"(b.r[1]), "=r"(b.r[2]), "=r"(b.r[3])
               : "r"(saddr)
               : "memory");
  return b;
}

// Double-buffered B-in-LDS native m16n8k32 Tensor Core prefill kernel (0-spill, 0-ULP bit-exact).
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_wmma_blds_cuda(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                          const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                          const float* __restrict__ axsum) {
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 2];
      float sXs[2][BN + 2];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;

  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  const uint8_t* wp = si >= 0 ? ms.w[si] + (uint64_t) ltile * nb * kTileBytes : nullptr;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;

  const uint32_t n_stages = nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * KS)) {
      const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
      sh.k.sB[0][kk][t_cta] =
          (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + kk * 16u) : make_int4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb] : 0.0f;
    }
  }
  __syncthreads();

  osmos_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    Fq4A32 af_all[GSTEP];
    float d0 = 0.0f, d1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
    if (wp) {
      const uint8_t* wbase = wp + blk_off + g0 * 256u;
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) af_all[gi] = fq4_load_a32(wbase + gi * 256u, g_row, q_col);
      if (is_blk_end) {
        d0 = *(const float*) (wp + blk_off + 2048u + sd_off0);
        d1 = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
        dm0 = *(const float*) (wp + blk_off + 2112u + sd_off0);
        dm1 = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
      }
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) {
          const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
          p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + ncol0 + kk * 16u)
                                           : make_int4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb + nb_] : 0.0f;
      }
    }

    if (wp) {
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
        const Fq4A32 af = af_all[gi];
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          const uint32_t tb0 = (uint32_t) rn * kTile;
          const Fq4B32 bf = fq4_load_b32_lds(&sh.k.sB[cur][gi * 2u][tb0], &sh.k.sB[cur][gi * 2u + 1u][tb0], lane);
          const osmos_i8 id = fq4_mma_u8s8_k32(af, bf);
          const float2 sx01 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 2u * q_col];
          const float2 sx23 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 8u + 2u * q_col];
          sb[rn][0] = fmaf(sx01.x, (float) id[0], sb[rn][0]);
          sb[rn][1] = fmaf(sx01.y, (float) id[1], sb[rn][1]);
          sb[rn][2] = fmaf(sx01.x, (float) id[2], sb[rn][2]);
          sb[rn][3] = fmaf(sx01.y, (float) id[3], sb[rn][3]);
          sb[rn][4] = fmaf(sx23.x, (float) id[4], sb[rn][4]);
          sb[rn][5] = fmaf(sx23.y, (float) id[5], sb[rn][5]);
          sb[rn][6] = fmaf(sx23.x, (float) id[6], sb[rn][6]);
          sb[rn][7] = fmaf(sx23.y, (float) id[7], sb[rn][7]);
        }
      }
      if (is_blk_end) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          const uint32_t tb0 = (uint32_t) rn * kTile;
          const float2 xs01 = *(const float2*) &sh.k.sXs[cur][tb0 + 2u * q_col];
          const float2 xs23 = *(const float2*) &sh.k.sXs[cur][tb0 + 8u + 2u * q_col];
          acc[rn][0] = fq4_blk_finish(acc[rn][0], d0, sb[rn][0], dm0, xs01.x), sb[rn][0] = 0.0f;
          acc[rn][1] = fq4_blk_finish(acc[rn][1], d0, sb[rn][1], dm0, xs01.y), sb[rn][1] = 0.0f;
          acc[rn][2] = fq4_blk_finish(acc[rn][2], d1, sb[rn][2], dm1, xs01.x), sb[rn][2] = 0.0f;
          acc[rn][3] = fq4_blk_finish(acc[rn][3], d1, sb[rn][3], dm1, xs01.y), sb[rn][3] = 0.0f;
          acc[rn][4] = fq4_blk_finish(acc[rn][4], d0, sb[rn][4], dm0, xs23.x), sb[rn][4] = 0.0f;
          acc[rn][5] = fq4_blk_finish(acc[rn][5], d0, sb[rn][5], dm0, xs23.y), sb[rn][5] = 0.0f;
          acc[rn][6] = fq4_blk_finish(acc[rn][6], d1, sb[rn][6], dm1, xs23.x), sb[rn][6] = 0.0f;
          acc[rn][7] = fq4_blk_finish(acc[rn][7], d1, sb[rn][7], dm1, xs23.y), sb[rn][7] = 0.0f;
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  uint32_t ltile0 = 0;
  const int si0 = find_slice(ms, bx * 8u, ltile0);
  const bool single_slice =
      (si0 >= 0) && (bx * 8u >= ms.tile_base[si0]) &&
      (bx * 8u + 8u <= ms.tile_end[si0] || (uint32_t) (si0 + 1) == ms.n_out);
  const bool coal_ok = single_slice && ((uintptr_t) ms.y[si0] % 16u == 0u) && ((ms.ys[si0] & 3u) == 0u);

  if (coal_ok) {
    float* y = ms.y[si0];
    const uint32_t ys = ms.ys[si0], cta_r0 = ltile0 * kTile;
    const uint32_t cta_tiles = (ms.tile_end[si0] - bx * 8u) < 8u ? (ms.tile_end[si0] - bx * 8u) : 8u;
    const uint32_t vec4_rows = (cta_tiles * kTile) >> 2;
    __syncthreads();
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      if (si == si0) {
        const uint32_t wr0 = wave * 16u + g_row;
        sh.out[2u * q_col][wr0] = acc[rn][0];
        sh.out[2u * q_col + 1u][wr0] = acc[rn][1];
        sh.out[2u * q_col][wr0 + 8u] = acc[rn][2];
        sh.out[2u * q_col + 1u][wr0 + 8u] = acc[rn][3];
        sh.out[8u + 2u * q_col][wr0] = acc[rn][4];
        sh.out[8u + 2u * q_col + 1u][wr0] = acc[rn][5];
        sh.out[8u + 2u * q_col][wr0 + 8u] = acc[rn][6];
        sh.out[8u + 2u * q_col + 1u][wr0 + 8u] = acc[rn][7];
      }
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0; k < 2u; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t lt = idx >> 5, col4 = idx & 31u;
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lt;
        if ((full_n || gt < n_tok) && col4 < vec4_rows)
          *(float4*) (y + (uint64_t) gt * ys + cta_r0 + col4 * 4u) = *(const float4*) &sh.out[lt][col4 * 4u];
      }
      __syncthreads();
    }
  } else if (si >= 0) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t dt[4] = {tok_cta + (uint32_t) rn * kTile + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 2u * q_col + 1u,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col + 1u};
      if (full_n || dt[0] < n_tok)
        y[(uint64_t) dt[0] * ys + r0 + g_row] = acc[rn][0], y[(uint64_t) dt[0] * ys + r0 + g_row + 8u] = acc[rn][2];
      if (full_n || dt[1] < n_tok)
        y[(uint64_t) dt[1] * ys + r0 + g_row] = acc[rn][1], y[(uint64_t) dt[1] * ys + r0 + g_row + 8u] = acc[rn][3];
      if (full_n || dt[2] < n_tok)
        y[(uint64_t) dt[2] * ys + r0 + g_row] = acc[rn][4], y[(uint64_t) dt[2] * ys + r0 + g_row + 8u] = acc[rn][6];
      if (full_n || dt[3] < n_tok)
        y[(uint64_t) dt[3] * ys + r0 + g_row] = acc[rn][5], y[(uint64_t) dt[3] * ys + r0 + g_row + 8u] = acc[rn][7];
    }
  }
}

// 1-pass Split-Wave Gate+Up+SwiGLU with native m16n8k32 Tensor Cores (0-spill, RN=1 verify, RN=2/4 prefill).
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_split_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 2];
      float sXs[2][BN + 2];
    } k;
    struct {
      float up[4][32][8];
      float sw_odd[2][32][8];
    } e;
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t is_up = wave >> 2, local_w = wave & 3u;
  const uint32_t gtile = bx * 4u + local_w;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wp = (is_up ? wu : wg) + (uint64_t) gtile * in_nb * kTileBytes;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;

  const uint32_t n_stages = in_nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * KS)) {
      const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
      sh.k.sB[0][kk][t_cta] =
          (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + kk * 16u) : make_int4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb] : 0.0f;
    }
  }
  __syncthreads();

  osmos_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    Fq4A32 af_all[GSTEP];
    float d0 = 0.0f, d1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
    const uint8_t* wbase = wp + blk_off + g0 * 256u;
#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) af_all[gi] = fq4_load_a32(wbase + gi * 256u, g_row, q_col);
    if (is_blk_end) {
      d0 = *(const float*) (wp + blk_off + 2048u + sd_off0);
      d1 = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
      dm0 = *(const float*) (wp + blk_off + 2112u + sd_off0);
      dm1 = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) {
          const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
          p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + ncol0 + kk * 16u)
                                           : make_int4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb + nb_] : 0.0f;
      }
    }

#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
      const Fq4A32 af = af_all[gi];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (uint32_t) rn * kTile;
        const Fq4B32 bf = fq4_load_b32_lds(&sh.k.sB[cur][gi * 2u][tb0], &sh.k.sB[cur][gi * 2u + 1u][tb0], lane);
        const osmos_i8 id = fq4_mma_u8s8_k32(af, bf);
        const float2 sx01 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 2u * q_col];
        const float2 sx23 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 8u + 2u * q_col];
        sb[rn][0] = fmaf(sx01.x, (float) id[0], sb[rn][0]);
        sb[rn][1] = fmaf(sx01.y, (float) id[1], sb[rn][1]);
        sb[rn][2] = fmaf(sx01.x, (float) id[2], sb[rn][2]);
        sb[rn][3] = fmaf(sx01.y, (float) id[3], sb[rn][3]);
        sb[rn][4] = fmaf(sx23.x, (float) id[4], sb[rn][4]);
        sb[rn][5] = fmaf(sx23.y, (float) id[5], sb[rn][5]);
        sb[rn][6] = fmaf(sx23.x, (float) id[6], sb[rn][6]);
        sb[rn][7] = fmaf(sx23.y, (float) id[7], sb[rn][7]);
      }
    }

    if (is_blk_end) {
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (uint32_t) rn * kTile;
        const float2 xs01 = *(const float2*) &sh.k.sXs[cur][tb0 + 2u * q_col];
        const float2 xs23 = *(const float2*) &sh.k.sXs[cur][tb0 + 8u + 2u * q_col];
        acc[rn][0] = fq4_blk_finish(acc[rn][0], d0, sb[rn][0], dm0, xs01.x), sb[rn][0] = 0.0f;
        acc[rn][1] = fq4_blk_finish(acc[rn][1], d0, sb[rn][1], dm0, xs01.y), sb[rn][1] = 0.0f;
        acc[rn][2] = fq4_blk_finish(acc[rn][2], d1, sb[rn][2], dm1, xs01.x), sb[rn][2] = 0.0f;
        acc[rn][3] = fq4_blk_finish(acc[rn][3], d1, sb[rn][3], dm1, xs01.y), sb[rn][3] = 0.0f;
        acc[rn][4] = fq4_blk_finish(acc[rn][4], d0, sb[rn][4], dm0, xs23.x), sb[rn][4] = 0.0f;
        acc[rn][5] = fq4_blk_finish(acc[rn][5], d0, sb[rn][5], dm0, xs23.y), sb[rn][5] = 0.0f;
        acc[rn][6] = fq4_blk_finish(acc[rn][6], d1, sb[rn][6], dm1, xs23.x), sb[rn][6] = 0.0f;
        acc[rn][7] = fq4_blk_finish(acc[rn][7], d1, sb[rn][7], dm1, xs23.y), sb[rn][7] = 0.0f;
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    if (is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sh.e.up[local_w][lane][j] = acc[rn][j];
    }
    __syncthreads();
    float sw[8];
    if (!is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sw[j] = silu_f(acc[rn][j]) * sh.e.up[local_w][lane][j];
      if (local_w & 1u) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.e.sw_odd[local_w >> 1][lane][j] = sw[j];
      }
    }
    __syncthreads();
    if (!is_up && !(local_w & 1u)) {
      const uint32_t pair = local_w >> 1;
      const uint32_t sub_idx = bx * 2u + pair;
      float sw1[8];
#pragma unroll
      for (int j = 0; j < 8; j++) sw1[j] = sh.e.sw_odd[pair][lane][j];
      const uint32_t dt[4] = {tok_cta + (uint32_t) rn * kTile + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 2u * q_col + 1u,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col + 1u};
      const int ia[4] = {0, 1, 4, 5}, ib[4] = {2, 3, 6, 7};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float r0 = sw[ia[e]], r1 = sw[ib[e]], r2 = sw1[ia[e]], r3 = sw1[ib[e]];
        const float am = max32_g_cuda(r0, r1, r2, r3);
        const float wsum = exact_tree_sum32_cuda(r0, r1, r2, r3);
        if (full_n || dt[e] < n_tok) {
          const float sx = am > 0.0f ? am / 127.0f : 0.0f;
          const float inv = am > 0.0f ? 127.0f / am : 0.0f;
          auto qclip = [&](float v) -> int8_t {
            int qi = (int) rintf(v * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            return (int8_t) qi;
          };
          int8_t* qdst = oaq + (uint64_t) dt[e] * out_cols + (uint64_t) sub_idx * 32u;
          qdst[g_row] = qclip(r0);
          qdst[8u + g_row] = qclip(r1);
          qdst[16u + g_row] = qclip(r2);
          qdst[24u + g_row] = qclip(r3);
          if (g_row == 0u) {
            oasx[(uint64_t) dt[e] * out_ns + sub_idx] = sx;
            oaxsum_part[(uint64_t) dt[e] * out_ns + sub_idx] = wsum;
          }
        }
      }
    }
    __syncthreads();
  }
}

// --- Blackwell (sm_120a) Warp-Specialized TMA 1D Bulk Prefill Kernels (0-spill, 0-ULP bit-exact) ---
// Pre-packs activations [n_tok, cols] into stage-blocked BULK_B layout (pad_n = align128(n_tok), zero-padded tails)
// so a single producer warp (40 regs, elect_one_sync) issues hardware UBLKCP.S.G bulk copies into a 2-stage SMEM ring
// while 8 consumer warps (2x4, RM=4, RN=2, 232 regs, 128x128 CTA) execute native u8.s8 IMMA with zero K-loop barriers.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ inline uint32_t fq4_to_smem(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ inline uint64_t fq4_to_glob(const void* p) {
  uint64_t g;
  asm("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(p));
  return g;
}

__device__ inline bool fq4_elect_one_sync() {
  uint32_t pred = 0;
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xFFFFFFFF;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(pred));
  return pred != 0u;
}

__device__ inline void fq4_fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ inline void fq4_fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ inline void fq4_mbar_init(uint64_t* mbar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(fq4_to_smem(mbar)), "r"(count) : "memory");
}

__device__ inline void fq4_mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(fq4_to_smem(mbar)), "r"(tx) : "memory");
}

__device__ inline void fq4_mbar_arrive(uint64_t* mbar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(fq4_to_smem(mbar)) : "memory");
}

__device__ inline void fq4_mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra LAB_W_%=;\n}\n"
               :: "r"(fq4_to_smem(mbar)), "r"(phase) : "memory");
}

__device__ inline void fq4_cp_bulk_g(void* dst, uint64_t src, uint32_t bytes, uint64_t* mbar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(fq4_to_smem(dst)), "l"(src), "r"(bytes), "r"(fq4_to_smem(mbar)) : "memory");
}

template <int N>
__device__ inline void fq4_reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}

template <int N>
__device__ inline void fq4_reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}

// Single-base offset ldmatrix.x4: prevents LLVM LICM from hoisting 16 SMEM pointers across the K-loop (keeps STACK:0).
__device__ inline Fq4B32 fq4_load_b32_off(uint32_t sB_base, uint32_t off) {
  Fq4B32 b;
  asm volatile("{\n.reg .u32 A;\nadd.u32 A, %4, %5;\nldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [A];\n}\n"
               : "=r"(b.r[0]), "=r"(b.r[1]), "=r"(b.r[2]), "=r"(b.r[3])
               : "r"(sB_base), "r"(off)
               : "memory");
  return b;
}
#endif

__global__ __launch_bounds__(256) void fq4_pack_bulk_b_cuda(const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                            const float* __restrict__ axsum, int4* __restrict__ aqB,
                                                            float* __restrict__ asxB, float* __restrict__ axsumB,
                                                            uint32_t nb, uint32_t n_tok, uint32_t pad_n) {
  __shared__ int4 sh_q[32][17];
  __shared__ float sh_sx[32][9];
  const uint32_t b = blockIdx.x, tok0 = blockIdx.y * 32u, tid = threadIdx.x;
  const uint32_t by = tok0 >> 7, t_in_bn = tok0 & 127u, n_bn = pad_n >> 7;
  const uint32_t cols16 = nb * 16u, ns = nb * kSubPerBlk;
  const int4* aq16 = (const int4*) aq;
#pragma unroll
  for (uint32_t i = 0; i < 2u; i++) {
    const uint32_t idx = tid + i * 256u, t = idx >> 4, kk = idx & 15u, gt = tok0 + t;
    sh_q[t][kk] = gt < n_tok ? aq16[(uint64_t) gt * cols16 + b * 16u + kk] : make_int4(0, 0, 0, 0);
  }
  {
    const uint32_t t = tid >> 3, g = tid & 7u, gt = tok0 + t;
    sh_sx[t][g] = gt < n_tok ? asx[(uint64_t) gt * ns + b * kSubPerBlk + g] : 0.0f;
  }
  if (tid < 32u) {
    const uint32_t gt = tok0 + tid;
    axsumB[(uint64_t) b * pad_n + tok0 + tid] = gt < n_tok ? axsum[(uint64_t) gt * nb + b] : 0.0f;
  }
  __syncthreads();
#pragma unroll
  for (uint32_t i = 0; i < 2u; i++) {
    const uint32_t idx = tid + i * 256u, kk = idx >> 5, t = idx & 31u;
    const uint32_t st_i = b * 2u + (kk >> 3), kk8 = kk & 7u;
    aqB[(((uint64_t) st_i * n_bn + by) * 8u + kk8) * 128u + t_in_bn + t] = sh_q[t][kk];
  }
  {
    const uint32_t g = tid >> 5, t = tid & 31u;
    const uint32_t st_i = b * 2u + (g >> 2), g4 = g & 3u;
    asxB[(((uint64_t) st_i * n_bn + by) * 4u + g4) * 128u + t_in_bn + t] = sh_sx[t][g];
  }
}

struct alignas(128) Fq4Stage128 {
  alignas(16) uint8_t sA[8][1024];
  alignas(16) int4 sB[8][128];
  alignas(16) float sD[8][32];
  alignas(16) float sSx[4][128];
  alignas(16) float sXs[128];
};

struct alignas(128) Fq4TmaMatShmem {
  Fq4Stage128 st[2];
  alignas(8) uint64_t full_mbar[2];
  alignas(8) uint64_t empty_mbar[2];
};

struct alignas(128) Fq4TmaGuShmem {
  union {
    Fq4Stage128 st[2];
    struct {
      float gu[2][4][4][2][32][8];  // 64 KB
      uint8_t qbuf[8][4][32];       // 1 KB
    } e;
  };
  alignas(8) uint64_t full_mbar[2];
  alignas(8) uint64_t empty_mbar[2];
};

template <int SWIZ>
__global__ __launch_bounds__(384, 1) void fq4_wmma_tma_ws_cuda(
    MultiSpec ms, uint32_t nb, uint32_t n_tok, uint32_t pad_n, const int4* __restrict__ aqB,
    const float* __restrict__ asxB, const float* __restrict__ axsumB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int RM = 4, RN = 2, MTILES = 8, BN = 128;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Fq4TmaMatShmem& sh = *reinterpret_cast<Fq4TmaMatShmem*>(smem_raw);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  if (tid == 0u) {
    fq4_mbar_init(&sh.full_mbar[0], 1u);
    fq4_mbar_init(&sh.empty_mbar[0], 256u);
    fq4_mbar_init(&sh.full_mbar[1], 1u);
    fq4_mbar_init(&sh.empty_mbar[1], 256u);
    fq4_fence_mbar_init();
  }
  __syncthreads();

  if (wave >= 8u) {
    fq4_reg_dealloc<40>();
    if (wave == 8u && fq4_elect_one_sync()) {
      uint32_t bx = blockIdx.x, by = blockIdx.y;
      swizzle_cta<SWIZ>(bx, by);
      const uint32_t tile_cta = bx * MTILES, tok_cta = by * BN, n_bn = pad_n >> 7;
      const uint64_t tile_stride = (uint64_t) nb * kTileBytes, pad_n_4 = (uint64_t) pad_n * 4ull;
      const uint64_t aq_g = fq4_to_glob(aqB), sx_g = fq4_to_glob(asxB), xs_g = fq4_to_glob(axsumB);
      uint64_t w_tile_g[MTILES];
#pragma unroll
      for (int mt = 0; mt < MTILES; mt++) {
        uint32_t lt = 0;
        const int si = find_slice(ms, tile_cta + (uint32_t) mt, lt);
        w_tile_g[mt] = si >= 0 ? (fq4_to_glob(ms.w[si]) + (uint64_t) lt * tile_stride) : 0ull;
      }
      const uint32_t n_stages = nb * 2u;
      int slot = 0;
      uint32_t empty_phase = 1u;
      for (uint32_t st_i = 0; st_i < n_stages; st_i++) {
        if (st_i >= 2u) fq4_mbar_wait_parity(&sh.empty_mbar[slot], empty_phase);
        const uint32_t b = st_i >> 1, half = st_i & 1u, g0 = half * 4u;
        const uint64_t blk_off = (uint64_t) b * kTileBytes;
        Fq4Stage128& dst = sh.st[slot];
        uint32_t tx = 0;
#pragma unroll
        for (int mt = 0; mt < MTILES; mt++) {
          if (w_tile_g[mt]) {
            fq4_cp_bulk_g(dst.sA[mt], w_tile_g[mt] + blk_off + (uint64_t) g0 * 256ull, 1024u, &sh.full_mbar[slot]);
            tx += 1024u;
          }
        }
        const uint64_t sb_idx = (uint64_t) st_i * n_bn + by;
        fq4_cp_bulk_g(dst.sB[0], aq_g + sb_idx * 16384ull, 16384u, &sh.full_mbar[slot]);
        fq4_cp_bulk_g(dst.sSx[0], sx_g + sb_idx * 2048ull, 2048u, &sh.full_mbar[slot]);
        tx += 18432u;
        if (half) {
          fq4_cp_bulk_g(dst.sXs, xs_g + (uint64_t) b * pad_n_4 + (uint64_t) tok_cta * 4ull, 512u, &sh.full_mbar[slot]);
          tx += 512u;
#pragma unroll
          for (int mt = 0; mt < MTILES; mt++) {
            if (w_tile_g[mt]) {
              fq4_cp_bulk_g(dst.sD[mt], w_tile_g[mt] + blk_off + 2048ull, 128u, &sh.full_mbar[slot]);
              tx += 128u;
            }
          }
        }
        fq4_mbar_arrive_expect_tx(&sh.full_mbar[slot], tx);
        if (++slot == 2) {
          slot = 0;
          empty_phase ^= 1u;
        }
      }
    }
    return;
  }

  fq4_reg_alloc<232>();
  const uint32_t wr = wave >> 2, wc = wave & 3u, g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t sB0_base = fq4_to_smem(&sh.st[0].sB[(lane >> 3) & 1u][wc * 32u + ((lane >> 4) << 3) + (lane & 7u)]);
  const uint32_t tb_wc = wc * 32u + 2u * q_col;
  osmos_f8 acc[RM][RN] = {}, sb[RM][RN] = {};

  uint32_t phase = 0u;
  for (uint32_t b = 0; b < nb; b++) {
    fq4_mbar_wait_parity(&sh.full_mbar[0], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[0].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t off_n = tb_wc + (uint32_t) rn * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[0].sSx[gi][off_n];
        const float2 sx23 = *(const float2*) &sh.st[0].sSx[gi][off_n + 8u];
#pragma unroll
        for (int rm = 0; rm < RM; rm++) {
          const osmos_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
          sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
          sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
          sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
          sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
          sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
          sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
          sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
          sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
        }
      }
    }
    // All 256 consumer threads arrive on empty_mbar after fencing generic-proxy LDS/LDSM; the always-true uniform
    // if (n_tok) preserves an LLVM BB boundary between stages so ptxas stays STACK:0 at 232 dynamic regs.
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[0]);

    fq4_mbar_wait_parity(&sh.full_mbar[1], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[1].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t off_n = tb_wc + (uint32_t) rn * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, (uint32_t) sizeof(Fq4Stage128) + gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[1].sSx[gi][off_n];
        const float2 sx23 = *(const float2*) &sh.st[1].sSx[gi][off_n + 8u];
        if (gi == 3u) {
          const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1));
          const float2 xs01 = *(const float2*) &sh.st[1].sXs[off_n];
          const float2 xs23 = *(const float2*) &sh.st[1].sXs[off_n + 8u];
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const osmos_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            const uint32_t mt = wr * RM + rm;
            const float d0 = sh.st[1].sD[mt][sd_off0], d1 = sh.st[1].sD[mt][sd_off0 + 4u];
            const float dm0 = sh.st[1].sD[mt][16u + sd_off0], dm1 = sh.st[1].sD[mt][16u + sd_off0 + 4u];
            acc[rm][rn][0] = fq4_blk_finish(acc[rm][rn][0], d0, fmaf(sx01.x, (float) id[0], sb[rm][rn][0]), dm0, xs01.x), sb[rm][rn][0] = 0.0f;
            acc[rm][rn][1] = fq4_blk_finish(acc[rm][rn][1], d0, fmaf(sx01.y, (float) id[1], sb[rm][rn][1]), dm0, xs01.y), sb[rm][rn][1] = 0.0f;
            acc[rm][rn][2] = fq4_blk_finish(acc[rm][rn][2], d1, fmaf(sx01.x, (float) id[2], sb[rm][rn][2]), dm1, xs01.x), sb[rm][rn][2] = 0.0f;
            acc[rm][rn][3] = fq4_blk_finish(acc[rm][rn][3], d1, fmaf(sx01.y, (float) id[3], sb[rm][rn][3]), dm1, xs01.y), sb[rm][rn][3] = 0.0f;
            acc[rm][rn][4] = fq4_blk_finish(acc[rm][rn][4], d0, fmaf(sx23.x, (float) id[4], sb[rm][rn][4]), dm0, xs23.x), sb[rm][rn][4] = 0.0f;
            acc[rm][rn][5] = fq4_blk_finish(acc[rm][rn][5], d0, fmaf(sx23.y, (float) id[5], sb[rm][rn][5]), dm0, xs23.y), sb[rm][rn][5] = 0.0f;
            acc[rm][rn][6] = fq4_blk_finish(acc[rm][rn][6], d1, fmaf(sx23.x, (float) id[6], sb[rm][rn][6]), dm1, xs23.x), sb[rm][rn][6] = 0.0f;
            acc[rm][rn][7] = fq4_blk_finish(acc[rm][rn][7], d1, fmaf(sx23.y, (float) id[7], sb[rm][rn][7]), dm1, xs23.y), sb[rm][rn][7] = 0.0f;
          }
        } else {
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const osmos_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
            sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
            sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
            sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
            sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
            sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
            sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
            sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
          }
        }
      }
    }
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[1]);
    phase ^= 1u;
  }

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tile_cta = bx * MTILES, tok_cta = by * BN;
  const uint32_t e_wave = threadIdx.x >> 5, e_lane = threadIdx.x & 31u;
  const uint32_t e_wr = e_wave >> 2, e_wc = e_wave & 3u, e_gr = e_lane >> 2, e_qc = e_lane & 3u;
#pragma unroll
  for (int rm = 0; rm < RM; rm++) {
    uint32_t ltile = 0;
    const int si = find_slice(ms, tile_cta + e_wr * RM + (uint32_t) rm, ltile);
    if (si < 0) continue;
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t tb0 = tok_cta + (e_wc * RN + rn) * 16u;
      const uint32_t dt[4] = {tb0 + 2u * e_qc, tb0 + 2u * e_qc + 1u, tb0 + 8u + 2u * e_qc, tb0 + 8u + 2u * e_qc + 1u};
      if (dt[0] < n_tok) y[(uint64_t) dt[0] * ys + r0 + e_gr] = acc[rm][rn][0], y[(uint64_t) dt[0] * ys + r0 + e_gr + 8u] = acc[rm][rn][2];
      if (dt[1] < n_tok) y[(uint64_t) dt[1] * ys + r0 + e_gr] = acc[rm][rn][1], y[(uint64_t) dt[1] * ys + r0 + e_gr + 8u] = acc[rm][rn][3];
      if (dt[2] < n_tok) y[(uint64_t) dt[2] * ys + r0 + e_gr] = acc[rm][rn][4], y[(uint64_t) dt[2] * ys + r0 + e_gr + 8u] = acc[rm][rn][6];
      if (dt[3] < n_tok) y[(uint64_t) dt[3] * ys + r0 + e_gr] = acc[rm][rn][5], y[(uint64_t) dt[3] * ys + r0 + e_gr + 8u] = acc[rm][rn][7];
    }
  }
#else
  (void) ms;
  (void) nb;
  (void) n_tok;
  (void) pad_n;
  (void) aqB;
  (void) asxB;
  (void) axsumB;
#endif
}

template <int SWIZ>
__global__ __launch_bounds__(384, 1) void fq4_gate_up_swiglu_tma_ws_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    uint32_t pad_n, const int4* __restrict__ iaqB, const float* __restrict__ iasxB, const float* __restrict__ iaxsumB,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int RM = 4, RN = 2, BN = 128;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Fq4TmaGuShmem& sh = *reinterpret_cast<Fq4TmaGuShmem*>(smem_raw);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  if (tid == 0u) {
    fq4_mbar_init(&sh.full_mbar[0], 1u);
    fq4_mbar_init(&sh.empty_mbar[0], 256u);
    fq4_mbar_init(&sh.full_mbar[1], 1u);
    fq4_mbar_init(&sh.empty_mbar[1], 256u);
    fq4_fence_mbar_init();
  }
  __syncthreads();

  if (wave >= 8u) {
    fq4_reg_dealloc<40>();
    if (wave == 8u && fq4_elect_one_sync()) {
      uint32_t bx = blockIdx.x, by = blockIdx.y;
      swizzle_cta<SWIZ>(bx, by);
      const uint32_t tile_cta = bx * 4u, tok_cta = by * BN, n_bn = pad_n >> 7;
      const uint64_t wg_g = fq4_to_glob(wg), wu_g = fq4_to_glob(wu);
      const uint64_t aq_g = fq4_to_glob(iaqB), sx_g = fq4_to_glob(iasxB), xs_g = fq4_to_glob(iaxsumB);
      const uint64_t tile_stride = (uint64_t) in_nb * kTileBytes, pad_n_4 = (uint64_t) pad_n * 4ull;
      const uint32_t n_stages = in_nb * 2u;
      int slot = 0;
      uint32_t empty_phase = 1u;
      for (uint32_t st_i = 0; st_i < n_stages; st_i++) {
        if (st_i >= 2u) fq4_mbar_wait_parity(&sh.empty_mbar[slot], empty_phase);
        const uint32_t b = st_i >> 1, half = st_i & 1u, g0 = half * 4u;
        const uint64_t blk_off = (uint64_t) b * kTileBytes;
        Fq4Stage128& dst = sh.st[slot];
        uint32_t tx = 0;
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
          const uint64_t toff = (uint64_t) (tile_cta + (uint32_t) mt) * tile_stride + blk_off + (uint64_t) g0 * 256ull;
          fq4_cp_bulk_g(dst.sA[mt], wg_g + toff, 1024u, &sh.full_mbar[slot]);
          fq4_cp_bulk_g(dst.sA[mt + 4], wu_g + toff, 1024u, &sh.full_mbar[slot]);
          tx += 2048u;
        }
        const uint64_t sb_idx = (uint64_t) st_i * n_bn + by;
        fq4_cp_bulk_g(dst.sB[0], aq_g + sb_idx * 16384ull, 16384u, &sh.full_mbar[slot]);
        fq4_cp_bulk_g(dst.sSx[0], sx_g + sb_idx * 2048ull, 2048u, &sh.full_mbar[slot]);
        tx += 18432u;
        if (half) {
          fq4_cp_bulk_g(dst.sXs, xs_g + (uint64_t) b * pad_n_4 + (uint64_t) tok_cta * 4ull, 512u, &sh.full_mbar[slot]);
          tx += 512u;
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            const uint64_t toff = (uint64_t) (tile_cta + (uint32_t) mt) * tile_stride + blk_off + 2048ull;
            fq4_cp_bulk_g(dst.sD[mt], wg_g + toff, 128u, &sh.full_mbar[slot]);
            fq4_cp_bulk_g(dst.sD[mt + 4], wu_g + toff, 128u, &sh.full_mbar[slot]);
            tx += 256u;
          }
        }
        fq4_mbar_arrive_expect_tx(&sh.full_mbar[slot], tx);
        if (++slot == 2) {
          slot = 0;
          empty_phase ^= 1u;
        }
      }
    }
    return;
  }

  fq4_reg_alloc<232>();
  const uint32_t wr = wave >> 2, wc = wave & 3u, g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1));
  const uint32_t sB0_base = fq4_to_smem(&sh.st[0].sB[(lane >> 3) & 1u][wc * 32u + ((lane >> 4) << 3) + (lane & 7u)]);
  osmos_f8 acc[RM][RN] = {}, sb[RM][RN] = {};

  uint32_t phase = 0u;
  for (uint32_t b = 0; b < in_nb; b++) {
    fq4_mbar_wait_parity(&sh.full_mbar[0], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[0].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (wc * RN + rn) * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[0].sSx[gi][tb0 + 2u * q_col];
        const float2 sx23 = *(const float2*) &sh.st[0].sSx[gi][tb0 + 8u + 2u * q_col];
#pragma unroll
        for (int rm = 0; rm < RM; rm++) {
          const osmos_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
          sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
          sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
          sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
          sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
          sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
          sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
          sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
          sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
        }
      }
    }
    // All 256 consumer threads arrive on empty_mbar after fencing generic-proxy LDS/LDSM; the always-true uniform
    // if (n_tok) preserves an LLVM BB boundary between stages so ptxas stays STACK:0 at 232 dynamic regs.
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[0]);

    fq4_mbar_wait_parity(&sh.full_mbar[1], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[1].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (wc * RN + rn) * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, (uint32_t) sizeof(Fq4Stage128) + gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[1].sSx[gi][tb0 + 2u * q_col];
        const float2 sx23 = *(const float2*) &sh.st[1].sSx[gi][tb0 + 8u + 2u * q_col];
        if (gi == 3u) {
          const float2 xs01 = *(const float2*) &sh.st[1].sXs[tb0 + 2u * q_col];
          const float2 xs23 = *(const float2*) &sh.st[1].sXs[tb0 + 8u + 2u * q_col];
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const osmos_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            const uint32_t mt = wr * RM + rm;
            const float d0 = sh.st[1].sD[mt][sd_off0], d1 = sh.st[1].sD[mt][sd_off0 + 4u];
            const float dm0 = sh.st[1].sD[mt][16u + sd_off0], dm1 = sh.st[1].sD[mt][16u + sd_off0 + 4u];
            acc[rm][rn][0] = fq4_blk_finish(acc[rm][rn][0], d0, fmaf(sx01.x, (float) id[0], sb[rm][rn][0]), dm0, xs01.x), sb[rm][rn][0] = 0.0f;
            acc[rm][rn][1] = fq4_blk_finish(acc[rm][rn][1], d0, fmaf(sx01.y, (float) id[1], sb[rm][rn][1]), dm0, xs01.y), sb[rm][rn][1] = 0.0f;
            acc[rm][rn][2] = fq4_blk_finish(acc[rm][rn][2], d1, fmaf(sx01.x, (float) id[2], sb[rm][rn][2]), dm1, xs01.x), sb[rm][rn][2] = 0.0f;
            acc[rm][rn][3] = fq4_blk_finish(acc[rm][rn][3], d1, fmaf(sx01.y, (float) id[3], sb[rm][rn][3]), dm1, xs01.y), sb[rm][rn][3] = 0.0f;
            acc[rm][rn][4] = fq4_blk_finish(acc[rm][rn][4], d0, fmaf(sx23.x, (float) id[4], sb[rm][rn][4]), dm0, xs23.x), sb[rm][rn][4] = 0.0f;
            acc[rm][rn][5] = fq4_blk_finish(acc[rm][rn][5], d0, fmaf(sx23.y, (float) id[5], sb[rm][rn][5]), dm0, xs23.y), sb[rm][rn][5] = 0.0f;
            acc[rm][rn][6] = fq4_blk_finish(acc[rm][rn][6], d1, fmaf(sx23.x, (float) id[6], sb[rm][rn][6]), dm1, xs23.x), sb[rm][rn][6] = 0.0f;
            acc[rm][rn][7] = fq4_blk_finish(acc[rm][rn][7], d1, fmaf(sx23.y, (float) id[7], sb[rm][rn][7]), dm1, xs23.y), sb[rm][rn][7] = 0.0f;
          }
        } else {
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const osmos_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
            sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
            sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
            sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
            sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
            sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
            sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
            sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
          }
        }
      }
    }
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[1]);
    phase ^= 1u;
  }

  asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
  for (int rm = 0; rm < RM; rm++)
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      float4* dst4 = (float4*) sh.e.gu[wr][wc][rm][rn][lane];
      dst4[0] = make_float4(acc[rm][rn][0], acc[rm][rn][1], acc[rm][rn][2], acc[rm][rn][3]);
      dst4[1] = make_float4(acc[rm][rn][4], acc[rm][rn][5], acc[rm][rn][6], acc[rm][rn][7]);
    }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tok_cta = by * BN;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;
  const uint32_t sub_idx = bx * 2u + wr, rm0 = wr * 2u;
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t tb0 = tok_cta + (wc * RN + rn) * 16u;
#pragma unroll 1
    for (int e = 0; e < 4; e++) {
      const uint32_t ia = (uint32_t) ((e & 2) * 2 + (e & 1));
      const uint32_t ib = ia + 2u;
      const uint32_t dte = tb0 + (uint32_t) ((e & 2) * 4) + 2u * q_col + (uint32_t) (e & 1);
      const float r0 = silu_f(sh.e.gu[0][wc][rm0][rn][lane][ia]) * sh.e.gu[1][wc][rm0][rn][lane][ia];
      const float r1 = silu_f(sh.e.gu[0][wc][rm0][rn][lane][ib]) * sh.e.gu[1][wc][rm0][rn][lane][ib];
      const float r2 = silu_f(sh.e.gu[0][wc][rm0 + 1][rn][lane][ia]) * sh.e.gu[1][wc][rm0 + 1][rn][lane][ia];
      const float r3 = silu_f(sh.e.gu[0][wc][rm0 + 1][rn][lane][ib]) * sh.e.gu[1][wc][rm0 + 1][rn][lane][ib];
      const float am = max32_g_cuda(r0, r1, r2, r3);
      const float wsum = exact_tree_sum32_cuda(r0, r1, r2, r3);
      const float sx = am > 0.0f ? am / 127.0f : 0.0f;
      const float inv = am > 0.0f ? 127.0f / am : 0.0f;
      auto qclip = [&](float v) -> uint8_t {
        int qi = (int) rintf(v * inv);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return (uint8_t) (int8_t) qi;
      };
      sh.e.qbuf[wave][q_col][g_row] = qclip(r0);
      sh.e.qbuf[wave][q_col][8u + g_row] = qclip(r1);
      sh.e.qbuf[wave][q_col][16u + g_row] = qclip(r2);
      sh.e.qbuf[wave][q_col][24u + g_row] = qclip(r3);
      asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
      if (dte < n_tok) {
        uint32_t* qdst32 = (uint32_t*) (oaq + (uint64_t) dte * out_cols + (uint64_t) sub_idx * 32u);
        qdst32[g_row] = ((const uint32_t*) sh.e.qbuf[wave][q_col])[g_row];
        if (g_row == 0u) {
          oasx[(uint64_t) dte * out_ns + sub_idx] = sx;
          oaxsum_part[(uint64_t) dte * out_ns + sub_idx] = wsum;
        }
      }
      asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
    }
  }
#else
  (void) wg;
  (void) wu;
  (void) in_nb;
  (void) out_nb;
  (void) n_tok;
  (void) pad_n;
  (void) iaqB;
  (void) iasxB;
  (void) iaxsumB;
  (void) oaq;
  (void) oasx;
  (void) oaxsum_part;
#endif
}

struct Fq4BulkViews {
  int4* aqB;
  float* asxB;
  float* axsumB;
  uint32_t pad_n;
};

static bool fq4_prepare_tma_bulk(const Fq4Act* act, uint32_t nb, uint32_t n_tok, hipStream_t s, Fq4BulkViews& v,
                                 bool for_gu) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  static std::mutex g_mu;
  static int g_cc[16] = {};
  static bool g_smem_mat[16] = {}, g_smem_gu[16] = {};
  static void* g_buf[16] = {};
  static size_t g_cap[16] = {};

  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return false;

  const uint32_t pad_n = (n_tok + 127u) & ~127u;
  if (pad_n / 32u > launches::kMaxGridY) return false;
  const size_t aq_bytes = (size_t) pad_n * nb * kGroup;
  const size_t sx_bytes = (size_t) pad_n * nb * kSubPerBlk * sizeof(float);
  const size_t xs_bytes = (size_t) pad_n * nb * sizeof(float);
  const size_t total_bytes = aq_bytes + sx_bytes + xs_bytes;

  void* base = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_cc[dev] == 0) {
      int major = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess)
        g_cc[dev] = major;
      else
        g_cc[dev] = -1;
    }
    if (g_cc[dev] < 12) return false;
    if (for_gu) {
      if (!g_smem_gu[dev]) {
        if (cudaFuncSetAttribute(fq4_gate_up_swiglu_tma_ws_cuda<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(Fq4TmaGuShmem)) != cudaSuccess) {
          (void) cudaGetLastError();
          return false;
        }
        g_smem_gu[dev] = true;
      }
    } else {
      if (!g_smem_mat[dev]) {
        if (cudaFuncSetAttribute(fq4_wmma_tma_ws_cuda<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(Fq4TmaMatShmem)) != cudaSuccess) {
          (void) cudaGetLastError();
          return false;
        }
        g_smem_mat[dev] = true;
      }
    }
    if (total_bytes > g_cap[dev]) {
      if (g_buf[dev]) {
        (void) cudaStreamSynchronize(s);
        (void) cudaFree(g_buf[dev]);
        g_buf[dev] = nullptr;
        g_cap[dev] = 0;
      }
      size_t alloc_bytes = total_bytes;
      if (alloc_bytes >= (16ull << 20) && alloc_bytes < (104ull << 20)) {
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > (512ull << 20)) alloc_bytes = 104ull << 20;
      }
      void* nb_ptr = nullptr;
      if (cudaMalloc(&nb_ptr, alloc_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (alloc_bytes == total_bytes || cudaMalloc(&nb_ptr, total_bytes) != cudaSuccess) {
          (void) cudaGetLastError();
          return false;
        }
        alloc_bytes = total_bytes;
      }
      g_buf[dev] = nb_ptr;
      g_cap[dev] = alloc_bytes;
    }
    base = g_buf[dev];
  }

  v.aqB = (int4*) base;
  v.asxB = (float*) ((uint8_t*) base + aq_bytes);
  v.axsumB = (float*) ((uint8_t*) base + aq_bytes + sx_bytes);
  v.pad_n = pad_n;
  fq4_pack_bulk_b_cuda<<<dim3(nb, pad_n / 32u), 256, 0, s>>>(act->q, act->sx, act->xsum, v.aqB, v.asxB, v.axsumB, nb,
                                                             n_tok, pad_n);
  return ok();
}
#endif  // defined(__CUDACC__)

#if defined(__CUDACC__)
static uint32_t fq4_sm_count() {
  static const uint32_t n = [] {
    int dev = 0, c = 0;
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetAttribute(&c, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || c <= 0)
      return 128u;
    return (uint32_t) c;
  }();
  return n;
}
#endif

static bool dispatch_fq4(const MultiSpec& ms, uint32_t total_tiles, uint32_t nb, const Fq4Act* act, uint32_t n,
                         hipStream_t s) {
#if defined(__CUDACC__)
  if (n == 1u) {
    if (total_tiles < 1024u && nb >= 8u) {
      fq4_sudot4_cuda_m1_ks<8u><<<total_tiles, 256, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
      return ok();
    }
    if (total_tiles <= 1536u && nb >= 4u) {
      fq4_sudot4_cuda_m1_ks<4u><<<total_tiles, 128, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
      return ok();
    }
    const uint32_t blocks = (total_tiles + 1u) / 2u;
    fq4_sudot4_cuda_m1<<<blocks, 64, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
    return ok();
  }
  if (n <= 16u) {
    const uint32_t ks8_lim = fq4_sm_count() * 3u;
    if (total_tiles <= ks8_lim && nb >= 8u) {
      fq4_wmma_cuda_m16_ks<8u, 3u><<<total_tiles, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
      return ok();
    }
    if (total_tiles < 1536u && nb >= 4u) {
      fq4_wmma_cuda_m16_ks<4u, 2u><<<total_tiles, 128, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
      return ok();
    }
    const uint32_t blocks = (total_tiles + 3u) / 4u;
    fq4_wmma_cuda_m16<<<blocks, 128, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  const uint32_t gx8 = (total_tiles + 7u) / 8u;
  const uint32_t nt64 = (n + 63u) / 64u;
  if (n <= 512u && (n <= 32u || gx8 * nt64 < fq4_sm_count() * 2u)) {
    const uint32_t nt_blks = (n + 31u) / 32u;
    if (nt_blks > launches::kMaxGridY) return false;
    const dim3 g(gx8, nt_blks);
    fq4_wmma_blds_cuda<2, 4, 8><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  const uint32_t nt128 = (n + 127u) / 128u;
  if (n >= 256u && gx8 * nt128 >= fq4_sm_count()) {
    if (nt128 > launches::kMaxGridY) return false;
    Fq4BulkViews bv{};
    if (fq4_prepare_tma_bulk(act, nb, n, s, bv, false)) {
      fq4_wmma_tma_ws_cuda<16><<<dim3(gx8, nt128), 384, sizeof(Fq4TmaMatShmem), s>>>(ms, nb, n, bv.pad_n, bv.aqB,
                                                                                     bv.asxB, bv.axsumB);
      return ok();
    }
    if (n > 256u && gx8 * nt128 >= fq4_sm_count() * 2u) {
      fq4_wmma_blds_cuda<8, 2, 16><<<dim3(gx8, nt128), 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
      return ok();
    }
  }
  if (nt64 > launches::kMaxGridY) return false;
  const dim3 g(gx8, nt64);
  fq4_wmma_blds_cuda<4, 4, 16><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
  return ok();
#else
  if (n == 1u) {
    const uint32_t blocks = (total_tiles + 3u) / 4u;
    fq4_sudot4_kernel<1><<<blocks, 128, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
    return ok();
  }
  if (n <= 16u) {
    const dim3 g((total_tiles + 3u) / 4u, 1u);
    fq4_wmma_kernel<1, 1><<<g, 128, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  if (n <= 512u) {
    const uint32_t nt_blks = (n + 31u) / 32u;
    if (nt_blks > launches::kMaxGridY) return false;
    const dim3 g((total_tiles + 7u) / 8u, nt_blks);
    fq4_wmma_blds_kernel<2, 4, 8><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  const uint32_t nt_blks = (n + 63u) / 64u;
  if (nt_blks > launches::kMaxGridY) return false;
  const dim3 g((total_tiles + 7u) / 8u, nt_blks);
  fq4_wmma_blds_kernel<4, 4, 8><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
  return ok();
#endif
}

}  // namespace

extern "C" bool fq4_check_q4k(const void* q4k, uint32_t rows, uint32_t cols, int32_t* uniform_out, void* stream) {
  if (!q4k || !uniform_out || !rows || !cols || cols % kGroup) return false;
  const uint64_t nblk = (uint64_t) rows * (cols / kGroup);
  if (!launches::grid_ok(nblk)) return false;
  check_q4k_kernel<<<grid(nblk), kThreads, 0, st(stream)>>>((const uint8_t*) q4k, nblk, uniform_out);
  return ok();
}

extern "C" bool fq4_repack_q4k(const void* q4k, uint32_t rows, uint32_t cols, void* dst, void* stream) {
  if (!q4k || !dst || q4k == dst || !rows || !cols || rows % kTile || cols % kGroup) return false;
  const uint32_t nt = rows / kTile, nb = cols / kGroup;
  if (nb > launches::kMaxGridY) return false;
  repack_q4k_kernel<<<dim3(nt, nb), 256, 0, st(stream)>>>((const uint8_t*) q4k, nb, (uint8_t*) dst);
  return ok();
}

extern "C" bool fq4_quant_x(const float* x, uint32_t xs, uint32_t n, uint32_t cols, const Fq4Act* act, void* stream) {
  if (!x || !act || !act->q || !act->sx || !act->xsum || !n || !cols || cols % kGroup || act->cols != cols ||
      n > act->cap_rows || (n > 1 && xs < cols) || n > launches::kMaxGridY)
    return false;
  const uint32_t nb = cols / kGroup;
  quant_x_kernel<<<dim3(nb, n), 256, 0, st(stream)>>>(x, xs, nb, act->q, act->sx, act->xsum);
  return ok();
}

extern "C" bool fq4_rms_quant(const float* x, uint32_t xs, const float* w, float eps, uint32_t n, uint32_t cols,
                              float* y, uint32_t ys, const Fq4Act* act, void* stream) {
  if (!x || !n || !cols || cols % kGroup || cols > OPS_RMS_ADD_MAX_DIM || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (n > 1 && (xs < cols || (y && ys < cols))) return false;
  if (act && (!act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (!y && !act) return false;
  const uint32_t nb = cols / kGroup;
#if defined(__CUDACC__)
  constexpr uint32_t kRmsThreads = 1024u;
#else
  constexpr uint32_t kRmsThreads = 256u;
#endif
  rms_quant_kernel<<<n, kRmsThreads, 0, st(stream)>>>(x, xs, w, eps, nb, y, ys, act ? act->q : nullptr,
                                                      act ? act->sx : nullptr, act ? act->xsum : nullptr);
  return ok();
}

extern "C" bool fq4_post_add_pre(float* h, float* y, const float* w_post, float post_eps, const float* w_next,
                                 float pre_eps, uint32_t n, uint32_t cols, float* xn, const Fq4Act* act, void* x16,
                                 int32_t* overflow, float* tap_dst, uint32_t tap_stride, void* stream) {
  if (!h || !y || !w_post || !n || !cols || cols % kGroup || cols > OPS_RMS_ADD_MAX_DIM || !std::isfinite(post_eps) ||
      post_eps < 0.0f || !std::isfinite(pre_eps) || pre_eps < 0.0f)
    return false;
  if (act && (!w_next || !act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (x16 && (!w_next || !overflow)) return false;
  if (tap_dst && tap_stride < cols) return false;
  const uint32_t blocks = x16 ? (n + mm::kTile - 1u) / mm::kTile * mm::kTile : n;
  const uint32_t nb = cols / kGroup;
#if defined(__CUDACC__)
  constexpr uint32_t kPostThreads = 1024u;
#else
  constexpr uint32_t kPostThreads = 256u;
#endif
  post_add_pre_kernel<<<blocks, kPostThreads, 0, st(stream)>>>(
      h, y, w_post, post_eps, w_next, pre_eps, n, nb, xn, act ? act->q : nullptr, act ? act->sx : nullptr,
      act ? act->xsum : nullptr, (_Float16*) x16, overflow, tap_dst, tap_stride);
  return ok();
}

extern "C" bool fq4_swiglu_quant(const float* gate, const float* up, uint32_t n, uint32_t cols, float* out,
                                 const Fq4Act* act, void* stream) {
  if (!gate || !up || !n || !cols || cols % kGroup || n > launches::kMaxGridY) return false;
  if (act && (!act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (!out && !act) return false;
  const uint32_t nb = cols / kGroup;
  swiglu_quant_kernel<<<dim3(nb, n), 256, 0, st(stream)>>>(gate, up, nb, out, act ? act->q : nullptr,
                                                           act ? act->sx : nullptr, act ? act->xsum : nullptr);
  return ok();
}

extern "C" bool fq4_mat_multi(const Fq4Out* outs, uint32_t n_out, uint32_t cols, const Fq4Act* act, uint32_t n,
                              void* stream) {
  if (!outs || !n_out || n_out > FQ4_JOINT_MAX || !act || !act->q || !act->sx || !act->xsum || !n || !cols ||
      cols % kGroup || act->cols != cols || n > act->cap_rows)
    return false;
  MultiSpec ms{};
  ms.n_out = n_out;
  uint32_t total_tiles = 0;
  for (uint32_t i = 0; i < n_out; i++) {
    if (!outs[i].w || !outs[i].y || !outs[i].rows || outs[i].rows % kTile || (n > 1 && outs[i].ys < outs[i].rows))
      return false;
    ms.w[i] = (const uint8_t*) outs[i].w;
    ms.y[i] = outs[i].y;
    ms.ys[i] = outs[i].ys;
    ms.tile_base[i] = total_tiles;
    total_tiles += outs[i].rows / kTile;
    ms.tile_end[i] = total_tiles;
  }
  return dispatch_fq4(ms, total_tiles, cols / kGroup, act, n, st(stream));
}

extern "C" bool fq4_mat(const void* w, uint32_t rows, uint32_t cols, const Fq4Act* act, uint32_t n, float* y,
                        uint32_t ys, void* stream) {
  const Fq4Out o = {w, rows, y, ys};
  return fq4_mat_multi(&o, 1, cols, act, n, stream);
}

extern "C" bool fq4_gate_up_swiglu(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const Fq4Act* in_act,
                                   uint32_t n, const Fq4Act* out_act, void* stream) {
  if (!wg || !wu || !in_act || !out_act || !in_act->q || !in_act->sx || !in_act->xsum || !out_act->q || !out_act->sx ||
      !out_act->xsum || !n || !rows || !cols || rows % kGroup || cols % kGroup || in_act->cols != cols ||
      out_act->cols != rows || n > in_act->cap_rows || n > out_act->cap_rows)
    return false;
  const uint32_t ob = rows / kGroup;
#if defined(__CUDACC__)
  if (n == 1u) {
    if (out_act->part) {
      const uint64_t tot = (uint64_t) ob;
      if (!launches::grid_ok(tot)) return false;
      fq4_gate_up_swiglu_sudot4_split_cuda<<<ob * 8u, 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, in_act->q, in_act->sx, in_act->xsum, out_act->q,
          out_act->sx, out_act->part);
      if (!ok()) return false;
      sum8_xsum_kernel<<<grid(tot), 256, 0, st(stream)>>>(out_act->part, tot, out_act->xsum);
      return ok();
    }
    fq4_gate_up_swiglu_sudot4<1><<<ob, 256, 0, st(stream)>>>((const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup,
                                                             ob, in_act->q, in_act->sx, in_act->xsum, out_act->q,
                                                             out_act->sx, out_act->xsum);
    return ok();
  }
  if (out_act->part) {
    const uint64_t tot = (uint64_t) n * ob;
    if (!launches::grid_ok(tot)) return false;
    if (n <= 16u) {
      fq4_gate_up_swiglu_split_cuda<1, 4, 16><<<dim3(ob * 4u, 1u), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    } else if (n <= 32u) {
      const uint32_t nt_blks = (n + 31u) / 32u;
      if (nt_blks > launches::kMaxGridY) return false;
      fq4_gate_up_swiglu_split_cuda<2, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    } else {
      const uint32_t nt128 = (n + 127u) / 128u;
      Fq4BulkViews bv{};
      if (n >= 128u && (ob * 4u) * nt128 >= fq4_sm_count() && nt128 <= launches::kMaxGridY &&
          fq4_prepare_tma_bulk(in_act, cols / kGroup, n, st(stream), bv, true)) {
        fq4_gate_up_swiglu_tma_ws_cuda<16><<<dim3(ob * 4u, nt128), 384, sizeof(Fq4TmaGuShmem), st(stream)>>>(
            (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, bv.pad_n, bv.aqB, bv.asxB, bv.axsumB,
            out_act->q, out_act->sx, out_act->part);
      } else {
        const uint32_t nt_blks = (n + 63u) / 64u;
        if (nt_blks > launches::kMaxGridY) return false;
        fq4_gate_up_swiglu_split_cuda<4, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
            (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
            out_act->q, out_act->sx, out_act->part);
      }
    }
    if (!ok()) return false;
    sum8_xsum_kernel<<<grid(tot), 256, 0, st(stream)>>>(out_act->part, tot, out_act->xsum);
    return ok();
  }
  if (n <= 16u) {
    fq4_gate_up_swiglu_wmma<1, 1><<<dim3(ob, 1u), 256, 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum, out_act->q,
        out_act->sx, out_act->xsum);
    return ok();
  }
  const uint32_t nt_blks = (n + 31u) / 32u;
  if (nt_blks > launches::kMaxGridY) return false;
  fq4_gate_up_swiglu_wmma<2, 8><<<dim3(ob, nt_blks), 256, 0, st(stream)>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum, out_act->q,
      out_act->sx, out_act->xsum);
  return ok();
#else
  if (n == 1u) {
    fq4_gate_up_swiglu_sudot4<1><<<ob, 256, 0, st(stream)>>>((const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup,
                                                             ob, in_act->q, in_act->sx, in_act->xsum, out_act->q,
                                                             out_act->sx, out_act->xsum);
    return ok();
  }
  if (n <= 16u) {
    fq4_gate_up_swiglu_wmma<1, 1><<<dim3(ob, 1u), 256, 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum, out_act->q,
        out_act->sx, out_act->xsum);
    return ok();
  }
  if (out_act->part) {
    const uint64_t tot = (uint64_t) n * ob;
    if (!launches::grid_ok(tot)) return false;
    if (n <= 32u) {
      const uint32_t nt_blks = (n + 31u) / 32u;
      if (nt_blks > launches::kMaxGridY) return false;
      fq4_gate_up_swiglu_split<2, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    } else {
      const uint32_t nt_blks = (n + 63u) / 64u;
      if (nt_blks > launches::kMaxGridY) return false;
      fq4_gate_up_swiglu_split<4, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    }
    if (!ok()) return false;
    sum8_xsum_kernel<<<grid(tot), 256, 0, st(stream)>>>(out_act->part, tot, out_act->xsum);
    return ok();
  }
  const uint32_t nt_blks = (n + 31u) / 32u;
  if (nt_blks > launches::kMaxGridY) return false;
  fq4_gate_up_swiglu_wmma<2, 8><<<dim3(ob, nt_blks), 256, 0, st(stream)>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum, out_act->q,
      out_act->sx, out_act->xsum);
  return ok();
#endif
}

extern "C" bool mg_qk_rope_kv_runs(const MgKvRun* runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads,
                                   uint32_t head_dim, const float* wq, const float* wk, float eps, bool is_swa,
                                   float rope_base, uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_size,
                                   void* stream) {
  if (!runs || !n_runs || !heads || !kv_heads || head_dim != kHead || !wq || !wk || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (kv_fmt != ATTN_ROWS_F16 && kv_fmt != ATTN_ROWS_Q8_0 && kv_fmt != ATTN_ROWS_Q4_1) return false;
  if (is_swa && (!ring_slots || !std::isfinite(rope_base) || !(rope_base > 1.0f))) return false;
  uint32_t page_shift = 0;
  if (!is_swa && page_size) {
    if ((page_size & (page_size - 1u)) != 0u) return false;
    while ((1u << page_shift) < page_size) page_shift++;
  }
  const MgInvFreq freq = is_swa ? mg_inv_freq(rope_base) : MgInvFreq{};
  for (uint32_t at = 0; at < n_runs; at += kKvRunsMax) {
    MgKvRunBatch b{};
    const uint32_t cnt = n_runs - at < kKvRunsMax ? n_runs - at : kKvRunsMax;
    uint32_t max_t = 0;
    for (uint32_t i = 0; i < cnt; i++) {
      b.r[i] = runs[at + i];
      if (!b.r[i].q || !b.r[i].k || !b.r[i].v || !b.r[i].k_cache || !b.r[i].v_cache || b.r[i].pos0 < 0) return false;
      if (b.r[i].n_tok > max_t) max_t = b.r[i].n_tok;
    }
    if (!max_t) continue;
    if (max_t >= 8u) {
      mg_qk_rope_kv_fast_kernel<<<dim3(max_t, cnt), 256, 0, st(stream)>>>(
          b, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
    } else {
      mg_qk_rope_kv_kernel<<<dim3(max_t, heads + kv_heads, cnt), kHalf, 0, st(stream)>>>(
          b, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool mg_qk_rope_kv_ctrl(const MgKvCtrl* ctrl, uint32_t heads, uint32_t kv_heads, uint32_t head_dim,
                                   const float* wq, const float* wk, float eps, bool is_swa, float rope_base,
                                   uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_size, void* stream) {
  if (!ctrl || !ctrl->n_runs || !ctrl->max_tok || !ctrl->q || !ctrl->k || !ctrl->v || !ctrl->pos0 || !ctrl->off ||
      !ctrl->len || !heads || !kv_heads || head_dim != kHead || !wq || !wk || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (kv_fmt != ATTN_ROWS_F16 && kv_fmt != ATTN_ROWS_Q8_0 && kv_fmt != ATTN_ROWS_Q4_1) return false;
  if (is_swa) {
    if (!ring_slots || !std::isfinite(rope_base) || !(rope_base > 1.0f) || !ctrl->swa_k_slab || !ctrl->swa_v_slab ||
        !ctrl->swa_layer_bytes)
      return false;
  } else if (!ctrl->global_kc || !ctrl->global_vc || (page_size && !ctrl->pages)) {
    return false;
  }
  uint32_t page_shift = 0;
  if (!is_swa && page_size) {
    if ((page_size & (page_size - 1u)) != 0u) return false;
    while ((1u << page_shift) < page_size) page_shift++;
  }
  const MgInvFreq freq = is_swa ? mg_inv_freq(rope_base) : MgInvFreq{};
  if (ctrl->max_tok >= 8u) {
    mg_qk_rope_kv_fast_ctrl_kernel<<<dim3(ctrl->max_tok, ctrl->n_runs), 256, 0, st(stream)>>>(
        *ctrl, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
  } else {
    mg_qk_rope_kv_ctrl_kernel<<<dim3(ctrl->max_tok, heads + kv_heads, ctrl->n_runs), kHalf, 0, st(stream)>>>(
        *ctrl, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
  }
  return ok();
}

extern "C" bool mg_scale_softcap(float* x, uint64_t n, float scale, float cap, void* stream) {
  if (!x || !std::isfinite(scale) || !std::isfinite(cap) || cap < 0.0f) return false;
  if (!n) return true;
  if (!launches::grid_ok(n)) return false;
  scale_softcap_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, scale, cap);
  return ok();
}

extern "C" bool mg_project(float* y, const float* u, float strength, uint32_t n, uint32_t cols, void* stream) {
  if (!y || !u || !std::isfinite(strength) || !cols || cols % kGroup || cols > OPS_RMS_ADD_MAX_DIM) return false;
  if (!n) return true;
  if (!launches::grid_ok(n)) return false;
  project_kernel<<<n, 256, 0, st(stream)>>>(y, u, strength, cols / kGroup);
  return ok();
}
