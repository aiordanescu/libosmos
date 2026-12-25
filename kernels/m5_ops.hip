// Mistral 5 elementwise, Wide Residual, Clamped Squared-ReLU, LayerNorm, and Normalized-Sigmoid Router kernels
// (include/osmos/gpu/m5_ops.h): fixed tree reduction orders, -ffp-contract=off, <= 48 KB LDS
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "lane.h"
#include "launch.h"
#include "m5_act.h"
#include "m5_norms.h"
#include "port.h"
#include "q8_round.h"
#include "round.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

namespace {

using launches::ok;
using launches::st;

using namespace m5norm;
constexpr uint32_t kRegColsSmall = 16;  // caches up to 16 * 256 = 4096 dims in registers (Nano D=3072)
constexpr uint32_t kRegColsWide = 24;   // caches up to 24 * 256 = 6144 dims in registers (Flash D=5632)

// ---- Wide Residual ----

__global__ __launch_bounds__(kThreads) void wide_init_kernel(const float* x, float* R, uint32_t n, uint32_t S,
                                                             uint32_t D) {
  const uint64_t total = (uint64_t) n * S * D;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= total) return;
  const uint32_t d = (uint32_t) (i % D);
  const uint32_t t = (uint32_t) (i / ((uint64_t) S * D));
  R[i] = x[(uint64_t) t * D + d];
}

template <bool DoWrite, uint32_t RegCols>
__global__ __launch_bounds__(kThreads) void wide_norm_kernel(
    float* R, const float* u, const float* extra_u, const float* wl, const float* rl, float max_forget, const float* r1,
    const float* g1, const float* r2, const float* g2, float eps, uint32_t S, uint32_t D, float* out1, Q4xX16 side1,
    float* out2, Q4xX16 side2) {
  __shared__ float lds[kThreads];
  __shared__ float ws[DoWrite ? kMaxStreams : 1], rhos[DoWrite ? kMaxStreams : 1];
  __shared__ float a1[kMaxStreams], a2[kMaxStreams];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  if (tid < S) {
    if constexpr (DoWrite) {
      ws[tid] = 2.0f * sigmoid(wl[tid]);
      rhos[tid] = 1.0f - max_forget * sigmoid(-rl[tid]);
    }
    a1[tid] = sigmoid(r1[tid]);
    if (r2) a2[tid] = sigmoid(r2[tid]);
  }
  __syncthreads();

  float* Rt = R + (uint64_t) t * S * D;
  const uint64_t ubase = (uint64_t) t * D;
  const bool cached = D <= RegCols * kThreads;
  float ss1 = 0.0f, ss2 = 0.0f;
  if (cached) {
    float reg1[RegCols], reg2[RegCols];
#pragma unroll
    for (uint32_t j = 0; j < RegCols; j++) {
      const uint32_t d = tid + j * kThreads;
      if (d < D) {
        float upd = 0.0f;
        if constexpr (DoWrite) upd = extra_u ? (u[ubase + d] + extra_u[ubase + d]) : u[ubase + d];
        float m1 = 0.0f, m2 = 0.0f;
        for (uint32_t s = 0; s < S; s++) {
          const uint64_t off = (uint64_t) s * D + d;
          float v = Rt[off];
          if constexpr (DoWrite) {
            v = fmaf(upd, ws[s], v * rhos[s]);
            Rt[off] = v;
          }
          m1 = fmaf(a1[s], v, m1);
          if (r2) m2 = fmaf(a2[s], v, m2);
        }
        reg1[j] = m1;
        ss1 = fmaf(m1, m1, ss1);
        if (r2) {
          reg2[j] = m2;
          ss2 = fmaf(m2, m2, ss2);
        }
      }
    }
    const float inv1 = rsqrtf(block_sum<kThreads>(ss1, lds) / (float) D + eps);
    const float inv2 = r2 ? rsqrtf(block_sum<kThreads>(ss2, lds) / (float) D + eps) : 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < RegCols; j++) {
      const uint32_t d = tid + j * kThreads;
      if (d < D) {
        const float y1 = reg1[j] * inv1 * g1[d];
        if (out1) out1[ubase + d] = y1;
        x16_side_rc(side1, t, d, y1);
        if (r2) {
          const float y2 = reg2[j] * inv2 * g2[d];
          if (out2) out2[ubase + d] = y2;
          x16_side_rc(side2, t, d, y2);
        }
      }
    }
    return;
  }
  for (uint32_t d = tid; d < D; d += kThreads) {
    float upd = 0.0f;
    if constexpr (DoWrite) upd = extra_u ? (u[ubase + d] + extra_u[ubase + d]) : u[ubase + d];
    float m1 = 0.0f, m2 = 0.0f;
    for (uint32_t s = 0; s < S; s++) {
      const uint64_t off = (uint64_t) s * D + d;
      float v = Rt[off];
      if constexpr (DoWrite) {
        v = fmaf(upd, ws[s], v * rhos[s]);
        Rt[off] = v;
      }
      m1 = fmaf(a1[s], v, m1);
      if (r2) m2 = fmaf(a2[s], v, m2);
    }
    ss1 = fmaf(m1, m1, ss1);
    if (r2) ss2 = fmaf(m2, m2, ss2);
  }
  const float inv1 = rsqrtf(block_sum<kThreads>(ss1, lds) / (float) D + eps);
  const float inv2 = r2 ? rsqrtf(block_sum<kThreads>(ss2, lds) / (float) D + eps) : 0.0f;
  for (uint32_t d = tid; d < D; d += kThreads) {
    float m1 = 0.0f, m2 = 0.0f;
    for (uint32_t s = 0; s < S; s++) {
      const float v = Rt[(uint64_t) s * D + d];
      m1 = fmaf(a1[s], v, m1);
      if (r2) m2 = fmaf(a2[s], v, m2);
    }
    const float y1 = m1 * inv1 * g1[d];
    if (out1) out1[ubase + d] = y1;
    x16_side_rc(side1, t, d, y1);
    if (r2) {
      const float y2 = m2 * inv2 * g2[d];
      if (out2) out2[ubase + d] = y2;
      x16_side_rc(side2, t, d, y2);
    }
  }
}

template <bool DoWrite, uint32_t RegVecs, uint32_t FixedS, bool HasR2>
__global__ __launch_bounds__(kThreads) void wide_norm_f4_kernel(
    float* R, const float* u, const float* extra_u, const float* wl, const float* rl, float max_forget, const float* r1,
    const float* g1, const float* r2, const float* g2, float eps, uint32_t S_arg, uint32_t D, float* out1, Q4xX16 side1,
    float* out2, Q4xX16 side2) {
  __shared__ float lds[HasR2 ? (2u * kThreads) : kThreads];
  __shared__ float ws[DoWrite ? kMaxStreams : 1], rhos[DoWrite ? kMaxStreams : 1];
  __shared__ float a1[kMaxStreams], a2[kMaxStreams];
  wide_norm_f4<DoWrite, RegVecs, FixedS, HasR2>(R, u, extra_u, wl, rl, max_forget, r1, g1, r2, g2, eps, S_arg, D, out1,
                                               side1, out2, side2, blockIdx.x, lds, ws, rhos, a1, a2);
}

__global__ __launch_bounds__(kThreads) void wide_write_kernel(float* R, const float* u, const float* extra_u,
                                                              const float* wl, const float* rl, float max_forget,
                                                              uint32_t n, uint32_t S, uint32_t D) {
  __shared__ float ws[kMaxStreams], rhos[kMaxStreams];
  const uint32_t tid = threadIdx.x;
  if (tid < S) {
    ws[tid] = 2.0f * sigmoid(wl[tid]);
    rhos[tid] = 1.0f - max_forget * sigmoid(-rl[tid]);
  }
  __syncthreads();
  const uint64_t idx = (uint64_t) blockIdx.x * kThreads + tid;
  const uint64_t total = (uint64_t) n * D;
  if (idx >= total) return;
  const uint32_t t = (uint32_t) (idx / D), d = (uint32_t) (idx % D);
  const float upd = extra_u ? (u[idx] + extra_u[idx]) : u[idx];
  float* Rt = R + (uint64_t) t * S * D;
  for (uint32_t s = 0; s < S; s++) {
    const uint64_t off = (uint64_t) s * D + d;
    Rt[off] = fmaf(upd, ws[s], Rt[off] * rhos[s]);
  }
}

// ---- Clamped Squared-ReLU (shared m5act::clamped_relu2 for 0-ULP parity with fused mm_group) ----
__device__ inline float clamped_relu2_val(float x, float clamp_scale, float inv_clamp) {
  return m5act::clamped_relu2(x, clamp_scale, inv_clamp);
}

__global__ __launch_bounds__(kThreads) void clamped_relu2_kernel(const float* x, uint32_t n, uint32_t cols,
                                                                 float clamp_scale, float inv_clamp, const float* scale,
                                                                 float* y, Q4xX16 side) {
  const uint64_t idx = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint64_t total = (uint64_t) n * cols;
  if (idx >= total) return;
  const uint32_t r = (uint32_t) (idx / cols);
  float v = clamped_relu2_val(x[idx], clamp_scale, inv_clamp);
  if (scale) v *= scale[r];
  if (y) y[idx] = v;
  if (side.x16) x16_side_rc(side, r, (uint32_t) (idx % cols), v);
}

__global__ __launch_bounds__(kThreads) void clamped_relu2_f4_kernel(const float* __restrict__ x, uint32_t n,
                                                                    uint32_t cols, float clamp_scale, float inv_clamp,
                                                                    const float* __restrict__ scale,
                                                                    float* __restrict__ y, Q4xX16 side) {
  const uint32_t C4 = cols >> 2;
  const uint64_t idx4 = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint64_t total4 = (uint64_t) n * C4;
  if (idx4 >= total4) return;
  const uint32_t r = (uint32_t) (idx4 / C4);
  const uint32_t c4 = (uint32_t) (idx4 % C4);
  const float4 vx = ((const float4*) x)[idx4];
  float4 vy = make_float4(clamped_relu2_val(vx.x, clamp_scale, inv_clamp),
                          clamped_relu2_val(vx.y, clamp_scale, inv_clamp),
                          clamped_relu2_val(vx.z, clamp_scale, inv_clamp),
                          clamped_relu2_val(vx.w, clamp_scale, inv_clamp));
  if (scale) {
    const float sc = scale[r];
    vy.x *= sc, vy.y *= sc, vy.z *= sc, vy.w *= sc;
  }
  if (y) ((float4*) y)[idx4] = vy;
  if (side.x16) mm::x16_put4((_Float16*) side.x16, side.row0 + r, c4 * 4u, side.cols, vy, side.overflow);
}

// Fused clamped_relu2 + Q8_0 block quantization (32 values per block = 1 warp = 32 lanes)
__global__ __launch_bounds__(kThreads) void clamped_relu2_q8_kernel(const float* x, uint32_t rows, uint32_t cols,
                                                                    uint32_t xs, float clamp_scale, float inv_clamp,
                                                                    const float* scale, int8_t* q, float* d) {
  const uint32_t nb = cols / LANE_Q8_VALUES;
  const uint32_t warp_id = (blockIdx.x * (kThreads / 32u)) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total_blocks = (uint64_t) rows * nb;
  if (warp_id >= total_blocks) return;
  const uint32_t r = warp_id / nb, b = warp_id % nb;
  const uint32_t col = b * LANE_Q8_VALUES + lane;
  float v = clamped_relu2_val(x[(uint64_t) r * xs + col], clamp_scale, inv_clamp);
  if (scale) v *= scale[r];
  q8r::wave_round(v, (int) lane, q + (uint64_t) r * cols + b * LANE_Q8_VALUES, d + (uint64_t) r * nb + b);
}

// Fused clamped_relu2 * scale gathered by idx[0..slots) directly into tiled f16 x16 (prefill MXFP4 MoE):
// Each wave writes one full contiguous 16x16 WMMA fragment (512 B) via 16-byte uint4 stores (2 lanes/row x 8 halves),
// 8 waves/block = 8 contiguous fragments (128 cols), blockIdx.x varies along cols for streaming DRAM writes.
__global__ __launch_bounds__(kThreads) void clamped_relu2_x16_rows_kernel(const float* __restrict__ u, uint32_t cols,
                                                                          float clamp_scale, float inv_clamp,
                                                                          const float* __restrict__ scale,
                                                                          const int32_t* __restrict__ idx,
                                                                          uint32_t slots, _Float16* __restrict__ x16,
                                                                          int32_t* overflow) {
  const uint32_t wave = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t cb = blockIdx.x * (kThreads / 32u) + wave;
  const uint32_t c0 = cb * mm::kTile;
  if (c0 >= cols) return;
  const uint32_t tb = blockIdx.y;
  const uint32_t rt = lane >> 1;
  const uint32_t half = lane & 1u;
  const uint32_t t = tb * mm::kTile + rt;
  const int32_t r = t < slots ? idx[t] : -1;

  __attribute__((aligned(16))) _Float16 h[8];
  bool over = false;
  if (r >= 0) {
    const float4* up = (const float4*) (u + (uint64_t) r * cols + c0 + half * 8u);
    const float4 a = up[0], b = up[1];
    const float raw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const float sc = scale ? scale[r] : 1.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float v = clamped_relu2_val(raw[j], clamp_scale, inv_clamp);
      if (scale) v *= sc;
      over |= !(fabsf(v) <= mm::kF16Max);
      osmos_keep(v);
      h[j] = (_Float16) v;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) h[j] = (_Float16) 0.0f;
  }
  if (over) atomicOr(overflow, 1);
  const uint64_t frag_off = (uint64_t) tb * mm::kTile * cols + (uint64_t) cb * mm::kFrag + (uint64_t) lane * 8u;
  *(uint4*) (x16 + frag_off) = *(const uint4*) h;
}

// ---- LayerNorm (register-cached single DRAM read for D <= RegCols * 256, exact 0-ULP reduction order) ----

template <uint32_t RegCols>
__global__ __launch_bounds__(kThreads) void layernorm_kernel(const float* x, const float* w, const float* b, float eps,
                                                             uint32_t D, bool bf16_round, float* y, Q4xX16 side) {
  __shared__ float lds[kThreads];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* row = x + (uint64_t) t * D;
  if (D <= RegCols * kThreads) {
    float reg[RegCols];
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < RegCols; j++) {
      const uint32_t d = tid + j * kThreads;
      if (d < D) {
        const float rv = row[d];
        reg[j] = rv;
        sum += rv;
      }
    }
    const float mean = block_sum<kThreads>(sum, lds) / (float) D;
    float var_s = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < RegCols; j++) {
      const uint32_t d = tid + j * kThreads;
      if (d < D) {
        const float diff = reg[j] - mean;
        var_s = fmaf(diff, diff, var_s);
      }
    }
    const float inv = rsqrtf(block_sum<kThreads>(var_s, lds) / (float) D + eps);
#pragma unroll
    for (uint32_t j = 0; j < RegCols; j++) {
      const uint32_t d = tid + j * kThreads;
      if (d < D) {
        float v = fmaf((reg[j] - mean) * inv, w[d], b[d]);
        if (bf16_round) v = rnd::bf16_round(v);
        if (y) y[(uint64_t) t * D + d] = v;
        x16_side_rc(side, t, d, v);
      }
    }
    return;
  }
  float sum = 0.0f;
  for (uint32_t d = tid; d < D; d += kThreads) sum += row[d];
  const float mean = block_sum<kThreads>(sum, lds) / (float) D;
  float var_s = 0.0f;
  for (uint32_t d = tid; d < D; d += kThreads) {
    const float diff = row[d] - mean;
    var_s = fmaf(diff, diff, var_s);
  }
  const float inv = rsqrtf(block_sum<kThreads>(var_s, lds) / (float) D + eps);
  for (uint32_t d = tid; d < D; d += kThreads) {
    float v = fmaf((row[d] - mean) * inv, w[d], b[d]);
    if (bf16_round) v = rnd::bf16_round(v);
    if (y) y[(uint64_t) t * D + d] = v;
    x16_side_rc(side, t, d, v);
  }
}

// ---- Normalized-Sigmoid Top-K Router (exact moe.py:sigmoid_bias_routing, tie-break lowest expert id) ----

__global__ __launch_bounds__(kThreads) void route_sigmoid_kernel(const float* logits, const float* bias, uint32_t E,
                                                                 uint32_t K, float scale, int32_t* out_ids,
                                                                 float* out_w) {
  __shared__ float ldv[kThreads];
  __shared__ int ldi[kThreads];
  __shared__ float top_scores[64];
  __shared__ int32_t top_ids[64];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* row = logits + (uint64_t) t * E;

  // Iterative argmax K times (K=10, E=512: only 2 elements per thread -> tiny registers, exact lowest-id tie-break)
  // Cache each thread's local keys/scores in registers (supports up to E <= 256 * 16 = 4096)
  float lkey[16], lscore[16];
  uint32_t cnt = 0;
  for (uint32_t e = tid; e < E; e += kThreads) {
    const float sc = sigmoid(row[e]);
    lscore[cnt] = sc;
    lkey[cnt] = pick_key(sc + bias[e]);
    cnt++;
  }
  uint16_t taken = 0u;
  for (uint32_t k = 0; k < K; k++) {
    float bv = -INFINITY;
    int bi = INT32_MAX;
    for (uint32_t j = 0; j < cnt; j++) {
      if ((taken >> j) & 1u) continue;
      const float kv = lkey[j];
      const int eid = (int) (tid + j * kThreads);
      if (kv > bv || (kv == bv && eid < bi)) bv = kv, bi = eid;
    }
    const int best = block_argmax<kThreads>(&bv, bi, ldv, ldi);
    if (tid == 0) top_ids[k] = best;
    for (uint32_t j = 0; j < cnt; j++) {
      if ((int) (tid + j * kThreads) == best) {
        top_scores[k] = lscore[j];
        taken |= (uint16_t) (1u << j);
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (uint32_t k = 0; k < K; k++) sum += top_scores[k];
    const float inv = sum > 0.0f ? scale / sum : 0.0f;
    for (uint32_t k = 0; k < K; k++) {
      out_ids[(uint64_t) t * K + k] = top_ids[k];
      out_w[(uint64_t) t * K + k] = top_scores[k] * inv;
    }
  }
}

// Fused gather-sum over K expert rows + RMSNorm (+ optional tiled f16 side output) for M5 Latent MoE:
// eliminates f->rsum DRAM round-trip and 28/36 kernel launches per step (dim % 4 == 0, dim <= 4096 cached in regs).
template <uint32_t RegVecs>
__global__ __launch_bounds__(kThreads) void gather_sum_rms_f4_kernel(const float* __restrict__ src,
                                                                     const int32_t* __restrict__ sidx, uint32_t K,
                                                                     uint32_t dim, const float* __restrict__ gamma,
                                                                     float eps, float* __restrict__ out, Q4xX16 side) {
  __shared__ float lds[kThreads];
  __shared__ int32_t sh_idx[64];
  gather_sum_rms_f4<RegVecs>(src, sidx, K, dim, gamma, eps, out, side, blockIdx.x, lds, sh_idx);
}

__global__ __launch_bounds__(kThreads) void embed_overwrite_kernel(float* x, uint32_t t0, const float* rows,
                                                                   uint32_t n_rows, uint32_t D) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint64_t total = (uint64_t) n_rows * D;
  if (i >= total) return;
  x[(uint64_t) t0 * D + i] = rows[i];
}

__global__ __launch_bounds__(kThreads) void concat2_kernel(const float* a, const float* b, uint32_t n, uint32_t D,
                                                           float* out, Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint32_t D2 = 2u * D;
  const uint64_t total = (uint64_t) n * D2;
  if (i >= total) return;
  const uint32_t t = (uint32_t) (i / D2), c = (uint32_t) (i % D2);
  const float v = c < D ? a[(uint64_t) t * D + c] : b[(uint64_t) t * D + (c - D)];
  if (out) out[i] = v;
  if (side.x16) x16_side_rc(side, t, c, v);
}

struct TailCopyBatch {
  M5TailCopy c[M5_TAIL_BATCH_MAX];
};

__global__ __launch_bounds__(kThreads) void copy_rows4_kernel(TailCopyBatch b, uint32_t dim4) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= dim4) return;
  const M5TailCopy& cp = b.c[blockIdx.y];
  ((float4*) cp.dst)[i] = ((const float4*) cp.src)[i];
}

__global__ __launch_bounds__(kThreads) void copy_rows_kernel(TailCopyBatch b, uint32_t dim) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= dim) return;
  const M5TailCopy& cp = b.c[blockIdx.y];
  cp.dst[i] = cp.src[i];
}

}  // namespace

extern "C" bool m5_wide_init(const float* x, float* R, uint32_t n, uint32_t streams, uint32_t dim, void* stream) {
  if (!x || !R || !n || !streams || streams > kMaxStreams || !dim) return false;
  const uint64_t total = (uint64_t) n * streams * dim;
  wide_init_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(x, R, n, streams, dim);
  return ok();
}

static inline bool aligned16(const void* p) { return !p || ((uintptr_t) p & 15u) == 0u; }

template <bool DoWrite, uint32_t RegVecs, bool HasR2>
static inline void launch_wide_f4(float* R, const float* u, const float* extra_u, const float* wl, const float* rl,
                                  float max_forget, const float* r1, const float* g1, const float* r2, const float* g2,
                                  float eps, uint32_t n, uint32_t streams, uint32_t dim, float* out1, Q4xX16 side1,
                                  float* out2, Q4xX16 side2, hipStream_t s) {
  if (streams == 3u)
    wide_norm_f4_kernel<DoWrite, RegVecs, 3u, HasR2><<<n, kThreads, 0, s>>>(R, u, extra_u, wl, rl, max_forget, r1, g1,
                                                                            r2, g2, eps, streams, dim, out1, side1,
                                                                            out2, side2);
  else
    wide_norm_f4_kernel<DoWrite, RegVecs, 0u, HasR2><<<n, kThreads, 0, s>>>(R, u, extra_u, wl, rl, max_forget, r1, g1,
                                                                            r2, g2, eps, streams, dim, out1, side1,
                                                                            out2, side2);
}

template <bool DoWrite, bool HasR2>
static inline void dispatch_wide_f4(float* R, const float* u, const float* extra_u, const float* wl, const float* rl,
                                    float max_forget, const float* r1, const float* g1, const float* r2,
                                    const float* g2, float eps, uint32_t n, uint32_t streams, uint32_t dim, float* out1,
                                    Q4xX16 side1, float* out2, Q4xX16 side2, hipStream_t s) {
  if (dim <= 3u * 4u * kThreads)
    launch_wide_f4<DoWrite, 3u, HasR2>(R, u, extra_u, wl, rl, max_forget, r1, g1, r2, g2, eps, n, streams, dim, out1,
                                       side1, out2, side2, s);
  else if (dim <= 4u * 4u * kThreads)
    launch_wide_f4<DoWrite, 4u, HasR2>(R, u, extra_u, wl, rl, max_forget, r1, g1, r2, g2, eps, n, streams, dim, out1,
                                       side1, out2, side2, s);
  else
    launch_wide_f4<DoWrite, 6u, HasR2>(R, u, extra_u, wl, rl, max_forget, r1, g1, r2, g2, eps, n, streams, dim, out1,
                                       side1, out2, side2, s);
}

extern "C" bool m5_wide_read_norm(const float* R, const float* read_logit, const float* gamma, float eps, uint32_t n,
                                  uint32_t streams, uint32_t dim, float* out, const Q4xX16* side, void* stream) {
  if (!R || !read_logit || !gamma || !launches::eps_ok(eps) || !n || !streams || streams > kMaxStreams || !dim ||
      (!out && (!side || !side->x16)) || !side_ok(side))
    return false;
  if ((dim & 3u) == 0u && aligned16(R) && aligned16(gamma) && aligned16(out)) {
    dispatch_wide_f4<false, false>(const_cast<float*>(R), nullptr, nullptr, nullptr, nullptr, 0.0f, read_logit, gamma,
                                   nullptr, nullptr, eps, n, streams, dim, out, side_of(side), nullptr,
                                   side_of(nullptr), st(stream));
    return ok();
  }
  if (dim <= kRegColsSmall * kThreads)
    wide_norm_kernel<false, kRegColsSmall><<<n, kThreads, 0, st(stream)>>>(
        const_cast<float*>(R), nullptr, nullptr, nullptr, nullptr, 0.0f, read_logit, gamma, nullptr, nullptr, eps,
        streams, dim, out, side_of(side), nullptr, side_of(nullptr));
  else
    wide_norm_kernel<false, kRegColsWide><<<n, kThreads, 0, st(stream)>>>(
        const_cast<float*>(R), nullptr, nullptr, nullptr, nullptr, 0.0f, read_logit, gamma, nullptr, nullptr, eps,
        streams, dim, out, side_of(side), nullptr, side_of(nullptr));
  return ok();
}

extern "C" bool m5_wide_read_norm2(const float* R, const float* r1, const float* g1, const float* r2, const float* g2,
                                   float eps, uint32_t n, uint32_t streams, uint32_t dim, float* out1,
                                   const Q4xX16* side1, float* out2, const Q4xX16* side2, void* stream) {
  if (!R || !r1 || !g1 || !r2 || !g2 || !launches::eps_ok(eps) || !n || !streams || streams > kMaxStreams || !dim ||
      (!out1 && (!side1 || !side1->x16)) || (!out2 && (!side2 || !side2->x16)) || !side_ok(side1) || !side_ok(side2))
    return false;
  if ((dim & 3u) == 0u && aligned16(R) && aligned16(g1) && aligned16(g2) && aligned16(out1) && aligned16(out2)) {
    dispatch_wide_f4<false, true>(const_cast<float*>(R), nullptr, nullptr, nullptr, nullptr, 0.0f, r1, g1, r2, g2, eps,
                                  n, streams, dim, out1, side_of(side1), out2, side_of(side2), st(stream));
    return ok();
  }
  if (dim <= kRegColsSmall * kThreads)
    wide_norm_kernel<false, kRegColsSmall><<<n, kThreads, 0, st(stream)>>>(
        const_cast<float*>(R), nullptr, nullptr, nullptr, nullptr, 0.0f, r1, g1, r2, g2, eps, streams, dim, out1,
        side_of(side1), out2, side_of(side2));
  else
    wide_norm_kernel<false, kRegColsWide><<<n, kThreads, 0, st(stream)>>>(
        const_cast<float*>(R), nullptr, nullptr, nullptr, nullptr, 0.0f, r1, g1, r2, g2, eps, streams, dim, out1,
        side_of(side1), out2, side_of(side2));
  return ok();
}

extern "C" bool m5_wide_write(float* R, const float* u, const float* extra_u, const float* write_logit,
                              const float* ret_logit, float max_forget, uint32_t n, uint32_t streams, uint32_t dim,
                              void* stream) {
  if (!R || !u || !write_logit || !ret_logit || !n || !streams || streams > kMaxStreams || !dim) return false;
  const uint64_t total = (uint64_t) n * dim;
  wide_write_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
      R, u, extra_u, write_logit, ret_logit, max_forget, n, streams, dim);
  return ok();
}

extern "C" bool m5_wide_write_read_norm(float* R, const float* u, const float* extra_u, const float* write_logit,
                                        const float* ret_logit, float max_forget, const float* r1, const float* g1,
                                        const float* r2, const float* g2, float eps, uint32_t n, uint32_t streams,
                                        uint32_t dim, float* out1, const Q4xX16* side1, float* out2,
                                        const Q4xX16* side2, void* stream) {
  if (!R || !u || !write_logit || !ret_logit || !r1 || !g1 || !launches::eps_ok(eps) || !n || !streams ||
      streams > kMaxStreams || !dim || (!out1 && (!side1 || !side1->x16)) || !side_ok(side1) || !side_ok(side2))
    return false;
  if (r2 && (!g2 || (!out2 && (!side2 || !side2->x16)))) return false;
  if ((dim & 3u) == 0u && aligned16(R) && aligned16(u) && aligned16(extra_u) && aligned16(g1) && aligned16(g2) &&
      aligned16(out1) && aligned16(out2)) {
    if (r2)
      dispatch_wide_f4<true, true>(R, u, extra_u, write_logit, ret_logit, max_forget, r1, g1, r2, g2, eps, n, streams,
                                   dim, out1, side_of(side1), out2, side_of(side2), st(stream));
    else
      dispatch_wide_f4<true, false>(R, u, extra_u, write_logit, ret_logit, max_forget, r1, g1, nullptr, nullptr, eps, n,
                                    streams, dim, out1, side_of(side1), nullptr, side_of(nullptr), st(stream));
    return ok();
  }
  if (dim <= kRegColsSmall * kThreads)
    wide_norm_kernel<true, kRegColsSmall><<<n, kThreads, 0, st(stream)>>>(
        R, u, extra_u, write_logit, ret_logit, max_forget, r1, g1, r2, g2, eps, streams, dim, out1, side_of(side1),
        out2, side_of(side2));
  else
    wide_norm_kernel<true, kRegColsWide><<<n, kThreads, 0, st(stream)>>>(
        R, u, extra_u, write_logit, ret_logit, max_forget, r1, g1, r2, g2, eps, streams, dim, out1, side_of(side1),
        out2, side_of(side2));
  return ok();
}

extern "C" bool m5_clamped_relu2(const float* x, uint32_t n, uint32_t cols, float clamp_scale, const float* scale,
                                 float* y, const Q4xX16* side, void* stream) {
  if (!x || !n || !cols || !launches::pos_finite(clamp_scale) || (!y && (!side || !side->x16)) || !side_ok(side))
    return false;
  if ((cols & 3u) == 0u && aligned16(x) && aligned16(y)) {
    const uint64_t total4 = (uint64_t) n * (cols >> 2);
    clamped_relu2_f4_kernel<<<(uint32_t) ((total4 + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
        x, n, cols, clamp_scale, 1.0f / clamp_scale, scale, y, side_of(side));
    return ok();
  }
  const uint64_t total = (uint64_t) n * cols;
  clamped_relu2_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
      x, n, cols, clamp_scale, 1.0f / clamp_scale, scale, y, side_of(side));
  return ok();
}

extern "C" bool m5_clamped_relu2_q8(const float* x, uint32_t rows, uint32_t cols, uint32_t xs, float clamp_scale,
                                    const float* scale, int8_t* q, float* d, void* stream) {
  if (!x || !q || !d || !rows || !cols || (cols % LANE_Q8_VALUES) != 0 || xs < cols || !launches::pos_finite(clamp_scale))
    return false;
  const uint64_t total_blocks = (uint64_t) rows * (cols / LANE_Q8_VALUES);
  const uint32_t warps_per_blk = kThreads / 32u;
  clamped_relu2_q8_kernel<<<(uint32_t) ((total_blocks + warps_per_blk - 1) / warps_per_blk), kThreads, 0, st(stream)>>>(
      x, rows, cols, xs, clamp_scale, 1.0f / clamp_scale, scale, q, d);
  return ok();
}

extern "C" bool m5_clamped_relu2_x16_rows(const float* u, uint32_t cols, float clamp_scale, const float* scale,
                                          const int32_t* idx, uint32_t slots, void* x16, int32_t* overflow,
                                          void* stream) {
  if (!u || !idx || !x16 || !overflow || !slots || !cols || (cols % mm::kTile) != 0 || !launches::pos_finite(clamp_scale))
    return false;
  const uint32_t n_tb = (slots + mm::kTile - 1u) / mm::kTile;
  const uint32_t n_cb = ((cols / mm::kTile) + (kThreads / 32u) - 1u) / (kThreads / 32u);
  if (n_tb > launches::kMaxGridY) return false;
  clamped_relu2_x16_rows_kernel<<<dim3(n_cb, n_tb), kThreads, 0, st(stream)>>>(
      u, cols, clamp_scale, 1.0f / clamp_scale, scale, idx, slots, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool m5_layernorm(const float* x, const float* w, const float* b, float eps, uint32_t n, uint32_t dim,
                             bool bf16_round, float* y, const Q4xX16* side, void* stream) {
  if (!x || !w || !b || !launches::eps_ok(eps) || !n || !dim || (!y && (!side || !side->x16)) || !side_ok(side))
    return false;
  if (dim <= kRegColsSmall * kThreads)
    layernorm_kernel<kRegColsSmall><<<n, kThreads, 0, st(stream)>>>(x, w, b, eps, dim, bf16_round, y, side_of(side));
  else
    layernorm_kernel<kRegColsWide><<<n, kThreads, 0, st(stream)>>>(x, w, b, eps, dim, bf16_round, y, side_of(side));
  return ok();
}

extern "C" bool m5_route_sigmoid(const float* logits, const float* bias, uint32_t n, uint32_t n_experts, uint32_t topk,
                                 float routed_scale, int32_t* out_ids, float* out_w, void* stream) {
  if (!logits || !bias || !out_ids || !out_w || !n || !n_experts || n_experts > 4096 || !topk || topk > 64 ||
      topk > n_experts)
    return false;
  route_sigmoid_kernel<<<n, kThreads, 0, st(stream)>>>(logits, bias, n_experts, topk, routed_scale, out_ids, out_w);
  return ok();
}

extern "C" bool m5_gather_sum_rms(const float* src, const int32_t* sidx, uint32_t K, uint32_t n, uint32_t dim,
                                  const float* gamma, float eps, float* out, const Q4xX16* side, void* stream) {
  if (!src || !sidx || !gamma || !launches::eps_ok(eps) || !K || K > 64u || !n || !dim || (dim & 3u) != 0u ||
      dim > 4u * 4u * kThreads || !aligned16(src) || !aligned16(gamma) || !aligned16(out) ||
      (!out && (!side || !side->x16)) || !side_ok(side))
    return false;
  if (dim <= 1u * 4u * kThreads)
    gather_sum_rms_f4_kernel<1u><<<n, kThreads, 0, st(stream)>>>(src, sidx, K, dim, gamma, eps, out, side_of(side));
  else if (dim <= 2u * 4u * kThreads)
    gather_sum_rms_f4_kernel<2u><<<n, kThreads, 0, st(stream)>>>(src, sidx, K, dim, gamma, eps, out, side_of(side));
  else
    gather_sum_rms_f4_kernel<4u><<<n, kThreads, 0, st(stream)>>>(src, sidx, K, dim, gamma, eps, out, side_of(side));
  return ok();
}

extern "C" bool m5_embed_overwrite(float* x, uint32_t t0, const float* rows, uint32_t n_rows, uint32_t dim,
                                   void* stream) {
  if (!x || !rows || !n_rows || !dim) return false;
  const uint64_t total = (uint64_t) n_rows * dim;
  embed_overwrite_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(x, t0, rows,
                                                                                                      n_rows, dim);
  return ok();
}

extern "C" bool m5_copy_rows(const M5TailCopy* copies, uint32_t count, uint32_t dim, void* stream) {
  if (!copies || !count || count > M5_TAIL_BATCH_MAX || !dim) return false;
  TailCopyBatch b{};
  bool all16 = (dim & 3u) == 0u;
  for (uint32_t i = 0u; i < count; i++) {
    if (!copies[i].dst || !copies[i].src) return false;
    b.c[i] = copies[i];
    if (!aligned16(copies[i].dst) || !aligned16(copies[i].src)) all16 = false;
  }
  if (all16) {
    const uint32_t dim4 = dim >> 2;
    copy_rows4_kernel<<<dim3((dim4 + kThreads - 1u) / kThreads, count), kThreads, 0, st(stream)>>>(b, dim4);
  } else {
    copy_rows_kernel<<<dim3((dim + kThreads - 1u) / kThreads, count), kThreads, 0, st(stream)>>>(b, dim);
  }
  return ok();
}

extern "C" bool m5_concat2(const float* a, const float* b, uint32_t n, uint32_t dim, float* out, const Q4xX16* side,
                           void* stream) {
  if (!a || !b || !n || !dim || (!out && (!side || !side->x16)) || !side_ok(side)) return false;
  const uint64_t total = (uint64_t) n * (2u * dim);
  concat2_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(a, b, n, dim, out,
                                                                                              side_of(side));
  return ok();
}
