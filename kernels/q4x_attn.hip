// Qwen3.8-Flash-Next's attention inputs (include/osmos/gpu/q4x_ops.h): q's and k's norm and rotation, the cache's
// Q8_0 rows - the attention itself the core's (attn_core_heads.h: q4x_attn and q4x_attn_lists there)
#include <climits>
#include <cmath>

#include "block.h"
#include "launch.h"
#include "paged.h"
#include "port.h"
#include "rope.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::st;
using launches::ok;

constexpr int kHead = Q4X_HEAD_DIM;  // a head's dim: a block's threads, a value a thread


template <uint32_t N>
struct QkBatch {
  Q4xQkRun r[N];
};

template <uint32_t N>
struct KvPutBatch {
  Q4xKvPutRun r[N];
};

template <uint32_t N>
struct QkKvBatch {
  Q4xQkKvRun r[N];
};

template <int H>
__device__ __attribute__((always_inline)) inline float qk_norm_rope_cs(
    bool is_q, uint32_t h, uint32_t g, uint32_t t, uint32_t heads, uint32_t kv_heads, const float* qfull, float* gate,
    const float* k, const Q4xRope& rope, float c, float s, const float* q_norm, const float* k_norm, float eps,
    float* lds, float* y) {
  const uint32_t d = threadIdx.x;
  float x;
  if (is_q && gate) {
    const float* row = qfull + (uint64_t) t * 2 * heads * H + 2ull * h * H;
    x = row[d];
    gate[((uint64_t) t * heads + h) * H + d] = row[H + d];
  } else if (is_q) {
    x = qfull[((uint64_t) t * heads + h) * H + d];
  } else {
    x = k[((uint64_t) t * kv_heads + g) * H + d];
  }
  const float* w = is_q ? q_norm : k_norm;
  if (w) {
    const float r = 1.0f / sqrtf(block_sum<H>(x * x, lds) / (float) H + eps);
    y[d] = x * r * w[d];
  } else {
    y[d] = x;
  }
  __syncthreads();
  float v = y[d];
  const uint32_t half = rope.dim / 2;
  if (d < rope.dim) {
    const uint32_t i = d < half ? d : d - half;
    if (i < rope.pairs) {
      const float x0 = y[i], x1 = y[i + half];
      v = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    } else {
      v = y[d] * rope.mscale;
    }
  }
  __syncthreads();  // y[] free for next head / grid-stride token
  return v;
}

__device__ __attribute__((always_inline)) inline void qk_load_cs(const Q4xRope& rope, const int32_t* mpos, int32_t pos0,
                                                                 uint32_t t, uint32_t d, float& c, float& s) {
  const uint32_t half = rope.dim / 2;
  if (d < rope.dim) {
    const uint32_t i = d < half ? d : d - half;
    if (i < rope.pairs)
      rope_cs(rope, rope_at(rope, mpos ? mpos + (uint64_t) t * 3 : nullptr, (float) (pos0 + (int32_t) t), i), i, &c,
              &s);
  }
}

template <int H>
__device__ __attribute__((always_inline)) inline float qk_norm_rope_val(
    bool is_q, uint32_t h, uint32_t g, uint32_t t, uint32_t heads, uint32_t kv_heads, const float* qfull, float* gate,
    const float* k, const int32_t* mpos, int32_t pos0, const Q4xRope& rope, const float* q_norm, const float* k_norm,
    float eps, float* lds, float* y) {
  float c = 1.0f, s = 0.0f;
  qk_load_cs(rope, mpos, pos0, t, threadIdx.x, c, s);
  return qk_norm_rope_cs<H>(is_q, h, g, t, heads, kv_heads, qfull, gate, k, rope, c, s, q_norm, k_norm, eps, lds, y);
}

template <int H, uint32_t N>
__global__ __launch_bounds__(H) void qk_runs_kernel(QkBatch<N> b, uint32_t heads, uint32_t kv_heads, Q4xRope rope,
                                                    const float* q_norm, const float* k_norm, float eps) {
  __shared__ float lds[H], y[H];
  const Q4xQkRun& run = b.r[blockIdx.z];
  const uint32_t h = blockIdx.x, d = threadIdx.x;
  const bool is_q = h < heads;
  const uint32_t g = is_q ? h : h - heads;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    const float v = qk_norm_rope_val<H>(is_q, h, g, t, heads, kv_heads, run.qfull, run.gate, run.k, run.mpos, run.pos0,
                                        rope, q_norm, k_norm, eps, lds, y);
    if (is_q)
      run.q[((uint64_t) t * heads + h) * H + d] = v;
    else
      run.k_out[((uint64_t) t * kv_heads + g) * H + d] = v;
  }
}

// 1 wave (32 lanes) per Q8_0 block (8 waves = 256 threads/block), 100%-coalesced loads & stores, 2D grid-stride on
// n_tok (supports >65K tokens), blockIdx.z = run * (has_v ? 2 : 1) + is_v
constexpr uint32_t kKvPutWaves = 8;
template <uint32_t N>
__global__ __launch_bounds__(kKvPutWaves* Q4X_KV_BLOCK) void kv_put_runs_kernel(KvPutBatch<N> b, uint32_t bpr,
                                                                                bool has_v) {
  const uint32_t run_i = has_v ? (blockIdx.z >> 1) : blockIdx.z;
  const bool is_v = has_v && (blockIdx.z & 1u);
  const Q4xKvPutRun& run = b.r[run_i];
  const float* __restrict__ x = is_v ? run.v : run.k;
  uint8_t* __restrict__ dst = (uint8_t*) (is_v ? run.vc : run.kc);
  if (!x) return;
  const uint32_t bi = blockIdx.x * kKvPutWaves + (threadIdx.x >> 5);
  if (bi >= bpr) return;
  const uint32_t lane = threadIdx.x & (Q4X_KV_BLOCK - 1u);
  const uint32_t pshift = run.block_table ? paged::ctz_u32(run.page_size) : 0u;
  const uint64_t row_vals = (uint64_t) bpr * Q4X_KV_BLOCK;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    const float v = x[(uint64_t) t * row_vals + (uint64_t) bi * Q4X_KV_BLOCK + lane];
    const uint64_t pt = run.block_table ? paged::phys_row((uint32_t) run.pos0 + t, run.block_table, pshift) : t;
    q8_0_wave_store(v, dst + (pt * bpr + bi) * Q4X_KV_BLOCK_BYTES, lane);
  }
}

template <uint32_t N>
bool launch_qk_n(const Q4xQkRun* runs, uint32_t m, uint32_t heads, uint32_t kv_heads, uint32_t dim, const Q4xRope& rope,
                 const float* q_norm, const float* k_norm, float eps, hipStream_t s) {
  QkBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  const dim3 grid(heads + kv_heads, launches::grid_y(max_tok), m);
  if (dim == kHead)
    qk_runs_kernel<kHead, N><<<grid, kHead, 0, s>>>(b, heads, kv_heads, rope, q_norm, k_norm, eps);
  else
    qk_runs_kernel<Q4X_QK_HEAD_NARROW, N><<<grid, Q4X_QK_HEAD_NARROW, 0, s>>>(b, heads, kv_heads, rope, q_norm, k_norm,
                                                                              eps);
  return ok();
}

// Prefill variant (max_tok >= 8): groups G_Q=4 query heads per block and all kv_heads (up to 4) per K block,
// computing RoPE (c, s) once per token t instead of redundantly across every head (0-ULP identical)
template <int H, uint32_t GQ>
__device__ __attribute__((always_inline)) inline void qk_kv_put_body(const Q4xQkKvRun& run, uint32_t heads,
                                                                     uint32_t kv_heads, const Q4xRope& rope,
                                                                     const float* q_norm, const float* k_norm,
                                                                     float eps) {
  __shared__ float lds[H], y[H];
  const uint32_t blk = blockIdx.x, d = threadIdx.x;
  const uint32_t q_blks = (heads + GQ - 1u) / GQ;
  const uint32_t k_blks = (kv_heads + GQ - 1u) / GQ;
  const uint32_t bpr = kv_heads * (H / Q4X_KV_BLOCK);
  const uint32_t pshift = run.block_table ? paged::ctz_u32(run.page_size) : 0u;
  const auto kv_blk = [&](void* dst, uint32_t t, uint32_t g) -> uint8_t* {
    const uint64_t pt = run.block_table ? paged::phys_row((uint32_t) run.pos0 + t, run.block_table, pshift) : t;
    const uint32_t bi = g * (H / Q4X_KV_BLOCK) + (d / Q4X_KV_BLOCK);
    return (uint8_t*) dst + (pt * bpr + bi) * Q4X_KV_BLOCK_BYTES;
  };
  if (blk >= q_blks + k_blks) {
    if (!run.v) return;
    const uint32_t g0 = (blk - q_blks - k_blks) * GQ;
    for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
#pragma unroll
      for (uint32_t u = 0; u < GQ; u++) {
        const uint32_t g = g0 + u;
        if (g >= kv_heads) break;
        const float v = run.v[((uint64_t) t * kv_heads + g) * H + d];
        q8_0_wave_store(v, kv_blk(run.vc, t, g), d & (Q4X_KV_BLOCK - 1u));
      }
    }
    return;
  }
  const bool is_q = blk < q_blks;
  const uint32_t h0 = is_q ? blk * GQ : (blk - q_blks) * GQ;
  const uint32_t lim = is_q ? heads : kv_heads;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    float c = 1.0f, s = 0.0f;
    qk_load_cs(rope, run.mpos, run.pos0, t, d, c, s);
#pragma unroll
    for (uint32_t u = 0; u < GQ; u++) {
      const uint32_t idx = h0 + u;
      if (idx >= lim) break;
      const float v = qk_norm_rope_cs<H>(is_q, idx, idx, t, heads, kv_heads, run.qfull, run.gate, run.k, rope, c, s,
                                         q_norm, k_norm, eps, lds, y);
      if (is_q) {
        run.q[((uint64_t) t * heads + idx) * H + d] = v;
      } else {
        if (run.k_out) run.k_out[((uint64_t) t * kv_heads + idx) * H + d] = v;
        q8_0_wave_store(v, kv_blk(run.kc, t, idx), d & (Q4X_KV_BLOCK - 1u));
      }
    }
  }
}

template <int H, uint32_t N, uint32_t GQ>
__global__ __launch_bounds__(H) void qk_kv_put_runs_kernel(QkKvBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                           Q4xRope rope, const float* q_norm, const float* k_norm,
                                                           float eps) {
  qk_kv_put_body<H, GQ>(b.r[blockIdx.z], heads, kv_heads, rope, q_norm, k_norm, eps);
}

template <int H, uint32_t GQ>
__global__ __launch_bounds__(H) void qk_kv_put_ctrl_kernel(Q4xQkKvCtrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                           Q4xRope rope, const float* q_norm, const float* k_norm,
                                                           float eps) {
  const uint32_t r = blockIdx.z;
  const uint64_t t0 = ctrl.off[r];
  const uint64_t qdim = (uint64_t) heads * H, kvdim = (uint64_t) kv_heads * H;
  const Q4xQkKvRun run = {ctrl.qfull ? ctrl.qfull + t0 * 2 * qdim : nullptr,
                          ctrl.k + t0 * kvdim,
                          ctrl.v ? ctrl.v + t0 * kvdim : nullptr,
                          ctrl.q ? ctrl.q + t0 * qdim : nullptr,
                          ctrl.gate ? ctrl.gate + t0 * qdim : nullptr,
                          nullptr,
                          ctrl.kc,
                          ctrl.vc,
                          ctrl.len[r],
                          ctrl.pos0[r],
                          ctrl.pages[r],
                          ctrl.page_size,
                          nullptr};
  qk_kv_put_body<H, GQ>(run, heads, kv_heads, rope, q_norm, k_norm, eps);
}

// 64-thread zero-LDS, zero-barrier specialization for HD=128 without QK-norm or interleaved gate (MiniCPM5):
// Each thread owns rotary pair (i, i+64), computing (cosf, sinf) once per token across GQ heads (in-place q==qfull
// safe because x0, x1 are held in registers before writing). Wave 0 owns Q8_0 blocks {0, 2}, Wave 1 owns {1, 3}.
template <uint32_t N, uint32_t GQ>
__global__ __launch_bounds__(64) void qk_kv_put_nonorm128_kernel(QkKvBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                                 Q4xRope rope) {
  constexpr uint32_t kH = Q4X_QK_HEAD_NARROW;
  constexpr uint32_t kHalf = kH / 2u;  // 64
  const Q4xQkKvRun& run = b.r[blockIdx.z];
  const uint32_t blk = blockIdx.x, i = threadIdx.x;
  const uint32_t wave = i >> 5, lane = i & 31u;
  const uint32_t q_blks = (heads + GQ - 1u) / GQ;
  const uint32_t k_blks = (kv_heads + GQ - 1u) / GQ;
  const uint32_t bpr = kv_heads * (kH / Q4X_KV_BLOCK);
  const uint32_t pshift = run.block_table ? paged::ctz_u32(run.page_size) : 0u;
  if (blk >= q_blks + k_blks) {
    if (!run.v) return;
    const uint32_t g0 = (blk - q_blks - k_blks) * GQ;
    for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
      const uint64_t pt = run.block_table ? paged::phys_row((uint32_t) run.pos0 + t, run.block_table, pshift) : t;
#pragma unroll
      for (uint32_t u = 0; u < GQ; u++) {
        const uint32_t g = g0 + u;
        if (g >= kv_heads) break;
        const uint64_t off = ((uint64_t) t * kv_heads + g) * kH;
        const float v0 = run.v[off + i], v1 = run.v[off + i + kHalf];
        const uint32_t bi0 = g * 4u + wave, bi1 = g * 4u + 2u + wave;
        q8_0_wave_store(v0, (uint8_t*) run.vc + (pt * bpr + bi0) * Q4X_KV_BLOCK_BYTES, lane);
        q8_0_wave_store(v1, (uint8_t*) run.vc + (pt * bpr + bi1) * Q4X_KV_BLOCK_BYTES, lane);
      }
    }
    return;
  }
  const bool is_q = blk < q_blks;
  const uint32_t h0 = is_q ? blk * GQ : (blk - q_blks) * GQ;
  const uint32_t lim = is_q ? heads : kv_heads;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    float c = 1.0f, s = 0.0f;
    rope_cs(rope, rope_at(rope, run.mpos ? run.mpos + (uint64_t) t * 3 : nullptr, (float) (run.pos0 + (int32_t) t), i),
            i, &c, &s);
    const uint64_t pt =
        (!is_q && run.block_table) ? paged::phys_row((uint32_t) run.pos0 + t, run.block_table, pshift) : t;
    if (is_q) {
      float x0[GQ], x1[GQ];
#pragma unroll
      for (uint32_t u = 0; u < GQ; u++) {
        const uint32_t idx = h0 + u;
        if (idx < lim) {
          const uint64_t off = ((uint64_t) t * heads + idx) * kH;
          x0[u] = run.qfull[off + i];
          x1[u] = run.qfull[off + i + kHalf];
        }
      }
#pragma unroll
      for (uint32_t u = 0; u < GQ; u++) {
        const uint32_t idx = h0 + u;
        if (idx >= lim) break;
        const uint64_t off = ((uint64_t) t * heads + idx) * kH;
        run.q[off + i] = x0[u] * c - x1[u] * s;
        run.q[off + i + kHalf] = x0[u] * s + x1[u] * c;
      }
    } else {
#pragma unroll
      for (uint32_t u = 0; u < GQ; u++) {
        const uint32_t idx = h0 + u;
        if (idx >= lim) break;
        const uint64_t off = ((uint64_t) t * kv_heads + idx) * kH;
        const float x0 = run.k[off + i], x1 = run.k[off + i + kHalf];
        const float v0 = x0 * c - x1 * s, v1 = x0 * s + x1 * c;
        if (run.k_out) {
          run.k_out[off + i] = v0;
          run.k_out[off + i + kHalf] = v1;
        }
        const uint32_t bi0 = idx * 4u + wave, bi1 = idx * 4u + 2u + wave;
        q8_0_wave_store(v0, (uint8_t*) run.kc + (pt * bpr + bi0) * Q4X_KV_BLOCK_BYTES, lane);
        q8_0_wave_store(v1, (uint8_t*) run.kc + (pt * bpr + bi1) * Q4X_KV_BLOCK_BYTES, lane);
      }
    }
  }
}

// 64-thread (2-wave), 2-barrier, 264-byte LDS specialization for HD=128 with QK-norm and no interleaved gate (LFM3):
// Each thread i in [0, 64) owns rotary pair (i, i+64). Wave 0 computes x[lane]^2 + x[lane+64]^2, Wave 1 computes
// x[lane+32]^2 + x[lane+96]^2 into ping-pong LDS; Barrier 1; Wave 0 finishes the exact block_sum<128> tree
// ((lds[lane]+lds[lane+64]) + (lds[lane+32]+lds[lane+96]), then __shfl_down 16..1); Barrier 2.
// Wave 1 skips rope_cs completely on partial RoPE (rope.pairs == 32). In-place q==qfull & k_out==k are race-free.
template <uint32_t N, uint32_t GQ>
__global__ __launch_bounds__(64) void qk_kv_put_norm128_kernel(QkKvBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                               Q4xRope rope, const float* __restrict__ q_norm,
                                                               const float* __restrict__ k_norm, float eps) {
  constexpr uint32_t kH = Q4X_QK_HEAD_NARROW;
  constexpr uint32_t kHalf = kH / 2u;  // 64
  __shared__ float lds[2][32];
  __shared__ float r_lds[2];
  const Q4xQkKvRun& run = b.r[blockIdx.z];
  const uint32_t blk = blockIdx.x, i = threadIdx.x;
  const uint32_t wave = i >> 5, lane = i & 31u;
  const uint32_t q_blks = (heads + GQ - 1u) / GQ;
  const uint32_t k_blks = (kv_heads + GQ - 1u) / GQ;
  const uint32_t bpr = kv_heads * (kH / Q4X_KV_BLOCK);
  const uint32_t pshift = run.block_table ? paged::ctz_u32(run.page_size) : 0u;
  if (blk >= q_blks + k_blks) {
    if (!run.v) return;
    const uint32_t g0 = (blk - q_blks - k_blks) * GQ;
    for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
      const uint64_t pt = run.block_table ? paged::phys_row((uint32_t) run.pos0 + t, run.block_table, pshift) : t;
#pragma unroll
      for (uint32_t u = 0; u < GQ; u++) {
        const uint32_t g = g0 + u;
        if (g >= kv_heads) break;
        const uint64_t off = ((uint64_t) t * kv_heads + g) * kH;
        const float v0 = run.v[off + i], v1 = run.v[off + i + kHalf];
        const uint32_t bi0 = g * 4u + wave, bi1 = g * 4u + 2u + wave;
        q8_0_wave_store(v0, (uint8_t*) run.vc + (pt * bpr + bi0) * Q4X_KV_BLOCK_BYTES, lane);
        q8_0_wave_store(v1, (uint8_t*) run.vc + (pt * bpr + bi1) * Q4X_KV_BLOCK_BYTES, lane);
      }
    }
    return;
  }
  const bool is_q = blk < q_blks;
  const uint32_t h0 = is_q ? blk * GQ : (blk - q_blks) * GQ;
  const uint32_t lim = is_q ? heads : kv_heads;
  const float* w = is_q ? q_norm : k_norm;
  const float w0 = w[i], w1 = w[i + kHalf];
  const bool rot = i < rope.pairs;
  uint32_t slot = 0u;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    float c = 1.0f, s = 0.0f;
    if (rot)
      rope_cs(rope, rope_at(rope, run.mpos ? run.mpos + (uint64_t) t * 3 : nullptr, (float) (run.pos0 + (int32_t) t), i),
              i, &c, &s);
    const uint64_t pt =
        (!is_q && run.block_table) ? paged::phys_row((uint32_t) run.pos0 + t, run.block_table, pshift) : t;
#pragma unroll
    for (uint32_t u = 0; u < GQ; u++) {
      const uint32_t idx = h0 + u;
      if (idx >= lim) break;
      const uint64_t off = ((uint64_t) t * lim + idx) * kH;
      const float* src = is_q ? run.qfull : run.k;
      const float x0 = src[off + i], x1 = src[off + i + kHalf];
      const float pair_sum = x0 * x0 + x1 * x1;
      const uint32_t p = (slot++) & 1u;
      if (wave == 1u) lds[p][lane] = pair_sum;
      __syncthreads();
      if (wave == 0u) {
        float sum = pair_sum + lds[p][lane];
#pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_down(sum, sh, 32);
        if (lane == 0u) r_lds[p] = 1.0f / sqrtf(sum / (float) kH + eps);
      }
      __syncthreads();
      const float r = r_lds[p];
      const float y0 = (x0 * r) * w0;
      const float y1 = (x1 * r) * w1;
      const float v0 = rot ? (y0 * c - y1 * s) : (y0 * rope.mscale);
      const float v1 = rot ? (y0 * s + y1 * c) : (y1 * rope.mscale);
      if (is_q) {
        run.q[off + i] = v0;
        run.q[off + i + kHalf] = v1;
      } else {
        if (run.k_out) {
          run.k_out[off + i] = v0;
          run.k_out[off + i + kHalf] = v1;
        }
        const uint32_t bi0 = idx * 4u + wave, bi1 = idx * 4u + 2u + wave;
        q8_0_wave_store(v0, (uint8_t*) run.kc + (pt * bpr + bi0) * Q4X_KV_BLOCK_BYTES, lane);
        q8_0_wave_store(v1, (uint8_t*) run.kc + (pt * bpr + bi1) * Q4X_KV_BLOCK_BYTES, lane);
      }
    }
  }
}

template <uint32_t N>
bool launch_qk_kv_n(const Q4xQkKvRun* runs, uint32_t m, uint32_t heads, uint32_t kv_heads, uint32_t dim,
                    const Q4xRope& rope, const float* q_norm, const float* k_norm, float eps, hipStream_t s) {
  QkKvBatch<N> b{};
  uint32_t max_tok = 0, sum_tok = 0;
  bool has_v = false, any_gate = false;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
    sum_tok += b.r[i].n_tok;
    if (b.r[i].v) has_v = true;
    if (b.r[i].gate) any_gate = true;
  }
  const uint32_t gy = launches::grid_y(max_tok);
  if (dim == Q4X_QK_HEAD_NARROW && !q_norm && !k_norm && !any_gate && rope.dim == Q4X_QK_HEAD_NARROW &&
      rope.pairs == Q4X_QK_HEAD_NARROW / 2u) {
    if (max_tok >= 32u) {
      const uint32_t qb = (heads + 7u) / 8u, kb = (kv_heads + 7u) / 8u;
      qk_kv_put_nonorm128_kernel<N, 8><<<dim3(qb + (has_v ? 2u * kb : kb), gy, m), 64, 0, s>>>(b, heads, kv_heads, rope);
    } else if (sum_tok >= 8u) {
      const uint32_t qb = (heads + 3u) / 4u, kb = (kv_heads + 3u) / 4u;
      qk_kv_put_nonorm128_kernel<N, 4><<<dim3(qb + (has_v ? 2u * kb : kb), gy, m), 64, 0, s>>>(b, heads, kv_heads, rope);
    } else {
      const uint32_t qb = (heads + 1u) / 2u, kb = (kv_heads + 1u) / 2u;
      qk_kv_put_nonorm128_kernel<N, 2><<<dim3(qb + (has_v ? 2u * kb : kb), gy, m), 64, 0, s>>>(b, heads, kv_heads, rope);
    }
    return ok();
  }
  if (dim == Q4X_QK_HEAD_NARROW && (!heads || q_norm) && k_norm && !any_gate && rope.dim == Q4X_QK_HEAD_NARROW) {
    if (sum_tok <= 2u) {
      qk_kv_put_norm128_kernel<N, 1><<<dim3(heads + (has_v ? 2u * kv_heads : kv_heads), gy, m), 64, 0, s>>>(
          b, heads, kv_heads, rope, q_norm, k_norm, eps);
    } else if (sum_tok <= 16u) {
      const uint32_t qb = (heads + 1u) / 2u, kb = (kv_heads + 1u) / 2u;
      qk_kv_put_norm128_kernel<N, 2><<<dim3(qb + (has_v ? 2u * kb : kb), gy, m), 64, 0, s>>>(
          b, heads, kv_heads, rope, q_norm, k_norm, eps);
    } else {
      const uint32_t qb = (heads + 3u) / 4u, kb = (kv_heads + 3u) / 4u;
      qk_kv_put_norm128_kernel<N, 4><<<dim3(qb + (has_v ? 2u * kb : kb), gy, m), 64, 0, s>>>(
          b, heads, kv_heads, rope, q_norm, k_norm, eps);
    }
    return ok();
  }
  const bool group4 = max_tok >= 8 && (heads >= 4 || kv_heads >= 4);
  if (group4) {
    const uint32_t qb = (heads + 3u) / 4u, kb = (kv_heads + 3u) / 4u;
    const dim3 grid(qb + (has_v ? 2u * kb : kb), gy, m);
    if (dim == kHead)
      qk_kv_put_runs_kernel<kHead, N, 4><<<grid, kHead, 0, s>>>(b, heads, kv_heads, rope, q_norm, k_norm, eps);
    else
      qk_kv_put_runs_kernel<Q4X_QK_HEAD_NARROW, N, 4><<<grid, Q4X_QK_HEAD_NARROW, 0, s>>>(b, heads, kv_heads, rope,
                                                                                          q_norm, k_norm, eps);
  } else {
    const dim3 grid(heads + (has_v ? 2u * kv_heads : kv_heads), gy, m);
    if (dim == kHead)
      qk_kv_put_runs_kernel<kHead, N, 1><<<grid, kHead, 0, s>>>(b, heads, kv_heads, rope, q_norm, k_norm, eps);
    else
      qk_kv_put_runs_kernel<Q4X_QK_HEAD_NARROW, N, 1><<<grid, Q4X_QK_HEAD_NARROW, 0, s>>>(b, heads, kv_heads, rope,
                                                                                          q_norm, k_norm, eps);
  }
  return ok();
}

template <uint32_t N>
bool launch_kv_put_n(const Q4xKvPutRun* runs, uint32_t m, uint32_t bpr, hipStream_t s) {
  KvPutBatch<N> b{};
  uint32_t max_tok = 0;
  bool has_v = false;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
    if (b.r[i].v) has_v = true;
  }
  const uint64_t gx = ((uint64_t) bpr + kKvPutWaves - 1u) / kKvPutWaves;
  if (gx > 0xffffffffull) return false;
  const dim3 grid((uint32_t) gx, launches::grid_y(max_tok), has_v ? 2u * m : m);
  kv_put_runs_kernel<N><<<grid, kKvPutWaves * Q4X_KV_BLOCK, 0, s>>>(b, bpr, has_v);
  return ok();
}

bool rope_valid(const Q4xRope* r, uint32_t dim, bool has_mpos) {
  if (!r || !r->dim || r->dim > dim || r->dim % 2 || !r->pairs || r->pairs > r->dim / 2 ||
      (r->theta != Q4X_THETA_GGML && r->theta != Q4X_THETA_HF) || !std::isfinite(r->theta_scale) ||
      !std::isfinite(r->freq_scale) || !std::isfinite(r->ext_factor) || !std::isfinite(r->corr_lo) ||
      !std::isfinite(r->corr_hi) || !std::isfinite(r->mscale) || !(r->mscale > 0.0f))
    return false;
  if (r->theta == Q4X_THETA_HF)
    for (uint32_t i = 0; i < r->pairs; i++)
      if (!std::isfinite(r->inv_freq[i])) return false;
  if (has_mpos)
    for (uint32_t i = 0; i < r->pairs; i++)
      if (r->axis[i] >= 3) return false;
  return true;
}

}  // namespace

extern "C" bool q4x_rope(uint32_t dim, uint32_t pairs, float base, uint32_t native_ctx, uint32_t ctx, Q4xTheta theta,
                         Q4xRope* rope) {
  if (!rope || !dim || dim % 2 || !pairs || pairs > dim / 2 || !native_ctx || !ctx ||
      (theta != Q4X_THETA_GGML && theta != Q4X_THETA_HF) || (uint64_t) ctx > 64ull * native_ctx ||
      !std::isfinite(base) || !(base > 1.0f))
    return false;
  if (dim / 2 > Q4X_ROPE_PAIRS_MAX) return false;
  *rope = Q4xRope{dim, pairs, powf(base, -2.0f / (float) dim), 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, theta, {}};
  for (uint32_t i = 0; theta == Q4X_THETA_HF && i < dim / 2; i++)
    rope->inv_freq[i] = 1.0f / powf(base, (float) (2 * i) / (float) dim);
  if (ctx <= native_ctx) return true;  // the plain rotation
  // the model card's static YaRN, llama.cpp's for it: ext 1, beta_fast 32 / beta_slow 1 (ggml_rope_yarn_corr_dims)
  const float factor = (float) ctx / (float) native_ctx;
  const auto corr = [&](float beta) {
    return (float) dim * logf((float) native_ctx / (beta * 2.0f * (float) M_PI)) / (2.0f * logf(base));
  };
  rope->freq_scale = 1.0f / factor, rope->ext_factor = 1.0f;
  rope->corr_lo = fmaxf(0.0f, floorf(corr(32.0f))), rope->corr_hi = fminf((float) (dim - 1), ceilf(corr(1.0f)));
  rope->mscale = 1.0f + 0.1f * logf(1.0f / rope->freq_scale);
  return true;
}

extern "C" bool q4x_qk_runs(const Q4xQkRun* runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads, uint32_t dim,
                            const Q4xRope* rope, const float* q_norm, const float* k_norm, float eps, void* stream) {
  if (!runs || !n_runs || (heads && (q_norm == nullptr) != (k_norm == nullptr)) || !kv_heads ||
      (uint64_t) heads + kv_heads > 0xffffffffull || !launches::eps_ok(eps) ||
      (dim != kHead && dim != Q4X_QK_HEAD_NARROW))
    return false;
  bool any_mpos = false;
  for (uint32_t r = 0; r < n_runs; r++) {
    if ((heads && (!runs[r].qfull || !runs[r].q)) || !runs[r].k || !runs[r].k_out || !runs[r].n_tok ||
        runs[r].pos0 < 0 || (uint64_t) runs[r].pos0 + runs[r].n_tok > (uint64_t) INT32_MAX)
      return false;
    any_mpos |= runs[r].mpos != nullptr;
  }
  if (!rope_valid(rope, dim, any_mpos)) return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_ATTN_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_ATTN_RUNS_MAX ? n_runs - r0 : Q4X_ATTN_RUNS_MAX;
    const bool launched = m == 1   ? launch_qk_n<1>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
                          : m <= 8 ? launch_qk_n<8>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
                                   : launch_qk_n<Q4X_ATTN_RUNS_MAX>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm,
                                                                    k_norm, eps, s);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool q4x_qk(const float* qfull, const float* k, uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                       uint32_t dim, const Q4xRope* rope, const float* q_norm, const float* k_norm, float eps,
                       int32_t pos0, float* q, float* gate, float* k_out, void* stream) {
  const Q4xQkRun run = {qfull, k, q, gate, k_out, n_tok, pos0};
  return q4x_qk_runs(&run, 1, heads, kv_heads, dim, rope, q_norm, k_norm, eps, stream);
}

extern "C" uint64_t q4x_kv_row_bytes(uint32_t values) {
  return (uint64_t) values / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
}

extern "C" bool q4x_kv_put_runs(const Q4xKvPutRun* runs, uint32_t n_runs, uint32_t values, void* stream) {
  if (!runs || !n_runs || !values || values % Q4X_KV_BLOCK) return false;
  for (uint32_t r = 0; r < n_runs; r++)
    if (!runs[r].k || !runs[r].kc || (runs[r].v != nullptr) != (runs[r].vc != nullptr) || !runs[r].n_tok ||
        (runs[r].block_table != nullptr) != (runs[r].page_size != 0) ||
        (runs[r].page_size && (!paged::is_pow2(runs[r].page_size) || runs[r].pos0 < 0 ||
                               (uint64_t) runs[r].pos0 + runs[r].n_tok > (uint64_t) INT32_MAX)))
      return false;
  const uint32_t bpr = values / Q4X_KV_BLOCK;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_ATTN_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_ATTN_RUNS_MAX ? n_runs - r0 : Q4X_ATTN_RUNS_MAX;
    const bool launched = m == 1   ? launch_kv_put_n<1>(runs + r0, m, bpr, s)
                          : m <= 8 ? launch_kv_put_n<8>(runs + r0, m, bpr, s)
                                   : launch_kv_put_n<Q4X_ATTN_RUNS_MAX>(runs + r0, m, bpr, s);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool q4x_qk_kv_put_runs(const Q4xQkKvRun* runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads,
                                   uint32_t dim, const Q4xRope* rope, const float* q_norm, const float* k_norm,
                                   float eps, void* stream) {
  if (!runs || !n_runs || (heads && (q_norm == nullptr) != (k_norm == nullptr)) || !kv_heads ||
      (uint64_t) heads + 2ull * kv_heads > 0xffffffffull || !launches::eps_ok(eps) ||
      (dim != kHead && dim != Q4X_QK_HEAD_NARROW))
    return false;
  bool any_mpos = false;
  for (uint32_t r = 0; r < n_runs; r++) {
    if ((heads && (!runs[r].qfull || !runs[r].q)) || !runs[r].k || !runs[r].kc ||
        (runs[r].v != nullptr) != (runs[r].vc != nullptr) || !runs[r].n_tok || runs[r].pos0 < 0 ||
        (uint64_t) runs[r].pos0 + runs[r].n_tok > (uint64_t) INT32_MAX ||
        (runs[r].block_table != nullptr) != (runs[r].page_size != 0) ||
        (runs[r].page_size && !paged::is_pow2(runs[r].page_size)))
      return false;
    any_mpos |= runs[r].mpos != nullptr;
  }
  if (!rope_valid(rope, dim, any_mpos)) return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_ATTN_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_ATTN_RUNS_MAX ? n_runs - r0 : Q4X_ATTN_RUNS_MAX;
    const bool launched =
        m == 1   ? launch_qk_kv_n<1>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
        : m <= 8 ? launch_qk_kv_n<8>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s)
                 : launch_qk_kv_n<Q4X_ATTN_RUNS_MAX>(runs + r0, m, heads, kv_heads, dim, *rope, q_norm, k_norm, eps, s);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool q4x_kv_put(const float* k, const float* v, uint32_t n_tok, uint32_t values, void* kc, void* vc,
                           void* stream) {
  const Q4xKvPutRun run = {k, v, kc, vc, n_tok, 0, nullptr, 0};
  return q4x_kv_put_runs(&run, 1, values, stream);
}

extern "C" bool q4x_qk_kv_put_ctrl(const Q4xQkKvCtrl* ctrl, uint32_t heads, uint32_t kv_heads, uint32_t dim,
                                   const Q4xRope* rope, const float* q_norm, const float* k_norm, float eps,
                                   void* stream) {
  if (!ctrl || !ctrl->n_runs || ctrl->n_runs > launches::kMaxGridY || !ctrl->max_len ||
      (heads && (!ctrl->qfull || !ctrl->q)) || !ctrl->k || !ctrl->kc ||
      (ctrl->v != nullptr) != (ctrl->vc != nullptr) || !ctrl->pos0 || !ctrl->off || !ctrl->len || !ctrl->pages ||
      !paged::is_pow2(ctrl->page_size) || (heads && (q_norm == nullptr) != (k_norm == nullptr)) || !kv_heads ||
      (uint64_t) heads + 2ull * kv_heads > 0xffffffffull || !std::isfinite(eps) || eps < 0.0f || dim != kHead ||
      !rope_valid(rope, dim, false))
    return false;
  const hipStream_t s = st(stream);
  const bool has_v = ctrl->v != nullptr;
  const uint32_t gy = launches::grid_y(ctrl->max_len);
  const bool group4 = ctrl->max_len >= 8u && (heads >= 4u || kv_heads >= 4u);
  if (group4) {
    const uint32_t qb = (heads + 3u) / 4u, kb = (kv_heads + 3u) / 4u;
    qk_kv_put_ctrl_kernel<kHead, 4><<<dim3(qb + (has_v ? 2u * kb : kb), gy, ctrl->n_runs), kHead, 0, s>>>(
        *ctrl, heads, kv_heads, *rope, q_norm, k_norm, eps);
  } else {
    qk_kv_put_ctrl_kernel<kHead, 1><<<dim3(heads + (has_v ? 2u * kv_heads : kv_heads), gy, ctrl->n_runs), kHead, 0, s>>>(
        *ctrl, heads, kv_heads, *rope, q_norm, k_norm, eps);
  }
  return ok();
}

