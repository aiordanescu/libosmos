// QSA's indexer (include/osmos/gpu/q4x_ops.h, q4x_ix_*; DESIGN.md, "QSA"): its query's norm and rotation, the keys'
// blocks pooled, a token's scores against them and its top blocks - llama.cpp's build_qsa_sel in its order mode
#include <climits>

#include "block.h"
#include "launch.h"
#include "paged.h"
#include "port.h"
#include "rope.h"
#include "select.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::st;
using launches::ok;

constexpr int kDim = Q4X_IX_DIM;  // a head's dim: a block's threads, a value a thread
constexpr int kMaxHeads = Q4X_IX_HEADS_MAX; // the score tile's query rows (attention.indexer.head_count)
constexpr int kTT = 16, kTB = 32; // the score tile: tokens x blocks
constexpr uint64_t kScoreBudget = 4u << 20;  // the scratch's scores at least: a piece's tokens x their blocks
constexpr uint64_t kScoreTokens = 128;       // and room for this many tokens' rows (q4x_ix_scratch)
// blocked scores (32x64 tile) beat the plain kernel by 5.5x-15.6x for every n > kOneTok (8) across 8K-1M; exact bits
constexpr uint32_t kBlockedFrom = 9;


// a block of kDim threads, x its value d: x normed (its L2 over the block) times w, then its first rope.dim rotated in
// pairs (i, i + dim / 2) at position pos - q4x_qk's rotation (rope_cs: the running product, YaRN's where it has it)
__device__ __attribute__((always_inline)) inline float norm_rope(float x, const float* w, float eps, float pos,
                                                                 const int32_t* mpos, const Q4xRope& rope) {
  __shared__ float lds[kDim], y[kDim];
  const uint32_t d = threadIdx.x;
  const float r = 1.0f / sqrtf(block_sum<kDim>(x * x, lds) / (float) kDim + eps);
  y[d] = x * r * w[d];
  __syncthreads();
  float v = y[d];
  const uint32_t half = rope.dim / 2;
  if (d < rope.dim) {
    const uint32_t i = d < half ? d : d - half;
    if (i < rope.pairs) {
      float c, s;
      rope_cs(rope, rope_at(rope, mpos, pos, i), i, &c, &s);
      const float x0 = y[i], x1 = y[i + half];
      v = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    } else {
      v = y[d] * rope.mscale;
    }
  }
  __syncthreads();  // y[] free for next grid-stride token
  return v;
}

// a block a pooled block j: its members summed in order, times 1 / ratio, normed and rotated at its first
__device__ __attribute__((always_inline)) inline void ix_pool_body(uint32_t j, const float* raw, int32_t pos0,
                                                                   const int32_t* mpos, uint32_t ratio,
                                                                   const float* ring, uint32_t ring_rows,
                                                                   const Q4xRope& rope, const float* w, float eps,
                                                                   float* pooled, const int32_t* bt, uint32_t bpp) {
  const uint32_t d = threadIdx.x;
  float sum = 0.0f;
  for (uint32_t m = 0; m < ratio; m++) {
    const int32_t p = (int32_t) (ratio * j + m);
    sum += p < pos0 ? ring[(uint64_t) ((uint32_t) p % ring_rows) * kDim + d] : raw[(uint64_t) (p - pos0) * kDim + d];
  }
  const float mean = sum * (1.0f / (float) ratio);
  const uint64_t pj = bt ? paged::phys_row(j, bt, paged::ctz_u32(bpp)) : (uint64_t) j;
  const int32_t first = (int32_t) (ratio * j); /* the block's first member: its position (mpos' rows from pos0 back) */
  pooled[pj * kDim + d] =
      norm_rope(mean, w, eps, (float) first, mpos ? mpos + (int64_t) (first - pos0) * 3 : nullptr, rope);
}

template <uint32_t N>
struct IxQBatch {
  Q4xIxQRun r[N];
};

template <uint32_t N>
struct IxPoolBatch {
  Q4xIxPoolRun r[N];
};

struct IxPickItem {
  Q4xIxPickRun r;
  uint64_t score_off;
  uint32_t nv_last;
  uint32_t tok_off;
};

template <uint32_t N>
struct IxPickBatch {
  IxPickItem r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kDim) void ix_q_runs_kernel(IxQBatch<N> b, uint32_t heads, Q4xRope rope, const float* w,
                                                         float eps) {
  const Q4xIxQRun& run = b.r[blockIdx.z];
  const uint32_t h = blockIdx.x;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    const uint64_t i = ((uint64_t) t * heads + h) * kDim + threadIdx.x;
    run.q[i] = norm_rope(run.x[i], w, eps, (float) (run.pos0 + (int32_t) t),
                         run.mpos ? run.mpos + (uint64_t) t * 3 : nullptr, rope);
  }
}

template <uint32_t N>
__global__ __launch_bounds__(kDim) void ix_pool_runs_kernel(IxPoolBatch<N> b, uint32_t ratio, uint32_t ring_rows,
                                                            Q4xRope rope, const float* w, float eps) {
  const Q4xIxPoolRun& run = b.r[blockIdx.y];
  const uint32_t j0 = (uint32_t) run.pos0 / ratio, j1 = ((uint32_t) run.pos0 + run.n_tok) / ratio;
  const uint32_t j = j0 + blockIdx.x;
  if (j >= j1) return;
  const uint32_t bpp = run.page_size ? run.page_size / ratio : 0;
  ix_pool_body(j, run.raw, run.pos0, run.mpos, ratio, run.ring, ring_rows, rope, w, eps, run.pooled, run.block_table,
               bpp);
}

template <uint32_t N>
__global__ __launch_bounds__(kDim) void ix_ring_runs_kernel(IxPoolBatch<N> b, uint32_t ring_rows) {
  const Q4xIxPoolRun& run = b.r[blockIdx.y];
  const uint32_t t0 = run.n_tok > ring_rows ? run.n_tok - ring_rows : 0;
  const uint32_t t = t0 + blockIdx.x;
  if (t >= run.n_tok) return;
  run.ring[(uint64_t) ((uint32_t) (run.pos0 + (int32_t) t) % ring_rows) * kDim + threadIdx.x] =
      run.raw[(uint64_t) t * kDim + threadIdx.x];
}

// fused single-token ix_pool + ix_ring for decode (all runs n_tok == 1): pools block if pos0 completes it (reading
// ring first, safe even at ring_rows == ratio - 1), then writes raw into ring[pos0 % ring_rows]
template <uint32_t N>
__global__ __launch_bounds__(kDim) void ix_pool_ring1_runs_kernel(IxPoolBatch<N> b, uint32_t ratio, uint32_t ring_rows,
                                                                  Q4xRope rope, const float* w, float eps) {
  const Q4xIxPoolRun& run = b.r[blockIdx.x];
  const uint32_t p = (uint32_t) run.pos0;
  if ((p + 1u) % ratio == 0u) {
    const uint32_t j = p / ratio;
    const uint32_t bpp = run.page_size ? run.page_size / ratio : 0;
    ix_pool_body(j, run.raw, run.pos0, run.mpos, ratio, run.ring, ring_rows, rope, w, eps, run.pooled, run.block_table,
                 bpp);
  }
  run.ring[(uint64_t) (p % ring_rows) * kDim + threadIdx.x] = run.raw[threadIdx.x];
}

// a tile of kTT tokens x kTB blocks, d staged in kScoreStage-dim tiles (~12.4 KB LDS -> 4 blocks/CU): each (token,
// visible block) score - the heads in order, each its dot product's dims in order, relu, times 1 / sqrt(kDim) - 0-ULP
constexpr int kScoreStage = 32;
__global__ __launch_bounds__(256) void ix_score_kernel(const float* __restrict__ q, const float* __restrict__ pooled,
                                                       uint32_t m, uint32_t heads, int32_t p0, uint32_t ratio,
                                                       uint32_t stride, float* __restrict__ score,
                                                       const int32_t* __restrict__ bt, uint32_t bpp) {
  static_assert(kDim % kScoreStage == 0 && kTB == 32 && kTT == 16, "32-dim stages; 16x32 tile");
  __shared__ float qs[kTT][kMaxHeads][kScoreStage], ks[kTB][kScoreStage + 1];
  __shared__ uint64_t krow[kTB];
  const uint32_t tb = blockIdx.x * kTB;
  const uint32_t bpp_shift = bt ? paged::ctz_u32(bpp) : 0u;
  const uint32_t tid = threadIdx.x, tl = tid % kTT, jl0 = tid / kTT;
  const float scale = 1.0f / sqrtf((float) kDim);
  for (uint32_t tt = blockIdx.y * kTT; tt < m; tt += gridDim.y * kTT) {
    const uint32_t t_last = tt + kTT - 1 < m ? tt + kTT - 1 : m - 1;
    const uint32_t nv_last = (uint32_t) (p0 + (int32_t) t_last + 1) / ratio;
    if (tb >= nv_last) continue;  // past every visible block of the tile's tokens
    if (tid < kTB) {
      const uint32_t b = tb + tid;
      krow[tid] = b < nv_last ? (bt ? paged::phys_row(b, bt, bpp_shift) : (uint64_t) b) : 0ull;
    }
    __syncthreads();
    float dot[2][kMaxHeads] = {};
    for (uint32_t d0 = 0; d0 < (uint32_t) kDim; d0 += kScoreStage) {
      for (uint32_t i = tid; i < kTT * heads * kScoreStage; i += 256) {
        const uint32_t dd = i & (kScoreStage - 1), rh = i / kScoreStage;
        const uint32_t r = rh / heads, hh = rh % heads;
        qs[r][hh][dd] = tt + r < m ? q[((uint64_t) (tt + r) * heads + hh) * kDim + d0 + dd] : 0.0f;
      }
      for (uint32_t i = tid; i < kTB * kScoreStage; i += 256) {
        const uint32_t r = i / kScoreStage, dd = i & (kScoreStage - 1);
        ks[r][dd] = tb + r < nv_last ? pooled[krow[r] * kDim + d0 + dd] : 0.0f;
      }
      __syncthreads();
#pragma unroll
      for (uint32_t bi = 0; bi < 2; bi++) {
        const float* kp = ks[jl0 + bi * 16u];
#pragma unroll
        for (uint32_t h = 0; h < kMaxHeads; h++) {
          if (h >= heads) break;
          float acc = dot[bi][h];
          const float* qp = qs[tl][h];
#pragma unroll 8
          for (int dd = 0; dd < kScoreStage; dd++) acc = acc + qp[dd] * kp[dd];
          dot[bi][h] = acc;
        }
      }
      if (d0 + kScoreStage < (uint32_t) kDim) __syncthreads();
    }
    const uint32_t t = tt + tl;
    if (t < m) {
      const uint32_t nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
#pragma unroll
      for (uint32_t bi = 0; bi < 2; bi++) {
        const uint32_t j = tb + jl0 + bi * 16u;
        if (j >= nv) continue;
        float s = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < kMaxHeads; h++) {
          if (h >= heads) break;
          s = s + fmaxf(dot[bi][h], 0.0f) * scale;
        }
        score[(uint64_t) t * stride + j] = s;
      }
    }
    __syncthreads();
  }
}

// the scores register-blocked - a tile of 32 tokens x 64 blocks, 256 threads (8 waves), a lane owns 1 head (4 adjacent
// lanes = 4 heads of the same (token, block)) x 4 tokens x 8 blocks (32 VGPR accumulators, 0 scratch spills), d staged
// 16 at a time with double-buffered LDS, 128-bit float4 global loads and 64-bit float2 LDS loads. each (token, head,
// block) dot over d ascending (separate mul + add), heads folded 0 .. heads-1 in wave via shuffle - ix_score_kernel's
// exact bits (0-ULP).
constexpr int kBT = 32, kBB = 64, kBS = 16, kBThreads = 256;
__global__ __launch_bounds__(kBThreads) void ix_score_blocked_kernel(const float* __restrict__ q,
                                                                     const float* __restrict__ pooled, uint32_t m,
                                                                     uint32_t heads, int32_t p0, uint32_t ratio,
                                                                     uint32_t stride, float* __restrict__ score,
                                                                     const int32_t* __restrict__ bt, uint32_t bpp) {
  static_assert(kMaxHeads == 4 && kDim % kBS == 0 && kBS == 16, "4 head slots; 16-dim stages");
  __shared__ __attribute__((aligned(16))) float qs[2][kBS][kBT * kMaxHeads + 4];
  __shared__ __attribute__((aligned(16))) float ks[2][kBS][kBB + 4];
  __shared__ uint64_t krow[kBB];
  const uint32_t tb = blockIdx.x * kBB;
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t h = lane & 3u, tx = lane >> 2, ty = wave;  // tokens ty + 8*i, blocks tx*2 + 16*j2 + {0,1}
  const uint32_t bpp_shift = bt ? paged::ctz_u32(bpp) : 0u;
  const uint32_t q_f4 = tid & 3u, q_r0 = tid >> 2, q_r1 = q_r0 + 64u, k_r = tid >> 2, k_f4 = tid & 3u;
  const float scale = 1.0f / sqrtf((float) kDim);
  const uint32_t base_lane = lane & ~3u;
  for (uint32_t tt = blockIdx.y * kBT; tt < m; tt += gridDim.y * kBT) {
    const uint32_t t_last = tt + kBT - 1 < m ? tt + kBT - 1 : m - 1;
    const uint32_t nv_last = (uint32_t) (p0 + (int32_t) t_last + 1) / ratio;
    if (tb >= nv_last) continue;
    if (tid < kBB) {
      const uint32_t b = tb + tid;
      krow[tid] = b < nv_last ? (bt ? paged::phys_row(b, bt, bpp_shift) : (uint64_t) b) : 0ull;
    }
    __syncthreads();

    // Precompute global load indices (2 float4s of q + 1 float4 of pooled per thread per 16-dim stage)
    const uint32_t q_t0 = tt + (q_r0 >> 2), q_h0 = q_r0 & 3u;
    const uint32_t q_t1 = tt + (q_r1 >> 2), q_h1 = q_r1 & 3u;
    const float* qp0 = (q_t0 < m && q_h0 < heads) ? q + ((uint64_t) q_t0 * heads + q_h0) * kDim + q_f4 * 4u : nullptr;
    const float* qp1 = (q_t1 < m && q_h1 < heads) ? q + ((uint64_t) q_t1 * heads + q_h1) * kDim + q_f4 * 4u : nullptr;
    const float* kp = (tb + k_r < nv_last) ? pooled + krow[k_r] * kDim + k_f4 * 4u : nullptr;

    auto fetch_stage = [&](uint32_t d0, float4& q0, float4& q1, float4& k0) {
      q0 = qp0 ? *(const float4*) (qp0 + d0) : float4{0.0f, 0.0f, 0.0f, 0.0f};
      q1 = qp1 ? *(const float4*) (qp1 + d0) : float4{0.0f, 0.0f, 0.0f, 0.0f};
      k0 = kp ? *(const float4*) (kp + d0) : float4{0.0f, 0.0f, 0.0f, 0.0f};
    };
    auto store_stage = [&](int buf, const float4& q0, const float4& q1, const float4& k0) {
      const uint32_t dd0 = q_f4 * 4u;
      qs[buf][dd0 + 0][q_r0] = q0.x, qs[buf][dd0 + 1][q_r0] = q0.y, qs[buf][dd0 + 2][q_r0] = q0.z, qs[buf][dd0 + 3][q_r0] = q0.w;
      qs[buf][dd0 + 0][q_r1] = q1.x, qs[buf][dd0 + 1][q_r1] = q1.y, qs[buf][dd0 + 2][q_r1] = q1.z, qs[buf][dd0 + 3][q_r1] = q1.w;
      const uint32_t kd0 = k_f4 * 4u;
      ks[buf][kd0 + 0][k_r] = k0.x, ks[buf][kd0 + 1][k_r] = k0.y, ks[buf][kd0 + 2][k_r] = k0.z, ks[buf][kd0 + 3][k_r] = k0.w;
    };

    float4 pq0, pq1, pk0;
    {
      float4 q0, q1, k0;
      fetch_stage(0, q0, q1, k0);
      store_stage(0, q0, q1, k0);
      __syncthreads();
      fetch_stage(kBS, pq0, pq1, pk0);
    }

    float acc[4][8] = {};
    int cur = 0;
    for (uint32_t d0 = 0; d0 < (uint32_t) kDim; d0 += kBS) {
#pragma unroll 4
      for (int dd = 0; dd < kBS; dd++) {
        const float2 k2_0 = *(const float2*) &ks[cur][dd][tx * 2u + 0u];
        const float2 k2_1 = *(const float2*) &ks[cur][dd][tx * 2u + 16u];
        const float2 k2_2 = *(const float2*) &ks[cur][dd][tx * 2u + 32u];
        const float2 k2_3 = *(const float2*) &ks[cur][dd][tx * 2u + 48u];
        const float kv[8] = {k2_0.x, k2_0.y, k2_1.x, k2_1.y, k2_2.x, k2_2.y, k2_3.x, k2_3.y};
        const float qv[4] = {qs[cur][dd][(ty + 0u) * kMaxHeads + h], qs[cur][dd][(ty + 8u) * kMaxHeads + h],
                             qs[cur][dd][(ty + 16u) * kMaxHeads + h], qs[cur][dd][(ty + 24u) * kMaxHeads + h]};
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
          for (int j = 0; j < 8; j++) acc[i][j] = acc[i][j] + qv[i] * kv[j];
        }
      }
      if (d0 + kBS < (uint32_t) kDim) {
        store_stage(cur ^ 1, pq0, pq1, pk0);
        __syncthreads();
        cur ^= 1;
        if (d0 + 2 * kBS < (uint32_t) kDim) fetch_stage(d0 + 2 * kBS, pq0, pq1, pk0);
      }
    }

#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t t = tt + ty + 8u * (uint32_t) i;
      const uint32_t nv = t < m ? (uint32_t) (p0 + (int32_t) t + 1) / ratio : 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float v = h < heads ? fmaxf(acc[i][j], 0.0f) * scale : 0.0f;
        const float v0 = osmos_shfl_f(v, (int) (base_lane + 0u));
        const float v1 = osmos_shfl_f(v, (int) (base_lane + 1u));
        const float v2 = osmos_shfl_f(v, (int) (base_lane + 2u));
        const float v3 = osmos_shfl_f(v, (int) (base_lane + 3u));
        const uint32_t b = tb + tx * 2u + 16u * (uint32_t) (j >> 1) + (uint32_t) (j & 1);
        if (h == 0u && t < m && b < nv) {
          float s = 0.0f;
          if (heads > 0u) s = s + v0;
          if (heads > 1u) s = s + v1;
          if (heads > 2u) s = s + v2;
          if (heads > 3u) s = s + v3;
          score[(uint64_t) t * stride + b] = s;
        }
      }
    }
    if (tt + gridDim.y * kBT < m) __syncthreads();
  }
}
bool g_score_naive = false;  // (tests, qxbench: ix_score_kernel itself - q4x_ix_score_naive)

// a small step's scores (decode's, a verify's: up to kOneTok tokens): kOB pooled keys per block, d staged in
// kScoreStage=32 tiles (~12.75 KB LDS -> 4 blocks/CU vs 58 KB -> 1 block/CU). Adjacent 4 lanes (h = tid & 3,
// jl = tid >> 2) own the 4 heads of the same key block so heads fold 0..heads-1 in-wave via shuffle with 0 dd LDS
// and 0 final barrier - exact ix_score_kernel bits (0-ULP).
constexpr uint32_t kOneTok = 8, kOB = 256 / kMaxHeads;
__device__ inline void ix_score_small_body(const float* __restrict__ q, const float* __restrict__ pooled, uint32_t m,
                                           uint32_t heads, int32_t p0, uint32_t ratio, uint32_t nv_last,
                                           uint32_t stride, float* __restrict__ score, const int32_t* __restrict__ bt,
                                           uint32_t bpp) {
  static_assert(kMaxHeads == 4 && kDim % kScoreStage == 0, "4 head slots; 32-dim stages");
  __shared__ float qs[kOneTok][kMaxHeads][kScoreStage], ks[kOB][kScoreStage + 1];
  __shared__ uint64_t krow[kOB];
  const uint32_t tb = blockIdx.x * kOB;
  if (tb >= nv_last) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t bpp_shift = bt ? paged::ctz_u32(bpp) : 0u;
  if (tid < kOB) {
    const uint32_t b = tb + tid;
    krow[tid] = b < nv_last ? (bt ? paged::phys_row(b, bt, bpp_shift) : (uint64_t) b) : 0ull;
  }
  __syncthreads();
  const uint32_t h = tid & 3u, jl = tid >> 2;
  float dot[kOneTok] = {};
  for (uint32_t d0 = 0; d0 < (uint32_t) kDim; d0 += kScoreStage) {
    for (uint32_t i = tid; i < m * heads * kScoreStage; i += 256) {
      const uint32_t dd = i & (kScoreStage - 1), rh = i / kScoreStage;
      const uint32_t r = rh / heads, hh = rh % heads;
      qs[r][hh][dd] = q[((uint64_t) r * heads + hh) * kDim + d0 + dd];
    }
    for (uint32_t i = tid; i < kOB * kScoreStage; i += 256) {
      const uint32_t r = i / kScoreStage, dd = i & (kScoreStage - 1);
      ks[r][dd] = tb + r < nv_last ? pooled[krow[r] * kDim + d0 + dd] : 0.0f;
    }
    __syncthreads();
    if (h < heads) {
      const float* kp = ks[jl];
#pragma unroll
      for (uint32_t t = 0; t < kOneTok; t++) {
        if (t >= m) break;
        float acc = dot[t];
        const float* qp = qs[t][h];
#pragma unroll 8
        for (int dd = 0; dd < kScoreStage; dd++) acc = acc + qp[dd] * kp[dd];
        dot[t] = acc;
      }
    }
    if (d0 + kScoreStage < (uint32_t) kDim) __syncthreads();
  }
  const float scale = 1.0f / sqrtf((float) kDim);
  const uint32_t base_lane = (tid & 31u) & ~3u;
  const uint32_t j = tb + jl;
#pragma unroll
  for (uint32_t t = 0; t < kOneTok; t++) {
    if (t >= m) break;
    const float v = h < heads ? fmaxf(dot[t], 0.0f) * scale : 0.0f;
    const float v0 = osmos_shfl_f(v, (int) (base_lane + 0u));
    const float v1 = osmos_shfl_f(v, (int) (base_lane + 1u));
    const float v2 = osmos_shfl_f(v, (int) (base_lane + 2u));
    const float v3 = osmos_shfl_f(v, (int) (base_lane + 3u));
    if (h == 0u && j < (uint32_t) (p0 + (int32_t) t + 1) / ratio) {
      float s = 0.0f;
      if (heads > 0u) s = s + v0;
      if (heads > 1u) s = s + v1;
      if (heads > 2u) s = s + v2;
      if (heads > 3u) s = s + v3;
      score[(uint64_t) t * stride + j] = s;
    }
  }
}

__global__ __launch_bounds__(256) void ix_score_small_kernel(const float* q, const float* pooled, uint32_t m,
                                                             uint32_t heads, int32_t p0, uint32_t ratio,
                                                             uint32_t stride, float* score, const int32_t* bt,
                                                             uint32_t bpp) {
  const uint32_t nv_last = (uint32_t) (p0 + (int32_t) m) / ratio;
  ix_score_small_body(q, pooled, m, heads, p0, ratio, nv_last, stride, score, bt, bpp);
}

// a block a token: with more visible blocks than `blocks`, its top `blocks` by score (non-negative floats ordered as
// their bits; the lower block among equals) written in block order - sel::select_core, DeepSeek's selection
__device__ inline void ix_pick_body(const float* score, int32_t p0, uint32_t ratio, uint32_t blocks, uint32_t stride,
                                    uint32_t t, int32_t* out, int32_t* npick) {
  const uint32_t nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
  if (nv <= blocks) {
    if (threadIdx.x == 0) npick[t] = (int32_t) nv;
    return;
  }
  const uint32_t* key = (const uint32_t*) (score + (uint64_t) t * stride);
  int32_t* row = out + (uint64_t) t * blocks;
  sel::select_core(nv, blocks, [&](uint32_t j) { return key[j]; }, [&](uint32_t j, uint32_t slot) { row[slot] = (int32_t) j; });
  if (threadIdx.x == 0) npick[t] = (int32_t) blocks;
}

// 256-thread register-cached radix select for nv <= 256 * M (up to 4096 blocks = 16K context at ratio=4):
// ~1.1 KB LDS (vs 34 KB in 1024-thread select_core -> 8 blocks/CU instead of 1) and reads each score once into
// registers across all 4 radix passes + emit pass (bit-identical to sel::select_core).
template <uint32_t M>
__device__ inline void ix_pick_reg_body(const float* __restrict__ score, int32_t p0, uint32_t ratio, uint32_t blocks,
                                        uint32_t stride, uint32_t t, int32_t* __restrict__ out,
                                        int32_t* __restrict__ npick) {
  constexpr uint32_t kT = 256u, kW = 8u;
  __shared__ uint32_t hist[256], hw[kW], w_hi[kW + 1u], w_eq[kW + 1u];
  __shared__ uint32_t prefix, need, win_bin;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wv = tid >> 5;
  const uint32_t nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
  if (nv <= blocks) {
    if (tid == 0u) npick[t] = (int32_t) nv;
    return;
  }
  const uint32_t* key = (const uint32_t*) (score + (uint64_t) t * stride);
  uint32_t u[M];
  uint32_t act = 0u;
#pragma unroll
  for (uint32_t m = 0; m < M; m++) {
    const uint32_t c = m * kT + tid;
    if (c < nv) {
      u[m] = key[c];
      act |= 1u << m;
    } else {
      u[m] = 0u;
    }
  }
  if (tid == 0u) prefix = 0u, need = blocks;
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0u;
    __syncthreads();
#pragma unroll
    for (uint32_t m = 0; m < M; m++) {
      if ((act >> m) & 1u) atomicAdd(&hist[(u[m] >> shift) & 255u], 1u);
    }
    __syncthreads();
    const uint32_t c = hist[255u - tid];
    uint32_t s_inc = c;
#pragma unroll
    for (uint32_t o = 1u; o < 32u; o <<= 1) {
      const uint32_t v = __shfl_up(s_inc, o, 32);
      if (lane >= o) s_inc += v;
    }
    if (lane == 31u) hw[wv] = s_inc;
    __syncthreads();
    if (tid < 32u) {
      uint32_t x = tid < kW ? hw[tid] : 0u;
      const uint32_t own = x;
#pragma unroll
      for (uint32_t o = 1u; o < kW; o <<= 1) {
        const uint32_t v = __shfl_up(x, o, 32);
        if (tid >= o) x += v;
      }
      if (tid < kW) hw[tid] = x - own;
    }
    __syncthreads();
    const uint32_t cur_need = need;
    __syncthreads();
    const uint32_t inc = s_inc + hw[wv], acc = inc - c;
    if (acc < cur_need && inc >= cur_need) {
      const uint32_t wb = 255u - tid;
      win_bin = wb;
      prefix |= wb << shift;
      need = cur_need - acc;
    }
    __syncthreads();
    if (shift > 0) {
      const uint32_t wb = win_bin;
#pragma unroll
      for (uint32_t m = 0; m < M; m++)
        if (((u[m] >> shift) & 255u) != wb) act &= ~(1u << m);
    }
  }
  const uint32_t kth = prefix, final_need = need;
  int32_t* row = out + (uint64_t) t * blocks;
  const uint32_t below = (1u << lane) - 1u;
  uint32_t base_hi = 0u, base_eq = 0u;
#pragma unroll
  for (uint32_t m = 0; m < M; m++) {
    if (m * kT >= nv) break;
    const uint32_t c = m * kT + tid;
    const bool hi_ = c < nv && u[m] > kth, eq_ = c < nv && u[m] == kth;
    const uint32_t bh = (uint32_t) __ballot(hi_), be = (uint32_t) __ballot(eq_);
    if (lane == 0u) w_hi[wv] = (uint32_t) __popc(bh), w_eq[wv] = (uint32_t) __popc(be);
    __syncthreads();
    if (wv == 0u) {
      const uint32_t sh = lane < kW ? w_hi[lane] : 0u, se = lane < kW ? w_eq[lane] : 0u;
      uint32_t ph_inc = sh, pe_inc = se;
#pragma unroll
      for (uint32_t o = 1u; o < kW; o <<= 1) {
        const uint32_t uh = __shfl_up(ph_inc, o, 32), ue = __shfl_up(pe_inc, o, 32);
        if (lane >= o) ph_inc += uh, pe_inc += ue;
      }
      if (lane < kW) w_hi[lane] = ph_inc - sh, w_eq[lane] = pe_inc - se;
      if (lane == kW - 1u) w_hi[kW] = ph_inc, w_eq[kW] = pe_inc;
    }
    __syncthreads();
    const uint32_t ph = base_hi + w_hi[wv] + (uint32_t) __popc(bh & below);
    const uint32_t pe = base_eq + w_eq[wv] + (uint32_t) __popc(be & below);
    if (hi_ || (eq_ && pe < final_need)) row[ph + (pe < final_need ? pe : final_need)] = (int32_t) c;
    base_hi += w_hi[kW], base_eq += w_eq[kW];
    if (m + 1u < M) __syncthreads();
  }
  if (tid == 0u) npick[t] = (int32_t) blocks;
}

template <uint32_t M>
__global__ __launch_bounds__(256) void ix_pick_reg_kernel(const float* __restrict__ score, int32_t p0, uint32_t ratio,
                                                          uint32_t blocks, uint32_t stride, int32_t* __restrict__ out,
                                                          int32_t* __restrict__ npick) {
  ix_pick_reg_body<M>(score, p0, ratio, blocks, stride, blockIdx.x, out, npick);
}

template <uint32_t N, uint32_t M>
__global__ __launch_bounds__(256) void ix_pick_reg_runs_kernel(IxPickBatch<N> b, uint32_t ratio, uint32_t blocks,
                                                               const float* __restrict__ scratch) {
  const IxPickItem& item = b.r[blockIdx.y];
  if (blockIdx.x >= item.r.n_tok) return;
  ix_pick_reg_body<M>(scratch + item.score_off, item.r.pos0, ratio, blocks, item.nv_last, blockIdx.x, item.r.sel,
                      item.r.npick);
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_pick_kernel(const float* score, int32_t p0, uint32_t ratio,
                                                                      uint32_t blocks, uint32_t stride, int32_t* out,
                                                                      int32_t* npick) {
  ix_pick_body(score, p0, ratio, blocks, stride, blockIdx.x, out, npick);
}

// fast 1-thread/token npick fill when every token sees <= blocks (replaces n_tok 1024-thread blocks)
__global__ __launch_bounds__(launches::kThreads) void ix_npick_dense_kernel(uint32_t n_tok, int32_t p0, uint32_t ratio,
                                                                            int32_t* npick) {
  const uint32_t t = blockIdx.x * launches::kThreads + threadIdx.x;
  if (t < n_tok) npick[t] = (int32_t) ((uint32_t) (p0 + (int32_t) t + 1) / ratio);
}

// a small step's pick on many blocks: each of sel::kChunks chunks' top `blocks` (ix_chunk_kernel), then the
// top `blocks` of those (ix_merge_kernel) - the same blocks, in the same order (attn.hip's chunk_kernel)
__device__ inline void ix_chunk_body(const float* score, int32_t p0, uint32_t ratio, uint32_t blocks, uint32_t stride,
                                     uint32_t m, uint32_t t, uint32_t t_global, uint32_t* ckey, uint32_t* citem,
                                     uint32_t* ccount) {
  const uint32_t nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
  if (nv <= blocks) return;  // ix_merge_kernel's: every block
  const uint32_t per = (nv + sel::kChunks - 1) / sel::kChunks, lo = min(nv, m * per), hi = min(nv, lo + per);
  const uint32_t* key = (const uint32_t*) (score + (uint64_t) t * stride);
  uint32_t* ck = ckey + ((uint64_t) t_global * sel::kChunks + m) * blocks;
  uint32_t* ci = citem + ((uint64_t) t_global * sel::kChunks + m) * blocks;
  const uint32_t got = sel::select_core(hi - lo, blocks, [&](uint32_t c) { return key[lo + c]; },
                                        [&](uint32_t c, uint32_t slot) { ck[slot] = key[lo + c], ci[slot] = lo + c; });
  if (threadIdx.x == 0) ccount[(uint64_t) t_global * sel::kChunks + m] = got;
}

__device__ inline void ix_merge_body(int32_t p0, uint32_t ratio, uint32_t blocks, uint32_t t, uint32_t t_global,
                                     int32_t* out, int32_t* npick, const uint32_t* ckey, const uint32_t* citem,
                                     const uint32_t* ccount) {
  static_assert(sel::kChunks == 32, "wave-0 scan assumes 32 chunks");
  __shared__ uint32_t off[sel::kChunks + 1];
  const uint32_t nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
  if (nv <= blocks) {
    if (threadIdx.x == 0) npick[t] = (int32_t) nv;
    return;
  }
  if (threadIdx.x < sel::kChunks) {
    uint32_t v = ccount[(uint64_t) t_global * sel::kChunks + threadIdx.x];
    const uint32_t own = v;
#pragma unroll
    for (uint32_t o = 1; o < sel::kChunks; o <<= 1) {
      const uint32_t u = __shfl_up(v, o, 32);
      if (threadIdx.x >= o) v += u;
    }
    off[threadIdx.x] = v - own;
    if (threadIdx.x == sel::kChunks - 1u) off[sel::kChunks] = v;
  }
  __syncthreads();
  const uint32_t* ck = ckey + (uint64_t) t_global * sel::kChunks * blocks;
  const uint32_t* ci = citem + (uint64_t) t_global * sel::kChunks * blocks;
  int32_t* row = out + (uint64_t) t * blocks;
  sel::select_core(off[sel::kChunks], blocks, [&](uint32_t i) { return ck[sel::chunk_slot(off, blocks, i)]; },
                   [&](uint32_t i, uint32_t slot) { row[slot] = (int32_t) ci[sel::chunk_slot(off, blocks, i)]; });
  if (threadIdx.x == 0) npick[t] = (int32_t) blocks;
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_chunk_kernel(const float* score, int32_t p0, uint32_t ratio,
                                                                       uint32_t blocks, uint32_t stride,
                                                                       uint32_t* ckey, uint32_t* citem,
                                                                       uint32_t* ccount) {
  ix_chunk_body(score, p0, ratio, blocks, stride, blockIdx.x, blockIdx.y, blockIdx.y, ckey, citem, ccount);
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_merge_kernel(int32_t p0, uint32_t ratio, uint32_t blocks,
                                                                       int32_t* out, int32_t* npick,
                                                                       const uint32_t* ckey, const uint32_t* citem,
                                                                       const uint32_t* ccount) {
  ix_merge_body(p0, ratio, blocks, blockIdx.x, blockIdx.x, out, npick, ckey, citem, ccount);
}

template <uint32_t N>
__global__ __launch_bounds__(sel::kSelectThreads) void ix_chunk_runs_kernel(IxPickBatch<N> b, uint32_t ratio,
                                                                            uint32_t blocks, const float* scratch,
                                                                            uint32_t* ckey, uint32_t* citem,
                                                                            uint32_t* ccount) {
  const IxPickItem& item = b.r[blockIdx.z];
  if (blockIdx.y >= item.r.n_tok) return;
  ix_chunk_body(scratch + item.score_off, item.r.pos0, ratio, blocks, item.nv_last, blockIdx.x, blockIdx.y,
                item.tok_off + blockIdx.y, ckey, citem, ccount);
}

template <uint32_t N>
__global__ __launch_bounds__(sel::kSelectThreads) void ix_merge_runs_kernel(IxPickBatch<N> b, uint32_t ratio,
                                                                            uint32_t blocks, const uint32_t* ckey,
                                                                            const uint32_t* citem,
                                                                            const uint32_t* ccount) {
  const IxPickItem& item = b.r[blockIdx.y];
  if (blockIdx.x >= item.r.n_tok) return;
  ix_merge_body(item.r.pos0, ratio, blocks, blockIdx.x, item.tok_off + blockIdx.x, item.r.sel, item.r.npick, ckey,
                citem, ccount);
}

template <uint32_t N>
__global__ __launch_bounds__(256) void ix_score_small_runs_kernel(IxPickBatch<N> b, uint32_t heads, uint32_t ratio,
                                                                  uint32_t blocks, float* scratch) {
  const IxPickItem& item = b.r[blockIdx.y];
  if (item.nv_last <= blocks) return;
  const uint32_t bpp = item.r.page_size ? item.r.page_size / ratio : 0;
  ix_score_small_body(item.r.q, item.r.pooled, item.r.n_tok, heads, item.r.pos0, ratio, item.nv_last, item.nv_last,
                      scratch + item.score_off, item.r.block_table, bpp);
}

template <uint32_t N>
__global__ __launch_bounds__(sel::kSelectThreads) void ix_pick_runs_kernel(IxPickBatch<N> b, uint32_t ratio,
                                                                           uint32_t blocks, const float* scratch) {
  const IxPickItem& item = b.r[blockIdx.y];
  if (blockIdx.x >= item.r.n_tok) return;
  ix_pick_body(scratch + item.score_off, item.r.pos0, ratio, blocks, item.nv_last, blockIdx.x, item.r.sel,
               item.r.npick);
}

__global__ __launch_bounds__(kDim) void ix_q_ctrl_kernel(Q4xIxQCtrl ctrl, uint32_t heads, Q4xRope rope, const float* w,
                                                         float eps) {
  const uint32_t r = blockIdx.z;
  const uint64_t t0 = ctrl.off[r];
  const uint32_t n_tok = ctrl.len[r];
  const int32_t pos0 = ctrl.pos0[r];
  const uint32_t h = blockIdx.x;
  const float* x = ctrl.x + t0 * heads * kDim;
  float* q = ctrl.q + t0 * heads * kDim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t i = ((uint64_t) t * heads + h) * kDim + threadIdx.x;
    q[i] = norm_rope(x[i], w, eps, (float) (pos0 + (int32_t) t), nullptr, rope);
  }
}

__global__ __launch_bounds__(kDim) void ix_pool_ring1_ctrl_kernel(Q4xIxPoolCtrl ctrl, uint32_t ratio,
                                                                  uint32_t ring_rows, Q4xRope rope, const float* w,
                                                                  float eps) {
  const uint32_t r = blockIdx.x;
  const uint64_t t0 = ctrl.off[r];
  const int32_t pos0 = ctrl.pos0[r];
  const uint32_t p = (uint32_t) pos0;
  const float* raw = ctrl.raw + t0 * kDim;
  float* ring = ctrl.rings[r];
  if ((p + 1u) % ratio == 0u) {
    const uint32_t j = p / ratio;
    const uint32_t bpp = ctrl.page_size / ratio;
    ix_pool_body(j, raw, pos0, nullptr, ratio, ring, ring_rows, rope, w, eps, ctrl.pooled, ctrl.pages[r], bpp);
  }
  ring[(uint64_t) (p % ring_rows) * kDim + threadIdx.x] = raw[threadIdx.x];
}

__global__ __launch_bounds__(kDim) void ix_pool_ctrl_kernel(Q4xIxPoolCtrl ctrl, uint32_t ratio, uint32_t ring_rows,
                                                            Q4xRope rope, const float* w, float eps) {
  const uint32_t r = blockIdx.y;
  const int32_t pos0 = ctrl.pos0[r];
  const uint32_t n_tok = ctrl.len[r];
  const uint32_t j0 = (uint32_t) pos0 / ratio, j1 = ((uint32_t) pos0 + n_tok) / ratio;
  const uint32_t j = j0 + blockIdx.x;
  if (j >= j1) return;
  const uint32_t bpp = ctrl.page_size / ratio;
  ix_pool_body(j, ctrl.raw + (uint64_t) ctrl.off[r] * kDim, pos0, nullptr, ratio, ctrl.rings[r], ring_rows, rope, w,
               eps, ctrl.pooled, ctrl.pages[r], bpp);
}

__global__ __launch_bounds__(kDim) void ix_ring_ctrl_kernel(Q4xIxPoolCtrl ctrl, uint32_t ring_rows) {
  const uint32_t r = blockIdx.y;
  const uint32_t n_tok = ctrl.len[r];
  const uint32_t t0 = n_tok > ring_rows ? n_tok - ring_rows : 0u;
  const uint32_t t = t0 + blockIdx.x;
  if (t >= n_tok) return;
  const int32_t pos0 = ctrl.pos0[r];
  const float* raw = ctrl.raw + (uint64_t) ctrl.off[r] * kDim;
  ctrl.rings[r][(uint64_t) ((uint32_t) (pos0 + (int32_t) t) % ring_rows) * kDim + threadIdx.x] =
      raw[(uint64_t) t * kDim + threadIdx.x];
}

__global__ __launch_bounds__(256) void ix_score_small_ctrl_kernel(Q4xIxPickCtrl ctrl, uint32_t heads, uint32_t ratio,
                                                                  uint32_t blocks, float* scratch) {
  const uint32_t r = blockIdx.y;
  const uint32_t nv_last = ctrl.nv_last[r];
  if (nv_last <= blocks) return;
  const uint64_t t0 = ctrl.off[r];
  const uint32_t bpp = ctrl.page_size / ratio;
  ix_score_small_body(ctrl.q + t0 * heads * kDim, ctrl.pooled, ctrl.len[r], heads, ctrl.pos0[r], ratio, nv_last,
                      nv_last, scratch + ctrl.score_off[r], ctrl.pages[r], bpp);
}

template <uint32_t M>
__global__ __launch_bounds__(256) void ix_pick_reg_ctrl_kernel(Q4xIxPickCtrl ctrl, uint32_t ratio, uint32_t blocks,
                                                               const float* __restrict__ scratch) {
  const uint32_t r = blockIdx.y;
  if (blockIdx.x >= ctrl.len[r]) return;
  const uint64_t t0 = ctrl.off[r];
  ix_pick_reg_body<M>(scratch + ctrl.score_off[r], ctrl.pos0[r], ratio, blocks, ctrl.nv_last[r], blockIdx.x,
                      ctrl.sel + t0 * blocks, ctrl.npick + t0);
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_pick_ctrl_kernel(Q4xIxPickCtrl ctrl, uint32_t ratio,
                                                                           uint32_t blocks, const float* scratch) {
  const uint32_t r = blockIdx.y;
  if (blockIdx.x >= ctrl.len[r]) return;
  const uint64_t t0 = ctrl.off[r];
  ix_pick_body(scratch + ctrl.score_off[r], ctrl.pos0[r], ratio, blocks, ctrl.nv_last[r], blockIdx.x,
               ctrl.sel + t0 * blocks, ctrl.npick + t0);
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_chunk_ctrl_kernel(Q4xIxPickCtrl ctrl, uint32_t ratio,
                                                                            uint32_t blocks, const float* scratch,
                                                                            uint32_t* ckey, uint32_t* citem,
                                                                            uint32_t* ccount) {
  const uint32_t r = blockIdx.z;
  if (blockIdx.y >= ctrl.len[r] || ctrl.nv_last[r] <= blocks) return;
  ix_chunk_body(scratch + ctrl.score_off[r], ctrl.pos0[r], ratio, blocks, ctrl.nv_last[r], blockIdx.x, blockIdx.y,
                ctrl.off[r] + blockIdx.y, ckey, citem, ccount);
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_merge_ctrl_kernel(Q4xIxPickCtrl ctrl, uint32_t ratio,
                                                                            uint32_t blocks, const uint32_t* ckey,
                                                                            const uint32_t* citem,
                                                                            const uint32_t* ccount) {
  const uint32_t r = blockIdx.y;
  if (blockIdx.x >= ctrl.len[r]) return;
  const uint64_t t0 = ctrl.off[r];
  ix_merge_body(ctrl.pos0[r], ratio, blocks, blockIdx.x, (uint32_t) t0 + blockIdx.x, ctrl.sel + t0 * blocks,
                ctrl.npick + t0, ckey, citem, ccount);
}

template <uint32_t N>
bool launch_ix_q_n(const Q4xIxQRun* runs, uint32_t m, uint32_t heads, const Q4xRope& rope, const float* norm, float eps,
                   hipStream_t s) {
  IxQBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  ix_q_runs_kernel<N><<<dim3(heads, launches::grid_y(max_tok), m), kDim, 0, s>>>(b, heads, rope, norm, eps);
  return ok();
}

template <uint32_t N>
bool launch_ix_pool_n(const Q4xIxPoolRun* runs, uint32_t m, uint32_t ratio, uint32_t ring_rows, const Q4xRope& rope,
                      const float* norm, float eps, hipStream_t s) {
  IxPoolBatch<N> b{};
  uint32_t max_j = 0, max_ring = 0;
  bool all_one = true;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok != 1) all_one = false;
    const uint32_t j0 = (uint32_t) b.r[i].pos0 / ratio, j1 = ((uint32_t) b.r[i].pos0 + b.r[i].n_tok) / ratio;
    if (j1 - j0 > max_j) max_j = j1 - j0;
    const uint32_t rcnt = b.r[i].n_tok > ring_rows ? ring_rows : b.r[i].n_tok;
    if (rcnt > max_ring) max_ring = rcnt;
  }
  if (all_one && max_j > 0) {
    ix_pool_ring1_runs_kernel<N><<<m, kDim, 0, s>>>(b, ratio, ring_rows, rope, norm, eps);
    return ok();
  }
  if (max_j > 0) {
    ix_pool_runs_kernel<N><<<dim3(max_j, m), kDim, 0, s>>>(b, ratio, ring_rows, rope, norm, eps);
    if (!ok()) return false;
  }
  ix_ring_runs_kernel<N><<<dim3(max_ring, m), kDim, 0, s>>>(b, ring_rows);
  return ok();
}

template <uint32_t N>
bool launch_ix_pick_n(const IxPickItem* items, uint32_t m, uint32_t max_tok, uint32_t sum_tok, uint32_t max_nv_scored,
                      uint64_t score_used, uint64_t scratch_floats, uint32_t heads, uint32_t ratio, uint32_t blocks,
                      float* scratch, hipStream_t s) {
  IxPickBatch<N> b{};
  for (uint32_t i = 0; i < m; i++) b.r[i] = items[i];
  if (max_nv_scored > 0) {
    ix_score_small_runs_kernel<N><<<dim3((max_nv_scored + kOB - 1) / kOB, m), 256, 0, s>>>(b, heads, ratio, blocks,
                                                                                           scratch);
    if (!ok()) return false;
  }
  if (max_nv_scored > 0 && sel::chunked(sum_tok, max_nv_scored, blocks) &&
      scratch_floats >= score_used + sel::chunk_words(sum_tok, blocks)) {
    uint32_t* ck = (uint32_t*) (scratch + score_used);
    uint32_t* ci = ck + (uint64_t) sum_tok * sel::kChunks * blocks;
    uint32_t* cc = ci + (uint64_t) sum_tok * sel::kChunks * blocks;
    ix_chunk_runs_kernel<N><<<dim3(sel::kChunks, max_tok, m), sel::kSelectThreads, 0, s>>>(b, ratio, blocks, scratch,
                                                                                           ck, ci, cc);
    if (!ok()) return false;
    ix_merge_runs_kernel<N><<<dim3(max_tok, m), sel::kSelectThreads, 0, s>>>(b, ratio, blocks, ck, ci, cc);
    return ok();
  }
  if (max_nv_scored <= 1024u)
    ix_pick_reg_runs_kernel<N, 4><<<dim3(max_tok, m), 256, 0, s>>>(b, ratio, blocks, scratch);
  else if (max_nv_scored <= 2048u)
    ix_pick_reg_runs_kernel<N, 8><<<dim3(max_tok, m), 256, 0, s>>>(b, ratio, blocks, scratch);
  else if (max_nv_scored <= 4096u)
    ix_pick_reg_runs_kernel<N, 16><<<dim3(max_tok, m), 256, 0, s>>>(b, ratio, blocks, scratch);
  else
    ix_pick_runs_kernel<N><<<dim3(max_tok, m), sel::kSelectThreads, 0, s>>>(b, ratio, blocks, scratch);
  return ok();
}

}  // namespace

// a rotation the indexer's head takes: its dims within the head, pairs whole, valid theta & mpos axes
static bool rope_ok(const Q4xRope* r, bool has_mpos) {
  if (!r || !r->dim || r->dim > (uint32_t) kDim || r->dim % 2 || !r->pairs || r->pairs > r->dim / 2 ||
      (r->theta != Q4X_THETA_GGML && r->theta != Q4X_THETA_HF))
    return false;
  if (has_mpos)
    for (uint32_t i = 0; i < r->pairs; i++)
      if (r->axis[i] >= 3) return false;
  return true;
}

static bool page_ok(const int32_t* bt, uint32_t page_size, uint32_t ratio) {
  if (!bt && !page_size) return true;
  return bt && page_size >= ratio && paged::is_pow2(page_size) && page_size % ratio == 0;
}

static bool ix_pick_one(const Q4xIxPickRun& r, uint32_t heads, uint32_t ratio, uint32_t blocks, float* scratch,
                        uint64_t scratch_floats, void* stream) {
  if (!r.q || !r.pooled || !scratch || !r.sel || !r.npick || !r.n_tok || !heads || heads > kMaxHeads || ratio < 2 ||
      !blocks || r.pos0 < 0 || (uint64_t) r.pos0 + r.n_tok > (uint64_t) INT32_MAX ||
      !page_ok(r.block_table, r.page_size, ratio))
    return false;
  const uint32_t nv_max = (uint32_t) (r.pos0 + (int32_t) r.n_tok) / ratio;
  if (nv_max <= blocks) {
    ix_npick_dense_kernel<<<launches::grid(r.n_tok), launches::kThreads, 0, st(stream)>>>(r.n_tok, r.pos0, ratio,
                                                                                          r.npick);
    return ok();
  }
  if (scratch_floats < nv_max) return false;
  const uint32_t bpp = r.page_size ? r.page_size / ratio : 0;
  const uint32_t piece = q4x_ix_piece(r.n_tok, nv_max, scratch_floats);
  if (!piece) return false;
  for (uint32_t t0 = 0; t0 < r.n_tok; t0 += piece) {
    const uint32_t n = r.n_tok - t0 < piece ? r.n_tok - t0 : piece;
    const int32_t p0 = r.pos0 + (int32_t) t0;
    const uint32_t nv = (uint32_t) (p0 + (int32_t) n) / ratio;
    if (nv > blocks) {
      if (!g_score_naive && n <= kOneTok)
        ix_score_small_kernel<<<(nv + kOB - 1) / kOB, 256, 0, st(stream)>>>(r.q + (uint64_t) t0 * heads * kDim,
                                                                            r.pooled, n, heads, p0, ratio, nv, scratch,
                                                                            r.block_table, bpp);
      else if (g_score_naive || n < kBlockedFrom || (uintptr_t) r.q % 16u != 0u || (uintptr_t) r.pooled % 16u != 0u)
        ix_score_kernel<<<dim3((nv + kTB - 1) / kTB, launches::grid_y((n + kTT - 1) / kTT)), 256, 0, st(stream)>>>(
            r.q + (uint64_t) t0 * heads * kDim, r.pooled, n, heads, p0, ratio, nv, scratch, r.block_table, bpp);
      else
        ix_score_blocked_kernel<<<dim3((nv + kBB - 1) / kBB, launches::grid_y((n + kBT - 1) / kBT)), kBThreads, 0,
                                  st(stream)>>>(r.q + (uint64_t) t0 * heads * kDim, r.pooled, n, heads, p0, ratio, nv,
                                                scratch, r.block_table, bpp);
      if (!ok()) return false;
    }
    const uint64_t score_floats = (uint64_t) n * nv;
    if (n <= launches::kMaxGridY && sel::chunked(n, nv, blocks) &&
        scratch_floats >= score_floats + sel::chunk_words(n, blocks)) {
      uint32_t* ck = (uint32_t*) (scratch + score_floats);
      uint32_t* ci = ck + (uint64_t) n * sel::kChunks * blocks;
      uint32_t* cc = ci + (uint64_t) n * sel::kChunks * blocks;
      ix_chunk_kernel<<<dim3(sel::kChunks, n), sel::kSelectThreads, 0, st(stream)>>>(scratch, p0, ratio, blocks, nv,
                                                                                     ck, ci, cc);
      if (!ok()) return false;
      ix_merge_kernel<<<n, sel::kSelectThreads, 0, st(stream)>>>(p0, ratio, blocks, r.sel + (uint64_t) t0 * blocks,
                                                                  r.npick + t0, ck, ci, cc);
    } else if (nv <= 1024u) {
      ix_pick_reg_kernel<4><<<n, 256, 0, st(stream)>>>(scratch, p0, ratio, blocks, nv,
                                                       r.sel + (uint64_t) t0 * blocks, r.npick + t0);
    } else if (nv <= 2048u) {
      ix_pick_reg_kernel<8><<<n, 256, 0, st(stream)>>>(scratch, p0, ratio, blocks, nv,
                                                       r.sel + (uint64_t) t0 * blocks, r.npick + t0);
    } else if (nv <= 4096u) {
      ix_pick_reg_kernel<16><<<n, 256, 0, st(stream)>>>(scratch, p0, ratio, blocks, nv,
                                                        r.sel + (uint64_t) t0 * blocks, r.npick + t0);
    } else {
      ix_pick_kernel<<<n, sel::kSelectThreads, 0, st(stream)>>>(scratch, p0, ratio, blocks, nv,
                                                                 r.sel + (uint64_t) t0 * blocks, r.npick + t0);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool q4x_ix_q_runs(const Q4xIxQRun* runs, uint32_t n_runs, uint32_t heads, const Q4xRope* rope,
                              const float* norm, float eps, void* stream) {
  if (!runs || !n_runs || !heads || !norm || !launches::eps_ok(eps)) return false;
  bool any_mpos = false;
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].x || !runs[i].q || !runs[i].n_tok || runs[i].pos0 < 0 ||
        (uint64_t) runs[i].pos0 + runs[i].n_tok > (uint64_t) INT32_MAX)
      return false;
    any_mpos |= runs[i].mpos != nullptr;
  }
  if (!rope_ok(rope, any_mpos)) return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_IX_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_IX_RUNS_MAX ? n_runs - r0 : Q4X_IX_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_ix_q_n<1>(runs + r0, m, heads, *rope, norm, eps, s)
                      : m <= 8 ? launch_ix_q_n<8>(runs + r0, m, heads, *rope, norm, eps, s)
                               : launch_ix_q_n<Q4X_IX_RUNS_MAX>(runs + r0, m, heads, *rope, norm, eps, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool q4x_ix_q(const float* x, uint32_t n_tok, uint32_t heads, const Q4xRope* rope, const float* norm,
                         float eps, int32_t pos0, float* q, void* stream) {
  const Q4xIxQRun r = {x, q, n_tok, pos0, nullptr};
  return q4x_ix_q_runs(&r, 1, heads, rope, norm, eps, stream);
}

extern "C" bool q4x_ix_pool_runs(const Q4xIxPoolRun* runs, uint32_t n_runs, uint32_t ratio, uint32_t ring_rows,
                                 const Q4xRope* rope, const float* norm, float eps, void* stream) {
  if (!runs || !n_runs || ratio < 2 || ring_rows < ratio - 1 || !norm || !launches::eps_ok(eps)) return false;
  bool any_mpos = false;
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].raw || !runs[i].ring || !runs[i].pooled || !runs[i].n_tok || runs[i].pos0 < 0 ||
        (uint64_t) runs[i].pos0 + runs[i].n_tok > (uint64_t) INT32_MAX ||
        !page_ok(runs[i].block_table, runs[i].page_size, ratio))
      return false;
    any_mpos |= runs[i].mpos != nullptr;
  }
  if (!rope_ok(rope, any_mpos)) return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_IX_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_IX_RUNS_MAX ? n_runs - r0 : Q4X_IX_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_ix_pool_n<1>(runs + r0, m, ratio, ring_rows, *rope, norm, eps, s)
                      : m <= 8 ? launch_ix_pool_n<8>(runs + r0, m, ratio, ring_rows, *rope, norm, eps, s)
                               : launch_ix_pool_n<Q4X_IX_RUNS_MAX>(runs + r0, m, ratio, ring_rows, *rope, norm, eps, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool q4x_ix_pool(const float* raw, uint32_t n_tok, int32_t pos0, uint32_t ratio, float* ring,
                            uint32_t ring_rows, const Q4xRope* rope, const float* norm, float eps, float* pooled,
                            void* stream) {
  const Q4xIxPoolRun r = {raw, ring, pooled, n_tok, pos0, nullptr, 0, nullptr};
  return q4x_ix_pool_runs(&r, 1, ratio, ring_rows, rope, norm, eps, stream);
}

extern "C" uint64_t q4x_ix_scratch(uint32_t max_ctx, uint32_t ratio) {
  // room for kScoreTokens tokens' rows - a piece the blocked scores' tiles whole
  const uint64_t row = ratio ? max_ctx / ratio : 0, want = row * kScoreTokens;
  return want > kScoreBudget ? want : kScoreBudget;
}

extern "C" uint32_t q4x_ix_piece(uint32_t n_tok, uint32_t nv_max, uint64_t scratch_floats) {
  if (!n_tok || !nv_max || scratch_floats < nv_max) return 0u;
  // Keep per-piece scores MALL/L3-resident (~16 MiB = kScoreBudget), while guaranteeing at least one full kBT
  // (32-token) tile up to 1M context (32 MiB at nv_max=262144, exact Strix Halo MALL size; empirically fastest
  // over 64/128-token pieces which spill MALL in ix_pick_kernel).
  const uint64_t min_tile = (uint64_t) kBT * nv_max;
  const uint64_t want_cap = min_tile > kScoreBudget ? min_tile : kScoreBudget;
  const uint64_t cap = want_cap < scratch_floats ? want_cap : scratch_floats;
  uint32_t piece = cap / nv_max < n_tok ? (uint32_t) (cap / nv_max) : n_tok;
  if (piece >= (uint32_t) kBT && piece < n_tok) piece = (piece / (uint32_t) kBT) * (uint32_t) kBT;
  return piece ? piece : 1u;
}

extern "C" void q4x_ix_score_naive(bool on) { g_score_naive = on; }

extern "C" bool q4x_ix_pick(const float* q, const float* pooled, uint32_t n_tok, uint32_t heads, int32_t pos0,
                            uint32_t ratio, uint32_t blocks, float* scratch, uint64_t scratch_floats, int32_t* sel,
                            int32_t* npick, void* stream) {
  const Q4xIxPickRun r = {q, pooled, sel, npick, n_tok, pos0, nullptr, 0};
  return ix_pick_one(r, heads, ratio, blocks, scratch, scratch_floats, stream);
}

extern "C" bool q4x_ix_pick_runs(const Q4xIxPickRun* runs, uint32_t n_runs, uint32_t heads, uint32_t ratio,
                                 uint32_t blocks, float* scratch, uint64_t scratch_floats, void* stream) {
  if (!runs || !n_runs || !scratch || !heads || heads > kMaxHeads || ratio < 2 || !blocks) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].q || !runs[i].pooled || !runs[i].sel || !runs[i].npick || !runs[i].n_tok || runs[i].pos0 < 0 ||
        (uint64_t) runs[i].pos0 + runs[i].n_tok > (uint64_t) INT32_MAX ||
        !page_ok(runs[i].block_table, runs[i].page_size, ratio))
      return false;
  if (n_runs == 1) return ix_pick_one(runs[0], heads, ratio, blocks, scratch, scratch_floats, stream);
  const hipStream_t s = st(stream);
  uint32_t i = 0;
  while (i < n_runs) {
    if (g_score_naive || runs[i].n_tok > kOneTok) {
      if (!ix_pick_one(runs[i], heads, ratio, blocks, scratch, scratch_floats, stream)) return false;
      i++;
      continue;
    }
    IxPickItem items[Q4X_IX_RUNS_MAX];
    uint32_t m = 0, max_tok = 0, sum_tok = 0, max_nv_scored = 0;
    uint64_t used = 0;
    while (i < n_runs && m < Q4X_IX_RUNS_MAX && runs[i].n_tok <= kOneTok) {
      const uint32_t nv = (uint32_t) (runs[i].pos0 + (int32_t) runs[i].n_tok) / ratio;
      const uint64_t need = nv > blocks ? (uint64_t) runs[i].n_tok * nv : 0;
      if (need > scratch_floats) break;
      if (m > 0 && used + need > scratch_floats) break;
      items[m] = {runs[i], used, nv, sum_tok};
      used += need;
      sum_tok += runs[i].n_tok;
      if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
      if (nv > blocks && nv > max_nv_scored) max_nv_scored = nv;
      m++, i++;
    }
    if (m == 0) {
      if (!ix_pick_one(runs[i], heads, ratio, blocks, scratch, scratch_floats, stream)) return false;
      i++;
      continue;
    }
    const bool ok_l =
        m == 1 ? ix_pick_one(items[0].r, heads, ratio, blocks, scratch, scratch_floats, stream)
               : m <= 8 ? launch_ix_pick_n<8>(items, m, max_tok, sum_tok, max_nv_scored, used, scratch_floats, heads,
                                              ratio, blocks, scratch, s)
                        : launch_ix_pick_n<Q4X_IX_RUNS_MAX>(items, m, max_tok, sum_tok, max_nv_scored, used,
                                                            scratch_floats, heads, ratio, blocks, scratch, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool q4x_ix_q_ctrl(const Q4xIxQCtrl* ctrl, uint32_t heads, const Q4xRope* rope, const float* norm,
                              float eps, void* stream) {
  if (!ctrl || !ctrl->n_runs || ctrl->n_runs > launches::kMaxGridY || !ctrl->max_len || !ctrl->x || !ctrl->q ||
      !ctrl->pos0 || !ctrl->off || !ctrl->len || !heads || !norm || !launches::eps_ok(eps) || !rope_ok(rope, false))
    return false;
  ix_q_ctrl_kernel<<<dim3(heads, launches::grid_y(ctrl->max_len), ctrl->n_runs), kDim, 0, st(stream)>>>(
      *ctrl, heads, *rope, norm, eps);
  return ok();
}

extern "C" bool q4x_ix_pool_ctrl(const Q4xIxPoolCtrl* ctrl, uint32_t ratio, uint32_t ring_rows, const Q4xRope* rope,
                                 const float* norm, float eps, void* stream) {
  if (!ctrl || !ctrl->n_runs || ctrl->n_runs > launches::kMaxGridY || !ctrl->max_len || !ctrl->raw || !ctrl->pooled ||
      !ctrl->rings || !ctrl->pos0 || !ctrl->off || !ctrl->len || !ctrl->pages || ratio < 2 || ring_rows < ratio - 1 ||
      !norm || !launches::eps_ok(eps) || !page_ok(reinterpret_cast<const int32_t*>(1), ctrl->page_size, ratio) ||
      !rope_ok(rope, false))
    return false;
  const hipStream_t s = st(stream);
  if (ctrl->max_len == 1u) {
    ix_pool_ring1_ctrl_kernel<<<ctrl->n_runs, kDim, 0, s>>>(*ctrl, ratio, ring_rows, *rope, norm, eps);
    return ok();
  }
  const uint32_t max_j = (ctrl->max_len + ratio - 1u) / ratio;
  const uint32_t max_ring = ctrl->max_len < ring_rows ? ctrl->max_len : ring_rows;
  ix_pool_ctrl_kernel<<<dim3(max_j, ctrl->n_runs), kDim, 0, s>>>(*ctrl, ratio, ring_rows, *rope, norm, eps);
  if (!ok()) return false;
  ix_ring_ctrl_kernel<<<dim3(max_ring, ctrl->n_runs), kDim, 0, s>>>(*ctrl, ring_rows);
  return ok();
}

extern "C" bool q4x_ix_pick_ctrl(const Q4xIxPickCtrl* ctrl, uint32_t heads, uint32_t ratio, uint32_t blocks,
                                 float* scratch, uint64_t scratch_floats, void* stream) {
  if (!ctrl || !ctrl->n_runs || ctrl->n_runs > launches::kMaxGridY || !ctrl->n_tok || !ctrl->max_len ||
      ctrl->max_len > kOneTok || !ctrl->nv_cap || !ctrl->q || !ctrl->pooled || !ctrl->sel || !ctrl->npick ||
      !ctrl->pos0 || !ctrl->off || !ctrl->len || !ctrl->nv_last || !ctrl->score_off || !ctrl->pages || !scratch ||
      !heads || heads > kMaxHeads || ratio < 2 || !blocks ||
      !page_ok(reinterpret_cast<const int32_t*>(1), ctrl->page_size, ratio))
    return false;
  const hipStream_t s = st(stream);
  ix_score_small_ctrl_kernel<<<dim3((ctrl->nv_cap + kOB - 1u) / kOB, ctrl->n_runs), 256, 0, s>>>(
      *ctrl, heads, ratio, blocks, scratch);
  if (!ok()) return false;
  const uint64_t cw = sel::chunk_words(ctrl->n_tok, blocks);
  if (ctrl->chunked && scratch_floats >= cw) {
    uint32_t* ck = (uint32_t*) (scratch + (scratch_floats - cw));
    uint32_t* ci = ck + (uint64_t) ctrl->n_tok * sel::kChunks * blocks;
    uint32_t* cc = ci + (uint64_t) ctrl->n_tok * sel::kChunks * blocks;
    ix_chunk_ctrl_kernel<<<dim3(sel::kChunks, ctrl->max_len, ctrl->n_runs), sel::kSelectThreads, 0, s>>>(
        *ctrl, ratio, blocks, scratch, ck, ci, cc);
    if (!ok()) return false;
    ix_merge_ctrl_kernel<<<dim3(ctrl->max_len, ctrl->n_runs), sel::kSelectThreads, 0, s>>>(*ctrl, ratio, blocks, ck,
                                                                                            ci, cc);
    return ok();
  }
  if (ctrl->nv_cap <= 1024u)
    ix_pick_reg_ctrl_kernel<4><<<dim3(ctrl->max_len, ctrl->n_runs), 256, 0, s>>>(*ctrl, ratio, blocks, scratch);
  else if (ctrl->nv_cap <= 2048u)
    ix_pick_reg_ctrl_kernel<8><<<dim3(ctrl->max_len, ctrl->n_runs), 256, 0, s>>>(*ctrl, ratio, blocks, scratch);
  else if (ctrl->nv_cap <= 4096u)
    ix_pick_reg_ctrl_kernel<16><<<dim3(ctrl->max_len, ctrl->n_runs), 256, 0, s>>>(*ctrl, ratio, blocks, scratch);
  else
    ix_pick_ctrl_kernel<<<dim3(ctrl->max_len, ctrl->n_runs), sel::kSelectThreads, 0, s>>>(*ctrl, ratio, blocks, scratch);
  return ok();
}
