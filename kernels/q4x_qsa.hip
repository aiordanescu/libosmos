// QSA's indexer (include/osmos/gpu/q4x_ops.h, q4x_ix_*; DESIGN.md, "QSA"): its query's norm and rotation, the keys'
// blocks pooled, a token's scores against them and its top blocks - llama.cpp's build_qsa_sel in its order mode
#include "block.h"
#include "launch.h"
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
// the blocked scores from a step of this many tokens: below it its 64-token tile mostly empty, the plain kernel
// faster; the same bits either way
constexpr uint32_t kBlockedFrom = 32;


// a block of kDim threads, x its value d: x normed (its L2 over the block) times w, then its first rope.dim rotated in
// pairs (i, i + dim / 2) at position pos - q4x_qk's rotation (rope_cs: the running product, YaRN's where it has it)
__device__ float norm_rope(float x, const float* w, float eps, float pos, const int32_t* mpos, const Q4xRope& rope) {
  __shared__ float lds[kDim], y[kDim];
  const uint32_t d = threadIdx.x;
  const float r = 1.0f / sqrtf(block_sum<kDim>(x * x, lds) / (float) kDim + eps);
  y[d] = x * r * w[d];
  __syncthreads();
  float v = y[d];
  const uint32_t half = rope.dim / 2;
  if (d < rope.dim) {
    const uint32_t i = d % half;
    float c, s;
    rope_cs(rope, rope_at(rope, mpos, pos, i), i, &c, &s);
    const float x0 = y[i], x1 = y[i + half];
    v = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
  }
  return v;
}

// a block a (head, token)
__global__ __launch_bounds__(kDim) void ix_q_kernel(const float* x, uint32_t n_tok, uint32_t heads, Q4xRope rope,
                                                    const float* w, float eps, int32_t pos0, const int32_t* mpos,
                                                    float* q) {
  const uint32_t h = blockIdx.x;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t i = ((uint64_t) t * heads + h) * kDim + threadIdx.x;
    q[i] = norm_rope(x[i], w, eps, (float) (pos0 + (int32_t) t), mpos ? mpos + (uint64_t) t * 3 : nullptr, rope);
  }
}

// a block a pooled block j: its members summed in order, times 1 / ratio, normed and rotated at its first
__device__ inline void ix_pool_body(uint32_t j, const float* raw, int32_t pos0, const int32_t* mpos, uint32_t ratio,
                                    const float* ring, uint32_t ring_rows, const Q4xRope& rope, const float* w,
                                    float eps, float* pooled, const int32_t* bt, uint32_t bpp) {
  const uint32_t d = threadIdx.x;
  float sum = 0.0f;
  for (uint32_t m = 0; m < ratio; m++) {
    const int32_t p = (int32_t) (ratio * j + m);
    sum += p < pos0 ? ring[(uint64_t) (p % ring_rows) * kDim + d] : raw[(uint64_t) (p - pos0) * kDim + d];
  }
  const float mean = sum * (1.0f / (float) ratio);
  const uint32_t pj = bt ? (uint32_t) bt[j / bpp] * bpp + (j % bpp) : j;
  const int32_t first = (int32_t) (ratio * j); /* the block's first member: its position (mpos' rows from pos0 back) */
  pooled[(uint64_t) pj * kDim + d] =
      norm_rope(mean, w, eps, (float) first, mpos ? mpos + (int64_t) (first - pos0) * 3 : nullptr, rope);
}

__global__ __launch_bounds__(kDim) void ix_pool_kernel(const float* raw, int32_t pos0, const int32_t* mpos,
                                                       uint32_t ratio, const float* ring, uint32_t ring_rows,
                                                       uint32_t j0, Q4xRope rope, const float* w, float eps,
                                                       float* pooled, const int32_t* bt, uint32_t bpp) {
  ix_pool_body(j0 + blockIdx.x, raw, pos0, mpos, ratio, ring, ring_rows, rope, w, eps, pooled, bt, bpp);
}

// a block a step's token t0 + blockIdx.x: its raw key into the ring
__global__ __launch_bounds__(kDim) void ix_ring_kernel(const float* raw, int32_t pos0, uint32_t t0, float* ring,
                                                       uint32_t ring_rows) {
  const uint32_t t = t0 + blockIdx.x;
  ring[(uint64_t) ((uint32_t) (pos0 + (int32_t) t) % ring_rows) * kDim + threadIdx.x] = raw[(uint64_t) t * kDim + threadIdx.x];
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

// a tile of kTT tokens x kTB blocks: each (token, visible block) score - the heads in order, each its dot product's
// dims in order, relu, times 1 / sqrt(kDim) - the same sums whatever tile or piece holds it
__global__ __launch_bounds__(256) void ix_score_kernel(const float* q, const float* pooled, uint32_t m, uint32_t heads,
                                                       int32_t p0, uint32_t ratio, uint32_t stride, float* score,
                                                       const int32_t* bt, uint32_t bpp) {
  __shared__ float qs[kTT][kMaxHeads * kDim + 1], ks[kTB][kDim];
  __shared__ uint32_t krow[kTB];
  const uint32_t tt = blockIdx.y * kTT, tb = blockIdx.x * kTB;
  const uint32_t t_last = tt + kTT - 1 < m ? tt + kTT - 1 : m - 1;
  const uint32_t nv_last = (uint32_t) (p0 + (int32_t) t_last + 1) / ratio;
  if (tb >= nv_last) return;  // past every visible block of the tile's tokens
  if (threadIdx.x < kTB) {
    const uint32_t b = tb + threadIdx.x;
    krow[threadIdx.x] = b < nv_last ? (bt ? (uint32_t) bt[b / bpp] * bpp + (b % bpp) : b) : 0;
  }
  __syncthreads();
  const uint32_t qw = heads * kDim;
  for (uint32_t i = threadIdx.x; i < kTT * qw; i += 256) {
    const uint32_t r = i / qw, c = i % qw;
    qs[r][c] = tt + r < m ? q[(uint64_t) (tt + r) * qw + c] : 0.0f;
  }
  for (uint32_t i = threadIdx.x; i < kTB * kDim; i += 256) {
    const uint32_t r = i / kDim, d = i % kDim;
    ks[r][d] = tb + r < nv_last ? pooled[(uint64_t) krow[r] * kDim + d] : 0.0f;
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf((float) kDim);
  const uint32_t tl = threadIdx.x % kTT, t = tt + tl;
  if (t >= m) return;
  const uint32_t nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
  for (uint32_t jl = threadIdx.x / kTT; jl < kTB; jl += 256 / kTT) {
    const uint32_t j = tb + jl;
    if (j >= nv) continue;
    float s = 0.0f;
    for (uint32_t h = 0; h < heads; h++) {
      float dot = 0.0f;
      for (int d = 0; d < kDim; d++) dot += qs[tl][h * kDim + d] * ks[jl][d];
      s += fmaxf(dot, 0.0f) * scale;
    }
    score[(uint64_t) t * stride + j] = s;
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
  __shared__ uint32_t krow[kBB];
  const uint32_t tt = blockIdx.y * kBT, tb = blockIdx.x * kBB;
  const uint32_t t_last = tt + kBT - 1 < m ? tt + kBT - 1 : m - 1;
  const uint32_t nv_last = (uint32_t) (p0 + (int32_t) t_last + 1) / ratio;
  if (tb >= nv_last) return;
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t h = lane & 3u, tx = lane >> 2, ty = wave;  // tokens ty + 8*i, blocks tx*2 + 16*j2 + {0,1}
  if (tid < kBB) {
    const uint32_t b = tb + tid;
    krow[tid] = b < nv_last ? (bt ? (uint32_t) bt[b / bpp] * bpp + (b % bpp) : b) : 0;
  }
  __syncthreads();

  // Precompute global load indices (2 float4s of q + 1 float4 of pooled per thread per 16-dim stage)
  const uint32_t q_f4 = tid & 3u;
  const uint32_t q_r0 = tid >> 2, q_t0 = tt + (q_r0 >> 2), q_h0 = q_r0 & 3u;
  const uint32_t q_r1 = q_r0 + 64u, q_t1 = tt + (q_r1 >> 2), q_h1 = q_r1 & 3u;
  const float* qp0 = (q_t0 < m && q_h0 < heads) ? q + ((uint64_t) q_t0 * heads + q_h0) * kDim + q_f4 * 4u : nullptr;
  const float* qp1 = (q_t1 < m && q_h1 < heads) ? q + ((uint64_t) q_t1 * heads + q_h1) * kDim + q_f4 * 4u : nullptr;
  const uint32_t k_r = tid >> 2, k_f4 = tid & 3u;
  const float* kp = (tb + k_r < nv_last) ? pooled + (uint64_t) krow[k_r] * kDim + k_f4 * 4u : nullptr;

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

  const float scale = 1.0f / sqrtf((float) kDim);
  const uint32_t base_lane = lane & ~3u;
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
}
bool g_score_naive = false;  // (tests, qxbench: ix_score_kernel itself - q4x_ix_score_naive)

// a small step's scores (decode's, a verify's: up to kOneTok tokens): a block kOB pooled keys, a thread a
// (head, key) pair - every token's dot of it, d ascending, a multiply then an add (ix_score_kernel's) - then a thread
// a (token, key) folding the heads in order, s += relu(dot) / sqrt(kDim): ix_score_kernel's bits, all 256 threads busy
// (that tile's at one token 16 of them)
constexpr uint32_t kOneTok = 8, kOB = 256 / kMaxHeads;
__device__ inline void ix_score_small_body(const float* q, const float* pooled, uint32_t m, uint32_t heads, int32_t p0,
                                           uint32_t ratio, uint32_t nv_last, uint32_t stride, float* score,
                                           const int32_t* bt, uint32_t bpp) {
  __shared__ float qs[kOneTok * kMaxHeads * kDim], ks[kOB][kDim + 1], dd[kOneTok][kMaxHeads][kOB];
  __shared__ uint32_t krow[kOB];
  const uint32_t tb = blockIdx.x * kOB;
  if (tb >= nv_last) return;
  if (threadIdx.x < kOB) {
    const uint32_t b = tb + threadIdx.x;
    krow[threadIdx.x] = b < nv_last ? (bt ? (uint32_t) bt[b / bpp] * bpp + (b % bpp) : b) : 0;
  }
  __syncthreads();
  const uint32_t qw = heads * kDim;
  for (uint32_t i = threadIdx.x; i < m * qw; i += 256) qs[i] = q[i];
  for (uint32_t i = threadIdx.x; i < kOB * kDim; i += 256) {
    const uint32_t r = i / kDim, d = i % kDim;
    ks[r][d] = tb + r < nv_last ? pooled[(uint64_t) krow[r] * kDim + d] : 0.0f;
  }
  __syncthreads();
  const uint32_t jl = threadIdx.x % kOB, h = threadIdx.x / kOB;
  if (h < heads)
    for (uint32_t t = 0; t < m; t++) {
      float dot = 0.0f;
      for (int d = 0; d < kDim; d++) dot += qs[t * qw + h * kDim + d] * ks[jl][d];
      dd[t][h][jl] = dot;
    }
  __syncthreads();
  const float scale = 1.0f / sqrtf((float) kDim);
  for (uint32_t i = threadIdx.x; i < m * kOB; i += 256) {
    const uint32_t t = i / kOB, l = i % kOB, j = tb + l;
    if (j >= (uint32_t) (p0 + (int32_t) t + 1) / ratio) continue;
    float s = 0.0f;
    for (uint32_t x = 0; x < heads; x++) s += fmaxf(dd[t][x][l], 0.0f) * scale;
    score[(uint64_t) t * stride + j] = s;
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

__global__ __launch_bounds__(sel::kSelectThreads) void ix_pick_kernel(const float* score, int32_t p0, uint32_t ratio,
                                                                      uint32_t blocks, uint32_t stride, int32_t* out,
                                                                      int32_t* npick) {
  ix_pick_body(score, p0, ratio, blocks, stride, blockIdx.x, out, npick);
}

// a small step's pick on many blocks: each of sel::kChunks chunks' top `blocks` (ix_chunk_kernel), then the
// top `blocks` of those (ix_merge_kernel) - the same blocks, in the same order (attn.hip's chunk_kernel)
__global__ __launch_bounds__(sel::kSelectThreads) void ix_chunk_kernel(const float* score, int32_t p0, uint32_t ratio,
                                                                       uint32_t blocks, uint32_t stride,
                                                                       uint32_t* ckey, uint32_t* citem,
                                                                       uint32_t* ccount) {
  const uint32_t m = blockIdx.x, t = blockIdx.y, nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
  if (nv <= blocks) return;  // ix_merge_kernel's: every block
  const uint32_t per = (nv + sel::kChunks - 1) / sel::kChunks, lo = min(nv, m * per), hi = min(nv, lo + per);
  const uint32_t* key = (const uint32_t*) (score + (uint64_t) t * stride);
  uint32_t* ck = ckey + ((uint64_t) t * sel::kChunks + m) * blocks;
  uint32_t* ci = citem + ((uint64_t) t * sel::kChunks + m) * blocks;
  const uint32_t got = sel::select_core(hi - lo, blocks, [&](uint32_t c) { return key[lo + c]; },
                                        [&](uint32_t c, uint32_t slot) { ck[slot] = key[lo + c], ci[slot] = lo + c; });
  if (threadIdx.x == 0) ccount[t * sel::kChunks + m] = got;
}

__global__ __launch_bounds__(sel::kSelectThreads) void ix_merge_kernel(int32_t p0, uint32_t ratio, uint32_t blocks,
                                                                       int32_t* out, int32_t* npick,
                                                                       const uint32_t* ckey, const uint32_t* citem,
                                                                       const uint32_t* ccount) {
  __shared__ uint32_t off[sel::kChunks + 1];
  const uint32_t t = blockIdx.x, nv = (uint32_t) (p0 + (int32_t) t + 1) / ratio;
  if (nv <= blocks) {
    if (threadIdx.x == 0) npick[t] = (int32_t) nv;
    return;
  }
  if (threadIdx.x == 0) {
    off[0] = 0;
    for (uint32_t m = 0; m < sel::kChunks; m++) off[m + 1] = off[m] + ccount[t * sel::kChunks + m];
  }
  __syncthreads();
  const uint32_t* ck = ckey + (uint64_t) t * sel::kChunks * blocks;
  const uint32_t* ci = citem + (uint64_t) t * sel::kChunks * blocks;
  int32_t* row = out + (uint64_t) t * blocks;
  sel::select_core(off[sel::kChunks], blocks, [&](uint32_t i) { return ck[sel::chunk_slot(off, blocks, i)]; },
                   [&](uint32_t i, uint32_t slot) { row[slot] = (int32_t) ci[sel::chunk_slot(off, blocks, i)]; });
  if (threadIdx.x == 0) npick[t] = (int32_t) blocks;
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
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    const uint32_t j0 = (uint32_t) b.r[i].pos0 / ratio, j1 = ((uint32_t) b.r[i].pos0 + b.r[i].n_tok) / ratio;
    if (j1 - j0 > max_j) max_j = j1 - j0;
    const uint32_t rcnt = b.r[i].n_tok > ring_rows ? ring_rows : b.r[i].n_tok;
    if (rcnt > max_ring) max_ring = rcnt;
  }
  if (max_j > 0) {
    ix_pool_runs_kernel<N><<<dim3(max_j, m), kDim, 0, s>>>(b, ratio, ring_rows, rope, norm, eps);
    if (!ok()) return false;
  }
  ix_ring_runs_kernel<N><<<dim3(max_ring, m), kDim, 0, s>>>(b, ring_rows);
  return ok();
}

template <uint32_t N>
bool launch_ix_pick_n(const IxPickItem* items, uint32_t m, uint32_t max_tok, uint32_t max_nv_scored, uint32_t heads,
                      uint32_t ratio, uint32_t blocks, float* scratch, hipStream_t s) {
  IxPickBatch<N> b{};
  for (uint32_t i = 0; i < m; i++) b.r[i] = items[i];
  if (max_nv_scored > 0) {
    ix_score_small_runs_kernel<N><<<dim3((max_nv_scored + kOB - 1) / kOB, m), 256, 0, s>>>(b, heads, ratio, blocks,
                                                                                           scratch);
    if (!ok()) return false;
  }
  ix_pick_runs_kernel<N><<<dim3(max_tok, m), sel::kSelectThreads, 0, s>>>(b, ratio, blocks, scratch);
  return ok();
}

}  // namespace

// a rotation the indexer's head takes: its dims within the head, pairs whole
static bool rope_ok(const Q4xRope* r) { return r && r->dim && r->dim <= (uint32_t) kDim && r->dim % 2 == 0; }

static bool page_ok(const int32_t* bt, uint32_t page_size, uint32_t ratio) {
  if (!bt && !page_size) return true;
  return bt && page_size >= ratio && (page_size & (page_size - 1u)) == 0 && page_size % ratio == 0;
}

static bool ix_pool_one(const Q4xIxPoolRun& r, uint32_t ratio, uint32_t ring_rows, const Q4xRope* rope,
                        const float* norm, float eps, void* stream) {
  if (!r.raw || !r.ring || !norm || !r.pooled || !r.n_tok || ratio < 2 || ring_rows < ratio - 1 || !rope_ok(rope) ||
      r.pos0 < 0 || !page_ok(r.block_table, r.page_size, ratio))
    return false;
  const uint32_t j0 = (uint32_t) r.pos0 / ratio, j1 = ((uint32_t) r.pos0 + r.n_tok) / ratio;
  const uint32_t bpp = r.page_size ? r.page_size / ratio : 0;
  if (j1 > j0) {
    ix_pool_kernel<<<j1 - j0, kDim, 0, st(stream)>>>(r.raw, r.pos0, r.mpos, ratio, r.ring, ring_rows, j0, *rope, norm,
                                                     eps, r.pooled, r.block_table, bpp);
    if (!ok()) return false;
  }
  const uint32_t t0 = r.n_tok > ring_rows ? r.n_tok - ring_rows : 0;
  ix_ring_kernel<<<r.n_tok - t0, kDim, 0, st(stream)>>>(r.raw, r.pos0, t0, r.ring, ring_rows);
  return ok();
}

static bool ix_pick_one(const Q4xIxPickRun& r, uint32_t heads, uint32_t ratio, uint32_t blocks, float* scratch,
                        uint64_t scratch_floats, void* stream) {
  if (!r.q || !r.pooled || !scratch || !r.sel || !r.npick || !r.n_tok || !heads || heads > kMaxHeads || ratio < 2 ||
      !blocks || r.pos0 < 0 || !page_ok(r.block_table, r.page_size, ratio))
    return false;
  const uint32_t nv_max = (uint32_t) (r.pos0 + (int32_t) r.n_tok) / ratio;
  if (nv_max <= blocks) {
    ix_pick_kernel<<<r.n_tok, sel::kSelectThreads, 0, st(stream)>>>(scratch, r.pos0, ratio, blocks, 0, r.sel, r.npick);
    return ok();
  }
  if (scratch_floats < nv_max) return false;
  const uint32_t bpp = r.page_size ? r.page_size / ratio : 0;
  // Cap per-piece score buffer at ~16 MB (4M floats) so ix_score -> ix_pick stays MALL/L3-resident, rounded to kBT
  const uint64_t cap = (4ull << 20) >= nv_max && (4ull << 20) < scratch_floats ? (4ull << 20) : scratch_floats;
  uint32_t piece = cap / nv_max < r.n_tok ? (uint32_t) (cap / nv_max) : r.n_tok;
  if (piece >= (uint32_t) kBT && piece < r.n_tok) piece = (piece / (uint32_t) kBT) * (uint32_t) kBT;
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
        ix_score_kernel<<<dim3((nv + kTB - 1) / kTB, (n + kTT - 1) / kTT), 256, 0, st(stream)>>>(
            r.q + (uint64_t) t0 * heads * kDim, r.pooled, n, heads, p0, ratio, nv, scratch, r.block_table, bpp);
      else
        ix_score_blocked_kernel<<<dim3((nv + kBB - 1) / kBB, (n + kBT - 1) / kBT), kBThreads, 0, st(stream)>>>(
            r.q + (uint64_t) t0 * heads * kDim, r.pooled, n, heads, p0, ratio, nv, scratch, r.block_table, bpp);
      if (!ok()) return false;
    }
    const uint64_t score_floats = (uint64_t) n * nv;
    if (sel::chunked(n, nv, blocks) && scratch_floats >= score_floats + sel::chunk_words(n, blocks)) {
      uint32_t* ck = (uint32_t*) (scratch + score_floats);
      uint32_t* ci = ck + (uint64_t) n * sel::kChunks * blocks;
      uint32_t* cc = ci + (uint64_t) n * sel::kChunks * blocks;
      ix_chunk_kernel<<<dim3(sel::kChunks, n), sel::kSelectThreads, 0, st(stream)>>>(scratch, p0, ratio, blocks, nv,
                                                                                     ck, ci, cc);
      if (!ok()) return false;
      ix_merge_kernel<<<n, sel::kSelectThreads, 0, st(stream)>>>(p0, ratio, blocks, r.sel + (uint64_t) t0 * blocks,
                                                                  r.npick + t0, ck, ci, cc);
    } else {
      ix_pick_kernel<<<n, sel::kSelectThreads, 0, st(stream)>>>(scratch, p0, ratio, blocks, nv,
                                                                 r.sel + (uint64_t) t0 * blocks, r.npick + t0);
    }
    if (!ok()) return false;
  }
  return true;
}

static bool ix_q_one(const float* x, uint32_t n_tok, uint32_t heads, const Q4xRope* rope, const float* norm, float eps,
                     int32_t pos0, const int32_t* mpos, float* q, void* stream) {
  if (!x || !norm || !q || !n_tok || !heads || !rope_ok(rope) || pos0 < 0) return false;
  ix_q_kernel<<<dim3(heads, launches::grid_y(n_tok)), kDim, 0, st(stream)>>>(x, n_tok, heads, *rope, norm, eps, pos0,
                                                                            mpos, q);
  return ok();
}

extern "C" bool q4x_ix_q(const float* x, uint32_t n_tok, uint32_t heads, const Q4xRope* rope, const float* norm,
                         float eps, int32_t pos0, float* q, void* stream) {
  return ix_q_one(x, n_tok, heads, rope, norm, eps, pos0, nullptr, q, stream);
}

extern "C" bool q4x_ix_q_runs(const Q4xIxQRun* runs, uint32_t n_runs, uint32_t heads, const Q4xRope* rope,
                              const float* norm, float eps, void* stream) {
  if (!runs || !n_runs || !heads || !rope_ok(rope) || !norm) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].x || !runs[i].q || !runs[i].n_tok || runs[i].pos0 < 0) return false;
  if (n_runs == 1)
    return ix_q_one(runs[0].x, runs[0].n_tok, heads, rope, norm, eps, runs[0].pos0, runs[0].mpos, runs[0].q, stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_IX_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_IX_RUNS_MAX ? n_runs - r0 : Q4X_IX_RUNS_MAX;
    const bool ok_l = m == 1   ? ix_q_one(runs[r0].x, runs[r0].n_tok, heads, rope, norm, eps, runs[r0].pos0,
                                          runs[r0].mpos, runs[r0].q, stream)
                      : m <= 8 ? launch_ix_q_n<8>(runs + r0, m, heads, *rope, norm, eps, s)
                               : launch_ix_q_n<Q4X_IX_RUNS_MAX>(runs + r0, m, heads, *rope, norm, eps, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool q4x_ix_pool(const float* raw, uint32_t n_tok, int32_t pos0, uint32_t ratio, float* ring,
                            uint32_t ring_rows, const Q4xRope* rope, const float* norm, float eps, float* pooled,
                            void* stream) {
  const Q4xIxPoolRun r = {raw, ring, pooled, n_tok, pos0, nullptr, 0};
  return ix_pool_one(r, ratio, ring_rows, rope, norm, eps, stream);
}

extern "C" bool q4x_ix_pool_runs(const Q4xIxPoolRun* runs, uint32_t n_runs, uint32_t ratio, uint32_t ring_rows,
                                 const Q4xRope* rope, const float* norm, float eps, void* stream) {
  if (!runs || !n_runs || ratio < 2 || ring_rows < ratio - 1 || !rope_ok(rope) || !norm) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].raw || !runs[i].ring || !runs[i].pooled || !runs[i].n_tok || runs[i].pos0 < 0 ||
        !page_ok(runs[i].block_table, runs[i].page_size, ratio))
      return false;
  if (n_runs == 1) return ix_pool_one(runs[0], ratio, ring_rows, rope, norm, eps, stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_IX_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_IX_RUNS_MAX ? n_runs - r0 : Q4X_IX_RUNS_MAX;
    const bool ok_l = m == 1   ? ix_pool_one(runs[r0], ratio, ring_rows, rope, norm, eps, stream)
                      : m <= 8 ? launch_ix_pool_n<8>(runs + r0, m, ratio, ring_rows, *rope, norm, eps, s)
                               : launch_ix_pool_n<Q4X_IX_RUNS_MAX>(runs + r0, m, ratio, ring_rows, *rope, norm, eps, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" uint64_t q4x_ix_scratch(uint32_t max_ctx, uint32_t ratio) {
  // room for kScoreTokens tokens' rows - a piece the blocked scores' tiles whole
  const uint64_t row = ratio ? max_ctx / ratio : 0, want = row * kScoreTokens;
  return want > kScoreBudget ? want : kScoreBudget;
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
    uint32_t m = 0, max_tok = 0, max_nv_scored = 0;
    uint64_t used = 0;
    while (i < n_runs && m < Q4X_IX_RUNS_MAX && runs[i].n_tok <= kOneTok) {
      const uint32_t nv = (uint32_t) (runs[i].pos0 + (int32_t) runs[i].n_tok) / ratio;
      const uint64_t need = nv > blocks ? (uint64_t) runs[i].n_tok * nv : 0;
      if (need > scratch_floats) break;
      if (m > 0 && used + need > scratch_floats) break;
      items[m] = {runs[i], used, nv};
      used += need;
      if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
      if (nv > blocks && nv > max_nv_scored) max_nv_scored = nv;
      m++, i++;
    }
    if (m == 0) {
      if (!ix_pick_one(runs[i], heads, ratio, blocks, scratch, scratch_floats, stream)) return false;
      i++;
      continue;
    }
    const bool ok_l = m == 1   ? ix_pick_one(items[0].r, heads, ratio, blocks, scratch, scratch_floats, stream)
                      : m <= 8 ? launch_ix_pick_n<8>(items, m, max_tok, max_nv_scored, heads, ratio, blocks, scratch, s)
                               : launch_ix_pick_n<Q4X_IX_RUNS_MAX>(items, m, max_tok, max_nv_scored, heads, ratio,
                                                                   blocks, scratch, s);
    if (!ok_l) return false;
  }
  return true;
}
