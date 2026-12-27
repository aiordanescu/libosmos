// Qwen3.8-Flash-Next's MoE (include/osmos/gpu/q4x_ops.h): its routing, the experts' tables and inputs, their
// activation and their sum with the shared expert's, F32
#include <atomic>
#include <climits>
#include "port.h"

#include "block.h"
#include "lane.h"
#include "launch.h"
#include "q8_round.h"
#include "x16side.h"
#include "moe_tiles.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/route.h"
}

static_assert(Q4X_FF_TILE == mm::kTile, "the loader's expert-width rule (q4x_ops.h) is the matmul's tile");

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

using moe_tiles::kGroupThreads; /* (moe_tiles.h's: the tiles' block, the router's too) */
using moe_tiles::kMaxExperts;
using moe_tiles::kPlaceInline;
constexpr uint32_t kMaxK = Q4X_USED_MAX;
constexpr float kSumFloor = 6.103515625e-5f; /* llama.cpp's clamp of the picked weights' sum: f16's least normal */

constexpr uint32_t kRouteLane = kMaxExperts / 32; /* a lane's experts at most (n_exp <= kMaxExperts) */
__global__ __launch_bounds__(kThreads) void route_kernel(const float* logits, uint32_t n_exp, uint32_t k, int32_t* ids,
                                                         float* w, int32_t* rows) {
  __shared__ float p[kMaxExperts], lds[kThreads];
  const uint32_t t = blockIdx.x;
  const float* l = logits + (uint64_t) t * n_exp;
  float m = -INFINITY;
  for (uint32_t i = threadIdx.x; i < n_exp; i += kThreads) m = fmaxf(m, l[i]);
  m = block_max<kThreads>(m, lds);
  float sum = 0;
  for (uint32_t i = threadIdx.x; i < n_exp; i += kThreads) sum += (p[i] = expf(l[i] - m));
  const float inv = 1.0f / block_sum<kThreads>(sum, lds);
  for (uint32_t i = threadIdx.x; i < n_exp; i += kThreads) p[i] *= inv;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  const uint32_t lane = threadIdx.x;
  float v[kRouteLane];
  for (uint32_t r = 0; r < kRouteLane; r++) v[r] = lane + 32 * r < n_exp ? pick_key(p[lane + 32 * r]) : 0.0f;
  uint32_t taken = 0; /* a lane's experts taken, bit r: expert lane + 32 r */
  float pick[kMaxK], total = 0;
  for (uint32_t j = 0; j < k; j++) {
    float bv;
    const int bi = wave_pick<kRouteLane>(v, n_exp, &taken, &bv);
    pick[j] = bv, total += bv;
    if (!lane) ids[(uint64_t) t * k + j] = bi, rows[(uint64_t) t * k + j] = (int32_t) t;
  }
  if (lane) return;
  const float div = fmaxf(total, kSumFloor);
  for (uint32_t j = 0; j < k; j++) w[(uint64_t) t * k + j] = pick[j] / div;
}

// single-wave softmax + top-k for n_exp <= 256: exact block_max<256> and block_sum<256> binary reduction trees in
// registers (zero LDS, zero barriers), matching route_kernel bit for bit including ties and NaNs
constexpr uint32_t kFusedExp = 256, kFusedPicks = 1024;
constexpr int kFusedBuckets = ROUTE_MAX_CHUNK, kFusedWords = kFusedBuckets / 4;
static_assert(kFusedBuckets % 4 == 0, "four 16-bit counters a word");

__device__ inline uint32_t rt_field(const uint64_t* w, int v) {
  return (uint32_t) ((w[(v - 1) / 4] >> (((v - 1) % 4) * 16)) & 0xffff);
}

// 2-VGPR wave_route_256: lane j holds pick j (my_e, my_w) directly instead of 96-VGPR pid[32]/pw[32]/pick[32] arrays.
// Exact block_max<256> and block_sum<256> binary trees in registers (0 LDS, 0 barriers), bit-identical to route_kernel.
__device__ inline void wave_route_256(const float* l, uint32_t n_exp, uint32_t k, int32_t& my_e, float& my_w) {
  const uint32_t lane = threadIdx.x & 31u;
  float xr[8];
#pragma unroll
  for (uint32_t r = 0; r < 8; r++) {
    const uint32_t i = lane + 32u * r;
    xr[r] = i < n_exp ? l[i] : -INFINITY;
  }
  float mv = fmaxf(fmaxf(fmaxf(fmaxf(-INFINITY, xr[0]), fmaxf(-INFINITY, xr[4])),
                         fmaxf(fmaxf(-INFINITY, xr[2]), fmaxf(-INFINITY, xr[6]))),
                   fmaxf(fmaxf(fmaxf(-INFINITY, xr[1]), fmaxf(-INFINITY, xr[5])),
                         fmaxf(fmaxf(-INFINITY, xr[3]), fmaxf(-INFINITY, xr[7]))));
  for (int s = 16; s > 0; s >>= 1) mv = fmaxf(mv, __shfl_down(mv, s, 32));
  const float m = __shfl(mv, 0, 32);
  float pr[8];
#pragma unroll
  for (uint32_t r = 0; r < 8; r++) {
    const uint32_t i = lane + 32u * r;
    pr[r] = i < n_exp ? (0.0f + expf(xr[r] - m)) : 0.0f;
  }
  float sv = ((pr[0] + pr[4]) + (pr[2] + pr[6])) + ((pr[1] + pr[5]) + (pr[3] + pr[7]));
  for (int s = 16; s > 0; s >>= 1) sv += __shfl_down(sv, s, 32);
  const float inv = 1.0f / __shfl(sv, 0, 32);
#pragma unroll
  for (uint32_t r = 0; r < 8; r++) {
    const uint32_t i = lane + 32u * r;
    pr[r] = i < n_exp ? pick_key(pr[r] * inv) : 0.0f;
  }
  uint32_t taken = 0;
  float total = 0.0f;
  my_e = 0, my_w = 0.0f;
  for (uint32_t j = 0; j < k; j++) {
    float bv;
    const int bi = wave_pick<8>(pr, n_exp, &taken, &bv);
    total += bv;
    if (lane == j) my_e = bi, my_w = bv;
  }
  const float div = fmaxf(total, kSumFloor);
  my_w /= div;
}

// Standalone wave_route_256 for q4x_route when n_exp <= 256 (0 LDS, 0 barriers; 8 tokens per 256-thread block)
__global__ __launch_bounds__(kThreads) void route_wave256_kernel(const float* logits, uint32_t n_tok, uint32_t n_exp,
                                                                 uint32_t k, int32_t* ids, float* w, int32_t* rows) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t t = blockIdx.x * (kThreads / 32u) + wave;
  if (t >= n_tok) return;
  int32_t my_e;
  float my_w;
  wave_route_256(logits + (uint64_t) t * n_exp, n_exp, k, my_e, my_w);
  if (lane < k) {
    const uint64_t m = (uint64_t) t * k + lane;
    ids[m] = my_e, w[m] = my_w, rows[m] = (int32_t) t;
  }
}

// exact q8::round_kernel block body (8 waves = 8 32-value blocks), run on blocks >= 1 in parallel with routing on block 0
__device__ inline void round_x_block(uint32_t bid, const float* __restrict__ x, uint32_t rows, uint32_t cols,
                                     int8_t* __restrict__ q, float* __restrict__ d) {
  constexpr uint32_t kWave = LANE_Q8_VALUES, kWaves = 8;
  const uint32_t nblk = cols / kWave;
  const uint64_t blk = (uint64_t) bid * kWaves + threadIdx.x / kWave;
  const int lane = (int) (threadIdx.x & 31u);
  if (blk >= (uint64_t) rows * nblk) return;
  const uint32_t r = (uint32_t) (blk / nblk), s = (uint32_t) (blk % nblk);
  const float v = x[(uint64_t) r * cols + (uint64_t) s * kWave + lane];
  q8r::wave_round(v, lane, q + (uint64_t) r * cols + (uint64_t) s * kWave, d + (uint64_t) r * nblk + s);
}

// n_tok == 1 fast path: one 32-lane wave, zero LDS, zero barriers; all k experts strictly distinct
__device__ inline void route_tok1_body(const float* logits, uint32_t n_exp, uint32_t k, const void* const* tab,
                                       int32_t* ids, float* w, int32_t* rows, int32_t* gidx, int32_t* sidx, float* wsel,
                                       int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault) {
  int32_t my_e;
  float my_w;
  wave_route_256(logits, n_exp, k, my_e, my_w);
  const uint32_t lane = threadIdx.x;
  // Run __shfl across all 32 lanes uniformly before lane >= k early exit (CUDA sm_120 & HIP safe)
  uint32_t r = 0;
  for (uint32_t q = 0; q < k; q++) {
    const int32_t other_e = __shfl(my_e, (int) q, 32);
    r += (uint32_t) (other_e < my_e);
  }
  if (lane >= k) return;
  ids[lane] = my_e, w[lane] = my_w, rows[lane] = 0;
  sidx[lane] = (int32_t) r, gidx[r] = 0, wsel[r] = my_w;
  bool valid = my_e >= 0 && (uint32_t) my_e < n_exp;
  for (int q = 0; q < 3; q++) {
    const void* p = valid ? tab[(uint64_t) q * n_exp + (uint32_t) my_e] : nullptr;
    wptr[(uint64_t) q * k + r] = p;
    if (!p) valid = false;
  }
  if (!valid && fault) atomicOr(fault, 1);
  cnt[r] = valid ? 1 : 0, xrow[r] = (int32_t) r;
}

__global__ __launch_bounds__(32) void route_tok1_kernel(const float* logits, uint32_t n_exp, uint32_t k,
                                                        const void* const* tab, int32_t* ids, float* w, int32_t* rows,
                                                        int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt,
                                                        int32_t* xrow, const void** wptr, int32_t* fault) {
  route_tok1_body(logits, n_exp, k, tab, ids, w, rows, gidx, sidx, wsel, cnt, xrow, wptr, fault);
}

__global__ __launch_bounds__(256) void route_tok1_round_kernel(const float* logits, uint32_t n_exp, uint32_t k,
                                                               const void* const* tab, int32_t* ids, float* w,
                                                               int32_t* rows, int32_t* gidx, int32_t* sidx, float* wsel,
                                                               int32_t* cnt, int32_t* xrow, const void** wptr,
                                                               int32_t* fault, const float* __restrict__ x,
                                                               uint32_t x_cols, int8_t* __restrict__ xq,
                                                               float* __restrict__ xqd) {
  if (blockIdx.x > 0) {
    round_x_block(blockIdx.x - 1, x, 1, x_cols, xq, xqd);
    return;
  }
  if (threadIdx.x < 32) route_tok1_body(logits, n_exp, k, tab, ids, w, rows, gidx, sidx, wsel, cnt, xrow, wptr, fault);
}

// n_tok >= 2 (nk <= kFusedPicks, n_exp <= kFusedExp): block 0 runs 8-wave routing + prefix sum + scatter + emit;
// blocks >= 1 (when x != nullptr) quantize x -> (xq, xqd) in parallel on the otherwise-idle CUs
__global__ __launch_bounds__(256) void route_tok_multi_kernel(const float* logits, uint32_t n_tok, uint32_t n_exp,
                                                              uint32_t k, uint32_t chunk, const void* const* tab,
                                                              int32_t* ids, float* w, int32_t* rows, int32_t* gidx,
                                                              int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow,
                                                              const void** wptr, int32_t* fault,
                                                              const float* __restrict__ x, uint32_t x_cols,
                                                              int8_t* __restrict__ xq, float* __restrict__ xqd) {
  if (blockIdx.x > 0) {
    round_x_block(blockIdx.x - 1, x, n_tok, x_cols, xq, xqd);
    return;
  }
  constexpr int kWaves = 8;
  __shared__ int32_t count[kFusedExp], start[kFusedExp], g_ids[kFusedPicks];
  __shared__ float g_w[kFusedPicks];
  __shared__ int32_t w_start[kWaves], w_fp[kWaves], total_ent, from[kFusedBuckets + 2];
  __shared__ uint64_t w_pk[kFusedWords][kWaves];
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5, nk = n_tok * k;
  count[tid] = 0;
  __syncthreads();
  for (uint32_t t = wave; t < n_tok; t += kWaves) {
    int32_t my_e;
    float my_w;
    wave_route_256(logits + (uint64_t) t * n_exp, n_exp, k, my_e, my_w);
    if (lane < k) {
      const uint32_t m = t * k + lane;
      ids[m] = g_ids[m] = my_e, w[m] = g_w[m] = my_w, rows[m] = (int32_t) t;
      atomicAdd(&count[my_e], 1);
    }
  }
  __syncthreads();
  const int32_t c_own = tid < n_exp ? count[tid] : 0;
  const int32_t full = c_own / (int32_t) chunk, rest = c_own % (int32_t) chunk;
  uint64_t own[kFusedWords];
  for (int ww = 0; ww < kFusedWords; ww++) own[ww] = 0;
  if (rest) own[(rest - 1) / 4] += (uint64_t) 1 << (((rest - 1) % 4) * 16);
  int32_t s_inc = c_own, f_inc = full;
  uint64_t p_inc[kFusedWords];
  for (int ww = 0; ww < kFusedWords; ww++) p_inc[ww] = own[ww];
  for (uint32_t d = 1; d < 32; d <<= 1) {
    const int32_t sa = __shfl_up(s_inc, d, 32), fa = __shfl_up(f_inc, d, 32);
    if (lane >= d) s_inc += sa, f_inc += fa;
    for (int ww = 0; ww < kFusedWords; ww++) {
      const uint32_t lo = __shfl_up((uint32_t) p_inc[ww], d, 32);
      const uint32_t hi = __shfl_up((uint32_t) (p_inc[ww] >> 32), d, 32);
      if (lane >= d) p_inc[ww] += ((uint64_t) hi << 32) | lo;
    }
  }
  if (lane == 31) {
    w_start[wave] = s_inc, w_fp[wave] = f_inc;
    for (int ww = 0; ww < kFusedWords; ww++) w_pk[ww][wave] = p_inc[ww];
  }
  __syncthreads();
  if (wave == 0) {
    int32_t ws = lane < kWaves ? w_start[lane] : 0, wf = lane < kWaves ? w_fp[lane] : 0;
    uint64_t wp[kFusedWords];
    for (int ww = 0; ww < kFusedWords; ww++) wp[ww] = lane < kWaves ? w_pk[ww][lane] : 0;
    for (uint32_t d = 1; d < (uint32_t) kWaves; d <<= 1) {
      const int32_t sa = __shfl_up(ws, d, 32), fa = __shfl_up(wf, d, 32);
      if (lane >= d) ws += sa, wf += fa;
      for (int ww = 0; ww < kFusedWords; ww++) {
        const uint32_t lo = __shfl_up((uint32_t) wp[ww], d, 32);
        const uint32_t hi = __shfl_up((uint32_t) (wp[ww] >> 32), d, 32);
        if (lane >= d) wp[ww] += ((uint64_t) hi << 32) | lo;
      }
    }
    if (lane < kWaves) {
      w_start[lane] = ws, w_fp[lane] = wf;
      for (int ww = 0; ww < kFusedWords; ww++) w_pk[ww][lane] = wp[ww];
    }
    if (lane == kWaves - 1) {
      int32_t at = wf;
      from[chunk] = 0;
      for (int v = (int) chunk - 1; v >= 1; v--) from[v] = at, at += (int32_t) rt_field(wp, v);
      total_ent = at;
    }
  }
  __syncthreads();
  const int32_t ws_pre = wave ? w_start[wave - 1] : 0;
  const int32_t wf_pre = wave ? w_fp[wave - 1] : 0;
  start[tid] = s_inc + ws_pre - c_own;
  uint64_t before[kFusedWords];
  for (int ww = 0; ww < kFusedWords; ww++) before[ww] = p_inc[ww] + (wave ? w_pk[ww][wave - 1] : 0) - own[ww];
  const int32_t full_at = f_inc + wf_pre - full;
  __syncthreads();
  for (uint32_t m = tid; m < nk; m += kFusedExp) {
    const uint32_t t = m / k;
    const int32_t e = g_ids[m];
    int32_t rank = 0;
    for (uint32_t q = 0; q < t * k; q++) rank += (g_ids[q] == e);
    const int32_t r = start[e] + rank;
    gidx[r] = (int32_t) t, sidx[m] = r, wsel[r] = g_w[m];
  }
  if (tid < n_exp && c_own) {
    const uint32_t e = tid;
    const bool valid = tab[e] && tab[n_exp + e] && tab[2 * (uint64_t) n_exp + e];
    if (!valid && fault) atomicOr(fault, 1);
    for (int32_t j = 0; j <= full; j++) {
      const int32_t c = j < full ? (int32_t) chunk : rest;
      if (!c) break;
      const uint32_t i = (uint32_t) (j < full ? full_at + j : from[c] + (int32_t) rt_field(before, c));
      cnt[i] = valid ? c : 0, xrow[i] = start[e] + j * (int32_t) chunk;
      for (int q = 0; q < 3; q++) wptr[(uint64_t) q * nk + i] = tab[(uint64_t) q * n_exp + e];
    }
  }
  for (uint32_t i = (uint32_t) total_ent + tid; i < nk; i += kFusedExp) cnt[i] = 0;
}

__global__ __launch_bounds__(kGroupThreads) void tiles_kernel(const int32_t* ids, uint32_t n, uint32_t k,
                                                             uint32_t n_exp, uint32_t dim, uint32_t ff,
                                                             Q4xExpertTiles t, Q4xExpertBounds bd) {
  moe_tiles::tiles_block(ids, n, k, n_exp, dim, ff, t, bd);
}

// a block an expert: its picks placed in pick order (the stable sort's) using 4-stripe SWAR uint64 wave-0 scan
// (1024 picks per 2-barrier scan = 4x fewer barriers than 256-pick scan, exact ascending order -> 0-ULP).
__global__ __launch_bounds__(kThreads) void place_kernel(const int32_t* ids, uint32_t n, uint32_t k, uint32_t n_exp,
                                                         Q4xExpertTiles t) {
  constexpr uint32_t kWaves = kThreads / 32u;
  constexpr uint32_t kStripes = 4u;
  __shared__ uint64_t wpre[2][kWaves + 1];
  const uint32_t e = blockIdx.x;
  const int c = t.off[2 * n_exp + e];
  if (!c) return;
  const int p0 = t.off[e], s0 = t.off[n_exp + e];
  const uint32_t lane = threadIdx.x & 31u, wv = threadIdx.x >> 5, below = (1u << lane) - 1u;
  int done = 0;
  uint32_t buf = 0;
  for (uint32_t i0 = 0; i0 < n && done < c; i0 += kStripes * kThreads, buf ^= 1u) {
    bool f[kStripes];
    uint32_t mask[kStripes];
    uint64_t pack = 0ull;
#pragma unroll
    for (uint32_t s = 0; s < kStripes; s++) {
      const uint32_t i = i0 + s * kThreads + threadIdx.x;
      f[s] = i < n && ids[i] == (int32_t) e;
      mask[s] = (uint32_t) __ballot(f[s]);
      pack |= (uint64_t) (uint32_t) __popc(mask[s]) << (16u * s);
    }
    if (lane == 0) wpre[buf][wv] = pack;
    __syncthreads();
    if (wv == 0) {
      uint64_t x = lane < kWaves ? wpre[buf][lane] : 0ull;
      const uint64_t own = x;
      uint32_t lo = (uint32_t) x, hi = (uint32_t) (x >> 32);
#pragma unroll
      for (uint32_t o = 1; o < kWaves; o <<= 1) {
        const uint32_t ulo = __shfl_up(lo, o, 32), uhi = __shfl_up(hi, o, 32);
        if (lane >= o) lo += ulo, hi += uhi;
      }
      x = (uint64_t) lo | ((uint64_t) hi << 32);
      if (lane < kWaves) wpre[buf][lane] = x - own;
      if (lane == kWaves - 1u) wpre[buf][kWaves] = x;
    }
    __syncthreads();
    const uint64_t my_pre = wpre[buf][wv], tot_pack = wpre[buf][kWaves];
    int base = done;
#pragma unroll
    for (uint32_t s = 0; s < kStripes; s++) {
      if (f[s]) {
        const uint32_t i = i0 + s * kThreads + threadIdx.x;
        const int q = p0 + base + (int) (((my_pre >> (16u * s)) & 0xFFFFu) + (uint32_t) __popc(mask[s] & below));
        t.where[i] = q, t.gidx[s0 + q - p0] = (int32_t) (i / k), t.hidx[s0 + q - p0] = q;
        if (t.wsel) t.wsel[q] = t.wtok[i];
      }
      base += (int) ((tot_pack >> (16u * s)) & 0xFFFFu);
    }
    done = base;
  }
}

__global__ __launch_bounds__(kThreads) void swiglu_kernel(const float* g, const float* u, uint64_t n, uint64_t total,
                                                          float* y, Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) {
    const float v = silu(g[i]) * u[i];
    if (y) y[i] = v;
    x16_side(side, i, v);
  } else if (i < total) {
    x16_side(side, i, 0.0f);
  }
}

__global__ __launch_bounds__(kThreads) void swiglu_2d_vec_kernel(const float* __restrict__ g,
                                                                 const float* __restrict__ u, uint32_t rows,
                                                                 uint32_t rows_pad, uint32_t cols,
                                                                 float* __restrict__ y, Q4xX16 side) {
  const uint32_t c = (blockIdx.x * kThreads + threadIdx.x) * 4u;
  if (c >= cols) return;
  _Float16* x16 = (_Float16*) side.x16;
  for (uint32_t r = blockIdx.y; r < rows_pad; r += gridDim.y) {
    if (r < rows) {
      const uint64_t i = (uint64_t) r * cols + c;
      const float4 gv = *(const float4*) (g + i);
      const float4 uv = *(const float4*) (u + i);
      const float4 v = {silu(gv.x) * uv.x, silu(gv.y) * uv.y, silu(gv.z) * uv.z, silu(gv.w) * uv.w};
      if (y) *(float4*) (y + i) = v;
      mm::x16_put4(x16, side.row0 + r, c, side.cols, v, side.overflow);
    } else {
      *(uint2*) (x16 + mm::x16_at(side.row0 + r, c, side.cols)) = uint2{0u, 0u};
    }
  }
}

__global__ __launch_bounds__(kThreads) void swiglu_2d_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                             uint32_t rows, uint32_t rows_pad, uint32_t cols,
                                                             float* __restrict__ y, Q4xX16 side) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= cols) return;
  for (uint32_t r = blockIdx.y; r < rows_pad; r += gridDim.y) {
    if (r < rows) {
      const uint64_t i = (uint64_t) r * cols + c;
      const float v = silu(g[i]) * u[i];
      if (y) y[i] = v;
      x16_side_rc(side, r, c, v);
    } else {
      x16_side_rc(side, r, c, 0.0f);
    }
  }
}

__global__ __launch_bounds__(kThreads) void moe_sum_kernel(const float* __restrict__ y, const int32_t* __restrict__ where,
                                                           const float* __restrict__ w, uint32_t n_tok, uint32_t k,
                                                           uint32_t dim, const float* __restrict__ shared,
                                                           const float* __restrict__ shared_logit,
                                                           float* __restrict__ out) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t base = (uint64_t) t * k;
    float sum = 0;
    for (uint32_t j = 0; j < k; j++) sum += y[(uint64_t) where[base + j] * dim + d] * w[base + j];
    const uint64_t i = (uint64_t) t * dim + d;
    out[i] = sum + shared[i] * sigmoid(shared_logit[t]);
  }
}

// moe_sum_kernel's, 4 adjacent values a thread (2D grid: zero 64-bit div/mod): each of a token's k rows one 16-byte
// load, each value the same products and sums in the same order
constexpr uint32_t kSumVec = 4;
__global__ __launch_bounds__(kThreads) void moe_sum4_kernel(const float* __restrict__ y,
                                                            const int32_t* __restrict__ where,
                                                            const float* __restrict__ w, uint32_t n_tok, uint32_t k,
                                                            uint32_t dim, const float* __restrict__ shared,
                                                            const float* __restrict__ shared_logit,
                                                            float* __restrict__ out) {
  const uint32_t d = (blockIdx.x * kThreads + threadIdx.x) * kSumVec;
  if (d >= dim) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t base = (uint64_t) t * k;
    float4 sum = {0, 0, 0, 0};
    for (uint32_t j = 0; j < k; j++) {
      const float4 v = *(const float4*) (y + (uint64_t) where[base + j] * dim + d);
      const float wj = w[base + j];
      sum.x += v.x * wj, sum.y += v.y * wj, sum.z += v.z * wj, sum.w += v.w * wj;
    }
    const float g = sigmoid(shared_logit[t]);
    const uint64_t i = (uint64_t) t * dim + d;
    const float4 sh = *(const float4*) (shared + i);
    *(float4*) (out + i) = float4{sum.x + sh.x * g, sum.y + sh.y * g, sum.z + sh.z * g, sum.w + sh.w * g};
  }
}

// Vectorized swiglu_rows: each thread handles 8 contiguous columns (half of a 16-wide x16 tile row) via two float4
// loads and one coalesced 16-byte uint4 store directly into x16[x16_at(s, c0, ff)] (0-ULP identical to scalar)
__global__ __launch_bounds__(kThreads) void swiglu_rows_vec_kernel(const float* __restrict__ g,
                                                                   const float* __restrict__ u, uint32_t ff,
                                                                   const int32_t* __restrict__ idx, uint32_t slots,
                                                                   _Float16* __restrict__ x16, int32_t* overflow) {
  const uint32_t hpr = ff >> 3;
  const uint32_t h = blockIdx.x * kThreads + threadIdx.x;
  if (h >= hpr) return;
  const uint32_t c0 = h << 3;
  for (uint32_t s = blockIdx.y; s < slots; s += gridDim.y) {
    const int32_t r = idx[s];
    uint4* dst = (uint4*) (x16 + mm::x16_at(s, c0, ff));
    if (r < 0) {
      *dst = uint4{0, 0, 0, 0};
      continue;
    }
    const uint64_t at = (uint64_t) r * ff + c0;
    const float4 g0 = *(const float4*) (g + at), g1 = *(const float4*) (g + at + 4);
    const float4 u0 = *(const float4*) (u + at), u1 = *(const float4*) (u + at + 4);
    const float v[8] = {silu(g0.x) * u0.x, silu(g0.y) * u0.y, silu(g0.z) * u0.z, silu(g0.w) * u0.w,
                        silu(g1.x) * u1.x, silu(g1.y) * u1.y, silu(g1.z) * u1.z, silu(g1.w) * u1.w};
    bool ovf = false;
    __attribute__((aligned(16))) _Float16 hv[8];
#pragma unroll
    for (int q = 0; q < 8; q++) {
      float val = v[q];
      ovf |= !(fabsf(val) <= mm::kF16Max);
      osmos_keep(val);
      hv[q] = (_Float16) val;
    }
    if (ovf) atomicOr(overflow, 1);
    __builtin_memcpy(dst, hv, sizeof hv);
  }
}

// Scalar fallback when g or u is not 16-byte aligned
__global__ __launch_bounds__(kThreads) void swiglu_rows_kernel(const float* g, const float* u, uint32_t ff,
                                                               const int32_t* idx, uint32_t slots, _Float16* x16,
                                                               int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) slots * ff) return;
  const uint32_t s = (uint32_t) (i / ff), c = (uint32_t) (i % ff);
  const int32_t r = idx[s];
  const uint64_t at = (uint64_t) (r >= 0 ? r : 0) * ff + c;
  mm::x16_put(x16, s, c, ff, r >= 0 ? silu(g[at]) * u[at] : 0.0f, overflow);
}

__global__ __launch_bounds__(32) void spin_kernel(uint64_t ticks) {  // wall_clock64: a constant rate
  const uint64_t t0 = osmos_wall_clock();
  while (osmos_wall_clock() - t0 < ticks) osmos_sleep(8);
}

}  // namespace

extern "C" bool q4x_route(const float* logits, uint32_t n_tok, uint32_t n_exp, uint32_t k, int32_t* ids, float* w,
                          int32_t* rows, void* stream) {
  if (!logits || !ids || !w || !rows || !n_tok || n_tok > (uint32_t) INT_MAX || !n_exp || n_exp > kMaxExperts || !k ||
      k > kMaxK || k > n_exp || (uint64_t) n_tok * k > UINT32_MAX)
    return false;
  if (n_exp <= kFusedExp) {
    constexpr uint32_t kWpb = kThreads / 32u;
    const uint32_t blocks = (n_tok + kWpb - 1u) / kWpb;
    const uint32_t thr = n_tok < kWpb ? n_tok * 32u : kThreads;
    route_wave256_kernel<<<blocks, thr, 0, st(stream)>>>(logits, n_tok, n_exp, k, ids, w, rows);
  } else {
    route_kernel<<<n_tok, kThreads, 0, st(stream)>>>(logits, n_exp, k, ids, w, rows);
  }
  return ok();
}

extern "C" bool q4x_route_tok(const float* logits, uint32_t n_tok, uint32_t n_exp, uint32_t k, uint32_t chunk,
                              const void* const* tab, int32_t* ids, float* w, int32_t* rows, int32_t* gidx,
                              int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow, const void** wptr,
                              int32_t* fault, const float* x, uint32_t x_cols, int8_t* xq, float* xqd, void* stream) {
  if (!logits || !tab || !ids || !w || !rows || !gidx || !sidx || !wsel || !cnt || !xrow || !wptr || !n_tok ||
      !n_exp || n_exp > kFusedExp || !k || k > kMaxK || k > n_exp || !chunk || chunk > ROUTE_MAX_CHUNK ||
      (uint64_t) n_tok * k > kFusedPicks)
    return false;
  uint32_t rblocks = 0;
  if (x) {
    if (!xq || !xqd || !x_cols || x_cols % LANE_Q8_VALUES) return false;
    const uint64_t blks = (uint64_t) n_tok * (x_cols / LANE_Q8_VALUES);
    const uint64_t rb = (blks + 7) / 8;
    if (rb > UINT32_MAX - 1) return false;
    rblocks = (uint32_t) rb;
  }
  if (n_tok == 1) {
    if (rblocks)
      route_tok1_round_kernel<<<1 + rblocks, kFusedExp, 0, st(stream)>>>(logits, n_exp, k, tab, ids, w, rows, gidx,
                                                                         sidx, wsel, cnt, xrow, wptr, fault, x, x_cols,
                                                                         xq, xqd);
    else
      route_tok1_kernel<<<1, 32, 0, st(stream)>>>(logits, n_exp, k, tab, ids, w, rows, gidx, sidx, wsel, cnt, xrow,
                                                  wptr, fault);
  } else {
    route_tok_multi_kernel<<<1 + rblocks, kFusedExp, 0, st(stream)>>>(logits, n_tok, n_exp, k, chunk, tab, ids, w, rows,
                                                                      gidx, sidx, wsel, cnt, xrow, wptr, fault, x,
                                                                      x_cols, xq, xqd);
  }
  return ok();
}

extern "C" void q4x_expert_bounds(uint32_t n, uint32_t n_exp, Q4xExpertBounds* b) {
  const uint32_t most = n < n_exp ? n : n_exp;
  const uint32_t cap[Q4X_TILE_RUNS] = {most, n / 17 < most ? n / 17 : most, n / 33 < most ? n / 33 : most, n / 65};
  b->entries = 0;
  for (int r = 0; r < Q4X_TILE_RUNS; r++) b->first[r] = b->entries, b->count[r] = cap[r], b->entries += cap[r];
  b->slots = n + (MM_TILE - 1) * most;
}

extern "C" bool q4x_expert_tiles(const int32_t* ids, uint32_t n, uint32_t k, uint32_t n_exp, uint32_t dim, uint32_t ff,
                                 const Q4xExpertTiles* t, void* stream) {
  if (!ids || !n || !k || n % k || !n_exp || n_exp > kMaxExperts || !dim || !ff || !t || !t->cnt || !t->gidx ||
      !t->hidx || !t->xg || !t->yg || !t->xd || !t->yd || !t->where || !t->off || (!t->wtok) != (!t->wsel))
    return false;
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
    if ((!t->tab[j] && (!t->base[j] || !t->bytes[j])) || !t->ptr[j]) return false;
  Q4xExpertBounds bd;
  const uint32_t bound_exp = (t->max_live && t->max_live < n_exp) ? t->max_live : n_exp;
  const uint32_t most = n < bound_exp ? n : bound_exp;
  if ((uint64_t) n + (uint64_t) (MM_TILE - 1) * most > (uint64_t) INT_MAX) return false;
  q4x_expert_bounds(n, bound_exp, &bd);
  if ((uint64_t) bd.slots * (dim > ff ? dim : ff) > UINT32_MAX) return false;
  tiles_kernel<<<1, kGroupThreads, 0, st(stream)>>>(ids, n, k, n_exp, dim, ff, *t, bd);
  if (!ok()) return false;
  if (n > kPlaceInline) place_kernel<<<n_exp, kThreads, 0, st(stream)>>>(ids, n, k, n_exp, *t);  // an expert a block
  return ok();
}

extern "C" bool q4x_swiglu_rows(const float* g, const float* u, uint32_t ff, const int32_t* idx, uint32_t slots,
                                void* x16, int32_t* overflow, void* stream) {
  if (!g || !u || !idx || !x16 || !overflow || !slots || !ff || ff % mm::kTile) return false;
  if (((uintptr_t) g | (uintptr_t) u | (uintptr_t) x16) % 16 == 0) {
    const uint32_t hpr = ff >> 3;
    const uint32_t thr = hpr < kThreads ? ((hpr + 31u) & ~31u) : kThreads;
    const dim3 gr((hpr + thr - 1u) / thr, launches::grid_y(slots));
    swiglu_rows_vec_kernel<<<gr, thr, 0, st(stream)>>>(g, u, ff, idx, slots, (_Float16*) x16, overflow);
    return ok();
  }
  const uint64_t work = (uint64_t) slots * ff;
  if (!launches::grid_ok(work)) return false;
  swiglu_rows_kernel<<<grid(work), kThreads, 0, st(stream)>>>(g, u, ff, idx, slots, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool q4x_swiglu(const float* g, const float* u, uint64_t n, float* y, const Q4xX16* side, void* stream) {
  if (!g || !u || !n || !side_ok(side) || (!y && (!side || !side->x16))) return false;
  if (side && side->x16 && !side->row0 && side->cols && !(n % side->cols)) {
    const uint64_t rows64 = n / side->cols;
    const uint64_t pad64 = (rows64 + mm::kTile - 1) / mm::kTile * mm::kTile;
    if (pad64 <= UINT32_MAX && launches::grid_ok(side->cols)) {
      if (side->cols % 4u == 0 && (((uintptr_t) g | (uintptr_t) u | (uintptr_t) y) & 15u) == 0 &&
          ((uintptr_t) side->x16 & 7u) == 0) {
        const dim3 gr(grid(side->cols / 4u), launches::grid_y((uint32_t) pad64));
        swiglu_2d_vec_kernel<<<gr, kThreads, 0, st(stream)>>>(g, u, (uint32_t) rows64, (uint32_t) pad64, side->cols, y,
                                                              *side);
        return ok();
      }
      const dim3 gr(grid(side->cols), launches::grid_y((uint32_t) pad64));
      swiglu_2d_kernel<<<gr, kThreads, 0, st(stream)>>>(g, u, (uint32_t) rows64, (uint32_t) pad64, side->cols, y,
                                                        *side);
      return ok();
    }
  }
  if (!launches::grid_ok(n)) return false;
  swiglu_kernel<<<grid(n), kThreads, 0, st(stream)>>>(g, u, n, n, y, side_of(side));
  return ok();
}

extern "C" bool q4x_spin(uint32_t us, void* stream) {
  constexpr int kMaxDevs = 16;
  static std::atomic<int> khz_dev[kMaxDevs]{};
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
  int khz = dev < kMaxDevs ? khz_dev[dev].load(std::memory_order_relaxed) : 0;
  if (!khz) {
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0) return false;
    if (dev < kMaxDevs) khz_dev[dev].store(khz, std::memory_order_relaxed);
  }
  spin_kernel<<<1, 32, 0, st(stream)>>>((uint64_t) us * (uint64_t) khz / 1000);
  return ok();
}

extern "C" bool q4x_moe_sum(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                            uint32_t dim, const float* shared, const float* shared_logit, float* out, void* stream) {
  if (!y || !where || !w || !shared || !shared_logit || !out || !n_tok || !k || !dim) return false;
  const bool vec = dim % kSumVec == 0 && ((uintptr_t) y | (uintptr_t) shared | (uintptr_t) out) % 16 == 0;
  const uint64_t cols = vec ? dim / kSumVec : dim;
  if (!launches::grid_ok(cols)) return false;
  const dim3 gr(grid(cols), launches::grid_y(n_tok));
  if (vec)
    moe_sum4_kernel<<<gr, kThreads, 0, st(stream)>>>(y, where, w, n_tok, k, dim, shared, shared_logit, out);
  else
    moe_sum_kernel<<<gr, kThreads, 0, st(stream)>>>(y, where, w, n_tok, k, dim, shared, shared_logit, out);
  return ok();
}
