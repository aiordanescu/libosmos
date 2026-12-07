// Qwen3.8-Flash-Next's MoE (include/osmos/gpu/q4x_ops.h): its routing, the experts' tables and inputs, their
// activation and their sum with the shared expert's, F32
#include <climits>
#include "port.h"

#include "block.h"
#include "lane.h"
#include "launch.h"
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
constexpr uint32_t kMaxK = 32;
constexpr float kSumFloor = 6.103515625e-5f; /* llama.cpp's clamp of the picked weights' sum: f16's least normal */



// a block a token: its softmax (ggml's: exp(x - max), times 1 / their sum, the block's trees), then the k greatest by
// its first wave alone - each lane its kRouteLane probabilities in registers (expert lane + 32 i), a pick the wave's
// argmax of those not yet taken by shuffles (the lowest id among equals), no barrier between picks: the same picks in
// the same order as a block-wide argmax a pick (8 barriers each), the same sum and weights
constexpr uint32_t kRouteLane = kMaxExperts / 32; /* a lane's experts at most (n_exp <= kMaxExperts) */
__global__ void route_kernel(const float* logits, uint32_t n_exp, uint32_t k, int32_t* ids, float* w, int32_t* rows) {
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
    if (!lane) ids[t * k + j] = bi, rows[t * k + j] = (int32_t) t;
  }
  if (lane) return;
  const float div = fmaxf(total, kSumFloor);
  for (uint32_t j = 0; j < k; j++) w[t * k + j] = pick[j] / div;
}

// single-wave softmax + top-k for n_exp <= 256: exact block_max<256> and block_sum<256> binary reduction trees in
// registers (zero LDS, zero barriers), matching route_kernel bit for bit including ties and NaNs
constexpr uint32_t kFusedExp = 256, kFusedPicks = 1024;
constexpr int kFusedBuckets = ROUTE_MAX_CHUNK, kFusedWords = kFusedBuckets / 4;
static_assert(kFusedBuckets % 4 == 0, "four 16-bit counters a word");

__device__ inline uint32_t rt_field(const uint64_t* w, int v) {
  return (uint32_t) ((w[(v - 1) / 4] >> (((v - 1) % 4) * 16)) & 0xffff);
}

__device__ inline void wave_route_256(const float* l, uint32_t n_exp, uint32_t k, int32_t* pid, float* pw) {
  const uint32_t lane = threadIdx.x & 31u;
  float xr[8], mr[8];
#pragma unroll
  for (uint32_t r = 0; r < 8; r++) {
    const uint32_t i = lane + 32u * r;
    xr[r] = i < n_exp ? l[i] : -INFINITY;
    mr[r] = i < n_exp ? fmaxf(-INFINITY, xr[r]) : -INFINITY;
  }
  float mv = fmaxf(fmaxf(fmaxf(mr[0], mr[4]), fmaxf(mr[2], mr[6])), fmaxf(fmaxf(mr[1], mr[5]), fmaxf(mr[3], mr[7])));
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
  float v[8];
#pragma unroll
  for (uint32_t r = 0; r < 8; r++) {
    const uint32_t i = lane + 32u * r;
    v[r] = i < n_exp ? pick_key(pr[r] * inv) : 0.0f;
  }
  uint32_t taken = 0;
  float pick[kMaxK], total = 0;
  for (uint32_t j = 0; j < k; j++) {
    float bv;
    const int bi = wave_pick<8>(v, n_exp, &taken, &bv);
    pid[j] = bi, pick[j] = bv, total += bv;
  }
  const float div = fmaxf(total, kSumFloor);
  for (uint32_t j = 0; j < k; j++) pw[j] = pick[j] / div;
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
  float a = fabsf(v);
  for (int o = kWave / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, kWave));
  q[(uint64_t) r * cols + (uint64_t) s * kWave + lane] = (int8_t) lane_q8_round(v, lane_q8_inv(a));
  if (lane == 0) d[(uint64_t) r * nblk + s] = lane_q8_scale(a);
}

// n_tok == 1 fast path: one 32-lane wave, zero LDS, zero barriers; all k experts strictly distinct
__device__ inline void route_tok1_body(const float* logits, uint32_t n_exp, uint32_t k, const void* const* tab,
                                       int32_t* ids, float* w, int32_t* rows, int32_t* gidx, int32_t* sidx, float* wsel,
                                       int32_t* cnt, int32_t* xrow, const void** wptr) {
  int32_t pid[kMaxK];
  float pw[kMaxK];
  wave_route_256(logits, n_exp, k, pid, pw);
  const uint32_t lane = threadIdx.x;
  if (lane >= k) return;
  const int32_t my_e = pid[lane];
  const float my_w = pw[lane];
  ids[lane] = my_e, w[lane] = my_w, rows[lane] = 0;
  uint32_t r = 0;
  for (uint32_t q = 0; q < k; q++) r += (uint32_t) (pid[q] < my_e);
  sidx[lane] = (int32_t) r, gidx[r] = 0, wsel[r] = my_w;
  cnt[r] = 1, xrow[r] = (int32_t) r;
  for (int q = 0; q < 3; q++) wptr[(uint64_t) q * k + r] = tab[(uint64_t) q * n_exp + (uint32_t) my_e];
}

__global__ __launch_bounds__(32) void route_tok1_kernel(const float* logits, uint32_t n_exp, uint32_t k,
                                                        const void* const* tab, int32_t* ids, float* w, int32_t* rows,
                                                        int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt,
                                                        int32_t* xrow, const void** wptr) {
  route_tok1_body(logits, n_exp, k, tab, ids, w, rows, gidx, sidx, wsel, cnt, xrow, wptr);
}

__global__ __launch_bounds__(256) void route_tok1_round_kernel(const float* logits, uint32_t n_exp, uint32_t k,
                                                               const void* const* tab, int32_t* ids, float* w,
                                                               int32_t* rows, int32_t* gidx, int32_t* sidx, float* wsel,
                                                               int32_t* cnt, int32_t* xrow, const void** wptr,
                                                               const float* __restrict__ x, uint32_t x_cols,
                                                               int8_t* __restrict__ xq, float* __restrict__ xqd) {
  if (blockIdx.x > 0) {
    round_x_block(blockIdx.x - 1, x, 1, x_cols, xq, xqd);
    return;
  }
  if (threadIdx.x < 32) route_tok1_body(logits, n_exp, k, tab, ids, w, rows, gidx, sidx, wsel, cnt, xrow, wptr);
}

// n_tok >= 2 (nk <= kFusedPicks, n_exp <= kFusedExp): block 0 runs 8-wave routing + prefix sum + scatter + emit;
// blocks >= 1 (when x != nullptr) quantize x -> (xq, xqd) in parallel on the otherwise-idle CUs
__global__ __launch_bounds__(256) void route_tok_multi_kernel(const float* logits, uint32_t n_tok, uint32_t n_exp,
                                                              uint32_t k, uint32_t chunk, const void* const* tab,
                                                              int32_t* ids, float* w, int32_t* rows, int32_t* gidx,
                                                              int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow,
                                                              const void** wptr, const float* __restrict__ x,
                                                              uint32_t x_cols, int8_t* __restrict__ xq,
                                                              float* __restrict__ xqd) {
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
    int32_t pid[kMaxK];
    float pw[kMaxK];
    wave_route_256(logits + (uint64_t) t * n_exp, n_exp, k, pid, pw);
    if (lane < k) {
      const uint32_t m = t * k + lane;
      const int32_t my_e = pid[lane];
      const float my_w = pw[lane];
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
    for (int32_t j = 0; j <= full; j++) {
      const int32_t c = j < full ? (int32_t) chunk : rest;
      if (!c) break;
      const uint32_t i = (uint32_t) (j < full ? full_at + j : from[c] + (int32_t) rt_field(before, c));
      cnt[i] = c, xrow[i] = start[e] + j * (int32_t) chunk;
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

// a block an expert: its picks placed in pick order (the stable sort's) - the picks a block-wide tile at a time, each
// one's place its expert's first plus the expert's picks before it (an exclusive scan of the tile's flags)
__global__ __launch_bounds__(kThreads) void place_kernel(const int32_t* ids, uint32_t n, uint32_t k, uint32_t n_exp,
                                                         Q4xExpertTiles t) {
  __shared__ uint32_t scan[kThreads];
  const uint32_t e = blockIdx.x;
  const int c = t.off[2 * n_exp + e];
  if (!c) return;
  const int p0 = t.off[e], s0 = t.off[n_exp + e];
  int done = 0;
  for (uint32_t i0 = 0; i0 < n && done < c; i0 += kThreads) {
    const uint32_t i = i0 + threadIdx.x, f = i < n && ids[i] == (int32_t) e;
    scan[threadIdx.x] = f;
    __syncthreads();
    for (uint32_t o = 1; o < kThreads; o <<= 1) {  // inclusive scan (Hillis-Steele)
      const uint32_t v = threadIdx.x >= o ? scan[threadIdx.x - o] : 0;
      __syncthreads();
      scan[threadIdx.x] += v;
      __syncthreads();
    }
    if (f) {
      const int q = p0 + done + (int) scan[threadIdx.x] - 1;
      t.where[i] = q, t.gidx[s0 + q - p0] = (int32_t) (i / k), t.hidx[s0 + q - p0] = q;
    }
    done += (int) scan[kThreads - 1];
    __syncthreads();  // the tile's scan read by every thread before the next one's
  }
}

__global__ void swiglu_kernel(const float* g, const float* u, uint64_t n, uint64_t total, float* y, Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) {
    const float v = silu(g[i]) * u[i];
    if (y) y[i] = v;
    x16_side(side, i, v);
  } else if (i < total) {
    x16_side(side, i, 0.0f);
  }
}

__global__ void moe_sum_kernel(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                               uint32_t dim, const float* shared, const float* shared_logit, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint64_t t = i / dim, d = i % dim;
  float sum = 0;
  for (uint32_t j = 0; j < k; j++) sum += y[(uint64_t) where[t * k + j] * dim + d] * w[t * k + j];
  out[i] = sum + shared[i] * sigmoid(shared_logit[t]);
}

// moe_sum_kernel's, 4 adjacent values a thread: each of a token's k rows one 16-byte load, not 4 - each value the
// same products and sums in the same order, so its bits
constexpr uint32_t kSumVec = 4;
__global__ void moe_sum4_kernel(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                                uint32_t dim, const float* shared, const float* shared_logit, float* out) {
  const uint64_t i = ((uint64_t) blockIdx.x * kThreads + threadIdx.x) * kSumVec;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint64_t t = i / dim, d = i % dim;
  float4 sum = {0, 0, 0, 0};
  for (uint32_t j = 0; j < k; j++) {
    const float4 v = *(const float4*) (y + (uint64_t) where[t * k + j] * dim + d);
    const float wj = w[t * k + j];
    sum.x += v.x * wj, sum.y += v.y * wj, sum.z += v.z * wj, sum.w += v.w * wj;
  }
  const float g = sigmoid(shared_logit[t]);
  const float4 sh = *(const float4*) (shared + i);
  *(float4*) (out + i) = float4{sum.x + sh.x * g, sum.y + sh.y * g, sum.z + sh.z * g, sum.w + sh.w * g};
}

}  // namespace

extern "C" bool q4x_route(const float* logits, uint32_t n_tok, uint32_t n_exp, uint32_t k, int32_t* ids, float* w,
                          int32_t* rows, void* stream) {
  if (!logits || !ids || !w || !rows || !n_tok || !n_exp || n_exp > kMaxExperts || !k || k > kMaxK || k > n_exp)
    return false;
  route_kernel<<<n_tok, kThreads, 0, st(stream)>>>(logits, n_exp, k, ids, w, rows);
  return ok();
}

extern "C" bool q4x_route_tok(const float* logits, uint32_t n_tok, uint32_t n_exp, uint32_t k, uint32_t chunk,
                              const void* const* tab, int32_t* ids, float* w, int32_t* rows, int32_t* gidx,
                              int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow, const void** wptr,
                              const float* x, uint32_t x_cols, int8_t* xq, float* xqd, void* stream) {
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
                                                                         sidx, wsel, cnt, xrow, wptr, x, x_cols, xq,
                                                                         xqd);
    else
      route_tok1_kernel<<<1, 32, 0, st(stream)>>>(logits, n_exp, k, tab, ids, w, rows, gidx, sidx, wsel, cnt, xrow,
                                                  wptr);
  } else {
    route_tok_multi_kernel<<<1 + rblocks, kFusedExp, 0, st(stream)>>>(logits, n_tok, n_exp, k, chunk, tab, ids, w, rows,
                                                                      gidx, sidx, wsel, cnt, xrow, wptr, x, x_cols, xq,
                                                                      xqd);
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
      !t->hidx || !t->xg || !t->yg || !t->xd || !t->yd || !t->where || !t->off)
    return false;
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
    if ((!t->tab[j] && (!t->base[j] || !t->bytes[j])) || !t->ptr[j]) return false;
  Q4xExpertBounds bd;
  const uint32_t bound_exp = (t->max_live && t->max_live < n_exp) ? t->max_live : n_exp;
  q4x_expert_bounds(n, bound_exp, &bd);
  if ((uint64_t) bd.slots * (dim > ff ? dim : ff) > UINT32_MAX) return false;
  tiles_kernel<<<1, kGroupThreads, 0, st(stream)>>>(ids, n, k, n_exp, dim, ff, *t, bd);
  if (!ok()) return false;
  if (n > kPlaceInline) place_kernel<<<n_exp, kThreads, 0, st(stream)>>>(ids, n, k, n_exp, *t);  // an expert a block
  return ok();
}

// a thread a slot's value: swiglu_kernel's expression, then x16_rows_kernel's rounding (mm::x16_put)
__global__ void swiglu_rows_kernel(const float* g, const float* u, uint32_t ff, const int32_t* idx, uint32_t slots,
                                   _Float16* x16, int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) slots * ff) return;
  const uint32_t s = (uint32_t) (i / ff), c = (uint32_t) (i % ff);
  const int32_t r = idx[s];
  const uint64_t at = (uint64_t) (r >= 0 ? r : 0) * ff + c;
  mm::x16_put(x16, s, c, ff, r >= 0 ? silu(g[at]) * u[at] : 0.0f, overflow);
}

extern "C" bool q4x_swiglu_rows(const float* g, const float* u, uint32_t ff, const int32_t* idx, uint32_t slots,
                                void* x16, int32_t* overflow, void* stream) {
  if (!g || !u || !idx || !x16 || !overflow || !slots || !ff || ff % mm::kTile) return false;
  const uint64_t work = (uint64_t) slots * ff;
  const uint64_t blocks = (work + kThreads - 1) / kThreads;
  if (blocks > UINT32_MAX) return false;
  swiglu_rows_kernel<<<(unsigned) blocks, kThreads, 0, st(stream)>>>(
      g, u, ff, idx, slots, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool q4x_swiglu(const float* g, const float* u, uint64_t n, float* y, const Q4xX16* side, void* stream) {
  if (!g || !u || !n || (!y && (!side || !side->x16))) return false;
  uint64_t total = n;
  if (side && side->x16 && !side->row0 && side->cols && !(n % side->cols)) {
    const uint64_t rows = n / side->cols;
    total = (rows + mm::kTile - 1) / mm::kTile * mm::kTile * side->cols;
  }
  swiglu_kernel<<<grid(total), kThreads, 0, st(stream)>>>(g, u, n, total, y, side_of(side));
  return ok();
}

__global__ void spin_kernel(uint64_t ticks) {  // wall_clock64: a constant rate (clock64 is the shader clock's)
  const uint64_t t0 = osmos_wall_clock();
  while (osmos_wall_clock() - t0 < ticks) osmos_sleep(8);
}

extern "C" bool q4x_spin(uint32_t us, void* stream) {
  static int khz = 0;  // wall_clock64's rate (hipDeviceAttributeWallClockRate, kHz), not the shader clock's: a spin
                       // counted at the wrong rate falls short of `us`
  if (!khz && (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0) != hipSuccess || khz <= 0)) return false;
  spin_kernel<<<1, 32, 0, st(stream)>>>((uint64_t) us * (uint64_t) khz / 1000);
  return ok();
}

extern "C" bool q4x_moe_sum(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                            uint32_t dim, const float* shared, const float* shared_logit, float* out, void* stream) {
  if (!y || !where || !w || !shared || !shared_logit || !out || !n_tok || !k || !dim) return false;
  const bool vec = dim % kSumVec == 0 && ((uintptr_t) y | (uintptr_t) shared | (uintptr_t) out) % 16 == 0;
  if (vec)
    moe_sum4_kernel<<<grid((uint64_t) n_tok * dim / kSumVec), kThreads, 0, st(stream)>>>(y, where, w, n_tok, k, dim,
                                                                                         shared, shared_logit, out);
  else
    moe_sum_kernel<<<grid((uint64_t) n_tok * dim), kThreads, 0, st(stream)>>>(y, where, w, n_tok, k, dim, shared,
                                                                               shared_logit, out);
  return ok();
}
