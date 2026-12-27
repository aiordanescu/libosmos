// route_tok (include/osmos/gpu/route.h): a decode's routed picks as the expert matvecs' tables on the GPU - any
// family's (moved from hy4.hip: the same kernel, the same bits)
#include <hip/hip_runtime.h>

#include <cmath>

#include "lane.h"
#include "launch.h"
#include "q8_round.h"
#include "router.h"

using namespace launches;

extern "C" {
#include "osmos/gpu/route.h"
}

namespace {

// route_tok: one block. the picks counted by expert, the rows' prefix sum (an expert's rows from its start: experts
// ascending, an expert's tokens ascending, the host's order) and the entries' by count (an expert's full chunks one
// 32-bit sum; its rest, a count under chunk, one of kBuckets 16-bit counters packed four to a word - each at most an
// expert's one, under 65,536: the entries of each count before an expert's), then the tokens a group at a time
// (each thread a pick): a pick's row its expert's start, the group's earlier tokens that picked it, the rows placed
// before the group. the entries by count, the most first, experts ascending within one (0.18.1: q8_experts' exact
// launches each a range of counts over the entries that can hold it - an entry of more than c picks among the first
// n x k / (c + 1)); an expert's chunks of `chunk` rows its full ones (count chunk) then its rest
constexpr int kRouteThreads = 1024;
constexpr int kBuckets = ROUTE_MAX_CHUNK, kWords = kBuckets / 4;
static_assert(kRouteThreads == ROUTE_MAX_EXPERTS, "the prefix sums: a thread an expert");
static_assert(kBuckets % 4 == 0, "four 16-bit counters a word");

__device__ inline uint32_t field(const uint64_t* w, int v) {  // bucket v's counter (1 .. kBuckets)
  return (uint32_t) ((w[(v - 1) / 4] >> (((v - 1) % 4) * 16)) & 0xffff);
}

__device__ inline __attribute__((always_inline)) void route_body(
    const int32_t* idx, const float* wtok, uint32_t n, uint32_t k, uint32_t E, uint32_t chunk,
    const void* const* tab, int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow,
    const void** wptr, int32_t* fault, uint32_t* picks, const float* scale_tab = nullptr, float* sg = nullptr,
    float* su = nullptr, float* a = nullptr) {
  constexpr int kWaves = kRouteThreads / 32;
  __shared__ int32_t count[ROUTE_MAX_EXPERTS], start[ROUTE_MAX_EXPERTS];
  __shared__ int32_t run[ROUTE_MAX_EXPERTS];
  __shared__ uint32_t mask[ROUTE_MAX_EXPERTS];
  __shared__ int32_t w_start[kWaves], w_fp[kWaves];
  __shared__ uint64_t w_pk[kWords][kWaves];
  __shared__ int32_t bad, total, from[kBuckets + 2];
  const uint32_t tid = threadIdx.x, nk = n * k;
  for (uint32_t e = tid; e < ROUTE_MAX_EXPERTS; e += kRouteThreads) count[e] = 0, run[e] = 0, mask[e] = 0;
  if (tid == 0) bad = 0;
  __syncthreads();
  for (uint32_t m = tid; m < nk; m += kRouteThreads) {
    const int32_t e = idx[m];
    bool b = e < 0 || (uint32_t) e >= E || !tab[e] || !tab[(uint64_t) E + e] || !tab[(uint64_t) 2 * E + e];
    for (uint32_t s = m - m % k; !b && s < m; s++) b = idx[s] == e;
    if (b)
      bad = 1;
    else
      atomicAdd(&count[e], 1);
  }
  __syncthreads();
  if (bad) {
    for (uint32_t m = tid; m < nk; m += kRouteThreads) {
      cnt[m] = 0, gidx[m] = 0, sidx[m] = 0, xrow[m] = 0;
      if (scale_tab)
        sg[m] = 0.0f, su[m] = 0.0f, a[m] = 0.0f;
      else
        wsel[m] = 0.0f;
    }
    if (tid == 0) *fault = 1;
    return;
  }
  // an expert's entries: c / chunk full ones (count chunk), then one of the rest (c % chunk) if any - their counts'
  // counters, and the rows, prefix-summed together (intra-wave shuffle scan + 32-wave scan: fits 48 KB static LDS)
  const int32_t c_own = tid < E ? count[tid] : 0, full = c_own / (int32_t) chunk, rest = c_own % (int32_t) chunk;
  uint64_t own[kWords];
  for (int w = 0; w < kWords; w++) own[w] = 0;
  if (rest) own[(rest - 1) / 4] += (uint64_t) 1 << (((rest - 1) % 4) * 16);
  const uint32_t lane = tid & 31u, wave = tid >> 5;
  int32_t s_inc = c_own, f_inc = full;
  uint64_t p_inc[kWords];
  for (int w = 0; w < kWords; w++) p_inc[w] = own[w];
  for (uint32_t d = 1; d < 32; d <<= 1) {
    const int32_t sa = __shfl_up(s_inc, d, 32), fa = __shfl_up(f_inc, d, 32);
    if (lane >= d) s_inc += sa, f_inc += fa;
    for (int w = 0; w < kWords; w++) {
      const uint32_t lo = __shfl_up((uint32_t) p_inc[w], d, 32);
      const uint32_t hi = __shfl_up((uint32_t) (p_inc[w] >> 32), d, 32);
      if (lane >= d) p_inc[w] += ((uint64_t) hi << 32) | lo;  // (fields never carry: each under 65,536)
    }
  }
  if (lane == 31) {
    w_start[wave] = s_inc, w_fp[wave] = f_inc;
    for (int w = 0; w < kWords; w++) w_pk[w][wave] = p_inc[w];
  }
  __syncthreads();
  if (wave == 0) {
    int32_t ws = w_start[lane], wf = w_fp[lane];
    uint64_t wp[kWords];
    for (int w = 0; w < kWords; w++) wp[w] = w_pk[w][lane];
    for (uint32_t d = 1; d < 32; d <<= 1) {
      const int32_t sa = __shfl_up(ws, d, 32), fa = __shfl_up(wf, d, 32);
      if (lane >= d) ws += sa, wf += fa;
      for (int w = 0; w < kWords; w++) {
        const uint32_t lo = __shfl_up((uint32_t) wp[w], d, 32);
        const uint32_t hi = __shfl_up((uint32_t) (wp[w] >> 32), d, 32);
        if (lane >= d) wp[w] += ((uint64_t) hi << 32) | lo;
      }
    }
    w_start[lane] = ws, w_fp[lane] = wf;
    for (int w = 0; w < kWords; w++) w_pk[w][lane] = wp[w];
    if (lane == 31) {  // each count's first entry, the most first: from[c] .. from[c] + its total
      int32_t at = wf;  // the full chunks first (count chunk), then each count under it
      from[chunk] = 0;
      for (int v = (int) chunk - 1; v >= 1; v--) from[v] = at, at += (int32_t) field(wp, v);
      total = at;
    }
  }
  __syncthreads();
  const int32_t ws_pre = wave ? w_start[wave - 1] : 0;
  const int32_t wf_pre = wave ? w_fp[wave - 1] : 0;
  start[tid] = s_inc + ws_pre - c_own;
  uint64_t before[kWords];  // the entries of each count under chunk before this expert's, and its full chunks' first
  for (int w = 0; w < kWords; w++) before[w] = p_inc[w] + (wave ? w_pk[w][wave - 1] : 0) - own[w];
  const int32_t full_at = f_inc + wf_pre - full;
  __syncthreads();
  constexpr uint32_t kMaskTok = 32;  // 32-bit per-expert presence mask: O(1) rank via __popc (unique expert per token)
  for (uint32_t t0 = 0; t0 < n; t0 += kMaskTok) {
    const uint32_t t_end = t0 + kMaskTok < n ? t0 + kMaskTok : n;
    const uint32_t m0 = t0 * k, m_end = t_end * k;
    for (uint32_t m = m0 + tid; m < m_end; m += kRouteThreads)
      atomicOr(&mask[idx[m]], 1u << (m / k - t0));
    __syncthreads();
    for (uint32_t m = m0 + tid; m < m_end; m += kRouteThreads) {
      const int32_t e = idx[m];
      const uint32_t t = m / k, bit = t - t0;
      const int32_t rank = __popc(mask[e] & ((1u << bit) - 1u));
      const int32_t r = start[e] + run[e] + rank;
      gidx[r] = (int32_t) t, sidx[m] = r;
      if (scale_tab) {
        const uint64_t ne = E, eu = (uint32_t) e;
        sg[r] = scale_tab[eu], su[r] = scale_tab[ne + eu], a[m] = wtok[m] * scale_tab[2 * ne + eu];
      } else {
        wsel[r] = wtok[m];
      }
    }
    if (t_end < n) {
      __syncthreads();
      if (tid < E) run[tid] += __popc(mask[tid]), mask[tid] = 0;
      __syncthreads();
    }
  }
  if (tid < E && c_own) {
    const uint32_t e = tid;
    if (picks) picks[e] += (uint32_t) c_own;
    for (int32_t j = 0; j <= full; j++) {
      const int32_t c = j < full ? (int32_t) chunk : rest;
      if (!c) break;
      const uint32_t i = (uint32_t) (j < full ? full_at + j : from[c] + (int32_t) field(before, c));
      cnt[i] = c, xrow[i] = start[e] + j * (int32_t) chunk;
      for (int q = 0; q < 3; q++) wptr[(uint64_t) q * nk + i] = tab[(uint64_t) q * E + e];
    }
  }
  for (uint32_t i = (uint32_t) total + tid; i < nk; i += kRouteThreads) cnt[i] = 0;
}

__global__ __launch_bounds__(kRouteThreads) void route_kernel(const int32_t* idx, const float* wtok, uint32_t n,
                                                              uint32_t k, uint32_t E, uint32_t chunk,
                                                              const void* const* tab,
                                                              int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt,
                                                              int32_t* xrow, const void** wptr, int32_t* fault) {
  route_body(idx, wtok, n, k, E, chunk, tab, gidx, sidx, wsel, cnt, xrow, wptr, fault, nullptr);
}

__device__ inline void route_q8_round_block(const float* x, uint32_t n, uint32_t x_cols, int8_t* xq, float* xqd) {
  const uint32_t nblk = x_cols / LANE_Q8_VALUES;
  const uint64_t blk = (uint64_t) (blockIdx.x - 1u) * (kRouteThreads / 32u) + (threadIdx.x >> 5);
  if (blk >= (uint64_t) n * nblk) return;
  const int lane = (int) (threadIdx.x & 31u);
  const uint32_t r = (uint32_t) (blk / nblk), s = (uint32_t) (blk % nblk);
  const float v = x[(uint64_t) r * x_cols + (uint64_t) s * LANE_Q8_VALUES + lane];
  q8r::wave_round(v, lane, xq + (uint64_t) r * x_cols + (uint64_t) s * LANE_Q8_VALUES, xqd + (uint64_t) r * nblk + s);
}

template <int Score, int R>
__global__ __launch_bounds__(kRouteThreads) void route_scored_kernel(
    const float* logits, const float* bias, uint32_t n, uint32_t k, uint32_t E, float scale, uint32_t chunk,
    const void* const* tab, int32_t* idx, float* wtok, int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt,
    int32_t* xrow, const void** wptr, int32_t* fault, uint32_t* picks, const float* x, uint32_t x_cols, int8_t* xq,
    float* xqd) {
  if (blockIdx.x > 0) {
    route_q8_round_block(x, n, x_cols, xq, xqd);
    return;
  }
  __shared__ int32_t idx_s[kRouteThreads];
  __shared__ float wtok_s[kRouteThreads];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, nk = n * k;
  const bool use_lds = nk <= kRouteThreads;
  constexpr bool kParScore = (Score != OPS_SCORE_SIGMOID_LOGIT_BIAS && R >= 16);
  __shared__ float keys_s[kParScore ? 4096u : 1u];
  if constexpr (kParScore) {
    if (n <= 32u && (uint64_t) n * E <= 4096u) {
      router::tokens_parallel<Score, R>(logits, bias, n, E, k, scale, keys_s, idx, wtok, use_lds ? idx_s : nullptr,
                                        use_lds ? wtok_s : nullptr);
    } else {
      for (uint32_t t = wave; t < n; t += kRouteThreads / 32u)
        router::token_wave<Score, R>(logits, bias, E, k, scale, t, idx, wtok, use_lds ? idx_s : nullptr,
                                     use_lds ? wtok_s : nullptr);
    }
  } else {
    for (uint32_t t = wave; t < n; t += kRouteThreads / 32u)
      router::token_wave<Score, R>(logits, bias, E, k, scale, t, idx, wtok, use_lds ? idx_s : nullptr,
                                   use_lds ? wtok_s : nullptr);
  }
  __syncthreads();
  route_body(use_lds ? idx_s : idx, use_lds ? wtok_s : wtok, n, k, E, chunk, tab, gidx, sidx, wsel, cnt, xrow, wptr,
             fault, picks);
}

// Fast single-token (n == 1) single-wave scored router + parallel Q8 rounding (0-ULP identical to route_scored_kernel:
// k <= OPS_MAX_TOPK <= 32 unique picks sorted ascending in one 32-thread wave, ~140 B LDS vs 26 KB, zero prefix scan)
template <int Score, int R>
__global__ __launch_bounds__(32) void route_scored_one_kernel(
    const float* logits, const float* bias, uint32_t k, uint32_t E, float scale, const void* const* tab, int32_t* idx,
    float* wtok, int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow, const void** wptr,
    int32_t* fault, uint32_t* picks, const float* x, int8_t* xq, float* xqd) {
  static_assert(OPS_MAX_TOPK <= 32, "one-token router fits in one wave");
  const uint32_t lane = threadIdx.x;
  if (blockIdx.x > 0) {
    const uint32_t s = blockIdx.x - 1u;
    const float v = x[(uint64_t) s * LANE_Q8_VALUES + lane];
    q8r::wave_round(v, (int) lane, xq + (uint64_t) s * LANE_Q8_VALUES, xqd + s);
    return;
  }
  __shared__ int32_t idx_s[OPS_MAX_TOPK], bad_s;
  __shared__ float wtok_s[OPS_MAX_TOPK];
  if (lane == 0) bad_s = 0;
  if constexpr (osmos_cuda) {
    // Conflict-free shared storage for key (and sc when Score != OPS_SCORE_SIGMOID_LOGIT_BIAS) eliminates 128-256B
    // local-stack spills; for OPS_SCORE_SIGMOID_LOGIT_BIAS compute sigmoid ONLY for the k winning experts (64x fewer
    // expf + IEEE fdiv calls on E=512, 0-ULP identical!).
    __shared__ float key_s[R * 32];
    __shared__ float sc_s[Score == OPS_SCORE_SIGMOID_LOGIT_BIAS ? 1 : R * 32];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint32_t e = lane + 32u * (uint32_t) r;
      const float l = e < E ? logits[e] : 0.0f;
      if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS) {
        key_s[r * 32 + lane] = e < E ? pick_key(l + bias[e]) : 0.0f;
      } else {
        const float scv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(l) : sqrtf(softplus(l));
        sc_s[r * 32 + lane] = scv;
        key_s[r * 32 + lane] = e < E ? pick_key(scv + bias[e]) : 0.0f;
      }
    }
    osmos_wave_fence();  // (lane 0 reads the winner's sc_s, another lane's write: shuffles don't order shared memory)
    uint32_t taken = 0;
    float sum = 0.0f;
    for (uint32_t s = 0; s < k; s++) {
      float bv = -INFINITY;
      int bi = kPickNone;
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint32_t e = lane + 32u * (uint32_t) r;
        if (32u * (uint32_t) r >= E) break;
        const float kv = key_s[r * 32 + lane];
        if (e < E && !((taken >> r) & 1u) && (bi == kPickNone || kv > bv)) bv = kv, bi = (int) e;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (oi != kPickNone && (bi == kPickNone || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
      }
      if (bi != kPickNone && (uint32_t) bi % 32 == lane) taken |= 1u << ((uint32_t) bi / 32);
      if (lane == 0) {
        float wv = 0.0f;
        if ((uint32_t) bi < E) {
          if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS)
            wv = sigmoid(logits[(uint32_t) bi]);
          else
            wv = sc_s[(uint32_t) bi];
        }
        if (idx) idx[s] = bi;
        idx_s[s] = bi;
        wtok_s[s] = wv;
        sum += wv;
      }
    }
    if (lane == 0) {
      const float denom = sum + router::kRouteEps;
      for (uint32_t s = 0; s < k; s++) {
        const float ws = wtok_s[s] / denom * scale;
        if (wtok) wtok[s] = ws;
        wtok_s[s] = ws;
      }
    }
  } else {
    router::token_wave<Score, R>(logits, bias, E, k, scale, 0u, idx, wtok, idx_s, wtok_s);
  }
  __syncthreads();
  int32_t e = -1;
  if (lane < k) {
    e = idx_s[lane];
    bool b = e < 0 || (uint32_t) e >= E || !tab[e] || !tab[(uint64_t) E + e] || !tab[(uint64_t) 2 * E + e];
    for (uint32_t s = 0; !b && s < lane; s++) b = idx_s[s] == e;
    if (b) bad_s = 1;
  }
  __syncthreads();
  if (bad_s) {
    if (lane < k) cnt[lane] = 0, gidx[lane] = 0, sidx[lane] = 0, xrow[lane] = 0, wsel[lane] = 0.0f;
    if (lane == 0) *fault = 1;
    return;
  }
  if (lane < k) {
    uint32_t r = 0;
    for (uint32_t s = 0; s < k; s++)
      if (idx_s[s] < e) r++;
    gidx[r] = 0, sidx[lane] = (int32_t) r, wsel[r] = wtok_s[lane], cnt[r] = 1, xrow[r] = (int32_t) r;
    for (int q = 0; q < 3; q++) wptr[(uint64_t) q * k + r] = tab[(uint64_t) q * E + (uint32_t) e];
    if (picks) picks[e] += 1u;
  }
}

__device__ inline float route_ldg(const float* p) {
#if defined(__CUDACC__)
  return __ldg(p);
#else
  return *p;
#endif
}

template <typename T>
__device__ inline T route_shfl_xor(T v, int o) {
#if defined(__CUDACC__)
  return __shfl_xor_sync(0xFFFFFFFFu, v, o);
#else
  return __shfl_xor(v, o, 32);
#endif
}

// 256-thread (8-wave) parallel single-token router for E > 128: computes 8x fewer serial sigmoid/softplus
// calls per thread (2 vs 16 on E=512), keeps keys in registers with zero spills, exact 0-ULP tie-breaking.
template <int Score, int R8>
__global__ __launch_bounds__(256) void route_scored_one_256_kernel(
    const float* logits, const float* bias, uint32_t k, uint32_t E, float scale, const void* const* tab, int32_t* idx,
    float* wtok, int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow, const void** wptr,
    int32_t* fault, uint32_t* picks, const float* x, uint32_t x_cols, int8_t* xq, float* xqd) {
  static_assert(OPS_MAX_TOPK <= 32, "one-token router fits in one wave");
  const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
  if (blockIdx.x > 0) {
    const uint32_t s = (blockIdx.x - 1u) * 8u + warp;
    if (s < x_cols / LANE_Q8_VALUES) {
      const float v = x[(uint64_t) s * LANE_Q8_VALUES + lane];
      q8r::wave_round(v, (int) lane, xq + (uint64_t) s * LANE_Q8_VALUES, xqd + s);
    }
    return;
  }
  __shared__ int32_t idx_s[OPS_MAX_TOPK], bad_s, sh_wi[8], sh_win;
  __shared__ float wtok_s[OPS_MAX_TOPK], sh_wv[8];
  __shared__ float sc_s[Score == OPS_SCORE_SIGMOID_LOGIT_BIAS ? 1 : R8 * 256];
  if (tid == 0) bad_s = 0;
  float my_k[R8];
#pragma unroll
  for (int r = 0; r < R8; r++) {
    const uint32_t e = tid + 256u * (uint32_t) r;
    const float l = e < E ? route_ldg(logits + e) : 0.0f;
    if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS) {
      my_k[r] = e < E ? pick_key(l + route_ldg(bias + e)) : 0.0f;
    } else {
      const float scv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(l) : sqrtf(softplus(l));
      if (e < E) sc_s[e] = scv;
      my_k[r] = e < E ? pick_key(scv + route_ldg(bias + e)) : 0.0f;
    }
  }
  uint32_t taken = 0u;
  float sum = 0.0f;
  for (uint32_t s = 0; s < k; s++) {
    float bv = -INFINITY;
    int bi = kPickNone;
#pragma unroll
    for (int r = 0; r < R8; r++) {
      const uint32_t e = tid + 256u * (uint32_t) r;
      if (e < E && !((taken >> r) & 1u) && (bi == kPickNone || my_k[r] > bv)) bv = my_k[r], bi = (int) e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = route_shfl_xor(bv, o);
      const int oi = route_shfl_xor(bi, o);
      if (oi != kPickNone && (bi == kPickNone || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
    }
    if (lane == 0u) sh_wv[warp] = bv, sh_wi[warp] = bi;
    __syncthreads();
    if (warp == 0u) {
      float wbv = lane < 8u ? sh_wv[lane] : -INFINITY;
      int wbi = lane < 8u ? sh_wi[lane] : kPickNone;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const float ov = route_shfl_xor(wbv, o);
        const int oi = route_shfl_xor(wbi, o);
        if (oi != kPickNone && (wbi == kPickNone || ov > wbv || (ov == wbv && oi < wbi))) wbv = ov, wbi = oi;
      }
      if (lane == 0u) {
        sh_win = wbi;
        float wv = 0.0f;
        if ((uint32_t) wbi < E) {
          if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS)
            wv = sigmoid(logits[(uint32_t) wbi]);
          else
            wv = sc_s[(uint32_t) wbi];
        }
        if (idx) idx[s] = wbi;
        idx_s[s] = wbi;
        wtok_s[s] = wv;
        sum += wv;
      }
    }
    __syncthreads();
    const int win = sh_win;
    if (win != kPickNone && ((uint32_t) win & 255u) == tid) taken |= 1u << ((uint32_t) win >> 8);
  }
  if (tid == 0u) {
    const float denom = sum + router::kRouteEps;
    for (uint32_t s = 0; s < k; s++) {
      const float ws = wtok_s[s] / denom * scale;
      if (wtok) wtok[s] = ws;
      wtok_s[s] = ws;
    }
  }
  __syncthreads();
  if (warp != 0u) return;
  int32_t e = -1;
  if (lane < k) {
    e = idx_s[lane];
    bool b = e < 0 || (uint32_t) e >= E || !tab[e] || !tab[(uint64_t) E + e] || !tab[(uint64_t) 2 * E + e];
    for (uint32_t s = 0; !b && s < lane; s++) b = idx_s[s] == e;
    if (b) bad_s = 1;
  }
#if defined(__CUDACC__)
  __syncwarp();
#else
  osmos_wave_fence();
#endif
  if (bad_s) {
    if (lane < k) cnt[lane] = 0, gidx[lane] = 0, sidx[lane] = 0, xrow[lane] = 0, wsel[lane] = 0.0f;
    if (lane == 0u) *fault = 1;
    return;
  }
  if (lane < k) {
    uint32_t r = 0;
    for (uint32_t s = 0; s < k; s++)
      if (idx_s[s] < e) r++;
    gidx[r] = 0, sidx[lane] = (int32_t) r, wsel[r] = wtok_s[lane], cnt[r] = 1, xrow[r] = (int32_t) r;
    for (int q = 0; q < 3; q++) wptr[(uint64_t) q * k + r] = tab[(uint64_t) q * E + (uint32_t) e];
    if (picks) picks[e] += 1u;
  }
}

template <int Score>
bool launch_route_scored(const float* logits, const float* bias, uint32_t n_tok, uint32_t k, uint32_t n_exp,
                         float scale, uint32_t chunk, const void* const* tab, int32_t* idx, float* wtok, int32_t* gidx,
                         int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault,
                         uint32_t* picks, const float* x, uint32_t x_cols, int8_t* xq, float* xqd, uint32_t gx,
                         hipStream_t s) {
  if (n_tok == 1u) {
    if (n_exp > 128u) {
      const uint32_t n_q8 = x ? x_cols / LANE_Q8_VALUES : 0u;
      const uint32_t gx256 = 1u + (n_q8 + 7u) / 8u;
      if (n_exp <= 256u)
        route_scored_one_256_kernel<Score, 1><<<gx256, 256, 0, s>>>(logits, bias, k, n_exp, scale, tab, idx, wtok, gidx,
                                                                    sidx, wsel, cnt, xrow, wptr, fault, picks, x,
                                                                    x_cols, xq, xqd);
      else if (n_exp <= 512u)
        route_scored_one_256_kernel<Score, 2><<<gx256, 256, 0, s>>>(logits, bias, k, n_exp, scale, tab, idx, wtok, gidx,
                                                                    sidx, wsel, cnt, xrow, wptr, fault, picks, x,
                                                                    x_cols, xq, xqd);
      else
        route_scored_one_256_kernel<Score, 4><<<gx256, 256, 0, s>>>(logits, bias, k, n_exp, scale, tab, idx, wtok, gidx,
                                                                    sidx, wsel, cnt, xrow, wptr, fault, picks, x,
                                                                    x_cols, xq, xqd);
      return ok();
    }
    const uint32_t gx1 = 1u + (x ? x_cols / LANE_Q8_VALUES : 0u);
    if (n_exp <= 128u)
      route_scored_one_kernel<Score, 4><<<gx1, 32, 0, s>>>(logits, bias, k, n_exp, scale, tab, idx, wtok, gidx, sidx,
                                                           wsel, cnt, xrow, wptr, fault, picks, x, xq, xqd);
    else if (n_exp <= 256u)
      route_scored_one_kernel<Score, 8><<<gx1, 32, 0, s>>>(logits, bias, k, n_exp, scale, tab, idx, wtok, gidx, sidx,
                                                           wsel, cnt, xrow, wptr, fault, picks, x, xq, xqd);
    else if (n_exp <= 512u)
      route_scored_one_kernel<Score, 16><<<gx1, 32, 0, s>>>(logits, bias, k, n_exp, scale, tab, idx, wtok, gidx, sidx,
                                                            wsel, cnt, xrow, wptr, fault, picks, x, xq, xqd);
    else
      route_scored_one_kernel<Score, 32><<<gx1, 32, 0, s>>>(logits, bias, k, n_exp, scale, tab, idx, wtok, gidx, sidx,
                                                            wsel, cnt, xrow, wptr, fault, picks, x, xq, xqd);
    return ok();
  }
  if (n_exp <= 128u)
    route_scored_kernel<Score, 4><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, scale, chunk, tab, idx,
                                                               wtok, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x,
                                                               x_cols, xq, xqd);
  else if (n_exp <= 256u)
    route_scored_kernel<Score, 8><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, scale, chunk, tab, idx,
                                                               wtok, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x,
                                                               x_cols, xq, xqd);
  else if (n_exp <= 512u)
    route_scored_kernel<Score, 16><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, scale, chunk, tab, idx,
                                                                wtok, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks,
                                                                x, x_cols, xq, xqd);
  else
    route_scored_kernel<Score, 32><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, scale, chunk, tab, idx,
                                                                wtok, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks,
                                                                x, x_cols, xq, xqd);
  return ok();
}

template <int R>
__global__ __launch_bounds__(kRouteThreads) void route_scored_ink2_kernel(
    const float* logits, const float* bias, uint32_t n, uint32_t k, uint32_t E, float scale, uint32_t chunk,
    const void* const* tab, const float* scale_tab, int32_t* idx, float* wtok, int32_t* gidx, int32_t* sidx, float* sg,
    float* su, float* a, int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault, uint32_t* picks,
    const float* x, uint32_t x_cols, int8_t* xq, float* xqd) {
  if (blockIdx.x > 0) {
    route_q8_round_block(x, n, x_cols, xq, xqd);
    return;
  }
  __shared__ int32_t idx_s[kRouteThreads];
  __shared__ float wtok_s[kRouteThreads];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, nk = n * k;
  const bool use_lds = nk <= kRouteThreads;
  for (uint32_t t = wave; t < n; t += kRouteThreads / 32u)
    router::token_wave<OPS_SCORE_SIGMOID, R>(logits, bias, E, k, scale, t, idx, wtok, use_lds ? idx_s : nullptr,
                                             use_lds ? wtok_s : nullptr);
  __syncthreads();
  route_body(use_lds ? idx_s : idx, use_lds ? wtok_s : wtok, n, k, E, chunk, tab, gidx, sidx, nullptr, cnt, xrow, wptr,
             fault, picks, scale_tab, sg, su, a);
}

}  // namespace

extern "C" bool route_tok(const int32_t* idx, const float* wtok, uint32_t n_tok, uint32_t k, uint32_t n_exp,
                          uint32_t chunk, const void* const* tab, int32_t* gidx, int32_t* sidx, float* wsel,
                          int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault, void* stream) {
  if (!k || k > ROUTE_MAX_K || !n_exp || n_exp > ROUTE_MAX_EXPERTS || !chunk || chunk > ROUTE_MAX_CHUNK || !n_tok ||
      (uint64_t) n_tok * k > 0xffffffffu || !tab || !idx ||
      !wtok || !gidx || !sidx || !wsel || !cnt || !xrow || !wptr || !fault)
    return false;
  route_kernel<<<1, kRouteThreads, 0, st(stream)>>>(idx, wtok, n_tok, k, n_exp, chunk, tab, gidx, sidx, wsel, cnt, xrow,
                                                    wptr, fault);
  return ok();
}

extern "C" bool route_tok_scored_q8(const float* logits, const float* bias, uint32_t n_tok, uint32_t k,
                                    uint32_t n_exp, float scale, OpsScore score, uint32_t chunk,
                                    const void* const* tab, int32_t* idx, float* wtok, int32_t* gidx, int32_t* sidx,
                                    float* wsel, int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault,
                                    uint32_t* picks, const float* x, uint32_t x_cols, int8_t* xq, float* xqd,
                                    void* stream) {
  if (!logits || !bias || !k || k > OPS_MAX_TOPK || k > ROUTE_MAX_K || !n_exp || n_exp > OPS_MAX_EXPERTS ||
      n_exp > ROUTE_MAX_EXPERTS || k > n_exp || !std::isfinite(scale) || !chunk || chunk > ROUTE_MAX_CHUNK || !n_tok ||
      (uint64_t) n_tok * k > 0xffffffffu || !tab || ((uint64_t) n_tok * k > kRouteThreads && (!idx || !wtok)) ||
      !gidx || !sidx || !wsel || !cnt || !xrow || !wptr || !fault ||
      (x && (!x_cols || x_cols % LANE_Q8_VALUES || !xq || !xqd)))
    return false;
  const uint64_t total_q8 = x ? (uint64_t) n_tok * (x_cols / LANE_Q8_VALUES) : 0ull;
  const uint64_t round_ctas = (total_q8 + (kRouteThreads / 32u) - 1u) / (kRouteThreads / 32u);
  if (1ull + round_ctas > 0xffffffffull) return false;
  const uint32_t gx = (uint32_t) (1ull + round_ctas);
  if (score == OPS_SCORE_SIGMOID)
    return launch_route_scored<OPS_SCORE_SIGMOID>(logits, bias, n_tok, k, n_exp, scale, chunk, tab, idx, wtok, gidx,
                                                  sidx, wsel, cnt, xrow, wptr, fault, picks, x, x_cols, xq, xqd, gx,
                                                  st(stream));
  if (score == OPS_SCORE_SIGMOID_LOGIT_BIAS)
    return launch_route_scored<OPS_SCORE_SIGMOID_LOGIT_BIAS>(logits, bias, n_tok, k, n_exp, scale, chunk, tab, idx,
                                                             wtok, gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x,
                                                             x_cols, xq, xqd, gx, st(stream));
  if (score == OPS_SCORE_SQRT_SOFTPLUS)
    return launch_route_scored<OPS_SCORE_SQRT_SOFTPLUS>(logits, bias, n_tok, k, n_exp, scale, chunk, tab, idx, wtok,
                                                        gidx, sidx, wsel, cnt, xrow, wptr, fault, picks, x, x_cols, xq,
                                                        xqd, gx, st(stream));
  return false;
}

extern "C" bool route_tok_scored_picks(const float* logits, const float* bias, uint32_t n_tok, uint32_t k,
                                       uint32_t n_exp, float scale, OpsScore score, uint32_t chunk,
                                       const void* const* tab, int32_t* idx, float* wtok, int32_t* gidx, int32_t* sidx,
                                       float* wsel, int32_t* cnt, int32_t* xrow, const void** wptr, int32_t* fault,
                                       uint32_t* picks, void* stream) {
  if (!idx || !wtok) return false;
  return route_tok_scored_q8(logits, bias, n_tok, k, n_exp, scale, score, chunk, tab, idx, wtok, gidx, sidx, wsel, cnt,
                             xrow, wptr, fault, picks, nullptr, 0, nullptr, nullptr, stream);
}

extern "C" bool route_tok_scored(const float* logits, const float* bias, uint32_t n_tok, uint32_t k, uint32_t n_exp,
                                 float scale, OpsScore score, uint32_t chunk, const void* const* tab, int32_t* idx,
                                 float* wtok, int32_t* gidx, int32_t* sidx, float* wsel, int32_t* cnt, int32_t* xrow,
                                 const void** wptr, int32_t* fault, void* stream) {
  return route_tok_scored_picks(logits, bias, n_tok, k, n_exp, scale, score, chunk, tab, idx, wtok, gidx, sidx, wsel,
                                cnt, xrow, wptr, fault, nullptr, stream);
}

extern "C" bool route_tok_scored_ink2(const float* logits, const float* bias, uint32_t n_tok, uint32_t k,
                                      uint32_t n_exp, float route_scale, uint32_t chunk, const void* const* tab,
                                      const float* scale_tab, int32_t* idx, float* wtok, int32_t* gidx, int32_t* sidx,
                                      float* sg, float* su, float* a, int32_t* cnt, int32_t* xrow, const void** wptr,
                                      int32_t* fault, uint32_t* picks, const float* x, uint32_t x_cols, int8_t* xq,
                                      float* xqd, void* stream) {
  if (!logits || !bias || !k || k > OPS_MAX_TOPK || k > ROUTE_MAX_K || !n_exp || n_exp > OPS_MAX_EXPERTS ||
      n_exp > ROUTE_MAX_EXPERTS || k > n_exp || !std::isfinite(route_scale) || !chunk || chunk > ROUTE_MAX_CHUNK ||
      !n_tok || (uint64_t) n_tok * k > 0xffffffffu || !tab || !scale_tab ||
      ((uint64_t) n_tok * k > kRouteThreads && (!idx || !wtok)) || !gidx || !sidx || !sg || !su || !a || !cnt ||
      !xrow || !wptr || !fault || (x && (!x_cols || x_cols % LANE_Q8_VALUES || !xq || !xqd)))
    return false;
  const uint64_t total_q8 = x ? (uint64_t) n_tok * (x_cols / LANE_Q8_VALUES) : 0ull;
  const uint64_t round_ctas = (total_q8 + (kRouteThreads / 32u) - 1u) / (kRouteThreads / 32u);
  if (1ull + round_ctas > 0xffffffffull) return false;
  const uint32_t gx = (uint32_t) (1ull + round_ctas);
  const hipStream_t s = st(stream);
  if (n_exp <= 128u)
    route_scored_ink2_kernel<4><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, route_scale, chunk, tab,
                                                             scale_tab, idx, wtok, gidx, sidx, sg, su, a, cnt, xrow,
                                                             wptr, fault, picks, x, x_cols, xq, xqd);
  else if (n_exp <= 256u)
    route_scored_ink2_kernel<8><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, route_scale, chunk, tab,
                                                             scale_tab, idx, wtok, gidx, sidx, sg, su, a, cnt, xrow,
                                                             wptr, fault, picks, x, x_cols, xq, xqd);
  else if (n_exp <= 512u)
    route_scored_ink2_kernel<16><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, route_scale, chunk, tab,
                                                              scale_tab, idx, wtok, gidx, sidx, sg, su, a, cnt, xrow,
                                                              wptr, fault, picks, x, x_cols, xq, xqd);
  else
    route_scored_ink2_kernel<32><<<gx, kRouteThreads, 0, s>>>(logits, bias, n_tok, k, n_exp, route_scale, chunk, tab,
                                                              scale_tab, idx, wtok, gidx, sidx, sg, su, a, cnt, xrow,
                                                              wptr, fault, picks, x, x_cols, xq, xqd);
  return ok();
}

