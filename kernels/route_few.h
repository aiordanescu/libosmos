// a few tokens' scored router and route_tok tables (include/osmos/gpu/route.h) by one block of 256 threads, for a grid
// it shares with other work: at most kFewTokens tokens, one wave each, and an expert's rows whole in one entry (chunk
// >= the tokens). a thread a pick, its place found by counting the others: route.hip's tables, value for value
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#include "lane.h"
#include "q8_round.h"
#include "router.h"

namespace route_few {

constexpr uint32_t kThreads = 256, kFewTokens = kThreads / 32u;
constexpr int kLaneExperts = 16;  // 512 experts over a wave
constexpr uint32_t kMaxExperts = 32u * kLaneExperts, kMaxPicks = kFewTokens * OPS_MAX_TOPK;
static_assert(kMaxPicks <= kThreads, "a thread a pick");

struct Job {
  const float *logits, *bias;
  const void* const* tab;
  int32_t *gidx, *sidx, *cnt, *xrow, *fault;
  float* wsel;
  const void** wptr;
  uint32_t* picks;
  const float* x;  // n x x_cols, rounded to xq / xqd (round_block)
  int8_t* xq;
  float* xqd;
  uint32_t n, k, n_exp, x_cols;
  float scale;
};

struct Lds {
  int32_t idx[kMaxPicks], own[kMaxPicks], bad;
  float w[kMaxPicks];
};

template <int Score>
__device__ inline __attribute__((always_inline)) void block(const Job& j, Lds& s) {
  const uint32_t m = threadIdx.x, wave = m >> 5, nk = j.n * j.k, k = j.k;
  if (wave < j.n)
    router::token_wave<Score, kLaneExperts>(j.logits, j.bias, j.n_exp, k, j.scale, wave, nullptr, nullptr, s.idx, s.w);
  if (m == 0) s.bad = 0;
  __syncthreads();
  int32_t e = -1;
  if (m < nk) {
    e = s.idx[m];
    bool b = e < 0 || (uint32_t) e >= j.n_exp || !j.tab[e] || !j.tab[(uint64_t) j.n_exp + e] ||
             !j.tab[(uint64_t) 2 * j.n_exp + e];
    for (uint32_t q = m - m % k; !b && q < m; q++) b = s.idx[q] == e;
    if (b) s.bad = 1;
  }
  __syncthreads();
  if (s.bad) {
    if (m < nk) j.cnt[m] = 0, j.gidx[m] = 0, j.sidx[m] = 0, j.xrow[m] = 0, j.wsel[m] = 0.0f;
    if (m == 0) *j.fault = 1;
    return;
  }
  // the pick's row: the picks of lower experts, then its expert's of earlier tokens. an expert's first pick owns it
  uint32_t start = 0, before = 0, of_e = 0;
  if (m < nk) {
    for (uint32_t q = 0; q < nk; q++) start += s.idx[q] < e, of_e += s.idx[q] == e, before += s.idx[q] == e && q < m;
    const uint32_t r = start + before;
    j.gidx[r] = (int32_t) (m / k), j.sidx[m] = (int32_t) r, j.wsel[r] = s.w[m];
    s.own[m] = before ? 0 : (int32_t) of_e;
  }
  __syncthreads();
  if (m >= nk) return;
  // the entries by rows, the most first, experts ascending within one; count 0 past them
  const int32_t c = s.own[m];
  uint32_t entries = 0, i = 0;
  for (uint32_t q = 0; q < nk; q++) entries += s.own[q] > 0, i += s.own[q] > c || (s.own[q] == c && s.idx[q] < e);
  if (c) {
    j.cnt[i] = c, j.xrow[i] = (int32_t) start;
    for (uint32_t q = 0; q < 3; q++) j.wptr[(uint64_t) q * nk + i] = j.tab[(uint64_t) q * j.n_exp + (uint32_t) e];
    if (j.picks) j.picks[e] += (uint32_t) c;
  }
  if (m >= entries) j.cnt[m] = 0;
}

// block `at` of the rounding of x: a wave 32 values (q8_round's)
__device__ inline __attribute__((always_inline)) void round_block(const Job& j, uint32_t at) {
  const uint32_t of_row = j.x_cols / LANE_Q8_VALUES, b = at * (kThreads / 32u) + (threadIdx.x >> 5);
  if (b >= j.n * of_row) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t v = (uint64_t) b * LANE_Q8_VALUES;
  q8r::wave_round(j.x[v + lane], (int) lane, j.xq + v, j.xqd + b);
}
inline uint32_t round_blocks(const Job& j) { return (j.n * (j.x_cols / LANE_Q8_VALUES) + kFewTokens - 1u) / kFewTokens; }

}  // namespace route_few
