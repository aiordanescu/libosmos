// q8.h's matvec and rounding behind include/osmos/gpu/q8.h (the driver: q8_experts.hip)
#include <cstdlib>

#include "q8_launch.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q8.h"
#include "osmos/model/qtype.h"
}

static_assert(LANE_Q8_VALUES == q8::kWave, "q8_round: a lane a value of a block");
static_assert(Q8_MAX_TOKENS == 16, "q8_group_tok instantiates up to 16 tokens");

namespace q8 {

// rows of x to int8 a block at a time: a wave a block (lane i its value i), the block's max magnitude by the wave's
// tree, each lane's code, four lanes' bytes a word; d the block's scale
__global__ __launch_bounds__(kWave* kWavesPerBlock) void round_kernel(const float* __restrict__ x, uint32_t rows,
                                                                       uint32_t cols, uint32_t xs,
                                                                       int8_t* __restrict__ q, float* __restrict__ d) {
  const uint32_t nblk = cols / LANE_Q8_VALUES;
  const uint64_t blk = (uint64_t) blockIdx.x * kWavesPerBlock + threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (blk >= (uint64_t) rows * nblk) return;  // the whole wave
  const uint32_t r = (uint32_t) (blk / nblk), s = (uint32_t) (blk % nblk);
  const float v = x[(uint64_t) r * xs + (uint64_t) s * LANE_Q8_VALUES + lane];
  float a = fabsf(v);
  for (int o = kWave / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, kWave));
  q[(uint64_t) r * cols + (uint64_t) s * LANE_Q8_VALUES + lane] = (int8_t) lane_q8_round(v, lane_q8_inv(a));
  if (lane == 0) d[(uint64_t) r * nblk + s] = lane_q8_scale(a);
}

// round only the active entry rows (xrow[m] .. xrow[m] + cnt[m] - 1) so split ready/cold launches never double-round
// or touch uninitialized cold rows
__global__ __launch_bounds__(kWave* kWavesPerBlock) void round_entries_kernel(const float* __restrict__ x,
                                                                               const int32_t* __restrict__ xrow,
                                                                               const int32_t* __restrict__ cnt,
                                                                               uint32_t cols, uint32_t xs,
                                                                               int8_t* __restrict__ q,
                                                                               float* __restrict__ d) {
  const uint32_t m = blockIdx.y;
  const int32_t c = cnt[m];
  if (c <= 0) return;
  const uint32_t nblk = cols / LANE_Q8_VALUES;
  const uint64_t blk = (uint64_t) blockIdx.x * kWavesPerBlock + threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (blk >= (uint64_t) (uint32_t) c * nblk) return;
  const uint32_t r = (uint32_t) xrow[m] + (uint32_t) (blk / nblk), s = (uint32_t) (blk % nblk);
  const float v = x[(uint64_t) r * xs + (uint64_t) s * LANE_Q8_VALUES + lane];
  float a = fabsf(v);
  for (int o = kWave / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, kWave));
  q[(uint64_t) r * cols + (uint64_t) s * LANE_Q8_VALUES + lane] = (int8_t) lane_q8_round(v, lane_q8_inv(a));
  if (lane == 0) d[(uint64_t) r * nblk + s] = lane_q8_scale(a);
}

}  // namespace q8

namespace {

template <quant::Type T, int NT, int L>
bool launch(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n, uint32_t rows, uint32_t cols,
            const int8_t* q, const float* d, float* y, uint32_t ys, int32_t lo, int32_t hi, hipStream_t s) {
  const uint32_t per_block = q8::kWavesPerBlock * (q8::kWave / L);
  q8::group_tok_kernel<T, NT, L><<<dim3((rows + per_block - 1) / per_block, n), q8::kWave * q8::kWavesPerBlock, 0,
                                   s>>>((const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, lo, hi);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT>
bool by_lanes(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n, uint32_t rows, uint32_t cols,
              const int8_t* q, const float* d, float* y, uint32_t ys, int32_t lo, int32_t hi, hipStream_t s) {
  if (LANE_Q8_LANES(cols) == 32) return launch<T, NT, 32>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, lo, hi, s);
  return launch<T, NT, 16>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, lo, hi, s);
}

// at most max_cnt rows a matrix: one launch at max_cnt (every matrix's rows 1 .. max_cnt), or exact - a table in any
// order, counts 0 among them: the count-1 matrices a launch at 1 (a decode's or a verify's: nearly all), then the
// rest a launch at max_cnt (an expert two tokens picked, three) - not a launch a count, each a grid of every matrix
// that the others' leave empty (Mini's 7-token verify: 10% of its experts' time). by_count (exact, the table by count
// the most first, its counts' sum at most n: route_tok's): a launch a range of counts at the range's most - 1, 2,
// 3 .. 4, 5 .. max_cnt - each over the first n / (its least) matrices alone (a count past lo among them: the picks are
// n at most). a shared expert summed at its count's width, not max_cnt's (real verifies share: Hy4's 6-token ones 57%
// of their picks in shared experts). a token's sums its own at any width: the same bits either way
template <quant::Type T>
constexpr bool kIqMulti = T == quant::kIQ1_M || T == quant::kIQ2_XXS || T == quant::kIQ2_XS;

// L=16 single-launch multi-count down + fused gate+up+LDS-round (MiniCPM5 Q8_0; Qwen4 / Qwen3.8 Q4_K, IQ3_S, IQ3_XXS,
// IQ2_S, IQ2_XXS, IQ2_XS, IQ1_M): collapses up to 11 per-layer launches and skips the e->h DRAM round-trip, 0-ULP exact
template <quant::Type T>
constexpr bool kFused16 = T == quant::kQ8_0 || T == quant::kQ4_K || T == quant::kIQ3_S || T == quant::kIQ3_XXS ||
                          T == quant::kIQ2_S || T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ1_M;

template <quant::Type T>
bool by_tokens(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n, uint32_t max_cnt,
               uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys, bool exact,
               bool by_count, uint32_t max_entries, hipStream_t s) {
  if (cols % quant::Block<T>::values) return false;  // whole blocks of the type (Qwen's down: 640 of IQ4_NL)
  if constexpr (kFused16<T>) {
    if (exact && LANE_Q8_LANES(cols) == 16) {
      const uint32_t cap = by_count && max_entries && max_entries < n ? max_entries : n;
      if (max_cnt == 1) return launch<T, 1, 16>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, 0, 1, s);
      const uint32_t per_block = q8::kWavesPerBlock * 2u;
      const dim3 grid((rows + per_block - 1) / per_block, cap);
      const int32_t hi = (int32_t) max_cnt;
      constexpr int w8 = T == quant::kQ8_0 ? 16 : 12;
      constexpr int w16 = T == quant::kQ8_0 ? 12 : 8;
      if (max_cnt <= 4)
        q8::group_tok_multi_16_kernel<T, 4, 16><<<grid, q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      else if (max_cnt <= 8)
        q8::group_tok_multi_16_kernel<T, 8, w8><<<grid, q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      else
        q8::group_tok_multi_16_kernel<T, 16, w16><<<grid, q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      return hipGetLastError() == hipSuccess;
    }
  }
  bool ok = true;
  if (exact && by_count) {
    const uint32_t cap = max_entries && max_entries < n ? max_entries : n;
    const auto lim = [&](uint32_t lo) {
      const uint32_t m = n / lo;
      return m < cap ? m : cap;
    };
    ok = by_lanes<T, 1>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, 0, 1, s);
    if (max_cnt >= 2 && n >= 2) ok = ok && by_lanes<T, 2>(w, cnt, xrow, xin, lim(2), rows, cols, q, d, y, ys, 1, 2, s);
    if (max_cnt >= 3 && n >= 3) {
      const uint32_t m = lim(3);
      ok = ok && (max_cnt == 3 ? by_lanes<T, 3>(w, cnt, xrow, xin, m, rows, cols, q, d, y, ys, 2, 3, s)
                               : by_lanes<T, 4>(w, cnt, xrow, xin, m, rows, cols, q, d, y, ys, 2, 4, s));
    }
    if (max_cnt >= 5 && n >= 5) {
      const uint32_t m = lim(5);
      const uint32_t top5 = max_cnt < 8 ? max_cnt : 8;
      switch (top5) {
#define TOK(nt) \
  case nt: ok = ok && by_lanes<T, nt>(w, cnt, xrow, xin, m, rows, cols, q, d, y, ys, 4, nt, s); break;
        TOK(5) TOK(6) TOK(7) TOK(8)
#undef TOK
        default: return false;
      }
    }
    if (max_cnt >= 9 && n >= 9) ok = ok && by_lanes<T, 12>(w, cnt, xrow, xin, lim(9), rows, cols, q, d, y, ys, 8, 12, s);
    if (max_cnt >= 13 && n >= 13) ok = ok && by_lanes<T, 16>(w, cnt, xrow, xin, lim(13), rows, cols, q, d, y, ys, 12, 16, s);
    return ok;
  }
  if (exact) {
    ok = by_lanes<T, 1>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, 0, 1, s);
    if (max_cnt >= 2) {
      const uint32_t top2 = max_cnt < 8 ? max_cnt : 8;
      switch (top2) {
#define TOK(nt) \
  case nt: ok = ok && by_lanes<T, nt>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, 1, nt, s); break;
        TOK(2) TOK(3) TOK(4) TOK(5) TOK(6) TOK(7) TOK(8)
#undef TOK
        default: return false;
      }
    }
    if (max_cnt >= 9) ok = ok && by_lanes<T, 12>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, 8, 12, s);
    if (max_cnt >= 13) ok = ok && by_lanes<T, 16>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, 12, 16, s);
    return ok;
  }
  switch (max_cnt) {
#define TOK(nt) \
  case nt: return by_lanes<T, nt>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, 0, q8::kSelAllHi, s);
    TOK(1) TOK(2) TOK(3) TOK(4) TOK(5) TOK(6) TOK(7) TOK(8)
#undef TOK
    case 9:
    case 10:
    case 11:
    case 12: return by_lanes<T, 12>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, 0, q8::kSelAllHi, s);
    case 13:
    case 14:
    case 15:
    case 16: return by_lanes<T, 16>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, 0, q8::kSelAllHi, s);
    default: return false;
  }
}

template <quant::Type T, int NT, int L, int ACT>
bool launch_gate_up(const q8::GateUp& g, int32_t lo, int32_t hi, hipStream_t s) {
  const uint32_t per_block = q8::kWavesPerBlock * (q8::kWave / L);
  q8::gate_up_kernel<T, NT, L, ACT><<<dim3((g.rows + per_block - 1) / per_block, g.n),
                                      q8::kWave * q8::kWavesPerBlock, 0, s>>>(
      (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
      g.args, g.h, g.hs, lo, hi);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT>
bool gate_up_lanes(const q8::GateUp& g, int32_t lo, int32_t hi, hipStream_t s) {
  if (g.act == q8::kActInk2)
    return LANE_Q8_LANES(g.cols) == 32 ? launch_gate_up<T, NT, 32, q8::kActInk2>(g, lo, hi, s)
                                       : launch_gate_up<T, NT, 16, q8::kActInk2>(g, lo, hi, s);
  return LANE_Q8_LANES(g.cols) == 32 ? launch_gate_up<T, NT, 32, q8::kActLane>(g, lo, hi, s)
                                     : launch_gate_up<T, NT, 16, q8::kActLane>(g, lo, hi, s);
}

template <quant::Type T, int ACT>
bool launch_gate_up_fused_16(const q8::GateUp& g, uint32_t max_cnt, uint32_t cap, int32_t hi, hipStream_t s) {
  const dim3 grid(g.rows / LANE_Q8_VALUES, cap);
  constexpr uint32_t threads = q8::kWave * q8::kFusedWaves;
  constexpr int w4 = T == quant::kQ8_0 ? 16 : (q8::kQuarters<T> ? 8 : 12);
  constexpr int w8 = q8::kQuarters<T> ? 8 : 12;
  constexpr int w16 = q8::kQuarters<T> ? 6 : 8;
  if (max_cnt == 1) {
    q8::gate_up_fused_16_kernel<T, 1, ACT, 0, 16><<<grid, threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.args, g.h, g.hs, g.hq, g.hqd, 0, hi);
  } else if (max_cnt <= 4) {
    q8::gate_up_multi_16_kernel<T, 4, ACT, w4><<<grid, threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.args, g.h, g.hs, g.hq, g.hqd, 0, hi);
  } else if (max_cnt <= 8) {
    q8::gate_up_multi_16_kernel<T, 8, ACT, w8><<<grid, threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.args, g.h, g.hs, g.hq, g.hqd, 0, hi);
  } else {
    q8::gate_up_multi_16_kernel<T, 16, ACT, w16><<<grid, threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.args, g.h, g.hs, g.hq, g.hqd, 0, hi);
  }
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int ACT>
bool launch_gate_up_fused_32(const q8::GateUp& g, uint32_t max_cnt, bool exact, uint32_t cap, hipStream_t s) {
  const dim3 grid(g.rows / LANE_Q8_VALUES, cap);
  constexpr uint32_t threads = q8::kWave * q8::kFusedWaves;
  const int32_t hi = exact ? (int32_t) max_cnt : q8::kSelAllHi;
  if (max_cnt == 1) {
    q8::gate_up_fused_32_kernel<T, 1, ACT><<<grid, threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.args, g.h, g.hs, g.hq, g.hqd, 0, hi);
  } else {
    q8::gate_up_multi2_32_kernel<T, ACT><<<grid, threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.args, g.h, g.hs, g.hq, g.hqd, 0, hi);
  }
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T>
bool gate_up_tokens(const q8::GateUp& g, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries,
                    hipStream_t s) {
  if (g.cols % quant::Block<T>::values) return false;
  if constexpr (kFused16<T>) {
    if (g.hq && g.hqd && LANE_Q8_LANES(g.cols) == 16 && !(g.rows % LANE_Q8_VALUES) &&
        (T == quant::kQ8_0 || g.act == q8::kActLane)) {
      const uint32_t cap = exact && by_count && max_entries && max_entries < g.n ? max_entries : g.n;
      const int32_t hi = exact ? (int32_t) max_cnt : q8::kSelAllHi;
      if constexpr (T == quant::kQ8_0)
        return g.act == q8::kActInk2 ? launch_gate_up_fused_16<T, q8::kActInk2>(g, max_cnt, cap, hi, s)
                                     : launch_gate_up_fused_16<T, q8::kActLane>(g, max_cnt, cap, hi, s);
      else
        return launch_gate_up_fused_16<T, q8::kActLane>(g, max_cnt, cap, hi, s);
    }
  }
  if constexpr (kIqMulti<T>) {
    if (g.hq && g.hqd && max_cnt <= 2 && LANE_Q8_LANES(g.cols) == 32 && !(g.rows % LANE_Q8_VALUES) &&
        g.act == q8::kActLane) {
      const uint32_t cap = exact && by_count && max_entries && max_entries < g.n ? max_entries : g.n;
      return launch_gate_up_fused_32<T, q8::kActLane>(g, max_cnt, exact, cap, s);
    }
  }
  if (!g.h) return false;
  bool ok = true;
  if (exact && by_count) {  // (by_tokens' ranges)
    const uint32_t cap = max_entries && max_entries < g.n ? max_entries : g.n;
    const auto lim = [&](uint32_t lo) {
      const uint32_t m = g.n / lo;
      return m < cap ? m : cap;
    };
    q8::GateUp r = g;
    r.n = cap;
    ok = gate_up_lanes<T, 1>(r, 0, 1, s);
    if (max_cnt >= 2 && g.n >= 2) {
      r.n = lim(2);
      ok = ok && gate_up_lanes<T, 2>(r, 1, 2, s);
    }
    if (max_cnt >= 3 && g.n >= 3) {
      r.n = lim(3);
      ok = ok && (max_cnt == 3 ? gate_up_lanes<T, 3>(r, 2, 3, s) : gate_up_lanes<T, 4>(r, 2, 4, s));
    }
    if (max_cnt >= 5 && g.n >= 5) {
      r.n = lim(5);
      const uint32_t top5 = max_cnt < 8 ? max_cnt : 8;
      switch (top5) {
#define TOK(nt) \
  case nt: ok = ok && gate_up_lanes<T, nt>(r, 4, nt, s); break;
        TOK(5) TOK(6) TOK(7) TOK(8)
#undef TOK
        default: return false;
      }
    }
    if (max_cnt >= 9 && g.n >= 9) {
      r.n = lim(9);
      ok = ok && gate_up_lanes<T, 12>(r, 8, 12, s);
    }
    if (max_cnt >= 13 && g.n >= 13) {
      r.n = lim(13);
      ok = ok && gate_up_lanes<T, 16>(r, 12, 16, s);
    }
    return ok;
  }
  if (exact) {
    ok = gate_up_lanes<T, 1>(g, 0, 1, s);
    if (max_cnt >= 2) {
      const uint32_t top2 = max_cnt < 8 ? max_cnt : 8;
      switch (top2) {
#define TOK(nt) \
  case nt: ok = ok && gate_up_lanes<T, nt>(g, 1, nt, s); break;
        TOK(2) TOK(3) TOK(4) TOK(5) TOK(6) TOK(7) TOK(8)
#undef TOK
        default: return false;
      }
    }
    if (max_cnt >= 9) ok = ok && gate_up_lanes<T, 12>(g, 8, 12, s);
    if (max_cnt >= 13) ok = ok && gate_up_lanes<T, 16>(g, 12, 16, s);
    return ok;
  }
  switch (max_cnt) {
#define TOK(nt) \
  case nt: return gate_up_lanes<T, nt>(g, 0, q8::kSelAllHi, s);
    TOK(1) TOK(2) TOK(3) TOK(4) TOK(5) TOK(6) TOK(7) TOK(8)
#undef TOK
    case 9:
    case 10:
    case 11:
    case 12: return gate_up_lanes<T, 12>(g, 0, q8::kSelAllHi, s);
    case 13:
    case 14:
    case 15:
    case 16: return gate_up_lanes<T, 16>(g, 0, q8::kSelAllHi, s);
    default: return false;
  }
}

}  // namespace

bool q8::group(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin,
               uint32_t n, uint32_t max_cnt, uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y,
               uint32_t ys, bool exact, bool by_count, uint32_t max_entries, hipStream_t s) {
  if (!n || n > MV_MAX_GROUP || !rows || !max_cnt || max_cnt > Q8_MAX_TOKENS || !cols || cols % LANE_Q8_VALUES)
    return false;
  switch (type) {
#define CASE(t)                                                                                                  \
  case quant::t:                                                                                                 \
    return by_tokens<quant::t>(w, cnt, xrow, xin, n, max_cnt, rows, cols, q, d, y, ys, exact, by_count,          \
                               max_entries, s);
    Q8_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

bool q8::gate_up(uint32_t type, const GateUp& g, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries,
                 hipStream_t s) {
  const bool l16_fused = q8_experts_round_fused(type, type, g.cols, g.rows) &&
                         (type == quant::kQ8_0 || g.act == kActLane);
  const bool iq_fused = max_cnt <= 2 &&
                        (type == quant::kIQ1_M || type == quant::kIQ2_XXS || type == quant::kIQ2_XS) &&
                        LANE_Q8_LANES(g.cols) == 32 && g.act == kActLane;
  const bool fused_round = g.hq && g.hqd && !(g.rows % LANE_Q8_VALUES) && (l16_fused || iq_fused);
  if (!g.n || g.n > MV_MAX_GROUP || !g.rows || !max_cnt || max_cnt > Q8_MAX_TOKENS || !g.cols ||
      g.cols % LANE_Q8_VALUES || (!g.h && !fused_round) || (g.h && g.hs < g.rows) ||
      (g.act == kActInk2 && (!g.args.sg || !g.args.su)))
    return false;
  switch (type) {
#define CASE(t) \
  case quant::t: return gate_up_tokens<quant::t>(g, max_cnt, exact, by_count, max_entries, s);
    Q8_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

bool q8::round_entries(const float* x, const int32_t* xrow, const int32_t* cnt, uint32_t n_ent, uint32_t max_cnt,
                       uint32_t cols, uint32_t xs, int8_t* q, float* d, hipStream_t s) {
  if (!n_ent || !max_cnt || !cols || cols % LANE_Q8_VALUES || xs < cols) return false;
  const uint64_t blocks = (uint64_t) max_cnt * (cols / LANE_Q8_VALUES);
  const uint64_t gx = (blocks + q8::kWavesPerBlock - 1) / q8::kWavesPerBlock;
  if (gx > 0xffffffffu) return false;
  q8::round_entries_kernel<<<dim3((uint32_t) gx, n_ent),
                             q8::kWave * q8::kWavesPerBlock, 0, s>>>(x, xrow, cnt, cols, xs, q, d);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool q8_round(const float* x, uint32_t rows, uint32_t cols, uint32_t xs, int8_t* q, float* d,
                         void* stream) {
  if (!rows || !cols || cols % LANE_Q8_VALUES || xs < cols) return false;
  const uint64_t blocks = (uint64_t) rows * (cols / LANE_Q8_VALUES);
  const uint64_t gx = (blocks + q8::kWavesPerBlock - 1) / q8::kWavesPerBlock;
  if (gx > 0xffffffffu) return false;
  q8::round_kernel<<<(unsigned) gx,
                     q8::kWave * q8::kWavesPerBlock, 0, (hipStream_t) stream>>>(x, rows, cols, xs, q, d);
  return hipGetLastError() == hipSuccess;
}

// the table's QTYPE_Q8 rows (qtype.h) - test_qtype_gpu holds them to Q8_TYPES' kernels
#define Q8_ROW(name, id, values, bytes, paths) || (type == (id) && ((paths) & QTYPE_Q8))
extern "C" bool q8_takes(uint32_t type) { return false QTYPES(Q8_ROW); }
#undef Q8_ROW

extern "C" bool q8_enabled(void) {
  const char* v = getenv("OSMOS_Q8");
  return !v || atoi(v) != 0;
}

extern "C" bool q8_group_tok(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow,
                             const int32_t* xin, uint32_t n, uint32_t max_cnt, uint32_t rows, uint32_t cols,
                             const int8_t* q, const float* d, float* y, uint32_t ys, void* stream) {
  return q8::group(type, w, cnt, xrow, xin, n, max_cnt, rows, cols, q, d, y, ys, false, false, 0,
                   (hipStream_t) stream);
}

extern "C" bool q8_gate_up(uint32_t type, const void* const* wg, const void* const* wu, const int32_t* cnt,
                           const int32_t* xrow, const int32_t* xin, const int32_t* win, uint32_t n,
                           uint32_t max_cnt, uint32_t rows, uint32_t cols,
                           const int8_t* q, const float* d, const float* scale, float lim, float* h, uint32_t hs,
                           void* stream) {
  const q8::GateUp g = {wg, wu, cnt, xrow, xin, n, rows, cols, q, d, q8::kActLane,
                        {scale, win, lim, nullptr, nullptr, 0.0f, 0.0f}, h, hs, nullptr, nullptr};
  return q8::gate_up(type, g, max_cnt, false, false, 0, (hipStream_t) stream);
}
