// q8.h's matvec and rounding behind include/osmos/gpu/q8.h (the driver: q8_experts.hip)
#include <cmath>
#include <cstdlib>

#include "launch.h"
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
  round_wave(v, lane, q + (uint64_t) r * cols + (uint64_t) s * LANE_Q8_VALUES, d + (uint64_t) r * nblk + s);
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
  round_wave(v, lane, q + (uint64_t) r * cols + (uint64_t) s * LANE_Q8_VALUES, d + (uint64_t) r * nblk + s);
}

}  // namespace q8

namespace {

template <quant::Type T, int NT, int L>
bool launch(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
            uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys, int32_t lo,
            int32_t hi, hipStream_t s) {
  const uint32_t per_block = q8::kWavesPerBlock * (q8::kWave / L);
  q8::group_tok_kernel<T, NT, L><<<dim3((rows + per_block - 1) / per_block, n), q8::kWave * q8::kWavesPerBlock, 0,
                                   s>>>((const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, lo, hi);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT>
bool by_lanes(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
              uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys, int32_t lo,
              int32_t hi, hipStream_t s) {
  if (LANE_Q8_LANES(cols) == 32) return launch<T, NT, 32>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, lo, hi, s);
  return launch<T, NT, 16>(w, cnt, xrow, xin, n, rows, cols, q, d, y, ys, lo, hi, s);
}

inline uint32_t bucket_nt(uint32_t c) {
  return c <= 2 ? c : (c <= 4 ? 4u : (c <= 8 ? 8u : (c <= 12 ? 12u : 16u)));
}

// Shared count-bucket range dispatcher for both group_tok and gate_up: emits (cap, nt, lo, hi) launches
// with NT in {1, 2, 4, 8, 12, 16} (0-ULP invariant via in_rows<NT> clamping)
template <typename Emit>
bool dispatch_ranges(uint32_t n, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries, Emit&& emit) {
  if (!max_cnt || max_cnt > Q8_MAX_TOKENS) return false;
  if (exact && by_count) {
    const uint32_t cap = max_entries && max_entries < n ? max_entries : n;
    const auto lim = [&](uint32_t lo) {
      const uint32_t m = n / lo;
      return m < cap ? m : cap;
    };
    if (!emit(cap, 1u, 0, 1)) return false;
    if (max_cnt >= 2 && n >= 2 && !emit(lim(2), 2u, 1, 2)) return false;
    if (max_cnt >= 3 && n >= 3 && !emit(lim(3), 4u, 2, 4)) return false;
    if (max_cnt >= 5 && n >= 5 && !emit(lim(5), 8u, 4, 8)) return false;
    if (max_cnt >= 9 && n >= 9 && !emit(lim(9), 12u, 8, 12)) return false;
    if (max_cnt >= 13 && n >= 13 && !emit(lim(13), 16u, 12, 16)) return false;
    return true;
  }
  if (exact) {
    if (!emit(n, 1u, 0, 1)) return false;
    if (max_cnt >= 2) {
      const uint32_t nt = bucket_nt(max_cnt < 8 ? max_cnt : 8u);
      if (!emit(n, nt, 1, (int32_t) (max_cnt < 8 ? max_cnt : 8u))) return false;
    }
    if (max_cnt >= 9 && !emit(n, 12u, 8, 12)) return false;
    if (max_cnt >= 13 && !emit(n, 16u, 12, 16)) return false;
    return true;
  }
  return emit(n, bucket_nt(max_cnt), 0, q8::kSelAllHi);
}

template <quant::Type T>
bool by_tokens(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
               uint32_t max_cnt, uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y, uint32_t ys,
               bool exact, bool by_count, uint32_t max_entries, hipStream_t s) {
  if (cols % quant::Block<T>::values) return false;
  if constexpr (q8::kFused16<T>) {
    if (exact && LANE_Q8_LANES(cols) == 16) {
      const uint32_t cap = by_count && max_entries && max_entries < n ? max_entries : n;
      if (max_cnt == 1) return launch<T, 1, 16>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, 0, 1, s);
      const uint32_t per_block = q8::kWavesPerBlock * 2u;
      const int32_t hi = (int32_t) max_cnt;
      constexpr int w8 = T == quant::kQ8_0 ? 16 : 12;
      constexpr int w16 = T == quant::kQ8_0 ? 12 : (T == quant::kIQ1_M ? 6 : 8);
      const auto gx = (rows + per_block - 1) / per_block;
      const auto lim = [&](uint32_t lo) {
        const uint32_t m = n / lo;
        return m < cap ? m : cap;
      };
      if (max_cnt <= 4) {
        q8::group_tok_multi_16_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else if (by_count && w16 < 12) {
        q8::group_tok_multi_16_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, 4);
        if (hipGetLastError() != hipSuccess) return false;
        if (n >= 5) {
          q8::group_tok_multi_16_kernel<T, 8, w8><<<dim3(gx, lim(5)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 4, hi < 8 ? hi : 8);
          if (hipGetLastError() != hipSuccess) return false;
        }
        if (max_cnt > 8 && n >= 9)
          q8::group_tok_multi_16_kernel<T, 16, w16><<<dim3(gx, lim(9)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 8, hi);
      } else if (max_cnt <= 8) {
        q8::group_tok_multi_16_kernel<T, 8, w8><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else {
        q8::group_tok_multi_16_kernel<T, 16, w16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      }
      return hipGetLastError() == hipSuccess;
    }
  }
  if constexpr (q8::kFused32<T>) {
    if (exact && LANE_Q8_LANES(cols) == 32) {
      const uint32_t cap = by_count && max_entries && max_entries < n ? max_entries : n;
      if (max_cnt == 1) return launch<T, 1, 32>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, 0, 1, s);
      const uint32_t per_block = q8::kWavesPerBlock;
      const int32_t hi = (int32_t) max_cnt;
      constexpr int w8 = T == quant::kQ8_0 ? 16 : 12;
      constexpr int w16 = T == quant::kQ8_0 ? 12 : (T == quant::kIQ1_M ? 6 : 8);
      const auto gx = (rows + per_block - 1) / per_block;
      const auto lim = [&](uint32_t lo) {
        const uint32_t m = n / lo;
        return m < cap ? m : cap;
      };
      if (max_cnt <= 4) {
        q8::group_tok_multi_32_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else if (by_count && w16 < 12) {
        q8::group_tok_multi_32_kernel<T, 4, 16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, 4);
        if (hipGetLastError() != hipSuccess) return false;
        if (n >= 5) {
          q8::group_tok_multi_32_kernel<T, 8, w8><<<dim3(gx, lim(5)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 4, hi < 8 ? hi : 8);
          if (hipGetLastError() != hipSuccess) return false;
        }
        if (max_cnt > 8 && n >= 9)
          q8::group_tok_multi_32_kernel<T, 16, w16><<<dim3(gx, lim(9)), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
              (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 8, hi);
      } else if (max_cnt <= 8) {
        q8::group_tok_multi_32_kernel<T, 8, w8><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      } else {
        q8::group_tok_multi_32_kernel<T, 16, w16><<<dim3(gx, cap), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
            (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, y, ys, 0, hi);
      }
      return hipGetLastError() == hipSuccess;
    }
  }
  return dispatch_ranges(n, max_cnt, exact, by_count, max_entries,
                         [&](uint32_t cap, uint32_t nt, int32_t lo, int32_t hi) {
                           switch (nt) {
#define TOK(k) \
  case k: return by_lanes<T, k>(w, cnt, xrow, xin, cap, rows, cols, q, d, y, ys, lo, hi, s);
                             TOK(1) TOK(2) TOK(4) TOK(8) TOK(12) TOK(16)
#undef TOK
                             default: return false;
                           }
                         });
}

template <quant::Type T, int NT, int L>
bool launch_gate_up(const q8::GateUp& g, int32_t lo, int32_t hi, hipStream_t s) {
  const uint32_t per_block = q8::kWavesPerBlock * (q8::kWave / L);
  q8::gate_up_kernel<T, NT, L><<<dim3((g.rows + per_block - 1) / per_block, g.n),
                                 q8::kWave * q8::kWavesPerBlock, 0, s>>>(
      (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
      g.act, g.args, g.h, g.hs, lo, hi);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT>
bool gate_up_lanes(const q8::GateUp& g, int32_t lo, int32_t hi, hipStream_t s) {
  return LANE_Q8_LANES(g.cols) == 32 ? launch_gate_up<T, NT, 32>(g, lo, hi, s)
                                     : launch_gate_up<T, NT, 16>(g, lo, hi, s);
}

template <quant::Type T>
bool launch_gate_up_fused_16(const q8::GateUp& g, uint32_t max_cnt, uint32_t cap, int32_t hi, bool split,
                             hipStream_t s) {
  const uint32_t gx = g.rows / LANE_Q8_VALUES;
  constexpr uint32_t threads = q8::kWave * q8::kFusedWaves;
  constexpr uint32_t threads4 = q8::kWave * q8::kMultiFusedWaves<4>;
  constexpr uint32_t threads8 = q8::kWave * q8::kMultiFusedWaves<8>;
  constexpr uint32_t threads16 = q8::kWave * q8::kMultiFusedWaves<16>;
  constexpr int w4 = T == quant::kQ8_0 ? 16 : (T == quant::kQ4_K ? 12 : (q8::kQuarters<T> ? 8 : 12));
  constexpr int w8 = q8::kQuarters<T> ? 8 : 12;
  constexpr int w16 = q8::kQuarters<T> ? 6 : 8;
  const auto lim = [&](uint32_t lo) {
    const uint32_t m = g.n / lo;
    return m < cap ? m : cap;
  };
  if (max_cnt == 1) {
    q8::gate_up_fused_16_kernel<T><<<dim3(gx, cap), threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (split && (max_cnt > 4 || q8::kQuarters<T>)) {
    if constexpr (q8::kQuarters<T>) {
      q8::gate_up_fused_16_kernel<T><<<dim3(gx, cap), threads, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 1);
      if (hipGetLastError() != hipSuccess) return false;
      if (g.n >= 2) {
        q8::gate_up_multi_16_kernel<T, 4, w4, 2><<<dim3(gx, lim(2)), threads4, 0, s>>>(
            (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
            g.act, g.args, g.hq, g.hqd, 1, hi < 4 ? hi : 4);
        if (hipGetLastError() != hipSuccess) return false;
      }
    } else {
      q8::gate_up_multi_16_kernel<T, 4, w4, 1><<<dim3(gx, cap), threads4, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 4);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 4 && g.n >= 5) {
      q8::gate_up_multi_16_kernel<T, 8, w8, 5><<<dim3(gx, lim(5)), threads8, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 4, hi < 8 ? hi : 8);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 8 && g.n >= 9)
      q8::gate_up_multi_16_kernel<T, 16, w16, 9><<<dim3(gx, lim(9)), threads16, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 8, hi);
  } else if (max_cnt <= 4) {
    q8::gate_up_multi_16_kernel<T, 4, w4><<<dim3(gx, cap), threads4, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (max_cnt <= 8) {
    q8::gate_up_multi_16_kernel<T, 8, w8><<<dim3(gx, cap), threads8, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else {
    q8::gate_up_multi_16_kernel<T, 16, w16><<<dim3(gx, cap), threads16, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  }
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T>
bool launch_gate_up_fused_32(const q8::GateUp& g, uint32_t max_cnt, uint32_t cap, int32_t hi, bool split,
                             hipStream_t s) {
  const uint32_t gx = g.rows / LANE_Q8_VALUES;
  constexpr uint32_t threads = q8::kWave * q8::kFusedWaves;
  constexpr uint32_t threads4 = q8::kWave * q8::kMultiFusedWaves<4>;
  constexpr uint32_t threads8 = q8::kWave * q8::kMultiFusedWaves<8>;
  constexpr uint32_t threads16 = q8::kWave * q8::kMultiFusedWaves<16>;
  constexpr int w4 = T == quant::kQ8_0 ? 16 : (q8::kQuarters<T> ? 8 : 12);
  constexpr int w8 = q8::kQuarters<T> ? 6 : 12;
  constexpr int w16 = q8::kQuarters<T> ? 6 : 8;
  const auto lim = [&](uint32_t lo) {
    const uint32_t m = g.n / lo;
    return m < cap ? m : cap;
  };
  if (max_cnt == 1) {
    q8::gate_up_fused_32_kernel<T><<<dim3(gx, cap), threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (max_cnt == 2) {
    q8::gate_up_multi2_32_kernel<T><<<dim3(gx, cap), threads, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (split) {
    // Keep cm == 1 (and cm <= 2 for !kQuarters) on the 95-VGPR 16-wave kernels (the vast majority of decode/verify
    // experts on large-E MoE packs like DS4 E=252/384), dispatching heavier multi_32_kernel only onto narrow lim() grids.
    if constexpr (q8::kQuarters<T>) {
      q8::gate_up_fused_32_kernel<T><<<dim3(gx, cap), threads, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 1);
      if (hipGetLastError() != hipSuccess) return false;
      if (g.n >= 2) {
        q8::gate_up_multi2_32_kernel<T><<<dim3(gx, lim(2)), threads, 0, s>>>(
            (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
            g.act, g.args, g.hq, g.hqd, 1, 2);
        if (hipGetLastError() != hipSuccess) return false;
      }
    } else {
      q8::gate_up_multi2_32_kernel<T><<<dim3(gx, cap), threads, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 0, 2);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (g.n >= 3) {
      q8::gate_up_multi_32_kernel<T, 4, w4><<<dim3(gx, lim(3)), threads4, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 2, hi < 4 ? hi : 4);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 4 && g.n >= 5) {
      q8::gate_up_multi_32_kernel<T, 8, w8><<<dim3(gx, lim(5)), threads8, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 4, hi < 8 ? hi : 8);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 8 && g.n >= 9)
      q8::gate_up_multi_32_kernel<T, 16, w16><<<dim3(gx, lim(9)), threads16, 0, s>>>(
          (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
          g.act, g.args, g.hq, g.hqd, 8, hi);
  } else if (max_cnt <= 4) {
    q8::gate_up_multi_32_kernel<T, 4, w4><<<dim3(gx, cap), threads4, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else if (max_cnt <= 8) {
    q8::gate_up_multi_32_kernel<T, 8, w8><<<dim3(gx, cap), threads8, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  } else {
    q8::gate_up_multi_32_kernel<T, 16, w16><<<dim3(gx, cap), threads16, 0, s>>>(
        (const uint8_t* const*) g.wg, (const uint8_t* const*) g.wu, g.cnt, g.xrow, g.xin, g.rows, g.cols, g.q, g.d,
        g.act, g.args, g.hq, g.hqd, 0, hi);
  }
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T>
bool gate_up_tokens(const q8::GateUp& g, uint32_t max_cnt, bool exact, bool by_count, uint32_t max_entries,
                    hipStream_t s) {
  if (g.cols % quant::Block<T>::values) return false;
  if constexpr (q8::kFused16<T>) {
    if (g.hq && g.hqd && LANE_Q8_LANES(g.cols) == 16 && !(g.rows % LANE_Q8_VALUES) &&
        (g.act == q8::kActLane || g.act == q8::kActInk2)) {
      const uint32_t cap = exact && by_count && max_entries && max_entries < g.n ? max_entries : g.n;
      return launch_gate_up_fused_16<T>(g, max_cnt, cap, (int32_t) max_cnt, exact && by_count, s);
    }
  }
  if constexpr (q8::kFused32<T>) {
    if (g.hq && g.hqd && LANE_Q8_LANES(g.cols) == 32 && !(g.rows % LANE_Q8_VALUES) &&
        (g.act == q8::kActLane || g.act == q8::kActInk2)) {
      const uint32_t cap = exact && by_count && max_entries && max_entries < g.n ? max_entries : g.n;
      return launch_gate_up_fused_32<T>(g, max_cnt, cap, (int32_t) max_cnt, exact && by_count, s);
    }
  }
  if (!g.h) return false;
  return dispatch_ranges(g.n, max_cnt, exact, by_count, max_entries,
                         [&](uint32_t cap, uint32_t nt, int32_t lo, int32_t hi) {
                           q8::GateUp r = g;
                           r.n = cap;
                           switch (nt) {
#define TOK(k) \
  case k: return gate_up_lanes<T, k>(r, lo, hi, s);
                             TOK(1) TOK(2) TOK(4) TOK(8) TOK(12) TOK(16)
#undef TOK
                             default: return false;
                           }
                         });
}

}  // namespace

bool q8::group(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin,
               uint32_t n, uint32_t max_cnt, uint32_t rows, uint32_t cols, const int8_t* q, const float* d, float* y,
               uint32_t ys, bool exact, bool by_count, uint32_t max_entries, hipStream_t s) {
  if (!w || !cnt || !xrow || !q || !d || !y || !n || n > MV_MAX_GROUP || !rows || !max_cnt ||
      max_cnt > Q8_MAX_TOKENS || !cols || cols % LANE_Q8_VALUES)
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
  const int qact = g.act == kActInk2 ? Q8_ACT_INK2 : Q8_ACT_LANE;
  const bool fused_round = g.hq && g.hqd &&
                           (l16_round_fused(type, type, g.cols, g.rows, qact) ||
                            l32_round_fused(type, type, g.cols, g.rows, qact));
  if (!g.wg || !g.wu || !g.cnt || !g.xrow || !g.q || !g.d || !g.n || g.n > MV_MAX_GROUP || !g.rows || !max_cnt ||
      max_cnt > Q8_MAX_TOKENS || !g.cols || g.cols % LANE_Q8_VALUES || (!g.h && !fused_round) ||
      (g.h && g.hs < g.rows) ||
      (g.act == kActInk2 && (!g.args.sg || !g.args.su || !std::isfinite(g.args.gcap) || !(g.args.gcap > 0.0f) ||
                             !std::isfinite(g.args.ucap) || !(g.args.ucap > 0.0f))))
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
  if (!x || !xrow || !cnt || !q || !d || !n_ent || n_ent > launches::kMaxGridY || !max_cnt || !cols ||
      cols % LANE_Q8_VALUES || xs < cols)
    return false;
  const uint64_t blocks = (uint64_t) max_cnt * (cols / LANE_Q8_VALUES);
  const uint64_t gx = (blocks + q8::kWavesPerBlock - 1) / q8::kWavesPerBlock;
  if (gx > 0xffffffffu) return false;
  q8::round_entries_kernel<<<dim3((uint32_t) gx, n_ent), q8::kWave * q8::kWavesPerBlock, 0, s>>>(
      x, xrow, cnt, cols, xs, q, d);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool q8_round(const float* x, uint32_t rows, uint32_t cols, uint32_t xs, int8_t* q, float* d,
                         void* stream) {
  if (!x || !q || !d || !rows || !cols || cols % LANE_Q8_VALUES || xs < cols) return false;
  const uint64_t blocks = (uint64_t) rows * (cols / LANE_Q8_VALUES);
  const uint64_t gx = (blocks + q8::kWavesPerBlock - 1) / q8::kWavesPerBlock;
  if (gx > 0xffffffffu) return false;
  q8::round_kernel<<<(unsigned) gx, q8::kWave * q8::kWavesPerBlock, 0, (hipStream_t) stream>>>(x, rows, cols, xs, q, d);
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
                           const int32_t* xrow, const int32_t* xin, const int32_t* win, uint32_t n, uint32_t max_cnt,
                           uint32_t rows, uint32_t cols, const int8_t* q, const float* d, const float* scale, float lim,
                           float* h, uint32_t hs, void* stream) {
  const q8::GateUp g = {wg, wu, cnt, xrow, xin, n, rows, cols, q, d, q8::kActLane,
                        {scale, win, lim, nullptr, nullptr, 0.0f, 0.0f}, h, hs, nullptr, nullptr};
  return q8::gate_up(type, g, max_cnt, false, false, 0, (hipStream_t) stream);
}
