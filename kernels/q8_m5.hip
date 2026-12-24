// Fused 2-part MoE exp_up + clamped_relu2 * scale + LDS Q8_0 round (include/osmos/gpu/q8.h):
// eliminates F32 eg_u DRAM round-trip and separate clamped_relu2_q8 launch at strict 0-ULP parity.
#include <cmath>

#include "launch.h"
#include "q8_launch.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q8.h"
}

namespace {

template <quant::Type T>
bool launch_up_crelu2_16(const void* const* w, const int32_t* cnt, const int32_t* xrow, const int32_t* xin, uint32_t n,
                         uint32_t max_cnt, uint32_t max_entries, bool exact, bool by_count, uint32_t rows,
                         uint32_t cols, const int8_t* q, const float* d, float clamp_scale, float inv_clamp,
                         const float* scale, int8_t* hq, float* hqd, hipStream_t s) {
  if (cols % quant::Block<T>::values) return false;
  const uint32_t gx = rows / LANE_Q8_VALUES;
  const uint32_t cap = exact && by_count && max_entries && max_entries < n ? max_entries : n;
  const int32_t hi = exact ? (int32_t) max_cnt : q8::kSelAllHi;
  constexpr uint32_t threads = q8::kWave * q8::kFusedWaves;
  constexpr uint32_t threads4 = q8::kWave * q8::kMultiFusedWaves<4>;
  constexpr uint32_t threads8 = q8::kWave * q8::kMultiFusedWaves<8>;
  constexpr uint32_t threads16 = q8::kWave * q8::kMultiFusedWaves<16>;
  constexpr int w4 = 16;
  constexpr int w8 = T == quant::kQ8_0 ? 16 : 12;
  constexpr int w16 = T == quant::kQ8_0 ? 12 : 8;
  const auto lim = [&](uint32_t lo) {
    const uint32_t m = n / lo;
    return m < cap ? m : cap;
  };
  if (max_cnt == 1) {
    q8::up_crelu2_fused_16_kernel<T><<<dim3(gx, cap), threads, 0, s>>>(
        (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, 0, hi);
  } else if (exact && by_count && max_cnt > 4) {
    q8::up_crelu2_multi_16_kernel<T, 4, w4><<<dim3(gx, cap), threads4, 0, s>>>(
        (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, 0, 4);
    if (hipGetLastError() != hipSuccess) return false;
    if (n >= 5) {
      q8::up_crelu2_multi_16_kernel<T, 8, w8><<<dim3(gx, lim(5)), threads8, 0, s>>>(
          (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, 4,
          hi < 8 ? hi : 8);
      if (hipGetLastError() != hipSuccess) return false;
    }
    if (max_cnt > 8 && n >= 9)
      q8::up_crelu2_multi_16_kernel<T, 16, w16><<<dim3(gx, lim(9)), threads16, 0, s>>>(
          (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, 8, hi);
  } else if (max_cnt <= 4) {
    q8::up_crelu2_multi_16_kernel<T, 4, w4><<<dim3(gx, cap), threads4, 0, s>>>(
        (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, 0, hi);
  } else if (max_cnt <= 8) {
    q8::up_crelu2_multi_16_kernel<T, 8, w8><<<dim3(gx, cap), threads8, 0, s>>>(
        (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, 0, hi);
  } else {
    q8::up_crelu2_multi_16_kernel<T, 16, w16><<<dim3(gx, cap), threads16, 0, s>>>(
        (const uint8_t* const*) w, cnt, xrow, xin, rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, 0, hi);
  }
  return hipGetLastError() == hipSuccess;
}

bool dispatch_up_crelu2_16(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow,
                           const int32_t* xin, uint32_t n, uint32_t max_cnt, uint32_t max_entries, bool exact,
                           bool by_count, uint32_t rows, uint32_t cols, const int8_t* q, const float* d,
                           float clamp_scale, float inv_clamp, const float* scale, int8_t* hq, float* hqd,
                           hipStream_t s) {
  switch (type) {
#define CASE(t)                                                                                                      \
  case quant::t:                                                                                                     \
    return launch_up_crelu2_16<quant::t>(w, cnt, xrow, xin, n, max_cnt, max_entries, exact, by_count, rows, cols, q, \
                                         d, clamp_scale, inv_clamp, scale, hq, hqd, s);
    CASE(kMXFP4)
    CASE(kNVFP4)
    CASE(kQ8_0)
    CASE(kQ4_K)
    CASE(kQ3_K)
    CASE(kQ2_K)
    CASE(kIQ4_XS)
    CASE(kIQ3_S)
    CASE(kIQ3_XXS)
    CASE(kIQ2_S)
    CASE(kIQ2_XXS)
    CASE(kIQ2_XS)
    CASE(kIQ1_M)
    CASE(kIQ1_S)
    CASE(kQ2_0)
#undef CASE
    default: return false;
  }
}

}  // namespace

extern "C" bool q8_group_crelu2_q8_ok(uint32_t type, uint32_t rows, uint32_t cols) {
  return q8::is_fused_type(type) && LANE_Q8_LANES(cols) == 16 && rows && !(rows % LANE_Q8_VALUES) && cols &&
         !(cols % LANE_Q8_VALUES);
}

extern "C" bool q8_group_crelu2_q8(uint32_t type, const void* const* w, const int32_t* h_cnt, const int32_t* cnt,
                                   const int32_t* xrow, const int32_t* xin, uint32_t n, uint32_t max_cnt,
                                   uint32_t max_entries, bool by_count, uint32_t rows, uint32_t cols, const int8_t* q,
                                   const float* d, float clamp_scale, const float* scale, int8_t* hq, float* hqd,
                                   void* stream) {
  if (!q8_group_crelu2_q8_ok(type, rows, cols) || !w || !cnt || !xrow || !q || !d || !hq || !hqd || !n ||
      n > MV_MAX_GROUP || !max_cnt || max_cnt > Q8_MAX_TOKENS || !launches::pos_finite(clamp_scale))
    return false;
  const hipStream_t s = (hipStream_t) stream;
  const float inv_clamp = 1.0f / clamp_scale;
  if (!h_cnt)
    return dispatch_up_crelu2_16(type, w, cnt, xrow, xin, n, max_cnt, max_entries, true, by_count, rows, cols, q, d,
                                 clamp_scale, inv_clamp, scale, hq, hqd, s);
  bool ok = true;
  for (uint32_t a = 0, z; ok && a < n; a = z) {
    for (z = a + 1; z < n && h_cnt[z] == h_cnt[a];) z++;
    if (h_cnt[a] > 0)
      ok = dispatch_up_crelu2_16(type, w + a, cnt + a, xrow + a, xin, z - a, (uint32_t) h_cnt[a], 0u, false, false,
                                 rows, cols, q, d, clamp_scale, inv_clamp, scale, hq, hqd, s);
  }
  return ok;
}
