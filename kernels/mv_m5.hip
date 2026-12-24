// Fused decode matvec + clamped squared-ReLU (include/osmos/gpu/mv.h): eliminates sh_u/ff_u DRAM round-trip and
// separate clamped_relu2_f4_kernel launches on m5 decode/verify at strict 0-ULP parity with mv_strided + m5_clamped_relu2.
#include <cmath>

#include "launch.h"
#include "mv.h"

extern "C" {
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mv.h"
}

namespace {

struct Tune {
  int r, u;
};

constexpr Tune tune(quant::Type t, int nt) {
  switch (t) {
    case quant::kQ5_K:
    case quant::kQ5_KR: return {2, 1};
    case quant::kQ8_0: return nt > 4 ? Tune{2, 1} : Tune{1, 1};
    case quant::kBF16: return nt == 1 ? Tune{1, 4} : nt <= 4 ? Tune{1, 2} : Tune{1, 1};
    case quant::kQ4_0: return {2, 2};
    default: return {1, 1};
  }
}

struct Wide {
  int r, nw;
};
constexpr Wide kWide12 = {3, 12}, kWide16 = {3, 16};
constexpr Wide kWideQ8_16 = {4, 16}, kWideQ8_20 = {5, 20}, kWideQ8_24 = {3, 24};
constexpr Wide kWideBf_20 = {3, 20};
constexpr bool use_wide16(uint32_t n_tok) { return (n_tok + 15) / 16 < (n_tok + 11) / 12; }
constexpr int pick_wide_opt(uint32_t n_tok) {
  if (n_tok <= 12) return 12;
  if (n_tok <= 16) return 16;
  if (n_tok <= 20) return 20;
  if (n_tok <= 24) return 24;
  const uint32_t p16 = (n_tok + 15) / 16, p20 = (n_tok + 19) / 20, p24 = (n_tok + 23) / 24;
  if (p16 <= p20 && p16 <= p24) return 16;
  return p20 <= p24 ? 20 : 24;
}

constexpr uint64_t kQ8Wide = 4u << 20;
constexpr uint64_t kQ8Nt8Elems = 8u << 20;
constexpr uint64_t kBf16LargeElems = 16u << 20;
constexpr uint32_t kWideCols = 2048u, kMidCols = 4096u, kQ8Nt8MaxRows = 16384u;
constexpr uint32_t kCudaRowsSmall = 512u, kCudaRowsMed = 1536u, kCudaRowsTall = 2048u;
constexpr uint32_t kCudaRowsWide = 3072u, kCudaRowsFp8 = 4096u;

template <quant::Type T, int NT>
bool launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const mv::Crelu2Out& out,
            hipStream_t s) {
  constexpr Tune k = tune(T, NT);
  if constexpr (osmos_cuda && T == quant::kBF16) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsSmall) return mv::crelu2_launch<T, NT, 1, 4, 1>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsTall) return mv::crelu2_launch<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
    } else if (rows <= kCudaRowsSmall) {
      return mv::crelu2_launch<T, NT, k.r, k.u, 1>(w, rows, cols, x, xs, out, s);
    }
  }
  if constexpr (T == quant::kBF16) {
    if (rows <= 128u) return mv::crelu2_launch<T, NT, 1, k.u, 1>(w, rows, cols, x, xs, out, s);
    if constexpr (NT == 1) {
      if (cols == kWideCols || (cols >= kWideCols && (uint64_t) rows * cols >= kQ8Wide))
        return mv::crelu2_launch<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 3 || NT == 4) {
      if ((uint64_t) rows * cols >= kBf16LargeElems) {
        if (cols <= kMidCols) return mv::crelu2_launch<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
        if (rows >= cols) return mv::crelu2_launch<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
      }
    }
  }
  if constexpr (T == quant::kQ8_0 && NT == 1)
    if ((uint64_t) rows * cols >= kQ8Wide) {
      if (cols >= kWideCols) return mv::crelu2_launch<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
    }
  if constexpr (T == quant::kQ8_0 && NT > 1)
    if ((uint64_t) rows * cols >= kQ8Wide) {
      if (rows >= cols) {
        if constexpr (NT == 4)
          if (cols > kMidCols) return mv::crelu2_launch<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
        if constexpr (NT <= 4) return mv::crelu2_launch<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
        if constexpr (NT == 8)
          if ((uint64_t) rows * cols >= kQ8Nt8Elems && rows <= kQ8Nt8MaxRows)
            return mv::crelu2_launch<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
      } else if constexpr (NT <= 4) return mv::crelu2_launch<T, NT, 4, 1>(w, rows, cols, x, xs, out, s);
      else if constexpr (NT == 5) return mv::crelu2_launch<T, NT, 1, 1>(w, rows, cols, x, xs, out, s);
      else if constexpr (NT == 6) return mv::crelu2_launch<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
    }
  if constexpr (T == quant::kQ4_0) {
    if constexpr (NT == 1) {
      if (cols >= kMidCols && rows < cols) return mv::crelu2_launch<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 2) {
      if (rows < cols) return mv::crelu2_launch<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
      if (rows == cols) return mv::crelu2_launch<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT <= 6) {
      return mv::crelu2_launch<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
    } else {
      if (rows > cols) return mv::wide_crelu2_launch<T, 4, NT>(w, rows, cols, x, xs, NT, out, s);
      return mv::crelu2_launch<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
    }
  }
  if constexpr (osmos_cuda && T == quant::kQ5_KR) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsMed) return mv::crelu2_launch<T, NT, 1, 6, 4>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsWide) return mv::crelu2_launch<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      if (cols >= kWideCols) return mv::crelu2_launch<T, NT, 2, 4>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT <= 4) {
      if (rows <= kCudaRowsWide) return mv::crelu2_launch<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      if (cols >= kWideCols) return mv::crelu2_launch<T, NT, 2, 4>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
    }
  }
  if constexpr (osmos_cuda && T == quant::kQ5_K) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsMed) return mv::crelu2_launch<T, NT, 1, 4, 2>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsWide) return mv::crelu2_launch<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT <= 4) {
      if (rows <= kCudaRowsTall) return mv::crelu2_launch<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      return mv::crelu2_launch<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
    }
  }
  if constexpr (osmos_cuda && T == quant::kMXFP8 && NT == 1) {
    if (rows <= kCudaRowsFp8) return mv::crelu2_launch<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
    if (cols >= kWideCols) return mv::crelu2_launch<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
  }
  if constexpr (osmos_cuda && T == quant::kQ8_0) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsSmall) return mv::crelu2_launch<T, NT, 1, 4, 1>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsTall) return mv::crelu2_launch<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 2) {
      if (rows <= kCudaRowsSmall) return mv::crelu2_launch<T, NT, 1, 2, 1>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsTall) return mv::crelu2_launch<T, NT, 1, 2, 4>(w, rows, cols, x, xs, out, s);
    }
  }
  if constexpr (T == quant::kMXFP8) {
    if constexpr (NT == 1 || NT == 3 || (NT >= 5 && NT <= 7))
      return mv::crelu2_launch<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    if constexpr (NT == 2) return mv::crelu2_launch<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
    if constexpr (NT == 8)
      if (rows >= cols) return mv::crelu2_launch<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
  }
  return mv::crelu2_launch<T, NT, k.r, k.u>(w, rows, cols, x, xs, out, s);
}

template <quant::Type T>
bool by_tokens(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
               const mv::Crelu2Out& out, hipStream_t s) {
  if (!w || !x || !out.y || !rows || !cols || !n_tok || (uintptr_t) x % 16) return false;
  if (n_tok > 1 && out.ys < rows) return false;
  if (cols % quant::Block<T>::values || cols % quant::kChunk) return false;
  if ((n_tok > 1 && xs < cols) || xs % quant::kChunk) return false;
  if (n_tok > MV_MAX_TOKENS) {
    if constexpr (T == quant::kQ8_0 || T == quant::kBF16 || T == quant::kMXFP8) {
      switch (pick_wide_opt(n_tok)) {
        case 24: return mv::wide_crelu2_launch<T, kWideQ8_24.r, kWideQ8_24.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 20:
          if constexpr (T == quant::kQ8_0)
            return mv::wide_crelu2_launch<T, kWideQ8_20.r, kWideQ8_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
          else
            return mv::wide_crelu2_launch<T, kWideBf_20.r, kWideBf_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 16:
          if constexpr (T == quant::kQ8_0)
            return mv::wide_crelu2_launch<T, kWideQ8_16.r, kWideQ8_16.nw>(w, rows, cols, x, xs, n_tok, out, s);
          else
            return mv::wide_crelu2_launch<T, kWide16.r, kWide16.nw>(w, rows, cols, x, xs, n_tok, out, s);
        default: return mv::wide_crelu2_launch<T, kWide12.r, kWide12.nw>(w, rows, cols, x, xs, n_tok, out, s);
      }
    }
    if constexpr (T == quant::kQ4_0) {
      if (n_tok > 16 && n_tok <= 24 && rows < cols)
        return mv::wide_crelu2_launch<T, kWideQ8_24.r, kWideQ8_24.nw>(w, rows, cols, x, xs, n_tok, out, s);
      return mv::wide_crelu2_launch<T, kWideQ8_16.r, kWideQ8_16.nw>(w, rows, cols, x, xs, n_tok, out, s);
    }
    if (use_wide16(n_tok)) return mv::wide_crelu2_launch<T, kWide16.r, kWide16.nw>(w, rows, cols, x, xs, n_tok, out, s);
    return mv::wide_crelu2_launch<T, kWide12.r, kWide12.nw>(w, rows, cols, x, xs, n_tok, out, s);
  }
  switch (n_tok) {
    case 1: return launch<T, 1>(w, rows, cols, x, xs, out, s);
    case 2: return launch<T, 2>(w, rows, cols, x, xs, out, s);
    case 3: return launch<T, 3>(w, rows, cols, x, xs, out, s);
    case 4: return launch<T, 4>(w, rows, cols, x, xs, out, s);
    case 5: return launch<T, 5>(w, rows, cols, x, xs, out, s);
    case 6: return launch<T, 6>(w, rows, cols, x, xs, out, s);
    case 7: return launch<T, 7>(w, rows, cols, x, xs, out, s);
    case 8: return launch<T, 8>(w, rows, cols, x, xs, out, s);
    default: return false;
  }
}

}  // namespace

extern "C" bool mv_strided_crelu2_ok(uint32_t type) {
  return type == quant::kBF16 || type == quant::kQ8_0 || type == quant::kQ5_KR || type == quant::kQ5_K ||
         type == quant::kMXFP8 || type == quant::kQ4_0;
}

extern "C" bool mv_strided_crelu2(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const float* x,
                                  uint32_t x_stride, uint32_t n_tok, float clamp_scale, float* y, uint32_t y_stride,
                                  void* stream) {
  if (!launches::pos_finite(clamp_scale)) return false;
  if (__builtin_expect(g_osmos_calib_tap != nullptr, 0))
    calib_tap_observe_f32(g_osmos_calib_tap, w, x, x_stride, n_tok, cols, stream);
  const mv::Crelu2Out out = {y, y_stride, clamp_scale, 1.0f / clamp_scale};
  const hipStream_t s = (hipStream_t) stream;
  switch (type) {
    case quant::kBF16: return by_tokens<quant::kBF16>(w, rows, cols, x, x_stride, n_tok, out, s);
    case quant::kQ8_0: return by_tokens<quant::kQ8_0>(w, rows, cols, x, x_stride, n_tok, out, s);
    case quant::kQ5_KR: return by_tokens<quant::kQ5_KR>(w, rows, cols, x, x_stride, n_tok, out, s);
    case quant::kQ5_K: return by_tokens<quant::kQ5_K>(w, rows, cols, x, x_stride, n_tok, out, s);
    case quant::kMXFP8: return by_tokens<quant::kMXFP8>(w, rows, cols, x, x_stride, n_tok, out, s);
    case quant::kQ4_0: return by_tokens<quant::kQ4_0>(w, rows, cols, x, x_stride, n_tok, out, s);
    default: return false;
  }
}
