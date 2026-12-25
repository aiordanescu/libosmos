// mv_slabs' kernel (mv_slabs.hip): up to three projections of one step in one grid, a range of blocks each. they share
// the launch, not a value: every row is mv.h's rows_of_out, so mv_joint's bits
#pragma once
#include "mv.h"

extern "C" {
#include "osmos/gpu/mv.h"
}

namespace slabs {

struct Slab {
  const uint8_t* w;
  const float* x;
  uint32_t rows, cols, xs;
  uint32_t blocks;  // its blocks (0: no such slab)
  mv::JointOut out;
};

// a joint's checks (mv.hip's by_tokens): false where mv_joint would refuse
inline bool slab_of(const MvSlab& s, uint32_t n_tok, Slab* o) {
  *o = {};
  if (!s.w || !s.x || (uintptr_t) s.x % 16 || !s.out || !s.n_out || s.n_out > MV_JOINT_MAX || !s.cols) return false;
  if (s.cols % quant::kQ32 || s.xs % quant::kChunk || (n_tok > 1 && s.xs < s.cols)) return false;
  o->w = (const uint8_t*) s.w, o->x = s.x, o->cols = s.cols, o->xs = s.xs, o->out.n = s.n_out;
  uint64_t total = 0;
  for (uint32_t i = 0; i < s.n_out; i++) {
    const MvOut& y = s.out[i];
    if (!y.y || !y.rows || y.ys < y.rows || total + y.rows > UINT32_MAX) return false;
    o->out.y[i] = y.y, o->out.ys[i] = y.ys, o->out.off[i] = (uint32_t) total;
    total += y.rows, o->out.end[i] = (uint32_t) total;
  }
  o->rows = (uint32_t) total;
  return true;
}

struct RangeBlock {
  uint32_t at;
  __device__ inline uint32_t x() const { return at; }
};

template <quant::Type T, int NT, int R, int U>
__device__ inline __attribute__((always_inline)) void run(const Slab& s, uint32_t at) {
  mv::rows_of_out<T, NT, R, U, mv::kWavesPerBlock, mv::JointOut, RangeBlock>(s.w, s.rows, s.cols, s.x, s.xs, s.out, NT,
                                                                             RangeBlock{at});
}

// a, b: the short BF16 slabs, first in the grid - the long one's blocks fill in behind them and end it evenly
template <quant::Type T, int NT, int R, int U, int UB>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void kernel(Slab a, Slab b, Slab m) {
  uint32_t at = blockIdx.x;
  if (at < a.blocks) return run<quant::kBF16, NT, 1, UB>(a, at);
  at -= a.blocks;
  if (at < b.blocks) return run<quant::kBF16, NT, 1, UB>(b, at);
  run<T, NT, R, U>(m, at - b.blocks);
}

template <quant::Type T, int NT, int R, int U, int UB>
bool launch(Slab a, Slab b, Slab m, hipStream_t st) {
  const auto blocks = [](uint32_t rows, uint32_t r) {
    return (uint32_t) (((uint64_t) rows + mv::kWavesPerBlock * r - 1u) / (mv::kWavesPerBlock * r));
  };
  a.blocks = blocks(a.rows, 1), b.blocks = blocks(b.rows, 1), m.blocks = blocks(m.rows, R);
  const uint64_t gx = (uint64_t) a.blocks + b.blocks + m.blocks;
  if (gx > UINT32_MAX / (mv::kWave * mv::kWavesPerBlock)) return false;
  kernel<T, NT, R, U, UB><<<(uint32_t) gx, mv::kWave * mv::kWavesPerBlock, 0, st>>>(a, b, m);
  return hipGetLastError() == hipSuccess;
}

}  // namespace slabs
