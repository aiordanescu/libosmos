// the routed experts' down weights as decode reads them (DESIGN.md, "Nano's experts' down"): an expert's MXFP4 blocks
// turned so that the codes one input needs lie together. the squared ReLU before them leaves most inputs 0, and a
// decode launch reads only the planes of the others.
//   an expert: rows x cols codes (4 bits), then its blocks' E8M0 scales - the file's bytes, moved: no value changes
//   plane (b, v): value v of block b, a byte two rows (r even: its low 4 bits; r + 1: its high)
//   scales: block b's, a byte a row
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#include "quant.h"

namespace m5down {

constexpr uint32_t kValues = quant::Block<quant::kMXFP4>::values, kBytes = quant::Block<quant::kMXFP4>::bytes;
constexpr uint32_t kCodes = kBytes - 1u;  // a block's code bytes, after its scale

__host__ __device__ constexpr uint64_t expert_bytes(uint32_t rows, uint32_t cols) {
  return (uint64_t) rows * (cols / kValues) * kBytes;
}
// plane (b, v): its first byte in the expert
__host__ __device__ constexpr uint64_t plane_at(uint32_t rows, uint32_t b, uint32_t v) {
  return ((uint64_t) b * kValues + v) * (rows / 2u);
}
// block b's scales, row 0's first
__host__ __device__ constexpr uint64_t scale_at(uint32_t rows, uint32_t cols, uint32_t b) {
  return (uint64_t) rows * (cols / kValues) * kCodes + (uint64_t) b * rows;
}

}  // namespace m5down
