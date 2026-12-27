// the experts' down weights, the file's blocks to m5_down.h's planes (include/osmos/gpu/m5_down.h)
#include "m5_down.h"

#include <cstring>

extern "C" {
#include "osmos/gpu/m5_down.h"
}

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kBlocks = 8;  // 4, 8, 16 measured, see DESIGN.md
constexpr uint32_t kRows = 2 * kThreads / kBlocks, kWords = kBlocks * m5down::kBytes / sizeof(uint32_t);

// Read adjacent file blocks a word at a time, then take a pair of rows per lane for adjacent plane writes.
__global__ __launch_bounds__(kThreads) void pack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                        uint32_t rows, uint32_t cols) {
  __shared__ uint32_t tile[kRows][kWords];
  const uint32_t nblk = cols / m5down::kValues, r0 = blockIdx.x * kRows, b0 = blockIdx.y * kBlocks;
  const uint32_t dr = threadIdx.x % (kRows / 2) * 2, db = threadIdx.x / (kRows / 2);
  const uint32_t r = r0 + dr, b = b0 + db;
  for (uint32_t i = threadIdx.x; i < kRows * kWords; i += kThreads) {
    const uint32_t y = i / kWords, x = i % kWords;
    const uint8_t* p = src + ((uint64_t) (r0 + y) * nblk + b0) * m5down::kBytes;
    memcpy(&tile[y][x], p + x * sizeof(uint32_t), sizeof(uint32_t));
  }
  __syncthreads();
  const uint8_t* s = (const uint8_t*) tile[dr] + db * m5down::kBytes;
  const uint8_t* s1 = (const uint8_t*) tile[dr + 1] + db * m5down::kBytes;
  dst[m5down::scale_at(rows, cols, b) + r] = s[0];
  dst[m5down::scale_at(rows, cols, b) + r + 1u] = s1[0];
  for (uint32_t j = 0; j < m5down::kCodes; j++) {
    const uint32_t c = s[1 + j], c1 = s1[1 + j];
    dst[m5down::plane_at(rows, b, j) + r / 2u] = (uint8_t) ((c & 15u) | c1 << 4);
    dst[m5down::plane_at(rows, b, j + m5down::kCodes) + r / 2u] = (uint8_t) (c >> 4 | (c1 & 0xF0u));
  }
}

}  // namespace

extern "C" bool m5_down_pack(const void* src, void* dst, uint32_t rows, uint32_t cols, void* stream) {
  if (!src || !dst || src == dst || !rows || rows % kRows || !cols || cols % (kBlocks * m5down::kValues))
    return false;
  const dim3 grid(rows / kRows, cols / m5down::kValues / kBlocks);
  pack_kernel<<<grid, kThreads, 0, (hipStream_t) stream>>>((const uint8_t*) src, (uint8_t*) dst, rows, cols);
  return hipGetLastError() == hipSuccess;
}
