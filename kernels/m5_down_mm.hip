// Nano's grouped prompt matmul: reconstruct one MXFP4 block a lane from the decode planes.
#include "m5_down.h"
#include "mm_group.h"

extern "C" {
#include "osmos/gpu/m5_down.h"
#include "osmos/gpu/mm.h"
}

#if !defined(__CUDACC__)
namespace m5down {

constexpr uint32_t kRows = 768, kCols = 4096;  // Nano's latent and expert dimensions

// A selector nibble per lane in a half-wave. Read lane l ^ B.
template <int B>
__device__ inline uint32_t peer_word(uint32_t v) {
  constexpr uint32_t flip = B * 0x11111111u;
  return __builtin_amdgcn_permlane16(v, v, 0x76543210u ^ flip, 0xfedcba98u ^ flip, false, false);
}

// Swap the address bits selected by mask B between lane and byte. For the four output
// bytes the selectors 0..3 read this lane, 4..7 the peer. Two swaps transpose a quad.
template <int B>
__device__ inline uint32_t exchange(uint32_t v) {
  constexpr uint32_t low = B == 2 ? 0x05040100u : 0x06020400u;
  constexpr uint32_t high = B == 2 ? 0x03020706u : 0x03070105u;
  return osmos_perm(peer_word<B>(v), v, (threadIdx.x & B) ? high : low);
}

struct PlaneRun {
  uint32_t e, word[4];

  // Four waves cover the four blocks of a 128-value slab for 32 rows. Per load, a quad
  // takes four planes of eight rows, two rows a byte. The two quads of an octet take
  // opposite halves of K and exchange nibbles to separate even and odd rows.
  __device__ static int index(int u) {
    const int lane = u % 32, b = u / 32 % 4;
    const int r = (lane & ~7) + 2 * (lane & 3) + (lane >> 2 & 1);
    return (u / 128 * 32 + r) * 4 + b;
  }

  __device__ void load(const uint8_t* w, uint32_t row, uint32_t k) {
    const uint32_t b = k / kValues, lane = threadIdx.x % 32;
    const uint32_t v = (lane & 3u) + (lane & 4u) * 4, off = row / 2u & ~3u;
    e = w[scale_at(kRows, kCols, b) + row];
#pragma unroll
    for (int i = 0; i < 4; i++)
      word[i] = *(const uint32_t*) (w + plane_at(kRows, b, v + 4 * i) + off);
  }

  __device__ void decode(quant::h8* out) const {
    quant::RawRun<quant::kMXFP4, 4> raw;
    raw.e = e;
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t v = word[i], peer = peer_word<4>(v);
      q[i] = exchange<1>(exchange<2>((threadIdx.x & 4) ? (v & 0xf0f0f0f0u) | ((peer >> 4) & 0x0f0f0f0fu)
                                                       : (v & 0x0f0f0f0fu) | ((peer << 4) & 0xf0f0f0f0u)));
    }
    __builtin_memcpy(raw.qw, q, sizeof q);
    raw.decode(out);
  }
};

struct Run {
  const uint8_t* const* ptr;
  const int32_t* cnt;
  const _Float16* x;
  const uint32_t* xo;
  float* y;
  const uint32_t* yo;
};

template <int RM, int RN, int WR, int WC, bool ONE = false>
__global__ osmos_launch_256_2 void down_mm_kernel(Run a) {
  using S = mm::Shape<128, 8, 8>;  // mm.hip's Tuned<kMXFP4>
  mm::group_gemm_body<quant::kMXFP4, S, RM, RN, WR, WC, ONE, mm::GroupPutF32, PlaneRun>(
      a.ptr, a.cnt, kRows, kCols, a.x, a.xo, kCols, a.yo, {a.y, kRows});
}

bool launch(uint32_t r, Run a, uint32_t n, hipStream_t s) {
  // mm.hip group_launch_shape: 64 rows per block, 128 on the one-tile run.
  const dim3 grid(kRows / 64, n);
  switch (r) {
    case 0: down_mm_kernel<1, 1, 8, 1, true><<<dim3(kRows / 128, n), 256, 0, s>>>(a); break;
    case 1: down_mm_kernel<1, 1, 4, 2><<<grid, 256, 0, s>>>(a); break;
    case 2: down_mm_kernel<2, 1, 2, 4><<<grid, 256, 0, s>>>(a); break;
    case 3: down_mm_kernel<2, 2, 2, 4><<<grid, 256, 0, s>>>(a); break;
    default: return false;
  }
  return hipGetLastError() == hipSuccess;
}

}  // namespace m5down
#endif

extern "C" bool m5_down_mm(const void* const* ptr, const int32_t* cnt, const uint32_t* first, const uint32_t* count,
                           uint32_t n_runs, uint32_t limit, uint32_t rows, uint32_t cols,
                           const void* x16, const uint32_t* xo, float* y, const uint32_t* yo, void* stream) {
#if defined(__CUDACC__)
  return false;
#else
  using namespace m5down;
  if (rows != kRows || cols != kCols || n_runs > 4) return false;
  for (uint32_t r = 0; r < n_runs; r++) {
    if (!count[r] || (r && limit <= ((uint32_t) MM_TILE << (r - 1)))) continue;
    const uint32_t at = first[r];
    Run a{(const uint8_t* const*) ptr + at, cnt + at, (const _Float16*) x16, xo ? xo + at : nullptr, y, yo + at};
    if (!launch(r, a, count[r], (hipStream_t) stream)) return false;
  }
  return true;
#endif
}
