// a drafter's short vocabulary (include/osmos/gpu/bands.h): the picks a band, the picked rows of the Q4_0 head, a draft
// row's greatest entry. the idea, one contextual candidate for every 32 ids past a prefix, is Crucible's (DESIGN.md)
#include "block.h"
#include "launch.h"
#include "mv.h"
#include "top.h"

extern "C" {
#include "osmos/gpu/bands.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr int kWaves = 8, kThreads = 32 * kWaves;  // a block's waves, one band each (mv.h's block)
constexpr int kInFlight = 2;                       // chunks loaded before any is summed: mv.hip's for a tall Q4_0 row
constexpr int kTopThreads = 1024;                  // q4x_top's block, so its sum order and its bits
static_assert(BANDS_IDS == 32u, "a band is a wave's lanes");

struct Picks {
  BandsPick r[BANDS_MAX_ROWS];
};
struct Places {
  const uint8_t* at[BANDS_MAX_ROWS];
};

__device__ inline uint32_t band_of() { return blockIdx.x * kWaves + threadIdx.x / 32u; }

__global__ __launch_bounds__(kThreads) void pick_kernel(Picks rows, uint32_t prefix, uint32_t bands) {
  const uint32_t b = band_of();
  if (b >= bands) return;
  const int lane = (int) (threadIdx.x % 32u);
  const BandsPick& r = rows.r[blockIdx.y];
  int best = 0;
  if (r.logits) {
    const float l = r.logits[prefix + b * BANDS_IDS + (uint32_t) lane];
    float v = l > -INFINITY ? l : -INFINITY;
    best = block_argmax<32>(&v, lane, nullptr, nullptr);
  }
  if (!lane) r.at[b] = (uint8_t) best;
}

__global__ __launch_bounds__(kThreads) void score_q4_kernel(const uint8_t* __restrict__ w, uint32_t cols,
                                                            uint32_t prefix, uint32_t bands, Places places,
                                                            const float* __restrict__ x, uint32_t xs,
                                                            float* __restrict__ y, uint32_t ys) {
  constexpr quant::Type T = quant::kQ4_0;
  const uint32_t b = band_of(), t = blockIdx.y, lane = threadIdx.x % 32u;
  if (b >= bands) return;
  const uint32_t rid[1] = {prefix + b * BANDS_IDS + ((uint32_t) places.at[t][b] & (BANDS_IDS - 1u))};
  const uint8_t* base[1] = {quant::row_base<T>(w, rid[0], cols)};
  const float* xt = x + (uint64_t) t * xs;
  const uint32_t chunks = cols / quant::kChunk, whole = chunks / (32u * kInFlight) * (32u * kInFlight);
  float acc[1][1] = {{0.0f}};
  for (uint32_t c = lane; c < whole; c += 32u * kInFlight) mv::step<T, 1, 1, kInFlight>(base, rid, c, xs, xt, acc);
  for (uint32_t c = whole + lane; c < chunks; c += 32u) mv::step<T, 1, 1, 1>(base, rid, c, xs, xt, acc);
  float s = acc[0][0];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
  if (!lane) y[(uint64_t) t * ys + b] = s;
}

__global__ __launch_bounds__(kTopThreads) void band_top_kernel(const float* y, uint32_t ys, uint32_t prefix, uint32_t n,
                                                               Places places, int32_t* id, float* p) {
  __shared__ float lds[kTopThreads];
  __shared__ int ldi[kTopThreads];
  const uint32_t t = blockIdx.x;
  float pr = 0.0f;
  const int best = top::row<kTopThreads>(y + (uint64_t) t * ys, n, true, &pr, lds, ldi);
  if (threadIdx.x) return;
  id[t] = best < 0 ? best : (int32_t) BANDS_ID((uint32_t) best, prefix, places.at[t]);
  p[t] = pr;
}

inline bool places_of(const uint8_t* const* at, uint32_t n, Places* out) {
  if (!at || !n || n > BANDS_MAX_ROWS) return false;
  for (uint32_t t = 0; t < n; t++)
    if (!(out->at[t] = at[t])) return false;
  return true;
}

}  // namespace

extern "C" bool bands_pick(const BandsPick* rows, uint32_t n, uint32_t V, uint32_t prefix, void* stream) {
  const uint32_t bands = bands_count(V, prefix);
  if (!rows || !n || n > BANDS_MAX_ROWS || !bands) return false;
  Picks p{};
  for (uint32_t r = 0; r < n; r++) {
    if (!rows[r].at) return false;
    p.r[r] = rows[r];
  }
  pick_kernel<<<dim3((bands + kWaves - 1u) / kWaves, n), kThreads, 0, st(stream)>>>(p, prefix, bands);
  return ok();
}

extern "C" bool bands_score_q4(const void* w, uint32_t V, uint32_t cols, uint32_t prefix, const uint8_t* const* at,
                               const float* x, uint32_t xs, uint32_t n, float* y, uint32_t ys, void* stream) {
  const uint32_t bands = bands_count(V, prefix);
  Places p{};
  if (!w || !x || !y || !bands || !cols || cols % quant::Block<quant::kQ4_0>::values || !launches::a16(x) ||
      !places_of(at, n, &p) || (n > 1u && (xs < cols || ys < bands)) || xs % quant::kChunk)
    return false;
  score_q4_kernel<<<dim3((bands + kWaves - 1u) / kWaves, n), kThreads, 0, st(stream)>>>((const uint8_t*) w, cols, prefix,
                                                                                       bands, p, x, xs, y, ys);
  return ok();
}

extern "C" bool bands_top(const float* y, uint32_t ys, uint32_t V, uint32_t prefix, const uint8_t* const* at, uint32_t n,
                          int32_t* id, float* p, void* stream) {
  const uint32_t bands = bands_count(V, prefix);
  Places pl{};
  if (!y || !id || !p || !bands || !places_of(at, n, &pl) || (n > 1u && ys < prefix + bands)) return false;
  band_top_kernel<<<n, kTopThreads, 0, st(stream)>>>(y, ys, prefix, prefix + bands, pl, id, p);
  return ok();
}
