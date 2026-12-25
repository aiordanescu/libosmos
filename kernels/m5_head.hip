// A tall Q8_0 head scored through a Q4_0 copy (include/osmos/gpu/m5_head.h): each id's score bounded from the copy, the
// exact score - mv.h's own sums, so its bits - for the ids the bound leaves, -inf for the rest. The idea is Crucible's
// (engine/model/nemochonk/kernels/head_screen.h, Apache-2.0); no code of it is here.
#include "launch.h"
#include "mv.h"

extern "C" {
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr int kWave = mv::kWave, kThreads = kWave * mv::kWavesPerBlock;
constexpr uint32_t kSeeds = M5_HEAD_SEEDS, kMaxBlocks = M5_HEAD_MAX_COLS / M5_HEAD_BLOCK;
constexpr uint32_t kBlockChunks = M5_HEAD_BLOCK / quant::kChunk;

// mv.h's sum of one row rounds at most 3072 / 32 fmaf + 5 adds = 101 times on a path (M5_HEAD_MAX_COLS), the two
// scores together by gamma(101) (|w| + |q|) |x| < 1.21e-5 |w| |x| + 6.1e-6 |e| |x|. The norms' own sums round as
// often: both allowances are taken wider than that by half again
constexpr float kNormUp = 1.0001f, kRoundUp = 2.0e-5f;
// added to each norm: covers squares and products under F32's normal range (including under FTZ)
constexpr float kTiny = 0x1p-56f;
// a norm past this is not bounded (its sums could overflow): infinite, so its ids are all scored exactly
constexpr float kHuge = 1e15f;

__device__ inline float wave_sum(float s) {
  for (int o = kWave / 2; o > 0; o >>= 1) s += __shfl_xor(s, o, kWave);
  return s;
}
__device__ inline float wave_max(float m) {
  for (int o = kWave / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, kWave));
  return m;
}
__device__ inline float norm_up(float sq) {
  const float n = sqrtf(sq);
  return n < kHuge ? n : INFINITY;  // (a NaN too)
}

// the bounds' arrays (m5_head_bound_bytes): an id's radius {over the whole row, the unit of its blocks' codes}, then its
// blocks' codes, M5_HEAD_BLOCK values each
struct Bounds {
  float2* radius;
  uint8_t* block;
};
inline Bounds bounds_of(const void* b, uint32_t V) { return {(float2*) b, (uint8_t*) b + (uint64_t) V * sizeof(float2)}; }

// a wave a row: |w - q| whole and by blocks (rounded up to 8 bits of the greatest), and |w|
__global__ __launch_bounds__(kThreads) void bound_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ q,
                                                         uint32_t rows, uint32_t cols, Bounds out) {
  __shared__ float lds[mv::kWavesPerBlock][kMaxBlocks];
  const uint32_t row = blockIdx.x * mv::kWavesPerBlock + threadIdx.x / kWave, lane = threadIdx.x % kWave;
  if (row >= rows) return;
  const uint8_t* wb = quant::row_base<quant::kQ8_0>(w, row, cols);
  const uint8_t* qb = quant::row_base<quant::kQ4_0>(q, row, cols);
  float* eb = lds[threadIdx.x / kWave];
  const uint32_t nb = cols / M5_HEAD_BLOCK;
  float ee = 0.0f, ww = 0.0f, most = 0.0f;
  for (uint32_t b = lane; b < nb; b += kWave) {  // a lane a block
    float e2 = 0.0f;
#pragma unroll
    for (uint32_t c = b * kBlockChunks; c < (b + 1) * kBlockChunks; c++) {
      int k;
      float v[quant::kChunk], u[quant::kChunk];
      const uint8_t* p = quant::chunk_at<quant::kQ8_0>(wb, row, c, &k);
      quant::decode<quant::kQ8_0>(p, k, v);
      p = quant::chunk_at<quant::kQ4_0>(qb, row, c, &k);
      quant::decode<quant::kQ4_0>(p, k, u);
#pragma unroll
      for (int j = 0; j < quant::kChunk; j++) {
        const float e = v[j] - u[j];
        e2 = fmaf(e, e, e2), ww = fmaf(v[j], v[j], ww);
      }
    }
    ee += e2, eb[b] = kNormUp * norm_up(e2), most = fmaxf(most, eb[b]);
  }
  const float round = kRoundUp * norm_up(wave_sum(ww)) + kTiny, whole = kNormUp * norm_up(wave_sum(ee)) + round;
  most = wave_max(most) + round;
  // the unit a little over the greatest's 255th, so a code times it is never under its block's norm
  const float unit = kNormUp * most / 255.0f;
  if (!lane) out.radius[row] = whole < kHuge ? make_float2(whole, kNormUp * unit) : make_float2(INFINITY, INFINITY);
  for (uint32_t b = lane; b < nb; b += kWave)
    out.block[(uint64_t) row * nb + b] = (uint8_t) fminf(ceilf((eb[b] + round) / unit), 255.0f);
}

// mv.h's score of one row, its bits: every lane's
__device__ inline __attribute__((always_inline)) float exact(const uint8_t* w, uint32_t row, uint32_t cols,
                                                             const float* x) {
  constexpr int U = 4;  // chunks in flight a lane: 3072 columns three rounds
  const int lane = threadIdx.x % kWave;
  const uint8_t* base[1] = {quant::row_base<quant::kQ8_0>(w, row, cols)};
  const uint32_t rid[1] = {row}, chunks = cols / quant::kChunk, whole = chunks / (kWave * U) * (kWave * U);
  float acc[1][1] = {{0.0f}};
  for (uint32_t c = lane; c < whole; c += kWave * U) mv::step<quant::kQ8_0, 1, 1, U>(base, rid, c, cols, x, acc);
  for (uint32_t c = whole + lane; c < chunks; c += kWave) mv::step<quant::kQ8_0, 1, 1, 1>(base, rid, c, cols, x, acc);
  return wave_sum(acc[0][0]);
}

// a wave a slice of the ids: its greatest bounded score's id, scored exactly - any exact score bounds the greatest
// from below, and a slice each keeps the bound close when the copy ranks the top ones wrong
__global__ __launch_bounds__(kThreads) void seed_kernel(const uint8_t* __restrict__ w, uint32_t V, uint32_t cols,
                                                        const float* __restrict__ x, const float* __restrict__ y,
                                                        float* __restrict__ peaks) {
  const uint32_t r = blockIdx.y, s = blockIdx.x * mv::kWavesPerBlock + threadIdx.x / kWave, lane = threadIdx.x % kWave;
  const uint32_t per = V / kSeeds;
  const float* row = y + (uint64_t) r * V;
  float bv = -INFINITY;
  uint32_t bi = s * per + lane;
  for (uint32_t i = s * per + lane; i < (s + 1) * per; i += kWave)
    if (row[i] > bv) bv = row[i], bi = i;
  const float m = wave_max(bv);
  const uint32_t mask = __ballot(bv == m);
  const uint32_t id = (uint32_t) __shfl((int) bi, mask ? __ffs(mask) - 1 : 0, kWave);
  const float v = exact(w, id, cols, x + (uint64_t) r * cols);
  if (!lane) peaks[(uint64_t) r * kSeeds + s] = v;
}

// a row's side of the bounds: the least bounded score kept (the greatest seed less the margin, rounded down), |x|, and
// |x| by blocks
struct Row {
  float cut, norm;
  float block[kMaxBlocks];
};

__global__ __launch_bounds__(kWave) void row_kernel(const float* __restrict__ x, uint32_t cols,
                                                    const float* __restrict__ peaks, float margin,
                                                    Row* __restrict__ out) {
  const uint32_t r = blockIdx.x, lane = threadIdx.x;
  float xx = 0.0f, m = -INFINITY;
  for (uint32_t b = lane; b < cols / M5_HEAD_BLOCK; b += kWave) {
    const float* v = x + (uint64_t) r * cols + b * M5_HEAD_BLOCK;
    float x2 = 0.0f;
    for (uint32_t j = 0; j < M5_HEAD_BLOCK; j++) x2 = fmaf(v[j], v[j], x2);
    xx += x2, out[r].block[b] = kNormUp * norm_up(x2) + kTiny;
  }
  for (uint32_t s = lane; s < kSeeds; s += kWave) m = fmaxf(m, peaks[(uint64_t) r * kSeeds + s]);
  xx = wave_sum(xx), m = wave_max(m);
  if (!lane) out[r].cut = nextafterf(m - margin, -INFINITY), out[r].norm = kNormUp * norm_up(xx) + kTiny;
}

// a wave 32 ids: those whose bounds both reach the cutoff scored exactly, one after another, the rest -inf. A bound's
// last step is one fmaf and rounding keeps order, so a true bound at or over the cutoff is never rounded under it; a
// NaN is kept
__global__ __launch_bounds__(kThreads) void rescore_kernel(const uint8_t* __restrict__ w, uint32_t V, uint32_t cols,
                                                           const float* __restrict__ x, Bounds b,
                                                           const Row* __restrict__ side, float* __restrict__ y,
                                                           uint32_t* __restrict__ kept, uint8_t* __restrict__ best) {
  const uint32_t r = blockIdx.y, i = blockIdx.x * kThreads + threadIdx.x, lane = threadIdx.x % kWave;
  const uint32_t words = cols / M5_HEAD_BLOCK / 4;
  const Row* s = side + r;
  float* row = y + (uint64_t) r * V;
  const float rough = row[i], cut = s->cut;
  const float2 radius = b.radius[i];
  if (best) {
    const float rv = rough > -INFINITY ? rough : -INFINITY;
    const uint32_t top = __ballot(rv == wave_max(rv));
    if (!lane) best[((uint64_t) r * V + i) / kWave] = (uint8_t) (top ? __ffs(top) - 1 : 0);
  }
  bool in = !(fmaf(s->norm, radius.x, rough) < cut);
  if (in) {
    const uint32_t* code = (const uint32_t*) b.block + (uint64_t) i * words;
    float t = 0.0f;
    for (uint32_t k = 0; k < words; k++) {
      const uint32_t c = code[k];
#pragma unroll
      for (int j = 0; j < 4; j++) t = fmaf((float) ((c >> (8 * j)) & 0xFFu), s->block[4 * k + j], t);
    }
    in = !(fmaf(radius.y, t, rough) < cut);
  }
  uint32_t mask = __ballot(in);
  const uint32_t n = (uint32_t) __popc(mask);
  float v = -INFINITY;
  while (mask) {
    const uint32_t j = __ffs(mask) - 1;
    const float e = exact(w, i - lane + j, cols, x + (uint64_t) r * cols);
    if (lane == j) v = e;
    mask &= mask - 1u;
  }
  row[i] = v;
  if (kept && !lane && n) atomicAdd(kept + r, n);
}

}  // namespace

extern "C" bool m5_head_shape(uint32_t type, uint32_t V, uint32_t cols) {
  return type == QTYPE_Q8_0 && V && V % (kSeeds * kWave) == 0 && V % kThreads == 0 && cols &&
         cols % (kWave * quant::kChunk) == 0 && cols <= M5_HEAD_MAX_COLS;
}

extern "C" uint64_t m5_head_scratch(uint32_t rows) {
  return (uint64_t) rows * (sizeof(Row) + kSeeds * sizeof(float));
}

extern "C" uint64_t m5_head_bound_bytes(uint32_t V, uint32_t cols) {
  return (uint64_t) V * (sizeof(float2) + cols / M5_HEAD_BLOCK);
}

extern "C" bool m5_head_bounds(const void* w, const void* q4, uint32_t V, uint32_t cols, void* bounds, void* stream) {
  if (!w || !q4 || !bounds || !m5_head_shape(QTYPE_Q8_0, V, cols)) return false;
  bound_kernel<<<V / mv::kWavesPerBlock, kThreads, 0, st(stream)>>>((const uint8_t*) w, (const uint8_t*) q4, V, cols,
                                                                   bounds_of(bounds, V));
  return ok();
}

extern "C" bool m5_head_screen(const void* w, const void* bounds, uint32_t V, uint32_t cols, const float* x,
                               uint32_t rows, float margin, float* y, void* scratch, uint32_t* kept, uint8_t* best,
                               void* stream) {
  if (!w || !bounds || !x || !launches::a16(x) || !y || !scratch || !rows || rows > 65535u || !(margin >= 0.0f) ||
      !m5_head_shape(QTYPE_Q8_0, V, cols))
    return false;
  Row* side = (Row*) scratch;
  float* peaks = (float*) (side + rows);
  const uint8_t* wb = (const uint8_t*) w;
  seed_kernel<<<dim3(kSeeds / mv::kWavesPerBlock, rows), kThreads, 0, st(stream)>>>(wb, V, cols, x, y, peaks);
  if (!ok()) return false;
  row_kernel<<<rows, kWave, 0, st(stream)>>>(x, cols, peaks, margin, side);
  if (!ok()) return false;
  rescore_kernel<<<dim3(V / kThreads, rows), kThreads, 0, st(stream)>>>(wb, V, cols, x, bounds_of(bounds, V), side, y,
                                                                       kept, best);
  return ok();
}
