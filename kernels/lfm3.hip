// LFM3's own steps (include/osmos/gpu/lfm3_ops.h)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "block.h"
#include "launch.h"
#include "rope.h"

extern "C" {
#include "osmos/gpu/lfm3_ops.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kThreads = 256, kRun = 8;  // a thread a channel over kRun consecutive tokens

// u = B * x of token t (its in_proj row: B, C, x), or of the state's row i (t < 0: hist[H + t])
__device__ inline float u_at(const float* bcx, const float* hist, uint32_t dim, int32_t t, uint32_t h, uint32_t c) {
  if (t < 0) return hist[(uint64_t) (h + t) * dim + c];
  const float* r = bcx + (uint64_t) t * 3 * dim;
  return r[c] * r[2 * dim + c];
}

struct ConvBatch {
  Lfm3ConvRun r[LFM3_CONV_RUNS_MAX];
};

// single-token decode across m sequences at once: reads state once into registers, computes the conv output, and
// writes the shifted state to (cur + 1) % slots in one launch (safe even when slots == 1: old state is in registers)
template <int TAPS>
__global__ void conv1_runs_kernel(ConvBatch b, uint32_t dim, const float* w, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const Lfm3ConvRun& run = b.r[blockIdx.y];
  constexpr uint32_t h = TAPS - 1;
  const uint64_t slot = (uint64_t) h * dim;
  const float* hist = run.ring + run.cur * slot;
  float win[TAPS];
#pragma unroll
  for (uint32_t k = 0; k < h; k++) win[k] = hist[(uint64_t) k * dim + c];
  win[h] = run.bcx[c] * run.bcx[2 * dim + c];
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < TAPS; k++) s += w[(uint64_t) c * TAPS + k] * win[k];
  run.out[c] = run.bcx[dim + c] * s;
  float* next = run.ring + ((run.cur + 1) % slots) * slot;
#pragma unroll
  for (uint32_t k = 0; k < h; k++) next[(uint64_t) k * dim + c] = win[k + 1];
}

// a thread a channel over kRun tokens, across m runs in blockIdx.z: u' read once into a window of registers, the
// channel's taps once; each token's sum its taps in order (the oldest first), then C times it
template <int TAPS>
__global__ void conv_runs_kernel(ConvBatch b, uint32_t dim, const float* w) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x, t0 = blockIdx.y * kRun;
  const Lfm3ConvRun& run = b.r[blockIdx.z];
  if (c >= dim || t0 >= run.n_tok) return;
  constexpr uint32_t h = TAPS - 1;
  const float* hist = run.ring + (uint64_t) run.cur * h * dim;
  float wk[TAPS], win[kRun + h];
#pragma unroll
  for (int k = 0; k < TAPS; k++) wk[k] = w[(uint64_t) c * TAPS + k];
#pragma unroll
  for (uint32_t i = 0; i < kRun + h; i++) {  // u' rows t0 .. t0 + kRun + h - 1: token t0 + i - h
    const int32_t t = (int32_t) (t0 + i) - (int32_t) h;
    win[i] = t < (int32_t) run.n_tok ? u_at(run.bcx, hist, dim, t, h, c) : 0.0f;
  }
#pragma unroll
  for (uint32_t r = 0; r < kRun; r++) {
    if (t0 + r >= run.n_tok) break;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < TAPS; k++) s += wk[k] * win[r + k];
    run.out[(uint64_t) (t0 + r) * dim + c] = run.bcx[(uint64_t) (t0 + r) * 3 * dim + dim + c] * s;
  }
}

// after each of a run's last `keep` tokens, u''s last h rows up to it into its ring slot, a channel a thread: the
// slot read (cur) whole into registers first - a later token's slot may be it
__global__ void state_runs_kernel(ConvBatch b, uint32_t dim, uint32_t h, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const Lfm3ConvRun& run = b.r[blockIdx.y];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  const uint64_t slot = (uint64_t) h * dim;
  float old[LFM3_CONV_TAPS_MAX - 1];
  for (uint32_t k = 0; k < h; k++) old[k] = run.ring[run.cur * slot + (uint64_t) k * dim + c];
  for (uint32_t t = run.n_tok - keep; t < run.n_tok; t++)
    for (uint32_t k = 0; k < h; k++) {
      const int32_t at = (int32_t) (t + 1 + k) - (int32_t) h;  // token at's u (at < 0: the state's)
      run.ring[(run.cur + 1 + t) % slots * slot + (uint64_t) k * dim + c] =
          at < 0 ? old[h + at] : u_at(run.bcx, nullptr, dim, at, h, c);
    }
}

}  // namespace

extern "C" bool lfm3_shortconv_runs(const Lfm3ConvRun* runs, uint32_t n_runs, uint32_t dim, uint32_t taps,
                                    const float* w, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !dim || taps < 2 || taps > LFM3_CONV_TAPS_MAX || !w || !slots) return false;
  for (uint32_t r = 0; r < n_runs; r++)
    if (!runs[r].bcx || !runs[r].ring || !runs[r].out || !runs[r].n_tok || runs[r].cur >= slots) return false;
  const uint32_t h = taps - 1, blocks_x = (dim + kThreads - 1) / kThreads;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += LFM3_CONV_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < LFM3_CONV_RUNS_MAX ? n_runs - r0 : LFM3_CONV_RUNS_MAX;
    ConvBatch b{};
    uint32_t max_tok = 0;
    bool all1 = true;
    for (uint32_t i = 0; i < m; i++) {
      b.r[i] = runs[r0 + i];
      if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
      if (b.r[i].n_tok != 1) all1 = false;
    }
    if (all1) {
      const dim3 grid(blocks_x, m);
      switch (taps) {
#define TAPS1(n) \
  case n: conv1_runs_kernel<n><<<grid, kThreads, 0, s>>>(b, dim, w, slots); break;
        TAPS1(2) TAPS1(3) TAPS1(4) TAPS1(5) TAPS1(6) TAPS1(7) TAPS1(8)
#undef TAPS1
        default: return false;
      }
      if (!ok()) return false;
      continue;
    }
    const dim3 grid(blocks_x, (max_tok + kRun - 1) / kRun, m);
    switch (taps) {
#define TAPS(n) \
  case n: conv_runs_kernel<n><<<grid, kThreads, 0, s>>>(b, dim, w); break;
      TAPS(2) TAPS(3) TAPS(4) TAPS(5) TAPS(6) TAPS(7) TAPS(8)
#undef TAPS
      default: return false;
    }
    if (!ok()) return false;
    state_runs_kernel<<<dim3(blocks_x, m), kThreads, 0, s>>>(b, dim, h, slots);
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool lfm3_shortconv(const float* bcx, uint32_t n_tok, uint32_t dim, uint32_t taps, const float* w,
                               float* ring, uint32_t slots, uint32_t cur, float* out, void* stream) {
  const Lfm3ConvRun run = {bcx, ring, out, n_tok, cur};
  return lfm3_shortconv_runs(&run, 1, dim, taps, w, slots, stream);
}

namespace {

constexpr uint32_t kTurnDim = Q4X_QK_HEAD_NARROW;

// a block a row's head: a thread a value, then a thread each Q8_0 block's rounding
__global__ void __launch_bounds__(kTurnDim)
    kv_turn_kernel(uint8_t* kc, uint32_t kv_heads, Q4xRope from, Q4xRope to, const int32_t* bt, uint32_t page_size) {
  __shared__ float x[kTurnDim];
  const uint32_t d = threadIdx.x, head = blockIdx.x % kv_heads, row = blockIdx.x / kv_heads;
  const uint64_t phys_row = bt ? (uint64_t) (uint32_t) bt[row / page_size] * page_size + (row & (page_size - 1u)) : row;
  constexpr uint32_t kBlocks = kTurnDim / Q4X_KV_BLOCK;
  uint8_t* rec = kc + (phys_row * kv_heads + head) * kBlocks * Q4X_KV_BLOCK_BYTES;
  {
    const uint8_t* b = rec + d / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
    const float scale = __half2float(*(const __half*) b);
    x[d] = scale * (float) (int8_t) b[2 + d % Q4X_KV_BLOCK];
  }
  __syncthreads();
  const uint32_t half = from.dim / 2, i = d % half;
  float v = x[d];
  if (d < from.dim && i < from.pairs) {
    float c0, s0, c1, s1;
    rope_cs(from, (float) row, i, &c0, &s0);
    rope_cs(to, (float) row, i, &c1, &s1);
    const float m2 = c0 * c0 + s0 * s0, a = x[i], b = x[i + half];
    const float u0 = (a * c0 + b * s0) / m2, u1 = (b * c0 - a * s0) / m2;  // the rotation undone
    v = d < half ? u0 * c1 - u1 * s1 : u0 * s1 + u1 * c1;
  } else if (d < from.dim) {
    v = x[d] / from.mscale * to.mscale;
  }
  __syncthreads();
  x[d] = v;
  __syncthreads();
  if (d < kBlocks) {
    uint8_t* b = rec + d * Q4X_KV_BLOCK_BYTES;
    const float scale = q8_0_block<Q4X_KV_BLOCK>(x + d * Q4X_KV_BLOCK, 1, b + 2);
    *(__half*) b = __float2half(scale);
  }
}

}  // namespace

extern "C" bool lfm3_kv_turn_paged(void* kc, uint32_t rows, uint32_t kv_heads, uint32_t dim, const Q4xRope* from,
                                   const Q4xRope* to, const int32_t* block_table, uint32_t page_size, void* stream) {
  if (!kc || !from || !to || !kv_heads || dim != kTurnDim || from->dim != to->dim || from->pairs != to->pairs ||
      from->dim > dim || !from->pairs || from->pairs > from->dim / 2)
    return false;
  if (block_table) {
    if (!page_size || (page_size & (page_size - 1u)) != 0) return false;
  } else if (page_size) {
    return false;
  }
  if (!rows) return true;
  const uint64_t blocks = (uint64_t) rows * kv_heads;
  if (blocks > 0xffffffffu) return false;
  kv_turn_kernel<<<(uint32_t) blocks, kTurnDim, 0, st(stream)>>>((uint8_t*) kc, kv_heads, *from, *to,
                                                                 block_table, page_size);
  return ok();
}

extern "C" bool lfm3_kv_turn(void* kc, uint32_t rows, uint32_t kv_heads, uint32_t dim, const Q4xRope* from,
                             const Q4xRope* to, void* stream) {
  return lfm3_kv_turn_paged(kc, rows, kv_heads, dim, from, to, nullptr, 0, stream);
}
