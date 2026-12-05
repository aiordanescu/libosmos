// Qwen3.8-Flash-Next's MTP head's own ops (include/osmos/gpu/q4x_ops.h): a draft's greatest token and its
// probability, the eh_proj input's join, F32
#include <climits>

#include "block.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::st;
using launches::ok;

constexpr int kTopThreads = 1024;  // one block a row: 248,320 logits, ~243 a thread
constexpr int kTopSplit = 32;      // 32 blocks x 32 threads = 1024 threads (exact top_kernel sum order across CUs)
constexpr int kTopWave = 32;
constexpr int kThreads = 256;

struct alignas(16) TopRowScratch {
  float pv[kTopSplit];
  int32_t pi[kTopSplit];
  float bv;
  int32_t bi;
  float tsum[kTopThreads];
};


// a thread's logits strided: the greatest (the lowest id among equals), the block's; then exp(x - max) summed a
// thread, then the block's tree
__global__ __launch_bounds__(kTopThreads) void top_kernel(const float* logits, uint32_t n, uint32_t stride,
                                                          int32_t* id, float* p) {
  __shared__ float lds[kTopThreads];
  const float* l = logits + (uint64_t) blockIdx.x * stride;
  __shared__ int ldi[kTopThreads];
  float bv = -INFINITY;
  int bi = INT_MAX;
  for (uint32_t i = threadIdx.x; i < n; i += kTopThreads)
    if (l[i] > bv) bv = l[i], bi = (int) i;
  const int best = block_argmax<kTopThreads>(&bv, bi, lds, ldi);
  if (!p) {
    if (!threadIdx.x) id[blockIdx.x] = best;
    return;
  }
  float sum = 0;
  for (uint32_t i = threadIdx.x; i < n; i += kTopThreads) sum += expf(l[i] - bv);
  sum = block_sum<kTopThreads>(sum, lds);
  if (!threadIdx.x) id[blockIdx.x] = best, p[blockIdx.x] = 1.0f / sum;
}

__global__ __launch_bounds__(kThreads) void top_max_part_kernel(const float* logits, uint32_t n, uint32_t stride,
                                                                TopRowScratch* sc) {
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t r = blockIdx.x, b = blockIdx.y;
  const float* l = logits + (uint64_t) r * stride;
  const uint32_t per = (n + kTopSplit - 1) / kTopSplit;
  const uint32_t lo = b * per < n ? b * per : n;
  const uint32_t hi = lo + per < n ? lo + per : n;
  float bv = -INFINITY;
  int bi = INT_MAX;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kThreads)
    if (l[i] > bv) bv = l[i], bi = (int) i;
  const int best = block_argmax<kThreads>(&bv, bi, lds, ldi);
  if (!threadIdx.x) sc[r].pv[b] = bv, sc[r].pi[b] = best;
}

__global__ __launch_bounds__(kTopSplit) void top_max_merge_kernel(TopRowScratch* sc, int32_t* id, bool write_id) {
  __shared__ float lds[kTopSplit];
  __shared__ int ldi[kTopSplit];
  const uint32_t r = blockIdx.x;
  float bv = sc[r].pv[threadIdx.x];
  const int best = block_argmax<kTopSplit>(&bv, sc[r].pi[threadIdx.x], lds, ldi);
  if (!threadIdx.x) {
    sc[r].bv = bv, sc[r].bi = best;
    if (write_id) id[r] = best;
  }
}

__global__ __launch_bounds__(kTopWave) void top_sum_part_kernel(const float* logits, uint32_t n, uint32_t stride,
                                                                TopRowScratch* sc) {
  const uint32_t r = blockIdx.x, g = blockIdx.y * kTopWave + threadIdx.x;
  const float* l = logits + (uint64_t) r * stride;
  const float bv = sc[r].bv;
  float sum = 0.0f;
  for (uint32_t i = g; i < n; i += kTopThreads) sum += expf(l[i] - bv);
  sc[r].tsum[g] = sum;
}

__global__ __launch_bounds__(kTopThreads / 2) void top_sum_merge_kernel(const TopRowScratch* sc, int32_t* id, float* p) {
  __shared__ float lds[kTopThreads / 2];
  const uint32_t r = blockIdx.x, t = threadIdx.x;
  const float s = sc[r].tsum[t] + sc[r].tsum[t + kTopThreads / 2];
  const float sum = block_sum<kTopThreads / 2>(s, lds);
  if (!t) id[r] = sc[r].bi, p[r] = 1.0f / sum;
}

__global__ void join_kernel(const float* e, const float* h, uint32_t n_tok, uint32_t hc, uint32_t dim, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x, row = 2ull * dim;
  if (i >= (uint64_t) n_tok * hc * row) return;
  const uint64_t ts = i / row, d = i % row, t = ts / hc;  // ts: the token's stream
  out[i] = d < dim ? e[t * dim + d] : h[ts * dim + (d - dim)];
}

}  // namespace

extern "C" bool q4x_top(const float* logits, uint32_t n, uint32_t rows, uint32_t stride, int32_t* id, float* p,
                        void* stream) {
  if (!logits || !n || n > (uint32_t) INT_MAX || !rows || (rows > 1 && stride < n) || !id) return false;
  top_kernel<<<rows, kTopThreads, 0, st(stream)>>>(logits, n, stride, id, p);
  return ok();
}

extern "C" uint64_t q4x_top_scratch(uint32_t rows) { return (uint64_t) (rows ? rows : 1) * sizeof(TopRowScratch); }

extern "C" bool q4x_top_fast(const float* logits, uint32_t n, uint32_t rows, uint32_t stride, int32_t* id, float* p,
                             void* scratch, void* stream) {
  if (!logits || !n || n > (uint32_t) INT_MAX || !rows || (rows > 1 && stride < n) || !id) return false;
  const hipStream_t ss = st(stream);
  if (!scratch || rows >= 32 || n < 4096) {
    top_kernel<<<rows, kTopThreads, 0, ss>>>(logits, n, stride, id, p);
    return ok();
  }
  auto* sc = (TopRowScratch*) scratch;
  top_max_part_kernel<<<dim3(rows, kTopSplit), kThreads, 0, ss>>>(logits, n, stride, sc);
  if (!ok()) return false;
  top_max_merge_kernel<<<rows, kTopSplit, 0, ss>>>(sc, id, !p);
  if (!ok()) return false;
  if (!p) return true;
  top_sum_part_kernel<<<dim3(rows, kTopSplit), kTopWave, 0, ss>>>(logits, n, stride, sc);
  if (!ok()) return false;
  top_sum_merge_kernel<<<rows, kTopThreads / 2, 0, ss>>>(sc, id, p);
  return ok();
}

extern "C" bool q4x_join(const float* e, const float* h, uint32_t n_tok, uint32_t hc, uint32_t dim, float* out,
                         void* stream) {
  if (!e || !h || !out || !n_tok || !hc || !dim) return false;
  const uint64_t n = (uint64_t) n_tok * hc * 2 * dim;
  join_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(e, h, n_tok, hc, dim, out);
  return ok();
}
