// the loop's LoRA add and LoopCD-Hidden (include/osmos/gpu/recur_base_ops.h): #93's kernels/ds4_loop.hip (lora_delta,
// loop_cd of jasontitus/dsv41-loop-eval's math_ops.py, MIT) without its R5-A entry, renamed - M1's kernels/recur.hip
// replaces this file
#include "block.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/recur_base_ops.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kTile = 16;  // mm.h's x16 tile: a 16 x 16 fragment contiguous
static_assert(RECUR_LORA_RANK_MAX == kThreads, "a rank's values one block's threads");

// a row's input value i: a low-rank product's x, wherever it is
struct RowsF32 {  // row t at x + t xs, group g's at g in
  const float* x;
  uint32_t xs, in;
  __device__ float operator()(uint32_t t, uint32_t g, uint32_t i) const {
    return x[(uint64_t) t * xs + (uint64_t) g * in + i];
  }
};
struct RowsX16 {  // mm.h's tiled f16: token t's column c at (t / 16) 16 xts + (c / 16) 256 + (t % 16) 16 + c % 16
  const _Float16* x;
  uint32_t xts, in;
  __device__ float operator()(uint32_t t, uint32_t g, uint32_t i) const {
    const uint32_t c = g * in + i;
    return (float) x[(uint64_t) (t / kTile) * kTile * xts + (uint64_t) (c / kTile) * kTile * kTile +
                     (t % kTile) * kTile + c % kTile];
  }
};

// mid[t][g][j] = sum over i of x(t, g, i) a_g[i][j]: thread j of part p sums i = p, p + parts, ... (a warp's loads of
// a: whole rows of it), then thread j sums the parts in order
template <class X>
__global__ __launch_bounds__(kThreads) void lowrank_mid_kernel(X x, const float* a, uint32_t in, uint32_t rank,
                                                               uint32_t groups, float* mid) {
  __shared__ float part[kThreads];
  const uint32_t t = blockIdx.x, g = blockIdx.y, parts = kThreads / rank;
  const uint32_t j = threadIdx.x % rank, p = threadIdx.x / rank;
  const float* ag = a + (uint64_t) g * in * rank;
  float acc = 0.0f;
  for (uint32_t i = p; i < in; i += parts) acc = fmaf(x(t, g, i), ag[(uint64_t) i * rank + j], acc);
  part[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x < rank) {
    float s = 0.0f;
    for (uint32_t q = 0; q < parts; q++) s += part[q * rank + threadIdx.x];
    mid[((uint64_t) t * groups + g) * rank + threadIdx.x] = s;
  }
}

// y[t][g out + o] += scale sum over j (in order) of mid[t][g][j] b_g[j][o]
__global__ void lowrank_add_kernel(const float* mid, const float* b, uint32_t rank, uint32_t out, uint32_t groups,
                                   float scale, float* y, uint32_t ys) {
  const uint32_t o = blockIdx.x * kThreads + threadIdx.x, t = blockIdx.y, g = blockIdx.z;
  if (o >= out) return;
  const float* m = mid + ((uint64_t) t * groups + g) * rank;
  const float* bg = b + (uint64_t) g * rank * out;
  float acc = 0.0f;
  for (uint32_t j = 0; j < rank; j++) acc = fmaf(m[j], bg[(uint64_t) j * out + o], acc);
  float* yo = y + (uint64_t) t * ys + (uint64_t) g * out + o;
#ifdef RECUR_BREAK_FOR_TEST
  *yo = *yo + acc; /* deliberately wrong (the parity tests must see it): the scale left out */
#else
  *yo = *yo + scale * acc;
#endif
}

__device__ inline float cd_push(float m, float r, float omega) {
#ifdef RECUR_BREAK_FOR_TEST
  return m - omega * (m - r); /* deliberately wrong: omega's sign flipped */
#else
  return m + omega * (m - r);
#endif
}

// pushed = fin + omega (fin - ref), out = pushed rms(fin) / rms(pushed): a block a row
__global__ __launch_bounds__(kThreads) void cd_kernel(const float* fin, const float* ref, float omega, uint32_t d,
                                                      float* out) {
  __shared__ float lds[kThreads];
  const uint64_t r0 = (uint64_t) blockIdx.x * d;
  float sf = 0.0f, sp = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float m = fin[r0 + i], p = cd_push(m, ref[r0 + i], omega);
    sf = fmaf(m, m, sf), sp = fmaf(p, p, sp);
  }
  sf = block_sum<kThreads>(sf, lds), sp = block_sum<kThreads>(sp, lds);
  const float k = sqrtf(sf / (float) d + RECUR_CD_EPS) / sqrtf(sp / (float) d + RECUR_CD_EPS);
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float m = fin[r0 + i], p = cd_push(m, ref[r0 + i], omega);
    out[r0 + i] = p * k;
  }
}

bool rank_ok(uint32_t r) { return r && r <= RECUR_LORA_RANK_MAX && !(r & (r - 1)); }

}  // namespace

extern "C" bool recur_lora_add(const RecurLoraDev* l, const float* x, uint32_t xs, const void* x16, uint32_t n,
                               float* mid, float* y, uint32_t ys, void* stream) {
  if (!l || !l->a || !l->b || !rank_ok(l->rank) || !l->in || !l->out || !l->groups || !n || !mid || !y ||
      (!x && !x16) || (!x16 && xs < l->groups * l->in) || ys < l->groups * l->out)
    return false;
  const dim3 rows(n, l->groups);
  if (x)
    lowrank_mid_kernel<<<rows, kThreads, 0, st(stream)>>>(RowsF32{x, xs, l->in}, l->a, l->in, l->rank, l->groups, mid);
  else {
    const uint32_t xts = l->groups * l->in;
    if (xts % kTile) return false;
    lowrank_mid_kernel<<<rows, kThreads, 0, st(stream)>>>(RowsX16{(const _Float16*) x16, xts, l->in}, l->a, l->in,
                                                          l->rank, l->groups, mid);
  }
  lowrank_add_kernel<<<dim3(grid(l->out), n, l->groups), kThreads, 0, st(stream)>>>(mid, l->b, l->rank, l->out,
                                                                                     l->groups, l->scale, y, ys);
  return ok();
}

extern "C" bool recur_cd(const float* fin, const float* ref, float omega, uint64_t rows, uint32_t d, float* out,
                         void* stream) {
  if (!fin || !ref || !rows || !d || !out || rows > UINT32_MAX) return false;
  cd_kernel<<<(unsigned) rows, kThreads, 0, st(stream)>>>(fin, ref, omega, d, out);
  return ok();
}
