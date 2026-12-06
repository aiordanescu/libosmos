// the recur module's steps (include/osmos/gpu/recur_ops.h), F32: R5-A's reference's math_ops.py
// (jasontitus/dsv41-loop-eval, MIT) - entry_apply, loop_cd, lora_delta - each a row's sums in a fixed order, the
// order src/recur/ref.c sums in
#include "block.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/recur_ops.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kTile = 16;  // mm.h's x16 tile: a 16 x 16 fragment contiguous
constexpr int kEntryScalars = 4; // a row's rms(anchor), rms(s), rms(s / rms(s)) (and a pad: a row 16 bytes)
static_assert(RECUR_RANK_MAX == kThreads, "a rank's values one block's threads");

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
struct EntryPair {  // [s / rms(s), anchor / rms(anchor)] of row t, never stored
  const float *s, *anchor, *scal;
  uint32_t d;
  __device__ float operator()(uint32_t t, uint32_t, uint32_t i) const {
    const float* sc = scal + (uint64_t) t * kEntryScalars;
    return i < d ? s[(uint64_t) t * d + i] / sc[1] : anchor[(uint64_t) t * d + i - d] / sc[0];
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
  *yo = *yo + scale * acc;
}

// a row's rms(anchor), rms(s), rms(s / rms(s)): the reference's _rms, sqrt(mean(x^2) + eps)
__global__ __launch_bounds__(kThreads) void entry_rms_kernel(const float* anchor, const float* s, uint32_t d,
                                                             float* scal) {
  __shared__ float lds[kThreads];
  const float *a = anchor + (uint64_t) blockIdx.x * d, *x = s + (uint64_t) blockIdx.x * d;
  float sa = 0.0f, ss = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) sa = fmaf(a[i], a[i], sa), ss = fmaf(x[i], x[i], ss);
  sa = block_sum<kThreads>(sa, lds), ss = block_sum<kThreads>(ss, lds);
  const float ra = sqrtf(sa / (float) d + RECUR_EPS), rs = sqrtf(ss / (float) d + RECUR_EPS);
  float sn = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float v = x[i] / rs;
    sn = fmaf(v, v, sn);
  }
  sn = block_sum<kThreads>(sn, lds);
  if (threadIdx.x == 0) {
    float* sc = scal + (uint64_t) blockIdx.x * kEntryScalars;
    sc[0] = ra, sc[1] = rs, sc[2] = sqrtf(sn / (float) d + RECUR_EPS), sc[3] = 0.0f;
  }
}

// out = anchor + tanh(gs) (s_hat - anchor) + gm (mid b): row blockIdx.y (token t's stream row % hc)
__global__ void entry_out_kernel(const float* anchor, const float* s, const float* gs, const float* gm, const float* b,
                                 const float* scal, const float* mid, uint32_t hc, uint32_t d, uint32_t rank,
                                 float* out) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x, row = blockIdx.y;
  if (i >= d) return;
  const float* sc = scal + (uint64_t) row * kEntryScalars;
  const float* m = mid + (uint64_t) row * rank;
  float delta = 0.0f;
  for (uint32_t j = 0; j < rank; j++) delta = fmaf(m[j], b[(uint64_t) j * d + i], delta);
  const uint64_t at = (uint64_t) row * d + i, w = (uint64_t) (row % hc) * d + i;
  const float af = anchor[at], ns = s[at] / sc[1], s_hat = ns * (sc[0] / sc[2]);
  out[at] = af + tanhf(gs[w]) * (s_hat - af) + gm[w] * delta;
}

// pushed = fin + omega (fin - ref), out = pushed rms(fin) / rms(pushed): a block a row
__global__ __launch_bounds__(kThreads) void cd_kernel(const float* fin, const float* ref, float omega, uint32_t d,
                                                      float* out) {
  __shared__ float lds[kThreads];
  const uint64_t r0 = (uint64_t) blockIdx.x * d;
  float sf = 0.0f, sp = 0.0f;
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float m = fin[r0 + i], p = m + omega * (m - ref[r0 + i]);
    sf = fmaf(m, m, sf), sp = fmaf(p, p, sp);
  }
  sf = block_sum<kThreads>(sf, lds), sp = block_sum<kThreads>(sp, lds);
  const float k = sqrtf(sf / (float) d + RECUR_EPS) / sqrtf(sp / (float) d + RECUR_EPS);
  for (uint32_t i = threadIdx.x; i < d; i += kThreads) {
    const float m = fin[r0 + i], p = m + omega * (m - ref[r0 + i]);
    out[r0 + i] = p * k;
  }
}

bool rank_ok(uint32_t r) { return r && r <= RECUR_RANK_MAX && !(r & (r - 1)); }

}  // namespace

extern "C" bool recur_lora_add(const RecurLoraDev* l, const float* x, uint32_t xs, const void* x16, uint32_t n, float* mid,
                             float* y, uint32_t ys, void* stream) {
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

extern "C" uint64_t recur_entry_r5a_scratch(uint64_t rows, uint32_t rank) { return rows * (kEntryScalars + rank); }

extern "C" bool recur_entry_r5a(const float* anchor, const float* s, const float* gs, const float* gm, const float* a,
                               const float* b, uint32_t hc, uint32_t d, uint32_t rank, uint32_t n, float* scratch,
                               float* out, void* stream) {
  if (!anchor || !s || !gs || !gm || !a || !b || !hc || !d || !rank_ok(rank) || !n || !scratch || !out) return false;
  const uint32_t rows = n * hc;
  float *scal = scratch, *mid = scratch + (uint64_t) rows * kEntryScalars;
  entry_rms_kernel<<<rows, kThreads, 0, st(stream)>>>(anchor, s, d, scal);
  lowrank_mid_kernel<<<dim3(rows, 1), kThreads, 0, st(stream)>>>(EntryPair{s, anchor, scal, d}, a, 2 * d, rank, 1,
                                                                 mid);
  entry_out_kernel<<<dim3(grid(d), rows), kThreads, 0, st(stream)>>>(anchor, s, gs, gm, b, scal, mid, hc, d, rank, out);
  return ok();
}

extern "C" bool recur_cd(const float* fin, const float* ref, float omega, uint64_t rows, uint32_t d, float* out,
                            void* stream) {
  if (!fin || !ref || !rows || !d || !out || rows > UINT32_MAX) return false;
  cd_kernel<<<(unsigned) rows, kThreads, 0, st(stream)>>>(fin, ref, omega, d, out);
  return ok();
}
