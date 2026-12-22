// Hyper-connection ops (include/osmos/gpu/ops.h): split from ops.hip.
#include <cmath>
#include "port.h"

#include "block.h"
#include "lane.h"
#include "launch.h"
#include "q8_round.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr int kWave = 32;
constexpr int kWide = 1024;  // the hc pre-norm's block: a token's whole stream (4 x 5,120) in one block's reach
constexpr int kHcParts = OPS_HC_PARTS;  // the hc mixes' dots, each split in OPS_HC_PARTS fixed parts
constexpr int kHcAhead = 16;            // hc_dot_few's loads in flight a thread

static uint32_t tiles(uint32_t n) { return (n + mm::kTile - 1) / mm::kTile * mm::kTile; }  // n to a whole x16 tile

// the hc mixes' dots and the stream's sum of squares, a block a part of 64 tokens: block (p, tt) the part p of every
// row r's dot with each token's stream (r = nm: the stream with itself), into partial[t][r][p] - fn's part read once
// for the tokens, staged with theirs a step at a time; each a sum over the part in order (fmaf), whatever the tile
constexpr int kHcTok = 64, kHcStep = 32, kHcLanes = kThreads / kHcTok;  // a thread's token, its rows r = lane + 4 j
template <uint32_t hc>
__global__ __launch_bounds__(kThreads) void hc_dot_kernel(const float* fn, const float* h, uint32_t n_tok,
                                                          uint32_t len, float* partial) {
  constexpr uint32_t nm = (2 + hc) * hc, rows = nm + 1, per = (rows + kHcLanes - 1) / kHcLanes;
  __shared__ float hs[kHcTok][kHcStep + 1], fs[rows][kHcStep];
  const uint32_t p = blockIdx.x, seg = len / kHcParts;
  const uint32_t tok = threadIdx.x % kHcTok, lane = threadIdx.x / kHcTok;
  for (uint32_t t0 = blockIdx.y * kHcTok; t0 < n_tok; t0 += gridDim.y * kHcTok) {
    float acc[per] = {};
    for (uint32_t i0 = 0; i0 < seg; i0 += kHcStep) {
      __syncthreads();
      for (uint32_t j = threadIdx.x; j < kHcTok * kHcStep; j += kThreads) {
        const uint32_t tt = j / kHcStep, ii = j % kHcStep;
        hs[tt][ii] = t0 + tt < n_tok && i0 + ii < seg ? h[(uint64_t) (t0 + tt) * len + p * seg + i0 + ii] : 0;
      }
      for (uint32_t j = threadIdx.x; j < nm * kHcStep; j += kThreads) {
        const uint32_t r = j / kHcStep, ii = j % kHcStep;
        fs[r][ii] = i0 + ii < seg ? fn[(uint64_t) r * len + p * seg + i0 + ii] : 0;
      }
      __syncthreads();
      for (int ii = 0; ii < kHcStep; ii++) {
        const float x = hs[tok][ii];
#pragma unroll
        for (uint32_t j = 0; j < per; j++) {
          const uint32_t r = lane + kHcLanes * j;
          if (r < nm) acc[j] = fmaf(fs[r][ii], x, acc[j]);
          else if (r == nm) acc[j] = fmaf(x, x, acc[j]);
        }
      }
    }
    if (t0 + tok < n_tok) {
      for (uint32_t j = 0; j < per; j++) {
        const uint32_t r = lane + kHcLanes * j;
        if (r < rows) partial[((uint64_t) (t0 + tok) * rows + r) * kHcParts + p] = acc[j];
      }
    }
  }
}

// the same sums, a thread a (row, part, token): fewer tokens than a tile (decode) - fn read from the cache, every sum
// the tiled kernel's, in its order, so the same bits
__global__ void hc_dot_few_kernel(const float* fn, const float* h, uint32_t nm, uint32_t len, float* partial) {
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, seg = len / kHcParts;
  if (j >= (nm + 1) * kHcParts) return;
  const uint32_t r = j / kHcParts, p = j % kHcParts;
  const float* x = h + (uint64_t) t * len + p * seg;
  const float* w = fn + (uint64_t) r * len + p * seg;
  const float* a = r < nm ? w : x;  // the norm's row: x with itself
  float acc = 0;
  uint32_t i = 0;
  for (; i + kHcAhead <= seg; i += kHcAhead) {  // kHcAhead loads in flight, then their FMAs in order
    float av[kHcAhead], xv[kHcAhead];
#pragma unroll
    for (int u = 0; u < kHcAhead; u++) av[u] = a[i + u], xv[u] = x[i + u];
#pragma unroll
    for (int u = 0; u < kHcAhead; u++) acc = fmaf(av[u], xv[u], acc);
  }
  for (; i < seg; i++) acc = fmaf(a[i], x[i], acc);
  partial[((uint64_t) t * (nm + 1) + r) * kHcParts + p] = acc;
}

// hc a template argument: the mixes and the Sinkhorn matrix in registers (indexed by a runtime hc they spill). token
// t's mixes by the whole block (every thread enters: a block barrier inside): its threads a row's parts each, in
// order, then wave 0 the rest - hc_mix_kernel's block is that wave, hc_mix_pre_rms_kernel's a wide one
template <uint32_t hc>
__device__ void hc_mix_token(uint32_t t, const float* partial, const float* scale, const float* base, uint32_t dim,
                             float eps, float hc_eps, uint32_t iters, float* pre, float* post, float* comb,
                             float* rows) {
  const uint32_t n = hc * dim, nm = (2 + hc) * hc, tid = threadIdx.x;
  const float* pt = partial + (uint64_t) t * (nm + 1) * kHcParts;
  for (uint32_t i = tid; i <= nm; i += blockDim.x) {  // a thread a row: its parts, in order
    float s = 0;
    for (int p = 0; p < kHcParts; p++) s += pt[i * kHcParts + p];
    rows[i] = s;
  }
  __syncthreads();
  if (tid >= (uint32_t) kWave) return;
  auto whole = [&](uint32_t r) { return rows[r]; };
  const float r = 1.0f / sqrtf(whole(nm) / (float) n + eps);
  if constexpr (hc * hc <= kWave) {  // a lane an entry: each sum the serial one's, in its order, through shuffles
    const uint32_t lane = tid, i = lane / hc, j = lane % hc;
    if (lane < hc) pre[t * hc + lane] = sigmoid(whole(lane) * r * scale[0] + base[lane]) + hc_eps;
    else if (lane < 2 * hc)
      post[t * hc + lane - hc] = 2.0f * sigmoid(whole(lane) * r * scale[1] + base[lane]);
    const bool live = lane < hc * hc;
    float c = live ? whole(2 * hc + lane) * r * scale[2] + base[2 * hc + lane] : 0.0f;
    auto at = [&](float v, uint32_t a) { return __shfl(v, (int) (a % kWave), kWave); };
    float mx = -INFINITY;
    for (uint32_t k = 0; k < hc; k++) mx = fmaxf(mx, at(c, i * hc + k));
    const float e = expf(c - mx);
    float sum = 0;
    for (uint32_t k = 0; k < hc; k++) sum += at(e, i * hc + k);
    c = e / sum + hc_eps;
    for (uint32_t it = 0; it < iters; it++) {
      if (it > 0) {
        float rs = 0;
        for (uint32_t k = 0; k < hc; k++) rs += at(c, i * hc + k);
        c = c / (rs + hc_eps);
      }
      float cs = 0;
      for (uint32_t k = 0; k < hc; k++) cs += at(c, k * hc + j);
      c = c / (cs + hc_eps);
    }
    if (live) comb[(t * hc + i) * hc + j] = c;
    return;
  }
  __shared__ float m[hc * hc > kWave ? (2 + hc) * hc : 1];
  __shared__ float c[hc * hc > kWave ? hc : 1][hc * hc > kWave ? hc : 1];
  if (tid != 0) return;
  for (uint32_t i = 0; i < nm; i++) m[i] = whole(i) * r;
  for (uint32_t i = 0; i < hc; i++) {
    pre[t * hc + i] = sigmoid(m[i] * scale[0] + base[i]) + hc_eps;
    post[t * hc + i] = 2.0f * sigmoid(m[hc + i] * scale[1] + base[hc + i]);
  }
  for (uint32_t i = 0; i < hc; i++) {
    float mx = -INFINITY;
    for (uint32_t j = 0; j < hc; j++) {
      c[i][j] = m[2 * hc + i * hc + j] * scale[2] + base[2 * hc + i * hc + j];
      mx = fmaxf(mx, c[i][j]);
    }
    float s = 0;
    for (uint32_t j = 0; j < hc; j++) s += (c[i][j] = expf(c[i][j] - mx));
    for (uint32_t j = 0; j < hc; j++) c[i][j] = c[i][j] / s + hc_eps;
  }
  for (uint32_t it = 0; it < iters; it++) {
    if (it > 0)
      for (uint32_t i = 0; i < hc; i++) {
        float s = 0;
        for (uint32_t j = 0; j < hc; j++) s += c[i][j];
        for (uint32_t j = 0; j < hc; j++) c[i][j] = c[i][j] / (s + hc_eps);
      }
    for (uint32_t j = 0; j < hc; j++) {
      float s = 0;
      for (uint32_t i = 0; i < hc; i++) s += c[i][j];
      for (uint32_t i = 0; i < hc; i++) c[i][j] = c[i][j] / (s + hc_eps);
    }
  }
  for (uint32_t i = 0; i < hc; i++)
    for (uint32_t j = 0; j < hc; j++) comb[(t * hc + i) * hc + j] = c[i][j];
}

template <uint32_t hc>
__global__ void hc_mix_kernel(const float* partial, const float* scale, const float* base, uint32_t dim, float eps,
                              float hc_eps, uint32_t iters, float* pre, float* post, float* comb) {
  __shared__ float rows[(2 + OPS_MAX_HC) * OPS_MAX_HC + 1];
  hc_mix_token<hc>(blockIdx.x, partial, scale, base, dim, eps, hc_eps, iters, pre, post, comb, rows);
}

// x16 (when not NULL): the result as mm_x16 would put it, rows n .. a whole tile zero (a block each, past n). block
// t's: token t's, a kWide block's
// q8 (when not NULL): x as q8_round would put it (lane.h's int8 contract: a block of 32 its wave - a kWide block's
// thread d % kWide holds value d, so a wave a block, lane i its value i, as q8.h's round_kernel), q8d its scales
__device__ void hc_pre_rms_token(uint32_t t, const float* h, const float* pre, uint32_t hc, uint32_t dim,
                                 const float* w, float eps, float* x, uint32_t n_tok, _Float16* x16,
                                 int32_t* overflow, float* lds, int8_t* q8 = nullptr, float* q8d = nullptr) {
  if (t >= n_tok) {  // a pad row of x16's last tile
    for (uint32_t d = threadIdx.x; d < dim; d += kWide) mm::x16_put(x16, t, d, dim, 0.0f, overflow);
    return;
  }
  const float* ht = h + (uint64_t) t * hc * dim;
  float* xt = x + (uint64_t) t * dim;
  __shared__ float pk[OPS_MAX_HC];
  if (threadIdx.x < hc) pk[threadIdx.x] = pre[t * hc + threadIdx.x];
  __syncthreads();
  float ss = 0;
  constexpr uint32_t kPreRegs = 8;  // covers dim <= 8192 at kWide == 1024 without DRAM write+reload of xt
  if (dim <= kPreRegs * kWide) {
    float reg[kPreRegs];
#pragma unroll
    for (uint32_t j = 0; j < kPreRegs; j++) {
      const uint32_t d = threadIdx.x + j * kWide;
      if (d < dim) {
        float v = pk[0] * ht[d];
        for (uint32_t k = 1; k < hc; k++) v += pk[k] * ht[(uint64_t) k * dim + d];
        reg[j] = v;
        ss += v * v;
      }
    }
    const float r = 1.0f / sqrtf(block_sum<kWide>(ss, lds) / (float) dim + eps);
#pragma unroll
    for (uint32_t j = 0; j < kPreRegs; j++) {
      const uint32_t d = threadIdx.x + j * kWide;
      if (d < dim) {
        const float v = (reg[j] * r) * w[d];
        xt[d] = v;
        if (x16) mm::x16_put(x16, t, d, dim, v, overflow);
        if (q8)
          q8r::wave_round(v, (int) (d & 31u), q8 + (uint64_t) t * dim + (d & ~31u),
                          q8d + (uint64_t) t * (dim / LANE_Q8_VALUES) + d / LANE_Q8_VALUES);
      }
    }
    return;
  }
  for (uint32_t d = threadIdx.x; d < dim; d += kWide) {
    float v = pk[0] * ht[d];
    for (uint32_t k = 1; k < hc; k++) v += pk[k] * ht[(uint64_t) k * dim + d];
    xt[d] = v;
    ss += v * v;
  }
  const float r = 1.0f / sqrtf(block_sum<kWide>(ss, lds) / (float) dim + eps);
  for (uint32_t d = threadIdx.x; d < dim; d += kWide) {
    const float v = (xt[d] * r) * w[d];
    xt[d] = v;
    if (x16) mm::x16_put(x16, t, d, dim, v, overflow);
    if (q8)
      q8r::wave_round(v, (int) (d & 31u), q8 + (uint64_t) t * dim + (d & ~31u),
                      q8d + (uint64_t) t * (dim / LANE_Q8_VALUES) + d / LANE_Q8_VALUES);
  }
}

__global__ __launch_bounds__(kWide) void hc_pre_rms_kernel(const float* h, const float* pre, uint32_t hc, uint32_t dim,
                                                            const float* w, float eps, float* x, uint32_t n_tok,
                                                            _Float16* x16, int32_t* overflow) {
  __shared__ float lds[kWide];
  hc_pre_rms_token(blockIdx.x, h, pre, hc, dim, w, eps, x, n_tok, x16, overflow, lds);
}

// the next mixes and the pre-norm in one launch: token t's hc_mix_token, then (the block past it) its
// hc_pre_rms_token - the two don't depend on each other (the norm's pre is a mix before), the barrier only for a
// caller whose pre is the mix's own
template <uint32_t hc>
__global__ __launch_bounds__(kWide) void hc_mix_pre_rms_kernel(const float* partial, const float* scale,
                                                                const float* base, float eps, float hc_eps,
                                                                uint32_t iters, float* mpre, float* post, float* comb,
                                                                const float* h, const float* pre, uint32_t dim,
                                                                const float* w, float* x, uint32_t n_tok,
                                                                _Float16* x16, int32_t* overflow, int8_t* q8,
                                                                float* q8d) {
  __shared__ float rows[(2 + OPS_MAX_HC) * OPS_MAX_HC + 1];
  __shared__ float lds[kWide];
  const uint32_t t = blockIdx.x;
  if (t < n_tok) hc_mix_token<hc>(t, partial, scale, base, dim, eps, hc_eps, iters, mpre, post, comb, rows);
  __syncthreads();
  hc_pre_rms_token(t, h, pre, hc, dim, w, eps, x, n_tok, x16, overflow, lds, t < n_tok ? q8 : nullptr, q8d);
}

__global__ void hc_pre_kernel(const float* h, const float* pre, uint32_t hc, uint32_t dim, uint32_t n_tok, float* x) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint32_t d = i % dim, t = (uint32_t) (i / dim);
  const float* ht = h + (uint64_t) t * hc * dim + d;
  float v = pre[t * hc] * ht[0];
  for (uint32_t k = 1; k < hc; k++) v += pre[t * hc + k] * ht[(uint64_t) k * dim];
  x[(uint64_t) t * dim + d] = v;
}

__global__ void hc_mean_kernel(const float* h, uint32_t hc, uint32_t dim, uint32_t n_tok, float* out,
                               uint32_t out_stride) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint32_t d = i % dim, t = (uint32_t) (i / dim);
  const float* ht = h + (uint64_t) t * hc * dim + d;
  float s = ht[0];
  for (uint32_t k = 1; k < hc; k++) s += ht[(uint64_t) k * dim];
  out[(uint64_t) t * out_stride + d] = s / (float) hc;
}

// a thread a (token, d): the hc streams' values at d read once for its hc outputs, each the sum of a thread an
// output, in its order - the same bits (hc a template argument: the streams' values in registers)
template <uint32_t hc>
__global__ void hc_post_kernel(const float* y, const float* res, const float* post, const float* comb, uint32_t dim,
                               uint32_t n_tok, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint32_t d = i % dim, t = (uint32_t) (i / dim);
  const float* rt = res + (uint64_t) t * hc * dim + d;
  const float* ct = comb + t * hc * hc;
  float r[hc];
  for (uint32_t k = 0; k < hc; k++) r[k] = rt[(uint64_t) k * dim];
  const float yv = y[(uint64_t) t * dim + d];
  float* ot = out + (uint64_t) t * hc * dim + d;
  for (uint32_t j = 0; j < hc; j++) {
    float s = ct[j] * r[0];
    for (uint32_t k = 1; k < hc; k++) s += ct[k * hc + j] * r[k];
    ot[(uint64_t) j * dim] = post[t * hc + j] * yv + s;
  }
}

// hc_post then hc_dot_few on its output, a block a (part, token): the part's values as hc_post_kernel's thread
// computes each (its sums in its order), written and kept in LDS, then a thread a row's dot over them in
// hc_dot_few_kernel's order - both kernels' bits
template <uint32_t hc>
__global__ void hc_post_dot_kernel(const float* y, const float* res, const float* post, const float* comb,
                                   uint32_t dim, float* out, const float* fn, float* partial) {
  extern __shared__ float xs[];
  const uint32_t p = blockIdx.x, t = blockIdx.y, len = hc * dim, seg = len / kHcParts, nm = (2 + hc) * hc;
  const float* ct = comb + t * hc * hc;
  for (uint32_t i = threadIdx.x; i < seg; i += blockDim.x) {
    const uint32_t at = p * seg + i, j = at / dim, d = at % dim;
    const float* rt = res + (uint64_t) t * len + d;
    float s = ct[j] * rt[0];
    for (uint32_t k = 1; k < hc; k++) s += ct[k * hc + j] * rt[(uint64_t) k * dim];
    const float v = post[t * hc + j] * y[(uint64_t) t * dim + d] + s;
    out[(uint64_t) t * len + at] = v;
    xs[i] = v;
  }
  __syncthreads();
  for (uint32_t r = threadIdx.x; r <= nm; r += blockDim.x) {
    const float* a = r < nm ? fn + (uint64_t) r * len + p * seg : xs;  // the norm's row: x with itself
    float acc = 0;
    uint32_t i = 0;
    for (; i + kHcAhead <= seg; i += kHcAhead) {  // hc_dot_few_kernel's: loads in flight, then the FMAs in order
      float av[kHcAhead];
#pragma unroll
      for (int u = 0; u < kHcAhead; u++) av[u] = a[i + u];
#pragma unroll
      for (int u = 0; u < kHcAhead; u++) acc = fmaf(av[u], xs[i + u], acc);
    }
    for (; i < seg; i++) acc = fmaf(a[i], xs[i], acc);
    partial[((uint64_t) t * (nm + 1) + r) * kHcParts + p] = acc;
  }
}

}  // namespace

extern "C" bool ops_hc_dot(const float* fn, const float* h, uint32_t hc, uint32_t dim, uint32_t n_tok, float* partial,
                           void* stream) {
  if (!fn || !h || !partial || !hc || hc > OPS_MAX_HC || !dim || !n_tok || (uint64_t) hc * dim > UINT32_MAX)
    return false;
  const uint32_t len = hc * dim;
  if (len % kHcParts) return false;
  const hipStream_t s = st(stream);
  if (n_tok < (uint32_t) kHcTok) {  // not a tile's worth of tokens: a thread a sum
    const uint32_t sums = ((2 + hc) * hc + 1) * kHcParts;
    hc_dot_few_kernel<<<dim3((sums + kWave - 1) / kWave, n_tok), kWave, 0, s>>>(fn, h, (2 + hc) * hc, len, partial);
    return ok();
  }
  const dim3 grid(kHcParts, launches::grid_y((n_tok + kHcTok - 1) / kHcTok));
  switch (hc) {
#define HC_DOT(n) \
  case n:         \
    hc_dot_kernel<n><<<grid, kThreads, 0, s>>>(fn, h, n_tok, len, partial); \
    break;
    HC_DOT(1) HC_DOT(2) HC_DOT(3) HC_DOT(4) HC_DOT(5) HC_DOT(6) HC_DOT(7) HC_DOT(8)
#undef HC_DOT
  }
  return ok();
}

extern "C" bool ops_hc_mix(const float* partial, const float* scale, const float* base, uint32_t hc, uint32_t dim,
                           float eps, float hc_eps, uint32_t iters, uint32_t n_tok, float* pre, float* post,
                           float* comb, void* stream) {
  if (!partial || !scale || !base || !pre || !post || !comb || !hc || hc > OPS_MAX_HC || !dim || !iters || !n_tok ||
      !launches::eps_ok(eps) || !launches::eps_ok(hc_eps))
    return false;
  static_assert(OPS_MAX_HC == 8, "hc_mix instantiates 1 .. 8");
  const hipStream_t s = st(stream);
  switch (hc) {
#define HC_MIX(n) \
  case n:                                                                                                    \
    hc_mix_kernel<n><<<n_tok, kWave, 0, s>>>(partial, scale, base, dim, eps, hc_eps, iters, pre, post, comb);    \
    break;
    HC_MIX(1) HC_MIX(2) HC_MIX(3) HC_MIX(4) HC_MIX(5) HC_MIX(6) HC_MIX(7) HC_MIX(8)
#undef HC_MIX
    default: return false;
  }
  return ok();
}

extern "C" bool ops_hc_pre_rms(const float* h, const float* pre, uint32_t hc, uint32_t dim, const float* w, float eps,
                               uint32_t n_tok, float* x, void* stream) {
  if (!h || !pre || !w || !x || !hc || hc > OPS_MAX_HC || !dim || !n_tok || !launches::eps_ok(eps)) return false;
  hc_pre_rms_kernel<<<n_tok, kWide, 0, st(stream)>>>(h, pre, hc, dim, w, eps, x, n_tok, nullptr, nullptr);
  return ok();
}

extern "C" bool ops_hc_pre_rms_x16(const float* h, const float* pre, uint32_t hc, uint32_t dim, const float* w,
                                   float eps, uint32_t n_tok, float* x, void* x16, int32_t* overflow, void* stream) {
  if (!h || !pre || !w || !x || !hc || hc > OPS_MAX_HC || !dim || dim % mm::kTile || !n_tok || n_tok > MM_MAX_TOKENS ||
      !x16 || !overflow || !launches::eps_ok(eps))
    return false;
  hc_pre_rms_kernel<<<tiles(n_tok), kWide, 0, st(stream)>>>(h, pre, hc, dim, w, eps, x, n_tok, (_Float16*) x16,
                                                             overflow);
  return ok();
}

extern "C" bool ops_hc_pre(const float* h, const float* pre, uint32_t hc, uint32_t dim, uint32_t n_tok, float* x,
                           void* stream) {
  if (!h || !pre || !x || !hc || !dim || !n_tok) return false;
  hc_pre_kernel<<<grid((uint64_t) n_tok * dim), kThreads, 0, st(stream)>>>(h, pre, hc, dim, n_tok, x);
  return ok();
}

extern "C" bool ops_hc_mean(const float* h, uint32_t hc, uint32_t dim, uint32_t n_tok, float* out,
                            uint32_t out_stride, void* stream) {
  if (!h || !out || !hc || !dim || !n_tok || out_stride < dim) return false;
  hc_mean_kernel<<<grid((uint64_t) n_tok * dim), kThreads, 0, st(stream)>>>(h, hc, dim, n_tok, out, out_stride);
  return ok();
}

extern "C" bool ops_hc_post(const float* y, const float* res, const float* post, const float* comb, uint32_t hc,
                            uint32_t dim, uint32_t n_tok, float* out, void* stream) {
  if (!y || !res || !post || !comb || !out || !hc || hc > OPS_MAX_HC || !dim || !n_tok) return false;
  static_assert(OPS_MAX_HC == 8, "hc_post instantiates 1 .. 8");
  const unsigned g = grid((uint64_t) n_tok * dim);
  const hipStream_t s = st(stream);
  switch (hc) {
#define HC_POST(n) \
  case n:          \
    hc_post_kernel<n><<<g, kThreads, 0, s>>>(y, res, post, comb, dim, n_tok, out); \
    break;
    HC_POST(1) HC_POST(2) HC_POST(3) HC_POST(4) HC_POST(5) HC_POST(6) HC_POST(7) HC_POST(8)
#undef HC_POST
  }
  return ok();
}

extern "C" bool ops_hc_post_dot(const float* y, const float* res, const float* post, const float* comb, uint32_t hc,
                                uint32_t dim, uint32_t n_tok, float* out, const float* fn, float* partial,
                                void* stream) {
  if (!y || !res || !post || !comb || !out || !fn || !partial || !hc || hc > OPS_MAX_HC || !dim || !n_tok ||
      (uint64_t) hc * dim > UINT32_MAX)
    return false;
  const uint32_t len = hc * dim;
  if (len % kHcParts) return false;
  if (n_tok >= (uint32_t) kHcTok)  // a tile's worth of tokens: the two launches (the tiled dot)
    return ops_hc_post(y, res, post, comb, hc, dim, n_tok, out, stream) &&
           ops_hc_dot(fn, out, hc, dim, n_tok, partial, stream);
  const hipStream_t s = st(stream);
  const dim3 g(kHcParts, n_tok);
  const size_t lds = (size_t) (len / kHcParts) * sizeof(float);
  switch (hc) {
#define HC_POST_DOT(n) \
  case n: hc_post_dot_kernel<n><<<g, kThreads, lds, s>>>(y, res, post, comb, dim, out, fn, partial); break;
    HC_POST_DOT(1) HC_POST_DOT(2) HC_POST_DOT(3) HC_POST_DOT(4) HC_POST_DOT(5) HC_POST_DOT(6) HC_POST_DOT(7)
    HC_POST_DOT(8)
#undef HC_POST_DOT
  }
  return ok();
}

extern "C" bool ops_hc_mix_pre_rms(const float* partial, const float* scale, const float* base, uint32_t hc,
                                   uint32_t dim, float eps, float hc_eps, uint32_t iters, uint32_t n_tok, float* mpre,
                                   float* post, float* comb, const float* h, const float* pre, const float* w,
                                   float* x, void* x16, int32_t* overflow, int8_t* q8, float* q8d, void* stream) {
  if (!partial || !scale || !base || !mpre || !post || !comb || !h || !hc || hc > OPS_MAX_HC || !dim || !iters ||
      !n_tok || !pre || !w || !x || (!x16) != (!overflow) || !launches::eps_ok(eps) || !launches::eps_ok(hc_eps))
    return false;
  if (x16 && (dim % mm::kTile || n_tok > MM_MAX_TOKENS)) return false;
  if ((!q8) != (!q8d) || (q8 && dim % LANE_Q8_VALUES)) return false;  // a wave a block of the int8 contract
  const hipStream_t s = st(stream);
  const uint32_t blocks = x16 ? tiles(n_tok) : n_tok;
  switch (hc) {
#define HC_MIX_PRE(n)                                                                                              \
  case n:                                                                                                          \
    hc_mix_pre_rms_kernel<n><<<blocks, kWide, 0, s>>>(partial, scale, base, eps, hc_eps, iters, mpre, post, comb, h, \
                                                      pre, dim, w, x, n_tok, (_Float16*) x16, overflow, q8, q8d);  \
    break;
    HC_MIX_PRE(1) HC_MIX_PRE(2) HC_MIX_PRE(3) HC_MIX_PRE(4) HC_MIX_PRE(5) HC_MIX_PRE(6) HC_MIX_PRE(7) HC_MIX_PRE(8)
#undef HC_MIX_PRE
  }
  return ok();
}
