// ops (include/osmos/gpu/ops.h): the forward's small steps, each as ref.py computes it, in F32
#include <cmath>
#include "port.h"

#include "block.h"
#include "launch.h"
#include "quant.h"
#include "round.h"
#include "lane.h"
#include "mm.h"
#include "router.h"

extern "C" {
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr int kWave = 32;
constexpr float kEngramDotFloor = 1e-6f; // the gate's |dot| floor before the square root

constexpr int kWide = 1024;  // the hc pre-norm's block: a token's whole stream (4 x 5,120) in one block's reach
constexpr int kHcParts = OPS_HC_PARTS;  // the hc mixes' dots, each split in OPS_HC_PARTS fixed parts
constexpr int kHcAhead = 16;            // hc_dot_few's loads in flight a thread


template <quant::Type T>
__global__ void embed_kernel(const uint8_t* table, uint32_t dim, const int32_t* ids, uint32_t hc, float* h) {
  using B = quant::Block<T>;
  constexpr int per = B::values / quant::kChunk;
  const uint32_t t = blockIdx.x;
  const uint8_t* row = table + (uint64_t) ids[t] * (dim / B::values) * B::bytes;
  for (uint32_t c = threadIdx.x; c < dim / quant::kChunk; c += kThreads) {
    float v[quant::kChunk];
    quant::decode<T>(row + (c / per) * B::bytes, (int) (c % per), v);
    for (int j = 0; j < quant::kChunk; j++)
      for (uint32_t k = 0; k < hc; k++)
        h[((uint64_t) t * hc + k) * dim + c * quant::kChunk + j] = rnd::bf16_round(v[j]);
  }
}

// x16 (when not NULL): y as mm_x16 would put it, rows past `rows` (a block each) zero to a whole tile
constexpr uint32_t kRmsRun = 8;  // a 6144-wide row's 24 values a thread in 3 runs
// x16 (with it): row t's values at columns c0 .. c0 + n of an xts-wide tile (ops_rms_x16's: c0 0, xts n)
// row `row` of a norm (rms_kernel's block, rms_many_kernel's): its sums and each value's ops in one order
// ctl (when not NULL, x its out, xs n): row's values first the loop control's (ops_rms_x16_ctrl), each written to out
// by the thread that sums it and reads it back - the norm's sums and ops on the values unchanged
__device__ inline void rms_row(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, float* y, uint32_t ys,
                               uint32_t rows, _Float16* x16, int32_t* overflow, uint32_t xts, uint32_t c0,
                               uint32_t row, float* lds, const OpsCtrl* ctl = nullptr) {
  if (row >= rows) {  // a pad row of x16's last tile
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) mm::x16_put(x16, row, c0 + i, xts, 0.0f, overflow);
    return;
  }
  const float* xr = x + (uint64_t) row * xs;
  float* yr = y ? y + (uint64_t) row * ys : nullptr;  // (NULL: the f16 alone - a reader of x16 only)
  // a thread's values kRmsRun at a time, their loads in flight together (a block a row: its latency), each sum's
  // adds and each value's ops in rms_kernel's order - y may be x, so a run's loads before its stores
  float ss = 0;
  if (ctl) {
    const uint64_t o = (uint64_t) row * n;
    const float *cx = ctl->x + o, *cm = ctl->m + o, *cg = ctl->gain + o, *cf = ctl->forget + o;
    float* co = ctl->out ? ctl->out + o : nullptr;
    constexpr uint32_t kCtrlRegs = 16;  // caches up to 4096 floats/row in registers (Mini C = 2304 -> 9 regs)
    if (n <= kCtrlRegs * kThreads) {
      float reg[kCtrlRegs];
#pragma unroll
      for (uint32_t j = 0; j < kCtrlRegs; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < n) {
          const float v = (cx[i] - tanhf(cf[i]) * cx[i]) + tanhf(cg[i]) * cm[i];
          if (co) co[i] = v;
          reg[j] = v;
          ss += v * v;
        }
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
#pragma unroll
      for (uint32_t j = 0; j < kCtrlRegs; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < n) {
          const float ov = w ? (reg[j] * r) * w[i] : reg[j] * r;
          if (yr) yr[i] = ov;
          if (x16) mm::x16_put(x16, row, c0 + i, xts, ov, overflow);
        }
      }
      return;
    }
#pragma unroll kRmsRun
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
      const float v = (cx[i] - tanhf(cf[i]) * cx[i]) + tanhf(cg[i]) * cm[i];  // ink2's loop_ctrl_kernel's
      if (co) co[i] = v;
      ss += v * v;
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
      const float v = co ? co[i] : (cx[i] - tanhf(cf[i]) * cx[i]) + tanhf(cg[i]) * cm[i];
      const float ov = w ? (v * r) * w[i] : v * r;
      if (yr) yr[i] = ov;
      if (x16) mm::x16_put(x16, row, c0 + i, xts, ov, overflow);
    }
    return;
  }
#pragma unroll kRmsRun
  for (uint32_t i = threadIdx.x; i < n; i += kThreads) ss += xr[i] * xr[i];
  const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
  for (uint32_t i0 = threadIdx.x; i0 < n; i0 += kRmsRun * kThreads) {
    float v[kRmsRun], g[kRmsRun];
    for (uint32_t u = 0; u < kRmsRun; u++) {
      const uint32_t i = i0 + u * kThreads;
      v[u] = i < n ? xr[i] : 0.0f, g[u] = w && i < n ? w[i] : 0.0f;
    }
    for (uint32_t u = 0; u < kRmsRun; u++) {
      const uint32_t i = i0 + u * kThreads;
      if (i >= n) break;
      const float o = w ? (v[u] * r) * g[u] : v[u] * r;
      if (yr) yr[i] = o;
      if (x16) mm::x16_put(x16, row, c0 + i, xts, o, overflow);
    }
  }
}

__global__ void rms_kernel(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, float* y, uint32_t ys,
                           uint32_t rows, _Float16* x16, int32_t* overflow, uint32_t xts, uint32_t c0) {
  __shared__ float lds[kThreads];
  rms_row(x, n, xs, w, eps, y, ys, rows, x16, overflow, xts, c0, blockIdx.x, lds);
}

// ops_rms_x16_many's parts: blockIdx.y the part, blockIdx.x its row
struct RmsParts {
  const float* x[OPS_RMS_MANY];
  const float* w[OPS_RMS_MANY];
  float* y[OPS_RMS_MANY];
  _Float16* x16[OPS_RMS_MANY];
  uint32_t xs[OPS_RMS_MANY], ys[OPS_RMS_MANY], xts[OPS_RMS_MANY], c0[OPS_RMS_MANY];
};
__global__ void rms_many_kernel(RmsParts p, uint32_t n, float eps, uint32_t rows, int32_t* overflow) {
  __shared__ float lds[kThreads];
  const uint32_t b = blockIdx.y;
  rms_row(p.x[b], n, p.xs[b], p.w[b], eps, p.y[b], p.ys[b], rows, p.x16[b], overflow, p.xts[b], p.c0[b], blockIdx.x, lds);
}

struct RmsCtrlParts {
  OpsCtrl c[OPS_RMS_MANY];
  const float* w[OPS_RMS_MANY];
  float* y[OPS_RMS_MANY];
  _Float16* x16[OPS_RMS_MANY];
  uint32_t ys[OPS_RMS_MANY], xts[OPS_RMS_MANY], c0[OPS_RMS_MANY];
};
__global__ void rms_ctrl_many_kernel(RmsCtrlParts p, uint32_t n, float eps, uint32_t rows, int32_t* overflow) {
  __shared__ float lds[kThreads];
  const uint32_t b = blockIdx.y;
  rms_row(p.c[b].out, n, n, p.w[b], eps, p.y[b], p.ys[b], rows, p.x16[b], overflow, p.xts[b], p.c0[b], blockIdx.x, lds,
          &p.c[b]);
}

struct RmsPtrs {
  const float* x[OPS_RUNS_MAX];
};
__global__ void rms_ptrs_kernel(RmsPtrs p, uint32_t n, const float* w, float eps, float* y, uint32_t ys) {
  __shared__ float lds[kThreads];
  const uint32_t r = blockIdx.x;
  rms_row(p.x[r], n, n, w, eps, y + (uint64_t) r * ys, ys, 1, nullptr, nullptr, n, 0, 0, lds);
}

__global__ void add_strided_kernel(float* y, uint32_t ys, const float* a, uint32_t as, uint32_t n, uint32_t rows) {
  const uint64_t idx = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (idx >= (uint64_t) rows * n) return;
  const uint32_t r = (uint32_t) (idx / n), c = (uint32_t) (idx % n);
  y[(uint64_t) r * ys + c] += a[(uint64_t) r * as + c];
}

// the hc mixes' dots and the stream's sum of squares, a block a part of 64 tokens: block (p, tt) the part p of every
// row r's dot with each token's stream (r = nm: the stream with itself), into partial[t][r][p] - fn's part read once
// for the tokens, staged with theirs a step at a time; each a sum over the part in order (fmaf), whatever the tile
constexpr int kHcTok = 64, kHcStep = 32, kHcLanes = kThreads / kHcTok;  // a thread's token, its rows r = lane + 4 j
template <uint32_t hc>
__global__ __launch_bounds__(kThreads) void hc_dot_kernel(const float* fn, const float* h, uint32_t n_tok,
                                                         uint32_t len, float* partial) {
  constexpr uint32_t nm = (2 + hc) * hc, rows = nm + 1, per = (rows + kHcLanes - 1) / kHcLanes;
  __shared__ float hs[kHcTok][kHcStep + 1], fs[rows][kHcStep];
  const uint32_t p = blockIdx.x, t0 = blockIdx.y * kHcTok, seg = len / kHcParts;
  const uint32_t tok = threadIdx.x % kHcTok, lane = threadIdx.x / kHcTok;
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
  if (t0 + tok >= n_tok) return;
  for (uint32_t j = 0; j < per; j++) {
    const uint32_t r = lane + kHcLanes * j;
    if (r < rows) partial[((uint64_t) (t0 + tok) * rows + r) * kHcParts + p] = acc[j];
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
  if (tid != 0) return;
  float m[(2 + hc) * hc];
  for (uint32_t i = 0; i < nm; i++) m[i] = whole(i) * r;
  for (uint32_t i = 0; i < hc; i++) {
    pre[t * hc + i] = sigmoid(m[i] * scale[0] + base[i]) + hc_eps;
    post[t * hc + i] = 2.0f * sigmoid(m[hc + i] * scale[1] + base[hc + i]);
  }
  float c[hc][hc];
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
  float ss = 0;
  for (uint32_t d = threadIdx.x; d < dim; d += kWide) {
    float v = pre[t * hc] * ht[d];
    for (uint32_t k = 1; k < hc; k++) v += pre[t * hc + k] * ht[(uint64_t) k * dim + d];
    xt[d] = v;
    ss += v * v;
  }
  const float r = 1.0f / sqrtf(block_sum<kWide>(ss, lds) / (float) dim + eps);
  for (uint32_t d = threadIdx.x; d < dim; d += kWide) {
    const float v = (xt[d] * r) * w[d];
    xt[d] = v;
    if (x16) mm::x16_put(x16, t, d, dim, v, overflow);
    if (q8) {
      float a = fabsf(v);
      for (int o = kWave / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, kWave));
      q8[(uint64_t) t * dim + d] = (int8_t) lane_q8_round(v, lane_q8_inv(a));
      if (d % LANE_Q8_VALUES == 0) q8d[(uint64_t) t * (dim / LANE_Q8_VALUES) + d / LANE_Q8_VALUES] = lane_q8_scale(a);
    }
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

__global__ void rope_kernel(float* x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim, uint32_t stride,
                            const float* freqs, const int32_t* pos, bool inverse, uint32_t n_tok) {
  const uint32_t half = rope_dim / 2;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * heads * half) return;
  const uint32_t p = i % half, hd = (i / half) % heads, t = (uint32_t) (i / half / heads);
  float* v = x + (uint64_t) t * stride + (uint64_t) hd * head_dim + (head_dim - rope_dim) + 2 * p;
  const float ang = (float) pos[t] * freqs[p];
  const float c = cosf(ang), s = inverse ? -sinf(ang) : sinf(ang);
  const float a = v[0], b = v[1];
  v[0] = a * c - b * s;
  v[1] = a * s + b * c;
}

// a key's whole tail a block a token (ops_kv_finish): rms_kernel's norm (its threads, its block_sum), rope_kernel's
// rotation of the last rope_dim, round.h's FP8 a wave a block of 32, then the row to kv and to the ring at pos % slots
// - each step the separate kernel's arithmetic in its order, so its bits. q (or NULL): the token's qh heads' queries
// roped too, rope_kernel's arithmetic pair for pair
__device__ inline void kv_finish_tok(float* x, uint32_t hd, const float* w, float eps, uint32_t rd, const float* freqs,
                                     int32_t p_tok, uint8_t* ring, uint32_t slots, float* qt, uint32_t qh, float* lds,
                                     float* row) {
  float ss = 0;
  for (uint32_t i = threadIdx.x; i < hd; i += kThreads) ss += x[i] * x[i];
  const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) hd + eps);
  for (uint32_t i = threadIdx.x; i < hd; i += kThreads) row[i] = (x[i] * r) * w[i];
  __syncthreads();
  for (uint32_t p = threadIdx.x; p < rd / 2; p += kThreads) {
    float* v = row + (hd - rd) + 2 * p;
    const float ang = (float) p_tok * freqs[p];
    const float c = cosf(ang), sn = sinf(ang);
    const float a = v[0], b = v[1];
    v[0] = a * c - b * sn;
    v[1] = a * sn + b * c;
  }
  __syncthreads();
  const uint32_t lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  uint8_t* out = ring + (uint64_t) ((uint32_t) p_tok % slots) * kv_row_bytes(KV_FP8, hd);  // its KV_FP8 row
  for (uint32_t b = wave; b < hd / rnd::kFp8Block; b += kThreads / kWave) {  // the whole wave a block
    const uint32_t i = b * rnd::kFp8Block + lane;
    uint32_t code, scale;
    x[i] = rnd::fp8_block_coded(row[i], code, scale);
    out[i] = (uint8_t) code;
    if (!lane) out[hd + b] = (uint8_t) scale;
  }
  if (!qt) return;
  const uint32_t half = rd / 2;
  for (uint32_t i = threadIdx.x; i < qh * half; i += kThreads) {
    const uint32_t p = i % half;
    float* v = qt + (uint64_t) (i / half) * hd + (hd - rd) + 2 * p;
    const float ang = (float) p_tok * freqs[p];
    const float c = cosf(ang), s = sinf(ang);
    const float a = v[0], b = v[1];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
  }
}

__global__ void kv_finish_kernel(float* kv, uint32_t hd, const float* w, float eps, uint32_t rd, const float* freqs,
                                 const int32_t* pos, uint8_t* ring, uint32_t slots, float* q, uint32_t qh) {
  __shared__ float lds[kThreads];
  __shared__ float row[OPS_MAX_KV_DIM];
  const uint32_t t = blockIdx.x;
  kv_finish_tok(kv + (uint64_t) t * hd, hd, w, eps, rd, freqs, pos[t], ring, slots,
                q ? q + (uint64_t) t * qh * hd : nullptr, qh, lds, row);
}

template <uint32_t N>
struct KvFinishBatch {
  OpsKvFinishRun r[N];
};

template <uint32_t N>
__global__ void kv_finish_runs_kernel(KvFinishBatch<N> b, uint32_t hd, const float* w, float eps, uint32_t rd,
                                      const float* freqs, uint32_t slots, uint32_t qh) {
  __shared__ float lds[kThreads];
  __shared__ float row[OPS_MAX_KV_DIM];
  const OpsKvFinishRun& run = b.r[blockIdx.y];
  const uint32_t t = blockIdx.x;
  if (t >= run.n_tok) return;
  kv_finish_tok(run.kv + (uint64_t) t * hd, hd, w, eps, rd, freqs, run.pos[t], (uint8_t*) run.ring, slots,
                run.q ? run.q + (uint64_t) t * qh * hd : nullptr, qh, lds, row);
}

// (BF16); dot = sum((h * w) * key) * (rstd(h) * rstd(key)) * scale; h += sigmoid(signed sqrt(dot)) * value
__global__ void engram_gate_kernel(float* h, const float* kv, const float* gw, uint32_t hc, uint32_t dim, float eps,
                                   float scale) {
  __shared__ float lds[kThreads];
  __shared__ float gate;
  const uint32_t k = blockIdx.x, t = blockIdx.y;
  float* hk = h + ((uint64_t) t * hc + k) * dim;
  const float* key = kv + ((uint64_t) t * (hc + 1) + k) * dim;
  const float* value = kv + ((uint64_t) t * (hc + 1) + hc) * dim;
  float sh = 0, sk = 0, dot = 0;
  for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
    const float w = gw[(uint64_t) k * dim + d];
    sh += hk[d] * hk[d], sk += key[d] * key[d], dot += (hk[d] * w) * key[d];
  }
  sh = block_sum<kThreads>(sh, lds), sk = block_sum<kThreads>(sk, lds), dot = block_sum<kThreads>(dot, lds);
  if (threadIdx.x == 0) {
    const float rstd = (1.0f / sqrtf(sh / (float) dim + eps)) * (1.0f / sqrtf(sk / (float) dim + eps));
    const float x = dot * rstd * scale;
    gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(x), kEngramDotFloor)), x));
  }
  __syncthreads();
  for (uint32_t d = threadIdx.x; d < dim; d += kThreads) hk[d] = hk[d] + gate * value[d];
}

// a block a token: router.h's (its scores, the k greatest by its first wave, their weights)
template <int Score>
__global__ void router_kernel(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                              int32_t* idx, float* w) {
  __shared__ float sc[OPS_MAX_EXPERTS], keys[OPS_MAX_EXPERTS];
  router::token<Score>(logits, bias, n_exp, k, scale, blockIdx.x, kThreads, sc, keys, idx, w, nullptr);
}

// x16 (when not NULL): h as mm_x16 would put it, the rows past n_tok zero to a whole tile (threads past h's)
__global__ void swiglu_kernel(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                              uint32_t n_tok, float* h, _Float16* x16, int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint32_t t = (uint32_t) (i / n), c = (uint32_t) (i % n);
  if (i >= (uint64_t) n * n_tok) {
    if (x16 && t < (n_tok + mm::kTile - 1) / mm::kTile * mm::kTile) mm::x16_put(x16, t, c, n, 0.0f, overflow);
    return;
  }
  const float gv = fminf(g[i], lim), uv = fminf(fmaxf(u[i], -lim), lim);
  const float v = silu(gv) * uv, o = scale ? v * scale[i / n] : v;
  if (h) h[i] = o;
  if (x16) mm::x16_put(x16, t, c, n, o, overflow);
}

// Fused ops_swiglu + mm_x16_rows (when idx != NULL) or dense ops_swiglu_x16 with h == NULL (idx == NULL):
// 8 adjacent columns per thread in tiled order (coalesced 16-byte stores, float4 loads), bit-exact.
constexpr uint32_t kSwiRun = 8;
__global__ void swiglu_x16_rows_kernel(const float* __restrict__ g, const float* __restrict__ u, uint32_t cols,
                                       float lim, const float* __restrict__ scale, const int32_t* __restrict__ idx,
                                       uint32_t slots, _Float16* __restrict__ x16, int32_t* overflow) {
  const uint64_t o = ((uint64_t) blockIdx.x * kThreads + threadIdx.x) * kSwiRun;
  const uint64_t tile = (uint64_t) mm::kTile * cols;
  const uint32_t in = (uint32_t) (o % tile), frag = in % mm::kFrag;
  const uint32_t t = (uint32_t) (o / tile) * mm::kTile + frag / mm::kTile;
  const uint32_t pad = (slots + mm::kTile - 1) / mm::kTile * mm::kTile;
  if (t >= (idx ? slots : pad)) return;
  const uint32_t c = in / mm::kFrag * mm::kTile + frag % mm::kTile;
  const int32_t r = idx ? idx[t] : (t < slots ? (int32_t) t : -1);
  _Float16 h[kSwiRun];
  bool over = false;
  if (r >= 0) {
    const uint64_t base = (uint64_t) r * cols + c;
    const float4* gp = (const float4*) (g + base);
    const float4* up = (const float4*) (u + base);
    const float4 ga = gp[0], gb = gp[1], ua = up[0], ub = up[1];
    const float gv[kSwiRun] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
    const float uv[kSwiRun] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
    const float sc = scale ? scale[r] : 1.0f;
#pragma unroll
    for (uint32_t j = 0; j < kSwiRun; j++) {
      const float g1 = fminf(gv[j], lim), u1 = fminf(fmaxf(uv[j], -lim), lim);
      const float v = silu(g1) * u1;
      const float val = scale ? v * sc : v;
      over |= !(fabsf(val) <= mm::kF16Max);
      h[j] = (_Float16) val;
    }
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kSwiRun; j++) h[j] = (_Float16) 0.0f;
  }
  if (over) atomicOr(overflow, 1);
  __builtin_memcpy(x16 + o, h, sizeof h);
}

// the lane's (lane.h): the same activation in operations the CPU repeats bit for bit
__global__ void swiglu_lane_kernel(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                                   uint32_t n_tok, float* h) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * n_tok) return;
  h[i] = lane_swiglu(g[i], u[i], lim, scale[i / n]);
}

// dst[i][:] = src[idx[i]][:], rows of len
__global__ void gather_rows_kernel(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < (uint64_t) n * len) dst[i] = src[(uint64_t) idx[i / len] * len + i % len];
}

// y[t][d] = sum over j < m of src[idx[t * m + j]][d], in j's order from 0 (the same sums as a zeroed y and m adds)
// add (when not NULL): its value added after the sum, as ops_add after it would
__global__ void gather_sum_kernel(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n,
                                  uint32_t dim, const float* add) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * dim) return;
  const uint32_t t = (uint32_t) (i / dim), d = (uint32_t) (i % dim);
  float s = 0.0f;
  for (uint32_t j = 0; j < m; j++) s += src[(uint64_t) idx[t * m + j] * dim + d];
  y[i] = add ? s + add[i] : s;
}

// float4 vectorized gather_sum_kernel: exact per-component summation order (100% bit-exact), 4x fewer load instructions
__global__ void gather_sum4_kernel(float4* __restrict__ y, const float4* __restrict__ src, const int32_t* __restrict__ idx,
                                   uint32_t m, uint32_t n, uint32_t dim4, const float4* __restrict__ add) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * dim4) return;
  const uint32_t t = (uint32_t) (i / dim4), d = (uint32_t) (i % dim4);
  float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint32_t j = 0; j < m; j++) {
    const float4 v = src[(uint64_t) idx[t * m + j] * dim4 + d];
    s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
  }
  if (add) {
    const float4 a = add[i];
    s.x += a.x, s.y += a.y, s.z += a.z, s.w += a.w;
  }
  y[i] = s;
}

__global__ void scale_kernel(float* x, uint64_t n, float s) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) x[i] = x[i] * s;
}

__global__ void softcap_kernel(float* x, uint64_t n, float cap) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// a copy: a 16-byte word a thread, then the last bytes (fewer than 16) a byte a thread
__global__ void copy_kernel(uint4* dst, const uint4* src, uint64_t words, uint8_t* dst_tail, const uint8_t* src_tail,
                            uint32_t tail) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < words)
    dst[i] = src[i];
  else if (i - words < tail)
    dst_tail[i - words] = src_tail[i - words];
}

// one thread until *flag (host memory the GPU maps) holds value, or value with its top bit (the poster's failure):
// a system-scope acquire, so what the host wrote before it is seen by the kernels after
__global__ void wait_kernel(const uint32_t* flag, uint32_t value) {
  constexpr uint32_t kFailed = 0x80000000u;
  constexpr int kNap = 2;  // s_sleep's units (64 clocks each) between looks
  for (;;) {
    const uint32_t v = osmos_load_acquire_system(flag);
    if ((v & ~kFailed) == value) break;
    osmos_sleep(kNap);
  }
}

// rows idx[0 .. n) of src copied to the same rows of dst (len floats a row)
__global__ void copy_rows_kernel(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * len) return;
  const uint64_t at = (uint64_t) idx[i / len] * len + i % len;
  dst[at] = src[at];
}

// a row's greatest value's index, the lowest among equals (an order-free choice: any reduction the same), -1 for a
// row with a NaN - the row split in kArgSplit slices, a block each (a vocabulary in one block waits on one block's
// loads): a thread's values strided, the first of its own kept among equals; a thread that met
// a NaN offers (+inf, -1), which block_argmax's rule - the greater, the lower index among equals - carries to the top
constexpr int kArgSplit = 64, kArgThreads = 256;
constexpr int kArgNone = INT32_MAX;  // a thread, or a slice, with no value: after every index among equals
__global__ __launch_bounds__(kArgThreads) void argmax_part_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                  float* pv, int* pi) {
  __shared__ float lds[kArgThreads];
  __shared__ int ldi[kArgThreads];
  const float* row = x + (uint64_t) blockIdx.x * stride;
  const uint32_t per = (n + kArgSplit - 1) / kArgSplit, lo = blockIdx.y * per, hi = lo + per < n ? lo + per : n;
  float bv = -INFINITY;
  int bi = kArgNone;
  bool nan = false;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kArgThreads) {
    const float c = row[i];
    if (c != c) nan = true;
    else if (bi == kArgNone || c > bv) bv = c, bi = (int) i;  // (i ascends a thread: equals keep the lower)
  }
  if (nan) bv = INFINITY, bi = -1;
  const int best = block_argmax<kArgThreads>(&bv, bi, lds, ldi);
  if (!threadIdx.x) pv[blockIdx.x * kArgSplit + blockIdx.y] = bv, pi[blockIdx.x * kArgSplit + blockIdx.y] = best;
}

// a row's slices' bests merged by the same rule: its index (a slice's -1 the row's)
__global__ __launch_bounds__(kArgSplit) void argmax_merge_kernel(const float* pv, const int* pi, int32_t* out) {
  __shared__ float lds[kArgSplit];
  __shared__ int ldi[kArgSplit];
  float v = pv[blockIdx.x * kArgSplit + threadIdx.x];
  const int best = block_argmax<kArgSplit>(&v, pi[blockIdx.x * kArgSplit + threadIdx.x], lds, ldi);
  if (!threadIdx.x) out[blockIdx.x] = best;
}

__global__ void add_kernel(float* y, const float* a, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) y[i] += a[i];
}

// a token drawn from one row (ops_sample): one block, each thread a contiguous slice in id order, every sum
// in one fixed order (a thread's slice in order, then a fixed tree, or the threads' sums in order for the draw's
// prefix) - so a row's bits give one token at every launch. p_i = exp((x_i - max) / T); top-p's threshold tau the
// greatest float whose kept mass (p_i >= tau) reaches top_p of the whole, by bisection over the floats' bits
// (positive floats order as their bits); then the first kept id whose running sum passes u times the kept sum
constexpr int kSampThreads = 1024;
__device__ float samp_sum(float v, float* lds) {
  const int t = threadIdx.x;
  lds[t] = v;
  __syncthreads();
  for (int h = kSampThreads / 2; h > 0; h >>= 1) {
    if (t < h) lds[t] += lds[t + h];
    __syncthreads();
  }
  const float r = lds[0];
  __syncthreads();
  return r;
}
__global__ __launch_bounds__(kSampThreads) void sample_kernel(const float* x, uint32_t n, float temp, float top_p,
                                                              uint32_t top_k, float u, int32_t* out) {
  __shared__ float lds[kSampThreads];
  __shared__ float pre[kSampThreads + 1];
  __shared__ int bad;
  const int t = threadIdx.x;
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint32_t lo = (uint64_t) t * per < n ? t * per : n, hi = lo + per < n ? lo + per : n;
  if (!t) bad = 0;
  __syncthreads();
  float m = -INFINITY;
  for (uint32_t i = lo; i < hi; i++) {
    const float c = x[i];
    if (!(c < INFINITY)) bad = 1;  // a NaN or +inf (-inf: a token never drawn)
    else m = fmaxf(m, c);
  }
  lds[t] = m;
  __syncthreads();
  for (int h = kSampThreads / 2; h > 0; h >>= 1) {
    if (t < h) lds[t] = fmaxf(lds[t], lds[t + h]);
    __syncthreads();
  }
  m = lds[0];
  __syncthreads();
  if (bad || m == -INFINITY) {
    if (!t) *out = -1;
    return;
  }
  // top-k first (Hugging Face's and vLLM's order: temperature, top-k, top-p): bisect in raw logit order (monotonic
  // under expf((x - m) / temp)), then map the k-th greatest logit once to kb = bits(expf((lx - m) / temp))
  uint32_t kb = 0;  // 0: every token (top_k 0, or k past the row)
  if (top_k && top_k < n) {
    const auto to_ord = [](float v) {
      const uint32_t u = __float_as_uint(v);
      return (u & 0x80000000u) ? ~u : u | 0x80000000u;
    };
    uint32_t a = 0x007FFFFFu, b = to_ord(m) + 1u;  // -inf (count >= k) .. past max m (count < k)
    while (b - a > 1) {
      const uint32_t mid = a + (b - a) / 2;
      const uint32_t mu = (mid & 0x80000000u) ? (mid & 0x7FFFFFFFu) : ~mid;
      const float tau = __uint_as_float(mu);
      float c = 0;  // (a count as a float: exact to 2^24 tokens)
      for (uint32_t i = lo; i < hi; i++) c += x[i] >= tau ? 1.0f : 0.0f;
      if (samp_sum(c, lds) >= (float) top_k) a = mid;
      else b = mid;
    }
    const uint32_t au = (a & 0x80000000u) ? (a & 0x7FFFFFFFu) : ~a;
    kb = __float_as_uint(expf((__uint_as_float(au) - m) / temp));
  }
  uint32_t tb = kb;  // tau's bits: the top-k's at top_p 1; else top-p's within the top-k's kept
  if (top_p < 1.0f) {
    const float tk = __uint_as_float(kb);
    float s = 0;
    for (uint32_t i = lo; i < hi; i++) {
      const float v = expf((x[i] - m) / temp);
      if (v >= tk) s += v;
    }
    const float target = top_p * samp_sum(s, lds);
    uint32_t a = kb, b = 0x3F800001u;  // mass(a) >= target (the top-k's every token), mass(b) < target (none)
    while (b - a > 1) {
      const uint32_t mid = a + (b - a) / 2;
      const float tau = __uint_as_float(mid);
      float k = 0;
      for (uint32_t i = lo; i < hi; i++) {
        const float v = expf((x[i] - m) / temp);
        if (v >= tau) k += v;
      }
      if (samp_sum(k, lds) >= target) a = mid;
      else b = mid;
    }
    tb = a;
  }
  const float tau = __uint_as_float(tb);
  float s = 0;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((x[i] - m) / temp);
    if (v >= tau) s += v;
  }
  lds[t] = s;
  __syncthreads();
  if (!t) {
    float acc = 0;
    pre[0] = 0;
    for (int k = 0; k < kSampThreads; k++) pre[k + 1] = acc += lds[k];
  }
  __syncthreads();
  const float kept = pre[kSampThreads];  // >= 1: the greatest token's p, kept
  float r = u * kept;
  if (r >= kept) r = nextafterf(kept, 0.0f);
  if (!(pre[t] <= r && r < pre[t + 1])) return;  // the one thread whose slice holds r
  float c = pre[t];
  int32_t last = -1;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((x[i] - m) / temp);
    if (v >= tau && v > 0) {
      last = (int32_t) i;
      if ((c += v) > r) {
        *out = (int32_t) i;
        return;
      }
    }
  }
  *out = last;  // the slice's sum past r, its running sum short of it by rounding: its last kept token
}

// multi-block + multi-row sampling (ops_sample_batch): exact 1024-slice sum order of sample_kernel (16 slices per
// block x 64 blocks = 1024 slices) spread across all CUs, 3-pass 11+11+10 bit radix select for top_k (canonicalizing
// -0.0f to +0.0f to match x[i] >= tau), and 3-pass 10+10+10 bit uint64 fixed-point mass histogram for top_p < 1.0
constexpr int kSampBlocks = 64;
constexpr int kSampSlices = kSampThreads / kSampBlocks;  // 16 slices per block
constexpr int kSampBlockThreads = 256;
constexpr int kSampBatchMax = 32;
constexpr int kSampLdsMax = 4096;  // 16 KB LDS for coalesced expf (covers vocab <= 262,144)

struct alignas(16) SampState {
  float m;
  int bad;
  uint32_t prefix;
  uint32_t need;
  uint32_t kb;
  uint32_t tb;
  uint64_t total_mass;
  uint64_t need_mass;
  float block_max[kSampBlocks];
  int block_bad[kSampBlocks];
  float slice_sum[kSampThreads];
  union {
    uint32_t hist[2048];
    unsigned long long mass_hist[1024];
  };
};

struct SampU {
  float v[kSampBatchMax];
};

__device__ inline uint32_t samp_to_ord(float v) {
  const float cv = (v == 0.0f) ? 0.0f : v;
  const uint32_t u = __float_as_uint(cv);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ inline float samp_from_ord(uint32_t ord) {
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  return __uint_as_float(u);
}

__global__ __launch_bounds__(kSampThreads) void sample_batch_small_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                          float temp, float top_p, uint32_t top_k,
                                                                          SampU su, int32_t* out) {
  __shared__ float lds[kSampThreads];
  __shared__ float pre[kSampThreads + 1];
  __shared__ int bad;
  const uint32_t row_id = blockIdx.x;
  const float* row = x + (uint64_t) row_id * stride;
  const float u = su.v[row_id];
  const int t = threadIdx.x;
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint32_t lo = (uint64_t) t * per < n ? t * per : n, hi = lo + per < n ? lo + per : n;
  if (!t) bad = 0;
  __syncthreads();
  float m = -INFINITY;
  for (uint32_t i = lo; i < hi; i++) {
    const float c = row[i];
    if (!(c < INFINITY)) bad = 1;
    else m = fmaxf(m, c);
  }
  lds[t] = m;
  __syncthreads();
  for (int h = kSampThreads / 2; h > 0; h >>= 1) {
    if (t < h) lds[t] = fmaxf(lds[t], lds[t + h]);
    __syncthreads();
  }
  m = lds[0];
  __syncthreads();
  if (bad || m == -INFINITY) {
    if (!t) out[row_id] = -1;
    return;
  }
  uint32_t kb = 0;
  if (top_k && top_k < n) {
    uint32_t a = 0x007FFFFFu, b = samp_to_ord(m) + 1u;
    while (b - a > 1) {
      const uint32_t mid = a + (b - a) / 2;
      const float tau = samp_from_ord(mid);
      float c = 0;
      for (uint32_t i = lo; i < hi; i++) c += row[i] >= tau ? 1.0f : 0.0f;
      if (samp_sum(c, lds) >= (float) top_k) a = mid;
      else b = mid;
    }
    kb = __float_as_uint(expf((samp_from_ord(a) - m) / temp));
  }
  uint32_t tb = kb;
  if (top_p < 1.0f) {
    const float tk = __uint_as_float(kb);
    float s = 0;
    for (uint32_t i = lo; i < hi; i++) {
      const float v = expf((row[i] - m) / temp);
      if (v >= tk) s += v;
    }
    const float target = top_p * samp_sum(s, lds);
    uint32_t a = kb, b = 0x3F800001u;
    while (b - a > 1) {
      const uint32_t mid = a + (b - a) / 2;
      const float tau = __uint_as_float(mid);
      float k = 0;
      for (uint32_t i = lo; i < hi; i++) {
        const float v = expf((row[i] - m) / temp);
        if (v >= tau) k += v;
      }
      if (samp_sum(k, lds) >= target) a = mid;
      else b = mid;
    }
    tb = a;
  }
  const float tau = __uint_as_float(tb);
  float s = 0;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((row[i] - m) / temp);
    if (v >= tau) s += v;
  }
  lds[t] = s;
  __syncthreads();
  if (!t) {
    float acc = 0;
    pre[0] = 0;
    for (int k = 0; k < kSampThreads; k++) pre[k + 1] = acc += lds[k];
  }
  __syncthreads();
  const float kept = pre[kSampThreads];
  float r = u * kept;
  if (r >= kept) r = nextafterf(kept, 0.0f);
  if (!(pre[t] <= r && r < pre[t + 1])) return;
  float c = pre[t];
  int32_t last = -1;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((row[i] - m) / temp);
    if (v >= tau && v > 0) {
      last = (int32_t) i;
      if ((c += v) > r) {
        out[row_id] = (int32_t) i;
        return;
      }
    }
  }
  out[row_id] = last;
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_max_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                     SampState* st) {
  __shared__ float lm[kSampBlockThreads];
  __shared__ int lb[kSampBlockThreads];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const float* row = x + (uint64_t) r * stride;
  float m = -INFINITY;
  int bad = 0;
  for (uint32_t i = blo + threadIdx.x; i < bhi; i += kSampBlockThreads) {
    const float c = row[i];
    if (!(c < INFINITY)) bad = 1;
    else m = fmaxf(m, c);
  }
  const int t = threadIdx.x;
  lm[t] = m, lb[t] = bad;
  __syncthreads();
  for (int h = kSampBlockThreads / 2; h > 0; h >>= 1) {
    if (t < h) lm[t] = fmaxf(lm[t], lm[t + h]), lb[t] |= lb[t + h];
    __syncthreads();
  }
  if (!t) st[r].block_max[b] = lm[0], st[r].block_bad[b] = lb[0];
}

__global__ __launch_bounds__(kSampBlocks) void samp_max_merge_kernel(uint32_t n, uint32_t top_k, float top_p,
                                                                     SampState* st) {
  __shared__ float lm[kSampBlocks];
  __shared__ int lb[kSampBlocks];
  const uint32_t r = blockIdx.x;
  const int t = threadIdx.x;
  lm[t] = st[r].block_max[t], lb[t] = st[r].block_bad[t];
  __syncthreads();
  for (int h = kSampBlocks / 2; h > 0; h >>= 1) {
    if (t < h) lm[t] = fmaxf(lm[t], lm[t + h]), lb[t] |= lb[t + h];
    __syncthreads();
  }
  if (!t) {
    st[r].m = lm[0];
    st[r].bad = lb[0] || lm[0] == -INFINITY;
    st[r].prefix = 0;
    st[r].need = top_k;
    st[r].kb = 0;
    st[r].tb = 0;
    st[r].total_mass = 0;
    st[r].need_mass = 0;
  }
  if (top_k && top_k < n) {
    for (uint32_t i = t; i < 2048; i += kSampBlocks) st[r].hist[i] = 0;
  } else if (top_p < 1.0f) {
    for (uint32_t i = t; i < 1024; i += kSampBlocks) st[r].mass_hist[i] = 0;
  }
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topk_hist_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                           uint32_t shift, uint32_t bins,
                                                                           uint32_t pref_mask, SampState* st) {
  __shared__ uint32_t lh[2048];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  if (st[r].bad) return;
  for (uint32_t i = threadIdx.x; i < bins; i += kSampBlockThreads) lh[i] = 0;
  __syncthreads();
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const float* row = x + (uint64_t) r * stride;
  const uint32_t prefix = st[r].prefix;
  const uint32_t bin_mask = bins - 1u;
  for (uint32_t i = blo + threadIdx.x; i < bhi; i += kSampBlockThreads) {
    const uint32_t ord = samp_to_ord(row[i]);
    if ((ord & pref_mask) == prefix) atomicAdd(&lh[(ord >> shift) & bin_mask], 1u);
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < bins; i += kSampBlockThreads)
    if (lh[i]) atomicAdd(&st[r].hist[i], lh[i]);
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topk_pick_kernel(uint32_t shift, uint32_t bins, float temp,
                                                                           float top_p, SampState* st) {
  __shared__ uint32_t gsum[kSampBlockThreads];
  const uint32_t r = blockIdx.x;
  if (st[r].bad) return;
  const uint32_t t = threadIdx.x;
  const uint32_t per_t = bins / kSampBlockThreads;
  uint32_t s = 0;
  for (uint32_t j = 0; j < per_t; j++) s += st[r].hist[t * per_t + j];
  gsum[t] = s;
  __syncthreads();
  if (!t) {
    const uint32_t need = st[r].need;
    uint32_t above = 0;
    int g = kSampBlockThreads - 1;
    for (; g > 0; g--) {
      if (above + gsum[g] >= need) break;
      above += gsum[g];
    }
    uint32_t best = (uint32_t) g * per_t;
    for (int j = (int) per_t - 1; j >= 0; j--) {
      const uint32_t bin = (uint32_t) g * per_t + (uint32_t) j;
      const uint32_t c = st[r].hist[bin];
      if (above + c >= need) {
        best = bin;
        break;
      }
      above += c;
    }
    st[r].prefix |= (best << shift);
    st[r].need = need - above;
    if (shift == 0) {
      const float au = samp_from_ord(st[r].prefix);
      st[r].kb = __float_as_uint(expf((au - st[r].m) / temp));
      st[r].tb = st[r].kb;
      st[r].prefix = 0;
    }
  }
  __syncthreads();
  if (shift > 0) {
    for (uint32_t i = t; i < 2048; i += kSampBlockThreads) st[r].hist[i] = 0;
  } else if (top_p < 1.0f) {
    for (uint32_t i = t; i < 1024; i += kSampBlockThreads) st[r].mass_hist[i] = 0;
  }
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topp_hist_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                           float temp, uint32_t shift,
                                                                           uint32_t pref_mask, double mass_scale,
                                                                           SampState* st) {
  __shared__ unsigned long long lh[1024];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  if (st[r].bad) return;
  for (uint32_t i = threadIdx.x; i < 1024; i += kSampBlockThreads) lh[i] = 0;
  __syncthreads();
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const float* row = x + (uint64_t) r * stride;
  const float m = st[r].m;
  const uint32_t kb = st[r].kb;
  const uint32_t prefix = st[r].prefix;
  for (uint32_t i = blo + threadIdx.x; i < bhi; i += kSampBlockThreads) {
    const float v = expf((row[i] - m) / temp);
    const uint32_t vb = __float_as_uint(v);
    if (vb >= kb && (vb & pref_mask) == prefix) {
      const unsigned long long qv = (unsigned long long) llrint((double) v * mass_scale);
      if (qv) atomicAdd(&lh[(vb >> shift) & 1023u], qv);
    }
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < 1024; i += kSampBlockThreads)
    if (lh[i]) atomicAdd(&st[r].mass_hist[i], lh[i]);
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topp_pick_kernel(uint32_t shift, float top_p, SampState* st) {
  __shared__ uint64_t gsum[kSampBlockThreads];
  const uint32_t r = blockIdx.x;
  if (st[r].bad) return;
  const uint32_t t = threadIdx.x;
  uint64_t s = 0;
  for (uint32_t j = 0; j < 4; j++) s += (uint64_t) st[r].mass_hist[t * 4 + j];
  gsum[t] = s;
  __syncthreads();
  if (!t) {
    uint64_t need = st[r].need_mass;
    if (shift == 20) {
      uint64_t tot = 0;
      for (int g = 0; g < kSampBlockThreads; g++) tot += gsum[g];
      st[r].total_mass = tot;
      uint64_t target = (uint64_t) ceil((double) top_p * (double) tot);
      if (target > tot) target = tot;
      if (target == 0) target = 1;
      need = target;
      st[r].prefix = 0;
    }
    uint64_t above = 0;
    int g = kSampBlockThreads - 1;
    for (; g > 0; g--) {
      if (above + gsum[g] >= need) break;
      above += gsum[g];
    }
    uint32_t best = (uint32_t) g * 4u;
    for (int j = 3; j >= 0; j--) {
      const uint32_t bin = (uint32_t) g * 4u + (uint32_t) j;
      const uint64_t c = (uint64_t) st[r].mass_hist[bin];
      if (above + c >= need) {
        best = bin;
        break;
      }
      above += c;
    }
    st[r].prefix |= (best << shift);
    st[r].need_mass = need - above;
    if (shift == 0) st[r].tb = st[r].prefix < st[r].kb ? st[r].kb : st[r].prefix;
  }
  __syncthreads();
  if (shift > 0)
    for (uint32_t i = t; i < 1024; i += kSampBlockThreads) st[r].mass_hist[i] = 0;
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_sum_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                     float temp, SampState* st) {
  __shared__ float p_lds[kSampLdsMax];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  if (st[r].bad) return;
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const uint32_t blen = bhi - blo;
  const float* row = x + (uint64_t) r * stride;
  const float m = st[r].m;
  const float tau = __uint_as_float(st[r].tb);
  if (blen <= kSampLdsMax) {
    for (uint32_t j = threadIdx.x; j < blen; j += kSampBlockThreads) {
      const float v = expf((row[blo + j] - m) / temp);
      p_lds[j] = v >= tau ? v : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kSampSlices) {
      const uint32_t s = threadIdx.x;
      const uint32_t slo = s * per;
      const uint32_t shi = slo + per < blen ? slo + per : blen;
      float acc = 0.0f;
      for (uint32_t j = slo; j < shi; j++) acc += p_lds[j];
      st[r].slice_sum[b * kSampSlices + s] = acc;
    }
  } else if (threadIdx.x < kSampSlices) {
    const uint32_t s = threadIdx.x;
    const uint32_t sl_lo = blo + s * per;
    const uint32_t lo = sl_lo < bhi ? sl_lo : bhi;
    const uint32_t hi = lo + per < bhi ? lo + per : bhi;
    float acc = 0.0f;
    for (uint32_t i = lo; i < hi; i++) {
      const float v = expf((row[i] - m) / temp);
      if (v >= tau) acc += v;
    }
    st[r].slice_sum[b * kSampSlices + s] = acc;
  }
}

__global__ __launch_bounds__(64) void samp_pick_kernel(const float* x, uint32_t n, uint32_t stride, float temp,
                                                       SampU su, const SampState* st, int32_t* out) {
  if (threadIdx.x != 0) return;
  const uint32_t r = blockIdx.x;
  if (st[r].bad) {
    out[r] = -1;
    return;
  }
  const float* row = x + (uint64_t) r * stride;
  const float m = st[r].m;
  const float tau = __uint_as_float(st[r].tb);
  const float u = su.v[r];
  float acc = 0.0f;
  float kept = 0.0f;
  for (int k = 0; k < kSampThreads; k++) kept += st[r].slice_sum[k];
  float target = u * kept;
  if (target >= kept) target = nextafterf(kept, 0.0f);
  int win = kSampThreads - 1;
  float pre = 0.0f;
  for (int k = 0; k < kSampThreads; k++) {
    const float next = acc + st[r].slice_sum[k];
    if (acc <= target && target < next) {
      win = k;
      pre = acc;
      break;
    }
    acc = next;
  }
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint32_t lo = (uint64_t) win * per < n ? (uint32_t) ((uint64_t) win * per) : n;
  const uint32_t hi = lo + per < n ? lo + per : n;
  float c = pre;
  int32_t last = -1;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((row[i] - m) / temp);
    if (v >= tau && v > 0) {
      last = (int32_t) i;
      if ((c += v) > target) {
        out[r] = (int32_t) i;
        return;
      }
    }
  }
  out[r] = last;
}


}  // namespace

extern "C" bool ops_embed(uint32_t type, const void* table, uint32_t dim, const int32_t* ids, uint32_t n_tok,
                          uint32_t hc, float* h, void* stream) {
  if (!n_tok || !hc || dim % quant::kQK) return false;
  const uint8_t* tb = (const uint8_t*) table;
  switch (type) {
    case quant::kQ4_K: embed_kernel<quant::kQ4_K><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h); break;
    case quant::kQ5_K: embed_kernel<quant::kQ5_K><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h); break;
    case quant::kQ6_K: embed_kernel<quant::kQ6_K><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h); break;
    case quant::kQ8_0: embed_kernel<quant::kQ8_0><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h); break;
    case quant::kBF16: embed_kernel<quant::kBF16><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h); break;
    default: return false;
  }
  return ok();
}

// ops_rms_add_rms: a row a block - rms_kernel's sums on y, its normed value added to h as add_kernel adds it, then
// rms_kernel's sums on the new h into xn. a thread's values (i = its index + kThreads j) held in registers between the
// halves: each read once, each written once
constexpr uint32_t kRmsAddRegs = 24;  // a row's values a thread at most: 6,144 wide
template <bool X16>
__global__ void rms_add_rms_kernel(float* h, float* y, const float* w_post, const float* w_next, float eps, uint32_t n,
                                   uint32_t rows, float* xn, _Float16* x16, int32_t* overflow) {
  if constexpr (X16) {
    if (blockIdx.x >= rows) {
      for (uint32_t i = threadIdx.x; i < n; i += kThreads) mm::x16_put(x16, blockIdx.x, i, n, 0.0f, overflow);
      return;
    }
  }
  __shared__ float lds[kThreads];
  float* yr = y + (uint64_t) blockIdx.x * n;
  float* hr = h + (uint64_t) blockIdx.x * n;
  float v[kRmsAddRegs], hv[kRmsAddRegs];
  float ss = 0;
#pragma unroll
  for (uint32_t j = 0; j < kRmsAddRegs; j++) {
    const uint32_t i = threadIdx.x + j * kThreads;
    v[j] = i < n ? yr[i] : 0.0f, hv[j] = i < n ? hr[i] : 0.0f;
    if (i < n) ss += v[j] * v[j];
  }
  const float r = w_post ? 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps) : 1.0f;  // (no post-norm: y as is)
  float ss2 = 0;
#pragma unroll
  for (uint32_t j = 0; j < kRmsAddRegs; j++) {
    const uint32_t i = threadIdx.x + j * kThreads;
    if (i >= n) continue;
    const float o = w_post ? (v[j] * r) * w_post[i] : v[j];
    hv[j] += o;
    if (w_post) yr[i] = o;
    hr[i] = hv[j];
    ss2 += hv[j] * hv[j];
  }
  if (!w_next) return;
  const float r2 = 1.0f / sqrtf(block_sum<kThreads>(ss2, lds) / (float) n + eps);
  float* xr = xn ? xn + (uint64_t) blockIdx.x * n : nullptr;
#pragma unroll
  for (uint32_t j = 0; j < kRmsAddRegs; j++) {
    const uint32_t i = threadIdx.x + j * kThreads;
    if (i < n) {
      const float nv = (hv[j] * r2) * w_next[i];
      if (xr) xr[i] = nv;
      if constexpr (X16) mm::x16_put(x16, blockIdx.x, i, n, nv, overflow);
    }
  }
}

extern "C" bool ops_rms_add_rms(float* h, float* y, const float* w_post, const float* w_next, float eps, uint32_t dim,
                                uint32_t rows, float* xn, void* stream) {
  if (!h || !y || (w_next && !xn) || !dim || !rows || dim > kRmsAddRegs * kThreads) return false;
  rms_add_rms_kernel<false><<<rows, kThreads, 0, st(stream)>>>(h, y, w_post, w_next, eps, dim, rows, xn, nullptr,
                                                               nullptr);
  return ok();
}

extern "C" bool ops_rms_add_rms_x16(float* h, float* y, const float* w_post, const float* w_next, float eps,
                                    uint32_t dim, uint32_t rows, float* xn, void* x16, int32_t* overflow,
                                    void* stream) {
  if (!h || !y || !dim || !rows || dim > kRmsAddRegs * kThreads) return false;
  if (!x16) return ops_rms_add_rms(h, y, w_post, w_next, eps, dim, rows, xn, stream);
  if (!w_next || !overflow || dim % mm::kTile || rows > MM_X16_ROWS_MAX) return false;
  const uint32_t trows = (rows + mm::kTile - 1) / mm::kTile * mm::kTile;
  rms_add_rms_kernel<true><<<trows, kThreads, 0, st(stream)>>>(h, y, w_post, w_next, eps, dim, rows, xn,
                                                               (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool ops_rms(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, uint32_t rows, float* y,
                        uint32_t ys, void* stream) {
  if (!n || !rows) return false;
  rms_kernel<<<rows, kThreads, 0, st(stream)>>>(x, n, xs, w, eps, y, ys, rows, nullptr, nullptr, n, 0);
  return ok();
}

extern "C" bool ops_rms_ptrs(const float* const* xs, uint32_t rows, uint32_t n, const float* w, float eps, float* y,
                             uint32_t ys, void* stream) {
  if (!xs || !rows || !n || !y || ys < n) return false;
  for (uint32_t i = 0; i < rows; i++)
    if (!xs[i]) return false;
  if (rows == 1) return ops_rms(xs[0], n, n, w, eps, 1, y, ys, stream);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < rows; a += OPS_RUNS_MAX) {
    const uint32_t c = rows - a < OPS_RUNS_MAX ? rows - a : OPS_RUNS_MAX;
    RmsPtrs p{};
    for (uint32_t i = 0; i < c; i++) p.x[i] = xs[a + i];
    rms_ptrs_kernel<<<c, kThreads, 0, ss>>>(p, n, w, eps, y + (uint64_t) a * ys, ys);
    if (!ok()) return false;
  }
  return true;
}

static uint32_t tiles(uint32_t n) { return (n + mm::kTile - 1) / mm::kTile * mm::kTile; }  // n to a whole x16 tile

extern "C" bool ops_rms_x16(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, uint32_t rows,
                            float* y, uint32_t ys, void* x16, int32_t* overflow, void* stream) {
  if (!n || n % mm::kTile || !rows || rows > MM_X16_ROWS_MAX || !x16 || !overflow) return false;  // (x16: rows' room the caller's)
  rms_kernel<<<tiles(rows), kThreads, 0, st(stream)>>>(x, n, xs, w, eps, y, ys, rows, (_Float16*) x16, overflow, n, 0);
  return ok();
}

__global__ void rms_ctrl_kernel(OpsCtrl c, uint32_t n, const float* w, float eps, float* y, uint32_t ys, uint32_t rows,
                                _Float16* x16, int32_t* overflow) {
  __shared__ float lds[kThreads];
  rms_row(c.out, n, n, w, eps, y, ys, rows, x16, overflow, n, 0, blockIdx.x, lds, &c);
}

extern "C" bool ops_rms_x16_ctrl(const OpsCtrl* c, uint32_t n, const float* w, float eps, uint32_t rows, float* y,
                                 uint32_t ys, void* x16, int32_t* overflow, void* stream) {
  if (!c || !c->x || !c->m || !c->gain || !c->forget || !y || !n || n % mm::kTile || !rows ||
      rows > MM_X16_ROWS_MAX || !x16 || !overflow)
    return false;
  rms_ctrl_kernel<<<tiles(rows), kThreads, 0, st(stream)>>>(*c, n, w, eps, y, ys, rows, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool ops_rms_x16_at(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, uint32_t rows,
                               float* y, uint32_t ys, void* x16, uint32_t xts, uint32_t c0, int32_t* overflow,
                               void* stream) {
  if (!n || n % mm::kTile || c0 % mm::kTile || c0 + n > xts || !rows || rows > MM_X16_ROWS_MAX || !x16 || !overflow)
    return false;
  rms_kernel<<<tiles(rows), kThreads, 0, st(stream)>>>(x, n, xs, w, eps, y, ys, rows, (_Float16*) x16, overflow, xts,
                                                       c0);
  return ok();
}

extern "C" bool ops_rms_x16_many(const OpsRmsPart* parts, uint32_t count, uint32_t n, float eps, uint32_t rows,
                                 int32_t* overflow, void* stream) {
  if (!parts || !count || count > OPS_RMS_MANY || !n || n % mm::kTile || !rows || rows > MM_X16_ROWS_MAX || !overflow)
    return false;
  RmsParts p = {};
  for (uint32_t i = 0; i < count; i++) {  // (ops_rms_x16_at's refusals, each part)
    const OpsRmsPart& q = parts[i];
    if (!q.x || !q.x16 || q.c0 % mm::kTile || q.c0 + n > q.xts) return false;  // (y NULL: the f16 alone)
    p.x[i] = q.x, p.w[i] = q.w, p.y[i] = q.y, p.x16[i] = (_Float16*) q.x16;
    p.xs[i] = q.x_stride, p.ys[i] = q.y_stride, p.xts[i] = q.xts, p.c0[i] = q.c0;
  }
  rms_many_kernel<<<dim3(tiles(rows), count), kThreads, 0, st(stream)>>>(p, n, eps, rows, overflow);
  return ok();
}

extern "C" bool ops_rms_x16_ctrl_many(const OpsCtrl* ctrls, const OpsRmsPart* parts, uint32_t count, uint32_t n,
                                      float eps, uint32_t rows, int32_t* overflow, void* stream) {
  if (!ctrls || !parts || !count || count > OPS_RMS_MANY || !n || n % mm::kTile || !rows ||
      rows > MM_X16_ROWS_MAX || !overflow)
    return false;
  RmsCtrlParts p = {};
  for (uint32_t i = 0; i < count; i++) {
    const OpsCtrl& c = ctrls[i];
    const OpsRmsPart& q = parts[i];
    if (!c.x || !c.m || !c.gain || !c.forget || !q.x16 || q.c0 % mm::kTile || q.c0 + n > q.xts) return false;
    p.c[i] = c, p.w[i] = q.w, p.y[i] = q.y, p.x16[i] = (_Float16*) q.x16;
    p.ys[i] = q.y_stride, p.xts[i] = q.xts, p.c0[i] = q.c0;
  }
  rms_ctrl_many_kernel<<<dim3(tiles(rows), count), kThreads, 0, st(stream)>>>(p, n, eps, rows, overflow);
  return ok();
}

extern "C" bool ops_kv_finish(float* kv, uint32_t head_dim, const float* w, float eps, uint32_t rope_dim,
                              const float* freqs, const int32_t* pos, void* ring, uint32_t slots, float* q,
                              uint32_t q_heads, uint32_t n_tok, void* stream) {
  if (!kv || !w || !ring || !slots || !n_tok || !head_dim || head_dim > OPS_MAX_KV_DIM ||
      head_dim % rnd::kFp8Block || rope_dim > head_dim || rope_dim % 2 || (q && !q_heads))
    return false;
  kv_finish_kernel<<<n_tok, kThreads, 0, st(stream)>>>(kv, head_dim, w, eps, rope_dim, freqs, pos, (uint8_t*) ring,
                                                       slots, q, q_heads);
  return ok();
}

extern "C" bool ops_kv_finish_runs(const OpsKvFinishRun* runs, uint32_t n_runs, uint32_t head_dim, const float* w,
                                   float eps, uint32_t rope_dim, const float* freqs, uint32_t slots, uint32_t q_heads,
                                   void* stream) {
  if (!runs || !n_runs || !w || !slots || !head_dim || head_dim > OPS_MAX_KV_DIM || head_dim % rnd::kFp8Block ||
      rope_dim > head_dim || rope_dim % 2)
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].kv || !runs[i].pos || !runs[i].ring || !runs[i].n_tok || (runs[i].q && !q_heads)) return false;
  if (n_runs == 1)
    return ops_kv_finish(runs[0].kv, head_dim, w, eps, rope_dim, freqs, runs[0].pos, runs[0].ring, slots, runs[0].q,
                         q_heads, runs[0].n_tok, stream);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    if (c <= 8) {
      KvFinishBatch<8> b{};
      for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
      kv_finish_runs_kernel<8><<<dim3(max_tok, c), kThreads, 0, ss>>>(b, head_dim, w, eps, rope_dim, freqs, slots,
                                                                      q_heads);
    } else {
      KvFinishBatch<OPS_RUNS_MAX> b{};
      for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
      kv_finish_runs_kernel<OPS_RUNS_MAX><<<dim3(max_tok, c), kThreads, 0, ss>>>(b, head_dim, w, eps, rope_dim, freqs,
                                                                                 slots, q_heads);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool ops_hc_dot(const float* fn, const float* h, uint32_t hc, uint32_t dim, uint32_t n_tok, float* partial,
                           void* stream) {
  const uint32_t len = hc * dim;
  if (!hc || hc > OPS_MAX_HC || !dim || !n_tok || len % kHcParts) return false;
  const hipStream_t s = st(stream);
  if (n_tok < (uint32_t) kHcTok) {  // not a tile's worth of tokens: a thread a sum
    const uint32_t sums = ((2 + hc) * hc + 1) * kHcParts;
    hc_dot_few_kernel<<<dim3((sums + kWave - 1) / kWave, n_tok), kWave, 0, s>>>(fn, h, (2 + hc) * hc, len, partial);
    return ok();
  }
  const dim3 grid(kHcParts, (n_tok + kHcTok - 1) / kHcTok);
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
  if (!hc || hc > OPS_MAX_HC || !dim || !iters || !n_tok) return false;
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
  if (!hc || hc > OPS_MAX_HC || !dim || !n_tok) return false;
  hc_pre_rms_kernel<<<n_tok, kWide, 0, st(stream)>>>(h, pre, hc, dim, w, eps, x, n_tok, nullptr, nullptr);
  return ok();
}

extern "C" bool ops_hc_pre_rms_x16(const float* h, const float* pre, uint32_t hc, uint32_t dim, const float* w,
                                   float eps, uint32_t n_tok, float* x, void* x16, int32_t* overflow, void* stream) {
  if (!hc || hc > OPS_MAX_HC || !dim || dim % mm::kTile || !n_tok || n_tok > MM_MAX_TOKENS || !x16 || !overflow)
    return false;
  hc_pre_rms_kernel<<<tiles(n_tok), kWide, 0, st(stream)>>>(h, pre, hc, dim, w, eps, x, n_tok, (_Float16*) x16,
                                                             overflow);
  return ok();
}

extern "C" bool ops_hc_pre(const float* h, const float* pre, uint32_t hc, uint32_t dim, uint32_t n_tok, float* x,
                           void* stream) {
  if (!hc || !dim || !n_tok) return false;
  hc_pre_kernel<<<grid((uint64_t) n_tok * dim), kThreads, 0, st(stream)>>>(h, pre, hc, dim, n_tok, x);
  return ok();
}

extern "C" bool ops_hc_mean(const float* h, uint32_t hc, uint32_t dim, uint32_t n_tok, float* out,
                            uint32_t out_stride, void* stream) {
  if (!hc || !dim || !n_tok || out_stride < dim) return false;
  hc_mean_kernel<<<grid((uint64_t) n_tok * dim), kThreads, 0, st(stream)>>>(h, hc, dim, n_tok, out, out_stride);
  return ok();
}

extern "C" bool ops_hc_post(const float* y, const float* res, const float* post, const float* comb, uint32_t hc,
                            uint32_t dim, uint32_t n_tok, float* out, void* stream) {
  if (!hc || hc > OPS_MAX_HC || !dim || !n_tok) return false;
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

extern "C" bool ops_rope(float* x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim, uint32_t stride,
                         const float* freqs, const int32_t* pos, bool inverse, uint32_t n_tok, void* stream) {
  if (!heads || !rope_dim || rope_dim % 2 || rope_dim > head_dim || !n_tok) return false;
  rope_kernel<<<grid((uint64_t) n_tok * heads * (rope_dim / 2)), kThreads, 0, st(stream)>>>(
      x, heads, head_dim, rope_dim, stride, freqs, pos, inverse, n_tok);
  return ok();
}

extern "C" bool ops_engram_gate(float* h, const float* kv, const float* gate, uint32_t hc, uint32_t dim, float eps,
                                uint32_t n_tok, void* stream) {
  if (!hc || hc > OPS_MAX_HC || !dim || !n_tok || !gate) return false;
  engram_gate_kernel<<<dim3(hc, n_tok), kThreads, 0, st(stream)>>>(h, kv, gate, hc, dim, eps,
                                                                    (float) std::pow((double) dim, -0.5));
  return ok();
}

extern "C" bool ops_router_scored(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                                  OpsScore score, uint32_t n_tok, int32_t* idx, float* w, void* stream) {
  if (!n_exp || n_exp > OPS_MAX_EXPERTS || !k || k > OPS_MAX_TOPK || k > n_exp || !n_tok) return false;
  if (score == OPS_SCORE_SIGMOID)
    router_kernel<OPS_SCORE_SIGMOID><<<n_tok, kThreads, 0, st(stream)>>>(logits, bias, n_exp, k, scale, idx, w);
  else if (score == OPS_SCORE_SQRT_SOFTPLUS)
    router_kernel<OPS_SCORE_SQRT_SOFTPLUS><<<n_tok, kThreads, 0, st(stream)>>>(logits, bias, n_exp, k, scale, idx, w);
  else
    return false;
  return ok();
}

extern "C" bool ops_router(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                           uint32_t n_tok, int32_t* idx, float* w, void* stream) {
  return ops_router_scored(logits, bias, n_exp, k, scale, OPS_SCORE_SQRT_SOFTPLUS, n_tok, idx, w, stream);
}

extern "C" bool ops_swiglu_lane(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                                uint32_t n_tok, float* h, void* stream) {
  if (!n || !n_tok || !scale) return false;
  swiglu_lane_kernel<<<grid((uint64_t) n * n_tok), kThreads, 0, st(stream)>>>(g, u, n, lim, scale, n_tok, h);
  return ok();
}

extern "C" bool ops_swiglu(const float* g, const float* u, uint32_t n, float lim, const float* scale, uint32_t n_tok,
                           float* h, void* stream) {
  if (!n || !n_tok) return false;
  swiglu_kernel<<<grid((uint64_t) n * n_tok), kThreads, 0, st(stream)>>>(g, u, n, lim, scale, n_tok, h, nullptr,
                                                                         nullptr);
  return ok();
}

extern "C" bool ops_swiglu_x16(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                               uint32_t n_tok, float* h, void* x16, int32_t* overflow, void* stream) {
  if (!n || n % mm::kTile || !n_tok || n_tok > MM_X16_ROWS_MAX || !x16 || !overflow) return false;
  if (!h && (uintptr_t) g % 16 == 0 && (uintptr_t) u % 16 == 0) {
    const uint64_t runs = (uint64_t) tiles(n_tok) * n / kSwiRun;
    swiglu_x16_rows_kernel<<<(unsigned) ((runs + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
        g, u, n, lim, scale, nullptr, n_tok, (_Float16*) x16, overflow);
    return ok();
  }
  swiglu_kernel<<<grid((uint64_t) n * tiles(n_tok)), kThreads, 0, st(stream)>>>(g, u, n, lim, scale, n_tok, h,
                                                                                (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool ops_swiglu_x16_rows(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                                    const int32_t* idx, uint32_t slots, void* x16, int32_t* overflow, void* stream) {
  if (!g || !u || !idx || !x16 || !overflow || !slots || !n || n % mm::kTile || (uintptr_t) g % 16 ||
      (uintptr_t) u % 16)
    return false;
  const uint64_t runs = (uint64_t) (slots + mm::kTile - 1) / mm::kTile * mm::kTile * n / kSwiRun;
  swiglu_x16_rows_kernel<<<(unsigned) ((runs + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
      g, u, n, lim, scale, idx, slots, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool ops_gather_rows(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len,
                                void* stream) {
  if (!n || !len) return false;
  gather_rows_kernel<<<grid((uint64_t) n * len), kThreads, 0, st(stream)>>>(dst, src, idx, n, len);
  return ok();
}

extern "C" bool ops_gather_sum(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n, uint32_t dim,
                               void* stream) {
  if (!m || !n || !dim) return false;
  if (dim % 4 == 0 && (uintptr_t) y % 16 == 0 && (uintptr_t) src % 16 == 0)
    gather_sum4_kernel<<<grid((uint64_t) n * (dim / 4)), kThreads, 0, st(stream)>>>(
        (float4*) y, (const float4*) src, idx, m, n, dim / 4, nullptr);
  else
    gather_sum_kernel<<<grid((uint64_t) n * dim), kThreads, 0, st(stream)>>>(y, src, idx, m, n, dim, nullptr);
  return ok();
}

extern "C" bool ops_gather_sum_add(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n,
                                   uint32_t dim, const float* add, void* stream) {
  if (!m || !n || !dim || !add) return false;
  if (dim % 4 == 0 && (uintptr_t) y % 16 == 0 && (uintptr_t) src % 16 == 0 && (uintptr_t) add % 16 == 0)
    gather_sum4_kernel<<<grid((uint64_t) n * (dim / 4)), kThreads, 0, st(stream)>>>(
        (float4*) y, (const float4*) src, idx, m, n, dim / 4, (const float4*) add);
  else
    gather_sum_kernel<<<grid((uint64_t) n * dim), kThreads, 0, st(stream)>>>(y, src, idx, m, n, dim, add);
  return ok();
}

extern "C" bool ops_scale(float* x, uint64_t n, float s, void* stream) {
  if (!x || !n) return false;
  scale_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, s);
  return ok();
}

extern "C" bool ops_softcap(float* x, uint64_t n, float cap, void* stream) {
  if (!x || !n || !(cap > 0.0f)) return false;
  softcap_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, cap);
  return ok();
}

extern "C" bool ops_add(float* y, const float* a, uint64_t n, void* stream) {
  if (!n) return false;
  add_kernel<<<grid(n), kThreads, 0, st(stream)>>>(y, a, n);
  return ok();
}

extern "C" bool ops_add_strided(float* y, uint32_t ys, const float* a, uint32_t as, uint32_t n, uint32_t rows,
                                void* stream) {
  if (!y || !a || !n || !rows || ys < n || as < n) return false;
  if (rows == 1) return ops_add(y, a, n, stream);
  add_strided_kernel<<<grid((uint64_t) rows * n), kThreads, 0, st(stream)>>>(y, ys, a, as, n, rows);
  return ok();
}

extern "C" bool ops_copy(void* dst, const void* src, uint64_t bytes, void* stream) {
  constexpr uint64_t kWord = sizeof(uint4);
  if (!dst || !src || !bytes || (uintptr_t) dst % kWord || (uintptr_t) src % kWord) return false;
  const uint64_t words = bytes / kWord;
  const uint32_t tail = (uint32_t) (bytes % kWord);
  copy_kernel<<<grid(words + tail), kThreads, 0, st(stream)>>>((uint4*) dst, (const uint4*) src, words,
                                                                (uint8_t*) dst + words * kWord,
                                                                (const uint8_t*) src + words * kWord, tail);
  return ok();
}

extern "C" bool ops_wait(const uint32_t* flag, uint32_t value, void* stream) {
  if (!flag) return false;
  wait_kernel<<<1, 1, 0, st(stream)>>>(flag, value);
  return ok();
}

extern "C" bool ops_copy_rows(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len,
                              void* stream) {
  if (!dst || !src || !idx || !n || !len) return false;
  copy_rows_kernel<<<grid((uint64_t) n * len), kThreads, 0, st(stream)>>>(dst, src, idx, n, len);
  return ok();
}

extern "C" bool ops_hc_post_dot(const float* y, const float* res, const float* post, const float* comb, uint32_t hc,
                                uint32_t dim, uint32_t n_tok, float* out, const float* fn, float* partial,
                                void* stream) {
  const uint32_t len = hc * dim;
  if (!hc || hc > OPS_MAX_HC || !dim || !n_tok || len % kHcParts) return false;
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
  if (!hc || hc > OPS_MAX_HC || !dim || !iters || !n_tok || !pre || !w || !x || (!x16) != (!overflow)) return false;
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

extern "C" uint64_t ops_argmax_scratch(uint32_t rows) {
  return (uint64_t) rows * kArgSplit * (sizeof(float) + sizeof(int));
}

extern "C" bool ops_argmax(const float* x, uint32_t n, uint32_t rows, uint32_t stride, int32_t* out, void* scratch,
                           void* stream) {
  if (!x || !out || !scratch || !n || n >= (uint32_t) kArgNone || !rows || stride < n) return false;
  float* pv = (float*) scratch;
  int* pi = (int*) (pv + (uint64_t) rows * kArgSplit);
  argmax_part_kernel<<<dim3(rows, kArgSplit), kArgThreads, 0, st(stream)>>>(x, n, stride, pv, pi);
  if (!ok()) return false;
  argmax_merge_kernel<<<rows, kArgSplit, 0, st(stream)>>>(pv, pi, out);
  return ok();
}

extern "C" float ops_draw_uniform(uint64_t seed, uint64_t position) {
  auto mix = [](uint64_t z) {  // splitmix64's finalizer
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  };
  return (float) (mix(seed ^ mix(position)) >> 40) * 0x1p-24f;
}

extern "C" uint64_t ops_sample_scratch(uint32_t rows) {
  const uint32_t cap = rows < (uint32_t) kSampBatchMax ? rows : (uint32_t) kSampBatchMax;
  return (uint64_t) (cap ? cap : 1u) * (uint64_t) sizeof(SampState);
}

extern "C" bool ops_sample(const float* x, uint32_t n, float temperature, float top_p, uint32_t top_k, float u, int32_t* out,
                           void* stream) {
  if (!x || !out || !n || n >= (uint32_t) INT32_MAX || !(temperature > 0) || !std::isfinite(temperature) ||
      !(top_p > 0 && top_p <= 1) || !(u >= 0 && u < 1))
    return false;
  sample_kernel<<<1, kSampThreads, 0, st(stream)>>>(x, n, temperature, top_p, top_k, u, out);
  return ok();
}

extern "C" bool ops_sample_batch(const float* x, uint32_t n, uint32_t rows, uint32_t stride, float temperature,
                                 float top_p, uint32_t top_k, const float* u, int32_t* out, void* scratch,
                                 void* stream) {
  if (!x || !out || !u || !scratch || !n || n >= (uint32_t) INT32_MAX || !rows || stride < n || !(temperature > 0) ||
      !std::isfinite(temperature) || !(top_p > 0 && top_p <= 1))
    return false;
  for (uint32_t r = 0; r < rows; r++)
    if (!(u[r] >= 0.0f && u[r] < 1.0f)) return false;
  const hipStream_t s = st(stream);
  SampState* sst = (SampState*) scratch;
  const double mass_scale = n <= (1u << 22) ? (double) (1ull << 40) : (double) (1ull << 32);
  for (uint32_t off = 0; off < rows; off += (uint32_t) kSampBatchMax) {
    const uint32_t nr = rows - off < (uint32_t) kSampBatchMax ? rows - off : (uint32_t) kSampBatchMax;
    SampU su{};
    for (uint32_t r = 0; r < nr; r++) su.v[r] = u[off + r];
    const float* xr = x + (uint64_t) off * stride;
    int32_t* orow = out + off;
    if (n <= 4096u) {
      sample_batch_small_kernel<<<nr, kSampThreads, 0, s>>>(xr, n, stride, temperature, top_p, top_k, su, orow);
      if (!ok()) return false;
      continue;
    }
    const dim3 grid_b(kSampBlocks, nr);
    samp_max_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, sst);
    samp_max_merge_kernel<<<nr, kSampBlocks, 0, s>>>(n, top_k, top_p, sst);
    if (top_k && top_k < n) {
      samp_topk_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, 21u, 2048u, 0u, sst);
      samp_topk_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(21u, 2048u, temperature, top_p, sst);
      samp_topk_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, 10u, 2048u, 0xFFE00000u, sst);
      samp_topk_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(10u, 2048u, temperature, top_p, sst);
      samp_topk_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, 0u, 1024u, 0xFFFFFC00u, sst);
      samp_topk_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(0u, 1024u, temperature, top_p, sst);
    }
    if (top_p < 1.0f) {
      samp_topp_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, 20u, 0u, mass_scale, sst);
      samp_topp_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(20u, top_p, sst);
      samp_topp_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, 10u, ~0u << 20, mass_scale,
                                                                 sst);
      samp_topp_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(10u, top_p, sst);
      samp_topp_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, 0u, ~0u << 10, mass_scale,
                                                                 sst);
      samp_topp_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(0u, top_p, sst);
    }
    samp_sum_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, sst);
    samp_pick_kernel<<<nr, 64, 0, s>>>(xr, n, stride, temperature, su, sst, orow);
    if (!ok()) return false;
  }
  return true;
}
