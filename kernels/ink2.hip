// Inkling-2-Small's own steps (include/osmos/gpu/ink2_ops.h), F32
#include <cmath>
#include <cstdlib>
#include <type_traits>

#include "block.h"
#include "launch.h"
#include "moe_tiles.h"
#include "paged.h"
#include "port.h"
#include "router.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/ink2_ops.h"
}

namespace {

using launches::grid;
using launches::grid_ok;
using launches::kMaxGridY;
using launches::kThreads;
using launches::ok;
using launches::st;

// the experts' tables' scales on the GPU (a whole membrane's MoE): pick m of expert e at place q = where[m] - the place's
// gate and up scales, the pick's weight times the down's scale (moe's host products: the same bits), its picks counted
// pick m's scales: its expert's gate and up scales at its place, its weight times the down's, the layer's count
__device__ inline void moe_scale_pick(uint32_t m, const int32_t* ids, const float* w, const int32_t* where,
                                      const float* scale, uint32_t n_exp, float* sg, float* su, float* a,
                                      uint32_t* picks) {
  const int32_t e = ids[m], q = where[m];
  if (e < 0 || (uint32_t) e >= n_exp || q < 0) return;
  const uint64_t ne = n_exp, eu = (uint32_t) e;
  sg[q] = scale[eu], su[q] = scale[ne + eu], a[m] = w[m] * scale[2 * ne + eu];
  if (picks) atomicAdd(picks + eu, 1u);
}

__global__ __launch_bounds__(kThreads) void moe_scales_kernel(const int32_t* ids, const float* w, const int32_t* where,
                                                              const float* scale, uint32_t n_exp, uint32_t n, float* sg,
                                                              float* su, float* a, uint32_t* picks) {
  const uint32_t m = blockIdx.x * kThreads + threadIdx.x;
  if (m < n) moe_scale_pick(m, ids, w, where, scale, n_exp, sg, su, a, picks);
}

constexpr int kPrepLane = 8;  // the prep's router: a lane's experts at most (256: Mini's 128, the test's 256)
// a decode's or a verify's MoE preparation in one block, not three launches: each token's picks (router.h's), the
// picks as mm_group's tables (moe_tiles.h's), their scales (moe_scale_pick) - the same functions the three kernels
// run, so the same bits. its picks the block's LDS between them (at most kPlaceInline: the tiles' inline placing)
__global__ __launch_bounds__(moe_tiles::kGroupThreads) void moe_prep_kernel(
    const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float route_scale, uint32_t n_tok,
    int32_t* idx, float* w, uint32_t dim, uint32_t ff, Q4xExpertTiles t, Q4xExpertBounds bd, const float* scale,
    float* sg, float* su, float* a, uint32_t* picks) {
  __shared__ int32_t ids[moe_tiles::kPlaceInline];
  constexpr uint32_t kWaves = moe_tiles::kGroupThreads / 32;
  for (uint32_t tok = threadIdx.x / 32; tok < n_tok; tok += kWaves)  // a wave a token, the block's waves at once
    router::token_wave<OPS_SCORE_SIGMOID, kPrepLane>(logits, bias, n_exp, k, route_scale, tok, idx, w, ids);
  __syncthreads();  // every token's picks (ids) and weights before the tiles
  const uint32_t P = n_tok * k;
  if (!moe_tiles::tiles_block(ids, P, k, n_exp, dim, ff, t, bd)) return;
  __syncthreads();  // its places (t.where) and the router's weights, the block's writes
  for (uint32_t m = threadIdx.x; m < P; m += moe_tiles::kGroupThreads)
    moe_scale_pick(m, ids, w, t.where, scale, n_exp, sg, su, a, picks);
}

// a loop's control: x - tanh(forget) x + tanh(gain) m, upstream's order (inkling2.cpp's control: sub, then add)
__global__ __launch_bounds__(kThreads) void loop_ctrl_kernel(const float* x, const float* m, const float* gain,
                                                             const float* forget, uint64_t n, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  out[i] = (x[i] - tanhf(forget[i]) * x[i]) + tanhf(gain[i]) * m[i];
}

struct LoopCtrlParts {
  OpsCtrl p[INK2_LOOP_CTRL_PARTS];
};
__global__ __launch_bounds__(kThreads) void loop_ctrl_many_kernel(LoopCtrlParts ps,
                                                                  uint64_t n) {  // part blockIdx.y: loop_ctrl_kernel's
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const OpsCtrl& p = ps.p[blockIdx.y];
  p.out[i] = (p.x[i] - tanhf(p.forget[i]) * p.x[i]) + tanhf(p.gain[i]) * p.m[i];
}

__device__ inline float swiglu_of(float gv, float uv, float gcap, float ucap) {
  return gcap * tanhf(gv / gcap) * sigmoid(gv) * (ucap * tanhf(uv / ucap));
}

__global__ __launch_bounds__(kThreads) void swiglu_kernel(const float* g, const float* u, uint64_t n, float gcap,
                                                          float ucap, float* h) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  h[i] = swiglu_of(g[i], u[i], gcap, ucap);
}

// the same with each row's gate and up scaled first (an NVFP4 expert's scale: ink2_scale then ink2_swiglu's bits)
__global__ __launch_bounds__(kThreads) void swiglu_rows_kernel(const float* g, const float* u, const float* sg,
                                                               const float* su, uint32_t n, uint64_t all, float gcap,
                                                               float ucap, float* h) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= all) return;
  const uint64_t r = i / n;
  h[i] = swiglu_of(g[i] * sg[r], u[i] * su[r], gcap, ucap);
}

// the same straight into the down's f16 (mm_x16_rows of its rows): slot t row idx[t]'s (-1: zero) - a thread
// kX16Run adjacent columns of a slot in x16_rows_kernel's tiled order, each value swiglu_rows_kernel's, then x16_put's
// rounding and flag
constexpr uint32_t kX16Run = 8;
template <bool Vec>
__global__ __launch_bounds__(kThreads) void swiglu_x16_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                              const float* __restrict__ sg,
                                                              const float* __restrict__ su, uint32_t n, float gcap,
                                                              float ucap, const int32_t* __restrict__ idx,
                                                              uint32_t slots, _Float16* __restrict__ x16,
                                                              int32_t* overflow) {
  const uint64_t o = ((uint64_t) blockIdx.x * kThreads + threadIdx.x) * kX16Run;
  const uint64_t tile = (uint64_t) mm::kTile * n;
  const uint32_t in = (uint32_t) (o % tile), frag = in % mm::kFrag;
  const uint32_t t = (uint32_t) (o / tile) * mm::kTile + frag / mm::kTile;
  const uint32_t pad = (slots + mm::kTile - 1) / mm::kTile * mm::kTile;
  if (t >= pad) return;
  const uint32_t c = in / mm::kFrag * mm::kTile + frag % mm::kTile;
  const int32_t r = t < slots ? idx[t] : -1;
  bool over = false;
  _Float16 h[kX16Run];
  if (r >= 0) {
    const uint64_t base = (uint64_t) r * n + c;
    const float sgr = sg[r], sur = su[r];
    if constexpr (Vec) {
      const float4* gp = (const float4*) (g + base);
      const float4* up = (const float4*) (u + base);
      const float4 ga = gp[0], gb = gp[1], ua = up[0], ub = up[1];
      const float gv[kX16Run] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
      const float uv[kX16Run] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
      for (uint32_t j = 0; j < kX16Run; j++) {
        float v = swiglu_of(gv[j] * sgr, uv[j] * sur, gcap, ucap);
        osmos_keep(v);
        over |= !(fabsf(v) <= mm::kF16Max), h[j] = (_Float16) v;
      }
    } else {
#pragma unroll
      for (uint32_t j = 0; j < kX16Run; j++) {
        float v = swiglu_of(g[base + j] * sgr, u[base + j] * sur, gcap, ucap);
        osmos_keep(v);
        over |= !(fabsf(v) <= mm::kF16Max), h[j] = (_Float16) v;
      }
    }
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kX16Run; j++) h[j] = (_Float16) 0.0f;
  }
  if (over) atomicOr(overflow, 1);
  __builtin_memcpy(x16 + o, h, sizeof h);
}

// token t's experts at c summed in its slot order from zero: ink2_axpy's sum, one after another
__device__ inline float moe_at(const float* x, const float* a, const int32_t* row, uint32_t k, uint64_t t, uint32_t c,
                               uint32_t dim) {
  float v = 0.0f;
#pragma unroll 8
  for (uint32_t s = 0; s < k; s++) v += a[t * k + s] * x[(uint64_t) row[t * k + s] * dim + c];
  return v;
}

__global__ __launch_bounds__(kThreads) void moe_sum_kernel(float* __restrict__ y, const float* __restrict__ x,
                                                           const float* __restrict__ a, const int32_t* __restrict__ row,
                                                           uint32_t k, uint32_t n_tok, uint32_t dim) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y)
    y[(uint64_t) t * dim + c] = moe_at(x, a, row, k, t, c, dim);
}

__global__ __launch_bounds__(kThreads) void moe_sum4_kernel(float4* __restrict__ y, const float4* __restrict__ x,
                                                            const float* __restrict__ a,
                                                            const int32_t* __restrict__ row, uint32_t k, uint32_t n_tok,
                                                            uint32_t d4) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= d4) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint64_t base = (uint64_t) t * k;
#pragma unroll 8
    for (uint32_t s = 0; s < k; s++) {
      const float av = a[base + s];
      const float4 xv = x[(uint64_t) row[base + s] * d4 + d];
      v.x += av * xv.x, v.y += av * xv.y, v.z += av * xv.z, v.w += av * xv.w;
    }
    y[(uint64_t) t * d4 + d] = v;
  }
}

// h[i][j] += sum over t of x[t][i] x[t][j] (a calibration's X^T X, F32): a 16 x 16 tile of h a block, the tokens in
// chunks of 16 through LDS
constexpr int kGram = 16;
__global__ void gram_kernel(const float* x, uint32_t n_tok, uint32_t dim, float* h) {
  __shared__ float a[kGram][kGram + 1], b[kGram][kGram + 1];
  const uint32_t i = blockIdx.y * kGram + threadIdx.y, j = blockIdx.x * kGram + threadIdx.x;
  float acc = 0.0f;
  for (uint32_t t0 = 0; t0 < n_tok; t0 += kGram) {
    const uint32_t t = t0 + threadIdx.y, ci = blockIdx.y * kGram + threadIdx.x, cj = blockIdx.x * kGram + threadIdx.x;
    a[threadIdx.y][threadIdx.x] = t < n_tok && ci < dim ? x[(uint64_t) t * dim + ci] : 0.0f;
    b[threadIdx.y][threadIdx.x] = t < n_tok && cj < dim ? x[(uint64_t) t * dim + cj] : 0.0f;
    __syncthreads();
    for (int k = 0; k < kGram; k++) acc = fmaf(a[k][threadIdx.y], b[k][threadIdx.x], acc);
    __syncthreads();
  }
  if (i < dim && j < dim) h[(uint64_t) i * dim + j] += acc;
}

// x' = hist (taps - 1 rows) then x: token t's taps x'[t .. t + taps - 1], the current last
__device__ inline float tap(const float* x, const float* hist, uint32_t at, uint32_t h, uint32_t ch, uint32_t c) {
  return at < h ? (hist ? hist[(uint64_t) at * ch + c] : 0.0f) : x[(uint64_t) (at - h) * ch + c];
}

// the static conv's value at token t, channel c
__device__ inline float conv_at(const float* x, uint32_t t, uint32_t c, uint32_t ch, uint32_t taps, const float* w,
                                const float* hist, float res, float scale) {
  const uint32_t h = taps - 1;
  float sum = 0;
  for (uint32_t j = 0; j < taps; j++) sum += w[(uint64_t) c * taps + j] * tap(x, hist, t + j, h, ch, c);
  return (sum + res * x[(uint64_t) t * ch + c]) * scale;
}

// the dynamic conv's (a full layer's k / v)
__device__ inline float conv_dyn_at(const float* x, uint32_t t, uint32_t c, uint32_t ch, uint32_t taps,
                                    uint32_t heads, const float* w, const float* dyn, const float* hist, float res,
                                    float scale) {
  const uint32_t h = taps - 1, head = c / (ch / heads);
  const float* d = dyn + (uint64_t) t * heads * taps + (uint64_t) head * taps;
  float sum = 0;
  for (uint32_t j = 0; j < taps; j++)  // tap j: j tokens back
    sum += (w[(uint64_t) j * ch + c] + d[j]) * tap(x, hist, t + h - j, h, ch, c);
  return (sum + res * x[(uint64_t) t * ch + c]) * scale;
}

__device__ inline void conv_elem_2d(uint32_t t, uint32_t c, const float* x, uint32_t ch, uint32_t taps,
                                    const float* wc, const float* hist, float res, float scale, const float* add,
                                    float* y, float* keep) {
  const uint64_t i = (uint64_t) t * ch + c;
  const float xt = x[i];
  if (keep) keep[i] = xt;
  const uint32_t h = taps - 1;
  float sum = 0.0f;
  for (uint32_t j = 0; j < h; j++) sum += wc[j] * tap(x, hist, t + j, h, ch, c);
  sum += wc[h] * xt;
  const float out = (sum + res * xt) * scale;
  y[i] = add ? add[i] + out : out;
}

// add (not NULL): y the conv plus add's value (ink2_axpy's sum; add may be y)
__global__ __launch_bounds__(kThreads) void conv_kernel(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps,
                                                        const float* w, const float* hist, float res, float scale,
                                                        const float* add, float* y, float* keep) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  float wc[INK2_MAX_TAPS];
  for (uint32_t j = 0; j < taps; j++) wc[j] = w[(uint64_t) c * taps + j];
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y)
    conv_elem_2d(t, c, x, ch, taps, wc, hist, res, scale, add, y, keep);
}

template <uint32_t N>
struct ConvRuns {
  Ink2ConvRun r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void conv_runs_kernel(ConvRuns<N> b, uint32_t ch, uint32_t taps, const float* w,
                                                             float res, float scale) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Ink2ConvRun& run = b.r[blockIdx.y];
  if (blockIdx.z >= run.n_tok) return;
  float wc[INK2_MAX_TAPS];
  for (uint32_t j = 0; j < taps; j++) wc[j] = w[(uint64_t) c * taps + j];
  for (uint32_t t = blockIdx.z; t < run.n_tok; t += gridDim.z)
    conv_elem_2d(t, c, run.x, ch, taps, wc, run.hist, res, scale, run.add, run.y, run.keep);
}

// Register-shift-window MoE conv: computes moe_at ONCE per token inside each kMoeConvChunk slice (up to taps x fewer
// expert-output DRAM reads on verify & prefill), keeping exact j = 0..taps-1 accumulation order (0-ULP).
constexpr uint32_t kMoeConvChunk = 32;
__device__ inline void moe_conv_chunk(uint32_t c, uint32_t t0, uint32_t n_tok, const float* x, const float* a,
                                      const int32_t* row, uint32_t k, uint32_t ch, uint32_t taps, const float* wc,
                                      const float* hist, float res, float scale, const float* add, float* y,
                                      float* keep) {
  const uint32_t h = taps - 1;
  const uint32_t t1 = t0 + kMoeConvChunk < n_tok ? t0 + kMoeConvChunk : n_tok;
  float win[INK2_MAX_TAPS];
  for (uint32_t j = 0; j < h; j++) {
    const uint32_t at = t0 + j;
    win[j] = at < h ? (hist ? hist[(uint64_t) at * ch + c] : 0.0f) : moe_at(x, a, row, k, at - h, c, ch);
  }
  for (uint32_t t = t0; t < t1; t++) {
    const float xt = moe_at(x, a, row, k, t, c, ch);
    win[h] = xt;
    float sum = 0.0f;
    for (uint32_t j = 0; j < taps; j++) sum += wc[j] * win[j];
    const uint64_t i = (uint64_t) t * ch + c;
    if (keep) keep[i] = xt;
    const float out = (sum + res * xt) * scale;
    y[i] = add ? add[i] + out : out;
    if (t + 1 < t1)
      for (uint32_t j = 0; j < h; j++) win[j] = win[j + 1];
  }
}

// conv_kernel on the experts' sums, each tap's value moe_at's where it reads one (the step's tokens): ink2_moe_sum
// then ink2_conv_keep's bits
__global__ __launch_bounds__(kThreads) void moe_conv_kernel(const float* x, const float* a, const int32_t* row,
                                                            uint32_t k, uint32_t n_tok, uint32_t ch, uint32_t taps,
                                                            const float* w, const float* hist, float res, float scale,
                                                            const float* add, float* y, float* keep) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  float wc[INK2_MAX_TAPS];
  for (uint32_t j = 0; j < taps; j++) wc[j] = w[(uint64_t) c * taps + j];
  for (uint32_t t0 = blockIdx.y * kMoeConvChunk; t0 < n_tok; t0 += gridDim.y * kMoeConvChunk)
    moe_conv_chunk(c, t0, n_tok, x, a, row, k, ch, taps, wc, hist, res, scale, add, y, keep);
}

template <uint32_t N>
struct MoeConvRuns {
  Ink2MoeConvRun r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void moe_conv_runs_kernel(const float* x, uint32_t k, MoeConvRuns<N> b,
                                                                 uint32_t ch, uint32_t taps, const float* w, float res,
                                                                 float scale) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Ink2MoeConvRun& run = b.r[blockIdx.y];
  if (blockIdx.z * kMoeConvChunk >= run.n_tok) return;
  float wc[INK2_MAX_TAPS];
  for (uint32_t j = 0; j < taps; j++) wc[j] = w[(uint64_t) c * taps + j];
  for (uint32_t t0 = blockIdx.z * kMoeConvChunk; t0 < run.n_tok; t0 += gridDim.z * kMoeConvChunk)
    moe_conv_chunk(c, t0, run.n_tok, x, run.a, run.row, k, ch, taps, wc, run.hist, res, scale, run.add, run.y,
                   run.keep);
}

__global__ __launch_bounds__(kThreads) void conv_dyn_kernel(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps,
                                                            uint32_t heads, const float* w, const float* dyn,
                                                            const float* hist, float res, float scale, float* y,
                                                            float* keep) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t i = (uint64_t) t * ch + c;
    if (keep) keep[i] = x[i];
    y[i] = conv_dyn_at(x, t, c, ch, taps, heads, w, dyn, hist, res, scale);
  }
}

// a block a token: single state-read pass for inverse RMS and all query dots, softmax, then s-outer/q-inner weighted sum
__global__ __launch_bounds__(kThreads) void attn_res_kernel(const float* query, uint32_t queries, const float* blocks,
                                                            uint32_t nb, uint32_t bs, const float* partial,
                                                            uint32_t dim, float eps, float scale, uint32_t n_tok,
                                                            float* out) {
  __shared__ float lds[kThreads];
  __shared__ float inv[INK2_MAX_RES], p[INK2_MAX_QUERIES][INK2_MAX_RES];
  const uint32_t t = blockIdx.x, ns = nb + 1;
  auto state = [&](uint32_t s) {
    return s < nb ? blocks + ((uint64_t) t * bs + s) * dim : partial + (uint64_t) t * dim;
  };
  for (uint32_t s = 0; s < ns; s++) {
    const float* v = state(s);
    float sq = 0.0f;
    float d[INK2_MAX_QUERIES] = {};
    for (uint32_t c = threadIdx.x; c < dim; c += kThreads) {
      const float vc = v[c];
      sq += vc * vc;
#pragma unroll
      for (uint32_t q = 0; q < INK2_MAX_QUERIES; q++)
        if (q < queries) d[q] += query[(uint64_t) q * dim + c] * vc;
    }
    sq = block_sum<kThreads>(sq, lds);
    const float inv_s = rsqrtf(sq / (float) dim + eps);
    if (!threadIdx.x) inv[s] = inv_s;
    for (uint32_t q = 0; q < queries; q++) {
      const float dq = block_sum<kThreads>(d[q], lds);
      if (!threadIdx.x) p[q][s] = dq * inv_s * scale;
    }
  }
  __syncthreads();
  if (threadIdx.x < queries) {
    float* r = p[threadIdx.x];
    float m = r[0], z = 0;
    for (uint32_t s = 1; s < ns; s++) m = fmaxf(m, r[s]);
    for (uint32_t s = 0; s < ns; s++) z += (r[s] = r[s] == -INFINITY ? 0.0f : expf(r[s] - m));
    for (uint32_t s = 0; s < ns; s++) r[s] = r[s] / z * inv[s];  // (the state's own normalization folded in)
  }
  __syncthreads();
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) {
    float o[INK2_MAX_QUERIES] = {};
    for (uint32_t s = 0; s < ns; s++) {
      const float vc = state(s)[c];
#pragma unroll
      for (uint32_t q = 0; q < INK2_MAX_QUERIES; q++)
        if (q < queries) o[q] += p[q][s] * vc;
    }
    for (uint32_t q = 0; q < queries; q++) out[((uint64_t) q * n_tok + t) * dim + c] = o[q];
  }
}

// attn_res split for a few tokens (one block a token is one CU's serial reductions): a block each state's square
// sum and each query's dot with it - attn_res_kernel's own sums - into scratch [n_tok][1 + queries][ns], then the
// softmax and the weighted sum a block a kThreads of dim, each value's arithmetic attn_res_kernel's: the same bits
constexpr uint32_t kResRun = 8;  // a 6144-wide state's 24 values a thread in 3 runs
__global__ __launch_bounds__(kThreads) void attn_res_dots_kernel(const float* query, uint32_t queries,
                                                                 const float* blocks, uint32_t nb, uint32_t bs,
                                                                 const float* partial, uint32_t dim, float* scratch) {
  __shared__ float lds[kThreads];
  const uint32_t s = blockIdx.x, y = blockIdx.y, t = blockIdx.z, ns = nb + 1;
  const float* v = s < nb ? blocks + ((uint64_t) t * bs + s) * dim : partial + (uint64_t) t * dim;
  float d = 0;  // (unrolled: a thread's loads in flight together, its adds in order)
  if (!y)
#pragma unroll kResRun
    for (uint32_t c = threadIdx.x; c < dim; c += kThreads) d += v[c] * v[c];
  else
#pragma unroll kResRun
    for (uint32_t c = threadIdx.x; c < dim; c += kThreads) d += query[(uint64_t) (y - 1) * dim + c] * v[c];
  d = block_sum<kThreads>(d, lds);
  if (!threadIdx.x) scratch[((uint64_t) t * (1 + queries) + y) * ns + s] = d;
}

// Fused attn_res dots for n_tok >= 4: reads v[c] once per (s, t) instead of (1 + queries) times; 0-ULP identical sums
__global__ __launch_bounds__(kThreads) void attn_res_dots_fused_kernel(const float* query, uint32_t queries,
                                                                       const float* blocks, uint32_t nb, uint32_t bs,
                                                                       const float* partial, uint32_t dim,
                                                                       float* scratch) {
  __shared__ float lds[kThreads];
  const uint32_t s = blockIdx.x, t = blockIdx.z, ns = nb + 1;
  const float* v = s < nb ? blocks + ((uint64_t) t * bs + s) * dim : partial + (uint64_t) t * dim;
  float d0 = 0.0f;
  float dq[INK2_MAX_QUERIES] = {};
#pragma unroll kResRun
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) {
    const float vc = v[c];
    d0 += vc * vc;
#pragma unroll
    for (uint32_t q = 0; q < INK2_MAX_QUERIES; q++)
      if (q < queries) dq[q] += query[(uint64_t) q * dim + c] * vc;
  }
  d0 = block_sum<kThreads>(d0, lds);
  if (!threadIdx.x) scratch[(uint64_t) t * (1 + queries) * ns + s] = d0;
  for (uint32_t q = 0; q < queries; q++) {
    const float r = block_sum<kThreads>(dq[q], lds);
    if (!threadIdx.x) scratch[((uint64_t) t * (1 + queries) + 1 + q) * ns + s] = r;
  }
}

__global__ __launch_bounds__(kThreads) void attn_res_mix_kernel(uint32_t queries, const float* blocks, uint32_t nb,
                                                                uint32_t bs, const float* partial, uint32_t dim,
                                                                float eps, float scale, uint32_t n_tok,
                                                                const float* scratch, float* out) {
  __shared__ float inv[INK2_MAX_RES], p[INK2_MAX_QUERIES][INK2_MAX_RES];
  const uint32_t t = blockIdx.y, ns = nb + 1;
  const float* sc = scratch + (uint64_t) t * (1 + queries) * ns;
  if (threadIdx.x < ns) inv[threadIdx.x] = rsqrtf(sc[threadIdx.x] / (float) dim + eps);
  __syncthreads();
  if (threadIdx.x < queries * ns) {
    const uint32_t q = threadIdx.x / ns, s = threadIdx.x % ns;
    p[q][s] = sc[(1 + q) * ns + s] * inv[s] * scale;
  }
  __syncthreads();
  if (threadIdx.x < queries) {
    float* r = p[threadIdx.x];
    float m = r[0], z = 0;
    for (uint32_t s = 1; s < ns; s++) m = fmaxf(m, r[s]);
    for (uint32_t s = 0; s < ns; s++) z += (r[s] = r[s] == -INFINITY ? 0.0f : expf(r[s] - m));
    for (uint32_t s = 0; s < ns; s++) r[s] = r[s] / z * inv[s];
  }
  __syncthreads();
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  float o[INK2_MAX_QUERIES] = {};
#pragma unroll kResRun
  for (uint32_t s = 0; s < ns; s++) {
    const float vc = (s < nb ? blocks + ((uint64_t) t * bs + s) * dim : partial + (uint64_t) t * dim)[c];
#pragma unroll
    for (uint32_t q = 0; q < INK2_MAX_QUERIES; q++)
      if (q < queries) o[q] += p[q][s] * vc;
  }
  for (uint32_t q = 0; q < queries; q++) out[((uint64_t) q * n_tok + t) * dim + c] = o[q];
}

constexpr float kNormClipEps = 1e-6f;  // L2 norm clipping denominator epsilon (upstream Inkling-2)

// token t's row j, by a block of NT threads: times w, the L2 clip, tau - a thread its values d = threadIdx.x + k NT
template <int NT>
__device__ inline void clip_row(float* row, uint32_t t, uint32_t j, uint32_t dim, const float* w, float clip,
                                Ink2Tau tau, float* lds) {
  float sq = 0;
  for (uint32_t d = threadIdx.x; d < dim; d += NT) {
    const float v = w ? row[d] * w[(uint64_t) j * dim + d] : row[d];
    row[d] = v, sq += v * v;
  }
  float f = 1.0f;
  if (clip > 0) f = fminf(1.0f, clip / (sqrtf(block_sum<NT>(sq, lds)) + kNormClipEps));
  if (tau.alpha > 0) f *= 1.0f + tau.alpha * logf(fmaxf(1.0f, (float) (tau.pos0 + t + 1) / tau.floor));
  for (uint32_t d = threadIdx.x; d < dim; d += NT) row[d] *= f;
}

// a block a row
__global__ __launch_bounds__(kThreads) void clip_rows_kernel(float* x, uint32_t per_tok, uint32_t dim, const float* w,
                                                             float clip, Ink2Tau tau) {
  __shared__ float lds[kThreads];
  const uint32_t r = blockIdx.x;
  clip_row<kThreads>(x + (uint64_t) r * dim, r / per_tok, r % per_tok, dim, w, clip, tau, lds);
}

constexpr uint32_t kChunk = INK2_MAX_HEAD;  // keys a pass: a thread a key, then a thread a value dim

// a block a (token, head), head_dim threads: the relative bias's row (rel . rel_proj, extent values), then the keys
// in chunks - a thread a key's logit, the chunk's max and sum folded into the running ones (online softmax), a
// thread a dim's weighted sum of the chunk's values
__global__ void attn_kernel(Ink2Attn a, const float* q, const float* rel, const float* sink, const float* gate,
                            uint32_t n_tok, const float* k, const float* v, uint32_t n_keys, const float* rel_proj,
                            float* out) {
  __shared__ float qs[INK2_MAX_HEAD], rl[INK2_MAX_EXTENT], p[kChunk], red[kChunk];
  const uint32_t t = blockIdx.x / a.heads, h = blockIdx.x % a.heads, kvh = h / (a.heads / a.kv_heads);
  const uint32_t D = a.head_dim, i = threadIdx.x, qi = n_keys - n_tok + t;
  qs[i] = q[((uint64_t) t * a.heads + h) * D + i];
  const float* rr = rel + ((uint64_t) t * a.heads + h) * a.d_rel;
  for (uint32_t e = i; e < a.extent; e += D) {
    float b = 0;
    for (uint32_t r = 0; r < a.d_rel; r++) b += rr[r] * rel_proj[(uint64_t) r * a.extent + e];
    rl[e] = b;
  }
  __syncthreads();
  const uint32_t lo = a.window && qi + 1 > a.window ? qi + 1 - a.window : 0;
  float m = sink[(uint64_t) t * a.heads + h], z = 1.0f, acc = 0;  // the sink: its logit, weight 1 at its max, value 0
  for (uint32_t s0 = lo; s0 <= qi; s0 += kChunk) {
    const uint32_t s = s0 + i, n = qi + 1 - s0 < kChunk ? qi + 1 - s0 : kChunk;
    float l = -INFINITY;
    if (i < n) {
      const float* kr = k + ((uint64_t) s * a.kv_heads + kvh) * D;
      float d = 0;
      for (uint32_t c = 0; c < D; c++) d += qs[c] * kr[c];
      const uint32_t dist = qi - s;
      l = d * a.scaling + (dist < a.extent ? rl[dist] : 0.0f);
    }
    const float cm = block_max<kChunk>(l, red), nm = fmaxf(m, cm);
    const float f = m == -INFINITY ? 0.0f : expf(m - nm);
    const float e = (i < n && nm > -INFINITY) ? expf(l - nm) : 0.0f;
    p[i] = e;
    const float cs = block_sum<kChunk>(e, red);
    z = z * f + cs, acc *= f, m = nm;
    for (uint32_t j = 0; j < n; j++) acc += p[j] * v[((uint64_t) (s0 + j) * a.kv_heads + kvh) * D + i];
    __syncthreads();
  }
  const uint64_t o = (uint64_t) t * a.heads * D + (uint64_t) h * D + i;
  out[o] = (z > 0.0f ? acc / z : 0.0f) * (gate ? sigmoid(gate[o]) : 1.0f);
}

}  // namespace

// Wave-parallel KV5 quantization: one 32-lane wave per 32-element block, zero LDS, zero stack arrays, NaN/Inf-safe
// and 0-ULP identical on finite inputs (__shfl_xor + __ballot pack nibbles & hi bits)
__device__ inline void kv5_wave(float v, uint32_t lane, uint32_t b, uint8_t* rec) {
  constexpr uint32_t H = INK2_MAX_HEAD;
  const bool any_nan = __ballot(isnan(v)) != 0u;
  float amax = fmaxf(0.0f, fabsf(v));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  int q = 16;
  float d = NAN;
  if (!any_nan) {
    const float d_raw = amax / 15.0f;
    d = isfinite(amax) ? fminf(d_raw, 65504.0f) : d_raw;
    const float inv = (d > 0.0f && isfinite(d)) ? 1.0f / d : 0.0f;
    const float id = isfinite(inv) ? inv : 0.0f;
    const float qv = isfinite(v) ? fminf(fmaxf(v * id, -15.0f), 15.0f) : (v > 0.0f ? 15.0f : -15.0f);
    q = (int) roundf(qv) + 16;
  }
  const int q_other = __shfl_xor(q, 1, 32);
  if ((lane & 1u) == 0u)
    rec[b * (INK2_KV8_BLOCK / 2) + (lane >> 1)] = (uint8_t) ((q & 15) | ((q_other & 15) << 4));
  const uint64_t hi_mask = __ballot((q >> 4) & 1);
  if (lane == 0) {
    const uint32_t hi = (uint32_t) hi_mask;
    __builtin_memcpy(rec + H / 2 + b * (INK2_KV8_BLOCK / 8), &hi, 4);
    const _Float16 dh = (_Float16) d;
    __builtin_memcpy(rec + H / 2 + H / 8 + 2 * b, &dh, 2);
  }
}

__global__ __launch_bounds__(kThreads) void to_kv5_kernel(const float* x, uint64_t blocks, uint8_t* y) {
  const uint64_t blk = (uint64_t) blockIdx.x * (kThreads / 32u) + (threadIdx.x >> 5);
  if (blk >= blocks) return;
  constexpr uint32_t per = INK2_MAX_HEAD / INK2_KV8_BLOCK;
  const uint64_t r = blk / per;
  const uint32_t b = (uint32_t) (blk % per), lane = threadIdx.x & 31u;
  kv5_wave(x[r * INK2_MAX_HEAD + b * INK2_KV8_BLOCK + lane], lane, b, y + r * INK2_KV5_RECORD);
}

extern "C" bool ink2_to_kv5(const float* x, uint64_t rows, uint8_t* y, void* stream) {
  constexpr uint64_t per = INK2_MAX_HEAD / INK2_KV8_BLOCK;
  constexpr uint64_t waves_per_blk = kThreads / 32u;
  if (!x || !y || !rows || rows > UINT64_MAX / per) return false;
  const uint64_t blocks = rows * per;
  const uint64_t gx = (blocks + waves_per_blk - 1) / waves_per_blk;
  if (!gx || gx > 0xffffffffull) return false;
  to_kv5_kernel<<<(uint32_t) gx, kThreads, 0, st(stream)>>>(x, blocks, y);
  return ok();
}

// Wave-parallel KV8 quantization: one 32-lane wave per 32-element block, NaN/Inf-safe, 0-ULP identical on finite inputs
__device__ inline void kv8_wave(float v, uint32_t lane, uint32_t b, uint8_t* rec) {
  const bool any_nan = __ballot(isnan(v)) != 0u;
  float amax = fmaxf(0.0f, fabsf(v));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  if (any_nan) {
    rec[b * INK2_KV8_BLOCK + lane] = 0u;
    if (lane == 0) {
      const _Float16 dh = (_Float16) NAN;
      __builtin_memcpy(rec + INK2_MAX_HEAD + 2 * b, &dh, 2);
    }
    return;
  }
  const float d_raw = amax / 127.0f;
  const float d = isfinite(amax) ? fminf(d_raw, 65504.0f) : d_raw;
  const float inv = (d > 0.0f && isfinite(d)) ? 1.0f / d : 0.0f;
  const float id = isfinite(inv) ? inv : 0.0f;
  const float qv = isfinite(v) ? fminf(fmaxf(v * id, -127.0f), 127.0f) : (v > 0.0f ? 127.0f : -127.0f);
  rec[b * INK2_KV8_BLOCK + lane] = (uint8_t) (int8_t) roundf(qv);
  if (lane == 0) {
    const _Float16 dh = (_Float16) d;
    __builtin_memcpy(rec + INK2_MAX_HEAD + 2 * b, &dh, 2);
  }
}

__global__ __launch_bounds__(kThreads) void to_kv8_kernel(const float* x, uint64_t blocks, uint8_t* y) {
  const uint64_t blk = (uint64_t) blockIdx.x * (kThreads / 32u) + (threadIdx.x >> 5);
  if (blk >= blocks) return;
  constexpr uint32_t per = INK2_MAX_HEAD / INK2_KV8_BLOCK;
  const uint64_t r = blk / per;
  const uint32_t b = (uint32_t) (blk % per), lane = threadIdx.x & 31u;
  kv8_wave(x[r * INK2_MAX_HEAD + b * INK2_KV8_BLOCK + lane], lane, b, y + r * INK2_KV8_RECORD);
}

extern "C" bool ink2_to_kv8(const float* x, uint64_t rows, uint8_t* y, void* stream) {
  constexpr uint64_t per = INK2_MAX_HEAD / INK2_KV8_BLOCK;
  constexpr uint64_t waves_per_blk = kThreads / 32u;
  if (!x || !y || !rows || rows > UINT64_MAX / per) return false;
  const uint64_t blocks = rows * per;
  const uint64_t gx = (blocks + waves_per_blk - 1) / waves_per_blk;
  if (!gx || gx > 0xffffffffull) return false;
  to_kv8_kernel<<<(uint32_t) gx, kThreads, 0, st(stream)>>>(x, blocks, y);
  return ok();
}

__global__ __launch_bounds__(kThreads) void to_f16_kernel(const float* x, uint64_t n, _Float16* y) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) y[i] = (_Float16) x[i];
}

extern "C" bool ink2_to_f16(const float* x, uint64_t n, uint16_t* y, void* stream) {
  if (!x || !y || !grid_ok(n)) return false;
  to_f16_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, (_Float16*) y);
  return ok();
}

// 128-thread (= INK2_MAX_HEAD = 4 waves) attention prep: 0 idle threads, 0 row[128] LDS, register-resident conv ->
// clip/norm -> wave-parallel KV8/KV5/f16 store, precomputed page_shift (0 runtime div). block_sum<128> produces the
// exact floating-point reduction tree as block_sum<256> with zero-padded upper half (0-ULP).
constexpr int kPrepThreads = INK2_MAX_HEAD;
__device__ inline void prep_row(const Ink2Prep& p, uint32_t b, uint32_t page_shift, float* lds) {
  const uint32_t H = p.heads, KV = p.kv_heads, D = INK2_MAX_HEAD, per = 2 * H + 2 * KV;
  const uint32_t t = b / per, r = b % per;
  if (r < H) return clip_row<kPrepThreads>(p.q + ((uint64_t) t * H + r) * D, t, r, D, p.q_w, p.q_clip, p.tau, lds);
  if (r < 2 * H) {
    const uint32_t j = r - H;
    return clip_row<kPrepThreads>(p.rel + ((uint64_t) t * H + j) * p.d_rel, t, j, p.d_rel, p.rel_w, p.rel_clip, p.tau,
                                  lds);
  }
  const bool key = r < 2 * H + KV;
  const uint32_t kvh = r - 2 * H - (key ? 0 : KV), ch = KV * D;
  const Ink2PrepKv& s = key ? p.k : p.v;
  const uint32_t d = threadIdx.x;
  const uint32_t c = kvh * D + d;
  if (s.keep) s.keep[(uint64_t) t * ch + c] = s.x[(uint64_t) t * ch + c];
  float v = s.dyn ? conv_dyn_at(s.x, t, c, ch, p.taps, KV, s.w, s.dyn, s.hist, p.conv_res, p.conv_scale)
                  : conv_at(s.x, t, c, ch, p.taps, s.w, s.hist, p.conv_res, p.conv_scale);
  if (key) {
    float f = 1.0f;
    if (p.k_clip > 0) f = fminf(1.0f, p.k_clip / (sqrtf(block_sum<kPrepThreads>(v * v, lds)) + kNormClipEps));
    v *= f;
  } else {
    const float rr = 1.0f / sqrtf(block_sum<kPrepThreads>(v * v, lds) / (float) D + p.eps);
    v = v * rr;
  }
  const uint64_t at = (uint64_t) t * KV + kvh;
  if (s.y) s.y[at * D + d] = v;
  const uint64_t dst_tok = p.block_table ? paged::phys_row(p.tau.pos0 + t, p.block_table, page_shift) : (uint64_t) t;
  const uint64_t dst_at = dst_tok * KV + kvh;
  if (!p.records) {
    osmos_keep(v);
    ((_Float16*) s.store)[dst_at * D + d] = (_Float16) v;
  } else if (key || p.v8)
    kv8_wave(v, d & 31u, d >> 5, (uint8_t*) s.store + dst_at * INK2_KV8_RECORD);
  else
    kv5_wave(v, d & 31u, d >> 5, (uint8_t*) s.store + dst_at * INK2_KV5_RECORD);
}

// a block `each` rows in turn, each prep_row's - the same work and order a row, so the same bits. a prompt's rows
// kPrepRows a block (190K blocks of one row at ~3K tokens were the dispatcher's, not the memory's); a decode's or a
// verify's one a block, as before (its few rows in parallel: kPrepRows a block there made a decode step slower)
constexpr uint32_t kPrepRows = 8, kPrepRowsFrom = 16384;
__global__ __launch_bounds__(kPrepThreads) void attn_prep_kernel(Ink2Prep p, uint32_t each, uint32_t page_shift) {
  __shared__ float lds[kPrepThreads];
  const uint32_t rows = p.n_tok * (2 * p.heads + 2 * p.kv_heads);
  for (uint32_t i = 0; i < each; i++) {
    const uint32_t b = blockIdx.x * each + i;
    if (b >= rows) break;
    prep_row(p, b, page_shift, lds);
    if (i + 1 < each) __syncthreads();  // (the next row's lds)
  }
}

template <uint32_t N>
struct PrepRuns {
  Ink2PrepRun r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kPrepThreads) void attn_prep_runs_kernel(Ink2PrepShared sh, PrepRuns<N> b, uint32_t each,
                                                                      uint32_t page_shift) {
  __shared__ float lds[kPrepThreads];
  const Ink2PrepRun& r = b.r[blockIdx.y];
  const Ink2Prep p = {r.n_tok,
                      sh.heads,
                      sh.kv_heads,
                      sh.head_dim,
                      sh.d_rel,
                      sh.taps,
                      r.q,
                      r.rel,
                      sh.q_w,
                      sh.rel_w,
                      sh.q_clip,
                      sh.rel_clip,
                      sh.k_clip,
                      sh.eps,
                      sh.conv_res,
                      sh.conv_scale,
                      {r.pos0, sh.alpha, sh.floor},
                      sh.records,
                      sh.v8,
                      {r.kx, sh.kw, r.kdyn, r.khist, r.ky, r.kkeep, r.kstore},
                      {r.vx, sh.vw, r.vdyn, r.vhist, r.vy, r.vkeep, r.vstore},
                      r.block_table,
                      sh.page_size};
  const uint32_t rows = r.n_tok * (2 * sh.heads + 2 * sh.kv_heads);
  for (uint32_t i = 0; i < each; i++) {
    const uint32_t bi = blockIdx.x * each + i;
    if (bi >= rows) break;
    prep_row(p, bi, page_shift, lds);
    if (i + 1 < each) __syncthreads();
  }
}

extern "C" bool ink2_attn_prep(const Ink2Prep* p, void* stream) {
  if (!p || !p->n_tok || !p->q || !p->rel || !p->heads || !p->kv_heads || p->head_dim != INK2_MAX_HEAD ||
      !p->d_rel || p->d_rel > INK2_MAX_HEAD || p->taps < 2 || p->taps > INK2_MAX_TAPS || !launches::eps_ok(p->eps) ||
      (p->tau.alpha > 0 && !(p->tau.floor > 0)) || (p->block_table != nullptr) != (p->page_size != 0) ||
      (p->page_size && !paged::is_pow2(p->page_size)))
    return false;
  for (const Ink2PrepKv* s : {&p->k, &p->v})
    if (!s->x || !s->w || !s->store) return false;
  const uint64_t per = 2ull * p->heads + 2ull * p->kv_heads, rows = (uint64_t) p->n_tok * per;
  if (rows > 0xffffffffull) return false;
  const uint32_t each = rows >= kPrepRowsFrom ? kPrepRows : 1;
  const uint64_t gx = (rows + each - 1) / each;
  if (gx > 0xffffffffull) return false;
  const uint32_t page_shift = p->page_size ? paged::ctz_u32(p->page_size) : 0u;
  attn_prep_kernel<<<(uint32_t) gx, kPrepThreads, 0, st(stream)>>>(*p, each, page_shift);
  return ok();
}

extern "C" bool ink2_attn_prep_runs(const Ink2PrepShared* sh, const Ink2PrepRun* runs, uint32_t n_runs, void* stream) {
  if (!sh || !runs || !n_runs || n_runs > INK2_RUNS_MAX || !sh->heads || !sh->kv_heads ||
      sh->head_dim != INK2_MAX_HEAD || !sh->d_rel || sh->d_rel > INK2_MAX_HEAD || sh->taps < 2 ||
      sh->taps > INK2_MAX_TAPS || !launches::eps_ok(sh->eps) || (sh->alpha > 0 && !(sh->floor > 0)) || !sh->kw ||
      !sh->vw || (sh->page_size && !paged::is_pow2(sh->page_size)))
    return false;
  if (n_runs == 1) {
    const Ink2PrepRun& r = runs[0];
    const Ink2Prep p = {r.n_tok,
                        sh->heads,
                        sh->kv_heads,
                        sh->head_dim,
                        sh->d_rel,
                        sh->taps,
                        r.q,
                        r.rel,
                        sh->q_w,
                        sh->rel_w,
                        sh->q_clip,
                        sh->rel_clip,
                        sh->k_clip,
                        sh->eps,
                        sh->conv_res,
                        sh->conv_scale,
                        {r.pos0, sh->alpha, sh->floor},
                        sh->records,
                        sh->v8,
                        {r.kx, sh->kw, r.kdyn, r.khist, r.ky, r.kkeep, r.kstore},
                        {r.vx, sh->vw, r.vdyn, r.vhist, r.vy, r.vkeep, r.vstore},
                        r.block_table,
                        sh->page_size};
    return ink2_attn_prep(&p, stream);
  }
  const uint64_t per = 2ull * sh->heads + 2ull * sh->kv_heads;
  uint64_t max_rows = 0;
  for (uint32_t i = 0; i < n_runs; i++) {
    const Ink2PrepRun& r = runs[i];
    if (!r.n_tok || !r.q || !r.rel || !r.kx || !r.kstore || !r.vx || !r.vstore ||
        (r.block_table != nullptr) != (sh->page_size != 0))
      return false;
    const uint64_t rows = (uint64_t) r.n_tok * per;
    if (rows > 0xffffffffull) return false;
    if (rows > max_rows) max_rows = rows;
  }
  const uint32_t each = max_rows >= kPrepRowsFrom ? kPrepRows : 1;
  const uint64_t gx = (max_rows + each - 1) / each;
  if (gx > 0xffffffffull) return false;
  const uint32_t page_shift = sh->page_size ? paged::ctz_u32(sh->page_size) : 0u;
  const dim3 g((uint32_t) gx, n_runs);
  if (n_runs <= 8) {
    PrepRuns<8> b{};
    for (uint32_t i = 0; i < n_runs; i++) b.r[i] = runs[i];
    attn_prep_runs_kernel<8><<<g, kPrepThreads, 0, st(stream)>>>(*sh, b, each, page_shift);
  } else {
    PrepRuns<INK2_RUNS_MAX> b{};
    for (uint32_t i = 0; i < n_runs; i++) b.r[i] = runs[i];
    attn_prep_runs_kernel<INK2_RUNS_MAX><<<g, kPrepThreads, 0, st(stream)>>>(*sh, b, each, page_shift);
  }
  return ok();
}

extern "C" bool ink2_clip_rows(float* x, uint32_t n_tok, uint32_t per_tok, uint32_t dim, const float* w, float clip,
                               Ink2Tau tau, void* stream) {
  const uint64_t blocks = (uint64_t) n_tok * per_tok;
  if (!x || !n_tok || !per_tok || blocks > 0xffffffffu || !dim || (tau.alpha > 0 && !(tau.floor > 0))) return false;
  clip_rows_kernel<<<(uint32_t) blocks, kThreads, 0, st(stream)>>>(x, per_tok, dim, w, clip, tau);
  return ok();
}

extern "C" bool ink2_attn(const Ink2Attn* a, const float* q, const float* rel, const float* sink, const float* gate,
                          uint32_t n_tok, const float* k, const float* v, uint32_t n_keys, const float* rel_proj,
                          float* out, void* stream) {
  if (!a || !q || !rel || !sink || !k || !v || !rel_proj || !out || !n_tok || n_tok > n_keys || !a->heads ||
      (uint64_t) n_tok * a->heads > 0xffffffffu || !std::isfinite(a->scaling) || a->head_dim != INK2_MAX_HEAD ||
      !a->kv_heads || a->heads % a->kv_heads || !a->d_rel || a->d_rel > INK2_MAX_REL || !a->extent ||
      a->extent > INK2_MAX_EXTENT)
    return false;
  attn_kernel<<<(uint32_t) ((uint64_t) n_tok * a->heads), a->head_dim, 0, st(stream)>>>(*a, q, rel, sink, gate, n_tok,
                                                                                        k, v, n_keys, rel_proj, out);
  return ok();
}

extern "C" bool ink2_moe_prep(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float route_scale,
                              uint32_t n_tok, int32_t* idx, float* w, uint32_t dim, uint32_t ff,
                              const Q4xExpertTiles* t, const float* scale, float* sg, float* su, float* a,
                              uint32_t* picks, void* stream) {
  const uint64_t P64 = (uint64_t) n_tok * k;
  if (!logits || !bias || !n_exp || n_exp > 32u * kPrepLane || !k || k > OPS_MAX_TOPK || k > n_exp || !n_tok ||
      P64 > moe_tiles::kPlaceInline || !idx || !w || !dim || !ff || !t || !t->cnt || !t->gidx || !t->hidx || !t->xg ||
      !t->yg || !t->xd || !t->yd || !t->where || !t->off || !scale || !sg || !su || !a || !picks)
    return false;
  const uint32_t P = (uint32_t) P64;
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
    if ((!t->tab[j] && (!t->base[j] || !t->bytes[j])) || !t->ptr[j]) return false;
  Q4xExpertBounds bd;
  q4x_expert_bounds(P, n_exp, &bd);
  if ((uint64_t) bd.slots * (dim > ff ? dim : ff) > 0xffffffffu) return false;
  Q4xExpertTiles tl = *t;
  uint32_t* scale_picks = picks;
  if (!tl.picks || tl.picks == picks) {
    tl.picks = picks;
    scale_picks = nullptr;  // tiles_block counts picks[e] += c without global atomics or double-increment
  }
  moe_prep_kernel<<<1, moe_tiles::kGroupThreads, 0, st(stream)>>>(logits, bias, n_exp, k, route_scale, n_tok, idx, w,
                                                                  dim, ff, tl, bd, scale, sg, su, a, scale_picks);
  return ok();
}

extern "C" bool ink2_moe_scales(const int32_t* ids, const float* w, const int32_t* where, const float* scale,
                                uint32_t n_exp, uint32_t n, float* sg, float* su, float* a, uint32_t* picks, void* stream) {
  if (!ids || !w || !where || !scale || !n_exp || !grid_ok(n) || !sg || !su || !a || !picks) return false;
  moe_scales_kernel<<<grid(n), kThreads, 0, st(stream)>>>(ids, w, where, scale, n_exp, n, sg, su, a, picks);
  return ok();
}

extern "C" bool ink2_loop_ctrl(const float* x, const float* m, const float* gain, const float* forget, uint64_t n,
                               float* out, void* stream) {
  if (!x || !m || !gain || !forget || !out || !grid_ok(n)) return false;
  loop_ctrl_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, m, gain, forget, n, out);
  return ok();
}

extern "C" bool ink2_loop_ctrl_many(const OpsCtrl* parts, uint32_t count, uint64_t n, void* stream) {
  if (!parts || !count || count > INK2_LOOP_CTRL_PARTS || !grid_ok(n)) return false;
  LoopCtrlParts ps = {};
  for (uint32_t c = 0; c < count; c++) {
    const OpsCtrl& p = parts[c];
    if (!p.x || !p.m || !p.gain || !p.forget || !p.out) return false;
    ps.p[c] = p;
  }
  loop_ctrl_many_kernel<<<dim3(grid(n), count), kThreads, 0, st(stream)>>>(ps, n);
  return ok();
}

extern "C" bool ink2_swiglu(const float* g, const float* u, uint32_t n, float gcap, float ucap, uint32_t n_tok,
                            float* h, void* stream) {
  if (!g || !u || !h || !n || !n_tok || !std::isfinite(gcap) || !(gcap > 0) || !std::isfinite(ucap) || !(ucap > 0))
    return false;
  const uint64_t all = (uint64_t) n * n_tok;
  if (!grid_ok(all)) return false;
  swiglu_kernel<<<grid(all), kThreads, 0, st(stream)>>>(g, u, all, gcap, ucap, h);
  return ok();
}

extern "C" bool ink2_swiglu_rows(const float* g, const float* u, const float* sg, const float* su, uint32_t n,
                                 float gcap, float ucap, uint32_t rows, float* h, void* stream) {
  if (!g || !u || !sg || !su || !h || !n || !rows || !std::isfinite(gcap) || !(gcap > 0) || !std::isfinite(ucap) ||
      !(ucap > 0))
    return false;
  const uint64_t all = (uint64_t) n * rows;
  if (!grid_ok(all)) return false;
  swiglu_rows_kernel<<<grid(all), kThreads, 0, st(stream)>>>(g, u, sg, su, n, all, gcap, ucap, h);
  return ok();
}

extern "C" bool ink2_swiglu_x16(const float* g, const float* u, const float* sg, const float* su, uint32_t n,
                                float gcap, float ucap, const int32_t* idx, uint32_t slots, void* x16,
                                int32_t* overflow, void* stream) {
  if (!g || !u || !sg || !su || !idx || !x16 || !overflow || !n || n % mm::kTile || !slots || !std::isfinite(gcap) ||
      !(gcap > 0) || !std::isfinite(ucap) || !(ucap > 0))
    return false;
  const uint64_t pad = ((uint64_t) slots + mm::kTile - 1) / mm::kTile * mm::kTile;
  if (pad > 0xffffffffull) return false;
  const uint64_t runs = pad * (n / kX16Run);
  if (!grid_ok(runs)) return false;
  if ((uintptr_t) g % 16 == 0 && (uintptr_t) u % 16 == 0)
    swiglu_x16_kernel<true><<<grid(runs), kThreads, 0, st(stream)>>>(g, u, sg, su, n, gcap, ucap, idx, slots,
                                                                     (_Float16*) x16, overflow);
  else
    swiglu_x16_kernel<false><<<grid(runs), kThreads, 0, st(stream)>>>(g, u, sg, su, n, gcap, ucap, idx, slots,
                                                                      (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool ink2_moe_sum(float* y, const float* x, const float* a, const int32_t* row, uint32_t k, uint32_t n_tok,
                             uint32_t dim, void* stream) {
  if (!y || !x || !a || !row || !k || !n_tok || !dim) return false;
  if (dim % 4 == 0 && (uintptr_t) y % 16 == 0 && (uintptr_t) x % 16 == 0) {
    const uint32_t d4 = dim / 4;
    if (!grid_ok(d4)) return false;
    moe_sum4_kernel<<<dim3(grid(d4), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
        (float4*) y, (const float4*) x, a, row, k, n_tok, d4);
  } else {
    if (!grid_ok(dim)) return false;
    moe_sum_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(y, x, a, row, k, n_tok, dim);
  }
  return ok();
}

extern "C" bool ink2_gram(const float* x, uint32_t n_tok, uint32_t dim, float* h, void* stream) {
  if (!x || !h || !n_tok || !dim) return false;
  const uint64_t tiles = ((uint64_t) dim + kGram - 1) / kGram;
  if (tiles > kMaxGridY) return false;
  const dim3 g((uint32_t) tiles, (uint32_t) tiles), b(kGram, kGram);
  gram_kernel<<<g, b, 0, st(stream)>>>(x, n_tok, dim, h);
  return ok();
}

extern "C" bool ink2_conv_keep(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, const float* w,
                               const float* hist, float res, float scale, const float* add, float* y, float* keep,
                               void* stream) {
  if (!x || !w || !y || !n_tok || !ch || taps < 2 || taps > INK2_MAX_TAPS || !grid_ok(ch)) return false;
  conv_kernel<<<dim3(grid(ch), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(x, n_tok, ch, taps, w, hist, res,
                                                                                    scale, add, y, keep);
  return ok();
}

extern "C" bool ink2_conv_keep_runs(const Ink2ConvRun* runs, uint32_t n_runs, uint32_t ch, uint32_t taps,
                                    const float* w, float res, float scale, void* stream) {
  if (!runs || !n_runs || n_runs > INK2_RUNS_MAX || !w || !ch || taps < 2 || taps > INK2_MAX_TAPS || !grid_ok(ch))
    return false;
  if (n_runs == 1)
    return ink2_conv_keep(runs[0].x, runs[0].n_tok, ch, taps, w, runs[0].hist, res, scale, runs[0].add, runs[0].y,
                          runs[0].keep, stream);
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].x || !runs[i].y || !runs[i].n_tok) return false;
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
  }
  const dim3 g(grid(ch), n_runs, launches::grid_y(max_tok));
  if (n_runs <= 8) {
    ConvRuns<8> b{};
    for (uint32_t i = 0; i < n_runs; i++) b.r[i] = runs[i];
    conv_runs_kernel<8><<<g, kThreads, 0, st(stream)>>>(b, ch, taps, w, res, scale);
  } else {
    ConvRuns<INK2_RUNS_MAX> b{};
    for (uint32_t i = 0; i < n_runs; i++) b.r[i] = runs[i];
    conv_runs_kernel<INK2_RUNS_MAX><<<g, kThreads, 0, st(stream)>>>(b, ch, taps, w, res, scale);
  }
  return ok();
}

extern "C" bool ink2_moe_conv(const float* x, const float* a, const int32_t* row, uint32_t k, uint32_t n_tok,
                              uint32_t ch, uint32_t taps, const float* w, const float* hist, float res, float scale,
                              const float* add, float* y, float* keep, void* stream) {
  if (!x || !a || !row || !k || !w || !y || !n_tok || !ch || taps < 2 || taps > INK2_MAX_TAPS || !grid_ok(ch))
    return false;
  const uint32_t chunks = (uint32_t) (((uint64_t) n_tok + kMoeConvChunk - 1) / kMoeConvChunk);
  moe_conv_kernel<<<dim3(grid(ch), launches::grid_y(chunks)), kThreads, 0, st(stream)>>>(
      x, a, row, k, n_tok, ch, taps, w, hist, res, scale, add, y, keep);
  return ok();
}

extern "C" bool ink2_moe_conv_runs(const float* x, uint32_t k, const Ink2MoeConvRun* runs, uint32_t n_runs, uint32_t ch,
                                   uint32_t taps, const float* w, float res, float scale, void* stream) {
  if (!x || !k || !runs || !n_runs || n_runs > INK2_RUNS_MAX || !w || !ch || taps < 2 || taps > INK2_MAX_TAPS ||
      !grid_ok(ch))
    return false;
  if (n_runs == 1)
    return ink2_moe_conv(x, runs[0].a, runs[0].row, k, runs[0].n_tok, ch, taps, w, runs[0].hist, res, scale,
                         runs[0].add, runs[0].y, runs[0].keep, stream);
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < n_runs; i++) {
    if (!runs[i].a || !runs[i].row || !runs[i].y || !runs[i].n_tok) return false;
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
  }
  const uint32_t chunks = (uint32_t) (((uint64_t) max_tok + kMoeConvChunk - 1) / kMoeConvChunk);
  const dim3 g(grid(ch), n_runs, launches::grid_y(chunks));
  if (n_runs <= 8) {
    MoeConvRuns<8> b{};
    for (uint32_t i = 0; i < n_runs; i++) b.r[i] = runs[i];
    moe_conv_runs_kernel<8><<<g, kThreads, 0, st(stream)>>>(x, k, b, ch, taps, w, res, scale);
  } else {
    MoeConvRuns<INK2_RUNS_MAX> b{};
    for (uint32_t i = 0; i < n_runs; i++) b.r[i] = runs[i];
    moe_conv_runs_kernel<INK2_RUNS_MAX><<<g, kThreads, 0, st(stream)>>>(x, k, b, ch, taps, w, res, scale);
  }
  return ok();
}

extern "C" bool ink2_conv(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, const float* w,
                          const float* hist, float res, float scale, float* y, void* stream) {
  return ink2_conv_keep(x, n_tok, ch, taps, w, hist, res, scale, nullptr, y, nullptr, stream);
}

extern "C" bool ink2_conv_dyn_keep(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t heads,
                                   const float* w, const float* dyn, const float* hist, float res, float scale,
                                   float* y, float* keep, void* stream) {
  if (!x || !w || !dyn || !y || !n_tok || !ch || taps < 2 || taps > INK2_MAX_TAPS || !heads || ch % heads ||
      !grid_ok(ch))
    return false;
  conv_dyn_kernel<<<dim3(grid(ch), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      x, n_tok, ch, taps, heads, w, dyn, hist, res, scale, y, keep);
  return ok();
}

extern "C" bool ink2_conv_dyn(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t heads,
                              const float* w, const float* dyn, const float* hist, float res, float scale, float* y,
                              void* stream) {
  return ink2_conv_dyn_keep(x, n_tok, ch, taps, heads, w, dyn, hist, res, scale, y, nullptr, stream);
}

extern "C" bool ink2_attn_res(const float* query, uint32_t queries, const float* blocks, uint32_t n_blocks,
                              uint32_t b_stride, const float* partial, uint32_t n_tok, uint32_t dim, float eps,
                              float scale, float* out, float* scratch, void* stream) {
  if (!query || !partial || !out || (n_blocks && !blocks) || !queries || queries > INK2_MAX_QUERIES ||
      n_blocks >= INK2_MAX_RES || n_blocks > b_stride || !n_tok || !dim || !launches::eps_ok(eps))
    return false;
  if (scratch && n_tok <= INK2_RES_SPLIT_TOKENS) {
    if (n_tok >= 4)
      attn_res_dots_fused_kernel<<<dim3(n_blocks + 1, 1, n_tok), kThreads, 0, st(stream)>>>(
          query, queries, blocks, n_blocks, b_stride, partial, dim, scratch);
    else
      attn_res_dots_kernel<<<dim3(n_blocks + 1, 1 + queries, n_tok), kThreads, 0, st(stream)>>>(
          query, queries, blocks, n_blocks, b_stride, partial, dim, scratch);
    if (!ok()) return false;
    attn_res_mix_kernel<<<dim3(grid(dim), n_tok), kThreads, 0, st(stream)>>>(
        queries, blocks, n_blocks, b_stride, partial, dim, eps, scale, n_tok, scratch, out);
    return ok();
  }
  attn_res_kernel<<<n_tok, kThreads, 0, st(stream)>>>(query, queries, blocks, n_blocks, b_stride, partial, dim, eps,
                                                      scale, n_tok, out);
  return ok();
}

__global__ __launch_bounds__(kThreads) void ink2_axpy_kernel(float* y, const float* x, uint64_t n, float a) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}

extern "C" bool ink2_axpy(float* y, const float* x, uint64_t n, float a, void* stream) {
  if (!y || !x || !grid_ok(n)) return false;
  ink2_axpy_kernel<<<grid(n), kThreads, 0, st(stream)>>>(y, x, n, a);
  return ok();
}

__global__ __launch_bounds__(kThreads) void softcap_slice_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                                                 uint32_t V, uint32_t VR, uint32_t rows, float cap) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= V) return;
  for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y)
    dst[(uint64_t) r * V + c] = cap * tanhf(src[(uint64_t) r * VR + c] / cap);
}

extern "C" bool ink2_softcap_slice(float* dst, const float* src, uint32_t V, uint32_t VR, uint32_t rows, float cap,
                                   void* stream) {
  if (!dst || !src || !V || V > VR || !rows || !std::isfinite(cap) || !(cap > 0.0f) || !grid_ok(V)) return false;
  softcap_slice_kernel<<<dim3(grid(V), launches::grid_y(rows)), kThreads, 0, st(stream)>>>(dst, src, V, VR, rows, cap);
  return ok();
}
