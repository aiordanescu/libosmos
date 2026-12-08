// a vision transformer's own steps (include/osmos/gpu/vit_ops.h): every sum in one fixed order, no atomics but the
// overflow flag - an image's bits the same every run
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "mm.h"
#include "port.h"

extern "C" {
#include "osmos/gpu/vit_ops.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kThreads = 256;
constexpr uint32_t kTile = VIT_TILE, kFrag = kTile * kTile;

__host__ __device__ inline uint32_t whole(uint32_t n, uint32_t m) { return (n + m - 1) / m * m; }

// ---- the patch embedding: a 64 x 64 tile of (tokens, outputs) a block, 4 x 4 a thread, K in steps of 16 ----

constexpr uint32_t kPeTile = 64, kPeK = 16;

__global__ void patch_embed_kernel(const float* px, uint32_t n, uint32_t k, const float* w, const float* b,
                                   uint32_t dim, const int32_t* taps, const float* wts, const float* pos, float* h) {
  __shared__ float xs[kPeTile][kPeK + 1], ws[kPeTile][kPeK + 1];
  const uint32_t t0 = blockIdx.y * kPeTile, o0 = blockIdx.x * kPeTile;
  const uint32_t tx = threadIdx.x % 16, ty = threadIdx.x / 16;  // outputs o0 + tx + 16 j, tokens t0 + ty + 16 i
  float acc[4][4] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += kPeK) {
    for (uint32_t e = threadIdx.x; e < kPeTile * kPeK; e += kThreads) {
      const uint32_t r = e / kPeK, c = e % kPeK;
      xs[r][c] = t0 + r < n && k0 + c < k ? px[(uint64_t) (t0 + r) * k + k0 + c] : 0.0f;
      ws[r][c] = o0 + r < dim && k0 + c < k ? w[(uint64_t) (o0 + r) * k + k0 + c] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t c = 0; c < kPeK; c++)
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(ws[tx + 16 * j][c], xs[ty + 16 * i][c], acc[i][j]);
    __syncthreads();
  }
  for (int i = 0; i < 4; i++) {
    const uint32_t t = t0 + ty + 16 * i;
    if (t >= n) continue;
    const int32_t* tp = taps + 4 * (uint64_t) t;
    const float* tw = wts + 4 * (uint64_t) t;
    for (int j = 0; j < 4; j++) {
      const uint32_t o = o0 + tx + 16 * j;
      if (o >= dim) continue;
      float p = pos[(uint64_t) tp[0] * dim + o] * tw[0];
      p = p + pos[(uint64_t) tp[1] * dim + o] * tw[1];
      p = p + pos[(uint64_t) tp[2] * dim + o] * tw[2];
      p = p + pos[(uint64_t) tp[3] * dim + o] * tw[3];
      h[(uint64_t) t * dim + o] = (acc[i][j] + b[o]) + p;
    }
  }
}

// ---- LayerNorm: a block a row, the mean and then the variance by block_sum's tree ----

__global__ void layernorm_kernel(const float* x, uint32_t n, uint32_t dim, const float* w, const float* b, float eps,
                                 float* y, _Float16* x16, uint32_t group, int32_t* overflow) {
  __shared__ float lds[kThreads];
  const uint32_t t = blockIdx.x, xts = group * dim, row = t / group, c0 = t % group * dim;
  if (t >= n) {  // a whole tile's pad rows (x16 alone)
    for (uint32_t c = threadIdx.x; c < dim; c += kThreads) x16[mm::x16_at(row, c0 + c, xts)] = (_Float16) 0.0f;
    return;
  }
  const float* xr = x + (uint64_t) t * dim;
  float s = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) s += xr[c];
  const float mean = block_sum<kThreads>(s, lds) / (float) dim;
  float v = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) {
    const float d = xr[c] - mean;
    v += d * d;
  }
  const float rstd = 1.0f / sqrtf(block_sum<kThreads>(v, lds) / (float) dim + eps);
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) {
    const float o = (xr[c] - mean) * rstd * w[c] + b[c];
    if (y) y[(uint64_t) t * dim + c] = o;
    if (x16) mm::x16_put(x16, row, c0 + c, xts, o, overflow);
  }
}

// ---- the MLP's bias and GELU, into the next matmul's tiled f16 ----

__device__ inline float gelu_tanh(float x) {  // ATen's GeluType::Tanh, F32
  const float kBeta = M_SQRT2 * M_2_SQRTPI * 0.5, kKappa = 0.044715f;
  const float cube = x * x * x, inner = kBeta * (x + kKappa * cube);
  return 0.5f * x * (1.0f + tanhf(inner));
}
__device__ inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * (float) M_SQRT1_2)); }

__global__ void bias_act_kernel(const float* y, uint32_t n, uint32_t cols, uint32_t ys, const float* b, VitAct act,
                                _Float16* x16, _Float16* x16_lo, uint32_t xts, uint32_t rows, int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) rows * xts) return;
  const uint32_t t = (uint32_t) (i / xts), c = (uint32_t) (i % xts);
  float v = 0.0f;
  if (t < n && c < cols) {
    const float z = y[(uint64_t) t * ys + c] + b[c];
    v = act == VIT_GELU_TANH ? gelu_tanh(z) : gelu_erf(z);
  }
  mm::x16_put(x16, t, c, xts, v, overflow);
  if (x16_lo) x16_lo[mm::x16_at(t, c, xts)] = (_Float16) (v - (float) (_Float16) v);
}

__global__ void residual_kernel(float* h, const float* y, const float* y2, const float* b, uint32_t dim,
                                uint64_t total) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= total) return;
  const float sum = y2 ? y[i] + y2[i] : y[i];
  const float add = b ? sum + b[i % dim] : sum;
  h[i] = h[i] + add;
}

__global__ void bias_kernel(float* y, const float* b, uint32_t dim, uint64_t total) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < total) y[i] = y[i] + b[i % dim];
}

// ---- the attention's operands: q and k rotated, all three f16 in tiles ----
// q, k: head h's tile of 16 rows (row tile rt) and 16 dims (dim tile dt) at ((h RT + rt) DT + dt) 256, row-major
// (row r's 16 dims contiguous: WMMA's A, and its B when the rows are keys). v transposed in the same tiles: dim d's
// 16 keys contiguous (WMMA's B with the keys its K)
__device__ inline uint64_t tile_at(uint32_t h, uint32_t rt, uint32_t dt, uint32_t RT, uint32_t DT) {
  return (((uint64_t) h * RT + rt) * DT + dt) * kFrag;
}

__global__ void qkv_rope_kernel(const float* qkv, const float* b, uint32_t n, uint32_t n_pad, uint32_t heads,
                                uint32_t hd, uint32_t gw, uint32_t merge, const float* cos_t, const float* sin_t,
                                _Float16* q16, _Float16* k16, _Float16* vt16, int32_t* overflow) {
  const uint32_t hdp = whole(hd, kTile), DT = hdp / kTile, RT = n_pad / kTile;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_pad * heads * hdp) return;
  const uint32_t d = (uint32_t) (i % hdp), h = (uint32_t) (i / hdp % heads), t = (uint32_t) (i / hdp / heads);
  const uint32_t dim = heads * hd, half = hd / 2, quarter = hd / 4;
  float q = 0.0f, k = 0.0f, v = 0.0f;
  if (t < n && d < hd) {
    const float* row = qkv + (uint64_t) t * 3 * dim;
    const uint32_t at = h * hd + d, partner = h * hd + (d < half ? d + half : d - half);
    v = row[2 * dim + at] + b[2 * dim + at];
    const uint32_t mm_ = merge * merge, block = t / mm_, in = t % mm_, bw = gw / merge;
    const uint32_t pr = block / bw * merge + in / merge, pc = block % bw * merge + in % merge;
    const uint32_t j = d % half;  // the pair's angle: its row's (j < quarter) or its column's
    const uint64_t ti = j < quarter ? (uint64_t) pr * quarter + j : (uint64_t) pc * quarter + (j - quarter);
    const float c = cos_t[ti], s = sin_t[ti];
    const float q0 = row[at] + b[at], qp = row[partner] + b[partner];
    const float k0 = row[dim + at] + b[dim + at], kp = row[dim + partner] + b[dim + partner];
    // transformers' (x cos) + (rotate_half(x) sin): rotate_half's first half -x2, its second x1
    q = d < half ? q0 * c + (-qp) * s : q0 * c + qp * s;
    k = d < half ? k0 * c + (-kp) * s : k0 * c + kp * s;
  }
  const uint32_t rt = t / kTile, r = t % kTile, dt = d / kTile, dc = d % kTile;
  const uint64_t base = tile_at(h, rt, dt, RT, DT), part = (uint64_t) n_pad * heads * hdp;  // the remainders after
  if (!(fabsf(q) <= mm::kF16Max && fabsf(k) <= mm::kF16Max && fabsf(v) <= mm::kF16Max)) atomicOr(overflow, 1);
  const _Float16 qh = (_Float16) q, kh = (_Float16) k;
  q16[base + r * kTile + dc] = qh, q16[part + base + r * kTile + dc] = (_Float16) (q - (float) qh);
  k16[base + r * kTile + dc] = kh, k16[part + base + r * kTile + dc] = (_Float16) (k - (float) kh);
  vt16[base + dc * kTile + r] = (_Float16) v;
}

// ---- the attention: a block 4 waves of 16 queries (VIT_QUERIES) of one head; the keys VIT_QUERIES a chunk through
// the LDS, each chunk's scores, the online softmax's running max and sum a row, P as f16 back through the LDS as
// WMMA's A, then P V into the output's tiles. every row's keys in order: its bits whatever the grid ----

constexpr int kWaves = VIT_QUERIES / kTile, kChunkTiles = VIT_QUERIES / kTile;

template <int DT>
__global__ __launch_bounds__(kWaves * 32) void attn_kernel(const _Float16* q16, const _Float16* k16,
                                                           const _Float16* vt16, uint32_t n, uint32_t n_pad,
                                                           uint32_t hd, float scale_log2, _Float16* x16,
                                                           uint32_t xts, int32_t* overflow) {
  __shared__ __attribute__((aligned(32))) _Float16 ks[2][kChunkTiles * DT * kFrag];  // k's f16, its remainder
  __shared__ __attribute__((aligned(32))) _Float16 vs[kChunkTiles * DT * kFrag];
  __shared__ __attribute__((aligned(32))) _Float16 ps[kWaves][kChunkTiles * kFrag];
  const uint32_t wave = threadIdx.x / 32, head = blockIdx.y, RT = n_pad / kTile;
  const uint32_t qt = blockIdx.x * kWaves + wave;
  const uint64_t part = (uint64_t) n_pad * gridDim.y * DT * kTile;
  osmos_fa qa[DT], ql[DT];
#pragma unroll
  for (int dt = 0; dt < DT; dt++) {
    qa[dt] = osmos_load_a(q16 + tile_at(head, qt, dt, RT, DT), kTile);
    ql[dt] = osmos_load_a(q16 + part + tile_at(head, qt, dt, RT, DT), kTile);
  }
  osmos_f8 o[DT];
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int dt = 0; dt < DT; dt++)
#pragma unroll
    for (int j = 0; j < 8; j++) o[dt][j] = 0.0f;
#pragma unroll
  for (int s = 0; s < osmos_slots; s++) m[s] = -INFINITY, l[s] = 0.0f;
  constexpr uint32_t kChunkHalves = kChunkTiles * DT * kFrag;
  for (uint32_t c0 = 0; c0 < n_pad; c0 += VIT_QUERIES) {
    __syncthreads();  // the chunk before read whole
    const uint4* kg = (const uint4*) (k16 + tile_at(head, c0 / kTile, 0, RT, DT));
    const uint4* kl = (const uint4*) (k16 + part + tile_at(head, c0 / kTile, 0, RT, DT));
    const uint4* vg = (const uint4*) (vt16 + tile_at(head, c0 / kTile, 0, RT, DT));
    for (uint32_t e = threadIdx.x; e < kChunkHalves / 8; e += kWaves * 32) {
      ((uint4*) ks[0])[e] = kg[e];
      ((uint4*) ks[1])[e] = kl[e];
      ((uint4*) vs)[e] = vg[e];
    }
    __syncthreads();
    osmos_f8 sc[kChunkTiles];
#pragma unroll
    for (int kt = 0; kt < kChunkTiles; kt++) {
      osmos_f8 acc = {}, hh = {};  // the remainders' products first, then the f16s': q k to ~2^-22, not f16's 2^-11
#pragma unroll
      for (int dt = 0; dt < DT; dt++) {
        const osmos_fb kb = osmos_load_b(ks[0] + (kt * DT + dt) * kFrag);
        acc = osmos_mma(ql[dt], kb, osmos_mma(qa[dt], osmos_load_b(ks[1] + (kt * DT + dt) * kFrag), acc));
        hh = osmos_mma(qa[dt], kb, hh);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = hh[j] + acc[j];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t key = c0 + kt * kTile + osmos_acc_col(j);
        acc[j] = key < n ? acc[j] * scale_log2 : -INFINITY;
      }
      sc[kt] = acc;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int s = osmos_slot(j);
      float mx = sc[0][j];
#pragma unroll
      for (int kt = 1; kt < kChunkTiles; kt++) mx = fmaxf(mx, sc[kt][j]);
      const float mn = fmaxf(m[s], osmos_row_max(mx));
      const float alpha = osmos_exp2f(m[s] - mn);
      float sum = 0.0f;
#pragma unroll
      for (int kt = 0; kt < kChunkTiles; kt++) {
        const float p = osmos_exp2f(sc[kt][j] - mn);
        sum += p;
        ps[wave][kt * kFrag + osmos_acc_row(j) * kTile + osmos_acc_col(j)] = (_Float16) p;
      }
      l[s] = l[s] * alpha + osmos_row_sum(sum);
      m[s] = mn;
#pragma unroll
      for (int dt = 0; dt < DT; dt++) o[dt][j] *= alpha;
    }
    __syncthreads();  // P whole in the LDS
#pragma unroll
    for (int kt = 0; kt < kChunkTiles; kt++) {
      const osmos_fa pa = osmos_load_a(ps[wave] + kt * kFrag, kTile);
#pragma unroll
      for (int dt = 0; dt < DT; dt++) o[dt] = osmos_mma(pa, osmos_load_b(vs + (kt * DT + dt) * kFrag), o[dt]);
    }
  }
  const uint32_t n16 = whole(n, kTile);
#pragma unroll
  for (int dt = 0; dt < DT; dt++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t row = qt * kTile + osmos_acc_row(j), d = dt * kTile + osmos_acc_col(j);
      if (row >= n16 || d >= hd) continue;
      const float v = row < n ? o[dt][j] / l[osmos_slot(j)] : 0.0f;
      mm::x16_put(x16, row, head * hd + d, xts, v, overflow);
    }
}

template <int DT>
bool attn_launch(const void* q16, const void* k16, const void* vt16, uint32_t n, uint32_t n_pad, uint32_t heads,
                 uint32_t hd, float scale, void* x16, int32_t* overflow, hipStream_t s) {
  const float scale_log2 = scale * (float) M_LOG2E;
  attn_kernel<DT><<<dim3(n_pad / VIT_QUERIES, heads), kWaves * 32, 0, s>>>(
      (const _Float16*) q16, (const _Float16*) k16, (const _Float16*) vt16, n, n_pad, hd, scale_log2,
      (_Float16*) x16, heads * hd, overflow);
  return ok();
}

}  // namespace

extern "C" bool vit_patch_embed(const float* px, uint32_t n, uint32_t k, const float* w, const float* b, uint32_t dim,
                                const int32_t* taps, const float* wts, const float* pos, float* h, void* stream) {
  if (!px || !n || !k || !w || !b || !dim || !taps || !wts || !pos || !h) return false;
  patch_embed_kernel<<<dim3(whole(dim, kPeTile) / kPeTile, whole(n, kPeTile) / kPeTile), kThreads, 0, st(stream)>>>(
      px, n, k, w, b, dim, taps, wts, pos, h);
  return ok();
}

extern "C" bool vit_layernorm(const float* x, uint32_t n, uint32_t dim, const float* w, const float* b, float eps,
                              float* y, void* x16, uint32_t group, int32_t* overflow, void* stream) {
  if (!x || !n || !dim || !w || !b || (!y && !x16) || !group || n % group || (x16 && (!overflow || (group * dim) % kTile)))
    return false;
  const uint32_t rows = x16 ? whole(n / group, kTile) * group : n;  // x16's whole tiles: their pad rows zero
  layernorm_kernel<<<rows, kThreads, 0, st(stream)>>>(x, n, dim, w, b, eps, y, (_Float16*) x16, group, overflow);
  return ok();
}

extern "C" bool vit_bias_act(const float* y, uint32_t n, uint32_t cols, uint32_t ys, const float* b, VitAct act,
                             void* x16, void* x16_lo, uint32_t xts, int32_t* overflow, void* stream) {
  if (!y || !n || !cols || ys < cols || !b || !x16 || xts < cols || xts % kTile || !overflow ||
      (act != VIT_GELU_TANH && act != VIT_GELU_ERF))
    return false;
  const uint32_t rows = whole(n, kTile);
  bias_act_kernel<<<launches::grid((uint64_t) rows * xts), kThreads, 0, st(stream)>>>(
      y, n, cols, ys, b, act, (_Float16*) x16, (_Float16*) x16_lo, xts, rows, overflow);
  return ok();
}

extern "C" bool vit_residual(float* h, const float* y, const float* y2, const float* b, uint32_t n, uint32_t dim,
                             void* stream) {
  if (!h || !y || !n || !dim) return false;
  const uint64_t total = (uint64_t) n * dim;
  residual_kernel<<<launches::grid(total), kThreads, 0, st(stream)>>>(h, y, y2, b, dim, total);
  return ok();
}

extern "C" bool vit_bias(float* y, const float* b, uint32_t n, uint32_t dim, void* stream) {
  if (!y || !b || !n || !dim) return false;
  const uint64_t total = (uint64_t) n * dim;
  bias_kernel<<<launches::grid(total), kThreads, 0, st(stream)>>>(y, b, dim, total);
  return ok();
}

extern "C" bool vit_qkv_rope(const float* qkv, const float* b, uint32_t n, uint32_t n_pad, uint32_t heads,
                             uint32_t head_dim, uint32_t gw, uint32_t merge, const float* cos_t, const float* sin_t,
                             void* q16, void* k16, void* vt16, int32_t* overflow, void* stream) {
  if (!qkv || !b || !n || n_pad < n || n_pad % VIT_QUERIES || !heads || !head_dim || head_dim % 4 ||
      head_dim > VIT_HEAD_MAX || !gw || !merge || gw % merge || !cos_t || !sin_t || !q16 || !k16 || !vt16 || !overflow)
    return false;
  const uint64_t total = (uint64_t) n_pad * heads * whole(head_dim, kTile);
  qkv_rope_kernel<<<launches::grid(total), kThreads, 0, st(stream)>>>(qkv, b, n, n_pad, heads, head_dim, gw, merge,
                                                                      cos_t, sin_t, (_Float16*) q16, (_Float16*) k16,
                                                                      (_Float16*) vt16, overflow);
  return ok();
}

extern "C" bool vit_attn(const void* q16, const void* k16, const void* vt16, uint32_t n, uint32_t n_pad,
                         uint32_t heads, uint32_t head_dim, float scale, void* x16, int32_t* overflow, void* stream) {
  if (!q16 || !k16 || !vt16 || !n || n_pad < n || n_pad % VIT_QUERIES || !heads || !head_dim ||
      head_dim > VIT_HEAD_MAX || (heads * head_dim) % kTile || !x16 || !overflow)
    return false;
  const hipStream_t s = st(stream);
  switch (whole(head_dim, kTile) / kTile) {
#define DT_CASE(d) \
  case d: return attn_launch<d>(q16, k16, vt16, n, n_pad, heads, head_dim, scale, x16, overflow, s);
    DT_CASE(1) DT_CASE(2) DT_CASE(3) DT_CASE(4) DT_CASE(5) DT_CASE(6) DT_CASE(7) DT_CASE(8)
#undef DT_CASE
    default: return false;
  }
}
