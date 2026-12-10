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
// caches xr in registers when dim <= 2048 (single global read of x instead of 3, identical sum order)

constexpr uint32_t kLnCache = 8;

__global__ void layernorm_kernel(const float* __restrict__ x, uint32_t n, uint32_t dim, const float* __restrict__ w,
                                 const float* __restrict__ b, float eps, float* __restrict__ y,
                                 _Float16* __restrict__ x16, uint32_t group, int32_t* overflow) {
  __shared__ float lds[kThreads];
  const uint32_t t = blockIdx.x, xts = group * dim, row = t / group, c0 = t % group * dim;
  if (t >= n) {  // a whole tile's pad rows (x16 alone)
    for (uint32_t c = threadIdx.x; c < dim; c += kThreads) x16[mm::x16_at(row, c0 + c, xts)] = (_Float16) 0.0f;
    return;
  }
  const float* xr = x + (uint64_t) t * dim;
  if (dim <= kThreads * kLnCache) {
    float xv[kLnCache];
    float s = 0.0f;
    for (uint32_t k = 0, c = threadIdx.x; c < dim; c += kThreads, k++) {
      const float val = xr[c];
      xv[k] = val;
      s += val;
    }
    const float mean = block_sum<kThreads>(s, lds) / (float) dim;
    float v = 0.0f;
    for (uint32_t k = 0, c = threadIdx.x; c < dim; c += kThreads, k++) {
      const float d = xv[k] - mean;
      v += d * d;
    }
    const float rstd = 1.0f / sqrtf(block_sum<kThreads>(v, lds) / (float) dim + eps);
    bool bad = false;
    for (uint32_t k = 0, c = threadIdx.x; c < dim; c += kThreads, k++) {
      const float o = (xv[k] - mean) * rstd * w[c] + b[c];
      if (y) y[(uint64_t) t * dim + c] = o;
      if (x16) {
        bad |= !(fabsf(o) <= mm::kF16Max);
        x16[mm::x16_at(row, c0 + c, xts)] = (_Float16) o;
      }
    }
    if (bad) atomicOr(overflow, 1);
    return;
  }
  float s = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) s += xr[c];
  const float mean = block_sum<kThreads>(s, lds) / (float) dim;
  float v = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) {
    const float d = xr[c] - mean;
    v += d * d;
  }
  const float rstd = 1.0f / sqrtf(block_sum<kThreads>(v, lds) / (float) dim + eps);
  bool bad = false;
  for (uint32_t c = threadIdx.x; c < dim; c += kThreads) {
    const float o = (xr[c] - mean) * rstd * w[c] + b[c];
    if (y) y[(uint64_t) t * dim + c] = o;
    if (x16) {
      bad |= !(fabsf(o) <= mm::kF16Max);
      x16[mm::x16_at(row, c0 + c, xts)] = (_Float16) o;
    }
  }
  if (bad) atomicOr(overflow, 1);
}

// ---- the MLP's bias and GELU, vectorized 8 columns/thread into contiguous 16-byte fragment-row stores ----

__device__ inline float gelu_tanh(float x) {  // ATen's GeluType::Tanh, F32
  const float kBeta = M_SQRT2 * M_2_SQRTPI * 0.5, kKappa = 0.044715f;
  const float cube = x * x * x, inner = kBeta * (x + kKappa * cube);
  return 0.5f * x * (1.0f + tanhf(inner));
}
__device__ inline float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * (float) M_SQRT1_2)); }

constexpr uint32_t kActVec = 8;

__global__ void bias_act_vec_kernel(const float* __restrict__ y, uint32_t n, uint32_t cols, uint32_t ys,
                                    const float* __restrict__ b, VitAct act, _Float16* __restrict__ x16,
                                    _Float16* __restrict__ x16_lo, uint32_t xts, bool aligned, int32_t* overflow) {
  const uint32_t c = (blockIdx.x * kThreads + threadIdx.x) * kActVec;
  const uint32_t t = blockIdx.y;
  if (c >= xts) return;
  float v[kActVec] = {};
  if (t < n && c < cols) {
    if (aligned && c + kActVec <= cols) {
      const float4* yp = (const float4*) (y + (uint64_t) t * ys + c);
      const float4* bp = (const float4*) (b + c);
      const float4 y0 = yp[0], y1 = yp[1], b0 = bp[0], b1 = bp[1];
      const float z[kActVec] = {y0.x + b0.x, y0.y + b0.y, y0.z + b0.z, y0.w + b0.w,
                                y1.x + b1.x, y1.y + b1.y, y1.z + b1.z, y1.w + b1.w};
      if (act == VIT_GELU_TANH) {
#pragma unroll
        for (uint32_t e = 0; e < kActVec; e++) v[e] = gelu_tanh(z[e]);
      } else {
#pragma unroll
        for (uint32_t e = 0; e < kActVec; e++) v[e] = gelu_erf(z[e]);
      }
    } else {
      const float* yr = y + (uint64_t) t * ys;
#pragma unroll
      for (uint32_t e = 0; e < kActVec; e++) {
        if (c + e < cols) {
          const float z = yr[c + e] + b[c + e];
          v[e] = act == VIT_GELU_TANH ? gelu_tanh(z) : gelu_erf(z);
        }
      }
    }
  }
  __attribute__((aligned(16))) _Float16 hi[kActVec], lo[kActVec];
  bool bad = false;
#pragma unroll
  for (uint32_t e = 0; e < kActVec; e++) {
    bad |= !(fabsf(v[e]) <= mm::kF16Max);
    const _Float16 h = (_Float16) v[e];
    hi[e] = h;
    if (x16_lo) lo[e] = (_Float16) (v[e] - (float) h);
  }
  if (bad) atomicOr(overflow, 1);
  const uint64_t off = mm::x16_at(t, c, xts);
  *(uint4*) (x16 + off) = *(const uint4*) hi;
  if (x16_lo) *(uint4*) (x16_lo + off) = *(const uint4*) lo;
}

__global__ void residual_vec_kernel(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ y2,
                                    const float* __restrict__ b, uint32_t dim4) {
  const uint32_t c4 = blockIdx.x * kThreads + threadIdx.x;
  const uint32_t t = blockIdx.y;
  if (c4 >= dim4) return;
  const uint64_t idx = (uint64_t) t * dim4 + c4;
  float4 hv = ((const float4*) h)[idx];
  const float4 yv = ((const float4*) y)[idx];
  float4 sum = yv;
  if (y2) {
    const float4 y2v = ((const float4*) y2)[idx];
    sum.x = yv.x + y2v.x, sum.y = yv.y + y2v.y, sum.z = yv.z + y2v.z, sum.w = yv.w + y2v.w;
  }
  if (b) {
    const float4 bv = ((const float4*) b)[c4];
    sum.x = sum.x + bv.x, sum.y = sum.y + bv.y, sum.z = sum.z + bv.z, sum.w = sum.w + bv.w;
  }
  hv.x = hv.x + sum.x, hv.y = hv.y + sum.y, hv.z = hv.z + sum.z, hv.w = hv.w + sum.w;
  ((float4*) h)[idx] = hv;
}

__global__ void residual_kernel(float* h, const float* y, const float* y2, const float* b, uint32_t dim,
                                uint64_t total) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= total) return;
  const float sum = y2 ? y[i] + y2[i] : y[i];
  const float add = b ? sum + b[i % dim] : sum;
  h[i] = h[i] + add;
}

__global__ void bias_vec_kernel(float* __restrict__ y, const float* __restrict__ b, uint32_t dim4) {
  const uint32_t c4 = blockIdx.x * kThreads + threadIdx.x;
  const uint32_t t = blockIdx.y;
  if (c4 >= dim4) return;
  const uint64_t idx = (uint64_t) t * dim4 + c4;
  float4 yv = ((const float4*) y)[idx];
  const float4 bv = ((const float4*) b)[c4];
  yv.x = yv.x + bv.x, yv.y = yv.y + bv.y, yv.z = yv.z + bv.z, yv.w = yv.w + bv.w;
  ((float4*) y)[idx] = yv;
}

__global__ void bias_kernel(float* y, const float* b, uint32_t dim, uint64_t total) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < total) y[i] = y[i] + b[i % dim];
}

// ---- fused BF16 attn_out + bias + residual (Short<kBF16>: SL=64, W=1, BM=64, BN=256, 18.4 KB LDS) ----

__global__ __launch_bounds__(256) void out_residual_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                           const _Float16* __restrict__ x16, uint32_t n,
                                                           const float* __restrict__ bias, float* __restrict__ h) {
  constexpr int RM = 2, RN = 4, WR = 2, WC = 4;
  constexpr int SL = 64, G = SL / kTile;
  constexpr int BM = kTile * RM * WR, BN = kTile * RN * WC;  // 64 rows x 256 tokens
  constexpr int RL = SL + mm::kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");

  __shared__ __attribute__((aligned(32))) _Float16 lds2[2][BM * RL];
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.y * BN;
  if (row0 >= rows) return;
  const int wave = threadIdx.x / mm::kWave;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n;
    xb[j] = x16 + mm::x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  mm::f8 acc[RM][RN];
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc[i][j] = mm::f8{};

  const uint32_t slabs = cols / SL;
  auto decode = [&](uint32_t k0, quant::h8* out) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
      const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
      int kk;
      out[c] = quant::decode_h<quant::kBF16>(quant::at<quant::kBF16>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
    }
  };
  auto put = [&](_Float16* buf, const quant::h8* v) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
      *(quant::h8*) (buf + r * RL + ck * quant::kChunk) = v[c];
    }
  };

  quant::h8 v0[CH];
  decode(0, v0);
  put(lds2[0], v0);
  __syncthreads();

  int cur = 0;
  for (uint32_t sl = 0; sl < slabs; sl++) {
    const uint32_t k0 = sl * SL;
    quant::h8 v_next[CH];
    if (sl + 1 < slabs) decode((sl + 1) * SL, v_next);
    const _Float16* lds = lds2[cur];
#pragma unroll
    for (int g = 0; g < G; g++) {
      osmos_fa a[RM];
      osmos_fb b[RN];
#pragma unroll
      for (int i = 0; i < RM; i++) a[i] = osmos_load_a(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
#pragma unroll
      for (int j = 0; j < RN; j++) b[j] = osmos_load_b(xb[j] + (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
      for (int j = 0; j < RN; j++)
        if (live[j])
#pragma unroll
          for (int i = 0; i < RM; i++) acc[i][j] = osmos_mma(a[i], b[j], acc[i][j]);
    }
    if (sl + 1 < slabs) {
      put(lds2[cur ^ 1], v_next);
      __syncthreads();
      cur ^= 1;
    }
  }

  __syncthreads();  // lds2 free for coalesced 32-row epilogue (8 waves x 16 tokens x 32 floats = 16 KB <= 18.4 KB)
  float* ep = (float*) lds2 + wave * (kTile * (RM * kTile));
  const int lane = threadIdx.x % mm::kWave;
  const uint32_t rbase = row0 + wr * (RM * kTile);
  const uint32_t row_out = rbase + (uint32_t) lane;
  const float bv = bias && row_out < rows ? bias[row_out] : 0.0f;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    if (!live[j]) continue;
#pragma unroll
    for (int i = 0; i < RM; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) ep[osmos_acc_col(e) * (RM * kTile) + i * kTile + osmos_acc_row(e)] = acc[i][j][e];
    osmos_wave_barrier();
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    if (row_out < rows) {
#pragma unroll
      for (uint32_t c = 0; c < kTile; c++) {
        const uint32_t t = t0 + c;
        if (t < n) {
          const float v = ep[c * (RM * kTile) + lane];
          const float add = bias ? v + bv : v;
          const uint64_t idx = (uint64_t) t * rows + row_out;
          h[idx] = h[idx] + add;
        }
      }
    }
    osmos_wave_barrier();
  }
}

// ---- fused BF16 ffn_up + bias + GELU + dual-part tiled f16 output (Short<kBF16>: SL=64, W=1, 18.4 KB LDS) ----
// writes tiled (x16_out, x16_lo) directly without ever touching global F32 intermediate v->t; zeroes pad cols/rows

__global__ __launch_bounds__(256) void up_bias_act_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                          const _Float16* __restrict__ x16_in, uint32_t n,
                                                          const float* __restrict__ bias, VitAct act,
                                                          _Float16* __restrict__ x16_out, _Float16* __restrict__ x16_lo,
                                                          uint32_t xts, int32_t* overflow) {
  constexpr int RM = 2, RN = 4, WR = 2, WC = 4;
  constexpr int SL = 64, G = SL / kTile;
  constexpr int BM = kTile * RM * WR, BN = kTile * RN * WC;  // 64 rows x 256 tokens
  constexpr int RL = SL + mm::kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");

  __shared__ __attribute__((aligned(32))) _Float16 lds2[2][BM * RL];
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.y * BN;
  if (row0 >= xts) return;
  const uint32_t n16 = whole(n, kTile);
  const int wave = threadIdx.x / mm::kWave;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n;
    xb[j] = x16_in + mm::x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  mm::f8 acc[RM][RN];
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc[i][j] = mm::f8{};

  if (row0 < rows && c0 < n) {
    const uint32_t slabs = cols / SL;
    auto decode = [&](uint32_t k0, quant::h8* out) {
#pragma unroll
      for (int c = 0; c < CH; c++) {
        const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
        const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
        int kk;
        out[c] = quant::decode_h<quant::kBF16>(quant::at<quant::kBF16>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
      }
    };
    auto put = [&](_Float16* buf, const quant::h8* v) {
#pragma unroll
      for (int c = 0; c < CH; c++) {
        const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
        *(quant::h8*) (buf + r * RL + ck * quant::kChunk) = v[c];
      }
    };

    quant::h8 v0[CH];
    decode(0, v0);
    put(lds2[0], v0);
    __syncthreads();

    int cur = 0;
    for (uint32_t sl = 0; sl < slabs; sl++) {
      const uint32_t k0 = sl * SL;
      quant::h8 v_next[CH];
      if (sl + 1 < slabs) decode((sl + 1) * SL, v_next);
      const _Float16* lds = lds2[cur];
#pragma unroll
      for (int g = 0; g < G; g++) {
        osmos_fa a[RM];
        osmos_fb b[RN];
#pragma unroll
        for (int i = 0; i < RM; i++) a[i] = osmos_load_a(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
#pragma unroll
        for (int j = 0; j < RN; j++) b[j] = osmos_load_b(xb[j] + (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
        for (int j = 0; j < RN; j++)
          if (live[j])
#pragma unroll
            for (int i = 0; i < RM; i++) acc[i][j] = osmos_mma(a[i], b[j], acc[i][j]);
      }
      if (sl + 1 < slabs) {
        put(lds2[cur ^ 1], v_next);
        __syncthreads();
        cur ^= 1;
      }
    }
  }

  __syncthreads();  // lds2 free for coalesced uint4 fragment epilogue (8 waves x 2 x 512 halves = 16 KB <= 18.4 KB)
  _Float16* ep_hi = (_Float16*) lds2 + wave * (2 * kTile * RM * kTile);
  _Float16* ep_lo = ep_hi + kTile * RM * kTile;
  const int lane = threadIdx.x % mm::kWave;
  const uint32_t rbase = row0 + wr * (RM * kTile);
  bool bad = false;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    if (t0 >= n16) continue;
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r = rbase + i * kTile;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t col = osmos_acc_col(e), rr = osmos_acc_row(e);
        const uint32_t t = t0 + col, row = r + rr;
        float val = 0.0f;
        if (t < n && row < rows) {
          const float z = acc[i][j][e] + bias[row];
          val = act == VIT_GELU_TANH ? gelu_tanh(z) : gelu_erf(z);
          bad |= !(fabsf(val) <= mm::kF16Max);
        }
        const _Float16 hv = (_Float16) val;
        ep_hi[col * (RM * kTile) + i * kTile + rr] = hv;
        if (x16_lo) ep_lo[col * (RM * kTile) + i * kTile + rr] = (_Float16) (val - (float) hv);
      }
    }
    osmos_wave_barrier();
    // 32 lanes = 16 tokens x 2 half-rows (8 halves = 1 uint4 each): one coalesced 512B fragment write per i
    const uint32_t c = (uint32_t) lane / 2, h8 = ((uint32_t) lane % 2) * 8;
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r = rbase + i * kTile;
      if (r >= xts) continue;
      const uint64_t off = mm::x16_at(t0 + c, r + h8, xts);
      *(uint4*) (x16_out + off) = *(const uint4*) (&ep_hi[c * (RM * kTile) + i * kTile + h8]);
      if (x16_lo) *(uint4*) (x16_lo + off) = *(const uint4*) (&ep_lo[c * (RM * kTile) + i * kTile + h8]);
    }
    osmos_wave_barrier();
  }
  if (bad) atomicOr(overflow, 1);
}

// ---- fused BF16 ffn_down dual-x16 GEMM + bias + residual ----
// RM=2, RN=2 -> BM=64 rows x BN=128 tokens: preserves 2x x16 reuse per row tile, reads down_w ONCE per slab,
// double-buffered LDS = 34.8 KB (1 barrier/slab), coalesced 32-row LDS epilogue, mm's Shape<128, 8, 8> order

__global__ __launch_bounds__(256) void down_dual_residual_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                 uint32_t cols, const _Float16* __restrict__ x16_hi,
                                                                 const _Float16* __restrict__ x16_lo, uint32_t n,
                                                                 const float* __restrict__ bias, float* __restrict__ h) {
  using S = mm::Shape<128, 8, 8>;
  constexpr int RM = 2, RN = 2, WR = 2, WC = 4;
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves;
  constexpr int BM = kTile * RM * WR, BN = kTile * RN * WC;  // 64 rows x 128 tokens
  constexpr int RL = SL + mm::kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");

  __shared__ __attribute__((aligned(32))) _Float16 lds2[2][BM * RL];
  const uint32_t row0 = blockIdx.x * BM, c0 = blockIdx.y * BN;
  if (row0 >= rows) return;
  const int wave = threadIdx.x / mm::kWave;
  const int wr = wave / WC, wc = wave % WC;
  const _Float16 *xb_hi[RN], *xb_lo[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n;
    const uint64_t off = mm::x16_at(t0 < n ? t0 : c0, 0, cols);
    xb_hi[j] = x16_hi + off;
    xb_lo[j] = x16_lo + off;
  }

  mm::f8 run_hi[RM][RN], acc_hi[RM][RN], run_lo[RM][RN], acc_lo[RM][RN];
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc_hi[i][j] = mm::f8{}, acc_lo[i][j] = mm::f8{};

  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;

  auto decode = [&](uint32_t k0, quant::h8* out) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
      const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
      int kk;
      out[c] = quant::decode_h<quant::kBF16>(quant::at<quant::kBF16>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
    }
  };
  auto put = [&](_Float16* buf, const quant::h8* v) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
      *(quant::h8*) (buf + r * RL + ck * quant::kChunk) = v[c];
    }
  };

  quant::h8 v_cur[CH];
  decode(0, v_cur);
  put(lds2[0], v_cur);
  __syncthreads();

  int p = 0, cur = 0;
  uint32_t sl = 0;
  for (;;) {
    const uint32_t k0 = sl * SL;
    const bool more_p = sl + W < slabs;
    const int np = more_p ? p : p + 1;
    const uint32_t nsl = more_p ? sl + W : (uint32_t) np;
    const bool next = np < nparts;
    quant::h8 v_next[CH];
    if (next) decode(nsl * SL, v_next);
    const _Float16* lds = lds2[cur];
#pragma unroll
    for (int g = 0; g < G; g++) {
      osmos_fa a[RM];
      osmos_fb bhi[RN], blo[RN];
#pragma unroll
      for (int i = 0; i < RM; i++) a[i] = osmos_load_a(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
#pragma unroll
      for (int j = 0; j < RN; j++) {
        const uint64_t goff = (uint64_t) (k0 / kTile + g) * kFrag;
        bhi[j] = osmos_load_b(xb_hi[j] + goff);
        blo[j] = osmos_load_b(xb_lo[j] + goff);
      }
#pragma unroll
      for (int j = 0; j < RN; j++)
        if (live[j]) {
#pragma unroll
          for (int i = 0; i < RM; i++) acc_hi[i][j] = osmos_mma(a[i], bhi[j], acc_hi[i][j]);
#pragma unroll
          for (int i = 0; i < RM; i++) acc_lo[i][j] = osmos_mma(a[i], blo[j], acc_lo[i][j]);
        }
    }
    if (!more_p) {
#pragma unroll
      for (int i = 0; i < RM; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) {
          if (p == 0) {
            run_hi[i][j] = acc_hi[i][j];
            run_lo[i][j] = acc_lo[i][j];
          } else {
#pragma unroll
            for (int e = 0; e < 8; e++) {
              run_hi[i][j][e] += acc_hi[i][j][e];
              run_lo[i][j][e] += acc_lo[i][j][e];
            }
          }
          acc_hi[i][j] = mm::f8{};
          acc_lo[i][j] = mm::f8{};
        }
    }
    if (!next) break;
    put(lds2[cur ^ 1], v_next);
    __syncthreads();
    cur ^= 1, p = np, sl = nsl;
  }

  __syncthreads();  // lds2 free for coalesced 32-row epilogue (16 KB <= 34.8 KB)
  float* ep = (float*) lds2 + wave * (kTile * (RM * kTile));
  const int lane = threadIdx.x % mm::kWave;
  const uint32_t rbase = row0 + wr * (RM * kTile);
  const uint32_t row_out = rbase + (uint32_t) lane;
  const float bv = bias && row_out < rows ? bias[row_out] : 0.0f;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    if (!live[j]) continue;
#pragma unroll
    for (int i = 0; i < RM; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float sh = slabs < (uint32_t) W ? run_hi[i][j][e] + 0.0f : run_hi[i][j][e];
        const float sl_ = slabs < (uint32_t) W ? run_lo[i][j][e] + 0.0f : run_lo[i][j][e];
        ep[osmos_acc_col(e) * (RM * kTile) + i * kTile + osmos_acc_row(e)] = sh + sl_;
      }
    osmos_wave_barrier();
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    if (row_out < rows) {
#pragma unroll
      for (uint32_t c = 0; c < kTile; c++) {
        const uint32_t t = t0 + c;
        if (t < n) {
          const float sum = ep[c * (RM * kTile) + lane];
          const float add = bias ? sum + bv : sum;
          const uint64_t idx = (uint64_t) t * rows + row_out;
          h[idx] = h[idx] + add;
        }
      }
    }
    osmos_wave_barrier();
  }
}

// ---- the attention's operands: q and k rotated, all three f16 in tiles ----
// one 256-thread block per (head, 16-token row tile): pairs (d, d + half) loaded once, staged into LDS for
// coalesced uint4 fragment writes including transposed vt16 (zero 64-bit divisions, bit-exact)

__device__ inline uint64_t tile_at(uint32_t h, uint32_t rt, uint32_t dt, uint32_t RT, uint32_t DT) {
  return (((uint64_t) h * RT + rt) * DT + dt) * kFrag;
}

constexpr uint32_t kQrVStride = VIT_HEAD_MAX + 2;  // 260 B = 65 banks -> gcd(65, 32) = 1 (zero transpose conflicts)

__global__ __launch_bounds__(kThreads) void qkv_rope_tile_kernel(const float* __restrict__ qkv,
                                                                 const float* __restrict__ b, uint32_t n,
                                                                 uint32_t n_pad, uint32_t heads, uint32_t hd,
                                                                 uint32_t gw, uint32_t merge,
                                                                 const float* __restrict__ cos_t,
                                                                 const float* __restrict__ sin_t,
                                                                 _Float16* __restrict__ q16, _Float16* __restrict__ k16,
                                                                 _Float16* __restrict__ vt16, int32_t* overflow) {
  __shared__ __attribute__((aligned(16))) _Float16 s_qh[kTile][VIT_HEAD_MAX];
  __shared__ __attribute__((aligned(16))) _Float16 s_ql[kTile][VIT_HEAD_MAX];
  __shared__ __attribute__((aligned(16))) _Float16 s_kh[kTile][VIT_HEAD_MAX];
  __shared__ __attribute__((aligned(16))) _Float16 s_kl[kTile][VIT_HEAD_MAX];
  __shared__ __attribute__((aligned(16))) _Float16 s_v[kTile][kQrVStride];

  const uint32_t h = blockIdx.x, rt = blockIdx.y;
  const uint32_t hdp = whole(hd, kTile), DT = hdp / kTile, RT = n_pad / kTile;
  const uint32_t r = threadIdx.x / 16, lane = threadIdx.x % 16;
  const uint32_t t = rt * kTile + r;
  const uint32_t dim = heads * hd, half = hd / 2, quarter = hd / 4;

  bool bad = false;
  if (t < n) {
    const uint32_t mm_ = merge * merge, block = t / mm_, in = t % mm_, bw = gw / merge;
    const uint32_t pr = block / bw * merge + in / merge, pc = block % bw * merge + in % merge;
    const float* row = qkv + (uint64_t) t * 3 * dim;
    const uint32_t hbase = h * hd;
    for (uint32_t d = lane; d < half; d += 16) {
      const uint32_t d2 = d + half;
      const uint64_t ti = d < quarter ? (uint64_t) pr * quarter + d : (uint64_t) pc * quarter + (d - quarter);
      const float c = cos_t[ti], s = sin_t[ti];
      const uint32_t a0 = hbase + d, a1 = hbase + d2;
      const float q0 = row[a0] + b[a0], q1 = row[a1] + b[a1];
      const float k0 = row[dim + a0] + b[dim + a0], k1 = row[dim + a1] + b[dim + a1];
      const float v0 = row[2 * dim + a0] + b[2 * dim + a0], v1 = row[2 * dim + a1] + b[2 * dim + a1];
      const float qa = q0 * c + (-q1) * s, qb = q1 * c + q0 * s;
      const float ka = k0 * c + (-k1) * s, kb = k1 * c + k0 * s;
      bad |= !(fabsf(qa) <= mm::kF16Max && fabsf(qb) <= mm::kF16Max && fabsf(ka) <= mm::kF16Max &&
               fabsf(kb) <= mm::kF16Max && fabsf(v0) <= mm::kF16Max && fabsf(v1) <= mm::kF16Max);
      const _Float16 qah = (_Float16) qa, qbh = (_Float16) qb;
      const _Float16 kah = (_Float16) ka, kbh = (_Float16) kb;
      s_qh[r][d] = qah, s_ql[r][d] = (_Float16) (qa - (float) qah);
      s_qh[r][d2] = qbh, s_ql[r][d2] = (_Float16) (qb - (float) qbh);
      s_kh[r][d] = kah, s_kl[r][d] = (_Float16) (ka - (float) kah);
      s_kh[r][d2] = kbh, s_kl[r][d2] = (_Float16) (kb - (float) kbh);
      s_v[r][d] = (_Float16) v0;
      s_v[r][d2] = (_Float16) v1;
    }
    for (uint32_t d = hd + lane; d < hdp; d += 16) {
      s_qh[r][d] = (_Float16) 0.0f;
      s_ql[r][d] = (_Float16) 0.0f;
      s_kh[r][d] = (_Float16) 0.0f;
      s_kl[r][d] = (_Float16) 0.0f;
      s_v[r][d] = (_Float16) 0.0f;
    }
  } else {
    for (uint32_t d = lane; d < hdp; d += 16) {
      s_qh[r][d] = (_Float16) 0.0f;
      s_ql[r][d] = (_Float16) 0.0f;
      s_kh[r][d] = (_Float16) 0.0f;
      s_kl[r][d] = (_Float16) 0.0f;
      s_v[r][d] = (_Float16) 0.0f;
    }
  }
  if (bad) atomicOr(overflow, 1);
  __syncthreads();

  const uint64_t part = (uint64_t) n_pad * heads * hdp;
  const uint64_t base0 = tile_at(h, rt, 0, RT, DT);
  // 32 uint4s per DT fragment for q_hi, q_lo, k_hi, k_lo and transposed vt16
  const uint32_t total_u4 = DT * (kFrag / 8);
  for (uint32_t idx = threadIdx.x; idx < total_u4; idx += kThreads) {
    const uint32_t dt = idx / (kFrag / 8), in_u4 = idx % (kFrag / 8);
    const uint32_t rr = in_u4 / 2, dc0 = (in_u4 % 2) * 8;
    const uint64_t dst = base0 + (uint64_t) dt * kFrag + rr * kTile + dc0;
    *(uint4*) (q16 + dst) = *(const uint4*) (&s_qh[rr][dt * kTile + dc0]);
    *(uint4*) (q16 + part + dst) = *(const uint4*) (&s_ql[rr][dt * kTile + dc0]);
    *(uint4*) (k16 + dst) = *(const uint4*) (&s_kh[rr][dt * kTile + dc0]);
    *(uint4*) (k16 + part + dst) = *(const uint4*) (&s_kl[rr][dt * kTile + dc0]);
    __attribute__((aligned(16))) _Float16 v8[8];
    const uint32_t col = dt * kTile + rr;
#pragma unroll
    for (uint32_t e = 0; e < 8; e++) v8[e] = s_v[dc0 + e][col];
    *(uint4*) (vt16 + dst) = *(const uint4*) v8;
  }
}

// ---- the attention: 8 waves (128 queries) a block, 64 keys a chunk (VIT_QUERIES), 30.7 KB LDS (2 WG/CU) ----
// ks[2] (20.5 KB) overlaps wave-private ps[8][4] (16 KB) beside vs (10.2 KB) -> 30.7 KB total (< 32 KB -> 16 waves/CU),
// 3 barriers/chunk, zero scratch spills (2-tile QK^T split), 4-way interleaved WMMA chains, bit-exact with 4-wave attn

constexpr int kAttnWaves = 8, kChunkTiles = VIT_QUERIES / kTile;

template <int DT>
__global__ __launch_bounds__(kAttnWaves * 32) void attn_kernel(const _Float16* __restrict__ q16,
                                                               const _Float16* __restrict__ k16,
                                                               const _Float16* __restrict__ vt16, uint32_t n,
                                                               uint32_t n_pad, uint32_t hd, float scale_log2,
                                                               _Float16* __restrict__ x16, uint32_t xts,
                                                               int32_t* overflow) {
  constexpr uint32_t kChunkHalves = kChunkTiles * DT * kFrag;
  constexpr uint32_t kChunkU4 = kChunkHalves / 8;
  __shared__ __attribute__((aligned(32))) struct {
    union {
      _Float16 ks[2][kChunkHalves];
      _Float16 ps[kAttnWaves][kChunkTiles * kFrag];
    } kp;
    _Float16 vs[kChunkHalves];
  } lds;

  const uint32_t wave = threadIdx.x / 32, head = blockIdx.y, RT = n_pad / kTile;
  const uint32_t qt = blockIdx.x * kAttnWaves + wave;
  const bool active = qt < RT;
  const uint64_t part = (uint64_t) n_pad * gridDim.y * DT * kTile;

  osmos_fa qa[DT], ql[DT];
  if (active) {
#pragma unroll
    for (int dt = 0; dt < DT; dt++) {
      qa[dt] = osmos_load_a(q16 + tile_at(head, qt, dt, RT, DT), kTile);
      ql[dt] = osmos_load_a(q16 + part + tile_at(head, qt, dt, RT, DT), kTile);
    }
  }
  osmos_f8 o[DT];
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int dt = 0; dt < DT; dt++)
#pragma unroll
    for (int j = 0; j < 8; j++) o[dt][j] = 0.0f;
#pragma unroll
  for (int s = 0; s < osmos_slots; s++) m[s] = -INFINITY, l[s] = 0.0f;

  for (uint32_t c0 = 0; c0 < n_pad; c0 += VIT_QUERIES) {
    const uint64_t cbase = tile_at(head, c0 / kTile, 0, RT, DT);
    const uint4* kg = (const uint4*) (k16 + cbase);
    const uint4* kl = (const uint4*) (k16 + part + cbase);
    const uint4* vg = (const uint4*) (vt16 + cbase);
#pragma unroll
    for (uint32_t e = threadIdx.x; e < kChunkU4; e += kAttnWaves * 32) {
      ((uint4*) lds.kp.ks[0])[e] = kg[e];
      ((uint4*) lds.kp.ks[1])[e] = kl[e];
      ((uint4*) lds.vs)[e] = vg[e];
    }
    __syncthreads();

    osmos_f8 sc[kChunkTiles];
    if (active) {
      // two 2-tile passes keep 4 independent WMMA chains in flight while staying under 256 VGPRs (0 scratch spills)
#pragma unroll
      for (int kt0 = 0; kt0 < kChunkTiles; kt0 += 2) {
        osmos_f8 acc0 = {}, acc1 = {}, hh0 = {}, hh1 = {};
#pragma unroll
        for (int dt = 0; dt < DT; dt++) {
          const osmos_fb klb0 = osmos_load_b(lds.kp.ks[1] + ((kt0 + 0) * DT + dt) * kFrag);
          const osmos_fb klb1 = osmos_load_b(lds.kp.ks[1] + ((kt0 + 1) * DT + dt) * kFrag);
          acc0 = osmos_mma(qa[dt], klb0, acc0);
          acc1 = osmos_mma(qa[dt], klb1, acc1);
          const osmos_fb kb0 = osmos_load_b(lds.kp.ks[0] + ((kt0 + 0) * DT + dt) * kFrag);
          const osmos_fb kb1 = osmos_load_b(lds.kp.ks[0] + ((kt0 + 1) * DT + dt) * kFrag);
          hh0 = osmos_mma(qa[dt], kb0, hh0);
          hh1 = osmos_mma(qa[dt], kb1, hh1);
          acc0 = osmos_mma(ql[dt], kb0, acc0);
          acc1 = osmos_mma(ql[dt], kb1, acc1);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint32_t col = osmos_acc_col(j);
          const uint32_t k0_ = c0 + (kt0 + 0) * kTile + col, k1_ = c0 + (kt0 + 1) * kTile + col;
          sc[kt0 + 0][j] = k0_ < n ? (hh0[j] + acc0[j]) * scale_log2 : -INFINITY;
          sc[kt0 + 1][j] = k1_ < n ? (hh1[j] + acc1[j]) * scale_log2 : -INFINITY;
        }
      }
    }
    __syncthreads();  // all waves done reading lds.kp.ks before writing wave-private lds.kp.ps

    if (active) {
      _Float16* pw = lds.kp.ps[wave];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int s = osmos_slot(j);
        float mx = sc[0][j];
#pragma unroll
        for (int kt = 1; kt < kChunkTiles; kt++) mx = fmaxf(mx, sc[kt][j]);
        const float mn = fmaxf(m[s], osmos_row_max(mx));
        const float alpha = osmos_exp2f(m[s] - mn);
        float sum = 0.0f;
        const uint32_t roff = osmos_acc_row(j) * kTile + osmos_acc_col(j);
#pragma unroll
        for (int kt = 0; kt < kChunkTiles; kt++) {
          const float p = osmos_exp2f(sc[kt][j] - mn);
          sum += p;
          pw[kt * kFrag + roff] = (_Float16) p;
        }
        l[s] = l[s] * alpha + osmos_row_sum(sum);
        m[s] = mn;
#pragma unroll
        for (int dt = 0; dt < DT; dt++) o[dt][j] *= alpha;
      }
      osmos_wave_barrier();  // pw is wave-private: no cross-wave sync needed
#pragma unroll
      for (int kt = 0; kt < kChunkTiles; kt++) {
        const osmos_fa pa = osmos_load_a(pw + kt * kFrag, kTile);
#pragma unroll
        for (int dt = 0; dt < DT; dt++) o[dt] = osmos_mma(pa, osmos_load_b(lds.vs + (kt * DT + dt) * kFrag), o[dt]);
      }
    }
    __syncthreads();  // all waves done reading lds before next chunk overwrites it
  }

  if (!active) return;
  const uint32_t n16 = whole(n, kTile);
  bool bad = false;
#pragma unroll
  for (int dt = 0; dt < DT; dt++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t row = qt * kTile + osmos_acc_row(j), d = dt * kTile + osmos_acc_col(j);
      if (row >= n16 || d >= hd) continue;
      const float v = row < n ? o[dt][j] / l[osmos_slot(j)] : 0.0f;
      bad |= !(fabsf(v) <= mm::kF16Max);
      x16[mm::x16_at(row, head * hd + d, xts)] = (_Float16) v;
    }
  if (bad) atomicOr(overflow, 1);
}

template <int DT>
bool attn_launch(const void* q16, const void* k16, const void* vt16, uint32_t n, uint32_t n_pad, uint32_t heads,
                 uint32_t hd, float scale, void* x16, int32_t* overflow, hipStream_t s) {
  const float scale_log2 = scale * (float) M_LOG2E;
  const uint32_t qblocks = (n_pad / kTile + kAttnWaves - 1) / kAttnWaves;
  attn_kernel<DT><<<dim3(qblocks, heads), kAttnWaves * 32, 0, s>>>(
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
  const uint32_t gx = (xts / kActVec + kThreads - 1) / kThreads;
  const bool aligned = ((uintptr_t) y % 16 == 0) && (ys % 4 == 0) && ((uintptr_t) b % 16 == 0);
  bias_act_vec_kernel<<<dim3(gx, rows), kThreads, 0, st(stream)>>>(
      y, n, cols, ys, b, act, (_Float16*) x16, (_Float16*) x16_lo, xts, aligned, overflow);
  return ok();
}

extern "C" bool vit_residual(float* h, const float* y, const float* y2, const float* b, uint32_t n, uint32_t dim,
                             void* stream) {
  if (!h || !y || !n || !dim) return false;
  if (dim % 4 == 0 && (uintptr_t) h % 16 == 0 && (uintptr_t) y % 16 == 0 && (!y2 || (uintptr_t) y2 % 16 == 0) &&
      (!b || (uintptr_t) b % 16 == 0)) {
    const uint32_t dim4 = dim / 4;
    residual_vec_kernel<<<dim3((dim4 + kThreads - 1) / kThreads, n), kThreads, 0, st(stream)>>>(h, y, y2, b, dim4);
    return ok();
  }
  const uint64_t total = (uint64_t) n * dim;
  residual_kernel<<<launches::grid(total), kThreads, 0, st(stream)>>>(h, y, y2, b, dim, total);
  return ok();
}

extern "C" bool vit_out_residual(const void* w, uint32_t rows, uint32_t cols, const void* x16, uint32_t n,
                                 const float* b, float* h, void* stream) {
  if (!w || !x16 || !h || !n || !rows || !cols || rows % kTile || cols % 64) return false;
  constexpr uint32_t kBm = 64, kBn = 256;
  out_residual_kernel<<<dim3((rows + kBm - 1) / kBm, (n + kBn - 1) / kBn), 256, 0, st(stream)>>>(
      (const uint8_t*) w, rows, cols, (const _Float16*) x16, n, b, h);
  return ok();
}

extern "C" bool vit_up_bias_act(const void* w, uint32_t rows, uint32_t cols, const void* x16_in, uint32_t n,
                                const float* b, VitAct act, void* x16_out, void* x16_lo, uint32_t xts,
                                int32_t* overflow, void* stream) {
  if (!w || !x16_in || !x16_out || x16_in == x16_out || !b || !overflow || !n || !rows || !cols || rows % kTile ||
      cols % 64 || xts < rows || xts % kTile || (act != VIT_GELU_TANH && act != VIT_GELU_ERF))
    return false;
  constexpr uint32_t kBm = 64, kBn = 256;
  const uint32_t n16 = whole(n, kTile);
  up_bias_act_kernel<<<dim3((xts + kBm - 1) / kBm, (n16 + kBn - 1) / kBn), 256, 0, st(stream)>>>(
      (const uint8_t*) w, rows, cols, (const _Float16*) x16_in, n, b, act, (_Float16*) x16_out, (_Float16*) x16_lo,
      xts, overflow);
  return ok();
}

extern "C" bool vit_down_residual(const void* w, uint32_t rows, uint32_t cols, const void* x16, const void* x16_lo,
                                  uint32_t n, const float* b, float* h, void* stream) {
  if (!w || !x16 || !x16_lo || !h || !n || !rows || !cols || rows % kTile || cols % 128) return false;
  constexpr uint32_t kBm = 64, kBn = 128;
  down_dual_residual_kernel<<<dim3((rows + kBm - 1) / kBm, (n + kBn - 1) / kBn), 256, 0, st(stream)>>>(
      (const uint8_t*) w, rows, cols, (const _Float16*) x16, (const _Float16*) x16_lo, n, b, h);
  return ok();
}

extern "C" bool vit_bias(float* y, const float* b, uint32_t n, uint32_t dim, void* stream) {
  if (!y || !b || !n || !dim) return false;
  if (dim % 4 == 0 && (uintptr_t) y % 16 == 0 && (uintptr_t) b % 16 == 0) {
    const uint32_t dim4 = dim / 4;
    bias_vec_kernel<<<dim3((dim4 + kThreads - 1) / kThreads, n), kThreads, 0, st(stream)>>>(y, b, dim4);
    return ok();
  }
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
  qkv_rope_tile_kernel<<<dim3(heads, n_pad / kTile), kThreads, 0, st(stream)>>>(
      qkv, b, n, n_pad, heads, head_dim, gw, merge, cos_t, sin_t, (_Float16*) q16, (_Float16*) k16,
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
