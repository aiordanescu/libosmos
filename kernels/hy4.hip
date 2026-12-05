// Hy4-flash's small steps (include/osmos/gpu/hy4_ops.h): iHC and Engram's ends, the reference's order in F32
#include <cmath>
#include <cstdlib>

#include <hip/hip_fp16.h>

#include "port.h"

#include "block.h"
#include "launch.h"
#include "mv.h"
#include "round.h"
#include "mla_row.h"

extern "C" {
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr int kThreads = 256;
constexpr int kRowThreads = 128;               // an Engram row's values, a thread each (a row at most this)
constexpr float kFp8Max = 448.0f;              // torch.finfo(float8_e4m3fn).max
constexpr float kAmaxFloor = 1e-12f;           // _fp8_round_trip's clamp(min=1e-12)
constexpr float kGateFloor = 1e-6f;            // the gate's clamp_min(1e-6) before its square root

// iHC's mixes in two launches: each token's dots with fn's rows and its sum of squares over kHcParts fixed slices of
// its flat streams (a block a slice: fn read by every block at once, not one), then a block a token sums the slices
// in order - pre, post, the pre-weighted sum, the sublayer's RMSNorm. the slices fixed: a token's bits whatever the step
constexpr uint32_t kHcParts = 32;

// a block a slice and kHcTok tokens: the slice's fn rows in LDS once (fn read a block, not a token), each token's
// dots and sum of squares the same thread's terms in the same order, the same block sums - a token's bits its own.
// All (rows + 1) reductions share a single LDS pass (exact binary tree order of block_sum<kThreads>: waves 0..7
// reduced in exact (0+4, 1+5, 2+6, 3+7) -> (+2) -> (+1) order, then shfl_down 16..1 -> 2 barriers/token instead of 90).
constexpr uint32_t kHcTok = 32;
template <uint32_t rows>
__global__ __launch_bounds__(kThreads) void hc_dot_kernel(const float* __restrict__ h, const float* __restrict__ fn,
                                                          uint32_t len, uint32_t n_tok, float* __restrict__ partial) {
  extern __shared__ float fs[];  // [rows][seg]
  __shared__ float rlds[rows + 1][kThreads];
  const uint32_t p = blockIdx.x, seg = len / kHcParts, i0 = p * seg;
  for (uint32_t k = threadIdx.x; k < rows * seg; k += kThreads) fs[k] = fn[(uint64_t) (k / seg) * len + i0 + k % seg];
  __syncthreads();
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (uint32_t t0 = blockIdx.y * kHcTok; t0 < n_tok; t0 += gridDim.y * kHcTok) {
    for (uint32_t t = t0; t < t0 + kHcTok && t < n_tok; t++) {
      const float* ht = h + (uint64_t) t * len;
      float dot[rows] = {}, sq = 0;
      for (uint32_t i = threadIdx.x; i < seg; i += kThreads) {
        const float v = ht[i0 + i];
        sq = fmaf(v, v, sq);
#pragma unroll
        for (uint32_t r = 0; r < rows; r++) dot[r] = fmaf(fs[r * seg + i], v, dot[r]);
      }
#pragma unroll
      for (uint32_t r = 0; r < rows; r++) rlds[r][threadIdx.x] = dot[r];
      rlds[rows][threadIdx.x] = sq;
      __syncthreads();
      float* out = partial + (uint64_t) t * (rows + 1) * kHcParts;
      for (uint32_t r = wave; r <= rows; r += kThreads / 32) {
        const float* row = rlds[r];
        const float a0 = row[lane] + row[lane + 128];
        const float a1 = row[lane + 32] + row[lane + 160];
        const float a2 = row[lane + 64] + row[lane + 192];
        const float a3 = row[lane + 96] + row[lane + 224];
        float v = (a0 + a2) + (a1 + a3);
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (lane == 0) out[r * kHcParts + p] = v;
      }
      __syncthreads();
    }
  }
}

template <uint32_t hc, uint32_t rows>
__global__ __launch_bounds__(kThreads) void hc_pre_kernel(const float* __restrict__ h, const float* __restrict__ partial,
                                                          const float* __restrict__ scale,
                                                          const float* __restrict__ base, uint32_t dim, float eps,
                                                          float hc_eps, float magnitude,
                                                          const float* __restrict__ norm_w, float* __restrict__ x,
                                                          float* __restrict__ post) {
  __shared__ float lds[kThreads];
  __shared__ float pre[hc], r_norm;
  const uint32_t t = blockIdx.x, len = hc * dim;
  const float* ht = h + (uint64_t) t * len;
  if (threadIdx.x == 0) {
    const float* pt = partial + (uint64_t) t * (rows + 1) * kHcParts;
    float sum[rows + 1];
    for (uint32_t r = 0; r <= rows; r++) {
      float a = 0;
      for (uint32_t p = 0; p < kHcParts; p++) a += pt[r * kHcParts + p];
      sum[r] = a;
    }
    const float inv = 1.0f / sqrtf(sum[rows] / (float) len + eps);
    for (uint32_t k = 0; k < hc; k++) pre[k] = sigmoid(sum[k] * inv * scale[0] + base[k]) + hc_eps;
    if constexpr (rows == 2 * hc)
      for (uint32_t k = 0; k < hc; k++)
        post[t * hc + k] = magnitude * sigmoid(sum[hc + k] * inv * scale[1] + base[hc + k]) + hc_eps;
  }
  __syncthreads();
  float* xt = x + (uint64_t) t * dim;
  float xs = 0;
  constexpr uint32_t kPreRegs = 16;
  if (dim <= kPreRegs * kThreads) {
    float reg[kPreRegs];
#pragma unroll
    for (uint32_t j = 0; j < kPreRegs; j++) {
      const uint32_t d = threadIdx.x + j * kThreads;
      if (d < dim) {
        float v = pre[0] * ht[d];
        for (uint32_t k = 1; k < hc; k++) v += pre[k] * ht[(uint64_t) k * dim + d];
        reg[j] = v;
        xs = fmaf(v, v, xs);
      }
    }
    xs = block_sum<kThreads>(xs, lds);
    const float rn = 1.0f / sqrtf(xs / (float) dim + eps);
#pragma unroll
    for (uint32_t j = 0; j < kPreRegs; j++) {
      const uint32_t d = threadIdx.x + j * kThreads;
      if (d < dim) xt[d] = norm_w[d] * (reg[j] * rn);
    }
  } else {
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      float v = pre[0] * ht[d];
      for (uint32_t k = 1; k < hc; k++) v += pre[k] * ht[(uint64_t) k * dim + d];
      xt[d] = v;
      xs = fmaf(v, v, xs);
    }
    xs = block_sum<kThreads>(xs, lds);
    if (threadIdx.x == 0) r_norm = 1.0f / sqrtf(xs / (float) dim + eps);
    __syncthreads();
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) xt[d] = norm_w[d] * (xt[d] * r_norm);
  }
}

__global__ void hc_post_kernel(float* h, const float* y, const float* post, uint32_t hc, uint32_t dim, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const uint32_t d = i % dim;
  const uint64_t tk = i / dim, t = tk / hc;
  h[i] = post[tk] * y[t * dim + d] + h[i];
}

// Fused (optional ops_add) + ops_rms + hy4_hc_post: exact bits of the 2-3 launches, reading x (and add) once into
// registers for dim <= 4096 (Hy4 D = 3072) and eliminating y DRAM write+read.
constexpr uint32_t kRmsHcRegs = 16;
__global__ __launch_bounds__(kThreads) void rms_hc_post_kernel(float* __restrict__ h, const float* __restrict__ x,
                                                               const float* __restrict__ add,
                                                               const float* __restrict__ norm_w, float eps,
                                                               const float* __restrict__ post, uint32_t hc,
                                                               uint32_t dim) {
  __shared__ float lds[kThreads];
  const uint32_t t = blockIdx.x;
  const float* xr = x + (uint64_t) t * dim;
  const float* ar = add ? add + (uint64_t) t * dim : nullptr;
  float ss = 0;
  if (dim <= kRmsHcRegs * kThreads) {
    float reg[kRmsHcRegs];
#pragma unroll
    for (uint32_t j = 0; j < kRmsHcRegs; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) {
        const float v = ar ? xr[i] + ar[i] : xr[i];
        reg[j] = v;
        ss += v * v;
      }
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    float pk[HY4_HC_MAX];
    for (uint32_t k = 0; k < hc; k++) pk[k] = post[(uint64_t) t * hc + k];
#pragma unroll
    for (uint32_t j = 0; j < kRmsHcRegs; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) {
        const float o = (reg[j] * r) * norm_w[i];
        for (uint32_t k = 0; k < hc; k++) {
          float* hk = h + ((uint64_t) t * hc + k) * dim + i;
          *hk = pk[k] * o + *hk;
        }
      }
    }
  } else {
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) {
      const float v = ar ? xr[i] + ar[i] : xr[i];
      ss += v * v;
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    float pk[HY4_HC_MAX];
    for (uint32_t k = 0; k < hc; k++) pk[k] = post[(uint64_t) t * hc + k];
    for (uint32_t i = threadIdx.x; i < dim; i += kThreads) {
      const float v = ar ? xr[i] + ar[i] : xr[i];
      const float o = (v * r) * norm_w[i];
      for (uint32_t k = 0; k < hc; k++) {
        float* hk = h + ((uint64_t) t * hc + k) * dim + i;
        *hk = pk[k] * o + *hk;
      }
    }
  }
}

__global__ void head_meta_kernel(int32_t* cnt, uint32_t* xo, uint32_t heads, int32_t n, uint32_t stride) {
  const uint32_t h = threadIdx.x;
  if (h < heads) cnt[h] = n, xo[h] = h * stride;
}

__global__ void scatter_f32_kernel(float* dst, const float* src, const int32_t* where, uint32_t n) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i < n) dst[where[i]] = src[i];
}

// a row a block: the fp8 round trip (its amax a fixed tree), then its head's RMSNorm
__global__ __launch_bounds__(kRowThreads) void engram_rows_kernel(const float* rows, const float* norm_w,
                                                                  uint32_t cols, uint32_t row_dim, float* emb) {
  __shared__ float lds[kRowThreads];
  const uint64_t r = blockIdx.x;
  const uint32_t c = r % cols, d = threadIdx.x;
  const bool live = d < row_dim;
  const float x = live ? rows[r * row_dim + d] : 0.0f;
  const float amax = block_max<kRowThreads>(fabsf(x), lds);
  const float s = fmaxf(amax, kAmaxFloor) / kFp8Max;
  const float q = rnd::e4m3(fminf(fmaxf(x / s, -kFp8Max), kFp8Max)) * s;
  const float v = x + (q - x);
  const float ss = block_sum<kRowThreads>(live ? v * v : 0.0f, lds);
  const float inv = 1.0f / sqrtf(ss / (float) row_dim + HY4_ENGRAM_EPS);
  if (live) emb[r * row_dim + d] = (v * inv) * norm_w[(uint64_t) c * row_dim + d];
}

// a block a (stream, token): the key's and the stream's norms and their weighted dot, the gate; the value's norm;
// the stream updated
__global__ __launch_bounds__(kThreads) void engram_update_kernel(float* h, const float* kv, const float* kv_b,
                                                                 const float* gate, const float* hc_scale,
                                                                 const float* pre_gamma, uint32_t n_tok, uint32_t hc,
                                                                 uint32_t dim) {
  __shared__ float lds[kThreads];
  const uint32_t k = blockIdx.x;
  const float* kb = kv_b + (uint64_t) k * dim;
  const float* vb = kv_b + (uint64_t) hc * dim;
  const float* g = gate + (uint64_t) k * dim;
  const float* s = hc_scale + (uint64_t) k * dim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float* hk = h + ((uint64_t) t * hc + k) * dim;
    const float* key = kv + ((uint64_t) t * (hc + 1) + k) * dim;
    const float* value = kv + ((uint64_t) t * (hc + 1) + hc) * dim;
    float sk = 0, sh = 0, sv = 0, dot = 0;
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float kd = key[d] + kb[d], hd = hk[d], vd = value[d] + vb[d];
      sk = fmaf(kd, kd, sk), sh = fmaf(hd, hd, sh), sv = fmaf(vd, vd, sv);
      dot = fmaf(kd * hd, g[d], dot);
    }
    sk = block_sum<kThreads>(sk, lds), sh = block_sum<kThreads>(sh, lds);
    sv = block_sum<kThreads>(sv, lds), dot = block_sum<kThreads>(dot, lds);
    const float rk = 1.0f / sqrtf(sk / (float) dim + HY4_ENGRAM_EPS);
    const float rh = 1.0f / sqrtf(sh / (float) dim + HY4_ENGRAM_EPS);
    const float rv = 1.0f / sqrtf(sv / (float) dim + HY4_ENGRAM_EPS);
    const float x = dot * rk * rh / sqrtf((float) dim);
    const float gk = sigmoid(x == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(x), kGateFloor)), x));
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float v = pre_gamma[d] * ((value[d] + vb[d]) * rv);
      hk[d] = hk[d] + (gk * v + s[d] * v);
    }
  }
}

// gated MLA, absorbed: a cache row's layout mla_row.h's
using namespace mla;

inline bool pow2(uint32_t x) { return x && (x & (x - 1u)) == 0; }
inline uint32_t ctz_u32(uint32_t x) { return x ? (uint32_t) __builtin_ctz(x) : 0u; }
__device__ inline uint64_t phys_row(uint32_t idx, const int32_t* bt, uint32_t shift) {
  return bt ? (((uint64_t) (uint32_t) bt[idx >> shift] << shift) + (idx & ((1u << shift) - 1u))) : (uint64_t) idx;
}

// pair i of x (x[2i], x[2i + 1]) rotated by angle pos * freqs[i]: the reference's x cos + rotate_half(x) sin
__device__ inline void rope_pair(const float* in, float* out, uint32_t i, int32_t pos, const float* freqs) {
  const float a = (float) pos * freqs[i], c = cosf(a), s = sinf(a);
  const float x0 = in[2 * i], x1 = in[2 * i + 1];
  out[2 * i] = x0 * c + (-x1) * s;
  out[2 * i + 1] = x1 * c + x0 * s;
}

__device__ inline void mla_kv_body(const float* in, const float* norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                                   const float* freqs, int32_t p, uint8_t* cache, uint32_t slots,
                                   const int32_t* block_table, uint32_t page_shift, bool q8) {
  __shared__ float lds[kThreads];
  __shared__ float lat[HY4_MLA_MAX_LATENT];
  const uint64_t dst_row =
      block_table ? phys_row((uint32_t) p, block_table, page_shift) : (uint64_t) (slots ? (uint32_t) p % slots : (uint32_t) p);
  uint8_t* out = cache + dst_row * mla_row_bytes(latent, rope_dim, q8);
  float ss = 0;
  for (uint32_t d = threadIdx.x; d < latent; d += kThreads) ss = fmaf(in[d], in[d], ss);
  ss = block_sum<kThreads>(ss, lds);
  const float r = 1.0f / sqrtf(ss / (float) latent + eps);
  float* rope_out = (float*) (out + (q8 ? (uint64_t) latent / 32 * 34 : (uint64_t) latent * 4));
  if (!q8) {
    for (uint32_t d = threadIdx.x; d < latent; d += kThreads) ((float*) out)[d] = norm_w[d] * (in[d] * r);
  } else {
    for (uint32_t d = threadIdx.x; d < latent; d += kThreads) lat[d] = norm_w[d] * (in[d] * r);
    __syncthreads();
    for (uint32_t bl = threadIdx.x; bl < latent / 32; bl += kThreads) {
      float amax = 0;
      for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(lat[bl * 32 + i]));
      const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
      uint8_t* blk = out + (uint64_t) bl * 34;
      const __half h = __float2half(dd);
      *(__half*) blk = h;
      for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t) (int8_t) roundf(lat[bl * 32 + i] * id);
    }
  }
  for (uint32_t i = threadIdx.x; i < rope_dim / 2; i += kThreads) rope_pair(in + latent, rope_out, i, p, freqs);
}

__global__ __launch_bounds__(kThreads) void mla_kv_kernel(const float* kva, const float* norm_w, uint32_t latent,
                                                          uint32_t rope_dim, float eps, const float* freqs,
                                                          const int32_t* pos, uint8_t* cache, uint32_t slots,
                                                          const int32_t* block_table, uint32_t page_shift, bool q8) {
  const uint32_t t = blockIdx.x, row = latent + rope_dim;
  mla_kv_body(kva + (uint64_t) t * row, norm_w, latent, rope_dim, eps, freqs, pos[t], cache, slots, block_table,
              page_shift, q8);
}

// per-head Q8_0 matvec reading each head's matrix ONCE across NT tokens (1..MV_MAX_TOKENS), eliminating the
// head_table_kernel launch and the n_tok-fold redundant reads of k_b / v_b; bit-exact with mv::rows_of
template <int NT, int R, int U>
__global__ __launch_bounds__(mv::kWave* mv::kWavesPerBlock) void heads_mv_kernel(
    const uint8_t* __restrict__ base, uint64_t head_bytes, uint32_t rows, uint32_t cols, const float* __restrict__ x,
    uint32_t xh, uint32_t xs, float* __restrict__ y, uint32_t yh, uint32_t ys) {
  const uint32_t h = blockIdx.y;
  mv::rows_of<quant::kQ8_0, NT, R, U>(base + (uint64_t) h * head_bytes, rows, cols, x + (uint64_t) h * xh, xs,
                                      y + (uint64_t) h * yh, ys);
}

template <int NT>
bool launch_heads_mv(const uint8_t* base, uint64_t head_bytes, uint32_t heads, uint32_t rows, uint32_t cols,
                     const float* x, uint32_t xh, uint32_t xs, float* y, uint32_t yh, uint32_t ys, hipStream_t s) {
  constexpr int R = NT > 4 ? 2 : 1;
  constexpr uint32_t per_block = mv::kWavesPerBlock * R;
  heads_mv_kernel<NT, R, 1><<<dim3((rows + per_block - 1) / per_block, heads), mv::kWave * mv::kWavesPerBlock, 0, s>>>(
      base, head_bytes, rows, cols, x, xh, xs, y, yh, ys);
  return ok();
}

struct KvItem {
  Hy4KvRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct KvBatch {
  KvItem r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void mla_kv_runs_kernel(KvBatch<N> b, const float* norm_w, uint32_t latent,
                                                               uint32_t rope_dim, float eps, const float* freqs,
                                                               uint32_t slots, bool q8) {
  const KvItem& item = b.r[blockIdx.y];
  const Hy4KvRun& run = item.r;
  const uint32_t t = blockIdx.x, row = latent + rope_dim;
  if (t >= run.n_tok) return;
  mla_kv_body(run.kva + (uint64_t) t * row, norm_w, latent, rope_dim, eps, freqs, run.pos[t], (uint8_t*) run.cache,
              slots, run.block_table, item.page_shift, q8);
}

template <uint32_t N>
bool launch_mla_kv_n(const Hy4KvRun* runs, uint32_t m, const float* norm_w, uint32_t latent, uint32_t rope_dim,
                     float eps, const float* freqs, uint32_t slots, bool q8, hipStream_t s) {
  KvBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = {runs[i], runs[i].block_table ? ctz_u32(runs[i].page_size) : 0u};
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
  }
  mla_kv_runs_kernel<N><<<dim3(max_tok, m), kThreads, 0, s>>>(b, norm_w, latent, rope_dim, eps, freqs, slots, q8);
  return ok();
}

// each head's rope part of q (its last rope_dim) roped at pos[t] into qa's (its last rope_dim)
__global__ void q_rope_kernel(const float* q, uint32_t n_tok, uint32_t heads, uint32_t qk, uint32_t row,
                              uint32_t rope_dim, const float* freqs, const int32_t* pos, float* qa) {
  const uint32_t h = blockIdx.x;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const float* in = q + ((uint64_t) t * heads + h) * qk + qk - rope_dim;
    float* out = qa + ((uint64_t) t * heads + h) * row + row - rope_dim;
    for (uint32_t i = threadIdx.x; i < rope_dim / 2; i += blockDim.x) rope_pair(in, out, i, pos[t], freqs);
  }
}

// out *= sigmoid(gate), elementwise
__global__ void gate_kernel(float* out, const float* gate, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) out[i] = out[i] * sigmoid(gate[i]);
}

// the compressed indexer. a group's keys pooled: a thread a dimension (dim at most kIxDim)
constexpr uint32_t kIxDim = 128, kIxPoolMax = 8;

__device__ inline void ix_pool_body(const float* keys, const uint8_t* w_value, const uint8_t* w_gate, const float* ape,
                                    const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps,
                                    const float* freqs, uint32_t g, float* groups, uint32_t slots,
                                    const int32_t* block_table, uint32_t gpp_shift) {
  __shared__ float ks[kIxPoolMax][kIxDim], out[kIxDim], lds[kIxDim], roped[kIxDim];
  const uint32_t i = threadIdx.x;
  const bool live = i < dim;
  for (uint32_t s = 0; s < pool; s++) {  // (slots: the keys a ring, a position's row its place mod slots)
    const uint64_t p = (uint64_t) g * pool + s;
    ks[s][i] = live ? keys[(slots ? p % slots : p) * dim + i] : 0.0f;
  }
  __syncthreads();
  float v[kIxPoolMax], gt[kIxPoolMax], m = -INFINITY;
  const uint64_t row_bytes = dim / kQ8Block * kQ8Bytes;
  for (uint32_t s = 0; live && s < pool; s++) {
    float av = 0, ag = 0;
    for (uint32_t j = 0; j < dim; j++) {
      av = fmaf(q8_value(w_value + i * row_bytes, j), ks[s][j], av);
      ag = fmaf(q8_value(w_gate + i * row_bytes, j), ks[s][j], ag);
    }
    v[s] = av, gt[s] = ag + ape[(uint64_t) s * dim + i];
    m = fmaxf(m, gt[s]);
  }
  float z = 0, x = 0;
  for (uint32_t s = 0; live && s < pool; s++) z += (gt[s] = expf(gt[s] - m));
  for (uint32_t s = 0; live && s < pool; s++) x += v[s] * (gt[s] / z);
  const float ss = block_sum<kIxDim>(live ? x * x : 0.0f, lds);
  const float r = 1.0f / sqrtf(ss / (float) dim + eps);
  if (live) out[i] = roped[i] = norm_w[i] * (x * r);
  __syncthreads();
  if (freqs && i < rope_dim / 2) rope_pair(out + dim - rope_dim, roped + dim - rope_dim, i, (int32_t) (g * pool), freqs);
  __syncthreads();
  if (live) groups[phys_row(g, block_table, gpp_shift) * dim + i] = roped[i];
}

__global__ __launch_bounds__(kIxDim) void ix_pool_kernel(const float* keys, const uint8_t* w_value,
                                                         const uint8_t* w_gate, const float* ape, const float* norm_w,
                                                         uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps,
                                                         const float* freqs, uint32_t g0, const int32_t* pos,
                                                         float* groups, uint32_t slots, const int32_t* block_table,
                                                         uint32_t gpp_shift) {
  // pos given: the group this block's token completes, or none (a whole block's return: no barrier passed)
  if (pos && ((uint32_t) pos[blockIdx.x] + 1) % pool) return;
  const uint32_t g = pos ? (uint32_t) pos[blockIdx.x] / pool : g0 + blockIdx.x;
  ix_pool_body(keys, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs, g, groups, slots, block_table,
               gpp_shift);
}

__global__ __launch_bounds__(kThreads) void ix_query_kernel(float* q, float* w, uint32_t heads, uint32_t dim,
                                                            uint32_t rope_dim, const float* freqs, const int32_t* pos,
                                                            float scale) {
  const uint32_t t = blockIdx.x, half = rope_dim / 2;
  for (uint32_t j = threadIdx.x; j < heads * half; j += kThreads) {
    float* r = q + ((uint64_t) t * heads + j / half) * dim + dim - rope_dim;
    float pair[2] = {r[2 * (j % half)], r[2 * (j % half) + 1]}, rot[2];
    const float a = (float) pos[t] * freqs[j % half], c = cosf(a), s = sinf(a);
    rot[0] = pair[0] * c + (-pair[1]) * s, rot[1] = pair[1] * c + pair[0] * s;
    r[2 * (j % half)] = rot[0], r[2 * (j % half) + 1] = rot[1];
  }
  for (uint32_t h = threadIdx.x; h < heads; h += kThreads) w[(uint64_t) t * heads + h] *= scale;
}

// a float's order as an unsigned key (the greater float, the greater key)
__device__ inline uint32_t order_key(float x) {
  if (isnan(x)) return 0u;
  const uint32_t u = __float_as_uint(x);
  return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// a block's exclusive prefix sum of each thread's v (a fixed Hillis-Steele scan), and the total
__device__ inline uint32_t block_scan(uint32_t v, uint32_t* lds, uint32_t* total) {
  lds[threadIdx.x] = v;
  __syncthreads();
  for (uint32_t off = 1; off < kThreads; off <<= 1) {
    const uint32_t add = threadIdx.x >= off ? lds[threadIdx.x - off] : 0;
    __syncthreads();
    lds[threadIdx.x] += add;
    __syncthreads();
  }
  const uint32_t incl = lds[threadIdx.x];
  *total = lds[kThreads - 1];
  __syncthreads();
  return incl - v;
}

// a block a token: its complete groups' scores (a thread a group, the heads in order), then the top - 1 greatest by
// the scores' bits (the k-th greatest key bit by bit, then those over it and its ties from the lowest group),
// written ascending, its own last
constexpr uint32_t kIxSpreadTokens = 16;  // a step's tokens at most whose scores ix_score_kernel spreads

// each token's groups' scores, kIxTile groups a block: their keys loaded once into LDS (coalesced - a thread a group
// reading its own key once a head would read 512-byte strides 16 times), a
// thread a (group, head)'s dot over the dims in their order, then a group's sum over the heads in theirs: score_g =
// sum_h w_h relu(q_h . g) - the bits the select kernel's own loop gives
constexpr uint32_t kIxTile = 32;
constexpr uint32_t kIxRow = kIxDim + 4;  // a key's and a query's row in LDS: whole float4s, the 16 heads' rows 4 banks apart
__device__ inline void ix_score_body(const float* q, const float* w, const float* groups, uint32_t heads, uint32_t dim,
                                     uint32_t pool, uint32_t top, const int32_t* pos, uint32_t n_tok,
                                     uint32_t max_groups, const int32_t* block_table, uint32_t gpp_shift,
                                     float* scores) {
  // a tile's keys once for every token of the step (a verify's 6 read them once, not 6 times), each token's query in
  // turn
  // (qs's rows padded too: a wave's 32 threads are 2 groups x 16 heads, so unpadded its heads' rows 512 bytes apart
  // read one bank - a 16-way conflict every term)
  __shared__ __attribute__((aligned(16))) float qs[kIxRow * 16], ks[kIxTile][kIxRow];
  __shared__ float ws[16], ds[kIxTile][16];
  const uint32_t g0 = blockIdx.x * kIxTile;
  uint32_t most = 0;
  for (uint32_t t = 0; t < n_tok; t++) {
    const uint32_t own = (uint32_t) pos[t] / pool;
    if (own >= top && own > most) most = own;
  }
  if (g0 >= most) return;
  const uint32_t nk = most - g0 < kIxTile ? most - g0 : kIxTile;
  for (uint32_t i = threadIdx.x; i < nk * dim; i += kThreads) {
    const uint32_t r = i / dim, c = i % dim;
    ks[r][c] = groups[phys_row(g0 + r, block_table, gpp_shift) * dim + c];
  }
  for (uint32_t t = 0; t < n_tok; t++) {
    const uint32_t own = (uint32_t) pos[t] / pool;
    if (own < top || g0 >= own) continue;
    const uint32_t n = own - g0 < kIxTile ? own - g0 : kIxTile;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < heads * dim; i += kThreads) qs[i / dim * kIxRow + i % dim] = q[(uint64_t) t * heads * dim + i];
    for (uint32_t h = threadIdx.x; h < heads; h += kThreads) ws[h] = w[(uint64_t) t * heads + h];
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < n * heads; e += kThreads) {
      const uint32_t gl = e / heads, h = e % heads;
      // 4 sums a dot, the terms i % 4 apart, added (0 + 1) + (2 + 3): a dependent chain a quarter long (the scores
      // latency-bound, not the keys' bytes) - every step's the same
      float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      const float4 *qh = (const float4*) (qs + h * kIxRow), *kg = (const float4*) ks[gl];
      for (uint32_t i = 0; i < dim / 4; i++) {
        const float4 a = qh[i], b = kg[i];
        d0 = fmaf(a.x, b.x, d0), d1 = fmaf(a.y, b.y, d1), d2 = fmaf(a.z, b.z, d2), d3 = fmaf(a.w, b.w, d3);
      }
      ds[gl][h] = (d0 + d1) + (d2 + d3);
    }
    __syncthreads();
    if (threadIdx.x < n) {
      float sc = 0;
      for (uint32_t h = 0; h < heads; h++) sc = fmaf(ws[h], fmaxf(ds[threadIdx.x][h], 0.0f), sc);
      scores[(uint64_t) t * max_groups + g0 + threadIdx.x] = sc;
    }
  }
}

__global__ __launch_bounds__(kThreads) void ix_score_kernel(const float* q, const float* w, const float* groups,
                                                            uint32_t heads, uint32_t dim, uint32_t pool, uint32_t top,
                                                            const int32_t* pos, uint32_t n_tok, uint32_t max_groups,
                                                            const int32_t* block_table, uint32_t gpp_shift,
                                                            float* scores) {
  ix_score_body(q, w, groups, heads, dim, pool, top, pos, n_tok, max_groups, block_table, gpp_shift, scores);
}

// the same scores (each dot's 4 sums, the heads' fmaf in order: ix_score_kernel's bits) from a few blocks each over
// many tiles - the step's queries in LDS once a block (4 tokens a pass), the next tile's keys loaded into registers
// under this one's math. ix_score_kernel's a block a tile: its keys' load, then the queries' (8 KB a token, read by
// every one of 8,192 blocks at 1M), then the math, serial - latency-bound, not the bytes
constexpr uint32_t kIxPTok = 4, kIxPBlocks = 160, kIxPLoads = kIxTile * kIxDim / 4 / kThreads;
__global__ __launch_bounds__(kThreads) void ix_score_persist_kernel(const float* q, const float* w, const float* groups,
                                                                    uint32_t pool, uint32_t top, const int32_t* pos,
                                                                    uint32_t n_tok, uint32_t max_groups,
                                                                    const int32_t* block_table, uint32_t gpp_shift,
                                                                    float* scores) {
  __shared__ __attribute__((aligned(16))) float qs[kIxPTok][16 * kIxRow], ks[kIxTile][kIxRow];
  __shared__ float ws[kIxPTok][16], ds[kIxTile][16];
  uint32_t most = 0;
  for (uint32_t t = 0; t < n_tok; t++) {
    const uint32_t own = (uint32_t) pos[t] / pool;
    if (own >= top && own > most) most = own;
  }
  const uint32_t tiles = (most + kIxTile - 1) / kIxTile;
  if (blockIdx.x >= tiles) return;
  auto fetch = [&](float4* r, uint32_t tile) {
#pragma unroll
    for (uint32_t j = 0; j < kIxPLoads; j++) {
      const uint32_t i = threadIdx.x + kThreads * j, g = tile * kIxTile + i / (kIxDim / 4);
      r[j] = g < most ? ((const float4*) (groups + phys_row(g, block_table, gpp_shift) * kIxDim))[i % (kIxDim / 4)]
                      : make_float4(0, 0, 0, 0);
    }
  };
  for (uint32_t t0 = 0; t0 < n_tok; t0 += kIxPTok) {
    const uint32_t nt = n_tok - t0 < kIxPTok ? n_tok - t0 : kIxPTok;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < nt * 16 * kIxDim; i += kThreads) {
      const uint32_t tt = i / (16 * kIxDim), r = i % (16 * kIxDim);
      qs[tt][r / kIxDim * kIxRow + r % kIxDim] = q[(uint64_t) (t0 + tt) * 16 * kIxDim + r];
    }
    for (uint32_t i = threadIdx.x; i < nt * 16; i += kThreads) ws[i / 16][i % 16] = w[(uint64_t) t0 * 16 + i];
    float4 pre[kIxPLoads];
    fetch(pre, blockIdx.x);
    for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
      __syncthreads();
#pragma unroll
      for (uint32_t j = 0; j < kIxPLoads; j++) {
        const uint32_t i = threadIdx.x + kThreads * j;
        *(float4*) &ks[i / (kIxDim / 4)][4 * (i % (kIxDim / 4))] = pre[j];
      }
      __syncthreads();
      if (tile + gridDim.x < tiles) fetch(pre, tile + gridDim.x);
      const uint32_t g0 = tile * kIxTile;
      for (uint32_t tt = 0; tt < nt; tt++) {
        const uint32_t own = (uint32_t) pos[t0 + tt] / pool;
        if (own < top || g0 >= own) continue;  // (block-uniform)
        const uint32_t n = own - g0 < kIxTile ? own - g0 : kIxTile;
        for (uint32_t e = threadIdx.x; e < n * 16; e += kThreads) {
          const uint32_t gl = e / 16, h = e % 16;
          float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          const float4 *qh = (const float4*) (qs[tt] + h * kIxRow), *kg = (const float4*) ks[gl];
          for (uint32_t i = 0; i < kIxDim / 4; i++) {
            const float4 a = qh[i], b = kg[i];
            d0 = fmaf(a.x, b.x, d0), d1 = fmaf(a.y, b.y, d1), d2 = fmaf(a.z, b.z, d2), d3 = fmaf(a.w, b.w, d3);
          }
          ds[gl][h] = (d0 + d1) + (d2 + d3);
        }
        __syncthreads();
        if (threadIdx.x < n) {
          float sc = 0;
          for (uint32_t h = 0; h < 16; h++) sc = fmaf(ws[tt][h], fmaxf(ds[threadIdx.x][h], 0.0f), sc);
          scores[(uint64_t) (t0 + tt) * max_groups + g0 + threadIdx.x] = sc;
        }
        __syncthreads();
      }
    }
  }
}

// a prompt's scores on the matrix cores: a block 16 tokens x 64 groups, a wave 16 of the groups; each head's 16 x 16
// tile 8 WMMAs over the 128 dims (f16 in, F32 sums - the prompt's other matrices' read math), its weighted relu
// summed into the score in registers, the heads in order. the keys f16 in LDS once a block, a head's queries in turn.
// not the F32 loop's bits (f16 inputs): a prompt's selections checked against the reference's (test_hy4_indexer_gpu)
constexpr uint32_t kMmTok = 16, kMmGroups = 64, kMmPad = 8, kMmRow = kIxDim + kMmPad;
__global__ __launch_bounds__(128) void ix_score_mm_kernel(const float* q, const float* w, const float* groups,
                                                          uint32_t heads, uint32_t pool, uint32_t top,
                                                          const int32_t* pos, uint32_t n_tok, uint32_t max_groups,
                                                          const int32_t* block_table, uint32_t gpp_shift,
                                                          float* scores) {
  __shared__ _Float16 gk[kMmGroups * kMmRow], qh[kMmTok * kMmRow];
  __shared__ float ws[kMmTok][16];
  const uint32_t t0 = blockIdx.y * kMmTok, g0 = blockIdx.x * kMmGroups, nt = n_tok - t0 < kMmTok ? n_tok - t0 : kMmTok;
  uint32_t most = 0;
  for (uint32_t t = 0; t < nt; t++) {
    const uint32_t own = (uint32_t) pos[t0 + t] / pool;
    if (own >= top && own > most) most = own;
  }
  if (g0 >= most) return;
  const uint32_t ng = most - g0 < kMmGroups ? most - g0 : kMmGroups;
  for (uint32_t i = threadIdx.x; i < kMmGroups * kIxDim; i += 128) {
    const uint32_t r = i / kIxDim, c = i % kIxDim;
    gk[r * kMmRow + c] = (_Float16) (r < ng ? groups[phys_row(g0 + r, block_table, gpp_shift) * kIxDim + c] : 0.0f);
  }
  for (uint32_t i = threadIdx.x; i < kMmTok * 16; i += 128) {
    const uint32_t t = i / 16, h = i % 16;
    ws[t][h] = t < nt && h < heads ? w[(uint64_t) (t0 + t) * heads + h] : 0.0f;
  }
  const uint32_t wave = threadIdx.x / 32;
  osmos_f8 sc = {};
  for (uint32_t h = 0; h < heads; h++) {
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < kMmTok * kIxDim; i += 128) {
      const uint32_t t = i / kIxDim, c = i % kIxDim;
      qh[t * kMmRow + c] = (_Float16) (t < nt ? q[((uint64_t) (t0 + t) * heads + h) * kIxDim + c] : 0.0f);
    }
    __syncthreads();
    osmos_f8 acc = {};
#pragma unroll
    for (uint32_t kc = 0; kc < kIxDim / 16; kc++)
      acc = osmos_mma(osmos_load_a(qh + kc * 16, kMmRow), osmos_load_b_s(gk + wave * 16 * kMmRow + kc * 16, kMmRow), acc);
#pragma unroll
    for (int j = 0; j < 8; j++) sc[j] = fmaf(ws[osmos_acc_row(j)][h], fmaxf(acc[j], 0.0f), sc[j]);
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t t = (uint32_t) osmos_acc_row(j), g = g0 + wave * 16 + (uint32_t) osmos_acc_col(j);
    if (t < nt && g < (uint32_t) pos[t0 + t] / pool) scores[(uint64_t) (t0 + t) * max_groups + g] = sc[j];
  }
}

// a prompt's scores, a wave a token: its 16 heads the 16 rows of a WMMA tile (its queries f16 in registers once, 8
// fragments over the 128 dims), over a block's 128 groups in LDS (f16, 8 tiles of 16) - 64 WMMAs a token, not a
// head's 8 between two syncs; w_h relu(.) over the heads a column sum in the tile (a lane's 8 rows, then its half's
// partner). f16 in, F32 sums: the read's math (ix_score_mm_kernel's inputs; its heads' order another)
constexpr uint32_t kM2Tok = 16, kM2Groups = 128, kM2Row = kIxDim + 8;
__global__ __launch_bounds__(128) void ix_score_mm2_kernel(const float* q, const float* w, const float* groups,
                                                           uint32_t pool, uint32_t top, const int32_t* pos,
                                                           uint32_t n_tok, uint32_t max_groups,
                                                           const int32_t* block_table, uint32_t gpp_shift,
                                                           float* scores) {
  __shared__ __attribute__((aligned(32))) _Float16 gk[kM2Groups * kM2Row];
  const uint32_t t0 = blockIdx.y * kM2Tok, g0 = blockIdx.x * kM2Groups;
  const uint32_t nt = n_tok - t0 < kM2Tok ? n_tok - t0 : kM2Tok, wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint32_t most = 0;
  for (uint32_t t = 0; t < nt; t++) {
    const uint32_t own = (uint32_t) pos[t0 + t] / pool;
    if (own >= top && own > most) most = own;
  }
  if (g0 >= most) return;
  const uint32_t ng = most - g0 < kM2Groups ? most - g0 : kM2Groups;
  for (uint32_t i = threadIdx.x; i < kM2Groups * kIxDim / 4; i += 128) {
    const uint32_t r = i / (kIxDim / 4), c = 4 * (i % (kIxDim / 4));
    const float4 v = r < ng ? *(const float4*) (groups + phys_row(g0 + r, block_table, gpp_shift) * kIxDim + c)
                            : make_float4(0, 0, 0, 0);
    _Float16* o = gk + r * kM2Row + c;
    o[0] = (_Float16) v.x, o[1] = (_Float16) v.y, o[2] = (_Float16) v.z, o[3] = (_Float16) v.w;
  }
  __syncthreads();
  for (uint32_t tt = wave; tt < nt; tt += 4) {
    const uint32_t t = t0 + tt, own = (uint32_t) pos[t] / pool;
    if (own < top || g0 >= own) continue;  // (wave-uniform)
    osmos_fa a[kIxDim / 16];
    const float* qr = q + ((uint64_t) t * 16 + lane % 16) * kIxDim;
#pragma unroll
    for (uint32_t kc = 0; kc < kIxDim / 16; kc++) {
      osmos_h16 v;
#pragma unroll
      for (int e = 0; e < 16; e += 4) {
        const float4 x = *(const float4*) (qr + kc * 16 + e);
        v[e] = (_Float16) x.x, v[e + 1] = (_Float16) x.y, v[e + 2] = (_Float16) x.z, v[e + 3] = (_Float16) x.w;
      }
      a[kc] = v;
    }
    float wr[8];
#pragma unroll
    for (int j = 0; j < 8; j++) wr[j] = w[(uint64_t) t * 16 + osmos_acc_row(j)];
    const uint32_t mine = own - g0 < kM2Groups ? own - g0 : kM2Groups;
    for (uint32_t gt = 0; gt * 16 < mine; gt++) {
      osmos_f8 acc = {};
#pragma unroll
      for (uint32_t kc = 0; kc < kIxDim / 16; kc++)
        acc = osmos_mma(a[kc], osmos_load_b_s(gk + gt * 16 * kM2Row + kc * 16, kM2Row), acc);
      float sc = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) sc = fmaf(wr[j], fmaxf(acc[j], 0.0f), sc);
      sc += __shfl_xor(sc, 16, 32);
      const uint32_t g = gt * 16 + (uint32_t) osmos_acc_col(0);
      if (lane < 16 && g < mine) scores[(uint64_t) t * max_groups + g0 + g] = sc;
    }
  }
}

// the selection: a block a token, its scores the scorer's (ix_score_*)
__device__ inline void ix_select_body(uint32_t t, const int32_t* pos, uint32_t pool, uint32_t top, uint32_t max_groups,
                                      const float* scores, int32_t* sel, int32_t* n_sel, bool dense_only) {
  __shared__ uint32_t lds[kThreads];
  const uint32_t own = (uint32_t) pos[t] / pool;
  int32_t* out = sel + (uint64_t) t * top;
  if (own < top) {  // every complete group, and its own
    for (uint32_t g = threadIdx.x; g <= own; g += kThreads) out[g] = (int32_t) g;
    if (threadIdx.x == 0) n_sel[t] = (int32_t) own + 1;
    return;
  }
  if (dense_only) return;  // (the spread selection's tokens: ix_wide_*)
  const float* sc = scores + (uint64_t) t * max_groups;
  __syncthreads();
  const uint32_t want = top - 1;
  __shared__ uint32_t hist[256], st_prefix, st_need;
  if (threadIdx.x == 0) st_prefix = 0, st_need = want;
  for (int shift = 24; shift >= 0; shift -= 8) {  // the greatest key V with at least `want` keys >= V: four 8-bit
    for (uint32_t b = threadIdx.x; b < 256; b += kThreads) hist[b] = 0;  // digits, a histogram of the keys under
    __syncthreads();                                                     // the prefix so far each (ix_wide_*'s)
    const uint32_t pre = st_prefix, mask = shift == 24 ? 0u : ~0u << (shift + 8);
    for (uint32_t g = threadIdx.x; g < own; g += kThreads) {
      const uint32_t k = order_key(sc[g]);
      if ((k & mask) == (pre & mask)) atomicAdd(&hist[(k >> shift) & 255], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {  // from the top digit down: the first whose keys reach the ones still wanted
      uint32_t acc = 0, b = 255;
      for (;; b--) {
        if (acc + hist[b] >= st_need || b == 0) break;
        acc += hist[b];
      }
      st_prefix = pre | b << shift, st_need -= acc;
    }
    __syncthreads();
  }
  const uint32_t prefix = st_prefix;
  uint32_t over = 0;
  {
    uint32_t c = 0;
    for (uint32_t g = threadIdx.x; g < own; g += kThreads) c += order_key(sc[g]) > prefix;
    block_scan(c, lds, &over);
  }
  const uint32_t ties = want - over;
  uint32_t written = 0, tied = 0;
  for (uint32_t g0 = 0; g0 < own; g0 += kThreads) {  // in group order: a chunk's picks placed by a scan
    const uint32_t g = g0 + threadIdx.x;
    const uint32_t key = g < own ? order_key(sc[g]) : 0;
    const uint32_t eq = g < own && key == prefix;
    uint32_t eq_total = 0, take_total = 0;
    const uint32_t eq_before = block_scan(eq, lds, &eq_total);
    const uint32_t take = g < own && (key > prefix || (eq && tied + eq_before < ties));
    const uint32_t at = block_scan(take, lds, &take_total);
    if (take) out[written + at] = (int32_t) g;
    written += take_total, tied += eq_total;
  }
  if (threadIdx.x == 0) out[want] = (int32_t) own, n_sel[t] = (int32_t) top;
}

__global__ __launch_bounds__(kThreads) void ix_select_kernel(const int32_t* pos, uint32_t pool, uint32_t top,
                                                             uint32_t max_groups, float* scores, int32_t* sel,
                                                             int32_t* n_sel, bool dense_only) {
  ix_select_body(blockIdx.x, pos, pool, top, max_groups, scores, sel, n_sel, dense_only);
}


// the selection spread over the GPU for a step's few tokens (a decode's, a verify's: a block a token's radix over
// 32K groups leaves the GPU idle): the same picks as ix_select_kernel's - the key V
// with count(> V) < want <= count(>= V) by four 8-bit radix passes (each a many-block histogram of the keys under the
// prefix so far, integer atomics: exact in any order; then a block a token picks the digit), then in group order
// every key > V and the first want - count(> V) keys == V (block counts, their offsets, the writes), then its own
struct IxWide {   // a token's state (ix_wide_scratch's): the prefix so far, the keys still wanted, a pass's histogram
  uint32_t prefix, need, hist[256];
};
constexpr uint32_t kWideBlocks = 256;  // a token's blocks over its groups at most (each a chunk of them)

__device__ inline uint32_t wide_chunk(uint32_t own) { return ((own + kWideBlocks - 1) / kWideBlocks + kThreads - 1) / kThreads * kThreads; }

__global__ void ix_wide_init_kernel(const int32_t* pos, uint32_t pool, uint32_t top, IxWide* st) {
  const uint32_t t = blockIdx.x;
  for (uint32_t b = threadIdx.x; b < 256; b += blockDim.x) st[t].hist[b] = 0;
  if (threadIdx.x == 0) st[t].prefix = 0, st[t].need = top - 1;
}

__global__ __launch_bounds__(kThreads) void ix_wide_hist_kernel(const float* scores, const int32_t* pos, uint32_t pool,
                                                                uint32_t top, uint32_t max_groups, uint32_t shift,
                                                                IxWide* st) {
  __shared__ uint32_t h[256];
  const uint32_t t = blockIdx.y, own = (uint32_t) pos[t] / pool, chunk = wide_chunk(own), g0 = blockIdx.x * chunk;
  if (own < top || g0 >= own) return;
  for (uint32_t b = threadIdx.x; b < 256; b += kThreads) h[b] = 0;
  __syncthreads();
  const uint32_t prefix = st[t].prefix, mask = shift == 24 ? 0u : ~0u << (shift + 8);
  const float* sc = scores + (uint64_t) t * max_groups;
  const uint32_t g1 = g0 + chunk < own ? g0 + chunk : own;
  for (uint32_t g = g0 + threadIdx.x; g < g1; g += kThreads) {
    const uint32_t k = order_key(sc[g]);
    if ((k & mask) == (prefix & mask)) atomicAdd(&h[(k >> shift) & 255], 1u);
  }
  __syncthreads();
  for (uint32_t b = threadIdx.x; b < 256; b += kThreads)
    if (h[b]) atomicAdd(&st[t].hist[b], h[b]);
}

__global__ void ix_wide_pick_kernel(const int32_t* pos, uint32_t pool, uint32_t top, uint32_t shift, IxWide* st) {
  const uint32_t t = blockIdx.x, own = (uint32_t) pos[t] / pool;
  if (own < top || threadIdx.x) return;
  uint32_t acc = 0, b = 255;  // from the top digit down: the first whose keys reach the ones still wanted
  for (;; b--) {
    if (acc + st[t].hist[b] >= st[t].need || b == 0) break;
    acc += st[t].hist[b];
  }
  st[t].prefix |= b << shift, st[t].need -= acc;
  for (uint32_t i = 0; i < 256; i++) st[t].hist[i] = 0;
}

__global__ __launch_bounds__(kThreads) void ix_wide_count_kernel(const float* scores, const int32_t* pos, uint32_t pool,
                                                                 uint32_t top, uint32_t max_groups, const IxWide* st,
                                                                 uint32_t* cnt) {
  __shared__ uint32_t lds[kThreads];
  const uint32_t t = blockIdx.y, own = (uint32_t) pos[t] / pool, chunk = wide_chunk(own), g0 = blockIdx.x * chunk;
  if (own < top || g0 >= own) return;
  uint32_t gt = 0, eq = 0;
  const uint32_t v = st[t].prefix, g1 = g0 + chunk < own ? g0 + chunk : own;
  const float* sc = scores + (uint64_t) t * max_groups;
  for (uint32_t g = g0 + threadIdx.x; g < g1; g += kThreads) {
    const uint32_t k = order_key(sc[g]);
    gt += k > v, eq += k == v;
  }
  uint32_t tg = 0, te = 0;
  block_scan(gt, lds, &tg);
  block_scan(eq, lds, &te);
  if (threadIdx.x == 0) cnt[((uint64_t) t * kWideBlocks + blockIdx.x) * 2] = tg, cnt[((uint64_t) t * kWideBlocks + blockIdx.x) * 2 + 1] = te;
}

__global__ __launch_bounds__(kThreads) void ix_wide_write_kernel(const float* scores, const int32_t* pos, uint32_t pool,
                                                                 uint32_t top, uint32_t max_groups, const IxWide* st,
                                                                 const uint32_t* cnt, int32_t* sel, int32_t* n_sel) {
  __shared__ uint32_t lds[kThreads];
  const uint32_t t = blockIdx.y, own = (uint32_t) pos[t] / pool, chunk = wide_chunk(own), g0 = blockIdx.x * chunk;
  if (own < top || g0 >= own) return;
  const uint32_t v = st[t].prefix, ties = st[t].need, want = top - 1;
  uint32_t taken = 0, eq_seen = 0;  // the blocks before this one's (their counts in order: a fixed sum)
  for (uint32_t b = 0; b < blockIdx.x; b++) {
    const uint32_t gt = cnt[((uint64_t) t * kWideBlocks + b) * 2], eq = cnt[((uint64_t) t * kWideBlocks + b) * 2 + 1];
    taken += gt + (eq_seen < ties ? (ties - eq_seen < eq ? ties - eq_seen : eq) : 0), eq_seen += eq;
  }
  int32_t* out = sel + (uint64_t) t * top;
  const float* sc = scores + (uint64_t) t * max_groups;
  const uint32_t g1 = g0 + chunk < own ? g0 + chunk : own;
  for (uint32_t c0 = g0; c0 < g1; c0 += kThreads) {  // in group order: a chunk's picks placed by a scan
    const uint32_t g = c0 + threadIdx.x;
    const uint32_t key = g < g1 ? order_key(sc[g]) : 0;
    const uint32_t eq = g < g1 && key == v;
    uint32_t eq_total = 0, take_total = 0;
    const uint32_t eq_before = block_scan(eq, lds, &eq_total);
    const uint32_t take = g < g1 && (key > v || (eq && eq_seen + eq_before < ties));
    const uint32_t at = block_scan(take, lds, &take_total);
    if (take) out[taken + at] = (int32_t) g;
    taken += take_total, eq_seen += eq_total;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) out[want] = (int32_t) own, n_sel[t] = (int32_t) top;
}

template <uint32_t N>
struct RowsAtBatch {
  Hy4RowsAtRun r[N];
};

template <uint32_t N>
__global__ void rows_at_runs_kernel(RowsAtBatch<N> b, uint32_t len, uint32_t slots) {
  const Hy4RowsAtRun& run = b.r[blockIdx.z];
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) {
    const uint64_t r = slots ? (uint32_t) run.pos[t] % slots : (uint32_t) run.pos[t];
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < len; i += gridDim.x * kThreads)
      run.dst[r * len + i] = run.src[(uint64_t) t * len + i];
  }
}

template <uint32_t N>
bool launch_rows_at_n(const Hy4RowsAtRun* runs, uint32_t m, uint32_t len, uint32_t slots, hipStream_t s) {
  RowsAtBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  const uint32_t bx = (len + kThreads - 1) / kThreads;
  rows_at_runs_kernel<N><<<dim3(bx < 64 ? bx : 64, launches::grid_y(max_tok), m), kThreads, 0, s>>>(b, len, slots);
  return ok();
}

struct IxPoolItem {
  Hy4IxPoolRun r;
  uint32_t gpp_shift;
};

template <uint32_t N>
struct IxPoolBatch {
  IxPoolItem r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(kIxDim) void ix_pool_at_runs_kernel(IxPoolBatch<N> b, uint32_t slots,
                                                                 const uint8_t* w_value, const uint8_t* w_gate,
                                                                 const float* ape, const float* norm_w, uint32_t dim,
                                                                 uint32_t pool, uint32_t rope_dim, float eps,
                                                                 const float* freqs) {
  const IxPoolItem& item = b.r[blockIdx.y];
  const Hy4IxPoolRun& run = item.r;
  if (blockIdx.x >= run.n_tok) return;
  const int32_t p = run.pos[blockIdx.x];
  if (((uint32_t) p + 1) % pool) return;
  ix_pool_body(run.keys, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs, (uint32_t) p / pool, run.groups,
               slots, run.block_table, item.gpp_shift);
}

template <uint32_t N>
bool launch_ix_pool_at_n(const Hy4IxPoolRun* runs, uint32_t m, uint32_t slots, const void* w_value, const void* w_gate,
                         const float* ape, const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim,
                         float eps, const float* freqs, hipStream_t s) {
  IxPoolBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = {runs[i], runs[i].block_table ? ctz_u32(runs[i].page_size / pool) : 0u};
    if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
  }
  ix_pool_at_runs_kernel<N><<<dim3(max_tok, m), kIxDim, 0, s>>>(
      b, slots, (const uint8_t*) w_value, (const uint8_t*) w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs);
  return ok();
}

struct IxSelItem {
  Hy4IxSelectRun r;
  uint64_t score_off;
  uint32_t gpp_shift;
};

template <uint32_t N>
struct IxSelBatch {
  IxSelItem r[N];
};

// batched F32 indexer scoring across m runs (blockIdx.y = run): exact ix_score_kernel bit order
template <uint32_t N>
__global__ __launch_bounds__(kThreads) void ix_score_runs_kernel(IxSelBatch<N> b, uint32_t heads, uint32_t dim,
                                                                 uint32_t pool, uint32_t top, float* scores) {
  const IxSelItem& item = b.r[blockIdx.y];
  const Hy4IxSelectRun& run = item.r;
  ix_score_body(run.q, run.w, run.groups, heads, dim, pool, top, run.pos, run.n_tok, run.max_groups, run.block_table,
                item.gpp_shift, scores + item.score_off);
}

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void ix_select_runs_kernel(IxSelBatch<N> b, uint32_t pool, uint32_t top,
                                                                  const float* scores) {
  const IxSelItem& item = b.r[blockIdx.y];
  const Hy4IxSelectRun& run = item.r;
  if (blockIdx.x >= run.n_tok) return;
  ix_select_body(blockIdx.x, run.pos, pool, top, run.max_groups, scores + item.score_off, run.sel, run.n_sel, false);
}

template <uint32_t N>
bool launch_ix_select_n(const IxSelItem* items, uint32_t m, uint32_t max_tok, uint32_t max_groups_scored,
                        uint32_t heads, uint32_t dim, uint32_t pool, uint32_t top, float* scores, hipStream_t s) {
  IxSelBatch<N> b{};
  for (uint32_t i = 0; i < m; i++) b.r[i] = items[i];
  if (max_groups_scored > 0) {
    ix_score_runs_kernel<N><<<dim3((max_groups_scored + kIxTile - 1) / kIxTile, m), kThreads, 0, s>>>(
        b, heads, dim, pool, top, scores);
    if (!ok()) return false;
  }
  ix_select_runs_kernel<N><<<dim3(max_tok, m), kThreads, 0, s>>>(b, pool, top, scores);
  return ok();
}
}  // namespace

extern "C" uint64_t hy4_hc_scratch(uint32_t n_tok) { return (uint64_t) n_tok * (2 * HY4_HC_MAX + 1) * kHcParts; }

extern "C" bool hy4_hc_pre(const float* h, const float* fn, const float* scale, const float* base, uint32_t rows,
                           uint32_t hc, uint32_t dim, float eps, float hc_eps, float magnitude, const float* norm_w,
                           uint32_t n_tok, float* x, float* post, float* scratch, void* stream) {
  if (!h || !fn || !scale || !base || !norm_w || !x || !scratch || !dim || !n_tok || hc != HY4_HC_MAX ||
      (hc * dim) % kHcParts)
    return false;
  if (rows == 2 * hc ? !post : rows != hc) return false;
  if ((uint64_t) 2 * HY4_HC_MAX * (hc * dim / kHcParts) * 4 > 48 * 1024) return false;  // (a slice's fn rows in LDS)
  const hipStream_t s = st(stream);
  const uint32_t len = hc * dim;
  if (rows == 2 * hc) {
    hc_dot_kernel<2 * HY4_HC_MAX><<<dim3(kHcParts, launches::grid_y((n_tok + kHcTok - 1) / kHcTok)), kThreads,
                                     2 * HY4_HC_MAX * (len / kHcParts) * 4, s>>>(h, fn, len, n_tok, scratch);
    if (!ok()) return false;
    hc_pre_kernel<HY4_HC_MAX, 2 * HY4_HC_MAX><<<n_tok, kThreads, 0, s>>>(h, scratch, scale, base, dim, eps, hc_eps,
                                                                         magnitude, norm_w, x, post);
  } else {
    hc_dot_kernel<HY4_HC_MAX><<<dim3(kHcParts, launches::grid_y((n_tok + kHcTok - 1) / kHcTok)), kThreads,
                                 HY4_HC_MAX * (len / kHcParts) * 4, s>>>(h, fn, len, n_tok, scratch);
    if (!ok()) return false;
    hc_pre_kernel<HY4_HC_MAX, HY4_HC_MAX><<<n_tok, kThreads, 0, s>>>(h, scratch, scale, base, dim, eps, hc_eps,
                                                                     magnitude, norm_w, x, nullptr);
  }
  return ok();
}

extern "C" bool hy4_hc_post(float* h, const float* y, const float* post, uint32_t hc, uint32_t dim, uint32_t n_tok,
                            void* stream) {
  if (!h || !y || !post || !hc || hc > HY4_HC_MAX || !dim || !n_tok) return false;
  const uint64_t n = (uint64_t) n_tok * hc * dim;
  hc_post_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(h, y, post, hc, dim, n);
  return ok();
}

extern "C" bool hy4_rms_hc_post(float* h, const float* x, const float* add, const float* norm_w, float eps,
                                const float* post, uint32_t hc, uint32_t dim, uint32_t n_tok, void* stream) {
  if (!h || !x || !norm_w || !post || !hc || hc > HY4_HC_MAX || !dim || !n_tok) return false;
  rms_hc_post_kernel<<<n_tok, kThreads, 0, st(stream)>>>(h, x, add, norm_w, eps, post, hc, dim);
  return ok();
}

extern "C" bool hy4_head_meta(int32_t* cnt, uint32_t* xo, uint32_t heads, int32_t n, uint32_t stride, void* stream) {
  if (!cnt || !xo || !heads || heads > 256 || n <= 0) return false;
  head_meta_kernel<<<1, heads <= 64 ? 64 : 256, 0, st(stream)>>>(cnt, xo, heads, n, stride);
  return ok();
}

extern "C" bool hy4_scatter_f32(float* dst, const float* src, const int32_t* where, uint32_t n, void* stream) {
  if (!dst || !src || !where || !n) return false;
  scatter_f32_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, st(stream)>>>(dst, src, where, n);
  return ok();
}

extern "C" bool hy4_engram_rows(const float* rows, const float* norm_w, uint32_t cols, uint32_t row_dim,
                                uint32_t n_tok, float* emb, void* stream) {
  const uint64_t blocks = (uint64_t) n_tok * cols;
  if (!rows || !norm_w || !emb || !cols || !row_dim || row_dim > (uint32_t) kRowThreads || !n_tok ||
      blocks > 0xffffffffu)
    return false;
  engram_rows_kernel<<<(uint32_t) blocks, kRowThreads, 0, st(stream)>>>(rows, norm_w, cols, row_dim, emb);
  return ok();
}

extern "C" bool hy4_engram_update(float* h, const float* kv, const float* kv_b, const float* gate,
                                  const float* hc_scale, const float* pre_gamma, uint32_t hc, uint32_t dim,
                                  uint32_t n_tok, void* stream) {
  if (!h || !kv || !kv_b || !gate || !hc_scale || !pre_gamma || !hc || hc > HY4_HC_MAX || !dim || !n_tok)
    return false;
  engram_update_kernel<<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      h, kv, kv_b, gate, hc_scale, pre_gamma, n_tok, hc, dim);
  return ok();
}

extern "C" uint64_t hy4_mla_row_bytes(uint32_t latent, uint32_t rope_dim, bool q8) {
  return mla_row_bytes(latent, rope_dim, q8);
}

extern "C" bool hy4_mla_kv(const float* kva, const float* norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                           const float* freqs, const int32_t* pos, uint32_t n_tok, void* cache, uint32_t slots,
                           bool q8, void* stream) {
  if (!kva || !norm_w || !freqs || !pos || !cache || !latent || latent > HY4_MLA_MAX_LATENT || !rope_dim ||
      rope_dim % 2 || !n_tok || (q8 && latent % 32))
    return false;
  mla_kv_kernel<<<n_tok, kThreads, 0, st(stream)>>>(kva, norm_w, latent, rope_dim, eps, freqs, pos, (uint8_t*) cache,
                                                    slots, nullptr, 0, q8);
  return ok();
}

extern "C" bool hy4_mla_kv_paged(const float* kva, const float* norm_w, uint32_t latent, uint32_t rope_dim, float eps,
                                 const float* freqs, const int32_t* pos, uint32_t n_tok, void* cache,
                                 const int32_t* block_table, uint32_t page_size, bool q8, void* stream) {
  if (!kva || !norm_w || !freqs || !pos || !cache || !latent || latent > HY4_MLA_MAX_LATENT || !rope_dim ||
      rope_dim % 2 || !n_tok || (q8 && latent % 32) || (block_table && !pow2(page_size)))
    return false;
  mla_kv_kernel<<<n_tok, kThreads, 0, st(stream)>>>(kva, norm_w, latent, rope_dim, eps, freqs, pos, (uint8_t*) cache, 0,
                                                    block_table, block_table ? ctz_u32(page_size) : 0u, q8);
  return ok();
}

extern "C" bool hy4_mla_kv_runs(const Hy4KvRun* runs, uint32_t n_runs, const float* norm_w, uint32_t latent,
                                uint32_t rope_dim, float eps, const float* freqs, uint32_t slots, bool q8,
                                void* stream) {
  if (!runs || !n_runs || !norm_w || !freqs || !latent || latent > HY4_MLA_MAX_LATENT || !rope_dim || rope_dim % 2 ||
      (q8 && latent % 32))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].kva || !runs[i].pos || !runs[i].cache || !runs[i].n_tok ||
        (runs[i].block_table && (slots || !pow2(runs[i].page_size))))
      return false;
  if (n_runs == 1)
    return runs[0].block_table
               ? hy4_mla_kv_paged(runs[0].kva, norm_w, latent, rope_dim, eps, freqs, runs[0].pos, runs[0].n_tok,
                                  runs[0].cache, runs[0].block_table, runs[0].page_size, q8, stream)
               : hy4_mla_kv(runs[0].kva, norm_w, latent, rope_dim, eps, freqs, runs[0].pos, runs[0].n_tok,
                            runs[0].cache, slots, q8, stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l =
        m == 1 ? (runs[r0].block_table
                      ? hy4_mla_kv_paged(runs[r0].kva, norm_w, latent, rope_dim, eps, freqs, runs[r0].pos,
                                         runs[r0].n_tok, runs[r0].cache, runs[r0].block_table, runs[r0].page_size, q8,
                                         stream)
                      : hy4_mla_kv(runs[r0].kva, norm_w, latent, rope_dim, eps, freqs, runs[r0].pos, runs[r0].n_tok,
                                   runs[r0].cache, slots, q8, stream))
        : m <= 8 ? launch_mla_kv_n<8>(runs + r0, m, norm_w, latent, rope_dim, eps, freqs, slots, q8, s)
                 : launch_mla_kv_n<HY4_RUNS_MAX>(runs + r0, m, norm_w, latent, rope_dim, eps, freqs, slots, q8, s);
    if (!ok_l) return false;
  }
  return true;
}

/* per-head Q8_0 matvec: chunked in steps of MV_MAX_TOKENS (8) so each head's weights are read ONCE per 8 tokens */
static bool heads_mv(const void* base, uint64_t head_bytes, uint32_t heads, uint32_t n_tok, uint32_t rows,
                     uint32_t cols, const float* x, uint32_t xh, float* y, uint32_t yh, hipStream_t s) {
  const uint32_t xs = heads * xh, ys = heads * yh;
  for (uint32_t t0 = 0; t0 < n_tok; t0 += MV_MAX_TOKENS) {
    const uint32_t nt = n_tok - t0 < MV_MAX_TOKENS ? n_tok - t0 : MV_MAX_TOKENS;
    const float* xt = x + (uint64_t) t0 * xs;
    float* yt = y + (uint64_t) t0 * ys;
    bool ok_l = false;
    switch (nt) {
      case 1: ok_l = launch_heads_mv<1>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      case 2: ok_l = launch_heads_mv<2>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      case 3: ok_l = launch_heads_mv<3>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      case 4: ok_l = launch_heads_mv<4>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      case 5: ok_l = launch_heads_mv<5>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      case 6: ok_l = launch_heads_mv<6>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      case 7: ok_l = launch_heads_mv<7>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      case 8: ok_l = launch_heads_mv<8>((const uint8_t*) base, head_bytes, heads, rows, cols, xt, xh, xs, yt, yh, ys, s); break;
      default: return false;
    }
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_mla_q(const float* q, const void* k_b, uint32_t heads, uint32_t nope, uint32_t latent,
                          uint32_t rope_dim, const float* freqs, const int32_t* pos, uint32_t n_tok, float* qa,
                          void* stream) {
  if (!q || !k_b || !freqs || !pos || !qa || !heads || !nope || nope % kQ8Block || !latent || !rope_dim ||
      rope_dim % 2 || (nope + rope_dim) % 8 || !n_tok)
    return false;
  const hipStream_t s = st(stream);
  const uint32_t qk = nope + rope_dim, row = latent + rope_dim;
  if (!heads_mv(k_b, (uint64_t) latent * nope / kQ8Block * kQ8Bytes, heads, n_tok, latent, nope, q, qk, qa, row, s))
    return false;
  q_rope_kernel<<<dim3(heads, launches::grid_y(n_tok)), 64, 0, s>>>(q, n_tok, heads, qk, row, rope_dim, freqs, pos, qa);
  return ok();
}

extern "C" bool hy4_mla_out(const float* o_lat, const void* v_b, const float* gate, uint32_t heads, uint32_t latent,
                            uint32_t v_dim, uint32_t n_tok, float* out, void* stream) {
  if (!o_lat || !v_b || !gate || !out || !heads || !latent || latent % kQ8Block || latent % 8 || !v_dim ||
      v_dim % 8 || !n_tok)
    return false;
  const hipStream_t s = st(stream);
  if (!heads_mv(v_b, (uint64_t) v_dim * latent / kQ8Block * kQ8Bytes, heads, n_tok, v_dim, latent, o_lat, latent, out,
                v_dim, s))
    return false;
  const uint64_t n = (uint64_t) n_tok * heads * v_dim;
  gate_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, s>>>(out, gate, n);
  return ok();
}

extern "C" bool hy4_ix_pool(const float* keys, const void* w_value, const void* w_gate, const float* ape,
                            const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim, float eps,
                            const float* freqs, uint32_t g0, uint32_t n_groups, float* groups, void* stream) {
  if (!keys || !w_value || !w_gate || !ape || !norm_w || !groups || !dim || dim > kIxDim || dim % kQ8Block || !pool ||
      pool > kIxPoolMax || rope_dim % 2 || rope_dim > dim || !n_groups)
    return false;
  ix_pool_kernel<<<n_groups, kIxDim, 0, st(stream)>>>(keys, (const uint8_t*) w_value, (const uint8_t*) w_gate, ape,
                                                      norm_w, dim, pool, rope_dim, eps, freqs, g0, nullptr, groups, 0,
                                                      nullptr, 0);
  return ok();
}

extern "C" bool hy4_ix_pool_at_paged(const float* keys, uint32_t slots, const void* w_value, const void* w_gate,
                                     const float* ape, const float* norm_w, uint32_t dim, uint32_t pool,
                                     uint32_t rope_dim, float eps, const float* freqs, const int32_t* pos,
                                     uint32_t n_tok, float* groups, const int32_t* block_table, uint32_t page_size,
                                     void* stream) {
  if (!keys || !w_value || !w_gate || !ape || !norm_w || !groups || !pos || !dim || dim > kIxDim || dim % kQ8Block ||
      !pool || pool > kIxPoolMax || rope_dim % 2 || rope_dim > dim || !n_tok ||
      (slots && (slots < pool || slots % pool)) ||
      (block_table && (!pow2(pool) || !pow2(page_size) || page_size < pool)))
    return false;
  ix_pool_kernel<<<n_tok, kIxDim, 0, st(stream)>>>(keys, (const uint8_t*) w_value, (const uint8_t*) w_gate, ape, norm_w,
                                                   dim, pool, rope_dim, eps, freqs, 0, pos, groups, slots, block_table,
                                                   block_table ? ctz_u32(page_size / pool) : 0u);
  return ok();
}

extern "C" bool hy4_ix_pool_at(const float* keys, uint32_t slots, const void* w_value, const void* w_gate,
                               const float* ape, const float* norm_w, uint32_t dim, uint32_t pool, uint32_t rope_dim,
                               float eps, const float* freqs, const int32_t* pos, uint32_t n_tok, float* groups,
                               void* stream) {
  return hy4_ix_pool_at_paged(keys, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs, pos, n_tok,
                              groups, nullptr, 0, stream);
}

extern "C" bool hy4_ix_pool_at_runs(const Hy4IxPoolRun* runs, uint32_t n_runs, uint32_t slots, const void* w_value,
                                    const void* w_gate, const float* ape, const float* norm_w, uint32_t dim,
                                    uint32_t pool, uint32_t rope_dim, float eps, const float* freqs, void* stream) {
  if (!runs || !n_runs || !w_value || !w_gate || !ape || !norm_w || !dim || dim > kIxDim || dim % kQ8Block || !pool ||
      pool > kIxPoolMax || rope_dim % 2 || rope_dim > dim || (slots && (slots < pool || slots % pool)))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].keys || !runs[i].pos || !runs[i].groups || !runs[i].n_tok ||
        (runs[i].block_table && (!pow2(pool) || !pow2(runs[i].page_size) || runs[i].page_size < pool)))
      return false;
  if (n_runs == 1)
    return hy4_ix_pool_at_paged(runs[0].keys, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps, freqs,
                                runs[0].pos, runs[0].n_tok, runs[0].groups, runs[0].block_table, runs[0].page_size,
                                stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l =
        m == 1   ? hy4_ix_pool_at_paged(runs[r0].keys, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps,
                                        freqs, runs[r0].pos, runs[r0].n_tok, runs[r0].groups, runs[r0].block_table,
                                        runs[r0].page_size, stream)
        : m <= 8 ? launch_ix_pool_at_n<8>(runs + r0, m, slots, w_value, w_gate, ape, norm_w, dim, pool, rope_dim, eps,
                                          freqs, s)
                 : launch_ix_pool_at_n<HY4_RUNS_MAX>(runs + r0, m, slots, w_value, w_gate, ape, norm_w, dim, pool,
                                                     rope_dim, eps, freqs, s);
    if (!ok_l) return false;
  }
  return true;
}

__global__ void rows_at_kernel(float* dst, const float* src, const int32_t* pos, uint32_t n, uint32_t len,
                               uint32_t slots) {
  for (uint32_t t = blockIdx.y; t < n; t += gridDim.y) {
    const uint64_t r = slots ? (uint32_t) pos[t] % slots : (uint32_t) pos[t];
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < len; i += gridDim.x * kThreads)
      dst[r * len + i] = src[(uint64_t) t * len + i];
  }
}

extern "C" bool hy4_rows_at(float* dst, const float* src, const int32_t* pos, uint32_t n, uint32_t len, uint32_t slots,
                            void* stream) {
  if (!dst || !src || !pos || !n || !len) return false;
  const uint32_t bx = (len + kThreads - 1) / kThreads;
  rows_at_kernel<<<dim3(bx < 64 ? bx : 64, launches::grid_y(n)), kThreads, 0, st(stream)>>>(dst, src, pos, n, len,
                                                                                            slots);
  return ok();
}

extern "C" bool hy4_rows_at_runs(const Hy4RowsAtRun* runs, uint32_t n_runs, uint32_t len, uint32_t slots,
                                 void* stream) {
  if (!runs || !n_runs || !len) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].dst || !runs[i].src || !runs[i].pos || !runs[i].n_tok) return false;
  if (n_runs == 1) return hy4_rows_at(runs[0].dst, runs[0].src, runs[0].pos, runs[0].n_tok, len, slots, stream);
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += HY4_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < HY4_RUNS_MAX ? n_runs - r0 : HY4_RUNS_MAX;
    const bool ok_l = m == 1   ? hy4_rows_at(runs[r0].dst, runs[r0].src, runs[r0].pos, runs[r0].n_tok, len, slots, stream)
                      : m <= 8 ? launch_rows_at_n<8>(runs + r0, m, len, slots, s)
                               : launch_rows_at_n<HY4_RUNS_MAX>(runs + r0, m, len, slots, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_ix_query(float* q, float* w, uint32_t heads, uint32_t dim, uint32_t rope_dim, const float* freqs,
                             const int32_t* pos, uint32_t n_tok, void* stream) {
  if (!q || !w || !freqs || !pos || !heads || !dim || rope_dim % 2 || rope_dim > dim || !n_tok) return false;
  const float scale = (float) (1.0 / sqrt((double) heads) * (1.0 / sqrt((double) dim)));
  ix_query_kernel<<<n_tok, kThreads, 0, st(stream)>>>(q, w, heads, dim, rope_dim, freqs, pos, scale);
  return ok();
}

// the spread selection's scratch: kIxSpreadTokens tokens' state, then their blocks' counts (whole IxWide's first)
static constexpr size_t kSpreadState = (kIxSpreadTokens * sizeof(IxWide) + 255) / 256 * 256;
extern "C" size_t hy4_ix_spread_bytes(void) { return kSpreadState + (size_t) kIxSpreadTokens * kWideBlocks * 2 * 4; }

extern "C" bool hy4_ix_select_paged(const float* q, const float* w, const float* groups, uint32_t heads, uint32_t dim,
                                    uint32_t pool, uint32_t top, const int32_t* pos, uint32_t n_tok,
                                    uint32_t max_groups, float* scores, int32_t* sel, int32_t* n_sel, bool read,
                                    void* spread_scratch, const int32_t* block_table, uint32_t page_size,
                                    void* stream) {
  if (!q || !w || !groups || !pos || !scores || !sel || !n_sel || !heads || heads > 16 || !dim || dim > kIxDim ||
      !pool || top < 2 || !n_tok || !max_groups ||
      (block_table && (!pow2(pool) || !pow2(page_size) || page_size < pool)))
    return false;
  // every token's own < top (guaranteed when max_groups < top): dense prefix only, skip scoring and wide radix
  if (max_groups < top) {
    ix_select_kernel<<<n_tok, kThreads, 0, st(stream)>>>(pos, pool, top, max_groups, scores, sel, n_sel, false);
    return ok();
  }
  const uint32_t gpp_shift = block_table ? ctz_u32(page_size / pool) : 0u;
  // a read's scores the matrix cores' at any step size (its bits a prompt's however it is split); a decode's or a
  // verify's F32. the selection over many blocks for a step's few tokens when max_groups > 4096 (measured crossover on
  // gfx1151: <= 4096 groups is 13-59% faster in 1 launch vs 11 launches; same picks either way: integer counts)
  constexpr uint32_t kIxSpreadMinGroups = 4096;
  const bool spread = n_tok <= kIxSpreadTokens && max_groups > kIxSpreadMinGroups;
  if (spread && !spread_scratch) return false;  // (the caller's: hy4_ix_spread_bytes, made with its forward)
  if (read && dim == kIxDim && heads == 16)
    ix_score_mm2_kernel<<<dim3((max_groups + kM2Groups - 1) / kM2Groups, (n_tok + kM2Tok - 1) / kM2Tok), 128, 0,
                          st(stream)>>>(q, w, groups, pool, top, pos, n_tok, max_groups, block_table, gpp_shift,
                                        scores);
  else if (read && dim == kIxDim && heads <= 16)
    ix_score_mm_kernel<<<dim3((max_groups + kMmGroups - 1) / kMmGroups, (n_tok + kMmTok - 1) / kMmTok), 128, 0,
                         st(stream)>>>(q, w, groups, heads, pool, top, pos, n_tok, max_groups, block_table, gpp_shift,
                                       scores);
  else if (!read && heads == 16 && dim == kIxDim)
    ix_score_persist_kernel<<<kIxPBlocks, kThreads, 0, st(stream)>>>(q, w, groups, pool, top, pos, n_tok, max_groups,
                                                                     block_table, gpp_shift, scores);
  else
    ix_score_kernel<<<(max_groups + kIxTile - 1) / kIxTile, kThreads, 0, st(stream)>>>(
        q, w, groups, heads, dim, pool, top, pos, n_tok, max_groups, block_table, gpp_shift, scores);
  if (!ok()) return false;
  ix_select_kernel<<<n_tok, kThreads, 0, st(stream)>>>(pos, pool, top, max_groups, scores, sel, n_sel, spread);
  if (!ok()) return false;
  if (!spread) return true;
  IxWide* wst = (IxWide*) spread_scratch;
  uint32_t* wcnt = (uint32_t*) ((char*) spread_scratch + kSpreadState);
  const hipStream_t s = st(stream);
  const dim3 grid(kWideBlocks, n_tok);
  ix_wide_init_kernel<<<n_tok, 64, 0, s>>>(pos, pool, top, wst);
  if (!ok()) return false;
  for (int shift = 24; shift >= 0; shift -= 8) {
    ix_wide_hist_kernel<<<grid, kThreads, 0, s>>>(scores, pos, pool, top, max_groups, (uint32_t) shift, wst);
    if (!ok()) return false;
    ix_wide_pick_kernel<<<n_tok, 64, 0, s>>>(pos, pool, top, (uint32_t) shift, wst);
    if (!ok()) return false;
  }
  ix_wide_count_kernel<<<grid, kThreads, 0, s>>>(scores, pos, pool, top, max_groups, wst, wcnt);
  if (!ok()) return false;
  ix_wide_write_kernel<<<grid, kThreads, 0, s>>>(scores, pos, pool, top, max_groups, wst, wcnt, sel, n_sel);
  return ok();
}

extern "C" bool hy4_ix_select(const float* q, const float* w, const float* groups, uint32_t heads, uint32_t dim,
                              uint32_t pool, uint32_t top, const int32_t* pos, uint32_t n_tok, uint32_t max_groups,
                              float* scores, int32_t* sel, int32_t* n_sel, bool read, void* spread_scratch,
                              void* stream) {
  return hy4_ix_select_paged(q, w, groups, heads, dim, pool, top, pos, n_tok, max_groups, scores, sel, n_sel, read,
                             spread_scratch, nullptr, 0, stream);
}

extern "C" bool hy4_ix_select_runs(const Hy4IxSelectRun* runs, uint32_t n_runs, uint32_t heads, uint32_t dim,
                                   uint32_t pool, uint32_t top, float* scores, uint64_t score_floats, bool read,
                                   void* spread_scratch, void* stream) {
  if (!runs || !n_runs || !scores || !heads || heads > 16 || !dim || dim > kIxDim || !pool || top < 2) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].q || !runs[i].w || !runs[i].groups || !runs[i].pos || !runs[i].sel || !runs[i].n_sel ||
        !runs[i].n_tok || !runs[i].max_groups ||
        (runs[i].block_table && (!pow2(pool) || !pow2(runs[i].page_size) || runs[i].page_size < pool)))
      return false;
  if (n_runs == 1 || read) {
    for (uint32_t i = 0; i < n_runs; i++)
      if (!hy4_ix_select_paged(runs[i].q, runs[i].w, runs[i].groups, heads, dim, pool, top, runs[i].pos, runs[i].n_tok,
                               runs[i].max_groups, scores, runs[i].sel, runs[i].n_sel, read, spread_scratch,
                               runs[i].block_table, runs[i].page_size, stream))
        return false;
    return true;
  }
  const hipStream_t s = st(stream);
  constexpr uint32_t kMaxBatchedGroups = 16384;
  uint32_t i = 0;
  while (i < n_runs) {
    IxSelItem items[HY4_RUNS_MAX];
    uint32_t m = 0, max_tok = 0, max_groups_scored = 0;
    uint64_t used = 0;
    while (i < n_runs && m < HY4_RUNS_MAX && runs[i].max_groups <= kMaxBatchedGroups) {
      const bool needs_score = runs[i].max_groups >= top;
      const uint64_t need = needs_score ? (uint64_t) runs[i].n_tok * runs[i].max_groups : 0;
      if (need > score_floats) break;
      if (m > 0 && used + need > score_floats) break;
      items[m] = {runs[i], used, runs[i].block_table ? ctz_u32(runs[i].page_size / pool) : 0u};
      used += need;
      if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
      if (needs_score && runs[i].max_groups > max_groups_scored) max_groups_scored = runs[i].max_groups;
      m++, i++;
    }
    if (m == 0) {
      if (!hy4_ix_select_paged(runs[i].q, runs[i].w, runs[i].groups, heads, dim, pool, top, runs[i].pos, runs[i].n_tok,
                               runs[i].max_groups, scores, runs[i].sel, runs[i].n_sel, read, spread_scratch,
                               runs[i].block_table, runs[i].page_size, stream))
        return false;
      i++;
      continue;
    }
    const bool ok_l = m == 1   ? hy4_ix_select_paged(items[0].r.q, items[0].r.w, items[0].r.groups, heads, dim, pool,
                                                     top, items[0].r.pos, items[0].r.n_tok, items[0].r.max_groups,
                                                     scores, items[0].r.sel, items[0].r.n_sel, read, spread_scratch,
                                                     items[0].r.block_table, items[0].r.page_size, stream)
                      : m <= 8 ? launch_ix_select_n<8>(items, m, max_tok, max_groups_scored, heads, dim, pool, top,
                                                       scores, s)
                               : launch_ix_select_n<HY4_RUNS_MAX>(items, m, max_tok, max_groups_scored, heads, dim,
                                                                  pool, top, scores, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool hy4_mla_qrope(const float* q, uint32_t heads, uint32_t qk, uint32_t row, uint32_t rope_dim,
                              const float* freqs, const int32_t* pos, uint32_t n_tok, float* qa, void* stream) {
  if (!q || !freqs || !pos || !qa || !heads || !n_tok || !rope_dim || rope_dim % 2 || rope_dim > qk || rope_dim > row)
    return false;
  q_rope_kernel<<<dim3(heads, launches::grid_y(n_tok)), 64, 0, st(stream)>>>(q, n_tok, heads, qk, row, rope_dim, freqs,
                                                                             pos, qa);
  return ok();
}

extern "C" bool hy4_gate_mul(float* out, const float* gate, uint64_t n, void* stream) {
  if (!out || !gate || !n) return false;
  gate_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(out, gate, n);
  return ok();
}

// DFly2's draft block: each draft row's groups - the target layer's picks for the last accepted token (its
// snapshot: snap_n groups ascending, the last the token's own) and every group after that one through the row's own
// position (the block's rows, written at anchor ..): a thread a row
__device__ inline void dfly_sel_body(const int32_t* snap, const int32_t* snap_n, int32_t anchor, uint32_t pool,
                                     uint32_t rows, uint32_t cap, int32_t* sel, int32_t* n_sel) {
  const uint32_t j = threadIdx.x;
  if (j >= rows) return;
  const int32_t n = *snap_n, own = (anchor - 1) / (int32_t) pool, last = (anchor + (int32_t) j) / (int32_t) pool;
  int32_t* out = sel + (uint64_t) j * cap;
  for (int32_t i = 0; i < n; i++) out[i] = snap[i];
  int32_t k = n;
  for (int32_t g = own + 1; g <= last; g++) out[k++] = g;
  n_sel[j] = k;
}

__global__ void dfly_sel_kernel(const int32_t* snap, const int32_t* snap_n, int32_t anchor, uint32_t pool,
                                uint32_t rows, uint32_t cap, int32_t* sel, int32_t* n_sel) {
  dfly_sel_body(snap, snap_n, anchor, pool, rows, cap, sel, n_sel);
}

extern "C" bool hy4_dfly_sel(const int32_t* snap, const int32_t* snap_n, int32_t anchor, uint32_t pool, uint32_t top,
                             uint32_t rows, uint32_t cap, int32_t* sel, int32_t* n_sel, void* stream) {
  if (!snap || !snap_n || anchor < 1 || !pool || !rows || rows > HY4_DFLY_MAX_ROWS ||
      cap < top + (rows + pool - 1) / pool + 1 || !sel || !n_sel)
    return false;
  dfly_sel_kernel<<<1, 64, 0, st(stream)>>>(snap, snap_n, anchor, pool, rows, cap, sel, n_sel);
  return ok();
}

struct DflySelBatch {
  Hy4DflySelRun r[HY4_RUNS_MAX];
};
__global__ void dfly_sel_runs_kernel(DflySelBatch b, uint32_t pool, uint32_t rows, uint32_t cap) {
  const Hy4DflySelRun& run = b.r[blockIdx.x];
  dfly_sel_body(run.snap, run.snap_n, run.anchor, pool, rows, cap, run.sel, run.n_sel);
}

extern "C" bool hy4_dfly_sel_runs(const Hy4DflySelRun* runs, uint32_t n_runs, uint32_t pool, uint32_t top,
                                  uint32_t rows, uint32_t cap, void* stream) {
  if (!runs || !n_runs || !pool || !rows || rows > HY4_DFLY_MAX_ROWS || cap < top + (rows + pool - 1) / pool + 1)
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].snap || !runs[i].snap_n || runs[i].anchor < 1 || !runs[i].sel || !runs[i].n_sel) return false;
  if (n_runs == 1)
    return hy4_dfly_sel(runs[0].snap, runs[0].snap_n, runs[0].anchor, pool, top, rows, cap, runs[0].sel, runs[0].n_sel,
                        stream);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += HY4_RUNS_MAX) {
    const uint32_t c = n_runs - a < HY4_RUNS_MAX ? n_runs - a : HY4_RUNS_MAX;
    DflySelBatch b{};
    for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
    dfly_sel_runs_kernel<<<c, 64, 0, ss>>>(b, pool, rows, cap);
    if (!ok()) return false;
  }
  return true;
}

// a row's greatest logit (the lowest index among equal ones) and its softmax probability: max, then sum exp(x - max)
// by a fixed tree, p = 1 / sum
constexpr int kPickThreads = 1024;
__global__ __launch_bounds__(kPickThreads) void dfly_pick_kernel(const float* x, uint32_t n, int32_t* id, float* p) {
  __shared__ float lds[kPickThreads];
  __shared__ int ldi[kPickThreads];
  const float* row = x + (uint64_t) blockIdx.x * n;
  float m = -INFINITY;
  int mi = 0;
  for (uint32_t i = threadIdx.x; i < n; i += kPickThreads)
    if (row[i] > m) m = row[i], mi = (int) i;
  const int best = block_argmax<kPickThreads>(&m, mi, lds, ldi);
  float s = 0;
  for (uint32_t i = threadIdx.x; i < n; i += kPickThreads) s += expf(row[i] - m);
  s = block_sum<kPickThreads>(s, lds);
  if (threadIdx.x == 0) id[blockIdx.x] = best, p[blockIdx.x] = 1.0f / s;
}

extern "C" bool hy4_dfly_pick(const float* logits, uint32_t n, int32_t* id, float* p, void* stream) {
  if (!logits || !n || !id || !p) return false;
  dfly_pick_kernel<<<1, kPickThreads, 0, st(stream)>>>(logits, n, id, p);
  return ok();
}

extern "C" bool hy4_dfly_pick_many(const float* logits, uint32_t n, uint32_t rows, int32_t* id, float* p,
                                   void* stream) {
  if (!logits || !n || !rows || !id || !p) return false;
  dfly_pick_kernel<<<rows, kPickThreads, 0, st(stream)>>>(logits, n, id, p);
  return ok();
}

// Multi-block schedule-invariant DFly2 argmax + softmax probability (64 blocks x 256 threads per row).
constexpr uint32_t kPickSplit = 64;
constexpr uint32_t kPickBlock = 256;

__global__ __launch_bounds__(kPickBlock) void dfly_pick_max_kernel(const float* __restrict__ x, uint32_t n,
                                                                   uint32_t rows, float* __restrict__ pv,
                                                                   int32_t* __restrict__ pi) {
  __shared__ float lds[kPickBlock];
  __shared__ int ldi[kPickBlock];
  const uint32_t b = blockIdx.x;
  const uint32_t per = (n + kPickSplit - 1) / kPickSplit;
  const uint32_t lo = b * per, hi = lo + per < n ? lo + per : n;
  for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const float* row = x + (uint64_t) r * n;
    float bv = -INFINITY;
    int bi = 0;  // (dfly_pick_kernel's: a NaN never taken, a row of -inf (or NaN) picks 0 - the lowest index of the ties)
    for (uint32_t i = lo + threadIdx.x; i < hi; i += kPickBlock) {
      const float v = row[i];
      if (v > bv) bv = v, bi = (int) i;
    }
    const int best = block_argmax<kPickBlock>(&bv, bi, lds, ldi);
    if (!threadIdx.x) pv[(uint64_t) r * kPickSplit + b] = bv, pi[(uint64_t) r * kPickSplit + b] = best;
  }
}

__global__ __launch_bounds__(kPickBlock) void dfly_pick_sum_kernel(const float* __restrict__ x, uint32_t n,
                                                                   uint32_t rows, const float* __restrict__ pv,
                                                                   float* __restrict__ ps) {
  __shared__ float lds[kPickBlock];
  __shared__ float lm[kPickSplit];
  const uint32_t b = blockIdx.x;
  const uint32_t per = (n + kPickSplit - 1) / kPickSplit;
  const uint32_t lo = b * per, hi = lo + per < n ? lo + per : n;
  for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
    if (threadIdx.x < kPickSplit) lm[threadIdx.x] = pv[(uint64_t) r * kPickSplit + threadIdx.x];
    __syncthreads();
    for (uint32_t h = kPickSplit / 2; h > 0; h >>= 1) {
      if (threadIdx.x < h) lm[threadIdx.x] = fmaxf(lm[threadIdx.x], lm[threadIdx.x + h]);
      __syncthreads();
    }
    const float m = lm[0];
    const float* row = x + (uint64_t) r * n;
    float s = 0.0f;
    for (uint32_t i = lo + threadIdx.x; i < hi; i += kPickBlock) s += expf(row[i] - m);
    s = block_sum<kPickBlock>(s, lds);
    if (!threadIdx.x) ps[(uint64_t) r * kPickSplit + b] = s;
  }
}

__global__ __launch_bounds__(kPickSplit) void dfly_pick_merge_kernel(const float* __restrict__ pv,
                                                                     const int32_t* __restrict__ pi,
                                                                     const float* __restrict__ ps,
                                                                     int32_t* __restrict__ id,
                                                                     float* __restrict__ p) {
  __shared__ float lds[kPickSplit];
  __shared__ int ldi[kPickSplit];
  const uint32_t r = blockIdx.x, t = threadIdx.x;
  float v = pv[(uint64_t) r * kPickSplit + t];
  const int best = block_argmax<kPickSplit>(&v, pi[(uint64_t) r * kPickSplit + t], lds, ldi);
  const float s = block_sum<kPickSplit>(ps[(uint64_t) r * kPickSplit + t], lds);
  if (!t) id[r] = best, p[r] = 1.0f / s;
}

extern "C" uint64_t hy4_dfly_pick_scratch(uint32_t rows) {
  return (uint64_t) rows * kPickSplit * (sizeof(float) + sizeof(int32_t) + sizeof(float));
}

extern "C" bool hy4_dfly_pick_fast(const float* logits, uint32_t n, uint32_t rows, int32_t* id, float* p,
                                   void* scratch, void* stream) {
  if (!logits || !n || !rows || !id || !p || !scratch) return false;
  const hipStream_t ss = st(stream);
  float* pv = (float*) scratch;
  int32_t* pi = (int32_t*) (pv + (uint64_t) rows * kPickSplit);
  float* ps = (float*) (pi + (uint64_t) rows * kPickSplit);
  dfly_pick_max_kernel<<<dim3(kPickSplit, launches::grid_y(rows)), kPickBlock, 0, ss>>>(logits, n, rows, pv, pi);
  if (!ok()) return false;
  dfly_pick_sum_kernel<<<dim3(kPickSplit, launches::grid_y(rows)), kPickBlock, 0, ss>>>(logits, n, rows, pv, ps);
  if (!ok()) return false;
  dfly_pick_merge_kernel<<<rows, kPickSplit, 0, ss>>>(pv, pi, ps, id, p);
  return ok();
}
