// Qwen3.8-Flash-Next's n-gram table (include/osmos/gpu/q4x_ops.h): its rows decoded, the gate, the residual's add
#include "block.h"
#include "launch.h"
#include "quant.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr float kDotFloor = 1e-6f; /* the gate's |dot| floor before its square root (llama.cpp's clamp) */
constexpr uint32_t kMaxHc = 8;
constexpr uint32_t kPleCache = 10;  // up to 2560 dims kept in registers (zero second DRAM pass)

// sigmoid(sign(x) * sqrt(max(|x|, floor))): a zero dot's sign 0 (gate one half), a NaN dot's NaN
__device__ __forceinline__ float ple_gate_of(float x) {
  const float ax = fabsf(x);
  return sigmoid(x == 0.0f ? 0.0f : copysignf(sqrtf(ax < kDotFloor ? kDotFloor : ax), x));
}


// a thread a chunk (8 values) of a row, 2D (chunks, rows): avoids 64-bit div/mod
template <quant::Type T>
__global__ __launch_bounds__(kThreads) void rows_kernel(const uint8_t* __restrict__ table, uint64_t row_bytes,
                                                        uint32_t row_values, const int32_t* __restrict__ rows,
                                                        uint32_t n, float* __restrict__ out) {
  using B = quant::Block<T>;
  const uint32_t per_row = row_values / quant::kChunk;
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= per_row) return;
  const uint32_t v0 = c * quant::kChunk;
  const uint64_t blk_off = (uint64_t) (v0 / B::values) * B::bytes;
  const int sub = (int) (v0 % B::values / quant::kChunk);
  for (uint32_t r = blockIdx.y; r < n; r += gridDim.y) {
    const int32_t ri = rows[r];
    float* dst = out + (uint64_t) r * row_values + v0;
    if (ri < 0) {
#pragma unroll
      for (uint32_t j = 0; j < quant::kChunk; j++) dst[j] = 0.0f;
      continue;
    }
    const uint8_t* row = table + (uint64_t) (uint32_t) ri * row_bytes;
    quant::decode<T>(row + blk_off, sub, dst);
  }
}

// a block a (stream, token): the dot, its gate, the gated value
__global__ __launch_bounds__(kThreads) void ple_gate_kernel(const float* key, const float* query, const float* value,
                                                            uint32_t n_tok, uint32_t hc, uint32_t dim, float* gate,
                                                            float* gated) {
  __shared__ float lds[kThreads];
  const uint32_t s = blockIdx.x;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t at = ((uint64_t) t * hc + s) * dim;
    float dot = 0;
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) dot += key[at + d] * query[at + d];
    const float x = block_sum<kThreads>(dot, lds) / sqrtf((float) dim);
    const float gv = ple_gate_of(x);
    if (!threadIdx.x) gate[(uint64_t) t * hc + s] = gv;
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) gated[at + d] = value[(uint64_t) t * dim + d] * gv;
  }
}

// fused hc_norm(key) + hc_norm(query) + ple_gate + hc_norm(gated): 1 launch instead of 4, zero kn/qn DRAM traffic,
// exact thread-strided sum-of-squares and block_sum<256> order (0-ULP)
__global__ __launch_bounds__(kThreads) void ple_gate_norm_kernel(
    const float* __restrict__ key, const float* __restrict__ query, const float* __restrict__ value,
    const float* __restrict__ w_key, const float* __restrict__ w_query, const float* __restrict__ w_conv,
    uint32_t n_tok, uint32_t hc, uint32_t dim, float eps, float* __restrict__ gate, float* __restrict__ gated,
    float* __restrict__ nrm) {
  __shared__ float lds[kThreads];
  const uint32_t s = blockIdx.x;
  const float* wk = w_key + (uint64_t) s * dim;
  const float* wq = w_query + (uint64_t) s * dim;
  const float* wc = w_conv + (uint64_t) s * dim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t at = ((uint64_t) t * hc + s) * dim;
    const float* kp = key + at;
    const float* qp = query + at;
    const float* vp = value + (uint64_t) t * dim;
    float* gp = gated + at;
    float* np = nrm + at;
    float ssk = 0.0f, ssq = 0.0f;
    if (dim <= kPleCache * kThreads) {
      float kv[kPleCache], qv[kPleCache];
#pragma unroll
      for (uint32_t i = 0; i < kPleCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float uk = kp[d], uq = qp[d];
          kv[i] = uk, qv[i] = uq;
          ssk += uk * uk;
          ssq += uq * uq;
        }
      }
      const float rk = 1.0f / sqrtf(block_sum<kThreads>(ssk, lds) / (float) dim + eps);
      const float rq = 1.0f / sqrtf(block_sum<kThreads>(ssq, lds) / (float) dim + eps);
      float dot = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kPleCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) dot += (kv[i] * rk * wk[d]) * (qv[i] * rq * wq[d]);
      }
      const float x = block_sum<kThreads>(dot, lds) / sqrtf((float) dim);
      const float gv = ple_gate_of(x);
      if (!threadIdx.x && gate) gate[(uint64_t) t * hc + s] = gv;
      float ssg = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < kPleCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float gval = vp[d] * gv;
          gp[d] = gval;
          kv[i] = gval;
          ssg += gval * gval;
        }
      }
      const float rg = 1.0f / sqrtf(block_sum<kThreads>(ssg, lds) / (float) dim + eps);
#pragma unroll
      for (uint32_t i = 0; i < kPleCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) np[d] = kv[i] * rg * wc[d];
      }
      continue;
    }
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float uk = kp[d], uq = qp[d];
      ssk += uk * uk;
      ssq += uq * uq;
    }
    const float rk = 1.0f / sqrtf(block_sum<kThreads>(ssk, lds) / (float) dim + eps);
    const float rq = 1.0f / sqrtf(block_sum<kThreads>(ssq, lds) / (float) dim + eps);
    float dot = 0.0f;
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) dot += (kp[d] * rk * wk[d]) * (qp[d] * rq * wq[d]);
    const float x = block_sum<kThreads>(dot, lds) / sqrtf((float) dim);
    const float gv = ple_gate_of(x);
    if (!threadIdx.x && gate) gate[(uint64_t) t * hc + s] = gv;
    float ssg = 0.0f;
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float gval = vp[d] * gv;
      gp[d] = gval;
      ssg += gval * gval;
    }
    const float rg = 1.0f / sqrtf(block_sum<kThreads>(ssg, lds) / (float) dim + eps);
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) np[d] = gp[d] * rg * wc[d];
  }
}

__global__ __launch_bounds__(kThreads) void add2_vec_kernel(float* __restrict__ h, const float* __restrict__ a,
                                                            const float* __restrict__ b, uint64_t n4, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n4) {
    float4 hv = reinterpret_cast<float4*>(h)[i];
    const float4 av = reinterpret_cast<const float4*>(a)[i];
    const float4 bv = reinterpret_cast<const float4*>(b)[i];
    hv.x += av.x + bv.x;
    hv.y += av.y + bv.y;
    hv.z += av.z + bv.z;
    hv.w += av.w + bv.w;
    reinterpret_cast<float4*>(h)[i] = hv;
  } else if (i == n4) {
    for (uint64_t k = n4 * 4u; k < n; k++) h[k] += a[k] + b[k];
  }
}

__global__ __launch_bounds__(kThreads) void add2_kernel(float* __restrict__ h, const float* __restrict__ a,
                                                        const float* __restrict__ b, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) h[i] += a[i] + b[i];
}

template <quant::Type T>
bool rows_launch(const void* table, uint64_t row_bytes, uint32_t row_values, const int32_t* rows, uint32_t n,
                 float* out, hipStream_t s) {
  const uint32_t per_row = row_values / quant::kChunk;
  if (row_values % quant::Block<T>::values ||
      row_bytes != (uint64_t) (row_values / quant::Block<T>::values) * quant::Block<T>::bytes)
    return false;
  rows_kernel<T><<<dim3(grid(per_row), launches::grid_y(n)), kThreads, 0, s>>>((const uint8_t*) table, row_bytes,
                                                                               row_values, rows, n, out);
  return ok();
}

__global__ __launch_bounds__(kThreads) void streams_kernel(const float* __restrict__ x, uint32_t n_tok, uint32_t hc,
                                                           uint32_t dim, float* __restrict__ h) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const float v = x[(uint64_t) t * dim + d];
    for (uint32_t s = 0; s < hc; s++) h[((uint64_t) t * hc + s) * dim + d] = v;
  }
}

}  // namespace

extern "C" bool q4x_streams(const float* x, uint32_t n_tok, uint32_t hc, uint32_t dim, float* h, void* stream) {
  if (!x || !h || !n_tok || !hc || hc > kMaxHc || !dim) return false;
  streams_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(x, n_tok, hc, dim, h);
  return ok();
}

extern "C" bool q4x_rows(uint32_t type, const void* table, uint64_t row_bytes, uint32_t row_values,
                         const int32_t* rows, uint32_t n, float* out, void* stream) {
  if (!table || !rows || !out || !n || !row_values) return false;
  switch (type) {
    case quant::kQ5_1: return rows_launch<quant::kQ5_1>(table, row_bytes, row_values, rows, n, out, st(stream));
    case quant::kQ8_0: return rows_launch<quant::kQ8_0>(table, row_bytes, row_values, rows, n, out, st(stream));
    case quant::kQ4_K: return rows_launch<quant::kQ4_K>(table, row_bytes, row_values, rows, n, out, st(stream));
    case quant::kQ5_K: return rows_launch<quant::kQ5_K>(table, row_bytes, row_values, rows, n, out, st(stream));
    case quant::kQ6_K: return rows_launch<quant::kQ6_K>(table, row_bytes, row_values, rows, n, out, st(stream));
    case quant::kIQ4_NL: return rows_launch<quant::kIQ4_NL>(table, row_bytes, row_values, rows, n, out, st(stream));
    case quant::kBF16: return rows_launch<quant::kBF16>(table, row_bytes, row_values, rows, n, out, st(stream));
    case quant::kFP8_128: return rows_launch<quant::kFP8_128>(table, row_bytes, row_values, rows, n, out, st(stream));
    default: return false;
  }
}

extern "C" bool q4x_ple_gate(const float* key, const float* query, const float* value, uint32_t n_tok, uint32_t hc,
                             uint32_t dim, float* gate, float* gated, void* stream) {
  if (!key || !query || !value || !gate || !gated || !n_tok || !hc || hc > kMaxHc || !dim) return false;
  ple_gate_kernel<<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(key, query, value, n_tok, hc, dim,
                                                                                  gate, gated);
  return ok();
}

extern "C" bool q4x_ple_gate_norm(const float* key, const float* query, const float* value, const float* w_key,
                                  const float* w_query, const float* w_conv, uint32_t n_tok, uint32_t hc, uint32_t dim,
                                  float eps, float* gate, float* gated, float* nrm, void* stream) {
  if (!key || !query || !value || !w_key || !w_query || !w_conv || !gated || !nrm || !n_tok || !hc || hc > kMaxHc ||
      !dim || !launches::eps_ok(eps))
    return false;
  ple_gate_norm_kernel<<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      key, query, value, w_key, w_query, w_conv, n_tok, hc, dim, eps, gate, gated, nrm);
  return ok();
}

extern "C" bool q4x_add2(float* h, const float* a, const float* b, uint64_t n, void* stream) {
  if (!h || !a || !b || !n) return false;
  if ((((uintptr_t) h | (uintptr_t) a | (uintptr_t) b) & 15u) == 0 && n >= 4) {
    const uint64_t n4 = n / 4u, work = n4 + (n & 3u ? 1u : 0u);
    if (!launches::grid_ok(work)) return false;
    add2_vec_kernel<<<grid(work), kThreads, 0, st(stream)>>>(h, a, b, n4, n);
    return ok();
  }
  if (!launches::grid_ok(n)) return false;
  add2_kernel<<<grid(n), kThreads, 0, st(stream)>>>(h, a, b, n);
  return ok();
}
