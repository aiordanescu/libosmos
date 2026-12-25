// Qwen3.8-Flash-Next's own steps (include/osmos/gpu/q4x_ops.h), F32
#include "block.h"
#include "launch.h"
#include "quant.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr uint32_t kMaxHc = 8;



// direct (row, col) side x16 write for (t, s, d) when side.cols == hc * dim (q4x_mix) or dim, avoiding 64-bit div/mod
__device__ inline void hc_side_put(const Q4xX16& side, uint32_t t, uint32_t s, uint32_t d, uint32_t hc, uint32_t dim,
                                   float v) {
  if (!side.x16) return;
  if (side.cols == hc * dim)
    x16_side_rc(side, t, s * dim + d, v);
  else if (side.cols == dim)
    x16_side_rc(side, t * hc + s, d, v);
  else
    x16_side(side, ((uint64_t) t * hc + s) * dim + d, v);
}

// the norms' loops: a thread's values dim / kThreads apart, their loads issued together (the buffers apart:
// __restrict__) - a decode step's block waits on DRAM once, not once a value. dims up to kNormCache * kThreads keep
// their values in scalarized registers across block_sum (zero scratch, h read once)
constexpr uint32_t kNormCache = 10;

// a block a (stream, token): optional combine_kernel's update, then hc_norm's sum of squares by block_sum's tree
template <bool COMBINE>
__global__ __launch_bounds__(kThreads) void hc_norm_base_kernel(float* __restrict__ h, const float* __restrict__ out,
                                                                const float* __restrict__ inject, uint32_t n_tok,
                                                                uint32_t hc, uint32_t dim, float inject_scale,
                                                                const float* __restrict__ w, float eps,
                                                                float* __restrict__ xn, Q4xX16 side) {
  __shared__ float lds[kThreads];
  const uint32_t s = blockIdx.x;
  const float* ws = w + (uint64_t) s * dim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float* x = h + ((uint64_t) t * hc + s) * dim;
    const float* o = COMBINE ? out + (uint64_t) t * dim : nullptr;
    float* y = xn + ((uint64_t) t * hc + s) * dim;
    const float g = COMBINE ? 2.0f * sigmoid(inject[(uint64_t) t * hc + s] * inject_scale) : 0.0f;
    float ss = 0;
    if (dim <= kNormCache * kThreads) {
      float xv[kNormCache];
#pragma unroll
      for (uint32_t i = 0; i < kNormCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          float u = x[d];
          if constexpr (COMBINE) {
            u += g * o[d];
            x[d] = u;
          }
          xv[i] = u;
          ss += u * u;
        }
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
#pragma unroll
      for (uint32_t i = 0; i < kNormCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float v = xv[i] * r * ws[d];
          y[d] = v;
          hc_side_put(side, t, s, d, hc, dim, v);
        }
      }
      continue;
    }
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      if constexpr (COMBINE) x[d] += g * o[d];
      ss += x[d] * x[d];
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float v = x[d] * r * ws[d];
      y[d] = v;
      hc_side_put(side, t, s, d, hc, dim, v);
    }
  }
}

// a block a token: its hc streams in turn, each combine_norm_kernel's update (COMBINE) or hc_norm_kernel's alone, its
// norm and its f16 - their expressions, their trees, so their bits - its normed values kept in LDS; then the inject
// (a WT hc x hc dim matrix: inj[t][q] = row q . the token's normed hc dim values) wave q's row q: lane l its 8-value
// chunks l, l + 32, ... of the token's row in order, 8 fmaf a chunk, the stream's chunks as each stream is done, then
// the tree - mv's sums (mv.h: any tile), so mv_strided's bits - without reading xn back (hc dim F32 a token)
template <bool COMBINE, quant::Type WT>
__global__ __launch_bounds__(kThreads) void hc_norm_inject_kernel(float* __restrict__ h, const float* __restrict__ out,
                                      const float* inject, uint32_t hc, uint32_t dim, float inject_scale,
                                      const float* __restrict__ w, float eps, float* __restrict__ xn, Q4xX16 side,
                                      const uint8_t* __restrict__ winj, float* inj) {  // inject, inj: one buffer
  extern __shared__ float ys[];  // a stream's normed values
  __shared__ float lds[kThreads];
  constexpr uint32_t kLanes = 32, kChunk = quant::kChunk;
  const uint32_t t = blockIdx.x, wave = threadIdx.x / kLanes, lane = threadIdx.x % kLanes, cpd = dim / kChunk;
  const uint32_t hd = hc * dim;
  const uint8_t* wr = wave < hc ? quant::row_base<WT>(winj, wave, hd) : nullptr;
  float acc = 0;  // wave q < hc: row q's lane partial
  for (uint32_t s = 0; s < hc; s++) {
    float* x = h + ((uint64_t) t * hc + s) * dim;
    const float* ws = w + (uint64_t) s * dim;
    float* y = xn + ((uint64_t) t * hc + s) * dim;
    float ss = 0;
    if (dim <= kNormCache * kThreads) {
      float xv[kNormCache];
      if constexpr (COMBINE) {
        const float g = 2.0f * sigmoid(inject[(uint64_t) t * hc + s] * inject_scale);
        const float* o = out + (uint64_t) t * dim;
#pragma unroll
        for (uint32_t i = 0; i < kNormCache; i++) {
          const uint32_t d = threadIdx.x + i * kThreads;
          if (d < dim) {
            const float u = x[d] + g * o[d];
            x[d] = u;
            xv[i] = u;
            ss += u * u;
          }
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kNormCache; i++) {
          const uint32_t d = threadIdx.x + i * kThreads;
          if (d < dim) {
            const float u = x[d];
            xv[i] = u;
            ss += u * u;
          }
        }
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
#pragma unroll
      for (uint32_t i = 0; i < kNormCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float v = xv[i] * r * ws[d];
          y[d] = v;
          ys[d] = v;
          hc_side_put(side, t, s, d, hc, dim, v);
        }
      }
    } else {
      if constexpr (COMBINE) {
        const float g = 2.0f * sigmoid(inject[(uint64_t) t * hc + s] * inject_scale);
        const float* o = out + (uint64_t) t * dim;
        for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
          x[d] += g * o[d];
          ss += x[d] * x[d];
        }
      } else {
        for (uint32_t d = threadIdx.x; d < dim; d += kThreads) ss += x[d] * x[d];
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
      for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
        const float v = x[d] * r * ws[d];
        y[d] = v;
        ys[d] = v;
        hc_side_put(side, t, s, d, hc, dim, v);
      }
    }
    __syncthreads();  // the stream's values in LDS
    if (wave < hc) {
      const uint32_t c0 = s * cpd, first = c0 + (lane + kLanes - c0 % kLanes) % kLanes;  // this lane's first in it
      for (uint32_t c = first; c < c0 + cpd; c += kLanes) {
        int k;
        float vv[kChunk];
        quant::decode<WT>(quant::chunk_at<WT>(wr, wave, c, &k), k, vv);
        const float* a = ys + (c - c0) * kChunk;
        acc = fmaf(vv[0], a[0], acc), acc = fmaf(vv[1], a[1], acc), acc = fmaf(vv[2], a[2], acc);
        acc = fmaf(vv[3], a[3], acc), acc = fmaf(vv[4], a[4], acc), acc = fmaf(vv[5], a[5], acc);
        acc = fmaf(vv[6], a[6], acc), acc = fmaf(vv[7], a[7], acc);
      }
    }
    __syncthreads();  // LDS free for the next stream; every thread past this stream's inject read
  }
  if (wave >= hc) return;
  for (uint32_t o = kLanes / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, kLanes);
  if (lane == 0) inj[(uint64_t) t * hc + wave] = acc;
}

// 2-token packed prompt hc_norm_inject for hc <= 4, dim <= 2560, dim % 16 == 0:
// 1) Coalesces x16 side writes from 2-byte strided scatters (partial-line RMW) into exact 64-byte full-line bursts
//    (4 consecutive lanes x 16B uint4 covering both tokens' 16-col fragment rows at side.row0 + t0/t1).
// 2) Activates all 2 * hc = 8 waves during the inject matvec (0 idle waves, shared L1 weight reads).
// Exact same block_sum<kThreads> tree and per-lane chunk FMA order -> 100% 0-ULP identical to hc_norm_inject_kernel.
template <bool COMBINE, quant::Type WT>
__global__ __launch_bounds__(kThreads) void hc_norm_inject2_kernel(
    float* __restrict__ h, const float* __restrict__ out, const float* inject, uint32_t n_tok, uint32_t hc,
    uint32_t dim, float inject_scale, const float* __restrict__ w, float eps, float* __restrict__ xn, Q4xX16 side,
    const uint8_t* __restrict__ winj, float* inj) {
  extern __shared__ float ys[];  // [2][dim]: both tokens' normed values for stream s
  __shared__ float lds[kThreads];
  constexpr uint32_t kLanes = 32, kChunk = quant::kChunk;
  const uint32_t t0 = blockIdx.x * 2u, t1 = t0 + 1u;
  const bool has1 = t1 < n_tok;
  const uint32_t wave = threadIdx.x / kLanes, lane = threadIdx.x % kLanes, cpd = dim / kChunk;
  const uint32_t hd = hc * dim;
  const uint32_t tok_i = wave / hc, row_q = wave % hc;
  const bool inj_live = tok_i < (has1 ? 2u : 1u) && wave < 2u * hc;
  const uint8_t* wr = inj_live ? quant::row_base<WT>(winj, row_q, hd) : nullptr;
  float acc = 0.0f;
  bool over = false;
  _Float16* x16_dst = (_Float16*) side.x16;
  const uint32_t n_tiles = dim >> 4;  // 16-col tiles per stream
  // Preload out[t0] and out[t1] once across all hc streams (read once, not once a stream).
  float o_buf[2][COMBINE ? kNormCache : 1];
  if constexpr (COMBINE) {
    const float* o0 = out + (uint64_t) t0 * dim;
    const float* o1 = has1 ? out + (uint64_t) t1 * dim : nullptr;
#pragma unroll
    for (uint32_t i = 0; i < kNormCache; i++) {
      const uint32_t d = threadIdx.x + i * kThreads;
      if (d < dim) {
        o_buf[0][i] = o0[d];
        if (has1) o_buf[1][i] = o1[d];
      }
    }
  }
  for (uint32_t s = 0; s < hc; s++) {
    const float* ws = w + (uint64_t) s * dim;
    // Token 0 (and Token 1 if present): sequential per-token pass avoids 32 KB L1 set aliasing between t0 and t1.
#pragma unroll
    for (uint32_t ti = 0; ti < 2u; ti++) {
      if (ti && !has1) break;
      const uint32_t t = t0 + ti;
      float* x = h + ((uint64_t) t * hc + s) * dim;
      float* y = xn + ((uint64_t) t * hc + s) * dim;
      float* yst = ys + (uint64_t) ti * dim;
      float xv[kNormCache];
      float ss = 0.0f;
      if constexpr (COMBINE) {
        const float g = 2.0f * sigmoid(inject[(uint64_t) t * hc + s] * inject_scale);
#pragma unroll
        for (uint32_t i = 0; i < kNormCache; i++) {
          const uint32_t d = threadIdx.x + i * kThreads;
          if (d < dim) {
            const float u = x[d] + g * o_buf[ti][i];
            x[d] = u;
            xv[i] = u;
            ss += u * u;
          }
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kNormCache; i++) {
          const uint32_t d = threadIdx.x + i * kThreads;
          if (d < dim) {
            const float u = x[d];
            xv[i] = u;
            ss += u * u;
          }
        }
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
#pragma unroll
      for (uint32_t i = 0; i < kNormCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float v = xv[i] * r * ws[d];
#if defined(__HIP__)
          if (n_tok > 512u)
            __builtin_nontemporal_store(v, y + d);
          else
            y[d] = v;
#else
          y[d] = v;
#endif
          yst[d] = v;
        }
      }
    }
    __syncthreads();  // ys[0..1][0..dim-1] visible to all threads
    // 1) Coalesced 64-byte full-line x16 side writes (4 adjacent lanes = 2 tokens x 16 cols = 64 contiguous bytes)
    if (x16_dst) {
      const uint32_t sub_t = (threadIdx.x >> 1) & 1u, half8 = (threadIdx.x & 1u) * 8u;
      const uint32_t tile_step = kThreads >> 2;  // 64 tiles per pass (1024 cols)
      for (uint32_t tile = threadIdx.x >> 2; tile < n_tiles; tile += tile_step) {
        if (!sub_t || has1) {
          const float4* sp = (const float4*) (ys + (uint64_t) sub_t * dim + tile * 16u + half8);
          const float4 a = sp[0], b = sp[1];
          const float vals[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          __attribute__((aligned(16))) _Float16 hv[8];
#pragma unroll
          for (int q = 0; q < 8; q++) {
            float fj = vals[q];
            over |= !(fabsf(fj) <= mm::kF16Max);
            osmos_keep(fj);
            hv[q] = (_Float16) fj;
          }
          *(uint4*) (x16_dst + mm::x16_at(side.row0 + t0 + sub_t, s * dim + tile * 16u + half8, side.cols)) =
              *(const uint4*) hv;
        }
      }
    }
    // 2) All 2*hc waves run the inject matvec in parallel over ys[tok_i]
    if (inj_live) {
      const float* yst = ys + (uint64_t) tok_i * dim;
      const uint32_t c0 = s * cpd, first = c0 + (lane + kLanes - c0 % kLanes) % kLanes;
      for (uint32_t c = first; c < c0 + cpd; c += kLanes) {
        int k;
        float vv[kChunk];
        quant::decode<WT>(quant::chunk_at<WT>(wr, row_q, c, &k), k, vv);
        const float4* ap = (const float4*) (yst + (c - c0) * kChunk);
        const float4 a0 = ap[0], a1 = ap[1];
        acc = fmaf(vv[0], a0.x, acc), acc = fmaf(vv[1], a0.y, acc), acc = fmaf(vv[2], a0.z, acc);
        acc = fmaf(vv[3], a0.w, acc), acc = fmaf(vv[4], a1.x, acc), acc = fmaf(vv[5], a1.y, acc);
        acc = fmaf(vv[6], a1.z, acc), acc = fmaf(vv[7], a1.w, acc);
      }
    }
    __syncthreads();  // LDS free for the next stream
  }
  if (over) atomicOr(side.overflow, 1);
  if (!inj_live) return;
  for (uint32_t o = kLanes / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, kLanes);
  if (lane == 0) inj[(uint64_t) (t0 + tok_i) * hc + row_q] = acc;
}

__global__ __launch_bounds__(kThreads) void scale_silu_kernel(float* __restrict__ x, uint64_t n, float scale,
                                                              Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) {
    const float v = silu(x[i] * scale);
    x[i] = v;
    x16_side(side, i, v);
  }
}

__global__ __launch_bounds__(kThreads) void scale_silu_2d_kernel(float* __restrict__ x, uint32_t rows, uint32_t cols,
                                                                 float scale, Q4xX16 side) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= cols) return;
  for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const uint64_t i = (uint64_t) r * cols + c;
    const float v = silu(x[i] * scale);
    x[i] = v;
    x16_side_rc(side, r, c, v);
  }
}

__global__ __launch_bounds__(kThreads) void gated_mean_kernel(const float* __restrict__ xn,
                                                              const float* __restrict__ gate, uint32_t n_tok,
                                                              uint32_t hc, uint32_t dim, float* __restrict__ out,
                                                              Q4xX16 side) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  const bool direct = side.cols == dim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float sum = 0;
    for (uint32_t s = 0; s < hc; s++) {
      const uint64_t at = ((uint64_t) t * hc + s) * dim + d;
      sum += xn[at] * sigmoid(gate[at]);
    }
    const float v = sum / (float) hc;
    const uint64_t i = (uint64_t) t * dim + d;
    out[i] = v;
    if (direct)
      x16_side_rc(side, t, d, v);
    else
      x16_side(side, i, v);
  }
}

__global__ __launch_bounds__(kThreads) void combine_kernel(float* __restrict__ h, const float* __restrict__ out,
                                                           const float* __restrict__ inject, uint32_t n_tok,
                                                           uint32_t hc, uint32_t dim, float inject_scale) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const float od = out[(uint64_t) t * dim + d];
    for (uint32_t s = 0; s < hc; s++) {
      const uint64_t ts = (uint64_t) t * hc + s;
      h[ts * dim + d] += 2.0f * sigmoid(inject[ts] * inject_scale) * od;
    }
  }
}

bool shape(uint32_t n_tok, uint32_t hc, uint32_t dim) { return n_tok && hc && hc <= kMaxHc && dim; }

__global__ __launch_bounds__(kThreads) void tap_kernel(const float* __restrict__ h, uint32_t n_tok, uint32_t hc,
                                                       uint32_t dim, float* __restrict__ taps, uint32_t stride) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  const float inv = 1.0f / (float) hc;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float s = 0.0f;
    for (uint32_t q = 0; q < hc; q++) s += h[((uint64_t) t * hc + q) * dim + d];
    taps[(uint64_t) t * stride + d] = s * inv;
  }
}

}  // namespace

extern "C" bool q4x_tap(const float* h, uint32_t n_tok, uint32_t hc, uint32_t dim, float* taps, uint32_t stride,
                        void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !taps || stride < dim) return false;
  tap_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(h, n_tok, hc, dim, taps, stride);
  return ok();
}

extern "C" bool q4x_hc_norm(const float* h, const float* w, uint32_t n_tok, uint32_t hc, uint32_t dim, float eps,
                            float* xn, const Q4xX16* side, void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !w || !xn || !launches::eps_ok(eps) || !side_ok(side)) return false;
  hc_norm_base_kernel<false><<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      const_cast<float*>(h), nullptr, nullptr, n_tok, hc, dim, 0.0f, w, eps, xn, side_of(side));
  return ok();
}

extern "C" bool q4x_scale_silu(float* x, uint64_t n, float scale, const Q4xX16* side, void* stream) {
  if (!x || !n || !side_ok(side)) return false;
  if (side && side->x16 && n % side->cols == 0 && n / side->cols <= UINT32_MAX) {
    const uint32_t rows = (uint32_t) (n / side->cols);
    scale_silu_2d_kernel<<<dim3(grid(side->cols), launches::grid_y(rows)), kThreads, 0, st(stream)>>>(
        x, rows, side->cols, scale, side_of(side));
    return ok();
  }
  if (!launches::grid_ok(n)) return false;
  scale_silu_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, scale, side_of(side));
  return ok();
}

extern "C" bool q4x_hc_gated_mean(const float* xn, const float* gate, uint32_t n_tok, uint32_t hc, uint32_t dim,
                                  float* out, const Q4xX16* side, void* stream) {
  if (!shape(n_tok, hc, dim) || !xn || !gate || !out || !side_ok(side)) return false;
  gated_mean_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(xn, gate, n_tok, hc, dim,
                                                                                           out, side_of(side));
  return ok();
}

extern "C" bool q4x_hc_combine_norm(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                    uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                    const Q4xX16* side, void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !out || !inject || !w || !xn || !launches::eps_ok(eps) || !side_ok(side))
    return false;
  hc_norm_base_kernel<true><<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side_of(side));
  return ok();
}

template <quant::Type WT>
static bool hc_norm_inject_launch(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                  uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                  const Q4xX16* side, const void* winj, float* inj, bool combine, void* stream) {
  const bool side_fast = !side || !side->x16 ||
                         (side->cols == hc * dim && (side->row0 & 1u) == 0u && ((uintptr_t) side->x16 & 15u) == 0u);
  if (n_tok >= 2u && hc <= kThreads / 64u && dim <= kNormCache * kThreads && (dim & 15u) == 0u && side_fast) {
    const size_t lds2 = (size_t) 2 * dim * 4;
    const uint32_t nb = (n_tok + 1u) / 2u;
    if (combine)
      hc_norm_inject2_kernel<true, WT><<<nb, kThreads, lds2, st(stream)>>>(
          h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side_of(side), (const uint8_t*) winj, inj);
    else
      hc_norm_inject2_kernel<false, WT><<<nb, kThreads, lds2, st(stream)>>>(
          h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side_of(side), (const uint8_t*) winj, inj);
    return ok();
  }
  const size_t lds = (size_t) dim * 4;
  if (combine)
    hc_norm_inject_kernel<true, WT><<<n_tok, kThreads, lds, st(stream)>>>(h, out, inject, hc, dim, inject_scale, w, eps,
                                                                          xn, side_of(side), (const uint8_t*) winj, inj);
  else
    hc_norm_inject_kernel<false, WT><<<n_tok, kThreads, lds, st(stream)>>>(
        h, out, inject, hc, dim, inject_scale, w, eps, xn, side_of(side), (const uint8_t*) winj, inj);
  return ok();
}

extern "C" bool q4x_hc_norm_inject_t(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                     uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                     const Q4xX16* side, uint32_t winj_type, const void* winj, float* inj, bool combine,
                                     void* stream) {
  constexpr uint32_t kChunk = quant::kChunk, kWaves = kThreads / 32, kMaxLds = 48 * 1024;
  if (!shape(n_tok, hc, dim) || hc > kWaves || dim % kChunk || dim > kMaxLds / 4 || !h || !w || !xn || !winj || !inj ||
      !launches::eps_ok(eps) || !side_ok(side) || (combine && (!out || !inject)))
    return false;
  if (winj_type == quant::kF32)
    return hc_norm_inject_launch<quant::kF32>(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, winj, inj,
                                              combine, stream);
  if (winj_type == quant::kBF16)
    return hc_norm_inject_launch<quant::kBF16>(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, winj,
                                               inj, combine, stream);
  if (winj_type == quant::kQ8_0 && dim % quant::Block<quant::kQ8_0>::values == 0)
    return hc_norm_inject_launch<quant::kQ8_0>(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, winj,
                                               inj, combine, stream);
  return false;
}

extern "C" bool q4x_hc_norm_inject(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                   uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                   const Q4xX16* side, const float* winj, float* inj, bool combine, void* stream) {
  return q4x_hc_norm_inject_t(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, quant::kF32, winj, inj,
                              combine, stream);
}

extern "C" bool q4x_hc_combine(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                               uint32_t dim, float inject_scale, void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !out || !inject) return false;
  combine_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(h, out, inject, n_tok, hc, dim,
                                                                                        inject_scale);
  return ok();
}
