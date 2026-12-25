// Mistral 5: what a block does of the wide residual's write + read + norm and of the experts' gather + norm, one
// definition for the kernels that launch them alone (m5_ops.hip) and beside the experts (m5_experts.hip)
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "port.h"
#include "x16side.h"

namespace m5norm {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxStreams = 8;

// token t's row of the streams by one block: written with u (+ extra_u) if DoWrite, mixed by the read weights r1 (and r2),
// normed. lds: 256 floats (512 with r2), ws, rhos, a1, a2 kMaxStreams each
template <bool DoWrite, uint32_t RegVecs, uint32_t FixedS, bool HasR2>
__device__ inline __attribute__((always_inline)) void wide_norm_f4(
    float* R, const float* u, const float* extra_u, const float* wl, const float* rl, float max_forget, const float* r1,
    const float* g1, const float* r2, const float* g2, float eps, uint32_t S_arg, uint32_t D, float* out1, Q4xX16 side1,
    float* out2, Q4xX16 side2, uint32_t t,
    float* lds, float* ws, float* rhos, float* a1, float* a2) {
  const uint32_t S = FixedS ? FixedS : S_arg;
  const uint32_t tid = threadIdx.x, D4 = D >> 2;
  if (tid < S) {
    if constexpr (DoWrite) {
      ws[tid] = 2.0f * sigmoid(wl[tid]);
      rhos[tid] = 1.0f - max_forget * sigmoid(-rl[tid]);
    }
    a1[tid] = sigmoid(r1[tid]);
    if constexpr (HasR2) a2[tid] = sigmoid(r2[tid]);
  }
  __syncthreads();

  float4* Rt = (float4*) (R + (uint64_t) t * S * D);
  const float4* uv = DoWrite ? (const float4*) (u + (uint64_t) t * D) : nullptr;
  const float4* ev = (DoWrite && extra_u) ? (const float4*) (extra_u + (uint64_t) t * D) : nullptr;
  const float4* g1v = (const float4*) g1;
  const float4* g2v = (const float4*) g2;
  float4* o1v = (float4*) (out1 ? out1 + (uint64_t) t * D : nullptr);
  float4* o2v = (float4*) (out2 ? out2 + (uint64_t) t * D : nullptr);
  const bool cached = D4 <= RegVecs * kThreads;
  float ss1 = 0.0f, ss2 = 0.0f;
  if (cached) {
    float4 reg1[RegVecs];
    float4 reg2[HasR2 ? RegVecs : 1];
    float4 g1r[(osmos_cuda && DoWrite) ? RegVecs : 1];
    float4 g2r[(osmos_cuda && DoWrite && HasR2) ? RegVecs : 1];
#pragma unroll
    for (uint32_t j = 0; j < RegVecs; j++) {
      const uint32_t d4 = tid + j * kThreads;
      if (d4 < D4) {
        if constexpr (osmos_cuda && DoWrite) {
          g1r[j] = __ldg(g1v + d4);
          if constexpr (HasR2) g2r[j] = __ldg(g2v + d4);
        }
        float4 upd = {};
        if constexpr (DoWrite) {
          upd = uv[d4];
          if (ev) {
            const float4 e = ev[d4];
            upd.x += e.x, upd.y += e.y, upd.z += e.z, upd.w += e.w;
          }
        }
        float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t s = 0; s < (FixedS ? FixedS : kMaxStreams); s++) {
          if (!FixedS && s >= S) break;
          const uint64_t off = (uint64_t) s * D4 + d4;
          float4 v = Rt[off];
          const float c1 = a1[s];
          if constexpr (DoWrite) {
            const float w = ws[s], rh = rhos[s];
            v = make_float4(fmaf(upd.x, w, v.x * rh), fmaf(upd.y, w, v.y * rh), fmaf(upd.z, w, v.z * rh),
                            fmaf(upd.w, w, v.w * rh));
            Rt[off] = v;
          }
          m1.x = fmaf(c1, v.x, m1.x), m1.y = fmaf(c1, v.y, m1.y);
          m1.z = fmaf(c1, v.z, m1.z), m1.w = fmaf(c1, v.w, m1.w);
          if constexpr (HasR2) {
            const float c2 = a2[s];
            m2.x = fmaf(c2, v.x, m2.x), m2.y = fmaf(c2, v.y, m2.y);
            m2.z = fmaf(c2, v.z, m2.z), m2.w = fmaf(c2, v.w, m2.w);
          }
        }
        reg1[j] = m1;
        ss1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, ss1))));
        if constexpr (HasR2) {
          reg2[j] = m2;
          ss2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, ss2))));
        }
      }
    }
    float inv1, inv2 = 0.0f;
    if constexpr (HasR2) {
      // Fused 2-channel block_sum<256> (exact same binary reduction tree, 2 __syncthreads() instead of 4, 0-ULP)
      lds[tid] = ss1;
      lds[kThreads + tid] = ss2;
      __syncthreads();
      if (tid < 32u) {
        float u1 = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
                   ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
        float u2 = ((lds[kThreads + tid] + lds[kThreads + tid + 128u]) +
                    (lds[kThreads + tid + 64u] + lds[kThreads + tid + 192u])) +
                   ((lds[kThreads + tid + 32u] + lds[kThreads + tid + 160u]) +
                    (lds[kThreads + tid + 96u] + lds[kThreads + tid + 224u]));
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          u1 += __shfl_down(u1, s, 32);
          u2 += __shfl_down(u2, s, 32);
        }
        if (tid == 0u) lds[0] = u1, lds[1] = u2;
      }
      __syncthreads();
      inv1 = rsqrtf(lds[0] / (float) D + eps);
      inv2 = rsqrtf(lds[1] / (float) D + eps);
    } else {
      inv1 = rsqrtf(block_sum<kThreads>(ss1, lds) / (float) D + eps);
    }
#pragma unroll
    for (uint32_t j = 0; j < RegVecs; j++) {
      const uint32_t d4 = tid + j * kThreads;
      if (d4 < D4) {
        const float4 m1 = reg1[j];
        const float4 gg1 = (osmos_cuda && DoWrite) ? g1r[j] : g1v[d4];
        const float4 y1 =
            make_float4(m1.x * inv1 * gg1.x, m1.y * inv1 * gg1.y, m1.z * inv1 * gg1.z, m1.w * inv1 * gg1.w);
        if (o1v) o1v[d4] = y1;
        if (side1.x16) mm::x16_put4((_Float16*) side1.x16, side1.row0 + t, d4 * 4u, side1.cols, y1, side1.overflow);
        if constexpr (HasR2) {
          const float4 m2 = reg2[j];
          const float4 gg2 = (osmos_cuda && DoWrite) ? g2r[j] : g2v[d4];
          const float4 y2 =
              make_float4(m2.x * inv2 * gg2.x, m2.y * inv2 * gg2.y, m2.z * inv2 * gg2.z, m2.w * inv2 * gg2.w);
          if (o2v) o2v[d4] = y2;
          if (side2.x16) mm::x16_put4((_Float16*) side2.x16, side2.row0 + t, d4 * 4u, side2.cols, y2, side2.overflow);
        }
      }
    }
    return;
  }
  for (uint32_t d4 = tid; d4 < D4; d4 += kThreads) {
    float4 upd = {};
    if constexpr (DoWrite) {
      upd = uv[d4];
      if (ev) {
        const float4 e = ev[d4];
        upd.x += e.x, upd.y += e.y, upd.z += e.z, upd.w += e.w;
      }
    }
    float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < S; s++) {
      const uint64_t off = (uint64_t) s * D4 + d4;
      float4 v = Rt[off];
      const float c1 = a1[s];
      if constexpr (DoWrite) {
        const float w = ws[s], rh = rhos[s];
        v = make_float4(fmaf(upd.x, w, v.x * rh), fmaf(upd.y, w, v.y * rh), fmaf(upd.z, w, v.z * rh),
                        fmaf(upd.w, w, v.w * rh));
        Rt[off] = v;
      }
      m1.x = fmaf(c1, v.x, m1.x), m1.y = fmaf(c1, v.y, m1.y);
      m1.z = fmaf(c1, v.z, m1.z), m1.w = fmaf(c1, v.w, m1.w);
      if constexpr (HasR2) {
        const float c2 = a2[s];
        m2.x = fmaf(c2, v.x, m2.x), m2.y = fmaf(c2, v.y, m2.y);
        m2.z = fmaf(c2, v.z, m2.z), m2.w = fmaf(c2, v.w, m2.w);
      }
    }
    ss1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, ss1))));
    if constexpr (HasR2) ss2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, ss2))));
  }
  const float inv1 = rsqrtf(block_sum<kThreads>(ss1, lds) / (float) D + eps);
  const float inv2 = HasR2 ? rsqrtf(block_sum<kThreads>(ss2, lds) / (float) D + eps) : 0.0f;
  for (uint32_t d4 = tid; d4 < D4; d4 += kThreads) {
    float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < S; s++) {
      const float4 v = Rt[(uint64_t) s * D4 + d4];
      const float c1 = a1[s];
      m1.x = fmaf(c1, v.x, m1.x), m1.y = fmaf(c1, v.y, m1.y);
      m1.z = fmaf(c1, v.z, m1.z), m1.w = fmaf(c1, v.w, m1.w);
      if constexpr (HasR2) {
        const float c2 = a2[s];
        m2.x = fmaf(c2, v.x, m2.x), m2.y = fmaf(c2, v.y, m2.y);
        m2.z = fmaf(c2, v.z, m2.z), m2.w = fmaf(c2, v.w, m2.w);
      }
    }
    const float4 gg1 = g1v[d4];
    const float4 y1 = make_float4(m1.x * inv1 * gg1.x, m1.y * inv1 * gg1.y, m1.z * inv1 * gg1.z, m1.w * inv1 * gg1.w);
    if (o1v) o1v[d4] = y1;
    if (side1.x16) mm::x16_put4((_Float16*) side1.x16, side1.row0 + t, d4 * 4u, side1.cols, y1, side1.overflow);
    if constexpr (HasR2) {
      const float4 gg2 = g2v[d4];
      const float4 y2 = make_float4(m2.x * inv2 * gg2.x, m2.y * inv2 * gg2.y, m2.z * inv2 * gg2.z, m2.w * inv2 * gg2.w);
      if (o2v) o2v[d4] = y2;
      if (side2.x16) mm::x16_put4((_Float16*) side2.x16, side2.row0 + t, d4 * 4u, side2.cols, y2, side2.overflow);
    }
  }
}

// token t's K expert rows (sidx) summed in order, normed by one block. lds: 256 floats, sh_idx 64
template <uint32_t RegVecs>
__device__ inline __attribute__((always_inline)) void gather_sum_rms_f4(
    const float* __restrict__ src, const int32_t* __restrict__ sidx, uint32_t K, uint32_t dim, const float* __restrict__ gamma,
    float eps, float* __restrict__ out, Q4xX16 side, uint32_t t, float* lds, int32_t* sh_idx) {
  const uint32_t tid = threadIdx.x, D4 = dim >> 2;
  if (tid < K) sh_idx[tid] = sidx[(uint64_t) t * K + tid];
  __syncthreads();

  const float4* src4 = (const float4*) src;
  const float4* gv = (const float4*) gamma;
  float4* ov = out ? (float4*) (out + (uint64_t) t * dim) : nullptr;
  float4 acc[RegVecs];
  float ss = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < RegVecs; j++) {
    const uint32_t d4 = tid + j * kThreads;
    if (d4 < D4) {
      float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (uint32_t k = 0; k < K; k++) {
        const float4 v = src4[(uint64_t) (uint32_t) sh_idx[k] * D4 + d4];
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
      }
      acc[j] = s;
      ss = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, ss))));
    }
  }
  const float inv = rsqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
#pragma unroll
  for (uint32_t j = 0; j < RegVecs; j++) {
    const uint32_t d4 = tid + j * kThreads;
    if (d4 < D4) {
      const float4 gg = gv[d4];
      const float4 y = make_float4(acc[j].x * inv * gg.x, acc[j].y * inv * gg.y, acc[j].z * inv * gg.z,
                                   acc[j].w * inv * gg.w);
      if (ov) ov[d4] = y;
      if (side.x16) mm::x16_put4((_Float16*) side.x16, side.row0 + t, d4 * 4u, side.cols, y, side.overflow);
    }
  }
}

}  // namespace m5norm
