// the decode's matrix-vector products (mv.hip; include/osmos/gpu/mv.h): a wave R rows, a lane its 8-value chunks
// lane, lane + 32, lane + 64, ... of each, in that order, U of them loaded before any is summed. a row's sum is the
// same sequence of fmaf whatever R, U and NT - they only change what is in flight - so its bits are too.
#pragma once
#include <cmath>
#include "m5_act.h"
#include "quant.h"

namespace mv {

constexpr int kWave = 32;
constexpr int kWavesPerBlock = 8;
constexpr int kJointMax = 6;

struct PlainOut {
  float* __restrict__ y;
  uint32_t ys;
  struct Row {
    float* p;
    uint32_t ys;
    __device__ inline void put(uint32_t t, float v) const { p[(uint64_t) t * ys] = v; }
  };
  __device__ inline Row at(uint32_t row) const { return {y + row, ys}; }
};

struct Crelu2Out {
  float* __restrict__ y;
  uint32_t ys;
  float clamp_scale;
  float inv_clamp;
  struct Row {
    float* p;
    uint32_t ys;
    float clamp_scale;
    float inv_clamp;
    __device__ inline void put(uint32_t t, float v) const {
      p[(uint64_t) t * ys] = m5act::clamped_relu2(v, clamp_scale, inv_clamp);
    }
  };
  __device__ inline Row at(uint32_t row) const { return {y + row, ys, clamp_scale, inv_clamp}; }
};

struct JointOut {
  float* y[kJointMax];
  uint32_t off[kJointMax];
  uint32_t end[kJointMax];
  uint32_t ys[kJointMax];
  uint32_t n;
  struct Row {
    float* p;
    uint32_t ys;
    __device__ inline void put(uint32_t t, float v) const { p[(uint64_t) t * ys] = v; }
  };
  __device__ inline Row at(uint32_t row) const {
    float* p = y[0];
    uint32_t s = ys[0];
#pragma unroll
    for (uint32_t i = 0; i < (uint32_t) kJointMax; i++)
      if (i < n && row >= off[i] && row < end[i]) p = y[i] + (row - off[i]), s = ys[i];
    return {p, s};
  }
};

#if defined(__CUDACC__)
template <quant::Type T>
constexpr bool kCudaCompactSubQ4 =
    T == quant::kIQ1_M || T == quant::kIQ1_S || T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ2_S ||
    T == quant::kQ2_0 || T == quant::kQ2_K || T == quant::kIQ3_XXS || T == quant::kIQ3_S || T == quant::kQ3_K ||
    T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kMXFP4;

template <quant::Type T>
constexpr bool kCudaCodebook =
    T == quant::kIQ1_M || T == quant::kIQ1_S || T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ2_S ||
    T == quant::kIQ3_XXS || T == quant::kIQ3_S;

template <quant::Type T>
constexpr bool kCudaSmemCodebook =
    T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ2_S || T == quant::kIQ3_XXS || T == quant::kIQ3_S;

template <quant::Type T> struct CudaRaw;
template <> struct CudaRaw<quant::kIQ1_M> { uint64_t sc; uint32_t qsqh; };
template <> struct CudaRaw<quant::kIQ1_S> { uint32_t d_h; uint32_t qs; };
template <> struct CudaRaw<quant::kIQ2_XXS> { uint32_t d_q; uint32_t aux; };
template <> struct CudaRaw<quant::kIQ2_XS> { uint32_t d_q; uint32_t sb; };
template <> struct CudaRaw<quant::kIQ2_S> { uint32_t d_qs_qh; uint32_t signs_sb; };
template <> struct CudaRaw<quant::kIQ3_XXS> { uint32_t d_q16; uint32_t aux; };
template <> struct CudaRaw<quant::kIQ3_S> { uint32_t d_w; uint32_t qh_signs_sc; };
template <> struct CudaRaw<quant::kQ2_0> { uint32_t d_q16; };
template <> struct CudaRaw<quant::kQ2_K> { uint32_t dd; uint32_t sc; uint32_t q0; uint32_t q1; };
template <> struct CudaRaw<quant::kQ3_K> { uint32_t d_sc; uint32_t q0; uint32_t q1; };
template <> struct CudaRaw<quant::kIQ4_NL> { uint32_t d_bits; uint64_t q; };
template <> struct CudaRaw<quant::kIQ4_XS> { uint64_t hdr; uint64_t q; };
template <> struct CudaRaw<quant::kMXFP4> { uint32_t e; uint64_t q; };

template <quant::Type T> struct CudaStage2 { uint64_t grid; float a; float b; };
template <> struct CudaStage2<quant::kIQ2_XXS> { uint64_t grid; float db; uint32_t signs; };
template <> struct CudaStage2<quant::kIQ2_XS> { uint64_t grid; float db; uint32_t signs; };
template <> struct CudaStage2<quant::kIQ2_S> { uint64_t grid; float db; uint32_t signs; };
template <> struct CudaStage2<quant::kIQ3_XXS> { uint32_t g0; uint32_t g1; float db; uint32_t signs; };
template <> struct CudaStage2<quant::kIQ3_S> { uint32_t g0; uint32_t g1; float db; uint32_t signs; };

template <quant::Type T> struct CudaSmemGrid { uint32_t dummy[1]; };
template <> struct CudaSmemGrid<quant::kIQ2_XXS> { uint64_t g[256]; };
template <> struct CudaSmemGrid<quant::kIQ2_XS> { uint64_t g[512]; };
template <> struct CudaSmemGrid<quant::kIQ2_S> { uint64_t g[1024]; };
template <> struct CudaSmemGrid<quant::kIQ3_XXS> { uint32_t g[256]; };
template <> struct CudaSmemGrid<quant::kIQ3_S> { uint32_t g[512]; };

template <quant::Type T, int WPB>
__device__ __forceinline__ void cuda_init_smem_grid(CudaSmemGrid<T>& sg) {
  constexpr int threads = kWave * WPB;
  if constexpr (T == quant::kIQ2_XXS) {
    for (int i = threadIdx.x; i < 256; i += threads) sg.g[i] = (__ldg(&kIq2xxsGrid[i]) << 1) | 0x8080808080808080ull;
    __syncthreads();
  } else if constexpr (T == quant::kIQ2_XS) {
    for (int i = threadIdx.x; i < 512; i += threads) sg.g[i] = (__ldg(&kIq2xsGrid[i]) << 1) | 0x8080808080808080ull;
    __syncthreads();
  } else if constexpr (T == quant::kIQ2_S) {
    for (int i = threadIdx.x; i < 1024; i += threads) sg.g[i] = (__ldg(&kIq2sGrid[i]) << 1) | 0x8080808080808080ull;
    __syncthreads();
  } else if constexpr (T == quant::kIQ3_XXS) {
    for (int i = threadIdx.x; i < 256; i += threads) sg.g[i] = (__ldg(&kIq3xxsGrid[i]) << 1) | 0x80808080u;
    __syncthreads();
  } else if constexpr (T == quant::kIQ3_S) {
    for (int i = threadIdx.x; i < 512; i += threads) sg.g[i] = (__ldg(&kIq3sGrid[i]) << 3) | 0x80808080u;
    __syncthreads();
  }
}

template <quant::Type T>
__device__ __forceinline__ CudaRaw<T> cuda_load_raw(const uint8_t* b, int k) {
  if constexpr (T == quant::kIQ1_M) {
    const uint64_t sc = __ldg((const uint64_t*) (b + 48));
    const uint32_t qs = __ldg(b + k);
    const uint32_t qh = __ldg(b + 32 + (k >> 1));
    return {sc, qs | (qh << 8)};
  } else if constexpr (T == quant::kIQ1_S) {
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint32_t h = __ldg((const uint16_t*) (b + 34 + 2 * (k >> 2)));
    const uint32_t qs = __ldg(b + 2 + k);
    return {d | (h << 16), qs};
  } else if constexpr (T == quant::kIQ2_XXS) {
    const uint8_t* q = b + 2 + (k >> 2) * 8;
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint32_t qb = __ldg(q + (k & 3));
    const uint32_t aux = (uint32_t) __ldg((const uint16_t*) (q + 4)) | ((uint32_t) __ldg((const uint16_t*) (q + 6)) << 16);
    return {d | (qb << 16), aux};
  } else if constexpr (T == quant::kIQ2_XS) {
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint32_t q = __ldg((const uint16_t*) (b + 2 + 2 * k));
    const uint32_t sb = __ldg(b + 66 + (k >> 2));
    return {d | (q << 16), sb};
  } else if constexpr (T == quant::kIQ2_S) {
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint32_t qs = __ldg(b + 2 + k);
    const uint32_t qh = (__ldg(b + 66 + (k >> 2)) >> (2 * (k & 3))) & 0x03u;
    const uint32_t signs = __ldg(b + 34 + k);
    const uint32_t sc = (__ldg(b + 74 + (k >> 2)) >> (4 * ((k >> 1) & 1))) & 0x0Fu;
    return {d | (qs << 16) | (qh << 24), signs | (sc << 8)};
  } else if constexpr (T == quant::kIQ3_XXS) {
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint32_t q16 = __ldg((const uint16_t*) (b + 2 + 2 * k));
    const uint8_t* ap = b + 66 + (k >> 2) * 4;
    const uint32_t aux = (uint32_t) __ldg((const uint16_t*) ap) | ((uint32_t) __ldg((const uint16_t*) (ap + 2)) << 16);
    return {d | (q16 << 16), aux};
  } else if constexpr (T == quant::kIQ3_S) {
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint32_t w = __ldg((const uint16_t*) (b + quant::kIq3sQs + 2 * k));
    const uint32_t qh = (__ldg(b + quant::kIq3sQh + (k >> 2)) >> (2 * (k & 3))) & 0x03u;
    const uint32_t signs = __ldg(b + quant::kIq3sSigns + k);
    const uint32_t sc = (__ldg(b + quant::kIq3sScales + (k >> 3)) >> (4 * ((k >> 2) & 1))) & 0x0Fu;
    return {d | (w << 16), signs | (qh << 8) | (sc << 12)};
  } else if constexpr (T == quant::kQ2_0) {
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint32_t q16 = __ldg((const uint16_t*) (b + 2 + 2 * k));
    return {d | (q16 << 16)};
  } else if constexpr (T == quant::kQ2_K) {
    const uint32_t dd = __ldg((const uint32_t*) (b + 80));
    const uint32_t sc = __ldg(b + (k >> 1));
    const uint32_t* qp = (const uint32_t*) (b + 16 + 32 * (k >> 4) + (k & 3) * quant::kChunk);
    return {dd, sc, __ldg(qp), __ldg(qp + 1)};
  } else if constexpr (T == quant::kQ3_K) {
    const int n = k >> 4, r = k & 15, j = r >> 2, sub = (r >> 1) & 1, l0 = (r & 1) * quant::kChunk;
    const int g = 8 * n + 2 * j + sub, grp = g >> 2, w = g & 3;
    const uint8_t* sc = b + 96;
    const uint32_t low = (__ldg(sc + ((grp & 1) ? (4 + w) : w)) >> ((grp & 2) ? 4 : 0)) & 0x0Fu;
    const uint32_t sc6 = low | (((__ldg(sc + 8 + w) >> (2 * grp)) & 0x03u) << 4);
    const uint32_t d = __ldg((const uint16_t*) (b + 108));
    // b + 32 + 32*n + 16*sub + l0 and b + 16*sub + l0 share identical (uintptr_t)b & 7 alignment
    const uintptr_t ba = (uintptr_t) b;
    const uint32_t off = (uint32_t) (ba & 7u), sh = off * 8u, rsh = 64u - sh;
    const uint64_t* qsp = (const uint64_t*) ((ba & ~7ull) + (uint32_t) (32 + 32 * n + 16 * sub + l0));
    const uint64_t* hmp = (const uint64_t*) ((ba & ~7ull) + (uint32_t) (16 * sub + l0));
    const uint64_t qs_lo = __ldg(qsp), qs_hi = __ldg(qsp + (off != 0u));
    const uint64_t hm_lo = __ldg(hmp), hm_hi = __ldg(hmp + (off != 0u));
    const uint64_t qs64 = off ? ((qs_lo >> sh) | (qs_hi << rsh)) : qs_lo;
    const uint64_t hm64 = off ? ((hm_lo >> sh) | (hm_hi << rsh)) : hm_lo;
    const int bit = 4 * n + j;
    const uint32_t q0 = ((((uint32_t) qs64 >> (2 * j)) & 0x03030303u) |
                         ((((uint32_t) hm64 >> bit) & 0x01010101u) << 2))
                        << 4;
    const uint32_t q1 = ((((uint32_t) (qs64 >> 32) >> (2 * j)) & 0x03030303u) |
                         ((((uint32_t) (hm64 >> 32) >> bit) & 0x01010101u) << 2))
                        << 4;
    return {d | (sc6 << 16), q0, q1};
  } else if constexpr (T == quant::kIQ4_NL) {
    const uint32_t d = __ldg((const uint16_t*) b);
    const uint64_t q = quant::ldg64_u(b + 2 + (k & 1) * quant::kChunk);
    return {d, q};
  } else if constexpr (T == quant::kIQ4_XS) {
    const int g = k >> 2, j0 = (k & 3) * quant::kChunk;
    const uint64_t hdr = __ldg((const uint64_t*) b);
    const uint64_t q = __ldg((const uint64_t*) (b + 8 + 16 * g + (j0 & 8)));
    return {hdr, q};
  } else {
    const uint32_t e = __ldg(b);
    const uint64_t q = quant::ldg64_u(b + 1 + (k & 1) * quant::kChunk);
    return {e, q};
  }
}

template <quant::Type T, bool UseSmem = false>
__device__ __forceinline__ CudaStage2<T> cuda_stage2(const CudaRaw<T>& r, int k, const CudaSmemGrid<T>* sg = nullptr) {
  if constexpr (T == quant::kIQ1_M) {
    const uint32_t sc_lo = (uint32_t) r.sc, sc_hi = (uint32_t) (r.sc >> 32);
    const uint32_t d_bits = ((sc_lo >> 12) & 0x000Fu) | ((sc_lo >> 24) & 0x00F0u) | ((sc_hi >> 4) & 0x0F00u) |
                            ((sc_hi >> 16) & 0xF000u);
    const uint32_t sw = (k & 16) ? sc_hi : sc_lo;
    const int s = (int) ((sw >> (((k >> 3) & 1) * 16 + 3 * ((k >> 1) & 3))) & 0x07u);
    const float dl = quant::mul(quant::f16(d_bits), (float) (2 * s + 1));
    const uint32_t h = ((r.qsqh >> 8) >> (4 * (k & 1))) & 0x0Fu;
    const float delta = (h & 0x08u) ? -quant::kIq1Delta : quant::kIq1Delta;
    const uint64_t grid = __ldg(&kIq1sGrid[(r.qsqh & 0xFFu) | ((h & 0x07u) << 8)]);
    return {grid, dl, quant::mul(dl, delta - 18.0f)};
  } else if constexpr (T == quant::kIQ1_S) {
    const uint32_t h = r.d_h >> 16;
    const float dl = quant::mul(quant::f16(r.d_h & 0xFFFFu), (float) (2 * ((h >> 12) & 0x07u) + 1));
    const float delta = (h & 0x8000u) ? -quant::kIq1Delta : quant::kIq1Delta;
    const uint64_t grid = __ldg(&kIq1sGrid[r.qs | (((h >> (3 * (k & 3))) & 0x07u) << 8)]);
    return {grid, dl, quant::mul(dl, delta - 18.0f)};
  } else if constexpr (T == quant::kIQ2_XXS) {
    const float db = quant::mul(quant::mul(quant::f16(r.d_q & 0xFFFFu), 0.5f + (float) (r.aux >> 28)), 0.25f);
    const uint32_t signs = quant::cuda_ksigns((r.aux >> (7 * (k & 3))) & 0x7Fu);
    const uint32_t idx = r.d_q >> 16;
    const uint64_t grid = UseSmem ? sg->g[idx] : ((__ldg(&kIq2xxsGrid[idx]) << 1) | 0x8080808080808080ull);
    return {grid, db, signs};
  } else if constexpr (T == quant::kIQ2_XS) {
    const int s = (int) ((r.sb >> (4 * ((k >> 1) & 1))) & 0x0Fu);
    const float db = quant::mul(quant::mul(quant::f16(r.d_q & 0xFFFFu), 0.5f + (float) s), 0.25f);
    const uint32_t q = r.d_q >> 16, idx = q & 511u;
    const uint64_t grid = UseSmem ? sg->g[idx] : ((__ldg(&kIq2xsGrid[idx]) << 1) | 0x8080808080808080ull);
    return {grid, db, quant::cuda_ksigns(q >> 9)};
  } else if constexpr (T == quant::kIQ2_S) {
    const float db = quant::mul(quant::mul(quant::f16(r.d_qs_qh & 0xFFFFu), 0.5f + (float) (r.signs_sb >> 8)), 0.25f);
    const uint32_t idx = (r.d_qs_qh >> 16) & 0x3FFu;
    const uint64_t grid = UseSmem ? sg->g[idx] : ((__ldg(&kIq2sGrid[idx]) << 1) | 0x8080808080808080ull);
    return {grid, db, r.signs_sb & 0xFFu};
  } else if constexpr (T == quant::kIQ3_XXS) {
    const float db = quant::mul(quant::mul(quant::f16(r.d_q16 & 0xFFFFu), 0.5f + (float) (r.aux >> 28)), 0.5f);
    const uint32_t signs = quant::cuda_ksigns((r.aux >> (7 * (k & 3))) & 0x7Fu);
    const uint32_t i0 = (r.d_q16 >> 16) & 0xFFu, i1 = r.d_q16 >> 24;
    const uint32_t g0 = UseSmem ? sg->g[i0] : ((__ldg(&kIq3xxsGrid[i0]) << 1) | 0x80808080u);
    const uint32_t g1 = UseSmem ? sg->g[i1] : ((__ldg(&kIq3xxsGrid[i1]) << 1) | 0x80808080u);
    return {g0, g1, db, signs};
  } else {
    const float db = quant::mul(quant::f16(r.d_w & 0xFFFFu), (float) (2 * (r.qh_signs_sc >> 12) + 1));
    const uint32_t w = r.d_w >> 16, qh = (r.qh_signs_sc >> 8) & 0x03u;
    const uint32_t i0 = (w & 0xFFu) | ((qh & 1u) << 8), i1 = (w >> 8) | ((qh & 2u) << 7);
    const uint32_t g0 = UseSmem ? sg->g[i0] : ((__ldg(&kIq3sGrid[i0]) << 3) | 0x80808080u);
    const uint32_t g1 = UseSmem ? sg->g[i1] : ((__ldg(&kIq3sGrid[i1]) << 3) | 0x80808080u);
    return {g0, g1, db, r.qh_signs_sc & 0xFFu};
  }
}

template <quant::Type T>
__device__ __forceinline__ void cuda_decode_stage2(const CudaStage2<T>& p, float* vv) {
  if constexpr (T == quant::kIQ1_M || T == quant::kIQ1_S) {
    const uint32_t g0 = ((((uint32_t) p.grid << 3) ^ 0x10101010u) & 0x18181818u) | 0x80808080u;
    const uint32_t g1 = ((((uint32_t) (p.grid >> 32) << 3) ^ 0x10101010u) & 0x18181818u) | 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vv[j] = fmaf(p.a, __uint_as_float(__byte_perm(g0, 0x4100u, 0x5044u | ((uint32_t) j << 8))), p.b);
      vv[4 + j] = fmaf(p.a, __uint_as_float(__byte_perm(g1, 0x4100u, 0x5044u | ((uint32_t) j << 8))), p.b);
    }
  } else if constexpr (T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ2_S) {
    const float neg_64db = quant::mul(p.db, -64.0f);
    const uint32_t g0 = (uint32_t) p.grid, g1 = (uint32_t) (p.grid >> 32);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float x0 = fmaf(p.db, __uint_as_float(__byte_perm(g0, 0x4200u, 0x5044u | ((uint32_t) j << 8))), neg_64db);
      vv[j] = __uint_as_float(__float_as_uint(x0) ^ (((p.signs >> j) & 1u) << 31));
      const float x1 = fmaf(p.db, __uint_as_float(__byte_perm(g1, 0x4200u, 0x5044u | ((uint32_t) j << 8))), neg_64db);
      vv[4 + j] = __uint_as_float(__float_as_uint(x1) ^ (((p.signs >> (4 + j)) & 1u) << 31));
    }
  } else if constexpr (T == quant::kIQ3_XXS) {
    const float neg_64db = quant::mul(p.db, -64.0f);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float x0 = fmaf(p.db, __uint_as_float(__byte_perm(p.g0, 0x4200u, 0x5044u | ((uint32_t) j << 8))), neg_64db);
      vv[j] = __uint_as_float(__float_as_uint(x0) ^ (((p.signs >> j) & 1u) << 31));
      const float x1 = fmaf(p.db, __uint_as_float(__byte_perm(p.g1, 0x4200u, 0x5044u | ((uint32_t) j << 8))), neg_64db);
      vv[4 + j] = __uint_as_float(__float_as_uint(x1) ^ (((p.signs >> (4 + j)) & 1u) << 31));
    }
  } else {
    const float neg_16db = quant::mul(p.db, -16.0f);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float x0 = fmaf(p.db, __uint_as_float(__byte_perm(p.g0, 0x4100u, 0x5044u | ((uint32_t) j << 8))), neg_16db);
      vv[j] = __uint_as_float(__float_as_uint(x0) ^ (((p.signs >> j) & 1u) << 31));
      const float x1 = fmaf(p.db, __uint_as_float(__byte_perm(p.g1, 0x4100u, 0x5044u | ((uint32_t) j << 8))), neg_16db);
      vv[4 + j] = __uint_as_float(__float_as_uint(x1) ^ (((p.signs >> (4 + j)) & 1u) << 31));
    }
  }
}

template <quant::Type T>
__device__ __forceinline__ void cuda_decode_raw(const CudaRaw<T>& r, int k, float* vv) {
  if constexpr (T == quant::kQ2_0) {
    const float d = quant::f16(r.d_q16 & 0xFFFFu);
    const float neg_17d = quant::mul(d, -17.0f);
    const uint32_t q16 = r.d_q16 >> 16;
#pragma unroll
    for (int j = 0; j < quant::kChunk; j++)
      vv[j] = fmaf(d, __uint_as_float(0x41800000u | ((q16 << (19 - 2 * j)) & 0x00180000u)), neg_17d);
  } else if constexpr (T == quant::kQ2_K) {
    const int shift = 2 * ((k & 15) >> 2);
    const float dl = quant::mul(quant::f16(r.dd & 0xFFFFu), (float) (r.sc & 0x0Fu));
    const float nml = -quant::mul(quant::f16(r.dd >> 16), (float) (r.sc >> 4));
    const uint32_t w0 = (r.q0 >> shift) & 0x03030303u;
    const uint32_t w1 = (r.q1 >> shift) & 0x03030303u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vv[j] = fmaf(dl, quant::cuda_u8_to_f32(w0, j), nml);
      vv[4 + j] = fmaf(dl, quant::cuda_u8_to_f32(w1, j), nml);
    }
  } else if constexpr (T == quant::kQ3_K) {
    const float dl = quant::mul(quant::f16(r.d_sc & 0xFFFFu), (float) ((int) (r.d_sc >> 16) - 32));
    const float neg_12dl = quant::mul(dl, -12.0f);
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      vv[jj] = fmaf(dl, __uint_as_float(__byte_perm(r.q0, 0x4100u, 0x5044u | ((uint32_t) jj << 8))), neg_12dl);
      vv[4 + jj] = fmaf(dl, __uint_as_float(__byte_perm(r.q1, 0x4100u, 0x5044u | ((uint32_t) jj << 8))), neg_12dl);
    }
  } else if constexpr (T == quant::kIQ4_NL) {
    const float d = quant::f16(r.d_bits);
    const uint32_t sh = 4u * (uint32_t) (k >> 1);
    const uint32_t b0 = quant::cuda_iq4nl_bytes4((uint32_t) r.q >> sh) ^ 0x80808080u;
    const uint32_t b1 = quant::cuda_iq4nl_bytes4((uint32_t) (r.q >> 32) >> sh) ^ 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vv[j] = quant::mul(d, quant::cuda_s8x_to_f32(b0, j));
      vv[4 + j] = quant::mul(d, quant::cuda_s8x_to_f32(b1, j));
    }
  } else if constexpr (T == quant::kIQ4_XS) {
    const int g = k >> 2, j0 = (k & 3) * quant::kChunk;
    const uint32_t d_bits = (uint32_t) r.hdr & 0xFFFFu;
    const uint32_t qh = (uint32_t) (r.hdr >> 16), sl = (uint32_t) (r.hdr >> 32);
    const int ls = (int) (((sl >> (4 * g)) & 0x0Fu) | (((qh >> (2 * g)) & 0x03u) << 4));
    const float dl = quant::mul(quant::f16(d_bits), (float) (ls - 32));
    const uint32_t sh = 4u * (uint32_t) (j0 >> 4);
    const uint32_t b0 = quant::cuda_iq4nl_bytes4((uint32_t) r.q >> sh) ^ 0x80808080u;
    const uint32_t b1 = quant::cuda_iq4nl_bytes4((uint32_t) (r.q >> 32) >> sh) ^ 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vv[j] = quant::mul(dl, quant::cuda_s8x_to_f32(b0, j));
      vv[4 + j] = quant::mul(dl, quant::cuda_s8x_to_f32(b1, j));
    }
  } else {
    const float d = quant::e8m0_m128(r.e);
    const uint32_t sh = 4u * (uint32_t) (k >> 1);
    const uint32_t b0 = quant::cuda_mxfp4_bytes4((uint32_t) r.q >> sh) ^ 0x80808080u;
    const uint32_t b1 = quant::cuda_mxfp4_bytes4((uint32_t) (r.q >> 32) >> sh) ^ 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vv[j] = quant::mul(d, quant::cuda_s8x_to_f32(b0, j));
      vv[4 + j] = quant::mul(d, quant::cuda_s8x_to_f32(b1, j));
    }
  }
}
#endif

// U chunks c0, c0 + 32, ... of R rows into acc, for NT tokens: x loaded, then the weights decoded, then summed.
// Past 4 tokens with U == 1, x is loaded in two halves (4, then NT - 4) across the decode to halve peak x registers
// while keeping the exact same fmaf order per (row, token).
template <quant::Type T, int NT, int R, int U, bool UseSmem = false>
__device__ inline void step(const uint8_t* const* base, const uint32_t* rid, uint32_t c0, uint32_t xs,
                            const float* __restrict__ x, float (&acc)[R][NT]
#if defined(__CUDACC__)
                            ,
                            const CudaSmemGrid<T>* sg = nullptr
#endif
) {
  if constexpr (NT > 4 && U == 1) {
    float4 xa0[4], xb0[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) c0 * quant::kChunk);
      xa0[t] = xp[0], xb0[t] = xp[1];
    }
    float v[R][quant::kChunk];
#pragma unroll
    for (int q = 0; q < R; q++) {
      int k;
      const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c0, &k);
      quant::decode<T>(b, k, v[q]);
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float4 a = xa0[t], b = xb0[t];
      if constexpr (T == quant::kQ4_0 && R > 1) {
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
      } else {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float* vv = v[q];
          float s = acc[q][t];
          s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
          acc[q][t] = s;
        }
      }
    }
    float4 xa1[NT - 4], xb1[NT - 4];
#pragma unroll
    for (int t = 4; t < NT; t++) {
      const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) c0 * quant::kChunk);
      xa1[t - 4] = xp[0], xb1[t - 4] = xp[1];
    }
#pragma unroll
    for (int t = 4; t < NT; t++) {
      const float4 a = xa1[t - 4], b = xb1[t - 4];
      if constexpr (T == quant::kQ4_0 && R > 1) {
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
      } else {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float* vv = v[q];
          float s = acc[q][t];
          s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
          acc[q][t] = s;
        }
      }
    }
  } else if constexpr (osmos_cuda && U > 1 &&
                       (T == quant::kQ5_KR || T == quant::kQ5_K || T == quant::kQ4_K)) {
    // Compact load-then-decode on CUDA: hoist all U*R DRAM weight loads into compact packed registers (3..8 regs/chunk
    // instead of 8 floats + 8*U*NT x-regs), then decode & FMA one u at a time with L1-resident x loads.
    // Exact same (u, j=0..7) fmaf order per (row, token) -> 0-ULP bit-exact, higher occupancy & zero spills.
    const int lane = (int) (c0 & 31u);
    if constexpr (T == quant::kQ5_KR) {
      const int g = lane >> 2, half = lane & 1, gg = (lane & 3) >> 1;
      const int seg_off = quant::kQ5rHead + g * quant::kQ5rSeg;
      uint32_t dd[U][R], qs[U][R], qh_sm[U][R];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint64_t boff = (uint64_t) ((c0 >> 5) + (uint32_t) u) * quant::kQ5rTile;
#pragma unroll
        for (int q = 0; q < R; q++) {
          const int r = (int) (rid[q] & 15u);
          const int slot = half * quant::kQ5rRows + r;
          const uint8_t* b = base[q] + boff;
          const uint8_t* seg = b + seg_off;
          dd[u][q] = *(const uint32_t*) (b + r * 4);
          qs[u][q] = *(const uint32_t*) (seg + slot * 8 + gg * 4);
          const uint32_t qh = seg[quant::kQ5rQh + slot * 2 + gg];
          const uint32_t sm = quant::ld16(seg + quant::kQ5rSm + r * 2);
          qh_sm[u][q] = qh | (sm << 8);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint32_t ddv = dd[u][q], qsv = qs[u][q], p = qh_sm[u][q];
          const uint32_t qh = p & 0xFFu, sm = p >> 8;
          const float d = quant::mul(quant::f16(ddv & 0xFFFFu), (float) (sm & 0xFFu));
          const float ndm = -quant::mul(quant::f16(ddv >> 16), (float) (sm >> 8));
          float vv[quant::kChunk];
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++) {
            const int qv = (int) ((qsv >> (4 * j)) & 0x0Fu) | (int) (((qh >> j) & 1u) << 4);
            vv[j] = fmaf(d, (float) qv, ndm);
          }
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    } else if constexpr (T == quant::kQ5_K) {
      const int g = lane >> 2, l0 = (lane & 3) * quant::kChunk;
      const uint32_t sh = (uint32_t) ((g & 3) << 3);
      const int qh_off = 16 + l0, qs_off = 48 + (g >> 1) * 32 + l0, nsh = 4 * (g & 1);
      uint4 hdr[U][R];
      uint64_t qh_r[U][R], qs_r[U][R];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint64_t boff = (uint64_t) ((c0 >> 5) + (uint32_t) u) * quant::Block<quant::kQ5_K>::bytes;
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint8_t* b = base[q] + boff;
          hdr[u][q] = *(const uint4*) b;
          qh_r[u][q] = *(const uint64_t*) (b + qh_off);
          qs_r[u][q] = *(const uint64_t*) (b + qs_off);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint4 h = hdr[u][q];
          const int sc = g < 4 ? (int) ((h.y >> sh) & 0x3Fu) : (int) (((h.w >> sh) & 0x0Fu) | (((h.y >> sh) >> 2) & 0x30u));
          const int mn = g < 4 ? (int) ((h.z >> sh) & 0x3Fu) : (int) ((((h.w >> sh) >> 4) & 0x0Fu) | (((h.z >> sh) >> 2) & 0x30u));
          const float d = quant::mul(quant::f16(h.x & 0xFFFFu), (float) sc);
          const float ndm = -quant::mul(quant::f16(h.x >> 16), (float) mn);
          const uint64_t qh = qh_r[u][q] >> g;
          const uint64_t qs = qs_r[u][q] >> nsh;
          const uint32_t qs_lo = (uint32_t) qs, qs_hi = (uint32_t) (qs >> 32);
          const uint32_t qh_lo = (uint32_t) qh, qh_hi = (uint32_t) (qh >> 32);
          float vv[quant::kChunk];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int q0 = (int) ((qs_lo >> (8 * j)) & 0x0Fu) | (int) (((qh_lo >> (8 * j)) & 1u) << 4);
            const int q1 = (int) ((qs_hi >> (8 * j)) & 0x0Fu) | (int) (((qh_hi >> (8 * j)) & 1u) << 4);
            vv[j] = fmaf(d, (float) q0, ndm);
            vv[4 + j] = fmaf(d, (float) q1, ndm);
          }
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    } else {
      const int g = lane >> 2, l0 = (lane & 3) * quant::kChunk;
      const uint32_t sh = (uint32_t) ((g & 3) << 3);
      const int qs_off = 16 + (g >> 1) * 32 + l0, nsh = 4 * (g & 1);
      uint4 hdr[U][R];
      uint64_t qs_r[U][R];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint64_t boff = (uint64_t) ((c0 >> 5) + (uint32_t) u) * quant::Block<quant::kQ4_K>::bytes;
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint8_t* b = base[q] + boff;
          hdr[u][q] = *(const uint4*) b;
          qs_r[u][q] = *(const uint64_t*) (b + qs_off);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint4 h = hdr[u][q];
          const int sc = g < 4 ? (int) ((h.y >> sh) & 0x3Fu) : (int) (((h.w >> sh) & 0x0Fu) | (((h.y >> sh) >> 2) & 0x30u));
          const int mn = g < 4 ? (int) ((h.z >> sh) & 0x3Fu) : (int) ((((h.w >> sh) >> 4) & 0x0Fu) | (((h.z >> sh) >> 2) & 0x30u));
          const float d = quant::mul(quant::f16(h.x & 0xFFFFu), (float) sc);
          const float ndm = -quant::mul(quant::f16(h.x >> 16), (float) mn);
          const uint64_t qs = qs_r[u][q] >> nsh;
          const uint32_t qs_lo = (uint32_t) qs, qs_hi = (uint32_t) (qs >> 32);
          float vv[quant::kChunk];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            vv[j] = fmaf(d, (float) ((qs_lo >> (8 * j)) & 0x0Fu), ndm);
            vv[4 + j] = fmaf(d, (float) ((qs_hi >> (8 * j)) & 0x0Fu), ndm);
          }
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    }
#if defined(__CUDACC__)
  } else if constexpr (U > 1 && kCudaCompactSubQ4<T>) {
    constexpr int kPer = quant::Block<T>::values / quant::kChunk;
    const int k = (int) (c0 & (uint32_t) (kPer - 1));
    CudaRaw<T> raw[U][R];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint64_t boff = (uint64_t) ((c0 / (uint32_t) kPer) + (uint32_t) u * (kWave / kPer)) * quant::Block<T>::bytes;
#pragma unroll
      for (int q = 0; q < R; q++) raw[u][q] = cuda_load_raw<T>(base[q] + boff, k);
    }
    if constexpr (kCudaCodebook<T>) {
      CudaStage2<T> s2[U][R];
#pragma unroll
      for (int u = 0; u < U; u++)
#pragma unroll
        for (int q = 0; q < R; q++) s2[u][q] = cuda_stage2<T, UseSmem>(raw[u][q], k, sg);
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          float vv[quant::kChunk];
          cuda_decode_stage2<T>(s2[u][q], vv);
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          float vv[quant::kChunk];
          cuda_decode_raw<T>(raw[u][q], k, vv);
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    }
#endif
  } else {
    float4 xa[U][NT], xb[U][NT];
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
        xa[u][t] = xp[0], xb[u][t] = xp[1];
      }
    float v[U][R][quant::kChunk];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint32_t c = c0 + u * kWave;
#pragma unroll
      for (int q = 0; q < R; q++) {
        int k;
        const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
        quant::decode<T>(b, k, v[u][q]);
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float4 a = xa[u][t], b = xb[u][t];
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float* vv = v[u][q];
          float s = acc[q][t];
          s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
          acc[q][t] = s;
        }
      }
  }
}

// where a grid's block stands among its matrix's: the grid's own x, or (mv_slabs) its place in the slab's range. a type,
// not a uint32_t argument: that moved the registers of 313 kernels
struct GridBlock {
  __device__ inline uint32_t x() const { return blockIdx.x; }
};

// WPB: a block's waves (each its own R rows). always inlined: a second kernel calling one instance (group_tok_exact_kernel)
// otherwise moved its registers - Q3_K's one-token group kernel 122 -> 152 VGPRs, 123 -> 186 us
template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock, class Out = PlainOut,
          class Block = GridBlock>
__device__ inline __attribute__((always_inline)) void rows_of_out(const uint8_t* __restrict__ w, uint32_t rows,
                                                                  uint32_t cols, const float* __restrict__ x,
                                                                  uint32_t xs, Out out, uint32_t live = NT,
                                                                  Block block = {}) {
  const uint32_t row0 = (block.x() * WPB + threadIdx.x / kWave) * R;
  const int lane = threadIdx.x % kWave;
#if defined(__CUDACC__)
  constexpr bool kUseSmem = (U > 1) && kCudaSmemCodebook<T>;
  __shared__ CudaSmemGrid<T> s_grid;
  if constexpr (kUseSmem) cuda_init_smem_grid<T, WPB>(s_grid);
#endif
  if (row0 >= rows) return;  // the whole wave: no lane of it is left to a shuffle
  const uint8_t* base[R];
  uint32_t rid[R];
#pragma unroll
  for (int q = 0; q < R; q++)  // past the end: unused
    rid[q] = row0 + q < rows ? row0 + q : row0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NT];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NT; t++) acc[q][t] = 0.0f;
  // whole groups of U chunks, nothing branching inside one, so all U's loads (x's first: they depend on nothing) go
  // out before any is waited for; then the rest one chunk at a time. either way each row's chunks in order
  const uint32_t whole = chunks / (kWave * U) * (kWave * U);
#if defined(__CUDACC__)
  if constexpr (kUseSmem) {
    for (uint32_t c0 = lane; c0 < whole; c0 += kWave * U) step<T, NT, R, U, true>(base, rid, c0, xs, x, acc, &s_grid);
  } else {
    for (uint32_t c0 = lane; c0 < whole; c0 += kWave * U) step<T, NT, R, U>(base, rid, c0, xs, x, acc);
  }
#else
  for (uint32_t c0 = lane; c0 < whole; c0 += kWave * U) step<T, NT, R, U>(base, rid, c0, xs, x, acc);
#endif
  for (uint32_t c0 = whole + lane; c0 < chunks; c0 += kWave) step<T, NT, R, 1>(base, rid, c0, xs, x, acc);
#pragma unroll
  for (int q = 0; q < R; q++) {
    const bool valid = row0 + q < rows;
    const auto dst = (lane == 0 && valid) ? out.at(row0 + q) : typename Out::Row{};
#pragma unroll
    for (int t = 0; t < NT; t++) {
      float s = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) s += __shfl_xor(s, o, kWave);  // a + b = b + a: every lane the same
      if (lane == 0 && valid && (uint32_t) t < live) dst.put((uint32_t) t, s);
    }
  }
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__device__ inline __attribute__((always_inline)) void rows_of(const uint8_t* __restrict__ w, uint32_t rows,
                                                              uint32_t cols, const float* __restrict__ x, uint32_t xs,
                                                              float* __restrict__ y, uint32_t ys, uint32_t live = NT) {
  rows_of_out<T, NT, R, U, WPB, PlainOut>(w, rows, cols, x, xs, PlainOut{y, ys}, live);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                      const float* __restrict__ x, uint32_t xs, float* __restrict__ y,
                                                      uint32_t ys) {
  rows_of<T, NT, R, U, WPB>(w, rows, cols, x, xs, y, ys);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void joint_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                            const float* __restrict__ x, uint32_t xs, JointOut out) {
  rows_of_out<T, NT, R, U, WPB, JointOut>(w, rows, cols, x, xs, out);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void crelu2_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                             const float* __restrict__ x, uint32_t xs, Crelu2Out out) {
  rows_of_out<T, NT, R, U, WPB, Crelu2Out>(w, rows, cols, x, xs, out);
}

// many tokens at once (a prompt's): a wave R rows of NW tokens, the block's 8 waves 8 R rows of the same NW tokens,
// their x shared through LDS a step of 32 chunks at a time. lane l still sums its chunks l, l + 32, ... of each row in
// order, 8 fmaf a chunk, then the tree - rows_of's sums, so a token's bits are its own alone. blockIdx.y a tile of NW
// tokens; a tile past n_tok computes its last token again in the spare places and stores none of them
template <quant::Type T, int R, int NW, class Out>
__device__ inline __attribute__((always_inline)) void wide_body(const uint8_t* __restrict__ w, uint32_t rows,
                                                                uint32_t cols, const float* __restrict__ x,
                                                                uint32_t xs, uint32_t n_tok, Out out,
                                                                float4 (&xl)[NW][2][kWave]) {
  constexpr int threads = kWave * kWavesPerBlock;
  const uint32_t t0 = blockIdx.y * NW, row0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * R;
  const int lane = threadIdx.x % kWave;
  const uint8_t* base[R];  // a row past the end reads row 0 and stores nothing (the wave still joins the barriers)
  uint32_t rid[R];
#pragma unroll
  for (int q = 0; q < R; q++) rid[q] = row0 + q < rows ? row0 + q : 0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  for (uint32_t s = 0; s < chunks; s += kWave) {
    for (int i = threadIdx.x; i < NW * 2 * kWave; i += threads) {
      const int t = i / (2 * kWave), c = (i / 2) % kWave, h = i % 2;
      const uint32_t tok = t0 + t < n_tok ? t0 + t : n_tok - 1;
      const float* xp = x + (uint64_t) tok * xs + (uint64_t) (s + c) * quant::kChunk;
      xl[t][h][c] = s + c < chunks ? ((const float4*) xp)[h] : float4{0, 0, 0, 0};
    }
    const uint32_t c = s + lane;
    // overlap Q8_0 / Q4_0 / MXFP8 / BF16 DRAM weight fetch with the xl LDS write + barrier (0-ULP identical FMA order)
    uint16_t qd[R];
    uint8_t qm[R];
    uint64_t qq[R];
    uint4 bf[R];
    if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0) {
      if (c < chunks) {
        const uint32_t q_off = T == quant::kQ8_0 ? 2u + (uint32_t) (lane & 3) * quant::kChunk
                                                 : 2u + (uint32_t) (lane & 1) * quant::kChunk;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          __builtin_memcpy(&qd[q], b, sizeof qd[q]);
          __builtin_memcpy(&qq[q], b + q_off, sizeof qq[q]);
        }
      }
    } else if constexpr (T == quant::kMXFP8) {
      if (c < chunks) {
        const uint32_t q_off = 1u + (uint32_t) (lane & 3) * quant::kChunk;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          qm[q] = b[0];
          __builtin_memcpy(&qq[q], b + q_off, sizeof qq[q]);
        }
      }
    } else if constexpr (T == quant::kBF16) {
      if (c < chunks) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          __builtin_memcpy(&bf[q], b, sizeof bf[q]);
        }
      }
    }
    __syncthreads();
    if (c < chunks) {
      float v[R][quant::kChunk];
      if constexpr (T == quant::kQ8_0) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const int8_t* qs = (const int8_t*) &qq[q];
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++) v[q][j] = quant::mul((float) qs[j], d);
        }
      } else if constexpr (T == quant::kQ4_0) {
        const uint32_t sh = 4u * ((uint32_t) (lane & 3) >> 1);
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const uint32_t w0 = ((uint32_t) qq[q] >> sh) & 0x0F0F0F0Fu;
          const uint32_t w1 = ((uint32_t) (qq[q] >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][j] = quant::mul(d, (float) ((int) ((w0 >> (8 * j)) & 0x0Fu) - 8));
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][4 + j] = quant::mul(d, (float) ((int) ((w1 >> (8 * j)) & 0x0Fu) - 8));
        }
      } else if constexpr (T == quant::kMXFP8) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::e8m0_m127(qm[q]);
          const uint32_t w0 = (uint32_t) qq[q], w1 = (uint32_t) (qq[q] >> 32);
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][j] = quant::mul(d, rnd::e4m3_value((w0 >> (8 * j)) & 0xFFu));
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][4 + j] = quant::mul(d, rnd::e4m3_value((w1 >> (8 * j)) & 0xFFu));
        }
      } else if constexpr (T == quant::kBF16) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          v[q][0] = __uint_as_float(bf[q].x << 16);
          v[q][1] = __uint_as_float(bf[q].x & 0xFFFF0000u);
          v[q][2] = __uint_as_float(bf[q].y << 16);
          v[q][3] = __uint_as_float(bf[q].y & 0xFFFF0000u);
          v[q][4] = __uint_as_float(bf[q].z << 16);
          v[q][5] = __uint_as_float(bf[q].z & 0xFFFF0000u);
          v[q][6] = __uint_as_float(bf[q].w << 16);
          v[q][7] = __uint_as_float(bf[q].w & 0xFFFF0000u);
        }
      } else {
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          quant::decode<T>(b, k, v[q]);
        }
      }
#pragma unroll
      for (int t = 0; t < NW; t++) {
        const float4 a = xl[t][0][lane], b = xl[t][1][lane];
        if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0 || T == quant::kMXFP8 || T == quant::kBF16) {
          // j-outer q-inner interleaves R independent accumulator chains (enables RDNA3 VOPD dual-issue, 0-ULP exact)
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
        } else {
#pragma unroll
          for (int q = 0; q < R; q++) {
            const float* vv = v[q];
            float m = acc[q][t];
            m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
            m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
            acc[q][t] = m;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int q = 0; q < R; q++) {
    const bool valid = row0 + q < rows;
    const auto dst = (lane == 0 && valid) ? out.at(row0 + q) : typename Out::Row{};
#pragma unroll
    for (int t = 0; t < NW; t++) {
      float m = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) m += __shfl_xor(m, o, kWave);
      if (lane == 0 && valid && t0 + t < n_tok) dst.put(t0 + t, m);
    }
  }
}

template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                      uint32_t cols, const float* __restrict__ x,
                                                                      uint32_t xs, uint32_t n_tok,
                                                                      float* __restrict__ y, uint32_t ys) {
  __shared__ float4 xl[NW][2][kWave];  // [token][half of a chunk][chunk of the step]: a lane's float4s side by side
  wide_body<T, R, NW, PlainOut>(w, rows, cols, x, xs, n_tok, PlainOut{y, ys}, xl);
}

template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_joint_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                            uint32_t cols, const float* __restrict__ x,
                                                                            uint32_t xs, uint32_t n_tok, JointOut out) {
  __shared__ float4 xl[NW][2][kWave];
  wide_body<T, R, NW, JointOut>(w, rows, cols, x, xs, n_tok, out, xl);
}

template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_crelu2_kernel(const uint8_t* __restrict__ w,
                                                                             uint32_t rows, uint32_t cols,
                                                                             const float* __restrict__ x, uint32_t xs,
                                                                             uint32_t n_tok, Crelu2Out out) {
  __shared__ float4 xl[NW][2][kWave];
  wide_body<T, R, NW, Crelu2Out>(w, rows, cols, x, xs, n_tok, out, xl);
}

// a prompt's matrix of at most R rows (the mixers' inject, the shared expert's gate): wide_kernel's 8 waves a block
// would be 8 R rows, all but R of them past the end, read and summed for nothing. here a wave all R rows for its own
// NW tokens, their x straight from memory (a wave's own: no LDS, no barrier). lane l sums its chunks l, l + 32, ...
// in order, 8 fmaf a chunk, then the tree - wide_kernel's sums, so its bits
template <quant::Type T, int R, int NW, int U = 1>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void narrow_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                        uint32_t cols, const float* __restrict__ x,
                                                                        uint32_t xs, uint32_t n_tok,
                                                                        float* __restrict__ y, uint32_t ys) {
  const uint32_t t0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * NW;
  const int lane = threadIdx.x % kWave;
  if (t0 >= n_tok) return;  // the whole wave
  const uint8_t* base[R];  // a row past the end reads row 0 and stores nothing
  uint32_t rid[R];
#pragma unroll
  for (int q = 0; q < R; q++) rid[q] = (uint32_t) q < rows ? (uint32_t) q : 0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const float* xt[NW];  // a tile past n_tok computes its last token again and stores none of it
#pragma unroll
  for (int t = 0; t < NW; t++) xt[t] = x + (uint64_t) (t0 + t < n_tok ? t0 + t : n_tok - 1) * xs;
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  uint32_t c = lane;
  if constexpr (NW == 1 && U > 1) {
    // Issue U chunks (2*U float4 = 32*U bytes/lane) in flight simultaneously per wave while keeping exact c order (0-ULP).
    for (; c + (uint32_t) (U - 1) * kWave < chunks; c += (uint32_t) U * kWave) {
      float4 xa[U], xb[U];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const float4* xp = (const float4*) (xt[0] + (uint64_t) (c + (uint32_t) u * kWave) * quant::kChunk);
        xa[u] = xp[0], xb[u] = xp[1];
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint32_t cu = c + (uint32_t) u * kWave;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          float v[quant::kChunk];
          quant::decode<T>(quant::chunk_at<T>(base[q], rid[q], cu, &k), k, v);
          float m = acc[q][0];
          m = fmaf(v[0], xa[u].x, m), m = fmaf(v[1], xa[u].y, m), m = fmaf(v[2], xa[u].z, m), m = fmaf(v[3], xa[u].w, m);
          m = fmaf(v[4], xb[u].x, m), m = fmaf(v[5], xb[u].y, m), m = fmaf(v[6], xb[u].z, m), m = fmaf(v[7], xb[u].w, m);
          acc[q][0] = m;
        }
      }
    }
  }
  for (; c < chunks; c += kWave) {
    float v[R][quant::kChunk];
#pragma unroll
    for (int q = 0; q < R; q++) {
      int k;
      const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
      quant::decode<T>(b, k, v[q]);
    }
#pragma unroll
    for (int t = 0; t < NW; t++) {
      const float4 a = ((const float4*) (xt[t] + (uint64_t) c * quant::kChunk))[0];
      const float4 b = ((const float4*) (xt[t] + (uint64_t) c * quant::kChunk))[1];
#pragma unroll
      for (int q = 0; q < R; q++) {
        const float* vv = v[q];
        float m = acc[q][t];
        m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
        m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
        acc[q][t] = m;
      }
    }
  }
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NW; t++) {
      float m = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) m += __shfl_xor(m, o, kWave);
      if (lane == 0 && (uint32_t) q < rows && t0 + t < n_tok) y[(uint64_t) (t0 + t) * ys + q] = m;
    }
}

template <quant::Type T, int R, int NW, int U = 1>
bool narrow_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok, float* y,
                   uint32_t ys, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * NW;
  const uint64_t gx = ((uint64_t) n_tok + per_block - 1u) / per_block;
  if (!gx || gx > 0xffffffffull) return false;
  narrow_kernel<T, R, NW, U><<<(uint32_t) gx, kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int NW>
bool wide_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok, float* y,
                 uint32_t ys, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  const uint64_t gy = ((uint64_t) n_tok + NW - 1u) / NW;
  if (!gx || gx > 0xffffffffull || !gy || gy > 65535u) return false;
  wide_kernel<T, R, NW><<<dim3((uint32_t) gx, (uint32_t) gy), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int NW>
bool wide_joint_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                       const JointOut& out, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  const uint64_t gy = ((uint64_t) n_tok + NW - 1u) / NW;
  if (!gx || gx > 0xffffffffull || !gy || gy > 65535u) return false;
  wide_joint_kernel<T, R, NW><<<dim3((uint32_t) gx, (uint32_t) gy), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, out);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int NW>
bool wide_crelu2_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                        const Crelu2Out& out, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  const uint64_t gy = ((uint64_t) n_tok + NW - 1u) / NW;
  if (!gx || gx > 0xffffffffull || !gy || gy > 65535u) return false;
  wide_crelu2_kernel<T, R, NW><<<dim3((uint32_t) gx, (uint32_t) gy), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, out);
  return hipGetLastError() == hipSuccess;
}

// n matrices of the same shape and type at once (blockIdx.y the matrix): matrix m's w from the table, its x at
// x + (m / x_div) * x_mat (x_mat 0: one x for all), its y at y + m * rows; each row the sums of rows_of, so the bits
// of kernel's
template <quant::Type T, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void group_kernel(const uint8_t* const* __restrict__ w, uint32_t rows,
                                                           uint32_t cols, const float* __restrict__ x, uint32_t x_mat,
                                                           uint32_t x_div, float* __restrict__ y) {
  const uint32_t m = blockIdx.y;
  rows_of<T, 1, R, U, WPB>(w[m], rows, cols, x + (uint64_t) (m / x_div) * x_mat, cols, y + (uint64_t) m * rows, rows);
}

// matrices of one shape, each with its own few tokens (blockIdx.y the matrix m): its first cnt[m] (<= NT) tokens'
// rows from row xrow[m] of x and of y - an expert once for every token that picked it (forward_lane's verify). its
// rows NT .. past cnt[m] are summed and not stored (x is read there: the caller's rows past the last are its own);
// each row the sums of rows_of, so the bits of a token alone
template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void group_tok_kernel(const uint8_t* const* __restrict__ w,
                                                               const int32_t* __restrict__ cnt,
                                                               const int32_t* __restrict__ xrow, uint32_t rows,
                                                               uint32_t cols, const float* __restrict__ x, uint32_t xs,
                                                               float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] <= 0 || xrow[m] < 0) return;  // an entry past a table's live ones (q4x_expert_groups' bound)
  const uint64_t r0 = (uint64_t) xrow[m];
  rows_of<T, NT, R, U, WPB>(w[m], rows, cols, x + r0 * xs, xs, y + r0 * ys, ys, (uint32_t) cnt[m]);
}

// group_tok_kernel's matrices of exactly NT tokens alone (the rest another launch's: mv_group_tok splits a table by
// count, so a matrix of one token does not pay for the table's most) - a kernel of its own, group_tok_kernel's code
// untouched (its registers: a template parameter added there moved Q3_K's one-token kernel 122 -> 152 VGPRs, 123 ->
// 186 us)
template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void group_tok_exact_kernel(const uint8_t* const* __restrict__ w,
                                                                     const int32_t* __restrict__ cnt,
                                                                     const int32_t* __restrict__ xrow, uint32_t rows,
                                                                     uint32_t cols, const float* __restrict__ x,
                                                                     uint32_t xs, float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] != NT || xrow[m] < 0) return;
  const uint64_t r0 = (uint64_t) xrow[m];
  rows_of<T, NT, R, U, WPB>(w[m], rows, cols, x + r0 * xs, xs, y + r0 * ys, ys, (uint32_t) NT);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
bool launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, float* y, uint32_t ys,
            hipStream_t s) {
  const uint64_t per_block = (uint64_t) WPB * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  if (!gx || gx > 0xffffffffull) return false;
  kernel<T, NT, R, U, WPB><<<(uint32_t) gx, kWave * WPB, 0, s>>>((const uint8_t*) w, rows, cols, x, xs, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
bool joint_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const JointOut& out,
                  hipStream_t s) {
  const uint64_t per_block = (uint64_t) WPB * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  if (!gx || gx > 0xffffffffull) return false;
  joint_kernel<T, NT, R, U, WPB><<<(uint32_t) gx, kWave * WPB, 0, s>>>((const uint8_t*) w, rows, cols, x, xs, out);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
bool crelu2_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const Crelu2Out& out,
                   hipStream_t s) {
  const uint64_t per_block = (uint64_t) WPB * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  if (!gx || gx > 0xffffffffull) return false;
  crelu2_kernel<T, NT, R, U, WPB><<<(uint32_t) gx, kWave * WPB, 0, s>>>((const uint8_t*) w, rows, cols, x, xs, out);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int U, int WPB = kWavesPerBlock>
bool group_launch(const void* const* w, uint32_t n, uint32_t rows, uint32_t cols, const float* x, uint32_t x_mat,
                  uint32_t x_div, float* y, hipStream_t s) {
  if (!n || n > 65535u) return false;
  const uint32_t per_block = WPB * R;
  group_kernel<T, R, U, WPB><<<dim3((rows + per_block - 1) / per_block, n), kWave * WPB, 0, s>>>(
      (const uint8_t* const*) w, rows, cols, x, x_mat, x_div, y);
  return hipGetLastError() == hipSuccess;
}

// Fused gate + up + SwiGLU: one wave computes row r of wg and row r of wu on shared x in exact mv::step FMA order
// and writes silu(g) * u directly into y[t * ys + r] (0-ULP identical to mv_strided(wg) + mv_strided(wu) + ops_swiglu)
template <quant::Type T, int NT, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void gate_up_swiglu_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t rows, uint32_t cols,
    const float* __restrict__ x, uint32_t xs, float* __restrict__ y, uint32_t ys) {
  const uint32_t r = blockIdx.x * kWavesPerBlock + threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (r >= rows) return;
  const uint8_t* base[2] = {quant::row_base<T>(wg, r, cols), quant::row_base<T>(wu, r, cols)};
  const uint32_t rid[2] = {r, r};
  const uint32_t chunks = cols / quant::kChunk;
  float acc[2][NT];
#pragma unroll
  for (int q = 0; q < 2; q++)
#pragma unroll
    for (int t = 0; t < NT; t++) acc[q][t] = 0.0f;
  const uint32_t whole = chunks / (kWave * U) * (kWave * U);
  for (uint32_t c0 = lane; c0 < whole; c0 += kWave * U) step<T, NT, 2, U>(base, rid, c0, xs, x, acc);
  for (uint32_t c0 = whole + lane; c0 < chunks; c0 += kWave) step<T, NT, 2, 1>(base, rid, c0, xs, x, acc);
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float g = acc[0][t], u = acc[1][t];
    for (int o = kWave / 2; o > 0; o >>= 1) {
      g += __shfl_xor(g, o, kWave);
      u += __shfl_xor(u, o, kWave);
    }
    if (lane == 0) y[(uint64_t) t * ys + r] = (g / (1.0f + expf(-g))) * u;
  }
}

template <quant::Type T, int P, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t rows, uint32_t cols,
    const float* __restrict__ x, uint32_t xs, uint32_t n_tok, float* __restrict__ y, uint32_t ys) {
  __shared__ float4 xl[NW][2][kWave];
  constexpr int R = 2 * P;
  constexpr int threads = kWave * kWavesPerBlock;
  const uint32_t t0 = blockIdx.y * NW, r0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * P;
  const int lane = threadIdx.x % kWave;
  const uint8_t* base[R];
  uint32_t rid[R];
#pragma unroll
  for (int p = 0; p < P; p++) {
    const uint32_t rr = r0 + p < rows ? r0 + p : 0u;
    rid[2 * p] = rr, rid[2 * p + 1] = rr;
    base[2 * p] = quant::row_base<T>(wg, rr, cols);
    base[2 * p + 1] = quant::row_base<T>(wu, rr, cols);
  }
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  for (uint32_t s = 0; s < chunks; s += kWave) {
    for (int i = threadIdx.x; i < NW * 2 * kWave; i += threads) {
      const int t = i / (2 * kWave), c = (i / 2) % kWave, h = i % 2;
      const uint32_t tok = t0 + t < n_tok ? t0 + t : n_tok - 1;
      const float* xp = x + (uint64_t) tok * xs + (uint64_t) (s + c) * quant::kChunk;
      xl[t][h][c] = s + c < chunks ? ((const float4*) xp)[h] : float4{0, 0, 0, 0};
    }
    const uint32_t c = s + lane;
    uint16_t qd[R];
    uint64_t qq[R];
    if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0) {
      if (c < chunks) {
        const uint32_t q_off = T == quant::kQ8_0 ? 2u + (uint32_t) (lane & 3) * quant::kChunk
                                                 : 2u + (uint32_t) (lane & 1) * quant::kChunk;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          __builtin_memcpy(&qd[q], b, sizeof qd[q]);
          __builtin_memcpy(&qq[q], b + q_off, sizeof qq[q]);
        }
      }
    }
    __syncthreads();
    if (c < chunks) {
      float v[R][quant::kChunk];
      if constexpr (T == quant::kQ8_0) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const int8_t* qs = (const int8_t*) &qq[q];
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++) v[q][j] = quant::mul((float) qs[j], d);
        }
      } else if constexpr (T == quant::kQ4_0) {
        const uint32_t sh = 4u * ((uint32_t) (lane & 3) >> 1);
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const uint32_t w0 = ((uint32_t) qq[q] >> sh) & 0x0F0F0F0Fu;
          const uint32_t w1 = ((uint32_t) (qq[q] >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][j] = quant::mul(d, (float) ((int) ((w0 >> (8 * j)) & 0x0Fu) - 8));
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][4 + j] = quant::mul(d, (float) ((int) ((w1 >> (8 * j)) & 0x0Fu) - 8));
        }
      } else {
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          quant::decode<T>(b, k, v[q]);
        }
      }
#pragma unroll
      for (int t = 0; t < NW; t++) {
        const float4 a = xl[t][0][lane], b = xl[t][1][lane];
        if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0) {
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
        } else {
#pragma unroll
          for (int q = 0; q < R; q++) {
            const float* vv = v[q];
            float m = acc[q][t];
            m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
            m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
            acc[q][t] = m;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int p = 0; p < P; p++) {
    const uint32_t r = r0 + p;
#pragma unroll
    for (int t = 0; t < NW; t++) {
      float g = acc[2 * p][t], u = acc[2 * p + 1][t];
      for (int o = kWave / 2; o > 0; o >>= 1) {
        g += __shfl_xor(g, o, kWave);
        u += __shfl_xor(u, o, kWave);
      }
      if (lane == 0 && r < rows && t0 + t < n_tok) y[(uint64_t) (t0 + t) * ys + r] = (g / (1.0f + expf(-g))) * u;
    }
  }
}

template <quant::Type T, int NT, int U>
bool gate_up_swiglu_launch(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const float* x, uint32_t xs,
                           float* y, uint32_t ys, hipStream_t s) {
  const uint64_t gx = ((uint64_t) rows + kWavesPerBlock - 1u) / kWavesPerBlock;
  if (!gx || gx > 0xffffffffull) return false;
  gate_up_swiglu_kernel<T, NT, U><<<(uint32_t) gx, kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, rows, cols, x, xs, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int P, int NW>
bool wide_gate_up_swiglu_launch(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const float* x,
                                uint32_t xs, uint32_t n_tok, float* y, uint32_t ys, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * P;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  const uint64_t gy = ((uint64_t) n_tok + NW - 1u) / NW;
  if (!gx || gx > 0xffffffffull || !gy || gy > 65535u) return false;
  wide_gate_up_swiglu_kernel<T, P, NW><<<dim3((uint32_t) gx, (uint32_t) gy), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

}  // namespace mv
