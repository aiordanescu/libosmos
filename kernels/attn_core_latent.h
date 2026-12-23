// DeepSeek's latent attention (the attention core's: attn_core.hip's FP8 rows, docs/attention-core.md C3) -
// ops_sparse_attn's code moved whole, its bits. the model has one latent - key and value - for all its heads, so a
// token's attention is two products, scores = q (heads x hd) . keys^T and o = p . keys (p the scores' softmax), each a
// register-tiled F32 matmul over the token's own keys. every output a sum in one order - over d ascending, over the
// keys in theirs - whatever the tile, the batch, or the token's place in it
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "kvload.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/ops.h"
}

namespace attn_ds4 {


using launches::st;
using launches::ok;

constexpr int kWave = 32;
constexpr int kHeads = 64;  // a block's heads (both products)
constexpr int kStep = 16;   // the sum's values staged at a time (d for scores, keys for values)
// the register tiles (any of them the same bits):
// - HIP (RDNA3 256 VGPRs): scores 16 heads x 8 keys of 64 x 128 (64T); values 8 heads x 16 dims of 64 x 256 (128T)
// - CUDA (Blackwell sm_120): scores 4 heads x 8 keys of 64 x 128 (256T); values 4 heads x 8 dims of 64 x 128 (256T)
//   so every thread keeps 32 F32 accumulators (0 stack spills vs 576-1104 B/thread spilled with 128 accumulators)
#if defined(__CUDACC__)
constexpr int kSr = 4, kSc = 8, kSkeys = 128;
constexpr int kVr = 4, kVc = 8, kVdims = 128;
#else
constexpr int kSr = 16, kSc = 8, kSkeys = 128;
constexpr int kVr = 8, kVc = 16, kVdims = 256;
#endif
constexpr int kHeadDimAlign = 256;  // public contract invariant across backends (matches RDNA3 kVdims)
// a few tokens (a decode's, a verify's: fewer than kSmallTok) take small tiles - all 64 heads x 8 keys, 64 heads x 64
// dims, 4 x 4 a thread - for blocks enough to fill the GPU (the large ones gave one token ~5 blocks of scores, 2 of
// values); a tile changes no sum's order: the same bits. all 64 heads: a block decodes its keys once for all heads
// (kvload.h). scores' keys 8 a block: more blocks for a token's few keys
constexpr int kSmallHeads = 64, kSmallR = 4, kSmallC = 4, kSmallKeys = 8, kSmallDims = 64;
constexpr uint32_t kSmallTok = 16;
constexpr int kSmThreads = 256;  // the softmax's: a wave a (token, head)

typedef float f4 __attribute__((ext_vector_type(4)));


// a token's keys: the window's (positions pos - window + 1 .. pos, ring rows in ring_fmt) then its selected rows
// (ckv's, in ckv_fmt) - each read four values at a time as kvload.h reads them, the F32 their rounding gave
struct Keys {
  const uint8_t* ring;
  uint32_t ring_fmt;  // KV_FP8 (as a sequence keeps it) or KV_F32 (unpacked for a prompt's step)
  uint32_t slots;
  const int32_t* pos;
  uint32_t window;
  int32_t floor;  // no window key below it (a sequence's first position with the layer's state)
  const uint8_t* ckv;
  uint32_t ckv_fmt;
  const int32_t* ckv_pages;
  uint32_t ckv_page_shift;
  const int32_t* sel;
  const int32_t* n_sel;
  uint32_t sel_cap, hd, stride;  // stride: a score row's floats (the keys' bound, to a float4)
  uint64_t ring_bytes, ckv_bytes;  // a row's (kvfmt.h)

  __device__ uint32_t j0(uint32_t t) const {
    const int32_t j = pos[t] - (int32_t) window + 1;
    return j > floor ? (uint32_t) j : (uint32_t) floor;
  }
  __device__ uint32_t count(uint32_t t, uint32_t& nw) const {
    const int32_t p = pos[t];
    const uint32_t j = j0(t);
    nw = p >= (int32_t) j ? (uint32_t) (p - (int32_t) j + 1) : 0u;
    const int32_t ns = ckv ? n_sel[t] : 0;
    return nw + (ns > 0 ? (uint32_t) ns : 0u);
  }
  // key k's row and its format. F (every key F32): a row hd floats, computed - choosing between the two row sizes
  // per key makes the compiler read the chosen one from the arguments at every load
  template <bool F> __device__ const uint8_t* row(uint32_t t, uint32_t k, uint32_t nw, uint32_t& fmt) const {
    fmt = k < nw ? ring_fmt : ckv_fmt;
    const uint64_t rb = F ? (uint64_t) hd * sizeof(float) : ring_bytes, cb = F ? rb : ckv_bytes;
    if (k < nw) return ring + (uint64_t) ((j0(t) + k) % slots) * rb;
    const uint32_t c = (uint32_t) sel[(uint64_t) t * sel_cap + k - nw];
    const uint64_t prow = ckv_pages
                              ? (((uint64_t) (uint32_t) ckv_pages[c >> ckv_page_shift] << ckv_page_shift) +
                                 (c & ((1u << ckv_page_shift) - 1u)))
                              : (uint64_t) c;
    return ckv + prow * cb;
  }
  // F: every key F32 (the launch's, known when compiled): the loads plain, no format's branches
  template <bool F> __device__ kv::Raw fetch(const uint8_t* r, uint32_t fmt, uint32_t d) const {
    if constexpr (F) {  // (through f4: a 16-byte load - uint4's from a byte pointer split in two 8-byte ones)
      const f4 v = *(const f4*) ((const float*) r + d);
      return kv::Raw{__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]), __float_as_uint(v[3])};
    } else {
      return kv::fetch4(fmt, r, hd, d);
    }
  }
  template <bool F> __device__ f4 decode(uint32_t fmt, const kv::Raw& r) const {
    if constexpr (F) return f4{__uint_as_float(r.a), __uint_as_float(r.b), __uint_as_float(r.c), __uint_as_float(r.d)};
    else return kv::decode4(fmt, r);
  }
};

// a thread's R x C of a block's tile: R heads (a float4 group every 64 / (R / 4)) by C columns (a group every
// TW / (C / 4)) - acc[i][g] += a(head i) * b(group g), over the staged values in order
template <int HT, int R, int C, int TW>
__device__ inline void tile_sums(const float (*as)[HT + 4], const float (*bs)[TW + 4], int ty, int tx,
                                 f4 (&acc)[R][C / 4]) {
#pragma unroll
  for (int d = 0; d < kStep; d++) {
    f4 a[R / 4], b[C / 4];
    for (int i = 0; i < R / 4; i++) a[i] = *(const f4*) &as[d][ty * 4 + i * (HT / (R / 4))];
    for (int g = 0; g < C / 4; g++) b[g] = *(const f4*) &bs[d][tx * 4 + g * (TW / (C / 4))];
    for (int i = 0; i < R; i++) {
      const float av = a[i / 4][i % 4];
      for (int g = 0; g < C / 4; g++)
        acc[i][g] = __builtin_elementwise_fma(f4{av, av, av, av}, b[g], acc[i][g]);
    }
  }
}
__device__ inline int tile_head(int HT, int R, int ty, int i) { return ty * 4 + (i / 4) * (HT / (R / 4)) + i % 4; }

// s[t][h][k] = (sum over d ascending of q[t][h][d] key_k[d]) * scale: a block a token's 64 heads x SK keys, a
// thread SR x SC; each thread's rows' pointers once, the next stage's loads issued before this one's sums
template <int HT, int SR, int SC, int SK, bool F>
__device__ inline void scores_body(Keys K, uint32_t t, const float* __restrict__ qt, float scale,
                                   float* __restrict__ st) {
  constexpr int kSthreads = (HT / SR) * (SK / SC);
  constexpr int TX = SK / SC, G = SC / 4;
  constexpr int QL = HT * kStep / 4 / kSthreads, KL = SK * kStep / 4 / kSthreads;  // a thread's float4s
  static_assert(QL >= 1 && KL >= 1 && QL * kSthreads * 4 == HT * kStep, "whole float4s a thread");
  __shared__ __attribute__((aligned(16))) float qs[kStep][HT + 4], ks[kStep][SK + 4];
  const uint32_t h0 = blockIdx.y * HT, k0 = blockIdx.x * SK, hd = K.hd;
  uint32_t nw;
  const uint32_t n = K.count(t, nw);
  if (k0 >= n) return;  // the whole block
  const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
  const float* qp[QL];
  const uint8_t* kp[KL];
  uint32_t kf[KL];
  int qi[QL], qd[QL], ki[KL], kd[KL];  // a load's row and d in the stage
#pragma unroll
  for (int j = 0; j < QL; j++) {
    const int i = threadIdx.x + j * kSthreads;
    qi[j] = i / (kStep / 4), qd[j] = i % (kStep / 4) * 4;
    qp[j] = qt + (uint64_t) (h0 + qi[j]) * hd + qd[j];
  }
#pragma unroll
  for (int j = 0; j < KL; j++) {
    const int i = threadIdx.x + j * kSthreads;
    ki[j] = i / (kStep / 4), kd[j] = i % (kStep / 4) * 4;
    kp[j] = k0 + ki[j] < n ? K.row<F>(t, k0 + ki[j], nw, kf[j]) : nullptr;
  }
  f4 qn[QL];
  kv::Raw kn[KL];  // the keys' bytes in flight, decoded when staged
#pragma unroll
  for (int j = 0; j < QL; j++) qn[j] = *(const f4*) qp[j];
#pragma unroll
  for (int j = 0; j < KL; j++) kn[j] = kp[j] ? K.fetch<F>(kp[j], kf[j], kd[j]) : kv::Raw{};
  f4 acc[SR][G] = {};
  for (uint32_t d0 = 0; d0 < hd; d0 += kStep) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < QL; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) qs[qd[j] + e][qi[j]] = qn[j][e];
#pragma unroll
    for (int j = 0; j < KL; j++) {
      const f4 kj = kp[j] ? K.decode<F>(kf[j], kn[j]) : f4{};
#pragma unroll
      for (int e = 0; e < 4; e++) ks[kd[j] + e][ki[j]] = kj[e];
    }
    __syncthreads();
    if (d0 + kStep < hd) {
#pragma unroll
      for (int j = 0; j < QL; j++) qn[j] = *(const f4*) (qp[j] + d0 + kStep);
#pragma unroll
      for (int j = 0; j < KL; j++) kn[j] = kp[j] ? K.fetch<F>(kp[j], kf[j], kd[j] + d0 + kStep) : kv::Raw{};
    }
    tile_sums<HT, SR, SC, SK>(qs, ks, ty, tx, acc);
  }
  for (int i = 0; i < SR; i++)
    for (int g = 0; g < G; g++) {
      const uint32_t h = h0 + tile_head(HT, SR, ty, i), k = k0 + tx * 4 + g * (SK / G);
      if (k < n) *(f4*) (st + (uint64_t) h * K.stride + k) = acc[i][g] * scale;  // past n: padding
    }
}

template <int HT, int SR, int SC, int SK, bool F>
__global__ __launch_bounds__((HT / SR) * (SK / SC)) void scores_kernel(Keys K, const float* __restrict__ q,
                                                                      float scale, uint32_t heads,
                                                                      float* __restrict__ s) {
  const uint32_t t = blockIdx.z;
  scores_body<HT, SR, SC, SK, F>(K, t, q + (uint64_t) t * heads * K.hd, scale, s + (uint64_t) t * heads * K.stride);
}

// a row's softmax with the head's sink, a wave a (token, head): p = exp(s - m) in place, den[t][h] its sum + the
// sink's - lane-strided then a fixed tree (the max exact whatever the order)
__device__ inline void softmax_body(Keys K, uint32_t t, const float* __restrict__ sink, uint32_t heads,
                                    float* __restrict__ st, float* __restrict__ dent) {
  const uint32_t h = blockIdx.x * (kSmThreads / kWave) + threadIdx.x / kWave;
  const uint32_t lane = threadIdx.x % kWave;
  if (h >= heads) return;
  uint32_t nw;
  const uint32_t n = K.count(t, nw);
  float* r = st + (uint64_t) h * K.stride;
  const float sk = sink[h];
  float m = sk;
  for (uint32_t k = lane; k < n; k += kWave) m = fmaxf(m, r[k]);
  for (int off = kWave / 2; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, kWave));
  const bool neg_inf = (m == -INFINITY);
  float sum = 0;
  for (uint32_t k = lane; k < n; k += kWave) sum += (r[k] = neg_inf ? 0.0f : expf(r[k] - m));
  for (int off = kWave / 2; off > 0; off >>= 1) sum += __shfl_xor(sum, off, kWave);
  if (lane == 0) dent[h] = sum + (neg_inf ? 0.0f : expf(sk - m));
}

__global__ __launch_bounds__(kSmThreads) void softmax_kernel(Keys K, const float* __restrict__ sink, uint32_t heads,
                                                            float* __restrict__ s, float* __restrict__ den) {
  const uint32_t t = blockIdx.y;
  softmax_body(K, t, sink, heads, s + (uint64_t) t * heads * K.stride, den + (uint64_t) t * heads);
}

// o[t][h][d] = (sum over the keys in order of p[t][h][k] key_k[d]) / den[t][h]: a block a token's 64 heads x VD
// dims, a thread VR x VC, the keys kStep a stage (past n zeros: 0 x 0, the sums' bits unchanged); the next stage's
// loads issued before this one's sums
template <int HT, int VR, int VC, int VD, bool F>
__device__ inline void values_body(Keys K, uint32_t t, const float* __restrict__ pt, const float* __restrict__ dent,
                                   float* __restrict__ ot) {
  constexpr int kVthreads = (HT / VR) * (VD / VC);
  constexpr int TX = VD / VC, G = VC / 4;
  constexpr int PL = HT * kStep / 4 / kVthreads, VL = kStep * VD / 4 / kVthreads;  // a thread's float4s
  static_assert(PL >= 1 && VL >= 1 && PL * kVthreads * 4 == HT * kStep, "whole float4s a thread");
  __shared__ __attribute__((aligned(16))) float ps[kStep][HT + 4], vs[kStep][VD + 4];
  const uint32_t h0 = blockIdx.y * HT, d0 = blockIdx.x * VD, hd = K.hd;
  uint32_t nw;
  const uint32_t n = K.count(t, nw);
  const int tx = threadIdx.x % TX, ty = threadIdx.x / TX;
  int ph[PL], pk[PL], vk[VL], vd[VL];  // a load's head and key (p's), key and d (the values')
#pragma unroll
  for (int j = 0; j < PL; j++) {
    const int i = threadIdx.x + j * kVthreads;
    ph[j] = i / (kStep / 4), pk[j] = i % (kStep / 4) * 4;
  }
#pragma unroll
  for (int j = 0; j < VL; j++) {
    const int i = threadIdx.x + j * kVthreads;
    vk[j] = i / (VD / 4), vd[j] = i % (VD / 4) * 4;
  }
  const float* pr = pt + (uint64_t) h0 * K.stride;
  f4 pn[PL];
  kv::Raw vn[VL];  // the values' bytes in flight, decoded when staged
  uint32_t vf[VL];
  const auto load = [&](uint32_t k0) {
#pragma unroll
    for (int j = 0; j < PL; j++) {
      if (k0 + pk[j] + 4u <= n) {
        pn[j] = *(const f4*) (pr + (uint64_t) ph[j] * K.stride + k0 + pk[j]);
      } else {
        f4 x = {};
#pragma unroll
        for (int e = 0; e < 4; e++)
          if (k0 + pk[j] + e < n) x[e] = pr[(uint64_t) ph[j] * K.stride + k0 + pk[j] + e];
        pn[j] = x;
      }
    }
#pragma unroll
    for (int j = 0; j < VL; j++) {
      vf[j] = KV_F32;  // (past n: zeros)
      vn[j] = k0 + vk[j] < n ? K.fetch<F>(K.row<F>(t, k0 + vk[j], nw, vf[j]), vf[j], d0 + vd[j]) : kv::Raw{};
    }
  };
  load(0);
  f4 acc[VR][G] = {};
  for (uint32_t k0 = 0; k0 < n; k0 += kStep) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < PL; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) ps[pk[j] + e][ph[j]] = pn[j][e];
#pragma unroll
    for (int j = 0; j < VL; j++) *(f4*) &vs[vk[j]][vd[j]] = K.decode<F>(vf[j], vn[j]);
    __syncthreads();
    if (k0 + kStep < n) load(k0 + kStep);
    tile_sums<HT, VR, VC, VD>(ps, vs, ty, tx, acc);
  }
  for (int i = 0; i < VR; i++) {
    const uint32_t h = h0 + tile_head(HT, VR, ty, i);
    const float dn = dent[h];
    float* orow = ot + (uint64_t) h * hd + d0 + tx * 4;
    for (int g = 0; g < G; g++) *(f4*) (orow + g * (VD / G)) = acc[i][g] / dn;
  }
}

template <int HT, int VR, int VC, int VD, bool F>
__global__ __launch_bounds__((HT / VR) * (VD / VC)) void values_kernel(Keys K, const float* __restrict__ p,
                                                                      const float* __restrict__ den, uint32_t heads,
                                                                      float* __restrict__ o) {
  const uint32_t t = blockIdx.z;
  values_body<HT, VR, VC, VD, F>(K, t, p + (uint64_t) t * heads * K.stride, den + (uint64_t) t * heads,
                                 o + (uint64_t) t * heads * K.hd);
}

// a launch's three kernels: small tiles for a few tokens, the large ones else; F every key F32
template <bool F>
bool launch(const Keys& K, const float* q, const float* sink, float scale, uint32_t heads, uint32_t head_dim,
            uint32_t keys, uint32_t n_tok, float* scores, float* den, float* o, hipStream_t ss) {
  if (n_tok < kSmallTok) {
    constexpr int ST = (kSmallHeads / kSmallR) * (kSmallKeys / kSmallC);
    constexpr int VT = (kSmallHeads / kSmallR) * (kSmallDims / kSmallC);
    scores_kernel<kSmallHeads, kSmallR, kSmallC, kSmallKeys, F>
        <<<dim3((keys + kSmallKeys - 1) / kSmallKeys, heads / kSmallHeads, n_tok), ST, 0, ss>>>(K, q, scale, heads,
                                                                                                scores);
    if (!ok()) return false;
    softmax_kernel<<<dim3((heads + kSmThreads / kWave - 1) / (kSmThreads / kWave), n_tok), kSmThreads, 0, ss>>>(
        K, sink, heads, scores, den);
    if (!ok()) return false;
    values_kernel<kSmallHeads, kSmallR, kSmallC, kSmallDims, F>
        <<<dim3(head_dim / kSmallDims, heads / kSmallHeads, n_tok), VT, 0, ss>>>(K, scores, den, heads, o);
    return ok();
  }
  constexpr int ST = (kHeads / kSr) * (kSkeys / kSc), VT = (kHeads / kVr) * (kVdims / kVc);
  const uint32_t ht = heads / kHeads;
  scores_kernel<kHeads, kSr, kSc, kSkeys, F><<<dim3((keys + kSkeys - 1) / kSkeys, ht, n_tok), ST, 0, ss>>>(
      K, q, scale, heads, scores);
  if (!ok()) return false;
  softmax_kernel<<<dim3((heads + kSmThreads / kWave - 1) / (kSmThreads / kWave), n_tok), kSmThreads, 0, ss>>>(
      K, sink, heads, scores, den);
  if (!ok()) return false;
  values_kernel<kHeads, kVr, kVc, kVdims, F><<<dim3(head_dim / kVdims, ht, n_tok), VT, 0, ss>>>(K, scores, den,
                                                                                               heads, o);
  return ok();
}


inline bool run(const float* q, const void* ring, uint32_t ring_fmt, uint32_t slots,
                                const int32_t* pos, uint32_t window, int32_t floor, const void* ckv, uint32_t ckv_fmt,
                                const int32_t* sel, const int32_t* n_sel, uint32_t sel_cap, uint32_t max_sel,
                                const float* sink, float scale, uint32_t heads, uint32_t head_dim, uint32_t n_tok,
                                float* scores, float* o, void* stream, const int32_t* ckv_pages = nullptr,
                                uint32_t ckv_page_shift = 0) {
  if (!q || !ring || !pos || !sink || !o || !std::isfinite(scale) || !(scale > 0.0f) || !window ||
      window > OPS_MAX_WINDOW || slots < window || sel_cap > OPS_MAX_SELECT || max_sel > sel_cap || !heads ||
      heads % kHeads || heads / kSmallHeads > launches::kMaxGridY || !head_dim || head_dim % kHeadDimAlign ||
      head_dim % kStep || !n_tok || n_tok > launches::kMaxGridY || !scores ||
      (ckv && (!sel || !n_sel)) || floor < 0 || ckv_fmt > KV_FP4_POW2 || head_dim % kv_block((KvFmt) ckv_fmt) ||
      (ring_fmt != KV_FP8 && ring_fmt != KV_F32) || head_dim % kv_block((KvFmt) ring_fmt))
    return false;
  const uint32_t keys = window + (ckv ? max_sel : 0);
  const Keys K{(const uint8_t*) ring, ring_fmt, slots, pos, window, floor, (const uint8_t*) ckv, ckv_fmt, ckv_pages,
               ckv_page_shift, sel, n_sel, sel_cap, head_dim, OPS_ATTN_ROW(keys),
               kv_row_bytes((KvFmt) ring_fmt, head_dim), kv_row_bytes((KvFmt) ckv_fmt, head_dim)};
  float* den = scores + (uint64_t) n_tok * heads * K.stride;
  if (ring_fmt == KV_F32 && (!ckv || ckv_fmt == KV_F32))
    return launch<true>(K, q, sink, scale, heads, head_dim, keys, n_tok, scores, den, o, st(stream));
  return launch<false>(K, q, sink, scale, heads, head_dim, keys, n_tok, scores, den, o, st(stream));
}

// Multi-sequence batched latent decode/verify: flattens up to kSmallTok (16) tokens across independent sequences
// into one scores + softmax + values launch triple, bit-exact with run().
struct Ds4Tok {
  const float* q;
  const uint8_t* ring;
  const uint8_t* ckv;
  const int32_t *pos, *sel, *n_sel, *ckv_pages;
  float* o;
  uint32_t ring_fmt, ckv_fmt, sel_cap;
  int32_t floor;
  uint64_t ring_bytes, ckv_bytes;
};

template <uint32_t N>
struct Ds4Batch {
  Ds4Tok t[N];
};

__device__ inline Keys keys_for(const Ds4Tok& tk, uint32_t slots, uint32_t window, uint32_t hd, uint32_t stride,
                                uint32_t ckv_page_shift) {
  return Keys{tk.ring, tk.ring_fmt, slots, tk.pos, window, tk.floor, tk.ckv, tk.ckv_fmt, tk.ckv_pages, ckv_page_shift,
              tk.sel, tk.n_sel, tk.sel_cap, hd, stride, tk.ring_bytes, tk.ckv_bytes};
}

template <int HT, int SR, int SC, int SK, bool F, uint32_t N>
__global__ __launch_bounds__((HT / SR) * (SK / SC)) void scores_many_kernel(
    Ds4Batch<N> b, uint32_t slots, uint32_t window, uint32_t hd, uint32_t stride, uint32_t ckv_page_shift,
    float scale, uint32_t heads, float* __restrict__ s) {
  const uint32_t ti = blockIdx.z;
  const Ds4Tok& tk = b.t[ti];
  scores_body<HT, SR, SC, SK, F>(keys_for(tk, slots, window, hd, stride, ckv_page_shift), 0, tk.q, scale,
                                 s + (uint64_t) ti * heads * stride);
}

template <uint32_t N>
__global__ __launch_bounds__(kSmThreads) void softmax_many_kernel(
    Ds4Batch<N> b, uint32_t slots, uint32_t window, uint32_t hd, uint32_t stride, const float* __restrict__ sink,
    uint32_t heads, float* __restrict__ s, float* __restrict__ den) {
  const uint32_t ti = blockIdx.y;
  const Ds4Tok& tk = b.t[ti];
  softmax_body(keys_for(tk, slots, window, hd, stride, 0), 0, sink, heads, s + (uint64_t) ti * heads * stride,
               den + (uint64_t) ti * heads);
}

template <int HT, int VR, int VC, int VD, bool F, uint32_t N>
__global__ __launch_bounds__((HT / VR) * (VD / VC)) void values_many_kernel(
    Ds4Batch<N> b, uint32_t slots, uint32_t window, uint32_t hd, uint32_t stride, uint32_t ckv_page_shift,
    const float* __restrict__ p, const float* __restrict__ den, uint32_t heads) {
  const uint32_t ti = blockIdx.z;
  const Ds4Tok& tk = b.t[ti];
  values_body<HT, VR, VC, VD, F>(keys_for(tk, slots, window, hd, stride, ckv_page_shift), 0,
                                 p + (uint64_t) ti * heads * stride, den + (uint64_t) ti * heads, tk.o);
}

constexpr uint32_t kManyMax = 16;

template <bool F, uint32_t N>
inline bool launch_many(const Ds4Tok* toks, uint32_t nt, const AttnCoreDesc& d, const float* sink, uint32_t keys,
                        uint32_t stride, uint32_t ckv_page_shift, float* scores, hipStream_t ss) {
  Ds4Batch<N> b{};
  for (uint32_t i = 0; i < nt; i++) b.t[i] = toks[i];
  float* den = scores + (uint64_t) nt * d.heads * stride;
  constexpr int ST = (kSmallHeads / kSmallR) * (kSmallKeys / kSmallC);
  constexpr int VT = (kSmallHeads / kSmallR) * (kSmallDims / kSmallC);
  scores_many_kernel<kSmallHeads, kSmallR, kSmallC, kSmallKeys, F, N>
      <<<dim3((keys + kSmallKeys - 1) / kSmallKeys, d.heads / kSmallHeads, nt), ST, 0, ss>>>(
          b, d.slots, d.window, d.dk, stride, ckv_page_shift, d.scaling, d.heads, scores);
  if (!ok()) return false;
  softmax_many_kernel<N><<<dim3((d.heads + kSmThreads / kWave - 1) / (kSmThreads / kWave), nt), kSmThreads, 0, ss>>>(
      b, d.slots, d.window, d.dk, stride, sink, d.heads, scores, den);
  if (!ok()) return false;
  values_many_kernel<kSmallHeads, kSmallR, kSmallC, kSmallDims, F, N>
      <<<dim3(d.dk / kSmallDims, d.heads / kSmallHeads, nt), VT, 0, ss>>>(
          b, d.slots, d.window, d.dk, stride, ckv_page_shift, scores, den, d.heads);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scores,
                     uint64_t scratch_bytes, hipStream_t ss) {
  if (!scores) return false;
  const float* sink = steps[0].sink;
  const uint32_t ckv_page_shift = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  bool any_ckv = false;
  for (uint32_t i = 0; i < n_steps; i++) any_ckv |= steps[i].keys.rows != nullptr;
  const uint32_t keys = d.window + (any_ckv ? d.max_sel : 0);
  const uint32_t stride = OPS_ATTN_ROW(keys);
  const uint64_t per_tok = (uint64_t) d.heads * (stride + 1) * sizeof(float);
  uint32_t cap = per_tok ? (uint32_t) (scratch_bytes / per_tok) : 0;
  if (cap > kManyMax) cap = kManyMax;
  if (!cap) return false;

  Ds4Tok buf[kManyMax];
  uint32_t m = 0;
  bool all_f32 = true;
  auto flush = [&]() -> bool {
    if (!m) return true;
    const bool r = all_f32 ? (m <= 8 ? launch_many<true, 8>(buf, m, d, sink, keys, stride, ckv_page_shift, scores, ss)
                                     : launch_many<true, kManyMax>(buf, m, d, sink, keys, stride, ckv_page_shift,
                                                                   scores, ss))
                           : (m <= 8 ? launch_many<false, 8>(buf, m, d, sink, keys, stride, ckv_page_shift, scores, ss)
                                     : launch_many<false, kManyMax>(buf, m, d, sink, keys, stride, ckv_page_shift,
                                                                    scores, ss));
    m = 0, all_f32 = true;
    return r;
  };
  for (uint32_t i = 0; i < n_steps; i++) {
    const AttnStep& stp = steps[i];
    const AttnKeys& k = stp.keys;
    const uint32_t rfmt = k.k_wide ? KV_F32 : KV_FP8;
    const uint32_t cfmt = k.rows_wide || d.s_rows == ATTN_ROWS_F32 ? KV_F32 : KV_FP4_E4M3;
    const uint64_t rb = kv_row_bytes((KvFmt) rfmt, d.dk), cb = kv_row_bytes((KvFmt) cfmt, d.dk);
    const bool tok_f32 = rfmt == KV_F32 && (!k.rows || cfmt == KV_F32);
    for (uint32_t t = 0; t < stp.n_tok; t++) {
      if (m == cap && !flush()) return false;
      buf[m++] = {stp.q + (uint64_t) t * d.heads * d.dk,
                  (const uint8_t*) k.k,
                  (const uint8_t*) k.rows,
                  stp.pos + t,
                  k.rows ? k.sel + (uint64_t) t * k.stride : nullptr,
                  k.rows ? k.npick + t : nullptr,
                  k.rows && !k.rows_wide ? k.block_table : nullptr,
                  stp.out + (uint64_t) t * d.heads * d.dk,
                  rfmt,
                  cfmt,
                  k.rows ? k.stride : 0,
                  k.floor,
                  rb,
                  cb};
      all_f32 &= tok_f32;
    }
  }
  return flush();
}

}  // namespace attn_ds4
