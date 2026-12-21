// Mistral 5 DSA (Sparse MQA Attention + 4-Head FP8 Lightning Indexer) kernels (include/osmos/gpu/m5_ops.h):
//   - m5_dsa_kv_store: paged FP8 (528 B/tok) & BF16 (1024 B/tok) KV store
//   - m5_dsa_ix_k_store / m5_dsa_ix_q_prep / m5_dsa_ix_select: 4-head FP8 indexer + O(N) radix top-2048 selection
//   - m5_dsa_attn: split-K deterministic FP32 sparse MQA attention (HQ=16, HKV=1, HD=256, NoPE)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "port.h"
#include "round.h"
#include "select.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kFp8RowBytes = 528u;
constexpr uint32_t kBf16RowBytes = 1024u;
constexpr uint32_t kQ4RowBytes = 288u;
constexpr uint32_t kIxRowBytes = 132u;
constexpr float kIxAmaxFloor = 1e-10f;

constexpr uint32_t kv_fmt_row_bytes(int fmt) {
  return fmt == M5_KV_FP8 ? kFp8RowBytes : (fmt == M5_KV_Q4_0 ? kQ4RowBytes : kBf16RowBytes);
}

// Upward power-of-two UE8M0 scale matching indexer.py:_ue8m0_scale_from_amax & sparse_mqa_fp8_cache.py
__device__ inline void ue8m0_from_amax(float amax, float amax_floor, float* scale_out, float* qscale_out) {
  const float a = fmaxf(amax, amax_floor);
  const float raw = a * (1.0f / rnd::kFp8Max);
  const uint32_t sbits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
  const float sc = __uint_as_float(sbits);
  *scale_out = sc;
  *qscale_out = sc == 0.0f ? 0.0f : (1.0f / sc);
}

__device__ inline uint8_t f32_to_e4m3_byte(float x) {
  const float clamped = fminf(fmaxf(x, -rnd::kFp8Max), rnd::kFp8Max);
  return (uint8_t) rnd::e4m3_code(rnd::e4m3(clamped));
}

__device__ inline uint16_t f32_to_bf16_u16(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t) (u >> 16);
}

__device__ inline float bf16_u16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ inline uint64_t paged_off(const int32_t* const* pages, uint32_t seq, uint32_t pos, uint32_t page_shift,
                                     uint64_t page_stride, uint32_t row_bytes) {
  const uint32_t mask = (1u << page_shift) - 1u;
  const uint32_t pg = (uint32_t) pages[seq][pos >> page_shift];
  return (uint64_t) pg * page_stride + (uint64_t) (pos & mask) * row_bytes;
}

// ---- Paged KV Store (FP8 528 B/tok or BF16 1024 B/tok) ----

// 1 block (128 threads) per token; 4 groups of 128 values (K[0..127], K[128..255], V[0..127], V[128..255])
__global__ __launch_bounds__(128) void dsa_kv_store_fp8_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                               const int32_t* const* pages, uint32_t page_shift,
                                                               uint64_t page_stride, uint8_t* kv_base, const float* k,
                                                               const float* v) {
  __shared__ float lds[4];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  uint8_t* row = kv_base + paged_off(pages, seq_of[t], pos_of[t], page_shift, page_stride, kFp8RowBytes);
  float* scales = (float*) (row + 512u);

  const float* srcs[2] = {k + (uint64_t) t * 256u, v + (uint64_t) t * 256u};
  for (uint32_t part = 0; part < 2u; part++) {
    for (uint32_t g = 0; g < 2u; g++) {
      const float val = srcs[part][g * 128u + tid];
      const float wm = rnd::wave_amax(fabsf(val));
      if (lane == 0u) lds[wave] = wm;
      __syncthreads();
      const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
      float sc, qsc;
      ue8m0_from_amax(amax, 0.0f, &sc, &qsc);
      row[part * 256u + g * 128u + tid] = f32_to_e4m3_byte(val * qsc);
      if (tid == 0u) scales[part * 2u + g] = sc;
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(256) void dsa_kv_store_bf16_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                                const int32_t* const* pages, uint32_t page_shift,
                                                                uint64_t page_stride, uint8_t* kv_base, const float* k,
                                                                const float* v) {
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  uint16_t* row = (uint16_t*) (kv_base + paged_off(pages, seq_of[t], pos_of[t], page_shift, page_stride, kBf16RowBytes));
  row[tid] = f32_to_bf16_u16(k[(uint64_t) t * 256u + tid]);
  row[256u + tid] = f32_to_bf16_u16(v[(uint64_t) t * 256u + tid]);
}

// Planar ggml Q4_0 paged KV store (288 B/tok, 16-byte aligned): 8 warps = 8 blocks of 32 dims, zero LDS, zero syncs
__global__ __launch_bounds__(256) void dsa_kv_store_q4_0_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                                const int32_t* const* pages, uint32_t page_shift,
                                                                uint64_t page_stride, uint8_t* kv_base, const float* k,
                                                                const float* v) {
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const uint32_t blk = tid >> 5, lane = tid & 31u;
  uint8_t* row = kv_base + paged_off(pages, seq_of[t], pos_of[t], page_shift, page_stride, kQ4RowBytes);
  _Float16* scales = (_Float16*) (row + 256u);
  const float* srcs[2] = {k + (uint64_t) t * 256u, v + (uint64_t) t * 256u};
#pragma unroll
  for (uint32_t part = 0u; part < 2u; part++) {
    const float x = srcs[part][blk * 32u + lane];
    float amax = fabsf(x), vmax = x;
    uint32_t win = lane;
    int has_nan = isnan(x) ? 1 : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float oa = osmos_shfl_xor_f(amax, off);
      const float ov = osmos_shfl_xor_f(vmax, off);
      const uint32_t ow = osmos_shfl_xor_u32(win, off);
      has_nan |= __shfl_xor(has_nan, off, 32);
      if (oa > amax || (oa == amax && ow < win)) amax = oa, vmax = ov, win = ow;
    }
    const _Float16 dh = has_nan ? (_Float16) NAN : (_Float16) (vmax / -8.0f);
    const float d = (float) dh;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int qi = (int) floorf(x * id + 8.5f);
    qi = qi < 0 ? 0 : (qi > 15 ? 15 : qi);
    const int qi_hi = __shfl_xor(qi, 1, 32);
    if ((lane & 1u) == 0u) row[part * 128u + blk * 16u + (lane >> 1)] = (uint8_t) (qi | (qi_hi << 4));
    if (lane == 0u) scales[part * 8u + blk] = dh;
  }
}

// ---- Indexer K LayerNorm + BF16 round + FP8 UE8M0 paged store (132 B/tok) ----

__global__ __launch_bounds__(128) void dsa_ix_k_store_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                             const int32_t* const* pages, uint32_t page_shift,
                                                             uint64_t page_stride, uint8_t* ix_base,
                                                             const float* ik_raw, const float* kw, const float* kb,
                                                             float eps) {
  __shared__ float lds[128];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float x = ik_raw[(uint64_t) t * 128u + tid];
  const float mean = block_sum<128>(x, lds) * (1.0f / 128.0f);
  const float diff = x - mean;
  const float var = block_sum<128>(diff * diff, lds) * (1.0f / 128.0f);
  const float normed = rnd::bf16_round(fmaf(diff * rsqrtf(var + eps), kw[tid], kb[tid]));

  // amax over 128 threads
  const float wm = rnd::wave_amax(fabsf(normed));
  if ((tid & 31u) == 0u) lds[tid >> 5] = wm;
  __syncthreads();
  const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
  float sc, qsc;
  ue8m0_from_amax(amax, kIxAmaxFloor, &sc, &qsc);

  uint8_t* row = ix_base + paged_off(pages, seq_of[t], pos_of[t], page_shift, page_stride, kIxRowBytes);
  row[tid] = f32_to_e4m3_byte(normed * qsc);
  if (tid == 0u) *(float*) (row + 128u) = sc;
}

// ---- Indexer Q FP8 UE8M0 quant -> dequantized Q + scaled weights ----

__global__ __launch_bounds__(128) void dsa_ix_q_prep_kernel(const float* iq_raw, const float* iw_raw, uint32_t H,
                                                            float w_scale, float* iq_deq, float* iw_scaled) {
  __shared__ float lds[4];
  const uint32_t t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
  const uint64_t base = ((uint64_t) t * H + h) * 128u;
  const float v = iq_raw[base + tid];
  const float wm = rnd::wave_amax(fabsf(v));
  if ((tid & 31u) == 0u) lds[tid >> 5] = wm;
  __syncthreads();
  const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
  float sc, qsc;
  ue8m0_from_amax(amax, kIxAmaxFloor, &sc, &qsc);
  iq_deq[base + tid] = rnd::e4m3_value_finite(f32_to_e4m3_byte(v * qsc)) * sc;
  if (tid == 0u) iw_scaled[(uint64_t) t * H + h] = iw_raw[(uint64_t) t * H + h] * w_scale;
}

// ---- Indexer Score (Tiled WMMA Prefill + Register-Resident Persistent Decode) + select.h Top-K ----

constexpr uint32_t kIxDecThreads = 256u;  // 8 warps = 8 keys per tile step
constexpr uint32_t kIxDecMaxBlks = 160u;  // saturates GPU DRAM without redundant Q reload
constexpr uint32_t kIxDecGrp = 4u;        // grouped same-seq decode verify tokens sharing 1 key pass
constexpr uint32_t kIxMaxChunkK = 2048u;

// Exact FP8 E4M3FN byte -> IEEE 754 FP16 (all 256 codes 0-ULP exact with (_Float16)rnd::e4m3_value_finite(c))
__device__ inline _Float16 e4m3_to_f16(uint32_t c) {
  constexpr uint16_t kSub[8] = {0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u};
  const uint32_t mag = c & 0x7Fu;
  const uint16_t bits = (uint16_t) (((c & 0x80u) << 8) | (mag >= 8u ? ((mag << 7) + 0x2000u) : kSub[mag]));
  return __builtin_bit_cast(_Float16, bits);
}

__device__ inline uint32_t flt_to_ord(float v) {
  if (isnan(v)) return 0u;
  const float cv = (v == 0.0f) ? 0.0f : v;
  const uint32_t u = __float_as_uint(cv);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Pack iq_deq[t, h, 128] -> unscaled exact _Float16 q_f16[h, t, 128] (head-major) + w_eff[t, h] = iw_scaled * q_sc
__global__ __launch_bounds__(128) void dsa_ix_q_pack_f16_kernel(const float* iq_deq, const float* iw_scaled, uint32_t H,
                                                                _Float16* q_f16, float* w_eff) {
  __shared__ float lds[4];
  const uint32_t t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
  const uint64_t base = ((uint64_t) t * H + h) * 128u;
  const float v = iq_deq[base + tid];
  const float wm = rnd::wave_amax(fabsf(v));
  if ((tid & 31u) == 0u) lds[tid >> 5] = wm;
  __syncthreads();
  const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
  float sc = 0.0f, qsc = 0.0f;
  if (amax > 0.0f) ue8m0_from_amax(amax, 0.0f, &sc, &qsc);
  q_f16[((uint64_t) h * gridDim.y + t) * 128u + tid] = (_Float16) (v * qsc);
  if (tid == 0u) w_eff[(uint64_t) t * H + h] = iw_scaled[(uint64_t) t * H + h] * sc;
}

// Tiled WMMA prefill indexer (read=true): 64 tokens x 64 keys per block (8 warps = 2x4, 32x16 per warp).
// Static LDS = 35.0 KB (<= 48 KB); exact FP8->FP16 inputs, FP32 WMMA accumulate, 0-ULP split & batch invariant!
constexpr uint32_t kWmTok = 64u, kWmKeys = 64u, kWmPad = 8u, kWmRow = 128u + kWmPad;
__global__ __launch_bounds__(256) void dsa_ix_score_wmma_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                                const int32_t* const* pages, uint32_t page_shift,
                                                                uint64_t page_stride, const uint8_t* ix_base,
                                                                const _Float16* q_f16, const float* w_eff,
                                                                uint32_t n_tokens, uint32_t H, uint32_t topk,
                                                                uint32_t max_ctx, float* scores) {
  __shared__ __attribute__((aligned(32))) _Float16 sh_k[kWmKeys * kWmRow];
  __shared__ __attribute__((aligned(32))) _Float16 sh_q[kWmTok * kWmRow];
  __shared__ float sh_ks[kWmKeys];
  __shared__ float sh_weff[kWmTok];
  __shared__ uint32_t sh_seq[kWmTok];
  __shared__ uint32_t sh_nctx[kWmTok];

  const uint32_t t0 = blockIdx.y * kWmTok, g0 = blockIdx.x * kWmKeys;
  const uint32_t nt = n_tokens - t0 < kWmTok ? n_tokens - t0 : kWmTok;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t wm = warp >> 2, wn = warp & 3u;

  if (tid < kWmTok) {
    sh_seq[tid] = tid < nt ? seq_of[t0 + tid] : 0u;
    sh_nctx[tid] = tid < nt ? (pos_of[t0 + tid] + 1u) : 0u;
  }
  __syncthreads();

  // Walk unique sequences present in [t0, t0 + nt) (1 pass for single-seq, handles batched multi-seq 0-ULP exact!)
  uint64_t rem = (nt == 64u) ? ~0ull : ((1ull << nt) - 1ull);
  while (rem) {
    const uint32_t first = (uint32_t) __ffsll((long long) rem) - 1u;
    const uint32_t seq = sh_seq[first];
    uint64_t mask = 0ull;
    uint32_t most = 0u;
    for (uint32_t t = first; t < nt; t++) {
      if (((rem >> t) & 1ull) && sh_seq[t] == seq) {
        mask |= (1ull << t);
        const uint32_t nc = sh_nctx[t];
        if (nc > topk && nc > most) most = nc;
      }
    }
    rem &= ~mask;
    if (g0 >= most) continue;

    const uint32_t ng = most - g0 < kWmKeys ? most - g0 : kWmKeys;
    const int32_t* pg_tbl = pages[seq];
    const uint32_t pg_mask = (1u << page_shift) - 1u;
    for (uint32_t r = warp; r < kWmKeys; r += 8u) {
      _Float16* dst = sh_k + r * kWmRow + lane * 4u;
      if (r < ng) {
        const uint32_t pos = g0 + r;
        const uint8_t* row = ix_base + (uint64_t) (uint32_t) pg_tbl[pos >> page_shift] * page_stride +
                             (uint64_t) (pos & pg_mask) * kIxRowBytes;
        uint32_t k4;
        __builtin_memcpy(&k4, row + lane * 4u, 4);
        dst[0] = e4m3_to_f16(k4 & 0xFFu);
        dst[1] = e4m3_to_f16((k4 >> 8) & 0xFFu);
        dst[2] = e4m3_to_f16((k4 >> 16) & 0xFFu);
        dst[3] = e4m3_to_f16(k4 >> 24);
        if (lane == 0u) sh_ks[r] = *(const float*) (row + 128u);
      } else {
        dst[0] = (_Float16) 0.0f;
        dst[1] = (_Float16) 0.0f;
        dst[2] = (_Float16) 0.0f;
        dst[3] = (_Float16) 0.0f;
        if (lane == 0u) sh_ks[r] = 0.0f;
      }
    }

    osmos_f8 sc[2] = {};
    for (uint32_t h = 0u; h < H; h++) {
      __syncthreads();
      if (tid < kWmTok) sh_weff[tid] = tid < nt ? w_eff[(uint64_t) (t0 + tid) * H + h] : 0.0f;
      const _Float16* qh_src = q_f16 + ((uint64_t) h * n_tokens + t0) * 128u;
      for (uint32_t r = warp; r < kWmTok; r += 8u) {
        uint2* dst2 = (uint2*) (sh_q + r * kWmRow + lane * 4u);
        *dst2 = r < nt ? *(const uint2*) (qh_src + (uint64_t) r * 128u + lane * 4u) : make_uint2(0u, 0u);
      }
      __syncthreads();

      osmos_f8 acc[2] = {};
#pragma unroll 2
      for (uint32_t kc = 0u; kc < 8u; kc++) {
        const osmos_fa a0 = osmos_load_a(sh_q + (wm * 32u + 0u) * kWmRow + kc * 16u, kWmRow);
        const osmos_fa a1 = osmos_load_a(sh_q + (wm * 32u + 16u) * kWmRow + kc * 16u, kWmRow);
        const osmos_fb b0 = osmos_load_b_s(sh_k + (wn * 16u) * kWmRow + kc * 16u, kWmRow);
        acc[0] = osmos_mma(a0, b0, acc[0]);
        acc[1] = osmos_mma(a1, b0, acc[1]);
      }
#pragma unroll
      for (int rm = 0; rm < 2; rm++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float wh = sh_weff[wm * 32u + (uint32_t) rm * 16u + (uint32_t) osmos_acc_row(j)];
          sc[rm][j] = fmaf(wh, fmaxf(acc[rm][j], 0.0f), sc[rm][j]);
        }
      }
    }

#pragma unroll
    for (int rm = 0; rm < 2; rm++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t r = wm * 32u + (uint32_t) rm * 16u + (uint32_t) osmos_acc_row(j);
        const uint32_t c = wn * 16u + (uint32_t) osmos_acc_col(j);
        const uint32_t g = g0 + c;
        if (r < nt && ((mask >> r) & 1ull) && sh_nctx[r] > topk && g < sh_nctx[r]) {
          scores[(uint64_t) (t0 + r) * max_ctx + g] = sc[rm][j] * sh_ks[c];
        }
      }
    }
    if (rem) __syncthreads();
  }
}

// Persistent register-resident decode indexer (read=false, 1 token/row): zero LDS, zero syncs, 0-ULP bit-exact!
template <uint32_t MAXH>
__global__ __launch_bounds__(kIxDecThreads) void dsa_ix_score_dec1_kernel(
    const uint32_t* seq_of, const uint32_t* pos_of, const int32_t* const* pages, uint32_t page_shift,
    uint64_t page_stride, const uint8_t* ix_base, const float* iq_deq, const float* iw_scaled, uint32_t H,
    uint32_t topk, uint32_t max_ctx, float* scores) {
  const uint32_t t = blockIdx.y;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) return;
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t n_tiles = (n_ctx + 7u) >> 3;
  const uint32_t per = (n_tiles + gridDim.x - 1u) / gridDim.x;
  const uint32_t t_lo = blockIdx.x * per;
  if (t_lo >= n_tiles) return;
  const uint32_t t_hi = t_lo + per < n_tiles ? t_lo + per : n_tiles;

  float qreg[MAXH][4];
  float wreg[MAXH];
#pragma unroll
  for (uint32_t h = 0u; h < MAXH; h++) {
    if (MAXH == 4u || h < H) {
      const float4 qv = *(const float4*) (iq_deq + ((uint64_t) t * H + h) * 128u + lane * 4u);
      qreg[h][0] = qv.x, qreg[h][1] = qv.y, qreg[h][2] = qv.z, qreg[h][3] = qv.w;
      wreg[h] = iw_scaled[(uint64_t) t * H + h];
    }
  }

  const int32_t* pg_tbl = pages[seq_of[t]];
  const uint32_t pg_mask = (1u << page_shift) - 1u;
  float* out = scores + (uint64_t) t * max_ctx;

  for (uint32_t tile = t_lo; tile < t_hi; tile++) {
    const uint32_t j = tile * 8u + warp;
    if (j >= n_ctx) break;
    const uint8_t* row = ix_base + (uint64_t) (uint32_t) pg_tbl[j >> page_shift] * page_stride +
                         (uint64_t) (j & pg_mask) * kIxRowBytes;
    uint32_t k4;
    __builtin_memcpy(&k4, row + lane * 4u, 4);
    const float ks = *(const float*) (row + 128u);
    const float kv0 = rnd::e4m3_value_finite(k4 & 0xFFu) * ks;
    const float kv1 = rnd::e4m3_value_finite((k4 >> 8) & 0xFFu) * ks;
    const float kv2 = rnd::e4m3_value_finite((k4 >> 16) & 0xFFu) * ks;
    const float kv3 = rnd::e4m3_value_finite(k4 >> 24) * ks;

    float total = 0.0f;
#pragma unroll
    for (uint32_t h = 0u; h < MAXH; h++) {
      if (MAXH == 4u || h < H) {
        float d = fmaf(qreg[h][0], kv0, fmaf(qreg[h][1], kv1, fmaf(qreg[h][2], kv2, qreg[h][3] * kv3)));
        for (int off = 16; off > 0; off >>= 1) d += osmos_shfl_xor_f(d, off);
        if (d > 0.0f) total = fmaf(wreg[h], d, total);
      }
    }
    if (lane == 0u) out[j] = total;
  }
}

// Persistent grouped decode indexer (read=false, speculative verify with H=4 or H=8): shares 1 key pass across up to 4 tokens!
template <uint32_t H>
__global__ __launch_bounds__(kIxDecThreads) void dsa_ix_score_dec_grp_kernel(
    const uint32_t* seq_of, const uint32_t* pos_of, const int32_t* const* pages, uint32_t page_shift,
    uint64_t page_stride, const uint8_t* ix_base, const float* iq_deq, const float* iw_scaled, uint32_t n_tokens,
    uint32_t topk, uint32_t max_ctx, float* scores) {
  static_assert(H == 4u || H == 8u, "grouped decode indexer expects H=4 or H=8");
  __shared__ float sh_q[kIxDecGrp][H][128];
  __shared__ float sh_w[kIxDecGrp][H];
  const uint32_t t0 = blockIdx.y * kIxDecGrp;
  const uint32_t nt = n_tokens - t0 < kIxDecGrp ? n_tokens - t0 : kIxDecGrp;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

  uint32_t seqs[kIxDecGrp], nctx[kIxDecGrp];
  for (uint32_t ti = 0u; ti < kIxDecGrp; ti++) {
    seqs[ti] = ti < nt ? seq_of[t0 + ti] : 0u;
    nctx[ti] = ti < nt ? (pos_of[t0 + ti] + 1u) : 0u;
  }
  for (uint32_t i = tid; i < nt * H * 128u; i += kIxDecThreads) {
    const uint32_t ti = i / (H * 128u), h = (i >> 7) & (H - 1u), d = i & 127u;
    sh_q[ti][h][d] = iq_deq[(uint64_t) (t0 + ti) * (H * 128u) + h * 128u + d];
  }
  if (tid < nt * H) sh_w[tid / H][tid & (H - 1u)] = iw_scaled[(uint64_t) (t0 + (tid / H)) * H + (tid & (H - 1u))];
  __syncthreads();

  uint32_t rem = (1u << nt) - 1u;
  const uint32_t pg_mask = (1u << page_shift) - 1u;
  while (rem) {
    const uint32_t first = (uint32_t) __ffs((int) rem) - 1u;
    const uint32_t seq = seqs[first];
    uint32_t mask = 0u, most = 0u;
    for (uint32_t ti = first; ti < nt; ti++) {
      if (((rem >> ti) & 1u) && seqs[ti] == seq) {
        mask |= (1u << ti);
        if (nctx[ti] > topk && nctx[ti] > most) most = nctx[ti];
      }
    }
    rem &= ~mask;
    if (!most) continue;

    const uint32_t n_tiles = (most + 7u) >> 3;
    const uint32_t per = (n_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_lo = blockIdx.x * per;
    if (t_lo >= n_tiles) continue;
    const uint32_t t_hi = t_lo + per < n_tiles ? t_lo + per : n_tiles;
    const int32_t* pg_tbl = pages[seq];

    for (uint32_t tile = t_lo; tile < t_hi; tile++) {
      const uint32_t j = tile * 8u + warp;
      if (j >= most) break;
      const uint8_t* row = ix_base + (uint64_t) (uint32_t) pg_tbl[j >> page_shift] * page_stride +
                           (uint64_t) (j & pg_mask) * kIxRowBytes;
      uint32_t k4;
      __builtin_memcpy(&k4, row + lane * 4u, 4);
      const float ks = *(const float*) (row + 128u);
      const float kv0 = rnd::e4m3_value_finite(k4 & 0xFFu) * ks;
      const float kv1 = rnd::e4m3_value_finite((k4 >> 8) & 0xFFu) * ks;
      const float kv2 = rnd::e4m3_value_finite((k4 >> 16) & 0xFFu) * ks;
      const float kv3 = rnd::e4m3_value_finite(k4 >> 24) * ks;

      for (uint32_t ti = 0u; ti < nt; ti++) {
        if (!((mask >> ti) & 1u) || nctx[ti] <= topk || j >= nctx[ti]) continue;
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < H; h++) {
          const float* qh = sh_q[ti][h] + lane * 4u;
          float d = fmaf(qh[0], kv0, fmaf(qh[1], kv1, fmaf(qh[2], kv2, qh[3] * kv3)));
          for (int off = 16; off > 0; off >>= 1) d += osmos_shfl_xor_f(d, off);
          if (d > 0.0f) total = fmaf(sh_w[ti][h], d, total);
        }
        if (lane == 0u) scores[(uint64_t) (t0 + ti) * max_ctx + j] = total;
      }
    }
  }
}

// Sequence-aligned persistent grouped decode indexer (read=false, H=4 or H=8): groups <=4 tokens strictly within one
// sequence (blockIdx.z) so distinct sequences never serialize or cross-pollute K cache passes (0-ULP == dec1).
template <uint32_t H>
__global__ __launch_bounds__(kIxDecThreads) void dsa_ix_score_dec_seq_kernel(
    const uint32_t* tok_off, const uint32_t* tok_len, const uint32_t* seq_of, const uint32_t* pos_of,
    const int32_t* const* pages, uint32_t page_shift, uint64_t page_stride, const uint8_t* ix_base, const float* iq_deq,
    const float* iw_scaled, uint32_t topk, uint32_t max_ctx, float* scores) {
  static_assert(H == 4u || H == 8u, "sequence-aligned decode indexer expects H=4 or H=8");
  __shared__ float sh_q[kIxDecGrp][H][128];
  __shared__ float sh_w[kIxDecGrp][H];
  const uint32_t s = blockIdx.z;
  const uint32_t slen = tok_len[s];
  const uint32_t off_in_seq = blockIdx.y * kIxDecGrp;
  if (off_in_seq >= slen) return;
  const uint32_t t0 = tok_off[s] + off_in_seq;
  const uint32_t nt = slen - off_in_seq < kIxDecGrp ? (slen - off_in_seq) : kIxDecGrp;

  uint32_t nctx[kIxDecGrp];
  uint32_t most = 0u;
  for (uint32_t ti = 0u; ti < kIxDecGrp; ti++) {
    const uint32_t nc = ti < nt ? (pos_of[t0 + ti] + 1u) : 0u;
    nctx[ti] = nc;
    if (nc > topk && nc > most) most = nc;
  }
  if (!most) return;

  const uint32_t n_tiles = (most + 7u) >> 3;
  const uint32_t per = (n_tiles + gridDim.x - 1u) / gridDim.x;
  const uint32_t t_lo = blockIdx.x * per;
  if (t_lo >= n_tiles) return;
  const uint32_t t_hi = t_lo + per < n_tiles ? t_lo + per : n_tiles;

  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  for (uint32_t i = tid; i < nt * H * 128u; i += kIxDecThreads) {
    const uint32_t ti = i / (H * 128u), h = (i >> 7) & (H - 1u), d = i & 127u;
    sh_q[ti][h][d] = iq_deq[(uint64_t) (t0 + ti) * (H * 128u) + h * 128u + d];
  }
  if (tid < nt * H) sh_w[tid / H][tid & (H - 1u)] = iw_scaled[(uint64_t) (t0 + (tid / H)) * H + (tid & (H - 1u))];
  __syncthreads();

  const int32_t* pg_tbl = pages[seq_of[t0]];
  const uint32_t pg_mask = (1u << page_shift) - 1u;
  for (uint32_t tile = t_lo; tile < t_hi; tile++) {
    const uint32_t j = tile * 8u + warp;
    if (j >= most) break;
    const uint8_t* row = ix_base + (uint64_t) (uint32_t) pg_tbl[j >> page_shift] * page_stride +
                         (uint64_t) (j & pg_mask) * kIxRowBytes;
    uint32_t k4;
    __builtin_memcpy(&k4, row + lane * 4u, 4);
    const float ks = *(const float*) (row + 128u);
    const float kv0 = rnd::e4m3_value_finite(k4 & 0xFFu) * ks;
    const float kv1 = rnd::e4m3_value_finite((k4 >> 8) & 0xFFu) * ks;
    const float kv2 = rnd::e4m3_value_finite((k4 >> 16) & 0xFFu) * ks;
    const float kv3 = rnd::e4m3_value_finite(k4 >> 24) * ks;

    for (uint32_t ti = 0u; ti < nt; ti++) {
      if (nctx[ti] <= topk || j >= nctx[ti]) continue;
      float total = 0.0f;
#pragma unroll
      for (uint32_t h = 0u; h < H; h++) {
        const float* qh = sh_q[ti][h] + lane * 4u;
        float d = fmaf(qh[0], kv0, fmaf(qh[1], kv1, fmaf(qh[2], kv2, qh[3] * kv3)));
        for (int off = 16; off > 0; off >>= 1) d += osmos_shfl_xor_f(d, off);
        if (d > 0.0f) total = fmaf(sh_w[ti][h], d, total);
      }
      if (lane == 0u) scores[(uint64_t) (t0 + ti) * max_ctx + j] = total;
    }
  }
}

// Deterministic top-K selection reusing shared kernels/select.h (8-wave radix select + LDS candidate cache + ballots)
__global__ __launch_bounds__(sel::kSelectThreads) void dsa_ix_sel_single_kernel(
    const uint32_t* pos_of, const float* scores, uint32_t topk, uint32_t max_ctx, int32_t* sel_out, int32_t* npick) {
  const uint32_t t = blockIdx.x;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) {
    if (threadIdx.x == 0u) npick[t] = 0;
    return;
  }
  const float* sc = scores + (uint64_t) t * max_ctx;
  int32_t* dst = sel_out + (uint64_t) t * topk;
  sel::select_core(
      n_ctx, topk, [&](uint32_t c) { return flt_to_ord(sc[c]); },
      [&](uint32_t c, uint32_t slot) { dst[slot] = (int32_t) c; });
  if (threadIdx.x == 0u) npick[t] = (int32_t) topk;
}

__global__ __launch_bounds__(sel::kSelectThreads) void dsa_ix_sel_chunk_kernel(
    const uint32_t* pos_of, const float* scores, uint32_t topk, uint32_t max_ctx, uint32_t n_chunks, uint32_t* ckey,
    uint32_t* citem, uint32_t* ccount) {
  const uint32_t m = blockIdx.x, t = blockIdx.y;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) {
    if (threadIdx.x == 0u) ccount[(uint64_t) t * n_chunks + m] = 0u;
    return;
  }
  const float* sc = scores + (uint64_t) t * max_ctx;
  const uint32_t per = (n_ctx + n_chunks - 1u) / n_chunks;
  const uint32_t lo = min(n_ctx, m * per), hi = min(n_ctx, lo + per);
  uint32_t* ck = ckey + ((uint64_t) t * n_chunks + m) * topk;
  uint32_t* ci = citem + ((uint64_t) t * n_chunks + m) * topk;
  const uint32_t got = sel::select_core(
      hi - lo, topk, [&](uint32_t c) { return flt_to_ord(sc[lo + c]); },
      [&](uint32_t c, uint32_t slot) { ck[slot] = flt_to_ord(sc[lo + c]), ci[slot] = lo + c; });
  if (threadIdx.x == 0u) ccount[(uint64_t) t * n_chunks + m] = got;
}

__global__ __launch_bounds__(sel::kSelectThreads) void dsa_ix_sel_merge_kernel(
    const uint32_t* pos_of, uint32_t topk, uint32_t n_chunks, int32_t* sel_out, int32_t* npick, const uint32_t* ckey,
    const uint32_t* citem, const uint32_t* ccount) {
  __shared__ uint32_t off[sel::kChunks + 1u];
  const uint32_t tid = threadIdx.x, t = blockIdx.x;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) {
    if (tid == 0u) npick[t] = 0;
    return;
  }
  if (tid == 0u) {
    off[0] = 0u;
    for (uint32_t m = 0u; m < n_chunks; m++) off[m + 1u] = off[m] + ccount[(uint64_t) t * n_chunks + m];
  }
  __syncthreads();
  const uint32_t* ck = ckey + (uint64_t) t * n_chunks * topk;
  const uint32_t* ci = citem + (uint64_t) t * n_chunks * topk;
  int32_t* dst = sel_out + (uint64_t) t * topk;
  const auto at = [&](uint32_t i) { return sel::chunk_slot(off, topk, n_chunks, i); };
  sel::select_core(
      off[n_chunks], topk, [&](uint32_t i) { return ck[at(i)]; },
      [&](uint32_t i, uint32_t slot) { dst[slot] = (int32_t) ci[at(i)]; });
  if (tid == 0u) npick[t] = (int32_t) topk;
}

inline uint32_t isqrt_u32(uint32_t x) {
  uint32_t r = (uint32_t) sqrtf((float) x);
  while ((uint64_t) (r + 1u) * (r + 1u) <= x) r++;
  while ((uint64_t) r * r > x) r--;
  return r;
}

// Optimal chunk count minimizing critical-path radix work (max_ctx / c + c * topk -> c* = sqrt(max_ctx / topk))
// when small decode batches leave CUs idle (n_tokens <= sel::kChunkTok) and max_ctx >= 8 * topk.
inline uint32_t dsa_ix_sel_chunks(uint32_t n_tokens, uint32_t max_ctx, uint32_t topk) {
  if (!n_tokens || n_tokens > sel::kChunkTok || !topk || topk > kIxMaxChunkK || n_tokens > launches::kMaxGridY ||
      max_ctx < 8u * topk)
    return 1u;
  uint32_t c = isqrt_u32(max_ctx / topk);
  if (c > sel::kChunks) c = sel::kChunks;
  return c >= 2u ? c : 1u;
}

inline uint64_t dsa_ix_meta_bytes(uint32_t n_tokens, uint32_t max_ctx) {
  const uint64_t q_b = (((uint64_t) n_tokens * 8u * 128u * sizeof(_Float16) + 255ull) & ~255ull) +
                       (((uint64_t) n_tokens * 8u * sizeof(float) + 255ull) & ~255ull);
  const uint32_t nt_c = n_tokens < sel::kChunkTok ? n_tokens : sel::kChunkTok;
  uint32_t max_k = max_ctx / 8u;
  if (max_k > kIxMaxChunkK) max_k = kIxMaxChunkK;
  uint64_t ch_b = 0ull;
  if (max_k) {
    uint32_t c_bound = isqrt_u32(max_ctx / max_k) + 1u;
    if (c_bound > sel::kChunks) c_bound = sel::kChunks;
    const uint64_t words = (uint64_t) nt_c * ((uint64_t) c_bound * 2ull * max_k + sel::kChunks);
    ch_b = (words * sizeof(uint32_t) + 255ull) & ~255ull;
  }
  return q_b > ch_b ? q_b : ch_b;
}

// ---- Split-K Deterministic FP32 Sparse MQA Attention (HQ=16 or 32, HKV=1, HD=256, NoPE) ----
// Each block processes one (token t, chunk c of kAttnChunk=128 keys) for ALL kHQ Q heads sharing 1 K/V vector!
// 256 threads = kHQ Q heads x (256/kHQ) lanes per Q head (16x16 for HQ=16; 32x8 for HQ=32, sub-warps inside 32-lane wave!).
// Reading K[256] and V[256] ONCE into 2 KB LDS serves all kHQ Q heads simultaneously!

constexpr uint32_t kAttnChunk = osmos_cuda ? 32u : 128u;
constexpr uint32_t kAttnMaxChunks = osmos_cuda ? 64u : 16u;  // 2048 = max topk (64x32 saturates 170-SM CUDA GPUs)
constexpr uint32_t kAttnTileK = 4u;       // 4 keys/barrier (256 threads = 4 keys x 64 float4s; 8 KB LDS, 4x fewer syncs)

template <int KV_FMT, uint32_t kHQ>
__global__ __launch_bounds__(256) void dsa_attn_split_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                             const int32_t* const* pages, uint32_t page_shift,
                                                             uint64_t kv_page_stride, const uint8_t* kv_base,
                                                             const float* q, const int32_t* sel, const int32_t* npick,
                                                             uint32_t topk, float scale, float* scratch) {
  static_assert(kHQ == 16u || kHQ == 32u, "dsa_attn_split_kernel supports HQ=16 or HQ=32");
  constexpr uint32_t kHD = 256u, kSub = 256u / kHQ, kVecs = kHD / (kSub * 4u);  // 4 or 8 float4s/thread
  __shared__ float4 sh_k[kAttnTileK][kHD / 4u];
  __shared__ float4 sh_v[kAttnTileK][kHD / 4u];

  const uint32_t t = blockIdx.y;
  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t h = tid / kSub;           // 0..kHQ-1 (query head)
  const uint32_t sub = tid & (kSub - 1u);  // 0..kSub-1 (sub-warp inside 32-lane wave!)
  const uint32_t lb = tid >> 6;            // 0..3 (which key in 4-key tile)
  const uint32_t ld4 = tid & 63u;          // 0..63 (which float4 of 256 dims)

  const uint32_t np = npick ? (uint32_t) npick[t] : 0u;
  const uint32_t n_keys = np ? np : (pos_of[t] + 1u);
  const uint32_t k0 = c * kAttnChunk;
  const uint32_t k1 = k0 + kAttnChunk < n_keys ? (k0 + kAttnChunk) : n_keys;

  const uint64_t slot_stride = (uint64_t) kHQ * (kHD + 2u);
  float* out_slot = scratch + ((uint64_t) t * kAttnMaxChunks + c) * slot_stride + (uint64_t) h * (kHD + 2u);
  if (k0 >= k1) {
    if (sub == 0u) out_slot[kHD] = -INFINITY, out_slot[kHD + 1u] = 0.0f;
    return;
  }

  // Load this thread's kVecs float4 Q elements into registers ONCE (coalesced 128-bit loads)
  const float4* qh4 = (const float4*) (q + ((uint64_t) t * kHQ + h) * kHD);
  float4 qreg[kVecs], oreg[kVecs];
#pragma unroll
  for (uint32_t j = 0; j < kVecs; j++) {
    qreg[j] = qh4[j * kSub + sub];
    oreg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  float m = -INFINITY, l = 0.0f;

  const uint32_t seq = seq_of[t];
  const int32_t* tsel = np ? (sel + (uint64_t) t * topk) : nullptr;
  const uint32_t row_bytes = kv_fmt_row_bytes(KV_FMT);

  for (uint32_t ki0 = k0; ki0 < k1; ki0 += kAttnTileK) {
    const uint32_t cnt = k1 - ki0 < kAttnTileK ? (k1 - ki0) : kAttnTileK;
    if (lb < cnt) {
      const uint32_t pos = tsel ? (uint32_t) tsel[ki0 + lb] : (ki0 + lb);
      const uint8_t* row = kv_base + paged_off(pages, seq, pos, page_shift, kv_page_stride, row_bytes);
      if constexpr (KV_FMT == M5_KV_FP8) {
        uint32_t k4, v4;
        __builtin_memcpy(&k4, row + ld4 * 4u, 4);
        __builtin_memcpy(&v4, row + 256u + ld4 * 4u, 4);
        const float* sc = (const float*) (row + 512u);
        const uint32_t g = ld4 >> 5;
        const float sk = sc[g], sv = sc[2u + g];
        if constexpr (osmos_cuda) {
          float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
          rnd::e4m3x2_to_f32((uint16_t) k4, kf0, kf1);
          rnd::e4m3x2_to_f32((uint16_t) (k4 >> 16), kf2, kf3);
          rnd::e4m3x2_to_f32((uint16_t) v4, vf0, vf1);
          rnd::e4m3x2_to_f32((uint16_t) (v4 >> 16), vf2, vf3);
          sh_k[lb][ld4] = make_float4(kf0 * sk, kf1 * sk, kf2 * sk, kf3 * sk);
          sh_v[lb][ld4] = make_float4(vf0 * sv, vf1 * sv, vf2 * sv, vf3 * sv);
        } else {
          sh_k[lb][ld4] =
              make_float4(rnd::e4m3_value_finite(k4 & 0xFFu) * sk, rnd::e4m3_value_finite((k4 >> 8) & 0xFFu) * sk,
                          rnd::e4m3_value_finite((k4 >> 16) & 0xFFu) * sk, rnd::e4m3_value_finite(k4 >> 24) * sk);
          sh_v[lb][ld4] =
              make_float4(rnd::e4m3_value_finite(v4 & 0xFFu) * sv, rnd::e4m3_value_finite((v4 >> 8) & 0xFFu) * sv,
                          rnd::e4m3_value_finite((v4 >> 16) & 0xFFu) * sv, rnd::e4m3_value_finite(v4 >> 24) * sv);
        }
      } else if constexpr (KV_FMT == M5_KV_Q4_0) {
        uint16_t k2, v2;
        __builtin_memcpy(&k2, row + ld4 * 2u, 2);
        __builtin_memcpy(&v2, row + 128u + ld4 * 2u, 2);
        const _Float16* d16p = (const _Float16*) (row + 256u);
        const uint32_t blk = ld4 >> 3;
        const float dk = (float) d16p[blk], dv = (float) d16p[8u + blk];
        sh_k[lb][ld4] = make_float4((float) ((int) (k2 & 0xFu) - 8) * dk, (float) ((int) ((k2 >> 4) & 0xFu) - 8) * dk,
                                    (float) ((int) ((k2 >> 8) & 0xFu) - 8) * dk,
                                    (float) ((int) ((k2 >> 12) & 0xFu) - 8) * dk);
        sh_v[lb][ld4] = make_float4((float) ((int) (v2 & 0xFu) - 8) * dv, (float) ((int) ((v2 >> 4) & 0xFu) - 8) * dv,
                                    (float) ((int) ((v2 >> 8) & 0xFu) - 8) * dv,
                                    (float) ((int) ((v2 >> 12) & 0xFu) - 8) * dv);
      } else {
        uint2 k4, v4;
        __builtin_memcpy(&k4, row + ld4 * 8u, 8);
        __builtin_memcpy(&v4, row + 512u + ld4 * 8u, 8);
        sh_k[lb][ld4] = make_float4(bf16_u16_to_f32((uint16_t) k4.x), bf16_u16_to_f32((uint16_t) (k4.x >> 16)),
                                    bf16_u16_to_f32((uint16_t) k4.y), bf16_u16_to_f32((uint16_t) (k4.y >> 16)));
        sh_v[lb][ld4] = make_float4(bf16_u16_to_f32((uint16_t) v4.x), bf16_u16_to_f32((uint16_t) (v4.x >> 16)),
                                    bf16_u16_to_f32((uint16_t) v4.y), bf16_u16_to_f32((uint16_t) (v4.y >> 16)));
      }
    }
    __syncthreads();

    for (uint32_t b = 0; b < cnt; b++) {
      float dot = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kVecs; j++) {
        const float4 kv = sh_k[b][j * kSub + sub];
        dot = fmaf(qreg[j].x, kv.x, dot);
        dot = fmaf(qreg[j].y, kv.y, dot);
        dot = fmaf(qreg[j].z, kv.z, dot);
        dot = fmaf(qreg[j].w, kv.w, dot);
      }
      dot += osmos_shfl_xor_f(dot, 1);
      dot += osmos_shfl_xor_f(dot, 2);
      dot += osmos_shfl_xor_f(dot, 4);
      if constexpr (kSub >= 16u) dot += osmos_shfl_xor_f(dot, 8);

      const float sc_dot = dot * scale;
      const float nm = fmaxf(m, sc_dot);
      const float alpha = m == -INFINITY ? 0.0f : expf(m - nm);
      const float p = expf(sc_dot - nm);
      l = fmaf(l, alpha, p);
#pragma unroll
      for (uint32_t j = 0; j < kVecs; j++) {
        const float4 vv = sh_v[b][j * kSub + sub];
        oreg[j].x = fmaf(p, vv.x, oreg[j].x * alpha);
        oreg[j].y = fmaf(p, vv.y, oreg[j].y * alpha);
        oreg[j].z = fmaf(p, vv.z, oreg[j].z * alpha);
        oreg[j].w = fmaf(p, vv.w, oreg[j].w * alpha);
      }
      m = nm;
    }
    if (ki0 + kAttnTileK < k1) __syncthreads();
  }

#pragma unroll
  for (uint32_t j = 0; j < kVecs; j++) {
    const uint32_t d0 = (j * kSub + sub) * 4u;
    out_slot[d0 + 0u] = oreg[j].x;
    out_slot[d0 + 1u] = oreg[j].y;
    out_slot[d0 + 2u] = oreg[j].z;
    out_slot[d0 + 3u] = oreg[j].w;
  }
  if (sub == 0u) out_slot[kHD] = m, out_slot[kHD + 1u] = l;
}

// Merge chunks 0..n_chunks-1 in fixed ascending chunk order -> exact 0-ULP determinism!
__global__ __launch_bounds__(256) void dsa_attn_merge_kernel(const float* scratch, uint32_t n_chunks, float* out,
                                                             Q4xX16 side) {
  constexpr uint32_t kHD = 256u;
  const uint32_t kHQ = gridDim.x;
  const uint32_t t = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t d = threadIdx.x;
  const uint64_t slot_stride = (uint64_t) kHQ * (kHD + 2u);
  const float* base = scratch + (uint64_t) t * kAttnMaxChunks * slot_stride + (uint64_t) h * (kHD + 2u);

  float m = -INFINITY;
  for (uint32_t c = 0; c < n_chunks; c++) {
    const float mc = base[(uint64_t) c * slot_stride + kHD];
    if (mc > m) m = mc;
  }
  float l = 0.0f, acc = 0.0f;
  for (uint32_t c = 0; c < n_chunks; c++) {
    const float* sl = base + (uint64_t) c * slot_stride;
    const float mc = sl[kHD], lc = sl[kHD + 1u];
    if (lc > 0.0f) {
      const float w = expf(mc - m);
      l = fmaf(lc, w, l);
      acc = fmaf(sl[d], w, acc);
    }
  }
  const float y = l > 0.0f ? (acc / l) : 0.0f;
  if (out) out[((uint64_t) t * kHQ + h) * kHD + d] = y;
  x16_side_rc(side, t, h * kHD + d, y);
}

// ---- Tiled WMMA Flash-Attention for Prefill (read=true; HQ=16 or 32, HKV=1, HD=256, NoPE) ----
// 1 block = 1 token (4 waves / 128 threads for HQ=16, 8 waves / 256 threads for HQ=32); BK=64 keys per tile,
// 2x128-dim K/V halves matching the exact 128-val FP8 KV scale groups. Zero split-K scratch traffic, <= 40 KB LDS,
// 100% per-token independent and ascending tile order -> 0-ULP batch & split invariant!
constexpr uint32_t kWmAttnBK = 64u;
constexpr uint32_t kWmAttnQRow = 256u + 8u;
constexpr uint32_t kWmAttnKRow = 128u + 8u;
constexpr uint32_t kWmAttnVTRow = 64u + 8u;
constexpr uint32_t kWmAttnPRow = 64u + 8u;

__device__ __attribute__((noinline)) inline uint2 decode_fp8_x4_f16_slow(uint32_t b4, float sc) {
  _Float16 h[4] = {(_Float16) (rnd::e4m3_value_finite(b4 & 0xFFu) * sc),
                   (_Float16) (rnd::e4m3_value_finite((b4 >> 8) & 0xFFu) * sc),
                   (_Float16) (rnd::e4m3_value_finite((b4 >> 16) & 0xFFu) * sc),
                   (_Float16) (rnd::e4m3_value_finite(b4 >> 24) * sc)};
  uint2 r;
  __builtin_memcpy(&r, h, 8);
  return r;
}

__device__ inline uint32_t fp8_kv_scale_s2(float sc) {
  const uint32_t bits = __float_as_uint(sc);
  const uint32_t e = (bits >> 23) & 0xFFu;
  if (__builtin_expect((bits & 0x807FFFFFu) != 0u || e == 94u || e > 134u, 0)) return 0xFFFFFFFFu;
  const uint32_t h16 = e >= 105u ? ((e - 104u) << 10) : (e >= 95u ? (1u << (e - 95u)) : 0u);
  return h16 | (h16 << 16);
}

__device__ inline uint2 decode_fp8_x4_f16_fast(uint32_t b4, uint32_t s2_bits) {
  typedef _Float16 h2v __attribute__((ext_vector_type(2)));
  const h2v s2 = __builtin_bit_cast(h2v, s2_bits);
  const uint32_t u0 = osmos_perm(0u, b4, 0x0C010C00u);
  const uint32_t u1 = osmos_perm(0u, b4, 0x0C030C02u);
  const uint32_t h0 = ((u0 << 8) & 0x80008000u) | ((u0 << 7) & 0x3F803F80u);
  const uint32_t h1 = ((u1 << 8) & 0x80008000u) | ((u1 << 7) & 0x3F803F80u);
  return make_uint2(__builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, h0) * s2),
                    __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, h1) * s2));
}

__device__ inline uint32_t bf16_x2_to_f16_x2(uint32_t b2) {
  _Float16 h[2] = {(_Float16) bf16_u16_to_f32((uint16_t) b2), (_Float16) bf16_u16_to_f32((uint16_t) (b2 >> 16))};
  uint32_t r;
  __builtin_memcpy(&r, h, 4);
  return r;
}

__device__ inline uint4 decode_q4_x8_f16(uint32_t q8, float d) {
  _Float16 h[8] = {
      (_Float16) ((float) ((int) (q8 & 0xFu) - 8) * d),
      (_Float16) ((float) ((int) ((q8 >> 4) & 0xFu) - 8) * d),
      (_Float16) ((float) ((int) ((q8 >> 8) & 0xFu) - 8) * d),
      (_Float16) ((float) ((int) ((q8 >> 12) & 0xFu) - 8) * d),
      (_Float16) ((float) ((int) ((q8 >> 16) & 0xFu) - 8) * d),
      (_Float16) ((float) ((int) ((q8 >> 20) & 0xFu) - 8) * d),
      (_Float16) ((float) ((int) ((q8 >> 24) & 0xFu) - 8) * d),
      (_Float16) ((float) ((int) ((q8 >> 28) & 0xFu) - 8) * d),
  };
  uint4 r;
  __builtin_memcpy(&r, h, 16);
  return r;
}

__device__ inline bool dsa_dense2_pair(uint32_t t0, uint32_t n_tokens, const uint32_t* seq_of, const int32_t* npick) {
  return t0 + 1u < n_tokens && seq_of[t0] == seq_of[t0 + 1u] && (!npick || (npick[t0] == 0 && npick[t0 + 1u] == 0));
}

template <int KV_FMT, uint32_t kHQ, bool SKIP_DENSE2 = false>
__global__ __launch_bounds__(kHQ * 8u, 2) void dsa_attn_wmma_kernel(const uint32_t* __restrict__ seq_of,
                                                                    const uint32_t* __restrict__ pos_of,
                                                                    const int32_t* const* __restrict__ pages,
                                                                    uint32_t page_shift, uint64_t kv_page_stride,
                                                                    const uint8_t* __restrict__ kv_base,
                                                                    const float* __restrict__ q,
                                                                    const int32_t* __restrict__ sel,
                                                                    const int32_t* __restrict__ npick,
                                                                    uint32_t n_tokens, uint32_t topk, float scale,
                                                                    float* __restrict__ out, Q4xX16 side,
                                                                    int32_t* __restrict__ q_ovf) {
  static_assert(kHQ == 16u || kHQ == 32u, "dsa_attn_wmma_kernel supports HQ=16 or HQ=32");
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  if constexpr (SKIP_DENSE2 && kHQ == 16u) {
    if (dsa_dense2_pair(t & ~1u, n_tokens, seq_of, npick)) return;
  }
  constexpr uint32_t kHD = 256u;
  constexpr uint32_t kThreads = kHQ * 8u;  // 128 (4 waves) for HQ=16, 256 (8 waves) for HQ=32
  constexpr uint32_t kKeysPerStep = (kThreads / 32u) * 4u;  // 16 keys/step (HQ=16) or 32 keys/step (HQ=32)

  __shared__ __attribute__((aligned(32))) _Float16 sh_q[kHQ * kWmAttnQRow];
  __shared__ __attribute__((aligned(32))) union {
    _Float16 k[kWmAttnBK * kWmAttnKRow];
    _Float16 vt[128u * kWmAttnVTRow];
    float s[kHQ * kWmAttnBK];
  } sh_kv;
  __shared__ __attribute__((aligned(32))) _Float16 sh_p[kHQ * kWmAttnPRow];
  __shared__ float sh_m[kHQ], sh_l[kHQ], sh_alpha[kHQ];
  __shared__ uint64_t sh_off[kWmAttnBK];
  __shared__ union {
    struct {
      float sc[4u][kWmAttnBK];
      uint32_t s2[4u][kWmAttnBK];
    } fp8;
    _Float16 q4d[16u][kWmAttnBK];
  } sh_scale;

  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t wm = wave >> 2;  // 0 (HQ=16) or 0..1 (HQ=32)
  const uint32_t wn = wave & 3u;  // 0..3
  const uint32_t k_loc = lane >> 3;  // 0..3 (4 keys per wave, 8 lanes x 16 dims each!)
  const uint32_t d16 = lane & 7u;    // 0..7 (16-dim chunk within 128-dim half)

  // Load Q[t, 0..kHQ-1, 0..255] * scale into sh_q ONCE per token (coalesced float4 loads)
  const float4* q4 = (const float4*) (q + (uint64_t) t * kHQ * kHD);
  bool q_over = false;
  for (uint32_t i = tid; i < kHQ * (kHD / 4u); i += kThreads) {
    const uint32_t h = i >> 6, d4 = i & 63u;
    const float4 v = q4[i];
    const float s0 = v.x * scale, s1 = v.y * scale, s2 = v.z * scale, s3 = v.w * scale;
    if (q_ovf)
      q_over |= !(fabsf(s0) <= mm::kF16Max && fabsf(s1) <= mm::kF16Max && fabsf(s2) <= mm::kF16Max &&
                  fabsf(s3) <= mm::kF16Max);
    _Float16 h4[4] = {(_Float16) s0, (_Float16) s1, (_Float16) s2, (_Float16) s3};
    *(uint2*) (sh_q + h * kWmAttnQRow + d4 * 4u) = *(const uint2*) h4;
  }
  if (q_over) atomicOr(q_ovf, 1);
  if (tid < kHQ) sh_m[tid] = -INFINITY, sh_l[tid] = 0.0f;

  const uint32_t np = npick ? (uint32_t) npick[t] : 0u;
  const uint32_t n_keys = np ? np : (pos_of[t] + 1u);
  const int32_t* tsel = np ? (sel + (uint64_t) t * topk) : nullptr;
  const int32_t* pg_tbl = pages[seq_of[t]];
  const uint32_t pg_mask = (1u << page_shift) - 1u;
  const uint32_t row_bytes = kv_fmt_row_bytes(KV_FMT);

  osmos_f8 o_acc[4] = {};

  for (uint32_t k0 = 0u; k0 < n_keys; k0 += kWmAttnBK) {
    const uint32_t cnt = n_keys - k0 < kWmAttnBK ? (n_keys - k0) : kWmAttnBK;
    if (tid < kWmAttnBK) {
      if (tid < cnt) {
        const uint32_t pos = tsel ? (uint32_t) tsel[k0 + tid] : (k0 + tid);
        const uint64_t off = (uint64_t) (uint32_t) pg_tbl[pos >> page_shift] * kv_page_stride +
                             (uint64_t) (pos & pg_mask) * row_bytes;
        sh_off[tid] = off;
        if constexpr (KV_FMT == M5_KV_FP8) {
          const float4 sc = *(const float4*) (kv_base + off + 512u);
          sh_scale.fp8.sc[0][tid] = sc.x, sh_scale.fp8.sc[1][tid] = sc.y;
          sh_scale.fp8.sc[2][tid] = sc.z, sh_scale.fp8.sc[3][tid] = sc.w;
          sh_scale.fp8.s2[0][tid] = fp8_kv_scale_s2(sc.x);
          sh_scale.fp8.s2[1][tid] = fp8_kv_scale_s2(sc.y);
          sh_scale.fp8.s2[2][tid] = fp8_kv_scale_s2(sc.z);
          sh_scale.fp8.s2[3][tid] = fp8_kv_scale_s2(sc.w);
        } else if constexpr (KV_FMT == M5_KV_Q4_0) {
          const uint4 dk = *(const uint4*) (kv_base + off + 256u);
          const uint4 dv = *(const uint4*) (kv_base + off + 272u);
          _Float16 sk[8], sv[8];
          __builtin_memcpy(sk, &dk, 16);
          __builtin_memcpy(sv, &dv, 16);
#pragma unroll
          for (uint32_t b = 0u; b < 8u; b++) {
            sh_scale.q4d[b][tid] = sk[b];
            sh_scale.q4d[8u + b][tid] = sv[b];
          }
        }
      } else {
        sh_off[tid] = ~0ull;
      }
    }
    __syncthreads();

    // 1. S[kHQ, 64] = Q[kHQ, 256] @ K[64, 256]^T in two 128-dim K-halves (16-byte global_load_b128, 4 keys/wave!)
    osmos_f8 s_acc = {};
    for (uint32_t kh = 0u; kh < 2u; kh++) {
      if (kh > 0u) __syncthreads();
#pragma unroll 1
      for (uint32_t kb = 0u; kb < kWmAttnBK; kb += kKeysPerStep) {
        const uint32_t ki = kb + wave * 4u + k_loc;
        const uint64_t off = sh_off[ki];
        uint4 lo8 = make_uint4(0u, 0u, 0u, 0u), hi8 = make_uint4(0u, 0u, 0u, 0u);
        if (off != ~0ull) {
          if constexpr (KV_FMT == M5_KV_FP8) {
            const uint4 k16 = *(const uint4*) (kv_base + off + kh * 128u + d16 * 16u);
            const uint32_t s2 = sh_scale.fp8.s2[kh][ki];
            if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
              const uint2 a0 = decode_fp8_x4_f16_fast(k16.x, s2);
              const uint2 a1 = decode_fp8_x4_f16_fast(k16.y, s2);
              const uint2 a2 = decode_fp8_x4_f16_fast(k16.z, s2);
              const uint2 a3 = decode_fp8_x4_f16_fast(k16.w, s2);
              lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
              hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
            } else {
              const float sk = sh_scale.fp8.sc[kh][ki];
              const uint2 a0 = decode_fp8_x4_f16_slow(k16.x, sk);
              const uint2 a1 = decode_fp8_x4_f16_slow(k16.y, sk);
              const uint2 a2 = decode_fp8_x4_f16_slow(k16.z, sk);
              const uint2 a3 = decode_fp8_x4_f16_slow(k16.w, sk);
              lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
              hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
            }
          } else if constexpr (KV_FMT == M5_KV_Q4_0) {
            const uint2 k8 = *(const uint2*) (kv_base + off + kh * 64u + d16 * 8u);
            const float dk = (float) sh_scale.q4d[kh * 4u + (d16 >> 1)][ki];
            lo8 = decode_q4_x8_f16(k8.x, dk);
            hi8 = decode_q4_x8_f16(k8.y, dk);
          } else {
            const uint4 b0 = *(const uint4*) (kv_base + off + kh * 256u + d16 * 32u);
            const uint4 b1 = *(const uint4*) (kv_base + off + kh * 256u + d16 * 32u + 16u);
            lo8 = make_uint4(bf16_x2_to_f16_x2(b0.x), bf16_x2_to_f16_x2(b0.y), bf16_x2_to_f16_x2(b0.z),
                             bf16_x2_to_f16_x2(b0.w));
            hi8 = make_uint4(bf16_x2_to_f16_x2(b1.x), bf16_x2_to_f16_x2(b1.y), bf16_x2_to_f16_x2(b1.z),
                             bf16_x2_to_f16_x2(b1.w));
          }
        }
        _Float16* dst = sh_kv.k + ki * kWmAttnKRow + d16 * 16u;
        *(uint4*) dst = lo8;
        *(uint4*) (dst + 8u) = hi8;
      }
      __syncthreads();

#pragma unroll 1
      for (uint32_t kc = 0u; kc < 8u; kc++) {
        const osmos_fa qa = osmos_load_a(sh_q + (wm * 16u) * kWmAttnQRow + kh * 128u + kc * 16u, kWmAttnQRow);
        const osmos_fb kb = osmos_load_b_s(sh_kv.k + (wn * 16u) * kWmAttnKRow + kc * 16u, kWmAttnKRow);
        s_acc = osmos_mma(qa, kb, s_acc);
      }
    }
    __syncthreads();

    // 2. Write S tile to sh_kv.s & run exact FP32 online softmax (8 lanes/head inside wave)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t hr = wm * 16u + (uint32_t) osmos_acc_row(j);
      const uint32_t kc = wn * 16u + (uint32_t) osmos_acc_col(j);
      sh_kv.s[hr * kWmAttnBK + kc] = s_acc[j];
    }
    __syncthreads();

    {
      const uint32_t h = tid >> 3;
      const uint32_t l8 = tid & 7u;
      const uint32_t c0 = l8 * 8u;
      float sv[8];
      float tm = -INFINITY;
#pragma unroll
      for (uint32_t j = 0u; j < 8u; j++) {
        const float v = (c0 + j < cnt) ? sh_kv.s[h * kWmAttnBK + c0 + j] : -INFINITY;
        sv[j] = v;
        tm = fmaxf(tm, v);
      }
      tm = fmaxf(tm, osmos_shfl_xor_f(tm, 1));
      tm = fmaxf(tm, osmos_shfl_xor_f(tm, 2));
      tm = fmaxf(tm, osmos_shfl_xor_f(tm, 4));

      const float m_old = sh_m[h];
      const float m_new = fmaxf(m_old, tm);
      const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
      float tl = 0.0f;
      __attribute__((aligned(16))) _Float16 ph[8];
#pragma unroll
      for (uint32_t j = 0u; j < 8u; j++) {
        const float p = (c0 + j < cnt) ? expf(sv[j] - m_new) : 0.0f;
        tl += p;
        ph[j] = (_Float16) p;
      }
      *(uint4*) (sh_p + h * kWmAttnPRow + c0) = *(const uint4*) ph;
      tl += osmos_shfl_xor_f(tl, 1);
      tl += osmos_shfl_xor_f(tl, 2);
      tl += osmos_shfl_xor_f(tl, 4);
      if (l8 == 0u) {
        sh_m[h] = m_new;
        sh_l[h] = fmaf(sh_l[h], alpha, tl);
        sh_alpha[h] = alpha;
      }
    }
    __syncthreads();

    // Rescale running O accumulators by alpha
    if (k0 > 0u) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float a = sh_alpha[wm * 16u + (uint32_t) osmos_acc_row(j)];
        o_acc[0][j] *= a;
        o_acc[1][j] *= a;
        o_acc[2][j] *= a;
        o_acc[3][j] *= a;
      }
    }

    // 3. O[kHQ, 256] += P[kHQ, 64] @ V[64, 256] in two 128-dim V-halves:
    //    16-byte global_load_b128 + 2-key in-register transpose + rotated ds_store_b32 (eliminates 16-way conflicts!)
    const uint32_t k_odd = k_loc & 1u;
    for (uint32_t vh = 0u; vh < 2u; vh++) {
      if (vh > 0u) __syncthreads();
#pragma unroll 1
      for (uint32_t kb = 0u; kb < kWmAttnBK; kb += kKeysPerStep) {
        const uint32_t ki = kb + wave * 4u + k_loc;
        const uint32_t ki_even = ki & ~1u;
        const uint64_t off = sh_off[ki];
        uint32_t w[8] = {};
        if (off != ~0ull) {
          if constexpr (KV_FMT == M5_KV_FP8) {
            const uint4 v16 = *(const uint4*) (kv_base + off + 256u + vh * 128u + d16 * 16u);
            const uint32_t s2 = sh_scale.fp8.s2[2u + vh][ki];
            if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
              const uint2 a0 = decode_fp8_x4_f16_fast(v16.x, s2);
              const uint2 a1 = decode_fp8_x4_f16_fast(v16.y, s2);
              const uint2 a2 = decode_fp8_x4_f16_fast(v16.z, s2);
              const uint2 a3 = decode_fp8_x4_f16_fast(v16.w, s2);
              w[0] = a0.x, w[1] = a0.y, w[2] = a1.x, w[3] = a1.y;
              w[4] = a2.x, w[5] = a2.y, w[6] = a3.x, w[7] = a3.y;
            } else {
              const float sv = sh_scale.fp8.sc[2u + vh][ki];
              const uint2 a0 = decode_fp8_x4_f16_slow(v16.x, sv);
              const uint2 a1 = decode_fp8_x4_f16_slow(v16.y, sv);
              const uint2 a2 = decode_fp8_x4_f16_slow(v16.z, sv);
              const uint2 a3 = decode_fp8_x4_f16_slow(v16.w, sv);
              w[0] = a0.x, w[1] = a0.y, w[2] = a1.x, w[3] = a1.y;
              w[4] = a2.x, w[5] = a2.y, w[6] = a3.x, w[7] = a3.y;
            }
          } else if constexpr (KV_FMT == M5_KV_Q4_0) {
            const uint2 v8 = *(const uint2*) (kv_base + off + 128u + vh * 64u + d16 * 8u);
            const float dv = (float) sh_scale.q4d[8u + vh * 4u + (d16 >> 1)][ki];
            const uint4 lo = decode_q4_x8_f16(v8.x, dv), hi = decode_q4_x8_f16(v8.y, dv);
            w[0] = lo.x, w[1] = lo.y, w[2] = lo.z, w[3] = lo.w;
            w[4] = hi.x, w[5] = hi.y, w[6] = hi.z, w[7] = hi.w;
          } else {
            const uint4 b0 = *(const uint4*) (kv_base + off + 512u + vh * 256u + d16 * 32u);
            const uint4 b1 = *(const uint4*) (kv_base + off + 512u + vh * 256u + d16 * 32u + 16u);
            w[0] = bf16_x2_to_f16_x2(b0.x), w[1] = bf16_x2_to_f16_x2(b0.y);
            w[2] = bf16_x2_to_f16_x2(b0.z), w[3] = bf16_x2_to_f16_x2(b0.w);
            w[4] = bf16_x2_to_f16_x2(b1.x), w[5] = bf16_x2_to_f16_x2(b1.y);
            w[6] = bf16_x2_to_f16_x2(b1.z), w[7] = bf16_x2_to_f16_x2(b1.w);
          }
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
          const uint32_t jr = (j + d16) & 7u;
          const uint32_t mine = w[jr];
          const uint32_t other = osmos_shfl_xor_u32(mine, 8);
          const uint32_t packed = k_odd ? osmos_perm(mine, other, 0x07060302u) : osmos_perm(other, mine, 0x05040100u);
          *(uint32_t*) (sh_kv.vt + (d16 * 16u + jr * 2u + k_odd) * kWmAttnVTRow + ki_even) = packed;
        }
      }
      __syncthreads();

#pragma unroll 1
      for (uint32_t kt = 0u; kt < 4u; kt++) {
        const osmos_fa pa = osmos_load_a(sh_p + (wm * 16u) * kWmAttnPRow + kt * 16u, kWmAttnPRow);
        const osmos_fb vb0 = osmos_load_b_s(sh_kv.vt + (wn * 32u + 0u) * kWmAttnVTRow + kt * 16u, kWmAttnVTRow);
        const osmos_fb vb1 = osmos_load_b_s(sh_kv.vt + (wn * 32u + 16u) * kWmAttnVTRow + kt * 16u, kWmAttnVTRow);
        if (vh == 0u) {
          o_acc[0] = osmos_mma(pa, vb0, o_acc[0]);
          o_acc[1] = osmos_mma(pa, vb1, o_acc[1]);
        } else {
          o_acc[2] = osmos_mma(pa, vb0, o_acc[2]);
          o_acc[3] = osmos_mma(pa, vb1, o_acc[3]);
        }
      }
    }
    if (k0 + kWmAttnBK < n_keys) __syncthreads();
  }

  // Final normalize by l and write F32 out + tiled f16 side output (single overflow atomicOr per thread!)
  bool over = false;
  _Float16* const sx16 = (_Float16*) side.x16;
  const uint32_t srow = side.row0 + t;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t h = wm * 16u + (uint32_t) osmos_acc_row(j);
    const uint32_t col_in = (uint32_t) osmos_acc_col(j);
    const float lv = sh_l[h];
    const float inv_l = lv > 0.0f ? (1.0f / lv) : 0.0f;
    const uint32_t cols[4] = {wn * 32u + col_in, wn * 32u + 16u + col_in, 128u + wn * 32u + col_in,
                              128u + wn * 32u + 16u + col_in};
#pragma unroll
    for (uint32_t u = 0u; u < 4u; u++) {
      const float y = o_acc[u][j] * inv_l;
      if (out) out[((uint64_t) t * kHQ + h) * kHD + cols[u]] = y;
      if (sx16) {
        over |= !(fabsf(y) <= mm::kF16Max);
        sx16[mm::x16_at(srow, h * kHD + cols[u], side.cols)] = (_Float16) y;
      }
    }
  }
  if (over) atomicOr(side.overflow, 1);
}

// 2-token dense Flash-Attention for HQ=16 (2 x 16 = 32 Q-rows sharing K/V tiles, 8 waves / 256 threads):
// 2x fewer KV loads, FP8 decodes, and LDS writes on dense tokens (pos < topk), 0-ULP identical to BT=1!
template <int KV_FMT>
__global__ __launch_bounds__(256, 2) void dsa_attn_wmma_dense2_kernel(
    const uint32_t* __restrict__ seq_of, const uint32_t* __restrict__ pos_of, const int32_t* const* __restrict__ pages,
    uint32_t page_shift, uint64_t kv_page_stride, const uint8_t* __restrict__ kv_base, const float* __restrict__ q,
    const int32_t* __restrict__ npick, uint32_t n_tokens, float scale, float* __restrict__ out, Q4xX16 side,
    int32_t* __restrict__ q_ovf) {
  const uint32_t t0 = blockIdx.x * 2u, tid = threadIdx.x;
  if (!dsa_dense2_pair(t0, n_tokens, seq_of, npick)) return;
  constexpr uint32_t kHQ = 16u, kQRows = 32u, kHD = 256u, kThreads = 256u, kKeysPerStep = 32u;

  __shared__ __attribute__((aligned(32))) _Float16 sh_q[kQRows * kWmAttnQRow];
  __shared__ __attribute__((aligned(32))) union {
    _Float16 k[kWmAttnBK * kWmAttnKRow];
    _Float16 vt[128u * kWmAttnVTRow];
    float s[kQRows * kWmAttnBK];
  } sh_kv;
  __shared__ __attribute__((aligned(32))) _Float16 sh_p[kQRows * kWmAttnPRow];
  __shared__ float sh_m[kQRows], sh_l[kQRows], sh_alpha[kQRows];
  __shared__ uint64_t sh_off[kWmAttnBK];
  __shared__ union {
    struct {
      float sc[4u][kWmAttnBK];
      uint32_t s2[4u][kWmAttnBK];
    } fp8;
    _Float16 q4d[16u][kWmAttnBK];
  } sh_scale;

  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t wm = wave >> 2;  // 0 = token t0, 1 = token t0 + 1
  const uint32_t wn = wave & 3u;  // 0..3
  const uint32_t k_loc = lane >> 3, d16 = lane & 7u;

  // Load Q[t0..t0+1, 0..15, 0..255] * scale into sh_q[0..31] (contiguous across the 2 tokens!)
  const float4* q4 = (const float4*) (q + (uint64_t) t0 * kHQ * kHD);
  bool q_over = false;
  for (uint32_t i = tid; i < kQRows * (kHD / 4u); i += kThreads) {
    const uint32_t h = i >> 6, d4 = i & 63u;
    const float4 v = q4[i];
    const float s0 = v.x * scale, s1 = v.y * scale, s2 = v.z * scale, s3 = v.w * scale;
    if (q_ovf)
      q_over |= !(fabsf(s0) <= mm::kF16Max && fabsf(s1) <= mm::kF16Max && fabsf(s2) <= mm::kF16Max &&
                  fabsf(s3) <= mm::kF16Max);
    _Float16 h4[4] = {(_Float16) s0, (_Float16) s1, (_Float16) s2, (_Float16) s3};
    *(uint2*) (sh_q + h * kWmAttnQRow + d4 * 4u) = *(const uint2*) h4;
  }
  if (q_over) atomicOr(q_ovf, 1);
  if (tid < kQRows) sh_m[tid] = -INFINITY, sh_l[tid] = 0.0f;

  const uint32_t n_keys0 = pos_of[t0] + 1u;
  const uint32_t n_keys1 = pos_of[t0 + 1u] + 1u;
  const uint32_t n_keys_max = n_keys0 > n_keys1 ? n_keys0 : n_keys1;
  const uint32_t my_nkeys = wm ? n_keys1 : n_keys0;
  const int32_t* pg_tbl = pages[seq_of[t0]];
  const uint32_t pg_mask = (1u << page_shift) - 1u;
  const uint32_t row_bytes = kv_fmt_row_bytes(KV_FMT);

  osmos_f8 o_acc[4] = {};

  for (uint32_t k0 = 0u; k0 < n_keys_max; k0 += kWmAttnBK) {
    const uint32_t cnt_max = n_keys_max - k0 < kWmAttnBK ? (n_keys_max - k0) : kWmAttnBK;
    if (tid < kWmAttnBK) {
      if (tid < cnt_max) {
        const uint32_t pos = k0 + tid;
        const uint64_t off = (uint64_t) (uint32_t) pg_tbl[pos >> page_shift] * kv_page_stride +
                             (uint64_t) (pos & pg_mask) * row_bytes;
        sh_off[tid] = off;
        if constexpr (KV_FMT == M5_KV_FP8) {
          const float4 sc = *(const float4*) (kv_base + off + 512u);
          sh_scale.fp8.sc[0][tid] = sc.x, sh_scale.fp8.sc[1][tid] = sc.y;
          sh_scale.fp8.sc[2][tid] = sc.z, sh_scale.fp8.sc[3][tid] = sc.w;
          sh_scale.fp8.s2[0][tid] = fp8_kv_scale_s2(sc.x);
          sh_scale.fp8.s2[1][tid] = fp8_kv_scale_s2(sc.y);
          sh_scale.fp8.s2[2][tid] = fp8_kv_scale_s2(sc.z);
          sh_scale.fp8.s2[3][tid] = fp8_kv_scale_s2(sc.w);
        } else if constexpr (KV_FMT == M5_KV_Q4_0) {
          const uint4 dk = *(const uint4*) (kv_base + off + 256u);
          const uint4 dv = *(const uint4*) (kv_base + off + 272u);
          _Float16 sk[8], sv[8];
          __builtin_memcpy(sk, &dk, 16);
          __builtin_memcpy(sv, &dv, 16);
#pragma unroll
          for (uint32_t b = 0u; b < 8u; b++) {
            sh_scale.q4d[b][tid] = sk[b];
            sh_scale.q4d[8u + b][tid] = sv[b];
          }
        }
      } else {
        sh_off[tid] = ~0ull;
      }
    }
    __syncthreads();

    osmos_f8 s_acc = {};
    for (uint32_t kh = 0u; kh < 2u; kh++) {
      if (kh > 0u) __syncthreads();
#pragma unroll 1
      for (uint32_t kb = 0u; kb < kWmAttnBK; kb += kKeysPerStep) {
        const uint32_t ki = kb + wave * 4u + k_loc;
        const uint64_t off = sh_off[ki];
        uint4 lo8 = make_uint4(0u, 0u, 0u, 0u), hi8 = make_uint4(0u, 0u, 0u, 0u);
        if (off != ~0ull) {
          if constexpr (KV_FMT == M5_KV_FP8) {
            const uint4 k16 = *(const uint4*) (kv_base + off + kh * 128u + d16 * 16u);
            const uint32_t s2 = sh_scale.fp8.s2[kh][ki];
            if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
              const uint2 a0 = decode_fp8_x4_f16_fast(k16.x, s2);
              const uint2 a1 = decode_fp8_x4_f16_fast(k16.y, s2);
              const uint2 a2 = decode_fp8_x4_f16_fast(k16.z, s2);
              const uint2 a3 = decode_fp8_x4_f16_fast(k16.w, s2);
              lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
              hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
            } else {
              const float sk = sh_scale.fp8.sc[kh][ki];
              const uint2 a0 = decode_fp8_x4_f16_slow(k16.x, sk);
              const uint2 a1 = decode_fp8_x4_f16_slow(k16.y, sk);
              const uint2 a2 = decode_fp8_x4_f16_slow(k16.z, sk);
              const uint2 a3 = decode_fp8_x4_f16_slow(k16.w, sk);
              lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
              hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
            }
          } else if constexpr (KV_FMT == M5_KV_Q4_0) {
            const uint2 k8 = *(const uint2*) (kv_base + off + kh * 64u + d16 * 8u);
            const float dk = (float) sh_scale.q4d[kh * 4u + (d16 >> 1)][ki];
            lo8 = decode_q4_x8_f16(k8.x, dk);
            hi8 = decode_q4_x8_f16(k8.y, dk);
          } else {
            const uint4 b0 = *(const uint4*) (kv_base + off + kh * 256u + d16 * 32u);
            const uint4 b1 = *(const uint4*) (kv_base + off + kh * 256u + d16 * 32u + 16u);
            lo8 = make_uint4(bf16_x2_to_f16_x2(b0.x), bf16_x2_to_f16_x2(b0.y), bf16_x2_to_f16_x2(b0.z),
                             bf16_x2_to_f16_x2(b0.w));
            hi8 = make_uint4(bf16_x2_to_f16_x2(b1.x), bf16_x2_to_f16_x2(b1.y), bf16_x2_to_f16_x2(b1.z),
                             bf16_x2_to_f16_x2(b1.w));
          }
        }
        _Float16* dst = sh_kv.k + ki * kWmAttnKRow + d16 * 16u;
        *(uint4*) dst = lo8;
        *(uint4*) (dst + 8u) = hi8;
      }
      __syncthreads();

      if (k0 < my_nkeys) {
#pragma unroll 1
        for (uint32_t kc = 0u; kc < 8u; kc++) {
          const osmos_fa qa = osmos_load_a(sh_q + (wm * 16u) * kWmAttnQRow + kh * 128u + kc * 16u, kWmAttnQRow);
          const osmos_fb kb = osmos_load_b_s(sh_kv.k + (wn * 16u) * kWmAttnKRow + kc * 16u, kWmAttnKRow);
          s_acc = osmos_mma(qa, kb, s_acc);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t hr = wm * 16u + (uint32_t) osmos_acc_row(j);
      const uint32_t kc = wn * 16u + (uint32_t) osmos_acc_col(j);
      sh_kv.s[hr * kWmAttnBK + kc] = s_acc[j];
    }
    __syncthreads();

    {
      const uint32_t h = tid >> 3;
      const uint32_t l8 = tid & 7u;
      const uint32_t c0 = l8 * 8u;
      const uint32_t tok_nk = (h >= kHQ) ? n_keys1 : n_keys0;
      const uint32_t cnt = k0 < tok_nk ? (tok_nk - k0 < kWmAttnBK ? (tok_nk - k0) : kWmAttnBK) : 0u;
      if (cnt > 0u) {
        float sv[8];
        float tm = -INFINITY;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
          const float v = (c0 + j < cnt) ? sh_kv.s[h * kWmAttnBK + c0 + j] : -INFINITY;
          sv[j] = v;
          tm = fmaxf(tm, v);
        }
        tm = fmaxf(tm, osmos_shfl_xor_f(tm, 1));
        tm = fmaxf(tm, osmos_shfl_xor_f(tm, 2));
        tm = fmaxf(tm, osmos_shfl_xor_f(tm, 4));

        const float m_old = sh_m[h];
        const float m_new = fmaxf(m_old, tm);
        const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
        float tl = 0.0f;
        __attribute__((aligned(16))) _Float16 ph[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
          const float p = (c0 + j < cnt) ? expf(sv[j] - m_new) : 0.0f;
          tl += p;
          ph[j] = (_Float16) p;
        }
        *(uint4*) (sh_p + h * kWmAttnPRow + c0) = *(const uint4*) ph;
        tl += osmos_shfl_xor_f(tl, 1);
        tl += osmos_shfl_xor_f(tl, 2);
        tl += osmos_shfl_xor_f(tl, 4);
        if (l8 == 0u) {
          sh_m[h] = m_new;
          sh_l[h] = fmaf(sh_l[h], alpha, tl);
          sh_alpha[h] = alpha;
        }
      }
    }
    __syncthreads();

    if (k0 > 0u && k0 < my_nkeys) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float a = sh_alpha[wm * 16u + (uint32_t) osmos_acc_row(j)];
        o_acc[0][j] *= a;
        o_acc[1][j] *= a;
        o_acc[2][j] *= a;
        o_acc[3][j] *= a;
      }
    }

    // WMMA does not treat a P = 0 x real-V product as exactly neutral, so the shorter token's last tile (the one
    // holding its partner's extra keys) runs the V phase twice: pass 0 with V masked to the shorter token's own keys
    // (as the BT=1 kernel zeroes them) for its waves, pass 1 unmasked for the partner's -- 0-ULP == BT=1 either way.
    const uint32_t short_nk = n_keys0 < n_keys1 ? n_keys0 : n_keys1;
    const bool split_v = n_keys0 != n_keys1 && k0 < short_nk && short_nk < k0 + kWmAttnBK;
    const uint32_t short_wm = n_keys0 < n_keys1 ? 0u : 1u;
    const uint32_t k_odd = k_loc & 1u;
    for (uint32_t pv = 0u; pv < (split_v ? 4u : 2u); pv++) {
      const uint32_t vh = pv & 1u;
      const uint32_t vlim = (split_v && pv < 2u) ? short_nk - k0 : kWmAttnBK;
      const bool my_pass = !split_v || ((pv < 2u) == (wm == short_wm));
      if (pv > 0u) __syncthreads();
#pragma unroll 1
      for (uint32_t kb = 0u; kb < kWmAttnBK; kb += kKeysPerStep) {
        const uint32_t ki = kb + wave * 4u + k_loc;
        const uint32_t ki_even = ki & ~1u;
        const uint64_t off = ki < vlim ? sh_off[ki] : ~0ull;
        uint32_t w[8] = {};
        if (off != ~0ull) {
          if constexpr (KV_FMT == M5_KV_FP8) {
            const uint4 v16 = *(const uint4*) (kv_base + off + 256u + vh * 128u + d16 * 16u);
            const uint32_t s2 = sh_scale.fp8.s2[2u + vh][ki];
            if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
              const uint2 a0 = decode_fp8_x4_f16_fast(v16.x, s2);
              const uint2 a1 = decode_fp8_x4_f16_fast(v16.y, s2);
              const uint2 a2 = decode_fp8_x4_f16_fast(v16.z, s2);
              const uint2 a3 = decode_fp8_x4_f16_fast(v16.w, s2);
              w[0] = a0.x, w[1] = a0.y, w[2] = a1.x, w[3] = a1.y;
              w[4] = a2.x, w[5] = a2.y, w[6] = a3.x, w[7] = a3.y;
            } else {
              const float sv = sh_scale.fp8.sc[2u + vh][ki];
              const uint2 a0 = decode_fp8_x4_f16_slow(v16.x, sv);
              const uint2 a1 = decode_fp8_x4_f16_slow(v16.y, sv);
              const uint2 a2 = decode_fp8_x4_f16_slow(v16.z, sv);
              const uint2 a3 = decode_fp8_x4_f16_slow(v16.w, sv);
              w[0] = a0.x, w[1] = a0.y, w[2] = a1.x, w[3] = a1.y;
              w[4] = a2.x, w[5] = a2.y, w[6] = a3.x, w[7] = a3.y;
            }
          } else if constexpr (KV_FMT == M5_KV_Q4_0) {
            const uint2 v8 = *(const uint2*) (kv_base + off + 128u + vh * 64u + d16 * 8u);
            const float dv = (float) sh_scale.q4d[8u + vh * 4u + (d16 >> 1)][ki];
            const uint4 lo = decode_q4_x8_f16(v8.x, dv), hi = decode_q4_x8_f16(v8.y, dv);
            w[0] = lo.x, w[1] = lo.y, w[2] = lo.z, w[3] = lo.w;
            w[4] = hi.x, w[5] = hi.y, w[6] = hi.z, w[7] = hi.w;
          } else {
            const uint4 b0 = *(const uint4*) (kv_base + off + 512u + vh * 256u + d16 * 32u);
            const uint4 b1 = *(const uint4*) (kv_base + off + 512u + vh * 256u + d16 * 32u + 16u);
            w[0] = bf16_x2_to_f16_x2(b0.x), w[1] = bf16_x2_to_f16_x2(b0.y);
            w[2] = bf16_x2_to_f16_x2(b0.z), w[3] = bf16_x2_to_f16_x2(b0.w);
            w[4] = bf16_x2_to_f16_x2(b1.x), w[5] = bf16_x2_to_f16_x2(b1.y);
            w[6] = bf16_x2_to_f16_x2(b1.z), w[7] = bf16_x2_to_f16_x2(b1.w);
          }
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; j++) {
          const uint32_t jr = (j + d16) & 7u;
          const uint32_t mine = w[jr];
          const uint32_t other = osmos_shfl_xor_u32(mine, 8);
          const uint32_t packed = k_odd ? osmos_perm(mine, other, 0x07060302u) : osmos_perm(other, mine, 0x05040100u);
          *(uint32_t*) (sh_kv.vt + (d16 * 16u + jr * 2u + k_odd) * kWmAttnVTRow + ki_even) = packed;
        }
      }
      __syncthreads();

      if (my_pass && k0 < my_nkeys) {
#pragma unroll 1
        for (uint32_t kt = 0u; kt < 4u; kt++) {
          const osmos_fa pa = osmos_load_a(sh_p + (wm * 16u) * kWmAttnPRow + kt * 16u, kWmAttnPRow);
          const osmos_fb vb0 = osmos_load_b_s(sh_kv.vt + (wn * 32u + 0u) * kWmAttnVTRow + kt * 16u, kWmAttnVTRow);
          const osmos_fb vb1 = osmos_load_b_s(sh_kv.vt + (wn * 32u + 16u) * kWmAttnVTRow + kt * 16u, kWmAttnVTRow);
          if (vh == 0u) {
            o_acc[0] = osmos_mma(pa, vb0, o_acc[0]);
            o_acc[1] = osmos_mma(pa, vb1, o_acc[1]);
          } else {
            o_acc[2] = osmos_mma(pa, vb0, o_acc[2]);
            o_acc[3] = osmos_mma(pa, vb1, o_acc[3]);
          }
        }
      }
    }
    if (k0 + kWmAttnBK < n_keys_max) __syncthreads();
  }

  const uint32_t my_t = t0 + wm;
  bool over = false;
  _Float16* const sx16 = (_Float16*) side.x16;
  const uint32_t srow = side.row0 + my_t;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t h = (uint32_t) osmos_acc_row(j);
    const uint32_t col_in = (uint32_t) osmos_acc_col(j);
    const float lv = sh_l[wm * kHQ + h];
    const float inv_l = lv > 0.0f ? (1.0f / lv) : 0.0f;
    const uint32_t cols[4] = {wn * 32u + col_in, wn * 32u + 16u + col_in, 128u + wn * 32u + col_in,
                              128u + wn * 32u + 16u + col_in};
#pragma unroll
    for (uint32_t u = 0u; u < 4u; u++) {
      const float y = o_acc[u][j] * inv_l;
      if (out) out[((uint64_t) my_t * kHQ + h) * kHD + cols[u]] = y;
      if (sx16) {
        over |= !(fabsf(y) <= mm::kF16Max);
        sx16[mm::x16_at(srow, h * kHD + cols[u], side.cols)] = (_Float16) y;
      }
    }
  }
  if (over) atomicOr(side.overflow, 1);
}

}  // namespace

extern "C" bool m5_dsa_kv_store(const M5DsaBatch* b, const float* k, const float* v, uint32_t head_dim, M5KvFmt kv_fmt,
                                void* stream) {
  if (!b || !b->n_tokens || !b->kv_base || !b->seq_of || !b->pos_of || !b->pages || !k || !v || head_dim != 256u)
    return false;
  if (kv_fmt == M5_KV_FP8)
    dsa_kv_store_fp8_kernel<<<b->n_tokens, 128, 0, st(stream)>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                                 b->kv_page_stride, b->kv_base, k, v);
  else if (kv_fmt == M5_KV_BF16)
    dsa_kv_store_bf16_kernel<<<b->n_tokens, 256, 0, st(stream)>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                                  b->kv_page_stride, b->kv_base, k, v);
  else if (kv_fmt == M5_KV_Q4_0)
    dsa_kv_store_q4_0_kernel<<<b->n_tokens, 256, 0, st(stream)>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                                  b->kv_page_stride, b->kv_base, k, v);
  else
    return false;
  return ok();
}

extern "C" bool m5_dsa_ix_k_store(const M5DsaBatch* b, const float* ik_raw, const float* kn_w, const float* kn_b,
                                  float ix_eps, uint32_t ix_dim, void* stream) {
  if (!b || !b->n_tokens || !b->ix_base || !b->seq_of || !b->pos_of || !b->pages || !ik_raw || !kn_w || !kn_b ||
      ix_dim != 128u)
    return false;
  dsa_ix_k_store_kernel<<<b->n_tokens, 128, 0, st(stream)>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                             b->ix_page_stride, b->ix_base, ik_raw, kn_w, kn_b, ix_eps);
  return ok();
}

extern "C" bool m5_dsa_ix_q_prep(const float* iq_raw, const float* iw_raw, uint32_t n_tokens, uint32_t ix_heads,
                                 uint32_t ix_dim, float* iq_deq, float* iw_scaled, void* stream) {
  if (!iq_raw || !iw_raw || !iq_deq || !iw_scaled || !n_tokens || !ix_heads || ix_heads > 8u || ix_dim != 128u)
    return false;
  const float w_scale = 1.0f / sqrtf((float) (ix_heads * ix_dim));
  dsa_ix_q_prep_kernel<<<dim3(ix_heads, n_tokens), 128, 0, st(stream)>>>(iq_raw, iw_raw, ix_heads, w_scale, iq_deq,
                                                                         iw_scaled);
  return ok();
}

extern "C" uint64_t m5_dsa_ix_scratch(uint32_t max_tokens, uint32_t max_ctx) {
  return dsa_ix_meta_bytes(max_tokens, max_ctx) + (uint64_t) max_tokens * max_ctx * sizeof(float);
}

extern "C" bool m5_dsa_ix_select(const M5DsaBatch* b, const float* iq_deq, const float* iw_scaled, uint32_t ix_heads,
                                 uint32_t ix_dim, uint32_t topk, uint32_t max_ctx, bool read, int32_t* sel,
                                 int32_t* npick, void* scratch, void* stream) {
  if (!b || !b->n_tokens || !b->ix_base || !b->seq_of || !b->pos_of || !b->pages || !iq_deq || !iw_scaled || !sel ||
      !npick || !scratch || !ix_heads || ix_heads > 8u || ix_dim != 128u || !topk || !max_ctx)
    return false;
  const hipStream_t s = st(stream);
  const uint64_t meta_b = dsa_ix_meta_bytes(b->n_tokens, max_ctx);
  float* scores = (float*) ((uint8_t*) scratch + meta_b);

  if (read) {
    _Float16* q_f16 = (_Float16*) scratch;
    const uint64_t q_bytes = ((uint64_t) b->n_tokens * ix_heads * 128u * sizeof(_Float16) + 255ull) & ~255ull;
    float* w_eff = (float*) ((uint8_t*) scratch + q_bytes);
    dsa_ix_q_pack_f16_kernel<<<dim3(ix_heads, b->n_tokens), 128, 0, s>>>(iq_deq, iw_scaled, ix_heads, q_f16, w_eff);
    if (!ok()) return false;
    const dim3 wm_grid((max_ctx + kWmKeys - 1u) / kWmKeys, (b->n_tokens + kWmTok - 1u) / kWmTok);
    dsa_ix_score_wmma_kernel<<<wm_grid, 256, 0, s>>>(b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride,
                                                     b->ix_base, q_f16, w_eff, b->n_tokens, ix_heads, topk, max_ctx,
                                                     scores);
  } else {
    const uint32_t n_tiles = (max_ctx + 7u) >> 3;
    const uint32_t n_blks = n_tiles < kIxDecMaxBlks ? (n_tiles ? n_tiles : 1u) : kIxDecMaxBlks;
    const bool seq_grp = (ix_heads == 4u || ix_heads == 8u) && b->tok_off && b->tok_len && b->max_len > 1u &&
                         b->n_seqs > 0u && b->n_seqs <= launches::kMaxGridY;
    if (seq_grp) {
      const dim3 g(n_blks, (b->max_len + kIxDecGrp - 1u) / kIxDecGrp, b->n_seqs);
      if (ix_heads == 4u)
        dsa_ix_score_dec_seq_kernel<4u><<<g, kIxDecThreads, 0, s>>>(
            b->tok_off, b->tok_len, b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride, b->ix_base,
            iq_deq, iw_scaled, topk, max_ctx, scores);
      else
        dsa_ix_score_dec_seq_kernel<8u><<<g, kIxDecThreads, 0, s>>>(
            b->tok_off, b->tok_len, b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride, b->ix_base,
            iq_deq, iw_scaled, topk, max_ctx, scores);
    } else if (ix_heads == 4u && b->n_tokens > b->n_seqs) {
      const dim3 g(n_blks, (b->n_tokens + kIxDecGrp - 1u) / kIxDecGrp);
      dsa_ix_score_dec_grp_kernel<4u><<<g, kIxDecThreads, 0, s>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                                  b->ix_page_stride, b->ix_base, iq_deq, iw_scaled,
                                                                  b->n_tokens, topk, max_ctx, scores);
    } else if (ix_heads == 8u && b->n_tokens > b->n_seqs) {
      const dim3 g(n_blks, (b->n_tokens + kIxDecGrp - 1u) / kIxDecGrp);
      dsa_ix_score_dec_grp_kernel<8u><<<g, kIxDecThreads, 0, s>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                                  b->ix_page_stride, b->ix_base, iq_deq, iw_scaled,
                                                                  b->n_tokens, topk, max_ctx, scores);
    } else if (ix_heads == 4u) {
      dsa_ix_score_dec1_kernel<4u><<<dim3(n_blks, b->n_tokens), kIxDecThreads, 0, s>>>(
          b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride, b->ix_base, iq_deq, iw_scaled, ix_heads,
          topk, max_ctx, scores);
    } else {
      dsa_ix_score_dec1_kernel<8u><<<dim3(n_blks, b->n_tokens), kIxDecThreads, 0, s>>>(
          b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride, b->ix_base, iq_deq, iw_scaled, ix_heads,
          topk, max_ctx, scores);
    }
  }
  if (!ok()) return false;

  const uint32_t n_chunks = dsa_ix_sel_chunks(b->n_tokens, max_ctx, topk);
  const uint64_t ch_need = (uint64_t) b->n_tokens * n_chunks * (2ull * topk + 1ull) * sizeof(uint32_t);
  if (n_chunks >= 2u && ch_need <= meta_b) {
    uint32_t* ck = (uint32_t*) scratch;
    uint32_t* ci = ck + (uint64_t) b->n_tokens * n_chunks * topk;
    uint32_t* cc = ci + (uint64_t) b->n_tokens * n_chunks * topk;
    dsa_ix_sel_chunk_kernel<<<dim3(n_chunks, b->n_tokens), sel::kSelectThreads, 0, s>>>(
        b->pos_of, scores, topk, max_ctx, n_chunks, ck, ci, cc);
    if (!ok()) return false;
    dsa_ix_sel_merge_kernel<<<b->n_tokens, sel::kSelectThreads, 0, s>>>(b->pos_of, topk, n_chunks, sel, npick, ck, ci,
                                                                        cc);
    return ok();
  }
  dsa_ix_sel_single_kernel<<<b->n_tokens, sel::kSelectThreads, 0, s>>>(b->pos_of, scores, topk, max_ctx, sel, npick);
  return ok();
}

extern "C" uint64_t m5_dsa_attn_scratch(uint32_t max_tokens, uint32_t n_heads, uint32_t head_dim) {
  return (uint64_t) max_tokens * kAttnMaxChunks * n_heads * (head_dim + 2u) * sizeof(float);
}

template <int KV_FMT>
static bool launch_dsa_attn(const M5DsaBatch* b, const float* q, const int32_t* sel, const int32_t* npick,
                            uint32_t n_heads, uint32_t topk, float scale, bool read, float* out, const Q4xX16* side,
                            void* scratch, hipStream_t s) {
  int32_t* q_ovf = b->overflow ? b->overflow : (side ? side->overflow : nullptr);
  if (read) {
    if (n_heads == 16u) {
      const bool all_sparse = sel != nullptr && b->min_pos >= topk;
      if (b->n_tokens >= 2u && !all_sparse) {
        dsa_attn_wmma_dense2_kernel<KV_FMT><<<b->n_tokens / 2u, 256, 0, s>>>(
            b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, npick, b->n_tokens,
            scale, out, side_of(side), q_ovf);
        if (!ok()) return false;
        if (!sel && b->n_seqs == 1u && (b->n_tokens & 1u) == 0u) return true;
        dsa_attn_wmma_kernel<KV_FMT, 16u, true><<<b->n_tokens, 128, 0, s>>>(
            b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, sel, npick, b->n_tokens,
            topk, scale, out, side_of(side), q_ovf);
      } else {
        dsa_attn_wmma_kernel<KV_FMT, 16u, false><<<b->n_tokens, 128, 0, s>>>(
            b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, sel, npick, b->n_tokens,
            topk, scale, out, side_of(side), q_ovf);
      }
    } else {
      dsa_attn_wmma_kernel<KV_FMT, 32u, false><<<b->n_tokens, 256, 0, s>>>(
          b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, sel, npick, b->n_tokens,
          topk, scale, out, side_of(side), q_ovf);
    }
    return ok();
  }
  uint32_t eff_k = topk;
  if (b->max_pos > 0u && b->max_pos + 1u < eff_k) eff_k = b->max_pos + 1u;
  const uint32_t n_chunks = (eff_k + kAttnChunk - 1u) / kAttnChunk;
  if (n_heads == 16u)
    dsa_attn_split_kernel<KV_FMT, 16u><<<dim3(n_chunks, b->n_tokens), 256, 0, s>>>(
        b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, sel, npick, topk, scale,
        (float*) scratch);
  else
    dsa_attn_split_kernel<KV_FMT, 32u><<<dim3(n_chunks, b->n_tokens), 256, 0, s>>>(
        b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, sel, npick, topk, scale,
        (float*) scratch);
  if (!ok()) return false;
  dsa_attn_merge_kernel<<<dim3(n_heads, b->n_tokens), 256, 0, s>>>((const float*) scratch, n_chunks, out,
                                                                   side_of(side));
  return ok();
}

extern "C" bool m5_dsa_attn(const M5DsaBatch* b, const float* q, const int32_t* sel, const int32_t* npick,
                            uint32_t n_heads, uint32_t head_dim, uint32_t topk, M5KvFmt kv_fmt, bool read, float* out,
                            const Q4xX16* side, void* scratch, void* stream) {
  if (!b || !b->n_tokens || !b->kv_base || !b->seq_of || !b->pos_of || !b->pages || !q || (!read && !scratch) ||
      (sel && !npick) || (!out && (!side || !side->x16)) || !side_ok(side) || (n_heads != 16u && n_heads != 32u) ||
      head_dim != 256u || !topk || topk > kAttnMaxChunks * kAttnChunk)
    return false;
  const float scale = 1.0f / sqrtf((float) head_dim);
  const hipStream_t s = st(stream);
  if (kv_fmt == M5_KV_FP8)
    return launch_dsa_attn<M5_KV_FP8>(b, q, sel, npick, n_heads, topk, scale, read, out, side, scratch, s);
  if (kv_fmt == M5_KV_BF16)
    return launch_dsa_attn<M5_KV_BF16>(b, q, sel, npick, n_heads, topk, scale, read, out, side, scratch, s);
  if (kv_fmt == M5_KV_Q4_0)
    return launch_dsa_attn<M5_KV_Q4_0>(b, q, sel, npick, n_heads, topk, scale, read, out, side, scratch, s);
  return false;
}
