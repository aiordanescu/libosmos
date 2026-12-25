// Mistral 5 GDP (Gated DeltaProduct) Householder-3 linear attention kernels (include/osmos/gpu/m5_ops.h):
//   - m5_gdp_conv_silu: causal depthwise conv1d (k=4, raw pre-conv F32 ring state) + SiLU
//   - m5_gdp_recur: register-resident S[V=64, K=128] Householder-P recurrence (0-ULP identical prefill == decode)
//   - m5_gdp_o_gate_norm: Mamba2 gated per-head RMSNorm (SiLU gate BEFORE norm)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "port.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kConvThreads = 256;
constexpr uint32_t kConvChunk = 32;
constexpr uint32_t kMaxConv = 8;
constexpr uint32_t kMaxHH = 8;
constexpr float kL2NormEps = 1e-6f;  // GDP Q/K L2-norm denominator epsilon (upstream Mistral-5)

// ---- Causal depthwise conv1d + SiLU with ring-buffered pre-conv state ----
// conv_states[s] layout: [n_slots][d_conv][k_m1], where slot = (pos % n_slots) stores the state AFTER token `pos`
// (for pos0 < 0, initial state is zeros). Tap 0 is oldest, tap k_conv-1 is newest (current token).
__global__ __launch_bounds__(kConvThreads) void gdp_conv_silu_kernel(const uint32_t* tok_off, const uint32_t* tok_len,
                                                                     const int32_t* pos0_arr, uint32_t n_slots,
                                                                     float* const* conv_states, const float* qkv_in,
                                                                     const float* conv_w, uint32_t d_conv,
                                                                     uint32_t k_conv, float* qkv_out) {
  const uint32_t s = blockIdx.y;
  const uint32_t c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= d_conv) return;

  const uint32_t off = tok_off[s];
  const uint32_t len = tok_len[s];
  if (!len) return;
  const int32_t pos0 = pos0_arr[s];
  const uint32_t km1 = k_conv - 1u;
  float* st_base = conv_states[s];

  float w[kMaxConv];
  for (uint32_t j = 0; j < k_conv; j++) w[j] = conv_w[(uint64_t) c * k_conv + j];

  float win[kMaxConv];
  if (pos0 >= 0) {
    const uint32_t slot0 = (uint32_t) pos0 % n_slots;
    const float* prev = st_base + ((uint64_t) slot0 * d_conv + c) * km1;
    for (uint32_t j = 0; j < km1; j++) win[j] = prev[j];
  } else {
    for (uint32_t j = 0; j < km1; j++) win[j] = 0.0f;
  }

  const uint32_t save_from = len > n_slots ? (len - n_slots) : 0u;
  for (uint32_t t = 0; t < len; t++) {
    const float cur = qkv_in[(uint64_t) (off + t) * d_conv + c];
    win[km1] = cur;
    float acc = 0.0f;
    for (uint32_t j = 0; j < k_conv; j++) acc = fmaf(win[j], w[j], acc);
    qkv_out[(uint64_t) (off + t) * d_conv + c] = silu(acc);
    for (uint32_t j = 0; j < km1; j++) win[j] = win[j + 1u];
    if (t >= save_from) {
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      const uint32_t slot = pos % n_slots;
      float* dst = st_base + ((uint64_t) slot * d_conv + c) * km1;
      for (uint32_t j = 0; j < km1; j++) dst[j] = win[j];
    }
  }
}

// Prologue tap src_t (-km1..-1) of a chunk-0 window, by unrolled select (a runtime index would spill win[] to scratch)
template <uint32_t N>
__device__ __forceinline__ float conv_tap(const float (&win)[N], uint32_t km1, int32_t src_t) {
  const uint32_t k = (uint32_t) ((int32_t) km1 + src_t);
  float v = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < N; j++)
    if (j == k) v = win[j];
  return v;
}

// Prefill token-chunked parallel depthwise conv1d + SiLU (kConvChunk=32 tokens/block, 0-ULP identical to serial).
// Specialized for K_CONST=4 (Nano & Flash exact conv width) so w[4]/win[4] stay 100% in VGPRs with zero scratch spills!
template <uint32_t K_CONST>
__global__ __launch_bounds__(kConvThreads) void gdp_conv_silu_chunk_kernel(
    const uint32_t* tok_off, const uint32_t* tok_len, const int32_t* pos0_arr, uint32_t n_slots,
    float* const* conv_states, const float* qkv_in, const float* conv_w, uint32_t d_conv, uint32_t k_conv_arg,
    float* qkv_out) {
  constexpr uint32_t kArr = K_CONST ? K_CONST : kMaxConv;
  const uint32_t k_conv = K_CONST ? K_CONST : k_conv_arg;
  const uint32_t s = blockIdx.z;
  const uint32_t c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= d_conv) return;

  const uint32_t len = tok_len[s];
  const uint32_t t0 = blockIdx.y * kConvChunk;
  if (t0 >= len) return;
  const uint32_t t1 = t0 + kConvChunk < len ? t0 + kConvChunk : len;
  const uint32_t off = tok_off[s];
  const int32_t pos0 = pos0_arr[s];
  const uint32_t km1 = k_conv - 1u;
  float* st_base = conv_states[s];

  float w[kArr];
#pragma unroll
  for (uint32_t j = 0; j < kArr; j++) {
    if (!K_CONST && j >= k_conv) break;
    w[j] = conv_w[(uint64_t) c * k_conv + j];
  }

  const float* prev =
      (t0 < km1 && pos0 >= 0) ? st_base + ((uint64_t) ((uint32_t) pos0 % n_slots) * d_conv + c) * km1 : nullptr;
  float win[kArr];
#pragma unroll
  for (uint32_t j = 0; j < kArr - 1u; j++) {
    if (!K_CONST && j >= km1) break;
    const int32_t src_t = (int32_t) t0 - (int32_t) (km1 - j);
    if (src_t >= 0)
      win[j] = qkv_in[(uint64_t) (off + (uint32_t) src_t) * d_conv + c];
    else
      win[j] = prev ? prev[(uint32_t) ((int32_t) km1 + src_t)] : 0.0f;
  }

  // Ring saves: only the t0 == 0 block writes the ring, after its prologue loaded slot pos0 % n_slots into win[], so
  // the one save that lands on that slot (t + 1 == 0 mod n_slots) can never race another block's read of it.
  if (t0 == 0u) {
    for (uint32_t t = len > n_slots ? len - n_slots : 0u; t < len; t++) {
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      float* dst = st_base + ((uint64_t) (pos % n_slots) * d_conv + c) * km1;
      for (uint32_t j = 0; j < km1; j++) {
        const int32_t src_t = (int32_t) t - (int32_t) km1 + 1 + (int32_t) j;
        dst[j] = src_t >= 0 ? qkv_in[(uint64_t) (off + (uint32_t) src_t) * d_conv + c] : conv_tap(win, km1, src_t);
      }
    }
  }
  for (uint32_t t = t0; t < t1; t++) {
    const float cur = qkv_in[(uint64_t) (off + t) * d_conv + c];
    if constexpr (K_CONST == 4u) {
      const float acc = fmaf(cur, w[3], fmaf(win[2], w[2], fmaf(win[1], w[1], fmaf(win[0], w[0], 0.0f))));
      qkv_out[(uint64_t) (off + t) * d_conv + c] = silu(acc);
      win[0] = win[1], win[1] = win[2], win[2] = cur;
    } else {
      win[km1] = cur;
      float acc = 0.0f;
      for (uint32_t j = 0; j < k_conv; j++) acc = fmaf(win[j], w[j], acc);
      qkv_out[(uint64_t) (off + t) * d_conv + c] = silu(acc);
      for (uint32_t j = 0; j < km1; j++) win[j] = win[j + 1u];
    }
  }
}

// Fused single-wave depthwise conv1d (k=4) + SiLU + Q/K L2-norm + decay/beta gate prep (32 lanes x 4 channels = 128
// channels/block, extra block blk == d_conv/128 prepares decay/beta gates in parallel): ZERO __syncthreads(), ZERO
// stack spills, 100% coalesced float4 loads/stores, 0-ULP identical to conv_silu + inline norm4 + gates!
__global__ __launch_bounds__(32, 8) void gdp_conv_norm_p3_kernel(const uint32_t* tok_off, const uint32_t* tok_len,
                                                                 const int32_t* pos0_arr, uint32_t n_slots,
                                                                 float* const* conv_states, const float* qkv_in,
                                                                 const float* conv_w, uint32_t d_conv, uint32_t H,
                                                                 float* qkv_out, const float* db_packed,
                                                                 float* decay_out, float* beta_out, const float* a_log,
                                                                 const float* dt_bias, float decay_min,
                                                                 uint32_t c_start, uint32_t c_len) {
  const uint32_t blk = blockIdx.x;  // 0..H-1: Q, H..4H-1: K[0..2], 4H..gx-1: V[0..2], gx: decay/beta gates
  const uint32_t s = blockIdx.z;
  const uint32_t lane = threadIdx.x;

  const uint32_t len = tok_len[s];
  const uint32_t end = c_len ? (c_start + c_len < len ? c_start + c_len : len) : len;
  const uint32_t t0 = c_start + blockIdx.y * kConvChunk;
  if (t0 >= end) return;
  const uint32_t t1 = t0 + kConvChunk < end ? t0 + kConvChunk : end;
  const uint32_t off = tok_off[s];

  if (blk == (d_conv >> 7)) {
    const uint32_t hp = H * 3u, stride = H + hp;
    const uint32_t end_g = c_len ? len : t1;
    const uint32_t step_g = gridDim.y * kConvChunk;
    for (uint32_t h = lane; h < H; h += 32u) {
      const float a_exp = -expf(a_log[h]);
      const float dt_b = dt_bias[h];
      for (uint32_t bt = t0; bt < end_g; bt += step_g) {
        const uint32_t bt1 = bt + kConvChunk < end_g ? bt + kConvChunk : end_g;
        for (uint32_t t = bt; t < bt1; t++) {
          const uint32_t tok = off + t;
          const float raw = db_packed ? db_packed[(uint64_t) tok * stride + h] : decay_out[(uint64_t) tok * H + h];
          float g = a_exp * softplus(raw + dt_b);
          if (g < decay_min) g = decay_min;
          decay_out[(uint64_t) tok * H + h] = expf(g);
          const uint64_t boff = (uint64_t) tok * hp + h * 3u;
          const uint64_t doff = (uint64_t) tok * stride + H + h * 3u;
          beta_out[boff + 0u] = sigmoid(db_packed ? db_packed[doff + 0u] : beta_out[boff + 0u]);
          beta_out[boff + 1u] = sigmoid(db_packed ? db_packed[doff + 1u] : beta_out[boff + 1u]);
          beta_out[boff + 2u] = sigmoid(db_packed ? db_packed[doff + 2u] : beta_out[boff + 2u]);
        }
      }
    }
    return;
  }

  const uint32_t c0 = blk * 128u + lane * 4u;
  if (c0 >= d_conv) return;

  const int32_t pos0 = pos0_arr[s];
  float* st_base = conv_states[s];
  const bool do_norm = blk < 4u * H;
  const float extra_scale = blk < H ? rsqrtf(128.0f) : 1.0f;

  // Decode fast path (t0 == 0 && len == 1): 3x coalesced float4 ring loads/stores (0-ULP, 0 stack spills).
  // (c0 is a multiple of 4 -> c0 * 3 is a multiple of 12 floats = 48 bytes -> always 16-byte aligned!)
  if (t0 == 0u && len == 1u) {
    const float4 w0 = *(const float4*) (conv_w + (uint64_t) (c0 + 0u) * 4u);
    const float4 w1 = *(const float4*) (conv_w + (uint64_t) (c0 + 1u) * 4u);
    const float4 w2 = *(const float4*) (conv_w + (uint64_t) (c0 + 2u) * 4u);
    const float4 w3 = *(const float4*) (conv_w + (uint64_t) (c0 + 3u) * 4u);
    float4 p0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 p1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 p2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (pos0 >= 0) {
      const float4* pb = (const float4*) (st_base + ((uint64_t) ((uint32_t) pos0 % n_slots) * d_conv + c0) * 3u);
      p0 = pb[0], p1 = pb[1], p2 = pb[2];
    }
    const float4 cur = *(const float4*) (qkv_in + (uint64_t) off * d_conv + c0);
    const uint32_t pos = (uint32_t) (pos0 + 1);
    float4* dst4 = (float4*) (st_base + ((uint64_t) (pos % n_slots) * d_conv + c0) * 3u);
    dst4[0] = make_float4(p0.y, p0.z, cur.x, p1.x);
    dst4[1] = make_float4(p1.y, cur.y, p1.w, p2.x);
    dst4[2] = make_float4(cur.z, p2.z, p2.w, cur.w);
    const float a0 = fmaf(cur.x, w0.w, fmaf(p0.z, w0.z, fmaf(p0.y, w0.y, fmaf(p0.x, w0.x, 0.0f))));
    const float a1 = fmaf(cur.y, w1.w, fmaf(p1.y, w1.z, fmaf(p1.x, w1.y, fmaf(p0.w, w1.x, 0.0f))));
    const float a2 = fmaf(cur.z, w2.w, fmaf(p2.x, w2.z, fmaf(p1.w, w2.y, fmaf(p1.z, w2.x, 0.0f))));
    const float a3 = fmaf(cur.w, w3.w, fmaf(p2.w, w3.z, fmaf(p2.z, w3.y, fmaf(p2.y, w3.x, 0.0f))));
    float4 cv = make_float4(silu(a0), silu(a1), silu(a2), silu(a3));
    if (do_norm) {
      float ss = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
      ss += osmos_shfl_xor_f(ss, 16);
      ss += osmos_shfl_xor_f(ss, 8);
      ss += osmos_shfl_xor_f(ss, 4);
      ss += osmos_shfl_xor_f(ss, 2);
      ss += osmos_shfl_xor_f(ss, 1);
      const float inv = rsqrtf(ss + kL2NormEps) * extra_scale;
      cv = make_float4(cv.x * inv, cv.y * inv, cv.z * inv, cv.w * inv);
    }
    *(float4*) (qkv_out + (uint64_t) off * d_conv + c0) = cv;
    return;
  }

  float v0x = 0.0f, v0y = 0.0f, v0z = 0.0f, v0w = 0.0f;
  float v1x = 0.0f, v1y = 0.0f, v1z = 0.0f, v1w = 0.0f;
  float v2x = 0.0f, v2y = 0.0f, v2z = 0.0f, v2w = 0.0f;
  if (t0 >= 3u) {
    const float4 q0 = *(const float4*) (qkv_in + (uint64_t) (off + t0 - 3u) * d_conv + c0);
    const float4 q1 = *(const float4*) (qkv_in + (uint64_t) (off + t0 - 2u) * d_conv + c0);
    const float4 q2 = *(const float4*) (qkv_in + (uint64_t) (off + t0 - 1u) * d_conv + c0);
    v0x = q0.x, v0y = q0.y, v0z = q0.z, v0w = q0.w;
    v1x = q1.x, v1y = q1.y, v1z = q1.z, v1w = q1.w;
    v2x = q2.x, v2y = q2.y, v2z = q2.z, v2w = q2.w;
  } else {
    if (pos0 >= 0) {
      const float4* pb = (const float4*) (st_base + ((uint64_t) ((uint32_t) pos0 % n_slots) * d_conv + c0) * 3u);
      const float4 p0 = pb[0], p1 = pb[1], p2 = pb[2];
      v0x = p0.x, v0y = p0.w, v0z = p1.z, v0w = p2.y;
      v1x = p0.y, v1y = p1.x, v1z = p1.w, v1w = p2.z;
      v2x = p0.z, v2y = p1.y, v2z = p2.x, v2w = p2.w;
    }
    if (t0 == 1u) {
      v0x = v1x, v0y = v1y, v0z = v1z, v0w = v1w;
      v1x = v2x, v1y = v2y, v1z = v2z, v1w = v2w;
      const float4 q0 = *(const float4*) (qkv_in + (uint64_t) off * d_conv + c0);
      v2x = q0.x, v2y = q0.y, v2z = q0.z, v2w = q0.w;
    } else if (t0 == 2u) {
      v0x = v2x, v0y = v2y, v0z = v2z, v0w = v2w;
      const float4 q0 = *(const float4*) (qkv_in + (uint64_t) off * d_conv + c0);
      const float4 q1 = *(const float4*) (qkv_in + (uint64_t) (off + 1u) * d_conv + c0);
      v1x = q0.x, v1y = q0.y, v1z = q0.z, v1w = q0.w;
      v2x = q1.x, v2y = q1.y, v2z = q1.z, v2w = q1.w;
    }
  }

  // Ring saves: only the t0 == 0 block writes the ring, after its prologue loaded slot pos0 % n_slots into v*, so
  // the one save that lands on that slot (t + 1 == 0 mod n_slots) can never race another block's read of it.
  if (t0 == 0u) {
    for (uint32_t t = len > n_slots ? len - n_slots : 0u; t < len; t++) {
      const float4 sw0 = t >= 2u ? *(const float4*) (qkv_in + (uint64_t) (off + t - 2u) * d_conv + c0)
                                 : (t == 1u ? make_float4(v2x, v2y, v2z, v2w) : make_float4(v1x, v1y, v1z, v1w));
      const float4 sw1 =
          t >= 1u ? *(const float4*) (qkv_in + (uint64_t) (off + t - 1u) * d_conv + c0) : make_float4(v2x, v2y, v2z, v2w);
      const float4 sw2 = *(const float4*) (qkv_in + (uint64_t) (off + t) * d_conv + c0);
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      float4* dst4 = (float4*) (st_base + ((uint64_t) (pos % n_slots) * d_conv + c0) * 3u);
      dst4[0] = make_float4(sw0.x, sw1.x, sw2.x, sw0.y);
      dst4[1] = make_float4(sw1.y, sw2.y, sw0.z, sw1.z);
      dst4[2] = make_float4(sw2.z, sw0.w, sw1.w, sw2.w);
    }
  }
  // Load conv weights AFTER ring saves to keep peak live VGPRs low and eliminate stack spills in the inner loop
  const float4 w0 = *(const float4*) (conv_w + (uint64_t) (c0 + 0u) * 4u);
  const float4 w1 = *(const float4*) (conv_w + (uint64_t) (c0 + 1u) * 4u);
  const float4 w2 = *(const float4*) (conv_w + (uint64_t) (c0 + 2u) * 4u);
  const float4 w3 = *(const float4*) (conv_w + (uint64_t) (c0 + 3u) * 4u);
  for (uint32_t t = t0; t < t1; t++) {
    const float4 cur = *(const float4*) (qkv_in + (uint64_t) (off + t) * d_conv + c0);
    const float a0 = fmaf(cur.x, w0.w, fmaf(v2x, w0.z, fmaf(v1x, w0.y, fmaf(v0x, w0.x, 0.0f))));
    const float a1 = fmaf(cur.y, w1.w, fmaf(v2y, w1.z, fmaf(v1y, w1.y, fmaf(v0y, w1.x, 0.0f))));
    const float a2 = fmaf(cur.z, w2.w, fmaf(v2z, w2.z, fmaf(v1z, w2.y, fmaf(v0z, w2.x, 0.0f))));
    const float a3 = fmaf(cur.w, w3.w, fmaf(v2w, w3.z, fmaf(v1w, w3.y, fmaf(v0w, w3.x, 0.0f))));
    float4 cv = make_float4(silu(a0), silu(a1), silu(a2), silu(a3));
    if (do_norm) {
      float ss = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
      ss += osmos_shfl_xor_f(ss, 16);
      ss += osmos_shfl_xor_f(ss, 8);
      ss += osmos_shfl_xor_f(ss, 4);
      ss += osmos_shfl_xor_f(ss, 2);
      ss += osmos_shfl_xor_f(ss, 1);
      const float inv = rsqrtf(ss + kL2NormEps) * extra_scale;
      cv = make_float4(cv.x * inv, cv.y * inv, cv.z * inv, cv.w * inv);
    }
    *(float4*) (qkv_out + (uint64_t) (off + t - c_start) * d_conv + c0) = cv;
    v0x = v1x, v0y = v1y, v0z = v1z, v0w = v1w;
    v1x = v2x, v1y = v2y, v1z = v2z, v1w = v2w;
    v2x = cur.x, v2y = cur.y, v2z = cur.z, v2w = cur.w;
  }
}

// ---- Single-wave SPLIT Register-Resident GDP Householder-3 Recurrence (K=128, V=64, P=3) ----
// 32 threads = 1 wave/block, ZERO __syncthreads(), 2 KB LDS, software-prefetched next-token loads, fused decay+p0 /
// p0+p1 / p1+p2 / p2+readout passes with RDNA3 VOPD dual-issue, split hot/keep loops -> 0-ULP prefill == decode!
template <uint32_t SPLIT, bool PRENORM>
__global__ __launch_bounds__(32) void gdp_recur_split_p3_kernel(const uint32_t* tok_off, const uint32_t* tok_len,
                                                                const int32_t* pos0_arr, uint32_t n_slots,
                                                                float* const* ssm_states, const float* qkv,
                                                                const float* decay_in, const float* beta_in,
                                                                const float* a_log, const float* dt_bias,
                                                                float decay_min, uint32_t H, float* out,
                                                                uint32_t c_start, uint32_t c_len) {
  static_assert(SPLIT == 8u || SPLIT == 16u || SPLIT == 32u || SPLIT == 64u, "SPLIT=8, 16, 32, or 64");
  constexpr uint32_t KDIM = 128u, VDIM = 64u, P = 3u;
  constexpr uint32_t kSub = SPLIT == 64u ? 32u : (SPLIT == 32u ? 16u : (SPLIT == 16u ? 8u : 4u));
  constexpr uint32_t kVecs = KDIM / (kSub * 4u);  // 1, 2, 4, or 8 float4s/lane
  __shared__ float4 sh_q[SPLIT == 64u ? 1u : (KDIM / 4u)];
  __shared__ float4 sh_k[P][SPLIT == 64u ? 1u : (KDIM / 4u)];

  const uint32_t h = blockIdx.x;
  const uint32_t vb = blockIdx.y;
  const uint32_t s = blockIdx.z;
  const uint32_t lane = threadIdx.x;
  const uint32_t v_row = vb * (VDIM / SPLIT) + (lane / kSub);  // 0..63
  const uint32_t tk = lane & (kSub - 1u);

  const uint32_t off = tok_off[s];
  const uint32_t total_len = tok_len[s];
  const uint32_t len = c_len ? (c_start < total_len ? (total_len - c_start < c_len ? total_len - c_start : c_len) : 0u)
                             : total_len;
  if (!len) return;
  const int32_t pos0 = pos0_arr[s] + (int32_t) c_start;

  const uint32_t q_off = 0u;
  const uint32_t k_off = H * KDIM;
  const uint32_t v_off = H * KDIM + H * P * KDIM;
  const uint32_t d_conv = v_off + H * P * VDIM;
  const float a_exp = PRENORM ? 0.0f : -expf(a_log[h]);
  const float dt_b = PRENORM ? 0.0f : dt_bias[h];
  const float q_scale = rsqrtf((float) KDIM);

  float4 Sreg[kVecs];
  float* st_base = ssm_states[s];
  const uint64_t head_elems = (uint64_t) VDIM * KDIM;
  const uint64_t slot_elems = (uint64_t) H * head_elems;
  if (pos0 >= 0) {
    const uint32_t slot0 = (uint32_t) pos0 % n_slots;
    const float4* src4 =
        (const float4*) (st_base + (uint64_t) slot0 * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM);
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) Sreg[j] = src4[j * kSub + tk];
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) Sreg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  struct TokRaw {
    float4 q, k0, k1, k2;
    float v0, v1, v2, dec, b0, b1, b2;
  };
  auto fetch_raw = [&](uint32_t tok) {
    const uint32_t gtok = tok + c_start;
    const float* row = qkv + (uint64_t) tok * d_conv;
    TokRaw r;
    r.q = *(const float4*) (row + q_off + h * KDIM + lane * 4u);
    r.k0 = *(const float4*) (row + k_off + (h * 3u + 0u) * KDIM + lane * 4u);
    r.k1 = *(const float4*) (row + k_off + (h * 3u + 1u) * KDIM + lane * 4u);
    r.k2 = *(const float4*) (row + k_off + (h * 3u + 2u) * KDIM + lane * 4u);
    r.v0 = row[v_off + (h * 3u + 0u) * VDIM + v_row];
    r.v1 = row[v_off + (h * 3u + 1u) * VDIM + v_row];
    r.v2 = row[v_off + (h * 3u + 2u) * VDIM + v_row];
    if constexpr (PRENORM) {
      const float* bp = beta_in + (uint64_t) gtok * (H * 3u) + h * 3u;
      r.dec = decay_in[(uint64_t) gtok * H + h];
      r.b0 = bp[0], r.b1 = bp[1], r.b2 = bp[2];
    } else {
      r.dec = (lane == 0u) ? decay_in[(uint64_t) gtok * H + h] : 0.0f;
      r.b0 = (lane < 3u) ? beta_in[(uint64_t) gtok * (H * 3u) + h * 3u + lane] : 0.0f;
      r.b1 = 0.0f, r.b2 = 0.0f;
    }
    return r;
  };
  auto norm4 = [](float4 v, float extra_scale) {
    float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    ss += osmos_shfl_xor_f(ss, 16);
    ss += osmos_shfl_xor_f(ss, 8);
    ss += osmos_shfl_xor_f(ss, 4);
    ss += osmos_shfl_xor_f(ss, 2);
    ss += osmos_shfl_xor_f(ss, 1);
    const float inv = rsqrtf(ss + kL2NormEps) * extra_scale;
    return make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  };

  TokRaw cur = fetch_raw(off);
  auto step = [&](uint32_t t, auto do_store) {
    const uint32_t tok = off + t;
    float dec, b0, b1, b2, v0, v1, v2;
    float4 q64, k0_64, k1_64, k2_64;
    if constexpr (PRENORM) {
      if constexpr (SPLIT == 64u) {
        q64 = cur.q, k0_64 = cur.k0, k1_64 = cur.k1, k2_64 = cur.k2;
      } else {
        sh_q[lane] = cur.q;
        sh_k[0][lane] = cur.k0;
        sh_k[1][lane] = cur.k1;
        sh_k[2][lane] = cur.k2;
      }
      if constexpr (!osmos_cuda) {
        dec = __builtin_bit_cast(float, osmos_readfirstlane(__builtin_bit_cast(int, cur.dec)));
        b0 = __builtin_bit_cast(float, osmos_readfirstlane(__builtin_bit_cast(int, cur.b0)));
        b1 = __builtin_bit_cast(float, osmos_readfirstlane(__builtin_bit_cast(int, cur.b1)));
        b2 = __builtin_bit_cast(float, osmos_readfirstlane(__builtin_bit_cast(int, cur.b2)));
      } else {
        dec = cur.dec, b0 = cur.b0, b1 = cur.b1, b2 = cur.b2;
      }
      v0 = cur.v0, v1 = cur.v1, v2 = cur.v2;
      if (t + 1u < len) cur = fetch_raw(tok + 1u);
    } else {
      const TokRaw r = cur;
      if (t + 1u < len) cur = fetch_raw(tok + 1u);
      v0 = r.v0, v1 = r.v1, v2 = r.v2;
      if constexpr (SPLIT == 64u) {
        q64 = norm4(r.q, q_scale);
        k0_64 = norm4(r.k0, 1.0f);
        k1_64 = norm4(r.k1, 1.0f);
        k2_64 = norm4(r.k2, 1.0f);
      } else {
        sh_q[lane] = norm4(r.q, q_scale);
        sh_k[0][lane] = norm4(r.k0, 1.0f);
        sh_k[1][lane] = norm4(r.k1, 1.0f);
        sh_k[2][lane] = norm4(r.k2, 1.0f);
      }
      float dec_l0 = 0.0f;
      if (lane == 0u) {
        float g = a_exp * softplus(r.dec + dt_b);
        if (g < decay_min) g = decay_min;
        dec_l0 = expf(g);
      }
      dec = osmos_shfl_f(dec_l0, 0);
      const float b_my = (lane < 3u) ? sigmoid(r.b0) : 0.0f;
      b0 = osmos_shfl_f(b_my, 0);
      b1 = osmos_shfl_f(b_my, 1);
      b2 = osmos_shfl_f(b_my, 2);
    }
    if constexpr (SPLIT != 64u) osmos_wave_barrier();

    // Pass 1: Fused decay + p=0 projection (SPLIT=64 keeps all q/k0..k2 in registers with zero LDS/barriers!)
    const float dec_s = osmos_cuda ? dec : __builtin_bit_cast(float, osmos_readfirstlane(__builtin_bit_cast(int, dec)));
    float dec_v = dec;
    if constexpr (!osmos_cuda) osmos_keep(dec_v);
    float4 k0r[kVecs], k1r[kVecs], k2r[kVecs];
    if constexpr (SPLIT == 64u) {
      k0r[0] = k0_64, k1r[0] = k1_64, k2r[0] = k2_64;
    } else if constexpr (SPLIT == 32u) {
#pragma unroll
      for (uint32_t j = 0; j < kVecs; j++) {
        k0r[j] = sh_k[0][j * kSub + tk];
        k1r[j] = sh_k[1][j * kSub + tk];
        k2r[j] = sh_k[2][j * kSub + tk];
      }
    }
    float proj0 = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) {
      const float4 k0v = (SPLIT >= 32u) ? k0r[j] : sh_k[0][j * kSub + tk];
      const float sx = Sreg[j].x * dec_s, sy = Sreg[j].y * dec_v;
      const float sz = Sreg[j].z * dec_s, sw = Sreg[j].w * dec_v;
      Sreg[j] = make_float4(sx, sy, sz, sw);
      proj0 = fmaf(sx, k0v.x, proj0);
      proj0 = fmaf(sy, k0v.y, proj0);
      proj0 = fmaf(sz, k0v.z, proj0);
      proj0 = fmaf(sw, k0v.w, proj0);
    }
    proj0 += osmos_shfl_xor_f(proj0, 1);
    proj0 += osmos_shfl_xor_f(proj0, 2);
    if constexpr (kSub >= 8u) proj0 += osmos_shfl_xor_f(proj0, 4);
    if constexpr (kSub >= 16u) proj0 += osmos_shfl_xor_f(proj0, 8);
    if constexpr (kSub >= 32u) proj0 += osmos_shfl_xor_f(proj0, 16);
    const float d0_a = (v0 - proj0) * b0;
    float d0_b = d0_a;
    if constexpr (!osmos_cuda) osmos_keep(d0_b);

    // Pass 2: Fused p=0 rank-1 update + p=1 projection
    float proj1 = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) {
      const float4 k0v = (SPLIT >= 32u) ? k0r[j] : sh_k[0][j * kSub + tk];
      const float4 k1v = (SPLIT >= 32u) ? k1r[j] : sh_k[1][j * kSub + tk];
      const float sx = fmaf(d0_a, k0v.x, Sreg[j].x), sy = fmaf(d0_b, k0v.y, Sreg[j].y);
      const float sz = fmaf(d0_a, k0v.z, Sreg[j].z), sw = fmaf(d0_b, k0v.w, Sreg[j].w);
      Sreg[j] = make_float4(sx, sy, sz, sw);
      proj1 = fmaf(sx, k1v.x, proj1);
      proj1 = fmaf(sy, k1v.y, proj1);
      proj1 = fmaf(sz, k1v.z, proj1);
      proj1 = fmaf(sw, k1v.w, proj1);
    }
    proj1 += osmos_shfl_xor_f(proj1, 1);
    proj1 += osmos_shfl_xor_f(proj1, 2);
    if constexpr (kSub >= 8u) proj1 += osmos_shfl_xor_f(proj1, 4);
    if constexpr (kSub >= 16u) proj1 += osmos_shfl_xor_f(proj1, 8);
    if constexpr (kSub >= 32u) proj1 += osmos_shfl_xor_f(proj1, 16);
    const float d1_a = (v1 - proj1) * b1;
    float d1_b = d1_a;
    if constexpr (!osmos_cuda) osmos_keep(d1_b);

    // Pass 3: Fused p=1 rank-1 update + p=2 projection
    float proj2 = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) {
      const float4 k1v = (SPLIT >= 32u) ? k1r[j] : sh_k[1][j * kSub + tk];
      const float4 k2v = (SPLIT >= 32u) ? k2r[j] : sh_k[2][j * kSub + tk];
      const float sx = fmaf(d1_a, k1v.x, Sreg[j].x), sy = fmaf(d1_b, k1v.y, Sreg[j].y);
      const float sz = fmaf(d1_a, k1v.z, Sreg[j].z), sw = fmaf(d1_b, k1v.w, Sreg[j].w);
      Sreg[j] = make_float4(sx, sy, sz, sw);
      proj2 = fmaf(sx, k2v.x, proj2);
      proj2 = fmaf(sy, k2v.y, proj2);
      proj2 = fmaf(sz, k2v.z, proj2);
      proj2 = fmaf(sw, k2v.w, proj2);
    }
    proj2 += osmos_shfl_xor_f(proj2, 1);
    proj2 += osmos_shfl_xor_f(proj2, 2);
    if constexpr (kSub >= 8u) proj2 += osmos_shfl_xor_f(proj2, 4);
    if constexpr (kSub >= 16u) proj2 += osmos_shfl_xor_f(proj2, 8);
    if constexpr (kSub >= 32u) proj2 += osmos_shfl_xor_f(proj2, 16);
    const float d2_a = (v2 - proj2) * b2;
    float d2_b = d2_a;
    if constexpr (!osmos_cuda) osmos_keep(d2_b);

    // Pass 4: Fused p=2 rank-1 update + readout
    float o = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) {
      const float4 k2v = (SPLIT >= 32u) ? k2r[j] : sh_k[2][j * kSub + tk];
      const float4 qv = (SPLIT == 64u) ? q64 : sh_q[j * kSub + tk];
      const float sx = fmaf(d2_a, k2v.x, Sreg[j].x), sy = fmaf(d2_b, k2v.y, Sreg[j].y);
      const float sz = fmaf(d2_a, k2v.z, Sreg[j].z), sw = fmaf(d2_b, k2v.w, Sreg[j].w);
      Sreg[j] = make_float4(sx, sy, sz, sw);
      o = fmaf(sx, qv.x, o);
      o = fmaf(sy, qv.y, o);
      o = fmaf(sz, qv.z, o);
      o = fmaf(sw, qv.w, o);
    }
    o += osmos_shfl_xor_f(o, 1);
    o += osmos_shfl_xor_f(o, 2);
    if constexpr (kSub >= 8u) o += osmos_shfl_xor_f(o, 4);
    if constexpr (kSub >= 16u) o += osmos_shfl_xor_f(o, 8);
    if constexpr (kSub >= 32u) o += osmos_shfl_xor_f(o, 16);
    if (tk == 0u) out[(uint64_t) tok * (H * VDIM) + h * VDIM + v_row] = o;
    if constexpr (SPLIT != 64u) osmos_wave_barrier();

    if constexpr (decltype(do_store)::value) {
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      const uint32_t slot = pos % n_slots;
      float4* dst4 =
          (float4*) (st_base + (uint64_t) slot * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM);
#pragma unroll
      for (uint32_t j = 0; j < kVecs; j++) dst4[j * kSub + tk] = Sreg[j];
    }
  };

  const uint32_t save_from_g = total_len > n_slots ? (total_len - n_slots) : 0u;
  const uint32_t save_from_l = save_from_g > c_start ? (save_from_g - c_start) : 0u;
  const uint32_t save_from =
      save_from_l < len ? save_from_l : ((c_start + len < total_len) ? (len - 1u) : len);
  for (uint32_t t = 0; t < save_from; t++) step(t, std::false_type{});
  for (uint32_t t = save_from; t < len; t++) step(t, std::true_type{});
}

#if defined(__CUDACC__)
// ---- Multi-Warp Ping-Pong Shared-QKV GDP Householder-3 Recurrence (K=128, V=64, P=3) ----
// NW=4 (128 threads, 1024 CTAs = 6 CTAs/SM) wins prefill (smaller barriers + 2x more independent CTAs across 2048 steps);
// NW=8 (256 threads, 512 CTAs = 3 CTAs/SM) wins decode/verify (2x less qkv traffic for len <= 16).
// All NW warps share ONE 4 KB ping-pong LDS for (q, k0, k1, k2); per-warp v0..v2 and dec/beta0..2 stay in registers via __ldg.
template <bool PRENORM, uint32_t NW>
__global__ __launch_bounds__(NW * 32) void gdp_recur_p3_mw_kernel(const uint32_t* tok_off, const uint32_t* tok_len,
                                                                  const int32_t* pos0_arr, uint32_t n_slots,
                                                                  float* const* ssm_states, const float* qkv,
                                                                  const float* decay_in, const float* beta_in,
                                                                  const float* a_log, const float* dt_bias,
                                                                  float decay_min, uint32_t H, float* out) {
  static_assert(NW == 4u || NW == 8u, "NW must be 4 or 8");
  constexpr uint32_t KDIM = 128u, VDIM = 64u, P = 3u;
  __shared__ float4 sh_q[2][32];
  __shared__ float4 sh_k[2][P][32];
  __shared__ float sh_v[2][P][NW];
  __shared__ float sh_dec[2];
  __shared__ float sh_beta[2][P];

  const uint32_t h = blockIdx.x, vb = blockIdx.y, s = blockIdx.z;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t v_row = vb * NW + warp;

  const uint32_t off = tok_off[s];
  const uint32_t len = tok_len[s];
  if (!len) return;
  const int32_t pos0 = pos0_arr[s];

  const uint32_t q_off = 0u;
  const uint32_t k_off = H * KDIM;
  const uint32_t v_off = H * KDIM + H * P * KDIM;
  const uint32_t d_conv = v_off + H * P * VDIM;
  const float a_exp = PRENORM ? 0.0f : -expf(a_log[h]);
  const float dt_b = PRENORM ? 0.0f : dt_bias[h];
  const float q_scale = rsqrtf((float) KDIM);

  float4 Sreg;
  float* st_base = ssm_states[s];
  const uint64_t head_elems = (uint64_t) VDIM * KDIM;
  const uint64_t slot_elems = (uint64_t) H * head_elems;
  if (pos0 >= 0) {
    const uint32_t slot0 = (uint32_t) pos0 % n_slots;
    const float4* src4 =
        (const float4*) (st_base + (uint64_t) slot0 * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM);
    Sreg = src4[lane];
  } else {
    Sreg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  auto norm4 = [](float4 v, float extra_scale) {
    float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    ss += osmos_shfl_xor_f(ss, 16);
    ss += osmos_shfl_xor_f(ss, 8);
    ss += osmos_shfl_xor_f(ss, 4);
    ss += osmos_shfl_xor_f(ss, 2);
    ss += osmos_shfl_xor_f(ss, 1);
    const float inv = rsqrtf(ss + kL2NormEps) * extra_scale;
    return make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  };

  struct StageLoad {
    float4 qk;
    float sv;
  };
  auto issue_load = [&](uint32_t tok) {
    const float* row = qkv + (uint64_t) tok * d_conv;
    StageLoad st = {make_float4(0.0f, 0.0f, 0.0f, 0.0f), 0.0f};
    if (warp == 0u) {
      st.qk = __ldg((const float4*) (row + q_off + h * KDIM + lane * 4u));
    } else if (warp <= 3u) {
      const uint32_t p = warp - 1u;
      st.qk = __ldg((const float4*) (row + k_off + (h * P + p) * KDIM + lane * 4u));
    }
    if constexpr (NW == 4u) {
      if (warp < P) {
        if (lane < NW) st.sv = __ldg(row + v_off + (h * P + warp) * VDIM + vb * NW + lane);
      } else {
        if (lane == 0u) st.sv = __ldg(decay_in + (uint64_t) tok * H + h);
        else if (lane <= P) st.sv = __ldg(beta_in + (uint64_t) tok * (H * P) + h * P + (lane - 1u));
      }
    } else if (warp == 4u) {
      if (lane < 24u) {
        const uint32_t p = lane >> 3, vr = lane & 7u;
        st.sv = __ldg(row + v_off + (h * P + p) * VDIM + vb * 8u + vr);
      } else if (lane == 24u) {
        st.sv = __ldg(decay_in + (uint64_t) tok * H + h);
      } else if (lane < 28u) {
        st.sv = __ldg(beta_in + (uint64_t) tok * (H * P) + h * P + (lane - 25u));
      }
    }
    return st;
  };
  auto commit_load = [&](const StageLoad& st, uint32_t dst_buf) {
    if (warp == 0u) {
      sh_q[dst_buf][lane] = PRENORM ? st.qk : norm4(st.qk, q_scale);
    } else if (warp <= 3u) {
      const uint32_t p = warp - 1u;
      sh_k[dst_buf][p][lane] = PRENORM ? st.qk : norm4(st.qk, 1.0f);
    }
    if constexpr (NW == 4u) {
      if (warp < P) {
        if (lane < NW) sh_v[dst_buf][warp][lane] = st.sv;
      } else {
        if (lane == 0u) {
          float dv = st.sv;
          if constexpr (!PRENORM) {
            float g = a_exp * softplus(dv + dt_b);
            if (g < decay_min) g = decay_min;
            dv = expf(g);
          }
          sh_dec[dst_buf] = dv;
        } else if (lane <= P) {
          sh_beta[dst_buf][lane - 1u] = PRENORM ? st.sv : sigmoid(st.sv);
        }
      }
    } else if (warp == 4u) {
      if (lane < 24u) {
        sh_v[dst_buf][lane >> 3][lane & 7u] = st.sv;
      } else if (lane == 24u) {
        float dv = st.sv;
        if constexpr (!PRENORM) {
          float g = a_exp * softplus(dv + dt_b);
          if (g < decay_min) g = decay_min;
          dv = expf(g);
        }
        sh_dec[dst_buf] = dv;
      } else if (lane < 28u) {
        sh_beta[dst_buf][lane - 25u] = PRENORM ? st.sv : sigmoid(st.sv);
      }
    }
  };

  commit_load(issue_load(off), 0u);
  __syncthreads();

  auto step = [&](uint32_t t, auto do_store) {
    const uint32_t tok = off + t;
    const uint32_t buf = t & 1u;
    const bool has_next = (t + 1u) < len;
    StageLoad nxt;
    if (has_next) nxt = issue_load(tok + 1u);

    const float4 qv = sh_q[buf][lane];
    const float4 k0 = sh_k[buf][0][lane];
    const float4 k1 = sh_k[buf][1][lane];
    const float4 k2 = sh_k[buf][2][lane];
    const float dec = sh_dec[buf];
    const float b0 = sh_beta[buf][0], b1 = sh_beta[buf][1], b2 = sh_beta[buf][2];
    const float v0 = sh_v[buf][0][warp], v1 = sh_v[buf][1][warp], v2 = sh_v[buf][2][warp];

    // Pass 1: decay + p=0 projection
    float sx = Sreg.x * dec, sy = Sreg.y * dec, sz = Sreg.z * dec, sw = Sreg.w * dec;
    float proj0 = fmaf(sw, k0.w, fmaf(sz, k0.z, fmaf(sy, k0.y, sx * k0.x)));
    proj0 += osmos_shfl_xor_f(proj0, 1);
    proj0 += osmos_shfl_xor_f(proj0, 2);
    proj0 += osmos_shfl_xor_f(proj0, 4);
    proj0 += osmos_shfl_xor_f(proj0, 8);
    proj0 += osmos_shfl_xor_f(proj0, 16);
    const float d0 = (v0 - proj0) * b0;

    // Pass 2: p=0 rank-1 update + p=1 projection
    sx = fmaf(d0, k0.x, sx), sy = fmaf(d0, k0.y, sy), sz = fmaf(d0, k0.z, sz), sw = fmaf(d0, k0.w, sw);
    float proj1 = fmaf(sw, k1.w, fmaf(sz, k1.z, fmaf(sy, k1.y, sx * k1.x)));
    proj1 += osmos_shfl_xor_f(proj1, 1);
    proj1 += osmos_shfl_xor_f(proj1, 2);
    proj1 += osmos_shfl_xor_f(proj1, 4);
    proj1 += osmos_shfl_xor_f(proj1, 8);
    proj1 += osmos_shfl_xor_f(proj1, 16);
    const float d1 = (v1 - proj1) * b1;

    // Pass 3: p=1 rank-1 update + p=2 projection
    sx = fmaf(d1, k1.x, sx), sy = fmaf(d1, k1.y, sy), sz = fmaf(d1, k1.z, sz), sw = fmaf(d1, k1.w, sw);
    float proj2 = fmaf(sw, k2.w, fmaf(sz, k2.z, fmaf(sy, k2.y, sx * k2.x)));
    proj2 += osmos_shfl_xor_f(proj2, 1);
    proj2 += osmos_shfl_xor_f(proj2, 2);
    proj2 += osmos_shfl_xor_f(proj2, 4);
    proj2 += osmos_shfl_xor_f(proj2, 8);
    proj2 += osmos_shfl_xor_f(proj2, 16);
    const float d2 = (v2 - proj2) * b2;

    // Pass 4: p=2 rank-1 update + readout
    sx = fmaf(d2, k2.x, sx), sy = fmaf(d2, k2.y, sy), sz = fmaf(d2, k2.z, sz), sw = fmaf(d2, k2.w, sw);
    Sreg = make_float4(sx, sy, sz, sw);
    float o = fmaf(sw, qv.w, fmaf(sz, qv.z, fmaf(sy, qv.y, sx * qv.x)));
    o += osmos_shfl_xor_f(o, 1);
    o += osmos_shfl_xor_f(o, 2);
    o += osmos_shfl_xor_f(o, 4);
    o += osmos_shfl_xor_f(o, 8);
    o += osmos_shfl_xor_f(o, 16);
    if (lane == 0u) out[(uint64_t) tok * (H * VDIM) + h * VDIM + v_row] = o;

    if constexpr (decltype(do_store)::value) {
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      const uint32_t slot = pos % n_slots;
      float4* dst4 =
          (float4*) (st_base + (uint64_t) slot * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM);
      dst4[lane] = Sreg;
    }
    if (has_next) {
      commit_load(nxt, buf ^ 1u);
      __syncthreads();
    }
  };

  const uint32_t save_from = len > n_slots ? (len - n_slots) : 0u;
  for (uint32_t t = 0; t < save_from; t++) step(t, std::false_type{});
  for (uint32_t t = save_from; t < len; t++) step(t, std::true_type{});
}
#endif

// ---- Register-resident GDP Householder-P recurrence ----
// Specialized for k_dim = 128, v_dim = 64 (Nano & Flash exact geometry):
//   blockDim = 256 = 64 V-rows x 4 threads per V-row; each thread owns 8 contiguous float4 state vectors
//   S[v, j*16 + tk*4 + 0..3] in registers -> 8x fewer LDS reads (ds_read_b128 cached across proj + rank-1 update),
//   coalesced 128-bit state load/store, ping-pong double-buffered LDS (1 barrier/tok), 0-ULP prefill == decode!
template <uint32_t KDIM, uint32_t VDIM, uint32_t P_CONST>
__global__ __launch_bounds__(256) void gdp_recur_reg_kernel(const uint32_t* tok_off, const uint32_t* tok_len,
                                                            const int32_t* pos0_arr, uint32_t n_slots,
                                                            float* const* ssm_states, const float* qkv,
                                                            const float* decay_raw, const float* beta_raw,
                                                            const float* a_log, const float* dt_bias, float decay_min,
                                                            uint32_t H, uint32_t P_arg, float* out) {
  static_assert(KDIM == 128u && VDIM == 64u, "register specialization expects K=128, V=64");
  constexpr uint32_t kSub = 4u;
  constexpr uint32_t kVecs = KDIM / (kSub * 4u);  // 8 float4s = 32 floats/thread
  constexpr uint32_t kPMax = P_CONST ? P_CONST : kMaxHH;
  const uint32_t P = P_CONST ? P_CONST : P_arg;

  const uint32_t s = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t v_row = tid >> 2;  // 0..63
  const uint32_t tk = tid & 3u;     // 0..3 (within 4-lane group of same wave!)

  const uint32_t off = tok_off[s];
  const uint32_t len = tok_len[s];
  if (!len) return;
  const int32_t pos0 = pos0_arr[s];

  // Ping-pong double-buffered LDS (5.7 KB for P=3): cuts barriers from 2/tok -> 1/tok
  __shared__ float4 sh_q[2][KDIM / 4u];
  __shared__ float4 sh_k[2][kPMax][KDIM / 4u];
  __shared__ float sh_v[2][kPMax][VDIM];
  __shared__ float sh_beta[2][kPMax];
  __shared__ float sh_decay[2];

  const uint32_t q_off = 0u;
  const uint32_t k_off = H * KDIM;
  const uint32_t v_off = H * KDIM + H * P * KDIM;
  const uint32_t d_conv = v_off + H * P * VDIM;
  const float a_exp = -expf(a_log[h]);
  const float dt_b = dt_bias[h];
  const float q_scale = rsqrtf((float) KDIM);
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  auto load_tok = [&](uint32_t tok, uint32_t dst_buf) {
    const float* row = qkv + (uint64_t) tok * d_conv;
    if (warp == 0u) {
      const float4 qv = *(const float4*) (row + q_off + h * KDIM + lane * 4u);
      float ss = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
      ss += osmos_shfl_xor_f(ss, 16);
      ss += osmos_shfl_xor_f(ss, 8);
      ss += osmos_shfl_xor_f(ss, 4);
      ss += osmos_shfl_xor_f(ss, 2);
      ss += osmos_shfl_xor_f(ss, 1);
      const float inv = rsqrtf(ss + kL2NormEps) * q_scale;
      sh_q[dst_buf][lane] = make_float4(qv.x * inv, qv.y * inv, qv.z * inv, qv.w * inv);
    } else if (warp <= 3u) {
      if constexpr (P_CONST == 3u) {
        const uint32_t p = warp - 1u;
        const float4 kv = *(const float4*) (row + k_off + (h * 3u + p) * KDIM + lane * 4u);
        float ss = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
        ss += osmos_shfl_xor_f(ss, 16);
        ss += osmos_shfl_xor_f(ss, 8);
        ss += osmos_shfl_xor_f(ss, 4);
        ss += osmos_shfl_xor_f(ss, 2);
        ss += osmos_shfl_xor_f(ss, 1);
        const float inv = rsqrtf(ss + kL2NormEps);
        sh_k[dst_buf][p][lane] = make_float4(kv.x * inv, kv.y * inv, kv.z * inv, kv.w * inv);
      } else {
        for (uint32_t p = warp - 1u; p < P; p += 3u) {
          const float4 kv = *(const float4*) (row + k_off + (h * P + p) * KDIM + lane * 4u);
          float ss = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
          ss += osmos_shfl_xor_f(ss, 16);
          ss += osmos_shfl_xor_f(ss, 8);
          ss += osmos_shfl_xor_f(ss, 4);
          ss += osmos_shfl_xor_f(ss, 2);
          ss += osmos_shfl_xor_f(ss, 1);
          const float inv = rsqrtf(ss + kL2NormEps);
          sh_k[dst_buf][p][lane] = make_float4(kv.x * inv, kv.y * inv, kv.z * inv, kv.w * inv);
        }
      }
    } else {
      const uint32_t lt = tid - 128u;
      for (uint32_t i = lt; i < P * VDIM; i += 128u) {
        const uint32_t p = i / VDIM, vr = i % VDIM;
        sh_v[dst_buf][p][vr] = row[v_off + (h * P + p) * VDIM + vr];
      }
      if (lt == 0u) {
        float g = a_exp * softplus(decay_raw[(uint64_t) tok * H + h] + dt_b);
        if (g < decay_min) g = decay_min;
        sh_decay[dst_buf] = expf(g);
      }
      if (lt < P) sh_beta[dst_buf][lt] = sigmoid(beta_raw[(uint64_t) tok * (H * P) + h * P + lt]);
    }
  };

  // Load initial S[h, 64, 128] into 8 float4 registers per thread (coalesced 128-bit loads)
  float4 Sreg[kVecs];
  float* st_base = ssm_states[s];
  const uint64_t head_elems = (uint64_t) VDIM * KDIM;
  const uint64_t slot_elems = (uint64_t) H * head_elems;
  if (pos0 >= 0) {
    const uint32_t slot0 = (uint32_t) pos0 % n_slots;
    const float4* src4 =
        (const float4*) (st_base + (uint64_t) slot0 * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM);
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) Sreg[j] = src4[j * kSub + tk];
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) Sreg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  load_tok(off, 0u);
  __syncthreads();

  const uint32_t save_from = len > n_slots ? (len - n_slots) : 0u;
  for (uint32_t t = 0; t < len; t++) {
    const uint32_t tok = off + t;
    const uint32_t buf = t & 1u;

    // 1. Apply decay ONCE per token before p=0
    const float dec = sh_decay[buf];
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) {
      Sreg[j].x *= dec, Sreg[j].y *= dec, Sreg[j].z *= dec, Sreg[j].w *= dec;
    }

    // 2. Sequential Householder updates p = 0..P-1 (single ds_read_b128 per float4 reused for proj & update!)
#pragma unroll
    for (uint32_t p = 0; p < (P_CONST ? P_CONST : kMaxHH); p++) {
      if (!P_CONST && p >= P) break;
      float4 kv[kVecs];
      float proj = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kVecs; j++) {
        kv[j] = sh_k[buf][p][j * kSub + tk];
        proj = fmaf(Sreg[j].x, kv[j].x, proj);
        proj = fmaf(Sreg[j].y, kv[j].y, proj);
        proj = fmaf(Sreg[j].z, kv[j].z, proj);
        proj = fmaf(Sreg[j].w, kv[j].w, proj);
      }
      proj += osmos_shfl_xor_f(proj, 1);
      proj += osmos_shfl_xor_f(proj, 2);
      const float delta = (sh_v[buf][p][v_row] - proj) * sh_beta[buf][p];
#pragma unroll
      for (uint32_t j = 0; j < kVecs; j++) {
        Sreg[j].x = fmaf(delta, kv[j].x, Sreg[j].x);
        Sreg[j].y = fmaf(delta, kv[j].y, Sreg[j].y);
        Sreg[j].z = fmaf(delta, kv[j].z, Sreg[j].z);
        Sreg[j].w = fmaf(delta, kv[j].w, Sreg[j].w);
      }
    }

    // 3. Readout ONCE per token after p=P-1
    float o = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecs; j++) {
      const float4 qv = sh_q[buf][j * kSub + tk];
      o = fmaf(Sreg[j].x, qv.x, o);
      o = fmaf(Sreg[j].y, qv.y, o);
      o = fmaf(Sreg[j].z, qv.z, o);
      o = fmaf(Sreg[j].w, qv.w, o);
    }
    o += osmos_shfl_xor_f(o, 1);
    o += osmos_shfl_xor_f(o, 2);
    if (tk == 0u) out[(uint64_t) tok * (H * VDIM) + h * VDIM + v_row] = o;

    // 4. Persist ring checkpoint if within rollback window (coalesced 128-bit stores)
    if (t >= save_from) {
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      const uint32_t slot = pos % n_slots;
      float4* dst4 =
          (float4*) (st_base + (uint64_t) slot * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM);
#pragma unroll
      for (uint32_t j = 0; j < kVecs; j++) dst4[j * kSub + tk] = Sreg[j];
    }

    // 5. Load next token into alternate ping-pong slot (single barrier per token!)
    if (t + 1u < len) {
      load_tok(tok + 1u, buf ^ 1u);
      __syncthreads();
    }
  }
}

// ---- Mamba2 Gated Per-Head RMSNorm: RMSNorm_{v_dim}(o * silu(z), eps) * w ----
__global__ __launch_bounds__(64) void gdp_o_gate_norm_kernel(const float* o, const float* z, const float* w, float eps,
                                                             uint32_t H, uint32_t V, float* out, Q4xX16 side) {
  __shared__ float lds[64];
  const uint32_t t = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t HV = H * V;
  const uint64_t base = (uint64_t) t * HV + (uint64_t) h * V;

  if (V <= 64u) {
    const float g = tid < V ? o[base + tid] * silu(z[base + tid]) : 0.0f;
    const float ss = tid < V ? fmaf(g, g, 0.0f) : 0.0f;
    const float inv = rsqrtf(block_sum<64>(ss, lds) / (float) V + eps);
    if (tid < V) {
      const float y = g * inv * w[(uint64_t) h * V + tid];
      if (out) out[base + tid] = y;
      x16_side_rc(side, t, h * V + tid, y);
    }
    return;
  }

  float ss = 0.0f;
  for (uint32_t d = tid; d < V; d += 64u) {
    const float g = o[base + d] * silu(z[base + d]);
    ss = fmaf(g, g, ss);
  }
  const float inv = rsqrtf(block_sum<64>(ss, lds) / (float) V + eps);
  for (uint32_t d = tid; d < V; d += 64u) {
    const float g = o[base + d] * silu(z[base + d]);
    const float y = g * inv * w[(uint64_t) h * V + d];
    if (out) out[base + d] = y;
    x16_side_rc(side, t, h * V + d, y);
  }
}

}  // namespace

extern "C" bool m5_gdp_conv_silu(const M5GdpBatch* b, const float* qkv_in, const float* conv_w, uint32_t d_conv,
                                 uint32_t k_conv, float* qkv_out, void* stream) {
  if (!b || !b->n_seqs || b->n_seqs > launches::kMaxGridY || !b->tok_off || !b->tok_len || !b->pos0 || !b->n_slots ||
      !b->conv_states || !qkv_in || !conv_w || !qkv_out || !d_conv || k_conv < 2u || k_conv > kMaxConv)
    return false;
  const uint32_t gx = (d_conv + kConvThreads - 1u) / kConvThreads;
  if (b->max_len > kConvChunk && b->max_len <= launches::kMaxGridY * kConvChunk) {
    const uint32_t gy = (b->max_len + kConvChunk - 1u) / kConvChunk;
    if (k_conv == 4u)
      gdp_conv_silu_chunk_kernel<4u><<<dim3(gx, gy, b->n_seqs), kConvThreads, 0, st(stream)>>>(
          b->tok_off, b->tok_len, b->pos0, b->n_slots, b->conv_states, qkv_in, conv_w, d_conv, k_conv, qkv_out);
    else
      gdp_conv_silu_chunk_kernel<0u><<<dim3(gx, gy, b->n_seqs), kConvThreads, 0, st(stream)>>>(
          b->tok_off, b->tok_len, b->pos0, b->n_slots, b->conv_states, qkv_in, conv_w, d_conv, k_conv, qkv_out);
    return ok();
  }
  gdp_conv_silu_kernel<<<dim3(gx, b->n_seqs), kConvThreads, 0, st(stream)>>>(
      b->tok_off, b->tok_len, b->pos0, b->n_slots, b->conv_states, qkv_in, conv_w, d_conv, k_conv, qkv_out);
  return ok();
}

extern "C" bool m5_gdp_conv_norm_gates(const M5GdpBatch* b, const float* qkv_in, const float* conv_w, uint32_t d_conv,
                                       uint32_t k_conv, float* qkv_out, const float* db_packed, float* decay_out,
                                       float* beta_out, const float* a_log, const float* dt_bias, float decay_min,
                                       uint32_t n_heads, uint32_t k_dim, uint32_t v_dim, uint32_t n_hh,
                                       uint32_t total_tokens, void* stream) {
  if (!b || !b->n_seqs || !b->tok_off || !b->tok_len || !b->pos0 || !b->n_slots || !b->conv_states || !qkv_in ||
      !conv_w || !qkv_out || !decay_out || !beta_out || !a_log || !dt_bias || !n_heads || !total_tokens ||
      k_conv != 4u || k_dim != 128u || v_dim != 64u || n_hh != 3u || std::isnan(decay_min) ||
      d_conv != n_heads * (128u + 3u * 128u + 3u * 64u) || (d_conv & 127u) != 0u || b->n_seqs > 65535u)
    return false;
  const uint32_t gx = d_conv / 128u;
  const uint32_t mlen = b->max_len ? b->max_len : total_tokens;
  if (mlen > launches::kMaxGridY * kConvChunk) return false;
  const uint32_t gy = (mlen + kConvChunk - 1u) / kConvChunk;
  gdp_conv_norm_p3_kernel<<<dim3(gx + 1u, gy, b->n_seqs), 32, 0, st(stream)>>>(
      b->tok_off, b->tok_len, b->pos0, b->n_slots, b->conv_states, qkv_in, conv_w, d_conv, n_heads, qkv_out,
      db_packed, decay_out, beta_out, a_log, dt_bias, decay_min, 0u, 0u);
  return ok();
}

extern "C" bool m5_gdp_recur(const M5GdpBatch* b, const float* qkv, const float* decay_raw, const float* beta_raw,
                             const float* a_log, const float* dt_bias, float decay_min, uint32_t n_heads,
                             uint32_t k_dim, uint32_t v_dim, uint32_t n_hh, bool prenorm, float* out, void* stream) {
  if (!b || !b->n_seqs || b->n_seqs > launches::kMaxGridY || !b->tok_off || !b->tok_len || !b->pos0 || !b->n_slots ||
      !b->ssm_states || !qkv || !decay_raw || !beta_raw || (!prenorm && (!a_log || !dt_bias || std::isnan(decay_min))) ||
      !out || !n_heads || !n_hh || n_hh > kMaxHH)
    return false;
  if (k_dim != 128u || v_dim != 64u) return false;
  if (n_hh == 3u) {
#if defined(__CUDACC__)
    const bool short_seq = b->max_len > 0u && b->max_len <= 16u;
    if (short_seq) {
      if (prenorm)
        gdp_recur_p3_mw_kernel<true, 8u><<<dim3(n_heads, 8u, b->n_seqs), 256, 0, st(stream)>>>(
            b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
            decay_min, n_heads, out);
      else
        gdp_recur_p3_mw_kernel<false, 8u><<<dim3(n_heads, 8u, b->n_seqs), 256, 0, st(stream)>>>(
            b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
            decay_min, n_heads, out);
    } else {
      if (prenorm)
        gdp_recur_p3_mw_kernel<true, 4u><<<dim3(n_heads, 16u, b->n_seqs), 128, 0, st(stream)>>>(
            b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
            decay_min, n_heads, out);
      else
        gdp_recur_p3_mw_kernel<false, 4u><<<dim3(n_heads, 16u, b->n_seqs), 128, 0, st(stream)>>>(
            b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
            decay_min, n_heads, out);
    }
#else
    constexpr uint32_t kSplit = 8u;
    if (prenorm)
      gdp_recur_split_p3_kernel<kSplit, true><<<dim3(n_heads, kSplit, b->n_seqs), 32, 0, st(stream)>>>(
          b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
          decay_min, n_heads, out, 0u, 0u);
    else
      gdp_recur_split_p3_kernel<kSplit, false><<<dim3(n_heads, kSplit, b->n_seqs), 32, 0, st(stream)>>>(
          b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
          decay_min, n_heads, out, 0u, 0u);
#endif
  } else {
    if (prenorm) return false;
    gdp_recur_reg_kernel<128u, 64u, 0u><<<dim3(n_heads, b->n_seqs), 256, 0, st(stream)>>>(
        b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
        decay_min, n_heads, n_hh, out);
  }
  return ok();
}

extern "C" bool m5_gdp_o_gate_norm(const float* o, const float* z, const float* w, float eps, uint32_t n,
                                   uint32_t n_heads, uint32_t v_dim, float* out, const Q4xX16* side, void* stream) {
  if (!o || !z || !w || !n || n > launches::kMaxGridY || !n_heads || !v_dim || !launches::eps_ok(eps) ||
      (!out && (!side || !side->x16)) || !side_ok(side))
    return false;
  gdp_o_gate_norm_kernel<<<dim3(n_heads, n), 64, 0, st(stream)>>>(o, z, w, eps, n_heads, v_dim, out, side_of(side));
  return ok();
}

extern "C" bool m5_gdp_prefill_chunked(const M5GdpBatch* b, const float* qkv_in, const float* conv_w, uint32_t d_conv,
                                       uint32_t k_conv, float* qkv_out, const float* db_packed, float* decay_out,
                                       float* beta_out, const float* a_log, const float* dt_bias, float decay_min,
                                       uint32_t n_heads, uint32_t k_dim, uint32_t v_dim, uint32_t n_hh, const float* z,
                                       const float* o_norm_w, float rms_eps, uint32_t total_tokens, float* o_scr,
                                       float* og_out, const Q4xX16* og_side, void* stream) {
  if (!b || b->n_seqs != 1u || !b->tok_off || !b->tok_len || !b->pos0 || !b->n_slots || !b->conv_states ||
      !b->ssm_states || !qkv_in || !conv_w || !qkv_out || !decay_out || !beta_out || !a_log || !dt_bias || !z ||
      !o_norm_w || !o_scr || (!og_out && (!og_side || !og_side->x16)) || !side_ok(og_side) || !n_heads ||
      !total_tokens || total_tokens > launches::kMaxGridY || k_conv != 4u || k_dim != 128u || v_dim != 64u ||
      n_hh != 3u || std::isnan(decay_min) || !launches::eps_ok(rms_eps) ||
      d_conv != n_heads * (128u + 3u * 128u + 3u * 64u) || (d_conv & 127u) != 0u)
    return false;
#if defined(__CUDACC__)
  return m5_gdp_conv_norm_gates(b, qkv_in, conv_w, d_conv, k_conv, qkv_out, db_packed, decay_out, beta_out, a_log,
                                dt_bias, decay_min, n_heads, k_dim, v_dim, n_hh, total_tokens, stream) &&
         m5_gdp_recur(b, qkv_out, decay_out, beta_out, a_log, dt_bias, decay_min, n_heads, k_dim, v_dim, n_hh, true,
                      o_scr, stream) &&
         m5_gdp_o_gate_norm(o_scr, z, o_norm_w, rms_eps, total_tokens, n_heads, v_dim, og_out, og_side, stream);
#else
  constexpr uint32_t kChunk = 256u, kSplit = 8u;
  const uint32_t gx = d_conv / 128u;
  const uint64_t hv = (uint64_t) n_heads * v_dim;
  const hipStream_t s = st(stream);
  for (uint32_t c0 = 0u; c0 < total_tokens; c0 += kChunk) {
    const uint32_t cn = total_tokens - c0 < kChunk ? total_tokens - c0 : kChunk;
    const uint32_t gy = (cn + kConvChunk - 1u) / kConvChunk;
    gdp_conv_norm_p3_kernel<<<dim3(gx + (c0 == 0u ? 1u : 0u), gy, 1u), 32, 0, s>>>(
        b->tok_off, b->tok_len, b->pos0, b->n_slots, b->conv_states, qkv_in, conv_w, d_conv, n_heads, qkv_out,
        db_packed, decay_out, beta_out, a_log, dt_bias, decay_min, c0, cn);
    if (!ok()) return false;
    gdp_recur_split_p3_kernel<kSplit, true><<<dim3(n_heads, kSplit, 1u), 32, 0, s>>>(
        b->tok_off, b->tok_len, b->pos0, b->n_slots, b->ssm_states, qkv_out, decay_out, beta_out, a_log, dt_bias,
        decay_min, n_heads, o_scr, c0, cn);
    if (!ok()) return false;
    Q4xX16 sd = side_of(og_side);
    if (sd.x16) sd.row0 += c0;
    gdp_o_gate_norm_kernel<<<dim3(n_heads, cn), 64, 0, s>>>(o_scr, z + (uint64_t) c0 * hv, o_norm_w, rms_eps, n_heads,
                                                            v_dim, og_out ? og_out + (uint64_t) c0 * hv : nullptr, sd);
    if (!ok()) return false;
  }
  return true;
#endif
}
