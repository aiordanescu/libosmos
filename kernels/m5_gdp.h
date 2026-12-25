// Mistral 5 GDP: what a wave does of the depthwise conv, the gates and the Householder-3 recurrence (K = 128, V = 64),
// one definition for the kernels that launch them alone (m5_gdp.hip) and together (m5_scan.hip): the same bits
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "block.h"
#include "port.h"

namespace m5gdp {

constexpr uint32_t kConvChunk = 32;
constexpr float kL2NormEps = 1e-6f;  // GDP Q/K L2-norm denominator epsilon (upstream Mistral-5)

// head h's gates at token row tok: its decay floored and exponentiated, its three betas' sigmoids
__device__ inline __attribute__((always_inline)) void gate_p3(const float* db_packed, float* decay_out, float* beta_out,
                                                              uint32_t H, uint32_t h, uint32_t tok, float a_exp,
                                                              float dt_b, float decay_min) {
  const uint32_t hp = H * 3u, stride = H + hp;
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

// a wave's 128 channels c0 (its lane's 4) of sequence s's tokens t0 .. t1 (of its len, from row off): the causal conv
// (k = 4) with its ring, SiLU, and over a wave of Q or K channels the L2 norm (times extra_scale)
__device__ inline __attribute__((always_inline)) void conv_norm_p3(
    const int32_t* pos0_arr, uint32_t n_slots, float* const* conv_states, const float* qkv_in, const float* conv_w,
    uint32_t d_conv, float* qkv_out, uint32_t s, uint32_t off, uint32_t len, uint32_t t0, uint32_t t1, uint32_t c_start,
    uint32_t c0, bool do_norm, float extra_scale) {
  const int32_t pos0 = pos0_arr[s];
  float* st_base = conv_states[s];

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
// 1 wave of 32 threads (sh_q, sh_k its own 2 KB of LDS), ZERO __syncthreads(), 2 KB LDS, software-prefetched next-token loads, fused decay+p0 /
// p0+p1 / p1+p2 / p2+readout passes with RDNA3 VOPD dual-issue, split hot/keep loops -> 0-ULP prefill == decode!
template <uint32_t SPLIT, bool PRENORM>
__device__ inline __attribute__((always_inline)) void recur_split_p3(
    const uint32_t* tok_off, const uint32_t* tok_len, const int32_t* pos0_arr, uint32_t n_slots,
    float* const* ssm_states, const float* qkv, const float* decay_in, const float* beta_in, const float* a_log,
    const float* dt_bias, float decay_min, uint32_t H, float* out, uint32_t c_start, uint32_t c_len, uint32_t h, uint32_t vb,
    uint32_t s, float4* sh_q, float4 (*sh_k)[SPLIT == 64u ? 1u : 32u]) {
  static_assert(SPLIT == 8u || SPLIT == 16u || SPLIT == 32u || SPLIT == 64u, "SPLIT=8, 16, 32, or 64");
  constexpr uint32_t KDIM = 128u, VDIM = 64u, P = 3u;
  constexpr uint32_t kSub = SPLIT == 64u ? 32u : (SPLIT == 32u ? 16u : (SPLIT == 16u ? 8u : 4u));
  constexpr uint32_t kVecs = KDIM / (kSub * 4u);  // 1, 2, 4, or 8 float4s/lane
  const uint32_t lane = threadIdx.x % 32u;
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

}  // namespace m5gdp
