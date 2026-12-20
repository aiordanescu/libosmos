// Shared device primitives for whole-engine W4A4 (W4H32: RHT32 + gs=32 symmetric signed i4, 288 B / 16x32 sub-tile).
// Guarantees 0-ULP bit-identical results across M=1 decode, M=2..16 verify, M>16 prefill, fused gate+up, and MoE group,
// on one backend (CUDA's port.h matches the integer WMMA exactly; expf and 1/sqrtf are each backend's own library's).
#pragma once
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

#include "port.h"

extern "C" {
#include "osmos/gpu/w4a4.h"
}

namespace w4a4 {

constexpr uint32_t kTile = W4A4_TILE_ROWS;          // 16 rows per row-tile
constexpr uint32_t kGroup = W4A4_GROUP;             // 32 cols per RHT32 / scale group
constexpr uint32_t kSubTileBytes = W4A4_SUBTILE_BYTES;  // 288 B = 256 B nibbles + 32 B f16 scales

static_assert(kTile == 16u && kGroup == 32u && kSubTileBytes == 288u, "W4H32 sub-tile geometry");

constexpr float kF16Max = 65504.0f;                // f16's largest finite
constexpr float kF16MinSub = 5.9604644775390625e-8f;  // f16's least subnormal, 2^-24

// Deterministic column-only +/-1 sign for RHT32 (zero RNG state, zero VRAM, identical for W and X).
__device__ inline float rht_sign(uint32_t col_idx) {
  uint32_t h = col_idx * 0x9E3779B1u + 0x7F4A7C15u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return (h & 1u) ? -1.0f : 1.0f;
}

__device__ inline float wave_max32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, osmos_shfl_xor_f(v, o));
  return v;
}

// In-wave orthogonal 32-point Randomized Hadamard Transform: v' = (H_32 * diag(s) * v) / sqrt(32).
// Zero LDS, zero barriers; strictly orthogonal ((H_32 D)^T (H_32 D) = I).
__device__ inline float rht32(float v, uint32_t lane, uint32_t col_base) {
  v = __fmul_rn(v, rht_sign(col_base + lane));
#pragma unroll
  for (int s = 1; s <= 16; s <<= 1) {
    const float p = osmos_shfl_xor_f(v, s);
    v = (lane & (uint32_t) s) ? __fsub_rn(p, v) : __fadd_rn(v, p);
  }
  // Exact 1/sqrt(32) constant so HIP and CUDA match bit-for-bit without rsqrtf divergence.
  return __fmul_rn(v, 0.1767766952966368811f);
}

// Quantize one wave's 32 rotated floats to symmetric signed INT4 [-7, +7] and pack 32 nibbles into 4 u32 words
// (each lane k in {0, 8, 16, 24} holds word k/8 with nibbles k..k+7 in bits [3:0]..[31:28], native iu4 WMMA order).
__device__ inline void quant_pack_wave_i4(float v, uint32_t lane, bool f16_scale, uint32_t* dst_u32_4,
                                          float& scale_out) {
  const float amax = wave_max32(fabsf(v));
  float sc = amax > 0.0f ? (amax / 7.0f) : 0.0f;
  // a weight's f16 scale held finite and non-zero: past f16's largest the group saturates at +/-7 (never inf * 0 =
  // NaN in every dot of its row); below its least subnormal the group keeps its sign and order (never silently zero)
  if (f16_scale) sc = amax > 0.0f ? fminf(fmaxf((float) (_Float16) sc, kF16MinSub), kF16Max) : 0.0f;
  const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
  int qi = sc > 0.0f ? (int) rintf(__fmul_rn(v, inv)) : 0;
  if (qi < -7) qi = -7;
  if (qi > 7) qi = 7;
  const uint32_t n0 = (uint32_t) (qi & 0x0F);
  const uint32_t n1 = osmos_shfl_xor_u32(n0, 1);
  const uint32_t byte0 = n0 | (n1 << 4);
  const uint32_t byte1 = osmos_shfl_xor_u32(byte0, 2);
  const uint32_t pair0 = byte0 | (byte1 << 8);
  const uint32_t pair1 = osmos_shfl_xor_u32(pair0, 4);
  const uint32_t word = pair0 | (pair1 << 16);
  if ((lane & 7u) == 0u) dst_u32_4[lane >> 3] = word;
  scale_out = sc;
}

// Borrow-free 4-bit two's-complement -> packed signed int8 (4 elements at once):
// For each byte holding a 4-bit two's-complement value u in 0..15, bit 3 (0x08) * 0x1E = 0xF0 sign-extends bits 7..4.
__device__ inline int i4_sext4(uint32_t u) {
  return (int) (u | ((u & 0x08080808u) * 0x1Eu));
}

// Exact 16-element signed 4-bit dot product via 4x sudot4 / __dp4a (0-ULP identical to v_wmma_i32_16x16x16_iu4_w32).
__device__ inline int32_t dot16_i4(uint2 w, uint2 x) {
  int d = 0;
  d = osmos_sudot4(i4_sext4(w.x & 0x0F0F0F0Fu), i4_sext4(x.x & 0x0F0F0F0Fu), d);
  d = osmos_sudot4(i4_sext4((w.x >> 4) & 0x0F0F0F0Fu), i4_sext4((x.x >> 4) & 0x0F0F0F0Fu), d);
  d = osmos_sudot4(i4_sext4(w.y & 0x0F0F0F0Fu), i4_sext4(x.y & 0x0F0F0F0Fu), d);
  d = osmos_sudot4(i4_sext4((w.y >> 4) & 0x0F0F0F0Fu), i4_sext4((x.y >> 4) & 0x0F0F0F0Fu), d);
  return d;
}

// Shared exact FP32 gs=32 accumulation order used by ALL W4A4 kernels (M=1 decode, M=2..16 verify, M>16 prefill,
// fused gate_up_swiglu, and MoE w4a4_group) -> 0-ULP bit-identical across every batch size (the integer dot exact on
// every backend).
__device__ inline float sub_accum(float acc, float dw, float sx, int32_t idot) {
  return fmaf(dw, __fmul_rn((float) idot, sx), acc);
}

// Unpack 8 f16 weight scales from a lane's uint4 load (hf = lane >> 4, offset +256 + hf * 16).
__device__ inline void unpack_scales8(uint4 raw, float dv[8]) {
  const _Float16* hp = (const _Float16*) &raw;
#pragma unroll
  for (int j = 0; j < 8; j++) dv[j] = (float) hp[j];
}

__device__ inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ inline float swiglu_act(float gi, float ui, float lim, bool has_scale, float sc) {
  const float gv = gi > lim ? lim : gi;
  const float u1 = ui < -lim ? -lim : ui;
  const float uv = u1 > lim ? lim : u1;
  const float v = __fmul_rn(silu_f(gv), uv);
  return has_scale ? __fmul_rn(v, sc) : v;
}

template <int SWIZ>
__device__ inline void swizzle_cta(uint32_t& bx, uint32_t& by) {
  if constexpr (SWIZ > 1) {
    const uint32_t gx = gridDim.x, gy = gridDim.y;
    const uint32_t lin = by * gx + bx;
    const uint32_t n_grp = lin / (gx * (uint32_t) SWIZ);
    const uint32_t y0 = n_grp * (uint32_t) SWIZ;
    const uint32_t cur_sz = (gy - y0) < (uint32_t) SWIZ ? (gy - y0) : (uint32_t) SWIZ;
    const uint32_t in_g = lin - y0 * gx;
    bx = in_g / cur_sz;
    by = y0 + (in_g % cur_sz);
  }
}

// every W4H32 sub-tile and act row is read as uint4: 16-byte aligned bases (hipMalloc's are; a carved one may not be)
inline bool a16(const void* p) { return ((uintptr_t) p & 15u) == 0u; }

// [a, a + an) and [b, b + bn) share no byte (an act written by the kernel that reads another: no race between CTAs)
inline bool apart(const void* a, uint64_t an, const void* b, uint64_t bn) {
  const uintptr_t x = (uintptr_t) a, y = (uintptr_t) b;
  return x <= y ? an <= (uint64_t) (y - x) : bn <= (uint64_t) (x - y);
}

}  // namespace w4a4
