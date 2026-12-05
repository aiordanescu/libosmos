// Shared GQA-16 HD=128 transposed-WMMA primitives for attn_core_dec16.h and attn_core_draft_g16.h:
// load_q16, softmax_pack16, pv_accum16, store_partial16, merge_partial16 (100% 0-ULP identical).
#pragma once
#include <cstdint>

#include "port.h"

namespace attn_g16 {

constexpr int kHead = 128;
constexpr int kTile = 16;
constexpr int kCols = kHead / kTile;  // 8
constexpr int kRowLds = kHead + 8;    // 136 f16s/key
constexpr int kKeyLds = kTile + 8;    // 24 f16s/dim
constexpr uint32_t kStep = kTile;     // 16 keys per WMMA step

typedef osmos_f8 f8;
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

// load one token's 16 query heads (G == 16) into B-operand fragments qa[0..7]
__device__ inline void load_q16(const float* q_tok, uint32_t kvh, uint32_t hrow, osmos_fa qa[kCols]) {
  const float4* qr = (const float4*) (q_tok + (uint64_t) (kvh * kTile + hrow) * kHead);
#pragma unroll
  for (int g = 0; g < kCols; g++) {
    const float4 x0 = qr[g * 4 + 0], x1 = qr[g * 4 + 1], x2 = qr[g * 4 + 2], x3 = qr[g * 4 + 3];
    qa[g][0] = (_Float16) x0.x, qa[g][1] = (_Float16) x0.y, qa[g][2] = (_Float16) x0.z, qa[g][3] = (_Float16) x0.w;
    qa[g][4] = (_Float16) x1.x, qa[g][5] = (_Float16) x1.y, qa[g][6] = (_Float16) x1.z, qa[g][7] = (_Float16) x1.w;
    qa[g][8] = (_Float16) x2.x, qa[g][9] = (_Float16) x2.y, qa[g][10] = (_Float16) x2.z, qa[g][11] = (_Float16) x2.w;
    qa[g][12] = (_Float16) x3.x, qa[g][13] = (_Float16) x3.y, qa[g][14] = (_Float16) x3.z, qa[g][15] = (_Float16) x3.w;
  }
}

// softmax + P^T packing for one 16-key step over active keys [lo_m, hi_m)
__device__ inline osmos_fb softmax_pack16(f8 s0, uint32_t lo_m, uint32_t hi_m, uint32_t hf, float scale, float& m,
                                          float& l, float& alpha) {
  float mx = -INFINITY;
  if (!lo_m && hi_m >= kStep) {
#pragma unroll
    for (int j = 0; j < 8; j++) mx = fmaxf(mx, s0[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t k = 2u * (uint32_t) j + hf;
      s0[j] = (k >= lo_m && k < hi_m) ? s0[j] : -INFINITY;
      mx = fmaxf(mx, s0[j]);
    }
  }
  mx = fmaxf(mx, osmos_other_half(mx)) * scale;
  const float mn = fmaxf(m, mx);
  const bool none = mn == -INFINITY;
  alpha = none ? 1.0f : osmos_exp2f(m - mn);
  const uint32_t sel0 = hf ? 0x01000504u : 0x05040100u, sel1 = hf ? 0x03020706u : 0x07060302u;
  float sum = 0.0f;
  uint32_t own[4];
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const float a = none ? 0.0f : osmos_exp2f(fmaf(s0[j], scale, -mn));
    const float b = none ? 0.0f : osmos_exp2f(fmaf(s0[j + 1], scale, -mn));
    sum += a, sum += b;
    own[j / 2] = osmos_cvt_pkrtz_u32(a, b);
  }
  u32x8 pw;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const uint32_t oth = osmos_other_half_u(own[w]);
    pw[2 * w] = osmos_perm(oth, own[w], sel0);
    pw[2 * w + 1] = osmos_perm(oth, own[w], sel1);
  }
  sum += osmos_other_half(sum);
  l = l * alpha + sum, m = mn;
  return __builtin_bit_cast(osmos_fb, pw);
}

__device__ inline void pv_accum16(const _Float16* vt, osmos_fb pb, float alpha, f8 o[kCols]) {
  const bool rescale = __any(alpha != 1.0f);
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    f8 x = o[c];
    if (rescale) x = x * alpha;
    o[c] = osmos_mma(osmos_load_a(vt + c * kTile * kKeyLds, kKeyLds), pb, x);
  }
}

__device__ inline void store_partial16(float* ml, float* po, uint32_t kv_heads, uint32_t kvh, uint32_t hrow,
                                       uint32_t hf, uint32_t chunk_base, uint32_t nc, uint32_t chunk, float m, float l,
                                       const f8 o[kCols]) {
  const uint32_t cb = (uint32_t) osmos_readfirstlane((int) chunk_base);
  const uint32_t nch = (uint32_t) osmos_readfirstlane((int) nc);
  const uint64_t cslot = (uint64_t) cb * kv_heads + (uint64_t) kvh * nch + chunk;
  if (!hf) ((float2*) ml)[cslot * kTile + hrow] = make_float2(m, l);
  float* base = po + cslot * (kHead * kTile);
  const uint32_t voff = hf * kTile + hrow;
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    float* bc = base + c * kTile * kTile;
#pragma unroll
    for (int j = 0; j < 8; j++) bc[voff + j * (2 * kTile)] = o[c][j];
  }
}

// coalesced [tok][kvh][chunk][dim][hrow] split-K merge -> transposed output element for (oh = kvh*16 + di, od = d0 + hrow)
__device__ inline float merge_partial16(const float* ml, const float* po, uint32_t kv_heads, uint32_t kvh, uint32_t d0,
                                        uint32_t di, uint32_t hrow, uint32_t chunk_base, uint32_t nc) {
  const uint64_t cslot0 = (uint64_t) chunk_base * kv_heads + (uint64_t) kvh * nc;
  const float2* ml_g = (const float2*) ml + cslot0 * kTile;
  const float* po_g = po + cslot0 * (kHead * kTile) + (uint64_t) (d0 + di) * kTile + hrow;
  __shared__ float sw[kTile][kTile + 1], sl[kTile][kTile + 1];
  float val;
  if (nc == 1) {
    val = po_g[0] / ml_g[hrow].y;
  } else {
    float mx = -INFINITY;
    for (uint32_t c = di; c < nc; c += kTile) mx = fmaxf(mx, ml_g[(uint64_t) c * kTile + hrow].x);
    sw[di][hrow] = mx;
    __syncthreads();
    if (di < 8) sw[di][hrow] = fmaxf(sw[di][hrow], sw[di + 8][hrow]);
    __syncthreads();
    if (di < 4) sw[di][hrow] = fmaxf(sw[di][hrow], sw[di + 4][hrow]);
    __syncthreads();
    if (di < 2) sw[di][hrow] = fmaxf(sw[di][hrow], sw[di + 2][hrow]);
    __syncthreads();
    if (di == 0) sw[0][hrow] = fmaxf(sw[0][hrow], sw[1][hrow]);
    __syncthreads();
    mx = sw[0][hrow];
    __syncthreads();
    float sum = 0.0f, acc = 0.0f;
    for (uint32_t c0 = 0; c0 < nc; c0 += kTile) {
      const uint32_t m = nc - c0 < kTile ? nc - c0 : kTile;
      if (di < m) {
        const float2 p = ml_g[(uint64_t) (c0 + di) * kTile + hrow];
        const float w = osmos_exp2f(p.x - mx);
        sw[di][hrow] = w, sl[di][hrow] = p.y * w;
      }
      __syncthreads();
      for (uint32_t i = 0; i < m; i++) {
        sum += sl[i][hrow];
        acc += po_g[(uint64_t) (c0 + i) * (kHead * kTile)] * sw[i][hrow];
      }
      __syncthreads();
    }
    val = acc / sum;
  }
  sw[hrow][di] = val;
  __syncthreads();
  return sw[di][hrow];
}

}  // namespace attn_g16
