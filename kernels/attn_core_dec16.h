// MiniCPM5's decode & verify attention (HD == 128, G == 16, Q8_0 paged/flat KV, dense causal):
// transposed WMMA (S^T = K Q^T, O^T = V^T P^T), fixed absolute chunks [c * kDecChunk, (c + 1) * kDecChunk) so
// drafted verify (nt = 2..8 sharing one KV read on whole chunks via W = 8 waves) and multi-stream batching
// (S = 1..64 in one launch) produce bit-for-bit identical outputs to plain 1-token decode (W = 1 wave, zero barriers).
#pragma once
#include "attn_g16_common.h"
#include "block.h"
#include "launch.h"
#include "port.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

namespace attn_dec16 {

using launches::ok;
using launches::st;

using attn_g16::f8;
using attn_g16::kCols;
using attn_g16::kHead;
using attn_g16::kKeyLds;
using attn_g16::kRowLds;
using attn_g16::kStep;
using attn_g16::kTile;
using attn_g16::load_q16;
using attn_g16::merge_partial16;
using attn_g16::pv_accum16;
using attn_g16::store_partial16;

static_assert(kHead == Q4X_QK_HEAD_NARROW && kTile == Q4X_GQA_MAX, "GQA-16 HD=128 geometry");
constexpr int kLoad = 8;                     // 8 int8s/item for W = 8 loader
// 2-tier fixed absolute chunk schedule (position-only, independent of pos / nt / S for 0-ULP invariance):
// [0, 4096) in 128-key chunks (fills all 40 CUs at 1K-4K); [4096, inf) in 512-key chunks (1 chunk == 1 KV page, 4x less partial traffic)
constexpr uint32_t kSmallChunk = 128;
constexpr uint32_t kBigChunk = 512;
constexpr uint32_t kSmallCnt = 32;
constexpr uint32_t kSmallEnd = kSmallCnt * kSmallChunk;  // 4096
constexpr uint32_t kGrpMax = 8;            // up to 8 verify tokens share one KV read per whole chunk
constexpr uint32_t kOneBatch = 32;         // single-token items per launch
constexpr uint32_t kGrpBatch = 16;         // multi-token groups per launch
constexpr uint32_t kMergeBatch = 64;       // merged tokens per launch

__host__ __device__ inline uint32_t chunk_start(uint32_t c) {
  return c < kSmallCnt ? c * kSmallChunk : kSmallEnd + (c - kSmallCnt) * kBigChunk;
}
__host__ __device__ inline uint32_t chunk_len(uint32_t c) { return c < kSmallCnt ? kSmallChunk : kBigChunk; }
inline uint32_t chunks_for_pos(uint32_t pos) {
  return pos < kSmallEnd ? (pos / kSmallChunk + 1u) : (kSmallCnt + (pos - kSmallEnd) / kBigChunk + 1u);
}
inline uint32_t whole_for_len(uint32_t len) {
  return len <= kSmallEnd ? (len / kSmallChunk) : (kSmallCnt + (len - kSmallEnd) / kBigChunk);
}

__device__ inline osmos_fb softmax_pack16(f8 s0, uint32_t rem, uint32_t hf, float scale, float& m, float& l,
                                          float& alpha) {
  return attn_g16::softmax_pack16(s0, 0u, rem, hf, scale, m, l, alpha);
}

__device__ inline uint64_t phys_row16(uint32_t kb, const int32_t* pages, uint32_t page_shift) {
  if (!pages) return kb;
  const uint32_t pg = (uint32_t) osmos_readfirstlane((int) (kb >> page_shift));
  const uint32_t pp = (uint32_t) osmos_readfirstlane(pages[pg]);
  return ((uint64_t) pp << page_shift) + (kb & ((1u << page_shift) - 1u));
}

// --- 1-wave single-token kernel (plain decode & tail chunks of drafted verify): zero barriers, 6 KB LDS ---
struct DecOne {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  uint32_t pos, c0, n_ch, chunk_base, nc, pad;
};
template <uint32_t N>
struct DecOneBatch {
  DecOne t[N];
};

// --- 2-wave K/V split single-token kernel (plain decode & tail chunks of drafted verify):
// Wave 0 holds qa[0..7] + o[0..3], loads+dequants K (cross-half packed-f16, 4 blocks pipelined) -> 8 QK WMMAs -> softmax
// Wave 1 holds o[4..7] (zero qa pressure), software-pipelines V loads + packed-f16 dequant into shared vt (6 KB / 2 waves)
// Both waves execute 4 PV WMMAs in parallel -> 0-ULP identical to 1-wave baseline, ~1.2-2.2x faster!
template <uint32_t N>
__global__ __launch_bounds__(64) void fa_dec16_one_kernel(DecOneBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                          uint32_t page_shift, float scale, float* ml, float* po) {
  const DecOne& it = b.t[blockIdx.z];
  if (blockIdx.y >= it.n_ch) return;
  const uint32_t chunk = it.c0 + blockIdx.y, kvh = blockIdx.x;
  const uint32_t k0 = chunk_start(chunk), clen = chunk_len(chunk), len = it.pos + 1;
  if (k0 >= len) return;
  const uint32_t k1 = k0 + clen < len ? k0 + clen : len;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t *kc_h = it.kc + kvh_off, *vc_h = it.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  __shared__ __attribute__((aligned(32))) _Float16 vt[kHead * kKeyLds];
  __shared__ __attribute__((aligned(32))) uint32_t pb_s[kTile * 8];
  __shared__ float alpha_s[kTile];
  __shared__ uint32_t rescale_s;

  osmos_fa qa[kCols];
  if (wave == 0) load_q16(it.q, kvh, hrow, qa);

  // V loader mapping on wave 1: 32 lanes load 64 Q8_0 blocks (2 blocks/lane: 4 consecutive lanes read 136B of one key)
  const uint32_t vb = lane & 3u, vr0 = lane >> 2, vr1 = vr0 + 8u, vd0 = vb * Q4X_KV_BLOCK;
  const uint32_t voff0 = vr0 * (uint32_t) row + vb * Q4X_KV_BLOCK_BYTES;
  const uint32_t voff1 = vr1 * (uint32_t) row + vb * Q4X_KV_BLOCK_BYTES;
  const uint32_t kroff = hrow * (uint32_t) row;
  const uint32_t k_qoff = 2u + hf * 16u;

  float m = -INFINITY, l = 0.0f;
  f8 o[4] = {};
  const bool one_page = !it.pages || (1u << page_shift) >= clen;
  const uint64_t p0_off = one_page ? phys_row16(k0, it.pages, page_shift) * row : 0ull;
  auto off_of = [&](uint32_t kb) -> uint64_t {
    return one_page ? p0_off + (uint64_t) (kb - k0) * row : phys_row16(kb, it.pages, page_shift) * row;
  };

  uint16_t pvs0 = 0, pvs1 = 0;
  uint32_t pvq0[8] = {}, pvq1[8] = {};
  auto fetch_v = [&](uint32_t kb) {
    const uint32_t rem = k1 - kb;
    const uint8_t* bv = vc_h + off_of(kb);
    if (rem >= kStep || vr0 < rem) {
      pvs0 = *(const uint16_t*) (bv + voff0);
      __builtin_memcpy(pvq0, bv + voff0 + 2, 32);
    } else {
      pvs0 = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pvq0[w] = 0;
    }
    if (rem >= kStep || vr1 < rem) {
      pvs1 = *(const uint16_t*) (bv + voff1);
      __builtin_memcpy(pvq1, bv + voff1 + 2, 32);
    } else {
      pvs1 = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pvq1[w] = 0;
    }
  };
  if (wave == 1) fetch_v(k0);

  for (uint32_t kb = k0; kb < k1; kb += kStep) {
    const uint32_t rem = k1 - kb;
    osmos_fb pb;
    float alpha = 1.0f;
    bool rescale = false;

    if (wave == 0) {
      const uint8_t* bk = kc_h + off_of(kb);
      f8 s0 = {};
      const bool k_ok = rem >= kStep || hrow < rem;
      uint16_t ks[4] = {};
      uint32_t kq[4][4] = {};
      if (k_ok) {
#pragma unroll
        for (int blk = 0; blk < kHead / Q4X_KV_BLOCK; blk++) {
          const uint8_t* p = bk + kroff + blk * Q4X_KV_BLOCK_BYTES;
          ks[blk] = *(const uint16_t*) p;
          __builtin_memcpy(kq[blk], p + k_qoff, 16);
        }
      }
#pragma unroll
      for (int blk = 0; blk < kHead / Q4X_KV_BLOCK; blk++) {
        attn_g16::u32x8 mine = {};
        if (k_ok) {
          const uint32_t d2 = osmos_f16_splat(ks[blk]);
#pragma unroll
          for (int w = 0; w < 4; w++) {
            uint32_t lo, hi;
            osmos_q8_dequant4_u32(kq[blk][w], d2, lo, hi);
            mine[2 * w] = lo, mine[2 * w + 1] = hi;
          }
        }
        attn_g16::u32x8 oth;
#pragma unroll
        for (int w = 0; w < 8; w++) oth[w] = osmos_other_half_u(mine[w]);
        const osmos_fa ka0 = __builtin_bit_cast(osmos_fa, hf ? oth : mine);
        const osmos_fa ka1 = __builtin_bit_cast(osmos_fa, hf ? mine : oth);
        s0 = osmos_mma(ka0, qa[2 * blk], s0);
        s0 = osmos_mma(ka1, qa[2 * blk + 1], s0);
      }
      pb = softmax_pack16(s0, rem, hf, scale, m, l, alpha);
      rescale = __any(alpha != 1.0f);
      if (!hf) {
        *(attn_g16::u32x8*) (pb_s + hrow * 8) = __builtin_bit_cast(attn_g16::u32x8, pb);
        alpha_s[hrow] = alpha;
        if (hrow == 0) rescale_s = rescale ? 1u : 0u;
      }
    } else {
      const uint32_t d0 = osmos_f16_splat(pvs0), d1 = osmos_f16_splat(pvs1);
      uint16_t* vtu = (uint16_t*) vt;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        uint32_t lo0, hi0, lo1, hi1;
        osmos_q8_dequant4_u32(pvq0[w], d0, lo0, hi0);
        osmos_q8_dequant4_u32(pvq1[w], d1, lo1, hi1);
        const uint32_t db = vd0 + (uint32_t) w * 4u;
        vtu[(db + 0) * kKeyLds + vr0] = (uint16_t) lo0;
        vtu[(db + 1) * kKeyLds + vr0] = (uint16_t) (lo0 >> 16);
        vtu[(db + 2) * kKeyLds + vr0] = (uint16_t) hi0;
        vtu[(db + 3) * kKeyLds + vr0] = (uint16_t) (hi0 >> 16);
        vtu[(db + 0) * kKeyLds + vr1] = (uint16_t) lo1;
        vtu[(db + 1) * kKeyLds + vr1] = (uint16_t) (lo1 >> 16);
        vtu[(db + 2) * kKeyLds + vr1] = (uint16_t) hi1;
        vtu[(db + 3) * kKeyLds + vr1] = (uint16_t) (hi1 >> 16);
      }
      if (kb + kStep < k1) fetch_v(kb + kStep);
    }
    __syncthreads();
    if (wave == 1) {
      pb = __builtin_bit_cast(osmos_fb, *(const attn_g16::u32x8*) (pb_s + hrow * 8));
      alpha = alpha_s[hrow];
      rescale = rescale_s != 0u;
    }
    const uint32_t c0 = wave * 4u;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      f8 x = o[c];
      if (rescale) x = x * alpha;
      o[c] = osmos_mma(osmos_load_a(vt + (c0 + c) * kTile * kKeyLds, kKeyLds), pb, x);
    }
    __syncthreads();
  }
  const uint32_t cb = (uint32_t) osmos_readfirstlane((int) it.chunk_base);
  const uint32_t nch = (uint32_t) osmos_readfirstlane((int) it.nc);
  const uint64_t cslot = (uint64_t) cb * kv_heads + (uint64_t) kvh * nch + chunk;
  if (wave == 0 && !hf) ((float2*) ml)[cslot * kTile + hrow] = make_float2(m, l);
  float* base = po + cslot * (kHead * kTile) + wave * 4u * kTile * kTile;
  const uint32_t voff = hf * kTile + hrow;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float* bc = base + c * kTile * kTile;
#pragma unroll
    for (int j = 0; j < 8; j++) bc[voff + j * (2 * kTile)] = o[c][j];
  }
}

// --- 8-wave multi-token group kernel (whole chunks of drafted verify: 1 KV read shared across nt = 2..8 tokens) ---
struct DecGrp {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  uint32_t nt, whole;
  uint32_t chunk_base[kGrpMax], nc[kGrpMax];
};
template <uint32_t N>
struct DecGrpBatch {
  DecGrp g[N];
};

template <uint32_t N>
__global__ __launch_bounds__(256) void fa_dec16_grp_kernel(DecGrpBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                           uint32_t page_shift, float scale, float* ml, float* po) {
  const DecGrp& gr = b.g[blockIdx.z];
  const uint32_t chunk = blockIdx.y, kvh = blockIdx.x;
  if (chunk >= gr.whole) return;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t k0 = chunk_start(chunk), clen = chunk_len(chunk), k1 = k0 + clen;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t *kc_h = gr.kc + kvh_off, *vc_h = gr.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  __shared__ __attribute__((aligned(32))) _Float16 ks[kTile * kRowLds], vt[kHead * kKeyLds];
  osmos_fa qa[kCols];
  if (wave < gr.nt) load_q16(gr.q + (uint64_t) wave * heads * kHead, kvh, hrow, qa);

  // 256 threads load 16 keys x 128 dims = 1 item (8 values) of K and 1 item of V per thread
  const uint32_t tid = threadIdx.x;
  const uint32_t kr = tid >> 4, kd = (tid & 15u) * kLoad;
  const uint32_t vr = tid & 15u, vd = (tid >> 4) * kLoad;
  const uint32_t k_boff = kr * (uint32_t) row + (kd >> 5) * Q4X_KV_BLOCK_BYTES;
  const uint32_t v_boff = vr * (uint32_t) row + (vd >> 5) * Q4X_KV_BLOCK_BYTES;
  const uint32_t k_qoff = k_boff + 2u + (kd & 31u), v_qoff = v_boff + 2u + (vd & 31u);

  struct Raw1 {
    uint32_t kq0, kq1, vq0, vq1;
    uint16_t ksc, vsc;
  };
  const bool one_page = !gr.pages || (1u << page_shift) >= clen;
  const uint64_t p0_off = one_page ? phys_row16(k0, gr.pages, page_shift) * row : 0ull;
  auto fetch = [&](Raw1& r, uint32_t kb) {
    const uint64_t off = one_page ? p0_off + (uint64_t) (kb - k0) * row : phys_row16(kb, gr.pages, page_shift) * row;
    const uint8_t *bk = kc_h + off, *bv = vc_h + off;
    r.ksc = *(const uint16_t*) (bk + k_boff);
    uint64_t kq, vq;
    __builtin_memcpy(&kq, bk + k_qoff, kLoad);
    r.kq0 = (uint32_t) kq, r.kq1 = (uint32_t) (kq >> 32);
    r.vsc = *(const uint16_t*) (bv + v_boff);
    __builtin_memcpy(&vq, bv + v_qoff, kLoad);
    r.vq0 = (uint32_t) vq, r.vq1 = (uint32_t) (vq >> 32);
  };

  float m = -INFINITY, l = 0.0f;
  f8 o[kCols] = {};
  Raw1 raw;
  fetch(raw, k0);
  uint16_t* vtu = (uint16_t*) vt;
  for (uint32_t kb = k0; kb < k1; kb += kStep) {
    __syncthreads();
    {
      const uint32_t dk = osmos_f16_splat(raw.ksc), dv = osmos_f16_splat(raw.vsc);
      uint32_t k0w, k1w, k2w, k3w, v0w, v1w, v2w, v3w;
      osmos_q8_dequant4_u32(raw.kq0, dk, k0w, k1w);
      osmos_q8_dequant4_u32(raw.kq1, dk, k2w, k3w);
      *(uint4*) (ks + kr * kRowLds + kd) = make_uint4(k0w, k1w, k2w, k3w);
      osmos_q8_dequant4_u32(raw.vq0, dv, v0w, v1w);
      osmos_q8_dequant4_u32(raw.vq1, dv, v2w, v3w);
      vtu[(vd + 0) * kKeyLds + vr] = (uint16_t) v0w;
      vtu[(vd + 1) * kKeyLds + vr] = (uint16_t) (v0w >> 16);
      vtu[(vd + 2) * kKeyLds + vr] = (uint16_t) v1w;
      vtu[(vd + 3) * kKeyLds + vr] = (uint16_t) (v1w >> 16);
      vtu[(vd + 4) * kKeyLds + vr] = (uint16_t) v2w;
      vtu[(vd + 5) * kKeyLds + vr] = (uint16_t) (v2w >> 16);
      vtu[(vd + 6) * kKeyLds + vr] = (uint16_t) v3w;
      vtu[(vd + 7) * kKeyLds + vr] = (uint16_t) (v3w >> 16);
    }
    __syncthreads();
    if (kb + kStep < k1) fetch(raw, kb + kStep);
    if (wave < gr.nt) {
      f8 s0 = {};
#pragma unroll
      for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a(ks + g * kTile, kRowLds), qa[g], s0);
      float alpha;
      const osmos_fb pb = softmax_pack16(s0, kStep, hf, scale, m, l, alpha);
      pv_accum16(vt, pb, alpha, o);
    }
  }
  if (wave < gr.nt)
    store_partial16(ml, po, kv_heads, kvh, hrow, hf, gr.chunk_base[wave], gr.nc[wave], chunk, m, l, o);
}

// --- coalesced [tok][kvh][chunk][dim][hrow] merge: 256 threads own 16 dims x 16 heads ---
struct DecMergeItem {
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t chunk_base, nc, x16_row, pad;
};
template <uint32_t N>
struct DecMergeBatch {
  DecMergeItem t[N];
};

// --- coalesced [tok][kvh][chunk][dim][hrow] split-K merge: 1 wave owns 1 dim x 16 heads (256 blocks at S=1 -> full GPU!)
// hf=0 and hf=1 load/exp2f even & odd chunks in parallel (8 chunks/iter pipelined) and accumulate in exact c = 0..nc-1 order
template <uint32_t N>
__global__ __launch_bounds__(32) void fa_dec16_merge_kernel(DecMergeBatch<N> b, const float* ml, const float* po,
                                                            uint32_t heads, uint32_t kv_heads, uint32_t gate_span) {
  const uint32_t kvh = blockIdx.x >> 7, dim = blockIdx.x & 127u, ti = blockIdx.y;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, hrow = lane & 15u;
  const DecMergeItem& it = b.t[ti];
  const uint32_t nc = it.nc;
  const uint64_t cslot0 = (uint64_t) it.chunk_base * kv_heads + (uint64_t) kvh * nc;
  const float2* ml_g = (const float2*) ml + cslot0 * kTile;
  const float* po_g = po + cslot0 * (kHead * kTile) + (uint64_t) dim * kTile + hrow;
  float val;
  if (nc == 1) {
    val = po_g[0] / ml_g[hrow].y;
  } else {
    float mx = -INFINITY;
    for (uint32_t c = hf; c < nc; c += 2u) mx = fmaxf(mx, ml_g[(uint64_t) c * kTile + hrow].x);
    mx = fmaxf(mx, osmos_other_half(mx));
    float sum = 0.0f, acc = 0.0f;
    uint32_t c = 0;
    for (; c + 8u <= nc; c += 8u) {
      const float2 p0 = ml_g[(uint64_t) (c + 0 + hf) * kTile + hrow];
      const float2 p1 = ml_g[(uint64_t) (c + 2 + hf) * kTile + hrow];
      const float2 p2 = ml_g[(uint64_t) (c + 4 + hf) * kTile + hrow];
      const float2 p3 = ml_g[(uint64_t) (c + 6 + hf) * kTile + hrow];
      const float v0 = po_g[(uint64_t) (c + 0 + hf) * (kHead * kTile)];
      const float v1 = po_g[(uint64_t) (c + 2 + hf) * (kHead * kTile)];
      const float v2 = po_g[(uint64_t) (c + 4 + hf) * (kHead * kTile)];
      const float v3 = po_g[(uint64_t) (c + 6 + hf) * (kHead * kTile)];
      const float w0 = osmos_exp2f(p0.x - mx), w1 = osmos_exp2f(p1.x - mx);
      const float w2 = osmos_exp2f(p2.x - mx), w3 = osmos_exp2f(p3.x - mx);
      const float s0 = p0.y * w0, s1 = p1.y * w1, s2 = p2.y * w2, s3 = p3.y * w3;
      const float a0 = v0 * w0, a1 = v1 * w1, a2 = v2 * w2, a3 = v3 * w3;
      const float s0o = osmos_other_half(s0), a0o = osmos_other_half(a0);
      const float s1o = osmos_other_half(s1), a1o = osmos_other_half(a1);
      const float s2o = osmos_other_half(s2), a2o = osmos_other_half(a2);
      const float s3o = osmos_other_half(s3), a3o = osmos_other_half(a3);
      sum += s0, sum += s0o, acc += a0, acc += a0o;
      sum += s1, sum += s1o, acc += a1, acc += a1o;
      sum += s2, sum += s2o, acc += a2, acc += a2o;
      sum += s3, sum += s3o, acc += a3, acc += a3o;
    }
    for (; c + 2u <= nc; c += 2u) {
      const float2 p0 = ml_g[(uint64_t) (c + hf) * kTile + hrow];
      const float v0 = po_g[(uint64_t) (c + hf) * (kHead * kTile)];
      const float w0 = osmos_exp2f(p0.x - mx);
      const float s0 = p0.y * w0, a0 = v0 * w0;
      const float s0o = osmos_other_half(s0), a0o = osmos_other_half(a0);
      sum += s0, sum += s0o, acc += a0, acc += a0o;
    }
    if (c < nc && !hf) {
      const float2 p = ml_g[(uint64_t) c * kTile + hrow];
      const float w = osmos_exp2f(p.x - mx);
      sum += p.y * w;
      acc += po_g[(uint64_t) c * (kHead * kTile)] * w;
    }
    val = acc / sum;
  }
  if (!hf) {
    const uint32_t oh = kvh * kTile + hrow;
    const uint64_t hi = (uint64_t) oh * kHead + dim;
    const float out_v = val * sigmoid(it.gate[hi / gate_span]);
    it.out[hi] = out_v;
    if (it.x16) {
      const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
      x16_side(side, hi, out_v);
    }
  }
}

template <uint32_t N>
inline bool launch_ones(const DecOne* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                        uint32_t psh, float scale, float* ml, float* po, hipStream_t stream) {
  DecOneBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_dec16_one_kernel<N><<<dim3(kv_heads, max_ch, n), 64, 0, stream>>>(b, heads, kv_heads, psh, scale, ml, po);
  return ok();
}

template <uint32_t N>
inline bool launch_grps(const DecGrp* items, uint32_t n, uint32_t max_w, uint32_t heads, uint32_t kv_heads,
                        uint32_t psh, float scale, float* ml, float* po, hipStream_t stream) {
  DecGrpBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.g[i] = items[i];
  fa_dec16_grp_kernel<N><<<dim3(kv_heads, max_w, n), 256, 0, stream>>>(b, heads, kv_heads, psh, scale, ml, po);
  return ok();
}

template <uint32_t N>
inline bool launch_merges(const DecMergeItem* items, uint32_t n, const float* ml, const float* po, uint32_t heads,
                          uint32_t kv_heads, uint32_t gate_span, hipStream_t stream) {
  DecMergeBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_dec16_merge_kernel<N><<<dim3(kv_heads * kHead, n), 32, 0, stream>>>(b, ml, po, heads, kv_heads, gate_span);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_bytes, hipStream_t stream) {
  if (!scratch || d.dk != kHead || d.heads / d.kv_heads != kTile || d.slots) return false;
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t psh = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t qs = (uint64_t) d.heads * kHead, os = qs, gs = qs / span;
  const uint64_t cap_chunks = (scratch_bytes / sizeof(float)) / ((uint64_t) d.heads * (kHead + 2));
  const float scale = d.scaling > 0.0f ? d.scaling : 1.0f / sqrtf((float) kHead);

  DecOne ones[kOneBatch];
  DecGrp grps[kGrpBatch];
  DecMergeItem merges[kMergeBatch];
  uint32_t n_one = 0, n_grp = 0, n_mrg = 0, max_one_ch = 0, max_whole = 0;
  uint64_t used_chunks = 0;

  auto flush = [&]() -> bool {
    if (!n_mrg) return true;
    float* ml = scratch;
    float* po = scratch + used_chunks * d.heads * 2;
    if (n_grp) {
      const bool r = n_grp <= 8
                         ? launch_grps<8>(grps, n_grp, max_whole, d.heads, d.kv_heads, psh, scale, ml, po, stream)
                         : launch_grps<kGrpBatch>(grps, n_grp, max_whole, d.heads, d.kv_heads, psh, scale, ml, po, stream);
      if (!r) return false;
    }
    if (n_one) {
      const bool r = n_one <= 8
                         ? launch_ones<8>(ones, n_one, max_one_ch, d.heads, d.kv_heads, psh, scale, ml, po, stream)
                         : launch_ones<kOneBatch>(ones, n_one, max_one_ch, d.heads, d.kv_heads, psh, scale, ml, po, stream);
      if (!r) return false;
    }
    const bool rm = n_mrg <= 8 ? launch_merges<8>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream)
                               : launch_merges<kMergeBatch>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream);
    n_one = n_grp = n_mrg = max_one_ch = max_whole = 0;
    used_chunks = 0;
    return rm;
  };

  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
    for (uint32_t t0 = 0; t0 < stp.n_tok; t0 += kGrpMax) {
      const uint32_t nt = stp.n_tok - t0 < kGrpMax ? stp.n_tok - t0 : kGrpMax;
      const uint32_t pos0 = stp.pos0 + t0;
      const uint32_t whole = nt >= 2 ? whole_for_len(pos0 + 1) : 0u;
      uint64_t need_chunks = 0;
      uint32_t need_ones = 0;
      for (uint32_t j = 0; j < nt; j++) {
        const uint32_t nc = chunks_for_pos(pos0 + j);
        need_chunks += nc;
        if (nc > whole) need_ones++;
      }
      if (need_chunks > cap_chunks) {
        // single token exceeds scratch only if cap_chunks < nc; split nt down to 1 if group exceeds scratch
        if (nt > 1) {
          for (uint32_t j = 0; j < nt; j++) {
            const uint32_t pos = pos0 + j, nc = chunks_for_pos(pos);
            if (nc > cap_chunks) return false;
            if (n_mrg && (used_chunks + nc > cap_chunks || n_one == kOneBatch || n_mrg == kMergeBatch))
              if (!flush()) return false;
            const uint32_t cb = (uint32_t) used_chunks;
            used_chunks += nc;
            ones[n_one++] = {stp.q + (t0 + j) * qs, (const uint8_t*) k.k, (const uint8_t*) k.v, k.block_table,
                             pos, 0u, nc, cb, nc, 0u};
            if (nc > max_one_ch) max_one_ch = nc;
            merges[n_mrg++] = {stp.gate + (t0 + j) * gs, stp.out + (t0 + j) * os, stp.x16, stp.overflow,
                               cb, nc, stp.x16_row0 + t0 + j, 0u};
          }
          continue;
        }
        return false;
      }
      if (n_mrg && (used_chunks + need_chunks > cap_chunks || (whole && n_grp == kGrpBatch) ||
                    n_one + need_ones > kOneBatch || n_mrg + nt > kMergeBatch)) {
        if (!flush()) return false;
      }
      DecGrp gr{};
      if (whole) {
        gr.q = stp.q + t0 * qs;
        gr.kc = (const uint8_t*) k.k;
        gr.vc = (const uint8_t*) k.v;
        gr.pages = k.block_table;
        gr.nt = nt;
        gr.whole = whole;
      }
      for (uint32_t j = 0; j < nt; j++) {
        const uint32_t pos = pos0 + j, nc = chunks_for_pos(pos);
        const uint32_t cb = (uint32_t) used_chunks;
        used_chunks += nc;
        if (whole) gr.chunk_base[j] = cb, gr.nc[j] = nc;
        if (nc > whole) {
          const uint32_t tail = nc - whole;
          ones[n_one++] = {stp.q + (t0 + j) * qs, (const uint8_t*) k.k, (const uint8_t*) k.v, k.block_table,
                           pos, whole, tail, cb, nc, 0u};
          if (tail > max_one_ch) max_one_ch = tail;
        }
        merges[n_mrg++] = {stp.gate + (t0 + j) * gs, stp.out + (t0 + j) * os, stp.x16, stp.overflow,
                           cb, nc, stp.x16_row0 + t0 + j, 0u};
      }
      if (whole) {
        grps[n_grp++] = gr;
        if (whole > max_whole) max_whole = whole;
      }
    }
  }
  return flush();
}

}  // namespace attn_dec16
