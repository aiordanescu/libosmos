// Muse-Glimmer-1.5 hybrid attention (G == 16, HD == 128, ATTN_GATE_VALUE, F16 / Q4_1, SWA ring or paged global):
// multi-tier fixed absolute chunk boundaries (128 keys for SWA and Global [0, 4K), 1024 for [4K, 32K), 4096 for [32K, 128K),
// 8192 for [128K, inf)) with 2-wave K/V-split M=1 kernel (fa_mg16_one_kernel) and double-buffered 8/16-wave batched
// shared-KV kernel (fa_mg16_kernel), merged via attn_g16::merge_wave16.
// Strict 0-ULP identical across M = 1 decode, M = 16 DFlash-2 verify, M = 512 prefill, and S = 1..64 concurrent batches.
#pragma once
#include <cstdint>

#include "attn_g16_common.h"
#include "block.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

namespace attn_mg16 {

using launches::ok;
using launches::st;

using attn_g16::f8;
using attn_g16::kCols;
using attn_g16::kHead;
using attn_g16::kKeyLds;
using attn_g16::kRowLds;
using attn_g16::kStep;
using attn_g16::kTile;
using attn_g16::Alpha;
using attn_g16::any_rescale;
using attn_g16::load_q16;
using attn_g16::merge_wave16;
using attn_g16::pv_accum16;
using attn_g16::scale_acc;
using attn_g16::softmax_pack16;
using attn_g16::SoftmaxState;
using attn_g16::store_partial16;

// Position-only powers-of-2 fixed absolute chunk schedule (every tier boundary aligns to KV_PAGE_TOKENS = 512):
//   SWA          :  128 keys/chunk (window = 2048 -> 16 chunks)
//   [0, 4K)      :  128 keys/chunk ( 32 chunks -> saturates 40 CUs at short context)
//   [4K, 32K)    : 1024 keys/chunk ( 28 chunks ->  60 @ 32K)
//   [32K, 128K)  : 4096 keys/chunk ( 24 chunks ->  84 @ 128K)
//   [128K, inf)  : 8192 keys/chunk (111 @ 340K -> 29 MB M=16 partials fit in 32 MB MALL; 196 @ 1M -> -1.9 GiB scratch)
constexpr uint32_t kSmallChunk = 128;
constexpr uint32_t kMidChunk = 1024;
constexpr uint32_t kLargeChunk = 4096;
constexpr uint32_t kHugeChunk = 8192;
constexpr uint32_t kCnt0 = 32;
constexpr uint32_t kEnd0 = kCnt0 * kSmallChunk;             // 4,096
constexpr uint32_t kCnt1 = 28;
constexpr uint32_t kEnd1 = kEnd0 + kCnt1 * kMidChunk;       // 32,768
constexpr uint32_t kCnt2 = 24;
constexpr uint32_t kEnd2 = kEnd1 + kCnt2 * kLargeChunk;     // 131,072
constexpr uint32_t kOff1 = kCnt0;                           // 32
constexpr uint32_t kOff2 = kOff1 + kCnt1;                   // 60
constexpr uint32_t kOff3 = kOff2 + kCnt2;                   // 84

constexpr uint32_t kGrpMax = 16;
constexpr uint32_t kOneBatch = 32;
constexpr uint32_t kGrpBatch = 32;
constexpr uint32_t kMergeBatch = 128;

enum class Fmt : uint32_t { F16 = 0, Q4_1 = 1 };

__host__ __device__ inline uint32_t chunk_start(uint32_t c, bool swa) {
  if (swa || c < kOff1) return c * kSmallChunk;
  if (c < kOff2) return kEnd0 + (c - kOff1) * kMidChunk;
  if (c < kOff3) return kEnd1 + (c - kOff2) * kLargeChunk;
  return kEnd2 + (c - kOff3) * kHugeChunk;
}
__host__ __device__ inline uint32_t chunk_len(uint32_t c, bool swa) {
  if (swa || c < kOff1) return kSmallChunk;
  if (c < kOff2) return kMidChunk;
  if (c < kOff3) return kLargeChunk;
  return kHugeChunk;
}
__host__ __device__ inline uint32_t chunk_of_pos(uint32_t pos, bool swa) {
  if (swa || pos < kEnd0) return pos / kSmallChunk;
  if (pos < kEnd1) return kOff1 + (pos - kEnd0) / kMidChunk;
  if (pos < kEnd2) return kOff2 + (pos - kEnd1) / kLargeChunk;
  return kOff3 + (pos - kEnd2) / kHugeChunk;
}

inline uint64_t scratch_bytes(uint32_t max_tokens, uint32_t heads, uint32_t max_keys, uint32_t window) {
  const bool swa = window != 0;
  const uint64_t max_nc = swa ? ((uint64_t) window / kSmallChunk + 2ull) : ((uint64_t) chunk_of_pos(max_keys, false) + 2ull);
  const uint64_t toks = max_tokens < 64u ? 64u : max_tokens;
  const uint64_t slots = max_nc * (toks < 64u ? toks : 64u);
  const uint64_t min_slots = max_nc * kGrpMax;
  const uint64_t use = slots > min_slots ? slots : min_slots;
  return use * (uint64_t) heads * (kHead + 2) * sizeof(float);
}

__device__ inline uint64_t row_bytes_of(uint32_t kv_heads, Fmt fmt) {
  if (fmt == Fmt::F16) return (uint64_t) kv_heads * kHead * sizeof(_Float16);
  return (uint64_t) kv_heads * (kHead / QTYPE_Q4_1_VALUES) * QTYPE_Q4_1_BYTES;
}

__device__ inline uint64_t kvh_off_of(uint32_t kvh, Fmt fmt) {
  if (fmt == Fmt::F16) return (uint64_t) kvh * kHead * sizeof(_Float16);
  return (uint64_t) kvh * (kHead / QTYPE_Q4_1_VALUES) * QTYPE_Q4_1_BYTES;
}

__device__ inline uint64_t phys_row(uint32_t key_pos, uint32_t ring_slots, const int32_t* pages, uint32_t page_shift) {
  if (ring_slots) return (uint64_t) (key_pos % ring_slots);
  if (!pages) return (uint64_t) key_pos;
  const uint32_t pg = (uint32_t) osmos_readfirstlane((int) (key_pos >> page_shift));
  const uint32_t pp = (uint32_t) osmos_readfirstlane(pages[pg]);
  return ((uint64_t) pp << page_shift) + (key_pos & ((1u << page_shift) - 1u));
}

// Conflict-free LDS transpose for wave mapping vr = lt & 15, vd = (lt >> 4) * 8 (even/odd keys in adjacent lanes)
__device__ inline void store_vt8_conflict_free(uint32_t* vtu32, uint4 vw, uint32_t vd, uint32_t vr, uint32_t hf) {
  constexpr uint32_t kStride32 = kKeyLds / 2u;
  const uint32_t vr_pair = vr >> 1;
  const bool vr_odd = (vr & 1u) != 0u;
  const uint32_t hf_xor = hf << 1;
  const uint32_t s0 = vr_odd ? vw.x : vw.z, s1 = vr_odd ? vw.y : vw.w;
  const uint32_t p0 = osmos_xor1_u32(s0), p1 = osmos_xor1_u32(s1);
  const uint32_t e0 = vr_odd ? p0 : vw.x, o0 = vr_odd ? vw.z : p0;
  const uint32_t e1 = vr_odd ? p1 : vw.y, o1 = vr_odd ? vw.w : p1;
  uint32_t q0 = (e0 & 0xffffu) | (o0 << 16);
  uint32_t q1 = (e0 >> 16) | (o0 & 0xffff0000u);
  uint32_t q2 = (e1 & 0xffffu) | (o1 << 16);
  uint32_t q3 = (e1 >> 16) | (o1 & 0xffff0000u);
  if (hf) {
    uint32_t t = q0; q0 = q2; q2 = t;
    t = q1; q1 = q3; q3 = t;
  }
  const uint32_t db = vd + (vr_odd ? 4u : 0u);
  vtu32[(db + (0u ^ hf_xor)) * kStride32 + vr_pair] = q0;
  vtu32[(db + (1u ^ hf_xor)) * kStride32 + vr_pair] = q1;
  vtu32[(db + (2u ^ hf_xor)) * kStride32 + vr_pair] = q2;
  vtu32[(db + (3u ^ hf_xor)) * kStride32 + vr_pair] = q3;
}

// Conflict-free LDS transpose for coalesced 4-lanes/key wave mapping (vb = lane & 3, vr = base + (lane >> 2)):
// lane ^ 4 pairs even/odd keys at identical vb and dim, and vb-XOR spreads all 32 lanes across 32 distinct LDS banks.
__device__ inline void store_vt8_conflict_free_vb(uint32_t* vtu32, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t d0_off, uint32_t vr_pair, bool odd, uint32_t vb) {
  constexpr uint32_t kStride32 = kKeyLds / 2u;
  const uint32_t s0 = odd ? a0 : a2, s1 = odd ? a1 : a3;
  const uint32_t p0 = osmos_shfl_xor_u32(s0, 4), p1 = osmos_shfl_xor_u32(s1, 4);
  const uint32_t e0 = odd ? p0 : a0, o0 = odd ? a2 : p0;
  const uint32_t e1 = odd ? p1 : a1, o1 = odd ? a3 : p1;
  uint32_t q0 = (e0 & 0xffffu) | (o0 << 16);
  uint32_t q1 = (e0 >> 16) | (o0 & 0xffff0000u);
  uint32_t q2 = (e1 & 0xffffu) | (o1 << 16);
  uint32_t q3 = (e1 >> 16) | (o1 & 0xffff0000u);
  if (vb & 1u) {
    uint32_t t = q0; q0 = q1; q1 = t;
    t = q2; q2 = q3; q3 = t;
  }
  if (vb & 2u) {
    uint32_t t = q0; q0 = q2; q2 = t;
    t = q1; q1 = q3; q3 = t;
  }
  const uint32_t db = d0_off + (odd ? 4u : 0u);
  vtu32[(db + (0u ^ vb)) * kStride32 + vr_pair] = q0;
  vtu32[(db + (1u ^ vb)) * kStride32 + vr_pair] = q1;
  vtu32[(db + (2u ^ vb)) * kStride32 + vr_pair] = q2;
  vtu32[(db + (3u ^ vb)) * kStride32 + vr_pair] = q3;
}

__device__ inline void pv_accum16_masked(const _Float16* vt, osmos_fb pb, const Alpha& alpha, uint32_t lo_m,
                                         uint32_t hi_m, f8 o[kCols]) {
  const uint32_t lo_s = (uint32_t) osmos_readfirstlane((int) lo_m);
  const uint32_t hi_s = (uint32_t) osmos_readfirstlane((int) hi_m);
  const bool partial = (lo_s != 0u || hi_s < kStep);
  const uint32_t km = ((1u << hi_s) - 1u) & ~((1u << lo_s) - 1u);
  const bool rescale = any_rescale(alpha);
#if defined(__CUDACC__)
  const uint32_t q = threadIdx.x & 3u;
  const uint32_t m_lo =
      (((km >> (2u * q)) & 1u) ? 0x0000FFFFu : 0u) | (((km >> (2u * q + 1u)) & 1u) ? 0xFFFF0000u : 0u);
  const uint32_t m_hi =
      (((km >> (2u * q + 8u)) & 1u) ? 0x0000FFFFu : 0u) | (((km >> (2u * q + 9u)) & 1u) ? 0xFFFF0000u : 0u);
#endif
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    f8 x = o[c];
    if (rescale) x = scale_acc(x, alpha);
    osmos_fa va = osmos_load_a_lds(vt + c * kTile * kKeyLds, kKeyLds);
    if (partial) {
#if !defined(__CUDACC__)
      attn_g16::u32x8 aw = __builtin_bit_cast(attn_g16::u32x8, va);
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const uint32_t m0 = ((km >> (2 * w)) & 1u) ? 0x0000FFFFu : 0u;
        const uint32_t m1 = ((km >> (2 * w + 1)) & 1u) ? 0xFFFF0000u : 0u;
        aw[w] &= (m0 | m1);
      }
      va = __builtin_bit_cast(osmos_fa, aw);
#else
      va.r[0] &= m_lo;
      va.r[1] &= m_lo;
      va.r[2] &= m_hi;
      va.r[3] &= m_hi;
#endif
    }
    o[c] = osmos_mma(va, pb, x);
  }
}

// --- 2-wave K/V-split single-token kernel (M = 1 plain decode & S x 1 batches; F16 / Q4_1; SWA & Global) ---
struct MgOne {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t pos, c_first, n_ch, chunk_base, nc, x16_row;
};

template <uint32_t N>
struct MgOneBatch {
  MgOne t[N];
};

template <Fmt FMT, bool SWA>
__device__ __attribute__((always_inline)) inline void fa_mg16_one_body(
    const MgOne& it, uint32_t heads, uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t page_shift,
    uint32_t gate_span, float scale, float* ml, float* po) {
  if (blockIdx.y >= it.n_ch) return;
  const uint32_t chunk = it.c_first + blockIdx.y, kvh = blockIdx.x;
  const uint32_t k0 = chunk_start(chunk, SWA), clen = chunk_len(chunk, SWA), k_end = k0 + clen;
  const uint32_t lo = (SWA && it.pos + 1u > window) ? (it.pos + 1u - window) : 0u;
  const uint32_t k_lo = lo > k0 ? lo : k0;
  const uint32_t k_hi = (it.pos + 1u) < k_end ? (it.pos + 1u) : k_end;
  if (k_lo >= k_hi) return;
  const uint32_t kb_start = k0 + ((k_lo - k0) & ~(kStep - 1u));

  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint64_t row = row_bytes_of(kv_heads, FMT);
  const uint64_t kvh_off = kvh_off_of(kvh, FMT);
  const uint8_t *kc_h = it.kc + kvh_off, *vc_h = it.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  __shared__ __attribute__((aligned(32))) _Float16 vt[kHead * kKeyLds];
#if defined(__CUDACC__)
  __shared__ __attribute__((aligned(32))) _Float16 ks[kTile * kRowLds];
  __shared__ __attribute__((aligned(32))) uint32_t pb_s[32][4];
#else
  __shared__ __attribute__((aligned(32))) uint32_t pb_s[kTile * 8];
#endif
  __shared__ float alpha_s[kTile];
  __shared__ uint32_t rescale_s;

  osmos_fb qa[kCols];
  if (wave == 0u) load_q16(it.q, kvh, hrow, qa);

  const uint32_t vb = lane & 3u, vr0 = lane >> 2, vr1 = vr0 + 8u, vd0 = vb * 32u;
  const uint32_t vr_pair = vr0 >> 1;
  const bool vr_odd = (vr0 & 1u) != 0u;
  const uint32_t page_mask = it.pages ? ((1u << page_shift) - 1u) : 0u;
  const uint64_t step_bytes = (uint64_t) kStep * row;

  auto global_off = [&](uint32_t kb) -> uint64_t { return phys_row(kb, 0u, it.pages, page_shift) * row; };

  uint32_t pvm0 = 0, pvm1 = 0;
  uint32_t pvq0[4] = {}, pvq1[4] = {};
  uint4 pvf0[4] = {}, pvf1[4] = {};

  auto fetch_v = [&](uint32_t kb, uint64_t g_off) {
    const uint32_t pk0 = kb + vr0, pk1 = kb + vr1;
    const bool ok0 = pk0 >= k_lo && pk0 < k_hi;
    const bool ok1 = pk1 >= k_lo && pk1 < k_hi;
    const uint64_t r0 = ok0 ? (SWA ? phys_row(pk0, ring_slots, nullptr, 0u) * row : g_off + (uint64_t) vr0 * row) : 0ull;
    const uint64_t r1 = ok1 ? (SWA ? phys_row(pk1, ring_slots, nullptr, 0u) * row : g_off + (uint64_t) vr1 * row) : 0ull;
    if constexpr (FMT == Fmt::Q4_1) {
      const uint32_t boff = vb * QTYPE_Q4_1_BYTES;
      if (ok0) {
        const uint8_t* p = vc_h + r0 + boff;
        pvm0 = *(const uint32_t*) p;
        pvq0[0] = *(const uint32_t*) (p + 4u);
        pvq0[1] = *(const uint32_t*) (p + 8u);
        pvq0[2] = *(const uint32_t*) (p + 12u);
        pvq0[3] = *(const uint32_t*) (p + 16u);
      } else {
        pvm0 = 0;
        pvq0[0] = pvq0[1] = pvq0[2] = pvq0[3] = 0;
      }
      if (ok1) {
        const uint8_t* p = vc_h + r1 + boff;
        pvm1 = *(const uint32_t*) p;
        pvq1[0] = *(const uint32_t*) (p + 4u);
        pvq1[1] = *(const uint32_t*) (p + 8u);
        pvq1[2] = *(const uint32_t*) (p + 12u);
        pvq1[3] = *(const uint32_t*) (p + 16u);
      } else {
        pvm1 = 0;
        pvq1[0] = pvq1[1] = pvq1[2] = pvq1[3] = 0;
      }
    } else {
      const uint32_t boff = vd0 * 2u;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      if (ok0) {
        const uint4* p = (const uint4*) (vc_h + r0 + boff);
        pvf0[0] = p[0], pvf0[1] = p[1], pvf0[2] = p[2], pvf0[3] = p[3];
      } else {
        pvf0[0] = pvf0[1] = pvf0[2] = pvf0[3] = z4;
      }
      if (ok1) {
        const uint4* p = (const uint4*) (vc_h + r1 + boff);
        pvf1[0] = p[0], pvf1[1] = p[1], pvf1[2] = p[2], pvf1[3] = p[3];
      } else {
        pvf1[0] = pvf1[1] = pvf1[2] = pvf1[3] = z4;
      }
    }
  };

  SoftmaxState sm{};
  f8 o[4] = {};
  uint64_t cur_off = SWA ? 0ull : global_off(kb_start);
  if (wave == 1u) fetch_v(kb_start, cur_off);

  for (uint32_t kb = kb_start; kb < k_hi; kb += kStep) {
    const uint32_t kb_next = kb + kStep;
    const uint64_t next_off =
        SWA ? 0ull
            : (kb_next < k_hi ? ((it.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next) : cur_off + step_bytes)
                              : 0ull);
    osmos_fb pb;
    Alpha alpha{};
    bool rescale = false;

    if (wave == 0u) {
#if !defined(__CUDACC__)
      const uint32_t pk = kb + hrow;
      const bool k_ok = pk >= k_lo && pk < k_hi;
      const uint8_t* kp =
          k_ok ? kc_h + (SWA ? phys_row(pk, ring_slots, nullptr, 0u) * row : cur_off + (uint64_t) hrow * row) : nullptr;
      f8 s0 = {};
      if constexpr (FMT == Fmt::Q4_1) {
        uint32_t kdm[2] = {}, kq[2][4] = {};
        if (k_ok) {
          const uint8_t* bp = kp + hf * (2u * QTYPE_Q4_1_BYTES);
#pragma unroll
          for (int b2 = 0; b2 < 2; b2++) {
            const uint8_t* p = bp + b2 * QTYPE_Q4_1_BYTES;
            kdm[b2] = *(const uint32_t*) p;
            kq[b2][0] = *(const uint32_t*) (p + 4u);
            kq[b2][1] = *(const uint32_t*) (p + 8u);
            kq[b2][2] = *(const uint32_t*) (p + 12u);
            kq[b2][3] = *(const uint32_t*) (p + 16u);
          }
        }
#pragma unroll
        for (int h_src = 0; h_src < 2; h_src++) {
#pragma unroll
          for (int b2 = 0; b2 < 2; b2++) {
            const uint32_t dm_o = osmos_other_half_u(kdm[b2]);
            const uint32_t dm = (hf == (uint32_t) h_src) ? kdm[b2] : dm_o;
            uint32_t qv[4];
#pragma unroll
            for (int w = 0; w < 4; w++) {
              const uint32_t qo = osmos_other_half_u(kq[b2][w]);
              qv[w] = (hf == (uint32_t) h_src) ? kq[b2][w] : qo;
            }
            attn_g16::u32x8 lo_w = {}, hi_w = {};
            if (k_ok) {
              const uint32_t d2 = osmos_f16_splat((uint16_t) (dm & 0xFFFFu));
              const uint32_t m2 = osmos_f16_splat((uint16_t) (dm >> 16));
#pragma unroll
              for (int w = 0; w < 4; w++) {
                uint32_t a0, a1, b0, b1;
                osmos_q4_1_dequant4_u32(qv[w] & 0x0F0F0F0Fu, d2, m2, a0, a1);
                osmos_q4_1_dequant4_u32((qv[w] >> 4) & 0x0F0F0F0Fu, d2, m2, b0, b1);
                lo_w[2 * w] = a0, lo_w[2 * w + 1] = a1;
                hi_w[2 * w] = b0, hi_w[2 * w + 1] = b1;
              }
            }
            const int blk = h_src * 2 + b2;
            s0 = osmos_mma(__builtin_bit_cast(osmos_fa, lo_w), qa[2 * blk], s0);
            s0 = osmos_mma(__builtin_bit_cast(osmos_fa, hi_w), qa[2 * blk + 1], s0);
          }
        }
      } else {
#pragma unroll
        for (int blk = 0; blk < 4; blk++) {
          attn_g16::u32x8 mine = {};
          if (k_ok) {
            const uint32_t g_mine = (uint32_t) blk * 2u + hf;
            const uint4* p = (const uint4*) (kp + g_mine * 32u);
            const uint4 v0 = p[0], v1 = p[1];
            mine[0] = v0.x, mine[1] = v0.y, mine[2] = v0.z, mine[3] = v0.w;
            mine[4] = v1.x, mine[5] = v1.y, mine[6] = v1.z, mine[7] = v1.w;
          }
          attn_g16::u32x8 oth;
#pragma unroll
          for (int w = 0; w < 8; w++) oth[w] = osmos_other_half_u(mine[w]);
          s0 = osmos_mma(__builtin_bit_cast(osmos_fa, hf ? oth : mine), qa[2 * blk], s0);
          s0 = osmos_mma(__builtin_bit_cast(osmos_fa, hf ? mine : oth), qa[2 * blk + 1], s0);
        }
      }
      const uint32_t lo_m = k_lo > kb ? k_lo - kb : 0u;
      const uint32_t hi_m = k_hi - kb < kStep ? k_hi - kb : kStep;
      pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
      rescale = any_rescale(alpha);
      if (!hf) {
        *(attn_g16::u32x8*) (pb_s + hrow * 8) = __builtin_bit_cast(attn_g16::u32x8, pb);
        alpha_s[hrow] = alpha.v;
        if (hrow == 0u) rescale_s = rescale ? 1u : 0u;
      }
#else
      const uint32_t pk0 = kb + vr0, pk1 = kb + vr1;
      const bool ok0 = pk0 >= k_lo && pk0 < k_hi;
      const bool ok1 = pk1 >= k_lo && pk1 < k_hi;
      const uint64_t r0 =
          ok0 ? (SWA ? phys_row(pk0, ring_slots, nullptr, 0u) * row : cur_off + (uint64_t) vr0 * row) : 0ull;
      const uint64_t r1 =
          ok1 ? (SWA ? phys_row(pk1, ring_slots, nullptr, 0u) * row : cur_off + (uint64_t) vr1 * row) : 0ull;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (FMT == Fmt::Q4_1) {
        const uint32_t boff = vb * QTYPE_Q4_1_BYTES;
        auto load_k_q41 = [&](bool ok_row, uint64_t roff, uint32_t vr) {
          uint4* dst = (uint4*) (ks + vr * kRowLds + vd0);
          if (!ok_row) {
            dst[0] = z4, dst[1] = z4, dst[2] = z4, dst[3] = z4;
            return;
          }
          const uint8_t* p = kc_h + roff + boff;
          const uint32_t dm = *(const uint32_t*) p;
          const uint32_t q0 = *(const uint32_t*) (p + 4u);
          const uint32_t q1 = *(const uint32_t*) (p + 8u);
          const uint32_t q2 = *(const uint32_t*) (p + 12u);
          const uint32_t q3 = *(const uint32_t*) (p + 16u);
          const uint32_t d2 = osmos_f16_splat((uint16_t) (dm & 0xFFFFu));
          const uint32_t m2 = osmos_f16_splat((uint16_t) (dm >> 16));
          uint32_t a0, a1, a2, a3;
          osmos_q4_1_dequant4_u32(q0 & 0x0F0F0F0Fu, d2, m2, a0, a1);
          osmos_q4_1_dequant4_u32(q1 & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[0] = make_uint4(a0, a1, a2, a3);
          osmos_q4_1_dequant4_u32(q2 & 0x0F0F0F0Fu, d2, m2, a0, a1);
          osmos_q4_1_dequant4_u32(q3 & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[1] = make_uint4(a0, a1, a2, a3);
          osmos_q4_1_dequant4_u32((q0 >> 4) & 0x0F0F0F0Fu, d2, m2, a0, a1);
          osmos_q4_1_dequant4_u32((q1 >> 4) & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[2] = make_uint4(a0, a1, a2, a3);
          osmos_q4_1_dequant4_u32((q2 >> 4) & 0x0F0F0F0Fu, d2, m2, a0, a1);
          osmos_q4_1_dequant4_u32((q3 >> 4) & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[3] = make_uint4(a0, a1, a2, a3);
        };
        load_k_q41(ok0, r0, vr0);
        load_k_q41(ok1, r1, vr1);
      } else {
        const uint32_t boff = vd0 * 2u;
        uint4* d0 = (uint4*) (ks + vr0 * kRowLds + vd0);
        uint4* d1 = (uint4*) (ks + vr1 * kRowLds + vd0);
        if (ok0) {
          const uint4* p = (const uint4*) (kc_h + r0 + boff);
          d0[0] = p[0], d0[1] = p[1], d0[2] = p[2], d0[3] = p[3];
        } else {
          d0[0] = z4, d0[1] = z4, d0[2] = z4, d0[3] = z4;
        }
        if (ok1) {
          const uint4* p = (const uint4*) (kc_h + r1 + boff);
          d1[0] = p[0], d1[1] = p[1], d1[2] = p[2], d1[3] = p[3];
        } else {
          d1[0] = z4, d1[1] = z4, d1[2] = z4, d1[3] = z4;
        }
      }
      __syncwarp();
      f8 s0 = {};
#pragma unroll
      for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a_lds(ks + g * kTile, kRowLds), qa[g], s0);
      const uint32_t lo_m = k_lo > kb ? k_lo - kb : 0u;
      const uint32_t hi_m = k_hi - kb < kStep ? k_hi - kb : kStep;
      pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
      rescale = any_rescale(alpha);
      pb_s[lane][0] = pb.r[0], pb_s[lane][1] = pb.r[1], pb_s[lane][2] = pb.r[2], pb_s[lane][3] = pb.r[3];
      const uint32_t g = lane >> 2, q = lane & 3u;
      if (g == 0u) {
        alpha_s[2u * q] = alpha.v[0];
        alpha_s[2u * q + 1u] = alpha.v[1];
        alpha_s[8u + 2u * q] = alpha.v[2];
        alpha_s[8u + 2u * q + 1u] = alpha.v[3];
        if (q == 0u) rescale_s = rescale ? 1u : 0u;
      }
#endif
    } else {
      uint32_t* vtu32 = (uint32_t*) vt;
      if constexpr (FMT == Fmt::Q4_1) {
        const uint32_t d0 = osmos_f16_splat((uint16_t) (pvm0 & 0xFFFFu));
        const uint32_t m0 = osmos_f16_splat((uint16_t) (pvm0 >> 16));
        const uint32_t d1 = osmos_f16_splat((uint16_t) (pvm1 & 0xFFFFu));
        const uint32_t m1 = osmos_f16_splat((uint16_t) (pvm1 >> 16));
#pragma unroll
        for (int w = 0; w < 4; w += 2) {
          uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
          osmos_q4_1_dequant4_u32(pvq0[w] & 0x0F0F0F0Fu, d0, m0, a0, a1);
          osmos_q4_1_dequant4_u32(pvq0[w + 1] & 0x0F0F0F0Fu, d0, m0, a2, a3);
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, vd0 + (uint32_t) w * 4u, vr_pair, vr_odd, vb);
          osmos_q4_1_dequant4_u32(pvq1[w] & 0x0F0F0F0Fu, d1, m1, b0, b1);
          osmos_q4_1_dequant4_u32(pvq1[w + 1] & 0x0F0F0F0Fu, d1, m1, b2, b3);
          store_vt8_conflict_free_vb(vtu32, b0, b1, b2, b3, vd0 + (uint32_t) w * 4u, vr_pair + 4u, vr_odd, vb);
        }
#pragma unroll
        for (int w = 0; w < 4; w += 2) {
          uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
          osmos_q4_1_dequant4_u32((pvq0[w] >> 4) & 0x0F0F0F0Fu, d0, m0, a0, a1);
          osmos_q4_1_dequant4_u32((pvq0[w + 1] >> 4) & 0x0F0F0F0Fu, d0, m0, a2, a3);
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, vd0 + 16u + (uint32_t) w * 4u, vr_pair, vr_odd, vb);
          osmos_q4_1_dequant4_u32((pvq1[w] >> 4) & 0x0F0F0F0Fu, d1, m1, b0, b1);
          osmos_q4_1_dequant4_u32((pvq1[w + 1] >> 4) & 0x0F0F0F0Fu, d1, m1, b2, b3);
          store_vt8_conflict_free_vb(vtu32, b0, b1, b2, b3, vd0 + 16u + (uint32_t) w * 4u, vr_pair + 4u, vr_odd, vb);
        }
      } else {
#pragma unroll
        for (int w = 0; w < 4; w++) {
          store_vt8_conflict_free_vb(vtu32, pvf0[w].x, pvf0[w].y, pvf0[w].z, pvf0[w].w, vd0 + (uint32_t) w * 8u,
                                     vr_pair, vr_odd, vb);
          store_vt8_conflict_free_vb(vtu32, pvf1[w].x, pvf1[w].y, pvf1[w].z, pvf1[w].w, vd0 + (uint32_t) w * 8u,
                                     vr_pair + 4u, vr_odd, vb);
        }
      }
      if (kb_next < k_hi) fetch_v(kb_next, next_off);
    }
    __syncthreads();
    if (wave == 1u) {
#if !defined(__CUDACC__)
      pb = __builtin_bit_cast(osmos_fb, *(const attn_g16::u32x8*) (pb_s + hrow * 8));
      alpha.v = alpha_s[hrow];
#else
      pb.r[0] = pb_s[lane][0], pb.r[1] = pb_s[lane][1], pb.r[2] = pb_s[lane][2], pb.r[3] = pb_s[lane][3];
      const uint32_t q = lane & 3u;
      alpha.v[0] = alpha_s[2u * q];
      alpha.v[1] = alpha_s[2u * q + 1u];
      alpha.v[2] = alpha_s[8u + 2u * q];
      alpha.v[3] = alpha_s[8u + 2u * q + 1u];
#endif
      rescale = rescale_s != 0u;
    }
    const uint32_t c0 = wave * 4u;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      f8 x = o[c];
      if (rescale) x = scale_acc(x, alpha);
      o[c] = osmos_mma(osmos_load_a_lds(vt + (c0 + c) * kTile * kKeyLds, kKeyLds), pb, x);
    }
    cur_off = next_off;
    __syncthreads();
  }

  if (it.nc == 1u) {
    const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
#if !defined(__CUDACC__)
    if (wave == 0u && !hf) alpha_s[hrow] = sm.l;
    __syncthreads();
    const float lv = alpha_s[hrow];
    const uint32_t oh = kvh * kTile + hrow;
    const float g_head = gate_span != 1u ? sigmoid(it.gate[oh]) : 0.0f;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const uint32_t dbase = (wave * 4u + (uint32_t) c) * kTile + hf;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t dim = dbase + (uint32_t) j * 2u;
        const uint32_t hi = oh * kHead + dim;
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        const float out_v = val * (gate_span == 1u ? sigmoid(it.gate[hi]) : g_head);
        if (it.out) it.out[hi] = out_v;
        if (it.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#else
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
    if (wave == 0u && g == 0u) {
#pragma unroll
      for (int e = 0; e < 4; e++) alpha_s[hs[e]] = sm.l[e];
    }
    __syncthreads();
    float lv[4], gh[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      lv[e] = alpha_s[hs[e]];
      gh[e] = gate_span != 1u ? sigmoid(it.gate[kvh * kTile + hs[e]]) : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = attn_g16::head_slot(j);
        const uint32_t oh = kvh * kTile + hs[e];
        const uint32_t dim = (wave * 4u + (uint32_t) c) * kTile + (uint32_t) osmos_acc_row(j);
        const uint32_t hi = oh * kHead + dim;
        const float val = lv[e] > 0.0f ? o[c][j] / lv[e] : 0.0f;
        const float out_v = val * (gate_span == 1u ? sigmoid(it.gate[hi]) : gh[e]);
        if (it.out) it.out[hi] = out_v;
        if (it.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#endif
    return;
  }
  const uint32_t cb = (uint32_t) osmos_readfirstlane((int) it.chunk_base);
  const uint32_t nch = (uint32_t) osmos_readfirstlane((int) it.nc);
  const uint64_t cslot = (uint64_t) cb * kv_heads + (uint64_t) kvh * nch + (chunk - it.c_first);
#if !defined(__CUDACC__)
  if (wave == 0u && !hf) ((float2*) ml)[cslot * kTile + hrow] = make_float2(sm.m, sm.l);
  float* base = po + cslot * (kHead * kTile) + wave * 4u * kTile * kTile;
  const uint32_t voff = hf * kTile + hrow;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float* bc = base + c * kTile * kTile;
#pragma unroll
    for (int j = 0; j < 8; j++) bc[voff + j * (2 * kTile)] = o[c][j];
  }
#else
  const uint32_t g = lane >> 2, q = lane & 3u;
  const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
  if (wave == 0u && g == 0u) {
    float2* mlp = (float2*) ml + cslot * kTile;
#pragma unroll
    for (int e = 0; e < 4; e++) mlp[hs[e]] = make_float2(sm.m[e], sm.l[e]);
  }
  float* base = po + cslot * (kHead * kTile);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const uint32_t d0 = (wave * 4u + (uint32_t) c) * kTile + g;
    const uint32_t d1 = d0 + 8u;
    base[d0 * kTile + hs[0]] = o[c][0], base[d1 * kTile + hs[0]] = o[c][2];
    base[d0 * kTile + hs[1]] = o[c][1], base[d1 * kTile + hs[1]] = o[c][3];
    base[d0 * kTile + hs[2]] = o[c][4], base[d1 * kTile + hs[2]] = o[c][6];
    base[d0 * kTile + hs[3]] = o[c][5], base[d1 * kTile + hs[3]] = o[c][7];
  }
#endif
}

template <uint32_t N, Fmt FMT, bool SWA>
__global__ __launch_bounds__(64) void fa_mg16_one_kernel(MgOneBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                         uint32_t window, uint32_t ring_slots, uint32_t page_shift,
                                                         uint32_t gate_span, float scale, float* ml, float* po) {
  fa_mg16_one_body<FMT, SWA>(b.t[blockIdx.z], heads, kv_heads, window, ring_slots, page_shift, gate_span, scale, ml,
                             po);
}

template <Fmt FMT, bool SWA>
__global__ __launch_bounds__(64) void fa_mg16_one_ctrl_kernel(AttnMg16Ctrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                              uint32_t window, uint32_t ring_slots, uint32_t page_shift,
                                                              uint32_t gate_span, float scale, float* ml, float* po) {
  const uint32_t r = blockIdx.z;
  const uint32_t off = ctrl.off[r];
  const uint32_t pos = (uint32_t) ctrl.pos0[r];
  const uint32_t lo = (SWA && pos + 1u > window) ? (pos + 1u - window) : 0u;
  const uint32_t c0 = chunk_of_pos(lo, SWA), c1 = chunk_of_pos(pos, SWA), nc = c1 - c0 + 1u;
  const uint64_t qs = (uint64_t) heads * kHead;
  MgOne it{};
  it.q = ctrl.q + (uint64_t) off * qs;
  it.kc = SWA ? (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_kc;
  it.vc = SWA ? (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_vc;
  it.pages = SWA ? nullptr : ctrl.pages[r];
  it.gate = ctrl.gate + (uint64_t) off * (qs / gate_span);
  it.out = ctrl.out ? ctrl.out + (uint64_t) off * qs : nullptr;
  it.x16 = ctrl.x16, it.overflow = ctrl.overflow;
  it.pos = pos, it.c_first = c0, it.n_ch = nc, it.chunk_base = off * ctrl.max_ch, it.nc = nc, it.x16_row = off;
  fa_mg16_one_body<FMT, SWA>(it, heads, kv_heads, window, ring_slots, page_shift, gate_span, scale, ml, po);
}

// Unified double-buffered NW-wave (NW = 8 for nt <= 8, NW = 16 for nt = 9..16) workgroup kernel:
// 1 __syncthreads() per 16 keys (ks[2], vt[2] double-buffered: 20.5 KB LDS), DRAM prefetch overlapped with WMMA compute,
// coalesced 4-lanes/key Q4_1 K/V loader, page-hoisted global offsets, and separate unmasked all-whole fast loop.
struct MgTask {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t nt, pos0, c_first, n_ch, x16_row, pad;
  uint32_t chunk_base[kGrpMax];
};

template <uint32_t N>
struct MgTaskBatch {
  MgTask g[N];
};

template <uint32_t NW, Fmt FMT, bool SWA>
__device__ __attribute__((always_inline)) inline void fa_mg16_grp_body(
    const MgTask& gr, uint32_t my_chunk_base, uint32_t heads, uint32_t kv_heads, uint32_t window, uint32_t ring_slots,
    uint32_t page_shift, uint32_t gate_span, float scale, float* ml, float* po) {
  if (blockIdx.y >= gr.n_ch) return;
  const uint32_t chunk = gr.c_first + blockIdx.y, kvh = blockIdx.x;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t tid = threadIdx.x;

  const uint32_t k0 = chunk_start(chunk, SWA), clen = chunk_len(chunk, SWA), k_end = k0 + clen;
  const uint32_t lo0 = (SWA && gr.pos0 + 1u > window) ? (gr.pos0 + 1u - window) : 0u;
  const uint32_t p_last = gr.pos0 + gr.nt - 1u;
  const uint32_t lo_last = (SWA && p_last + 1u > window) ? (p_last + 1u - window) : 0u;
  const uint32_t k_lo_blk = lo0 > k0 ? lo0 : k0;
  const uint32_t k_hi_blk = (p_last + 1u) < k_end ? (p_last + 1u) : k_end;
  if (k_lo_blk >= k_hi_blk) return;
  const uint32_t kb_start = k0 + ((k_lo_blk - k0) & ~(kStep - 1u));
  const bool all_whole = (lo_last <= k0) && (gr.pos0 + 1u >= k_end);

  const uint64_t row = row_bytes_of(kv_heads, FMT);
  const uint64_t kvh_off = kvh_off_of(kvh, FMT);
  const uint8_t *kc_h = gr.kc + kvh_off, *vc_h = gr.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  __shared__ __attribute__((aligned(32))) _Float16 ks[2][kTile * kRowLds], vt[2][kHead * kKeyLds];
  osmos_fb qa[kCols];
  const uint32_t p = gr.pos0 + wave;
  const uint32_t lo = (SWA && p + 1u > window) ? (p + 1u - window) : 0u;
  const uint32_t c0 = chunk_of_pos(lo, SWA), c1 = chunk_of_pos(p, SWA), nc = c1 - c0 + 1u;
  const bool active = (wave < gr.nt) && (chunk >= c0) && (chunk <= c1);
  const uint32_t t_lo = lo > k0 ? lo : k0;
  const uint32_t t_hi = (p + 1u) < k_end ? (p + 1u) : k_end;
  if (active) load_q16(gr.q + (uint64_t) wave * heads * kHead, kvh, hrow, qa);

  const uint32_t page_mask = gr.pages ? ((1u << page_shift) - 1u) : 0u;
  const uint64_t step_bytes = (uint64_t) kStep * row;
  auto global_off = [&](uint32_t kb) -> uint64_t { return phys_row(kb, 0u, gr.pages, page_shift) * row; };

  SoftmaxState sm{};
  f8 o[kCols] = {};
  uint64_t cur_off = SWA ? 0ull : global_off(kb_start);

  if constexpr (FMT == Fmt::Q4_1) {
    constexpr uint32_t kHalfW = NW / 2u;
    const bool is_k = (wave < kHalfW);
    const uint32_t w = is_k ? wave : (wave - kHalfW);
    const uint32_t vb = lane & 3u;
    const uint32_t r_idx = (w & 1u) * 8u + (lane >> 2);
    const uint32_t r_pair = r_idx >> 1;
    const bool r_odd = (r_idx & 1u) != 0u;
    const uint32_t sub = w >> 1;
    const uint32_t q_off = 4u + (sub & 1u) * 8u;
    const uint32_t boff = vb * QTYPE_Q4_1_BYTES;
    const uint8_t* src_h = is_k ? kc_h : vc_h;
    const uint64_t r_row_off = (uint64_t) r_idx * row + boff;

    struct RawQ41 { uint32_t dm, q0, q1; };
    auto fetch_q41 = [&](uint32_t kb, uint64_t g_off, bool whole) -> RawQ41 {
      const uint32_t pk = kb + r_idx;
      if (whole || (pk >= k_lo_blk && pk < k_hi_blk)) {
        const uint8_t* ptr = src_h + (SWA ? phys_row(pk, ring_slots, nullptr, 0u) * row + boff : g_off + r_row_off);
        return {*(const uint32_t*) ptr, *(const uint32_t*) (ptr + q_off), *(const uint32_t*) (ptr + q_off + 4u)};
      }
      return {0u, 0u, 0u};
    };
    auto store_q41 = [&](const RawQ41& raw, uint32_t buf) {
      const uint32_t d2 = osmos_f16_splat((uint16_t) (raw.dm & 0xFFFFu));
      const uint32_t m2 = osmos_f16_splat((uint16_t) (raw.dm >> 16));
      uint32_t* vtu32 = (uint32_t*) vt[buf];
      if constexpr (NW == 8u) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        osmos_q4_1_dequant4_u32(raw.q0 & 0x0F0F0F0Fu, d2, m2, a0, a1);
        osmos_q4_1_dequant4_u32(raw.q1 & 0x0F0F0F0Fu, d2, m2, a2, a3);
        osmos_q4_1_dequant4_u32((raw.q0 >> 4) & 0x0F0F0F0Fu, d2, m2, b0, b1);
        osmos_q4_1_dequant4_u32((raw.q1 >> 4) & 0x0F0F0F0Fu, d2, m2, b2, b3);
        const uint32_t d_lo = vb * 32u + sub * 8u;
        const uint32_t d_hi = d_lo + 16u;
        if (is_k) {
          *(uint4*) (ks[buf] + r_idx * kRowLds + d_lo) = make_uint4(a0, a1, a2, a3);
          *(uint4*) (ks[buf] + r_idx * kRowLds + d_hi) = make_uint4(b0, b1, b2, b3);
        } else {
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, d_lo, r_pair, r_odd, vb);
          store_vt8_conflict_free_vb(vtu32, b0, b1, b2, b3, d_hi, r_pair, r_odd, vb);
        }
      } else {
        const uint32_t n0 = (sub >= 2u ? (raw.q0 >> 4) : raw.q0) & 0x0F0F0F0Fu;
        const uint32_t n1 = (sub >= 2u ? (raw.q1 >> 4) : raw.q1) & 0x0F0F0F0Fu;
        uint32_t a0, a1, a2, a3;
        osmos_q4_1_dequant4_u32(n0, d2, m2, a0, a1);
        osmos_q4_1_dequant4_u32(n1, d2, m2, a2, a3);
        const uint32_t d_off = vb * 32u + sub * 8u;
        if (is_k)
          *(uint4*) (ks[buf] + r_idx * kRowLds + d_off) = make_uint4(a0, a1, a2, a3);
        else
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, d_off, r_pair, r_odd, vb);
      }
    };

    if (all_whole) {
      RawQ41 raw = fetch_q41(k0, cur_off, true);
      store_q41(raw, 0u);
      __syncthreads();
      uint32_t buf = 0u;
      for (uint32_t kb = k0; kb < k_end; kb += kStep) {
        const uint32_t kb_next = kb + kStep;
        const uint64_t next_off =
            SWA ? 0ull
                : (kb_next < k_end ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                 : cur_off + step_bytes)
                                   : 0ull);
        if (kb_next < k_end) raw = fetch_q41(kb_next, next_off, true);
        if (wave < gr.nt) {
          f8 s0 = {};
#pragma unroll
          for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
          Alpha alpha;
          const osmos_fb pb = softmax_pack16(s0, 0u, kStep, hf, scale, sm, alpha);
          pv_accum16(vt[buf], pb, alpha, o);
        }
        if (kb_next < k_end) {
          store_q41(raw, buf ^ 1u);
          __syncthreads();
        }
        buf ^= 1u;
        cur_off = next_off;
      }
    } else {
      RawQ41 raw = fetch_q41(kb_start, cur_off, false);
      store_q41(raw, 0u);
      __syncthreads();
      uint32_t buf = 0u;
      for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
        const uint32_t kb_next = kb + kStep;
        const uint64_t next_off =
            SWA ? 0ull
                : (kb_next < k_hi_blk ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                    : cur_off + step_bytes)
                                      : 0ull);
        if (kb_next < k_hi_blk) raw = fetch_q41(kb_next, next_off, false);
        if (active) {
          const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
          const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
          if (hi_m > lo_m) {
            f8 s0 = {};
#pragma unroll
            for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
            Alpha alpha;
            const osmos_fb pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
            pv_accum16_masked(vt[buf], pb, alpha, lo_m, hi_m, o);
          }
        }
        if (kb_next < k_hi_blk) {
          store_q41(raw, buf ^ 1u);
          __syncthreads();
        }
        buf ^= 1u;
        cur_off = next_off;
      }
    }
  } else {
    // Fmt::F16 double-buffered loader
    const uint32_t kr = tid >> 4, kd = (tid & 15u) * 8u;
    const uint32_t lt = (NW == 16u) ? (tid - 256u) : tid;
    const uint32_t vr = lt & 15u, vd = (lt >> 4) * 8u;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const uint64_t k_row_off = (uint64_t) kr * row + kd * 2u;
    const uint64_t v_row_off = (uint64_t) vr * row + vd * 2u;

    if constexpr (NW == 16u) {
      const bool is_k = (wave < 8u);
      auto fetch_half = [&](uint32_t kb, uint64_t g_off, bool whole) -> uint4 {
        if (is_k) {
          const uint32_t pk = kb + kr;
          if (whole || (pk >= k_lo_blk && pk < k_hi_blk))
            return *(const uint4*) (kc_h + (SWA ? phys_row(pk, ring_slots, nullptr, 0u) * row + kd * 2u : g_off + k_row_off));
        } else {
          const uint32_t pv = kb + vr;
          if (whole || (pv >= k_lo_blk && pv < k_hi_blk))
            return *(const uint4*) (vc_h + (SWA ? phys_row(pv, ring_slots, nullptr, 0u) * row + vd * 2u : g_off + v_row_off));
        }
        return zero4;
      };
      auto store_half = [&](uint4 kv_w, uint32_t buf) {
        if (is_k)
          *(uint4*) (ks[buf] + kr * kRowLds + kd) = kv_w;
        else
          store_vt8_conflict_free((uint32_t*) vt[buf], kv_w, vd, vr, hf);
      };
      if (all_whole) {
        uint4 kv_w = fetch_half(k0, cur_off, true);
        store_half(kv_w, 0u);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = k0; kb < k_end; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_end ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                   : cur_off + step_bytes)
                                     : 0ull);
          if (kb_next < k_end) kv_w = fetch_half(kb_next, next_off, true);
          if (wave < gr.nt) {
            f8 s0 = {};
#pragma unroll
            for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
            Alpha alpha;
            const osmos_fb pb = softmax_pack16(s0, 0u, kStep, hf, scale, sm, alpha);
            pv_accum16(vt[buf], pb, alpha, o);
          }
          if (kb_next < k_end) {
            store_half(kv_w, buf ^ 1u);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      } else {
        uint4 kv_w = fetch_half(kb_start, cur_off, false);
        store_half(kv_w, 0u);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_hi_blk ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                      : cur_off + step_bytes)
                                        : 0ull);
          if (kb_next < k_hi_blk) kv_w = fetch_half(kb_next, next_off, false);
          if (active) {
            const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
            const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
            if (hi_m > lo_m) {
              f8 s0 = {};
#pragma unroll
              for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
              Alpha alpha;
              const osmos_fb pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
              pv_accum16_masked(vt[buf], pb, alpha, lo_m, hi_m, o);
            }
          }
          if (kb_next < k_hi_blk) {
            store_half(kv_w, buf ^ 1u);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      }
    } else {
      auto fetch_kv = [&](uint32_t kb, uint64_t g_off, bool whole, uint4& kw, uint4& vw) {
        kw = zero4;
        vw = zero4;
        const uint32_t pk = kb + kr;
        if (whole || (pk >= k_lo_blk && pk < k_hi_blk))
          kw = *(const uint4*) (kc_h + (SWA ? phys_row(pk, ring_slots, nullptr, 0u) * row + kd * 2u : g_off + k_row_off));
        const uint32_t pv = kb + vr;
        if (whole || (pv >= k_lo_blk && pv < k_hi_blk))
          vw = *(const uint4*) (vc_h + (SWA ? phys_row(pv, ring_slots, nullptr, 0u) * row + vd * 2u : g_off + v_row_off));
      };
      if (all_whole) {
        uint4 kw, vw;
        fetch_kv(k0, cur_off, true, kw, vw);
        *(uint4*) (ks[0] + kr * kRowLds + kd) = kw;
        store_vt8_conflict_free((uint32_t*) vt[0], vw, vd, vr, hf);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = k0; kb < k_end; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_end ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                   : cur_off + step_bytes)
                                     : 0ull);
          if (kb_next < k_end) fetch_kv(kb_next, next_off, true, kw, vw);
          if (wave < gr.nt) {
            f8 s0 = {};
#pragma unroll
            for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
            Alpha alpha;
            const osmos_fb pb = softmax_pack16(s0, 0u, kStep, hf, scale, sm, alpha);
            pv_accum16(vt[buf], pb, alpha, o);
          }
          if (kb_next < k_end) {
            *(uint4*) (ks[buf ^ 1u] + kr * kRowLds + kd) = kw;
            store_vt8_conflict_free((uint32_t*) vt[buf ^ 1u], vw, vd, vr, hf);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      } else {
        uint4 kw, vw;
        fetch_kv(kb_start, cur_off, false, kw, vw);
        *(uint4*) (ks[0] + kr * kRowLds + kd) = kw;
        store_vt8_conflict_free((uint32_t*) vt[0], vw, vd, vr, hf);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_hi_blk ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                      : cur_off + step_bytes)
                                        : 0ull);
          if (kb_next < k_hi_blk) fetch_kv(kb_next, next_off, false, kw, vw);
          if (active) {
            const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
            const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
            if (hi_m > lo_m) {
              f8 s0 = {};
#pragma unroll
              for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
              Alpha alpha;
              const osmos_fb pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
              pv_accum16_masked(vt[buf], pb, alpha, lo_m, hi_m, o);
            }
          }
          if (kb_next < k_hi_blk) {
            *(uint4*) (ks[buf ^ 1u] + kr * kRowLds + kd) = kw;
            store_vt8_conflict_free((uint32_t*) vt[buf ^ 1u], vw, vd, vr, hf);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      }
    }
  }
  if (!active) return;

  if (nc == 1u) {
    const uint64_t os_tok = (uint64_t) heads * kHead;
    const float* g_tok = gr.gate + (uint64_t) wave * (os_tok / gate_span);
    float* o_tok = gr.out ? gr.out + (uint64_t) wave * os_tok : nullptr;
    const Q4xX16 side = {gr.x16, gr.overflow, heads * kHead, gr.x16_row + wave};
#if !defined(__CUDACC__)
    const float lo_l = osmos_other_half(sm.l);
    const float lv = hf ? lo_l : sm.l;
    const uint32_t oh = kvh * kTile + hrow;
    const float g_head = gate_span != 1u ? sigmoid(g_tok[oh]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
      const uint32_t dbase = (uint32_t) c * kTile + hf;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t dim = dbase + (uint32_t) j * 2u;
        const uint32_t hi = oh * kHead + dim;
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        const float out_v = val * (gate_span == 1u ? sigmoid(g_tok[hi]) : g_head);
        if (o_tok) o_tok[hi] = out_v;
        if (gr.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#else
    const uint32_t q = lane & 3u;
    const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
    float gh[4];
#pragma unroll
    for (int e = 0; e < 4; e++) gh[e] = gate_span != 1u ? sigmoid(g_tok[kvh * kTile + hs[e]]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = attn_g16::head_slot(j);
        const uint32_t oh = kvh * kTile + hs[e];
        const uint32_t dim = (uint32_t) c * kTile + (uint32_t) osmos_acc_row(j);
        const uint32_t hi = oh * kHead + dim;
        const float lv = sm.l[e];
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        const float out_v = val * (gate_span == 1u ? sigmoid(g_tok[hi]) : gh[e]);
        if (o_tok) o_tok[hi] = out_v;
        if (gr.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#endif
    return;
  }
  store_partial16(ml, po, kv_heads, kvh, hrow, hf, my_chunk_base, nc, chunk - c0, sm, o);
}

template <uint32_t NW, uint32_t N, Fmt FMT, bool SWA>
__global__ __launch_bounds__(NW * 32) void fa_mg16_kernel(MgTaskBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                          uint32_t window, uint32_t ring_slots, uint32_t page_shift,
                                                          uint32_t gate_span, float scale, float* ml, float* po) {
  const MgTask& gr = b.g[blockIdx.z];
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  fa_mg16_grp_body<NW, FMT, SWA>(gr, wave < kGrpMax ? gr.chunk_base[wave] : 0u, heads, kv_heads, window, ring_slots,
                                 page_shift, gate_span, scale, ml, po);
}

template <uint32_t NW, Fmt FMT, bool SWA, bool SPLIT2 = false>
__global__ __launch_bounds__(NW * 32) void fa_mg16_grp_ctrl_kernel(AttnMg16Ctrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                                   uint32_t window, uint32_t ring_slots,
                                                                   uint32_t page_shift, uint32_t gate_span, float scale,
                                                                   float* ml, float* po) {
  const uint32_t r = SPLIT2 ? (blockIdx.z >> 1) : blockIdx.z;
  const uint32_t t_sub = SPLIT2 ? ((blockIdx.z & 1u) * NW) : 0u;
  const uint32_t len_r = ctrl.len[r];
  const uint32_t nt = SPLIT2 ? (len_r > t_sub ? (len_r - t_sub < NW ? (len_r - t_sub) : NW) : 0u) : len_r;
  const uint32_t off = ctrl.off[r] + t_sub;
  const uint32_t pos0 = (uint32_t) ctrl.pos0[r] + t_sub;
  const uint32_t lo0 = (SWA && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
  const uint32_t grp_c0 = chunk_of_pos(lo0, SWA);
  const uint32_t span_ch = nt ? (chunk_of_pos(pos0 + nt - 1u, SWA) - grp_c0 + 1u) : 0u;
  if (blockIdx.y >= span_ch) return;
  const uint64_t qs = (uint64_t) heads * kHead;
  MgTask gr{};
  gr.q = ctrl.q + (uint64_t) off * qs;
  gr.kc = SWA ? (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_kc;
  gr.vc = SWA ? (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_vc;
  gr.pages = SWA ? nullptr : ctrl.pages[r];
  gr.gate = ctrl.gate + (uint64_t) off * (qs / gate_span);
  gr.out = ctrl.out ? ctrl.out + (uint64_t) off * qs : nullptr;
  gr.x16 = ctrl.x16, gr.overflow = ctrl.overflow;
  gr.nt = nt, gr.pos0 = pos0, gr.c_first = grp_c0, gr.n_ch = span_ch, gr.x16_row = off;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  fa_mg16_grp_body<NW, FMT, SWA>(gr, (off + wave) * ctrl.max_ch, heads, kv_heads, window, ring_slots, page_shift,
                                 gate_span, scale, ml, po);
}

struct MgMergeItem {
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t chunk_base, nc, x16_row, pad;
};
template <uint32_t N>
struct MgMergeBatch {
  MgMergeItem t[N];
};

template <uint32_t N>
__global__ __launch_bounds__(32) void fa_mg16_merge_kernel(MgMergeBatch<N> b, const float* ml, const float* po,
                                                           uint32_t heads, uint32_t kv_heads, uint32_t gate_span) {
  const uint32_t kvh = blockIdx.x >> 7, dim = blockIdx.x & 127u, ti = blockIdx.y;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, hrow = lane & 15u;
  const MgMergeItem& it = b.t[ti];
  const float val = merge_wave16(ml, po, kv_heads, kvh, dim, it.chunk_base, it.nc, hrow, hf);
  if (!hf) {
    const uint32_t oh = kvh * kTile + hrow;
    const uint32_t hi = oh * kHead + dim;
    const float out_v = val * sigmoid(it.gate[gate_span == 1u ? hi : oh]);
    if (it.out) it.out[hi] = out_v;
    if (it.x16) {
      const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
      x16_side_rc(side, 0u, hi, out_v);
    }
  }
}

template <bool SWA>
__global__ __launch_bounds__(32) void fa_mg16_merge_ctrl_kernel(AttnMg16Ctrl ctrl, const float* ml, const float* po,
                                                                uint32_t heads, uint32_t kv_heads, uint32_t window,
                                                                uint32_t gate_span) {
  const uint32_t kvh = blockIdx.x >> 7, dim = blockIdx.x & 127u, ti = blockIdx.y;
  const uint32_t r = ctrl.run_of[ti];
  const uint32_t pos = (uint32_t) ctrl.pos0[r] + (ti - ctrl.off[r]);
  const uint32_t lo = (SWA && pos + 1u > window) ? (pos + 1u - window) : 0u;
  const uint32_t nc = chunk_of_pos(pos, SWA) - chunk_of_pos(lo, SWA) + 1u;
  if (nc <= 1u) return;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, hrow = lane & 15u;
  const float val = merge_wave16(ml, po, kv_heads, kvh, dim, ti * ctrl.max_ch, nc, hrow, hf);
  if (!hf) {
    const uint64_t qs = (uint64_t) heads * kHead;
    const float* gate = ctrl.gate + (uint64_t) ti * (qs / gate_span);
    float* out = ctrl.out ? ctrl.out + (uint64_t) ti * qs : nullptr;
    const uint32_t oh = kvh * kTile + hrow;
    const uint32_t hi = oh * kHead + dim;
    const float out_v = val * sigmoid(gate[gate_span == 1u ? hi : oh]);
    if (out) out[hi] = out_v;
    if (ctrl.x16) {
      const Q4xX16 side = {ctrl.x16, ctrl.overflow, heads * kHead, ti};
      x16_side_rc(side, 0u, hi, out_v);
    }
  }
}

template <uint32_t N, Fmt FMT, bool SWA>
inline bool launch_ones_t(const MgOne* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                          uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale,
                          float* ml, float* po, hipStream_t stream) {
  MgOneBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_mg16_one_kernel<N, FMT, SWA><<<dim3(kv_heads, max_ch, n), 64u, 0, stream>>>(
      b, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  return ok();
}

template <Fmt FMT, bool SWA>
inline bool launch_ones_fmt(const MgOne* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                            uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale,
                            float* ml, float* po, hipStream_t stream) {
  return n <= 8 ? launch_ones_t<8, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                             scale, ml, po, stream)
                : launch_ones_t<kOneBatch, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                     gate_span, scale, ml, po, stream);
}

inline bool launch_ones(Fmt fmt, bool swa, const MgOne* items, uint32_t n, uint32_t max_ch, uint32_t heads,
                        uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span,
                        float scale, float* ml, float* po, hipStream_t stream) {
  if (swa) {
    if (fmt == Fmt::F16)
      return launch_ones_fmt<Fmt::F16, true>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                             scale, ml, po, stream);
    return launch_ones_fmt<Fmt::Q4_1, true>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                            scale, ml, po, stream);
  }
  if (fmt == Fmt::F16)
    return launch_ones_fmt<Fmt::F16, false>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                            scale, ml, po, stream);
  return launch_ones_fmt<Fmt::Q4_1, false>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                           scale, ml, po, stream);
}

template <uint32_t NW, uint32_t N, Fmt FMT, bool SWA>
inline bool launch_tasks_t(const MgTask* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                           uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale,
                           float* ml, float* po, hipStream_t stream) {
  MgTaskBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.g[i] = items[i];
  fa_mg16_kernel<NW, N, FMT, SWA><<<dim3(kv_heads, max_ch, n), NW * 32u, 0, stream>>>(
      b, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  return ok();
}

template <Fmt FMT, bool SWA>
inline bool launch_tasks_fmt(const MgTask* items, uint32_t n, uint32_t max_ch, uint32_t max_nt, uint32_t heads,
                             uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span,
                             float scale, float* ml, float* po, hipStream_t stream) {
#if !defined(__CUDACC__)
  if (max_nt > 8u) {
    return n <= 8 ? launch_tasks_t<16u, 8, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                     gate_span, scale, ml, po, stream)
                  : launch_tasks_t<16u, kGrpBatch, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                             gate_span, scale, ml, po, stream);
  }
#else
  (void) max_nt;
#endif
  return n <= 8 ? launch_tasks_t<8u, 8, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                                  scale, ml, po, stream)
                : launch_tasks_t<8u, kGrpBatch, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                          gate_span, scale, ml, po, stream);
}

inline bool launch_tasks(Fmt fmt, bool swa, const MgTask* items, uint32_t n, uint32_t max_ch, uint32_t max_nt,
                         uint32_t heads, uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t psh,
                         uint32_t gate_span, float scale, float* ml, float* po, hipStream_t stream) {
  if (swa) {
    if (fmt == Fmt::F16)
      return launch_tasks_fmt<Fmt::F16, true>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                              gate_span, scale, ml, po, stream);
    return launch_tasks_fmt<Fmt::Q4_1, true>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                             gate_span, scale, ml, po, stream);
  }
  if (fmt == Fmt::F16)
    return launch_tasks_fmt<Fmt::F16, false>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                             gate_span, scale, ml, po, stream);
  return launch_tasks_fmt<Fmt::Q4_1, false>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                            gate_span, scale, ml, po, stream);
}

template <uint32_t N>
inline bool launch_merges(const MgMergeItem* items, uint32_t n, const float* ml, const float* po, uint32_t heads,
                          uint32_t kv_heads, uint32_t gate_span, hipStream_t stream) {
  MgMergeBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_mg16_merge_kernel<N><<<dim3(kv_heads * kHead, n), 32, 0, stream>>>(b, ml, po, heads, kv_heads, gate_span);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_avail, hipStream_t stream) {
  if (!scratch || d.dk != kHead || d.dv != kHead || !d.kv_heads || d.heads % d.kv_heads ||
      d.heads / d.kv_heads != kTile || d.gate == ATTN_GATE_NONE ||
      (d.k_rows != ATTN_ROWS_F16 && d.k_rows != ATTN_ROWS_Q4_1))
    return false;
  const Fmt fmt = d.k_rows == ATTN_ROWS_F16 ? Fmt::F16 : Fmt::Q4_1;
  const bool swa = d.window != 0;
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t psh = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t qs = (uint64_t) d.heads * kHead, os = qs, gs = qs / span;
  const uint64_t cap_chunks = (scratch_avail / sizeof(float)) / ((uint64_t) d.heads * (kHead + 2));

  MgOne ones[kOneBatch];
  MgTask tasks[kGrpBatch];
  MgMergeItem merges[kMergeBatch];
  uint32_t n_one = 0, n_task = 0, n_mrg = 0, max_one_ch = 0, max_ch = 0, max_nt = 0;
  uint64_t used_chunks = 0;

  float* ml = scratch;
  float* po = scratch + cap_chunks * d.heads * 2;
  auto flush_ones = [&]() -> bool {
    if (!n_one) return true;
    if (!launch_ones(fmt, swa, ones, n_one, max_one_ch, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling,
                     ml, po, stream))
      return false;
    n_one = max_one_ch = 0;
    return true;
  };
  auto flush_tasks = [&]() -> bool {
    if (!n_task) return true;
    if (!launch_tasks(fmt, swa, tasks, n_task, max_ch, max_nt, d.heads, d.kv_heads, d.window, d.slots, psh, span,
                      d.scaling, ml, po, stream))
      return false;
    n_task = max_ch = max_nt = 0;
    return true;
  };
  auto flush = [&]() -> bool {
    if (!flush_ones() || !flush_tasks()) return false;
    if (n_mrg) {
      const bool rm =
          n_mrg <= 8 ? launch_merges<8>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream)
          : n_mrg <= 64 ? launch_merges<64>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream)
                        : launch_merges<kMergeBatch>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream);
      if (!rm) return false;
      n_mrg = 0;
    }
    used_chunks = 0;
    return true;
  };

  // On CUDA (sm_120), 16 warps/CTA (512 threads) caps registers at 128/thread and spills 128-152 B/thread inside
  // the inner KV loop; 8 warps/CTA (256 threads) runs spill-free with 2x CTA parallelism across 170 SMs (0-ULP exact).
#if defined(__CUDACC__)
  constexpr uint32_t kGrpStep = 8u;
#else
  constexpr uint32_t kGrpStep = kGrpMax;
#endif
  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
    for (uint32_t t0 = 0; t0 < stp.n_tok; t0 += kGrpStep) {
      const uint32_t nt = stp.n_tok - t0 < kGrpStep ? stp.n_tok - t0 : kGrpStep;
      uint32_t c0_arr[kGrpMax], nc_arr[kGrpMax];
      uint32_t grp_c0 = UINT32_MAX, grp_c1 = 0;
      uint64_t need_chunks = 0;
      uint32_t need_mrgs = 0;
      for (uint32_t j = 0; j < nt; j++) {
        const uint32_t p = stp.pos0 + t0 + j;
        const uint32_t lo = (swa && p + 1u > d.window) ? (p + 1u - d.window) : 0u;
        const uint32_t c0 = chunk_of_pos(lo, swa), c1 = chunk_of_pos(p, swa), nc = c1 - c0 + 1u;
        c0_arr[j] = c0, nc_arr[j] = nc;
        if (c0 < grp_c0) grp_c0 = c0;
        if (c1 > grp_c1) grp_c1 = c1;
        if (nc > 1u) need_chunks += nc, need_mrgs++;
      }
      const uint32_t span_ch = grp_c1 - grp_c0 + 1u;
      if (span_ch > launches::kMaxGridY) return false;

      auto emit_one = [&](uint32_t j) -> bool {
        const uint32_t nc = nc_arr[j], c0 = c0_arr[j];
        const bool fused1 = (nc == 1u);
        if (!fused1 && nc > cap_chunks) return false;
        if ((n_one || n_task || n_mrg) &&
            ((!fused1 && used_chunks + nc > cap_chunks) || (!fused1 && n_mrg == kMergeBatch))) {
          if (!flush()) return false;
        }
        const uint32_t cb = (uint32_t) used_chunks;
        if (!fused1) used_chunks += nc;
        if (n_one == kOneBatch && !flush_ones()) return false;
        MgOne it{};
        it.q = stp.q + (uint64_t) (t0 + j) * qs;
        it.kc = (const uint8_t*) k.k, it.vc = (const uint8_t*) k.v, it.pages = k.block_table;
        it.gate = stp.gate + (uint64_t) (t0 + j) * gs;
        it.out = stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr;
        it.x16 = stp.x16, it.overflow = stp.overflow;
        it.pos = stp.pos0 + t0 + j, it.c_first = c0, it.n_ch = nc, it.chunk_base = cb, it.nc = nc;
        it.x16_row = stp.x16_row0 + t0 + j;
        ones[n_one++] = it;
        if (nc > max_one_ch) max_one_ch = nc;
        if (!fused1)
          merges[n_mrg++] = {stp.gate + (uint64_t) (t0 + j) * gs,
                             stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr, stp.x16, stp.overflow, cb, nc,
                             stp.x16_row0 + t0 + j, 0u};
        return true;
      };

      if (nt == 1u || need_chunks > cap_chunks) {
        for (uint32_t j = 0; j < nt; j++)
          if (!emit_one(j)) return false;
        continue;
      }
      if ((n_one || n_task || n_mrg) && (used_chunks + need_chunks > cap_chunks || n_mrg + need_mrgs > kMergeBatch)) {
        if (!flush()) return false;
      }
      if (n_task == kGrpBatch && !flush_tasks()) return false;
      MgTask tk{};
      tk.q = stp.q + (uint64_t) t0 * qs;
      tk.kc = (const uint8_t*) k.k, tk.vc = (const uint8_t*) k.v, tk.pages = k.block_table;
      tk.gate = stp.gate + (uint64_t) t0 * gs;
      tk.out = stp.out ? stp.out + (uint64_t) t0 * os : nullptr;
      tk.x16 = stp.x16, tk.overflow = stp.overflow;
      tk.nt = nt, tk.pos0 = stp.pos0 + t0, tk.c_first = grp_c0, tk.n_ch = span_ch, tk.x16_row = stp.x16_row0 + t0;
      for (uint32_t j = 0; j < nt; j++) {
        tk.chunk_base[j] = (uint32_t) used_chunks;
        if (nc_arr[j] > 1u) {
          used_chunks += nc_arr[j];
          merges[n_mrg++] = {stp.gate + (uint64_t) (t0 + j) * gs,
                             stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr, stp.x16, stp.overflow,
                             tk.chunk_base[j], nc_arr[j], stp.x16_row0 + t0 + j, 0u};
        }
      }
      tasks[n_task++] = tk;
      if (span_ch > max_ch) max_ch = span_ch;
      if (nt > max_nt) max_nt = nt;
    }
  }
  return flush();
}

template <Fmt FMT, bool SWA>
inline bool launch_ctrl_t(const AttnMg16Ctrl& ctrl, uint32_t heads, uint32_t kv_heads, uint32_t window,
                          uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale, float* ml, float* po,
                          hipStream_t stream) {
  if (ctrl.max_len == 1u) {
    fa_mg16_one_ctrl_kernel<FMT, SWA><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs), 64u, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  } else if (ctrl.max_len <= 8u) {
    fa_mg16_grp_ctrl_kernel<8u, FMT, SWA, false><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs), 8u * 32u, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  } else {
#if defined(__CUDACC__)
    fa_mg16_grp_ctrl_kernel<8u, FMT, SWA, true><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs * 2u), 8u * 32u, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
#else
    fa_mg16_grp_ctrl_kernel<16u, FMT, SWA, false><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs), 16u * 32u, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
#endif
  }
  if (!ok()) return false;
  if (ctrl.max_ch > 1u) {
    fa_mg16_merge_ctrl_kernel<SWA><<<dim3(kv_heads * kHead, ctrl.n_tok), 32, 0, stream>>>(
        ctrl, ml, po, heads, kv_heads, window, gate_span);
    if (!ok()) return false;
  }
  return true;
}

inline bool run_ctrl(const AttnCoreDesc& d, const AttnMg16Ctrl& ctrl, float* scratch, uint64_t scratch_avail,
                     hipStream_t stream) {
  if (!scratch || d.dk != kHead || d.dv != kHead || !d.kv_heads || d.heads % d.kv_heads ||
      d.heads / d.kv_heads != kTile || d.gate == ATTN_GATE_NONE ||
      (d.k_rows != ATTN_ROWS_F16 && d.k_rows != ATTN_ROWS_Q4_1))
    return false;
  if (!ctrl.q || !ctrl.gate || (!ctrl.out && !ctrl.x16) || (ctrl.x16 && !ctrl.overflow) || !ctrl.pos0 || !ctrl.off ||
      !ctrl.len || !ctrl.run_of || !ctrl.n_runs || !ctrl.n_tok || !ctrl.max_len || ctrl.max_len > kGrpMax ||
      !ctrl.max_ch || ctrl.max_ch > launches::kMaxGridY)
    return false;
  const Fmt fmt = d.k_rows == ATTN_ROWS_F16 ? Fmt::F16 : Fmt::Q4_1;
  const bool swa = d.window != 0;
  if (swa) {
    if (!ctrl.swa_k_slab || !ctrl.swa_v_slab || !ctrl.swa_layer_bytes) return false;
  } else if (!ctrl.global_kc || !ctrl.global_vc || (d.page_size && !ctrl.pages)) {
    return false;
  }
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1u;
  const uint32_t psh = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t cap_chunks = (scratch_avail / sizeof(float)) / ((uint64_t) d.heads * (kHead + 2));
  if ((uint64_t) ctrl.n_tok * (uint64_t) ctrl.max_ch > cap_chunks) return false;
  float* ml = scratch;
  float* po = scratch + cap_chunks * d.heads * 2;
  if (swa)
    return fmt == Fmt::F16
               ? launch_ctrl_t<Fmt::F16, true>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                               po, stream)
               : launch_ctrl_t<Fmt::Q4_1, true>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                                po, stream);
  return fmt == Fmt::F16
             ? launch_ctrl_t<Fmt::F16, false>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                              po, stream)
             : launch_ctrl_t<Fmt::Q4_1, false>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                               po, stream);
}

}  // namespace attn_mg16
