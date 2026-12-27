// Hy4's MLA attention (the attention core's: attn_core.hip's MLA rows, docs/attention-core.md C3) - hy4_mla_attn's
// code moved whole, its bits: a prompt's read by mla_mm_kernel (f16 operands on the matrix cores, F32 sums), else
// the splits (F32: a split of a token's keys a block, merged in order with the sink)
#pragma once
#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "launch.h"
#include "mla_row.h"
#include "port.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/hy4_ops.h"
}

namespace attn_hy4 {

using launches::ok;
using launches::st;
using namespace mla;

constexpr int kThreads = 256;
constexpr uint32_t kWaves = kThreads / 32;

// MLA's attention, flash decoding: absorbed MLA is MQA (every head reads the same rows), so a block takes a group of
// WAVES heads (a wave each) over a split of kSplitKeys of its token's keys: the rows loaded once into LDS a tile of
// kTileKeys at a time for every head, each wave its head's scores (a lane 18 of the 576 dims, an xor tree), an online
// softmax in the keys' order, its latent output (a lane 16 of the 512 dims). partials laid out compactly by actual
// split count: o [nt][heads][splits][latent] (16-byte aligned float4) followed by (m, l) [nt][heads][splits] (float2)
// so merge loads all split headers in one cache line and caches exp(m_s - m) in LDS. bit-exact across 1/N tokens.
constexpr uint32_t kHeadGroup = kWaves, kSplitKeys = 32, kTileKeys = 8, kLanes = 32;
constexpr uint32_t kRowMax = HY4_MLA_MAX_LATENT + kMaxRope, kTokChunk = 16; /* a launch's tokens (the partials' room) */
constexpr uint32_t kMaxSplits = HY4_MLA_MAX_KEYS / kSplitKeys;
constexpr uint32_t kMergeThreads = 128;

struct Keys {  // a token's keys: positions lo .. lo + n - 1, or its selected groups' tokens
  int64_t lo;
  uint32_t n, pool;
  const int32_t* gs;
  uint32_t slots;
  const int32_t* pages;
  uint32_t page_shift;
  __device__ int64_t row(uint32_t k) const {
    const int64_t p = gs ? (int64_t) gs[k / pool] * pool + k % pool : lo + (int64_t) k;
    if (pages) {
      const uint32_t mask = (1u << page_shift) - 1u;
      return ((int64_t) (uint32_t) pages[(uint64_t) p >> page_shift] << page_shift) + (p & mask);
    }
    return slots ? p % slots : p;
  }
};

__device__ inline Keys keys_of(uint32_t t, const int32_t* pos, uint32_t window, const int32_t* sel,
                               const int32_t* n_sel, uint32_t sel_cap, uint32_t pool, uint32_t slots,
                               const int32_t* pages = nullptr, uint32_t page_shift = 0) {
  Keys k;
  const int32_t p = pos[t];
  k.lo = window && p >= (int32_t) window ? p - (int32_t) window + 1 : 0;
  k.gs = sel ? sel + (uint64_t) t * sel_cap : nullptr, k.pool = pool, k.slots = slots;
  k.pages = pages, k.page_shift = page_shift;
  const int32_t groups_i = sel ? n_sel[t] : 0;
  if (sel) {
    if (groups_i <= 0) {
      k.n = 0;
    } else {
      const uint32_t groups = (uint32_t) groups_i;
      const int64_t tail = (int64_t) p - (int64_t) k.gs[groups - 1] * (int64_t) pool + 1;
      k.n = (groups - 1) * pool + (tail > 0 ? (uint32_t) tail : 0u);
    }
  } else {
    k.n = (int64_t) p >= k.lo ? (uint32_t) ((int64_t) p - k.lo + 1) : 0u;
  }
  return k;
}

// a prompt's MLA on the matrix cores: a block a token and 16 of its heads (absorbed MLA is MQA: one key list), its
// keys 16 at a time f16 in LDS (K [key][dim], and the latent's V^T [dim][key]); a wave 9 of the score's 36 16-dim
// chunks (its Q's A fragments in registers), the four partial tiles summed in LDS in the waves' order (every wave the
// same S), the online softmax a wave's own copy (the same P), then a wave a quarter of the latent's output (8 tiles).
// f16 in, F32 sums - the read's math, not the F32 path's bits; the sink folded at the end (the merge's arithmetic).
// a decode's and a verify's steps (not a read) stay on mla_split_kernel (their bits the reference-checked); a read's
// at any size on this one (its bits a prompt's however it is split)
constexpr uint32_t kMlaRow = 576;  // a row at most (Hy4-flash's 512 + 64: the LDS a 2-group block fits)
constexpr uint32_t kMlaQc = (kMlaRow / 16 + 3) / 4, kMlaKeys = 16;
template <uint32_t G>
struct MlaSmem {
  // On HIP:
  // - G == 2 (sparse 32H, random paged KV): drop 24.6 KB vt via 0-conflict 8-ds_read_b32 + DPP transpose from ks
  //   (kMlaKRow=592, kMlaVRow=16) + wave-coalesced Q8_0 loader -> 30.6 KB LDS (4 WGs/WGP), kPrefetchQ8=true, +17% faster!
  // - G == 4 (sliding 64H, sequential ring): keep 0-VALU vt (2 ds_read_b128/tile) and union ps into dead ks after the
  //   sp __syncthreads() barrier (kAliased=false, removes 1 barrier/16 keys) + kStreamQ16 -> 183 VGPRs (2 WGs/WGP)!
  static constexpr bool kNoVt = !osmos_cuda && (G == 2);
  static constexpr bool kPsInKs = !osmos_cuda && !kNoVt;
  static constexpr bool kAliased = osmos_cuda;
  static constexpr uint32_t kKRow = kNoVt ? (kMlaRow + 16) : (kMlaRow + 8);
  static constexpr uint32_t kVRow = kNoVt ? kMlaKeys : (kMlaKeys + 8);
  union KsOrPs {
    alignas(32) _Float16 ks[kMlaKeys * kKRow];
    alignas(32) _Float16 ps[kPsInKs ? 4 * G : 1][kPsInKs ? 16 * kVRow : 1];
  } kp;
  alignas(32) _Float16 vt[kNoVt ? 1 : HY4_MLA_MAX_LATENT * kVRow];
  struct Separate {
    alignas(32) _Float16 ps[kPsInKs ? 1 : 4 * G][kPsInKs ? 1 : 16 * kVRow];
    alignas(32) float sp[G][4][8][32];
  };
  union Aliased {
    alignas(32) _Float16 ps[4 * G][16 * kVRow];
    alignas(32) float sp[G][4][8][32];
  };
  std::conditional_t<kAliased, Aliased, Separate> sh;
  int64_t rows[kMlaKeys];
};
constexpr uint32_t kMlaKRow = kMlaRow + 8, kMlaVRow = kMlaKeys + 8;  // CUDA kernels' strides
#if !defined(__CUDACC__)
// Wave-uniform coalesced Q8_0 loader for latent=512 (16 blocks x 34B) + rope=64 (16 float4s):
// all 32 lanes of a wave read one contiguous 800B key row (5 cache lines vs 80 scattered requests, 0-ULP exact).
struct MlaQ8Wave {
  uint32_t cq[4];
  uint16_t d;
  float4 rp;
};
__device__ __forceinline__ void mla_load_q8_wave(const uint8_t* base, uint32_t lane, MlaQ8Wave& out) {
  out.cq[0] = out.cq[1] = out.cq[2] = out.cq[3] = 0u;
  out.d = 0u;
  out.rp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (!base) return;
  const uint32_t b = lane >> 1, half = lane & 1u;
  const uint8_t* blk = base + b * 34u;
  out.d = *(const uint16_t*) blk;
  const uintptr_t addr = (uintptr_t) (blk + 2u + half * 16u);
  const uint32_t* p = (const uint32_t*) (addr & ~(uintptr_t) 3u);
  if (addr & 2u) {
    const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
    out.cq[0] = (w0 >> 16) | (w1 << 16);
    out.cq[1] = (w1 >> 16) | (w2 << 16);
    out.cq[2] = (w2 >> 16) | (w3 << 16);
    out.cq[3] = (w3 >> 16) | (w4 << 16);
  } else {
    out.cq[0] = p[0];
    out.cq[1] = p[1];
    out.cq[2] = p[2];
    out.cq[3] = p[3];
  }
  if (lane < 16u) out.rp = *(const float4*) (base + 544u + lane * 16u);
}
template <uint32_t KRow>
__device__ __forceinline__ void mla_store_q8_wave_ks(const MlaQ8Wave& in, uint32_t k, uint32_t lane, _Float16* ks) {
  const uint32_t b = lane >> 1, half = lane & 1u, d0 = b * 32u + half * 16u;
  const uint32_t d2 = osmos_f16_splat(in.d);
  uint32_t out_u32[8];
#pragma unroll
  for (int c = 0; c < 4; c++) osmos_q8_dequant4_u32(in.cq[c], d2, out_u32[2 * c], out_u32[2 * c + 1]);
  *(uint4*) (ks + k * KRow + d0) = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
  *(uint4*) (ks + k * KRow + d0 + 8u) = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
  if (lane < 16u) {
    _Float16* kp = ks + k * KRow + 512u + 4u * lane;
    kp[0] = (_Float16) in.rp.x, kp[1] = (_Float16) in.rp.y;
    kp[2] = (_Float16) in.rp.z, kp[3] = (_Float16) in.rp.w;
  }
}
// Zero-bank-conflict 16x16 V fragment load directly from ks[16][KRow=592] using 8 ds_read_b32 + DPP row_xmask:1:
// even lane 2c reads (k=2j, cols 2c..2c+1), odd lane 2c+1 reads (k=2j+1, cols 2c..2c+1), swaps halves via DPP.
template <uint32_t KRow>
__device__ __forceinline__ osmos_fb mla_load_v_from_ks(const _Float16* ks, uint32_t d_base, uint32_t lane) {
  const uint32_t c2 = (lane & 14u), odd = lane & 1u;
  const uint32_t sel = odd ? 0x07060302u : 0x05040100u;
  const _Float16* col_p = ks + odd * KRow + d_base + c2;
  uint32_t u[8];
#pragma unroll
  for (uint32_t j = 0; j < 8u; j++) {
    const uint32_t v = *(const uint32_t*) (col_p + (2u * j) * KRow);
    const uint32_t peer = osmos_xor1_u32(v);
    u[j] = osmos_perm(odd ? v : peer, odd ? peer : v, sel);
  }
  return __builtin_bit_cast(osmos_fb, u);
}
#endif
// a prompt read's f16 sides (RDNA's; on CUDA unset): its queries already f16 (q: qa's rows), its output f16 (o: in
// o_lat's place, a head's rows together - [heads][rows][latent], this read's tokens from row0; past f16's range the
// overflow flag set)
struct MlaF16 {
  const _Float16* q;
  _Float16* o;
  uint32_t row0, rows;
  int32_t* overflow;
};
template <uint32_t G, bool Q16 = false, bool O16 = false>  // head groups a block (each 16 heads, 4 waves): the key
                                                         // tile loaded once for all; the sides f16 (MlaF16)
__global__ __launch_bounds__(128 * G) void mla_mm_kernel(const float* qa, const uint8_t* cache, uint32_t slots,
                                                     const int32_t* pages, uint32_t page_shift, bool q8,
                                                     const float* sinks, uint32_t heads, uint32_t latent,
                                                     uint32_t rope_dim, uint32_t window, const int32_t* sel,
                                                     const int32_t* n_sel, uint32_t sel_cap, uint32_t pool, float scale,
                                                     const int32_t* pos, float* o_lat, MlaF16 f16) {
#if defined(__CUDACC__)
  extern __shared__ __align__(32) uint8_t smem_raw[];
  MlaSmem<G>& smem = *(MlaSmem<G>*) smem_raw;
#else
  __shared__ MlaSmem<G> smem;
#endif
  constexpr uint32_t kKRow = MlaSmem<G>::kKRow, kVRow = MlaSmem<G>::kVRow;
  _Float16* ks = smem.kp.ks;
  _Float16* vt = smem.vt;
  auto& sh = smem.sh;
  int64_t* rows = smem.rows;
  constexpr uint32_t kT = 128 * G;
  const uint32_t row = latent + rope_dim, nch = row / 16, t = blockIdx.y;
  const uint32_t wid = threadIdx.x / 32, grp = wid / 4, wave = wid % 4, lane = threadIdx.x % 32;
  const uint32_t h0 = (blockIdx.x * G + grp) * 16;
  const Keys keys = keys_of(t, pos, window, sel, n_sel, sel_cap, pool, slots, pages, page_shift);
  const uint64_t rb = mla_row_bytes(latent, rope_dim, q8);
  // On HIP Q16=true, f16.q is only 18.4 KB/group (100% L0/L1 cache hit); streaming Q saves 72 VGPRs -> VGPRs <= 192
  // (2x occupancy: 2 WGs/WGP on G=4, 3 WGs/WGP + kPrefetchQ8=true on G=2!).
  constexpr bool kStreamQ16 = !osmos_cuda && Q16;
#if !defined(__CUDACC__)
  const _Float16* qp16 = kStreamQ16 ? (f16.q + ((uint64_t) t * heads + h0 + lane % 16) * row + wave * 16) : nullptr;
#endif
  osmos_fa qf[kStreamQ16 ? 1 : kMlaQc];
#if defined(__HIP__)
  if constexpr (!kStreamQ16) {
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4 * i;
      osmos_h16 a = {};
      if (c < nch) {
        const uint64_t at = ((uint64_t) t * heads + h0 + lane % 16) * row + c * 16;
        const float* qp = qa + at;
#pragma unroll
        for (int e = 0; e < 16; e++) a[e] = (_Float16) qp[e];
      }
      qf[i] = a;
    }
  }
#else
  {
    const uint32_t g = lane >> 2, q = lane & 3u;
    const float* qp0 = qa + ((uint64_t) t * heads + h0 + g) * row;
    const float* qp1 = qa + ((uint64_t) t * heads + h0 + g + 8u) * row;
    auto pk2 = [](float a, float b) -> uint32_t {
      typedef _Float16 h2 __attribute__((ext_vector_type(2)));
      return __builtin_bit_cast(uint32_t, h2{(_Float16) a, (_Float16) b});
    };
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4 * i;
      if (c < nch) {
        const uint32_t off = c * 16u + 2u * q;
        qf[i] = {{pk2(qp0[off], qp0[off + 1]), pk2(qp1[off], qp1[off + 1]),
                  pk2(qp0[off + 8], qp0[off + 9]), pk2(qp1[off + 8], qp1[off + 9])}};
      } else {
        qf[i] = {{0u, 0u, 0u, 0u}};
      }
    }
  }
#endif
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int r = 0; r < osmos_slots; r++) m[r] = -INFINITY, l[r] = 0.0f;
  const uint32_t ot = latent / 64;  // a wave's output tiles (latent / 4 / 16)
  osmos_f8 o[HY4_MLA_MAX_LATENT / 64] = {};
  // the Q8_0 cache's next tile in registers while this one's computed: a thread its key's (threadIdx.x % 16: the
  // items key-fastest - V^T's writes consecutive halves, K's rows on distinct banks) 4 codes and their block's d an
  // item, and its rope part's float4s
  // On HIP (256-VGPR ceiling), kStreamQ16 frees 72 VGPRs so G=2 also fits kPrefetchQ8=true with 0 spill;
  // for Q16=false, G=2 keeps kPrefetchQ8=false (G=4 stays true).
  constexpr bool kPrefetchQ8 = osmos_cuda ? (G >= 2) : (G >= 4 || (G == 2 && kStreamQ16));
  constexpr bool kWaveQ8 = MlaSmem<G>::kNoVt;
  constexpr uint32_t kQ8Items = kMlaKeys * (HY4_MLA_MAX_LATENT / 32) * 8 / kT, kRopeItems = (kMlaKeys * 16 + kT - 1) / kT;
  const uint32_t lb = latent / 32, r4 = rope_dim / 4, kk = threadIdx.x % kMlaKeys;
  const bool use_wave_q8 = kWaveQ8 && q8 && latent == 512u && rope_dim == 64u;
#if !defined(__CUDACC__)
  constexpr uint32_t kWaveKeys = (G == 4) ? 1u : 2u;
  MlaQ8Wave wq[(kWaveQ8 && kPrefetchQ8) ? kWaveKeys : 1];
  auto fetch_wave = [&](uint32_t kb) {
    if constexpr (kWaveQ8 && kPrefetchQ8) {
#pragma unroll
      for (uint32_t pass = 0; pass < kWaveKeys; pass++) {
        const uint32_t k = wid * kWaveKeys + pass;
        const uint8_t* base = (kb + k < keys.n) ? cache + (uint64_t) keys.row(kb + k) * rb : nullptr;
        mla_load_q8_wave(base, lane, wq[pass]);
      }
    }
  };
#endif
  uint32_t cq[(kPrefetchQ8 && !kWaveQ8) ? kQ8Items : 1];
  _Float16 dq[(kPrefetchQ8 && !kWaveQ8) ? kQ8Items : 1];
  float4 rp[(kPrefetchQ8 && !kWaveQ8) ? kRopeItems : 1];
  auto fetch = [&](uint32_t kb) {
    if constexpr (kPrefetchQ8 && !kWaveQ8) {
      const uint8_t* base = kb + kk < keys.n ? cache + (uint64_t) keys.row(kb + kk) * rb : nullptr;
#pragma unroll
      for (uint32_t j = 0; j < kQ8Items; j++) {
        const uint32_t i = threadIdx.x + kT * j, b = i / kMlaKeys / 8, c = i / kMlaKeys % 8;
        cq[j] = 0, dq[j] = (_Float16) 0.0f;
        if (base && b < lb) {
          const uint8_t* blk = base + (uint64_t) b * 34;
          const uint16_t* w = (const uint16_t*) (blk + 2 + 4 * c);  // (a block 34 bytes: its codes 2-aligned)
          dq[j] = *(const _Float16*) blk, cq[j] = (uint32_t) w[0] | (uint32_t) w[1] << 16;
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < kRopeItems; j++) {
        const uint32_t d = (threadIdx.x + kT * j) / kMlaKeys;
        rp[j] = base && d < r4 ? *(const float4*) (base + (uint64_t) lb * 34 + 16 * d) : make_float4(0, 0, 0, 0);
      }
    }
  };
  if constexpr (kPrefetchQ8) {
    if (use_wave_q8) {
#if !defined(__CUDACC__)
      fetch_wave(0);
#endif
    } else if (q8) {
      fetch(0);
    }
  }
  for (uint32_t kb = 0; kb < keys.n; kb += kMlaKeys) {
    const uint32_t nt = keys.n - kb < kMlaKeys ? keys.n - kb : kMlaKeys;
    __syncthreads();
    if (use_wave_q8) {
#if !defined(__CUDACC__)
      if constexpr (kWaveQ8) {
#pragma unroll
        for (uint32_t pass = 0; pass < kWaveKeys; pass++) {
          const uint32_t k = wid * kWaveKeys + pass;
          if constexpr (kPrefetchQ8) {
            mla_store_q8_wave_ks<kKRow>(wq[pass], k, lane, ks);
          } else {
            MlaQ8Wave tmp;
            const uint8_t* base = (kb + k < keys.n) ? cache + (uint64_t) keys.row(kb + k) * rb : nullptr;
            mla_load_q8_wave(base, lane, tmp);
            mla_store_q8_wave_ks<kKRow>(tmp, k, lane, ks);
          }
        }
        __syncthreads();
        if constexpr (kPrefetchQ8)
          if (kb + kMlaKeys < keys.n) fetch_wave(kb + kMlaKeys);
      }
#endif
    } else if (q8) {  // the fetched tile to LDS: a code times its d (exact in F32) to f16
      const uint8_t* base = (!(kPrefetchQ8 && !kWaveQ8) && kb + kk < keys.n) ? cache + (uint64_t) keys.row(kb + kk) * rb : nullptr;
#pragma unroll
      for (uint32_t j = 0; j < kQ8Items; j++) {
        const uint32_t i = threadIdx.x + kT * j, b = i / kMlaKeys / 8, c = i / kMlaKeys % 8, d0 = b * 32 + 4 * c;
        if (b >= lb) continue;
        uint32_t cqv = 0;
        _Float16 dqv = (_Float16) 0.0f;
        if constexpr (kPrefetchQ8 && !kWaveQ8) {
          cqv = cq[j], dqv = dq[j];
        } else if (base) {
          const uint8_t* blk = base + (uint64_t) b * 34;
          const uint16_t* w = (const uint16_t*) (blk + 2 + 4 * c);
          dqv = *(const _Float16*) blk, cqv = (uint32_t) w[0] | (uint32_t) w[1] << 16;
        }
        uint32_t lo, hi;
        osmos_q8_dequant4_u32(cqv, osmos_f16_splat(__builtin_bit_cast(uint16_t, dqv)), lo, hi);
        *(uint32_t*) (ks + kk * kKRow + d0) = lo;
        *(uint32_t*) (ks + kk * kKRow + d0 + 2) = hi;
        if constexpr (!MlaSmem<G>::kNoVt) {
          typedef _Float16 h2 __attribute__((ext_vector_type(2)));
          const h2 v01 = __builtin_bit_cast(h2, lo), v23 = __builtin_bit_cast(h2, hi);
          vt[(d0 + 0) * kVRow + kk] = v01[0];
          vt[(d0 + 1) * kVRow + kk] = v01[1];
          vt[(d0 + 2) * kVRow + kk] = v23[0];
          vt[(d0 + 3) * kVRow + kk] = v23[1];
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < kRopeItems; j++) {
        const uint32_t d = (threadIdx.x + kT * j) / kMlaKeys;
        if (d >= r4) continue;
        float4 rv;
        if constexpr (kPrefetchQ8 && !kWaveQ8) {
          rv = rp[j];
        } else {
          rv = base ? *(const float4*) (base + (uint64_t) lb * 34 + 16 * d) : make_float4(0, 0, 0, 0);
        }
        _Float16* kp = ks + kk * kKRow + latent + 4 * d;
        kp[0] = (_Float16) rv.x, kp[1] = (_Float16) rv.y, kp[2] = (_Float16) rv.z, kp[3] = (_Float16) rv.w;
      }
      __syncthreads();
      if constexpr (kPrefetchQ8 && !kWaveQ8)
        if (kb + kMlaKeys < keys.n) fetch(kb + kMlaKeys);  // the next tile's loads in flight under this one's math
    } else {
      if (threadIdx.x < kMlaKeys) rows[threadIdx.x] = threadIdx.x < nt ? keys.row(kb + threadIdx.x) : -1;
      __syncthreads();
      const uint32_t row4 = row / 4;
      for (uint32_t i = threadIdx.x; i < kMlaKeys * row4; i += kT) {
        const uint32_t k2 = i / row4, d = 4 * (i % row4);
        float4 x = make_float4(0, 0, 0, 0);
        if (rows[k2] >= 0) x = *(const float4*) (cache + (uint64_t) rows[k2] * rb + 4 * d);
        const _Float16 v[4] = {(_Float16) x.x, (_Float16) x.y, (_Float16) x.z, (_Float16) x.w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          ks[k2 * kKRow + d + e] = v[e];
          if constexpr (!MlaSmem<G>::kNoVt)
            if (d + e < latent) vt[(d + e) * kVRow + k2] = v[e];
        }
      }
      __syncthreads();
    }
    osmos_f8 sacc = {};
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4 * i;
      if (c < nch) {
        osmos_fa qa_i;
#if !defined(__CUDACC__)
        if constexpr (kStreamQ16)
          qa_i = *(const osmos_h16*) (qp16 + i * 64u);
        else
#endif
          qa_i = qf[i];
        sacc = osmos_mma(qa_i, osmos_load_b_s_lds(ks + c * 16, kKRow), sacc);
      }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) sh.sp[grp][wave][j][lane] = sacc[j];
    __syncthreads();
    float sv[8], alpha[osmos_slots];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float s4 = ((sh.sp[grp][0][j][lane] + sh.sp[grp][1][j][lane]) + sh.sp[grp][2][j][lane]) +
                       sh.sp[grp][3][j][lane];
      sv[j] = (uint32_t) osmos_acc_col(j) < nt ? s4 * scale : -INFINITY;
    }
    if constexpr (MlaSmem<G>::kAliased)
      __syncthreads();  // all waves in grp done reading sh.sp before writing aliased sh.ps
    _Float16* ps_w;
    if constexpr (MlaSmem<G>::kPsInKs)
      ps_w = smem.kp.ps[wid];
    else
      ps_w = sh.ps[wid];
#pragma unroll
    for (int r = 0; r < osmos_slots; r++) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (osmos_slot(j) == r) mx = fmaxf(mx, sv[j]);
      const float mn = fmaxf(m[r], osmos_row_max(mx));
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (osmos_slot(j) == r) {
          const float pv = mn == -INFINITY ? 0.0f : expf(sv[j] - mn);
          sum += pv;
          ps_w[osmos_acc_row(j) * kVRow + osmos_acc_col(j)] = (_Float16) pv;
        }
      alpha[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
      l[r] = l[r] * alpha[r] + osmos_row_sum(sum), m[r] = mn;
    }
    osmos_wave_barrier();
    const osmos_fa pa = osmos_load_a_lds(ps_w, kVRow);
#pragma unroll
    for (uint32_t n = 0; n < HY4_MLA_MAX_LATENT / 64; n++) {
      if (n >= ot) break;
#pragma unroll
      for (int j = 0; j < 8; j++) o[n][j] *= alpha[osmos_slot(j)];
#if !defined(__CUDACC__)
      if constexpr (MlaSmem<G>::kNoVt)
        o[n] = osmos_mma(pa, mla_load_v_from_ks<kKRow>(ks, (wave * ot + n) * 16u, lane), o[n]);
      else
#endif
        o[n] = osmos_mma(pa, osmos_load_b_s_lds(vt + (wave * ot + n) * 16 * kVRow, kVRow), o[n]);
    }
    osmos_wave_barrier();
  }
  if constexpr (O16) {  // o_lat's values f16: two tiles at a time through the LDS (K's, read out), a head's 32 values a
    // 64-byte line in one store's lanes (2-byte stores do not combine, and part lines cost the memory a masked write)
    __syncthreads();
    static_assert(4 * G * kMlaKeys * 32 <= kMlaKeys * kKRow, "K's LDS holds every wave's two tiles");
    _Float16* e = ks + wid * (kMlaKeys * 32);
    float f[8], inv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t h = h0 + (uint32_t) osmos_acc_row(j);
      const float mm = m[osmos_slot(j)], big = fmaxf(mm, sinks[h]);
      f[j] = expf(mm - big), inv[j] = 1.0f / (l[osmos_slot(j)] * f[j] + expf(sinks[h] - big));
    }
    bool over = false;
#pragma unroll
    for (uint32_t n = 0; n < HY4_MLA_MAX_LATENT / 64; n += 2) {
      if (n >= ot) break;
#pragma unroll
      for (uint32_t k = 0; k < 2; k++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          float v = o[n + k][j] * f[j] * inv[j];
          osmos_keep(v);
          over |= !(fabsf(v) <= mm::kF16Max);
          e[osmos_acc_row(j) * 32 + k * 16 + osmos_acc_col(j)] = (_Float16) v;
        }
      osmos_wave_barrier();
#pragma unroll
      for (uint32_t q = 0; q < 2; q++) {
        const uint32_t r = lane / 4 + 8 * q, c = lane % 4 * 8;
        *(uint4*) (f16.o + ((uint64_t) (h0 + r) * f16.rows + f16.row0 + t) * latent + (wave * ot + n) * 16 + c) =
            *(const uint4*) (e + r * 32 + c);
      }
      osmos_wave_barrier();
    }
    if (over) atomicOr(f16.overflow, 1);
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t r = (uint32_t) osmos_acc_row(j), h = h0 + r;
    const float mm = m[osmos_slot(j)], big = fmaxf(mm, sinks[h]), f = expf(mm - big);
    const float inv = 1.0f / (l[osmos_slot(j)] * f + expf(sinks[h] - big));
    float* out = o_lat + ((uint64_t) t * heads + h) * latent;
#pragma unroll
    for (uint32_t n = 0; n < HY4_MLA_MAX_LATENT / 64; n++) {
      if (n >= ot) break;
      out[(wave * ot + n) * 16 + osmos_acc_col(j)] = o[n][j] * f * inv;
    }
  }
}

#if defined(__CUDACC__)
__device__ inline osmos_fb mla_load_b_trans_lds(const _Float16* ks_tile, int stride) {
  const int l = threadIdx.x & 31;
  const uint32_t saddr = (uint32_t) __cvta_generic_to_shared(ks_tile + (l & 15) * stride + ((l >> 4) << 3));
  osmos_fb b;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.r[0]), "=r"(b.r[1]), "=r"(b.r[2]), "=r"(b.r[3])
               : "r"(saddr)
               : "memory");
  return b;
}

__device__ inline uint32_t mla_cvt_f16x2_f32(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ inline void mla_ldg_q8_half(const uint8_t* blk, uint32_t half, uint16_t& d_out, uint32_t cq_out[4]) {
  d_out = __ldg((const uint16_t*) blk);
  const uintptr_t addr = (uintptr_t) (blk + 2u + half * 16u);
  const uint32_t off = (uint32_t) (addr & 7u);
  const uint64_t* p = (const uint64_t*) (addr & ~(uintptr_t) 7u);
  const uint64_t w0 = __ldg(p + 0), w1 = __ldg(p + 1), w2 = __ldg(p + 2);
  const uint32_t sh = off << 3;
  uint64_t a0, a1;
  if (sh == 0u) {
    a0 = w0, a1 = w1;
  } else {
    const uint32_t rsh = 64u - sh;
    a0 = (w0 >> sh) | (w1 << rsh);
    a1 = (w1 >> sh) | (w2 << rsh);
  }
  cq_out[0] = (uint32_t) a0;
  cq_out[1] = (uint32_t) (a0 >> 32);
  cq_out[2] = (uint32_t) a1;
  cq_out[3] = (uint32_t) (a1 >> 32);
}

__device__ inline void mla_ldg_q8_block(const uint8_t* blk, uint16_t& d_out, uint32_t cq_out[8]) {
  const uintptr_t addr = (uintptr_t) blk;
  const uint32_t off = (uint32_t) (addr & 7u);
  const uint64_t* p = (const uint64_t*) (addr & ~(uintptr_t) 7u);
  const uint64_t w0 = __ldg(p + 0), w1 = __ldg(p + 1), w2 = __ldg(p + 2), w3 = __ldg(p + 3), w4 = __ldg(p + 4);
  const uint32_t sh = off << 3;
  uint64_t a0, a1, a2, a3, a4;
  if (sh == 0u) {
    a0 = w0, a1 = w1, a2 = w2, a3 = w3, a4 = w4;
  } else {
    const uint32_t rsh = 64u - sh;
    a0 = (w0 >> sh) | (w1 << rsh);
    a1 = (w1 >> sh) | (w2 << rsh);
    a2 = (w2 >> sh) | (w3 << rsh);
    a3 = (w3 >> sh) | (w4 << rsh);
    a4 = (w4 >> sh);
  }
  d_out = (uint16_t) a0;
  cq_out[0] = (uint32_t) (a0 >> 16);
  cq_out[1] = (uint32_t) ((a0 >> 48) | (a1 << 16));
  cq_out[2] = (uint32_t) (a1 >> 16);
  cq_out[3] = (uint32_t) ((a1 >> 48) | (a2 << 16));
  cq_out[4] = (uint32_t) (a2 >> 16);
  cq_out[5] = (uint32_t) ((a2 >> 48) | (a3 << 16));
  cq_out[6] = (uint32_t) (a3 >> 16);
  cq_out[7] = (uint32_t) ((a3 >> 48) | (a4 << 16));
}

// CUDA fast Q8_0 MLA prefill (latent=512, rope=64): eliminates vt via ldmatrix.trans on ks, eliminates ps via direct
// register cvt.rn.f16x2.f32 into osmos_fa, uses coalesced warp-per-key / half-warp-per-key Q8_0 __ldg loads, and
// preserves exact 4-wave K-partition sum order ((w0+w1)+w2)+w3 (0-ULP bit-exact with mla_mm_kernel / kWas).
struct MlaCudaSmemG4 {
  alignas(32) _Float16 ks[kMlaKeys * kMlaKRow];
  alignas(32) float sp[4][2][8][32];
  alignas(16) uint4 qs[4][4][kMlaQc][32];
};

__global__ __launch_bounds__(512, 1) void mla_mm_cuda_g4_kernel(
    const float* __restrict__ qa, const uint8_t* __restrict__ cache, uint32_t slots,
    const int32_t* __restrict__ pages, uint32_t page_shift, const float* __restrict__ sinks, uint32_t heads,
    uint32_t window, const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel, uint32_t sel_cap,
    uint32_t pool, float scale, const int32_t* __restrict__ pos, float* __restrict__ o_lat) {
  extern __shared__ __align__(32) uint8_t smem_raw[];
  MlaCudaSmemG4& sm = *(MlaCudaSmemG4*) smem_raw;
  constexpr uint32_t kLat = 512u, kRd = 64u, kRow = kLat + kRd, kNch = kRow / 16u, kOt = kLat / 64u, kR4 = kRd / 4u;
  constexpr uint64_t kRb = (kLat / 32u) * 34u + kRd * 4u;
  const uint32_t t = blockIdx.y;
  const uint32_t wid = threadIdx.x >> 5, grp = wid >> 2, wave = wid & 3u, lane = threadIdx.x & 31u;
  const uint32_t h0 = (blockIdx.x * 4u + grp) * 16u;
  const Keys keys = keys_of(t, pos, window, sel, n_sel, sel_cap, pool, slots, pages, page_shift);
  {
    const uint32_t g = lane >> 2, q = lane & 3u;
    const float* qp0 = qa + ((uint64_t) t * heads + h0 + g) * kRow;
    const float* qp1 = qa + ((uint64_t) t * heads + h0 + g + 8u) * kRow;
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4u * i;
      const uint32_t off = c * 16u + 2u * q;
      sm.qs[grp][wave][i][lane] =
          make_uint4(mla_cvt_f16x2_f32(qp0[off], qp0[off + 1]), mla_cvt_f16x2_f32(qp1[off], qp1[off + 1]),
                     mla_cvt_f16x2_f32(qp0[off + 8], qp0[off + 9]), mla_cvt_f16x2_f32(qp1[off + 8], qp1[off + 9]));
    }
  }
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int r = 0; r < osmos_slots; r++) m[r] = -INFINITY, l[r] = 0.0f;
  osmos_f8 o[kOt] = {};
  const uint32_t kk = threadIdx.x >> 5, hb = threadIdx.x & 31u, bb = hb >> 1, half = hb & 1u;
  auto fetch_k = [&](uint32_t kb_at, uint16_t& d16, uint32_t cq[4], float4& rv) __attribute__((always_inline)) {
    const bool valid_k = kb_at + kk < keys.n;
    int64_t ridx = -1;
    if (lane == 0u && valid_k) ridx = keys.row(kb_at + kk);
    const uint32_t lo_r = __shfl_sync(0xFFFFFFFFu, (uint32_t) (uint64_t) ridx, 0);
    const uint32_t hi_r = __shfl_sync(0xFFFFFFFFu, (uint32_t) ((uint64_t) ridx >> 32), 0);
    ridx = (int64_t) (((uint64_t) hi_r << 32) | lo_r);
    const uint8_t* base = valid_k ? cache + (uint64_t) ridx * kRb : nullptr;
    d16 = 0;
    cq[0] = cq[1] = cq[2] = cq[3] = 0u;
    if (base) mla_ldg_q8_half(base + (uint64_t) bb * 34u, half, d16, cq);
    rv = (hb < kR4 && base) ? __ldg((const float4*) (base + 544u + 16u * hb)) : make_float4(0, 0, 0, 0);
  };
  auto store_k = [&](uint16_t d16, const uint32_t cq[4], const float4& rv) __attribute__((always_inline)) {
    const uint32_t d2 = osmos_f16_splat(d16);
    uint32_t* ksp = (uint32_t*) (sm.ks + kk * kMlaKRow + hb * 16u);
#pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t lo, hi;
      osmos_q8_dequant4_u32(cq[c], d2, lo, hi);
      ksp[2 * c] = lo;
      ksp[2 * c + 1] = hi;
    }
    if (hb < kR4) {
      uint32_t* rp = (uint32_t*) (sm.ks + kk * kMlaKRow + kLat + 4u * hb);
      rp[0] = mla_cvt_f16x2_f32(rv.x, rv.y);
      rp[1] = mla_cvt_f16x2_f32(rv.z, rv.w);
    }
  };
  uint16_t d16_p = 0;
  uint32_t cq_p[4] = {};
  float4 rv_p = make_float4(0, 0, 0, 0);
  if (keys.n > 0u) fetch_k(0u, d16_p, cq_p, rv_p);
  for (uint32_t kb = 0; kb < keys.n; kb += kMlaKeys) {
    const uint32_t nt = keys.n - kb < kMlaKeys ? keys.n - kb : kMlaKeys;
    __syncthreads();
    store_k(d16_p, cq_p, rv_p);
    __syncthreads();
    if (kb + kMlaKeys < keys.n) fetch_k(kb + kMlaKeys, d16_p, cq_p, rv_p);
    osmos_f8 sacc = {};
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4u * i;
      if (c < kNch) {
        const uint4 u = sm.qs[grp][wave][i][lane];
        sacc = osmos_mma(osmos_fa{{u.x, u.y, u.z, u.w}}, osmos_load_b_s_lds(sm.ks + c * 16u, kMlaKRow), sacc);
      }
    }
    if (wave < 2u) {
#pragma unroll
      for (int j = 0; j < 8; j++) sm.sp[grp][wave][j][lane] = sacc[j];
    }
    asm volatile("bar.sync %0, 128;" :: "r"(grp + 1u) : "memory");
    if (wave == 2u) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        sm.sp[grp][0][j][lane] = (sm.sp[grp][0][j][lane] + sm.sp[grp][1][j][lane]) + sacc[j];
    }
    asm volatile("bar.sync %0, 128;" :: "r"(grp + 1u) : "memory");
    if (wave == 3u) {
#pragma unroll
      for (int j = 0; j < 8; j++) sm.sp[grp][1][j][lane] = sacc[j];
    }
    asm volatile("bar.sync %0, 128;" :: "r"(grp + 1u) : "memory");
    float sv[8], alpha[osmos_slots], pv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float s4 = sm.sp[grp][0][j][lane] + sm.sp[grp][1][j][lane];
      sv[j] = (uint32_t) osmos_acc_col(j) < nt ? s4 * scale : -INFINITY;
    }
#pragma unroll
    for (int r = 0; r < osmos_slots; r++) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (osmos_slot(j) == r) mx = fmaxf(mx, sv[j]);
      const float mn = fmaxf(m[r], osmos_row_max(mx));
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (osmos_slot(j) == r) {
          const float p = mn == -INFINITY ? 0.0f : expf(sv[j] - mn);
          sum += p;
          pv[j] = p;
        }
      alpha[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
      l[r] = l[r] * alpha[r] + osmos_row_sum(sum), m[r] = mn;
    }
    const osmos_fa pa = {{mla_cvt_f16x2_f32(pv[0], pv[1]), mla_cvt_f16x2_f32(pv[2], pv[3]),
                          mla_cvt_f16x2_f32(pv[4], pv[5]), mla_cvt_f16x2_f32(pv[6], pv[7])}};
#pragma unroll
    for (uint32_t n = 0; n < kOt; n++) {
#pragma unroll
      for (int j = 0; j < 8; j++) o[n][j] *= alpha[osmos_slot(j)];
      o[n] = osmos_mma(pa, mla_load_b_trans_lds(sm.ks + (wave * kOt + n) * 16u, kMlaKRow), o[n]);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t r = (uint32_t) osmos_acc_row(j), h = h0 + r;
    const float mm = m[osmos_slot(j)], big = fmaxf(mm, sinks[h]), f = expf(mm - big);
    const float inv = 1.0f / (l[osmos_slot(j)] * f + expf(sinks[h] - big));
    float* out = o_lat + ((uint64_t) t * heads + h) * kLat;
#pragma unroll
    for (uint32_t n = 0; n < kOt; n++) out[(wave * kOt + n) * 16u + osmos_acc_col(j)] = o[n][j] * f * inv;
  }
}

struct MlaCudaSmemG2 {
  alignas(32) _Float16 ks[2][kMlaKeys * kMlaKRow];
  alignas(32) float sp[2][4][8][32];
};

__global__ __launch_bounds__(256, 1) void mla_mm_cuda_g2_kernel(
    const float* __restrict__ qa, const uint8_t* __restrict__ cache, uint32_t slots,
    const int32_t* __restrict__ pages, uint32_t page_shift, const float* __restrict__ sinks, uint32_t heads,
    uint32_t window, const int32_t* __restrict__ sel, const int32_t* __restrict__ n_sel, uint32_t sel_cap,
    uint32_t pool, float scale, const int32_t* __restrict__ pos, float* __restrict__ o_lat) {
  extern __shared__ __align__(32) uint8_t smem_raw[];
  MlaCudaSmemG2& sm = *(MlaCudaSmemG2*) smem_raw;
  constexpr uint32_t kLat = 512u, kRd = 64u, kRow = kLat + kRd, kNch = kRow / 16u, kOt = kLat / 64u, kR4 = kRd / 4u;
  constexpr uint64_t kRb = (kLat / 32u) * 34u + kRd * 4u;
  const uint32_t t = blockIdx.y;
  const uint32_t wid = threadIdx.x >> 5, grp = wid >> 2, wave = wid & 3u, lane = threadIdx.x & 31u;
  const uint32_t h0 = (blockIdx.x * 2u + grp) * 16u;
  const Keys keys = keys_of(t, pos, window, sel, n_sel, sel_cap, pool, slots, pages, page_shift);
  osmos_fa qf[kMlaQc];
  {
    const uint32_t g = lane >> 2, q = lane & 3u;
    const float* qp0 = qa + ((uint64_t) t * heads + h0 + g) * kRow;
    const float* qp1 = qa + ((uint64_t) t * heads + h0 + g + 8u) * kRow;
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4u * i;
      const uint32_t off = c * 16u + 2u * q;
      qf[i] = {{mla_cvt_f16x2_f32(qp0[off], qp0[off + 1]), mla_cvt_f16x2_f32(qp1[off], qp1[off + 1]),
                mla_cvt_f16x2_f32(qp0[off + 8], qp0[off + 9]), mla_cvt_f16x2_f32(qp1[off + 8], qp1[off + 9])}};
    }
  }
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int r = 0; r < osmos_slots; r++) m[r] = -INFINITY, l[r] = 0.0f;
  osmos_f8 o[kOt] = {};
  const uint32_t kk = threadIdx.x >> 4, bb = threadIdx.x & 15u;
  uint16_t pd16 = 0;
  uint32_t pcq[8] = {};
  float4 prv = make_float4(0, 0, 0, 0);
  auto fetch_full = [&](uint32_t kb) {
    const bool valid_k = kb + kk < keys.n;
    int64_t ridx = -1;
    if ((threadIdx.x & 15u) == 0u && valid_k) ridx = keys.row(kb + kk);
    const int src_lane = (int) (lane & 16u);
    const uint32_t lo_r = __shfl_sync(0xFFFFFFFFu, (uint32_t) (uint64_t) ridx, src_lane);
    const uint32_t hi_r = __shfl_sync(0xFFFFFFFFu, (uint32_t) ((uint64_t) ridx >> 32), src_lane);
    ridx = (int64_t) (((uint64_t) hi_r << 32) | lo_r);
    const uint8_t* base = valid_k ? cache + (uint64_t) ridx * kRb : nullptr;
    pd16 = 0;
#pragma unroll
    for (int c = 0; c < 8; c++) pcq[c] = 0u;
    if (base) mla_ldg_q8_block(base + (uint64_t) bb * 34u, pd16, pcq);
    if (bb < kR4) prv = base ? __ldg((const float4*) (base + 544u + 16u * bb)) : make_float4(0, 0, 0, 0);
  };
  auto store_full = [&](_Float16* ks_dst) {
    const uint32_t d2 = osmos_f16_splat(pd16);
    uint32_t* ksp = (uint32_t*) (ks_dst + kk * kMlaKRow + bb * 32u);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      uint32_t lo, hi;
      osmos_q8_dequant4_u32(pcq[c], d2, lo, hi);
      ksp[2 * c] = lo;
      ksp[2 * c + 1] = hi;
    }
    if (bb < kR4) {
      uint32_t* rp = (uint32_t*) (ks_dst + kk * kMlaKRow + kLat + 4u * bb);
      rp[0] = mla_cvt_f16x2_f32(prv.x, prv.y);
      rp[1] = mla_cvt_f16x2_f32(prv.z, prv.w);
    }
  };
  if (keys.n > 0u) {
    fetch_full(0u);
    store_full(sm.ks[0]);
  }
  uint32_t buf = 0u;
  for (uint32_t kb = 0; kb < keys.n; kb += kMlaKeys) {
    const uint32_t nt = keys.n - kb < kMlaKeys ? keys.n - kb : kMlaKeys;
    _Float16* ks = sm.ks[buf];
    __syncthreads();
    if (kb + kMlaKeys < keys.n) fetch_full(kb + kMlaKeys);
    osmos_f8 sacc = {};
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4u * i;
      if (c < kNch) sacc = osmos_mma(qf[i], osmos_load_b_s_lds(ks + c * 16u, kMlaKRow), sacc);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) sm.sp[grp][wave][j][lane] = sacc[j];
    asm volatile("bar.sync %0, 128;" :: "r"(grp + 1u) : "memory");
    float sv[8], alpha[osmos_slots], pv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float s4 = ((sm.sp[grp][0][j][lane] + sm.sp[grp][1][j][lane]) + sm.sp[grp][2][j][lane]) +
                       sm.sp[grp][3][j][lane];
      sv[j] = (uint32_t) osmos_acc_col(j) < nt ? s4 * scale : -INFINITY;
    }
#pragma unroll
    for (int r = 0; r < osmos_slots; r++) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (osmos_slot(j) == r) mx = fmaxf(mx, sv[j]);
      const float mn = fmaxf(m[r], osmos_row_max(mx));
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (osmos_slot(j) == r) {
          const float p = mn == -INFINITY ? 0.0f : expf(sv[j] - mn);
          sum += p;
          pv[j] = p;
        }
      alpha[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
      l[r] = l[r] * alpha[r] + osmos_row_sum(sum), m[r] = mn;
    }
    const osmos_fa pa = {{mla_cvt_f16x2_f32(pv[0], pv[1]), mla_cvt_f16x2_f32(pv[2], pv[3]),
                          mla_cvt_f16x2_f32(pv[4], pv[5]), mla_cvt_f16x2_f32(pv[6], pv[7])}};
#pragma unroll
    for (uint32_t n = 0; n < kOt; n++) {
#pragma unroll
      for (int j = 0; j < 8; j++) o[n][j] *= alpha[osmos_slot(j)];
      o[n] = osmos_mma(pa, mla_load_b_trans_lds(ks + (wave * kOt + n) * 16u, kMlaKRow), o[n]);
    }
    if (kb + kMlaKeys < keys.n) store_full(sm.ks[buf ^ 1u]);
    buf ^= 1u;
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t r = (uint32_t) osmos_acc_row(j), h = h0 + r;
    const float mm = m[osmos_slot(j)], big = fmaxf(mm, sinks[h]), f = expf(mm - big);
    const float inv = 1.0f / (l[osmos_slot(j)] * f + expf(sinks[h] - big));
    float* out = o_lat + ((uint64_t) t * heads + h) * kLat;
#pragma unroll
    for (uint32_t n = 0; n < kOt; n++) out[(wave * kOt + n) * 16u + osmos_acc_col(j)] = o[n][j] * f * inv;
  }
}

inline bool launch_mla_mm_cuda_g4_ok() {
  static std::atomic<uint32_t> checked_mask{0}, ok_mask{0};
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 32) {
    (void) cudaGetLastError();
    return false;
  }
  const uint32_t bit = 1u << (uint32_t) dev;
  if (checked_mask.load(std::memory_order_acquire) & bit) return (ok_mask.load(std::memory_order_relaxed) & bit) != 0u;
  int max_smem = 0;
  const bool fits = cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                    max_smem >= (int) sizeof(MlaCudaSmemG4) &&
                    cudaFuncSetAttribute((const void*) mla_mm_cuda_g4_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) sizeof(MlaCudaSmemG4)) == cudaSuccess;
  if (fits) ok_mask.fetch_or(bit, std::memory_order_relaxed);
  else (void) cudaGetLastError();
  checked_mask.fetch_or(bit, std::memory_order_release);
  return fits;
}
#endif

template <uint32_t G, bool Q16, bool O16>
inline bool launch_mla_mm_as(uint32_t gx, uint32_t nt, const float* qa, const uint8_t* cache, uint32_t slots,
                          const int32_t* pages, uint32_t page_shift, bool q8, const float* sinks, uint32_t heads,
                          uint32_t latent, uint32_t rope_dim, uint32_t window, const int32_t* sel, const int32_t* n_sel,
                          uint32_t sel_cap, uint32_t pool, float scale, const int32_t* pos, float* o_lat,
                          const MlaF16& f16, hipStream_t s) {
#if defined(__CUDACC__)
  constexpr size_t kSmem = sizeof(MlaSmem<G>);
  if constexpr (kSmem > 49152u) {
    static std::atomic<uint32_t> dev_mask{0};
    int dev = 0;
    const uint32_t bit = (hipGetDevice(&dev) == hipSuccess && dev >= 0 && dev < 32) ? (1u << (uint32_t) dev) : 0u;
    if (!bit || !(dev_mask.load(std::memory_order_acquire) & bit)) {
      if (cudaFuncSetAttribute((const void*) mla_mm_kernel<G, Q16, O16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int) kSmem) != cudaSuccess)
        return false;
      if (bit) dev_mask.fetch_or(bit, std::memory_order_release);
    }
  }
  mla_mm_kernel<G, Q16, O16><<<dim3(gx, nt), 128 * G, kSmem, s>>>(qa, cache, slots, pages, page_shift, q8, sinks, heads, latent,
                                                        rope_dim, window, sel, n_sel, sel_cap, pool, scale, pos, o_lat, f16);
#else
  mla_mm_kernel<G, Q16, O16><<<dim3(gx, nt), 128 * G, 0, s>>>(qa, cache, slots, pages, page_shift, q8, sinks, heads, latent,
                                                    rope_dim, window, sel, n_sel, sel_cap, pool, scale, pos, o_lat, f16);
#endif
  return ok();
}
template <uint32_t G>
inline bool launch_mla_mm(uint32_t gx, uint32_t nt, const float* qa, const uint8_t* cache, uint32_t slots,
                          const int32_t* pages, uint32_t page_shift, bool q8, const float* sinks, uint32_t heads,
                          uint32_t latent, uint32_t rope_dim, uint32_t window, const int32_t* sel, const int32_t* n_sel,
                          uint32_t sel_cap, uint32_t pool, float scale, const int32_t* pos, float* o_lat,
                          const MlaF16& f16, hipStream_t s) {
  auto as = [&](auto q, auto o) {
    return launch_mla_mm_as<G, decltype(q)::value, decltype(o)::value>(
        gx, nt, qa, cache, slots, pages, page_shift, q8, sinks, heads, latent, rope_dim, window, sel, n_sel, sel_cap,
        pool, scale, pos, o_lat, f16, s);
  };
  if constexpr (!osmos_cuda) {
    if (f16.q) return f16.o ? as(std::true_type{}, std::true_type{}) : as(std::true_type{}, std::false_type{});
    if (f16.o) return as(std::false_type{}, std::true_type{});
  }
  return as(std::false_type{}, std::false_type{});
}

inline uint64_t scratch_floats(uint32_t heads, uint32_t latent = HY4_MLA_MAX_LATENT,
                               uint32_t max_keys = HY4_MLA_MAX_KEYS, uint32_t window = 0) {
  const uint32_t eff_keys = window ? window : (max_keys ? max_keys : HY4_MLA_MAX_KEYS);
  const uint32_t splits = (eff_keys + kSplitKeys - 1) / kSplitKeys;
  return (uint64_t) kTokChunk * heads * (splits ? splits : 1u) * (latent + 2);
}

// Unified MLA decode/verify: flattens up to kTokChunk (16) tokens across one or many sequences into one
// mla_split_many_kernel + mla_merge_many_kernel launch pair, with compact [nt][heads][splits][latent] + float2
// [nt][heads][splits] scratch layout, precomputed split row indices, Q8_0 prefetch, and shared exp weights in merge.
struct MlaTok {
  const float* qa;
  const uint8_t* cache;
  const int32_t *sel, *n_sel, *pos, *pages;
  float* o_lat;
  uint32_t sel_cap;
};

template <uint32_t N>
struct MlaBatch {
  MlaTok t[N];
};

template <uint32_t N, uint32_t ROW_MAX, uint32_t WAVES, uint32_t HPW = 1>
__global__ __launch_bounds__(WAVES * 32) void mla_split_many_kernel(MlaBatch<N> b, uint32_t slots, uint32_t page_shift,
                                                                    bool q8, uint32_t heads, uint32_t latent,
                                                                    uint32_t rope_dim, uint32_t window, uint32_t pool,
                                                                    float scale, uint32_t splits,
                                                                    float* __restrict__ part_o,
                                                                    float2* __restrict__ part_ml) {
  constexpr uint32_t kT = WAVES * 32;
  constexpr uint32_t kBlkH = WAVES * HPW;
  __shared__ __attribute__((aligned(16))) float tile[kTileKeys][ROW_MAX];
  __shared__ int64_t srows[kSplitKeys];
  const uint32_t split = blockIdx.x, g = blockIdx.y, ti = blockIdx.z, row = latent + rope_dim;
  const MlaTok& tk = b.t[ti];
  const Keys keys = keys_of(0, tk.pos, window, tk.sel, tk.n_sel, tk.sel_cap, pool, slots, tk.pages, page_shift);
  const uint32_t k0 = split * kSplitKeys;
  const uint32_t wave = threadIdx.x / kLanes, lane = threadIdx.x % kLanes;
  uint32_t hs[HPW];
  bool live[HPW];
  bool any_live = false;
#pragma unroll
  for (uint32_t hi = 0; hi < HPW; hi++) {
    hs[hi] = g * kBlkH + hi * WAVES + wave;
    live[hi] = hs[hi] < heads;
    any_live |= live[hi];
  }
  if (k0 >= keys.n) {
    if (lane == 0) {
#pragma unroll
      for (uint32_t hi = 0; hi < HPW; hi++)
        if (live[hi]) part_ml[((uint64_t) ti * heads + hs[hi]) * splits + split] = make_float2(-INFINITY, 0.0f);
    }
    return;
  }
  const uint32_t k1 = k0 + kSplitKeys < keys.n ? k0 + kSplitKeys : keys.n;
  const uint32_t nsplit = k1 - k0;
  if (threadIdx.x < nsplit) srows[threadIdx.x] = keys.row(k0 + threadIdx.x);
  constexpr uint32_t kQ4 = (ROW_MAX + 4 * kLanes - 1) / (4 * kLanes);
  constexpr uint32_t kO4 = HY4_MLA_MAX_LATENT / (4 * kLanes);
  float4 q[HPW][kQ4], o[HPW][kO4];
  float m[HPW], l[HPW];
#pragma unroll
  for (uint32_t hi = 0; hi < HPW; hi++) {
    m[hi] = -INFINITY, l[hi] = 0.0f;
    const float* qh = tk.qa + (uint64_t) (live[hi] ? hs[hi] : 0) * row;
#pragma unroll
    for (uint32_t j = 0; j < kQ4; j++) {
      const uint32_t d = 4 * (lane + kLanes * j);
      q[hi][j] = d < row ? *(const float4*) (qh + d) : make_float4(0, 0, 0, 0);
    }
#pragma unroll
    for (uint32_t j = 0; j < kO4; j++) o[hi][j] = make_float4(0, 0, 0, 0);
  }
  __syncthreads();
  const uint64_t rb = mla_row_bytes(latent, rope_dim, q8);
  const uint32_t lb = latent / 32, r4 = rope_dim / 4;
  constexpr uint32_t kQ8Tot = kTileKeys * (HY4_MLA_MAX_LATENT / 32) * 8;
  constexpr uint32_t kQ8It = (kQ8Tot + kT - 1) / kT;
  uint32_t pq[kQ8It];
  _Float16 pd[kQ8It];
  float4 pr;
  auto fetch_q8 = [&](uint32_t kt, uint32_t nt) {
    const uint32_t kbase = kt - k0;
#pragma unroll
    for (uint32_t it = 0; it < kQ8It; it++) {
      const uint32_t i = threadIdx.x + it * kT;
      if (i < nt * lb * 8) {
        const uint32_t kk = i / (lb * 8), bl = (i / 8) % lb, c = i % 8;
        const uint8_t* blk = tk.cache + (uint64_t) srows[kbase + kk] * rb + (uint64_t) bl * 34;
        if constexpr (!osmos_cuda) {
          __builtin_memcpy(&pd[it], blk, sizeof pd[it]);
          __builtin_memcpy(&pq[it], blk + 2 + 4 * c, sizeof pq[it]);
        } else {
          pd[it] = *(const _Float16*) blk;
          const uint16_t* w = (const uint16_t*) (blk + 2 + 4 * c);
          pq[it] = (uint32_t) w[0] | ((uint32_t) w[1] << 16);
        }
      }
    }
    if (threadIdx.x < nt * r4) {
      const uint32_t kk = threadIdx.x / r4, d = threadIdx.x % r4;
      pr = *(const float4*) (tk.cache + (uint64_t) srows[kbase + kk] * rb + (uint64_t) lb * 34 + 16 * d);
    }
  };
  if (q8) fetch_q8(k0, nsplit < kTileKeys ? nsplit : kTileKeys);
  for (uint32_t kt = k0; kt < k1; kt += kTileKeys) {
    const uint32_t nt = k1 - kt < kTileKeys ? k1 - kt : kTileKeys;
    const uint32_t kbase = kt - k0;
    if (kt > k0) __syncthreads();
    if (!q8) {
      const uint32_t row4 = row / 4;
      for (uint32_t i = threadIdx.x; i < nt * row4; i += kT) {
        const uint32_t kk = i / row4, d = i % row4;
        *(float4*) &tile[kk][4 * d] = *(const float4*) (tk.cache + (uint64_t) srows[kbase + kk] * rb + 16 * d);
      }
    } else {
#pragma unroll
      for (uint32_t it = 0; it < kQ8It; it++) {
        const uint32_t i = threadIdx.x + it * kT;
        if (i < nt * lb * 8) {
          const uint32_t kk = i / (lb * 8), bl = (i / 8) % lb, c = i % 8;
          const float dd = (float) pd[it];
          const uint32_t w = pq[it];
          *(float4*) &tile[kk][bl * 32 + 4 * c] = make_float4(
              dd * (int8_t) w, dd * (int8_t) (w >> 8), dd * (int8_t) (w >> 16), dd * (int8_t) (w >> 24));
        }
      }
      if (threadIdx.x < nt * r4) {
        const uint32_t kk = threadIdx.x / r4, d = threadIdx.x % r4;
        *(float4*) &tile[kk][latent + 4 * d] = pr;
      }
    }
    __syncthreads();
    if (q8 && kt + kTileKeys < k1)
      fetch_q8(kt + kTileKeys, k1 - (kt + kTileKeys) < kTileKeys ? k1 - (kt + kTileKeys) : kTileKeys);
    if (!any_live) continue;
    float a[HPW][kTileKeys];
#pragma unroll
    for (uint32_t hi = 0; hi < HPW; hi++)
#pragma unroll
      for (uint32_t kk = 0; kk < kTileKeys; kk++) a[hi][kk] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kQ4; j++) {
      const uint32_t d = 4 * (lane + kLanes * j);
      if (d < row) {
#pragma unroll
        for (uint32_t kk = 0; kk < kTileKeys; kk++) {
          const float4 k4 = *(const float4*) &tile[kk][d];
          if constexpr (HPW > 1) {
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) a[hi][kk] = fmaf(q[hi][j].x, k4.x, a[hi][kk]);
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) a[hi][kk] = fmaf(q[hi][j].y, k4.y, a[hi][kk]);
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) a[hi][kk] = fmaf(q[hi][j].z, k4.z, a[hi][kk]);
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) a[hi][kk] = fmaf(q[hi][j].w, k4.w, a[hi][kk]);
          } else {
            const float4 qj = q[0][j];
            a[0][kk] = fmaf(qj.x, k4.x, a[0][kk]), a[0][kk] = fmaf(qj.y, k4.y, a[0][kk]);
            a[0][kk] = fmaf(qj.z, k4.z, a[0][kk]), a[0][kk] = fmaf(qj.w, k4.w, a[0][kk]);
          }
        }
      }
    }
    float p_lane[HPW];
#pragma unroll
    for (uint32_t hi = 0; hi < HPW; hi++) {
      uint32_t live_n = kTileKeys;
#pragma unroll
      for (uint32_t off = kLanes / 2; off >= kLanes / kTileKeys; off >>= 1) {
        const bool upper = lane & off;
        live_n >>= 1;
#pragma unroll
        for (uint32_t i = 0; i < kTileKeys / 2; i++) {
          if (i >= live_n) break;
          const float send = upper ? a[hi][i] : a[hi][i + live_n], keep = upper ? a[hi][i + live_n] : a[hi][i];
          a[hi][i] = keep + __shfl_xor(send, off, kLanes);
        }
      }
#pragma unroll
      for (uint32_t off = kLanes / kTileKeys / 2; off > 0; off >>= 1) a[hi][0] += __shfl_xor(a[hi][0], off, kLanes);
      float mt = m[hi], sc_lane = -INFINITY;
#pragma unroll
      for (uint32_t kk = 0; kk < kTileKeys; kk++) {
        const float dot = __shfl(a[hi][0], (int) (kk * (kLanes / kTileKeys)), kLanes);
        const float sv = kk < nt ? dot * scale : -INFINITY;
        mt = fmaxf(mt, sv);
        if (lane == kk) sc_lane = sv;
      }
      const float alpha = mt == -INFINITY ? 1.0f : expf(m[hi] - mt);
      l[hi] *= alpha;
      p_lane[hi] = (lane < nt) ? (mt == -INFINITY ? 0.0f : expf(sc_lane - mt)) : 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kO4; j++)
        o[hi][j].x *= alpha, o[hi][j].y *= alpha, o[hi][j].z *= alpha, o[hi][j].w *= alpha;
      m[hi] = mt;
    }
    if constexpr (HPW > 1) {
      if (nt == kTileKeys && latent == HY4_MLA_MAX_LATENT) {
#pragma unroll
        for (uint32_t kk = 0; kk < kTileKeys; kk++) {
          float ps[HPW];
#pragma unroll
          for (uint32_t hi = 0; hi < HPW; hi++) {
            ps[hi] = __shfl(p_lane[hi], (int) kk, kLanes);
            l[hi] += ps[hi];
          }
#pragma unroll
          for (uint32_t j = 0; j < kO4; j++) {
            const uint32_t d = 4 * (lane + kLanes * j);
            const float4 v4 = *(const float4*) &tile[kk][d];
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) o[hi][j].x = fmaf(ps[hi], v4.x, o[hi][j].x);
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) o[hi][j].y = fmaf(ps[hi], v4.y, o[hi][j].y);
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) o[hi][j].z = fmaf(ps[hi], v4.z, o[hi][j].z);
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) o[hi][j].w = fmaf(ps[hi], v4.w, o[hi][j].w);
          }
        }
      } else {
#pragma unroll
        for (uint32_t kk = 0; kk < kTileKeys; kk++) {
          float ps[HPW];
#pragma unroll
          for (uint32_t hi = 0; hi < HPW; hi++) ps[hi] = __shfl(p_lane[hi], (int) kk, kLanes);
          if (kk < nt) {
#pragma unroll
            for (uint32_t hi = 0; hi < HPW; hi++) l[hi] += ps[hi];
#pragma unroll
            for (uint32_t j = 0; j < kO4; j++) {
              const uint32_t d = 4 * (lane + kLanes * j);
              if (d < latent) {
                const float4 v4 = *(const float4*) &tile[kk][d];
#pragma unroll
                for (uint32_t hi = 0; hi < HPW; hi++) {
                  o[hi][j].x = fmaf(ps[hi], v4.x, o[hi][j].x), o[hi][j].y = fmaf(ps[hi], v4.y, o[hi][j].y);
                  o[hi][j].z = fmaf(ps[hi], v4.z, o[hi][j].z), o[hi][j].w = fmaf(ps[hi], v4.w, o[hi][j].w);
                }
              }
            }
          }
        }
      }
    } else {
#pragma unroll
      for (uint32_t kk = 0; kk < kTileKeys; kk++) {
        const float p = __shfl(p_lane[0], (int) kk, kLanes);
        if (kk < nt) {
          l[0] += p;
#pragma unroll
          for (uint32_t j = 0; j < kO4; j++) {
            const uint32_t d = 4 * (lane + kLanes * j);
            if (d < latent) {
              const float4 v4 = *(const float4*) &tile[kk][d];
              o[0][j].x = fmaf(p, v4.x, o[0][j].x), o[0][j].y = fmaf(p, v4.y, o[0][j].y);
              o[0][j].z = fmaf(p, v4.z, o[0][j].z), o[0][j].w = fmaf(p, v4.w, o[0][j].w);
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (uint32_t hi = 0; hi < HPW; hi++) {
    if (!live[hi]) continue;
    const uint64_t idx = ((uint64_t) ti * heads + hs[hi]) * splits + split;
    if (lane == 0) part_ml[idx] = make_float2(m[hi], l[hi]);
    float* po = part_o + idx * latent;
#pragma unroll
    for (uint32_t j = 0; j < kO4; j++) {
      const uint32_t d = 4 * (lane + kLanes * j);
      if (d < latent) *(float4*) (po + d) = o[hi][j];
    }
  }
}

template <uint32_t N>
__global__ __launch_bounds__(kMergeThreads) void mla_merge_many_kernel(
    MlaBatch<N> b, const float* __restrict__ part_o, const float2* __restrict__ part_ml,
    const float* __restrict__ sinks, uint32_t heads, uint32_t latent, uint32_t window, uint32_t pool,
    uint32_t cap_splits) {
  __shared__ float2 sml[kMaxSplits];
  __shared__ float ws[kMaxSplits];
  __shared__ float wmax[kMergeThreads / 32];
  __shared__ float s_m, s_l;
  const uint32_t h = blockIdx.x, ti = blockIdx.y, tid = threadIdx.x;
  const MlaTok& tk = b.t[ti];
  const Keys keys = keys_of(0, tk.pos, window, tk.sel, tk.n_sel, tk.sel_cap, pool, 0);
  const uint32_t raw_splits = (keys.n + kSplitKeys - 1) / kSplitKeys;
  const uint32_t max_sp = cap_splits < kMaxSplits ? cap_splits : kMaxSplits;
  const uint32_t splits = raw_splits < max_sp ? raw_splits : max_sp;
  const uint64_t base = ((uint64_t) ti * heads + h) * cap_splits;
  float tm = tid == 0 ? sinks[h] : -INFINITY;
  for (uint32_t s = tid; s < splits; s += kMergeThreads) {
    const float2 p = part_ml[base + s];
    sml[s] = p;
    tm = fmaxf(tm, p.x);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor(tm, o, 32));
  if ((tid & 31u) == 0) wmax[tid >> 5] = tm;
  __syncthreads();
  if (tid == 0) s_m = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
  __syncthreads();
  const float m = s_m;
  for (uint32_t s = tid; s < splits; s += kMergeThreads) ws[s] = expf(sml[s].x - m);
  __syncthreads();
  if (tid == 0) {
    float l = expf(sinks[h] - m);
    for (uint32_t s = 0; s < splits; s++) l += sml[s].y * ws[s];
    s_l = l;
  }
  __syncthreads();
  const float l = s_l;
  const float* po = part_o + base * latent;
  float* out = tk.o_lat + (uint64_t) h * latent;
  const uint32_t d = 4 * tid;
  if (d < latent) {
    float4 acc = make_float4(0, 0, 0, 0);
    for (uint32_t s = 0; s < splits; s++) {
      const float w = ws[s];
      const float4 v = *(const float4*) (po + (uint64_t) s * latent + d);
      acc.x = fmaf(v.x, w, acc.x), acc.y = fmaf(v.y, w, acc.y);
      acc.z = fmaf(v.z, w, acc.z), acc.w = fmaf(v.w, w, acc.w);
    }
    *(float4*) (out + d) = make_float4(acc.x / l, acc.y / l, acc.z / l, acc.w / l);
  }
}

inline uint32_t pick_tok_chunk(uint32_t heads, uint32_t splits, uint32_t latent) {
  if constexpr (!osmos_cuda) {
    // Keep split partials (part_o) inside gfx1151's 32 MiB MALL cache (<= 20 MiB budget):
    // sparse H=32 splits=64 -> chunk=4 (16 MiB), SWA H=64 splits=16 -> chunk=8 (16 MiB), short -> 16.
    constexpr uint64_t kMallBudget = 20ull << 20;
    const uint64_t per_tok = (uint64_t) heads * splits * latent * 4u;
    if (per_tok) {
      const uint64_t fit = kMallBudget / per_tok;
      if (fit < 8u) return 4u;
      if (fit < kTokChunk) return 8u;
    }
  }
  return kTokChunk;
}

template <uint32_t N>
inline bool launch_many_n(const MlaTok* toks, uint32_t nt, uint32_t splits, uint32_t slots, uint32_t page_shift,
                          bool q8, uint32_t heads, uint32_t latent, uint32_t rope_dim, uint32_t window, uint32_t pool,
                          float scale, const float* sinks, float* scratch, hipStream_t s) {
  MlaBatch<N> b{};
  for (uint32_t i = 0; i < nt; i++) b.t[i] = toks[i];
  float* part_o = scratch;
  float2* part_ml = (float2*) (scratch + (uint64_t) nt * heads * splits * latent);
  const bool narrow = latent + rope_dim <= kMlaRow;
  if constexpr (!osmos_cuda) {
    if (narrow && heads >= 16)
      mla_split_many_kernel<N, kMlaRow, 8, 2><<<dim3(splits, (heads + 15) / 16, nt), 256, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
    else if (narrow)
      mla_split_many_kernel<N, kMlaRow, 8, 1><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
    else
      mla_split_many_kernel<N, kRowMax, 8, 1><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
  } else if constexpr (N == 1) {
    if (narrow && heads >= 16)
      mla_split_many_kernel<N, kMlaRow, 16, 1><<<dim3(splits, (heads + 15) / 16, nt), 512, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
    else if (narrow)
      mla_split_many_kernel<N, kMlaRow, 8, 1><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
    else
      mla_split_many_kernel<N, kRowMax, 8, 1><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
  } else if (narrow) {
    mla_split_many_kernel<N, kMlaRow, 8, 1><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
        b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
  } else {
    mla_split_many_kernel<N, kRowMax, 8, 1><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
        b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
  }
  if (!ok()) return false;
  mla_merge_many_kernel<N><<<dim3(heads, nt), kMergeThreads, 0, s>>>(
      b, part_o, part_ml, sinks, heads, latent, window, pool, splits);
  return ok();
}

// a read's shapes on mla_mm_kernel, and those it takes f16 sides at (CUDA's own kernels read and write F32)
inline bool mm_ok(uint32_t heads, uint32_t latent, uint32_t rope_dim) {
  return heads % 16 == 0 && latent % 64 == 0 && (latent + rope_dim) % 16 == 0 && latent + rope_dim <= kMlaRow &&
         rope_dim <= 64;
}
inline bool f16_ok(uint32_t heads, uint32_t latent, uint32_t rope_dim) {
  return !osmos_cuda && latent % 128 == 0 && mm_ok(heads, latent, rope_dim);
}

inline bool run(const float* qa, const void* cache, uint32_t slots, bool q8, const float* sinks, uint32_t heads,
                uint32_t latent, uint32_t rope_dim, uint32_t window, const int32_t* sel, const int32_t* n_sel,
                uint32_t sel_cap, uint32_t pool, float scale, const int32_t* pos, uint32_t n_tok, float* o_lat,
                float* scratch, bool read, void* stream, const int32_t* pages = nullptr, uint32_t page_shift = 0,
                uint32_t max_keys = HY4_MLA_MAX_KEYS, const MlaF16& f16 = {}) {
  if ((!qa && !f16.q) || !cache || !sinks || !pos || (!o_lat && !f16.o) || !scratch || !heads || !latent || latent > HY4_MLA_MAX_LATENT ||
      !rope_dim || rope_dim > kMaxRope || !n_tok || (window && window > HY4_MLA_MAX_KEYS) || latent % 4 ||
      rope_dim % 4 || (uintptr_t) cache % 16 || (uintptr_t) qa % 16 || (uintptr_t) o_lat % 16 || (uintptr_t) f16.q % 32 || (uintptr_t) f16.o % 16 ||
      (uintptr_t) scratch % 16 || (q8 && (latent % 32 || mla_row_bytes(latent, rope_dim, true) % 16)))
    return false;
  if (sel && (!n_sel || window || !pool || !sel_cap || (uint64_t) sel_cap * pool > HY4_MLA_MAX_KEYS)) return false;
  if (slots && slots < window) return false;
  const hipStream_t s = st(stream);
  if ((f16.q || f16.o) && !(read && f16_ok(heads, latent, rope_dim))) return false;
  if (read && mm_ok(heads, latent, rope_dim)) {
    const uint32_t row = latent + rope_dim;
    for (uint32_t t0 = 0; t0 < n_tok; t0 += launches::kMaxGridY) {
      const uint32_t nt = n_tok - t0 < launches::kMaxGridY ? n_tok - t0 : launches::kMaxGridY;
      const float* qa0 = qa ? qa + (uint64_t) t0 * heads * row : nullptr;
      const int32_t* sel0 = sel ? sel + (uint64_t) t0 * sel_cap : nullptr;
      const int32_t* nsel0 = n_sel ? n_sel + t0 : nullptr;
      const int32_t* pos0 = pos + t0;
      float* ol0 = o_lat ? o_lat + (uint64_t) t0 * heads * latent : nullptr;
      MlaF16 f0 = f16;
      if (f0.q) f0.q += (uint64_t) t0 * heads * row;
      f0.row0 += t0;
      // On CUDA (65536 regs/SM), G=4 (512 threads) hits the 128-reg/thread cap and spills 168 B;
      // G=2 (256 threads) keeps all Q/O fragments in registers with STACK:0 and saturates all SMs.
#if !defined(__CUDACC__)
      const bool launched =
          heads % 64 == 0 ? launch_mla_mm<4>(heads / 64, nt, qa0, (const uint8_t*) cache, slots, pages, page_shift, q8,
                                             sinks, heads, latent, rope_dim, window, sel0, nsel0, sel_cap, pool, scale,
                                             pos0, ol0, f0, s)
          : heads % 32 == 0
              ? launch_mla_mm<2>(heads / 32, nt, qa0, (const uint8_t*) cache, slots, pages, page_shift, q8, sinks,
                                 heads, latent, rope_dim, window, sel0, nsel0, sel_cap, pool, scale, pos0, ol0, f0, s)
              : launch_mla_mm<1>(heads / 16, nt, qa0, (const uint8_t*) cache, slots, pages, page_shift, q8, sinks,
                                 heads, latent, rope_dim, window, sel0, nsel0, sel_cap, pool, scale, pos0, ol0, f0, s);
#else
      bool launched = false;
      if (q8 && latent == 512u && rope_dim == 64u && (heads % 64u == 0u) && launch_mla_mm_cuda_g4_ok()) {
        mla_mm_cuda_g4_kernel<<<dim3(heads / 64u, nt), 512, sizeof(MlaCudaSmemG4), s>>>(
            qa0, (const uint8_t*) cache, slots, pages, page_shift, sinks, heads, window, sel0, nsel0, sel_cap, pool,
            scale, pos0, ol0);
        launched = ok();
      } else if (q8 && latent == 512u && rope_dim == 64u && (heads % 32u == 0u)) {
        mla_mm_cuda_g2_kernel<<<dim3(heads / 32u, nt), 256, sizeof(MlaCudaSmemG2), s>>>(
            qa0, (const uint8_t*) cache, slots, pages, page_shift, sinks, heads, window, sel0, nsel0, sel_cap, pool,
            scale, pos0, ol0);
        launched = ok();
      } else {
        launched = heads % 32 == 0
                       ? launch_mla_mm<2>(heads / 32, nt, qa0, (const uint8_t*) cache, slots, pages, page_shift, q8,
                                          sinks, heads, latent, rope_dim, window, sel0, nsel0, sel_cap, pool, scale,
                                          pos0, ol0, f0, s)
                       : launch_mla_mm<1>(heads / 16, nt, qa0, (const uint8_t*) cache, slots, pages, page_shift, q8,
                                          sinks, heads, latent, rope_dim, window, sel0, nsel0, sel_cap, pool, scale,
                                          pos0, ol0, f0, s);
      }
#endif
      if (!launched) return false;
    }
    return true;
  }
  const uint32_t row = latent + rope_dim;
  const uint32_t cap_k = max_keys && max_keys < HY4_MLA_MAX_KEYS ? max_keys : HY4_MLA_MAX_KEYS;
  const uint32_t max_k = window ? (window < cap_k ? window : cap_k)
                                : sel ? (sel_cap * pool < cap_k ? sel_cap * pool : cap_k)
                                      : cap_k;
  const uint32_t splits = (max_k + kSplitKeys - 1) / kSplitKeys;
  const uint32_t tok_chunk = pick_tok_chunk(heads, splits, latent);
  MlaTok buf[kTokChunk];
  for (uint32_t t0 = 0; t0 < n_tok; t0 += tok_chunk) {
    const uint32_t m = n_tok - t0 < tok_chunk ? n_tok - t0 : tok_chunk;
    for (uint32_t i = 0; i < m; i++) {
      const uint32_t t = t0 + i;
      buf[i] = {qa + (uint64_t) t * heads * row,
                (const uint8_t*) cache,
                sel ? sel + (uint64_t) t * sel_cap : nullptr,
                sel ? n_sel + t : nullptr,
                pos + t,
                pages,
                o_lat + (uint64_t) t * heads * latent,
                sel ? sel_cap : 0};
    }
    const bool r = m == 1   ? launch_many_n<1>(buf, 1, splits, slots, page_shift, q8, heads, latent, rope_dim, window,
                                               pool, scale, sinks, scratch, s)
                   : m <= 8 ? launch_many_n<8>(buf, m, splits, slots, page_shift, q8, heads, latent, rope_dim, window,
                                               pool, scale, sinks, scratch, s)
                            : launch_many_n<kTokChunk>(buf, m, splits, slots, page_shift, q8, heads, latent, rope_dim,
                                                       window, pool, scale, sinks, scratch, s);
    if (!r) return false;
  }
  return true;
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch, hipStream_t s) {
  if (!scratch || (uintptr_t) scratch % 16) return false;
  for (uint32_t i = 0; i < n_steps; i++)
    if (!steps[i].q || !steps[i].out || steps[i].q16 || steps[i].out16 || (uintptr_t) steps[i].keys.k % 16 ||
        (uintptr_t) steps[i].q % 16 || (uintptr_t) steps[i].out % 16)
      return false;
  const uint32_t row = d.dk, lat = d.dv, rope_dim = d.dk - d.dv;
  const uint32_t page_shift = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const bool q8 = d.k_rows == ATTN_ROWS_MLA_Q8;
  const float* sinks = steps[0].sink;
  MlaTok buf[kTokChunk];
  uint32_t m = 0, max_k = 0;
  auto flush = [&]() -> bool {
    if (!m) return true;
    const uint32_t splits = (max_k + kSplitKeys - 1) / kSplitKeys;
    const bool r = m == 1   ? launch_many_n<1>(buf, 1, splits, d.slots, page_shift, q8, d.heads, lat, rope_dim,
                                               d.window, d.ratio, d.scaling, sinks, scratch, s)
                   : m <= 8 ? launch_many_n<8>(buf, m, splits, d.slots, page_shift, q8, d.heads, lat, rope_dim,
                                               d.window, d.ratio, d.scaling, sinks, scratch, s)
                            : launch_many_n<kTokChunk>(buf, m, splits, d.slots, page_shift, q8, d.heads, lat, rope_dim,
                                                       d.window, d.ratio, d.scaling, sinks, scratch, s);
    m = 0, max_k = 0;
    return r;
  };
  const uint32_t cap_k = d.max_keys && d.max_keys < HY4_MLA_MAX_KEYS ? d.max_keys : HY4_MLA_MAX_KEYS;
  uint32_t all_max_k = 0;
  for (uint32_t i = 0; i < n_steps; i++) {
    const AttnKeys& k = steps[i].keys;
    const uint32_t step_cap = k.n_keys && k.n_keys < cap_k ? k.n_keys : cap_k;
    const uint32_t sk = d.window ? (d.window < step_cap ? d.window : step_cap)
                                 : k.sel ? (k.stride * d.ratio < step_cap ? k.stride * d.ratio : step_cap)
                                         : step_cap;
    if (sk > all_max_k) all_max_k = sk;
  }
  const uint32_t all_splits = (all_max_k + kSplitKeys - 1) / kSplitKeys;
  const uint32_t tok_chunk = pick_tok_chunk(d.heads, all_splits ? all_splits : 1u, lat);
  for (uint32_t i = 0; i < n_steps; i++) {
    const AttnStep& stp = steps[i];
    const AttnKeys& k = stp.keys;
    if ((uintptr_t) k.k % 16 || (uintptr_t) stp.q % 16) return false;
    const uint32_t step_cap = k.n_keys && k.n_keys < cap_k ? k.n_keys : cap_k;
    const uint32_t sk = d.window ? (d.window < step_cap ? d.window : step_cap)
                                 : k.sel ? (k.stride * d.ratio < step_cap ? k.stride * d.ratio : step_cap)
                                         : step_cap;
    for (uint32_t t = 0; t < stp.n_tok; t++) {
      if (m == tok_chunk && !flush()) return false;
      buf[m++] = {stp.q + (uint64_t) t * d.heads * row,
                  (const uint8_t*) k.k,
                  k.sel ? k.sel + (uint64_t) t * k.stride : nullptr,
                  k.sel ? k.npick + t : nullptr,
                  stp.pos + t,
                  k.block_table,
                  stp.out + (uint64_t) t * d.heads * lat,
                  k.sel ? k.stride : 0};
      if (sk > max_k) max_k = sk;
    }
  }
  return flush();
}

}  // namespace attn_hy4
