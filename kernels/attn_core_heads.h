// the attention core's heads block (ATTN_BLOCK_HEADS, attn_core.h): Qwen's attention as q4x_attn.hip had it, moved
// whole - a block one token's query heads of a KV head over one chunk of its list (picked blocks, then its tail;
// every position to itself when dense), the chunks merged max-first; dense prompts' whole chunks shared by a group of
// tokens; LFM3's spans and LSA's lists (C2's callers: q4x_attn, q4x_attn_lists until they move). its bits q4x_attn's
#pragma once
#include "block.h"
#include "port.h"
#include "launch.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/ops.h"
}

namespace attn_q4x {

using launches::st;
using launches::ok;

constexpr int kHead = Q4X_HEAD_DIM;  // a head's dim: a block's threads, a value a thread

// the attention on the matrix cores (WMMA f32 <- f16, 16 x 16 x 16; mm.h's lane layout: an operand's lane l its row
// or column l % 16, a result's lane l rows 2 j + l / 16 of column l % 16). a block: one token's q heads of a KV head
// (G <= 16 rows) over one chunk of kChunk keys, a block of 16 keys at a time: S = Q K^T (f16 q and k), each row's
// running max and sum (fixed shuffle trees in its lane half), P = exp(S - max) to f16, O += P V (f16 v); its rows'
// (max, sum, O) into the chunk's scratch. a tile one token's: its keys past the token's position loaded as zeros in
// every batch - the WMMA's sum is not blind to a value its weight zeroes (a masked key's v moves the last bit), so a
// row's keys must be the same whatever it is batched with. then a row's bits are its own: its q, its keys,
// its position; and whichever chunks its batch computed past its own, it merges only its own
constexpr int kTile = Q4X_GQA_MAX; /* a key head's query heads at most (and the tile's rows) */
constexpr int kWaves = 4;                   // a wave a quarter of O's columns
constexpr int kChunk = 128;                 // a chunk's keys: absolute positions [c kChunk, (c + 1) kChunk)
constexpr int kStepTokens = 64;             // a piece's most tokens
constexpr uint32_t kPieceChunks = 8192;     // the scratch's (token, chunk) pairs: a piece's tokens x its chunks
template <int HD> constexpr int kRowLds = HD + 8;  // f16s a row in LDS, past it a pad (rows 4 banks apart)
constexpr int kKeyLds = kTile + 8;
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));

// a token's key list (q4x_ops.h's Q4xPick; none: every position to its own): its length, and entry i's position -
// its picked blocks' positions in block order, then its tail. every block picked, entry i is position i
// a window's (AttnShape's): dense keys from the window's first position (lo), each position's cache row pos % slots
struct Keys {
  const int32_t* sel;  // the token's picked blocks, or NULL: entry i position lo + i
  uint32_t ratio, np, nv, len, slots;
  uint64_t lo;
  const int32_t* pages;
  uint32_t page_shift;
  __device__ uint32_t at(uint32_t i) const {
    if (!sel) return (uint32_t) lo + i;
    if (ratio == 4u) return i < (np << 2) ? ((uint32_t) sel[i >> 2] << 2) + (i & 3u) : (nv << 2) + (i - (np << 2));
    return i < ratio * np ? ratio * (uint32_t) sel[i / ratio] + i % ratio : ratio * nv + (i - ratio * np);
  }
  __device__ uint64_t row_of(uint32_t i) const {
    if (!sel && !pages) {
      if (slots) return ((uint32_t) lo + i) % slots;
      return lo + (uint64_t) i;
    }
    const uint32_t p = at(i);
    if (pages) {
      const uint32_t mask = (1u << page_shift) - 1u;
      return ((uint64_t) (uint32_t) pages[p >> page_shift] << page_shift) + (p & mask);
    }
    return slots ? p % slots : p;
  }
};

__device__ inline Keys keys_of(const Q4xPick& pk, uint32_t t, uint32_t top, uint32_t window = 0, uint32_t slots = 0,
                               const int32_t* pages = nullptr, uint32_t page_shift = 0) {
  if (!pk.npick) {
    const uint32_t lo = window && top + 1 > window ? top + 1 - window : 0;
    return Keys{nullptr, 1, 0, 0, top + 1 - lo, slots, (uint64_t) lo, pages, page_shift};
  }
  const uint32_t nv = (top + 1) / pk.ratio;
  const int32_t np_i = pk.npick[t];
  const uint32_t np = np_i > 0 ? (uint32_t) np_i : 0u;
  return Keys{np == nv ? nullptr : pk.sel + (uint64_t) t * pk.blocks, pk.ratio, np, nv,
              pk.ratio * np + (top + 1) % pk.ratio, 0, 0ull, pages, page_shift};
}

constexpr int kLoad = 8;  // an item's values: a load within one Q8_0 block
static_assert(Q4X_KV_BLOCK % kLoad == 0, "a load within one block");

// a thread's share of a block of kTile keys' K or V, raw: each item kLoad int8s and their block's scale; a value its
// scale times its int8, the product exact in F32, then rounded to f16
template <int HD> constexpr int kItems = kTile * HD / kLoad / (kWaves * 32);
static_assert(kItems<Q4X_HEAD_DIM> * kWaves * 32 * kLoad == kTile * Q4X_HEAD_DIM &&
                  kItems<Q4X_QK_HEAD_NARROW> * kWaves * 32 * kLoad == kTile * Q4X_QK_HEAD_NARROW,
              "a block's values the threads' whole items");

// an item's key and first dim: K's lanes along a key's dims (its LDS rows written whole), V's along the keys (V^T's
// columns: a wave's stores across the banks - along the dims they would be 16-way on one bank pair)
template <int HD, int W = kWaves>
__device__ inline void item_k(uint32_t it, uint32_t* r, uint32_t* d) {
  const uint32_t i = threadIdx.x + it * W * 32;
  *r = i / (HD / kLoad), *d = i % (HD / kLoad) * kLoad;
}
template <int W = kWaves>
__device__ inline void item_v(uint32_t it, uint32_t* r, uint32_t* d) {
  const uint32_t i = threadIdx.x + it * W * 32;
  *r = i % kTile, *d = i / kTile * kLoad;
}

// an item's kLoad int8s and their block's scale: zeros past k1 (used by span_fetch)
template <int HD>
__device__ inline void raw_one(const uint8_t* cache, uint64_t row, uint32_t kvh, const Keys& keys, uint32_t e,
                               uint32_t k1, uint32_t d, uint64_t* q, _Float16* sc) {
  if (e < k1) {
    const uint32_t c = kvh * HD + d;
    const uint8_t* b8 = cache + keys.row_of(e) * row + (c / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
    *sc = *(const _Float16*) b8;
    __builtin_memcpy(q, b8 + 2 + c % Q4X_KV_BLOCK, kLoad);
  } else {
    *sc = (_Float16) 0.0f, *q = 0;
  }
}

// load an item from a precomputed per-key byte offset (row_off == ~0ull sentinel for masked keys past k1; valid byte
// offsets are always even since Q4X_KV_BLOCK_BYTES == 34 is even)
__device__ inline void raw_at(const uint8_t* cache, uint64_t row_off, uint32_t d, uint64_t* q, _Float16* sc) {
  if (row_off != ~0ull) {
    const uint8_t* b8 = cache + row_off + (d / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
    *sc = *(const _Float16*) b8;
    __builtin_memcpy(q, b8 + 2 + d % Q4X_KV_BLOCK, kLoad);
  } else {
    *sc = (_Float16) 0.0f, *q = 0;
  }
}

// whole-chunk groups (fa_whole_kernel): a group of tt consecutive tokens shares the chunks whole for its first - those
// fa_whole_kernel's, the rest a token's own here (tt 0: every chunk here)
__device__ inline uint32_t whole_chunks(uint32_t pos0, uint32_t t, uint32_t tt) {
  return tt ? (pos0 + t / tt * tt + 1) / kChunk : 0;
}

template <int HD>
__device__ inline void fa_body(const float* q_tok, const uint8_t* kc, const uint8_t* vc, uint32_t n_tok, uint32_t heads,
                               uint32_t kv_heads, const Keys& keys, uint32_t t, uint32_t kvh, uint32_t chunk,
                               float scale, float* ml, float* po) {
  constexpr int kRowLds = attn_q4x::kRowLds<HD>, kHead = HD;
  // wave 0 alone computes Q K^T + softmax into shared ps & alpha_s (cutting WMMAs 80 -> 32 per tile); ks and vt share
  // one LDS union (21.8 KB total at HD=256 -> 3 blocks/CU); row_s precomputes the 16 keys' physical offsets once/tile
  __shared__ __attribute__((aligned(32))) _Float16 qs[kTile * kRowLds];
  __shared__ __attribute__((aligned(32))) union {
    _Float16 ks[kTile * kRowLds];
    _Float16 vt[kHead * kKeyLds];
  } kv;
  __shared__ __attribute__((aligned(32))) _Float16 ps[kTile * kKeyLds];
  __shared__ float alpha_s[kTile];
  __shared__ uint64_t row_s[2][kTile];
  const uint32_t G = heads / kv_heads;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint32_t k0 = chunk * kChunk;
  const uint32_t k1 = k0 + kChunk < keys.len ? k0 + kChunk : keys.len;
  for (uint32_t i = threadIdx.x; i < kTile * kHead; i += kWaves * 32) {  // Q, f16 (rows past G zero)
    const uint32_t r = i / kHead, d = i % kHead;
    qs[r * kRowLds + d] = (_Float16) (r < G ? q_tok[(uint64_t) (kvh * G + r) * kHead + d] : 0.0f);
  }
  auto fill_rows = [&](int slot, uint32_t kb) {
    if (threadIdx.x < kTile) {
      const uint32_t e = kb + threadIdx.x;
      row_s[slot][threadIdx.x] = e < k1 ? keys.row_of(e) * row + kvh_off : ~0ull;
    }
  };
  fill_rows(0, k0);
  __syncthreads();  // qs and row_s[0] ready

  int32_t lim[osmos_slots];
  float m[osmos_slots], l[osmos_slots];
  if (wave == 0) {
    for (int r = 0; r < osmos_slots; r++)
      lim[r] = (uint32_t) osmos_slot_row(r) < G ? (int32_t) keys.len - 1 : -1, m[r] = -INFINITY, l[r] = 0.0f;
  }
  f8 o[kHead / kTile / kWaves] = {};
  uint64_t kq[kItems<HD>], vq[kItems<HD>];
  _Float16 ksc[kItems<HD>], vsc[kItems<HD>];
  auto fetch_k = [&](int slot) {
#pragma unroll
    for (int it = 0; it < kItems<HD>; it++) {
      uint32_t r, d;
      item_k<HD>(it, &r, &d);
      raw_at(kc, row_s[slot][r], d, &kq[it], &ksc[it]);
    }
  };
  auto fetch_v = [&](int slot) {
#pragma unroll
    for (int it = 0; it < kItems<HD>; it++) {
      uint32_t r, d;
      item_v(it, &r, &d);
      raw_at(vc, row_s[slot][r], d, &vq[it], &vsc[it]);
    }
  };
  fetch_k(0);
  int cur = 0;
  for (uint32_t kb = k0; kb < k1; kb += kTile) {
    if (kb > k0) __syncthreads();  // previous P V done reading kv.vt
#pragma unroll
    for (int it = 0; it < kItems<HD>; it++) {
      uint32_t r, d;
      item_k<HD>(it, &r, &d);
      if constexpr (osmos_cuda) {
        const uint32_t dk = osmos_f16_splat(__builtin_bit_cast(uint16_t, ksc[it]));
        uint32_t w0, w1, w2, w3;
        osmos_q8_dequant4_u32((uint32_t) kq[it], dk, w0, w1);
        osmos_q8_dequant4_u32((uint32_t) (kq[it] >> 32), dk, w2, w3);
        *(uint4*) (kv.ks + r * kRowLds + d) = make_uint4(w0, w1, w2, w3);
      } else {
        const float sk = (float) ksc[it];
#pragma unroll
        for (int j = 0; j < kLoad; j++) kv.ks[r * kRowLds + d + j] = (_Float16) (sk * (float) (int8_t) (kq[it] >> (8 * j)));
      }
    }
    if (kb + kTile < k1) fill_rows(cur ^ 1, kb + kTile);
    __syncthreads();  // kv.ks and next row_s ready
    fetch_v(cur);
    if (wave == 0) {
      f8 sacc = {};
      for (int g = 0; g < kHead / kTile; g++)
        sacc = osmos_mma(osmos_load_a_lds(qs + g * kTile, kRowLds), osmos_load_b_s_lds(kv.ks + g * kTile, kRowLds), sacc);
      float sv[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int32_t key = (int32_t) (kb + osmos_acc_col(j));
        sv[j] = key <= lim[osmos_slot(j)] ? sacc[j] * scale : -INFINITY;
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
            const float pv = mn == -INFINITY ? 0.0f : expf(sv[j] - mn);
            sum += pv;
            ps[osmos_acc_row(j) * kKeyLds + osmos_acc_col(j)] = (_Float16) pv;
          }
        const float al = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
        if (osmos_acc_col(0) == 0) alpha_s[osmos_slot_row(r)] = al;
        l[r] = l[r] * al + osmos_row_sum(sum), m[r] = mn;
      }
    }
    __syncthreads();  // wave 0 done reading kv.ks and writing ps/alpha_s
#pragma unroll
    for (int it = 0; it < kItems<HD>; it++) {
      uint32_t r, d;
      item_v(it, &r, &d);
      if constexpr (osmos_cuda) {
        const uint32_t dv = osmos_f16_splat(__builtin_bit_cast(uint16_t, vsc[it]));
        uint32_t w0, w1, w2, w3;
        osmos_q8_dequant4_u32((uint32_t) vq[it], dv, w0, w1);
        osmos_q8_dequant4_u32((uint32_t) (vq[it] >> 32), dv, w2, w3);
        const uint32_t ws[4] = {w0, w1, w2, w3};
#pragma unroll
        for (int p = 0; p < 4; p++) {
          kv.vt[(d + 2 * p) * kKeyLds + r] = __builtin_bit_cast(_Float16, (uint16_t) ws[p]);
          kv.vt[(d + 2 * p + 1) * kKeyLds + r] = __builtin_bit_cast(_Float16, (uint16_t) (ws[p] >> 16));
        }
      } else {
        const float sv = (float) vsc[it];
#pragma unroll
        for (int j = 0; j < kLoad; j++) kv.vt[(d + j) * kKeyLds + r] = (_Float16) (sv * (float) (int8_t) (vq[it] >> (8 * j)));
      }
    }
    __syncthreads();  // kv.vt ready
    if (kb + kTile < k1) fetch_k(cur ^ 1);
    const osmos_fa pa = osmos_load_a_lds(ps, kKeyLds);
    float al[osmos_slots];
#pragma unroll
    for (int r = 0; r < osmos_slots; r++) al[r] = alpha_s[osmos_slot_row(r)];
#pragma unroll
    for (int nt = 0; nt < kHead / kTile / kWaves; nt++) {
#pragma unroll
      for (int j = 0; j < 8; j++) o[nt][j] *= al[osmos_slot(j)];
      const uint32_t col0 = (wave * (kHead / kTile / kWaves) + nt) * kTile;
      o[nt] = osmos_mma(pa, osmos_load_b_s_lds(kv.vt + col0 * kKeyLds, kKeyLds), o[nt]);
    }
    cur ^= 1;
  }
  // the chunk's partials: (max, sum) a row, O a row's dims - row R = t G + r of KV head kvh, at [chunk][kvh][R]
  const uint64_t base = ((uint64_t) chunk * kv_heads + kvh) * n_tok * G;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t r = osmos_acc_row(j), R = t * G + r;
    if (r >= G) continue;
    if (wave == 0 && osmos_acc_col(j) == 0)  // (a row's one element at column 0: its state written once)
      ml[(base + R) * 2] = m[osmos_slot(j)], ml[(base + R) * 2 + 1] = l[osmos_slot(j)];
#pragma unroll
    for (int nt = 0; nt < kHead / kTile / kWaves; nt++)
      po[(base + R) * kHead + (wave * (kHead / kTile / kWaves) + nt) * kTile + osmos_acc_col(j)] = o[nt][j];
  }
}

template <int HD>
__global__ __launch_bounds__(kWaves * 32) void fa_kernel(const float* q, const uint8_t* kc, const uint8_t* vc,
                                                         uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                                                         uint32_t pos0, Q4xPick pk, uint32_t tt, uint32_t window,
                                                         uint32_t slots, const int32_t* pages, uint32_t page_shift,
                                                         float scale, float* ml, float* po) {
  const uint32_t t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
  const Keys keys = keys_of(pk, t, pos0 + t, window, slots, pages, page_shift);  // the token's key list: its entries in chunks
  if (chunk * kChunk >= keys.len) return;  // a chunk past the token's list: it reads no scratch of it
  if (chunk < whole_chunks(pos0, t, tt)) return;  // its group's, fa_whole_kernel's
  fa_body<HD>(q + (uint64_t) t * heads * HD, kc, vc, n_tok, heads, kv_heads, keys, t, kvh, chunk, scale, ml, po);
}

// a chunk whole for every token of a group (dense keys: no picks) - tt consecutive tokens' rows (t G + r: up to
// kWholeRows), the chunk's K and V read once by all 4 waves (128 threads/CTA -> 2 CTAs/SM within 48 KB static SMEM &
// 256 regs/thread budget; every wave owns 1 independent 16-row tile so 100% of warps run QK^T, softmax, and PV with
// ldmatrix.x4 + packed osmos_q8_dequant4_u32; 0-ULP identical to fa_kernel).
constexpr int kWholeTiles = 4, kWholeWaves = kWholeTiles, kWholeRows = kWholeTiles * kTile;
constexpr int kWholePLds = kTile;  // 16 halfs = 32B aligned for ldmatrix; keeps HD=256 static SMEM <= 48 KB (2 CTAs/SM)
template <int HD> constexpr int kWholeItems = kTile * HD / kLoad / (kWholeWaves * 32);
static_assert(kWholeItems<Q4X_HEAD_DIM> * kWholeWaves * 32 * kLoad == kTile * Q4X_HEAD_DIM &&
                  kWholeItems<Q4X_QK_HEAD_NARROW> * kWholeWaves * 32 * kLoad == kTile * Q4X_QK_HEAD_NARROW,
              "whole block's values the 4 waves' whole items");
#ifndef WHOLE_CHUNKS
#define WHOLE_CHUNKS 4
#endif
constexpr uint32_t kWholeChunks = WHOLE_CHUNKS;
#if defined(__CUDACC__)
template <int HD>
__global__ __launch_bounds__(kWholeWaves * 32, 2) void fa_whole_kernel(const float* q, const uint8_t* kc,
                                                                       const uint8_t* vc, uint32_t n_tok,
                                                                       uint32_t heads, uint32_t kv_heads,
                                                                       uint32_t pos0, uint32_t tt,
                                                                       const int32_t* pages, uint32_t page_shift,
                                                                       float scale, float* ml, float* po) {
  constexpr int kRowLds = attn_q4x::kRowLds<HD>, kHead = HD, kCols = HD / kTile;
  __shared__ __attribute__((aligned(32))) _Float16 qs[kWholeRows * kRowLds];
  __shared__ __attribute__((aligned(32))) union {
    _Float16 ks[kTile * kRowLds];
    _Float16 vt[kHead * kKeyLds];
  } kv;
  __shared__ __attribute__((aligned(32))) _Float16 ps[kWholeTiles][kTile * kWholePLds];
  const uint32_t G = heads / kv_heads, t0 = blockIdx.x * tt, kvh = blockIdx.y, c0 = blockIdx.z * kWholeChunks;
  const uint32_t rt = threadIdx.x >> 5;
  const uint32_t nt = n_tok - t0 < tt ? n_tok - t0 : tt, whole = whole_chunks(pos0, t0, tt);
  if (c0 >= whole) return;  // not whole for the group: its tokens' own (fa_kernel)
  const uint32_t c1 = c0 + kWholeChunks < whole ? c0 + kWholeChunks : whole;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const Keys keys{nullptr, 1, 0, 0, pos0 + t0 + 1, 0, 0, pages, page_shift};
  for (uint32_t i = threadIdx.x; i < kWholeRows * kHead; i += kWholeWaves * 32) {
    const uint32_t r = i / kHead, d = i % kHead, tl = r / G;
    qs[r * kRowLds + d] = (_Float16) (tl < nt ? q[((uint64_t) (t0 + tl) * heads + kvh * G + r % G) * kHead + d] : 0.0f);
  }
  const _Float16* qw = qs + rt * kTile * kRowLds;
  uint64_t raw_q[kWholeItems<HD>];
  _Float16 raw_sc[kWholeItems<HD>];
  const bool one_page = !pages || page_shift >= 4;
  auto page_base = [&](uint32_t kb) -> uint64_t {
    if (!one_page) return 0ull;
    uint64_t phys = kb;
    if (pages) {
      const uint32_t pp = (uint32_t) pages[kb >> page_shift];
      phys = ((uint64_t) pp << page_shift) + (kb & ((1u << page_shift) - 1u));
    }
    return phys * row + kvh_off;
  };
  auto fetch_k = [&](uint32_t kb) {
    const uint64_t base = page_base(kb);
#pragma unroll
    for (int it = 0; it < kWholeItems<HD>; it++) {
      uint32_t r, d;
      item_k<HD, kWholeWaves>(it, &r, &d);
      const uint64_t kro = one_page ? base + (uint64_t) r * row : keys.row_of(kb + r) * row + kvh_off;
      raw_at(kc, kro, d, &raw_q[it], &raw_sc[it]);
    }
  };
  auto fetch_v = [&](uint32_t kb) {
    const uint64_t base = page_base(kb);
#pragma unroll
    for (int it = 0; it < kWholeItems<HD>; it++) {
      uint32_t r, d;
      item_v<kWholeWaves>(it, &r, &d);
      const uint64_t vro = one_page ? base + (uint64_t) r * row : keys.row_of(kb + r) * row + kvh_off;
      raw_at(vc, vro, d, &raw_q[it], &raw_sc[it]);
    }
  };
  fetch_k(c0 * kChunk);
  for (uint32_t chunk = c0; chunk < c1; chunk++) {
    const uint32_t k0 = chunk * kChunk, k1 = k0 + kChunk;
    float m[osmos_slots], l[osmos_slots];
#pragma unroll
    for (int r = 0; r < osmos_slots; r++) m[r] = -INFINITY, l[r] = 0.0f;
    f8 o[kCols] = {};
    for (uint32_t kb = k0; kb < k1; kb += kTile) {
      __syncthreads();  // previous P V done reading kv.vt (and qs ready on first iter)
#pragma unroll
      for (int it = 0; it < kWholeItems<HD>; it++) {
        uint32_t r, d;
        item_k<HD, kWholeWaves>(it, &r, &d);
        const uint32_t dk = osmos_f16_splat(__builtin_bit_cast(uint16_t, raw_sc[it]));
        uint32_t w0, w1, w2, w3;
        osmos_q8_dequant4_u32((uint32_t) raw_q[it], dk, w0, w1);
        osmos_q8_dequant4_u32((uint32_t) (raw_q[it] >> 32), dk, w2, w3);
        *(uint4*) (kv.ks + r * kRowLds + d) = make_uint4(w0, w1, w2, w3);
      }
      __syncthreads();  // kv.ks ready
      fetch_v(kb);      // overlap V global fetch with QK^T WMMAs
      f8 sacc = {};
#pragma unroll
      for (int g = 0; g < kCols; g++)
        sacc = osmos_mma(osmos_load_a_lds(qw + g * kTile, kRowLds), osmos_load_b_s_lds(kv.ks + g * kTile, kRowLds), sacc);
      float sv[8], al[osmos_slots];
#pragma unroll
      for (int j = 0; j < 8; j++) sv[j] = sacc[j] * scale;  // every key the rows' (fa_kernel's mask all true)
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
            ps[rt][osmos_acc_row(j) * kWholePLds + osmos_acc_col(j)] = (_Float16) pv;
          }
        al[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
        l[r] = l[r] * al[r] + osmos_row_sum(sum), m[r] = mn;
      }
      __syncthreads();  // all warps done reading kv.ks; ps[rt] ready
#pragma unroll
      for (int it = 0; it < kWholeItems<HD>; it++) {
        uint32_t r, d;
        item_v<kWholeWaves>(it, &r, &d);
        const uint32_t dv = osmos_f16_splat(__builtin_bit_cast(uint16_t, raw_sc[it]));
        uint32_t w0, w1, w2, w3;
        osmos_q8_dequant4_u32((uint32_t) raw_q[it], dv, w0, w1);
        osmos_q8_dequant4_u32((uint32_t) (raw_q[it] >> 32), dv, w2, w3);
        const uint32_t ws[4] = {w0, w1, w2, w3};
#pragma unroll
        for (int p = 0; p < 4; p++) {
          kv.vt[(d + 2 * p) * kKeyLds + r] = __builtin_bit_cast(_Float16, (uint16_t) ws[p]);
          kv.vt[(d + 2 * p + 1) * kKeyLds + r] = __builtin_bit_cast(_Float16, (uint16_t) (ws[p] >> 16));
        }
      }
      __syncthreads();  // kv.vt ready
      if (kb + kTile < k1) fetch_k(kb + kTile);
      else if (chunk + 1 < c1) fetch_k(k1);
      const osmos_fa pa = osmos_load_a_lds(ps[rt], kWholePLds);
#pragma unroll
      for (int c = 0; c < kCols; c++) {
#pragma unroll
        for (int j = 0; j < 8; j++) o[c][j] *= al[osmos_slot(j)];
        o[c] = osmos_mma(pa, osmos_load_b_s_lds(kv.vt + c * kTile * kKeyLds, kKeyLds), o[c]);
      }
    }
    const uint64_t base = ((uint64_t) chunk * kv_heads + kvh) * n_tok * G;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t r = rt * kTile + osmos_acc_row(j), R = t0 * G + r;
      if (r >= nt * G) continue;
      if (osmos_acc_col(j) == 0)
        ml[(base + R) * 2] = m[osmos_slot(j)], ml[(base + R) * 2 + 1] = l[osmos_slot(j)];
#pragma unroll
      for (int c = 0; c < kCols; c++)
        po[(base + R) * kHead + c * kTile + osmos_acc_col(j)] = o[c][j];
    }
  }
}
#endif  // defined(__CUDACC__)

// a block a (token, q head), a thread a dim: its row's chunks merged in order, the gate - out[t][h][d]. the chunks a
// row reads: those up to its own position, whatever its batch computed
// a gate a value (span 1) or a head (span HD)
template <int HD>
__device__ inline float fa_merge_val(const float* ml, const float* po, const float* gate_tok, uint32_t rows,
                                     uint32_t kv_heads, uint32_t kvh, uint32_t R, uint32_t last, uint64_t gi,
                                     uint32_t gate_span, uint32_t d) {
  float mx = -INFINITY;
  for (uint32_t c = 0; c <= last; c++) mx = fmaxf(mx, ml[(((uint64_t) c * kv_heads + kvh) * rows + R) * 2]);
  float sum = 0.0f, acc = 0.0f;
  for (uint32_t c = 0; c <= last; c++) {
    const uint64_t at = ((uint64_t) c * kv_heads + kvh) * rows + R;
    const float mc = ml[at * 2];
    const float w = mc == -INFINITY ? 0.0f : expf(mc - mx);
    sum += ml[at * 2 + 1] * w, acc += po[at * HD + d] * w;
  }
  return acc / sum * sigmoid(gate_tok[gi / gate_span]);
}

template <int HD>
__global__ __launch_bounds__(HD) void fa_merge_kernel(const float* ml, const float* po, const float* gate,
                                                      uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                                                      uint32_t pos0, Q4xPick pk, uint32_t t0, uint32_t window,
                                                      uint32_t gate_span, float* out, Q4xX16 side) {
  constexpr int kHead = HD;
  const uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x, G = heads / kv_heads;
  const uint32_t rows = n_tok * G, R = t * G + h % G, kvh = h / G;
  const uint32_t klen = keys_of(pk, t, pos0 + t, window).len;
  const uint64_t i = ((uint64_t) t * heads + h) * kHead + d;
  const float val = klen ? fa_merge_val<HD>(ml, po, gate, rows, kv_heads, kvh, R, (klen - 1) / kChunk, i, gate_span, d) : 0.0f;
  if (out) out[i] = val;
  x16_side(side, i + (uint64_t) t0 * heads * kHead, val);  // the step's row: the piece's from its first, t0
}


// LFM3's dense prompt (a head of 128, no window, no picks): a block a group of tt consecutive tokens (kWholeRows
// rows), one KV head, one span of kSpan keys - absolute positions [s kSpan, (s + 1) kSpan) - its tiles in order
// with one running (max, sum, O) a row across the span, one partial a (span, row): the merge's reads a span's, not a
// chunk's (a 2M context's 1,024, not 16,384). a row's keys past its position masked (-inf: weight 0); the tile's keys
// past the group's last position loaded as zeros. a row's bits its own: its tiles' values its position's (the
// masked keys' weights 0 exactly), whichever group it is in
#ifndef SPAN_WAVES
#define SPAN_WAVES 8
#endif
constexpr uint32_t kSpanChunks = 16, kSpan = kSpanChunks * kChunk;
// at 16 query heads a key head a span SPAN_WIDE_CHUNKS chunks: a prompt's chunk at depth its spans' partial rows (each
// token's, each span's: written, read by the merge) the cost the shorter spans' parallelism no longer pays for
#ifndef SPAN_WIDE_CHUNKS
#define SPAN_WIDE_CHUNKS 64
#endif
constexpr uint32_t kSpanWide = SPAN_WIDE_CHUNKS * kChunk;
__host__ __device__ constexpr uint32_t span_len(uint32_t G) { return G >= 16 ? kSpanWide : kSpan; }
#ifndef SPAN_STEP_TOKENS
#define SPAN_STEP_TOKENS 1024
#endif
constexpr uint32_t kSpanStepTokens = SPAN_STEP_TOKENS;  // a piece's most tokens
constexpr int kSpanWaves = SPAN_WAVES, kSpanRows = kSpanWaves * kTile;  // a wave a row tile, all of O's columns
// a block's waves by the group: 16 at 16 query heads a key head (MiniCPM5's: a wave a token, 16 tokens sharing a step's
// keys - at 8, 8 tokens re-read the span's keys and values each), else kSpanWaves (LFM3's 4: 32 tokens). 32 waves
// would leave a wave under its Q and O tiles' registers (1,024 threads a CU)
constexpr int kSpanWavesWide = 16;
__host__ __device__ constexpr uint32_t span_waves(uint32_t G) { return G >= 16 ? kSpanWavesWide : kSpanWaves; }

#if !defined(__CUDACC__)
// a row's update by one tile (fa_span_kernel's): its scores masked past lim, the running max and sum, O += P V -
// only the rows upd selects (the rest's m, l, O untouched: the WMMA's other rows' results dropped)
__device__ inline int32_t span_lim(int r, uint32_t rt, uint32_t G, uint32_t nt, uint32_t first) {
  const uint32_t tl = (rt * kTile + (uint32_t) osmos_slot_row(r)) / G;  // a slot's row's token, its position (-1 none)
  return tl < nt ? (int32_t) (first + tl) : -1;
}

constexpr int kSpanKeys = 2 * kTile;          // a step of the span's: 32 keys (two WMMA tiles)
constexpr int kSpanKeyLds = kSpanKeys + 8;    // V^T's row (a dim's keys) in LDS, past it a pad

// a W-wave block's fetch: a half (16 keys) its W * 16 threads', an item kLoad values - kSpanItems a thread
template <int HD, int W> constexpr int kSpanItems = kTile * HD / kLoad / (W * 16);
template <int HD, int W>
struct SpanRaw {
  uint64_t kq[kSpanItems<HD, W>], vq[kSpanItems<HD, W>];
  uint16_t ksc[kSpanItems<HD, W>], vsc[kSpanItems<HD, W>];
};

// a thread's half of a step's 32 keys (the block's first W * 16 threads the first 16, the rest the next):
// hoists kvh_off & branchless full-step fast path (rem >= kSpanKeys) with scalar page lookup
template <int HD, int W>
__device__ inline void span_fetch(SpanRaw<HD, W>& w, const uint8_t* kc_h, const uint8_t* vc_h, uint64_t row,
                                  const int32_t* pages, uint32_t page_shift, uint32_t kb, uint32_t k1) {
  constexpr uint32_t kSpanFetch = W * 16;
  const uint32_t tid = threadIdx.x & (kSpanFetch - 1u), h = (threadIdx.x / kSpanFetch) * kTile;
  uint64_t phys = kb;
  if (pages && page_shift >= 5) {
    const uint32_t pg = (uint32_t) osmos_readfirstlane((int) (kb >> page_shift));
    const uint32_t pp = (uint32_t) osmos_readfirstlane(pages[pg]);
    phys = ((uint64_t) pp << page_shift) + (kb & ((1u << page_shift) - 1u));
  }
  const uint64_t off = phys * row;
  const uint8_t *bk = kc_h + off, *bv = vc_h + off;
  const uint32_t rem = k1 - kb;
  if (rem >= (uint32_t) kSpanKeys) {
#pragma unroll
    for (int it = 0; it < kSpanItems<HD, W>; it++) {
      const uint32_t i = tid + (uint32_t) it * kSpanFetch;
      const uint32_t kr_rel = h + i / (HD / kLoad), kd = (i % (HD / kLoad)) * kLoad;
      const uint32_t vr_rel = h + (i & (kTile - 1u)), vd = (i / kTile) * kLoad;
      const uint32_t k_boff = kr_rel * (uint32_t) row + (kd >> 5) * Q4X_KV_BLOCK_BYTES;
      const uint32_t v_boff = vr_rel * (uint32_t) row + (vd >> 5) * Q4X_KV_BLOCK_BYTES;
      w.ksc[it] = *(const uint16_t*) (bk + k_boff);
      __builtin_memcpy(&w.kq[it], bk + k_boff + 2u + (kd & 31u), kLoad);
      w.vsc[it] = *(const uint16_t*) (bv + v_boff);
      __builtin_memcpy(&w.vq[it], bv + v_boff + 2u + (vd & 31u), kLoad);
    }
  } else {
#pragma unroll
    for (int it = 0; it < kSpanItems<HD, W>; it++) {
      const uint32_t i = tid + (uint32_t) it * kSpanFetch;
      const uint32_t kr_rel = h + i / (HD / kLoad), kd = (i % (HD / kLoad)) * kLoad;
      const uint32_t vr_rel = h + (i & (kTile - 1u)), vd = (i / kTile) * kLoad;
      if (kr_rel < rem) {
        const uint32_t k_boff = kr_rel * (uint32_t) row + (kd >> 5) * Q4X_KV_BLOCK_BYTES;
        w.ksc[it] = *(const uint16_t*) (bk + k_boff);
        __builtin_memcpy(&w.kq[it], bk + k_boff + 2u + (kd & 31u), kLoad);
      } else {
        w.ksc[it] = 0, w.kq[it] = 0;
      }
      if (vr_rel < rem) {
        const uint32_t v_boff = vr_rel * (uint32_t) row + (vd >> 5) * Q4X_KV_BLOCK_BYTES;
        w.vsc[it] = *(const uint16_t*) (bv + v_boff);
        __builtin_memcpy(&w.vq[it], bv + v_boff + 2u + (vd & 31u), kLoad);
      } else {
        w.vsc[it] = 0, w.vq[it] = 0;
      }
    }
  }
}

// Packed-f16 Q8_0 dequant + 16-byte uint4 ks stores + conflict-free 32-bit pair_v vt stores (0-ULP identical)
template <int HD, int W>
__device__ inline void span_store(const SpanRaw<HD, W>& w, _Float16* ks, _Float16* vt) {
  constexpr uint32_t kSpanFetch = W * 16;
  const uint32_t tid = threadIdx.x & (kSpanFetch - 1u), h = (threadIdx.x / kSpanFetch) * kTile;
  const uint32_t odd = tid & 1u;
  const uint32_t sel = odd ? 0x07060302u : 0x05040100u;
  auto pair_v = [&](uint32_t v) -> uint32_t {
    const uint32_t oth = osmos_xor1_u32(v);
    return odd ? osmos_perm(v, oth, sel) : osmos_perm(oth, v, sel);
  };
#pragma unroll
  for (int it = 0; it < kSpanItems<HD, W>; it++) {
    const uint32_t i = tid + (uint32_t) it * kSpanFetch;
    const uint32_t kr = h + i / (HD / kLoad), kd = (i % (HD / kLoad)) * kLoad;
    const uint32_t vr = h + (i & (kTile - 1u)), vd = (i / kTile) * kLoad;
    const uint32_t dk = osmos_f16_splat(w.ksc[it]), dv = osmos_f16_splat(w.vsc[it]);
    uint32_t k0w, k1w, k2w, k3w;
    osmos_q8_dequant4_u32((uint32_t) w.kq[it], dk, k0w, k1w);
    osmos_q8_dequant4_u32((uint32_t) (w.kq[it] >> 32), dk, k2w, k3w);
    *(uint4*) (ks + kr * kRowLds<HD> + kd) = make_uint4(k0w, k1w, k2w, k3w);
    uint32_t v0, v1, v2, v3;
    osmos_q8_dequant4_u32((uint32_t) w.vq[it], dv, v0, v1);
    osmos_q8_dequant4_u32((uint32_t) (w.vq[it] >> 32), dv, v2, v3);
    const uint32_t p0 = pair_v(v0), p1 = pair_v(v1), p2 = pair_v(v2), p3 = pair_v(v3);
    uint16_t* vp = (uint16_t*) vt + (vd + odd) * kSpanKeyLds + (vr & ~1u);
    *(uint32_t*) (vp + 0 * kSpanKeyLds) = p0;
    *(uint32_t*) (vp + 2 * kSpanKeyLds) = p1;
    *(uint32_t*) (vp + 4 * kSpanKeyLds) = p2;
    *(uint32_t*) (vp + 6 * kSpanKeyLds) = p3;
  }
}

// a row's update by one step's 32 keys (fa_span_kernel's): its scores (s0 the first 16 keys', s1 the next) masked
// past its position, the running max and sum, O += P V - only the rows upd selects (the rest's m, l, O untouched:
// the WMMA's other rows' results dropped)
template <int HD>
__device__ inline void span_tile(const f8& s0, const f8& s1, uint32_t rt, uint32_t G, uint32_t nt, uint32_t first,
                                 const bool* upd, uint32_t kb, float scale, const _Float16* vt, _Float16* pw, float* m,
                                 float* l, f8* o) {
  constexpr int kCols = HD / kTile;
  float sv[16], alpha[osmos_slots];
  bool any_rescale = false;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int32_t lim = span_lim(osmos_slot(j), rt, G, nt, first), key = (int32_t) (kb + osmos_acc_col(j));
    sv[j] = key <= lim ? s0[j] * scale : -INFINITY;
    sv[8 + j] = key + kTile <= lim ? s1[j] * scale : -INFINITY;
  }
#pragma unroll
  for (int r = 0; r < osmos_slots; r++) {
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (osmos_slot(j) == r) mx = fmaxf(mx, fmaxf(sv[j], sv[8 + j]));
    const float mn = fmaxf(m[r], osmos_row_max(mx));
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++)
      if (osmos_slot(j) == r) {
        // a row the pass leaves (not upd): P 0 and alpha 1 - its O the same values, no select of its own
        const bool none = !upd[r] || mn == -INFINITY;
        const float p0 = none ? 0.0f : expf(sv[j] - mn), p1 = none ? 0.0f : expf(sv[8 + j] - mn);
        sum += p0, sum += p1;
        pw[osmos_acc_row(j) * kSpanKeyLds + osmos_acc_col(j)] = (_Float16) p0;
        pw[osmos_acc_row(j) * kSpanKeyLds + kTile + osmos_acc_col(j)] = (_Float16) p1;
      }
    alpha[r] = !upd[r] || mn == -INFINITY ? 1.0f : expf(m[r] - mn);
    any_rescale |= (alpha[r] != 1.0f);
    const float ln = l[r] * alpha[r] + osmos_row_sum(sum);
    if (upd[r]) m[r] = mn, l[r] = ln;
  }
  osmos_wave_barrier();
  const osmos_fa pa0 = osmos_load_a(pw, kSpanKeyLds), pa1 = osmos_load_a(pw + kTile, kSpanKeyLds);
  if (osmos_readfirstlane((int) __any(any_rescale))) {
#pragma unroll
    for (int c = 0; c < kCols; c++)
#pragma unroll
      for (int j = 0; j < 8; j++) o[c][j] = o[c][j] * alpha[osmos_slot(j)];
  }
  // Split PV into two independent passes (pa0 across all c, then pa1) to avoid back-to-back WMMA RAW stalls
#pragma unroll
  for (int c = 0; c < kCols; c++)
    o[c] = osmos_mma(pa0, osmos_load_b_s(vt + c * kTile * kSpanKeyLds, kSpanKeyLds), o[c]);
#pragma unroll
  for (int c = 0; c < kCols; c++)
    o[c] = osmos_mma(pa1, osmos_load_b_s(vt + c * kTile * kSpanKeyLds + kTile, kSpanKeyLds), o[c]);
  osmos_wave_barrier();
}

template <int HD, int W, bool SINGLE_SPAN = false>
__global__ __launch_bounds__(W * 32) void fa_span_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kc,
                                                         const uint8_t* __restrict__ vc, uint32_t n_tok,
                                                         uint32_t heads, uint32_t kv_heads, uint32_t pos0, uint32_t tt,
                                                         const int32_t* __restrict__ pages, uint32_t page_shift,
                                                         float scale, float* __restrict__ ml, float* __restrict__ po,
                                                         const float* __restrict__ gate, uint32_t gate_span,
                                                         float* __restrict__ out, Q4xX16 side) {
  constexpr int kRowLds = attn_q4x::kRowLds<HD>, kHead = HD, kCols = HD / kTile;
  static_assert(kSpanItems<HD, W> * W * 16 * kLoad == kTile * HD, "a half's values the threads' whole items");
  __shared__ __attribute__((aligned(32))) union {
    struct {
      _Float16 ks[2][kSpanKeys * kRowLds];
      _Float16 vt[2][kHead * kSpanKeyLds];
      _Float16 ps[W][kTile * kSpanKeyLds];
    } work;
    float epi[W][kTile][kTile];
  } smem;
  // Longest causal blocks first in SINGLE_SPAN (LPT scheduling reduces wave-tail imbalance; 0-ULP identical)
  const uint32_t bx = SINGLE_SPAN ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
  const uint32_t G = heads / kv_heads, t0 = bx * tt, kvh = blockIdx.y, sp = SINGLE_SPAN ? 0u : blockIdx.z;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5)), rt = wave;
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t nt = n_tok - t0 < tt ? n_tok - t0 : tt, first = pos0 + t0, top = first + nt - 1;
  const uint32_t span = span_len(G), k0 = sp * span;
  if (k0 > top) return;  // a span past the group's every token
  const uint32_t k1 = k0 + span < top + 1 ? k0 + span : top + 1;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t *kc_h = kc + kvh_off, *vc_h = vc + kvh_off;
  // the wave's Q tile in registers, f16: an A operand a lane's row's 16 dims (port.h), a k-step's (rows past nt G zero)
  osmos_fa qa[kHead / kTile];
  {
    const uint32_t r = rt * kTile + hrow, tl = r / G;
    const float* qr = q + ((uint64_t) (t0 + tl) * heads + kvh * G + r % G) * kHead;
#pragma unroll
    for (int g = 0; g < kHead / kTile; g++)
#pragma unroll
      for (int e = 0; e < kTile; e++) qa[g][e] = (_Float16) (tl < nt ? qr[g * kTile + e] : 0.0f);
  }
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int r = 0; r < osmos_slots; r++) m[r] = -INFINITY, l[r] = 0.0f;
  f8 o[kCols] = {};
  int cur = 0;
  SpanRaw<HD, W> raw;
  {
    SpanRaw<HD, W> r0;
    span_fetch<HD, W>(r0, kc_h, vc_h, row, pages, page_shift, k0, k1);
    span_store<HD, W>(r0, smem.work.ks[0], smem.work.vt[0]);
    __syncthreads();
    if (k0 + kSpanKeys < k1) span_fetch<HD, W>(raw, kc_h, vc_h, row, pages, page_shift, k0 + kSpanKeys, k1);
  }
  for (uint32_t kb = k0; kb < k1; kb += kSpanKeys) {
    const bool has_nxt = kb + kSpanKeys < k1;
    const _Float16* ks = smem.work.ks[cur];
    _Float16* vt = smem.work.vt[cur];
    f8 s0 = {}, s1 = {};
#pragma unroll
    for (int g = 0; g < kHead / kTile; g++) {
      s0 = osmos_mma(qa[g], osmos_load_b_s(ks + g * kTile, kRowLds), s0);
      s1 = osmos_mma(qa[g], osmos_load_b_s(ks + kTile * kRowLds + g * kTile, kRowLds), s1);
    }
    // pass 0 the rows the step is whole for; then each token whose position is in it (last first), V's keys past it
    // zeroed - its rows' step its position's whatever the group
    const uint32_t last = kb + kSpanKeys - 1;
    const bool diag = last > first;
    int32_t p = (int32_t) (top < last ? top : last - 1) + 1;
    for (bool pass0 = true;; pass0 = false) {
      bool upd[osmos_slots], mine = false;
      if (!pass0) {
        if (--p < (int32_t) kb || p < (int32_t) first) break;
        __syncthreads();  // the last pass's reads of vt
        for (uint32_t i = threadIdx.x; i < (uint32_t) kHead * kSpanKeys; i += W * 32) {
          const uint32_t d = i / kSpanKeys, k = i % kSpanKeys;
          if (kb + k > (uint32_t) p) vt[d * kSpanKeyLds + k] = (_Float16) 0.0f;
        }
        __syncthreads();
      }
#pragma unroll
      for (int r = 0; r < osmos_slots; r++) {
        const int32_t at = span_lim(r, rt, G, nt, first);
        upd[r] = pass0 ? at >= (int32_t) last : at == p;
        mine |= upd[r];
      }
      if (__any(mine)) span_tile<HD>(s0, s1, rt, G, nt, first, upd, kb, scale, vt, smem.work.ps[wave], m, l, o);
      if (!diag) break;
    }
    if (has_nxt) {
      span_store<HD, W>(raw, smem.work.ks[cur ^ 1], smem.work.vt[cur ^ 1]);
      __syncthreads();
      cur ^= 1;
      if (kb + 2 * kSpanKeys < k1) span_fetch<HD, W>(raw, kc_h, vc_h, row, pages, page_shift, kb + 2 * kSpanKeys, k1);
    }
  }
  if constexpr (SINGLE_SPAN) {
    __syncthreads();  // all waves done reading ks/vt before reusing smem.epi
    const uint32_t out_r0 = lane >> 2, out_f4 = lane & 3u;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) smem.epi[wave][2 * j + hf][hrow] = o[c][j] / l[j];
      osmos_wave_barrier();
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const uint32_t r_loc = out_r0 + (uint32_t) hh * 8u;
        const uint32_t r_blk = rt * kTile + r_loc;
        if (r_blk < nt * G) {
          const uint32_t tok = t0 + r_blk / G;
          const uint32_t h = kvh * G + (r_blk % G);
          const uint64_t th = (uint64_t) tok * heads + h;
          const uint64_t i0 = th * kHead + (uint32_t) c * kTile + out_f4 * 4u;
          const float4 ov0 = *(const float4*) &smem.epi[wave][r_loc][out_f4 * 4u];
          float4 gv;
          if (gate_span == 1u) {
            gv = *(const float4*) (gate + i0);
          } else {
            const float gs = gate[th];
            gv = {gs, gs, gs, gs};
          }
          const float4 ov = {ov0.x * sigmoid(gv.x), ov0.y * sigmoid(gv.y), ov0.z * sigmoid(gv.z), ov0.w * sigmoid(gv.w)};
          if (out) *(float4*) (out + i0) = ov;
          if (side.x16)
            mm::x16_put4((_Float16*) side.x16, side.row0 + tok, h * kHead + (uint32_t) c * kTile + out_f4 * 4u,
                         side.cols, ov, side.overflow);
        }
      }
      osmos_wave_barrier();
    }
  } else {
    const uint64_t base = ((uint64_t) sp * kv_heads + kvh) * n_tok * G;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t r = rt * kTile + osmos_acc_row(j), R = t0 * G + r;
      if (r >= nt * G) continue;
      if (osmos_acc_col(j) == 0)
        ml[(base + R) * 2] = m[osmos_slot(j)], ml[(base + R) * 2 + 1] = l[osmos_slot(j)];
#pragma unroll
      for (int c = 0; c < kCols; c++)
        po[(base + R) * kHead + c * kTile + osmos_acc_col(j)] = o[c][j];
    }
  }
}

// fa_span_kernel transposed (16 query heads a key head, a wave a token's heads): S^T = K Q^T and O^T = V^T P^T - a
// lane a query row (lane % 16), its step's 32 keys 8 a tile its own and 8 its other half's (key 2 j + lane / 16). the
// row's max and sum its registers' and one exchange with its other half (permlanex16), P^T the next WMMA's B operand
// from registers (no LDS, no wave barrier), the running max, sum and O's rescale a scalar a lane. scores in log2
// units (exp2; m written back in e's). V's keys past a position zeroed per pass as fa_span_kernel's.
// Double-buffered LDS (37.9 KB -> 2 blocks/WGP = 8 waves/SIMD, 1 barrier/step), packed-f16 Q8_0 dequant with
// bank-conflict-free 32-bit V stores, coalesced LDS-transposed epilogue; SINGLE_SPAN fuses the merge straight into out
// and optional side.x16 when all tokens fit in span 0 (0-ULP identical to span_merge).
__device__ inline float span_other_half(float v) { return osmos_other_half(v); }
__device__ inline uint32_t span_other_half_u(uint32_t v) { return osmos_other_half_u(v); }
struct SpanRaw1 {
  uint64_t kq, vq;
  uint16_t ksc, vsc;
};
template <int HD, int W, bool SINGLE_SPAN = false>
__global__ __launch_bounds__(W * 32) osmos_waves_per_eu(8, 8) void fa_span_t_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, uint32_t n_tok,
    uint32_t heads, uint32_t kv_heads, uint32_t pos0, uint32_t tt, const int32_t* __restrict__ pages,
    uint32_t page_shift, float scale, float* __restrict__ ml, float* __restrict__ po,
    const float* __restrict__ gate, uint32_t gate_span, float* __restrict__ out, Q4xX16 side) {
  constexpr int kRowLds = attn_q4x::kRowLds<HD>, kHead = HD, kCols = HD / kTile;
  constexpr uint32_t G = kTile;  // fa_span_t_kernel's launch: G == 16, W == 16 (one wave a token's 16 heads)
  constexpr uint32_t kSpanFetch = W * 16;
  static_assert(kSpanItems<HD, W> == 1 && kSpanItems<HD, W> * kSpanFetch * kLoad == kTile * HD,
                "a thread one K item and one V item a 32-key step");
  scale *= 1.4426950408889634f;  // log2(e)
  __shared__ __attribute__((aligned(32))) union {
    struct {
      _Float16 ks[2][kSpanKeys * kRowLds];
      _Float16 vt[2][kHead * kSpanKeyLds];
    } kv;
    float epi[W][kTile][kTile];
  } smem;
  // Longest causal blocks first in SINGLE_SPAN (LPT scheduling reduces wave-tail imbalance; 0-ULP identical)
  const uint32_t bx = SINGLE_SPAN ? (gridDim.x - 1u - blockIdx.x) : blockIdx.x;
  const uint32_t t0 = bx * tt, kvh = blockIdx.y, sp = SINGLE_SPAN ? 0u : blockIdx.z;
  // readfirstlane tells LLVM DivergenceAnalysis that wave (and lim) are 100% wave-uniform SGPRs
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t nt = n_tok - t0 < tt ? n_tok - t0 : tt, first = pos0 + t0, top = first + nt - 1;
  const uint32_t k0 = sp * kSpanWide;
  if (k0 > top) return;
  const uint32_t k1 = k0 + kSpanWide < top + 1 ? k0 + kSpanWide : top + 1;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const int32_t lim = wave < nt ? (int32_t) (first + wave) : -1;  // wave-uniform: one token a wave
  osmos_fa qa[kHead / kTile];  // Q^T's B operands: a lane its row's 16 dims a k-step
  if (wave < nt) {
    const float4* qr = (const float4*) (q + ((uint64_t) (t0 + wave) * heads + kvh * G + hrow) * kHead);
#pragma unroll
    for (int g = 0; g < kHead / kTile; g++) {
      const float4 x0 = qr[g * 4 + 0], x1 = qr[g * 4 + 1], x2 = qr[g * 4 + 2], x3 = qr[g * 4 + 3];
      qa[g][0] = (_Float16) x0.x, qa[g][1] = (_Float16) x0.y, qa[g][2] = (_Float16) x0.z, qa[g][3] = (_Float16) x0.w;
      qa[g][4] = (_Float16) x1.x, qa[g][5] = (_Float16) x1.y, qa[g][6] = (_Float16) x1.z, qa[g][7] = (_Float16) x1.w;
      qa[g][8] = (_Float16) x2.x, qa[g][9] = (_Float16) x2.y, qa[g][10] = (_Float16) x2.z, qa[g][11] = (_Float16) x2.w;
      qa[g][12] = (_Float16) x3.x, qa[g][13] = (_Float16) x3.y, qa[g][14] = (_Float16) x3.z, qa[g][15] = (_Float16) x3.w;
    }
  }
  const uint64_t kvh_off = (uint64_t) kvh * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t *kc_h = kc + kvh_off, *vc_h = vc + kvh_off;
  auto fetch_t = [&](SpanRaw1& w, uint32_t kb) {
    const uint32_t ftid = threadIdx.x & (kSpanFetch - 1u), fhalf = threadIdx.x >> 8;
    const uint32_t kr_rel = fhalf * kTile + (ftid >> 4), kd = (ftid & 15u) * kLoad;
    const uint32_t vr_rel = fhalf * kTile + (ftid & 15u), vd = (ftid >> 4) * kLoad;
    const uint32_t k_boff = kr_rel * (uint32_t) row + (kd >> 5) * Q4X_KV_BLOCK_BYTES;
    const uint32_t v_boff = vr_rel * (uint32_t) row + (vd >> 5) * Q4X_KV_BLOCK_BYTES;
    uint64_t phys = kb;
    if (pages) {
      const uint32_t pg = (uint32_t) osmos_readfirstlane((int) (kb >> page_shift));
      const uint32_t pp = (uint32_t) osmos_readfirstlane(pages[pg]);
      phys = ((uint64_t) pp << page_shift) + (kb & ((1u << page_shift) - 1u));
    }
    const uint64_t off = phys * row;
    const uint8_t *bk = kc_h + off, *bv = vc_h + off;
    const uint32_t rem = k1 - kb;
    if (rem >= kSpanKeys) {
      w.ksc = *(const uint16_t*) (bk + k_boff);
      __builtin_memcpy(&w.kq, bk + k_boff + 2u + (kd & 31u), kLoad);
      w.vsc = *(const uint16_t*) (bv + v_boff);
      __builtin_memcpy(&w.vq, bv + v_boff + 2u + (vd & 31u), kLoad);
    } else {
      if (kr_rel < rem) {
        w.ksc = *(const uint16_t*) (bk + k_boff);
        __builtin_memcpy(&w.kq, bk + k_boff + 2u + (kd & 31u), kLoad);
      } else {
        w.ksc = 0, w.kq = 0;
      }
      if (vr_rel < rem) {
        w.vsc = *(const uint16_t*) (bv + v_boff);
        __builtin_memcpy(&w.vq, bv + v_boff + 2u + (vd & 31u), kLoad);
      } else {
        w.vsc = 0, w.vq = 0;
      }
    }
  };
  auto store_t = [&](const SpanRaw1& w, _Float16* ks, _Float16* vt) {
    const uint32_t tid = threadIdx.x & (kSpanFetch - 1u), h = (threadIdx.x >> 8) * kTile;
    const uint32_t kr = h + (tid >> 4), kd = (tid & 15u) * kLoad;
    const uint32_t vr = h + (tid & 15u), vd = (tid >> 4) * kLoad;
    const uint32_t dk = osmos_f16_splat(w.ksc), dv = osmos_f16_splat(w.vsc);
    uint32_t k0w, k1w, k2w, k3w;
    osmos_q8_dequant4_u32((uint32_t) w.kq, dk, k0w, k1w);
    osmos_q8_dequant4_u32((uint32_t) (w.kq >> 32), dk, k2w, k3w);
    *(uint4*) (ks + kr * kRowLds + kd) = make_uint4(k0w, k1w, k2w, k3w);
    uint32_t v0, v1, v2, v3;
    osmos_q8_dequant4_u32((uint32_t) w.vq, dv, v0, v1);
    osmos_q8_dequant4_u32((uint32_t) (w.vq >> 32), dv, v2, v3);
    const uint32_t odd = tid & 1u;
    const uint32_t sel = odd ? 0x07060302u : 0x05040100u;
    auto pair_v = [&](uint32_t v) -> uint32_t {
      const uint32_t oth = osmos_xor1_u32(v);
      return odd ? osmos_perm(v, oth, sel) : osmos_perm(oth, v, sel);
    };
    const uint32_t p0 = pair_v(v0), p1 = pair_v(v1), p2 = pair_v(v2), p3 = pair_v(v3);
    uint16_t* vp = (uint16_t*) vt + (vd + odd) * kSpanKeyLds + (vr & ~1u);
    *(uint32_t*) (vp + 0 * kSpanKeyLds) = p0;
    *(uint32_t*) (vp + 2 * kSpanKeyLds) = p1;
    *(uint32_t*) (vp + 4 * kSpanKeyLds) = p2;
    *(uint32_t*) (vp + 6 * kSpanKeyLds) = p3;
  };
  float m = -INFINITY, l = 0.0f;
  f8 o[kCols] = {};
  int cur = 0;
  SpanRaw1 raw;
  {
    SpanRaw1 r0;
    fetch_t(r0, k0);
    store_t(r0, smem.kv.ks[0], smem.kv.vt[0]);
    __syncthreads();
    if (k0 + kSpanKeys < k1) fetch_t(raw, k0 + kSpanKeys);
  }
  for (uint32_t kb = k0; kb < k1; kb += kSpanKeys) {
    const bool has_nxt = kb + kSpanKeys < k1;
    const _Float16* ks = smem.kv.ks[cur];
    _Float16* vt = smem.kv.vt[cur];
    const uint32_t last = kb + kSpanKeys - 1;
    // a wave owns one token (one lim), so its scores, softmax and pb[0..1] depend only on K and its causal mask -
    // computed once before any diagonal V-zeroing pass so s0/s1/mx die before PV WMMAs
    osmos_fb pb0, pb1;
    float alpha = 1.0f;
    if (lim >= (int32_t) kb) {
      f8 s0 = {}, s1 = {};
#pragma unroll
      for (int g = 0; g < kHead / kTile; g++) {
        s0 = osmos_mma(osmos_load_a(ks + g * kTile, kRowLds), qa[g], s0);
        s1 = osmos_mma(osmos_load_a(ks + kTile * kRowLds + g * kTile, kRowLds), qa[g], s1);
      }
      // max on unscaled scores (scale > 0), then fmaf(s, scale, -mn) avoids 16 separate v_mul_f32 + 16 v_sub_f32
      float mx = -INFINITY;
      if (lim >= (int32_t) last) {
#pragma unroll
        for (int j = 0; j < 8; j++) mx = fmaxf(mx, fmaxf(s0[j], s1[j]));
      } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int32_t key = (int32_t) (kb + 2 * j + hf);
          s0[j] = key <= lim ? s0[j] : -INFINITY;
          s1[j] = key + kTile <= lim ? s1[j] : -INFINITY;
          mx = fmaxf(mx, fmaxf(s0[j], s1[j]));
        }
      }
      mx = fmaxf(mx, span_other_half(mx));
      const float mn = fmaxf(m, mx * scale);
      const bool none = mn == -INFINITY;
      const bool all_ok = __all(!none);
      alpha = none ? 1.0f : osmos_exp2f(m - mn);
      const float neg_mn = -mn;
      float sum = 0.0f;
      typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
      const uint32_t sel0 = hf ? 0x01000504u : 0x05040100u, sel1 = hf ? 0x03020706u : 0x07060302u;
      auto pack_p = [&](const f8& sv) -> osmos_fb {
        u32x8 pw;
        uint32_t own[4];
        if (all_ok) {
#pragma unroll
          for (int j = 0; j < 8; j += 2) {
            const float a = osmos_exp2f(fmaf(sv[j], scale, neg_mn));
            const float b = osmos_exp2f(fmaf(sv[j + 1], scale, neg_mn));
            sum += a, sum += b;
            own[j / 2] = osmos_cvt_pkrtz_u32(a, b);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; j += 2) {
            const float a = none ? 0.0f : osmos_exp2f(fmaf(sv[j], scale, neg_mn));
            const float b = none ? 0.0f : osmos_exp2f(fmaf(sv[j + 1], scale, neg_mn));
            sum += a, sum += b;
            own[j / 2] = osmos_cvt_pkrtz_u32(a, b);
          }
        }
#pragma unroll
        for (int w = 0; w < 4; w++) {
          const uint32_t oth = span_other_half_u(own[w]);
          pw[2 * w] = osmos_perm(oth, own[w], sel0);
          pw[2 * w + 1] = osmos_perm(oth, own[w], sel1);
        }
        return __builtin_bit_cast(osmos_fb, pw);
      };
      pb0 = pack_p(s0);
      pb1 = pack_p(s1);
      sum += span_other_half(sum);
      l = l * alpha + sum, m = mn;
    }
    const bool diag = last > first;
    int32_t p = (int32_t) (top < last ? top : last - 1) + 1;
    for (bool pass0 = true;; pass0 = false) {
      if (!pass0) {
        if (--p < (int32_t) kb || p < (int32_t) first) break;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < (uint32_t) kHead * kSpanKeys; i += W * 32) {
          const uint32_t d = i / kSpanKeys, k = i % kSpanKeys;
          if (kb + k > (uint32_t) p) vt[d * kSpanKeyLds + k] = (_Float16) 0.0f;
        }
        __syncthreads();
      }
      if (pass0 ? (lim >= (int32_t) last) : (lim == p)) {
        // Hoist wave-uniform rescale branch with scalar element loop to prevent LLVM if-conversion & 8-VGPR splat
        if (osmos_readfirstlane((int) __any(alpha != 1.0f))) {
#pragma unroll
          for (int c = 0; c < kCols; c++) {
#pragma unroll
            for (int j = 0; j < 8; j++) o[c][j] = o[c][j] * alpha;
          }
        }
        // Split PV into two independent passes (pb0 across all c, then pb1) to avoid back-to-back WMMA RAW stalls
#pragma unroll
        for (int c = 0; c < kCols; c++)
          o[c] = osmos_mma(osmos_load_a(vt + c * kTile * kSpanKeyLds, kSpanKeyLds), pb0, o[c]);
#pragma unroll
        for (int c = 0; c < kCols; c++)
          o[c] = osmos_mma(osmos_load_a(vt + c * kTile * kSpanKeyLds + kTile, kSpanKeyLds), pb1, o[c]);
      }
      if (!diag) break;
    }
    if (has_nxt) {
      store_t(raw, smem.kv.ks[cur ^ 1], smem.kv.vt[cur ^ 1]);
      __syncthreads();
      cur ^= 1;
      if (kb + 2 * kSpanKeys < k1) fetch_t(raw, kb + 2 * kSpanKeys);
    }
  }
  __syncthreads();  // all waves done reading ks/vt before reusing smem.epi
  if (wave >= nt) return;
  const uint32_t out_h0 = lane >> 2, out_f4 = lane & 3u;
  if constexpr (SINGLE_SPAN) {
    const uint32_t tok = t0 + wave;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) smem.epi[wave][hrow][2 * j + hf] = o[c][j] / l;
      osmos_wave_barrier();
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const uint32_t h = kvh * G + out_h0 + hh * 8;
        const uint64_t th = (uint64_t) tok * heads + h;
        const uint64_t i0 = th * kHead + c * kTile + out_f4 * 4;
        const float4 ov0 = *(const float4*) &smem.epi[wave][out_h0 + hh * 8][out_f4 * 4];
        float4 gv;
        if (gate_span == 1) {
          gv = *(const float4*) (gate + i0);
        } else {
          const float gs = gate[th];
          gv = {gs, gs, gs, gs};
        }
        const float4 ov = {ov0.x * sigmoid(gv.x), ov0.y * sigmoid(gv.y), ov0.z * sigmoid(gv.z), ov0.w * sigmoid(gv.w)};
        if (out) *(float4*) (out + i0) = ov;
        if (side.x16)
          mm::x16_put4((_Float16*) side.x16, side.row0 + tok, h * kHead + c * kTile + out_f4 * 4, side.cols, ov,
                       side.overflow);
      }
      osmos_wave_barrier();
    }
  } else {
    const uint64_t base = ((uint64_t) sp * kv_heads + kvh) * n_tok * G;
    const uint64_t r0 = (uint64_t) (t0 + wave) * G;
    if (!hf) ml[(base + r0 + hrow) * 2] = m * 0.6931471805599453f, ml[(base + r0 + hrow) * 2 + 1] = l;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) smem.epi[wave][hrow][2 * j + hf] = o[c][j];
      osmos_wave_barrier();
      *(float4*) (po + (base + r0 + out_h0) * kHead + c * kTile + out_f4 * 4) =
          *(const float4*) &smem.epi[wave][out_h0][out_f4 * 4];
      *(float4*) (po + (base + r0 + out_h0 + 8) * kHead + c * kTile + out_f4 * 4) =
          *(const float4*) &smem.epi[wave][out_h0 + 8][out_f4 * 4];
      osmos_wave_barrier();
    }
  }
}

// a (token, head)'s spans merged in order (fa_merge_kernel's, by span)
template <int HD>
__global__ __launch_bounds__(HD) void span_merge_kernel(const float* ml, const float* po, const float* gate,
                                                        uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                                                        uint32_t pos0, uint32_t t0, uint32_t gate_span, float* out,
                                                        Q4xX16 side) {
  const uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x, G = heads / kv_heads;
  const uint32_t rows = n_tok * G, R = t * G + h % G, kvh = h / G, last = (pos0 + t) / span_len(G);
  float mx = -INFINITY;
  for (uint32_t c = 0; c <= last; c++) mx = fmaxf(mx, ml[(((uint64_t) c * kv_heads + kvh) * rows + R) * 2]);
  float sum = 0.0f, acc = 0.0f;
  for (uint32_t c = 0; c <= last; c++) {
    const uint64_t at = ((uint64_t) c * kv_heads + kvh) * rows + R;
    const float mc = ml[at * 2];
    const float w = mc == -INFINITY ? 0.0f : expf(mc - mx);
    sum += ml[at * 2 + 1] * w, acc += po[at * HD + d] * w;
  }
  const uint64_t i = ((uint64_t) t * heads + h) * HD + d;
  const float val = acc / sum * sigmoid(gate[i / gate_span]);
  if (out) out[i] = val;
  x16_side(side, i + (uint64_t) t0 * heads * HD, val);
}

// Zero-division multi-wave float4 span_merge for HD == 128 (3D grid: (G/W, kv_heads, n_tok); 1 wave = 1 head, 4
// floats/lane -> zero LDS, zero barriers, 4-way pipelined float4 po reads, ~98% DRAM peak, 0-ULP identical).
template <int W>
__global__ __launch_bounds__(W * 32) void span_merge_wide_kernel(
    const float* __restrict__ ml, const float* __restrict__ po, const float* __restrict__ gate, uint32_t n_tok,
    uint32_t heads, uint32_t kv_heads, uint32_t G, uint32_t pos0, uint32_t t0, uint32_t gate_span,
    float* __restrict__ out, Q4xX16 side) {
  constexpr int HD = Q4X_QK_HEAD_NARROW;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t g = blockIdx.x * W + wave;
  if (g >= G) return;
  const uint32_t kvh = blockIdx.y, t = blockIdx.z;
  const uint32_t h = kvh * G + g;
  const uint32_t rows = n_tok * G, R = t * G + g, last = (pos0 + t) / span_len(G);
  const uint64_t stride = (uint64_t) kv_heads * rows;
  const uint64_t base = (uint64_t) kvh * rows + R;
  float mx = -INFINITY;
  for (uint32_t c = lane; c <= last; c += 32) mx = fmaxf(mx, ml[(base + (uint64_t) c * stride) * 2]);
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, osmos_shfl_xor_f(mx, off));
  float sum = 0.0f;
  float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  const float4* po4 = (const float4*) (po + base * HD) + lane;
  const uint64_t po4_stride = stride * (HD / 4);
  for (uint32_t c0 = 0; c0 <= last; c0 += 32) {
    const uint32_t cnt = (last - c0 + 1) < 32 ? (last - c0 + 1) : 32;
    float my_w = 0.0f, my_l = 0.0f;
    if (lane < cnt) {
      const uint64_t at = base + (uint64_t) (c0 + lane) * stride;
      const float mc = ml[at * 2];
      my_w = mc == -INFINITY ? 0.0f : expf(mc - mx);
      my_l = ml[at * 2 + 1];
    }
    uint32_t k = 0;
    for (; k + 4 <= cnt; k += 4) {
      const float w0 = osmos_shfl_f(my_w, (int) (k + 0)), w1 = osmos_shfl_f(my_w, (int) (k + 1));
      const float w2 = osmos_shfl_f(my_w, (int) (k + 2)), w3 = osmos_shfl_f(my_w, (int) (k + 3));
      const float l0 = osmos_shfl_f(my_l, (int) (k + 0)), l1 = osmos_shfl_f(my_l, (int) (k + 1));
      const float l2 = osmos_shfl_f(my_l, (int) (k + 2)), l3 = osmos_shfl_f(my_l, (int) (k + 3));
      const float4 p0 = po4[(uint64_t) (c0 + k + 0) * po4_stride];
      const float4 p1 = po4[(uint64_t) (c0 + k + 1) * po4_stride];
      const float4 p2 = po4[(uint64_t) (c0 + k + 2) * po4_stride];
      const float4 p3 = po4[(uint64_t) (c0 + k + 3) * po4_stride];
      sum += l0 * w0;
      sum += l1 * w1;
      sum += l2 * w2;
      sum += l3 * w3;
      acc.x += p0.x * w0;
      acc.y += p0.y * w0;
      acc.z += p0.z * w0;
      acc.w += p0.w * w0;
      acc.x += p1.x * w1;
      acc.y += p1.y * w1;
      acc.z += p1.z * w1;
      acc.w += p1.w * w1;
      acc.x += p2.x * w2;
      acc.y += p2.y * w2;
      acc.z += p2.z * w2;
      acc.w += p2.w * w2;
      acc.x += p3.x * w3;
      acc.y += p3.y * w3;
      acc.z += p3.z * w3;
      acc.w += p3.w * w3;
    }
    if (k + 2 <= cnt) {
      const float w0 = osmos_shfl_f(my_w, (int) (k + 0)), w1 = osmos_shfl_f(my_w, (int) (k + 1));
      const float l0 = osmos_shfl_f(my_l, (int) (k + 0)), l1 = osmos_shfl_f(my_l, (int) (k + 1));
      const float4 p0 = po4[(uint64_t) (c0 + k + 0) * po4_stride];
      const float4 p1 = po4[(uint64_t) (c0 + k + 1) * po4_stride];
      sum += l0 * w0;
      sum += l1 * w1;
      acc.x += p0.x * w0;
      acc.y += p0.y * w0;
      acc.z += p0.z * w0;
      acc.w += p0.w * w0;
      acc.x += p1.x * w1;
      acc.y += p1.y * w1;
      acc.z += p1.z * w1;
      acc.w += p1.w * w1;
      k += 2;
    }
    if (k < cnt) {
      const float wk = osmos_shfl_f(my_w, (int) k), lk = osmos_shfl_f(my_l, (int) k);
      const float4 pk = po4[(uint64_t) (c0 + k) * po4_stride];
      sum += lk * wk;
      acc.x += pk.x * wk;
      acc.y += pk.y * wk;
      acc.z += pk.z * wk;
      acc.w += pk.w * wk;
    }
  }
  const uint64_t th = (uint64_t) t * heads + h;
  const uint64_t i0 = th * HD + lane * 4;
  float4 gv;
  if (gate_span == 1) {
    gv = *(const float4*) (gate + i0);
  } else {
    const float gs = gate[th];
    gv = {gs, gs, gs, gs};
  }
  const float4 ov = {acc.x / sum * sigmoid(gv.x), acc.y / sum * sigmoid(gv.y), acc.z / sum * sigmoid(gv.z),
                     acc.w / sum * sigmoid(gv.w)};
  if (out) *(float4*) (out + i0) = ov;
  if (side.x16)
    mm::x16_put4((_Float16*) side.x16, side.row0 + t0 + t, h * HD + lane * 4, side.cols, ov, side.overflow);
}
#endif  // !defined(__CUDACC__)

// a prompt's sparse reads (q4x_attn_lists): a block one wave, a token's KV head, its list's entries 16 a tile in order
// with one running (max, sum, O) - K's B operands straight from the cache (a lane a key's 16 dims a k-step: one load),
// V^T through LDS; a tile's next K and V fetched while its softmax and P V run. entries past the list loaded as
// zeros: a token's bits its list's alone
constexpr int kListGqa = 4;  // a KV head's query heads at most (LFM3's 4)
#if defined(__CUDACC__)
constexpr int kListVBlocks = Q4X_QK_HEAD_NARROW / Q4X_KV_BLOCK / 2;  // a lane's V blocks: its key's half of the dims

struct ListRaw {
  uint64_t kq[Q4X_QK_HEAD_NARROW / kTile][2];  // a k-step's 16 int8s of the lane's key
  _Float16 ksc[Q4X_QK_HEAD_NARROW / Q4X_KV_BLOCK];
  uint64_t vq[kListVBlocks][Q4X_KV_BLOCK / 8];  // the lane's key's V, its half (lane / 16) of the dims
  _Float16 vsc[kListVBlocks];
};

__device__ inline void list_fetch(ListRaw& w, const uint8_t* kc, const uint8_t* vc, uint64_t row, uint32_t kvh,
                                  const uint32_t* list, uint32_t kb, uint32_t len, const int32_t* pages,
                                  uint32_t page_shift) {
  constexpr int HD = Q4X_QK_HEAD_NARROW, kBlocks = HD / Q4X_KV_BLOCK;
  const uint32_t lane = threadIdx.x % 32, e = kb + lane % 16;
  const uint32_t lp = e < len ? list[e] : 0u;
  const uint64_t prow = (e < len && pages)
                            ? (((uint64_t) (uint32_t) pages[lp >> page_shift] << page_shift) +
                               (lp & ((1u << page_shift) - 1u)))
                            : (uint64_t) lp;
  const uint8_t* kr = kc + prow * row + kvh * kBlocks * Q4X_KV_BLOCK_BYTES;
#pragma unroll
  for (int b = 0; b < kBlocks; b++) {
    w.ksc[b] = e < len ? *(const _Float16*) (kr + b * Q4X_KV_BLOCK_BYTES) : (_Float16) 0.0f;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint64_t x[2] = {0, 0};
      if (e < len) __builtin_memcpy(x, kr + b * Q4X_KV_BLOCK_BYTES + 2 + h * kTile, kTile);
      w.kq[2 * b + h][0] = x[0], w.kq[2 * b + h][1] = x[1];
    }
  }
  const uint8_t* vr = vc + prow * row + (kvh * kBlocks + lane / 16 * kListVBlocks) * Q4X_KV_BLOCK_BYTES;
#pragma unroll
  for (int b = 0; b < kListVBlocks; b++) {
    w.vsc[b] = e < len ? *(const _Float16*) (vr + b * Q4X_KV_BLOCK_BYTES) : (_Float16) 0.0f;
    uint64_t x[Q4X_KV_BLOCK / 8] = {};
    if (e < len) __builtin_memcpy(x, vr + b * Q4X_KV_BLOCK_BYTES + 2, Q4X_KV_BLOCK);
#pragma unroll
    for (int i = 0; i < Q4X_KV_BLOCK / 8; i++) w.vq[b][i] = x[i];
  }
}

__global__ __launch_bounds__(32) void fa_list_kernel(const float* q, const uint8_t* kc, const uint8_t* vc,
                                                     uint32_t heads, uint32_t kv_heads, const uint32_t* lists,
                                                     const int32_t* counts, uint32_t stride, const int32_t* pages,
                                                     uint32_t page_shift, const float* gate, uint32_t gate_span,
                                                     float scale, float* out, Q4xX16 side) {
  constexpr int HD = Q4X_QK_HEAD_NARROW, kLds = kRowLds<HD>, kCols = HD / kTile;
  __shared__ __attribute__((aligned(32))) _Float16 qs[kTile * kLds], vt[HD * kKeyLds], ps[kTile * kKeyLds];
#if defined(__CUDACC__)
  __shared__ __attribute__((aligned(32))) _Float16 ks_c[kTile * kKeyLds];
#endif
  const uint32_t t = blockIdx.x, kvh = blockIdx.y, G = heads / kv_heads, lane = threadIdx.x % 32;
  const int32_t cnt_i = counts[t];
  const uint32_t len = cnt_i > 0 ? ((uint32_t) cnt_i < stride ? (uint32_t) cnt_i : stride) : 0u;
  const uint32_t* list = lists + (uint64_t) t * stride;
  const uint64_t row = (uint64_t) kv_heads * HD / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  for (uint32_t i = lane; i < kTile * HD; i += 32) {  // the KV head's query rows, f16 (past G zero)
    const uint32_t r = i / HD, d = i % HD;
    qs[r * kLds + d] = (_Float16) (r < G ? q[((uint64_t) t * heads + kvh * G + r) * HD + d] : 0.0f);
  }
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int r = 0; r < osmos_slots; r++) m[r] = -INFINITY, l[r] = 0.0f;
  f8 o[kCols] = {};
  ListRaw raw;
  list_fetch(raw, kc, vc, row, kvh, list, 0, len, pages, page_shift);
  osmos_wave_barrier();
  for (uint32_t kb = 0; kb < len; kb += kTile) {
    f8 sacc = {};
#pragma unroll
    for (int g = 0; g < HD / kTile; g++) {  // K's operand: its int8s times their block's scale, exact in F32, to f16
      const float sk = (float) raw.ksc[g / 2];
#if !defined(__CUDACC__)
      osmos_fb kf;
#pragma unroll
      for (int e = 0; e < kTile; e++) kf[e] = (_Float16) (sk * (float) (int8_t) (raw.kq[g][e / 8] >> (8 * (e % 8))));
      sacc = osmos_mma(osmos_load_a(qs + g * kTile, kLds), kf, sacc);
#else
      if (lane < kTile) {
#pragma unroll
        for (int e = 0; e < kTile; e++)
          ks_c[lane * kKeyLds + e] = (_Float16) (sk * (float) (int8_t) (raw.kq[g][e / 8] >> (8 * (e % 8))));
      }
      osmos_wave_barrier();
      sacc = osmos_mma(osmos_load_a(qs + g * kTile, kLds), osmos_load_b_s(ks_c, kKeyLds), sacc);
      osmos_wave_barrier();
#endif
    }
#pragma unroll
    for (int b = 0; b < kListVBlocks; b++) {  // V^T, f16: the lane's key's column, its half of the dims
      const float sv = (float) raw.vsc[b];
      const uint32_t d0 = (lane / 16 * kListVBlocks + b) * Q4X_KV_BLOCK;
#pragma unroll
      for (int j = 0; j < Q4X_KV_BLOCK; j++)
        vt[(d0 + j) * kKeyLds + lane % 16] = (_Float16) (sv * (float) (int8_t) (raw.vq[b][j / 8] >> (8 * (j % 8))));
    }
    if (kb + kTile < len) list_fetch(raw, kc, vc, row, kvh, list, kb + kTile, len, pages, page_shift);  // the next tile's, in flight
    float sv[8], alpha[osmos_slots];
#pragma unroll
    for (int j = 0; j < 8; j++) sv[j] = kb + osmos_acc_col(j) < len ? sacc[j] * scale : -INFINITY;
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
          ps[osmos_acc_row(j) * kKeyLds + osmos_acc_col(j)] = (_Float16) pv;
        }
      alpha[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
      l[r] = l[r] * alpha[r] + osmos_row_sum(sum), m[r] = mn;
    }
    osmos_wave_barrier();
    const osmos_fa pa = osmos_load_a(ps, kKeyLds);
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) o[c][j] *= alpha[osmos_slot(j)];
      o[c] = osmos_mma(pa, osmos_load_b_s(vt + c * kTile * kKeyLds, kKeyLds), o[c]);
    }
    osmos_wave_barrier();
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t r = osmos_acc_row(j);
    if (r >= G) continue;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
      const uint32_t col = (uint32_t) c * kTile + (uint32_t) osmos_acc_col(j);
      const uint64_t at = ((uint64_t) t * heads + kvh * G + r) * HD + col;
      const float lv = l[osmos_slot(j)];
      const float val = lv > 0.0f ? o[c][j] / lv * sigmoid(gate[at / gate_span]) : 0.0f;
      if (out) out[at] = val;
      if (side.x16)
        mm::x16_put((_Float16*) side.x16, side.row0 + t, (kvh * G + r) * HD + col, side.cols, val, side.overflow);
    }
  }
}
#endif  // defined(__CUDACC__)

// the scratch's floats (q4x_attn_scratch's, q4x_attn_scratch_dim's): a piece of the chunk path's pairs at the
// context's end - a head of 128's span path's too, the larger
inline uint64_t chunk_floats(uint32_t heads, uint32_t max_ctx, uint32_t dim = kHead) {
  const uint64_t chunks = ((uint64_t) max_ctx + kChunk - 1) / kChunk,
                 pairs = chunks < kPieceChunks ? kPieceChunks : chunks;
  return pairs * heads * (dim + 2);  // a piece of at least one token at the context's end
}
// the span path's pairs: a piece of a group's tokens (its least) at the context's end, or the chunk path's
inline uint64_t span_pairs(uint32_t heads, uint32_t kv_heads, uint64_t end) {
  const uint64_t span = span_len(heads / kv_heads), chunks = (end + kChunk - 1) / kChunk, spans = (end + span - 1) / span;
  const uint64_t tt = (uint64_t) span_waves(heads / kv_heads) * kTile / (heads / kv_heads), least = tt * spans;
  const uint64_t pairs = chunks < kPieceChunks ? kPieceChunks : chunks;
  return pairs > least ? pairs : least;
}

inline uint64_t scratch_floats(uint32_t heads, uint32_t kv_heads, uint32_t dim, uint32_t max_ctx) {
  if (dim != Q4X_QK_HEAD_NARROW || !kv_heads || heads % kv_heads) return chunk_floats(heads, max_ctx, dim);
  const uint64_t a = span_pairs(heads, kv_heads, max_ctx) * heads * (dim + 2), b = chunk_floats(heads, max_ctx, dim);
  return a > b ? a : b;
}

// 4-wave D-split QSA attention for HD == Q4X_HEAD_DIM (256): each of the 4 waves owns 64 dims (2 Q8_0 blocks) for both
// QK^T and P V, so every wave does matrix work on every 32-key step; Q and K stay in registers (no Q/K/P LDS), V uses
// per-wave LDS (zero cross-wave barrier for V), and double-buffered partial-score LDS needs 1 __syncthreads() per 32
// keys (8x fewer barriers than fa_body). Prompt steps (n_tok * kv_heads >= 32) run SINGLE_PASS with zero ml/po DRAM
// scratch and zero merge launch, folding 128-key chunks online in registers; decode/verify (SPLIT_CHUNK / run_many)
// runs the exact same per-chunk body across chunk blocks and folds with the exact same online recurrence -> 0-ULP
// batch-invariant (prompt == pieces == 1-token decode == run_many, dense == all-picked, paged == contiguous).
constexpr int kD4Waves = 4, kD4Step = 32, kD4VtStride = 16;
static_assert(kChunk % kD4Step == 0 && Q4X_HEAD_DIM == kD4Waves * 64, "128-key chunks; 64 dims/wave at HD=256");

#if !defined(__CUDACC__)
typedef uint32_t d4_u32x8 __attribute__((ext_vector_type(8)));

__device__ inline void d4_load_blk(const uint8_t* cache_h, uint32_t pr, uint64_t row, uint64_t q[4], uint16_t& sc) {
  if (pr != 0xffffffffu) {
    const uint8_t* p = cache_h + (uint64_t) pr * row;
    sc = *(const uint16_t*) p;
    __builtin_memcpy(q, p + 2, 32);
  } else {
    sc = 0, q[0] = 0, q[1] = 0, q[2] = 0, q[3] = 0;
  }
}

__device__ inline d4_u32x8 d4_dequant16(uint64_t q0, uint64_t q1, uint32_t d2) {
  uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
  osmos_q8_dequant4_u32((uint32_t) q0, d2, w0, w1);
  osmos_q8_dequant4_u32((uint32_t) (q0 >> 32), d2, w2, w3);
  osmos_q8_dequant4_u32((uint32_t) q1, d2, w4, w5);
  osmos_q8_dequant4_u32((uint32_t) (q1 >> 32), d2, w6, w7);
  return d4_u32x8{w0, w1, w2, w3, w4, w5, w6, w7};
}

__device__ inline osmos_f8 d4_qk16(const uint64_t kq[4], uint16_t ksc, const osmos_h16 qa[4], uint32_t hf) {
  const uint32_t d2 = osmos_f16_splat(ksc);
  osmos_f8 s = {};
  {
    const d4_u32x8 own = d4_dequant16(kq[0], kq[1], d2);
    d4_u32x8 oth;
#pragma unroll
    for (int i = 0; i < 8; i++) oth[i] = osmos_other_half_u(own[i]);
    s = osmos_wmma_f16(__builtin_bit_cast(osmos_h16, hf ? oth : own), qa[0], s);
    s = osmos_wmma_f16(__builtin_bit_cast(osmos_h16, hf ? own : oth), qa[2], s);
  }
  {
    const d4_u32x8 own = d4_dequant16(kq[2], kq[3], d2);
    d4_u32x8 oth;
#pragma unroll
    for (int i = 0; i < 8; i++) oth[i] = osmos_other_half_u(own[i]);
    s = osmos_wmma_f16(__builtin_bit_cast(osmos_h16, hf ? oth : own), qa[1], s);
    s = osmos_wmma_f16(__builtin_bit_cast(osmos_h16, hf ? own : oth), qa[3], s);
  }
  return s;
}

__device__ inline void d4_store_vt16(const uint64_t vq[4], uint16_t vsc, _Float16* vtw, uint32_t hf, uint32_t hrow) {
  const uint32_t d2 = osmos_f16_splat(vsc);
  const uint32_t odd = hrow & 1u, col2 = hrow & ~1u;
  const uint32_t sel = odd ? 0x07060302u : 0x05040100u;
  const uint32_t d_base = hf * 32u;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    uint32_t w0, w1, w2, w3;
    osmos_q8_dequant4_u32((uint32_t) vq[q], d2, w0, w1);
    osmos_q8_dequant4_u32((uint32_t) (vq[q] >> 32), d2, w2, w3);
    auto pair_v = [&](uint32_t v) -> uint32_t {
      const uint32_t oth = osmos_xor1_u32(v);
      return odd ? osmos_perm(v, oth, sel) : osmos_perm(oth, v, sel);
    };
    const uint32_t p0 = pair_v(w0), p1 = pair_v(w1), p2 = pair_v(w2), p3 = pair_v(w3);
    // Stride 16 halfs = 8 banks: hf=1 writes (+2,+0,+6,+4) while hf=0 writes (+0,+2,+4,+6) -> 32 distinct banks (0 conflicts)
    uint16_t* vp = (uint16_t*) vtw + (d_base + (uint32_t) q * 8u + odd) * kD4VtStride + col2;
    if (!hf) {
      *(uint32_t*) (vp + 0 * kD4VtStride) = p0;
      *(uint32_t*) (vp + 2 * kD4VtStride) = p1;
      *(uint32_t*) (vp + 4 * kD4VtStride) = p2;
      *(uint32_t*) (vp + 6 * kD4VtStride) = p3;
    } else {
      *(uint32_t*) (vp + 2 * kD4VtStride) = p1;
      *(uint32_t*) (vp + 0 * kD4VtStride) = p0;
      *(uint32_t*) (vp + 6 * kD4VtStride) = p3;
      *(uint32_t*) (vp + 4 * kD4VtStride) = p2;
    }
  }
}

__device__ inline osmos_h16 d4_load_vt16(const _Float16* vtw, uint32_t row_idx) {
  const uint4* r16 = (const uint4*) (vtw + row_idx * kD4VtStride);
  const uint4 a0 = r16[0], a1 = r16[1];
  const d4_u32x8 av = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  return __builtin_bit_cast(osmos_h16, av);
}

template <int G_MAX, bool SINGLE_PASS>
__device__ inline void fa256_d4_body(const float* __restrict__ q_tok, const uint8_t* __restrict__ kc,
                                     const uint8_t* __restrict__ vc, uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                                     const Keys& keys, uint32_t t, uint32_t kvh, uint32_t chunk, float scale,
                                     float* __restrict__ ml, float* __restrict__ po, const float* __restrict__ gate_tok,
                                     uint32_t gate_span, float* __restrict__ out_tok, Q4xX16 side, uint32_t x16_row) {
  constexpr int HD = Q4X_HEAD_DIM;
  constexpr int kSLanes = G_MAX * 2;
  __shared__ __attribute__((aligned(32))) union {
    struct {
      float s[2][kD4Waves][16][kSLanes];         // 8 KB (G_MAX=8) or 16 KB (G_MAX=16)
      _Float16 vt[kD4Waves][64][kD4VtStride];    // 8 KB (4 waves x 64 dims x 16 halfs, 0 bank conflicts)
    } work;
    float epi[kD4Waves][G_MAX][16];
  } smem;

  const uint32_t G = heads / kv_heads;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t d0 = wave * 64u;
  const uint32_t s_idx = hf * (uint32_t) G_MAX + hrow;
  const uint64_t row = (uint64_t) kv_heads * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t half_blk_off = (uint64_t) (wave * 2u + hf) * Q4X_KV_BLOCK_BYTES;
  const uint8_t* kc_h = kc + kvh_off + half_blk_off;
  const uint8_t* vc_h = vc + kvh_off + half_blk_off;
  const float scale_log2 = scale * 1.4426950408889634f;
  const uint32_t sel0 = hf ? 0x01000504u : 0x05040100u, sel1 = hf ? 0x03020706u : 0x07060302u;

  // Load wave's 64 dims of Q into registers (both halves identical for WMMA B operand)
  osmos_h16 qa[4] = {};
  if (hrow < G) {
    const float* qr = q_tok + ((uint64_t) (kvh * G + hrow) * HD + d0);
#pragma unroll
    for (int g = 0; g < 4; g++) {
      const float* p = qr + g * 16;
      qa[g] = {(_Float16) p[0],  (_Float16) p[1],  (_Float16) p[2],  (_Float16) p[3],
               (_Float16) p[4],  (_Float16) p[5],  (_Float16) p[6],  (_Float16) p[7],
               (_Float16) p[8],  (_Float16) p[9],  (_Float16) p[10], (_Float16) p[11],
               (_Float16) p[12], (_Float16) p[13], (_Float16) p[14], (_Float16) p[15]};
    }
  }

  const uint32_t k_start = SINGLE_PASS ? 0u : chunk * kChunk;
  const uint32_t k_end = (uint32_t) osmos_readfirstlane(
      (int) (SINGLE_PASS ? keys.len : (k_start + kChunk < keys.len ? k_start + kChunk : keys.len)));

  auto phys_pair = [&](uint32_t kb, uint32_t& pr0, uint32_t& pr1) {
    const uint32_t e = kb + lane;
    const uint32_t pr = e < k_end ? (uint32_t) keys.row_of(e) : 0xffffffffu;
    const uint32_t oth = osmos_other_half_u(pr);
    pr0 = hf ? oth : pr;
    pr1 = hf ? pr : oth;
  };

  uint64_t kq0[4], kq1[4], vq0[4], vq1[4];
  uint16_t ksc0 = 0, ksc1 = 0, vsc0 = 0, vsc1 = 0;
  {
    uint32_t pr0, pr1;
    phys_pair(k_start, pr0, pr1);
    d4_load_blk(kc_h, pr0, row, kq0, ksc0);
    d4_load_blk(kc_h, pr1, row, kq1, ksc1);
    d4_load_blk(vc_h, pr0, row, vq0, vsc0);
    d4_load_blk(vc_h, pr1, row, vq1, vsc1);
  }

  float m = -INFINITY, l = 0.0f;
  osmos_f8 o[4] = {};
  float m_tot = -INFINITY, l_tot = 0.0f;
  osmos_f8 o_tot[4] = {};
  int cur = 0;

  for (uint32_t kb = k_start; kb < k_end; kb += kD4Step) {
    const bool has_nxt = kb + kD4Step < k_end;
    const uint32_t k_chunk_end = SINGLE_PASS ? (kb / kChunk + 1u) * kChunk : k_end;
    const uint32_t k_lim = k_chunk_end < k_end ? k_chunk_end : k_end;

    // 1) Partial QK^T on wave's 64 dims (no LDS reads!) -> write partial scores into smem.work.s[cur]
    {
      const osmos_f8 s0 = d4_qk16(kq0, ksc0, qa, hf);
      if (hrow < G) {
#pragma unroll
        for (int j = 0; j < 8; j++) smem.work.s[cur][wave][j][s_idx] = s0[j];
      }
    }
    {
      const osmos_f8 s1 = d4_qk16(kq1, ksc1, qa, hf);
      if (hrow < G) {
#pragma unroll
        for (int j = 0; j < 8; j++) smem.work.s[cur][wave][8 + j][s_idx] = s1[j];
      }
    }
    // Prefetch next step's K while waiting on the single cross-wave barrier (1 lookup/lane + permlanex16)
    uint32_t npr = 0xffffffffu;
    if (has_nxt) {
      const uint32_t ne = kb + kD4Step + lane;
      npr = ne < k_end ? (uint32_t) keys.row_of(ne) : 0xffffffffu;
      const uint32_t noth = osmos_other_half_u(npr);
      d4_load_blk(kc_h, hf ? noth : npr, row, kq0, ksc0);
      d4_load_blk(kc_h, hf ? npr : noth, row, kq1, ksc1);
    }
    __syncthreads();  // ONLY barrier per 32 keys!

    // 2) All 4 waves sum partial scores, compute mn/alpha, then interleave pack_p(s0)+PV0 and pack_p(s1)+PV1
    //    so pb0 and pb1 are never simultaneously live (cuts VGPR pressure for 8 waves/SIMD with 0 spills)
    osmos_f8 s0 = {}, s1 = {};
    float alpha = 1.0f, neg_mn = 0.0f, sum = 0.0f;
    bool none = true;
    if (hrow < G) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        s0[j] = (smem.work.s[cur][0][j][s_idx] + smem.work.s[cur][1][j][s_idx]) +
                (smem.work.s[cur][2][j][s_idx] + smem.work.s[cur][3][j][s_idx]);
        s1[j] = (smem.work.s[cur][0][8 + j][s_idx] + smem.work.s[cur][1][8 + j][s_idx]) +
                (smem.work.s[cur][2][8 + j][s_idx] + smem.work.s[cur][3][8 + j][s_idx]);
      }
      float mx = -INFINITY;
      if (kb + kD4Step <= k_lim) {
#pragma unroll
        for (int j = 0; j < 8; j++) mx = fmaxf(mx, fmaxf(s0[j], s1[j]));
      } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint32_t k0_i = kb + 2u * (uint32_t) j + hf;
          if (k0_i >= k_lim) s0[j] = -INFINITY;
          if (k0_i + 16u >= k_lim) s1[j] = -INFINITY;
          mx = fmaxf(mx, fmaxf(s0[j], s1[j]));
        }
      }
      mx = fmaxf(mx, osmos_other_half(mx));
      const float mn = fmaxf(m, mx * scale_log2);
      none = mn == -INFINITY;
      alpha = none ? 1.0f : osmos_exp2f(m - mn);
      neg_mn = -mn;
      m = mn;
    }

    auto pack_p = [&](const osmos_f8& sv) -> osmos_h16 {
      typedef _Float16 h2 __attribute__((ext_vector_type(2)));
      d4_u32x8 pw;
      uint32_t own[4];
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const float a = none ? 0.0f : osmos_exp2f(fmaf(sv[j], scale_log2, neg_mn));
        const float b = none ? 0.0f : osmos_exp2f(fmaf(sv[j + 1], scale_log2, neg_mn));
        sum += a, sum += b;
        own[j / 2] = __builtin_bit_cast(uint32_t, h2{(_Float16) a, (_Float16) b});
      }
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t oth = osmos_other_half_u(own[w]);
        pw[2 * w] = osmos_perm(oth, own[w], sel0);
        pw[2 * w + 1] = osmos_perm(oth, own[w], sel1);
      }
      return __builtin_bit_cast(osmos_h16, pw);
    };

    // 3) Rescale O and run PV for keys 0..15 then 16..31 using per-wave vt LDS (zero __syncthreads()!)
    if (osmos_readfirstlane((int) __any(alpha != 1.0f))) {
#pragma unroll
      for (int c = 0; c < 4; c++)
#pragma unroll
        for (int j = 0; j < 8; j++) o[c][j] = o[c][j] * alpha;
    }
    _Float16* vtw = &smem.work.vt[wave][0][0];
    const uint32_t noth = has_nxt ? osmos_other_half_u(npr) : 0xffffffffu;
    {
      const osmos_h16 pb0 = pack_p(s0);
      d4_store_vt16(vq0, vsc0, vtw, hf, hrow);
      if (has_nxt) d4_load_blk(vc_h, hf ? noth : npr, row, vq0, vsc0);
      osmos_wave_barrier();
#pragma unroll
      for (int c = 0; c < 4; c++) o[c] = osmos_wmma_f16(d4_load_vt16(vtw, (uint32_t) c * 16u + hrow), pb0, o[c]);
      osmos_wave_barrier();
    }
    {
      const osmos_h16 pb1 = pack_p(s1);
      d4_store_vt16(vq1, vsc1, vtw, hf, hrow);
      if (has_nxt) d4_load_blk(vc_h, hf ? npr : noth, row, vq1, vsc1);
      osmos_wave_barrier();
#pragma unroll
      for (int c = 0; c < 4; c++) o[c] = osmos_wmma_f16(d4_load_vt16(vtw, (uint32_t) c * 16u + hrow), pb1, o[c]);
      osmos_wave_barrier();
    }
    if (hrow < G) {
      sum += osmos_other_half(sum);
      l = l * alpha + sum;
    }
    cur ^= 1;

    // 4) In SINGLE_PASS mode, fold each completed 128-key chunk using the exact online recurrence of fa256_merge_val
    if constexpr (SINGLE_PASS) {
      if (kb + kD4Step >= k_lim) {
        if (kb < kChunk) {
          m_tot = m, l_tot = l;
#pragma unroll
          for (int c = 0; c < 4; c++) o_tot[c] = o[c];
        } else if (hrow < G) {
          const float mn = fmaxf(m_tot, m);
          const bool none = mn == -INFINITY;
          const float a0 = none ? 0.0f : osmos_exp2f(m_tot - mn);
          const float a1 = none ? 0.0f : osmos_exp2f(m - mn);
          l_tot = l_tot * a0 + l * a1;
          m_tot = mn;
#pragma unroll
          for (int c = 0; c < 4; c++)
#pragma unroll
            for (int j = 0; j < 8; j++) o_tot[c][j] = o_tot[c][j] * a0 + o[c][j] * a1;
        }
        m = -INFINITY, l = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; c++) o[c] = {};
      }
    }
  }

  // Epilogue: reuse smem.epi for coalesced float4 writes
  __syncthreads();
  const uint32_t out_h0 = lane >> 2, out_f4 = lane & 3u;
  if constexpr (SINGLE_PASS) {
#pragma unroll
    for (int c = 0; c < 4; c++) {
      if (hrow < G) {
#pragma unroll
        for (int j = 0; j < 8; j++) smem.epi[wave][hrow][2 * j + hf] = l_tot == 0.0f ? 0.0f : o_tot[c][j] / l_tot;
      }
      osmos_wave_barrier();
#pragma unroll
      for (int hh = 0; hh < G_MAX / 8; hh++) {
        const uint32_t hl = out_h0 + (uint32_t) hh * 8u;
        if (hl < G) {
          const uint32_t h = kvh * G + hl;
          const uint64_t i0 = (uint64_t) h * HD + d0 + (uint32_t) c * 16u + out_f4 * 4u;
          const float4 ov0 = *(const float4*) &smem.epi[wave][hl][out_f4 * 4u];
          float4 gv;
          if (gate_span == 1u) {
            gv = *(const float4*) (gate_tok + i0);
          } else {
            const float gs = gate_tok[h];
            gv = {gs, gs, gs, gs};
          }
          const float4 ov = {ov0.x * sigmoid(gv.x), ov0.y * sigmoid(gv.y), ov0.z * sigmoid(gv.z),
                             ov0.w * sigmoid(gv.w)};
          if (out_tok) *(float4*) (out_tok + i0) = ov;
          if (side.x16) mm::x16_put4((_Float16*) side.x16, x16_row, (uint32_t) i0, side.cols, ov, side.overflow);
        }
      }
      osmos_wave_barrier();
    }
  } else {
    const uint64_t base = ((uint64_t) chunk * kv_heads + kvh) * n_tok * G;
    if (wave == 0u && !hf && hrow < G)
      ml[(base + (uint64_t) t * G + hrow) * 2] = m, ml[(base + (uint64_t) t * G + hrow) * 2 + 1] = l;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      if (hrow < G) {
#pragma unroll
        for (int j = 0; j < 8; j++) smem.epi[wave][hrow][2 * j + hf] = o[c][j];
      }
      osmos_wave_barrier();
#pragma unroll
      for (int hh = 0; hh < G_MAX / 8; hh++) {
        const uint32_t hl = out_h0 + (uint32_t) hh * 8u;
        if (hl < G) {
          float* dst = po + (base + (uint64_t) t * G + hl) * HD + d0 + (uint32_t) c * 16u + out_f4 * 4u;
          const float4 ov0 = *(const float4*) &smem.epi[wave][hl][out_f4 * 4u];
          dst[0] = ov0.x, dst[1] = ov0.y, dst[2] = ov0.z, dst[3] = ov0.w;
        }
      }
      osmos_wave_barrier();
    }
  }
}

// 2-token packed dense causal variant of fa256_d4_body for G <= 8: packs token 2*bx into WMMA columns 0..7 and token
// 2*bx+1 into columns 8..15, sharing 100% of K/V loads, dequants, V^T transposes, and QK/PV WMMAs across both tokens
// at 0 extra VGPRs and exact 0-ULP chunk-folded output.
__global__ __launch_bounds__(kD4Waves * 32) void fa256_d4_dense2_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, uint32_t n_tok,
    uint32_t heads, uint32_t kv_heads, uint32_t pos0, const int32_t* __restrict__ pages, uint32_t page_shift,
    float scale, const float* __restrict__ gate, uint32_t gate_span, float* __restrict__ out, Q4xX16 side) {
  constexpr int HD = Q4X_HEAD_DIM;
  __shared__ __attribute__((aligned(32))) union {
    struct {
      float s[2][kD4Waves][16][32];            // 16 KB (16 hrows x 2 halves)
      _Float16 vt[kD4Waves][64][kD4VtStride];  // 8 KB (4 waves x 64 dims x 16 halfs, 0 bank conflicts)
    } work;
    float epi[kD4Waves][16][16];
  } smem;

  const uint32_t t0 = blockIdx.x * 2u, t1 = t0 + 1u, kvh = blockIdx.y;
  const uint32_t G = heads / kv_heads;
  const uint32_t wave = (uint32_t) osmos_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t slot_t = hrow >> 3, hl = hrow & 7u, tk = t0 + slot_t;
  const bool active = tk < n_tok && hl < G;
  const uint32_t d0 = wave * 64u, s_idx = hf * 16u + hrow;
  const uint64_t row = (uint64_t) kv_heads * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t half_blk_off = (uint64_t) (wave * 2u + hf) * Q4X_KV_BLOCK_BYTES;
  const uint8_t* kc_h = kc + kvh_off + half_blk_off;
  const uint8_t* vc_h = vc + kvh_off + half_blk_off;
  const float scale_log2 = scale * 1.4426950408889634f;
  const uint32_t sel0 = hf ? 0x01000504u : 0x05040100u, sel1 = hf ? 0x03020706u : 0x07060302u;

  osmos_h16 qa[4] = {};
  if (active) {
    const float* qr = q + (((uint64_t) tk * heads + (kvh * G + hl)) * HD + d0);
#pragma unroll
    for (int g = 0; g < 4; g++) {
      const float* p = qr + g * 16;
      qa[g] = {(_Float16) p[0],  (_Float16) p[1],  (_Float16) p[2],  (_Float16) p[3],
               (_Float16) p[4],  (_Float16) p[5],  (_Float16) p[6],  (_Float16) p[7],
               (_Float16) p[8],  (_Float16) p[9],  (_Float16) p[10], (_Float16) p[11],
               (_Float16) p[12], (_Float16) p[13], (_Float16) p[14], (_Float16) p[15]};
    }
  }

  const uint32_t t_hi = t1 < n_tok ? t1 : t0;
  const uint32_t k_end = pos0 + t_hi + 1u;
  const uint32_t my_k_end = active ? pos0 + tk + 1u : 0u;
  const uint32_t page_mask = pages ? (1u << page_shift) - 1u : 0u;
  auto row_of = [&](uint32_t e) -> uint32_t {
    return pages ? (uint32_t) (((uint64_t) (uint32_t) pages[e >> page_shift] << page_shift) + (e & page_mask)) : e;
  };

  uint64_t kq0[4], kq1[4], vq0[4], vq1[4];
  uint16_t ksc0 = 0, ksc1 = 0, vsc0 = 0, vsc1 = 0;
  {
    const uint32_t pr = lane < k_end ? row_of(lane) : 0xffffffffu;
    const uint32_t oth = osmos_other_half_u(pr);
    d4_load_blk(kc_h, hf ? oth : pr, row, kq0, ksc0);
    d4_load_blk(kc_h, hf ? pr : oth, row, kq1, ksc1);
    d4_load_blk(vc_h, hf ? oth : pr, row, vq0, vsc0);
    d4_load_blk(vc_h, hf ? pr : oth, row, vq1, vsc1);
  }

  float m = -INFINITY, l = 0.0f;
  osmos_f8 o[4] = {};
  float m_tot = -INFINITY, l_tot = 0.0f;
  osmos_f8 o_tot[4] = {};
  int cur = 0;

  for (uint32_t kb = 0; kb < k_end; kb += kD4Step) {
    const bool has_nxt = kb + kD4Step < k_end;
    const uint32_t k_chunk_end = (kb / kChunk + 1u) * kChunk;
    const uint32_t my_k_lim = k_chunk_end < my_k_end ? k_chunk_end : my_k_end;

    {
      const osmos_f8 s0 = d4_qk16(kq0, ksc0, qa, hf);
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; j++) smem.work.s[cur][wave][j][s_idx] = s0[j];
      }
    }
    {
      const osmos_f8 s1 = d4_qk16(kq1, ksc1, qa, hf);
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; j++) smem.work.s[cur][wave][8 + j][s_idx] = s1[j];
      }
    }
    uint32_t npr = 0xffffffffu;
    if (has_nxt) {
      const uint32_t ne = kb + kD4Step + lane;
      npr = ne < k_end ? row_of(ne) : 0xffffffffu;
      const uint32_t noth = osmos_other_half_u(npr);
      d4_load_blk(kc_h, hf ? noth : npr, row, kq0, ksc0);
      d4_load_blk(kc_h, hf ? npr : noth, row, kq1, ksc1);
    }
    __syncthreads();

    osmos_f8 s0 = {}, s1 = {};
    float alpha = 1.0f, neg_mn = 0.0f, sum = 0.0f;
    bool none = true;
    const bool live_step = active && kb < my_k_end;
    if (live_step) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        s0[j] = (smem.work.s[cur][0][j][s_idx] + smem.work.s[cur][1][j][s_idx]) +
                (smem.work.s[cur][2][j][s_idx] + smem.work.s[cur][3][j][s_idx]);
        s1[j] = (smem.work.s[cur][0][8 + j][s_idx] + smem.work.s[cur][1][8 + j][s_idx]) +
                (smem.work.s[cur][2][8 + j][s_idx] + smem.work.s[cur][3][8 + j][s_idx]);
      }
      float mx = -INFINITY;
      if (kb + kD4Step <= my_k_lim) {
#pragma unroll
        for (int j = 0; j < 8; j++) mx = fmaxf(mx, fmaxf(s0[j], s1[j]));
      } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint32_t k0_i = kb + 2u * (uint32_t) j + hf;
          if (k0_i >= my_k_lim) s0[j] = -INFINITY;
          if (k0_i + 16u >= my_k_lim) s1[j] = -INFINITY;
          mx = fmaxf(mx, fmaxf(s0[j], s1[j]));
        }
      }
      mx = fmaxf(mx, osmos_other_half(mx));
      const float mn = fmaxf(m, mx * scale_log2);
      none = mn == -INFINITY;
      alpha = none ? 1.0f : osmos_exp2f(m - mn);
      neg_mn = -mn;
      m = mn;
    }

    auto pack_p = [&](const osmos_f8& sv) -> osmos_h16 {
      typedef _Float16 h2 __attribute__((ext_vector_type(2)));
      d4_u32x8 pw;
      uint32_t own[4];
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const float a = none ? 0.0f : osmos_exp2f(fmaf(sv[j], scale_log2, neg_mn));
        const float b = none ? 0.0f : osmos_exp2f(fmaf(sv[j + 1], scale_log2, neg_mn));
        sum += a, sum += b;
        own[j / 2] = __builtin_bit_cast(uint32_t, h2{(_Float16) a, (_Float16) b});
      }
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t oth = osmos_other_half_u(own[w]);
        pw[2 * w] = osmos_perm(oth, own[w], sel0);
        pw[2 * w + 1] = osmos_perm(oth, own[w], sel1);
      }
      return __builtin_bit_cast(osmos_h16, pw);
    };

    if (osmos_readfirstlane((int) __any(alpha != 1.0f))) {
#pragma unroll
      for (int c = 0; c < 4; c++)
#pragma unroll
        for (int j = 0; j < 8; j++) o[c][j] = o[c][j] * alpha;
    }
    _Float16* vtw = &smem.work.vt[wave][0][0];
    const uint32_t noth = has_nxt ? osmos_other_half_u(npr) : 0xffffffffu;
    const int extra_k = (!has_nxt && t1 < n_tok && pos0 + t1 >= kb) ? (int) (pos0 + t1 - kb) : -1;
    auto run_pv = [&](const osmos_h16& pb, int ek) {
      if (__builtin_expect(ek < 0, 1)) {
#pragma unroll
        for (int c = 0; c < 4; c++) o[c] = osmos_wmma_f16(d4_load_vt16(vtw, (uint32_t) c * 16u + hrow), pb, o[c]);
      } else {
        // Tail key owned by t1 only (at most once per block): avoid duplicating unrolled WMMA live ranges.
#pragma nounroll
        for (int c = 0; c < 4; c++) {
          const osmos_f8 d1 = osmos_wmma_f16(d4_load_vt16(vtw, (uint32_t) c * 16u + hrow), pb, o[c]);
          if (slot_t) o[c] = d1;
        }
        osmos_wave_barrier();
        vtw[lane * kD4VtStride + (uint32_t) ek] = (_Float16) 0.0f;
        vtw[(lane + 32u) * kD4VtStride + (uint32_t) ek] = (_Float16) 0.0f;
        osmos_wave_barrier();
#pragma nounroll
        for (int c = 0; c < 4; c++) {
          const osmos_f8 d0 = osmos_wmma_f16(d4_load_vt16(vtw, (uint32_t) c * 16u + hrow), pb, o[c]);
          if (!slot_t) o[c] = d0;
        }
      }
    };
    {
      const osmos_h16 pb0 = pack_p(s0);
      d4_store_vt16(vq0, vsc0, vtw, hf, hrow);
      if (has_nxt) d4_load_blk(vc_h, hf ? noth : npr, row, vq0, vsc0);
      osmos_wave_barrier();
      run_pv(pb0, (extra_k >= 0 && extra_k < 16) ? extra_k : -1);
      osmos_wave_barrier();
    }
    {
      const osmos_h16 pb1 = pack_p(s1);
      d4_store_vt16(vq1, vsc1, vtw, hf, hrow);
      if (has_nxt) d4_load_blk(vc_h, hf ? npr : noth, row, vq1, vsc1);
      osmos_wave_barrier();
      run_pv(pb1, (extra_k >= 16) ? (extra_k - 16) : -1);
      osmos_wave_barrier();
    }
    if (live_step) {
      sum += osmos_other_half(sum);
      l = l * alpha + sum;
    }
    cur ^= 1;

    if (live_step && kb + kD4Step >= my_k_lim) {
      if (kb < kChunk) {
        m_tot = m, l_tot = l;
#pragma unroll
        for (int c = 0; c < 4; c++) o_tot[c] = o[c];
      } else {
        const float mn = fmaxf(m_tot, m);
        const bool mn_none = mn == -INFINITY;
        const float a0 = mn_none ? 0.0f : osmos_exp2f(m_tot - mn);
        const float a1 = mn_none ? 0.0f : osmos_exp2f(m - mn);
        l_tot = l_tot * a0 + l * a1;
        m_tot = mn;
#pragma unroll
        for (int c = 0; c < 4; c++)
#pragma unroll
          for (int j = 0; j < 8; j++) o_tot[c][j] = o_tot[c][j] * a0 + o[c][j] * a1;
      }
      m = -INFINITY, l = 0.0f;
#pragma unroll
      for (int c = 0; c < 4; c++) o[c] = {};
    }
  }

  __syncthreads();
  const uint32_t out_h0 = lane >> 2, out_f4 = lane & 3u;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    if (active) {
#pragma unroll
      for (int j = 0; j < 8; j++) smem.epi[wave][hrow][2 * j + hf] = o_tot[c][j] / l_tot;
    }
    osmos_wave_barrier();
#pragma unroll
    for (uint32_t st_i = 0; st_i < 2u; st_i++) {
      const uint32_t tk_out = t0 + st_i;
      if (tk_out < n_tok && out_h0 < G) {
        const uint32_t h = kvh * G + out_h0;
        const uint64_t qoff = (uint64_t) tk_out * heads * HD;
        const uint64_t i0 = (uint64_t) h * HD + d0 + (uint32_t) c * 16u + out_f4 * 4u;
        const float4 ov0 = *(const float4*) &smem.epi[wave][st_i * 8u + out_h0][out_f4 * 4u];
        float4 gv;
        if (gate_span == 1u) {
          gv = *(const float4*) (gate + qoff + i0);
        } else {
          const float gs = gate[qoff / gate_span + h];
          gv = {gs, gs, gs, gs};
        }
        const float4 ov = {ov0.x * sigmoid(gv.x), ov0.y * sigmoid(gv.y), ov0.z * sigmoid(gv.z),
                           ov0.w * sigmoid(gv.w)};
        if (out) *(float4*) (out + qoff + i0) = ov;
        if (side.x16) mm::x16_put4((_Float16*) side.x16, side.row0 + tk_out, (uint32_t) i0, side.cols, ov, side.overflow);
      }
    }
    osmos_wave_barrier();
  }
}

template <int G_MAX>
__global__ __launch_bounds__(kD4Waves * 32) void fa256_d4_single_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, uint32_t n_tok,
    uint32_t heads, uint32_t kv_heads, uint32_t pos0, Q4xPick pk, uint32_t window, uint32_t slots,
    const int32_t* __restrict__ pages, uint32_t page_shift, float scale, const float* __restrict__ gate,
    uint32_t gate_span, float* __restrict__ out, Q4xX16 side) {
  const uint32_t t = blockIdx.x, kvh = blockIdx.y;
  const Keys keys = keys_of(pk, t, pos0 + t, window, slots, pages, page_shift);
  const uint64_t qoff = (uint64_t) t * heads * Q4X_HEAD_DIM;
  fa256_d4_body<G_MAX, true>(q + qoff, kc, vc, n_tok, heads, kv_heads, keys, t, kvh, 0u, scale, nullptr, nullptr,
                             gate + qoff / gate_span, gate_span, out ? out + qoff : nullptr, side, side.row0 + t);
}

template <int G_MAX>
__global__ __launch_bounds__(kD4Waves * 32) void fa256_d4_split_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, uint32_t n_tok,
    uint32_t heads, uint32_t kv_heads, uint32_t pos0, Q4xPick pk, uint32_t window, uint32_t slots,
    const int32_t* __restrict__ pages, uint32_t page_shift, float scale, float* __restrict__ ml,
    float* __restrict__ po) {
  const uint32_t t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
  const Keys keys = keys_of(pk, t, pos0 + t, window, slots, pages, page_shift);
  if (chunk * kChunk >= keys.len) return;
  fa256_d4_body<G_MAX, false>(q + (uint64_t) t * heads * Q4X_HEAD_DIM, kc, vc, n_tok, heads, kv_heads, keys, t, kvh,
                              chunk, scale, ml, po, nullptr, 1u, nullptr, Q4xX16{nullptr, nullptr, 1, 0}, 0u);
}

// Online chunk merge matching fa256_d4_body<SINGLE_PASS>'s exact fold order (0-ULP identical)
__device__ inline float fa256_merge_val(const float* ml, const float* po, const float* gate_tok, uint32_t rows,
                                        uint32_t kv_heads, uint32_t kvh, uint32_t R, uint32_t last, uint64_t gi,
                                        uint32_t gate_span, uint32_t d) {
  const uint64_t at0 = (uint64_t) kvh * rows + R;
  float mx = ml[at0 * 2], sum = ml[at0 * 2 + 1], acc = po[at0 * Q4X_HEAD_DIM + d];
  for (uint32_t c = 1; c <= last; c++) {
    const uint64_t at = ((uint64_t) c * kv_heads + kvh) * rows + R;
    const float mc = ml[at * 2], lc = ml[at * 2 + 1], oc = po[at * Q4X_HEAD_DIM + d];
    const float mn = fmaxf(mx, mc);
    const bool none = mn == -INFINITY;
    const float a0 = none ? 0.0f : osmos_exp2f(mx - mn);
    const float a1 = none ? 0.0f : osmos_exp2f(mc - mn);
    sum = sum * a0 + lc * a1;
    acc = acc * a0 + oc * a1;
    mx = mn;
  }
  return acc / sum * sigmoid(gate_tok[gi / gate_span]);
}

__global__ __launch_bounds__(Q4X_HEAD_DIM) void fa256_merge_kernel(const float* ml, const float* po, const float* gate,
                                                                   uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                                                                   uint32_t pos0, Q4xPick pk, uint32_t t0,
                                                                   uint32_t window, uint32_t gate_span, float* out,
                                                                   Q4xX16 side) {
  constexpr int HD = Q4X_HEAD_DIM;
  const uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x, G = heads / kv_heads;
  const uint32_t rows = n_tok * G, R = t * G + h % G, kvh = h / G;
  const uint32_t klen = keys_of(pk, t, pos0 + t, window).len;
  const uint64_t i = ((uint64_t) t * heads + h) * HD + d;
  const float val = klen ? fa256_merge_val(ml, po, gate, rows, kv_heads, kvh, R, (klen - 1) / kChunk, i, gate_span, d) : 0.0f;
  if (out) out[i] = val;
  x16_side(side, i + (uint64_t) t0 * heads * HD, val);
}
// 1-wave single-pass sliding-window attention for HD == 128, window <= 256 (LFM3): collapses 64+ chunk/merge launches
// per layer into 1 launch with zero ml/po DRAM scratch, half-wave K load split, osmos_q8_dequant4_u32, conflict-free
// 32-bit vt stores (4 KB LDS), incremental ring wrap, 2-4 KB chunk-0 stash, and direct out (nullable) + x16_put4.
// Exact 0-ULP match with fa_kernel<128> + fa_merge_kernel<128> (exact 128-key chunk split, expf, osmos_row_max/sum).
template <int G_MAX>
__global__ __launch_bounds__(32) void fa128_win_single_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, uint32_t heads,
    uint32_t kv_heads, uint32_t pos0, uint32_t window, uint32_t slots, float scale, const float* __restrict__ gate,
    uint32_t gate_span, float* __restrict__ out, Q4xX16 side) {
  constexpr int HD = Q4X_QK_HEAD_NARROW;
  constexpr int kCols = HD / kTile;            // 8
  constexpr int kActiveSlots = (G_MAX + 1) / 2;  // 2 for G_MAX=4, 4 for G_MAX=8
  __shared__ __attribute__((aligned(32))) _Float16 vt[HD][kD4VtStride];   // 4096 B
  __shared__ __attribute__((aligned(32))) _Float16 ps[kTile * kKeyLds];   // 768 B
  __shared__ __attribute__((aligned(32))) float s_o0[G_MAX][HD];          // 2048 B or 4096 B

  const uint32_t t = blockIdx.x, kvh = blockIdx.y, G = heads / kv_heads;
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t top = pos0 + t;
  const uint32_t lo = top + 1u > window ? top + 1u - window : 0u;
  const uint32_t len = top + 1u - lo;

  for (uint32_t i = lane; i < (uint32_t) kTile * kKeyLds; i += 32u) ps[i] = (_Float16) 0.0f;

  // Load query rows into registers (each lane holds row hrow = lane & 15; rows >= G stay 0)
  osmos_h16 qa[kCols] = {};
  if (hrow < G) {
    const float4* qr = (const float4*) (q + ((uint64_t) t * heads + kvh * G + hrow) * HD);
#pragma unroll
    for (int g = 0; g < kCols; g++) {
      const float4 x0 = qr[g * 4 + 0], x1 = qr[g * 4 + 1], x2 = qr[g * 4 + 2], x3 = qr[g * 4 + 3];
      qa[g][0] = (_Float16) x0.x, qa[g][1] = (_Float16) x0.y, qa[g][2] = (_Float16) x0.z, qa[g][3] = (_Float16) x0.w;
      qa[g][4] = (_Float16) x1.x, qa[g][5] = (_Float16) x1.y, qa[g][6] = (_Float16) x1.z, qa[g][7] = (_Float16) x1.w;
      qa[g][8] = (_Float16) x2.x, qa[g][9] = (_Float16) x2.y, qa[g][10] = (_Float16) x2.z, qa[g][11] = (_Float16) x2.w;
      qa[g][12] = (_Float16) x3.x, qa[g][13] = (_Float16) x3.y, qa[g][14] = (_Float16) x3.z, qa[g][15] = (_Float16) x3.w;
    }
  }

  const uint64_t row = (uint64_t) kv_heads * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  // hf=0 owns Q8_0 blocks {0, 2}; hf=1 owns Q8_0 blocks {1, 3} -> half global loads, conflict-free d4_store_vt16
  const uint8_t* kc_b0 = kc + kvh_off + (uint64_t) hf * Q4X_KV_BLOCK_BYTES;
  const uint8_t* kc_b1 = kc_b0 + 2u * Q4X_KV_BLOCK_BYTES;
  const uint8_t* vc_b0 = vc + kvh_off + (uint64_t) hf * Q4X_KV_BLOCK_BYTES;
  const uint8_t* vc_b1 = vc_b0 + 2u * Q4X_KV_BLOCK_BYTES;

  uint32_t ridx = slots ? (uint32_t) (((uint64_t) lo + hrow) % slots) : (lo + hrow);
  uint64_t kq0[4], kq1[4], vq0[4], vq1[4];
  uint16_t ksc0 = 0, ksc1 = 0, vsc0 = 0, vsc1 = 0;
  auto fetch_tile = [&](uint32_t kb) {
    const uint32_t pr = kb + hrow < len ? ridx : 0xffffffffu;
    d4_load_blk(kc_b0, pr, row, kq0, ksc0);
    d4_load_blk(kc_b1, pr, row, kq1, ksc1);
    d4_load_blk(vc_b0, pr, row, vq0, vsc0);
    d4_load_blk(vc_b1, pr, row, vq1, vsc1);
    ridx += (uint32_t) kTile;
    if (slots && ridx >= slots) ridx -= slots;
  };
  fetch_tile(0u);

  float m[kActiveSlots], l[kActiveSlots], m0[kActiveSlots], l0[kActiveSlots];
#pragma unroll
  for (int r = 0; r < kActiveSlots; r++) m[r] = -INFINITY, l[r] = 0.0f, m0[r] = -INFINITY, l0[r] = 0.0f;
  osmos_f8 o[kCols] = {};

  for (uint32_t kb = 0u; kb < len; kb += (uint32_t) kTile) {
    osmos_f8 sacc = {};
    auto qk_pair = [&](const uint64_t kq[4], uint16_t ksc, int g_base) {
      const uint32_t dk = osmos_f16_splat(ksc);
      const d4_u32x8 lo_w = d4_dequant16(kq[0], kq[1], dk);
      d4_u32x8 lo_oth;
#pragma unroll
      for (int i = 0; i < 8; i++) lo_oth[i] = osmos_other_half_u(lo_w[i]);
      const d4_u32x8 hi_w = d4_dequant16(kq[2], kq[3], dk);
      d4_u32x8 hi_oth;
#pragma unroll
      for (int i = 0; i < 8; i++) hi_oth[i] = osmos_other_half_u(hi_w[i]);
      sacc = osmos_wmma_f16(qa[g_base + 0], __builtin_bit_cast(osmos_h16, hf ? lo_oth : lo_w), sacc);
      sacc = osmos_wmma_f16(qa[g_base + 1], __builtin_bit_cast(osmos_h16, hf ? hi_oth : hi_w), sacc);
      sacc = osmos_wmma_f16(qa[g_base + 2], __builtin_bit_cast(osmos_h16, hf ? lo_w : lo_oth), sacc);
      sacc = osmos_wmma_f16(qa[g_base + 3], __builtin_bit_cast(osmos_h16, hf ? hi_w : hi_oth), sacc);
    };
    qk_pair(kq0, ksc0, 0);
    qk_pair(kq1, ksc1, 4);
    d4_store_vt16(vq0, vsc0, &vt[0][0], hf, hrow);
    d4_store_vt16(vq1, vsc1, &vt[64][0], hf, hrow);
    if (kb + (uint32_t) kTile < len) fetch_tile(kb + (uint32_t) kTile);

    float al[kActiveSlots];
    bool any_rescale = false;
#pragma unroll
    for (int r = 0; r < kActiveSlots; r++) {
      const uint32_t row_id = 2u * (uint32_t) r + hf;
      const float sv = (row_id < G && kb + hrow < len) ? sacc[r] * scale : -INFINITY;
      const float mn = fmaxf(m[r], osmos_row_max(sv));
      const float pv = mn == -INFINITY ? 0.0f : expf(sv - mn);
      ps[row_id * kKeyLds + hrow] = (_Float16) pv;
      al[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
      any_rescale |= (al[r] != 1.0f);
      l[r] = l[r] * al[r] + osmos_row_sum(pv);
      m[r] = mn;
    }
    osmos_wave_barrier();
    const osmos_fa pa = osmos_load_a(ps, kKeyLds);
    if (osmos_readfirstlane((int) __any(any_rescale))) {
#pragma unroll
      for (int c = 0; c < kCols; c++)
#pragma unroll
        for (int r = 0; r < kActiveSlots; r++) o[c][r] = o[c][r] * al[r];
    }
#pragma unroll
    for (int c = 0; c < kCols; c++) o[c] = osmos_wmma_f16(pa, d4_load_vt16(&vt[0][0], (uint32_t) c * 16u + hrow), o[c]);
    osmos_wave_barrier();

    if (kb == (uint32_t) (kChunk - kTile) && len > (uint32_t) kChunk) {
#pragma unroll
      for (int r = 0; r < kActiveSlots; r++) {
        m0[r] = m[r], l0[r] = l[r];
        const uint32_t row_id = 2u * (uint32_t) r + hf;
        if (row_id < G) {
#pragma unroll
          for (int c = 0; c < kCols; c++) s_o0[row_id][(uint32_t) c * 16u + hrow] = o[c][r];
        }
        m[r] = -INFINITY, l[r] = 0.0f;
      }
#pragma unroll
      for (int c = 0; c < kCols; c++) o[c] = {};
    }
  }

  const bool two_chunks = len > (uint32_t) kChunk;
#pragma unroll
  for (int r = 0; r < kActiveSlots; r++) {
    const uint32_t row_id = 2u * (uint32_t) r + hf;
    if (row_id >= G) continue;
    const float mx = two_chunks ? fmaxf(m0[r], m[r]) : m[r];
    const float w0 = (two_chunks && m0[r] != -INFINITY) ? expf(m0[r] - mx) : 0.0f;
    const float w1 = m[r] == -INFINITY ? 0.0f : expf(m[r] - mx);
    float sum = 0.0f;
    if (two_chunks) sum += l0[r] * w0;
    sum += l[r] * w1;
    const uint64_t h = (uint64_t) kvh * G + row_id;
    const float gs = gate_span == (uint32_t) HD ? sigmoid(gate[(uint64_t) t * heads + h]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
      const uint32_t col = (uint32_t) c * 16u + hrow;
      float acc = 0.0f;
      if (two_chunks) acc += s_o0[row_id][col] * w0;
      acc += o[c][r] * w1;
      const float g_mul = gate_span == (uint32_t) HD ? gs : sigmoid(gate[((uint64_t) t * heads + h) * HD + col]);
      s_o0[row_id][col] = acc / sum * g_mul;
    }
  }
  osmos_wave_barrier();
  for (uint32_t r = 0; r < G; r++) {
    const uint32_t h = kvh * G + r;
    const uint64_t i0 = ((uint64_t) t * heads + h) * HD + lane * 4u;
    const float4 ov = *(const float4*) &s_o0[r][lane * 4u];
    if (out) *(float4*) (out + i0) = ov;
    if (side.x16) mm::x16_put4((_Float16*) side.x16, side.row0 + t, h * HD + lane * 4u, side.cols, ov, side.overflow);
  }
}

// Fast 1-wave HIP sparse list attention (LSA prefill): Q in registers (zero qs LDS), half-wave K/V + list/page split
// (2x fewer KV/list/page loads & VGPRs), packed osmos_q8_dequant4_u32 + conflict-free 32-bit d4_store_vt16,
// kActiveSlots = 2 (G <= kListGqa = 4 -> 4x less softmax/rescale) + wave-uniform rescale skip (~95% skipped on
// descending LSA lists), unioned 4.75 KB LDS, and coalesced float4 + x16_put4 epilogue (0-ULP identical).
__global__ __launch_bounds__(32) void fa_list_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kc,
                                                     const uint8_t* __restrict__ vc, uint32_t heads, uint32_t kv_heads,
                                                     const uint32_t* __restrict__ lists,
                                                     const int32_t* __restrict__ counts, uint32_t stride,
                                                     const int32_t* __restrict__ pages, uint32_t page_shift,
                                                     const float* __restrict__ gate, uint32_t gate_span, float scale,
                                                     float* __restrict__ out, Q4xX16 side) {
  constexpr int HD = Q4X_QK_HEAD_NARROW;
  constexpr int kCols = HD / kTile;                   // 8
  constexpr int kActiveSlots = (kListGqa + 1) / 2;    // 2 (covers rows 0..3)
  __shared__ __attribute__((aligned(32))) union {
    _Float16 vt[HD][kD4VtStride];  // 4096 B
    float epi[kListGqa][HD];       // 2048 B
  } smem;
  __shared__ __attribute__((aligned(32))) _Float16 ps[kTile * kKeyLds];  // 768 B

  const uint32_t t = blockIdx.x, kvh = blockIdx.y, G = heads / kv_heads;
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const int32_t cnt_i = counts[t];
  const uint32_t len = cnt_i > 0 ? ((uint32_t) cnt_i < stride ? (uint32_t) cnt_i : stride) : 0u;
  const uint32_t* list = lists + (uint64_t) t * stride;

  for (uint32_t i = lane; i < (uint32_t) kTile * kKeyLds; i += 32u) ps[i] = (_Float16) 0.0f;

  osmos_h16 qa[kCols] = {};
  if (hrow < G) {
    const float4* qr = (const float4*) (q + ((uint64_t) t * heads + kvh * G + hrow) * HD);
#pragma unroll
    for (int g = 0; g < kCols; g++) {
      const float4 x0 = qr[g * 4 + 0], x1 = qr[g * 4 + 1], x2 = qr[g * 4 + 2], x3 = qr[g * 4 + 3];
      qa[g][0] = (_Float16) x0.x, qa[g][1] = (_Float16) x0.y, qa[g][2] = (_Float16) x0.z, qa[g][3] = (_Float16) x0.w;
      qa[g][4] = (_Float16) x1.x, qa[g][5] = (_Float16) x1.y, qa[g][6] = (_Float16) x1.z, qa[g][7] = (_Float16) x1.w;
      qa[g][8] = (_Float16) x2.x, qa[g][9] = (_Float16) x2.y, qa[g][10] = (_Float16) x2.z, qa[g][11] = (_Float16) x2.w;
      qa[g][12] = (_Float16) x3.x, qa[g][13] = (_Float16) x3.y, qa[g][14] = (_Float16) x3.z, qa[g][15] = (_Float16) x3.w;
    }
  }

  const uint64_t row = (uint64_t) kv_heads * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (HD / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t* kc_b0 = kc + kvh_off + (uint64_t) hf * Q4X_KV_BLOCK_BYTES;
  const uint8_t* kc_b1 = kc_b0 + 2u * Q4X_KV_BLOCK_BYTES;
  const uint8_t* vc_b0 = vc + kvh_off + (uint64_t) hf * Q4X_KV_BLOCK_BYTES;
  const uint8_t* vc_b1 = vc_b0 + 2u * Q4X_KV_BLOCK_BYTES;
  const uint32_t page_mask = pages ? ((1u << page_shift) - 1u) : 0u;

  uint64_t kq0[4], kq1[4], vq0[4], vq1[4];
  uint16_t ksc0 = 0, ksc1 = 0, vsc0 = 0, vsc1 = 0;
  auto fetch_tile = [&](uint32_t kb) {
    const uint32_t e = kb + hrow;
    uint32_t pr = 0xffffffffu;
    if (!hf && e < len) {
      const uint32_t lp = list[e];
      pr = pages ? (uint32_t) (((uint64_t) (uint32_t) pages[lp >> page_shift] << page_shift) + (lp & page_mask)) : lp;
    }
    const uint32_t pr_oth = osmos_other_half_u(pr);
    pr = hf ? pr_oth : pr;
    d4_load_blk(kc_b0, pr, row, kq0, ksc0);
    d4_load_blk(kc_b1, pr, row, kq1, ksc1);
    d4_load_blk(vc_b0, pr, row, vq0, vsc0);
    d4_load_blk(vc_b1, pr, row, vq1, vsc1);
  };
  if (len) fetch_tile(0u);

  float m[kActiveSlots], l[kActiveSlots];
#pragma unroll
  for (int r = 0; r < kActiveSlots; r++) m[r] = -INFINITY, l[r] = 0.0f;
  osmos_f8 o[kCols] = {};

  for (uint32_t kb = 0u; kb < len; kb += (uint32_t) kTile) {
    osmos_f8 sacc = {};
    auto qk_pair = [&](const uint64_t kq[4], uint16_t ksc, int g_base) {
      const uint32_t dk = osmos_f16_splat(ksc);
      const d4_u32x8 lo_w = d4_dequant16(kq[0], kq[1], dk);
      d4_u32x8 lo_oth;
#pragma unroll
      for (int i = 0; i < 8; i++) lo_oth[i] = osmos_other_half_u(lo_w[i]);
      const d4_u32x8 hi_w = d4_dequant16(kq[2], kq[3], dk);
      d4_u32x8 hi_oth;
#pragma unroll
      for (int i = 0; i < 8; i++) hi_oth[i] = osmos_other_half_u(hi_w[i]);
      sacc = osmos_wmma_f16(qa[g_base + 0], __builtin_bit_cast(osmos_h16, hf ? lo_oth : lo_w), sacc);
      sacc = osmos_wmma_f16(qa[g_base + 1], __builtin_bit_cast(osmos_h16, hf ? hi_oth : hi_w), sacc);
      sacc = osmos_wmma_f16(qa[g_base + 2], __builtin_bit_cast(osmos_h16, hf ? lo_w : lo_oth), sacc);
      sacc = osmos_wmma_f16(qa[g_base + 3], __builtin_bit_cast(osmos_h16, hf ? hi_w : hi_oth), sacc);
    };
    qk_pair(kq0, ksc0, 0);
    qk_pair(kq1, ksc1, 4);
    d4_store_vt16(vq0, vsc0, &smem.vt[0][0], hf, hrow);
    d4_store_vt16(vq1, vsc1, &smem.vt[64][0], hf, hrow);
    if (kb + (uint32_t) kTile < len) fetch_tile(kb + (uint32_t) kTile);

    float al[kActiveSlots];
    bool any_rescale = false;
#pragma unroll
    for (int r = 0; r < kActiveSlots; r++) {
      const uint32_t row_id = 2u * (uint32_t) r + hf;
      const float sv = (row_id < G && kb + hrow < len) ? sacc[r] * scale : -INFINITY;
      const float mn = fmaxf(m[r], osmos_row_max(sv));
      const float pv = mn == -INFINITY ? 0.0f : expf(sv - mn);
      ps[row_id * kKeyLds + hrow] = (_Float16) pv;
      al[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
      any_rescale |= (al[r] != 1.0f);
      l[r] = l[r] * al[r] + osmos_row_sum(pv);
      m[r] = mn;
    }
    osmos_wave_barrier();
    const osmos_fa pa = osmos_load_a(ps, kKeyLds);
    if (osmos_readfirstlane((int) __any(any_rescale))) {
#pragma unroll
      for (int c = 0; c < kCols; c++)
#pragma unroll
        for (int r = 0; r < kActiveSlots; r++) o[c][r] = o[c][r] * al[r];
    }
#pragma unroll
    for (int c = 0; c < kCols; c++) o[c] = osmos_wmma_f16(pa, d4_load_vt16(&smem.vt[0][0], (uint32_t) c * 16u + hrow), o[c]);
    osmos_wave_barrier();
  }

#pragma unroll
  for (int r = 0; r < kActiveSlots; r++) {
    const uint32_t row_id = 2u * (uint32_t) r + hf;
    if (row_id >= G) continue;
    const uint64_t h = (uint64_t) kvh * G + row_id;
    const float lv = l[r];
    const float gs = gate_span == (uint32_t) HD ? sigmoid(gate[(uint64_t) t * heads + h]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
      const uint32_t col = (uint32_t) c * 16u + hrow;
      const float g_mul =
          gate_span == (uint32_t) HD ? gs : sigmoid(gate[(((uint64_t) t * heads + h) * HD + col) / gate_span]);
      smem.epi[row_id][col] = lv > 0.0f ? o[c][r] / lv * g_mul : 0.0f;
    }
  }
  osmos_wave_barrier();
  for (uint32_t r = 0; r < G; r++) {
    const uint32_t h = kvh * G + r;
    const uint64_t i0 = ((uint64_t) t * heads + h) * HD + lane * 4u;
    const float4 ov = *(const float4*) &smem.epi[r][lane * 4u];
    if (out) *(float4*) (out + i0) = ov;
    if (side.x16) mm::x16_put4((_Float16*) side.x16, side.row0 + t, h * HD + lane * 4u, side.cols, ov, side.overflow);
  }
}
#endif  // !defined(__CUDACC__)

template <int HD>
inline bool attn(const float* q, const void* kc, const void* vc, uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                 uint32_t pos0, float scale, const float* gate, const Q4xPick* pick, const AttnShape& sh,
                 float* scratch, float* out, const Q4xX16* side, void* stream, const int32_t* pages = nullptr,
                 uint32_t page_shift = 0) {
#if !defined(__CUDACC__)
  if constexpr (HD == Q4X_HEAD_DIM) {
    const Q4xPick pk = pick ? *pick : Q4xPick{nullptr, nullptr, 1, 0};
    const uint32_t G = heads / kv_heads;
    const bool x16_ok = !side || !side->x16 || (((uintptr_t) side->x16 % 8u == 0u) && side->cols == heads * HD);
    const bool align_ok = (!out || (uintptr_t) out % 16u == 0u) &&
                          (sh.gate_span == HD || (sh.gate_span == 1u && (uintptr_t) gate % 16u == 0u)) && x16_ok;
    if (align_ok && !pick && !sh.window && !sh.slots && G <= 8u && n_tok >= 2u &&
        (uint64_t) ((n_tok + 1u) / 2u) * kv_heads >= 32u) {
      fa256_d4_dense2_kernel<<<dim3((n_tok + 1u) / 2u, kv_heads), kD4Waves * 32, 0, st(stream)>>>(
          q, (const uint8_t*) kc, (const uint8_t*) vc, n_tok, heads, kv_heads, pos0, pages, page_shift, scale, gate,
          sh.gate_span, out, side_of(side));
      return ok();
    }
    if (align_ok && (uint64_t) n_tok * kv_heads >= 32u) {
      if (G <= 8u)
        fa256_d4_single_kernel<8><<<dim3(n_tok, kv_heads), kD4Waves * 32, 0, st(stream)>>>(
            q, (const uint8_t*) kc, (const uint8_t*) vc, n_tok, heads, kv_heads, pos0, pk, sh.window, sh.slots, pages,
            page_shift, scale, gate, sh.gate_span, out, side_of(side));
      else
        fa256_d4_single_kernel<16><<<dim3(n_tok, kv_heads), kD4Waves * 32, 0, st(stream)>>>(
            q, (const uint8_t*) kc, (const uint8_t*) vc, n_tok, heads, kv_heads, pos0, pk, sh.window, sh.slots, pages,
            page_shift, scale, gate, sh.gate_span, out, side_of(side));
      return ok();
    }
    uint64_t dense = (uint64_t) pos0 + n_tok;
    dense = sh.window && dense > sh.window ? sh.window : dense;
    const uint64_t picked = (uint64_t) pk.ratio * pk.blocks + pk.ratio - 1;
    const uint64_t longest = pick && picked < dense ? picked : dense;
    const uint32_t most = (uint32_t) ((longest - 1) / kChunk + 1), fit = kPieceChunks / most;
    const uint32_t piece = fit < 1 ? 1 : fit < (uint32_t) kStepTokens ? fit : (uint32_t) kStepTokens;
    for (uint32_t t0 = 0; t0 < n_tok; t0 += piece) {
      const uint32_t n = n_tok - t0 < piece ? n_tok - t0 : piece;
      const uint32_t rows = n * G, p0 = pos0 + t0;
      uint64_t piece_dense = (uint64_t) p0 + n;
      piece_dense = sh.window && piece_dense > sh.window ? sh.window : piece_dense;
      const uint64_t piece_long = pick && picked < piece_dense ? picked : piece_dense;
      const uint32_t chunks = (uint32_t) ((piece_long - 1) / kChunk + 1);
      Q4xPick ppk = pk;
      if (pick) ppk.sel = pk.sel + (uint64_t) t0 * pk.blocks, ppk.npick = pk.npick + t0;
      float *ml = scratch, *po = scratch + (uint64_t) 2 * chunks * kv_heads * rows;
      const uint64_t at = (uint64_t) t0 * heads * HD;
      if (G <= 8u)
        fa256_d4_split_kernel<8><<<dim3(n, kv_heads, chunks), kD4Waves * 32, 0, st(stream)>>>(
            q + at, (const uint8_t*) kc, (const uint8_t*) vc, n, heads, kv_heads, p0, ppk, sh.window, sh.slots, pages,
            page_shift, scale, ml, po);
      else
        fa256_d4_split_kernel<16><<<dim3(n, kv_heads, chunks), kD4Waves * 32, 0, st(stream)>>>(
            q + at, (const uint8_t*) kc, (const uint8_t*) vc, n, heads, kv_heads, p0, ppk, sh.window, sh.slots, pages,
            page_shift, scale, ml, po);
      if (!ok()) return false;
      fa256_merge_kernel<<<n * heads, HD, 0, st(stream)>>>(ml, po, gate + (uint64_t) t0 * heads * HD / sh.gate_span, n,
                                                           heads, kv_heads, p0, ppk, t0, sh.window, sh.gate_span,
                                                           out ? out + at : nullptr, side_of(side));
      if (!ok()) return false;
    }
    return true;
  } else {
  if constexpr (HD == Q4X_QK_HEAD_NARROW) {
  if (!pick && !sh.window && !sh.slots) {  // LFM3's dense prompt: by spans
    const uint32_t G = heads / kv_heads, W = span_waves(G), tt = W * kTile / G;
    // the scratch's pairs (chunk_floats' for a context at least this step's end): a piece's tokens x its spans
    // (scratch_floats': a piece of at least a group at the step's end)
    const uint64_t end = (uint64_t) pos0 + n_tok, pairs = span_pairs(heads, kv_heads, end), spans = (end - 1) / span_len(G) + 1;
    const bool x16_ok = !side || !side->x16 || (((uintptr_t) side->x16 % 8u == 0u) && side->cols == heads * HD);
    const bool wide_ok = (!out || (uintptr_t) out % 16u == 0u) &&
                         (sh.gate_span == HD || (sh.gate_span == 1u && (uintptr_t) gate % 16u == 0u)) && x16_ok;
    if (spans == 1 && wide_ok) {
      if (W == kSpanWavesWide)
        fa_span_t_kernel<HD, kSpanWavesWide, true><<<dim3((n_tok + tt - 1) / tt, kv_heads, 1), W * 32, 0, st(stream)>>>(
            q, (const uint8_t*) kc, (const uint8_t*) vc, n_tok, heads, kv_heads, pos0, tt, pages, page_shift, scale,
            nullptr, nullptr, gate, sh.gate_span, out, side_of(side));
      else
        fa_span_kernel<HD, kSpanWaves, true><<<dim3((n_tok + tt - 1) / tt, kv_heads, 1), W * 32, 0, st(stream)>>>(
            q, (const uint8_t*) kc, (const uint8_t*) vc, n_tok, heads, kv_heads, pos0, tt, pages, page_shift, scale,
            nullptr, nullptr, gate, sh.gate_span, out, side_of(side));
      return ok();
    }
    uint32_t piece = (uint32_t) (pairs / spans / tt * tt);
    piece = piece > kSpanStepTokens ? kSpanStepTokens : piece;
    for (uint32_t t0 = 0; t0 < n_tok; t0 += piece) {
      const uint32_t n = n_tok - t0 < piece ? n_tok - t0 : piece, p0 = pos0 + t0, ps = (p0 + n - 1) / span_len(G) + 1;
      float *ml = scratch, *po = scratch + (uint64_t) 2 * ps * kv_heads * n * G;
      const uint64_t at = (uint64_t) t0 * heads * HD;
      if (W == kSpanWavesWide)
        fa_span_t_kernel<HD, kSpanWavesWide, false><<<dim3((n + tt - 1) / tt, kv_heads, ps), W * 32, 0, st(stream)>>>(
            q + at, (const uint8_t*) kc, (const uint8_t*) vc, n, heads, kv_heads, p0, tt, pages, page_shift, scale, ml,
            po, nullptr, 1, nullptr, Q4xX16{nullptr, nullptr, 1, 0});
      else
        fa_span_kernel<HD, kSpanWaves, false><<<dim3((n + tt - 1) / tt, kv_heads, ps), W * 32, 0, st(stream)>>>(
            q + at, (const uint8_t*) kc, (const uint8_t*) vc, n, heads, kv_heads, p0, tt, pages, page_shift, scale, ml,
            po, nullptr, 1, nullptr, Q4xX16{nullptr, nullptr, 1, 0});
      if (!ok()) return false;
      if (wide_ok && (uintptr_t) po % 16u == 0u) {
        if (G >= 8)
          span_merge_wide_kernel<8><<<dim3((G + 7) / 8, kv_heads, n), 8 * 32, 0, st(stream)>>>(
              ml, po, gate + at / sh.gate_span, n, heads, kv_heads, G, p0, t0, sh.gate_span,
              out ? out + at : nullptr, side_of(side));
        else
          span_merge_wide_kernel<4><<<dim3((G + 3) / 4, kv_heads, n), 4 * 32, 0, st(stream)>>>(
              ml, po, gate + at / sh.gate_span, n, heads, kv_heads, G, p0, t0, sh.gate_span,
              out ? out + at : nullptr, side_of(side));
      } else {
        span_merge_kernel<HD><<<n * heads, HD, 0, st(stream)>>>(ml, po, gate + at / sh.gate_span, n, heads, kv_heads,
                                                                p0, t0, sh.gate_span, out ? out + at : nullptr,
                                                                side_of(side));
      }
      if (!ok()) return false;
    }
    return true;
  }
  const uint32_t G = heads / kv_heads;
  const bool x16_ok = !side || !side->x16 || (((uintptr_t) side->x16 % 8u == 0u) && side->cols == heads * HD);
  const bool win_ok = !pick && sh.window > 0 && sh.window <= 2u * kChunk && !pages &&
                      (!sh.slots || sh.slots >= (uint32_t) kTile) && G <= 8u &&
                      ((uintptr_t) q % 16u == 0u) && (!out || (uintptr_t) out % 16u == 0u) && x16_ok;
  if (win_ok) {
    if (G <= 4u)
      fa128_win_single_kernel<4><<<dim3(n_tok, kv_heads), 32, 0, st(stream)>>>(
          q, (const uint8_t*) kc, (const uint8_t*) vc, heads, kv_heads, pos0, sh.window, sh.slots, scale, gate,
          sh.gate_span, out, side_of(side));
    else
      fa128_win_single_kernel<8><<<dim3(n_tok, kv_heads), 32, 0, st(stream)>>>(
          q, (const uint8_t*) kc, (const uint8_t*) vc, heads, kv_heads, pos0, sh.window, sh.slots, scale, gate,
          sh.gate_span, out, side_of(side));
    return ok();
  }
  }
#endif  // !defined(__CUDACC__)
  const Q4xPick pk = pick ? *pick : Q4xPick{nullptr, nullptr, 1, 0};
  // a step's token's most entries: its position's (a window's at most), or with picks at most its blocks' and a tail
  uint64_t dense = (uint64_t) pos0 + n_tok;
  dense = sh.window && dense > sh.window ? sh.window : dense;
  const uint64_t picked = (uint64_t) pk.ratio * pk.blocks + pk.ratio - 1;
  const uint64_t longest = pick && picked < dense ? picked : dense;
  const uint32_t most = (uint32_t) ((longest - 1) / kChunk + 1), fit = kPieceChunks / most;
  constexpr uint32_t kMaxPiece = osmos_cuda ? 512u : (uint32_t) kStepTokens;
  const uint32_t piece = fit < 1 ? 1 : fit < kMaxPiece ? fit : kMaxPiece;
  for (uint32_t t0 = 0; t0 < n_tok; t0 += piece) {  // a piece of the step at a time: the scratch's tokens
    const uint32_t n = n_tok - t0 < piece ? n_tok - t0 : piece;
    const uint32_t rows = n * (heads / kv_heads), p0 = pos0 + t0;
    uint64_t piece_dense = (uint64_t) p0 + n;
    piece_dense = sh.window && piece_dense > sh.window ? sh.window : piece_dense;
    const uint64_t piece_long = pick && picked < piece_dense ? picked : piece_dense;
    const uint32_t chunks = (uint32_t) ((piece_long - 1) / kChunk + 1);
    Q4xPick ppk = pk;  // the piece's tokens' rows of the picks
    if (pick) ppk.sel = pk.sel + (uint64_t) t0 * pk.blocks, ppk.npick = pk.npick + t0;
    float *ml = scratch, *po = scratch + (uint64_t) 2 * chunks * kv_heads * rows;
    const uint64_t at = (uint64_t) t0 * heads * HD;
    // dense keys from 0: the chunks whole for a group's first token the group's (fa_whole_kernel), its tokens' rest
    // their own - not under a window (a token's keys start at its own place) or a ring. On HIP, dense non-window
    // HD=128 runs fa_span_kernel above and HD=256 runs fa256_d4 above, so fa_whole_kernel is CUDA-only.
#if defined(__CUDACC__)
    const uint32_t tt = pick || sh.window ? 0 : kWholeRows / (heads / kv_heads);
    if (tt && (p0 + n) / kChunk) {  // some group's first token past a whole chunk (fa_kernel skips them all the same)
      fa_whole_kernel<HD><<<dim3((n + tt - 1) / tt, kv_heads, ((p0 + n) / kChunk + kWholeChunks - 1) / kWholeChunks),
                            kWholeWaves * 32, 0, st(stream)>>>(q + at, (const uint8_t*) kc, (const uint8_t*) vc, n,
                                                               heads, kv_heads, p0, tt, pages, page_shift, scale, ml,
                                                               po);
      if (!ok()) return false;
    }
#else
    const uint32_t tt = 0;
#endif
    fa_kernel<HD><<<dim3(n, kv_heads, chunks), kWaves * 32, 0, st(stream)>>>(
        q + at, (const uint8_t*) kc, (const uint8_t*) vc, n, heads, kv_heads, p0, ppk, tt, sh.window, sh.slots, pages,
        page_shift, scale, ml, po);
    if (!ok()) return false;
    fa_merge_kernel<HD><<<n * heads, HD, 0, st(stream)>>>(ml, po, gate + (uint64_t) t0 * heads * HD / sh.gate_span, n,
                                                          heads, kv_heads, p0, ppk, t0, sh.window, sh.gate_span,
                                                          out ? out + at : nullptr, side_of(side));
    if (!ok()) return false;
  }
  return true;
#if !defined(__CUDACC__)
  }
#endif
}

// Multi-sequence batched decode/verify for ATTN_BLOCK_HEADS (HD == Q4X_HEAD_DIM): each flattened token carries its own
// q, cache (kc, vc), QSA picks, gate, output and optional x16 side output, producing fa_kernel + fa_merge_kernel's
// exact bits in 2 launches instead of 2 * n_steps.
constexpr uint32_t kManyTokMax = 32;

struct ManyTok {
  const float* q;
  const uint8_t *kc, *vc;
  const float* gate;
  float* out;
  const int32_t *sel, *npick, *pages;
  void* x16;
  int32_t* overflow;
  uint32_t pos, blocks, x16_row;
};

template <uint32_t N>
struct ManyBatch {
  ManyTok t[N];
};

template <int HD, uint32_t N>
__global__ __launch_bounds__(kWaves * 32) void fa_many_kernel(ManyBatch<N> b, uint32_t nt, uint32_t heads,
                                                              uint32_t kv_heads, uint32_t ratio, uint32_t window,
                                                              uint32_t slots, uint32_t page_shift, float scale,
                                                              float* ml, float* po) {
  const uint32_t t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
  const ManyTok& tk = b.t[t];
  const Q4xPick pk = {tk.sel, tk.npick, ratio, tk.blocks};
  const Keys keys = keys_of(pk, 0, tk.pos, window, slots, tk.pages, page_shift);
  if (chunk * kChunk >= keys.len) return;
  fa_body<HD>(tk.q, tk.kc, tk.vc, nt, heads, kv_heads, keys, t, kvh, chunk, scale, ml, po);
}

template <int HD, uint32_t N>
__global__ __launch_bounds__(HD) void fa_merge_many_kernel(ManyBatch<N> b, const float* ml, const float* po,
                                                           uint32_t nt, uint32_t heads, uint32_t kv_heads,
                                                           uint32_t ratio, uint32_t window, uint32_t gate_span) {
  constexpr int kHead = HD;
  const uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x, G = heads / kv_heads;
  const uint32_t rows = nt * G, R = t * G + h % G, kvh = h / G;
  const ManyTok& tk = b.t[t];
  const Q4xPick pk = {tk.sel, tk.npick, ratio, tk.blocks};
  const uint32_t klen = keys_of(pk, 0, tk.pos, window).len;
  const uint64_t hi = (uint64_t) h * kHead + d;
  const float val = klen ? fa_merge_val<HD>(ml, po, tk.gate, rows, kv_heads, kvh, R, (klen - 1) / kChunk, hi, gate_span, d) : 0.0f;
  if (tk.out) tk.out[hi] = val;
  if (tk.x16) {
    const Q4xX16 side = {tk.x16, tk.overflow, heads * kHead, tk.x16_row};
    x16_side(side, hi, val);
  }
}

#if !defined(__CUDACC__)
template <int G_MAX, uint32_t N>
__global__ __launch_bounds__(kD4Waves * 32) void fa256_d4_many_kernel(ManyBatch<N> b, uint32_t nt, uint32_t heads,
                                                                      uint32_t kv_heads, uint32_t ratio,
                                                                      uint32_t window, uint32_t slots,
                                                                      uint32_t page_shift, float scale, float* ml,
                                                                      float* po) {
  const uint32_t t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
  const ManyTok& tk = b.t[t];
  const Q4xPick pk = {tk.sel, tk.npick, ratio, tk.blocks};
  const Keys keys = keys_of(pk, 0, tk.pos, window, slots, tk.pages, page_shift);
  if (chunk * kChunk >= keys.len) return;
  fa256_d4_body<G_MAX, false>(tk.q, tk.kc, tk.vc, nt, heads, kv_heads, keys, t, kvh, chunk, scale, ml, po, nullptr, 1u,
                              nullptr, Q4xX16{nullptr, nullptr, 1, 0}, 0u);
}

template <uint32_t N>
__global__ __launch_bounds__(Q4X_HEAD_DIM) void fa256_merge_many_kernel(ManyBatch<N> b, const float* ml,
                                                                        const float* po, uint32_t nt, uint32_t heads,
                                                                        uint32_t kv_heads, uint32_t ratio,
                                                                        uint32_t window, uint32_t gate_span) {
  constexpr int HD = Q4X_HEAD_DIM;
  const uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x, G = heads / kv_heads;
  const uint32_t rows = nt * G, R = t * G + h % G, kvh = h / G;
  const ManyTok& tk = b.t[t];
  const Q4xPick pk = {tk.sel, tk.npick, ratio, tk.blocks};
  const uint32_t klen = keys_of(pk, 0, tk.pos, window).len;
  const uint64_t hi = (uint64_t) h * HD + d;
  const float val = klen ? fa256_merge_val(ml, po, tk.gate, rows, kv_heads, kvh, R, (klen - 1) / kChunk, hi, gate_span, d) : 0.0f;
  if (tk.out) tk.out[hi] = val;
  if (tk.x16) {
    const Q4xX16 side = {tk.x16, tk.overflow, heads * HD, tk.x16_row};
    x16_side(side, hi, val);
  }
}
#endif  // !defined(__CUDACC__)

template <int HD, uint32_t N>
inline bool launch_many_n(const ManyTok* toks, uint32_t nt, uint32_t chunks, uint32_t heads, uint32_t kv_heads,
                          uint32_t ratio, uint32_t window, uint32_t slots, uint32_t page_shift, uint32_t gate_span,
                          float scale, float* scratch, hipStream_t stream) {
  ManyBatch<N> b{};
  for (uint32_t i = 0; i < nt; i++) b.t[i] = toks[i];
  const uint32_t G = heads / kv_heads, rows = nt * G;
  float *ml = scratch, *po = scratch + (uint64_t) 2 * chunks * kv_heads * rows;
#if !defined(__CUDACC__)
  if constexpr (HD == Q4X_HEAD_DIM) {
    if (G <= 8u)
      fa256_d4_many_kernel<8, N><<<dim3(nt, kv_heads, chunks), kD4Waves * 32, 0, stream>>>(
          b, nt, heads, kv_heads, ratio, window, slots, page_shift, scale, ml, po);
    else
      fa256_d4_many_kernel<16, N><<<dim3(nt, kv_heads, chunks), kD4Waves * 32, 0, stream>>>(
          b, nt, heads, kv_heads, ratio, window, slots, page_shift, scale, ml, po);
    if (!ok()) return false;
    fa256_merge_many_kernel<N><<<nt * heads, HD, 0, stream>>>(b, ml, po, nt, heads, kv_heads, ratio, window, gate_span);
    return ok();
  } else {
#endif
  fa_many_kernel<HD, N><<<dim3(nt, kv_heads, chunks), kWaves * 32, 0, stream>>>(b, nt, heads, kv_heads, ratio, window,
                                                                                slots, page_shift, scale, ml, po);
  if (!ok()) return false;
  fa_merge_many_kernel<HD, N><<<nt * heads, HD, 0, stream>>>(b, ml, po, nt, heads, kv_heads, ratio, window, gate_span);
  return ok();
#if !defined(__CUDACC__)
  }
#endif
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_bytes, hipStream_t stream) {
  if (d.dk != Q4X_HEAD_DIM) return false;
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t page_shift = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t qs = (uint64_t) d.heads * d.dk, os = (uint64_t) d.heads * d.dv, gs = (uint64_t) d.heads * d.dv / span;
  const uint64_t scratch_floats = scratch_bytes / sizeof(float);
  const uint64_t per_tok_chunk = (uint64_t) d.heads * (Q4X_HEAD_DIM + 2);
  const float scale = d.scaling;
  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    if (stp.n_tok > kManyTokMax) continue;
    const AttnKeys& k = stp.keys;
    const bool has_pick = k.sel != nullptr;
    const uint64_t picked = has_pick ? (uint64_t) d.ratio * k.stride + d.ratio - 1 : 0;
    for (uint32_t t = 0; t < stp.n_tok; t++) {
      uint64_t dense = (uint64_t) stp.pos0 + t + 1;
      if (d.window && dense > d.window) dense = d.window;
      const uint64_t len = has_pick && picked < dense ? picked : dense;
      const uint32_t ch = (uint32_t) ((len - 1) / kChunk + 1);
      if ((uint64_t) ch * per_tok_chunk > scratch_floats) return false;
    }
  }

  ManyTok buf[kManyTokMax];
  uint32_t m = 0, max_chunks = 0;
  auto flush = [&]() -> bool {
    if (!m) return true;
    const bool r = m <= 8 ? launch_many_n<Q4X_HEAD_DIM, 8>(buf, m, max_chunks, d.heads, d.kv_heads, d.ratio, d.window,
                                                           d.slots, page_shift, span, scale, scratch, stream)
                          : launch_many_n<Q4X_HEAD_DIM, kManyTokMax>(buf, m, max_chunks, d.heads, d.kv_heads, d.ratio,
                                                                     d.window, d.slots, page_shift, span, scale,
                                                                     scratch, stream);
    m = 0, max_chunks = 0;
    return r;
  };

  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
    if (stp.n_tok > kManyTokMax) {
      if (!flush()) return false;
      const AttnShape sh = {span, d.window, d.slots};
      const Q4xPick pick = {k.sel, k.npick, d.ratio, k.stride};
      const Q4xX16 side = {stp.x16, stp.overflow, d.heads * d.dv, stp.x16_row0};
      if (!attn<Q4X_HEAD_DIM>(stp.q, k.k, k.v, stp.n_tok, d.heads, d.kv_heads, stp.pos0, scale, stp.gate,
                              k.sel ? &pick : nullptr, sh, scratch, stp.out, stp.x16 ? &side : nullptr, (void*) stream,
                              k.block_table, page_shift))
        return false;
      continue;
    }
    const bool has_pick = k.sel != nullptr;
    const uint64_t picked = has_pick ? (uint64_t) d.ratio * k.stride + d.ratio - 1 : 0;
    for (uint32_t t = 0; t < stp.n_tok; t++) {
      const uint32_t pos = stp.pos0 + t;
      uint64_t dense = (uint64_t) pos + 1;
      if (d.window && dense > d.window) dense = d.window;
      const uint64_t len = has_pick && picked < dense ? picked : dense;
      const uint32_t ch = (uint32_t) ((len - 1) / kChunk + 1);
      const uint32_t next_ch = ch > max_chunks ? ch : max_chunks;
      if (m > 0 && (m == kManyTokMax || (uint64_t) next_ch * (m + 1) * per_tok_chunk > scratch_floats)) {
        if (!flush()) return false;
      }
      if ((uint64_t) ch * per_tok_chunk > scratch_floats) return false;
      buf[m++] = {stp.q + t * qs,
                  (const uint8_t*) k.k,
                  (const uint8_t*) k.v,
                  stp.gate + t * gs,
                  stp.out ? stp.out + t * os : nullptr,
                  has_pick ? k.sel + (uint64_t) t * k.stride : nullptr,
                  has_pick ? k.npick + t : nullptr,
                  k.block_table,
                  stp.x16,
                  stp.overflow,
                  pos,
                  has_pick ? k.stride : 0,
                  stp.x16_row0 + t};
      if (ch > max_chunks) max_chunks = ch;
    }
  }
  return flush();
}

// Device-control-table dispatch for CUDA Graph capture/replay (HD == Q4X_HEAD_DIM, 0-ULP identical to run_many).
template <int HD>
__global__ __launch_bounds__(kWaves * 32) void fa_q4x_ctrl_kernel(AttnQ4xCtrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                                  uint32_t ratio, uint32_t window, uint32_t slots,
                                                                  uint32_t page_shift, float scale, float* ml,
                                                                  float* po) {
  const uint32_t t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
  const uint32_t r = ctrl.run_of[t];
  const uint32_t pos = (uint32_t) ctrl.pos0[r] + ctrl.tok_in[t];
  const Q4xPick pk = {ctrl.sel ? ctrl.sel + (uint64_t) t * ctrl.blocks : nullptr,
                      ctrl.npick ? ctrl.npick + t : nullptr, ratio, ctrl.blocks};
  const Keys keys = keys_of(pk, 0, pos, window, slots, ctrl.pages[r], page_shift);
  if (chunk * kChunk >= keys.len) return;
  fa_body<HD>(ctrl.q + (uint64_t) t * heads * HD, (const uint8_t*) ctrl.kc, (const uint8_t*) ctrl.vc, ctrl.n_tok,
              heads, kv_heads, keys, t, kvh, chunk, scale, ml, po);
}

template <int HD>
__global__ __launch_bounds__(HD) void fa_merge_q4x_ctrl_kernel(AttnQ4xCtrl ctrl, const float* ml, const float* po,
                                                               uint32_t heads, uint32_t kv_heads, uint32_t ratio,
                                                               uint32_t window, uint32_t gate_span) {
  constexpr int kHead = HD;
  const uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x, G = heads / kv_heads;
  const uint32_t rows = ctrl.n_tok * G, R = t * G + h % G, kvh = h / G;
  const uint32_t r = ctrl.run_of[t];
  const uint32_t pos = (uint32_t) ctrl.pos0[r] + ctrl.tok_in[t];
  const Q4xPick pk = {ctrl.sel ? ctrl.sel + (uint64_t) t * ctrl.blocks : nullptr,
                      ctrl.npick ? ctrl.npick + t : nullptr, ratio, ctrl.blocks};
  const uint32_t klen = keys_of(pk, 0, pos, window).len;
  const uint64_t gs = (uint64_t) heads * kHead / gate_span;
  const uint64_t hi = (uint64_t) h * kHead + d;
  const float val = klen ? fa_merge_val<HD>(ml, po, ctrl.gate + (uint64_t) t * gs, rows, kv_heads, kvh, R,
                                            (klen - 1) / kChunk, hi, gate_span, d)
                         : 0.0f;
  if (ctrl.out) ctrl.out[(uint64_t) t * heads * kHead + hi] = val;
  if (ctrl.x16) {
    const Q4xX16 side = {ctrl.x16, ctrl.overflow, heads * kHead, t};
    x16_side(side, hi, val);
  }
}

#if !defined(__CUDACC__)
template <int G_MAX>
__global__ __launch_bounds__(kD4Waves * 32) void fa256_d4_ctrl_kernel(AttnQ4xCtrl ctrl, uint32_t heads,
                                                                      uint32_t kv_heads, uint32_t ratio,
                                                                      uint32_t window, uint32_t slots,
                                                                      uint32_t page_shift, float scale, float* ml,
                                                                      float* po) {
  const uint32_t t = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
  const uint32_t r = ctrl.run_of[t];
  const uint32_t pos = (uint32_t) ctrl.pos0[r] + ctrl.tok_in[t];
  const Q4xPick pk = {ctrl.sel ? ctrl.sel + (uint64_t) t * ctrl.blocks : nullptr,
                      ctrl.npick ? ctrl.npick + t : nullptr, ratio, ctrl.blocks};
  const Keys keys = keys_of(pk, 0, pos, window, slots, ctrl.pages[r], page_shift);
  if (chunk * kChunk >= keys.len) return;
  fa256_d4_body<G_MAX, false>(ctrl.q + (uint64_t) t * heads * Q4X_HEAD_DIM, (const uint8_t*) ctrl.kc,
                              (const uint8_t*) ctrl.vc, ctrl.n_tok, heads, kv_heads, keys, t, kvh, chunk, scale, ml, po,
                              nullptr, 1u, nullptr, Q4xX16{nullptr, nullptr, 1, 0}, 0u);
}

__global__ __launch_bounds__(Q4X_HEAD_DIM) void fa256_merge_ctrl_kernel(AttnQ4xCtrl ctrl, const float* ml,
                                                                        const float* po, uint32_t heads,
                                                                        uint32_t kv_heads, uint32_t ratio,
                                                                        uint32_t window, uint32_t gate_span) {
  constexpr int HD = Q4X_HEAD_DIM;
  const uint32_t t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x, G = heads / kv_heads;
  const uint32_t rows = ctrl.n_tok * G, R = t * G + h % G, kvh = h / G;
  const uint32_t r = ctrl.run_of[t];
  const uint32_t pos = (uint32_t) ctrl.pos0[r] + ctrl.tok_in[t];
  const Q4xPick pk = {ctrl.sel ? ctrl.sel + (uint64_t) t * ctrl.blocks : nullptr,
                      ctrl.npick ? ctrl.npick + t : nullptr, ratio, ctrl.blocks};
  const uint32_t klen = keys_of(pk, 0, pos, window).len;
  const uint64_t gs = (uint64_t) heads * HD / gate_span;
  const uint64_t hi = (uint64_t) h * HD + d;
  const float val = klen ? fa256_merge_val(ml, po, ctrl.gate + (uint64_t) t * gs, rows, kv_heads, kvh, R,
                                           (klen - 1) / kChunk, hi, gate_span, d)
                         : 0.0f;
  if (ctrl.out) ctrl.out[(uint64_t) t * heads * HD + hi] = val;
  if (ctrl.x16) {
    const Q4xX16 side = {ctrl.x16, ctrl.overflow, heads * HD, t};
    x16_side(side, hi, val);
  }
}
#endif

inline bool run_ctrl(const AttnCoreDesc& d, const AttnQ4xCtrl& ctrl, float* scratch, uint64_t scratch_bytes,
                     hipStream_t stream) {
  if (d.dk != Q4X_HEAD_DIM || d.dv != Q4X_HEAD_DIM || !ctrl.n_tok || ctrl.n_tok > d.max_tokens || !ctrl.max_chunks ||
      !ctrl.q || !ctrl.gate || (!ctrl.out && !ctrl.x16) || (ctrl.x16 && !ctrl.overflow) || !ctrl.kc || !ctrl.vc ||
      !ctrl.pos0 || !ctrl.run_of || !ctrl.tok_in || !ctrl.pages || (ctrl.sel != nullptr) != (ctrl.npick != nullptr) ||
      (ctrl.sel && (!d.ratio || !ctrl.blocks)) || !d.page_size)
    return false;
  const uint32_t G = d.heads / d.kv_heads, rows = ctrl.n_tok * G;
  const uint64_t need_floats = (uint64_t) ctrl.max_chunks * ctrl.n_tok * d.heads * (Q4X_HEAD_DIM + 2);
  if (need_floats > scratch_bytes / sizeof(float)) return false;
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t page_shift = (uint32_t) __builtin_ctz(d.page_size);
  float *ml = scratch, *po = scratch + (uint64_t) 2 * ctrl.max_chunks * d.kv_heads * rows;
#if !defined(__CUDACC__)
  if (G <= 8u)
    fa256_d4_ctrl_kernel<8><<<dim3(ctrl.n_tok, d.kv_heads, ctrl.max_chunks), kD4Waves * 32, 0, stream>>>(
        ctrl, d.heads, d.kv_heads, d.ratio, d.window, d.slots, page_shift, d.scaling, ml, po);
  else
    fa256_d4_ctrl_kernel<16><<<dim3(ctrl.n_tok, d.kv_heads, ctrl.max_chunks), kD4Waves * 32, 0, stream>>>(
        ctrl, d.heads, d.kv_heads, d.ratio, d.window, d.slots, page_shift, d.scaling, ml, po);
  if (!ok()) return false;
  fa256_merge_ctrl_kernel<<<ctrl.n_tok * d.heads, Q4X_HEAD_DIM, 0, stream>>>(ctrl, ml, po, d.heads, d.kv_heads, d.ratio,
                                                                             d.window, span);
  return ok();
#else
  fa_q4x_ctrl_kernel<Q4X_HEAD_DIM><<<dim3(ctrl.n_tok, d.kv_heads, ctrl.max_chunks), kWaves * 32, 0, stream>>>(
      ctrl, d.heads, d.kv_heads, d.ratio, d.window, d.slots, page_shift, d.scaling, ml, po);
  if (!ok()) return false;
  fa_merge_q4x_ctrl_kernel<Q4X_HEAD_DIM><<<ctrl.n_tok * d.heads, Q4X_HEAD_DIM, 0, stream>>>(
      ctrl, ml, po, d.heads, d.kv_heads, d.ratio, d.window, span);
  return ok();
#endif
}

}  // namespace attn_q4x
