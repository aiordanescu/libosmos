// Hy4's MLA attention (the attention core's: attn_core.hip's MLA rows, docs/attention-core.md C3) - hy4_mla_attn's
// code moved whole, its bits: a prompt's read by mla_mm_kernel (f16 operands on the matrix cores, F32 sums), else
// the splits (F32: a split of a token's keys a block, merged in order with the sink)
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "launch.h"
#include "mla_row.h"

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
  const uint32_t groups = sel ? (uint32_t) n_sel[t] : 0;
  k.n = sel ? (groups - 1) * pool + (uint32_t) (p - k.gs[groups - 1] * (int32_t) pool + 1) : (uint32_t) (p - k.lo + 1);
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
constexpr uint32_t kMlaQc = (kMlaRow / 16 + 3) / 4, kMlaKeys = 16, kMlaKRow = kMlaRow + 8, kMlaVRow = kMlaKeys;
template <uint32_t G>  // head groups a block (each 16 heads, 4 waves): the key tile loaded once for all
__global__ __launch_bounds__(128 * G) void mla_mm_kernel(const float* qa, const uint8_t* cache, uint32_t slots,
                                                     const int32_t* pages, uint32_t page_shift, bool q8,
                                                     const float* sinks, uint32_t heads, uint32_t latent,
                                                     uint32_t rope_dim, uint32_t window, const int32_t* sel,
                                                     const int32_t* n_sel, uint32_t sel_cap, uint32_t pool, float scale,
                                                     const int32_t* pos, float* o_lat) {
  __shared__ __attribute__((aligned(32))) _Float16 ks[kMlaKeys * kMlaKRow], vt[HY4_MLA_MAX_LATENT * kMlaVRow];
  __shared__ __attribute__((aligned(32))) _Float16 ps[4 * G][16 * kMlaVRow];
  __shared__ float sp[G][4][8][32];
  constexpr uint32_t kT = 128 * G;
  __shared__ int64_t rows[kMlaKeys];
  const uint32_t row = latent + rope_dim, nch = row / 16, t = blockIdx.y;
  const uint32_t wid = threadIdx.x / 32, grp = wid / 4, wave = wid % 4, lane = threadIdx.x % 32;
  const uint32_t h0 = (blockIdx.x * G + grp) * 16;
  const Keys keys = keys_of(t, pos, window, sel, n_sel, sel_cap, pool, slots, pages, page_shift);
  const uint64_t rb = mla_row_bytes(latent, rope_dim, q8);
  osmos_fa qf[kMlaQc];
#pragma unroll
  for (uint32_t i = 0; i < kMlaQc; i++) {
    const uint32_t c = wave + 4 * i;
    osmos_h16 a = {};
    if (c < nch) {
      const float* qp = qa + ((uint64_t) t * heads + h0 + lane % 16) * row + c * 16;
#pragma unroll
      for (int e = 0; e < 16; e++) a[e] = (_Float16) qp[e];
    }
    qf[i] = a;
  }
  float m[osmos_slots], l[osmos_slots];
#pragma unroll
  for (int r = 0; r < osmos_slots; r++) m[r] = -INFINITY, l[r] = 0.0f;
  const uint32_t ot = latent / 64;  // a wave's output tiles (latent / 4 / 16)
  osmos_f8 o[HY4_MLA_MAX_LATENT / 64] = {};
  // the Q8_0 cache's next tile in registers while this one's computed: a thread its key's (threadIdx.x % 16: the
  // items key-fastest - V^T's writes consecutive halves, K's rows on distinct banks) 4 codes and their block's d an
  // item, and its rope part's float4s
  constexpr uint32_t kQ8Items = kMlaKeys * (HY4_MLA_MAX_LATENT / 32) * 8 / kT, kRopeItems = (kMlaKeys * 16 + kT - 1) / kT;
  const uint32_t lb = latent / 32, r4 = rope_dim / 4, kk = threadIdx.x % kMlaKeys;
  uint32_t cq[kQ8Items];
  _Float16 dq[kQ8Items];
  float4 rp[kRopeItems];
  auto fetch = [&](uint32_t kb) {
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
  };
  if (q8) fetch(0);
  for (uint32_t kb = 0; kb < keys.n; kb += kMlaKeys) {
    const uint32_t nt = keys.n - kb < kMlaKeys ? keys.n - kb : kMlaKeys;
    __syncthreads();
    if (q8) {  // the fetched tile to LDS: a code times its d (exact in F32) to f16
#pragma unroll
      for (uint32_t j = 0; j < kQ8Items; j++) {
        const uint32_t i = threadIdx.x + kT * j, b = i / kMlaKeys / 8, c = i / kMlaKeys % 8, d0 = b * 32 + 4 * c;
        if (b >= lb) continue;
        const float d = (float) dq[j];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const _Float16 v = (_Float16) (d * (float) (int8_t) (cq[j] >> (8 * e)));
          ks[kk * kMlaKRow + d0 + e] = v, vt[(d0 + e) * kMlaVRow + kk] = v;
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < kRopeItems; j++) {
        const uint32_t d = (threadIdx.x + kT * j) / kMlaKeys;
        if (d >= r4) continue;
        _Float16* kp = ks + kk * kMlaKRow + latent + 4 * d;
        kp[0] = (_Float16) rp[j].x, kp[1] = (_Float16) rp[j].y, kp[2] = (_Float16) rp[j].z, kp[3] = (_Float16) rp[j].w;
      }
      __syncthreads();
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
          ks[k2 * kMlaKRow + d + e] = v[e];
          if (d + e < latent) vt[(d + e) * kMlaVRow + k2] = v[e];
        }
      }
      __syncthreads();
    }
    osmos_f8 sacc = {};
#pragma unroll
    for (uint32_t i = 0; i < kMlaQc; i++) {
      const uint32_t c = wave + 4 * i;
      if (c < nch) sacc = osmos_mma(qf[i], osmos_load_b_s(ks + c * 16, kMlaKRow), sacc);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) sp[grp][wave][j][lane] = sacc[j];
    __syncthreads();
    float sv[8], alpha[osmos_slots];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float s4 = ((sp[grp][0][j][lane] + sp[grp][1][j][lane]) + sp[grp][2][j][lane]) + sp[grp][3][j][lane];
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
          const float pv = mn == -INFINITY ? 0.0f : expf(sv[j] - mn);
          sum += pv;
          ps[wid][osmos_acc_row(j) * kMlaVRow + osmos_acc_col(j)] = (_Float16) pv;
        }
      alpha[r] = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
      l[r] = l[r] * alpha[r] + osmos_row_sum(sum), m[r] = mn;
    }
    osmos_wave_barrier();
    const osmos_fa pa = osmos_load_a(ps[wid], kMlaVRow);
#pragma unroll
    for (uint32_t n = 0; n < HY4_MLA_MAX_LATENT / 64; n++) {
      if (n >= ot) break;
#pragma unroll
      for (int j = 0; j < 8; j++) o[n][j] *= alpha[osmos_slot(j)];
      o[n] = osmos_mma(pa, osmos_load_b_s(vt + (wave * ot + n) * 16 * kMlaVRow, kMlaVRow), o[n]);
    }
    osmos_wave_barrier();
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

inline uint64_t scratch_floats(uint32_t heads) {
  return (uint64_t) kTokChunk * heads * kMaxSplits * (HY4_MLA_MAX_LATENT + 2);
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

template <uint32_t N, uint32_t ROW_MAX, uint32_t WAVES>
__global__ __launch_bounds__(WAVES * 32) void mla_split_many_kernel(MlaBatch<N> b, uint32_t slots, uint32_t page_shift,
                                                                    bool q8, uint32_t heads, uint32_t latent,
                                                                    uint32_t rope_dim, uint32_t window, uint32_t pool,
                                                                    float scale, uint32_t splits,
                                                                    float* __restrict__ part_o,
                                                                    float2* __restrict__ part_ml) {
  constexpr uint32_t kT = WAVES * 32;
  __shared__ __attribute__((aligned(16))) float tile[kTileKeys][ROW_MAX];
  __shared__ int64_t srows[kSplitKeys];
  const uint32_t split = blockIdx.x, g = blockIdx.y, ti = blockIdx.z, row = latent + rope_dim;
  const MlaTok& tk = b.t[ti];
  const Keys keys = keys_of(0, tk.pos, window, tk.sel, tk.n_sel, tk.sel_cap, pool, slots, tk.pages, page_shift);
  const uint32_t k0 = split * kSplitKeys;
  const uint32_t wave = threadIdx.x / kLanes, lane = threadIdx.x % kLanes, h = g * WAVES + wave;
  const bool live = h < heads;
  if (k0 >= keys.n) {
    if (live && lane == 0) part_ml[((uint64_t) ti * heads + h) * splits + split] = make_float2(-INFINITY, 0.0f);
    return;
  }
  const uint32_t k1 = k0 + kSplitKeys < keys.n ? k0 + kSplitKeys : keys.n;
  const uint32_t nsplit = k1 - k0;
  if (threadIdx.x < nsplit) srows[threadIdx.x] = keys.row(k0 + threadIdx.x);
  constexpr uint32_t kQ4 = (ROW_MAX + 4 * kLanes - 1) / (4 * kLanes);
  constexpr uint32_t kO4 = HY4_MLA_MAX_LATENT / (4 * kLanes);
  float4 q[kQ4], o[kO4];
  float m = -INFINITY, l = 0.0f;
  const float* qh = tk.qa + (uint64_t) (live ? h : 0) * row;
#pragma unroll
  for (uint32_t j = 0; j < kQ4; j++) {
    const uint32_t d = 4 * (lane + kLanes * j);
    q[j] = d < row ? *(const float4*) (qh + d) : make_float4(0, 0, 0, 0);
  }
#pragma unroll
  for (uint32_t j = 0; j < kO4; j++) o[j] = make_float4(0, 0, 0, 0);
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
        pd[it] = *(const _Float16*) blk;
        const uint16_t* w = (const uint16_t*) (blk + 2 + 4 * c);
        pq[it] = (uint32_t) w[0] | ((uint32_t) w[1] << 16);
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
    if (!live) continue;
    float sc[kTileKeys];
    float mt = m;
    float a[kTileKeys];
#pragma unroll
    for (uint32_t kk = 0; kk < kTileKeys; kk++) {
      a[kk] = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kQ4; j++) {
        const uint32_t d = 4 * (lane + kLanes * j);
        if (d < row) {
          const float4 k4 = *(const float4*) &tile[kk][d];
          a[kk] = fmaf(q[j].x, k4.x, a[kk]), a[kk] = fmaf(q[j].y, k4.y, a[kk]);
          a[kk] = fmaf(q[j].z, k4.z, a[kk]), a[kk] = fmaf(q[j].w, k4.w, a[kk]);
        }
      }
    }
    uint32_t live_n = kTileKeys;
#pragma unroll
    for (uint32_t off = kLanes / 2; off >= kLanes / kTileKeys; off >>= 1) {
      const bool upper = lane & off;
      live_n >>= 1;
#pragma unroll
      for (uint32_t i = 0; i < kTileKeys / 2; i++) {
        if (i >= live_n) break;
        const float send = upper ? a[i] : a[i + live_n], keep = upper ? a[i + live_n] : a[i];
        a[i] = keep + __shfl_xor(send, off, kLanes);
      }
    }
#pragma unroll
    for (uint32_t off = kLanes / kTileKeys / 2; off > 0; off >>= 1) a[0] += __shfl_xor(a[0], off, kLanes);
#pragma unroll
    for (uint32_t kk = 0; kk < kTileKeys; kk++) {
      const float dot = __shfl(a[0], (int) (kk * (kLanes / kTileKeys)), kLanes);
      sc[kk] = kk < nt ? dot * scale : -INFINITY;
      mt = fmaxf(mt, sc[kk]);
    }
    const float alpha = expf(m - mt);
    l *= alpha;
#pragma unroll
    for (uint32_t j = 0; j < kO4; j++) o[j].x *= alpha, o[j].y *= alpha, o[j].z *= alpha, o[j].w *= alpha;
#pragma unroll
    for (uint32_t kk = 0; kk < kTileKeys; kk++) {
      if (kk < nt) {
        const float p = expf(sc[kk] - mt);
        l += p;
#pragma unroll
        for (uint32_t j = 0; j < kO4; j++) {
          const uint32_t d = 4 * (lane + kLanes * j);
          if (d < latent) {
            const float4 v4 = *(const float4*) &tile[kk][d];
            o[j].x = fmaf(p, v4.x, o[j].x), o[j].y = fmaf(p, v4.y, o[j].y);
            o[j].z = fmaf(p, v4.z, o[j].z), o[j].w = fmaf(p, v4.w, o[j].w);
          }
        }
      }
    }
    m = mt;
  }
  if (!live) return;
  const uint64_t idx = ((uint64_t) ti * heads + h) * splits + split;
  if (lane == 0) part_ml[idx] = make_float2(m, l);
  float* po = part_o + idx * latent;
#pragma unroll
  for (uint32_t j = 0; j < kO4; j++) {
    const uint32_t d = 4 * (lane + kLanes * j);
    if (d < latent) *(float4*) (po + d) = o[j];
  }
}

template <uint32_t N>
__global__ __launch_bounds__(kMergeThreads) void mla_merge_many_kernel(
    MlaBatch<N> b, const float* __restrict__ part_o, const float2* __restrict__ part_ml,
    const float* __restrict__ sinks, uint32_t heads, uint32_t latent, uint32_t window, uint32_t pool,
    uint32_t cap_splits) {
  __shared__ float2 sml[kMaxSplits];
  __shared__ float ws[kMaxSplits];
  __shared__ float s_l;
  const uint32_t h = blockIdx.x, ti = blockIdx.y, tid = threadIdx.x;
  const MlaTok& tk = b.t[ti];
  const Keys keys = keys_of(0, tk.pos, window, tk.sel, tk.n_sel, tk.sel_cap, pool, 0);
  const uint32_t splits = (keys.n + kSplitKeys - 1) / kSplitKeys;
  const uint64_t base = ((uint64_t) ti * heads + h) * cap_splits;
  for (uint32_t s = tid; s < splits; s += kMergeThreads) sml[s] = part_ml[base + s];
  __syncthreads();
  if (tid == 0) {
    float m = sinks[h];
    for (uint32_t s = 0; s < splits; s++) m = fmaxf(m, sml[s].x);
    float l = expf(sinks[h] - m);
    for (uint32_t s = 0; s < splits; s++) {
      const float w = expf(sml[s].x - m);
      ws[s] = w;
      l += sml[s].y * w;
    }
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

template <uint32_t N>
inline bool launch_many_n(const MlaTok* toks, uint32_t nt, uint32_t splits, uint32_t slots, uint32_t page_shift,
                          bool q8, uint32_t heads, uint32_t latent, uint32_t rope_dim, uint32_t window, uint32_t pool,
                          float scale, const float* sinks, float* scratch, hipStream_t s) {
  MlaBatch<N> b{};
  for (uint32_t i = 0; i < nt; i++) b.t[i] = toks[i];
  float* part_o = scratch;
  float2* part_ml = (float2*) (scratch + (uint64_t) nt * heads * splits * latent);
  const bool narrow = latent + rope_dim <= kMlaRow;
  if constexpr (N == 1) {
    if (narrow && heads >= 16)
      mla_split_many_kernel<N, kMlaRow, 16><<<dim3(splits, (heads + 15) / 16, nt), 512, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
    else if (narrow)
      mla_split_many_kernel<N, kMlaRow, 8><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
    else
      mla_split_many_kernel<N, kRowMax, 8><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
          b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
  } else if (narrow) {
    mla_split_many_kernel<N, kMlaRow, 8><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
        b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
  } else {
    mla_split_many_kernel<N, kRowMax, 8><<<dim3(splits, (heads + 7) / 8, nt), 256, 0, s>>>(
        b, slots, page_shift, q8, heads, latent, rope_dim, window, pool, scale, splits, part_o, part_ml);
  }
  if (!ok()) return false;
  mla_merge_many_kernel<N><<<dim3(heads, nt), kMergeThreads, 0, s>>>(
      b, part_o, part_ml, sinks, heads, latent, window, pool, splits);
  return ok();
}

inline bool run(const float* qa, const void* cache, uint32_t slots, bool q8, const float* sinks, uint32_t heads,
                uint32_t latent, uint32_t rope_dim, uint32_t window, const int32_t* sel, const int32_t* n_sel,
                uint32_t sel_cap, uint32_t pool, float scale, const int32_t* pos, uint32_t n_tok, float* o_lat,
                float* scratch, bool read, void* stream, const int32_t* pages = nullptr, uint32_t page_shift = 0) {
  if (!qa || !cache || !sinks || !pos || !o_lat || !scratch || !heads || !latent || latent > HY4_MLA_MAX_LATENT ||
      !rope_dim || rope_dim > kMaxRope || !n_tok || (window && window > HY4_MLA_MAX_KEYS) || latent % 4 ||
      rope_dim % 4 || (uintptr_t) cache % 16 || (uintptr_t) qa % 16 ||
      (q8 && (latent % 32 || mla_row_bytes(latent, rope_dim, true) % 16)))
    return false;
  if (sel && (!n_sel || window || !pool || !sel_cap || (uint64_t) sel_cap * pool > HY4_MLA_MAX_KEYS)) return false;
  if (slots && slots < window) return false;
  const hipStream_t s = st(stream);
  if (read && heads % 16 == 0 && latent % 64 == 0 && (latent + rope_dim) % 16 == 0 &&
      latent + rope_dim <= kMlaRow && rope_dim <= 64) {
    const uint32_t row = latent + rope_dim;
    for (uint32_t t0 = 0; t0 < n_tok; t0 += launches::kMaxGridY) {
      const uint32_t nt = n_tok - t0 < launches::kMaxGridY ? n_tok - t0 : launches::kMaxGridY;
      const float* qa0 = qa + (uint64_t) t0 * heads * row;
      const int32_t* sel0 = sel ? sel + (uint64_t) t0 * sel_cap : nullptr;
      const int32_t* nsel0 = n_sel ? n_sel + t0 : nullptr;
      const int32_t* pos0 = pos + t0;
      float* ol0 = o_lat + (uint64_t) t0 * heads * latent;
      if (heads % 64 == 0)
        mla_mm_kernel<4><<<dim3(heads / 64, nt), 512, 0, s>>>(
            qa0, (const uint8_t*) cache, slots, pages, page_shift, q8, sinks, heads, latent, rope_dim, window, sel0,
            nsel0, sel_cap, pool, scale, pos0, ol0);
      else if (heads % 32 == 0)
        mla_mm_kernel<2><<<dim3(heads / 32, nt), 256, 0, s>>>(
            qa0, (const uint8_t*) cache, slots, pages, page_shift, q8, sinks, heads, latent, rope_dim, window, sel0,
            nsel0, sel_cap, pool, scale, pos0, ol0);
      else
        mla_mm_kernel<1><<<dim3(heads / 16, nt), 128, 0, s>>>(
            qa0, (const uint8_t*) cache, slots, pages, page_shift, q8, sinks, heads, latent, rope_dim, window, sel0,
            nsel0, sel_cap, pool, scale, pos0, ol0);
      if (!ok()) return false;
    }
    return true;
  }
  const uint32_t row = latent + rope_dim;
  const uint32_t max_k = window ? window : sel ? sel_cap * pool : HY4_MLA_MAX_KEYS;
  const uint32_t splits = (max_k + kSplitKeys - 1) / kSplitKeys;
  MlaTok buf[kTokChunk];
  for (uint32_t t0 = 0; t0 < n_tok; t0 += kTokChunk) {
    const uint32_t m = n_tok - t0 < kTokChunk ? n_tok - t0 : kTokChunk;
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
  if (!scratch) return false;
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
  for (uint32_t i = 0; i < n_steps; i++) {
    const AttnStep& stp = steps[i];
    const AttnKeys& k = stp.keys;
    if ((uintptr_t) k.k % 16 || (uintptr_t) stp.q % 16) return false;
    const uint32_t sk = d.window ? d.window : k.sel ? k.stride * d.ratio : HY4_MLA_MAX_KEYS;
    for (uint32_t t = 0; t < stp.n_tok; t++) {
      if (m == kTokChunk && !flush()) return false;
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
