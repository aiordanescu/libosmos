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

template <uint32_t N>
__global__ __launch_bounds__(32) void fa_dec16_one_kernel(DecOneBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                          uint32_t page_shift, float scale, float* ml, float* po) {
  const DecOne& it = b.t[blockIdx.z];
  if (blockIdx.y >= it.n_ch) return;
  const uint32_t chunk = it.c0 + blockIdx.y, kvh = blockIdx.x;
  const uint32_t k0 = chunk_start(chunk), clen = chunk_len(chunk), len = it.pos + 1;
  if (k0 >= len) return;
  const uint32_t k1 = k0 + clen < len ? k0 + clen : len;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, hrow = lane & 15u;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t *kc_h = it.kc + kvh_off, *vc_h = it.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  __shared__ __attribute__((aligned(32))) _Float16 vt[kHead * kKeyLds];
  osmos_fa qa[kCols];
  load_q16(it.q, kvh, hrow, qa);

  // V loader mapping: 32 threads load 64 Q8_0 blocks (2 blocks/thread: 4 consecutive lanes read 136B of one key)
  const uint32_t vb = lane & 3u, vr0 = lane >> 2, vr1 = vr0 + 8u, vd0 = vb * Q4X_KV_BLOCK;
  const uint32_t voff0 = vr0 * (uint32_t) row + vb * Q4X_KV_BLOCK_BYTES;
  const uint32_t voff1 = vr1 * (uint32_t) row + vb * Q4X_KV_BLOCK_BYTES;
  const uint32_t kroff = hrow * (uint32_t) row;

  float m = -INFINITY, l = 0.0f;
  f8 o[kCols] = {};
  const bool one_page = !it.pages || (1u << page_shift) >= clen;
  const uint64_t p0_off = one_page ? phys_row16(k0, it.pages, page_shift) * row : 0ull;
  for (uint32_t kb = k0; kb < k1; kb += kStep) {
    const uint32_t rem = k1 - kb;
    const uint64_t off = one_page ? p0_off + (uint64_t) (kb - k0) * row : phys_row16(kb, it.pages, page_shift) * row;
    const uint8_t *bk = kc_h + off, *bv = vc_h + off;

    // issue V global loads up front so DRAM latency overlaps with K dequant + 8 QK WMMAs + softmax
    _Float16 vs0 = (_Float16) 0.0f, vs1 = (_Float16) 0.0f;
    uint64_t vq0[4] = {}, vq1[4] = {};
    if (rem >= kStep || vr0 < rem) {
      vs0 = *(const _Float16*) (bv + voff0);
      __builtin_memcpy(vq0, bv + voff0 + 2, 32);
    }
    if (rem >= kStep || vr1 < rem) {
      vs1 = *(const _Float16*) (bv + voff1);
      __builtin_memcpy(vq1, bv + voff1 + 2, 32);
    }

    // K dequants directly into WMMA operand A registers (zero LDS traffic for K)
    f8 s0 = {};
    const bool k_ok = rem >= kStep || hrow < rem;
#pragma unroll
    for (int blk = 0; blk < kHead / Q4X_KV_BLOCK; blk++) {
      osmos_fa ka0 = {}, ka1 = {};
      if (k_ok) {
        const uint8_t* p = bk + kroff + blk * Q4X_KV_BLOCK_BYTES;
        const float sk = (float) *(const _Float16*) p;
        uint64_t q0, q1, q2, q3;
        __builtin_memcpy(&q0, p + 2, 8);
        __builtin_memcpy(&q1, p + 10, 8);
        __builtin_memcpy(&q2, p + 18, 8);
        __builtin_memcpy(&q3, p + 26, 8);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          ka0[j] = (_Float16) (sk * (float) (int8_t) (q0 >> (8 * j)));
          ka0[8 + j] = (_Float16) (sk * (float) (int8_t) (q1 >> (8 * j)));
          ka1[j] = (_Float16) (sk * (float) (int8_t) (q2 >> (8 * j)));
          ka1[8 + j] = (_Float16) (sk * (float) (int8_t) (q3 >> (8 * j)));
        }
      }
      s0 = osmos_mma(ka0, qa[2 * blk], s0);
      s0 = osmos_mma(ka1, qa[2 * blk + 1], s0);
    }

    float alpha;
    const osmos_fb pb = softmax_pack16(s0, rem, hf, scale, m, l, alpha);

    // store V^T to LDS straight from VGPRs (compile-time w avoids private-memory spill of vq0/vq1)
    const float fvs0 = (float) vs0, fvs1 = (float) vs1;
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const uint64_t q0 = vq0[w], q1 = vq1[w];
      const uint32_t dbase = vd0 + (uint32_t) w * 8u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        vt[(dbase + j) * kKeyLds + vr0] = (_Float16) (fvs0 * (float) (int8_t) (q0 >> (8 * j)));
        vt[(dbase + j) * kKeyLds + vr1] = (_Float16) (fvs1 * (float) (int8_t) (q1 >> (8 * j)));
      }
    }
    osmos_wave_barrier();
    pv_accum16(vt, pb, alpha, o);
    osmos_wave_barrier();
  }
  store_partial16(ml, po, kv_heads, kvh, hrow, hf, it.chunk_base, it.nc, chunk, m, l, o);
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
    uint64_t kq, vq;
    _Float16 ksc, vsc;
  };
  const bool one_page = !gr.pages || (1u << page_shift) >= clen;
  const uint64_t p0_off = one_page ? phys_row16(k0, gr.pages, page_shift) * row : 0ull;
  auto fetch = [&](Raw1& r, uint32_t kb) {
    const uint64_t off = one_page ? p0_off + (uint64_t) (kb - k0) * row : phys_row16(kb, gr.pages, page_shift) * row;
    const uint8_t *bk = kc_h + off, *bv = vc_h + off;
    r.ksc = *(const _Float16*) (bk + k_boff);
    __builtin_memcpy(&r.kq, bk + k_qoff, kLoad);
    r.vsc = *(const _Float16*) (bv + v_boff);
    __builtin_memcpy(&r.vq, bv + v_qoff, kLoad);
  };

  float m = -INFINITY, l = 0.0f;
  f8 o[kCols] = {};
  Raw1 raw;
  fetch(raw, k0);
  for (uint32_t kb = k0; kb < k1; kb += kStep) {
    __syncthreads();
    const float sk = (float) raw.ksc, sv = (float) raw.vsc;
#pragma unroll
    for (int j = 0; j < kLoad; j++) {
      ks[kr * kRowLds + kd + j] = (_Float16) (sk * (float) (int8_t) (raw.kq >> (8 * j)));
      vt[(vd + j) * kKeyLds + vr] = (_Float16) (sv * (float) (int8_t) (raw.vq >> (8 * j)));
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

template <uint32_t N>
__global__ __launch_bounds__(256) void fa_dec16_merge_kernel(DecMergeBatch<N> b, const float* ml, const float* po,
                                                             uint32_t heads, uint32_t kv_heads, uint32_t gate_span) {
  const uint32_t kvh = blockIdx.x >> 3, d0 = (blockIdx.x & 7u) * kTile, ti = blockIdx.y;
  const uint32_t tid = threadIdx.x, di = tid >> 4, hrow = tid & 15u;
  const DecMergeItem& it = b.t[ti];
  const float merged = merge_partial16(ml, po, kv_heads, kvh, d0, di, hrow, it.chunk_base, it.nc);
  const uint32_t oh = kvh * kTile + di, od = d0 + hrow;
  const uint64_t hi = (uint64_t) oh * kHead + od;
  const float out_v = merged * sigmoid(it.gate[hi / gate_span]);
  it.out[hi] = out_v;
  if (it.x16) {
    const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
    x16_side(side, hi, out_v);
  }
}

template <uint32_t N>
inline bool launch_ones(const DecOne* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                        uint32_t psh, float scale, float* ml, float* po, hipStream_t stream) {
  DecOneBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_dec16_one_kernel<N><<<dim3(kv_heads, max_ch, n), 32, 0, stream>>>(b, heads, kv_heads, psh, scale, ml, po);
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
  fa_dec16_merge_kernel<N><<<dim3(kv_heads * (kHead / kTile), n), 256, 0, stream>>>(b, ml, po, heads, kv_heads,
                                                                                     gate_span);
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
