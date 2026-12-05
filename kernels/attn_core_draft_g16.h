// DSpark's GQA-16 F32-ring draft attention (ATTN_BLOCK_DRAFT, ATTN_ROWS_F32, HD == 128, G == 16):
// transposed WMMA (S^T = K Q^T, O^T = V^T P^T), 8-wave workgroup owns up to 8 block queries x 16 heads (112 rows)
// sharing one coalesced F32 KV read per fixed kChunk keys, split-K merged with coalesced [tok][kvh][chunk][dim][hrow]
// partials. Single-lane run() and multi-lane run_many() execute the exact same chunks and merge order (0-ULP exact).
#pragma once
#include "block.h"
#include "launch.h"
#include "port.h"

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/q4x_ops.h"
}

namespace attn_df16 {

using launches::ok;
using launches::st;

constexpr int kHead = Q4X_DF_HEAD;     // 128
constexpr int kTile = 16;              // G == 16
constexpr int kCols = kHead / kTile;   // 8
constexpr int kRowLds = kHead + 8;     // 136 f16s/key
constexpr int kKeyLds = kTile + 8;     // 24 f16s/dim
constexpr uint32_t kStep = kTile;      // 16 keys/WMMA step
#ifndef DF16_CHUNK
#define DF16_CHUNK 256
#endif
constexpr uint32_t kChunk = DF16_CHUNK;
static_assert(kChunk >= 128 && (kChunk % kStep) == 0, "kChunk multiple of 16, at least 128");
constexpr uint32_t kGrpMax = 8;        // waves/block: covers DSpark B = 7 in one workgroup
constexpr uint32_t kGrpBatch = 16;     // lane groups per launch
constexpr uint32_t kMergeBatch = 64;   // merged query tokens per launch

typedef osmos_f8 f8;
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

__device__ inline float other_half(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210u,
                                                                  0xfedcba98u, false, false));
}
__device__ inline uint32_t other_half_u(uint32_t v) {
  return (uint32_t) __builtin_amdgcn_permlanex16(0, (int) v, 0x76543210u, 0xfedcba98u, false, false);
}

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

__device__ inline osmos_fb softmax_pack_df(f8 s0, uint32_t lo_m, uint32_t hi_m, uint32_t hf, float scale, float& m,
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
  mx = fmaxf(mx, other_half(mx)) * scale;
  const float mn = fmaxf(m, mx);
  const bool none = mn == -INFINITY;
  alpha = none ? 1.0f : __builtin_amdgcn_exp2f(m - mn);
  const uint32_t sel0 = hf ? 0x01000504u : 0x05040100u, sel1 = hf ? 0x03020706u : 0x07060302u;
  float sum = 0.0f;
  uint32_t own[4];
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const float a = none ? 0.0f : __builtin_amdgcn_exp2f(fmaf(s0[j], scale, -mn));
    const float b = none ? 0.0f : __builtin_amdgcn_exp2f(fmaf(s0[j + 1], scale, -mn));
    sum += a, sum += b;
    own[j / 2] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a, b));
  }
  u32x8 pw;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const uint32_t oth = other_half_u(own[w]);
    pw[2 * w] = osmos_perm(oth, own[w], sel0);
    pw[2 * w + 1] = osmos_perm(oth, own[w], sel1);
  }
  sum += other_half(sum);
  l = l * alpha + sum, m = mn;
  return __builtin_bit_cast(osmos_fb, pw);
}

struct DfGrp {
  const float *q, *kb, *vb, *kr, *vr;
  int32_t pos0, lo0, ctx_from;
  uint32_t nq, nctx, nk, nc, chunk_base, pad;
};
template <uint32_t N>
struct DfGrpBatch {
  DfGrp g[N];
};

template <uint32_t N>
__global__ __launch_bounds__(256) void fa_df16_part_kernel(DfGrpBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                           uint32_t ring_rows, uint32_t window, float scale, float* ml,
                                                           float* po) {
  const DfGrp& gr = b.g[blockIdx.z];
  const uint32_t kvh = blockIdx.x, chunk = blockIdx.y;
  if (chunk >= gr.nc) return;
  const uint32_t wave = (uint32_t) __builtin_amdgcn_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t j0 = chunk * kChunk, j1 = j0 + kChunk < gr.nk ? j0 + kChunk : gr.nk;
  const uint64_t row = (uint64_t) kv_heads * kHead, kvh_off = (uint64_t) kvh * kHead;
  scale *= 1.4426950408889634f;  // log2(e)

  __shared__ __attribute__((aligned(32))) _Float16 ks[kTile * kRowLds], vt[kHead * kKeyLds];
  osmos_fa qa[kCols];
  uint32_t first_vis = 0u;
  if (wave < gr.nq) {
    load_q16(gr.q + (uint64_t) wave * heads * kHead, kvh, hrow, qa);
    const int32_t qp = gr.pos0 + (int32_t) wave;
    const int32_t lo_q = gr.ctx_from > qp - (int32_t) window + 1 ? gr.ctx_from : qp - (int32_t) window + 1;
    first_vis = lo_q > gr.lo0 ? (uint32_t) (lo_q - gr.lo0) : 0u;
  }

  // 256 threads cooperatively load 16 keys x 128 F32 dims = 2 float4s/thread, coalesced along dim
  const uint32_t tid = threadIdx.x, kr = tid >> 4, kd = (tid & 15u) * 8u;
  const float *kr_h = gr.kr + kvh_off + kd, *vr_h = gr.vr + kvh_off + kd;
  const float *kb_h = gr.kb + kvh_off + kd, *vb_h = gr.vb + kvh_off + kd;
  uint32_t rpos = j0 < gr.nctx ? (uint32_t) (((uint64_t) (uint32_t) (gr.lo0 + (int32_t) j0)) % ring_rows) : 0u;

  struct RawF4 {
    float4 k0, k1, v0, v1;
  };
  auto fetch = [&](RawF4& r, uint32_t kb, uint32_t rp0) {
    const uint32_t j = kb + kr;
    if (j >= j1) {
      r.k0 = r.k1 = r.v0 = r.v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else if (j < gr.nctx) {
      uint32_t rp = rp0 + kr;
      if (rp >= ring_rows) rp -= ring_rows;
      const uint64_t off = (uint64_t) rp * row;
      r.k0 = *(const float4*) (kr_h + off);
      r.k1 = *(const float4*) (kr_h + off + 4);
      r.v0 = *(const float4*) (vr_h + off);
      r.v1 = *(const float4*) (vr_h + off + 4);
    } else {
      const uint64_t off = (uint64_t) (j - gr.nctx) * row;
      r.k0 = *(const float4*) (kb_h + off);
      r.k1 = *(const float4*) (kb_h + off + 4);
      r.v0 = *(const float4*) (vb_h + off);
      r.v1 = *(const float4*) (vb_h + off + 4);
    }
  };

  float m = -INFINITY, l = 0.0f;
  f8 o[kCols] = {};
  RawF4 raw;
  fetch(raw, j0, rpos);
  for (uint32_t kb = j0; kb < j1; kb += kStep) {
    __syncthreads();
    _Float16* kdst = ks + kr * kRowLds + kd;
    kdst[0] = (_Float16) raw.k0.x, kdst[1] = (_Float16) raw.k0.y;
    kdst[2] = (_Float16) raw.k0.z, kdst[3] = (_Float16) raw.k0.w;
    kdst[4] = (_Float16) raw.k1.x, kdst[5] = (_Float16) raw.k1.y;
    kdst[6] = (_Float16) raw.k1.z, kdst[7] = (_Float16) raw.k1.w;
    vt[(kd + 0) * kKeyLds + kr] = (_Float16) raw.v0.x, vt[(kd + 1) * kKeyLds + kr] = (_Float16) raw.v0.y;
    vt[(kd + 2) * kKeyLds + kr] = (_Float16) raw.v0.z, vt[(kd + 3) * kKeyLds + kr] = (_Float16) raw.v0.w;
    vt[(kd + 4) * kKeyLds + kr] = (_Float16) raw.v1.x, vt[(kd + 5) * kKeyLds + kr] = (_Float16) raw.v1.y;
    vt[(kd + 6) * kKeyLds + kr] = (_Float16) raw.v1.z, vt[(kd + 7) * kKeyLds + kr] = (_Float16) raw.v1.w;
    __syncthreads();
    if (kb + kStep < j1) {
      rpos += kStep;
      if (rpos >= ring_rows) rpos -= ring_rows;
      fetch(raw, kb + kStep, rpos);
    }
    if (wave < gr.nq) {
      f8 s0 = {};
#pragma unroll
      for (int g = 0; g < kCols; g++) s0 = osmos_mma(osmos_load_a(ks + g * kTile, kRowLds), qa[g], s0);
      const uint32_t lo_m = kb == 0u ? first_vis : 0u;
      const uint32_t hi_m = j1 - kb < kStep ? j1 - kb : kStep;
      float alpha;
      const osmos_fb pb = softmax_pack_df(s0, lo_m, hi_m, hf, scale, m, l, alpha);
      const bool rescale = __any(alpha != 1.0f);
#pragma unroll
      for (int c = 0; c < kCols; c++) {
        f8 x = o[c];
        if (rescale) x = x * alpha;
        o[c] = osmos_mma(osmos_load_a(vt + c * kTile * kKeyLds, kKeyLds), pb, x);
      }
    }
  }
  if (wave >= gr.nq) return;
  const uint32_t cb = (uint32_t) __builtin_amdgcn_readfirstlane((int) (gr.chunk_base + wave * gr.nc));
  const uint32_t nch = (uint32_t) __builtin_amdgcn_readfirstlane((int) gr.nc);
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

struct DfMergeItem {
  float* out;
  uint32_t chunk_base, nc;
};
template <uint32_t N>
struct DfMergeBatch {
  DfMergeItem t[N];
};

template <uint32_t N>
__global__ __launch_bounds__(256) void fa_df16_merge_kernel(DfMergeBatch<N> b, const float* ml, const float* po,
                                                            uint32_t kv_heads) {
  const uint32_t kvh = blockIdx.x >> 3, d0 = (blockIdx.x & 7u) * kTile, ti = blockIdx.y;
  const uint32_t tid = threadIdx.x, di = tid >> 4, hrow = tid & 15u;
  const DfMergeItem& it = b.t[ti];
  const uint32_t nc = it.nc;
  const uint64_t cslot0 = (uint64_t) it.chunk_base * kv_heads + (uint64_t) kvh * nc;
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
        const float w = __builtin_amdgcn_exp2f(p.x - mx);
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
  const uint32_t oh = kvh * kTile + di, od = d0 + hrow;
  it.out[(uint64_t) oh * kHead + od] = sw[di][hrow];
}

inline uint64_t scratch_bytes(uint32_t max_tokens, uint32_t heads, uint32_t max_keys) {
  const uint64_t nc = (max_keys + kChunk - 1) / kChunk;
  return nc * max_tokens * heads * (kHead + 2) * sizeof(float);
}

template <uint32_t N>
inline bool launch_parts(const DfGrp* items, uint32_t n, uint32_t max_nc, uint32_t heads, uint32_t kv_heads,
                         uint32_t ring_rows, uint32_t window, float scale, float* ml, float* po, hipStream_t stream) {
  DfGrpBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.g[i] = items[i];
  fa_df16_part_kernel<N><<<dim3(kv_heads, max_nc, n), 256, 0, stream>>>(b, heads, kv_heads, ring_rows, window, scale,
                                                                        ml, po);
  return ok();
}

template <uint32_t N>
inline bool launch_merges(const DfMergeItem* items, uint32_t n, const float* ml, const float* po, uint32_t kv_heads,
                          hipStream_t stream) {
  DfMergeBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_df16_merge_kernel<N><<<dim3(kv_heads * (kHead / kTile), n), 256, 0, stream>>>(b, ml, po, kv_heads);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_avail, hipStream_t stream) {
  if (!scratch || d.dk != kHead || d.heads / d.kv_heads != kTile || !d.slots || !d.window) return false;
  const uint64_t qs = (uint64_t) d.heads * kHead;
  const uint64_t cap_chunks = (scratch_avail / sizeof(float)) / ((uint64_t) d.heads * (kHead + 2));
  const float scale = d.scaling > 0.0f ? d.scaling : 1.0f / sqrtf((float) kHead);

  DfGrp grps[kGrpBatch];
  DfMergeItem merges[kMergeBatch];
  uint32_t n_grp = 0, n_mrg = 0, max_nc = 0;
  uint64_t used_chunks = 0;

  auto flush = [&]() -> bool {
    if (!n_mrg) return true;
    float* ml = scratch;
    float* po = scratch + used_chunks * d.heads * 2;
    const bool rp = n_grp <= 8
                        ? launch_parts<8>(grps, n_grp, max_nc, d.heads, d.kv_heads, d.slots, d.window, scale, ml, po,
                                          stream)
                        : launch_parts<kGrpBatch>(grps, n_grp, max_nc, d.heads, d.kv_heads, d.slots, d.window, scale,
                                                  ml, po, stream);
    if (!rp) return false;
    const bool rm = n_mrg <= 8 ? launch_merges<8>(merges, n_mrg, ml, po, d.kv_heads, stream)
                               : launch_merges<kMergeBatch>(merges, n_mrg, ml, po, d.kv_heads, stream);
    n_grp = n_mrg = max_nc = 0;
    used_chunks = 0;
    return rm;
  };

  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
    const int32_t pos0 = (int32_t) stp.pos0, ctx_from = (int32_t) k.key0;
    if (ctx_from < 0 || ctx_from > pos0 || ctx_from < pos0 - (int32_t) d.slots || stp.n_tok > d.window) return false;
    for (uint32_t q0 = 0; q0 < stp.n_tok; q0 += kGrpMax) {
      const uint32_t nq = stp.n_tok - q0 < kGrpMax ? stp.n_tok - q0 : kGrpMax;
      const int32_t qp0 = pos0 + (int32_t) q0;
      const int32_t lo0 = ctx_from > qp0 - (int32_t) d.window + 1 ? ctx_from : qp0 - (int32_t) d.window + 1;
      const uint32_t nctx = pos0 > lo0 ? (uint32_t) (pos0 - lo0) : 0u;
      const uint32_t nk = nctx + stp.n_tok;
      const uint32_t nc = (nk + kChunk - 1) / kChunk;
      const uint64_t need = (uint64_t) nq * nc;
      if (need > cap_chunks) return false;
      if (n_mrg && (used_chunks + need > cap_chunks || n_grp == kGrpBatch || n_mrg + nq > kMergeBatch)) {
        if (!flush()) return false;
      }
      const uint32_t cb0 = (uint32_t) used_chunks;
      used_chunks += need;
      grps[n_grp++] = {stp.q + q0 * qs, k.own_k, k.own_v, (const float*) k.k, (const float*) k.v,
                       qp0,             lo0,     ctx_from, nq,                nctx,
                       nk,              nc,      cb0,      0u};
      if (nc > max_nc) max_nc = nc;
      for (uint32_t j = 0; j < nq; j++) merges[n_mrg++] = {stp.out + (q0 + j) * qs, cb0 + j * nc, nc};
    }
  }
  return flush();
}

}  // namespace attn_df16
