// the drafters' attention (the attention core's ATTN_BLOCK_DRAFT, docs/attention-core.md C3): a block's queries against
// the ring's context and the block's own keys, not causal (DFlash's alone causal when its desc says so) - each family's
// kernel moved whole, its bits: Inkling's MTP
// (ink2_mtp_attn's: an f16 ring, spans merged in order) and Qwen's DFlash (q4x_df_attn's: an F32 ring, one softmax a
// (query, head))
#pragma once
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"

extern "C" {
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/ink2/mtp.h"
}

namespace attn_mtp {

using launches::kThreads;
using launches::ok;
using launches::st;

// a (KV head, span of keys, queries): the queries' heads of the KV head at once - each key read once for their rows
// (qpb queries times the heads a KV head serves) - a tile of kTile keys at a time, its keys then its values staged in
// LDS by every thread's independent loads: the rows' scores, then a running softmax over the span (each row's max,
// sum and weighted values rescaled as its max grows) - the span's partial a row. keys by position from the earliest
// any query sees (its window's start, or ctx_from), then the block's own; a context key past a query's window -inf
// for it
constexpr uint32_t kTile = 32, kHead = INK2_MTP_HEAD, kRows = INK2_MTP_ATTN_ROWS;
constexpr uint32_t kTilePad = kTile + 1, kHeadPad = kHead + 1;  // +1 eliminates 32-way/8-way LDS bank conflicts
constexpr uint32_t kSpans = 80;  // gfx1151's 40 CUs, two blocks each, over the KV heads and the queries
constexpr uint32_t kKeyGroups = kThreads / kTile, kValHalves = kThreads / kHead;
template <uint32_t MaxRows>
__device__ inline void attn_part_body(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb,
                                      const _Float16* kr, const _Float16* vr, uint32_t ring_rows, const int32_t* pages,
                                      uint32_t page_shift, int32_t lo, int32_t ctx_from, uint32_t heads,
                                      uint32_t kv_heads, uint32_t window, float sc_val, uint32_t span, uint32_t qpb,
                                      uint32_t qb, float* part, uint32_t spans) {
  static_assert(MaxRows <= kRows && MaxRows % kValHalves == 0, "MaxRows bounds");
  __shared__ float qv[MaxRows][kHead], tile[kHead * kTilePad], sc[MaxRows][kTilePad], scale[MaxRows];
  const uint32_t g = blockIdx.x, grp = heads / kv_heads, q0 = qb * qpb, row = kv_heads * kHead,
                 rows = (q0 + qpb < n_q ? qpb : n_q - q0) * grp;
  const uint32_t nctx = (uint32_t) (pos0 - lo), nk = nctx + n_q, j0 = blockIdx.y * span,
                 j1 = j0 + span < nk ? j0 + span : nk;
  for (uint32_t i = threadIdx.x; i < rows * kHead; i += kThreads) {
    const uint32_t r = i / kHead, qi = q0 + r / grp, h = g * grp + r % grp;
    qv[r][i % kHead] = q[((uint64_t) qi * heads + h) * kHead + i % kHead];
  }
  // a tile's key (or value) j's dims d .. d + kPer: the ring's (or paged pool's) f16, or the block's F32; 0 past span
  constexpr uint32_t kPer = kTile * kHead / kThreads;
  const uint32_t lk = threadIdx.x / (kHead / kPer), ld = threadIdx.x % (kHead / kPer) * kPer;
  const uint32_t page_mask = pages ? (1u << page_shift) - 1u : 0u;
  auto stage = [&](const _Float16* ring, const float* blk, uint32_t t0, bool transpose) {
    const uint32_t j = t0 + lk;
    float x[kPer];
    if (j >= j1) {
#pragma unroll
      for (uint32_t i = 0; i < kPer; i++) x[i] = 0.0f;
    } else if (j < nctx) {
      const uint32_t lp = (uint32_t) (lo + (int32_t) j);
      const uint64_t prow = pages ? (((uint64_t) (uint32_t) pages[lp >> page_shift] << page_shift) + (lp & page_mask))
                                  : (uint64_t) (lp % ring_rows);
      const _Float16* p = ring + prow * row + g * kHead + ld;
      if (((uintptr_t) p & 15u) == 0u) {
        const uint4* v = (const uint4*) p;
        const uint4 a = v[0], b = v[1];
        _Float16 h[kPer];
        __builtin_memcpy(h, &a, 16);
        __builtin_memcpy(h + 8, &b, 16);
#pragma unroll
        for (uint32_t i = 0; i < kPer; i++) x[i] = (float) h[i];
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kPer; i++) x[i] = (float) p[i];
      }
    } else {
      const float* p = blk + (uint64_t) (j - nctx) * row + g * kHead + ld;
      if (((uintptr_t) p & 15u) == 0u) {
        const float4* v = (const float4*) p;
#pragma unroll
        for (uint32_t i = 0; i < kPer / 4; i++) {
          const float4 f = v[i];
          x[4 * i] = f.x, x[4 * i + 1] = f.y, x[4 * i + 2] = f.z, x[4 * i + 3] = f.w;
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kPer; i++) x[i] = p[i];
      }
    }
    if (transpose) {
#pragma unroll
      for (uint32_t i = 0; i < kPer; i++) tile[(ld + i) * kTilePad + lk] = x[i];
    } else {
      float* dst = tile + lk * kHeadPad + ld;
#pragma unroll
      for (uint32_t i = 0; i < kPer; i++) dst[i] = x[i];
    }
  };
  const uint32_t kl = threadIdx.x % kTile, kg = threadIdx.x / kTile;  // scores: a key, rows kg, kg + kKeyGroups, ..
  const uint32_t dl = threadIdx.x % kHead, dh = threadIdx.x / kHead;  // values: a dim, rows dh, dh + kValHalves, ..
  float m = -INFINITY, l = 0.0f, acc[MaxRows / kValHalves];
#pragma unroll
  for (uint32_t k = 0; k < MaxRows / kValHalves; k++) acc[k] = 0.0f;
  const float def_sc = 1.0f / sqrtf((float) kHead);
  const bool use_div = sc_val == def_sc;
  for (uint32_t t0 = j0; t0 < j1; t0 += kTile) {
    __syncthreads();  // the last tile's values read
    stage(kr, kb, t0, true);
    __syncthreads();
    const uint32_t j = t0 + kl;
    for (uint32_t r = kg; r < rows; r += kKeyGroups) {
      float dot = 0.0f;
#pragma unroll 8
      for (uint32_t d = 0; d < kHead; d++) dot += qv[r][d] * tile[d * kTilePad + kl];
      const int64_t qp = (int64_t) pos0 + (int64_t) (q0 + r / grp);
      const int64_t w_lo = window ? qp - (int64_t) window + 1 : (int64_t) ctx_from;
      const int64_t from = w_lo > ctx_from ? w_lo : (int64_t) ctx_from;
      sc[r][kl] = j >= j1 || (j < nctx && (int64_t) lo + (int64_t) j < from)
                      ? -INFINITY
                      : (use_div ? dot / sqrtf((float) kHead) : dot * sc_val);
    }
    __syncthreads();  // the scores written, the keys read
    stage(vr, vb, t0, false);
    if (threadIdx.x < rows) {  // a row's running max and sum, its weights in place
      const uint32_t r = threadIdx.x;
      float tm = m;
#pragma unroll 8
      for (uint32_t i = 0; i < kTile; i++) tm = fmaxf(tm, sc[r][i]);
      const float a = tm == -INFINITY ? 1.0f : expf(m - tm);
      float sum = 0.0f;
#pragma unroll 4
      for (uint32_t i = 0; i < kTile; i++) {
        const float w = sc[r][i] == -INFINITY ? 0.0f : expf(sc[r][i] - tm);
        sc[r][i] = w, sum += w;
      }
      l = l * a + sum, m = tm, scale[r] = a;
    }
    __syncthreads();
    for (uint32_t k = 0, r = dh; r < rows; k++, r += kValHalves) {
      float o = acc[k] * scale[r];
#pragma unroll 8
      for (uint32_t i = 0; i < kTile; i++) o += sc[r][i] * tile[i * kHeadPad + dl];
      acc[k] = o;
    }
  }
  for (uint32_t k = 0, r = dh; r < rows; k++, r += kValHalves) {
    const uint32_t qi = q0 + r / grp, h = g * grp + r % grp;
    part[(((uint64_t) qi * heads + h) * spans + blockIdx.y) * (kHead + 2) + 2 + dl] = acc[k];
  }
  if (threadIdx.x < rows) {
    const uint32_t r = threadIdx.x, qi = q0 + r / grp, h = g * grp + r % grp;
    float* pp = part + (((uint64_t) qi * heads + h) * spans + blockIdx.y) * (kHead + 2);
    pp[0] = m, pp[1] = l;
  }
}

template <uint32_t MaxRows>
__global__ __launch_bounds__(kThreads) void attn_part_kernel(const float* q, uint32_t n_q, int32_t pos0,
                                                             const float* kb, const float* vb, const _Float16* kr,
                                                             const _Float16* vr, uint32_t ring_rows,
                                                             const int32_t* pages, uint32_t page_shift, int32_t lo,
                                                             int32_t ctx_from, uint32_t heads, uint32_t kv_heads,
                                                             uint32_t window, float sc_val, uint32_t span, uint32_t qpb,
                                                             float* part, uint32_t spans) {
  attn_part_body<MaxRows>(q, n_q, pos0, kb, vb, kr, vr, ring_rows, pages, page_shift, lo, ctx_from, heads, kv_heads,
                          window, sc_val, span, qpb, blockIdx.z, part, spans);
}

// a (query, head)'s chunks merged in order: out = sum o_c e^(m_c - M) / sum l_c e^(m_c - M)
__device__ inline void attn_merge_body(const float* part, uint32_t chunks, float* out) {
  const uint32_t d = threadIdx.x;
  const float* pp = part + (uint64_t) blockIdx.x * chunks * (kHead + 2);
  float M = -INFINITY;
  for (uint32_t c = 0; c < chunks; c++) M = fmaxf(M, pp[c * (kHead + 2)]);
  float L = 0.0f, O = 0.0f;
  for (uint32_t c = 0; c < chunks; c++) {
    const float m = pp[c * (kHead + 2)];
    if (m == -INFINITY) continue;
    const float w = expf(m - M);
    L += pp[c * (kHead + 2) + 1] * w, O += pp[c * (kHead + 2) + 2 + d] * w;
  }
  out[(uint64_t) blockIdx.x * kHead + d] = O / L;
}

__global__ __launch_bounds__(kHead) void attn_merge_kernel(const float* part, uint32_t chunks, float* out) {
  attn_merge_body(part, chunks, out);
}

static_assert(kThreads % kTile == 0 && kThreads % kHead == 0 && kTile * kHead % kThreads == 0 && kRows <= kThreads,
              "the attention's threads: whole groups a key and a dim, a tile's staging even, a thread a row");

inline uint64_t scratch_bytes(uint32_t n_q, uint32_t heads, uint32_t kv_heads) {
  return kv_heads ? (uint64_t) n_q * heads * ((kSpans + kv_heads - 1) / kv_heads) * (kHead + 2) * sizeof(float) : 0;
}

inline bool run(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb,
                const uint16_t* kr, const uint16_t* vr, uint32_t ring_rows, int32_t ctx_from, uint32_t heads,
                uint32_t kv_heads, uint32_t window, float scale, float* scratch, float* out, void* stream,
                const int32_t* pages = nullptr, uint32_t page_shift = 0) {
  if (!q || !kb || !vb || !kr || !vr || !scratch || !out || !n_q || !heads || !kv_heads || heads % kv_heads ||
      !std::isfinite(scale) || !(scale > 0.0f) || (uint64_t) n_q * (heads / kv_heads) > kRows || ctx_from < 0 ||
      ctx_from > pos0 || (!pages && (uint64_t) (pos0 - ctx_from) > ring_rows))
    return false;
  const int64_t w_lo = window ? (int64_t) pos0 - (int64_t) window + 1 : (int64_t) ctx_from;
  const int32_t lo = w_lo > ctx_from ? (int32_t) w_lo : ctx_from;
  const uint32_t nk = (uint32_t) (pos0 - lo) + n_q, tiles = (nk + kTile - 1) / kTile,
                 most = (kSpans + kv_heads - 1) / kv_heads, per = (tiles + most - 1) / most,
                 spans = (tiles + per - 1) / per;
  /* a short context's few spans: the queries apart too, to fill the GPU's blocks (each apart reads the keys again) */
  const uint32_t want = (kSpans + kv_heads * spans - 1) / (kv_heads * spans), split = want < n_q ? want : n_q,
                 qpb = (n_q + split - 1) / split;
  const uint32_t max_rows = qpb * (heads / kv_heads);
  const dim3 gr(kv_heads, spans, (n_q + qpb - 1) / qpb);
  if (max_rows <= 16u)
    attn_part_kernel<16u><<<gr, kThreads, 0, st(stream)>>>(
        q, n_q, pos0, kb, vb, (const _Float16*) kr, (const _Float16*) vr, ring_rows, pages, page_shift, lo, ctx_from,
        heads, kv_heads, window, scale, per * kTile, qpb, scratch, spans);
  else if (max_rows <= 32u)
    attn_part_kernel<32u><<<gr, kThreads, 0, st(stream)>>>(
        q, n_q, pos0, kb, vb, (const _Float16*) kr, (const _Float16*) vr, ring_rows, pages, page_shift, lo, ctx_from,
        heads, kv_heads, window, scale, per * kTile, qpb, scratch, spans);
  else
    attn_part_kernel<kRows><<<gr, kThreads, 0, st(stream)>>>(
        q, n_q, pos0, kb, vb, (const _Float16*) kr, (const _Float16*) vr, ring_rows, pages, page_shift, lo, ctx_from,
        heads, kv_heads, window, scale, per * kTile, qpb, scratch, spans);
  if (!ok()) return false;
  attn_merge_kernel<<<n_q * heads, kHead, 0, st(stream)>>>(scratch, spans, out);
  return ok();
}

// Multi-sequence batched Inkling MTP attention: runs up to kManyMax independent sequences in one part + merge pair,
// using each sequence's exact span/qpb partitioning for 0-ULP bit-exactness with run().
constexpr uint32_t kManyMax = 16;

struct MtpItem {
  const float *q, *kb, *vb;
  const _Float16 *kr, *vr;
  const int32_t* pages;
  float *part, *out;
  uint32_t n_q, span, spans, qpb, n_qb;
  int32_t pos0, lo, ctx_from;
};

template <uint32_t N>
struct MtpBatch {
  MtpItem it[N];
};

template <uint32_t N, uint32_t MaxRows>
__global__ __launch_bounds__(kThreads) void attn_part_many_kernel(MtpBatch<N> b, uint32_t ring_rows,
                                                                  uint32_t page_shift, uint32_t heads,
                                                                  uint32_t kv_heads, uint32_t window, float sc_val,
                                                                  uint32_t max_qb) {
  const uint32_t bi = blockIdx.z / max_qb, qb = blockIdx.z % max_qb;
  const MtpItem& it = b.it[bi];
  if (blockIdx.y >= it.spans || qb >= it.n_qb) return;
  attn_part_body<MaxRows>(it.q, it.n_q, it.pos0, it.kb, it.vb, it.kr, it.vr, ring_rows, it.pages, page_shift, it.lo,
                          it.ctx_from, heads, kv_heads, window, sc_val, it.span, it.qpb, qb, it.part, it.spans);
}

template <uint32_t N>
__global__ __launch_bounds__(kHead) void attn_merge_many_kernel(MtpBatch<N> b, uint32_t heads) {
  const MtpItem& it = b.it[blockIdx.y];
  if (blockIdx.x >= it.n_q * heads) return;
  attn_merge_body(it.part, it.spans, it.out);
}

template <uint32_t N>
inline bool launch_many(const MtpItem* items, uint32_t m, uint32_t max_spans, uint32_t max_qb, uint32_t max_nq,
                        uint32_t max_rows, uint32_t ring_rows, uint32_t page_shift, uint32_t heads, uint32_t kv_heads,
                        uint32_t window, float scale, hipStream_t ss) {
  MtpBatch<N> b{};
  for (uint32_t i = 0; i < m; i++) b.it[i] = items[i];
  const dim3 gr(kv_heads, max_spans, max_qb * m);
  if (max_rows <= 16u)
    attn_part_many_kernel<N, 16u><<<gr, kThreads, 0, ss>>>(b, ring_rows, page_shift, heads, kv_heads, window, scale,
                                                           max_qb);
  else if (max_rows <= 32u)
    attn_part_many_kernel<N, 32u><<<gr, kThreads, 0, ss>>>(b, ring_rows, page_shift, heads, kv_heads, window, scale,
                                                           max_qb);
  else
    attn_part_many_kernel<N, kRows><<<gr, kThreads, 0, ss>>>(b, ring_rows, page_shift, heads, kv_heads, window, scale,
                                                             max_qb);
  if (!ok()) return false;
  attn_merge_many_kernel<N><<<dim3(max_nq * heads, m), kHead, 0, ss>>>(b, heads);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_bytes_avail, hipStream_t ss) {
  if (!scratch) return false;
  const uint32_t page_shift = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t per_step = scratch_bytes(d.max_tokens, d.heads, d.kv_heads);
  const uint32_t cap = per_step ? (uint32_t) (scratch_bytes_avail / per_step) : 0;
  if (!cap) return false;
  for (uint32_t i = 0; i < n_steps; i++) {
    const AttnStep& s = steps[i];
    const int32_t pos0 = (int32_t) s.pos0, ctx_from = (int32_t) s.keys.key0;
    if (ctx_from < 0 || ctx_from > pos0 || (!s.keys.block_table && (uint64_t) (pos0 - ctx_from) > d.slots) ||
        (uint64_t) s.n_tok * (d.heads / d.kv_heads) > kRows)
      return false;
  }
  const uint32_t chunk = cap < kManyMax ? cap : kManyMax;
  const uint32_t most = (kSpans + d.kv_heads - 1) / d.kv_heads;
  const uint32_t grp = d.heads / d.kv_heads;
  for (uint32_t a = 0; a < n_steps; a += chunk) {
    const uint32_t m = n_steps - a < chunk ? n_steps - a : chunk;
    if (m == 1) {
      const AttnStep& s = steps[a];
      if (!run(s.q, s.n_tok, (int32_t) s.pos0, s.keys.own_k, s.keys.own_v, (const uint16_t*) s.keys.k,
               (const uint16_t*) s.keys.v, d.slots, (int32_t) s.keys.key0, d.heads, d.kv_heads, d.window, d.scaling,
               scratch, s.out, ss, s.keys.block_table, page_shift))
        return false;
      continue;
    }
    MtpItem items[kManyMax];
    uint32_t max_spans = 0, max_qb = 0, max_nq = 0, max_rows = 0;
    for (uint32_t i = 0; i < m; i++) {
      const AttnStep& s = steps[a + i];
      const int32_t pos0 = (int32_t) s.pos0, ctx_from = (int32_t) s.keys.key0;
      const int64_t w_lo = d.window ? (int64_t) pos0 - (int64_t) d.window + 1 : (int64_t) ctx_from;
      const int32_t lo = w_lo > ctx_from ? (int32_t) w_lo : ctx_from;
      const uint32_t nk = (uint32_t) (pos0 - lo) + s.n_tok, tiles = (nk + kTile - 1) / kTile,
                     per = (tiles + most - 1) / most, spans = (tiles + per - 1) / per;
      const uint32_t want = (kSpans + d.kv_heads * spans - 1) / (d.kv_heads * spans),
                     split = want < s.n_tok ? want : s.n_tok, qpb = (s.n_tok + split - 1) / split,
                     n_qb = (s.n_tok + qpb - 1) / qpb;
      items[i] = {s.q, s.keys.own_k, s.keys.own_v, (const _Float16*) s.keys.k, (const _Float16*) s.keys.v,
                  s.keys.block_table, (float*) ((uint8_t*) scratch + (uint64_t) i * per_step), s.out, s.n_tok,
                  per * kTile, spans, qpb, n_qb, pos0, lo, ctx_from};
      if (spans > max_spans) max_spans = spans;
      if (n_qb > max_qb) max_qb = n_qb;
      if (s.n_tok > max_nq) max_nq = s.n_tok;
      if (qpb * grp > max_rows) max_rows = qpb * grp;
    }
    const bool r = m <= 8 ? launch_many<8>(items, m, max_spans, max_qb, max_nq, max_rows, d.slots, page_shift, d.heads,
                                           d.kv_heads, d.window, d.scaling, ss)
                          : launch_many<kManyMax>(items, m, max_spans, max_qb, max_nq, max_rows, d.slots, page_shift,
                                                  d.heads, d.kv_heads, d.window, d.scaling, ss);
    if (!r) return false;
  }
  return true;
}

}  // namespace attn_mtp

namespace attn_df {

using launches::kThreads;
using launches::ok;
using launches::st;

// a block a (query, head): plain fallback for extreme ring sizes past tiled LDS budget (no __launch_bounds__ so
// compiler unrolls d=0..127 with full MLP). causal: query qi's own keys the block's places 0 .. qi alone (Qwen4's
// DFlash2), the context the same; else every place's (the keys past it are not read)
__device__ inline void attn_plain_body(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb,
                                       const float* kr, const float* vr, uint32_t ring_rows, int32_t ctx_from,
                                       uint32_t heads, uint32_t kv_heads, uint32_t window, float scale, bool causal,
                                       float* out, float* lds) {
  __shared__ float qv[Q4X_DF_HEAD], red[kThreads];
  const uint32_t qi = blockIdx.x, h = blockIdx.y, g = h / (heads / kv_heads), row = kv_heads * Q4X_DF_HEAD;
  const int32_t qp = pos0 + (int32_t) qi;
  const int32_t lo = ctx_from > qp - (int32_t) window + 1 ? ctx_from : qp - (int32_t) window + 1;
  const uint32_t nctx = pos0 > lo ? (uint32_t) (pos0 - lo) : 0, nk = nctx + (causal ? qi + 1 : n_q);
  const float* qh = q + ((uint64_t) qi * heads + h) * Q4X_DF_HEAD;
  for (uint32_t d = threadIdx.x; d < Q4X_DF_HEAD; d += kThreads) qv[d] = qh[d];
  __syncthreads();
  float mx = -INFINITY;
  for (uint32_t j = threadIdx.x; j < nk; j += kThreads) {
    const float* k = j < nctx ? kr + (uint64_t) ((uint64_t) (lo + (int32_t) j) % ring_rows) * row + g * Q4X_DF_HEAD
                              : kb + (uint64_t) (j - nctx) * row + g * Q4X_DF_HEAD;
    float s = 0.0f;
    for (uint32_t d = 0; d < Q4X_DF_HEAD; d++) s = s + qv[d] * k[d];
    lds[j] = s * scale;
    mx = fmaxf(mx, lds[j]);
  }
  mx = block_max<kThreads>(mx, red);
  float sum = 0.0f;
  for (uint32_t j = threadIdx.x; j < nk; j += kThreads) {
    lds[j] = expf(lds[j] - mx);
    sum = sum + lds[j];
  }
  sum = block_sum<kThreads>(sum, red);
  for (uint32_t d = threadIdx.x; d < Q4X_DF_HEAD; d += kThreads) {
    float o = 0.0f;
    for (uint32_t j = 0; j < nk; j++) {
      const float* v = j < nctx ? vr + (uint64_t) ((uint64_t) (lo + (int32_t) j) % ring_rows) * row + g * Q4X_DF_HEAD
                                : vb + (uint64_t) (j - nctx) * row + g * Q4X_DF_HEAD;
      o = o + lds[j] / sum * v[d];
    }
    out[((uint64_t) qi * heads + h) * Q4X_DF_HEAD + d] = o;
  }
}

// Coalesced GQA-grouped tiled draft attention: GB query heads of the same KV head share one coalesced float4 LDS tile
// of kTile=32 K/V rows (4x fewer DRAM reads for GQA-4, 100% coalesced K loads, zero LDS bank conflicts via stride 129),
// preserving exact sequential d=0..127 dot, block_sum<256> softmax, lds[j]/sum division, and j=0..nk-1 V sum (0-ULP).
constexpr uint32_t kDfTile = 32;
constexpr uint32_t kDfStride = Q4X_DF_HEAD + 1;  // 129: gcd(129, 32) == 1 -> zero bank conflicts across keys & dims
constexpr size_t kPlainStaticLds = (Q4X_DF_HEAD + kThreads) * sizeof(float);  // attn_plain_body's qv + red
constexpr size_t kPlainMaxLds = 65536u;  // 64 KiB workgroup LDS cap for plain DFlash scores fallback

template <uint32_t GB>
__device__ inline void attn_tiled_body(const float* __restrict__ q, uint32_t n_q, int32_t pos0,
                                       const float* __restrict__ kb, const float* __restrict__ vb,
                                       const float* __restrict__ kr, const float* __restrict__ vr, uint32_t ring_rows,
                                       int32_t ctx_from, uint32_t heads, uint32_t kv_heads, uint32_t window,
                                       float scale, bool causal, uint32_t score_stride, float* __restrict__ out,
                                       float* lds) {
  __shared__ float qv[GB][Q4X_DF_HEAD];
  __shared__ float tile[kDfTile * kDfStride];
  __shared__ float red[kThreads];
  const uint32_t tid = threadIdx.x, qi = blockIdx.x, h0 = blockIdx.y * GB;
  const uint32_t g = h0 / (heads / kv_heads), row = kv_heads * Q4X_DF_HEAD;
  const int32_t qp = pos0 + (int32_t) qi;
  const int32_t lo = ctx_from > qp - (int32_t) window + 1 ? ctx_from : qp - (int32_t) window + 1;
  const uint32_t nctx = pos0 > lo ? (uint32_t) (pos0 - lo) : 0, nk = nctx + (causal ? qi + 1 : n_q);
  for (uint32_t i = tid; i < GB * Q4X_DF_HEAD; i += kThreads) {
    const uint32_t hl = i / Q4X_DF_HEAD, d = i % Q4X_DF_HEAD;
    qv[hl][d] = q[((uint64_t) qi * heads + (h0 + hl)) * Q4X_DF_HEAD + d];
  }
  __syncthreads();
  const uint32_t lk0 = tid >> 5, d4 = (tid & 31u) * 4u;
  const bool k_vec4 = (((uintptr_t) kr | (uintptr_t) kb) & 15u) == 0;
  const bool v_vec4 = (((uintptr_t) vr | (uintptr_t) vb) & 15u) == 0;
  auto stage_tile = [&](const float* ring, const float* blk, uint32_t j0, uint32_t cnt, bool vec4) {
    for (uint32_t lk = lk0; lk < cnt; lk += 8u) {
      const uint32_t j = j0 + lk;
      const float* src = j < nctx ? ring + (uint64_t) ((uint64_t) (lo + (int32_t) j) % ring_rows) * row + g * Q4X_DF_HEAD
                                  : blk + (uint64_t) (j - nctx) * row + g * Q4X_DF_HEAD;
      float* dst = tile + lk * kDfStride + d4;
      if (vec4) {
        const float4 f = *reinterpret_cast<const float4*>(src + d4);
        dst[0] = f.x, dst[1] = f.y, dst[2] = f.z, dst[3] = f.w;
      } else {
        dst[0] = src[d4], dst[1] = src[d4 + 1], dst[2] = src[d4 + 2], dst[3] = src[d4 + 3];
      }
    }
    __syncthreads();
  };
  // Pass 1: coalesced K-tile scores for all GB heads
  for (uint32_t j0 = 0; j0 < nk; j0 += kDfTile) {
    const uint32_t cnt = nk - j0 < kDfTile ? nk - j0 : kDfTile;
    stage_tile(kr, kb, j0, cnt, k_vec4);
    if (tid < GB * kDfTile) {
      const uint32_t hl = tid / kDfTile, lk = tid % kDfTile;
      if (lk < cnt) {
        const float* kp = tile + lk * kDfStride;
        const float* qp_l = qv[hl];
        float s = 0.0f;
#pragma unroll 8
        for (uint32_t d = 0; d < Q4X_DF_HEAD; d++) s = s + qp_l[d] * kp[d];
        lds[(size_t) hl * score_stride + (j0 + lk)] = s * scale;
      }
    }
    __syncthreads();
  }
  // Pass 2: exact 256-thread max + block_sum<256> + normalized weights per head
#pragma unroll
  for (uint32_t hl = 0; hl < GB; hl++) {
    float* sc = lds + (size_t) hl * score_stride;
    float mx = -INFINITY;
    for (uint32_t j = tid; j < nk; j += kThreads) mx = fmaxf(mx, sc[j]);
    mx = block_max<kThreads>(mx, red);
    float sum = 0.0f;
    for (uint32_t j = tid; j < nk; j += kThreads) {
      const float w = expf(sc[j] - mx);
      sc[j] = w;
      sum = sum + w;
    }
    sum = block_sum<kThreads>(sum, red);
    for (uint32_t j = tid; j < nk; j += kThreads) sc[j] = sc[j] / sum;
  }
  __syncthreads();
  // Pass 3: coalesced V-tile weighted sums in exact j = 0 .. nk - 1 order
  const uint32_t d = tid & 127u;
  float o0 = 0.0f, o1 = 0.0f;
  const uint32_t hg = GB == 4 ? (tid >> 7) * 2u : (GB == 2 ? (tid >> 7) : 0u);
  for (uint32_t j0 = 0; j0 < nk; j0 += kDfTile) {
    const uint32_t cnt = nk - j0 < kDfTile ? nk - j0 : kDfTile;
    stage_tile(vr, vb, j0, cnt, v_vec4);
    if constexpr (GB == 4) {
      const float* sc0 = lds + (size_t) hg * score_stride + j0;
      const float* sc1 = lds + (size_t) (hg + 1u) * score_stride + j0;
      for (uint32_t lk = 0; lk < cnt; lk++) {
        const float vd = tile[lk * kDfStride + d];
        o0 = o0 + sc0[lk] * vd;
        o1 = o1 + sc1[lk] * vd;
      }
    } else if constexpr (GB == 2) {
      const float* sc0 = lds + (size_t) hg * score_stride + j0;
      for (uint32_t lk = 0; lk < cnt; lk++) o0 = o0 + sc0[lk] * tile[lk * kDfStride + d];
    } else {
      if (tid < Q4X_DF_HEAD) {
        const float* sc0 = lds + j0;
        for (uint32_t lk = 0; lk < cnt; lk++) o0 = o0 + sc0[lk] * tile[lk * kDfStride + d];
      }
    }
    __syncthreads();
  }
  if constexpr (GB == 4) {
    out[((uint64_t) qi * heads + (h0 + hg)) * Q4X_DF_HEAD + d] = o0;
    out[((uint64_t) qi * heads + (h0 + hg + 1u)) * Q4X_DF_HEAD + d] = o1;
  } else if constexpr (GB == 2) {
    out[((uint64_t) qi * heads + (h0 + hg)) * Q4X_DF_HEAD + d] = o0;
  } else {
    if (tid < Q4X_DF_HEAD) out[((uint64_t) qi * heads + h0) * Q4X_DF_HEAD + d] = o0;
  }
}

__global__ void attn_plain_kernel(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb,
                                  const float* kr, const float* vr, uint32_t ring_rows, int32_t ctx_from,
                                  uint32_t heads, uint32_t kv_heads, uint32_t window, float scale, bool causal,
                                  float* out) {
  extern __shared__ float lds[];
  attn_plain_body(q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, out, lds);
}

template <uint32_t GB>
__global__ __launch_bounds__(kThreads) void attn_tiled_kernel(const float* q, uint32_t n_q, int32_t pos0,
                                                              const float* kb, const float* vb, const float* kr,
                                                              const float* vr, uint32_t ring_rows, int32_t ctx_from,
                                                              uint32_t heads, uint32_t kv_heads, uint32_t window,
                                                              float scale, bool causal, uint32_t score_stride,
                                                              float* out) {
  extern __shared__ float lds[];
  attn_tiled_body<GB>(q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal,
                      score_stride, out, lds);
}

constexpr uint32_t kManyMax = 16;

struct DfItem {
  const float *q, *kb, *vb, *kr, *vr;
  float* out;
  uint32_t n_q;
  int32_t pos0, ctx_from;
};

template <uint32_t N>
struct DfBatch {
  DfItem it[N];
};

template <uint32_t N>
__global__ void attn_plain_many_kernel(DfBatch<N> b, uint32_t ring_rows, uint32_t heads, uint32_t kv_heads,
                                       uint32_t window, float scale, bool causal) {
  extern __shared__ float lds[];
  const DfItem& it = b.it[blockIdx.z];
  if (blockIdx.x >= it.n_q) return;
  attn_plain_body(it.q, it.n_q, it.pos0, it.kb, it.vb, it.kr, it.vr, ring_rows, it.ctx_from, heads, kv_heads, window,
                  scale, causal, it.out, lds);
}

template <uint32_t N, uint32_t GB>
__global__ __launch_bounds__(kThreads) void attn_tiled_many_kernel(DfBatch<N> b, uint32_t ring_rows, uint32_t heads,
                                                                   uint32_t kv_heads, uint32_t window, float scale,
                                                                   bool causal, uint32_t score_stride) {
  extern __shared__ float lds[];
  const DfItem& it = b.it[blockIdx.z];
  if (blockIdx.x >= it.n_q) return;
  attn_tiled_body<GB>(it.q, it.n_q, it.pos0, it.kb, it.vb, it.kr, it.vr, ring_rows, it.ctx_from, heads, kv_heads, window,
                      scale, causal, score_stride, it.out, lds);
}

inline size_t tiled_static_lds(uint32_t gb) {
  return ((size_t) gb * Q4X_DF_HEAD + (size_t) kDfTile * kDfStride + kThreads) * sizeof(float);
}

inline uint32_t pick_gb(uint32_t heads, uint32_t kv_heads, uint32_t score_stride) {
#if defined(__CUDACC__)
  constexpr size_t kMaxLds = 49152u;
#else
  constexpr size_t kMaxLds = 65536u;
#endif
  const uint32_t G = heads / kv_heads;
  if (G % 4u == 0 && tiled_static_lds(4u) + 4ull * score_stride * sizeof(float) <= kMaxLds) return 4u;
  if (G % 2u == 0 && tiled_static_lds(2u) + 2ull * score_stride * sizeof(float) <= kMaxLds) return 2u;
  if (tiled_static_lds(1u) + (size_t) score_stride * sizeof(float) <= kMaxLds) return 1u;
  return 0u;
}

template <class Fn>
inline bool allow_dyn_lds(Fn fn, size_t bytes) {
#if defined(__CUDACC__)
  if (bytes > 49152u)
    return cudaFuncSetAttribute((const void*) fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) ==
           cudaSuccess;
#else
  (void) fn, (void) bytes;
#endif
  return true;
}

inline bool run(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb, const float* kr,
                const float* vr, uint32_t ring_rows, int32_t ctx_from, uint32_t heads, uint32_t kv_heads,
                uint32_t window, float scale, float* out, void* stream, bool causal = false) {
  if (!q || !kb || !vb || !kr || !vr || !out || !n_q || !heads || !kv_heads || heads % kv_heads || !window ||
      window < n_q || !std::isfinite(scale) || !(scale > 0.0f) || ctx_from < 0 || ctx_from > pos0 ||
      ctx_from < pos0 - (int32_t) ring_rows)
    return false;
  const uint32_t stride = ring_rows + n_q;
  const uint32_t gb = pick_gb(heads, kv_heads, stride);
  const hipStream_t ss = st(stream);
  if (gb == 4u)
    attn_tiled_kernel<4u><<<dim3(n_q, heads / 4u), kThreads, 4ull * stride * sizeof(float), ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, stride, out);
  else if (gb == 2u)
    attn_tiled_kernel<2u><<<dim3(n_q, heads / 2u), kThreads, 2ull * stride * sizeof(float), ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, stride, out);
  else if (gb == 1u)
    attn_tiled_kernel<1u><<<dim3(n_q, heads), kThreads, (size_t) stride * sizeof(float), ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, stride, out);
  else {
    const size_t dyn = (size_t) stride * sizeof(float);
    if (!allow_dyn_lds(attn_plain_kernel, dyn)) return false;
    attn_plain_kernel<<<dim3(n_q, heads), kThreads, dyn, ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, out);
  }
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, hipStream_t ss) {
  if (!d.heads || !d.kv_heads || d.heads % d.kv_heads || !d.window || !std::isfinite(d.scaling) || !(d.scaling > 0.0f))
    return false;
  for (uint32_t i = 0; i < n_steps; i++) {
    const AttnStep& s = steps[i];
    const int32_t pos0 = (int32_t) s.pos0, ctx_from = (int32_t) s.keys.key0;
    if (!s.q || !s.keys.own_k || !s.keys.own_v || !s.keys.k || !s.keys.v || !s.out || !s.n_tok || d.window < s.n_tok ||
        ctx_from < 0 || ctx_from > pos0 || ctx_from < pos0 - (int32_t) d.slots)
      return false;
  }
  for (uint32_t a = 0; a < n_steps; a += kManyMax) {
    const uint32_t m = n_steps - a < kManyMax ? n_steps - a : kManyMax;
    if (m == 1) {
      const AttnStep& s = steps[a];
      if (!run(s.q, s.n_tok, (int32_t) s.pos0, s.keys.own_k, s.keys.own_v, (const float*) s.keys.k,
               (const float*) s.keys.v, d.slots, (int32_t) s.keys.key0, d.heads, d.kv_heads, d.window, d.scaling,
               s.out, ss, d.causal))
        return false;
      continue;
    }
    DfBatch<kManyMax> b{};
    uint32_t max_nq = 0;
    for (uint32_t i = 0; i < m; i++) {
      const AttnStep& s = steps[a + i];
      b.it[i] = {s.q, s.keys.own_k, s.keys.own_v, (const float*) s.keys.k, (const float*) s.keys.v, s.out, s.n_tok,
                 (int32_t) s.pos0, (int32_t) s.keys.key0};
      if (s.n_tok > max_nq) max_nq = s.n_tok;
    }
    const uint32_t stride = d.slots + max_nq;
    const uint32_t gb = pick_gb(d.heads, d.kv_heads, stride);
    if (gb == 4u)
      attn_tiled_many_kernel<kManyMax, 4u><<<dim3(max_nq, d.heads / 4u, m), kThreads, 4ull * stride * sizeof(float),
                                             ss>>>(b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal,
                                                   stride);
    else if (gb == 2u)
      attn_tiled_many_kernel<kManyMax, 2u><<<dim3(max_nq, d.heads / 2u, m), kThreads, 2ull * stride * sizeof(float),
                                             ss>>>(b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal,
                                                   stride);
    else if (gb == 1u)
      attn_tiled_many_kernel<kManyMax, 1u><<<dim3(max_nq, d.heads, m), kThreads, (size_t) stride * sizeof(float), ss>>>(
          b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal, stride);
    else {
      const size_t dyn = (size_t) stride * sizeof(float);
      if (!allow_dyn_lds(attn_plain_many_kernel<kManyMax>, dyn)) return false;
      attn_plain_many_kernel<kManyMax><<<dim3(max_nq, d.heads, m), kThreads, dyn, ss>>>(
          b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal);
    }
    if (!ok()) return false;
  }
  return true;
}

}  // namespace attn_df
