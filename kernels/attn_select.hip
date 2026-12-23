// DS4 indexer top-k & candidate-block selection kernels (ops_select_scratch, ops_topk*, ops_cand_*)
#include <cmath>
#include <cstdint>

#include <hip/hip_runtime.h>
#include "port.h"

#include "attn_common.h"
#include "launch.h"
#include "select.h"

extern "C" {
#include "osmos/gpu/ops.h"
}

namespace {

using attn_ops::kThreads;
using attn_ops::visible;
using launches::ok;
using launches::st;
using sel::chunk_slot, sel::chunk_words, sel::chunked, sel::kChunks, sel::kSelectThreads, sel::select_core;

// a float's order as an unsigned's
__device__ inline uint32_t order(float f) {
  if (isnan(f)) return 0u;
  if (f == 0.0f) f = 0.0f;
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

// what a selection ranks: a token's rows by score (a row outside the kept blocks -inf: ops_topk under the candidate
// mask), or its blocks of rows by their highest score, its last block highest of all (ops_cand_blocks)
struct Pick {
  const float* score;
  uint32_t n;             // the rows visible
  const uint32_t* keep;   // the kept blocks' bits (rows; NULL: none masked)
  uint32_t block;
  const uint32_t* list;   // (ops_topk_rows) the kept blocks listed, ascending: the items their visible rows
  uint32_t n_list;
  const float* bmax;      // (ops_cand_blocks) each block's highest score, block_max_kernel's (NULL: folded here)
  // the list's items: its blocks' rows below n - ascending rows, so only its last block can be partial
  __device__ uint32_t listed() const {
    if (!n_list) return 0;
    const uint32_t last = list[n_list - 1] * block;
    return (n_list - 1) * block + (n > last ? min(block, n - last) : 0);
  }
  __device__ uint32_t row(uint32_t i) const { return list ? list[i / block] * block + i % block : i; }
  template <bool BLOCKS> __device__ uint32_t count() const {
    return BLOCKS ? (n + block - 1) / block : list ? listed() : n;
  }
  template <bool BLOCKS> __device__ uint32_t key(uint32_t i) const {
    if (!BLOCKS && list) return order(score[row(i)]);  // a listed row: kept
    if constexpr (BLOCKS) {
      if (i + 1 == count<true>()) return order(INFINITY);
      if (bmax) return order(bmax[i]);  // block_max_kernel's: the same fold, once
      float m = -INFINITY;
      for (uint32_t c = i * block, e = c + block < n ? c + block : n; c < e; c++) m = fmaxf(m, score[c]);
      return order(m);
    } else {
      const uint32_t j = i / block;
      return keep && !((keep[j / 32] >> (j % 32)) & 1u) ? order(-INFINITY) : order(score[i]);
    }
  }
};

// a token's k highest of a Pick's items (ties to the lower index): rows ascending into sel and their count into n_sel,
// or blocks as bits into bits, a block a token
template <bool BLOCKS>
__global__ void select_kernel(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                              const uint32_t* keep, uint32_t block, uint32_t keep_words, int32_t* sel,
                              uint32_t sel_stride, int32_t* n_sel, uint32_t* bits, const uint32_t* list = nullptr,
                              const uint32_t* n_list = nullptr, uint32_t list_stride = 0, const float* bmax = nullptr,
                              uint32_t bstride = 0) {
  const uint32_t tid = threadIdx.x, t = blockIdx.x;
  const Pick p = {score + (uint64_t) t * stride, visible(pos, t, ratio),
                  keep ? keep + (uint64_t) t * keep_words : nullptr, block,
                  list ? list + (uint64_t) t * list_stride : nullptr, list ? n_list[t] : 0,
                  bmax ? bmax + (uint64_t) t * bstride : nullptr};
  if constexpr (BLOCKS) {
    bits += (uint64_t) t * keep_words;
    for (uint32_t w = tid; w < keep_words; w += kSelectThreads) bits[w] = 0;
    __syncthreads();
  } else {
    sel += (uint64_t) t * sel_stride, n_sel += t;
  }
  const uint32_t got = select_core(p.count<BLOCKS>(), k, [&](uint32_t c) { return p.key<BLOCKS>(c); },
                                   [&](uint32_t c, uint32_t slot) {
                                     if constexpr (BLOCKS) atomicOr(&bits[c / 32], 1u << (c % 32));
                                     else sel[slot] = (int32_t) p.row(c);
                                   });
  if (!BLOCKS && tid == 0) *n_sel = (int32_t) got;
}

template <bool BLOCKS>
__global__ void chunk_kernel(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                             const uint32_t* keep, uint32_t block, uint32_t keep_words, const float* bmax,
                             uint32_t bstride, uint32_t* ckey, uint32_t* citem, uint32_t* ccount) {
  const uint32_t m = blockIdx.x, t = blockIdx.y;
  const Pick p = {score + (uint64_t) t * stride, visible(pos, t, ratio),
                  keep ? keep + (uint64_t) t * keep_words : nullptr, block, nullptr, 0,
                  bmax ? bmax + (uint64_t) t * bstride : nullptr};
  const uint32_t n = p.count<BLOCKS>(), per = (n + kChunks - 1) / kChunks, lo = min(n, m * per), hi = min(n, lo + per);
  uint32_t* ck = ckey + ((uint64_t) t * kChunks + m) * k;
  uint32_t* ci = citem + ((uint64_t) t * kChunks + m) * k;
  const uint32_t got = select_core(hi - lo, k, [&](uint32_t c) { return p.key<BLOCKS>(lo + c); },
                                   [&](uint32_t c, uint32_t slot) { ck[slot] = p.key<BLOCKS>(lo + c), ci[slot] = lo + c; });
  if (threadIdx.x == 0) ccount[t * kChunks + m] = got;
}

template <bool BLOCKS>
__global__ void merge_kernel(uint32_t k, uint32_t keep_words, int32_t* sel, uint32_t sel_stride, int32_t* n_sel,
                             uint32_t* bits, const uint32_t* ckey, const uint32_t* citem, const uint32_t* ccount) {
  __shared__ uint32_t off[kChunks + 1];
  const uint32_t tid = threadIdx.x, t = blockIdx.x;
  if (tid == 0) {
    off[0] = 0;
    for (uint32_t m = 0; m < kChunks; m++) off[m + 1] = off[m] + ccount[t * kChunks + m];
  }
  if constexpr (BLOCKS) {
    bits += (uint64_t) t * keep_words;
    for (uint32_t w = tid; w < keep_words; w += kSelectThreads) bits[w] = 0;
  } else {
    sel += (uint64_t) t * sel_stride, n_sel += t;
  }
  __syncthreads();
  const uint32_t* ck = ckey + (uint64_t) t * kChunks * k;
  const uint32_t* ci = citem + (uint64_t) t * kChunks * k;
  const auto at = [&](uint32_t i) { return chunk_slot(off, k, i); };
  const uint32_t got = select_core(off[kChunks], k, [&](uint32_t i) { return ck[at(i)]; },
                                   [&](uint32_t i, uint32_t slot) {
                                     const uint32_t c = ci[at(i)];
                                     if constexpr (BLOCKS) atomicOr(&bits[c / 32], 1u << (c % 32));
                                     else sel[slot] = (int32_t) c;
                                   });
  if (!BLOCKS && tid == 0) *n_sel = (int32_t) got;
}

// a token's set bits (its candidate blocks) as their indices, ascending: a block a token, each thread a run of words,
// their counts' prefix via 2-level wave-shuffle scan
constexpr int kListThreads = 256;
constexpr int kListWaves = kListThreads / attn_ops::kWave;
__global__ __launch_bounds__(kListThreads) void cand_list_kernel(const uint32_t* bits, uint32_t words, uint32_t* list,
                                                                 uint32_t list_stride, uint32_t* n_list) {
  __shared__ uint32_t wtot[kListWaves];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const uint32_t lane = tid & (attn_ops::kWave - 1u), wv = tid / attn_ops::kWave;
  const uint32_t* b = bits + (uint64_t) t * words;
  const uint32_t per = (words + kListThreads - 1) / kListThreads, lo = tid * per, hi = min(words, lo + per);
  uint32_t n = 0;
  for (uint32_t i = lo; i < hi; i++) n += __popc(b[i]);
  uint32_t inc = n;
#pragma unroll
  for (int off = 1; off < attn_ops::kWave; off <<= 1) {
    const uint32_t u = __shfl_up(inc, off, attn_ops::kWave);
    if (lane >= (uint32_t) off) inc += u;
  }
  const uint32_t local_ex = inc - n;
  if (lane == attn_ops::kWave - 1u) wtot[wv] = inc;
  __syncthreads();
  if (wv == 0) {
    const uint32_t wt = lane < (uint32_t) kListWaves ? wtot[lane] : 0u;
    uint32_t winc = wt;
#pragma unroll
    for (int off = 1; off < kListWaves; off <<= 1) {
      const uint32_t u = __shfl_up(winc, off, attn_ops::kWave);
      if (lane >= (uint32_t) off) winc += u;
    }
    if (lane < (uint32_t) kListWaves) wtot[lane] = winc - wt;
    if (lane == (uint32_t) (kListWaves - 1)) n_list[t] = min(winc, list_stride);
  }
  __syncthreads();
  uint32_t o = wtot[wv] + local_ex;
  uint32_t* l = list + (uint64_t) t * list_stride;
  for (uint32_t i = lo; i < hi; i++)
    for (uint32_t x = b[i]; x; x &= x - 1)
      if (o < list_stride) l[o++] = i * 32 + (uint32_t) __ffs(x) - 1;
}

// a token's blocks' highest scores: each block's visible rows folded as Pick's key folds them (from -inf,
// fmaxf in ascending row order: +0/-0 identical); block == 8 uses coalesced 32-float wave loads
__global__ void block_max_kernel(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio,
                                 uint32_t block, uint32_t n_tok, float* bmax, uint32_t bstride) {
  if (block == 8u) {
    const uint32_t lane = threadIdx.x & 31u, sub = lane & 7u, base = lane & ~7u;
    const uint32_t wv_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t wv_stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
      const uint32_t n = visible(pos, t, ratio), nb = (n + 7u) >> 3;
      const float* sc = score + (uint64_t) t * stride;
      for (uint32_t g = wv_id; g * 4u < nb; g += wv_stride) {
        const uint32_t c = g * 32u + lane;
        const float v = c < n ? sc[c] : -INFINITY;
        float m = -INFINITY;
#pragma unroll
        for (int s = 0; s < 8; s++) {
          const float vs = __shfl(v, base + (uint32_t) s, 32);
          if (sub == 0u && g * 32u + base + (uint32_t) s < n) m = fmaxf(m, vs);
        }
        const uint32_t bi = g * 4u + (lane >> 3);
        if (sub == 0u && bi < nb) bmax[(uint64_t) t * bstride + bi] = m;
      }
    }
    return;
  }
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint32_t n = visible(pos, t, ratio), nb = (n + block - 1) / block;
    const float* sc = score + (uint64_t) t * stride;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += gridDim.x * blockDim.x) {
      float m = -INFINITY;
      for (uint32_t c = i * block, e = c + block < n ? c + block : n; c < e; c++) m = fmaxf(m, sc[c]);
      bmax[(uint64_t) t * bstride + i] = m;
    }
  }
}

// direct 0..vis-1 selection when every token has visible(pos, t, ratio) <= k (matches select_core's n <= k path)
__global__ void iota_sel_kernel(const int32_t* pos, uint32_t ratio, int32_t* sel, uint32_t sel_stride, int32_t* n_sel) {
  const uint32_t t = blockIdx.x, vis = visible(pos, t, ratio), n = vis < sel_stride ? vis : sel_stride;
  int32_t* s = sel + (uint64_t) t * sel_stride;
  for (uint32_t c = threadIdx.x; c < n; c += kThreads) s[c] = (int32_t) c;
  if (threadIdx.x == 0) n_sel[t] = (int32_t) n;
}

}  // namespace

extern "C" bool ops_cand_list(const uint32_t* bits, uint32_t words, uint32_t n_tok, uint32_t* list,
                              uint32_t list_stride, uint32_t* n_list, void* stream) {
  if (!bits || !words || !n_tok || !list || !list_stride || !n_list) return false;
  cand_list_kernel<<<n_tok, kListThreads, 0, st(stream)>>>(bits, words, list, list_stride, n_list);
  return ok();
}

extern "C" uint64_t ops_select_scratch(uint32_t n_tok, uint32_t k) {
  if (!n_tok || !k) return 0;
  const uint32_t nt = n_tok < sel::kChunkTok ? n_tok : sel::kChunkTok;
  return chunk_words(nt, k) * sizeof(uint32_t);
}

extern "C" bool ops_select_chunked(uint32_t n_tok, uint32_t max_items, uint32_t k) {
  return chunked(n_tok, max_items, k);
}

extern "C" bool ops_iota_sel(const int32_t* pos, uint32_t ratio, uint32_t n_tok, int32_t* sel, uint32_t sel_stride,
                             int32_t* n_sel, void* stream) {
  if (!pos || !ratio || !n_tok || !sel || !sel_stride || !n_sel) return false;
  iota_sel_kernel<<<n_tok, kThreads, 0, st(stream)>>>(pos, ratio, sel, sel_stride, n_sel);
  return ok();
}

extern "C" bool ops_topk(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                         const uint32_t* keep, uint32_t block, uint32_t keep_words, uint32_t n_tok, int32_t* sel,
                         uint32_t sel_stride, int32_t* n_sel, void* scratch, uint64_t scratch_bytes, void* stream) {
  if (!score || !stride || !pos || !sel || !n_sel || !ratio || !k || k > OPS_MAX_SELECT || k > sel_stride || !n_tok ||
      (keep && (!block || keep_words < (((uint64_t) stride + block - 1u) / block + 31u) / 32u)))
    return false;
  if (n_tok <= launches::kMaxGridY && scratch && scratch_bytes >= chunk_words(n_tok, k) * sizeof(uint32_t) &&
      chunked(n_tok, stride, k)) {
    uint32_t* ck = (uint32_t*) scratch;
    uint32_t* ci = ck + (uint64_t) n_tok * kChunks * k;
    uint32_t* cc = ci + (uint64_t) n_tok * kChunks * k;
    chunk_kernel<false><<<dim3(kChunks, n_tok), kSelectThreads, 0, st(stream)>>>(
        score, stride, pos, ratio, k, keep, block ? block : 1, keep_words, nullptr, 0, ck, ci, cc);
    if (!ok()) return false;
    merge_kernel<false><<<n_tok, kSelectThreads, 0, st(stream)>>>(k, keep_words, sel, sel_stride, n_sel, nullptr, ck,
                                                                  ci, cc);
    return ok();
  }
  select_kernel<false><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, k, keep, block ? block : 1,
                                                                  keep_words, sel, sel_stride, n_sel, nullptr);
  return ok();
}

extern "C" bool ops_topk_rows(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t k,
                              const uint32_t* list, const uint32_t* n_list, uint32_t list_stride, uint32_t block,
                              uint32_t n_tok, int32_t* sel, uint32_t sel_stride, int32_t* n_sel, void* stream) {
  if (!score || !stride || !pos || !sel || !n_sel || !ratio || !k || k > OPS_MAX_SELECT || k > sel_stride || !n_tok ||
      !list || !n_list || !list_stride || !block)
    return false;
  select_kernel<false><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, k, nullptr, block, 0, sel,
                                                                  sel_stride, n_sel, nullptr, list, n_list,
                                                                  list_stride);
  return ok();
}

extern "C" bool ops_cand_blocks(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio, uint32_t block,
                                uint32_t topk_blocks, uint32_t n_tok, uint32_t* keep, uint32_t keep_words,
                                void* scratch, uint64_t scratch_bytes, void* stream) {
  return ops_cand_blocks_max(score, stride, pos, ratio, block, topk_blocks, n_tok, keep, keep_words, nullptr, 0,
                             scratch, scratch_bytes, stream);
}

extern "C" bool ops_cand_blocks_max(const float* score, uint32_t stride, const int32_t* pos, uint32_t ratio,
                                    uint32_t block, uint32_t topk_blocks, uint32_t n_tok, uint32_t* keep,
                                    uint32_t keep_words, float* bmax, uint32_t bstride, void* scratch,
                                    uint64_t scratch_bytes, void* stream) {
  if (!score || !stride || !pos || !ratio || !block || !topk_blocks || !n_tok || !keep) return false;
  const uint64_t nb64 = ((uint64_t) stride + block - 1u) / block;
  if (nb64 > 0xffffffffull || keep_words < (nb64 + 31u) / 32u) return false;
  if (bmax && bstride < nb64) return false;
  if (bmax) {
    block_max_kernel<<<dim3(64, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(score, stride, pos, ratio, block,
                                                                                     n_tok, bmax, bstride);
    if (!ok()) return false;
  }
  const uint32_t nb = (uint32_t) nb64;
  if (n_tok <= launches::kMaxGridY && scratch && scratch_bytes >= chunk_words(n_tok, topk_blocks) * sizeof(uint32_t) &&
      chunked(n_tok, nb, topk_blocks)) {
    uint32_t* ck = (uint32_t*) scratch;
    uint32_t* ci = ck + (uint64_t) n_tok * kChunks * topk_blocks;
    uint32_t* cc = ci + (uint64_t) n_tok * kChunks * topk_blocks;
    chunk_kernel<true><<<dim3(kChunks, n_tok), kSelectThreads, 0, st(stream)>>>(
        score, stride, pos, ratio, topk_blocks, nullptr, block, keep_words, bmax, bstride, ck, ci, cc);
    if (!ok()) return false;
    merge_kernel<true><<<n_tok, kSelectThreads, 0, st(stream)>>>(topk_blocks, keep_words, nullptr, 0, nullptr, keep, ck,
                                                                 ci, cc);
    return ok();
  }
  select_kernel<true><<<n_tok, kSelectThreads, 0, st(stream)>>>(score, stride, pos, ratio, topk_blocks, nullptr, block,
                                                                 keep_words, nullptr, 0, nullptr, keep, nullptr,
                                                                 nullptr, 0, bmax, bstride);
  return ok();
}
