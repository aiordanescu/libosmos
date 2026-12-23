// the indexers' selection (DeepSeek's and Qwen's one shape): a radix select of the k-th key, then the taken
// emitted in item order. select_core's callers: a block a token, or (a small step) kChunks blocks a token and a merge
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

extern "C" {
#include "osmos/gpu/ops.h"
}

namespace sel {

constexpr int kWave = 32;
constexpr int kSelectThreads = 1024;
constexpr int kRadixBits = 8;
constexpr int kBins = 1 << kRadixBits;

// a selection's body (one shape for every caller): the k highest of n items by key(i) - ties to the lower item -
// each taken item emitted as emit(i, slot), slot its place among the taken in item order; returns how many (n <= k:
// all). a block's kSelectThreads threads: the radix passes (8 bits each, integer counts; after the first, its bin's
// keys gathered into LDS when they fit), then one coalesced pass in item order (the waves' ballots, their prefix)
template <typename Key, typename Emit>
__device__ inline uint32_t select_core(uint32_t n, uint32_t k, const Key& key, const Emit& emit) {
  __shared__ uint32_t hist[kBins];
  __shared__ uint32_t prefix, mask, need;
  const uint32_t tid = threadIdx.x;
  if (!k) return 0u;
  if (n <= k) {  // every one
    for (uint32_t c = tid; c < n; c += kSelectThreads) emit(c, c);
    return n;
  }
  if (tid == 0) prefix = 0, mask = 0, need = k;
  __syncthreads();
  // after the first pass, the keys of its bin (the k-th's: every later pass's candidates) gathered into LDS, the
  // later passes over them alone - their histograms the same counts - when they fit (past kCandCap: the full scans)
  constexpr uint32_t kCandCap = 8192;
  __shared__ uint32_t cand[kCandCap];
  __shared__ uint32_t n_cand, bin_n;
  bool listed = false;
  for (int shift = 32 - kRadixBits; shift >= 0; shift -= kRadixBits) {
    for (uint32_t b = tid; b < kBins; b += kSelectThreads) hist[b] = 0;
    __syncthreads();
    if (listed) {
      for (uint32_t i = tid; i < n_cand; i += kSelectThreads) {
        const uint32_t u = cand[i];
        if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & (kBins - 1)], 1u);
      }
    } else {
      uint32_t last_b = 0xffffffffu, run = 0;
      for (uint32_t c = tid; c < n; c += kSelectThreads) {
        const uint32_t u = key(c);
        if ((u & mask) == prefix) {
          const uint32_t b = (u >> shift) & (kBins - 1);
          if (b == last_b) run++;
          else {
            if (run) atomicAdd(&hist[last_b], run);
            last_b = b, run = 1;
          }
        }
      }
      if (run) atomicAdd(&hist[last_b], run);
    }
    __syncthreads();
    // 8-wave parallel reverse inclusive scan over kBins (256) bins: finds the unique bin b from the top
    // where acc < need <= acc + hist[b] without a 256-iteration serial thread-0 stall
    {
      constexpr uint32_t kHistWaves = kBins / kWave;
      __shared__ uint32_t hw[kHistWaves];
      const uint32_t hl = tid & (kWave - 1u), hwv = tid / kWave;
      uint32_t c = 0, s_inc = 0;
      if (tid < kBins) {
        c = s_inc = hist[kBins - 1u - tid];
#pragma unroll
        for (uint32_t o = 1; o < kWave; o <<= 1) {
          const uint32_t u = __shfl_up(s_inc, o, kWave);
          if (hl >= o) s_inc += u;
        }
        if (hl == kWave - 1u) hw[hwv] = s_inc;
      }
      __syncthreads();
      if (tid < kWave) {
        uint32_t x = tid < kHistWaves ? hw[tid] : 0u;
        const uint32_t own = x;
#pragma unroll
        for (uint32_t o = 1; o < kHistWaves; o <<= 1) {
          const uint32_t u = __shfl_up(x, o, kWave);
          if (tid >= o) x += u;
        }
        if (tid < kHistWaves) hw[tid] = x - own;
      }
      __syncthreads();
      const uint32_t cur_need = need;
      __syncthreads();
      if (tid < kBins) {
        const uint32_t inc = s_inc + hw[hwv], acc = inc - c;
        if (acc < cur_need && inc >= cur_need) {
          prefix |= (uint32_t) (kBins - 1u - tid) << shift;
          mask |= (uint32_t) (kBins - 1u) << shift;
          need = cur_need - acc;
          bin_n = c;
        }
      }
    }
    __syncthreads();
    if (!listed && shift > 0 && bin_n <= kCandCap) {  // first pass whose target bin fits in LDS: gather once
      if (tid == 0) n_cand = 0;
      __syncthreads();
      for (uint32_t c = tid; c < n; c += kSelectThreads) {
        const uint32_t u = key(c);
        if ((u & mask) == prefix) {
          const uint32_t at = atomicAdd(&n_cand, 1u);
          if (at < kCandCap) cand[at] = u;
        }
      }
      __syncthreads();
      listed = n_cand <= kCandCap;
    }
  }
  const uint32_t kth = prefix;  // the k-th highest key; `need` of the ones equal to it to take
  // one pass in item order, a tile of kSelectThreads items at a time (item base + tid: the loads coalesced) -
  // an item's higher and equal ones before it counted by its wave's ballots and the waves' prefix, the tiles' running
  // totals carried: taken when higher, or equal with fewer than `need` equal before it, into slot (higher before) +
  // min(equal before, need)
  constexpr int kSelWaves = kSelectThreads / kWave;
  static_assert(kSelWaves == kWave, "wave-0 prefix scan assumes 32 waves");
  __shared__ uint32_t w_hi[kSelWaves + 1], w_eq[kSelWaves + 1];
  const uint32_t lane = tid % kWave, wv = tid / kWave, below = (1u << lane) - 1u;
  uint32_t base_hi = 0, base_eq = 0;
  for (uint32_t base = 0; base < n; base += kSelectThreads) {
    const uint32_t c = base + tid;
    const uint32_t u = c < n ? key(c) : 0;
    const bool hi_ = c < n && u > kth, eq_ = c < n && u == kth;
    const uint32_t bh = (uint32_t) __ballot(hi_), be = (uint32_t) __ballot(eq_);
    if (lane == 0) w_hi[wv] = __popc(bh), w_eq[wv] = __popc(be);
    __syncthreads();
    if (wv == 0) {
      const uint32_t sh = w_hi[lane], se = w_eq[lane];
      uint32_t ph_inc = sh, pe_inc = se;
#pragma unroll
      for (int off = 1; off < kWave; off <<= 1) {
        const uint32_t uh = __shfl_up(ph_inc, off, kWave), ue = __shfl_up(pe_inc, off, kWave);
        if (lane >= (uint32_t) off) ph_inc += uh, pe_inc += ue;
      }
      w_hi[lane] = ph_inc - sh;
      w_eq[lane] = pe_inc - se;
      if (lane == kWave - 1) w_hi[kSelWaves] = ph_inc, w_eq[kSelWaves] = pe_inc;
    }
    __syncthreads();
    const uint32_t ph = base_hi + w_hi[wv] + __popc(bh & below);
    const uint32_t pe = base_eq + w_eq[wv] + __popc(be & below);
    if (hi_ || (eq_ && pe < need)) emit(c, ph + (pe < need ? pe : need));
    base_hi += w_hi[kSelWaves], base_eq += w_eq[kSelWaves];
    __syncthreads();  // the waves' counts read before the next tile's
  }
  return k;
}

// a small step's selection on many blocks - a token's items cut into kChunks chunks, each chunk's k highest
// (select_core: the same order - key, then the lower item) written with their keys in item order (chunk_kernel), then
// the k highest of those (merge_kernel). every item of the whole's k highest is among its chunk's k highest, and the
// candidates are in item order, so the same items, emitted as the one-block selection emits them. caller-owned scratch
// (ckey[n_tok * kChunks * k], citem[n_tok * kChunks * k], ccount[n_tok * kChunks]): zero static GPU BSS, stream-safe
constexpr uint32_t kChunks = 32, kChunkTok = 16;
inline uint64_t chunk_words(uint32_t n_tok, uint32_t k) {
  return (uint64_t) n_tok * kChunks * (2ull * k + 1ull);
}
// (host) the chunked selection: a small step (decode's, a draft's verify) over items enough that a block a token idles the
// GPU - kChunks chunks each well above k (the picks the one-block selection's, bit for bit)
inline bool chunked(uint32_t n_tok, uint32_t items, uint32_t k) {
  return n_tok <= kChunkTok && k > 0 && items >= 4u * kChunks * k;
}

// candidate i's slot in a token's chunk scratch, from its chunks' offsets (off[m]: the candidates before chunk m)
__device__ inline uint32_t chunk_slot(const uint32_t* off, uint32_t stride_k, uint32_t n_chunks, uint32_t i) {
  uint32_t lo = 0, hi = n_chunks;  // the chunk m with off[m] <= i < off[m + 1]
  while (hi - lo > 1) {
    const uint32_t mid = (lo + hi) / 2;
    if (off[mid] <= i) lo = mid;
    else hi = mid;
  }
  return lo * stride_k + (i - off[lo]);
}
__device__ inline uint32_t chunk_slot(const uint32_t* off, uint32_t stride_k, uint32_t i) {
  return chunk_slot(off, stride_k, kChunks, i);
}

}  // namespace sel
