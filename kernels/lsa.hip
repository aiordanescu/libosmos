// latent sparse attention's read on the GPU (osmos/gpu/lsa_ops.h): src/lsa's lsa_read, list for list. a bucket's
// score its 64 dims in order in double, each product and sum rounded on its own (no fused step: the host's x86 sums
// are unfused) - the host's bits. the top LSA_TOP_P: a radix select over the scores' ordered bits (8 passes of 8, an
// 8-wave parallel histogram scan each, its bin chosen on the device: the read never waits for the host), the
// threshold's ties the lowest buckets (one block, in bucket order), the picks sorted by score then bucket (wave-register
// bitonic sort, <= 15 barriers), their keys gathered in pick order via single-pass int4 loads and block-wide scan, cut
// at LSA_TOP_K; the window and the sinks after
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "launch.h"
#include "osmos/gpu/lsa_ops.h"
#include "osmos/lsa.h"
#include "osmos/mem/ledger_hip.h"

namespace {

constexpr int kThreads = 1024;
constexpr int kWave = 32;
constexpr int kBins = 256;
constexpr int kScoreTile = 32;
static_assert(LSA_TOP_P == kThreads, "a pick a thread: the sort and the gather one block");
static_assert(LSA_DIM == LSA_BUCKETS, "a scores block spans exactly one LSA block (1 physical page)");
static_assert(LSA_BUCKETS % kScoreTile == 0, "scores tiles divide one LSA block cleanly");
static_assert(LSA_CAP == 16, "single-pass int4 gather assumes 16 members per bucket");

__device__ inline uint32_t shfl_up_u32(uint32_t v, int d) {
#if defined(__CUDACC__)
  return __shfl_up_sync(0xFFFFFFFFu, v, d);
#else
  return __shfl_up(v, d, kWave);
#endif
}

__device__ inline uint32_t shfl_xor_u32(uint32_t v, int m) {
#if defined(__CUDACC__)
  return __shfl_xor_sync(0xFFFFFFFFu, v, m);
#else
  return __shfl_xor(v, m, kWave);
#endif
}

__device__ inline uint32_t shfl_u32(uint32_t v, int src) {
#if defined(__CUDACC__)
  return __shfl_sync(0xFFFFFFFFu, v, src);
#else
  return __shfl(v, src, kWave);
#endif
}

__device__ inline uint64_t shfl_xor_u64(uint64_t v, int m) {
  const uint32_t lo = shfl_xor_u32((uint32_t) v, m);
  const uint32_t hi = shfl_xor_u32((uint32_t) (v >> 32), m);
  return ((uint64_t) hi << 32) | lo;
}

__device__ inline uint32_t ballot_u32(bool p) {
#if defined(__CUDACC__)
  return __ballot_sync(0xFFFFFFFFu, p);
#else
  return (uint32_t) __ballot(p);
#endif
}

__device__ inline uint32_t next_pow2_min32(uint32_t x) {
  uint32_t p = kWave;
  while (p < x && p < (uint32_t) kThreads) p <<= 1;
  return p;
}

// a double's bits in an order whose ascending is the value's (NaN sinks to 0)
__device__ inline uint64_t ordered(double v) {
  if (isnan(v)) return 0ull;
  if (v == 0.0) v = 0.0;
  const uint64_t u = (uint64_t) __double_as_longlong(v);
  return u >> 63 ? ~u : u | (1ull << 63);
}

__device__ inline uint64_t phys_bucket(uint32_t b, const int32_t* bt) {
  return bt ? (uint64_t) (uint32_t) bt[b / LSA_BUCKETS] * LSA_BUCKETS + (b % LSA_BUCKETS) : (uint64_t) b;
}

// exclusive scan of v over the block (kThreads = 1024 = 32 waves of 32), 2-barrier wave-prefix scan, total into *total
__device__ uint32_t block_scan(uint32_t v, uint32_t* lds, uint32_t* total) {
  const uint32_t t = threadIdx.x, lane = t & 31u, wave = t >> 5;
  uint32_t s = v;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    const uint32_t x = shfl_up_u32(s, (int) o);
    if (lane >= o) s += x;
  }
  if (lane == 31) lds[wave] = s;
  __syncthreads();
  if (wave == 0) {
    uint32_t ws = lds[lane];
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) {
      const uint32_t x = shfl_up_u32(ws, (int) o);
      if (lane >= o) ws += x;
    }
    lds[lane] = ws;
  }
  __syncthreads();
  const uint32_t base = wave ? lds[wave - 1] : 0u;
  *total = lds[31];
  __syncthreads();
  return base + s - v;
}

// exclusive scan of a 1-bit boolean predicate over the block using __ballot/__popc (eliminates 5 wave shuffles)
__device__ uint32_t block_ballot_scan(bool pred, uint32_t* lds, uint32_t* total) {
  const uint32_t t = threadIdx.x, lane = t & 31u, wave = t >> 5;
  const uint32_t m = ballot_u32(pred);
  const uint32_t r = (uint32_t) __popc(m & ((1u << lane) - 1u));
  if (lane == 0) lds[wave] = (uint32_t) __popc(m);
  __syncthreads();
  if (wave == 0) {
    uint32_t ws = lds[lane];
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) {
      const uint32_t x = shfl_up_u32(ws, (int) o);
      if (lane >= o) ws += x;
    }
    lds[lane] = ws;
  }
  __syncthreads();
  const uint32_t base = wave ? lds[wave - 1] : 0u;
  *total = lds[31];
  __syncthreads();
  return base + r;
}

// wave-aggregated atomicAdd for boolean selection (1 atomic per active wave instead of up to 32)
__device__ inline uint32_t wave_alloc_slot(bool take, uint32_t* counter) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t m = ballot_u32(take);
  if (!m) return 0u;
  const int leader = __ffs(m) - 1;
  uint32_t base = 0u;
  if ((int) lane == leader) base = atomicAdd(counter, (uint32_t) __popc(m));
  base = shfl_u32(base, leader);
  return base + (uint32_t) __popc(m & ((1u << lane) - 1u));
}

// 8-wave parallel reverse inclusive scan over hist[256]: finds unique bin b from 255 down to 0 where
// above < cur_want && (above + hist[b] >= cur_want || b == 0). writes winning bin, remaining want, bin count.
__device__ inline void find_radix_bin(const uint32_t* hist, uint32_t cur_want, uint32_t* lds, uint32_t* out_bin,
                                      uint32_t* out_want, uint32_t* out_bin_n) {
  constexpr uint32_t kHistWaves = kBins / kWave;
  const uint32_t tid = threadIdx.x;
  const uint32_t hl = tid & 31u, hwv = tid >> 5;
  uint32_t c = 0u, s_inc = 0u;
  if (tid < kBins) {
    c = s_inc = hist[kBins - 1u - tid];
#pragma unroll
    for (uint32_t o = 1; o < kWave; o <<= 1) {
      const uint32_t u = shfl_up_u32(s_inc, (int) o);
      if (hl >= o) s_inc += u;
    }
    if (hl == kWave - 1u) lds[hwv] = s_inc;
  }
  __syncthreads();
  if (tid < kWave) {
    uint32_t x = tid < kHistWaves ? lds[tid] : 0u;
    const uint32_t own = x;
#pragma unroll
    for (uint32_t o = 1; o < kHistWaves; o <<= 1) {
      const uint32_t u = shfl_up_u32(x, (int) o);
      if (tid >= o) x += u;
    }
    if (tid < kHistWaves) lds[tid] = x - own;
  }
  __syncthreads();
  if (tid < kBins) {
    const uint32_t inc = s_inc + lds[hwv], acc = inc - c;
    if (acc < cur_want && (inc >= cur_want || tid == kBins - 1u)) {
      *out_bin = kBins - 1u - tid;
      *out_want = cur_want - acc;
      *out_bin_n = c;
    }
  }
  __syncthreads();
}

__device__ inline float bf16_round(float v) {  // to nearest, ties to even (src/lsa's); preserves sNaN as qNaN
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return __uint_as_float((u | 0x00400000u) & 0xFFFF0000u);
  if ((u & 0x7F800000u) != 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xFFFF0000u);
}

struct IndexRunDev {
  LsaIndexRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct IndexBatch {
  IndexRunDev r[N];
};

template <uint32_t NK, uint32_t NQ>
struct IndexKqBatch {
  IndexRunDev kr[NK];
  IndexRunDev qr[NQ];
};

__device__ inline void index_run_body(const LsaIndexRun& run, uint32_t psh, uint32_t row_stride, uint32_t group,
                                      uint32_t head_dim, LsaDims dims, uint32_t in, const float* __restrict__ W,
                                      bool bf16, float* x, double* y, double* norm) {
  const uint32_t t = blockIdx.x, d = threadIdx.x;
  if (t >= run.n) return;
  const uint32_t n0 = dims.hi0 - dims.lo0, free = n0 + (dims.hi1 - dims.lo1);
  const float* row = run.src + (uint64_t) t * row_stride;
  for (uint32_t i = d; i < in; i += LSA_DIM) {
    const uint32_t h = i / free, j = i % free, dim = j < n0 ? dims.lo0 + j : dims.lo1 + (j - n0);
    float v = 0.0f;
    for (uint32_t g = 0; g < group; g++) v += row[(h * group + g) * head_dim + dim];
    x[i] = v;
  }
  __syncthreads();
  double s = 0.0;
  uint32_t i = 0;
  for (; i + 4u <= in; i += 4u) {
    const double w0 = (double) W[(uint64_t) (i + 0u) * LSA_DIM + d];
    const double w1 = (double) W[(uint64_t) (i + 1u) * LSA_DIM + d];
    const double w2 = (double) W[(uint64_t) (i + 2u) * LSA_DIM + d];
    const double w3 = (double) W[(uint64_t) (i + 3u) * LSA_DIM + d];
    s = __dadd_rn(s, __dmul_rn((double) x[i + 0u], w0));
    s = __dadd_rn(s, __dmul_rn((double) x[i + 1u], w1));
    s = __dadd_rn(s, __dmul_rn((double) x[i + 2u], w2));
    s = __dadd_rn(s, __dmul_rn((double) x[i + 3u], w3));
  }
  for (; i < in; i++) s = __dadd_rn(s, __dmul_rn((double) x[i], (double) W[(uint64_t) i * LSA_DIM + d]));
  y[d] = s;
  __syncthreads();
  if (d == 0) {
    constexpr double kNormFloor = 1e-12;  // F64 L2-norm clamp floor (prevents div-by-zero on zero index vectors)
    double n = 0.0;
    for (int k = 0; k < LSA_DIM; k++) n = __dadd_rn(n, __dmul_rn(y[k], y[k]));
    n = sqrt(n);
    *norm = n < kNormFloor ? kNormFloor : n;
  }
  __syncthreads();
  const float v = (float) (y[d] / *norm);
  const uint32_t pos = run.pos0 + t;
  const uint64_t out_row =
      run.block_table
          ? ((uint64_t) (uint32_t) run.block_table[pos >> psh] << psh) + (pos & (run.page_size - 1u))
          : (uint64_t) t;
  run.out[out_row * LSA_DIM + d] = bf16 ? bf16_round(v) : v;
}

template <uint32_t N>
__global__ __launch_bounds__(LSA_DIM) void index_runs_kernel(IndexBatch<N> b, uint32_t row_stride, uint32_t kv_heads,
                                                             uint32_t group, uint32_t head_dim, LsaDims dims,
                                                             uint32_t in, const float* __restrict__ W, bool bf16) {
  __shared__ float x[LSA_IN_MAX];
  __shared__ double y[LSA_DIM];
  __shared__ double norm;
  (void) kv_heads;
  index_run_body(b.r[blockIdx.y].r, b.r[blockIdx.y].page_shift, row_stride, group, head_dim, dims, in, W, bf16, x, y,
                 &norm);
}

template <uint32_t NK, uint32_t NQ>
__global__ __launch_bounds__(LSA_DIM) void index_kq_runs_kernel(IndexKqBatch<NK, NQ> b, uint32_t n_k,
                                                                uint32_t k_stride, const float* __restrict__ wk,
                                                                uint32_t q_stride, uint32_t q_group,
                                                                const float* __restrict__ wq, uint32_t head_dim,
                                                                LsaDims dims, uint32_t in) {
  __shared__ float x[LSA_IN_MAX];
  __shared__ double y[LSA_DIM];
  __shared__ double norm;
  if (blockIdx.y < n_k) {
    const IndexRunDev& rd = b.kr[blockIdx.y];
    index_run_body(rd.r, rd.page_shift, k_stride, 1u, head_dim, dims, in, wk, true, x, y, &norm);
  } else {
    const IndexRunDev& rd = b.qr[blockIdx.y - n_k];
    index_run_body(rd.r, rd.page_shift, q_stride, q_group, head_dim, dims, in, wq, false, x, y, &norm);
  }
}

template <uint32_t N>
struct ReadBatch {
  LsaReadRun r[N];
};

// exact double-precision bucket scores across m independent LSA reads (1 wave = 32 buckets, 8.3 KB LDS -> 2x occupancy)
template <uint32_t N>
__global__ __launch_bounds__(kScoreTile) void scores_runs_kernel(ReadBatch<N> b, uint64_t* __restrict__ keys,
                                                                 uint32_t stride) {
  __shared__ float tile[kScoreTile][LSA_DIM + 1];
  __shared__ float iq_s[LSA_DIM];
  const LsaReadRun& run = b.r[blockIdx.y];
  const uint64_t vis_p = (uint64_t) (run.p / LSA_WINDOW) * LSA_BUCKETS;
  const uint64_t vis_b = (uint64_t) run.blocks * LSA_BUCKETS;
  const uint32_t nb = (uint32_t) (vis_p < vis_b ? vis_p : vis_b);
  const uint32_t t = threadIdx.x, b0 = blockIdx.x * kScoreTile;
  if (b0 >= nb) return;
  iq_s[t] = run.iq[t];
  iq_s[t + kScoreTile] = run.iq[t + kScoreTile];
  const uint32_t blk = blockIdx.x >> 1, half_off = (blockIdx.x & 1u) * kScoreTile;
  const uint64_t pb0 =
      run.block_table ? (uint64_t) (uint32_t) run.block_table[blk] * LSA_BUCKETS + half_off : (uint64_t) b0;
  for (uint32_t i = 0; i < kScoreTile; i++) {
    if (b0 + i < nb) {
      const float2 v = reinterpret_cast<const float2*>(run.cent + (pb0 + i) * LSA_DIM)[t];
      tile[i][2u * t] = v.x;
      tile[i][2u * t + 1u] = v.y;
    } else {
      tile[i][2u * t] = 0.0f;
      tile[i][2u * t + 1u] = 0.0f;
    }
  }
  __syncthreads();
  if (b0 + t >= nb) return;
  double s = 0.0;
  for (int d = 0; d < LSA_DIM; d++) s = __dadd_rn(s, __dmul_rn((double) tile[t][d], (double) iq_s[d]));
  keys[(uint64_t) blockIdx.y * stride + b0 + t] = ordered(s);
}

__device__ inline bool pick_before(uint64_t k1, uint32_t b1, uint64_t k2, uint32_t b2) {
  return b1 != UINT32_MAX && (b2 == UINT32_MAX || k1 > k2 || (k1 == k2 && b1 < b2));
}

// per-token exact 64-bit radix select, wave-register bitonic sort (<= 15 barriers), and single-pass int4 gather
template <uint32_t N>
__global__ __launch_bounds__(kThreads) void select_runs_kernel(ReadBatch<N> b, const uint64_t* __restrict__ keys,
                                                               uint32_t stride) {
  constexpr uint32_t kCandCap = 2816;
  __shared__ uint32_t hist[kBins], lds[kWave], sb[kThreads];
  __shared__ uint64_t sk[kThreads];
  __shared__ union {
    struct {
      uint64_t ck[kCandCap];
      uint32_t cb[kCandCap];
    } cand;
    struct {
      uint64_t sk[2][kThreads];
      uint32_t sb[2][kThreads];
    } sort;
  } smem;
  __shared__ uint64_t s_prefix;
  __shared__ uint32_t s_want, s_above, s_cand_n, s_bin_n, s_win_bin;
  const LsaReadRun& run = b.r[blockIdx.x];
  const uint32_t tid = threadIdx.x, p = run.p;
  const uint32_t win0 = p + 1 > LSA_WINDOW ? p + 1 - LSA_WINDOW : 0;
  const uint64_t vis_p = (uint64_t) (p / LSA_WINDOW) * LSA_BUCKETS;
  const uint64_t vis_b = (uint64_t) run.blocks * LSA_BUCKETS;
  const uint32_t nb = (uint32_t) (vis_p < vis_b ? vis_p : vis_b);
  uint32_t n = 0u;
  if (nb > 0u) {
    const uint64_t* key = keys + (uint64_t) blockIdx.x * stride;
    uint64_t vk = 0ull;
    uint32_t vb = UINT32_MAX;
    if (nb <= LSA_TOP_P) {
      if (tid < nb) vb = tid, vk = key[tid];
    } else {
      if (tid == 0) s_prefix = 0, s_want = LSA_TOP_P, s_above = 0, s_cand_n = 0, s_bin_n = 0;
      sb[tid] = UINT32_MAX, sk[tid] = 0;
      __syncthreads();
      uint64_t mask = 0;
      bool in_lds = false, done = false;
      for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < kBins) hist[tid] = 0;
        __syncthreads();
        const uint64_t prefix = s_prefix;
        uint32_t last_b = 0xffffffffu, run_c = 0u;
        if (!in_lds) {
          for (uint32_t i = tid; i < nb; i += kThreads) {
            const uint64_t k = key[i];
            if ((k & mask) == prefix) {
              const uint32_t bin = (uint32_t) ((k >> shift) & 255u);
              if (bin == last_b) run_c++;
              else {
                if (run_c) atomicAdd(&hist[last_b], run_c);
                last_b = bin, run_c = 1u;
              }
            }
          }
        } else {
          const uint32_t cn = s_cand_n;
          for (uint32_t i = tid; i < cn; i += kThreads) {
            const uint64_t k = smem.cand.ck[i];
            if ((k & mask) == prefix) {
              const uint32_t bin = (uint32_t) ((k >> shift) & 255u);
              if (bin == last_b) run_c++;
              else {
                if (run_c) atomicAdd(&hist[last_b], run_c);
                last_b = bin, run_c = 1u;
              }
            }
          }
        }
        if (run_c) atomicAdd(&hist[last_b], run_c);
        __syncthreads();
        find_radix_bin(hist, s_want, lds, &s_win_bin, &s_want, &s_bin_n);
        if (tid == 0) s_prefix = prefix | ((uint64_t) s_win_bin << shift);
        __syncthreads();
        mask |= 255ull << shift;
        if (s_bin_n == s_want) {
          const uint64_t new_prefix = s_prefix;
          if (!in_lds) {
            for (uint32_t base = 0; base < nb; base += kThreads) {
              const uint32_t i = base + tid;
              const uint64_t k = i < nb ? key[i] : 0ull;
              const bool take = i < nb && (k & mask) >= new_prefix;
              const uint32_t at = wave_alloc_slot(take, &s_above);
              if (take) sb[at] = i, sk[at] = k;
            }
          } else {
            const uint32_t cn = s_cand_n;
            for (uint32_t base = 0; base < cn; base += kThreads) {
              const uint32_t i = base + tid;
              const uint64_t k = i < cn ? smem.cand.ck[i] : 0ull;
              const bool take = i < cn && (k & mask) >= new_prefix;
              const uint32_t at = wave_alloc_slot(take, &s_above);
              if (take) sb[at] = smem.cand.cb[i], sk[at] = k;
            }
          }
          __syncthreads();
          done = true;
          break;
        }
        if (!in_lds && shift > 0 && s_bin_n <= kCandCap) {
          const uint64_t new_prefix = s_prefix;
          uint32_t cn = 0;
          for (uint32_t base = 0; base < nb; base += kThreads) {
            const uint32_t b_id = base + tid;
            const uint64_t k = b_id < nb ? key[b_id] : 0;
            const uint64_t km = k & mask;
            const bool gt = b_id < nb && km > new_prefix, eq = b_id < nb && km == new_prefix;
            const uint32_t at = wave_alloc_slot(gt, &s_above);
            if (gt) sb[at] = b_id, sk[at] = k;
            uint32_t total = 0;
            const uint32_t rank = block_ballot_scan(eq, lds, &total);
            if (eq) smem.cand.ck[cn + rank] = k, smem.cand.cb[cn + rank] = b_id;
            cn += total;
          }
          if (tid == 0) s_cand_n = cn;
          __syncthreads();
          in_lds = true;
        }
      }
      if (!done) {
        const uint64_t thr = s_prefix;
        const uint32_t ties = s_want, above_n = LSA_TOP_P - ties;
        uint32_t taken = 0;
        const uint32_t lim = in_lds ? s_cand_n : nb;
        for (uint32_t base = 0; base < lim; base += kThreads) {
          const uint32_t idx = base + tid;
          const uint64_t k = idx < lim ? (in_lds ? smem.cand.ck[idx] : key[idx]) : 0;
          const uint32_t b_id = idx < lim ? (in_lds ? smem.cand.cb[idx] : idx) : UINT32_MAX;
          const bool gt = idx < lim && k > thr, eq = idx < lim && k == thr;
          const uint32_t at = wave_alloc_slot(gt, &s_above);
          if (gt) sb[at] = b_id, sk[at] = k;
          uint32_t total = 0;
          const uint32_t rank = block_ballot_scan(eq, lds, &total);
          if (eq && taken + rank < ties) sb[above_n + taken + rank] = b_id, sk[above_n + taken + rank] = k;
          taken += total;
        }
        __syncthreads();
      }
      vk = sk[tid], vb = sb[tid];
      __syncthreads();  // ensure all smem.cand reads done before smem.sort reuses union
    }
    const uint32_t n_sort = next_pow2_min32(nb < LSA_TOP_P ? nb : LSA_TOP_P);
    uint32_t ping = 0u;
    for (uint32_t size = 2; size <= n_sort; size <<= 1) {
      const bool up = (tid & size) == 0;
      for (uint32_t j = size >> 1; j >= kWave; j >>= 1) {
        if (tid < n_sort) smem.sort.sk[ping][tid] = vk, smem.sort.sb[ping][tid] = vb;
        __syncthreads();
        if (tid < n_sort) {
          const uint32_t o = tid ^ j;
          const uint64_t ok = smem.sort.sk[ping][o];
          const uint32_t ob = smem.sort.sb[ping][o];
          const bool want_lo = up ^ ((tid & j) != 0);
          if (want_lo ? pick_before(ok, ob, vk, vb) : pick_before(vk, vb, ok, ob)) vk = ok, vb = ob;
        }
        ping ^= 1u;
      }
      if (tid < n_sort) {
        const uint32_t j0 = size < kWave ? (size >> 1) : (uint32_t) (kWave >> 1);
        for (uint32_t j = j0; j > 0; j >>= 1) {
          const uint64_t ok = shfl_xor_u64(vk, (int) j);
          const uint32_t ob = shfl_xor_u32(vb, (int) j);
          const bool want_lo = up ^ ((tid & j) != 0);
          if (want_lo ? pick_before(ok, ob, vk, vb) : pick_before(vk, vb, ok, ob)) vk = ok, vb = ob;
        }
      }
    }
    const uint32_t pb = vb;
    const uint64_t mb = pb != UINT32_MAX ? phys_bucket(pb, run.block_table) : 0;
    int4 mem4[4];
    uint32_t mine = 0;
    if (pb != UINT32_MAX) {
      const int4* mp = reinterpret_cast<const int4*>(run.members + mb * LSA_CAP);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        mem4[q] = mp[q];
        mine += (mem4[q].x >= LSA_SINK && (uint32_t) mem4[q].x < win0);
        mine += (mem4[q].y >= LSA_SINK && (uint32_t) mem4[q].y < win0);
        mine += (mem4[q].z >= LSA_SINK && (uint32_t) mem4[q].z < win0);
        mine += (mem4[q].w >= LSA_SINK && (uint32_t) mem4[q].w < win0);
      }
    }
    uint32_t total = 0;
    uint32_t at = block_scan(mine, lds, &total);
    if (pb != UINT32_MAX && at < LSA_TOP_K) {
      auto emit = [&](int32_t m) {
        if (at < LSA_TOP_K && m >= LSA_SINK && (uint32_t) m < win0) run.out[at++] = (uint32_t) m;
      };
#pragma unroll
      for (int q = 0; q < 4; q++) {
        emit(mem4[q].x);
        emit(mem4[q].y);
        emit(mem4[q].z);
        emit(mem4[q].w);
      }
    }
    n = total < LSA_TOP_K ? total : LSA_TOP_K;
  }
  const uint32_t win = p + 1 - win0, sinks = LSA_SINK < win0 ? LSA_SINK : win0 < p + 1 ? win0 : p + 1;
  for (uint32_t i = tid; i < win; i += kThreads) run.out[n + i] = win0 + i;
  for (uint32_t i = tid; i < sinks; i += kThreads) run.out[n + win + i] = i;
  if (tid == 0) *run.n = n + win + sinks;
}

template <uint32_t N>
bool launch_index_runs(const LsaIndexRun* runs, uint32_t m, uint32_t row_stride, uint32_t kv_heads, uint32_t group,
                       uint32_t head_dim, const LsaDims& dims, uint32_t in, const float* W, bool bf16, hipStream_t st) {
  IndexBatch<N> b{};
  uint32_t max_n = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i].r = runs[i];
    b.r[i].page_shift = runs[i].block_table ? (uint32_t) __builtin_ctz(runs[i].page_size) : 0u;
    if (runs[i].n > max_n) max_n = runs[i].n;
  }
  index_runs_kernel<N><<<dim3(max_n, m), LSA_DIM, 0, st>>>(b, row_stride, kv_heads, group, head_dim, dims, in, W, bf16);
  return launches::ok();
}

template <uint32_t NK, uint32_t NQ>
bool launch_index_kq_runs(const LsaIndexRun* kr, uint32_t nk, uint32_t k_stride, const float* wk, const LsaIndexRun* qr,
                          uint32_t nq, uint32_t q_stride, uint32_t q_group, const float* wq, uint32_t head_dim,
                          const LsaDims& dims, uint32_t in, hipStream_t st) {
  IndexKqBatch<NK, NQ> b{};
  uint32_t max_n = 0;
  for (uint32_t i = 0; i < nk; i++) {
    b.kr[i].r = kr[i];
    b.kr[i].page_shift = kr[i].block_table ? (uint32_t) __builtin_ctz(kr[i].page_size) : 0u;
    if (kr[i].n > max_n) max_n = kr[i].n;
  }
  for (uint32_t i = 0; i < nq; i++) {
    b.qr[i].r = qr[i];
    b.qr[i].page_shift = qr[i].block_table ? (uint32_t) __builtin_ctz(qr[i].page_size) : 0u;
    if (qr[i].n > max_n) max_n = qr[i].n;
  }
  index_kq_runs_kernel<NK, NQ><<<dim3(max_n, nk + nq), LSA_DIM, 0, st>>>(b, nk, k_stride, wk, q_stride, q_group, wq,
                                                                         head_dim, dims, in);
  return launches::ok();
}

template <uint32_t N>
bool launch_read_runs(const LsaReadRun* runs, uint32_t m, uint64_t* keys, uint32_t stride, hipStream_t st) {
  ReadBatch<N> b{};
  uint32_t max_nb = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    const uint64_t vis_p = (uint64_t) (b.r[i].p / LSA_WINDOW) * LSA_BUCKETS;
    const uint64_t vis_b = (uint64_t) b.r[i].blocks * LSA_BUCKETS;
    const uint32_t nb = (uint32_t) (vis_p < vis_b ? vis_p : vis_b);
    if (nb > max_nb) max_nb = nb;
  }
  if (max_nb) {
    scores_runs_kernel<N><<<dim3((max_nb + kScoreTile - 1) / kScoreTile, m), kScoreTile, 0, st>>>(b, keys, stride);
    if (!launches::ok()) return false;
  }
  select_runs_kernel<N><<<m, kThreads, 0, st>>>(b, keys, stride);
  return launches::ok();
}

static bool index_runs_valid(const LsaIndexRun* runs, uint32_t n_runs) {
  for (uint32_t r = 0; r < n_runs; r++) {
    if (!runs[r].src || !runs[r].out || !runs[r].n) return false;
    if (runs[r].block_table) {
      if (!runs[r].page_size || (runs[r].page_size & (runs[r].page_size - 1u)) != 0 ||
          (uint64_t) runs[r].pos0 + runs[r].n > UINT32_MAX)
        return false;
    } else if (runs[r].page_size) {
      return false;
    }
  }
  return true;
}

}  // namespace

extern "C" bool lsa_index_runs_gpu(const LsaIndexRun* runs, uint32_t n_runs, uint32_t row_stride, uint32_t kv_heads,
                                   uint32_t group, uint32_t head_dim, const LsaDims* dims, const float* W, bool bf16,
                                   void* stream) {
  if (!runs || !n_runs || !W || !kv_heads || !group || !head_dim || !dims || dims->lo0 > dims->hi0 ||
      dims->lo1 > dims->hi1 || dims->hi0 > head_dim || dims->hi1 > head_dim ||
      (dims->hi1 > dims->lo1 && dims->lo1 < dims->hi0))
    return false;
  const uint64_t free = (uint64_t) (dims->hi0 - dims->lo0) + (uint64_t) (dims->hi1 - dims->lo1);
  const uint64_t in64 = (uint64_t) kv_heads * free;
  if (!in64 || in64 > LSA_IN_MAX) return false;
  const uint32_t in = (uint32_t) in64;
  if ((uint64_t) kv_heads * group > UINT64_MAX / head_dim || (uint64_t) kv_heads * group * head_dim > row_stride)
    return false;
  if (!index_runs_valid(runs, n_runs)) return false;
  const hipStream_t st = launches::st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += LSA_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < LSA_RUNS_MAX ? n_runs - r0 : LSA_RUNS_MAX;
    const bool launched =
        m == 1   ? launch_index_runs<1>(runs + r0, m, row_stride, kv_heads, group, head_dim, *dims, in, W, bf16, st)
        : m <= 8 ? launch_index_runs<8>(runs + r0, m, row_stride, kv_heads, group, head_dim, *dims, in, W, bf16, st)
                 : launch_index_runs<LSA_RUNS_MAX>(runs + r0, m, row_stride, kv_heads, group, head_dim, *dims, in, W,
                                                   bf16, st);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool lsa_index_kq_runs_gpu(const LsaIndexRun* k_runs, uint32_t n_k, uint32_t k_stride, const float* wk,
                                      const LsaIndexRun* q_runs, uint32_t n_q, uint32_t q_stride, uint32_t q_group,
                                      const float* wq, uint32_t kv_heads, uint32_t head_dim, const LsaDims* dims,
                                      void* stream) {
  if (!n_k || !n_q) {
    if (n_k && !lsa_index_runs_gpu(k_runs, n_k, k_stride, kv_heads, 1u, head_dim, dims, wk, true, stream)) return false;
    if (n_q && !lsa_index_runs_gpu(q_runs, n_q, q_stride, kv_heads, q_group, head_dim, dims, wq, false, stream))
      return false;
    return n_k || n_q;
  }
  if (!k_runs || !q_runs || !wk || !wq || !kv_heads || !q_group || !head_dim || !dims || dims->lo0 > dims->hi0 ||
      dims->lo1 > dims->hi1 || dims->hi0 > head_dim || dims->hi1 > head_dim ||
      (dims->hi1 > dims->lo1 && dims->lo1 < dims->hi0))
    return false;
  const uint64_t free = (uint64_t) (dims->hi0 - dims->lo0) + (uint64_t) (dims->hi1 - dims->lo1);
  const uint64_t in64 = (uint64_t) kv_heads * free;
  if (!in64 || in64 > LSA_IN_MAX) return false;
  const uint32_t in = (uint32_t) in64;
  if ((uint64_t) kv_heads > UINT64_MAX / head_dim || (uint64_t) kv_heads * head_dim > k_stride ||
      (uint64_t) kv_heads * q_group > UINT64_MAX / head_dim || (uint64_t) kv_heads * q_group * head_dim > q_stride)
    return false;
  if (!index_runs_valid(k_runs, n_k) || !index_runs_valid(q_runs, n_q)) return false;
  if (n_k > LSA_RUNS_MAX || n_q > LSA_RUNS_MAX)
    return lsa_index_runs_gpu(k_runs, n_k, k_stride, kv_heads, 1u, head_dim, dims, wk, true, stream) &&
           lsa_index_runs_gpu(q_runs, n_q, q_stride, kv_heads, q_group, head_dim, dims, wq, false, stream);
  const hipStream_t st = launches::st(stream);
  if (n_k == 1 && n_q == 1)
    return launch_index_kq_runs<1, 1>(k_runs, n_k, k_stride, wk, q_runs, n_q, q_stride, q_group, wq, head_dim, *dims,
                                      in, st);
  if (n_k <= 8 && n_q <= 8)
    return launch_index_kq_runs<8, 8>(k_runs, n_k, k_stride, wk, q_runs, n_q, q_stride, q_group, wq, head_dim, *dims,
                                      in, st);
  return launch_index_kq_runs<LSA_RUNS_MAX, LSA_RUNS_MAX>(k_runs, n_k, k_stride, wk, q_runs, n_q, q_stride, q_group, wq,
                                                          head_dim, *dims, in, st);
}

extern "C" bool lsa_index_paged_gpu(const float* src, uint32_t n, uint32_t row_stride, uint32_t kv_heads,
                                    uint32_t group, uint32_t head_dim, const LsaDims* dims, const float* W, bool bf16,
                                    float* out, uint32_t pos0, const int32_t* block_table, uint32_t page_size,
                                    void* stream) {
  const LsaIndexRun run = {src, out, n, pos0, block_table, page_size};
  return lsa_index_runs_gpu(&run, 1, row_stride, kv_heads, group, head_dim, dims, W, bf16, stream);
}

extern "C" bool lsa_index_gpu(const float* src, uint32_t n, uint32_t row_stride, uint32_t kv_heads, uint32_t group,
                              uint32_t head_dim, const LsaDims* dims, const float* W, bool bf16, float* out,
                              void* stream) {
  return lsa_index_paged_gpu(src, n, row_stride, kv_heads, group, head_dim, dims, W, bf16, out, 0, nullptr, 0, stream);
}

struct LsaScratch {
  OsmosLedger* ledger;  // borrowed: its buffer counted in it
  uint32_t max;
  uint64_t* key;
};

extern "C" uint64_t* lsa_scratch_keys(LsaScratch* s) { return s ? s->key : nullptr; }

extern "C" LsaScratch* lsa_scratch_create(OsmosLedger* l, uint32_t max_buckets) {
  LsaScratch* s = (LsaScratch*) calloc(1, sizeof *s);
  if (!s) return nullptr;
  s->max = max_buckets, s->ledger = l;
  if (ledger_malloc(l, (void**) &s->key, (max_buckets ? max_buckets : 1) * 8ull) != hipSuccess) {
    lsa_scratch_destroy(s);
    return nullptr;
  }
  return s;
}

extern "C" void lsa_scratch_destroy(LsaScratch* s) {
  if (!s) return;
  if (s->key) (void) ledger_free(s->ledger, s->key);
  free(s);
}

extern "C" bool lsa_read_paged_gpu(const float* iq, uint32_t p, const float* cent, const int32_t* members,
                                   uint32_t blocks, const int32_t* block_table, LsaScratch* s, uint32_t* out,
                                   uint32_t* n, void* stream) {
  if (!s) return false;
  const LsaReadRun run = {iq, cent, members, p, blocks, out, n, block_table};
  return lsa_read_runs_gpu(&run, 1, s->key, 1, s->max, stream);
}

extern "C" bool lsa_read_gpu(const float* iq, uint32_t p, const float* cent, const int32_t* members, uint32_t blocks,
                             LsaScratch* s, uint32_t* out, uint32_t* n, void* stream) {
  return lsa_read_paged_gpu(iq, p, cent, members, blocks, nullptr, s, out, n, stream);
}

extern "C" bool lsa_read_runs_gpu(const LsaReadRun* runs, uint32_t n_runs, uint64_t* keys_scratch, uint32_t cap,
                                  uint32_t max_buckets, void* stream) {
  if (!runs || !n_runs || !keys_scratch || !cap) return false;
  for (uint32_t r = 0; r < n_runs; r++) {
    if (!runs[r].iq || !runs[r].out || !runs[r].n || runs[r].p == UINT32_MAX) return false;
    const uint64_t bmax = (uint64_t) runs[r].blocks * LSA_BUCKETS;
    if (bmax > UINT32_MAX) return false;
    uint64_t nb = (uint64_t) (runs[r].p / LSA_WINDOW) * LSA_BUCKETS;
    if (bmax < nb) nb = bmax;
    if (nb > max_buckets) return false;
    if (nb && (!runs[r].cent || !runs[r].members)) return false;
  }
  const uint32_t step = cap < LSA_RUNS_MAX ? cap : LSA_RUNS_MAX;
  const hipStream_t st = launches::st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += step) {
    const uint32_t m = n_runs - r0 < step ? n_runs - r0 : step;
    const bool launched = m == 1   ? launch_read_runs<1>(runs + r0, m, keys_scratch, max_buckets, st)
                          : m <= 8 ? launch_read_runs<8>(runs + r0, m, keys_scratch, max_buckets, st)
                                   : launch_read_runs<LSA_RUNS_MAX>(runs + r0, m, keys_scratch, max_buckets, st);
    if (!launched) return false;
  }
  return true;
}

// a prompt's reads in a batch (lsa_read_batch_gpu): transposed conflict-free float4 scores tile (F32, dims in order,
// -ffp-contract=off), then a block a token - 8-wave parallel radix select over ordered bits, wave-register bitonic
// sort (<= 15 barriers, early-skip nb == 0), and single-pass int4 member gather
namespace {

constexpr int kBt = 32, kBb = 64;  // a scores tile: tokens x buckets (256 threads: a thread 2 tokens x 4 buckets)
static_assert(kBb == LSA_BUCKETS, "a batch scores tile spans exactly one LSA block (1 physical page)");

__global__ __launch_bounds__(256) void batch_scores_kernel(const float* __restrict__ iq, uint32_t n, uint32_t p0,
                                                           const float* __restrict__ cent,
                                                           const int32_t* __restrict__ bt, uint32_t blocks,
                                                           uint32_t stride, float* __restrict__ out) {
  // Transposed LDS: qs[d][t] (+1 pad) and cs[d][b] (+4 pad: 16B aligned float4 reads, zero bank conflicts)
  __shared__ __attribute__((aligned(16))) float qs[LSA_DIM][kBt + 1];
  __shared__ __attribute__((aligned(16))) float cs[LSA_DIM][kBb + 4];
  const uint32_t t0 = blockIdx.y * kBt, b0 = blockIdx.x * kBb, tid = threadIdx.x;
  const uint32_t last = t0 + kBt < n ? t0 + kBt : n;
  uint32_t vis = (p0 + last - 1) / LSA_WINDOW;
  vis = (vis < blocks ? vis : blocks) * LSA_BUCKETS;
  if (b0 >= vis) return;
  const uint64_t pb0 = bt ? (uint64_t) (uint32_t) bt[blockIdx.x] * LSA_BUCKETS : (uint64_t) b0;
#pragma unroll
  for (uint32_t i = tid; i < kBt * (LSA_DIM / 4); i += 256u) {
    const uint32_t t = i / (LSA_DIM / 4), d4 = (i % (LSA_DIM / 4)) * 4u;
    const float4 v =
        t0 + t < n ? reinterpret_cast<const float4*>(iq + (uint64_t) (t0 + t) * LSA_DIM)[d4 >> 2] : make_float4(0, 0, 0, 0);
    qs[d4 + 0u][t] = v.x;
    qs[d4 + 1u][t] = v.y;
    qs[d4 + 2u][t] = v.z;
    qs[d4 + 3u][t] = v.w;
  }
#pragma unroll
  for (uint32_t i = tid; i < kBb * (LSA_DIM / 4); i += 256u) {
    const uint32_t b = i / (LSA_DIM / 4), d4 = (i % (LSA_DIM / 4)) * 4u;
    const float4 v = b0 + b < vis ? reinterpret_cast<const float4*>(cent + (pb0 + b) * LSA_DIM)[d4 >> 2]
                                  : make_float4(0, 0, 0, 0);
    cs[d4 + 0u][b] = v.x;
    cs[d4 + 1u][b] = v.y;
    cs[d4 + 2u][b] = v.z;
    cs[d4 + 3u][b] = v.w;
  }
  __syncthreads();
  const uint32_t tx = tid & 15u, ty = tid >> 4;
  float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
  float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
#pragma unroll 4
  for (int d = 0; d < LSA_DIM; d++) {
    const float q0 = qs[d][ty * 2u + 0u], q1 = qs[d][ty * 2u + 1u];
    const float4 cv = *reinterpret_cast<const float4*>(&cs[d][tx * 4u]);
    acc00 = acc00 + cv.x * q0;
    acc01 = acc01 + cv.y * q0;
    acc02 = acc02 + cv.z * q0;
    acc03 = acc03 + cv.w * q0;
    acc10 = acc10 + cv.x * q1;
    acc11 = acc11 + cv.y * q1;
    acc12 = acc12 + cv.z * q1;
    acc13 = acc13 + cv.w * q1;
  }
  const bool vec_out = (stride & 3u) == 0u && b0 + tx * 4u + 3u < vis;
  const uint32_t r0 = t0 + ty * 2u, r1 = r0 + 1u;
  if (r0 < n) {
    if (vec_out) {
      *reinterpret_cast<float4*>(out + (uint64_t) r0 * stride + b0 + tx * 4u) = make_float4(acc00, acc01, acc02, acc03);
    } else {
      const float a[4] = {acc00, acc01, acc02, acc03};
#pragma unroll
      for (int j = 0; j < 4; j++)
        if (b0 + tx * 4u + j < vis) out[(uint64_t) r0 * stride + b0 + tx * 4u + j] = a[j];
    }
  }
  if (r1 < n) {
    if (vec_out) {
      *reinterpret_cast<float4*>(out + (uint64_t) r1 * stride + b0 + tx * 4u) = make_float4(acc10, acc11, acc12, acc13);
    } else {
      const float a[4] = {acc10, acc11, acc12, acc13};
#pragma unroll
      for (int j = 0; j < 4; j++)
        if (b0 + tx * 4u + j < vis) out[(uint64_t) r1 * stride + b0 + tx * 4u + j] = a[j];
    }
  }
}

// a float's bits in an order whose ascending is the value's (NaN sinks to 0)
__device__ inline uint32_t ordered32(float v) {
  if (isnan(v)) return 0u;
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  return u & 0x80000000u ? ~u : u | 0x80000000u;
}

__global__ __launch_bounds__(kThreads) void batch_select_kernel(const float* __restrict__ sc, uint32_t stride,
                                                                uint32_t n, uint32_t p0, uint32_t blocks,
                                                                const int32_t* __restrict__ members,
                                                                const int32_t* __restrict__ bt,
                                                                uint32_t* __restrict__ lists,
                                                                int32_t* __restrict__ counts) {
  constexpr uint32_t kCandCap32 = 4096;  // 4096 * 8 = 32 KB unioned with 16 KB ping-pong sort_buf -> 42.1 KB <= 48 KB
  __shared__ uint32_t hist[kBins], lds[kWave];
  __shared__ uint64_t key[kThreads];
  __shared__ union {
    struct {
      uint32_t ck[kCandCap32];
      uint32_t cb[kCandCap32];
    } cand;
    uint64_t sort[2][kThreads];
  } smem;
  __shared__ uint32_t s_prefix, s_want, s_above, s_cand_n, s_bin_n, s_win_bin;
  const uint32_t t = blockIdx.x, tid = threadIdx.x, p = p0 + t;
  const uint32_t win0 = p + 1 > LSA_WINDOW ? p + 1 - LSA_WINDOW : 0;
  uint32_t nb = p / LSA_WINDOW;
  nb = (nb < blocks ? nb : blocks) * LSA_BUCKETS;
  uint32_t* out = lists + (uint64_t) t * LSA_READ_MAX;
  uint32_t nk = 0u;
  if (nb > 0u) {
    const float* row = sc + (uint64_t) t * stride;
    uint64_t v = ~0ull;
    if (nb <= LSA_TOP_P) {
      if (tid < nb) {
        const uint32_t k = ordered32(row[tid]);
        v = ((uint64_t) (~k) << 32) | tid;
      }
    } else {
      if (tid == 0) s_prefix = 0, s_want = LSA_TOP_P, s_above = 0, s_cand_n = 0, s_bin_n = 0;
      key[tid] = ~0ull;
      __syncthreads();
      uint32_t mask = 0;
      bool in_lds = false, done = false;
      for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < kBins) hist[tid] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        uint32_t last_b = 0xffffffffu, run_c = 0u;
        if (!in_lds) {
          for (uint32_t b = tid; b < nb; b += kThreads) {
            const uint32_t k = ordered32(row[b]);
            if ((k & mask) == prefix) {
              const uint32_t bin = (k >> shift) & 255u;
              if (bin == last_b) run_c++;
              else {
                if (run_c) atomicAdd(&hist[last_b], run_c);
                last_b = bin, run_c = 1u;
              }
            }
          }
        } else {
          const uint32_t cn = s_cand_n;
          for (uint32_t i = tid; i < cn; i += kThreads) {
            const uint32_t k = smem.cand.ck[i];
            if ((k & mask) == prefix) {
              const uint32_t bin = (k >> shift) & 255u;
              if (bin == last_b) run_c++;
              else {
                if (run_c) atomicAdd(&hist[last_b], run_c);
                last_b = bin, run_c = 1u;
              }
            }
          }
        }
        if (run_c) atomicAdd(&hist[last_b], run_c);
        __syncthreads();
        find_radix_bin(hist, s_want, lds, &s_win_bin, &s_want, &s_bin_n);
        if (tid == 0) s_prefix = prefix | (s_win_bin << shift);
        __syncthreads();
        mask |= 255u << shift;
        if (s_bin_n == s_want) {
          const uint32_t new_prefix = s_prefix;
          if (!in_lds) {
            for (uint32_t base = 0; base < nb; base += kThreads) {
              const uint32_t b = base + tid;
              const uint32_t k = b < nb ? ordered32(row[b]) : 0u;
              const bool take = b < nb && (k & mask) >= new_prefix;
              const uint32_t at = wave_alloc_slot(take, &s_above);
              if (take) key[at] = ((uint64_t) (~k) << 32) | b;
            }
          } else {
            const uint32_t cn = s_cand_n;
            for (uint32_t base = 0; base < cn; base += kThreads) {
              const uint32_t i = base + tid;
              const uint32_t k = i < cn ? smem.cand.ck[i] : 0u;
              const bool take = i < cn && (k & mask) >= new_prefix;
              const uint32_t at = wave_alloc_slot(take, &s_above);
              if (take) key[at] = ((uint64_t) (~k) << 32) | smem.cand.cb[i];
            }
          }
          __syncthreads();
          done = true;
          break;
        }
        if (!in_lds && shift > 0 && s_bin_n <= kCandCap32) {
          const uint32_t new_prefix = s_prefix;
          uint32_t cn = 0;
          for (uint32_t base = 0; base < nb; base += kThreads) {
            const uint32_t b = base + tid;
            const uint32_t k = b < nb ? ordered32(row[b]) : 0;
            const uint32_t km = k & mask;
            const bool gt = b < nb && km > new_prefix, eq = b < nb && km == new_prefix;
            const uint32_t at = wave_alloc_slot(gt, &s_above);
            if (gt) key[at] = ((uint64_t) (~k) << 32) | b;
            uint32_t total = 0;
            const uint32_t r = block_ballot_scan(eq, lds, &total);
            if (eq) smem.cand.ck[cn + r] = k, smem.cand.cb[cn + r] = b;
            cn += total;
          }
          if (tid == 0) s_cand_n = cn;
          __syncthreads();
          in_lds = true;
        }
      }
      if (!done) {
        const uint32_t thr = s_prefix, ties = s_want, above_n = LSA_TOP_P - ties;
        uint32_t taken = 0;
        const uint32_t lim = in_lds ? s_cand_n : nb;
        for (uint32_t base = 0; base < lim; base += kThreads) {
          const uint32_t idx = base + tid;
          const uint32_t k = idx < lim ? (in_lds ? smem.cand.ck[idx] : ordered32(row[idx])) : 0;
          const uint32_t b = idx < lim ? (in_lds ? smem.cand.cb[idx] : idx) : 0;
          const bool gt = idx < lim && k > thr, eq = idx < lim && k == thr;
          const uint32_t at = wave_alloc_slot(gt, &s_above);
          if (gt) key[at] = ((uint64_t) (~k) << 32) | b;  // ascending: score descending, then the lower bucket
          uint32_t total = 0;
          const uint32_t r = block_ballot_scan(eq, lds, &total);
          if (eq && taken + r < ties) key[above_n + taken + r] = ((uint64_t) (~k) << 32) | b;
          taken += total;
        }
        __syncthreads();
      }
      v = key[tid];
      __syncthreads();  // ensure all smem.cand reads done before smem.sort reuses union
    }
    // wave-register bitonic sort ascending (empties ~0ull last): <= 15 barriers for 1024 (10 for <= 512)
    const uint32_t n_sort = next_pow2_min32(nb < LSA_TOP_P ? nb : LSA_TOP_P);
    uint32_t ping = 0u;
    for (uint32_t size = 2; size <= n_sort; size <<= 1) {
      const bool up = (tid & size) == 0;
      for (uint32_t j = size >> 1; j >= kWave; j >>= 1) {
        if (tid < n_sort) smem.sort[ping][tid] = v;
        __syncthreads();
        if (tid < n_sort) {
          const uint64_t ov = smem.sort[ping][tid ^ j];
          const bool want_lo = up ^ ((tid & j) != 0);
          v = want_lo ? (v < ov ? v : ov) : (v > ov ? v : ov);
        }
        ping ^= 1u;
      }
      if (tid < n_sort) {
        const uint32_t j0 = size < kWave ? (size >> 1) : (uint32_t) (kWave >> 1);
        for (uint32_t j = j0; j > 0; j >>= 1) {
          const uint64_t ov = shfl_xor_u64(v, (int) j);
          const bool want_lo = up ^ ((tid & j) != 0);
          v = want_lo ? (v < ov ? v : ov) : (v > ov ? v : ov);
        }
      }
    }
    // single-pass int4 register gather: a pick's keys (from LSA_SINK on, before the window) in pick order, cut at LSA_TOP_K
    const uint32_t pb = v == ~0ull ? UINT32_MAX : (uint32_t) v;
    const uint64_t mb = pb != UINT32_MAX ? phys_bucket(pb, bt) : 0;
    int4 mem4[4];
    uint32_t mine = 0;
    if (pb != UINT32_MAX) {
      const int4* mp = reinterpret_cast<const int4*>(members + mb * LSA_CAP);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        mem4[q] = mp[q];
        mine += (mem4[q].x >= LSA_SINK && (uint32_t) mem4[q].x < win0);
        mine += (mem4[q].y >= LSA_SINK && (uint32_t) mem4[q].y < win0);
        mine += (mem4[q].z >= LSA_SINK && (uint32_t) mem4[q].z < win0);
        mine += (mem4[q].w >= LSA_SINK && (uint32_t) mem4[q].w < win0);
      }
    }
    uint32_t total = 0;
    uint32_t at = block_scan(mine, lds, &total);
    if (pb != UINT32_MAX && at < LSA_TOP_K) {
      auto emit = [&](int32_t m) {
        if (at < LSA_TOP_K && m >= LSA_SINK && (uint32_t) m < win0) out[at++] = (uint32_t) m;
      };
#pragma unroll
      for (int q = 0; q < 4; q++) {
        emit(mem4[q].x);
        emit(mem4[q].y);
        emit(mem4[q].z);
        emit(mem4[q].w);
      }
    }
    nk = total < LSA_TOP_K ? total : LSA_TOP_K;
  }
  const uint32_t win = p + 1 - win0, sinks = LSA_SINK < win0 ? LSA_SINK : win0 < p + 1 ? win0 : p + 1;
  for (uint32_t i = tid; i < win; i += kThreads) out[nk + i] = win0 + i;
  for (uint32_t i = tid; i < sinks; i += kThreads) out[nk + win + i] = i;
  if (tid == 0) counts[t] = (int32_t) (nk + win + sinks);
}

}  // namespace

extern "C" uint64_t lsa_batch_scratch(uint32_t n_sub, uint32_t max_buckets) {
  return (uint64_t) n_sub * (max_buckets ? max_buckets : 1);
}

extern "C" bool lsa_read_batch_paged_gpu(const float* iq, uint32_t n, uint32_t p0, const float* cent,
                                         const int32_t* members, uint32_t blocks, const int32_t* block_table,
                                         float* scratch, uint32_t n_sub, uint32_t max_buckets, uint32_t* lists,
                                         int32_t* counts, void* stream) {
  const uint32_t max_m = n < n_sub ? n : n_sub;
  if (!iq || !n || !scratch || !n_sub || !lists || !counts || (blocks && (!cent || !members)) ||
      (uint64_t) blocks * LSA_BUCKETS > max_buckets || (uint64_t) p0 + n > UINT32_MAX ||
      (max_m + kBt - 1) / kBt > launches::kMaxGridY)
    return false;
  const hipStream_t st = (hipStream_t) stream;
  const uint32_t stride = max_buckets ? max_buckets : 1;
  for (uint32_t t0 = 0; t0 < n; t0 += n_sub) {
    const uint32_t m = n - t0 < n_sub ? n - t0 : n_sub, p = p0 + t0;
    uint32_t vis = (p + m - 1) / LSA_WINDOW;
    vis = (vis < blocks ? vis : blocks) * LSA_BUCKETS;
    if (vis) {
      batch_scores_kernel<<<dim3((vis + kBb - 1) / kBb, (m + kBt - 1) / kBt), 256, 0, st>>>(
          iq + (uint64_t) t0 * LSA_DIM, m, p, cent, block_table, blocks, stride, scratch);
      if (!launches::ok()) return false;
    }
    batch_select_kernel<<<m, kThreads, 0, st>>>(scratch, stride, m, p, blocks, members, block_table,
                                                lists + (uint64_t) t0 * LSA_READ_MAX, counts + t0);
    if (!launches::ok()) return false;
  }
  return true;
}

extern "C" bool lsa_read_batch_gpu(const float* iq, uint32_t n, uint32_t p0, const float* cent, const int32_t* members,
                                   uint32_t blocks, float* scratch, uint32_t n_sub, uint32_t max_buckets,
                                   uint32_t* lists, int32_t* counts, void* stream) {
  return lsa_read_batch_paged_gpu(iq, n, p0, cent, members, blocks, nullptr, scratch, n_sub, max_buckets, lists, counts,
                                  stream);
}
