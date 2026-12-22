// Inkling-2's drafter (DSpark, the RNN Markov head; src/ink2/hip_ink2_draft.c, tools/convert/ink2_mtp_oracle.py): its taps'
// mixtures, its context caches (f16), its attention over a context and a block, its Markov steps. F32 math.
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>

#include "block.h"
#include "launch.h"
#include "paged.h"
#include "port.h"
#include "quant.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/ink2_ops.h"
#include "osmos/ink2/mtp.h"
}

namespace {

using launches::grid;
using launches::grid_ok;
using launches::grid_y;
using launches::kMaxGridY;
using launches::kThreads;
using launches::ok;
using launches::st;

__global__ __launch_bounds__(kThreads) void mix_kernel(const float* __restrict__ taps, uint32_t n_taps,
                                                       const float* __restrict__ alpha, uint32_t n, uint32_t dim,
                                                       float* __restrict__ out) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  for (uint32_t t = blockIdx.y; t < n; t += gridDim.y) {
    float v = 0.0f;
    for (uint32_t k = 0; k < n_taps; k++) v += alpha[k] * taps[((uint64_t) t * n_taps + k) * dim + c];
    out[(uint64_t) t * dim + c] = v;
  }
}

struct MixPtrs {
  const float* taps[INK2_RUNS_MAX];
};
__global__ __launch_bounds__(kThreads) void mix_ptrs_kernel(MixPtrs p, uint32_t n_taps, const float* __restrict__ alpha,
                                                            uint32_t dim, float* __restrict__ out) {
  const uint32_t lane = blockIdx.y, c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const float* t = p.taps[lane];
  float v = 0.0f;
  for (uint32_t k = 0; k < n_taps; k++) v += alpha[k] * t[(uint64_t) k * dim + c];
  out[(uint64_t) lane * dim + c] = v;
}

__global__ __launch_bounds__(kThreads) void fill_mask_kernel(float* __restrict__ x, const float* __restrict__ mask,
                                                             uint32_t lanes, uint32_t block, uint32_t dim) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const float mv = mask[c];
  const uint32_t m = block - 1;
  const uint32_t rows = lanes * m;
  for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
    const uint32_t lane = row / m, r = row % m + 1;
    x[((uint64_t) lane * block + r) * dim + c] = mv;
  }
}

template <bool X16>
__global__ __launch_bounds__(kThreads) void pack_hf_kernel(const float* __restrict__ nrm,
                                                           const float* __restrict__ f_rnn, uint32_t lanes,
                                                           uint32_t block, uint32_t steps, uint32_t dim,
                                                           float* __restrict__ hf, float* __restrict__ head_in,
                                                           _Float16* __restrict__ x16, int32_t* overflow) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const uint32_t rows = lanes * steps;
  const uint32_t pad = X16 ? (rows + mm::kTile - 1u) / mm::kTile * mm::kTile : rows;
  for (uint32_t row = blockIdx.y; row < pad; row += gridDim.y) {
    if (row < rows) {
      const uint32_t lane = row / steps, r = row % steps;
      const float hv = nrm[((uint64_t) lane * block + r + 1) * dim + c];
      const uint64_t hfo = (uint64_t) row * 2 * dim;
      hf[hfo + c] = hv;
      hf[hfo + dim + c] = f_rnn[(uint64_t) lane * dim + c];
      if (head_in) head_in[(uint64_t) row * dim + c] = hv;
      if constexpr (X16) mm::x16_put(x16, row, c, dim, hv, overflow);
    } else if constexpr (X16) {
      mm::x16_put(x16, row, c, dim, 0.0f, overflow);
    }
  }
}

__global__ __launch_bounds__(kThreads) void kv_put_kernel(_Float16* __restrict__ ring, uint32_t ring_rows,
                                                          const float* __restrict__ x, uint32_t n, uint32_t row,
                                                          int32_t pos0) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= row) return;
  const uint32_t t0 = n > ring_rows ? n - ring_rows : 0u;
  for (uint32_t t = t0 + blockIdx.y; t < n; t += gridDim.y)
    ring[(uint64_t) (((uint32_t) pos0 + t) % ring_rows) * row + c] = (_Float16) x[(uint64_t) t * row + c];
}

__global__ __launch_bounds__(kThreads) void kv_put_paged_kernel(_Float16* __restrict__ pool,
                                                                const int32_t* __restrict__ block_table,
                                                                uint32_t page_shift, const float* __restrict__ x,
                                                                uint32_t n, uint32_t row, int32_t pos0) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= row) return;
  for (uint32_t t = blockIdx.y; t < n; t += gridDim.y) {
    const uint64_t prow = paged::phys_row((uint32_t) pos0 + t, block_table, page_shift);
    pool[prow * row + c] = (_Float16) x[(uint64_t) t * row + c];
  }
}

// Fused K per-head RMS norm + half-split RoPE + paged f16 KV pool write across up to INK2_RUNS_MAX sequences:
// exact ops_rms (block_sum<256> on 128 elements) + q4x_df_rope_from + ink2_mtp_kv_put_paged bits (0-ULP).
constexpr uint32_t kMtpHalf = INK2_MTP_HEAD / 2u;
constexpr uint32_t kPagedTokPerBlock = 8u;

__device__ inline float mtp_head_rms_inv(float x1, float x2, float eps, float* lds) {
  const uint32_t d = threadIdx.x;
  float ss = x1 * x1 + x2 * x2;
  if (d >= 32u) lds[d - 32u] = ss;
  __syncthreads();
  if (d < 32u) {
    ss += lds[d];
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    if (d == 0u) lds[0] = 1.0f / sqrtf(ss / (float) INK2_MTP_HEAD + eps);
  }
  __syncthreads();
  const float r = lds[0];
  __syncthreads();
  return r;
}

struct PagedRuns {
  Ink2MtpPagedRun r[INK2_RUNS_MAX];
};

__global__ __launch_bounds__(kMtpHalf) void k_rms_rope_paged_runs_kernel(PagedRuns pr, uint32_t page_shift,
                                                                         const float* __restrict__ k,
                                                                         const float* __restrict__ v, uint32_t hk,
                                                                         uint32_t kv_stride,
                                                                         const float* __restrict__ wk, float eps,
                                                                         float base, int32_t* __restrict__ overflow) {
  __shared__ float lds[32];
  const Ink2MtpPagedRun& rn = pr.r[blockIdx.y];
  const uint32_t d = threadIdx.x;
  const uint32_t t_base = blockIdx.x * kPagedTokPerBlock;
  if (t_base >= rn.n) return;
  const float inv = (float) (1.0 / pow((double) base, 2.0 * d / INK2_MTP_HEAD));
  const float wd0 = wk[d], wd1 = wk[d + kMtpHalf];
  _Float16* kp = (_Float16*) rn.kpool;
  _Float16* vp = (_Float16*) rn.vpool;
  const uint32_t t_end = t_base + kPagedTokPerBlock < rn.n ? t_base + kPagedTokPerBlock : rn.n;
  bool over = false;
  for (uint32_t t = t_base; t < t_end; t++) {
    const float a = (float) (rn.pos0 + (int32_t) t) * inv;
    const float c = cosf(a), s = sinf(a);
    const uint64_t src_row = ((uint64_t) rn.t0 + t) * kv_stride;
    const uint64_t dst_row = paged::phys_row((uint32_t) (rn.pos0 + (int32_t) t), rn.block_table, page_shift) * kv_stride;
    for (uint32_t h = 0; h < hk; h++) {
      const uint64_t h_off = (uint64_t) h * INK2_MTP_HEAD;
      const float* ks = k + src_row + h_off;
      const float x1 = ks[d], x2 = ks[d + kMtpHalf];
      const float r = mtp_head_rms_inv(x1, x2, eps, lds);
      const float nx1 = (x1 * r) * wd0, nx2 = (x2 * r) * wd1;
      float rk0 = nx1 * c - nx2 * s, rk1 = nx2 * c + nx1 * s;
      osmos_keep(rk0);
      osmos_keep(rk1);
      const float* vs = v + src_row + h_off;
      const float v0 = vs[d], v1 = vs[d + kMtpHalf];
      if (!(fabsf(rk0) <= mm::kF16Max) || !(fabsf(rk1) <= mm::kF16Max) || !(fabsf(v0) <= mm::kF16Max) ||
          !(fabsf(v1) <= mm::kF16Max))
        over = true;
      kp[dst_row + h_off + d] = (_Float16) rk0;
      kp[dst_row + h_off + d + kMtpHalf] = (_Float16) rk1;
      vp[dst_row + h_off + d] = (_Float16) v0;
      vp[dst_row + h_off + d + kMtpHalf] = (_Float16) v1;
    }
  }
  if (over) atomicOr(overflow, 1);
}

// the blocks' parts merged: the greatest (the lowest id among equals) and its probability, 1 / sum exp(x - max)
constexpr uint32_t kPickBlocks = 80;    // gfx1151's 40 CUs, two blocks each: every CU's bandwidth on the logits
constexpr uint32_t kMergeThreads = 128; // power of two >= kPickBlocks (exact block_argmax/block_sum tree as 256)
static_assert(kPickBlocks <= kMergeThreads && kMergeThreads <= kThreads, "a merge thread a block");

// an output row's block of 32 (row c, values r0 .. r0 + 31 of in's column c) as ggml's Q8_0 reference quantizes it:
// d = amax / 127 (f16), q = round(x / d) (half away from zero)
constexpr uint32_t kQ8 = 32, kQ8Bytes = 34;
__global__ __launch_bounds__(kThreads) void transpose_q8_0_kernel(const float* in, uint32_t rows, uint32_t cols,
                                                                  uint8_t* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x, blocks = rows / kQ8;
  if (i >= blocks * cols) return;
  const uint32_t c = (uint32_t) (i / blocks), r0 = (uint32_t) (i % blocks) * kQ8;
  uint8_t* b = out + i * kQ8Bytes;
  const _Float16 dh = (_Float16) q8_0_block<kQ8>(in + (uint64_t) r0 * cols + c, cols, b + 2);
  __builtin_memcpy(b, &dh, 2);
}

// [state | markov_w1[prev]]: the Markov step's own input (prev on the device: the last step's pick, or the anchor)
__global__ __launch_bounds__(kThreads) void markov_in_many_kernel(const float* state, const uint16_t* w1,
                                                                  const int32_t* prev, uint32_t prev_stride,
                                                                  uint32_t rank, float* vec) {
  const uint32_t lane = blockIdx.y;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= 2ull * rank) return;
  float* vo = vec + (uint64_t) lane * 2 * rank;
  if (i < rank) {
    vo[i] = state[(uint64_t) lane * rank + i];
  } else {
    const int32_t tok = prev[(uint64_t) lane * prev_stride];
    if (tok < 0) {
      vo[i] = 0.0f;
      return;
    }
    const uint32_t b = (uint32_t) w1[(uint64_t) (uint32_t) tok * rank + (i - rank)] << 16;
    float f;
    __builtin_memcpy(&f, &b, 4);
    vo[i] = f;
  }
}

// the GRU-like step: g, c, o from the step's two projections and the bias; state <- g state + (1 - g) tanh(c)
__global__ __launch_bounds__(kThreads) void markov_gru_many_kernel(const float* p, const float* inv,
                                                                   uint32_t inv_stride, const float* bias,
                                                                   uint32_t rank, float* state, float* latent) {
  const uint32_t lane = blockIdx.y;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= rank) return;
  const float* pl = p + (uint64_t) lane * 3 * rank;
  const float* il = inv + (uint64_t) lane * inv_stride;
  float* sl = state + (uint64_t) lane * rank;
  const float g = sigmoid(pl[i] + il[i] + bias[i]);
  const float c = pl[(uint64_t) rank + i] + il[(uint64_t) rank + i] + bias[(uint64_t) rank + i],
              o = pl[2ull * rank + i] + il[2ull * rank + i] + bias[2ull * rank + i];
  sl[i] = g * sl[i] + (1.0f - g) * tanhf(c);
  latent[(uint64_t) lane * rank + i] = tanhf(o);
}

// Fused Markov recurrent step: [state_in | w1[prev]] -> LDS, exact mv::rows_of<kF32> dot with w_sp[i, R+i, 2R+i],
// GRU update into state_out & latent. Double-buffered state_in != state_out avoids cross-block races. 0-ULP exact.
constexpr uint32_t kStepMaxRank = INK2_MTP_STEP_MAX_RANK;
constexpr uint32_t kStepWaves = kThreads / 32u;

__global__ __launch_bounds__(kThreads) void markov_step_many_kernel(const float* __restrict__ state_in,
                                                                    const uint16_t* __restrict__ w1,
                                                                    const int32_t* __restrict__ prev,
                                                                    uint32_t prev_stride,
                                                                    const float* __restrict__ w_sp,
                                                                    const float* __restrict__ inv, uint32_t inv_stride,
                                                                    const float* __restrict__ bias, uint32_t rank,
                                                                    float* __restrict__ state_out,
                                                                    float* __restrict__ latent) {
  __shared__ __attribute__((aligned(16))) float vec[2 * kStepMaxRank];
  const uint32_t lane = blockIdx.y, tid = threadIdx.x;
  const int32_t tok = prev[(uint64_t) lane * prev_stride];
  const float* si = state_in + (uint64_t) lane * rank;
  for (uint32_t j = tid; j < rank; j += kThreads) {
    vec[j] = si[j];
    float f = 0.0f;
    if (tok >= 0) {
      const uint32_t b = (uint32_t) w1[(uint64_t) (uint32_t) tok * rank + j] << 16;
      __builtin_memcpy(&f, &b, 4);
    }
    vec[rank + j] = f;
  }
  __syncthreads();
  const uint32_t wave = tid >> 5, ll = tid & 31u;
  const uint32_t i = blockIdx.x * kStepWaves + wave;
  if (i >= rank) return;
  const uint32_t cols = 2u * rank, chunks = cols / 8u;
  const float* w0 = w_sp + (uint64_t) i * cols;
  const float* w1r = w_sp + (uint64_t) (rank + i) * cols;
  const float* w2 = w_sp + (uint64_t) (2u * rank + i) * cols;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  for (uint32_t c = ll; c < chunks; c += 32u) {
    const uint32_t k = c * 8u;
    const float4 xa = *(const float4*) (vec + k), xb = *(const float4*) (vec + k + 4);
    const float4 a0 = *(const float4*) (w0 + k), b0 = *(const float4*) (w0 + k + 4);
    const float4 a1 = *(const float4*) (w1r + k), b1 = *(const float4*) (w1r + k + 4);
    const float4 a2 = *(const float4*) (w2 + k), b2 = *(const float4*) (w2 + k + 4);
    s0 = fmaf(a0.x, xa.x, s0), s0 = fmaf(a0.y, xa.y, s0), s0 = fmaf(a0.z, xa.z, s0), s0 = fmaf(a0.w, xa.w, s0);
    s0 = fmaf(b0.x, xb.x, s0), s0 = fmaf(b0.y, xb.y, s0), s0 = fmaf(b0.z, xb.z, s0), s0 = fmaf(b0.w, xb.w, s0);
    s1 = fmaf(a1.x, xa.x, s1), s1 = fmaf(a1.y, xa.y, s1), s1 = fmaf(a1.z, xa.z, s1), s1 = fmaf(a1.w, xa.w, s1);
    s1 = fmaf(b1.x, xb.x, s1), s1 = fmaf(b1.y, xb.y, s1), s1 = fmaf(b1.z, xb.z, s1), s1 = fmaf(b1.w, xb.w, s1);
    s2 = fmaf(a2.x, xa.x, s2), s2 = fmaf(a2.y, xa.y, s2), s2 = fmaf(a2.z, xa.z, s2), s2 = fmaf(a2.w, xa.w, s2);
    s2 = fmaf(b2.x, xb.x, s2), s2 = fmaf(b2.y, xb.y, s2), s2 = fmaf(b2.z, xb.z, s2), s2 = fmaf(b2.w, xb.w, s2);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s0 += __shfl_xor(s0, o, 32);
    s1 += __shfl_xor(s1, o, 32);
    s2 += __shfl_xor(s2, o, 32);
  }
  if (ll == 0u) {
    const float* il = inv + (uint64_t) lane * inv_stride;
    const float g = sigmoid(s0 + il[i] + bias[i]);
    const float c = s1 + il[(uint64_t) rank + i] + bias[(uint64_t) rank + i];
    const float o = s2 + il[2ull * rank + i] + bias[2ull * rank + i];
    state_out[(uint64_t) lane * rank + i] = g * vec[i] + (1.0f - g) * tanhf(c);
    latent[(uint64_t) lane * rank + i] = tanhf(o);
  }
}

// a block's slice of the step's logits (cap tanh((base + corr + fold_b) / cap)): its greatest (the lowest id among
// equals), and the sum of exp(x - that) - each thread's running (its max, its sum rescaled as the max grows), then the
// block's - into part[lane][block] = {max, id's bits, sum}
__global__ __launch_bounds__(kThreads) void pick_part_many_kernel(const float* base, uint32_t base_stride,
                                                                  const float* corr, uint32_t corr_stride,
                                                                  const float* fold_b, float cap, uint32_t n,
                                                                  float* part) {
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t lane = blockIdx.y;
  const float* bl = base + (uint64_t) lane * base_stride;
  const float* cl = corr + (uint64_t) lane * corr_stride;
  float* pl = part + (uint64_t) lane * 3 * gridDim.x;
  const uint32_t per = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = lo + per < n ? lo + per : n;
  float m = -INFINITY, sum = 0.0f;
  int id = INT_MAX;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kThreads) {
    const float x = cap * tanhf((bl[i] + cl[i] + fold_b[i]) / cap);
    if (x > m) {
      sum = m == -INFINITY ? 1.0f : sum * expf(m - x) + 1.0f;
      m = x, id = (int) i;
    } else {
      sum += expf(x - m);
    }
  }
  float bm = m;
  const int bid = block_argmax<kThreads>(&bm, id, lds, ldi);
  sum = block_sum<kThreads>(m == -INFINITY ? (isnan(sum) ? NAN : 0.0f) : sum * expf(m - bm), lds);
  if (!threadIdx.x) {
    pl[3 * blockIdx.x] = bm, pl[3 * blockIdx.x + 2] = sum;
    __builtin_memcpy(&pl[3 * blockIdx.x + 1], &bid, 4);
  }
}

// Fused Q8_0 fold matvec + pick_part_many across 1..8 lanes: reads fold_q8 and fold_b ONCE across all lanes with zero
// d->corr DRAM traffic, matching mv_run(QTYPE_Q8_0, fold, V, rank) + pick_part_many_kernel at strict 0-ULP.
// Each wave owns its 32 consecutive rows of each 256-row tile (tid = wave*32 + ll), eliminating corr_lds and ALL
// per-tile __syncthreads() barriers; rank == 256 keeps latent[0..L-1] in registers (L <= 4) and pipelines R=4 rows in
// flight per wave with loop-invariant Q8_0 byte offsets.
constexpr uint32_t kFoldMaxRank = INK2_MTP_FOLD_MAX_RANK;
constexpr uint32_t kFoldMaxLanes = 8;

template <uint32_t MaxL, bool ExactL, bool Fast256>
__global__ __launch_bounds__(kThreads) void fold_pick_part_kernel(const uint8_t* __restrict__ fold_q8,
                                                                  const float* __restrict__ latent, uint32_t rank,
                                                                  const float* __restrict__ base, uint32_t base_stride,
                                                                  const float* __restrict__ fold_b, float cap,
                                                                  uint32_t n, uint32_t lanes,
                                                                  float* __restrict__ part) {
  constexpr bool kRegLat = Fast256 && MaxL <= 4u;
  constexpr uint32_t kR = MaxL <= 4u ? 4u : 2u;
  constexpr uint32_t kLatDim = Fast256 ? 256u : kFoldMaxRank;
  __shared__ __attribute__((aligned(16))) float lat_lds[kRegLat ? 1u : MaxL][kRegLat ? 1u : kLatDim];
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, ll = tid & 31u;
  float4 rxa[kRegLat ? MaxL : 1u], rxb[kRegLat ? MaxL : 1u];
  if constexpr (kRegLat) {
#pragma unroll
    for (uint32_t l = 0; l < MaxL; l++) {
      const float4* xp = (const float4*) (latent + (uint64_t) l * 256u + ll * 8u);
      rxa[l] = xp[0], rxb[l] = xp[1];
    }
  } else {
    for (uint32_t i = tid; i < lanes * rank; i += kThreads) lat_lds[i / rank][i % rank] = latent[i];
    __syncthreads();
  }

  const uint32_t chunks = rank / quant::kChunk;
  const uint64_t row_bytes = (uint64_t) (rank / quant::Block<quant::kQ8_0>::values) * quant::Block<quant::kQ8_0>::bytes;
  const uint32_t d_off = (ll >> 2) * quant::Block<quant::kQ8_0>::bytes;
  const uint32_t q_off = d_off + 2u + (ll & 3u) * quant::kChunk;
  const uint32_t per = (n + gridDim.x - 1u) / gridDim.x;
  const uint32_t lo = blockIdx.x * per, hi = lo + per < n ? lo + per : n;
  float m[MaxL], sum[MaxL];
  int id[MaxL];
#pragma unroll
  for (uint32_t l = 0; l < MaxL; l++) m[l] = -INFINITY, sum[l] = 0.0f, id[l] = INT_MAX;

  for (uint32_t row_base = lo; row_base < hi; row_base += kThreads) {
    const uint32_t nr = hi - row_base < kThreads ? hi - row_base : kThreads;
    const uint32_t wbase = wave * 32u;
    if (wbase >= nr) continue;  // uniform across wave
    const uint32_t wn = nr - wbase < 32u ? nr - wbase : 32u;
    float my_corr[MaxL];
#pragma unroll
    for (uint32_t l = 0; l < MaxL; l++) my_corr[l] = 0.0f;

    uint32_t k = 0u;
    for (; k + kR <= wn; k += kR) {
      const uint8_t* p0 = fold_q8 + (uint64_t) (row_base + wbase + k) * row_bytes;
      float acc[kR][MaxL];
#pragma unroll
      for (uint32_t q = 0; q < kR; q++)
#pragma unroll
        for (uint32_t l = 0; l < MaxL; l++) acc[q][l] = 0.0f;

      if constexpr (Fast256) {
        uint16_t draw[kR];
        uint64_t qraw[kR];
#pragma unroll
        for (uint32_t q = 0; q < kR; q++) {
          const uint8_t* pq = p0 + (uint64_t) q * row_bytes;
          draw[q] = *(const uint16_t*) (pq + d_off);
          __builtin_memcpy(&qraw[q], pq + q_off, sizeof(uint64_t));
        }
        if constexpr (kRegLat) {
#pragma unroll
          for (uint32_t q = 0; q < kR; q++) {
            const float d = quant::f16(draw[q]);
            const int8_t* qs = (const int8_t*) &qraw[q];
            float vv[quant::kChunk];
#pragma unroll
            for (int j = 0; j < quant::kChunk; j++) vv[j] = quant::mul((float) qs[j], d);
#pragma unroll
            for (uint32_t l = 0; l < MaxL; l++) {
              const float4 a = rxa[l], b = rxb[l];
              float s = acc[q][l];
              s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
              s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
              acc[q][l] = s;
            }
          }
        } else {
          float vv[kR][quant::kChunk];
#pragma unroll
          for (uint32_t q = 0; q < kR; q++) {
            const float d = quant::f16(draw[q]);
            const int8_t* qs = (const int8_t*) &qraw[q];
#pragma unroll
            for (int j = 0; j < quant::kChunk; j++) vv[q][j] = quant::mul((float) qs[j], d);
          }
#pragma unroll
          for (uint32_t l = 0; l < MaxL; l++) {
            if (ExactL || l < lanes) {
              const float4* xp = (const float4*) (lat_lds[l] + ll * 8u);
              const float4 a = xp[0], b = xp[1];
#pragma unroll
              for (uint32_t q = 0; q < kR; q++) {
                float s = acc[q][l];
                s = fmaf(vv[q][0], a.x, s), s = fmaf(vv[q][1], a.y, s), s = fmaf(vv[q][2], a.z, s),
                s = fmaf(vv[q][3], a.w, s);
                s = fmaf(vv[q][4], b.x, s), s = fmaf(vv[q][5], b.y, s), s = fmaf(vv[q][6], b.z, s),
                s = fmaf(vv[q][7], b.w, s);
                acc[q][l] = s;
              }
            }
          }
        }
      } else {
        for (uint32_t c = ll; c < chunks; c += 32u) {
          const uint32_t xoff = c * quant::kChunk;
#pragma unroll
          for (uint32_t q = 0; q < kR; q++) {
            int kk;
            const uint8_t* b = quant::chunk_at<quant::kQ8_0>(p0 + (uint64_t) q * row_bytes, row_base + wbase + k + q,
                                                             c, &kk);
            float vv[quant::kChunk];
            quant::decode<quant::kQ8_0>(b, kk, vv);
#pragma unroll
            for (uint32_t l = 0; l < MaxL; l++) {
              if (ExactL || l < lanes) {
                const float* xp = lat_lds[l] + xoff;
                float s = acc[q][l];
                s = fmaf(vv[0], xp[0], s), s = fmaf(vv[1], xp[1], s), s = fmaf(vv[2], xp[2], s), s = fmaf(vv[3], xp[3], s);
                s = fmaf(vv[4], xp[4], s), s = fmaf(vv[5], xp[5], s), s = fmaf(vv[6], xp[6], s), s = fmaf(vv[7], xp[7], s);
                acc[q][l] = s;
              }
            }
          }
        }
      }
#pragma unroll
      for (uint32_t q = 0; q < kR; q++) {
#pragma unroll
        for (uint32_t l = 0; l < MaxL; l++) {
          if (ExactL || l < lanes) {
            float a = acc[q][l];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
            if (ll == k + q) my_corr[l] = a;
          }
        }
      }
    }
    for (; k < wn; k++) {
      const uint8_t* pq = fold_q8 + (uint64_t) (row_base + wbase + k) * row_bytes;
      float acc[MaxL];
#pragma unroll
      for (uint32_t l = 0; l < MaxL; l++) acc[l] = 0.0f;
      if constexpr (Fast256) {
        const float d = quant::f16(*(const uint16_t*) (pq + d_off));
        uint64_t qraw;
        __builtin_memcpy(&qraw, pq + q_off, sizeof(uint64_t));
        const int8_t* qs = (const int8_t*) &qraw;
        float vv[quant::kChunk];
#pragma unroll
        for (int j = 0; j < quant::kChunk; j++) vv[j] = quant::mul((float) qs[j], d);
#pragma unroll
        for (uint32_t l = 0; l < MaxL; l++) {
          if (ExactL || l < lanes) {
            float4 a, b;
            if constexpr (kRegLat) {
              a = rxa[l], b = rxb[l];
            } else {
              const float4* xp = (const float4*) (lat_lds[l] + ll * 8u);
              a = xp[0], b = xp[1];
            }
            float s = 0.0f;
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[l] = s;
          }
        }
      } else {
        for (uint32_t c = ll; c < chunks; c += 32u) {
          int kk;
          const uint8_t* b = quant::chunk_at<quant::kQ8_0>(pq, row_base + wbase + k, c, &kk);
          float vv[quant::kChunk];
          quant::decode<quant::kQ8_0>(b, kk, vv);
          const uint32_t xoff = c * quant::kChunk;
#pragma unroll
          for (uint32_t l = 0; l < MaxL; l++) {
            if (ExactL || l < lanes) {
              const float* xp = lat_lds[l] + xoff;
              float s = acc[l];
              s = fmaf(vv[0], xp[0], s), s = fmaf(vv[1], xp[1], s), s = fmaf(vv[2], xp[2], s), s = fmaf(vv[3], xp[3], s);
              s = fmaf(vv[4], xp[4], s), s = fmaf(vv[5], xp[5], s), s = fmaf(vv[6], xp[6], s), s = fmaf(vv[7], xp[7], s);
              acc[l] = s;
            }
          }
        }
      }
#pragma unroll
      for (uint32_t l = 0; l < MaxL; l++) {
        if (ExactL || l < lanes) {
          float a = acc[l];
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
          if (ll == k) my_corr[l] = a;
        }
      }
    }
    if (ll < wn) {
      const uint32_t i = row_base + tid;
      const float fb = fold_b[i];
#pragma unroll
      for (uint32_t l = 0; l < MaxL; l++) {
        if (ExactL || l < lanes) {
          const float x = cap * tanhf((base[(uint64_t) l * base_stride + i] + my_corr[l] + fb) / cap);
          if (x > m[l]) {
            sum[l] = m[l] == -INFINITY ? 1.0f : sum[l] * expf(m[l] - x) + 1.0f;
            m[l] = x, id[l] = (int) i;
          } else {
            sum[l] += expf(x - m[l]);
          }
        }
      }
    }
  }
#pragma unroll
  for (uint32_t l = 0; l < MaxL; l++) {
    if (!ExactL && l >= lanes) break;
    float bm = m[l];
    const int bid = block_argmax<kThreads>(&bm, id[l], lds, ldi);
    const float bs = block_sum<kThreads>(m[l] == -INFINITY ? (isnan(sum[l]) ? NAN : 0.0f) : sum[l] * expf(m[l] - bm), lds);
    if (!tid) {
      float* pl = part + (uint64_t) l * 3 * gridDim.x;
      pl[3 * blockIdx.x] = bm, pl[3 * blockIdx.x + 2] = bs;
      __builtin_memcpy(&pl[3 * blockIdx.x + 1], &bid, 4);
    }
  }
}

__global__ __launch_bounds__(kMergeThreads) void pick_merge_many_kernel(const float* part, uint32_t blocks, int32_t* id,
                                                                        uint32_t id_stride, float* p,
                                                                        uint32_t p_stride) {
  __shared__ float lds[kMergeThreads];
  __shared__ int ldi[kMergeThreads];
  const uint32_t lane = blockIdx.x, b = threadIdx.x;
  const float* pl = part + (uint64_t) lane * 3 * blocks;
  float m = b < blocks ? pl[3 * b] : -INFINITY, s = b < blocks ? pl[3 * b + 2] : 0.0f;
  int i = INT_MAX;
  if (b < blocks) __builtin_memcpy(&i, &pl[3 * b + 1], 4);
  float bm = m;
  const int best = block_argmax<kMergeThreads>(&bm, i, lds, ldi);
  const float sum = block_sum<kMergeThreads>(m == -INFINITY ? (isnan(s) ? NAN : 0.0f) : s * expf(m - bm), lds);
  if (!threadIdx.x) {
    const bool valid = best != INT_MAX && isfinite(bm) && sum > 0.0f && isfinite(sum);
    id[(uint64_t) lane * id_stride] = valid ? best : -1;
    p[(uint64_t) lane * p_stride] = valid ? 1.0f / sum : 0.0f;
  }
}

}  // namespace

extern "C" bool ink2_mtp_mix(const float* taps, uint32_t n_taps, const float* alpha, uint32_t n, uint32_t dim, float* out,
                             void* stream) {
  if (!taps || !alpha || !out || !n || !dim || !n_taps || !grid_ok(dim)) return false;
  mix_kernel<<<dim3(grid(dim), grid_y(n)), kThreads, 0, st(stream)>>>(taps, n_taps, alpha, n, dim, out);
  return ok();
}

extern "C" bool ink2_mtp_mix_ptrs(const float* const* taps, uint32_t lanes, uint32_t n_taps, const float* alpha,
                                  uint32_t dim, float* out, void* stream) {
  if (!taps || !lanes || !n_taps || !alpha || !dim || !out || !grid_ok(dim)) return false;
  for (uint32_t i = 0; i < lanes; i++)
    if (!taps[i]) return false;
  if (lanes == 1) return ink2_mtp_mix(taps[0], n_taps, alpha, 1, dim, out, stream);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < lanes; a += INK2_RUNS_MAX) {
    const uint32_t c = lanes - a < INK2_RUNS_MAX ? lanes - a : INK2_RUNS_MAX;
    MixPtrs p{};
    for (uint32_t i = 0; i < c; i++) p.taps[i] = taps[a + i];
    mix_ptrs_kernel<<<dim3(grid(dim), c), kThreads, 0, ss>>>(p, n_taps, alpha, dim, out + (uint64_t) a * dim);
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool ink2_mtp_fill_mask(float* x, const float* mask, uint32_t lanes, uint32_t block, uint32_t dim,
                                   void* stream) {
  if (!x || !mask || !lanes || block < 2 || !dim || !grid_ok(dim)) return false;
  const uint64_t rows = (uint64_t) lanes * (block - 1);
  if (rows > 0xffffffffull) return false;
  fill_mask_kernel<<<dim3(grid(dim), grid_y((uint32_t) rows)), kThreads, 0, st(stream)>>>(x, mask, lanes, block, dim);
  return ok();
}

extern "C" bool ink2_mtp_pack_hf(const float* nrm, const float* f_rnn, uint32_t lanes, uint32_t block, uint32_t steps,
                                 uint32_t dim, float* hf, float* head_in, void* stream) {
  if (!nrm || !f_rnn || !lanes || !steps || steps >= block || !dim || !hf || !grid_ok(dim)) return false;
  const uint64_t rows = (uint64_t) lanes * steps;
  if (rows > 0xffffffffull) return false;
  pack_hf_kernel<false><<<dim3(grid(dim), grid_y((uint32_t) rows)), kThreads, 0, st(stream)>>>(
      nrm, f_rnn, lanes, block, steps, dim, hf, head_in, nullptr, nullptr);
  return ok();
}

extern "C" bool ink2_mtp_pack_hf_x16(const float* nrm, const float* f_rnn, uint32_t lanes, uint32_t block,
                                     uint32_t steps, uint32_t dim, float* hf, float* head_in, void* x16,
                                     int32_t* overflow, void* stream) {
  if (!nrm || !f_rnn || !lanes || !steps || steps >= block || !dim || dim % mm::kTile || !hf || !x16 || !overflow ||
      !grid_ok(dim))
    return false;
  const uint64_t rows = (uint64_t) lanes * steps;
  const uint64_t pad = (rows + mm::kTile - 1u) / mm::kTile * mm::kTile;
  if (pad > 0xffffffffull) return false;
  pack_hf_kernel<true><<<dim3(grid(dim), grid_y((uint32_t) pad)), kThreads, 0, st(stream)>>>(
      nrm, f_rnn, lanes, block, steps, dim, hf, head_in, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool ink2_mtp_kv_put(uint16_t* ring, uint32_t ring_rows, const float* x, uint32_t n, uint32_t row, int32_t pos0,
                                void* stream) {
  if (!ring || !x || !n || !row || !ring_rows || pos0 < 0 || (uint64_t) pos0 + n > (uint64_t) INT_MAX || !grid_ok(row))
    return false;
  const uint32_t live = n > ring_rows ? ring_rows : n;
  kv_put_kernel<<<dim3(grid(row), grid_y(live)), kThreads, 0, st(stream)>>>((_Float16*) ring, ring_rows, x, n, row, pos0);
  return ok();
}

extern "C" bool ink2_mtp_kv_put_paged(uint16_t* pool, const int32_t* block_table, uint32_t page_size, const float* x,
                                      uint32_t n, uint32_t row, int32_t pos0, void* stream) {
  if (!pool || !block_table || !x || !n || !row || !paged::is_pow2(page_size) || pos0 < 0 ||
      (uint64_t) pos0 + n > (uint64_t) INT_MAX || !grid_ok(row))
    return false;
  const uint32_t psh = paged::ctz_u32(page_size);
  kv_put_paged_kernel<<<dim3(grid(row), grid_y(n)), kThreads, 0, st(stream)>>>(
      (_Float16*) pool, block_table, psh, x, n, row, pos0);
  return ok();
}

extern "C" bool ink2_mtp_k_rms_rope_paged_runs(const Ink2MtpPagedRun* runs, uint32_t n_runs, uint32_t page_size,
                                               const float* k, const float* v, uint32_t kv_heads, uint32_t kv_stride,
                                               const float* wk, float eps, float rope_base, int32_t* overflow,
                                               void* stream) {
  if (!runs || !n_runs || !paged::is_pow2(page_size) || !k || !v || !kv_heads || kv_stride < kv_heads * INK2_MTP_HEAD ||
      !wk || !overflow || !std::isfinite(eps) || !(eps >= 0.0f) || !std::isfinite(rope_base) || !(rope_base > 0.0f))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].kpool || !runs[i].vpool || !runs[i].block_table || !runs[i].n || runs[i].pos0 < 0 ||
        (uint64_t) runs[i].pos0 + runs[i].n > (uint64_t) INT_MAX)
      return false;
  const uint32_t psh = paged::ctz_u32(page_size);
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += INK2_RUNS_MAX) {
    const uint32_t m = n_runs - a < INK2_RUNS_MAX ? n_runs - a : INK2_RUNS_MAX;
    PagedRuns pr{};
    uint32_t max_n = 0;
    for (uint32_t i = 0; i < m; i++) {
      pr.r[i] = runs[a + i];
      if (pr.r[i].n > max_n) max_n = pr.r[i].n;
    }
    const uint32_t gx = (max_n + kPagedTokPerBlock - 1u) / kPagedTokPerBlock;
    k_rms_rope_paged_runs_kernel<<<dim3(gx, m), kMtpHalf, 0, ss>>>(pr, psh, k, v, kv_heads, kv_stride, wk, eps,
                                                                   rope_base, overflow);
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool ink2_mtp_markov_in_many(const float* state, const uint16_t* w1, const int32_t* prev,
                                        uint32_t prev_stride, uint32_t lanes, uint32_t rank, float* vec, void* stream) {
  if (!state || !w1 || !prev || !lanes || lanes > kMaxGridY || !rank || !vec || !grid_ok(2ull * rank)) return false;
  markov_in_many_kernel<<<dim3(grid(2ull * rank), lanes), kThreads, 0, st(stream)>>>(state, w1, prev, prev_stride, rank,
                                                                                     vec);
  return ok();
}

extern "C" bool ink2_mtp_markov_in(const float* state, const uint16_t* w1, const int32_t* prev, uint32_t rank, float* vec,
                                   void* stream) {
  return ink2_mtp_markov_in_many(state, w1, prev, 0, 1, rank, vec, stream);
}

extern "C" bool ink2_mtp_markov_gru_many(const float* p, const float* inv, uint32_t inv_stride, const float* bias,
                                         uint32_t lanes, uint32_t rank, float* state, float* latent, void* stream) {
  if (!p || !inv || !bias || !lanes || lanes > kMaxGridY || !rank || !state || !latent || inv_stride < 3ull * rank ||
      !grid_ok(rank))
    return false;
  markov_gru_many_kernel<<<dim3(grid(rank), lanes), kThreads, 0, st(stream)>>>(p, inv, inv_stride, bias, rank, state,
                                                                               latent);
  return ok();
}

extern "C" bool ink2_mtp_markov_gru(const float* p, const float* inv, const float* bias, uint32_t rank, float* state,
                                    float* latent, void* stream) {
  return ink2_mtp_markov_gru_many(p, inv, 3 * rank, bias, 1, rank, state, latent, stream);
}

extern "C" bool ink2_mtp_markov_step_many(const float* state_in, const uint16_t* w1, const int32_t* prev,
                                          uint32_t prev_stride, const float* w_sp, const float* inv,
                                          uint32_t inv_stride, const float* bias, uint32_t lanes, uint32_t rank,
                                          float* state_out, float* latent, void* stream) {
  if (!state_in || !w1 || !prev || !w_sp || !launches::a16(w_sp) || !inv || !bias || !state_out || !latent ||
      state_in == state_out || !lanes || lanes > kMaxGridY || !rank || rank > kStepMaxRank || (2u * rank) % 8u != 0u ||
      inv_stride < 3ull * rank)
    return false;
  const uint32_t gx = (rank + kStepWaves - 1u) / kStepWaves;
  markov_step_many_kernel<<<dim3(gx, lanes), kThreads, 0, st(stream)>>>(state_in, w1, prev, prev_stride, w_sp, inv,
                                                                        inv_stride, bias, rank, state_out, latent);
  return ok();
}

extern "C" uint64_t ink2_mtp_pick_scratch(void) { return 3ull * kPickBlocks * sizeof(float); }

extern "C" bool ink2_mtp_markov_pick_many(const float* base, uint32_t base_stride, const float* corr,
                                          uint32_t corr_stride, const float* fold_b, float cap, uint32_t n,
                                          uint32_t lanes, float* scratch, int32_t* id, uint32_t id_stride, float* p,
                                          uint32_t p_stride, void* stream) {
  if (!base || !corr || !fold_b || !scratch || !id || !p || !n || n > (uint32_t) INT_MAX || !std::isfinite(cap) ||
      !(cap > 0) || !lanes || lanes > kMaxGridY || base_stride < n || corr_stride < n ||
      (lanes > 1 && (!id_stride || !p_stride)))
    return false;
  pick_part_many_kernel<<<dim3(kPickBlocks, lanes), kThreads, 0, st(stream)>>>(base, base_stride, corr, corr_stride,
                                                                               fold_b, cap, n, scratch);
  if (!ok()) return false;
  pick_merge_many_kernel<<<lanes, kMergeThreads, 0, st(stream)>>>(scratch, kPickBlocks, id, id_stride, p, p_stride);
  return ok();
}

extern "C" bool ink2_mtp_markov_pick(const float* base, const float* corr, const float* fold_b, float cap, uint32_t n,
                                     float* scratch, int32_t* id, float* p, void* stream) {
  return ink2_mtp_markov_pick_many(base, n, corr, n, fold_b, cap, n, 1, scratch, id, 0, p, 0, stream);
}

extern "C" bool ink2_mtp_fold_pick_many(const void* fold_q8, const float* latent, uint32_t rank, const float* base,
                                        uint32_t base_stride, const float* fold_b, float cap, uint32_t n,
                                        uint32_t lanes, float* scratch, int32_t* id, uint32_t id_stride, float* p,
                                        uint32_t p_stride, void* stream) {
  if (!fold_q8 || !latent || !rank || rank % 32u != 0u || rank > kFoldMaxRank || !base || !fold_b || !scratch || !id ||
      !p || !n || n > (uint32_t) INT_MAX || !std::isfinite(cap) || !(cap > 0) || !lanes || lanes > kFoldMaxLanes ||
      base_stride < n || (lanes > 1 && (!id_stride || !p_stride)))
    return false;
  const hipStream_t ss = st(stream);
  const bool fast256 = rank == 256u && ((uintptr_t) latent % 16u == 0u);
  if (fast256) {
    switch (lanes) {
      case 1u:
        fold_pick_part_kernel<1u, true, true><<<kPickBlocks, kThreads, 0, ss>>>(
            (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
        break;
      case 2u:
        fold_pick_part_kernel<2u, true, true><<<kPickBlocks, kThreads, 0, ss>>>(
            (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
        break;
      case 3u:
        fold_pick_part_kernel<3u, true, true><<<kPickBlocks, kThreads, 0, ss>>>(
            (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
        break;
      case 4u:
        fold_pick_part_kernel<4u, true, true><<<kPickBlocks, kThreads, 0, ss>>>(
            (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
        break;
      case 8u:
        fold_pick_part_kernel<kFoldMaxLanes, true, true><<<kPickBlocks, kThreads, 0, ss>>>(
            (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
        break;
      default:
        fold_pick_part_kernel<kFoldMaxLanes, false, true><<<kPickBlocks, kThreads, 0, ss>>>(
            (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
        break;
    }
  } else if (lanes == 1u) {
    fold_pick_part_kernel<1u, true, false><<<kPickBlocks, kThreads, 0, ss>>>(
        (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
  } else if (lanes <= 4u) {
    fold_pick_part_kernel<4u, false, false><<<kPickBlocks, kThreads, 0, ss>>>(
        (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
  } else {
    fold_pick_part_kernel<kFoldMaxLanes, false, false><<<kPickBlocks, kThreads, 0, ss>>>(
        (const uint8_t*) fold_q8, latent, rank, base, base_stride, fold_b, cap, n, lanes, scratch);
  }
  if (!ok()) return false;
  pick_merge_many_kernel<<<lanes, kMergeThreads, 0, ss>>>(scratch, kPickBlocks, id, id_stride, p, p_stride);
  return ok();
}

extern "C" bool ink2_transpose_q8_0(const float* in, uint32_t rows, uint32_t cols, void* out, void* stream) {
  if (!in || !out || !rows || rows % kQ8 || !cols) return false;
  const uint64_t blocks = (uint64_t) (rows / kQ8) * cols;
  if (!grid_ok(blocks)) return false;
  transpose_q8_0_kernel<<<grid(blocks), kThreads, 0, st(stream)>>>(in, rows, cols, (uint8_t*) out);
  return ok();
}
