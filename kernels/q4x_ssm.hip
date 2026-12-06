// Qwen3.8-Flash-Next's Gated DeltaNet (include/osmos/gpu/q4x_ops.h): its conv, gates, delta rule and gated norm, F32
#include "block.h"
#include "launch.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr int kHead = Q4X_SSM_STATE;      // a head's dim: the delta rule's block, a column of its state a thread
constexpr uint32_t kMaxTaps = Q4X_CONV_TAPS_MAX; /* a conv's taps, and its dilation, at most */
constexpr uint32_t kMaxHist = (kMaxTaps - 1) * kMaxTaps; /* a conv state's rows at most */



// x' = hist (h = (taps - 1) dil rows) then x: token t's taps x'[t + k dil], the oldest first
__device__ inline void conv_elem(uint64_t i, const float* x, uint32_t ch, uint32_t taps, uint32_t dil, const float* w,
                                 const float* hist, float* y) {
  const uint32_t c = (uint32_t) (i % ch), t = (uint32_t) (i / ch), h = (taps - 1) * dil;
  float sum = 0;
  for (uint32_t k = 0; k < taps; k++) {
    const uint32_t at = t + k * dil;  // in x'
    const float v = at < h ? hist[(uint64_t) at * ch + c] : x[(uint64_t) (at - h) * ch + c];
    sum += v * w[(uint64_t) c * taps + k];
  }
  y[i] = silu(sum);
}

__global__ void conv_kernel(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t dil, const float* w,
                            const float* hist, float* y) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * ch) return;
  conv_elem(i, x, ch, taps, dil, w, hist, y);
}

// conv_kernel's for TAPS taps, dilation 1 (DeltaNet's): a thread a channel over kConvRun consecutive tokens, x' read
// once into a window of registers (not taps loads a token) and the channel's weights once - each token's sum the
// same products in the same order, so conv_kernel's bits
constexpr uint32_t kConvRun = 8;
template <int TAPS>
__device__ inline void conv_run_body(uint32_t c, uint32_t t0, const float* x, uint32_t n_tok, uint32_t ch,
                                     const float* w, const float* hist, float* y) {
  constexpr uint32_t h = TAPS - 1;
  float wk[TAPS], win[kConvRun + h];
#pragma unroll
  for (int k = 0; k < TAPS; k++) wk[k] = w[(uint64_t) c * TAPS + k];
#pragma unroll
  for (uint32_t i = 0; i < kConvRun + h; i++) {  // x' rows t0 .. t0 + run + h - 1
    const uint32_t at = t0 + i;
    win[i] = at < h ? hist[(uint64_t) at * ch + c] : at - h < n_tok ? x[(uint64_t) (at - h) * ch + c] : 0.0f;
  }
#pragma unroll
  for (uint32_t r = 0; r < kConvRun; r++) {
    if (t0 + r >= n_tok) break;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < TAPS; k++) sum += win[r + k] * wk[k];
    y[(uint64_t) (t0 + r) * ch + c] = silu(sum);
  }
}

template <int TAPS>
__global__ void conv_run_kernel(const float* x, uint32_t n_tok, uint32_t ch, const float* w, const float* hist,
                                float* y) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x, t0 = blockIdx.y * kConvRun;
  if (c >= ch) return;
  conv_run_body<TAPS>(c, t0, x, n_tok, ch, w, hist, y);
}

// after each of the step's last `keep` tokens, the last h of x' up to it into its ring slot, a channel a thread: the
// slot read (cur) first, whole, into registers - a later token's slot may be it. Specialized for H = 3 (DeltaNet's
// taps == 4, dilation == 1) so old[3] stays in 3 VGPRs instead of spilling old[kMaxHist] (240 B) to scratch
template <uint32_t H>
__device__ inline void conv_hist_fixed_body(uint32_t c, const float* x, uint32_t n_tok, uint32_t ch, float* ring,
                                            uint32_t slots, uint32_t cur, uint32_t keep) {
  const uint64_t slot = (uint64_t) H * ch;
  float old[H];
#pragma unroll
  for (uint32_t k = 0; k < H; k++) old[k] = ring[cur * slot + (uint64_t) k * ch + c];
  for (uint32_t t = n_tok - keep; t < n_tok; t++) {
    float* dst = ring + (uint64_t) ((cur + 1 + t) % slots) * slot + c;
#pragma unroll
    for (uint32_t k = 0; k < H; k++) {
      const uint32_t at = t + 1 + k;
      float v;
      if (at >= H) {
        v = x[(uint64_t) (at - H) * ch + c];
      } else {
        v = old[0];
#pragma unroll
        for (uint32_t m = 1; m < H; m++)
          if (at == m) v = old[m];
      }
      dst[(uint64_t) k * ch] = v;
    }
  }
}

__device__ inline void conv_hist_body(uint32_t c, const float* x, uint32_t n_tok, uint32_t ch, uint32_t h, float* ring,
                                      uint32_t slots, uint32_t cur, uint32_t keep) {
  const uint64_t slot = (uint64_t) h * ch;
  float old[kMaxHist];
  for (uint32_t k = 0; k < h; k++) old[k] = ring[cur * slot + (uint64_t) k * ch + c];
  for (uint32_t t = n_tok - keep; t < n_tok; t++)
    for (uint32_t k = 0; k < h; k++) {
      const uint32_t at = t + 1 + k;  // in x', the token's last h
      ring[(cur + 1 + t) % slots * slot + (uint64_t) k * ch + c] = at < h ? old[at] : x[(uint64_t) (at - h) * ch + c];
    }
}

template <uint32_t H>
__global__ void conv_hist_fixed_kernel(const float* x, uint32_t n_tok, uint32_t ch, float* ring, uint32_t slots,
                                       uint32_t cur, uint32_t keep) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  conv_hist_fixed_body<H>(c, x, n_tok, ch, ring, slots, cur, keep);
}

__global__ void conv_hist_kernel(const float* x, uint32_t n_tok, uint32_t ch, uint32_t h, float* ring, uint32_t slots,
                                 uint32_t cur, uint32_t keep) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  conv_hist_body(c, x, n_tok, ch, h, ring, slots, cur, keep);
}

template <uint32_t N>
struct ConvBatch {
  Q4xConvRun r[N];
};

// fused single-token conv + ring shift for TAPS taps, dilation 1 (DeltaNet plain decode): reads the slot's h values
// once into registers before writing the shifted slot (safe even at slots == 1), one launch for all runs
template <int TAPS, uint32_t N>
__global__ void conv1_runs_kernel(ConvBatch<N> b, uint32_t ch, const float* w, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Q4xConvRun& run = b.r[blockIdx.y];
  constexpr uint32_t h = TAPS - 1;
  const uint64_t slot = (uint64_t) h * ch;
  const float* old_slot = run.ring + (uint64_t) run.cur * slot;
  float win[TAPS];
#pragma unroll
  for (uint32_t k = 0; k < h; k++) win[k] = old_slot[(uint64_t) k * ch + c];
  win[h] = run.x[c];
  float sum = 0;
#pragma unroll
  for (int k = 0; k < TAPS; k++) sum += win[k] * w[(uint64_t) c * TAPS + k];
  run.y[c] = silu(sum);
  float* dst = run.ring + (uint64_t) ((run.cur + 1) % slots) * slot;
#pragma unroll
  for (uint32_t k = 0; k < h; k++) dst[(uint64_t) k * ch + c] = win[k + 1];
}

template <int TAPS, uint32_t N>
__global__ void conv_run_runs_kernel(ConvBatch<N> b, uint32_t ch, const float* w) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x, t0 = blockIdx.y * kConvRun;
  const Q4xConvRun& run = b.r[blockIdx.z];
  if (c >= ch || t0 >= run.n_tok) return;
  constexpr uint32_t h = TAPS - 1;
  conv_run_body<TAPS>(c, t0, run.x, run.n_tok, ch, w, run.ring + (uint64_t) run.cur * h * ch, run.y);
}

template <uint32_t N>
__global__ void conv_runs_kernel(ConvBatch<N> b, uint32_t ch, uint32_t taps, uint32_t dil, const float* w) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const Q4xConvRun& run = b.r[blockIdx.y];
  if (i >= (uint64_t) run.n_tok * ch) return;
  const uint32_t h = (taps - 1) * dil;
  conv_elem(i, run.x, ch, taps, dil, w, run.ring + (uint64_t) run.cur * h * ch, run.y);
}

template <uint32_t H, uint32_t N>
__global__ void conv_hist_fixed_runs_kernel(ConvBatch<N> b, uint32_t ch, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Q4xConvRun& run = b.r[blockIdx.y];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  conv_hist_fixed_body<H>(c, run.x, run.n_tok, ch, run.ring, slots, run.cur, keep);
}

template <uint32_t N>
__global__ void conv_hist_runs_kernel(ConvBatch<N> b, uint32_t ch, uint32_t h, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Q4xConvRun& run = b.r[blockIdx.y];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  conv_hist_body(c, run.x, run.n_tok, ch, h, run.ring, slots, run.cur, keep);
}

__global__ void gates_kernel(const float* alpha, const float* beta, const float* dt, const float* a, uint32_t n_tok,
                             uint32_t heads, float* g, float* b) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * heads) return;
  const uint32_t h = (uint32_t) (i % heads);
  const float z = alpha[i] + dt[h];
  g[i] = softplus(z) * a[h];
  b[i] = sigmoid(beta[i]);
}

// a block a (q or k head, token): its l2 norm (block_sum's tree), then x r / sqrt(dim) into qk - the expressions the
// delta rule used inline, in their order: the same bits, out of its serial loop
__device__ inline void qk_norm_body(const float* qkv, uint32_t k_heads, uint32_t v_heads, float eps, uint32_t t,
                                    float* qk) {
  __shared__ float lds[kHead];
  const uint32_t hh = blockIdx.x, j = threadIdx.x;  // hh: q heads 0 .. k_heads - 1, then k heads
  const uint64_t ch = 2ull * k_heads * kHead + (uint64_t) v_heads * kHead;
  const float x = qkv[t * ch + (uint64_t) hh * kHead + j];
  const float r = 1.0f / sqrtf(block_sum<kHead>(x * x, lds) / (float) kHead + eps / (float) kHead);
  qk[((uint64_t) t * 2 * k_heads + hh) * kHead + j] = x * r * (1.0f / sqrtf((float) kHead));
}

__global__ __launch_bounds__(kHead) void qk_norm_kernel(const float* qkv, uint32_t n_tok, uint32_t k_heads,
                                                        uint32_t v_heads, float eps, float* qk) {
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) qk_norm_body(qkv, k_heads, v_heads, eps, t, qk);
}

template <uint32_t N>
struct DeltaBatch {
  Q4xDeltaRun r[N];
};

template <uint32_t N>
struct SsmPrepBatch {
  Q4xSsmPrepRun r[N];
};

template <uint32_t N>
struct DeltaNormBatch {
  Q4xDeltaNormRun r[N];
};

// fused 4-tap dilation-1 conv + ring update + Q/K L2 norm (+ optional gates) for small runs (1..kConvRun tokens):
// blockIdx.x = head (0 .. 2*k_heads - 1: Q/K straight to qk; 2*k_heads .. : V written to y), blockIdx.y = run;
// block 0 also computes g/b when dt != nullptr. Same sums and tree as conv + qk_norm + gates -> bit-exact
template <bool ONE, uint32_t N>
__global__ __launch_bounds__(kHead) void ssm_prep_runs_kernel(SsmPrepBatch<N> b, uint32_t k_heads, uint32_t v_heads,
                                                              const float* __restrict__ conv_w,
                                                              const float* __restrict__ dt,
                                                              const float* __restrict__ a, float eps, uint32_t slots) {
  __shared__ float lds[kHead];
  constexpr uint32_t TAPS = 4, H = TAPS - 1;
  const uint32_t hh = blockIdx.x, j = threadIdx.x, c = hh * kHead + j;
  const uint32_t ch = (2u * k_heads + v_heads) * kHead;
  const Q4xSsmPrepRun& run = b.r[blockIdx.y];
  const uint64_t slot = (uint64_t) H * ch;
  const float* old_slot = run.ring + (uint64_t) run.cur * slot;
  float wk[TAPS], old[H];
#pragma unroll
  for (int k = 0; k < (int) TAPS; k++) wk[k] = conv_w[(uint64_t) c * TAPS + k];
#pragma unroll
  for (uint32_t k = 0; k < H; k++) old[k] = old_slot[(uint64_t) k * ch + c];

  if constexpr (ONE) {
    const float x0 = run.x[c];
    float sum = 0;
    sum += old[0] * wk[0];
    sum += old[1] * wk[1];
    sum += old[2] * wk[2];
    sum += x0 * wk[3];
    const float cv = silu(sum);
    float* dst = run.ring + (uint64_t) ((run.cur + 1) % slots) * slot;
    dst[c] = old[1];
    dst[ch + c] = old[2];
    dst[2ull * ch + c] = x0;
    if (hh < 2u * k_heads) {
      const float r = 1.0f / sqrtf(block_sum<kHead>(cv * cv, lds) / (float) kHead + eps / (float) kHead);
      run.qk[(uint64_t) hh * kHead + j] = cv * r * (1.0f / sqrtf((float) kHead));
    } else {
      run.y[c] = cv;
    }
    if (hh == 0 && dt) {
      for (uint32_t h = j; h < v_heads; h += kHead) {
        const float z = run.alpha[h] + dt[h];
        run.g[h] = softplus(z) * a[h];
        run.b[h] = sigmoid(run.beta[h]);
      }
    }
    return;
  }

  const uint32_t n_tok = run.n_tok;
  float win[kConvRun + H];
#pragma unroll
  for (uint32_t k = 0; k < H; k++) win[k] = old[k];
#pragma unroll
  for (uint32_t t = 0; t < kConvRun; t++) win[H + t] = t < n_tok ? run.x[(uint64_t) t * ch + c] : 0.0f;
#pragma unroll
  for (uint32_t t = 0; t < kConvRun; t++) {
    if (t >= n_tok) break;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < (int) TAPS; k++) sum += win[t + k] * wk[k];
    const float cv = silu(sum);
    if (hh < 2u * k_heads) {
      const float r = 1.0f / sqrtf(block_sum<kHead>(cv * cv, lds) / (float) kHead + eps / (float) kHead);
      run.qk[((uint64_t) t * 2 * k_heads + hh) * kHead + j] = cv * r * (1.0f / sqrtf((float) kHead));
    } else {
      run.y[(uint64_t) t * ch + c] = cv;
    }
  }
  const uint32_t keep = n_tok < slots ? n_tok : slots;
  for (uint32_t t = n_tok - keep; t < n_tok; t++) {
    float* dst = run.ring + (uint64_t) ((run.cur + 1 + t) % slots) * slot + c;
#pragma unroll
    for (uint32_t k = 0; k < H; k++) {
      const uint32_t at = t + 1 + k;
      float v;
      if (at >= H) {
        v = run.x[(uint64_t) (at - H) * ch + c];
      } else {
        v = old[0];
#pragma unroll
        for (uint32_t u = 1; u < H; u++)
          if (at == u) v = old[u];
      }
      dst[(uint64_t) k * ch] = v;
    }
  }
  if (hh == 0 && dt) {
    const uint64_t ng = (uint64_t) n_tok * v_heads;
    for (uint64_t i = j; i < ng; i += kHead) {
      const uint32_t h = (uint32_t) (i % v_heads);
      const float z = run.alpha[i] + dt[h];
      run.g[i] = softplus(z) * a[h];
      run.b[i] = sigmoid(run.beta[i]);
    }
  }
}

template <uint32_t N>
__global__ __launch_bounds__(kHead) void qk_norm_runs_kernel(DeltaBatch<N> b, uint32_t k_heads, uint32_t v_heads,
                                                             float eps) {
  const Q4xDeltaRun& run = b.r[blockIdx.z];
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y) qk_norm_body(run.qkv, k_heads, v_heads, eps, t, run.qk);
}

// value head blockIdx.x, its state's column j two threads, each half its rows (state[h][j][i] = S[i][j], in
// registers: 64 a thread - a whole column of 128 spilled), a token at a time: each half's sum, then low + high, the
// same in both; its key group's normed q and k (qk_norm_kernel's) through LDS, two buffers - the next token's loads
// issued before this one's sums, one barrier a token; S read from ring slot cur, after each of the last `keep` tokens
// into its slot
constexpr int kHalfRows = kHead / 2;
// the q / k rows in LDS: the high half a float on (a lane reads its half's row, its pair the other's - 64 floats apart
// they would be one bank, a 2-way conflict each read; one apart each half a broadcast)
constexpr int kQkLds = kHead + 1;
// a head's columns over kDeltaSplit blocks: 48 heads a block each leave 8 of the 40 CUs two, the launch theirs (more
// blocks: a token's loads shared by fewer columns)
constexpr int kDeltaSplit = 4;
__device__ inline uint32_t qk_at(uint32_t i) { return i + (i >= (uint32_t) kHalfRows); }
// SPLIT blocks a head (blockIdx.y its share of the columns): a column's sums its own, whatever the block - the same
// bits at any SPLIT; a thread SPLIT of the token's q and k loads into LDS (the block's columns read all its rows)
template <int SPLIT>
__device__ inline void delta_body(const float* qkv, const float* qk, const float* g, const float* b, uint32_t n_tok,
                                  uint32_t k_heads, uint32_t v_heads, float* ring, uint32_t slots, uint32_t cur,
                                  uint32_t keep, float* out) {
  constexpr uint32_t kCols = kHead / SPLIT, kThreadsHere = 2 * kCols;
  __shared__ float qs[2][kQkLds], ks[2][kQkLds];
  const uint32_t h = blockIdx.x, j = blockIdx.y * kCols + (threadIdx.x >> 1), half = threadIdx.x & 1, kg = h % k_heads;
  const uint32_t r0 = half * kHalfRows, l0 = qk_at(r0);
  const uint64_t ch = 2ull * k_heads * kHead + (uint64_t) v_heads * kHead, qkr = 2ull * k_heads * kHead;
  const uint64_t slot = (uint64_t) v_heads * kHead * kHead, col = ((uint64_t) h * kHead + j) * kHead + r0;
  float s[kHalfRows];
#pragma unroll
  for (int i = 0; i < kHalfRows; i++) s[i] = ring[cur * slot + col + i];
  const float scale = 1.0f / sqrtf((float) kHead);
  // a thread's share of the token's loads: SPLIT of q's and k's rows (load i: row (threadIdx.x + i 2 kCols) / 2 of q, or
  // of k at an odd index), its column's v
  auto load = [&](uint32_t t, float* x, float* v, float* gg, float* bb) {
#pragma unroll
    for (int i = 0; i < SPLIT; i++) {
      const uint32_t at = threadIdx.x + i * kThreadsHere, r = at >> 1;
      x[i] = qk[t * qkr + (uint64_t) ((at & 1) ? k_heads + kg : kg) * kHead + r];
    }
    *v = qkv[t * ch + 2ull * k_heads * kHead + (uint64_t) h * kHead + j];
    *gg = g[(uint64_t) t * v_heads + h], *bb = b[(uint64_t) t * v_heads + h];
  };
  float nx[SPLIT], nv, ng, nb;
  load(0, nx, &nv, &ng, &nb);
  for (uint32_t t = 0; t < n_tok; t++) {
    const int buf = t & 1;
#pragma unroll
    for (int i = 0; i < SPLIT; i++) {
      const uint32_t at = threadIdx.x + i * kThreadsHere;
      ((at & 1) ? ks : qs)[buf][qk_at(at >> 1)] = nx[i];
    }
    const float v = nv, decay = expf(ng), beta = nb;
    if (t + 1 < n_tok) load(t + 1, nx, &nv, &ng, &nb);
    __syncthreads();  // this token's q, k in; the buffer before it read by every thread (it was, before the last)
    const float *qb = qs[buf] + l0, *kb = ks[buf] + l0;
    float part = 0;
#pragma unroll
    for (int i = 0; i < kHalfRows; i++) s[i] *= decay, part += s[i] * kb[i];
    const float other = __shfl_xor(part, 1);
    const float dot = half ? other + part : part + other;  // low + high in both threads
    const float delta = (v - dot) * beta;
    float po = 0;
#pragma unroll
    for (int i = 0; i < kHalfRows; i++) s[i] += kb[i] * delta, po += s[i] * qb[i];
    const float oo = __shfl_xor(po, 1);
    if (!half) out[((uint64_t) t * v_heads + h) * kHead + j] = (po + oo) * scale;
    if (t >= n_tok - keep) {
      float* to = ring + (cur + 1 + t) % slots * slot + col;
#pragma unroll
      for (int i = 0; i < kHalfRows; i++) to[i] = s[i];
    }
  }
}

template <int SPLIT>
__global__ __launch_bounds__(2 * kHead / SPLIT) void delta_kernel(const float* qkv, const float* qk, const float* g,
                                                                  const float* b, uint32_t n_tok, uint32_t k_heads,
                                                                  uint32_t v_heads, float* ring, uint32_t slots,
                                                                  uint32_t cur, uint32_t keep, float* out) {
  delta_body<SPLIT>(qkv, qk, g, b, n_tok, k_heads, v_heads, ring, slots, cur, keep, out);
}

// batched delta_kernel across N independent runs (blockIdx.z the run): bit-exact with delta_kernel at any SPLIT
template <int SPLIT, uint32_t N>
__global__ __launch_bounds__(2 * kHead / SPLIT) void delta_runs_kernel(DeltaBatch<N> db, uint32_t k_heads,
                                                                       uint32_t v_heads, uint32_t slots) {
  const Q4xDeltaRun& run = db.r[blockIdx.z];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  delta_body<SPLIT>(run.qkv, run.qk, run.g, run.b, run.n_tok, k_heads, v_heads, run.ring, slots, run.cur, keep, run.out);
}

// fused SPLIT=1 delta rule + gated RMS norm + optional x16 side output: eliminates intermediate ro buffer and
// gated_norm_kernel launch while matching delta_body<1> + block_sum<128> gated_norm_kernel bit-for-bit
template <uint32_t N, bool HAS_SIDE>
__global__ __launch_bounds__(2 * kHead) void delta_norm_runs_kernel(DeltaNormBatch<N> db, uint32_t k_heads,
                                                                    uint32_t v_heads, float eps, uint32_t slots,
                                                                    const float* __restrict__ norm_w, Q4xX16 side) {
  __shared__ float qs[2][kQkLds], ks[2][kQkLds], nlds[kHead];
  const Q4xDeltaNormRun& run = db.r[blockIdx.z];
  const uint32_t n_tok = run.n_tok, cur = run.cur, keep = n_tok < slots ? n_tok : slots;
  const uint32_t h = blockIdx.x, j = threadIdx.x >> 1, half = threadIdx.x & 1, kg = h % k_heads;
  const uint32_t r0 = half * kHalfRows, l0 = qk_at(r0);
  const uint64_t ch = 2ull * k_heads * kHead + (uint64_t) v_heads * kHead, qkr = 2ull * k_heads * kHead;
  const uint64_t slot = (uint64_t) v_heads * kHead * kHead, col = ((uint64_t) h * kHead + j) * kHead + r0;
  float s[kHalfRows];
#pragma unroll
  for (int i = 0; i < kHalfRows; i++) s[i] = run.ring[cur * slot + col + i];
  const float scale = 1.0f / sqrtf((float) kHead);
  const float nw = !half ? norm_w[j] : 0.0f;
  auto load = [&](uint32_t t, float* x, float* v, float* gg, float* bb) {
    *x = run.qk[t * qkr + (uint64_t) (half ? k_heads + kg : kg) * kHead + j];
    *v = run.qkv[t * ch + 2ull * k_heads * kHead + (uint64_t) h * kHead + j];
    *gg = run.g[(uint64_t) t * v_heads + h], *bb = run.b[(uint64_t) t * v_heads + h];
  };
  float nx, nv, ng, nb;
  load(0, &nx, &nv, &ng, &nb);
  for (uint32_t t = 0; t < n_tok; t++) {
    const int buf = t & 1;
    (half ? ks : qs)[buf][qk_at(j)] = nx;
    const float v = nv, decay = expf(ng), beta = nb;
    if (t + 1 < n_tok) load(t + 1, &nx, &nv, &ng, &nb);
    __syncthreads();
    const float *qb = qs[buf] + l0, *kb = ks[buf] + l0;
    float part = 0;
#pragma unroll
    for (int i = 0; i < kHalfRows; i++) s[i] *= decay, part += s[i] * kb[i];
    const float other = __shfl_xor(part, 1);
    const float dot = half ? other + part : part + other;
    const float delta = (v - dot) * beta;
    float po = 0;
#pragma unroll
    for (int i = 0; i < kHalfRows; i++) s[i] += kb[i] * delta, po += s[i] * qb[i];
    const float oo = __shfl_xor(po, 1);
    const float out_v = (po + oo) * scale;
    if (!half) nlds[j] = out_v * out_v;
    __syncthreads();
    if (threadIdx.x < 64) nlds[threadIdx.x] += nlds[threadIdx.x + 64];
    __syncthreads();
    if (threadIdx.x < 32) {
      float u = nlds[threadIdx.x] + nlds[threadIdx.x + 32];
      u += __shfl_down(u, 16, 32);
      u += __shfl_down(u, 8, 32);
      u += __shfl_down(u, 4, 32);
      u += __shfl_down(u, 2, 32);
      u += __shfl_down(u, 1, 32);
      if (threadIdx.x == 0) nlds[0] = u;
    }
    __syncthreads();
    if (!half) {
      const float r = 1.0f / sqrtf(nlds[0] / (float) kHead + eps);
      const uint64_t at = ((uint64_t) t * v_heads + h) * kHead + j;
      const float yv = out_v * r * nw * sigmoid(run.z[at]);
      run.out[at] = yv;
      if constexpr (HAS_SIDE)
        mm::x16_put((_Float16*) side.x16, side.row0 + run.row0 + t, h * kHead + j, side.cols, yv, side.overflow);
    }
    if (t >= n_tok - keep) {
      float* to = run.ring + (cur + 1 + t) % slots * slot + col;
#pragma unroll
      for (int i = 0; i < kHalfRows; i++) to[i] = s[i];
    }
  }
}

template <uint32_t N>
bool launch_ssm_prep_n(const Q4xSsmPrepRun* runs, uint32_t m, uint32_t k_heads, uint32_t v_heads, const float* conv_w,
                       const float* dt, const float* a, float eps, uint32_t slots, hipStream_t s) {
  SsmPrepBatch<N> b{};
  bool all_one = true;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok != 1) all_one = false;
  }
  const dim3 g(2u * k_heads + v_heads, m);
  if (all_one)
    ssm_prep_runs_kernel<true, N><<<g, kHead, 0, s>>>(b, k_heads, v_heads, conv_w, dt, a, eps, slots);
  else
    ssm_prep_runs_kernel<false, N><<<g, kHead, 0, s>>>(b, k_heads, v_heads, conv_w, dt, a, eps, slots);
  return ok();
}

template <uint32_t N>
bool launch_delta_norm_n(const Q4xDeltaNormRun* runs, uint32_t m, uint32_t k_heads, uint32_t v_heads, float eps,
                         uint32_t slots, bool skip_qk, const float* norm_w, Q4xX16 side, hipStream_t s) {
  if (!skip_qk) {
    DeltaBatch<N> b{};
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < m; i++) {
      b.r[i] = {runs[i].qkv, runs[i].g, runs[i].b, runs[i].qk, runs[i].ring, runs[i].out, runs[i].n_tok, runs[i].cur};
      if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
    }
    qk_norm_runs_kernel<N><<<dim3(2 * k_heads, launches::grid_y(max_tok), m), kHead, 0, s>>>(b, k_heads, v_heads, eps);
    if (!ok()) return false;
  }
  if (norm_w) {
    DeltaNormBatch<N> b{};
    for (uint32_t i = 0; i < m; i++) b.r[i] = runs[i];
    if (side.x16)
      delta_norm_runs_kernel<N, true><<<dim3(v_heads, 1, m), 2 * kHead, 0, s>>>(b, k_heads, v_heads, eps, slots, norm_w,
                                                                                side);
    else
      delta_norm_runs_kernel<N, false><<<dim3(v_heads, 1, m), 2 * kHead, 0, s>>>(b, k_heads, v_heads, eps, slots,
                                                                                 norm_w, side);
    return ok();
  }
  DeltaBatch<N> b{};
  for (uint32_t i = 0; i < m; i++)
    b.r[i] = {runs[i].qkv, runs[i].g, runs[i].b, runs[i].qk, runs[i].ring, runs[i].out, runs[i].n_tok, runs[i].cur};
  if (m >= 4)
    delta_runs_kernel<1, N><<<dim3(v_heads, 1, m), 2 * kHead, 0, s>>>(b, k_heads, v_heads, slots);
  else
    delta_runs_kernel<kDeltaSplit, N><<<dim3(v_heads, kDeltaSplit, m), 2 * kHead / kDeltaSplit, 0, s>>>(
        b, k_heads, v_heads, slots);
  return ok();
}

template <uint32_t N>
bool launch_conv_n(const Q4xConvRun* runs, uint32_t m, uint32_t ch, uint32_t taps, uint32_t dilation, const float* w,
                   uint32_t slots, hipStream_t s) {
  ConvBatch<N> b{};
  uint32_t max_tok = 0;
  bool all_one = true;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
    if (b.r[i].n_tok != 1) all_one = false;
  }
  if (all_one && taps == 4 && dilation == 1) {
    conv1_runs_kernel<4, N><<<dim3(grid(ch), m), kThreads, 0, s>>>(b, ch, w, slots);
    return ok();
  }
  const uint32_t h = (taps - 1) * dilation;
  if constexpr (N == 1) {
    if (taps == 4 && dilation == 1)
      conv_run_kernel<4><<<dim3(grid(ch), (b.r[0].n_tok + kConvRun - 1) / kConvRun), kThreads, 0, s>>>(
          b.r[0].x, b.r[0].n_tok, ch, w, b.r[0].ring + (uint64_t) b.r[0].cur * h * ch, b.r[0].y);
    else
      conv_kernel<<<grid((uint64_t) b.r[0].n_tok * ch), kThreads, 0, s>>>(
          b.r[0].x, b.r[0].n_tok, ch, taps, dilation, w, b.r[0].ring + (uint64_t) b.r[0].cur * h * ch, b.r[0].y);
    if (!ok()) return false;
    const uint32_t k = b.r[0].n_tok < slots ? b.r[0].n_tok : slots;
    if (h == 3)
      conv_hist_fixed_kernel<3><<<grid(ch), kThreads, 0, s>>>(b.r[0].x, b.r[0].n_tok, ch, b.r[0].ring, slots, b.r[0].cur, k);
    else
      conv_hist_kernel<<<grid(ch), kThreads, 0, s>>>(b.r[0].x, b.r[0].n_tok, ch, h, b.r[0].ring, slots, b.r[0].cur, k);
    return ok();
  } else {
    if (taps == 4 && dilation == 1)
      conv_run_runs_kernel<4, N><<<dim3(grid(ch), (max_tok + kConvRun - 1) / kConvRun, m), kThreads, 0, s>>>(b, ch, w);
    else
      conv_runs_kernel<N><<<dim3(grid((uint64_t) max_tok * ch), m), kThreads, 0, s>>>(b, ch, taps, dilation, w);
    if (!ok()) return false;
    if (h == 3)
      conv_hist_fixed_runs_kernel<3, N><<<dim3(grid(ch), m), kThreads, 0, s>>>(b, ch, slots);
    else
      conv_hist_runs_kernel<N><<<dim3(grid(ch), m), kThreads, 0, s>>>(b, ch, h, slots);
    return ok();
  }
}

template <uint32_t N>
bool launch_delta_n(const Q4xDeltaRun* runs, uint32_t m, uint32_t k_heads, uint32_t v_heads, float eps, uint32_t slots,
                    hipStream_t s) {
  DeltaBatch<N> b{};
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  qk_norm_runs_kernel<N><<<dim3(2 * k_heads, launches::grid_y(max_tok), m), kHead, 0, s>>>(b, k_heads, v_heads, eps);
  if (!ok()) return false;
  if (m >= 4)
    delta_runs_kernel<1, N><<<dim3(v_heads, 1, m), 2 * kHead, 0, s>>>(b, k_heads, v_heads, slots);
  else
    delta_runs_kernel<kDeltaSplit, N><<<dim3(v_heads, kDeltaSplit, m), 2 * kHead / kDeltaSplit, 0, s>>>(
        b, k_heads, v_heads, slots);
  return ok();
}

// a block a (head, token): x normed by its own sum of squares, weighted, gated by sigmoid(z)
__global__ __launch_bounds__(kHead) void gated_norm_kernel(const float* x, const float* w, const float* z,
                                                           uint32_t n_tok, float eps, float* y, Q4xX16 side) {
  __shared__ float lds[kHead];
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t at = ((uint64_t) t * gridDim.x + blockIdx.x) * kHead + threadIdx.x;
    const float v = x[at];
    const float r = 1.0f / sqrtf(block_sum<kHead>(v * v, lds) / (float) kHead + eps);
    y[at] = v * r * w[threadIdx.x] * sigmoid(z[at]);
    x16_side(side, at, y[at]);
  }
}

}  // namespace

// the step's tokens whose states a ring keeps: its last `slots` (one, in place, when slots is 1) - a step longer than
// the ring fills it whole, so its newest and the slots - 1 before it are all there (slots - 1 kept: the oldest of the
// reach is never written, and a rollback of all of it would read a stale slot)
inline uint32_t kept(uint32_t n_tok, uint32_t slots) { return n_tok < slots ? n_tok : slots; }

extern "C" bool q4x_conv_runs(const Q4xConvRun* runs, uint32_t n_runs, uint32_t ch, uint32_t taps, uint32_t dilation,
                              const float* w, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !w || !ch || taps < 2 || taps > kMaxTaps || !dilation || dilation > kMaxTaps || !slots)
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].x || !runs[i].ring || !runs[i].y || !runs[i].n_tok || runs[i].cur >= slots) return false;
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_SSM_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_SSM_RUNS_MAX ? n_runs - r0 : Q4X_SSM_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_conv_n<1>(runs + r0, m, ch, taps, dilation, w, slots, s)
                      : m <= 8 ? launch_conv_n<8>(runs + r0, m, ch, taps, dilation, w, slots, s)
                               : launch_conv_n<Q4X_SSM_RUNS_MAX>(runs + r0, m, ch, taps, dilation, w, slots, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool q4x_conv(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t dilation,
                         const float* w, float* ring, uint32_t slots, uint32_t cur, float* y, void* stream) {
  const Q4xConvRun run = {x, ring, y, n_tok, cur};
  return q4x_conv_runs(&run, 1, ch, taps, dilation, w, slots, stream);
}

extern "C" bool q4x_ssm_gates(const float* alpha, const float* beta, const float* dt, const float* a, uint32_t n_tok,
                              uint32_t heads, float* g, float* b, void* stream) {
  if (!alpha || !beta || !dt || !a || !g || !b || !n_tok || !heads) return false;
  gates_kernel<<<grid((uint64_t) n_tok * heads), kThreads, 0, st(stream)>>>(alpha, beta, dt, a, n_tok, heads, g, b);
  return ok();
}

extern "C" bool q4x_ssm_prep_runs(const Q4xSsmPrepRun* runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads,
                                  uint32_t dim, uint32_t taps, const float* conv_w, const float* dt, const float* a,
                                  float eps, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !k_heads || !v_heads || v_heads % k_heads || dim != kHead || taps != 4 || !conv_w || !slots ||
      ((dt != nullptr) != (a != nullptr)))
    return false;
  for (uint32_t i = 0; i < n_runs; i++) {
    const Q4xSsmPrepRun& r = runs[i];
    if (!r.x || !r.ring || !r.y || !r.qk || !r.n_tok || r.n_tok > kConvRun || r.cur >= slots) return false;
    if (dt && (!r.alpha || !r.beta || !r.g || !r.b)) return false;
  }
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_SSM_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_SSM_RUNS_MAX ? n_runs - r0 : Q4X_SSM_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_ssm_prep_n<1>(runs + r0, m, k_heads, v_heads, conv_w, dt, a, eps, slots, s)
                      : m <= 8 ? launch_ssm_prep_n<8>(runs + r0, m, k_heads, v_heads, conv_w, dt, a, eps, slots, s)
                               : launch_ssm_prep_n<Q4X_SSM_RUNS_MAX>(runs + r0, m, k_heads, v_heads, conv_w, dt, a, eps,
                                                                     slots, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool q4x_delta_fused_runs(const Q4xDeltaNormRun* runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads,
                                     uint32_t dim, float eps, uint32_t slots, bool skip_qk, const float* norm_w,
                                     const Q4xX16* side, void* stream) {
  if (!runs || !n_runs || !k_heads || !v_heads || v_heads % k_heads || dim != kHead || !slots) return false;
  if (side && side->x16 && (!norm_w || side->cols != v_heads * kHead)) return false;
  for (uint32_t i = 0; i < n_runs; i++) {
    const Q4xDeltaNormRun& r = runs[i];
    if (!r.qkv || !r.g || !r.b || !r.qk || !r.ring || !r.out || !r.n_tok || r.cur >= slots) return false;
    if (norm_w && !r.z) return false;
  }
  const hipStream_t s = st(stream);
  const Q4xX16 sd = side_of(side);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_SSM_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_SSM_RUNS_MAX ? n_runs - r0 : Q4X_SSM_RUNS_MAX;
    const bool ok_l = m == 1 ? launch_delta_norm_n<1>(runs + r0, m, k_heads, v_heads, eps, slots, skip_qk, norm_w, sd, s)
                      : m <= 8
                          ? launch_delta_norm_n<8>(runs + r0, m, k_heads, v_heads, eps, slots, skip_qk, norm_w, sd, s)
                          : launch_delta_norm_n<Q4X_SSM_RUNS_MAX>(runs + r0, m, k_heads, v_heads, eps, slots, skip_qk,
                                                                  norm_w, sd, s);
    if (!ok_l) return false;
  }
  return true;
}

static bool launch_delta_one(const Q4xDeltaRun& r, uint32_t k_heads, uint32_t v_heads, float eps, uint32_t slots,
                             hipStream_t s) {
  qk_norm_kernel<<<dim3(2 * k_heads, launches::grid_y(r.n_tok)), kHead, 0, s>>>(r.qkv, r.n_tok, k_heads, v_heads, eps,
                                                                                r.qk);
  if (!ok()) return false;
  delta_kernel<kDeltaSplit><<<dim3(v_heads, kDeltaSplit), 2 * kHead / kDeltaSplit, 0, s>>>(
      r.qkv, r.qk, r.g, r.b, r.n_tok, k_heads, v_heads, r.ring, slots, r.cur, kept(r.n_tok, slots), r.out);
  return ok();
}

extern "C" bool q4x_delta_runs(const Q4xDeltaRun* runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads,
                               uint32_t dim, float eps, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !k_heads || !v_heads || v_heads % k_heads || dim != kHead || !slots) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].qkv || !runs[i].g || !runs[i].b || !runs[i].qk || !runs[i].ring || !runs[i].out || !runs[i].n_tok ||
        runs[i].cur >= slots)
      return false;
  const hipStream_t s = st(stream);
  if (n_runs == 1) return launch_delta_one(runs[0], k_heads, v_heads, eps, slots, s);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_SSM_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_SSM_RUNS_MAX ? n_runs - r0 : Q4X_SSM_RUNS_MAX;
    const bool ok_l = m == 1   ? launch_delta_one(runs[r0], k_heads, v_heads, eps, slots, s)
                      : m <= 8 ? launch_delta_n<8>(runs + r0, m, k_heads, v_heads, eps, slots, s)
                               : launch_delta_n<Q4X_SSM_RUNS_MAX>(runs + r0, m, k_heads, v_heads, eps, slots, s);
    if (!ok_l) return false;
  }
  return true;
}

extern "C" bool q4x_delta(const float* qkv, const float* g, const float* b, uint32_t n_tok, uint32_t k_heads,
                          uint32_t v_heads, uint32_t dim, float eps, float* qk, float* ring, uint32_t slots, uint32_t cur,
                          float* out, void* stream) {
  const Q4xDeltaRun run = {qkv, g, b, qk, ring, out, n_tok, cur};
  return q4x_delta_runs(&run, 1, k_heads, v_heads, dim, eps, slots, stream);
}

extern "C" bool q4x_gated_norm(const float* x, const float* w, const float* z, uint32_t n_tok, uint32_t heads,
                               uint32_t dim, float eps, float* y, const Q4xX16* side, void* stream) {
  if (!x || !w || !z || !y || !n_tok || !heads || dim != kHead) return false;
  gated_norm_kernel<<<dim3(heads, launches::grid_y(n_tok)), kHead, 0, st(stream)>>>(x, w, z, n_tok, eps, y,
                                                                                    side_of(side));
  return ok();
}
