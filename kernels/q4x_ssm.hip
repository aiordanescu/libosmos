// Qwen3.8-Flash-Next's Gated DeltaNet (include/osmos/gpu/q4x_ops.h): its conv, gates, delta rule and gated norm, F32
#include "block.h"
#include "launch.h"
#include "port.h"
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

__global__ __launch_bounds__(kThreads) void conv_kernel(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps,
                                                        uint32_t dil, const float* w, const float* hist, float* y) {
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
__global__ __launch_bounds__(kThreads) void conv_run_kernel(const float* x, uint32_t n_tok, uint32_t ch, const float* w,
                                                            const float* hist, float* y) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  for (uint32_t t0 = blockIdx.y * kConvRun; t0 < n_tok; t0 += gridDim.y * kConvRun)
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
    float* dst = ring + (((uint64_t) cur + 1 + t) % slots) * slot + c;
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

// zero-spill history update for arbitrary h: writes all dst_slot != cur first (reading untouched cur), then writes the
// at-most-one t hitting cur last in ascending k order (since t + 1 >= 1, at = t + 1 + k > k strictly)
__device__ inline void conv_hist_body(uint32_t c, const float* x, uint32_t n_tok, uint32_t ch, uint32_t h, float* ring,
                                      uint32_t slots, uint32_t cur, uint32_t keep) {
  const uint64_t slot = (uint64_t) h * ch;
  const float* old_slot = ring + (uint64_t) cur * slot;
  uint32_t self_t = UINT32_MAX;
  for (uint32_t t = n_tok - keep; t < n_tok; t++) {
    const uint32_t dst_slot = (uint32_t) (((uint64_t) cur + 1 + t) % slots);
    if (dst_slot == cur) {
      self_t = t;
      continue;
    }
    float* dst = ring + (uint64_t) dst_slot * slot;
    for (uint32_t k = 0; k < h; k++) {
      const uint32_t at = t + 1 + k;  // in x', the token's last h
      dst[(uint64_t) k * ch + c] = at < h ? old_slot[(uint64_t) at * ch + c] : x[(uint64_t) (at - h) * ch + c];
    }
  }
  if (self_t != UINT32_MAX) {
    float* dst = ring + (uint64_t) cur * slot;
    for (uint32_t k = 0; k < h; k++) {
      const uint32_t at = self_t + 1 + k;
      dst[(uint64_t) k * ch + c] = at < h ? old_slot[(uint64_t) at * ch + c] : x[(uint64_t) (at - h) * ch + c];
    }
  }
}

template <uint32_t H>
__global__ __launch_bounds__(kThreads) void conv_hist_fixed_kernel(const float* x, uint32_t n_tok, uint32_t ch,
                                                                   float* ring, uint32_t slots, uint32_t cur,
                                                                   uint32_t keep) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  conv_hist_fixed_body<H>(c, x, n_tok, ch, ring, slots, cur, keep);
}

__global__ __launch_bounds__(kThreads) void conv_hist_kernel(const float* x, uint32_t n_tok, uint32_t ch, uint32_t h,
                                                             float* ring, uint32_t slots, uint32_t cur,
                                                             uint32_t keep) {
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
__global__ __launch_bounds__(kThreads) void conv1_runs_kernel(ConvBatch<N> b, uint32_t ch, const float* w,
                                                              uint32_t slots) {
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
  float* dst = run.ring + (((uint64_t) run.cur + 1) % slots) * slot;
#pragma unroll
  for (uint32_t k = 0; k < h; k++) dst[(uint64_t) k * ch + c] = win[k + 1];
}

// fused single-token conv + ring shift for arbitrary taps & dilation (PLE dilated conv on plain decode): zero scratch
// spills, ascending k shift safe even when slots == 1 (dst == old_slot)
template <uint32_t N>
__global__ __launch_bounds__(kThreads) void conv1_dil_runs_kernel(ConvBatch<N> b, uint32_t ch, uint32_t taps,
                                                                  uint32_t dil, const float* w, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Q4xConvRun& run = b.r[blockIdx.y];
  const uint32_t h = (taps - 1) * dil;
  const uint64_t slot = (uint64_t) h * ch;
  const float* old_slot = run.ring + (uint64_t) run.cur * slot;
  const float xc = run.x[c];
  float sum = 0.0f;
  for (uint32_t k = 0; k + 1 < taps; k++)
    sum += old_slot[(uint64_t) (k * dil) * ch + c] * w[(uint64_t) c * taps + k];
  sum += xc * w[(uint64_t) c * taps + (taps - 1)];
  run.y[c] = silu(sum);
  float* dst = run.ring + (((uint64_t) run.cur + 1) % slots) * slot;
  for (uint32_t k = 0; k + 1 < h; k++) dst[(uint64_t) k * ch + c] = old_slot[(uint64_t) (k + 1) * ch + c];
  dst[(uint64_t) (h - 1) * ch + c] = xc;
}

template <int TAPS, uint32_t N>
__global__ __launch_bounds__(kThreads) void conv_run_runs_kernel(ConvBatch<N> b, uint32_t ch, const float* w) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  const Q4xConvRun& run = b.r[blockIdx.z];
  if (c >= ch) return;
  constexpr uint32_t h = TAPS - 1;
  const float* hist = run.ring + (uint64_t) run.cur * h * ch;
  for (uint32_t t0 = blockIdx.y * kConvRun; t0 < run.n_tok; t0 += gridDim.y * kConvRun)
    conv_run_body<TAPS>(c, t0, run.x, run.n_tok, ch, w, hist, run.y);
}

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void conv_runs_kernel(ConvBatch<N> b, uint32_t ch, uint32_t taps, uint32_t dil,
                                                             const float* w) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const Q4xConvRun& run = b.r[blockIdx.y];
  if (i >= (uint64_t) run.n_tok * ch) return;
  const uint32_t h = (taps - 1) * dil;
  conv_elem(i, run.x, ch, taps, dil, w, run.ring + (uint64_t) run.cur * h * ch, run.y);
}

template <uint32_t H, uint32_t N>
__global__ __launch_bounds__(kThreads) void conv_hist_fixed_runs_kernel(ConvBatch<N> b, uint32_t ch, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Q4xConvRun& run = b.r[blockIdx.y];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  conv_hist_fixed_body<H>(c, run.x, run.n_tok, ch, run.ring, slots, run.cur, keep);
}

template <uint32_t N>
__global__ __launch_bounds__(kThreads) void conv_hist_runs_kernel(ConvBatch<N> b, uint32_t ch, uint32_t h,
                                                                  uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= ch) return;
  const Q4xConvRun& run = b.r[blockIdx.y];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  conv_hist_body(c, run.x, run.n_tok, ch, h, run.ring, slots, run.cur, keep);
}

__global__ __launch_bounds__(kThreads) void gates_kernel(const float* alpha, const float* beta, const float* dt,
                                                         const float* a, uint32_t n_tok, uint32_t heads, float* g,
                                                         float* b) {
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
template <bool ONE>
__device__ __attribute__((always_inline)) inline void ssm_prep_body(
    const Q4xSsmPrepRun& run, uint32_t k_heads, uint32_t v_heads, const float* __restrict__ conv_w,
    const float* __restrict__ dt, const float* __restrict__ a, float eps, uint32_t slots) {
  __shared__ float lds[kHead];
  constexpr uint32_t TAPS = 4, H = TAPS - 1;
  const uint32_t hh = blockIdx.x, j = threadIdx.x;
  const uint64_t c = (uint64_t) hh * kHead + j;
  const uint64_t ch = (2ull * k_heads + v_heads) * kHead;
  const uint64_t slot = (uint64_t) H * ch;
  const float* old_slot = run.ring + (uint64_t) run.cur * slot;
  float wk[TAPS], old[H];
#pragma unroll
  for (int k = 0; k < (int) TAPS; k++) wk[k] = conv_w[c * TAPS + k];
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
    float* dst = run.ring + (((uint64_t) run.cur + 1) % slots) * slot;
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
  float* const qk_base = run.qk + (uint64_t) hh * kHead + j;
  const uint64_t qk_stride = 2ull * k_heads * kHead;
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
      qk_base[(uint64_t) t * qk_stride] = cv * r * (1.0f / sqrtf((float) kHead));
    } else {
      run.y[(uint64_t) t * ch + c] = cv;
    }
  }
  const uint32_t keep = n_tok < slots ? n_tok : slots;
  for (uint32_t t = n_tok - keep; t < n_tok; t++) {
    float* dst = run.ring + (((uint64_t) run.cur + 1 + t) % slots) * slot + c;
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

template <bool ONE, uint32_t N>
__global__ __launch_bounds__(kHead) void ssm_prep_runs_kernel(SsmPrepBatch<N> b, uint32_t k_heads, uint32_t v_heads,
                                                              const float* __restrict__ conv_w,
                                                              const float* __restrict__ dt,
                                                              const float* __restrict__ a, float eps, uint32_t slots) {
  ssm_prep_body<ONE>(b.r[blockIdx.y], k_heads, v_heads, conv_w, dt, a, eps, slots);
}

template <bool ONE>
__global__ __launch_bounds__(kHead) void ssm_prep_ctrl_kernel(Q4xSsmPrepCtrl ctrl, uint32_t k_heads, uint32_t v_heads,
                                                              const float* __restrict__ conv_w,
                                                              const float* __restrict__ dt,
                                                              const float* __restrict__ a, float eps, uint32_t slots) {
  const uint32_t r = blockIdx.y;
  const uint64_t t0 = ctrl.off[r];
  const uint64_t ch = (2ull * k_heads + v_heads) * kHead;
  const uint64_t qkr = 2ull * k_heads * kHead;
  const Q4xSsmPrepRun run = {ctrl.x + t0 * ch,
                             ctrl.alpha ? ctrl.alpha + t0 * v_heads : nullptr,
                             ctrl.beta ? ctrl.beta + t0 * v_heads : nullptr,
                             ctrl.rings[r],
                             ctrl.y + t0 * ch,
                             ctrl.qk + t0 * qkr,
                             ctrl.g ? ctrl.g + t0 * v_heads : nullptr,
                             ctrl.b ? ctrl.b + t0 * v_heads : nullptr,
                             ONE ? 1u : ctrl.len[r],
                             ctrl.cur[r]};
  ssm_prep_body<ONE>(run, k_heads, v_heads, conv_w, dt, a, eps, slots);
}

// Fused 4-tap dilation-1 conv + Q/K L2 norm for arbitrary n_tok (prefill: Q/K written directly to qk, never round-
// tripped through y; V written to y). Ring history updated separately via conv_hist_fixed_runs_kernel<3, N>.
template <uint32_t N>
__global__ __launch_bounds__(kHead) void ssm_prep_long_runs_kernel(SsmPrepBatch<N> b, uint32_t k_heads,
                                                                   uint32_t v_heads, const float* __restrict__ conv_w,
                                                                   float eps) {
  __shared__ float lds[kHead];
  constexpr uint32_t TAPS = 4, H = TAPS - 1;
  const uint32_t hh = blockIdx.x, j = threadIdx.x;
  const uint64_t c = (uint64_t) hh * kHead + j;
  const uint64_t ch = (2ull * k_heads + v_heads) * kHead;
  const Q4xSsmPrepRun& run = b.r[blockIdx.z];
  const float* hist = run.ring + (uint64_t) run.cur * H * ch;
  float wk[TAPS];
#pragma unroll
  for (int k = 0; k < (int) TAPS; k++) wk[k] = conv_w[c * TAPS + k];
  const bool is_qk = hh < 2u * k_heads;
  for (uint32_t t0 = blockIdx.y * kConvRun; t0 < run.n_tok; t0 += gridDim.y * kConvRun) {
    float win[kConvRun + H];
#pragma unroll
    for (uint32_t k = 0; k < H; k++) {
      const int64_t p = (int64_t) t0 - (int64_t) H + (int64_t) k;
      win[k] = p < 0 ? hist[(uint64_t) (p + H) * ch + c] : run.x[(uint64_t) p * ch + c];
    }
#pragma unroll
    for (uint32_t u = 0; u < kConvRun; u++)
      win[H + u] = t0 + u < run.n_tok ? run.x[(uint64_t) (t0 + u) * ch + c] : 0.0f;
#pragma unroll
    for (uint32_t u = 0; u < kConvRun; u++) {
      if (t0 + u >= run.n_tok) break;
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < (int) TAPS; k++) sum += win[u + k] * wk[k];
      const float cv = silu(sum);
      if (is_qk) {
        const float r = 1.0f / sqrtf(block_sum<kHead>(cv * cv, lds) / (float) kHead + eps / (float) kHead);
        run.qk[((uint64_t) (t0 + u) * 2 * k_heads + hh) * kHead + j] = cv * r * (1.0f / sqrtf((float) kHead));
      } else {
        run.y[(uint64_t) (t0 + u) * ch + c] = cv;
      }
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
// a head's columns over kDeltaSplit = 8 single-wave blocks (32 threads/block -> zero __syncthreads() across n_tok,
// 256 blocks across 40 CUs, coalesced float4 q/k loads and ds_read_b128 LDS reads)
constexpr int kDeltaSplit = 8;
__device__ inline uint32_t qk_at(uint32_t i) { return i + (i >= (uint32_t) kHalfRows); }
// Coalesced intra-wave ring load/store: each 32-lane wave owns 16 consecutive columns (2 lanes/col: half 0 = rows
// 0..63, half 1 = rows 64..127). Staging 8 columns x 32 rows at a time in per-wave LDS [8][36] (36 = 32+4 -> 16B
// aligned, 0 bank conflicts on float4) turns 256B-strided loads/stores into 100%-coalesced 128B transactions with
// zero __syncthreads() and compile-time constant indexing into s[64] (zero VGPR spills).
constexpr int kRingPad = 36;
static_assert(kRingPad % 4 == 0, "kRingPad must keep every row 16-byte aligned for float4 LDS ops");
__device__ __attribute__((always_inline)) inline void ring_load_32(const float* __restrict__ wave_base,
                                                                   float lds_w[8][kRingPad], uint32_t lane,
                                                                   int half_off, float* dst32) {
#pragma unroll
  for (int grp = 0; grp < 2; grp++) {
#pragma unroll
    for (int hside = 0; hside < 2; hside++) {
      const uint32_t rbase = (uint32_t) (hside * kHalfRows + half_off);
#pragma unroll
      for (int c = 0; c < 8; c++)
        lds_w[c][lane] = wave_base[(uint64_t) (grp * 8 + c) * kHead + rbase + lane];
      osmos_wave_barrier();
      if ((int) (lane >> 4) == grp && (int) (lane & 1u) == hside) {
        const float4* src4 = (const float4*) lds_w[(lane >> 1) & 7u];
#pragma unroll
        for (int q = 0; q < 8; q++) {
          const float4 v4 = src4[q];
          dst32[4 * q + 0] = v4.x, dst32[4 * q + 1] = v4.y;
          dst32[4 * q + 2] = v4.z, dst32[4 * q + 3] = v4.w;
        }
      }
      osmos_wave_barrier();
    }
  }
}

__device__ __attribute__((always_inline)) inline void ring_store_32(float* __restrict__ wave_base,
                                                                    float lds_w[8][kRingPad], uint32_t lane,
                                                                    int half_off, const float* src32) {
#pragma unroll
  for (int grp = 0; grp < 2; grp++) {
#pragma unroll
    for (int hside = 0; hside < 2; hside++) {
      const uint32_t rbase = (uint32_t) (hside * kHalfRows + half_off);
      if ((int) (lane >> 4) == grp && (int) (lane & 1u) == hside) {
        float4* dst4 = (float4*) lds_w[(lane >> 1) & 7u];
#pragma unroll
        for (int q = 0; q < 8; q++)
          dst4[q] = float4{src32[4 * q + 0], src32[4 * q + 1], src32[4 * q + 2], src32[4 * q + 3]};
      }
      osmos_wave_barrier();
#pragma unroll
      for (int c = 0; c < 8; c++)
        wave_base[(uint64_t) (grp * 8 + c) * kHead + rbase + lane] = lds_w[c][lane];
      osmos_wave_barrier();
    }
  }
}

// SPLIT blocks a head (blockIdx.y its share of the columns): a column's sums its own, whatever the block - the same
// bits at any SPLIT; when NORM is true (SPLIT == 1), fuses gated RMS norm + optional x16 side output in the epilogue
// matching delta_body<1> + block_sum<128> gated_norm_kernel bit-for-bit.
template <int SPLIT, bool NORM = false>
__device__ __attribute__((always_inline)) inline void delta_body(
    const float* __restrict__ qkv, const float* __restrict__ qk, const float* __restrict__ g,
    const float* __restrict__ b, uint32_t n_tok, uint32_t k_heads, uint32_t v_heads, float* __restrict__ ring,
    uint32_t slots, uint32_t cur, uint32_t keep, float* __restrict__ out, const float* __restrict__ z = nullptr,
    float eps = 0.0f, const float* __restrict__ norm_w = nullptr, Q4xX16 side = {}, uint32_t run_row0 = 0) {
  constexpr uint32_t kCols = kHead / SPLIT, kThreadsHere = 2 * kCols, kWaves = kThreadsHere / 32;
  __shared__ float qs[2][kQkLds], ks[2][kQkLds], nlds[NORM ? kHead : 1];
  __shared__ __attribute__((aligned(16))) float lds_s[kWaves][8][kRingPad];
  const uint32_t h = blockIdx.x, j = blockIdx.y * kCols + (threadIdx.x >> 1), half = threadIdx.x & 1, kg = h % k_heads;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r0 = half * kHalfRows, l0 = qk_at(r0);
  const uint64_t ch = 2ull * k_heads * kHead + (uint64_t) v_heads * kHead, qkr = 2ull * k_heads * kHead;
  const uint64_t slot = (uint64_t) v_heads * kHead * kHead;
  const uint64_t wave_col0 = ((uint64_t) h * kHead + blockIdx.y * kCols + wave * 16u) * kHead;
  float s[kHalfRows];
  ring_load_32(ring + (uint64_t) cur * slot + wave_col0, lds_s[wave], lane, 0, s);
  ring_load_32(ring + (uint64_t) cur * slot + wave_col0, lds_s[wave], lane, 32, s + 32);
  const float scale = 1.0f / sqrtf((float) kHead);
  const float nw = (NORM && !half) ? norm_w[j] : 0.0f;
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
    for (int g8 = 0; g8 < kHalfRows; g8 += 8) {
#pragma unroll
      for (int k = 0; k < 8; k++) s[g8 + k] *= decay, part += s[g8 + k] * kb[g8 + k];
      osmos_wave_barrier();
    }
    const float other = __shfl_xor(part, 1, 32);
    const float dot = half ? other + part : part + other;  // low + high in both threads
    const float delta = (v - dot) * beta;
    float po = 0;
#pragma unroll
    for (int g8 = 0; g8 < kHalfRows; g8 += 8) {
#pragma unroll
      for (int k = 0; k < 8; k++) s[g8 + k] += kb[g8 + k] * delta, po += s[g8 + k] * qb[g8 + k];
      osmos_wave_barrier();
    }
    const float oo = __shfl_xor(po, 1, 32);
    const float out_v = (po + oo) * scale;
    if constexpr (NORM) {
      if (!half) nlds[j] = out_v * out_v;
      __syncthreads();
      if (threadIdx.x < 32) {
        float u = (nlds[threadIdx.x] + nlds[threadIdx.x + 64]) + (nlds[threadIdx.x + 32] + nlds[threadIdx.x + 96]);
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
        const float yv = out_v * r * nw * sigmoid(z[at]);
        out[at] = yv;
        if (side.x16)
          mm::x16_put((_Float16*) side.x16, side.row0 + run_row0 + t, h * kHead + j, side.cols, yv, side.overflow);
      }
    } else {
      if (!half) out[((uint64_t) t * v_heads + h) * kHead + j] = out_v;
      osmos_wave_barrier();
    }
    if (t >= n_tok - keep) {
      float* to_wave = ring + (((uint64_t) cur + 1 + t) % slots) * slot + wave_col0;
      ring_store_32(to_wave, lds_s[wave], lane, 0, s);
      ring_store_32(to_wave, lds_s[wave], lane, 32, s + 32);
    }
  }
}

// Single-wave SPLIT=8 delta body (32 threads = 1 wave/block -> ZERO __syncthreads() across n_tok, 256 blocks across
// 40 CUs, bank-conflict-free +4 padded float4 LDS halves, split hot/keep loops). Exact same s[0..63] + s[64..127]
// sums (0-ULP).
__device__ __attribute__((always_inline)) inline void delta_split8_body(
    const float* __restrict__ qkv, const float* __restrict__ qk, const float* __restrict__ g,
    const float* __restrict__ b, uint32_t n_tok, uint32_t k_heads, uint32_t v_heads, float* __restrict__ ring,
    uint32_t slots, uint32_t cur, uint32_t keep, float* __restrict__ out) {
  // +4 float pad between low [0..63] and high [68..131] halves removes the 2-way LDS bank conflict between even/odd lanes.
  __shared__ __attribute__((aligned(16))) float qs[kHead + 4];
  __shared__ __attribute__((aligned(16))) float ks[kHead + 4];
  __shared__ __attribute__((aligned(16))) float lds_s[8][kRingPad];
  const uint32_t h = blockIdx.x, lane = threadIdx.x;
  const uint32_t j = blockIdx.y * 16u + (lane >> 1), half = lane & 1u, kg = h % k_heads;
  const uint32_t r0 = half * (kHalfRows + 4u);
  const uint32_t qk_dst = lane * 4u + (lane >= 16u ? 4u : 0u);
  const uint64_t ch = 2ull * k_heads * kHead + (uint64_t) v_heads * kHead, qkr = 2ull * k_heads * kHead;
  const uint64_t slot = (uint64_t) v_heads * kHead * kHead;
  const uint64_t wave_col0 = ((uint64_t) h * kHead + blockIdx.y * 16u) * kHead;
  float s[kHalfRows];
  ring_load_32(ring + (uint64_t) cur * slot + wave_col0, lds_s, lane, 0, s);
  ring_load_32(ring + (uint64_t) cur * slot + wave_col0, lds_s, lane, 32, s + 32);
  const float scale = 1.0f / sqrtf((float) kHead);
  auto load = [&](uint32_t t, float4* qv, float4* kv, float* vv, float* gg, float* bb) {
    *qv = *(const float4*) (qk + t * qkr + (uint64_t) kg * kHead + lane * 4u);
    *kv = *(const float4*) (qk + t * qkr + (uint64_t) (k_heads + kg) * kHead + lane * 4u);
    *vv = qkv[t * ch + 2ull * k_heads * kHead + (uint64_t) h * kHead + j];
    *gg = g[(uint64_t) t * v_heads + h], *bb = b[(uint64_t) t * v_heads + h];
  };
  float4 nq, nk;
  float nv, ng, nb;
  load(0, &nq, &nk, &nv, &ng, &nb);
  const float *qb = qs + r0, *kb = ks + r0;
  if constexpr (osmos_cuda) {
    const uint32_t hot_end = n_tok > keep ? n_tok - keep : 0u;
    // On CUDA: read ks directly from bank-conflict-free SMEM in pass 2 (saves 64 regs of kv[16]) and use a single
    // loop so s[64] stays 100% in registers with 0 stack spills (exact same s[0..63] + s[64..127] sums -> 0-ULP).
    for (uint32_t t = 0; t < n_tok; t++) {
      *(float4*) (qs + qk_dst) = nq;
      *(float4*) (ks + qk_dst) = nk;
      const float v = nv, decay = expf(ng), beta = nb;
      if (t + 1 < n_tok) load(t + 1, &nq, &nk, &nv, &ng, &nb);
      osmos_wave_barrier();
      float part = 0;
#pragma unroll
      for (int g8 = 0; g8 < kHalfRows; g8 += 8) {
        const float4 k0 = *(const float4*) (kb + g8), k1 = *(const float4*) (kb + g8 + 4);
        s[g8 + 0] *= decay, part += s[g8 + 0] * k0.x;
        s[g8 + 1] *= decay, part += s[g8 + 1] * k0.y;
        s[g8 + 2] *= decay, part += s[g8 + 2] * k0.z;
        s[g8 + 3] *= decay, part += s[g8 + 3] * k0.w;
        s[g8 + 4] *= decay, part += s[g8 + 4] * k1.x;
        s[g8 + 5] *= decay, part += s[g8 + 5] * k1.y;
        s[g8 + 6] *= decay, part += s[g8 + 6] * k1.z;
        s[g8 + 7] *= decay, part += s[g8 + 7] * k1.w;
      }
      const float other = __shfl_xor(part, 1, 32);
      const float dot = half ? other + part : part + other;
      const float delta = (v - dot) * beta;
      float po = 0;
#pragma unroll
      for (int g8 = 0; g8 < kHalfRows; g8 += 8) {
        const float4 k0 = *(const float4*) (kb + g8), k1 = *(const float4*) (kb + g8 + 4);
        const float4 q0 = *(const float4*) (qb + g8), q1 = *(const float4*) (qb + g8 + 4);
        s[g8 + 0] += k0.x * delta, po += s[g8 + 0] * q0.x;
        s[g8 + 1] += k0.y * delta, po += s[g8 + 1] * q0.y;
        s[g8 + 2] += k0.z * delta, po += s[g8 + 2] * q0.z;
        s[g8 + 3] += k0.w * delta, po += s[g8 + 3] * q0.w;
        s[g8 + 4] += k1.x * delta, po += s[g8 + 4] * q1.x;
        s[g8 + 5] += k1.y * delta, po += s[g8 + 5] * q1.y;
        s[g8 + 6] += k1.z * delta, po += s[g8 + 6] * q1.z;
        s[g8 + 7] += k1.w * delta, po += s[g8 + 7] * q1.w;
      }
      const float oo = __shfl_xor(po, 1, 32);
      if (!half) out[((uint64_t) t * v_heads + h) * kHead + j] = (po + oo) * scale;
      osmos_wave_barrier();
      if (t >= hot_end) {
        float* to_wave = ring + (((uint64_t) cur + 1 + t) % slots) * slot + wave_col0;
        ring_store_32(to_wave, lds_s, lane, 0, s);
        ring_store_32(to_wave, lds_s, lane, 32, s + 32);
      }
    }
    return;
  }
  auto step = [&](uint32_t t, auto do_store) {
    *(float4*) (qs + qk_dst) = nq;
    *(float4*) (ks + qk_dst) = nk;
    const float v = nv, decay = expf(ng), beta = nb;
    if (t + 1 < n_tok) load(t + 1, &nq, &nk, &nv, &ng, &nb);
    osmos_wave_barrier();
    // Separate decay into an SGPR copy (wave-uniform) + VGPR copy so RDNA3 VOPD v_dual_mul_f32 pairs even/odd
    // s[i]*decay without a single-VGPR port conflict (0-ULP identical under -ffp-contract=off).
    const float dec_s = __builtin_bit_cast(float, osmos_readfirstlane(__builtin_bit_cast(int, decay)));
    float dec_v = decay;
    osmos_keep(dec_v);
    float4 kv[kHalfRows / 4];
    float part = 0;
#pragma unroll
    for (int g8 = 0; g8 < kHalfRows; g8 += 8) {
      const float4 k0 = *(const float4*) (kb + g8), k1 = *(const float4*) (kb + g8 + 4);
      kv[g8 >> 2] = k0, kv[(g8 >> 2) + 1] = k1;
      const float s0 = s[g8 + 0] * dec_s, s1 = s[g8 + 1] * dec_v;
      const float s2 = s[g8 + 2] * dec_s, s3 = s[g8 + 3] * dec_v;
      const float s4 = s[g8 + 4] * dec_s, s5 = s[g8 + 5] * dec_v;
      const float s6 = s[g8 + 6] * dec_s, s7 = s[g8 + 7] * dec_v;
      s[g8 + 0] = s0, s[g8 + 1] = s1, s[g8 + 2] = s2, s[g8 + 3] = s3;
      s[g8 + 4] = s4, s[g8 + 5] = s5, s[g8 + 6] = s6, s[g8 + 7] = s7;
      const float p0 = s0 * k0.x, p1 = s1 * k0.y, p2 = s2 * k0.z, p3 = s3 * k0.w;
      const float p4 = s4 * k1.x, p5 = s5 * k1.y, p6 = s6 * k1.z, p7 = s7 * k1.w;
      part = part + p0, part = part + p1, part = part + p2, part = part + p3;
      part = part + p4, part = part + p5, part = part + p6, part = part + p7;
    }
    const float other = __shfl_xor(part, 1, 32);
    const float dot = half ? other + part : part + other;
    const float delta0 = (v - dot) * beta;
    float delta1 = delta0;
    osmos_keep(delta1);
    float po = 0;
#pragma unroll
    for (int g8 = 0; g8 < kHalfRows; g8 += 8) {
      const float4 k0 = kv[g8 >> 2], k1 = kv[(g8 >> 2) + 1];
      const float4 q0 = *(const float4*) (qb + g8), q1 = *(const float4*) (qb + g8 + 4);
      const float d0 = k0.x * delta0, d1 = k0.y * delta1, d2 = k0.z * delta0, d3 = k0.w * delta1;
      const float d4 = k1.x * delta0, d5 = k1.y * delta1, d6 = k1.z * delta0, d7 = k1.w * delta1;
      const float s0 = s[g8 + 0] + d0, s1 = s[g8 + 1] + d1, s2 = s[g8 + 2] + d2, s3 = s[g8 + 3] + d3;
      const float s4 = s[g8 + 4] + d4, s5 = s[g8 + 5] + d5, s6 = s[g8 + 6] + d6, s7 = s[g8 + 7] + d7;
      s[g8 + 0] = s0, s[g8 + 1] = s1, s[g8 + 2] = s2, s[g8 + 3] = s3;
      s[g8 + 4] = s4, s[g8 + 5] = s5, s[g8 + 6] = s6, s[g8 + 7] = s7;
      const float r0 = s0 * q0.x, r1 = s1 * q0.y, r2 = s2 * q0.z, r3 = s3 * q0.w;
      const float r4 = s4 * q1.x, r5 = s5 * q1.y, r6 = s6 * q1.z, r7 = s7 * q1.w;
      po = po + r0, po = po + r1, po = po + r2, po = po + r3;
      po = po + r4, po = po + r5, po = po + r6, po = po + r7;
    }
    const float oo = __shfl_xor(po, 1, 32);
    if (!half) out[((uint64_t) t * v_heads + h) * kHead + j] = (po + oo) * scale;
    osmos_wave_barrier();
    if constexpr (decltype(do_store)::value) {
      float* to_wave = ring + (((uint64_t) cur + 1 + t) % slots) * slot + wave_col0;
      ring_store_32(to_wave, lds_s, lane, 0, s);
      ring_store_32(to_wave, lds_s, lane, 32, s + 32);
    }
  };
  const uint32_t hot_end = n_tok > keep ? n_tok - keep : 0u;
  for (uint32_t t = 0; t < hot_end; t++) step(t, std::false_type{});
  for (uint32_t t = hot_end; t < n_tok; t++) step(t, std::true_type{});
}

// batched delta_kernel across N independent runs (blockIdx.z the run): bit-exact with delta_kernel at any SPLIT
template <int SPLIT, uint32_t N>
__global__ __launch_bounds__(2 * kHead / SPLIT) void delta_runs_kernel(DeltaBatch<N> db, uint32_t k_heads,
                                                                       uint32_t v_heads, uint32_t slots) {
  const Q4xDeltaRun& run = db.r[blockIdx.z];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  if constexpr (SPLIT == 8)
    delta_split8_body(run.qkv, run.qk, run.g, run.b, run.n_tok, k_heads, v_heads, run.ring, slots, run.cur, keep,
                      run.out);
  else
    delta_body<SPLIT>(run.qkv, run.qk, run.g, run.b, run.n_tok, k_heads, v_heads, run.ring, slots, run.cur, keep,
                      run.out);
}

// fused SPLIT=1 delta rule + gated RMS norm + optional x16 side output: delegates directly to delta_body<1, true>
template <uint32_t N>
__global__ __launch_bounds__(2 * kHead) void delta_norm_runs_kernel(DeltaNormBatch<N> db, uint32_t k_heads,
                                                                    uint32_t v_heads, float eps, uint32_t slots,
                                                                    const float* __restrict__ norm_w, Q4xX16 side) {
  const Q4xDeltaNormRun& run = db.r[blockIdx.z];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  delta_body<1, true>(run.qkv, run.qk, run.g, run.b, run.n_tok, k_heads, v_heads, run.ring, slots, run.cur, keep,
                      run.out, run.z, eps, norm_w, side, run.row0);
}

__global__ __launch_bounds__(2 * kHead) void delta_norm_ctrl_kernel(Q4xDeltaFusedCtrl ctrl, uint32_t k_heads,
                                                                    uint32_t v_heads, float eps, uint32_t slots,
                                                                    const float* __restrict__ norm_w, Q4xX16 side) {
  const uint32_t r = blockIdx.z;
  const uint64_t t0 = ctrl.off[r];
  const uint32_t n_tok = ctrl.len[r], cur = ctrl.cur[r];
  const uint32_t keep = n_tok < slots ? n_tok : slots;
  const uint64_t ch = (2ull * k_heads + v_heads) * kHead, qkr = 2ull * k_heads * kHead, in = (uint64_t) v_heads * kHead;
  delta_body<1, true>(ctrl.qkv + t0 * ch, ctrl.qk + t0 * qkr, ctrl.g + t0 * v_heads, ctrl.b + t0 * v_heads, n_tok,
                      k_heads, v_heads, ctrl.rings[r], slots, cur, keep, ctrl.out + t0 * in, ctrl.z + t0 * in, eps,
                      norm_w, side, (uint32_t) t0);
}

__global__ __launch_bounds__(2 * kHead / kDeltaSplit) void delta_split8_ctrl_kernel(Q4xDeltaFusedCtrl ctrl,
                                                                                    uint32_t k_heads, uint32_t v_heads,
                                                                                    uint32_t slots) {
  const uint32_t r = blockIdx.z;
  const uint64_t t0 = ctrl.off[r];
  const uint32_t n_tok = ctrl.len[r], cur = ctrl.cur[r];
  const uint32_t keep = n_tok < slots ? n_tok : slots;
  const uint64_t ch = (2ull * k_heads + v_heads) * kHead, qkr = 2ull * k_heads * kHead, in = (uint64_t) v_heads * kHead;
  delta_split8_body(ctrl.qkv + t0 * ch, ctrl.qk + t0 * qkr, ctrl.g + t0 * v_heads, ctrl.b + t0 * v_heads, n_tok,
                    k_heads, v_heads, ctrl.rings[r], slots, cur, keep, ctrl.out + t0 * in);
}

template <uint32_t N>
bool launch_ssm_prep_n(const Q4xSsmPrepRun* runs, uint32_t m, uint32_t k_heads, uint32_t v_heads, const float* conv_w,
                       const float* dt, const float* a, float eps, uint32_t slots, hipStream_t s) {
  SsmPrepBatch<N> b{};
  bool all_one = true;
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok != 1) all_one = false;
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
  }
  if (max_tok <= kConvRun) {
    const dim3 g(2u * k_heads + v_heads, m);
    if (all_one)
      ssm_prep_runs_kernel<true, N><<<g, kHead, 0, s>>>(b, k_heads, v_heads, conv_w, dt, a, eps, slots);
    else
      ssm_prep_runs_kernel<false, N><<<g, kHead, 0, s>>>(b, k_heads, v_heads, conv_w, dt, a, eps, slots);
    return ok();
  }
  const uint32_t chunks = (uint32_t) (((uint64_t) max_tok + kConvRun - 1) / kConvRun);
  ssm_prep_long_runs_kernel<N><<<dim3(2u * k_heads + v_heads, launches::grid_y(chunks), m), kHead, 0, s>>>(
      b, k_heads, v_heads, conv_w, eps);
  if (!ok()) return false;
  ConvBatch<N> cb{};
  for (uint32_t i = 0; i < m; i++) cb.r[i] = {runs[i].x, runs[i].ring, runs[i].y, runs[i].n_tok, runs[i].cur};
  const uint32_t ch = (2u * k_heads + v_heads) * kHead;
  conv_hist_fixed_runs_kernel<3, N><<<dim3(grid(ch), m), kThreads, 0, s>>>(cb, ch, slots);
  if (!ok()) return false;
  if (dt) {
    for (uint32_t i = 0; i < m; i++) {
      const uint64_t work = (uint64_t) runs[i].n_tok * v_heads;
      if (!launches::grid_ok(work)) return false;
      gates_kernel<<<grid(work), kThreads, 0, s>>>(runs[i].alpha, runs[i].beta, dt, a, runs[i].n_tok, v_heads,
                                                   runs[i].g, runs[i].b);
      if (!ok()) return false;
    }
  }
  return true;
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
    if constexpr (!osmos_cuda || N <= 8) {
      uint32_t max_tok = 0;
      for (uint32_t i = 0; i < m; i++)
        if (runs[i].n_tok > max_tok) max_tok = runs[i].n_tok;
      // Multi-token verify/prefill: single-wave 0-barrier SPLIT=8 (VOPD dual-issue on HIP, 256*m CTAs) + coalesced
      // gated_norm beats SPLIT=1 8-wave delta_norm (3 __syncthreads()/token) at strict 0-ULP parity.
      if (max_tok >= 2u && (!osmos_cuda || (uint64_t) m * v_heads <= 64u)) {
        DeltaBatch<N> db{};
        for (uint32_t i = 0; i < m; i++)
          db.r[i] = {runs[i].qkv, runs[i].g, runs[i].b, runs[i].qk, runs[i].ring, runs[i].out, runs[i].n_tok, runs[i].cur};
        delta_runs_kernel<kDeltaSplit, N><<<dim3(v_heads, kDeltaSplit, m), 2 * kHead / kDeltaSplit, 0, s>>>(
            db, k_heads, v_heads, slots);
        if (!ok()) return false;
        const uint64_t stride_el = (uint64_t) v_heads * kHead;
        bool contig = m > 1u;
        uint32_t total_tok = runs[0].n_tok;
        for (uint32_t i = 1; contig && i < m; i++) {
          if (runs[i].out != runs[0].out + (uint64_t) total_tok * stride_el ||
              runs[i].z != runs[0].z + (uint64_t) total_tok * stride_el ||
              (side.x16 && runs[i].row0 != runs[0].row0 + total_tok))
            contig = false;
          else
            total_tok += runs[i].n_tok;
        }
        if (contig) {
          Q4xX16 rside = side;
          if (rside.x16) rside.row0 = side.row0 + runs[0].row0;
          return q4x_gated_norm(runs[0].out, norm_w, runs[0].z, total_tok, v_heads, kHead, eps, runs[0].out,
                                rside.x16 ? &rside : nullptr, (void*) s);
        }
        for (uint32_t i = 0; i < m; i++) {
          Q4xX16 rside = side;
          if (rside.x16) rside.row0 = side.row0 + runs[i].row0;
          if (!q4x_gated_norm(runs[i].out, norm_w, runs[i].z, runs[i].n_tok, v_heads, kHead, eps, runs[i].out,
                              rside.x16 ? &rside : nullptr, (void*) s))
            return false;
        }
        return true;
      }
    }
    DeltaNormBatch<N> b{};
    for (uint32_t i = 0; i < m; i++) b.r[i] = runs[i];
    delta_norm_runs_kernel<N><<<dim3(v_heads, 1, m), 2 * kHead, 0, s>>>(b, k_heads, v_heads, eps, slots, norm_w, side);
    return ok();
  }
  DeltaBatch<N> b{};
  for (uint32_t i = 0; i < m; i++)
    b.r[i] = {runs[i].qkv, runs[i].g, runs[i].b, runs[i].qk, runs[i].ring, runs[i].out, runs[i].n_tok, runs[i].cur};
  if constexpr (osmos_cuda && N >= 4) {
    if (m >= 4) {
      delta_runs_kernel<1, N><<<dim3(v_heads, 1, m), 2 * kHead, 0, s>>>(b, k_heads, v_heads, slots);
      return ok();
    }
  }
  if constexpr (!osmos_cuda || N <= 8) {
    delta_runs_kernel<kDeltaSplit, N><<<dim3(v_heads, kDeltaSplit, m), 2 * kHead / kDeltaSplit, 0, s>>>(
        b, k_heads, v_heads, slots);
    return ok();
  }
  return false;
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
  if (all_one) {
    if (taps == 4 && dilation == 1)
      conv1_runs_kernel<4, N><<<dim3(grid(ch), m), kThreads, 0, s>>>(b, ch, w, slots);
    else
      conv1_dil_runs_kernel<N><<<dim3(grid(ch), m), kThreads, 0, s>>>(b, ch, taps, dilation, w, slots);
    return ok();
  }
  const uint32_t h = (taps - 1) * dilation;
  const uint32_t cr_y = launches::grid_y((uint32_t) (((uint64_t) max_tok + kConvRun - 1) / kConvRun));
  if constexpr (N == 1) {
    if (taps == 4 && dilation == 1) {
      conv_run_kernel<4><<<dim3(grid(ch), cr_y), kThreads, 0, s>>>(
          b.r[0].x, b.r[0].n_tok, ch, w, b.r[0].ring + (uint64_t) b.r[0].cur * h * ch, b.r[0].y);
    } else {
      const uint64_t work = (uint64_t) b.r[0].n_tok * ch;
      if (!launches::grid_ok(work)) return false;
      conv_kernel<<<grid(work), kThreads, 0, s>>>(b.r[0].x, b.r[0].n_tok, ch, taps, dilation, w,
                                                  b.r[0].ring + (uint64_t) b.r[0].cur * h * ch, b.r[0].y);
    }
    if (!ok()) return false;
    const uint32_t k = b.r[0].n_tok < slots ? b.r[0].n_tok : slots;
    if (h == 3)
      conv_hist_fixed_kernel<3><<<grid(ch), kThreads, 0, s>>>(b.r[0].x, b.r[0].n_tok, ch, b.r[0].ring, slots, b.r[0].cur, k);
    else
      conv_hist_kernel<<<grid(ch), kThreads, 0, s>>>(b.r[0].x, b.r[0].n_tok, ch, h, b.r[0].ring, slots, b.r[0].cur, k);
    return ok();
  } else {
    if (taps == 4 && dilation == 1) {
      conv_run_runs_kernel<4, N><<<dim3(grid(ch), cr_y, m), kThreads, 0, s>>>(b, ch, w);
    } else {
      const uint64_t work = (uint64_t) max_tok * ch;
      if (!launches::grid_ok(work)) return false;
      conv_runs_kernel<N><<<dim3(grid(work), m), kThreads, 0, s>>>(b, ch, taps, dilation, w);
    }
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
  if constexpr (osmos_cuda && N >= 4) {
    if (m >= 4) {
      delta_runs_kernel<1, N><<<dim3(v_heads, 1, m), 2 * kHead, 0, s>>>(b, k_heads, v_heads, slots);
      return ok();
    }
  }
  if constexpr (!osmos_cuda || N <= 8) {
    delta_runs_kernel<kDeltaSplit, N><<<dim3(v_heads, kDeltaSplit, m), 2 * kHead / kDeltaSplit, 0, s>>>(
        b, k_heads, v_heads, slots);
    return ok();
  }
  return false;
}

// 2-token packed gated_norm: coalesces x16 side writes into 64-byte full-line bursts (eliminating partial-line 32B
// RMWs) and hides token 1 DRAM loads under token 0's block_sum reduction (0-ULP identical to gated_norm_kernel).
__global__ __launch_bounds__(kHead) void gated_norm2_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                            const float* __restrict__ z, uint32_t n_tok, float eps,
                                                            float* __restrict__ y, Q4xX16 side) {
  __shared__ float lds[kHead];
  __shared__ __attribute__((aligned(16))) _Float16 lh[2][kHead + 16];
  const uint32_t head = blockIdx.x, tid = threadIdx.x;
  const float wt = w[tid];
  _Float16* x16_dst = (_Float16*) side.x16;
  const uint32_t tile = tid >> 4, sub = (tid >> 3) & 1u, pair = (tid & 7u) * 2u;
  const uint32_t col_off = head * kHead + tile * 16u + pair;
  bool over = false;
  const uint32_t pairs = (n_tok + 1u) >> 1;
  for (uint32_t p = blockIdx.y; p < pairs; p += gridDim.y) {
    const uint32_t t0 = p * 2u, t1 = t0 + 1u;
    const bool has1 = t1 < n_tok;
    const uint64_t at0 = ((uint64_t) t0 * gridDim.x + head) * kHead + tid;
    const uint64_t at1 = ((uint64_t) t1 * gridDim.x + head) * kHead + tid;
    const float v0 = x[at0], z0 = z[at0];
    float v1 = 0.0f, z1 = 0.0f;
    if (has1) v1 = x[at1], z1 = z[at1];
    const float r0 = 1.0f / sqrtf(block_sum<kHead>(v0 * v0, lds) / (float) kHead + eps);
    const float yv0 = v0 * r0 * wt * sigmoid(z0);
    if (y) y[at0] = yv0;
    over |= !(fabsf(yv0) <= mm::kF16Max);
    float k0 = yv0;
    osmos_keep(k0);
    lh[0][tid] = (_Float16) k0;
    if (has1) {
      const float r1 = 1.0f / sqrtf(block_sum<kHead>(v1 * v1, lds) / (float) kHead + eps);
      const float yv1 = v1 * r1 * wt * sigmoid(z1);
      if (y) y[at1] = yv1;
      over |= !(fabsf(yv1) <= mm::kF16Max);
      float k1 = yv1;
      osmos_keep(k1);
      lh[1][tid] = (_Float16) k1;
    }
    __syncthreads();
    if (!sub || has1) {
      *(uint32_t*) (x16_dst + mm::x16_at(side.row0 + t0 + sub, col_off, side.cols)) =
          *(const uint32_t*) &lh[sub][tile * 16u + pair];
    }
    if (p + gridDim.y < pairs) __syncthreads();
  }
  if (over) atomicOr(side.overflow, 1);
}

// a block a (head, token): x normed by its own sum of squares, weighted, gated by sigmoid(z)
__global__ __launch_bounds__(kHead) void gated_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                           const float* __restrict__ z, uint32_t n_tok, float eps,
                                                           float* __restrict__ y, Q4xX16 side) {
  __shared__ float lds[kHead];
  const uint32_t col = blockIdx.x * kHead + threadIdx.x;
  const bool direct = side.cols == (uint64_t) gridDim.x * kHead;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t at = ((uint64_t) t * gridDim.x + blockIdx.x) * kHead + threadIdx.x;
    const float v = x[at];
    const float r = 1.0f / sqrtf(block_sum<kHead>(v * v, lds) / (float) kHead + eps);
    const float yv = v * r * w[threadIdx.x] * sigmoid(z[at]);
    if (y) y[at] = yv;
    if (direct)
      x16_side_rc(side, t, col, yv);
    else
      x16_side(side, at, yv);
  }
}

template <typename Fn>
bool dispatch_runs(uint32_t n_runs, Fn fn) {
  for (uint32_t r0 = 0; r0 < n_runs; r0 += Q4X_SSM_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < Q4X_SSM_RUNS_MAX ? n_runs - r0 : Q4X_SSM_RUNS_MAX;
    const bool ok_l = m == 1   ? fn(std::integral_constant<uint32_t, 1>{}, r0, m)
                      : m <= 8 ? fn(std::integral_constant<uint32_t, 8>{}, r0, m)
                               : fn(std::integral_constant<uint32_t, Q4X_SSM_RUNS_MAX>{}, r0, m);
    if (!ok_l) return false;
  }
  return true;
}

}  // namespace

extern "C" bool q4x_conv_runs(const Q4xConvRun* runs, uint32_t n_runs, uint32_t ch, uint32_t taps, uint32_t dilation,
                              const float* w, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !w || !ch || taps < 2 || taps > kMaxTaps || !dilation || dilation > kMaxTaps || !slots)
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].x || !runs[i].ring || !runs[i].y || !runs[i].n_tok || runs[i].cur >= slots) return false;
  const hipStream_t s = st(stream);
  return dispatch_runs(n_runs, [&](auto tag, uint32_t r0, uint32_t m) {
    return launch_conv_n<decltype(tag)::value>(runs + r0, m, ch, taps, dilation, w, slots, s);
  });
}

extern "C" bool q4x_conv(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t dilation,
                         const float* w, float* ring, uint32_t slots, uint32_t cur, float* y, void* stream) {
  const Q4xConvRun run = {x, ring, y, n_tok, cur};
  return q4x_conv_runs(&run, 1, ch, taps, dilation, w, slots, stream);
}

extern "C" bool q4x_ssm_gates(const float* alpha, const float* beta, const float* dt, const float* a, uint32_t n_tok,
                              uint32_t heads, float* g, float* b, void* stream) {
  const uint64_t work = (uint64_t) n_tok * heads;
  if (!alpha || !beta || !dt || !a || !g || !b || !n_tok || !heads || !launches::grid_ok(work)) return false;
  gates_kernel<<<grid(work), kThreads, 0, st(stream)>>>(alpha, beta, dt, a, n_tok, heads, g, b);
  return ok();
}

extern "C" bool q4x_ssm_prep_runs(const Q4xSsmPrepRun* runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads,
                                  uint32_t dim, uint32_t taps, const float* conv_w, const float* dt, const float* a,
                                  float eps, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !k_heads || !v_heads || v_heads % k_heads || dim != kHead || taps != 4 || !conv_w || !slots ||
      !launches::eps_ok(eps) || ((dt != nullptr) != (a != nullptr)) || 2ull * k_heads + v_heads > UINT32_MAX / kHead)
    return false;
  for (uint32_t i = 0; i < n_runs; i++) {
    const Q4xSsmPrepRun& r = runs[i];
    if (!r.x || !r.ring || !r.y || !r.qk || !r.n_tok || r.cur >= slots) return false;
    if (dt && (!r.alpha || !r.beta || !r.g || !r.b)) return false;
  }
  const hipStream_t s = st(stream);
  return dispatch_runs(n_runs, [&](auto tag, uint32_t r0, uint32_t m) {
    return launch_ssm_prep_n<decltype(tag)::value>(runs + r0, m, k_heads, v_heads, conv_w, dt, a, eps, slots, s);
  });
}

extern "C" bool q4x_delta_fused_runs(const Q4xDeltaNormRun* runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads,
                                     uint32_t dim, float eps, uint32_t slots, bool skip_qk, const float* norm_w,
                                     const Q4xX16* side, void* stream) {
  if (!runs || !n_runs || !k_heads || !v_heads || v_heads % k_heads || dim != kHead || !slots ||
      !launches::eps_ok(eps) || !side_ok(side))
    return false;
  if (side && side->x16 && (!norm_w || side->cols != (uint64_t) v_heads * kHead)) return false;
  for (uint32_t i = 0; i < n_runs; i++) {
    const Q4xDeltaNormRun& r = runs[i];
    if (!r.qkv || !r.g || !r.b || !r.qk || !r.ring || !r.out || !r.n_tok || r.cur >= slots) return false;
    if (norm_w && !r.z) return false;
  }
  const hipStream_t s = st(stream);
  const Q4xX16 sd = side_of(side);
  return dispatch_runs(n_runs, [&](auto tag, uint32_t r0, uint32_t m) {
    return launch_delta_norm_n<decltype(tag)::value>(runs + r0, m, k_heads, v_heads, eps, slots, skip_qk, norm_w, sd, s);
  });
}

extern "C" bool q4x_delta_runs(const Q4xDeltaRun* runs, uint32_t n_runs, uint32_t k_heads, uint32_t v_heads,
                               uint32_t dim, float eps, uint32_t slots, void* stream) {
  if (!runs || !n_runs || !k_heads || !v_heads || v_heads % k_heads || dim != kHead || !slots ||
      !launches::eps_ok(eps))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].qkv || !runs[i].g || !runs[i].b || !runs[i].qk || !runs[i].ring || !runs[i].out || !runs[i].n_tok ||
        runs[i].cur >= slots)
      return false;
  const hipStream_t s = st(stream);
  return dispatch_runs(n_runs, [&](auto tag, uint32_t r0, uint32_t m) {
    return launch_delta_n<decltype(tag)::value>(runs + r0, m, k_heads, v_heads, eps, slots, s);
  });
}

extern "C" bool q4x_delta(const float* qkv, const float* g, const float* b, uint32_t n_tok, uint32_t k_heads,
                          uint32_t v_heads, uint32_t dim, float eps, float* qk, float* ring, uint32_t slots, uint32_t cur,
                          float* out, void* stream) {
  const Q4xDeltaRun run = {qkv, g, b, qk, ring, out, n_tok, cur};
  return q4x_delta_runs(&run, 1, k_heads, v_heads, dim, eps, slots, stream);
}

extern "C" bool q4x_gated_norm(const float* x, const float* w, const float* z, uint32_t n_tok, uint32_t heads,
                               uint32_t dim, float eps, float* y, const Q4xX16* side, void* stream) {
  if (!x || !w || !z || (!y && !(side && side->x16)) || !n_tok || !heads || dim != kHead || !launches::eps_ok(eps) ||
      !side_ok(side))
    return false;
  if (side && side->x16 && side->cols == (uint64_t) heads * kHead && (side->row0 & 1u) == 0u &&
      (((uintptr_t) side->x16) & 15u) == 0u && n_tok >= 2u) {
    const uint32_t pairs = (n_tok + 1u) >> 1;
    gated_norm2_kernel<<<dim3(heads, launches::grid_y(pairs)), kHead, 0, st(stream)>>>(x, w, z, n_tok, eps, y, *side);
    return ok();
  }
  gated_norm_kernel<<<dim3(heads, launches::grid_y(n_tok)), kHead, 0, st(stream)>>>(x, w, z, n_tok, eps, y,
                                                                                    side_of(side));
  return ok();
}

extern "C" bool q4x_ssm_prep_ctrl(const Q4xSsmPrepCtrl* ctrl, uint32_t k_heads, uint32_t v_heads, uint32_t dim,
                                  uint32_t taps, const float* conv_w, const float* dt, const float* a, float eps,
                                  uint32_t slots, void* stream) {
  if (!ctrl || !ctrl->n_runs || ctrl->n_runs > launches::kMaxGridY || !ctrl->x || !ctrl->y || !ctrl->qk ||
      !ctrl->rings || !ctrl->off || !ctrl->len || !ctrl->cur || !k_heads || !v_heads || v_heads % k_heads ||
      dim != kHead || taps != 4 || !conv_w || !launches::eps_ok(eps) || !slots ||
      ((dt != nullptr) != (a != nullptr)) || 2ull * k_heads + v_heads > UINT32_MAX / kHead)
    return false;
  if (dt && (!ctrl->alpha || !ctrl->beta || !ctrl->g || !ctrl->b)) return false;
  const hipStream_t s = st(stream);
  const dim3 g(2u * k_heads + v_heads, ctrl->n_runs);
  if (ctrl->all_one)
    ssm_prep_ctrl_kernel<true><<<g, kHead, 0, s>>>(*ctrl, k_heads, v_heads, conv_w, dt, a, eps, slots);
  else
    ssm_prep_ctrl_kernel<false><<<g, kHead, 0, s>>>(*ctrl, k_heads, v_heads, conv_w, dt, a, eps, slots);
  return ok();
}

extern "C" bool q4x_delta_fused_ctrl(const Q4xDeltaFusedCtrl* ctrl, uint32_t k_heads, uint32_t v_heads, uint32_t dim,
                                     float eps, uint32_t slots, const float* norm_w, const Q4xX16* side, void* stream) {
  if (!ctrl || !ctrl->n_runs || ctrl->n_runs > launches::kMaxGridY || !ctrl->n_tok || !ctrl->max_len || !ctrl->qkv ||
      !ctrl->g || !ctrl->b || !ctrl->z || !ctrl->qk || !ctrl->out || !ctrl->rings || !ctrl->off || !ctrl->len ||
      !ctrl->cur || !k_heads || !v_heads || v_heads % k_heads || dim != kHead || !launches::eps_ok(eps) || !slots ||
      !norm_w || !side_ok(side))
    return false;
  if (side && side->x16 && side->cols != (uint64_t) v_heads * kHead) return false;
  const hipStream_t s = st(stream);
  if (ctrl->max_len >= 2u && (!osmos_cuda || (ctrl->n_runs <= 8u && (uint64_t) ctrl->n_runs * v_heads <= 64u))) {
    delta_split8_ctrl_kernel<<<dim3(v_heads, kDeltaSplit, ctrl->n_runs), 2 * kHead / kDeltaSplit, 0, s>>>(
        *ctrl, k_heads, v_heads, slots);
    if (!ok()) return false;
    return q4x_gated_norm(ctrl->out, norm_w, ctrl->z, ctrl->n_tok, v_heads, kHead, eps, ctrl->out, side, stream);
  }
  delta_norm_ctrl_kernel<<<dim3(v_heads, 1, ctrl->n_runs), 2 * kHead, 0, s>>>(*ctrl, k_heads, v_heads, eps, slots,
                                                                              norm_w, side_of(side));
  return ok();
}
