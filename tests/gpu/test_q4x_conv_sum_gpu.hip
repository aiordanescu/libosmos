// q4x_conv's DeltaNet path (4 taps, dilation 1: a thread a channel over a run of tokens) and q4x_moe_sum (4 values a
// thread) against the one-value-a-thread kernels they replace, copied here as they were: every output the same
// bytes - token counts off the run's multiple, the conv's history rows, k picks in where's order, the shared
// expert's gate; moe_sum's fallbacks (a width not a multiple of 4, a misaligned row) the same too. needs a GPU;
// skipped (77) without one.
#pragma clang fp contract(off)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "block.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr int kThreads = 256;

__device__ inline float silu_ref(float x) { return x / (1.0f + expf(-x)); }

// kernels/q4x_ssm.hip's conv_kernel before the run kernel
__global__ void conv_ref(const float* x, uint32_t n_tok, uint32_t ch, uint32_t taps, uint32_t dil, const float* w,
                         const float* hist, float* y) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * ch) return;
  const uint32_t c = (uint32_t) (i % ch), t = (uint32_t) (i / ch), h = (taps - 1) * dil;
  float sum = 0;
  for (uint32_t k = 0; k < taps; k++) {
    const uint32_t at = t + k * dil;
    const float v = at < h ? hist[(uint64_t) at * ch + c] : x[(uint64_t) (at - h) * ch + c];
    sum += v * w[(uint64_t) c * taps + k];
  }
  y[i] = silu_ref(sum);
}

// kernels/q4x_moe.hip's moe_sum_kernel before the 4-wide one
__global__ void moe_sum_ref(const float* y, const int32_t* where, const float* w, uint32_t n_tok, uint32_t k,
                            uint32_t dim, const float* shared, const float* shared_logit, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * dim) return;
  const uint64_t t = i / dim, d = i % dim;
  float sum = 0;
  for (uint32_t j = 0; j < k; j++) sum += y[(uint64_t) where[t * k + j] * dim + d] * w[t * k + j];
  out[i] = sum + shared[i] * sigmoid(shared_logit[t]);
}

static uint32_t rng = 1017;
static uint32_t next() { return rng = rng * 1664525u + 1013904223u; }
static float uniform() { return (float) (next() >> 8) / (float) (1 << 23) - 1.0f; }  // [-1, 1)

static float* dev(const std::vector<float>& h, size_t pad = 0) {
  float* d = nullptr;
  CHECK(hipMalloc(&d, (h.size() + pad) * 4) == hipSuccess);
  CHECK(hipMemcpy(d + pad, h.data(), h.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
static size_t differ(const float* a, const float* b, size_t n) {
  std::vector<uint32_t> ha(n), hb(n);
  CHECK(hipMemcpy(ha.data(), a, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(hb.data(), b, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  size_t bad = 0;
  for (size_t i = 0; i < n; i++) bad += ha[i] != hb[i];
  return bad;
}

static void conv(uint32_t n, uint32_t ch) {
  constexpr uint32_t kTaps = 4, kHist = kTaps - 1;
  std::vector<float> x((size_t) n * ch), w((size_t) ch * kTaps), hist((size_t) kHist * ch);
  for (float& v : x) v = 4.0f * uniform();
  for (float& v : w) v = uniform();
  for (float& v : hist) v = 4.0f * uniform();
  float *dx = dev(x), *dw = dev(w), *ring = dev(hist), *ya = nullptr, *yb = nullptr;
  CHECK(hipMalloc(&ya, x.size() * 4) == hipSuccess && hipMalloc(&yb, x.size() * 4) == hipSuccess);
  conv_ref<<<(unsigned) ((x.size() + kThreads - 1) / kThreads), kThreads>>>(dx, n, ch, kTaps, 1, dw, ring, yb);
  CHECK(hipGetLastError() == hipSuccess);
  CHECK(q4x_conv(dx, n, ch, kTaps, 1, dw, ring, 1, 0, ya, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const size_t bad = differ(ya, yb, x.size());
  if (bad) std::fprintf(stderr, "  conv %u tokens x %u: %zu values differ\n", n, ch, bad);
  CHECK(bad == 0);
  std::printf("  conv, 4 taps: %4u tokens x %u channels, the one-a-thread kernel's bits\n", n, ch);
  CHECK(hipFree(dx) == hipSuccess && hipFree(dw) == hipSuccess && hipFree(ring) == hipSuccess);
  CHECK(hipFree(ya) == hipSuccess && hipFree(yb) == hipSuccess);
}

// pad: the rows' first float that many past an aligned base (1: misaligned, the fallback's)
static void moe_sum(uint32_t n, uint32_t k, uint32_t dim, size_t pad) {
  const uint32_t picks = n * k;
  std::vector<float> y((size_t) picks * dim), w(picks), sh((size_t) n * dim), sl(n);
  for (float& v : y) v = 8.0f * uniform();
  for (float& v : w) v = uniform();
  for (float& v : sh) v = 8.0f * uniform();
  for (float& v : sl) v = 6.0f * uniform();
  std::vector<float> wh(picks);
  std::vector<int32_t> where(picks);
  for (uint32_t i = 0; i < picks; i++) where[i] = (int32_t) i;
  for (uint32_t i = picks; i > 1; i--) std::swap(where[i - 1], where[next() % i]);  // the places shuffled
  float *dy = dev(y, pad), *dw = dev(w), *dsh = dev(sh, pad), *dsl = dev(sl), *oa = nullptr, *ob = nullptr;
  int32_t* dwh = nullptr;
  CHECK(hipMalloc(&dwh, picks * 4) == hipSuccess);
  CHECK(hipMemcpy(dwh, where.data(), picks * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMalloc(&oa, ((size_t) n * dim + pad) * 4) == hipSuccess && hipMalloc(&ob, (size_t) n * dim * 4) == hipSuccess);
  moe_sum_ref<<<(unsigned) (((size_t) n * dim + kThreads - 1) / kThreads), kThreads>>>(dy + pad, dwh, dw, n, k, dim,
                                                                                       dsh + pad, dsl, ob);
  CHECK(hipGetLastError() == hipSuccess);
  CHECK(q4x_moe_sum(dy + pad, dwh, dw, n, k, dim, dsh + pad, dsl, oa + pad, nullptr) &&
        hipDeviceSynchronize() == hipSuccess);
  const size_t bad = differ(oa + pad, ob, (size_t) n * dim);
  if (bad) std::fprintf(stderr, "  moe_sum %u tokens x %u (k %u, pad %zu): %zu values differ\n", n, dim, k, pad, bad);
  CHECK(bad == 0);
  std::printf("  moe_sum: %4u tokens x %u, k %u%s: the one-a-thread kernel's bits\n", n, dim, k,
              pad || dim % 4 ? " (the fallback)" : "");
  CHECK(hipFree(dy) == hipSuccess && hipFree(dw) == hipSuccess && hipFree(dsh) == hipSuccess && hipFree(dsl) == hipSuccess);
  CHECK(hipFree(dwh) == hipSuccess && hipFree(oa) == hipSuccess && hipFree(ob) == hipSuccess);
}

// verify q4x_conv & q4x_conv_runs ring history slots (h = 3, wrap-around, n < h, n > slots) bit-exact vs host
static void conv_ring(uint32_t ch) {
  constexpr uint32_t kTaps = 4, kHist = kTaps - 1, kSlots = 10;
  std::vector<float> w((size_t) ch * kTaps);
  for (float& v : w) v = uniform();
  float* dw = dev(w);
  for (uint32_t cur : {0u, 7u, 9u})
    for (uint32_t n : {1u, 2u, 3u, 5u, 17u}) {
      std::vector<float> x((size_t) n * ch), ring((size_t) kSlots * kHist * ch);
      for (float& v : x) v = 4.0f * uniform();
      for (float& v : ring) v = 4.0f * uniform();
      std::vector<float> want = ring;
      const uint32_t keep = n < kSlots ? n : kSlots;
      const size_t slot = (size_t) kHist * ch;
      std::vector<float> old(ring.begin() + (size_t) cur * slot, ring.begin() + (size_t) (cur + 1) * slot);
      for (uint32_t t = n - keep; t < n; t++)
        for (uint32_t k = 0; k < kHist; k++) {
          const uint32_t at = t + 1 + k;
          const uint32_t dst = (cur + 1 + t) % kSlots;
          for (uint32_t c = 0; c < ch; c++)
            want[dst * slot + (size_t) k * ch + c] = at < kHist ? old[(size_t) at * ch + c] : x[(size_t) (at - kHist) * ch + c];
        }
      // single run (q4x_conv) and multi-run batch (q4x_conv_runs, 2 runs)
      float *dx = dev(x), *dr0 = dev(ring), *dr1 = dev(ring), *dy0 = nullptr, *dy1 = nullptr;
      CHECK(hipMalloc(&dy0, x.size() * 4) == hipSuccess && hipMalloc(&dy1, x.size() * 4) == hipSuccess);
      CHECK(q4x_conv(dx, n, ch, kTaps, 1, dw, dr0, kSlots, cur, dy0, nullptr));
      Q4xConvRun runs[2] = {{dx, dr1, dy1, n, cur}, {dx, dr1, dy1, n, cur}};
      // test two independent rings in one batched launch
      float *dr2 = dev(ring), *dy2 = nullptr;
      CHECK(hipMalloc(&dy2, x.size() * 4) == hipSuccess);
      runs[1].ring = dr2, runs[1].y = dy2;
      CHECK(q4x_conv_runs(runs, 2, ch, kTaps, 1, dw, kSlots, nullptr) && hipDeviceSynchronize() == hipSuccess);
      std::vector<float> got0(ring.size()), got1(ring.size()), got2(ring.size());
      CHECK(hipMemcpy(got0.data(), dr0, ring.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(got1.data(), dr1, ring.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
            hipMemcpy(got2.data(), dr2, ring.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
      CHECK(std::memcmp(got0.data(), want.data(), want.size() * 4) == 0);
      CHECK(std::memcmp(got1.data(), want.data(), want.size() * 4) == 0);
      CHECK(std::memcmp(got2.data(), want.data(), want.size() * 4) == 0);
      CHECK(differ(dy0, dy1, x.size()) == 0 && differ(dy0, dy2, x.size()) == 0);
      CHECK(hipFree(dx) == hipSuccess && hipFree(dr0) == hipSuccess && hipFree(dr1) == hipSuccess &&
            hipFree(dr2) == hipSuccess && hipFree(dy0) == hipSuccess && hipFree(dy1) == hipSuccess &&
            hipFree(dy2) == hipSuccess);
    }
  CHECK(hipFree(dw) == hipSuccess);
  std::printf("  conv_ring: 4 taps, slots=10, cur={0,7,9}, n={1,2,3,5,17} single & batched: bit-exact\n");
}

// verify q4x_ssm_prep_runs (fused conv + ring + qk_norm + gates) bit-exact vs q4x_conv_runs + q4x_ssm_gates + q4x_delta_runs's qk_norm
static void ssm_prep(uint32_t n_runs, const uint32_t* n_toks, uint32_t kh, uint32_t vh, uint32_t slots, bool with_gates) {
  constexpr uint32_t kTaps = 4, kHist = kTaps - 1, kDim = Q4X_SSM_STATE;
  const uint32_t ch = (2 * kh + vh) * kDim, qk_ch = 2 * kh * kDim;
  uint32_t tot_tok = 0;
  for (uint32_t r = 0; r < n_runs; r++) tot_tok += n_toks[r];
  std::vector<float> x((size_t) tot_tok * ch), w((size_t) ch * kTaps), dt(vh), a(vh);
  std::vector<float> alpha((size_t) tot_tok * vh), beta((size_t) tot_tok * vh);
  for (float& v : x) v = 4.0f * uniform();
  for (float& v : w) v = uniform();
  for (float& v : dt) v = uniform();
  for (float& v : a) v = -0.5f - std::fabs(uniform());
  for (float& v : alpha) v = 3.0f * uniform();
  for (float& v : beta) v = 3.0f * uniform();
  float *dx = dev(x), *dw = dev(w), *ddt = dev(dt), *da = dev(a), *dal = dev(alpha), *dbe = dev(beta);
  float *y_ref = nullptr, *y_got = nullptr, *qk_ref = nullptr, *qk_got = nullptr;
  float *g_ref = nullptr, *g_got = nullptr, *b_ref = nullptr, *b_got = nullptr;
  float *dummy_ssm = nullptr, *dummy_out = nullptr;
  CHECK(hipMalloc(&y_ref, x.size() * 4) == hipSuccess && hipMalloc(&y_got, x.size() * 4) == hipSuccess);
  CHECK(hipMalloc(&qk_ref, (size_t) tot_tok * qk_ch * 4) == hipSuccess &&
        hipMalloc(&qk_got, (size_t) tot_tok * qk_ch * 4) == hipSuccess);
  CHECK(hipMalloc(&g_ref, (size_t) tot_tok * vh * 4) == hipSuccess &&
        hipMalloc(&g_got, (size_t) tot_tok * vh * 4) == hipSuccess);
  CHECK(hipMalloc(&b_ref, (size_t) tot_tok * vh * 4) == hipSuccess &&
        hipMalloc(&b_got, (size_t) tot_tok * vh * 4) == hipSuccess);
  CHECK(hipMalloc(&dummy_ssm, (size_t) slots * vh * kDim * kDim * 4) == hipSuccess &&
        hipMemset(dummy_ssm, 0, (size_t) slots * vh * kDim * kDim * 4) == hipSuccess);
  CHECK(hipMalloc(&dummy_out, (size_t) tot_tok * vh * kDim * 4) == hipSuccess);
  CHECK(hipMemset(y_got, 0x5A, x.size() * 4) == hipSuccess);

  std::vector<float*> ring_ref(n_runs), ring_got(n_runs);
  std::vector<Q4xConvRun> cr(n_runs);
  std::vector<Q4xDeltaRun> dr(n_runs);
  std::vector<Q4xSsmPrepRun> pr(n_runs);
  uint32_t t0 = 0;
  for (uint32_t r = 0; r < n_runs; r++) {
    std::vector<float> h((size_t) slots * kHist * ch);
    for (float& v : h) v = 4.0f * uniform();
    ring_ref[r] = dev(h);
    ring_got[r] = dev(h);
    const uint32_t cur = (r * 3 + 1) % slots;
    cr[r] = {dx + (size_t) t0 * ch, ring_ref[r], y_ref + (size_t) t0 * ch, n_toks[r], cur};
    dr[r] = {y_ref + (size_t) t0 * ch, g_ref + (size_t) t0 * vh, b_ref + (size_t) t0 * vh,
             qk_ref + (size_t) t0 * qk_ch, dummy_ssm, dummy_out + (size_t) t0 * vh * kDim, n_toks[r], cur};
    pr[r] = {dx + (size_t) t0 * ch, with_gates ? dal + (size_t) t0 * vh : nullptr,
             with_gates ? dbe + (size_t) t0 * vh : nullptr, ring_got[r], y_got + (size_t) t0 * ch,
             qk_got + (size_t) t0 * qk_ch, with_gates ? g_got + (size_t) t0 * vh : nullptr,
             with_gates ? b_got + (size_t) t0 * vh : nullptr, n_toks[r], cur};
    t0 += n_toks[r];
  }
  const float eps = 1e-6f;
  if (with_gates) CHECK(q4x_ssm_gates(dal, dbe, ddt, da, tot_tok, vh, g_ref, b_ref, nullptr));
  CHECK(q4x_conv_runs(cr.data(), n_runs, ch, kTaps, 1, dw, slots, nullptr));
  CHECK(q4x_delta_runs(dr.data(), n_runs, kh, vh, kDim, eps, slots, nullptr));
  CHECK(q4x_ssm_prep_runs(pr.data(), n_runs, kh, vh, kDim, kTaps, dw, with_gates ? ddt : nullptr,
                          with_gates ? da : nullptr, eps, slots, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);

  CHECK(differ(qk_got, qk_ref, (size_t) tot_tok * qk_ch) == 0);
  if (with_gates) {
    CHECK(differ(g_got, g_ref, (size_t) tot_tok * vh) == 0);
    CHECK(differ(b_got, b_ref, (size_t) tot_tok * vh) == 0);
  }
  // V-head channels of y must match bit-for-bit for every token
  std::vector<uint32_t> hy_ref(x.size()), hy_got(x.size());
  CHECK(hipMemcpy(hy_ref.data(), y_ref, x.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(hy_got.data(), y_got, x.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t t = 0; t < tot_tok; t++)
    for (uint32_t c = qk_ch; c < ch; c++)
      CHECK(hy_got[(size_t) t * ch + c] == hy_ref[(size_t) t * ch + c]);
  for (uint32_t r = 0; r < n_runs; r++) {
    CHECK(differ(ring_got[r], ring_ref[r], (size_t) slots * kHist * ch) == 0);
    CHECK(hipFree(ring_ref[r]) == hipSuccess && hipFree(ring_got[r]) == hipSuccess);
  }
  for (float* p : {dx, dw, ddt, da, dal, dbe, y_ref, y_got, qk_ref, qk_got, g_ref, g_got, b_ref, b_got, dummy_ssm, dummy_out})
    CHECK(hipFree(p) == hipSuccess);
}

int main() {
  std::printf("[test_q4x_conv_sum_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_q4x_conv_sum_gpu] skipped: no GPU\n");
    return 77;
  }
  for (uint32_t n : {1u, 3u, 8u, 37u, 2048u}) conv(n, 10240);  // Qwen3.8's DeltaNet channels
  conv(5, 300);                                                // channels past a block's, not 256s
  conv_ring(300);
  {
    const uint32_t t1[] = {1};
    const uint32_t t4[] = {4};
    const uint32_t t8_1[] = {1, 1, 1, 1, 1, 1, 1, 1};
    const uint32_t t8_mix[] = {1, 2, 4, 8, 3, 5, 1, 4};
    ssm_prep(1, t1, 16, 32, 10, true);
    ssm_prep(1, t1, 16, 32, 1, true);
    ssm_prep(1, t4, 16, 32, 10, true);
    ssm_prep(8, t8_1, 16, 32, 10, true);
    ssm_prep(8, t8_mix, 16, 32, 10, true);
    ssm_prep(8, t8_mix, 16, 48, 4, false);
    std::printf("  ssm_prep: fused conv + ring + qk_norm + gates (1..8 runs, 1..8 tok, slots=1..10): bit-exact\n");
  }
  for (uint32_t n : {1u, 7u, 512u}) moe_sum(n, 10, 2560, 0);  // Qwen3.8's experts
  moe_sum(9, 3, 2560, 1);                                      // a misaligned row: the fallback
  moe_sum(9, 3, 2562, 0);                                      // a width not a multiple of 4: the fallback
  std::printf("[test_q4x_conv_sum_gpu] ok\n");
  return 0;
}
