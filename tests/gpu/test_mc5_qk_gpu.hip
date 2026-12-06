// MiniCPM5's q and k (DESIGN.md, "0.23.0"): q4x_qk at its shape - head 128, no gate in q (attn_gate its own matrix),
// NO q/k norm (both NULL), the rope over the whole head (64 pairs, NeoX's (i, i + 64)), base 5e6 - against
// transformers' modeling_minicpm5_moe.py computed as it computes: inv_freq base^(-2i / 128) in float32, angle
// position x inv_freq, q' = q cos + rotate_half(q) sin (no norm before it). at a position past 8K and at the native
// context's end (524,288: the angles' largest). then the refusal: one norm without the other.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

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

constexpr uint32_t kHeads = 32, kKv = 2, kDim = 128, kPairs = 64, kTok = 64;
constexpr uint32_t kNative = 524288;
constexpr float kBase = 5e6f;

static void reference(const std::vector<float>& x, uint32_t rows, int32_t pos0, std::vector<float>& out) {
  std::vector<float> f(kDim / 2);
  for (uint32_t i = 0; i < kDim / 2; i++) f[i] = 1.0f / std::pow(kBase, (float) (2 * i) / (float) kDim);
  out.resize(x.size());
  const uint32_t heads = (uint32_t) (x.size() / kDim / kTok);
  for (uint32_t r = 0; r < rows; r++) {
    const uint32_t t = r / heads;
    const float* v = &x[(size_t) r * kDim];
    for (uint32_t i = 0; i < kDim / 2; i++) {
      const float a = (float) (pos0 + (int32_t) t) * f[i], c = std::cos(a), s = std::sin(a);
      out[(size_t) r * kDim + i] = v[i] * c - v[i + kDim / 2] * s;
      out[(size_t) r * kDim + i + kDim / 2] = v[i + kDim / 2] * c + v[i] * s;
    }
  }
}

template <class T>
static T* dev(const std::vector<T>& h) {
  T* p = nullptr;
  CHECK(hipMalloc((void**) &p, h.size() * sizeof(T)) == hipSuccess);
  CHECK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return p;
}

static std::vector<float> host(const float* p, size_t n) {
  std::vector<float> h(n);
  CHECK(hipMemcpy(h.data(), p, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

static void run(int32_t pos0) {
  std::mt19937 rng(5023 + pos0);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> hq((size_t) kTok * kHeads * kDim), hk((size_t) kTok * kKv * kDim);
  for (auto& v : hq) v = 3.0f * nd(rng);  // unnormed: a projection's scale, not a unit RMS
  for (auto& v : hk) v = 3.0f * nd(rng);
  Q4xRope rope;
  CHECK(q4x_rope(kDim, kPairs, kBase, kNative, kNative, Q4X_THETA_HF, &rope));
  float *dq = dev(hq), *dk = dev(hk), *oq, *ok;
  CHECK(hipMalloc((void**) &oq, hq.size() * 4) == hipSuccess && hipMalloc((void**) &ok, hk.size() * 4) == hipSuccess);
  CHECK(q4x_qk(dq, dk, kTok, kHeads, kKv, kDim, &rope, nullptr, nullptr, 0.0f, pos0, oq, nullptr, ok, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> rq, rk;
  reference(hq, kTok * kHeads, pos0, rq);
  reference(hk, kTok * kKv, pos0, rk);
  const std::vector<float> gq = host(oq, hq.size()), gk = host(ok, hk.size());
  double worst = 0, unnormed = 0;
  for (size_t i = 0; i < gq.size(); i++) worst = std::max(worst, (double) std::fabs(gq[i] - rq[i]));
  for (size_t i = 0; i < gk.size(); i++) worst = std::max(worst, (double) std::fabs(gk[i] - rk[i]));
  // the rotation keeps each pair's length: no norm means q's own scale, not a unit RMS
  for (size_t r = 0; r < gq.size() / kDim; r++) {
    double a = 0, b = 0;
    for (uint32_t d = 0; d < kDim; d++) a += (double) gq[r * kDim + d] * gq[r * kDim + d], b += (double) hq[r * kDim + d] * hq[r * kDim + d];
    unnormed = std::max(unnormed, std::fabs(std::sqrt(a) - std::sqrt(b)) / std::sqrt(b));
  }
  std::printf("  positions %d..: q and k against transformers', max |d| %.2e, a row's length kept within %.1e\n", pos0,
              worst, unnormed);
  CHECK(worst < 2e-4 * 3.0 && unnormed < 1e-5);  // test_lfm3_rope_gpu's bound at unit-RMS rows, times this scale
  CHECK(hipFree(dq) == hipSuccess && hipFree(dk) == hipSuccess && hipFree(oq) == hipSuccess && hipFree(ok) == hipSuccess);
}

int main() {
  std::printf("[test_mc5_qk_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_mc5_qk_gpu] skipped: no GPU\n");
    return 77;
  }
  // one norm without the other: refused (the contract's "both, never one")
  Q4xRope rope;
  CHECK(q4x_rope(kDim, kPairs, kBase, kNative, kNative, Q4X_THETA_HF, &rope));
  std::vector<float> one(kDim, 1.0f), x((size_t) kHeads * kDim, 0.5f);
  float *w = dev(one), *dx = dev(x), *o;
  CHECK(hipMalloc((void**) &o, x.size() * 4) == hipSuccess);
  CHECK(!q4x_qk(dx, dx, 1, kKv, kKv, kDim, &rope, w, nullptr, 1e-6f, 0, o, nullptr, o, nullptr));
  CHECK(!q4x_qk(dx, dx, 1, kKv, kKv, kDim, &rope, nullptr, w, 1e-6f, 0, o, nullptr, o, nullptr));
  std::printf("  refused: a q norm without a k norm, and the other way\n");
  CHECK(hipFree(w) == hipSuccess && hipFree(dx) == hipSuccess && hipFree(o) == hipSuccess);
  run(8192 - (int32_t) kTok);
  run((int32_t) kNative - (int32_t) kTok);

  // q4x_qk_kv_put_runs: multi-run paged rope + Q8_0 KV write bit-exact against per-run q4x_qk + q4x_kv_put_runs
  {
    std::mt19937 rng(9911);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint32_t page_size = 128u, n_pages = 32u, n_runs = 5u;
    const uint32_t lens[n_runs] = {1u, 6u, 3u, 17u, 5u};
    const int32_t pos0s[n_runs] = {0, 125, 254, 510, 1023};  // crosses page boundaries
    uint32_t total_tok = 0;
    for (uint32_t r = 0; r < n_runs; r++) total_tok += lens[r];
    std::vector<float> hq((size_t) total_tok * kHeads * kDim), hk((size_t) total_tok * kKv * kDim),
        hv((size_t) total_tok * kKv * kDim);
    for (auto& v : hq) v = 2.0f * nd(rng);
    for (auto& v : hk) v = 2.0f * nd(rng);
    for (auto& v : hv) v = 2.0f * nd(rng);
    // Disjoint physical pages per run so each run's writes never alias
    std::vector<int32_t> h_pages[n_runs];
    int32_t* d_pages[n_runs];
    uint32_t next_p = 0;
    for (uint32_t r = 0; r < n_runs; r++) {
      const uint32_t max_pg = (uint32_t) (pos0s[r] + (int32_t) lens[r] - 1) / page_size + 1u;
      h_pages[r].assign(max_pg, 0);
      for (uint32_t p = 0; p < max_pg; p++) h_pages[r][p] = (int32_t) ((next_p++) % n_pages);
      d_pages[r] = dev(h_pages[r]);
    }
    const uint64_t row_b = q4x_kv_row_bytes(kKv * kDim), cache_b = (uint64_t) n_pages * page_size * row_b;
    float *dq = dev(hq), *dk = dev(hk), *dv = dev(hv);
    float *oq0 = nullptr, *oq1 = nullptr, *ok0 = nullptr;
    uint8_t *kc0 = nullptr, *vc0 = nullptr, *kc1 = nullptr, *vc1 = nullptr;
    CHECK(hipMalloc(&oq0, hq.size() * 4) == hipSuccess && hipMalloc(&oq1, hq.size() * 4) == hipSuccess &&
          hipMalloc(&ok0, hk.size() * 4) == hipSuccess);
    CHECK(hipMalloc(&kc0, cache_b) == hipSuccess && hipMalloc(&vc0, cache_b) == hipSuccess &&
          hipMalloc(&kc1, cache_b) == hipSuccess && hipMalloc(&vc1, cache_b) == hipSuccess);
    CHECK(hipMemset(kc0, 0x3C, cache_b) == hipSuccess && hipMemset(vc0, 0x3C, cache_b) == hipSuccess &&
          hipMemset(kc1, 0x3C, cache_b) == hipSuccess && hipMemset(vc1, 0x3C, cache_b) == hipSuccess);
    Q4xQkKvRun qkr[n_runs];
    Q4xKvPutRun kvr[n_runs];
    uint32_t off = 0;
    for (uint32_t r = 0; r < n_runs; r++) {
      CHECK(q4x_qk(dq + (size_t) off * kHeads * kDim, dk + (size_t) off * kKv * kDim, lens[r], kHeads, kKv, kDim, &rope,
                   nullptr, nullptr, 0.0f, pos0s[r], oq0 + (size_t) off * kHeads * kDim, nullptr,
                   ok0 + (size_t) off * kKv * kDim, nullptr));
      kvr[r] = {ok0 + (size_t) off * kKv * kDim, dv + (size_t) off * kKv * kDim, kc0, vc0, lens[r], pos0s[r],
                d_pages[r], page_size};
      qkr[r] = {dq + (size_t) off * kHeads * kDim,
                dk + (size_t) off * kKv * kDim,
                dv + (size_t) off * kKv * kDim,
                oq1 + (size_t) off * kHeads * kDim,
                nullptr,
                nullptr,
                kc1,
                vc1,
                lens[r],
                pos0s[r],
                d_pages[r],
                page_size};
      off += lens[r];
    }
    CHECK(q4x_kv_put_runs(kvr, n_runs, kKv * kDim, nullptr));
    CHECK(q4x_qk_kv_put_runs(qkr, n_runs, kHeads, kKv, kDim, &rope, nullptr, nullptr, 0.0f, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    const std::vector<float> gq0 = host(oq0, hq.size()), gq1 = host(oq1, hq.size());
    CHECK(std::memcmp(gq0.data(), gq1.data(), hq.size() * 4) == 0);
    std::vector<uint8_t> hk0(cache_b), hk1(cache_b), hv0(cache_b), hv1(cache_b);
    CHECK(hipMemcpy(hk0.data(), kc0, cache_b, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hk1.data(), kc1, cache_b, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hv0.data(), vc0, cache_b, hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(hv1.data(), vc1, cache_b, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(hk0.data(), hk1.data(), cache_b) == 0 && std::memcmp(hv0.data(), hv1.data(), cache_b) == 0);
    std::printf("  q4x_qk_kv_put_runs (%u runs, paged): q, kc, vc bit for bit q4x_qk + q4x_kv_put_runs\n", n_runs);
    for (uint32_t r = 0; r < n_runs; r++) CHECK(hipFree(d_pages[r]) == hipSuccess);
    for (void* ptr : {(void*) dq, (void*) dk, (void*) dv, (void*) oq0, (void*) oq1, (void*) ok0, (void*) kc0,
                      (void*) vc0, (void*) kc1, (void*) vc1})
      CHECK(hipFree(ptr) == hipSuccess);
  }
  std::printf("[test_mc5_qk_gpu] ok\n");
  return 0;
}
