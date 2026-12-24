// Unit & 0-ULP determinism tests for Mistral 5 elementwise, Wide Residual, Router & GDP kernels
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "lane.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/route.h"
}

static uint32_t g_rng = 0x12345678u;
static float frand(float lo = -2.0f, float hi = 2.0f) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return lo + (hi - lo) * ((float) (g_rng & 0xFFFFFFu) / 16777216.0f);
}

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

#define HIP_CHECK(x) CHECK((x) == hipSuccess)

static void d_free(void* p) { HIP_CHECK(hipFree(p)); }

template <class T>
static T* d_alloc(size_t n) {
  T* p = nullptr;
  HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
  return p;
}
template <class T>
static T* d_up(const std::vector<T>& v) {
  T* p = d_alloc<T>(v.size());
  HIP_CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}
template <class T>
static std::vector<T> d_dn(const T* p, size_t n) {
  std::vector<T> v(n);
  HIP_CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

static float h_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
static float h_silu(float x) { return x / (1.0f + expf(-x)); }
static float h_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static float h_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return x;
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float y;
  memcpy(&y, &u, 4);
  return y;
}

static float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); i++) m = fmaxf(m, fabsf(a[i] - b[i]));
  return m;
}

static void check_bit_exact(const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
  CHECK(a.size() == b.size());
  for (size_t i = 0; i < a.size(); i++) {
    uint32_t ua, ub;
    memcpy(&ua, &a[i], 4);
    memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      fprintf(stderr, "FAIL bit-exact %s at %zu: %.9g (0x%08x) != %.9g (0x%08x)\n", tag, i, a[i], ua, b[i], ub);
      exit(1);
    }
  }
}

static void test_wide_residual_dim(uint32_t D) {
  const uint32_t N = 5, S = 3;
  const float eps = 1e-5f, fmax_val = 0.1f;
  std::vector<float> x(N * D), r1(S), g1(D), r2(S), g2(D), u(N * D), eu(N * D), wl(S), rl(S);
  for (auto& v : x) v = frand(-3.0f, 3.0f);
  for (auto& v : r1) v = frand(-2.0f, 2.0f);
  for (auto& v : r2) v = frand(-2.0f, 2.0f);
  for (auto& v : g1) v = frand(0.5f, 1.5f);
  for (auto& v : g2) v = frand(0.5f, 1.5f);
  for (auto& v : u) v = frand(-1.0f, 1.0f);
  for (auto& v : eu) v = frand(-1.0f, 1.0f);
  for (auto& v : wl) v = frand(-2.0f, 2.0f);
  for (auto& v : rl) v = frand(-2.0f, 2.0f);

  // CPU reference
  std::vector<float> Rref(N * S * D);
  for (uint32_t t = 0; t < N; t++)
    for (uint32_t s = 0; s < S; s++)
      for (uint32_t d = 0; d < D; d++) Rref[(t * S + s) * D + d] = x[t * D + d];

  for (uint32_t t = 0; t < N; t++) {
    for (uint32_t s = 0; s < S; s++) {
      float ws = 2.0f * h_sig(wl[s]);
      float rho = 1.0f - fmax_val * h_sig(-rl[s]);
      for (uint32_t d = 0; d < D; d++) {
        float upd = u[t * D + d] + eu[t * D + d];
        Rref[(t * S + s) * D + d] = Rref[(t * S + s) * D + d] * rho + upd * ws;
      }
    }
  }
  std::vector<float> o1ref(N * D), o2ref(N * D);
  for (uint32_t t = 0; t < N; t++) {
    double ss1 = 0.0, ss2 = 0.0;
    std::vector<double> m1(D), m2(D);
    for (uint32_t d = 0; d < D; d++) {
      double a1 = 0.0, a2 = 0.0;
      for (uint32_t s = 0; s < S; s++) {
        double v = Rref[(t * S + s) * D + d];
        a1 += h_sig(r1[s]) * v;
        a2 += h_sig(r2[s]) * v;
      }
      m1[d] = a1, m2[d] = a2;
      ss1 += a1 * a1, ss2 += a2 * a2;
    }
    double inv1 = 1.0 / sqrt(ss1 / D + eps), inv2 = 1.0 / sqrt(ss2 / D + eps);
    for (uint32_t d = 0; d < D; d++) {
      o1ref[t * D + d] = (float) (m1[d] * inv1 * g1[d]);
      o2ref[t * D + d] = (float) (m2[d] * inv2 * g2[d]);
    }
  }

  float *dx = d_up(x), *dR = d_alloc<float>(N * S * D), *dr1 = d_up(r1), *dg1 = d_up(g1), *dr2 = d_up(r2),
        *dg2 = d_up(g2), *du = d_up(u), *deu = d_up(eu), *dwl = d_up(wl), *drl = d_up(rl);
  float *do1 = d_alloc<float>(N * D), *do2 = d_alloc<float>(N * D), *do1s = d_alloc<float>(N * D);
  int32_t* dov = d_alloc<int32_t>(1);
  HIP_CHECK(hipMemset(dov, 0, sizeof(int32_t)));
  const uint32_t rows16 = (N + 15u) & ~15u;
  _Float16* dx16 = d_alloc<_Float16>((size_t) rows16 * D);
  Q4xX16 side1 = {dx16, dov, D, 0};

  CHECK(m5_wide_init(dx, dR, N, S, D, nullptr));
  CHECK(m5_wide_write(dR, du, deu, dwl, drl, fmax_val, N, S, D, nullptr));
  CHECK(m5_wide_read_norm(dR, dr1, dg1, eps, N, S, D, do1s, nullptr, nullptr));
  CHECK(m5_wide_read_norm2(dR, dr1, dg1, dr2, dg2, eps, N, S, D, do1, &side1, do2, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  auto Rgot = d_dn(dR, N * S * D);
  auto o1got = d_dn(do1, N * D), o2got = d_dn(do2, N * D), o1sgot = d_dn(do1s, N * D);
  CHECK(max_abs(Rgot, Rref) < 1e-5f);
  CHECK(max_abs(o1got, o1ref) < 1e-5f);
  CHECK(max_abs(o2got, o2ref) < 1e-5f);
  check_bit_exact(o1got, o1sgot, "wide_read_norm vs wide_read_norm2");

  // Verify fused m5_wide_write_read_norm is 0-ULP bit-exact with separate wide_write + wide_read_norm2
  CHECK(m5_wide_init(dx, dR, N, S, D, nullptr));
  CHECK(m5_wide_write_read_norm(dR, du, deu, dwl, drl, fmax_val, dr1, dg1, dr2, dg2, eps, N, S, D, do1s, nullptr, do2,
                                nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  check_bit_exact(d_dn(dR, N * S * D), Rgot, "wide_write_read_norm R");
  check_bit_exact(d_dn(do1s, N * D), o1got, "wide_write_read_norm out1");
  check_bit_exact(d_dn(do2, N * D), o2got, "wide_write_read_norm out2");

  // Verify tiled x16 side output matches o1got rounded to f16
  auto x16h = d_dn(dx16, (size_t) rows16 * D);
  for (uint32_t t = 0; t < N; t++) {
    for (uint32_t d = 0; d < D; d++) {
      const uint64_t idx = (uint64_t) (t / 16u) * (D / 16u) * 256u + (uint64_t) (d / 16u) * 256u +
                           (uint64_t) (t % 16u) * 16u + (d % 16u);
      CHECK((float) x16h[idx] == (float) (_Float16) o1got[t * D + d]);
    }
  }
  // Invalid args refused
  CHECK(!m5_wide_init(nullptr, dR, N, S, D, nullptr));
  CHECK(!m5_wide_read_norm(dR, dr1, dg1, eps, N, S, D, nullptr, nullptr, nullptr));
  CHECK(!m5_wide_write(dR, du, nullptr, dwl, drl, fmax_val, N, 9, D, nullptr));

  d_free(dx); d_free(dR); d_free(dr1); d_free(dg1); d_free(dr2); d_free(dg2);
  d_free(du); d_free(deu); d_free(dwl); d_free(drl); d_free(do1); d_free(do2);
  d_free(do1s); d_free(dov); d_free(dx16);
  printf("PASS wide_residual (D=%u)\n", D);
}

static void test_wide_residual() {
  test_wide_residual_dim(512);
  test_wide_residual_dim(5632);  // exercises Flash-422B kRegColsWide=24 single-pass path!
}

static void test_activations_ln_router() {
  // 1. Clamped squared-ReLU & fused Q8
  const uint32_t rows = 10, cols = 512, xs = 576;
  const float clamp_s = 16.0f;
  std::vector<float> x(rows * xs), yref(rows * cols);
  for (auto& v : x) v = frand(-30.0f, 30.0f);
  std::vector<int8_t> qref(rows * cols);
  std::vector<float> dref(rows * (cols / 32));
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t b = 0; b < cols / 32; b++) {
      float amax = 0.0f;
      for (uint32_t l = 0; l < 32; l++) {
        float c = clamp_s * tanhf(x[r * xs + b * 32 + l] / clamp_s);
        float y = c > 0.0f ? c * c : 0.0f;
        yref[r * cols + b * 32 + l] = y;
        amax = fmaxf(amax, fabsf(y));
      }
      float inv = lane_q8_inv(amax);
      dref[r * (cols / 32) + b] = inv > 0.0f ? amax / LANE_Q8_MAX : 0.0f;
      for (uint32_t l = 0; l < 32; l++)
        qref[r * cols + b * 32 + l] = (int8_t) (int) rintf(yref[r * cols + b * 32 + l] * inv);
    }
  }
  std::vector<float> xtight(rows * cols);
  for (uint32_t r = 0; r < rows; r++) memcpy(&xtight[r * cols], &x[r * xs], cols * sizeof(float));
  float *dxt = d_up(xtight), *dy = d_alloc<float>(rows * cols);
  float *dx = d_up(x), *dd = d_alloc<float>(rows * (cols / 32));
  int8_t* dq = d_alloc<int8_t>(rows * cols);
  CHECK(m5_clamped_relu2(dxt, rows, cols, clamp_s, nullptr, dy, nullptr, nullptr));
  CHECK(m5_clamped_relu2_q8(dx, rows, cols, xs, clamp_s, nullptr, dq, dd, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  CHECK(max_abs(d_dn(dy, rows * cols), yref) < 1e-4f);
  CHECK(max_abs(d_dn(dd, dref.size()), dref) < 1e-4f);
  auto qgot = d_dn(dq, qref.size());
  for (size_t i = 0; i < qref.size(); i++) CHECK(abs((int) qgot[i] - (int) qref[i]) <= 1);
  d_free(dxt); d_free(dy); d_free(dx); d_free(dd); d_free(dq);

  // 1b. Fused m5_gather_sum_rms (+ x16 side output) for both Nano (dim=1024) and Flash (dim=1536)
  for (uint32_t gdim : {1024u, 1536u}) {
    const uint32_t gn = 5, gK = 10, gnk = gn * gK;
    const float geps = 1e-6f;
    std::vector<float> gsrc(gnk * gdim), ggam(gdim), gref(gn * gdim);
    std::vector<int32_t> gsidx(gnk);
    for (auto& v : gsrc) v = frand(-2.0f, 2.0f);
    for (auto& v : ggam) v = frand(0.5f, 1.5f);
    for (uint32_t i = 0; i < gnk; i++) gsidx[i] = (int32_t) ((i * 7u + 3u) % gnk);
    for (uint32_t t = 0; t < gn; t++) {
      double ss = 0.0;
      std::vector<double> acc(gdim, 0.0);
      for (uint32_t d = 0; d < gdim; d++) {
        for (uint32_t k = 0; k < gK; k++) acc[d] += gsrc[(size_t) gsidx[t * gK + k] * gdim + d];
        ss += acc[d] * acc[d];
      }
      const double inv = 1.0 / sqrt(ss / (double) gdim + (double) geps);
      for (uint32_t d = 0; d < gdim; d++) gref[t * gdim + d] = (float) (acc[d] * inv * ggam[d]);
    }
    const uint32_t grows16 = (gn + 15u) / 16u * 16u;
    float *dgsrc = d_up(gsrc), *dggam = d_up(ggam), *dgout = d_alloc<float>(gn * gdim);
    int32_t *dgsidx = d_up(gsidx), *dgov = d_alloc<int32_t>(1);
    _Float16* dgx16 = d_alloc<_Float16>((size_t) grows16 * gdim);
    HIP_CHECK(hipMemset(dgov, 0, 4));
    const Q4xX16 gside = {dgx16, dgov, gdim, 0};
    CHECK(m5_gather_sum_rms(dgsrc, dgsidx, gK, gn, gdim, dggam, geps, dgout, &gside, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(d_dn(dgov, 1)[0] == 0);
    auto ggot = d_dn(dgout, gn * gdim);
    CHECK(max_abs(ggot, gref) < 2e-5f);
    auto gx16h = d_dn(dgx16, (size_t) grows16 * gdim);
    for (uint32_t t = 0; t < gn; t++)
      for (uint32_t d = 0; d < gdim; d++) {
        const uint64_t xi = (uint64_t) (t / 16u) * (gdim / 16u) * 256u + (uint64_t) (d / 16u) * 256u +
                            (uint64_t) (t % 16u) * 16u + (d % 16u);
        CHECK((float) gx16h[xi] == (float) (_Float16) ggot[t * gdim + d]);
      }
    d_free(dgsrc); d_free(dggam); d_free(dgout); d_free(dgsidx); d_free(dgov); d_free(dgx16);
  }

  // 2. LayerNorm (plain & bf16_round)
  const uint32_t ln_n = 4, ln_d = 128;
  std::vector<float> lx(ln_n * ln_d), lw(ln_d), lb(ln_d), lref(ln_n * ln_d), lref_bf(ln_n * ln_d);
  for (auto& v : lx) v = frand(-4.0f, 4.0f);
  for (auto& v : lw) v = frand(0.5f, 1.5f);
  for (auto& v : lb) v = frand(-0.5f, 0.5f);
  for (uint32_t t = 0; t < ln_n; t++) {
    double m = 0.0;
    for (uint32_t d = 0; d < ln_d; d++) m += lx[t * ln_d + d];
    m /= ln_d;
    double var = 0.0;
    for (uint32_t d = 0; d < ln_d; d++) { double df = lx[t * ln_d + d] - m; var += df * df; }
    double inv = 1.0 / sqrt(var / ln_d + 1e-6);
    for (uint32_t d = 0; d < ln_d; d++) {
      float v = (float) ((lx[t * ln_d + d] - m) * inv * lw[d] + lb[d]);
      lref[t * ln_d + d] = v;
      lref_bf[t * ln_d + d] = h_bf16(v);
    }
  }
  float *dlx = d_up(lx), *dlw = d_up(lw), *dlb = d_up(lb), *dly = d_alloc<float>(ln_n * ln_d);
  CHECK(m5_layernorm(dlx, dlw, dlb, 1e-6f, ln_n, ln_d, false, dly, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  CHECK(max_abs(d_dn(dly, lref.size()), lref) < 1e-5f);
  CHECK(m5_layernorm(dlx, dlw, dlb, 1e-6f, ln_n, ln_d, true, dly, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  CHECK(max_abs(d_dn(dly, lref_bf.size()), lref_bf) < 1e-2f);
  d_free(dlx); d_free(dlw); d_free(dlb); d_free(dly);

  // 3. Normalized-Sigmoid Router (E=512, K=10, scale=3.16, exact ties + NaN!)
  const uint32_t rn = 3, E = 512, K = 10;
  const float rscale = 3.16f;
  std::vector<float> rlog(rn * E), rbias(E);
  for (auto& v : rlog) v = frand(-3.0f, 3.0f);
  for (auto& v : rbias) v = frand(-0.1f, 0.1f);
  // Row 1: force exact ties among 15 experts (lowest ids must win!)
  for (uint32_t e = 0; e < E; e++) rlog[1 * E + e] = -10.0f;
  for (uint32_t e = 300; e < 315; e++) rlog[1 * E + e] = 2.0f, rbias[e] = 0.0f;
  // Row 2: inject NaNs (must still return K distinct valid expert ids in [0, E))
  rlog[2 * E + 7] = NAN;
  rlog[2 * E + 255] = NAN;

  float *drlog = d_up(rlog), *drbias = d_up(rbias), *drw = d_alloc<float>(rn * K);
  int32_t* drid = d_alloc<int32_t>(rn * K);
  CHECK(m5_route_sigmoid(drlog, drbias, rn, E, K, rscale, drid, drw, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto rids = d_dn(drid, rn * K);
  auto rws = d_dn(drw, rn * K);

  // Check Row 0 against CPU reference
  std::vector<int> ord(E);
  for (uint32_t e = 0; e < E; e++) ord[e] = (int) e;
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
    return (h_sig(rlog[a]) + rbias[a]) > (h_sig(rlog[b]) + rbias[b]);
  });
  double wsum = 0.0;
  for (uint32_t k = 0; k < K; k++) wsum += h_sig(rlog[ord[k]]);
  for (uint32_t k = 0; k < K; k++) {
    CHECK(rids[k] == ord[k]);
    float exp_w = (float) (h_sig(rlog[ord[k]]) / wsum * rscale);
    CHECK(fabsf(rws[k] - exp_w) < 1e-5f);
  }
  // Check Row 1 tie-break: must pick 300..309 in order!
  for (uint32_t k = 0; k < K; k++) CHECK(rids[1 * K + k] == (int32_t) (300 + k));
  // Check Row 2 NaN safety: all valid & distinct
  for (uint32_t k = 0; k < K; k++) {
    CHECK(rids[2 * K + k] >= 0 && rids[2 * K + k] < (int32_t) E);
    for (uint32_t j = 0; j < k; j++) CHECK(rids[2 * K + j] != rids[2 * K + k]);
  }
  d_free(drlog); d_free(drbias); d_free(drw); d_free(drid);

  // 3b. Logit-space bias sigmoid router (Flash-422B: keys = logit + bias, weights = unbiased sigmoid(logit))
  {
    const uint32_t rn2 = 4, E2 = 512, K2 = 10;
    const float rscale2 = 3.16f;
    std::vector<float> lg(rn2 * E2), bs(E2);
    for (auto& v : lg) v = frand(-6.0f, 6.0f);
    for (auto& v : bs) v = frand(-3.0f, 3.0f);  // large bias shifts selection in logit space vs score space!
    // Force exact tie on row 1 (lowest id must win!)
    for (uint32_t e = 0; e < E2; e++) lg[1 * E2 + e] = -20.0f;
    for (uint32_t e = 400; e < 414; e++) bs[e] = 0.25f, lg[1 * E2 + e] = 1.5f;
    lg[2 * E2 + 13] = NAN;

    float *dlg = d_up(lg), *dbs = d_up(bs), *dw_ops = d_alloc<float>(rn2 * K2);
    int32_t* did_ops = d_alloc<int32_t>(rn2 * K2);
    CHECK(ops_router_scored(dlg, dbs, E2, K2, rscale2, OPS_SCORE_SIGMOID_LOGIT_BIAS, rn2, did_ops, dw_ops, nullptr));

    // Also verify route_tok_scored_q8 produces 0-ULP identical picks & weights!
    const uint32_t nk2 = rn2 * K2;
    std::vector<const void*> tab(3 * E2, (const void*) (uintptr_t) 0x1000u);
    const void** dtab = d_up(tab);
    int32_t *did_rt = d_alloc<int32_t>(nk2), *dgidx = d_alloc<int32_t>(nk2), *dsidx = d_alloc<int32_t>(nk2);
    int32_t *dcnt = d_alloc<int32_t>(nk2), *dxrow = d_alloc<int32_t>(nk2), *dfault = d_alloc<int32_t>(1);
    float *dw_rt = d_alloc<float>(nk2), *dwsel = d_alloc<float>(nk2);
    const void** dwptr = d_alloc<const void*>(3 * nk2);
    HIP_CHECK(hipMemset(dfault, 0, 4));
    CHECK(route_tok_scored_q8(dlg, dbs, rn2, K2, E2, rscale2, OPS_SCORE_SIGMOID_LOGIT_BIAS, 4, dtab, did_rt, dw_rt,
                              dgidx, dsidx, dwsel, dcnt, dxrow, dwptr, dfault, nullptr, nullptr, 0, nullptr, nullptr,
                              nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(d_dn(dfault, 1)[0] == 0);
    auto id_o = d_dn(did_ops, nk2), id_r = d_dn(did_rt, nk2);
    auto w_o = d_dn(dw_ops, nk2), w_r = d_dn(dw_rt, nk2);
    CHECK(id_o == id_r);
    check_bit_exact(w_o, w_r, "logit-bias ops_router_scored == route_tok_scored_q8");

    // Verify Row 0 against CPU double reference
    std::vector<int> ord2(E2);
    for (uint32_t e = 0; e < E2; e++) ord2[e] = (int) e;
    std::stable_sort(ord2.begin(), ord2.end(), [&](int a, int b) {
      return (lg[a] + bs[a]) > (lg[b] + bs[b]);
    });
    double wsum2 = 0.0;
    for (uint32_t k = 0; k < K2; k++) wsum2 += h_sig(lg[ord2[k]]);
    for (uint32_t k = 0; k < K2; k++) {
      CHECK(id_o[k] == ord2[k]);
      float exp_w = (float) (h_sig(lg[ord2[k]]) / (wsum2 + 1e-20) * rscale2);
      CHECK(fabsf(w_o[k] - exp_w) < 1e-5f);
    }
    // Verify Row 1 tie-break: exact 400..409
    for (uint32_t k = 0; k < K2; k++) CHECK(id_o[1 * K2 + k] == (int32_t) (400 + k));
    d_free(dlg); d_free(dbs); d_free(dw_ops); d_free(did_ops); d_free(dtab);
    d_free(did_rt); d_free(dgidx); d_free(dsidx); d_free(dcnt); d_free(dxrow); d_free(dfault);
    d_free(dw_rt); d_free(dwsel); d_free(dwptr);
  }

  // 4. embed_overwrite & concat2
  std::vector<float> emb(6 * 16, 1.0f), rows_in(2 * 16, 7.0f), ca(3 * 16, 2.0f), cb(3 * 16, 5.0f);
  float *demb = d_up(emb), *drows = d_up(rows_in), *dca = d_up(ca), *dcb = d_up(cb), *dcc = d_alloc<float>(3 * 32);
  CHECK(m5_embed_overwrite(demb, 2, drows, 2, 16, nullptr));
  CHECK(m5_concat2(dca, dcb, 3, 16, dcc, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto eg = d_dn(demb, 6 * 16), cg = d_dn(dcc, 3 * 32);
  for (uint32_t t = 0; t < 6; t++)
    for (uint32_t d = 0; d < 16; d++) CHECK(eg[t * 16 + d] == ((t == 2 || t == 3) ? 7.0f : 1.0f));
  for (uint32_t t = 0; t < 3; t++)
    for (uint32_t d = 0; d < 32; d++) CHECK(cg[t * 32 + d] == (d < 16 ? 2.0f : 5.0f));
  d_free(demb); d_free(drows); d_free(dca); d_free(dcb); d_free(dcc);
  printf("PASS activations_ln_router\n");
}

// Pure CPU FP32 reference for GDP (conv_silu + Householder-P recurrence + gated RMSNorm)
static void cpu_gdp_ref(const std::vector<float>& qkv_in, const std::vector<float>& conv_w,
                        const std::vector<float>& decay_raw, const std::vector<float>& beta_raw,
                        const std::vector<float>& a_log, const std::vector<float>& dt_bias, float decay_min,
                        const std::vector<float>& z_in, const std::vector<float>& o_w, uint32_t len, uint32_t H,
                        uint32_t K, uint32_t V, uint32_t P, uint32_t k_conv, std::vector<float>& out_final) {
  const uint32_t d_conv = H * K + H * P * K + H * P * V;
  std::vector<float> conv_st(d_conv * (k_conv - 1), 0.0f);
  std::vector<float> qkv(len * d_conv);
  for (uint32_t t = 0; t < len; t++) {
    for (uint32_t c = 0; c < d_conv; c++) {
      float acc = 0.0f;
      for (uint32_t j = 0; j < k_conv - 1; j++) acc += conv_st[c * (k_conv - 1) + j] * conv_w[c * k_conv + j];
      float cur = qkv_in[t * d_conv + c];
      acc += cur * conv_w[c * k_conv + (k_conv - 1)];
      qkv[t * d_conv + c] = h_silu(acc);
      for (uint32_t j = 0; j + 1 < k_conv - 1; j++) conv_st[c * (k_conv - 1) + j] = conv_st[c * (k_conv - 1) + j + 1];
      conv_st[c * (k_conv - 1) + (k_conv - 2)] = cur;
    }
  }
  std::vector<double> S(H * V * K, 0.0);
  std::vector<float> raw_o(len * H * V);
  const uint32_t k_off = H * K, v_off = H * K + H * P * K;
  for (uint32_t t = 0; t < len; t++) {
    const float* row = &qkv[t * d_conv];
    for (uint32_t h = 0; h < H; h++) {
      double qn = 0.0;
      for (uint32_t i = 0; i < K; i++) qn += (double) row[h * K + i] * row[h * K + i];
      double qinv = 1.0 / sqrt(qn + 1e-6) / sqrt((double) K);
      double g = -exp((double) a_log[h]) * h_softplus(decay_raw[t * H + h] + dt_bias[h]);
      if (g < (double) decay_min) g = (double) decay_min;
      double dec = exp(g);
      for (uint32_t i = 0; i < V * K; i++) S[(h * V * K) + i] *= dec;
      for (uint32_t p = 0; p < P; p++) {
        double kn = 0.0;
        for (uint32_t i = 0; i < K; i++) {
          double kv = row[k_off + (h * P + p) * K + i];
          kn += kv * kv;
        }
        double kinv = 1.0 / sqrt(kn + 1e-6);
        double beta = h_sig(beta_raw[t * (H * P) + h * P + p]);
        for (uint32_t v = 0; v < V; v++) {
          double proj = 0.0;
          for (uint32_t i = 0; i < K; i++)
            proj += S[(h * V + v) * K + i] * (row[k_off + (h * P + p) * K + i] * kinv);
          double delta = (row[v_off + (h * P + p) * V + v] - proj) * beta;
          for (uint32_t i = 0; i < K; i++)
            S[(h * V + v) * K + i] += delta * (row[k_off + (h * P + p) * K + i] * kinv);
        }
      }
      for (uint32_t v = 0; v < V; v++) {
        double o = 0.0;
        for (uint32_t i = 0; i < K; i++) o += S[(h * V + v) * K + i] * (row[h * K + i] * qinv);
        raw_o[(t * H + h) * V + v] = (float) o;
      }
    }
  }
  out_final.resize(len * H * V);
  for (uint32_t t = 0; t < len; t++) {
    for (uint32_t h = 0; h < H; h++) {
      double ss = 0.0;
      for (uint32_t d = 0; d < V; d++) {
        double g = raw_o[(t * H + h) * V + d] * h_silu(z_in[(t * H + h) * V + d]);
        ss += g * g;
      }
      double inv = 1.0 / sqrt(ss / V + 1e-5);
      for (uint32_t d = 0; d < V; d++) {
        double g = raw_o[(t * H + h) * V + d] * h_silu(z_in[(t * H + h) * V + d]);
        out_final[(t * H + h) * V + d] = (float) (g * inv * o_w[h * V + d]);
      }
    }
  }
}

static void test_gdp_one(float decay_min, uint32_t len) {
  const uint32_t H = 4, K = 128, V = 64, P = 3, k_conv = 4, n_slots = 9;
  const uint32_t d_conv = H * K + H * P * K + H * P * V;

  std::vector<float> qkv_in(len * d_conv), conv_w(d_conv * k_conv), decay_raw(len * H), beta_raw(len * H * P),
      a_log(H), dt_bias(H), z_in(len * H * V), o_w(H * V);
  for (auto& v : qkv_in) v = frand(-1.0f, 1.0f);
  for (auto& v : conv_w) v = frand(-0.5f, 0.5f);
  for (auto& v : decay_raw) v = std::isfinite(decay_min) ? frand(-2.0f, 40.0f) : frand(-2.0f, 2.0f);
  for (auto& v : beta_raw) v = frand(-2.0f, 2.0f);
  for (auto& v : a_log) v = std::isfinite(decay_min) ? frand(0.0f, 1.5f) : frand(-2.0f, 0.5f);
  for (auto& v : dt_bias) v = frand(-1.0f, 1.0f);
  for (auto& v : z_in) v = frand(-2.0f, 2.0f);
  for (auto& v : o_w) v = frand(0.5f, 1.5f);

  std::vector<float> ref_out;
  cpu_gdp_ref(qkv_in, conv_w, decay_raw, beta_raw, a_log, dt_bias, decay_min, z_in, o_w, len, H, K, V, P, k_conv,
              ref_out);

  float *dqkv_in = d_up(qkv_in), *dconv_w = d_up(conv_w), *ddec = d_up(decay_raw), *dbeta = d_up(beta_raw),
        *dalog = d_up(a_log), *ddtb = d_up(dt_bias), *dz = d_up(z_in), *dow = d_up(o_w);
  float *dqkv_out = d_alloc<float>(len * d_conv), *do_raw = d_alloc<float>(len * H * V),
        *do_fin = d_alloc<float>(len * H * V);
  float *dconv_st = d_alloc<float>(n_slots * d_conv * (k_conv - 1)),
        *dssm_st = d_alloc<float>(n_slots * H * V * K);

  // 1. Full prefill of len=13 tokens
  uint32_t *doff = d_up(std::vector<uint32_t>{0}), *dlen = d_up(std::vector<uint32_t>{len});
  int32_t* dpos0 = d_up(std::vector<int32_t>{-1});
  float** dconv_ptrs = d_up(std::vector<float*>{dconv_st});
  float** dssm_ptrs = d_up(std::vector<float*>{dssm_st});
  M5GdpBatch b = {1, doff, dlen, dpos0, n_slots, dconv_ptrs, dssm_ptrs, len};

  CHECK(m5_gdp_conv_silu(&b, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out, nullptr));
  CHECK(m5_gdp_recur(&b, dqkv_out, ddec, dbeta, dalog, ddtb, decay_min, H, K, V, P, false, do_raw, nullptr));
  CHECK(m5_gdp_o_gate_norm(do_raw, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto prefill_out = d_dn(do_fin, len * H * V);
  float err = max_abs(prefill_out, ref_out);
  CHECK(err < 2e-5f);

  // 1b. Verify fused conv_norm_gates + prenorm=true recur is 0-ULP bit-exact with split path (both in-place & packed)!
  float *ddec_p = d_up(decay_raw), *dbeta_p = d_up(beta_raw), *do_pre = d_alloc<float>(len * H * V);
  CHECK(m5_gdp_conv_norm_gates(&b, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out, nullptr, ddec_p, dbeta_p, dalog, ddtb,
                               decay_min, H, K, V, P, len, nullptr));
  CHECK(m5_gdp_recur(&b, dqkv_out, ddec_p, dbeta_p, dalog, ddtb, decay_min, H, K, V, P, true, do_pre, nullptr));
  CHECK(m5_gdp_o_gate_norm(do_pre, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  check_bit_exact(prefill_out, d_dn(do_fin, len * H * V), "gdp fused conv_norm_gates == split");
  std::vector<float> db_pack(len * (H + H * P));
  for (uint32_t t = 0; t < len; t++) {
    memcpy(&db_pack[t * (H + H * P)], &decay_raw[t * H], H * sizeof(float));
    memcpy(&db_pack[t * (H + H * P) + H], &beta_raw[t * (H * P)], H * P * sizeof(float));
  }
  float* ddb_pack = d_up(db_pack);
  CHECK(m5_gdp_conv_norm_gates(&b, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out, ddb_pack, ddec_p, dbeta_p, dalog, ddtb,
                               decay_min, H, K, V, P, len, nullptr));
  CHECK(m5_gdp_recur(&b, dqkv_out, ddec_p, dbeta_p, dalog, ddtb, decay_min, H, K, V, P, true, do_pre, nullptr));
  CHECK(m5_gdp_o_gate_norm(do_pre, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  check_bit_exact(prefill_out, d_dn(do_fin, len * H * V), "gdp packed db conv_norm_gates == split");
  d_free(ddb_pack);
  d_free(ddec_p); d_free(dbeta_p); d_free(do_pre);

  // 2. Token-by-token decode (13 single-token calls) -> MUST be 0-ULP bit-exact with prefill!
  float *dconv_st2 = d_alloc<float>(n_slots * d_conv * (k_conv - 1)),
        *dssm_st2 = d_alloc<float>(n_slots * H * V * K);
  float *dqkv_out2 = d_alloc<float>(len * d_conv), *do_raw2 = d_alloc<float>(len * H * V),
        *do_fin2 = d_alloc<float>(len * H * V);
  float** dconv_ptrs2 = d_up(std::vector<float*>{dconv_st2});
  float** dssm_ptrs2 = d_up(std::vector<float*>{dssm_st2});
  for (uint32_t t = 0; t < len; t++) {
    uint32_t one = 1, off = t;
    int32_t p0 = (int32_t) t - 1;
    HIP_CHECK(hipMemcpy(doff, &off, 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dlen, &one, 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dpos0, &p0, 4, hipMemcpyHostToDevice));
    M5GdpBatch bt = {1, doff, dlen, dpos0, n_slots, dconv_ptrs2, dssm_ptrs2, 1};
    CHECK(m5_gdp_conv_silu(&bt, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out2, nullptr));
    CHECK(m5_gdp_recur(&bt, dqkv_out2, ddec, dbeta, dalog, ddtb, decay_min, H, K, V, P, false, do_raw2, nullptr));
  }
  CHECK(m5_gdp_o_gate_norm(do_raw2, dz, dow, 1e-5f, len, H, V, do_fin2, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto decode_out = d_dn(do_fin2, len * H * V);
  check_bit_exact(prefill_out, decode_out, "gdp prefill == decode");

  // 3. Ring-buffer rollback: from pos len-1, roll back 5 tokens and replay last 5 tokens!
  uint32_t off_rb = len - 5u, len_rb = 5;
  int32_t p0_rb = (int32_t) off_rb - 1;
  HIP_CHECK(hipMemcpy(doff, &off_rb, 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dlen, &len_rb, 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dpos0, &p0_rb, 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(do_raw, 0, len * H * V * sizeof(float)));
  M5GdpBatch brb = {1, doff, dlen, dpos0, n_slots, dconv_ptrs, dssm_ptrs, len_rb};
  CHECK(m5_gdp_conv_silu(&brb, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out, nullptr));
  CHECK(m5_gdp_recur(&brb, dqkv_out, ddec, dbeta, dalog, ddtb, decay_min, H, K, V, P, false, do_raw, nullptr));
  CHECK(m5_gdp_o_gate_norm(do_raw, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto rb_out = d_dn(do_fin, len * H * V);
  std::vector<float> tail_ref(prefill_out.begin() + off_rb * H * V, prefill_out.end());
  std::vector<float> tail_rb(rb_out.begin() + off_rb * H * V, rb_out.end());
  check_bit_exact(tail_ref, tail_rb, "gdp rollback + replay");

  // 3b. Continuing prefill == one step, outputs and conv ring, split and prenorm paths both: two steps (the second at
  // pos0 >= 0, long enough to span several conv chunks so a later chunk's ring save lands on slot pos0 % n_slots),
  // and token by token (decode: every ring save reads the previous step's taps).
  const auto conv_ring_ref = d_dn(dconv_st2, n_slots * d_conv * (k_conv - 1));
  for (int mode = 0; mode < 4; mode++) {
    const int pre = mode & 1, per_tok = mode >> 1;
    std::vector<uint32_t> lens;
    if (per_tok)
      lens.assign(len, 1u);
    else
      lens = {len / 8u + 1u, len - (len / 8u + 1u)};
    {
      float *dcs = d_alloc<float>(n_slots * d_conv * (k_conv - 1)), *dss = d_alloc<float>(n_slots * H * V * K);
      float *ddc = d_up(decay_raw), *dbc = d_up(beta_raw);
      float **dcp = d_up(std::vector<float*>{dcs}), **dsp = d_up(std::vector<float*>{dss});
      HIP_CHECK(hipMemset(do_raw, 0, len * H * V * sizeof(float)));
      const uint32_t zero = 0;
      uint64_t t0 = 0;  // each step's rows start at 0 of its own buffers, as in the engine
      for (size_t part = 0; part < lens.size(); t0 += lens[part], part++) {
        const int32_t p0 = (int32_t) t0 - 1;
        HIP_CHECK(hipMemcpy(doff, &zero, 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dlen, &lens[part], 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dpos0, &p0, 4, hipMemcpyHostToDevice));
        M5GdpBatch bp = {1, doff, dlen, dpos0, n_slots, dcp, dsp, lens[part]};
        const float* qi = dqkv_in + t0 * d_conv;
        float *qo = dqkv_out + t0 * d_conv, *dec = (pre ? ddc : ddec) + t0 * H, *bet = (pre ? dbc : dbeta) + t0 * H * P;
        if (pre) {
          CHECK(m5_gdp_conv_norm_gates(&bp, qi, dconv_w, d_conv, k_conv, qo, nullptr, dec, bet, dalog, ddtb, decay_min,
                                       H, K, V, P, lens[part], nullptr));
        } else {
          CHECK(m5_gdp_conv_silu(&bp, qi, dconv_w, d_conv, k_conv, qo, nullptr));
        }
        CHECK(m5_gdp_recur(&bp, qo, dec, bet, dalog, ddtb, decay_min, H, K, V, P, pre != 0, do_raw + t0 * H * V,
                           nullptr));
      }
      CHECK(m5_gdp_o_gate_norm(do_raw, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
      HIP_CHECK(hipDeviceSynchronize());
      static const char* const tags[4][2] = {{"gdp 2-step prefill", "gdp 2-step conv ring"},
                                             {"gdp prenorm 2-step prefill", "gdp prenorm 2-step conv ring"},
                                             {"gdp per-token", "gdp per-token conv ring"},
                                             {"gdp prenorm per-token", "gdp prenorm per-token conv ring"}};
      check_bit_exact(prefill_out, d_dn(do_fin, len * H * V), tags[mode][0]);
      check_bit_exact(conv_ring_ref, d_dn(dcs, n_slots * d_conv * (k_conv - 1)), tags[mode][1]);
      d_free(dcs); d_free(dss); d_free(ddc); d_free(dbc); d_free(dcp); d_free(dsp);
    }
  }

  // 3c. Per-token decode batched with a fresh 40-token sequence (a lane prefilling beside one decoding): the batch's
  // max_len > kConvChunk takes the chunked conv kernel, whose ring saves for the 1-token lane read the previous taps.
  {
    const uint32_t L2 = 40;
    std::vector<float> fill_q(L2 * d_conv), fill_d(L2 * H), fill_b(L2 * H * P);
    for (auto& v : fill_q) v = frand(-1.0f, 1.0f);
    for (auto& v : fill_d) v = frand(-2.0f, 2.0f);
    for (auto& v : fill_b) v = frand(-2.0f, 2.0f);
    float *dcs = d_alloc<float>(n_slots * d_conv * (k_conv - 1)), *dss = d_alloc<float>(n_slots * H * V * K);
    float *dcs_f = d_alloc<float>(n_slots * d_conv * (k_conv - 1)), *dss_f = d_alloc<float>(n_slots * H * V * K);
    float **dcp = d_up(std::vector<float*>{dcs, dcs_f}), **dsp = d_up(std::vector<float*>{dss, dss_f});
    float *mq = d_alloc<float>((1 + L2) * d_conv), *mqo = d_alloc<float>((1 + L2) * d_conv);
    float *md = d_alloc<float>((1 + L2) * H), *mb = d_alloc<float>((1 + L2) * H * P);
    float *mo = d_alloc<float>((1 + L2) * H * V);
    HIP_CHECK(hipMemcpy(mq + d_conv, fill_q.data(), L2 * d_conv * 4, hipMemcpyHostToDevice));
    uint32_t *moff = d_up(std::vector<uint32_t>{0, 1}), *mlen = d_up(std::vector<uint32_t>{1, L2});
    int32_t* mpos = d_up(std::vector<int32_t>{-1, -1});
    HIP_CHECK(hipMemset(do_raw, 0, len * H * V * sizeof(float)));
    for (uint32_t t = 0; t < len; t++) {
      const int32_t p0 = (int32_t) t - 1;
      HIP_CHECK(hipMemcpy(mpos, &p0, 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(mq, &qkv_in[t * d_conv], d_conv * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(md, &decay_raw[t * H], H * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(md + H, fill_d.data(), L2 * H * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(mb, &beta_raw[t * H * P], H * P * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(mb + H * P, fill_b.data(), L2 * H * P * 4, hipMemcpyHostToDevice));
      M5GdpBatch bm = {2, moff, mlen, mpos, n_slots, dcp, dsp, L2};
      CHECK(m5_gdp_conv_silu(&bm, mq, dconv_w, d_conv, k_conv, mqo, nullptr));
      CHECK(m5_gdp_recur(&bm, mqo, md, mb, dalog, ddtb, decay_min, H, K, V, P, false, mo, nullptr));
      HIP_CHECK(hipMemcpy(do_raw + t * H * V, mo, H * V * 4, hipMemcpyDeviceToDevice));
    }
    CHECK(m5_gdp_o_gate_norm(do_raw, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    check_bit_exact(prefill_out, d_dn(do_fin, len * H * V), "gdp per-token beside a prefill");
    check_bit_exact(conv_ring_ref, d_dn(dcs, n_slots * d_conv * (k_conv - 1)), "gdp per-token beside a prefill ring");
    d_free(dcs); d_free(dss); d_free(dcs_f); d_free(dss_f); d_free(dcp); d_free(dsp);
    d_free(mq); d_free(mqo); d_free(md); d_free(mb); d_free(mo); d_free(moff); d_free(mlen); d_free(mpos);
  }

  // 4. Multi-sequence batching invariance (2 sequences with different lengths in one batch)
  std::vector<float> qkv_b2(2 * len * d_conv), dec_b2(2 * len * H), beta_b2(2 * len * H * P);
  memcpy(qkv_b2.data(), qkv_in.data(), len * d_conv * sizeof(float));
  memcpy(qkv_b2.data() + len * d_conv, qkv_in.data(), len * d_conv * sizeof(float));
  memcpy(dec_b2.data(), decay_raw.data(), len * H * sizeof(float));
  memcpy(dec_b2.data() + len * H, decay_raw.data(), len * H * sizeof(float));
  memcpy(beta_b2.data(), beta_raw.data(), len * H * P * sizeof(float));
  memcpy(beta_b2.data() + len * H * P, beta_raw.data(), len * H * P * sizeof(float));
  float *dq2 = d_up(qkv_b2), *dd2 = d_up(dec_b2), *db2 = d_up(beta_b2);
  float *dqo2 = d_alloc<float>(2 * len * d_conv), *dor2 = d_alloc<float>(2 * len * H * V);
  uint32_t *doff2 = d_up(std::vector<uint32_t>{0, len}), *dlen2 = d_up(std::vector<uint32_t>{len, len});
  int32_t* dpos2 = d_up(std::vector<int32_t>{-1, -1});
  float** dcp2 = d_up(std::vector<float*>{dconv_st, dconv_st2});
  float** dsp2 = d_up(std::vector<float*>{dssm_st, dssm_st2});
  M5GdpBatch b2 = {2, doff2, dlen2, dpos2, n_slots, dcp2, dsp2, len};
  CHECK(m5_gdp_conv_silu(&b2, dq2, dconv_w, d_conv, k_conv, dqo2, nullptr));
  CHECK(m5_gdp_recur(&b2, dqo2, dd2, db2, dalog, ddtb, decay_min, H, K, V, P, false, dor2, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto raw_solo = d_dn(do_raw2, len * H * V);
  auto raw_batch = d_dn(dor2, 2 * len * H * V);
  check_bit_exact(raw_solo, std::vector<float>(raw_batch.begin(), raw_batch.begin() + len * H * V), "gdp batch seq0");
  check_bit_exact(raw_solo, std::vector<float>(raw_batch.begin() + len * H * V, raw_batch.end()), "gdp batch seq1");

  d_free(dqkv_in); d_free(dconv_w); d_free(ddec); d_free(dbeta); d_free(dalog); d_free(ddtb);
  d_free(dz); d_free(dow); d_free(dqkv_out); d_free(do_raw); d_free(do_fin);
  d_free(dconv_st); d_free(dssm_st); d_free(doff); d_free(dlen); d_free(dpos0);
  d_free(dconv_ptrs); d_free(dssm_ptrs); d_free(dconv_st2); d_free(dssm_st2);
  d_free(dqkv_out2); d_free(do_raw2); d_free(do_fin2); d_free(dconv_ptrs2); d_free(dssm_ptrs2);
  d_free(dq2); d_free(dd2); d_free(db2); d_free(dqo2); d_free(dor2);
  d_free(doff2); d_free(dlen2); d_free(dpos2); d_free(dcp2); d_free(dsp2);
  printf("PASS gdp (len=%u, decay_min=%.1f, max_abs=%.2e, 0-ULP prefill==decode==rollback==batch)\n", len, decay_min, err);
}

static void test_gdp_chunked() {
  const uint32_t H = 4, K = 128, V = 64, P = 3, k_conv = 4, n_slots = 17;
  const uint32_t d_conv = H * K + H * P * K + H * P * V, HV = H * V;
  const float decay_min = -20.0f, eps = 1e-5f;
  const uint32_t cases[][2] = {{257u, 0u}, {260u, 13u}, {512u, 0u}, {600u, 13u}};
  for (const auto& c : cases) {
    const uint32_t len = c[0];
    const int32_t pos0 = c[1] ? (int32_t) c[1] : -1;
    std::vector<float> qkv_in(len * d_conv), conv_w(d_conv * k_conv), decay_raw(len * H), beta_raw(len * H * P),
        a_log(H), dt_bias(H), z_in(len * HV), o_w(HV),
        init_conv(n_slots * d_conv * (k_conv - 1)), init_ssm(n_slots * H * V * K);
    for (auto& v : qkv_in) v = frand(-1.0f, 1.0f);
    for (auto& v : conv_w) v = frand(-0.5f, 0.5f);
    for (auto& v : decay_raw) v = frand(-2.0f, 30.0f);
    for (auto& v : beta_raw) v = frand(-2.0f, 2.0f);
    for (auto& v : a_log) v = frand(0.0f, 1.2f);
    for (auto& v : dt_bias) v = frand(-1.0f, 1.0f);
    for (auto& v : z_in) v = frand(-2.0f, 2.0f);
    for (auto& v : o_w) v = frand(0.5f, 1.5f);
    for (auto& v : init_conv) v = frand(-0.5f, 0.5f);
    for (auto& v : init_ssm) v = frand(-0.2f, 0.2f);
    std::vector<float> db_pack(len * (H + H * P));
    for (uint32_t t = 0; t < len; t++) {
      memcpy(&db_pack[t * (H + H * P)], &decay_raw[t * H], H * sizeof(float));
      memcpy(&db_pack[t * (H + H * P) + H], &beta_raw[t * (H * P)], H * P * sizeof(float));
    }
    const uint32_t rows16 = (len + 15u) & ~15u;
    float *dqkv_in = d_up(qkv_in), *dconv_w = d_up(conv_w), *dalog = d_up(a_log), *ddtb = d_up(dt_bias),
          *dz = d_up(z_in), *dow = d_up(o_w);
    const uint32_t chk_rows =
#if defined(__CUDACC__)
        len;
#else
        256u;
#endif
    float *dqkv_ref = d_alloc<float>(len * d_conv), *dqkv_chk = d_alloc<float>(chk_rows * d_conv);
    float *do_ref = d_alloc<float>(len * HV), *do_chk = d_alloc<float>(chk_rows * HV);
    float *dog_ref = d_alloc<float>(len * HV), *dog_chk = d_alloc<float>(len * HV);
    float *ddec_r = d_alloc<float>(len * H), *dbet_r = d_alloc<float>(len * H * P);
    float *ddec_c = d_alloc<float>(len * H), *dbet_c = d_alloc<float>(len * H * P);
    float *dcs_r = d_up(init_conv), *dss_r = d_up(init_ssm);
    float *dcs_c = d_up(init_conv), *dss_c = d_up(init_ssm);
    uint32_t *doff = d_up(std::vector<uint32_t>{0}), *dlen = d_up(std::vector<uint32_t>{len});
    int32_t* dpos0 = d_up(std::vector<int32_t>{pos0});
    float **dcp_r = d_up(std::vector<float*>{dcs_r}), **dsp_r = d_up(std::vector<float*>{dss_r});
    float **dcp_c = d_up(std::vector<float*>{dcs_c}), **dsp_c = d_up(std::vector<float*>{dss_c});
    _Float16 *dx16_r = d_alloc<_Float16>((size_t) rows16 * HV), *dx16_c = d_alloc<_Float16>((size_t) rows16 * HV);
    int32_t *dov_r = d_alloc<int32_t>(1), *dov_c = d_alloc<int32_t>(1);
    HIP_CHECK(hipMemset(dov_r, 0, 4));
    HIP_CHECK(hipMemset(dov_c, 0, 4));
    HIP_CHECK(hipMemset(dx16_r, 0x5A, (size_t) rows16 * HV * 2));
    HIP_CHECK(hipMemset(dx16_c, 0x5A, (size_t) rows16 * HV * 2));
    const Q4xX16 sd_r = {dx16_r, dov_r, HV, 0}, sd_c = {dx16_c, dov_c, HV, 0};
    M5GdpBatch br = {1, doff, dlen, dpos0, n_slots, dcp_r, dsp_r, len};
    M5GdpBatch bc = {1, doff, dlen, dpos0, n_slots, dcp_c, dsp_c, len};

    // Place db_pack directly in dog_ref / dog_chk to verify aliasing db_packed == og_out is 0-ULP safe!
    HIP_CHECK(hipMemcpy(dog_ref, db_pack.data(), db_pack.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dog_chk, db_pack.data(), db_pack.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(m5_gdp_conv_norm_gates(&br, dqkv_in, dconv_w, d_conv, k_conv, dqkv_ref, dog_ref, ddec_r, dbet_r, dalog, ddtb,
                                 decay_min, H, K, V, P, len, nullptr));
    CHECK(m5_gdp_recur(&br, dqkv_ref, ddec_r, dbet_r, dalog, ddtb, decay_min, H, K, V, P, true, do_ref, nullptr));
    CHECK(m5_gdp_o_gate_norm(do_ref, dz, dow, eps, len, H, V, dog_ref, &sd_r, nullptr));
    CHECK(m5_gdp_prefill_chunked(&bc, dqkv_in, dconv_w, d_conv, k_conv, dqkv_chk, dog_chk, ddec_c, dbet_c, dalog, ddtb,
                                 decay_min, H, K, V, P, dz, dow, eps, len, do_chk, dog_chk, &sd_c, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    check_bit_exact(d_dn(dog_ref, len * HV), d_dn(dog_chk, len * HV), "gdp chunked og_out (aliased db_packed)");
    check_bit_exact(d_dn(dcs_r, init_conv.size()), d_dn(dcs_c, init_conv.size()), "gdp chunked conv_ring");
    check_bit_exact(d_dn(dss_r, init_ssm.size()), d_dn(dss_c, init_ssm.size()), "gdp chunked ssm_ring");
    CHECK(d_dn(dov_r, 1)[0] == d_dn(dov_c, 1)[0]);
    CHECK(d_dn((const uint16_t*) dx16_r, (size_t) rows16 * HV) == d_dn((const uint16_t*) dx16_c, (size_t) rows16 * HV));

    d_free(dqkv_in); d_free(dconv_w); d_free(dalog); d_free(ddtb); d_free(dz); d_free(dow);
    d_free(dqkv_ref); d_free(dqkv_chk); d_free(do_ref); d_free(do_chk); d_free(dog_ref); d_free(dog_chk);
    d_free(ddec_r); d_free(dbet_r); d_free(ddec_c); d_free(dbet_c);
    d_free(dcs_r); d_free(dss_r); d_free(dcs_c); d_free(dss_c);
    d_free(doff); d_free(dlen); d_free(dpos0); d_free(dcp_r); d_free(dsp_r); d_free(dcp_c); d_free(dsp_c);
    d_free(dx16_r); d_free(dx16_c); d_free(dov_r); d_free(dov_c);
  }
  printf("PASS gdp_prefill_chunked (len=257,260,512,600, pos0=-1/13, aliased db_packed, 0-ULP + rings + x16)\n");
}

static void test_gdp() {
  test_gdp_one(-INFINITY, 13);
  test_gdp_one(-20.0f, 97);  // Flash-422B decay_min + chunked conv (> kConvChunk=32)!
  test_gdp_chunked();
}

static void test_fused_crelu2_mm() {
  // 1. Dense mm_tokens_clamped_relu2_x16 == mm_tokens_x16 + m5_clamped_relu2 (0-ULP bit-exact, pad rows & overflow)
  constexpr uint32_t kR = 128u, kC = 4096u, kMaxN = 257u, kMaxN16 = (kMaxN + 15u) & ~15u;
  constexpr float kClamp = 16.0f;
  std::vector<float> xh((size_t) kMaxN * kC);
  for (float& v : xh) v = frand(-0.6f, 0.6f);
  float* dx = d_up(xh);
  void *dx16 = d_alloc<_Float16>((size_t) kMaxN16 * kC), *dref = d_alloc<_Float16>((size_t) kMaxN16 * kR),
       *dgot = d_alloc<_Float16>((size_t) kMaxN16 * kR);
  float* dy = d_alloc<float>((size_t) kMaxN * kR);
  int32_t *dov0 = d_alloc<int32_t>(1), *dov1 = d_alloc<int32_t>(1);
  struct DCase { uint32_t type, bval, bsz; const char* name; };
  const DCase dcases[] = {
      {30u, 1u, 2u, "BF16"},   {QUANT_BF16R, 1u, 2u, "BF16R"}, {43u, 32u, 33u, "MXFP8"},
      {8u, 32u, 34u, "Q8_0"},  {13u, 256u, 176u, "Q5_K"},      {QUANT_Q5_KR, 256u, 176u, "Q5_KR"},
  };
  for (const DCase& dc : dcases) {
    CHECK(mm_clamped_relu2_x16_ok(dc.type, kR, kC));
    const uint32_t src_t = dc.type == QUANT_BF16R ? 30u : (dc.type == QUANT_Q5_KR ? 13u : dc.type);
    const uint64_t nb = (uint64_t) kR * (kC / dc.bval), raw_b = nb * dc.bsz;
    std::vector<uint8_t> wh(raw_b);
    for (size_t i = 0; i < wh.size(); i++) wh[i] = (uint8_t) ((i * 59u + 13u) ^ (i >> 4));
    if (src_t == 30u) {
      for (uint64_t i = 0; i < nb; i++) {
        const float f = frand(-0.25f, 0.25f);
        uint32_t u;
        memcpy(&u, &f, 4);
        uint16_t b = (uint16_t) (u >> 16);
        memcpy(wh.data() + i * 2u, &b, 2);
      }
    } else if (src_t == 43u) {
      for (uint64_t b = 0; b < nb; b++) {
        uint8_t* p = wh.data() + b * 33u;
        p[0] = (uint8_t) (115u + (b % 8u));
        for (uint32_t j = 1; j < 33u; j++)
          if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;
      }
    } else if (src_t == 8u || src_t == 13u) {
      for (uint64_t b = 0; b < nb; b++) {
        uint8_t* p = wh.data() + b * dc.bsz;
        uint16_t h = (uint16_t) (((b & 1u) ? 0x8000u : 0u) | (0x1A00u + (b & 0x03FFu)));
        memcpy(p, &h, 2);
        if (src_t == 13u) memcpy(p + 2, &h, 2);
      }
    }
    uint8_t* dw_raw = d_up(wh);
    uint8_t* dw = dw_raw;
    if (dc.type == QUANT_BF16R) {
      dw = d_alloc<uint8_t>(raw_b);
      CHECK(quant_repack_bf16r(dw_raw, kR, kC, dw, nullptr));
    } else if (dc.type == QUANT_Q5_KR) {
      dw = d_alloc<uint8_t>(QUANT_Q5_KR_BYTES(kR, kC));
      CHECK(quant_repack_q5k(dw_raw, kR, kC, dw, nullptr));
    }
    for (uint32_t nt : {65u, 128u, kMaxN}) {
      const uint32_t nt16 = (nt + 15u) & ~15u;
      HIP_CHECK(hipMemset(dov0, 0, 4));
      HIP_CHECK(hipMemset(dov1, 0, 4));
      HIP_CHECK(hipMemset(dref, 0xA5, (size_t) nt16 * kR * 2));
      HIP_CHECK(hipMemset(dgot, 0x5A, (size_t) nt16 * kR * 2));
      CHECK(mm_x16_whole(dx, kC, nt, kC, dx16, dov0, nullptr));
      const Q4xX16 side = {dref, dov0, kR, 0};
      CHECK(mm_tokens_x16(dc.type, dw, kR, dy, kR, nullptr, 0, nullptr, 0, kC, dx16, nt, nullptr) &&
            m5_clamped_relu2(dy, nt, kR, kClamp, nullptr, nullptr, &side, nullptr));
      CHECK(mm_tokens_clamped_relu2_x16(dc.type, dw, kR, kC, dx16, nt, kClamp, dgot, dov1, nullptr));
      HIP_CHECK(hipDeviceSynchronize());
      CHECK(d_dn(dov0, 1)[0] == 0 && d_dn(dov1, 1)[0] == 0);
      auto hr = d_dn((const uint16_t*) dref, (size_t) nt16 * kR);
      auto hg = d_dn((const uint16_t*) dgot, (size_t) nt16 * kR);
      for (uint32_t t = 0; t < nt16; t++)
        for (uint32_t r = 0; r < kR; r++) {
          const uint64_t xi = (uint64_t) (t / 16u) * (kR / 16u) * 256u + (uint64_t) (r / 16u) * 256u +
                              (uint64_t) (t % 16u) * 16u + (r % 16u);
          const uint16_t want = t < nt ? hr[xi] : 0u;
          if (hg[xi] != want) {
            fprintf(stderr, "MISMATCH %s nt=%u t=%u r=%u got=0x%04x want=0x%04x\n", dc.name, nt, t, r, hg[xi], want);
            exit(1);
          }
        }
    }
    if (dw != dw_raw) d_free(dw);
    d_free(dw_raw);
  }
  d_free(dx); d_free(dx16); d_free(dref); d_free(dgot); d_free(dy); d_free(dov0); d_free(dov1);

  // 2. Grouped mm_group_clamped_relu2 (MXFP4 + MXFP8, all regimes CT=1 / 1,1,4,2 / 2,1,2,4 / 2,2,2,4 + n_mat>=16)
  constexpr uint32_t gR = 128u, gC = 768u, gNx = 96u, gMaxMat = 20u, gMaxNt = 128u;
  constexpr uint32_t gMaxSlots = gMaxMat * gMaxNt;
  for (uint32_t gtype : {39u, 43u}) {
    CHECK(mm_group_clamped_relu2_ok(gtype, gR, gC));
    const uint32_t bsz = gtype == 39u ? 17u : 33u;
    const uint64_t bpr = (uint64_t) (gC / 32u) * bsz, mat_b = (uint64_t) gR * bpr;
    std::vector<uint8_t> wh(gMaxMat * mat_b);
    for (size_t i = 0; i < wh.size(); i++) wh[i] = (uint8_t) ((i * 43u + 9u) ^ (i >> 3));
    for (uint64_t m = 0; m < gMaxMat; m++)
      for (uint64_t r = 0; r < gR; r++)
        for (uint64_t b = 0; b < gC / 32u; b++) {
          uint8_t* p = wh.data() + m * mat_b + r * bpr + b * bsz;
          p[0] = (uint8_t) ((r == 0 && b == 0) ? 102u : (115u + ((r * 7u + b + m) % 8u)));
          if (gtype == 43u)
            for (uint32_t j = 1; j < 33u; j++)
              if ((p[j] & 0x7Fu) == 0x7Fu) p[j] &= 0xFEu;
        }
    std::vector<float> xh((size_t) gNx * gC);
    for (float& v : xh) v = frand(-0.5f, 0.5f);
    uint8_t* wd = d_up(wh);
    float *xd = d_up(xh), *eu = d_alloc<float>((size_t) gMaxSlots * gR), *dsc = d_alloc<float>(gMaxSlots);
    void *x16 = d_alloc<_Float16>((size_t) gNx * gC), *xe_in = d_alloc<_Float16>((size_t) gMaxSlots * gC),
         *xe_ref = d_alloc<_Float16>((size_t) gMaxSlots * gR), *xe_got = d_alloc<_Float16>((size_t) gMaxSlots * gR);
    int32_t *ov0 = d_alloc<int32_t>(1), *ov1 = d_alloc<int32_t>(1), *dcnt = d_alloc<int32_t>(gMaxMat),
            *dgidx = d_alloc<int32_t>(gMaxSlots), *dhidx = d_alloc<int32_t>(gMaxSlots);
    uint32_t *dxo = d_alloc<uint32_t>(gMaxMat), *dyo = d_alloc<uint32_t>(gMaxMat);
    std::vector<const void*> hw(gMaxMat);
    for (uint32_t m = 0; m < gMaxMat; m++) hw[m] = wd + m * mat_b;
    const void** dw = d_up(hw);
    HIP_CHECK(hipMemset(ov0, 0, 4));
    CHECK(mm_x16_whole(xd, gC, gNx, gC, x16, ov0, nullptr));
    struct GRun { uint32_t nmat, nt; };
    const GRun runs[] = {{3u, 7u}, {20u, 7u}, {3u, 23u}, {3u, 49u}, {3u, 97u}, {3u, 128u}};
    for (const GRun& gr : runs) {
      const uint32_t nt16 = (gr.nt + 15u) & ~15u, slots = gr.nmat * nt16;
      std::vector<int32_t> hcnt(gr.nmat), hgidx(slots, -1), hhidx(slots, -1);
      std::vector<uint32_t> hxo(gr.nmat), hyo(gr.nmat);
      std::vector<float> hsc(slots, 1.0f);
      uint32_t p = 0;
      for (uint32_t m = 0; m < gr.nmat; m++) {
        const uint32_t c = (gr.nt == 7u && m == 1u) ? 0u : (m == 2u && gr.nt > 3u ? gr.nt - 2u : gr.nt);
        hcnt[m] = (int32_t) c, hxo[m] = m * nt16 * gC, hyo[m] = p * gR;
        for (uint32_t t = 0; t < c; t++) {
          hgidx[m * nt16 + t] = (int32_t) ((m * 11u + t * 5u) % gNx);
          hhidx[m * nt16 + t] = (int32_t) (p + t);
          hsc[p + t] = 0.25f + 0.5f * (float) ((p + t) % 5u);
        }
        p += c;
      }
      HIP_CHECK(hipMemcpy(dcnt, hcnt.data(), gr.nmat * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(dxo, hxo.data(), gr.nmat * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(dyo, hyo.data(), gr.nmat * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(dgidx, hgidx.data(), slots * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(dhidx, hhidx.data(), slots * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(dsc, hsc.data(), slots * 4, hipMemcpyHostToDevice));
      for (int use_sc : {0, 1}) {
        HIP_CHECK(hipMemset(ov0, 0, 4));
        HIP_CHECK(hipMemset(ov1, 0, 4));
        HIP_CHECK(hipMemset(xe_ref, 0xA5, (size_t) slots * gR * 2));
        HIP_CHECK(hipMemset(xe_got, 0x5A, (size_t) slots * gR * 2));
        const float* sc = use_sc ? dsc : nullptr;
        CHECK(mm_x16_rows(xd, gC, dgidx, slots, gC, xe_in, ov0, nullptr) &&
              mm_group(gtype, dw, dcnt, gr.nmat, gr.nt, gR, gC, xe_in, dxo, gC, eu, dyo, gR, nullptr) &&
              m5_clamped_relu2_x16_rows(eu, gR, kClamp, sc, dhidx, slots, xe_ref, ov0, nullptr));
        CHECK(mm_group_clamped_relu2(gtype, dw, dcnt, gr.nmat, gr.nt, gR, gC, x16, dxo, dgidx, sc, dyo, kClamp, xe_got,
                                     ov1, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        CHECK(d_dn(ov0, 1)[0] == 0 && d_dn(ov1, 1)[0] == 0);
        auto hr = d_dn((const uint16_t*) xe_ref, (size_t) slots * gR);
        auto hg = d_dn((const uint16_t*) xe_got, (size_t) slots * gR);
        for (uint32_t m = 0; m < gr.nmat; m++) {
          if (!hcnt[m]) continue;
          const uint32_t mt16 = ((uint32_t) hcnt[m] + 15u) & ~15u;
          const size_t off = (size_t) m * nt16 * gR, len = (size_t) mt16 * gR;
          CHECK(memcmp(hr.data() + off, hg.data() + off, len * 2) == 0);
        }
      }
    }
    d_free(wd); d_free(xd); d_free(eu); d_free(dsc); d_free(x16); d_free(xe_in); d_free(xe_ref); d_free(xe_got);
    d_free(ov0); d_free(ov1); d_free(dcnt); d_free(dgidx); d_free(dhidx); d_free(dxo); d_free(dyo); d_free(dw);
  }
  printf("PASS fused_crelu2_mm (dense 6 types + grouped MXFP4/MXFP8 all regimes 0-ULP bit-exact)\n");
}

static void test_o_gate_norm_vdim() {
  for (uint32_t V : {32u, 64u, 128u}) {
    const uint32_t N = 5, H = 8;
    const float eps = 1e-5f;
    std::vector<float> ho(N * H * V), hz(N * H * V), hw(H * V), ref(N * H * V);
    for (float& v : ho) v = frand(-2.0f, 2.0f);
    for (float& v : hz) v = frand(-2.0f, 2.0f);
    for (float& v : hw) v = frand(0.5f, 1.5f);
    for (uint32_t t = 0; t < N; t++)
      for (uint32_t h = 0; h < H; h++) {
        double ss = 0.0;
        for (uint32_t d = 0; d < V; d++) {
          float g = ho[(t * H + h) * V + d] * h_silu(hz[(t * H + h) * V + d]);
          ss += (double) g * g;
        }
        float inv = 1.0f / sqrtf((float) (ss / (double) V) + eps);
        for (uint32_t d = 0; d < V; d++) {
          float g = ho[(t * H + h) * V + d] * h_silu(hz[(t * H + h) * V + d]);
          ref[(t * H + h) * V + d] = g * inv * hw[h * V + d];
        }
      }
    float *d_o = d_up(ho), *d_z = d_up(hz), *d_w = d_up(hw), *d_out = d_alloc<float>(N * H * V),
          *d_out2 = d_alloc<float>(N * H * V);
    CHECK(m5_gdp_o_gate_norm(d_o, d_z, d_w, eps, N, H, V, d_out, nullptr, nullptr));
    CHECK(m5_gdp_o_gate_norm(d_o, d_z, d_w, eps, N, H, V, d_out2, nullptr, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    auto g1 = d_dn(d_out, N * H * V), g2 = d_dn(d_out2, N * H * V);
    CHECK(max_abs(g1, ref) < 1e-5f);
    check_bit_exact(g1, g2, "gdp_o_gate_norm repeatable");
    d_free(d_o); d_free(d_z); d_free(d_w); d_free(d_out); d_free(d_out2);
  }
  printf("PASS gdp_o_gate_norm (V=32/64 reg-cached + V=128 general 0-ULP)\n");
}

static void test_copy_rows() {
  for (uint32_t dim : {3072u, 3075u}) {
    constexpr uint32_t kN = 17;
    std::vector<float> src(kN * dim), zero(kN * dim, 0.0f);
    for (float& v : src) v = frand(-3.0f, 3.0f);
    float* dsrc = d_up(src);
    float* ddst = d_up(zero);
    M5TailCopy cp[kN];
    for (uint32_t i = 0; i < kN; i++) {
      const uint32_t perm = (i * 5u + 3u) % kN;
      cp[i] = {ddst + (size_t) perm * dim, dsrc + (size_t) i * dim};
    }
    CHECK(m5_copy_rows(cp, kN, dim, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    auto got = d_dn(ddst, kN * dim);
    for (uint32_t i = 0; i < kN; i++) {
      const uint32_t perm = (i * 5u + 3u) % kN;
      CHECK(memcmp(got.data() + (size_t) perm * dim, src.data() + (size_t) i * dim, dim * sizeof(float)) == 0);
    }
    d_free(dsrc); d_free(ddst);
  }
  CHECK(!m5_copy_rows(nullptr, 1, 64, nullptr));
  printf("PASS m5_copy_rows (float4 + scalar 0-ULP)\n");
}

static void test_hardening_guards() {
  // P1.1: route_sigmoid with all-NaN or < K finite logits must still return K distinct valid expert IDs
  {
    const uint32_t rn = 2, E = 64, K = 8;
    std::vector<float> rlog(rn * E, NAN), rbias(E, 0.0f);
    // Row 0: all NaN; Row 1: only 3 finite logits, rest NaN
    rlog[1 * E + 10] = 1.0f;
    rlog[1 * E + 20] = 2.0f;
    rlog[1 * E + 30] = -1.0f;
    float *drlog = d_up(rlog), *drbias = d_up(rbias), *drw = d_alloc<float>(rn * K);
    int32_t* drid = d_alloc<int32_t>(rn * K);
    CHECK(m5_route_sigmoid(drlog, drbias, rn, E, K, 1.0f, drid, drw, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    auto rids = d_dn(drid, rn * K);
    for (uint32_t r = 0; r < rn; r++) {
      for (uint32_t k = 0; k < K; k++) {
        const int32_t id = rids[r * K + k];
        CHECK(id >= 0 && id < (int32_t) E);
        for (uint32_t j = 0; j < k; j++) CHECK(rids[r * K + j] != id);
      }
    }
    d_free(drlog); d_free(drbias); d_free(drw); d_free(drid);
  }
  // P1.2 / P1.4: NaN input in clamped_relu2 / clamped_relu2_x16_rows / clamped_relu2_q8 must propagate NaN & set overflow
  {
    const uint32_t cols = 32;
    std::vector<float> hx(cols, 1.0f);
    hx[3] = NAN;
    float *dx = d_up(hx), *dy = d_alloc<float>(cols), *dd = d_alloc<float>(1);
    int8_t* dq = d_alloc<int8_t>(cols);
    int32_t *didx = d_up(std::vector<int32_t>{0}), *dov = d_alloc<int32_t>(1);
    _Float16* dx16 = d_alloc<_Float16>(16u * cols);
    HIP_CHECK(hipMemset(dov, 0, 4));
    const Q4xX16 side = {dx16, dov, cols, 0};
    CHECK(m5_clamped_relu2(dx, 1, cols, 16.0f, nullptr, dy, &side, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    auto hy = d_dn(dy, cols);
    CHECK(std::isnan(hy[3]));
    CHECK(d_dn(dov, 1)[0] != 0);

    HIP_CHECK(hipMemset(dov, 0, 4));
    CHECK(m5_clamped_relu2_x16_rows(dx, cols, 16.0f, nullptr, didx, 1, dx16, dov, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(d_dn(dov, 1)[0] != 0);

    CHECK(m5_clamped_relu2_q8(dx, 1, cols, cols, 16.0f, nullptr, dq, dd, nullptr));
    HIP_CHECK(hipDeviceSynchronize());
    CHECK(std::isnan(d_dn(dd, 1)[0]));

    // P1.8: non-finite clamp_scale (+INF) and negative/NaN eps must be refused
    CHECK(!m5_clamped_relu2(dx, 1, cols, INFINITY, nullptr, dy, nullptr, nullptr));
    CHECK(!m5_clamped_relu2_q8(dx, 1, cols, cols, INFINITY, nullptr, dq, dd, nullptr));
    CHECK(!m5_clamped_relu2_x16_rows(dx, cols, INFINITY, nullptr, didx, 1, dx16, dov, nullptr));
    CHECK(!m5_layernorm(dx, dx, dx, -1.0f, 1, cols, false, dy, nullptr, nullptr));
    CHECK(!m5_layernorm(dx, dx, dx, NAN, 1, cols, false, dy, nullptr, nullptr));
    CHECK(!m5_wide_read_norm(dx, dx, dx, -1.0f, 1, 1, cols, dy, nullptr, nullptr));
    CHECK(!m5_gdp_o_gate_norm(dx, dx, dx, -1.0f, 1, 1, cols, dy, nullptr, nullptr));
    d_free(dx); d_free(dy); d_free(dd); d_free(dq); d_free(didx); d_free(dov); d_free(dx16);
  }
  printf("PASS m5_ops hardening (route NaN distinctness, clamped_relu2 NaN/overflow/q8, clamp_scale/eps guards)\n");
}

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return 77;
  test_wide_residual();
  test_activations_ln_router();
  test_gdp();
  test_o_gate_norm_vdim();
  test_fused_crelu2_mm();
  test_copy_rows();
  test_hardening_guards();
  printf("ALL m5_ops & m5_gdp GPU TESTS PASSED\n");
  return 0;
}
