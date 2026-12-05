// Multi-run batched GPU primitives contract tests:
//   mv_joint (mv.h), lfm3_shortconv_runs (lfm3_ops.h), q4x_qk_runs / q4x_kv_put_runs (q4x_ops.h),
//   attn_core_run_many (attn_core.h, reads-apart / LFM3 decode + sliding + LSA lists).
// Every multi-run call must match running each item alone bit-for-bit, and refuse invalid inputs cleanly.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/lsa_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/ink2/mtp.h"
#include "osmos/model/qtype.h"
}

#define CHECK(c)                                                                  \
  do {                                                                            \
    if (!(c)) {                                                                   \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #c); \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

static uint32_t g_rng = 0x51a7f31du;
static float urnd(float scale = 1.0f) {
  g_rng = g_rng * 1664525u + 1013904223u;
  return ((float) (g_rng >> 8) / 16777216.0f - 0.5f) * 2.0f * scale;
}

template <class T>
static T* dev_up(const std::vector<T>& v) {
  T* d = nullptr;
  CHECK(hipMalloc((void**) &d, v.size() * sizeof(T)) == hipSuccess);
  CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}

template <class T>
static T* dev_zero(size_t n) {
  T* d = nullptr;
  CHECK(hipMalloc((void**) &d, n * sizeof(T)) == hipSuccess);
  CHECK(hipMemset(d, 0, n * sizeof(T)) == hipSuccess);
  return d;
}

template <class T>
static std::vector<T> dev_down(const T* d, size_t n) {
  std::vector<T> v(n);
  CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}

static std::vector<uint8_t> make_weights(uint32_t type, uint32_t rows, uint32_t cols) {
  const QTypeInfo* qi = qtype_info(type);
  CHECK(qi && qi->values && qi->bytes && cols % qi->values == 0);
  const size_t bytes = (size_t) rows * (cols / qi->values) * qi->bytes;
  std::vector<uint8_t> w(bytes);
  if (type == QTYPE_F32) {
    float* f = (float*) w.data();
    for (size_t i = 0; i < (size_t) rows * cols; i++) f[i] = urnd(0.5f);
  } else if (type == QTYPE_BF16) {
    uint16_t* b = (uint16_t*) w.data();
    for (size_t i = 0; i < (size_t) rows * cols; i++) {
      float f = urnd(0.5f);
      uint32_t u;
      std::memcpy(&u, &f, 4);
      b[i] = (uint16_t) (u >> 16);
    }
  } else if (type == QTYPE_Q8_0) {
    for (size_t blk = 0; blk < bytes / 34; blk++) {
      _Float16 sc = (_Float16) (0.01f + std::fabs(urnd(0.05f)));
      std::memcpy(&w[blk * 34], &sc, 2);
      for (int j = 0; j < 32; j++) w[blk * 34 + 2 + j] = (uint8_t) (int8_t) (urnd(120.0f));
    }
  } else {
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t) (g_rng = g_rng * 1664525u + 1013904223u, (g_rng >> 24) & 0x3b);
  }
  return w;
}

static void test_mv_joint() {
  const uint32_t cols = 512;
  const uint32_t slice_rows[4] = {256, 64, 64, 16};
  const uint32_t total_rows = 256 + 64 + 64 + 16;
  const uint32_t types[] = {QTYPE_Q8_0, QTYPE_BF16, QTYPE_F32};
  const uint32_t nts[] = {1, 2, 4, 5, 8, 12, 16, 17, 20, 24, 32, 37, 48, 56, 60};
  constexpr uint32_t kMaxNt = 60;

  for (uint32_t type : types) {
    std::vector<uint8_t> w = make_weights(type, total_rows, cols);
    const QTypeInfo* qi = qtype_info(type);
    const size_t rb = (size_t) (cols / qi->values) * qi->bytes;
    uint8_t* dw = dev_up(w);
    std::vector<float> x(kMaxNt * cols);
    for (auto& v : x) v = urnd(1.0f);
    float* dx = dev_up(x);

    float *ref[4], *got[4], *one = dev_zero<float>(total_rows);
    for (int k = 0; k < 4; k++) {
      ref[k] = dev_zero<float>(kMaxNt * (slice_rows[k] + 8));
      got[k] = dev_zero<float>(kMaxNt * (slice_rows[k] + 8));
    }

    for (uint32_t nt : nts) {
      MvOut outs[4];
      uint32_t off = 0;
      for (int k = 0; k < 4; k++) {
        const uint32_t ys = slice_rows[k] + (k == 1 ? 8 : 0);
        outs[k] = {got[k], slice_rows[k], ys};
        CHECK(hipMemset(ref[k], 0x5a, nt * ys * 4) == hipSuccess);
        CHECK(hipMemset(got[k], 0x5a, nt * ys * 4) == hipSuccess);
        CHECK(mv_strided(type, dw + (size_t) off * rb, slice_rows[k], cols, dx, cols, nt, ref[k], ys, nullptr));
        off += slice_rows[k];
      }
      CHECK(mv_joint(type, dw, cols, dx, cols, nt, outs, 4, nullptr));
      for (int k = 0; k < 4; k++) {
        const uint32_t ys = outs[k].ys;
        const auto a = dev_down(ref[k], (size_t) nt * ys);
        const auto b = dev_down(got[k], (size_t) nt * ys);
        CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
      }
      // also verify last token matches n=1 bit-for-bit across wide tiles (3x12, 3x16)
      if (nt > 8) {
        CHECK(mv_strided(type, dw, slice_rows[0], cols, dx + (size_t) (nt - 1) * cols, cols, 1, one, slice_rows[0],
                         nullptr));
        const auto s1 = dev_down(one, slice_rows[0]);
        const auto sn = dev_down(got[0] + (size_t) (nt - 1) * outs[0].ys, slice_rows[0]);
        CHECK(std::memcmp(s1.data(), sn.data(), (size_t) slice_rows[0] * 4) == 0);
      }
    }
    // refusals
    MvOut bad = {got[0], 0, 16};
    CHECK(!mv_joint(type, dw, cols, dx, cols, 4, &bad, 1, nullptr));
    CHECK(!mv_joint(type, dw, cols, dx, cols, 4, &bad, 0, nullptr));
    CHECK(!mv_joint(type, dw, cols, dx, cols, 4, &bad, MV_JOINT_MAX + 1, nullptr));
    MvOut bad_ys = {got[0], 32, 16};
    CHECK(!mv_joint(type, dw, cols, dx, cols, 4, &bad_ys, 1, nullptr));

    for (int k = 0; k < 4; k++) (void) hipFree(ref[k]), (void) hipFree(got[k]);
    (void) hipFree(one), (void) hipFree(dw), (void) hipFree(dx);
  }
  std::printf("  mv_joint: Q8_0, BF16, F32 across NT={1..60} bit-exact (incl. 3x12/3x16 vs n=1) + refusals ok\n");
}

static void test_lfm3_shortconv_runs() {
  constexpr uint32_t D = 2048, K = 7, H = K - 1, S = 8, kSlots = 8;
  std::vector<float> w(D * K);
  for (auto& v : w) v = urnd(0.5f);
  float* dw = dev_up(w);

  // Test 1: all n_tok == 1 (fused plain decode path); Test 2: mixed n_tok (multi-token verify path)
  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 5, 1, 2, 7, 1, 4}};
  for (int tc = 0; tc < 2; tc++) {
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
    std::vector<float> bcx((size_t) total * 3 * D);
    for (auto& v : bcx) v = urnd(2.0f);
    float *dbcx = dev_up(bcx), *out_ref = dev_zero<float>(total * D), *out_got = dev_zero<float>(total * D);

    float *ring_ref[S], *ring_got[S];
    Lfm3ConvRun runs[S];
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++) {
      std::vector<float> init((size_t) kSlots * H * D);
      for (auto& v : init) v = urnd(1.0f);
      ring_ref[r] = dev_up(init);
      ring_got[r] = dev_up(init);
      const uint32_t cur = (r * 3 + 1) % kSlots;
      const uint32_t nr = lens_sets[tc][r];
      CHECK(lfm3_shortconv(dbcx + (size_t) off * 3 * D, nr, D, K, dw, ring_ref[r], kSlots, cur,
                           out_ref + (size_t) off * D, nullptr));
      runs[r] = {dbcx + (size_t) off * 3 * D, ring_got[r], out_got + (size_t) off * D, nr, cur};
      off += nr;
    }
    CHECK(lfm3_shortconv_runs(runs, S, D, K, dw, kSlots, nullptr));
    const auto a = dev_down(out_ref, (size_t) total * D), b = dev_down(out_got, (size_t) total * D);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
    for (uint32_t r = 0; r < S; r++) {
      const auto rr = dev_down(ring_ref[r], (size_t) kSlots * H * D);
      const auto rg = dev_down(ring_got[r], (size_t) kSlots * H * D);
      CHECK(std::memcmp(rr.data(), rg.data(), rr.size() * 4) == 0);
      (void) hipFree(ring_ref[r]), (void) hipFree(ring_got[r]);
    }
    (void) hipFree(dbcx), (void) hipFree(out_ref), (void) hipFree(out_got);
  }
  CHECK(!lfm3_shortconv_runs(nullptr, 1, D, K, dw, kSlots, nullptr));
  (void) hipFree(dw);
  std::printf("  lfm3_shortconv_runs: 8 seqs (n=1 fused & mixed n_tok) outputs + rings bit-exact\n");
}

static void test_q4x_qk_and_kv_put_runs() {
  constexpr uint32_t S = 8;
  for (int mode = 0; mode < 2; mode++) {
    const uint32_t H = mode == 0 ? 16 : 24, KV = mode == 0 ? 4 : 2, D = mode == 0 ? 128 : 256;
    const bool has_gate = mode == 1;
    Q4xRope rope{};
    CHECK(q4x_rope(D, mode == 0 ? 32 : 32, 1000000.0f, 32768, 32768, mode == 0 ? Q4X_THETA_HF : Q4X_THETA_GGML, &rope));
    std::vector<float> qn(D), kn(D);
    for (auto& v : qn) v = 0.5f + std::fabs(urnd(0.5f));
    for (auto& v : kn) v = 0.5f + std::fabs(urnd(0.5f));
    float *dqn = dev_up(qn), *dkn = dev_up(kn);

    const uint32_t lens[S] = {1, 2, 1, 4, 1, 3, 1, 1};
    const int32_t pos0[S] = {0, 17, 255, 1024, 2048, 4099, 8191, 9999};
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens[r];
    const uint32_t qmult = has_gate ? 2 : 1;
    std::vector<float> qf((size_t) total * qmult * H * D), kf((size_t) total * KV * D), vf((size_t) total * KV * D);
    for (auto& v : qf) v = urnd(1.0f);
    for (auto& v : kf) v = urnd(1.0f);
    for (auto& v : vf) v = urnd(1.0f);
    float *dqf = dev_up(qf), *dkf = dev_up(kf), *dvf = dev_up(vf);
    float *q_ref = dev_zero<float>(total * H * D), *q_got = dev_zero<float>(total * H * D);
    float *g_ref = has_gate ? dev_zero<float>(total * H * D) : nullptr;
    float *g_got = has_gate ? dev_zero<float>(total * H * D) : nullptr;
    float *k_ref = dev_zero<float>(total * KV * D), *k_got = dev_zero<float>(total * KV * D);

    Q4xQkRun qruns[S];
    Q4xKvPutRun pruns[S];
    uint8_t *kc_ref[S], *vc_ref[S], *kc_got[S], *vc_got[S];
    const uint64_t rb = q4x_kv_row_bytes(KV * D);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t nr = lens[r];
      qruns[r] = {dqf + (size_t) off * qmult * H * D, dkf + (size_t) off * KV * D,
                  q_got + (size_t) off * H * D, has_gate ? g_got + (size_t) off * H * D : nullptr,
                  k_got + (size_t) off * KV * D, nr, pos0[r]};
      CHECK(q4x_qk(dqf + (size_t) off * qmult * H * D, dkf + (size_t) off * KV * D, nr, H, KV, D, &rope, dqn, dkn,
                   1e-6f, pos0[r], q_ref + (size_t) off * H * D, has_gate ? g_ref + (size_t) off * H * D : nullptr,
                   k_ref + (size_t) off * KV * D, nullptr));
      kc_ref[r] = dev_zero<uint8_t>(nr * rb), vc_ref[r] = dev_zero<uint8_t>(nr * rb);
      kc_got[r] = dev_zero<uint8_t>(nr * rb), vc_got[r] = dev_zero<uint8_t>(nr * rb);
      CHECK(q4x_kv_put(k_ref + (size_t) off * KV * D, dvf + (size_t) off * KV * D, nr, KV * D, kc_ref[r], vc_ref[r], nullptr));
      pruns[r] = {k_got + (size_t) off * KV * D, dvf + (size_t) off * KV * D, kc_got[r], vc_got[r], nr, 0, nullptr, 0};
      off += nr;
    }
    CHECK(q4x_qk_runs(qruns, S, H, KV, D, &rope, dqn, dkn, 1e-6f, nullptr));
    CHECK(q4x_kv_put_runs(pruns, S, KV * D, nullptr));

    CHECK(std::memcmp(dev_down(q_ref, total * H * D).data(), dev_down(q_got, total * H * D).data(), total * H * D * 4) == 0);
    CHECK(std::memcmp(dev_down(k_ref, total * KV * D).data(), dev_down(k_got, total * KV * D).data(), total * KV * D * 4) == 0);
    if (has_gate)
      CHECK(std::memcmp(dev_down(g_ref, total * H * D).data(), dev_down(g_got, total * H * D).data(), total * H * D * 4) == 0);
    for (uint32_t r = 0; r < S; r++) {
      CHECK(std::memcmp(dev_down(kc_ref[r], lens[r] * rb).data(), dev_down(kc_got[r], lens[r] * rb).data(), lens[r] * rb) == 0);
      CHECK(std::memcmp(dev_down(vc_ref[r], lens[r] * rb).data(), dev_down(vc_got[r], lens[r] * rb).data(), lens[r] * rb) == 0);
      (void) hipFree(kc_ref[r]), (void) hipFree(vc_ref[r]), (void) hipFree(kc_got[r]), (void) hipFree(vc_got[r]);
    }
    (void) hipFree(dqn), (void) hipFree(dkn), (void) hipFree(dqf), (void) hipFree(dkf), (void) hipFree(dvf);
    (void) hipFree(q_ref), (void) hipFree(q_got), (void) hipFree(k_ref), (void) hipFree(k_got);
    if (has_gate) (void) hipFree(g_ref), (void) hipFree(g_got);
  }
  {  // paged q4x_kv_put_runs across a 512-token boundary into shuffled physical pages with 0x5A-poisoned gaps
    constexpr uint32_t KV = 2, D = 256, PAGE = 512, PHYS = 5;
    const uint64_t rb = q4x_kv_row_bytes(KV * D);
    const std::vector<int32_t> bt0 = {3, 1}, bt1 = {4, 0};  // page 2 untouched (0x5A)
    int32_t *dbt0 = dev_up(bt0), *dbt1 = dev_up(bt1);
    const uint32_t n0 = 19, n1 = 7;
    const int32_t p0 = 505, p1 = 510;  // both cross 512!
    std::vector<float> k0((size_t) n0 * KV * D), v0((size_t) n0 * KV * D);
    std::vector<float> k1((size_t) n1 * KV * D), v1((size_t) n1 * KV * D);
    for (auto& x : k0) x = urnd(1.0f);
    for (auto& x : v0) x = urnd(1.0f);
    for (auto& x : k1) x = urnd(1.0f);
    for (auto& x : v1) x = urnd(1.0f);
    float *dk0 = dev_up(k0), *dv0 = dev_up(v0), *dk1 = dev_up(k1), *dv1 = dev_up(v1);
    uint8_t *rk0 = dev_zero<uint8_t>(n0 * rb), *rv0 = dev_zero<uint8_t>(n0 * rb);
    uint8_t *rk1 = dev_zero<uint8_t>(n1 * rb), *rv1 = dev_zero<uint8_t>(n1 * rb);
    CHECK(q4x_kv_put(dk0, dv0, n0, KV * D, rk0, rv0, nullptr));
    CHECK(q4x_kv_put(dk1, dv1, n1, KV * D, rk1, rv1, nullptr));
    const size_t pbytes = (size_t) PHYS * PAGE * rb;
    uint8_t *pk = dev_zero<uint8_t>(pbytes), *pv = dev_zero<uint8_t>(pbytes);
    CHECK(hipMemset(pk, 0x5A, pbytes) == hipSuccess && hipMemset(pv, 0x5A, pbytes) == hipSuccess);
    Q4xKvPutRun pr[2] = {
        {dk0, dv0, pk, pv, n0, p0, dbt0, PAGE},
        {dk1, dv1, pk, pv, n1, p1, dbt1, PAGE},
    };
    CHECK(q4x_kv_put_runs(pr, 2, KV * D, nullptr));
    std::vector<uint8_t> ek(pbytes, 0x5A), ev(pbytes, 0x5A);
    const auto hk0 = dev_down(rk0, n0 * rb), hv0 = dev_down(rv0, n0 * rb);
    const auto hk1 = dev_down(rk1, n1 * rb), hv1 = dev_down(rv1, n1 * rb);
    for (uint32_t t = 0; t < n0; t++) {
      const uint32_t lp = (uint32_t) p0 + t;
      const size_t dst = (size_t) bt0[lp / PAGE] * PAGE + (lp % PAGE);
      std::memcpy(ek.data() + dst * rb, hk0.data() + t * rb, rb);
      std::memcpy(ev.data() + dst * rb, hv0.data() + t * rb, rb);
    }
    for (uint32_t t = 0; t < n1; t++) {
      const uint32_t lp = (uint32_t) p1 + t;
      const size_t dst = (size_t) bt1[lp / PAGE] * PAGE + (lp % PAGE);
      std::memcpy(ek.data() + dst * rb, hk1.data() + t * rb, rb);
      std::memcpy(ev.data() + dst * rb, hv1.data() + t * rb, rb);
    }
    CHECK(dev_down(pk, pbytes) == ek && dev_down(pv, pbytes) == ev);
    Q4xKvPutRun bad = pr[0];
    bad.page_size = 0;
    CHECK(!q4x_kv_put_runs(&bad, 1, KV * D, nullptr));
    bad.page_size = 300;
    CHECK(!q4x_kv_put_runs(&bad, 1, KV * D, nullptr));
    bad.block_table = nullptr, bad.page_size = PAGE;
    CHECK(!q4x_kv_put_runs(&bad, 1, KV * D, nullptr));
    bad = pr[0], bad.pos0 = -1;
    CHECK(!q4x_kv_put_runs(&bad, 1, KV * D, nullptr));
    (void) hipFree(dbt0), (void) hipFree(dbt1), (void) hipFree(dk0), (void) hipFree(dv0), (void) hipFree(dk1),
        (void) hipFree(dv1), (void) hipFree(rk0), (void) hipFree(rv0), (void) hipFree(rk1), (void) hipFree(rv1),
        (void) hipFree(pk), (void) hipFree(pv);
  }
  std::printf("  q4x_qk_runs & q4x_kv_put_runs: LFM3 (128, no gate) & Q4x (256, gate) + paged bit-exact\n");
}

static void test_attn_core_many_lfm3() {
  constexpr uint32_t H = 16, KV = 4, D = 128, S = 8, kMaxCtx = 9000;
  const uint32_t pos0[S] = {50, 300, 1024, 2500, 4096, 8703, 8706, 128};
  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 2, 1, 4, 2, 1, 2}};

  for (int sliding = 0; sliding < 2; sliding++) {
    const uint32_t window = sliding ? 256 : 0;
    const uint32_t slots = sliding ? 512 : 0;
    AttnCoreDesc d{};
    d.heads = H, d.kv_heads = KV, d.dk = d.dv = D;
    d.k_rows = d.v_rows = ATTN_ROWS_Q8_0;
    d.window = window, d.slots = slots, d.scaling = 1.0f / std::sqrt((float) D);
    d.term = ATTN_TERM_NONE, d.gate = ATTN_GATE_HEAD, d.block = ATTN_BLOCK_HEADS;
    d.unit = 128, d.apart = true, d.max_tokens = 64, d.max_keys = kMaxCtx;
    const uint64_t sb = attn_core_scratch(&d);
    void* scratch = dev_zero<uint8_t>(sb);
    char err[OSMOS_ERR] = "";
    AttnCore* c = attn_core_create(&d, scratch, sb, err);
    CHECK(c != nullptr);

    const uint64_t rb = q4x_kv_row_bytes(KV * D);
    uint8_t *kc[S], *vc[S];
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t nrows = sliding ? slots : pos0[r] + 8;
      std::vector<float> kv_k((size_t) nrows * KV * D), kv_v((size_t) nrows * KV * D);
      for (auto& v : kv_k) v = urnd(0.5f);
      for (auto& v : kv_v) v = urnd(0.5f);
      float *dk = dev_up(kv_k), *dv = dev_up(kv_v);
      kc[r] = dev_zero<uint8_t>(nrows * rb), vc[r] = dev_zero<uint8_t>(nrows * rb);
      CHECK(q4x_kv_put(dk, dv, nrows, KV * D, kc[r], vc[r], nullptr));
      (void) hipFree(dk), (void) hipFree(dv);
    }

    for (int tc = 0; tc < 2; tc++) {
      uint32_t total = 0;
      for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
      std::vector<float> q((size_t) total * H * D), g((size_t) total * H);
      for (auto& v : q) v = urnd(0.3f);
      for (auto& v : g) v = urnd(1.0f);
      float *dq = dev_up(q), *dg = dev_up(g);
      float *out_ref = dev_zero<float>(total * H * D), *out_got = dev_zero<float>(total * H * D);

      AttnStep steps[S]{};
      uint32_t off = 0;
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nr = lens_sets[tc][r];
        steps[r].q = dq + (size_t) off * H * D;
        steps[r].n_tok = nr;
        steps[r].pos0 = pos0[r];
        steps[r].keys.k = kc[r];
        steps[r].keys.v = vc[r];
        steps[r].keys.n_keys = sliding ? slots : pos0[r] + nr;
        steps[r].gate = dg + (size_t) off * H;
        steps[r].out = out_ref + (size_t) off * H * D;
        steps[r].read = false;
        CHECK(attn_core_run(c, &steps[r], nullptr));
        steps[r].out = out_got + (size_t) off * H * D;
        off += nr;
      }
      CHECK(attn_core_run_many(c, steps, S, nullptr));
      CHECK(std::memcmp(dev_down(out_ref, total * H * D).data(), dev_down(out_got, total * H * D).data(),
                        total * H * D * 4) == 0);
      (void) hipFree(dq), (void) hipFree(dg), (void) hipFree(out_ref), (void) hipFree(out_got);
    }
    CHECK(!attn_core_run_many(c, nullptr, 1, nullptr));
    for (uint32_t r = 0; r < S; r++) (void) hipFree(kc[r]), (void) hipFree(vc[r]);
    attn_core_destroy(c);
    (void) hipFree(scratch);
  }
  std::printf("  attn_core_run_many (LFM3 full + sliding, n=1 & mixed n_tok): 8 seqs bit-exact\n");
}

static void test_lsa_runs() {
  constexpr uint32_t S = 8, KV = 4, G = 4, HD = 128;
  const LsaDims fd = {32, 64, 96, 128};
  const uint32_t in = KV * 64;
  std::vector<float> W((size_t) in * LSA_DIM);
  for (auto& v : W) v = urnd(0.25f);
  float* dW = dev_up(W);

  // 1) lsa_index_runs_gpu (both key bf16=true and query bf16=false)
  const uint32_t lens[S] = {1, 3, 1, 2, 1, 4, 1, 1};
  uint32_t total = 0;
  for (uint32_t r = 0; r < S; r++) total += lens[r];
  for (int is_k = 0; is_k < 2; is_k++) {
    const uint32_t grp = is_k ? 1 : G;
    const uint32_t stride = KV * grp * HD;
    std::vector<float> src((size_t) total * stride);
    for (auto& v : src) v = urnd(1.0f);
    float* dsrc = dev_up(src);
    float *ref = dev_zero<float>((size_t) total * LSA_DIM), *got = dev_zero<float>((size_t) total * LSA_DIM);
    LsaIndexRun runs[S];
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++) {
      CHECK(lsa_index_gpu(dsrc + (size_t) off * stride, lens[r], stride, KV, grp, HD, &fd, dW, is_k != 0,
                          ref + (size_t) off * LSA_DIM, nullptr));
      runs[r] = {dsrc + (size_t) off * stride, got + (size_t) off * LSA_DIM, lens[r]};
      off += lens[r];
    }
    CHECK(lsa_index_runs_gpu(runs, S, stride, KV, grp, HD, &fd, dW, is_k != 0, nullptr));
    const auto a = dev_down(ref, (size_t) total * LSA_DIM), b = dev_down(got, (size_t) total * LSA_DIM);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
    (void) hipFree(dsrc), (void) hipFree(ref), (void) hipFree(got);
  }

  // 2) lsa_read_runs_gpu across mixed nb: 0, <= 1024, > 1024, and forced score ties
  const uint32_t blocks_arr[S] = {0, 4, 8, 16, 20, 24, 18, 20};
  const uint32_t pos_arr[S] = {200, 2200, 4200, 8400, 10500, 12500, 9500, 10400};
  const uint32_t max_b = 24 * LSA_BUCKETS;
  LsaScratch* ls = lsa_scratch_create(nullptr, max_b);
  CHECK(ls != nullptr);
  uint64_t* keys_sc = dev_zero<uint64_t>((size_t) S * max_b);
  float *d_cent[S], *d_iq[S];
  int32_t* d_mem[S];
  uint32_t *out_ref[S], *out_got[S], *n_ref[S], *n_got[S];
  LsaReadRun rruns[S];
  for (uint32_t r = 0; r < S; r++) {
    const uint32_t nb = blocks_arr[r] * LSA_BUCKETS;
    std::vector<float> cent((size_t) (nb ? nb : 1) * LSA_DIM);
    std::vector<int32_t> mem((size_t) (nb ? nb : 1) * LSA_CAP, -1);
    for (uint32_t b = 0; b < nb; b++) {
      // Force exact duplicate centroids on run 7 to stress deterministic tie-breaking!
      const uint32_t src_b = (r == 7 && b % 3 == 0) ? 0 : b;
      if (src_b == b) {
        for (uint32_t d = 0; d < LSA_DIM; d++) cent[(size_t) b * LSA_DIM + d] = urnd(1.0f);
      } else {
        std::memcpy(&cent[(size_t) b * LSA_DIM], &cent[0], LSA_DIM * 4);
      }
      const uint32_t blk = b / LSA_BUCKETS;
      for (uint32_t j = 0; j < 8; j++) mem[(size_t) b * LSA_CAP + j] = (int32_t) (blk * LSA_WINDOW + (b % 64) * 8 + j);
    }
    std::vector<float> iq(LSA_DIM);
    for (auto& v : iq) v = urnd(1.0f);
    d_cent[r] = dev_up(cent), d_mem[r] = dev_up(mem), d_iq[r] = dev_up(iq);
    out_ref[r] = dev_zero<uint32_t>(LSA_READ_MAX), out_got[r] = dev_zero<uint32_t>(LSA_READ_MAX);
    n_ref[r] = dev_zero<uint32_t>(1), n_got[r] = dev_zero<uint32_t>(1);
    CHECK(lsa_read_gpu(d_iq[r], pos_arr[r], d_cent[r], d_mem[r], blocks_arr[r], ls, out_ref[r], n_ref[r], nullptr));
    rruns[r] = {d_iq[r], d_cent[r], d_mem[r], pos_arr[r], blocks_arr[r], out_got[r], n_got[r]};
  }
  CHECK(lsa_read_runs_gpu(rruns, S, keys_sc, S, max_b, nullptr));
  for (uint32_t r = 0; r < S; r++) {
    const uint32_t nr = dev_down(n_ref[r], 1)[0], ng = dev_down(n_got[r], 1)[0];
    CHECK(nr == ng);
    const auto a = dev_down(out_ref[r], nr), b = dev_down(out_got[r], ng);
    CHECK(std::memcmp(a.data(), b.data(), nr * 4) == 0);
    (void) hipFree(d_cent[r]), (void) hipFree(d_mem[r]), (void) hipFree(d_iq[r]);
    (void) hipFree(out_ref[r]), (void) hipFree(out_got[r]), (void) hipFree(n_ref[r]), (void) hipFree(n_got[r]);
  }
  CHECK(!lsa_read_runs_gpu(nullptr, 1, keys_sc, 1, max_b, nullptr));
  // 3) Paged lsa_index_paged_gpu & lsa_index_runs_gpu (crossing 512 boundary on shuffled pages + poisoned gaps)
  {
    constexpr uint32_t PS = 4, PAGE = LSA_WINDOW, TP = 12;
    const uint32_t plens[PS] = {7, 5, 515, 6};
    const uint32_t ppos0[PS] = {509, 510, 0, 1021};
    const int32_t pbt[PS][3] = {{9, 2, -1}, {6, 0, -1}, {11, 4, -1}, {8, 5, 1}};
    // Unused physical pages: 3, 7, 10 remain poisoned with -777.0f
    const uint32_t grp = 1, stride = KV * HD;
    uint32_t ptotal = 0;
    for (uint32_t r = 0; r < PS; r++) ptotal += plens[r];
    std::vector<float> src((size_t) ptotal * stride);
    for (auto& v : src) v = urnd(1.0f);
    float* dsrc = dev_up(src);
    float* ref = dev_zero<float>((size_t) ptotal * LSA_DIM);
    std::vector<float> poison((size_t) TP * PAGE * LSA_DIM, -777.0f);
    float *pool1 = dev_up(poison), *pool2 = dev_up(poison);
    int32_t* dbt[PS];
    LsaIndexRun pruns[PS];
    uint32_t off = 0;
    for (uint32_t r = 0; r < PS; r++) {
      dbt[r] = dev_up(std::vector<int32_t>(pbt[r], pbt[r] + 3));
      CHECK(lsa_index_gpu(dsrc + (size_t) off * stride, plens[r], stride, KV, grp, HD, &fd, dW, true,
                          ref + (size_t) off * LSA_DIM, nullptr));
      CHECK(lsa_index_paged_gpu(dsrc + (size_t) off * stride, plens[r], stride, KV, grp, HD, &fd, dW, true, pool1,
                                ppos0[r], dbt[r], PAGE, nullptr));
      pruns[r] = {dsrc + (size_t) off * stride, pool2, plens[r], ppos0[r], dbt[r], PAGE};
      off += plens[r];
    }
    CHECK(lsa_index_runs_gpu(pruns, PS, stride, KV, grp, HD, &fd, dW, true, nullptr));
    const auto h_ref = dev_down(ref, (size_t) ptotal * LSA_DIM);
    const auto h_p1 = dev_down(pool1, (size_t) TP * PAGE * LSA_DIM);
    const auto h_p2 = dev_down(pool2, (size_t) TP * PAGE * LSA_DIM);
    CHECK(std::memcmp(h_p1.data(), h_p2.data(), h_p1.size() * 4) == 0);
    off = 0;
    for (uint32_t r = 0; r < PS; r++) {
      for (uint32_t t = 0; t < plens[r]; t++) {
        const uint32_t lp = ppos0[r] + t;
        const uint32_t pp = (uint32_t) pbt[r][lp / PAGE] * PAGE + (lp % PAGE);
        CHECK(std::memcmp(&h_ref[(size_t) (off + t) * LSA_DIM], &h_p1[(size_t) pp * LSA_DIM], LSA_DIM * 4) == 0);
      }
      off += plens[r];
    }
    for (uint32_t up : {3u, 7u, 10u})
      for (uint32_t i = 0; i < PAGE * LSA_DIM; i++) CHECK(h_p1[(size_t) up * PAGE * LSA_DIM + i] == -777.0f);
    // Refusals
    CHECK(!lsa_index_paged_gpu(dsrc, 1, stride, KV, grp, HD, &fd, dW, true, pool1, 0, dbt[0], 0, nullptr));
    CHECK(!lsa_index_paged_gpu(dsrc, 1, stride, KV, grp, HD, &fd, dW, true, pool1, 0, dbt[0], 300, nullptr));
    CHECK(!lsa_index_paged_gpu(dsrc, 1, stride, KV, grp, HD, &fd, dW, true, pool1, 0, nullptr, PAGE, nullptr));
    for (uint32_t r = 0; r < PS; r++) (void) hipFree(dbt[r]);
    (void) hipFree(dsrc), (void) hipFree(ref), (void) hipFree(pool1), (void) hipFree(pool2);
  }

  // 4) Paged lsa_read_paged_gpu, lsa_read_runs_gpu (with block_table), and lsa_read_batch_paged_gpu
  {
    uint32_t tot_blk = 0;
    for (uint32_t r = 0; r < S; r++) tot_blk += blocks_arr[r];
    const uint32_t pool_pages = tot_blk + 16;
    std::vector<int32_t> perm(pool_pages);
    for (uint32_t i = 0; i < pool_pages; i++) perm[i] = (int32_t) ((i * 37u + 13u) % pool_pages);
    // Ensure a bijection (37 and pool_pages may share factors; do simple Fisher-Yates)
    for (uint32_t i = 0; i < pool_pages; i++) perm[i] = (int32_t) i;
    for (uint32_t i = pool_pages - 1; i > 0; i--) {
      const uint32_t j = (uint32_t) (std::abs((int) (urnd(10000.0f) * 100.0f))) % (i + 1);
      std::swap(perm[i], perm[j]);
    }
    std::vector<float> p_cent((size_t) pool_pages * LSA_BUCKETS * LSA_DIM, std::nanf(""));
    std::vector<int32_t> p_mem((size_t) pool_pages * LSA_BUCKETS * LSA_CAP, -99);
    std::vector<float> h_cent[S], h_iq[S];
    std::vector<int32_t> h_mem[S], h_bt[S];
    int32_t* d_bt[S];
    float* d_iqp[S];
    uint32_t *or_ref[S], *or_p1[S], *or_p2[S], *nr_ref[S], *nr_p1[S], *nr_p2[S];
    LsaReadRun prruns[S];
    uint32_t cur_p = 0;
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t blks = blocks_arr[r], nb = blks * LSA_BUCKETS;
      h_cent[r].resize((size_t) (nb ? nb : 1) * LSA_DIM);
      h_mem[r].resize((size_t) (nb ? nb : 1) * LSA_CAP, -1);
      h_bt[r].resize(blks ? blks : 1, -1);
      for (uint32_t b = 0; b < nb; b++) {
        const uint32_t src_b = (r == 7 && b % 3 == 0) ? 0 : b;
        if (src_b == b) {
          for (uint32_t d = 0; d < LSA_DIM; d++) h_cent[r][(size_t) b * LSA_DIM + d] = urnd(1.0f);
        } else {
          std::memcpy(&h_cent[r][(size_t) b * LSA_DIM], &h_cent[r][0], LSA_DIM * 4);
        }
        const uint32_t blk = b / LSA_BUCKETS;
        for (uint32_t j = 0; j < 8; j++) h_mem[r][(size_t) b * LSA_CAP + j] = (int32_t) (blk * LSA_WINDOW + (b % 64) * 8 + j);
      }
      for (uint32_t blk = 0; blk < blks; blk++) {
        const int32_t pp = perm[cur_p++];
        h_bt[r][blk] = pp;
        std::memcpy(&p_cent[(size_t) pp * LSA_BUCKETS * LSA_DIM], &h_cent[r][(size_t) blk * LSA_BUCKETS * LSA_DIM],
                    LSA_BUCKETS * LSA_DIM * 4);
        std::memcpy(&p_mem[(size_t) pp * LSA_BUCKETS * LSA_CAP], &h_mem[r][(size_t) blk * LSA_BUCKETS * LSA_CAP],
                    LSA_BUCKETS * LSA_CAP * 4);
      }
      h_iq[r].resize(LSA_DIM);
      for (auto& v : h_iq[r]) v = urnd(1.0f);
    }
    float* dp_cent = dev_up(p_cent);
    int32_t* dp_mem = dev_up(p_mem);
    for (uint32_t r = 0; r < S; r++) {
      float* dc = dev_up(h_cent[r]);
      int32_t* dm = dev_up(h_mem[r]);
      d_iqp[r] = dev_up(h_iq[r]);
      d_bt[r] = dev_up(h_bt[r]);
      or_ref[r] = dev_zero<uint32_t>(LSA_READ_MAX), or_p1[r] = dev_zero<uint32_t>(LSA_READ_MAX),
      or_p2[r] = dev_zero<uint32_t>(LSA_READ_MAX);
      nr_ref[r] = dev_zero<uint32_t>(1), nr_p1[r] = dev_zero<uint32_t>(1), nr_p2[r] = dev_zero<uint32_t>(1);
      CHECK(lsa_read_gpu(d_iqp[r], pos_arr[r], dc, dm, blocks_arr[r], ls, or_ref[r], nr_ref[r], nullptr));
      CHECK(lsa_read_paged_gpu(d_iqp[r], pos_arr[r], dp_cent, dp_mem, blocks_arr[r], d_bt[r], ls, or_p1[r], nr_p1[r],
                               nullptr));
      prruns[r] = {d_iqp[r], dp_cent, dp_mem, pos_arr[r], blocks_arr[r], or_p2[r], nr_p2[r], d_bt[r]};
      // Also verify lsa_read_batch_paged_gpu on run 5 (24 blocks = 1536 > LSA_TOP_P) & run 7 (ties)
      if (r == 5 || r == 7) {
        const uint32_t bn = 37, sub = 11, p0 = blocks_arr[r] * LSA_WINDOW - 20;
        std::vector<float> biq((size_t) bn * LSA_DIM);
        for (auto& v : biq) v = urnd(1.0f);
        float *dbiq = dev_up(biq), *scr = dev_zero<float>(lsa_batch_scratch(sub, max_b));
        uint32_t *dl_r = dev_zero<uint32_t>((size_t) bn * LSA_READ_MAX),
                 *dl_p = dev_zero<uint32_t>((size_t) bn * LSA_READ_MAX);
        int32_t *dn_r = dev_zero<int32_t>(bn), *dn_p = dev_zero<int32_t>(bn);
        CHECK(lsa_read_batch_gpu(dbiq, bn, p0, dc, dm, blocks_arr[r], scr, sub, max_b, dl_r, dn_r, nullptr));
        CHECK(lsa_read_batch_paged_gpu(dbiq, bn, p0, dp_cent, dp_mem, blocks_arr[r], d_bt[r], scr, sub, max_b, dl_p,
                                       dn_p, nullptr));
        const auto cr = dev_down(dn_r, bn), cp = dev_down(dn_p, bn);
        CHECK(cr == cp);
        const auto lr = dev_down(dl_r, (size_t) bn * LSA_READ_MAX), lp = dev_down(dl_p, (size_t) bn * LSA_READ_MAX);
        for (uint32_t t = 0; t < bn; t++)
          CHECK(std::memcmp(&lr[(size_t) t * LSA_READ_MAX], &lp[(size_t) t * LSA_READ_MAX], (size_t) cr[t] * 4) == 0);
        (void) hipFree(dbiq), (void) hipFree(scr), (void) hipFree(dl_r), (void) hipFree(dl_p), (void) hipFree(dn_r),
            (void) hipFree(dn_p);
      }
      (void) hipFree(dc), (void) hipFree(dm);
    }
    CHECK(lsa_read_runs_gpu(prruns, S, keys_sc, S, max_b, nullptr));
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t nr = dev_down(nr_ref[r], 1)[0], n1 = dev_down(nr_p1[r], 1)[0], n2 = dev_down(nr_p2[r], 1)[0];
      CHECK(nr == n1 && nr == n2);
      const auto a = dev_down(or_ref[r], nr), b1 = dev_down(or_p1[r], n1), b2 = dev_down(or_p2[r], n2);
      CHECK(std::memcmp(a.data(), b1.data(), nr * 4) == 0 && std::memcmp(a.data(), b2.data(), nr * 4) == 0);
      (void) hipFree(d_iqp[r]), (void) hipFree(d_bt[r]);
      (void) hipFree(or_ref[r]), (void) hipFree(or_p1[r]), (void) hipFree(or_p2[r]);
      (void) hipFree(nr_ref[r]), (void) hipFree(nr_p1[r]), (void) hipFree(nr_p2[r]);
    }
    (void) hipFree(dp_cent), (void) hipFree(dp_mem);
  }

  lsa_scratch_destroy(ls);
  (void) hipFree(keys_sc), (void) hipFree(dW);
  std::printf("  lsa_index_runs_gpu & lsa_read_runs_gpu (contiguous + paged + batch paged): 8 seqs bit-exact\n");
}

static void test_lfm3_kv_turn_paged() {
  constexpr uint32_t KV = 4, HD = 128, PAIRS = 32, ROWS = 1234, PAGE = 512, TP = 7;
  const uint64_t row_bytes = q4x_kv_row_bytes(KV * HD);
  Q4xRope r0, r1;
  CHECK(q4x_rope(HD, PAIRS, 1e6f, 1024, 1024, Q4X_THETA_HF, &r0));
  CHECK(q4x_rope(HD, PAIRS, 1e6f, 1024, 4096, Q4X_THETA_HF, &r1));
  std::vector<float> k_in((size_t) ROWS * KV * HD), v_in((size_t) ROWS * KV * HD);
  for (auto& x : k_in) x = urnd(2.0f);
  for (auto& x : v_in) x = urnd(2.0f);
  float *dk = dev_up(k_in), *dv = dev_up(v_in);
  uint8_t *kc_ref = dev_zero<uint8_t>((size_t) ROWS * row_bytes), *vc_tmp = dev_zero<uint8_t>((size_t) ROWS * row_bytes);
  CHECK(q4x_kv_put(dk, dv, ROWS, KV * HD, kc_ref, vc_tmp, nullptr));
  const auto kc_orig = dev_down(kc_ref, (size_t) ROWS * row_bytes);
  CHECK(lfm3_kv_turn(kc_ref, ROWS, KV, HD, &r0, &r1, nullptr));
  const auto want = dev_down(kc_ref, (size_t) ROWS * row_bytes);

  const int32_t bt_h[3] = {5, 1, 3};  // gap pages 0, 2, 4, 6 remain poisoned with 0x5a
  std::vector<uint8_t> pool_h((size_t) TP * PAGE * row_bytes, 0x5a);
  for (uint32_t r = 0; r < ROWS; r++) {
    const uint32_t pr = (uint32_t) bt_h[r / PAGE] * PAGE + (r % PAGE);
    std::memcpy(&pool_h[(size_t) pr * row_bytes], &kc_orig[(size_t) r * row_bytes], row_bytes);
  }
  uint8_t* kc_pool = dev_up(pool_h);
  int32_t* d_bt = dev_up(std::vector<int32_t>(bt_h, bt_h + 3));
  CHECK(lfm3_kv_turn_paged(kc_pool, ROWS, KV, HD, &r0, &r1, d_bt, PAGE, nullptr));
  const auto got = dev_down(kc_pool, pool_h.size());
  for (uint32_t r = 0; r < ROWS; r++) {
    const uint32_t pr = (uint32_t) bt_h[r / PAGE] * PAGE + (r % PAGE);
    CHECK(std::memcmp(&got[(size_t) pr * row_bytes], &want[(size_t) r * row_bytes], row_bytes) == 0);
  }
  for (uint32_t up : {0u, 2u, 4u, 6u})
    for (size_t i = 0; i < (size_t) PAGE * row_bytes; i++) CHECK(got[(size_t) up * PAGE * row_bytes + i] == 0x5a);
  for (uint32_t r = ROWS % PAGE; r < PAGE; r++)
    for (size_t i = 0; i < row_bytes; i++) CHECK(got[((size_t) bt_h[2] * PAGE + r) * row_bytes + i] == 0x5a);
  // Refusals
  CHECK(!lfm3_kv_turn_paged(kc_pool, ROWS, KV, HD, &r0, &r1, d_bt, 0, nullptr));
  CHECK(!lfm3_kv_turn_paged(kc_pool, ROWS, KV, HD, &r0, &r1, d_bt, 300, nullptr));
  CHECK(!lfm3_kv_turn_paged(kc_pool, ROWS, KV, HD, &r0, &r1, nullptr, PAGE, nullptr));
  (void) hipFree(dk), (void) hipFree(dv), (void) hipFree(kc_ref), (void) hipFree(vc_tmp), (void) hipFree(kc_pool),
      (void) hipFree(d_bt);
  std::printf("  lfm3_kv_turn_paged: %u rows across 3 shuffled pages (poisoned gaps) bit-exact\n", ROWS);
}

static void test_q4x_ssm_runs() {
  constexpr uint32_t S = 8;
  // 1) q4x_conv_runs: DeltaNet n=1 fused (slots=9 & slots=1), DeltaNet mixed n_tok, PLE dilation=3
  struct ConvCfg {
    uint32_t ch, taps, dil, slots;
    uint32_t lens[S];
  };
  const ConvCfg cfgs[] = {
      {2048, 4, 1, 9, {1, 1, 1, 1, 1, 1, 1, 1}},
      {1024, 4, 1, 1, {1, 1, 1, 1, 1, 1, 1, 1}},
      {2048, 4, 1, 9, {1, 3, 2, 1, 5, 1, 4, 2}},
      {1024, 4, 3, 9, {1, 2, 1, 3, 1, 2, 1, 4}},
  };
  for (const auto& cfg : cfgs) {
    const uint32_t h = (cfg.taps - 1) * cfg.dil;
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += cfg.lens[r];
    std::vector<float> w((size_t) cfg.ch * cfg.taps), x((size_t) total * cfg.ch);
    for (auto& v : w) v = urnd(0.5f);
    for (auto& v : x) v = urnd(1.5f);
    float *dw = dev_up(w), *dx = dev_up(x);
    float *y_ref = dev_zero<float>((size_t) total * cfg.ch), *y_got = dev_zero<float>((size_t) total * cfg.ch);
    float *ring_ref[S], *ring_got[S];
    Q4xConvRun runs[S];
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++) {
      std::vector<float> init((size_t) cfg.slots * h * cfg.ch);
      for (auto& v : init) v = urnd(1.0f);
      ring_ref[r] = dev_up(init), ring_got[r] = dev_up(init);
      const uint32_t cur = (r * 3 + 1) % cfg.slots;
      CHECK(q4x_conv(dx + (size_t) off * cfg.ch, cfg.lens[r], cfg.ch, cfg.taps, cfg.dil, dw, ring_ref[r], cfg.slots,
                     cur, y_ref + (size_t) off * cfg.ch, nullptr));
      runs[r] = {dx + (size_t) off * cfg.ch, ring_got[r], y_got + (size_t) off * cfg.ch, cfg.lens[r], cur};
      off += cfg.lens[r];
    }
    CHECK(q4x_conv_runs(runs, S, cfg.ch, cfg.taps, cfg.dil, dw, cfg.slots, nullptr));
    CHECK(std::memcmp(dev_down(y_ref, (size_t) total * cfg.ch).data(), dev_down(y_got, (size_t) total * cfg.ch).data(),
                      (size_t) total * cfg.ch * 4) == 0);
    for (uint32_t r = 0; r < S; r++) {
      const size_t rsz = (size_t) cfg.slots * h * cfg.ch;
      CHECK(std::memcmp(dev_down(ring_ref[r], rsz).data(), dev_down(ring_got[r], rsz).data(), rsz * 4) == 0);
      (void) hipFree(ring_ref[r]), (void) hipFree(ring_got[r]);
    }
    (void) hipFree(dw), (void) hipFree(dx), (void) hipFree(y_ref), (void) hipFree(y_got);
  }
  CHECK(!q4x_conv_runs(nullptr, 1, 256, 4, 1, nullptr, 1, nullptr));

  // 2) q4x_delta_runs: exact Q4x shape (k_heads=16, v_heads=48, dim=128, slots=9), n=1 & mixed n_tok
  constexpr uint32_t KH = 16, VH = 48, DIM = Q4X_SSM_STATE, SLOTS = 9;
  const uint32_t ch = 2 * KH * DIM + VH * DIM;
  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 2, 1, 4, 2, 1, 2}};
  for (int tc = 0; tc < 2; tc++) {
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
    std::vector<float> qkv((size_t) total * ch), g((size_t) total * VH), b((size_t) total * VH);
    for (auto& v : qkv) v = urnd(0.5f);
    for (auto& v : g) v = -std::fabs(urnd(0.3f));
    for (auto& v : b) v = 0.05f + std::fabs(urnd(0.4f));
    float *dqkv = dev_up(qkv), *dg = dev_up(g), *db = dev_up(b);
    float *dqk_ref = dev_zero<float>((size_t) total * 2 * KH * DIM);
    float *dqk_got = dev_zero<float>((size_t) total * 2 * KH * DIM);
    float *out_ref = dev_zero<float>((size_t) total * VH * DIM);
    float *out_got = dev_zero<float>((size_t) total * VH * DIM);
    float *ring_ref[S], *ring_got[S];
    Q4xDeltaRun runs[S];
    const size_t ssz = (size_t) SLOTS * VH * DIM * DIM;
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++) {
      std::vector<float> init(ssz);
      for (auto& v : init) v = urnd(0.2f);
      ring_ref[r] = dev_up(init), ring_got[r] = dev_up(init);
      const uint32_t cur = (r * 2 + 1) % SLOTS;
      const uint32_t nr = lens_sets[tc][r];
      CHECK(q4x_delta(dqkv + (size_t) off * ch, dg + (size_t) off * VH, db + (size_t) off * VH, nr, KH, VH, DIM, 1e-6f,
                      dqk_ref + (size_t) off * 2 * KH * DIM, ring_ref[r], SLOTS, cur,
                      out_ref + (size_t) off * VH * DIM, nullptr));
      runs[r] = {dqkv + (size_t) off * ch, dg + (size_t) off * VH, db + (size_t) off * VH,
                 dqk_got + (size_t) off * 2 * KH * DIM, ring_got[r], out_got + (size_t) off * VH * DIM, nr, cur};
      off += nr;
    }
    CHECK(q4x_delta_runs(runs, S, KH, VH, DIM, 1e-6f, SLOTS, nullptr));
    CHECK(std::memcmp(dev_down(out_ref, (size_t) total * VH * DIM).data(),
                      dev_down(out_got, (size_t) total * VH * DIM).data(), (size_t) total * VH * DIM * 4) == 0);
    for (uint32_t r = 0; r < S; r++) {
      CHECK(std::memcmp(dev_down(ring_ref[r], ssz).data(), dev_down(ring_got[r], ssz).data(), ssz * 4) == 0);
      (void) hipFree(ring_ref[r]), (void) hipFree(ring_got[r]);
    }
    (void) hipFree(dqkv), (void) hipFree(dg), (void) hipFree(db), (void) hipFree(dqk_ref), (void) hipFree(dqk_got);
    (void) hipFree(out_ref), (void) hipFree(out_got);
  }
  CHECK(!q4x_delta_runs(nullptr, 1, KH, VH, DIM, 1e-6f, SLOTS, nullptr));
  std::printf("  q4x_conv_runs & q4x_delta_runs: 8 seqs (n=1 fused & mixed n_tok, PLE dil=3) bit-exact\n");
}

static void test_q4x_ix_runs() {
  constexpr uint32_t S = 8, HEADS = 4, RATIO = 32, RING_ROWS = 40, BLOCKS = 16;
  Q4xRope rope{};
  CHECK(q4x_rope(Q4X_IX_DIM, 32, 1000000.0f, 32768, 32768, Q4X_THETA_GGML, &rope));
  std::vector<float> qn(Q4X_IX_DIM), kn(Q4X_IX_DIM);
  for (auto& v : qn) v = 0.5f + std::fabs(urnd(0.5f));
  for (auto& v : kn) v = 0.5f + std::fabs(urnd(0.5f));
  float *dqn = dev_up(qn), *dkn = dev_up(kn);

  // 1) q4x_ix_q_runs & q4x_ix_pool_runs across mixed n_tok and block boundaries
  const uint32_t lens[S] = {1, 3, 1, 2, 1, 4, 1, 2};
  const int32_t pos0[S] = {30, 31, 63, 127, 254, 510, 1023, 2047};
  uint32_t total = 0;
  for (uint32_t r = 0; r < S; r++) total += lens[r];
  std::vector<float> iq_in((size_t) total * HEADS * Q4X_IX_DIM), raw((size_t) total * Q4X_IX_DIM);
  for (auto& v : iq_in) v = urnd(1.0f);
  for (auto& v : raw) v = urnd(1.0f);
  float *diq = dev_up(iq_in), *draw = dev_up(raw);
  float *q_ref = dev_zero<float>((size_t) total * HEADS * Q4X_IX_DIM);
  float *q_got = dev_zero<float>((size_t) total * HEADS * Q4X_IX_DIM);
  Q4xIxQRun qruns[S];
  Q4xIxPoolRun pruns[S];
  float *ring_ref[S], *ring_got[S], *pool_ref[S], *pool_got[S];
  uint32_t off = 0;
  for (uint32_t r = 0; r < S; r++) {
    const uint32_t nr = lens[r], max_blk = ((uint32_t) pos0[r] + nr) / RATIO + 2;
    std::vector<float> rinit((size_t) RING_ROWS * Q4X_IX_DIM), pinit((size_t) max_blk * Q4X_IX_DIM);
    for (auto& v : rinit) v = urnd(1.0f);
    for (auto& v : pinit) v = urnd(0.5f);
    ring_ref[r] = dev_up(rinit), ring_got[r] = dev_up(rinit);
    pool_ref[r] = dev_up(pinit), pool_got[r] = dev_up(pinit);
    CHECK(q4x_ix_q(diq + (size_t) off * HEADS * Q4X_IX_DIM, nr, HEADS, &rope, dqn, 1e-6f, pos0[r],
                   q_ref + (size_t) off * HEADS * Q4X_IX_DIM, nullptr));
    CHECK(q4x_ix_pool(draw + (size_t) off * Q4X_IX_DIM, nr, pos0[r], RATIO, ring_ref[r], RING_ROWS, &rope, dkn, 1e-6f,
                      pool_ref[r], nullptr));
    qruns[r] = {diq + (size_t) off * HEADS * Q4X_IX_DIM, q_got + (size_t) off * HEADS * Q4X_IX_DIM, nr, pos0[r]};
    pruns[r] = {draw + (size_t) off * Q4X_IX_DIM, ring_got[r], pool_got[r], nr, pos0[r], nullptr, 0};
    off += nr;
  }
  CHECK(q4x_ix_q_runs(qruns, S, HEADS, &rope, dqn, 1e-6f, nullptr));
  CHECK(q4x_ix_pool_runs(pruns, S, RATIO, RING_ROWS, &rope, dkn, 1e-6f, nullptr));
  CHECK(std::memcmp(dev_down(q_ref, (size_t) total * HEADS * Q4X_IX_DIM).data(),
                    dev_down(q_got, (size_t) total * HEADS * Q4X_IX_DIM).data(),
                    (size_t) total * HEADS * Q4X_IX_DIM * 4) == 0);
  for (uint32_t r = 0; r < S; r++) {
    const uint32_t max_blk = ((uint32_t) pos0[r] + lens[r]) / RATIO + 2;
    CHECK(std::memcmp(dev_down(ring_ref[r], (size_t) RING_ROWS * Q4X_IX_DIM).data(),
                      dev_down(ring_got[r], (size_t) RING_ROWS * Q4X_IX_DIM).data(),
                      (size_t) RING_ROWS * Q4X_IX_DIM * 4) == 0);
    CHECK(std::memcmp(dev_down(pool_ref[r], (size_t) max_blk * Q4X_IX_DIM).data(),
                      dev_down(pool_got[r], (size_t) max_blk * Q4X_IX_DIM).data(),
                      (size_t) max_blk * Q4X_IX_DIM * 4) == 0);
    (void) hipFree(ring_ref[r]), (void) hipFree(ring_got[r]), (void) hipFree(pool_ref[r]), (void) hipFree(pool_got[r]);
  }
  (void) hipFree(diq), (void) hipFree(draw), (void) hipFree(q_ref), (void) hipFree(q_got);

  // 2) q4x_ix_pick_runs: case 0 all nv <= blocks; case 1 mixed nv <= blocks & nv > blocks + ties, n=1 & mixed n_tok
  const uint64_t sc_floats = q4x_ix_scratch(16384, RATIO);
  float* dscratch = dev_zero<float>(sc_floats);
  const int32_t pick_pos[2][S] = {
      {31, 64, 128, 256, 300, 400, 480, 500},
      {128, 511, 512, 1024, 2500, 4096, 6000, 8000},
  };
  const uint32_t pick_lens[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 2, 1, 4, 1, 2, 1}};
  for (int pc = 0; pc < 2; pc++) {
    for (int lc = 0; lc < 2; lc++) {
      uint32_t tot = 0;
      for (uint32_t r = 0; r < S; r++) tot += pick_lens[lc][r];
      std::vector<float> qv((size_t) tot * HEADS * Q4X_IX_DIM);
      for (auto& v : qv) v = urnd(1.0f);
      float* dq = dev_up(qv);
      int32_t *sel_ref = dev_zero<int32_t>((size_t) tot * BLOCKS), *sel_got = dev_zero<int32_t>((size_t) tot * BLOCKS);
      int32_t *np_ref = dev_zero<int32_t>(tot), *np_got = dev_zero<int32_t>(tot);
      float* dpool[S];
      Q4xIxPickRun pkruns[S];
      uint32_t o2 = 0;
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nr = pick_lens[lc][r];
        const uint32_t nv = ((uint32_t) pick_pos[pc][r] + nr) / RATIO;
        std::vector<float> pv((size_t) (nv ? nv : 1) * Q4X_IX_DIM);
        for (uint32_t b = 0; b < nv; b++) {
          // Force exact duplicate pooled keys on run 7 to stress deterministic tie-breaking!
          if (r == 7 && b > 0 && b % 4 == 0) {
            std::memcpy(&pv[(size_t) b * Q4X_IX_DIM], &pv[0], Q4X_IX_DIM * 4);
          } else {
            for (uint32_t d = 0; d < Q4X_IX_DIM; d++) pv[(size_t) b * Q4X_IX_DIM + d] = urnd(1.0f);
          }
        }
        dpool[r] = dev_up(pv);
        CHECK(q4x_ix_pick(dq + (size_t) o2 * HEADS * Q4X_IX_DIM, dpool[r], nr, HEADS, pick_pos[pc][r], RATIO, BLOCKS,
                          dscratch, sc_floats, sel_ref + (size_t) o2 * BLOCKS, np_ref + o2, nullptr));
        pkruns[r] = {dq + (size_t) o2 * HEADS * Q4X_IX_DIM, dpool[r], sel_got + (size_t) o2 * BLOCKS, np_got + o2, nr,
                     pick_pos[pc][r], nullptr, 0};
        o2 += nr;
      }
      CHECK(q4x_ix_pick_runs(pkruns, S, HEADS, RATIO, BLOCKS, dscratch, sc_floats, nullptr));
      const auto nra = dev_down(np_ref, tot), nga = dev_down(np_got, tot);
      CHECK(std::memcmp(nra.data(), nga.data(), tot * 4) == 0);
      const auto sra = dev_down(sel_ref, (size_t) tot * BLOCKS), sga = dev_down(sel_got, (size_t) tot * BLOCKS);
      o2 = 0;
      for (uint32_t r = 0; r < S; r++) {
        for (uint32_t t = 0; t < pick_lens[lc][r]; t++) {
          const uint32_t nv = (uint32_t) (pick_pos[pc][r] + (int32_t) t + 1) / RATIO;
          if (nv > BLOCKS)
            CHECK(std::memcmp(&sra[(size_t) (o2 + t) * BLOCKS], &sga[(size_t) (o2 + t) * BLOCKS], BLOCKS * 4) == 0);
        }
        o2 += pick_lens[lc][r];
        (void) hipFree(dpool[r]);
      }
      (void) hipFree(dq), (void) hipFree(sel_ref), (void) hipFree(sel_got), (void) hipFree(np_ref),
          (void) hipFree(np_got);
    }
  }
  CHECK(!q4x_ix_pick_runs(nullptr, 1, HEADS, RATIO, BLOCKS, dscratch, sc_floats, nullptr));
  // 3) paged q4x_ix_pool_runs & q4x_ix_pick_runs (ratio=4, page=512 -> 128 blocks/page, shuffled pages + poisoned gaps)
  //    covers small-runs (n<=8), plain (n=16), blocked (n=40), and forced naive score kernels
  {
    constexpr uint32_t R4 = 4, PAGE = 512, BPP = PAGE / R4, BLK = 64, NPAGES = 6, PHYS = 9;
    constexpr uint32_t RING4 = R4 - 1 + 8;
    const std::vector<int32_t> bt = {7, 2, 5, 0, 8, 3};  // pages 1, 4, 6 poisoned
    int32_t* dbt = dev_up(bt);
    const uint32_t total_tok = NPAGES * PAGE - 20;  // 3052 tokens = 763 pooled blocks > BLK (64)
    const uint32_t total_blk = total_tok / R4;
    std::vector<float> raw_all((size_t) total_tok * Q4X_IX_DIM);
    for (auto& v : raw_all) v = urnd(1.0f);
    float* draw_all = dev_up(raw_all);
    float *ring_c = dev_zero<float>((size_t) RING4 * Q4X_IX_DIM), *ring_p = dev_zero<float>((size_t) RING4 * Q4X_IX_DIM);
    float* pool_c = dev_zero<float>((size_t) total_blk * Q4X_IX_DIM);
    float* pool_p = dev_zero<float>((size_t) PHYS * BPP * Q4X_IX_DIM);
    CHECK(hipMemset(pool_p, 0x5A, (size_t) PHYS * BPP * Q4X_IX_DIM * 4) == hipSuccess);
    CHECK(q4x_ix_pool(draw_all, total_tok, 0, R4, ring_c, RING4, &rope, dkn, 1e-6f, pool_c, nullptr));
    // feed paged pool in two pieces crossing 512-token boundaries (1021 + rest)
    const uint32_t split = 1021;
    Q4xIxPoolRun p1 = {draw_all, ring_p, pool_p, split, 0, dbt, PAGE};
    Q4xIxPoolRun p2 = {draw_all + (size_t) split * Q4X_IX_DIM, ring_p, pool_p, total_tok - split, (int32_t) split, dbt,
                       PAGE};
    CHECK(q4x_ix_pool_runs(&p1, 1, R4, RING4, &rope, dkn, 1e-6f, nullptr));
    CHECK(q4x_ix_pool_runs(&p2, 1, R4, RING4, &rope, dkn, 1e-6f, nullptr));
    const auto pc_h = dev_down(pool_c, (size_t) total_blk * Q4X_IX_DIM);
    const auto pp_h = dev_down(pool_p, (size_t) PHYS * BPP * Q4X_IX_DIM);
    std::vector<float> pexp((size_t) PHYS * BPP * Q4X_IX_DIM);
    std::memset(pexp.data(), 0x5A, pexp.size() * 4);
    for (uint32_t j = 0; j < total_blk; j++) {
      const uint32_t pj = (uint32_t) bt[j / BPP] * BPP + (j % BPP);
      std::memcpy(pexp.data() + (size_t) pj * Q4X_IX_DIM, pc_h.data() + (size_t) j * Q4X_IX_DIM, Q4X_IX_DIM * 4);
    }
    CHECK(std::memcmp(pp_h.data(), pexp.data(), pexp.size() * 4) == 0);
    // Test all score kernels: n=3 (small), n=16 (plain), n=40 (blocked), and batched 2-run small
    for (uint32_t nq : {3u, 16u, 40u}) {
      const int32_t qp0 = (int32_t) (total_tok - nq);
      std::vector<float> qv((size_t) nq * HEADS * Q4X_IX_DIM);
      for (auto& v : qv) v = urnd(1.0f);
      float* dq = dev_up(qv);
      int32_t *s_ref = dev_zero<int32_t>((size_t) nq * BLK), *s_got = dev_zero<int32_t>((size_t) nq * BLK);
      int32_t *n_ref = dev_zero<int32_t>(nq), *n_got = dev_zero<int32_t>(nq);
      CHECK(q4x_ix_pick(dq, pool_c, nq, HEADS, qp0, R4, BLK, dscratch, sc_floats, s_ref, n_ref, nullptr));
      Q4xIxPickRun pk = {dq, pool_p, s_got, n_got, nq, qp0, dbt, PAGE};
      CHECK(q4x_ix_pick_runs(&pk, 1, HEADS, R4, BLK, dscratch, sc_floats, nullptr));
      CHECK(dev_down(n_ref, nq) == dev_down(n_got, nq));
      CHECK(dev_down(s_ref, (size_t) nq * BLK) == dev_down(s_got, (size_t) nq * BLK));
      if (nq == 3u) {  // also verify batched multi-run small kernel (m=2)
        int32_t *s2 = dev_zero<int32_t>((size_t) 2 * nq * BLK), *n2 = dev_zero<int32_t>(2 * nq);
        Q4xIxPickRun pks[2] = {
            {dq, pool_p, s2, n2, nq, qp0, dbt, PAGE},
            {dq, pool_p, s2 + (size_t) nq * BLK, n2 + nq, nq, qp0, dbt, PAGE},
        };
        CHECK(q4x_ix_pick_runs(pks, 2, HEADS, R4, BLK, dscratch, sc_floats, nullptr));
        const auto s2_h = dev_down(s2, (size_t) 2 * nq * BLK), sr_h = dev_down(s_ref, (size_t) nq * BLK);
        CHECK(std::memcmp(s2_h.data(), sr_h.data(), (size_t) nq * BLK * 4) == 0);
        CHECK(std::memcmp(s2_h.data() + (size_t) nq * BLK, sr_h.data(), (size_t) nq * BLK * 4) == 0);
        (void) hipFree(s2), (void) hipFree(n2);
      }
      (void) hipFree(dq), (void) hipFree(s_ref), (void) hipFree(s_got), (void) hipFree(n_ref), (void) hipFree(n_got);
    }
    // Refusals: mismatched block_table / page_size, non-power-of-2 page_size, page_size < ratio
    Q4xIxPoolRun badp = p1;
    badp.page_size = 0;
    CHECK(!q4x_ix_pool_runs(&badp, 1, R4, RING4, &rope, dkn, 1e-6f, nullptr));
    badp.page_size = 300;
    CHECK(!q4x_ix_pool_runs(&badp, 1, R4, RING4, &rope, dkn, 1e-6f, nullptr));
    badp.page_size = 2;  // < ratio
    CHECK(!q4x_ix_pool_runs(&badp, 1, R4, RING4, &rope, dkn, 1e-6f, nullptr));
    (void) hipFree(dbt), (void) hipFree(draw_all), (void) hipFree(ring_c), (void) hipFree(ring_p),
        (void) hipFree(pool_c), (void) hipFree(pool_p);
  }
  (void) hipFree(dscratch), (void) hipFree(dqn), (void) hipFree(dkn);
  std::printf("  q4x_ix_{q,pool,pick}_runs: 8 seqs (nv<=blocks, nv>blocks, ties, mixed n_tok) + paged bit-exact\n");
}

static void test_attn_core_many_q4x() {
  constexpr uint32_t H = 24, KV = 2, D = Q4X_HEAD_DIM, S = 8, RATIO = 32, BLOCKS = 16, kMaxCtx = 8192;
  AttnCoreDesc d{};
  d.heads = H, d.kv_heads = KV, d.dk = d.dv = D;
  d.k_rows = d.v_rows = ATTN_ROWS_Q8_0;
  d.scaling = 1.0f / std::sqrt((float) D);
  d.term = ATTN_TERM_NONE, d.gate = ATTN_GATE_VALUE, d.block = ATTN_BLOCK_HEADS;
  d.ratio = RATIO, d.unit = 128, d.apart = false, d.max_tokens = 64, d.max_keys = kMaxCtx;
  const uint64_t sb = attn_core_scratch(&d);
  void* scratch = dev_zero<uint8_t>(sb);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&d, scratch, sb, err);
  CHECK(c != nullptr);

  const uint32_t pos0[S] = {100, 480, 512, 1024, 2047, 3000, 4096, 6000};
  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 2, 1, 3, 1, 2, 1, 1}};
  const uint64_t rb = q4x_kv_row_bytes(KV * D);
  uint8_t *kc[S], *vc[S];
  for (uint32_t r = 0; r < S; r++) {
    const uint32_t nrows = pos0[r] + 8;
    std::vector<float> kv_k((size_t) nrows * KV * D), kv_v((size_t) nrows * KV * D);
    for (auto& v : kv_k) v = urnd(0.4f);
    for (auto& v : kv_v) v = urnd(0.4f);
    float *dk = dev_up(kv_k), *dv = dev_up(kv_v);
    kc[r] = dev_zero<uint8_t>(nrows * rb), vc[r] = dev_zero<uint8_t>(nrows * rb);
    CHECK(q4x_kv_put(dk, dv, nrows, KV * D, kc[r], vc[r], nullptr));
    (void) hipFree(dk), (void) hipFree(dv);
  }

  for (int tc = 0; tc < 2; tc++) {
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
    std::vector<float> q((size_t) total * H * D), g((size_t) total * H * D);
    for (auto& v : q) v = urnd(0.3f);
    for (auto& v : g) v = urnd(1.0f);
    std::vector<int32_t> sel((size_t) total * BLOCKS, 0), npick(total, 0);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++) {
      for (uint32_t t = 0; t < lens_sets[tc][r]; t++) {
        const uint32_t nv = (pos0[r] + t + 1) / RATIO;
        if (nv <= BLOCKS) {
          npick[off + t] = (int32_t) nv;
        } else {
          npick[off + t] = (int32_t) BLOCKS;
          const uint32_t step = nv / BLOCKS;
          for (uint32_t b = 0; b < BLOCKS; b++) sel[(size_t) (off + t) * BLOCKS + b] = (int32_t) (b * step);
        }
      }
      off += lens_sets[tc][r];
    }
    float *dq = dev_up(q), *dg = dev_up(g);
    int32_t *dsel = dev_up(sel), *dnpick = dev_up(npick);
    float *out_ref = dev_zero<float>((size_t) total * H * D), *out_got = dev_zero<float>((size_t) total * H * D);
    const uint32_t x16_rows = (total + MM_TILE - 1) / MM_TILE * MM_TILE;
    const size_t x16_bytes = (size_t) x16_rows * H * D * 2;
    uint8_t *x16_ref = dev_zero<uint8_t>(x16_bytes), *x16_got = dev_zero<uint8_t>(x16_bytes);
    int32_t *ovf_ref = dev_zero<int32_t>(1), *ovf_got = dev_zero<int32_t>(1);

    AttnStep steps[S]{};
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t nr = lens_sets[tc][r];
      steps[r].q = dq + (size_t) off * H * D;
      steps[r].n_tok = nr;
      steps[r].pos0 = pos0[r];
      steps[r].keys.k = kc[r];
      steps[r].keys.v = vc[r];
      steps[r].keys.n_keys = pos0[r] + nr;
      steps[r].keys.sel = dsel + (size_t) off * BLOCKS;
      steps[r].keys.npick = dnpick + off;
      steps[r].keys.stride = BLOCKS;
      steps[r].gate = dg + (size_t) off * H * D;
      steps[r].out = out_ref + (size_t) off * H * D;
      steps[r].x16 = x16_ref;
      steps[r].overflow = ovf_ref;
      steps[r].x16_row0 = off;
      CHECK(attn_core_run(c, &steps[r], nullptr));
      steps[r].out = out_got + (size_t) off * H * D;
      steps[r].x16 = x16_got;
      steps[r].overflow = ovf_got;
      off += nr;
    }
    CHECK(attn_core_run_many(c, steps, S, nullptr));
    CHECK(std::memcmp(dev_down(out_ref, (size_t) total * H * D).data(),
                      dev_down(out_got, (size_t) total * H * D).data(), (size_t) total * H * D * 4) == 0);
    CHECK(std::memcmp(dev_down(x16_ref, x16_bytes).data(), dev_down(x16_got, x16_bytes).data(), x16_bytes) == 0);
    CHECK(dev_down(ovf_ref, 1)[0] == dev_down(ovf_got, 1)[0]);
    (void) hipFree(dq), (void) hipFree(dg), (void) hipFree(dsel), (void) hipFree(dnpick);
    (void) hipFree(out_ref), (void) hipFree(out_got), (void) hipFree(x16_ref), (void) hipFree(x16_got);
    (void) hipFree(ovf_ref), (void) hipFree(ovf_got);
  }
  for (uint32_t r = 0; r < S; r++) (void) hipFree(kc[r]), (void) hipFree(vc[r]);
  attn_core_destroy(c);
  (void) hipFree(scratch);
  std::printf("  attn_core_run_many (Q4x QSA + dense + x16 side output): 8 seqs bit-exact\n");
}

static void test_hy4_runs() {
  constexpr uint32_t S = 8, H = 32, NOPE = 192, LAT = 512, RD = 64, VD = 128, QK = NOPE + RD, ROW = LAT + RD;
  // 1) hy4_mla_q and hy4_mla_out multi-token bit-exactness vs single-token calls (validates new heads_mv_kernel!)
  {
    std::vector<uint8_t> kb = make_weights(QTYPE_Q8_0, H * LAT, NOPE);
    std::vector<uint8_t> vb = make_weights(QTYPE_Q8_0, H * VD, LAT);
    uint8_t *dkb = dev_up(kb), *dvb = dev_up(vb);
    std::vector<float> freqs(RD / 2);
    for (uint32_t i = 0; i < RD / 2; i++) freqs[i] = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) RD);
    float* dfreqs = dev_up(freqs);
    void* dtab = dev_zero<uint8_t>(hy4_mla_table_bytes(13, H));

    for (uint32_t nt : {1u, 2u, 5u, 8u, 13u}) {
      std::vector<float> q((size_t) nt * H * QK), olat((size_t) nt * H * LAT), gt((size_t) nt * H * VD);
      std::vector<int32_t> pos(nt);
      for (auto& v : q) v = urnd(0.5f);
      for (auto& v : olat) v = urnd(0.5f);
      for (auto& v : gt) v = urnd(1.0f);
      for (uint32_t t = 0; t < nt; t++) pos[t] = (int32_t) (t * 37 + 11);
      float *dq = dev_up(q), *dolat = dev_up(olat), *dgt = dev_up(gt);
      int32_t* dpos = dev_up(pos);
      float *qa_ref = dev_zero<float>((size_t) nt * H * ROW), *qa_got = dev_zero<float>((size_t) nt * H * ROW);
      float *ao_ref = dev_zero<float>((size_t) nt * H * VD), *ao_got = dev_zero<float>((size_t) nt * H * VD);
      for (uint32_t t = 0; t < nt; t++) {
        CHECK(hy4_mla_q(dq + (size_t) t * H * QK, dkb, H, NOPE, LAT, RD, dfreqs, dpos + t, 1,
                        qa_ref + (size_t) t * H * ROW, dtab, nullptr));
        CHECK(hy4_mla_out(dolat + (size_t) t * H * LAT, dvb, dgt + (size_t) t * H * VD, H, LAT, VD, 1,
                          ao_ref + (size_t) t * H * VD, dtab, nullptr));
      }
      CHECK(hy4_mla_q(dq, dkb, H, NOPE, LAT, RD, dfreqs, dpos, nt, qa_got, dtab, nullptr));
      CHECK(hy4_mla_out(dolat, dvb, dgt, H, LAT, VD, nt, ao_got, dtab, nullptr));
      CHECK(std::memcmp(dev_down(qa_ref, (size_t) nt * H * ROW).data(), dev_down(qa_got, (size_t) nt * H * ROW).data(),
                        (size_t) nt * H * ROW * 4) == 0);
      CHECK(std::memcmp(dev_down(ao_ref, (size_t) nt * H * VD).data(), dev_down(ao_got, (size_t) nt * H * VD).data(),
                        (size_t) nt * H * VD * 4) == 0);
      (void) hipFree(dq), (void) hipFree(dolat), (void) hipFree(dgt), (void) hipFree(dpos);
      (void) hipFree(qa_ref), (void) hipFree(qa_got), (void) hipFree(ao_ref), (void) hipFree(ao_got);
    }
    (void) hipFree(dkb), (void) hipFree(dvb), (void) hipFree(dfreqs), (void) hipFree(dtab);
  }

  // 2) hy4_mla_kv_runs (Q8 & F32, full & ring)
  {
    std::vector<float> norm_w(LAT), freqs(RD / 2);
    for (auto& v : norm_w) v = 0.5f + std::fabs(urnd(0.5f));
    for (uint32_t i = 0; i < RD / 2; i++) freqs[i] = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) RD);
    float *dnw = dev_up(norm_w), *dfreqs = dev_up(freqs);
    const uint32_t lens[S] = {1, 3, 1, 2, 1, 4, 1, 2};
    const int32_t pos0[S] = {5, 63, 128, 255, 511, 600, 700, 800};
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens[r];
    std::vector<float> kva((size_t) total * ROW);
    std::vector<int32_t> pos(total);
    for (auto& v : kva) v = urnd(1.0f);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < lens[r]; t++) pos[off++] = pos0[r] + (int32_t) t;
    float* dkva = dev_up(kva);
    int32_t* dpos = dev_up(pos);
    for (int q8 = 0; q8 < 2; q8++) {
      for (uint32_t slots : {0u, 512u}) {
        const uint64_t rb = hy4_mla_row_bytes(LAT, RD, q8 != 0);
        uint8_t *c_ref[S], *c_got[S];
        Hy4KvRun runs[S];
        off = 0;
        for (uint32_t r = 0; r < S; r++) {
          const uint32_t nrows = slots ? slots : (uint32_t) (pos0[r] + lens[r] + 4);
          c_ref[r] = dev_zero<uint8_t>((size_t) nrows * rb);
          c_got[r] = dev_zero<uint8_t>((size_t) nrows * rb);
          CHECK(hy4_mla_kv(dkva + (size_t) off * ROW, dnw, LAT, RD, 1e-6f, dfreqs, dpos + off, lens[r], c_ref[r], slots,
                           q8 != 0, nullptr));
          runs[r] = {dkva + (size_t) off * ROW, dpos + off, c_got[r], lens[r]};
          off += lens[r];
        }
        CHECK(hy4_mla_kv_runs(runs, S, dnw, LAT, RD, 1e-6f, dfreqs, slots, q8 != 0, nullptr));
        for (uint32_t r = 0; r < S; r++) {
          const uint32_t nrows = slots ? slots : (uint32_t) (pos0[r] + lens[r] + 4);
          CHECK(std::memcmp(dev_down(c_ref[r], (size_t) nrows * rb).data(),
                            dev_down(c_got[r], (size_t) nrows * rb).data(), (size_t) nrows * rb) == 0);
          (void) hipFree(c_ref[r]), (void) hipFree(c_got[r]);
        }
      }
    }
    CHECK(!hy4_mla_kv_runs(nullptr, 1, dnw, LAT, RD, 1e-6f, dfreqs, 0, true, nullptr));
    (void) hipFree(dnw), (void) hipFree(dfreqs), (void) hipFree(dkva), (void) hipFree(dpos);
  }

  // 3) hy4_rows_at_runs, hy4_ix_pool_at_runs, hy4_ix_select_runs
  {
    constexpr uint32_t ID = 128, IH = 16, POOL = 8, TOP = 32, KRING = 64;
    std::vector<uint8_t> wv = make_weights(QTYPE_Q8_0, ID, ID), wg = make_weights(QTYPE_Q8_0, ID, ID);
    std::vector<float> ape(POOL * ID), nw(ID), freqs(RD / 2);
    for (auto& v : ape) v = urnd(0.3f);
    for (auto& v : nw) v = 0.5f + std::fabs(urnd(0.5f));
    for (uint32_t i = 0; i < RD / 2; i++) freqs[i] = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) RD);
    uint8_t *dwv = dev_up(wv), *dwg = dev_up(wg);
    float *dape = dev_up(ape), *dnw = dev_up(nw), *dfreqs = dev_up(freqs);

    const uint32_t lens[S] = {1, 3, 1, 2, 1, 4, 1, 2};
    const int32_t pos0[S] = {6, 7, 15, 22, 31, 61, 127, 255};
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens[r];
    std::vector<float> kn((size_t) total * ID);
    std::vector<int32_t> pos(total);
    for (auto& v : kn) v = urnd(1.0f);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < lens[r]; t++) pos[off++] = pos0[r] + (int32_t) t;
    float* dkn = dev_up(kn);
    int32_t* dpos = dev_up(pos);
    float *k_ref[S], *k_got[S], *g_ref[S], *g_got[S];
    Hy4RowsAtRun rruns[S];
    Hy4IxPoolRun pruns[S];
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      std::vector<float> ki((size_t) KRING * ID);
      for (auto& v : ki) v = urnd(0.5f);
      const uint32_t ng = ((uint32_t) pos0[r] + lens[r]) / POOL + 2;
      k_ref[r] = dev_up(ki), k_got[r] = dev_up(ki);
      g_ref[r] = dev_zero<float>((size_t) ng * ID), g_got[r] = dev_zero<float>((size_t) ng * ID);
      CHECK(hy4_rows_at(k_ref[r], dkn + (size_t) off * ID, dpos + off, lens[r], ID, KRING, nullptr));
      CHECK(hy4_ix_pool_at(k_ref[r], KRING, dwv, dwg, dape, dnw, ID, POOL, RD, 1e-6f, dfreqs, dpos + off, lens[r],
                           g_ref[r], nullptr));
      rruns[r] = {k_got[r], dkn + (size_t) off * ID, dpos + off, lens[r]};
      pruns[r] = {k_got[r], dpos + off, g_got[r], lens[r]};
      off += lens[r];
    }
    CHECK(hy4_rows_at_runs(rruns, S, ID, KRING, nullptr));
    CHECK(hy4_ix_pool_at_runs(pruns, S, KRING, dwv, dwg, dape, dnw, ID, POOL, RD, 1e-6f, dfreqs, nullptr));
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t ng = ((uint32_t) pos0[r] + lens[r]) / POOL + 2;
      CHECK(std::memcmp(dev_down(k_ref[r], (size_t) KRING * ID).data(), dev_down(k_got[r], (size_t) KRING * ID).data(),
                        (size_t) KRING * ID * 4) == 0);
      CHECK(std::memcmp(dev_down(g_ref[r], (size_t) ng * ID).data(), dev_down(g_got[r], (size_t) ng * ID).data(),
                        (size_t) ng * ID * 4) == 0);
      (void) hipFree(k_ref[r]), (void) hipFree(k_got[r]), (void) hipFree(g_ref[r]), (void) hipFree(g_got[r]);
    }
    (void) hipFree(dwv), (void) hipFree(dwg), (void) hipFree(dape), (void) hipFree(dnw), (void) hipFree(dfreqs);
    (void) hipFree(dkn), (void) hipFree(dpos);

    // hy4_ix_select_runs: case 0 all own < top; case 1 mixed own < top & own >= top + ties, n=1 & mixed n_tok
    const uint64_t sc_floats = 256ull * 1024;
    float* dscores = dev_zero<float>(sc_floats);
    void* dspread = dev_zero<uint8_t>(hy4_ix_spread_bytes());
    const int32_t spos[2][S] = {
        {16, 40, 80, 120, 160, 200, 220, 240},
        {40, 248, 256, 512, 1024, 2048, 3072, 4096},
    };
    const uint32_t slens[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 2, 1, 4, 1, 2, 1}};
    for (int pc = 0; pc < 2; pc++) {
      for (int lc = 0; lc < 2; lc++) {
        uint32_t tot = 0;
        for (uint32_t r = 0; r < S; r++) tot += slens[lc][r];
        std::vector<float> qv((size_t) tot * IH * ID), wv2((size_t) tot * IH);
        std::vector<int32_t> pv(tot);
        for (auto& v : qv) v = urnd(1.0f);
        for (auto& v : wv2) v = 0.05f + std::fabs(urnd(0.3f));
        uint32_t o2 = 0;
        for (uint32_t r = 0; r < S; r++)
          for (uint32_t t = 0; t < slens[lc][r]; t++) pv[o2++] = spos[pc][r] + (int32_t) t;
        float *dq = dev_up(qv), *dw = dev_up(wv2);
        int32_t* dp = dev_up(pv);
        int32_t *s_ref = dev_zero<int32_t>((size_t) tot * TOP), *s_got = dev_zero<int32_t>((size_t) tot * TOP);
        int32_t *n_ref = dev_zero<int32_t>(tot), *n_got = dev_zero<int32_t>(tot);
        float* dgr[S];
        Hy4IxSelectRun sruns[S];
        o2 = 0;
        for (uint32_t r = 0; r < S; r++) {
          const uint32_t nr = slens[lc][r], mg = ((uint32_t) spos[pc][r] + nr - 1) / POOL + 1;
          std::vector<float> gv((size_t) mg * ID);
          for (uint32_t g = 0; g < mg; g++) {
            if (r == 7 && g > 0 && g % 5 == 0)
              std::memcpy(&gv[(size_t) g * ID], &gv[0], ID * 4);
            else
              for (uint32_t d = 0; d < ID; d++) gv[(size_t) g * ID + d] = urnd(1.0f);
          }
          dgr[r] = dev_up(gv);
          CHECK(hy4_ix_select(dq + (size_t) o2 * IH * ID, dw + (size_t) o2 * IH, dgr[r], IH, ID, POOL, TOP, dp + o2, nr,
                              mg, dscores, s_ref + (size_t) o2 * TOP, n_ref + o2, false, dspread, nullptr));
          sruns[r] = {dq + (size_t) o2 * IH * ID, dw + (size_t) o2 * IH, dgr[r], dp + o2, s_got + (size_t) o2 * TOP,
                      n_got + o2, nr, mg};
          o2 += nr;
        }
        CHECK(hy4_ix_select_runs(sruns, S, IH, ID, POOL, TOP, dscores, sc_floats, false, dspread, nullptr));
        const auto nr_a = dev_down(n_ref, tot), ng_a = dev_down(n_got, tot);
        CHECK(std::memcmp(nr_a.data(), ng_a.data(), tot * 4) == 0);
        const auto sr_a = dev_down(s_ref, (size_t) tot * TOP), sg_a = dev_down(s_got, (size_t) tot * TOP);
        for (uint32_t t = 0; t < tot; t++)
          CHECK(std::memcmp(&sr_a[(size_t) t * TOP], &sg_a[(size_t) t * TOP], (size_t) nr_a[t] * 4) == 0);
        for (uint32_t r = 0; r < S; r++) (void) hipFree(dgr[r]);
        (void) hipFree(dq), (void) hipFree(dw), (void) hipFree(dp);
        (void) hipFree(s_ref), (void) hipFree(s_got), (void) hipFree(n_ref), (void) hipFree(n_got);
      }
    }
    (void) hipFree(dscores), (void) hipFree(dspread);
  }
  std::printf("  hy4_mla_{q,out,kv_runs} & hy4_ix_{rows,pool,select}_runs: 8 seqs bit-exact\n");
}

static void test_hy4_paged_ops() {
  constexpr uint32_t PAGE = 512, LAT = 512, RD = 64, ROW = LAT + RD, ID = 128;

  // 1) hy4_mla_kv_paged & hy4_mla_kv_runs (paged, Q8 & F32, shuffled pages + poisoned gap pages)
  {
    constexpr uint32_t S = 4, NPAGES = 16;  // 4 seqs x 3 logical pages = 12 live + 4 poisoned gap pages
    const uint32_t lens[S] = {5, 6, 4, 7};
    const int32_t pos0[S] = {510, 0, 1022, 509};  // crosses 512 & 1024 boundaries
    const int32_t bts[S][3] = {{13, 2, 9}, {7, 15, 0}, {4, 11, 6}, {14, 1, 8}};
    // Unmapped gap pages: 3, 5, 10, 12
    const int32_t gaps[4] = {3, 5, 10, 12};
    std::vector<float> norm_w(LAT), freqs(RD / 2);
    for (auto& v : norm_w) v = 0.5f + std::fabs(urnd(0.5f));
    for (uint32_t i = 0; i < RD / 2; i++) freqs[i] = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) RD);
    float *dnw = dev_up(norm_w), *dfreqs = dev_up(freqs);
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens[r];
    std::vector<float> kva((size_t) total * ROW);
    std::vector<int32_t> pos(total);
    for (auto& v : kva) v = urnd(1.0f);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < lens[r]; t++) pos[off++] = pos0[r] + (int32_t) t;
    float* dkva = dev_up(kva);
    int32_t* dpos = dev_up(pos);
    int32_t* dbt[S];
    for (uint32_t r = 0; r < S; r++) dbt[r] = dev_up(std::vector<int32_t>(bts[r], bts[r] + 3));

    for (int q8 = 0; q8 < 2; q8++) {
      const uint64_t rb = hy4_mla_row_bytes(LAT, RD, q8 != 0);
      const size_t page_bytes = (size_t) PAGE * rb;
      std::vector<uint8_t> init_pool((size_t) NPAGES * page_bytes, 0xA5u);
      uint8_t* pool_single = dev_up(init_pool);
      uint8_t* pool_runs = dev_up(init_pool);
      uint8_t* c_ref[S];
      Hy4KvRun runs[S];
      off = 0;
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nrows = (uint32_t) pos0[r] + lens[r] + 4;
        c_ref[r] = dev_zero<uint8_t>((size_t) nrows * rb);
        CHECK(hy4_mla_kv(dkva + (size_t) off * ROW, dnw, LAT, RD, 1e-6f, dfreqs, dpos + off, lens[r], c_ref[r], 0,
                         q8 != 0, nullptr));
        CHECK(hy4_mla_kv_paged(dkva + (size_t) off * ROW, dnw, LAT, RD, 1e-6f, dfreqs, dpos + off, lens[r], pool_single,
                               dbt[r], PAGE, q8 != 0, nullptr));
        runs[r] = {dkva + (size_t) off * ROW, dpos + off, pool_runs, lens[r], dbt[r], PAGE};
        off += lens[r];
      }
      CHECK(hy4_mla_kv_runs(runs, S, dnw, LAT, RD, 1e-6f, dfreqs, 0, q8 != 0, nullptr));
      const auto h_single = dev_down(pool_single, init_pool.size());
      const auto h_runs = dev_down(pool_runs, init_pool.size());
      CHECK(std::memcmp(h_single.data(), h_runs.data(), init_pool.size()) == 0);
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nrows = (uint32_t) pos0[r] + lens[r] + 4;
        const auto h_ref = dev_down(c_ref[r], (size_t) nrows * rb);
        for (uint32_t t = 0; t < lens[r]; t++) {
          const uint32_t p = (uint32_t) pos0[r] + t;
          const uint64_t phys = (uint64_t) bts[r][p / PAGE] * PAGE + (p % PAGE);
          CHECK(std::memcmp(&h_ref[(size_t) p * rb], &h_runs[(size_t) phys * rb], (size_t) rb) == 0);
        }
        (void) hipFree(c_ref[r]);
      }
      for (int32_t gp : gaps) {
        const uint8_t* p = &h_runs[(size_t) gp * page_bytes];
        for (size_t i = 0; i < page_bytes; i++) CHECK(p[i] == 0xA5u);
      }
      // Refusals: slots != 0 with block_table, non-pow2 page_size, page_size == 0
      CHECK(!hy4_mla_kv_runs(runs, S, dnw, LAT, RD, 1e-6f, dfreqs, 512, q8 != 0, nullptr));
      CHECK(!hy4_mla_kv_paged(dkva, dnw, LAT, RD, 1e-6f, dfreqs, dpos, 1, pool_runs, dbt[0], 0, q8 != 0, nullptr));
      CHECK(!hy4_mla_kv_paged(dkva, dnw, LAT, RD, 1e-6f, dfreqs, dpos, 1, pool_runs, dbt[0], 300, q8 != 0, nullptr));
      (void) hipFree(pool_single), (void) hipFree(pool_runs);
    }
    for (uint32_t r = 0; r < S; r++) (void) hipFree(dbt[r]);
    (void) hipFree(dnw), (void) hipFree(dfreqs), (void) hipFree(dkva), (void) hipFree(dpos);
  }

  // 2) hy4_ix_pool_at_paged & hy4_ix_pool_at_runs (paged, pool=4 & pool=8, crossing 512-token page boundaries)
  for (uint32_t POOL : {4u, 8u}) {
    constexpr uint32_t S = 4, KRING = 64, NPAGES = 16;
    const uint32_t GPP = PAGE / POOL;
    std::vector<uint8_t> wv = make_weights(QTYPE_Q8_0, ID, ID), wg = make_weights(QTYPE_Q8_0, ID, ID);
    std::vector<float> ape(POOL * ID), nw(ID), freqs(RD / 2);
    for (auto& v : ape) v = urnd(0.3f);
    for (auto& v : nw) v = 0.5f + std::fabs(urnd(0.5f));
    for (uint32_t i = 0; i < RD / 2; i++) freqs[i] = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) RD);
    uint8_t *dwv = dev_up(wv), *dwg = dev_up(wg);
    float *dape = dev_up(ape), *dnw = dev_up(nw), *dfreqs = dev_up(freqs);
    const uint32_t lens[S] = {10, 10, 10, 10};
    const int32_t pos0[S] = {507, 1019, 3, 511};  // completes groups on both sides of 512 / 1024 boundaries
    const int32_t bts[S][3] = {{11, 2, 14}, {9, 4, 1}, {15, 7, 3}, {6, 12, 8}};
    const int32_t gaps[4] = {0, 5, 10, 13};
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens[r];
    std::vector<int32_t> pos(total);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < lens[r]; t++) pos[off++] = pos0[r] + (int32_t) t;
    int32_t* dpos = dev_up(pos);
    int32_t* dbt[S];
    for (uint32_t r = 0; r < S; r++) dbt[r] = dev_up(std::vector<int32_t>(bts[r], bts[r] + 3));
    const float kPoison = -987654.25f;
    std::vector<float> init_pool((size_t) NPAGES * GPP * ID, kPoison);
    float* gpool_single = dev_up(init_pool);
    float* gpool_runs = dev_up(init_pool);
    float *k_dev[S], *g_ref[S];
    Hy4IxPoolRun pruns[S];
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      std::vector<float> ki((size_t) KRING * ID);
      for (auto& v : ki) v = urnd(0.5f);
      const uint32_t ng = ((uint32_t) pos0[r] + lens[r]) / POOL + 2;
      k_dev[r] = dev_up(ki);
      g_ref[r] = dev_zero<float>((size_t) ng * ID);
      CHECK(hy4_ix_pool_at(k_dev[r], KRING, dwv, dwg, dape, dnw, ID, POOL, RD, 1e-6f, dfreqs, dpos + off, lens[r],
                           g_ref[r], nullptr));
      CHECK(hy4_ix_pool_at_paged(k_dev[r], KRING, dwv, dwg, dape, dnw, ID, POOL, RD, 1e-6f, dfreqs, dpos + off, lens[r],
                                 gpool_single, dbt[r], PAGE, nullptr));
      pruns[r] = {k_dev[r], dpos + off, gpool_runs, lens[r], dbt[r], PAGE};
      off += lens[r];
    }
    CHECK(hy4_ix_pool_at_runs(pruns, S, KRING, dwv, dwg, dape, dnw, ID, POOL, RD, 1e-6f, dfreqs, nullptr));
    const auto h_single = dev_down(gpool_single, init_pool.size());
    const auto h_runs = dev_down(gpool_runs, init_pool.size());
    CHECK(std::memcmp(h_single.data(), h_runs.data(), init_pool.size() * 4) == 0);
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t ng = ((uint32_t) pos0[r] + lens[r]) / POOL + 2;
      const auto h_ref = dev_down(g_ref[r], (size_t) ng * ID);
      for (uint32_t t = 0; t < lens[r]; t++) {
        const uint32_t p = (uint32_t) pos0[r] + t;
        if ((p + 1) % POOL) continue;
        const uint32_t g = p / POOL;
        const uint64_t phys_g = (uint64_t) bts[r][g / GPP] * GPP + (g % GPP);
        CHECK(std::memcmp(&h_ref[(size_t) g * ID], &h_runs[(size_t) phys_g * ID], ID * 4) == 0);
      }
      (void) hipFree(k_dev[r]), (void) hipFree(g_ref[r]), (void) hipFree(dbt[r]);
    }
    for (int32_t gp : gaps) {
      const float* p = &h_runs[(size_t) gp * GPP * ID];
      for (size_t i = 0; i < (size_t) GPP * ID; i++) CHECK(p[i] == kPoison);
    }
    CHECK(!hy4_ix_pool_at_paged(gpool_runs, KRING, dwv, dwg, dape, dnw, ID, POOL, RD, 1e-6f, dfreqs, dpos, 1, gpool_runs,
                                dpos, 2, nullptr));  // page_size < pool
    CHECK(!hy4_ix_pool_at_paged(gpool_runs, KRING, dwv, dwg, dape, dnw, ID, POOL, RD, 1e-6f, dfreqs, dpos, 1, gpool_runs,
                                dpos, 300, nullptr));  // non-pow2 page_size
    (void) hipFree(gpool_single), (void) hipFree(gpool_runs), (void) hipFree(dpos);
    (void) hipFree(dwv), (void) hipFree(dwg), (void) hipFree(dape), (void) hipFree(dnw), (void) hipFree(dfreqs);
  }

  // 3) hy4_ix_select_paged & hy4_ix_select_runs: all 4 score kernels (ix_score, persist, mm, mm2) + wide spread
  {
    constexpr uint32_t POOL = 4, GPP = PAGE / POOL, TOP = 64;
    const uint64_t sc_floats = 512ull * 1024;
    float* dscores = dev_zero<float>(sc_floats);
    void* dspread = dev_zero<uint8_t>(hy4_ix_spread_bytes());

    // Single-seq tests across all 4 score kernels:
    //   (read=false, H=16 -> persist; read=false, H=8 -> ix_score; read=true, H=16 -> mm2; read=true, H=8 -> mm)
    //   plus long case (4200 groups -> wide radix spread path with persist kernel)
    struct Case {
      uint32_t heads, n_tok, n_pages;
      bool read;
    };
    const Case cases[5] = {
        {16, 4, 6, false},   // ix_score_persist_kernel
        {8, 4, 6, false},    // ix_score_kernel
        {16, 20, 6, true},   // ix_score_mm2_kernel
        {8, 20, 6, true},    // ix_score_mm_kernel
        {16, 2, 34, false},  // ix_score_persist_kernel + ix_wide_* spread (>4096 groups: 34*128 = 4352)
    };
    for (const Case& c : cases) {
      const uint32_t MG = c.n_pages * GPP;
      const uint32_t TOTAL_PAGES = c.n_pages + 4;  // 4 extra NaN-poisoned gap pages
      std::vector<int32_t> bt(c.n_pages);
      for (uint32_t i = 0; i < c.n_pages; i++) bt[i] = (int32_t) ((i * 7 + 3) % TOTAL_PAGES);
      // Guarantee distinct physical pages via deterministic shuffle of [0 .. TOTAL_PAGES - 1]
      std::vector<int32_t> perm(TOTAL_PAGES);
      for (uint32_t i = 0; i < TOTAL_PAGES; i++) perm[i] = (int32_t) i;
      uint32_t st = 0x12345678u + c.heads * 17u + (c.read ? 3u : 0u) + c.n_pages;
      for (uint32_t i = TOTAL_PAGES - 1; i > 0; i--) {
        st = st * 1664525u + 1013904223u;
        std::swap(perm[i], perm[st % (i + 1)]);
      }
      for (uint32_t i = 0; i < c.n_pages; i++) bt[i] = perm[i];
      std::vector<float> contig((size_t) MG * ID);
      for (uint32_t g = 0; g < MG; g++) {
        if (g > 0 && g % 19 == 0)
          std::memcpy(&contig[(size_t) g * ID], &contig[0], ID * 4);  // ties
        else
          for (uint32_t d = 0; d < ID; d++) contig[(size_t) g * ID + d] = urnd(1.0f);
      }
      std::vector<float> pool((size_t) TOTAL_PAGES * GPP * ID, std::numeric_limits<float>::quiet_NaN());
      for (uint32_t lp = 0; lp < c.n_pages; lp++)
        std::memcpy(&pool[(size_t) bt[lp] * GPP * ID], &contig[(size_t) lp * GPP * ID], (size_t) GPP * ID * 4);
      std::vector<float> qv((size_t) c.n_tok * c.heads * ID), wv((size_t) c.n_tok * c.heads);
      std::vector<int32_t> pv(c.n_tok);
      for (auto& v : qv) v = urnd(1.0f);
      for (auto& v : wv) v = 0.05f + std::fabs(urnd(0.3f));
      const int32_t p_base = (int32_t) (c.n_pages * PAGE - c.n_tok - 1);
      for (uint32_t t = 0; t < c.n_tok; t++) pv[t] = p_base + (int32_t) t;
      float *dq = dev_up(qv), *dw = dev_up(wv), *dc = dev_up(contig), *dp_pool = dev_up(pool);
      int32_t *dpos = dev_up(pv), *dbt = dev_up(bt);
      int32_t *s_ref = dev_zero<int32_t>((size_t) c.n_tok * TOP), *s_got = dev_zero<int32_t>((size_t) c.n_tok * TOP);
      int32_t *n_ref = dev_zero<int32_t>(c.n_tok), *n_got = dev_zero<int32_t>(c.n_tok);
      CHECK(hy4_ix_select(dq, dw, dc, c.heads, ID, POOL, TOP, dpos, c.n_tok, MG, dscores, s_ref, n_ref, c.read, dspread,
                          nullptr));
      CHECK(hy4_ix_select_paged(dq, dw, dp_pool, c.heads, ID, POOL, TOP, dpos, c.n_tok, MG, dscores, s_got, n_got,
                                c.read, dspread, dbt, PAGE, nullptr));
      const auto nr = dev_down(n_ref, c.n_tok), ng = dev_down(n_got, c.n_tok);
      CHECK(std::memcmp(nr.data(), ng.data(), c.n_tok * 4) == 0);
      const auto sr = dev_down(s_ref, (size_t) c.n_tok * TOP), sg = dev_down(s_got, (size_t) c.n_tok * TOP);
      for (uint32_t t = 0; t < c.n_tok; t++)
        CHECK(std::memcmp(&sr[(size_t) t * TOP], &sg[(size_t) t * TOP], (size_t) nr[t] * 4) == 0);
      (void) hipFree(dq), (void) hipFree(dw), (void) hipFree(dc), (void) hipFree(dp_pool);
      (void) hipFree(dpos), (void) hipFree(dbt), (void) hipFree(s_ref), (void) hipFree(s_got);
      (void) hipFree(n_ref), (void) hipFree(n_got);
    }

    // Batched multi-seq hy4_ix_select_runs with shared paged pool (exercises ix_score_runs_kernel)
    constexpr uint32_t S = 4, P_PER = 4, TOTAL_P = 20;
    const uint32_t slens[S] = {1, 3, 2, 4};
    const int32_t spos[S] = {80, 512, 1024, 1800};  // mix of own < top and own >= top across pages
    uint32_t tot = 0;
    for (uint32_t r = 0; r < S; r++) tot += slens[r];
    std::vector<float> qv((size_t) tot * 16 * ID), wv((size_t) tot * 16);
    std::vector<int32_t> pv(tot);
    for (auto& v : qv) v = urnd(1.0f);
    for (auto& v : wv) v = 0.05f + std::fabs(urnd(0.3f));
    uint32_t o2 = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < slens[r]; t++) pv[o2++] = spos[r] + (int32_t) t;
    std::vector<int32_t> perm(TOTAL_P);
    for (uint32_t i = 0; i < TOTAL_P; i++) perm[i] = (int32_t) i;
    uint32_t st = 0xCAFEBABEu;
    for (uint32_t i = TOTAL_P - 1; i > 0; i--) {
      st = st * 1664525u + 1013904223u;
      std::swap(perm[i], perm[st % (i + 1)]);
    }
    std::vector<float> pool((size_t) TOTAL_P * GPP * ID, std::numeric_limits<float>::quiet_NaN());
    float *dq = dev_up(qv), *dw = dev_up(wv);
    int32_t* dp = dev_up(pv);
    int32_t *s_ref = dev_zero<int32_t>((size_t) tot * TOP), *s_got = dev_zero<int32_t>((size_t) tot * TOP);
    int32_t *n_ref = dev_zero<int32_t>(tot), *n_got = dev_zero<int32_t>(tot);
    float* dgr_ref[S];
    int32_t* dbt[S];
    Hy4IxSelectRun sruns[S];
    o2 = 0;
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t nr = slens[r], mg = ((uint32_t) spos[r] + nr - 1) / POOL + 1;
      const uint32_t np = (mg + GPP - 1) / GPP;
      CHECK(np <= P_PER);
      std::vector<float> gv((size_t) mg * ID);
      for (auto& v : gv) v = urnd(1.0f);
      std::vector<int32_t> bt(np);
      for (uint32_t lp = 0; lp < np; lp++) {
        bt[lp] = perm[r * P_PER + lp];
        const uint32_t cnt = lp + 1 < np ? GPP : mg - lp * GPP;
        std::memcpy(&pool[(size_t) bt[lp] * GPP * ID], &gv[(size_t) lp * GPP * ID], (size_t) cnt * ID * 4);
      }
      dgr_ref[r] = dev_up(gv);
      dbt[r] = dev_up(bt);
      CHECK(hy4_ix_select(dq + (size_t) o2 * 16 * ID, dw + (size_t) o2 * 16, dgr_ref[r], 16, ID, POOL, TOP, dp + o2, nr,
                          mg, dscores, s_ref + (size_t) o2 * TOP, n_ref + o2, false, dspread, nullptr));
      sruns[r] = {dq + (size_t) o2 * 16 * ID, dw + (size_t) o2 * 16, nullptr, dp + o2, s_got + (size_t) o2 * TOP,
                  n_got + o2, nr, mg, dbt[r], PAGE};
      o2 += nr;
    }
    float* dpool = dev_up(pool);
    for (uint32_t r = 0; r < S; r++) sruns[r].groups = dpool;
    CHECK(hy4_ix_select_runs(sruns, S, 16, ID, POOL, TOP, dscores, sc_floats, false, dspread, nullptr));
    const auto nr_a = dev_down(n_ref, tot), ng_a = dev_down(n_got, tot);
    CHECK(std::memcmp(nr_a.data(), ng_a.data(), tot * 4) == 0);
    const auto sr_a = dev_down(s_ref, (size_t) tot * TOP), sg_a = dev_down(s_got, (size_t) tot * TOP);
    for (uint32_t t = 0; t < tot; t++)
      CHECK(std::memcmp(&sr_a[(size_t) t * TOP], &sg_a[(size_t) t * TOP], (size_t) nr_a[t] * 4) == 0);
    CHECK(!hy4_ix_select_paged(dq, dw, dpool, 16, ID, POOL, TOP, dp, 1, 100, dscores, s_got, n_got, false, dspread,
                               dbt[0], 2, nullptr));  // page_size < pool
    for (uint32_t r = 0; r < S; r++) (void) hipFree(dgr_ref[r]), (void) hipFree(dbt[r]);
    (void) hipFree(dpool), (void) hipFree(dq), (void) hipFree(dw), (void) hipFree(dp);
    (void) hipFree(s_ref), (void) hipFree(s_got), (void) hipFree(n_ref), (void) hipFree(n_got);
    (void) hipFree(dscores), (void) hipFree(dspread);
  }
  std::printf("  hy4 paged ops (mla_kv, ix_pool_at, ix_select all 4 scorers + wide + runs): bit-exact\n");
}

static void test_attn_core_many_hy4() {
  constexpr uint32_t S = 8, H = 32, LAT = 512, RD = 64, ROW = LAT + RD, POOL = 8, TOP = 32;
  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 2, 1, 4, 1, 2, 2}};
  const int32_t pos0[S] = {20, 100, 256, 511, 600, 900, 1200, 1500};
  std::vector<float> sinks(H);
  for (auto& v : sinks) v = urnd(1.0f);
  float* dsinks = dev_up(sinks);

  for (int sparse = 0; sparse < 2; sparse++) {
    for (int q8 = 0; q8 < 2; q8++) {
      const uint32_t window = sparse ? 0 : 512, slots = sparse ? 0 : 600;
      AttnCoreDesc d{};
      d.heads = H, d.kv_heads = 1, d.dk = ROW, d.dv = LAT;
      d.k_rows = d.v_rows = q8 ? ATTN_ROWS_MLA_Q8 : ATTN_ROWS_MLA_F32;
      d.window = window, d.slots = slots, d.scaling = 1.0f / std::sqrt((float) ROW);
      d.term = ATTN_TERM_NONE, d.sink = ATTN_SINK_HEAD, d.gate = ATTN_GATE_NONE;
      d.block = ATTN_BLOCK_HEADS, d.ratio = sparse ? POOL : 0, d.unit = 32, d.apart = true;
      d.max_tokens = 64, d.max_keys = 4096;
      const uint64_t sb = attn_core_scratch(&d);
      void* scratch = dev_zero<uint8_t>(sb);
      char err[OSMOS_ERR] = "";
      AttnCore* c = attn_core_create(&d, scratch, sb, err);
      CHECK(c != nullptr);

      const uint64_t rb = hy4_mla_row_bytes(LAT, RD, q8 != 0);
      std::vector<float> nw(LAT, 1.0f), freqs(RD / 2, 0.01f);
      float *dnw = dev_up(nw), *dfreqs = dev_up(freqs);
      uint8_t* cache[S];
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nrows = slots ? slots : (uint32_t) (pos0[r] + 16);
        cache[r] = dev_zero<uint8_t>((size_t) nrows * rb);
        std::vector<float> kva((size_t) nrows * ROW);
        std::vector<int32_t> pv(nrows);
        for (auto& v : kva) v = urnd(0.4f);
        for (uint32_t i = 0; i < nrows; i++) pv[i] = (int32_t) i;
        float* dk = dev_up(kva);
        int32_t* dp = dev_up(pv);
        CHECK(hy4_mla_kv(dk, dnw, LAT, RD, 1e-6f, dfreqs, dp, nrows, cache[r], slots, q8 != 0, nullptr));
        (void) hipFree(dk), (void) hipFree(dp);
      }

      for (int tc = 0; tc < 2; tc++) {
        uint32_t total = 0;
        for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
        std::vector<float> qa((size_t) total * H * ROW);
        std::vector<int32_t> pos(total), sel((size_t) total * TOP, 0), nsel(total, 0);
        for (auto& v : qa) v = urnd(0.3f);
        uint32_t off = 0;
        for (uint32_t r = 0; r < S; r++) {
          for (uint32_t t = 0; t < lens_sets[tc][r]; t++) {
            const uint32_t p = (uint32_t) pos0[r] + t;
            pos[off + t] = (int32_t) p;
            if (sparse) {
              const uint32_t own = p / POOL;
              if (own < TOP) {
                for (uint32_t g = 0; g <= own; g++) sel[(size_t) (off + t) * TOP + g] = (int32_t) g;
                nsel[off + t] = (int32_t) own + 1;
              } else {
                const uint32_t step = own / (TOP - 1);
                for (uint32_t i = 0; i < TOP - 1; i++) sel[(size_t) (off + t) * TOP + i] = (int32_t) (i * step);
                sel[(size_t) (off + t) * TOP + TOP - 1] = (int32_t) own;
                nsel[off + t] = (int32_t) TOP;
              }
            }
          }
          off += lens_sets[tc][r];
        }
        float *dqa = dev_up(qa), *o_ref = dev_zero<float>((size_t) total * H * LAT),
              *o_got = dev_zero<float>((size_t) total * H * LAT);
        int32_t *dpos = dev_up(pos), *dsel = sparse ? dev_up(sel) : nullptr, *dnsel = sparse ? dev_up(nsel) : nullptr;
        AttnStep steps[S]{};
        off = 0;
        for (uint32_t r = 0; r < S; r++) {
          steps[r].q = dqa + (size_t) off * H * ROW;
          steps[r].n_tok = lens_sets[tc][r];
          steps[r].pos = dpos + off;
          steps[r].sink = dsinks;
          steps[r].out = o_ref + (size_t) off * H * LAT;
          steps[r].read = false;
          steps[r].keys.k = steps[r].keys.v = cache[r];
          steps[r].keys.sel = sparse ? dsel + (size_t) off * TOP : nullptr;
          steps[r].keys.npick = sparse ? dnsel + off : nullptr;
          steps[r].keys.stride = sparse ? TOP : 0;
          CHECK(attn_core_run(c, &steps[r], nullptr));
          steps[r].out = o_got + (size_t) off * H * LAT;
          off += lens_sets[tc][r];
        }
        CHECK(attn_core_run_many(c, steps, S, nullptr));
        CHECK(std::memcmp(dev_down(o_ref, (size_t) total * H * LAT).data(),
                          dev_down(o_got, (size_t) total * H * LAT).data(), (size_t) total * H * LAT * 4) == 0);
        (void) hipFree(dqa), (void) hipFree(o_ref), (void) hipFree(o_got), (void) hipFree(dpos);
        if (sparse) (void) hipFree(dsel), (void) hipFree(dnsel);
      }
      for (uint32_t r = 0; r < S; r++) (void) hipFree(cache[r]);
      (void) hipFree(dnw), (void) hipFree(dfreqs);
      attn_core_destroy(c);
      (void) hipFree(scratch);
    }
  }
  (void) hipFree(dsinks);
  std::printf("  attn_core_run_many (Hy4 MLA Q8+F32, sliding+sparse, n=1 & mixed): 8 seqs bit-exact\n");
}

static void test_ds4_ops_runs() {
  constexpr uint32_t S = 8, HD = 512, RD = 64, QH = 64, SLOTS = 192, RATIO = 4, PEND = 20;
  std::vector<float> freqs(RD / 2), kw(HD);
  for (uint32_t i = 0; i < RD / 2; i++) freqs[i] = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) RD);
  for (auto& v : kw) v = 0.5f + std::fabs(urnd(0.5f));
  float *dfreqs = dev_up(freqs), *dkw = dev_up(kw);

  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 1, 2, 4, 1, 2, 1}};
  const int32_t pos0[S] = {0, 3, 7, 15, 63, 127, 255, 511};

  // 1) ops_kv_finish_runs
  for (int tc = 0; tc < 2; tc++) {
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
    std::vector<float> kv((size_t) total * HD), q((size_t) total * QH * HD);
    std::vector<int32_t> pos(total);
    for (auto& v : kv) v = urnd(1.0f);
    for (auto& v : q) v = urnd(0.5f);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < lens_sets[tc][r]; t++) pos[off++] = pos0[r] + (int32_t) t;
    const uint64_t rb = kv_row_bytes(KV_FP8, HD);
    float *kv_ref = dev_up(kv), *kv_got = dev_up(kv), *q_ref = dev_up(q), *q_got = dev_up(q);
    int32_t* dpos = dev_up(pos);
    uint8_t *ring_ref[S], *ring_got[S];
    OpsKvFinishRun runs[S];
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      ring_ref[r] = dev_zero<uint8_t>((size_t) SLOTS * rb);
      ring_got[r] = dev_zero<uint8_t>((size_t) SLOTS * rb);
      const uint32_t nr = lens_sets[tc][r];
      CHECK(ops_kv_finish(kv_ref + (size_t) off * HD, HD, dkw, 1e-6f, RD, dfreqs, dpos + off, ring_ref[r], SLOTS,
                          q_ref + (size_t) off * QH * HD, QH, nr, nullptr));
      runs[r] = {kv_got + (size_t) off * HD, dpos + off, ring_got[r], q_got + (size_t) off * QH * HD, nr};
      off += nr;
    }
    CHECK(ops_kv_finish_runs(runs, S, HD, dkw, 1e-6f, RD, dfreqs, SLOTS, QH, nullptr));
    CHECK(std::memcmp(dev_down(kv_ref, (size_t) total * HD).data(), dev_down(kv_got, (size_t) total * HD).data(),
                      (size_t) total * HD * 4) == 0);
    CHECK(std::memcmp(dev_down(q_ref, (size_t) total * QH * HD).data(), dev_down(q_got, (size_t) total * QH * HD).data(),
                      (size_t) total * QH * HD * 4) == 0);
    for (uint32_t r = 0; r < S; r++) {
      CHECK(std::memcmp(dev_down(ring_ref[r], (size_t) SLOTS * rb).data(),
                        dev_down(ring_got[r], (size_t) SLOTS * rb).data(), (size_t) SLOTS * rb) == 0);
      (void) hipFree(ring_ref[r]), (void) hipFree(ring_got[r]);
    }
    (void) hipFree(kv_ref), (void) hipFree(kv_got), (void) hipFree(q_ref), (void) hipFree(q_got), (void) hipFree(dpos);
  }

  // 2) ops_put_rows_runs & ops_compress_runs
  for (int tc = 0; tc < 2; tc++) {
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
    std::vector<float> kvc((size_t) total * HD), scg((size_t) total * HD);
    std::vector<int32_t> pos(total);
    for (auto& v : kvc) v = urnd(1.0f);
    for (auto& v : scg) v = urnd(2.0f);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < lens_sets[tc][r]; t++) pos[off++] = pos0[r] + (int32_t) t;
    float *dkvc = dev_up(kvc), *dscg = dev_up(scg);
    int32_t* dpos = dev_up(pos);
    float *pk_ref[S], *ps_ref[S], *pk_got[S], *ps_got[S];
    float *lat_ref = dev_zero<float>((size_t) total * HD), *lat_got = dev_zero<float>((size_t) total * HD);
    OpsPutRun pr_k[S], pr_s[S], pr_c[S];
    OpsCompressRun cr[S];
    const uint64_t lb = kv_row_bytes(KV_FP4_E4M3, HD);
    uint8_t* lat_p = dev_zero<uint8_t>((size_t) total * lb);
    uint8_t *ckv_ref[S], *ckv_got[S];
    const uint32_t CROWS = 256;
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      std::vector<float> init((size_t) PEND * HD);
      for (auto& v : init) v = urnd(0.5f);
      pk_ref[r] = dev_up(init); pk_got[r] = dev_up(init);
      for (auto& v : init) v = urnd(0.5f);
      ps_ref[r] = dev_up(init); ps_got[r] = dev_up(init);
      ckv_ref[r] = dev_zero<uint8_t>((size_t) CROWS * lb);
      ckv_got[r] = dev_zero<uint8_t>((size_t) CROWS * lb);
      const uint32_t nr = lens_sets[tc][r];
      CHECK(ops_put_rows(pk_ref[r], PEND, dkvc + (size_t) off * HD, dpos + off, 1, KV_F32, HD, nr, nullptr));
      CHECK(ops_put_rows(ps_ref[r], PEND, dscg + (size_t) off * HD, dpos + off, 1, KV_F32, HD, nr, nullptr));
      CHECK(ops_compress(pk_ref[r], ps_ref[r], PEND, dpos + off, RATIO, HD, nr, lat_ref + (size_t) off * HD, nullptr));
      pr_k[r] = {pk_got[r], dkvc + (size_t) off * HD, dpos + off, nr};
      pr_s[r] = {ps_got[r], dscg + (size_t) off * HD, dpos + off, nr};
      cr[r] = {pk_got[r], ps_got[r], dpos + off, lat_got + (size_t) off * HD, nr};
      off += nr;
    }
    CHECK(ops_put_rows_runs(pr_k, S, PEND, 1, KV_F32, HD, nullptr));
    CHECK(ops_put_rows_runs(pr_s, S, PEND, 1, KV_F32, HD, nullptr));
    CHECK(ops_compress_runs(cr, S, PEND, RATIO, HD, nullptr));
    CHECK(std::memcmp(dev_down(lat_ref, (size_t) total * HD).data(), dev_down(lat_got, (size_t) total * HD).data(),
                      (size_t) total * HD * 4) == 0);
    CHECK(ops_fp4_round(lat_got, (uint64_t) total * HD, KV_FP4_E4M3_BLOCK, true, lat_p, HD, nullptr));
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t nr = lens_sets[tc][r];
      CHECK(ops_put_rows(ckv_ref[r], CROWS, lat_p + (size_t) off * lb, dpos + off, RATIO, KV_FP4_E4M3, HD, nr, nullptr));
      pr_c[r] = {ckv_got[r], lat_p + (size_t) off * lb, dpos + off, nr};
      off += nr;
    }
    CHECK(ops_put_rows_runs(pr_c, S, CROWS, RATIO, KV_FP4_E4M3, HD, nullptr));
    for (uint32_t r = 0; r < S; r++) {
      CHECK(std::memcmp(dev_down(ckv_ref[r], (size_t) CROWS * lb).data(),
                        dev_down(ckv_got[r], (size_t) CROWS * lb).data(), (size_t) CROWS * lb) == 0);
      (void) hipFree(pk_ref[r]), (void) hipFree(ps_ref[r]), (void) hipFree(pk_got[r]), (void) hipFree(ps_got[r]);
      (void) hipFree(ckv_ref[r]), (void) hipFree(ckv_got[r]);
    }
    (void) hipFree(dkvc), (void) hipFree(dscg), (void) hipFree(dpos), (void) hipFree(lat_ref), (void) hipFree(lat_got),
        (void) hipFree(lat_p);
  }

  // 3) ops_index_score_dot4_runs & ops_index_score_rows_runs
  {
    constexpr uint32_t IH = 128, NH = 32, MAX_ROWS = 640, STRIDE = 640, BLK = 16, CB = 8;
    const uint64_t ib = kv_row_bytes(KV_FP4_POW2, IH);
    uint8_t* ik[S];
    for (uint32_t r = 0; r < S; r++) {
      std::vector<float> kf((size_t) MAX_ROWS * IH);
      for (auto& v : kf) v = urnd(1.5f);
      float* dkf = dev_up(kf);
      ik[r] = dev_zero<uint8_t>((size_t) MAX_ROWS * ib);
      CHECK(ops_fp4_round(dkf, (uint64_t) MAX_ROWS * IH, KV_FP4_POW2_BLOCK, false, ik[r], IH, nullptr));
      (void) hipFree(dkf);
    }
    const int32_t ipos0[S] = {7, 31, 127, 300, 777, 1023, 1800, 2500};
    for (int tc = 0; tc < 2; tc++) {
      uint32_t total = 0;
      for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
      std::vector<float> qix((size_t) total * NH * IH), wix((size_t) total * NH);
      std::vector<int32_t> pos(total);
      std::vector<uint32_t> clist((size_t) total * CB, 0), clist_n(total, 0);
      for (auto& v : qix) v = urnd(1.5f);
      for (auto& v : wix) v = 0.1f + std::fabs(urnd(0.4f));
      uint32_t off = 0;
      for (uint32_t r = 0; r < S; r++) {
        for (uint32_t t = 0; t < lens_sets[tc][r]; t++) {
          const int32_t p = ipos0[r] + (int32_t) t;
          pos[off + t] = p;
          const uint32_t vis = (uint32_t) (p + 1) / RATIO;
          const uint32_t nb = (vis + BLK - 1) / BLK;
          const uint32_t nl = nb < CB ? nb : CB;
          clist_n[off + t] = nl;
          for (uint32_t b = 0; b < nl; b++) clist[(size_t) (off + t) * CB + b] = (b * nb) / nl;
        }
        off += lens_sets[tc][r];
      }
      float *dqix = dev_up(qix), *dwix = dev_up(wix);
      CHECK(ops_fp4_round(dqix, (uint64_t) total * NH * IH, KV_FP4_POW2_BLOCK, false, nullptr, 0, nullptr));
      int32_t* dpos = dev_up(pos);
      uint32_t *dlist = dev_up(clist), *dnlist = dev_up(clist_n);
      float *sc_ref = dev_zero<float>((size_t) total * STRIDE), *sc_got = dev_zero<float>((size_t) total * STRIDE);
      OpsIndexRun iruns[S];
      off = 0;
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nr = lens_sets[tc][r];
        const uint32_t max_n = (uint32_t) (pos[off + nr - 1] + 1) / RATIO;
        CHECK(ops_index_score_dot4(dqix + (size_t) off * NH * IH, ik[r], dwix + (size_t) off * NH, dpos + off, RATIO,
                                   max_n, NH, IH, nr, sc_ref + (size_t) off * STRIDE, STRIDE, nullptr, nullptr));
        iruns[r] = {dqix + (size_t) off * NH * IH, ik[r], dwix + (size_t) off * NH, dpos + off,
                    dlist + (size_t) off * CB, dnlist + off, sc_got + (size_t) off * STRIDE, nr, max_n};
        off += nr;
      }
      CHECK(ops_index_score_dot4_runs(iruns, S, RATIO, NH, IH, STRIDE, nullptr, nullptr));
      CHECK(std::memcmp(dev_down(sc_ref, (size_t) total * STRIDE).data(),
                        dev_down(sc_got, (size_t) total * STRIDE).data(), (size_t) total * STRIDE * 4) == 0);
      // Masked candidate-rows scoring
      (void) hipMemset(sc_ref, 0, (size_t) total * STRIDE * 4);
      (void) hipMemset(sc_got, 0, (size_t) total * STRIDE * 4);
      off = 0;
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nr = lens_sets[tc][r];
        CHECK(ops_index_score_rows(dqix + (size_t) off * NH * IH, ik[r], KV_FP4_POW2, dwix + (size_t) off * NH,
                                   dpos + off, RATIO, dlist + (size_t) off * CB, dnlist + off, CB, BLK, NH, IH, nr,
                                   sc_ref + (size_t) off * STRIDE, STRIDE, nullptr));
        off += nr;
      }
      CHECK(ops_index_score_rows_runs(iruns, S, KV_FP4_POW2, RATIO, CB, BLK, NH, IH, STRIDE, nullptr));
      CHECK(std::memcmp(dev_down(sc_ref, (size_t) total * STRIDE).data(),
                        dev_down(sc_got, (size_t) total * STRIDE).data(), (size_t) total * STRIDE * 4) == 0);
      (void) hipFree(dqix), (void) hipFree(dwix), (void) hipFree(dpos), (void) hipFree(dlist), (void) hipFree(dnlist);
      (void) hipFree(sc_ref), (void) hipFree(sc_got);
    }
    for (uint32_t r = 0; r < S; r++) (void) hipFree(ik[r]);
  }
  CHECK(!ops_kv_finish_runs(nullptr, 1, HD, dkw, 1e-6f, RD, dfreqs, SLOTS, QH, nullptr));
  CHECK(!ops_put_rows_runs(nullptr, 1, SLOTS, 1, KV_F32, HD, nullptr));
  CHECK(!ops_compress_runs(nullptr, 1, PEND, RATIO, HD, nullptr));
  CHECK(!ops_index_score_dot4_runs(nullptr, 1, RATIO, 32, 128, 640, nullptr, nullptr));
  CHECK(!ops_index_score_rows_runs(nullptr, 1, KV_FP4_POW2, RATIO, 8, 16, 32, 128, 640, nullptr));
  (void) hipFree(dfreqs), (void) hipFree(dkw);
  std::printf("  ds4 ops_*_runs (kv_finish, put_rows, compress, index dot4 & rows): 8 seqs bit-exact\n");
}

static void test_ds4_paged_ops() {
  constexpr uint32_t PAGE_TOK = 512, HD = 512, IH = 128, NH = 32;

  // 1) ops_put_rows_paged & ops_put_rows_runs (paged, every={1,2,4}, KV_FP4_E4M3 & KV_FP4_POW2, shuffled + poisoned gaps)
  for (uint32_t every : {1u, 2u, 4u}) {
    const uint32_t PR = PAGE_TOK / every;
    for (int is_ik = 0; is_ik < 2; is_ik++) {
      const uint32_t fmt = is_ik ? KV_FP4_POW2 : KV_FP4_E4M3;
      const uint32_t dim = is_ik ? IH : HD;
      const uint64_t rb = kv_row_bytes((KvFmt) fmt, dim);
      constexpr uint32_t S = 4, NPAGES = 16;
      const uint32_t lens[S] = {7, 8, 6, 9};
      const int32_t pos0[S] = {509, 0, 1021, 510};  // crosses 512 & 1024 boundaries
      const int32_t bts[S][3] = {{11, 2, 14}, {7, 15, 0}, {4, 13, 6}, {9, 1, 8}};
      const int32_t gaps[4] = {3, 5, 10, 12};
      uint32_t total = 0;
      for (uint32_t r = 0; r < S; r++) total += lens[r];
      std::vector<float> fvals((size_t) total * dim);
      for (auto& v : fvals) v = urnd(1.5f);
      float* df = dev_up(fvals);
      uint8_t* dp = dev_zero<uint8_t>((size_t) total * rb);
      CHECK(ops_fp4_round(df, (uint64_t) total * dim, is_ik ? KV_FP4_POW2_BLOCK : KV_FP4_E4M3_BLOCK, !is_ik, dp, dim,
                          nullptr));
      std::vector<int32_t> pos(total);
      uint32_t off = 0;
      for (uint32_t r = 0; r < S; r++)
        for (uint32_t t = 0; t < lens[r]; t++) pos[off++] = pos0[r] + (int32_t) t;
      int32_t* dpos = dev_up(pos);
      int32_t* dbt[S];
      for (uint32_t r = 0; r < S; r++) dbt[r] = dev_up(std::vector<int32_t>(bts[r], bts[r] + 3));
      const size_t page_bytes = (size_t) PR * rb;
      std::vector<uint8_t> init_pool((size_t) NPAGES * page_bytes, 0xA5u);
      uint8_t* pool_single = dev_up(init_pool);
      uint8_t* pool_runs = dev_up(init_pool);
      uint8_t* c_ref[S];
      OpsPutRun runs[S];
      off = 0;
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nrows = ((uint32_t) pos0[r] + lens[r]) / every + 4;
        c_ref[r] = dev_zero<uint8_t>((size_t) nrows * rb);
        CHECK(ops_put_rows(c_ref[r], nrows, dp + (size_t) off * rb, dpos + off, every, fmt, dim, lens[r], nullptr));
        CHECK(ops_put_rows_paged(pool_single, dbt[r], PR, dp + (size_t) off * rb, dpos + off, every, fmt, dim, lens[r],
                                 nullptr));
        runs[r] = {pool_runs, dp + (size_t) off * rb, dpos + off, lens[r], dbt[r], PR};
        off += lens[r];
      }
      CHECK(ops_put_rows_runs(runs, S, 0, every, fmt, dim, nullptr));
      const auto h_single = dev_down(pool_single, init_pool.size());
      const auto h_runs = dev_down(pool_runs, init_pool.size());
      CHECK(std::memcmp(h_single.data(), h_runs.data(), init_pool.size()) == 0);
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nrows = ((uint32_t) pos0[r] + lens[r]) / every + 4;
        const auto h_ref = dev_down(c_ref[r], (size_t) nrows * rb);
        for (uint32_t t = 0; t < lens[r]; t++) {
          const uint32_t p1 = (uint32_t) pos0[r] + t + 1;
          if (p1 % every) continue;
          const uint32_t row = p1 / every - 1;
          const uint64_t phys = (uint64_t) bts[r][row / PR] * PR + (row % PR);
          CHECK(std::memcmp(&h_ref[(size_t) row * rb], &h_runs[(size_t) phys * rb], (size_t) rb) == 0);
        }
        (void) hipFree(c_ref[r]), (void) hipFree(dbt[r]);
      }
      for (int32_t gp : gaps) {
        const uint8_t* p = &h_runs[(size_t) gp * page_bytes];
        for (size_t i = 0; i < page_bytes; i++) CHECK(p[i] == 0xA5u);
      }
      // Refusals: slots != 0 with block_table, non-pow2 page_rows, page_rows == 0
      CHECK(!ops_put_rows_runs(runs, S, 64, every, fmt, dim, nullptr));
      CHECK(!ops_put_rows_paged(pool_runs, dpos, 0, dp, dpos, every, fmt, dim, 1, nullptr));
      CHECK(!ops_put_rows_paged(pool_runs, dpos, 300, dp, dpos, every, fmt, dim, 1, nullptr));
      (void) hipFree(df), (void) hipFree(dp), (void) hipFree(dpos), (void) hipFree(pool_single), (void) hipFree(pool_runs);
    }
  }

  // 2) ops_kv_unpack_paged (KV_FP4_E4M3 & KV_FP4_POW2 across 3 shuffled pages + poisoned gap pages)
  for (int is_ik = 0; is_ik < 2; is_ik++) {
    const uint32_t fmt = is_ik ? KV_FP4_POW2 : KV_FP4_E4M3;
    const uint32_t dim = is_ik ? IH : HD;
    const uint32_t PR = 256, ROWS = 700, NPAGES = 6;
    const uint64_t rb = kv_row_bytes((KvFmt) fmt, dim);
    std::vector<float> fvals((size_t) ROWS * dim);
    for (auto& v : fvals) v = urnd(2.0f);
    float* df = dev_up(fvals);
    uint8_t* dcontig = dev_zero<uint8_t>((size_t) ROWS * rb);
    CHECK(ops_fp4_round(df, (uint64_t) ROWS * dim, is_ik ? KV_FP4_POW2_BLOCK : KV_FP4_E4M3_BLOCK, !is_ik, dcontig, dim,
                        nullptr));
    const auto hcontig = dev_down(dcontig, (size_t) ROWS * rb);
    const std::vector<int32_t> bt = {4, 1, 5};  // gap pages: 0, 2, 3
    std::vector<uint8_t> hpool((size_t) NPAGES * PR * rb, 0xFFu);  // NaN scales in gap pages
    for (uint32_t lp = 0; lp < 3; lp++) {
      const uint32_t cnt = lp < 2 ? PR : ROWS - 2 * PR;
      std::memcpy(&hpool[(size_t) bt[lp] * PR * rb], &hcontig[(size_t) lp * PR * rb], (size_t) cnt * rb);
    }
    uint8_t* dpool = dev_up(hpool);
    int32_t* dbt = dev_up(bt);
    float *u_ref = dev_zero<float>((size_t) ROWS * dim), *u_got = dev_zero<float>((size_t) ROWS * dim);
    CHECK(ops_kv_unpack(fmt, dcontig, ROWS, dim, u_ref, nullptr));
    CHECK(ops_kv_unpack_paged(fmt, dpool, ROWS, dim, dbt, PR, u_got, nullptr));
    CHECK(std::memcmp(dev_down(u_ref, (size_t) ROWS * dim).data(), dev_down(u_got, (size_t) ROWS * dim).data(),
                      (size_t) ROWS * dim * 4) == 0);
    CHECK(!ops_kv_unpack_paged(fmt, dpool, ROWS, dim, dbt, 0, u_got, nullptr));
    CHECK(!ops_kv_unpack_paged(fmt, dpool, ROWS, dim, dbt, 300, u_got, nullptr));
    (void) hipFree(df), (void) hipFree(dcontig), (void) hipFree(dpool), (void) hipFree(dbt);
    (void) hipFree(u_ref), (void) hipFree(u_got);
  }

  // 3) ops_index_score_{fp4,dot4,rows}_paged & _{dot4,rows}_runs (ratio=2 -> PR=256, shuffled + NaN gaps + fallbacks)
  {
    constexpr uint32_t RATIO = 2, PR = PAGE_TOK / RATIO, S = 4, P_PER = 4, TOTAL_P = 20, STRIDE = 1024;
    constexpr uint32_t BLK = 16, CB = 16;
    const uint32_t lens[S] = {1, 5, 2, 4};  // includes n_tok=1 (ONE tile) & n_tok>1 (4-tok tile)
    const int32_t pos0[S] = {600, 1200, 1500, 1900};  // 300..952 compressed rows across 2..4 pages
    uint32_t total = 0;
    for (uint32_t r = 0; r < S; r++) total += lens[r];
    std::vector<float> qix((size_t) total * NH * IH), wix((size_t) total * NH);
    for (auto& v : qix) v = urnd(1.0f);
    for (auto& v : wix) v = 0.05f + std::fabs(urnd(0.3f));
    // Force fallback path on token 0, head 0: huge exponent spread across the 4 32-value blocks
    for (uint32_t d = 0; d < 32; d++) qix[d] = 1e-18f;
    for (uint32_t d = 96; d < 128; d++) qix[d] = 1e18f;
    float *dqix = dev_up(qix), *dwix = dev_up(wix);
    CHECK(ops_fp4_round(dqix, (uint64_t) total * NH * IH, KV_FP4_POW2_BLOCK, false, nullptr, 0, nullptr));
    std::vector<int32_t> pos(total);
    uint32_t off = 0;
    for (uint32_t r = 0; r < S; r++)
      for (uint32_t t = 0; t < lens[r]; t++) pos[off++] = pos0[r] + (int32_t) t;
    int32_t* dpos = dev_up(pos);

    std::vector<int32_t> perm(TOTAL_P);
    for (uint32_t i = 0; i < TOTAL_P; i++) perm[i] = (int32_t) i;
    uint32_t st = 0xD5412345u;
    for (uint32_t i = TOTAL_P - 1; i > 0; i--) {
      st = st * 1664525u + 1013904223u;
      std::swap(perm[i], perm[st % (i + 1)]);
    }
    const uint64_t ib = kv_row_bytes(KV_FP4_POW2, IH);
    std::vector<uint8_t> hpool((size_t) TOTAL_P * PR * ib, 0xFFu);  // NaN scales in gap pages
    uint8_t* dik_ref[S];
    int32_t* dbt[S];
    std::vector<uint32_t> clist((size_t) total * CB, 0), clist_n(total, 0);
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t max_n = ((uint32_t) pos0[r] + lens[r]) / RATIO;
      const uint32_t np = (max_n + PR - 1) / PR;
      CHECK(np <= P_PER);
      std::vector<float> kf((size_t) max_n * IH);
      for (auto& v : kf) v = urnd(1.0f);
      // Force extreme exponent spread on row 300 (page 1!) to exercise paged fallback in both fp4 & dot4 kernels
      if (max_n > 300) {
        for (uint32_t d = 0; d < 32; d++) kf[(size_t) 300 * IH + d] = 1e-22f;
        for (uint32_t d = 96; d < 128; d++) kf[(size_t) 300 * IH + d] = 1e20f;
      }
      float* dkf = dev_up(kf);
      dik_ref[r] = dev_zero<uint8_t>((size_t) max_n * ib);
      CHECK(ops_fp4_round(dkf, (uint64_t) max_n * IH, KV_FP4_POW2_BLOCK, false, dik_ref[r], IH, nullptr));
      (void) hipFree(dkf);
      const auto hk = dev_down(dik_ref[r], (size_t) max_n * ib);
      std::vector<int32_t> bt(np);
      for (uint32_t lp = 0; lp < np; lp++) {
        bt[lp] = perm[r * P_PER + lp];
        const uint32_t cnt = lp + 1 < np ? PR : max_n - lp * PR;
        std::memcpy(&hpool[(size_t) bt[lp] * PR * ib], &hk[(size_t) lp * PR * ib], (size_t) cnt * ib);
      }
      dbt[r] = dev_up(bt);
      for (uint32_t t = 0; t < lens[r]; t++) {
        const uint32_t nblk = (((uint32_t) pos0[r] + t + 1) / RATIO + BLK - 1) / BLK;
        uint32_t nl = 0;
        for (uint32_t b = 0; b < nblk && nl < CB; b += 3) clist[(size_t) (off + t) * CB + nl++] = b;
        clist_n[off + t] = nl;
      }
      off += lens[r];
    }
    uint8_t* dpool = dev_up(hpool);
    uint32_t *dlist = dev_up(clist), *dnlist = dev_up(clist_n);
    float *sc_ref = dev_zero<float>((size_t) total * STRIDE), *sc_fp4 = dev_zero<float>((size_t) total * STRIDE);
    float *sc_d4 = dev_zero<float>((size_t) total * STRIDE), *sc_d4r = dev_zero<float>((size_t) total * STRIDE);
    float *sc_rref = dev_zero<float>((size_t) total * STRIDE), *sc_rp = dev_zero<float>((size_t) total * STRIDE);
    float *sc_rr = dev_zero<float>((size_t) total * STRIDE);
    uint32_t* dfb = dev_zero<uint32_t>(1);
    OpsIndexRun iruns[S];
    off = 0;
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t max_n = ((uint32_t) pos0[r] + lens[r]) / RATIO;
      CHECK(ops_index_score_dot4(dqix + (size_t) off * NH * IH, dik_ref[r], dwix + (size_t) off * NH, dpos + off, RATIO,
                                 max_n, NH, IH, lens[r], sc_ref + (size_t) off * STRIDE, STRIDE, nullptr, nullptr));
      CHECK(ops_index_score_fp4_paged(dqix + (size_t) off * NH * IH, dpool, dwix + (size_t) off * NH, dpos + off, RATIO,
                                      max_n, NH, IH, lens[r], sc_fp4 + (size_t) off * STRIDE, STRIDE, dfb, dbt[r], PR,
                                      nullptr));
      CHECK(ops_index_score_dot4_paged(dqix + (size_t) off * NH * IH, dpool, dwix + (size_t) off * NH, dpos + off,
                                       RATIO, max_n, NH, IH, lens[r], sc_d4 + (size_t) off * STRIDE, STRIDE, dfb,
                                       dbt[r], PR, nullptr));
      CHECK(ops_index_score_rows(dqix + (size_t) off * NH * IH, dik_ref[r], KV_FP4_POW2, dwix + (size_t) off * NH,
                                 dpos + off, RATIO, dlist + (size_t) off * CB, dnlist + off, CB, BLK, NH, IH, lens[r],
                                 sc_rref + (size_t) off * STRIDE, STRIDE, nullptr));
      CHECK(ops_index_score_rows_paged(dqix + (size_t) off * NH * IH, dpool, KV_FP4_POW2, dwix + (size_t) off * NH,
                                       dpos + off, RATIO, dlist + (size_t) off * CB, dnlist + off, CB, BLK, NH, IH,
                                       lens[r], sc_rp + (size_t) off * STRIDE, STRIDE, dbt[r], PR, nullptr));
      iruns[r] = {dqix + (size_t) off * NH * IH, dpool, dwix + (size_t) off * NH, dpos + off, dlist + (size_t) off * CB,
                  dnlist + off, sc_d4r + (size_t) off * STRIDE, lens[r], max_n, dbt[r], PR};
      off += lens[r];
    }
    CHECK(ops_index_score_dot4_runs(iruns, S, RATIO, NH, IH, STRIDE, dfb, nullptr));
    off = 0;
    for (uint32_t r = 0; r < S; r++) iruns[r].score = sc_rr + (size_t) off * STRIDE, off += lens[r];
    CHECK(ops_index_score_rows_runs(iruns, S, KV_FP4_POW2, RATIO, CB, BLK, NH, IH, STRIDE, nullptr));
    const uint32_t fb_cnt = dev_down(dfb, 1)[0];
    CHECK(fb_cnt > 0);  // confirmed fallback path actually executed on paged data!
    const auto h_ref = dev_down(sc_ref, (size_t) total * STRIDE);
    const auto h_fp4 = dev_down(sc_fp4, (size_t) total * STRIDE);
    const auto h_d4 = dev_down(sc_d4, (size_t) total * STRIDE);
    const auto h_d4r = dev_down(sc_d4r, (size_t) total * STRIDE);
    const auto h_rref = dev_down(sc_rref, (size_t) total * STRIDE);
    const auto h_rp = dev_down(sc_rp, (size_t) total * STRIDE);
    const auto h_rr = dev_down(sc_rr, (size_t) total * STRIDE);
    for (uint32_t t = 0; t < total; t++) {
      const uint32_t vis = (uint32_t) (pos[t] + 1) / RATIO;
      CHECK(std::memcmp(&h_ref[(size_t) t * STRIDE], &h_fp4[(size_t) t * STRIDE], (size_t) vis * 4) == 0);
      CHECK(std::memcmp(&h_ref[(size_t) t * STRIDE], &h_d4[(size_t) t * STRIDE], (size_t) vis * 4) == 0);
      CHECK(std::memcmp(&h_ref[(size_t) t * STRIDE], &h_d4r[(size_t) t * STRIDE], (size_t) vis * 4) == 0);
      for (uint32_t bi = 0; bi < clist_n[t]; bi++) {
        const uint32_t b0 = clist[(size_t) t * CB + bi] * BLK;
        const uint32_t cnt = b0 + BLK <= vis ? BLK : (vis > b0 ? vis - b0 : 0);
        if (!cnt) continue;
        CHECK(std::memcmp(&h_rref[(size_t) t * STRIDE + b0], &h_rp[(size_t) t * STRIDE + b0], (size_t) cnt * 4) == 0);
        CHECK(std::memcmp(&h_rref[(size_t) t * STRIDE + b0], &h_rr[(size_t) t * STRIDE + b0], (size_t) cnt * 4) == 0);
      }
    }
    CHECK(!ops_index_score_dot4_paged(dqix, dpool, dwix, dpos, RATIO, 100, NH, IH, 1, sc_d4, STRIDE, nullptr, dbt[0], 0,
                                      nullptr));
    CHECK(!ops_index_score_fp4_paged(dqix, dpool, dwix, dpos, RATIO, 100, NH, IH, 1, sc_fp4, STRIDE, nullptr, dbt[0],
                                     300, nullptr));
    CHECK(!ops_index_score_rows_paged(dqix, dpool, KV_FP4_POW2, dwix, dpos, RATIO, dlist, dnlist, CB, BLK, NH, IH, 1,
                                      sc_rp, STRIDE, dbt[0], 300, nullptr));
    for (uint32_t r = 0; r < S; r++) (void) hipFree(dik_ref[r]), (void) hipFree(dbt[r]);
    (void) hipFree(dpool), (void) hipFree(dqix), (void) hipFree(dwix), (void) hipFree(dpos);
    (void) hipFree(dlist), (void) hipFree(dnlist), (void) hipFree(dfb);
    (void) hipFree(sc_ref), (void) hipFree(sc_fp4), (void) hipFree(sc_d4), (void) hipFree(sc_d4r);
    (void) hipFree(sc_rref), (void) hipFree(sc_rp), (void) hipFree(sc_rr);
  }
  std::printf("  ds4 paged ops (put_rows, kv_unpack, index fp4/dot4/rows + fallbacks + runs): bit-exact\n");
}

static void test_attn_core_many_ds4() {
  constexpr uint32_t S = 8, H = 64, HD = 512, WIN = 128, SLOTS = 192, MAX_SEL = 64, RATIO = 4, CKV_ROWS = 128;
  std::vector<float> sinks(H);
  for (auto& v : sinks) v = urnd(2.0f);
  float* dsinks = dev_up(sinks);

  AttnCoreDesc d{};
  d.heads = H; d.kv_heads = 1; d.dk = HD; d.dv = HD;
  d.k_rows = ATTN_ROWS_FP8; d.v_rows = ATTN_ROWS_FP8; d.s_rows = ATTN_ROWS_FP4;
  d.max_sel = MAX_SEL; d.window = WIN; d.slots = SLOTS;
  d.scaling = 1.0f / std::sqrt((float) HD);
  d.term = ATTN_TERM_NONE; d.sink = ATTN_SINK_HEAD; d.gate = ATTN_GATE_NONE;
  d.block = ATTN_BLOCK_HEADS; d.max_tokens = 32; d.max_keys = WIN + MAX_SEL;
  const uint64_t sc_b = attn_core_scratch(&d);
  void* scratch = dev_zero<uint8_t>(sc_b);
  char err[OSMOS_ERR] = "";
  AttnCore* c = attn_core_create(&d, scratch, sc_b, err);
  CHECK(c != nullptr);

  const uint64_t rb = kv_row_bytes(KV_FP8, HD), cb = kv_row_bytes(KV_FP4_E4M3, HD);
  uint8_t *ring[S], *ckv[S];
  for (uint32_t r = 0; r < S; r++) {
    std::vector<float> rf((size_t) SLOTS * HD), cf((size_t) CKV_ROWS * HD);
    for (auto& v : rf) v = urnd(0.5f);
    for (auto& v : cf) v = urnd(0.5f);
    float *drf = dev_up(rf), *dcf = dev_up(cf);
    ring[r] = dev_zero<uint8_t>((size_t) SLOTS * rb);
    ckv[r] = dev_zero<uint8_t>((size_t) CKV_ROWS * cb);
    CHECK(ops_fp8_round(drf, (uint64_t) SLOTS * HD, ring[r], HD, nullptr));
    CHECK(ops_fp4_round(dcf, (uint64_t) CKV_ROWS * HD, KV_FP4_E4M3_BLOCK, true, ckv[r], HD, nullptr));
    (void) hipFree(drf), (void) hipFree(dcf);
  }

  // Test both window-only (ckv=NULL) and window+ckv, and n=1, >16 mixed, and 34-tok verify (>kManyMax chunking)
  const uint32_t lens_sets[3][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 2, 4, 1, 2, 3, 2}, {4, 5, 4, 5, 4, 4, 4, 4}};
  const int32_t pos0[S] = {5, 31, 127, 150, 200, 260, 350, 480};
  const int32_t floors[S] = {0, 0, 10, 0, 120, 0, 300, 0};

  for (int use_ckv = 0; use_ckv < 2; use_ckv++) {
    for (int tc = 0; tc < 3; tc++) {
      uint32_t total = 0;
      for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
      std::vector<float> q((size_t) total * H * HD);
      std::vector<int32_t> pos(total), sel((size_t) total * OPS_MAX_SELECT, 0), nsel(total, 0);
      for (auto& v : q) v = urnd(0.3f);
      uint32_t off = 0;
      for (uint32_t r = 0; r < S; r++) {
        for (uint32_t t = 0; t < lens_sets[tc][r]; t++) {
          const int32_t p = pos0[r] + (int32_t) t;
          pos[off + t] = p;
          if (use_ckv) {
            const uint32_t vis = (uint32_t) (p + 1) / RATIO;
            const uint32_t k = vis < MAX_SEL ? vis : MAX_SEL;
            nsel[off + t] = (int32_t) k;
            for (uint32_t j = 0; j < k; j++) sel[(size_t) (off + t) * OPS_MAX_SELECT + j] = (int32_t) ((j * vis) / k);
          }
        }
        off += lens_sets[tc][r];
      }
      float *dq = dev_up(q), *o_ref = dev_zero<float>((size_t) total * H * HD),
            *o_got = dev_zero<float>((size_t) total * H * HD);
      int32_t *dpos = dev_up(pos), *dsel = use_ckv ? dev_up(sel) : nullptr, *dnsel = use_ckv ? dev_up(nsel) : nullptr;
      AttnStep steps[S]{};
      off = 0;
      for (uint32_t r = 0; r < S; r++) {
        steps[r].q = dq + (size_t) off * H * HD;
        steps[r].n_tok = lens_sets[tc][r];
        steps[r].pos = dpos + off;
        steps[r].sink = dsinks;
        steps[r].out = o_ref + (size_t) off * H * HD;
        steps[r].keys.k = steps[r].keys.v = ring[r];
        steps[r].keys.rows = use_ckv ? ckv[r] : nullptr;
        steps[r].keys.floor = floors[r];
        steps[r].keys.sel = use_ckv ? dsel + (size_t) off * OPS_MAX_SELECT : nullptr;
        steps[r].keys.npick = use_ckv ? dnsel + off : nullptr;
        steps[r].keys.stride = use_ckv ? OPS_MAX_SELECT : 0;
        CHECK(attn_core_run(c, &steps[r], nullptr));
        steps[r].out = o_got + (size_t) off * H * HD;
        off += lens_sets[tc][r];
      }
      CHECK(attn_core_run_many(c, steps, S, nullptr));
      CHECK(std::memcmp(dev_down(o_ref, (size_t) total * H * HD).data(),
                        dev_down(o_got, (size_t) total * H * HD).data(), (size_t) total * H * HD * 4) == 0);
      (void) hipFree(dq), (void) hipFree(o_ref), (void) hipFree(o_got), (void) hipFree(dpos);
      if (use_ckv) (void) hipFree(dsel), (void) hipFree(dnsel);
    }
  }
  for (uint32_t r = 0; r < S; r++) (void) hipFree(ring[r]), (void) hipFree(ckv[r]);
  attn_core_destroy(c);
  (void) hipFree(scratch);
  (void) hipFree(dsinks);
  std::printf("  attn_core_run_many (DS4 latent FP8+FP4, window-only & ckv, n=1 & >16 mixed): 8 seqs bit-exact\n");
}

static void test_ink2_ops_runs() {
  constexpr uint32_t S = 8, C = 384, TAPS = 4, K = 6, H = 24, KV = 8, D = INK2_MAX_HEAD, R = 16;
  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 1, 2, 4, 1, 2, 1}};
  const uint32_t pos0[S] = {0, 15, 63, 128, 255, 511, 1024, 2047};

  // 1) ink2_conv_keep_runs & ink2_moe_conv_runs
  {
    std::vector<float> w((size_t) C * TAPS);
    for (auto& v : w) v = urnd(0.3f);
    float* dw = dev_up(w);
    for (int tc = 0; tc < 2; tc++) {
      uint32_t total = 0;
      for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
      std::vector<float> x((size_t) total * C), add((size_t) total * C);
      for (auto& v : x) v = urnd(1.0f);
      for (auto& v : add) v = urnd(0.5f);
      float *dx = dev_up(x), *dadd = dev_up(add);
      float *y_ref = dev_zero<float>((size_t) total * C), *y_got = dev_zero<float>((size_t) total * C);
      float *hist[S], *k_ref[S], *k_got[S];
      Ink2ConvRun cruns[S];
      uint32_t off = 0;
      for (uint32_t r = 0; r < S; r++) {
        std::vector<float> hh((size_t) (TAPS - 1) * C);
        for (auto& v : hh) v = urnd(0.5f);
        hist[r] = (r == 0) ? nullptr : dev_up(hh);
        k_ref[r] = dev_zero<float>((size_t) lens_sets[tc][r] * C);
        k_got[r] = dev_zero<float>((size_t) lens_sets[tc][r] * C);
        const float* a_ptr = (r % 2 == 0) ? dadd + (size_t) off * C : nullptr;
        CHECK(ink2_conv_keep(dx + (size_t) off * C, lens_sets[tc][r], C, TAPS, dw, hist[r], 1.0f, 0.4472136f, a_ptr,
                             y_ref + (size_t) off * C, k_ref[r], nullptr));
        cruns[r] = {dx + (size_t) off * C, hist[r], a_ptr, y_got + (size_t) off * C, k_got[r], lens_sets[tc][r]};
        off += lens_sets[tc][r];
      }
      CHECK(ink2_conv_keep_runs(cruns, S, C, TAPS, dw, 1.0f, 0.4472136f, nullptr));
      CHECK(std::memcmp(dev_down(y_ref, (size_t) total * C).data(), dev_down(y_got, (size_t) total * C).data(),
                        (size_t) total * C * 4) == 0);
      for (uint32_t r = 0; r < S; r++)
        CHECK(std::memcmp(dev_down(k_ref[r], (size_t) lens_sets[tc][r] * C).data(),
                          dev_down(k_got[r], (size_t) lens_sets[tc][r] * C).data(),
                          (size_t) lens_sets[tc][r] * C * 4) == 0);

      // ink2_moe_conv_runs
      std::vector<float> ed((size_t) total * K * C), ma((size_t) total * K);
      std::vector<int32_t> mrow((size_t) total * K);
      for (auto& v : ed) v = urnd(0.5f);
      for (auto& v : ma) v = urnd(1.0f);
      for (size_t i = 0; i < mrow.size(); i++) mrow[i] = (int32_t) ((i * 7 + 3) % (total * K));
      float *ded = dev_up(ed), *dma = dev_up(ma);
      int32_t* dmrow = dev_up(mrow);
      (void) hipMemset(y_ref, 0, (size_t) total * C * 4);
      (void) hipMemset(y_got, 0, (size_t) total * C * 4);
      Ink2MoeConvRun mruns[S];
      off = 0;
      for (uint32_t r = 0; r < S; r++) {
        const float* a_ptr = (r % 2 == 1) ? dadd + (size_t) off * C : nullptr;
        CHECK(ink2_moe_conv(ded, dma + (size_t) off * K, dmrow + (size_t) off * K, K, lens_sets[tc][r], C, TAPS, dw,
                            hist[r], 1.0f, 0.4472136f, a_ptr, y_ref + (size_t) off * C, k_ref[r], nullptr));
        mruns[r] = {dma + (size_t) off * K, dmrow + (size_t) off * K, hist[r], a_ptr, y_got + (size_t) off * C,
                    k_got[r], lens_sets[tc][r]};
        off += lens_sets[tc][r];
      }
      CHECK(ink2_moe_conv_runs(ded, K, mruns, S, C, TAPS, dw, 1.0f, 0.4472136f, nullptr));
      CHECK(std::memcmp(dev_down(y_ref, (size_t) total * C).data(), dev_down(y_got, (size_t) total * C).data(),
                        (size_t) total * C * 4) == 0);
      for (uint32_t r = 0; r < S; r++) {
        CHECK(std::memcmp(dev_down(k_ref[r], (size_t) lens_sets[tc][r] * C).data(),
                          dev_down(k_got[r], (size_t) lens_sets[tc][r] * C).data(),
                          (size_t) lens_sets[tc][r] * C * 4) == 0);
        if (hist[r]) (void) hipFree(hist[r]);
        (void) hipFree(k_ref[r]), (void) hipFree(k_got[r]);
      }
      (void) hipFree(dx), (void) hipFree(dadd), (void) hipFree(y_ref), (void) hipFree(y_got);
      (void) hipFree(ded), (void) hipFree(dma), (void) hipFree(dmrow);
    }
    (void) hipFree(dw);
  }

  // 2) ink2_attn_prep_runs (sliding f16, full Q8/Q5, full Q8/Q8)
  {
    const uint32_t CH = KV * D;
    std::vector<float> qw((size_t) H * D), rw((size_t) H * R), kw((size_t) CH * TAPS), vw((size_t) CH * TAPS);
    for (auto& v : qw) v = 0.5f + std::fabs(urnd(0.5f));
    for (auto& v : rw) v = 0.5f + std::fabs(urnd(0.5f));
    for (auto& v : kw) v = urnd(0.3f);
    for (auto& v : vw) v = urnd(0.3f);
    float *dqw = dev_up(qw), *drw = dev_up(rw), *dkw = dev_up(kw), *dvw = dev_up(vw);
    for (int mode = 0; mode < 3; mode++) {
      const bool full = mode > 0, v8 = mode == 2;
      const uint32_t krec = full ? INK2_KV8_RECORD : D * 2;
      const uint32_t vrec = full ? (v8 ? INK2_KV8_RECORD : INK2_KV5_RECORD) : D * 2;
      for (int tc = 0; tc < 2; tc++) {
        uint32_t total = 0;
        for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
        std::vector<float> q((size_t) total * H * D), rel((size_t) total * H * R), kx((size_t) total * CH),
            vx((size_t) total * CH), kdyn((size_t) total * KV * TAPS), vdyn((size_t) total * KV * TAPS);
        for (auto& v : q) v = urnd(1.0f);
        for (auto& v : rel) v = urnd(1.0f);
        for (auto& v : kx) v = urnd(1.0f);
        for (auto& v : vx) v = urnd(1.0f);
        for (auto& v : kdyn) v = urnd(0.2f);
        for (auto& v : vdyn) v = urnd(0.2f);
        float *q_ref = dev_up(q), *q_got = dev_up(q), *r_ref = dev_up(rel), *r_got = dev_up(rel);
        float *dkx = dev_up(kx), *dvx = dev_up(vx), *dkd = full ? dev_up(kdyn) : nullptr,
              *dvd = full ? dev_up(vdyn) : nullptr;
        float *ky_ref = dev_zero<float>((size_t) total * CH), *ky_got = dev_zero<float>((size_t) total * CH);
        float *vy_ref = dev_zero<float>((size_t) total * CH), *vy_got = dev_zero<float>((size_t) total * CH);
        float *khist[S], *vhist[S], *kk_ref[S], *kk_got[S], *vk_ref[S], *vk_got[S];
        uint8_t *ks_ref[S], *ks_got[S], *vs_ref[S], *vs_got[S];
        Ink2PrepShared sh = {H, KV, D, R, TAPS, dqw, drw, dkw, dvw, 5.0f, 5.0f, 5.0f, 1e-6f, 1.0f,
                             full ? 0.33333334f : 0.4472136f, full ? 0.1f : 0.0f, 128.0f, full, v8, 0};
        Ink2PrepRun pruns[S];
        uint32_t off = 0;
        for (uint32_t r = 0; r < S; r++) {
          const uint32_t nr = lens_sets[tc][r];
          std::vector<float> hh((size_t) (TAPS - 1) * CH);
          for (auto& v : hh) v = urnd(0.5f);
          khist[r] = (r == 0) ? nullptr : dev_up(hh);
          for (auto& v : hh) v = urnd(0.5f);
          vhist[r] = (r == 0) ? nullptr : dev_up(hh);
          kk_ref[r] = dev_zero<float>((size_t) nr * CH); kk_got[r] = dev_zero<float>((size_t) nr * CH);
          vk_ref[r] = dev_zero<float>((size_t) nr * CH); vk_got[r] = dev_zero<float>((size_t) nr * CH);
          ks_ref[r] = dev_zero<uint8_t>((size_t) nr * KV * krec); ks_got[r] = dev_zero<uint8_t>((size_t) nr * KV * krec);
          vs_ref[r] = dev_zero<uint8_t>((size_t) nr * KV * vrec); vs_got[r] = dev_zero<uint8_t>((size_t) nr * KV * vrec);
          const uint64_t da = (uint64_t) off * KV * TAPS;
          Ink2Prep p = {nr, H, KV, D, R, TAPS, q_ref + (size_t) off * H * D, r_ref + (size_t) off * H * R, dqw, drw,
                        sh.q_clip, sh.rel_clip, sh.k_clip, sh.eps, sh.conv_res, sh.conv_scale,
                        {pos0[r], sh.alpha, sh.floor}, full, v8,
                        {dkx + (size_t) off * CH, dkw, dkd ? dkd + da : nullptr, khist[r], ky_ref + (size_t) off * CH,
                         kk_ref[r], ks_ref[r]},
                        {dvx + (size_t) off * CH, dvw, dvd ? dvd + da : nullptr, vhist[r], vy_ref + (size_t) off * CH,
                         vk_ref[r], vs_ref[r]}, nullptr, 0};
          CHECK(ink2_attn_prep(&p, nullptr));
          pruns[r] = {nr, pos0[r], q_got + (size_t) off * H * D, r_got + (size_t) off * H * R,
                      dkx + (size_t) off * CH, dkd ? dkd + da : nullptr, khist[r],
                      dvx + (size_t) off * CH, dvd ? dvd + da : nullptr, vhist[r],
                      ky_got + (size_t) off * CH, kk_got[r], vy_got + (size_t) off * CH, vk_got[r],
                      ks_got[r], vs_got[r], nullptr};
          off += nr;
        }
        CHECK(ink2_attn_prep_runs(&sh, pruns, S, nullptr));
        CHECK(std::memcmp(dev_down(q_ref, (size_t) total * H * D).data(), dev_down(q_got, (size_t) total * H * D).data(),
                          (size_t) total * H * D * 4) == 0);
        CHECK(std::memcmp(dev_down(r_ref, (size_t) total * H * R).data(), dev_down(r_got, (size_t) total * H * R).data(),
                          (size_t) total * H * R * 4) == 0);
        CHECK(std::memcmp(dev_down(ky_ref, (size_t) total * CH).data(), dev_down(ky_got, (size_t) total * CH).data(),
                          (size_t) total * CH * 4) == 0);
        CHECK(std::memcmp(dev_down(vy_ref, (size_t) total * CH).data(), dev_down(vy_got, (size_t) total * CH).data(),
                          (size_t) total * CH * 4) == 0);
        for (uint32_t r = 0; r < S; r++) {
          const uint32_t nr = lens_sets[tc][r];
          CHECK(std::memcmp(dev_down(kk_ref[r], (size_t) nr * CH).data(), dev_down(kk_got[r], (size_t) nr * CH).data(),
                            (size_t) nr * CH * 4) == 0);
          CHECK(std::memcmp(dev_down(vk_ref[r], (size_t) nr * CH).data(), dev_down(vk_got[r], (size_t) nr * CH).data(),
                            (size_t) nr * CH * 4) == 0);
          CHECK(std::memcmp(dev_down(ks_ref[r], (size_t) nr * KV * krec).data(),
                            dev_down(ks_got[r], (size_t) nr * KV * krec).data(), (size_t) nr * KV * krec) == 0);
          CHECK(std::memcmp(dev_down(vs_ref[r], (size_t) nr * KV * vrec).data(),
                            dev_down(vs_got[r], (size_t) nr * KV * vrec).data(), (size_t) nr * KV * vrec) == 0);
          if (khist[r]) (void) hipFree(khist[r]);
          if (vhist[r]) (void) hipFree(vhist[r]);
          (void) hipFree(kk_ref[r]), (void) hipFree(kk_got[r]), (void) hipFree(vk_ref[r]), (void) hipFree(vk_got[r]);
          (void) hipFree(ks_ref[r]), (void) hipFree(ks_got[r]), (void) hipFree(vs_ref[r]), (void) hipFree(vs_got[r]);
        }
        (void) hipFree(q_ref), (void) hipFree(q_got), (void) hipFree(r_ref), (void) hipFree(r_got);
        (void) hipFree(dkx), (void) hipFree(dvx), (void) hipFree(ky_ref), (void) hipFree(ky_got), (void) hipFree(vy_ref),
            (void) hipFree(vy_got);
        if (dkd) (void) hipFree(dkd);
        if (dvd) (void) hipFree(dvd);
      }
    }
    (void) hipFree(dqw), (void) hipFree(drw), (void) hipFree(dkw), (void) hipFree(dvw);
  }
  CHECK(!ink2_conv_keep_runs(nullptr, 1, C, TAPS, nullptr, 1.0f, 1.0f, nullptr));
  CHECK(!ink2_moe_conv_runs(nullptr, K, nullptr, 1, C, TAPS, nullptr, 1.0f, 1.0f, nullptr));
  CHECK(!ink2_attn_prep_runs(nullptr, nullptr, 1, nullptr));
  std::printf("  ink2 ops_*_runs (conv_keep, moe_conv, attn_prep F16/KV8/KV5): 8 seqs bit-exact\n");
}

static void test_attn_core_many_ink2() {
  constexpr uint32_t S = 8, D = ATTN_HEAD, R = ATTN_REL, EXT = 1024;
  std::vector<float> rel_proj((size_t) R * EXT);
  for (auto& v : rel_proj) v = urnd(0.2f);
  float* drel_proj = dev_up(rel_proj);

  struct Cfg { uint32_t H, KV, win; AttnRows kr, vr; };
  const Cfg cfgs[] = {
      {24, 8, 1024, ATTN_ROWS_F16, ATTN_ROWS_F16},  // Mini sliding (G=3)
      {24, 8, 0, ATTN_ROWS_KV8, ATTN_ROWS_KV8},     // Mini full Q8/Q8 (G=3)
      {24, 4, 1024, ATTN_ROWS_F16, ATTN_ROWS_F16},  // Small sliding (G=6)
      {24, 4, 0, ATTN_ROWS_KV8, ATTN_ROWS_KV5},     // Small full Q8/Q5 (G=6)
  };
  const uint32_t lens_sets[2][S] = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 3, 2, 4, 1, 2, 3, 1}};
  const uint32_t pos0[S] = {7, 31, 255, 512, 777, 1023, 1280, 1800};

  for (const Cfg& cfg : cfgs) {
    const uint32_t H = cfg.H, KV = cfg.KV, max_k = 2048;
    AttnCoreDesc d{};
    d.heads = H; d.kv_heads = KV; d.dk = D; d.dv = D;
    d.k_rows = cfg.kr; d.v_rows = cfg.vr;
    d.window = cfg.win; d.scaling = 1.0f / std::sqrt((float) D);
    d.term = ATTN_TERM_REL; d.d_rel = R; d.extent = EXT;
    d.sink = ATTN_SINK_TOKEN; d.gate = ATTN_GATE_VALUE;
    d.block = ATTN_BLOCK_TOKENS; d.unit = ATTN_UNIT;
    d.max_tokens = 32; d.max_keys = max_k;
    const uint64_t sc_b = attn_core_scratch(&d);
    void* scratch = dev_zero<uint8_t>(sc_b);
    char err[OSMOS_ERR] = "";
    AttnCore* c = attn_core_create(&d, scratch, sc_b, err);
    CHECK(c != nullptr);

    const uint32_t krec = cfg.kr == ATTN_ROWS_F16 ? D * 2 : INK2_KV8_RECORD;
    const uint32_t vrec = cfg.vr == ATTN_ROWS_F16 ? D * 2 : cfg.vr == ATTN_ROWS_KV8 ? INK2_KV8_RECORD : INK2_KV5_RECORD;
    uint8_t *kc[S], *vc[S];
    for (uint32_t r = 0; r < S; r++) {
      const uint32_t rows = pos0[r] + 16;
      std::vector<float> kf((size_t) rows * KV * D), vf((size_t) rows * KV * D);
      for (auto& v : kf) v = urnd(0.5f);
      for (auto& v : vf) v = urnd(0.5f);
      float *dkf = dev_up(kf), *dvf = dev_up(vf);
      kc[r] = dev_zero<uint8_t>((size_t) rows * KV * krec);
      vc[r] = dev_zero<uint8_t>((size_t) rows * KV * vrec);
      if (cfg.kr == ATTN_ROWS_F16) {
        CHECK(ink2_to_f16(dkf, (uint64_t) rows * KV * D, (uint16_t*) kc[r], nullptr));
        CHECK(ink2_to_f16(dvf, (uint64_t) rows * KV * D, (uint16_t*) vc[r], nullptr));
      } else {
        CHECK(ink2_to_kv8(dkf, (uint64_t) rows * KV, kc[r], nullptr));
        if (cfg.vr == ATTN_ROWS_KV8) CHECK(ink2_to_kv8(dvf, (uint64_t) rows * KV, vc[r], nullptr));
        else CHECK(ink2_to_kv5(dvf, (uint64_t) rows * KV, vc[r], nullptr));
      }
      (void) hipFree(dkf), (void) hipFree(dvf);
    }

    for (int tc = 0; tc < 2; tc++) {
      uint32_t total = 0;
      for (uint32_t r = 0; r < S; r++) total += lens_sets[tc][r];
      std::vector<float> q((size_t) total * H * D), rel((size_t) total * H * R), sink((size_t) total * H),
          gate((size_t) total * H * D);
      for (auto& v : q) v = urnd(0.4f);
      for (auto& v : rel) v = urnd(0.3f);
      for (auto& v : sink) v = urnd(1.0f);
      for (auto& v : gate) v = urnd(1.0f);
      float *dq = dev_up(q), *drel = dev_up(rel), *dsink = dev_up(sink), *dgate = dev_up(gate);
      float *o_ref = dev_zero<float>((size_t) total * H * D), *o_got = dev_zero<float>((size_t) total * H * D);
      const uint32_t pad_rows = (total + MM_TILE - 1) / MM_TILE * MM_TILE;
      const uint64_t x16_bytes = (uint64_t) pad_rows * H * D * 2;
      uint8_t *x16_ref = dev_zero<uint8_t>(x16_bytes), *x16_got = dev_zero<uint8_t>(x16_bytes);
      int32_t *ovf_ref = dev_zero<int32_t>(1), *ovf_got = dev_zero<int32_t>(1);

      AttnStep steps[S]{};
      uint32_t off = 0;
      for (uint32_t r = 0; r < S; r++) {
        const uint32_t nr = lens_sets[tc][r], p = pos0[r];
        uint32_t nk = p + nr, key0 = 0;
        if (cfg.win) {
          const uint32_t want = p < cfg.win - 1 ? p : cfg.win - 1;
          nk = want + (p - want) % ATTN_TILE + nr;
          key0 = p + nr - nk;
        }
        steps[r].q = dq + (size_t) off * H * D;
        steps[r].n_tok = nr;
        steps[r].pos0 = p;
        steps[r].keys.k = kc[r] + (size_t) key0 * KV * krec;
        steps[r].keys.v = vc[r] + (size_t) key0 * KV * vrec;
        steps[r].keys.key0 = key0;
        steps[r].keys.n_keys = nk;
        steps[r].rel = drel + (size_t) off * H * R;
        steps[r].rel_proj = drel_proj;
        steps[r].sink = dsink + (size_t) off * H;
        steps[r].gate = dgate + (size_t) off * H * D;
        steps[r].out = o_ref + (size_t) off * H * D;
        CHECK(attn_core_run(c, &steps[r], nullptr));
        steps[r].out = o_got + (size_t) off * H * D;
        steps[r].x16 = x16_got;
        steps[r].overflow = ovf_got;
        steps[r].x16_row0 = off;
        off += nr;
      }
      CHECK(mm_x16(o_ref, H * D, total, H * D, x16_ref, ovf_ref, nullptr));
      CHECK(attn_core_run_many(c, steps, S, nullptr));
      CHECK(std::memcmp(dev_down(o_ref, (size_t) total * H * D).data(), dev_down(o_got, (size_t) total * H * D).data(),
                        (size_t) total * H * D * 4) == 0);
      CHECK(std::memcmp(dev_down(x16_ref, x16_bytes).data(), dev_down(x16_got, x16_bytes).data(), x16_bytes) == 0);
      CHECK(dev_down(ovf_ref, 1)[0] == dev_down(ovf_got, 1)[0]);

      // Also test without x16
      (void) hipMemset(o_got, 0, (size_t) total * H * D * 4);
      for (uint32_t r = 0; r < S; r++) steps[r].x16 = nullptr, steps[r].overflow = nullptr, steps[r].x16_row0 = 0;
      CHECK(attn_core_run_many(c, steps, S, nullptr));
      CHECK(std::memcmp(dev_down(o_ref, (size_t) total * H * D).data(), dev_down(o_got, (size_t) total * H * D).data(),
                        (size_t) total * H * D * 4) == 0);

      (void) hipFree(dq), (void) hipFree(drel), (void) hipFree(dsink), (void) hipFree(dgate);
      (void) hipFree(o_ref), (void) hipFree(o_got), (void) hipFree(x16_ref), (void) hipFree(x16_got);
      (void) hipFree(ovf_ref), (void) hipFree(ovf_got);
    }
    for (uint32_t r = 0; r < S; r++) (void) hipFree(kc[r]), (void) hipFree(vc[r]);
    attn_core_destroy(c);
    (void) hipFree(scratch);
  }
  (void) hipFree(drel_proj);
  std::printf("  attn_core_run_many (Ink2 Mini+Small F16/KV8/KV5 + x16 side output): 8 seqs bit-exact\n");
}

static void test_mv_wide_multi() {
  constexpr uint32_t COLS = 512, R0 = 192, R1 = 128, ROWS = R0 + R1;
  const uint32_t types[] = {QTYPE_F32, QTYPE_BF16, QTYPE_Q8_0, QTYPE_Q3_K};
  const uint32_t nts[] = {9, 10, 12, 14, 16, 20, 24, 32, 48, 64};
  for (uint32_t ty : types) {
    auto hw = make_weights(ty, ROWS, COLS);
    uint8_t* dw = dev_up(hw);
    std::vector<float> hx(64ull * COLS);
    for (auto& v : hx) v = urnd(1.0f);
    float* dx = dev_up(hx);
    std::vector<float> yref_all(64ull * ROWS);
    float* dy1 = dev_zero<float>(ROWS);
    for (uint32_t t = 0; t < 64; t++) {
      CHECK(mv_run(ty, dw, ROWS, COLS, dx + (size_t) t * COLS, 1, dy1, nullptr));
      auto row = dev_down(dy1, ROWS);
      std::memcpy(yref_all.data() + (size_t) t * ROWS, row.data(), ROWS * 4);
    }
    (void) hipFree(dy1);
    float *dy = dev_zero<float>(64ull * ROWS), *dj0 = dev_zero<float>(64ull * R0), *dj1 = dev_zero<float>(64ull * R1);
    for (uint32_t nt : nts) {
      CHECK(mv_strided(ty, dw, ROWS, COLS, dx, COLS, nt, dy, ROWS, nullptr));
      auto got = dev_down(dy, (size_t) nt * ROWS);
      CHECK(std::memcmp(yref_all.data(), got.data(), (size_t) nt * ROWS * 4) == 0);
      MvOut outs[2] = {{dj0, R0, R0}, {dj1, R1, R1}};
      CHECK(mv_joint(ty, dw, COLS, dx, COLS, nt, outs, 2, nullptr));
      auto g0 = dev_down(dj0, (size_t) nt * R0), g1 = dev_down(dj1, (size_t) nt * R1);
      for (uint32_t t = 0; t < nt; t++) {
        CHECK(std::memcmp(yref_all.data() + (size_t) t * ROWS, g0.data() + (size_t) t * R0, R0 * 4) == 0);
        CHECK(std::memcmp(yref_all.data() + (size_t) t * ROWS + R0, g1.data() + (size_t) t * R1, R1 * 4) == 0);
      }
    }
    (void) hipFree(dw), (void) hipFree(dx), (void) hipFree(dy), (void) hipFree(dj0), (void) hipFree(dj1);
  }
  std::printf("  mv_strided & mv_joint wide tiles (F32/BF16/Q8_0/Q3_K, n=9..64): bit-exact\n");
}

static void test_drafter_runs() {
  constexpr uint32_t S = 8;

  // 1) ops_rms_ptrs & ops_add_strided
  {
    constexpr uint32_t D = 512, YS = 1024;
    std::vector<float> w(D);
    for (auto& v : w) v = 0.5f + std::fabs(urnd(0.5f));
    float* dw = dev_up(w);
    float* xs[S];
    float *y_ref = dev_zero<float>((size_t) S * YS), *y_got = dev_zero<float>((size_t) S * YS);
    for (uint32_t i = 0; i < S; i++) {
      std::vector<float> x(D);
      for (auto& v : x) v = urnd(1.0f);
      xs[i] = dev_up(x);
      CHECK(ops_rms(xs[i], D, D, dw, 1e-6f, 1, y_ref + (size_t) i * YS, YS, nullptr));
    }
    CHECK(ops_rms_ptrs(xs, S, D, dw, 1e-6f, y_got, YS, nullptr));
    CHECK(std::memcmp(dev_down(y_ref, (size_t) S * YS).data(), dev_down(y_got, (size_t) S * YS).data(),
                      (size_t) S * YS * 4) == 0);
    CHECK(!ops_rms_ptrs(nullptr, 1, D, dw, 1e-6f, y_got, YS, nullptr));

    constexpr uint32_t DS = 6 * D, SS = 2 * D;
    std::vector<float> dst0((size_t) S * DS), src0((size_t) S * SS);
    for (auto& v : dst0) v = urnd(1.0f);
    for (auto& v : src0) v = urnd(1.0f);
    float *d_ref = dev_up(dst0), *d_got = dev_up(dst0), *d_src = dev_up(src0);
    for (uint32_t i = 0; i < S; i++)
      CHECK(ops_add(d_ref + (size_t) i * DS, d_src + (size_t) i * SS, D, nullptr));
    CHECK(ops_add_strided(d_got, DS, d_src, SS, D, S, nullptr));
    CHECK(std::memcmp(dev_down(d_ref, (size_t) S * DS).data(), dev_down(d_got, (size_t) S * DS).data(),
                      (size_t) S * DS * 4) == 0);
    for (uint32_t i = 0; i < S; i++) (void) hipFree(xs[i]);
    (void) hipFree(dw), (void) hipFree(y_ref), (void) hipFree(y_got), (void) hipFree(d_ref), (void) hipFree(d_got),
        (void) hipFree(d_src);
  }

  // 2) attn_core_run_many for ATTN_BLOCK_DRAFT (Ink2 MTP F16 ring: local window + full)
  {
    constexpr uint32_t H = 16, KV = 4, HD = INK2_MTP_HEAD, B = 8, WIN = 64, SLOTS = 128;
    const uint32_t pos0[S] = {12, 31, 64, 65, 96, 120, 200, 315};
    const uint32_t from0[S] = {0, 5, 0, 10, 20, 40, 100, 220};
    for (uint32_t win : {WIN, 0u}) {
      AttnCoreDesc d{};
      d.heads = H; d.kv_heads = KV; d.dk = HD; d.dv = HD;
      d.k_rows = ATTN_ROWS_F16; d.v_rows = ATTN_ROWS_F16;
      d.window = win; d.scaling = 1.0f / std::sqrt((float) HD);
      d.term = ATTN_TERM_NONE; d.sink = ATTN_SINK_NONE; d.gate = ATTN_GATE_NONE;
      d.block = ATTN_BLOCK_DRAFT; d.slots = SLOTS; d.max_tokens = B; d.max_keys = SLOTS + B;
      const uint64_t sb = S * attn_core_scratch(&d);
      void* scratch = dev_zero<uint8_t>(sb);
      char err[OSMOS_ERR] = "";
      AttnCore* c = attn_core_create(&d, scratch, sb, err);
      CHECK(c != nullptr);

      const uint32_t Q = H * HD, KVW = KV * HD, N = S * B;
      std::vector<float> q((size_t) N * Q), kb((size_t) N * KVW), vb((size_t) N * KVW);
      for (auto& v : q) v = urnd(0.4f);
      for (auto& v : kb) v = urnd(0.4f);
      for (auto& v : vb) v = urnd(0.4f);
      float *dq = dev_up(q), *dkb = dev_up(kb), *dvb = dev_up(vb);
      float *o_ref = dev_zero<float>((size_t) N * Q), *o_got = dev_zero<float>((size_t) N * Q);
      uint16_t *kr[S], *vr[S];
      AttnStep steps[S]{};
      for (uint32_t i = 0; i < S; i++) {
        std::vector<uint16_t> rk((size_t) SLOTS * KVW), rv((size_t) SLOTS * KVW);
        for (size_t j = 0; j < rk.size(); j++) {
          _Float16 hk = (_Float16) urnd(0.4f), hv = (_Float16) urnd(0.4f);
          std::memcpy(&rk[j], &hk, 2);
          std::memcpy(&rv[j], &hv, 2);
        }
        kr[i] = dev_up(rk); vr[i] = dev_up(rv);
        const uint64_t r0 = (uint64_t) i * B;
        steps[i].q = dq + r0 * Q;
        steps[i].n_tok = B;
        steps[i].pos0 = pos0[i];
        steps[i].out = o_ref + r0 * Q;
        steps[i].keys.k = kr[i];
        steps[i].keys.v = vr[i];
        steps[i].keys.key0 = from0[i];
        steps[i].keys.own_k = dkb + r0 * KVW;
        steps[i].keys.own_v = dvb + r0 * KVW;
        CHECK(attn_core_run(c, &steps[i], nullptr));
        steps[i].out = o_got + r0 * Q;
      }
      CHECK(attn_core_run_many(c, steps, S, nullptr));
      CHECK(std::memcmp(dev_down(o_ref, (size_t) N * Q).data(), dev_down(o_got, (size_t) N * Q).data(),
                        (size_t) N * Q * 4) == 0);
      for (uint32_t i = 0; i < S; i++) (void) hipFree(kr[i]), (void) hipFree(vr[i]);
      (void) hipFree(dq), (void) hipFree(dkb), (void) hipFree(dvb), (void) hipFree(o_ref), (void) hipFree(o_got);
      attn_core_destroy(c);
      (void) hipFree(scratch);
    }
  }

  // 3) Ink2 MTP batched helpers (fill_mask, mix_ptrs, pack_hf, markov_in/gru/pick_many)
  {
    constexpr uint32_t B = 8, STEPS = 7, C = 512, K = 5, R = 128, V = 4096;
    std::vector<float> mask(C), alpha(K), nrm((size_t) S * B * C), frnn((size_t) S * C);
    for (auto& v : mask) v = urnd(1.0f);
    for (auto& v : alpha) v = 0.2f;
    for (auto& v : nrm) v = urnd(1.0f);
    for (auto& v : frnn) v = urnd(1.0f);
    float *dmask = dev_up(mask), *dalpha = dev_up(alpha), *dnrm = dev_up(nrm), *dfrnn = dev_up(frnn);

    // fill_mask
    std::vector<float> x0((size_t) S * B * C);
    for (auto& v : x0) v = urnd(1.0f);
    float *x_ref = dev_up(x0), *x_got = dev_up(x0);
    for (uint32_t i = 0; i < S; i++)
      for (uint32_t r = 1; r < B; r++)
        CHECK(hipMemcpyAsync(x_ref + ((size_t) i * B + r) * C, dmask, C * 4, hipMemcpyDeviceToDevice, nullptr) ==
              hipSuccess);
    CHECK(ink2_mtp_fill_mask(x_got, dmask, S, B, C, nullptr));
    CHECK(std::memcmp(dev_down(x_ref, x0.size()).data(), dev_down(x_got, x0.size()).data(), x0.size() * 4) == 0);

    // mix_ptrs
    float *taps[S], *m_ref = dev_zero<float>((size_t) S * C), *m_got = dev_zero<float>((size_t) S * C);
    for (uint32_t i = 0; i < S; i++) {
      std::vector<float> tv((size_t) K * C);
      for (auto& v : tv) v = urnd(1.0f);
      taps[i] = dev_up(tv);
      CHECK(ink2_mtp_mix(taps[i], K, dalpha, 1, C, m_ref + (size_t) i * C, nullptr));
    }
    CHECK(ink2_mtp_mix_ptrs(taps, S, K, dalpha, C, m_got, nullptr));
    CHECK(std::memcmp(dev_down(m_ref, (size_t) S * C).data(), dev_down(m_got, (size_t) S * C).data(),
                      (size_t) S * C * 4) == 0);

    // pack_hf (+ head_in compact)
    float *hf_ref = dev_zero<float>((size_t) S * STEPS * 2 * C), *hf_got = dev_zero<float>((size_t) S * STEPS * 2 * C);
    float *hi_ref = dev_zero<float>((size_t) S * STEPS * C), *hi_got = dev_zero<float>((size_t) S * STEPS * C);
    for (uint32_t i = 0; i < S; i++)
      for (uint32_t r = 0; r < STEPS; r++) {
        CHECK(hipMemcpyAsync(hf_ref + ((size_t) i * STEPS + r) * 2 * C, dnrm + ((size_t) i * B + r + 1) * C, C * 4,
                             hipMemcpyDeviceToDevice, nullptr) == hipSuccess);
        CHECK(hipMemcpyAsync(hf_ref + ((size_t) i * STEPS + r) * 2 * C + C, dfrnn + (size_t) i * C, C * 4,
                             hipMemcpyDeviceToDevice, nullptr) == hipSuccess);
        CHECK(hipMemcpyAsync(hi_ref + ((size_t) i * STEPS + r) * C, dnrm + ((size_t) i * B + r + 1) * C, C * 4,
                             hipMemcpyDeviceToDevice, nullptr) == hipSuccess);
      }
    CHECK(ink2_mtp_pack_hf(dnrm, dfrnn, S, B, STEPS, C, hf_got, hi_got, nullptr));
    CHECK(std::memcmp(dev_down(hf_ref, (size_t) S * STEPS * 2 * C).data(),
                      dev_down(hf_got, (size_t) S * STEPS * 2 * C).data(), (size_t) S * STEPS * 2 * C * 4) == 0);
    CHECK(std::memcmp(dev_down(hi_ref, (size_t) S * STEPS * C).data(),
                      dev_down(hi_got, (size_t) S * STEPS * C).data(), (size_t) S * STEPS * C * 4) == 0);

    // markov_in_many, markov_gru_many, markov_pick_many
    std::vector<float> st0((size_t) S * R), p0((size_t) S * 3 * R), inv0((size_t) S * STEPS * 3 * R), bias0(3 * R);
    std::vector<uint16_t> w1((size_t) V * R);
    std::vector<int32_t> prev0((size_t) S * B);
    for (auto& v : st0) v = urnd(1.0f);
    for (auto& v : p0) v = urnd(0.5f);
    for (auto& v : inv0) v = urnd(0.5f);
    for (auto& v : bias0) v = urnd(0.2f);
    for (auto& v : w1) { float f = urnd(1.0f); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)(u >> 16); }
    for (uint32_t i = 0; i < S * B; i++) prev0[i] = (int32_t) ((i * 137 + 19) % V);
    float *dst_r = dev_up(st0), *dst_g = dev_up(st0), *dp = dev_up(p0), *dinv = dev_up(inv0), *dbias = dev_up(bias0);
    uint16_t* dw1 = dev_up(w1);
    int32_t* dprev = dev_up(prev0);
    float *vec_r = dev_zero<float>((size_t) S * 2 * R), *vec_g = dev_zero<float>((size_t) S * 2 * R);
    float *lat_r = dev_zero<float>((size_t) S * R), *lat_g = dev_zero<float>((size_t) S * R);
    for (uint32_t i = 0; i < S; i++)
      CHECK(ink2_mtp_markov_in(dst_r + (size_t) i * R, dw1, dprev + i * B + 2, R, vec_r + (size_t) i * 2 * R, nullptr));
    CHECK(ink2_mtp_markov_in_many(dst_g, dw1, dprev + 2, B, S, R, vec_g, nullptr));
    CHECK(std::memcmp(dev_down(vec_r, (size_t) S * 2 * R).data(), dev_down(vec_g, (size_t) S * 2 * R).data(),
                      (size_t) S * 2 * R * 4) == 0);
    for (uint32_t i = 0; i < S; i++)
      CHECK(ink2_mtp_markov_gru(dp + (size_t) i * 3 * R, dinv + ((size_t) i * STEPS + 3) * 3 * R, dbias, R,
                                dst_r + (size_t) i * R, lat_r + (size_t) i * R, nullptr));
    CHECK(ink2_mtp_markov_gru_many(dp, dinv + 3 * 3 * R, STEPS * 3 * R, dbias, S, R, dst_g, lat_g, nullptr));
    CHECK(std::memcmp(dev_down(dst_r, (size_t) S * R).data(), dev_down(dst_g, (size_t) S * R).data(),
                      (size_t) S * R * 4) == 0);
    CHECK(std::memcmp(dev_down(lat_r, (size_t) S * R).data(), dev_down(lat_g, (size_t) S * R).data(),
                      (size_t) S * R * 4) == 0);

    std::vector<float> base((size_t) S * STEPS * V), corr((size_t) S * V), fold_b(V);
    for (auto& v : base) v = urnd(4.0f);
    for (auto& v : corr) v = urnd(1.0f);
    for (auto& v : fold_b) v = urnd(0.5f);
    float *dbase = dev_up(base), *dcorr = dev_up(corr), *dfb = dev_up(fold_b);
    float* dlg = dev_zero<float>((size_t) S * ink2_mtp_pick_scratch() / 4);
    int32_t *id_r = dev_zero<int32_t>((size_t) S * B), *id_g = dev_zero<int32_t>((size_t) S * B);
    float *pr_r = dev_zero<float>((size_t) S * B), *pr_g = dev_zero<float>((size_t) S * B);
    for (uint32_t i = 0; i < S; i++)
      CHECK(ink2_mtp_markov_pick(dbase + ((size_t) i * STEPS + 2) * V, dcorr + (size_t) i * V, dfb, 30.0f, V, dlg,
                                 id_r + i * B + 2, pr_r + i * B + 2, nullptr));
    CHECK(ink2_mtp_markov_pick_many(dbase + 2 * V, STEPS * V, dcorr, V, dfb, 30.0f, V, S, dlg, id_g + 2, B, pr_g + 2, B,
                                    nullptr));
    CHECK(std::memcmp(dev_down(id_r, (size_t) S * B).data(), dev_down(id_g, (size_t) S * B).data(),
                      (size_t) S * B * 4) == 0);
    CHECK(std::memcmp(dev_down(pr_r, (size_t) S * B).data(), dev_down(pr_g, (size_t) S * B).data(),
                      (size_t) S * B * 4) == 0);

    for (uint32_t i = 0; i < S; i++) (void) hipFree(taps[i]);
    (void) hipFree(dmask), (void) hipFree(dalpha), (void) hipFree(dnrm), (void) hipFree(dfrnn);
    (void) hipFree(x_ref), (void) hipFree(x_got), (void) hipFree(m_ref), (void) hipFree(m_got);
    (void) hipFree(hf_ref), (void) hipFree(hf_got), (void) hipFree(hi_ref), (void) hipFree(hi_got);
    (void) hipFree(dst_r), (void) hipFree(dst_g), (void) hipFree(dp), (void) hipFree(dinv), (void) hipFree(dbias);
    (void) hipFree(dw1), (void) hipFree(dprev), (void) hipFree(vec_r), (void) hipFree(vec_g);
    (void) hipFree(lat_r), (void) hipFree(lat_g), (void) hipFree(dbase), (void) hipFree(dcorr), (void) hipFree(dfb);
    (void) hipFree(dlg), (void) hipFree(id_r), (void) hipFree(id_g), (void) hipFree(pr_r), (void) hipFree(pr_g);
  }

  // 4) Hy4 DFly2 batched helpers (hy4_dfly_sel_runs, hy4_dfly_pick_many)
  {
    constexpr uint32_t POOL = 8, TOP = 32, R = 6, CAP = TOP + 4, V = 4096;
    const int32_t anchors[S] = {10, 31, 63, 64, 127, 255, 511, 1024};
    int32_t *sn[S], *sn_n[S];
    int32_t *sel_r = dev_zero<int32_t>((size_t) S * R * CAP), *sel_g = dev_zero<int32_t>((size_t) S * R * CAP);
    int32_t *ns_r = dev_zero<int32_t>((size_t) S * R), *ns_g = dev_zero<int32_t>((size_t) S * R);
    Hy4DflySelRun sruns[S];
    for (uint32_t i = 0; i < S; i++) {
      const int32_t own = (anchors[i] - 1) / (int32_t) POOL;
      const int32_t k = own + 1 < (int32_t) TOP ? own + 1 : (int32_t) TOP;
      std::vector<int32_t> sv(TOP, 0), nv(1, k);
      for (int32_t j = 0; j < k; j++) sv[j] = j == k - 1 ? own : j;
      sn[i] = dev_up(sv); sn_n[i] = dev_up(nv);
      CHECK(hy4_dfly_sel(sn[i], sn_n[i], anchors[i], POOL, TOP, R, CAP, sel_r + (size_t) i * R * CAP, ns_r + i * R,
                         nullptr));
      sruns[i] = {sn[i], sn_n[i], anchors[i], sel_g + (size_t) i * R * CAP, ns_g + i * R};
    }
    CHECK(hy4_dfly_sel_runs(sruns, S, POOL, TOP, R, CAP, nullptr));
    CHECK(std::memcmp(dev_down(sel_r, (size_t) S * R * CAP).data(), dev_down(sel_g, (size_t) S * R * CAP).data(),
                      (size_t) S * R * CAP * 4) == 0);
    CHECK(std::memcmp(dev_down(ns_r, (size_t) S * R).data(), dev_down(ns_g, (size_t) S * R).data(),
                      (size_t) S * R * 4) == 0);

    std::vector<float> lg((size_t) S * V);
    for (auto& v : lg) v = urnd(5.0f);
    float* dlg = dev_up(lg);
    int32_t *id_r = dev_zero<int32_t>(S), *id_g = dev_zero<int32_t>(S);
    float *pr_r = dev_zero<float>(S), *pr_g = dev_zero<float>(S);
    for (uint32_t i = 0; i < S; i++)
      CHECK(hy4_dfly_pick(dlg + (size_t) i * V, V, id_r + i, pr_r + i, nullptr));
    CHECK(hy4_dfly_pick_many(dlg, V, S, id_g, pr_g, nullptr));
    CHECK(std::memcmp(dev_down(id_r, S).data(), dev_down(id_g, S).data(), S * 4) == 0);
    CHECK(std::memcmp(dev_down(pr_r, S).data(), dev_down(pr_g, S).data(), S * 4) == 0);

    for (uint32_t i = 0; i < S; i++) (void) hipFree(sn[i]), (void) hipFree(sn_n[i]);
    (void) hipFree(sel_r), (void) hipFree(sel_g), (void) hipFree(ns_r), (void) hipFree(ns_g);
    (void) hipFree(dlg), (void) hipFree(id_r), (void) hipFree(id_g), (void) hipFree(pr_r), (void) hipFree(pr_g);
  }
  std::printf("  drafter batched ops (ops_rms_ptrs, ops_add_strided, attn_mtp_many, ink2_mtp_*_many, hy4_dfly_*): 8 seqs bit-exact\n");
}

// the matvec's tails: a width not a whole number of steps (Q8_0's prefetched wide tile, its last chunks absent) and
// matrices of 1..4 rows past 8 tokens (Q8_0/BF16's narrow kernel) - every token of an n-token call the bits of n = 1
static void test_mv_tails() {
  const uint32_t types[] = {QTYPE_Q8_0, QTYPE_BF16};
  const uint32_t widths[] = {320, 352, 512};
  const uint32_t row_counts[] = {1, 2, 3, 4, 16, 192};
  const uint32_t nts[] = {9, 12, 13, 16, 17, 33, 64};
  constexpr uint32_t kMaxNt = 64;
  for (uint32_t ty : types)
    for (uint32_t cols : widths)
      for (uint32_t rows : row_counts) {
        auto hw = make_weights(ty, rows, cols);
        uint8_t* dw = dev_up(hw);
        std::vector<float> hx((size_t) kMaxNt * cols);
        for (auto& v : hx) v = urnd(1.0f);
        float *dx = dev_up(hx), *dy1 = dev_zero<float>(rows), *dy = dev_zero<float>((size_t) kMaxNt * rows);
        std::vector<float> want((size_t) kMaxNt * rows);
        for (uint32_t t = 0; t < kMaxNt; t++) {
          CHECK(mv_strided(ty, dw, rows, cols, dx + (size_t) t * cols, cols, 1, dy1, rows, nullptr));
          const auto row = dev_down(dy1, rows);
          std::memcpy(want.data() + (size_t) t * rows, row.data(), rows * 4);
        }
        for (uint32_t nt : nts) {
          CHECK(hipMemset(dy, 0x5a, (size_t) nt * rows * 4) == hipSuccess);
          CHECK(mv_strided(ty, dw, rows, cols, dx, cols, nt, dy, rows, nullptr));
          const auto got = dev_down(dy, (size_t) nt * rows);
          if (std::memcmp(want.data(), got.data(), got.size() * 4) != 0)
            std::fprintf(stderr, "  %s %u x %u, %u tokens: not the bits of one token\n", qtype_info(ty)->name, rows,
                         cols, nt);
          CHECK(std::memcmp(want.data(), got.data(), got.size() * 4) == 0);
        }
        (void) hipFree(dw), (void) hipFree(dx), (void) hipFree(dy1), (void) hipFree(dy);
      }
  std::printf("  mv_strided tails (Q8_0/BF16, widths 320/352/512, 1..4/16/192 rows, n=9..64): each token n=1's bits\n");
}

int main() {
  std::printf("[test_multi_runs_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_multi_runs_gpu] skipped: no GPU\n"), 77;
  test_mv_joint();
  test_mv_wide_multi();
  test_mv_tails();
  test_lfm3_shortconv_runs();
  test_lfm3_kv_turn_paged();
  test_q4x_qk_and_kv_put_runs();
  test_attn_core_many_lfm3();
  test_lsa_runs();
  test_q4x_ssm_runs();
  test_q4x_ix_runs();
  test_attn_core_many_q4x();
  test_hy4_runs();
  test_hy4_paged_ops();
  test_attn_core_many_hy4();
  test_ds4_ops_runs();
  test_ds4_paged_ops();
  test_attn_core_many_ds4();
  test_ink2_ops_runs();
  test_attn_core_many_ink2();
  test_drafter_runs();
  std::printf("[test_multi_runs_gpu] ok\n");
  return 0;
}
