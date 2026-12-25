#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/m5_fuse.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/model/qtype.h"
}

#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      exit(1);                                                        \
    }                                                                 \
  } while (0)

static uint32_t g_rng = 0x2545F491u;
static uint32_t rnd32() {
  g_rng ^= g_rng << 13, g_rng ^= g_rng >> 17, g_rng ^= g_rng << 5;
  return g_rng;
}
static float frand(float lo = -2.0f, float hi = 2.0f) { return lo + (hi - lo) * ((rnd32() >> 8) / 16777216.0f); }

// a device array filled with a guard pattern, freed with the test
template <class T>
struct Dev {
  T* p = nullptr;
  size_t n;
  explicit Dev(size_t n_) : n(n_) {
    CHECK(hipMalloc((void**) &p, n * sizeof(T)) == hipSuccess);
    guard();
  }
  explicit Dev(const std::vector<T>& v) : n(v.size()) {
    CHECK(hipMalloc((void**) &p, n * sizeof(T)) == hipSuccess);
    CHECK(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  }
  Dev(const Dev&) = delete;
  ~Dev() { (void) hipFree(p); }
  void guard() { CHECK(hipMemset(p, 0xA5, n * sizeof(T)) == hipSuccess); }
  std::vector<uint8_t> bytes() const {
    std::vector<uint8_t> v(n * sizeof(T));
    CHECK(hipMemcpy(v.data(), p, v.size(), hipMemcpyDeviceToHost) == hipSuccess);
    return v;
  }
};
template <class T>
static void same(const Dev<T>& a, const Dev<T>& b, const char* what, uint32_t nt) {
  const auto x = a.bytes(), y = b.bytes();
  for (size_t i = 0; i < x.size(); i++)
    if (x[i] != y[i]) {
      fprintf(stderr, "FAIL %s, %u rows: byte %zu of %zu differs\n", what, nt, i, x.size());
      exit(1);
    }
}

static std::vector<float> floats(size_t n, float lo = -2.0f, float hi = 2.0f) {
  std::vector<float> v(n);
  for (auto& f : v) f = frand(lo, hi);
  return v;
}
static uint16_t bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t) (u >> 16);
}
// `rows` x `cols` random weights as the GGUF stores them; every scale finite
static std::vector<uint8_t> weights(uint32_t type, uint64_t rows, uint32_t cols) {
  const QTypeInfo* q = qtype_info(type);
  CHECK(q && cols % q->values == 0);
  std::vector<uint8_t> w(rows * (cols / q->values) * q->bytes);
  for (auto& b : w) b = (uint8_t) (rnd32() >> 11);
  for (size_t at = 0; at < w.size(); at += q->bytes) {
    if (type == QTYPE_BF16) {
      for (size_t j = 0; j < q->bytes; j += 2) {
        const uint16_t v = bf16(frand(-0.2f, 0.2f));
        memcpy(&w[at + j], &v, 2);
      }
    } else if (type == QTYPE_Q8_0 || type == QTYPE_IQ2_XS) {
      const uint16_t d = (uint16_t) (0x1400u + (rnd32() & 0x3FFu));  // f16 2^-10 .. 2^-9
      memcpy(&w[at], &d, 2);
    } else if (type == QTYPE_IQ1_M) {
      for (size_t j = 48; j < 56; j++) w[at + j] = (uint8_t) (0x10u | (rnd32() & 0x0Fu));  // finite small f16 scale
    } else {
      w[at] = (uint8_t) (118u + (rnd32() & 3u));  // MXFP8 / MXFP4: an E8M0 scale
      if (type == QTYPE_MXFP8)
        for (size_t j = 1; j < q->bytes; j++)
          if ((w[at + j] & 0x7Fu) == 0x7Fu) w[at + j] ^= 1u;  // no E4M3 NaN
    }
  }
  return w;
}

static void test_slabs() {
  const uint32_t D = 1056, D2 = 768, xs = D + 32;  // 33 chunks of 32: a whole group and a rest at every U
  struct Case {
    uint32_t main, n, main_rows[2], a_rows[2], b_rows[2];
  } cases[] = {
      {QTYPE_Q8_0, 3, {4099, 384}, {24, 72}, {512, 768}},
      {QTYPE_MXFP8, 3, {4096, 517}, {128, 1}, {512, 768}},
      {QTYPE_BF16, 3, {4096, 384}, {24, 72}, {512, 768}},
      {QTYPE_Q8_0, 2, {2816, 1536}, {24, 72}, {0, 0}},
      {QTYPE_MXFP8, 2, {3072, 9}, {3072, 5}, {0, 0}},
      {QTYPE_BF16, 2, {3072, 64}, {512, 768}, {0, 0}},
  };
  for (const Case& c : cases) {
    const uint32_t *r[3] = {c.main_rows, c.a_rows, c.b_rows}, col[3] = {D, D, D2};
    const uint32_t ty[3] = {c.main, QTYPE_BF16, QTYPE_BF16};
    Dev<uint8_t> w0(weights(ty[0], r[0][0] + r[0][1], D)), w1(weights(ty[1], r[1][0] + r[1][1], D)),
        w2(weights(ty[2], r[2][0] + r[2][1] + 1, D2));
    const void* w[3] = {w0.p, w1.p, w2.p};
    Dev<float> x(floats(8ull * xs)), x2(floats(8ull * xs));
    for (uint32_t nt = 1; nt <= MV_MAX_TOKENS; nt++) {
      const size_t cap = 8ull * (r[0][0] + r[0][1] + 64);
      Dev<float> a0(cap), a1(cap), a2(cap), a3(cap), a4(cap), a5(cap), b0(cap), b1(cap), b2(cap), b3(cap), b4(cap), b5(cap);
      float *ya[6] = {a0.p, a1.p, a2.p, a3.p, a4.p, a5.p}, *yb[6] = {b0.p, b1.p, b2.p, b3.p, b4.p, b5.p};
      MvOut oa[3][2], ob[3][2];
      MvSlab s[3];
      for (uint32_t i = 0; i < c.n; i++) {
        for (uint32_t j = 0; j < 2; j++) {
          oa[i][j] = {ya[2 * i + j], r[i][j], r[i][j] + 7 * j};
          ob[i][j] = {yb[2 * i + j], r[i][j], r[i][j] + 7 * j};
        }
        s[i] = {ty[i], col[i], w[i], i == 2 ? x2.p : x.p, xs, 2, ob[i]};
        CHECK(mv_joint(ty[i], w[i], col[i], s[i].x, xs, nt, oa[i], 2, nullptr));
      }
      CHECK(mv_slabs_ok(s, c.n, nt) && mv_slabs(s, c.n, nt, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      same(a0, b0, "slabs main 0", nt), same(a1, b1, "slabs main 1", nt), same(a2, b2, "slabs a 0", nt);
      same(a3, b3, "slabs a 1", nt), same(a4, b4, "slabs b 0", nt), same(a5, b5, "slabs b 1", nt);
      CHECK(!mv_slabs_ok(s, c.n, 0) && !mv_slabs_ok(s, c.n, MV_MAX_TOKENS + 1) && !mv_slabs_ok(s, 1, nt));
      MvSlab bad[3] = {s[0], s[1], s[2]};
      bad[1].type = QTYPE_Q4_0;
      CHECK(!mv_slabs_ok(bad, c.n, nt) && !mv_slabs(bad, c.n, nt, nullptr));
      bad[1] = s[1], bad[0].xs = D - 8;
      CHECK(nt == 1 || !mv_slabs(bad, c.n, nt, nullptr));
    }
  }
  printf("  mv_slabs: Q8_0 / MXFP8 / BF16 + BF16 slabs, 1..8 rows: the bits of mv_joint\n");
}
