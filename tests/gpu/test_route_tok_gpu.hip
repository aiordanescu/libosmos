// route_tok (osmos/gpu/route.h): a decode's expert tables built on the GPU, against the host's grouping (experts
// ascending, an expert's tokens ascending, its rows in chunks; the entries then by count, the most first): random picks (each token's k
// distinct) at Hy4-flash's shape (512 experts, 16 picks) and others, every table bit for bit, the padding count 0 to
// n_tok x k; the experts' matrices from a table of their addresses (the membrane's); a pick out of range or twice in
// a token faults; shapes it does not take refused.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

extern "C" {
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
}

#define CHECK(x)                                                           \
  do {                                                                     \
    if (!(x)) {                                                            \
      std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

struct Tables {
  std::vector<int32_t> gidx, sidx, cnt, xrow;
  std::vector<float> wsel;
  std::vector<uintptr_t> wptr;
};

static Tables host(const std::vector<int32_t>& idx, const std::vector<float>& w, uint32_t n, uint32_t k, uint32_t E,
                   uint32_t chunk, const uintptr_t base[3], const uint64_t bytes[3]) {
  const uint32_t nk = n * k;
  Tables t{std::vector<int32_t>(nk), std::vector<int32_t>(nk), std::vector<int32_t>(nk, 0),
           std::vector<int32_t>(nk, 0), std::vector<float>(nk), std::vector<uintptr_t>(3 * nk, 0)};
  uint32_t r = 0, e_n = 0;
  for (uint32_t e = 0; e < E; e++) {
    const uint32_t first = r;
    for (uint32_t tok = 0; tok < n; tok++)
      for (uint32_t s = 0; s < k; s++)
        if ((uint32_t) idx[tok * k + s] == e) t.gidx[r] = (int32_t) tok, t.sidx[tok * k + s] = (int32_t) r, t.wsel[r] = w[tok * k + s], r++;
    for (uint32_t c = first; c < r; c += chunk, e_n++) {
      t.cnt[e_n] = (int32_t) std::min(chunk, r - c), t.xrow[e_n] = (int32_t) c;
      for (int m = 0; m < 3; m++) t.wptr[m * nk + e_n] = base[m] + e * bytes[m];
    }
  }
  CHECK(r == nk);
  // the entries by count, the most first (0.18.1), experts and an expert's chunks in order within one (a stable sort
  // of the grouping's entries, which are in expert order)
  std::vector<uint32_t> ord(e_n);
  std::iota(ord.begin(), ord.end(), 0u);
  std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return t.cnt[a] > t.cnt[b]; });
  Tables s = t;
  for (uint32_t i = 0; i < e_n; i++) {
    s.cnt[i] = t.cnt[ord[i]], s.xrow[i] = t.xrow[ord[i]];
    for (int m = 0; m < 3; m++) s.wptr[m * nk + i] = t.wptr[m * nk + ord[i]];
  }
  return s;
}

template <class T>
static T* dev(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc(&p, n * sizeof(T) + 64) == hipSuccess);
  CHECK(hipMemset(p, 0x5A, n * sizeof(T) + 64) == hipSuccess);  // garbage: every value the kernel's own
  return p;
}

template <class T>
static std::vector<T> down(const T* p, size_t n) {
  std::vector<T> v(n);
  CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}

// one case: the GPU's tables against the host's (fault_at >= 0: that pick spoiled, the fault expected instead)
static void check(std::mt19937& rng, uint32_t n, uint32_t k, uint32_t E, uint32_t chunk, int fault_kind) {
  const uint32_t nk = n * k;
  std::vector<int32_t> idx(nk);
  std::vector<float> w(nk);
  std::vector<int32_t> all(E);
  std::iota(all.begin(), all.end(), 0);
  const uint32_t hot = std::max<uint32_t>(k, E / 8);  // a crowded few: experts past one chunk
  for (uint32_t t = 0; t < n; t++) {
    std::shuffle(all.begin(), all.begin() + (rng() % 2 ? hot : E), rng);
    for (uint32_t s = 0; s < k; s++) idx[t * k + s] = all[s], w[t * k + s] = std::ldexp((float) (rng() % 4096 + 1), -12);
  }
  if (fault_kind == 1) idx[rng() % nk] = (int32_t) (E + rng() % 7);
  if (fault_kind == 2 && k > 1) {
    const uint32_t t = rng() % n;
    idx[t * k + 1] = idx[t * k];
  }
  const uintptr_t base[3] = {0x10000000ull, 0x20000000ull, 0x30000000ull};
  const uint64_t bytes[3] = {1u << 20, 3u << 18, 5u << 16};
  int32_t *d_idx = dev<int32_t>(nk), *gidx = dev<int32_t>(nk), *sidx = dev<int32_t>(nk), *cnt = dev<int32_t>(nk);
  int32_t *xrow = dev<int32_t>(nk), *fault = dev<int32_t>(1);
  float *d_w = dev<float>(nk), *wsel = dev<float>(nk);
  const void** wptr = dev<const void*>(3 * nk);
  CHECK(hipMemset(fault, 0, 4) == hipSuccess);
  CHECK(hipMemcpy(d_idx, idx.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_w, w.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  // the experts' addresses as the membrane holds them: a table [gate, up, down][expert] (here each tensor's base and
  // an expert's stride: the host's tables' pointers); fault_kind == 3 nulls a picked expert (pruned: fail closed)
  std::vector<const void*> tab_h(3 * (size_t) E);
  for (int q = 0; q < 3; q++)
    for (uint32_t e = 0; e < E; e++) tab_h[(size_t) q * E + e] = (const void*) (base[q] + (uint64_t) e * bytes[q]);
  if (fault_kind == 3) {
    const uint32_t pruned = (uint32_t) idx[rng() % nk];
    for (int q = 0; q < 3; q++) tab_h[(size_t) q * E + pruned] = nullptr;
  }
  const void** tab = dev<const void*>(3 * (size_t) E);
  CHECK(hipMemcpy(tab, tab_h.data(), tab_h.size() * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(route_tok(d_idx, d_w, n, k, E, chunk, tab, gidx, sidx, wsel, cnt, xrow, wptr, fault, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  const int32_t f = down(fault, 1)[0];
  if (fault_kind) {
    CHECK(f == 1);
    // On fault, route_tok must zero cnt/gidx/sidx/wsel/xrow so queued downstream kernels cannot read stale garbage.
    const std::vector<int32_t> z_i(nk, 0);
    const std::vector<float> z_f(nk, 0.0f);
    CHECK(down(cnt, nk) == z_i && down(gidx, nk) == z_i && down(sidx, nk) == z_i && down(xrow, nk) == z_i);
    CHECK(down(wsel, nk) == z_f);
  } else {
    CHECK(f == 0);
    const Tables h = host(idx, w, n, k, E, chunk, base, bytes);
    CHECK(down(gidx, nk) == h.gidx && down(sidx, nk) == h.sidx && down(cnt, nk) == h.cnt);
    const std::vector<float> g_w = down(wsel, nk);
    CHECK(std::memcmp(g_w.data(), h.wsel.data(), nk * 4) == 0);
    const std::vector<int32_t> g_x = down(xrow, nk);
    const std::vector<const void*> g_p = down(wptr, 3 * nk);
    for (uint32_t e = 0; e < nk; e++)  // a skipped entry's row and pointers unread: the used ones' alone
      if (h.cnt[e]) {
        CHECK(g_x[e] == h.xrow[e]);
        for (int m = 0; m < 3; m++) CHECK((uintptr_t) g_p[m * nk + e] == h.wptr[m * nk + e]);
      }
  }
  for (void* p : {(void*) d_idx, (void*) gidx, (void*) sidx, (void*) cnt, (void*) xrow, (void*) fault, (void*) d_w,
                  (void*) wsel, (void*) wptr, (void*) tab})
    CHECK(hipFree(p) == hipSuccess);
}

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0) {
    std::printf("[test_route_tok_gpu] skipped: no GPU\n");
    return 77;
  }
  const void** t = nullptr;
  int32_t* p = nullptr;
  CHECK(!route_tok(p, nullptr, 1, 0, 512, 4, t, p, p, nullptr, p, p, nullptr, p, nullptr));
  CHECK(!route_tok(p, nullptr, 1, ROUTE_MAX_K + 1, 512, 4, t, p, p, nullptr, p, p, nullptr, p, nullptr));
  CHECK(!route_tok(p, nullptr, 1, 16, ROUTE_MAX_EXPERTS + 1, 4, t, p, p, nullptr, p, p, nullptr, p, nullptr));
  CHECK(!route_tok(p, nullptr, 1, 16, 512, 0, t, p, p, nullptr, p, p, nullptr, p, nullptr));
  CHECK(!route_tok(p, nullptr, 0, 16, 512, 4, t, p, p, nullptr, p, p, nullptr, p, nullptr));
  CHECK(!route_tok(p, nullptr, 1, 16, 512, ROUTE_MAX_CHUNK + 1, t, p, p, nullptr, p, p, nullptr, p, nullptr));
  std::mt19937 rng(20261118);
  uint32_t cases = 0;
  for (uint32_t n : {1u, 2u, 3u, 9u, 64u, 65u, 300u, 2600u})
    for (uint32_t chunk : {1u, 4u, 16u})
      for (auto [k, E] : {std::pair<uint32_t, uint32_t>{16, 512}, {8, 64}, {1, 3}, {64, 1024}})
        check(rng, n, k, E, chunk, 0), cases++;
  for (int kind : {1, 2, 3})
    for (uint32_t n : {1u, 7u, 300u}) check(rng, n, 16, 512, 4, kind), cases++;
  std::printf("[test_route_tok_gpu] %u cases: the host's tables bit for bit; a bad pick faults\n", cases);

  // q4x_route_tok (fused q4x_route + route_tok for E <= 256, nk <= 1024): every output bit for bit identical to
  // q4x_route followed by route_tok across n=1 (single-wave fast path) and n=2..64, including ties and NaNs
  uint32_t fused_cases = 0;
  for (uint32_t n : {1u, 2u, 3u, 8u, 17u, 64u})
    for (auto [k, E] : {std::pair<uint32_t, uint32_t>{8, 256}, {4, 64}, {1, 3}, {16, 256}})
      for (uint32_t chunk : {1u, 4u, 16u}) {
        const uint32_t nk = n * k;
        if (nk > 1024u) continue;
        std::vector<float> h_lg((size_t) n * E);
        for (size_t i = 0; i < h_lg.size(); i++) h_lg[i] = ((int32_t) (rng() % 2001) - 1000) * 0.01f;
        // inject exact ties and a NaN on one token to verify tie-breaking and NaN handling match q4x_route
        if (E >= 8) {
          h_lg[1] = h_lg[0];
          h_lg[2] = h_lg[0];
          if (n > 1) h_lg[E + 3] = std::numeric_limits<float>::quiet_NaN();
        }
        std::vector<const void*> tab_h(3 * (size_t) E);
        for (int q = 0; q < 3; q++)
          for (uint32_t e = 0; e < E; e++)
            tab_h[(size_t) q * E + e] = (const void*) (0x10000000ull * (q + 1) + (uint64_t) e * 4096ull);
        float *d_lg = dev<float>((size_t) n * E), *w0 = dev<float>(nk), *w1 = dev<float>(nk);
        float *ws0 = dev<float>(nk), *ws1 = dev<float>(nk);
        int32_t *id0 = dev<int32_t>(nk), *id1 = dev<int32_t>(nk), *r0 = dev<int32_t>(nk), *r1 = dev<int32_t>(nk);
        int32_t *gi0 = dev<int32_t>(nk), *gi1 = dev<int32_t>(nk), *si0 = dev<int32_t>(nk), *si1 = dev<int32_t>(nk);
        int32_t *c0 = dev<int32_t>(nk), *c1 = dev<int32_t>(nk), *x0 = dev<int32_t>(nk), *x1 = dev<int32_t>(nk);
        int32_t *flt = dev<int32_t>(1);
        const void **tab = dev<const void*>(3 * (size_t) E), **p0 = dev<const void*>(3 * nk), **p1 = dev<const void*>(3 * nk);
        CHECK(hipMemset(flt, 0, 4) == hipSuccess);
        CHECK(hipMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(tab, tab_h.data(), tab_h.size() * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
        const uint32_t x_cols = 2048u;
        std::vector<float> h_x((size_t) n * x_cols);
        for (size_t i = 0; i < h_x.size(); i++) h_x[i] = ((int32_t) (rng() % 4001) - 2000) * 0.005f;
        float *d_x = dev<float>(h_x.size()), *xd0 = dev<float>((size_t) n * (x_cols / 32)),
              *xd1 = dev<float>((size_t) n * (x_cols / 32));
        int8_t *xq0 = dev<int8_t>(h_x.size()), *xq1 = dev<int8_t>(h_x.size());
        CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(q4x_route(d_lg, n, E, k, id0, w0, r0, nullptr) &&
              route_tok(id0, w0, n, k, E, chunk, tab, gi0, si0, ws0, c0, x0, p0, flt, nullptr) &&
              q8_round(d_x, n, x_cols, x_cols, xq0, xd0, nullptr));
        CHECK(q4x_route_tok(d_lg, n, E, k, chunk, tab, id1, w1, r1, gi1, si1, ws1, c1, x1, p1, d_x, x_cols, xq1, xd1,
                            nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        CHECK(down(flt, 1)[0] == 0);
        CHECK(down(xq0, h_x.size()) == down(xq1, h_x.size()));
        const auto hxd0 = down(xd0, (size_t) n * (x_cols / 32)), hxd1 = down(xd1, (size_t) n * (x_cols / 32));
        CHECK(std::memcmp(hxd0.data(), hxd1.data(), hxd0.size() * 4) == 0);
        CHECK(down(id0, nk) == down(id1, nk) && down(r0, nk) == down(r1, nk));
        const auto hw0 = down(w0, nk), hw1 = down(w1, nk), hws0 = down(ws0, nk), hws1 = down(ws1, nk);
        CHECK(std::memcmp(hw0.data(), hw1.data(), nk * 4) == 0 && std::memcmp(hws0.data(), hws1.data(), nk * 4) == 0);
        const auto hc0 = down(c0, nk), hc1 = down(c1, nk), hx0 = down(x0, nk), hx1 = down(x1, nk);
        const auto hp0 = down(p0, 3 * nk), hp1 = down(p1, 3 * nk);
        CHECK(down(gi0, nk) == down(gi1, nk) && down(si0, nk) == down(si1, nk) && hc0 == hc1);
        for (uint32_t i = 0; i < nk; i++)
          if (hc0[i]) {
            CHECK(hx0[i] == hx1[i]);
            for (int q = 0; q < 3; q++) CHECK(hp0[(size_t) q * nk + i] == hp1[(size_t) q * nk + i]);
          }
        for (void* ptr : {(void*) d_lg, (void*) w0, (void*) w1, (void*) ws0, (void*) ws1, (void*) id0, (void*) id1,
                          (void*) r0, (void*) r1, (void*) gi0, (void*) gi1, (void*) si0, (void*) si1, (void*) c0,
                          (void*) c1, (void*) x0, (void*) x1, (void*) flt, (void*) tab, (void*) p0, (void*) p1,
                          (void*) d_x, (void*) xd0, (void*) xd1, (void*) xq0, (void*) xq1})
          CHECK(hipFree(ptr) == hipSuccess);
        fused_cases++;
      }
  CHECK(!q4x_route_tok(nullptr, 1, 257, 8, 16, t, p, nullptr, p, p, p, nullptr, p, p, nullptr, nullptr, 0, nullptr,
                       nullptr, nullptr));
  std::printf("[test_route_tok_gpu] %u fused q4x_route_tok cases: bit for bit q4x_route + route_tok\n", fused_cases);

  // route_tok_scored (fused ops_router_scored + route_tok): bit-exact against separate calls across SIGMOID/SQRT_SOFTPLUS,
  // with non-zero and zero bias, single-token fast path (n=1) and multi-token (n=2..64), including ties
  uint32_t scored_cases = 0;
  for (OpsScore score : {OPS_SCORE_SIGMOID, OPS_SCORE_SQRT_SOFTPLUS})
    for (bool zero_bias : {false, true})
      for (uint32_t n : {1u, 2u, 8u, 24u, 64u})
        for (auto [k, E] : {std::pair<uint32_t, uint32_t>{8, 128}, {8, 256}, {6, 384}}) {
          const uint32_t nk = n * k, chunk = 16u;
          std::vector<float> h_lg((size_t) n * E), h_bias(E, 0.0f);
          for (size_t i = 0; i < h_lg.size(); i++) h_lg[i] = ((int32_t) (rng() % 2001) - 1000) * 0.01f;
          if (!zero_bias)
            for (size_t i = 0; i < E; i++) h_bias[i] = ((int32_t) (rng() % 401) - 200) * 0.005f;
          if (E >= 8) {
            h_lg[1] = h_lg[0];
            h_bias[1] = h_bias[0];
          }
          std::vector<const void*> tab_h(3 * (size_t) E);
          for (int q = 0; q < 3; q++)
            for (uint32_t e = 0; e < E; e++)
              tab_h[(size_t) q * E + e] = (const void*) (0x10000000ull * (q + 1) + (uint64_t) e * 4096ull);
          float *d_lg = dev<float>(h_lg.size()), *d_bias = dev<float>(E);
          float *w0 = dev<float>(nk), *w1 = dev<float>(nk), *ws0 = dev<float>(nk), *ws1 = dev<float>(nk);
          int32_t *id0 = dev<int32_t>(nk), *id1 = dev<int32_t>(nk);
          int32_t *gi0 = dev<int32_t>(nk), *gi1 = dev<int32_t>(nk), *si0 = dev<int32_t>(nk), *si1 = dev<int32_t>(nk);
          int32_t *c0 = dev<int32_t>(nk), *c1 = dev<int32_t>(nk), *x0 = dev<int32_t>(nk), *x1 = dev<int32_t>(nk);
          int32_t *flt0 = dev<int32_t>(1), *flt1 = dev<int32_t>(1);
          uint32_t* pk = dev<uint32_t>(E);
          const void **tab = dev<const void*>(3 * (size_t) E), **p0 = dev<const void*>(3 * nk),
                     **p1 = dev<const void*>(3 * nk);
          CHECK(hipMemset(flt0, 0, 4) == hipSuccess && hipMemset(flt1, 0, 4) == hipSuccess &&
                hipMemset(pk, 0, (size_t) E * 4) == hipSuccess);
          CHECK(hipMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
          CHECK(hipMemcpy(d_bias, h_bias.data(), E * 4, hipMemcpyHostToDevice) == hipSuccess);
          CHECK(hipMemcpy(tab, tab_h.data(), tab_h.size() * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
          const float scale = 2.5f;
          CHECK(ops_router_scored(d_lg, d_bias, E, k, scale, score, n, id0, w0, nullptr) &&
                route_tok(id0, w0, n, k, E, chunk, tab, gi0, si0, ws0, c0, x0, p0, flt0, nullptr));
          CHECK(route_tok_scored_picks(d_lg, d_bias, n, k, E, scale, score, chunk, tab, id1, w1, gi1, si1, ws1, c1, x1,
                                       p1, flt1, pk, nullptr));
          CHECK(hipDeviceSynchronize() == hipSuccess);
          CHECK(down(flt0, 1)[0] == 0 && down(flt1, 1)[0] == 0);
          const auto hid0 = down(id0, nk);
          CHECK(hid0 == down(id1, nk));
          std::vector<uint32_t> want_pk(E, 0);
          for (int32_t e : hid0) want_pk[(uint32_t) e]++;
          CHECK(down(pk, E) == want_pk);
          const auto hw0 = down(w0, nk), hw1 = down(w1, nk), hws0 = down(ws0, nk), hws1 = down(ws1, nk);
          CHECK(std::memcmp(hw0.data(), hw1.data(), nk * 4) == 0 && std::memcmp(hws0.data(), hws1.data(), nk * 4) == 0);
          const auto hc0 = down(c0, nk), hc1 = down(c1, nk), hx0 = down(x0, nk), hx1 = down(x1, nk);
          const auto hp0 = down(p0, 3 * nk), hp1 = down(p1, 3 * nk);
          CHECK(down(gi0, nk) == down(gi1, nk) && down(si0, nk) == down(si1, nk) && hc0 == hc1);
          for (uint32_t i = 0; i < nk; i++)
            if (hc0[i]) {
              CHECK(hx0[i] == hx1[i]);
              for (int q = 0; q < 3; q++) CHECK(hp0[(size_t) q * nk + i] == hp1[(size_t) q * nk + i]);
            }
          for (void* ptr : {(void*) d_lg, (void*) d_bias, (void*) w0, (void*) w1, (void*) ws0, (void*) ws1, (void*) id0,
                            (void*) id1, (void*) gi0, (void*) gi1, (void*) si0, (void*) si1, (void*) c0, (void*) c1,
                            (void*) x0, (void*) x1, (void*) flt0, (void*) flt1, (void*) pk, (void*) tab, (void*) p0,
                            (void*) p1})
            CHECK(hipFree(ptr) == hipSuccess);
          scored_cases++;
        }
  CHECK(!route_tok_scored(nullptr, nullptr, 1, 8, 128, 1.0f, OPS_SCORE_SIGMOID, 16, t, p, nullptr, p, p, nullptr, p, p,
                          nullptr, p, nullptr));
  std::printf("[test_route_tok_gpu] %u fused route_tok_scored cases: bit for bit ops_router_scored + route_tok\n",
              scored_cases);
  std::printf("[test_route_tok_gpu] ok\n");
  return 0;
}
