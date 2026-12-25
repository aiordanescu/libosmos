// m5_head_screen (include/osmos/gpu/m5_head.h) against the full head: every score kept its bits, every score dropped
// under the greatest less the margin, and the picks - ops_argmax, ops_sample_batch at kept_margin - the full head's, for
// 1 .. 8 rows. The matrices are built against the bounds: a winner whose copy errs along x (its score at its bound's
// edge) beside a rival a hair under it, ties whose sums cancel (rounding alone parts copy and row), subnormal squares,
// large norms, tops under zero, NaN and infinite inputs and weights. The mutations it was seen to fail on: DESIGN.md
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/bands.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t B = 32, kRows = 8;  // a block's values (Q8_0's and Q4_0's), a launch's rows
static uint32_t rng = 1225;
static uint32_t draw() { return rng = rng * 1664525u + 1013904223u, rng >> 8; }
static float uniform() { return (float) draw() / (float) (1u << 23) - 1.0f; }

struct Block { _Float16 d; int8_t c[B]; };  // Q8_0's
static_assert(sizeof(Block) == 34);

template <typename T> static T* gpu(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc(&p, n * sizeof(T)) == hipSuccess);
  return p;
}
template <typename T> static void up(T* d, const std::vector<T>& h) {
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
}
template <typename T> static std::vector<T> down(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

struct Head {
  uint32_t V, D;
  std::vector<Block> w;
  Block* dw = nullptr;
  uint8_t *q4 = nullptr, *bounds = nullptr;
  Head(uint32_t v, uint32_t d) : V(v), D(d), w((size_t) v * d / B) {}
  Block* row(uint32_t i) { return &w[(size_t) i * D / B]; }
  float at(uint32_t i, uint32_t j) { return (float) row(i)[j / B].d * row(i)[j / B].c[j % B]; }
  void random(float scale) {
    for (Block& b : w) {
      b.d = (_Float16) (scale * (1.0f + 0.5f * uniform()) / 127.0f);
      for (int8_t& c : b.c) c = (int8_t) (draw() % 255u) - 127;
    }
  }
  void load() {
    float* f = gpu<float>((size_t) V * D);
    if (!dw) dw = gpu<Block>(w.size()), q4 = gpu<uint8_t>((size_t) V * D / B * 18), bounds = gpu<uint8_t>(m5_head_bound_bytes(V, D));
    up(dw, w);
    CHECK(quant_dequant(QTYPE_Q8_0, dw, (uint64_t) V * D, f, nullptr) && quant_pack_q4_0(f, (uint64_t) V * D, q4, nullptr));
    CHECK(m5_head_bounds(QTYPE_Q8_0, dw, q4, V, D, bounds, nullptr) && hipDeviceSynchronize() == hipSuccess && hipFree(f) == hipSuccess);
  }
  std::vector<float> copy_row(uint32_t i) {
    float* f = gpu<float>(D);
    CHECK(quant_dequant(QTYPE_Q4_0, q4 + (size_t) i * D / B * 18, D, f, nullptr) && hipDeviceSynchronize() == hipSuccess);
    std::vector<float> h = down(f, D);
    CHECK(hipFree(f) == hipSuccess);
    return h;
  }
  ~Head() { CHECK(hipFree(dw) == hipSuccess && hipFree(q4) == hipSuccess && hipFree(bounds) == hipSuccess); }
};

struct Sampling { float t, top_p; uint32_t top_k; float min_p; };
constexpr Sampling kSampled[] = {{1.0f, 1.0f, 0, 0.005f}, {1.0f, 1.0f, 40, 0.005f}, {1.0f, 0.9f, 0, 0.005f},
                                 {0.7f, 0.95f, 20, 0.05f}, {0.2f, 1.0f, 0, 1.0f}, {1.0f, 1.0f, 3, 0.02f}};

static uint32_t most_kept;  // of the last check's rows, greedy
// x [rows][D] through both heads, launched n rows at once
static void check(Head& h, const char* what, const std::vector<float>& x, uint32_t n) {
  const uint32_t V = h.V, D = h.D, rows = (uint32_t) (x.size() / D);
  float *dx = gpu<float>(x.size()), *full = gpu<float>((size_t) n * V), *y = gpu<float>((size_t) n * V);
  void *scr = gpu<uint8_t>(m5_head_scratch(n)), *am = gpu<uint8_t>(ops_argmax_scratch(n)), *ss = gpu<uint8_t>(ops_sample_scratch(n));
  int32_t* ids = gpu<int32_t>(n);
  uint32_t* kept = gpu<uint32_t>(n);
  const uint32_t bands = bands_count(V, BANDS_IDS);  // all but the first: bands_pick's prefix is not 0
  uint8_t *best = gpu<uint8_t>((size_t) n * V / BANDS_IDS), *at = gpu<uint8_t>((size_t) n * bands);
  up(dx, x);
  most_kept = 0;
  for (uint32_t r = 0; r < rows; r += n) {
    const uint32_t k = rows - r < n ? rows - r : n;
    const float* xr = dx + (size_t) r * D;
    CHECK(mv_strided(QTYPE_Q8_0, h.dw, V, D, xr, D, k, full, V, nullptr) && hipDeviceSynchronize() == hipSuccess);
    const std::vector<float> f = down(full, (size_t) k * V);
    for (int m = -1; m < (int) (sizeof kSampled / sizeof *kSampled); m++) {
      const Sampling* s = m < 0 ? nullptr : &kSampled[m];
      const float margin = s ? kept_margin(s->t, s->min_p) : 0.0f;
      CHECK(margin >= 0.0f && margin < 7.0f && hipMemset(kept, 0, n * 4) == hipSuccess);
      BandsPick pk[kRows];
      for (uint32_t i = 0; i < k; i++) pk[i] = {y + (size_t) i * V, at + (size_t) i * bands};
      CHECK(mv_strided(QTYPE_Q4_0, h.q4, V, D, xr, D, k, y, V, nullptr) && bands_pick(pk, k, V, BANDS_IDS, nullptr) &&
            m5_head_screen(QTYPE_Q8_0, h.dw, h.bounds, V, D, xr, k, margin, y, scr, kept, best, nullptr) &&
            hipDeviceSynchronize() == hipSuccess);
      const std::vector<uint8_t> hb = down(best, (size_t) k * V / BANDS_IDS), ha = down(at, (size_t) k * bands);
      for (uint32_t i = 0; i < k; i++)
        CHECK(!std::memcmp(&hb[(size_t) i * V / BANDS_IDS + 1], &ha[(size_t) i * bands], bands));  // the copy's picks a band
      const std::vector<float> g = down(y, (size_t) k * V);
      const std::vector<uint32_t> cnt = down(kept, k);
      for (uint32_t i = 0; i < k; i++) {
        float top = -INFINITY;
        uint32_t bits = 0;
        for (uint32_t j = 0; j < V; j++) top = fmaxf(top, f[(size_t) i * V + j]);
        for (uint32_t j = 0; j < V; j++) {
          const float a = f[(size_t) i * V + j], b = g[(size_t) i * V + j];
          const bool same = !std::memcmp(&a, &b, 4) || (a != a && b != b);
          bits += same;
          if (!same && !(b == -INFINITY && (double) a < (double) top - (double) margin)) {
            std::fprintf(stderr, "%s, %u at once, row %u, margin %g: id %u is %.9g, the full head's %.9g, the top %.9g\n", what,
                         n, r + i, margin, j, b, a, top);
            std::_Exit(1);
          }
        }
        CHECK(cnt[i] <= V && bits >= (cnt[i] ? 1u : 0u));
        if (!s && cnt[i] > most_kept) most_kept = cnt[i];
      }
      std::vector<int32_t> pick[2];
      float u[kRows];
      for (uint32_t i = 0; i < k; i++) u[i] = ops_draw_uniform(7, r + i);
      for (int e = 0; e < 2; e++) {
        const float* z = e ? y : full;
        CHECK((s ? ops_sample_batch(z, V, k, V, s->t, s->top_p, s->top_k, s->min_p, u, ids, ss, nullptr)
                 : ops_argmax(z, V, k, V, ids, am, nullptr)) && hipDeviceSynchronize() == hipSuccess);
        pick[e] = down(ids, k);
      }
      if (pick[0] != pick[1]) std::fprintf(stderr, "%s, %u at once, rows from %u: another pick (mode %d)\n", what, n, r, m);
      CHECK(pick[0] == pick[1]);
    }
  }
  for (void* p : {(void*) dx, (void*) full, (void*) y, scr, am, ss, (void*) ids, (void*) kept, (void*) best, (void*) at}) CHECK(hipFree(p) == hipSuccess);
}
static void check_all(Head& h, const char* what, const std::vector<float>& x) {
  for (uint32_t n = 1; n <= kRows; n++) check(h, what, x, n);
  std::printf("  %s: %zu rows, 1 .. 8 at once: scores, greedy and %zu sampled picks exact; most ids kept %u of %u\n", what,
              x.size() / h.D, sizeof kSampled / sizeof *kSampled, most_kept, h.V);
}

// an id at its bound's edge: x along its copy's error, so its score is its rough score and the whole radius; beside it in
// its slice (so no seed is the id) a rival of a better rough score, its own score a hair under the id's and gap more:
// at gap 0 the id wins, at a margin's it is the last one in
static void edge(uint32_t V, uint32_t D, double gap) {
  Head h(V, D);
  h.random(0.02f);
  const uint32_t per = V / M5_HEAD_SEEDS, wins[kRows] = {5, per * 9 + 1, per * 77 + 30, per * 100, V / 2 + 3, per * 200 + 7, per * 230 + 20, V - 3};
  h.load();
  std::vector<float> x((size_t) kRows * D);
  for (uint32_t r = 0; r < kRows; r++) {
    const std::vector<float> q = h.copy_row(wins[r]);
    double s = 0.0, t = 0.0;
    for (uint32_t j = 0; j < D; j++) x[(size_t) r * D + j] = 64.0f * (h.at(wins[r], j) - q[j]);
    for (uint32_t j = 0; j < D; j++) s += (double) h.at(wins[r], j) * x[(size_t) r * D + j];
    s += gap;
    // the rival: the codes nearest x's direction of that score, then single codes toward it from under
    const uint32_t rival = wins[r] % per ? wins[r] - 1 : wins[r] + 1;
    const float* xr = &x[(size_t) r * D];
    double xx = 0.0;
    float peak = 0.0f;
    for (uint32_t j = 0; j < D; j++) xx += (double) xr[j] * xr[j], peak = fmaxf(peak, fabsf(xr[j]));
    const float d = (float) (s / xx) * peak / 100.0f;
    Block* b = h.row(rival);
    for (uint32_t j = 0; j < D; j++) {
      if (j % B == 0) b[j / B].d = (_Float16) fabsf(d);
      b[j / B].c[j % B] = (int8_t) lrintf(xr[j] * (float) (s / xx) / (float) b[j / B].d);
      t += (double) h.at(rival, j) * xr[j];
    }
    for (int go = 0; go < 200000 && (t >= s || t < s - 1e-5 * fabs(s)); go++) {
      const uint32_t j = draw() % D;
      const int up = (t < s) == (xr[j] > 0.0f) ? 1 : -1, c = b[j / B].c[j % B] + up;
      const double nt = t + up * (double) (float) b[j / B].d * xr[j];
      if (c > -127 && c < 127 && fabs(nt - s) < fabs(t - s) + (t >= s ? 1e-3 * fabs(s) : 0.0)) b[j / B].c[j % B] = (int8_t) c, t = nt;
    }
    CHECK(t < s && t > s - 1e-4 * fabs(s));
  }
  h.load();
  check_all(h, gap > 0.0 ? "the last id in, at its bound's edge" : "winners at the bound's edge", x);
  if (gap > 0.0) return;
  std::vector<float> z = x;
  for (float& v : z) v *= 0x1p-90f;  // squares under F32's least
  check_all(h, "the same, their squares lost", z);
  for (size_t j = 0; j < z.size(); j++) z[j] = x[j] * 0x1p60f;
  check_all(h, "the same, large", z);
}

// two rows alike, all else zero, every value whole in the copy but one, 7 * 2^-21 apart: the running sums are so large
// that this rounds to nothing or to a whole ulp of theirs, more than the error's norms allow, and the end cancels to
// 1e-3, where that is a lot. only the rounding's own allowance keeps such a row, and a lower id must win its tie
static void cancel(uint32_t V, uint32_t D) {
  Head h(V, D);
  const uint32_t per = V / M5_HEAD_SEEDS, a = V / 3, b = a / per * per + (a + 1) % per, odd = D / B * 2 / 5;
  for (uint32_t k = 0; k < D / B; k++) {
    Block& p = h.row(a)[k];
    p.d = (_Float16) (k == odd ? 0x1p-21f : 0.5f);
    for (int8_t& c : p.c) c = k == odd ? 0 : (int8_t) (16 * ((int) (draw() % 15u) - 8));  // the copy's own codes
    p.c[0] = -128;
    if (k == odd) p.c[1] = 9;  // the copy's 16
    h.row(b)[k] = p;
  }
  h.load();
  std::vector<float> x;
  for (int r = 0; r < 64; r++) {
    std::vector<float> v(D);
    double s = 0.0, ww = 0.0;
    for (float& e : v) e = uniform();
    for (uint32_t j = 0; j < B; j++) v[odd * B + j] = j == 1 ? (r % 2 ? 1.0f : -1.0f) : 0.0f;
    for (uint32_t j = 0; j < D; j++) s += (double) h.at(a, j) * v[j], ww += (double) h.at(a, j) * h.at(a, j);
    for (uint32_t j = 0; j < D; j++) v[j] = (float) (v[j] - (s - 1e-3) / ww * h.at(a, j));
    x.insert(x.end(), v.begin(), v.end());
  }
  check_all(h, "ties whose sums cancel", x);
}

static void plain(uint32_t V, uint32_t D) {
  Head h(V, D);
  h.random(0.02f);
  for (uint32_t j = 0; j < D / B; j++) h.row(V - 1)[j] = h.row(V / 2)[j] = h.row(17)[j];  // equals, slices apart
  h.load();
  std::vector<float> x;
  const uint32_t like[] = {17, 1, V - 2, V / 4, 4097};
  for (uint32_t i : like)
    for (uint32_t j = 0; j < D; j++) x.push_back(200.0f * h.at(i, j) / (0.02f * 0.02f * D) * 0.3f + 0.02f * uniform());
  check_all(h, "random rows and ties", x);
  CHECK(most_kept < V / 8);  // (a screen that keeps all would pass the rest)
  std::vector<float> z(x.size());
  check_all(h, "zero inputs", z);
  for (float& v : z) v = uniform();
  check_all(h, "no id ahead", z);
  z = std::vector<float>(x.begin(), x.begin() + 4 * D);
  z[7] = NAN, z[D + 9] = INFINITY, z[2 * D + 1] = -INFINITY, z[3 * D] = 3e38f;
  check_all(h, "NaN and infinite inputs", z);
  h.row(V / 5)[1].d = (_Float16) NAN, h.row(V / 5 + 1)[0].d = (_Float16) INFINITY;
  h.load();
  check_all(h, "NaN and infinite weights", x);
  // NaN at lane 0 beside -inf at lane 1..31 in rough scores: rescore's `best` must match bands_pick (lane 0)
  {
    const uint32_t bands = bands_count(V, BANDS_IDS);
    float *dx = gpu<float>(D), *y = gpu<float>(V);
    void* scr = gpu<uint8_t>(m5_head_scratch(1));
    uint8_t *best = gpu<uint8_t>(V / BANDS_IDS), *at = gpu<uint8_t>(bands);
    std::vector<float> rough(V, -INFINITY);
    rough[BANDS_IDS + 0] = NAN;  // lane 0 NaN, lanes 1..31 -inf
    up(dx, std::vector<float>(x.begin(), x.begin() + D));
    up(y, rough);
    BandsPick pk = {y, at};
    CHECK(bands_pick(&pk, 1, V, BANDS_IDS, nullptr));
    CHECK(m5_head_screen(QTYPE_Q8_0, h.dw, h.bounds, V, D, dx, 1, 0.0f, y, scr, nullptr, best, nullptr) &&
          hipDeviceSynchronize() == hipSuccess);
    const std::vector<uint8_t> hb = down(best, V / BANDS_IDS), ha = down(at, bands);
    CHECK(hb[1] == 0 && ha[0] == 0);
    CHECK(!m5_head_screen(QTYPE_Q8_0, h.dw, h.bounds, V, D, dx + 1, 1, 0.0f, y, scr, nullptr, best, nullptr));  // misaligned x
    for (void* q : {(void*) dx, (void*) y, scr, (void*) best, (void*) at}) CHECK(hipFree(q) == hipSuccess);
  }
}

// BF16 head screening + multi-tile (> 8 rows, up to M5_HEAD_MAX_ROWS = 24) bit-exactness against mv_strided(BF16)
static void check_bf16_and_wide(uint32_t V, uint32_t D) {
  auto f2bf = [](float v) -> uint16_t {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
  };
  auto bf2f = [](uint16_t b) -> float {
    uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
  };
  std::vector<uint16_t> w((size_t) V * D);
  for (uint16_t& v : w) v = f2bf(0.02f * uniform());
  for (uint32_t j = 0; j < D; j++) w[(size_t) (V - 1) * D + j] = w[(size_t) (V / 2) * D + j] = w[(size_t) 17 * D + j];
  uint16_t* dw = gpu<uint16_t>(w.size());
  uint8_t* q4 = gpu<uint8_t>((size_t) V * D / B * 18);
  uint8_t* bounds = gpu<uint8_t>(m5_head_bound_bytes(V, D));
  float* tmp = gpu<float>((size_t) V * D);
  up(dw, w);
  CHECK(quant_dequant(QTYPE_BF16, dw, (uint64_t) V * D, tmp, nullptr) &&
        quant_pack_q4_0(tmp, (uint64_t) V * D, q4, nullptr) &&
        m5_head_bounds(QTYPE_BF16, dw, q4, V, D, bounds, nullptr) && hipDeviceSynchronize() == hipSuccess &&
        hipFree(tmp) == hipSuccess);

  const uint32_t kWide = M5_HEAD_MAX_ROWS;
  std::vector<float> x((size_t) kWide * D);
  const uint32_t like[6] = {17, 1, V - 2, V / 4, 4097, 17};  // repeated winners test cross-row weight sharing!
  for (uint32_t r = 0; r < kWide; r++) {
    const uint32_t id = like[r % 6];
    for (uint32_t j = 0; j < D; j++)
      x[(size_t) r * D + j] = 200.0f * bf2f(w[(size_t) id * D + j]) / (0.02f * 0.02f * D) * 0.3f + 0.02f * uniform();
  }
  float *dx = gpu<float>(x.size()), *full = gpu<float>((size_t) kWide * V), *y = gpu<float>((size_t) kWide * V);
  void *scr = gpu<uint8_t>(m5_head_scratch(kWide)), *am = gpu<uint8_t>(ops_argmax_scratch(kWide)),
       *ss = gpu<uint8_t>(ops_sample_scratch(kWide));
  int32_t* ids = gpu<int32_t>(kWide);
  uint32_t* kept = gpu<uint32_t>(kWide);
  uint8_t* best = gpu<uint8_t>((size_t) kWide * V / BANDS_IDS);
  up(dx, x);
  const uint32_t sizes[] = {1, 2, 4, 8, 9, 12, 16, 20, 24};
  for (uint32_t n : sizes) {
    CHECK(mv_strided(QTYPE_BF16, dw, V, D, dx, D, n, full, V, nullptr) && hipDeviceSynchronize() == hipSuccess);
    const std::vector<float> f = down(full, (size_t) n * V);
    for (int m = -1; m < 2; m++) {
      const Sampling* s = m < 0 ? nullptr : &kSampled[m];
      const float margin = s ? kept_margin(s->t, s->min_p) : 0.0f;
      CHECK(hipMemset(kept, 0, n * 4) == hipSuccess);
      CHECK(mv_strided(QTYPE_Q4_0, q4, V, D, dx, D, n, y, V, nullptr) &&
            m5_head_screen(QTYPE_BF16, dw, bounds, V, D, dx, n, margin, y, scr, kept, best, nullptr) &&
            hipDeviceSynchronize() == hipSuccess);
      const std::vector<float> g = down(y, (size_t) n * V);
      for (uint32_t i = 0; i < n; i++) {
        float top = -INFINITY;
        for (uint32_t j = 0; j < V; j++) top = fmaxf(top, f[(size_t) i * V + j]);
        for (uint32_t j = 0; j < V; j++) {
          const float a = f[(size_t) i * V + j], b = g[(size_t) i * V + j];
          const bool same = !std::memcmp(&a, &b, 4) || (a != a && b != b);
          CHECK(same || (b == -INFINITY && (double) a < (double) top - (double) margin));
        }
      }
      float u[M5_HEAD_MAX_ROWS];
      for (uint32_t i = 0; i < n; i++) u[i] = ops_draw_uniform(19, i);
      std::vector<int32_t> p0, p1;
      CHECK((s ? ops_sample_batch(full, V, n, V, s->t, s->top_p, s->top_k, s->min_p, u, ids, ss, nullptr)
               : ops_argmax(full, V, n, V, ids, am, nullptr)) && hipDeviceSynchronize() == hipSuccess);
      p0 = down(ids, n);
      CHECK((s ? ops_sample_batch(y, V, n, V, s->t, s->top_p, s->top_k, s->min_p, u, ids, ss, nullptr)
               : ops_argmax(y, V, n, V, ids, am, nullptr)) && hipDeviceSynchronize() == hipSuccess);
      p1 = down(ids, n);
      CHECK(p0 == p1);
    }
  }
  for (void* p : {(void*) dw, (void*) q4, (void*) bounds, (void*) dx, (void*) full, (void*) y, scr, am, ss, (void*) ids, (void*) kept, (void*) best})
    CHECK(hipFree(p) == hipSuccess);
  std::printf("  BF16 + multi-row (1..24 rows, shared winners): exact scores, greedy and sampled picks\n");
}

// every score under zero (a common direction in the rows, x against it), one row of a norm far past the rest
static void negative(uint32_t V, uint32_t D) {
  Head h(V, D);
  h.random(0.02f);
  for (Block& b : h.w)
    for (uint32_t j = 0; j < B; j++) b.c[j] = (int8_t) (j % 2 ? abs(b.c[j]) : -abs(b.c[j]));
  for (uint32_t k = 0; k < D / B; k++) h.row(V / 7)[k].d *= 100.0f;
  h.load();
  std::vector<float> x((size_t) kRows * D);
  for (size_t j = 0; j < x.size(); j++) x[j] = (j % 2 ? -1.0f : 1.0f) * (0.2f + 0.1f * uniform());
  check_all(h, "every score under zero", x);
}

// kept_margin: a score further under the top than the margin has a chance under min_p in the sampler's own arithmetic
static void margins() {
  for (int i = 0; i < 2000000; i++) {
    const float t = 0.05f + 2.0f * fabsf(uniform()), p = i % 7 ? fabsf(uniform()) + 1e-6f : 1.0f, m = 40.0f * uniform();
    const float g = kept_margin(t, p), x = nextafterf((float) ((double) m - (double) g), -INFINITY);
    CHECK(p > 1.0f || (g > 0.0f && expf((x - m) / t) < p));
  }
  CHECK(kept_margin(1.0f, 0.0f) == INFINITY && kept_margin(NAN, 0.5f) == INFINITY && kept_margin(1.0f, NAN) == INFINITY &&
        kept_margin(1.0f, 1e-42f) == INFINITY && kept_margin(0.0f, 0.5f) == INFINITY);
  // kept_need: multi-row asks must reject non-contiguous or unkept slots before invoking the settle callback
  int32_t slots[4] = {0, 1, 3, -1};
  int called = 0;
  KeptView kv = {};
  kv.slot = slots, kv.rows = 4, kv.settle_ctx = &called;
  kv.need = [](void* ctx, uint32_t slot0, uint32_t n, float margin) -> bool {
    *(int*) ctx += (int) (slot0 + n + (margin == 0.0f ? 1 : 0));
    return true;
  };
  CHECK(!kept_need(&kv, 0, 3, 0.0f) && !kept_need(&kv, 2, 2, 0.0f) && !kept_need(&kv, 3, 1, 0.0f) && called == 0);
  CHECK(kept_need(&kv, 0, 2, 0.0f) && called == 3);
  std::printf("  kept_margin + kept_need: 2000000 draws under min_p past it; non-contiguous slots refused\n");
}

int main() {
  std::printf("[test_m5_head_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_m5_head_gpu] skipped: no GPU\n");
    return 77;
  }
  margins();
  CHECK(m5_head_shape(QTYPE_Q8_0, 262144, 3072) && m5_head_shape(QTYPE_BF16, 262144, 3072) &&
        !m5_head_shape(QTYPE_Q4_0, 262144, 3072) && !m5_head_shape(QTYPE_Q8_0, 262144 + 32, 3072) &&
        !m5_head_shape(QTYPE_Q8_0, 262144, 4096) && !m5_head_shape(QTYPE_Q8_0, 0, 3072) &&
        !m5_head_shape(QTYPE_Q8_0, 262144, 3072 - 32));
  edge(16384, 3072, 0.0);
  edge(8192, 1024, 0.0);
  edge(16384, 3072, kept_margin(1.0f, 0.005f));
  cancel(16384, 3072);
  plain(16384, 3072);
  negative(8192, 2048);
  check_bf16_and_wide(16384, 3072);
  std::printf("[test_m5_head_gpu] ok\n");
  return 0;
}
