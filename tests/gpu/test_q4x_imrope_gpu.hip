// interleaved M-RoPE on q4x's rotations (q4x_ops.h: a run's mpos, the image path's - osmos/run/engine.h's vision):
// each rotated pair at its own axis' position (Q4xRope.axis: mrope_imrope's, HF's recomposition - test_mrope), the
// text path's bits at that position - q4x_qk_runs (the attention's q and k), the fused cache write
// (q4x_qk_kv_put_runs), q4x_ix_q_runs (the QSA indexer's q), plain and YaRN's rotation alike; a table of (p, p, p) the
// text path's bits at p; QSA's pooled keys (q4x_ix_pool_runs) at their block's first member's position alone, its
// other members' positions never read. needs a gfx1151, no model; 77 without one.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/mrope.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr uint32_t kHeads = 2, kKv = 1, kH = 256, kRope = 64, kT = 5, kIxH = 2, kIx = Q4X_IX_DIM, kRatio = 4;
constexpr float kBase = 1e7f, kEps = 1e-6f;
static const int kSections[4] = {11, 11, 10, 0};

static uint32_t seed = 12345;
static float rnd() { return (seed = seed * 1664525u + 1013904223u, (float) (seed >> 8) / (float) (1u << 24) - 0.5f); }
static std::vector<float> rnds(size_t n) {
  std::vector<float> v(n);
  for (float& x : v) x = rnd();
  return v;
}
template <class T>
static T* dev(const std::vector<T>& v) {
  T* p = nullptr;
  CHECK(hipMalloc(&p, v.size() * sizeof(T) + 64) == hipSuccess &&
        hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return p;
}
static std::vector<float> host(const float* d, size_t n) {
  std::vector<float> v(n);
  CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(v.data(), d, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}
static float* zeros(size_t n) { return dev(std::vector<float>(n, 0.0f)); }

// rows [n][width] of a head layout: each row's first kRope dims pair-by-pair from the run of its pair's axis
// (by_axis[a]: that axis' text-path output), the rest any run's (unrotated: the same in every one)
static std::vector<float> assemble(const std::vector<float>* by_axis, size_t rows, uint32_t heads, uint32_t width,
                                   const Q4xRope& r) {
  std::vector<float> v = by_axis[0];
  for (size_t t = 0; t < rows; t++)
    for (uint32_t h = 0; h < heads; h++)
      for (uint32_t d = 0; d < kRope; d++) {
        const size_t at = (t * heads + h) * width + d;
        v[at] = by_axis[r.axis[d % (kRope / 2)]][at];
      }
  return v;
}

static void qk(const Q4xRope& r, const char* what) {
  std::vector<int32_t> pos(kT * 3);  // each token's (t, h, w), apart on every axis
  for (uint32_t t = 0; t < kT; t++) pos[t * 3] = 100 + (int32_t) t, pos[t * 3 + 1] = 3000 + 7 * (int32_t) t, pos[t * 3 + 2] = 50 + 3 * (int32_t) t;
  const std::vector<float> qf = rnds(kT * 2 * kHeads * kH), kr = rnds(kT * kKv * kH);
  float *dqf = dev(qf), *dk = dev(kr), *q = zeros(kT * kHeads * kH), *g = zeros(kT * kHeads * kH), *k = zeros(kT * kKv * kH);
  int32_t* dpos = dev(pos);
  const Q4xQkRun run = {dqf, dk, q, g, k, kT, 7, dpos};
  CHECK(q4x_qk_runs(&run, 1, kHeads, kKv, kH, &r, nullptr, nullptr, 0.0f, nullptr));
  const std::vector<float> got_q = host(q, kT * kHeads * kH), got_k = host(k, kT * kKv * kH);
  std::vector<float> by_q[3], by_k[3];
  for (int a = 0; a < 3; a++) {  // the text path, each token alone at its a-axis position
    by_q[a].resize(got_q.size()), by_k[a].resize(got_k.size());
    for (uint32_t t = 0; t < kT; t++) {
      const Q4xQkRun one = {dqf + (size_t) t * 2 * kHeads * kH, dk + (size_t) t * kKv * kH, q, g, k, 1, pos[t * 3 + a], nullptr};
      CHECK(q4x_qk_runs(&one, 1, kHeads, kKv, kH, &r, nullptr, nullptr, 0.0f, nullptr));
      const std::vector<float> oq = host(q, kHeads * kH), ok = host(k, kKv * kH);
      std::memcpy(&by_q[a][(size_t) t * kHeads * kH], oq.data(), oq.size() * 4);
      std::memcpy(&by_k[a][(size_t) t * kKv * kH], ok.data(), ok.size() * 4);
    }
  }
  CHECK(!std::memcmp(got_q.data(), assemble(by_q, kT, kHeads, kH, r).data(), got_q.size() * 4));
  CHECK(!std::memcmp(got_k.data(), assemble(by_k, kT, kKv, kH, r).data(), got_k.size() * 4));
  // the fused cache write's q and k alike
  float *q2 = zeros(kT * kHeads * kH), *k2 = zeros(kT * kKv * kH);
  void *kc = nullptr, *vc = nullptr;
  CHECK(hipMalloc(&kc, kT * q4x_kv_row_bytes(kKv * kH)) == hipSuccess && hipMalloc(&vc, kT * q4x_kv_row_bytes(kKv * kH)) == hipSuccess);
  const Q4xQkKvRun fused = {dqf, dk, dk, q2, g, k2, kc, vc, kT, 7, nullptr, 0, dpos};
  CHECK(q4x_qk_kv_put_runs(&fused, 1, kHeads, kKv, kH, &r, nullptr, nullptr, 0.0f, nullptr));
  CHECK(!std::memcmp(host(q2, got_q.size()).data(), got_q.data(), got_q.size() * 4) &&
        !std::memcmp(host(k2, got_k.size()).data(), got_k.data(), got_k.size() * 4));
  // a table of (p, p, p): the text path at p, bit for bit
  std::vector<int32_t> plain(kT * 3);
  for (uint32_t t = 0; t < kT; t++) plain[t * 3] = plain[t * 3 + 1] = plain[t * 3 + 2] = 7 + (int32_t) t;
  int32_t* dplain = dev(plain);
  const Q4xQkRun with = {dqf, dk, q, g, k, kT, 7, dplain}, without = {dqf, dk, q2, g, k2, kT, 7, nullptr};
  CHECK(q4x_qk_runs(&with, 1, kHeads, kKv, kH, &r, nullptr, nullptr, 0.0f, nullptr) &&
        q4x_qk_runs(&without, 1, kHeads, kKv, kH, &r, nullptr, nullptr, 0.0f, nullptr));
  CHECK(!std::memcmp(host(q, got_q.size()).data(), host(q2, got_q.size()).data(), got_q.size() * 4) &&
        !std::memcmp(host(k, got_k.size()).data(), host(k2, got_k.size()).data(), got_k.size() * 4));
  std::printf("  %s: the attention's q and k (and the fused cache write) each pair at its axis' position - the text "
              "path's bits there; (p, p, p) the text path's at p\n", what);
}

static void indexer(const Q4xRope& r) {
  std::vector<int32_t> pos(kT * 3);
  for (uint32_t t = 0; t < kT; t++) pos[t * 3] = 40 + (int32_t) t, pos[t * 3 + 1] = 900 + 5 * (int32_t) t, pos[t * 3 + 2] = 2 + (int32_t) t;
  const std::vector<float> x = rnds(kT * kIxH * kIx), w = rnds(kIx);
  float *dx = dev(x), *dw = dev(w), *q = zeros(kT * kIxH * kIx);
  const Q4xIxQRun run = {dx, q, kT, 11, dev(pos)};
  CHECK(q4x_ix_q_runs(&run, 1, kIxH, &r, dw, kEps, nullptr));
  const std::vector<float> got = host(q, kT * kIxH * kIx);
  std::vector<float> by[3];
  for (int a = 0; a < 3; a++) {
    by[a].resize(got.size());
    for (uint32_t t = 0; t < kT; t++) {
      CHECK(q4x_ix_q(dx + (size_t) t * kIxH * kIx, 1, kIxH, &r, dw, kEps, pos[t * 3 + a], q, nullptr));
      const std::vector<float> o = host(q, kIxH * kIx);
      std::memcpy(&by[a][(size_t) t * kIxH * kIx], o.data(), o.size() * 4);
    }
  }
  CHECK(!std::memcmp(got.data(), assemble(by, kT, kIxH, kIx, r).data(), got.size() * 4));

  // pooled keys: blocks 1 and 2 (cells 4 .. 11) at their first members' positions; the other members' never read
  constexpr uint32_t kN = 2 * kRatio, kRing = kRatio - 1 + 8;
  const std::vector<float> raw = rnds(kN * kIx);
  const int32_t first[2][3] = {{70, 4000, 9}, {72, 4006, 13}};
  auto pool = [&](const std::vector<int32_t>& tab) {
    float *ring = zeros(kRing * kIx), *pooled = zeros(4 * kIx);
    const Q4xIxPoolRun pr = {dev(raw), ring, pooled, kN, kRatio, nullptr, 0, dev(tab)};
    CHECK(q4x_ix_pool_runs(&pr, 1, kRatio, kRing, &r, dw, kEps, nullptr));
    return host(pooled + kIx, 2 * kIx);  // blocks 1 and 2
  };
  std::vector<int32_t> mixed(kN * 3, 1 << 20);  // members past the first: positions no rotation may read
  for (int b = 0; b < 2; b++)
    for (int a = 0; a < 3; a++) mixed[b * kRatio * 3 + a] = first[b][a];
  const std::vector<float> got_p = pool(mixed);
  std::vector<float> by_p[3];
  for (int a = 0; a < 3; a++) {  // every member of block b at (p, p, p), p its first member's a-axis position
    std::vector<int32_t> uni(kN * 3);
    for (uint32_t c = 0; c < kN; c++) uni[c * 3] = uni[c * 3 + 1] = uni[c * 3 + 2] = first[c / kRatio][a];
    by_p[a] = pool(uni);
  }
  CHECK(!std::memcmp(got_p.data(), assemble(by_p, 2, 1, kIx, r).data(), got_p.size() * 4));
  std::printf("  the QSA indexer's q at each pair's axis, its pooled keys at their block's first member's (the other "
              "members' positions never read): the bits\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_q4x_imrope_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_q4x_imrope_gpu] skipped: no GPU\n"), 77;
  Q4xRope plain, yarn;
  CHECK(q4x_rope(kRope, kRope / 2, kBase, 262144, 262144, Q4X_THETA_GGML, &plain) &&
        q4x_rope(kRope, kRope / 2, kBase, 262144, 4 * 262144, Q4X_THETA_GGML, &yarn));
  CHECK(mrope_imrope(kSections, kRope / 2, plain.axis) && mrope_imrope(kSections, kRope / 2, yarn.axis));
  qk(plain, "plain");
  qk(yarn, "YaRN x4");
  indexer(plain);
  std::printf("[test_q4x_imrope_gpu] ok\n");
  return 0;
}
