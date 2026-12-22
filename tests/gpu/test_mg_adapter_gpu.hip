// the residual-direction adapter on the GPU: mg_project against the host's own sum and the same bits in any batch, then
// - with MG_MODEL and MG_ADAPTER, or skipped - the model with it: at strength 1 nothing is left of the direction in the
// residual after any layer, a prompt whole and in pieces gives the same bits, and its identity is not the stock one's.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/fq4.h"
#include "osmos/mg/adapter.h"
#include "osmos/mg/forward.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static float noise() { return (float) std::rand() / (float) RAND_MAX * 2.0f - 1.0f; }

static void project(std::vector<float>& y, const float* du, float s, uint32_t n, uint32_t cols) {
  float* dy = nullptr;
  CHECK(hipMalloc(&dy, y.size() * 4) == hipSuccess);
  CHECK(hipMemcpy(dy, y.data(), y.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(mg_project(dy, du, s, n, cols, nullptr) && hipDeviceSynchronize() == hipSuccess);
  CHECK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost) == hipSuccess && hipFree(dy) == hipSuccess);
}

static void test_project() {
  for (const uint32_t cols : {256u, 6656u, 7168u}) {
    const uint32_t n = 37;
    std::vector<float> u(cols), y((size_t) n * cols);
    double uu = 0;
    for (float& v : u) v = noise(), uu += (double) v * v;
    for (float& v : u) v = (float) (v / std::sqrt(uu));
    for (float& v : y) v = 10.0f * noise();
    float* du = nullptr;
    CHECK(hipMalloc(&du, cols * 4) == hipSuccess);
    CHECK(hipMemcpy(du, u.data(), cols * 4, hipMemcpyHostToDevice) == hipSuccess);
    std::vector<float> got = y;
    project(got, du, 1.1f, n, cols);
    for (uint32_t t = 0; t < n; t++) {
      double dot = 0;
      for (uint32_t i = 0; i < cols; i++) dot += (double) u[i] * y[(size_t) t * cols + i];
      for (uint32_t i = 0; i < cols; i++)
        CHECK(std::fabs(y[(size_t) t * cols + i] - (double) 1.1f * dot * u[i] - got[(size_t) t * cols + i]) < 1e-5);
      std::vector<float> one(y.begin() + (size_t) t * cols, y.begin() + (size_t) (t + 1) * cols);
      project(one, du, 1.1f, 1, cols);
      CHECK(!std::memcmp(one.data(), got.data() + (size_t) t * cols, cols * 4));
    }
    CHECK(!mg_project(nullptr, du, 1.0f, 1, cols, nullptr) && !mg_project(du, nullptr, 1.0f, 1, cols, nullptr));
    CHECK(!mg_project(du, du, NAN, 1, cols, nullptr) && !mg_project(du, du, 1.0f, 1, cols - 1, nullptr));
    CHECK(!mg_project(du, du, 1.0f, 1, 7424u, nullptr) && mg_project(du, du, 1.0f, 0, cols, nullptr));
    CHECK(hipFree(du) == hipSuccess);
  }
  std::printf("  mg_project: the host's sum, one row's bits those of 37\n");
}

struct Along {
  const float* r;
  double worst;
  int layers;
};

static void along(void* arg, int, const float* dev_h, uint32_t n, uint32_t dim) {
  auto* a = (Along*) arg;
  std::vector<float> h((size_t) n * dim);
  CHECK(hipMemcpy(h.data(), dev_h, h.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t t = 0; t < n; t++) {
    double dot = 0, hh = 0;
    for (uint32_t i = 0; i < dim; i++) {
      const double v = h[(size_t) t * dim + i];
      dot += v * a->r[i], hh += v * v;
    }
    a->worst = std::fmax(a->worst, std::fabs(dot) / std::sqrt(hh));
  }
  a->layers++;
}

struct Run {
  uint64_t identity;
  double along;
  std::vector<float> logits;
};

static Run run(const MgWeights* w, const MgAdapter* ad, const float* r, const std::vector<int32_t>& ids, uint32_t piece) {
  char err[OSMOS_ERR] = "";
  MgOptions o{};
  o.max_tokens = 256, o.max_ctx = 4096, o.logit_rows = 1, o.adapter = ad;
  MgForward* f = mg_forward_create(w, &o, err);
  if (!f) std::fprintf(stderr, "%s\n", err);
  CHECK(f);
  MgSeq* s = mg_seq_create(f, err);
  CHECK(s);
  Along a = {r, 0.0, 0};
  if (piece == ids.size()) mg_forward_tap(f, along, &a);
  for (uint32_t at = 0; at < ids.size(); at += piece) {
    const uint32_t n = std::min<uint32_t>(piece, (uint32_t) ids.size() - at);
    CHECK(mg_step(f, s, ids.data() + at, n, 1, err));
  }
  CHECK(piece != ids.size() || a.layers == w->geo.n_layers);
  Run out = {mg_identity(f), a.worst, std::vector<float>(mg_logits(f), mg_logits(f) + w->geo.n_vocab)};
  mg_seq_destroy(s);
  mg_forward_destroy(f);
  return out;
}

int main() {
  std::printf("[test_mg_adapter_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return std::printf("no GPU, skipped\n"), 77;
  test_project();
  const char *model = std::getenv("MG_MODEL"), *file = std::getenv("MG_ADAPTER");
  if (!model || !file) return std::printf("no MG_MODEL and MG_ADAPTER: the model's part skipped\n"), 77;
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(model, err), *ag = gguf_create(file, err);
  CHECK(g && ag);
  MgWeights* w = mg_weights_create(g, err);
  CHECK(w);
  MgAdapter* ad = mg_adapter_create(ag, w, err);
  if (!ad) std::fprintf(stderr, "%s\n", err);
  CHECK(ad);
  std::vector<int32_t> ids(96);
  for (size_t i = 0; i < ids.size(); i++) ids[i] = (int32_t) (1000 + (i * 7919) % 90000);
  const uint32_t whole = (uint32_t) ids.size();

  const Run stock = run(w, nullptr, ad->rows, ids, whole), with = run(w, ad, ad->rows, ids, whole);
  const Run pieces = run(w, ad, ad->rows, ids, 7), rows = run(w, ad, ad->rows, ids, 1);
  CHECK(with.logits == pieces.logits && with.logits == rows.logits);
  CHECK(with.logits != stock.logits && with.identity != stock.identity);
  CHECK(with.identity == pieces.identity);
  ad->strength = 1.0f;
  const Run once = run(w, ad, ad->rows, ids, whole);
  std::printf("  the residual's part along the direction, worst row of any layer: stock %.3g, strength 1.1 %.3g, 1 %.3g\n",
              stock.along, with.along, once.along);
  CHECK(once.along < 1e-5 && stock.along > 100 * once.along && once.identity != with.identity);
  mg_adapter_destroy(ad);
  mg_weights_destroy(w);
  gguf_destroy(ag);
  gguf_destroy(g);
  std::printf("[test_mg_adapter_gpu] passed\n");
  return 0;
}
