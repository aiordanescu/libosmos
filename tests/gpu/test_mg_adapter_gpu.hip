// Muse-Glimmer residual-direction adapter GPU parity test (with MG_MODEL and MG_ADAPTER, or skipped):
// at strength 1 nothing is left of the direction in the residual after any layer, a prompt whole and in pieces gives
// bit-exact logits, and runtime strength/layer overrides produce distinct identities.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/mg/forward.h"
#include "osmos/model/adapter.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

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

static Run run(const MgWeights* w, const OsmosAdapter* ad, OsmosAdapterOverride ov, const float* r,
               const std::vector<int32_t>& ids, uint32_t piece) {
  char err[OSMOS_ERR] = "";
  MgOptions o{};
  o.max_tokens = 256, o.max_ctx = 4096, o.logit_rows = 1, o.adapter = ad, o.adapter_ov = ov;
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
  const char *model = std::getenv("MG_MODEL"), *file = std::getenv("MG_ADAPTER");
  if (!model || !file) return std::printf("no MG_MODEL and MG_ADAPTER: skipped\n"), 77;
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(model, err);
  CHECK(g);
  MgWeights* w = mg_weights_create(g, err);
  CHECK(w);
  const GgufTensor *an[MG_MAX_LAYERS], *fn[MG_MAX_LAYERS];
  for (int l = 0; l < w->geo.n_layers; l++) an[l] = w->layer[l].attn_post_norm, fn[l] = w->layer[l].ffn_post_norm;
  const OsmosAdapterPostNorms norms = {g, an, fn};
  OsmosAdapter* ad = osmos_adapter_open(file, "muse-glimmer", w->geo.n_embd, w->geo.n_layers, &norms, err);
  if (!ad) std::fprintf(stderr, "%s\n", err);
  CHECK(ad);
  const float* r0 = ad->rows + (size_t) ad->embed_block * (size_t) ad->rank * (size_t) ad->n_embd;
  std::vector<int32_t> ids(96);
  for (size_t i = 0; i < ids.size(); i++) ids[i] = (int32_t) (1000 + (i * 7919) % 90000);
  const uint32_t whole = (uint32_t) ids.size();
  const OsmosAdapterOverride none = {0, 0, nullptr};

  const Run stock = run(w, nullptr, none, r0, ids, whole);
  const Run with = run(w, ad, none, r0, ids, whole);
  const Run pieces = run(w, ad, none, r0, ids, 7);
  const Run rows = run(w, ad, none, r0, ids, 1);
  CHECK(with.logits == pieces.logits && with.logits == rows.logits);
  CHECK(with.logits != stock.logits && with.identity != stock.identity);
  CHECK(with.identity == pieces.identity);

  const OsmosAdapterOverride ov1 = {1.0f, 0, nullptr};
  const Run once = run(w, ad, ov1, r0, ids, whole);
  const OsmosAdapterOverride ov_other = {ad->strength == 1.35f ? 0.75f : 1.35f, 0, nullptr};
  const Run other = run(w, ad, ov_other, r0, ids, whole);
  std::printf("  residual along direction (worst row/layer): stock %.3g, file %.3g, strength 1 %.3g\n", stock.along,
              with.along, once.along);
  CHECK(once.along < 1e-5 && stock.along > 100 * once.along);
  CHECK(other.identity != with.identity && other.logits != with.logits);

  osmos_adapter_destroy(ad);
  mg_weights_destroy(w);
  gguf_destroy(g);
  std::printf("[test_mg_adapter_gpu] passed\n");
  return 0;
}
