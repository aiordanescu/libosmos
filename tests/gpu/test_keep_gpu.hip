// a pruned build (ForwardOptions' keep, DESIGN.md "0.26.0: the pruner"): each layer's keep most-picked experts the
// router's alone. refused before anything is built: keep without picks, under the experts a token takes, past a
// layer's. a build of kKeep a layer (picks that rank expert e of every layer by its id: the first kKeep kept) holds
// every live expert whole at a budget far under the model's, reads nothing past its warm start, and its router never
// picks a pruned one - a prompt's and a decode's picks all on live experts. needs a gfx1151 and a model
// (test_model.h); skipped (77) without them.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
#include "osmos/ds4/forward.h"
}
#include "test_model.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t kMaxTokens = 2048, kMaxCtx = 4096, kPrompt = 512, kDecode = 16, kS = 8;
constexpr uint32_t kKeep = 16;          // a layer's: ~1/24 of DeepSeek's 384 - whole at kBudget
constexpr uint64_t kBudget = 24ull << 30; // the dense weights (~7 GB) and 40 layers x 16 experts (~6 GB) with room

static std::vector<int32_t> tokens(uint32_t n, uint32_t seed, uint32_t vocab) {
  std::vector<int32_t> t(n);
  for (uint32_t i = 0; i < n; i++) t[i] = (int32_t) ((seed + i * 2654435761u) % vocab);
  return t;
}

static void prompt(Forward* f, Seq* s, const std::vector<int32_t>& p, char* err) {
  CHECK(seq_prompt(s, (uint32_t) p.size()));
  std::vector<Seq*> ss(p.size(), s);
  osmos_clear(err);
  if (!forward_batch(f, ss.data(), p.data(), (uint32_t) p.size(), err)) std::fprintf(stderr, "  forward_batch: %s\n", err);
  CHECK(err[0] == 0);
}

static uint64_t waits(const Forward* f) {
  uint64_t n[2], ns[2];
  forward_waits(f, n, ns);
  return n[0] + n[1];
}

static bool refused(const Weights* w, ForwardOptions o, const char* what) {
  char err[OSMOS_ERR] = "";
  Forward* f = forward_create_with(w, &o, err);
  if (f) return forward_destroy(f), false;
  std::printf("  refused, %s: %s\n", what, err);
  return err[0] != 0;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_keep_gpu] start\n");
  char path[512];
  const TestModel which = test_model(path, sizeof path);
  int ndev = 0;
  if (which == TestModel::kNone || hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_keep_gpu] skipped: no model or no GPU\n");
    return 77;
  }
  Gguf *g = nullptr, *eg = nullptr;
  Weights* w = test_weights(path, which, &g, &eg);
  CHECK(w);
  const uint32_t L = (uint32_t) w->geo.n_layers, E = (uint32_t) w->geo.n_experts, K = (uint32_t) w->geo.n_used;
  std::vector<uint64_t> picks((size_t) L * E);
  for (uint32_t l = 0; l < L; l++)
    for (uint32_t e = 0; e < E; e++) picks[(size_t) l * E + e] = E - e; // expert e's rank its id: 0 .. kKeep - 1 kept

  ForwardOptions o = {(int) L, kMaxCtx, kBudget, picks.data(), kMaxTokens};
  o.lane = true;
  o.kv_tokens = kMaxCtx * (2 * kS + 1); // the shared KV pool: every sequence's whole context
  {
    ForwardOptions bad = o;
    bad.keep = kKeep, bad.picks = nullptr;
    CHECK(refused(w, bad, "no picks"));
    bad = o, bad.keep = K - 1;
    CHECK(refused(w, bad, "under the experts a token takes"));
    bad = o, bad.keep = E + 1;
    CHECK(refused(w, bad, "past a layer's experts"));
  }

  char err[OSMOS_ERR] = "";
  o.keep = kKeep;
  Forward* f = forward_create_with(w, &o, err);
  if (!f) std::fprintf(stderr, "  forward_create_with: %s\n", err);
  CHECK(f);
  CHECK(forward_keep(f) == kKeep);
  const uint32_t V = (uint32_t) w->geo.n_vocab;
  Seq* s = seq_create(f, err);
  CHECK(s);
  prompt(f, s, tokens(kPrompt, 1017, V), err);
  CHECK(forward_whole(f)); // every live expert in memory after the warm start: nothing left to read
  const uint64_t w0 = waits(f);
  int32_t t = 0;
  CHECK(forward_greedy(f, kPrompt - 1, 1, &t, err));
  for (uint32_t i = 0; i < kDecode; i++) {
    CHECK(forward_step(f, s, t, err));
    CHECK(forward_greedy(f, 0, 1, &t, err));
  }
  CHECK(waits(f) == w0);
  // batch invariance whole and pruned (0.26.0: osmos-evo-1017-fast's decode_bench found S=4 and drafted apart from
  // S=1): kS sequences each stepped alone, then twins of them stepped in one batch - every row's logits the same bits
  {
    std::vector<Seq*> one(kS), many(kS);
    std::vector<int32_t> next(kS);
    std::vector<std::vector<float>> alone(kS, std::vector<float>(V));
    std::vector<float> lg((size_t) kS * V);
    for (uint32_t i = 0; i < kS; i++) {
      one[i] = seq_create(f, err), many[i] = seq_create(f, err);
      CHECK(one[i] && many[i]);
      const std::vector<int32_t> p = tokens(kPrompt / 4, 77 + 13 * i, V);
      prompt(f, one[i], p, err), prompt(f, many[i], p, err);
      CHECK(forward_greedy(f, kPrompt / 4 - 1, 1, &next[i], err));
    }
    for (uint32_t i = 0; i < kS; i++) {
      CHECK(forward_step(f, one[i], next[i], err) && hipDeviceSynchronize() == hipSuccess);
      CHECK(hipMemcpy(alone[i].data(), forward_logits(f), V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    }
    CHECK(forward_batch(f, many.data(), next.data(), kS, err) && hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(lg.data(), forward_logits(f), lg.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    uint32_t same = 0;
    for (uint32_t i = 0; i < kS; i++) same += !std::memcmp(alone[i].data(), lg.data() + (size_t) i * V, V * 4);
    std::printf("  %u sequences alone and in one batch: %u of %u rows the same bits\n", kS, same, kS);
    CHECK(same == kS);
    for (uint32_t i = 0; i < kS; i++) seq_destroy(one[i]), seq_destroy(many[i]);
  }
  const uint64_t* got = forward_picks(f);
  uint64_t live = 0, dead = 0;
  for (uint32_t l = 0; l < L; l++)
    for (uint32_t e = 0; e < E; e++) (e < kKeep ? live : dead) += got[(size_t) l * E + e];
  std::printf("  keep %u of %u a layer: whole, %llu picks on live experts, %llu on pruned ones, %llu reads waited\n",
              kKeep, E, (unsigned long long) live, (unsigned long long) dead, (unsigned long long) (waits(f) - w0));
  CHECK(dead == 0 && live > 0);
  seq_destroy(s);
  forward_destroy(f);
  weights_destroy(w);
  gguf_destroy(g), gguf_destroy(eg);
  std::printf("[test_keep_gpu] ok\n");
  return 0;
}
