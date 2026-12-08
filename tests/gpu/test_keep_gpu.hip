// a pruned build (ForwardOptions' keep, DESIGN.md "0.26.0: the pruner"): each layer's keep most-picked experts the
// router's alone. refused before anything is built: keep without picks, under the experts a token takes, past a
// layer's. a build of kKeep a layer (picks that rank expert e of every layer by its id: the first kKeep kept) holds
// every live expert whole at a budget far under the model's, reads nothing past its warm start, and its router never
// picks a pruned one - a prompt's and a decode's picks all on live experts. its mask taken off (a mutation), a step
// is refused: the whole build's by the GPU's fault flag, a streamed one's by the membrane. needs a gfx1151 and a model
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
extern "C" {
#include "../../src/ds4/ds4_impl.h"  // (last: after HIP's headers) - a router's bias, for the mask's mutation
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t kMaxTokens = 2048, kMaxCtx = 4096, kPrompt = 512, kDecode = 16, kS = 8;
constexpr uint32_t kKeep = 16;          // a layer's: ~1/24 of DeepSeek's 384 - whole at kBudget
constexpr float kOutranks = 1e6f;         // the mutation's bias: past any live expert's score + bias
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

struct BufIO {
  std::vector<uint8_t>* buf;
  size_t off;
};
static bool buf_sink(void* ctx, const void* data, size_t n) {
  auto* b = (BufIO*) ctx;
  const auto* p = (const uint8_t*) data;
  b->buf->insert(b->buf->end(), p, p + n);
  return true;
}
static bool buf_src(void* ctx, void* data, size_t n) {
  auto* b = (BufIO*) ctx;
  if (b->off + n > b->buf->size()) return false;
  std::memcpy(data, b->buf->data() + b->off, n);
  b->off += n;
  return true;
}

// the mutation: pruned expert kKeep's router bias in every layer set to `v` (finite: the mask gone - it outranks every
// live expert; -INFINITY: the mask back), as fwd_keep_routers writes it
static void bias_all(Forward* f, uint32_t e, float v) {
  const uint32_t E = (uint32_t) f->g->n_experts;
  for (int l = 0; l < f->n_layers; l++)
    CHECK(hipMemcpy((float*) fwd_dev(f, f->w->layer[l].router_bias) + e, &v, sizeof v, hipMemcpyHostToDevice) ==
          hipSuccess);
}

// a step past the mask refused, the refusal `why` (the whole build's step: the GPU's fault flag; a streamed one's: the
// membrane) - a decode on s, then a prompt on a fresh sequence
static void unmasked(Forward* f, Seq* s, const std::vector<int32_t>& p, int32_t t, const char* why, char* err) {
  osmos_clear(err);
  CHECK(!forward_step(f, s, t, err) && std::strstr(err, why));
  std::printf("  mask removed, a decode refused: %s\n", err);
  Seq* x = seq_create(f, err);
  CHECK(x && seq_prompt(x, (uint32_t) p.size()));
  std::vector<Seq*> xs(p.size(), x);
  osmos_clear(err);
  CHECK(!forward_batch(f, xs.data(), p.data(), (uint32_t) p.size(), err) && std::strstr(err, why));
  std::printf("  mask removed, a prompt refused: %s\n", err);
  seq_destroy(x);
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
  const std::vector<int32_t> p0 = tokens(kPrompt, 1017, V);
  prompt(f, s, p0, err);
  CHECK(forward_whole(f)); // every live expert in memory after the warm start: nothing left to read
  const uint64_t w0 = waits(f);
  std::vector<float> p_whole(V), d_whole(V);
  CHECK(hipDeviceSynchronize() == hipSuccess &&
        hipMemcpy(p_whole.data(), forward_logits(f) + (size_t) (kPrompt - 1) * V, V * 4, hipMemcpyDeviceToHost) ==
            hipSuccess);
  int32_t t = 0, t0 = 0;
  CHECK(forward_greedy(f, kPrompt - 1, 1, &t, err));
  t0 = t;
  std::vector<int32_t> dec_toks(kDecode);
  for (uint32_t i = 0; i < kDecode; i++) {
    dec_toks[i] = t;
    CHECK(forward_step(f, s, t, err));
    CHECK(forward_greedy(f, 0, 1, &t, err));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess &&
        hipMemcpy(d_whole.data(), forward_logits(f), V * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(waits(f) == w0);
  // save s's state so we verify identity isolation across keep counts and picks below
  const uint64_t id_keep = forward_identity(f);
  std::vector<uint8_t> saved;
  BufIO bio = {&saved, 0};
  CHECK(seq_state_bytes(s) > 0 && seq_save_to(s, buf_sink, &bio, err) && saved.size() == seq_state_bytes(s));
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
  // mutation (fail closed): the mask taken off pruned expert kKeep - the whole build's GPU-routed decode and prompt
  // refuse the step (its fault flag), then the mask back and a fresh sequence's prompt the same bits as before
  {
    bias_all(f, kKeep, kOutranks);
    unmasked(f, s, p0, t, "a pruned expert asked for", err);
    bias_all(f, kKeep, -INFINITY);
    Seq* r = seq_create(f, err);
    CHECK(r);
    prompt(f, r, p0, err);
    std::vector<float> p_again(V);
    CHECK(hipDeviceSynchronize() == hipSuccess &&
          hipMemcpy(p_again.data(), forward_logits(f) + (size_t) (kPrompt - 1) * V, V * 4, hipMemcpyDeviceToHost) ==
              hipSuccess);
    CHECK(std::memcmp(p_whole.data(), p_again.data(), V * 4) == 0);
    std::printf("  mask back: a fresh prompt the same bits as before the mutation\n");
    seq_destroy(r);
  }
  seq_destroy(s);
  forward_destroy(f);

  // bit-exact parity: whole GPU-routed path vs streamed host-routed path (budget 0 -> not whole) at the same keep,
  // plus forward_identity equality at same (keep, picks) and inequality + seq_load_from refusal on different keep/picks
  {
    ForwardOptions os = o;
    os.budget = 0, os.kv_tokens = kMaxCtx;
    Forward* fs = forward_create_with(w, &os, err);
    CHECK(fs && forward_identity(fs) == id_keep);
    Seq* ss = seq_create(fs, err);
    CHECK(ss);
    prompt(fs, ss, p0, err);
    CHECK(!forward_whole(fs));
    std::vector<float> p_str(V), d_str(V);
    CHECK(hipDeviceSynchronize() == hipSuccess &&
          hipMemcpy(p_str.data(), forward_logits(fs) + (size_t) (kPrompt - 1) * V, V * 4, hipMemcpyDeviceToHost) ==
              hipSuccess);
    CHECK(std::memcmp(p_whole.data(), p_str.data(), V * 4) == 0);
    int32_t ts = 0;
    CHECK(forward_greedy(fs, kPrompt - 1, 1, &ts, err) && ts == t0);
    for (uint32_t i = 0; i < kDecode; i++) {
      CHECK(forward_step(fs, ss, dec_toks[i], err));
      CHECK(forward_greedy(fs, 0, 1, &ts, err));
    }
    CHECK(hipDeviceSynchronize() == hipSuccess &&
          hipMemcpy(d_str.data(), forward_logits(fs), V * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(d_whole.data(), d_str.data(), V * 4) == 0);
    std::printf("  whole (GPU-routed) vs streamed (host-routed) at keep %u: prompt + %u decode steps bit-exact\n",
                kKeep, kDecode);
    // the same mutation on the streamed build: the membrane refuses the pruned expert
    bias_all(fs, kKeep, kOutranks);
    unmasked(fs, ss, p0, ts, "a pruned expert (unit", err);
    seq_destroy(ss), forward_destroy(fs);

    // identity differs for unpruned, for keep+1, and for different picks at same keep; seq_load_from refuses each
    auto check_refused_load = [&](Forward* fx) {
      CHECK(fx && forward_identity(fx) != id_keep);
      Seq* sx = seq_create(fx, err);
      CHECK(sx);
      BufIO r = {&saved, 0};
      err[0] = 0;
      CHECK(!seq_load_from(sx, saved.size(), buf_src, &r, err) && err[0]);
      seq_destroy(sx), forward_destroy(fx);
    };
    ForwardOptions ou = os;
    ou.keep = 0;
    check_refused_load(forward_create_with(w, &ou, err));

    ForwardOptions ok2 = os;
    ok2.keep = kKeep + 1;
    check_refused_load(forward_create_with(w, &ok2, err));

    std::vector<uint64_t> picks2 = picks;
    picks2[0] = 0, picks2[kKeep] = E + 1; // swaps one expert in layer 0 at the same keep count
    ForwardOptions op2 = os;
    op2.picks = picks2.data();
    check_refused_load(forward_create_with(w, &op2, err));
    std::printf("  identity: differs across unpruned / keep+1 / swapped picks, seq_load_from refuses each\n");
  }
  weights_destroy(w);
  gguf_destroy(g), gguf_destroy(eg);
  std::printf("[test_keep_gpu] ok\n");
  return 0;
}
