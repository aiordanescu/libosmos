// DeepSeek-V4.1 recur + 0.26.0 keep interaction and option/identity invariants:
// 1. Fail-fast refusals: orphan recur_cd / NAN / recur_cd_first without path, partial forward with recur.
// 2. Identity normalization: -0.0f and (cd == 0 && cd_first) produce the exact same identity as (+0.0f, !cd_first).
// 3. keep=16 whole-resident (fwd_moe_whole_small with side stream s2 + drop_shh on unadapted visits + fwd_moe_whole_large)
//    vs streamed (budget=0) vs probed (drop_shh=false, host-routed reference) at T=2: 0-ULP bit-exact logits & greedy
//    tokens across prompt + decode S=1, S=2, S=4; 0 picks on pruned experts; 0 waits after warm; save/load + cross-identity
//    refusal. Needs gfx1151, osmos-evo-1017, and v41-000060; 77 without them.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/ds4/forward.h"
#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
}
#include "test_model.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

#define CHECK_ERR(x, e)                                                                  \
  do {                                                                                   \
    if (!(x)) {                                                                          \
      std::fprintf(stderr, "%s:%d: check failed: %s (%s)\n", __FILE__, __LINE__, #x, e); \
      std::_Exit(1);                                                                     \
    }                                                                                    \
  } while (0)

namespace {

constexpr uint32_t kMaxTokens = 512, kMaxCtx = 1024, kPrompt = 64, kDecode = 6, kKeep = 16;
constexpr uint64_t kBudget = 24ull << 30;

void noop_probe(const char*, int, int, void*, uint64_t, bool, void*) {}

std::vector<int32_t> tokens(uint32_t n, uint32_t seed, uint32_t vocab) {
  std::vector<int32_t> t(n);
  for (uint32_t i = 0; i < n; i++) t[i] = (int32_t) ((seed + i * 2654435761u) % vocab);
  return t;
}

uint64_t waits(const Forward* f) {
  uint64_t n[2], ns[2];
  forward_waits(f, n, ns);
  return n[0] + n[1];
}

struct BufIO {
  std::vector<uint8_t>* buf;
  size_t off;
};
bool buf_sink(void* ctx, const void* data, size_t n) {
  auto* b = (BufIO*) ctx;
  const auto* p = (const uint8_t*) data;
  b->buf->insert(b->buf->end(), p, p + n);
  return true;
}
bool buf_src(void* ctx, void* data, size_t n) {
  auto* b = (BufIO*) ctx;
  if (b->off + n > b->buf->size()) return false;
  std::memcpy(data, b->buf->data() + b->off, n);
  b->off += n;
  return true;
}

struct Trace {
  std::vector<int32_t> ids;
  std::vector<float> logits;
  std::vector<uint8_t> saved;
};

// prompt 4 sequences, then decode S=1 (s2), S=2 (s2), and S=4 (serial) to exercise every shared_on / whole path
Trace run_trace(Forward* f, uint32_t vocab, bool check_whole, char* err) {
  Trace tr;
  const uint32_t V = vocab;
  Seq* s[4];
  for (int i = 0; i < 4; i++) {
    s[i] = seq_create(f, err);
    CHECK(s[i]);
    const auto p = tokens(kPrompt, 101u + i * 7919u, V);
    CHECK(seq_prompt(s[i], kPrompt));
    std::vector<Seq*> ss(kPrompt, s[i]);
    osmos_clear(err);
    CHECK_ERR(forward_batch(f, ss.data(), p.data(), kPrompt, err), err);
    int32_t y = -1;
    CHECK_ERR(forward_greedy(f, kPrompt - 1, 1, &y, err), err);
    tr.ids.push_back(y);
  }
  if (check_whole) CHECK(forward_whole(f));
  const uint64_t w0 = waits(f);
  // S=1 decode (exercises whole_small side stream s2 + drop_shh on unadapted layers)
  for (uint32_t k = 0; k < kDecode; k++) {
    int32_t y = tr.ids[0];
    CHECK(forward_step(f, s[0], y, err));
    CHECK(forward_greedy(f, 0, 1, &y, err));
    tr.ids[0] = y;
    tr.ids.push_back(y);
  }
  // S=2 decode (exercises whole_small side stream s2 at n=2)
  for (uint32_t k = 0; k < kDecode; k++) {
    Seq* bs[2] = {s[1], s[2]};
    int32_t ys[2] = {tr.ids[1], tr.ids[2]}, next[2] = {-1, -1};
    CHECK(forward_batch(f, bs, ys, 2, err));
    CHECK(forward_greedy(f, 0, 2, next, err));
    tr.ids[1] = next[0], tr.ids[2] = next[1];
    tr.ids.push_back(next[0]), tr.ids.push_back(next[1]);
  }
  // S=4 decode (exercises whole_small serial shared_on at n=4) + snapshot full last logits
  for (uint32_t k = 0; k < kDecode; k++) {
    int32_t ys[4] = {tr.ids[0], tr.ids[1], tr.ids[2], tr.ids[3]}, next[4] = {-1, -1, -1, -1};
    CHECK(forward_batch(f, s, ys, 4, err));
    CHECK(forward_greedy(f, 0, 4, next, err));
    for (int i = 0; i < 4; i++) tr.ids[i] = next[i], tr.ids.push_back(next[i]);
  }
  tr.logits.resize(4 * (size_t) V);
  CHECK(hipDeviceSynchronize() == hipSuccess &&
        hipMemcpy(tr.logits.data(), forward_logits(f), tr.logits.size() * sizeof(float), hipMemcpyDeviceToHost) ==
            hipSuccess);
  if (check_whole) CHECK(waits(f) == w0);
  // verify save/load round-trip on s[0]
  std::vector<uint8_t> saved;
  BufIO out = {&saved, 0};
  CHECK(seq_save_to(s[0], buf_sink, &out, err) && saved.size() == seq_state_bytes(s[0]));
  Seq* s_copy = seq_create(f, err);
  CHECK(s_copy);
  BufIO in = {&saved, 0};
  CHECK(seq_load_from(s_copy, saved.size(), buf_src, &in, err));
  int32_t y_a = -1, y_b = -1;
  CHECK(forward_step(f, s[0], tr.ids[0], err) && forward_greedy(f, 0, 1, &y_a, err));
  CHECK(forward_step(f, s_copy, tr.ids[0], err) && forward_greedy(f, 0, 1, &y_b, err));
  CHECK(y_a == y_b);
  tr.saved = std::move(saved);
  seq_destroy(s_copy);
  for (int i = 0; i < 4; i++) seq_destroy(s[i]);
  return tr;
}

bool refused(const Weights* w, ForwardOptions o, const char* what, const char* want) {
  char err[OSMOS_ERR] = "";
  Forward* f = forward_create_with(w, &o, err);
  if (f) return forward_destroy(f), false;
  std::printf("  refused (%s): %s\n", what, err);
  return std::strstr(err, want) != nullptr;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_recur_keep_gpu] start\n");
  int ndev = 0;
  char mpath[512];
  const TestModel which = test_model(mpath, sizeof mpath);
  const char* env_r = std::getenv("OSMOS_TEST_RECUR_R5A");
  const std::string rpath =
      env_r ? env_r : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/Models/looped-dsv41/checkpoints/v41-000060";
  if (which == TestModel::kNone || hipGetDeviceCount(&ndev) != hipSuccess || !ndev ||
      access((rpath + "/loop.json").c_str(), R_OK)) {
    std::printf("[test_recur_keep_gpu] skipped: no GPU, model, or v41-000060\n");
    return 77;
  }
  char err[OSMOS_ERR] = "";
  Gguf *g = nullptr, *eg = nullptr;
  Weights* w = test_weights(mpath, which, &g, &eg);
  CHECK(w);
  const uint32_t L = (uint32_t) w->geo.n_layers, E = (uint32_t) w->geo.n_experts, V = (uint32_t) w->geo.n_vocab;
  std::vector<uint64_t> picks((size_t) L * E);
  for (uint32_t l = 0; l < L; l++)
    for (uint32_t e = 0; e < E; e++) picks[(size_t) l * E + e] = E - e;

  auto base_opts = [&](uint64_t budget, RecurOptions ro) {
    ForwardOptions o = {};
    o.n_layers = (int) L, o.max_ctx = kMaxCtx, o.budget = budget, o.picks = picks.data();
    o.max_tokens = kMaxTokens, o.lane = true, o.kv_tokens = kMaxCtx * 8, o.keep = kKeep, o.recur = ro;
    return o;
  };

  // 1. Fail-fast refusals: orphan cd / NAN / cd_first without adapter, partial forward
  CHECK(refused(w, base_opts(0, {nullptr, 0, 0.3f, false}), "orphan cd", "adapter"));
  CHECK(refused(w, base_opts(0, {nullptr, 0, NAN, false}), "orphan NAN cd", "adapter"));
  CHECK(refused(w, base_opts(0, {nullptr, 0, 0.0f, true}), "orphan cd_first", "adapter"));
  CHECK(refused(w, base_opts(0, {rpath.c_str(), 2, NAN, false}), "NAN cd", "finite"));
  {
    ForwardOptions part = base_opts(0, {rpath.c_str(), 2, 0.0f, false});
    part.n_layers = (int) L - 1;
    CHECK(refused(w, part, "partial forward", "every layer"));
  }

  // 2. Identity normalization: -0.0f and (cd == 0 && cd_first) == (+0.0f, !cd_first)
  const ForwardOptions o_pos0 = base_opts(0, {rpath.c_str(), 2, +0.0f, false});
  Forward* f_pos0 = forward_create_with(w, &o_pos0, err);
  CHECK(f_pos0);
  const uint64_t id_pos0 = forward_identity(f_pos0);
  forward_destroy(f_pos0);
  const ForwardOptions o_neg0 = base_opts(0, {rpath.c_str(), 2, -0.0f, false});
  Forward* f_neg0 = forward_create_with(w, &o_neg0, err);
  CHECK(f_neg0 && forward_identity(f_neg0) == id_pos0);
  forward_destroy(f_neg0);
  const ForwardOptions o_cd0_first = base_opts(0, {rpath.c_str(), 2, 0.0f, true});
  Forward* f_cd0_first = forward_create_with(w, &o_cd0_first, err);
  CHECK(f_cd0_first && forward_identity(f_cd0_first) == id_pos0);
  forward_destroy(f_cd0_first);
  const ForwardOptions o_cd = base_opts(0, {rpath.c_str(), 2, 0.3f, false});
  Forward* f_cd = forward_create_with(w, &o_cd, err);
  CHECK(f_cd && forward_identity(f_cd) != id_pos0);
  forward_destroy(f_cd);
  std::printf("  identity normalized for -0.0f and cd==0 with cd_first (%016llx)\n", (unsigned long long) id_pos0);

  // 3. keep=16 + T=2: whole-resident (s2 + drop_shh) vs streamed vs probed (drop_shh=false, no whole fast path)
  const ForwardOptions o_whole = base_opts(kBudget, {rpath.c_str(), 2, 0.0f, false});
  Forward* f_whole = forward_create_with(w, &o_whole, err);
  CHECK(f_whole);
  const Trace t_whole = run_trace(f_whole, V, true, err);
  const uint64_t* pk = forward_picks(f_whole);
  for (uint32_t l = 0; l < L; l++)
    for (uint32_t e = kKeep; e < E; e++) CHECK(pk[(size_t) l * E + e] == 0);
  forward_destroy(f_whole);
  std::printf("  whole (keep=%u, T=2, s2 + drop_shh) trace ok\n", kKeep);

  const ForwardOptions o_stream = base_opts(0, {rpath.c_str(), 2, 0.0f, false});
  Forward* f_stream = forward_create_with(w, &o_stream, err);
  CHECK(f_stream && !forward_whole(f_stream));
  const Trace t_stream = run_trace(f_stream, V, false, err);
  forward_destroy(f_stream);
  std::printf("  streamed (keep=%u, T=2) trace ok\n", kKeep);

  Forward* f_ref = forward_create_with(w, &o_whole, err);
  CHECK(f_ref);
  forward_probe(f_ref, noop_probe, nullptr);  // forces drop_shh=false and host-routed reference path
  const Trace t_ref = run_trace(f_ref, V, false, err);
  forward_destroy(f_ref);
  std::printf("  probed reference (keep=%u, T=2, drop_shh=false) trace ok\n", kKeep);

  CHECK(t_whole.ids == t_stream.ids && t_whole.ids == t_ref.ids);
  CHECK(std::memcmp(t_whole.logits.data(), t_stream.logits.data(), t_whole.logits.size() * sizeof(float)) == 0);
  CHECK(std::memcmp(t_whole.logits.data(), t_ref.logits.data(), t_whole.logits.size() * sizeof(float)) == 0);
  // cross-identity refusal: state saved from cd=0 must not load into cd=0.3
  {
    Forward* f_other = forward_create_with(w, &o_cd, err);
    CHECK(f_other);
    Seq* s_other = seq_create(f_other, err);
    CHECK(s_other);
    BufIO in = {(std::vector<uint8_t>*) &t_whole.saved, 0};
    osmos_clear(err);
    CHECK(!seq_load_from(s_other, t_whole.saved.size(), buf_src, &in, err) && err[0]);
    seq_destroy(s_other);
    forward_destroy(f_other);
  }
  std::printf("  keep=%u + T=2: whole (s2 + drop_shh) == streamed == probed reference (0-ULP bit-exact, 0 pruned picks)\n",
              kKeep);

  weights_destroy(w), gguf_destroy(eg), gguf_destroy(g);
  std::printf("[test_recur_keep_gpu] ok\n");
  return 0;
}
