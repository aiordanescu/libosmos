// a step's hc-mixed taps (Q4X_DF_FEATURE_HC_MIXED, q4x_tap_mixed): for taps 19, 23, 27, 31, 35 - Qwen4-35B-A3B's
// DFlash2 drafter's (RadixArk's target_layer_ids) - the hc-mixed attention input of layers 20, 24, 28, 32, 36: b.mixed
// right after each one's hc_attn mix (sglang's qwen4_exp.py _prepare_attn_stage, gufo's target_feature hc_mixed).
// three sequences in one step - 1,500, 1,400 and 300 tokens, 3,200 rows: past MM_MAX_TOKENS, so its two sub-batches,
// the second sequence across the seam - then two decode steps of the three lanes, through a forward without taps, one
// with mean taps and one with hc-mixed taps: every step's logits the same bits in the three; each step's mixed taps
// the rows the probe saw at "hc_mixed" (the copy's source, at each sub-batch) placed at their step rows, bit for bit,
// and the same without the probe; the mean taps the probe's l_last averaged in q4x_tap's order (the MEAN path on
// Qwen4). mutations, each of which the comparison must catch: the mean taps in place of the mixed, the second
// sub-batch's rows at row 0 (the offset dropped), the taps' columns rotated (a layer off), two lanes' rows swapped.
// the feature is set on the forward directly (q4x_impl.h): a drafter's geo.feature is what sets it in a build. needs
// a gfx1151 and Qwen4's UD-IQ4_XS set (OSMOS_TEST_QWEN4, else ~/Models/qwen4/UD-IQ4_XS); skipped (77) without them.
#include "q4x_ref.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
#include "../../src/q4x/q4x_impl.h"  // (last: after HIP's headers) - the forward's tap_feature
}

constexpr const char* kQwen4 = "%s/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
constexpr uint32_t kCtx = 4096, kStep = 4096, kDecode = 2, kLanes = 3, kTaps = 5;
static const uint32_t kLens[kLanes] = {1500, 1400, 300};
static const int32_t kLayers[kTaps] = {19, 23, 27, 31, 35};

enum Kind { PLAIN, MEAN, MIXED };

struct Probe {  // what the probe saw in a step: "hc_mixed" rows a layer (its sub-batches in order), l_last's means
  uint32_t hc, D;
  std::vector<float> mixed[64];
  std::vector<uint32_t> calls[64];  // each "hc_mixed" call's rows (the sub-batches)
  std::vector<float> mean;          // [token][5][D]
  void clear() {
    for (auto& m : mixed) m.clear();
    for (auto& c : calls) c.clear();
    mean.clear();
  }
};

static int tap_of(int layer, int after) {
  for (uint32_t k = 0; k < kTaps; k++)
    if (kLayers[k] + after == layer) return (int) k;
  return -1;
}

static void probe(const char* step, int layer, int, void* raw, uint64_t n, bool, void* arg) {
  Probe* p = (Probe*) arg;
  if (!std::strcmp(step, "hc_mixed")) {
    CHECK(layer >= 0 && layer < 64 && tap_of(layer, 1) >= 0);  // (fires at a tap's layer after alone)
    const std::vector<float> h = host_of((float*) raw, n);
    p->mixed[layer].insert(p->mixed[layer].end(), h.begin(), h.end());
    p->calls[layer].push_back((uint32_t) (n / p->D));
    return;
  }
  const int k = tap_of(layer, 0);
  if (std::strcmp(step, "l_last") || k < 0) return;
  const std::vector<float> h = host_of((float*) raw, n);
  const uint64_t tok = n / ((uint64_t) p->hc * p->D);
  p->mean.resize(tok * kTaps * p->D);
  for (uint64_t t = 0; t < tok; t++)
    for (uint32_t d = 0; d < p->D; d++) {
      float s = 0;
      for (uint32_t q = 0; q < p->hc; q++) s += h[(t * p->hc + q) * p->D + d];
      p->mean[(t * kTaps + k) * p->D + d] = s * (1.0f / (float) p->hc);
    }
}

struct Step {
  uint32_t n;
  std::vector<std::vector<float>> logits;  // each lane's last row's
  std::vector<float> taps;                 // [n][5][D]
  std::vector<float> want;                 // the probe's, placed as the taps are
  std::vector<std::vector<float>> mixed;   // the probe's "hc_mixed" rows a tap (its layer after), in call order
  std::vector<std::vector<uint32_t>> calls;
};

static std::vector<Step> run(const Q4xWeights* w, Kind kind, bool with_probe, const std::vector<int32_t>& p) {
  const bool taps = kind != PLAIN;
  const Q4xOptions o = {kCtx, kStep, false, taps ? kLayers : nullptr, taps ? kTaps : 0u, nullptr, FIT_BUDGET_NOW};
  char err[OSMOS_ERR] = "";
  Q4xForward* f = q4x_forward_create_with(w, nullptr, &o, err);
  if (!f) std::fprintf(stderr, "  create: %s\n", err);
  CHECK(f);
  CHECK(f->tap_feature == Q4X_DF_FEATURE_MEAN);  // (no drafter: today's)
  if (kind == MIXED) f->tap_feature = Q4X_DF_FEATURE_HC_MIXED;
  const uint32_t D = (uint32_t) w->geo.n_embd, V = (uint32_t) w->geo.n_vocab;
  Probe pr{(uint32_t) w->geo.hc, D, {}, {}, {}};
  if (with_probe) q4x_forward_probe(f, probe, &pr);
  Q4xSeq* s[kLanes];
  for (auto& x : s) CHECK((x = q4x_seq_create(f, err)));
  std::vector<Step> out;
  int32_t next[kLanes];
  uint32_t lens[kLanes];
  std::vector<int32_t> tok;
  for (uint32_t i = 0, at = 0; i < kLanes; at += kLens[i++])  // the prompt: each lane its part of p
    lens[i] = kLens[i], tok.insert(tok.end(), p.begin() + at, p.begin() + at + kLens[i]);
  for (uint32_t step = 0; step <= kDecode; step++) {
    pr.clear();
    CHECK(q4x_step(f, s, lens, kLanes, tok.data(), 0, err));
    Step st;
    st.n = (uint32_t) tok.size();
    for (uint32_t i = 0, row = 0; i < kLanes; row += lens[i++]) {
      CHECK(q4x_greedy(f, row + lens[i] - 1, 1, &next[i], err));
      st.logits.push_back(host_of(q4x_logits(f) + (size_t) (row + lens[i] - 1) * V, V));
    }
    if (taps) st.taps = host_of(q4x_taps(f), (size_t) st.n * kTaps * D);
    if (with_probe && kind == MIXED) {
      st.want.assign((size_t) st.n * kTaps * D, 0.0f);
      for (uint32_t k = 0; k < kTaps; k++) {
        const auto& m = pr.mixed[kLayers[k] + 1];
        CHECK(m.size() == (size_t) st.n * D);  // (every row, once)
        for (uint32_t t = 0; t < st.n; t++)
          std::memcpy(&st.want[((size_t) t * kTaps + k) * D], &m[(size_t) t * D], D * 4);
        st.mixed.push_back(m);
        st.calls.push_back(pr.calls[kLayers[k] + 1]);
      }
    }
    if (with_probe && kind == MEAN) st.want = pr.mean;
    out.push_back(std::move(st));
    tok.assign(next, next + kLanes);
    for (auto& l : lens) l = 1;
  }
  for (auto& x : s) q4x_seq_destroy(x);
  q4x_forward_destroy(f);
  return out;
}

static bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_q4x_taps_mixed_gpu] start\n");
  const std::string first = std::getenv("OSMOS_TEST_QWEN4") ? std::getenv("OSMOS_TEST_QWEN4") : home_path(kQwen4);
  int ndev = 0;
  if (access(first.c_str(), R_OK) || hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_q4x_taps_mixed_gpu] skipped: no Qwen4 UD-IQ4_XS or no GPU\n");
    return 77;
  }
  char gerr[OSMOS_ERR] = "", werr[OSMOS_ERR] = "";
  Gguf* g = gguf_create(first.c_str(), gerr);
  CHECK(g);
  Q4xWeights* w = q4x_weights_create(g, nullptr, werr);
  if (!w) std::fprintf(stderr, "  weights: %s\n", werr);
  CHECK(w);
  CHECK(w->geo.n_layers > kLayers[kTaps - 1] + 1 && w->geo.hc > 1);
  const uint32_t vocab = (uint32_t) w->geo.n_vocab, D = (uint32_t) w->geo.n_embd;
  uint32_t total = 0;
  for (uint32_t l : kLens) total += l;
  CHECK(total > MM_MAX_TOKENS && kLens[0] < MM_MAX_TOKENS && kLens[0] + kLens[1] > MM_MAX_TOKENS);  // (the seam)
  std::vector<int32_t> p(total);
  uint32_t seed = 4242;
  for (auto& x : p) seed = seed * 1664525u + 1013904223u, x = (int32_t) ((seed >> 8) % (vocab - 1000)) + 100;

  const auto plain = run(w, PLAIN, false, p), mixed = run(w, MIXED, false, p), mean = run(w, MEAN, false, p);
  for (size_t i = 0; i < plain.size(); i++)
    for (uint32_t j = 0; j < kLanes; j++)
      CHECK(same(plain[i].logits[j], mixed[i].logits[j]) && same(plain[i].logits[j], mean[i].logits[j]));
  std::printf("  the 3 lanes' logits the same bits, no taps, mean or hc-mixed: the %u-row step and %u decode steps\n",
              total, kDecode);

  const auto probed = run(w, MIXED, true, p);
  for (size_t i = 0; i < probed.size(); i++) {
    CHECK(same(probed[i].taps, probed[i].want) && same(probed[i].taps, mixed[i].taps));
    for (uint32_t j = 0; j < kLanes; j++) CHECK(same(probed[i].logits[j], plain[i].logits[j]));
  }
  const auto& c = probed[0].calls[0];
  CHECK(c.size() == 2 && c[0] == MM_MAX_TOKENS && c[1] == total - MM_MAX_TOKENS);
  std::printf("  every step's hc-mixed taps the probe's b.mixed of layers 20 .. 36 after their hc_attn mix, bit for "
              "bit, at their rows (the first step's in sub-batches of %u and %u), and the same without the probe\n",
              c[0], c[1]);

  const auto mprobed = run(w, MEAN, true, p);
  for (size_t i = 0; i < mprobed.size(); i++)
    CHECK(same(mprobed[i].taps, mprobed[i].want) && same(mprobed[i].taps, mean[i].taps));
  std::printf("  every step's mean taps the probe's l_last at layers 19 .. 35 averaged, bit for bit (the MEAN path)\n");

  // the mutations: each a wrong capture the comparison tells from the right one
  const Step& m0 = probed[0];
  CHECK(!same(m0.taps, mean[0].taps));
  for (size_t i = 1; i < probed.size(); i++) CHECK(!same(probed[i].taps, mean[i].taps));
  std::vector<float> off = m0.want;  // the second sub-batch's rows at row 0: the sub-batch's offset dropped
  for (uint32_t k = 0; k < kTaps; k++)
    for (uint32_t t = 0; t < c[1]; t++)
      std::memcpy(&off[((size_t) t * kTaps + k) * D], &m0.mixed[k][((size_t) MM_MAX_TOKENS + t) * D], D * 4);
  CHECK(!same(m0.taps, off));
  std::vector<float> rot = m0.want;  // the columns rotated: each tap another layer's rows
  for (uint32_t t = 0; t < m0.n; t++)
    for (uint32_t k = 0; k < kTaps; k++)
      std::memcpy(&rot[((size_t) t * kTaps + k) * D], &m0.want[((size_t) t * kTaps + (k + 1) % kTaps) * D], D * 4);
  CHECK(!same(m0.taps, rot));
  const Step& m1 = probed[1];  // a decode step: lanes 0 and 1's rows swapped
  std::vector<float> swp = m1.want;
  std::memcpy(&swp[0], &m1.want[(size_t) kTaps * D], (size_t) kTaps * D * 4);
  std::memcpy(&swp[(size_t) kTaps * D], &m1.want[0], (size_t) kTaps * D * 4);
  CHECK(!same(m1.taps, swp));
  std::printf("  mutations told apart: the mean taps for the mixed, the sub-batch offset dropped, a layer off, two "
              "lanes swapped\n");
  q4x_weights_destroy(w);
  gguf_destroy(g);
  std::printf("[test_q4x_taps_mixed_gpu] ok\n");
  return 0;
}
