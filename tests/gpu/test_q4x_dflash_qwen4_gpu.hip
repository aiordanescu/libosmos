// Qwen4-35B-A3B's DFlash2 drafter (RadixArk's, tools/convert/dflash2_gguf.py: causal inside its block, 16 / 2 heads,
// rope base 1e7) on Qwen4 (osmos/q4x/forward.h, q4x_dflash_seed / q4x_dflash_draft) against its reference
// (~/osmos-oracle/dflash2-qwen4: oracle/q4x_dflash.py, causal from the file's dflash2.attention.causal, the converted
// Q8_0 drafter's weights dequantized, fed osmos's own taps of a greedy path - oracle/q4x_dflash_capture.hip with
// CAPTURE_LAYERS=19,23,27,31,35, the hc streams' mean, OSMOS_Q8=0): the prompt one step and seeded, then each of the
// reference's rounds - a draft at the anchor, the round's accepted tokens a step, seeded - its drafts the
// reference's, its final hidden (rounds 0 and 10) within twice mm's f16 (test_q4x_dflash_gpu's bound). the file's
// dflash2.target_feature set to mean in memory: the capture's taps the forward's today (the hc_mixed feature checked
// apart, the forward's tap). mutation: the same drafter with dflash2.attention.causal false (the mask off) misses
// the reference's hidden past the bound. needs a gfx1151, Qwen4 UD-IQ4_XS, the converted drafter
// (~/Models/qwen4/DFlash2/qwen4-dflash2-q8_0.gguf, OSMOS_TEST_Q4_DFLASH2 another) and the reference
// (OSMOS_TEST_Q4_DFLASH2_REF another); skipped (77) without them.
#include <map>
#include <memory>

#include "osmos/err.h"
#include "q4x_ref.h"
#include "q8_off.h"

extern "C" {
#include "osmos/q4x/dflash.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
}

constexpr const char* kQwen4 = "%s/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
constexpr const char* kDraft = "%s/Models/qwen4/DFlash2/qwen4-dflash2-q8_0.gguf";
constexpr const char* kRef = "%s/osmos-oracle/dflash2-qwen4";
constexpr uint32_t kCtx = 1024, kStep = 64;
// test_q4x_dflash_gpu's: the block's hidden through 5 layers of mm's f16 matmuls and the head's norm, within twice
// one kF16Rel; a confidence a difference of two logits, twice that
constexpr double kHiddenRel = 2 * kF16Rel, kConfErr = 2 * kHiddenRel;
// a draft another than the reference's only at a near tie of the reference's selector (margin.txt: its pick's lead
// over the runner-up), the round's first such place (the chain after it another path: not compared); a tie's lead
// at most kTie - the scores logits (their error the hidden's through the head: measured below)
constexpr double kTie = 0.1;
// and such flips at most kFlips in the fixture's rounds (its run: 1 of 108): a wiring fault moves most rounds
constexpr uint32_t kFlips = 2;

struct Round {
  int32_t start, produced;
  std::vector<int32_t> drafts;
  std::vector<float> conf, margin;
};

static std::map<int, std::vector<float>> g_hid;  // a pass's df_out by round
static int g_round = -1;
static void probe(const char* step, int, int, void* raw, uint64_t n, bool, void*) {
  if (std::strcmp(step, "df_out") || g_round < 0) return;
  std::vector<float> h(n);
  CHECK(hipMemcpy(h.data(), raw, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  g_hid[g_round] = h;
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double e = 0, r = 0;
  for (size_t i = 0; i < a.size(); i++) e += ((double) a[i] - b[i]) * ((double) a[i] - b[i]), r += (double) b[i] * b[i];
  return std::sqrt(e / r);
}

static void step(Q4xForward* f, Q4xSeq* s, const int32_t* tok, uint32_t n) {
  char err[OSMOS_ERR] = "";
  if (!q4x_batch(f, s, tok, n, 0, err)) std::fprintf(stderr, "%s\n", err), std::exit(1);
}

static std::string path_of(const char* env, const char* fmt) {
  const char* e = std::getenv(env);
  return e ? std::string(e) : home_path(fmt);
}

// the rounds on a forward with the drafter df: each round's drafts and confidences; g_hid its hidden by round
static std::vector<std::vector<int32_t>> pass(Q4xWeights* w, Q4xDflash* df, const std::vector<int32_t>& ids, int32_t P,
                                              const std::vector<Round>& rounds, std::vector<std::vector<float>>* conf) {
  char err[OSMOS_ERR] = "";
  Q4xOptions o = {kCtx, kStep, false, nullptr, 0, df, FIT_BUDGET_NOW};
  o.kv_tokens = 2 * kCtx;
  Q4xForward* f = q4x_forward_create_with(w, nullptr, &o, err);
  if (!f) std::fprintf(stderr, "%s\n", err);
  CHECK(f);
  q4x_forward_probe(f, probe, nullptr);
  osmos_clear(err);
  Q4xSeq* s = q4x_seq_create(f, err);
  CHECK(s);
  g_hid.clear(), g_round = -1;
  step(f, s, ids.data(), (uint32_t) P);
  osmos_clear(err);
  CHECK(q4x_dflash_seed(f, s, 0, P, err));
  std::vector<std::vector<int32_t>> out;
  for (size_t r = 0; r < rounds.size(); r++) {
    const Round& R = rounds[r];
    CHECK(q4x_seq_position(s) == R.start);
    g_round = (int) r;
    int32_t d[8];
    float cf[8];
    osmos_clear(err);
    const int n = q4x_dflash_draft(f, s, ids[R.start], 7, 0, 0, d, cf, err);
    if (n != 7) std::fprintf(stderr, "round %zu: %d (%s)\n", r, n, err), std::exit(1);
    out.emplace_back(d, d + n);
    conf->emplace_back(cf, cf + n);
    step(f, s, ids.data() + R.start, (uint32_t) R.produced);
    osmos_clear(err);
    CHECK(q4x_dflash_seed(f, s, R.start, R.start + R.produced, err));
  }
  q4x_seq_destroy(s);
  q4x_forward_destroy(f);
  return out;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_q4x_dflash_qwen4_gpu] start\n");
  int ndev = 0;
  char gerr[OSMOS_ERR] = "", werr[OSMOS_ERR] = "";
  const std::string ref = path_of("OSMOS_TEST_Q4_DFLASH2_REF", kRef);
  FILE* fi = std::fopen((ref + "/ids.txt").c_str(), "r");
  FILE* fp = std::fopen((ref + "/prompt.txt").c_str(), "r");
  FILE* fr = std::fopen((ref + "/rounds.txt").c_str(), "r");
  FILE* fc = std::fopen((ref + "/conf.txt").c_str(), "r");
  FILE* fm = std::fopen((ref + "/margin.txt").c_str(), "r");
  Gguf* model = (hipGetDeviceCount(&ndev) == hipSuccess && ndev && fi && fp && fr && fc)
                    && fm ? gguf_create(home_path(kQwen4).c_str(), gerr) : nullptr;
  Gguf* draft = model ? gguf_create(path_of("OSMOS_TEST_Q4_DFLASH2", kDraft).c_str(), gerr) : nullptr;
  if (!draft) {
    std::printf("[test_q4x_dflash_qwen4_gpu] skipped: no GPU, Qwen4, the drafter or its reference (%s)\n", gerr);
    return 77;
  }
  std::vector<int32_t> ids;
  for (int32_t x; std::fscanf(fi, "%d,", &x) == 1;) ids.push_back(x);
  int32_t P = 0;
  CHECK(std::fscanf(fp, "%d", &P) == 1 && P > 0);
  std::vector<Round> rounds;
  for (Round r; std::fscanf(fr, "%d %d", &r.start, &r.produced) == 2;) {
    r.drafts.resize(7);
    for (int32_t& x : r.drafts) CHECK(std::fscanf(fr, "%d", &x) == 1);
    r.conf.resize(7);
    for (float& x : r.conf) CHECK(std::fscanf(fc, "%f", &x) == 1);
    r.margin.resize(7);
    for (float& x : r.margin) CHECK(std::fscanf(fm, "%f", &x) == 1);
    rounds.push_back(r);
  }
  std::fclose(fi), std::fclose(fp), std::fclose(fr), std::fclose(fc), std::fclose(fm);
  CHECK(rounds.size() > 10 && rounds[0].start == P);

  // the capture's taps the streams' mean: the forward's feature for this test (the file says hc_mixed)
  GgufKv* feature = (GgufKv*) gguf_kv(draft, "dflash2.target_feature");
  CHECK(feature && feature->type == GGUF_STRING && !std::strcmp(feature->v.s, "hc_mixed"));
  char* hc_mixed = feature->v.s;
  feature->v.s = (char*) "mean";
  Q4xWeights* w = q4x_weights_create(model, nullptr, werr);
  CHECK(w);
  osmos_clear(werr);
  Q4xDflash* df = q4x_dflash_create(draft, w, werr);
  if (!df) std::fprintf(stderr, "%s\n", werr);
  CHECK(df && df->geo.causal && df->geo.feature == Q4X_DF_FEATURE_MEAN && df->geo.n_heads == 16 &&
        df->geo.n_kv_heads == 2 && df->geo.taps[0] == 19 && df->geo.taps[4] == 35);

  auto off = std::make_unique<Q8Off>();  // the reference's taps the f16 path's (OSMOS_Q8=0 at the capture)
  std::vector<std::vector<float>> conf;
  const auto drafts = pass(w, df, ids, P, rounds, &conf);
  const auto hid = g_hid;
  uint32_t agree = 0, total = 0, made = 0, flips = 0;
  double conf_err = 0, worst_tie = 0;
  for (size_t r = 0; r < rounds.size(); r++) {
    for (int j = 0; j < 7; j++) {
      total++;
      if (drafts[r][j] != rounds[r].drafts[j]) {  // the round's first: a near tie of the reference's, or a fault
        std::printf("  round %zu place %d: %d, the reference's %d (its lead %.4g)\n", r, j + 1, drafts[r][j],
                    rounds[r].drafts[j], rounds[r].margin[j]);
        CHECK(rounds[r].margin[j] < kTie);
        worst_tie = std::fmax(worst_tie, rounds[r].margin[j]), flips++;
        break;
      }
      agree++;
      conf_err = std::fmax(conf_err, std::fabs((double) conf[r][j] - rounds[r].conf[j]));
    }
    int a = 0;  // its own drafts' acceptance on the true path
    while (a < 7 && rounds[r].start + 1 + a < (int32_t) ids.size() && drafts[r][a] == ids[rounds[r].start + 1 + a]) a++;
    made += a + 1;
  }
  std::printf("  %zu rounds: drafts %u of %u the reference's (%.1f%%), %u near-tie flips (leads <= %.3g, bound %.3g);"
              " its own %.2f tokens a round (the reference's %.2f); confidences within %.2e (bound %.2e)\n",
              rounds.size(), agree, total, 100.0 * agree / total, flips, worst_tie, kTie, (double) made / rounds.size(),
              (double) (rounds.back().start + rounds.back().produced - P) / rounds.size(), conf_err, kConfErr);
  for (int r : {0, 10}) {
    Ref h;
    CHECK(ref_read("hid_r" + std::to_string(r), &h, ref.c_str()) && h.v.size() == hid.at(r).size());
    const double e = rel_l2(hid.at(r), h.v);
    std::printf("  round %d: the block's final hidden rel L2 %.2e (bound %.2e)\n", r, e, kHiddenRel);
    CHECK(e < kHiddenRel);
  }
  CHECK(flips <= kFlips);
  CHECK(conf_err < kConfErr);
  q4x_dflash_destroy(df);

  // mutation: the mask off (dflash2.attention.causal false) - the block's places both ways, the reference missed
  GgufKv* causal = (GgufKv*) gguf_kv(draft, "dflash2.attention.causal");
  CHECK(causal && causal->type == GGUF_BOOL);
  causal->v.u = 0;
  osmos_clear(werr);
  Q4xDflash* both = q4x_dflash_create(draft, w, werr);
  CHECK(both && !both->geo.causal);
  std::vector<std::vector<float>> conf2;
  const auto drafts2 = pass(w, both, ids, P, rounds, &conf2);
  uint32_t agree2 = 0;
  for (size_t r = 0; r < rounds.size(); r++)
    for (int j = 0; j < 7; j++) agree2 += drafts2[r][j] == rounds[r].drafts[j];
  Ref h0;
  CHECK(ref_read("hid_r0", &h0, ref.c_str()));
  const double e2 = rel_l2(g_hid.at(0), h0.v);
  const uint32_t all = 7 * (uint32_t) rounds.size();
  std::printf("  mutation, the mask off: round 0's hidden rel L2 %.2e, drafts %u of %u the reference's\n", e2, agree2,
              all);
  CHECK(e2 > 10 * kHiddenRel && agree2 < all - all / 10);  // the hidden far out, a tenth of the drafts at least moved
  q4x_dflash_destroy(both);
  causal->v.u = 1, feature->v.s = hc_mixed;
  off.reset();
  q4x_weights_destroy(w);
  gguf_destroy(draft), gguf_destroy(model);
  std::printf("[test_q4x_dflash_qwen4_gpu] ok\n");
  return 0;
}
