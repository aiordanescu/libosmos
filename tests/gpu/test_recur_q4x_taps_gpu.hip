// a drafter's taps beside a looped core (docs/recur-q4x-notes.md section 4): a tapped layer's features are read at its
// last visit - a core layer's pass T - 1, any other layer's one visit - in both feature kinds. Qwen4-35B-A3B at Qwen4
// DFlash2's checkpoint ids 19, 23, 27, 31, 35, stock and alesha-v3 at T = 2 and 3 (Titus's core [12, 28)): MEAN taps
// read layers 19, 23, 27 inside the core and 31, 35 in the coda; HC_MIXED taps (q4x_tap_mixed) read the attention
// input of 20, 24 inside the core and 28 (the coda's first), 32, 36. the same tokens - a prompt of 3,000 (past
// MM_MAX_TOKENS: its sub-batches) then decode steps - through a forward without taps and ones with: every step's
// logits the same bits (verification runs the looped forward whatever the drafter reads); each step's taps the bits of
// what the probe saw on the layer's last visit (MEAN: l_last averaged on the host in q4x_tap's order; HC_MIXED: the
// "hc_mixed" rows, each visit's sub-batches in order). the mutation: a core layer's taps are not its first visit's
// (pass 0's, which a tap that read the first visit, or every visit with the first write kept, would give) - and outside
// the core the first visit is the last; a core layer's first visit is the stock forward's own. the feature is set on
// the forward directly (q4x_impl.h), as test_q4x_taps_mixed_gpu sets it. needs a gfx1151, Qwen4-35B-A3B
// (OSMOS_TEST_QWEN4: its first shard, default ~/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf;
// OSMOS_TEST_QWEN4_ENGRAM: an external Engram table, as test_recur_q4x_golden takes it) and Titus's adapter
// (OSMOS_TEST_RECUR's titus/ckpt_best_alesha_v3); skipped (77) without them. OSMOS_RECUR_TAPS_GIB: the build's budget
// (default 24). and a copy of Titus's adapter with a dflash_bridges.* tensor (Flash-Next's kind): taps beside it refused
#include "q4x_ref.h"

#include <map>

extern "C" {
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
#include "../../src/q4x/q4x_impl.h"  // (last: after HIP's headers) - the forward's tap_feature
}

constexpr uint32_t kCtx = 4096, kStep = 4096, kPrompt = 3000, kDecode = 4, kTaps = 5;
static const int32_t kLayers[kTaps] = {19, 23, 27, 31, 35};  // Qwen4 DFlash2's ids (RadixArk's target_layer_ids)
constexpr int kCoreStart = 12, kCoreEnd = 28;                // Titus's alesha-v3 core

// what the probe saw of the tapped layers in a step, on their first and last visit: MEAN l_last averaged as q4x_tap
// averages, HC_MIXED the "hc_mixed" rows (a visit's sub-batches in order)
struct Probe {
  uint32_t hc, D, n;  // n: the step's tokens
  int feature;
  std::map<int, std::vector<float>> first, last, cur;  // by tap index: [token][D]
};

static void seen(Probe* p, int k, std::vector<float> rows) {
  std::vector<float>& c = p->cur[k];
  c.insert(c.end(), rows.begin(), rows.end());
  CHECK(c.size() <= (size_t) p->n * p->D);
  if (c.size() < (size_t) p->n * p->D) return;  // (a visit's next sub-batch to come)
  if (!p->first.count(k)) p->first[k] = c;
  p->last[k] = c, c.clear();
}

static void probe(const char* step, int layer, int, void* raw, uint64_t n, bool, void* arg) {
  Probe* p = (Probe*) arg;
  const bool mixed = p->feature == Q4X_DF_FEATURE_HC_MIXED;
  if (std::strcmp(step, mixed ? "hc_mixed" : "l_last")) return;
  int k = -1;
  for (uint32_t i = 0; i < kTaps; i++) k = kLayers[i] + (mixed ? 1 : 0) == layer ? (int) i : k;
  if (k < 0) return;
  const std::vector<float> h = host_of((float*) raw, n);
  if (mixed) return seen(p, k, h);
  const uint64_t tok = n / ((uint64_t) p->hc * p->D);
  std::vector<float> m(tok * p->D);
  for (uint64_t t = 0; t < tok; t++)
    for (uint32_t d = 0; d < p->D; d++) {
      float s = 0;
      for (uint32_t q = 0; q < p->hc; q++) s += h[(t * p->hc + q) * p->D + d];
      m[t * p->D + d] = s * (1.0f / (float) p->hc);
    }
  seen(p, k, m);
}

struct Run {
  std::vector<std::vector<float>> logits, taps, last, first;  // a step each: the prompt, then each decode step
};

// [token][kTaps][D] of a step from the probe's visits (by tap index)
static std::vector<float> rows(const std::map<int, std::vector<float>>& v, uint32_t n, uint32_t D) {
  std::vector<float> r((size_t) n * kTaps * D);
  for (uint32_t k = 0; k < kTaps; k++) {
    auto it = v.find((int) k);
    CHECK(it != v.end() && it->second.size() == (size_t) n * D);
    for (uint32_t t = 0; t < n; t++)
      std::memcpy(&r[((size_t) t * kTaps + k) * D], &it->second[(size_t) t * D], D * sizeof(float));
  }
  return r;
}

static Run run(const Q4xWeights* w, const char* adapter, uint32_t passes, int feature, bool taps, bool with_probe,
               const std::vector<int32_t>& p, uint32_t vocab, uint64_t budget) {
  Q4xOptions o = {};
  o.max_ctx = kCtx, o.max_tokens = kStep, o.budget = budget;
  o.tap_layers = taps ? kLayers : nullptr, o.n_taps = taps ? kTaps : 0;
  if (adapter) o.recur.path = adapter, o.recur.passes = passes;
  char err[OSMOS_ERR] = "";
  Q4xForward* f = q4x_forward_create_with(w, nullptr, &o, err);
  if (!f) std::fprintf(stderr, "  create: %s\n", err);
  CHECK(f);
  CHECK(taps == (q4x_taps(f) != nullptr));
  CHECK(f->tap_feature == Q4X_DF_FEATURE_MEAN);  // (no drafter: today's)
  f->tap_feature = feature;
  const uint32_t D = (uint32_t) w->geo.n_embd;
  Probe pr{(uint32_t) w->geo.hc, D, kPrompt, feature, {}, {}, {}};
  if (with_probe) q4x_forward_probe(f, probe, &pr);
  Run r;
  Q4xSeq* s = q4x_seq_create(f, err);
  auto keep = [&](uint32_t n, uint32_t row) {
    r.logits.push_back(host_of(q4x_logits(f) + (size_t) row * vocab, vocab));
    if (taps) r.taps.push_back(host_of(q4x_taps(f), (size_t) n * kTaps * D));
    if (with_probe) r.last.push_back(rows(pr.last, n, D)), r.first.push_back(rows(pr.first, n, D));
    for (auto& c : pr.cur) CHECK(c.second.empty());  // (every visit whole)
    pr.first.clear(), pr.last.clear(), pr.cur.clear(), pr.n = 1;
  };
  CHECK(s && q4x_batch(f, s, p.data(), kPrompt, 0, err));
  int32_t t;
  CHECK(q4x_greedy(f, kPrompt - 1, 1, &t, err));
  keep(kPrompt, kPrompt - 1);
  for (uint32_t i = 0; i < kDecode; i++) {
    CHECK(q4x_batch(f, s, &t, 1, 0, err) && q4x_greedy(f, 0, 1, &t, err));
    keep(1, 0);
  }
  q4x_seq_destroy(s);
  q4x_forward_destroy(f);
  return r;
}

// a copy of an alesha-v3 checkpoint (and its sidecar) under a new temporary folder, with one more tensor,
// dflash_bridges.0.norm.weight (F32 [4]): the Qwen3.8-Flash-Next adapters' kind, a drafter's tap correction this build
// does not run. the copy's path
static std::string with_bridge(const std::string& st) {
  auto slurp = [](const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    CHECK(f);
    std::string s;
    char buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
    std::fclose(f);
    return s;
  };
  auto spill = [](const std::string& path, const std::string& s) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f && std::fwrite(s.data(), 1, s.size(), f) == s.size() && std::fclose(f) == 0);
  };
  char dir[] = "/tmp/osmos-bridged-XXXXXX";
  CHECK(mkdtemp(dir));
  const std::string file = slurp(st);
  uint64_t hlen = 0;
  CHECK(file.size() > 8);
  std::memcpy(&hlen, file.data(), 8);
  CHECK(8 + hlen <= file.size() && file[8] == '{');
  const uint64_t data = file.size() - 8 - hlen;
  std::string head = "{\"dflash_bridges.0.norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[" +
                     std::to_string(data) + "," + std::to_string(data + 16) + "]}," + file.substr(9, hlen - 1);
  while (head.size() % 8) head += ' ';
  const uint64_t nlen = head.size();
  const float one[4] = {1, 1, 1, 1};
  std::string out(reinterpret_cast<const char*>(&nlen), 8);
  out += head, out.append(file, 8 + hlen, data), out.append(reinterpret_cast<const char*>(one), sizeof one);
  const std::string base = st.substr(st.rfind('/') + 1), stem = base.substr(0, base.rfind('.'));
  spill(std::string(dir) + "/" + base, out);
  std::string side = slurp(st.substr(0, st.rfind('.')) + ".json");  // num_tensors: one more
  const size_t k = side.find("\"num_tensors\"");
  CHECK(k != std::string::npos);
  size_t a = side.find_first_of("0123456789", k), b = side.find_first_not_of("0123456789", a);
  side.replace(a, b - a, std::to_string(std::stoll(side.substr(a, b - a)) + 1));
  spill(std::string(dir) + "/" + stem + ".json", side);
  return std::string(dir) + "/" + base;
}

// whether tap k's rows of a step are the same bits in a and b ([token][kTaps][D])
static bool same_tap(const std::vector<float>& a, const std::vector<float>& b, uint32_t k, uint32_t D) {
  const size_t n = a.size() / ((size_t) kTaps * D);
  for (size_t t = 0; t < n; t++)
    if (std::memcmp(&a[(t * kTaps + k) * D], &b[(t * kTaps + k) * D], D * sizeof(float))) return false;
  return true;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_recur_q4x_taps_gpu] start\n");
  const char* mv = std::getenv("OSMOS_TEST_QWEN4");
  const char* ev = std::getenv("OSMOS_TEST_QWEN4_ENGRAM");
  const char* rv = std::getenv("OSMOS_TEST_RECUR");
  const char* gv = std::getenv("OSMOS_RECUR_TAPS_GIB");
  const std::string first =
      mv ? mv : home_path("%s/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
  const std::string adapter =
      std::string(rv ? rv : home_path("%s/osmos-recur-adapters")) + "/titus/ckpt_best_alesha_v3.safetensors";
  const uint64_t budget = (uint64_t) ((gv ? std::atof(gv) : 24.0) * (double) (1ull << 30));
  int ndev = 0;
  if (access(first.c_str(), R_OK) || access(adapter.c_str(), R_OK) || (ev && access(ev, R_OK)) ||
      hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_recur_q4x_taps_gpu] skipped: no Qwen4-35B-A3B, no Titus adapter or no GPU\n");
    return 77;
  }
  char gerr[OSMOS_ERR] = "", terr[OSMOS_ERR] = "", werr[OSMOS_ERR] = "";
  Gguf* table = ev ? gguf_create(ev, terr) : nullptr;
  CHECK(!ev || table);
  Gguf* g = gguf_create(first.c_str(), gerr);  // (with an external table its shard may be absent: the engine's m_open)
  if (!g && table) g = gguf_header(first.c_str(), gerr);
  if (!g) std::fprintf(stderr, "  %s\n", gerr);
  CHECK(g);
  Q4xWeights* w = q4x_weights_create_with(g, table, nullptr, werr);
  if (!w) std::fprintf(stderr, "  weights: %s\n", werr);
  CHECK(w && w->geo.n_layers == 40);
  const uint32_t vocab = (uint32_t) w->geo.n_vocab, D = (uint32_t) w->geo.n_embd;
  std::vector<int32_t> p(kPrompt);
  uint32_t seed = 4242;
  for (auto& x : p) seed = seed * 1664525u + 1013904223u, x = (int32_t) ((seed >> 8) % (vocab - 1000)) + 100;

  struct Cfg {
    const char* name;
    const char* adapter;
    uint32_t passes;
  };
  const Cfg cfgs[] = {{"stock", nullptr, 0}, {"t2", adapter.c_str(), 2}, {"t3", adapter.c_str(), 3}};
  const int kinds[2] = {Q4X_DF_FEATURE_MEAN, Q4X_DF_FEATURE_HC_MIXED};
  std::vector<std::vector<float>> stock_first[2];  // the stock forward's taps by kind: a core layer's pass 0 its bits
  for (const Cfg& c : cfgs) {
    const Run plain = run(w, c.adapter, c.passes, Q4X_DF_FEATURE_MEAN, false, false, p, vocab, budget);
    for (int kind = 0; kind < 2; kind++) {
      const char* kn = kind ? "hc_mixed" : "mean";
      const int off = kind ? 1 : 0;  // (the layer read: the tap's own, or the one after it)
      const Run tapped = run(w, c.adapter, c.passes, kinds[kind], true, false, p, vocab, budget);
      const Run probed = run(w, c.adapter, c.passes, kinds[kind], true, true, p, vocab, budget);
      for (size_t i = 0; i < plain.logits.size(); i++)
        CHECK(std::memcmp(plain.logits[i].data(), tapped.logits[i].data(), vocab * 4) == 0 &&
              std::memcmp(plain.logits[i].data(), probed.logits[i].data(), vocab * 4) == 0);
      int differ = 0;  // a core tap's steps whose last visit is not its first's (the mutation caught)
      for (size_t i = 0; i < probed.taps.size(); i++) {
        CHECK(probed.taps[i].size() == probed.last[i].size() &&
              std::memcmp(probed.taps[i].data(), probed.last[i].data(), probed.taps[i].size() * 4) == 0 &&
              std::memcmp(probed.taps[i].data(), tapped.taps[i].data(), probed.taps[i].size() * 4) == 0);
        for (uint32_t k = 0; k < kTaps; k++) {
          const int l = kLayers[k] + off;
          const bool core = c.passes > 1 && l >= kCoreStart && l < kCoreEnd;
          const bool first_is_last = same_tap(probed.taps[i], probed.first[i], k, D);
          CHECK(core ? !first_is_last : first_is_last);  // (a core layer's first visit: pass 0, not the one read)
          differ += core && !first_is_last;
          if (c.adapter && l < kCoreEnd)  // (pass 0 up to the core's end: the stock forward's bits)
            CHECK(same_tap(probed.first[i], stock_first[kind][i], k, D));
        }
      }
      if (!c.adapter) stock_first[kind] = probed.first;
      std::printf("  %s %s: logits the same bits with taps or none; every step's taps what the probe saw on the "
                  "layer's last visit, bit for bit (and the same without it); %d core-tap steps not their first "
                  "visit's%s\n",
                  c.name, kn, differ, c.adapter ? ", the core's pass 0 the stock forward's" : "");
    }
  }
  {  // an adapter holding dflash_bridges.* (Flash-Next's, not wired here): a drafter's taps beside it refused by name;
     // without taps it runs (its bridges unused, said); the mutation: the same taps beside Titus's own (no bridges) made
    const std::string bridged = with_bridge(adapter);
    Q4xOptions o = {};
    o.max_ctx = kCtx, o.max_tokens = kStep, o.budget = budget;
    o.recur.path = bridged.c_str(), o.recur.passes = 2, o.tap_layers = kLayers, o.n_taps = kTaps;
    char err[OSMOS_ERR] = "";
    CHECK(!q4x_forward_create_with(w, nullptr, &o, err));
    std::printf("  taps beside an adapter with dflash_bridges.*: refused (%s)\n", err);
    CHECK(std::strstr(err, "drafter bridges (dflash_bridges.*) are not wired"));
    o.tap_layers = nullptr, o.n_taps = 0;
    Q4xForward* f = q4x_forward_create_with(w, nullptr, &o, err);
    CHECK(f && std::strstr(q4x_forward_recur_line(f), "1 tensors unused (dflash_bridges.*)"));
    q4x_forward_destroy(f);
    o.recur.path = adapter.c_str(), o.tap_layers = kLayers, o.n_taps = kTaps;
    CHECK((f = q4x_forward_create_with(w, nullptr, &o, err)) && !std::strstr(q4x_forward_recur_line(f), "unused"));
    q4x_forward_destroy(f);
    std::printf("  the same adapter without taps: made, its bridges unused; Titus's own with taps: made\n");
  }
  q4x_weights_destroy(w);
  if (table) gguf_destroy(table);
  gguf_destroy(g);
  std::printf("[test_recur_q4x_taps_gpu] ok\n");
  return 0;
}
