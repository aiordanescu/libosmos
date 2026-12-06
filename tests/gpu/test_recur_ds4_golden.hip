// DeepSeek-V4.1-Flash-1017's looped forward against its golden outputs (DESIGN.md, "the recur module"): greedy ids
// and every step's logits bits, hashed, at the stock forward, T = 1 with the adapter, T = 2 and T = 3 with LoopCD
// (prev and first) - one stream and eight short prompts, four and eight batched, a 6K-token prompt read in two chunk
// sizes, a state saved and loaded, a mark, a held two-turn conversation. the golden file was written by the build
// before the module (#93's forward, rebased): every line here the same bits is "no behaviour change".
// OSMOS_RECUR_GOLDEN_WRITE=1 writes it (~/osmos-oracle/recur-ds4-golden/golden.txt, or OSMOS_RECUR_GOLDEN's dir).
// properties checked whatever the file says: T = 1 the stock bits and identity, a loaded state and a mark continue as
// the sequence did, a drafter beside the loop refused by name. needs a gfx1151, the osmos-evo pack
// (~/Models/osmos/osmos-evo, or OSMOS_TEST_EVO: its first shard) and the adapter (OSMOS_TEST_RECUR_R5A, default
// ~/Models/looped-dsv41/checkpoints/v41-000060); 77 without them.
#include <hip/hip_runtime.h>

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

extern "C" {
#include "osmos/model/gguf.h"
#include "osmos/run/engine.h"
#include "osmos/text/tokenizer.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

namespace {

constexpr uint32_t kDecode = 24;    // greedy tokens a workload
constexpr uint32_t kCtx = 16384;    // the 6K prompt and its answer, with room
constexpr uint32_t kStep = 4096;    // a prompt's chunk (the pack's max_tokens)
constexpr uint32_t kSmallStep = 1500;  // the long prompt's second reading: chunks that part sub-batches elsewhere
constexpr int kStreams = 8;

struct Cfg {
  const char* name;
  uint32_t passes;  // 0: no adapter
  float cd;
  bool first;
};
const Cfg kCfgs[] = {{"stock", 0, 0, false},  {"t1", 1, 0, false},       {"t2", 2, 0, false},
                     {"t3cd", 3, 0.3f, false}, {"t3cdfirst", 3, 0.3f, true}};

const char* kPrompts[kStreams] = {
    "Question: How many ways are there to tile a 3x8 rectangle with 2x1 dominoes?\nAnswer:",
    "Write a short poem about a lighthouse keeper who counts the waves.\n",
    "def fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "The three largest moons of Jupiter are",
    "Translate to French: The weather is lovely today and we will walk to the river.\n",
    "Explain, step by step, why the sum of two odd numbers is even.\n",
    "List five prime numbers greater than one hundred:",
    "A recipe for bread needs flour, water, salt and yeast. First,"};

uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*) p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

struct Run {  // a sequence's greedy ids and its rows' logits, hashed
  std::vector<int32_t> ids;
  uint64_t logits = 1469598103934665603ull;
};

struct Ctx {
  Osmos* e;
  uint32_t V;
  std::vector<float> host;
  char err[OSMOS_ERR];
};

void hash_row(Ctx& c, uint32_t row, Run& r) {
  const float* d = osmos_logits(c.e, row);
  CHECK(d && hipMemcpy(c.host.data(), d, c.V * sizeof(float), hipMemcpyDefault) == hipSuccess);
  r.logits = fnv(r.logits, c.host.data(), c.V * sizeof(float));
}

// a prompt read in chunks of `step` (osmos_read: one math whatever the chunks), its last row's pick the first id
int32_t prompt_read(Ctx& c, OsmosSeq* s, const std::vector<int32_t>& p, uint32_t step, Run& r) {
  std::vector<OsmosSeq*> ss(step, s);
  CHECK(oseq_prompt(s, (uint32_t) oseq_position(s) + (uint32_t) p.size()));
  uint32_t n = 0;
  for (uint32_t at = 0; at < p.size(); at += n) {
    n = (uint32_t) p.size() - at < step ? (uint32_t) p.size() - at : step;
    if (!osmos_read(c.e, ss.data(), p.data() + at, n, c.err)) std::fprintf(stderr, "  %s\n", c.err), std::exit(1);
  }
  hash_row(c, n - 1, r);
  int32_t y = -1;
  CHECK(osmos_greedy(c.e, n - 1, 1, &y, c.err));
  r.ids.push_back(y);
  return y;
}

// k greedy steps of the sequences together (row i sequence i's), each row hashed into its run
void decode(Ctx& c, OsmosSeq* const* s, std::vector<Run*> runs, uint32_t k) {
  const uint32_t n = (uint32_t) runs.size();
  std::vector<int32_t> y(n), next(n);
  for (uint32_t step = 0; step < k; step++) {
    for (uint32_t i = 0; i < n; i++) y[i] = runs[i]->ids.back();
    if (!osmos_batch(c.e, s, y.data(), n, c.err)) std::fprintf(stderr, "  %s\n", c.err), std::exit(1);
    CHECK(osmos_greedy(c.e, 0, n, next.data(), c.err));
    for (uint32_t i = 0; i < n; i++) hash_row(c, i, *runs[i]), runs[i]->ids.push_back(next[i]);
  }
}

std::string line(const char* cfg, const std::string& what, const Run& r) {
  char head[160];
  std::snprintf(head, sizeof head, "%s %s %016llx %zu", cfg, what.c_str(), (unsigned long long) r.logits, r.ids.size());
  std::string s = head;
  for (int32_t id : r.ids) s += " " + std::to_string(id);
  return s;
}

std::vector<int32_t> encode(const Tokenizer* t, const std::string& text) {
  std::vector<int32_t> ids(text.size() + 16);
  const int64_t n = tokenizer_encode(t, text.c_str(), text.size(), false, ids.data(), ids.size());
  CHECK(n > 0);
  ids.resize((size_t) n);
  return ids;
}

std::string long_text() {  // ~6K tokens: numbered sections, then a question over them
  std::string s = "Read the notes below, then answer the question at the end.\n\n";
  for (int k = 1; k <= 120; k++)
    s += "Section " + std::to_string(k) + ". The survey team logged station " + std::to_string(k * 37 % 101) +
         " at an altitude of " + std::to_string(400 + k * 13) + " metres, noting the river crossing, the weather ("
         + (k % 3 ? "clear" : "overcast") + ") and the number of samples taken, which was " + std::to_string(k % 17) +
         ".\n";
  return s + "\nQuestion: which section logged the highest altitude, and how many samples were taken there?\nAnswer:";
}

// the adapter's options (the build's names for them)
void set_adapter(OsmosOptions& o, const Cfg& g, const char* dir) {
  if (!g.passes) return;
  o.recur = dir, o.recur_passes = g.passes, o.recur_cd = g.cd, o.recur_cd_first = g.first;
}

}  // namespace

int main() {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
  const char* ev = std::getenv("OSMOS_TEST_EVO");
  const char* rv = std::getenv("OSMOS_TEST_RECUR_R5A");
  const char* gv = std::getenv("OSMOS_RECUR_GOLDEN");
  const std::string model = ev ? ev : home + "/Models/osmos/osmos-evo/DeepSeek-V4.1-Flash-1017-osmos-evo-A2-00001-of-00005.gguf";
  const std::string adapter = rv ? rv : home + "/Models/looped-dsv41/checkpoints/v41-000060";
  const std::string gdir = gv ? gv : home + "/osmos-oracle/recur-ds4-golden";
  const std::string golden = gdir + "/golden.txt", picks = model.substr(0, model.rfind('/')) + "/osmos-picks.bin";
  const bool write = std::getenv("OSMOS_RECUR_GOLDEN_WRITE") != nullptr;
  if (access(model.c_str(), R_OK) || access((adapter + "/loop.json").c_str(), R_OK) ||
      (!write && access(golden.c_str(), R_OK)))
    return std::printf("[test_recur_ds4_golden] skipped: no osmos-evo pack, adapter or golden file\n"), 77;
  std::printf("[test_recur_ds4_golden] start (%s)\n", write ? "writing the golden file" : "against the golden file");
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model.c_str(), nullptr, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  if (!m) std::fprintf(stderr, "  %s\n", err);
  CHECK(m);
  char gerr[OSMOS_ERR] = "";
  Gguf* gg = gguf_header(model.c_str(), gerr);
  Tokenizer* tok = gg ? tokenizer_create(gg, gerr) : nullptr;
  CHECK(tok);
  std::vector<std::vector<int32_t>> prompts;
  for (const char* p : kPrompts) prompts.push_back(encode(tok, p));
  const std::vector<int32_t> lp = encode(tok, long_text()), turn2 = encode(tok, "\nNow say it in one sentence.\n");
  std::printf("  prompts: 8 short (%zu .. %zu tokens), one of %zu\n", prompts[3].size(), prompts[2].size(), lp.size());
  const double gib = std::getenv("OSMOS_RECUR_GOLDEN_GIB") ? std::atof(std::getenv("OSMOS_RECUR_GOLDEN_GIB")) : 48;
  std::vector<std::string> out;
  std::map<std::string, std::string> stock;  // the stock config's lines by workload (T = 1's bar)
  uint64_t stock_id = 0;
  for (const Cfg& g : kCfgs) {
    OsmosOptions o = {};
    o.max_ctx = kCtx, o.max_tokens = kStep, o.kv_tokens = 4 * kCtx, o.no_guess = true;
    o.budget = (uint64_t) (gib * (double) (1ull << 30));
    o.picks = access(picks.c_str(), R_OK) ? nullptr : picks.c_str();
    set_adapter(o, g, adapter.c_str());
    Ctx c = {nullptr, osmos_facts(m).vocab, {}, ""};
    c.e = osmos_create(m, &o, c.err);
    if (!c.e) std::fprintf(stderr, "  %s: %s\n", g.name, c.err);
    CHECK(c.e);
    c.host.resize(c.V);
    const uint64_t id = osmos_identity(c.e);
    char idl[96];
    std::snprintf(idl, sizeof idl, "%s identity %016llx", g.name, (unsigned long long) id);
    out.push_back(idl);
    if (!g.passes) stock_id = id;
    if (g.passes == 1) CHECK(id == stock_id);  // T = 1: the stock forward's states
    std::vector<OsmosSeq*> s(kStreams);
    for (auto& q : s) CHECK(q = oseq_create(c.e, c.err));
    std::vector<std::pair<std::string, Run>> runs;
    auto add = [&](const std::string& w, const Run& r) { runs.push_back({w, r}); };
    // one stream at a time, then 4 and 8 together: a row's bits its own, whatever it is batched with
    std::vector<Run> one(kStreams);
    for (int i = 0; i < kStreams; i++) {
      CHECK(oseq_reset(s[i], c.err));
      prompt_read(c, s[i], prompts[i], kStep, one[i]);
      decode(c, &s[i], {&one[i]}, kDecode);
      add("s1.p" + std::to_string(i), one[i]);
    }
    for (int S : {4, 8}) {
      std::vector<Run> many(S);
      std::vector<Run*> rp;
      for (int i = 0; i < S; i++) {
        CHECK(oseq_reset(s[i], c.err));
        prompt_read(c, s[i], prompts[i], kStep, many[i]);
        rp.push_back(&many[i]);
      }
      decode(c, s.data(), rp, kDecode);
      for (int i = 0; i < S; i++) {
        add("s" + std::to_string(S) + ".p" + std::to_string(i), many[i]);
        if (many[i].ids != one[i].ids || many[i].logits != one[i].logits)
          std::printf("  %s: %d streams, p%d: not the bits of one stream\n", g.name, S, i);
      }
    }
    // the long prompt in chunks of 4096 and of 1500: the same bits, then its answer
    Run a, b;
    CHECK(oseq_reset(s[0], c.err) && oseq_reset(s[1], c.err));
    prompt_read(c, s[0], lp, kStep, a), prompt_read(c, s[1], lp, kSmallStep, b);
    if (a.ids != b.ids || a.logits != b.logits) std::printf("  %s: the long prompt's two readings part\n", g.name);
    decode(c, &s[0], {&a}, kDecode);
    add("long", a), add("long.1500", b);
    // a state saved and loaded into another sequence; a mark taken and loaded back: each continues as the sequence did
    Run h;
    CHECK(oseq_reset(s[0], c.err) && oseq_reset(s[1], c.err));
    prompt_read(c, s[0], prompts[0], kStep, h);
    decode(c, &s[0], {&h}, kDecode / 2);
    std::vector<uint8_t> st(oseq_state_bytes(s[0])), mk(oseq_mark_bytes(s[0]));
    CHECK(!st.empty() && oseq_save(s[0], st.data(), st.size(), c.err));
    CHECK(!mk.empty() && oseq_mark_save(s[0], mk.data(), mk.size(), c.err));
    Run cont = h, loaded = h, marked = h;
    decode(c, &s[0], {&cont}, kDecode / 2);
    CHECK(oseq_load(s[1], st.data(), st.size(), c.err));
    decode(c, &s[1], {&loaded}, kDecode / 2);
    CHECK(oseq_mark_load(s[0], mk.data(), mk.size(), c.err));
    decode(c, &s[0], {&marked}, kDecode / 2);
    CHECK(loaded.ids == cont.ids && loaded.logits == cont.logits);
    CHECK(marked.ids == cont.ids && marked.logits == cont.logits);
    add("saved", cont);
    // a held conversation's second turn on the same sequence
    Run t2 = cont;
    std::vector<int32_t> next = {cont.ids.back()};  // (the answer's last token, not yet read)
    next.insert(next.end(), turn2.begin(), turn2.end());
    prompt_read(c, s[0], next, kStep, t2);
    decode(c, &s[0], {&t2}, kDecode);
    add("turn2", t2);
    for (auto& [w, r] : runs) {
      const std::string l = line(g.name, w, r);
      out.push_back(l);
      if (!g.passes) stock[w] = l.substr(l.find(' '));
      if (g.passes == 1) CHECK(stock[w] == l.substr(l.find(' ')));  // T = 1: every line the stock one's
    }
    std::printf("  %s: %zu workloads, identity %016llx\n", g.name, runs.size(), (unsigned long long) id);
    for (auto& q : s) oseq_destroy(q);
    osmos_destroy(c.e);
  }
  // a drafter beside the loop: refused by name (the drafter's taps read a layer's one visit)
  {
    OsmosOptions o = {};
    o.max_ctx = kCtx, o.max_tokens = kStep, o.budget = (uint64_t) (gib * (double) (1ull << 30));
    const std::string dspark = model.substr(0, model.rfind('/')) + "/dspark";
    o.drafter = dspark.c_str();
    set_adapter(o, kCfgs[2], adapter.c_str());
    Osmos* e = access((dspark + "/dspark.json").c_str(), R_OK) ? nullptr : osmos_create(m, &o, err);
    CHECK(!e);
    if (!access((dspark + "/dspark.json").c_str(), R_OK)) CHECK(std::strstr(err, "drafter"));
  }
  tokenizer_destroy(tok), gguf_destroy(gg), osmos_close(m);
  if (write) {
    CHECK(!system(("mkdir -p '" + gdir + "'").c_str()));
    FILE* f = std::fopen(golden.c_str(), "w");
    CHECK(f);
    for (auto& l : out) std::fprintf(f, "%s\n", l.c_str());
    std::fclose(f);
    FILE* ids = std::fopen((gdir + "/prompts.txt").c_str(), "w");  // (the server-level checks' prompts)
    CHECK(ids);
    for (size_t i = 0; i <= prompts.size(); i++) {
      const std::vector<int32_t>& p = i < prompts.size() ? prompts[i] : turn2;
      std::fprintf(ids, "%s", i < prompts.size() ? ("p" + std::to_string(i)).c_str() : "turn2");
      for (size_t k = 0; k < p.size(); k++) std::fprintf(ids, "%c%d", k ? ',' : ' ', p[k]);
      std::fprintf(ids, "\n");
    }
    std::fclose(ids);
    return std::printf("[test_recur_ds4_golden] wrote %zu lines to %s\n", out.size(), golden.c_str()), 0;
  }
  FILE* f = std::fopen(golden.c_str(), "r");
  CHECK(f);
  std::vector<std::string> want;
  char buf[1 << 14];
  while (std::fgets(buf, sizeof buf, f)) want.push_back(std::string(buf, std::strcspn(buf, "\n")));
  std::fclose(f);
  int bad = 0;
  for (size_t i = 0; i < out.size() || i < want.size(); i++)
    if (i >= out.size() || i >= want.size() || out[i] != want[i])
      std::printf("  differs: %s\n    golden: %s\n", i < out.size() ? out[i].c_str() : "(none)",
                  i < want.size() ? want[i].c_str() : "(none)"),
          bad++;
  CHECK(!bad);
  std::printf("[test_recur_ds4_golden] ok: %zu lines the golden bits\n", out.size());
  return 0;
}
