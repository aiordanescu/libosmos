// Qwen4-35B-A3B's forward against its golden outputs (DESIGN.md, "the recur module"): greedy ids and every step's
// logits bits, hashed - one stream and eight short prompts, four and eight batched, a 6K-token prompt read in two chunk
// sizes, a state saved and loaded, a mark, a rollback, a held two-turn conversation. the golden file was written by
// the build before the q4x forward took the module: every line of it the same bits is "no behaviour change". its
// lines are keyed ("<config> <workload>"): a config the file does not hold is checked for its properties alone.
// OSMOS_RECUR_GOLDEN_WRITE=1 writes it (~/osmos-oracle/recur-q4x-golden/golden.txt, or OSMOS_RECUR_GOLDEN's dir);
// OSMOS_RECUR_GOLDEN_WRITE=<name>.txt writes that file of the dir instead (the looped configs' bits, written once
// they run, held by the builds after). every golden*.txt of the dir is read.
// properties checked whatever the file says: a row's bits whatever it is batched with, a prompt's whatever its chunks,
// a loaded state, a mark and a rollback continue as the sequence did; an adapter at T = 1 the stock bits and identity,
// and "gate 0" - an adapter whose every bridge gate is zero (tools/convert/recur_zero_gates.py), each pass then the
// first again in its own state slots - the stock bits at T = 2 and 3 (schedule, slots, rings, rollback, parts), its
// identity not stock's. Loop4-HC v3.0 (0xBakeer, Apache-2.0) at T = 3, Uniform and Prompt-Split, LoopCD off and
// 0.15: its properties, and Prompt-Split's own - every prompt's last row (its first token's logits) the stock bits, the
// passes after the first unbridged for a prompt's rows; T = 1 the stock bits whatever the mode; a state saved by one
// config's engine loaded by another's iff their identities are one (a mode's states not the other's). needs a
// gfx1151 and Qwen4-35B-A3B (OSMOS_TEST_QWEN4: its first shard, default
// ~/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf); 77 without it. adapters under
// OSMOS_TEST_RECUR (~/osmos-recur-adapters), the zeroed copies under OSMOS_TEST_RECUR_GEN (~/osmos-oracle/recur-gen:
// titus-zero/, l4hc-zero/); a config whose adapter is not there skipped, said. OSMOS_RECUR_GOLDEN_CFGS: the configs
// to run (comma-separated names; default every one). tests/gpu/test_recur_q38_golden.hip is this test on
// Qwen3.8-Flash-Next (RECUR_GOLDEN_Q38: its model, golden directory, adapters and configs below).
// OSMOS_TEST_QWEN4_ENGRAM: an external Engram table (osmos-serve's --engram) for a model whose first shard comes
// without its table's (ISTA-DASLab's GSQ-RCO builds: the n-gram table shipped apart).
#include <hip/hip_runtime.h>

#include <dirent.h>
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

constexpr uint32_t kDecode = 24;      // greedy tokens a workload
constexpr uint32_t kCtx = 16384;      // the 6K prompt and its answer, with room
constexpr uint32_t kStep = 4096;      // a prompt's chunk (the packs' max_tokens)
constexpr uint32_t kSmallStep = 1500; // the long prompt's second reading: chunks that part sub-batches elsewhere
constexpr uint32_t kBack = 6;         // a rollback's tokens (under the family's Q4X_MAX_BACK)
constexpr int kStreams = 8;

struct Cfg {
  const char* name;
  const char* adapter;  // the adapter's path under OSMOS_TEST_RECUR, "@gen/..." under OSMOS_TEST_RECUR_GEN (NULL: none)
  uint32_t passes;
  float cd;
  bool first;
  bool stock;  // every workload the stock bits (T = 1, gate 0)
  bool split;  // Prompt-Split (Loop4-HC's)
};
#ifdef RECUR_GOLDEN_Q38
// Qwen3.8-Flash-Next UD-IQ3_XXS (OSMOS_TEST_QWEN38), every expert resident; alesha-pro's adapter and Jason Titus's
// (sliderforthewin's) under OSMOS_TEST_RECUR_Q38 (else OSMOS_TEST_RECUR's qwen38/): alesha/, titus/
#define GOLDEN_NAME "test_recur_q38_golden"
#define GOLDEN_MODEL "Qwen3.8-Flash-Next"
#define GOLDEN_MODEL_ENV "OSMOS_TEST_QWEN38"
#define GOLDEN_MODEL_PATH "/Models/qwen38/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf"
#define GOLDEN_DIR "/osmos-oracle/recur-q38-golden"
#define GOLDEN_ADAPTERS_ENV "OSMOS_TEST_RECUR_Q38"
#define GOLDEN_ADAPTERS_SUB "/qwen38"
#define GOLDEN_GIB 0  // (a budget of 0: every expert resident)
const Cfg kCfgs[] = {
    {"stock", nullptr, 0, 0, false, true, false},
    {"a1", "alesha/ckpt_final.safetensors", 1, 0, false, true, false},
    {"s1", "titus/ckpt_final.safetensors", 1, 0, false, true, false},
    {"az2", "@gen/q38-alesha-zero/ckpt_final.safetensors", 2, 0, false, true, false},
    {"az3", "@gen/q38-alesha-zero/ckpt_final.safetensors", 3, 0, false, true, false},
    {"sz2", "@gen/q38-titus-zero/ckpt_final.safetensors", 2, 0, false, true, false},
    {"a2", "alesha/ckpt_final.safetensors", 2, 0, false, false, false},
    {"a3", "alesha/ckpt_final.safetensors", 3, 0, false, false, false},
    {"a4", "alesha/ckpt_final.safetensors", 4, 0, false, false, false},
    {"s2", "titus/ckpt_final.safetensors", 2, 0, false, false, false},
    {"s3", "titus/ckpt_final.safetensors", 3, 0, false, false, false},
};
#else
#define GOLDEN_NAME "test_recur_q4x_golden"
#define GOLDEN_MODEL "Qwen4-35B-A3B"
#define GOLDEN_MODEL_ENV "OSMOS_TEST_QWEN4"
#define GOLDEN_MODEL_PATH "/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
#define GOLDEN_DIR "/osmos-oracle/recur-q4x-golden"
#define GOLDEN_ADAPTERS_ENV "OSMOS_TEST_RECUR"
#define GOLDEN_ADAPTERS_SUB ""
#define GOLDEN_GIB 48
#define L4HC "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors"
const Cfg kCfgs[] = {
    {"stock", nullptr, 0, 0, false, true, false},
    {"t1", "titus/ckpt_best_alesha_v3.safetensors", 1, 0, false, true, false},
    {"z2", "@gen/titus-zero/ckpt_best_alesha_v3.safetensors", 2, 0, false, true, false},
    {"z3", "@gen/titus-zero/ckpt_best_alesha_v3.safetensors", 3, 0, false, true, false},
    {"lz3", "@gen/l4hc-zero/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors", 3, 0, false, true, false},
    {"t2", "titus/ckpt_best_alesha_v3.safetensors", 2, 0, false, false, false},
    {"t3", "titus/ckpt_best_alesha_v3.safetensors", 3, 0, false, false, false},
    {"t3cd", "titus/ckpt_best_alesha_v3.safetensors", 3, 0.3f, true, false, false},  // (LoopCD per stream, ref first)
    {"x1", "xupremix/ckpt_final.safetensors", 1, 0, false, true, false},
    {"x2", "xupremix/ckpt_final.safetensors", 2, 0, false, false, false},
    {"x3", "xupremix/ckpt_final.safetensors", 3, 0, false, false, false},
    {"l1", L4HC, 1, 0, false, true, true},
    {"l3", L4HC, 3, 0, false, false, false},  // (each next to the config one mode apart: its state refused by mode)
    {"p3", L4HC, 3, 0, false, false, true},
    {"l3cd", L4HC, 3, 0.15f, true, false, false},
    {"p3cd", L4HC, 3, 0.15f, true, false, true},
};
#endif

// a run's ids as text (a look at what a config writes: not checked)
std::string text_of(const Tokenizer* t, const std::vector<int32_t>& ids) {
  std::string s;
  char piece[TOKENIZER_PIECE_MAX];
  for (int32_t id : ids) {
    const int n = tokenizer_piece(t, id, false, piece);
    if (n > 0) s.append(piece, (size_t) n);
  }
  for (char& c : s)
    if (c == '\n') c = ' ';
  return s;
}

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
  uint64_t first = 0;  // its prompt's last row alone (the first token's logits)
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

// a prompt read in chunks of `step`, its last row's pick the first id
int32_t prompt_read(Ctx& c, OsmosSeq* s, const std::vector<int32_t>& p, uint32_t step, Run& r) {
  std::vector<OsmosSeq*> ss(step, s);
  CHECK(oseq_prompt(s, (uint32_t) oseq_position(s) + (uint32_t) p.size()));
  uint32_t n = 0;
  for (uint32_t at = 0; at < p.size(); at += n) {
    n = (uint32_t) p.size() - at < step ? (uint32_t) p.size() - at : step;
    if (!osmos_read(c.e, ss.data(), p.data() + at, n, c.err)) std::fprintf(stderr, "  %s\n", c.err), std::exit(1);
  }
  hash_row(c, n - 1, r);
  if (!r.first) {
    Run one;
    hash_row(c, n - 1, one);
    r.first = one.logits;
  }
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

std::string key(const std::string& l) {  // "<config> <workload>"
  const size_t a = l.find(' '), b = a == std::string::npos ? a : l.find(' ', a + 1);
  return l.substr(0, b);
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

bool wanted(const char* name) {
  const char* v = std::getenv("OSMOS_RECUR_GOLDEN_CFGS");
  if (!v) return true;
  const std::string list = "," + std::string(v) + ",";
  return list.find("," + std::string(name) + ",") != std::string::npos;
}

}  // namespace

int main() {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
  const char* mv = std::getenv(GOLDEN_MODEL_ENV);
  const char* qv = std::getenv(GOLDEN_ADAPTERS_ENV);  // (Qwen4's: OSMOS_TEST_RECUR itself)
  const char* rv = std::getenv("OSMOS_TEST_RECUR");
  const char* xv = std::getenv("OSMOS_TEST_RECUR_GEN");
  const char* gv = std::getenv("OSMOS_RECUR_GOLDEN");
  const std::string model = mv ? mv : home + GOLDEN_MODEL_PATH;
  const std::string adapters = qv ? qv : (rv ? std::string(rv) : home + "/osmos-recur-adapters") + GOLDEN_ADAPTERS_SUB;
  const std::string gen = xv ? xv : home + "/osmos-oracle/recur-gen";
  const std::string gdir = gv ? gv : home + GOLDEN_DIR;
  const char* wv = std::getenv("OSMOS_RECUR_GOLDEN_WRITE");
  const bool write = wv != nullptr;
  const size_t wn = wv ? std::strlen(wv) : 0;
  const std::string wname = wn > 4 && !std::strcmp(wv + wn - 4, ".txt") ? wv : "golden.txt";
  const std::string golden = gdir + "/" + (write ? wname : "golden.txt");
  int ndev = 0;
  if (access(model.c_str(), R_OK) || (!write && access(golden.c_str(), R_OK)) || hipGetDeviceCount(&ndev) != hipSuccess ||
      !ndev)
    return std::printf("[%s] skipped: no %s, golden file or GPU\n", GOLDEN_NAME, GOLDEN_MODEL), 77;
  std::printf("[%s] start (%s)\n", GOLDEN_NAME, write ? "writing the golden file" : "against the golden file");
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model.c_str(), std::getenv("OSMOS_TEST_QWEN4_ENGRAM"), nullptr, nullptr};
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
  const double gib = std::getenv("OSMOS_RECUR_GOLDEN_GIB") ? std::atof(std::getenv("OSMOS_RECUR_GOLDEN_GIB")) : GOLDEN_GIB;
  std::vector<std::string> out;
  std::map<std::string, std::string> stock;  // the stock config's lines by workload (T = 1's bar)
  std::map<std::string, std::pair<uint64_t, int32_t>> stock_first;  // its prompts' last rows and first ids
  std::vector<uint8_t> prev_state;  // the config before's saved state, and its identity
  uint64_t prev_id = 0;
  uint64_t stock_id = 0;
  int bad = 0;
  for (const Cfg& g : kCfgs) {
    if (!wanted(g.name)) continue;
    OsmosOptions o = {};
    o.max_ctx = kCtx, o.max_tokens = kStep, o.kv_tokens = 4 * kCtx;
    o.budget = (uint64_t) (gib * (double) (1ull << 30));
    const std::string ad = !g.adapter ? ""
                           : !std::strncmp(g.adapter, "@gen/", 5) ? gen + "/" + (g.adapter + 5)
                                                                   : adapters + "/" + g.adapter;
    if (g.adapter) {
      if (access(ad.c_str(), R_OK)) {
        std::printf("  %s: skipped (no %s)\n", g.name, ad.c_str());
        continue;
      }
      o.recur = ad.c_str(), o.recur_passes = g.passes, o.recur_cd = g.cd, o.recur_cd_first = g.first;
      o.recur_prompt_split = g.split;
    }
    Ctx c = {nullptr, osmos_facts(m).vocab, {}, ""};
    c.e = osmos_create(m, &o, c.err);
    if (!c.e) std::fprintf(stderr, "  %s: %s\n", g.name, c.err);
    CHECK(c.e);
    c.host.resize(c.V);
    const uint64_t id = osmos_identity(c.e);
    char idl[96];
    std::snprintf(idl, sizeof idl, "%s identity %016llx", g.name, (unsigned long long) id);
    out.push_back(idl);
    if (!g.adapter) stock_id = id;
    if (g.adapter && g.passes == 1 && stock_id) CHECK(id == stock_id);  // T = 1: the stock forward's states
    if (g.adapter && g.passes > 1) CHECK(id != stock_id);                // a looped build's states are not stock's
    if (g.adapter) std::printf("  %s: %s, T %u%s\n", g.name, ad.c_str(), g.passes, g.split ? ", Prompt-Split" : "");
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
          std::printf("  %s: %d streams, p%d: not the bits of one stream\n", g.name, S, i), bad++;
      }
    }
    // the long prompt in chunks of 4096 and of 1500: the same bits, then its answer
    Run a, b;
    CHECK(oseq_reset(s[0], c.err) && oseq_reset(s[1], c.err));
    prompt_read(c, s[0], lp, kStep, a), prompt_read(c, s[1], lp, kSmallStep, b);
    if (a.ids != b.ids || a.logits != b.logits) std::printf("  %s: the long prompt's two readings part\n", g.name), bad++;
    decode(c, &s[0], {&a}, kDecode);
    add("long", a), add("long.1500", b);
    // a state saved and loaded into another sequence; a mark taken and loaded back; kBack tokens decoded and rolled
    // back: each continues as the sequence did
    Run h;
    CHECK(oseq_reset(s[0], c.err) && oseq_reset(s[1], c.err));
    prompt_read(c, s[0], prompts[0], kStep, h);
    decode(c, &s[0], {&h}, kDecode / 2);
    std::vector<uint8_t> st(oseq_state_bytes(s[0])), mk(oseq_mark_bytes(s[0]));
    CHECK(!st.empty() && oseq_save(s[0], st.data(), st.size(), c.err));
    CHECK(!mk.empty() && oseq_mark_save(s[0], mk.data(), mk.size(), c.err));
    Run cont = h, loaded = h, marked = h, rolled = h, ahead = h;
    decode(c, &s[0], {&cont}, kDecode / 2);
    CHECK(oseq_load(s[1], st.data(), st.size(), c.err));
    decode(c, &s[1], {&loaded}, kDecode / 2);
    CHECK(oseq_mark_load(s[0], mk.data(), mk.size(), c.err));
    decode(c, &s[0], {&marked}, kDecode / 2);
    CHECK(oseq_load(s[0], st.data(), st.size(), c.err));
    decode(c, &s[0], {&ahead}, kBack);
    CHECK(oseq_rollback(s[0], kBack));
    decode(c, &s[0], {&rolled}, kDecode / 2);
    CHECK(loaded.ids == cont.ids && loaded.logits == cont.logits);
    CHECK(marked.ids == cont.ids && marked.logits == cont.logits);
    CHECK(rolled.ids == cont.ids && rolled.logits == cont.logits);
    add("saved", cont);
    if (!prev_state.empty()) {  // the config before's state: loaded iff the identities are one
      const bool took = oseq_load(s[2], prev_state.data(), prev_state.size(), c.err);
      if (took != (prev_id == id))
        std::printf("  %s: the config before's state %s\n", g.name, took ? "loaded across identities" : "refused"), bad++;
    }
    prev_state = st, prev_id = id;
    // a held conversation's second turn on the same sequence (where the rollback's run left it: the answer's end)
    Run t2 = cont;
    std::vector<int32_t> next = {cont.ids.back()};  // (the answer's last token, not yet read)
    next.insert(next.end(), turn2.begin(), turn2.end());
    prompt_read(c, s[0], next, kStep, t2);
    decode(c, &s[0], {&t2}, kDecode);
    add("turn2", t2);
    bool moved = false;
    for (auto& [w, r] : runs) {
      if (w == "turn2" || w == "saved") continue;  // (their first rows a decode's: the prompts' alone here)
      if (!g.adapter) stock_first[w] = {r.first, r.ids[0]};
      const auto f = stock_first.find(w);
      if (f == stock_first.end()) continue;
      moved = moved || f->second.first != r.first;
      if (g.split && (f->second.first != r.first || f->second.second != r.ids[0]))  // Prompt-Split: unbridged
        std::printf("  %s %s: a prompt's last row not the stock bits\n", g.name, w.c_str()), bad++;
    }
    if (g.adapter && !g.stock && !g.split && !moved)
      std::printf("  %s: no prompt's last row moved by the bridges\n", g.name), bad++;
    for (auto& [w, r] : runs) {
      const std::string l = line(g.name, w, r);
      out.push_back(l);
      if (!g.adapter) stock[w] = l.substr(l.find(' '));
      if (g.adapter && g.stock && stock.count(w) && stock[w] != l.substr(l.find(' ')))
        std::printf("  %s %s: not the stock bits\n", g.name, w.c_str()), bad++;  // T = 1, gate 0: every line stock's
    }
    std::printf("  %s: %zu workloads, identity %016llx\n", g.name, runs.size(), (unsigned long long) id);
    std::printf("    p0: %s\n    p5: %s\n", text_of(tok, one[0].ids).c_str(), text_of(tok, one[5].ids).c_str());
    for (auto& q : s) oseq_destroy(q);
    osmos_destroy(c.e);
  }
  tokenizer_destroy(tok), gguf_destroy(gg), osmos_close(m);
  CHECK(!bad);
  if (write) {
    CHECK(!system(("mkdir -p '" + gdir + "'").c_str()));
    FILE* f = std::fopen(golden.c_str(), "w");
    CHECK(f);
    for (auto& l : out) std::fprintf(f, "%s\n", l.c_str());
    std::fclose(f);
    if (wname != "golden.txt")
      return std::printf("[%s] wrote %zu lines to %s\n", GOLDEN_NAME, out.size(), golden.c_str()), 0;
    FILE* ids = std::fopen((gdir + "/prompts.txt").c_str(), "w");  // (the server-level checks' prompts)
    CHECK(ids);
    for (size_t i = 0; i <= prompts.size(); i++) {
      const std::vector<int32_t>& p = i < prompts.size() ? prompts[i] : turn2;
      std::fprintf(ids, "%s", i < prompts.size() ? ("p" + std::to_string(i)).c_str() : "turn2");
      for (size_t k = 0; k < p.size(); k++) std::fprintf(ids, "%c%d", k ? ',' : ' ', p[k]);
      std::fprintf(ids, "\n");
    }
    std::fprintf(ids, "long");
    for (size_t k = 0; k < lp.size(); k++) std::fprintf(ids, "%c%d", k ? ',' : ' ', lp[k]);
    std::fprintf(ids, "\n");
    std::fclose(ids);
    return std::printf("[%s] wrote %zu lines to %s\n", GOLDEN_NAME, out.size(), golden.c_str()), 0;
  }
  std::map<std::string, std::string> want;  // every golden*.txt's lines by key
  DIR* dir = opendir(gdir.c_str());
  CHECK(dir);
  for (dirent* e; (e = readdir(dir));) {
    const std::string n = e->d_name;
    if (n.compare(0, 6, "golden") || n.size() < 10 || n.compare(n.size() - 4, 4, ".txt")) continue;
    FILE* f = std::fopen((gdir + "/" + n).c_str(), "r");
    CHECK(f);
    char buf[1 << 14];
    while (std::fgets(buf, sizeof buf, f)) {
      const std::string l(buf, std::strcspn(buf, "\n"));
      CHECK(!want.count(key(l)) || want[key(l)] == l);  // (a key in two files: the same line)
      want[key(l)] = l;
    }
    std::fclose(f);
  }
  closedir(dir);
  size_t held = 0, fresh = 0;
  std::map<std::string, bool> seen;
  for (const std::string& l : out) {
    const auto w = want.find(key(l));
    seen[key(l)] = true;
    if (w == want.end())
      fresh++;
    else if (w->second != l)
      std::printf("  differs: %s\n    golden: %s\n", l.c_str(), w->second.c_str()), bad++;
    else
      held++;
  }
  for (const auto& [k, l] : want)  // every golden line of a config this run ran
    if (!seen.count(k) && wanted(k.substr(0, k.find(' ')).c_str())) {
      bool ran = false;
      for (const std::string& o : out) ran = ran || o.compare(0, k.find(' ') + 1, k.substr(0, k.find(' ') + 1)) == 0;
      if (ran) std::printf("  missing: %s\n", l.c_str()), bad++;
    }
  CHECK(!bad);
  std::printf("[%s] ok: %zu lines the golden bits, %zu not in it\n", GOLDEN_NAME, held, fresh);
  return 0;
}
