// Qwen4-35B-A3B's DFlash2 drafter beside alesha-v3's looped core (docs/recur-q4x-notes.md section 4: a tap reads its
// layer's last visit; Qwen4's hc-mixed taps 19, 23 read layers 20, 24 on the core's last pass, 27, 31, 35 read 28, 32,
// 36 once): drafted greedy output is the plain output, bit for bit - every kept row's logits hashed in the order a
// plain decode hashes them, and the ids - at the stock forward, T = 2 and T = 3, with the drafter's rounds as
// osmos-serve runs them (oseq_draft_all, one verify step of every sequence's rows, oseq_rollback of the rejected
// drafts, oseq_seed_all of the kept rows). one stream alone, four and eight drafting together; a state saved and a
// mark taken right after a round's rejected drafts were rolled back, each continued drafted (the loaded copy reseeded
// from its own steps); a 6-token rollback past them read again drafted; a held second turn. the bar: the same engine's
// plain decode (test_recur_q4x_golden holds the plain bits). the drafter's acceptance a config is said (rounds, drafts,
// accepted, rounds with none accepted), and at every config - beside the loop too - at least kAcceptBar of its drafts
// are accepted: a tap capture that writes nothing fails it (the mutation: the taps zeroed before each seed). this is test_recur_ds4_draft on Qwen4. needs a
// gfx1151, Qwen4-35B-A3B (OSMOS_TEST_QWEN4: its first shard, default ~/Models/qwen4/UD-IQ4_XS/;
// OSMOS_TEST_QWEN4_ENGRAM: an external Engram table), its DFlash2 drafter converted by tools/convert/dflash2_gguf.py (OSMOS_TEST_QWEN4_DFLASH2,
// default ~/Models/qwen4/DFlash2/qwen4-dflash2-q8_0.gguf) and Titus's adapter (OSMOS_TEST_RECUR's
// titus/ckpt_best_alesha_v3); 77 without them. OSMOS_RECUR_GOLDEN_GIB: the build's budget (default 24)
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
#include "../../src/q4x/q4x_impl.h"  // (last: after HIP's headers) - the mutation: the forward's taps
void* oseq_impl(const OsmosSeq* s);   // (src/run/engine_impl.h: the family's sequence)
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

namespace {

// test_recur_ds4_draft's workloads (its golden's: the same prompts, steps, decode length)
constexpr uint32_t kDecode = 24;
constexpr uint32_t kCtx = 16384;
constexpr uint32_t kStep = 4096;
constexpr int kStreams = 8;
constexpr uint32_t kBack = 6;  // the rollback past a drafted run
constexpr double kAcceptBar = 0.4;  // the accepted share of drafts every config holds (the drafter reads its taps)

struct Cfg {
  const char* name;
  uint32_t passes;  // 0: no adapter
};
const Cfg kCfgs[] = {{"stock", 0}, {"t2", 2}, {"t3", 3}};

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

// a sequence's greedy ids and its rows' logits hashed in order (the golden's), the hash after each row kept so a
// rollback can drop rows; fed: the tokens decoded past the prompt's pick
struct Run {
  std::vector<int32_t> ids;
  std::vector<uint64_t> chain;
  uint32_t fed = 0;
  uint64_t logits() const { return chain.empty() ? 1469598103934665603ull : chain.back(); }
  void drop(uint32_t n) { ids.resize(ids.size() - n), chain.resize(chain.size() - n), fed -= n; }
};

struct Stats {  // the drafter's rounds (a round: a drafting sequence's verify)
  uint64_t rounds = 0, drafted = 0, accepted = 0, none = 0;
};

struct Ctx {
  Osmos* e;
  uint32_t V, window;
  std::vector<float> host;
  char err[OSMOS_ERR];
  Stats st;
  bool zero = false;  // the mutation: the step's taps zeroed before each seed (a tap capture that writes nothing)
};

// the mutation's: the forward's whole tap buffer zeroed (the drafter then seeded from it)
void zero_taps(const Ctx& c, OsmosSeq* s) {
  if (!c.zero) return;
  const Q4xForward* f = ((const Q4xSeq*) oseq_impl(s))->f;
  CHECK(f->b.taps && f->n_taps);
  const size_t bytes = (size_t) f->max_tokens * f->n_taps * (size_t) f->w->geo.n_embd * sizeof(float);
  CHECK(hipMemset(f->b.taps, 0, bytes) == hipSuccess && hipDeviceSynchronize() == hipSuccess);
}

void hash_row(Ctx& c, uint32_t row, Run& r) {
  const float* d = osmos_logits(c.e, row);
  CHECK(d && hipMemcpy(c.host.data(), d, c.V * sizeof(float), hipMemcpyDefault) == hipSuccess);
  r.chain.push_back(fnv(r.logits(), c.host.data(), c.V * sizeof(float)));
}

void die(const Ctx& c) { std::fprintf(stderr, "  %s\n", c.err), std::exit(1); }

// a prompt read in chunks (the golden's), its last row's pick the first id; seed: the drafter seeded from the prompt's
// last window (osmos-serve's conv.c: the step that read them the last one)
void prompt_read(Ctx& c, OsmosSeq* s, const std::vector<int32_t>& p, Run& r, bool seed) {
  std::vector<OsmosSeq*> ss(kStep, s);
  const int32_t at = oseq_position(s);
  CHECK(oseq_prompt(s, (uint32_t) at + (uint32_t) p.size()));
  uint32_t n = 0;
  for (uint32_t k = 0; k < p.size(); k += n) {
    n = (uint32_t) p.size() - k < kStep ? (uint32_t) p.size() - k : kStep;
    if (!osmos_read(c.e, ss.data(), p.data() + k, n, c.err)) die(c);
  }
  hash_row(c, n - 1, r);
  int32_t y = -1;
  CHECK(osmos_greedy(c.e, n - 1, 1, &y, c.err));
  r.ids.push_back(y);
  const int32_t end = at + (int32_t) p.size(), lo = end - (int32_t) c.window - 1 > at ? end - (int32_t) c.window - 1 : at;
  if (seed) zero_taps(c, s);
  if (seed && !oseq_seed(s, lo, end, c.err)) die(c);
}

// plain: k greedy steps of one sequence, a row each (the golden's decode)
void plain(Ctx& c, OsmosSeq* s, Run& r, uint32_t k) {
  for (uint32_t i = 0; i < k; i++) {
    const int32_t y = r.ids.back();
    int32_t next = -1;
    if (!osmos_batch(c.e, &s, &y, 1, c.err)) die(c);
    CHECK(osmos_greedy(c.e, 0, 1, &next, c.err));
    hash_row(c, 0, r), r.ids.push_back(next), r.fed++;
  }
}

// drafted: the sequences together until each has decoded `until` tokens past its prompt's pick - a round drafts
// after each ready sequence's last id (oseq_draft_all; a draft run cut where it would pass `until`), verifies every
// sequence's rows in one step, keeps a sequence's rows up to its first rejected draft (their logits hashed, their
// picks its ids: what a plain decode computes at those positions), rolls the rest back and seeds the drafter from
// the kept rows (oseq_seed_all) - a sequence not ready (a loaded state, a rollback's) steps one row and is seeded
void drafted(Ctx& c, const std::vector<OsmosSeq*>& s, const std::vector<Run*>& r, uint32_t until) {
  const uint32_t n = (uint32_t) s.size();
  for (;;) {
    std::vector<uint32_t> go;
    for (uint32_t i = 0; i < n; i++)
      if (r[i]->fed < until) go.push_back(i);
    if (go.empty()) return;
    std::vector<OsmosSeq*> ds;
    std::vector<int32_t> ys;
    std::vector<uint32_t> at;
    for (uint32_t i : go)
      if (oseq_draft_ready(s[i])) ds.push_back(s[i]), ys.push_back(r[i]->ids.back()), at.push_back(i);
    std::vector<int32_t> dr(n * OSMOS_MAX_BLOCK);
    std::vector<int> k(n, 0);
    if (!ds.empty()) {
      std::vector<int32_t> d(ds.size() * OSMOS_MAX_BLOCK);
      std::vector<float> cf(ds.size() * OSMOS_MAX_BLOCK);
      std::vector<int> cnt(ds.size());
      if (!oseq_draft_all(ds.data(), ys.data(), (uint32_t) ds.size(), OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN,
                          (int32_t(*)[OSMOS_MAX_BLOCK]) d.data(), (float(*)[OSMOS_MAX_BLOCK]) cf.data(), cnt.data(),
                          c.err))
        die(c);
      for (size_t j = 0; j < ds.size(); j++) {
        const uint32_t i = at[j], room = until - r[i]->fed - 1;  // (the round's first row: the last id, fed)
        CHECK(cnt[j] >= 0 && cnt[j] <= OSMOS_MAX_BLOCK);
        k[i] = (uint32_t) cnt[j] < room ? cnt[j] : (int) room;
        std::memcpy(&dr[i * OSMOS_MAX_BLOCK], &d[j * OSMOS_MAX_BLOCK], OSMOS_MAX_BLOCK * sizeof(int32_t));
      }
    }
    std::vector<OsmosSeq*> rows;
    std::vector<int32_t> toks;
    std::vector<uint32_t> off(n), pos(n);
    for (uint32_t i : go) {
      off[i] = (uint32_t) toks.size(), pos[i] = (uint32_t) oseq_position(s[i]);
      toks.push_back(r[i]->ids.back()), rows.push_back(s[i]);
      for (int q = 0; q < k[i]; q++) toks.push_back(dr[i * OSMOS_MAX_BLOCK + q]), rows.push_back(s[i]);
    }
    if (!osmos_batch(c.e, rows.data(), toks.data(), (uint32_t) toks.size(), c.err)) die(c);
    std::vector<int32_t> picks(toks.size());
    CHECK(osmos_greedy(c.e, 0, (uint32_t) toks.size(), picks.data(), c.err));
    std::vector<OsmosSeq*> ss;
    std::vector<int32_t> from, to;
    for (uint32_t i : go) {
      int acc = 0;
      while (acc < k[i] && picks[off[i] + acc] == dr[i * OSMOS_MAX_BLOCK + acc]) acc++;
      for (int q = 0; q <= acc; q++) hash_row(c, off[i] + q, *r[i]), r[i]->ids.push_back(picks[off[i] + q]), r[i]->fed++;
      CHECK(oseq_rollback(s[i], (uint32_t) (k[i] - acc)));
      CHECK(oseq_position(s[i]) == (int32_t) (pos[i] + acc + 1));
      ss.push_back(s[i]), from.push_back((int32_t) pos[i]), to.push_back((int32_t) (pos[i] + acc + 1));
      if (k[i]) c.st.rounds++, c.st.drafted += k[i], c.st.accepted += acc, c.st.none += acc == 0;
    }
    zero_taps(c, ss[0]);
    if (!oseq_seed_all(ss.data(), from.data(), to.data(), (uint32_t) ss.size(), c.err)) die(c);
  }
}

std::string line(const char* cfg, const std::string& what, const Run& r) {
  char head[160];
  std::snprintf(head, sizeof head, "%s %s %016llx %zu", cfg, what.c_str(), (unsigned long long) r.logits(),
                r.ids.size());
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

int bad = 0;
void same(const Cfg& g, const std::string& what, const Run& r, const std::map<std::string, std::string>& want) {
  const std::string got = line(g.name, what, r).substr(std::strlen(g.name) + 1 + what.size());
  auto w = want.find(what);
  CHECK(w != want.end());
  if (got != w->second)
    std::printf("  %s %s: drafted differs\n    drafted:%s\n    plain:  %s\n", g.name, what.c_str(), got.c_str(),
                w->second.c_str()),
        bad++;
}

}  // namespace

int main() {
  const std::string home = std::getenv("HOME") ? std::getenv("HOME") : "";
  const char* mv = std::getenv("OSMOS_TEST_QWEN4");
  const char* ev = std::getenv("OSMOS_TEST_QWEN4_ENGRAM");
  const char* dv = std::getenv("OSMOS_TEST_QWEN4_DFLASH2");
  const char* rv = std::getenv("OSMOS_TEST_RECUR");
  const std::string model = mv ? mv : home + "/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
  const std::string drafter = dv ? dv : home + "/Models/qwen4/DFlash2/qwen4-dflash2-q8_0.gguf";
  const std::string adapter =
      std::string(rv ? rv : home + "/osmos-recur-adapters") + "/titus/ckpt_best_alesha_v3.safetensors";
  if (access(model.c_str(), R_OK) || access(drafter.c_str(), R_OK) || access(adapter.c_str(), R_OK) ||
      (ev && access(ev, R_OK)))
    return std::printf("[test_recur_q4x_draft] skipped: no Qwen4-35B-A3B, DFlash2 drafter or adapter\n"), 77;
  std::printf("[test_recur_q4x_draft] start\n");
  std::map<std::string, std::map<std::string, std::string>> want;
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model.c_str(), ev, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  if (!m) std::fprintf(stderr, "  %s\n", err);
  CHECK(m);
  char gerr[OSMOS_ERR] = "";
  Gguf* gg = gguf_header(model.c_str(), gerr);
  Tokenizer* tok = gg ? tokenizer_create(gg, gerr) : nullptr;
  CHECK(tok);
  std::vector<std::vector<int32_t>> prompts;
  for (const char* p : kPrompts) prompts.push_back(encode(tok, p));
  const std::vector<int32_t> turn2 = encode(tok, "\nNow say it in one sentence.\n");
  const double gib = std::getenv("OSMOS_RECUR_GOLDEN_GIB") ? std::atof(std::getenv("OSMOS_RECUR_GOLDEN_GIB")) : 24;
  for (const Cfg& g : kCfgs) {
    OsmosOptions o = {};
    o.max_ctx = kCtx, o.max_tokens = kStep, o.kv_tokens = 4 * kCtx;
    o.budget = (uint64_t) (gib * (double) (1ull << 30));
    o.drafter = drafter.c_str();
    if (g.passes) o.recur = adapter.c_str(), o.recur_passes = g.passes;
    Ctx c = {nullptr, osmos_facts(m).vocab, osmos_facts(m).seed_window, {}, "", {}};
    c.e = osmos_create(m, &o, c.err);
    if (!c.e) std::fprintf(stderr, "  %s: %s\n", g.name, c.err);
    CHECK(c.e && osmos_block(c.e) > 0);
    c.host.resize(c.V);
    std::vector<OsmosSeq*> s(kStreams);
    for (auto& q : s) CHECK(q = oseq_create(c.e, c.err));
    std::map<std::string, std::string>& w = want[g.name];
    {  // the bar: this engine's plain decode, the golden's workloads (a drafter built beside it)
      for (int i = 0; i < kStreams; i++) {
        Run r;
        CHECK(oseq_reset(s[i], c.err));
        prompt_read(c, s[i], prompts[i], r, false), plain(c, s[i], r, kDecode);
        w["s1.p" + std::to_string(i)] = line(g.name, "x", r).substr(std::strlen(g.name) + 2);
        if (!i) {
          w["saved"] = w["s1.p0"];
          std::vector<int32_t> next = {r.ids.back()};
          next.insert(next.end(), turn2.begin(), turn2.end());
          prompt_read(c, s[0], next, r, false), plain(c, s[0], r, kDecode);
          w["turn2"] = line(g.name, "x", r).substr(std::strlen(g.name) + 2);
        }
      }
    }
    // one stream alone, then 4 and 8 drafting together: each the plain bits of its prompt alone
    for (int S : {1, 4, 8}) {
      std::vector<Run> runs(kStreams);
      std::vector<Run*> rp;
      std::vector<OsmosSeq*> ss;
      for (int i = 0; i < kStreams; i++) {
        CHECK(oseq_reset(s[i], c.err));
        prompt_read(c, s[i], prompts[i], runs[i], true);
        if (S > 1) rp.push_back(&runs[i]), ss.push_back(s[i]);
        else drafted(c, {s[i]}, {&runs[i]}, kDecode);
        if (S > 1 && (int) rp.size() == S) break;
      }
      if (S > 1) drafted(c, ss, rp, kDecode);
      for (int i = 0; i < (S > 1 ? S : kStreams); i++) same(g, "s1.p" + std::to_string(i), runs[i], w);
      std::printf("  %s: %d stream%s drafted, the plain bits\n", g.name, S, S > 1 ? "s" : "");
    }
    // a state saved and a mark taken right after a round's rejected drafts went back; each continued drafted; then a
    // rollback of kBack tokens read again drafted; then a held second turn
    Run h;
    CHECK(oseq_reset(s[0], c.err) && oseq_reset(s[1], c.err));
    prompt_read(c, s[0], prompts[0], h, true);
    drafted(c, {s[0]}, {&h}, kDecode / 2);
    std::vector<uint8_t> st(oseq_state_bytes(s[0])), mk(oseq_mark_bytes(s[0]));
    CHECK(!st.empty() && oseq_save(s[0], st.data(), st.size(), c.err));
    CHECK(!mk.empty() && oseq_mark_save(s[0], mk.data(), mk.size(), c.err));
    Run cont = h, loaded = h, marked = h;
    drafted(c, {s[0]}, {&cont}, kDecode);
    same(g, "saved", cont, w);
    CHECK(oseq_load(s[1], st.data(), st.size(), c.err));
    drafted(c, {s[1]}, {&loaded}, kDecode);
    same(g, "saved", loaded, w);
    CHECK(oseq_mark_load(s[0], mk.data(), mk.size(), c.err));
    drafted(c, {s[0]}, {&marked}, kDecode);
    same(g, "saved", marked, w);
    CHECK(oseq_reach(s[0]) >= kBack && oseq_rollback(s[0], kBack));
    marked.drop(kBack);
    drafted(c, {s[0]}, {&marked}, kDecode);
    same(g, "saved", marked, w);
    std::printf("  %s: a saved state, a mark and a %u-token rollback, each continued drafted: the plain bits\n", g.name,
                kBack);
    Run t2 = marked;
    std::vector<int32_t> next = {t2.ids.back()};
    next.insert(next.end(), turn2.begin(), turn2.end());
    t2.fed = 0;
    prompt_read(c, s[0], next, t2, true);
    drafted(c, {s[0]}, {&t2}, kDecode);
    same(g, "turn2", t2, w);
    std::printf("  %s: a held second turn drafted: the plain bits\n", g.name);
    std::printf("  %s: DFlash2 rounds %llu, drafted %llu, accepted %llu (%.2f a round, %.1f%%), none accepted %llu "
                "(%.1f%% of rounds)\n",
                g.name, (unsigned long long) c.st.rounds, (unsigned long long) c.st.drafted,
                (unsigned long long) c.st.accepted, c.st.rounds ? (double) c.st.accepted / c.st.rounds : 0.0,
                c.st.drafted ? 100.0 * c.st.accepted / c.st.drafted : 0.0, (unsigned long long) c.st.none,
                c.st.rounds ? 100.0 * c.st.none / c.st.rounds : 0.0);
    // the bar at every config, beside the loop too: it drafted, and at least kAcceptBar of its drafts were accepted
    // (measured 59 % stock, 66 % T 2, 63 % T 3 with RadixArk's drafter). the mutation: the same engine, one stream,
    // the drafter seeded from zeroed taps (a tap capture that writes nothing) - its drafts are still verified (the
    // plain bits), and its acceptance falls under the bar
    const bool held = c.st.rounds > 0 && c.st.accepted >= kAcceptBar * c.st.drafted;
    {
      Ctx z = c;
      z.st = Stats(), z.zero = true;
      Run m;
      CHECK(oseq_reset(s[0], z.err));
      prompt_read(z, s[0], prompts[0], m, true);
      drafted(z, {s[0]}, {&m}, kDecode);
      same(g, "s1.p0", m, w);
      std::printf("  %s: the mutation (taps zeroed): rounds %llu, drafted %llu, accepted %llu (%.1f%%), under the "
                  "bar of %.0f%%\n",
                  g.name, (unsigned long long) z.st.rounds, (unsigned long long) z.st.drafted,
                  (unsigned long long) z.st.accepted, z.st.drafted ? 100.0 * z.st.accepted / z.st.drafted : 0.0,
                  100 * kAcceptBar);
      CHECK(z.st.accepted < kAcceptBar * z.st.drafted);
    }
    CHECK(held);
    for (auto& q : s) oseq_destroy(q);
    osmos_destroy(c.e);
  }
  tokenizer_destroy(tok), gguf_destroy(gg), osmos_close(m);
  CHECK(!bad);
  std::printf("[test_recur_q4x_draft] ok: drafted == plain at stock, T 2 and T 3\n");
  return 0;
}
