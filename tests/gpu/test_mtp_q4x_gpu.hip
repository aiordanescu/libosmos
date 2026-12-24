// Qwen's drafters as the engine's - the MTP head (q4x_mtp_*), then DFlash2 (q4x_dflash_*), each where its file is
// (osmos/run/engine.h): a prompt of real text, then greedy decode
// two ways on one engine - plain (a token a step) and drafted (the server's rounds: drafts after y, [y, drafts] one
// step, the agreeing prefix kept, the rest rolled back, the kept positions seeded) - the same tokens, every one;
// the acceptance printed; then three sequences at their own positions drafting at once (oseq_draft_all), under the
// engine's floors (some stopping early) and none (the first at the context's end after 3, the others - under the
// floors alone - their whole block, their rows moved up past it): each one's drafts, confidences and count
// the bits of its own oseq_draft. the MTP head twice: its drafts a round by their cost (the default), then under the
// floors alone (no_draft_depth) - each drafted the bits of plain, and at 16 positions the first's drafts a prefix of
// the second's, their confidences the same bits (the rule only stops a round early); then the same for Qwen4-35B-A3B's
// own head (inline), where its UD-IQ4_XS set is. needs a gfx1151, the UD-IQ3_XXS set and a drafter (the shared MTP
// head, or tools/convert/dflash2_gguf.py's DFlash2: ~81 GB of GPU memory), the dump's ids; skipped (77) without them.
#include "q4x_ref.h"

extern "C" {
#include "../../src/q4x/q4x_geo.h"
#include "osmos/q4x/forward.h"
#include "osmos/run/engine.h"
#include "osmos/text/tokenizer.h"
}

constexpr uint32_t kCtx = 1024, kStep = 256, kPrompt = 200, kGen = 96;
constexpr const char* kMtp = "%s/Models/qwen38/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
constexpr const char* kDflash = "%s/Models/qwen38/DFlash2/dflash2-Q8_0.gguf";
constexpr const char* kQwen4 = "%s/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
constexpr const char* kQwen4Q4 = "%s/Models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
constexpr const char* kQwen4Mtp = "%s/Models/qwen4-35b-a3b/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf";
constexpr const char* kQwen4Dflash = "%s/Models/qwen4-35b-a3b/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf";

static std::vector<int32_t> dump_ids() {
  FILE* f = std::fopen((home_path(kQwenDump) + "/ids.txt").c_str(), "r");
  std::vector<int32_t> v;
  for (int32_t x; f && std::fscanf(f, "%d,", &x) == 1;) v.push_back(x);
  if (f) std::fclose(f);
  return v;
}

static std::vector<int32_t> prompt_ids(const std::string& gguf_path) {
  std::vector<int32_t> v = dump_ids();
  if (v.size() >= kPrompt) return v;
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_header(gguf_path.c_str(), err);
  Tokenizer* tk = g ? tokenizer_create(g, err) : nullptr;
  CHECK(tk);
  static const char kText[] =
      "Write a concise C function that performs binary search on a sorted array of 32-bit signed integers and "
      "returns the index of the target element or -1 if the target is not present. Include careful handling of "
      "midpoint overflow using lo + (hi - lo) / 2, explain the loop invariant, and trace an example with an array "
      "of eight elements. Then show how the same pattern generalizes to finding the lower bound of a range of "
      "duplicate keys in a sorted table, and discuss cache locality versus branch prediction on modern CPUs. "
      "Keep the code clean, idiomatic, and free of undefined behavior across empty arrays and boundary values. "
      "Also provide a small set of unit test assertions covering empty input, single-element arrays, missing keys "
      "below the minimum, missing keys above the maximum, and targets at every position in the array.\n\n```c\n"
      "#include <stddef.h>\n#include <stdint.h>\n\nint binary_search(const int32_t *a, size_t n, int32_t key) {\n"
      "  size_t lo = 0, hi = n;\n  while (lo < hi) {\n    size_t mid = lo + (hi - lo) / 2;\n"
      "    if (a[mid] < key) lo = mid + 1;\n    else if (a[mid] > key) hi = mid;\n    else return (int)mid;\n"
      "  }\n  return -1;\n}\n```\n";
  v.resize(1024);
  int n = tokenizer_encode(tk, kText, std::strlen(kText), false, v.data(), (int) v.size());
  CHECK(n > 0);
  v.resize((size_t) n);
  while (v.size() < kPrompt + 64) v.insert(v.end(), v.begin(), v.begin() + n);
  tokenizer_destroy(tk);
  gguf_destroy(g);
  return v;
}

static int32_t prompt(Osmos* e, OsmosSeq* s, const std::vector<int32_t>& ids, bool seed, uint32_t from = 0,
                      uint32_t n = kPrompt) {
  char err[OSMOS_ERR] = "";
  std::vector<OsmosSeq*> ss(n, s);
  CHECK(osmos_batch(e, ss.data(), ids.data() + from, n, err));
  CHECK(!seed || oseq_seed(s, 0, (int32_t) n, err));
  int32_t y;
  CHECK(osmos_greedy(e, n - 1, 1, &y, err));
  return y;
}

// a sequence 3 positions short of the context (the dump's ids over and over, a step of kStep at a time, each seeded):
// its drafts cut at the context's end while the others' go on
static int32_t near_the_end(Osmos* e, OsmosSeq* s, const std::vector<int32_t>& ids) {
  char err[OSMOS_ERR] = "";
  std::vector<int32_t> toks(kCtx - 3);
  for (size_t i = 0; i < toks.size(); i++) toks[i] = ids[i % kPrompt];
  int32_t y = -1;
  for (uint32_t at = 0; at < toks.size(); at += kStep) {
    const uint32_t n = toks.size() - at < kStep ? (uint32_t) (toks.size() - at) : kStep;
    std::vector<OsmosSeq*> ss(n, s);
    CHECK(osmos_batch(e, ss.data(), toks.data() + at, n, err) && oseq_seed(s, (int32_t) at, (int32_t) (at + n), err));
    CHECK(osmos_greedy(e, n - 1, 1, &y, err));
  }
  return y;
}

// three sequences drafting at once against each alone: the first 3 short of the context (or a prompt of 200), then
// prompts of 150 and 120 from their own offsets
static void drafted_together(Osmos* e, const std::vector<int32_t>& ids, float conf_min, float cum_min, bool end) {
  char err[OSMOS_ERR] = "";
  OsmosSeq* s[3];
  int32_t y[3];
  const uint32_t from[3] = {0, 30, 56}, len[3] = {200, 150, 120};
  for (int i = 0; i < 3; i++)
    s[i] = oseq_create(e, err),
    y[i] = i == 0 && end ? near_the_end(e, s[i], ids) : prompt(e, s[i], ids, true, from[i], len[i]);
  int32_t all[3][OSMOS_MAX_BLOCK] = {}, one[OSMOS_MAX_BLOCK];
  float cf[3][OSMOS_MAX_BLOCK] = {}, c1[OSMOS_MAX_BLOCK];
  int cnt[3], drafted = 0;
  CHECK(oseq_draft_all(s, y, 3, conf_min, cum_min, all, cf, cnt, err));
  OsmosSeq* twice[] = {s[0], s[1], s[0]};
  int32_t scratch[3][OSMOS_MAX_BLOCK];
  float sc[3][OSMOS_MAX_BLOCK];
  int sn[3];
  CHECK(!oseq_draft_all(twice, y, 3, conf_min, cum_min, scratch, sc, sn, err));  // a sequence twice
  for (int i = 0; i < 3; i++) {
    const int k = oseq_draft(s[i], y[i], conf_min, cum_min, one, c1, err);
    CHECK(k == cnt[i] && std::memcmp(one, all[i], k * 4) == 0 && std::memcmp(c1, cf[i], k * 4) == 0);
    drafted += k;
  }
  std::printf("  three sequences drafting at once (floors %.2f / %.2f): %d, %d, %d drafts - each the bits of its "
              "own\n", conf_min, cum_min, cnt[0], cnt[1], cnt[2]);
  CHECK(drafted > 0);
  for (int i = 0; i < 3; i++) oseq_destroy(s[i]);
}

// 0.9.2: the MTP head's drafts after a state taken back into a sequence that held another conversation (the slots'
// load), and after a mark gone back to past later tokens - each the bits of the conversation never set aside (its
// head's cache, indexer and pending h the state's: before, the head attended the other conversation's rows)
static void restored(Osmos* e, const std::vector<int32_t>& ids) {
  char err[OSMOS_ERR] = "";
  int32_t ref[OSMOS_MAX_BLOCK], got[OSMOS_MAX_BLOCK];
  float rc[OSMOS_MAX_BLOCK], gc[OSMOS_MAX_BLOCK];
  OsmosSeq* a = oseq_create(e, err);
  const int32_t y = prompt(e, a, ids, true);
  const int k = oseq_draft(a, y, 0.0f, 0.0f, ref, rc, err);
  CHECK(k > 0);
  std::vector<uint8_t> st(oseq_state_bytes(a));
  CHECK(oseq_save(a, st.data(), st.size(), err));
  oseq_destroy(a);
  OsmosSeq* b = oseq_create(e, err);  // another conversation first: its head's rows where A's will be read
  int32_t d[OSMOS_MAX_BLOCK];
  float c[OSMOS_MAX_BLOCK];
  const int32_t yb = prompt(e, b, ids, true, 56, 144);
  CHECK(oseq_draft(b, yb, 0.0f, 0.0f, d, c, err) >= 0);
  CHECK(oseq_load(b, st.data(), st.size(), err));
  CHECK(oseq_draft(b, y, 0.0f, 0.0f, got, gc, err) == k && !std::memcmp(got, ref, k * 4) && !std::memcmp(gc, rc, k * 4));
  oseq_destroy(b);
  OsmosSeq* m = oseq_create(e, err);  // a mark at the prompt, 40 tokens more (seeded), the mark gone back to
  CHECK(prompt(e, m, ids, true) == y);
  std::vector<uint8_t> mk(oseq_mark_bytes(m));
  CHECK(oseq_mark_save(m, mk.data(), mk.size(), err));
  std::vector<OsmosSeq*> ss(40, m);
  CHECK(osmos_batch(e, ss.data(), ids.data() + 120, 40, err) && oseq_seed(m, kPrompt, kPrompt + 40, err));
  CHECK(oseq_mark_load(m, mk.data(), mk.size(), err));
  CHECK(oseq_draft(m, y, 0.0f, 0.0f, got, gc, err) == k && !std::memcmp(got, ref, k * 4) && !std::memcmp(gc, rc, k * 4));
  // 0.37.1: osmos_can_mark_back + oseq_mark_save_back(1) on single osmos_read(kPrompt) > MROPE_RING
  CHECK(osmos_can_mark_back(e));
  CHECK(oseq_reset(m, err));
  std::vector<OsmosSeq*> s_all(kPrompt, m);
  int32_t y_read = -1, y_back = -1, d_read[OSMOS_MAX_BLOCK] = {};
  float c_read[OSMOS_MAX_BLOCK] = {};
  // Reference 2-step split: osmos_read(kPrompt - 1) -> seed -> mark_save -> osmos_read(1) -> seed
  CHECK(osmos_read(e, s_all.data(), ids.data(), kPrompt - 1, err) && oseq_seed(m, 0, kPrompt - 1, err));
  std::vector<uint8_t> mk_ref(oseq_mark_bytes(m));
  CHECK(oseq_mark_save(m, mk_ref.data(), mk_ref.size(), err));
  CHECK(osmos_read(e, &m, &ids[kPrompt - 1], 1, err) && osmos_greedy(e, 0, 1, &y_read, err));
  CHECK(oseq_seed(m, kPrompt - 1, kPrompt, err));
  const int k_read = oseq_draft(m, y_read, 0.0f, 0.0f, d_read, c_read, err);
  CHECK(k_read > 0);
  // Single-read path: osmos_read(kPrompt) -> seed(0, kPrompt - 1) -> mark_save_back(1) -> seed(kPrompt - 1, kPrompt)
  CHECK(oseq_reset(m, err));
  CHECK(osmos_read(e, s_all.data(), ids.data(), kPrompt, err) && osmos_greedy(e, kPrompt - 1, 1, &y_back, err) &&
        y_back == y_read);
  CHECK(oseq_seed(m, 0, kPrompt - 1, err));
  std::vector<uint8_t> mk_back(oseq_mark_bytes(m));
  CHECK(oseq_mark_save_back(m, 1u, mk_back.data(), mk_back.size(), err));
  CHECK(oseq_seed(m, kPrompt - 1, kPrompt, err));
  CHECK(oseq_draft(m, y_read, 0.0f, 0.0f, got, gc, err) == k_read && !std::memcmp(got, d_read, k_read * 4) &&
        !std::memcmp(gc, c_read, k_read * 4));
  CHECK(osmos_batch(e, ss.data(), ids.data() + 120, 40, err) && oseq_seed(m, kPrompt, kPrompt + 40, err));
  CHECK(oseq_mark_load(m, mk_back.data(), mk_back.size(), err) && oseq_position(m) == kPrompt - 1);
  CHECK(osmos_read(e, &m, &ids[kPrompt - 1], 1, err) && osmos_greedy(e, 0, 1, &y_back, err) && y_back == y_read);
  CHECK(oseq_seed(m, kPrompt - 1, kPrompt, err));
  CHECK(oseq_draft(m, y_read, 0.0f, 0.0f, got, gc, err) == k_read && !std::memcmp(got, d_read, k_read * 4) &&
        !std::memcmp(gc, c_read, k_read * 4));
  oseq_destroy(m);
  std::printf("  the head's %d drafts after a state taken back into another conversation's sequence, after a "
              "mark gone back to, and after mark_save_back(1): the bits of the conversation never set aside\n", k);
}

// 0.22.0: a prompt seeded from its last rows alone (serve seeds a long prompt's last window) drafts the same bits
// whatever another conversation left in the pool's pages or mixr ring (reused via oseq_reset): the head's unwritten
// rows and mixr tail below its seed are zeroed, never read as its own
static void window_seeded(Osmos* e, const std::vector<int32_t>& ids) {
  char err[OSMOS_ERR] = "";
  int32_t d[2][OSMOS_MAX_BLOCK];
  float c[2][OSMOS_MAX_BLOCK];
  int k[2];
  OsmosSeq* s = oseq_create(e, err);
  CHECK(s);
  for (int run = 0; run < 2; run++) {
    prompt(e, s, ids, true, run ? 0 : 56, 144);  // pollutes both the shared KV page and s->mixr
    CHECK(oseq_reset(s, err));
    std::vector<OsmosSeq*> ss(kPrompt, s);
    int32_t y;
    CHECK(osmos_batch(e, ss.data(), ids.data(), kPrompt, err) && oseq_seed(s, kPrompt - 50, kPrompt, err) &&
          osmos_greedy(e, kPrompt - 1, 1, &y, err));
    k[run] = oseq_draft(s, y, 0.0f, 0.0f, d[run], c[run], err);
    CHECK(k[run] > 0);
    CHECK(oseq_reset(s, err));
  }
  oseq_destroy(s);
  CHECK(k[0] == k[1] && !std::memcmp(d[0], d[1], k[0] * 4) && !std::memcmp(c[0], c[1], k[0] * 4));
  std::printf("  the head's %d drafts after a seed of the prompt's last 50 rows (reused seq): the same bits whatever "
              "another conversation left on its page or mixr\n", k[0]);
}

// 0.36.2: a draft writes its rows' raw keys past the committed ones in s->mixr: after a rollback behind the draft's
// start, the block still open is pooled from committed raw keys, none of them a draft's (Q4X_IX_RING). its context past
// the indexer's top_k: below it every block is picked, whatever its key. drafts from a block's first position, then back
// kRoll: all but the last of a block's raw keys read from the ring
static void draft_rollback_mixr(OsmosModel* m, const std::vector<int32_t>& ids, const std::string& path,
                                const std::string& gguf_path) {
  constexpr uint32_t kTurns = 32;
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_header(gguf_path.c_str(), err);
  Q4xGeometry geo = {};
  CHECK(g && q4x_geometry(g, &geo, err));
  gguf_destroy(g);
  const uint32_t ratio = (uint32_t) geo.ix_ratio, top_k = (uint32_t) geo.ix_top_k;
  const uint32_t kRoll = ratio + 1, kBack = Q4X_MAX_BACK;
  const uint32_t start = top_k + top_k / 4 / kBack * kBack, ctx = 2 * top_k;  // (a fifth of the blocks not picked)
  CHECK(kRoll <= kBack && kBack % ratio == 0 && start + kTurns * kBack + 2 * kBack < ctx);
  OsmosOptions o = {ctx, kStep, 0, nullptr, false, path.c_str(), false, 0, false};
  o.kv_tokens = 2 * ctx;
  o.no_draft_depth = true;
  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  %s\n", err);
  CHECK(e);
  OsmosSeq* s[2] = {oseq_create(e, err), oseq_create(e, err)};  // the first never drafts before its rollback
  CHECK(s[0] && s[1]);
  const auto tok = [&](uint32_t at) { return ids[(at + at / kPrompt * 7) % kPrompt]; };
  const auto feed = [&](uint32_t at, uint32_t n) {
    int32_t y[2];
    std::vector<int32_t> t(n);
    for (uint32_t i = 0; i < n; i++) t[i] = tok(at + i);
    for (int k = 0; k < 2; k++) {
      std::vector<OsmosSeq*> ss(n, s[k]);
      CHECK((uint32_t) oseq_position(s[k]) == at && osmos_batch(e, ss.data(), t.data(), n, err));
      CHECK(osmos_greedy(e, n - 1, 1, &y[k], err) && oseq_seed(s[k], (int32_t) at, (int32_t) (at + n), err));
    }
    CHECK(y[0] == y[1]);
    return y[0];
  };
  int32_t y = -1, d[2][OSMOS_MAX_BLOCK];
  float c[2][OSMOS_MAX_BLOCK];
  uint32_t at = 0;
  for (; at < start; at += kStep) y = feed(at, start - at < kStep ? start - at : kStep);
  at = start;
  for (uint32_t turn = 0; turn < kTurns; turn++) {
    CHECK(at % ratio == 0 && oseq_draft(s[1], y, 0.0f, 0.0f, d[1], c[1], err) == (int) kBack);
    CHECK(oseq_rollback(s[0], kRoll) && oseq_rollback(s[1], kRoll));
    y = feed(at - kRoll, 1);  // the open block's last row: pooled with the ring's
    int k[2];
    for (int i = 0; i < 2; i++) k[i] = oseq_draft(s[i], y, 0.0f, 0.0f, d[i], c[i], err);
    if (k[0] <= 0 || k[0] != k[1] || std::memcmp(d[0], d[1], (size_t) k[0] * 4) ||
        std::memcmp(c[0], c[1], (size_t) k[0] * 4))
      std::printf("  turn %u at %u: a draft's raw keys pooled in the rolled back sequence's block\n", turn, at),
          std::exit(1);
    at = at - kRoll + 1;
    y = feed(at, kBack + ratio), at += kBack + ratio;
  }
  oseq_destroy(s[0]), oseq_destroy(s[1]);
  osmos_destroy(e);
  std::printf("  %u drafts of %u, each rolled back %u behind its start: the open block pooled from committed raw keys\n",
              kTurns, kBack, kRoll);
}

// greedy decode plain, then drafted the server's way, on an engine with the drafter at path: the same tokens
// the head's drafts at the engine's floors after 16 prompts (the dump's ids from 16 offsets): each one's count,
// drafts and confidences
struct Firsts {
  int k[16];
  int32_t d[16][OSMOS_MAX_BLOCK];
  float c[16][OSMOS_MAX_BLOCK];
};

static void firsts(Osmos* e, const std::vector<int32_t>& ids, Firsts* f) {
  char err[OSMOS_ERR] = "";
  for (int i = 0; i < 16; i++) {
    OsmosSeq* s = oseq_create(e, err);
    CHECK(s);
    const int32_t y = prompt(e, s, ids, true, (uint32_t) i * 2, 100 + (uint32_t) i * 4);  // (within kPrompt)
    f->k[i] = oseq_draft(s, y, OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, f->d[i], f->c[i], err);
    CHECK(f->k[i] >= 0);
    oseq_destroy(s);
  }
}

static void drafted(OsmosModel* m, const std::vector<int32_t>& ids, const std::string& path, const char* name,
                    bool no_depth, Firsts* f, const char* feature = nullptr) {
  char err[OSMOS_ERR] = "";
  OsmosOptions o = {kCtx, kStep, 0, nullptr, false, path.c_str(), false, 0, false};
  o.kv_tokens = 2048;  // drafted_together holds 3 live sequences (up to 4 pages with near_the_end)
  o.no_draft_depth = no_depth;
  o.drafter_feature = feature;
  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  %s\n", err);
  CHECK(e);
  const uint32_t block = osmos_block(e);
  CHECK(block > 0 && block <= OSMOS_MAX_BLOCK);
  std::printf("  %s: %u drafts a round at most\n", name, block);

  // plain
  OsmosSeq* a = oseq_create(e, err);
  std::vector<int32_t> plain = {prompt(e, a, ids, false)};
  while (plain.size() < kGen) {
    int32_t y = plain.back();
    CHECK(osmos_batch(e, &a, &y, 1, err) && osmos_greedy(e, 0, 1, &y, err));
    plain.push_back(y);
  }
  oseq_destroy(a);

  // drafted
  OsmosSeq* s = oseq_create(e, err);
  std::vector<int32_t> out = {prompt(e, s, ids, true)};
  int rounds = 0, drafted = 0, accepted = 0;
  while (out.size() < kGen) {
    int32_t d[OSMOS_MAX_BLOCK], toks[OSMOS_MAX_BLOCK + 1], picks[OSMOS_MAX_BLOCK + 1];
    float conf[OSMOS_MAX_BLOCK];
    const int k = oseq_draft(s, out.back(), OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, d, conf, err);
    CHECK(k >= 0 && k <= (int) block);
    const int32_t pos = oseq_position(s);
    toks[0] = out.back();
    for (int i = 0; i < k; i++) toks[i + 1] = d[i];
    std::vector<OsmosSeq*> ss(k + 1, s);
    CHECK(osmos_batch(e, ss.data(), toks, (uint32_t) k + 1, err) && osmos_greedy(e, 0, (uint32_t) k + 1, picks, err));
    int keep = 1;  // y, then each draft its row before it picked
    while (keep <= k && d[keep - 1] == picks[keep - 1]) keep++;
    for (int i = 0; i < keep - 1; i++) out.push_back(d[i]);
    out.push_back(picks[keep - 1]);
    CHECK(oseq_rollback(s, (uint32_t) (k + 1 - keep)) && oseq_position(s) == pos + keep);
    CHECK(oseq_seed(s, pos, pos + keep, err));
    rounds++, drafted += k, accepted += keep - 1;
  }
  out.resize(kGen);
  for (uint32_t i = 0; i < kGen; i++)
    if (out[i] != plain[i]) std::printf("  token %u: drafted %d, plain %d\n", i, out[i], plain[i]), std::exit(1);
  std::printf("  %u tokens drafted the bits of plain greedy: %d rounds, %d drafted, %d accepted (%.0f%%), %.2f "
              "tokens a round\n", kGen, rounds, drafted, accepted, drafted ? 100.0 * accepted / drafted : 0.0,
              (double) (kGen - 1) / rounds);
  CHECK(accepted > 0);
  oseq_destroy(s);
  if (f) firsts(e, ids, f);
  if (no_depth) restored(e, ids), window_seeded(e, ids);
  drafted_together(e, ids, OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, false);
  drafted_together(e, ids, 0.0f, 0.0f, true);  // the first's drafts cut at the context's end, the others' whole
  osmos_destroy(e);
}

// the MTP head by its drafts' cost (the default), then under the floors alone: each drafted the bits of plain; the
// first's drafts at 16 positions a prefix of the second's, the same bits, and some rounds shorter
static void by_cost_and_floors(OsmosModel* m, const std::vector<int32_t>& ids, const std::string& path) {
  Firsts by_cost, floors;
  drafted(m, ids, path, "the MTP head", false, &by_cost);
  drafted(m, ids, path, "the MTP head, the floors alone", true, &floors);
  int shorter = 0, total[2] = {0, 0};
  for (int i = 0; i < 16; i++) {
    const int k = by_cost.k[i];
    CHECK(k <= floors.k[i] && !std::memcmp(by_cost.d[i], floors.d[i], k * 4) &&
          !std::memcmp(by_cost.c[i], floors.c[i], k * 4));
    shorter += k < floors.k[i], total[0] += k, total[1] += floors.k[i];
  }
  std::printf("  16 rounds' drafts by their cost a prefix of the floors' alone, the same bits: %d against %d drafts, "
              "%d rounds shorter\n", total[0], total[1], shorter);
  CHECK(shorter > 0);  // (the rule moved something: a test of it, not of two equal builds)
}

int main() {
  std::printf("[test_mtp_q4x_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_mtp_q4x_gpu] skipped: no GPU\n");
    return 77;
  }
  const std::string first = home_path(kQwenFirst), mtp = home_path(kMtp), dflash = home_path(kDflash);
  const bool has_q38 = !access(first.c_str(), R_OK), has_mtp = !access(mtp.c_str(), R_OK),
             has_dflash = !access(dflash.c_str(), R_OK);
  std::string q4 = home_path(kQwen4);
  if (access(q4.c_str(), R_OK)) q4 = home_path(kQwen4Q4);
  const bool has_q4 = !access(q4.c_str(), R_OK);
  if ((!has_q38 || (!has_mtp && !has_dflash)) && !has_q4) {
    std::printf("[test_mtp_q4x_gpu] skipped: no Qwen3.8 + drafter or Qwen4 model\n");
    return 77;
  }
  char err[OSMOS_ERR] = "";
  if (has_q38 && (has_mtp || has_dflash)) {
    const std::vector<int32_t> ids = prompt_ids(first);
    const OsmosFiles files = {first.c_str(), nullptr, nullptr};
    OsmosModel* m = osmos_open(&files, err);
    CHECK(m);
    // the model as its own drafter: not an MTP head
    const OsmosOptions bad = {kCtx, kStep, 0, nullptr, false, first.c_str(), false, 0, false};
    CHECK(!osmos_create(m, &bad, err) && std::strstr(err, "nextn"));
    if (has_mtp) by_cost_and_floors(m, ids, mtp);
    if (has_dflash) drafted(m, ids, dflash, "DFlash2", false, nullptr);
    osmos_close(m);
  }
  // Qwen4-35B-A3B: inline MTP, standalone Q8_0 MTP, and llama.cpp DFlash2
  if (has_q4) {
    const std::vector<int32_t> ids = prompt_ids(q4);
    const OsmosFiles f4 = {q4.c_str(), nullptr, nullptr};
    OsmosModel* m4 = osmos_open(&f4, err);
    CHECK(m4);
    std::printf("  Qwen4-35B-A3B:\n");
    by_cost_and_floors(m4, ids, "inline");
    draft_rollback_mixr(m4, ids, "inline", q4);
    const std::string q4_mtp = home_path(kQwen4Mtp);
    if (!access(q4_mtp.c_str(), R_OK)) drafted(m4, ids, q4_mtp, "Qwen4 standalone MTP", false, nullptr);
    const std::string q4_df = home_path(kQwen4Dflash);
    if (!access(q4_df.c_str(), R_OK)) drafted(m4, ids, q4_df, "Qwen4 DFlash2", false, nullptr, "hc_mixed");
    osmos_close(m4);
  } else
    std::printf("  Qwen4-35B-A3B: not present, skipped\n");
  std::printf("[test_mtp_q4x_gpu] ok\n");
  return 0;
}
