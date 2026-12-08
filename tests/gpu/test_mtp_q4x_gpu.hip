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
#include "osmos/run/engine.h"
}

constexpr uint32_t kCtx = 1024, kStep = 256, kPrompt = 200, kGen = 96;
constexpr const char* kMtp = "%s/Models/qwen38/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
constexpr const char* kDflash = "%s/Models/qwen38/DFlash2/dflash2-Q8_0.gguf";
constexpr const char* kQwen4 = "%s/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
constexpr const char* kQwen4Q4 = "%s/Models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

static std::vector<int32_t> dump_ids() {
  FILE* f = std::fopen((home_path(kQwenDump) + "/ids.txt").c_str(), "r");
  std::vector<int32_t> v;
  for (int32_t x; f && std::fscanf(f, "%d,", &x) == 1;) v.push_back(x);
  if (f) std::fclose(f);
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
  oseq_destroy(m);
  std::printf("  the head's %d drafts after a state taken back into another conversation's sequence, and after a "
              "mark gone back to: the bits of the conversation never set aside\n", k);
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
                    bool no_depth, Firsts* f) {
  char err[OSMOS_ERR] = "";
  OsmosOptions o = {kCtx, kStep, 0, nullptr, false, path.c_str(), false, 0, false};
  o.kv_tokens = 2048;  // drafted_together holds 3 live sequences (up to 4 pages with near_the_end)
  o.no_draft_depth = no_depth;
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
  const std::string first = home_path(kQwenFirst), mtp = home_path(kMtp), dflash = home_path(kDflash);
  const std::vector<int32_t> ids = dump_ids();
  int ndev = 0;
  const bool has_mtp = !access(mtp.c_str(), R_OK), has_dflash = !access(dflash.c_str(), R_OK);
  if (access(first.c_str(), R_OK) || (!has_mtp && !has_dflash) || ids.size() < kPrompt ||
      hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_mtp_q4x_gpu] skipped: no Qwen3.8 UD-IQ3_XXS, a drafter, the dump's ids or a GPU\n");
    return 77;
  }
  char err[OSMOS_ERR] = "";
  const OsmosFiles files = {first.c_str(), nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  // the model as its own drafter: not an MTP head
  const OsmosOptions bad = {kCtx, kStep, 0, nullptr, false, first.c_str(), false, 0, false};
  CHECK(!osmos_create(m, &bad, err) && std::strstr(err, "nextn"));
  if (has_mtp) by_cost_and_floors(m, ids, mtp);
  if (has_dflash) drafted(m, ids, dflash, "DFlash2", false, nullptr);
  osmos_close(m);
  // Qwen4-35B-A3B's own head (the drafter "inline": the model's nextn layer), where a Qwen4 set is present
  std::string q4 = home_path(kQwen4);
  if (access(q4.c_str(), R_OK)) q4 = home_path(kQwen4Q4);
  if (!access(q4.c_str(), R_OK)) {
    const OsmosFiles f4 = {q4.c_str(), nullptr, nullptr};
    OsmosModel* m4 = osmos_open(&f4, err);
    CHECK(m4);
    std::printf("  Qwen4-35B-A3B:\n");
    by_cost_and_floors(m4, ids, "inline");
    osmos_close(m4);
  } else
    std::printf("  Qwen4-35B-A3B: not present, skipped\n");
  std::printf("[test_mtp_q4x_gpu] ok\n");
  return 0;
}
