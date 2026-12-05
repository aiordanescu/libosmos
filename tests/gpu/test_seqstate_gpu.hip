// a sequence's state set aside and taken back (seq_save / seq_load): conversation A's prompt, its state saved, a
// conversation B run in a sequence of its own (its prompt and answer through the same forward), then A's state
// loaded into B's sequence - and A's answer from there the bits of A never set aside: every step's logits row byte
// for byte, greedy and (DSpark's weights present) drafted. the prompt's length leaves a compressor's group open (its
// pending rows in the state). refusals: a byte damaged, a size that disagrees, another identity - each false, the
// sequence reset to position 0. needs a gfx1151 and a model (test_model.h); skipped (77) without them.
#include <hip/hip_runtime.h>

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "osmos/err.h"
#include "state_stream.h"

extern "C" {
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
#include "osmos/ds4/drafter.h"
#include "osmos/ds4/forward.h"
}
#include "test_model.h"
#include "test_fit.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

constexpr uint32_t kMaxTokens = 512, kMaxCtx = 4096;
constexpr uint32_t kPromptA = 301, kPromptB = 230;  // 301: 301 % 4 = 1, 301 % 128 = 45 positions not yet a row
constexpr int kNew = 24, kNewB = 8;
constexpr uint64_t kBudget = 100ull << 30;  // (its experts mostly held: test_fit's, sized down where the machine is smaller)

static Forward* g_f;
static uint32_t g_vocab;
static char g_err[OSMOS_ERR] = "";

static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = (const uint8_t*) p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

static std::vector<int32_t> ids(uint32_t n, uint32_t seed) {
  std::vector<int32_t> v(n);
  uint32_t r = seed;
  for (auto& x : v) r = r * 1664525u + 1013904223u, x = (int32_t) ((r >> 8) % (g_vocab - 1000)) + 100;
  return v;
}

// the prompt in steps of max_tokens; the next token (greedy) and the last row's logits hashed into h
static int32_t prompt(Seq* s, const std::vector<int32_t>& p, uint64_t* h) {
  const uint32_t P = (uint32_t) p.size();
  CHECK(seq_prompt(s, P));
  std::vector<Seq*> ss(P, s);
  for (uint32_t at = 0; at < P;) {
    const uint32_t c = P - at < kMaxTokens ? P - at : kMaxTokens;
    osmos_clear(g_err);
    CHECK(forward_batch(g_f, ss.data(), p.data() + at, c, g_err));
    at += c;
  }
  const uint32_t row = (P - 1) % kMaxTokens;
  int32_t t;
  osmos_clear(g_err);
  CHECK(forward_greedy(g_f, row, 1, &t, g_err) && hipDeviceSynchronize() == hipSuccess);
  std::vector<float> lg(g_vocab);
  CHECK(hipMemcpy(lg.data(), forward_logits(g_f) + (uint64_t) row * g_vocab, g_vocab * 4, hipMemcpyDeviceToHost) ==
        hipSuccess);
  *h = fnv(lg.data(), lg.size() * 4, *h);
  return t;
}

// n greedy steps from token t: each step's logits row hashed into h
static void answer(Seq* s, int32_t t, int n, uint64_t* h) {
  std::vector<float> lg(g_vocab);
  for (int i = 0; i < n; i++) {
    osmos_clear(g_err);
    CHECK(forward_step(g_f, s, t, g_err));
    osmos_clear(g_err);
    CHECK(forward_greedy(g_f, 0, 1, &t, g_err) && hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(lg.data(), forward_logits(g_f), g_vocab * 4, hipMemcpyDeviceToHost) == hipSuccess);
    *h = fnv(lg.data(), lg.size() * 4, *h);
    *h = fnv(&t, 4, *h);
  }
}

// n tokens drafted and verified from token t (dbench's loop, greedy): every verify's logits rows and the accepted
// tokens hashed into h
static void drafted(Drafter* d, Seq* s, int32_t t, int n, uint64_t* h) {
  int32_t pos = seq_position(s), dr[DRAFTER_BLOCK];
  float cf[DRAFTER_BLOCK];
  std::vector<float> lg((size_t) (DRAFTER_BLOCK + 1) * g_vocab);
  for (int made = 0; made < n;) {
    osmos_clear(g_err);
    const int k = drafter_draft(d, s, t, 0.0f, 0.0f, dr, cf, g_err);
    CHECK(k >= 0);
    std::vector<int32_t> toks{t};
    toks.insert(toks.end(), dr, dr + k);
    std::vector<Seq*> ss(toks.size(), s);
    osmos_clear(g_err);
    CHECK(forward_batch(g_f, ss.data(), toks.data(), (uint32_t) toks.size(), g_err));
    int32_t picks[DRAFTER_BLOCK + 1];
    osmos_clear(g_err);
    CHECK(forward_greedy(g_f, 0, (uint32_t) k + 1, picks, g_err) && hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(lg.data(), forward_logits(g_f), (size_t) (k + 1) * g_vocab * 4, hipMemcpyDeviceToHost) ==
          hipSuccess);
    *h = fnv(lg.data(), (size_t) (k + 1) * g_vocab * 4, *h);
    int m = 0;
    while (m < k && picks[m] == dr[m]) m++;
    osmos_clear(g_err);
    CHECK(seq_rollback(s, (uint32_t) (k - m)) && drafter_seed(d, s, pos, pos + m + 1, g_err));
    *h = fnv(picks, (size_t) (m + 1) * 4, *h);
    t = picks[m], pos += m + 1, made += m + 1;
  }
}

int main() {
  std::printf("[test_seqstate_gpu] start\n");
  char path[512];
  const TestModel which = test_model(path, sizeof path);
  int ndev = 0;
  if (which == TestModel::kNone || hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_seqstate_gpu] skipped: no ds1017 or UD-IQ1_M, or no GPU\n");
    return 77;
  }
  const std::string dir = std::string(path).substr(0, std::string(path).rfind('/') + 1);
  char gerr[OSMOS_ERR] = "", werr[OSMOS_ERR] = "";
  Gguf* g = gguf_create(path, gerr);
  CHECK(g);
  Gguf* eg = which == TestModel::kGsq ? gguf_create((dir + "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf").c_str(), gerr)
                                      : nullptr;
  CHECK(which != TestModel::kGsq || eg);
  Weights* w = weights_create(g, eg, werr);
  CHECK(w);
  g_vocab = (uint32_t) w->geo.n_vocab;
  std::vector<uint64_t> picks((size_t) w->geo.n_layers * w->geo.n_experts);  // the bench's profile, where it is
  FILE* pf = std::fopen((dir + "osmos-picks.bin").c_str(), "rb");
  const bool ranked = pf && std::fread(picks.data(), 8, picks.size(), pf) == picks.size();
  if (pf) std::fclose(pf);
  ForwardOptions o = {(int) w->geo.n_layers, kMaxCtx, kBudget, ranked ? picks.data() : nullptr, kMaxTokens};
  const char* home = std::getenv("HOME");
  const std::string ddir = std::string(home ? home : "") + "/Models/ds1017/dspark-iq2xs";
  const bool with_drafter = access((ddir + "/dspark.bin").c_str(), R_OK) == 0;
  Drafter* d = nullptr;
  o.lane = true, o.drafter = with_drafter ? ddir.c_str() : nullptr; /* (the forward whole: its lane, its drafter) */
  TestFit fit = {[&](uint64_t b) {
                   o.budget = b;
                   return (g_f = forward_create_with(w, &o, g_err)) && (!with_drafter || (d = forward_drafter(g_f)));
                 },
                 [&] { return forward_budget(g_f); }, [&](uint64_t* r) { return forward_room(g_f, r); },
                 [&] { d = nullptr, forward_destroy(g_f), g_f = nullptr; }};
  uint64_t budget = 0;
  CHECK(test_fit(fit, kBudget, &budget));
  forward_kv_shuffle(g_f, 0xD545E0u);
  const std::vector<int32_t> pa = ids(kPromptA, 1017), pb = ids(kPromptB, 4242);

  for (int draft = 0; draft < (d ? 2 : 1); draft++) {
    // the reference: A from its prompt to its answer, never set aside
    uint64_t ref = 1469598103934665603ull;
    osmos_clear(g_err);
    Seq* a = seq_create(g_f, g_err);
    CHECK(a);
    int32_t t = prompt(a, pa, &ref);
    if (draft) CHECK(drafter_seed(d, a, 0, (int32_t) kPromptA, g_err));
    draft ? drafted(d, a, t, kNew, &ref) : answer(a, t, kNew, &ref);
    seq_destroy(a);

    // A's prompt, its state saved; B run in its own sequence; A's state loaded into B's; A answers from there
    uint64_t got = 1469598103934665603ull;
    osmos_clear(g_err);
    a = seq_create(g_f, g_err);
    CHECK(a);
    t = prompt(a, pa, &got);
    if (draft) CHECK(drafter_seed(d, a, 0, (int32_t) kPromptA, g_err));
    std::vector<uint8_t> st(seq_state_bytes(a));
    osmos_clear(g_err);
    CHECK(!st.empty() && !save_buf(seq_save_to, a, st.data(), st.size() - 1, g_err) && save_buf(seq_save_to, a, st.data(), st.size(), g_err));
    seq_destroy(a);
    osmos_clear(g_err);
    Seq* b = seq_create(g_f, g_err);
    CHECK(b);
    uint64_t hb = 0;
    const int32_t tb = prompt(b, pb, &hb);
    if (draft) CHECK(drafter_seed(d, b, 0, (int32_t) kPromptB, g_err));
    answer(b, tb, kNewB, &hb);
    osmos_clear(g_err);
    CHECK(load_buf(seq_load_from, b, st.data(), st.size(), g_err) && seq_position(b) == (int32_t) kPromptA);
    draft ? drafted(d, b, t, kNew, &got) : answer(b, t, kNew, &got);
    std::printf("  %s: A's state %zu bytes (%u tokens) set aside, B's %u + %d run, A taken back into B's sequence: "
                "every logits row the never-set-aside run's (%016llx)\n",
                draft ? "drafted" : "greedy", st.size(), kPromptA, kPromptB, kNewB, (unsigned long long) ref);
    CHECK(got == ref);

    if (!draft) {  // refusals, each leaving the sequence at position 0
      std::vector<uint8_t> bad = st;
      bad[bad.size() / 2] ^= 0x10;
      osmos_clear(g_err);
      CHECK(!load_buf(seq_load_from, b, bad.data(), bad.size(), g_err) && seq_position(b) == 0);
      std::printf("  a byte damaged: refused (%s), the sequence reset\n", g_err);
      osmos_clear(g_err);
      CHECK(load_buf(seq_load_from, b, st.data(), st.size(), g_err) && seq_position(b) == (int32_t) kPromptA);
      osmos_clear(g_err);
      CHECK(!load_buf(seq_load_from, b, st.data(), st.size() - 4, g_err) && seq_position(b) == 0);
      std::printf("  a size that disagrees: refused (%s), the sequence reset\n", g_err);
      // another identity: the header's (bytes 8 .. 16, after the magic and the version), the checksum made again
      bad = st;
      uint64_t id;
      std::memcpy(&id, bad.data() + 8, 8);
      id ^= 1;
      std::memcpy(bad.data() + 8, &id, 8);
      const uint64_t sum = fnv(bad.data(), bad.size() - 8);
      std::memcpy(bad.data() + bad.size() - 8, &sum, 8);
      CHECK(id != forward_identity(g_f));
      osmos_clear(g_err);
      CHECK(load_buf(seq_load_from, b, st.data(), st.size(), g_err));
      osmos_clear(g_err);
      CHECK(!load_buf(seq_load_from, b, bad.data(), bad.size(), g_err) && seq_position(b) == 0);
      std::printf("  another identity: refused (%s), the sequence reset\n", g_err);
    }
    // lightweight mark save/load: reload A into b, save mark at kPromptA (1 page), advance across 512 boundary (+2
    // pages), load mark back -> pages trimmed to 1, continuation matches ref bit-for-bit (both greedy & drafted!)
    {
      osmos_clear(g_err);
      CHECK(load_buf(seq_load_from, b, st.data(), st.size(), g_err) && seq_position(b) == (int32_t) kPromptA);
      const uint64_t mbytes = seq_mark_bytes(b);
      CHECK(mbytes > 0);
      std::vector<uint8_t> mk(mbytes);
      osmos_clear(g_err);
      CHECK(seq_mark_save(b, mk.data(), mbytes, g_err));
      const uint32_t p_at = seq_pages(b);
      const std::vector<int32_t> extra = ids(600, 9001 + draft);
      CHECK(seq_prompt(b, kPromptA + (uint32_t) extra.size()));
      std::vector<Seq*> ss(extra.size(), b);
      for (uint32_t at = 0; at < extra.size(); at += kMaxTokens) {
        const uint32_t c = (uint32_t) extra.size() - at < kMaxTokens ? (uint32_t) extra.size() - at : kMaxTokens;
        osmos_clear(g_err);
        CHECK(forward_batch(g_f, ss.data(), extra.data() + at, c, g_err));
      }
      CHECK(seq_pages(b) > p_at);
      osmos_clear(g_err);
      CHECK(seq_mark_load(b, mk.data(), mbytes, g_err) && seq_position(b) == (int32_t) kPromptA);
      CHECK(seq_pages(b) == p_at);
      uint64_t mgot = 1469598103934665603ull;
      // compare the post-prompt answer hash against ref's continuation (compute fresh ref from A's saved state)
      osmos_clear(g_err);
      Seq* b2 = seq_create(g_f, g_err);
      CHECK(b2 && load_buf(seq_load_from, b2, st.data(), st.size(), g_err));
      uint64_t mref = 1469598103934665603ull;
      draft ? drafted(d, b2, t, kNew, &mref) : answer(b2, t, kNew, &mref);
      seq_destroy(b2);
      draft ? drafted(d, b, t, kNew, &mgot) : answer(b, t, kNew, &mgot);
      CHECK(mgot == mref);
      std::printf("  %s lightweight mark (%.1f MB): crossed 512 boundary, trimmed pages (%u -> %u), continuation bit-exact\n",
                  draft ? "drafted" : "greedy", (double) mbytes / (1024.0 * 1024.0), p_at + 1, p_at);
    }
    if (draft) {
      // spec=1 -> spec=0 -> save/mark_save -> load: advancing without drafter_seed invalidates the drafter window, so
      // neither seq_mark_save nor seq_save_to may set has_dring = 1 for stale rings (SEQ_STATE_VERSION 4)
      osmos_clear(g_err);
      CHECK(load_buf(seq_load_from, b, st.data(), st.size(), g_err) && seq_draft_ready(b));
      const std::vector<int32_t> unseeded = ids(16, 424242);
      std::vector<Seq*> ss(unseeded.size(), b);
      CHECK(seq_prompt(b, kPromptA + (uint32_t) unseeded.size()));
      osmos_clear(g_err);
      CHECK(forward_batch(g_f, ss.data(), unseeded.data(), (uint32_t) unseeded.size(), g_err));
      CHECK(!seq_draft_ready(b));
      const uint64_t mbytes = seq_mark_bytes(b);
      std::vector<uint8_t> mk(mbytes), st2(seq_state_bytes(b));
      osmos_clear(g_err);
      CHECK(seq_mark_save(b, mk.data(), mbytes, g_err));
      osmos_clear(g_err);
      CHECK(!st2.empty() && save_buf(seq_save_to, b, st2.data(), st2.size(), g_err));
      int32_t dr[DRAFTER_BLOCK];
      float cf[DRAFTER_BLOCK];
      osmos_clear(g_err);
      CHECK(seq_mark_load(b, mk.data(), mbytes, g_err) && !seq_draft_ready(b));
      osmos_clear(g_err);
      CHECK(drafter_draft(d, b, unseeded.back(), 0.0f, 0.0f, dr, cf, g_err) < 0);
      osmos_clear(g_err);
      CHECK(load_buf(seq_load_from, b, st2.data(), st2.size(), g_err) && !seq_draft_ready(b));
      osmos_clear(g_err);
      CHECK(drafter_draft(d, b, unseeded.back(), 0.0f, 0.0f, dr, cf, g_err) < 0);
      std::printf("  drafted stale-ring guard: step without seed clears has_dring across mark and full state save/load\n");
    }
    seq_destroy(b);
  }
  CHECK(forward_kv_used(g_f) == 0);
  // tight-pool non-breaking refusal: fill all but 1 page of g_f (8 pages total), ask for 1024 tokens (2 pages) on
  // a new seq -> refused with forward_kv_full == true, seq untouched and still usable for a 1-page step
  {
    const uint32_t total_p = forward_kv_pages(g_f);
    CHECK(total_p >= 2);
    const uint32_t fill_tok = (total_p - 1) * 512;
    const std::vector<int32_t> fids = ids(fill_tok, 777);
    osmos_clear(g_err);
    Seq* holder = seq_create(g_f, g_err);
    CHECK(holder && seq_prompt(holder, fill_tok));
    for (uint32_t at = 0; at < fill_tok; at += kMaxTokens) {
      const uint32_t c = fill_tok - at < kMaxTokens ? fill_tok - at : kMaxTokens;
      std::vector<Seq*> ss(c, holder);
      osmos_clear(g_err);
      CHECK(forward_batch(g_f, ss.data(), fids.data() + at, c, g_err));
    }
    CHECK(forward_kv_used(g_f) == total_p - 1);
    osmos_clear(g_err);
    Seq* probe_s = seq_create(g_f, g_err);
    CHECK(probe_s);
    // step 512 tokens (uses last free page), then 1 more token (needs 2nd page -> must refuse non-breaking)
    const std::vector<int32_t> p512 = ids(512, 888);
    std::vector<Seq*> ss512(512, probe_s);
    CHECK(seq_prompt(probe_s, 512) && forward_batch(g_f, ss512.data(), p512.data(), 512, g_err));
    CHECK(forward_kv_used(g_f) == total_p && seq_pages(probe_s) == 1);
    osmos_clear(g_err);
    CHECK(!forward_step(g_f, probe_s, p512[0], g_err) && forward_kv_full(g_f));
    CHECK(seq_position(probe_s) == 512 && seq_pages(probe_s) == 1);
    seq_destroy(holder);
    osmos_clear(g_err);
    CHECK(forward_step(g_f, probe_s, p512[0], g_err) && seq_position(probe_s) == 513 && seq_pages(probe_s) == 2);
    seq_destroy(probe_s);
    CHECK(forward_kv_used(g_f) == 0);
    std::printf("  tight-pool refusal (%u/%u pages used): refused non-breaking, recovered after holder freed\n",
                total_p, total_p);
  }
  if (!d) std::printf("  drafted: skipped (no DSpark weights at %s)\n", ddir.c_str());
  // a drafter whose dspark.json names target layers other than the model's: the forward refused before its GPU memory
  // is taken, saying so (its bin linked)
  if (d && which == TestModel::kUd) {
    char tmp[] = "/tmp/test_seqstate_XXXXXX";
    CHECK(mkdtemp(tmp));
    const std::string t = tmp;
    CHECK(symlink((ddir + "/dspark.bin").c_str(), (t + "/dspark.bin").c_str()) == 0);
    std::FILE* in = std::fopen((ddir + "/dspark.json").c_str(), "rb");
    std::FILE* out = std::fopen((t + "/dspark.json").c_str(), "wb");
    CHECK(in && out && std::fputs("{\"target_layers\": [36, 38, 39], ", out) >= 0 && std::fgetc(in) == '{');
    for (int c; (c = std::fgetc(in)) != EOF;) std::fputc(c, out);
    std::fclose(in), std::fclose(out);
    osmos_clear(g_err);
    ForwardOptions other = o;
    other.drafter = t.c_str();
    CHECK(!forward_create_with(w, &other, g_err) && std::strstr(g_err, "differ"));
    std::printf("  a drafter naming other target layers than the model's: refused (%s)\n", g_err);
    CHECK(std::system(("rm -rf " + t).c_str()) == 0);
  }
  forward_destroy(g_f);
  weights_destroy(w);
  gguf_destroy(g);
  gguf_destroy(eg);
  std::printf("[test_seqstate_gpu] ok\n");
  return 0;
}
