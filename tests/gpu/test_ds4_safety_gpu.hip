// DS4 boundary safety, input validation, and SCOPE.md regression tests (B2, B4, B5, B6, B8, B9, B11, H3, H5, H7).
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "state_stream.h"

extern "C" {
#include "osmos/ds4/drafter.h"
#include "osmos/ds4/forward.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/engram.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
#include "osmos/run/engine.h"
}
#include "test_model.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static void check_null_guards() {
  char err[OSMOS_ERR] = "";
  int32_t tok = 0;
  uint64_t a = 99, b = 99, c = 99, n[2] = {99, 99}, ns[2] = {99, 99};
  // H7: NULL forward accessors must not crash
  forward_probe(nullptr, nullptr, nullptr);
  CHECK(forward_stream(nullptr) == nullptr);
  CHECK(forward_logits(nullptr) == nullptr);
  forward_guesses(nullptr, &a, &b, &c);
  CHECK(a == 0 && b == 0 && c == 0);
  forward_waits(nullptr, n, ns);
  CHECK(n[0] == 0 && n[1] == 0 && ns[0] == 0 && ns[1] == 0);
  forward_npu_stats(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  CHECK(forward_recur_line(nullptr) != nullptr && forward_recur_line(nullptr)[0] == 0);
  // B9: NULL forward in forward_batch
  CHECK(!forward_batch(nullptr, nullptr, &tok, 1, err) && err[0]);
  std::printf("  H7/B9 NULL forward guards: ok\n");
}

static void check_geometry_bounds() {
  // B2: synthetic Weights violating each of the 6 geometry upper bounds must fail immediately at entry
  Weights w{};
  w.geo.n_layers = 1;
  w.geo.n_embd = 64;
  w.geo.n_vocab = 128;
  w.geo.hc = 4;
  w.geo.n_experts = 16;
  w.geo.n_used = 4;
  w.geo.window = 64;
  w.geo.ix_topk = 64;
  w.geo.o_groups = 4;
  w.geo.head_dim = 64;
  w.geo.n_heads = 4;
  w.geo.q_lora = 32;
  w.geo.o_lora = 32;
  w.geo.expert_ff = 64;
  w.n_files = 0;

  struct Case {
    const char* name;
    void (*mut)(Geometry*);
  } cases[] = {
      {"hc > OPS_MAX_HC", [](Geometry* g) { g->hc = OPS_MAX_HC + 1; }},
      {"n_experts > OPS_MAX_EXPERTS", [](Geometry* g) { g->n_experts = OPS_MAX_EXPERTS + 1; }},
      {"n_used > OPS_MAX_TOPK", [](Geometry* g) { g->n_used = OPS_MAX_TOPK + 1; }},
      {"window > OPS_MAX_WINDOW", [](Geometry* g) { g->window = OPS_MAX_WINDOW + 1; }},
      {"ix_topk > OPS_MAX_SELECT", [](Geometry* g) { g->ix_topk = OPS_MAX_SELECT + 1; }},
      {"o_groups > FWD_MAX_GROUPS", [](Geometry* g) { g->o_groups = 65; }},
  };
  for (const auto& cs : cases) {
    Weights bad = w;
    cs.mut(&bad.geo);
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 128, o.max_tokens = 16;
    char err[OSMOS_ERR] = "";
    CHECK(!forward_create_with(&bad, &o, err));
    CHECK(std::strstr(err, "bound") || std::strstr(err, "limit") || std::strstr(err, "geometry") ||
          std::strstr(err, "exceeds"));
  }
  std::printf("  B2 geometry upper-bound refusals (6/6): ok\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_ds4_safety_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_ds4_safety_gpu] skipped: no GPU\n");
    return 77;
  }
  check_null_guards();
  check_geometry_bounds();

  char path[512];
  const TestModel which = test_model(path, sizeof path);
  if (which == TestModel::kNone) {
    std::printf("[test_ds4_safety_gpu] model-backed checks skipped: no DS4 model\n");
    return 0;
  }
  Gguf *g = nullptr, *eg = nullptr;
  Weights* w = test_weights(path, which, &g, &eg);
  CHECK(w);
  char err[OSMOS_ERR] = "";

  // B11: prompt_split = true with path == NULL must be refused
  {
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 512, o.max_tokens = 32;
    o.recur.prompt_split = true;
    osmos_clear(err);
    CHECK(!forward_create_with(w, &o, err) && std::strstr(err, "recur"));
    std::printf("  B11 orphan recur.prompt_split refused: %s\n", err);
  }

  // H5: negative / NaN npu_share through Osmos engine must fail with share error, not default to OSMOS_NPU_SHARE_DS
  {
    const std::string egp = test_engram_path(path, which);
    OsmosFiles files = {path, egp.empty() ? nullptr : egp.c_str(), nullptr, nullptr};
    OsmosModel* m = osmos_open(&files, err);
    CHECK(m);
    for (float bad_share : {-0.25f, (float) NAN}) {
      OsmosOptions o{};
      o.max_ctx = 512, o.max_tokens = 32, o.budget = 0, o.no_guess = true;
      o.npu = "/nonexistent_npu_dir", o.npu_share = bad_share;
      osmos_clear(err);
      CHECK(!osmos_create(m, &o, err) && std::strstr(err, "share"));
    }
    osmos_close(m);
    std::printf("  H5 negative/NaN npu_share refused cleanly: ok\n");
  }

  // B4: partial forward (n_layers = 4 <= cand_source = 20) where a compressed layer before cand_source exceeds
  // cand_block * cand_blocks must NOT fail select_rows
  {
    Weights w_sub = *w;
    w_sub.geo.cand_block = 4;
    w_sub.geo.cand_blocks = 1;
    ForwardOptions o{};
    o.n_layers = 4, o.max_ctx = 64, o.max_tokens = 32, o.no_guess = true;
    osmos_clear(err);
    Forward* f = forward_create_with(&w_sub, &o, err);
    CHECK(f);
    Seq* s = seq_create(f, err);
    CHECK(s);
    std::vector<Seq*> ss(16, s);
    std::vector<int32_t> toks(16, 100);
    osmos_clear(err);
    // 16 tokens at ratio 2 -> 8 compressed rows -> 2 blocks > cand_blocks (1), while cand_source (20) >= n_layers (4)
    CHECK(forward_batch(f, ss.data(), toks.data(), 16, err));
    seq_destroy(s);
    forward_destroy(f);
    std::printf("  B4 partial forward select_rows (n_layers <= cand_source): ok\n");
  }

  // B5 + B9 + H3 on a tiny 1-layer forward (kv_tokens = 512 -> 1 page)
  {
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 1024, o.max_tokens = 32, o.no_guess = true, o.kv_tokens = 512;
    osmos_clear(err);
    Forward* f = forward_create_with(w, &o, err);
    CHECK(f);
    Seq* s = seq_create(f, err);
    CHECK(s);
    int32_t tok = 100;
    // B9: NULL seqs / NULL tokens / n == 0 / n > max_tokens must fail cleanly
    CHECK(!forward_batch(f, nullptr, &tok, 1, err));
    CHECK(!forward_batch(f, &s, nullptr, 1, err));
    CHECK(!forward_batch(f, &s, &tok, 0, err));
    CHECK(!forward_batch(f, &s, &tok, 33, err));
    std::printf("  B9 forward_batch invalid args refused: ok\n");

    // Step 1 token, save state & mark, test H3 cross-field header tamper
    CHECK(forward_step(f, s, tok, err));
    std::vector<uint8_t> st(seq_state_bytes(s));
    CHECK(save_buf(seq_save_to, s, st.data(), st.size(), err));
    std::vector<uint8_t> mk(seq_mark_bytes(s));
    CHECK(seq_mark_save(s, mk.data(), mk.size(), err));
    // Header layout: magic(0), version(4), identity(8), pos(16), prompt_end(20), dec_from(24), n_last(28)
    auto tamper_state = [&](size_t off, int32_t val) {
      std::vector<uint8_t> bad = st;
      std::memcpy(bad.data() + off, &val, 4);
      const uint64_t sum = state_parts_hash(bad.data(), bad.size() - 8);
      std::memcpy(bad.data() + bad.size() - 8, &sum, 8);
      osmos_clear(err);
      CHECK(!load_buf(seq_load_from, s, bad.data(), bad.size(), err));
    };
    tamper_state(24, 2);  // dec_from > pos (1)
    tamper_state(28, 2);  // n_last > pos (1)
    CHECK(load_buf(seq_load_from, s, st.data(), st.size(), err));
    auto tamper_mark = [&](size_t off, int32_t val) {
      std::vector<uint8_t> bad = mk;
      std::memcpy(bad.data() + off, &val, 4);
      osmos_clear(err);
      CHECK(!seq_mark_load(s, bad.data(), bad.size(), err));  // raw tamper: checksum mismatch
      const uint64_t sum = state_parts_hash(bad.data(), bad.size() - 8);
      std::memcpy(bad.data() + bad.size() - 8, &sum, 8);
      osmos_clear(err);
      CHECK(!seq_mark_load(s, bad.data(), bad.size(), err));  // checksum-updated tamper: header check
    };
    tamper_mark(24, 2);  // dec_from > pos
    tamper_mark(28, 2);  // n_last > pos
    tamper_mark(32 + (ENGRAM_MAX_NGRAM + SEQ_MAX_BACK) * 4, 1);  // has_dring == 1 on forward without drafter
    // pos == 0 with has_dring == 1 (offset: 32 + 24*4 = 128)
    {
      CHECK(seq_reset(s, err));
      std::vector<uint8_t> mk0(seq_mark_bytes(s));
      CHECK(seq_mark_save(s, mk0.data(), mk0.size(), err));
      uint32_t one = 1;
      std::memcpy(mk0.data() + 32 + (ENGRAM_MAX_NGRAM + SEQ_MAX_BACK) * 4, &one, 4);
      const uint64_t sum = state_parts_hash(mk0.data(), mk0.size() - 8);
      std::memcpy(mk0.data() + mk0.size() - 8, &sum, 8);
      osmos_clear(err);
      CHECK(!seq_mark_load(s, mk0.data(), mk0.size(), err));
    }
    std::printf("  H3 cross-field state/mark header + checksum tampering refused: ok\n");

    // B5: fill the 1-page pool with seq s2, trigger kv_full, then verify non-KV failures clear forward_kv_full
    Seq* s2 = seq_create(f, err);
    CHECK(s2 && seq_reset(s, err));
    CHECK(forward_step(f, s2, tok, err));  // takes the 1 page
    osmos_clear(err);
    CHECK(!forward_step(f, s, tok, err) && forward_kv_full(f));
    // Now fail forward_batch with NULL args -> kv_full MUST clear!
    CHECK(!forward_batch(f, nullptr, &tok, 1, err) && !forward_kv_full(f));
    // Re-trigger kv_full, then fail seq_load_from with truncated buffer -> kv_full MUST clear!
    CHECK(!forward_step(f, s, tok, err) && forward_kv_full(f));
    CHECK(!load_buf(seq_load_from, s, st.data(), 4, err) && !forward_kv_full(f));
    seq_destroy(s2);
    seq_destroy(s);
    forward_destroy(f);
    std::printf("  B5 stale kv_full cleared on early failures: ok\n");
  }

  // Exact max_tokens preservation (> FWD_MAX_BATCH must not round up to 4096)
  {
    ForwardOptions o{};
    o.n_layers = 1, o.max_ctx = 4096, o.max_tokens = 2500, o.no_guess = true, o.kv_tokens = 512;
    osmos_clear(err);
    Forward* f = forward_create_with(w, &o, err);
    CHECK(f);
    Seq* s = seq_create(f, err);
    CHECK(s);
    std::vector<Seq*> ss(2501, s);
    std::vector<int32_t> toks(2501, 100);
    osmos_clear(err);
    CHECK(!forward_batch(f, ss.data(), toks.data(), 2501, err) && std::strstr(err, "max_tokens"));
    seq_destroy(s);
    forward_destroy(f);
    std::printf("  exact max_tokens=2500 preserved (2501 refused): ok\n");
  }

  // B6 + B8: drafter validation (straddling target layers & mismatched tensor dims)
  const std::string ddir = test_dspark_dir(path, which);
  if (!ddir.empty()) {
    char tmp[] = "/tmp/test_ds4_safety_XXXXXX";
    CHECK(mkdtemp(tmp));
    const std::string tdir = tmp;
    CHECK(symlink((ddir + "/dspark.bin").c_str(), (tdir + "/dspark.bin").c_str()) == 0);
    std::FILE* in = std::fopen((ddir + "/dspark.json").c_str(), "rb");
    CHECK(in);
    std::string body;
    for (int c; (c = std::fgetc(in)) != EOF;) body.push_back((char) c);
    std::fclose(in);
    // B8: target_layers [19, 20, 21] straddles f->dec (20) on a weights copy whose GGUF target list is cleared
    {
      Weights w_notgt = *w;
      std::memset(w_notgt.geo.dspark_target, 0, sizeof w_notgt.geo.dspark_target);
      std::string sbody = body;
      const size_t pos = sbody.find("\"target_layers\"");
      CHECK(pos != std::string::npos);
      const size_t lb = sbody.find('[', pos), rb = sbody.find(']', lb);
      sbody.replace(lb, rb - lb + 1, "[19, 20, 21]");
      std::FILE* out = std::fopen((tdir + "/dspark.json").c_str(), "wb");
      CHECK(out && std::fwrite(sbody.data(), 1, sbody.size(), out) == sbody.size());
      std::fclose(out);
      ForwardOptions o{};
      o.n_layers = w->geo.n_layers, o.max_ctx = 512, o.max_tokens = 32, o.no_guess = true, o.drafter = tdir.c_str();
      osmos_clear(err);
      CHECK(!forward_create_with(&w_notgt, &o, err) && (std::strstr(err, "decoder") || std::strstr(err, "straddl")));
      std::printf("  B8 drafter target layers straddling f->dec refused: %s\n", err);
    }
    // B6: DRAFTER_NOISE >= n_vocab refused at plan time
    {
      Weights w_smallv = *w;
      w_smallv.geo.n_vocab = DRAFTER_NOISE;  // DRAFTER_NOISE out of range [0, n_vocab)
      ForwardOptions o{};
      o.n_layers = w->geo.n_layers, o.max_ctx = 512, o.max_tokens = 32, o.no_guess = true, o.drafter = ddir.c_str();
      osmos_clear(err);
      CHECK(!forward_create_with(&w_smallv, &o, err));
      std::printf("  B6 DRAFTER_NOISE >= n_vocab refused: %s\n", err);
    }
    CHECK(std::system(("rm -rf " + tdir).c_str()) == 0);
  }

  weights_destroy(w);
  gguf_destroy(g);
  gguf_destroy(eg);
  std::printf("[test_ds4_safety_gpu] ok\n");
  return 0;
}
