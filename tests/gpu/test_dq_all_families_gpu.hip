// All-family GPU verification for engine-wide dynamic dense quantization (--q8-dense / --q5k-dense) and on-device
// activation calibration (--calib):
//   - Exercises lfm3, mc5, ink2, mg, q4x, m5, ds4, and hy4 (skipping any pack absent on disk; exit 77 if none).
//   - Verifies zero leaked GPU/pinned bytes (byte-exact ledger + linker-wrapped allocator check on HIP).
//   - Verifies live on-device calibration (osmos_calib_begin -> osmos_read/batch -> osmos_calib_save -> osmos_calib_end).
//   - Verifies finite logits, distinct osmos_identity(), populated OsmosStats.dense_quant, and 0-ULP split-read
//     determinism (12 tokens in one batch == 7 + 5 tokens split) under --q8-dense, --q5k-dense, and --q5k-dense --calib.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef OSMOS_ALLOC_COUNT_WRAP
#include "alloc_count.h"
#endif

extern "C" {
#include "osmos/model/dense_quant.h"
#include "osmos/run/engine.h"
#include "osmos/run/fit.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

struct DqPack {
  const char* name;
  const char* model;    // under $HOME
  const char* engram;   // under $HOME, or NULL
  const char* picks;    // under $HOME, or NULL
  uint64_t budget_gib;  // for streaming MoE families (0 = FIT_BUDGET_NOW)
  bool calib_no_int8;   // true on stock Q4_K Muse where default W4A8 repacks all matrices to FQ4
  bool expect_q5k;      // true if pack has weights > Q5_K that should dynamically quantize
  const char* q5k_note; // exact Q5_K tensor count: the sensitive projections (K/V, m5 out + shared) stay out, or NULL
};

static const DqPack kPacks[] = {
    {"lfm3", "/Models/osmos/osmos1.7b/osmos1.7b-BF16.gguf", nullptr, nullptr, 0, false, true, "(132 Q5_KR,"},
    {"mc5", "/Models/osmos/minicpm5/MiniCPM5-15B-A2.5B-Q8_0.gguf", nullptr, nullptr, 0, false, true, "(169 Q5_KR,"},
    {"ink2", "/Models/osmos/inkling-2-mini/Inkling-2-Mini-00001-of-00002.gguf", nullptr, nullptr, 0, false, true, "(73 Q5_KR,"},
    {"mg", "/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", nullptr, nullptr, 0, true, false, nullptr},
    {"q4x", "/Models/qwen4-35b-a3b-fp8/Qwen4-35B-A3B-FP8.gguf",
     "/Models/osmos/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16.gguf_file", nullptr, 0, false, true, "(231 Q5_KR,"},
    {"m5", "/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf", nullptr, nullptr, 0, false, true, "(81 Q5_KR,"},
    {"ds4", "/Models/osmos/osmos-evo-1214-s/DeepSeek-V4.1-Flash-1214-osmos-evo-s-00001-of-00005.gguf",
     "/Models/osmos/osmos-evo-1214-s/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file",
     "/Models/osmos/osmos-evo-1214-s/osmos-picks.bin", 64, false, true, nullptr},
    {"hy4", "/Models/osmos/hy4-flash/Hy4-flash-Q3_K-00001-of-00002.gguf", nullptr, nullptr, 24, false, true, nullptr},
};

static std::string home_path(const char* rel) {
  if (!rel) return "";
  const char* h = std::getenv("HOME");
  return std::string(h ? h : "") + rel;
}

static uint64_t check_mode(const DqPack& p, OsmosModel* m, const std::string& picks_path, OsmosDenseQuant dq,
                           const char* calib_path, const char* tag, uint64_t opened_held, std::string* note_out) {
  const OsmosFacts facts = osmos_facts(m);
  char err[OSMOS_ERR] = "";
  OsmosOptions o = {};
  o.max_ctx = 1024;
  o.max_tokens = 64;
  if (facts.streams) {
    o.budget = p.budget_gib ? (p.budget_gib << 30) : FIT_BUDGET_NOW;
    if (!picks_path.empty()) o.picks = picks_path.c_str();
  }
  o.dense_quant = dq;
  o.calib = calib_path;

  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  %s [%s] create failed: %s\n", p.name, tag, err);
  CHECK(e);

  OsmosStats st = {};
  osmos_stats(e, &st);
  if (note_out) *note_out = st.dense_quant;
#ifdef OSMOS_ALLOC_COUNT_WRAP
  const uint64_t live = alloc_count::held() - opened_held;
  if (live != st.held) {
    std::fprintf(stderr, "  %s [%s] ledger mismatch at create: wrapped=%llu ledger=%llu\n", p.name, tag,
                 (unsigned long long) live, (unsigned long long) st.held);
    std::exit(1);
  }
#else
  (void) opened_held;
#endif

  const uint64_t id = osmos_identity(e);
  CHECK(id != 0);

  // 0-ULP split-read determinism check: 12 tokens in one batch vs 7 + 5 split.
  const uint32_t V = facts.vocab;
  const int32_t toks[12] = {10, 42, 100, 200, 300, 17, 88, 512, 19, 77, 123, 250};
  OsmosSeq* s1 = oseq_create(e, err);
  OsmosSeq* s2 = oseq_create(e, err);
  CHECK(s1 && s2);

  std::vector<OsmosSeq*> r1(12, s1);
  if (!osmos_batch(e, r1.data(), toks, 12, err)) {
    std::fprintf(stderr, "  %s [%s] batch(12) failed: %s\n", p.name, tag, err);
    std::exit(1);
  }
  const float* l1 = osmos_logits(e, 11);
  CHECK(l1);
  std::vector<float> ref(V);
  CHECK(hipMemcpy(ref.data(), l1, (size_t) V * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t v = 0; v < V; v++) CHECK(std::isfinite(ref[v]));

  std::vector<OsmosSeq*> r2a(7, s2), r2b(5, s2);
  if (!osmos_batch(e, r2a.data(), toks, 7, err)) {
    std::fprintf(stderr, "  %s [%s] batch(7) failed: %s\n", p.name, tag, err);
    std::exit(1);
  }
  if (!osmos_batch(e, r2b.data(), toks + 7, 5, err)) {
    std::fprintf(stderr, "  %s [%s] batch(5) failed: %s\n", p.name, tag, err);
    std::exit(1);
  }
  const float* l2 = osmos_logits(e, 4);
  CHECK(l2);
  std::vector<float> cand(V);
  CHECK(hipMemcpy(cand.data(), l2, (size_t) V * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(ref.data(), cand.data(), (size_t) V * sizeof(float)) == 0);

  oseq_destroy(s2);
  oseq_destroy(s1);
  osmos_destroy(e);
#ifdef OSMOS_ALLOC_COUNT_WRAP
  const uint64_t after = alloc_count::held();
  if (after != opened_held) {
    std::fprintf(stderr, "  %s [%s] LEAKED %lld bytes after destroy\n", p.name, tag,
                 (long long) (after - opened_held));
    std::exit(1);
  }
#endif
  return id;
}

static bool test_pack(const DqPack& p) {
  const std::string model = home_path(p.model);
  const std::string engram = home_path(p.engram);
  const std::string picks = home_path(p.picks);
  if (access(model.c_str(), R_OK) != 0) return std::printf("  %s: model absent, skipped\n", p.name), false;
  if (p.engram && access(engram.c_str(), R_OK) != 0) return std::printf("  %s: engram absent, skipped\n", p.name), false;

#ifdef OSMOS_ALLOC_COUNT_WRAP
  const uint64_t before = alloc_count::held();
#else
  const uint64_t before = 0;
#endif
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model.c_str(), p.engram ? engram.c_str() : nullptr, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  if (!m) std::fprintf(stderr, "  %s open failed: %s\n", p.name, err);
  CHECK(m);
  const OsmosFacts facts = osmos_facts(m);
#ifdef OSMOS_ALLOC_COUNT_WRAP
  const uint64_t opened = alloc_count::held();
#else
  const uint64_t opened = 0;
#endif

  // 1. Live on-device calibration + save + destroy (verify zero leaks!).
  const std::string cal_path =
      std::string("/tmp/osmos_test_dq_") + std::to_string((long long) getpid()) + "_" + p.name + ".gguf";
  unlink(cal_path.c_str());
  {
    OsmosOptions o = {};
    o.max_ctx = 512;
    o.max_tokens = 64;
    if (facts.streams) {
      o.budget = p.budget_gib ? (p.budget_gib << 30) : FIT_BUDGET_NOW;
      if (!picks.empty() && access(picks.c_str(), R_OK) == 0) o.picks = picks.c_str();
    }
    o.no_int8 = p.calib_no_int8;
    Osmos* e = osmos_create(m, &o, err);
    CHECK(e);
    OsmosSeq* s = oseq_create(e, err);
    CHECK(s);
    CHECK(osmos_calib_begin(e, err));
#ifdef OSMOS_ALLOC_COUNT_WRAP
    OsmosStats st_cal = {};
    osmos_stats(e, &st_cal);
    CHECK(alloc_count::held() - opened == st_cal.held);
#endif
    int32_t ctoks[32];
    for (int i = 0; i < 32; i++) ctoks[i] = 10 + i * 7;
    std::vector<OsmosSeq*> cs(32, s);
    CHECK(oseq_prompt(s, 32));
    CHECK(osmos_read(e, cs.data(), ctoks, 32, err));
    CHECK(oseq_reset(s, err));
    std::vector<OsmosSeq*> hs(8, s);
    CHECK(osmos_batch(e, hs.data(), ctoks, 8, err));
    size_t nw = 0;
    CHECK(osmos_calib_save(e, cal_path.c_str(), 1, &nw, err));
    CHECK(nw > 0);
    osmos_calib_end(e);
    oseq_destroy(s);
    osmos_destroy(e);
#ifdef OSMOS_ALLOC_COUNT_WRAP
    CHECK(alloc_count::held() == opened);
#endif
    std::printf("  %s: calibrated %zu tensors (0 leaked bytes)\n", p.name, nw);
  }

  // 2. Check base, --q8-dense, --q5k-dense, and --q5k-dense --calib (0-ULP split-read + 0 leaks).
  const std::string picks_ok = (!picks.empty() && access(picks.c_str(), R_OK) == 0) ? picks : "";
  std::string note_base, note_q8, note_q5, note_cal;
  const uint64_t id_base = check_mode(p, m, picks_ok, OSMOS_DQ_NONE, nullptr, "base", opened, &note_base);
  const uint64_t id_q8 = check_mode(p, m, picks_ok, OSMOS_DQ_Q8, nullptr, "q8", opened, &note_q8);
  const uint64_t id_q5 = check_mode(p, m, picks_ok, OSMOS_DQ_Q5K, nullptr, "q5k", opened, &note_q5);
  const uint64_t id_cal = check_mode(p, m, picks_ok, OSMOS_DQ_Q5K, cal_path.c_str(), "q5k+calib", opened, &note_cal);

  std::printf("  %s: q5k %s\n", p.name, note_q5.c_str());
  CHECK(note_base.empty());
  if (!note_q8.empty())
    CHECK(id_q8 != id_base);
  else
    CHECK(id_q8 == id_base);
  if (p.expect_q5k) {
    CHECK(!note_q5.empty() && note_q5.find("Q5_K") != std::string::npos);
    CHECK(!note_cal.empty() && note_cal.find("calib") != std::string::npos);
    CHECK(id_q5 != id_base && id_q5 != id_q8);
    if (p.q5k_note) CHECK(note_q5.find(p.q5k_note) != std::string::npos);
    CHECK(id_cal != id_q5);
  } else {
    CHECK(note_q5.empty() && note_cal.empty());
    CHECK(id_q5 == id_base && id_cal == id_base);
  }
  std::printf("  %s: ok (0-ULP split-read, 0 leaks) | %s\n", p.name,
              note_cal.empty() ? "no-op (weights <= Q5_K)" : note_cal.c_str());

  unlink(cal_path.c_str());
  osmos_close(m);
#ifdef OSMOS_ALLOC_COUNT_WRAP
  CHECK(alloc_count::held() == before);
#else
  (void) before;
#endif
  return true;
}

int main(int argc, char** argv) {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) {
    std::printf("[test_dq_all_families_gpu] no GPU available, skipped\n");
    return 77;
  }
  const char* only = argc > 1 ? argv[1] : nullptr;
  std::printf("[test_dq_all_families_gpu] start\n");
  int ran = 0;
  for (const auto& p : kPacks) {
    if (only && std::strcmp(only, p.name) != 0) continue;
    if (test_pack(p)) ran++;
  }
  if (!ran) {
    std::printf("[test_dq_all_families_gpu] no local models found, skipped\n");
    return 77;
  }
  std::printf("[test_dq_all_families_gpu] ok (%d families verified)\n", ran);
  return 0;
}
