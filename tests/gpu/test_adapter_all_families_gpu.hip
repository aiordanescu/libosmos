// End-to-end engine-wide runtime adapter verification across all 8 Osmos model families:
//   lfm3, mg (muse-glimmer), mc5 (minicpm5_moe), ink2 (inkling2), q4x (qwen4exp),
//   hy4 (hy_v4_flash), m5 (mistral5), ds4 (deepseek41).
// For each local model present on disk (or a single named family via argv[1]):
//   1. Writes a deterministic rank-2 orthonormal adapter via osmos_adapter_write().
//   2. Verifies osmos_adapter_check_file(), osmos_open(), osmos_create(), and OsmosStats.adapter note.
//   3. Verifies 0-ULP split-read invariance (whole 16 tokens == 5 + 11 tokens) with the adapter active.
//   4. Verifies runtime --adapter-rank (1 of 2), --adapter-strength, and --adapter-layers overrides alter
//      engine identity and logits cleanly.
//   5. Verifies osmos_tap() residual alignment along u_0 drops dramatically at strength 1.0.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef OSMOS_ALLOC_COUNT_WRAP
#include "alloc_count.h"
#endif

extern "C" {
#include "osmos/model/adapter.h"
#include "osmos/model/adapter_extract.h"
#include "osmos/run/engine.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

struct FamilyCase {
  const char* name;
  const char* model;   // under $HOME
  const char* engram;  // under $HOME, or nullptr
  uint32_t sites;
  bool smallest;       // streamed budget (1 byte) for large MoEs
  bool exact_null;     // true when every residual write site is linear/post-normed and nulls to < 1e-4
};

static const FamilyCase kCases[] = {
    {"lfm3", "/Models/osmos/osmos1.7b/osmos1.7b-Q8_0.gguf", nullptr, OSMOS_ADAPTER_SITES_DEFAULT, false, true},
    {"mg", "/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", nullptr, OSMOS_ADAPTER_SITES_DEFAULT, false,
     true},
    {"mc5", "/Models/osmos/minicpm5/MiniCPM5-15B-A2.5B-Q8_0.gguf", nullptr, OSMOS_ADAPTER_SITES_DEFAULT, false, true},
    {"ink2", "/Models/osmos/inkling-2-mini/Inkling-2-Mini-00001-of-00002.gguf", nullptr, OSMOS_ADAPTER_SITES_DEFAULT,
     false, true},
    {"q4x", "/Models/qwen4-35b-a3b-fp8/Qwen4-35B-A3B-FP8.gguf",
     "/Models/osmos/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16.gguf_file",
     OSMOS_ADAPTER_SITES_DEFAULT | OSMOS_ADAPTER_ENGRAM, true, true},
    {"hy4", "/Models/osmos/hy4-flash/Hy4-flash-Q3_K-00001-of-00002.gguf", nullptr,
     OSMOS_ADAPTER_SITES_DEFAULT | OSMOS_ADAPTER_ENGRAM, true, false},
    {"m5", "/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf", nullptr, OSMOS_ADAPTER_SITES_DEFAULT, true,
     true},
    {"ds4", "/Models/osmos/osmos-evo-1214-s/DeepSeek-V4.1-Flash-1214-osmos-evo-s-00001-of-00005.gguf",
     "/Models/osmos/osmos-evo-1214-s/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file",
     OSMOS_ADAPTER_SITES_DEFAULT | OSMOS_ADAPTER_ENGRAM, true, true},
};

static std::string home_path(const char* rel) {
  const char* h = std::getenv("HOME");
  return rel ? std::string(h ? h : "") + rel : std::string();
}

static void make_rank2(std::vector<float>& out, uint32_t D) {
  out.resize(2u * D);
  double s0 = 0.0;
  for (uint32_t i = 0; i < D; i++) {
    const double v = std::sin((double) (i + 1) * 0.1731) + 0.35 * std::cos((double) (i + 1) * 0.0419);
    out[i] = (float) v;
    s0 += v * v;
  }
  const double inv0 = 1.0 / std::sqrt(s0);
  for (uint32_t i = 0; i < D; i++) out[i] = (float) ((double) out[i] * inv0);
  double dot = 0.0;
  std::vector<double> u1(D);
  for (uint32_t i = 0; i < D; i++) {
    u1[i] = std::cos((double) (i + 1) * 0.2897) - 0.25 * std::sin((double) (i + 1) * 0.0773);
    dot += u1[i] * (double) out[i];
  }
  double s1 = 0.0;
  for (uint32_t i = 0; i < D; i++) {
    u1[i] -= dot * (double) out[i];
    s1 += u1[i] * u1[i];
  }
  const double inv1 = 1.0 / std::sqrt(s1);
  for (uint32_t i = 0; i < D; i++) out[D + i] = (float) (u1[i] * inv1);
}

struct TapMeasure {
  const float* u0;
  uint32_t D;
  double max_along;
  int calls;
  std::vector<float> tmp;
};

static void measure_tap(void* ctx, int layer, const float* dev_h, uint32_t n, uint32_t n_streams, uint32_t dim) {
  (void) layer;
  TapMeasure* m = (TapMeasure*) ctx;
  if (dim != m->D || !n) return;
  const size_t elems = (size_t) n_streams * dim;
  if (m->tmp.size() < elems) m->tmp.resize(elems);
  CHECK(hipMemcpy(m->tmp.data(), dev_h + (size_t) (n - 1) * elems, elems * sizeof(float), hipMemcpyDeviceToHost) ==
        hipSuccess);
  double d = 0.0;
  const double inv = 1.0 / (double) n_streams;
  for (uint32_t i = 0; i < dim; i++) {
    double v = 0.0;
    for (uint32_t s = 0; s < n_streams; s++) v += (double) m->tmp[(size_t) s * dim + i];
    d += (v * inv) * (double) m->u0[i];
  }
  const double a = std::fabs(d);
  if (a > m->max_along) m->max_along = a;
  m->calls++;
}

struct RunOut {
  std::vector<float> logits;
  uint64_t identity;
  double max_along;
  int tap_calls;
  std::string note;
};

static RunOut run_once(const OsmosModel* m, const OsmosFacts& fx, const FamilyCase& fc,
                       const std::vector<int32_t>& ids, const float* u0, uint32_t split_at, float ov_str,
                       uint32_t ov_rank, const char* ov_layers) {
  char err[OSMOS_ERR] = "";
  OsmosOptions o{};
  o.max_ctx = 128;
  o.max_tokens = 64;
  if (fx.streams) o.budget = fc.smallest ? 1u : (uint64_t) (24ull << 30);
  o.adapter_strength = ov_str;
  o.adapter_rank = ov_rank;
  o.adapter_layers = ov_layers;

  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "%s create failed: %s\n", fc.name, err);
  CHECK(e);
  OsmosSeq* s = oseq_create(e, err);
  CHECK(s);

  OsmosStats st{};
  osmos_stats(e, &st);
  TapMeasure tm{u0, fx.d_model, 0.0, 0, {}};
  if (u0) osmos_tap(e, measure_tap, &tm);

  auto feed = [&](uint32_t off, uint32_t len) {
    std::vector<OsmosSeq*> seqs(len, s);
    if (!osmos_read(e, seqs.data(), ids.data() + off, len, err)) {
      std::fprintf(stderr, "%s read failed: %s\n", fc.name, err);
      std::exit(1);
    }
  };
  const uint32_t N = (uint32_t) ids.size();
  if (split_at && split_at < N) {
    feed(0, split_at);
    feed(split_at, N - split_at);
  } else {
    feed(0, N);
  }
  const uint32_t last_row = (split_at && split_at < N) ? (N - split_at - 1u) : (N - 1u);
  const float* dev_l = osmos_logits(e, last_row);
  CHECK(dev_l);
  RunOut out;
  out.logits.resize(fx.vocab);
  CHECK(hipMemcpy(out.logits.data(), dev_l, (size_t) fx.vocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  out.identity = osmos_identity(e);
  out.max_along = tm.max_along;
  out.tap_calls = tm.calls;
  out.note = st.adapter;
  osmos_tap(e, nullptr, nullptr);
  oseq_destroy(s);
  osmos_destroy(e);
  return out;
}

int main(int argc, char** argv) {
  const char* only = argc > 1 ? argv[1] : nullptr;
  int ran = 0;
  std::printf("[test_adapter_all_families_gpu] start\n");
  for (const auto& fc : kCases) {
    if (only && std::strcmp(only, fc.name) != 0) continue;
    const std::string mp = home_path(fc.model);
    const std::string ep = home_path(fc.engram);
    if (::access(mp.c_str(), R_OK) != 0) continue;
    if (fc.engram && ::access(ep.c_str(), R_OK) != 0) continue;

    char err[OSMOS_ERR] = "";
    const OsmosFiles stock_f = {mp.c_str(), fc.engram ? ep.c_str() : nullptr, nullptr, nullptr, nullptr};
    OsmosModel* ms = osmos_open(&stock_f, err);
    if (!ms) std::fprintf(stderr, "%s open failed: %s\n", fc.name, err);
    CHECK(ms);
    const OsmosFacts fx = osmos_facts(ms);
    CHECK(fx.n_layers > 0 && fx.d_model > 0);

    std::vector<float> basis;
    make_rank2(basis, fx.d_model);
    const std::string ad_path = std::string("/tmp/osmos_test_ad_") + fc.name + ".gguf";
    OsmosAdapterWriteSpec ws{};
    ws.arch = fx.family;
    ws.name = "all-families-test";
    ws.strength = 1.0f;
    ws.sites = fc.sites;
    ws.n_embd = (int) fx.d_model;
    ws.n_layers = (int) fx.n_layers;
    ws.rank = 2;
    ws.direction = basis.data();
    CHECK(osmos_adapter_write(ad_path.c_str(), &ws, err));
    CHECK(osmos_adapter_check_file(ad_path.c_str(), fx.family, err));

    std::vector<int32_t> ids(16);
    for (uint32_t i = 0; i < 16; i++) ids[i] = (int32_t) (100 + (i * 131) % (fx.vocab - 200));

    const RunOut stock = run_once(ms, fx, fc, ids, basis.data(), 0, 0.0f, 0, nullptr);
    osmos_close(ms);
    CHECK(stock.tap_calls >= (int) fx.n_layers && stock.note.empty());

    const OsmosFiles ad_f = {mp.c_str(), fc.engram ? ep.c_str() : nullptr, nullptr, nullptr, ad_path.c_str()};
    OsmosModel* ma = osmos_open(&ad_f, err);
    if (!ma) std::fprintf(stderr, "%s open+adapter failed: %s\n", fc.name, err);
    CHECK(ma);

    const RunOut whole = run_once(ma, fx, fc, ids, basis.data(), 0, 0.0f, 0, nullptr);
    const RunOut split = run_once(ma, fx, fc, ids, nullptr, 5, 0.0f, 0, nullptr);
    const RunOut r1 = run_once(ma, fx, fc, ids, nullptr, 0, 0.0f, 1, nullptr);
    const RunOut sub = run_once(ma, fx, fc, ids, nullptr, 0, 1.3f, 1, "1:3");
    osmos_close(ma);
    ::unlink(ad_path.c_str());

#ifdef OSMOS_ALLOC_COUNT_WRAP
    const uint64_t leaked = alloc_count::held();
    if (leaked != 0) alloc_count::say(0);
    CHECK(leaked == 0);
#endif

    CHECK(whole.logits == split.logits);
    CHECK(whole.logits != stock.logits && whole.identity != stock.identity);
    CHECK(r1.logits != whole.logits && r1.identity != whole.identity);
    CHECK(sub.identity != r1.identity && sub.identity != whole.identity);
    CHECK(!whole.note.empty() && whole.note.find("rank=2") != std::string::npos);
    CHECK(r1.note.find("rank=1") != std::string::npos);
    CHECK(sub.note.find("layers=1:3") != std::string::npos);
    if (fc.exact_null) CHECK(whole.max_along < 1e-4 && stock.max_along > 10.0 * whole.max_along);

    std::printf("  %-5s (%-12s L=%2u D=%4u): 0-ULP split=ok, overrides=ok, |h.u0| %.3g -> %.3g  [%s]\n",
                fc.name, fx.family, fx.n_layers, fx.d_model, stock.max_along, whole.max_along, whole.note.c_str());
    std::fflush(stdout);
    ran++;
  }
  if (!ran) return 77;
  std::printf("[test_adapter_all_families_gpu] passed (%d families)\n", ran);
  return 0;
}
