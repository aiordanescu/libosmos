// End-to-end real-checkpoint verification for opt-in whole-engine W4A4 (--int4) through osmos/run/engine.h:
//   - Identity separation (int4 != baseline) & cross-identity state-load refusal
//   - Ledger VRAM reduction (held bytes before vs after --int4)
//   - KLD & Top-1 agreement vs baseline + greedy generation sanity
//   - Strict 0-ULP determinism under --int4: 1-shot read vs chunked read vs 1-token decode (when !apart)
//     vs S=2 concurrent batch vs rollback + replay vs state save/load vs mark save/load
//   - Optional DFlash-2 drafted decode parity (0-ULP vs plain --int4) & speed
//   - Real 2048-token prefill & 32-token decode throughput comparison (baseline vs --int4)
//
// Usage (OSMOS_TEST_W4A4_BUDGET_MODEL=<a MoE> [OSMOS_TEST_W4A4_BUDGET_GIB=tight]: the budget modes alone):
//   ./bin/gpu/test_w4a4_models_gpu                                      (runs default Wave 1 checkpoints if present)
//   OSMOS_TEST_W4A4_MODEL=/path/to/model.gguf ./bin/gpu/test_w4a4_models_gpu
//   OSMOS_TEST_W4A4_DRAFTER=/path/to/drafter.gguf OSMOS_TEST_W4A4_MODEL=... ./bin/gpu/test_w4a4_models_gpu
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

extern "C" {
#include "osmos/ds4/forward.h"
#include "osmos/err.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
#include "osmos/run/engine.h"
#include "osmos/run/fit.h"
#include "osmos/text/tokenizer.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static double now_s() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static double kl_div(const float* p_logits, const float* q_logits, uint32_t V) {
  float mp = -INFINITY, mq = -INFINITY;
  for (uint32_t i = 0; i < V; i++) {
    if (p_logits[i] > mp) mp = p_logits[i];
    if (q_logits[i] > mq) mq = q_logits[i];
  }
  double sp = 0.0, sq = 0.0;
  for (uint32_t i = 0; i < V; i++) {
    sp += std::exp((double) p_logits[i] - (double) mp);
    sq += std::exp((double) q_logits[i] - (double) mq);
  }
  const double lzp = (double) mp + std::log(sp), lzq = (double) mq + std::log(sq);
  double kl = 0.0;
  for (uint32_t i = 0; i < V; i++) {
    const double lp = (double) p_logits[i] - lzp;
    const double lq = (double) q_logits[i] - lzq;
    const double p = std::exp(lp);
    if (p > 1e-12) kl += p * (lp - lq);
  }
  return kl;
}

static int32_t argmax_f(const float* x, uint32_t V) {
  int32_t best = 0;
  float bv = x[0];
  for (uint32_t i = 1; i < V; i++) {
    if (x[i] > bv) bv = x[i], best = (int32_t) i;
  }
  return best;
}

static void copy_row(Osmos* e, uint32_t row, uint32_t V, std::vector<float>& dst) {
  const float* d = osmos_logits(e, row);
  CHECK(d != nullptr);
  dst.resize(V);
  CHECK(hipMemcpy(dst.data(), d, (size_t) V * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
}

static bool file_exists(const char* path) {
  if (!path || !*path) return false;
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  std::fclose(f);
  return true;
}

static std::vector<int32_t> tokenize_prompt(const char* model_path, uint32_t vocab, Tokenizer** tok_out) {
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_header(model_path, err);
  Tokenizer* tok = g ? tokenizer_create(g, err) : nullptr;
  if (g) gguf_destroy(g);
  *tok_out = tok;
  const char* text =
      "Explain Walsh-Hadamard rotation in 4-bit quantization and write a compact C++ function for an in-place "
      "fast Walsh-Hadamard transform of length N = 128. Because every row is orthogonal and unit-norm, "
      "multiplying weights and activations by H preserves inner products exactly while spreading outlier energy:\n"
      "void fwht(float* x, int n) { for (int len = 1; len < n; len <<= 1) { for (int i = 0; i < n; i += len << 1) {"
      " for (int j = i; j < i + len; j++) { float a = x[j], b = x[j + len]; x[j] = a + b; x[j + len] = a - b; } } }"
      " const float s = 1.0f / sqrtf((float) n); for (int i = 0; i < n; i++) x[i] *= s; }\n"
      "Now the quantizer: each group of 32 rotated values takes one scale, the group's largest magnitude over 7, and "
      "every value rounds to the nearest integer in [-7, 7]. Show why the rotation lowers the expected squared error "
      "for a heavy-tailed group, then give the activation side: per token, per group, the same rotation, the same "
      "rounding, and an integer dot product of 32 products accumulated exactly in 32 bits before one fused multiply-add "
      "of the two scales. Finally, list three ways such a kernel can lose determinism across batch sizes, and how a "
      "fixed accumulation order avoids each one.\nAnswer:";
  std::vector<int32_t> ids;
  if (tok) {
    int32_t buf[512];
    const int n = tokenizer_encode(tok, text, std::strlen(text), true, buf, 512);
    if (n >= 16) ids.assign(buf, buf + n);
  }
  if (ids.size() < 24) {
    ids.clear();
    for (int i = 0; i < 48; i++) ids.push_back((i * 131 + 17) % (int) vocab);
  }
  return ids;
}

// the KL windows: kKlWindow positions ending at each of kKlWindows evenly spaced prompt ends (the kept logits rows
// are few - a family's max draft block's - so each window its own read); kKlWindows * kKlWindow positions in all
constexpr uint32_t kKlWindow = 32u;
constexpr uint32_t kKlWindows = 4u;

// an engine's sequences, made right after its build as osmos-serve makes its lanes (tools/serve/build.c) and reset
// between checks: a build at FIT_BUDGET_NOW on a streaming MoE leaves the ledger's headroom and little past it, and an
// engine's first read takes RAM the ledger does not count - a sequence made after it would be refused
static OsmosSeq* lane(Osmos* e) {
  char err[OSMOS_ERR] = "";
  OsmosSeq* s = oseq_create(e, err);
  if (!s) std::fprintf(stderr, "  oseq_create: %s\n", err);
  CHECK(s != nullptr);
  return s;
}

static OsmosSeq* fresh(OsmosSeq* s) {
  char err[OSMOS_ERR] = "";
  const bool ok = oseq_reset(s, err);
  if (!ok) std::fprintf(stderr, "  oseq_reset: %s\n", err);
  CHECK(ok && oseq_position(s) == 0);
  return s;
}

static std::vector<float> kl_rows(Osmos* e, OsmosSeq* s, const std::vector<int32_t>& prompt, uint32_t V,
                                  uint32_t* n_rows) {
  char err[OSMOS_ERR] = "";
  const uint32_t P = (uint32_t) prompt.size();
  std::vector<float> all;
  *n_rows = 0;
  for (uint32_t w = 1; w <= kKlWindows; w++) {
    const uint32_t end = P * w / kKlWindows;
    if (end < kKlWindow) continue;
    fresh(s);
    std::vector<OsmosSeq*> seqs(end, s);
    CHECK(oseq_prompt(s, end - kKlWindow + 1u));
    CHECK(osmos_read(e, seqs.data(), prompt.data(), end, err));
    for (uint32_t t = end - kKlWindow; t < end; t++) {
      std::vector<float> row;
      copy_row(e, t, V, row);
      all.insert(all.end(), row.begin(), row.end());
      (*n_rows)++;
    }
  }
  return all;
}

// each family's bar on the mean KL(base || int4) over the windows, about 1.5x what these windows measured on this
// machine's packs under the universal state-boundary W4A4 rule (2026-12-19: osmos1.7b BF16 0.115 / Q8_0 0.164,
// Muse-Glimmer 0.048, MiniCPM5 Q8_0 0.200, NemoChonk-Nano 0.117, Inkling-2-Mini 0.051, Qwen4-35B-A3B-FP8 0.151 with
// its Engram as OSMOS_TEST_W4A4_TABLE; DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL 0.051 under OSMOS_TEST_W4A4_DENSE - its W4H32
// experts do not fit here - with its Engram) - a regression in the W4A4 maths or a family's wiring shows. Hy4: not
// measured over these windows yet (no checkpoint here), the old single bar until it is. No family unlisted.
static double kl_bar(const char* family) {
  static const struct {
    const char* family;
    double bar;
  } bars[] = {
      {"lfm3", 0.25},     {"muse-glimmer", 0.08}, {"minicpm5_moe", 0.30}, {"mistral5", 0.18},
      {"inkling2", 0.08}, {"qwen4exp", 0.23},     {"deepseek41", 0.08},   {"hy_v4_flash", 0.45},
  };
  for (const auto& b : bars)
    if (!std::strcmp(b.family, family)) return b.bar;
  std::fprintf(stderr, "  no KL bar for the family %s\n", family);
  std::exit(1);
}

static void verify_model(const char* label, const char* model_path, const char* drafter_path, const char* table_path,
                         const char* overlay_path, bool stream_ngram, uint64_t budget, bool bench) {
  std::printf("\n=== [%s] %s ===\n", label, model_path);
  char err[OSMOS_ERR] = "";
  OsmosFiles files{};
  files.model = model_path;
  files.table = table_path;
  files.overlay = overlay_path;
  OsmosModel* m = osmos_open(&files, err);
  if (!m) {
    std::fprintf(stderr, "  osmos_open failed: %s\n", err);
    std::exit(1);
  }
  const OsmosFacts facts = osmos_facts(m);
  const uint32_t V = facts.vocab;
  Tokenizer* tok = nullptr;
  const std::vector<int32_t> prompt = tokenize_prompt(model_path, V, &tok);
  const uint32_t P = (uint32_t) prompt.size();
  const uint32_t ctx = 4096;
  const uint32_t step_cap = 2048;

  // 1. Baseline build
  OsmosOptions ob{};
  ob.max_ctx = ctx;
  ob.max_tokens = step_cap;
  ob.kv_tokens = ctx;
  ob.budget = facts.experts > 0 ? budget : 0;
  ob.stream_ngram = stream_ngram;
  ob.int4 = false;
  ob.drafter = drafter_path;
  Osmos* eb = osmos_create(m, &ob, err);
  if (!eb) {
    std::fprintf(stderr, "  baseline osmos_create failed: %s\n", err);
    std::exit(1);
  }
  OsmosStats sb{};
  osmos_stats(eb, &sb);
  const uint64_t id_base = osmos_identity(eb);
  OsmosSeq* lb = lane(eb);

  const uint32_t kld_n = P < 32u ? P : 32u;
  const uint32_t kld_from = P - kld_n;
  std::vector<float> base_all;
  std::vector<int32_t> base_gen;
  double base_pf_toks = 0.0, base_dec_toks = 0.0;
  {
    OsmosSeq* s = fresh(lb);
    std::vector<OsmosSeq*> seqs(P, s);
    CHECK(oseq_prompt(s, kld_from + 1u));
    CHECK(osmos_read(eb, seqs.data(), prompt.data(), P, err));
    base_all.resize((size_t) kld_n * V);
    for (uint32_t t = 0; t < kld_n; t++) {
      std::vector<float> row;
      copy_row(eb, kld_from + t, V, row);
      std::memcpy(base_all.data() + (size_t) t * V, row.data(), (size_t) V * sizeof(float));
    }
    int32_t cur = argmax_f(base_all.data() + (size_t) (kld_n - 1u) * V, V);
    base_gen.push_back(cur);
    for (int i = 0; i < 23; i++) {
      CHECK(osmos_batch(eb, &s, &cur, 1, err));
      CHECK(osmos_greedy(eb, 0, 1, &cur, err));
      base_gen.push_back(cur);
    }
    if (bench) {
      CHECK(oseq_reset(s, err));
      std::vector<int32_t> p2k(2048);
      for (uint32_t i = 0; i < 2048; i++) p2k[i] = prompt[i % P];
      std::vector<OsmosSeq*> sq2k(2048, s);
      int32_t tok_id = prompt[0];
      CHECK(oseq_prompt(s, 2048));
      CHECK(osmos_read(eb, sq2k.data(), p2k.data(), 2048, err));  // warmup
      CHECK(osmos_greedy(eb, 2047, 1, &tok_id, err));
      CHECK(oseq_reset(s, err));
      CHECK(oseq_prompt(s, 2048));
      const double t0 = now_s();
      CHECK(osmos_read(eb, sq2k.data(), p2k.data(), 2048, err));
      CHECK(osmos_greedy(eb, 2047, 1, &tok_id, err));
      const double t1 = now_s();
      base_pf_toks = 2048.0 / (t1 - t0);
      const double d0 = now_s();
      for (int i = 0; i < 32; i++) {
        CHECK(osmos_batch(eb, &s, &tok_id, 1, err));
        CHECK(osmos_greedy(eb, 0, 1, &tok_id, err));
      }
      const double d1 = now_s();
      base_dec_toks = 32.0 / (d1 - d0);
    }
  }

  uint32_t kl_n_base = 0;
  const std::vector<float> base_kl = kl_rows(eb, lb, prompt, V, &kl_n_base);
  oseq_destroy(lb);
  osmos_destroy(eb);

  // 2. --int4 (W4A4) build (OSMOS_TEST_W4A4_DENSE: --int4-dense, the routed experts in source precision)
  OsmosOptions o4 = ob;
  o4.int4 = true;
  o4.int4_dense = std::getenv("OSMOS_TEST_W4A4_DENSE") != nullptr;
  Osmos* e4 = osmos_create(m, &o4, err);
  if (!e4) {
    std::fprintf(stderr, "  int4 osmos_create failed: %s\n", err);
    std::exit(1);
  }
  OsmosStats s4{};
  osmos_stats(e4, &s4);
  const uint64_t id_int4 = osmos_identity(e4);
  CHECK(id_int4 != id_base);
  OsmosSeq* const l4[2] = {lane(e4), lane(e4)};

  std::printf("  arch=%s  whole=%d  apart(int4)=%d  held: base=%.2f GiB -> int4=%.2f GiB (%.2fx)\n", facts.family,
              osmos_whole(e4) ? 1 : 0, osmos_reads_apart(e4) ? 1 : 0,
              (double) sb.held / (1024.0 * 1024.0 * 1024.0), (double) s4.held / (1024.0 * 1024.0 * 1024.0),
              s4.held ? (double) sb.held / (double) s4.held : 0.0);

  // 3. KLD, Top-1 & greedy generation vs baseline (over last kld_n prompt tokens)
  std::vector<float> int4_all, int4_last;
  std::vector<int32_t> int4_gen;
  std::vector<uint8_t> saved_int4_state;
  {
    OsmosSeq* s = fresh(l4[0]);
    std::vector<OsmosSeq*> seqs(P, s);
    CHECK(oseq_prompt(s, kld_from + 1u));
    CHECK(osmos_read(e4, seqs.data(), prompt.data(), P, err));
    int4_all.resize((size_t) kld_n * V);
    for (uint32_t t = 0; t < kld_n; t++) {
      std::vector<float> row;
      copy_row(e4, kld_from + t, V, row);
      std::memcpy(int4_all.data() + (size_t) t * V, row.data(), (size_t) V * sizeof(float));
    }
    int4_last.assign(int4_all.data() + (size_t) (kld_n - 1u) * V, int4_all.data() + (size_t) kld_n * V);

    const uint64_t sb_bytes = oseq_state_bytes(s);
    saved_int4_state.resize(sb_bytes);
    CHECK(oseq_save(s, saved_int4_state.data(), sb_bytes, err));

    int32_t cur = argmax_f(int4_last.data(), V);
    int4_gen.push_back(cur);
    for (int i = 0; i < 23; i++) {
      CHECK(osmos_batch(e4, &s, &cur, 1, err));
      CHECK(osmos_greedy(e4, 0, 1, &cur, err));
      int4_gen.push_back(cur);
    }
  }

  uint32_t kl_n = 0;
  const std::vector<float> int4_kl = kl_rows(e4, l4[0], prompt, V, &kl_n);
  CHECK(kl_n == kl_n_base && kl_n > 0u);
  double kld_sum = 0.0, kld_max = 0.0;
  uint32_t top1_ok = 0;
  for (uint32_t t = 0; t < kl_n; t++) {
    const float* bp = base_kl.data() + (size_t) t * V;
    const float* qp = int4_kl.data() + (size_t) t * V;
    const double k = kl_div(bp, qp, V);
    kld_sum += k;
    if (k > kld_max) kld_max = k;
    if (argmax_f(bp, V) == argmax_f(qp, V)) top1_ok++;
  }
  for (uint32_t w = 0; w * kKlWindow < kl_n; w++) {  // each window's own (a regression at one prompt length shows)
    double ws = 0.0;
    uint32_t wt = 0;
    for (uint32_t t = w * kKlWindow; t < (w + 1u) * kKlWindow; t++) {
      ws += kl_div(base_kl.data() + (size_t) t * V, int4_kl.data() + (size_t) t * V, V);
      wt += argmax_f(base_kl.data() + (size_t) t * V, V) == argmax_f(int4_kl.data() + (size_t) t * V, V);
    }
    std::printf("    window %u: KLD mean=%.5f  top1=%u/%u\n", w, ws / kKlWindow, wt, kKlWindow);
  }
  const double kld_mean = kld_sum / (double) kl_n;
  const double bar = kl_bar(facts.family);
  std::printf("  %u-tok KLD(base || int4) over %u windows: mean=%.5f (bar %.3f)  max=%.5f  top1=%u/%u (%.1f%%)\n",
              kl_n, kKlWindows, kld_mean, bar, kld_max, top1_ok, kl_n, 100.0 * (double) top1_ok / (double) kl_n);
  CHECK(std::isfinite(kld_mean) && kld_mean < bar);

  if (tok) {
    std::string sb_txt, s4_txt;
    char piece[TOKENIZER_PIECE_MAX];
    for (int32_t t : base_gen) {
      int n = tokenizer_piece(tok, t, false, piece);
      if (n > 0) sb_txt.append(piece, (size_t) n);
    }
    for (int32_t t : int4_gen) {
      int n = tokenizer_piece(tok, t, false, piece);
      if (n > 0) s4_txt.append(piece, (size_t) n);
    }
    for (char& c : sb_txt)
      if (c == '\n') c = ' ';
    for (char& c : s4_txt)
      if (c == '\n') c = ' ';
    std::printf("  base gen: \"%s\"\n", sb_txt.c_str());
    std::printf("  int4 gen: \"%s\"\n", s4_txt.c_str());
  }

  // 4. Strict 0-ULP determinism checks under --int4!
  {
    // 4a. Chunked osmos_read vs 1-shot osmos_read
    OsmosSeq* s = fresh(l4[0]);
    const uint32_t splits[] = {5, 11, 7, 13};
    uint32_t pos = 0, si = 0, last_chunk = 0;
    CHECK(oseq_prompt(s, P));
    while (pos < P) {
      uint32_t chunk = si < 4 ? splits[si++] : (P - pos);
      if (chunk > P - pos) chunk = P - pos;
      std::vector<OsmosSeq*> sq(chunk, s);
      CHECK(osmos_read(e4, sq.data(), prompt.data() + pos, chunk, err));
      pos += chunk;
      last_chunk = chunk;
    }
    std::vector<float> got_chunked;
    copy_row(e4, last_chunk - 1u, V, got_chunked);
    CHECK(std::memcmp(got_chunked.data(), int4_last.data(), (size_t) V * sizeof(float)) == 0);

    // 4b. Mark save -> advance 4 decode tokens -> rollback & replay -> 0-ULP! -> mark load -> replay 1 token -> 0-ULP!
    const uint64_t mb = oseq_mark_bytes(s);
    std::vector<uint8_t> mark(mb);
    CHECK(oseq_mark_save(s, mark.data(), mb, err));
    const int32_t t_next = int4_gen[0];
    CHECK(osmos_batch(e4, &s, &t_next, 1, err));
    std::vector<float> next_ref;
    copy_row(e4, 0, V, next_ref);
    for (int k = 1; k < 4; k++) CHECK(osmos_batch(e4, &s, &int4_gen[k], 1, err));
    std::vector<float> dec4_ref;
    copy_row(e4, 0, V, dec4_ref);
    const uint32_t rb = oseq_reach(s) >= 4u ? 4u : oseq_reach(s);
    CHECK(rb > 0);
    CHECK(oseq_rollback(s, rb));
    for (uint32_t k = 4u - rb; k < 4u; k++) CHECK(osmos_batch(e4, &s, &int4_gen[k], 1, err));
    std::vector<float> dec4_rb;
    copy_row(e4, 0, V, dec4_rb);
    CHECK(std::memcmp(dec4_rb.data(), dec4_ref.data(), (size_t) V * sizeof(float)) == 0);
    CHECK(oseq_mark_load(s, mark.data(), mb, err));
    CHECK(osmos_batch(e4, &s, &t_next, 1, err));
    std::vector<float> next_mark;
    copy_row(e4, 0, V, next_mark);
    CHECK(std::memcmp(next_mark.data(), next_ref.data(), (size_t) V * sizeof(float)) == 0);

    // 4d. State save/load -> 0-ULP!
    OsmosSeq* s2 = fresh(l4[1]);
    CHECK(oseq_load(s2, saved_int4_state.data(), saved_int4_state.size(), err));
    CHECK(osmos_batch(e4, &s2, &t_next, 1, err));
    std::vector<float> next_loaded;
    copy_row(e4, 0, V, next_loaded);
    CHECK(std::memcmp(next_loaded.data(), next_ref.data(), (size_t) V * sizeof(float)) == 0);

    // 4e. S=2 concurrent batching vs solo -> 0-ULP!
    CHECK(oseq_load(s, saved_int4_state.data(), saved_int4_state.size(), err));
    CHECK(oseq_load(s2, saved_int4_state.data(), saved_int4_state.size(), err));
    OsmosSeq* pair_s[2] = {s, s2};
    int32_t pair_t[2] = {t_next, int4_gen[1]};
    CHECK(osmos_batch(e4, pair_s, pair_t, 2, err));
    std::vector<float> lane0;
    copy_row(e4, 0, V, lane0);
    CHECK(std::memcmp(lane0.data(), next_ref.data(), (size_t) V * sizeof(float)) == 0);

    // 4f. 1-token-at-a-time osmos_batch vs 1-shot osmos_read (when !osmos_reads_apart) -> 0-ULP!
    if (!osmos_reads_apart(e4)) {
      CHECK(oseq_reset(s, err));
      for (uint32_t i = 0; i < P; i++) {
        CHECK(osmos_batch(e4, &s, &prompt[i], 1, err));
      }
      std::vector<float> got_1tok;
      copy_row(e4, 0, V, got_1tok);
      CHECK(std::memcmp(got_1tok.data(), int4_last.data(), (size_t) V * sizeof(float)) == 0);
    }

    // 4g. Optional DFlash-2 drafted decode vs plain decode -> 0-ULP greedy tokens!
    if (drafter_path && osmos_block(e4) > 0) {
      CHECK(oseq_load(s, saved_int4_state.data(), saved_int4_state.size(), err));
      // Re-run prompt whole so taps are populated for seeding
      CHECK(oseq_reset(s, err));
      std::vector<OsmosSeq*> sq(P, s);
      CHECK(oseq_prompt(s, P));
      CHECK(osmos_read(e4, sq.data(), prompt.data(), P, err));
      CHECK(oseq_seed(s, 0, (int32_t) P, err));
      int32_t cur = int4_gen[0];
      std::vector<int32_t> draft_gen;
      draft_gen.push_back(cur);
      uint32_t total_acc = 0, rounds = 0;
      const double df0 = now_s();
      while (draft_gen.size() < 24) {
        int32_t drafts[OSMOS_MAX_BLOCK];
        float conf[OSMOS_MAX_BLOCK];
        int nd = oseq_draft(s, cur, 0.0f, 0.0f, drafts, conf, err);
        CHECK(nd >= 0);
        const uint32_t run_n = (uint32_t) nd + 1u;
        std::vector<OsmosSeq*> vsq(run_n, s);
        std::vector<int32_t> vtok(run_n);
        vtok[0] = cur;
        for (int i = 0; i < nd; i++) vtok[1 + i] = drafts[i];
        CHECK(osmos_batch(e4, vsq.data(), vtok.data(), run_n, err));
        std::vector<int32_t> picks(run_n);
        CHECK(osmos_greedy(e4, 0, run_n, picks.data(), err));
        int acc = 0;
        while (acc < nd && picks[acc] == drafts[acc]) acc++;
        for (int i = 0; i < acc && draft_gen.size() < 24; i++) draft_gen.push_back(drafts[i]);
        cur = picks[acc];
        if (draft_gen.size() < 24) draft_gen.push_back(cur);
        const uint32_t drop = (uint32_t) (nd - acc);
        if (drop) CHECK(oseq_rollback(s, drop));
        CHECK(oseq_seed(s, oseq_position(s) - (acc + 1), oseq_position(s), err));
        total_acc += (uint32_t) (acc + 1);
        rounds++;
      }
      const double df1 = now_s();
      CHECK(draft_gen == int4_gen);
      std::printf("  DFlash-2 --int4: 0-ULP EXACT match (%zu/%zu tokens), avg_accept=%.2f tok/round, %.1f tok/s\n",
                  draft_gen.size(), int4_gen.size(), (double) total_acc / (double) rounds,
                  (double) (draft_gen.size() - 1) / (df1 - df0));
    }
  }
  std::printf("  0-ULP checks (chunked, rollback, mark, state, S=2%s): PASS\n",
              !osmos_reads_apart(e4) ? ", 1-tok==read" : "");

  // 5. Real 2048-token prefill & 32-token decode speed under --int4
  if (bench) {
    OsmosSeq* s = fresh(l4[0]);
    std::vector<int32_t> p2k(2048);
    for (uint32_t i = 0; i < 2048; i++) p2k[i] = prompt[i % P];
    std::vector<OsmosSeq*> sq2k(2048, s);
    CHECK(oseq_prompt(s, 2048));
    int32_t tok_id = prompt[0];
    CHECK(osmos_read(e4, sq2k.data(), p2k.data(), 2048, err));  // warmup
    CHECK(osmos_greedy(e4, 2047, 1, &tok_id, err));
    CHECK(oseq_reset(s, err));
    CHECK(oseq_prompt(s, 2048));
    const double t0 = now_s();
    CHECK(osmos_read(e4, sq2k.data(), p2k.data(), 2048, err));
    CHECK(osmos_greedy(e4, 2047, 1, &tok_id, err));
    const double t1 = now_s();
    const double int4_pf_toks = 2048.0 / (t1 - t0);
    const double d0 = now_s();
    for (int i = 0; i < 32; i++) {
      CHECK(osmos_batch(e4, &s, &tok_id, 1, err));
      CHECK(osmos_greedy(e4, 0, 1, &tok_id, err));
    }
    const double d1 = now_s();
    const double int4_dec_toks = 32.0 / (d1 - d0);
    std::printf("  2K prefill: base=%.1f tok/s -> int4=%.1f tok/s (%+.1f%%)\n", base_pf_toks, int4_pf_toks,
                100.0 * (int4_pf_toks - base_pf_toks) / base_pf_toks);
    std::printf("  1-tok dec:  base=%.1f tok/s -> int4=%.1f tok/s (%+.1f%%)\n", base_dec_toks, int4_dec_toks,
                100.0 * (int4_dec_toks - base_dec_toks) / base_dec_toks);
  }
  oseq_destroy(l4[1]);
  oseq_destroy(l4[0]);
  osmos_destroy(e4);

  // 6. Cross-identity refusal: loading --int4 saved state into baseline engine MUST fail!
  {
    Osmos* eb2 = osmos_create(m, &ob, err);
    CHECK(eb2 != nullptr);
    OsmosSeq* sb2 = oseq_create(eb2, err);
    CHECK(sb2 != nullptr);
    CHECK(!oseq_load(sb2, saved_int4_state.data(), saved_int4_state.size(), err));
    oseq_destroy(sb2);
    osmos_destroy(eb2);
    std::printf("  cross-identity load refusal: PASS\n");
  }

  if (tok) tokenizer_destroy(tok);
  osmos_close(m);
}

static void verify_ds4_resident_2l(const char* model_path, const char* table_path) {
  std::printf("\n=== [ds4-2L-resident] %s ===\n", model_path);
  char err[OSMOS_ERR] = "";
  Gguf* tab = table_path ? gguf_header(table_path, err) : nullptr;
  CHECK(!table_path || tab != nullptr);
  Gguf* g = gguf_open_model(model_path, table_path != nullptr, err);
  CHECK(g != nullptr);
  const WeightsOptions wo = {g, tab, nullptr};
  Weights* w = weights_create_with(&wo, err);
  CHECK(w != nullptr);

  OsmosLedger* ledger = ledger_create(0, err);
  CHECK(ledger != nullptr);
  ForwardOptions fo = {};
  fo.n_layers = 2;
  fo.max_ctx = 512;
  fo.kv_tokens = 2048;
  fo.budget = 40ull << 30;
  fo.max_tokens = 128;
  fo.lane = true;
  fo.ledger = ledger;
  fo.int4 = true;
  Forward* f = forward_create_with(w, &fo, err);
  if (!f) {
    std::fprintf(stderr, "ds4-2L forward_create_with failed: %s\n", err);
    std::exit(1);
  }
  CHECK(forward_whole(f));
  CHECK(!forward_apart(f));
  std::printf("  n_layers=2  whole=%d  apart=%d  budget=%.2f GiB\n", (int) forward_whole(f), (int) forward_apart(f),
              (double) forward_budget(f) / (1024.0 * 1024.0 * 1024.0));

  const uint32_t P = 32;
  std::vector<int32_t> toks(P);
  for (uint32_t i = 0; i < P; i++) toks[i] = 100 + (int32_t) i * 17;
  const uint64_t row_elems = (uint64_t) w->geo.hc * (uint64_t) w->geo.n_embd;

  Seq* s1 = seq_create(f, err);
  CHECK(s1 != nullptr);
  std::vector<Seq*> sq1(P, s1);
  forward_reading(f, true);
  CHECK(forward_batch(f, sq1.data(), toks.data(), P, err));
  forward_reading(f, false);
  std::vector<float> ref(row_elems);
  CHECK(hipMemcpy(ref.data(), forward_stream(f) + (uint64_t) (P - 1) * row_elems, row_elems * sizeof(float),
                  hipMemcpyDeviceToHost) == hipSuccess);
  double l2 = 0.0;
  for (float v : ref) {
    CHECK(std::isfinite(v));
    l2 += (double) v * v;
  }
  CHECK(l2 > 0.0);

  // 1-token-at-a-time decode (reading=false) vs 1-shot read -> 0-ULP!
  Seq* s2 = seq_create(f, err);
  CHECK(s2 != nullptr);
  for (uint32_t i = 0; i < P; i++) {
    if (!forward_step(f, s2, toks[i], err)) {
      std::fprintf(stderr, "ds4-2L forward_step(i=%u) failed: %s\n", i, err);
      std::exit(1);
    }
  }
  std::vector<float> got1(row_elems);
  CHECK(hipMemcpy(got1.data(), forward_stream(f), row_elems * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(got1.data(), ref.data(), row_elems * sizeof(float)) == 0);

  // Chunked (5, 11, 16) vs 1-shot -> 0-ULP!
  CHECK(seq_reset(s2, err));
  const uint32_t splits[] = {5, 11, 16};
  uint32_t at = 0;
  for (uint32_t c : splits) {
    std::vector<Seq*> sqc(c, s2);
    CHECK(forward_batch(f, sqc.data(), toks.data() + at, c, err));
    at += c;
  }
  std::vector<float> gotc(row_elems);
  CHECK(hipMemcpy(gotc.data(), forward_stream(f) + (uint64_t) (splits[2] - 1) * row_elems, row_elems * sizeof(float),
                  hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(gotc.data(), ref.data(), row_elems * sizeof(float)) == 0);

  seq_destroy(s2);
  seq_destroy(s1);
  forward_destroy(f);
  CHECK(ledger_taken(ledger) == 0);
  ledger_destroy(ledger);
  weights_destroy(w);
  gguf_destroy(g);
  gguf_destroy(tab);
  std::printf("  ds4 2L resident W4A4 (1-tok==read, chunked, 0-byte ledger leak): PASS\n");
}

// a MoE's --int4 modes never depend on the budget: --int4 under a budget its W4H32 experts do not fit refused (never
// a silent fall back to source-precision experts), --int4-dense's logits the same bits at a tight budget (experts
// streamed) as at the machine's (experts resident)
static std::vector<float> last_logits(OsmosModel* m, const OsmosOptions& o, const std::vector<int32_t>& prompt,
                                      uint32_t V) {
  char err[OSMOS_ERR] = "";
  Osmos* e = osmos_create(m, &o, err);
  if (!e) {
    std::fprintf(stderr, "  osmos_create failed: %s\n", err);
    std::exit(1);
  }
  const uint32_t P = (uint32_t) prompt.size();
  OsmosSeq* s = oseq_create(e, err);
  CHECK(s != nullptr);
  std::vector<OsmosSeq*> seqs(P, s);
  CHECK(oseq_prompt(s, P));
  CHECK(osmos_read(e, seqs.data(), prompt.data(), P, err));
  std::vector<float> row;
  copy_row(e, P - 1u, V, row);
  int32_t cur = argmax_f(row.data(), V);
  for (int i = 0; i < 8; i++) {  // a few decode steps too (the streamed experts' decode path)
    CHECK(osmos_batch(e, &s, &cur, 1, err));
    CHECK(osmos_greedy(e, 0, 1, &cur, err));
  }
  std::vector<float> dec;
  copy_row(e, 0, V, dec);
  row.insert(row.end(), dec.begin(), dec.end());
  oseq_destroy(s);
  osmos_destroy(e);
  return row;
}

static void verify_budget_modes(const char* model_path, uint64_t tight) {
  std::printf("\n=== [int4 budget modes] %s (tight budget %.1f GiB) ===\n", model_path,
              (double) tight / (1024.0 * 1024.0 * 1024.0));
  char err[OSMOS_ERR] = "";
  OsmosFiles files{};
  files.model = model_path;
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m != nullptr);
  const OsmosFacts facts = osmos_facts(m);
  CHECK(facts.experts > 0);
  Tokenizer* tok = nullptr;
  const std::vector<int32_t> prompt = tokenize_prompt(model_path, facts.vocab, &tok);
  OsmosOptions o{};
  o.max_ctx = 4096;
  o.max_tokens = 512;
  o.kv_tokens = 4096;
  o.int4 = true;

  o.budget = tight;
  Osmos* e = osmos_create(m, &o, err);
  if (e) {
    std::fprintf(stderr, "  --int4 under a budget its experts do not fit: built (whole=%d), not refused\n",
                 osmos_whole(e) ? 1 : 0);
    std::exit(1);
  }
  std::printf("  --int4 at the tight budget refused: %s\n", err);
  CHECK(std::strstr(err, "--int4-dense") != nullptr);

  o.int4_dense = true;
  const std::vector<float> tight_l = last_logits(m, o, prompt, facts.vocab);
  o.budget = FIT_BUDGET_NOW;
  const std::vector<float> roomy_l = last_logits(m, o, prompt, facts.vocab);
  CHECK(tight_l.size() == roomy_l.size());
  CHECK(std::memcmp(tight_l.data(), roomy_l.data(), tight_l.size() * sizeof(float)) == 0);
  std::printf("  --int4-dense: tight == machine budget, prompt + decode logits 0-ULP: PASS\n");
  if (tok) tokenizer_destroy(tok);
  osmos_close(m);
}

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0) {
    std::printf("[test_w4a4_models_gpu] skipped: no GPU\n");
    return 77;
  }
  const char* single = std::getenv("OSMOS_TEST_W4A4_MODEL");
  const char* single_df = std::getenv("OSMOS_TEST_W4A4_DRAFTER");
  const char* single_tab = std::getenv("OSMOS_TEST_W4A4_TABLE");
  const char* single_ov = std::getenv("OSMOS_TEST_W4A4_OVERLAY");
  const bool stream_ngram = std::getenv("OSMOS_TEST_W4A4_STREAM_NGRAM") != nullptr;
  const char* bud_s = std::getenv("OSMOS_TEST_W4A4_BUDGET_GIB");
  const uint64_t budget = (bud_s && *bud_s) ? (uint64_t) (std::atof(bud_s) * (1024.0 * 1024.0 * 1024.0)) : FIT_BUDGET_NOW;
  const bool bench = !std::getenv("OSMOS_TEST_W4A4_NOBENCH");
  const char* budget_only = std::getenv("OSMOS_TEST_W4A4_BUDGET_MODEL");  // a MoE: the budget modes alone
  if (budget_only && *budget_only) {
    if (!file_exists(budget_only)) {
      std::printf("[test_w4a4_models_gpu] skipped: %s not found\n", budget_only);
      return 77;
    }
    verify_budget_modes(budget_only, (bud_s && *bud_s) ? budget : (6ull << 30));
    std::printf("\n[test_w4a4_models_gpu] PASS\n");
    return 0;
  }
  if (single && *single) {
    if (!file_exists(single)) {
      std::printf("[test_w4a4_models_gpu] skipped: %s not found\n", single);
      return 77;
    }
    if (std::getenv("OSMOS_TEST_W4A4_DS4_RESIDENT")) {
      verify_ds4_resident_2l(single, (single_tab && *single_tab) ? single_tab : nullptr);
      std::printf("\n[test_w4a4_models_gpu] PASS\n");
      return 0;
    }
    verify_model("custom", single, (single_df && *single_df) ? single_df : nullptr,
                 (single_tab && *single_tab) ? single_tab : nullptr, (single_ov && *single_ov) ? single_ov : nullptr,
                 stream_ngram, budget, bench);
    std::printf("\n[test_w4a4_models_gpu] PASS\n");
    return 0;
  }

  const char* home = std::getenv("HOME") ? std::getenv("HOME") : "";
  std::string lfm_bf16 = std::string(home) + "/Models/osmos/osmos1.7b/osmos1.7b-BF16.gguf";
  std::string lfm_q8 = std::string(home) + "/Models/osmos/osmos1.7b/osmos1.7b-Q8_0.gguf";
  std::string mg_m = std::string(home) + "/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
  std::string mg_df = std::string(home) + "/Models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

  int ran = 0;
  // MiniCPM5's Q8_0 (the smallest MoE here): its W4H32 experts ~7 GiB, a budget of 6 GiB leaves them no room
  std::string mc5_m = std::string(home) + "/Models/osmos/minicpm5/MiniCPM5-15B-A2.5B-Q8_0.gguf";
  if (file_exists(mc5_m.c_str())) {
    verify_budget_modes(mc5_m.c_str(), 6ull << 30);
    ran++;
  }
  if (file_exists(lfm_bf16.c_str())) {
    verify_model("lfm3-BF16", lfm_bf16.c_str(), nullptr, nullptr, nullptr, false, FIT_BUDGET_NOW, bench);
    ran++;
  }
  if (file_exists(lfm_q8.c_str())) {
    verify_model("lfm3-Q8_0", lfm_q8.c_str(), nullptr, nullptr, nullptr, false, FIT_BUDGET_NOW, bench);
    ran++;
  }
  if (file_exists(mg_m.c_str())) {
    verify_model("mg-30B-INT4", mg_m.c_str(), file_exists(mg_df.c_str()) ? mg_df.c_str() : nullptr, nullptr, nullptr,
                 false, FIT_BUDGET_NOW, bench);
    ran++;
  }
  if (!ran) {
    std::printf("[test_w4a4_models_gpu] skipped: no Wave 1 checkpoints found\n");
    return 77;
  }
  std::printf("\n[test_w4a4_models_gpu] PASS (%d models verified)\n", ran);
  return 0;
}
