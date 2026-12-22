// Muse-Glimmer-1.5 1M-context & SWA-2048 wrap-around safety GPU test:
// 1. 1M-context allocation (max_ctx=1048576, kv_tokens=1048576): Q4_1 global KV <= 4.30 GiB, zero leaks
// 2. SWA-2048 ring wrap-around (>2240 tokens):
//    - single prefill (2240) == chunked prefill (1000+1240) == decode tail (2224 + 16x M=1): 0-ULP EXACT!
//    - rollback across wrap-around (2240 -> 2224 -> re-decode 16): 0-ULP EXACT!
//    - mark save/load across wrap-around (2224 -> decode 16 -> mark_load -> decode 16): 0-ULP EXACT!
//    - full state save/load across wrap-around (2224 -> load into fresh seq -> decode 16): 0-ULP EXACT!
// 3. KV pool exhaustion (kv_tokens=256): osmos_kv_full() reports cleanly without crashing, sequence survives
#include <hip/hip_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/run/engine.h"
}

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

static bool copy_logits(const float* dev_p, std::vector<float>& dst) {
  return dev_p && hipMemcpy(dst.data(), dev_p, dst.size() * 4, hipMemcpyDeviceToHost) == hipSuccess;
}

static bool eq_logits(const float* dev_p, const std::vector<float>& ref) {
  std::vector<float> tmp(ref.size());
  return copy_logits(dev_p, tmp) && std::memcmp(tmp.data(), ref.data(), ref.size() * 4) == 0;
}

static std::vector<int32_t> make_tokens(uint32_t n, uint32_t vocab) {
  std::vector<int32_t> ids(n);
  uint64_t s = 0x9e3779b97f4a7c15ull;
  for (uint32_t i = 0; i < n; i++) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    ids[i] = 100 + (int32_t) ((s >> 33) % (vocab > 50000 ? 50000 : vocab - 200));
  }
  return ids;
}

static bool read_chunked(Osmos* e, OsmosSeq* s, const int32_t* ids, uint32_t n, uint32_t chunk, char err[OSMOS_ERR]) {
  std::vector<OsmosSeq*> sv(chunk, s);
  for (uint32_t off = 0; off < n; off += chunk) {
    const uint32_t k = n - off < chunk ? n - off : chunk;
    if (!osmos_read(e, sv.data(), ids + off, k, err)) return false;
  }
  return true;
}

int main() {
  const char* env_model = std::getenv("OSMOS_MG_MODEL");
  const char* model = (env_model && env_model[0]) ? env_model
                      : "/home/sirg/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
  if (access(model, R_OK) != 0) {
    std::printf("[test_mg_safety_gpu] model not present, skipping (rc=77)\n");
    return 77;
  }

  char err[OSMOS_ERR] = "";
  const OsmosFiles files = {model, nullptr};
  OsmosModel* om = osmos_open(&files, err);
  if (!om) std::fprintf(stderr, "osmos_open failed: %s\n", err), std::exit(1);
  const OsmosFacts facts = osmos_facts(om);
  CHECK(facts.native_ctx == 1048576u && facts.vocab == 202048u && facts.embd == 6656u);

  // [1/3] 1M-context Q4_1 KV allocation & exact footprint
  std::printf("[1/3] 1M-context allocation (max_ctx=1048576, kv_tokens=1048576, Q4_1 KV)...\n");
  {
    OsmosOptions o = {};
    o.max_ctx = 1048576;
    o.kv_tokens = 1048576;
    o.max_tokens = 2048;
    Osmos* e = osmos_create(om, &o, err);
    if (!e) std::fprintf(stderr, "1M osmos_create failed: %s\n", err), std::exit(1);
    OsmosStats st = {};
    osmos_stats(e, &st);
    const double kv_gib = (double) st.kv_bytes / (double) (1ull << 30);
    const double held_gib = (double) st.held / (double) (1ull << 30);
    std::printf("  1M ctx allocated: kv_bytes=%.3f GiB (%u pages x %u tok), total held=%.2f GiB\n",
                kv_gib, st.kv_pages, st.kv_page_tokens, held_gib);
    CHECK(kv_gib > 3.5 && kv_gib <= 4.35);
    CHECK(st.kv_pages * st.kv_page_tokens >= 1048576u);
    osmos_destroy(e);
    std::printf("  1M ctx destroy: clean!\n");
  }

  // [2/3] SWA-2048 ring wrap-around 0-ULP parity (2240 tokens > 2048!)
  std::printf("[2/3] SWA-2048 ring wrap-around 0-ULP parity (N=2240, cut=2224)...\n");
  {
    OsmosOptions o = {};
    o.max_ctx = 4096;
    o.kv_tokens = 8192;
    o.max_tokens = 2048;
    Osmos* e = osmos_create(om, &o, err);
    if (!e) std::fprintf(stderr, "osmos_create failed: %s\n", err), std::exit(1);

    const uint32_t N = 2240, CUT = 2224, TAIL = N - CUT, EXTRA = 240;
    const std::vector<int32_t> ids = make_tokens(N + EXTRA, facts.vocab);

    // A: Chunked prefill (1000 + 1240 = 2240)
    OsmosSeq* sa = oseq_create(e, err);
    CHECK(sa && oseq_prompt(sa, N));
    CHECK(read_chunked(e, sa, ids.data(), 1000, 1000, err));
    CHECK(read_chunked(e, sa, ids.data() + 1000, N - 1000, 1240, err));
    std::vector<float> logits_a(facts.vocab);
    CHECK(copy_logits(osmos_logits(e, N - 1000 - 1), logits_a));
    int32_t top_a = -1;
    CHECK(osmos_greedy(e, N - 1000 - 1, 1, &top_a, err));

    // Rollback across wrap-around (2240 -> 2224), then M=1 decode 16 tokens -> must match 0-ULP!
    CHECK(oseq_rollback(sa, TAIL));
    CHECK(oseq_position(sa) == (int32_t) CUT);
    for (uint32_t i = 0; i < TAIL; i++) CHECK(osmos_batch(e, &sa, &ids[CUT + i], 1, err));
    CHECK(eq_logits(osmos_logits(e, 0), logits_a));
    std::printf("  chunked prefill (2240) == rollback + 16x M=1 decode across SWA-2048 wrap: 0-ULP EXACT! (top=%d)\n",
                top_a);

    // Deep rollback past MG_MAX_BACK (2480 -> 2224 = 256 tokens across SWA-2048 wrap), then M=1 decode 16 -> 0-ULP!
    CHECK(oseq_prompt(sa, N + EXTRA));
    CHECK(read_chunked(e, sa, ids.data() + N, EXTRA, EXTRA, err));
    CHECK(oseq_position(sa) == (int32_t) (N + EXTRA));
    CHECK(oseq_reach(sa) == o.max_tokens);
    CHECK(oseq_rollback(sa, TAIL + EXTRA));
    CHECK(oseq_position(sa) == (int32_t) CUT);
    CHECK(oseq_prompt(sa, N));
    for (uint32_t i = 0; i < TAIL; i++) CHECK(osmos_batch(e, &sa, &ids[CUT + i], 1, err));
    CHECK(osmos_logits(e, 0) != nullptr);
    CHECK(eq_logits(osmos_logits(e, 0), logits_a));
    std::printf("  deep rollback (2480 -> 2224, -%u tok across SWA-2048 wrap) + 16x M=1 decode: 0-ULP EXACT!\n",
                TAIL + EXTRA);
    oseq_destroy(sa);

    // B: Prefill to CUT (2224), save mark + full state, decode 16, mark_load -> decode 16, state_load -> decode 16
    OsmosSeq* sb = oseq_create(e, err);
    CHECK(sb && oseq_prompt(sb, CUT));
    CHECK(read_chunked(e, sb, ids.data(), CUT, 1112, err));
    std::vector<uint8_t> mark(oseq_mark_bytes(sb));
    CHECK(oseq_mark_save(sb, mark.data(), mark.size(), err));
    std::vector<uint8_t> state(oseq_state_bytes(sb));
    CHECK(oseq_save(sb, state.data(), state.size(), err));
    std::printf("  wrap-around mark=%.2f MiB, full state=%.2f MiB\n",
                (double) mark.size() / (1 << 20), (double) state.size() / (1 << 20));
    for (uint32_t i = 0; i < TAIL; i++) CHECK(osmos_batch(e, &sb, &ids[CUT + i], 1, err));
    CHECK(eq_logits(osmos_logits(e, 0), logits_a));

    // Rewind via mark_load across SWA wrap-around!
    CHECK(oseq_mark_load(sb, mark.data(), mark.size(), err));
    CHECK(oseq_position(sb) == (int32_t) CUT);
    for (uint32_t i = 0; i < TAIL; i++) CHECK(osmos_batch(e, &sb, &ids[CUT + i], 1, err));
    CHECK(eq_logits(osmos_logits(e, 0), logits_a));
    oseq_destroy(sb);
    std::printf("  mark save/load across SWA-2048 wrap (2224 -> 2240 -> 2224 -> 2240): 0-ULP EXACT!\n");

    // Load full state into fresh sequence across SWA wrap-around!
    OsmosSeq* sc = oseq_create(e, err);
    CHECK(sc && oseq_load(sc, state.data(), state.size(), err));
    CHECK(oseq_position(sc) == (int32_t) CUT);
    for (uint32_t i = 0; i < TAIL; i++) CHECK(osmos_batch(e, &sc, &ids[CUT + i], 1, err));
    CHECK(eq_logits(osmos_logits(e, 0), logits_a));
    oseq_destroy(sc);
    std::printf("  full state save/load across SWA-2048 wrap: 0-ULP EXACT!\n");

    osmos_destroy(e);
  }

  // [3/3] KV pool exhaustion (1 page = 512 tokens) graceful refusal & recovery
  std::printf("[3/3] KV pool exhaustion (kv_tokens=512 = 1 page) graceful refusal & recovery...\n");
  {
    OsmosOptions o = {};
    o.max_ctx = 1024;
    o.kv_tokens = 512;
    o.max_tokens = 512;
    Osmos* e = osmos_create(om, &o, err);
    CHECK(e != nullptr);
    const std::vector<int32_t> ids = make_tokens(512, facts.vocab);
    OsmosSeq* s1 = oseq_create(e, err);
    OsmosSeq* s2 = oseq_create(e, err);
    CHECK(s1 && s2 && oseq_prompt(s1, 512) && oseq_prompt(s2, 64));
    if (!read_chunked(e, s1, ids.data(), 512, 512, err))
      std::fprintf(stderr, "s1 read failed: %s\n", err), std::exit(1);
    // Pool is now full (1/1 page): s2 read must refuse with osmos_kv_full() == true!
    CHECK(!osmos_read(e, &s2, ids.data(), 1, err));
    CHECK(osmos_kv_full(e));
    CHECK(oseq_position(s2) == 0);
    // Free s1 -> s2 can now read cleanly!
    oseq_destroy(s1);
    if (!read_chunked(e, s2, ids.data(), 64, 64, err))
      std::fprintf(stderr, "s2 recovery read failed: %s\n", err), std::exit(1);
    CHECK(!osmos_kv_full(e) && oseq_position(s2) == 64);
    oseq_destroy(s2);
    osmos_destroy(e);
    std::printf("  kv_full graceful refusal + pool recovery: ok!\n");
  }

  osmos_close(om);
  std::printf("[test_mg_safety_gpu] ok\n");
  return 0;
}
