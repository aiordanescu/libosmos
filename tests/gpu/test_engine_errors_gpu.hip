// a family's failure through the engine names the family once, its cause after it (osmos/err.h: the dispatch's
// osmos_context): an option the family refuses, a step past its logits' rows - each err
// "<arch>: <cause>", the arch once; the engine's own refusals (a token outside the vocabulary) no family's. each small
// pack here; 77 if none.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "small_packs.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static int count(const char* s, const char* w) {
  int n = 0;
  for (const char* p = s; (p = std::strstr(p, w)); p += std::strlen(w)) n++;
  return n;
}

static void named_once(const char* arch, const char* what, const char* err) {
  char want[64];
  std::snprintf(want, sizeof want, "%s: ", arch);
  std::printf("    %s: %s\n", what, err);
  CHECK(!std::strncmp(err, want, std::strlen(want)) && count(err, want) == 1 && std::strlen(err) > std::strlen(want));
}

static bool one(const SmallPack& p) {
  if (!small_pack_here(p)) return std::printf("  %s: no pack, skipped\n", p.name), false;
  const std::string path = small_pack_path(p);
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {path.c_str(), nullptr, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  const char* arch = osmos_facts(m).family;
  std::printf("  %s (%s):\n", p.name, arch);
  if (!std::strcmp(arch, "lfm3")) {  // an option this family refuses: osmos1.7b's every weight resident, kv_q8
    OsmosOptions bad = small_pack_options(m, 1024);
    bad.kv_q8 = true;
    err[0] = 0;
    CHECK(!osmos_create(m, &bad, err));
  } else {  // the others' LSA maps (osmos1.7b's alone)
    OsmosFiles lsa = files;
    lsa.lsa = path.c_str();
    err[0] = 0;
    CHECK(!osmos_open(&lsa, err));
  }
  named_once(arch, "a refused option", err);
  // 0.16.0's options (the env knobs INK2_PROFILE, OSMOS_LFM3_STAGES were): profile Inkling's, rope_stages osmos1.7b's -
  // each refused by a family that does not take it, a malformed table refused by the one that does
  {
    const bool ink = !std::strcmp(arch, "inkling2"), lfm = !std::strcmp(arch, "lfm3");
    OsmosOptions q = small_pack_options(m, 1024);
    q.profile = !ink, q.rope_stages = lfm ? "0:1,1500:4x" : "0:1";
    err[0] = 0;
    CHECK(!osmos_create(m, &q, err));
    named_once(arch, ink ? "rope_stages refused" : lfm ? "profile refused" : "profile and rope_stages refused", err);
    if (lfm) {  // a well-formed table taken; a malformed one refused, saying so
      q.profile = false;
      err[0] = 0;
      CHECK(!osmos_create(m, &q, err) && std::strstr(err, "rope_stages"));
      q.rope_stages = "0:1,1500:2";
      Osmos* ok = osmos_create(m, &q, err);
      if (!ok) std::fprintf(stderr, "  %s\n", err);
      CHECK(ok);
      osmos_destroy(ok);
    }
  }
  // keep (0.26.0, a pruned build) DeepSeek's alone: every small pack's family refuses it, named
  {
    OsmosOptions q = small_pack_options(m, 1024);
    q.keep = 16;
    err[0] = 0;
    CHECK(!osmos_create(m, &q, err) && std::strstr(err, "keep"));
    named_once(arch, "keep refused", err);
  }
  // no_draft_depth (Qwen's MTP head's depth rule off) Qwen's alone: every small pack's family refuses it, named
  {
    OsmosOptions q = small_pack_options(m, 1024);
    q.no_draft_depth = true;
    err[0] = 0;
    CHECK(!osmos_create(m, &q, err) && std::strstr(err, "no_draft_depth"));
    named_once(arch, "no_draft_depth refused", err);
  }
  // recur (a looped adapter: DeepSeek-V4.1 and Qwen): every small pack's family refuses it, named
  {
    OsmosOptions q = small_pack_options(m, 1024);
    q.recur = "/nonexistent", q.recur_passes = 2;
    err[0] = 0;
    CHECK(!osmos_create(m, &q, err) && std::strstr(err, "recur"));
    named_once(arch, "recur refused", err);
    q = small_pack_options(m, 1024);
    q.recur_cd = 0.3f;
    err[0] = 0;
    CHECK(!osmos_create(m, &q, err) && std::strstr(err, "recur"));
    named_once(arch, "orphan recur_cd refused", err);
  }
  // vision (image rows: osmos/run/engine.h's vision) q4x's alone: every small pack's family refuses it, named, and
  // says so before a build (OsmosFacts' vision)
  {
    OsmosOptions q = small_pack_options(m, 1024);
    q.vision = true;
    err[0] = 0;
    CHECK(!osmos_facts(m).vision && !osmos_create(m, &q, err) && std::strstr(err, "vision"));
    named_once(arch, "vision refused", err);
  }
  // an option the family has no use for refused, never ignored (0.16.0: one table, the engine's - stream_ngram was
  // taken silently by every family but Qwen's, no_guess by Inkling's), the option named
  {
    OsmosOptions q = small_pack_options(m, 1024);
    q.stream_ngram = true;
    err[0] = 0;
    CHECK(!osmos_create(m, &q, err) && std::strstr(err, "stream_ngram"));
    named_once(arch, "stream_ngram refused", err);
    if (!std::strcmp(arch, "inkling2")) {
      q = small_pack_options(m, 1024);
      q.no_guess = true;
      err[0] = 0;
      CHECK(!osmos_create(m, &q, err) && std::strstr(err, "no_guess"));
      named_once(arch, "no_guess refused", err);
      q = small_pack_options(m, 1024);
      q.npu_share = 0.5f;
      err[0] = 0;
      CHECK(!osmos_create(m, &q, err) && std::strstr(err, "npu"));
      named_once(arch, "npu_share refused", err);
    }
  }
  if (p.drafter) {  // a drafter that is not one (the model's own file): the family named once, its drafter's cause after
    OsmosOptions d = small_pack_options(m, 1024);
    d.drafter = path.c_str();
    err[0] = 0;
    CHECK(!osmos_create(m, &d, err));
    named_once(arch, "not a drafter", err);
    CHECK(count(err, arch) == 1);  // (no inner name of the family's own: "inkling2_mtp")
  }
  const OsmosOptions o = small_pack_options(m, 1024);
  Osmos* e = osmos_create(m, &o, err);
  CHECK(e);
  OsmosSeq* s = oseq_create(e, err);
  CHECK(s);
  std::vector<OsmosSeq*> ss(1024, s);
  std::vector<int32_t> t(1024, 100);
  err[0] = 0;
  CHECK(!osmos_batch(e, ss.data(), t.data(), 1024, err));  // (every row kept: past the logits' rows)
  named_once(arch, "a step past its logits' rows", err);
  oseq_destroy(s);  // (a sequence after a refused step: Inkling's failed, osmos1.7b's as it was - phase 3's contract)
  CHECK((s = oseq_create(e, err)));
  for (auto& q : ss) q = s;
  CHECK(oseq_prompt(s, 16) && osmos_batch(e, ss.data(), t.data(), 16, err));
  int32_t id = 0;
  err[0] = 0;
  CHECK(!osmos_greedy(e, 0, 1, &id, err));  // (a prompt's end told: row 0's logits not kept)
  // the engine's own refusal since 0.16.0 (its kept view, osmos/gpu/kept.h, every family's): no family named
  std::printf("    a pick of a row not kept (the engine's): %s\n", err);
  CHECK(std::strstr(err, "kept no logits") && !std::strstr(err, arch));
  // osmos_greedy_except / osmos_sample_except: NULL except with n > 0 refused; invalid sampling refused before GPU work
  CHECK(osmos_greedy(e, 15, 1, &id, err));
  const OsmosSampling good_s = {1.0f, 1.0f, 0, 42}, bad_s = {INFINITY, 1.0f, 0, 42};
  err[0] = 0;
  CHECK(!osmos_greedy_except(e, 15, nullptr, 1, &id, err) && err[0] && !std::strstr(err, "not kept"));
  err[0] = 0;
  CHECK(!osmos_sample_except(e, 15, &good_s, 1, nullptr, 1, &id, err) && err[0] && !std::strstr(err, "not kept"));
  err[0] = 0;
  CHECK(!osmos_sample_except(e, 15, &bad_s, 1, &id, 0, &id, err) && err[0] && !std::strstr(err, "not kept"));
  const int32_t out[1] = {-1};
  err[0] = 0;
  CHECK(!osmos_batch(e, ss.data(), out, 1, err) && !std::strstr(err, arch));  // the engine's own: no family's
  std::printf("    the engine's own: %s\n", err);
  // KV pool stats + kv_bytes validation: stats report non-zero pool, oseq_pages tracks s, both kv_tokens+kv_bytes refused
  {
    OsmosStats st = {};
    osmos_stats(e, &st);
    CHECK(st.kv_pages >= 2 && st.kv_page_tokens == 512 && st.kv_bytes > 0 && st.kv_used == oseq_pages(s) &&
          oseq_pages(s) == 1 && !osmos_kv_full(e));
    OsmosOptions both = small_pack_options(m, 1024);
    both.kv_tokens = 1024, both.kv_bytes = 64ull << 20;
    err[0] = 0;
    CHECK(!osmos_create(m, &both, err) && std::strstr(err, "kv_tokens"));
    OsmosOptions neg_cpu = small_pack_options(m, 1024);
    neg_cpu.cpu_threads = -1;
    err[0] = 0;
    CHECK(!osmos_create(m, &neg_cpu, err) && std::strstr(err, "cpu_threads") && !std::strstr(err, arch));
    OsmosOptions tiny = small_pack_options(m, 1024);
    tiny.kv_bytes = 1;
    err[0] = 0;
    CHECK(!osmos_create(m, &tiny, err) && std::strstr(err, "KV page"));
    const uint64_t one_page = st.kv_bytes / st.kv_pages;
    OsmosOptions two_p = small_pack_options(m, 1024);
    two_p.kv_bytes = 2 * one_page;
    Osmos* e2 = osmos_create(m, &two_p, err);
    CHECK(e2);
    OsmosStats st2 = {};
    osmos_stats(e2, &st2);
    CHECK(st2.kv_pages == 2 && st2.kv_bytes == 2 * one_page);
    {  // osmos_kv_full is the last step's refusal alone: a later step refused for another cause never reports it
      OsmosSeq* a = oseq_create(e2, err);
      OsmosSeq* b = oseq_create(e2, err);
      CHECK(a && b);
      std::vector<OsmosSeq*> as(600, a);
      std::vector<int32_t> t6(600, 100);
      CHECK(oseq_prompt(a, 600) && osmos_read(e2, as.data(), t6.data(), 600, err) && oseq_pages(a) == 2);
      err[0] = 0;
      CHECK(!osmos_read(e2, &b, t6.data(), 1, err) && osmos_kv_full(e2));
      err[0] = 0;
      CHECK(!osmos_read(e2, &b, out, 1, err) && !osmos_kv_full(e2));
      oseq_destroy(b);
      oseq_destroy(a);
    }
    osmos_destroy(e2);
    std::printf("    kv_pool: %u pages (%.2f MiB/page), kv_bytes sizing & refusals ok\n", st.kv_pages,
                one_page / 1048576.0);
  }
  oseq_destroy(s);
  osmos_destroy(e);
  osmos_close(m);
  return true;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_engine_errors_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_engine_errors_gpu] skipped: no GPU\n"), 77;
  int ran = 0;
  for (const SmallPack& p : kSmallPacks) ran += one(p);
  if (!ran) return std::printf("[test_engine_errors_gpu] skipped: no pack\n"), 77;
  std::printf("[test_engine_errors_gpu] ok\n");
  return 0;
}
