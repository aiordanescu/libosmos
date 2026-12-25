// one ownership tree, every byte counted (SCOPE.md; DESIGN.md "phase 3's finish line"): an engine's every allocation
// through its ledger - what the library's own code holds from HIP and HSA (alloc_count.h: the linker's --wrap) the
// ledger's count, byte for byte, after osmos_create, with sequences, after a step and a drafted round, after a
// sequence's destroy; and after osmos_destroy and osmos_close nothing held at all. every family's pack (a name: that
// pack alone), and DeepSeek's (with DSpark beside it too), Qwen4's and Qwen3.8's with a looped adapter at T = 2 (the
// recur module's buffers its own record's; Qwen4's Loop4-HC with Prompt-Split: its bridges and history); 77 if none
// here. a vision pack with its projector laid out (the installer's --vision): the encoder (src/vision) made first on a
// ledger of its own, as osmos-serve makes it, its bytes that ledger's beside the engine's, a real image's rows read,
// and every byte of both given back.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "alloc_count.h"
#include "../png_writer.h"
#include "osmos/mem/ledger.h"
#include "osmos/vision/vision.h"
#include "small_packs.h"
#include "test_fit.h"

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

struct Pack {
  const char* name;
  const char* model;    // under $HOME
  const char* lsa;      // under $HOME, or NULL
  const char* drafter;  // under $HOME, or NULL
  bool smallest;        // the smallest build (every expert streamed): a pack past this machine's memory whole
  bool need_drafter;    // skip if drafter is absent (avoids duplicating the base pack without it)
  const char* recur;    // under $HOME: a looped adapter run at T = 2 (skipped when absent), or NULL
  bool prompt_split;    // the adapter's Prompt-Split on (Loop4-HC's)
  bool vision;          // a build that takes image rows (OsmosOptions' vision): its tables and rows' buffers counted
  const char* mmproj;   // under $HOME, or NULL: the vision encoder's projector (its rows read, not zeros)
  bool int4;            // opt-in whole-engine W4A4 (--int4)
  const char* engram;   // under $HOME, or NULL: external Engram table (--engram)
  const char* overlay;  // under $HOME, or NULL: a dense overlay (--overlay)
  OsmosDenseQuant dense;  // the dense matrices rounded at upload (--q8-dense)
};

static const Pack kPacks[] = {
    // 0.17.1: v-r15 (Q8_0) and its maps; the v-r10 DFlash2 drafter kept for its buffers' count (the pack ships none)
    {"osmos1.7b", "/Models/osmos/osmos1.7b/osmos1.7b-Q8_0.gguf",
     "/Models/osmos/osmos1.7b/osmos1.7b-v-r15-lsa-maps.safetensors", "/Models/osmos1.7b/osmos1.7b-dflash2-Q4_0.gguf"},
    {"inkling-2-mini", "/Models/osmos/inkling-2-mini/Inkling-2-Mini-00001-of-00002.gguf", nullptr,
     "/Models/osmos/inkling-2-mini/ink2-mini-mtp-q8.gguf"},
    {"inkling-2-mini-dflash2", "/Models/osmos/inkling-2-mini/Inkling-2-Mini-00001-of-00002.gguf", nullptr,
     "/Models/inkling2-mini/osmos/ink2-mini-dflash2-q8.gguf", false, true},
    {"osmos-evo-inkling", "/Models/osmos/osmos-evo-inkling/Inkling-2-Small-UD-IQ1_S-00001-of-00005.gguf", nullptr,
     nullptr, true},
    {"qwen38-ud-iq3_xxs", "/Models/osmos/qwen38-ud-iq3_xxs/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf", nullptr,
     "/Models/qwen38/DFlash2/dflash2-Q8_0.gguf", true},
    // and with Jason Titus's alesha-v3 adapter at T = 2 (bridges and LoRAs on the GPU), drafted by its MTP head (the
    // loop refuses DFlash2's taps)
    {"qwen38-ud-iq3_xxs-recur", "/Models/osmos/qwen38-ud-iq3_xxs/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf",
     nullptr, "/Models/osmos/qwen38-ud-iq3_xxs/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", true, false,
     "/osmos-recur-adapters/qwen38/titus/ckpt_final.safetensors"},
    {"qwen38-ud-iq3_xxs-vision", "/Models/osmos/qwen38-ud-iq3_xxs/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf",
     nullptr, nullptr, true, false, nullptr, false, true, "/Models/osmos/qwen38-ud-iq3_xxs/mmproj-BF16.gguf"},
    {"hy4-flash", "/Models/osmos/hy4-flash/Hy4-flash-Q3_K-00001-of-00002.gguf", nullptr,
     "/Models/osmos/hy4-flash/model-00148-of-00148.safetensors", true},
    {"osmos-evo", "/Models/osmos/osmos-evo/DeepSeek-V4.1-Flash-1017-osmos-evo-A2-00001-of-00005.gguf", nullptr, nullptr,
     false},
    {"osmos-evo-recur", "/Models/osmos/osmos-evo/DeepSeek-V4.1-Flash-1017-osmos-evo-A2-00001-of-00005.gguf", nullptr,
     nullptr, false, false, "/Models/looped-dsv41/checkpoints/v41-000060"},
    // and with DSpark beside it (its taps, layers 37-39, past the core): the drafted round's buffers too
    {"osmos-evo-recur-dspark", "/Models/osmos/osmos-evo/DeepSeek-V4.1-Flash-1017-osmos-evo-A2-00001-of-00005.gguf",
     nullptr, "/Models/osmos/osmos-evo/dspark", false, true, "/Models/looped-dsv41/checkpoints/v41-000060"},
    // Qwen4-35B-A3B (UD-IQ4_XS, the q4x family) stock and with Jason Titus's alesha-v3 adapter (its bridges on the GPU)
    {"qwen4-iq4xs", "/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", nullptr, nullptr, false},
    {"qwen4-iq4xs-recur", "/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", nullptr, nullptr,
     false, false, "/osmos-recur-adapters/titus/ckpt_best_alesha_v3.safetensors"},
    {"qwen4-iq4xs-recur-x", "/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", nullptr, nullptr,
     false, false, "/osmos-recur-adapters/xupremix/ckpt_final.safetensors"},  // (its LoRAs on the GPU too)
    // and with Loop4-HC v3.0 at T = 2, Prompt-Split: its bridges' weights, gates and history its record's
    {"qwen4-iq4xs-recur-l4hc", "/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", nullptr,
     nullptr, false, false, "/osmos-recur-adapters/loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors", true},
    {"coder27", "/Models/coder390-halo/models/osmos-vibes-nvfp4.gguf", nullptr, nullptr,
     false},  // (the 27B: no pack ships it, the engine still builds it)
    {"minicpm5", "/Models/minicpm5/q8_0/MiniCPM5-15B-A2.5B-Q8_0.gguf", nullptr,
     "/Models/minicpm5/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf", false},
    // v0.34.1 Muse-Glimmer-1.5 default W4A8 + FQ4-repacked DFlash-2 drafter
    {"mg-30b", "/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", nullptr,
     "/Models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", false, false, nullptr, false, false, nullptr,
     false},
    // v0.34.0 whole-engine opt-in W4A4 (--int4): byte-exact HIP alloc == ledger == 0 after destroy across families
    {"osmos1.7b-int4", "/Models/osmos/osmos1.7b/osmos1.7b-Q8_0.gguf", nullptr, nullptr, false, false, nullptr, false,
     false, nullptr, true},
    {"mg-30b-int4", "/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", nullptr,
     "/Models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", false, false, nullptr, false, false, nullptr,
     true},
    {"minicpm5-int4", "/Models/osmos/minicpm5/MiniCPM5-15B-A2.5B-Q8_0.gguf", nullptr,
     "/Models/osmos/minicpm5/MiniCPM5-15B-A2.5B-DSpark.gguf", false, false, nullptr, false, false, nullptr, true},
    {"qwen4-fp8-int4", "/Models/qwen4-35b-a3b-fp8/Qwen4-35B-A3B-FP8.gguf", nullptr, nullptr, false, false, nullptr,
     false, false, nullptr, true, "/Models/osmos/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16.gguf_file"},
    {"inkling-2-mini-int4", "/Models/inkling2-mini/osmos/ink2-mini-00001-of-00002.gguf", nullptr,
     "/Models/inkling2-mini/osmos/ink2-mini-dflash2-q8.gguf", false, false, nullptr, false, false, nullptr, true},
    // and as it is: a decode's experts beside its mixer (hip_m5_fuse.c), their buffers made once the experts are placed
    {"nemochonk-nano", "/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf", nullptr, "inline", false},
    {"nemochonk-nano-int4", "/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf", nullptr, "inline", false,
     false, nullptr, false, false, nullptr, true},
    // its Q8_0 head read through a Q4_0 copy (osmos/gpu/m5_head.h): the copy and its bounds counted
    {"nemochonk-nano-q8", "/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf", nullptr, "inline", false,
     false, nullptr, false, false, nullptr, false, nullptr, "/Models/nemochonk-nano-95b-gguf/m5-nano-dense-q8.gguf"},
    // the same head made at upload, and no drafter whose copy it could share
    {"nemochonk-nano-q8-dense", "/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf", nullptr, nullptr, false,
     false, nullptr, false, false, nullptr, false, nullptr, nullptr, OSMOS_DQ_Q8},
};

static std::string home(const char* p) {
  const char* h = std::getenv("HOME");
  return p ? std::string(h ? h : "") + p : std::string();
}

static uint64_t held_by(const Osmos* e) {
  OsmosStats st = {};
  osmos_stats(e, &st);
  return st.held;
}

static OsmosLedger* g_enc_ledger;  // the vision encoder's, while one is made (its bytes beside the engine's)

// the library's bytes the ledgers', said where they part
static void same(const char* pack, const char* when, const Osmos* e, uint64_t outside) {
  const uint64_t lib = alloc_count::held() - outside, led = held_by(e) + ledger_taken(g_enc_ledger);
  std::printf("  %s %s: %.2f MiB held, %.2f MiB counted\n", pack, when, lib / 1048576.0, led / 1048576.0);
  CHECK(lib == led);
}

static std::string resolve_model(const Pack& p) {
  std::string m = home(p.model);
  if (!access(m.c_str(), R_OK)) return m;
  if (!std::strncmp(p.name, "qwen4-", 6)) {
    if (const char* ev = std::getenv("OSMOS_TEST_QWEN4")) return ev;
    std::string fb = home("/Models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
    if (!access(fb.c_str(), R_OK)) return fb;
  }
  return m;
}

static std::string resolve_recur(const Pack& p) {
  if (!p.recur) return {};
  std::string r = home(p.recur);
  if (!access(r.c_str(), R_OK)) return r;
  static const char kPref[] = "/osmos-recur-adapters/";
  if (!std::strncmp(p.recur, kPref, sizeof(kPref) - 1)) {
    const char* rel = p.recur + (sizeof(kPref) - 1);
    if (const char* ev = std::getenv("OSMOS_TEST_RECUR")) return std::string(ev) + "/" + rel;
    std::string fb = home("/Models/looped-qwen4/") + rel;
    if (!access(fb.c_str(), R_OK)) return fb;
  }
  return r;
}

static bool one(const Pack& p) {
  const std::string model = resolve_model(p), lsa = home(p.lsa),
                    drafter = (p.drafter && !std::strcmp(p.drafter, "inline")) ? std::string("inline") : home(p.drafter),
                    recur = resolve_recur(p), engram = home(p.engram), overlay = home(p.overlay);
  const bool df_ok = p.drafter && (!std::strcmp(p.drafter, "inline") || !access(drafter.c_str(), R_OK));
  if (access(model.c_str(), R_OK) || (p.need_drafter && !df_ok) || (p.recur && access(recur.c_str(), R_OK)) ||
      (p.engram && access(engram.c_str(), R_OK)) || (p.overlay && access(overlay.c_str(), R_OK)))
    return std::printf("  %s: no pack, skipped\n", p.name), false;
  const uint64_t before = alloc_count::held();
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model.c_str(), p.engram ? engram.c_str() : nullptr,
                      p.overlay ? overlay.c_str() : nullptr,
                      p.lsa && !access(lsa.c_str(), R_OK) ? lsa.c_str() : nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  const uint64_t opened = alloc_count::held();  // (the model's own: not the engine's tree)
  const std::string mmproj = home(p.mmproj);
  OsmosVision* enc = nullptr;  // the encoder first, on its own ledger (osmos-serve's order: the build sized around it)
  if (p.mmproj && !access(mmproj.c_str(), R_OK)) {
    const OsmosVisionOpts vo = {mmproj.c_str(), OSMOS_VISION_QWEN_MIN_PIXELS, 1024ull * 1024,
                                OSMOS_VISION_QWEN_MAX_PIXELS};
    CHECK((g_enc_ledger = ledger_create(0, err)));
    if (!(enc = osmos_vision_create(&vo, g_enc_ledger, err))) std::fprintf(stderr, "  %s\n", err);
    CHECK(enc && osmos_vision_n_embd(enc) == osmos_facts(m).embd);
    CHECK(alloc_count::held() - opened == ledger_taken(g_enc_ledger));
    std::printf("  %s encoder: %.2f MiB in its ledger\n", p.name, ledger_taken(g_enc_ledger) / 1048576.0);
  }
  OsmosOptions o = small_pack_options(m, 4096);
  if (df_ok) o.drafter = drafter.c_str();
  if (p.smallest) o.budget = 1;
  if (p.recur) o.recur = recur.c_str(), o.recur_passes = 2, o.recur_prompt_split = p.prompt_split;
  o.vision = p.vision;
  if (p.int4) o.int4 = true, o.no_int8 = false;
  o.dense_quant = p.dense;
  if (p.engram) o.stream_ngram = true;
  Osmos* e = nullptr;
  if (!std::strcmp(osmos_facts(m).family, "deepseek41")) {
    // DeepSeek's budget its resident experts' alone (phase 4's one meaning): sized as its engine test sizes it
    // (test_fit.h: 64 GiB its own, lowered where the machine leaves no room)
    TestFit fit = {[&](uint64_t b) { o.budget = b; return (e = osmos_create(m, &o, err)) != nullptr; },
                   [&] { OsmosStats st; osmos_stats(e, &st); return st.budget; },
                   [&](uint64_t* r) { return osmos_room(e, r); }, [&] { osmos_destroy(e), e = nullptr; }};
    uint64_t budget = 0;
    CHECK(test_fit(fit, 64ull << 30, &budget));
  } else
    e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  %s\n", err);
  CHECK(e);
  same(p.name, "built", e, opened);

  OsmosSeq* s[2] = {oseq_create(e, err), oseq_create(e, err)};
  CHECK(s[0] && s[1]);
  same(p.name, "two sequences", e, opened);
  constexpr uint32_t kN = 32;
  std::vector<int32_t> t(kN);
  for (uint32_t i = 0; i < kN; i++) t[i] = (int32_t) (100 + 7 * i);
  OsmosSeq* ss[kN];
  for (uint32_t i = 0; i < kN; i++) ss[i] = s[0];
  CHECK(oseq_prompt(s[0], kN));
  CHECK(osmos_batch(e, ss, t.data(), kN, err));
  same(p.name, "a prompt read", e, opened);
  if (p.vision) {  // an image's rows read (2 x 2 of them, zeros): the step's tables and rows the build's own
    const uint32_t embd = osmos_facts(m).embd;
    std::vector<float> rows(4ull * embd, 0.0f);
    const OsmosImage im = {1, 2, 2, 4, embd, rows.data()};
    const OsmosSpan sp = {1, 4, 0, &im};
    CHECK(osmos_read_spans(e, ss, t.data(), 6, &sp, 1, err));
    same(p.name, "an image read", e, opened);
    if (enc) {  // the encoder's rows of a real picture (a 300 x 200 gradient), read where its placeholders are
      std::vector<uint8_t> px(300 * 200 * 3);
      for (size_t i = 0; i < px.size(); i++) px[i] = (uint8_t) (i * 7 + i / 900);
      Bytes b = png(300, 200, 3, px.data(), 1);
      OsmosVisionEmbeds v = {};
      if (!osmos_vision_encode(enc, b.b, b.len, &v, err)) std::fprintf(stderr, "  %s\n", err);
      CHECK(v.rows && v.n_embd == embd && v.n_tokens == v.t * v.h * v.w);
      free(b.b);
      same(p.name, "an image encoded", e, opened);
      const OsmosImage ie = {v.t, v.h, v.w, v.n_tokens, v.n_embd, v.rows};
      OsmosSeq* sv = oseq_create(e, err);
      CHECK(sv);
      std::vector<int32_t> tv(v.n_tokens + 2, 100);
      std::vector<OsmosSeq*> sq(tv.size(), sv);
      const OsmosSpan spv = {1, v.n_tokens, 0, &ie};
      CHECK(oseq_prompt(sv, (uint32_t) tv.size()));
      CHECK(osmos_read_spans(e, sq.data(), tv.data(), (uint32_t) tv.size(), &spv, 1, err));
      same(p.name, "the encoder's rows read", e, opened);
      oseq_destroy(sv);
      osmos_vision_embeds_free(&v);
    }
  }
  if (osmos_block(e)) {  // a drafted round: the seed and a draft
    int32_t y = 0;
    CHECK(osmos_greedy(e, kN - 1, 1, &y, err));
    CHECK(oseq_seed(s[0], 0, kN, err));
    int32_t drafts[OSMOS_MAX_BLOCK];
    float conf[OSMOS_MAX_BLOCK];
    CHECK(oseq_draft(s[0], y, 0.0f, 0.0f, drafts, conf, err) >= 0);
    same(p.name, "a drafted round", e, opened);
  }
  const uint64_t two = held_by(e);
  oseq_destroy(s[1]);
  CHECK(held_by(e) < two);
  same(p.name, "a sequence destroyed", e, opened);
  oseq_destroy(s[0]);
  osmos_destroy(e);
  if (enc) {
    osmos_vision_destroy(enc);
    CHECK(ledger_taken(g_enc_ledger) == 0);
    ledger_destroy(g_enc_ledger), g_enc_ledger = nullptr;
  }
  if (alloc_count::held() != opened) alloc_count::say(opened);
  CHECK(alloc_count::held() == opened);  // the engine's whole tree given back
  osmos_close(m);
  if (alloc_count::held() != before) alloc_count::say(before);
  CHECK(alloc_count::held() == before);
  std::printf("  %s: destroyed, every byte given back\n", p.name);
  return true;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_engine_ledger_gpu] start\n");
  int ran = 0;
  for (const Pack& p : kPacks)  // (a pack named: that one alone - a family's commit checks its own)
    if (argc < 2 || !std::strcmp(argv[1], p.name)) ran += one(p);
  if (!ran) return std::printf("[test_engine_ledger_gpu] skipped: no ledgered pack here\n"), 77;
  std::printf("[test_engine_ledger_gpu] ok\n");
  return 0;
}
