// Live 95B Mistral 5 Nano (NemoChonk-95B-A7B-Preview) end-to-end GPU parity, 3-step MTP, and 0-ULP invariance test
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/kept.h"
#include "osmos/gpu/ops.h"
#include "osmos/m5/forward.h"
#include "osmos/m5/weights.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/gguf.h"
#include "osmos/run/fit.h"
}

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

struct Golden {
  uint32_t n_prompt, n_decode, dim, vocab, n_ckpts, n_mtp;
  std::vector<int32_t> prompt_ids, decode_ids, ckpt_ids, mtp_ids;
  std::vector<float> prefill_h, prefill_logits;
  std::vector<std::vector<float>> ckpts;
  std::vector<std::vector<float>> decode_h, decode_logits;
  std::vector<std::vector<float>> mtp_h, mtp_logits;
};

static bool load_golden(const char* path, Golden& g) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  char magic[4];
  uint32_t hdr[7];
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "M5GL", 4) != 0 || fread(hdr, 4, 7, f) != 7 || hdr[0] != 1u) {
    fclose(f);
    return false;
  }
  g.n_prompt = hdr[1]; g.n_decode = hdr[2]; g.dim = hdr[3]; g.vocab = hdr[4]; g.n_ckpts = hdr[5]; g.n_mtp = hdr[6];
  g.prompt_ids.resize(g.n_prompt);
  g.decode_ids.resize(g.n_decode);
  g.ckpt_ids.resize(g.n_ckpts);
  g.mtp_ids.resize(g.n_mtp);
  CHECK(fread(g.prompt_ids.data(), 4, g.n_prompt, f) == g.n_prompt);
  CHECK(fread(g.decode_ids.data(), 4, g.n_decode, f) == g.n_decode);
  CHECK(fread(g.ckpt_ids.data(), 4, g.n_ckpts, f) == g.n_ckpts);
  CHECK(fread(g.mtp_ids.data(), 4, g.n_mtp, f) == g.n_mtp);
  g.prefill_h.resize((size_t) g.n_prompt * g.dim);
  g.prefill_logits.resize(g.vocab);
  CHECK(fread(g.prefill_h.data(), 4, g.prefill_h.size(), f) == g.prefill_h.size());
  CHECK(fread(g.prefill_logits.data(), 4, g.vocab, f) == g.vocab);
  g.ckpts.resize(g.n_ckpts);
  for (uint32_t i = 0; i < g.n_ckpts; i++) {
    g.ckpts[i].resize(3u * g.dim);
    CHECK(fread(g.ckpts[i].data(), 4, 3u * g.dim, f) == 3u * g.dim);
  }
  g.decode_h.resize(g.n_decode);
  g.decode_logits.resize(g.n_decode);
  for (uint32_t i = 0; i < g.n_decode; i++) {
    g.decode_h[i].resize(g.dim);
    g.decode_logits[i].resize(g.vocab);
    CHECK(fread(g.decode_h[i].data(), 4, g.dim, f) == g.dim);
    CHECK(fread(g.decode_logits[i].data(), 4, g.vocab, f) == g.vocab);
  }
  g.mtp_h.resize(g.n_mtp);
  g.mtp_logits.resize(g.n_mtp);
  for (uint32_t i = 0; i < g.n_mtp; i++) {
    g.mtp_h[i].resize(g.dim);
    g.mtp_logits[i].resize(g.vocab);
    CHECK(fread(g.mtp_h[i].data(), 4, g.dim, f) == g.dim);
    CHECK(fread(g.mtp_logits[i].data(), 4, g.vocab, f) == g.vocab);
  }
  fclose(f);
  return true;
}

static double cosine(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; i++) {
    dot += (double) a[i] * b[i];
    na += (double) a[i] * a[i];
    nb += (double) b[i] * b[i];
  }
  return dot / (sqrt(na) * sqrt(nb) + 1e-30);
}

static float max_abs_diff(const float* a, const float* b, size_t n) {
  float m = 0.0f;
  for (size_t i = 0; i < n; i++) m = fmaxf(m, fabsf(a[i] - b[i]));
  return m;
}

static void check_bit_exact(const float* a, const float* b, size_t n, const char* tag) {
  for (size_t i = 0; i < n; i++) {
    uint32_t ua, ub;
    memcpy(&ua, &a[i], 4);
    memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      fprintf(stderr, "FAIL 0-ULP %s at %zu: %.9g (0x%08x) != %.9g (0x%08x)\n", tag, i, a[i], ua, b[i], ub);
      exit(1);
    }
  }
}

struct ProbeCtx {
  const Golden* g;
  uint32_t n_tok;
  uint32_t hits;
  double min_cos;
};

static void ckpt_probe(const char* step, int layer, int sub, void* dev, uint64_t n, bool ints, void* arg) {
  (void) sub; (void) ints;
  ProbeCtx* c = (ProbeCtx*) arg;
  if (strcmp(step, "block_R") != 0) return;
  for (uint32_t i = 0; i < c->g->n_ckpts; i++) {
    if (c->g->ckpt_ids[i] != layer) continue;
    const size_t sd = 3u * c->g->dim;
    CHECK(n == (uint64_t) c->n_tok * sd);
    std::vector<float> got(sd);
    CHECK(hipMemcpy(got.data(), (const float*) dev + (size_t) (c->n_tok - 1) * sd, sd * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess);
    double cos_v = cosine(got.data(), c->g->ckpts[i].data(), sd);
    float ma = max_abs_diff(got.data(), c->g->ckpts[i].data(), sd);
    printf("  block %2d R[-1]: cos=%.6f max_abs=%.4f\n", layer, cos_v, ma);
    CHECK(cos_v > c->min_cos);
    c->hits++;
  }
}

struct MemBuf {
  std::vector<uint8_t> data;
  size_t off;
};
static bool mem_sink(void* ctx, const void* p, size_t n) {
  MemBuf* b = (MemBuf*) ctx;
  const uint8_t* u = (const uint8_t*) p;
  b->data.insert(b->data.end(), u, u + n);
  return true;
}
static bool mem_src(void* ctx, void* p, size_t n) {
  MemBuf* b = (MemBuf*) ctx;
  if (b->off + n > b->data.size()) return false;
  memcpy(p, b->data.data() + b->off, n);
  b->off += n;
  return true;
}

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) return 77;
  const char* model_path = getenv("OSMOS_M5_MODEL");
  if (!model_path) model_path = "/home/sirg/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf";
  const char* golden_path = getenv("OSMOS_M5_GOLDEN");
  if (!golden_path) golden_path = "/home/sirg/Models/nemochonk-nano-95b-gguf/m5_golden.bin";

  Golden g;
  if (!load_golden(golden_path, g)) {
    printf("SKIP: golden %s not present\n", golden_path);
    return 77;
  }
  FILE* tf = fopen(model_path, "rb");
  if (!tf) {
    printf("SKIP: model %s not present\n", model_path);
    return 77;
  }
  fclose(tf);

  const char* ov_path = getenv("OSMOS_M5_OVERLAY");
  char err[OSMOS_ERR] = "";
  Gguf* gg = gguf_create(model_path, err);
  if (!gg) { fprintf(stderr, "gguf_create failed: %s\n", err); return 1; }
  Gguf* ov = ov_path && *ov_path ? gguf_create(ov_path, err) : nullptr;
  if (ov_path && *ov_path && !ov) { fprintf(stderr, "gguf_create(overlay) failed: %s\n", err); return 1; }
  M5Weights* w = m5_weights_create_with(gg, ov, err);
  if (!w) { fprintf(stderr, "m5_weights_create_with failed: %s\n", err); return 1; }

  M5Options opts = {};
  opts.max_ctx = 4096;
  opts.max_tokens = 64;
  opts.budget = FIT_BUDGET_NOW;
  opts.kv_tokens = 4096;
  opts.no_draft_depth = true;
  opts.no_int8 = getenv("OSMOS_M5_NO_INT8") != nullptr;
  const char* dense = getenv("OSMOS_M5_DENSE");  // "q8", "q5k": the dense matrices rounded at upload
  if (dense) opts.dense_quant = !strcmp(dense, "q5k") ? OSMOS_DQ_Q5K : OSMOS_DQ_Q8;
  const bool rounded = ov || dense;
  const uint32_t head = opts.dense_quant == OSMOS_DQ_Q8 ? (uint32_t) QTYPE_Q8_0 : (uint32_t) w->output->type;
  const bool screened = opts.dense_quant != OSMOS_DQ_Q5K && (head == QTYPE_Q8_0 || head == QTYPE_BF16);
  // a screened head's build as the server's, with a ledger: without one a step is a captured graph, its head whole
  OsmosLedger* ledger = screened ? ledger_create(FIT_RAM_FREE, err) : nullptr;
  CHECK(!screened || ledger);
  opts.ledger = ledger;
  M5Forward* f = m5_forward_create_with(w, &opts, err);
  if (!f) { fprintf(stderr, "m5_forward_create_with failed: %s\n", err); return 1; }
  printf("Loaded m5: %.2f GiB total (whole=%d, resident=%.1f%%, has_mtp=%d, depth=%u%s)\n",
         (double) m5_forward_bytes(f) / (1024.0 * 1024.0 * 1024.0), (int) m5_forward_whole(f),
         100.0f * m5_forward_resident_frac(f), (int) m5_forward_has_mtp(f), m5_forward_mtp_depth(f),
         ov ? ", overlay" : "");

  M5Seq* s = m5_seq_create(f, err);
  CHECK(s != nullptr);

  // 1. Prefill (6 tokens) + verify all 5 block checkpoints
  ProbeCtx pctx = {&g, g.n_prompt, 0, rounded ? 0.990 : 0.999};
  m5_forward_probe(f, ckpt_probe, &pctx);
  uint32_t plen = g.n_prompt;
  CHECK(m5_step(f, &s, &plen, 1, g.prompt_ids.data(), nullptr, err));
  m5_forward_probe(f, nullptr, nullptr);
  CHECK(pctx.hits == g.n_ckpts);

  // Check prefill hidden & logits vs golden
  std::vector<float> ph_got((size_t) g.n_prompt * g.dim);
  CHECK(hipMemcpy(ph_got.data(), m5_step_hidden(f), ph_got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
  double h_cos = cosine(ph_got.data(), g.prefill_h.data(), ph_got.size());
  const float* plg = m5_logits(f, g.n_prompt - 1);
  CHECK(plg != nullptr);
  std::vector<float> plg_copy(plg, plg + g.vocab);
  double l_cos = cosine(plg_copy.data(), g.prefill_logits.data(), g.vocab);
  int32_t top1 = -1;
  CHECK(m5_greedy(f, g.n_prompt - 1, 1, &top1, err));
  printf("Prefill: h_cos=%.6f logits_cos=%.6f top1=%d (golden=%d, logit=%.3f vs %.3f)\n",
         h_cos, l_cos, top1, g.decode_ids[0], plg_copy[top1], g.prefill_logits[g.decode_ids[0]]);
  const bool q5k = opts.dense_quant == OSMOS_DQ_Q5K;  // against the BF16 golden: 0.965 and 0.966 at the least
  const double min_h_cos = q5k ? 0.95 : rounded ? 0.985 : (opts.no_int8 ? 0.9999 : 0.995);
  const double min_l_cos = q5k ? 0.95 : rounded ? 0.990 : (opts.no_int8 ? 0.9999 : 0.998);
  CHECK(h_cos > min_h_cos && l_cos > min_l_cos && top1 == g.decode_ids[0]);

  // 2. Test 3-step inline MoE MTP right after prefill!
  CHECK(m5_mtp_seed_seq(f, s, 0, (int32_t) g.n_prompt, err));
  CHECK(m5_seq_draft_ready(s));
  int32_t drafts[M5_MTP_BLOCK] = {-1, -1, -1};
  float confs[M5_MTP_BLOCK] = {0};
  int got_d = 0;
  CHECK(m5_mtp_draft_all(f, &s, &top1, 1, g.n_mtp, 0.0f, 0.0f, drafts, confs, M5_MTP_BLOCK, &got_d, err));
  CHECK(got_d == (int) g.n_mtp);
  printf("MTP 3-step drafts: [%d (%.3f), %d (%.3f), %d (%.3f)] vs golden [%d, %d, %d]\n",
         drafts[0], confs[0], drafts[1], confs[1], drafts[2], confs[2], g.mtp_ids[0], g.mtp_ids[1], g.mtp_ids[2]);
  for (uint32_t d = 0; d < g.n_mtp; d++) {
    printf("  MTP d=%u: got=%d (gold_logit=%.3f), gold=%d (gold_logit=%.3f)\n", d, drafts[d],
           g.mtp_logits[d][drafts[d]], g.mtp_ids[d], g.mtp_logits[d][g.mtp_ids[d]]);
  }
  for (uint32_t d = 0; d < g.n_mtp; d++)
    if (drafts[d] != g.mtp_ids[d]) {
      // f->mtp_head is a Q4_0-quantized shortlist: the first draft that differs (at any depth) must be a near-tie;
      // later depths are conditioned on it, so they can differ freely after that
      float margin = g.mtp_logits[d][g.mtp_ids[d]] - g.mtp_logits[d][drafts[d]];
      CHECK(margin < 0.25f);
      break;
    }

  // 3. Verify 4 greedy decode steps match golden!
  std::vector<int32_t> dec_toks;
  std::vector<float> step0_logits, pos10_lg;
  int32_t cur = top1;
  for (uint32_t step = 0; step < g.n_decode; step++) {
    uint32_t one = 1;
    CHECK(m5_step(f, &s, &one, 1, &cur, nullptr, err));
    std::vector<float> dh(g.dim);
    CHECK(hipMemcpy(dh.data(), m5_step_hidden(f), g.dim * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    const float* lg = m5_logits(f, 0);
    CHECK(lg != nullptr);
    int32_t nxt = -1;
    CHECK(m5_greedy(f, 0, 1, &nxt, err));
    double dh_cos = cosine(dh.data(), g.decode_h[step].data(), g.dim);
    double dl_cos = cosine(lg, g.decode_logits[step].data(), g.vocab);
    int32_t g_nxt = (int32_t) (std::max_element(g.decode_logits[step].begin(), g.decode_logits[step].end()) -
                               g.decode_logits[step].begin());
    printf("Decode %u: tok=%d -> next=%d (golden=%d) h_cos=%.6f l_cos=%.6f\n",
           step, cur, nxt, g_nxt, dh_cos, dl_cos);
    if (rounded && nxt != g_nxt) {
      float margin = g.decode_logits[step][g_nxt] - g.decode_logits[step][nxt];
      CHECK(dh_cos > min_h_cos && dl_cos > min_l_cos && margin < 0.5f);
    } else {
      CHECK(dh_cos > min_h_cos && dl_cos > min_l_cos && nxt == g_nxt);
    }
    if (step == 0) step0_logits.assign(lg, lg + g.vocab);
    if (step + 1 == g.n_decode) pos10_lg.assign(lg, lg + g.vocab);
    dec_toks.push_back(cur);
    cur = rounded ? g_nxt : nxt;
  }

  // 4. 0-ULP prefill(6) == token-by-token(1 x 6)!
  M5Seq* s2 = m5_seq_create(f, err);
  CHECK(s2 != nullptr);
  for (uint32_t i = 0; i < g.n_prompt; i++) {
    uint32_t one = 1;
    CHECK(m5_step(f, &s2, &one, 1, &g.prompt_ids[i], nullptr, err));
  }
  const float* s2_lg = m5_logits(f, 0);
  check_bit_exact(s2_lg, plg_copy.data(), g.vocab, "prefill(6) == tok-by-tok(1x6)");
  printf("PASS 0-ULP prefill(6) == tok-by-tok(1x6)\n");

  // 5. 0-ULP rollback + replay on s!
  CHECK(m5_seq_position(s) == (int32_t) (g.n_prompt + g.n_decode));
  CHECK(m5_seq_rollback(s, 3));
  CHECK(m5_seq_position(s) == (int32_t) (g.n_prompt + g.n_decode - 3));
  for (uint32_t step = 1; step < g.n_decode; step++) {
    uint32_t one = 1;
    CHECK(m5_step(f, &s, &one, 1, &dec_toks[step], nullptr, err));
  }
  check_bit_exact(m5_logits(f, 0), pos10_lg.data(), g.vocab, "rollback(3) + replay");
  printf("PASS 0-ULP rollback(3) + replay\n");

  // 6. 0-ULP full state save/load AND lightweight mark save/load!
  // Save state & mark of s2 at pos=6
  MemBuf saved = {{}, 0};
  uint64_t sb = m5_seq_state_bytes(s2);
  CHECK(m5_seq_save_to(s2, mem_sink, &saved, err));
  CHECK(saved.data.size() == sb);
  uint64_t mb = m5_seq_mark_bytes(s2);
  std::vector<uint8_t> mark(mb);
  CHECK(m5_seq_mark_save(s2, mark.data(), mb, err));
  printf("State size at pos=6: %.2f MiB; lightweight mark: %.2f MiB\n",
         (double) sb / (1024.0 * 1024.0), (double) mb / (1024.0 * 1024.0));
  // Advance s2 by 2 tokens, then restore mark -> must match step0_logits 0-ULP!
  {
    uint32_t two = 2;
    CHECK(m5_step(f, &s2, &two, 1, dec_toks.data(), nullptr, err));
    CHECK(m5_seq_mark_load(s2, mark.data(), mb, err));
    CHECK(m5_seq_position(s2) == (int32_t) g.n_prompt);
    uint32_t one = 1;
    CHECK(m5_step(f, &s2, &one, 1, &dec_toks[0], nullptr, err));
    check_bit_exact(m5_logits(f, 0), step0_logits.data(), g.vocab, "mark_load -> step");
    printf("PASS 0-ULP lightweight mark save/load\n");
  }
  // Load full saved state onto fresh s3 -> must match step0_logits 0-ULP!
  M5Seq* s3 = m5_seq_create(f, err);
  CHECK(s3 != nullptr);
  CHECK(m5_seq_load_from(s3, sb, mem_src, &saved, err));
  CHECK(m5_seq_position(s3) == (int32_t) g.n_prompt);
  {
    uint32_t one = 1;
    CHECK(m5_step(f, &s3, &one, 1, &dec_toks[0], nullptr, err));
    check_bit_exact(m5_logits(f, 0), step0_logits.data(), g.vocab, "state_load -> step");
    printf("PASS 0-ULP full state save/load\n");
  }

  // 7. 0-ULP multi-sequence batching invariance (batch s2 + s3 at pos=7 -> step with dec_toks[1])!
  {
    M5Seq* pair[2] = {s2, s3};
    uint32_t lens[2] = {1, 1};
    int32_t toks[2] = {dec_toks[1], dec_toks[1]};
    CHECK(m5_step(f, pair, lens, 2, toks, nullptr, err));
    std::vector<float> b0(m5_logits(f, 0), m5_logits(f, 0) + g.vocab);
    std::vector<float> b1(m5_logits(f, 1), m5_logits(f, 1) + g.vocab);
    check_bit_exact(b0.data(), b1.data(), g.vocab, "batch seq0 == seq1");
    // Rollback s2 by 1 and run solo -> must match b0 0-ULP!
    CHECK(m5_seq_rollback(s2, 1));
    uint32_t one = 1;
    CHECK(m5_step(f, &s2, &one, 1, &dec_toks[1], nullptr, err));
    check_bit_exact(m5_logits(f, 0), b0.data(), g.vocab, "batch == solo");
    printf("PASS 0-ULP multi-sequence batch invariance\n");
  }

  // 8. Exercise WMMA prefill path (n = 12 > M5_MV_TOKENS=8) vs decode path (1 x 12)!
  CHECK(m5_seq_reset_to(s2, err));
  CHECK(m5_seq_reset_to(s3, err));
  std::vector<int32_t> long_p = g.prompt_ids;
  for (uint32_t i = 0; i < g.n_decode; i++) long_p.push_back(dec_toks[i]);
  long_p.push_back(cur);
  long_p.push_back(1);
  CHECK(long_p.size() == 12u);
  std::vector<float> lg_mm_saved;
  {
    uint32_t n12 = 12;
    if (!m5_step(f, &s2, &n12, 1, long_p.data(), nullptr, err)) {
      fprintf(stderr, "m5_step(12) failed: %s\n", err);
      return 1;
    }
    std::vector<float> lg_mm(m5_logits(f, 11), m5_logits(f, 11) + g.vocab);
    lg_mm_saved = lg_mm;
    int32_t id_mm = -1;
    CHECK(m5_greedy(f, 11, 1, &id_mm, err));
    for (uint32_t i = 0; i < 12; i++) {
      uint32_t one = 1;
      CHECK(m5_step(f, &s3, &one, 1, &long_p[i], nullptr, err));
    }
    const float* lg_mv = m5_logits(f, 0);
    int32_t id_mv = -1;
    CHECK(m5_greedy(f, 0, 1, &id_mv, err));
    double c = cosine(lg_mm.data(), lg_mv, g.vocab);
    printf("WMMA prefill(12) vs decode(1x12): cos=%.6f top1=%d vs %d\n", c, id_mm, id_mv);
    CHECK(c > 0.999 && id_mm == id_mv);
    printf("PASS WMMA prefill(12) parity\n");
  }

  // 9. 0-ULP split-prompt MTP seeding & full speculative verify + rollback + re-seed loop == plain decode!
  {
    CHECK(m5_seq_reset_to(s2, err));
    CHECK(m5_seq_reset_to(s3, err));
    // Split prompt across [0..4) + [4..6) on s2, single-shot [0..6) on s3
    uint32_t l4 = 4, l2 = 2, l6 = 6;
    CHECK(m5_step(f, &s2, &l4, 1, g.prompt_ids.data(), nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, 0, 4, err));
    CHECK(m5_step(f, &s2, &l2, 1, g.prompt_ids.data() + 4, nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, 4, 6, err));
    int32_t d_split[M5_MTP_BLOCK] = {-1, -1, -1};
    float c_split[M5_MTP_BLOCK] = {0};
    int k_split = 0;
    CHECK(m5_mtp_draft_all(f, &s2, &top1, 1, g.n_mtp, 0.0f, 0.0f, d_split, c_split, M5_MTP_BLOCK, &k_split, err));
    CHECK(k_split == (int) g.n_mtp);
    for (int i = 0; i < (int) g.n_mtp; i++)
      CHECK(d_split[i] == drafts[i] && memcmp(&c_split[i], &confs[i], 4) == 0);
    printf("PASS 0-ULP split-prompt MTP seeding\n");

    // Plain decode 8 tokens on s3 vs speculative verify+rollback+reseed on s2!
    CHECK(m5_step(f, &s3, &l6, 1, g.prompt_ids.data(), nullptr, err));
    std::vector<int32_t> plain_out;
    int32_t p_tok = top1;
    plain_out.push_back(p_tok);
    for (int t = 0; t < 7; t++) {
      uint32_t one = 1;
      CHECK(m5_step(f, &s3, &one, 1, &p_tok, nullptr, err));
      CHECK(m5_greedy(f, 0, 1, &p_tok, err));
      plain_out.push_back(p_tok);
    }

    std::vector<int32_t> spec_out;
    int32_t s_tok = top1;
    spec_out.push_back(s_tok);
    int total_acc = 0, total_dr = 0;
    while (spec_out.size() < plain_out.size()) {
      int32_t dr[M5_MTP_BLOCK] = {0};
      float cf[M5_MTP_BLOCK] = {0};
      int kd = 0;
      CHECK(m5_mtp_draft_all(f, &s2, &s_tok, 1, M5_MTP_BLOCK, 0.0f, 0.0f, dr, cf, M5_MTP_BLOCK, &kd, err));
      int32_t vtok[1 + M5_MTP_BLOCK];
      vtok[0] = s_tok;
      for (int i = 0; i < kd; i++) vtok[1 + i] = dr[i];
      uint32_t vlen = (uint32_t) (1 + kd);
      int32_t pos0 = m5_seq_position(s2);
      CHECK(m5_step_mode(f, &s2, &vlen, 1, vtok, nullptr, 0, nullptr, false, err));
      int32_t pk[1 + M5_MTP_BLOCK];
      CHECK(m5_greedy(f, 0, vlen, pk, err));
      int acc = 0;
      while (acc < kd && pk[acc] == dr[acc]) acc++;
      total_dr += kd, total_acc += acc;
      int keep = acc + 1;
      CHECK(m5_seq_rollback(s2, (uint32_t) (kd + 1 - keep)));
      CHECK(m5_mtp_seed_seq(f, s2, pos0, pos0 + keep, err));
      for (int i = 0; i < acc && spec_out.size() < plain_out.size(); i++) spec_out.push_back(dr[i]);
      s_tok = pk[acc];
      if (spec_out.size() < plain_out.size()) spec_out.push_back(s_tok);
    }
    for (size_t i = 0; i < plain_out.size(); i++) CHECK(spec_out[i] == plain_out[i]);
    printf("PASS 0-ULP speculative MTP verify == plain decode (%zu tokens, accepted %d/%d drafts)\n",
           spec_out.size(), total_acc, total_dr);
  }

  // 9a. The head left to its readers: greedy, sampled and whole rows of one step, in any order, a mask's gaps and a
  // seeding between the step and the read - each what the whole rows of the same step give
  {
    const uint32_t V = g.vocab;
    uint32_t l6 = 6, l5 = 5;
    const int32_t five[5] = {top1, dec_toks[0], dec_toks[1], dec_toks[2], dec_toks[3]};
    float* dfull = nullptr;
    int32_t* did = nullptr;
    void *am = nullptr, *ss = nullptr;
    CHECK(hipMalloc(&dfull, (size_t) 5 * V * 4) == hipSuccess && hipMalloc(&did, 5 * 4) == hipSuccess &&
          hipMalloc(&am, ops_argmax_scratch(5)) == hipSuccess && hipMalloc(&ss, ops_sample_scratch(5)) == hipSuccess);
    CHECK(m5_seq_reset_to(s3, err) && m5_step(f, &s3, &l6, 1, g.prompt_ids.data(), nullptr, err));
    auto again = [&](const bool* keep) {
      CHECK(m5_seq_position(s3) == 6 || m5_seq_rollback(s3, 5));
      CHECK(m5_step_mode(f, &s3, &l5, 1, five, nullptr, 0, keep, false, err));
    };
    std::vector<float> full;
    again(nullptr);
    for (uint32_t r = 0; r < 5; r++) {
      const float* lg = m5_logits(f, r);
      CHECK(lg != nullptr);
      full.insert(full.end(), lg, lg + V);
    }
    CHECK(hipMemcpy(dfull, full.data(), full.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    const float u[5] = {0.11f, 0.93f, 0.5f, 0.99f, 0.3f}, margin = kept_margin(1.0f, 0.005f);
    auto picks = [&](const float* y, uint32_t n, bool sampled, const float* us) {
      std::vector<int32_t> id(n);
      CHECK((sampled ? ops_sample_batch(y, V, n, V, 1.0f, 1.0f, 0, 0.005f, us, did, ss, m5_stream(f))
                     : ops_argmax(y, V, n, V, did, am, m5_stream(f))) && hipStreamSynchronize((hipStream_t) m5_stream(f)) == hipSuccess);
      CHECK(hipMemcpy(id.data(), did, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
      return id;
    };
    auto dropped = [&](const float* row) {
      std::vector<float> h(V);
      CHECK(hipMemcpy(h.data(), row, (size_t) V * 4, hipMemcpyDeviceToHost) == hipSuccess);
      return (size_t) std::count(h.begin(), h.end(), -INFINITY);
    };
    const std::vector<int32_t> top = picks(dfull, 5, false, nullptr), drawn = picks(dfull, 5, true, u);
    auto greedy = [&](uint32_t r, uint32_t n) {
      int32_t id[5];
      CHECK(m5_greedy(f, r, n, id, err));
      for (uint32_t i = 0; i < n; i++) CHECK(id[i] == top[r + i]);
    };
    auto draw = [&](uint32_t r, uint32_t n) {
      const KeptView k = m5_kept(f);
      CHECK(kept_need(&k, r, n, margin));
      const std::vector<int32_t> id = picks(kept_row(&k, r), n, true, u + r);
      for (uint32_t i = 0; i < n; i++) CHECK(id[i] == drawn[r + i]);
    };
    auto whole = [&](uint32_t r) { check_bit_exact(m5_logits(f, r), &full[(size_t) r * V], V, "a row read whole"); };
    again(nullptr);
    greedy(0, 2);
    const KeptView k = m5_kept(f);
    const size_t gone = dropped(kept_row(&k, 0));
    const bool screens = screened && !ledger_is_discrete(ledger);  // a discrete GPU keeps the whole head
    CHECK(screens ? gone > V / 2 : gone == 0);
    draw(2, 2), whole(4);              // one step's rows, a reader each
    draw(0, 1), greedy(2, 2), whole(1), whole(3), whole(0), whole(2);
    again(nullptr);
    draw(0, 5), greedy(0, 5), draw(0, 5);
    again(nullptr);
    whole(3), greedy(0, 5), draw(0, 5);
    CHECK(m5_seq_reset_to(s3, err) && m5_step(f, &s3, &l6, 1, g.prompt_ids.data(), nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s3, 0, 6, err));
    const bool gaps[5] = {true, false, true, true, false};
    again(gaps);
    greedy(2, 1);
    CHECK(m5_mtp_seed_seq(f, s3, 6, 11, err));  // the scratch the kept rows were gathered in, written over
    draw(3, 1), whole(0), whole(3), whole(2);
    CHECK(!m5_logits(f, 1) && !m5_logits(f, 4));
    CHECK(hipFree(dfull) == hipSuccess && hipFree(did) == hipSuccess && hipFree(am) == hipSuccess && hipFree(ss) == hipSuccess);
    printf("PASS 0-ULP rows by need (greedy, sampled, whole; %zu of %u scores never made)\n", gone, V);
  }

  // 9b. 0.34.2 Q1/Q2/Q7: MTP rollback-after-seed 0-ULP parity, spec=0->spec=1 fail-closed guard, & adversarial state/mark headers!
  if (m5_forward_has_mtp(f)) {
    // Q1: seed [0..6), step+seed [6..9), rollback 2 to pos=7 -> MUST stay draft_ready and match fresh [0..7) 0-ULP!
    CHECK(m5_seq_reset_to(s2, err));
    CHECK(m5_seq_reset_to(s3, err));
    uint32_t l6 = g.n_prompt, l3 = 3, l1 = 1;
    CHECK(m5_step(f, &s2, &l6, 1, g.prompt_ids.data(), nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, 0, (int32_t) l6, err));
    CHECK(m5_step(f, &s2, &l3, 1, dec_toks.data(), nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, (int32_t) l6, (int32_t) (l6 + l3), err));
    CHECK(m5_seq_rollback(s2, 2));
    CHECK(m5_seq_position(s2) == (int32_t) (l6 + 1));
    CHECK(m5_seq_draft_ready(s2));

    CHECK(m5_step(f, &s3, &l6, 1, g.prompt_ids.data(), nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s3, 0, (int32_t) l6, err));
    CHECK(m5_step(f, &s3, &l1, 1, &dec_toks[0], nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s3, (int32_t) l6, (int32_t) (l6 + 1), err));

    int32_t d_rb[M5_MTP_BLOCK] = {0}, d_ref[M5_MTP_BLOCK] = {0};
    float c_rb[M5_MTP_BLOCK] = {0}, c_ref[M5_MTP_BLOCK] = {0};
    int k_rb = 0, k_ref = 0;
    CHECK(m5_mtp_draft_all(f, &s2, &dec_toks[1], 1, g.n_mtp, 0.0f, 0.0f, d_rb, c_rb, M5_MTP_BLOCK, &k_rb, err));
    CHECK(m5_mtp_draft_all(f, &s3, &dec_toks[1], 1, g.n_mtp, 0.0f, 0.0f, d_ref, c_ref, M5_MTP_BLOCK, &k_ref, err));
    CHECK(k_rb == (int) g.n_mtp && k_rb == k_ref);
    for (int i = 0; i < k_ref; i++)
      CHECK(d_rb[i] == d_ref[i] && memcmp(&c_rb[i], &c_ref[i], 4) == 0);
    // And stepping+seeding after rollback must also match fresh s3 stepping+seeding!
    CHECK(m5_step(f, &s2, &l1, 1, &dec_toks[1], nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, (int32_t) (l6 + 1), (int32_t) (l6 + 2), err));
    CHECK(m5_step(f, &s3, &l1, 1, &dec_toks[1], nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s3, (int32_t) (l6 + 1), (int32_t) (l6 + 2), err));
    CHECK(m5_mtp_draft_all(f, &s2, &dec_toks[2], 1, g.n_mtp, 0.0f, 0.0f, d_rb, c_rb, M5_MTP_BLOCK, &k_rb, err));
    CHECK(m5_mtp_draft_all(f, &s3, &dec_toks[2], 1, g.n_mtp, 0.0f, 0.0f, d_ref, c_ref, M5_MTP_BLOCK, &k_ref, err));
    CHECK(k_rb == k_ref && k_rb == (int) g.n_mtp);
    for (int i = 0; i < k_ref; i++)
      CHECK(d_rb[i] == d_ref[i] && memcmp(&c_rb[i], &c_ref[i], 4) == 0);
    printf("PASS 0.34.2 Q1: 0-ULP MTP rollback-after-seed & re-seed parity\n");

    // Q2: spec=0 -> spec=1 unseeded gap keeps drafting (the gap zeroed): draft_ready now and after the next round
    CHECK(m5_seq_reset_to(s2, err));
    uint32_t l4 = 4, l2 = 2;
    CHECK(m5_step(f, &s2, &l4, 1, g.prompt_ids.data(), nullptr, err));
    /* deliberately skip seeding [0..4) (simulating spec=0 history) */
    CHECK(m5_step(f, &s2, &l2, 1, g.prompt_ids.data() + 4, nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, 4, 6, err));
    CHECK(m5_seq_draft_ready(s2));
    CHECK(m5_mtp_draft_all(f, &s2, &dec_toks[0], 1, g.n_mtp, 0.0f, 0.0f, d_rb, c_rb, M5_MTP_BLOCK, &k_rb, err));
    CHECK(k_rb == (int) g.n_mtp);
    CHECK(m5_step(f, &s2, &l1, 1, &dec_toks[0], nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, 6, 7, err));
    CHECK(m5_seq_draft_ready(s2));
    printf("PASS 0.34.2 Q2: spec=0->spec=1 unseeded gap keeps drafting (gap zeroed, draft_ready)\n");

    // Q7: save/load + mark_save/mark_load with seeded MTP + adversarial header checks
    CHECK(m5_seq_reset_to(s2, err));
    CHECK(m5_step(f, &s2, &l6, 1, g.prompt_ids.data(), nullptr, err));
    CHECK(m5_mtp_seed_seq(f, s2, 0, (int32_t) l6, err));
    MemBuf st_mtp = {{}, 0};
    const uint64_t stb = m5_seq_state_bytes(s2);
    CHECK(m5_seq_save_to(s2, mem_sink, &st_mtp, err) && st_mtp.data.size() == stb);
    const uint64_t mkb = m5_seq_mark_bytes(s2);
    std::vector<uint8_t> mk_mtp(mkb);
    CHECK(m5_seq_mark_save(s2, mk_mtp.data(), mkb, err));

    // Load valid MTP state onto s3 and verify post-load drafts match 0-ULP
    CHECK(m5_seq_load_from(s3, stb, mem_src, &st_mtp, err));
    CHECK(m5_seq_draft_ready(s3));
    CHECK(m5_mtp_draft_all(f, &s3, &top1, 1, g.n_mtp, 0.0f, 0.0f, d_rb, c_rb, M5_MTP_BLOCK, &k_rb, err));
    CHECK(k_rb == (int) g.n_mtp);
    for (int i = 0; i < (int) g.n_mtp; i++)
      CHECK(d_rb[i] == drafts[i] && memcmp(&c_rb[i], &confs[i], 4) == 0);

    // Adversarial Q7a: mark_load onto an unseeded sequence (s2 reset + stepped without seed -> s2->mtp_pos == 0 < h.mtp_pos == 5)
    CHECK(m5_seq_reset_to(s2, err));
    CHECK(m5_step(f, &s2, &l6, 1, g.prompt_ids.data(), nullptr, err));
    CHECK(!m5_seq_mark_load(s2, mk_mtp.data(), mkb, err));

    // Adversarial Q7b: forged header with mtp_pos == pos (pos=6, mtp_pos=6) must be refused by mark_load
    std::vector<uint8_t> bad_mk = mk_mtp;
    /* M5StateHeader layout: u32 magic, u32 ver, u64 id, i32 pos (@16), i32 mtp_pos (@20), i32 mtp_pend_pos (@24), u32 mtp_ready (@28) */
    int32_t bad_mtp_pos = (int32_t) l6;
    memcpy(bad_mk.data() + 20, &bad_mtp_pos, 4);
    CHECK(!m5_seq_mark_load(s3, bad_mk.data(), mkb, err));
    printf("PASS 0.34.2 Q7: state/mark MTP load parity & adversarial header checks\n");

    // 0.37.1: mark_save_back(1) on single-read prompt == 2-step (n-1)+1 split mark_save (0-ULP bytes + post-load logits/drafts)
    {
      const uint32_t l5 = l6 - 1u;
      CHECK(m5_seq_reset_to(s2, err) && m5_seq_reset_to(s3, err));
      // Reference: 2-step split read(n-1) -> seed(0, n-1) -> mark_save
      CHECK(m5_step(f, &s2, &l5, 1, g.prompt_ids.data(), nullptr, err));
      CHECK(m5_mtp_seed_seq(f, s2, 0, (int32_t) l5, err));
      const uint64_t ref_b = m5_seq_mark_bytes(s2);
      std::vector<uint8_t> ref_mk(ref_b);
      CHECK(m5_seq_mark_save(s2, ref_mk.data(), ref_b, err));
      // New single-read path: read(n) -> seed(0, n-1) -> mark_save_back(1) -> seed(n-1, n)
      CHECK(m5_step(f, &s3, &l6, 1, g.prompt_ids.data(), nullptr, err));
      CHECK(m5_mtp_seed_seq(f, s3, 0, (int32_t) l5, err));
      const uint64_t got_b = m5_seq_mark_bytes(s3);
      CHECK(got_b == ref_b);
      std::vector<uint8_t> got_mk(got_b);
      CHECK(m5_seq_mark_save_back(s3, 1u, got_mk.data(), got_b, err));
      CHECK(memcmp(got_mk.data(), ref_mk.data(), ref_b) == 0);
      CHECK(m5_mtp_seed_seq(f, s3, (int32_t) l5, (int32_t) l6, err));
      CHECK(m5_mtp_draft_all(f, &s3, &top1, 1, g.n_mtp, 0.0f, 0.0f, d_rb, c_rb, M5_MTP_BLOCK, &k_rb, err));
      CHECK(k_rb == (int) g.n_mtp);
      for (int i = 0; i < (int) g.n_mtp; i++)
        CHECK(d_rb[i] == drafts[i] && memcmp(&c_rb[i], &confs[i], 4) == 0);
      // Advance s3 by 1 decoded token, then mark_load got_mk and re-step last prompt token -> 0-ULP logits & drafts
      CHECK(m5_step(f, &s3, &l1, 1, &dec_toks[0], nullptr, err));
      CHECK(m5_seq_mark_load(s3, got_mk.data(), got_b, err));
      CHECK(m5_seq_position(s3) == (int32_t) l5 && m5_seq_draft_ready(s3));
      CHECK(m5_step(f, &s3, &l1, 1, &g.prompt_ids[l5], nullptr, err));
      CHECK(m5_mtp_seed_seq(f, s3, (int32_t) l5, (int32_t) l6, err));
      CHECK(m5_mtp_draft_all(f, &s3, &top1, 1, g.n_mtp, 0.0f, 0.0f, d_rb, c_rb, M5_MTP_BLOCK, &k_rb, err));
      CHECK(k_rb == (int) g.n_mtp);
      for (int i = 0; i < (int) g.n_mtp; i++)
        CHECK(d_rb[i] == drafts[i] && memcmp(&c_rb[i], &confs[i], 4) == 0);
      printf("PASS 0.37.1: m5 mark_save_back(1) bit-exact bytes + consecutive seed + post-load 0-ULP\n");
    }
  }

  const uint64_t* pk_res = m5_forward_picks(f);
  CHECK(pk_res != nullptr);
  const size_t n_slots = (size_t) w->geo.n_moe + (m5_forward_has_mtp(f) ? 1u : 0u);
  const size_t n_picks = n_slots * (size_t) w->geo.n_experts;
  std::vector<uint64_t> picks_vec(pk_res, pk_res + n_picks);
  uint64_t res_trunk = 0, res_mtp = 0;
  for (size_t i = 0; i < (size_t) w->geo.n_moe * w->geo.n_experts; i++) res_trunk += picks_vec[i];
  if (m5_forward_has_mtp(f))
    for (size_t i = (size_t) w->geo.n_moe * w->geo.n_experts; i < n_picks; i++) res_mtp += picks_vec[i];
  CHECK(res_trunk > 0 && (!m5_forward_has_mtp(f) || res_mtp > 0));
  printf("PASS m5_forward_picks(whole): trunk=%llu mtp=%llu\n", (unsigned long long) res_trunk,
         (unsigned long long) res_mtp);

  m5_seq_destroy(s3);
  m5_seq_destroy(s2);
  m5_seq_destroy(s);
  m5_forward_destroy(f);

  // 10. 0-ULP streamed (!whole, budget=1 GiB, picks-ranked) == all-resident across decode, MTP & WMMA prefill!
  {
    M5Options sopts = opts;
    sopts.budget = 1ull << 30;
    sopts.picks = picks_vec.data();
    M5Forward* fs = m5_forward_create_with(w, &sopts, err);
    if (!fs) { fprintf(stderr, "m5_forward_create_with(streamed) failed: %s\n", err); return 1; }
    printf("Loaded m5 streamed: %.2f GiB total (whole=%d, resident=%.1f%%)\n",
           (double) m5_forward_bytes(fs) / (1024.0 * 1024.0 * 1024.0), (int) m5_forward_whole(fs),
           100.0f * m5_forward_resident_frac(fs));
    CHECK(!m5_forward_whole(fs));
    M5Seq* ss = m5_seq_create(fs, err);
    CHECK(ss != nullptr);
    uint32_t l6 = g.n_prompt, one = 1, n12 = 12;
    CHECK(m5_step(fs, &ss, &l6, 1, g.prompt_ids.data(), nullptr, err));
    check_bit_exact(m5_logits(fs, l6 - 1), plg_copy.data(), g.vocab, "streamed decode(6) == resident");
    CHECK(m5_mtp_seed_seq(fs, ss, 0, (int32_t) l6, err));
    int32_t sd[M5_MTP_BLOCK] = {-1, -1, -1};
    float sc[M5_MTP_BLOCK] = {0};
    int sk = 0;
    CHECK(m5_mtp_draft_all(fs, &ss, &top1, 1, g.n_mtp, 0.0f, 0.0f, sd, sc, M5_MTP_BLOCK, &sk, err));
    CHECK(sk == (int) g.n_mtp);
    for (int i = 0; i < (int) g.n_mtp; i++)
      CHECK(sd[i] == drafts[i] && memcmp(&sc[i], &confs[i], 4) == 0);
    CHECK(m5_step(fs, &ss, &one, 1, &dec_toks[0], nullptr, err));
    check_bit_exact(m5_logits(fs, 0), step0_logits.data(), g.vocab, "streamed decode(1) == resident");
    CHECK(m5_seq_reset_to(ss, err));
    CHECK(m5_step(fs, &ss, &n12, 1, long_p.data(), nullptr, err));
    check_bit_exact(m5_logits(fs, 11), lg_mm_saved.data(), g.vocab, "streamed WMMA prefill(12) == resident");
    const uint64_t* pk_st = m5_forward_picks(fs);
    CHECK(pk_st != nullptr);
    uint64_t st_trunk = 0, st_mtp = 0;
    for (size_t i = 0; i < (size_t) w->geo.n_moe * w->geo.n_experts; i++) st_trunk += pk_st[i];
    if (m5_forward_has_mtp(fs))
      for (size_t i = (size_t) w->geo.n_moe * w->geo.n_experts; i < n_picks; i++) st_mtp += pk_st[i];
    const uint64_t expect_trunk = (uint64_t) (l6 + one + n12) * (uint64_t) w->geo.n_moe * (uint64_t) w->geo.n_used;
    CHECK(st_trunk == expect_trunk && (!m5_forward_has_mtp(fs) || st_mtp > 0));
    printf("PASS 0-ULP streamed (!whole, picks-ranked) == resident (trunk_picks=%llu mtp_picks=%llu)\n",
           (unsigned long long) st_trunk, (unsigned long long) st_mtp);
    m5_seq_destroy(ss);
    m5_forward_destroy(fs);
  }

  ledger_destroy(ledger);
  m5_weights_destroy(w);
  if (ov) gguf_destroy(ov);
  gguf_destroy(gg);
  printf("ALL LIVE M5 PARITY, MTP, STREAMING & 0-ULP TESTS PASSED!\n");
  return 0;
}
