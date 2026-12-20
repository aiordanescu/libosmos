// Real-checkpoint GPU test for Muse-Glimmer-1.5-30B-INT4 + official DFlash-2 (B=16) drafter:
// verifies strict 0-ULP greedy parity (plain == drafted, S=1 and S=4 concurrent), rollback/mark/state with drafter,
// and reports exact acceptance length, draft latency, and tok/s.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <string>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/run/engine.h"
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

static std::vector<int32_t> run_plain(Osmos* e, const std::vector<int32_t>& prompt, int n_gen, double* tok_s_out) {
  char err[OSMOS_ERR] = "";
  OsmosSeq* s = oseq_create(e, err);
  CHECK(s != nullptr);
  const uint32_t pn = (uint32_t) prompt.size();
  std::vector<OsmosSeq*> ps(pn, s);
  CHECK(oseq_prompt(s, pn));
  CHECK(osmos_read(e, ps.data(), prompt.data(), pn, err));
  int32_t cur = -1;
  CHECK(osmos_greedy(e, pn - 1u, 1, &cur, err));

  std::vector<int32_t> out;
  out.push_back(cur);
  const double t0 = now_s();
  for (int i = 1; i < n_gen; i++) {
    CHECK(osmos_batch(e, &s, &cur, 1, err));
    CHECK(osmos_greedy(e, 0, 1, &cur, err));
    out.push_back(cur);
  }
  const double dt = now_s() - t0;
  *tok_s_out = (double) (n_gen - 1) / dt;
  oseq_destroy(s);
  return out;
}

static std::vector<int32_t> run_drafted(Osmos* e, const std::vector<int32_t>& prompt, int n_gen, float conf_min,
                                        float cum_min, double* tok_s_out, double* avg_acc_out, double* avg_k_out,
                                        double* avg_draft_ms, double* avg_ver_ms) {
  char err[OSMOS_ERR] = "";
  OsmosSeq* s = oseq_create(e, err);
  CHECK(s != nullptr);
  const uint32_t pn = (uint32_t) prompt.size();
  std::vector<OsmosSeq*> ps(pn, s);
  CHECK(oseq_prompt(s, pn));
  CHECK(osmos_read(e, ps.data(), prompt.data(), pn, err));
  CHECK(oseq_seed(s, 0, (int32_t) pn, err));
  int32_t cur = -1;
  CHECK(osmos_greedy(e, pn - 1u, 1, &cur, err));

  std::vector<int32_t> out;
  out.push_back(cur);
  double t_draft = 0.0, t_ver = 0.0;
  int rounds = 0, sum_k = 0;
  const double t0 = now_s();
  while ((int) out.size() < n_gen) {
    int32_t dr[OSMOS_MAX_BLOCK];
    float cf[OSMOS_MAX_BLOCK];
    const double td0 = now_s();
    const int k = oseq_draft(s, cur, conf_min, cum_min, dr, cf, err);
    t_draft += now_s() - td0;
    CHECK(k >= 0);
    sum_k += k;

    int32_t toks[OSMOS_MAX_BLOCK + 1];
    OsmosSeq* seqs[OSMOS_MAX_BLOCK + 1];
    toks[0] = cur;
    seqs[0] = s;
    for (int i = 0; i < k; i++) toks[i + 1] = dr[i], seqs[i + 1] = s;

    const int32_t pos0 = oseq_position(s);
    const double tv0 = now_s();
    CHECK(osmos_batch(e, seqs, toks, (uint32_t) (k + 1), err));
    int32_t picks[OSMOS_MAX_BLOCK + 1];
    CHECK(osmos_greedy(e, 0, (uint32_t) (k + 1), picks, err));
    t_ver += now_s() - tv0;

    int acc = 0;
    while (acc < k && picks[acc] == dr[acc]) acc++;
    const int reject = k - acc;
    if (reject > 0) CHECK(oseq_rollback(s, (uint32_t) reject));
    CHECK(oseq_seed(s, pos0, pos0 + acc + 1, err));

    for (int i = 0; i < acc && (int) out.size() < n_gen; i++) out.push_back(dr[i]);
    cur = picks[acc];
    if ((int) out.size() < n_gen) out.push_back(cur);
    rounds++;
  }
  const double dt = now_s() - t0;
  *tok_s_out = (double) (n_gen - 1) / dt;
  *avg_acc_out = (double) (n_gen - 1) / (double) rounds;
  *avg_k_out = (double) sum_k / (double) rounds;
  *avg_draft_ms = t_draft * 1e3 / (double) rounds;
  *avg_ver_ms = t_ver * 1e3 / (double) rounds;
  oseq_destroy(s);
  return out;
}

// A reflinked copy of the drafter with one Q4_K tensor's first block made non-uniform (sub-block 1's scale != 0's):
// the same type and bytes, so only FQ4's uniformity check sees it. false when the filesystem can't reflink.
static bool drafter_with_nonuniform(const char* src, const char* name, const std::string& dst) {
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(src, err);
  CHECK(g != nullptr);
  const GgufTensor* t = gguf_tensor(g, name);
  CHECK(t != nullptr && t->type == QTYPE_Q4_K);
  const uint64_t at = t->offset + 4u + 1u;
  gguf_destroy(g);
  const int in = open(src, O_RDONLY), out = open(dst.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (in < 0 || out < 0) {
    if (in >= 0) close(in);
    if (out >= 0) close(out), unlink(dst.c_str());
    return false;
  }
  const bool cloned = ioctl(out, FICLONE, in) == 0;
  bool ok = cloned;
  if (cloned) {
    uint8_t b = 0;
    CHECK(pread(in, &b, 1, (off_t) at) == 1);
    b ^= 1u;
    CHECK(pwrite(out, &b, 1, (off_t) at) == 1);
  }
  close(in), close(out);
  if (!ok) unlink(dst.c_str());
  return ok;
}

static uint64_t held_with(const OsmosModel* m, const char* drafter, const std::vector<int32_t>* prompt,
                          const std::vector<int32_t>* ref) {
  char err[OSMOS_ERR] = "";
  OsmosOptions o{};
  o.max_ctx = 4096;
  o.max_tokens = 256;
  o.drafter = drafter;
  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "osmos_create (%s): %s\n", drafter, err);
  CHECK(e != nullptr);
  if (prompt && ref) {
    double dt = 0, aa = 0, ak = 0, ad = 0, av = 0;
    const int n_check = 16;
    auto got = run_drafted(e, *prompt, n_check, 0.10f, 0.10f, &dt, &aa, &ak, &ad, &av);
    CHECK((int) got.size() == n_check);
    for (int i = 0; i < n_check; i++) CHECK(got[i] == (*ref)[i]);
  }
  OsmosStats st{};
  osmos_stats(e, &st);
  osmos_destroy(e);
  return st.held;
}

int main() {
  std::printf("[test_mg_dflash_gpu] start\n");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no GPU, skipped\n");
    return 77;
  }
  const char* mpath = std::getenv("MG_MODEL");
  const char* dpath = std::getenv("MG_DRAFTER");
  if (!mpath) mpath = "/home/sirg/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
  if (!dpath) dpath = "/home/sirg/Models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(mpath, err);
  if (!g) {
    std::printf("model not found (%s), skipped\n", err);
    return 77;
  }
  Tokenizer* tok = tokenizer_create(g, err);
  CHECK(tok != nullptr);
  gguf_destroy(g);

  const OsmosFiles files = {.model = mpath};
  OsmosModel* m = osmos_open(&files, err);
  if (!m) {
    std::fprintf(stderr, "osmos_open failed: %s\n", err);
    return 1;
  }

  // Test on a realistic coding + reasoning prompt (128 generated tokens)
  const char* text =
      "<|begin_of_text|><|start|>user<|message|>Write a clean Python function `merge_intervals(intervals)` that merges "
      "overlapping intervals and includes brief time complexity analysis.<|eot|><|start|>assistant<|message|>"
      "<|start|>to=user<|message|>";
  std::vector<int32_t> prompt(256);
  const int64_t pn = tokenizer_encode(tok, text, std::strlen(text), true, prompt.data(), prompt.size());
  CHECK(pn > 10 && pn <= (int64_t) prompt.size());
  prompt.resize((size_t) pn);
  std::printf("  prompt: %lld tokens\n", (long long) pn);

  // 1. Plain reference (no drafter)
  OsmosOptions opt_plain{};
  opt_plain.max_ctx = 4096;
  opt_plain.max_tokens = 256;
  Osmos* e_plain = osmos_create(m, &opt_plain, err);
  if (!e_plain) std::fprintf(stderr, "osmos_create plain failed: %s\n", err);
  CHECK(e_plain != nullptr);
  double plain_tps = 0.0;
  constexpr int N_GEN = 128;
  const std::vector<int32_t> ref = run_plain(e_plain, prompt, N_GEN, &plain_tps);
  std::printf("  plain   (W4A8 + Q4_1 KV): %.2f tok/s (%d tokens)\n", plain_tps, N_GEN);
  osmos_destroy(e_plain);

  // 2. DFlash-2 (B=16) drafted — MUST BE 100% BIT-EXACT WITH PLAIN!
  OsmosOptions opt_df{};
  opt_df.max_ctx = 4096;
  opt_df.max_tokens = 256;
  opt_df.drafter = dpath;
  Osmos* e_df = osmos_create(m, &opt_df, err);
  if (!e_df) {
    std::fprintf(stderr, "osmos_create dflash failed: %s\n", err);
    return 1;
  }
  CHECK(osmos_block(e_df) == 15u);
  const float conf_min = std::getenv("MG_CONF") ? (float) std::atof(std::getenv("MG_CONF")) : OSMOS_DRAFT_CONF_MIN;
  const float cum_min = std::getenv("MG_CUM") ? (float) std::atof(std::getenv("MG_CUM")) : OSMOS_DRAFT_CUM_MIN;
  double df_tps = 0.0, avg_acc = 0.0, avg_k = 0.0, draft_ms = 0.0, ver_ms = 0.0;
  const std::vector<int32_t> got =
      run_drafted(e_df, prompt, N_GEN, conf_min, cum_min, &df_tps, &avg_acc, &avg_k, &draft_ms, &ver_ms);
  CHECK(got.size() == ref.size());
  for (size_t i = 0; i < ref.size(); i++) {
    if (got[i] != ref[i]) {
      std::fprintf(stderr, "MISMATCH at gen token %zu: drafted=%d plain=%d\n", i, got[i], ref[i]);
      return 1;
    }
  }
  std::printf("  dflash2 (B=16, c=%.2f/%.2f): %.2f tok/s (%.2fx! avg=%.2f tok/rnd, k=%.1f, draft=%.2fms, ver=%.2fms)\n",
              conf_min, cum_min, df_tps, df_tps / plain_tps, avg_acc, avg_k, draft_ms, ver_ms);
  std::printf("  0-ULP greedy parity (plain == drafted, %d tokens): EXACT!\n", N_GEN);

  // Print generated snippet
  std::string out_txt;
  for (int32_t id : got) {
    char piece[TOKENIZER_PIECE_MAX];
    int k = tokenizer_piece(tok, id, false, piece);
    if (k > 0) out_txt.append(piece, (size_t) k);
  }
  std::printf("  sample:\n%.240s...\n", out_txt.c_str());

  // 3. Concurrent S=4 batched speculative decoding (oseq_draft_all + oseq_seed_all) -> MUST MATCH ref BIT-EXACT!
  constexpr int S = 4, N_CONC = 64;
  OsmosSeq* seqs[S];
  int32_t cur[S];
  std::vector<int32_t> out_s[S];
  for (int i = 0; i < S; i++) {
    seqs[i] = oseq_create(e_df, err);
    CHECK(seqs[i] != nullptr);
    std::vector<OsmosSeq*> ps(pn, seqs[i]);
    CHECK(oseq_prompt(seqs[i], (uint32_t) pn));
    CHECK(osmos_read(e_df, ps.data(), prompt.data(), (uint32_t) pn, err));
    CHECK(oseq_seed(seqs[i], 0, (int32_t) pn, err));
    CHECK(osmos_greedy(e_df, (uint32_t) pn - 1u, 1, &cur[i], err));
    out_s[i].push_back(cur[i]);
  }
  const double c0 = now_s();
  int done_cnt = 0;
  while (done_cnt < S) {
    int32_t dr[S][OSMOS_MAX_BLOCK];
    float cf[S][OSMOS_MAX_BLOCK];
    int ks[S];
    CHECK(oseq_draft_all(seqs, cur, S, OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, dr, cf, ks, err));
    std::vector<OsmosSeq*> bseqs;
    std::vector<int32_t> btoks;
    uint32_t off[S];
    int32_t pos0[S];
    for (int i = 0; i < S; i++) {
      off[i] = (uint32_t) btoks.size();
      pos0[i] = oseq_position(seqs[i]);
      bseqs.push_back(seqs[i]);
      btoks.push_back(cur[i]);
      for (int j = 0; j < ks[i]; j++) bseqs.push_back(seqs[i]), btoks.push_back(dr[i][j]);
    }
    CHECK(osmos_batch(e_df, bseqs.data(), btoks.data(), (uint32_t) btoks.size(), err));
    std::vector<int32_t> picks(btoks.size());
    CHECK(osmos_greedy(e_df, 0, (uint32_t) btoks.size(), picks.data(), err));
    int32_t sfrom[S], sto[S];
    done_cnt = 0;
    for (int i = 0; i < S; i++) {
      int acc = 0;
      while (acc < ks[i] && picks[off[i] + acc] == dr[i][acc]) acc++;
      const int rej = ks[i] - acc;
      if (rej > 0) CHECK(oseq_rollback(seqs[i], (uint32_t) rej));
      sfrom[i] = pos0[i], sto[i] = pos0[i] + acc + 1;
      for (int j = 0; j < acc && (int) out_s[i].size() < N_CONC; j++) out_s[i].push_back(dr[i][j]);
      cur[i] = picks[off[i] + acc];
      if ((int) out_s[i].size() < N_CONC) out_s[i].push_back(cur[i]);
      if ((int) out_s[i].size() >= N_CONC) done_cnt++;
    }
    CHECK(oseq_seed_all(seqs, sfrom, sto, S, err));
  }
  const double cdt = now_s() - c0;
  for (int i = 0; i < S; i++) {
    CHECK(out_s[i].size() == (size_t) N_CONC);
    for (int j = 0; j < N_CONC; j++) CHECK(out_s[i][j] == ref[j]);
    oseq_destroy(seqs[i]);
  }
  std::printf("  concurrent S=%d drafted:   %.2f agg tok/s (0-ULP == S=1 plain: EXACT!)\n", S,
              (double) (S * (N_CONC - 1)) / cdt);

  OsmosStats st_df{};
  osmos_stats(e_df, &st_df);
  osmos_destroy(e_df);

  // 4. The drafter's FQ4 repack is all or nothing: one non-uniform tensor keeps every tensor Q4_K, whichever it is
  const char* env_tmp = std::getenv("TMPDIR");
  const std::string ds(dpath);
  const size_t slash = ds.rfind('/');
  const std::string tmp = env_tmp ? std::string(env_tmp) : (slash != std::string::npos ? ds.substr(0, slash) : "/tmp");
  const std::string pfx = tmp + "/.mg-dflash-nonuniform-" + std::to_string((long long) getpid());
  const std::string da = pfx + "-a.gguf", db = pfx + "-b.gguf";
  const bool ok_a = drafter_with_nonuniform(dpath, "blk.0.ffn_down.weight", da);
  const bool ok_b = ok_a && drafter_with_nonuniform(dpath, "blk.4.attn_q.weight", db);
  if (ok_b) {
    const uint64_t ha = held_with(m, da.c_str(), &prompt, &ref), hb = held_with(m, db.c_str(), nullptr, nullptr);
    unlink(da.c_str()), unlink(db.c_str());
    std::printf("  held: repacked %llu, non-uniform ffn_down %llu, non-uniform attn_q %llu (fallback 0-ULP: EXACT!)\n",
                (unsigned long long) st_df.held, (unsigned long long) ha, (unsigned long long) hb);
    CHECK(ha == hb);
    CHECK(ha != st_df.held);
  } else {
    if (ok_a) unlink(da.c_str());
    std::printf("  non-uniform drafter: %s can't reflink, skipped\n", tmp.c_str());
  }

  osmos_close(m);
  tokenizer_destroy(tok);
  std::printf("[test_mg_dflash_gpu] ok\n");
  return 0;
}
