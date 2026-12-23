// calibrate_dense: on-device activation calibration (--calib / llama.cpp-compatible GGUF v3 imatrix) and optional
// held-out KL-divergence verification across any Osmos model family.
//
// Usage:
//   bin/bench/calibrate_dense --model <gguf> --out <imatrix.gguf>
//     [--text <corpus.txt> | --tokens-file <ids.txt>]
//     [--engram <path>] [--overlay <path>] [--lsa <path>] [--picks <path>]
//     [--budget <GiB>] [--chunk-len <512>] [--chunks <32>] [--head-tokens <64>]
//     [--no-int8] [--verify-text <path> | --verify-tokens <ids.txt>]
//     [--verify-len <256>] [--verify-step <64>] [--compare-overlay <gguf>]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "bench_common.h"

extern "C" {
#include "osmos/model/dense_quant.h"
#include "osmos/model/gguf.h"
#include "osmos/run/engine.h"
#include "osmos/run/fit.h"
#include "osmos/text/tokenizer.h"
}

static double now_s() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static bool read_file_all(const char* path, std::string& out) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  if (std::fseek(f, 0, SEEK_END) != 0) return std::fclose(f), false;
  const long sz = std::ftell(f);
  if (sz < 0) return std::fclose(f), false;
  std::rewind(f);
  out.resize((size_t) sz);
  const size_t got = sz > 0 ? std::fread(out.data(), 1, (size_t) sz, f) : 0;
  std::fclose(f);
  return got == (size_t) sz;
}

static int32_t read_bos_id(const char* model_path, uint32_t vocab) {
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_header(model_path, err);
  if (!g) return -1;
  const GgufKv* kv = gguf_kv(g, "tokenizer.ggml.bos_token_id");
  int32_t bos = -1;
  if (kv && (kv->type == GGUF_UINT32 || kv->type == GGUF_INT32)) {
    const uint64_t v = kv->type == GGUF_UINT32 ? kv->v.u : (kv->v.i >= 0 ? (uint64_t) kv->v.i : UINT64_MAX);
    if (v < vocab) bos = (int32_t) v;
  }
  gguf_destroy(g);
  return bos;
}

static bool parse_u32_opt(const char* flag, const char* s, uint32_t min_v, uint32_t max_v, uint32_t* out) {
  if (!s || !s[0] || s[0] == '-') {
    std::fprintf(stderr, "calibrate_dense: invalid %s '%s'\n", flag, s ? s : "");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (errno != 0 || !end || *end != '\0' || v < min_v || v > max_v) {
    std::fprintf(stderr, "calibrate_dense: %s must be in [%u, %u] (got '%s')\n", flag, min_v, max_v, s);
    return false;
  }
  *out = (uint32_t) v;
  return true;
}

static bool parse_budget_opt(const char* s, double* out) {
  if (!s || !s[0]) {
    std::fprintf(stderr, "calibrate_dense: invalid --budget ''\n");
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno != 0 || !end || *end != '\0' || !std::isfinite(v) || v < 0.0 || v > 16384.0) {
    std::fprintf(stderr, "calibrate_dense: --budget must be a finite GiB value in [0, 16384] (got '%s')\n", s);
    return false;
  }
  *out = v;
  return true;
}

static bool tokenize_file(const char* model_path, const char* text_path, uint32_t vocab, std::vector<int32_t>& out,
                          char err[OSMOS_ERR]) {
  std::string text;
  if (!read_file_all(text_path, text) || text.empty())
    return std::snprintf(err, OSMOS_ERR, "cannot read text file: %s", text_path), false;
  Gguf* g = gguf_header(model_path, err);
  if (!g) return false;
  Tokenizer* tok = tokenizer_create(g, err);
  gguf_destroy(g);
  if (!tok) return false;
  const int64_t need = tokenizer_encode(tok, text.data(), text.size(), false, nullptr, 0);
  if (need <= 0) {
    tokenizer_destroy(tok);
    return std::snprintf(err, OSMOS_ERR, "tokenizer produced 0 tokens for %s", text_path), false;
  }
  out.resize((size_t) need);
  const int64_t got = tokenizer_encode(tok, text.data(), text.size(), false, out.data(), out.size());
  tokenizer_destroy(tok);
  if (got != need)
    return std::snprintf(err, OSMOS_ERR, "tokenizer count mismatch (%lld vs %lld)", (long long) got, (long long) need),
           false;
  for (int32_t id : out)
    if (id < 0 || (uint32_t) id >= vocab)
      return std::snprintf(err, OSMOS_ERR, "token id %d out of vocab [0, %u)", id, vocab), false;
  return true;
}

static bool load_tokens(const char* model_path, const char* text_path, const char* tok_path, uint32_t vocab,
                        std::vector<int32_t>& out, char err[OSMOS_ERR]) {
  if (tok_path) {
    if (!bench_read_list(tok_path, out) || out.empty())
      return std::snprintf(err, OSMOS_ERR, "cannot read tokens from %s", tok_path), false;
    for (int32_t id : out)
      if (id < 0 || (uint32_t) id >= vocab)
        return std::snprintf(err, OSMOS_ERR, "token id %d out of vocab [0, %u)", id, vocab), false;
    return true;
  }
  if (text_path) return tokenize_file(model_path, text_path, vocab, out, err);
  return std::snprintf(err, OSMOS_ERR, "no input tokens or text given"), false;
}

struct VerifyResult {
  const char* label = "";
  double load_s = 0.0;
  uint64_t budget_bytes = 0;
  uint64_t held_bytes = 0;
  double nll = 0.0;
  double kl_mean = 0.0;
  double kl_med = 0.0;
  double kl_p99 = 0.0;
  double top1_pct = 100.0;
  std::string dq_note;
};

static bool run_eval(const OsmosFiles* files, const OsmosOptions* base_opt, bool streams,
                     const std::vector<int32_t>& toks, uint32_t vlen, uint32_t vstep, const char* label,
                     OsmosDenseQuant dq_mode, const char* calib_path, std::vector<float>* ref_lp_out,
                     const std::vector<float>* ref_lp_in, VerifyResult* res, char err[OSMOS_ERR]) {
  const double t0 = now_s();
  OsmosModel* m = osmos_open(files, err);
  if (!m) return false;
  const OsmosFacts facts = osmos_facts(m);
  OsmosOptions o = *base_opt;
  o.max_ctx = vlen + 64u;
  o.max_tokens = vstep;
  o.dense_quant = dq_mode;
  o.calib = calib_path;
  if (!streams) o.budget = 0;
  Osmos* e = osmos_create(m, &o, err);
  if (!e) return osmos_close(m), false;
  const double load_s = now_s() - t0;
  OsmosStats st = {};
  osmos_stats(e, &st);

  OsmosSeq* s = oseq_create(e, err);
  if (!s) return osmos_destroy(e), osmos_close(m), false;

  const uint32_t V = facts.vocab;
  const uint32_t rt = osmos_round_tokens(e);
  const uint32_t step = (rt > 0 && rt < vstep) ? rt : vstep;
  const uint32_t n_scored = vlen - 1u;
  if (ref_lp_out) ref_lp_out->assign((size_t) n_scored * (size_t) V, 0.0f);
  std::vector<float> h_logits(V);
  std::vector<double> cand_lp(V);
  std::vector<double> kls;
  kls.reserve(n_scored);

  double nll_sum = 0.0, kl_sum = 0.0;
  uint32_t agree = 0, scored = 0;
  bool ok = true;

  for (uint32_t at = 0; ok && at + 1u < vlen; at += step) {
    const uint32_t n = vlen - at < step ? vlen - at : step;
    std::vector<OsmosSeq*> seqs(n, s);
    if (!osmos_batch(e, seqs.data(), toks.data() + at, n, err)) {
      ok = false;
      break;
    }
    for (uint32_t r = 0; r < n && at + r + 1u < vlen; r++) {
      const float* lg = osmos_logits(e, r);
      if (!lg) {
        std::snprintf(err, OSMOS_ERR, "%s: missing logits at row %u", label, r);
        ok = false;
        break;
      }
      if (hipMemcpy(h_logits.data(), lg, (size_t) V * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        std::snprintf(err, OSMOS_ERR, "%s: D2H logits copy failed at row %u", label, r);
        ok = false;
        break;
      }
      const int32_t top = bench_log_softmax(h_logits.data(), V, cand_lp.data());
      if (top < 0) {
        std::snprintf(err, OSMOS_ERR, "%s: non-finite logits at token %u", label, at + r);
        ok = false;
        break;
      }
      nll_sum += -cand_lp[(uint32_t) toks[at + r + 1u]];
      if (ref_lp_out) {
        float* dst = ref_lp_out->data() + (size_t) scored * (size_t) V;
        for (uint32_t v = 0; v < V; v++) dst[v] = (float) cand_lp[v];
      }
      if (ref_lp_in) {
        const float* ref = ref_lp_in->data() + (size_t) scored * (size_t) V;
        int32_t rtop = 0;
        const double kl = bench_kl_row(ref, cand_lp.data(), V, &rtop);
        kl_sum += kl;
        kls.push_back(kl);
        if (top == rtop) agree++;
      }
      scored++;
    }
  }

  oseq_destroy(s);
  osmos_destroy(e);
  osmos_close(m);
  if (!ok) return false;

  res->label = label;
  res->load_s = load_s;
  res->budget_bytes = st.budget;
  res->held_bytes = st.held;
  res->nll = nll_sum / (double) scored;
  res->dq_note = st.dense_quant;
  if (ref_lp_in && !kls.empty()) {
    std::sort(kls.begin(), kls.end());
    res->kl_mean = kl_sum / (double) kls.size();
    res->kl_med = bench_quantile(kls, 0.5);
    res->kl_p99 = bench_quantile(kls, 0.99);
    res->top1_pct = 100.0 * (double) agree / (double) kls.size();
  }
  return true;
}

static void usage(const char* prog) {
  std::fprintf(stderr,
               "usage: %s --model <gguf> (--out <imatrix.gguf> (--text <corpus.txt> | --tokens-file <ids.txt>)\n"
               "          | --eval-calib <imatrix.gguf> (--verify-text <path> | --verify-tokens <ids.txt>))\n"
               "          [--engram <path>] [--overlay <path>] [--lsa <path>] [--picks <path>]\n"
               "          [--budget <GiB>] [--devices <spec>] [--chunk-len <512>] [--chunks <32>] [--head-tokens <64>]\n"
               "          [--no-int8] [--verify-text <path> | --verify-tokens <ids.txt>]\n"
               "          [--verify-len <256>] [--verify-step <64>] [--compare-overlay <gguf>]\n",
               prog);
}

int main(int argc, char** argv) {
  const char* model_path = nullptr;
  const char* out_path = nullptr;
  const char* text_path = nullptr;
  const char* tok_path = nullptr;
  const char* engram_path = nullptr;
  const char* overlay_path = nullptr;
  const char* lsa_path = nullptr;
  const char* picks_path = nullptr;
  const char* devices_spec = nullptr;
  const char* verify_text = nullptr;
  const char* verify_toks = nullptr;
  const char* compare_overlay = nullptr;
  const char* eval_calib = nullptr;
  double budget_gib = -1.0;
  uint32_t chunk_len = 512u;
  uint32_t n_chunks = 32u;
  uint32_t head_tokens = 64u;
  uint32_t verify_len = 256u;
  uint32_t verify_step = 64u;
  bool no_int8 = false;

  for (int i = 1; i < argc; i++) {
    auto need = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "calibrate_dense: %s requires an argument\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (!std::strcmp(argv[i], "--model")) model_path = need("--model");
    else if (!std::strcmp(argv[i], "--out")) out_path = need("--out");
    else if (!std::strcmp(argv[i], "--text")) text_path = need("--text");
    else if (!std::strcmp(argv[i], "--tokens-file")) tok_path = need("--tokens-file");
    else if (!std::strcmp(argv[i], "--engram")) engram_path = need("--engram");
    else if (!std::strcmp(argv[i], "--overlay")) overlay_path = need("--overlay");
    else if (!std::strcmp(argv[i], "--lsa")) lsa_path = need("--lsa");
    else if (!std::strcmp(argv[i], "--picks")) picks_path = need("--picks");
    else if (!std::strcmp(argv[i], "--devices")) devices_spec = need("--devices");
    else if (!std::strcmp(argv[i], "--budget")) { if (!parse_budget_opt(need("--budget"), &budget_gib)) return 2; }
    else if (!std::strcmp(argv[i], "--chunk-len")) { if (!parse_u32_opt("--chunk-len", need("--chunk-len"), 1u, 1u << 20, &chunk_len)) return 2; }
    else if (!std::strcmp(argv[i], "--chunks")) { if (!parse_u32_opt("--chunks", need("--chunks"), 1u, 1u << 20, &n_chunks)) return 2; }
    else if (!std::strcmp(argv[i], "--head-tokens")) { if (!parse_u32_opt("--head-tokens", need("--head-tokens"), 0u, 1u << 20, &head_tokens)) return 2; }
    else if (!std::strcmp(argv[i], "--verify-text")) verify_text = need("--verify-text");
    else if (!std::strcmp(argv[i], "--verify-tokens")) verify_toks = need("--verify-tokens");
    else if (!std::strcmp(argv[i], "--verify-len")) { if (!parse_u32_opt("--verify-len", need("--verify-len"), 2u, 1u << 20, &verify_len)) return 2; }
    else if (!std::strcmp(argv[i], "--verify-step")) { if (!parse_u32_opt("--verify-step", need("--verify-step"), 1u, 64u, &verify_step)) return 2; }
    else if (!std::strcmp(argv[i], "--compare-overlay")) compare_overlay = need("--compare-overlay");
    else if (!std::strcmp(argv[i], "--eval-calib")) eval_calib = need("--eval-calib");
    else if (!std::strcmp(argv[i], "--no-int8")) no_int8 = true;
    else if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help")) {
      usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "calibrate_dense: unknown option: %s\n", argv[i]);
      usage(argv[0]);
      return 2;
    }
  }

  if (!model_path || (eval_calib && !verify_text && !verify_toks) ||
      (!eval_calib && (!out_path || (!text_path && !tok_path)))) {
    usage(argv[0]);
    return 2;
  }

  char err[OSMOS_ERR] = "";
  const OsmosFiles files = {model_path, engram_path, overlay_path, lsa_path};
  OsmosModel* m = osmos_open(&files, err);
  if (!m) {
    std::fprintf(stderr, "calibrate_dense: open failed: %s\n", err);
    return 1;
  }
  const OsmosFacts facts = osmos_facts(m);
  const int32_t bos_id = read_bos_id(model_path, facts.vocab);
  OsmosOptions o = {};
  o.max_ctx = chunk_len + head_tokens + 64u;
  o.max_tokens = chunk_len > head_tokens ? chunk_len : head_tokens;
  if (o.max_tokens < 64u) o.max_tokens = 64u;
  if (facts.streams) {
    o.budget = budget_gib >= 0.0 ? (uint64_t) (budget_gib * (double) (1ull << 30)) : FIT_BUDGET_NOW;
    o.picks = picks_path;
  }
  o.no_int8 = no_int8;
  o.devices = devices_spec;

  if (eval_calib) {
    out_path = eval_calib;
    osmos_close(m);
  } else {
  std::vector<int32_t> cal_toks;
  if (!load_tokens(model_path, text_path, tok_path, facts.vocab, cal_toks, err)) {
    std::fprintf(stderr, "calibrate_dense: %s\n", err);
    osmos_close(m);
    return 1;
  }

  const uint32_t max_chunks = (uint32_t) (cal_toks.size() / (size_t) chunk_len);
  if (max_chunks == 0) {
    if (cal_toks.size() < 16) {
      std::fprintf(stderr, "calibrate_dense: need at least 16 tokens (got %zu)\n", cal_toks.size());
      osmos_close(m);
      return 1;
    }
    chunk_len = (uint32_t) cal_toks.size();
    n_chunks = 1u;
  } else if (n_chunks > max_chunks) {
    std::fprintf(stderr, "calibrate_dense: corpus has %zu tokens -> clamping chunks from %u to %u (len %u)\n",
                 cal_toks.size(), n_chunks, max_chunks, chunk_len);
    n_chunks = max_chunks;
  }

  std::printf("calibrate_dense: family=%s vocab=%u corpus=%zu tok (%u chunks x %u + %u head tok)\n", facts.family,
              facts.vocab, cal_toks.size(), n_chunks, chunk_len, head_tokens);
  const double t_load0 = now_s();
  Osmos* e = osmos_create(m, &o, err);
  if (!e) {
    std::fprintf(stderr, "calibrate_dense: engine create failed: %s\n", err);
    osmos_close(m);
    return 1;
  }
  const double t_load = now_s() - t_load0;
  OsmosSeq* s = oseq_create(e, err);
  if (!s) {
    std::fprintf(stderr, "calibrate_dense: seq create failed: %s\n", err);
    osmos_destroy(e);
    osmos_close(m);
    return 1;
  }

  if (!osmos_calib_begin(e, err)) {
    std::fprintf(stderr, "calibrate_dense: calib_begin failed: %s\n", err);
    oseq_destroy(s);
    osmos_destroy(e);
    osmos_close(m);
    return 1;
  }

  const double t_cal0 = now_s();
  std::vector<OsmosSeq*> seqs(chunk_len, s);
  std::vector<int32_t> chunk_buf(chunk_len);
  for (uint32_t c = 0; c < n_chunks; c++) {
    const int32_t* src = cal_toks.data() + (size_t) c * (size_t) chunk_len;
    if (bos_id >= 0 && src[0] != bos_id) {
      chunk_buf[0] = bos_id;
      if (chunk_len > 1u) std::memcpy(chunk_buf.data() + 1, src, (size_t) (chunk_len - 1u) * sizeof(int32_t));
      src = chunk_buf.data();
    }
    if (!oseq_reset(s, err) || !oseq_prompt(s, chunk_len) ||
        !osmos_read(e, seqs.data(), src, chunk_len, err)) {
      std::fprintf(stderr, "calibrate_dense: chunk %u failed: %s\n", c, err);
      osmos_calib_end(e);
      oseq_destroy(s);
      osmos_destroy(e);
      osmos_close(m);
      return 1;
    }
  }

  /* Extra unprompted pass so lm_head (output.weight) also collects rich activation statistics. */
  const uint32_t ht = head_tokens < (uint32_t) cal_toks.size() ? head_tokens : (uint32_t) cal_toks.size();
  const uint32_t rt_cal = osmos_round_tokens(e);
  const uint32_t hstep = (rt_cal > 0 && rt_cal < 16u) ? rt_cal : 16u;
  if (ht > 0) {
    if (!oseq_reset(s, err)) {
      std::fprintf(stderr, "calibrate_dense: reset before head pass failed: %s\n", err);
      osmos_calib_end(e);
      oseq_destroy(s);
      osmos_destroy(e);
      osmos_close(m);
      return 1;
    }
    std::vector<int32_t> head_toks;
    head_toks.reserve(ht);
    if (bos_id >= 0 && !cal_toks.empty() && cal_toks[0] != bos_id) head_toks.push_back(bos_id);
    for (size_t k = 0; k < cal_toks.size() && head_toks.size() < ht; k++) head_toks.push_back(cal_toks[k]);
    std::vector<OsmosSeq*> hseqs(hstep, s);
    for (uint32_t off = 0; off < ht; off += hstep) {
      const uint32_t k = ht - off < hstep ? ht - off : hstep;
      if (!osmos_batch(e, hseqs.data(), head_toks.data() + off, k, err)) {
        std::fprintf(stderr, "calibrate_dense: head pass at %u failed: %s\n", off, err);
        osmos_calib_end(e);
        oseq_destroy(s);
        osmos_destroy(e);
        osmos_close(m);
        return 1;
      }
    }
  }

  size_t n_written = 0;
  if (!osmos_calib_save(e, out_path, n_chunks, &n_written, err)) {
    std::fprintf(stderr, "calibrate_dense: calib_save failed: %s\n", err);
    osmos_calib_end(e);
    oseq_destroy(s);
    osmos_destroy(e);
    osmos_close(m);
    return 1;
  }
  const double t_cal = now_s() - t_cal0;
  osmos_calib_end(e);
  oseq_destroy(s);
  osmos_destroy(e);
  osmos_close(m);

  std::printf("calibrate_dense: wrote %zu tensors -> %s (load %.2fs, calib %.2fs, %.0f tok/s)\n", n_written, out_path,
              t_load, t_cal, (double) ((uint64_t) n_chunks * chunk_len + ht) / (t_cal > 1e-6 ? t_cal : 1e-6));

  /* Validate written imatrix header/payload with the engine's own loader before optional verify. */
  OsmosCalib* chk = osmos_calib_open(out_path, facts.family, err);
  if (!chk) {
    std::fprintf(stderr, "calibrate_dense: self-check failed: %s\n", err);
    return 1;
  }
  std::printf("calibrate_dense: verified imatrix (%zu entries, samples=%u, id=%016llx)\n", chk->n_entries, chk->samples,
              (unsigned long long) chk->identity);
  osmos_calib_destroy(chk);
  }

  if (!verify_text && !verify_toks) return 0;

  std::vector<int32_t> vtoks;
  if (!load_tokens(model_path, verify_text, verify_toks, facts.vocab, vtoks, err)) {
    std::fprintf(stderr, "calibrate_dense: verify input failed: %s\n", err);
    return 1;
  }
  if (bos_id >= 0 && !vtoks.empty() && vtoks[0] != bos_id) vtoks.insert(vtoks.begin(), bos_id);
  if (verify_len > (uint32_t) vtoks.size()) verify_len = (uint32_t) vtoks.size();
  if (verify_len < 2u) {
    std::fprintf(stderr, "calibrate_dense: verify input too short (%u tokens)\n", verify_len);
    return 1;
  }
  if (verify_step == 0 || verify_step > verify_len) verify_step = verify_len;
  /* Cap verify_step to OSMOS_LOGIT_ROWS so all batch rows fit in the engine's kept logit slots. */
  if (verify_step > 64u) verify_step = 64u;

  std::printf("\n--- Held-out verification (%u tokens, step %u) ---\n", verify_len, verify_step);
  std::vector<float> ref_lp;
  std::vector<VerifyResult> results;
  VerifyResult r_base, r_q8, r_q5_raw, r_q5_cal, r_ov;

  if (!run_eval(&files, &o, facts.streams, vtoks, verify_len, verify_step, "base", OSMOS_DQ_NONE, nullptr, &ref_lp,
                nullptr, &r_base, err)) {
    std::fprintf(stderr, "calibrate_dense: base eval failed: %s\n", err);
    return 1;
  }
  results.push_back(r_base);

  if (!run_eval(&files, &o, facts.streams, vtoks, verify_len, verify_step, "q8-dense", OSMOS_DQ_Q8, nullptr, nullptr,
                &ref_lp, &r_q8, err)) {
    std::fprintf(stderr, "calibrate_dense: q8-dense eval failed: %s\n", err);
    return 1;
  }
  results.push_back(r_q8);

  if (!run_eval(&files, &o, facts.streams, vtoks, verify_len, verify_step, "q5k-dense", OSMOS_DQ_Q5K, nullptr, nullptr,
                &ref_lp, &r_q5_raw, err)) {
    std::fprintf(stderr, "calibrate_dense: q5k-dense eval failed: %s\n", err);
    return 1;
  }
  results.push_back(r_q5_raw);

  if (!run_eval(&files, &o, facts.streams, vtoks, verify_len, verify_step, "q5k-dense+calib", OSMOS_DQ_Q5K, out_path,
                nullptr, &ref_lp, &r_q5_cal, err)) {
    std::fprintf(stderr, "calibrate_dense: q5k-dense+calib eval failed: %s\n", err);
    return 1;
  }
  results.push_back(r_q5_cal);

  if (compare_overlay) {
    OsmosFiles ov_files = files;
    ov_files.overlay = compare_overlay;
    if (!run_eval(&ov_files, &o, facts.streams, vtoks, verify_len, verify_step, "static-overlay", OSMOS_DQ_NONE,
                  nullptr, nullptr, &ref_lp, &r_ov, err)) {
      std::fprintf(stderr, "calibrate_dense: static-overlay eval failed: %s\n", err);
      return 1;
    }
    results.push_back(r_ov);
  }

  std::printf("\n%-18s %8s %7s %8s %9s %9s %9s %8s  %s\n", "mode", "VRAM_GiB", "load_s", "NLL", "KLD_mean",
              "KLD_med", "KLD_p99", "top1%", "dense_quant");
  for (const auto& r : results) {
    const uint64_t mem_b = r.held_bytes ? r.held_bytes : r.budget_bytes;
    std::printf("%-18s %8.2f %7.2f %8.4f %9.6f %9.6f %9.6f %7.2f%%  %s\n", r.label,
                (double) mem_b / (double) (1ull << 30), r.load_s, r.nll, r.kl_mean, r.kl_med, r.kl_p99,
                r.top1_pct, r.dq_note.c_str());
  }
  return 0;
}
