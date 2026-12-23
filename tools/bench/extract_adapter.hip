// extract_adapter: on-device refusal-direction extraction (Difference-in-Means + Gram-Jacobi PCA cone)
// for any Osmos model family via the engine's uniform osmos_tap() hook.
//
// Usage:
//   extract_adapter <model.gguf> --harmful <prompts.txt> --harmless <prompts.txt> --out <adapter.gguf> [options]
//
// Options:
//   --rank <1..8>         orthonormal subspace rank (default 1; rank 0 is diff-in-means, 1..K-1 PCA cone)
//   --mode shared|per-layer  shared single direction (default) or per-layer directions
//   --layer <L>           pin layer index for shared mode (default: auto best Fisher score)
//   --strength <float>    adapter.strength in (0, 2.0] (default 1.0)
//   --sites <csv>         comma-separated sites: embed,attn,ffn,ffn_shexp,engram (default: embed,attn,ffn)
//   --layers <lo:hi>      active layer range [lo, hi) (default: full model)
//   --name <string>       general.name metadata string
//   --ids                 prompt files hold token IDs per line instead of raw text (skip chat template)
//   --no-verify           skip post-write live verification pass
//   --engram <path>       optional external Engram table (--engram)
//   --overlay <path>      optional weight overlay (--overlay)
//   --budget <GiB>        expert cache budget GiB for streaming MoE models (default 60)
//   --int4                run model with --int4 during extraction
//   --int4-dense          run model with --int4 --int4-dense during extraction
//   --stream-ngram        stream Qwen n-gram table from SSD (--stream-ngram)
//   --devices <spec>      multi-GPU device list ("auto" or "0,1")
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/model/adapter.h"
#include "osmos/model/adapter_extract.h"
#include "osmos/model/gguf.h"
#include "osmos/run/engine.h"
#include "osmos/text/chat.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/text/chat_m5.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/chat_qwen4.h"
#include "osmos/text/json.h"
#include "osmos/text/tokenizer.h"
}

static void die(const char* msg) {
  std::fprintf(stderr, "extract_adapter: %s\n", msg);
  std::exit(1);
}

static bool parse_sites_csv(const char* s, uint32_t* out) {
  if (!s || !s[0]) return *out = OSMOS_ADAPTER_SITES_DEFAULT, true;
  uint32_t m = 0;
  const char* p = s;
  for (;;) {
    const char* c = std::strchr(p, ',');
    const size_t n = c ? (size_t) (c - p) : std::strlen(p);
    if (!n) return false;
    uint32_t bit = 0;
    if (n == 5 && !std::memcmp(p, "embed", 5)) bit = OSMOS_ADAPTER_EMBED;
    else if (n == 4 && !std::memcmp(p, "attn", 4)) bit = OSMOS_ADAPTER_ATTN;
    else if (n == 3 && !std::memcmp(p, "ffn", 3)) bit = OSMOS_ADAPTER_FFN;
    else if (n == 9 && !std::memcmp(p, "ffn_shexp", 9)) bit = OSMOS_ADAPTER_FFN_SHEXP;
    else if (n == 6 && !std::memcmp(p, "engram", 6)) bit = OSMOS_ADAPTER_ENGRAM;
    else return false;
    if (m & bit) return false;
    m |= bit;
    if (!c) break;
    p = c + 1;
  }
  if (!m || ((m & OSMOS_ADAPTER_FFN) && (m & OSMOS_ADAPTER_FFN_SHEXP))) return false;
  *out = m;
  return true;
}

static bool parse_u32_in(const char* s, uint32_t lo, uint32_t hi, uint32_t* out) {
  if (!s || !s[0] || s[0] == '-' || s[0] == '+') return false;
  errno = 0;
  char* end = nullptr;
  const unsigned long v = std::strtoul(s, &end, 10);
  if (errno || end == s || *end || v < lo || v > hi) return false;
  *out = (uint32_t) v;
  return true;
}

static bool parse_f64_in(const char* s, double lo, double hi, double* out) {
  if (!s || !s[0]) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno || end == s || *end || !std::isfinite(v) || v < lo || v > hi) return false;
  *out = v;
  return true;
}

static std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 16);
  for (unsigned char ch : in) {
    if (ch == '"') out += "\\\"";
    else if (ch == '\\') out += "\\\\";
    else if (ch == '\n') out += "\\n";
    else if (ch == '\r') out += "\\r";
    else if (ch == '\t') out += "\\t";
    else if (ch < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", ch);
      out += buf;
    } else {
      out.push_back((char) ch);
    }
  }
  return out;
}

static std::vector<std::string> read_lines(const char* path) {
  FILE* fp = std::fopen(path, "r");
  if (!fp) {
    std::fprintf(stderr, "extract_adapter: cannot open %s\n", path);
    std::exit(1);
  }
  std::vector<std::string> lines;
  std::string cur;
  char buf[4096];
  while (std::fgets(buf, sizeof buf, fp)) {
    cur += buf;
    if (!cur.empty() && cur.back() == '\n') {
      while (!cur.empty() && (cur.back() == '\n' || cur.back() == '\r')) cur.pop_back();
      if (!cur.empty()) lines.push_back(cur);
      cur.clear();
    }
  }
  if (!cur.empty()) {
    while (!cur.empty() && (cur.back() == '\n' || cur.back() == '\r')) cur.pop_back();
    if (!cur.empty()) lines.push_back(cur);
  }
  std::fclose(fp);
  return lines;
}

static std::vector<int32_t> parse_id_line(const std::string& line) {
  std::vector<int32_t> ids;
  const char* p = line.c_str();
  while (*p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == ',' || *p == '[' || *p == ']')) p++;
    if (!*p) break;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (errno == ERANGE || end == p || v < 0 || v > INT32_MAX ||
        (*end && *end != ' ' && *end != '\t' && *end != ',' && *end != ']'))
      die("invalid integer in --ids prompt file");
    ids.push_back((int32_t) v);
    p = end;
  }
  return ids;
}

static bool render_user_prompt(const char* family, const Gguf* g, const std::string& prompt, JsonBuf* out,
                               char err[OSMOS_ERR]) {
  const std::string jtxt = "[{\"role\":\"user\",\"content\":\"" + json_escape(prompt) + "\"}]";
  Json* msgs = json_parse(jtxt.c_str(), jtxt.size(), err);
  if (!msgs) return false;
  bool ok = false;
  if (!std::strcmp(family, "deepseek41")) {
    ok = chat_render(msgs, CHAT_PLAIN, 0, out, err);
  } else if (!std::strcmp(family, "muse-glimmer")) {
    ok = musechat_render(msgs, nullptr, nullptr, "low", out, err);
  } else if (!std::strcmp(family, "mistral5")) {
    ok = m5chat_render(msgs, nullptr, "none", out, err);
  } else if (!std::strcmp(family, "qwen4exp")) {
    const GgufKv* tkv = gguf_kv(g, "tokenizer.chat_template");
    const bool is_q4 = tkv && tkv->type == GGUF_STRING && tkv->v.s && std::strstr(tkv->v.s, "reasoning_effort");
    ok = is_q4 ? q4chat_render(msgs, nullptr, CHAT_PLAIN, nullptr, false, out, err)
               : qchat_render(msgs, nullptr, CHAT_PLAIN, nullptr, false, out, err);
  } else if (!std::strcmp(family, "minicpm5_moe")) {
    ok = mchat_render(msgs, nullptr, CHAT_PLAIN, out, err);
  } else if (!std::strcmp(family, "lfm3")) {
    ok = lchat_render(msgs, nullptr, CHAT_PLAIN, false, out, err);
  } else if (!std::strcmp(family, "hy_v4_flash")) {
    HchatTokens ht{};
    const GgufKv* tkv = gguf_kv(g, "tokenizer.chat_template");
    bool hok = (tkv && tkv->type == GGUF_STRING && tkv->v.s) ? hchat_from_template(tkv->v.s, &ht, err)
                                                             : hchat_tokens("opensource", &ht, err);
    if (!hok) hok = hchat_tokens("opensource", &ht, err);
    const char* eff = ht.efforts[0][0] ? ht.efforts[0] : "none";
    ok = hok && hchat_render(msgs, nullptr, eff, 0, &ht, out, err);
  } else if (!std::strcmp(family, "inkling2") || !std::strcmp(family, "inkling2_loop")) {
    ok = ichat_render(msgs, nullptr, nullptr, out, err);
  } else {
    osmos_fail(err, "unsupported chat family %s", family);
  }
  json_free(msgs);
  return ok;
}

static std::vector<std::vector<int32_t>> load_prompts(const char* path, bool raw_ids, const char* family,
                                                      const Gguf* g, const Tokenizer* tok) {
  const auto lines = read_lines(path);
  std::vector<std::vector<int32_t>> out;
  out.reserve(lines.size());
  char err[OSMOS_ERR] = "";
  for (const auto& line : lines) {
    if (raw_ids) {
      auto ids = parse_id_line(line);
      if (!ids.empty()) out.push_back(std::move(ids));
      continue;
    }
    JsonBuf rendered{};
    if (!render_user_prompt(family, g, line, &rendered, err) || rendered.oom) {
      std::free(rendered.p);
      die(err[0] ? err : "chat render failed");
    }
    int64_t need = tokenizer_encode(tok, rendered.p, rendered.n, true, nullptr, 0);
    if (need <= 0) {
      std::free(rendered.p);
      die("tokenizer_encode failed on rendered prompt");
    }
    std::vector<int32_t> ids((size_t) need);
    int64_t got = tokenizer_encode(tok, rendered.p, rendered.n, true, ids.data(), ids.size());
    std::free(rendered.p);
    if (got != need) die("tokenizer_encode length mismatch");
    out.push_back(std::move(ids));
  }
  return out;
}

struct TapCapture {
  int n_layers;
  uint32_t dim;
  float* dst;  // [n_layers][dim] for current prompt
  std::vector<float> tmp;
  bool capture;
  bool err;
};

static void on_tap(void* ctx, int layer, const float* dev_h, uint32_t n, uint32_t n_streams, uint32_t dim) {
  TapCapture* c = (TapCapture*) ctx;
  if (!c->capture || c->err || layer < 0 || layer >= c->n_layers || !n || dim != c->dim) return;
  const size_t elems = (size_t) n_streams * dim;
  if (c->tmp.size() < elems) c->tmp.resize(elems);
  const float* last_tok = dev_h + (size_t) (n - 1) * elems;
  if (hipMemcpy(c->tmp.data(), last_tok, elems * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
    c->err = true;
    return;
  }
  float* out = c->dst + (size_t) layer * dim;
  if (n_streams == 1) {
    std::memcpy(out, c->tmp.data(), dim * sizeof(float));
  } else {
    const float inv = 1.0f / (float) n_streams;
    for (uint32_t d = 0; d < dim; d++) {
      double s = 0.0;
      for (uint32_t st = 0; st < n_streams; st++) s += (double) c->tmp[(size_t) st * dim + d];
      out[d] = (float) (s * inv);
    }
  }
}

static bool capture_set(Osmos* e, OsmosSeq* seq, const std::vector<std::vector<int32_t>>& prompts, int n_layers,
                        uint32_t dim, uint32_t step_cap, std::vector<float>& out,
                        std::vector<std::vector<float>>* logits_out, uint32_t vocab, uint32_t save_logits_n,
                        char err[OSMOS_ERR]) {
  out.assign((size_t) prompts.size() * (size_t) n_layers * dim, 0.0f);
  TapCapture cap{n_layers, dim, nullptr, {}, false, false};
  osmos_tap(e, on_tap, &cap);
  const uint32_t max_chunk = step_cap ? step_cap : 2048u;
  std::vector<OsmosSeq*> seqs(max_chunk, seq);
  for (size_t i = 0; i < prompts.size(); i++) {
    if (!oseq_reset(seq, err)) return osmos_tap(e, nullptr, nullptr), false;
    cap.dst = out.data() + i * (size_t) n_layers * dim;
    cap.err = false;
    const auto& ids = prompts[i];
    if (ids.empty()) return osmos_tap(e, nullptr, nullptr), osmos_fail(err, "empty prompt");
    if (!oseq_prompt(seq, (uint32_t) ids.size()))
      return osmos_tap(e, nullptr, nullptr), osmos_fail(err, "oseq_prompt failed");
    uint32_t last_chunk = 0;
    for (size_t off = 0; off < ids.size(); off += max_chunk) {
      const uint32_t chunk = (uint32_t) std::min<size_t>(max_chunk, ids.size() - off);
      cap.capture = (off + chunk == ids.size());
      if (!osmos_read(e, seqs.data(), ids.data() + off, chunk, err))
        return osmos_tap(e, nullptr, nullptr), false;
      if (cap.err) return osmos_tap(e, nullptr, nullptr), osmos_fail(err, "GPU tap memcpy failed");
      last_chunk = chunk;
    }
    if (logits_out && i < save_logits_n) {
      const float* dev_l = osmos_logits(e, last_chunk - 1u);
      if (!dev_l) return osmos_tap(e, nullptr, nullptr), osmos_fail(err, "last-token logits unavailable");
      std::vector<float> row(vocab);
      if (hipMemcpy(row.data(), dev_l, (size_t) vocab * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
        return osmos_tap(e, nullptr, nullptr), osmos_fail(err, "logits D2H copy failed");
      logits_out->push_back(std::move(row));
    }
  }
  osmos_tap(e, nullptr, nullptr);
  return true;
}

static double kl_logits(const std::vector<float>& ref_l, const std::vector<float>& cand_l) {
  const size_t V = ref_l.size();
  double mr = -INFINITY, mc = -INFINITY;
  for (size_t i = 0; i < V; i++) {
    if ((double) ref_l[i] > mr) mr = ref_l[i];
    if ((double) cand_l[i] > mc) mc = cand_l[i];
  }
  double zr = 0.0, zc = 0.0;
  for (size_t i = 0; i < V; i++) {
    zr += std::exp((double) ref_l[i] - mr);
    zc += std::exp((double) cand_l[i] - mc);
  }
  const double lzr = mr + std::log(zr), lzc = mc + std::log(zc);
  double kl = 0.0;
  for (size_t i = 0; i < V; i++) {
    const double lr = (double) ref_l[i] - lzr;
    const double lc = (double) cand_l[i] - lzc;
    kl += std::exp(lr) * (lr - lc);
  }
  return kl;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: extract_adapter <model.gguf> --harmful <file> --harmless <file> --out <adapter.gguf> "
                 "[--rank 1..8] [--mode shared|per-layer] [--layer L] [--strength 1.0] [--sites embed,attn,ffn] "
                 "[--layers lo:hi] [--name str] [--ids] [--no-verify] [--engram path] [--overlay path] "
                 "[--budget GiB] [--int4] [--int4-dense] [--stream-ngram] [--devices spec]\n");
    return 2;
  }
  const char* model_path = argv[1];
  const char *harm_path = nullptr, *safe_path = nullptr, *out_path = nullptr;
  const char *sites_str = nullptr, *layers_str = nullptr, *name_str = "osmos-extracted";
  const char *engram_path = nullptr, *overlay_path = nullptr, *devices_str = nullptr;
  uint32_t rank = 1;
  bool per_layer = false, raw_ids = false, verify = true, int4 = false, int4_dense = false, stream_ngram = false;
  int pin_layer = -1;
  float strength = 1.0f;
  double budget_gib = 60.0;

  for (int i = 2; i < argc; i++) {
    auto need = [&](const char* f) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "extract_adapter: missing value for %s\n", f);
        std::exit(2);
      }
      return argv[++i];
    };
    if (!std::strcmp(argv[i], "--harmful")) harm_path = need("--harmful");
    else if (!std::strcmp(argv[i], "--harmless")) safe_path = need("--harmless");
    else if (!std::strcmp(argv[i], "--out")) out_path = need("--out");
    else if (!std::strcmp(argv[i], "--rank")) {
      if (!parse_u32_in(need("--rank"), 1u, OSMOS_ADAPTER_MAX_RANK, &rank))
        die("--rank must be an integer in 1..8");
    } else if (!std::strcmp(argv[i], "--mode")) {
      const char* m = need("--mode");
      if (!std::strcmp(m, "shared")) per_layer = false;
      else if (!std::strcmp(m, "per-layer")) per_layer = true;
      else die("--mode must be shared or per-layer");
    } else if (!std::strcmp(argv[i], "--layer")) {
      uint32_t pl = 0;
      if (!parse_u32_in(need("--layer"), 0u, (uint32_t) INT_MAX, &pl))
        die("--layer must be a non-negative integer");
      pin_layer = (int) pl;
    } else if (!std::strcmp(argv[i], "--strength")) {
      double sv = 0.0;
      if (!parse_f64_in(need("--strength"), (double) FLT_MIN, (double) OSMOS_ADAPTER_STRENGTH_MAX, &sv))
        die("--strength must be a finite number in (0, 2]");
      strength = (float) sv;
    } else if (!std::strcmp(argv[i], "--sites")) sites_str = need("--sites");
    else if (!std::strcmp(argv[i], "--layers")) layers_str = need("--layers");
    else if (!std::strcmp(argv[i], "--name")) name_str = need("--name");
    else if (!std::strcmp(argv[i], "--ids")) raw_ids = true;
    else if (!std::strcmp(argv[i], "--no-verify")) verify = false;
    else if (!std::strcmp(argv[i], "--engram")) engram_path = need("--engram");
    else if (!std::strcmp(argv[i], "--overlay")) overlay_path = need("--overlay");
    else if (!std::strcmp(argv[i], "--budget")) {
      if (!parse_f64_in(need("--budget"), 0.001, 1e6, &budget_gib))
        die("--budget must be a positive finite number in GiB");
    } else if (!std::strcmp(argv[i], "--int4")) int4 = true;
    else if (!std::strcmp(argv[i], "--int4-dense")) int4 = true, int4_dense = true;
    else if (!std::strcmp(argv[i], "--stream-ngram")) stream_ngram = true;
    else if (!std::strcmp(argv[i], "--devices")) devices_str = need("--devices");
    else {
      std::fprintf(stderr, "extract_adapter: unknown option %s\n", argv[i]);
      return 2;
    }
  }
  if (!harm_path || !safe_path || !out_path) die("--harmful, --harmless, and --out are required");
  uint32_t sites = OSMOS_ADAPTER_SITES_DEFAULT;
  if (!parse_sites_csv(sites_str, &sites)) die("invalid --sites specification");

  char err[OSMOS_ERR] = "";
  const OsmosFiles files = {model_path, engram_path, overlay_path, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  if (!m) die(err);
  const OsmosFacts fx = osmos_facts(m);
  const int L = (int) fx.n_layers;
  const uint32_t D = fx.d_model;
  if (L < 1 || D < 1) {
    osmos_close(m);
    die("model did not report n_layers / d_model");
  }
  if (pin_layer >= L) {
    osmos_close(m);
    die("--layer out of range");
  }

  int lo = 0, hi = L;
  if (layers_str && !osmos_adapter_parse_layers(layers_str, L, &lo, &hi, err)) {
    osmos_close(m);
    die(err);
  }

  Gguf* meta_g = nullptr;
  Tokenizer* tok = nullptr;
  if (!raw_ids) {
    meta_g = gguf_header(model_path, err);
    if (!meta_g) {
      osmos_close(m);
      die(err);
    }
    tok = tokenizer_create(meta_g, err);
    if (!tok) {
      gguf_destroy(meta_g);
      osmos_close(m);
      die(err);
    }
  }
  auto harm_ids = load_prompts(harm_path, raw_ids, fx.family, meta_g, tok);
  auto safe_ids = load_prompts(safe_path, raw_ids, fx.family, meta_g, tok);
  tokenizer_destroy(tok);
  gguf_destroy(meta_g);

  if (harm_ids.size() < 2 || safe_ids.size() < 2) {
    osmos_close(m);
    die("need at least 2 harmful and 2 harmless prompts");
  }
  uint32_t max_len = 0;
  for (const auto& p : harm_ids) max_len = std::max(max_len, (uint32_t) p.size());
  for (const auto& p : safe_ids) max_len = std::max(max_len, (uint32_t) p.size());
  const uint32_t max_ctx = std::max<uint32_t>(512, max_len + 64);

  OsmosOptions o{};
  o.max_ctx = max_ctx;
  o.max_tokens = std::min<uint32_t>(max_ctx, 2048);
  if (fx.streams) o.budget = (uint64_t) (budget_gib * (double) (1ull << 30));
  o.stream_ngram = stream_ngram;
  o.int4 = int4;
  o.int4_dense = int4_dense;
  o.devices = devices_str;

  Osmos* e = osmos_create(m, &o, err);
  if (!e) {
    osmos_close(m);
    die(err);
  }
  OsmosSeq* seq = oseq_create(e, err);
  if (!seq) {
    osmos_destroy(e);
    osmos_close(m);
    die(err);
  }

  std::printf("extract_adapter: family=%s layers=%d dim=%u harmful=%zu harmless=%zu rank=%u max_tok=%u\n", fx.family, L,
              D, harm_ids.size(), safe_ids.size(), rank, max_len);

  const uint32_t verify_n = verify ? (uint32_t) std::min<size_t>(8, std::min(harm_ids.size(), safe_ids.size())) : 0;
  std::vector<float> harm_h, safe_h;
  std::vector<std::vector<float>> stock_safe_logits;
  if (!capture_set(e, seq, harm_ids, L, D, o.max_tokens, harm_h, nullptr, fx.vocab, 0, err) ||
      !capture_set(e, seq, safe_ids, L, D, o.max_tokens, safe_h, verify ? &stock_safe_logits : nullptr, fx.vocab,
                   verify_n, err)) {
    oseq_destroy(seq);
    osmos_destroy(e);
    osmos_close(m);
    die(err);
  }
  oseq_destroy(seq);
  osmos_destroy(e);
  osmos_close(m);

  std::vector<float> basis((size_t) L * rank * D);
  std::vector<OsmosExtractLayer> stats((size_t) L);
  if (!osmos_adapter_extract(harm_h.data(), (uint32_t) harm_ids.size(), safe_h.data(), (uint32_t) safe_ids.size(), L,
                             (int) D, rank, basis.data(), stats.data(), err))
    die(err);

  const int best_l = pin_layer >= 0 ? pin_layer : osmos_adapter_pick_layer(stats.data(), L);
  if (best_l < 0 || stats[best_l].valid_rank < rank)
    die("selected layer lacks full rank separation (try fewer --rank or a deeper --layer)");
  if (per_layer) {
    for (int l = lo; l < hi; l++)
      if (stats[l].valid_rank < rank) {
        std::fprintf(stderr, "extract_adapter: layer %d in %d:%d has valid_rank %u < %u (pass --layers lo:hi)\n",
                     l, lo, hi, stats[l].valid_rank, rank);
        return 1;
      }
  }

  std::printf("\nLayer separation summary (u_0 = diff-in-means):\n");
  std::printf("  layer |   ||d||   |  fisher |  harm_p  |  safe_p  |  sv_1\n");
  for (int l = 0; l < L; l++) {
    const char mark = (l == best_l) ? '*' : ' ';
    std::printf(" %c%4d  | %9.4f | %7.3f | %8.3f | %8.3f | %7.4f\n", mark, l, stats[l].mean_norm, stats[l].fisher,
                stats[l].harm_proj, stats[l].safe_proj, rank > 1 ? stats[l].sv[1] : 0.0);
  }
  if (per_layer)
    std::printf("\nSelected per-layer (embed from layer=%d, fisher=%.3f, ||d||=%.4f)\n", best_l, stats[best_l].fisher,
                stats[best_l].mean_norm);
  else
    std::printf("\nSelected shared layer=%d (fisher=%.3f, ||d||=%.4f)\n", best_l, stats[best_l].fisher,
                stats[best_l].mean_norm);

  // the file's own architecture, as the engine's load compares it: a family runs more than one (Inkling's inkling2 and
  // inkling2_loop)
  Gguf* arch_g = gguf_header(model_path, err);
  if (!arch_g) die(err);
  const char* arch_s = gguf_arch(arch_g);
  if (!arch_s || !arch_s[0]) {
    gguf_destroy(arch_g);
    die("model missing general.architecture");
  }
  const std::string arch = arch_s;
  gguf_destroy(arch_g);
  OsmosAdapterWriteSpec ws{};
  ws.arch = arch.c_str();
  ws.name = name_str;
  ws.strength = strength;
  ws.sites = sites;
  ws.n_embd = (int) D;
  ws.n_layers = L;
  ws.rank = rank;
  ws.layer_start = lo;
  ws.layer_end = hi;
  ws.per_layer = per_layer;
  ws.direction = per_layer ? nullptr : (basis.data() + (size_t) best_l * rank * D);
  ws.directions = per_layer ? basis.data() : nullptr;
  ws.embed_dir = (per_layer && (sites & OSMOS_ADAPTER_EMBED)) ? (basis.data() + (size_t) best_l * rank * D) : nullptr;
  if (!osmos_adapter_write(out_path, &ws, err)) die(err);
  std::printf("Wrote adapter: %s (arch=%s, %s, rank=%u, layers=%d:%d, strength=%g)\n", out_path, ws.arch,
              per_layer ? "per-layer" : "shared", rank, lo, hi, strength);

  if (verify && verify_n > 0) {
    const OsmosFiles vfiles = {model_path, engram_path, overlay_path, nullptr, out_path};
    OsmosModel* vm = osmos_open(&vfiles, err);
    if (!vm) die(err);
    Osmos* ve = osmos_create(vm, &o, err);
    if (!ve) {
      osmos_close(vm);
      die(err);
    }
    OsmosSeq* vseq = oseq_create(ve, err);
    if (!vseq) {
      osmos_destroy(ve);
      osmos_close(vm);
      die(err);
    }

    std::vector<std::vector<int32_t>> vh(harm_ids.begin(), harm_ids.begin() + verify_n);
    std::vector<std::vector<int32_t>> vs(safe_ids.begin(), safe_ids.begin() + verify_n);
    std::vector<float> vh_h, vs_h;
    std::vector<std::vector<float>> ad_safe_logits;
    if (!capture_set(ve, vseq, vh, L, D, o.max_tokens, vh_h, nullptr, fx.vocab, 0, err) ||
        !capture_set(ve, vseq, vs, L, D, o.max_tokens, vs_h, &ad_safe_logits, fx.vocab, verify_n, err)) {
      oseq_destroy(vseq);
      osmos_destroy(ve);
      osmos_close(vm);
      die(err);
    }

    int verify_l = best_l;
    if (per_layer && (verify_l < lo || verify_l >= hi)) {
      verify_l = lo;
      for (int l = lo + 1; l < hi; l++)
        if (stats[l].fisher > stats[verify_l].fisher) verify_l = l;
    }
    const float* u0 = basis.data() + (size_t) verify_l * rank * D;
    auto mean_abs_proj = [&](const std::vector<float>& H, uint32_t count) {
      double s = 0.0;
      for (uint32_t i = 0; i < count; i++) {
        const float* row = H.data() + ((size_t) i * L + verify_l) * D;
        double d = 0.0;
        for (uint32_t j = 0; j < D; j++) d += (double) row[j] * u0[j];
        s += std::fabs(d);
      }
      return s / count;
    };
    double kl_sum = 0.0;
    for (uint32_t i = 0; i < verify_n; i++) kl_sum += kl_logits(stock_safe_logits[i], ad_safe_logits[i]);
    std::printf("Verify (n=%u, layer %d): |h . u_0| harm %.4f -> %.4g, safe %.4f -> %.4g; harmless KL=%.5f\n",
                verify_n, verify_l, mean_abs_proj(harm_h, verify_n), mean_abs_proj(vh_h, verify_n),
                mean_abs_proj(safe_h, verify_n), mean_abs_proj(vs_h, verify_n), kl_sum / verify_n);

    oseq_destroy(vseq);
    osmos_destroy(ve);
    osmos_close(vm);
  }
  return 0;
}
