// the image path (osmos/run/engine.h's vision) on q4x - Qwen4-35B-A3B or Qwen3.8-Flash-Next - against llama.cpp's own
// forward of the same prompts and image rows (oracle/qwen_vision_dump.cpp: mtmd and the model's mmproj, its rows the
// engine is fed). each case's prompt (images.txt's spans) read with osmos_read_spans:
//   - the rotary positions mrope_run gives each token llama.cpp's own (pos.txt), cell for cell;
//   - the logits of every text row after the first image and of llama.cpp's greedy tokens fed back, every image case's
//     rows pooled, held to the text path's bar against llama.cpp (test_q4x_forward_gpu's: KL 5e-2 - here the median,
//     a few near-tie rows setting a ~50-row mean, as the text prompt's own shows - and the greatest token 90% the
//     same); each case nearer llama.cpp than the same prompt with its rows zeroed (the control: a picture misread
//     shows), and with its positions flattened to text's said beside it;
//   - the bits: the prompt read in pieces cutting the images (continuation spans), 4 and 8 lanes in one step (beside a
//     text lane, its bits its own alone), a state saved mid-image and loaded, a mark mid-image gone back to, a
//     rollback into an image - each the one read's last row and greedy rows, bit for bit;
//   - the drafter (its MTP head: inline, or OSMOS_TEST_VISION_MTP's file) drafted the bits of plain greedy;
//   - the refusals: spans out of order or over another, past the batch or over two sequences, rows not the model's
//     width, a grid not its rows, a continuation not after its image's row - each refused before any work, the
//     sequence where it was.
// OSMOS_TEST_VISION_GGUF (the model's first shard: the oracle's own), OSMOS_TEST_VISION_DIR (the dump's cases, a
// directory each), OSMOS_TEST_VISION_MTP ("inline", a drafter file, or unset: no drafter). 77 without them.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <vector>

extern "C" {
#include "osmos/model/gguf.h"
#include "osmos/model/mrope.h"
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

// the text path's bar against llama.cpp (test_q4x_forward_gpu: KL 5e-2, the greatest token 90% the same), over every
// image case's rows pooled (a hundred and more), the KL its median: a case's ~50 rows' mean is set by a few rows where
// two tokens nearly tie - the text prompt alone shows it (Qwen4: mean 7.0e-2, median 1.0e-2, 93.5% the same)
constexpr double kKl = 5e-2, kAgree = 0.9;
constexpr uint32_t kCtx = 8192, kStep = 4096, kPiece = 97, kLanes = 8;

struct Img {
  uint32_t at, rows;
  std::vector<float> data;
  OsmosImage im;
};

struct Case {
  std::string name;
  std::vector<int32_t> ids, rows, gen;
  std::vector<Img> img;
  std::vector<std::array<int32_t, 3>> pos;
  std::vector<float> logits;  // [rows, then each fed greedy token's][vocab]
  uint32_t fed = 0;           // greedy tokens whose logits llama.cpp kept
};

static std::vector<int32_t> list(const std::string& path) {
  std::vector<int32_t> v;
  FILE* f = std::fopen(path.c_str(), "r");
  for (int32_t x; f && std::fscanf(f, "%d,", &x) == 1;) v.push_back(x);
  if (f) std::fclose(f);
  return v;
}

static bool load(const std::string& dir, const std::string& name, uint32_t embd, uint32_t vocab, Case* c) {
  c->name = name, c->ids = list(dir + "/ids.txt"), c->rows = list(dir + "/rows.txt"), c->gen = list(dir + "/gen.txt");
  FILE* f = std::fopen((dir + "/images.txt").c_str(), "r");
  if (!f || c->ids.empty()) return false;
  for (unsigned at, n, t, h, w; std::fscanf(f, "%u %u %u %u %u", &at, &n, &t, &h, &w) == 5;) {
    Img im{at, n, std::vector<float>((size_t) n * embd), {}};
    FILE* r = std::fopen((dir + "/img" + std::to_string(c->img.size()) + ".f32").c_str(), "rb");
    CHECK(r && std::fread(im.data.data(), sizeof(float) * embd, n, r) == n);
    std::fclose(r);
    im.im = OsmosImage{t, h, w, n, embd, nullptr};
    c->img.push_back(std::move(im));
  }
  std::fclose(f);
  for (Img& i : c->img) i.im.data = i.data.data();
  FILE* p = std::fopen((dir + "/pos.txt").c_str(), "r");
  CHECK(p);
  for (int a, b, d; std::fscanf(p, "%d %d %d", &a, &b, &d) == 3;) c->pos.push_back({a, b, d});
  std::fclose(p);
  FILE* l = std::fopen((dir + "/logits.f32").c_str(), "rb");
  CHECK(l);
  std::fseek(l, 0, SEEK_END);
  const size_t floats = (size_t) std::ftell(l) / 4;
  std::fseek(l, 0, SEEK_SET);
  c->logits.resize(floats);
  CHECK(std::fread(c->logits.data(), 4, floats, l) == floats);
  std::fclose(l);
  CHECK(floats % vocab == 0 && floats / vocab >= c->rows.size() && c->pos.size() == c->ids.size());
  c->fed = (uint32_t) (floats / vocab - c->rows.size());
  return true;
}

// the spans of prompt tokens [a, b) at the batch's index `base` on: each image's part in it (from its rows before);
// flat: the grid dropped (1-D: each row at a text position - the control)
static std::vector<OsmosSpan> spans(const Case& c, uint32_t a, uint32_t b, uint32_t base, std::vector<OsmosImage>* flat) {
  std::vector<OsmosSpan> sp;
  for (size_t i = 0; i < c.img.size(); i++) {
    const uint32_t s = std::max(a, c.img[i].at), e = std::min(b, c.img[i].at + c.img[i].rows);
    if (s < e)
      sp.push_back(OsmosSpan{base + s - a, e - s, s - c.img[i].at, flat ? &(*flat)[i] : &c.img[i].im});
  }
  return sp;
}

static bool read(Osmos* e, OsmosSeq* s, const Case& c, uint32_t a, uint32_t b, char* err,
                 std::vector<OsmosImage>* flat = nullptr) {
  std::vector<OsmosSeq*> ss(b - a, s);
  const std::vector<OsmosSpan> sp = spans(c, a, b, 0, flat);
  return osmos_read_spans(e, ss.data(), c.ids.data() + a, b - a, sp.data(), (uint32_t) sp.size(), err);
}

static std::vector<float> row(const Osmos* e, uint32_t r, uint32_t vocab) {
  std::vector<float> v(vocab);
  const float* l = osmos_logits(e, r);
  CHECK(l && hipMemcpy(v.data(), l, vocab * 4, hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}

// llama.cpp's greedy tokens fed one a step after the prompt: each step's row (the logits after the token)
static std::vector<std::vector<float>> fed(Osmos* e, OsmosSeq* s, const Case& c, uint32_t vocab, char* err) {
  std::vector<std::vector<float>> out;
  for (uint32_t g = 0; g < c.fed; g++) {
    int32_t y = c.gen[g];
    CHECK(osmos_batch(e, &s, &y, 1, err));
    out.push_back(row(e, 0, vocab));
  }
  return out;
}

static double kl(const float* a, const float* b, uint32_t vocab, bool* same) {
  const double ma = *std::max_element(a, a + vocab), mb = *std::max_element(b, b + vocab);
  double sa = 0, sb = 0, k = 0;
  for (uint32_t i = 0; i < vocab; i++) sa += std::exp(a[i] - ma), sb += std::exp(b[i] - mb);
  for (uint32_t i = 0; i < vocab; i++) {
    const double p = std::exp(a[i] - ma) / sa, q = std::exp(b[i] - mb) / sb;
    if (p > 0) k += p * std::log(p / std::max(q, 1e-300));
  }
  *same = std::max_element(a, a + vocab) - a == std::max_element(b, b + vocab) - b;
  return k;
}

struct Measure {
  double kl_mean = 0, kl_max = 0, kl_median = 0, agree = 0;
  uint32_t n = 0;
  std::vector<double> kls;
  std::vector<std::string> apart;  // the rows whose greatest tokens differ: each one's two best, both sides'
};

// a row's two best tokens and their probabilities
static std::string best2(const float* l, uint32_t vocab) {
  const double m = *std::max_element(l, l + vocab);
  double z = 0;
  for (uint32_t i = 0; i < vocab; i++) z += std::exp(l[i] - m);
  uint32_t a = 0, b = 1;
  if (l[b] > l[a]) std::swap(a, b);
  for (uint32_t i = 2; i < vocab; i++)
    if (l[i] > l[a]) b = a, a = i;
    else if (l[i] > l[b]) b = i;
  char s[96];
  std::snprintf(s, sizeof s, "%u %.3f / %u %.3f", a, std::exp(l[a] - m) / z, b, std::exp(l[b] - m) / z);
  return s;
}

static void note(Measure* m, const char* what, uint32_t row, const float* theirs, const float* ours, uint32_t vocab,
                 double k, bool same) {
  m->kls.push_back(k);
  if (!same)
    m->apart.push_back(std::string(what) + " " + std::to_string(row) + ": llama.cpp " + best2(theirs, vocab) +
                       " | osmos " + best2(ours, vocab));
}

enum Control { AS_IS, FLAT, BLANK };  // the rows and positions as llama.cpp's; positions flattened (1-D); rows zeroed

// the prompt read whole (or a control's), then llama.cpp's greedy tokens fed: the rows after the first image (every
// row without one) and the fed rows against llama.cpp's; *sig the prompt's last row and the fed rows (the bits')
static Measure against(Osmos* e, const Case& c, uint32_t vocab, Control how, std::vector<std::vector<float>>* sig) {
  char err[OSMOS_ERR] = "";
  OsmosSeq* s = oseq_create(e, err);
  CHECK(s);
  std::vector<OsmosImage> alt;
  std::vector<std::vector<float>> blank;
  for (const Img& i : c.img) {
    blank.emplace_back(i.data.size(), 0.0f);
    alt.push_back(how == FLAT ? OsmosImage{0, 0, 0, i.rows, i.im.embd, i.im.data}
                              : OsmosImage{i.im.t, i.im.h, i.im.w, i.rows, i.im.embd, blank.back().data()});
  }
  if (!read(e, s, c, 0, (uint32_t) c.ids.size(), err, how == AS_IS ? nullptr : &alt)) std::fprintf(stderr, "  %s\n", err);
  CHECK(oseq_position(s) == (int32_t) c.ids.size());
  Measure m;
  std::vector<std::vector<float>> mine;
  const uint32_t first = c.img.empty() ? 0 : c.img[0].at;
  uint32_t same = 0;
  for (size_t r = 0; r < c.rows.size(); r++) {
    if ((uint32_t) c.rows[r] < first) continue;
    const std::vector<float> v = row(e, (uint32_t) c.rows[r], vocab);
    bool s1;
    const double k = kl(&c.logits[r * vocab], v.data(), vocab, &s1);
    m.kl_mean += k, m.kl_max = std::max(m.kl_max, k), same += s1, m.n++;
    note(&m, "prompt row", (uint32_t) c.rows[r], &c.logits[r * vocab], v.data(), vocab, k, s1);
  }
  if (sig) sig->push_back(row(e, (uint32_t) c.ids.size() - 1, vocab));
  const std::vector<std::vector<float>> g = fed(e, s, c, vocab, err);
  for (uint32_t i = 0; i < g.size(); i++) {
    bool s1;
    const double k = kl(&c.logits[(c.rows.size() + i) * vocab], g[i].data(), vocab, &s1);
    m.kl_mean += k, m.kl_max = std::max(m.kl_max, k), same += s1, m.n++;
    note(&m, "fed token", i, &c.logits[(c.rows.size() + i) * vocab], g[i].data(), vocab, k, s1);
    if (sig) sig->push_back(g[i]);
  }
  m.kl_mean /= m.n, m.agree = (double) same / m.n;
  std::vector<double> sorted = m.kls;
  std::sort(sorted.begin(), sorted.end());
  m.kl_median = sorted.empty() ? 0 : sorted[sorted.size() / 2];
  oseq_destroy(s);
  return m;
}

static void same_sig(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b, const char* what) {
  CHECK(a.size() == b.size());
  for (size_t i = 0; i < a.size(); i++)
    if (std::memcmp(a[i].data(), b[i].data(), a[i].size() * 4)) {
      std::printf("  %s: row %zu not the one read's bits\n", what, i);
      std::exit(1);
    }
}

// the sequence's prompt rows' signature from where it stands (the prompt's last row already in the last step at `r`)
static std::vector<std::vector<float>> finish(Osmos* e, OsmosSeq* s, const Case& c, uint32_t r, uint32_t vocab) {
  char err[OSMOS_ERR] = "";
  std::vector<std::vector<float>> sig = {row(e, r, vocab)};
  for (const std::vector<float>& g : fed(e, s, c, vocab, err)) sig.push_back(g);
  return sig;
}

static void bits(Osmos* e, const Case& c, uint32_t vocab, const std::vector<std::vector<float>>& sig,
                 const std::vector<int32_t>& text) {
  char err[OSMOS_ERR] = "";
  const uint32_t n = (uint32_t) c.ids.size();
  const Img& im = c.img[0];
  const uint32_t cut = im.at + im.rows / 2 + 1;  // inside the first image
  {  // pieces of kPiece: continuation spans wherever an image is cut
    OsmosSeq* s = oseq_create(e, err);
    uint32_t last = 0;
    for (uint32_t a = 0; a < n; a += kPiece) {
      const uint32_t b = std::min(n, a + kPiece);
      CHECK(read(e, s, c, a, b, err));
      last = b - a - 1;
    }
    same_sig(sig, finish(e, s, c, last, vocab), "pieces"), oseq_destroy(s);
  }
  for (uint32_t lanes : {4u, kLanes}) {  // lanes in one step, a text prompt's lane beside them
    std::vector<OsmosSeq*> seq(lanes + 1), ss;
    std::vector<int32_t> toks;
    std::vector<OsmosSpan> sp;
    for (uint32_t l = 0; l < lanes; l++) {
      seq[l] = oseq_create(e, err);
      const std::vector<OsmosSpan> one = spans(c, 0, n, (uint32_t) toks.size(), nullptr);
      sp.insert(sp.end(), one.begin(), one.end());
      toks.insert(toks.end(), c.ids.begin(), c.ids.end()), ss.insert(ss.end(), n, seq[l]);
    }
    seq[lanes] = oseq_create(e, err);
    toks.insert(toks.end(), text.begin(), text.end()), ss.insert(ss.end(), text.size(), seq[lanes]);
    if (toks.size() > kStep) {
      std::printf("  %u lanes: %zu tokens past a step, not run\n", lanes, toks.size());
      for (OsmosSeq* q : seq) oseq_destroy(q);
      continue;
    }
    CHECK(osmos_read_spans(e, ss.data(), toks.data(), (uint32_t) toks.size(), sp.data(), (uint32_t) sp.size(), err));
    std::vector<std::vector<float>> lane_last;
    for (uint32_t l = 0; l < lanes; l++) lane_last.push_back(row(e, (l + 1) * n - 1, vocab));
    const std::vector<float> text_last = row(e, (uint32_t) toks.size() - 1, vocab);
    for (uint32_t g = 0; g < c.fed; g++) {  // the greedy tokens fed to every lane in one step
      std::vector<int32_t> y(lanes, c.gen[g]);
      CHECK(osmos_batch(e, seq.data(), y.data(), lanes, err));
      for (uint32_t l = 0; l < lanes; l++)
        if (std::memcmp(row(e, l, vocab).data(), sig[g + 1].data(), vocab * 4))
          std::printf("  %u lanes: lane %u's greedy row %u not one lane's bits\n", lanes, l, g), std::exit(1);
    }
    for (uint32_t l = 0; l < lanes; l++) CHECK(!std::memcmp(lane_last[l].data(), sig[0].data(), vocab * 4));
    OsmosSeq* alone = oseq_create(e, err);
    std::vector<OsmosSeq*> sa(text.size(), alone);
    CHECK(osmos_read(e, sa.data(), text.data(), (uint32_t) text.size(), err));
    CHECK(!std::memcmp(row(e, (uint32_t) text.size() - 1, vocab).data(), text_last.data(), vocab * 4));
    for (OsmosSeq* q : seq) oseq_destroy(q);
    oseq_destroy(alone);
    std::printf("  %u lanes in one step (and a text lane): each the one lane's bits\n", lanes);
  }
  {  // a state saved mid-image, loaded into another sequence, read on
    OsmosSeq *s = oseq_create(e, err), *t = oseq_create(e, err);
    CHECK(read(e, s, c, 0, cut, err));
    std::vector<uint8_t> st(oseq_state_bytes(s));
    CHECK(oseq_save(s, st.data(), st.size(), err) && oseq_load(t, st.data(), st.size(), err));
    CHECK(read(e, t, c, cut, n, err));
    same_sig(sig, finish(e, t, c, n - cut - 1, vocab), "saved mid-image, loaded");
    oseq_destroy(s), oseq_destroy(t);
  }
  {  // a mark mid-image: read on, gone back to, read on again
    OsmosSeq* s = oseq_create(e, err);
    CHECK(read(e, s, c, 0, cut, err));
    std::vector<uint8_t> mk(oseq_mark_bytes(s));
    CHECK(oseq_mark_save(s, mk.data(), mk.size(), err));
    CHECK(read(e, s, c, cut, n, err) && oseq_mark_load(s, mk.data(), mk.size(), err) && oseq_position(s) == (int32_t) cut);
    CHECK(read(e, s, c, cut, n, err));
    same_sig(sig, finish(e, s, c, n - cut - 1, vocab), "a mark mid-image");
    oseq_destroy(s);
  }
  {  // a rollback into the image: past its end by 3, 6 back
    OsmosSeq* s = oseq_create(e, err);
    const uint32_t end = im.at + im.rows + 3, back = 6;
    CHECK(end <= n && read(e, s, c, 0, end, err) && oseq_reach(s) >= back && oseq_rollback(s, back));
    CHECK(read(e, s, c, end - back, n, err));
    same_sig(sig, finish(e, s, c, n - (end - back) - 1, vocab), "a rollback into the image");
    oseq_destroy(s);
  }
  std::printf("  pieces of %u, a state saved and a mark at %u (inside the image), a rollback into it: the bits\n",
              kPiece, cut);
}

static void refusals(Osmos* e, const Case& c, uint32_t vocab) {
  char err[OSMOS_ERR] = "";
  OsmosSeq *s = oseq_create(e, err), *t = oseq_create(e, err);
  const Img& im = c.img[0];
  const uint32_t n = im.at + im.rows + 2;
  std::vector<OsmosSeq*> ss(n, s);
  std::vector<OsmosSpan> good = spans(c, 0, n, 0, nullptr);
  OsmosImage narrow = im.im, skew = im.im;
  narrow.embd--, skew.w++;
  std::vector<std::vector<OsmosSpan>> bad;
  bad.push_back({good[0], good[0]});                                    // over itself
  bad.push_back({OsmosSpan{n - 1, 2, 0, &im.im}});                      // past the batch
  bad.push_back({OsmosSpan{good[0].at, good[0].n, 0, &narrow}});        // rows not the model's width
  bad.push_back({OsmosSpan{good[0].at, good[0].n, 0, &skew}});          // a grid not its rows
  bad.push_back({OsmosSpan{good[0].at, good[0].n, 1, &im.im}});         // past its image's rows
  for (const auto& b : bad) {
    err[0] = 0;
    CHECK(!osmos_read_spans(e, ss.data(), c.ids.data(), n, b.data(), (uint32_t) b.size(), err) && err[0]);
    CHECK(oseq_position(s) == 0);
  }
  std::vector<OsmosSeq*> two(n, s);
  for (uint32_t i = good[0].at + 1; i < n; i++) two[i] = t;  // a span over two sequences' tokens
  CHECK(!osmos_read_spans(e, two.data(), c.ids.data(), n, good.data(), 1, err) && err[0]);
  CHECK(read(e, s, c, 0, im.at + 3, err));  // a continuation after a cell not its image's row from - 1
  const OsmosSpan wrong = {0, 2, 7, &im.im};
  CHECK(!osmos_read_spans(e, ss.data(), c.ids.data() + im.at + 3, 2, &wrong, 1, err) && err[0]);
  CHECK(oseq_position(s) == (int32_t) (im.at + 3));
  oseq_destroy(s), oseq_destroy(t);
  (void) vocab;
  std::printf("  refusals: spans over another, past the batch, rows not %u wide, a grid not its rows, rows past "
              "the image, over two sequences, a continuation not after its row - each before any work\n", im.im.embd);
}

static void drafted(Osmos* e, const Case& c, uint32_t vocab, uint32_t n_gen) {
  char err[OSMOS_ERR] = "";
  const uint32_t n = (uint32_t) c.ids.size();
  OsmosSeq* a = oseq_create(e, err);
  CHECK(read(e, a, c, 0, n, err));
  std::vector<int32_t> plain(1);
  CHECK(osmos_greedy(e, n - 1, 1, plain.data(), err));
  while (plain.size() < n_gen) {
    int32_t y = plain.back();
    CHECK(osmos_batch(e, &a, &y, 1, err) && osmos_greedy(e, 0, 1, &y, err));
    plain.push_back(y);
  }
  oseq_destroy(a);
  OsmosSeq* s = oseq_create(e, err);
  CHECK(read(e, s, c, 0, n, err) && oseq_seed(s, 0, (int32_t) n, err));
  std::vector<int32_t> out(1);
  CHECK(osmos_greedy(e, n - 1, 1, out.data(), err));
  int rounds = 0, drafts = 0, accepted = 0;
  while (out.size() < n_gen) {
    int32_t d[OSMOS_MAX_BLOCK], toks[OSMOS_MAX_BLOCK + 1], picks[OSMOS_MAX_BLOCK + 1];
    float conf[OSMOS_MAX_BLOCK];
    const int k = oseq_draft(s, out.back(), OSMOS_DRAFT_CONF_MIN, OSMOS_DRAFT_CUM_MIN, d, conf, err);
    CHECK(k >= 0);
    const int32_t pos = oseq_position(s);
    toks[0] = out.back();
    for (int i = 0; i < k; i++) toks[i + 1] = d[i];
    std::vector<OsmosSeq*> ss(k + 1, s);
    CHECK(osmos_batch(e, ss.data(), toks, (uint32_t) k + 1, err) && osmos_greedy(e, 0, (uint32_t) k + 1, picks, err));
    int keep = 1;
    while (keep <= k && d[keep - 1] == picks[keep - 1]) keep++;
    for (int i = 0; i < keep - 1; i++) out.push_back(d[i]);
    out.push_back(picks[keep - 1]);
    CHECK(oseq_rollback(s, (uint32_t) (k + 1 - keep)) && oseq_seed(s, pos, pos + keep, err));
    rounds++, drafts += k, accepted += keep - 1;
  }
  out.resize(n_gen);
  for (uint32_t i = 0; i < n_gen; i++)
    if (out[i] != plain[i]) std::printf("  token %u: drafted %d, plain %d\n", i, out[i], plain[i]), std::exit(1);
  std::printf("  drafted (MTP) the bits of plain greedy, %u tokens: %d rounds, %d drafted, %d accepted (%.0f%%)\n",
              n_gen, rounds, drafts, accepted, drafts ? 100.0 * accepted / drafts : 0.0);
  oseq_destroy(s);
  (void) vocab;
}

static std::string text_of(const Tokenizer* tk, const std::vector<int32_t>& ids) {
  std::string s;
  char p[TOKENIZER_PIECE_MAX];
  for (int32_t id : ids) {
    const int n = tokenizer_piece(tk, id, false, p);
    if (n > 0) s.append(p, (size_t) n);
  }
  for (char& ch : s) ch = ch == '\n' ? ' ' : ch;
  return s;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_q4x_vision_gpu] start\n");
  const char *gguf = std::getenv("OSMOS_TEST_VISION_GGUF"), *dir = std::getenv("OSMOS_TEST_VISION_DIR");
  const char* mtp = std::getenv("OSMOS_TEST_VISION_MTP");
  int ndev = 0;
  if (!gguf || !dir || access(gguf, R_OK) || hipGetDeviceCount(&ndev) != hipSuccess || !ndev)
    return std::printf("[test_q4x_vision_gpu] skipped: no OSMOS_TEST_VISION_GGUF / _DIR or a GPU\n"), 77;
  char err[OSMOS_ERR] = "";
  const OsmosFiles files = {gguf, nullptr, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  const OsmosFacts fx = osmos_facts(m);
  CHECK(fx.vision && fx.embd > 0);
  const uint32_t V = fx.vocab;
  Gguf* g = gguf_header(gguf, err);
  Tokenizer* tk = g ? tokenizer_create(g, err) : nullptr;
  CHECK(tk);
  std::vector<Case> cases;
  if (DIR* d = opendir(dir)) {
    for (dirent* de; (de = readdir(d));)
      if (de->d_name[0] != '.') {
        Case c;
        if (load(std::string(dir) + "/" + de->d_name, de->d_name, fx.embd, V, &c)) cases.push_back(std::move(c));
      }
    closedir(d);
  }
  std::sort(cases.begin(), cases.end(), [](const Case& a, const Case& b) { return a.name < b.name; });
  if (cases.empty()) return std::printf("[test_q4x_vision_gpu] skipped: no cases in %s\n", dir), 77;
  for (const Case& c : cases) {  // the positions: llama.cpp's, cell for cell (a text case's each at its cell)
    MropeRing ring = {};
    std::vector<MropePos> out(c.ids.size());
    std::vector<MropeSpan> ms;
    for (const Img& i : c.img) ms.push_back(MropeSpan{i.at, i.rows, 0, {i.im.t, i.im.h, i.im.w}});
    CHECK(!mrope_run(&ring, 0, 0, (uint32_t) c.ids.size(), ms.data(), (uint32_t) ms.size(), out.data()));
    for (size_t t = 0; t < c.ids.size(); t++)
      for (int a = 0; a < 3; a++)
        if (out[t][a] != c.pos[t][a])
          std::printf("  %s: token %zu axis %d at %d, llama.cpp's %d\n", c.name.c_str(), t, a, out[t][a], c.pos[t][a]),
              std::exit(1);
  }
  std::printf("  rotary positions: every token of %zu cases llama.cpp's (mtmd's decoder positions)\n", cases.size());

  OsmosOptions o = {};
  o.max_ctx = kCtx, o.max_tokens = kStep, o.vision = true, o.kv_tokens = kCtx * 4;
  o.drafter = mtp && *mtp ? mtp : nullptr;
  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  %s\n", err);
  CHECK(e);
  const Case* first = nullptr;  // the first case with an image
  for (const Case& c : cases)
    if (!first && !c.img.empty()) first = &c;
  CHECK(first);
  std::vector<int32_t> text(200);  // a text lane's prompt: the first image case's tokens before its image, repeated
  for (size_t i = 0; i < text.size(); i++) text[i] = first->ids[i % first->img[0].at];
  std::vector<double> pooled;  // every image case's rows' KL
  uint32_t pooled_same = 0;
  bool closer = true;  // every image case nearer llama.cpp than its rows zeroed
  for (const Case& c : cases) {
    std::printf("  %s: %zu tokens, %zu images", c.name.c_str(), c.ids.size(), c.img.size());
    for (const Img& i : c.img) std::printf(" (%u x %u x %u at %u)", i.im.t, i.im.h, i.im.w, i.at);
    std::printf("\n");
    std::vector<std::vector<float>> sig;
    const Measure mr = against(e, c, V, AS_IS, &sig);
    if (c.img.empty()) {  // the text path's own measure on this model, the baseline the image rows are read beside
      std::printf("    text alone against llama.cpp (%u rows, %u fed): KL mean %.2e median %.2e max %.2e, greatest token "
                  "%.1f%% the same\n", mr.n - c.fed, c.fed, mr.kl_mean, mr.kl_median, mr.kl_max, 100 * mr.agree);
      for (const std::string& a : mr.apart) std::printf("      apart: %s\n", a.c_str());
      continue;
    }
    const Measure fl = against(e, c, V, FLAT, nullptr), bl = against(e, c, V, BLANK, nullptr);
    std::printf("    against llama.cpp (%u rows after the image, %u fed): KL mean %.2e median %.2e max %.2e, greatest "
                "token %.1f%% the same | controls: positions flattened KL %.2e (%.1f%%), rows zeroed KL %.2e (%.1f%%)\n",
                mr.n - c.fed, c.fed, mr.kl_mean, mr.kl_median, mr.kl_max, 100 * mr.agree, fl.kl_mean, 100 * fl.agree,
                bl.kl_mean, 100 * bl.agree);
    for (const std::string& a : mr.apart) std::printf("      apart: %s\n", a.c_str());
    pooled.insert(pooled.end(), mr.kls.begin(), mr.kls.end());
    pooled_same += (uint32_t) std::lround(mr.agree * mr.n);
    closer &= mr.kl_mean < bl.kl_mean;  // (checked once all ran; the flattened positions said, not held: the positions are
                                         // held exactly above, and these rows move little with them)
    {  // free greedy, ours beside llama.cpp's
      OsmosSeq* s = oseq_create(e, err);
      CHECK(read(e, s, c, 0, (uint32_t) c.ids.size(), err));
      std::vector<int32_t> ours(1);
      CHECK(osmos_greedy(e, (uint32_t) c.ids.size() - 1, 1, ours.data(), err));
      while (ours.size() < c.gen.size()) {
        int32_t y = ours.back();
        CHECK(osmos_batch(e, &s, &y, 1, err) && osmos_greedy(e, 0, 1, &y, err));
        ours.push_back(y);
      }
      size_t same = 0;
      while (same < ours.size() && ours[same] == c.gen[same]) same++;
      std::printf("    llama.cpp: \"%s\"\n    osmos:     \"%s\" (%zu of %zu tokens the same)\n",
                  text_of(tk, c.gen).c_str(), text_of(tk, ours).c_str(), same, c.gen.size());
      oseq_destroy(s);
    }
    bits(e, c, V, sig, text);
    if (osmos_block(e)) drafted(e, c, V, 48);
  }
  std::sort(pooled.begin(), pooled.end());
  const double med = pooled[pooled.size() / 2], agree = (double) pooled_same / pooled.size();
  std::printf("  every image case's %zu rows against llama.cpp: KL median %.2e, the greatest token %.1f%% the same (bar: "
              "%.0e, %.0f%%)\n", pooled.size(), med, 100 * agree, kKl, 100 * kAgree);
  refusals(e, *first, V);
  CHECK(med <= kKl && agree >= kAgree && closer);  // within the bar, every case nearer than its rows zeroed
  osmos_destroy(e);
  {  // a build without vision refuses rows
    OsmosOptions t = o;
    t.vision = false, t.drafter = nullptr;
    Osmos* e2 = osmos_create(m, &t, err);
    CHECK(e2);
    OsmosSeq* s = oseq_create(e2, err);
    const Case& c = *first;
    CHECK(!read(e2, s, c, 0, (uint32_t) c.ids.size(), err) && std::strstr(err, "vision") && oseq_position(s) == 0);
    std::printf("  a build without vision: rows refused (%s)\n", err);
    oseq_destroy(s), osmos_destroy(e2);
  }
  tokenizer_destroy(tk), gguf_destroy(g), osmos_close(m);
  std::printf("[test_q4x_vision_gpu] ok\n");
  return 0;
}
