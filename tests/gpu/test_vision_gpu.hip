// the vision encoder whole (osmos/vision/vision.h) on a projector (OSMOS_TEST_VISION_MMPROJ: an mmproj-BF16.gguf; 77
// without it or a GPU): every byte it takes from HIP counted by its ledger (alloc_count.h) and given back at destroy;
// an image's rows the same bits every run and with taps or without; its grid smart_resize's; an image at the pixel cap
// taken; a refusal for WebP, a source past its bound, a cut file - never rows. with OSMOS_TEST_VISION_REF (a directory
// oracle/vision_ref.py wrote: ref.json, ref.patches.f32, ref.rows.f32 - transformers' F32 rows for those patches) the
// rows against them: the rows' mean and worst cosine, the relative rms.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "alloc_count.h"
#include "../png_writer.h"

extern "C" {
#include "osmos/mem/ledger.h"
#include "osmos/model/fnv.h"
#include "osmos/run/fit.h"
#include "osmos/vision/qwen3vl.h"
#include "osmos/vision/vision.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static Bytes picture(uint32_t w, uint32_t h) {
  std::vector<uint8_t> px((size_t) w * h * 3);
  for (uint32_t y = 0; y < h; y++)
    for (uint32_t x = 0; x < w; x++)
      for (uint32_t c = 0; c < 3; c++)
        px[((size_t) y * w + x) * 3 + c] = (uint8_t) ((x * (c + 1) + y * 3 + ((x / 17 + y / 11) % 2) * 90) & 255);
  return png(w, h, 3, px.data(), 1);
}

static uint64_t hash(const OsmosVisionEmbeds& e) {
  return fnv(e.rows, (uint64_t) e.n_tokens * e.n_embd * sizeof(float), FNV_SEED);
}

static std::vector<uint8_t> slurp(const std::string& path) {
  std::vector<uint8_t> b;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return b;
  std::fseek(f, 0, SEEK_END);
  b.resize((size_t) std::ftell(f));
  std::fseek(f, 0, SEEK_SET);
  if (std::fread(b.data(), 1, b.size(), f) != b.size()) b.clear();
  std::fclose(f);
  return b;
}

// rows against transformers' for the same patches (ref.json: {"gh": .., "gw": ..})
static void reference(OsmosVision* v, const char* dir) {
  const std::string d = dir;
  auto js = slurp(d + "/ref.json"), px = slurp(d + "/ref.patches.f32"), ref = slurp(d + "/ref.rows.f32");
  CHECK(!js.empty() && !px.empty() && !ref.empty());
  js.push_back(0);
  unsigned gh = 0, gw = 0;
  const char *a = std::strstr((const char*) js.data(), "\"gh\""), *b = std::strstr((const char*) js.data(), "\"gw\"");
  CHECK(a && b && std::sscanf(a, "\"gh\": %u", &gh) == 1 && std::sscanf(b, "\"gw\": %u", &gw) == 1);
  char err[OSMOS_ERR] = "";
  OsmosVisionEmbeds e = {};
  CHECK(osmos_vision_encode_patches(v, (const float*) px.data(), gh, gw, nullptr, &e, err));
  CHECK(ref.size() == (size_t) e.n_tokens * e.n_embd * sizeof(float));
  const float* r = (const float*) ref.data();
  double worst_cos = 1, sum_cos = 0, dd_all = 0, rr_all = 0;
  for (uint32_t t = 0; t < e.n_tokens; t++) {
    double dot = 0, gg = 0, rr = 0, dd = 0;
    for (uint32_t c = 0; c < e.n_embd; c++) {
      const double g = e.rows[(size_t) t * e.n_embd + c], w = r[(size_t) t * e.n_embd + c];
      dot += g * w, gg += g * g, rr += w * w, dd += (g - w) * (g - w);
    }
    const double cos = dot / std::sqrt(gg * rr);
    worst_cos = std::fmin(worst_cos, cos), sum_cos += cos, dd_all += dd, rr_all += rr;
  }
  const double mean_cos = sum_cos / e.n_tokens, rel = std::sqrt(dd_all / rr_all);
  std::printf("  transformers' rows (%ux%u patches, %u tokens): row cosine mean %.6f worst %.6f, relative rms %.2e\n",
              gh, gw, e.n_tokens, mean_cos, worst_cos, rel);
  // the bounds (DESIGN.md, "the vision encoder"): transformers' own BF16 run of this image is at 0.69 / 1.3e-1
  CHECK(mean_cos > 0.9999 && worst_cos > 0.995 && rel < 0.01);
  osmos_vision_embeds_free(&e);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_vision_gpu] start\n");
  int ndev = 0;
  const char* path = std::getenv("OSMOS_TEST_VISION_MMPROJ");
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev || !path)
    return std::printf("[test_vision_gpu] skipped: no GPU, or OSMOS_TEST_VISION_MMPROJ unset\n"), 77;
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(FIT_RAM_FREE, err);
  CHECK(l);
  const uint64_t base = alloc_count::held();
  const uint64_t cap = 1024ull * 32 * 32;  // 1,024 merged tokens
  OsmosVisionOpts o = {path, OSMOS_VISION_QWEN_MIN_PIXELS, cap, 1ull << 26};
  OsmosVision* v = osmos_vision_create(&o, l, err);
  if (!v) std::printf("  create: %s\n", err);
  CHECK(v);
  const uint64_t held = alloc_count::held() - base, taken = ledger_taken(l);
  std::printf("  create: %llu bytes from HIP, the ledger's count %llu\n", (unsigned long long) held,
              (unsigned long long) taken);
  if (held != taken) alloc_count::say(base);
  CHECK(held == taken);

  Bytes img = picture(300, 200);
  OsmosVisionEmbeds e1 = {}, e2 = {};
  CHECK(osmos_vision_encode(v, img.b, img.len, &e1, err) && osmos_vision_encode(v, img.b, img.len, &e2, err));
  uint32_t h = 0, w = 0;
  CHECK(qwen3vl_smart_resize(200, 300, 32, o.min_pixels, o.max_pixels, &h, &w, err));
  CHECK(e1.t == 1 && e1.h == h / 32 && e1.w == w / 32 && e1.n_tokens == e1.h * e1.w);
  CHECK(e1.n_embd == osmos_vision_n_embd(v) && hash(e1) == hash(e2));
  for (size_t i = 0; i < (size_t) e1.n_tokens * e1.n_embd; i++) CHECK(std::isfinite(e1.rows[i]));
  CHECK(alloc_count::held() - base == held);  // an encode allocates nothing
  std::printf("  300x200 png: %ux%u merged (%u rows of %u), twice the same bits, nothing allocated\n", e1.w, e1.h,
              e1.n_tokens, e1.n_embd);

  // taps or not, the same rows
  uint32_t patch, merge, ev;
  float mean[3], std_[3];
  osmos_vision_shape(v, &patch, &merge, &ev, mean, std_);
  const uint32_t gh = 2 * e1.h, gw = 2 * e1.w, n = gh * gw;
  std::vector<float> px((size_t) n * 3 * patch * patch), t0((size_t) n * ev), t1(t0.size()), t2(t0.size()),
      t3(t0.size());
  for (size_t i = 0; i < px.size(); i++) px[i] = std::sin(0.001f * (float) i);
  OsmosVisionTaps taps = {t0.data(), t1.data(), t2.data(), t3.data()};
  OsmosVisionEmbeds a = {}, b = {};
  CHECK(osmos_vision_encode_patches(v, px.data(), gh, gw, &taps, &a, err));
  CHECK(osmos_vision_encode_patches(v, px.data(), gh, gw, nullptr, &b, err) && hash(a) == hash(b));
  CHECK(std::memcmp(t0.data(), t1.data(), t0.size() * 4) && std::memcmp(t2.data(), t3.data(), t0.size() * 4));
  osmos_vision_embeds_free(&a), osmos_vision_embeds_free(&b);
  std::printf("  taps: each stage copied out, the rows the same bits with them or without\n");

  // at the cap: a large picture resized to its pixels at most
  Bytes big = picture(2000, 1500);
  OsmosVisionEmbeds c = {};
  CHECK(osmos_vision_encode(v, big.b, big.len, &c, err));
  CHECK((uint64_t) c.n_tokens * 32 * 32 <= cap && c.n_tokens > 900);
  std::printf("  2000x1500 png at a %llu-pixel cap: %ux%u merged, %u rows\n", (unsigned long long) cap, c.w, c.h,
              c.n_tokens);
  osmos_vision_embeds_free(&c);
  free(big.b);

  // refusals: no rows
  OsmosVisionEmbeds r = {};
  err[0] = 0;
  CHECK(!osmos_vision_encode(v, (const uint8_t*) "RIFF\0\0\0\0WEBPVP8 ", 16, &r, err) && std::strstr(err, "webp") &&
        !r.rows);
  Bytes huge = png(10000, 8000, 3, nullptr, 0);
  err[0] = 0;
  CHECK(!osmos_vision_encode(v, huge.b, huge.len, &r, err) && std::strstr(err, "past the") && !r.rows);
  err[0] = 0;
  CHECK(!osmos_vision_encode(v, img.b, img.len / 2, &r, err) && err[0] && !r.rows);
  err[0] = 0;
  CHECK(!osmos_vision_encode_patches(v, px.data(), 3, 4, nullptr, &r, err) && !r.rows);
  free(huge.b);
  std::printf("  refused: WebP by name, an 80M-pixel header unread, half a file, an odd patch grid\n");

  // smart_resize past max_pixels (64 tokens: min_pixels = max_pixels, its ceil rounding 330x200 up to 352x224, 308
  // patches against 256): refused before a patch is written into the scratch sized for 256 - an image that fits still
  // read. a second encoder, its ledger's own and given back
  {
    OsmosVisionOpts so = {path, OSMOS_VISION_QWEN_MIN_PIXELS, OSMOS_VISION_QWEN_MIN_PIXELS, 1ull << 26};
    OsmosVision* sv = osmos_vision_create(&so, l, err);
    CHECK(sv);
    uint32_t sh = 0, sw = 0;
    CHECK(qwen3vl_smart_resize(200, 330, 32, so.min_pixels, so.max_pixels, &sh, &sw, err) &&
          (uint64_t) sh * sw > so.max_pixels);
    Bytes over = picture(330, 200), fits = picture(256, 256);
    OsmosVisionEmbeds s1 = {};
    err[0] = 0;
    CHECK(!osmos_vision_encode(sv, over.b, over.len, &s1, err) && std::strstr(err, "resized to") && !s1.rows);
    CHECK(osmos_vision_encode(sv, fits.b, fits.len, &s1, err) && s1.n_tokens == 64);
    osmos_vision_embeds_free(&s1);
    free(over.b), free(fits.b);
    osmos_vision_destroy(sv);
    std::printf("  64 tokens: a 330x200 png resized past max_pixels (%ux%u) refused before its patches, 256x256 read\n",
                sw, sh);
  }

  const char* ref = std::getenv("OSMOS_TEST_VISION_REF");
  if (ref) reference(v, ref);
  osmos_vision_embeds_free(&e1), osmos_vision_embeds_free(&e2);
  free(img.b);
  osmos_vision_destroy(v);
  CHECK(ledger_taken(l) == 0 && alloc_count::held() == base);
  ledger_destroy(l);
  std::printf("  destroy: the ledger and HIP back to where they were\n");
  std::printf("[test_vision_gpu] ok\n");
  return 0;
}
