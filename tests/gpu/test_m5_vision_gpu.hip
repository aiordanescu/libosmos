// Live 30-layer Pixtral Vision encoder parity & 0-ULP determinism test against m5_vision_golden.bin
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/mem/ledger.h"
#include "osmos/vision/image.h"
#include "osmos/vision/mmproj.h"
#include "osmos/vision/pixtral.h"
#include "osmos/vision/qwen3vl.h"
#include "osmos/vision/vision.h"
#include "../../src/vision/hip_vision_impl.h"
}

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

static double cosine(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; i++) {
    dot += (double) a[i] * b[i];
    na += (double) a[i] * a[i];
    nb += (double) b[i] * b[i];
  }
  return dot / (sqrt(na) * sqrt(nb) + 1e-30);
}

static void test_pixtral_resize() {
  char err[OSMOS_ERR] = "";
  uint32_t h = 0, w = 0;
  // Exact 56x84 (multiples of 28, <= 1540) -> unchanged
  CHECK(pixtral_resize(56, 84, 28, 1540, 1540ull * 1540ull, &h, &w, err));
  CHECK(h == 56 && w == 84);
  // Non-multiple 100x200 -> ceiled to 112x224
  CHECK(pixtral_resize(100, 200, 28, 1540, 1540ull * 1540ull, &h, &w, err));
  CHECK(h == 112 && w == 224);
  // Oversize 3080x1540 -> downscaled to 1540x770 -> ceiled to 1540x784
  CHECK(pixtral_resize(3080, 1540, 28, 1540, 1540ull * 1540ull, &h, &w, err));
  CHECK(h == 1540 && w == 784);
  // Tight max_pixels budget respected
  CHECK(pixtral_resize(1540, 1540, 28, 1540, 560ull * 560ull, &h, &w, err));
  CHECK((uint64_t) h * w <= 560ull * 560ull && h % 28 == 0 && w % 28 == 0);
  printf("PASS pixtral_resize\n");
}

int main() {
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) return 77;
  test_pixtral_resize();

  const char* mm_path = getenv("OSMOS_M5_MMPROJ");
  if (!mm_path) mm_path = "/home/sirg/Models/nemochonk-nano-95b-gguf/mmproj-m5-nano-bf16.gguf";
  const char* gold_path = getenv("OSMOS_M5_VISION_GOLDEN");
  if (!gold_path) gold_path = "/home/sirg/Models/nemochonk-nano-95b-gguf/m5_vision_golden.bin";

  FILE* gf = fopen(gold_path, "rb");
  if (!gf) {
    printf("SKIP: vision golden %s not present\n", gold_path);
    return 77;
  }
  char magic[4];
  uint32_t hdr[5];
  CHECK(fread(magic, 1, 4, gf) == 4 && memcmp(magic, "M5VG", 4) == 0);
  CHECK(fread(hdr, 4, 5, gf) == 5 && hdr[0] == 1u);
  const uint32_t H = hdr[1], W = hdr[2], N = hdr[3], D = hdr[4];
  std::vector<uint8_t> rgb((size_t) H * W * 3);
  std::vector<float> gold((size_t) N * D);
  CHECK(fread(rgb.data(), 1, rgb.size(), gf) == rgb.size());
  CHECK(fread(gold.data(), 4, gold.size(), gf) == gold.size());
  fclose(gf);

  FILE* mf = fopen(mm_path, "rb");
  if (!mf) {
    printf("SKIP: mmproj %s not present\n", mm_path);
    return 77;
  }
  fclose(mf);

  char err[OSMOS_ERR] = "";
  OsmosLedger* ledger = ledger_create(16ull << 30, err);
  CHECK(ledger != nullptr);

  OsmosVisionOpts opts = {};
  opts.mmproj = mm_path;
  opts.min_pixels = 28ull * 28ull;
  opts.max_pixels = 1540ull * 1540ull;
  opts.max_source_pixels = 8192ull * 8192ull;
  opts.lazy = false;
  OsmosVision* v = osmos_vision_create(&opts, ledger, err);
  if (!v) {
    fprintf(stderr, "osmos_vision_create failed: %s\n", err);
    return 1;
  }
  CHECK(osmos_vision_loaded(v));
  CHECK(osmos_vision_n_embd(v) == D);
  const uint64_t expected_b = osmos_vision_bytes(v);
  const uint64_t taken_b = ledger_taken(ledger);
  printf("Loaded Pixtral 30L: expected=%.2f GiB, ledger=%.2f GiB\n",
         (double) expected_b / (1024.0 * 1024.0 * 1024.0), (double) taken_b / (1024.0 * 1024.0 * 1024.0));
  CHECK(taken_b == expected_b);

  uint32_t patch = 0, merge = 0, ev = 0;
  float mean[3], stdv[3];
  osmos_vision_shape(v, &patch, &merge, &ev, mean, stdv);
  CHECK(patch == 14 && merge == 2 && ev == 2048);

  // Extract patches directly from golden RGB (no JPEG/PNG loss) and encode TWICE for 0-ULP check!
  VisionImage* im = vision_image_create(W, H, rgb.data(), err);
  CHECK(im != nullptr);
  const uint32_t gh = H / patch, gw = W / patch;
  std::vector<float> patches((size_t) gh * gw * 3u * patch * patch);
  CHECK(qwen3vl_patches(im, patch, merge, mean, stdv, patches.data(), err));

  OsmosVisionEmbeds e1 = {}, e2 = {};
  CHECK(osmos_vision_encode_patches(v, patches.data(), gh, gw, nullptr, &e1, err));
  CHECK(osmos_vision_encode_patches(v, patches.data(), gh, gw, nullptr, &e2, err));
  CHECK(e1.n_tokens == N && e1.n_embd == D && e1.t == 1 && e1.h == gh / merge && e1.w == gw / merge + 1);
  CHECK(memcmp(e1.rows, e2.rows, (size_t) N * D * sizeof(float)) == 0);

  double c = cosine(e1.rows, gold.data(), (size_t) N * D);
  float ma = 0.0f;
  for (size_t i = 0; i < (size_t) N * D; i++) ma = fmaxf(ma, fabsf(e1.rows[i] - gold[i]));
  // Check img_break (row 3) and img_end (row 7) individually (must be exact!)
  double c_brk = cosine(e1.rows + 3 * D, gold.data() + 3 * D, D);
  double c_end = cosine(e1.rows + 7 * D, gold.data() + 7 * D, D);
  printf("Pixtral 30L vs golden (%ux%u -> %u rows): cos=%.6f max_abs=%.5f img_break_cos=%.6f img_end_cos=%.6f\n",
         H, W, N, c, ma, c_brk, c_end);
  CHECK(c > 0.9999 && ma < 5e-3f && c_brk > 0.999999 && c_end > 0.999999);

  osmos_vision_embeds_free(&e2);
  osmos_vision_embeds_free(&e1);
  vision_image_destroy(im);

  // Issue #150 regression: real PNGs whose Pixtral Layer 29 SwiGLU exceeds f16 max (65504) must encode cleanly,
  // deterministically (0-ULP across repeats and multi-image sequences), and allocate 0 extra GPU bytes. The chart is a
  // frozen copy (docs/charts is regenerated each release, and a new one may not overflow); the last layer's row_scale
  // is checked to have scaled a token, so the test cannot pass without the scaled path running
  const char* chart_path = "tests/fixtures/vision_pixtral_l29_overflow.png";
  FILE* cf = fopen(chart_path, "rb");
  CHECK(cf != nullptr);
  {
    fseek(cf, 0, SEEK_END);
    const long clen = ftell(cf);
    fseek(cf, 0, SEEK_SET);
    std::vector<uint8_t> cbytes((size_t) clen);
    CHECK(clen > 0 && fread(cbytes.data(), 1, cbytes.size(), cf) == cbytes.size());
    fclose(cf);

    // Match default osmos-serve 1024-token Pixtral cap (802,816 px) where 1200x900 chart hits L29 SwiGLU > 65504
    VisionImage* cim = vision_image_decode(cbytes.data(), cbytes.size(), 1ull << 26, err);
    CHECK(cim != nullptr);
    VisionImage* r1200 = vision_image_resize(cim, 1200, 900, err);
    CHECK(r1200 != nullptr);
    uint32_t rh = 0, rw = 0;
    CHECK(pixtral_resize(r1200->height, r1200->width, patch * merge, 1540, 1024ull * 28ull * 28ull, &rh, &rw, err));
    VisionImage* sized = vision_image_resize(r1200, rw, rh, err);
    CHECK(sized != nullptr);
    const uint32_t cgh = rh / patch, cgw = rw / patch;
    std::vector<float> cpx((size_t) cgh * cgw * 3u * patch * patch);
    CHECK(qwen3vl_patches(sized, patch, merge, mean, stdv, cpx.data(), err));

    OsmosVisionEmbeds ce1 = {}, ce2 = {}, ce3 = {}, orig1 = {}, orig2 = {};
    if (!osmos_vision_encode_patches(v, cpx.data(), cgh, cgw, nullptr, &ce1, err)) {
      fprintf(stderr, "FAIL Issue #150 overflowing chart encode: %s\n", err);
      return 1;
    }
    for (size_t i = 0; i < (size_t) ce1.n_tokens * ce1.n_embd; i++) CHECK(std::isfinite(ce1.rows[i]));
    {
      // the last block (layer 29) left its per-token scales in row_scale: one past 1.0 means a token went past f16's
      // range and the scaled path carried it; every scale a power of two, at least 1.0
      std::vector<float> scales((size_t) cgh * cgw);
      CHECK(v->row_scale && hipMemcpy(scales.data(), v->row_scale, scales.size() * sizeof(float),
                                      hipMemcpyDeviceToHost) == hipSuccess);
      uint32_t scaled = 0;
      for (const float sc : scales) {
        int ex = 0;
        CHECK(sc >= 1.0f && std::frexp(sc, &ex) == 0.5f);
        scaled += sc > 1.0f;
      }
      CHECK(scaled > 0);
      printf("  layer 29: %u of %zu tokens scaled past f16's range\n", scaled, scales.size());
    }
    // Interleave a different full-resolution PNG encode, then repeat both -> must remain 0-ULP bit-identical
    CHECK(osmos_vision_encode(v, cbytes.data(), cbytes.size(), &orig1, err));
    CHECK(osmos_vision_encode_patches(v, cpx.data(), cgh, cgw, nullptr, &ce2, err));
    CHECK(osmos_vision_encode(v, cbytes.data(), cbytes.size(), &orig2, err));
    CHECK(osmos_vision_encode_patches(v, cpx.data(), cgh, cgw, nullptr, &ce3, err));
    CHECK(ce1.n_tokens == ce2.n_tokens && ce1.n_tokens == ce3.n_tokens);
    CHECK(memcmp(ce1.rows, ce2.rows, (size_t) ce1.n_tokens * ce1.n_embd * sizeof(float)) == 0);
    CHECK(memcmp(ce1.rows, ce3.rows, (size_t) ce1.n_tokens * ce1.n_embd * sizeof(float)) == 0);
    CHECK(orig1.n_tokens == orig2.n_tokens &&
          memcmp(orig1.rows, orig2.rows, (size_t) orig1.n_tokens * orig1.n_embd * sizeof(float)) == 0);
    CHECK(ledger_taken(ledger) == expected_b);
    printf("PASS Issue #150 multi-image & L29 SwiGLU>65504 regression (%ux%u -> %u tokens, 0-ULP)\n", rw, rh,
           ce1.n_tokens);

    osmos_vision_embeds_free(&ce3);
    osmos_vision_embeds_free(&ce2);
    osmos_vision_embeds_free(&ce1);
    osmos_vision_embeds_free(&orig2);
    osmos_vision_embeds_free(&orig1);
    vision_image_destroy(sized);
    vision_image_destroy(r1200);
    vision_image_destroy(cim);
  }

  osmos_vision_destroy(v);
  CHECK(ledger_taken(ledger) == 0);
  ledger_destroy(ledger);
  printf("ALL PIXTRAL 30L VISION TESTS PASSED (0-ULP deterministic, exact ledger)!\n");
  return 0;
}
