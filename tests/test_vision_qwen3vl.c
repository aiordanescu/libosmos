/* the Qwen-VL processor's host side (osmos/vision/qwen3vl.h) against transformers' own (oracle/vision_fixtures.py:
   transformers 5.27, torch 2.15): smart_resize's sizes, the patches' order and values, the learned position table's
   bilinear taps (their bits), the rotary's inverse frequencies (bits) and angles */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/fnv.h"
#include "osmos/vision/qwen3vl.h"

static const struct
{
  uint32_t h, w;
  uint64_t lo, hi;
  uint32_t want_h, want_w; /* 0, 0: transformers refuses (aspect) or returns a side of 0 */
} kResize[] = {
    {480, 640, 65536ull, 16777216ull, 480, 640},    {17, 9000, 65536ull, 16777216ull, 0, 0},
    {50, 9000, 65536ull, 16777216ull, 64, 8992},    {1080, 1920, 65536ull, 16777216ull, 1088, 1920},
    {4000, 3000, 65536ull, 16777216ull, 4000, 3008}, {5000, 5000, 65536ull, 16777216ull, 4096, 4096},
    {48, 80, 65536ull, 16777216ull, 224, 352},      {720, 1280, 65536ull, 1048576ull, 704, 1280},
    {2160, 3840, 65536ull, 4194304ull, 1536, 2720}, {1, 1, 65536ull, 16777216ull, 256, 256},
    {16, 48, 0ull, 16777216ull, 0, 0},              {240, 400, 65536ull, 16777216ull, 256, 384},
    {300, 302, 1024ull, 102400ull, 288, 288},
};

static const struct
{
  uint32_t gh, gw;
  uint64_t idx, wt;
} kTaps[] = {
    {2, 2, 0x760d4d145ae7c703ull, 0x622c682e819f3203ull},   {2, 4, 0x3864ea6aac7da683ull, 0x59e96828efe3bc9bull},
    {6, 10, 0x9dd81e76edab2d11ull, 0x5cdd685492be9efaull},  {10, 6, 0x27d97ba9bd22bbdbull, 0x811d7d35cf951a6aull},
    {48, 48, 0x0087b7e881c97707ull, 0x14f32f842035a383ull}, {64, 32, 0xe4fad00e9d57941full, 0x366427e282f9ed66ull},
    {2, 96, 0x8af7a91e82d0ec43ull, 0xe930588f7e02d70full},
};

static const uint32_t kInvFreq[18] = {
    0x3f800000u, 0x3f1977ccu, 0x3eb800d6u, 0x3e5c9d35u, 0x3e044133u, 0x3d9e91b6u, 0x3d3e1e95u, 0x3ce3f280u, 0x3c88a69bu,
    0x3c23d70au, 0x3bc47060u, 0x3b6b8631u, 0x3b0d3169u, 0x3aa94938u, 0x3a4af7f3u, 0x39f35a5cu, 0x3991e2e1u, 0x392ee9bfu,
};

static const struct
{
  uint32_t p, j, cos_bits, sin_bits;
} kAngles[] = {
    {1, 0, 0x3f0a5141u, 0x3f576aa4u},  {1, 5, 0x3f7f3ba9u, 0x3d9e692au},  {1, 17, 0x3f800000u, 0x392ee9bfu},
    {7, 0, 0x3f40ffbdu, 0x3f283046u},  {7, 5, 0x3f5b4fd2u, 0x3f040de6u},  {7, 17, 0x3f7ffff5u, 0x3a990c85u},
    {63, 0, 0x3f7c63b8u, 0x3e2b5f4bu}, {63, 5, 0x3e28abb3u, 0xbf7c80d4u}, {63, 17, 0x3f7ffc62u, 0x3c2c2d48u},
    {255, 0, 0xbf5cbfeeu, 0xbf01a2e2u}, {255, 5, 0x3f204cadu, 0x3f47998au}, {255, 17, 0x3f7fc4b8u, 0x3d2e2d62u},
};

static float bits(uint32_t b)
{
  float f;
  memcpy(&f, &b, 4);
  return f;
}

static void smart_resize(void)
{
  for (size_t i = 0; i < sizeof kResize / sizeof *kResize; i++)
  {
    uint32_t h = 0, w = 0;
    char err[OSMOS_ERR] = "";
    const bool ok = qwen3vl_smart_resize(kResize[i].h, kResize[i].w, 32, kResize[i].lo, kResize[i].hi, &h, &w, err);
    if (!kResize[i].want_h)
    {
      assert(!ok && err[0]);
      continue;
    }
    if (!ok || h != kResize[i].want_h || w != kResize[i].want_w)
    {
      printf("  %ux%u: %ux%u, transformers' %ux%u (%s)\n", kResize[i].w, kResize[i].h, w, h, kResize[i].want_w,
             kResize[i].want_h, err);
      assert(0);
    }
  }
  char err[OSMOS_ERR] = "";
  uint32_t h, w;
  assert(!qwen3vl_smart_resize(0, 10, 32, 0, 1000000, &h, &w, err) && strstr(err, "smart_resize"));
  err[0] = 0;
  assert(!qwen3vl_smart_resize(64, 64, 32, 0, 0, &h, &w, err) && err[0]); /* max_pixels == 0 must fail closed */
  err[0] = 0;
  assert(!qwen3vl_smart_resize(17, 9000, 32, 65536, 16777216, &h, &w, err) && strstr(err, "aspect"));
  /* Tight min==max upscale & thin-aspect floor clamp must never overshoot max_pixels */
  assert(qwen3vl_smart_resize(48, 80, 32, 65536, 65536, &h, &w, err) && (uint64_t)h * w <= 65536 && h % 32 == 0 &&
         w % 32 == 0);
  assert(qwen3vl_smart_resize(100, 10000, 32, 65536, 65536, &h, &w, err) && (uint64_t)h * w <= 65536 && h % 32 == 0 &&
         w % 32 == 0);
  printf("  smart_resize: %zu sizes transformers' (an aspect past 200 and a side of 0 refused)\n",
         sizeof kResize / sizeof *kResize);
}

/* a patch row's values come from its own pixels, in (channel, row, column) order, normalized as the processor does */
static void patches(void)
{
  const uint32_t W = 96, H = 64, P = 16, M = 2;
  char err[OSMOS_ERR] = "";
  VisionImage *im = vision_image_create(W, H, NULL, err);
  assert(im);
  for (uint32_t i = 0; i < W * H * 3; i++)
    im->rgb[i] = (uint8_t)((i * 31 + 7) & 255);
  const float mean[3] = {0.5f, 0.5f, 0.5f}, std[3] = {0.5f, 0.5f, 0.5f};
  const uint32_t gw = W / P, gh = H / P, k = 3 * P * P;
  float *out = malloc((size_t)gh * gw * k * sizeof(float));
  assert(out && qwen3vl_patches(im, P, M, mean, std, out, err));
  for (uint32_t i = 0; i < gh * gw; i++)
  {
    uint32_t r, c;
    qwen3vl_patch_at(i, gw, M, &r, &c);
    if (i < 4) /* the first merged block: patches (0,0) (0,1) (1,0) (1,1) */
      assert(r == i / 2 && c == i % 2);
    for (uint32_t ch = 0; ch < 3; ch++)
      for (uint32_t py = 0; py < P; py++)
        for (uint32_t px = 0; px < P; px++)
        {
          const uint8_t p = im->rgb[((r * P + py) * W + c * P + px) * 3 + ch];
          assert(out[(uint64_t)i * k + (ch * P + py) * P + px] == ((float)p - 127.5f) / 127.5f);
        }
  }
  uint32_t r, c;
  qwen3vl_patch_at(4, gw, M, &r, &c);
  assert(r == 0 && c == 2);
  qwen3vl_patch_at(gw * 2, gw, M, &r, &c); /* the second row of blocks' first */
  assert(r == 2 && c == 0);
  VisionImage *odd = vision_image_create(40, 32, NULL, err);
  assert(odd && !qwen3vl_patches(odd, P, M, mean, std, out, err) && strstr(err, "whole"));
  vision_image_destroy(odd);
  /* NULL out / mean / std must fail closed instead of dereferencing NULL */
  assert(!qwen3vl_patches(im, P, M, mean, std, NULL, err));
  assert(!qwen3vl_patches(im, P, M, NULL, std, out, err));
  assert(!qwen3vl_patches(im, P, M, mean, NULL, out, err));
  free(out);
  vision_image_destroy(im);
  printf("  patches: the merger's order, (channel, row, column), (p - 127.5) / 127.5\n");
}

static void taps(void)
{
  for (size_t i = 0; i < sizeof kTaps / sizeof *kTaps; i++)
  {
    const uint32_t n = kTaps[i].gh * kTaps[i].gw;
    int32_t *idx = malloc(n * 4 * sizeof *idx);
    float *wt = malloc(n * 4 * sizeof *wt);
    assert(idx && wt);
    qwen3vl_pos_taps(kTaps[i].gh, kTaps[i].gw, 2, 48, idx, wt);
    const uint64_t hi = fnv(idx, n * 4 * sizeof *idx, FNV_SEED), hw = fnv(wt, n * 4 * sizeof *wt, FNV_SEED);
    if (hi != kTaps[i].idx || hw != kTaps[i].wt)
    {
      printf("  taps %ux%u: indices %s, weights %s transformers'\n", kTaps[i].gh, kTaps[i].gw,
             hi == kTaps[i].idx ? "are" : "are not", hw == kTaps[i].wt ? "are" : "are not");
      assert(0);
    }
    free(idx), free(wt);
  }
  printf("  position taps: %zu grids, transformers' indices and weights bit for bit\n", sizeof kTaps / sizeof *kTaps);
}

static void rope(void)
{
  enum
  {
    kPos = 256,
    kQ = 18
  };
  static float c[kPos * kQ], s[kPos * kQ];
  qwen3vl_rope_tables(72, 10000.0f, kPos, c, s);
  for (uint32_t j = 0; j < kQ; j++)
  {
    const float f = qwen3vl_inv_freq(72, 10000.0f, j);
    uint32_t b;
    memcpy(&b, &f, 4);
    if (b != kInvFreq[j])
      printf("  inverse frequency %u: 0x%08x, torch's 0x%08x\n", j, b, kInvFreq[j]), assert(0);
  }
  int exact = 0;
  for (size_t i = 0; i < sizeof kAngles / sizeof *kAngles; i++)
  {
    const float gc = c[kAngles[i].p * kQ + kAngles[i].j], gs = s[kAngles[i].p * kQ + kAngles[i].j];
    assert(fabsf(gc - bits(kAngles[i].cos_bits)) <= 2e-7f && fabsf(gs - bits(kAngles[i].sin_bits)) <= 2e-7f);
    uint32_t bc, bs;
    memcpy(&bc, &gc, 4), memcpy(&bs, &gs, 4);
    exact += bc == kAngles[i].cos_bits && bs == kAngles[i].sin_bits;
  }
  printf("  rotary: torch's inverse frequencies; %d of %zu angles' cos and sin torch's bits, all within 2e-7\n", exact,
         sizeof kAngles / sizeof *kAngles);
}

int main(void)
{
  printf("[test_vision_qwen3vl] start\n");
  smart_resize();
  patches();
  taps();
  rope();
  printf("[test_vision_qwen3vl] ok\n");
  return 0;
}
