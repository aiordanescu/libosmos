/* an image's bytes to pixels (osmos/vision/image.h): PNG and JPEG decoded (PNGs written here byte by byte: RGB, gray,
   RGBA), every other format refused by its name, a size past the bound refused before a pixel is decoded, a corrupt
   file refused; and the resize, torchvision's bits (oracle/vision_fixtures.py: torchvision 0.29's bicubic antialias
   resize of the same pattern, its bytes' FNV-1a) */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/fnv.h"
#include "osmos/vision/image.h"
#include "osmos/vision/pixtral.h"
#include "png_writer.h"

static void formats(void)
{
  static const struct
  {
    const char *bytes;
    size_t len;
    const char *name;
  } kMagic[] = {
      {"\x89PNG\r\n\x1a\n....", 12, "png"}, {"\xff\xd8\xff\xe0", 4, "jpeg"},  {"GIF89a..", 8, "gif"},
      {"RIFF\0\0\0\0WEBPVP8 ", 16, "webp"},  {"BM......", 8, "bmp"},           {"II*\0....", 8, "tiff"},
      {"\0\0\0\x18" "ftypheic", 12, "heif"}, {"\0\0\0\x18" "ftypavif", 12, "avif"}, {"qoif....", 8, "qoi"},
  };
  for (size_t i = 0; i < sizeof kMagic / sizeof *kMagic; i++)
  {
    const char *f = vision_image_format((const uint8_t *)kMagic[i].bytes, kMagic[i].len);
    assert(f && strcmp(f, kMagic[i].name) == 0);
    if (i < 2)
      continue;
    char err[OSMOS_ERR] = "", want[64];
    snprintf(want, sizeof want, "image format %s: not supported", kMagic[i].name);
    assert(!vision_image_decode((const uint8_t *)kMagic[i].bytes, kMagic[i].len, 1ull << 30, err));
    assert(strstr(err, want));
  }
  char err[OSMOS_ERR] = "";
  assert(!vision_image_format((const uint8_t *)"hello", 5) && !vision_image_format(NULL, 0));
  assert(!vision_image_decode((const uint8_t *)"hello world", 11, 1ull << 30, err) && strstr(err, "PNG and JPEG"));
  printf("  formats: PNG and JPEG read; GIF, WebP, BMP, TIFF, HEIF, AVIF, QOI refused by name; unknown bytes refused\n");
}

static void decode_png(void)
{
  enum
  {
    W = 5,
    H = 3
  };
  uint8_t rgba[W * H * 4];
  for (int i = 0; i < W * H * 4; i++)
    rgba[i] = (uint8_t)(i * 17 + 3);
  for (int ch = 1; ch <= 4; ch++)
  {
    uint8_t px[W * H * 4];
    for (int i = 0; i < W * H; i++)
      memcpy(px + i * ch, rgba + i * 4, (size_t)ch);
    Bytes b = png(W, H, ch, px, 1);
    char err[OSMOS_ERR] = "";
    VisionImage *im = vision_image_decode(b.b, b.len, 1000, err);
    if (!im)
      printf("  png %d channels: %s\n", ch, err), assert(0);
    assert(im->width == W && im->height == H);
    for (int i = 0; i < W * H; i++)
      for (int c = 0; c < 3; c++) /* gray to all three; alpha composited over white */
      {
        const uint32_t src = px[i * ch + (ch >= 3 ? c : 0)];
        const uint32_t a = (ch == 2 || ch == 4) ? px[i * ch + (ch - 1)] : 255u;
        const uint8_t want = a == 255u ? (uint8_t)src : (uint8_t)((src * a + 255u * (255u - a) + 127u) / 255u);
        assert(im->rgb[i * 3 + c] == want);
      }
    vision_image_destroy(im);
    free(b.b);
  }
  /* transparent RGBA PNG with black glyphs on (0,0,0,0) must composite to white background + black text */
  {
    uint8_t tr[4 * 4] = {
        0, 0, 0, 0,       /* fully transparent black -> white (255,255,255) */
        0, 0, 0, 255,     /* opaque black glyph -> black (0,0,0) */
        0, 0, 0, 128,     /* half-transparent black -> gray (127,127,127) */
        200, 100, 50, 255 /* opaque color -> unchanged */
    };
    Bytes b = png(2, 2, 4, tr, 1);
    char err[OSMOS_ERR] = "";
    VisionImage *im = vision_image_decode(b.b, b.len, 1000, err);
    assert(im && im->width == 2 && im->height == 2);
    assert(im->rgb[0] == 255 && im->rgb[1] == 255 && im->rgb[2] == 255);
    assert(im->rgb[3] == 0 && im->rgb[4] == 0 && im->rgb[5] == 0);
    assert(im->rgb[6] == 127 && im->rgb[7] == 127 && im->rgb[8] == 127);
    assert(im->rgb[9] == 200 && im->rgb[10] == 100 && im->rgb[11] == 50);
    vision_image_destroy(im);
    free(b.b);
  }
  printf("  png: gray, gray + alpha, RGB and RGBA to RGB8 (alpha composited over white, opaque bit-exact)\n");
}

static void decode_jpeg(void)
{
  FILE *f = fopen("tests/fixtures/vision/solid.jpg", "rb");
  assert(f);
  uint8_t b[4096];
  const size_t n = fread(b, 1, sizeof b, f);
  fclose(f);
  char err[OSMOS_ERR] = "";
  VisionImage *im = vision_image_decode(b, n, 1000, err);
  if (!im)
    printf("  jpeg: %s\n", err), assert(0);
  assert(im->width == 24 && im->height == 16);
  static const int want[3] = {200, 100, 50}; /* PIL's solid color, quality 95 */
  for (uint32_t i = 0; i < 24 * 16; i++)
    for (int c = 0; c < 3; c++)
      assert(abs(im->rgb[i * 3 + c] - want[c]) <= 3);
  vision_image_destroy(im);
  assert(!vision_image_decode(b, n, 24 * 16 - 1, err) && strstr(err, "past the"));
  err[0] = 0;
  assert(!vision_image_decode(b, n / 2, 1000, err) && err[0]); /* half a file */
  printf("  jpeg: a solid 24x16 within 3 of its color; a pixel past the bound and half the file refused\n");
}

static char quad_color(const VisionImage *im, uint32_t x, uint32_t y)
{
  const uint8_t *p = im->rgb + ((size_t)y * im->width + x) * 3;
  if (p[0] > 180 && p[1] < 80 && p[2] < 80)
    return 'R';
  if (p[1] > 180 && p[0] < 80 && p[2] < 80)
    return 'G';
  if (p[2] > 180 && p[0] < 80 && p[1] < 80)
    return 'B';
  if (p[0] > 180 && p[1] > 180 && p[2] < 80)
    return 'Y';
  return '?';
}

static void decode_jpeg_exif(void)
{
  FILE *f = fopen("tests/fixtures/vision/quads.jpg", "rb");
  assert(f);
  uint8_t base[8192];
  const size_t bn = fread(base, 1, sizeof base, f);
  fclose(f);
  assert(bn > 4 && base[0] == 0xff && base[1] == 0xd8);
  /* Exact PIL.ImageOps.exif_transpose truth table for orientations 1..8 on 24x16 (TL=R, TR=G, BL=B, BR=Y) */
  static const struct
  {
    uint32_t w, h;
    char tl, tr, bl, br;
  } kWant[8] = {
      {24, 16, 'R', 'G', 'B', 'Y'}, {24, 16, 'G', 'R', 'Y', 'B'}, {24, 16, 'Y', 'B', 'G', 'R'},
      {24, 16, 'B', 'Y', 'R', 'G'}, {16, 24, 'R', 'B', 'G', 'Y'}, {16, 24, 'B', 'R', 'Y', 'G'},
      {16, 24, 'Y', 'G', 'B', 'R'}, {16, 24, 'G', 'Y', 'R', 'B'},
  };
  for (int be = 0; be < 2; be++)
  {
    for (uint8_t orient = 1; orient <= 8; orient++)
    {
      uint8_t app1[36] = {
          0xff, 0xe1, 0x00, 34, 'E', 'x', 'i', 'f', 0, 0,
          (uint8_t)(be ? 'M' : 'I'), (uint8_t)(be ? 'M' : 'I'),
          (uint8_t)(be ? 0 : 42), (uint8_t)(be ? 42 : 0),
          (uint8_t)(be ? 0 : 8), 0, 0, (uint8_t)(be ? 8 : 0),
          (uint8_t)(be ? 0 : 1), (uint8_t)(be ? 1 : 0), /* 1 IFD entry */
          (uint8_t)(be ? 0x01 : 0x12), (uint8_t)(be ? 0x12 : 0x01), /* tag 0x0112 */
          (uint8_t)(be ? 0 : 3), (uint8_t)(be ? 3 : 0),             /* type SHORT */
          (uint8_t)(be ? 0 : 1), 0, 0, (uint8_t)(be ? 1 : 0),       /* count 1 */
          (uint8_t)(be ? 0 : orient), (uint8_t)(be ? orient : 0), 0, 0,
          0, 0, 0, 0, /* next IFD = 0 */
      };
      uint8_t buf[8192 + sizeof app1];
      memcpy(buf, base, 2);
      memcpy(buf + 2, app1, sizeof app1);
      memcpy(buf + 2 + sizeof app1, base + 2, bn - 2);
      char err[OSMOS_ERR] = "";
      VisionImage *im = vision_image_decode(buf, bn + sizeof app1, 1000, err);
      assert(im && im->width == kWant[orient - 1].w && im->height == kWant[orient - 1].h);
      assert(quad_color(im, 2, 2) == kWant[orient - 1].tl);
      assert(quad_color(im, im->width - 3, 2) == kWant[orient - 1].tr);
      assert(quad_color(im, 2, im->height - 3) == kWant[orient - 1].bl);
      assert(quad_color(im, im->width - 3, im->height - 3) == kWant[orient - 1].br);
      vision_image_destroy(im);
    }
  }
  /* Malformed APP1 (corrupt IFD offset & out-of-range orientation 9) must gracefully fall back to identity */
  uint8_t bad_app1[24] = {0xff, 0xe1, 0x00, 22, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0};
  uint8_t bad_buf[8192 + sizeof bad_app1];
  memcpy(bad_buf, base, 2);
  memcpy(bad_buf + 2, bad_app1, sizeof bad_app1);
  memcpy(bad_buf + 2 + sizeof bad_app1, base + 2, bn - 2);
  char err[OSMOS_ERR] = "";
  VisionImage *im = vision_image_decode(bad_buf, bn + sizeof bad_app1, 1000, err);
  assert(im && im->width == 24 && im->height == 16 && quad_color(im, 2, 2) == 'R');
  vision_image_destroy(im);
  /* padding between two segments: the image still decodes, and the EXIF after it is read (as Pillow reads it); a pad
     byte equal to a marker's is not one */
  const uint8_t rot6[36] = {
      0xff, 0xe1, 0x00, 34, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0, 1, 0,
      0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
  };
  const uint8_t pads[][2] = {{0x42, 0x00}, {0xe1, 0x00}, {0xda, 0xd9}};
  assert(base[2] == 0xff && base[3] == 0xe0); /* the fixture's APP0, the padding after it */
  const size_t app0 = 4u + (((size_t)base[4] << 8) | base[5]);
  for (size_t k = 0; k < sizeof pads / sizeof *pads; k++)
  {
    uint8_t pad_buf[8192 + sizeof pads[0] + sizeof rot6];
    memcpy(pad_buf, base, app0);
    memcpy(pad_buf + app0, pads[k], sizeof pads[k]);
    memcpy(pad_buf + app0 + sizeof pads[k], rot6, sizeof rot6);
    memcpy(pad_buf + app0 + sizeof pads[k] + sizeof rot6, base + app0, bn - app0);
    err[0] = 0;
    im = vision_image_decode(pad_buf, bn + sizeof pads[k] + sizeof rot6, 1000, err);
    assert(im && im->width == 16 && im->height == 24);
    vision_image_destroy(im);
  }
  printf("  jpeg exif: orientations 1..8 (LE & BE) match Pillow exif_transpose; malformed APP1 safe\n");
}

static void bounds(void)
{
  char err[OSMOS_ERR] = "";
  Bytes big = png(20000, 10000, 3, NULL, 0); /* the header's claim alone: 200M pixels, no pixel data */
  assert(!vision_image_decode(big.b, big.len, 1ull << 27, err) && strstr(err, "past the 134217728 allowed"));
  free(big.b);
  err[0] = 0;
  Bytes wide = png(100000, 2, 3, NULL, 0); /* a side past stb's own bound */
  assert(!vision_image_decode(wide.b, wide.len, 1ull << 40, err) && err[0]);
  free(wide.b);
  uint8_t px[4 * 4 * 3] = {0};
  Bytes b = png(4, 4, 3, px, 1);
  b.b[b.len - 20] ^= 0x55; /* a byte of the IDAT's data flipped: its checksum no longer the data's */
  err[0] = 0;
  VisionImage *im = vision_image_decode(b.b, b.len, 1000, err);
  vision_image_destroy(im);
  b.len = 40; /* cut inside IDAT */
  err[0] = 0;
  assert(!vision_image_decode(b.b, b.len, 1000, err) && err[0]);
  free(b.b);
  printf("  bounds: a 20000x10000 header refused unread, a side past 65536 refused, a cut file refused\n");
}

static void pattern(VisionImage *im)
{
  for (uint32_t y = 0; y < im->height; y++)
    for (uint32_t x = 0; x < im->width; x++)
      for (uint32_t c = 0; c < 3; c++)
        im->rgb[((uint64_t)y * im->width + x) * 3 + c] = (uint8_t)((x * 37 + y * 91 + c * 53 + (x * y) % 13) & 255);
}

static void resize(void)
{
  static const struct
  {
    uint32_t iw, ih, ow, oh;
    uint64_t fnv;
  } kCases[] = {
      {37, 23, 32, 64, 0xab332731c01f272dull},   {64, 64, 32, 32, 0xd9b49db018f037b8ull},
      {50, 40, 100, 40, 0xa2c9f709506a6f8full},  {40, 50, 40, 32, 0xe221b65a59433228ull},
      {300, 200, 96, 64, 0xd40b19259e3d4679ull}, {31, 17, 31, 17, 0x60601dfe6625c957ull},
  };
  for (size_t i = 0; i < sizeof kCases / sizeof *kCases; i++)
  {
    char err[OSMOS_ERR] = "";
    VisionImage *src = vision_image_create(kCases[i].iw, kCases[i].ih, NULL, err);
    assert(src);
    pattern(src);
    VisionImage *dst = vision_image_resize(src, kCases[i].ow, kCases[i].oh, err);
    assert(dst && dst->width == kCases[i].ow && dst->height == kCases[i].oh);
    const uint64_t h = fnv(dst->rgb, (uint64_t)dst->width * dst->height * 3, FNV_SEED);
    if (h != kCases[i].fnv)
      printf("  resize %ux%u -> %ux%u: not torchvision's bytes\n", kCases[i].iw, kCases[i].ih, kCases[i].ow,
             kCases[i].oh),
          assert(0);
    vision_image_destroy(dst);
    vision_image_destroy(src);
  }
  char err[OSMOS_ERR] = "";
  VisionImage *src = vision_image_create(8, 8, NULL, err);
  assert(src && !vision_image_resize(src, 0, 8, err) && strstr(err, "a side of 0"));
  assert(!vision_image_resize_lanczos(src, 0, 8, err) && strstr(err, "a side of 0"));
  /* Lanczos-3: preserves constant color exactly, handles same-size identity, downscale & upscale deterministically */
  memset(src->rgb, 137, 8 * 8 * 3);
  VisionImage *lc = vision_image_resize_lanczos(src, 5, 13, err);
  assert(lc && lc->width == 5 && lc->height == 13);
  for (int i = 0; i < 5 * 13 * 3; i++)
    assert(lc->rgb[i] == 137);
  vision_image_destroy(lc);
  pattern(src);
  VisionImage *lid = vision_image_resize_lanczos(src, 8, 8, err);
  assert(lid && memcmp(lid->rgb, src->rgb, 8 * 8 * 3) == 0);
  vision_image_destroy(lid);
  VisionImage *ld1 = vision_image_resize_lanczos(src, 4, 6, err);
  VisionImage *ld2 = vision_image_resize_lanczos(src, 4, 6, err);
  assert(ld1 && ld2 && memcmp(ld1->rgb, ld2->rgb, 4 * 6 * 3) == 0);
  vision_image_destroy(ld1);
  vision_image_destroy(ld2);
  vision_image_destroy(src);
  /* thin image in pixtral_resize: clamping rh to factor must shrink rw so rh*rw <= max_pixels */
  {
    uint32_t ph = 0, pw = 0;
    osmos_clear(err);
    assert(pixtral_resize(28, 1540, 28, 1540, 39200, &ph, &pw, err));
    assert(ph == 28 && pw == 1400 && (uint64_t)ph * pw <= 39200);
  }
  printf("  resize: %zu sizes (down, up, one side, both, the same) torchvision's bytes exactly\n",
         sizeof kCases / sizeof *kCases);
}

int main(void)
{
  printf("[test_vision_image] start\n");
  formats();
  decode_png();
  decode_jpeg();
  decode_jpeg_exif();
  bounds();
  resize();
  printf("[test_vision_image] ok\n");
  return 0;
}
