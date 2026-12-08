/* a PNG written by hand, byte by byte (the vision tests': test_vision_image, test_vision_gpu): stored deflate blocks,
   each row filter 0 */
#pragma once
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
  uint8_t *b;
  size_t len, cap;
} Bytes;

static inline void put(Bytes *w, const void *p, size_t n)
{
  if (w->len + n > w->cap)
  {
    w->cap = (w->len + n) * 2;
    w->b = (uint8_t *)realloc(w->b, w->cap);
    assert(w->b);
  }
  memcpy(w->b + w->len, p, n);
  w->len += n;
}

static inline void be32(Bytes *w, uint32_t v)
{
  const uint8_t b[4] = {(uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v};
  put(w, b, 4);
}

static inline uint32_t crc32(const uint8_t *p, size_t n)
{
  uint32_t c = 0xffffffffu;
  for (size_t i = 0; i < n; i++)
  {
    c ^= p[i];
    for (int k = 0; k < 8; k++)
      c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
  }
  return ~c;
}

static inline void chunk(Bytes *w, const char *type, const uint8_t *data, uint32_t n)
{
  be32(w, n);
  const size_t at = w->len;
  put(w, type, 4);
  if (n)
    put(w, data, n);
  be32(w, crc32(w->b + at, n + 4));
}

/* a PNG of w x h, `channels` bytes a pixel (color type 0 gray, 4 gray + alpha, 2 RGB, 6 RGBA), its data in stored
   deflate blocks; idat false: the header alone (a size claimed, no pixels) */
static inline Bytes png(uint32_t w, uint32_t h, int channels, const uint8_t *px, int idat)
{
  static const uint8_t kType[5] = {0, 0, 4, 2, 6};
  Bytes o = {0};
  put(&o, "\x89PNG\r\n\x1a\n", 8);
  const uint8_t ihdr[13] = {(uint8_t)(w >> 24), (uint8_t)(w >> 16), (uint8_t)(w >> 8), (uint8_t)w,
                            (uint8_t)(h >> 24), (uint8_t)(h >> 16), (uint8_t)(h >> 8), (uint8_t)h,
                            8, kType[channels], 0, 0, 0};
  chunk(&o, "IHDR", ihdr, 13);
  if (idat)
  {
    const size_t row = (size_t)w * channels + 1, raw_n = row * h;
    uint8_t *raw = (uint8_t *)malloc(raw_n);
    assert(raw);
    for (uint32_t y = 0; y < h; y++)
      raw[y * row] = 0, memcpy(raw + y * row + 1, px + (size_t)y * w * channels, row - 1);
    Bytes z = {0};
    put(&z, "\x78\x01", 2);
    for (size_t at = 0; at < raw_n;)
    {
      const uint16_t n = raw_n - at > 65535 ? 65535 : (uint16_t)(raw_n - at), nn = (uint16_t)~n;
      const uint8_t hdr[5] = {(uint8_t)(at + n == raw_n), (uint8_t)n, (uint8_t)(n >> 8), (uint8_t)nn,
                              (uint8_t)(nn >> 8)};
      put(&z, hdr, 5);
      put(&z, raw + at, n);
      at += n;
    }
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < raw_n; i++)
      a = (a + raw[i]) % 65521, b = (b + a) % 65521;
    be32(&z, b << 16 | a);
    chunk(&o, "IDAT", z.b, (uint32_t)z.len);
    free(z.b), free(raw);
  }
  chunk(&o, "IEND", NULL, 0);
  return o;
}

