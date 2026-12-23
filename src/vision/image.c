/* osmos/vision/image.h: an image's format, its pixels, a copy */
#include <stdlib.h>
#include <string.h>

#include "osmos/vision/image.h"
#include "vision_impl.h"

static bool starts(const uint8_t *b, size_t len, const char *magic, size_t n)
{
  return len >= n && memcmp(b, magic, n) == 0;
}

const char *vision_image_format(const uint8_t *b, size_t len)
{
  if (!b)
    return NULL;
  if (starts(b, len, "\x89PNG\r\n\x1a\n", 8))
    return "png";
  if (starts(b, len, "\xff\xd8\xff", 3))
    return "jpeg";
  if (starts(b, len, "GIF87a", 6) || starts(b, len, "GIF89a", 6))
    return "gif";
  if (len >= 12 && starts(b, len, "RIFF", 4) && memcmp(b + 8, "WEBP", 4) == 0)
    return "webp";
  if (starts(b, len, "BM", 2))
    return "bmp";
  if (starts(b, len, "II*\0", 4) || starts(b, len, "MM\0*", 4))
    return "tiff";
  if (len >= 12 && memcmp(b + 4, "ftyp", 4) == 0)
    return memcmp(b + 8, "avif", 4) == 0 || memcmp(b + 8, "avis", 4) == 0 ? "avif" : "heif";
  if (starts(b, len, "\0\0\1\0", 4))
    return "ico";
  if (starts(b, len, "8BPS", 4))
    return "psd";
  if (starts(b, len, "qoif", 4))
    return "qoi";
  return NULL;
}

VisionImage *vision_image_create(uint32_t width, uint32_t height, const uint8_t *rgb, char err[OSMOS_ERR])
{
  if (!width || !height || width > VISION_IMAGE_SIDE_MAX || height > VISION_IMAGE_SIDE_MAX)
  {
    osmos_fail(err, "image %ux%u: a side of 0 or past %u", width, height, VISION_IMAGE_SIDE_MAX);
    return NULL;
  }
  const size_t bytes = (size_t)width * height * 3;
  VisionImage *im = malloc(sizeof *im);
  uint8_t *px = malloc(bytes);
  if (!im || !px)
  {
    free(im);
    free(px);
    osmos_fail(err, "image %ux%u: out of memory", width, height);
    return NULL;
  }
  if (rgb)
    memcpy(px, rgb, bytes);
  *im = (VisionImage){width, height, px};
  return im;
}

void vision_image_destroy(VisionImage *im)
{
  if (!im)
    return;
  free(im->rgb);
  free(im);
}

static uint16_t rd16(const uint8_t *p, bool le)
{
  return le ? (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8)) : (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static uint32_t rd32(const uint8_t *p, bool le)
{
  return le ? ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24))
            : (((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
}

/* Parse JPEG APP1 Exif IFD0 Orientation tag (0x0112); returns 1 (identity) when absent or malformed. */
static uint8_t jpeg_exif_orientation(const uint8_t *b, size_t len)
{
  if (!b || len < 4 || b[0] != 0xff || b[1] != 0xd8)
    return 1;
  size_t pos = 2;
  while (pos + 2 <= len)
  {
    while (pos < len && b[pos] != 0xff) /* padding between segments: skipped, as Pillow and stb_image do */
      pos++;
    while (pos < len && b[pos] == 0xff)
      pos++;
    if (pos >= len)
      break;
    const uint8_t marker = b[pos++];
    if (marker == 0xda || marker == 0xd9) /* SOS / EOI */
      break;
    if (marker == 0x00 || marker == 0x01 || (marker >= 0xd0 && marker <= 0xd8))
      continue;
    if (pos + 2 > len)
      break;
    const uint16_t seglen = rd16(b + pos, false);
    if (seglen < 2 || seglen > len - pos)
      break;
    const uint8_t *seg = b + pos + 2;
    const size_t slen = (size_t)seglen - 2;
    if (marker == 0xe1 && slen >= 14 && memcmp(seg, "Exif\0\0", 6) == 0)
    {
      const uint8_t *t = seg + 6;
      const size_t tlen = slen - 6;
      const bool le = t[0] == 'I' && t[1] == 'I';
      const bool be = t[0] == 'M' && t[1] == 'M';
      if ((le || be) && rd16(t + 2, le) == 42u)
      {
        const uint32_t ifd = rd32(t + 4, le);
        if (ifd <= tlen && tlen - ifd >= 2)
        {
          uint16_t n = rd16(t + ifd, le);
          if (n > 256u)
            n = 256u;
          for (uint16_t i = 0; i < n; i++)
          {
            const size_t eoff = (size_t)ifd + 2 + (size_t)i * 12;
            if (eoff + 12 > tlen)
              break;
            if (rd16(t + eoff, le) == 0x0112u && rd16(t + eoff + 2, le) == 3u && rd32(t + eoff + 4, le) == 1u)
            {
              const uint16_t v = rd16(t + eoff + 8, le);
              return (v >= 1u && v <= 8u) ? (uint8_t)v : 1u;
            }
          }
        }
      }
      return 1;
    }
    pos += seglen;
  }
  return 1;
}

static uint8_t *apply_exif_orientation(uint8_t *rgb, uint32_t *w_io, uint32_t *h_io, uint8_t orient)
{
  if (orient <= 1 || orient > 8)
    return rgb;
  const uint32_t w = *w_io, h = *h_io;
  const uint32_t dw = orient >= 5 ? h : w, dh = orient >= 5 ? w : h;
  uint8_t *dst = malloc((size_t)dw * dh * 3);
  if (!dst)
    return NULL;
  for (uint32_t y = 0; y < h; y++)
  {
    for (uint32_t x = 0; x < w; x++)
    {
      uint32_t dx = x, dy = y;
      switch (orient)
      {
      case 2: dx = w - 1u - x, dy = y; break;
      case 3: dx = w - 1u - x, dy = h - 1u - y; break;
      case 4: dx = x, dy = h - 1u - y; break;
      case 5: dx = y, dy = x; break;
      case 6: dx = h - 1u - y, dy = x; break;
      case 7: dx = h - 1u - y, dy = w - 1u - x; break;
      case 8: dx = y, dy = w - 1u - x; break;
      default: break;
      }
      const uint8_t *s = rgb + ((size_t)y * w + x) * 3;
      uint8_t *d = dst + ((size_t)dy * dw + dx) * 3;
      d[0] = s[0], d[1] = s[1], d[2] = s[2];
    }
  }
  free(rgb);
  *w_io = dw, *h_io = dh;
  return dst;
}

VisionImage *vision_image_decode(const uint8_t *bytes, size_t len, uint64_t max_pixels, char err[OSMOS_ERR])
{
  const char *fmt = vision_image_format(bytes, len);
  if (!fmt)
  {
    osmos_fail(err, "image: not a format this reads (PNG and JPEG only)");
    return NULL;
  }
  if (strcmp(fmt, "png") && strcmp(fmt, "jpeg"))
  {
    osmos_fail(err, "image format %s: not supported (PNG and JPEG only)", fmt);
    return NULL;
  }
  if (len > INT32_MAX)
  {
    osmos_fail(err, "image: %zu bytes, past what the decoder reads", len);
    return NULL;
  }
  uint32_t w = 0, h = 0;
  const char *why = vision_stb_info(bytes, len, &w, &h);
  if (why)
  {
    osmos_fail(err, "image (%s): %s", fmt, why);
    return NULL;
  }
  if ((uint64_t)w * h > max_pixels || w > VISION_IMAGE_SIDE_MAX || h > VISION_IMAGE_SIDE_MAX)
  {
    osmos_fail(err, "image %ux%u: %llu pixels, past the %llu allowed", w, h, (unsigned long long)w * h,
               (unsigned long long)max_pixels);
    return NULL;
  }
  uint8_t *rgb = NULL;
  if ((why = vision_stb_rgb(bytes, len, w, h, &rgb)))
  {
    osmos_fail(err, "image (%s): %s", fmt, why);
    return NULL;
  }
  if (strcmp(fmt, "jpeg") == 0)
  {
    const uint8_t orient = jpeg_exif_orientation(bytes, len);
    if (orient > 1)
    {
      uint8_t *rot = apply_exif_orientation(rgb, &w, &h, orient);
      if (!rot)
      {
        free(rgb);
        osmos_fail(err, "image %ux%u: out of memory", w, h);
        return NULL;
      }
      rgb = rot;
    }
  }
  VisionImage *im = malloc(sizeof *im);
  if (!im)
  {
    free(rgb);
    osmos_fail(err, "image %ux%u: out of memory", w, h);
    return NULL;
  }
  *im = (VisionImage){w, h, rgb};
  return im;
}
