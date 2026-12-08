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
