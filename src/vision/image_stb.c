/* stb_image (third_party/stb/stb_image.h, v2.34, nothings/stb 1da9ade1, public domain / MIT) for PNG and JPEG alone:
   the decoder llama.cpp's mtmd reads images with. compiled here alone, its own warnings off (the Makefile) */
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

#include "vision_impl.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS VISION_STB_SIDE_MAX
#include "stb_image.h"

const char *vision_stb_info(const uint8_t *bytes, size_t len, uint32_t *w, uint32_t *h)
{
  if (!bytes || !len || len > (size_t)INT_MAX)
    return "size past decoder limit";
  int x = 0, y = 0, comp = 0;
  if (!stbi_info_from_memory(bytes, (int)len, &x, &y, &comp) || x <= 0 || y <= 0)
    return stbi_failure_reason() ? stbi_failure_reason() : "its header not read";
  *w = (uint32_t)x, *h = (uint32_t)y;
  return NULL;
}

const char *vision_stb_rgb(const uint8_t *bytes, size_t len, uint32_t w, uint32_t h, uint8_t **rgb)
{
  if (!bytes || !len || len > (size_t)INT_MAX)
    return "size past decoder limit";
  const bool is_png = len >= 8 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G' &&
                      bytes[4] == '\r' && bytes[5] == '\n' && bytes[6] == 0x1a && bytes[7] == '\n';
  int x = 0, y = 0, comp = 0;
  /* JPEGs have no alpha channel; decode PNGs as RGBA so RGBA, gray+alpha, and tRNS transparency composite over white */
  uint8_t *px = stbi_load_from_memory(bytes, (int)len, &x, &y, &comp, is_png ? 4 : 3);
  if (!px)
    return stbi_failure_reason() ? stbi_failure_reason() : "not decoded";
  if ((uint32_t)x != w || (uint32_t)y != h)
  {
    stbi_image_free(px);
    return "its size decoded is not its header's";
  }
  if (is_png)
  {
    const size_t npix = (size_t)w * (size_t)h;
    for (size_t i = 0; i < npix; i++)
    {
      const uint32_t r = px[i * 4 + 0], g = px[i * 4 + 1], b = px[i * 4 + 2], a = px[i * 4 + 3];
      if (a == 255u)
      {
        px[i * 3 + 0] = (uint8_t)r;
        px[i * 3 + 1] = (uint8_t)g;
        px[i * 3 + 2] = (uint8_t)b;
      }
      else
      {
        const uint32_t ia = 255u - a;
        px[i * 3 + 0] = (uint8_t)((r * a + 255u * ia + 127u) / 255u);
        px[i * 3 + 1] = (uint8_t)((g * a + 255u * ia + 127u) / 255u);
        px[i * 3 + 2] = (uint8_t)((b * a + 255u * ia + 127u) / 255u);
      }
    }
    uint8_t *shrunk = realloc(px, npix * 3);
    if (shrunk)
      px = shrunk;
  }
  *rgb = px;
  return NULL;
}
