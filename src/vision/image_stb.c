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
  int x = 0, y = 0, comp = 0;
  uint8_t *px = stbi_load_from_memory(bytes, (int)len, &x, &y, &comp, 3);
  if (!px)
    return stbi_failure_reason() ? stbi_failure_reason() : "not decoded";
  if ((uint32_t)x != w || (uint32_t)y != h)
  {
    stbi_image_free(px);
    return "its size decoded is not its header's";
  }
  *rgb = px;
  return NULL;
}
