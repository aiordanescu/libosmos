#ifndef OSMOS_VISION_IMPL_H
#define OSMOS_VISION_IMPL_H
/* src/vision's own: the decoder behind vision_image_decode */
#include <stddef.h>
#include <stdint.h>

#include "osmos/vision/image.h"

#define VISION_STB_SIDE_MAX VISION_IMAGE_SIDE_MAX

/* the header's size (NULL), or why not (stb's reason) */
const char *vision_stb_info(const uint8_t *bytes, size_t len, uint32_t *w, uint32_t *h);
/* the pixels as RGB8 into a malloc'd *rgb of w x h x 3 (NULL), or why not */
const char *vision_stb_rgb(const uint8_t *bytes, size_t len, uint32_t w, uint32_t h, uint8_t **rgb);

#endif
