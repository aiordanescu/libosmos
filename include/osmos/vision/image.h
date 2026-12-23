#ifndef OSMOS_VISION_IMAGE_H
#define OSMOS_VISION_IMAGE_H
/* an image's bytes as pixels: PNG and JPEG decoded to RGB8, every other format refused by name; and the bicubic
   resize the Qwen-VL image processor runs (torchvision's, on uint8) */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"

/* an image as RGB8, rows top to bottom, 3 bytes a pixel */
typedef struct VisionImage
{
  uint32_t width, height;
  uint8_t *rgb;
} VisionImage;

/* the format its first bytes say ("png", "jpeg", "gif", "webp", "bmp", "tiff", "heif", "avif", "ico", "psd", "qoi"),
   NULL for none of them */
const char *vision_image_format(const uint8_t *bytes, size_t len);
/* bytes decoded (NULL, why said: a format not PNG or JPEG named, more than max_pixels pixels, or a corrupt file) */
VisionImage *vision_image_decode(const uint8_t *bytes, size_t len, uint64_t max_pixels, char err[OSMOS_ERR]);
/* an image of width x height of its own pixels (copied), for a caller that holds RGB8 already */
VisionImage *vision_image_create(uint32_t width, uint32_t height, const uint8_t *rgb, char err[OSMOS_ERR]);
void vision_image_destroy(VisionImage *im);
/* src resized to width x height via torchvision bicubic (NULL, why said: a side of 0 or past VISION_IMAGE_SIDE_MAX) */
VisionImage *vision_image_resize(const VisionImage *src, uint32_t width, uint32_t height, char err[OSMOS_ERR]);
/* src resized to width x height via Pillow Lanczos-3 (Muse-Glimmer / llama.cpp mtmd RESIZE_ALGO_LANCZOS) */
VisionImage *vision_image_resize_lanczos(const VisionImage *src, uint32_t width, uint32_t height, char err[OSMOS_ERR]);

#define VISION_IMAGE_SIDE_MAX 65536 /* a side at most (stb_image's own bound is past it: a decode refuses first) */

#endif

/*
vision_image_decode
  stb_image (third_party/stb, v2.34, pinned) built for PNG and JPEG alone: what llama.cpp's mtmd decodes with, so a
  file's pixels are the same bytes in both. the header is read first and an image past max_pixels refused before a
  pixel is decoded (an untrusted file's work bounded by its claimed size; stb_image refuses a header past its own
  STBI_MAX_DIMENSIONS too). gray, gray + alpha, tRNS and RGBA PNG files are converted to RGB with alpha composited over
  white (preventing transparent black-text PNGs from turning solid black; opaque pixels are bit-exact); 16-bit PNGs to
  8 bits (stb's shift). JPEG APP1 EXIF orientation (values 2..8) is applied so rotated photos decode upright (orientation
  1 or absent EXIF is a zero-copy no-op).

vision_image_format
  by magic bytes alone; the name a refusal says ("image format webp: not supported (PNG and JPEG only)").

vision_image_resize
  the Qwen-VL processor's resize (transformers' Qwen2VLImageProcessorFast: torchvision's resize, bicubic, antialias,
  on the uint8 image): Pillow's separable resampling (Keys' a = -0.5, the support widened by the scale when
  shrinking), weights normalized then rounded to int16 with as many fractional bits as the largest allows
  (torchvision's uint8 kernel), the horizontal pass then the vertical, each rounded and clamped to uint8. a side the
  same is not resampled; the same size is a copy.
*/
