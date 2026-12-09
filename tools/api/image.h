/* osmos-api's images (image.c): a chat request's image parts read, checked and named by their bytes - what
   osmos-serve's IMG takes (DESIGN.md, "image input") */
#pragma once

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/serve/gen.h"
#include "osmos/text/json.h"

/* an image's own pixels at most unless osmos.json says fewer: 8192 x 8192 (192 MiB of RGB decoded). not Qwen3-VL's
   longest_edge (16,777,216): that bounds the size an image is resized to, and a larger one is resized down to it - an
   18 MP camera's photo refused at it end to end */
#define API_IMAGE_PIXELS 67108864ull

/* osmos.json's vision: a server that takes images (its source: osmos-serve's --vision or --vision-rows), its caps */
typedef struct ApiVision
{
  bool on;
  char rows[PATH_MAX];  /* osmos-serve's image source (the projector, or the rows' directory) */
  unsigned tokens;      /* the encoder's merged rows an image at most (0: rows kept, their own size) */
  unsigned max_images;  /* a request's images at most (GEN_IMAGES_MAX unless given lower) */
  size_t max_bytes;     /* an image's bytes at most (the body's own unless given lower) */
  uint64_t max_pixels;  /* an image's width x height at most (Qwen3-VL's processor's longest_edge unless given) */
  int32_t pad;          /* the dialect's image placeholder token (Dialect.image_pad), -1: none */
  char dir[PATH_MAX];   /* where an image's bytes wait for osmos-serve (this server's own, 0700) */
} ApiVision;

typedef struct ApiImage
{
  uint8_t *bytes;
  size_t n;
  uint64_t hash; /* its bytes' 64-bit FNV-1a: its identity, osmos-serve's prefix cache's */
  uint32_t width, height;
  const char *format; /* "png", "jpeg" */
  uint32_t t, h, w;   /* its grid, osmos-serve's IMG answer */
} ApiImage;

typedef struct ApiImages
{
  ApiImage *v;
  size_t n;
} ApiImages;

bool api_images_read(const ApiVision *cfg, const Json *messages, ApiImages *out, char err[OSMOS_ERR]);
void api_images_free(ApiImages *im);
bool api_image_file(const ApiVision *cfg, const ApiImage *im, char path[PATH_MAX], char err[OSMOS_ERR]);
void api_vision_cleanup(ApiVision *cfg);

/*
api_images_read
  every image part of messages, in the order the dialect renders them (a user message's parts, the messages in
  order): {"type": "image_url", "image_url": {"url": ...} or "..."}, {"type": "image", "image": "..."} (and the
  template's own forms: an image_url or image key) - each a data: URL, base64 (RFC 4648's alphabet, its padding),
  of image/png or image/jpeg whose bytes say the same format, within max_bytes, its width and height (PNG's IHDR,
  JPEG's frame header) non-zero and within max_pixels, max_images of them at most. refused with why (the request's
  400): images on a server without vision, an image in a message not a user's, an http(s) URL (not fetched: no TLS
  client here - a data: URL), any other scheme, bad base64, an unsupported or mismatched format, past a cap.

api_image_file
  the image's bytes written for osmos-serve to read (its image source: an encoder's input) under cfg->dir, the file
  removed by the caller once the IMG is answered; false with why.
*/
