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

/* an image's own pixels at most unless osmos.json says fewer: 8192 x 8192 (192 MiB of RGB decoded) */
#define API_IMAGE_PIXELS 67108864ull
#define API_VISION_TOKENS_DEFAULT 1024u
#define API_VISION_MUSE_TOKENS_DEFAULT 4096u
#define API_VISION_TOKENS_MIN 64u
#define API_VISION_TOKENS_MAX 16384u

/* osmos.json's vision: a server that takes images (osmos-serve's --vision or --vision-rows), its caps */
typedef struct ApiVision
{
  bool on;
  char rows[PATH_MAX];  /* osmos-serve's image source (projector or rows directory) */
  unsigned tokens;      /* encoder's merged rows an image at most (0: rows kept at their own size) */
  unsigned max_images;  /* a request's images at most (GEN_IMAGES_MAX unless given lower) */
  size_t max_bytes;     /* an image's bytes at most (body_max unless given lower) */
  uint64_t max_pixels;  /* an image's width x height at most (API_IMAGE_PIXELS unless given lower) */
  int32_t pad;          /* the dialect's image placeholder token (Dialect.image_pad), -1: none */
  char dir[PATH_MAX];   /* private 0700 directory where staged image files wait for osmos-serve */
} ApiVision;

typedef struct ApiImage
{
  uint8_t *bytes;
  size_t n;
  uint64_t hash; /* its bytes' 64-bit FNV-1a: its identity for osmos-serve's prefix cache */
  uint32_t width, height;
  const char *format; /* "png", "jpeg" */
  uint32_t t, h, w;   /* its grid from osmos-serve's IMG answer */
} ApiImage;

typedef struct ApiImages
{
  ApiImage *v;
  size_t n;
} ApiImages;

/* reads and validates all image parts in user and tool messages; order (if non-NULL, length messages->n) specifies
   rendered message order so image indices match reordered tool-result placeholders. Sets *oom true on OOM (500 vs 400) */
bool api_images_read_ordered(const ApiVision *cfg, const Json *messages, const size_t *order, ApiImages *out, bool *oom,
                             char err[OSMOS_ERR]);
bool api_images_read_ex(const ApiVision *cfg, const Json *messages, ApiImages *out, bool *oom, char err[OSMOS_ERR]);
bool api_images_read(const ApiVision *cfg, const Json *messages, ApiImages *out, char err[OSMOS_ERR]);
void api_images_free(ApiImages *im);
bool api_image_file(const ApiVision *cfg, const ApiImage *im, char path[PATH_MAX], char err[OSMOS_ERR]);
void api_vision_cleanup(ApiVision *cfg);
