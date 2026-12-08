/* osmos/vision/image.h's resize: torchvision's bicubic antialias resize of a uint8 image (the HF Qwen-VL processor's),
   as llama.cpp's mtmd ports it (tools/mtmd/mtmd-image.cpp, resize_pillow with RESIZE_ALGO_FLAG_TORCH; MIT): Pillow's
   separable resampling with torchvision's int16 weights */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/vision/image.h"

enum
{
  kBits = 22 /* the passes' fixed point: 32 - 8 (a pixel) - 2 (headroom) */
};

typedef struct Taps
{
  int ksize;
  int *bounds;     /* out x 2: the first input pixel, the count */
  int32_t *weight; /* out x ksize, kBits fractional bits */
} Taps;

static double bicubic(double x)
{
  const double a = -0.5;
  x = x < 0 ? -x : x;
  if (x < 1.0)
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0)
    return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

static void taps_free(Taps *t)
{
  free(t->bounds);
  free(t->weight);
}

/* each output pixel's input pixels and their weights: Pillow's, then int16 with as many fractional bits as the largest
   weight allows (torchvision's), scaled back to kBits */
static bool taps_make(int in, int out, Taps *t)
{
  const double scale = (double)in / out, filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = 2.0 * filterscale;
  const int ksize = (int)ceil(support) * 2 + 1;
  double *pre = calloc((size_t)out * ksize, sizeof *pre);
  *t = (Taps){ksize, malloc((size_t)out * 2 * sizeof(int)), malloc((size_t)out * ksize * sizeof(int32_t))};
  if (!pre || !t->bounds || !t->weight)
  {
    free(pre);
    taps_free(t);
    return false;
  }
  double max = 0;
  for (int xx = 0; xx < out; xx++)
  {
    const double center = (xx + 0.5) * scale, ss = 1.0 / filterscale;
    int xmin = (int)(center - support + 0.5), xmax = (int)(center + support + 0.5);
    xmin = xmin < 0 ? 0 : xmin;
    xmax = (xmax > in ? in : xmax) - xmin;
    double ww = 0.0, *w = pre + (size_t)xx * ksize;
    for (int x = 0; x < xmax; x++)
      ww += w[x] = bicubic((x + xmin - center + 0.5) * ss);
    for (int x = 0; x < xmax; x++)
      if (ww != 0.0)
        w[x] /= ww;
    for (int x = 0; x < ksize; x++)
      max = w[x] > max ? w[x] : max;
    t->bounds[xx * 2] = xmin, t->bounds[xx * 2 + 1] = xmax;
  }
  int precision = 0;
  while (precision < kBits && (int)(0.5 + max * (1 << (precision + 1))) < (1 << 15))
    precision++;
  const double fxp = ldexp(1.0, precision);
  for (size_t i = 0; i < (size_t)out * ksize; i++)
    t->weight[i] = (int32_t)(pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5)) * (1 << (kBits - precision));
  free(pre);
  return true;
}

static uint8_t clip8(int32_t v)
{
  v >>= kBits;
  return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
}

/* along a row (step 3: a pixel) or a column (step 3 width: a row), n lines of channels values each */
static void pass(const uint8_t *src, uint8_t *dst, const Taps *t, int out, size_t lines, size_t in_line,
                 size_t out_line, size_t step, size_t along)
{
  for (size_t l = 0; l < lines; l++)
    for (int xx = 0; xx < out; xx++)
    {
      const int xmin = t->bounds[xx * 2], xcnt = t->bounds[xx * 2 + 1];
      const int32_t *k = t->weight + (size_t)xx * t->ksize;
      for (size_t c = 0; c < along; c++)
      {
        int32_t s = 1 << (kBits - 1);
        const uint8_t *p = src + l * in_line + (size_t)xmin * step + c;
        for (int x = 0; x < xcnt; x++, p += step)
          s += *p * k[x];
        dst[l * out_line + (size_t)xx * step + c] = clip8(s);
      }
    }
}

VisionImage *vision_image_resize(const VisionImage *src, uint32_t width, uint32_t height, char err[OSMOS_ERR])
{
  if (!src || !src->rgb)
  {
    osmos_fail(err, "resize: no image");
    return NULL;
  }
  VisionImage *dst = vision_image_create(width, height, NULL, err);
  if (!dst)
    return NULL;
  const bool horizontal = width != src->width, vertical = height != src->height;
  if (!horizontal && !vertical)
  {
    memcpy(dst->rgb, src->rgb, (size_t)width * height * 3);
    return dst;
  }
  Taps th = {0}, tv = {0};
  uint8_t *mid = horizontal && vertical ? malloc((size_t)width * src->height * 3) : NULL;
  if ((horizontal && !taps_make((int)src->width, (int)width, &th)) ||
      (vertical && !taps_make((int)src->height, (int)height, &tv)) || (horizontal && vertical && !mid))
  {
    taps_free(&th), taps_free(&tv), free(mid);
    vision_image_destroy(dst);
    osmos_fail(err, "resize %ux%u -> %ux%u: out of memory", src->width, src->height, width, height);
    return NULL;
  }
  const uint8_t *from = src->rgb;
  if (horizontal)
  {
    uint8_t *to = vertical ? mid : dst->rgb;
    pass(from, to, &th, (int)width, src->height, (size_t)src->width * 3, (size_t)width * 3, 3, 3);
    from = to;
  }
  if (vertical) /* a column at a time over each row's values: rows apart by a row, `along` the row's values */
    pass(from, dst->rgb, &tv, (int)height, 1, 0, 0, (size_t)width * 3, (size_t)width * 3);
  taps_free(&th), taps_free(&tv), free(mid);
  return dst;
}
