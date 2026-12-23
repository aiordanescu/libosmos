/* osmos/vision/image.h's resize: torchvision's bicubic antialias resize of a uint8 image (the HF Qwen-VL processor's),
   as llama.cpp's mtmd ports it (tools/mtmd/mtmd-image.cpp, resize_pillow with RESIZE_ALGO_FLAG_TORCH; MIT): Pillow's
   separable resampling with torchvision's int16 weights */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/cpu/par.h"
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

static double sinc(double x)
{
  if (x == 0.0)
    return 1.0;
  const double px = x * 3.141592653589793238462643383279502884;
  return sin(px) / px;
}

static double lanczos3(double x)
{
  return (x >= -3.0 && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0;
}

static void taps_free(Taps *t)
{
  free(t->bounds);
  free(t->weight);
  *t = (Taps){0};
}

/* each output pixel's input pixels and their weights: Pillow's separable resampling. bicubic uses torchvision's int16
   weight quantization scaled back to kBits; lanczos uses Pillow / llama.cpp mtmd's full kBits precision */
static bool taps_make(int in, int out, bool lanczos, Taps *t)
{
  const double scale = (double)in / out, filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = (lanczos ? 3.0 : 2.0) * filterscale;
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
    {
      const double d = (x + xmin - center + 0.5) * ss;
      ww += w[x] = lanczos ? lanczos3(d) : bicubic(d);
    }
    for (int x = 0; x < xmax; x++)
      if (ww != 0.0)
        w[x] /= ww;
    for (int x = 0; x < ksize; x++)
      max = w[x] > max ? w[x] : max;
    t->bounds[xx * 2] = xmin, t->bounds[xx * 2 + 1] = xmax;
  }
  int precision = kBits;
  if (!lanczos)
  {
    precision = 0;
    while (precision < kBits && (int)(0.5 + max * (1 << (precision + 1))) < (1 << 15))
      precision++;
  }
  const double fxp = ldexp(1.0, precision);
  for (size_t i = 0; i < (size_t)out * ksize; i++)
    t->weight[i] = (int32_t)(pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5)) * (1 << (kBits - precision));
  free(pre);
  return true;
}

static inline uint8_t clip8(int32_t v)
{
  v >>= kBits;
  return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
}

typedef struct PassHCtx
{
  const uint8_t *src;
  uint8_t *dst;
  const Taps *t;
  int out;
  size_t in_line, out_line;
} PassHCtx;

/* horizontal RGB pass: loads each tap weight once across all 3 channels (identical int32 sum order) */
static void pass_h_rows(void *p, uint64_t r0, uint64_t r1)
{
  const PassHCtx *c = p;
  const int32_t half = 1 << (kBits - 1);
  for (uint64_t l = r0; l < r1; l++)
  {
    const uint8_t *srow = c->src + l * c->in_line;
    uint8_t *drow = c->dst + l * c->out_line;
    for (int xx = 0; xx < c->out; xx++)
    {
      const int xmin = c->t->bounds[xx * 2], xcnt = c->t->bounds[xx * 2 + 1];
      const int32_t *k = c->t->weight + (size_t)xx * c->t->ksize;
      const uint8_t *sp = srow + (size_t)xmin * 3;
      int32_t s0 = half, s1 = half, s2 = half;
      for (int x = 0; x < xcnt; x++, sp += 3)
      {
        const int32_t w = k[x];
        s0 += (int32_t)sp[0] * w;
        s1 += (int32_t)sp[1] * w;
        s2 += (int32_t)sp[2] * w;
      }
      drow[(size_t)xx * 3 + 0] = clip8(s0);
      drow[(size_t)xx * 3 + 1] = clip8(s1);
      drow[(size_t)xx * 3 + 2] = clip8(s2);
    }
  }
}

typedef struct PassVCtx
{
  const uint8_t *src;
  uint8_t *dst;
  const Taps *t;
  size_t row_bytes;
} PassVCtx;

/* vertical pass tiled in L1-resident sequential strips so every tap scans contiguous cache lines */
#define VERT_TILE 128
static void pass_v_rows(void *p, uint64_t r0, uint64_t r1)
{
  const PassVCtx *c = p;
  const int32_t half = 1 << (kBits - 1);
  int32_t acc[VERT_TILE];
  for (uint64_t yy = r0; yy < r1; yy++)
  {
    const int ymin = c->t->bounds[yy * 2], ycnt = c->t->bounds[yy * 2 + 1];
    const int32_t *k = c->t->weight + (size_t)yy * c->t->ksize;
    uint8_t *drow = c->dst + (size_t)yy * c->row_bytes;
    for (size_t c0 = 0; c0 < c->row_bytes; c0 += VERT_TILE)
    {
      const size_t cn = c->row_bytes - c0 < VERT_TILE ? c->row_bytes - c0 : VERT_TILE;
      for (size_t j = 0; j < cn; j++)
        acc[j] = half;
      for (int y = 0; y < ycnt; y++)
      {
        const int32_t w = k[y];
        const uint8_t *srow = c->src + (size_t)(ymin + y) * c->row_bytes + c0;
        for (size_t j = 0; j < cn; j++)
          acc[j] += (int32_t)srow[j] * w;
      }
      uint8_t *dp = drow + c0;
      for (size_t j = 0; j < cn; j++)
        dp[j] = clip8(acc[j]);
    }
  }
}

static VisionImage *resize_with(const VisionImage *src, uint32_t width, uint32_t height, bool lanczos,
                                char err[OSMOS_ERR])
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
  if ((horizontal && !taps_make((int)src->width, (int)width, lanczos, &th)) ||
      (vertical && !taps_make((int)src->height, (int)height, lanczos, &tv)) || (horizontal && vertical && !mid))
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
    PassHCtx hc = {from, to, &th, (int)width, (size_t)src->width * 3, (size_t)width * 3};
    const uint64_t least_h = (uint64_t)width * src->height >= 512ull * 512 ? 128 : src->height;
    cpu_par_rows(src->height, least_h, pass_h_rows, &hc);
    from = to;
  }
  if (vertical)
  {
    PassVCtx vc = {from, dst->rgb, &tv, (size_t)width * 3};
    const uint64_t least_v = (uint64_t)width * height >= 512ull * 512 ? 128 : height;
    cpu_par_rows(height, least_v, pass_v_rows, &vc);
  }
  taps_free(&th), taps_free(&tv), free(mid);
  return dst;
}

VisionImage *vision_image_resize(const VisionImage *src, uint32_t width, uint32_t height, char err[OSMOS_ERR])
{
  return resize_with(src, width, height, false, err);
}

VisionImage *vision_image_resize_lanczos(const VisionImage *src, uint32_t width, uint32_t height, char err[OSMOS_ERR])
{
  return resize_with(src, width, height, true, err);
}
