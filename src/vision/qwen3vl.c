/* osmos/vision/qwen3vl.h: the Qwen-VL processor's size, patches and the encoder's host tables */
#include <math.h>

#include "osmos/cpu/par.h"
#include "osmos/vision/qwen3vl.h"
#include "vision_host.h"

bool qwen3vl_smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels,
                          uint32_t *h, uint32_t *w, char err[OSMOS_ERR])
{
  if (!height || !width || !factor || !max_pixels || min_pixels > max_pixels || !h || !w)
    return osmos_fail(err, "smart_resize: %ux%u, factor %u, pixels %llu .. %llu", width, height, factor,
                      (unsigned long long)min_pixels, (unsigned long long)max_pixels);
  const double hd = height, wd = width, f = factor;
  if ((hd > wd ? hd / wd : wd / hd) > QWEN3VL_ASPECT_MAX)
    return osmos_fail(err, "image %ux%u: aspect ratio past %.0f", width, height, QWEN3VL_ASPECT_MAX);
  double hb = nearbyint(hd / f) * f, wb = nearbyint(wd / f) * f;
  if (hb * wb > (double)max_pixels)
  {
    const double beta = sqrt(hd * wd / (double)max_pixels);
    hb = fmax(f, floor(hd / beta / f) * f);
    wb = fmax(f, floor(wd / beta / f) * f);
  }
  else if (hb * wb < (double)min_pixels)
  {
    const double beta = sqrt((double)min_pixels / (hd * wd));
    hb = ceil(hd * beta / f) * f;
    wb = ceil(wd * beta / f) * f;
  }
  if (hb < f || wb < f || hb > VISION_IMAGE_SIDE_MAX || wb > VISION_IMAGE_SIDE_MAX)
    return osmos_fail(err, "image %ux%u: no size within %llu .. %llu pixels", width, height,
                      (unsigned long long)min_pixels, (unsigned long long)max_pixels);
  uint64_t rh = (uint64_t)hb, rw = (uint64_t)wb;
  /* Guard thin-aspect floor clamp & tight min==max upscale ceil from overshooting max_pixels */
  while (rh * rw > max_pixels && (rh > factor || rw > factor))
  {
    if (rw >= rh && rw > factor)
      rw -= factor;
    else if (rh > factor)
      rh -= factor;
    else
      break;
  }
  if (rh * rw > max_pixels)
    return osmos_fail(err, "image %ux%u: no size within %llu .. %llu pixels", width, height,
                      (unsigned long long)min_pixels, (unsigned long long)max_pixels);
  *h = (uint32_t)rh, *w = (uint32_t)rw;
  return true;
}

typedef struct PatchesCtx
{
  const VisionImage *im;
  uint32_t patch, merge, gw, p2, k;
  uint64_t row_stride;
  float lut[3][256];
  float *out;
} PatchesCtx;

static void patches_rows(void *p, uint64_t r0, uint64_t r1)
{
  const PatchesCtx *c = p;
  for (uint64_t i = r0; i < r1; i++)
  {
    uint32_t row, col;
    qwen3vl_patch_at((uint32_t)i, c->gw, c->merge, &row, &col);
    vision_extract_patch(c->im, c->row_stride, c->patch, c->p2, row, col, c->lut, c->out + i * c->k);
  }
}

bool qwen3vl_patches(const VisionImage *im, uint32_t patch, uint32_t merge, const float mean[3], const float std[3],
                     float *out, char err[OSMOS_ERR])
{
  const uint32_t side = patch * merge;
  if (!im || !im->rgb || !patch || !merge || !mean || !std || !out || im->width % side || im->height % side)
    return osmos_fail(err, "patches: image %ux%u not whole %u-pixel blocks, or missing buffers", im ? im->width : 0,
                      im ? im->height : 0, side);
  PatchesCtx ctx = {.im = im,
                    .patch = patch,
                    .merge = merge,
                    .gw = im->width / patch,
                    .p2 = patch * patch,
                    .k = 3 * patch * patch,
                    .row_stride = (uint64_t)im->width * 3,
                    .out = out};
  vision_norm_lut(mean, std, ctx.lut);
  const uint64_t n = (uint64_t)(im->height / patch) * ctx.gw;
  cpu_par_rows(n, n >= 2048 ? 512 : n, patches_rows, &ctx);
  return true;
}

/* an axis' two taps and weights at position i of size (transformers' _interpolation_axis_taps_weights, bilinear) */
static void axis(uint32_t i, uint32_t size, uint32_t side, int32_t tap[2], float wt[2])
{
  const float src = (float)i * (float)(side - 1) / (float)(size > 1 ? size - 1 : 1);
  const float fl = floorf(src);
  for (int o = 0; o < 2; o++)
  {
    const int32_t raw = (int32_t)fl + o;
    tap[o] = raw < 0 ? 0 : raw > (int32_t)side - 1 ? (int32_t)side - 1 : raw;
    const float d = fabsf(src - fl - (float)o), v = 1.0f - d;
    wt[o] = v > 0.0f ? v : 0.0f;
  }
}

void qwen3vl_pos_taps(uint32_t gh, uint32_t gw, uint32_t merge, uint32_t side, int32_t *idx, float *wt)
{
  for (uint32_t i = 0; i < gh * gw; i++)
  {
    uint32_t row, col;
    qwen3vl_patch_at(i, gw, merge, &row, &col);
    int32_t ht[2], wt_[2];
    float hw[2], ww[2];
    axis(row, gh, side, ht, hw);
    axis(col, gw, side, wt_, ww);
    vision_pos_taps_2x2(ht, hw, wt_, ww, side, idx + 4 * i, wt + 4 * i);
  }
}

float qwen3vl_inv_freq(uint32_t head_dim, float theta, uint32_t j)
{
  return 1.0f / powf(theta, (float)(2 * j) / (float)(head_dim / 2));
}

void qwen3vl_rope_tables(uint32_t head_dim, float theta, uint32_t n_pos, float *cos_t, float *sin_t)
{
  const uint32_t freqs = head_dim / 4;
  for (uint32_t j = 0; j < freqs; j++)
  {
    const float inv = qwen3vl_inv_freq(head_dim, theta, j);
    for (uint32_t p = 0; p < n_pos; p++)
    {
      const float a = (float)p * inv;
      cos_t[(uint64_t)p * freqs + j] = (float)cos((double)a);
      sin_t[(uint64_t)p * freqs + j] = (float)sin((double)a);
    }
  }
}
