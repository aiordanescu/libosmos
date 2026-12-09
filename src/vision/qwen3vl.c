/* osmos/vision/qwen3vl.h: the Qwen-VL processor's size, patches and the encoder's host tables */
#include <math.h>

#include "osmos/cpu/par.h"
#include "osmos/vision/qwen3vl.h"

bool qwen3vl_smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels,
                          uint32_t *h, uint32_t *w, char err[OSMOS_ERR])
{
  if (!height || !width || !factor)
    return osmos_fail(err, "smart_resize: %ux%u, factor %u", width, height, factor);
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
  *h = (uint32_t)hb, *w = (uint32_t)wb;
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
    float *o0 = c->out + i * c->k;
    float *o1 = o0 + c->p2;
    float *o2 = o1 + c->p2;
    const uint8_t *base = c->im->rgb + (uint64_t)row * c->patch * c->row_stride + (uint64_t)col * c->patch * 3;
    for (uint32_t py = 0; py < c->patch; py++, base += c->row_stride)
    {
      const uint8_t *sp = base;
      float *r0p = o0 + (size_t)py * c->patch, *r1p = o1 + (size_t)py * c->patch, *r2p = o2 + (size_t)py * c->patch;
      for (uint32_t px = 0; px < c->patch; px++, sp += 3)
      {
        r0p[px] = c->lut[0][sp[0]];
        r1p[px] = c->lut[1][sp[1]];
        r2p[px] = c->lut[2][sp[2]];
      }
    }
  }
}

bool qwen3vl_patches(const VisionImage *im, uint32_t patch, uint32_t merge, const float mean[3], const float std[3],
                     float *out, char err[OSMOS_ERR])
{
  const uint32_t side = patch * merge;
  if (!im || !im->rgb || !patch || !merge || im->width % side || im->height % side)
    return osmos_fail(err, "patches: image %ux%u not whole %u-pixel blocks", im ? im->width : 0, im ? im->height : 0,
                      side);
  PatchesCtx ctx = {.im = im,
                    .patch = patch,
                    .merge = merge,
                    .gw = im->width / patch,
                    .p2 = patch * patch,
                    .k = 3 * patch * patch,
                    .row_stride = (uint64_t)im->width * 3,
                    .out = out};
  for (int c = 0; c < 3; c++)
  {
    const float m = mean[c] * 255.0f, s = std[c] * 255.0f;
    for (int v = 0; v < 256; v++)
      ctx.lut[c][v] = ((float)v - m) / s;
  }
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
    for (int a = 0; a < 2; a++)
      for (int b = 0; b < 2; b++)
      {
        idx[4 * i + 2 * a + b] = ht[a] * (int32_t)side + wt_[b];
        wt[4 * i + 2 * a + b] = hw[a] * ww[b];
      }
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
