/* osmos/vision/pixtral.h: Pixtral image resize, 2-D even/odd RoPE tables, and img_break/img_end row interleaving */
#include <math.h>
#include <string.h>

#include "osmos/vision/image.h"
#include "osmos/vision/pixtral.h"

bool pixtral_resize(uint32_t height, uint32_t width, uint32_t factor, uint32_t max_side, uint64_t max_pixels,
                    uint32_t *h, uint32_t *w, char err[OSMOS_ERR])
{
  if (!height || !width || !factor || !max_side || !max_pixels || !h || !w)
    return osmos_fail(err, "pixtral_resize: invalid dimensions or bounds");
  double hd = (double)height, wd = (double)width;
  const double longest = hd > wd ? hd : wd;
  if (longest > (double)max_side)
  {
    const double ratio = (double)max_side / longest;
    hd = floor(hd * ratio + 0.5);
    wd = floor(wd * ratio + 0.5);
    if (hd < 1.0)
      hd = 1.0;
    if (wd < 1.0)
      wd = 1.0;
  }
  uint64_t hh = ((uint64_t)hd - 1ull) / factor + 1ull;
  uint64_t ww = ((uint64_t)wd - 1ull) / factor + 1ull;
  uint64_t rh = hh * factor, rw = ww * factor;
  if (rh * rw > max_pixels)
  {
    const double beta = sqrt((double)(rh * rw) / (double)max_pixels);
    const double fh = floor((double)rh / beta / (double)factor) * (double)factor;
    const double fw = floor((double)rw / beta / (double)factor) * (double)factor;
    rh = fh >= (double)factor ? (uint64_t)fh : factor;
    rw = fw >= (double)factor ? (uint64_t)fw : factor;
    while (rh * rw > max_pixels && (rh > factor || rw > factor))
    {
      if (rh >= rw && rh > factor)
        rh -= factor;
      else
        rw -= factor;
    }
  }
  if (!rh || !rw || rh > VISION_IMAGE_SIDE_MAX || rw > VISION_IMAGE_SIDE_MAX || rh * rw > max_pixels)
    return osmos_fail(err, "pixtral_resize: image %ux%u does not fit max_pixels %llu", width, height,
                      (unsigned long long)max_pixels);
  *h = (uint32_t)rh, *w = (uint32_t)rw;
  return true;
}

void pixtral_rope_tables(uint32_t head_dim, float theta, uint32_t n_pos, float *cos_h, float *sin_h, float *cos_w,
                         float *sin_w)
{
  const uint32_t freqs = head_dim / 4u;
  for (uint32_t j = 0; j < freqs; j++)
  {
    const float inv_h = 1.0f / powf(theta, (float)(4u * j) / (float)head_dim);
    const float inv_w = 1.0f / powf(theta, (float)(4u * j + 2u) / (float)head_dim);
    for (uint32_t p = 0; p < n_pos; p++)
    {
      const double ah = (double)((float)p * inv_h);
      const double aw = (double)((float)p * inv_w);
      cos_h[(uint64_t)p * freqs + j] = (float)cos(ah);
      sin_h[(uint64_t)p * freqs + j] = (float)sin(ah);
      cos_w[(uint64_t)p * freqs + j] = (float)cos(aw);
      sin_w[(uint64_t)p * freqs + j] = (float)sin(aw);
    }
  }
}

void pixtral_interleave(const float *in, uint32_t hm, uint32_t wm, uint32_t dim, const float *img_break,
                        const float *img_end, float *out)
{
  const size_t row_bytes = (size_t)dim * sizeof(float);
  for (uint32_t r = 0; r < hm; r++)
  {
    float *dst = out + (size_t)r * (wm + 1u) * dim;
    memcpy(dst, in + (size_t)r * wm * dim, (size_t)wm * row_bytes);
    memcpy(dst + (size_t)wm * dim, (r + 1u < hm) ? img_break : img_end, row_bytes);
  }
}
