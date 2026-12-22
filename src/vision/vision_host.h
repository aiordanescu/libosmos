#ifndef OSMOS_VISION_HOST_H
#define OSMOS_VISION_HOST_H
/* private host-side pixel normalization LUT, patch extraction, and 2x2 bilinear tap combiner
   shared by src/vision/qwen3vl.c and src/vision/muse.c */
#include <stdint.h>

#include "osmos/vision/image.h"

static inline void vision_norm_lut(const float mean[3], const float std[3], float lut[3][256])
{
  for (int c = 0; c < 3; c++)
  {
    const float m = mean[c] * 255.0f, s = std[c] * 255.0f;
    for (int v = 0; v < 256; v++)
      lut[c][v] = ((float)v - m) / s;
  }
}

static inline void vision_extract_patch(const VisionImage *im, uint64_t row_stride, uint32_t patch, uint32_t p2,
                                        uint32_t row, uint32_t col, const float lut[3][256], float *dst)
{
  float *o0 = dst, *o1 = o0 + p2, *o2 = o1 + p2;
  const uint8_t *base = im->rgb + (uint64_t)row * patch * row_stride + (uint64_t)col * patch * 3;
  for (uint32_t py = 0; py < patch; py++, base += row_stride)
  {
    const uint8_t *sp = base;
    float *r0p = o0 + (size_t)py * patch, *r1p = o1 + (size_t)py * patch, *r2p = o2 + (size_t)py * patch;
    for (uint32_t px = 0; px < patch; px++, sp += 3)
    {
      r0p[px] = lut[0][sp[0]];
      r1p[px] = lut[1][sp[1]];
      r2p[px] = lut[2][sp[2]];
    }
  }
}

static inline void vision_pos_taps_2x2(const int32_t ht[2], const float hw[2], const int32_t wt[2], const float ww[2],
                                       uint32_t side, int32_t *idx, float *out_wt)
{
  for (int a = 0; a < 2; a++)
    for (int b = 0; b < 2; b++)
    {
      idx[2 * a + b] = ht[a] * (int32_t)side + wt[b];
      out_wt[2 * a + b] = hw[a] * ww[b];
    }
}

#endif
