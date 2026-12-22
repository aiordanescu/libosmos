/* osmos/vision/muse.h: Muse-Glimmer-1.5 ViT-G/14 host resize, sparse window perm, bilinear pos taps & patches */
#include <math.h>

#include "osmos/cpu/par.h"
#include "osmos/vision/muse.h"
#include "vision_host.h"

bool muse_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t max_pixels, uint32_t *h, uint32_t *w,
                 char err[OSMOS_ERR])
{
  if (!height || !width || !factor || max_pixels < (uint64_t)factor * factor || !h || !w)
    return osmos_fail(err, "muse_resize: %ux%u, factor %u, max_pixels %llu", width, height, factor,
                      (unsigned long long)max_pixels);
  const double hd = (double)height, wd = (double)width, f = (double)factor;
  double hb = fmax(f, nearbyint(hd / f) * f);
  double wb = fmax(f, nearbyint(wd / f) * f);
  if (hb * wb > (double)max_pixels)
  {
    const double beta = sqrt(hd * wd / (double)max_pixels);
    hb = fmax(f, floor(hd / beta / f) * f);
    wb = fmax(f, floor(wd / beta / f) * f);
    while (hb * wb > (double)max_pixels && (hb > f || wb > f))
    {
      if (hb >= wb && hb > f)
        hb -= f;
      else
        wb -= f;
    }
  }
  if (hb < f || wb < f || hb > VISION_IMAGE_SIDE_MAX || wb > VISION_IMAGE_SIDE_MAX || hb * wb > (double)max_pixels)
    return osmos_fail(err, "muse_resize: image %ux%u does not fit max_pixels %llu", width, height,
                      (unsigned long long)max_pixels);
  *h = (uint32_t)hb, *w = (uint32_t)wb;
  return true;
}

void muse_sp_perm(uint32_t gh, uint32_t gw, uint32_t win, int32_t *sp_perm, int32_t *inv_perm, int32_t *rpos_w,
                  int32_t *rpos_h, int32_t *win_lo, int32_t *win_hi)
{
  const uint32_t nw_h = (gh + win - 1u) / win, nw_w = (gw + win - 1u) / win;
  uint32_t cur = 0;
  for (uint32_t wy = 0; wy < nw_h; wy++)
  {
    for (uint32_t wx = 0; wx < nw_w; wx++)
    {
      const uint32_t lo = cur;
      for (uint32_t hh = 0; hh < win; hh++)
      {
        const uint32_t gy = wy * win + hh;
        if (gy >= gh)
          break;
        for (uint32_t ww = 0; ww < win; ww++)
        {
          const uint32_t gx = wx * win + ww;
          if (gx >= gw)
            break;
          const int32_t orig = (int32_t)(gy * gw + gx);
          if (sp_perm)
            sp_perm[cur] = orig;
          if (inv_perm)
            inv_perm[orig] = (int32_t)cur;
          if (rpos_w)
            rpos_w[cur] = (int32_t)(gx + 1u);
          if (rpos_h)
            rpos_h[cur] = (int32_t)(gy + 1u);
          cur++;
        }
      }
      if (win_lo && win_hi)
        for (uint32_t t = lo; t < cur; t++)
          win_lo[t] = (int32_t)lo, win_hi[t] = (int32_t)cur;
    }
  }
}

typedef struct MusePatchesCtx
{
  const VisionImage *im;
  const int32_t *sp_perm;
  uint32_t patch, gw, p2, k;
  uint64_t row_stride;
  float lut[3][256];
  float *out;
} MusePatchesCtx;

static void muse_patches_rows(void *p, uint64_t r0, uint64_t r1)
{
  const MusePatchesCtx *c = p;
  for (uint64_t i = r0; i < r1; i++)
  {
    const uint32_t orig = (uint32_t)c->sp_perm[i];
    const uint32_t row = orig / c->gw, col = orig % c->gw;
    vision_extract_patch(c->im, c->row_stride, c->patch, c->p2, row, col, c->lut, c->out + i * c->k);
  }
}

bool muse_patches(const VisionImage *im, uint32_t patch, const int32_t *sp_perm, const float mean[3],
                  const float std[3], float *out, char err[OSMOS_ERR])
{
  if (!im || !im->rgb || !patch || !sp_perm || !mean || !std || !out || im->width % patch || im->height % patch)
    return osmos_fail(err, "muse_patches: image %ux%u not whole %u-pixel patches, or missing buffers",
                      im ? im->width : 0, im ? im->height : 0, patch);
  MusePatchesCtx ctx = {.im = im,
                        .sp_perm = sp_perm,
                        .patch = patch,
                        .gw = im->width / patch,
                        .p2 = patch * patch,
                        .k = 3u * patch * patch,
                        .row_stride = (uint64_t)im->width * 3,
                        .out = out};
  vision_norm_lut(mean, std, ctx.lut);
  const uint64_t n = (uint64_t)(im->height / patch) * ctx.gw;
  cpu_par_rows(n, n >= 2048 ? 512 : n, muse_patches_rows, &ctx);
  return true;
}

/* half-pixel bilinear axis (align_corners=false), matching ggml_interpolate(..., GGML_SCALE_MODE_BILINEAR) */
static void axis_half_pixel(uint32_t i, uint32_t size, uint32_t side, int32_t tap[2], float wt[2])
{
  const float src = ((float)i + 0.5f) * (float)side / (float)size - 0.5f;
  const float fl = floorf(src);
  const float dx = src - fl;
  const int32_t x0 = (int32_t)fl, x1 = x0 + 1;
  const int32_t hi = (int32_t)side - 1;
  tap[0] = x0 < 0 ? 0 : (x0 > hi ? hi : x0);
  tap[1] = x1 < 0 ? 0 : (x1 > hi ? hi : x1);
  wt[0] = 1.0f - dx;
  wt[1] = dx;
}

void muse_pos_taps(uint32_t gh, uint32_t gw, uint32_t side, const int32_t *sp_perm, int32_t *idx, float *wt)
{
  const uint32_t n = gh * gw;
  for (uint32_t t = 0; t < n; t++)
  {
    const uint32_t orig = (uint32_t)sp_perm[t];
    const uint32_t row = orig / gw, col = orig % gw;
    int32_t ht[2], wt_[2];
    float hw[2], ww[2];
    axis_half_pixel(row, gh, side, ht, hw);
    axis_half_pixel(col, gw, side, wt_, ww);
    vision_pos_taps_2x2(ht, hw, wt_, ww, side, idx + 4 * t, wt + 4 * t);
  }
}
