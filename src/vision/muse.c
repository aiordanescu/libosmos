/* osmos/vision/muse.h: Muse-Glimmer-1.5 ViT-G/14 host resize, sparse window perm, bilinear pos taps & patches */
#include <math.h>

#include "osmos/cpu/par.h"
#include "osmos/vision/muse.h"
#include "vision_host.h"

bool muse_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t max_pixels, uint32_t *h, uint32_t *w,
                 char err[OSMOS_ERR])
{
  const uint64_t tok_px = (uint64_t)factor * factor;
  if (!height || !width || !factor || max_pixels < tok_px || !h || !w)
    return osmos_fail(err, "muse_resize: %ux%u, factor %u, max_pixels %llu", width, height, factor,
                      (unsigned long long)max_pixels);
  /* Meta transformers get_aspect_ratio_preserving_size / llama.cpp muse_glimmer_grid_size:
     4-candidate (floor/ceil) grid search minimizing aspect-ratio distortion, breaking ties by larger token count */
  const uint64_t max_tokens = max_pixels / tok_px;
  const uint64_t max_side_tok = VISION_IMAGE_SIDE_MAX / factor;
  double i_nph = (double)height / (double)factor;
  double i_npw = (double)width / (double)factor;
  const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
  if (i_nph * i_npw > (double)max_tokens)
  {
    i_nph = sqrt((double)max_tokens / ratio);
    i_npw = i_nph * ratio;
  }
  const int64_t hs[2] = {(int64_t)floor(i_nph), (int64_t)ceil(i_nph)};
  const int64_t ws[2] = {(int64_t)floor(i_npw), (int64_t)ceil(i_npw)};
  const double target_ar = (double)height / (double)width;
  int64_t best_nph = -1, best_npw = -1;
  double best_d = 0.0;
  for (int a = 0; a < 2; a++)
  {
    for (int b = 0; b < 2; b++)
    {
      const int64_t nph = hs[a], npw = ws[b];
      if (nph < 1 || npw < 1 || (uint64_t)nph > max_side_tok || (uint64_t)npw > max_side_tok ||
          (uint64_t)nph > max_tokens / (uint64_t)npw)
        continue;
      const double d = fabs((double)nph / (double)npw - target_ar);
      const uint64_t nt = (uint64_t)nph * (uint64_t)npw;
      const uint64_t best_nt = best_nph > 0 ? (uint64_t)best_nph * (uint64_t)best_npw : 0ull;
      if (best_nph < 0 || d < best_d || (d == best_d && nt > best_nt))
        best_nph = nph, best_npw = npw, best_d = d;
    }
  }
  if (best_nph < 0)
  {
    best_nph = (int64_t)llround(i_nph);
    best_npw = (int64_t)llround(i_npw);
    if (best_nph < 1)
      best_nph = 1;
    if (best_npw < 1)
      best_npw = 1;
    if ((uint64_t)best_nph > max_side_tok)
      best_nph = (int64_t)max_side_tok;
    if ((uint64_t)best_npw > max_side_tok)
      best_npw = (int64_t)max_side_tok;
    if ((uint64_t)best_nph > max_tokens / (uint64_t)best_npw)
    {
      if (best_nph >= best_npw)
        best_nph = (int64_t)(max_tokens / (uint64_t)best_npw);
      else
        best_npw = (int64_t)(max_tokens / (uint64_t)best_nph);
    }
  }
  const uint64_t hb = (uint64_t)best_nph * factor, wb = (uint64_t)best_npw * factor;
  if (!hb || !wb || hb > VISION_IMAGE_SIDE_MAX || wb > VISION_IMAGE_SIDE_MAX || hb * wb > max_pixels)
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
