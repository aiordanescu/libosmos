#ifndef OSMOS_VISION_QWEN3VL_H
#define OSMOS_VISION_QWEN3VL_H
/* the Qwen-VL image processor and the qwen3vl encoder's host-side tables, as transformers 5.27 computes them
   (Qwen2VLImageProcessorFast, Qwen4MoeVisionModel; Qwen3.8-Flash-Next's Qwen4ExpVisionModel the same): the size an
   image is resized to, its patches in the merger's order, the learned position table's taps, the rotary tables */
#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/vision/image.h"

#define QWEN3VL_TEMPORAL 2       /* an image's frames a patch (the frame twice: Conv3d's two temporal slices summed) */
#define QWEN3VL_ASPECT_MAX 200.0 /* smart_resize's refusal: a side over 200 times the other */

/* the size (*h, *w) an image of height x width is resized to: each side a multiple of factor (patch x merge), the
   pixels between min_pixels and max_pixels as transformers' smart_resize places them (false, why said: a side 0, an
   aspect past QWEN3VL_ASPECT_MAX, or no size within the bounds) */
bool qwen3vl_smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels,
                          uint32_t *h, uint32_t *w, char err[OSMOS_ERR]);

/* im's patches (its sides multiples of patch x merge), (h / patch) x (w / patch) rows of 3 patch patch values - a
   row's channel, then pixel row, then pixel column - each ((float)p - 255 mean[c]) / (255 std[c]), the rows in the
   merger's order: each merge x merge block of patches together, the blocks row by row */
bool qwen3vl_patches(const VisionImage *im, uint32_t patch, uint32_t merge, const float mean[3], const float std[3],
                     float *out, char err[OSMOS_ERR]);

/* patch i's (in the merger's order) row and column in a grid gw patches wide */
static inline void qwen3vl_patch_at(uint32_t i, uint32_t gw, uint32_t merge, uint32_t *row, uint32_t *col)
{
  const uint32_t mm = merge * merge, block = i / mm, in = i % mm, bw = gw / merge;
  *row = block / bw * merge + in / merge;
  *col = block % bw * merge + in % merge;
}

/* the learned position table (side x side rows) resampled to a gh x gw grid, bilinear, corners aligned: patch i's 4
   rows of it (idx[4 i ..]) and their weights (wt[4 i ..]) */
void qwen3vl_pos_taps(uint32_t gh, uint32_t gw, uint32_t merge, uint32_t side, int32_t *idx, float *wt);

/* the rotary's inverse frequency j (of head_dim / 4) */
float qwen3vl_inv_freq(uint32_t head_dim, float theta, uint32_t j);
/* the rotary angles' cos and sin at positions 0 .. n_pos - 1: [n_pos][freqs] each, freqs = head_dim / 4 (a head's
   first quarter turned by its row, the second by its column; its second half the first's partner) */
void qwen3vl_rope_tables(uint32_t head_dim, float theta, uint32_t n_pos, float *cos_t, float *sin_t);

#endif

/*
qwen3vl_smart_resize
  transformers' smart_resize (qwen2_vl/image_processing_qwen2_vl.py) in double: each side rounded to the factor (Python's
  round: half to even); past max_pixels both scaled by sqrt(h w / max) and floored to the factor (a side at least the
  factor); under min_pixels scaled up and ceiled. Qwen's preprocessor_config (both models): factor 32, min 65,536
  (shortest_edge), max 16,777,216 (longest_edge).

qwen3vl_patches
  the processor's patchify: (x - 127.5) / 127.5 for mean = std = 0.5 (its fused rescale and normalize, F32). its rows
  are 3 x 16 x 16 = 768 values, one temporal slice: the processor repeats a frame QWEN3VL_TEMPORAL times, and the
  encoder takes the frame once against the two slices' summed weights.

qwen3vl_pos_taps
  transformers' get_vision_interpolation_indices_and_weights (bilinear, align_corners): src = i (side - 1) /
  max(size - 1, 1) in F32, the taps floor(src) and floor(src) + 1 (clamped to side - 1), each weight max(0, 1 -
  |src - tap|), a row's and a column's multiplied; idx row tap * side + column tap, in the order (h0 w0, h0 w1, h1 w0,
  h1 w1).

qwen3vl_rope_tables
  Qwen4MoeVisionRotaryEmbedding ("axial"): inv_freq[j] = 1 / theta^(2j / (head_dim / 2)) (F32), the angle p
  inv_freq[j] in F32, its cos and sin rounded from double.
*/
