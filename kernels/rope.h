// a rotation's pair (i, i + dim / 2) at position pos (include/osmos/gpu/q4x_ops.h's Q4xRope): its cos and sin - the
// plain rotation's own bits (theta_i a running product of theta_scale, ggml's rope cache), or YaRN's interpolation
// and magnitude (llama.cpp's rope_multi and rope_yarn)
#pragma once

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

// pair i's rotary position: the cell's (pos, a text token's) or, with a table, the token's row of it (mpos: its
// (t, h, w), the axis rope.axis[i]'s - interleaved M-RoPE: an image's rows, the text after them)
__device__ __attribute__((always_inline)) inline float rope_at(const Q4xRope& r, const int32_t* mpos, float pos,
                                                               uint32_t i) {
  return mpos ? (float) mpos[r.axis[i]] : pos;
}

__device__ __attribute__((always_inline)) inline void rope_cs(const Q4xRope& r, float pos, uint32_t i, float* c,
                                                              float* s) {
  if (r.theta == Q4X_THETA_HF) {  // transformers': the angle pos x inv_freq; YaRN's mix of it and its 1 / factor
    const float inv = r.inv_freq[i];  // (q4x_rope's, on the host: compute_default_rope_parameters' inv_freq)
    float th = pos * inv;
    if (r.ext_factor != 0.0f) {
      const float y = ((float) i - r.corr_lo) / fmaxf(0.001f, r.corr_hi - r.corr_lo);
      const float extra = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * r.ext_factor;
      th = pos * (inv * r.freq_scale * (1.0f - extra) + inv * extra);
    }
    *c = cosf(th) * r.mscale, *s = sinf(th) * r.mscale;
    return;
  }
  if (r.ext_factor == 0.0f) {  // the plain rotation: theta_i the running product, as ggml's rope cache builds it
    float theta = pos;
    for (uint32_t j = 0; j < i; j++) theta *= r.theta_scale;
    *c = cosf(theta), *s = sinf(theta);
    return;
  }
  // YaRN's: theta_i pos theta_scale^i as llama.cpp's GPU rope forms it (at a million positions an F32 angle's last
  // bit is ~0.06 rad - the reference's own rounding, not a running product's)
  const float theta = pos * powf(r.theta_scale, (float) i);
  const float y = ((float) i - r.corr_lo) / fmaxf(0.001f, r.corr_hi - r.corr_lo);
  const float mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * r.ext_factor;
  const float th = r.freq_scale * theta * (1 - mix) + theta * mix;
  *c = cosf(th) * r.mscale, *s = sinf(th) * r.mscale;
}
