#include "ds4_impl.h"

/* a weight's product by its type alone: mm for the quantized types (mm_tokens: MM_MAX_TOKENS a launch through the one
   x16, each token's sums its own), the matvec for the rest (past MV_MAX_TOKENS its wide tiles: n-invariant) */
bool fwd_mat(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t xs,
             uint32_t n, float *y, uint32_t ys)
{
  return fwd_mat_ready(f, t, w, rows, cols, x, xs, n, y, ys, false);
}

static W4a4Act w4_act_for(const Forward *f, uint32_t cols, void *stream)
{
  if (stream)
    return (W4a4Act){f->w4_s2_q, f->w4_s2_sx, cols, 2u};
  return (W4a4Act){f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
}

/* two matrices of one type on the same x (the shared expert's gate and up; q_a and kv): the x16 once and both in one
   launch (mm_run2: each the bits of fwd_mat alone); a type without mm, or two types, as fwd_mat each */
bool fwd_mat2_on(Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
                 const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
                 const float *x, uint32_t xs, uint32_t n, bool ready, void *stream)
{
  const uint32_t ty0 = fwd_type(f, t0), ty1 = fwd_type(f, t1);
  if (ty0 == DS4_TYPE_W4A4 && ty1 == DS4_TYPE_W4A4)
  {
    const W4a4Act act = w4_act_for(f, cols, stream);
    const W4a4Out outs[2] = {{w0, rows0, y0, ys0}, {w1, rows1, y1, ys1}};
    return w4a4_quant_x(x, xs, n, cols, &act, stream) && w4a4_mat_multi(outs, 2, cols, &act, n, stream);
  }
  const bool m0 = fwd_mm_takes(ty0, rows0, cols), m1 = fwd_mm_takes(ty1, rows1, cols);
  if (m0 && m1 && ty0 == ty1)
    return mm_tokens(ty0, w0, rows0, y0, ys0, w1, rows1, y1, ys1, cols, x, xs, n, f->b.x16, f->ovf_dev, ready, stream);
  return fwd_mat_ready_on(f, t0, w0, rows0, cols, x, xs, n, y0, ys0, m0 && ready, stream) &&
         fwd_mat_ready_on(f, t1, w1, rows1, cols, x, xs, n, y1, ys1, m1 && ready && (!m0 || n <= MM_MAX_TOKENS),
                          stream);
}

bool fwd_mat2(Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
              const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
              const float *x, uint32_t xs, uint32_t n, bool ready)
{
  return fwd_mat2_on(f, t0, w0, rows0, y0, ys0, t1, w1, rows1, y1, ys1, cols, x, xs, n, ready, NULL);
}

/* fwd_mat on an x whose x16 may be in f->b.x16 already (`ready`: an op wrote it beside x - ops_*_x16): the conversion
   skipped within one x16's tokens */
bool fwd_mat_ready_on(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                      uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready, void *stream)
{
  const uint32_t type = fwd_type(f, t);
  if (type == DS4_TYPE_W4A4)
  {
    const W4a4Act act = w4_act_for(f, cols, stream);
    return w4a4_quant_x(x, xs, n, cols, &act, stream) && w4a4_mat(w, rows, cols, &act, n, y, ys, stream);
  }
  if (!fwd_mm_takes(type, rows, cols))
    return mv_strided(type, w, rows, cols, x, xs, n, y, ys, stream);
  return mm_tokens(type, w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->b.x16, f->ovf_dev, ready, stream);
}

bool fwd_mat_ready(Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready)
{
  return fwd_mat_ready_on(f, t, w, rows, cols, x, xs, n, y, ys, ready, NULL);
}
