/* Mistral 5 dense & paired matrix multiplications (m5_impl.h) */
#include "m5_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"

bool m5_mat(M5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
            bool read)
{
  const uint32_t ty = m5_type(f, t);
  if (ty == M5_TYPE_W4A4)
  {
    const W4a4Act act = {f->w4_q, f->w4_sx, cols, n};
    return w4a4_quant_x(x, cols, n, cols, &act, f->st) && w4a4_mat(m5_dev(f, t), rows, cols, &act, n, y, rows, f->st);
  }
  if (read && m5_mm_known(ty) && mm_fits(ty, rows, cols))
    return mm_tokens(ty, m5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false,
                     f->st);
  return mv_strided(ty, m5_dev(f, t), rows, cols, x, cols, n, y, rows, f->st);
}

bool m5_mat_on(M5Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
               bool read, bool *ready)
{
  const uint32_t ty = m5_type(f, t);
  if (ty == M5_TYPE_W4A4)
    return m5_mat(f, t, rows, cols, x, n, y, read);
  if (!(read && m5_mm_known(ty) && mm_fits(ty, rows, cols)))
    return m5_mat(f, t, rows, cols, x, n, y, read);
  if (n <= f->x16_tokens)
  {
    const bool ok = (*ready || mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st)) &&
                    mm_tokens_x16(ty, m5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
    *ready = ok;
    return ok;
  }
  const bool ok =
      mm_tokens(ty, m5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false, f->st);
  *ready = false;
  return ok;
}

bool m5_mat_pair(M5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                 float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const uint32_t ty0 = m5_type(f, t0), ty1 = t1 ? m5_type(f, t1) : 0u;
  if (t1 && ty0 == M5_TYPE_W4A4 && ty1 == M5_TYPE_W4A4)
  {
    const W4a4Act act = {f->w4_q, f->w4_sx, cols, n};
    const W4a4Out outs[2] = {{m5_dev(f, t0), rows0, y0, rows0}, {m5_dev(f, t1), rows1, y1, rows1}};
    return w4a4_quant_x(x, cols, n, cols, &act, f->st) && w4a4_mat_multi(outs, 2, cols, &act, n, f->st);
  }
  const bool both =
      t1 && read && ty1 == ty0 && m5_mm_known(ty0) && mm_fits(ty0, rows0, cols) && mm_fits(ty1, rows1, cols);
  if (!both)
    return m5_mat_on(f, t0, rows0, y0, x, cols, n, read, ready) &&
           (!t1 || m5_mat_on(f, t1, rows1, y1, x, cols, n, read, ready));
  if (n <= f->x16_tokens)
  {
    const bool ok = (*ready || mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st)) &&
                    mm_tokens_x16(ty0, m5_dev(f, t0), rows0, y0, rows0, m5_dev(f, t1), rows1, y1, rows1, cols, f->x16,
                                  n, f->st);
    *ready = ok;
    return ok;
  }
  const bool ok = mm_tokens(ty0, m5_dev(f, t0), rows0, y0, rows0, m5_dev(f, t1), rows1, y1, rows1, cols, x, cols, n,
                            f->x16, f->overflow, false, f->st);
  *ready = false;
  return ok;
}
