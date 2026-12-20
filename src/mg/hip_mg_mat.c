/* Muse-Glimmer-1.5 projection dispatch (FQ4 W4A8 + W4A16 fallback) and probe hook */
#include "mg_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/run/gpu.h"

bool mg_mm_takes(const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  return t && mm_known(t->type) && mm_fits(t->type, rows, cols);
}

bool mg_mat_fq4_or_fb(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x,
                      const Fq4Act *act, const W4a4Act *w4, uint32_t n, float *y, bool *x16_ready)
{
  const void *mw = mg_w4a4(f, t);
  if (mw && w4 && w4->q)
    return w4a4_mat(mw, rows, cols, w4, n, y, rows, f->st);
  const void *fw = mg_fq4(f, t);
  if (fw && act && act->q)
    return fq4_mat(fw, rows, cols, act, n, y, rows, f->st);
  const void *w = mg_dev(f, t);
  if (mg_mm_takes(t, rows, cols))
  {
    if (x16_ready && *x16_ready)
      return mm_tokens_x16(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
    if (n > MM_MAX_TOKENS && n <= f->x16_rows)
    {
      const bool ok = mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st) &&
                      mm_tokens_x16(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
      if (x16_ready)
        *x16_ready = ok;
      return ok;
    }
    const bool ok = mm_tokens(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false,
                              f->st);
    if (x16_ready)
      *x16_ready = ok && n <= MM_MAX_TOKENS;
    return ok;
  }
  return mv_strided(t->type, w, rows, cols, x, cols, n, y, rows, f->st);
}

bool mg_seen(MgForward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain(f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}
