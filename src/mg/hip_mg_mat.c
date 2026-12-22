/* Muse-Glimmer-1.5 projection dispatch (FQ4 W4A8 + W4A16 fallback) and probe hook */
#include "mg_impl.h"
#include "osmos/gpu/mm.h"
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
  const GpuMatCtx c = {.stream = f->st,
                       .x16 = f->x16,
                       .overflow = f->overflow,
                       .x16_tokens = f->x16_rows,
                       .allow_bf16_mm = false,
                       .prefer_mm_tile = true};
  return gpu_mat_on(&c, t->type, false, mg_dev(f, t), rows, cols, x, cols, n, y, rows, true, x16_ready);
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

bool mg_adapt(MgForward *f, uint32_t row, float *y, uint32_t n)
{
  const uint32_t D = (uint32_t)f->w->geo.n_embd;
  return !f->ad_rows || mg_project(y, f->ad_rows + (uint64_t)row * D, f->ad_strength, n, D, f->st);
}
