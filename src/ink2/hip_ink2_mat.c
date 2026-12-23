/* Inkling-2 resident matrix dispatch (ink2_impl.h): Q5_K repack predicate, mm vs mv selection, and norm+x16 pairing */
#include "ink2_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

/* Q5_K dense matrices whose rows are whole MM_TILEs (and cols whole Q5_K blocks) are repacked at upload to Q5_KR;
   token_embd.weight is never repacked (ops_embed reads row-major Q5_K) and non-multiple-of-16 Q5_K matrices stay
   row-major for mv_run */
bool ink2_repacks_q5k(const GgufTensor *t)
{
  return t && t->type == QUANT_Q5_K && t->n_dims == 2 && t->dims[1] % MM_TILE == 0 &&
         t->dims[0] % QUANT_Q5_K_VALUES == 0;
}

uint32_t ink2_type(const GgufTensor *t) { return ink2_repacks_q5k(t) ? QUANT_Q5_KR : t->type; }

bool ink2_is_w4(const Ink2Forward *f, const GgufTensor *t)
{
  return f && gpu_tensor_flagged(f->w->model, f->w4_m, t);
}

uint32_t ink2_dq_type(const Ink2Forward *f, const GgufTensor *t)
{
  if (!f || !f->dq_m || !t)
    return 0;
  const Gguf *m = f->w->model;
  if (t < m->tensors || t >= m->tensors + m->n_tensors)
    return 0;
  return f->dq_m[t - m->tensors];
}

uint32_t ink2_mat_type(const Ink2Forward *f, const GgufTensor *t)
{
  if (ink2_is_w4(f, t))
    return INK2_TYPE_W4A4;
  const uint32_t dq = ink2_dq_type(f, t);
  return dq ? dq : ink2_type(t);
}

/* mm's: its table's types, and BF16 where the model's dense weights are BF16 (f->bf16_mm: Mini's, as released) */
bool ink2_mm_takes(const Ink2Forward *f, uint32_t type, uint32_t rows, uint32_t cols)
{
  if (type == INK2_TYPE_W4A4)
    return false;
  return (mm_known(type) || (type == QTYPE_BF16 && f->bf16_mm)) && mm_fits(type, rows, cols);
}

bool ink2_mv(const GgufTensor *t, const void *w, const float *x, uint32_t n, float *y, void *st)
{
  const uint32_t rows = (uint32_t)t->dims[1], cols = (uint32_t)t->dims[0];
  return mv_strided(ink2_type(t), w, rows, cols, x, cols, n, y, rows, st);
}

bool ink2_mat(Ink2Forward *f, const GgufTensor *t, const void *w, const float *x, uint32_t n, float *y)
{
  const uint32_t rows = (uint32_t)t->dims[1], cols = (uint32_t)t->dims[0];
  const bool w4 = ink2_is_w4(f, t);
  const GpuMatCtx c = {.stream = f->st,
                       .x16 = f->x16,
                       .overflow = f->overflow,
                       .x16_tokens = f->x16_rows,
                       .allow_bf16_mm = f->bf16_mm,
                       .prefer_mm_tile = false,
                       .w4_act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens}};
  const uint32_t dq = ink2_dq_type(f, t);
  return gpu_mat_one(&c, w4 ? t->type : (dq ? dq : ink2_type(t)), w4, w, rows, cols, x, cols, n, y, rows, true);
}

bool ink2_mat2(Ink2Forward *f, const GgufTensor *t0, const void *w0, float *y0, const GgufTensor *t1, const void *w1,
               float *y1, const float *x, uint32_t n, bool ready)
{
  const uint32_t cols = (uint32_t)t0->dims[0], type = ink2_mat_type(f, t0), r0 = (uint32_t)t0->dims[1],
                 r1 = t1 ? (uint32_t)t1->dims[1] : 0;
  if (type == INK2_TYPE_W4A4)
  {
    if (t1 && ink2_mat_type(f, t1) == INK2_TYPE_W4A4 && (uint32_t)t1->dims[0] == cols)
    {
      const W4a4Act act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
      const W4a4Out outs[2] = {{w0, r0, y0, r0}, {w1, r1, y1, r1}};
      return w4a4_quant_x(x, cols, n, cols, &act, f->st) && w4a4_mat_multi(outs, 2, cols, &act, n, f->st);
    }
    return ink2_mat(f, t0, w0, x, n, y0) && (!t1 || ink2_mat(f, t1, w1, x, n, y1));
  }
  if (!ink2_mm_takes(f, type, r0, cols) ||
      (t1 && (ink2_mat_type(f, t1) != type || (uint32_t)t1->dims[0] != cols || !ink2_mm_takes(f, type, r1, cols))))
    return ink2_mat(f, t0, w0, x, n, y0) && (!t1 || ink2_mat(f, t1, w1, x, n, y1));
  if (ready && n <= f->x16_rows)
    return mm_tokens_x16(type, w0, r0, y0, r0, t1 ? w1 : NULL, r1, y1, r1, cols, f->x16, n, f->st);
  return mm_tokens(type, w0, r0, y0, r0, t1 ? w1 : NULL, r1, y1, r1, cols, x, cols, n, f->x16, f->overflow, false,
                   f->st);
}

bool ink2_rms_for(Ink2Forward *f, const GgufTensor *t, const float *x, const float *w, uint32_t n, float *y,
                  bool *ready)
{
  const uint32_t C = (uint32_t)f->w->geo.n_embd;
  const float eps = f->w->geo.rms_eps;
  *ready = n <= f->x16_rows && ink2_mm_takes(f, ink2_mat_type(f, t), (uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  return *ready ? ops_rms_x16(x, C, C, w, eps, n, y, C, f->x16, f->overflow, f->st)
                : ops_rms(x, C, C, w, eps, n, y, C, f->st);
}
