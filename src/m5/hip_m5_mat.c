/* Mistral 5 dense & paired matrix multiplications (m5_impl.h) */
#include "m5_impl.h"

static GpuMatCtx m5_mat_ctx(M5Forward *f, uint32_t cols, uint32_t n)
{
  return (GpuMatCtx){.stream = f->st,
                     .x16 = f->x16,
                     .overflow = f->overflow,
                     .x16_tokens = f->x16_tokens,
                     .allow_bf16_mm = true,
                     .prefer_mm_tile = false,
                     .w4_act = {f->w4_q, f->w4_sx, cols, n}};
}

bool m5_mat(M5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
            bool read)
{
  const GpuMatCtx c = m5_mat_ctx(f, cols, n);
  const bool w4 = m5_is_w4a4(f, t);
  return gpu_mat_one(&c, w4 ? t->type : m5_type(f, t), w4, m5_dev(f, t), rows, cols, x, cols, n, y, rows, read);
}

bool m5_mat_on(M5Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
               bool read, bool *ready)
{
  const GpuMatCtx c = m5_mat_ctx(f, cols, n);
  const bool w4 = m5_is_w4a4(f, t);
  return gpu_mat_on(&c, w4 ? t->type : m5_type(f, t), w4, m5_dev(f, t), rows, cols, x, cols, n, y, rows, read, ready);
}

bool m5_mat_pair(M5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                 float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const GpuMatCtx c = m5_mat_ctx(f, cols, n);
  const bool w4_0 = m5_is_w4a4(f, t0), w4_1 = t1 && m5_is_w4a4(f, t1);
  return gpu_mat_pair(&c, w4_0 ? t0->type : m5_type(f, t0), w4_0, m5_dev(f, t0), rows0, y0, rows0,
                      t1 ? (w4_1 ? t1->type : m5_type(f, t1)) : 0u, w4_1, t1 ? m5_dev(f, t1) : NULL, rows1, y1, rows1,
                      cols, x, cols, n, read, ready);
}
