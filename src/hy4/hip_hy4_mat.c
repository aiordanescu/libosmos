/* Hy4 dense, paired, joint, and per-head matrix multiplications (hy4_impl.h) */
#include "hy4_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

bool hy4_is_w4(const Hy4Forward *f, const GgufTensor *t)
{
  return f && gpu_tensor_flagged(f->w->model, f->w4_m, t);
}

bool hy4_mm_ok(const Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  const uint32_t ty = t ? hy4_type(f, t) : 0u;
  return t && !hy4_is_w4(f, t) && mm_known(ty) && mm_fits(ty, rows, cols);
}

static GpuMatCtx hy4_mat_ctx(Hy4Forward *f, uint32_t cols)
{
  return (GpuMatCtx){.stream = f->st,
                     .x16 = f->x16,
                     .overflow = f->overflow,
                     .x16_tokens = f->x16_tokens,
                     .allow_bf16_mm = false,
                     .prefer_mm_tile = false,
                     .w4_act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens}};
}

bool hy4_mat_raw(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                 float *y, bool read)
{
  const GpuMatCtx c = hy4_mat_ctx(f, cols);
  return gpu_mat_one(&c, type, false, w, rows, cols, x, cols, n, y, rows, read);
}

bool hy4_mat(Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read)
{
  const GpuMatCtx c = hy4_mat_ctx(f, cols);
  const bool w4 = hy4_is_w4(f, t);
  return gpu_mat_one(&c, w4 ? t->type : hy4_type(f, t), w4, hy4_dev(f, t), rows, cols, x, cols, n, y, rows, read);
}

bool hy4_mat_on(Hy4Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
                bool read, bool *ready)
{
  const GpuMatCtx c = hy4_mat_ctx(f, cols);
  const bool w4 = hy4_is_w4(f, t);
  return gpu_mat_on(&c, w4 ? t->type : hy4_type(f, t), w4, hy4_dev(f, t), rows, cols, x, cols, n, y, rows, read, ready);
}

bool hy4_mat_pair(Hy4Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const GpuMatCtx c = hy4_mat_ctx(f, cols);
  const bool w4_0 = hy4_is_w4(f, t0), w4_1 = t1 ? hy4_is_w4(f, t1) : false;
  return gpu_mat_pair(&c, w4_0 ? t0->type : hy4_type(f, t0), w4_0, hy4_dev(f, t0), rows0, y0, rows0,
                      t1 ? (w4_1 ? t1->type : hy4_type(f, t1)) : 0u, w4_1, t1 ? hy4_dev(f, t1) : NULL, rows1, y1,
                      rows1, cols, x, cols, n, read, ready);
}

bool hy4_joint(Hy4Forward *f, const GpuJoint *j, uint32_t cols, const float *x, float *out)
{
  const W4a4Act act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
  return gpu_joint_flat(j, &act, cols, x, out, f->st);
}

bool hy4_joint_n(Hy4Forward *f, const GpuJoint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts)
{
  const W4a4Act act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
  return gpu_joint_run(j, &act, cols, x, n, dsts, f->st);
}

bool hy4_heads_mm(Hy4Forward *f, const void *const *tab, uint32_t heads, uint32_t rows, uint32_t cols, const float *x,
                  uint32_t xs, uint32_t xh, uint32_t n, float *y, uint32_t ys, const uint32_t *yo)
{
  bool ok = true;
  for (uint32_t a = 0; ok && a < n; a += MM_MAX_TOKENS)
  {
    const uint32_t c = n - a < MM_MAX_TOKENS ? n - a : MM_MAX_TOKENS;
    const uint32_t c16 = (c + MM_TILE - 1) / MM_TILE * MM_TILE;
    const uint32_t stride = c16 * cols;
    bool hm_ok = (f->hm_heads == heads && f->hm_c == c && f->hm_stride == stride);
    if (!hm_ok)
    {
      hm_ok = hy4_head_meta(f->hcnt, f->head_xo, heads, (int32_t)c, stride, f->st);
      if (hm_ok)
        f->hm_heads = heads, f->hm_c = c, f->hm_stride = stride;
    }
    ok = mm_x16_heads(x + (uint64_t)a * xs, xs, c, heads, xh, cols, f->x16, f->overflow, f->st) && hm_ok &&
         mm_group(QTYPE_Q8_0, tab, f->hcnt, heads, c, rows, cols, f->x16, f->head_xo, cols, y + (uint64_t)a * ys, yo,
                  ys, f->st);
  }
  return ok;
}
