/* Hy4 dense, paired, joint, and per-head matrix multiplications (hy4_impl.h) */
#include "hy4_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"

bool hy4_is_w4(const Hy4Forward *f, const GgufTensor *t)
{
  if (!f || !f->w4_m || !t)
    return false;
  const Gguf *m = f->w->model;
  return t >= m->tensors && t < m->tensors + m->n_tensors && f->w4_m[t - m->tensors] != 0;
}

uint32_t hy4_mat_type(const Hy4Forward *f, const GgufTensor *t)
{
  return hy4_is_w4(f, t) ? HY4_TYPE_W4A4 : t->type;
}

static bool mat(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                float *y, bool read)
{
  if (type == HY4_TYPE_W4A4)
  {
    const W4a4Act act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
    return w4a4_quant_x(x, cols, n, cols, &act, f->st) && w4a4_mat(w, rows, cols, &act, n, y, rows, f->st);
  }
  if (read && mm_known(type) && mm_fits(type, rows, cols))
    return mm_tokens(type, w, rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false, f->st);
  return mv_strided(type, w, rows, cols, x, cols, n, y, rows, f->st);
}

bool hy4_mat_raw(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                 float *y, bool read)
{
  return mat(f, type, w, rows, cols, x, n, y, read);
}

bool hy4_mat(Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read)
{
  return mat(f, hy4_mat_type(f, t), hy4_dev(f, t), rows, cols, x, n, y, read);
}

bool hy4_mat_on(Hy4Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols, uint32_t n,
                bool read, bool *ready)
{
  const uint32_t type = hy4_mat_type(f, t);
  if (!(read && mm_known(type) && mm_fits(type, rows, cols)))
    return mat(f, type, hy4_dev(f, t), rows, cols, x, n, y, read);
  if (n <= f->x16_tokens)
  {
    const bool ok = (*ready || mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st)) &&
                    mm_tokens_x16(type, hy4_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
    *ready = ok;
    return ok;
  }
  const bool ok = mm_tokens(type, hy4_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16,
                            f->overflow, false, f->st);
  *ready = false;
  return ok;
}

bool hy4_mat_pair(Hy4Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const uint32_t ty0 = hy4_mat_type(f, t0), ty1 = t1 ? hy4_mat_type(f, t1) : 0;
  if (ty0 == HY4_TYPE_W4A4)
  {
    if (t1 && ty1 == HY4_TYPE_W4A4)
    {
      const W4a4Act act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
      const W4a4Out outs[2] = {{hy4_dev(f, t0), rows0, y0, rows0}, {hy4_dev(f, t1), rows1, y1, rows1}};
      return w4a4_quant_x(x, cols, n, cols, &act, f->st) && w4a4_mat_multi(outs, 2, cols, &act, n, f->st);
    }
    return mat(f, ty0, hy4_dev(f, t0), rows0, cols, x, n, y0, read) &&
           (!t1 || hy4_mat_on(f, t1, rows1, y1, x, cols, n, read, ready));
  }
  const bool both = t1 && read && ty1 == ty0 && mm_known(ty0) && mm_fits(ty0, rows0, cols) &&
                    mm_fits(ty1, rows1, cols);
  if (!both)
    return hy4_mat_on(f, t0, rows0, y0, x, cols, n, read, ready) &&
           (!t1 || hy4_mat_on(f, t1, rows1, y1, x, cols, n, read, ready));
  if (n <= f->x16_tokens)
  {
    const bool ok = (*ready || mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st)) &&
                    mm_tokens_x16(ty0, hy4_dev(f, t0), rows0, y0, rows0, hy4_dev(f, t1), rows1, y1, rows1, cols,
                                  f->x16, n, f->st);
    *ready = ok;
    return ok;
  }
  const bool ok = mm_tokens(ty0, hy4_dev(f, t0), rows0, y0, rows0, hy4_dev(f, t1), rows1, y1, rows1, cols, x, cols,
                            n, f->x16, f->overflow, false, f->st);
  *ready = false;
  return ok;
}

static bool w4_run_multi(Hy4Forward *f, const W4a4Out *outs, uint32_t nm, uint32_t cols, const float *x, uint32_t n)
{
  const W4a4Act act = {f->w4_x_q, f->w4_x_sx, cols, f->max_tokens};
  if (!w4a4_quant_x(x, cols, n, cols, &act, f->st))
    return false;
  for (uint32_t off = 0; off < nm; off += W4A4_JOINT_MAX)
  {
    const uint32_t c = nm - off < W4A4_JOINT_MAX ? nm - off : W4A4_JOINT_MAX;
    if (!w4a4_mat_multi(outs + off, c, cols, &act, n, f->st))
      return false;
  }
  return true;
}

bool hy4_joint(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, float *out)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
  {
    if (j->run[r].type == HY4_TYPE_W4A4)
    {
      W4a4Out outs[HY4_JOINT_MAX];
      uint32_t pos = j->run[r].off;
      for (uint32_t k = 0; k < j->run[r].n_mem; k++)
      {
        const uint32_t rows = j->run[r].m_rows[k];
        outs[k] = (W4a4Out){j->run[r].m_w[k], rows, out + pos, rows};
        pos += rows;
      }
      ok = w4_run_multi(f, outs, j->run[r].n_mem, cols, x, 1);
    }
    else
      ok = mat(f, j->run[r].type, j->run[r].w, j->run[r].rows, cols, x, 1, out + j->run[r].off, false);
  }
  return ok;
}

bool hy4_joint_n(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
  {
    const uint32_t nm = j->run[r].n_mem;
    if (j->run[r].type == HY4_TYPE_W4A4)
    {
      W4a4Out outs[HY4_JOINT_MAX];
      for (uint32_t k = 0; k < nm; k++)
      {
        const uint32_t m = j->run[r].mem[k], rows = j->run[r].m_rows[k];
        outs[k] = (W4a4Out){j->run[r].m_w[k], rows, dsts[m], rows};
      }
      ok = w4_run_multi(f, outs, nm, cols, x, n);
    }
    else if (nm == 1)
    {
      const uint32_t m = j->run[r].mem[0], rows = j->run[r].m_rows[0];
      ok = mv_strided(j->run[r].type, j->run[r].w, rows, cols, x, cols, n, dsts[m], rows, f->st);
    }
    else
    {
      MvOut outs[HY4_JOINT_MAX];
      for (uint32_t k = 0; k < nm; k++)
      {
        const uint32_t m = j->run[r].mem[k], rows = j->run[r].m_rows[k];
        outs[k] = (MvOut){dsts[m], rows, rows};
      }
      ok = mv_joint(j->run[r].type, j->run[r].w, cols, x, cols, n, outs, nm, f->st);
    }
  }
  return ok;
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
