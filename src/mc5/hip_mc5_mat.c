/* MiniCPM5 matrix projection dispatch, non-WMMA shared-expert joints, and probe hook (mc5_impl.h) */
#include <stdlib.h>
#include <string.h>

#include "mc5_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/upload.h"
#include "osmos/run/gpu.h"

bool mc5_is_w4a4(const Mc5Forward *f, const GgufTensor *t)
{
  if (!f || !t || !f->int4 || !f->w4_m)
    return false;
  const Gguf *m = f->w->model;
  return t >= m->tensors && t < m->tensors + m->n_tensors && f->w4_m[t - m->tensors] != 0;
}

static bool repack_one_w4a4(Mc5Forward *f, const GgufTensor *t, char *err)
{
  if (!t || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX)
    return true;
  const uint32_t cols = (uint32_t)t->dims[0], rows = (uint32_t)t->dims[1];
  if (!w4a4_takes(t->type, rows, cols))
    return true;
  const size_t idx = (size_t)(t - f->w->model->tensors);
  if (!f->dev[idx] || f->w4_m[idx])
    return true;
  const uint64_t w4_bytes = w4a4_mat_bytes(rows, cols);
  void *dst = NULL;
  if (ledger_malloc(f->ledger, &dst, w4_bytes) != hipSuccess)
    return gpu_fail_alloc(f->ledger, err, "mc5: GPU memory refused (W4H32 dense repack)");
  const bool ok = w4a4_repack(t->type, f->dev[idx], rows, cols, dst, NULL) && hipDeviceSynchronize() == hipSuccess;
  if (!ok)
  {
    (void)hipDeviceSynchronize();
    ledger_free(f->ledger, dst);
    return osmos_fail(err, "mc5: W4H32 repack failed for %s", t->name);
  }
  ledger_free(f->ledger, f->dev[idx]);
  f->dev[idx] = dst;
  f->w4_m[idx] = 1;
  f->w4_dense_delta += (int64_t)w4_bytes - (int64_t)t->bytes;
  return true;
}

bool mc5_repack_w4a4(Mc5Forward *f, char *err)
{
  if (!f->int4)
    return true;
  const Mc5Weights *w = f->w;
  const Mc5Geometry *g = &w->geo;
  if (!(f->w4_m = calloc(w->model->n_tensors ? w->model->n_tensors : 1, 1)))
    return osmos_fail(err, "out of memory (mc5 w4a4 table)");
  for (int l = 0; l < g->n_layers; l++)
  {
    const Mc5Layer *L = &w->layer[l];
    /* Keep state-boundary projections (KV cache writers k/v and post-attention out) in source precision */
    if (!repack_one_w4a4(f, L->q, err) || !repack_one_w4a4(f, L->gate, err))
      return false;
    if (l < g->n_dense)
    {
      if (!repack_one_w4a4(f, L->ffn_gate, err) || !repack_one_w4a4(f, L->ffn_up, err) ||
          !repack_one_w4a4(f, L->ffn_down, err))
        return false;
    }
    else
    {
      if (!repack_one_w4a4(f, L->sh_gate, err) || !repack_one_w4a4(f, L->sh_up, err) ||
          !repack_one_w4a4(f, L->sh_down, err))
        return false;
    }
  }
  return true;
}

bool mc5_mm_takes(const Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  return t && !mc5_is_w4a4(f, t) && mm_known(t->type) && mm_fits(t->type, rows, cols);
}

bool mc5_attn_x16(const Mc5Forward *f, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim);
  const uint32_t kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  return mc5_mm_takes(f, L->q, q, D) || mc5_mm_takes(f, L->gate, q, D) || mc5_mm_takes(f, L->k, kv, D) ||
         mc5_mm_takes(f, L->v, kv, D);
}

bool mc5_attn_all_mm(const Mc5Forward *f, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim);
  const uint32_t kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  return mc5_mm_takes(f, L->q, q, D) && mc5_mm_takes(f, L->gate, q, D) && mc5_mm_takes(f, L->k, kv, D) &&
         mc5_mm_takes(f, L->v, kv, D);
}

bool mc5_ffn_x16(const Mc5Forward *f, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd;
  if (l < g->n_dense)
  {
    const uint32_t ff = (uint32_t)g->n_ff;
    return mc5_mm_takes(f, L->ffn_gate, ff, D) || mc5_mm_takes(f, L->ffn_up, ff, D);
  }
  const uint32_t sh = (uint32_t)(g->ff_exp * g->n_shexp);
  return mc5_mm_takes(f, L->sh_gate, sh, D) || mc5_mm_takes(f, L->sh_up, sh, D);
}

bool mc5_dense_all_mm(const Mc5Forward *f, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  return l < g->n_dense && mc5_mm_takes(f, L->ffn_gate, ff, D) && mc5_mm_takes(f, L->ffn_up, ff, D);
}

static W4a4Act mc5_w4_act(const Mc5Forward *f, uint32_t cols, uint32_t n, void *st)
{
  return (st && st == f->s2) ? (W4a4Act){f->w4_sq, f->w4_ssx, cols, n} : (W4a4Act){f->w4_q, f->w4_sx, cols, n};
}

static bool mat_ready_on(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                         float *y, bool ready, void *st)
{
  const void *w = mc5_dev(f, t);
  if (mc5_is_w4a4(f, t))
  {
    const W4a4Act act = mc5_w4_act(f, cols, n, st);
    return w4a4_quant_x(x, cols, n, cols, &act, st) && w4a4_mat(w, rows, cols, &act, n, y, rows, st);
  }
  if (mm_known(t->type) && mm_fits(t->type, rows, cols))
    return ready ? mm_tokens_x16(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, st)
                 : mm_tokens(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false,
                             st);
  return mv_strided(t->type, w, rows, cols, x, cols, n, y, rows, st);
}

bool mc5_mat_ready_on(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                      float *y, bool ready, void *st)
{
  return mat_ready_on(f, t, rows, cols, x, n, y, ready, st);
}

bool mc5_mat_ready(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   float *y, bool ready)
{
  return mat_ready_on(f, t, rows, cols, x, n, y, ready, f->st);
}

bool mc5_mat(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y)
{
  return mat_ready_on(f, t, rows, cols, x, n, y, false, f->st);
}

static bool mat_on(Mc5Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols,
                   uint32_t n, bool *ready, void *st)
{
  if (mc5_is_w4a4(f, t) || !(mm_known(t->type) && mm_fits(t->type, rows, cols)))
    return mat_ready_on(f, t, rows, cols, x, n, y, false, st);
  if (*ready)
    return mm_tokens_x16(t->type, mc5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, st);
  if (n > MM_MAX_TOKENS && n <= f->x16_rows)
  {
    const bool ok = mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, st) &&
                    mm_tokens_x16(t->type, mc5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, st);
    *ready = ok;
    return ok;
  }
  const bool ok = mm_tokens(t->type, mc5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16,
                            f->overflow, false, st);
  *ready = ok && n <= MM_MAX_TOKENS;
  return ok;
}

bool mc5_mat_pair_on(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1,
                     uint32_t rows1, float *y1, const float *x, uint32_t cols, uint32_t n, bool *ready, void *st)
{
  if (t1 && mc5_is_w4a4(f, t0) && mc5_is_w4a4(f, t1))
  {
    const W4a4Act act = mc5_w4_act(f, cols, n, st);
    const W4a4Out outs[2] = {{mc5_dev(f, t0), rows0, y0, rows0}, {mc5_dev(f, t1), rows1, y1, rows1}};
    return w4a4_quant_x(x, cols, n, cols, &act, st) && w4a4_mat_multi(outs, 2, cols, &act, n, st);
  }
  const bool both = t1 && !mc5_is_w4a4(f, t0) && !mc5_is_w4a4(f, t1) && t1->type == t0->type && mm_known(t0->type) &&
                    mm_fits(t0->type, rows0, cols) && mm_fits(t1->type, rows1, cols);
  if (!both)
    return mat_on(f, t0, rows0, y0, x, cols, n, ready, st) && (!t1 || mat_on(f, t1, rows1, y1, x, cols, n, ready, st));
  if (*ready)
    return mm_tokens_x16(t0->type, mc5_dev(f, t0), rows0, y0, rows0, mc5_dev(f, t1), rows1, y1, rows1, cols, f->x16, n,
                         st);
  if (n > MM_MAX_TOKENS && n <= f->x16_rows)
  {
    const bool ok = mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, st) &&
                    mm_tokens_x16(t0->type, mc5_dev(f, t0), rows0, y0, rows0, mc5_dev(f, t1), rows1, y1, rows1, cols,
                                  f->x16, n, st);
    *ready = ok;
    return ok;
  }
  const bool ok = mm_tokens(t0->type, mc5_dev(f, t0), rows0, y0, rows0, mc5_dev(f, t1), rows1, y1, rows1, cols, x, cols,
                            n, f->x16, f->overflow, false, st);
  *ready = ok && n <= MM_MAX_TOKENS;
  return ok;
}

bool mc5_mat_pair(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool *ready)
{
  return mc5_mat_pair_on(f, t0, rows0, y0, t1, rows1, y1, x, cols, n, ready, f->st);
}

bool mc5_seen(Mc5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain((void *)f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

/* joint of two non-WMMA shared-expert matrices of matching type (skips concatenation whenever WMMA takes them, saving
   >500 MiB of load-time D2D copies on shipped packs) */
static bool joint_make(Mc5Forward *f, const GgufTensor *const *m, const uint32_t *rows, int k, Mc5Joint *j)
{
  const Gguf *g = f->w->model;
  memset(j, 0, sizeof *j);
  bool done[MC5_JOINT_MAX] = {false};
  for (int a = 0; a < k; a++)
  {
    if (!m[a] || done[a])
      continue;
    const uint32_t type = m[a]->type;
    const GgufTensor *grp[MC5_JOINT_MAX];
    int count = 0;
    for (int b = a; b < k; b++)
      if (m[b] && !done[b] && m[b]->type == type)
        grp[count++] = m[b];
    const void *w = mc5_dev(f, m[a]);
    if (count > 1 && !(w = gpu_joint_concat(&f->bufs, f->ledger, g, f->dev, f->in_joint, grp, count,
                                            &f->joints[f->n_joints++])))
      return false;
    typeof(j->run[0]) *r = &j->run[j->n_runs++];
    r->type = type, r->w = w;
    for (int b = a; b < k; b++)
      if (m[b] && !done[b] && m[b]->type == type)
        r->mem[r->n_mem] = (uint8_t)b, r->rows[r->n_mem++] = rows[b], done[b] = true;
  }
  return true;
}

bool mc5_joints_make(Mc5Forward *f)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, sh = (uint32_t)(g->ff_exp * g->n_shexp);
  if (!(f->joints = calloc((size_t)g->n_layers * MC5_JOINT_MAX, sizeof *f->joints)) ||
      !(f->in_joint = calloc(f->w->model->n_tensors, sizeof *f->in_joint)))
    return false;
  for (int l = g->n_dense; l < g->n_layers; l++)
  {
    const Mc5Layer *L = &f->w->layer[l];
    if (mc5_is_w4a4(f, L->sh_gate) || mc5_is_w4a4(f, L->sh_up) || mc5_mm_takes(f, L->sh_gate, sh, D) ||
        mc5_mm_takes(f, L->sh_up, sh, D))
      continue; /* WMMA or W4A4 takes at least one; side path uses mc5_mat_pair_on / W4A4 matching !side */
    const GgufTensor *m[2] = {L->sh_gate, L->sh_up};
    const uint32_t mr[2] = {sh, sh};
    if (!joint_make(f, m, mr, 2, &f->j_ffn[l]))
      return false;
  }
  return true;
}

bool mc5_joint_on(const Mc5Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts, void *st)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
  {
    MvOut out[MC5_JOINT_MAX];
    for (uint32_t k = 0; k < j->run[r].n_mem; k++)
      out[k] = (MvOut){dsts[j->run[r].mem[k]], j->run[r].rows[k], j->run[r].rows[k]};
    ok = j->run[r].n_mem == 1 ? mv_strided(j->run[r].type, j->run[r].w, out[0].rows, cols, x, cols, n, out[0].y,
                                           out[0].rows, st)
                              : mv_joint(j->run[r].type, j->run[r].w, cols, x, cols, n, out, j->run[r].n_mem, st);
  }
  return ok;
}
