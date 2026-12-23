/* MiniCPM5 matrix projection dispatch, non-WMMA shared-expert joints, and probe hook (mc5_impl.h) */
#include <stdlib.h>
#include <string.h>

#include "mc5_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/run/gpu.h"

bool mc5_is_w4a4(const Mc5Forward *f, const GgufTensor *t)
{
  return f && f->int4 && gpu_tensor_flagged(f->w->model, f->w4_m, t);
}

static bool repack_one_w4a4(Mc5Forward *f, const GgufTensor *t, char *err)
{
  if (!t || mc5_dq_type(f, t))
    return true;
  return gpu_repack_w4a4_one(f->ledger, f->w->model, f->dev, f->w4_m, t, &f->w4_dense_delta, f->st, err);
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
  const uint32_t ty = t ? mc5_type(f, t) : 0u;
  return t && !mc5_is_w4a4(f, t) && mm_known(ty) && mm_fits(ty, rows, cols);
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

static GpuMatCtx mc5_mat_ctx(Mc5Forward *f, uint32_t cols, uint32_t n, void *st)
{
  return (GpuMatCtx){.stream = st,
                     .x16 = f->x16,
                     .overflow = f->overflow,
                     .x16_tokens = f->x16_rows,
                     .allow_bf16_mm = false,
                     .prefer_mm_tile = true,
                     .w4_act = mc5_w4_act(f, cols, n, st)};
}

static bool mat_ready_on(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                         float *y, bool ready, void *st)
{
  const GpuMatCtx c = mc5_mat_ctx(f, cols, n, st);
  const bool w4 = mc5_is_w4a4(f, t);
  const uint32_t ty = w4 ? t->type : mc5_type(f, t);
  if (ready)
  {
    bool r = true;
    return gpu_mat_on(&c, ty, w4, mc5_dev(f, t), rows, cols, x, cols, n, y, rows, true, &r);
  }
  return gpu_mat_one(&c, ty, w4, mc5_dev(f, t), rows, cols, x, cols, n, y, rows, true);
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

bool mc5_mat_pair_on(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1,
                     uint32_t rows1, float *y1, const float *x, uint32_t cols, uint32_t n, bool *ready, void *st)
{
  const GpuMatCtx c = mc5_mat_ctx(f, cols, n, st);
  const bool w4_0 = mc5_is_w4a4(f, t0), w4_1 = t1 ? mc5_is_w4a4(f, t1) : false;
  return gpu_mat_pair(&c, w4_0 ? t0->type : mc5_type(f, t0), w4_0, mc5_dev(f, t0), rows0, y0, rows0,
                      t1 ? (w4_1 ? t1->type : mc5_type(f, t1)) : 0u, w4_1, t1 ? mc5_dev(f, t1) : NULL, rows1, y1,
                      rows1, cols, x, cols, n, true, ready);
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
bool mc5_joints_make(Mc5Forward *f)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, sh = (uint32_t)(g->ff_exp * g->n_shexp);
  if (!(f->joints = calloc((size_t)g->n_layers * GPU_JOINT_MAX, sizeof *f->joints)) ||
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
    if (!gpu_joint_build_dq(&f->bufs, f->ledger, f->w->model, f->dev, f->in_joint, NULL, f->dq_m, m, mr, 2u,
                            &f->j_ffn[l], f->joints, &f->n_joints))
      return false;
  }
  return true;
}

bool mc5_joint_on(const GpuJoint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts, void *st)
{
  return gpu_joint_run(j, NULL, cols, x, n, dsts, st);
}
