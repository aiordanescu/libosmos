/* osmos/gpu/joint.h: shared multi-output matrix joint concat and runner */
#include <string.h>

#include "osmos/gpu/joint.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/upload.h"

static bool w4_run_multi(const W4a4Act *w4_act, const W4a4Out *outs, uint32_t nm, uint32_t cols, const float *x,
                         uint32_t n, void *stream)
{
  if (!w4_act || !w4_act->q)
    return false;
  W4a4Act act = *w4_act;
  act.cols = cols;
  if (!w4a4_quant_x(x, cols, n, cols, &act, stream))
    return false;
  for (uint32_t off = 0; off < nm; off += W4A4_JOINT_MAX)
  {
    const uint32_t c = nm - off < W4A4_JOINT_MAX ? nm - off : W4A4_JOINT_MAX;
    if (!w4a4_mat_multi(outs + off, c, cols, &act, n, stream))
      return false;
  }
  return true;
}

bool gpu_joint_build(GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint, const uint8_t *w4_mask,
                     const GgufTensor *const *ts, const uint32_t *rows, uint32_t k, GpuJoint *out, void **slot_arr,
                     uint32_t *n_slots)
{
  if (!bufs || !g || !dev || !in_joint || !ts || !rows || !out || !slot_arr || !n_slots || k > GPU_JOINT_MAX)
    return false;
  memset(out, 0, sizeof *out);
  bool done[GPU_JOINT_MAX] = {false};
  for (uint32_t a = 0; a < k; a++)
  {
    if (!ts[a] || done[a])
      continue;
    const bool is_w4 = gpu_tensor_flagged(g, w4_mask, ts[a]);
    const uint32_t type = ts[a]->type;
    uint32_t sum = 0;
    const GgufTensor *grp[GPU_JOINT_MAX];
    int count = 0;
    for (uint32_t b = a; b < k; b++)
      if (ts[b] && !done[b] && gpu_tensor_flagged(g, w4_mask, ts[b]) == is_w4 && (is_w4 || ts[b]->type == type))
        out->off[b] = out->total + sum, sum += rows[b], grp[count++] = ts[b];
    const void *w = dev[ts[a] - g->tensors];
    if (!is_w4 && count > 1 &&
        !(w = gpu_joint_concat(bufs, l, g, dev, in_joint, grp, count, &slot_arr[(*n_slots)++])))
      return false;
    typeof(out->run[0]) *r = &out->run[out->n_runs++];
    r->type = type, r->rows = sum, r->off = out->total, r->is_w4 = is_w4, r->w = w, r->n_mem = 0;
    for (uint32_t b = a; b < k; b++)
      if (ts[b] && !done[b] && gpu_tensor_flagged(g, w4_mask, ts[b]) == is_w4 && (is_w4 || ts[b]->type == type))
      {
        const uint32_t idx = r->n_mem++;
        r->mem[idx] = (uint8_t)b;
        r->m_rows[idx] = rows[b];
        r->m_w[idx] = dev[ts[b] - g->tensors];
        done[b] = true;
      }
    out->total += sum;
  }
  return true;
}

bool gpu_joint_flat(const GpuJoint *j, const W4a4Act *w4_act, uint32_t cols, const float *x, float *out, void *stream)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
  {
    if (j->run[r].is_w4)
    {
      W4a4Out outs[GPU_JOINT_MAX];
      uint32_t pos = j->run[r].off;
      for (uint32_t k = 0; k < j->run[r].n_mem; k++)
      {
        const uint32_t rows = j->run[r].m_rows[k];
        outs[k] = (W4a4Out){j->run[r].m_w[k], rows, out + pos, rows};
        pos += rows;
      }
      ok = w4_run_multi(w4_act, outs, j->run[r].n_mem, cols, x, 1u, stream);
    }
    else
      ok = mv_strided(j->run[r].type, j->run[r].w, j->run[r].rows, cols, x, cols, 1u, out + j->run[r].off,
                      j->run[r].rows, stream);
  }
  return ok;
}

bool gpu_joint_run(const GpuJoint *j, const W4a4Act *w4_act, uint32_t cols, const float *x, uint32_t n,
                   float *const *dsts, void *stream)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
  {
    const uint32_t nm = j->run[r].n_mem;
    if (j->run[r].is_w4)
    {
      W4a4Out outs[GPU_JOINT_MAX];
      for (uint32_t k = 0; k < nm; k++)
      {
        const uint32_t m = j->run[r].mem[k], rows = j->run[r].m_rows[k];
        outs[k] = (W4a4Out){j->run[r].m_w[k], rows, dsts[m], rows};
      }
      ok = w4_run_multi(w4_act, outs, nm, cols, x, n, stream);
    }
    else if (nm == 1u)
    {
      const uint32_t m = j->run[r].mem[0], rows = j->run[r].m_rows[0];
      ok = mv_strided(j->run[r].type, j->run[r].w, rows, cols, x, cols, n, dsts[m], rows, stream);
    }
    else
    {
      MvOut outs[GPU_JOINT_MAX];
      for (uint32_t k = 0; k < nm; k++)
      {
        const uint32_t m = j->run[r].mem[k], rows = j->run[r].m_rows[k];
        outs[k] = (MvOut){dsts[m], rows, rows};
      }
      ok = mv_joint(j->run[r].type, j->run[r].w, cols, x, cols, n, outs, nm, stream);
    }
  }
  return ok;
}
