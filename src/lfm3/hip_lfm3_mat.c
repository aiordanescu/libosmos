/* LFM3 matrix, FFN, and optional XDNA 2 NPU dispatch helpers (lfm3_impl.h) */
#include <stdio.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

bool lfm3_mm_takes(const Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  const uint32_t ty = t ? lfm3_type(f, t) : 0u;
  return t && lfm3_dev(f, t) && (mm_known(ty) || (ty == QTYPE_BF16 && f->bf16_mm)) && mm_fits(ty, rows, cols);
}

void lfm3_op_w4a4(const Lfm3Forward *f, int l, bool *all_w4, bool *any_w4)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  if (g->kind[l] == LFM3_CONV)
  {
    const bool w = lfm3_w4a4(f, L->in_proj) != NULL;
    *all_w4 = w, *any_w4 = w;
    return;
  }
  const bool wq = lfm3_w4a4(f, L->q) != NULL, wk = lfm3_w4a4(f, L->k) != NULL;
  const bool wv = lfm3_w4a4(f, L->v) != NULL, wg = lfm3_w4a4(f, L->gate) != NULL;
  *all_w4 = wq && wk && wv && wg;
  *any_w4 = wq || wk || wv || wg;
}

bool lfm3_op_takes(const Lfm3Forward *f, int l, uint32_t D)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  if (g->kind[l] == LFM3_CONV)
    return lfm3_mm_takes(f, L->in_proj, 3 * D, D);
  const uint32_t H = (uint32_t)g->n_heads, q = H * (uint32_t)g->head_dim;
  const uint32_t kv = (uint32_t)g->n_kv_heads * (uint32_t)g->head_dim;
  return lfm3_mm_takes(f, L->q, q, D) && lfm3_mm_takes(f, L->k, kv, D) && lfm3_mm_takes(f, L->v, kv, D) &&
         lfm3_mm_takes(f, L->gate, H, D);
}

bool lfm3_mat(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
              bool read)
{
  const uint32_t ty = lfm3_type(f, t);
  if (read && lfm3_mm_takes(f, t, rows, cols))
    return mm_tokens(ty, lfm3_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false,
                     f->st);
  return mv_strided(ty, lfm3_dev(f, t), rows, cols, x, cols, n, y, rows, f->st);
}

bool lfm3_x16_once(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   bool read)
{
  return read && lfm3_mm_takes(f, t, rows, cols) && n <= f->x16_rows &&
         mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st);
}

bool lfm3_mat16(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
                bool read, bool have16)
{
  if (have16 && read && lfm3_mm_takes(f, t, rows, cols))
    return mm_tokens_x16(lfm3_type(f, t), lfm3_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
  return lfm3_mat(f, t, rows, cols, x, n, y, read);
}

bool lfm3_mat2_16(Lfm3Forward *f, const GgufTensor *t0, uint32_t r0, float *y0, const GgufTensor *t1, uint32_t r1,
                  float *y1, uint32_t cols, const float *x, uint32_t n, bool read, bool have16)
{
  const uint32_t ty0 = lfm3_type(f, t0);
  if (have16 && read && ty0 == lfm3_type(f, t1) && lfm3_mm_takes(f, t0, r0, cols) && lfm3_mm_takes(f, t1, r1, cols))
    return mm_tokens_x16(ty0, lfm3_dev(f, t0), r0, y0, r0, lfm3_dev(f, t1), r1, y1, r1, cols, f->x16, n, f->st);
  return lfm3_mat16(f, t0, r0, cols, x, n, y0, read, have16) && lfm3_mat16(f, t1, r1, cols, x, n, y1, read, have16);
}

bool lfm3_ffn_in(Lfm3Forward *f, const Lfm3Layer *L, uint32_t ff, uint32_t D, uint32_t n, float *ga, float *up,
                 bool read, bool have16, char *err)
{
  const bool xn16 = have16 || lfm3_x16_once(f, L->ffn_gate, ff, D, f->xn, n, read);
  if (read && f->npu && xn16 && lfm3_type(f, L->ffn_gate) == QTYPE_Q8_0 && lfm3_type(f, L->ffn_up) == QTYPE_Q8_0 &&
      ff > NPU_DENSE_LFM3_COLS && ga == f->ga && up == f->up)
  {
    const uint32_t nc = NPU_DENSE_LFM3_COLS, gpu_r = ff - nc;
    const uint32_t slices = (n + NPU_DENSE_TOKENS - 1) / NPU_DENSE_TOKENS;
    const uint64_t row_bytes = q4x_kv_row_bytes(D);
    const uint64_t w_npu_bytes = (uint64_t)nc * row_bytes;
    const uint8_t *wg = (const uint8_t *)lfm3_dev(f, L->ffn_gate);
    const uint8_t *wu = (const uint8_t *)lfm3_dev(f, L->ffn_up);
    if (slices > f->npu_slices || hipEventRecord(f->npu_ready, (hipStream_t)f->st) != hipSuccess ||
        hipStreamWaitEvent(f->npu_st, f->npu_ready, 0) != hipSuccess ||
        !npu_pack_a_dense(f->xn, n, D, NPU_DENSE_LFM3_MTILE, (uint8_t *)npu_a(f->npu), f->npu_st) ||
        hipEventRecord(f->npu_packed, f->npu_st) != hipSuccess ||
        !mm_tokens_x16(QTYPE_Q8_0, wg + w_npu_bytes, gpu_r, ga + nc, ff, wu + w_npu_bytes, gpu_r, up + nc, ff, D,
                       f->x16, n, f->st) ||
        !gpu_event_wait(f->npu_packed, false))
      return osmos_fail(err, "lfm3: the NPU: GPU pack or stream handoff failed");
    for (uint32_t s = 0; s < slices; s++)
    {
      f->npu_wg[s] = wg, f->npu_wu[s] = wu;
      f->npu_c0[s] = ga + (uint64_t)s * NPU_DENSE_TOKENS * ff;
      f->npu_c1[s] = up + (uint64_t)s * NPU_DENSE_TOKENS * ff;
    }
    char nerr[OSMOS_ERR] = "";
    if (!npu_run(f->npu, NPU_DENSE_GU, QTYPE_Q8_0, slices, f->npu_wg, f->npu_wu, w_npu_bytes, f->npu_c0, f->npu_c1,
                 nerr))
      return osmos_fail(err, "lfm3: the NPU: %s", nerr[0] ? nerr : "dispatch failed");
    return true;
  }
  return lfm3_mat2_16(f, L->ffn_gate, ff, ga, L->ffn_up, ff, up, D, f->xn, n, read, xn16);
}
