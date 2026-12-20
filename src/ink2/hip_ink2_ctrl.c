/* Inkling-2 layer controls, batched projections, and static conv tail helper (ink2_impl.h) */
#include "ink2_impl.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"

_Static_assert(MM_SILU_MAX_TOKENS <= MM_BATCH_TOKENS, "ink2_control uses bx16[5] sized for MM_BATCH_TOKENS");

bool ink2_conv_put(Ink2Tail *t, const float *x, uint32_t n, uint32_t ch, uint32_t taps, const float *w, float res,
                   float scale, const float *add, float *y, void *st)
{
  const float *hist = ink2_tail_last(t, taps - 1);
  float *keep = ink2_tail_claim(t, n);
  return ink2_conv_keep(x, n, ch, taps, w, hist, res, scale, add, y, keep, st) &&
         (keep || ink2_tail_put(t, x, n, st));
}

static void *bx16_at(const Ink2Forward *f, int i) { return (uint8_t *)f->bx16 + f->bx16_off[i]; }

static bool batchable(const Ink2Forward *f, const GgufTensor *const *t, int count, uint32_t cols)
{
  if (!t || !count || !t[0])
    return false;
  const uint32_t type = ink2_mat_type(f, t[0]);
  for (int i = 0; i < count; i++)
    if (t[i] && (ink2_mat_type(f, t[i]) != type || (uint32_t)t[i]->dims[0] != cols ||
                 !ink2_mm_takes(f, type, (uint32_t)t[i]->dims[1], cols)))
      return false;
  return true;
}

bool ink2_proj_can_batch(const Ink2Forward *f, const Ink2Layer *L, uint32_t n)
{
  const uint32_t C = (uint32_t)f->w->geo.n_embd;
  const GgufTensor *t[5] = {L->q, L->gate, L->rel, L->k, L->v};
  return n <= MM_BATCH_TOKENS && batchable(f, t, 5, C);
}

bool ink2_proj_batch(Ink2Forward *f, const Ink2Layer *L, const Ink2Dev *d, bool full, bool apart, const float *aq,
                     const float *ak, const float *av, const float *q_norm, const float *k_norm, const float *v_norm,
                     uint32_t n, float *dyn_k, float *dyn_v, const void *ctrls, bool *sink_done, bool *ok)
{
  const uint32_t C = (uint32_t)f->w->geo.n_embd;
  const GgufTensor *t[8] = {L->q,
                            L->gate,
                            L->rel,
                            L->k,
                            L->v,
                            full ? L->k_conv_proj : NULL,
                            full ? L->v_conv_proj : NULL,
                            L->sink};
  if (n > MM_BATCH_TOKENS || !batchable(f, t, 5, C))
    return false;
  const bool dyn_batched = !full || batchable(f, t, 7, C);
  const GgufTensor *ts[2] = {L->q, L->sink};
  const bool sink_batched = batchable(f, ts, 2, C);
  void *x16k = apart ? bx16_at(f, 0) : f->x16, *x16v = apart ? bx16_at(f, 1) : f->x16;
  const bool need_kv_f32 = full && !dyn_batched;
  const bool need_q_f32 = !sink_batched || (!apart && need_kv_f32);
  const OpsRmsPart norms[3] = {{aq, q_norm, need_q_f32 ? f->xn : NULL, f->x16, C, C, C, 0},
                               {ak, k_norm, need_kv_f32 ? f->kn : NULL, x16k, C, C, C, 0},
                               {av, v_norm, need_kv_f32 ? f->vn : NULL, x16v, C, C, C, 0}};
  *ok = ctrls ? ops_rms_x16_ctrl_many((const OpsCtrl *)ctrls, norms, 3, C, f->w->geo.rms_eps, n, f->overflow, f->st)
              : ops_rms_x16_many(norms, apart ? 3 : 1, C, f->w->geo.rms_eps, n, f->overflow, f->st);
  const void *w[8] = {d->q, d->gate, d->rel, d->k, d->v, d->k_conv_proj, d->v_conv_proj, d->sink};
  const void *x[8] = {f->x16, f->x16, f->x16, x16k, x16v, x16k, x16v, f->x16};
  float *y[8] = {f->q, f->gate, f->rel, f->k, f->v, dyn_k, dyn_v, f->sink};
  MmPart p[8];
  uint32_t count = 0;
  const int lim = dyn_batched ? 7 : 5;
  for (int i = 0; i < lim; i++)
    if (t[i])
    {
      const uint32_t rows = (uint32_t)t[i]->dims[1];
      p[count++] = (MmPart){w[i], rows, x[i], y[i], rows};
    }
  if (sink_batched)
  {
    const uint32_t rows = (uint32_t)L->sink->dims[1];
    p[count++] = (MmPart){w[7], rows, x[7], y[7], rows};
  }
  *ok = *ok && mm_batch(ink2_mat_type(f, L->q), C, p, count, n, f->st);
  if (full && !dyn_batched)
  {
    const float *xk = apart ? f->kn : f->xn, *xv = apart ? f->vn : f->xn;
    *ok = *ok && ink2_mat(f, L->k_conv_proj, d->k_conv_proj, xk, n, dyn_k) &&
          ink2_mat(f, L->v_conv_proj, d->v_conv_proj, xv, n, dyn_v);
  }
  if (sink_done)
    *sink_done = sink_batched;
  return true;
}

bool ink2_control(Ink2Forward *f, const Ink2Layer *L, const Ink2Dev *d, int c, const float *x, const float *m,
                  uint32_t n, float *out)
{
  const uint32_t C = (uint32_t)f->w->geo.n_embd, G = (uint32_t)f->w->geo.loop.gate_rank;
  const float eps = f->w->geo.rms_eps;
  const bool r16 = n <= f->x16_rows &&
                   ink2_mm_takes(f, ink2_mat_type(f, L->ctrl_down[c]), (uint32_t)L->ctrl_down[c]->dims[1],
                                 (uint32_t)L->ctrl_down[c]->dims[0]);
  const OpsRmsPart norms[2] = {{x, NULL, NULL, f->x16, C, 2 * C, 2 * C, 0},
                               {m, NULL, NULL, f->x16, C, 2 * C, 2 * C, C}};
  const bool normed = r16 ? ops_rms_x16_many(norms, 2, C, eps, n, f->overflow, f->st)
                          : ops_rms(x, C, C, NULL, eps, n, f->ccat, 2 * C, f->st) &&
                                ops_rms(m, C, C, NULL, eps, n, f->ccat + C, 2 * C, f->st);
  if (!normed)
    return false;
  const GgufTensor *gf[2] = {L->ctrl_gain[c], L->ctrl_forget[c]};
  void *g16 = bx16_at(f, 5);
  if (r16 && n <= MM_SILU_MAX_TOKENS && batchable(f, gf, 2, G) &&
      mm_run_x16(ink2_mat_type(f, L->ctrl_down[c]), d->ctrl_down[c], G, 2 * C, f->x16, n, f->cgate, G, g16,
                 f->overflow, f->st))
    return mm_tokens(ink2_mat_type(f, gf[0]), d->ctrl_gain[c], C, f->cgain, C, d->ctrl_forget[c], C, f->cforget, C, G,
                     f->cgate, G, n, g16, f->overflow, true, f->st) &&
           (!out || ink2_loop_ctrl(x, m, f->cgain, f->cforget, (uint64_t)n * C, out, f->st));
  return ink2_mat2(f, L->ctrl_down[c], d->ctrl_down[c], f->cgate, NULL, NULL, NULL, f->ccat, n, r16) &&
         ink2_mat2(f, L->ctrl_gain[c], d->ctrl_gain[c], f->cgain, L->ctrl_forget[c], d->ctrl_forget[c], f->cforget,
                   f->cgate, n, false) &&
         (!out || ink2_loop_ctrl(x, m, f->cgain, f->cforget, (uint64_t)n * C, out, f->st));
}

bool ink2_controls3(Ink2Forward *f, const Ink2Layer *L, const Ink2Dev *d, const float *const *x, const float *m,
                    uint32_t n, float *out, bool *ok)
{
  const uint32_t C = (uint32_t)f->w->geo.n_embd, G = (uint32_t)f->w->geo.loop.gate_rank;
  const float eps = f->w->geo.rms_eps;
  const uint64_t nC = (uint64_t)n * C;
  const GgufTensor *down[3] = {L->ctrl_down[INK2_CTRL_Q], L->ctrl_down[INK2_CTRL_K], L->ctrl_down[INK2_CTRL_V]};
  const GgufTensor *gf[6] = {L->ctrl_gain[INK2_CTRL_Q],   L->ctrl_forget[INK2_CTRL_Q], L->ctrl_gain[INK2_CTRL_K],
                             L->ctrl_forget[INK2_CTRL_K], L->ctrl_gain[INK2_CTRL_V],   L->ctrl_forget[INK2_CTRL_V]};
  if (n > MM_BATCH_TOKENS || !batchable(f, down, 3, 2 * C) || !batchable(f, gf, 6, G))
    return false;
  MmPart pd[3], pd_x16[3], pg[6];
  void *x16g_out[3];
  OpsRmsPart norms[6];
  const uint64_t n16 = (n + MM_TILE - 1) / MM_TILE * MM_TILE;
  for (int c = 0; c < 3; c++)
  {
    const int k = INK2_CTRL_Q + c;
    float *gate = f->cgate3 + (uint64_t)c * G;
    void *x16c = bx16_at(f, 2 + c), *x16g = (uint8_t *)bx16_at(f, 5) + (uint64_t)c * n16 * G * 2;
    norms[2 * c] = (OpsRmsPart){x[c], NULL, NULL, x16c, C, 2 * C, 2 * C, 0};
    norms[2 * c + 1] = (OpsRmsPart){m + (uint64_t)c * nC, NULL, NULL, x16c, C, 2 * C, 2 * C, C};
    pd[c] = (MmPart){d->ctrl_down[k], G, x16c, gate, 3 * G};
    pd_x16[c] = (MmPart){d->ctrl_down[k], G, x16c, NULL, G};
    x16g_out[c] = x16g;
    float *gain = f->cgain3 + (uint64_t)c * MM_BATCH_TOKENS * C;
    float *forget = f->cforget3 + (uint64_t)c * MM_BATCH_TOKENS * C;
    pg[2 * c] = (MmPart){d->ctrl_gain[k], C, x16g, gain, C};
    pg[2 * c + 1] = (MmPart){d->ctrl_forget[k], C, x16g, forget, C};
  }
  *ok = ops_rms_x16_many(norms, 6, C, eps, n, f->overflow, f->st);
  if (*ok && !mm_batch_x16(ink2_mat_type(f, down[0]), 2 * C, pd_x16, x16g_out, 3, n, f->overflow, f->st))
    *ok = mm_batch(ink2_mat_type(f, down[0]), 2 * C, pd, 3, n, f->st) &&
          mm_x16_heads(f->cgate3, 3 * G, n, 3, G, G, bx16_at(f, 5), f->overflow, f->st);
  *ok = *ok && mm_batch(ink2_mat_type(f, gf[0]), G, pg, 6, n, f->st);
  if (out)
  {
    OpsCtrl lc[3];
    for (int c = 0; c < 3; c++)
      lc[c] = (OpsCtrl){x[c], m + (uint64_t)c * nC, f->cgain3 + (uint64_t)c * MM_BATCH_TOKENS * C,
                        f->cforget3 + (uint64_t)c * MM_BATCH_TOKENS * C, out + (uint64_t)c * nC};
    *ok = *ok && ink2_loop_ctrl_many(lc, 3, nC, f->st);
  }
  return true;
}
