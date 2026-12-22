/* LFM3 per-layer execution: ShortConv, Full/Sliding Attention, paged KV put, FFN, and fused DFlash2 taps */
#include <math.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

static void prof_mark(Lfm3Forward *f, double *acc, double *t0)
{
  if (f->prof.level >= 2)
  {
    (void)gpu_stream_drain((void *)f->st);
    const double t1 = osmos_now_s() * 1e6;
    *acc += t1 - *t0;
    *t0 = t1;
  }
}

static bool conv(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool have16)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ring = lfm3_conv_ring(g);
  const void *w_in = lfm3_w4a4(f, L->in_proj), *w_out = lfm3_w4a4(f, L->out_proj);
  const bool u_x16 = !w_out && read && n <= f->x16_rows && lfm3_mm_takes(f, L->out_proj, D, D);
  const Q4xX16 side = {f->x16, f->overflow, D, 0};
  Lfm3ConvRun cr[LFM3_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
    cr[r] = (Lfm3ConvRun){f->bcx + (uint64_t)run[r].off * 3 * D, run[r].s->conv[l],
                          u_x16 ? NULL : f->u + (uint64_t)run[r].off * D, run[r].len, run[r].s->cur, run[r].off};
  return (w_in ? w4a4_mat(w_in, 3 * D, D, &f->w4_d, n, f->bcx, 3 * D, f->st)
               : lfm3_mat16(f, L->in_proj, 3 * D, D, f->xn, n, f->bcx, read, have16)) &&
         (u_x16 ? lfm3_shortconv_runs_x16(cr, runs, D, (uint32_t)g->conv_taps, lfm3_fv(f, L->conv), ring, &side, f->st)
                : lfm3_shortconv_runs(cr, runs, D, (uint32_t)g->conv_taps, lfm3_fv(f, L->conv), ring, f->st)) &&
         (w_out ? w4a4_quant_x(f->u, D, n, D, &f->w4_d, f->st) && w4a4_mat(w_out, D, D, &f->w4_d, n, f->y, D, f->st)
                : lfm3_mat16(f, L->out_proj, D, D, f->u, n, f->y, read, u_x16));
}

static bool attention(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool have16)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = H * hd, kv = KV * hd;
  const bool sliding = g->kind[l] == LFM3_SLIDING;
  const void *w_q = lfm3_w4a4(f, L->q), *w_k = lfm3_w4a4(f, L->k);
  const void *w_v = lfm3_w4a4(f, L->v), *w_g = lfm3_w4a4(f, L->gate), *w_o = lfm3_w4a4(f, L->out);
  const bool any_w4 = w_q || w_k || w_v || w_g;
  const bool joint = !any_w4 && !read && f->j_attn[l];
  const bool joint1 = joint && n == 1 && !g_osmos_calib_tap;
  float *qf = joint1 ? f->jo : f->qf, *kf = joint1 ? f->jo + q : f->kf, *vf = joint1 ? f->jo + q + kv : f->vf;
  float *gt = joint1 ? f->jo + q + 2 * kv : f->g;
  const MvOut aout[4] = {{f->qf, q, q}, {f->kf, kv, kv}, {f->vf, kv, kv}, {f->g, H, H}};
  double t0 = f->prof.level >= 2 ? osmos_now_s() * 1e6 : 0.0;
  bool ok = true;
  if (any_w4)
  {
    W4a4Out outs[4];
    uint32_t nw = 0;
    if (w_q)
      outs[nw++] = (W4a4Out){w_q, q, f->qf, q};
    if (w_k)
      outs[nw++] = (W4a4Out){w_k, kv, f->kf, kv};
    if (w_v)
      outs[nw++] = (W4a4Out){w_v, kv, f->vf, kv};
    if (w_g)
      outs[nw++] = (W4a4Out){w_g, H, f->g, H};
    ok = w4a4_mat_multi(outs, nw, D, &f->w4_d, n, f->st);
    if (ok && !w_q)
      ok = lfm3_mat(f, L->q, q, D, f->xn, n, f->qf, read);
    if (ok && !w_k && !w_v)
      ok = lfm3_mat2_16(f, L->k, kv, f->kf, L->v, kv, f->vf, D, f->xn, n, read, false);
    else
    {
      if (ok && !w_k)
        ok = lfm3_mat(f, L->k, kv, D, f->xn, n, f->kf, read);
      if (ok && !w_v)
        ok = lfm3_mat(f, L->v, kv, D, f->xn, n, f->vf, read);
    }
    if (ok && !w_g)
      ok = lfm3_mat(f, L->gate, H, D, f->xn, n, f->g, read);
  }
  else
  {
    const bool xn16 = !joint && (have16 || lfm3_x16_once(f, L->q, q, D, f->xn, n, read));
    const uint32_t qt = lfm3_type(f, L->q);
    const bool batch4 = !joint && read && xn16 && n <= MM_BATCH_TOKENS && lfm3_type(f, L->k) == qt &&
                        lfm3_type(f, L->v) == qt && lfm3_type(f, L->gate) == qt && lfm3_mm_takes(f, L->q, q, D) &&
                        lfm3_mm_takes(f, L->k, kv, D) && lfm3_mm_takes(f, L->v, kv, D) &&
                        lfm3_mm_takes(f, L->gate, H, D);
    const MmPart ap[4] = {{lfm3_dev(f, L->q), q, f->x16, f->qf, q},
                          {lfm3_dev(f, L->k), kv, f->x16, f->kf, kv},
                          {lfm3_dev(f, L->v), kv, f->x16, f->vf, kv},
                          {lfm3_dev(f, L->gate), H, f->x16, f->g, H}};
    ok = joint1   ? mv_strided(qt, f->j_attn[l], q + 2 * kv + H, D, f->xn, D, 1, f->jo, q + 2 * kv + H, f->st)
         : joint  ? mv_joint(qt, f->j_attn[l], D, f->xn, D, n, aout, 4, f->st)
         : batch4 ? mm_batch(qt, D, ap, 4, n, f->st)
                  : lfm3_mat2_16(f, L->q, q, f->qf, L->gate, H, f->g, D, f->xn, n, read, xn16) &&
                        lfm3_mat2_16(f, L->k, kv, f->kf, L->v, kv, f->vf, D, f->xn, n, read, xn16);
  }
  prof_mark(f, &f->prof.t_attn_qkv, &t0);
  const float *qn = lfm3_fv(f, L->q_norm), *kn = lfm3_fv(f, L->k_norm);
  /* Fused in-place Q/K RMS norm + RoPE + Q8_0 K/V cache write (-11 launches/step; skips k_out write unless LSA) */
  if (ok && sliding)
  {
    const uint64_t row = q4x_kv_row_bytes(kv);
    Q4xQkKvRun qr[2 * LFM3_MAX_RUNS];
    uint32_t nr = 0;
    for (uint32_t r = 0; r < runs; r++)
    {
      const Lfm3Run *R = &run[r];
      const uint64_t o = R->off;
      const uint32_t p = (uint32_t)R->s->pos;
      const uint32_t at = p % f->ring;
      const uint32_t first = at + R->len > f->ring ? f->ring - at : R->len;
      uint8_t *kc = R->s->kc[l], *vc = R->s->vc[l];
      qr[nr++] = (Q4xQkKvRun){.qfull = qf + o * q,
                              .k = kf + o * kv,
                              .v = vf + o * kv,
                              .q = qf + o * q,
                              .gate = NULL,
                              .k_out = NULL,
                              .kc = kc + at * row,
                              .vc = vc + at * row,
                              .n_tok = first,
                              .pos0 = (int32_t)p};
      if (first < R->len)
      {
        const uint64_t o2 = o + first;
        qr[nr++] = (Q4xQkKvRun){.qfull = qf + o2 * q,
                                .k = kf + o2 * kv,
                                .v = vf + o2 * kv,
                                .q = qf + o2 * q,
                                .gate = NULL,
                                .k_out = NULL,
                                .kc = kc,
                                .vc = vc,
                                .n_tok = R->len - first,
                                .pos0 = (int32_t)(p + first)};
      }
    }
    ok = q4x_qk_kv_put_runs(qr, nr, H, KV, hd, &f->rope_swa, qn, kn, g->rms_eps, f->st);
  }
  else
  {
    for (uint32_t stg = 0; ok && stg < f->stages; stg++)
    {
      Q4xQkKvRun qr[LFM3_MAX_RUNS];
      uint32_t nr = 0;
      for (uint32_t r = 0; r < runs; r++)
        if (run[r].s->stage == stg)
        {
          const uint64_t o = run[r].off;
          qr[nr++] = (Q4xQkKvRun){.qfull = qf + o * q,
                                  .k = kf + o * kv,
                                  .v = vf + o * kv,
                                  .q = qf + o * q,
                                  .gate = NULL,
                                  .k_out = f->lsa ? kf + o * kv : NULL,
                                  .kc = f->kc_pool[l],
                                  .vc = f->vc_pool[l],
                                  .n_tok = run[r].len,
                                  .pos0 = run[r].s->pos,
                                  .block_table = run[r].s->kv.d_pages,
                                  .page_size = KV_PAGE_TOKENS};
        }
      if (nr)
        ok = q4x_qk_kv_put_runs(qr, nr, H, KV, hd, &f->rope_full[stg], qn, kn, g->rms_eps, f->st);
    }
  }
  prof_mark(f, &f->prof.t_attn_qk, &t0);
  const bool out_w4 = w_o != NULL && f->w4_q.q != NULL;
  const bool att_x16 = !out_w4 && read && n <= f->x16_rows && lfm3_mm_takes(f, L->out, D, q);
  AttnStep dsteps[LFM3_MAX_RUNS];
  uint32_t n_dense = 0;
  if (ok && f->lsa && g->kind[l] == LFM3_FULL && !read)
  {
    ok = lfm3_lsa_decode_runs(f, run, runs, l, qf, kf, gt, dsteps, &n_dense);
    prof_mark(f, &f->prof.t_attn_lsa, &t0);
  }
  else
  {
    for (uint32_t r = 0; ok && r < runs; r++)
    {
      const Lfm3Run *R = &run[r];
      const uint64_t o = R->off;
      uint32_t dense = R->len;
      if (f->lsa && g->kind[l] == LFM3_FULL)
      {
        ok = lfm3_lsa_read_attention(f, R, l, qf, kf, gt, att_x16, &dense);
        prof_mark(f, &f->prof.t_attn_lsa, &t0);
      }
      if (ok && dense)
        dsteps[n_dense++] = (AttnStep){.q = qf + o * q,
                                       .n_tok = read ? dense : R->len,
                                       .pos0 = (uint32_t)R->s->pos,
                                       .keys = {.k = sliding ? R->s->kc[l] : f->kc_pool[l],
                                                .v = sliding ? R->s->vc[l] : f->vc_pool[l],
                                                .n_keys = sliding ? f->ring : f->max_ctx,
                                                .block_table = sliding ? NULL : R->s->kv.d_pages},
                                       .gate = gt + o * H,
                                       .out = att_x16 ? NULL : f->att + o * q,
                                       .x16 = att_x16 ? f->x16 : NULL,
                                       .overflow = att_x16 ? f->overflow : NULL,
                                       .x16_row0 = att_x16 ? (uint32_t)o : 0u,
                                       .read = read};
    }
  }
  if (ok && n_dense)
    ok = attn_core_run_many(f->attn[sliding], dsteps, n_dense, f->st);
  prof_mark(f, &f->prof.t_attn_core, &t0);
  ok = ok && (out_w4 ? w4a4_quant_x(f->att, q, n, q, &f->w4_q, f->st) && w4a4_mat(w_o, D, q, &f->w4_q, n, f->y, D, f->st)
                     : lfm3_mat16(f, L->out, D, q, f->att, n, f->y, read, att_x16));
  prof_mark(f, &f->prof.t_attn_out, &t0);
  return ok;
}

bool lfm3_layer(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool fuse_out,
                bool *xn16, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  const bool last = l + 1 == g->n_layers;
  const float *next = !last ? lfm3_fv(f, f->w->layer[l + 1].attn_norm)
                            : (fuse_out ? lfm3_fv(f, f->w->out_norm) : NULL);
  float *next_xn = last && fuse_out ? f->xf : f->xn;
  const void *wg = lfm3_w4a4(f, L->ffn_gate), *wu = lfm3_w4a4(f, L->ffn_up), *wd = lfm3_w4a4(f, L->ffn_down);
  const bool ffn_any_w4 = wg || wu;
  const bool ffn_all_w4 = wg && wu;
  const bool joint = !ffn_any_w4 && !read && f->j_ffn[l];
  const bool joint1 = joint && n == 1 && !g_osmos_calib_tap;
  float *ga = joint1 ? f->jo : f->ga, *up = joint1 ? f->jo + ff : f->up;
  const MvOut fout[2] = {{f->ga, ff, ff}, {f->up, ff, ff}};
  const bool can_x16 = read && n <= f->x16_rows;
  const bool ffn16 = !ffn_any_w4 && can_x16 && lfm3_mm_takes(f, L->ffn_gate, ff, D) && lfm3_mm_takes(f, L->ffn_up, ff, D);
  const bool dn16 = !wd && can_x16 && lfm3_mm_takes(f, L->ffn_down, D, ff);
  bool next_all_w4 = false, next_any_w4 = false;
  if (!last)
    lfm3_op_w4a4(f, l + 1, &next_all_w4, &next_any_w4);
  const bool next16 = !last && !next_any_w4 && next && can_x16 && lfm3_op_takes(f, l + 1, D);
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const uint32_t gt = lfm3_type(f, L->ffn_gate), dt = lfm3_type(f, L->ffn_down);
  const bool fused_ffn = !ffn_any_w4 && !wd && !f->npu && read && ffn16 && dn16 && gt == lfm3_type(f, L->ffn_up) &&
                         mm_swiglu_x16_ok(gt, ff, D) && n16 * ff * 2u <= (uint64_t)f->max_tokens * ff * F;
  /* For Q8_0 decode/verify, mv_joint is faster at n = 1..4 while fused mv_gate_up_swiglu wins at n >= 5 */
  enum { LFM3_Q8_SWIGLU_MIN_TOK = 5u };
  const bool fused_mv = !ffn_any_w4 && !wd && !f->npu && !read && gt == lfm3_type(f, L->ffn_up) &&
                        mv_gate_up_swiglu_ok(gt) && (gt != QTYPE_Q8_0 || n >= LFM3_Q8_SWIGLU_MIN_TOK);
  double t0 = f->prof.level >= 2 ? osmos_now_s() * 1e6 : 0.0;
  bool ok = g->kind[l] == LFM3_CONV ? conv(f, run, runs, l, n, read, *xn16)
                                    : attention(f, run, runs, l, n, read, *xn16);
  ok = ok && osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ATTN, l, f->y, n, D, f->st);
  if (g->kind[l] == LFM3_CONV)
    prof_mark(f, &f->prof.t_conv, &t0);
  else if (f->prof.level >= 2)
    t0 = osmos_now_s() * 1e6;
  ok = ok && (ffn_any_w4 ? w4a4_post_add_pre(f->h, f->y, lfm3_fv(f, L->post_attn_norm), g->rms_eps,
                                             lfm3_fv(f, L->ffn_norm), g->rms_eps, n, D, ffn_all_w4 ? NULL : f->xn,
                                             &f->w4_d, NULL, NULL, NULL, 0, f->st)
              : ffn16    ? ops_rms_add_rms_x16(f->h, f->y, lfm3_fv(f, L->post_attn_norm), lfm3_fv(f, L->ffn_norm),
                                               g->rms_eps, D, n, f->npu ? f->xn : NULL, f->x16, f->overflow, f->st)
                         : ops_rms_add_rms(f->h, f->y, lfm3_fv(f, L->post_attn_norm), lfm3_fv(f, L->ffn_norm),
                                           g->rms_eps, D, n, f->xn, f->st));
  prof_mark(f, &f->prof.t_norm, &t0);
  if (ok && wg && wu && wd && f->w4_ff.q)
  {
    /* Fused W4A4 gate + up + SwiGLU directly into W4a4Act (zero F32 ga/up DRAM traffic, 0-ULP M=1..2048) */
    ok = w4a4_gate_up_swiglu(wg, wu, ff, D, &f->w4_d, n, &f->w4_ff, f->st) &&
         w4a4_mat(wd, D, ff, &f->w4_ff, n, f->y, D, f->st);
  }
  else if (ok && (wg || wu || wd))
  {
    ok = (wg ? w4a4_mat(wg, ff, D, &f->w4_d, n, ga, ff, f->st) : lfm3_mat(f, L->ffn_gate, ff, D, f->xn, n, ga, read)) &&
         (wu ? w4a4_mat(wu, ff, D, &f->w4_d, n, up, ff, f->st) : lfm3_mat(f, L->ffn_up, ff, D, f->xn, n, up, read)) &&
         (wd && f->w4_ff.q ? w4a4_swiglu_quant(ga, up, n, ff, NULL, &f->w4_ff, f->st) &&
                                 w4a4_mat(wd, D, ff, &f->w4_ff, n, f->y, D, f->st)
                           : ops_swiglu(ga, up, ff, INFINITY, NULL, n, ga, f->st) &&
                                 lfm3_mat(f, L->ffn_down, D, ff, ga, n, f->y, read));
  }
  else if (ok && fused_ffn)
  {
    /* Fused gate + up + SwiGLU directly from f->x16 into disjoint f->ga (tiled f16), then ffn_down: 0 F32 ga/up traffic */
    ok = mm_tokens_swiglu_x16(gt, lfm3_dev(f, L->ffn_gate), lfm3_dev(f, L->ffn_up), ff, D, f->x16, n, INFINITY, f->ga,
                              f->overflow, f->st) &&
         mm_tokens_x16(dt, lfm3_dev(f, L->ffn_down), D, f->y, D, NULL, 0, NULL, 0, ff, f->ga, n, f->st);
  }
  else if (ok && fused_mv)
  {
    /* Decode/verify fused gate + up + SwiGLU: -24 ops_swiglu launches/step & -67% FFN intermediate DRAM (0-ULP) */
    ok = mv_gate_up_swiglu(gt, lfm3_dev(f, L->ffn_gate), lfm3_dev(f, L->ffn_up), ff, D, f->xn, D, n, f->ga, ff,
                           f->st) &&
         lfm3_mat(f, L->ffn_down, D, ff, f->ga, n, f->y, read);
  }
  else
  {
    /* In-place SwiGLU into ga (eliminates f->act scratch buffer) */
    ok = ok &&
         (joint1  ? mv_strided(gt, f->j_ffn[l], 2 * ff, D, f->xn, D, 1, f->jo, 2 * ff, f->st)
          : joint ? mv_joint(gt, f->j_ffn[l], D, f->xn, D, n, fout, 2, f->st)
                  : lfm3_ffn_in(f, L, ff, D, n, ga, up, read, ffn16, err)) &&
         (dn16 ? ops_swiglu_x16(ga, up, ff, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->st) &&
                     mm_tokens_x16(dt, lfm3_dev(f, L->ffn_down), D, f->y, D, NULL, 0, NULL, 0, ff, f->x16, n, f->st)
               : ops_swiglu(ga, up, ff, INFINITY, NULL, n, ga, f->st) && lfm3_mat(f, L->ffn_down, D, ff, ga, n, f->y, read));
  }
  prof_mark(f, &f->prof.t_ffn, &t0);
  if (ok && (f->ad.sites & OSMOS_ADAPTER_FFN))
    ok = osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->y, n, D, f->st);
  float *tap_dst = f->df && f->tap_of[l] >= 0 ? f->taps + (uint64_t)f->tap_of[l] * D : NULL;
  const uint32_t tap_stride = tap_dst ? (uint32_t)((uint64_t)f->df->geo.n_taps * D) : 0u;
  ok = ok && (next_any_w4 ? w4a4_post_add_pre(f->h, f->y, lfm3_fv(f, L->post_ffn_norm), g->rms_eps, next, g->rms_eps, n,
                                              D, next_all_w4 ? NULL : next_xn, &f->w4_d, NULL, NULL, tap_dst, tap_stride,
                                              f->st)
              : next16    ? ops_rms_add_rms_x16_tap(f->h, f->y, lfm3_fv(f, L->post_ffn_norm), next, g->rms_eps, D, n,
                                                    NULL, f->x16, f->overflow, tap_dst, tap_stride, f->st)
                          : ops_rms_add_rms_tap(f->h, f->y, lfm3_fv(f, L->post_ffn_norm), next, g->rms_eps, D, n,
                                                next_xn, tap_dst, tap_stride, f->st));
  prof_mark(f, &f->prof.t_norm, &t0);
  *xn16 = next16;
  return ok;
}
