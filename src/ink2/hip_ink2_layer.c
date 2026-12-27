/* Inkling-2 single-slot forward pass (ink2_impl.h): attention residuals, loop controls, projections, conv/window tails,
   attention core, MoE dispatch, and post-FFN conv */
#include <hip/hip_runtime_api.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

typedef struct SwCopyBack
{
  Ink2Tail *tk, *tv;
  const uint16_t *bk, *bv;
  uint32_t n_keys;
} SwCopyBack;

static bool rms_w4(Ink2Forward *f, const float *x, const float *w, uint32_t n, uint32_t C, float *y, float *fallback,
                   const W4a4Act *act)
{
  const float eps = f->w->geo.rms_eps;
  if (C <= OPS_RMS_ADD_MAX_DIM)
    return w4a4_rms_quant(x, C, w, eps, n, C, y, C, act, f->st);
  float *dst = y ? y : fallback;
  return ops_rms(x, C, C, w, eps, n, dst, C, f->st) && w4a4_quant_x(dst, C, n, C, act, f->st);
}

bool ink2_run_layer(Ink2Forward *f, Ink2Seq *const *seqs, const uint32_t *lens, const uint32_t *at, uint32_t runs,
                    uint32_t n, int step, int l, int next_l, int slot, bool looped, uint32_t *nb, uint32_t nbank,
                    float res_scale, float conv_res, float conv_scale, float dyn_scale, char *err)
{
  const Ink2Weights *W = f->w;
  const Ink2Geometry *g = &W->geo;
  const Ink2Layer *L = &W->layer[l];
  const Ink2Dev *d = &f->L[l];
  const uint32_t C = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads,
                 D = (uint32_t)g->head_dim, R = (uint32_t)g->d_rel, taps = (uint32_t)g->conv, maxb = f->maxb,
                 K = (uint32_t)g->n_used;
  const uint64_t nC = (uint64_t)n * C;
  const bool full = !g->sliding[l], boundary = l % g->res_block == 0;
#define GPU(x)                                                                                                         \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(x))                                                                                                          \
      return osmos_fail(err, "a GPU call failed: " #x);                                                                \
  } while (0)
  if (looped) /* the layer's messages: q, k, v, ffn */
    GPU(ink2_attn_res(d->msg_q, INK2_CTRLS, f->bank, nbank, f->maxbank, f->bank_out, n, C, g->rms_eps, res_scale,
                      f->msg, f->res_sc, f->st));
  for (int k = 0; f->mtp && k + 1 < f->mtp->n_taps; k++)
    if (f->mtp->targets[k] == step)
      GPU(ink2_mtp_tap(f, k, f->h, n));
  for (int k = 0; f->df && k + 1 < f->df->geo.n_taps; k++)
    if (f->df->geo.taps[k] == step)
      GPU(ink2_df_tap(f, k, f->h, n));

  const float *aq = f->h, *ak = f->h, *av = f->h;
  if (d->attn_res_q)
  {
    GPU(ink2_attn_res(d->attn_res_q, full ? 3 : 1, f->blocks, *nb, maxb, f->h, n, C, g->rms_eps, res_scale, f->a3,
                      f->res_sc, f->st));
    aq = f->a3, ak = full ? f->a3 + nC : f->a3, av = full ? f->a3 + 2 * nC : f->a3;
  }
  OpsCtrl qkv_ctrl[3];
  const OpsCtrl *proj_ctrl = NULL;
  if (looped)
  {
    const float *const xs[3] = {aq, ak, av};
    const bool fuse_proj = ink2_proj_can_batch(f, L, n);
    bool cok = false;
    if (ink2_controls3(f, L, d, xs, f->msg, n, fuse_proj ? NULL : f->ctl, &cok))
    {
      GPU(cok);
      if (fuse_proj)
      {
        for (int c = 0; c < 3; c++)
          qkv_ctrl[c] = (OpsCtrl){xs[c], f->msg + (uint64_t)c * nC, f->cgain3 + (uint64_t)c * MM_BATCH_TOKENS * C,
                                  f->cforget3 + (uint64_t)c * MM_BATCH_TOKENS * C, NULL};
        proj_ctrl = qkv_ctrl;
      }
      else
        aq = f->ctl, ak = f->ctl + nC, av = f->ctl + 2 * nC;
    }
    else
    {
      GPU(ink2_control(f, L, d, INK2_CTRL_Q, aq, f->msg, n, f->ctl) &&
          ink2_control(f, L, d, INK2_CTRL_K, ak, f->msg + nC, n, f->ctl + nC) &&
          ink2_control(f, L, d, INK2_CTRL_V, av, f->msg + 2 * nC, n, f->ctl + 2 * nC));
      aq = f->ctl, ak = f->ctl + nC, av = f->ctl + 2 * nC;
    }
  }
  const bool apart = full || looped;
  const float *q_norm = full ? d->q_norm : d->attn_norm;
  const float *k_norm = full ? d->k_norm : d->attn_norm, *v_norm = full ? d->v_norm : d->attn_norm;
  const float *xk = apart ? f->kn : f->xn, *xv = apart ? f->vn : f->xn;
  float *dyn_k = full ? f->dyn : NULL, *dyn_v = full ? f->dyn + (uint64_t)n * KV * taps : NULL;
  bool ready, pok = false, sink_done = false;
  if (ink2_proj_batch(f, L, d, full, apart, aq, ak, av, q_norm, k_norm, v_norm, n, dyn_k, dyn_v, proj_ctrl, &sink_done,
                      &pok))
    GPU(pok && (sink_done || ink2_mat(f, L->sink, d->sink, f->xn, n, f->sink)));
  else if (ink2_is_w4(f, L->q) && ink2_is_w4(f, L->gate) && ink2_is_w4(f, L->rel))
  {
    const W4a4Act act = {f->w4_x_q, f->w4_x_sx, C, f->max_tokens};
    const W4a4Out qgr[3] = {{d->q, H * D, f->q, H * D}, {d->gate, H * D, f->gate, H * D}, {d->rel, H * R, f->rel, H * R}};
    GPU(rms_w4(f, aq, q_norm, n, C, f->xn, f->xn, &act) && w4a4_mat_multi(qgr, 3, C, &act, n, f->st));
    if (!apart)
    {
      if (ink2_is_w4(f, L->k) && ink2_is_w4(f, L->v))
      {
        const W4a4Out kv[2] = {{d->k, KV * D, f->k, KV * D}, {d->v, KV * D, f->v, KV * D}};
        GPU(w4a4_mat_multi(kv, 2, C, &act, n, f->st));
      }
      else
        GPU(ink2_mat2(f, L->k, d->k, f->k, L->v, d->v, f->v, f->xn, n, false));
    }
    GPU(ink2_mat(f, L->sink, d->sink, f->xn, n, f->sink));
    if (apart)
    {
      if (ink2_is_w4(f, L->k))
        GPU(rms_w4(f, ak, k_norm, n, C, full ? f->kn : NULL, f->kn, &act) &&
            w4a4_mat(d->k, KV * D, C, &act, n, f->k, KV * D, f->st) &&
            (!full || ink2_mat(f, L->k_conv_proj, d->k_conv_proj, xk, n, dyn_k)));
      else
        GPU(ink2_rms_for(f, L->k, ak, k_norm, n, f->kn, &ready) &&
            ink2_mat2(f, L->k, d->k, f->k, NULL, NULL, NULL, xk, n, ready) &&
            (!full || ink2_mat2(f, L->k_conv_proj, d->k_conv_proj, dyn_k, NULL, NULL, NULL, xk, n, ready)));
      if (ink2_is_w4(f, L->v))
        GPU(rms_w4(f, av, v_norm, n, C, full ? f->vn : NULL, f->vn, &act) &&
            w4a4_mat(d->v, KV * D, C, &act, n, f->v, KV * D, f->st) &&
            (!full || ink2_mat(f, L->v_conv_proj, d->v_conv_proj, xv, n, dyn_v)));
      else
        GPU(ink2_rms_for(f, L->v, av, v_norm, n, f->vn, &ready) &&
            ink2_mat2(f, L->v, d->v, f->v, NULL, NULL, NULL, xv, n, ready) &&
            (!full || ink2_mat2(f, L->v_conv_proj, d->v_conv_proj, dyn_v, NULL, NULL, NULL, xv, n, ready)));
    }
  }
  else
  {
    GPU(ink2_rms_for(f, L->q, aq, q_norm, n, f->xn, &ready));
    const bool xn16 = ready;
    GPU(ink2_mat2(f, L->q, d->q, f->q, L->gate, d->gate, f->gate, f->xn, n, ready) &&
        ink2_mat2(f, L->rel, d->rel, f->rel, NULL, NULL, NULL, f->xn, n, xn16) &&
        ink2_mat2(f, L->sink, d->sink, f->sink, NULL, NULL, NULL, f->xn, n, xn16));
    if (apart)
    {
      GPU(ink2_rms_for(f, L->k, ak, k_norm, n, f->kn, &ready) &&
          ink2_mat2(f, L->k, d->k, f->k, NULL, NULL, NULL, xk, n, ready) &&
          (!full || ink2_mat2(f, L->k_conv_proj, d->k_conv_proj, dyn_k, NULL, NULL, NULL, xk, n, ready)));
      GPU(ink2_rms_for(f, L->v, av, v_norm, n, f->vn, &ready) &&
          ink2_mat2(f, L->v, d->v, f->v, NULL, NULL, NULL, xv, n, ready) &&
          (!full || ink2_mat2(f, L->v_conv_proj, d->v_conv_proj, dyn_v, NULL, NULL, NULL, xv, n, ready)));
    }
    else
      GPU(ink2_mat2(f, L->k, d->k, f->k, L->v, d->v, f->v, f->xn, n, xn16));
  }

  /* Phase A2 begins (Phase A1 buffers a3/kn/vn/ctl/cgate..cforget3 are dead) */
  bool all_split = true;
  for (uint32_t r = 0; r < runs; r++)
    if (lens[r] > ATTN_TILE)
      all_split = false;
  const bool att16 = all_split && n <= f->x16_rows && L->out->dims[0] == (uint64_t)H * D &&
                     ink2_mm_takes(f, ink2_mat_type(f, L->out), (uint32_t)L->out->dims[1], H * D);
  AttnStep steps[INK2_MAX_RUNS];
  const Ink2PrepShared psh = {H, KV, D, R, taps, d->q_clip, d->rel_clip, d->k_conv, d->v_conv, g->q_clip, g->rel_clip,
                              g->k_clip, g->rms_eps, conv_res, full ? dyn_scale : conv_scale,
                              full ? g->log_alpha : 0.0f, (float)g->log_floor, full, f->v8,
                              full ? KV_PAGE_TOKENS : 0u};
  uint32_t sw_used = 0;
  for (uint32_t r0 = 0; r0 < runs; r0 += INK2_RUNS_MAX)
  {
    const uint32_t nr_b = runs - r0 < INK2_RUNS_MAX ? runs - r0 : INK2_RUNS_MAX;
    Ink2PrepRun pruns[INK2_RUNS_MAX];
    Ink2Tail *cks[INK2_RUNS_MAX], *cvs[INK2_RUNS_MAX];
    SwCopyBack swb[INK2_RUNS_MAX];
    uint32_t n_swb = 0;
    for (uint32_t i = 0; i < nr_b; i++)
    {
      const uint32_t r = r0 + i;
      Ink2Seq *s = seqs[r];
      const uint32_t nr = lens[r], a = at[r], pos = (uint32_t)s->pos;
      Ink2Tail *ck = &s->conv[slot][INK2_CONV_K], *cv = &s->conv[slot][INK2_CONV_V];
      const float *hk = ink2_tail_last(ck, taps - 1), *hv = ink2_tail_last(cv, taps - 1);
      float *keep_k = ink2_tail_claim(ck, nr), *keep_v = ink2_tail_claim(cv, nr);
      uint32_t n_keys = pos + nr;
      void *store_k, *store_v;
      const void *keys, *vals;
      const int32_t *bt = full ? s->kv.d_pages : NULL;
      if (full)
      {
        store_k = f->k_pool[slot], store_v = f->v_pool[slot];
        keys = f->k_pool[slot], vals = f->v_pool[slot];
      }
      else
      {
        Ink2Tail *tk = &s->kw[slot], *tv = &s->vw[slot];
        const uint32_t want = tk->held < (uint32_t)g->window - 1 ? tk->held : (uint32_t)g->window - 1;
        const uint32_t prefix = want + (pos - want) % ATTN_TILE;
        n_keys = prefix + nr;
        if (nr <= f->win_step)
        {
          GPU(ink2_tail_room(tk, nr, f->sw_stage, f->sw_stage_bytes, f->st) &&
              ink2_tail_room(tv, nr, f->sw_stage, f->sw_stage_bytes, f->st));
          store_k = ink2_tail_claim(tk, nr), store_v = ink2_tail_claim(tv, nr);
          if (!store_k || !store_v)
            return osmos_fail(err, "a layer's keys past its cache's room");
          keys = ink2_tail_last(tk, n_keys), vals = ink2_tail_last(tv, n_keys);
        }
        else
        {
          if (prefix > tk->held || prefix > tv->held || (uint64_t)sw_used + n_keys > f->sw_rows)
            return osmos_fail(err, "a layer's sliding keys past staging room");
          const uint64_t kv_d = (uint64_t)KV * D;
          uint16_t *bk = f->sw_k + (uint64_t)sw_used * kv_d, *bv = f->sw_v + (uint64_t)sw_used * kv_d;
          sw_used += n_keys;
          if (prefix)
            GPU(hipMemcpyAsync(bk, ink2_tail_last(tk, prefix), (uint64_t)prefix * kv_d * 2, hipMemcpyDeviceToDevice,
                               f->st) == hipSuccess &&
                hipMemcpyAsync(bv, ink2_tail_last(tv, prefix), (uint64_t)prefix * kv_d * 2, hipMemcpyDeviceToDevice,
                               f->st) == hipSuccess);
          store_k = bk + (uint64_t)prefix * kv_d, store_v = bv + (uint64_t)prefix * kv_d;
          keys = bk, vals = bv;
          swb[n_swb++] = (SwCopyBack){tk, tv, bk, bv, n_keys};
        }
      }
      float *kr = f->k + (uint64_t)a * KV * D, *vr = f->v + (uint64_t)a * KV * D;
      const uint64_t dyn_at = (uint64_t)a * KV * taps;
      cks[i] = ck, cvs[i] = cv;
      pruns[i] = (Ink2PrepRun){nr, pos, f->q + (uint64_t)a * H * D, f->rel + (uint64_t)a * H * R,
                               kr, dyn_k ? dyn_k + dyn_at : NULL, hk, vr, dyn_v ? dyn_v + dyn_at : NULL, hv,
                               NULL, keep_k, NULL, keep_v, store_k, store_v, bt};
      const uint32_t pos0 = full ? 0 : pos + nr - n_keys;
      steps[r] = (AttnStep){f->q + (uint64_t)a * H * D, nr, pos, NULL,
                            {.k = keys, .v = vals, .key0 = pos0, .n_keys = n_keys, .block_table = bt},
                            f->rel + (uint64_t)a * H * R, d->rel_proj, f->sink + (uint64_t)a * H,
                            f->gate + (uint64_t)a * H * D, f->att + (uint64_t)a * H * D, att16 ? f->x16 : NULL,
                            att16 ? f->overflow : NULL, att16 ? a : 0, false, NULL, NULL, 0};
    }
    GPU(ink2_attn_prep_runs(&psh, pruns, nr_b, f->st));
    for (uint32_t i = 0; i < nr_b; i++)
      GPU((pruns[i].kkeep || ink2_tail_put(cks[i], pruns[i].kx, pruns[i].n_tok, f->st)) &&
          (pruns[i].vkeep || ink2_tail_put(cvs[i], pruns[i].vx, pruns[i].n_tok, f->st)));
    const uint64_t kv_d = (uint64_t)KV * D;
    for (uint32_t i = 0; i < n_swb; i++)
    {
      const uint32_t keep_new = swb[i].n_keys < swb[i].tk->keep ? swb[i].n_keys : swb[i].tk->keep;
      const uint64_t off = (uint64_t)(swb[i].n_keys - keep_new) * kv_d;
      const uint64_t bytes = (uint64_t)keep_new * kv_d * 2;
      GPU(hipMemcpyAsync(swb[i].tk->d, swb[i].bk + off, bytes, hipMemcpyDeviceToDevice, f->st) == hipSuccess &&
          hipMemcpyAsync(swb[i].tv->d, swb[i].bv + off, bytes, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
      swb[i].tk->held = swb[i].tv->held = keep_new;
    }
  }
  ink2_pf(f, PF_IN);
  GPU(attn_core_run_many(f->attn[full], steps, runs, f->st));
  ink2_pf(f, full ? PF_FULL : PF_ATTN);
  GPU(ink2_mat2(f, L->out, d->out, f->o, NULL, NULL, NULL, f->att, n, att16));
  if (boundary)
  {
    if (*nb >= maxb)
      return osmos_fail(err, "more blocks than the geometry's");
    GPU(hipMemcpy2DAsync(f->blocks + (uint64_t)(*nb) * C, (uint64_t)maxb * C * 4, f->h, (uint64_t)C * 4,
                         (uint64_t)C * 4, n, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
    (*nb)++;
  }
  /* an adapter's directions come out of what a write adds, past its conv: the conv's weights are a channel's own, so a
     direction taken out before it comes back. its conv then adds nothing, and the residual is added after */
  const bool ad_attn = osmos_adapter_gpu_active(&f->ad, OSMOS_SITE_ATTN, l);
  for (uint32_t r0 = 0; r0 < runs; r0 += INK2_RUNS_MAX)
  {
    const uint32_t nr_b = runs - r0 < INK2_RUNS_MAX ? runs - r0 : INK2_RUNS_MAX;
    Ink2ConvRun cruns[INK2_RUNS_MAX];
    Ink2Tail *cts[INK2_RUNS_MAX];
    for (uint32_t i = 0; i < nr_b; i++)
    {
      const uint32_t r = r0 + i;
      const uint64_t aC = (uint64_t)at[r] * C;
      Ink2Tail *ct = &seqs[r]->conv[slot][INK2_CONV_OUT];
      const float *hist = ink2_tail_last(ct, taps - 1);
      float *keep = ink2_tail_claim(ct, lens[r]);
      cts[i] = ct;
      cruns[i] = (Ink2ConvRun){f->o + aC, hist, boundary || ad_attn ? NULL : f->h + aC, f->r + aC, keep, lens[r]};
    }
    GPU(ink2_conv_keep_runs(cruns, nr_b, C, taps, d->out_conv, conv_res, conv_scale, f->st));
    for (uint32_t i = 0; i < nr_b; i++)
      GPU(cruns[i].keep || ink2_tail_put(cts[i], cruns[i].x, cruns[i].n_tok, f->st));
  }
  if (ad_attn)
    GPU(osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ATTN, l, f->r, n, C, f->st) &&
        (boundary || ink2_axpy(f->r, f->h, nC, 1.0f, f->st)));

  /* Phase A2 is dead; f->msg (ph_a_base) is still live for FFN loop control; f->tmp (ph_a1) starts */
  GPU(ink2_attn_res(d->ffn_res_q, 1, f->blocks, *nb, maxb, f->r, n, C, g->rms_eps, res_scale, f->tmp, f->res_sc,
                    f->st));
  const bool ctl16 = looped && n <= f->x16_rows &&
                     ink2_mm_takes(f, ink2_mat_type(f, L->router), (uint32_t)L->router->dims[1],
                                   (uint32_t)L->router->dims[0]);
  if (looped)
    GPU(ink2_control(f, L, d, INK2_CTRL_FFN, f->tmp, f->msg + 3 * nC, n, ctl16 ? NULL : f->tmp));
  if (ctl16)
  {
    const OpsCtrl ctl = {f->tmp, f->msg + 3 * nC, f->cgain, f->cforget, NULL};
    GPU(ops_rms_x16_ctrl(&ctl, C, d->ffn_norm, g->rms_eps, n, f->xn, C, f->x16, f->overflow, f->st));
    f->router16 = true;
  }
  else
    GPU(ink2_rms_for(f, L->router, f->tmp, d->ffn_norm, n, f->xn, &f->router16));
  ink2_pf(f, PF_MID);

  /* Phase B (MoE): f->xn / f->x16 are persistent, Phase A is dead */
  if (!ink2_moe(f, l, next_l, n, err))
    return false;
  ink2_pf(f, PF_MOE);
  const bool ad_ffn = osmos_adapter_gpu_active(&f->ad, OSMOS_SITE_FFN, l); /* (as the attention's) */
  for (uint32_t r0 = 0; r0 < runs; r0 += INK2_RUNS_MAX)
  {
    const uint32_t nr_b = runs - r0 < INK2_RUNS_MAX ? runs - r0 : INK2_RUNS_MAX;
    Ink2MoeConvRun mruns[INK2_RUNS_MAX];
    uint32_t nm = 0;
    for (uint32_t i = 0; i < nr_b; i++)
    {
      const uint32_t r = r0 + i;
      Ink2Tail *cf = &seqs[r]->conv[slot][INK2_CONV_FFN];
      const uint32_t nr = lens[r];
      const uint64_t aC = (uint64_t)at[r] * C, aK = (uint64_t)at[r] * K;
      const float *add = ad_ffn ? NULL : f->r + aC;
      const float *hist = ink2_tail_last(cf, taps - 1);
      float *keep = ink2_tail_claim(cf, nr);
      if (keep)
        mruns[nm++] = (Ink2MoeConvRun){f->m_a + aK, f->m_row + aK, hist, add, f->h + aC, keep, nr};
      else
        GPU(ink2_moe_sum(f->moe + aC, f->ed, f->m_a + aK, f->m_row + aK, K, nr, C, f->st) &&
            ink2_conv_put(cf, f->moe + aC, nr, C, taps, d->ffn_out_conv, conv_res, conv_scale, add, f->h + aC,
                          f->st));
    }
    if (nm)
      GPU(ink2_moe_conv_runs(f->ed, K, mruns, nm, C, taps, d->ffn_out_conv, conv_res, conv_scale, f->st));
  }
  if (ad_ffn)
    GPU(osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->h, n, C, f->st) &&
        ink2_axpy(f->h, f->r, nC, 1.0f, f->st));
  if (f->tap)
  {
    GPU(gpu_stream_drain(f->st));
    f->tap(f->tap_arg, slot, "l_out", f->h, n, C);
  }
#undef GPU
  return true;
}
