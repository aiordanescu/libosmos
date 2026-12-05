/* Inkling-2-Small's forward, a step (osmos/ink2/forward.h): every run's rows through each layer together - a layer's
   matrices, controls and experts once for them all, a sequence's own state (its convs' tails, its keys, its
   attention) run by run - the head on the kept rows, their logits and pick (osmos/gpu/kept.h) */
#define _GNU_SOURCE
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "ink2_impl.h"
#include "osmos/model/tensor.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/mem/experts.h"
#include "osmos/model/moe_route.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/run/gpu.h"
#include "osmos/mem/arena.h"
#include "osmos/err.h"

/* the step's runs (seqs[r] the next lens[r] of tok, its rows from at[r]; n in all) through the layers once */
static bool run(Ink2Forward *f, Ink2Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tok,
                uint32_t n, char *err)
{
  const Ink2Weights *W = f->w;
  const Ink2Geometry *g = &W->geo;
  const uint32_t C = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads,
                 D = (uint32_t)g->head_dim, R = (uint32_t)g->d_rel, taps = (uint32_t)g->conv, maxb = f->maxb,
                 K = (uint32_t)g->n_used;
  uint32_t at[INK2_MAX_RUNS];
  for (uint32_t r = 0, a = 0; r < runs; a += lens[r++])
    at[r] = a;
  const bool bare = g->keys == INK2_KEYS_UNSLOTH_SMALL; /* its convs' residual and scale not applied */
  const float res_scale = 1.0f / sqrtf((float)C), conv_res = bare ? 0.0f : 1.0f,
              conv_scale = bare ? 1.0f : 1.0f / sqrtf((float)taps + 1),
              dyn_scale = bare ? 1.0f : 1.0f / sqrtf(2.0f * taps + 1);
#define GPU(x)                                                                                                         \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(x))                                                                                                          \
      return osmos_fail(err, "a GPU call failed: " #x);                                                       \
  } while (0)
  ink2_pf(f, -1);
  memcpy(f->pin_tok, tok, (size_t)n * 4);
  GPU(hipMemcpyAsync(f->ids_d, f->pin_tok, (size_t)n * 4, hipMemcpyHostToDevice, f->st) == hipSuccess);
  GPU(ops_embed(W->embed->type, f->embed, C, f->ids_d, n, 1, f->h, f->st));
  GPU(ops_rms(f->h, C, C, f->embed_norm, g->rms_eps, n, f->h, C, f->st));
  for (uint32_t r = 0; r < runs; r++) /* every tail's room first: the step's reads and writes in one place */
    for (int c = 0; c < INK2_CONVS; c++)
      for (int sl = 0; sl < g->n_slots; sl++)
        GPU(ink2_tail_room(&seqs[r]->conv[sl][c], lens[r]));
  uint32_t nb = 0;
  f->passes++;
  ink2_pf(f, PF_HEAD);
  for (uint32_t r = 0; (f->mtp || f->df) && r < runs; r++) /* the drafter's taps: each run's rows of the step's */
    seqs[r]->tap_row0 = at[r], seqs[r]->tap_pos0 = seqs[r]->pos, seqs[r]->tap_step = f->steps;
  /* the slots in their order: the prelude, the core `passes` times (each from the prelude's output and blocks; a pass
     after the first its own slots and its layers' messages from the pass before's bank), the tail */
  const int core = g->loop.passes ? g->loop.end - g->loop.start : 0, passes = core ? g->loop.passes : 1,
            cs = core ? g->loop.start : g->n_layers;
  const uint64_t nC = (uint64_t)n * C;
  uint32_t pre_nb = 0, nbank = 0;
  for (int step = 0; step < g->n_slots; step++)
  {
    const int in = step - cs, pass = core && in >= 0 && in < passes * core ? in / core : -1;
    const int l = pass >= 0 ? cs + in % core : step < cs ? step : step - (passes - 1) * core;
    const int slot = pass > 0 ? g->n_layers + (pass - 1) * core + in % core : l;
    const bool looped = pass > 0;
    if (core && step == cs) /* the prelude's output and blocks: each pass's start */
    {
      GPU(hipMemcpyAsync(f->pre_h, f->h, nC * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
      pre_nb = nb;
    }
    if (looped && l == cs) /* the pass before's bank (its blocks after its first) and output; then the prelude's */
    {
      nbank = nb - pre_nb - 1;
      if (nbank > f->maxbank)
        return osmos_fail(err, "a pass's blocks past the loop's bank");
      if (nbank)
        GPU(hipMemcpy2DAsync(f->bank, (uint64_t)f->maxbank * C * 4, f->blocks + (uint64_t)(pre_nb + 1) * C,
                             (uint64_t)maxb * C * 4, (uint64_t)nbank * C * 4, n, hipMemcpyDeviceToDevice,
                             f->st) == hipSuccess);
      GPU(hipMemcpyAsync(f->bank_out, f->h, nC * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess &&
          hipMemcpyAsync(f->h, f->pre_h, nC * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
      nb = pre_nb;
    }
    const Ink2Layer *L = &W->layer[l];
    const Ink2Dev *d = &f->L[l];
    const bool full = !g->sliding[l], boundary = l % g->res_block == 0;
    if (looped) /* the layer's messages: q, k, v, ffn */
      GPU(ink2_attn_res(d->msg_q, INK2_CTRLS, f->bank, nbank, f->maxbank, f->bank_out, n, C, g->rms_eps, res_scale,
                        f->msg, f->res_sc, f->st));
    for (int k = 0; f->mtp && k + 1 < f->mtp->n_taps; k++) /* h entering a target layer: the attention residual's
                                                              running partial */
      if (f->mtp->targets[k] == step) /* (a step of the slots' order: unlooped, the layer) */
        GPU(ink2_mtp_tap(f, k, f->h, n, 0));
    for (int k = 0; f->df && k + 1 < f->df->geo.n_taps; k++)
      if (f->df->geo.taps[k] == step)
        GPU(ink2_df_tap(f, k, f->h, n, 0));
    const float *aq = f->h, *ak = f->h, *av = f->h;
    if (d->attn_res_q)
    {
      GPU(ink2_attn_res(d->attn_res_q, full ? 3 : 1, f->blocks, nb, maxb, f->h, n, C, g->rms_eps, res_scale, f->a3,
                        f->res_sc, f->st));
      aq = f->a3, ak = full ? f->a3 + (uint64_t)n * C : f->a3, av = full ? f->a3 + (uint64_t)2 * n * C : f->a3;
    }
    OpsCtrl qkv_ctrl[3];
    const OpsCtrl *proj_ctrl = NULL;
    if (looped) /* each input by its message: a sliding layer's q, k and v then apart */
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
    const bool apart = full || looped; /* q, k and v each their own norm's */
    const float *k_norm = full ? d->k_norm : d->attn_norm, *v_norm = full ? d->v_norm : d->attn_norm;
    bool ready, pok = false;
    const float *q_norm = full ? d->q_norm : d->attn_norm;
    const float *xk = apart ? f->kn : f->xn, *xv = apart ? f->vn : f->xn;
    float *dyn_k = full ? f->dyn : NULL, *dyn_v = full ? f->dyn + (uint64_t)n * KV * taps : NULL;
    if (ink2_proj_batch(f, L, d, full, apart, aq, ak, av, q_norm, k_norm, v_norm, n, dyn_k, dyn_v, proj_ctrl, &pok))
      GPU(pok && ink2_mat(f, L->sink, d->sink, f->xn, n, f->sink));
    else
    {
      GPU(ink2_rms_for(f, L->q, aq, q_norm, n, f->xn, &ready));
      const bool xn16 = ready; /* x16 xn's f16, every row (the q norm's): the other matrices on xn too, not converted again */
      /* the projections on xn in pairs through its one f16 (the norm's; a sliding layer's k and v too: xn theirs),
         then a full layer's k on kn and v on vn, each its norm's f16 - each matrix's bits its own launch's */
      GPU(ink2_mat2(f, L->q, d->q, f->q, L->gate, d->gate, f->gate, f->xn, n, ready) &&
          ink2_mat2(f, L->rel, d->rel, f->rel, NULL, NULL, NULL, f->xn, n, xn16));
      if (apart)
      {
        GPU(ink2_rms_for(f, L->k, ak, k_norm, n, f->kn, &ready) &&
            ink2_mat2(f, L->k, d->k, f->k, NULL, NULL, NULL, xk, n, ready));
        GPU(ink2_rms_for(f, L->v, av, v_norm, n, f->vn, &ready) &&
            ink2_mat2(f, L->v, d->v, f->v, NULL, NULL, NULL, xv, n, ready));
      }
      else
        GPU(ink2_mat2(f, L->k, d->k, f->k, L->v, d->v, f->v, f->xn, n, xn16));
      GPU(apart ? ink2_mat(f, L->sink, d->sink, f->xn, n, f->sink) /* (x16 vn's now: xn converted) */
                : ink2_mat2(f, L->sink, d->sink, f->sink, NULL, NULL, NULL, f->xn, n, xn16));
      if (full)
      {
        GPU(ink2_mat(f, L->k_conv_proj, d->k_conv_proj, xk, n, dyn_k));
        GPU(ink2_mat(f, L->v_conv_proj, d->v_conv_proj, xv, n, dyn_v));
      }
    }
    /* a decode's split attention: its fold writes the out matrix's f16 too (an mm one's) */
    bool all_split = true;
    for (uint32_t r = 0; r < runs; r++)
      if (lens[r] > ATTN_TILE)
        all_split = false;
    const bool att16 = all_split && n <= f->x16_rows && L->out->dims[0] == (uint64_t)H * D &&
                       ink2_mm_takes(f, ink2_type(L->out), (uint32_t)L->out->dims[1], H * D);
    AttnStep steps[INK2_MAX_RUNS];
    const Ink2PrepShared psh = {H, KV, D, R, taps, d->q_clip, d->rel_clip, d->k_conv, d->v_conv,
                                g->q_clip, g->rel_clip, g->k_clip, g->rms_eps, conv_res,
                                full ? dyn_scale : conv_scale, full ? g->log_alpha : 0.0f, (float)g->log_floor,
                                full, f->v8, full ? KV_PAGE_TOKENS : 0u};
    for (uint32_t r0 = 0; r0 < runs; r0 += INK2_RUNS_MAX) /* each sequence's conv tails, keys, prep */
    {
      const uint32_t nr_b = runs - r0 < INK2_RUNS_MAX ? runs - r0 : INK2_RUNS_MAX;
      Ink2PrepRun pruns[INK2_RUNS_MAX];
      Ink2Tail *cks[INK2_RUNS_MAX], *cvs[INK2_RUNS_MAX];
      for (uint32_t i = 0; i < nr_b; i++)
      {
        const uint32_t r = r0 + i;
        Ink2Seq *s = seqs[r];
        const uint32_t nr = lens[r], a = at[r], pos = (uint32_t)s->pos;
        /* the keys: a full layer's paged pool (every row to pos + nr), a sliding layer's O(1) window tail */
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
          GPU(ink2_tail_room(tk, nr) && ink2_tail_room(tv, nr));
          /* the window's keys from a position a multiple of ATTN_TILE: a query's tiles the same in every step */
          const uint32_t want = tk->held < (uint32_t)g->window - 1 ? tk->held : (uint32_t)g->window - 1;
          n_keys = want + (pos - want) % ATTN_TILE + nr;
          store_k = ink2_tail_claim(tk, nr), store_v = ink2_tail_claim(tv, nr);
          if (!store_k || !store_v)
            return osmos_fail(err, "a layer's keys past its cache's room");
          keys = ink2_tail_last(tk, n_keys), vals = ink2_tail_last(tv, n_keys);
        }
        float *kr = f->k + (uint64_t)a * KV * D, *vr = f->v + (uint64_t)a * KV * D;
        const uint64_t dyn_at = (uint64_t)a * KV * taps;
        cks[i] = ck, cvs[i] = cv;
        pruns[i] = (Ink2PrepRun){nr, pos, f->q + (uint64_t)a * H * D, f->rel + (uint64_t)a * H * R,
                                 kr, dyn_k ? dyn_k + dyn_at : NULL, hk, vr, dyn_v ? dyn_v + dyn_at : NULL, hv,
                                 f->kc + (uint64_t)a * KV * D, keep_k, f->vc + (uint64_t)a * KV * D, keep_v,
                                 store_k, store_v, bt};
        /* key 0's position: a full layer's 0, a window's its first's (a tile's start); a decode's units split */
        const uint32_t pos0 = full ? 0 : pos + nr - n_keys;
        steps[r] = (AttnStep){f->q + (uint64_t)a * H * D, nr, pos, NULL,
                              {.k = keys, .v = vals, .key0 = pos0, .n_keys = n_keys, .block_table = bt},
                              f->rel + (uint64_t)a * H * R, d->rel_proj, f->sink + (uint64_t)a * H,
                              f->gate + (uint64_t)a * H * D, f->att + (uint64_t)a * H * D, att16 ? f->x16 : NULL,
                              att16 ? f->overflow : NULL, att16 ? a : 0, false};
      }
      GPU(ink2_attn_prep_runs(&psh, pruns, nr_b, f->st));
      for (uint32_t i = 0; i < nr_b; i++)
        GPU((pruns[i].kkeep || ink2_tail_put(cks[i], pruns[i].kx, pruns[i].n_tok)) &&
            (pruns[i].vkeep || ink2_tail_put(cvs[i], pruns[i].vx, pruns[i].n_tok)));
    }
    ink2_pf(f, PF_IN);
    /* the layer kind's core (its rows: a full layer's Q8 keys, Q5 or Q8 values - Ink2Options' values_q8; a window's
       f16): all runs' split decode together */
    GPU(attn_core_run_many(f->attn[full], steps, runs, f->st));
    ink2_pf(f, full ? PF_FULL : PF_ATTN);
    GPU(ink2_mat2(f, L->out, d->out, f->o, NULL, NULL, NULL, f->att, n, att16));
    /* r: the output's conv, plus h within a block (a block's first layer's h a block state of its own) */
    if (boundary)
    {
      if (nb >= maxb)
        return osmos_fail(err, "more blocks than the geometry's");
      GPU(hipMemcpy2DAsync(f->blocks + (uint64_t)nb * C, (uint64_t)maxb * C * 4, f->h, (uint64_t)C * 4,
                           (uint64_t)C * 4, n, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
      nb++;
    }
    for (uint32_t r0 = 0; r0 < runs; r0 += INK2_RUNS_MAX) /* each sequence's out conv on its tail */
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
        cruns[i] = (Ink2ConvRun){f->o + aC, hist, boundary ? NULL : f->h + aC, f->r + aC, keep, lens[r]};
      }
      GPU(ink2_conv_keep_runs(cruns, nr_b, C, taps, d->out_conv, conv_res, conv_scale, f->st));
      for (uint32_t i = 0; i < nr_b; i++)
        GPU(cruns[i].keep || ink2_tail_put(cts[i], cruns[i].x, cruns[i].n_tok));
    }
    GPU(ink2_attn_res(d->ffn_res_q, 1, f->blocks, nb, maxb, f->r, n, C, g->rms_eps, res_scale, f->tmp, f->res_sc,
                      f->st));
    /* a looped layer's FFN control, its last step (x - tanh(forget) x + tanh(gain) m) in the router's norm's launch
       where the router is mm's (ops_rms_x16_ctrl: any step <= x16_rows, out=NULL skips writing unused f->tmp) */
    const bool ctl16 = looped && n <= f->x16_rows &&
                       ink2_mm_takes(f, ink2_type(L->router), (uint32_t)L->router->dims[1], (uint32_t)L->router->dims[0]);
    if (looped)
      GPU(ink2_control(f, L, d, INK2_CTRL_FFN, f->tmp, f->msg + 3 * nC, n, ctl16 ? NULL : f->tmp));
    if (ctl16)
    {
      const OpsCtrl ctl = {f->tmp, f->msg + 3 * nC, f->cgain, f->cforget, NULL};
      GPU(ops_rms_x16_ctrl(&ctl, C, d->ffn_norm, g->rms_eps, n, f->xn, C, f->x16, f->overflow, f->st));
      f->router16 = true;
    }
    else
      GPU(ink2_rms_for(f, L->router, f->tmp, d->ffn_norm, n, f->xn, &f->router16)); /* (the router's x16: moe's first) */
    ink2_pf(f, PF_MID);
    if (!ink2_moe(f, l, n, err))
      return false;
    ink2_pf(f, PF_MOE);
    /* the layer's output, r + the MoE's conv: the next layer's h - the experts' sums in the conv's launch, or
       (its tail past its room) summed first, the tail's rows */
    for (uint32_t r0 = 0; r0 < runs; r0 += INK2_RUNS_MAX) /* each sequence's FFN conv on its tail; its picks from at[r] * K */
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
        const float *hist = ink2_tail_last(cf, taps - 1);
        float *keep = ink2_tail_claim(cf, nr);
        if (keep)
          mruns[nm++] = (Ink2MoeConvRun){f->m_a + aK, f->m_row + aK, hist, f->r + aC, f->h + aC, keep, nr};
        else
          GPU(ink2_moe_sum(f->moe + aC, f->ed, f->m_a + aK, f->m_row + aK, K, nr, C, f->st) &&
              ink2_conv_put(cf, f->moe + aC, nr, C, taps, d->ffn_out_conv, 0, NULL, conv_res, conv_scale, f->r + aC,
                            f->h + aC, f->st));
      }
      if (nm)
        GPU(ink2_moe_conv_runs(f->ed, K, mruns, nm, C, taps, d->ffn_out_conv, conv_res, conv_scale, f->st));
    }
    if (f->tap)
      f->tap(f->tap_arg, slot, "l_out", f->h, n, C);
  }
  ink2_pf(f, PF_MID);
  /* the head: each run's rows from its prompt's end - 1 on, the kept rows in slot order (run by run) - one head for
     them all */
  const uint32_t VR = (uint32_t)W->output->dims[1], V = f->vocab, slot0 = f->n_slots;
  uint32_t first[INK2_MAX_RUNS], kept = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint32_t pos = (uint32_t)seqs[r]->pos, end = seqs[r]->prompt_end;
    first[r] = end && end - 1 > pos ? (end - 1 - pos < lens[r] ? end - 1 - pos : lens[r]) : 0;
    for (uint32_t t = 0; t < lens[r]; t++)
      f->slot[at[r] + t] = t >= first[r] ? (int32_t)(slot0 + kept + t - first[r]) : -1;
    kept += lens[r] - first[r];
  }
  if (slot0 + kept > f->logit_rows)
    return osmos_fail(err, "a step's kept rows past the logits' (Ink2Options' logit_rows)");
  f->n_slots += kept;
  if (kept || f->mtp || f->df)
  {
    GPU(ink2_attn_res(f->out_res_q, 1, f->blocks, nb, maxb, f->h, n, C, g->rms_eps, res_scale, f->tmp, f->res_sc,
                      f->st));
    GPU(ops_rms(f->tmp, C, C, f->out_norm, g->rms_eps, n, f->xn, C, f->st));
    if (f->mtp) /* the final normed hidden: the last tap */
      GPU(ink2_mtp_tap(f, f->mtp->n_taps - 1, f->xn, n, 0));
    else if (f->df)
      GPU(ink2_df_tap(f, f->df->geo.n_taps - 1, f->xn, n, 0));
  }
  const float *xk = f->xn + (uint64_t)first[0] * C; /* the kept rows together: one run's or all kept in place, else gathered */
  if (runs > 1 && kept && kept < n)
  {
    for (uint32_t r = 0, to = 0; r < runs; to += lens[r] - first[r], r++)
      if (lens[r] > first[r])
        GPU(hipMemcpyAsync(f->tmp + (uint64_t)to * C, f->xn + (uint64_t)(at[r] + first[r]) * C,
                           (uint64_t)(lens[r] - first[r]) * C * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
    xk = f->tmp;
  }
  for (uint32_t a = 0; a < kept; a += f->head_rows)
  {
    const uint32_t k = kept - a < f->head_rows ? kept - a : f->head_rows;
    float *dst = f->logits + (uint64_t)(slot0 + a) * V;
    if (VR == V)
      GPU(ink2_mat(f, W->output, f->output, xk + (uint64_t)a * C, k, dst));
    else
    {
      GPU(ink2_mat(f, W->output, f->output, xk + (uint64_t)a * C, k, f->head));
      GPU(hipMemcpy2DAsync(dst, (uint64_t)V * 4, f->head, (uint64_t)VR * 4, (uint64_t)V * 4, k,
                           hipMemcpyDeviceToDevice, f->st) == hipSuccess);
    }
  }
  if (kept)
    GPU(ops_softcap(f->logits + (uint64_t)slot0 * V, (uint64_t)kept * V, g->logit_softcap, f->st));
#undef GPU
  ink2_pf(f, PF_HEAD);
  const int kind = n > MV_MAX_TOKENS;
  for (int b = 0; f->pf.on && b < PF_N; b++)
    f->pf.total[kind][b] += f->pf.step[b], f->pf.step[b] = 0;
  if (f->pf.on)
    f->pf.tokens[kind] += n, f->pf.steps[kind]++;
  return true;
}

uint64_t ink2_forward_passes(const Ink2Forward *f) { return f ? f->passes : 0; }

void ink2_forward_tap(Ink2Forward *f, ink2_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

bool ink2_step(Ink2Forward *f, Ink2Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
               char err[OSMOS_ERR])
{
  if (!f || !seqs || !lens || !tokens || !runs || runs > INK2_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or a step's runs not 1 .. INK2_MAX_RUNS");
  f->kv_full = false; /* (this step's refusal alone: a check failing first leaves no earlier one's) */
  if (!overflow_settle(&f->ovf, err)) /* (a reset the last step owes: refused with its cause while it fails) */
    return false;
  uint64_t total = 0, kept = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    if (!seqs[i] || seqs[i]->f != f || seqs[i]->failed || !lens[i])
      return osmos_fail(err, "a run of no tokens, or a sequence of another forward or failed");
    for (uint32_t j = 0; j < i; j++)
      if (seqs[j] == seqs[i])
        return osmos_fail(err, "a sequence twice in a step");
    if ((uint64_t)seqs[i]->pos + lens[i] > f->max_ctx)
      return osmos_fail(err, "a sequence past max_ctx");
    total += lens[i];
    /* the rows its logits are kept of: from its prompt's end - 1 on (run()'s) - counted before any work, so a step
       past the logits' rows is refused with its sequences as they were, not failed after the layers ran */
    const uint32_t pos = (uint32_t)seqs[i]->pos, end = seqs[i]->prompt_end; /* (a position: never negative) */
    const uint32_t first = end && end - 1 > pos ? (end - 1 - pos < lens[i] ? end - 1 - pos : lens[i]) : 0;
    kept += lens[i] - first;
  }
  if (total > f->max_tokens)
    return osmos_fail(err, "a step's tokens past max_tokens");
  if (kept > f->logit_rows)
    return osmos_fail(err, "a step's kept rows past the logits' (Ink2Options' logit_rows)");
  for (uint64_t i = 0; i < total; i++)
    if (tokens[i] < 0 || tokens[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
  {
    KvSeqPages *qpages[INK2_MAX_RUNS];
    uint64_t need_tok[INK2_MAX_RUNS];
    for (uint32_t i = 0; i < runs; i++)
      qpages[i] = &seqs[i]->kv, need_tok[i] = (uint64_t)seqs[i]->pos + lens[i];
    if (!kv_pool_reserve_gpu(f->kv_pool, qpages, need_tok, runs, f->st, &f->kv_full, err))
      return false; /* non-breaking refusal: sequences remain untouched and healthy */
  }
  f->n = 0;
  for (uint32_t r = 0; r < f->max_tokens; r++) /* (no row kept until the step keeps it) */
    f->slot[r] = -1;
  f->n_slots = 0;
  f->steps++;
  bool ok = true;
  ok = run(f, seqs, lens, runs, tokens, (uint32_t)total, err);
  ok = ok && ((overflow_read(&f->ovf, f->st) && gpu_stream_wait(f->wait_ev, f->st, total <= MV_MAX_TOKENS)) ||
              osmos_fail(err, "a GPU call failed"));
  if (!ok)
    (void)gpu_stream_drain((void *)f->st);
  membrane_end(f->mem);
  const int32_t overflow = ok ? *f->pin_overflow : 0;
  if (ok && overflow)
    ok = osmos_fail(err, "an activation past f16's range: the step's results are not to be trusted");
  if (!ok) /* what the failed step may have set: not the next step's to answer for */
    { char rerr_[OSMOS_ERR] = ""; overflow_reset(&f->ovf, rerr_); } /* (failing: owed, the next step says so) */
  if (!ok)
  {
    for (uint32_t i = 0; i < runs; i++)
    {
      kv_pool_trim(f->kv_pool, &seqs[i]->kv, (uint32_t)seqs[i]->pos);
      ink2_seq_fail(seqs[i]);
    }
    return false;
  }
  for (uint32_t r = 0; r < runs; r++)
  {
    Ink2Seq *s = seqs[r];
    s->pos += (int32_t)lens[r];
    s->reach = s->reach + lens[r] < INK2_MAX_BACK ? s->reach + lens[r] : INK2_MAX_BACK;
  }
  f->n = (uint32_t)total;
  return true;
}

const float *ink2_logits(const Ink2Forward *f) { return f ? f->logits : NULL; }

void ink2_kept_view(const Ink2Forward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot, f->n, f->logits, f->vocab, f->gid, f->amax, f->st, NULL, NULL, NULL};
}

const float *ink2_row_logits(const Ink2Forward *f, uint32_t row)
{
  KeptView k;
  ink2_kept_view(f, &k);
  return kept_row(&k, row);
}

bool ink2_kept(const Ink2Forward *f, uint32_t row) { return ink2_row_logits(f, row) != NULL; }

bool ink2_greedy(Ink2Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  KeptView k;
  ink2_kept_view(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return why ? osmos_fail(err, "%s", why) : true;
}
