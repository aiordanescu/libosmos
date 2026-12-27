/* DFly2 / DFly2.1, Hy4-flash & Hy4.1-flash's drafter execution (osmos/hy4/forward.h: hy4_seq_draft,
   hy4_seq_draft_all, hy4_seq_draft_most): coherent mapped controls, fail-closed input guards, and multi-lane
   speculative block execution */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <string.h>

#include "hy4_draft_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/draft.h"
#include "osmos/run/gpu.h"

static bool mat(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                float *y)
{
  return mv_strided(type, w, rows, cols, x, cols, n, y, rows, f->st);
}

/* DFly2 block matmul on n rows: mm_tokens for quantized types (Q8_0: reads weights once across all lanes' blocks on
   WMMA, bit-exact across lane counts), else mv_strided (BF16 reference oracle stays untouched) */
static bool dmat(Hy4Forward *f, uint32_t type, const void *w0, uint32_t r0, float *y0, const void *w1, uint32_t r1,
                 float *y1, uint32_t cols, const float *x, uint32_t n, bool *held)
{
  struct Hy4Dfly *d = f->dfly;
  const bool mm = mm_known(type) && mm_fits(type, r0, cols) && (!w1 || mm_fits(type, r1, cols));
  if (!mm)
    return mv_strided(type, w0, r0, cols, x, cols, n, y0, r0, f->st) &&
           (!w1 || mv_strided(type, w1, r1, cols, x, cols, n, y1, r1, f->st));
  *held = mm_tokens(type, w0, r0, y0, r0, w1, r1, y1, r1, cols, x, cols, n, d->x16, d->overflow, *held, f->st);
  return *held;
}

/* a lane's drafts' most (0: none - no snapshot at its anchor, past its context) */
static uint32_t lane_most(const Hy4Forward *f, const Hy4Seq *s, int32_t y, uint32_t most)
{
  const Hy4Forward *df = hy4_dfly_stage(f);
  const struct Hy4Dfly *d = df ? df->dfly : NULL;
  if (!d || !s || s->f != f || s->broken)
    return 0;
  const int32_t anchor = s->pos, i = anchor - 1 - s->dpos0;
  if (anchor < 1 || y < 0 || y >= f->w->geo.n_vocab || !s->dkeep || i < 0 || i >= (int32_t)s->dkeep || !s->dhid_ok[i])
    return 0;
  if (most > d->max_drafts)
    most = d->max_drafts;
  if ((uint64_t)anchor + most + 1 > f->max_ctx)
    most = anchor + 1 < (int32_t)f->max_ctx ? f->max_ctx - (uint32_t)anchor - 1 : 0;
  return most;
}

uint32_t hy4_seq_draft_most(const Hy4Forward *f, const Hy4Seq *s, int32_t y, uint32_t most)
{
  return f ? lane_most(f, s, y, most) : 0;
}

bool hy4_seq_draft_all(Hy4Forward *f, Hy4Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t most,
                       float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  Hy4Forward *df = hy4_dfly_stage(f);
  struct Hy4Dfly *d = df ? df->dfly : NULL;
  if (!d || !s || !y || !counts || !lanes || lanes > HY4_DRAFT_LANES || !drafts || !conf || stride < most)
    return osmos_fail(err, "DFly2: no drafter, no sequences or room, or not 1 .. HY4_DRAFT_LANES of them");
  const Hy4Geometry *g = &f->w->geo;
  for (uint32_t i = 0; i < lanes; i++)
  {
    counts[i] = 0;
    if (!s[i] || s[i]->f != f || s[i]->broken || y[i] < 0 || y[i] >= g->n_vocab)
      return osmos_fail(err, "DFly2: invalid or broken sequence, or token outside vocabulary");
    if (lane_most(f, s[i], y[i], most) != most)
      return osmos_fail(err, "DFly2: a lane whose drafts' most is not the pass's");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "DFly2: a sequence twice");
  }
  if (!most)
    return true;
  const uint32_t R = d->sample_from_anchor ? most : most + 1;
  const uint32_t D = (uint32_t)g->n_embd, ql = (uint32_t)g->q_lora, lat = (uint32_t)g->kv_lora;
  const bool mgpu = f->n_stages > 1u;
  { /* reserve temporary draft tail pages best-effort on root kv_pool and trim back to s[k]->pos after sync;
       on multi-GPU, update host page tables only here (stage-last copies below on df->st) so f->st has no race */
    KvSeqPages *sp[HY4_DRAFT_LANES];
    uint64_t need[HY4_DRAFT_LANES];
    for (uint32_t k = 0; k < lanes; k++)
      sp[k] = &s[k]->kv, need[k] = (uint64_t)s[k]->pos + R;
    bool draft_full = false;
    char derr[OSMOS_ERR] = "";
    const bool rsv_ok = mgpu ? kv_pool_reserve_host(f->kv_pool, sp, need, lanes, NULL, &draft_full, derr)
                             : kv_pool_reserve_gpu(f->kv_pool, sp, need, lanes, f->st, &draft_full, derr);
    if (!rsv_ok)
    {
      if (draft_full)
        return true; /* pool full for temporary draft scratch: 0 drafts this pass, non-fatal */
      return osmos_fail(err, "%s", derr);
    }
  }
  const uint32_t last_idx = mgpu ? f->n_stages - 1u : 0u;
  Hy4Seq *sd[HY4_DRAFT_LANES];
  for (uint32_t k = 0; k < lanes; k++)
    sd[k] = mgpu ? s[k]->stage_seq[last_idx] : s[k];
  if (mgpu && hipSetDevice(df->device_id) != hipSuccess)
  {
    for (uint32_t k = 0; k < lanes; k++)
      kv_pool_trim(f->kv_pool, &s[k]->kv, (uint64_t)s[k]->pos);
    return osmos_fail(err, "DFly2: hipSetDevice(%d) failed", df->device_id);
  }
  if (!overflow_settle(&d->ovf, err))
  {
    if (mgpu)
      (void)hipSetDevice(f->device_id);
    else if (f->st)
      (void)gpu_stream_drain(f->st);
    for (uint32_t k = 0; k < lanes; k++)
      kv_pool_trim(f->kv_pool, &s[k]->kv, (uint64_t)s[k]->pos);
    return false;
  }
  bool sync_ok = true;
  if (mgpu)
    for (uint32_t k = 0; sync_ok && k < lanes; k++)
      if (sd[k]->kv.d_pages && s[k]->kv.n_pages > 0 && s[k]->kv.n_pages != sd[k]->kv_synced)
      {
        const uint32_t from = s[k]->kv.n_pages > sd[k]->kv_synced ? sd[k]->kv_synced : 0u;
        const uint32_t cnt = s[k]->kv.n_pages - from;
        if (hipMemcpyAsync(sd[k]->kv.d_pages + from, s[k]->kv.h_pages + from, (size_t)cnt * sizeof(int32_t),
                           hipMemcpyHostToDevice, (hipStream_t)df->st) != hipSuccess)
          sync_ok = false;
        else
          sd[k]->kv_synced = s[k]->kv.n_pages;
      }
  const uint32_t nope = (uint32_t)g->nope_dim, rd = (uint32_t)g->rope_dim, vd = (uint32_t)g->v_dim, qk = nope + rd;
  const uint32_t row = lat + rd, H = (uint32_t)g->n_heads[HY4_DFLY_TARGETS[0]], V = (uint32_t)g->n_vocab;
  const uint32_t top = (uint32_t)(g->ix_topk / g->ix_pool), pool = (uint32_t)g->ix_pool, n = lanes * R;
  const float eps = g->rms_eps;
  const GgufTensor *emb = df->w->embed;
  const uint64_t erow = emb->bytes / emb->dims[1];
  const float *dhids[HY4_DRAFT_LANES];
  for (uint32_t k = 0; k < lanes; k++)
  {
    d->pin_y[k] = y[k];
    dhids[k] = sd[k]->dhid + (uint64_t)(s[k]->pos - 1 - s[k]->dpos0) * D;
    for (uint32_t j = 0; j < R; j++)
      d->pin_ids[k * R + j] = j ? HY4_DFLY_MASK_TOKEN : y[k], d->pin_pos[k * R + j] = s[k]->pos + (int32_t)j;
  }
  double pt = df->pf.on > 1 ? osmos_now_s() : 0;
  f->pf.drafts += f->pf.on > 1;
  const uint32_t head_type = d->head4 ? QTYPE_Q4_0 : df->head8 ? QTYPE_Q8_0 : hy4_type(df, df->w->output);
  const void *head_w = d->head4 ? d->head4 : df->head8 ? df->head8 : hy4_dev(df, df->w->output);
  const bool head_w4 = !d->head4 && !df->head8 && hy4_is_w4(df, df->w->output);
  const bool mm_fast = mm_known(d->wtype) && n <= MM_BATCH_TOKENS && D <= OPS_RMS_ADD_MAX_DIM && !(D % MM_TILE) &&
                       !(ql % MM_TILE) && !((H * vd) % MM_TILE) && !(d->ff % MM_TILE) &&
                       mm_fits(d->wtype, ql, D) && mm_fits(d->wtype, row, D) && mm_fits(d->wtype, H * vd, D) &&
                       mm_fits(d->wtype, H * qk, ql) && mm_fits(d->wtype, D, H * vd) && mm_fits(d->wtype, d->ff, D) &&
                       mm_fits(d->wtype, D, d->ff);
  const bool head_mm = d->lc && d->q8 && mm_fast && !head_w4 && mm_known(head_type) && mm_fits(head_type, V, D);
  bool ok = sync_ok && q4x_rows(emb->type, hy4_dev(df, emb), erow, D, d->ids, n, d->h, df->st) &&
            /* fusion: slot0 adds gate * eh_proj(...) to anchor; fuse012 adds gate{0,1,2} * eh_proj(...) to slots 0..2 */
            hy4_dfly_cat_rms(d->h, R * D, NULL, NULL, 0, dhids, d->enorm, d->hnorm, eps, D, lanes, d->cat, df->st) &&
            mat(df, d->ehtype, d->eh, D, 2 * D, d->cat, lanes, d->y) &&
            (d->fuse012 ? hy4_dfly_fuse012_add(d->h, R, d->y, d->gate0, d->gate1, d->gate2, D, lanes, df->st)
                        : ops_add_strided(d->h, R * D, d->y, D, D, lanes, df->st)) &&
            hy4_draft_part(df, 24, &pt);
  if (ok && mm_fast)
    ok = ops_rms_x16(d->h, D, D, d->layer[0].in_norm, eps, n, NULL, D, d->x16, d->overflow, df->st);
  for (int li = 0; ok && li < HY4_DFLY_LAYERS; li++)
  {
    const Hy4DflyLayer *L = &d->layer[li];
    const int tl = HY4_DFLY_TARGETS[li];
    Hy4KvRun kv_runs[HY4_DRAFT_LANES];
    Hy4DflySelRun sel_runs[HY4_DRAFT_LANES];
    AttnStep ast[HY4_DRAFT_LANES];
    for (uint32_t k = 0; k < lanes; k++)
    {
      const uint64_t r0 = (uint64_t)k * R;
      const int32_t anchor = s[k]->pos, i = anchor - 1 - s[k]->dpos0;
      kv_runs[k] = (Hy4KvRun){d->kva + r0 * row, d->pos + r0, df->cache_pool[tl], R, sd[k]->kv.d_pages, KV_PAGE_TOKENS};
      sel_runs[k] = (Hy4DflySelRun){sd[k]->dsel + ((uint64_t)li * HY4_DFLY_KEEP + (uint32_t)i) * top,
                                    sd[k]->dn + (uint64_t)li * HY4_DFLY_KEEP + (uint32_t)i, anchor,
                                    d->sel + r0 * d->cap, d->n_sel + r0};
      ast[k] = (AttnStep){.q = d->qa + r0 * H * row,
                          .n_tok = R,
                          .pos = d->pos + r0,
                          .sink = L->sinks,
                          .out = d->olat + r0 * H * lat,
                          .keys = {.k = df->cache_pool[tl],
                                   .v = df->cache_pool[tl],
                                   .n_keys = (uint32_t)anchor + R,
                                   .sel = d->sel + r0 * d->cap,
                                   .npick = d->n_sel + r0,
                                   .stride = d->cap,
                                   .block_table = sd[k]->kv.d_pages}};
    }
    if (mm_fast)
    {
      const MmPart in_parts[3] = {
          {L->q_a, ql, d->x16, d->qr, ql},
          {L->kv_a, row, d->x16, d->kva, row},
          {L->gate, H * vd, d->x16, d->gt, H * vd},
      };
      ok = mm_batch(d->wtype, D, in_parts, 3, n, df->st) &&
           ops_rms_x16(d->qr, ql, ql, L->q_a_norm, eps, n, NULL, ql, d->x16, d->overflow, df->st) &&
           mm_run(d->wtype, L->q_b, H * qk, ql, d->x16, n, d->q, H * qk, df->st) &&
           hy4_mla_q(d->q, L->k_b, H, nope, lat, rd, df->freqs_sparse, d->pos, n, d->qa, df->st) &&
           hy4_mla_kv_runs(kv_runs, lanes, L->kv_a_norm, lat, rd, eps, df->freqs_sparse, 0, df->kv8, df->st) &&
           hy4_dfly_sel_runs(sel_runs, lanes, pool, top, R, d->cap, df->st) &&
           attn_core_run_many(df->mla[tl], ast, lanes, df->st) &&
           hy4_mla_out_x16(d->olat, L->v_b, d->gt, H, lat, vd, n, d->x16, d->overflow, df->st) &&
           mm_run(d->wtype, L->o, D, H * vd, d->x16, n, d->out, D, df->st) &&
           ops_rms_add_rms_x16(d->h, d->out, L->post_proj_norm, L->ffn_norm, eps, D, n, NULL, d->x16, d->overflow,
                               df->st) &&
           mm_run2(d->wtype, L->ffn_gate, d->ff, d->ga, d->ff, L->ffn_up, d->ff, d->up, d->ff, D, d->x16, n, df->st) &&
           ops_swiglu_x16(d->ga, d->up, d->ff, INFINITY, NULL, n, NULL, d->x16, d->overflow, df->st) &&
           mm_run(d->wtype, L->ffn_down, D, d->ff, d->x16, n, d->y, D, df->st) &&
           (li + 1 < HY4_DFLY_LAYERS
                ? ops_rms_add_rms_x16(d->h, d->y, NULL, d->layer[li + 1].in_norm, eps, D, n, NULL, d->x16, d->overflow,
                                      df->st)
                : head_mm
                      ? ops_rms_add_rms_x16(d->h, d->y, NULL, d->final_norm, eps, D, n, d->z, d->x16, d->overflow,
                                            df->st)
                      : ops_rms_add_rms(d->h, d->y, NULL, d->final_norm, eps, D, n, d->z, df->st));
    }
    else
    {
      bool held_in = false, held_qb = false, held_o = false, held_ff = false, held_dn = false;
      ok = ops_rms(d->h, D, D, L->in_norm, eps, n, d->xn, D, df->st) &&
           dmat(df, d->wtype, L->q_a, ql, d->qr, L->kv_a, row, d->kva, D, d->xn, n, &held_in) &&
           dmat(df, d->wtype, L->gate, H * vd, d->gt, NULL, 0, NULL, D, d->xn, n, &held_in) &&
           ops_rms(d->qr, ql, ql, L->q_a_norm, eps, n, d->qres, ql, df->st) &&
           dmat(df, d->wtype, L->q_b, H * qk, d->q, NULL, 0, NULL, ql, d->qres, n, &held_qb) &&
           hy4_mla_q(d->q, L->k_b, H, nope, lat, rd, df->freqs_sparse, d->pos, n, d->qa, df->st) &&
           hy4_mla_kv_runs(kv_runs, lanes, L->kv_a_norm, lat, rd, eps, df->freqs_sparse, 0, df->kv8, df->st) &&
           hy4_dfly_sel_runs(sel_runs, lanes, pool, top, R, d->cap, df->st) &&
           attn_core_run_many(df->mla[tl], ast, lanes, df->st) &&
           hy4_mla_out(d->olat, L->v_b, d->gt, H, lat, vd, n, d->ao, df->st) &&
           dmat(df, d->wtype, L->o, D, d->out, NULL, 0, NULL, H * vd, d->ao, n, &held_o) &&
           (D <= OPS_RMS_ADD_MAX_DIM
                ? ops_rms_add_rms(d->h, d->out, L->post_proj_norm, L->ffn_norm, eps, D, n, d->xn, df->st)
                : ops_rms(d->out, D, D, L->post_proj_norm, eps, n, d->y, D, df->st) &&
                      ops_add(d->h, d->y, (uint64_t)n * D, df->st) &&
                      ops_rms(d->h, D, D, L->ffn_norm, eps, n, d->xn, D, df->st)) &&
           dmat(df, d->wtype, L->ffn_gate, d->ff, d->ga, L->ffn_up, d->ff, d->up, D, d->xn, n, &held_ff) &&
           ops_swiglu(d->ga, d->up, d->ff, INFINITY, NULL, n, d->act, df->st) &&
           dmat(df, d->wtype, L->ffn_down, D, d->y, NULL, 0, NULL, d->ff, d->act, n, &held_dn) &&
           ops_add(d->h, d->y, (uint64_t)n * D, df->st);
    }
  }
  ok = ok && hy4_draft_part(df, 25, &pt) && (mm_fast || ops_rms(d->h, D, D, d->final_norm, eps, n, d->z, D, df->st));
  const QTypeInfo *corr_qi = qtype_info(d->wtype);
  const bool corr_fused =
      mv_gate_up_swiglu_ok(d->wtype) && corr_qi && corr_qi->values && (2 * D) % corr_qi->values == 0;
  const uint64_t corr_half =
      corr_fused ? (uint64_t)d->corr_ff * ((2 * D) / corr_qi->values) * corr_qi->bytes : 0;
  if (d->lc)
  { /* DFly2.1: one batched lm_head across all lanes * R rows, then sequential low-rank logit correction + conf head */
    ok = ok &&
         (head_mm ? mm_run(head_type, head_w, V, D, d->x16, n, d->logits, V, df->st)
                  : !head_w4 ? mat(df, head_type, head_w, V, D, d->z, n, d->logits)
                             : hy4_mat(df, df->w->output, V, D, d->z, n, d->logits, false)) &&
         hy4_draft_part(df, 27, &pt);
    const bool fuse_lc = d->conf_w && q4x_df_markov_takes(d->wtype, d->lc_rank, lanes);
    for (uint32_t step = 0; ok && step < most; step++)
    {
      const int32_t *prev = step == 0 ? d->y_ids : d->pick + (uint64_t)(step - 1) * lanes;
      const uint32_t slot = d->sample_from_anchor ? step : step + 1;
      const float *z_row = d->z + (uint64_t)slot * D;
      const MvOut corr_outs[2] = {{d->ga, d->corr_ff, d->corr_ff}, {d->up, d->corr_ff, d->corr_ff}};
      ok = q4x_rows(emb->type, hy4_dev(df, emb), erow, D, prev, lanes, d->e, df->st) &&
           hy4_dfly_cat_rms(z_row, R * D, NULL, d->e, D, NULL, d->hidden_norm, d->embed_norm, eps, D, lanes, d->cat,
                            df->st) &&
           (corr_fused ? mv_gate_up_swiglu(d->wtype, d->corr_gu, (const uint8_t *)d->corr_gu + corr_half, d->corr_ff,
                                           2 * D, d->cat, 2 * D, lanes, d->act, d->corr_ff, df->st)
                       : mv_joint(d->wtype, d->corr_gu, 2 * D, d->cat, 2 * D, lanes, corr_outs, 2, df->st) &&
                             ops_swiglu(d->ga, d->up, d->corr_ff, INFINITY, NULL, lanes, d->act, df->st)) &&
           mat(df, d->wtype, d->corr_down, d->lc_rank, d->corr_ff, d->act, lanes, d->lc_low) &&
           hy4_dfly_lc_scale_conf(d->lc_low, d->lc_rank, d->slot_scale ? d->slot_scale + step : NULL, z_row, R * D, D,
                                  d->conf_w, d->conf_b, d->conf_with_lc, lanes,
                                  d->conf_w ? d->prob + (uint64_t)step * lanes : NULL, df->st) &&
           (fuse_lc
                ? hy4_draft_part(df, 26, &pt) &&
                      q4x_df_markov_pick_finite(d->wtype, d->lc_out, d->lc_low, d->logits + (uint64_t)slot * V, R * V,
                                                V, d->lc_rank, lanes, d->pick + (uint64_t)step * lanes, d->pick_scr,
                                                df->st)
                : mat(df, d->wtype, d->lc_out, V, d->lc_rank, d->lc_low, lanes, d->lc_delta) &&
                      hy4_draft_part(df, 26, &pt) &&
                      (d->conf_w ? hy4_dfly_add_argmax_fast(d->logits + (uint64_t)slot * V, R * V, d->lc_delta, V,
                                                            lanes, d->pick + (uint64_t)step * lanes, d->pick_scr,
                                                            df->st)
                                 : hy4_dfly_add_pick_fast(d->logits + (uint64_t)slot * V, R * V, d->lc_delta, V, lanes,
                                                          d->pick + (uint64_t)step * lanes,
                                                          d->prob + (uint64_t)step * lanes, d->pick_scr, df->st))) &&
           hy4_draft_part(df, 27, &pt);
    }
  }
  else
  { /* DFly2 (Hy4-flash): sequential hidden correction + per-step lm_head */
    for (uint32_t j = 1; ok && j < R; j++)
    {
      const int32_t *prev = j == 1 ? d->y_ids : d->pick + (uint64_t)(j - 2) * lanes;
      const MvOut corr_outs[2] = {{d->ga, d->corr_ff, d->corr_ff}, {d->up, d->corr_ff, d->corr_ff}};
      ok = q4x_rows(emb->type, hy4_dev(df, emb), erow, D, prev, lanes, d->e, df->st) &&
           hy4_dfly_cat_rms(d->z + (uint64_t)j * D, R * D, NULL, d->e, D, NULL, d->hidden_norm, d->embed_norm, eps, D,
                            lanes, d->cat, df->st) &&
           (corr_fused ? mv_gate_up_swiglu(d->wtype, d->corr_gu, (const uint8_t *)d->corr_gu + corr_half, d->corr_ff,
                                           2 * D, d->cat, 2 * D, lanes, d->act, d->corr_ff, df->st)
                       : mv_joint(d->wtype, d->corr_gu, 2 * D, d->cat, 2 * D, lanes, corr_outs, 2, df->st) &&
                             ops_swiglu(d->ga, d->up, d->corr_ff, INFINITY, NULL, lanes, d->act, df->st)) &&
           mat(df, d->wtype, d->corr_down, D, d->corr_ff, d->act, lanes, d->c) &&
           ops_add_strided(d->c, D, d->z + (uint64_t)j * D, R * D, D, lanes, df->st) && hy4_draft_part(df, 26, &pt) &&
           (d->head4    ? mat(df, QTYPE_Q4_0, d->head4, V, D, d->c, lanes, d->logits)
            : df->head8 ? mat(df, QTYPE_Q8_0, df->head8, V, D, d->c, lanes, d->logits)
                        : hy4_mat(df, df->w->output, V, D, d->c, lanes, d->logits, false)) &&
           hy4_dfly_pick_fast(d->logits, V, lanes, d->pick + (uint64_t)(j - 1) * lanes,
                              d->prob + (uint64_t)(j - 1) * lanes, d->pick_scr, df->st) &&
           hy4_draft_part(df, 27, &pt);
    }
  }
  ok = ok && gpu_stream_wait(d->ev, df->st, true);
  if (mgpu && df->pf.on > 1)
    for (int k = 24; k < 28; k++)
      f->pf.part_s[k] += df->pf.part_s[k], df->pf.part_s[k] = 0.0;
  if (!ok)
  {
    const bool drained = gpu_stream_drain(df->st);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&d->ovf, rerr);
    if (mgpu)
      (void)hipSetDevice(f->device_id);
    for (uint32_t k = 0; k < lanes; k++)
      if (drained)
      {
        kv_pool_trim(f->kv_pool, &s[k]->kv, (uint64_t)s[k]->pos);
        if (mgpu && sd[k]->kv_synced > s[k]->kv.n_pages)
          sd[k]->kv_synced = s[k]->kv.n_pages;
      }
      else
        s[k]->broken = true;
    return osmos_fail(err, "DFly2: a GPU call failed (a draft)");
  }
  if (*d->pin_overflow)
  {
    const bool ov_ok = overflow_reset(&d->ovf, err);
    if (mgpu)
      (void)hipSetDevice(f->device_id);
    for (uint32_t k = 0; k < lanes; k++)
    {
      counts[k] = 0;
      kv_pool_trim(f->kv_pool, &s[k]->kv, (uint64_t)s[k]->pos);
      if (mgpu && sd[k]->kv_synced > s[k]->kv.n_pages)
        sd[k]->kv_synced = s[k]->kv.n_pages;
    }
    return ov_ok;
  }
  if (mgpu)
    (void)hipSetDevice(f->device_id);
  for (uint32_t k = 0; k < lanes; k++)
  {
    kv_pool_trim(f->kv_pool, &s[k]->kv, (uint64_t)s[k]->pos);
    if (mgpu && sd[k]->kv_synced > s[k]->kv.n_pages)
      sd[k]->kv_synced = s[k]->kv.n_pages;
  }
  for (uint32_t k = 0; k < lanes; k++)
  {
    float cum = 1.0f;
    int c = 0;
    for (; c < (int)most; c++)
    {
      const int32_t tok = d->pin_pick[(size_t)c * lanes + k];
      const float prob = d->pin_prob[(size_t)c * lanes + k];
      if (tok < 0 || tok >= (int32_t)V || !draft_accept(prob, conf_min, cum_min, &cum))
        break;
      drafts[(uint64_t)k * stride + c] = tok, conf[(uint64_t)k * stride + c] = prob;
    }
    counts[k] = c;
  }
  return true;
}

int hy4_seq_draft(Hy4Forward *f, Hy4Seq *s, int32_t y, uint32_t most, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !s || s->f != f || s->broken || !drafts || !conf || y < 0 || y >= f->w->geo.n_vocab)
    return osmos_fail(err, "DFly2: invalid or broken sequence, buffer, or token"), -1;
  const Hy4Forward *df = hy4_dfly_stage(f);
  if (!df || !df->dfly)
    return 0;
  const uint32_t m = lane_most(f, s, y, most);
  int n = 0;
  if (!m)
    return 0;
  return hy4_seq_draft_all(f, &s, &y, 1, m, conf_min, cum_min, drafts, conf, m, &n, err) ? n : -1;
}
