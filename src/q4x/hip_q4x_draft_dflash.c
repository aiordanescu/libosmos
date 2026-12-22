#include <string.h>

#include "osmos/dflash/dflash_core.h"
#include "osmos/err.h"
#include "q4x_impl.h"

/* DFlash2's drafter on Qwen (osmos/q4x/forward.h, q4x_dflash_seed[_all] / q4x_dflash_draft[_all]): delegates
   batch seed/draft orchestration and async-seed F16 overflow isolation to shared src/dflash/hip_dflash_host.c,
   wired through Qwen's matrices (q4x_mat, q4x_mat2, q4x_mat_n), embedding, shortlist head, and probe. */

typedef struct Q4xDfCtx
{
  Q4xForward *f;
  bool ovf_hit;
} Q4xDfCtx;

static const void *h_dev(void *c, const GgufTensor *t) { return q4x_dev(((Q4xDfCtx *)c)->f, t); }

static bool h_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                  float *y, uint32_t ys)
{
  return q4x_mat(((Q4xDfCtx *)c)->f, t, rows, cols, x, xs, n, y, ys, false);
}

static bool h_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                   uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  return q4x_mat2(((Q4xDfCtx *)c)->f, t0, rows0, y0, ys0, t1, rows1, y1, ys1, cols, x, xs, n, false);
}

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  return q4x_embed_rows(((Q4xDfCtx *)c)->f, tok, n, h);
}

static bool h_mat_n(void *c, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                    uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  return q4x_mat_n(((Q4xDfCtx *)c)->f, t, rows, y, ys, k, cols, x, xs, n, ready);
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  Q4xForward *f = ((Q4xDfCtx *)c)->f;
  const uint32_t V = f->df_vocab;
  return q4x_mat(f, f->w->output, V, (uint32_t)f->df->geo.n_embd, x, xs, n, logits, V, ready);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static void h_seen(void *c, const float *hn, uint64_t n) { q4x_seen(((Q4xDfCtx *)c)->f, "df_out", -1, (float *)hn, n); }

static bool h_after(void *c, char *err)
{
  Q4xDfCtx *ctx = c;
  if (*ctx->f->df_pin_overflow)
  {
    ctx->ovf_hit = true;
    return false;
  }
  (void)err;
  return true;
}

static bool q4x_make_host(void *host_ctx, bool use_mm, DfHost *out)
{
  Q4xDfCtx *ctx = host_ctx;
  Q4xForward *f = ctx->f;
  (void)use_mm;
  ctx->ovf_hit = false;
  *out = (DfHost){ctx,
                  f->s0,
                  h_dev,
                  h_mat,
                  h_mat2,
                  h_embed,
                  h_head,
                  f->probe ? h_seen : NULL,
                  NULL,
                  h_after,
                  NULL,
                  f->df_all_mm ? f->b.x16 : NULL,
                  f->df_overflow,
                  f->df_all_mm ? h_mat_n : NULL,
                  f->df_all_mm ? h_head_ready : NULL,
                  0u,
                  f->df_vocab,
                  false,
                  NULL};
  return true;
}

static bool q4x_ovf_hit(void *host_ctx) { return ((const Q4xDfCtx *)host_ctx)->ovf_hit; }

static bool q4x_settle_ovf(void *host_ctx, char err[OSMOS_ERR])
{
  return overflow_settle(&((Q4xDfCtx *)host_ctx)->f->df_ovf, err);
}

static bool q4x_reset_ovf(void *host_ctx, char err[OSMOS_ERR])
{
  Q4xForward *f = ((Q4xDfCtx *)host_ctx)->f;
  if (f->mtp)
    df_ovf_record_overflow(&f->mtp_ovf_tr);
  return overflow_reset(&f->df_ovf, err);
}

static void q4x_cleanup_err(void *host_ctx)
{
  Q4xForward *f = ((Q4xDfCtx *)host_ctx)->f;
  (void)q4x_drain_streams(f);
  char rerr[OSMOS_ERR] = "";
  overflow_reset(&f->df_ovf, rerr);
}

static uint64_t q4x_next_gen(void *host_ctx) { return ++((Q4xDfCtx *)host_ctx)->f->df_gen_next; }

static DfBatchCtx make_batch(Q4xForward *f, Q4xDfCtx *ctx)
{
  const uint64_t ga_floats = (uint64_t)f->max_tokens * (uint64_t)f->w->geo.n_used * (uint64_t)f->w->geo.ff_exp;
  return (DfBatchCtx){.df = f->df,
                      .d = &f->d,
                      .df_ring = f->df_ring,
                      .max_ctx = f->max_ctx,
                      .max_draft_cap = UINT32_MAX,
                      .seed_mm_min = 0,
                      .seed_mm_retry = false,
                      .draft_mm_retry = false,
                      .require_seeded = true,
                      .f_steps = f->steps,
                      .taps_base = f->b.taps,
                      .stage_buf = f->b.ga,
                      .stage_floats = ga_floats,
                      .stream = f->s0,
                      .st_busy = &f->st_busy,
                      .df_pin_overflow = f->df_pin_overflow,
                      .ovf = &f->df_ovf_tr,
                      .host_ctx = ctx,
                      .make_host = q4x_make_host,
                      .ovf_hit = q4x_ovf_hit,
                      .settle_ovf = q4x_settle_ovf,
                      .reset_ovf = q4x_reset_ovf,
                      .cleanup_err = q4x_cleanup_err,
                      .next_gen = q4x_next_gen};
}

static bool fill_views(Q4xForward *f, Q4xSeq *const *s, uint32_t lanes, DfSeqView *views, char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no sequence, or a sequence of another forward");
    views[i] = (DfSeqView){.id = s[i],
                           .broken = s[i]->broken,
                           .step_id = s[i]->step_id,
                           .step_n = s[i]->step_n,
                           .step_t0 = s[i]->step_t0,
                           .step_pos0 = s[i]->step_pos0,
                           .pos = s[i]->pos,
                           .cursor = &s[i]->df,
                           .rings = {s[i]->dk, s[i]->dv, f->df_ring}};
  }
  return true;
}

bool q4x_dflash_seed_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                         char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > Q4X_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past Q4X_MAX_RUNS");
  DfSeqView views[Q4X_MAX_RUNS];
  if (!fill_views(f, s, lanes, views, err))
    return false;
  Q4xDfCtx ctx = {f, false};
  const DfBatchCtx b = make_batch(f, &ctx);
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  const bool ok = df_seed_all_exec(&b, views, from, to, lanes, err);
  f->b.overflow = saved_ovf;
  return ok;
}

bool q4x_dflash_seed(Q4xForward *f, Q4xSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return q4x_dflash_seed_all(f, &s, &from, &to, 1, err);
}

bool q4x_dflash_draft_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                          float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                          char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > Q4X_DF_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, no sequences/tokens/counts, past Q4X_DF_DRAFT_LANES, or no room");
  DfSeqView views[Q4X_DF_DRAFT_LANES];
  if (!fill_views(f, s, lanes, views, err))
    return false;
  Q4xDfCtx ctx = {f, false};
  const DfBatchCtx b = make_batch(f, &ctx);
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  const bool ok = df_draft_all_exec(&b, views, y, lanes, max, conf_min, cum_min, drafts, conf, stride, counts, err);
  f->b.overflow = saved_ovf;
  return ok;
}

int q4x_dflash_draft(Q4xForward *f, Q4xSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                     float *conf, char err[OSMOS_ERR])
{
  int cnt = 0;
  return q4x_dflash_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &cnt, err) ? cnt : -1;
}
