/* DFlash2 on Inkling-2 (src/q4x/dflash_core.h, osmos/ink2/forward.h): uploads the drafter's tensors, captures
   target taps (intermediate layer visits + post-final-norm hidden), runs seed/draft through DfHost with isolated
   f16 staging/overflow, Ink2's normed embedding, and Ink2's padded->unpadded output head */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"
#include "osmos/err.h"

#define DF_READ_PIECE (64ull << 20)

typedef struct DfCtx
{
  Ink2Forward *f;
  bool ovf_hit;
} DfCtx;

static const void *ddev(const Ink2Forward *f, const GgufTensor *t) { return f->df_dev[t - f->df->model->tensors]; }

static bool df_mat_type(Ink2Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x,
                        uint32_t xs, uint32_t n, float *y, uint32_t ys)
{
  if (!ink2_mm_takes(f, type, rows, cols))
    return mv_strided(type, w, rows, cols, x, xs, n, y, ys, f->st);
  return mm_tokens(type, w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->df_x16, f->df_overflow, false, f->st);
}

/* DFlash2's own tensors are uploaded raw via gpu_upload_table (never repacked to Q5_KR), so use t->type directly */
static bool df_mat(Ink2Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, uint32_t n, float *y, uint32_t ys)
{
  return df_mat_type(f, t->type, w, rows, cols, x, xs, n, y, ys);
}

static bool df_mat2(Ink2Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
                    const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
                    const float *x, uint32_t xs, uint32_t n)
{
  const uint32_t type = t0->type;
  if (!ink2_mm_takes(f, type, rows0, cols) || t1->type != type || !ink2_mm_takes(f, type, rows1, cols))
    return df_mat(f, t0, w0, rows0, cols, x, xs, n, y0, ys0) && df_mat(f, t1, w1, rows1, cols, x, xs, n, y1, ys1);
  return mm_tokens(type, w0, rows0, y0, ys0, w1, rows1, y1, ys1, cols, x, xs, n, f->df_x16, f->df_overflow, false, f->st);
}

static const void *h_dev(void *c, const GgufTensor *t) { return ddev(((DfCtx *)c)->f, t); }

static bool h_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                  float *y, uint32_t ys)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  return df_mat(f, t, ddev(f, t), rows, cols, x, xs, n, y, ys);
}

static bool h_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                   uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  return df_mat2(f, t0, ddev(f, t0), rows0, y0, ys0, t1, ddev(f, t1), rows1, y1, ys1, cols, x, xs, n);
}

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Ink2Forward *f = ((DfCtx *)c)->f;
  const uint32_t C = (uint32_t)f->w->geo.n_embd;
  return ops_embed(f->w->embed->type, f->embed, C, tok, n, 1, h, f->st) &&
         ops_rms(h, C, C, f->embed_norm, f->w->geo.rms_eps, n, h, C, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  const GgufTensor *t = f->w->output;
  const uint32_t type = ink2_type(t); /* target output weight may be repacked Q5_KR */
  const uint32_t C = (uint32_t)f->w->geo.n_embd, VR = (uint32_t)t->dims[1], V = f->vocab;
  for (uint32_t a = 0; a < n; a += f->head_rows)
  {
    const uint32_t k = n - a < f->head_rows ? n - a : f->head_rows;
    float *dst = logits + (uint64_t)a * V;
    if (VR == V)
    {
      if (!df_mat_type(f, type, f->output, VR, C, x + (uint64_t)a * xs, xs, k, dst, V))
        return false;
    }
    else if (!df_mat_type(f, type, f->output, VR, C, x + (uint64_t)a * xs, xs, k, f->head, VR) ||
             hipMemcpy2DAsync(dst, (uint64_t)V * 4, f->head, (uint64_t)VR * 4, (uint64_t)V * 4, k,
                              hipMemcpyDeviceToDevice, f->st) != hipSuccess)
      return false;
  }
  return true;
}

static bool h_before_sync(void *c)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  return overflow_read(&f->df_ovf, f->st);
}

static bool h_after_sync(void *c, char *err)
{
  DfCtx *ctx = c;
  if (*ctx->f->df_pin_overflow)
  {
    ctx->ovf_hit = true;
    return false;
  }
  (void)err;
  return true;
}

static DfHost make_host(DfCtx *ctx)
{
  return (DfHost){ctx, ctx->f->st, h_dev, h_mat, h_mat2, h_embed, h_head, NULL, h_before_sync, h_after_sync, NULL,
                  NULL, NULL, NULL, NULL};
}

static DfRings make_rings(const Ink2Forward *f, Ink2Seq *s) { return (DfRings){s->dk, s->dv, f->df_ring}; }

bool ink2_df_make(Ink2Forward *f, char *err)
{
  const Q4xDflash *df = f->df;
  const Q4xDflashGeometry *dg = &df->geo;
  const Ink2Geometry *g = &f->w->geo;
  const int vr = (int)f->w->output->dims[1];
  if (dg->n_embd != g->n_embd || dg->n_vocab != vr || dg->valid_vocab != g->n_vocab || dg->n_taps < 1 || !dg->final_tap)
    return osmos_fail(err, "dflash2: not of these Inkling weights (width, vocab, or final_tap)");
  if (df->sel_pred->type != QTYPE_Q8_0 || df->sel_succ->type != QTYPE_Q8_0)
    return osmos_fail(err, "dflash2: selector codebooks must be Q8_0");
  if (!df_validate_taps(dg, g->n_slots, true, NULL, 0, err))
    return false;
  f->df_ring = df_ring_size((uint32_t)dg->window, INK2_MAX_BACK, f->max_ctx);
  if (!gpu_upload_table(f->ledger, df->model, DF_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  const uint64_t C = (uint64_t)dg->n_embd, T = (uint64_t)dg->n_taps * C,
                 Q = (uint64_t)dg->n_heads * (uint64_t)dg->head_dim, FF = (uint64_t)dg->ff;
  uint64_t wide = T > FF ? T : FF;
  if (Q > wide)
    wide = Q;
  const uint64_t rows = f->max_tokens < MM_MAX_TOKENS ? f->max_tokens : MM_MAX_TOKENS;
  const uint64_t rows16 = (rows + MM_TILE - 1) / MM_TILE * MM_TILE;
  if (!ink2_dalloc(f, (void **)&f->df_taps, (uint64_t)f->max_tokens * T * sizeof(float)) ||
      !ink2_dalloc(f, &f->df_x16, rows16 * wide * 2) ||
      !ink2_dalloc(f, (void **)&f->df_overflow, 4) ||
      !gpu_bufs_host(&f->bufs, f->ledger, &f->df_pin_overflow, 4) ||
      !df_buffers(&f->df_buf, f->ledger, dg, f->max_tokens, f->max_ctx, f->df_ring))
    return osmos_fail(err, "dflash2: GPU memory refused (buffers)");
  *f->df_pin_overflow = 0;
  f->df_ovf = (OverflowFlag){f->df_overflow, 4, false, f->df_pin_overflow};
  return overflow_reset(&f->df_ovf, err);
}

void ink2_df_free(Ink2Forward *f)
{
  if (!f || !f->df)
    return;
  if (f->df_dev)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, NULL), f->df_dev = NULL;
  df_buffers_free(&f->df_buf);
}

bool ink2_df_tap(Ink2Forward *f, int slot, const float *x, uint32_t n, uint32_t row0)
{
  const uint32_t C = (uint32_t)f->df->geo.n_embd, K = (uint32_t)f->df->geo.n_taps;
  return hipMemcpy2DAsync(f->df_taps + ((uint64_t)row0 * K + (uint32_t)slot) * C, (uint64_t)K * C * 4, x,
                          (uint64_t)C * 4, (uint64_t)C * 4, n, hipMemcpyDeviceToDevice, f->st) == hipSuccess;
}

bool ink2_df_seq_make(Ink2Seq *s)
{
  const Ink2Forward *f = s->f;
  if (!df_rings_alloc(NULL, f->ledger, &f->df->geo, f->df_ring, s->dk, s->dv))
    return false;
  s->df_lo = s->df_pos = 0;
  return true;
}

void ink2_df_seq_free(Ink2Seq *s) { df_rings_free(s->f->ledger, s->dk, s->dv); }

bool ink2_df_seed(Ink2Forward *f, Ink2Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  if (!f || !s || s->f != f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (s->failed)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another");
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  if (from >= to)
    return true;
  if (from < s->tap_pos0 || to > s->pos || (uint32_t)(to - s->tap_pos0) > f->max_tokens)
    return osmos_fail(err, "positions not of the sequence's last step, or past its position");
  if (!s->tap_step || s->tap_step != f->steps)
    return osmos_fail(err, "a seed after another step, or a load: the taps are not this sequence's (step it first)");
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd, n = (uint32_t)(to - from);
  const float *taps = f->df_taps + ((uint64_t)s->tap_row0 + (uint32_t)(from - s->tap_pos0)) * T;
  DfCtx ctx = {f, false};
  const DfHost h = make_host(&ctx);
  const DfRings r = make_rings(f, s);
  const bool ok = df_seed(&h, f->df, &f->df_buf, &r, taps, from, n) && overflow_read(&f->df_ovf, f->st) &&
                  gpu_stream_wait(f->df_buf.wait_ev, f->st, n <= MV_MAX_TOKENS);
  if (!ok)
  {
    (void)gpu_stream_drain((void *)f->st);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
    return osmos_fail(err, "a GPU call failed (the drafter's context)");
  }
  if (*f->df_pin_overflow)
    return overflow_reset(&f->df_ovf, NULL), osmos_fail(err, "the drafter's context past f16's range");
  df_cursor_advance(&s->df_lo, &s->df_pos, from, to);
  return true;
}

int ink2_df_draft(Ink2Forward *f, Ink2Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR])
{
  if (!f || !s || s->f != f || !f->df || (max && (!drafts || !conf)))
    return osmos_fail(err, "no forward with a drafter, a sequence of another forward, or no room"), -1;
  if (s->failed)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another"), -1;
  if (!overflow_settle(&f->df_ovf, err))
    return -1;
  const Q4xDflashGeometry *g = &f->df->geo;
  if (y < 0 || y >= g->valid_vocab)
    return osmos_fail(err, "a token not of the vocabulary"), -1;
  if (s->df_pos != s->pos)
    return osmos_fail(err, "the drafter's context not seeded to the sequence's position"), -1;
  const int32_t pos0 = s->pos;
  const uint32_t n = df_draft_count((uint32_t)g->block, f->max_ctx, pos0, max, UINT32_MAX);
  if (!n)
    return 0;
  const int32_t ctx_from = df_ctx_from(pos0, (uint32_t)g->window, s->df_lo);
  DfCtx ctx = {f, false};
  const DfHost h = make_host(&ctx);
  const DfRings r = make_rings(f, s);
  const int k = df_draft(&h, f->df, &f->df_buf, &r, y, pos0, ctx_from, n, conf_min, cum_min, drafts, conf, err);
  if (ctx.ovf_hit)
    return overflow_reset(&f->df_ovf, err) ? 0 : -1;
  if (k < 0)
  {
    (void)gpu_stream_drain((void *)f->st);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  return k;
}
