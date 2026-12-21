/* DFlash2 on Inkling-2 (osmos/dflash/dflash_core.h, osmos/ink2/forward.h): uploads drafter tensors, captures target
   taps, aliases DfBuf onto f->scratch, shares f->x16, and delegates multi-lane seed/draft to shared DfStdHost /
   df_seed_all_exec / df_draft_all_exec with async F16 overflow isolation */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

#define DF_READ_PIECE (64ull << 20)

typedef struct DfInkHostCtx
{
  Ink2Forward *f;
  DfStdHost std;
} DfInkHostCtx;

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Ink2Forward *f = c;
  const uint32_t C = (uint32_t)f->w->geo.n_embd;
  return ops_embed(f->w->embed->type, f->embed, C, tok, n, 1, h, f->st) &&
         ops_rms(h, C, C, f->embed_norm, f->w->geo.rms_eps, n, h, C, f->st);
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  Ink2Forward *f = c;
  const GgufTensor *t = f->w->output;
  const uint32_t type = ink2_type(t);
  const uint32_t C = (uint32_t)f->w->geo.n_embd, VR = (uint32_t)t->dims[1], V = f->vocab;
  const bool head_mm = ink2_mm_takes(f, type, VR, C);
  const bool need_slice = head_mm && (V % MM_TILE != 0);
  const uint32_t V16 = need_slice ? (V + MM_TILE - 1) / MM_TILE * MM_TILE : V;
  const bool can_x16 = ready && head_mm && n <= f->x16_rows;
  for (uint32_t a = 0; a < n; a += f->head_rows)
  {
    const uint32_t k = n - a < f->head_rows ? n - a : f->head_rows;
    float *dst = logits + (uint64_t)a * V;
    float *out_y = need_slice ? f->head : dst;
    bool ok;
    if (!head_mm)
      ok = mv_strided(type, f->output, V, C, x + (uint64_t)a * xs, xs, k, dst, V, f->st);
    else if (can_x16 && a % MM_TILE == 0)
      ok = mm_tokens_x16(type, f->output, V16, out_y, V16, NULL, 0, NULL, 0, C,
                         (const uint8_t *)f->x16 + (uint64_t)a * C * 2, k, f->st);
    else
      ok = mm_tokens(type, f->output, V16, out_y, V16, NULL, 0, NULL, 0, C, x + (uint64_t)a * xs, xs, k, f->x16,
                     f->df_overflow, false, f->st);
    if (!ok)
      return false;
    if (need_slice)
    {
      const bool copied = k == 1 ? ops_copy(dst, f->head, (uint64_t)V * 4, f->st)
                                 : hipMemcpy2DAsync(dst, (uint64_t)V * 4, f->head, (uint64_t)V16 * 4, (uint64_t)V * 4,
                                                    k, hipMemcpyDeviceToDevice, f->st) == hipSuccess;
      if (!copied)
        return false;
    }
  }
  return true;
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static bool df_mm_takes_cb(void *ctx, uint32_t type, uint32_t rows, uint32_t cols)
{
  return ink2_mm_takes(ctx, type, rows, cols); /* BF16 only where the dense weights are BF16 (f->bf16_mm) */
}

static bool df_make_host(void *ctx, bool use_mm, DfHost *out)
{
  DfInkHostCtx *hc = ctx;
  Ink2Forward *f = hc->f;
  hc->std = (DfStdHost){.df = f->df,
                        .df_dev = f->df_dev,
                        .stream = f->st,
                        .x16 = f->x16,
                        .x16_rows = f->x16_rows,
                        .df_overflow = f->df_overflow,
                        .df_pin_overflow = f->df_pin_overflow,
                        .mm = use_mm,
                        .bf16_mv = !f->bf16_mm,
                        .all_mm = f->df_all_mm,
                        .fam_ctx = f,
                        .embed = h_embed,
                        .head = h_head,
                        .head_ready = h_head_ready};
  df_std_host_init(&hc->std);
  *out = hc->std.host;
  return true;
}

static bool df_ovf_hit(void *ctx) { return ((const DfInkHostCtx *)ctx)->std.ovf_hit; }

static bool df_settle_ovf(void *ctx, char err[OSMOS_ERR])
{
  return overflow_settle(&((DfInkHostCtx *)ctx)->f->df_ovf, err);
}

static bool df_reset_ovf(void *ctx, char err[OSMOS_ERR])
{
  return overflow_reset(&((DfInkHostCtx *)ctx)->f->df_ovf, err);
}

static void df_cleanup_err(void *ctx)
{
  Ink2Forward *f = ((DfInkHostCtx *)ctx)->f;
  if (gpu_stream_drain((void *)f->st))
    f->st_busy = false;
  char rerr[OSMOS_ERR] = "";
  overflow_reset(&f->df_ovf, rerr);
}

static uint64_t df_next_gen(void *ctx) { return ++((DfInkHostCtx *)ctx)->f->df_gen_next; }

static DfBatchCtx make_batch_ctx(Ink2Forward *f, DfInkHostCtx *hc)
{
  hc->f = f;
  const uint64_t tail_b = f->scratch_bytes > f->df_scratch_end ? f->scratch_bytes - f->df_scratch_end : 0;
  return (DfBatchCtx){.df = f->df,
                      .d = &f->df_buf,
                      .df_ring = f->df_ring,
                      .max_ctx = f->max_ctx,
                      .max_draft_cap = UINT32_MAX,
                      .seed_mm_min = 0,
                      .seed_mm_retry = false,
                      .draft_mm_retry = false,
                      .require_seeded = true,
                      .f_steps = f->steps,
                      .taps_base = f->df_taps,
                      .stage_buf = tail_b ? (float *)((uint8_t *)f->scratch + f->df_scratch_end) : NULL,
                      .stage_floats = tail_b / sizeof(float),
                      .stream = f->st,
                      .st_busy = &f->st_busy,
                      .df_pin_overflow = f->df_pin_overflow,
                      .ovf = &f->df_ovf_tr,
                      .host_ctx = hc,
                      .make_host = df_make_host,
                      .ovf_hit = df_ovf_hit,
                      .settle_ovf = df_settle_ovf,
                      .reset_ovf = df_reset_ovf,
                      .cleanup_err = df_cleanup_err,
                      .next_gen = df_next_gen};
}

static DfSeqView make_seq_view(const Ink2Forward *f, Ink2Seq *s)
{
  return (DfSeqView){.id = s,
                     .broken = s->failed,
                     .step_id = s->tap_step,
                     .step_n = s->tap_n,
                     .step_t0 = s->tap_row0,
                     .step_pos0 = s->tap_pos0,
                     .pos = s->pos,
                     .cursor = &s->df,
                     .rings = {s->dk, s->dv, f->df_ring}};
}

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
  if (!gpu_upload_table(f->ledger, df->model, DF_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  f->df_all_mm = df_all_mm_ok(df, NULL, df_mm_takes_cb, f);

  Q4xDflashGeometry gw = *dg;
  gw.block = dg->block * INK2_DRAFT_LANES;
  const uint64_t T = (uint64_t)dg->n_taps * (uint64_t)dg->n_embd;
  if (!ink2_dalloc(f, (void **)&f->df_taps, (uint64_t)f->max_tokens * T * sizeof(float)) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->df_pin_overflow, &f->df_overflow, 4) ||
      !df_buffers_on(&f->df_buf, f->ledger, &gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch, f->scratch_bytes))
    return gpu_fail_alloc(f->ledger, err, "dflash2: GPU memory refused (buffers)");
  *f->df_pin_overflow = 0;
  f->df_ovf = (OverflowFlag){f->df_overflow, 4, false, NULL};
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

bool ink2_df_tap(Ink2Forward *f, int slot, const float *x, uint32_t n)
{
  const uint32_t C = (uint32_t)f->df->geo.n_embd, K = (uint32_t)f->df->geo.n_taps;
  return hipMemcpy2DAsync(f->df_taps + (uint64_t)(uint32_t)slot * C, (uint64_t)K * C * 4, x, (uint64_t)C * 4,
                          (uint64_t)C * 4, n, hipMemcpyDeviceToDevice, f->st) == hipSuccess;
}

bool ink2_df_seq_make(Ink2Seq *s)
{
  Ink2Forward *f = s->f;
  if (!df_rings_alloc(NULL, f->ledger, &f->df->geo, f->df_ring, s->dk, s->dv))
    return false;
  df_cursor_reset(&s->df, 0, ++f->df_gen_next);
  return true;
}

void ink2_df_seq_free(Ink2Seq *s) { df_rings_free(s->f->ledger, s->dk, s->dv); }

bool ink2_df_seed_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                      char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > INK2_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past INK2_MAX_RUNS");
  DfSeqView views[INK2_MAX_RUNS];
  int32_t af[INK2_MAX_RUNS], at_to[INK2_MAX_RUNS];
  uint32_t active = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
    if (s[i]->failed)
      return osmos_fail(err, "a sequence after a failed step: load it, or make another");
    if (from[i] > to[i])
      return osmos_fail(err, "seed range inverted (from > to)");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    if (from[i] == to[i])
      continue;
    if (!s[i]->tap_step || s[i]->tap_step != f->steps)
      return osmos_fail(err, "a seed after another step, or a load: the taps are not this sequence's (step it first)");
    views[active] = make_seq_view(f, s[i]);
    af[active] = from[i], at_to[active] = to[i];
    active++;
  }
  if (!active)
    return true;
  DfInkHostCtx hc = {0};
  const DfBatchCtx b = make_batch_ctx(f, &hc);
  return df_seed_all_exec(&b, views, af, at_to, active, err);
}

bool ink2_df_draft_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                       float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > INK2_DRAFT_LANES)
    return osmos_fail(err, "no forward with a drafter, no sequences or room, or not 1 .. INK2_DRAFT_LANES of them");
  DfSeqView views[INK2_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "a sequence of another forward");
    views[i] = make_seq_view(f, s[i]);
  }
  DfInkHostCtx hc = {0};
  const DfBatchCtx b = make_batch_ctx(f, &hc);
  return df_draft_all_exec(&b, views, y, lanes, max, conf_min, cum_min, drafts, conf, stride, counts, err);
}
