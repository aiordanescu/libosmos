/* DFlash2 on LFM3 (osmos/lfm3/forward.h): delegates multi-lane seed/draft to shared DfStdHost / df_seed_all_exec /
   df_draft_all_exec with per-lane LSA/YaRN round_room, batch-invariant mm threshold, and async F16 overflow isolation */
#include <limits.h>
#include <string.h>

#include "lfm3_impl.h"
#include "osmos/dflash/dflash_core.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

typedef struct DfLfm3Ctx
{
  Lfm3Forward *f;
  DfStdHost std;
} DfLfm3Ctx;

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Lfm3Forward *f = ((DfLfm3Ctx *)c)->f;
  return ops_embed(f->w->embd->type, lfm3_dev(f, f->w->embd), (uint32_t)f->w->geo.n_embd, tok, n, 1, h, f->st);
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  const DfLfm3Ctx *hc = c;
  Lfm3Forward *f = hc->f;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const uint32_t htype = f->df_head ? QTYPE_Q4_0 : f->head_type;
  const uint8_t *w = f->df_head ? (const uint8_t *)f->df_head : (const uint8_t *)f->head;
  if (hc->std.mm && v16 && (!rem || !(V % 8)) && (mm_known(htype) || htype == QTYPE_BF16) && mm_fits(htype, v16, D))
  {
    const bool ok = ready && n <= f->x16_rows
                        ? mm_tokens_x16(htype, w, v16, logits, V, NULL, 0, NULL, 0, D, f->x16, n, f->st)
                        : mm_tokens(htype, w, v16, logits, V, NULL, 0, NULL, 0, D, x, xs, n, f->x16,
                                    f->df_overflow, false, f->st);
    if (!ok)
      return false;
    if (!rem)
      return true;
    const uint64_t row_b = htype == QTYPE_Q4_0   ? (uint64_t)(D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES
                           : htype == QTYPE_Q8_0 ? q4x_kv_row_bytes(D)
                                                 : (uint64_t)f->w->embd->bytes / V;
    return mv_strided(htype, w + (uint64_t)v16 * row_b, rem, D, x, xs, n, logits + v16, V, f->st);
  }
  return mv_strided(htype, w, V, D, x, xs, n, logits, V, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static bool df_make_host(void *ctx, bool use_mm, DfHost *out)
{
  DfLfm3Ctx *hc = ctx;
  Lfm3Forward *f = hc->f;
  hc->std = (DfStdHost){.df = f->df,
                        .df_dev = f->df_dev,
                        .stream = f->st,
                        .x16 = f->x16,
                        .x16_rows = f->x16_rows,
                        .df_overflow = f->df_overflow,
                        .df_pin_overflow = f->df_pin_overflow,
                        .mm = use_mm && f->df_all_mm,
                        .all_mm = f->df_all_mm,
                        .fam_ctx = hc,
                        .embed = h_embed,
                        .head = h_head,
                        .head_ready = h_head_ready};
  df_std_host_init(&hc->std);
  *out = hc->std.host;
  return true;
}

static bool df_ovf_hit(void *ctx) { return ((DfLfm3Ctx *)ctx)->std.ovf_hit; }
static bool df_settle_ovf(void *ctx, char err[OSMOS_ERR]) { return overflow_settle(&((DfLfm3Ctx *)ctx)->f->df_ovf, err); }
static bool df_reset_ovf(void *ctx, char err[OSMOS_ERR]) { return overflow_reset(&((DfLfm3Ctx *)ctx)->f->df_ovf, err); }
static uint64_t df_next_gen(void *ctx) { return ++((DfLfm3Ctx *)ctx)->f->df_gen; }

static void df_cleanup_err(void *ctx)
{
  Lfm3Forward *f = ((DfLfm3Ctx *)ctx)->f;
  const bool drained = gpu_stream_drain((void *)f->st);
  if (drained)
  {
    f->st_busy = false;
    f->tok_busy = false;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  else
  {
    f->df_ovf.owed = true;
  }
}

/* a round's drafts at most: verify (y + drafts) must stay within max_tokens, never close an LSA block, and never cross
   a YaRN stage (rollbacks reach neither) */
static uint32_t round_room(const Lfm3Forward *f, const Lfm3Seq *s)
{
  int64_t room = f->max_tokens > 1 ? (int64_t)f->max_tokens - 1 : 0;
  if (f->lsa)
  {
    const int64_t end = ((int64_t)s->pos / LSA_WINDOW + 1) * LSA_WINDOW;
    const int64_t r = end - s->pos - 2;
    room = r < room ? r : room;
  }
  if (!f->yarn_static_ctx && s->stage + 1 < f->stages)
  {
    const int64_t r = (int64_t)f->stage[s->stage + 1].from - s->pos - 1;
    room = r < room ? r : room;
  }
  return room > 0 ? (uint32_t)room : 0;
}

static DfBatchCtx make_batch(Lfm3Forward *f, DfLfm3Ctx *hc)
{
  const uint32_t D = (uint32_t)f->w->geo.n_embd;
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
                      .taps_base = f->taps,
                      .stage_buf = f->h,
                      .stage_floats = (uint64_t)f->max_tokens * D,
                      .stream = f->st,
                      .st_busy = &f->st_busy,
                      .df_pin_overflow = f->df_pin_overflow,
                      .ovf = &f->df_ovf_trk,
                      .host_ctx = hc,
                      .make_host = df_make_host,
                      .ovf_hit = df_ovf_hit,
                      .settle_ovf = df_settle_ovf,
                      .reset_ovf = df_reset_ovf,
                      .cleanup_err = df_cleanup_err,
                      .next_gen = df_next_gen};
}

static bool fill_views(Lfm3Forward *f, Lfm3Seq *const *s, uint32_t lanes, bool with_cap, DfSeqView *v,
                       char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no sequence, or a sequence of another forward");
    v[i] = (DfSeqView){.id = s[i],
                       .broken = s[i]->broken,
                       .step_id = s[i]->step_id,
                       .step_n = s[i]->step_n,
                       .step_t0 = s[i]->step_t0,
                       .step_pos0 = s[i]->step_pos0,
                       .pos = s[i]->pos,
                       .use_lane_cap = with_cap,
                       .lane_cap = with_cap ? round_room(f, s[i]) : UINT32_MAX,
                       .cursor = &s[i]->df,
                       .rings = {s[i]->dk, s[i]->dv, f->df_ring}};
  }
  return true;
}

bool lfm3_dflash_ready(const Lfm3Seq *s)
{
  return s && !s->broken && s->f && s->f->df && s->df.pos == s->pos &&
         !df_ovf_is_poisoned(&s->f->df_ovf_trk, s->df.seed_gen) && s->pos < (int32_t)s->f->max_ctx;
}

bool lfm3_dflash_seed_all(Lfm3Forward *f, Lfm3Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                          char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > LFM3_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past LFM3_MAX_RUNS");
  lfm3_join_closer(f);
  DfSeqView views[LFM3_MAX_RUNS];
  if (!fill_views(f, s, lanes, false, views, err))
    return false;
  DfLfm3Ctx hc = {f, {0}};
  const DfBatchCtx b = make_batch(f, &hc);
  return df_seed_all_exec(&b, views, from, to, lanes, err);
}

bool lfm3_dflash_seed(Lfm3Forward *f, Lfm3Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return lfm3_dflash_seed_all(f, &s, &from, &to, 1, err);
}

bool lfm3_dflash_draft_all(Lfm3Forward *f, Lfm3Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                           float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                           char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > LFM3_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, no sequences/tokens/counts, past LFM3_DRAFT_LANES, or no room");
  lfm3_join_closer(f);
  DfSeqView views[LFM3_DRAFT_LANES];
  if (!fill_views(f, s, lanes, true, views, err))
    return false;
  DfLfm3Ctx hc = {f, {0}};
  const DfBatchCtx b = make_batch(f, &hc);
  const bool ok = df_draft_all_exec(&b, views, y, lanes, max, conf_min, cum_min, drafts, conf, stride, counts, err);
  if (!f->st_busy)
    f->tok_busy = false;
  return ok;
}

int lfm3_dflash_draft(Lfm3Forward *f, Lfm3Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min,
                      int32_t *drafts, float *conf, char err[OSMOS_ERR])
{
  int got = 0;
  return lfm3_dflash_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &got, err) ? got : -1;
}
