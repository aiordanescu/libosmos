/* DSpark on MiniCPM5 (osmos/mc5/forward.h: mc5_dspark_seed, mc5_dspark_seed_all, mc5_dspark_draft,
   mc5_dspark_draft_all): thin adapter over shared DfStdHost and df_seed_all_exec / df_draft_all_exec
   (osmos/dflash/dflash_core.h). Drafter setup lives in hip_mc5_draft_make.c */
#include <string.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

typedef struct Mc5DfAdapter
{
  Mc5Forward *f;
  DfStdHost std;
} Mc5DfAdapter;

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Mc5Forward *f = ((Mc5DfAdapter *)c)->f;
  return ops_embed(f->w->embed->type, mc5_dev(f, f->w->embed), (uint32_t)f->w->geo.n_embd, tok, n, 1, h, f->st);
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  const Mc5DfAdapter *a = c;
  Mc5Forward *f = a->f;
  const GgufTensor *t = f->w->output;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const bool mm = a->std.mm && (t->type == QTYPE_BF16 || mm_known(t->type)) && mm_fits(t->type, v16, D);
  if (v16 && (!rem || !(V % 8)) && mm)
  {
    const uint8_t *w = mc5_dev(f, t);
    if (!mm_tokens(t->type, w, v16, logits, V, NULL, 0, NULL, 0, D, x, xs, n, f->x16, f->df_overflow, ready, f->st))
      return false;
    return !rem || mv_strided(t->type, w + (uint64_t)v16 * (t->bytes / V), rem, D, x, xs, n, logits + v16, V, f->st);
  }
  return mv_strided(t->type, mc5_dev(f, t), V, D, x, xs, n, logits, V, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static bool a_make_host(void *c, bool use_mm, DfHost *out)
{
  Mc5DfAdapter *a = c;
  Mc5Forward *f = a->f;
  a->std = (DfStdHost){.df = f->df,
                       .df_dev = f->df_dev,
                       .df_type = f->df_type,
                       .stream = f->st,
                       .x16 = f->x16,
                       .x16_rows = f->x16_rows,
                       .df_overflow = f->df_overflow,
                       .df_pin_overflow = f->df_pin_overflow,
                       .mm = use_mm,
                       .all_mm = f->df_all_mm,
                       .fam_ctx = a,
                       .embed = h_embed,
                       .head = h_head,
                       .head_ready = h_head_ready};
  df_std_host_init(&a->std);
  *out = a->std.host;
  return true;
}

static bool a_ovf_hit(void *c) { return ((const Mc5DfAdapter *)c)->std.ovf_hit; }
static bool a_settle_ovf(void *c, char err[OSMOS_ERR]) { return overflow_settle(&((Mc5DfAdapter *)c)->f->df_ovf, err); }
static bool a_reset_ovf(void *c, char err[OSMOS_ERR]) { return overflow_reset(&((Mc5DfAdapter *)c)->f->df_ovf, err); }
static uint64_t a_next_gen(void *c) { return ++((Mc5DfAdapter *)c)->f->df_gen; }

static void a_cleanup_err(void *c)
{
  Mc5Forward *f = ((Mc5DfAdapter *)c)->f;
  if (gpu_stream_drain((void *)f->st))
  {
    f->st_busy = false;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  else
  {
    f->df_ovf.owed = true;
  }
}

static DfBatchCtx batch_ctx(Mc5Forward *f, Mc5DfAdapter *a)
{
  const uint32_t tok_cap = f->max_tokens > 1u ? f->max_tokens - 1u : 0u;
  const uint32_t back_cap = MC5_MAX_BACK - 1u;
  return (DfBatchCtx){.df = f->df,
                      .d = &f->d,
                      .df_ring = f->df_ring,
                      .window_override = f->df_window,
                      .max_ctx = f->max_ctx,
                      .max_draft_cap = tok_cap < back_cap ? tok_cap : back_cap,
                      .seed_mm_min = 0,
                      .seed_mm_retry = false,
                      .draft_mm_retry = false,
                      .require_seeded = true,
                      .f_steps = f->steps,
                      .taps_base = f->taps,
                      .stage_buf = f->d.mlog,
                      .stage_floats = f->d.mlog_floats,
                      .stream = f->st,
                      .st_busy = &f->st_busy,
                      .df_pin_overflow = f->df_pin_overflow,
                      .ovf = &f->df_ovf_trk,
                      .host_ctx = a,
                      .make_host = a_make_host,
                      .ovf_hit = a_ovf_hit,
                      .settle_ovf = a_settle_ovf,
                      .reset_ovf = a_reset_ovf,
                      .cleanup_err = a_cleanup_err,
                      .next_gen = a_next_gen};
}

static DfSeqView seq_view(const Mc5Forward *f, Mc5Seq *s)
{
  return (DfSeqView){.id = s,
                     .broken = s->broken,
                     .step_id = s->step_id,
                     .step_n = s->step_n,
                     .step_t0 = s->step_t0,
                     .step_pos0 = s->step_pos0,
                     .pos = s->pos,
                     .cursor = &s->df,
                     .rings = {s->dk, s->dv, f->df_ring}};
}

bool mc5_dspark_seed_all(Mc5Forward *f, Mc5Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                         char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > MC5_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past MC5_MAX_RUNS");
  DfSeqView views[MC5_MAX_RUNS];
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no sequence, or a sequence of another forward");
    views[i] = seq_view(f, s[i]);
  }
  const double t0 = f->pf.on > 0 ? mc5_now() : 0.0;
  Mc5DfAdapter a = {f, {0}};
  const DfBatchCtx b = batch_ctx(f, &a);
  if (!df_seed_all_exec(&b, views, from, to, lanes, err))
    return false;
  if (f->pf.on > 0)
  {
    if (f->pf.on > 1 && f->st_busy && gpu_stream_drain((void *)f->st))
      f->st_busy = false;
    f->pf.seed_calls++, f->pf.seed_wall_s += mc5_now() - t0;
  }
  return true;
}

bool mc5_dspark_seed(Mc5Forward *f, Mc5Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return mc5_dspark_seed_all(f, &s, &from, &to, 1, err);
}

bool mc5_dspark_draft_all(Mc5Forward *f, Mc5Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                          float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                          char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > MC5_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, sequences, tokens or counts, or past MC5_DRAFT_LANES lanes");
  DfSeqView views[MC5_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
    views[i] = seq_view(f, s[i]);
  }
  const double t0 = f->pf.on > 0 ? mc5_now() : 0.0;
  Mc5DfAdapter a = {f, {0}};
  const DfBatchCtx b = batch_ctx(f, &a);
  if (!df_draft_all_exec(&b, views, y, lanes, max, conf_min, cum_min, drafts, conf, stride, counts, err))
    return false;
  if (f->pf.on > 0)
    f->pf.draft_calls++, f->pf.draft_wall_s += mc5_now() - t0;
  return true;
}

int mc5_dspark_draft(Mc5Forward *f, Mc5Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                     float *conf, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (max && (!drafts || !conf))
    return osmos_fail(err, "no room for the drafts"), -1;
  int count = 0;
  return mc5_dspark_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &count, err) ? count : -1;
}
