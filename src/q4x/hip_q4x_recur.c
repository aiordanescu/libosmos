/* Qwen's forward on the recur module (osmos/recur/recur.h): the module made against the q4x model (its sites, the
   Engram's layer not repeatable), the state slots its schedule visits, and the module around a visit over the step's
   rows. h is the module's whole: the layer before's MoE output, still pending in b.out and b.inj (its combine fused
   into the next mixer's norm), is combined first where a bridge reads h - the same bits as the fused launch's
   (q4x_ops.h: combine-then-norm). without an adapter (or at T = 1) nothing here runs: every visit its layer, every
   slot its layer's, the stock forward's launches. a drafter's taps beside a looped core: a tapped layer's last visit
   (RecurVisit.later false: pass T - 1 in the core, the one visit outside it), whatever the feature (layer() and
   layer_part, docs/recur-q4x-notes.md section 4) */
#include "osmos/q4x/recur.h"
#include "q4x_impl.h"
#include "osmos/err.h"

bool q4x_recur_make(Q4xForward *f, const RecurOptions *o, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  f->n_slots = g->n_layers, f->core_start = 0, f->core = 0;
  if (!o->path && !o->passes)
  {
    if (!(o->cd == 0.0f) || o->cd_first || o->prompt_split)
      return osmos_fail(err, "recur: LoopCD or Prompt-Split options set without an adapter (--recur)");
    return true;
  }
  Q4xRecurModel qm;
  q4x_recur_model(g, &qm);
  const RecurBuild b = {f->max_tokens, 1, f->max_tokens, 0, f->ledger};
  if (!recur_make(o, &qm.m, &b, &f->recur, err))
    return false;
  const RecurSchedule *s = recur_schedule_of(f->recur);
  if (s && s->n_slots > Q4X_MAX_STATES)
    return osmos_fail(err, "recur: %d state slots past Q4X_MAX_STATES (%d)", s->n_slots, Q4X_MAX_STATES);
  if (s)
    f->n_slots = s->n_slots, f->core_start = s->core_start, f->core = s->core_end - s->core_start;
  /* a drafter's taps beside an adapter holding dflash_bridges.* (the Qwen3.8-Flash-Next adapters': a correction trained
     for the drafter's taps, 25 inside their core): refused until the bridges are wired - not a drafter that ignores them */
  if (f->recur && f->n_taps && recur_unused(f->recur))
    return osmos_fail(err, "recur: no DFlash2 drafter beside this adapter: its drafter bridges (%s) are not wired in "
                      "this build", recur_unused(f->recur));
  return true;
}

const char *q4x_forward_recur_line(const Q4xForward *f) { return f ? recur_line(f->recur) : ""; }

void q4x_recur_destroy(Q4xForward *f)
{
  recur_destroy(f->recur);
  f->recur = NULL;
}

/* the hooks' state: the forward, the step's rows, whether the MoE output is still pending */
typedef struct Flush
{
  Q4xForward *f;
  uint32_t n;
  bool *pending;
} Flush;

static bool flush(void *p, char *err)
{
  Flush *x = p;
  Q4xForward *f = x->f;
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  if (!*x->pending)
    return true;
  *x->pending = false;
  return (q4x_inj_wait(f) && q4x_hc_combine(f->b.h, f->b.out, f->b.inj, x->n, hc, D, 1.0f / (float)hc, f->s0)) ||
         osmos_fail(err, "a GPU call failed (the residual made whole for the recur module)");
}

bool q4x_lora(Q4xForward *f, int site, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys)
{
  if (!f->recur || !f->visit)
    return true;
  const RecurX rx = {x, xs, NULL};
  return recur_lora_at(f->recur, f->visit, (uint32_t)site, &rx, n, y, ys, f->st);
}

bool q4x_recur_in(Q4xForward *f, const RecurVisit *v, uint32_t n, bool *pending, char err[OSMOS_ERR])
{
  if (!f->recur || !n || !v->in)
    return true;
  Flush x = {f, n, pending};
  const RecurHooks k = {&x, flush};
  const RecurRows rows = {f->b.h, NULL, n, 0, f->reading ? recur_prompt_rows(f->recur) : NULL};
  return recur_in(f->recur, &k, v, &rows, err);
}

bool q4x_recur_out(Q4xForward *f, const RecurVisit *v, uint32_t n, bool *pending, char err[OSMOS_ERR])
{
  if (!f->recur || !n || !v->out)
    return true;
  Flush x = {f, n, pending};
  const RecurHooks k = {&x, flush};
  const RecurRows rows = {f->b.h, NULL, n, 0, f->reading ? recur_prompt_rows(f->recur) : NULL};
  return recur_out(f->recur, &k, v, &rows, err);
}

bool q4x_forward_split(const Q4xForward *f) { return f && recur_prompt_split(f->recur); }
