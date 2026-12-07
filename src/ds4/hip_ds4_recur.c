/* DeepSeek's forward on the recur module (osmos/recur/recur.h; #93's hip_ds4_loop.c, its model-free part now the
   module's): the visits in place of the layers, each visit's window ring its slot, its adapted sites, the module
   around it. a pass p >= 1 enters the core through the entry (the anchor - the streams after the prelude, its f_pre
   mix beside them - and the last pass's); LoopCD-Hidden before the coda. without an adapter (or at T = 1) no module is
   made: every visit is its layer's, its ring its own, no site adapted - the stock forward's launches, bit for bit */
#include "ds4_impl.h"
#include "osmos/ds4/recur.h"
#include "osmos/err.h"

bool fwd_recur_make(Forward *f, const RecurOptions *o, char *err)
{
  if (!o->path && !o->passes)
    return true;
  if (o->path && f->n_layers != f->g->n_layers)
    return osmos_fail(err, "recur: a forward of every layer (its core and coda among them)");
  Ds4RecurModel dm;
  ds4_recur_model(f->g, f->dec, &dm);
  const RecurBuild b = {(uint32_t)f->step, f->n_subs, f->max_tokens, (uint32_t)f->g->hc, f->ledger};
  if (!recur_make(o, &dm.m, &b, &f->recur, err))
    return false;
  const RecurSchedule *s = recur_schedule_of(f->recur);
  /* a drafter's taps (DSpark's: layers 37-39, past R5-A's core [24, 36)) outside the core: their layer's one visit,
     where the stock forward has it; a tap on a core layer refused by name (recur_taps_ok) */
  if (s && f->n_tap && !recur_taps_ok(s, f->tapped, f->n_layers, err))
    return fwd_recur_destroy(f), false;
  if (s)
  {
    f->n_visits = s->n_visits, f->n_rings = s->n_slots; /* a core layer's pass p >= 1 its own ring */
    if (f->dec >= 0) /* the decoder skip's reach: the passes' visits past dec read their windows too */
      f->reach += (uint32_t)((s->T - 1) * (s->core_end - s->core_start)) * (uint32_t)(f->g->window - 1);
  }
  return true;
}

void fwd_recur_destroy(Forward *f)
{
  recur_destroy(f->recur);
  f->recur = NULL;
}

int fwd_visit(Forward *f, int v, int *pass)
{
  const RecurSchedule *s = recur_schedule_of(f->recur);
  if (!s) /* the stock forward's: visit v layer v, its own ring */
  {
    f->visit = NULL, f->next = v + 1 < f->n_visits ? v + 1 : f->n_layers, f->ring = v, *pass = 0;
    return v;
  }
  f->visit = &s->v[v];
  f->next = v + 1 < s->n_visits ? s->v[v + 1].layer : f->n_layers;
  f->ring = f->visit->slot, *pass = f->visit->pass;
  return f->visit->layer;
}

bool fwd_recur_edge(const Forward *f) { return f->visit && f->visit->edge; }

static RecurRows rows(Forward *f) { return (RecurRows){f->b.h, f->b.f_pre, f->n, f->cur, NULL}; }

bool fwd_recur_in(Forward *f, char *err)
{
  if (!f->visit || !f->n || !f->visit->in)
    return true;
  const RecurRows x = rows(f);
  if (!recur_in(f->recur, NULL, f->visit, &x, err))
    return false;
  const uint64_t n = (uint64_t)f->n * f->g->hc * f->g->n_embd;
  if (f->visit->in & RECUR_IN_ENTRY)
    fwd_probe(f, "recur_entry", f->visit->layer, f->at, f->b.h, n, false);
  if (f->visit->in & RECUR_IN_CD)
    fwd_probe(f, "recur_cd", f->visit->layer, f->at, f->b.h, n, false);
  return true;
}

bool fwd_recur_out(Forward *f, char *err)
{
  if (!f->visit || !f->n)
    return true;
  const RecurRows x = rows(f);
  return recur_out(f->recur, NULL, f->visit, &x, err);
}

bool fwd_lora(Forward *f, Ds4Site site, const float *x, uint32_t xs, const void *x16, uint32_t n, float *y, uint32_t ys)
{
  return !f->visit || recur_lora(f->recur, f->visit, (uint32_t)site, &(RecurX){x, xs, x16}, n, y, ys);
}

uint64_t fwd_recur_identity(const Forward *f, uint64_t h) { return recur_identity(f->recur, h); }

const char *forward_recur_line(const Forward *f) { return recur_line(f->recur); }
