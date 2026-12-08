/* the visits of a looped forward (osmos/recur/schedule.h): the prelude and the core's first pass, the core's passes
   after it, the coda - each visit its layer, pass, state slot and what the module does around it */
#include "osmos/recur/schedule.h"

#include <string.h>

void recur_schedule_stock(int n_layers, RecurSchedule *out)
{
  memset(out, 0, sizeof *out);
  out->n_layers = n_layers, out->T = 1, out->n_visits = out->n_slots = n_layers;
  for (int v = 0; v < n_layers && v < RECUR_LAYERS_MAX; v++)
    out->v[v] = (RecurVisit){.layer = (int16_t)v, .slot = (int16_t)v, .core_step = -1};
}

/* visit v's layer and pass: pass 0 to the core's end, then the core again a pass at a time, then the coda */
static int layer_of(int start, int end, int T, int v, int *pass)
{
  const int core = end - start, again = v - end;
  *pass = 0;
  if (v < end)
    return v;
  if (again >= (T - 1) * core)
    return v - (T - 1) * core;
  *pass = 1 + again / core;
  return start + again % core;
}

bool recur_schedule(const RecurSpec *s, int n_layers, uint32_t T, float omega, bool cd_first, RecurSchedule *out,
                    char err[OSMOS_ERR])
{
  if (!s || !out)
    return osmos_fail(err, "recur: no adapter or no schedule");
  if (T < 2 || T > RECUR_PASSES_MAX)
    return osmos_fail(err, "recur: a schedule of %u passes (2 .. %d: one pass is the stock forward's)", T,
                      RECUR_PASSES_MAX);
  if (n_layers < 1 || n_layers > RECUR_LAYERS_MAX || s->core_start < 1 || s->core_end <= s->core_start ||
      s->core_end > n_layers)
    return osmos_fail(err, "recur: core [%d, %d) not inside %d layers past the first", s->core_start, s->core_end,
                      n_layers);
  for (int b = 0; b < s->n_bridges; b++)
    if (s->bridge[b].kind != RECUR_ENTRY_R5A)
      return osmos_fail(err, "recur: bridge kind %d: not one this build runs", (int)s->bridge[b].kind);
  const int start = s->core_start, end = s->core_end, core = end - start, t = (int)T;
  const int cd_pass = cd_first ? 0 : t - 2;
  memset(out, 0, sizeof *out);
  out->n_layers = n_layers, out->T = t, out->core_start = start, out->core_end = end;
  out->n_visits = out->n_slots = n_layers + (t - 1) * core;
  for (int i = 0; i < out->n_visits; i++)
  {
    int p;
    const int l = layer_of(start, end, t, i, &p);
    RecurVisit *v = &out->v[i];
    const bool in_core = l >= start && l < end;
    v->layer = (int16_t)l, v->pass = (int16_t)p;
    v->slot = (int16_t)(p ? n_layers + (p - 1) * core + (l - start) : l);
    v->core_step = (int16_t)(in_core ? l - start : -1);
    v->lora = (in_core && p > 0) || l >= end;
    v->edge = l == end - 1;
    if (l == start && p > 0 && s->n_bridges)
      v->in |= RECUR_IN_ENTRY;
    if (l == end && omega != 0.0f)
      v->in |= RECUR_IN_CD;
    if (l == start - 1)
      v->out |= RECUR_OUT_ANCHOR;
    if (l == end - 1 && omega != 0.0f && p == cd_pass)
      v->out |= RECUR_OUT_CD_REF;
  }
  return true;
}

bool recur_taps_ok(const RecurSchedule *s, const bool *tapped, int n, char err[OSMOS_ERR])
{
  if (!s || !tapped || s->T <= 1)
    return true;
  for (int l = s->core_start > 0 ? s->core_start : 0; l < s->core_end && l < n; l++)
    if (tapped[l])
      return osmos_fail(err,
                        "recur: a drafter's tap at layer %d, inside the looped core [%d, %d) - a core layer is visited "
                        "%d times, and which visit a drafter reads is not defined: refused (taps outside the core run)",
                        l, s->core_start, s->core_end, s->T);
  return true;
}
