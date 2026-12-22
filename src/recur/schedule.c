/* the visits of a looped forward (osmos/recur/schedule.h): the prelude and the core's first pass, the core's passes
   after it, the coda - each visit its layer, pass, state slot and what the module does around it */
#include "osmos/recur/schedule.h"

#include <string.h>

void recur_schedule_stock(int n_layers, RecurSchedule *out)
{
  if (!out)
    return;
  if (n_layers < 0)
    n_layers = 0;
  if (n_layers > RECUR_LAYERS_MAX)
    n_layers = RECUR_LAYERS_MAX;
  memset(out, 0, sizeof *out);
  out->n_layers = n_layers, out->T = 1, out->n_visits = out->n_slots = n_layers;
  for (int v = 0; v < n_layers; v++)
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

bool recur_hist_layer(const RecurSpec *s, int l)
{
  if (!s || l < s->core_start || l >= s->core_end)
    return false;
  bool hist = false;
  for (int b = 0; b < s->n_bridges; b++)
    if (s->bridge[b].kind == RECUR_MIXER_HIST && s->bridge[b].layer == l)
      return true;
    else if (s->bridge[b].kind == RECUR_ENTRY_HIST)
      hist = true;
  return hist && l == s->core_end - 1; /* (the passes' exits: the entry's candidates) */
}

bool recur_schedule(const RecurSpec *s, int n_layers, uint32_t T, float omega, bool cd_first, bool prompt_split,
                    RecurSchedule *out, char err[OSMOS_ERR])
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
  const int start = s->core_start, end = s->core_end, core = end - start, t = (int)T;
  bool entry = false, exits = false, before[RECUR_LAYERS_MAX] = {false}, after[RECUR_LAYERS_MAX] = {false};
  for (int b = 0; b < s->n_bridges; b++) /* each bridge where it runs: an entry at the core's start, a mixer inside */
  {
    const RecurBridge *x = &s->bridge[b];
    const bool is_entry = x->kind == RECUR_ENTRY_R5A || x->kind == RECUR_ENTRY_GATED || x->kind == RECUR_ENTRY_HIST;
    const bool is_mixer = x->kind == RECUR_MIXER_GATED || x->kind == RECUR_MIXER_HIST;
    if ((!is_entry && !is_mixer) || (is_entry && (x->layer != start || x->after)) ||
        (is_mixer && (x->layer < start || x->layer >= end || x->after != (x->kind == RECUR_MIXER_HIST))))
      return osmos_fail(err, "recur: bridge kind %d at layer %d%s: not one this build runs", (int)x->kind, x->layer,
                        x->after ? " (after)" : "");
    entry = entry || is_entry;
    if (is_mixer)
      (x->after ? after : before)[x->layer] = true;
    exits = exits || is_mixer || x->kind == RECUR_ENTRY_HIST; /* (their sources: an earlier pass's exit) */
  }
  if (prompt_split && !s->prompt_split_ok)
    return osmos_fail(err, "recur: Prompt-Split: not %s's (Loop4-HC's alone)",
                      s->version[0] ? s->version : "this format");
  if (prompt_split && end >= n_layers)
    return osmos_fail(err, "recur: Prompt-Split with no coda after the core [%d, %d): its rows' exit read nowhere",
                      start, end);
  if (omega != 0.0f && end >= n_layers)
    return osmos_fail(err, "recur: LoopCD (omega %g) with no coda after the core [%d, %d)", (double)omega, start, end);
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
    v->later = in_core && p < t - 1; /* (a drafter's tap reads the last: recur_taps_ok's note) */
    v->edge = l == end - 1 || (in_core && p > 0 && after[l]); /* (a Loop4-HC mixer changes h past its layer) */
    if (l == start && p > 0 && entry)
      v->in |= RECUR_IN_ENTRY;
    if (in_core && p > 0 && before[l])
      v->in |= RECUR_IN_MIXER;
    if (in_core && p > 0 && after[l])
      v->out |= RECUR_OUT_MIXER;
    if (l == end - 1 && p < t - 1 && exits)
      v->out |= RECUR_OUT_EXIT;
    if (p <= t - 2 && recur_hist_layer(s, l))
      v->out |= RECUR_OUT_HIST;
    if (l == end && omega != 0.0f)
      v->in |= RECUR_IN_CD;
    if (l == end && prompt_split)
      v->in |= RECUR_IN_SPLIT;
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
