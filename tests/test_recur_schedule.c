/* recur_schedule (osmos/recur/schedule.h), properties over every core of every model of 1 .. RECUR_LAYERS_MAX layers
   and every T: the visit count, pass 0 in layer order, the slots dense and each its layer's and pass's, the flags at
   their visits alone - and the visits and slots #93's DeepSeek loop ran (ds4_loop_visit, ds4_loop_slot, kept here as
   they were), so moving DeepSeek onto the module moves no visit. Loop4-HC's depth-attention bridges likewise over
   every set of mixer layers of the smaller models' cores, with and without Prompt-Split. a drafter's taps: each
   layer's one visit not `later` its last (a core layer's pass T - 1), the one a tap reads. the stock schedule the
   identity */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/recur/schedule.h"

/* #93's (src/ds4/loop.c, include/osmos/ds4/loop.h at a91e100) */
static int ds4_loop_visit(int core_start, int core_end, int T, int v, int *pass)
{
  *pass = 0;
  if (T <= 1 || v < core_end)
    return v;
  const int core = core_end - core_start, again = v - core_end;
  if (again >= (T - 1) * core)
    return v - (T - 1) * core;
  *pass = 1 + again / core;
  return core_start + again % core;
}
static int ds4_loop_slot(int n_layers, int core_start, int core_end, int layer, int pass)
{
  return pass ? n_layers + (pass - 1) * (core_end - core_start) + (layer - core_start) : layer;
}

static RecurSpec *spec(int start, int end)
{
  RecurSpec *s = calloc(1, sizeof *s);
  assert(s);
  s->core_start = start, s->core_end = end, s->trained = 3, s->n_bridges = 1;
  s->bridge[0].kind = RECUR_ENTRY_R5A, s->bridge[0].layer = start;
  return s;
}

static int checked;

/* each layer of the schedule has one visit not `later` (the one a drafter's tap reads): its last - a core layer's on
   pass T - 1, any other layer's one visit */
static bool last_visits(const RecurSchedule *sch)
{
  int last[RECUR_LAYERS_MAX], read[RECUR_LAYERS_MAX], reads[RECUR_LAYERS_MAX] = {0};
  for (int v = 0; v < sch->n_visits; v++)
  {
    const RecurVisit *x = &sch->v[v];
    const bool in_core = x->layer >= sch->core_start && x->layer < sch->core_end;
    if (x->later != (in_core && x->pass < sch->T - 1))
      return false;
    last[x->layer] = v;
    if (!x->later)
      read[x->layer] = v, reads[x->layer]++;
  }
  for (int l = 0; l < sch->n_layers; l++)
  {
    const bool in_core = l >= sch->core_start && l < sch->core_end;
    if (reads[l] != 1 || read[l] != last[l] || sch->v[read[l]].pass != (in_core ? sch->T - 1 : 0))
      return false;
  }
  return true;
}

static void one(RecurSchedule *sch, int n, int start, int end, int T, float omega, bool first)
{
  RecurSpec *s = spec(start, end);
  char err[OSMOS_ERR] = "";
  assert(recur_schedule(s, n, (uint32_t)T, omega, first, false, sch, err));
  const int core = end - start;
  assert(sch->n_visits == n + (T - 1) * core && sch->n_slots == sch->n_visits && sch->T == T);
  bool seen[RECUR_VISITS_MAX] = {false};
  int last0 = -1, entries = 0, anchors = 0, cds = 0, refs = 0;
  for (int v = 0; v < sch->n_visits; v++)
  {
    const RecurVisit *x = &sch->v[v];
    int p;
    assert(x->layer == ds4_loop_visit(start, end, T, v, &p) && x->pass == p);
    assert(x->slot == ds4_loop_slot(n, start, end, x->layer, x->pass));
    assert(x->slot >= 0 && x->slot < sch->n_slots && !seen[x->slot]);
    seen[x->slot] = true;
    if (!x->pass)
      assert(x->layer == ++last0 && x->slot == x->layer); /* pass 0: every layer once, in order, its own slot */
    const bool in_core = x->layer >= start && x->layer < end;
    assert(x->core_step == (in_core ? x->layer - start : -1));
    assert(x->pass == 0 || in_core);
    assert(x->lora == ((in_core && x->pass > 0) || x->layer >= end));
    assert(x->edge == (x->layer == end - 1));
    entries += !!(x->in & RECUR_IN_ENTRY), anchors += !!(x->out & RECUR_OUT_ANCHOR);
    cds += !!(x->in & RECUR_IN_CD), refs += !!(x->out & RECUR_OUT_CD_REF);
    assert(!(x->in & RECUR_IN_ENTRY) || (x->layer == start && x->pass > 0));
    assert(!(x->out & RECUR_OUT_ANCHOR) || x->layer == start - 1);
    assert(!(x->in & RECUR_IN_CD) || x->layer == end);
    assert(!(x->out & RECUR_OUT_CD_REF) || (x->layer == end - 1 && x->pass == (first ? 0 : T - 2)));
    assert(!(x->in & (RECUR_IN_MIXER | RECUR_IN_SPLIT)) && !(x->out & (RECUR_OUT_EXIT | RECUR_OUT_MIXER | RECUR_OUT_HIST)));
  }
  assert(last0 == n - 1 && entries == T - 1 && anchors == 1);
  assert(cds == (omega != 0.0f) && refs == (omega != 0.0f));
  assert(last_visits(sch));
  free(s);
  checked++;
}

static void stock_bounds(void)
{
  RecurSchedule sch;
  recur_schedule_stock(-5, &sch);
  assert(sch.n_layers == 0 && sch.n_visits == 0 && sch.n_slots == 0 && sch.T == 1);
  recur_schedule_stock(RECUR_LAYERS_MAX + 50, &sch);
  assert(sch.n_layers == RECUR_LAYERS_MAX && sch.n_visits == RECUR_LAYERS_MAX && sch.n_slots == RECUR_LAYERS_MAX);
}

/* alesha-v3's (entry, mixers before 15, 19, 23, 27) and Loop4-HC's (entry, mixers after them) on Qwen4's core: the
   entry, each mixer on passes >= 1 at its layer, the core's exit kept on passes 0 .. T - 2 */
static void q4x_kinds(RecurSchedule *sch, bool hist, int T)
{
  RecurSpec *s = spec(12, 28);
  s->n_bridges = 5;
  s->bridge[0].kind = hist ? RECUR_ENTRY_HIST : RECUR_ENTRY_GATED;
  for (int b = 1; b < 5; b++)
    s->bridge[b] = (RecurBridge){.kind = hist ? RECUR_MIXER_HIST : RECUR_MIXER_GATED, .layer = 11 + 4 * b, .after = hist};
  char err[OSMOS_ERR] = "";
  assert(recur_schedule(s, 40, (uint32_t)T, 0, false, false, sch, err));
  int entries = 0, before = 0, after = 0, exits = 0;
  for (int v = 0; v < sch->n_visits; v++)
  {
    const RecurVisit *x = &sch->v[v];
    const bool mixer = x->layer >= 15 && x->layer <= 27 && (x->layer - 15) % 4 == 0 && x->pass > 0;
    entries += !!(x->in & RECUR_IN_ENTRY), before += !!(x->in & RECUR_IN_MIXER), after += !!(x->out & RECUR_OUT_MIXER);
    exits += !!(x->out & RECUR_OUT_EXIT);
    assert(!(x->in & RECUR_IN_ENTRY) || (x->layer == 12 && x->pass > 0));
    assert(!!(x->in & RECUR_IN_MIXER) == (mixer && !hist) && !!(x->out & RECUR_OUT_MIXER) == (mixer && hist));
    assert(!(x->out & RECUR_OUT_EXIT) || (x->layer == 27 && x->pass < T - 1));
  }
  assert(entries == T - 1 && before == (hist ? 0 : 4 * (T - 1)) && after == (hist ? 4 * (T - 1) : 0) && exits == T - 1);
  free(s);
}

/* a Loop4-HC-shaped adapter: the depth-attention entry at start, a mixer after each layer whose bit is set in mixers
   (bit i: layer start + i) */
static RecurSpec *spec_hist(int start, int end, uint32_t mixers)
{
  RecurSpec *s = calloc(1, sizeof *s);
  assert(s);
  s->core_start = start, s->core_end = end, s->trained = 4, s->prompt_split_ok = true;
  s->bridge[s->n_bridges++] = (RecurBridge){.kind = RECUR_ENTRY_HIST, .layer = start};
  for (int l = start; l < end; l++)
    if (mixers >> (l - start) & 1u)
      s->bridge[s->n_bridges++] = (RecurBridge){.kind = RECUR_MIXER_HIST, .layer = l, .after = true};
  return s;
}

static int checked_hist;

static void one_hist(RecurSchedule *sch, int n, int start, int end, uint32_t mixers, int T, float omega, bool first,
                     bool split)
{
  RecurSpec *s = spec_hist(start, end, mixers);
  char err[OSMOS_ERR] = "";
  assert(recur_schedule(s, n, (uint32_t)T, omega, first, split, sch, err));
  const int core = end - start;
  assert(sch->n_visits == n + (T - 1) * core && sch->n_slots == sch->n_visits);
  int taps = 0, n_mixers = 0;
  for (int l = 0; l < n; l++)
  {
    const bool mixer = l >= start && l < end && (mixers >> (l - start) & 1u);
    n_mixers += mixer;
    taps += recur_hist_layer(s, l);
    assert(recur_hist_layer(s, l) == (mixer || l == end - 1)); /* (the exits: the entry's candidates) */
  }
  int entries = 0, mixed = 0, hist = 0, splits = 0, refs = 0;
  for (int v = 0; v < sch->n_visits; v++)
  {
    const RecurVisit *x = &sch->v[v];
    int p;
    assert(x->layer == ds4_loop_visit(start, end, T, v, &p) && x->pass == p);
    assert(x->slot == ds4_loop_slot(n, start, end, x->layer, x->pass));
    const bool mixer = x->layer >= start && x->layer < end && (mixers >> (x->layer - start) & 1u);
    assert(!!(x->in & RECUR_IN_ENTRY) == (x->layer == start && x->pass > 0));
    assert(!!(x->out & RECUR_OUT_MIXER) == (mixer && x->pass > 0));
    assert(!!(x->out & RECUR_OUT_HIST) == (recur_hist_layer(s, x->layer) && x->pass <= T - 2));
    assert(!!(x->in & RECUR_IN_SPLIT) == (split && x->layer == end));
    assert(x->edge == (x->layer == end - 1 || (mixer && x->pass > 0)));
    assert(!(x->in & RECUR_IN_MIXER) && !!(x->out & RECUR_OUT_EXIT) == (x->layer == end - 1 && x->pass < T - 1));
    entries += !!(x->in & RECUR_IN_ENTRY), mixed += !!(x->out & RECUR_OUT_MIXER), hist += !!(x->out & RECUR_OUT_HIST);
    splits += !!(x->in & RECUR_IN_SPLIT), refs += !!(x->out & RECUR_OUT_CD_REF);
    assert(!(x->out & RECUR_OUT_CD_REF) || (x->layer == end - 1 && x->pass == (first ? 0 : T - 2)));
  }
  assert(entries == T - 1 && mixed == n_mixers * (T - 1) && hist == taps * (T - 1) && splits == split);
  assert(refs == (omega != 0.0f));
  assert(last_visits(sch));
  free(s);
  checked_hist++;
}

int main(void)
{
  printf("[test_recur_schedule] start\n");
  RecurSchedule *sch = malloc(sizeof *sch);
  assert(sch);
  for (int n = 2; n <= RECUR_LAYERS_MAX; n++)
    for (int start = 1; start < n && (n <= 24 || n == 40 || n == RECUR_LAYERS_MAX); start++) /* (DeepSeek's 40) */
      for (int end = start + 1; end <= n; end++)
        for (int T = 2; T <= RECUR_PASSES_MAX; T++)
          one(sch, n, start, end, T, end < n && (n + T) % 2 ? 0.3f : 0.0f, (start + T) % 2);
  printf("  %d schedules: the visits and slots #93's, the flags at their visits alone, a layer's last visit the one "
         "a tap reads\n", checked);
  for (int n = 3; n <= 12; n++)
    for (int start = 1; start < n - 1; start++)
      for (int end = start + 1; end < n; end++) /* (a coda after the core: Prompt-Split's) */
        for (uint32_t mixers = 0; mixers < 1u << (end - start); mixers++)
          for (int T = 2; T <= RECUR_PASSES_MAX; T++)
            one_hist(sch, n, start, end, mixers, T, (n + T) % 2 ? 0.15f : 0.0f, (start + T) % 2, (mixers + T) % 2);
  one_hist(sch, 40, 12, 28, 1u << 3 | 1u << 7 | 1u << 11 | 1u << 15, 3, 0.15f, true, true); /* (Loop4-HC v3.0's) */
  printf("  %d depth-attention schedules: the entry, mixers, history and Prompt-Split at their visits alone\n",
         checked_hist);
  recur_schedule_stock(40, sch);
  assert(sch->n_visits == 40 && sch->n_slots == 40 && sch->T == 1);
  for (int v = 0; v < 40; v++)
    assert(sch->v[v].layer == v && sch->v[v].slot == v && !sch->v[v].pass && !sch->v[v].in && !sch->v[v].out &&
           !sch->v[v].lora && !sch->v[v].edge && !sch->v[v].later && sch->v[v].core_step == -1);
  assert(last_visits(sch));
  printf("  the stock schedule: each visit its layer\n");
  { /* mutations: a tap read on a core layer's first pass, or on none of its visits - each caught */
    RecurSpec *m = spec(12, 28);
    char merr[OSMOS_ERR] = "";
    int caught = 0;
    for (int T = 2; T <= RECUR_PASSES_MAX; T++)
      for (int v = 0; v < 40 + (T - 1) * 16; v++)
      {
        assert(recur_schedule(m, 40, (uint32_t)T, 0, false, false, sch, merr) && last_visits(sch));
        sch->v[v].later = !sch->v[v].later; /* (a visit flipped: an earlier pass read, or a layer's last not read) */
        assert(!last_visits(sch));
        caught++;
      }
    free(m);
    printf("  mutations: %d schedules with one visit's `later` flipped, each caught\n", caught);
  }
  /* refused: T outside 2 .. 8, a core not inside the layers, a bridge this build does not run */
  RecurSpec *s = spec(4, 6);
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 1, 0, false, false, sch, err) && strstr(err, "passes"));
  osmos_clear(err);
  assert(!recur_schedule(s, 8, RECUR_PASSES_MAX + 1, 0, false, false, sch, err) && strstr(err, "passes"));
  osmos_clear(err);
  assert(!recur_schedule(s, 5, 2, 0, false, false, sch, err) && strstr(err, "core"));
  s->core_start = 0;
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 2, 0, false, false, sch, err) && strstr(err, "core"));
  s->core_start = 4, s->bridge[0].kind = RECUR_BRIDGE_KINDS;
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 2, 0, false, false, sch, err) && strstr(err, "bridge kind"));
  s->bridge[0].kind = RECUR_ENTRY_GATED, s->bridge[0].layer = 5; /* an entry not at the core's start */
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 2, 0, false, false, sch, err) && strstr(err, "bridge kind"));
  s->bridge[0].layer = 4, s->n_bridges = 2;
  s->bridge[1] = (RecurBridge){.kind = RECUR_MIXER_GATED, .layer = 6}; /* a mixer past the core */
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 2, 0, false, false, sch, err) && strstr(err, "bridge kind"));
  s->bridge[1] = (RecurBridge){.kind = RECUR_MIXER_GATED, .layer = 5, .after = true}; /* alesha-v3's runs before */
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 2, 0, false, false, sch, err) && strstr(err, "bridge kind"));
  printf("  refused: T 1 and 9, a core past the layers or at layer 0, a bridge kind not run here or not where it runs\n");
  for (int T = 2; T <= RECUR_PASSES_MAX; T++)
    q4x_kinds(sch, false, T), q4x_kinds(sch, true, T);
  printf("  alesha-v3's and Loop4-HC's kinds on Qwen4's core, T 2 .. 8: entry, mixers before / after, the exits\n");
  s->n_bridges = 1, s->bridge[0] = (RecurBridge){.kind = RECUR_ENTRY_R5A, .layer = 4};
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 2, 0, false, true, sch, err) && strstr(err, "Prompt-Split"));
  printf("  refused: Prompt-Split on R5-A\n");
  free(s);
  s = spec_hist(4, 8, 0x5);
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 3, 0, false, true, sch, err) && strstr(err, "coda")); /* (the core to the last layer) */
  osmos_clear(err);
  assert(!recur_schedule(s, 8, 3, 0.3f, false, false, sch, err) && strstr(err, "coda")); /* LoopCD with no coda */
  assert(recur_schedule(s, 8, 3, 0, false, false, sch, err));
  printf("  refused (depth attention): Prompt-Split or LoopCD with no coda\n");
  /* a drafter's taps: outside the core they run (DeepSeek's DSpark: 37-39 beside R5-A's [24, 36)); a core layer's,
     refused by name (the layer, the core); no schedule (no adapter, T 1): any */
  {
    RecurSpec *d = spec(24, 36);
    bool at[RECUR_LAYERS_MAX] = {false};
    for (int T = 2; T <= RECUR_PASSES_MAX; T++)
    {
      assert(recur_schedule(d, 40, (uint32_t)T, 0, false, false, sch, err));
      memset(at, 0, sizeof at);
      at[37] = at[38] = at[39] = true;
      osmos_clear(err);
      assert(recur_taps_ok(sch, at, 40, err) && !err[0]);
      for (int l = 0; l < 40; l++)
      {
        memset(at, 0, sizeof at);
        at[l] = true;
        osmos_clear(err);
        const bool ok = recur_taps_ok(sch, at, 40, err);
        assert(ok == (l < 24 || l >= 36));
        if (!ok)
        {
          char want[32];
          snprintf(want, sizeof want, "layer %d", l);
          assert(strstr(err, "drafter") && strstr(err, want) && strstr(err, "[24, 36)"));
        }
      }
    }
    at[30] = true;
    assert(recur_taps_ok(NULL, at, 40, err));
    assert(recur_taps_ok(sch, NULL, 40, err));
    assert(recur_taps_ok(sch, at, 0, err));
    recur_schedule_stock(40, sch);
    assert(recur_taps_ok(sch, at, 40, err)); /* (the stock schedule: no core) */
    /* defensive guards: T <= 1 even with non-zero core bounds, and negative core_start */
    sch->core_start = 24, sch->core_end = 36;
    assert(recur_taps_ok(sch, at, 40, err));
    sch->T = 2, sch->core_start = -4, sch->core_end = 2;
    memset(at, 0, sizeof at);
    assert(recur_taps_ok(sch, at, 40, err));
    at[0] = true;
    osmos_clear(err);
    assert(!recur_taps_ok(sch, at, 40, err) && strstr(err, "layer 0"));
    free(d);
    printf("  a drafter's taps: outside the core taken, inside refused by name (the layer, the core), T 2 .. 8\n");
  }
  stock_bounds();
  free(s), free(sch);
  printf("[test_recur_schedule] ok\n");
  return 0;
}
