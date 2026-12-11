#ifndef OSMOS_RECUR_SCHEDULE_H
#define OSMOS_RECUR_SCHEDULE_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/recur/spec.h"

#define RECUR_VISITS_MAX (RECUR_LAYERS_MAX * RECUR_PASSES_MAX)

/* what the module does at a visit: before the layer's input (in) and after its output (out) */
enum
{
  RECUR_IN_ENTRY = 1u << 0, /* the core's entry bridge (the pass's slot) */
  RECUR_IN_MIXER = 1u << 1, /* a mixer before this core step */
  RECUR_IN_CD = 1u << 2,    /* LoopCD-Hidden on the last pass's exit, before the coda */
  RECUR_IN_SPLIT = 1u << 3, /* Prompt-Split: a prompt row's streams the first pass's exit again, before the coda */
};
enum
{
  RECUR_OUT_ANCHOR = 1u << 0, /* the prelude's end: the anchor every entry reads (h and the family's aux) */
  RECUR_OUT_CD_REF = 1u << 1, /* LoopCD's reference: this pass's core exit */
  RECUR_OUT_EXIT = 1u << 2,   /* the core's exit of this pass (a mixer's or an entry's history) */
  RECUR_OUT_MIXER = 1u << 3,  /* a mixer after this layer (Loop4-HC) */
  RECUR_OUT_HIST = 1u << 4,   /* this pass's output at a history layer kept: a later pass's candidate (Loop4-HC) */
};

typedef struct RecurVisit
{
  int16_t layer, pass; /* the physical layer; its pass, 0 .. T - 1 (0 outside the core) */
  int16_t slot;        /* the layer's state slot this visit reads and writes (the layer's own on pass 0) */
  int16_t core_step;   /* layer - core_start inside the core, else -1 */
  uint8_t in, out;     /* RECUR_IN_*, RECUR_OUT_* */
  bool lora;           /* the layer's LoRAs on (a core layer on passes >= 1, a coda layer), if it has them */
  bool edge;           /* the streams change between this visit's end and the next's start: nothing fused across */
  bool later;          /* the layer is visited again after this visit, this step (a core layer on passes < T - 1): a
                          drafter's tap reads a layer's last visit, so none is taken here (false: the stock
                          forward's) */
} RecurVisit;

typedef struct RecurSchedule
{
  int n_layers, T;
  int core_start, core_end; /* the core it repeats (0, 0: the stock schedule) */
  int n_visits, n_slots; /* n_layers + (T - 1) (core_end - core_start) each */
  RecurVisit v[RECUR_VISITS_MAX];
} RecurSchedule;

/* the visits of a forward of n_layers running s's core T times (2 .. RECUR_PASSES_MAX), LoopCD at omega (0: off)
   against the first pass's exit or the one before the last, Prompt-Split or not */
bool recur_schedule(const RecurSpec *s, int n_layers, uint32_t T, float omega, bool cd_first, bool prompt_split,
                    RecurSchedule *out, char err[OSMOS_ERR]);
/* whether layer l keeps its passes' outputs (a history layer of s: a depth-attention mixer's, or the core's last when
   a depth-attention entry reads the passes' exits) */
bool recur_hist_layer(const RecurSpec *s, int l);
/* the stock forward's: visit v layer v, slot v, pass 0, nothing of the module's */
void recur_schedule_stock(int n_layers, RecurSchedule *out);
/* a drafter's taps beside the schedule (tapped[l]: it reads layer l's input, l < n): every tap outside the core (a
   forward whose taps read no defined visit of a core layer: DeepSeek's) */
bool recur_taps_ok(const RecurSchedule *s, const bool *tapped, int n, char err[OSMOS_ERR]);

#endif

/*
recur_schedule
  the prelude and the core's pass 0 (layer v for visits 0 .. core_end - 1), then passes 1 .. T - 1 over the core,
  then the coda - n_layers + (T - 1) core visits. a visit's slot is its layer's on pass 0, else n_layers + (pass - 1)
  core + layer - core_start: a sequence keeps n_slots of a layer's per-pass state (Inkling-2-Mini's native loop's
  formula: osmos/ink2/weights.h). flags for R5-A: the anchor saved after layer core_start - 1; the entry before the
  core on passes >= 1; with omega, LoopCD's reference saved after the core's last layer on pass 0 (cd_first) or T - 2,
  and LoopCD before the coda's first layer; LoRAs on the core's passes >= 1 and every coda visit; edge at every pass's
  last core layer; later on a core layer's visits but its last (pass T - 1). the gated and depth-attention kinds
  likewise: their entry before the core on passes >= 1, a mixer
  before its layer (alesha-v3's) or after it (Loop4-HC's, an edge there) on passes >= 1, and - where a bridge reads an
  earlier pass's exit (a mixer, Loop4-HC's entry) - the core's exit kept after its last layer on passes 0 .. T - 2.
  Loop4-HC's history: each history layer's output kept on passes 0 .. T - 2 (RECUR_OUT_HIST: the passes after them
  read it; after the layer's mixer). Prompt-Split (the format's: prompt_split_ok): before the coda's first layer,
  after LoopCD, a prompt row takes the first pass's exit again (its bridges were off: the reference's coda reads pass
  0's exit for it whatever its later passes' caches held). false (nothing written) for T outside 2 ..
  RECUR_PASSES_MAX, n_layers outside 1 .. RECUR_LAYERS_MAX or a core not inside it, a bridge of a kind this build does
  not run or not where its kind runs, Prompt-Split for a format without it or a core with no coda after it.

recur_hist_layer
  false for l outside the core or a spec with no depth-attention bridge.

recur_taps_ok
  true when no tapped layer is a core layer (or s is NULL: no core). a layer outside the core has one visit, at the
  place the stock forward gives it (pass 0), so a drafter's tap there reads what it reads without the adapter - the
  states differ (the loop changed what reaches it; the drafter's acceptance may fall) but never the bits of what is
  verified. a core layer is visited T times; a forward that defines which visit its drafter reads does not call this:
  the q4x forward's taps read a layer's last visit (RecurVisit.later false: pass T - 1 in the core, the one visit
  outside it - docs/recur-q4x-notes.md section 4). a forward that has not (DeepSeek's: its DSpark taps layers 37-39,
  R5-A's core is [24, 36)) refuses such a tap by name - the layer and the core. false with why.

recur_schedule_stock
  n_layers visits, each its own layer and slot - what a family runs without an adapter or at T = 1 (no family builds
  one then: its own layer loop is this).
*/
