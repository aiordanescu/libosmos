/* the runtime's gated bridges (alesha-v3's entry and mixers, src/recur/hip_recur_gated.c), for hip_recur.c */
#pragma once

#include "osmos/gpu/bufs.h"
#include "osmos/gpu/recur_bridge_ops.h"
#include "osmos/recur/spec.h"

#define RECUR_BRIDGE_ROWS 512 /* rows a bridge's launch at most: its scratch's (a row's bits its own, so a pure knob) */

/* one gated bridge on the device: its weights once, its gates a pass (pass 1 .. T - 1); zero[p]: both of pass p's
   gates zero (the references' short circuit: the entry the anchor itself, a mixer nothing) */
typedef struct RecurGated
{
  RecurBridgeKind kind;
  int layer;
  uint32_t in;
  RecurGatedDev pass[RECUR_PASSES_MAX];
  bool zero[RECUR_PASSES_MAX];
  /* its device buffers (the module's record frees them through these fields: the struct outlives the record) */
  const float *norm1, *norm2, *a, *b, *g1[RECUR_PASSES_MAX], *g2[RECUR_PASSES_MAX];
} RecurGated;

/* bridge b of s folded (osmos/recur/fold.h) and uploaded through bufs (its ledger's) for T passes */
bool recur_gated_put(GpuBufs *bufs, const RecurSpec *s, int b, int T, RecurGated *out, char *err);
/* the scratch floats a launch of RECUR_BRIDGE_ROWS rows of s's widest gated bridge takes */
uint64_t recur_gated_scratch(const RecurSpec *s);
/* pass p's entry: h (the last pass's exit, s) into the pass's input, from the anchor; a mixer: h from the pass
   before's core exit. n rows, a launch of RECUR_BRIDGE_ROWS at a time; queued on the default stream */
bool recur_gated_entry(const RecurGated *g, int p, const float *anchor, float *h, uint32_t n, float *scratch);
bool recur_gated_mixer(const RecurGated *g, int p, float *h, const float *exit, uint32_t n, float *scratch);

/* alesha-v3's LoRAs on the device, a layer's [site][pass]: a core LoRA's B gated by its pass (pass 1 .. T - 1), a coda
   LoRA's at pass 0 (ungated); one all zero on a pass not uploaded (its a NULL: skipped, as Titus's every one) */
typedef RecurLoraDev RecurV3Loras[RECUR_SITES_MAX][RECUR_PASSES_MAX];

/* s's LoRAs folded (value heads to the model's order) and uploaded through bufs for T passes into out[layer]; *widest
   the largest rank uploaded (the middle product's row); *skipped the all-zero ones */
bool recur_v3_loras_put(GpuBufs *bufs, const RecurSpec *s, const RecurModel *m, int T, RecurV3Loras *out,
                        uint32_t *widest, int *skipped, char *err);
