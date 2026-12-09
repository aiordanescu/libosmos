/* the recur module's depth-attention part (Loop4-HC v3.0's bridges), inside src/recur: what hip_recur.c calls for
   the visits its schedule flags, the bridges' weights and each sub-batch's history its own (hip_recur_hist.c) */
#pragma once

#include "osmos/gpu/bufs.h"
#include "osmos/recur/recur.h"

typedef struct RecurHist RecurHist;

/* s's depth-attention bridges on the GPU for T passes (their weights once, their gates a pass each, through bufs) and
   each sub-batch's history (b's rows and subs): *out NULL (true) for a spec with none */
bool recur_hist_make(const RecurSpec *s, uint32_t T, bool prompt_split, const RecurBuild *b, GpuBufs *bufs,
                     RecurHist **out, char err[OSMOS_ERR]);
/* the host side (the device's freed with bufs, first: gpu_bufs_free writes the pointers this holds) */
void recur_hist_destroy(RecurHist *h);
/* the entry before pass p's core: h = the depth attention over the anchor and the exits of passes 0 .. p - 1 */
bool recur_hist_entry(RecurHist *h, const float *anchor, int pass, const RecurRows *x, char err[OSMOS_ERR]);
/* after a visit's layer: its mixer (RECUR_OUT_MIXER), then its output kept (RECUR_OUT_HIST) */
bool recur_hist_out(RecurHist *h, const RecurVisit *v, const RecurRows *x, char err[OSMOS_ERR]);
/* Prompt-Split before the coda: the prompt rows' h the first pass's exit again */
bool recur_hist_split(RecurHist *h, const RecurRows *x, char err[OSMOS_ERR]);

/*
recur_hist_make
  a history layer (recur_hist_layer: a mixer's, or the core's last - the entry's candidates) keeps its output of passes
  0 .. T - 2: taps x (T - 1) rows a token a sub-batch, beside the anchor the module keeps already. the bridges run
  over at most MM_MAX_TOKENS rows a launch (a sub-batch's rows in pieces, each row's bits its own), so their scratch
  is a matmul sub-batch's. Prompt-Split keeps an int32 flag a row on the GPU for a sub-batch whose rows are some
  prompt's and some not. false with why for GPU memory refused, a value unreadable, a bridge's shape the kernels
  refuse.

recur_hist_entry, recur_hist_out, recur_hist_split
  x's rows: with Prompt-Split (the build's) their prompt_row flags - every row a prompt's: no bridge launched (the
  entry the anchor's copy, a mixer nothing), none: every row bridged, some: the kernels' flags (a prompt row's out its
  base). the caller flushed h where the visit reads it. queued on the default stream; false with why for a GPU call
  refused.
*/
