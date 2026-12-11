#ifndef OSMOS_RECUR_RECUR_H
#define OSMOS_RECUR_RECUR_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/mem/ledger.h"
#include "osmos/recur/schedule.h"
#include "osmos/recur/spec.h"

/* the adapter as a build asks for it (OsmosOptions' recur_*): its path (NULL: none), the core's passes T (1: the stock
   model, the adapter checked), LoopCD-Hidden's omega (0: off) and its reference, Prompt-Split (the format's) */
typedef struct RecurOptions
{
  const char *path;
  uint32_t passes;
  float cd;
  bool cd_first;
  bool prompt_split;
} RecurOptions;

/* what the family's build holds the module's step buffers for */
typedef struct RecurBuild
{
  uint32_t rows;       /* a sub-batch's rows at most (the anchors' and the entry's) */
  uint32_t subs;       /* sub-batches a step runs each layer over (each its own anchor) */
  uint32_t max_tokens; /* a step's rows at most (a LoRA's middle product: the shared expert runs them all) */
  uint32_t aux;        /* floats a row of the family's state beside h that the anchor carries (DeepSeek: f_pre's hc) */
  OsmosLedger *ledger;
} RecurBuild;

/* the run side's hooks, filled by the family (NULL: nothing to do) */
typedef struct RecurHooks
{
  void *fam;
  /* h made whole before a bridge reads it (Qwen: the pending MoE output combined; DeepSeek: none, its fusion is off
     at edges) */
  bool (*flush)(void *fam, char err[OSMOS_ERR]);
} RecurHooks;

/* the running sub-batch's rows: its streams h ([n][hc][d] F32) and the family's aux ([n][aux]), its index; with
   Prompt-Split each row's flag (host memory, n of them: 1 a prompt row, its bridges off; NULL: none - every row
   bridged) */
typedef struct RecurRows
{
  float *h, *aux;
  uint32_t n, sub;
  const uint8_t *prompt_row;
} RecurRows;

/* a projection's input: F32 rows (x, row t at x + t xs) or - x NULL - mm.h's tiled f16 x16 */
typedef struct RecurX
{
  const float *x;
  uint32_t xs;
  const void *x16;
} RecurX;

typedef struct Recur Recur;

bool recur_make(const RecurOptions *o, const RecurModel *m, const RecurBuild *b, Recur **out, char err[OSMOS_ERR]);
void recur_destroy(Recur *r);
const RecurSchedule *recur_schedule_of(const Recur *r);
bool recur_in(Recur *r, const RecurHooks *k, const RecurVisit *v, const RecurRows *x, char err[OSMOS_ERR]);
bool recur_out(Recur *r, const RecurHooks *k, const RecurVisit *v, const RecurRows *x, char err[OSMOS_ERR]);
bool recur_lora_on(const Recur *r, const RecurVisit *v, uint32_t site);
bool recur_lora(const Recur *r, const RecurVisit *v, uint32_t site, const RecurX *x, uint32_t n, float *y,
                uint32_t ys);
bool recur_lora_at(const Recur *r, const RecurVisit *v, uint32_t site, const RecurX *x, uint32_t n, float *y,
                   uint32_t ys, void *stream);
uint64_t recur_identity(const Recur *r, uint64_t h);
uint64_t recur_device_bytes(const Recur *r);
bool recur_prompt_split(const Recur *r);
const uint8_t *recur_prompt_rows(const Recur *r);
const char *recur_line(const Recur *r);
const char *recur_unused(const Recur *r);

#endif

/*
recur_make
  o's adapter read (recur_spec_open, against m), checked, and - at T >= 2 - put on the GPU (F32, through b's ledger:
  before the family's experts, which take what is left) with its step buffers and schedule: *out the module. no
  adapter (o->path NULL, passes 0), or T = 1 (the adapter read and checked, then dropped): *out NULL, true - the family
  runs its stock forward, nothing of the module's launched. false with why for passes without a path, T past
  RECUR_PASSES_MAX, omega not finite, an adapter refused, Prompt-Split for a format without it (at T = 1 too), LoopCD
  against the pass before the last on Loop4-HC (its reference reads the first's), or GPU memory refused. alesha-v3's bridges run (its gated
  entry and mixers, recur_v3_entry and recur_v3_mixer, a pass whose gates are all zero the references' short circuit:
  the entry the anchor, a mixer nothing), its LoRAs where all zero (skipped, as Titus's); Loop4-HC's depth-attention
  bridges and their history (recur_hist.h); loop_cd_thinking with an omega refused by name, not run by this build.
  LoopCD's RMS: a stream's row (R5-A, per_stream) or a token's hc streams (alesha-v3's global).

recur_destroy
  the module and its GPU memory (the ledger's back). NULL is nothing to do.

recur_schedule_of
  the visits the family's forward iterates in place of its layers (osmos/recur/schedule.h).

recur_in, recur_out
  the running sub-batch around a visit: in before its layer's input (the entry bridge, a mixer, LoopCD, Prompt-Split's
  prompt rows taking the first pass's exit), out after its layer's output (the anchor and aux kept, a mixer after its
  layer, the layer's output kept in the history, LoopCD's reference, a pass's exit) - nothing for a visit with no flag
  of its side. k's flush first (h made whole) wherever a side has a flag. a depth-attention bridge (Loop4-HC) over
  rows that are all a prompt's launches nothing (the entry the anchor's copy, a mixer nothing: the reference's masks'
  values), over some the kernels' row flags. queued on the default stream; false with why for a GPU call refused.

recur_lora_on, recur_lora, recur_lora_at
  whether visit v adapts the site (a LoRA of v's layer, v.lora: R5-A's the same every pass, alesha-v3's B gated by v's
  pass, a coda LoRA's ungated); y (row t at y + t ys) += the site's delta for x's n rows - nothing for a site not
  adapted at v (or its LoRA all zero there: never uploaded). recur_lora queues on the default stream (NULL);
  recur_lora_at on `stream` (a family's second one: its middle product then a scratch of its own where the family runs
  LoRAs on both at once - alesha-v3's - so the two streams never share one). a family's fused path past a site steps
  aside where recur_lora_on.

recur_identity
  h folded with the adapter's identity: its format's tag, T, LoopCD's reference and omega, the trained passes, its
  files' bytes, Prompt-Split when on - a looped build's saved states are not the stock build's, nor another
  adapter's, T's or mode's (a Prompt-Split state's later passes hold a prompt's rows unbridged). a family
  folds it into its own only when it has a module (no adapter, T = 1: its identity unchanged).

recur_device_bytes
  the GPU memory the module holds (adapter and step buffers): the sizing's count.

recur_prompt_split, recur_prompt_rows
  whether the build runs Prompt-Split (its family then reads apart: a prompt's steps the read ones, a turn's earlier
  answer read again as a prompt's, as the reference prefills a conversation whole); the flags of a step whose every
  row is a prompt's - a build's rows of 1, for RecurRows' prompt_row on a read step - or NULL without Prompt-Split.

recur_line
  the adapter as built, one line (a server's load line): its file, format, core, T and trained passes (Prompt-Split
  if on), bridges, LoRAs (those all zero, skipped), the tensors it holds unused by name (Flash-Next's
  dflash_bridges.*), the GPU memory. "" for NULL (no adapter, or T = 1: the stock forward).

recur_unused
  the names of the tensors the adapter holds unused (Flash-Next's "dflash_bridges.*": a drafter's tap correction this
  build does not run), NULL with none or for NULL. the family refuses a drafter's taps beside an adapter with them.
*/
