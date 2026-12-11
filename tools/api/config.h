#pragma once
#include <limits.h>
#include <stdbool.h>

#include "api.h"

#define CONFIG_ARGS_MAX 96 /* config_argv's every flag and its NULL */

/* a pack's osmos.json (the installer's: tools/install/layout.py) - what the engine is started with */
typedef struct Config
{
  char pack[64];
  char served_name[128]; /* GET /v1/models' id and the replies' model (served_name): "" osmos-<pack> */
  ApiIgnore ignore;      /* ignore_fields: unknown request fields dropped unread (api.h) */
  char model[PATH_MAX], engram[PATH_MAX], picks[PATH_MAX], drafter[PATH_MAX], overlay[PATH_MAX], lsa[PATH_MAX]; /* "" when none */
  double budget_gib, drafted_budget_gib; /* a fixed budget, plain and drafting; 0: sized to the GPU (auto) */
  bool fill_set;  /* fill_gib given: osmos-serve's --fill (the RAM kept free); else its own 8 GiB */
  double fill_gib;
  bool no_guess;
  bool fill_orphans; /* an orphaned tool call given LOOP_ORPHAN_TEXT as its result (loop.h); else flagged */
  bool preserve_set;      /* preserve_thinking given (else the dialect's template's default: Dialect.preserves) */
  bool preserve_thinking; /* a request's chat_template_kwargs.preserve_thinking unset, this (LFM3's: its
                             template drops an earlier turn's reasoning - a long tool loop then read again at the
                             next user turn; a pack's own choice, its training's) */
  bool stream_ngram; /* osmos-serve's --stream-ngram */
  bool kv_q8;        /* osmos-serve's --kv-q8 (Inkling's full layers' cached values Q8, not Q5) */
  bool no_int8;      /* osmos-serve's --no-int8 ("int8": false: the routed experts' int8 decode off) */
  bool no_draft_depth; /* osmos-serve's --no-draft-depth ("draft_depth": false: Qwen's MTP head under the floors alone) */
  char keep[16];     /* osmos-serve's --keep ("keep": a count of experts a layer): "" every expert */
  bool profile;      /* osmos-serve's --profile (a measurement's build: a step's sections timed, said at its end) */
  char drafter_feature[16]; /* osmos-serve's --drafter-feature ("drafter_feature": mean or hc_mixed, a DFlash2
                               drafter's feature where its file records none): "" the file's */
  char rope_stages[256]; /* osmos-serve's --rope-stages (osmos1.7b's YaRN stages, "from:factor,..."): "" none */
  double temperature, top_p; /* the pack's sampling, a request's unset (its release's); temperature 0 greedy (the
                                default), top_p 1 */
  unsigned top_k;            /* likewise; 0 every token */
  char npu[PATH_MAX]; /* the NPU's kernels' directory (osmos-serve's --npu): "" none */
  double npu_share;   /* its share of a layer's pairs (--npu-share): 0 osmos-serve's own */
  unsigned max_context, parallel;
  unsigned max_tokens; /* a prompt step's tokens (osmos-serve's --max-tokens); 0: osmos-serve's own */
  unsigned kv_tokens;  /* shared GPU KV cache pool tokens (osmos-serve's --kv-tokens); 0: auto */
  double kv_gb;        /* shared GPU KV cache pool GiB cap (osmos-serve's --kv-gb); 0: unset */
  /* osmos-serve's slots options: kept unless keep false; each 0 / "" its own (ram_gb / days: 0 allowed via *_set) */
  bool slots_off;
  bool slot_ram_gb_set, slot_days_set;
  char slot_dir[PATH_MAX];
  double slot_cap, slot_gb, slot_ram_gb, slot_min, slot_days;
  bool stats; /* osmos-serve's --stats (the engine's counters at its end: a bench's) */
  /* osmos-serve's --recur, --recur-passes, --recur-cd, --recur-cd-ref, --recur-prompt-split (the recur object: a
     looped adapter): recur "" none */
  char recur[PATH_MAX];
  unsigned recur_passes;
  double recur_cd;
  bool recur_cd_first;
  bool recur_prompt_split;
  /* osmos.json's vision (images taken): its image source - mmproj, osmos-serve's --vision (the native encoder; tokens
     its --vision-tokens, 0 the default) or rows, its --vision-rows (an encoder's rows kept: the oracle's); max_images /
     max_bytes / max_pixels its caps, 0 their defaults (image.h's) */
  char vision_rows[PATH_MAX], vision_mmproj[PATH_MAX];
  unsigned vision_tokens;
  double vision_max_images, vision_max_bytes, vision_max_pixels;
  char num[16][32]; /* config_argv's numbers as text */
  char eng[PATH_MAX];
} Config;

bool config_read(const char *path, Config *c, char err[OSMOS_ERR]);
bool config_argv(Config *c, const char *engine, int eos, const char *answer_after, char *argv[CONFIG_ARGS_MAX],
                 char err[OSMOS_ERR]);
