/* pure-host CLI option parser and validation for osmos-serve (cli.c) */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "serve.h"

typedef struct SlotFlags
{
  const char *dir; /* NULL: the model's folder's slots/ */
  uint32_t cap;
  double gb, ram_gb, days;
  uint32_t min;
  bool shared; /* opt-in (--slot-shared): keep prefixes shared by two conversations */
} SlotFlags;

typedef struct ServeArgs
{
  bool want_help, want_version;
  bool no_guess, stream_ngram, no_stream_ngram, kv_q8, kv_q4, no_int8, int4, int4_dense, q8_dense, q5k_dense,
      no_draft_depth, profile, stats;
  bool no_slots, no_cache_prompt, no_fit_hint, recur_prompt_split, recur_cd_first, framed;
  const char *model, *engram, *picks, *dspark, *drafter_feature, *overlay, *lsa, *adapter, *adapter_layers, *devices,
      *calib;
  const char *answer_after, *npu, *rope_stages, *recur;
  const char *vision_rows, *mmproj, *fit_cache;
  uint32_t max_ctx, max_tokens, draft_max, keep, recur_passes, vision_tokens, adapter_rank;
  uint32_t kv_tokens;
  uint64_t budget_bytes, ram_kept, kv_bytes;
  float draft_cum, recur_cd, npu_share, adapter_strength;
  int lanes;
  int cpu_threads;
  int32_t eos[SERVE_MAX_EOS];
  int n_eos;
  SlotFlags sf;
} ServeArgs;

bool serve_parse_u32(const char *s, uint32_t dflt, uint32_t lo, uint32_t hi, uint32_t *v);
bool serve_parse_scaled_u32(const char *s, uint32_t dflt, uint32_t lo, uint32_t hi, uint32_t *v);
bool serve_parse_num(const char *s, double dflt, double lo, double hi, double *v);
bool serve_cli_parse(int argc, char **argv, ServeArgs *a, char err[OSMOS_ERR]);
void serve_cli_print_help(FILE *out);
