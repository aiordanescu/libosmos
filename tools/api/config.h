#pragma once
#include <limits.h>
#include <stdbool.h>

#include "api.h"
#include "osmos/model/dense_quant.h"

#define CONFIG_ARGS_MAX 112 /* config_argv's every flag and its NULL */
#define CONFIG_NUMS_MAX 32  /* bump-allocated numeric string slots for config_argv */

/* a pack's osmos.json (the installer's: tools/install/layout.py) - what the engine is started with */
typedef struct Config
{
  char pack[64];
  char served_name[128]; /* GET /v1/models' id and the replies' model (served_name): "" osmos-<pack> */
  ApiIgnore ignore;      /* ignore_fields: unknown request fields dropped unread (api.h) */
  char model[PATH_MAX], engram[PATH_MAX], picks[PATH_MAX], drafter[PATH_MAX], overlay[PATH_MAX], lsa[PATH_MAX];
  char adapter[PATH_MAX];
  double adapter_strength;
  unsigned adapter_rank;
  char adapter_layers[32];
  double budget_gib, drafted_budget_gib; /* fixed budget, plain and drafting; 0: auto (drafted falls back to budget_gib) */
  bool fill_set;                         /* fill_gib given: osmos-serve's --fill; else 8 GiB */
  double fill_gib;
  bool no_guess;
  bool fill_orphans;
  bool preserve_set;
  bool preserve_thinking;
  bool stream_ngram_set;
  bool stream_ngram;
  bool kv_q8;
  bool kv_q4;
  char devices[64];
  unsigned cpu_threads;
  bool no_int8;
  bool int4;
  bool int4_dense; /* "int4": "dense" (int4 set too) */
  OsmosDenseQuant dense_quant;
  char calib[PATH_MAX];
  bool no_draft_depth;
  char keep[16];
  bool profile;
  char drafter_feature[16];
  char rope_stages[256];
  char reasoning_effort[16];
  double temperature, top_p, min_p;
  unsigned top_k;
  char npu[PATH_MAX];
  double npu_share;
  unsigned max_context, parallel;
  unsigned max_tokens;
  unsigned max_body_mb; /* optional request body cap in MiB (1..128; 0: default 32 MiB) */
  unsigned kv_tokens;
  double kv_gb;
  bool slots_off;
  bool no_cache_prompt;
  bool slot_shared;
  bool slot_ram_gb_set, slot_days_set;
  char slot_dir[PATH_MAX];
  double slot_cap, slot_gb, slot_ram_gb, slot_min, slot_days;
  bool stats;
  char recur[PATH_MAX];
  unsigned recur_passes;
  double recur_cd;
  bool recur_cd_first;
  bool recur_prompt_split;
  char vision_rows[PATH_MAX], vision_mmproj[PATH_MAX];
  unsigned vision_tokens;
  double vision_max_images, vision_max_bytes, vision_max_pixels;
  char num[CONFIG_NUMS_MAX][32]; /* bump-allocated text numbers for config_argv */
  unsigned n_num;
  char eng[PATH_MAX];
} Config;

bool config_read(const char *path, Config *c, char err[OSMOS_ERR]);
bool config_argv(Config *c, const char *engine, int eos, int eos2, const char *answer_after,
                 char *argv[CONFIG_ARGS_MAX], char err[OSMOS_ERR]);
