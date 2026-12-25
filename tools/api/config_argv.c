/* osmos-serve argv builder from Config (config.h): bump-allocated numeric strings (no magic indices) and drafted
   budget_gib fallback when drafted_budget_gib is unset */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "config.h"
#include "osmos/err.h"

static bool push(char *argv[CONFIG_ARGS_MAX], int *n, char *arg)
{
  if (*n + 1 >= CONFIG_ARGS_MAX)
    return false;
  argv[(*n)++] = arg;
  return true;
}

static bool push2(char *argv[CONFIG_ARGS_MAX], int *n, const char *flag, char *val)
{
  return push(argv, n, (char *)flag) && push(argv, n, val);
}

static bool push_fmt(Config *c, char *argv[CONFIG_ARGS_MAX], int *n, const char *flag, const char *fmt, ...)
{
  if (c->n_num >= CONFIG_NUMS_MAX)
    return false;
  char *slot = c->num[c->n_num++];
  va_list ap;
  va_start(ap, fmt);
  const int w = vsnprintf(slot, sizeof c->num[0], fmt, ap);
  va_end(ap);
  if (w < 0 || (size_t)w >= sizeof c->num[0])
    return false;
  return push2(argv, n, flag, slot);
}

bool config_argv(Config *c, const char *engine, int eos, int eos2, const char *answer_after,
                 char *argv[CONFIG_ARGS_MAX], char err[OSMOS_ERR])
{
  int n = 0;
  c->n_num = 0;
  bool ok = true;
  if (snprintf(c->eng, sizeof c->eng, "%s", engine) >= (int)sizeof c->eng)
    return osmos_fail(err, "engine path too long");
  const double budget =
      c->drafter[0] ? (c->drafted_budget_gib > 0 ? c->drafted_budget_gib : c->budget_gib) : c->budget_gib;
  ok = ok && push(argv, &n, c->eng) && push2(argv, &n, "--model", c->model);
  if (ok && c->engram[0])
    ok = push2(argv, &n, "--engram", c->engram);
  if (ok && c->picks[0])
    ok = push2(argv, &n, "--picks", c->picks);
  if (ok && c->drafter[0])
    ok = push2(argv, &n, "--dspark", c->drafter);
  if (ok && c->overlay[0])
    ok = push2(argv, &n, "--overlay", c->overlay);
  if (ok && c->adapter[0])
  {
    ok = push2(argv, &n, "--adapter", c->adapter);
    if (ok && c->adapter_strength > 0)
      ok = push_fmt(c, argv, &n, "--adapter-strength", "%.9g", c->adapter_strength);
    if (ok && c->adapter_rank > 0)
      ok = push_fmt(c, argv, &n, "--adapter-rank", "%u", c->adapter_rank);
    if (ok && c->adapter_layers[0])
      ok = push2(argv, &n, "--adapter-layers", c->adapter_layers);
  }
  if (ok && c->lsa[0])
    ok = push2(argv, &n, "--lsa", c->lsa);
  ok = ok && push_fmt(c, argv, &n, "--max-context", "%u", c->max_context);
  ok = ok && (budget > 0 ? push_fmt(c, argv, &n, "--budget", "%g", budget) : push2(argv, &n, "--budget", "auto"));
  ok = ok && (eos2 >= 0 && eos2 != eos ? push_fmt(c, argv, &n, "--eos", "%d,%d", eos, eos2)
                                       : push_fmt(c, argv, &n, "--eos", "%d", eos));
  if (ok && answer_after)
    ok = push2(argv, &n, "--answer-after", (char *)answer_after);
  ok = ok && push_fmt(c, argv, &n, "--parallel", "%u", c->parallel);
  if (ok && c->max_tokens)
    ok = push_fmt(c, argv, &n, "--max-tokens", "%u", c->max_tokens);
  if (ok && c->no_guess)
    ok = push(argv, &n, "--no-guess");
  if (ok && c->stream_ngram_set)
    ok = push(argv, &n, c->stream_ngram ? "--stream-ngram" : "--no-stream-ngram");
  if (ok && c->kv_q8)
    ok = push(argv, &n, "--kv-q8");
  if (ok && c->kv_q4)
    ok = push(argv, &n, "--kv-q4");
  if (ok && c->devices[0])
    ok = push2(argv, &n, "--devices", c->devices);
  if (ok && c->cpu_threads)
    ok = push_fmt(c, argv, &n, "--cpu-threads", "%u", c->cpu_threads);
  if (ok && c->no_int8)
    ok = push(argv, &n, "--no-int8");
  if (ok && c->int4)
    ok = push(argv, &n, c->int4_dense ? "--int4-dense" : "--int4");
  if (ok && c->dense_quant == OSMOS_DQ_Q8)
    ok = push(argv, &n, "--q8-dense");
  else if (ok && c->dense_quant == OSMOS_DQ_Q5K)
    ok = push(argv, &n, "--q5k-dense");
  if (ok && c->calib[0])
    ok = push2(argv, &n, "--calib", c->calib);
  if (ok && c->no_draft_depth)
    ok = push(argv, &n, "--no-draft-depth");
  if (ok && c->drafter_feature[0])
    ok = push2(argv, &n, "--drafter-feature", c->drafter_feature);
  if (ok && c->keep[0])
    ok = push2(argv, &n, "--keep", c->keep);
  if (ok && c->profile)
    ok = push(argv, &n, "--profile");
  if (ok && c->stats)
    ok = push(argv, &n, "--stats");
  if (ok && c->slots_off)
    ok = push(argv, &n, "--no-slots");
  if (ok && c->no_cache_prompt)
    ok = push(argv, &n, "--no-cache-prompt");
  if (ok && c->slot_shared)
    ok = push(argv, &n, "--slot-shared");
  if (ok && c->slot_dir[0])
    ok = push2(argv, &n, "--slot-dir", c->slot_dir);
  const struct
  {
    const char *flag;
    double v;
    bool set;
    bool whole;
  } slot_nums[] = {{"--slot-cap", c->slot_cap, c->slot_cap > 0, true},
                   {"--slot-gb", c->slot_gb, c->slot_gb > 0, false},
                   {"--slot-ram-gb", c->slot_ram_gb, c->slot_ram_gb_set || c->slot_ram_gb > 0, false},
                   {"--slot-min", c->slot_min, c->slot_min > 0, true},
                   {"--slot-days", c->slot_days, c->slot_days_set || c->slot_days > 0, false}};
  for (size_t i = 0; ok && i < sizeof slot_nums / sizeof *slot_nums; i++)
    if (slot_nums[i].set)
      ok = push_fmt(c, argv, &n, slot_nums[i].flag, slot_nums[i].whole ? "%.0f" : "%g", slot_nums[i].v);
  if (ok && c->rope_stages[0])
    ok = push2(argv, &n, "--rope-stages", c->rope_stages);
  if (ok && c->vision_rows[0])
    ok = push2(argv, &n, "--vision-rows", c->vision_rows);
  if (ok && c->vision_mmproj[0])
    ok = push2(argv, &n, "--vision", c->vision_mmproj);
  if (ok && c->vision_tokens)
    ok = push_fmt(c, argv, &n, "--vision-tokens", "%u", c->vision_tokens);
  if (ok && c->npu[0])
    ok = push2(argv, &n, "--npu", c->npu);
  if (ok && c->npu[0] && c->npu_share > 0)
    ok = push_fmt(c, argv, &n, "--npu-share", "%g", c->npu_share);
  if (ok && c->fill_set)
    ok = push_fmt(c, argv, &n, "--fill", "%g", c->fill_gib);
  if (ok && c->kv_tokens)
    ok = push_fmt(c, argv, &n, "--kv-tokens", "%u", c->kv_tokens);
  else if (ok && c->kv_gb > 0)
    ok = push_fmt(c, argv, &n, "--kv-gb", "%g", c->kv_gb);
  if (ok && c->recur[0])
  {
    ok = push2(argv, &n, "--recur", c->recur) && push_fmt(c, argv, &n, "--recur-passes", "%u", c->recur_passes);
    if (ok && c->recur_cd != 0)
      ok = push_fmt(c, argv, &n, "--recur-cd", "%.9g", c->recur_cd);
    if (ok && c->recur_cd_first)
      ok = push2(argv, &n, "--recur-cd-ref", "first");
    if (ok && c->recur_prompt_split)
      ok = push(argv, &n, "--recur-prompt-split");
  }
  if (!ok)
    return osmos_fail(err, "osmos-serve argv exceeded %d entries", CONFIG_ARGS_MAX);
  argv[n] = NULL;
  return true;
}
