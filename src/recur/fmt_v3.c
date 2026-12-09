/* alesha-v3's sidecar (osmos/recur/spec.h's recur_spec_open): every key allowlisted, the loop's settings read as
   loopedqwen-next's LoopNextConfig.from_dict reads a v3 export (src/looped_qwen_next/loop_math.py, MIT) - the
   loop_config's keys when it is there, the top level's else; the v3 defaults where a key is absent */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fmt_v3.h"

#define SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define V3_TAG 0x5243555256330000ull /* "RCURV3": the identity's seed (its low 16 bits T and the reference's) */
#define RANK_KEY_MAX 4096 /* a rank key's value at most (the tensors then hold it to RECUR_RANK_MAX) */

/* beside loop_config (or with the loop's keys, in a sidecar without one) */
static const RecurKey kTop[] = {
    {"version", RECUR_KEY_USED, "3"},
    {"arch", RECUR_KEY_CHECKED, "qwen4_exp"},
    {"T_max", RECUR_KEY_USED, "the trained passes, capping the pass slots (null: none)"},
    {"loop_config", RECUR_KEY_USED, "the loop's settings"},
    {"num_tensors", RECUR_KEY_CHECKED, "the file's tensors"},
    {"step", RECUR_KEY_INFO, "the training step"},
    {"stage", RECUR_KEY_INFO, "the training stage's name"},
    {"recipe", RECUR_KEY_INFO, "the training recipe's name"},
    {"sha256", RECUR_KEY_INFO, "the file's hash: the installer pins it"},
    {"num_parameters", RECUR_KEY_INFO, "a count; the tensors are checked one by one"},
    {"val", RECUR_KEY_INFO, "training metrics"},
    {"eval_summary", RECUR_KEY_INFO, "the author's evaluation"},
    {"reasoning_benchmark", RECUR_KEY_INFO, "the author's evaluation"},
    {"best_direct_nll_avg", RECUR_KEY_INFO, "the author's evaluation"},
    {"selected_from", RECUR_KEY_INFO, "the checkpoint it was picked from"},
    {"base_adapter", RECUR_KEY_INFO, "the adapter it was trained from"},
    {"base_model", RECUR_KEY_INFO, "the model's id: hidden_size, hc_count and the tensors' widths check the model"},
    {"dflash2_base", RECUR_KEY_INFO, "a drafter's id: the loop does not change a drafter"},
};

static const RecurKey kLoop[] = {
    {"mode", RECUR_KEY_CHECKED, "gated_workspace"},
    {"version", RECUR_KEY_CHECKED, "3"},
    {"core_start", RECUR_KEY_USED, ""},
    {"core_end", RECUR_KEY_USED, ""},
    {"num_passes", RECUR_KEY_USED, "the passes it was trained for"},
    {"max_passes", RECUR_KEY_CHECKED, "the pass gates' rows + 1"},
    {"max_trained_passes", RECUR_KEY_USED, "caps the pass slots"},
    {"T_max", RECUR_KEY_USED, "caps the pass slots"},
    {"t_max", RECUR_KEY_USED, "caps the pass slots"},
    {"hc_count", RECUR_KEY_CHECKED, "the model's"},
    {"hidden_size", RECUR_KEY_CHECKED, "the model's"},
    {"entry_rank", RECUR_KEY_CHECKED, "the entry's tensors"},
    {"mixer_rank", RECUR_KEY_CHECKED, "the mixers' tensors"},
    {"lora_rank", RECUR_KEY_CHECKED, "the core's LoRA tensors"},
    {"coda_lora_rank", RECUR_KEY_CHECKED, "the coda's LoRA tensors"},
    {"router_lora_rank", RECUR_KEY_CHECKED, "the core's router LoRA tensors"},
    {"coda_router_lora_rank", RECUR_KEY_CHECKED, "the coda's router LoRA tensors"},
    {"lora_moe_router", RECUR_KEY_CHECKED, "router LoRA tensors"},
    {"lora_alpha", RECUR_KEY_USED, "every LoRA's scale: alpha / rank"},
    {"coda_lora_layers", RECUR_KEY_USED, "the coda's adapted layers"},
    {"per_pass_conditioning", RECUR_KEY_USED, "true"},
    {"delta_rms_match", RECUR_KEY_USED, ""},
    {"s_hat_mode", RECUR_KEY_USED, ""},
    {"mixer_source", RECUR_KEY_USED, "core_exit"},
    {"mixer_layers", RECUR_KEY_CHECKED, "the layers with mixer tensors"},
    {"loop_cd_omega", RECUR_KEY_USED, ""},
    {"loop_cd_ref", RECUR_KEY_USED, ""},
    {"loop_cd_rms_match", RECUR_KEY_USED, "true"},
    {"loop_cd_rms_mode", RECUR_KEY_USED, ""},
    {"loop_cd_thinking", RECUR_KEY_USED, "LoopCD on thinking tokens only"},
    {"lora_targets", RECUR_KEY_INFO, "a recipe's name: the tensors name the targets"},
    {"fp32_lora_eval", RECUR_KEY_INFO, "the trainer's eval numerics: osmos runs the adapter in F32"},
    {"enable_dflash_bridges", RECUR_KEY_INFO, "dflash_bridges.* are accepted as unused either way"},
    {"dflash_tap_layers", RECUR_KEY_INFO, "a drafter's taps: the loop does not change a drafter"},
    {"deep_supervision", RECUR_KEY_INFO, "training only"},
    {"grad_checkpoint", RECUR_KEY_INFO, "training only"},
    {"anchor_dropout", RECUR_KEY_INFO, "training only"},
};

static bool rank_key(const Json *o, const char *key, int64_t *v, const char *file, char *err)
{
  bool have = false;
  *v = V3_UNSET;
  return recur_key_int(o, key, &have, 0, RANK_KEY_MAX, v, file, err);
}

/* the mixer_layers list: ascending core layers, into mixer_on[] */
static bool mixer_list(const Json *x, V3Cfg *c, const char *file, char *err)
{
  if (x->type != JSON_ARRAY)
    return osmos_fail(err, "%s: mixer_layers: an array of core layers", file);
  int last = -1;
  for (size_t i = 0; i < x->n; i++)
  {
    const Json *e = x->item[i];
    const int l = e->type == JSON_INT && strlen(e->s) < 10 ? (int)atoll(e->s) : -1;
    if (l < c->core_start || l >= c->core_end || l <= last)
      return osmos_fail(err, "%s: mixer_layers: core layers ascending, each in %d .. %d", file, c->core_start,
                        c->core_end - 1);
    c->mixer_on[l - c->core_start] = true, last = l;
  }
  c->mixers_given = true;
  return true;
}

bool recur_v3_sidecar(const Json *root, const RecurModel *m, const char *file, V3Cfg *c, char *err)
{
  const Json *lc = json_get(root, "loop_config");
  if (lc && lc->type != JSON_OBJECT)
    return osmos_fail(err, "%s: loop_config: an object", file);
  if (lc ? !recur_keys_allowed(root, kTop, SIZE(kTop), NULL, 0, file, "", err) ||
               !recur_keys_allowed(lc, kLoop, SIZE(kLoop), NULL, 0, file, "loop_config.", err)
         : !recur_keys_allowed(root, kTop, SIZE(kTop), kLoop, SIZE(kLoop), file, "", err))
    return false;
  const Json *o = lc ? lc : root;
  bool have = false, b = false;
  int64_t v = 0;
  double x = 0;
  const Json *ver = json_get(root, "version");
  if (!ver || ver->type != JSON_INT || strcmp(ver->s, "3"))
    return osmos_fail(err, "%s: version: 3 (alesha-v3)", file);
  if (lc && !recur_key_int(lc, "version", &have, 3, 3, &v, file, err))
    return false;
  const char *arch = json_str(root, "arch");
  if (json_get(root, "arch") && (!arch || strcmp(arch, "qwen4_exp")))
    return osmos_fail(err, "%s: arch: qwen4_exp (the q4x family's)", file);
  static const char *const kMode[] = {"gated_workspace", NULL}, *const kSource[] = {"core_exit", NULL};
  static const char *const kShat[] = {"mul_ref_rms", "rms_match", NULL}, *const kRef[] = {"prev", "first", NULL};
  static const char *const kRms[] = {"global", "per_stream", NULL};
  int pick = 0;
  if (!recur_key_pick(o, "mode", &have, kMode, &pick, file, err) || !recur_key_pick(o, "mixer_source", &have, kSource, &pick, file, err))
    return false;
  int64_t cs = 0, ce = 0;
  if (!recur_key_int(o, "core_start", &have, 1, m->n_layers - 1, &cs, file, err) || !have)
    return have || osmos_fail(err, "%s: core_start: missing", file);
  if (!recur_key_int(o, "core_end", &have, cs + 1, m->n_layers, &ce, file, err) || !have)
    return have || osmos_fail(err, "%s: core_end: missing", file);
  if (ce - cs > RECUR_CORE_MAX)
    return osmos_fail(err, "%s: core [%lld, %lld): past %d layers", file, (long long)cs, (long long)ce, RECUR_CORE_MAX);
  char why[OSMOS_ERR] = "";
  if (m->repeatable && !m->repeatable(m->fam, (int)cs, (int)ce, why))
    return osmos_fail(err, "%s: core [%lld, %lld): %s", file, (long long)cs, (long long)ce, why);
  c->core_start = (int)cs, c->core_end = (int)ce;
  if (!recur_key_int(o, "num_passes", &have, 1, RECUR_PASSES_MAX, &v, file, err))
    return false;
  c->trained = have ? (int)v : V3_UNSET;
  if (!recur_key_int(o, "max_passes", &have, 2, 64, &c->max_passes, file, err))
    return false;
  if (!have)
    c->max_passes = V3_UNSET;
  /* the slot cap's trained passes, as from_dict finds them: loop_config's max_trained_passes; else T_max - the top
     level's if the key is there (null: none), else loop_config's T_max or t_max */
  if (!recur_key_int(o, "max_trained_passes", &have, 1, 64, &c->max_trained, file, err))
    return false;
  if (!have && !json_get(o, "max_trained_passes"))
  {
    const Json *from = json_get(root, "T_max") ? root : o;
    const char *key = json_get(from, "T_max") ? "T_max" : "t_max";
    if (!recur_key_int(from, key, &have, 1, 64, &c->max_trained, file, err))
      return false;
  }
  if (!have)
    c->max_trained = V3_UNSET;
  if (!recur_key_int(o, "hc_count", &have, 1, 64, &v, file, err) || (have && v != m->hc))
    return have ? osmos_fail(err, "%s: hc_count %lld: the model has %u streams", file, (long long)v, m->hc) : false;
  if (!recur_key_int(o, "hidden_size", &have, 1, 1 << 20, &v, file, err) || (have && v != m->d))
    return have ? osmos_fail(err, "%s: hidden_size %lld: the model's is %u", file, (long long)v, m->d) : false;
  if (!rank_key(o, "entry_rank", &c->entry_rank, file, err) || !rank_key(o, "mixer_rank", &c->mixer_rank, file, err) ||
      !rank_key(o, "lora_rank", &c->lora_rank, file, err) || !rank_key(o, "coda_lora_rank", &c->coda_rank, file, err) ||
      !rank_key(o, "router_lora_rank", &c->router_rank, file, err) ||
      !rank_key(o, "coda_router_lora_rank", &c->coda_router_rank, file, err))
    return false;
  if (!recur_key_bool(o, "lora_moe_router", &have, &b, file, err))
    return false;
  c->lora_moe_router = have ? b : V3_UNSET;
  if (!recur_key_num(o, "lora_alpha", &have, &x, file, err))
    return false;
  if (have && !(x > 0))
    return osmos_fail(err, "%s: lora_alpha: a positive number", file);
  c->alpha = have ? (float)x : 32.0f; /* LoopNextConfig's default */
  if (!recur_key_int(o, "coda_lora_layers", &have, 0, m->n_layers, &v, file, err))
    return false;
  c->coda_layers = have ? (int)v : 8; /* the v3 reader's default */
  if (!recur_key_bool(o, "per_pass_conditioning", &have, &b, file, err))
    return false;
  if (have && !b)
    return osmos_fail(err, "%s: per_pass_conditioning false: not implemented (no export has it)", file);
  if (!recur_key_bool(o, "delta_rms_match", &have, &c->delta_rms, file, err) ||
      !recur_key_pick(o, "s_hat_mode", &have, kShat, &pick, file, err))
    return false;
  c->s_hat_rms = have && pick == 1;
  if (!recur_key_num(o, "loop_cd_omega", &have, &x, file, err))
    return false;
  c->cd.omega = have ? (float)x : 0.0f;
  if (!recur_key_pick(o, "loop_cd_ref", &have, kRef, &pick, file, err))
    return false;
  c->cd.ref_first = have && pick == 1;
  if (!recur_key_pick(o, "loop_cd_rms_mode", &have, kRms, &pick, file, err))
    return false;
  c->cd.rms = have && pick == 1 ? RECUR_CD_RMS_STREAM : RECUR_CD_RMS_GLOBAL;
  if (!recur_key_bool(o, "loop_cd_rms_match", &have, &b, file, err))
    return false;
  if (have && !b)
    return osmos_fail(err, "%s: loop_cd_rms_match false: not implemented (every export keeps the RMS)", file);
  if (!recur_key_bool(o, "loop_cd_thinking", &have, &c->cd.thinking_only, file, err))
    return false;
  const Json *ml = json_get(o, "mixer_layers");
  if (ml && !mixer_list(ml, c, file, err))
    return false;
  if (!recur_key_int(root, "num_tensors", &have, 1, 1 << 20, &c->num_tensors, file, err))
    return false;
  if (!have)
    c->num_tensors = V3_UNSET;
  return true;
}

bool recur_v3_read(RecurSpec *s, const RecurModel *m, const char *st_path, char *err)
{
  char name[RECUR_PATH_MAX], side[RECUR_PATH_MAX], file[RECUR_PATH_MAX];
  Json *root = recur_sidecar(s, st_path, name, side, err);
  if (!root)
    return false;
  V3Cfg c = {0};
  const bool read = recur_join(file, s->dir, side, err) && recur_v3_sidecar(root, m, file, &c, err);
  json_free(root);
  if (!read || !recur_open_st(s, s->dir, name, err))
    return false;
  s->format = RECUR_FMT_V3, s->tag = V3_TAG;
  snprintf(s->version, sizeof s->version, "3");
  snprintf(s->ident[0], RECUR_NAME_MAX, "%.*s", RECUR_NAME_MAX - 1, name);
  snprintf(s->ident[1], RECUR_NAME_MAX, "%.*s", RECUR_NAME_MAX - 1, side);
  if (strlen(name) >= RECUR_NAME_MAX || strlen(side) >= RECUR_NAME_MAX)
    return osmos_fail(err, "%s: a file name past %d bytes", st_path, RECUR_NAME_MAX - 1);
  s->n_ident = 2;
  return recur_v3_map(s, m, &c, file, err);
}
