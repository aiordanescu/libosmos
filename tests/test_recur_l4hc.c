/* Loop4-HC v3.0's loader and fold (osmos/recur/spec.h, fold.h): a toy export accepted (mixers after their layers,
   Prompt-Split the format's, LoopCD's ref first and per-stream RMS); every key, tensor and shape it must refuse,
   refused by name (Talus's three among them); the fold's query offsets, slot biases (clamped as vllm_loop4hc clamps)
   and tanh'd gates exact; then the real FP32 and BF16 exports (OSMOS_TEST_RECUR, else ~/osmos-recur-adapters) */
#include <math.h>

#include "recur_adapters.h"
#include "recur_cases.h"

#define KEYS "\"version\":\"loop4-hc-v3.0-zero-lora\",\"base_model_id\":\"toy\",\"num_hidden_layers\":8,"            \
             "\"hidden_size\":16,\"hc_count\":2,\"num_experts\":8,\"core_start\":2,\"core_end\":6,"                  \
             "\"coda_lora_layers\":2,\"entry_rank\":4,\"mixer_rank\":4,\"query_dim\":64,\"max_trained_passes\":4,"  \
             "\"anchor_logit_init\":-1.1,\"lora_rank\":0,\"lora_alpha\":32.0,\"coda_lora_rank\":0,"                \
             "\"router_lora_rank\":0,\"router_lora_alpha\":16.0,\"per_pass_conditioning\":true,\"rms_eps\":1e-06"
#define SIDECAR "{" KEYS ",\"mixer_layers\":[3,5]}"

static const RecurModel *G; /* the toy model (recur_adapters.h's ta_geo) */

static void bridge(TaList *l, const char *p, bool entry)
{
  char n[96];
#define T(name, nd, a, b, c) (snprintf(n, sizeof n, "%s%s", p, name), ta_add(l, n, nd, a, b, c))
  T("q_proj", 3, 2, 16, 64), T("k_proj", 3, 2, 16, 64), T("q_pass_emb", 3, 3, 2, 64), T("q_rem_emb", 3, 3, 2, 64);
  T(entry ? "anchor_logit_bias" : "self_logit_bias", 1, 2, 0, 0), T("slot_bias", 2, 3, 2, 0);
  for (const char *const *g = entry ? (const char *const[]){"g_open", "g_mix", NULL} : (const char *const[]){"g_state", "gamma", NULL}; *g; g++)
  {
    char b[32];
    snprintf(b, sizeof b, "%s_base", *g), T(b, 2, 2, 16, 0);
    snprintf(b, sizeof b, "%s_pass", *g), T(b, 3, 3, 2, 16);
    snprintf(b, sizeof b, "%s_rem", *g), T(b, 3, 3, 2, 16);
  }
  if (entry)
    T("norm_s.weight", 2, 2, 16, 0), T("norm_a.weight", 2, 2, 16, 0), T("entry_a", 2, 4, 64, 0), T("entry_b", 2, 32, 4, 0);
  else
    T("norm.weight", 2, 2, 16, 0), T("mix_a", 2, 4, 32, 0), T("mix_b", 2, 32, 4, 0);
#undef T
}

static void base(TaList *l, bool bf16)
{
  l->n = 0;
  bridge(l, "workspace_entry.", true);
  bridge(l, "cross_pass_mixers.3.", false);
  bridge(l, "cross_pass_mixers.5.", false);
  for (int i = 0; bf16 && i < l->n; i++) /* the BF16 export: the biases F32, the rest BF16 */
    l->t[i].bf16 = !strstr(l->t[i].name, "logit_bias");
}

static RecurSpec *opened(const TaList *l, const char *sidecar)
{
  char err[OSMOS_ERR] = "";
  RecurSpec *a = recur_spec_open(ta_write(l, "l4", sidecar), G, err);
  if (!a)
    fprintf(stderr, "  refused: %s\n", err);
  TA_CHECK(a);
  return a;
}

static void refused(const char *what, const TaList *l, const char *sidecar, const char *says)
{
  char err[OSMOS_ERR] = "";
  RecurSpec *a = recur_spec_open(ta_write(l, "l4", sidecar), G, err);
  if (a || !strstr(err, says))
    fprintf(stderr, "  %s: %s (wanted \"%s\")\n", what, a ? "accepted" : err, says);
  TA_CHECK(!a && strstr(err, says));
  printf("  refused: %-36s %s\n", what, err);
}

static void refusals(void)
{
  TaList l, m;
  base(&l, false);
  m = l, ta_drop(&m, "workspace_entry.q_rem_emb");
  refused("a missing tensor", &m, SIDECAR, "workspace_entry.q_rem_emb: missing");
  m = l, ta_add(&m, "cross_pass_mixers.3.unexpected_bias", 1, 2, 0, 0);
  refused("an unexpected tensor", &m, SIDECAR, "cross_pass_mixers.3.unexpected_bias: not a tensor of Loop4-HC");
  m = l, ta_find(&m, "cross_pass_mixers.5.k_proj")->shape[2] = 32;
  refused("a misshapen tensor", &m, SIDECAR, "cross_pass_mixers.5.k_proj: [2, 16, 32], not [2, 16, 64]");
  refused("an unknown key", &l, "{" KEYS ",\"mixer_layers\":[3,5],\"zero_gates\":true}", "zero_gates: not a key");
  refused("another version", &l, "{\"version\":\"loop4-hc-v2\"}", "version: loop4-hc-v3.0-zero-lora");
  refused("a LoRA rank", &l, ta_replace(SIDECAR, "\"lora_rank\":0", "\"lora_rank\":16"), "lora_rank: an integer 0 .. 0");
  refused("query_dim 32", &l, ta_replace(SIDECAR, "\"query_dim\":64", "\"query_dim\":32"), "query_dim: an integer 64 .. 64");
  refused("rms_eps 1e-5", &l, ta_replace(SIDECAR, "\"rms_eps\":1e-06", "\"rms_eps\":1e-05"), "rms_eps 1e-05");
  refused("another hidden size", &l, ta_replace(SIDECAR, "\"hidden_size\":16", "\"hidden_size\":32"),
          "hidden_size: an integer 16 .. 16");
  refused("other experts", &l, ta_replace(SIDECAR, "\"num_experts\":8", "\"num_experts\":256"),
          "num_experts: an integer 8 .. 8");
  refused("a mixer past the core", &l, "{" KEYS ",\"mixer_layers\":[3,7]}", "mixer_layers: core layers ascending");
  refused("mixers not ascending", &l, "{" KEYS ",\"mixer_layers\":[5,3]}", "mixer_layers: core layers ascending");
  refused("no per-pass conditioning", &l,
          ta_replace(SIDECAR, "\"per_pass_conditioning\":true", "\"per_pass_conditioning\":false"),
          "per_pass_conditioning false");
  refused("a listed mixer's tensors absent", &l, "{" KEYS ",\"mixer_layers\":[3,4,5]}", "cross_pass_mixers.4.q_proj: missing");
  refused("duplicate JSON key", &l, "{" KEYS ",\"mixer_layers\":[3,5],\"lora_rank\":0}", "duplicate");
}

static void accepted_and_folds(void)
{
  TaList l;
  base(&l, true);
  RecurSpec *a = opened(&l, "{" KEYS ",\"mixer_layers\":[3,5],\"loop_cd_omega\":0.15}");
  TA_CHECK(a->format == RECUR_FMT_L4HC && a->n_bridges == 3 && a->n_lora == 0 && a->query == 64);
  TA_CHECK(a->bridge[0].kind == RECUR_ENTRY_HIST && a->bridge[0].layer == 2 && !a->bridge[0].after);
  TA_CHECK(a->bridge[1].kind == RECUR_MIXER_HIST && a->bridge[1].layer == 3 && a->bridge[1].after);
  TA_CHECK(a->bridge[2].layer == 5 && a->bridge[2].after && a->bridge[2].in == 32 && a->bridge[0].in == 64);
  TA_CHECK(a->slot_cap == 2 && a->trained == 4 && a->prompt_split_ok);
  TA_CHECK(a->cd.ref_first && a->cd.rms == RECUR_CD_RMS_STREAM && a->cd.omega == 0.15f);
  printf("  accepted: entry before 2, mixers after 3 and 5, query 64, slots 0 .. 2, Prompt-Split the format's\n");
  /* T 8 pass 7 (8 candidates): rows (min(6, 2), 0); the slot biases past the trained rows clamped to the last */
  char err[OSMOS_ERR] = "";
  RecurPassHost p;
  TA_CHECK(recur_fold_pass(a, 0, 8, 7, &p, err) && p.K == 8);
  float v[4096];
  TaTensor *b0 = ta_find(&l, "workspace_entry.anchor_logit_bias"), *sb = ta_find(&l, "workspace_entry.slot_bias");
  float bias0[2], slot[6];
  TA_CHECK(recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], b0->name), bias0, err));
  TA_CHECK(recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], sb->name), slot, err));
  for (uint32_t c = 0; c < 2; c++)
  {
    TA_CHECK(p.bias[c] == bias0[c]);
    for (uint32_t j = 1; j < 8; j++)
      TA_CHECK(p.bias[j * 2 + c] == slot[(j - 1 < 2 ? j - 1 : 2) * 2 + c]);
  }
  float qp[384], qr[384], gb[32], gp[96], gr[96];
  TA_CHECK(recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], "workspace_entry.q_pass_emb"), qp, err) &&
           recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], "workspace_entry.q_rem_emb"), qr, err));
  for (uint32_t i = 0; i < 128; i++)
    TA_CHECK(p.q_hor[i] == qp[2 * 128 + i] + qr[0 * 128 + i]);
  TA_CHECK(recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], "workspace_entry.g_open_base"), gb, err) &&
           recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], "workspace_entry.g_open_pass"), gp, err) &&
           recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], "workspace_entry.g_open_rem"), gr, err));
  for (uint32_t i = 0; i < 32; i++)
    TA_CHECK(p.g1[i] == (float)tanh((double)(gb[i] + gp[2 * 32 + i] + gr[0 * 32 + i])));
  recur_pass_host_free(&p);
  RecurBridgeHost w;
  TA_CHECK(recur_fold_bridge(a, 0, &w, err));
  TA_CHECK(recur_tensor_f32(a->file[0], gguf_tensor(a->file[0], "workspace_entry.norm_a.weight"), v, err));
  for (uint32_t i = 0; i < 32; i++)
    TA_CHECK(w.norm2[i] == 1.0f + v[i]); /* GroupedOnePlusRMSNorm's (1 + w) */
  recur_bridge_host_free(&w);
  recur_spec_close(a);
  printf("  folds: T 8 pass 7 - 8 candidates' biases, slots clamped to 2; q_pass + q_rem; tanh(base + pass + rem); 1 + w\n");
}

static void real(const char *rel)
{
  char path[2048], err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, "%s/%s", rc_real(), rel);
  if (access(path, R_OK))
  {
    printf("  %s skipped: not here\n", rel);
    return;
  }
  const Q4xGeometry q = rc_qwen4();
  Q4xRecurModel qm;
  q4x_recur_model(&q, &qm);
  RecurSpec *a = recur_spec_open(path, &qm.m, err);
  if (!a)
    fprintf(stderr, "  %s: %s\n", rel, err);
  TA_CHECK(a && a->file[0]->n_tensors == 76 && a->n_bridges == 5 && a->slot_cap == 2 && a->trained == 4);
  const int after[] = {15, 19, 23, 27};
  for (int b = 1; b < 5; b++)
    TA_CHECK(a->bridge[b].layer == after[b - 1] && a->bridge[b].after);
  for (int b = 0; b < a->n_bridges; b++)
  {
    RecurBridgeHost w;
    TA_CHECK(recur_fold_bridge(a, b, &w, err));
    recur_bridge_host_free(&w);
    for (int pass = 1; pass < 4; pass++)
    {
      RecurPassHost p;
      TA_CHECK(recur_fold_pass(a, b, 4, pass, &p, err) && p.K == (uint32_t)pass + 1);
      recur_pass_host_free(&p);
    }
  }
  printf("  %s: 76 tensors, entry + mixers after 15, 19, 23, 27, slots 0 .. 2, folded for T 4\n", rel);
  recur_spec_close(a);
}

int main(void)
{
  printf("[test_recur_l4hc] start\n");
  TA_CHECK(mkdtemp(ta_dir));
  const Q4xGeometry g = ta_geo();
  static Q4xRecurModel tm;
  q4x_recur_model(&g, &tm);
  G = &tm.m;
  accepted_and_folds();
  refusals();
  real("loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors");
  real("loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors");
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", ta_dir);
  TA_CHECK(system(cmd) == 0);
  printf("[test_recur_l4hc] ok\n");
  return 0;
}
