/* alesha-v3's loader and fold (osmos/recur/spec.h, fold.h): a toy adapter accepted and read as the reference's
   LoopNextConfig.from_dict reads it (forms, pass slots); every key, tensor and shape it must refuse, refused by name;
   the fold's moves exact (A and B transposed, the pass gate on B, Gated DeltaNet value heads tiled); then the real
   checkpoints (Titus's ckpt_best_alesha_v3, xupremix's ckpt_final; OSMOS_TEST_RECUR, else ~/osmos-recur-adapters),
   every tensor mapped, and Qwen4's shape against its GGUF (OSMOS_TEST_Q4X_GGUF) when there; Qwen3.8-Flash-Next's
   two (alesha-pro's and Jason Titus's ckpt_final; OSMOS_TEST_RECUR_Q38, else OSMOS_TEST_RECUR's qwen38/) and its
   shape against its GGUF (OSMOS_TEST_Q38_GGUF) */
#include <math.h>

#include "../src/q4x/q4x_geo.h"
#include "recur_adapters.h"
#include "recur_cases.h"

#define LC "\"mode\":\"gated_workspace\",\"core_start\":2,\"core_end\":6,\"num_passes\":3,\"max_passes\":4,"     \
           "\"hc_count\":2,\"hidden_size\":16,\"coda_lora_layers\":2,\"lora_alpha\":8.0,\"lora_rank\":2,"            \
           "\"router_lora_rank\":2,\"coda_lora_rank\":2,\"mixer_layers\":[3]"
#define SIDECAR "{\"version\":3,\"arch\":\"qwen4_exp\",\"loop_config\":{" LC "}}"

static const RecurModel *G; /* the toy model (recur_adapters.h's ta_geo) */

/* the toy model's adapter: the entry, a mixer before layer 3, LoRAs on each kind of site, core and coda */
static void base(TaList *l)
{
  l->n = 0;
  const char *g[] = {"g_state", "g_mix"};
  ta_add(l, "workspace_entry.norm_s.weight", 1, 32, 0, 0), ta_add(l, "workspace_entry.norm_a.weight", 1, 32, 0, 0);
  ta_add(l, "workspace_entry.entry_a", 2, 4, 64, 0), ta_add(l, "workspace_entry.entry_b", 2, 32, 4, 0);
  for (int k = 0; k < 2; k++)
  {
    char n[64];
    snprintf(n, sizeof n, "workspace_entry.%s_base", g[k]), ta_add(l, n, 1, 32, 0, 0);
    snprintf(n, sizeof n, "workspace_entry.%s_pass", g[k]), ta_add(l, n, 2, 3, 32, 0);
    snprintf(n, sizeof n, "workspace_entry.%s_rem", g[k]), ta_add(l, n, 2, 3, 32, 0);
  }
  ta_add(l, "core_steps.1.mixer.norm.weight", 1, 32, 0, 0);
  ta_add(l, "core_steps.1.mixer.mix_a", 2, 4, 32, 0), ta_add(l, "core_steps.1.mixer.mix_b", 2, 32, 4, 0);
  ta_add(l, "core_steps.1.mixer.gamma", 1, 32, 0, 0), ta_add(l, "core_steps.1.mixer.delta_kappa", 1, 32, 0, 0);
  for (const char *const *p = (const char *const[]){"gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem", NULL}; *p; p++)
  {
    char n[64];
    snprintf(n, sizeof n, "core_steps.1.mixer.%s", *p), ta_add(l, n, 2, 3, 32, 0);
  }
  const struct { const char *pfx; uint64_t in, out; bool core; } lora[] = {
      {"core_steps.0.layer.linear_attn.in_proj_qkv", 16, 32, true},
      {"core_steps.0.layer.linear_attn.out_proj", 16, 16, true},
      {"core_steps.0.layer.mlp.gate", 16, 8, true},
      {"core_steps.1.layer.self_attn.q_proj", 16, 32, true},
      {"coda.0.linear_attn.in_proj_z", 16, 16, false},
      {"coda.1.self_attn.k_proj", 16, 8, false},
  };
  for (size_t i = 0; i < sizeof lora / sizeof lora[0]; i++)
  {
    char n[128];
    snprintf(n, sizeof n, "%s.lora_a", lora[i].pfx), ta_add(l, n, 2, 2, lora[i].in, 0);
    snprintf(n, sizeof n, "%s.lora_b", lora[i].pfx), ta_add(l, n, 2, lora[i].out, 2, 0);
    if (lora[i].core)
    {
      snprintf(n, sizeof n, "%s.pass_delta", lora[i].pfx), ta_add(l, n, 2, 3, 2, 0);
      snprintf(n, sizeof n, "%s.rem_delta", lora[i].pfx), ta_add(l, n, 2, 3, 2, 0);
    }
  }
}

static RecurSpec *opened(const TaList *l, const char *sidecar)
{
  char err[OSMOS_ERR] = "";
  RecurSpec *a = recur_spec_open(ta_write(l, "v3", sidecar), G, err);
  if (!a)
    fprintf(stderr, "  refused: %s\n", err);
  TA_CHECK(a);
  return a;
}

static void refused(const char *what, const TaList *l, const char *sidecar, const char *says)
{
  char err[OSMOS_ERR] = "";
  RecurSpec *a = recur_spec_open(ta_write(l, "v3", sidecar), G, err);
  if (a || !strstr(err, says))
    fprintf(stderr, "  %s: %s (wanted \"%s\")\n", what, a ? "accepted" : err, says);
  TA_CHECK(!a && strstr(err, says));
  printf("  refused: %-40s %s\n", what, err);
}

static void refusals(void)
{
  TaList l;
  base(&l);
  refused("an unknown key", &l, "{\"version\":3,\"zero_gate\":true,\"loop_config\":{" LC "}}", "zero_gate: not a key");
  refused("an unknown loop_config key", &l, "{\"version\":3,\"loop_config\":{" LC ",\"foo\":1}}", "loop_config.foo: not a key");
  refused("mixer_source layer_tap", &l, "{\"version\":3,\"loop_config\":{" LC ",\"mixer_source\":\"layer_tap\"}}", "mixer_source: layer_tap");
  refused("another mode", &l, ta_replace(SIDECAR, "\"mode\":\"gated_workspace\"", "\"mode\":\"x\""), "mode: x");
  refused("loop_cd_rms_match false", &l, "{\"version\":3,\"loop_config\":{" LC ",\"loop_cd_rms_match\":false}}", "loop_cd_rms_match false");
  refused("per_pass_conditioning false", &l, "{\"version\":3,\"loop_config\":{" LC ",\"per_pass_conditioning\":false}}", "per_pass_conditioning false");
  refused("version 2", &l, "{\"version\":2,\"loop_config\":{" LC "}}", "version: not one this build knows");
  refused("another arch", &l, "{\"version\":3,\"arch\":\"deepseek4\",\"loop_config\":{" LC "}}", "arch: qwen4_exp");
  refused("another hidden size", &l, ta_replace(SIDECAR, "\"hidden_size\":16", "\"hidden_size\":32"), "hidden_size 32");
  refused("a core holding the Engram", &l, ta_fmt("{\"version\":3,\"loop_config\":{%s}}",
          "\"core_start\":1,\"core_end\":6,\"max_passes\":4,\"mixer_layers\":[3]"), "the Engram");
  refused("num_tensors not the file's", &l, "{\"version\":3,\"num_tensors\":99,\"loop_config\":{" LC "}}", "num_tensors 99");
  refused("max_passes not the rows'", &l, ta_replace(SIDECAR, "\"max_passes\":4", "\"max_passes\":5"), "max_passes 5");
  refused("lora_rank not the tensors'", &l, ta_replace(SIDECAR, "\"lora_rank\":2", "\"lora_rank\":4"),
          "the sidecar's lora_rank 4");
  refused("router rank 0 with routers", &l, ta_replace(SIDECAR, "\"router_lora_rank\":2", "\"router_lora_rank\":0"),
          "router_lora_rank 0");
  refused("mixer_rank not the tensors'", &l, "{\"version\":3,\"loop_config\":{" LC ",\"mixer_rank\":8}}", "mixer_rank 8");
  refused("mixer_layers missing a mixer", &l, ta_replace(SIDECAR, "\"mixer_layers\":[3]", "\"mixer_layers\":[4]"),
          "does not list layer 3");
  refused("a v3 mixer every step, one missing", &l, ta_fmt("{\"version\":3,\"loop_config\":{%s}}",
          "\"core_start\":2,\"core_end\":6,\"max_passes\":4,\"coda_lora_layers\":2"), "core_steps.0.mixer.*: missing");
  TaList m = l;
  ta_drop(&m, "workspace_entry.g_mix_rem");
  refused("an entry part missing", &m, SIDECAR, "workspace_entry.g_mix_rem: missing");
  m = l, ta_add(&m, "core_steps.0.layer.linear_attn.in_proj_qkv.bias", 1, 32, 0, 0);
  refused("an unexpected tensor", &m, SIDECAR, "in_proj_qkv.bias: not a tensor of alesha-v3");
  m = l, ta_add(&m, "core_steps.4.mixer.gamma", 1, 32, 0, 0);
  refused("a core step past the core", &m, SIDECAR, "core_steps.4.mixer.gamma: not a core step");
  m = l, ta_add(&m, "core_steps.01.mixer.gamma", 1, 32, 0, 0);
  refused("an index with a leading zero", &m, SIDECAR, "core_steps.01.mixer.gamma: not a core step");
  m = l, ta_find(&m, "core_steps.0.layer.linear_attn.in_proj_qkv.lora_b")->shape[0] = 31;
  refused("a misshapen lora_b", &m, SIDECAR, "in_proj_qkv.lora_b: [31, 2], not");
  m = l, ta_add(&m, "core_steps.0.layer.self_attn.v_proj.lora_a", 2, 2, 16, 0);
  ta_add(&m, "core_steps.0.layer.self_attn.v_proj.lora_b", 2, 8, 2, 0);
  refused("an attention LoRA on a DeltaNet layer", &m, SIDECAR, "no attn.v there");
  m = l, ta_drop(&m, "core_steps.0.layer.mlp.gate.lora_b");
  refused("lora_a without lora_b", &m, SIDECAR, "its lora_b is missing");
  m = l, ta_add(&m, "coda.0.linear_attn.in_proj_z.pass_delta", 2, 3, 2, 0);
  refused("a coda pass gate", &m, SIDECAR, "coda.0.linear_attn.in_proj_z.pass_delta: not a tensor");
  m = l, ta_find(&m, "core_steps.0.layer.mlp.gate.lora_a")->shape[0] = 3;
  refused("a LoRA rank not a power of two", &m, SIDECAR, "rank 3");
  /* invalid core_start / core_end values must be refused, never silently accepted via inverted have || ... */
  refused("negative core_start", &l,
          "{\"version\":3,\"loop_config\":{\"core_start\":-1,\"core_end\":4,\"num_passes\":3,\"entry_rank\":2,"
          "\"mixer_rank\":2,\"lora_rank\":2,\"coda_lora_rank\":2,\"lora_alpha\":8.0,\"coda_lora_layers\":2,"
          "\"mixer_layers\":[3],\"hc_count\":2,\"hidden_size\":16}}",
          "core_start");
  refused("out-of-range core_end", &l,
          "{\"version\":3,\"loop_config\":{\"core_start\":2,\"core_end\":999,\"num_passes\":3,\"entry_rank\":2,"
          "\"mixer_rank\":2,\"lora_rank\":2,\"coda_lora_rank\":2,\"lora_alpha\":8.0,\"coda_lora_layers\":2,"
          "\"mixer_layers\":[3],\"hc_count\":2,\"hidden_size\":16}}",
          "core_end");
  refused("duplicate JSON key", &l, "{\"version\":3,\"version\":3,\"loop_config\":{" LC "}}", "duplicate");
  { /* Q4x repeatable() refuses a 1-layer core (matching DS4: end - start < 2) */
    char rerr[OSMOS_ERR] = "";
    TA_CHECK(!G->repeatable(G->fam, 4, 5, rerr) && strstr(rerr, "1-layer"));
  }
}

/* the toy adapter accepted, its forms and slots the reference's */
static void accepted(void)
{
  TaList l;
  base(&l);
  ta_add(&l, "dflash_bridges.0.proj", 2, 4, 4, 0);
  RecurSpec *a = opened(&l, SIDECAR);
  TA_CHECK(a->n_bridges == 2 && a->bridge[0].kind == RECUR_ENTRY_GATED && a->bridge[0].layer == 2);
  TA_CHECK(a->bridge[1].kind == RECUR_MIXER_GATED && a->bridge[1].layer == 3 && !a->bridge[1].after);
  TA_CHECK(a->n_lora == 6 && a->n_unused == 1 && a->trained == 3 && a->slot_cap == 2);
  TA_CHECK(!a->bridge[0].s_hat_rms && !a->bridge[0].delta_rms && a->bridge[0].tanh_g1 && !a->bridge[0].tanh_g2);
  TA_CHECK(!a->bridge[1].tanh_g1 && !a->bridge[1].tanh_g2);
  TA_CHECK(a->cd.omega == 0.0f && !a->cd.ref_first && a->cd.rms == RECUR_CD_RMS_GLOBAL && !a->cd.thinking_only);
  TA_CHECK(a->lora[0].scale == 4.0f && !a->lora[0].coda && a->lora[4].coda && a->lora[4].layer == 6);
  recur_spec_close(a);
  printf("  accepted: entry + mixer before 3, 6 LoRAs, 1 named unused, v3 forms by default, slots 0 .. 2\n");
  /* Titus's forms; the slot cap as from_dict finds it */
  a = opened(&l, "{\"version\":3,\"loop_config\":{" LC ",\"s_hat_mode\":\"rms_match\",\"delta_rms_match\":true,"
                 "\"loop_cd_rms_mode\":\"per_stream\",\"loop_cd_ref\":\"first\",\"loop_cd_omega\":0.15,"
                 "\"loop_cd_thinking\":true,\"max_trained_passes\":2}}");
  TA_CHECK(a->bridge[0].s_hat_rms && a->bridge[0].delta_rms && a->bridge[0].tanh_g2 && a->bridge[1].tanh_g1);
  TA_CHECK(a->cd.ref_first && a->cd.rms == RECUR_CD_RMS_STREAM && a->cd.thinking_only && a->slot_cap == 0);
  recur_spec_close(a);
  const struct { const char *side; int cap; } caps[] = {
      {"{\"version\":3,\"T_max\":9,\"loop_config\":{" LC "}}", 2},
      {"{\"version\":3,\"loop_config\":{" LC ",\"T_max\":3}}", 1},
      {"{\"version\":3,\"loop_config\":{" LC ",\"t_max\":null}}", 2},
      {"{\"version\":3,\"T_max\":null,\"loop_config\":{" LC ",\"T_max\":2}}", 2}, /* the top level's null wins */
      {"{\"version\":3," LC "}", 2},                                            /* no loop_config: one level */
  };
  for (size_t i = 0; i < sizeof caps / sizeof caps[0]; i++)
  {
    a = opened(&l, caps[i].side);
    TA_CHECK(a->slot_cap == caps[i].cap);
    recur_spec_close(a);
  }
  printf("  forms read (Titus's), slot caps: max_trained_passes, T_max (the top level first, null none), t_max\n");
}

/* the GGUF row of the checkpoint's (grouped) value head v: llama.cpp's reorder, independently */
static uint32_t tiled_head(uint32_t v, uint32_t kh, uint32_t vh)
{
  const uint32_t r = v % (vh / kh), k = v / (vh / kh);
  return r * kh + k;
}

static void folds(void)
{
  TaList l;
  base(&l);
  ta_find(&l, "coda.1.self_attn.k_proj.lora_b")->zero = 1;
  ta_find(&l, "core_steps.0.layer.linear_attn.out_proj.lora_a")->bf16 = 1;
  RecurSpec *a = opened(&l, SIDECAR);
  char err[OSMOS_ERR] = "";
  const int qkv = 0, out = 1, coda_z = 4, coda_k = 5;
  /* qkv, T 3 pass 2: rows (1, 0); B's V block (rows 16 .. 31) tiled, the q and k rows kept */
  RecurLoraHost h;
  bool zero = true;
  TA_CHECK(recur_fold_lora(a, qkv, G, 3, 2, &h, &zero, err) && !zero && h.in == 16 && h.out == 32 && h.rank == 2);
  const int kA = (int)(ta_find(&l, "core_steps.0.layer.linear_attn.in_proj_qkv.lora_a") - l.t);
  const int kB = kA + 1, kP = kA + 2, kR = kA + 3;
  for (uint32_t r = 0; r < 2; r++)
  {
    const float gate = 1.0f + ta_value(kP, 1 * 2 + r) + ta_value(kR, 0 * 2 + r);
    for (uint32_t i = 0; i < 16; i++)
      TA_CHECK(h.a[i * 2 + r] == ta_value(kA, r * 16 + i));
    for (uint32_t o = 0; o < 32; o++)
    {
      const uint32_t to = o < 16 ? o : 16 + tiled_head((o - 16) / 4, 2, 4) * 4 + (o - 16) % 4;
      TA_CHECK(h.b[r * 32 + to] == ta_value(kB, o * 2 + r) * gate);
    }
  }
  recur_lora_host_free(&h);
  /* out_proj: A's value-head inputs tiled (its BF16 widened), B as is */
  TA_CHECK(recur_fold_lora(a, out, G, 3, 1, &h, &zero, err) && !zero);
  const int oA = (int)(ta_find(&l, "core_steps.0.layer.linear_attn.out_proj.lora_a") - l.t);
  for (uint32_t r = 0; r < 2; r++)
    for (uint32_t i = 0; i < 16; i++)
    {
      float want = ta_value(oA, r * 16 + i);
      uint32_t bits;
      memcpy(&bits, &want, 4), bits &= 0xffff0000u, memcpy(&want, &bits, 4);
      TA_CHECK(h.a[(tiled_head(i / 4, 2, 4) * 4 + i % 4) * 2 + r] == want);
    }
  recur_lora_host_free(&h);
  /* a coda LoRA: no gate, its pass 0 only; an all-zero B: nothing */
  TA_CHECK(recur_fold_lora(a, coda_z, G, 0, 0, &h, &zero, err) && !zero);
  const int zB = (int)(ta_find(&l, "coda.0.linear_attn.in_proj_z.lora_b") - l.t);
  for (uint32_t o = 0; o < 16; o++)
    TA_CHECK(h.b[1 * 16 + tiled_head(o / 4, 2, 4) * 4 + o % 4] == ta_value(zB, o * 2 + 1));
  recur_lora_host_free(&h);
  TA_CHECK(recur_fold_lora(a, coda_k, G, 0, 0, &h, &zero, err) && zero && !h.a && !h.b);
  TA_CHECK(!recur_fold_lora(a, coda_z, G, 3, 1, &h, &zero, err) && !recur_fold_lora(a, qkv, G, 3, 3, &h, &zero, err));
  /* the entry's gates, T 4 pass 1: rows (0, min(2, cap 2)); g_state through tanh, g_mix not (v3) */
  RecurPassHost p;
  TA_CHECK(recur_fold_pass(a, 0, 4, 1, &p, err));
  for (uint32_t i = 0; i < 32; i++)
  {
    const float gs = ta_value(4, i) + ta_value(5, 0 * 32 + i) + ta_value(6, 2 * 32 + i);
    const float gm = ta_value(7, i) + ta_value(8, 0 * 32 + i) + ta_value(9, 2 * 32 + i);
    TA_CHECK(p.g1[i] == (float)tanh((double)gs) && p.g2[i] == gm);
  }
  recur_pass_host_free(&p);
  TA_CHECK(!recur_fold_pass(a, 0, 4, 4, &p, err) && !recur_fold_pass(a, 0, 9, 1, &p, err));
  /* the weights: A [in][rank], B [rank][hc d] */
  RecurBridgeHost w;
  TA_CHECK(recur_fold_bridge(a, 1, &w, err));
  const int mA = (int)(ta_find(&l, "core_steps.1.mixer.mix_a") - l.t), mB = mA + 1;
  for (uint32_t r = 0; r < 4; r++)
    for (uint32_t i = 0; i < 32; i++)
      TA_CHECK(w.a[i * 4 + r] == ta_value(mA, r * 32 + i) && w.b[r * 32 + i] == ta_value(mB, i * 4 + r));
  recur_bridge_host_free(&w);
  recur_spec_close(a);
  /* Qwen4's: GGUF head g holds the checkpoint's (g % 16) 2 + g / 16, every head once */
  bool seen[32] = {false};
  for (uint32_t v = 0; v < 32; v++)
  {
    const uint32_t t = recur_vhead_tiled(v, 16, 32);
    TA_CHECK(t < 32 && !seen[t] && (t % 16) * 2 + t / 16 == v);
    seen[t] = true;
  }
  /* zero divisors (k_heads == 0 or v_heads < k_heads) must return v safely instead of SIGFPE */
  TA_CHECK(recur_vhead_tiled(5, 0, 32) == 5 && recur_vhead_tiled(5, 32, 16) == 5);
  printf("  folds: A, B transposed; the pass gate on B; value heads tiled (qkv's V, z, out's inputs); BF16 widened;\n"
         "         a coda LoRA ungated; an all-zero B skipped; gates (base + pass) + rem, tanh by form\n");
}

/* a real checkpoint under root, against model q: every tensor mapped (unused of them named unused: Flash-Next's
   dflash_bridges.*), the counts Talus's load lines give, every LoRA folded */
static void real_of(const char *root, Q4xGeometry q, const char *rel, int bridges, int loras, int unused, int cap,
                    int trained, int T, int zeros)
{
  char path[2048], err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, "%s/%s", root, rel);
  if (access(path, R_OK))
  {
    printf("  %s skipped: not here\n", rel);
    return;
  }
  Q4xRecurModel qm;
  q4x_recur_model(&q, &qm);
  RecurSpec *a = recur_spec_open(path, &qm.m, err);
  if (!a)
    fprintf(stderr, "  %s: %s\n", rel, err);
  TA_CHECK(a && a->n_bridges == bridges && a->n_lora == loras && a->n_unused == unused && a->slot_cap == cap &&
           a->trained == trained);
  int z = 0;
  for (int k = 0; k < a->n_lora; k++)
    for (int pass = a->lora[k].coda ? 0 : 1; pass < (a->lora[k].coda ? 1 : T); pass++)
    {
      RecurLoraHost h;
      bool zero = false;
      TA_CHECK(recur_fold_lora(a, k, &qm.m, a->lora[k].coda ? 0 : T, pass, &h, &zero, err));
      z += zero;
      recur_lora_host_free(&h);
    }
  for (int b = 0; b < a->n_bridges; b++)
    for (int pass = 1; pass < T; pass++)
    {
      RecurPassHost p;
      TA_CHECK(recur_fold_pass(a, b, T, pass, &p, err));
      recur_pass_host_free(&p);
    }
  TA_CHECK(z == zeros);
  printf("  %s: %zu tensors, %d bridges (mixers before", rel, a->file[0]->n_tensors, a->n_bridges);
  for (int b = 1; b < a->n_bridges && b < 6; b++)
    printf(" %d", a->bridge[b].layer);
  printf("%s), %d LoRAs, %d unused (dflash_bridges.*), slots 0 .. %d; T %d: %d all-zero LoRAs skipped\n",
         a->n_bridges > 6 ? " ..." : "", a->n_lora, a->n_unused, a->slot_cap, T, z);
  recur_spec_close(a);
}

static void real(const char *rel, int bridges, int loras, int cap, int trained, int T, int zeros)
{
  real_of(rc_real(), rc_qwen4(), rel, bridges, loras, 0, cap, trained, T, zeros);
}

/* the tests' shape of a model (q) is its GGUF's (env: its first shard) */
static void gguf_shape(const char *who, const char *env, Q4xGeometry q)
{
  const char *p = getenv(env);
  if (!p)
    return (void)printf("  %s's shape against its GGUF skipped: %s not set\n", who, env);
  char err[OSMOS_ERR] = "";
  Gguf *m = gguf_header(p, err);
  Q4xGeometry g;
  memset(&g, 0, sizeof g);
  TA_CHECK(m && q4x_geometry(m, &g, err));
  TA_CHECK(g.n_layers == q.n_layers && g.n_embd == q.n_embd && g.hc == q.hc && g.n_heads == q.n_heads &&
           g.n_kv_heads == q.n_kv_heads && g.head_dim == q.head_dim && g.ssm_state == q.ssm_state &&
           g.ssm_groups == q.ssm_groups && g.ssm_v_heads == q.ssm_v_heads && g.ssm_inner == q.ssm_inner &&
           g.n_experts == q.n_experts && g.ff_shexp == q.ff_shexp && g.ple_layer == q.ple_layer);
  for (int l = 0; l < g.n_layers; l++)
    TA_CHECK(g.recurrent[l] == q.recurrent[l]);
  Q4xRecurModel mg, mq;
  q4x_recur_model(&g, &mg), q4x_recur_model(&q, &mq);
  for (int s = 0; s < Q4X_SITES; s++)
    TA_CHECK(mg.site[s].in == mq.site[s].in && mg.site[s].out == mq.site[s].out && mg.site[s].perm_w == mq.site[s].perm_w);
  gguf_destroy(m);
  printf("  %s's shape (the tests') is its GGUF's: %s\n", who, p);
}

int main(void)
{
  printf("[test_recur_v3] start\n");
  TA_CHECK(mkdtemp(ta_dir));
  const Q4xGeometry g = ta_geo();
  static Q4xRecurModel tm;
  q4x_recur_model(&g, &tm);
  G = &tm.m;
  accepted();
  refusals();
  folds();
  real("titus/ckpt_best_alesha_v3.safetensors", 5, 202, 1, 3, 3, 342);
  real("xupremix/ckpt_final.safetensors", 17, 210, 6, 4, 2, 0);
  /* Qwen3.8-Flash-Next's (alesha-pro's, and Jason Titus's merged from it): 863 tensors, the 9 dflash_bridges.* unused */
  real_of(rc_real_q38(), rc_qwen38(), "alesha/ckpt_final.safetensors", 17, 210, 9, 6, 4, 2, 0);
  real_of(rc_real_q38(), rc_qwen38(), "titus/ckpt_final.safetensors", 17, 210, 9, 6, 2, 2, 0);
  gguf_shape("Qwen4", "OSMOS_TEST_Q4X_GGUF", rc_qwen4());
  gguf_shape("Qwen3.8-Flash-Next", "OSMOS_TEST_Q38_GGUF", rc_qwen38());
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", ta_dir);
  TA_CHECK(system(cmd) == 0);
  printf("[test_recur_v3] ok\n");
  return 0;
}
