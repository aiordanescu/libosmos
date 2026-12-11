/* Qwen4-35B-A3B's DFlash2 drafter as llama.cpp's converter writes it (osmos/q4x/dflash_llama.h): unsloth's
   MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf (unsloth/Qwen4-35B-A3B-GGUF @3260a77d, architecture dflash, RadixArk's
   checkpoint 162f0a55) read against the Qwen4 target's shape (2048 wide, 248320 tokens, 40 layers) - 5 layers, 16 / 2
   heads of 128, ff 6144, a block of 8, window 2048, conv group 16, a rank-256 selector of 16 candidates, mask token
   248077, causal, the taps the checkpoint's 19 .. 35 (the file's inputs of 20 .. 36), the streams' mean (no
   target_feature: llama.cpp's) - every tensor given its role; then the file edited in memory, each refusal's cause
   named; a feature given (a pack's drafter_feature) applied where the file records none, refused against one it
   states. gufo-org's Q4_K_M (target_feature hc_mixed) and unsloth's Q4_K_M: their selector codebooks Q4_K, refused by
   name. OSMOS_TEST_QWEN4_DFLASH2 (the Q8_0), OSMOS_TEST_QWEN4_DFLASH2_Q4KM, OSMOS_TEST_QWEN4_DFLASH2_GUFO: the files,
   else ~/Models/qwen4-35b-a3b/MTP/ and ~/Models/qwen4-35b-a3b/DFlash2/. OSMOS_TEST_QWEN4_TARGET: the target's first
   shard, its shape checked against the one used here. each skipped without */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"
#include "osmos/q4x/dflash_llama.h"

#define DRAFT "%s/Models/qwen4-35b-a3b/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
#define DRAFT_Q4KM "%s/Models/qwen4-35b-a3b/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
#define GUFO "%s/Models/qwen4-35b-a3b/DFlash2/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
#define T_F32 0
#define T_Q4_K 12
#define T_BF16 30

static Gguf *draft;
static const Q4xDflashTarget qwen4 = {2048, 248320, 40, 0, false};
static int given = Q4X_DF_FEATURE_FILE; /* the feature a pack gives (osmos.json's drafter_feature), or the file's */

static GgufKv *kv(const char *key)
{
  GgufKv *k = (GgufKv *)gguf_kv(draft, key);
  assert(k);
  return k;
}

static GgufTensor *tensor(const char *name)
{
  GgufTensor *t = (GgufTensor *)gguf_tensor(draft, name);
  assert(t);
  return t;
}

static void refused_for(const Q4xDflashTarget *t, const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_llama_create_for(draft, t, given, err);
  if (d || !strstr(err, needle))
  {
    printf("  %s: %s (err \"%s\", wanted \"%s\")\n", what, d ? "ACCEPTED" : "wrong reason", err, needle);
    exit(1);
  }
  printf("    %-48s -> %s\n", what, err);
}

static void refused(const char *what, const char *needle) { refused_for(&qwen4, what, needle); }

static Q4xDflash *accepted(void)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_llama_create_for(draft, &qwen4, given, err);
  if (!d)
    printf("  refused: %s\n", err), exit(1);
  return d;
}

/* a scalar key set to v, refused for it, then back */
static void key(const char *name, uint64_t v, const char *needle)
{
  GgufKv *k = kv(name);
  const uint64_t old = k->v.u;
  k->v.u = v;
  refused(name, needle);
  k->v.u = old;
  q4x_dflash_destroy(accepted());
}

static void real_key(const char *name, double v, const char *needle)
{
  GgufKv *k = kv(name);
  const double old = k->v.f;
  k->v.f = v;
  refused(name, needle);
  k->v.f = old;
  q4x_dflash_destroy(accepted());
}

static Gguf *open_file(const char *env, const char *fmt, const char *home, const char *what)
{
  char path[512], err[OSMOS_ERR] = "";
  const char *p = getenv(env);
  if (!p || !*p)
    snprintf(path, sizeof path, fmt, home), p = path;
  osmos_clear(err);
  Gguf *g = gguf_create(p, err);
  if (!g)
    printf("  %s: not on this machine, skipped (%s)\n", what, err);
  return g;
}

/* the target's own shape (its header alone: no weights read) - the one the drafter is checked against here */
static void target_shape(void)
{
  const char *p = getenv("OSMOS_TEST_QWEN4_TARGET");
  char err[OSMOS_ERR] = "";
  Gguf *t = p && *p ? gguf_header(p, err) : NULL;
  if (!t)
  {
    printf("  the Qwen4 target: not given (OSMOS_TEST_QWEN4_TARGET), its shape taken as 2048 / 248320 / 40\n");
    return;
  }
  const GgufKv *w = gguf_kv(t, "qwen4exp.embedding_length"), *l = gguf_kv(t, "qwen4exp.block_count");
  const GgufKv *mtp = gguf_kv(t, "qwen4exp.nextn_predict_layers"); /* (its MTP head a block past the layers) */
  const GgufTensor *e = gguf_tensor(t, "token_embd.weight");
  assert(w && l && e && e->n_dims == 2);
  const uint64_t layers = l->v.u - (mtp ? mtp->v.u : 0);
  printf("  the Qwen4 target: %llu wide, %llu tokens, %llu layers\n", (unsigned long long)w->v.u,
         (unsigned long long)e->dims[1], (unsigned long long)layers);
  assert(w->v.u == (uint64_t)qwen4.n_embd && e->dims[1] == (uint64_t)qwen4.n_vocab && layers == (uint64_t)qwen4.n_layers);
  gguf_destroy(t);
}

/* a Q4_K_M file: its geometry read, its codebooks Q4_K refused by name (the selector reads Q8_0 rows) */
static void q4km(Gguf *g, const char *what)
{
  char err[OSMOS_ERR] = "";
  if (!g)
    return;
  assert(q4x_dflash_llama_is(g));
  osmos_clear(err);
  assert(!q4x_dflash_llama_create_for(g, &qwen4, Q4X_DF_FEATURE_FILE, err));
  if (!strstr(err, "selector_predecessor.weight") || !strstr(err, "Q8_0"))
    printf("  %s: wrong reason (%s)\n", what, err), exit(1);
  printf("  %s: %s\n", what, err);
  gguf_destroy(g);
}

int main(void)
{
  printf("[test_q4x_dflash_llama] start\n");
  char err[OSMOS_ERR] = "";
  const char *home = getenv("HOME") ? getenv("HOME") : "";
  osmos_clear(err);
  assert(!q4x_dflash_llama_create_for(NULL, &qwen4, Q4X_DF_FEATURE_FILE, err) && err[0]);
  assert(!q4x_dflash_llama_create(NULL, NULL, Q4X_DF_FEATURE_FILE, err));
  assert(!q4x_dflash_llama_is(NULL));
  target_shape();
  q4km(open_file("OSMOS_TEST_QWEN4_DFLASH2_Q4KM", DRAFT_Q4KM, home, "unsloth's Q4_K_M"), "unsloth's Q4_K_M");
  q4km(open_file("OSMOS_TEST_QWEN4_DFLASH2_GUFO", GUFO, home, "gufo-org's Q4_K_M"), "gufo-org's Q4_K_M");
  if (!(draft = open_file("OSMOS_TEST_QWEN4_DFLASH2", DRAFT, home, "unsloth's Q8_0")))
  {
    printf("[test_q4x_dflash_llama] ok\n");
    return 0;
  }

  assert(q4x_dflash_llama_is(draft));
  Q4xDflash *d = accepted();
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2048 && g->n_heads == 16 && g->n_kv_heads == 2 && g->head_dim == 128);
  assert(g->ff == 6144 && g->n_vocab == 248320 && g->valid_vocab == 248320 && g->window == 2048 && g->block == 8);
  assert(g->mask_token == 248077 && g->conv_group == 16 && g->sel_rank == 256 && g->sel_top_k == 16);
  assert(g->n_taps == 5 && g->taps[0] == 19 && g->taps[1] == 23 && g->taps[2] == 27 && g->taps[3] == 31 && g->taps[4] == 35);
  assert(g->causal && g->feature == Q4X_DF_FEATURE_MEAN && !g->final_tap);
  assert(g->sel_hidden && !g->from_anchor && !g->confidence && g->softcap == 0.0f && !g->softcap_after);
  assert(g->eps > 0 && g->eps < 1e-5f && g->rope_base == 10000000.0f);
  /* every role filled, each from the tensor llama.cpp names it */
  assert(d->fc == gguf_tensor(draft, "fc.weight") && d->hidden_norm == gguf_tensor(draft, "enc.output_norm.weight"));
  assert(d->output_norm == gguf_tensor(draft, "output_norm.weight"));
  assert(d->sel_proj == gguf_tensor(draft, "selector_hidden.weight"));
  assert(d->sel_pred == gguf_tensor(draft, "selector_predecessor.weight"));
  assert(d->sel_succ == gguf_tensor(draft, "selector_successor.weight") && !d->conf_proj && !d->conf_bias);
  for (int l = 0; l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &d->layer[l];
    char name[64];
    snprintf(name, sizeof name, "blk.%d.attn_conv_base", l);
    assert(L->attn_conv == gguf_tensor(draft, name));
    snprintf(name, sizeof name, "blk.%d.ffn_conv_base", l);
    assert(L->ffn_conv == gguf_tensor(draft, name));
    assert(L->attn_norm && L->q && L->k && L->v && L->out && L->q_norm && L->k_norm && L->ffn_norm && L->gate &&
           L->up && L->down && L->attn_conv_proj && L->ffn_conv_proj);
  }
  q4x_dflash_destroy(d);
  printf("  DFlash2 (llama.cpp's): 5 layers, 16 / 2 heads of 128, ff 6144, a block of 8, window 2048, taps 19 .. 35, "
         "causal, the streams' mean; 81 tensors each a role\n");

  /* the other reader (DSpark's, architecture dflash) refuses it as before: its keys are not DSpark's */
  osmos_clear(err);
  assert(!q4x_dflash_create_for(draft, &qwen4, err) && strstr(err, "dflash."));
  printf("  q4x_dflash_create_for (DSpark's reading of architecture dflash) still refuses it: %s\n", err);

  printf("  its keys, each past its kernels or another model's:\n");
  key("dflash.embedding_length", 2560, "the target's");
  key("dflash.attention.key_length", 64, "head dim");
  key("dflash.attention.head_count_kv", 3, "multiple");
  key("dflash.rope.dimension_count", 64, "the head dim");
  key("dflash.conv_kernel_size", 3, "taps");
  key("dflash.conv_group_size", 7, "divide");
  key("dflash.selector_rank", 200, "multiple of 32");
  key("dflash.selector_top_k", 17, "candidates");
  key("dflash.block_size", 9, "block");
  key("tokenizer.ggml.mask_token_id", 248320, "vocabulary");
  key("dflash.attention.sliding_window", Q4X_DFLASH_WINDOW_MAX + 1, "window");
  key("dflash.attention.sliding_window", 4, "below the block");
  key("dflash.block_count", Q4X_DFLASH_MAX_LAYERS + 1, "layers");
  key("dflash.block_count", 4, "not one a layer"); /* (the window pattern's five flags: a layer each) */
  real_key("dflash.logit_scale", 2.0, "not 1");
  GgufKv *pat = kv("dflash.attention.sliding_window_pattern");
  uint8_t *swa = pat->v.items;
  swa[2] = 0, refused("a layer not sliding", "not sliding"), swa[2] = 1;
  GgufKv *taps = kv("dflash.target_layers");
  int32_t *tl = (int32_t *)taps->v.items, t4 = tl[4], t1 = tl[1], t0 = tl[0];
  assert(taps->item == GGUF_INT32 || taps->item == GGUF_UINT32);
  tl[4] = 41, refused("a tap past the target's layers", "tap"), tl[4] = t4;
  tl[1] = 2, refused("taps out of order", "tap"), tl[1] = t1;
  tl[0] = 0, refused("a tap at the embedding", "tap"), tl[0] = t0;
  char *arch = kv("general.architecture")->v.s, a0 = arch[0];
  arch[0] = 'x', refused("another architecture", "architecture"), arch[0] = a0;

  /* causal false (a bool key): accepted, both ways */
  GgufKv *causal = kv("dflash.attention.causal");
  causal->v.u = 0;
  d = accepted(), assert(!d->geo.causal), q4x_dflash_destroy(d);
  causal->v.u = 1;
  /* target_feature (gufo-org's key; unsloth's file has none): general.name's slot renamed to it in memory */
  GgufKv *nm = kv("general.name");
  char *nk = nm->key, *nv = nm->v.s;
  nm->key = (char *)"dflash.target_feature", nm->v.s = (char *)"hc_mixed";
  d = accepted(), assert(d->geo.feature == Q4X_DF_FEATURE_HC_MIXED), q4x_dflash_destroy(d);
  nm->v.s = (char *)"stream_mean";
  d = accepted(), assert(d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d);
  nm->v.s = (char *)"mean", refused("target_feature mean (gufo's word: stream_mean)", "stream_mean or hc_mixed");
  nm->v.s = (char *)"hc_mixed", tl[4] = 40;
  refused("hc_mixed at the last layer", "no layer after it"), tl[4] = t4;
  /* a feature given (a pack's drafter_feature) against a file that states one: the same kept, another refused */
  given = Q4X_DF_FEATURE_HC_MIXED;
  d = accepted(), assert(d->geo.feature == Q4X_DF_FEATURE_HC_MIXED), q4x_dflash_destroy(d);
  given = Q4X_DF_FEATURE_MEAN, refused("hc_mixed in the file, mean given", "the drafter's feature given is mean");
  nm->v.s = (char *)"stream_mean";
  d = accepted(), assert(d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d);
  given = Q4X_DF_FEATURE_HC_MIXED;
  refused("stream_mean in the file, hc_mixed given", "the drafter's feature given is hc_mixed");
  nm->key = nk, nm->v.s = nv;
  /* the file as published (no target_feature): the feature given applied, absent the streams' mean */
  given = Q4X_DF_FEATURE_HC_MIXED;
  d = accepted(), assert(d->geo.feature == Q4X_DF_FEATURE_HC_MIXED && d->geo.causal), q4x_dflash_destroy(d);
  tl[4] = 40, refused("hc_mixed given, a tap at the last layer", "no layer after it"), tl[4] = t4;
  given = Q4X_DF_FEATURE_MEAN;
  d = accepted(), assert(d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d);
  given = 7, refused("a feature neither mean nor hc_mixed", "neither mean nor hc_mixed");
  given = Q4X_DF_FEATURE_FILE;
  d = accepted(), assert(d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d);
  printf("    causal false accepted (both ways); target_feature hc_mixed and stream_mean read, absent stream_mean\n");
  printf("    a feature given: applied to the file as published (hc_mixed, mean), the file's own kept where it states "
         "the same, refused where it states another; none given: the streams' mean\n");

  printf("  its tensors:\n");
  GgufTensor *sh = tensor("selector_hidden.weight");
  char s0 = sh->name[0];
  sh->name[0] = 'x';
  assert(!q4x_dflash_llama_is(draft)); /* (DSpark's file: no selector_hidden) */
  refused("no selector_hidden (DSpark's file)", "selector_hidden.weight");
  sh->name[0] = s0;
  GgufTensor *q = tensor("blk.2.attn_q.weight");
  char n0 = q->name[0];
  q->name[0] = 'x', refused("a tensor missing (and one no role takes)", "blk.2.attn_q.weight"), q->name[0] = n0;
  const uint64_t d1 = q->dims[1];
  q->dims[1] = 1024, refused("a tensor of another shape", "shape"), q->dims[1] = d1;
  const uint32_t ty = q->type;
  q->type = T_BF16, refused("a matrix the matmul does not read", "type"), q->type = ty;
  GgufTensor *cv = tensor("blk.0.attn_conv_base");
  cv->type = 8, refused("a conv base not F32", "type"), cv->type = T_F32;
  GgufTensor *on = tensor("enc.output_norm.weight");
  on->type = 8, refused("a norm not F32", "type"), on->type = T_F32;
  GgufTensor *sp = tensor("selector_successor.weight");
  const uint64_t sb = sp->bytes;
  sp->type = T_Q4_K, sp->bytes = sp->dims[0] / 256 * 144 * sp->dims[1];
  refused("a codebook not Q8_0", "selector_successor.weight"), sp->type = 8, sp->bytes = sb;
  q4x_dflash_destroy(accepted());
  printf("  each refused, its cause named; the file as it was accepted again\n");
  gguf_destroy(draft);
  printf("[test_q4x_dflash_llama] ok\n");
  return 0;
}
