/* DFlash2's drafter (osmos/q4x/dflash.h) for Qwen3.8 UD-IQ3_XXS: its geometry as its metadata says (5 layers, 32 / 8
   heads of 128, a block of 8, the taps 5 .. 45), then its file edited in memory - a key past its kernels or another
   model's, a tensor missing, of another shape or type, one no role takes - each refused, its cause named. needs the
   Qwen set and ~/Models/qwen38/DFlash2/dflash2-Q8_0.gguf (tools/convert/dflash2_gguf.py); skipped without */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"
#include "osmos/q4x/weights.h"

#define QWEN "%s/Models/qwen38/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf"
#define DRAFT "%s/Models/qwen38/DFlash2/dflash2-Q8_0.gguf"
#define INK2_DF "%s/Models/inkling2-mini/osmos/ink2-mini-dflash2-q8.gguf"
#define QWEN4 "%s/Models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
#define QWEN4_DF "%s/Models/qwen4/DFlash2/qwen4-dflash2-q8_0.gguf" /* OSMOS_TEST_Q4_DFLASH2 another path */
#define T_F32 0
#define T_BF16 30

static Gguf *draft;
static Q4xWeights *target;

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

static void refused(const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(draft, target, err);
  if (d || !strstr(err, needle))
  {
    printf("  %s: %s (err \"%s\", wanted \"%s\")\n", what, d ? "ACCEPTED" : "wrong reason", err, needle);
    exit(1);
  }
  printf("    %-40s -> %s\n", what, err);
}

static void accepted(void)
{
  char err[OSMOS_ERR] = "";
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(draft, target, err);
  if (!d)
    printf("  refused: %s\n", err), exit(1);
  q4x_dflash_destroy(d);
}

/* a scalar key set to v, refused for it, then back */
static void key(const char *name, uint64_t v, const char *needle)
{
  GgufKv *k = kv(name);
  const uint64_t old = k->v.u;
  k->v.u = v;
  refused(name, needle);
  k->v.u = old;
  accepted();
}

static void ink2_mini_dflash(const char *home)
{
  char path[512], gerr[OSMOS_ERR] = "", err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, INK2_DF, home);
  Gguf *df = gguf_create(path, gerr);
  if (!df)
  {
    printf("  Inkling-2-Mini DFlash2: not on this machine, skipped (%s)\n", gerr);
    return;
  }
  const Q4xDflashTarget t = {2304, 201024, 48, 200058, true, false};
  Q4xDflash *d = q4x_dflash_create_for(df, &t, err);
  if (!d)
    printf("  ink2 dflash refused: %s\n", err), exit(1);
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2304 && g->n_heads == 32 && g->n_kv_heads == 8 && g->head_dim == 128);
  assert(g->ff == 6912 && g->n_vocab == 201024 && g->valid_vocab == 200058 && g->window == 2048 && g->block == 8);
  assert(g->mask_token == 200056 && g->n_taps == 4 && g->taps[0] == 5 && g->taps[3] == 48);
  assert(g->softcap == 30.0f && g->softcap_after && g->final_tap);
  q4x_dflash_destroy(d);

  /* final_tap == false refuses tap == n_layers (48) */
  Q4xDflashTarget no_final = t;
  no_final.final_tap = false;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &no_final, err) && strstr(err, "tap"));

  /* valid_vocab > n_vocab refused; mask_token >= valid_vocab refused */
  Q4xDflashTarget bad_v = t;
  bad_v.valid_vocab = 201025;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_v, err));
  bad_v.valid_vocab = 200056;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_v, err) && strstr(err, "vocabulary"));

  /* final_tap == true requires last tap == n_layers */
  GgufKv *taps = (GgufKv *)gguf_kv(df, "dflash2.target_layers");
  int32_t *tl = (int32_t *)taps->v.items, t3 = tl[3];
  tl[3] = 47;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "tap"));
  tl[3] = t3;

  /* invalid softcap & unknown selector_softcap_mode refused */
  GgufKv *cap = (GgufKv *)gguf_kv(df, "dflash2.final_logit_softcapping");
  assert(cap);
  const float old_cap = cap->v.f;
  cap->v.f = -1.0f;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "softcapping"));
  cap->v.f = old_cap;

  /* rope.freq_base <= 1.0 or subnormal overflow refused */
  GgufKv *rb = (GgufKv *)gguf_kv(df, "dflash2.rope.freq_base");
  assert(rb);
  const float old_rb = rb->v.f;
  rb->v.f = 0.5f;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "rope"));
  rb->v.f = 1e-35f;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "rope"));
  rb->v.f = old_rb;

  GgufKv *mode = (GgufKv *)gguf_kv(df, "dflash2.selector_softcap_mode");
  assert(mode);
  char m0 = mode->v.s[0];
  mode->v.s[0] = 'x';
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "selector_softcap_mode"));
  mode->v.s[0] = m0;

  /* H11: target->n_embd <= 0 or n_layers <= 0 refused; non-Q8_0 DFlash2 selector codebook refused */
  Q4xDflashTarget bad_t = t;
  bad_t.n_embd = 0;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_t, err) && err[0]);
  bad_t = t;
  bad_t.n_layers = 0;
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &bad_t, err) && err[0]);
  GgufTensor *sp = (GgufTensor *)gguf_tensor(df, "sel_pred.weight");
  assert(sp);
  const uint32_t sp_ty = sp->type;
  const uint64_t sp_bytes = sp->bytes;
  sp->type = 12; /* Q4_K: in QTYPE_EMBED, but select_kernel hardcodes Q8_0 */
  sp->bytes = (sp->dims[0] / 256) * 144 * sp->dims[1];
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && (strstr(err, "type") || strstr(err, "Q8_0")));
  sp->type = sp_ty, sp->bytes = sp_bytes;

  /* a drafter stating hc_mixed (general.name's entry made dflash2.target_feature) for a target that captures no mixed
     taps (Ink2's): refused, not read as the streams' mean */
  GgufKv *name = (GgufKv *)gguf_kv(df, "general.name");
  assert(name && name->type == GGUF_STRING);
  char *name_key = name->key;
  char *name_v = name->v.s;
  name->key = (char *)"dflash2.target_feature", name->v.s = (char *)"hc_mixed";
  osmos_clear(err);
  assert(!q4x_dflash_create_for(df, &t, err) && strstr(err, "no mixed taps"));
  name->key = name_key, name->v.s = name_v;

  osmos_clear(err);
  d = q4x_dflash_create_for(df, &t, err);
  assert(d);
  q4x_dflash_destroy(d);
  gguf_destroy(df);
  printf("  Inkling-2-Mini DFlash2: 5 layers, taps [5..48], valid_vocab 200058/201024, post-softcap 30: ok\n");
}

/* Qwen4-35B-A3B's DFlash2 (RadixArk's, dflash2_gguf.py --target-block-count 40 --target-feature hc_mixed, Q8_0): causal,
   its taps hc_mixed at the checkpoint's ids 19 .. 35; the two keys' values each refused by name, absent = today's */
static void qwen4_dflash(const char *home)
{
  char path[512], gerr[OSMOS_ERR] = "", err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, QWEN4, home);
  Gguf *model = gguf_create(path, gerr);
  if (getenv("OSMOS_TEST_Q4_DFLASH2"))
    snprintf(path, sizeof path, "%s", getenv("OSMOS_TEST_Q4_DFLASH2"));
  else
    snprintf(path, sizeof path, QWEN4_DF, home);
  Gguf *df = model ? gguf_create(path, gerr) : NULL;
  if (!model || !df)
  {
    gguf_destroy(model);
    printf("  Qwen4 UD-IQ4_XS or its converted DFlash2: not on this machine, skipped (%s)\n", gerr);
    return;
  }
  Q4xWeights *w = q4x_weights_create(model, NULL, err);
  if (!w)
    printf("  Qwen4 target refused: %s\n", err), exit(1);
  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(df, w, err);
  if (!d)
    printf("  Qwen4 DFlash2 refused: %s\n", err), exit(1);
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2048 && g->n_heads == 16 && g->n_kv_heads == 2 && g->head_dim == 128);
  assert(g->ff == 6144 && g->n_vocab == 248320 && g->window == 2048 && g->block == 8 && g->mask_token == 248077);
  assert(g->n_taps == 5 && g->taps[0] == 19 && g->taps[4] == 35 && g->conv_group == 16 && g->sel_rank == 256);
  assert(g->causal && g->feature == Q4X_DF_FEATURE_HC_MIXED && !g->final_tap);
  q4x_dflash_destroy(d);

  /* dflash2.attention.causal: another type refused; false read as false */
  GgufKv *c = (GgufKv *)gguf_kv(df, "dflash2.attention.causal");
  assert(c && c->type == GGUF_BOOL);
  c->type = GGUF_UINT32, osmos_clear(err);
  assert(!q4x_dflash_create(df, w, err) && strstr(err, "dflash2.attention.causal"));
  c->type = GGUF_BOOL, c->v.u = 0, osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && !d->geo.causal), q4x_dflash_destroy(d), c->v.u = 1;
  /* dflash2.target_feature: another word refused by name; mean read as mean */
  GgufKv *f = (GgufKv *)gguf_kv(df, "dflash2.target_feature");
  assert(f && f->type == GGUF_STRING && !strcmp(f->v.s, "hc_mixed"));
  char f0 = f->v.s[0];
  f->v.s[0] = 'x', osmos_clear(err);
  assert(!q4x_dflash_create(df, w, err) && strstr(err, "dflash2.target_feature") && strstr(err, "mean or hc_mixed"));
  f->v.s[0] = f0;
  char *keep = f->v.s;
  f->v.s = (char *)"mean", osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d), f->v.s = keep;
  /* hc_mixed with a tap at the last layer: no layer after it */
  GgufKv *taps = (GgufKv *)gguf_kv(df, "dflash2.target_layers");
  int32_t *tl = (int32_t *)taps->v.items, t4 = tl[4];
  tl[4] = 39, osmos_clear(err);
  assert(!q4x_dflash_create(df, w, err) && strstr(err, "hc_mixed"));
  tl[4] = t4;
  /* both keys absent (renamed): today's - both ways, the streams' mean */
  char c0 = ((char *)c->key)[0];
  ((char *)c->key)[0] = 'x', ((char *)f->key)[0] = 'x', osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && !d->geo.causal && d->geo.feature == Q4X_DF_FEATURE_MEAN), q4x_dflash_destroy(d);
  ((char *)c->key)[0] = c0, ((char *)f->key)[0] = c0;
  osmos_clear(err);
  d = q4x_dflash_create(df, w, err);
  assert(d && d->geo.causal && d->geo.feature == Q4X_DF_FEATURE_HC_MIXED), q4x_dflash_destroy(d);
  q4x_weights_destroy(w);
  gguf_destroy(df), gguf_destroy(model);
  printf("  Qwen4 DFlash2: 5 layers, 16 / 2 heads, taps 19 .. 35 hc_mixed, causal; the keys refused by name: ok\n");
}

static void df_cursor_tests(void)
{
  /* 1. Multi-turn reads_apart mark_load preserves unoverwritten ring slots across turns */
  DfCursor c;
  uint64_t g = 0;
  const uint32_t ring = 2056;
  df_cursor_reset(&c, 0, ++g);
  assert(c.lo == 0 && c.pos == 0 && c.hi == 0 && c.gen == 1);
  /* Turn 1: gap seed of prompt tail [4085, 4096) then [4096, 6133) -> 2048 live slots */
  df_cursor_seed(&c, ring, 4085, 4096);
  assert(c.lo == 4085 && c.pos == 4096 && c.hi == 4096);
  df_cursor_seed(&c, ring, 4096, 6133);
  assert(c.lo == 4085 && c.pos == 6133 && c.hi == 6133);
  const uint64_t m1_gen = c.gen;
  /* Turn 1 decodes 67 tokens [6133, 6200) -> wraps slots [4077, 4144) */
  df_cursor_seed(&c, ring, 6133, 6200);
  assert(c.lo == 4144 && c.pos == 6200 && c.hi == 6200);
  /* Turn 2 restores prompt mark at 6133: preserves [4144, 6133) = 1989 intact tokens and advances gen */
  assert(df_cursor_mark_restore(&c, ring, 6133, m1_gen, ++g));
  assert(c.lo == 4144 && c.pos == 6133 && c.hi == 6133 && c.gen == 2);
  /* Turn 2 appends only 10 new prompt tokens [6133, 6143), saves mark m2, decodes 5 [6143, 6148) */
  df_cursor_seed(&c, ring, 6133, 6143);
  assert(c.lo == 4144 && c.pos == 6143 && c.hi == 6143);
  const uint64_t m2_gen = c.gen;
  df_cursor_seed(&c, ring, 6143, 6148);
  assert(c.lo == 4144 && c.pos == 6148 && c.hi == 6148);
  /* Turn 3 restores m2: lo stays 4144 (never drops back into Turn 1's clobbered [4077, 4144)) */
  assert(df_cursor_mark_restore(&c, ring, 6143, m2_gen, ++g));
  assert(c.lo == 4144 && c.pos == 6143 && c.hi == 6143 && c.gen == 3);
  /* Re-loading stale m1 (gen 1 != 3) or stale m2 (gen 2 != 3) fails closed to empty ring */
  assert(!df_cursor_mark_restore(&c, ring, 6133, m1_gen, ++g));
  assert(c.lo == 6133 && c.pos == 6133 && c.hi == 6133);

  /* 2. Full wrap past ring (>= 2056 generated tokens past mark): mark_restore resets cleanly */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 500);
  const uint64_t m_wrap = c.gen;
  df_cursor_seed(&c, ring, 500, 500 + (int32_t)ring);
  assert(c.lo == 500 && c.pos == 500 + (int32_t)ring);
  assert(!df_cursor_mark_restore(&c, ring, 500, m_wrap, ++g));
  assert(c.lo == 500 && c.pos == 500 && c.hi == 500);

  /* 3. Single seed larger than ring clamps lo to to - ring */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 4096);
  assert(c.lo == 4096 - (int32_t)ring && c.pos == 4096 && c.hi == 4096);

  /* 4. Rollback above df.pos (normal rejected drafts) does NOT bump gen; rollback below df.pos DOES bump gen */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 100);
  const uint64_t g_pre = c.gen;
  assert(!df_cursor_rewind(&c, ring, 105, g + 1)); /* rejected unseeded drafts: pos 105 > df.pos 100 */
  assert(c.gen == g_pre && c.lo == 0 && c.pos == 100);
  assert(df_cursor_rewind(&c, ring, 94, ++g)); /* explicit rollback discarding [94, 100) */
  assert(c.gen != g_pre && c.lo == 0 && c.pos == 94 && c.hi == 100);
  /* Old mark taken at 100 before explicit rollback cannot match even after seeding new tokens past 100 */
  df_cursor_seed(&c, ring, 94, 110);
  assert(!df_cursor_mark_restore(&c, ring, 100, g_pre, ++g));
  assert(c.lo == 100 && c.pos == 100 && c.hi == 100);

  /* 5. ring == 0 (no drafter) and INT32_MAX boundary (no signed overflow) */
  df_cursor_reset(&c, 10, ++g);
  assert(!df_cursor_mark_restore(&c, 0, 10, c.gen, ++g));
  assert(c.lo == 10 && c.pos == 10 && c.hi == 10);
  df_cursor_reset(&c, INT32_MAX - 100, ++g);
  df_cursor_seed(&c, ring, INT32_MAX - 100, INT32_MAX);
  assert(c.lo == INT32_MAX - 100 && c.pos == INT32_MAX && c.hi == INT32_MAX);

  /* 6. A mark saved while the drafter lags names no lineage: target at 120, drafter seeded to 100; rollback to 110
     (above df.pos: no bump), a new branch seeded [100, 125); restoring the mark at 120 would keep [110, 120) of the
     new branch */
  df_cursor_reset(&c, 0, ++g);
  df_cursor_seed(&c, ring, 0, 100);
  assert(df_cursor_mark_gen(&c, 100) == c.gen);
  const uint64_t lag = df_cursor_mark_gen(&c, 120);
  assert(!lag && !df_cursor_rewind(&c, ring, 110, g + 1));
  df_cursor_seed(&c, ring, 100, 125);
  assert(!df_cursor_mark_restore(&c, ring, 120, lag, ++g));
  assert(c.lo == 120 && c.pos == 120 && c.hi == 120);
  printf("  DfCursor ring preservation, wrap, rollback, and lineage isolation: ok\n");
}

int main(void)
{
  printf("[test_q4x_dflash] start\n");
  char err[OSMOS_ERR] = "", path[512], gerr[OSMOS_ERR] = "";
  const char *home = getenv("HOME") ? getenv("HOME") : "";
  osmos_clear(err);
  assert(!q4x_dflash_create(NULL, NULL, err) && err[0]);
  q4x_dflash_destroy(NULL);
  df_cursor_tests();
  ink2_mini_dflash(home);
  qwen4_dflash(home);
  snprintf(path, sizeof path, QWEN, home);
  Gguf *model = gguf_create(path, gerr);
  snprintf(path, sizeof path, DRAFT, home);
  draft = model ? gguf_create(path, gerr) : NULL;
  if (!model || !draft)
  {
    gguf_destroy(model); /* (the model whole but no drafter: its shards freed - 0.7.3, a leak under ASan) */
    printf("  Qwen3.8 UD-IQ3_XXS or the converted DFlash2: not on this machine, skipped (%s)\n", gerr);
    printf("[test_q4x_dflash] ok\n");
    return 0;
  }
  osmos_clear(err);
  target = q4x_weights_create(model, NULL, err);
  assert(target);

  osmos_clear(err);
  Q4xDflash *d = q4x_dflash_create(draft, target, err);
  if (!d)
    printf("  refused: %s\n", err), exit(1);
  const Q4xDflashGeometry *g = &d->geo;
  assert(g->n_layers == 5 && g->n_embd == 2560 && g->n_heads == 32 && g->n_kv_heads == 8 && g->head_dim == 128);
  assert(g->ff == 7680 && g->n_vocab == 248320 && g->window == 2048 && g->block == 8 && g->mask_token == 248077);
  assert(g->n_taps == 5 && g->taps[0] == 5 && g->taps[4] == 45 && g->conv_group == 16);
  assert(g->sel_rank == 256 && g->sel_top_k == 16 && g->eps > 0 && g->eps < 1e-5f && g->rope_base == 10000.0f);
  assert(d->fc && d->sel_pred && d->layer[4].ffn_conv_proj && d->layer[0].attn_conv);
  q4x_dflash_destroy(d);
  printf("  DFlash2: 5 layers, 32 / 8 heads of 128, ff 7680, a block of 8, window 2048, taps 5 .. 45\n");

  printf("  its keys, each past its kernels or another model's:\n");
  key("dflash2.embedding_length", 2048, "the target's");
  key("dflash2.vocab_size", 248000, "the target's");
  key("dflash2.target_block_count", 47, "the target's");
  key("dflash2.attention.key_length", 64, "head dim");
  key("dflash2.attention.head_count_kv", 7, "multiple");
  key("dflash2.conv.kernel", 3, "taps");
  key("dflash2.conv.group", 7, "divide");
  key("dflash2.selector.top_k", 17, "candidates");
  key("dflash2.block_size", Q4X_DFLASH_BLOCK_MAX + 1, "block");
  key("dflash2.mask_token_id", 248320, "vocabulary");
  key("dflash2.attention.sliding_window", Q4X_DFLASH_WINDOW_MAX + 1, "window");
  key("dflash2.block_count", Q4X_DFLASH_MAX_LAYERS + 1, "layers");
  key("dflash2.block_count", 4, "no role"); /* its fifth layer's tensors left over: refused, not ignored */
  GgufKv *taps = kv("dflash2.target_layers");
  int32_t *tl = (int32_t *)taps->v.items, t4 = tl[4], t1 = tl[1];
  tl[4] = 48, refused("a tap past the target's layers", "tap"), tl[4] = t4;
  tl[1] = 2, refused("taps out of order", "tap"), tl[1] = t1;
  char *arch = kv("general.architecture")->v.s, a0 = arch[0];
  arch[0] = 'x', refused("another architecture", "architecture"), arch[0] = a0;

  printf("  its tensors:\n");
  GgufTensor *q = tensor("blk.2.attn_q.weight");
  char n0 = q->name[0];
  q->name[0] = 'x', refused("a tensor missing (and one no role takes)", "blk.2.attn_q.weight"), q->name[0] = n0;
  const uint64_t d1 = q->dims[1];
  q->dims[1] = 2048, refused("a tensor of another shape", "shape"), q->dims[1] = d1;
  const uint32_t ty = q->type;
  q->type = T_BF16, refused("a matrix the matmul does not read", "type"), q->type = ty;
  GgufTensor *cv = tensor("blk.0.attn_conv.weight");
  cv->type = 8, refused("a conv kernel not F32", "type"), cv->type = T_F32;
  accepted();
  printf("  each refused, its cause named; the file as it was accepted again\n");
  q4x_weights_destroy(target);
  gguf_destroy(draft), gguf_destroy(model);
  printf("[test_q4x_dflash] ok\n");
  return 0;
}
