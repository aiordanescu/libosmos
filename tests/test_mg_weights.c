/* Muse-Glimmer-1.5 weights & geometry tests (osmos/mg/weights.h): self-contained synthetic 4-layer GGUF with
   exhaustive adversarial metadata/tensor refusals, plus real-checkpoint header verification when present. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define model gw_model
#include "gguf_writer.h"
#undef model
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/mg/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

#define ARCH "muse-glimmer."
#define REAL_MODEL "%s/Models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

static void kv_str(Buf *w, const char *k, const char *v) { str(w, k), u32(w, 8), str(w, v); }
static void kv_u32(Buf *w, const char *k, uint32_t v) { str(w, k), u32(w, 4), u32(w, v); }
static void kv_f32(Buf *w, const char *k, float v)
{
  uint32_t u = 0;
  memcpy(&u, &v, 4);
  str(w, k), u32(w, 6), u32(w, u);
}
static void kv_bool_arr(Buf *w, const char *k, const uint8_t *v, size_t n)
{
  str(w, k), u32(w, 9), u32(w, 7), u64(w, n);
  put(w, v, n);
}

static void add_t(Spec *ts, int *nt, const char *name, uint32_t ty, uint32_t nd, uint64_t d0, uint64_t d1)
{
  const uint64_t n = d0 * (nd > 1 ? d1 : 1);
  ts[(*nt)++] = (Spec){name, ty, nd, {d0, d1, 0, 0}, gguf_bytes(ty, n)};
}

static GgufTensor *find_t(Gguf *g, const char *name)
{
  GgufTensor *t = (GgufTensor *)gguf_tensor(g, name);
  assert(t);
  return t;
}

static GgufKv *find_kv(Gguf *g, const char *key)
{
  GgufKv *k = (GgufKv *)gguf_kv(g, key);
  assert(k);
  return k;
}

static bool accepted(Gguf *g)
{
  char err[OSMOS_ERR] = "";
  MgWeights *w = mg_weights_create(g, err);
  if (!w)
    fprintf(stderr, "  unexpectedly refused: %s\n", err);
  mg_weights_destroy(w);
  return w != NULL;
}

static void refused(Gguf *g, const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  MgWeights *w = mg_weights_create(g, err);
  if (w || !strstr(err, needle))
  {
    fprintf(stderr, "  %s: %s (err \"%s\", wanted \"%s\")\n", what, w ? "ACCEPTED" : "wrong reason", err, needle);
    mg_weights_destroy(w);
    exit(1);
  }
  printf("    %-54s -> %s\n", what, err);
}

static void edit_u(Gguf *g, const char *key, uint64_t bad, const char *what)
{
  GgufKv *k = find_kv(g, key);
  const uint64_t was = k->v.u;
  k->v.u = bad;
  refused(g, what, key + strlen(ARCH));
  k->v.u = was;
}

static void edit_f(Gguf *g, const char *key, float bad, const char *what)
{
  GgufKv *k = find_kv(g, key);
  const float was = k->v.f;
  k->v.f = bad;
  refused(g, what, key + strlen(ARCH));
  k->v.f = was;
}

static void test_synthetic(void)
{
  printf("  synthetic 4-layer muse-glimmer:\n");
  assert(mkdtemp(dir) != NULL);
  const uint64_t D = 256, FF = 512, V = 64, H = 32, HKV = 2, HD = 128;
  const uint8_t pat[4] = {1, 1, 1, 0};

  Buf kvs = {0};
  int nk = 0;
  kv_str(&kvs, "general.architecture", "muse-glimmer"), nk++;
  kv_u32(&kvs, ARCH "block_count", 4), nk++;
  kv_u32(&kvs, ARCH "embedding_length", (uint32_t)D), nk++;
  kv_u32(&kvs, ARCH "feed_forward_length", (uint32_t)FF), nk++;
  kv_u32(&kvs, ARCH "vocab_size", (uint32_t)V), nk++;
  kv_u32(&kvs, ARCH "context_length", 4096), nk++;
  kv_u32(&kvs, ARCH "attention.head_count", (uint32_t)H), nk++;
  kv_u32(&kvs, ARCH "attention.head_count_kv", (uint32_t)HKV), nk++;
  kv_u32(&kvs, ARCH "attention.key_length", (uint32_t)HD), nk++;
  kv_u32(&kvs, ARCH "attention.value_length", (uint32_t)HD), nk++;
  kv_u32(&kvs, ARCH "rope.dimension_count", (uint32_t)HD), nk++;
  kv_f32(&kvs, ARCH "rope.freq_base", 500000.0f), nk++;
  kv_f32(&kvs, ARCH "rope.freq_base_swa", 500000.0f), nk++;
  kv_f32(&kvs, ARCH "attention.layer_norm_rms_epsilon", 1e-5f), nk++;
  kv_u32(&kvs, ARCH "attention.sliding_window", 2048), nk++;
  kv_bool_arr(&kvs, ARCH "attention.sliding_window_pattern", pat, 4), nk++;
  kv_f32(&kvs, ARCH "logit_scale", 0.196116135f), nk++;
  kv_f32(&kvs, ARCH "final_logit_softcapping", 20.0f), nk++;

  Spec ts[80];
  char names[80][64];
  int nt = 0;
  add_t(ts, &nt, "token_embd.weight", QTYPE_Q4_K, 2, D, V);
  add_t(ts, &nt, "output_norm.weight", QTYPE_F32, 1, D, 0);
  add_t(ts, &nt, "output.weight", QTYPE_Q4_K, 2, D, V);
  for (int l = 0; l < 4; l++)
  {
    const struct
    {
      const char *suf;
      uint32_t ty, nd;
      uint64_t d0, d1;
    } lay[] = {
        {"attn_norm.weight", QTYPE_F32, 1, D, 0},
        {"post_attention_norm.weight", QTYPE_F32, 1, D, 0},
        {"attn_q.weight", QTYPE_Q4_K, 2, D, H * HD},
        {"attn_k.weight", QTYPE_Q4_K, 2, D, HKV * HD},
        {"attn_v.weight", QTYPE_Q4_K, 2, D, HKV * HD},
        {"attn_gate.weight", QTYPE_Q4_K, 2, D, H * HD},
        {"attn_output.weight", QTYPE_Q4_K, 2, H * HD, D},
        {"attn_q_norm.weight", QTYPE_F32, 1, HD, 0},
        {"attn_k_norm.weight", QTYPE_F32, 1, HD, 0},
        {"ffn_norm.weight", QTYPE_F32, 1, D, 0},
        {"post_ffw_norm.weight", QTYPE_F32, 1, D, 0},
        {"ffn_gate.weight", QTYPE_Q4_K, 2, D, FF},
        {"ffn_up.weight", QTYPE_Q4_K, 2, D, FF},
        {"ffn_down.weight", QTYPE_Q4_K, 2, FF, D},
    };
    for (size_t i = 0; i < sizeof lay / sizeof *lay; i++)
    {
      snprintf(names[nt], sizeof names[nt], "blk.%d.%s", l, lay[i].suf);
      add_t(ts, &nt, names[nt], lay[i].ty, lay[i].nd, lay[i].d0, lay[i].d1);
    }
  }

  Buf bm = gw_model(ts, nt, 0, 0, 0, &kvs, nk);
  char path[512];
  snprintf(path, sizeof path, "%s", write_file("mg.gguf", &bm));
  free(kvs.b), free(bm.b);

  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  assert(g != NULL);
  MgWeights *w = mg_weights_create(g, err);
  if (!w)
    fprintf(stderr, "  synthetic rejected: %s\n", err);
  assert(w != NULL);
  const MgGeometry *geo = &w->geo;
  assert(geo->n_layers == 4 && geo->n_embd == 256 && geo->n_ff == 512 && geo->n_vocab == 64);
  assert(geo->n_heads == 32 && geo->n_kv_heads == 2 && geo->head_dim == 128 && geo->rope_dim == 128);
  assert(geo->n_swa == 3 && geo->n_global == 1 && geo->window == 2048);
  assert(geo->is_swa[0] && geo->is_swa[1] && geo->is_swa[2] && !geo->is_swa[3]);
  assert(fabsf(geo->rms_eps - 1e-5f) < 1e-9f && fabsf(geo->post_norm_eps - 1e-8f) < 1e-12f);
  assert(fabsf(geo->logit_scale - 0.196116135f) < 1e-6f && fabsf(geo->softcap - 20.0f) < 1e-6f);
  mg_weights_destroy(w);

  /* adversarial metadata mutations */
  GgufKv *arch = find_kv(g, "general.architecture");
  arch->v.s[0] = 'X';
  refused(g, "wrong architecture", "general.architecture");
  arch->v.s[0] = 'm';

  edit_u(g, ARCH "block_count", 0, "zero blocks");
  edit_u(g, ARCH "block_count", MG_MAX_LAYERS + 1, "blocks past MG_MAX_LAYERS");
  edit_u(g, ARCH "embedding_length", 288, "embedding_length not multiple of 256");
  edit_u(g, ARCH "embedding_length", OPS_RMS_ADD_MAX_DIM + 256, "embedding_length past OPS_RMS_ADD_MAX_DIM");
  edit_u(g, ARCH "feed_forward_length", 300, "feed_forward_length not multiple of 256");
  edit_u(g, ARCH "attention.head_count_kv", 3, "head_count_kv not dividing head_count");
  edit_u(g, ARCH "attention.head_count_kv", 1, "GQA 32 past tile max 16");
  edit_u(g, ARCH "attention.key_length", 64, "key_length != 128");
  edit_u(g, ARCH "attention.value_length", 64, "value_length != 128");
  edit_u(g, ARCH "rope.dimension_count", 64, "partial rope != head_dim");
  {
    GgufKv *rd = find_kv(g, ARCH "rope.dimension_count");
    char *was_k = rd->key;
    rd->key = "muse-glimmer.ignored_key";
    char rerr[OSMOS_ERR] = "";
    MgWeights *w0 = mg_weights_create(g, rerr);
    if (!w0)
      fprintf(stderr, "  absent rope.dimension_count unexpectedly refused: %s\n", rerr);
    assert(w0 != NULL && w0->geo.rope_dim == (int)HD);
    mg_weights_destroy(w0);
    rd->key = was_k;
  }
  edit_u(g, ARCH "attention.sliding_window", 0, "zero sliding_window");
  edit_f(g, ARCH "rope.freq_base_swa", 0.5f, "rope_base <= 1");
  edit_f(g, ARCH "logit_scale", 0.0f, "zero logit_scale");
  edit_f(g, ARCH "final_logit_softcapping", -1.0f, "negative softcap");
  edit_f(g, ARCH "final_logit_softcapping", NAN, "NaN softcap");
  {
    GgufKv *sc = find_kv(g, ARCH "final_logit_softcapping");
    const float was = sc->v.f;
    sc->v.f = 0.0f;
    char serr[OSMOS_ERR] = "";
    MgWeights *w0 = mg_weights_create(g, serr);
    if (!w0)
      fprintf(stderr, "  softcap=0.0f unexpectedly refused: %s\n", serr);
    assert(w0 != NULL && w0->geo.softcap == 0.0f);
    mg_weights_destroy(w0);
    sc->v.f = was;
  }

  GgufKv *pkv = find_kv(g, ARCH "attention.sliding_window_pattern");
  pkv->n = 3;
  refused(g, "sliding_window_pattern wrong length", "sliding_window_pattern");
  pkv->n = 4;

  /* adversarial tensor mutations */
  GgufTensor *t = find_t(g, "blk.0.attn_gate.weight");
  t->name[0] = 'X';
  refused(g, "missing attn_gate", "blk.0.attn_gate.weight");
  t->name[0] = 'b';

  t = find_t(g, "blk.0.post_attention_norm.weight");
  t->name[0] = 'X';
  refused(g, "missing post_attention_norm", "blk.0.post_attention_norm.weight");
  t->name[0] = 'b';

  t = find_t(g, "blk.0.attn_gate.weight");
  t->dims[1] /= 2;
  refused(g, "attn_gate wrong shape", "blk.0.attn_gate.weight");
  t->dims[1] *= 2;

  t = find_t(g, "blk.0.attn_norm.weight");
  t->type = QTYPE_Q8_0;
  refused(g, "attn_norm wrong type Q8_0", "blk.0.attn_norm.weight");
  t->type = QTYPE_F32;

  assert(accepted(g));
  gguf_destroy(g);
  unlink(path);
  rmdir(dir);
}

static void test_real_if_present(void)
{
  char path[512];
  const char *env = getenv("OSMOS_TEST_MG");
  if (env && env[0])
    snprintf(path, sizeof path, "%s", env);
  else
  {
    const char *home = getenv("HOME");
    if (!home)
      return;
    snprintf(path, sizeof path, REAL_MODEL, home);
  }
  if (access(path, R_OK) != 0)
  {
    printf("  real checkpoint not present (%s), skipping real header check\n", path);
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_header(path, err);
  assert(g != NULL);
  MgWeights *w = mg_weights_create(g, err);
  if (!w)
    fprintf(stderr, "  real model rejected: %s\n", err);
  assert(w != NULL);
  const MgGeometry *geo = &w->geo;
  assert(geo->n_layers == 52 && geo->n_embd == 6656 && geo->n_ff == 19968 && geo->n_vocab == 202048);
  assert(geo->n_heads == 32 && geo->n_kv_heads == 2 && geo->head_dim == 128 && geo->rope_dim == 128);
  assert(geo->n_swa == 39 && geo->n_global == 13 && geo->window == 2048 && geo->native_ctx == 1048576u);
  for (int l = 0; l < 52; l++)
    assert(geo->is_swa[l] == ((l % 4) != 3));
  printf("  real Muse-Glimmer-1.5-30B verified: %dL (%d SWA + %d global), D=%d, FF=%d, V=%d\n",
         geo->n_layers, geo->n_swa, geo->n_global, geo->n_embd, geo->n_ff, geo->n_vocab);
  mg_weights_destroy(w);
  gguf_destroy(g);
}

int main(void)
{
  printf("[test_mg_weights] start\n");
  test_synthetic();
  test_real_if_present();
  printf("[test_mg_weights] ok\n");
  return 0;
}
