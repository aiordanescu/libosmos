/* Self-contained synthetic GGUF host tests for Hy4 geometry (geo.c), weights (weights.c), and Engram metadata
   validation (engram_spans, hy4_engram_shape) with zero external model files. */
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/err.h"
#include "osmos/hy4/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

#define ARCH "hy_v4_flash."

static void kv_str(Buf *b, uint64_t *n, const char *k, const char *v)
{
  str(b, k);
  u32(b, GGUF_STRING);
  str(b, v);
  (*n)++;
}

static void kv_u32(Buf *b, uint64_t *n, const char *k, uint32_t v)
{
  str(b, k);
  u32(b, GGUF_UINT32);
  u32(b, v);
  (*n)++;
}

static void kv_f32(Buf *b, uint64_t *n, const char *k, float v)
{
  str(b, k);
  u32(b, GGUF_FLOAT32);
  put(b, &v, 4);
  (*n)++;
}

static void kv_bool(Buf *b, uint64_t *n, const char *k, bool v)
{
  str(b, k);
  u32(b, GGUF_BOOL);
  uint8_t x = v ? 1u : 0u;
  put(b, &x, 1);
  (*n)++;
}

static void kv_i64_arr(Buf *b, uint64_t *n, const char *k, const int64_t *v, uint64_t len)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_INT64);
  u64(b, len);
  for (uint64_t i = 0; i < len; i++)
    put(b, &v[i], 8);
  (*n)++;
}

static void kv_u32_arr(Buf *b, uint64_t *n, const char *k, const uint32_t *v, uint64_t len)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_UINT32);
  u64(b, len);
  for (uint64_t i = 0; i < len; i++)
    u32(b, v[i]);
  (*n)++;
}

static void kv_f32_arr(Buf *b, uint64_t *n, const char *k, const float *v, uint64_t len)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_FLOAT32);
  u64(b, len);
  for (uint64_t i = 0; i < len; i++)
    put(b, &v[i], 4);
  (*n)++;
}

static void kv_bool_arr(Buf *b, uint64_t *n, const char *k, const bool *v, uint64_t len)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_BOOL);
  u64(b, len);
  for (uint64_t i = 0; i < len; i++)
  {
    uint8_t x = v[i] ? 1u : 0u;
    put(b, &x, 1);
  }
  (*n)++;
}

typedef struct
{
  Spec *s;
  char **names;
  int n, cap;
} SpecList;

static uint64_t qbytes(uint32_t type, uint64_t d0, uint64_t d1, uint64_t d2)
{
  const uint64_t rows = (d1 ? d1 : 1) * (d2 ? d2 : 1);
  const QTypeInfo *q = qtype_info(type);
  assert(q && (d0 % q->values) == 0);
  return rows * (d0 / q->values) * q->bytes;
}

static void sl_add(SpecList *sl, const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2)
{
  if (sl->n == sl->cap)
  {
    sl->cap = sl->cap ? sl->cap * 2 : 128;
    sl->s = realloc(sl->s, (size_t)sl->cap * sizeof *sl->s);
    sl->names = realloc(sl->names, (size_t)sl->cap * sizeof *sl->names);
    assert(sl->s && sl->names);
  }
  sl->names[sl->n] = strdup(name);
  assert(sl->names[sl->n]);
  Spec sp = {0};
  sp.name = sl->names[sl->n];
  sp.type = type;
  sp.n_dims = nd;
  sp.dims[0] = d0;
  sp.dims[1] = d1;
  sp.dims[2] = d2;
  sp.bytes = qbytes(type, d0, d1, d2);
  sl->s[sl->n++] = sp;
}

static void sl_add_blk(SpecList *sl, int l, const char *suffix, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1,
                       uint64_t d2)
{
  char buf[128];
  snprintf(buf, sizeof buf, "blk.%d.%s", l, suffix);
  sl_add(sl, buf, type, nd, d0, d1, d2);
}

static void sl_free(SpecList *sl)
{
  for (int i = 0; i < sl->n; i++)
    free(sl->names[i]);
  free(sl->names);
  free(sl->s);
}

typedef struct
{
  const char *extra_tensor;
  uint32_t kb_type;
  uint32_t vb_type;
  uint32_t ix_val_type;
  uint32_t ix_gate_type;
  int extra_head_count;
  float clamp0;
  int hc;
  int embd;
  int heads0;
  int kv_lora;
  int nope_dim;
  int rope_dim;
  int v_dim;
  int window;
  int ix_heads;
  int ix_dim;
  int ix_topk;
  int ix_pool;
  int n_experts;
  int n_used;
  int ff_exp;
  int n_shexp;
  int engram_dim;
  int engram_ngram;
  int engram_heads;
  float rope_base;
  float rope_base_swa;
  int64_t eg_off[4];
  int64_t eg_size[4];
  int64_t tok_map0;
  uint64_t eg_table_rows;
} Hy4Cfg;

static Hy4Cfg valid_cfg(void)
{
  Hy4Cfg c = {0};
  c.kb_type = QTYPE_Q8_0;
  c.vb_type = QTYPE_Q8_0;
  c.ix_val_type = QTYPE_Q8_0;
  c.ix_gate_type = QTYPE_Q8_0;
  c.clamp0 = 10.0f;
  c.hc = 4;
  c.embd = 32;
  c.heads0 = 4;
  c.kv_lora = 64;
  c.nope_dim = 32;
  c.rope_dim = 32;
  c.v_dim = 32;
  c.window = 64;
  c.ix_heads = 4;
  c.ix_dim = 32;
  c.ix_topk = 16;
  c.ix_pool = 4;
  c.n_experts = 4;
  c.n_used = 2;
  c.ff_exp = 32;
  c.n_shexp = 1;
  c.engram_dim = 32;
  c.engram_ngram = 3;
  c.engram_heads = 2;
  c.rope_base = 1e7f;
  c.rope_base_swa = 1e4f;
  for (int i = 0; i < 4; i++)
  {
    c.eg_off[i] = i * 4;
    c.eg_size[i] = 4;
  }
  c.tok_map0 = 0;
  c.eg_table_rows = 16;
  return c;
}

static Gguf *build_hy4(const Hy4Cfg *c, const char *fname, bool include_tensors)
{
  const int blocks = 3, nextn = 1, layers = 2;
  const int V = 64, FF = 64, QL = 32, LAT = 32;
  const int eg_heads = 2;
  const int eg_cols = (c->engram_ngram - 1) * eg_heads;
  Buf kv = {0};
  uint64_t nkv = 0;

  kv_str(&kv, &nkv, "general.architecture", "hy_v4_flash");
  kv_u32(&kv, &nkv, ARCH "block_count", (uint32_t)blocks);
  kv_u32(&kv, &nkv, ARCH "nextn_predict_layers", (uint32_t)nextn);
  kv_u32(&kv, &nkv, ARCH "embedding_length", (uint32_t)c->embd);
  kv_u32(&kv, &nkv, ARCH "vocab_size", (uint32_t)V);
  kv_u32(&kv, &nkv, ARCH "feed_forward_length", (uint32_t)FF);
  kv_u32(&kv, &nkv, ARCH "context_length", 4096);
  kv_f32(&kv, &nkv, ARCH "attention.layer_norm_rms_epsilon", 1e-5f);
  kv_u32(&kv, &nkv, ARCH "hyper_connection.count", (uint32_t)c->hc);
  kv_f32(&kv, &nkv, ARCH "hyper_connection.epsilon", 1e-6f);
  kv_f32(&kv, &nkv, ARCH "hyper_connection.magnitude", 2.0f);
  kv_u32(&kv, &nkv, ARCH "attention.head_count_kv", 1);
  kv_u32(&kv, &nkv, ARCH "attention.q_lora_rank", (uint32_t)QL);
  kv_u32(&kv, &nkv, ARCH "attention.kv_lora_rank", (uint32_t)c->kv_lora);
  kv_u32(&kv, &nkv, ARCH "rope.dimension_count", (uint32_t)c->rope_dim);
  kv_u32(&kv, &nkv, ARCH "attention.key_length", (uint32_t)(c->kv_lora + c->rope_dim));
  kv_u32(&kv, &nkv, ARCH "attention.value_length", (uint32_t)c->kv_lora);
  kv_u32(&kv, &nkv, ARCH "attention.key_length_mla", (uint32_t)(c->nope_dim + c->rope_dim));
  kv_u32(&kv, &nkv, ARCH "attention.value_length_mla", (uint32_t)c->v_dim);
  kv_u32(&kv, &nkv, ARCH "attention.sliding_window", (uint32_t)c->window);
  kv_f32(&kv, &nkv, ARCH "rope.freq_base", c->rope_base);
  kv_f32(&kv, &nkv, ARCH "rope.freq_base_swa", c->rope_base_swa);

  uint32_t heads[4] = {(uint32_t)c->heads0, 4, 4, 4};
  kv_u32_arr(&kv, &nkv, ARCH "attention.head_count", heads, (uint64_t)(blocks + c->extra_head_count));
  bool swa[3] = {false, true, false};
  bool ix[3] = {true, false, false};
  kv_bool_arr(&kv, &nkv, ARCH "attention.sliding_window_pattern", swa, 3);
  kv_bool_arr(&kv, &nkv, ARCH "attention.indexer.types", ix, 3);

  kv_u32(&kv, &nkv, ARCH "attention.indexer.head_count", (uint32_t)c->ix_heads);
  kv_u32(&kv, &nkv, ARCH "attention.indexer.key_length", (uint32_t)c->ix_dim);
  kv_u32(&kv, &nkv, ARCH "attention.indexer.top_k", (uint32_t)c->ix_topk);
  kv_u32(&kv, &nkv, ARCH "attention.indexer.kpool", (uint32_t)c->ix_pool);

  kv_u32(&kv, &nkv, ARCH "leading_dense_block_count", 1);
  kv_u32(&kv, &nkv, ARCH "expert_count", (uint32_t)c->n_experts);
  kv_u32(&kv, &nkv, ARCH "expert_used_count", (uint32_t)c->n_used);
  kv_u32(&kv, &nkv, ARCH "expert_feed_forward_length", (uint32_t)c->ff_exp);
  kv_u32(&kv, &nkv, ARCH "expert_latent_length", (uint32_t)LAT);
  kv_u32(&kv, &nkv, ARCH "expert_shared_count", (uint32_t)c->n_shexp);
  kv_u32(&kv, &nkv, ARCH "expert_gating_func", 2);
  kv_bool(&kv, &nkv, ARCH "expert_weights_norm", true);
  kv_f32(&kv, &nkv, ARCH "expert_weights_scale", 3.998f);
  float clamps[3] = {c->clamp0, 10.0f, 10.0f};
  kv_f32_arr(&kv, &nkv, ARCH "swiglu_clamp_exp", clamps, 3);

  uint32_t eg_layers[1] = {1};
  kv_u32_arr(&kv, &nkv, ARCH "ple.layers", eg_layers, 1);
  kv_u32(&kv, &nkv, ARCH "ple.ngram_size", (uint32_t)c->engram_ngram);
  kv_u32(&kv, &nkv, ARCH "ple.heads_per_ngram", (uint32_t)c->engram_heads);
  kv_u32(&kv, &nkv, ARCH "embedding_length_per_layer_input", (uint32_t)c->engram_dim);
  kv_u32(&kv, &nkv, ARCH "engram.pad_token_id", 0);

  if (eg_cols == 4)
  {
    kv_i64_arr(&kv, &nkv, ARCH "ple.head_offsets", c->eg_off, 4);
    kv_i64_arr(&kv, &nkv, ARCH "ple.head_vocab_sizes", c->eg_size, 4);
  }
  int64_t tmap[64];
  for (int i = 0; i < V; i++)
    tmap[i] = i;
  tmap[0] = c->tok_map0;
  kv_i64_arr(&kv, &nkv, ARCH "engram.token_map", tmap, (uint64_t)V);

  SpecList sl = {0};
  if (include_tensors)
  {
    const uint64_t D = (uint64_t)c->embd, HC = (uint64_t)c->hc, KVL = (uint64_t)c->kv_lora;
    const uint64_t NOPE = (uint64_t)c->nope_dim, RD = (uint64_t)c->rope_dim, VD = (uint64_t)c->v_dim;
    const uint64_t QK = NOPE + RD, KVA = KVL + RD;
    const uint64_t IXD = (uint64_t)c->ix_dim, IXH = (uint64_t)c->ix_heads;
    const uint64_t E = (uint64_t)c->n_experts, FFE = (uint64_t)c->ff_exp, SH = FFE * (uint64_t)c->n_shexp;

    sl_add(&sl, "token_embd.weight", QTYPE_Q8_0, 2, D, (uint64_t)V, 0);
    sl_add(&sl, "output_norm.weight", QTYPE_F32, 1, D, 0, 0);
    sl_add(&sl, "output.weight", QTYPE_Q8_0, 2, D, (uint64_t)V, 0);
    sl_add(&sl, "output_hc_fn.weight", QTYPE_F32, 2, HC * D, HC, 0);
    sl_add(&sl, "output_hc_base.weight", QTYPE_F32, 1, HC, 0, 0);
    sl_add(&sl, "output_hc_scale.weight", QTYPE_F32, 1, 1, 0, 0);
    sl_add(&sl, GGUF_ENGRAM_TABLE, QTYPE_Q8_0, 2, (uint64_t)c->engram_dim, c->eg_table_rows, 0);

    for (int l = 0; l < layers; l++)
    {
      const uint64_t H = (uint64_t)heads[l];
      sl_add_blk(&sl, l, "hc_attn_fn.weight", QTYPE_F32, 2, HC * D, 2 * HC, 0);
      sl_add_blk(&sl, l, "hc_attn_base.weight", QTYPE_F32, 1, 2 * HC, 0, 0);
      sl_add_blk(&sl, l, "hc_attn_scale.weight", QTYPE_F32, 1, 2, 0, 0);
      sl_add_blk(&sl, l, "hc_ffn_fn.weight", QTYPE_F32, 2, HC * D, 2 * HC, 0);
      sl_add_blk(&sl, l, "hc_ffn_base.weight", QTYPE_F32, 1, 2 * HC, 0, 0);
      sl_add_blk(&sl, l, "hc_ffn_scale.weight", QTYPE_F32, 1, 2, 0, 0);
      sl_add_blk(&sl, l, "attn_norm.weight", QTYPE_F32, 1, D, 0, 0);
      sl_add_blk(&sl, l, "attn_q_a.weight", QTYPE_Q8_0, 2, D, (uint64_t)QL, 0);
      sl_add_blk(&sl, l, "attn_q_a_norm.weight", QTYPE_F32, 1, (uint64_t)QL, 0, 0);
      sl_add_blk(&sl, l, "attn_q_b.weight", QTYPE_Q8_0, 2, (uint64_t)QL, H * QK, 0);
      sl_add_blk(&sl, l, "attn_kv_a_mqa.weight", QTYPE_Q8_0, 2, D, KVA, 0);
      sl_add_blk(&sl, l, "attn_kv_a_norm.weight", QTYPE_F32, 1, KVL, 0, 0);
      sl_add_blk(&sl, l, "attn_k_b.weight", l == 0 ? c->kb_type : QTYPE_Q8_0, 3, NOPE, KVL, H);
      sl_add_blk(&sl, l, "attn_v_b.weight", l == 0 ? c->vb_type : QTYPE_Q8_0, 3, KVL, VD, H);
      sl_add_blk(&sl, l, "attn_gate.weight", QTYPE_Q8_0, 2, D, H * VD, 0);
      sl_add_blk(&sl, l, "attn_output.weight", QTYPE_Q8_0, 2, H * VD, D, 0);
      sl_add_blk(&sl, l, "attn_sinks.weight", QTYPE_F32, 1, H, 0, 0);
      sl_add_blk(&sl, l, "post_attention_norm.weight", QTYPE_F32, 1, D, 0, 0);
      if (!swa[l])
      {
        sl_add_blk(&sl, l, "indexer.attn_q_b.weight", QTYPE_Q8_0, 2, (uint64_t)QL, IXH * IXD, 0);
        sl_add_blk(&sl, l, "indexer.attn_k.weight", QTYPE_Q8_0, 2, D, IXD, 0);
        sl_add_blk(&sl, l, "indexer.k_norm.weight", QTYPE_F32, 1, IXD, 0, 0);
        sl_add_blk(&sl, l, "indexer.proj.weight", QTYPE_Q8_0, 2, D, IXH, 0);
        sl_add_blk(&sl, l, "indexer_compressor_value.weight", c->ix_val_type, 2, IXD, IXD, 0);
        sl_add_blk(&sl, l, "indexer_compressor_gate.weight", c->ix_gate_type, 2, IXD, IXD, 0);
        sl_add_blk(&sl, l, "indexer_compressor_ape.weight", QTYPE_F32, 2, IXD, (uint64_t)c->ix_pool, 0);
        sl_add_blk(&sl, l, "indexer_compressor_norm.weight", QTYPE_F32, 1, IXD, 0, 0);
      }
      sl_add_blk(&sl, l, "ffn_norm.weight", QTYPE_F32, 1, D, 0, 0);
      sl_add_blk(&sl, l, "post_ffw_norm.weight", QTYPE_F32, 1, D, 0, 0);
      if (l == 0)
      {
        sl_add_blk(&sl, l, "ffn_gate.weight", QTYPE_Q8_0, 2, D, (uint64_t)FF, 0);
        sl_add_blk(&sl, l, "ffn_up.weight", QTYPE_Q8_0, 2, D, (uint64_t)FF, 0);
        sl_add_blk(&sl, l, "ffn_down.weight", QTYPE_Q8_0, 2, (uint64_t)FF, D, 0);
      }
      else
      {
        sl_add_blk(&sl, l, "ffn_gate_inp.weight", QTYPE_F32, 2, D, E, 0);
        sl_add_blk(&sl, l, "exp_probs_b.bias", QTYPE_F32, 1, E, 0, 0);
        sl_add_blk(&sl, l, "ffn_gate_exps.weight", QTYPE_Q8_0, 3, (uint64_t)LAT, FFE, E);
        sl_add_blk(&sl, l, "ffn_up_exps.weight", QTYPE_Q8_0, 3, (uint64_t)LAT, FFE, E);
        sl_add_blk(&sl, l, "ffn_down_exps.weight", QTYPE_Q8_0, 3, FFE, (uint64_t)LAT, E);
        sl_add_blk(&sl, l, "ffn_routed_down.weight", QTYPE_Q8_0, 2, D, (uint64_t)LAT, 0);
        sl_add_blk(&sl, l, "ffn_routed_up.weight", QTYPE_Q8_0, 2, (uint64_t)LAT, D, 0);
        sl_add_blk(&sl, l, "ffn_gate_shexp.weight", QTYPE_Q8_0, 2, D, SH, 0);
        sl_add_blk(&sl, l, "ffn_up_shexp.weight", QTYPE_Q8_0, 2, D, SH, 0);
        sl_add_blk(&sl, l, "ffn_down_shexp.weight", QTYPE_Q8_0, 2, SH, D, 0);
        sl_add_blk(&sl, l, "engram_kv.weight", QTYPE_Q8_0, 2, (uint64_t)eg_cols * (uint64_t)c->engram_dim,
                   D * (HC + 1), 0);
        sl_add_blk(&sl, l, "engram_kv_b.weight", QTYPE_F32, 2, D, HC + 1, 0);
        sl_add_blk(&sl, l, "engram_gate.weight", QTYPE_F32, 2, D, HC, 0);
        sl_add_blk(&sl, l, "engram_lookup_norm.weight", QTYPE_F32, 2, (uint64_t)c->engram_dim, (uint64_t)eg_cols, 0);
        sl_add_blk(&sl, l, "engram_pre_gamma.weight", QTYPE_F32, 1, D, 0, 0);
        sl_add_blk(&sl, l, "engram_hc_scale.weight", QTYPE_F32, 2, D, HC, 0);
      }
    }
    /* valid nextn drafter tensor (ignored by trunk claim) */
    sl_add(&sl, "blk.2.attn_norm.weight", QTYPE_F32, 1, D, 0, 0);
    if (c->extra_tensor)
      sl_add(&sl, c->extra_tensor, QTYPE_F32, 1, D, 0, 0);
  }

  Buf f = model(sl.s, sl.n, 32, 0, 0, &kv, nkv);
  const char *path = write_file(fname, &f);
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  if (!g)
  {
    fprintf(stderr, "gguf_open(%s) failed: %s\n", fname, err);
    exit(1);
  }
  unlink(path);
  free(f.b);
  free(kv.b);
  sl_free(&sl);
  return g;
}

static void expect_geo_refused(const Hy4Cfg *c, const char *what)
{
  Gguf *m = build_hy4(c, "bad_geo.gguf", false);
  Hy4Geometry g;
  char err[OSMOS_ERR] = "stale";
  const bool ok = hy4_geometry(m, &g, err);
  if (ok || !err[0] || strcmp(err, "stale") == 0)
  {
    fprintf(stderr, "FAIL geo %s: ok=%d err='%s'\n", what, ok, err);
    exit(1);
  }
  gguf_destroy(m);
}

static void expect_weights_refused(const Hy4Cfg *c, const char *what)
{
  Gguf *m = build_hy4(c, "bad_w.gguf", true);
  char err[OSMOS_ERR] = "stale";
  Hy4Weights *w = hy4_weights_create(m, err);
  if (w || !err[0] || strcmp(err, "stale") == 0)
  {
    fprintf(stderr, "FAIL weights %s: w=%p err='%s'\n", what, (void *)w, err);
    hy4_weights_destroy(w);
    exit(1);
  }
  gguf_destroy(m);
}

int main(void)
{
  assert(mkdtemp(dir));
  printf("test_hy4_geo_safety:\n");

  /* 1. Valid synthetic Hy4 model accepted end-to-end */
  {
    Hy4Cfg c = valid_cfg();
    Gguf *m = build_hy4(&c, "valid.gguf", true);
    char err[OSMOS_ERR] = "stale";
    Hy4Geometry g;
    assert(hy4_geometry(m, &g, err));
    assert(err[0] == '\0');
    strcpy(err, "stale");
    Hy4Weights *w = hy4_weights_create(m, err);
    assert(w && err[0] == '\0');
    EngramShape es = {0};
    strcpy(err, "stale");
    assert(hy4_engram_shape(w, &es, err));
    assert(err[0] == '\0' && es.compressed == 64);
    hy4_weights_destroy(w);

    /* NULL pointer guards on public APIs */
    strcpy(err, "stale");
    assert(!hy4_geometry(NULL, &g, err) && err[0] != '\0');
    strcpy(err, "stale");
    assert(!hy4_geometry(m, NULL, err) && err[0] != '\0');
    gguf_destroy(m);
  }
  printf("  valid + NULL guards ok\n");

  /* 2. Geometry validation & kernel hard preconditions */
  {
    Hy4Cfg c;
    c = valid_cfg(); c.clamp0 = NAN; expect_geo_refused(&c, "clamp NaN");
    c = valid_cfg(); c.clamp0 = INFINITY; expect_geo_refused(&c, "clamp Inf");
    c = valid_cfg(); c.clamp0 = 0.0f; expect_geo_refused(&c, "clamp 0");
    c = valid_cfg(); c.clamp0 = -1.0f; expect_geo_refused(&c, "clamp neg");
    c = valid_cfg(); c.extra_head_count = 1; expect_geo_refused(&c, "head_count > blocks");
    c = valid_cfg(); c.hc = 2; expect_geo_refused(&c, "hc != 4");
    c = valid_cfg(); c.embd = 9984;
    {
      Gguf *m9 = build_hy4(&c, "embd9984.gguf", false);
      Hy4Geometry g9;
      char e9[OSMOS_ERR] = "stale";
      assert(hy4_geometry(m9, &g9, e9) && e9[0] == '\0' && g9.n_embd == 9984);
      gguf_destroy(m9);
    }
    c = valid_cfg(); c.embd = 10016; expect_geo_refused(&c, "n_embd > 9984 (48 KiB LDS w/ rlds)");
    c = valid_cfg(); c.embd = 34; expect_geo_refused(&c, "(hc*n_embd)%32 != 0");
    c = valid_cfg(); c.heads0 = 129; expect_geo_refused(&c, "n_heads > 128");
    c = valid_cfg(); c.kv_lora = 544; expect_geo_refused(&c, "kv_lora > 512");
    c = valid_cfg(); c.kv_lora = 48; expect_geo_refused(&c, "kv_lora % 32 != 0");
    c = valid_cfg(); c.kv_lora = 32; expect_geo_refused(&c, "kv_lora odd 32-blk (q8 alignment)");
    c = valid_cfg(); c.nope_dim = 48; expect_geo_refused(&c, "nope_dim % 32 != 0");
    c = valid_cfg(); c.v_dim = 12; expect_geo_refused(&c, "v_dim % 8 != 0");
    c = valid_cfg(); c.rope_dim = 132; expect_geo_refused(&c, "rope_dim > 128");
    c = valid_cfg(); c.rope_dim = 34; expect_geo_refused(&c, "rope_dim % 4 != 0");
    c = valid_cfg(); c.window = 4097; expect_geo_refused(&c, "window > 4096");
    c = valid_cfg(); c.ix_heads = 17; expect_geo_refused(&c, "ix_heads > 16");
    c = valid_cfg(); c.ix_dim = 160; expect_geo_refused(&c, "ix_dim > 128");
    c = valid_cfg(); c.ix_dim = 48; expect_geo_refused(&c, "ix_dim % 32 != 0");
    c = valid_cfg(); c.ix_pool = 3; c.ix_topk = 12; expect_geo_refused(&c, "ix_pool non-pow2");
    c = valid_cfg(); c.ix_pool = 16; c.ix_topk = 64; expect_geo_refused(&c, "ix_pool > 8");
    c = valid_cfg(); c.ix_pool = 4; c.ix_topk = 4; expect_geo_refused(&c, "ix_topk/ix_pool < 2");
    c = valid_cfg(); c.ix_pool = 4; c.ix_topk = 4100; expect_geo_refused(&c, "ix_topk > 4096");
    c = valid_cfg(); c.n_experts = 1025; expect_geo_refused(&c, "n_experts > 1024");
    c = valid_cfg(); c.n_experts = 32; c.n_used = 17; expect_geo_refused(&c, "n_used > 16");
    c = valid_cfg(); c.ff_exp = 1 << 20; c.n_shexp = 1 << 12; expect_geo_refused(&c, "ff_exp*n_shexp overflow");
    c = valid_cfg(); c.engram_dim = 129; expect_geo_refused(&c, "engram_dim > 128");
    c = valid_cfg(); c.engram_heads = 33; expect_geo_refused(&c, "engram_cols > 64");
    c = valid_cfg(); c.engram_ngram = 4; expect_geo_refused(&c, "engram_ngram > 3");
    c = valid_cfg(); c.rope_base = 1e-44f; expect_geo_refused(&c, "rope_base underflow");
    c = valid_cfg(); c.rope_base_swa = 1e-44f; expect_geo_refused(&c, "rope_base_swa underflow");
  }
  printf("  geo bounds + kernel preconditions ok\n");

  /* 3. weights.c Q8_0 enforcement on head_tables / indexer compressor */
  {
    Hy4Cfg c;
    c = valid_cfg(); c.kb_type = QTYPE_F32; expect_weights_refused(&c, "k_b non-Q8_0");
    c = valid_cfg(); c.vb_type = QTYPE_F32; expect_weights_refused(&c, "v_b non-Q8_0");
    c = valid_cfg(); c.ix_val_type = QTYPE_F32; expect_weights_refused(&c, "ix_pool_value non-Q8_0");
    c = valid_cfg(); c.ix_gate_type = QTYPE_F32; expect_weights_refused(&c, "ix_pool_gate non-Q8_0");
  }
  printf("  Q8_0 head/compressor enforcement ok\n");

  /* 4. engram_spans overflow / zero / reversed offset & strict blk.<N>. parser */
  {
    Hy4Cfg c;
    c = valid_cfg();
    for (int i = 0; i < 4; i++) { c.eg_off[i] = 0; c.eg_size[i] = 0; }
    c.eg_table_rows = 1;
    expect_weights_refused(&c, "engram size == 0");

    c = valid_cfg();
    c.eg_off[0] = 8; c.eg_size[0] = 4;
    c.eg_off[1] = 4; c.eg_size[1] = 4;
    expect_weights_refused(&c, "engram off[k] < off[0]");

    c = valid_cfg();
    c.eg_off[0] = INT64_MAX - 2; c.eg_size[0] = 10;
    expect_weights_refused(&c, "engram off + size int64 overflow");

    c = valid_cfg(); c.extra_tensor = "blk.2foo"; expect_weights_refused(&c, "blk.2foo no dot");
    c = valid_cfg(); c.extra_tensor = "blk. 2.weight"; expect_weights_refused(&c, "blk. 2.weight space");
    c = valid_cfg(); c.extra_tensor = "blk.+2.weight"; expect_weights_refused(&c, "blk.+2.weight sign");
  }
  printf("  engram_spans + strict nextn parser ok\n");

  /* 5. hy4_engram_shape token_map INT64_MAX / > INT32_MAX overflow refusal */
  {
    Hy4Cfg c = valid_cfg();
    c.tok_map0 = INT64_MAX;
    Gguf *m = build_hy4(&c, "bad_tmap.gguf", true);
    char err[OSMOS_ERR] = "";
    Hy4Weights *w = hy4_weights_create(m, err);
    assert(w);
    EngramShape es = {0};
    strcpy(err, "stale");
    assert(!hy4_engram_shape(w, &es, err) && err[0] && strcmp(err, "stale") != 0);
    hy4_weights_destroy(w);
    gguf_destroy(m);

    c.tok_map0 = (int64_t)INT32_MAX + 1;
    m = build_hy4(&c, "bad_tmap2.gguf", true);
    w = hy4_weights_create(m, err);
    assert(w);
    strcpy(err, "stale");
    assert(!hy4_engram_shape(w, &es, err) && err[0] && strcmp(err, "stale") != 0);
    hy4_weights_destroy(w);
    gguf_destroy(m);
  }
  printf("  hy4_engram_shape overflow guards ok\n");

  rmdir(dir);
  printf("test_hy4_geo_safety: ALL PASS\n");
  return 0;
}
