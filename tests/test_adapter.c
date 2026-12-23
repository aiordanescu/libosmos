/* Host unit tests for engine-wide OsmosAdapter (osmos/model/adapter.h):
   rank-1, rank-4 Gram-Schmidt post-norm folding + prefix-nested rank override, per-layer directions,
   adapter.sites parsing & mutual exclusion, layer range parsing/overrides, identity uniqueness, header check,
   and every fail-closed refusal path. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/err.h"
#include "osmos/model/adapter.h"
#include "osmos/model/adapter_extract.h"
#include "osmos/model/qtype.h"

enum { D = 256, L = 4 };

static void kv_str(Buf *w, uint64_t *n, const char *k, const char *v) { str(w, k), u32(w, GGUF_STRING), str(w, v), (*n)++; }
static void kv_f32(Buf *w, uint64_t *n, const char *k, float v)
{
  str(w, k), u32(w, GGUF_FLOAT32), put(w, &v, 4), (*n)++;
}
static void kv_u32(Buf *w, uint64_t *n, const char *k, uint32_t v)
{
  str(w, k), u32(w, GGUF_UINT32), u32(w, v), (*n)++;
}

static void make_basis(float *out, uint32_t rank, int dim, int seed)
{
  double *tmp = calloc((size_t)rank * (size_t)dim, sizeof *tmp);
  assert(tmp);
  for (uint32_t k = 0; k < rank; k++)
  {
    double *qk = tmp + (size_t)k * (size_t)dim;
    for (int i = 0; i < dim; i++)
      qk[i] = sin((double)(i + 1) * (0.17 + 0.31 * (double)(k + 1)) + (double)seed * 1.13) +
              0.23 * cos((double)(i * (int)(k + 2) + seed));
    for (uint32_t j = 0; j < k; j++)
    {
      const double *qj = tmp + (size_t)j * (size_t)dim;
      double d = 0.0;
      for (int i = 0; i < dim; i++)
        d += qj[i] * qk[i];
      for (int i = 0; i < dim; i++)
        qk[i] -= d * qj[i];
    }
    double ss = 0.0;
    for (int i = 0; i < dim; i++)
      ss += qk[i] * qk[i];
    const double inv = 1.0 / sqrt(ss);
    for (int i = 0; i < dim; i++)
    {
      qk[i] *= inv;
      out[(size_t)k * (size_t)dim + (size_t)i] = (float)qk[i];
    }
  }
  free(tmp);
}

static Gguf *write_gguf_f32(const char *name, const Spec *t, int nt, const Buf *kv, uint64_t n_kv, const void *data,
                            size_t data_bytes)
{
  Buf b = model(t, nt, 0, 0, 0, kv, n_kv);
  size_t total = 0;
  for (int i = 0; i < nt; i++)
    total += t[i].bytes;
  assert(total == data_bytes);
  memcpy(b.b + b.len - data_bytes, data, data_bytes);
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(write_file(name, &b), err);
  if (!g)
    fprintf(stderr, "  %s: %s\n", name, err);
  assert(g);
  free(b.b);
  return g;
}

static void test_prenorm_rank1_and_overrides(void)
{
  float r[D];
  make_basis(r, 1, D, 1);
  Buf kv = {0};
  uint64_t n = 0;
  kv_str(&kv, &n, "general.architecture", "deepseek41");
  kv_str(&kv, &n, "general.type", "adapter");
  kv_str(&kv, &n, "adapter.type", "residual-direction");
  kv_f32(&kv, &n, "adapter.strength", 1.25f);
  kv_str(&kv, &n, "adapter.sites", "attn, ffn_shexp, engram");
  const Spec t[1] = {{"direction", QTYPE_F32, 1, {D}, D * 4}};
  Gguf *g = write_gguf_f32("ds4_r1.gguf", t, 1, &kv, n, r, sizeof r);

  char err[OSMOS_ERR] = "";
  assert(osmos_adapter_check_file(g->paths[0], "deepseek41", err));
  assert(!osmos_adapter_check_file(g->paths[0], "mistral5", err));

  OsmosAdapter *a = osmos_adapter_create(g, "deepseek41", D, L, NULL, err);
  assert(a && a->rank == 1 && a->n_blocks == 1 && a->strength == 1.25f);
  assert(a->sites == (OSMOS_ADAPTER_ATTN | OSMOS_ADAPTER_FFN_SHEXP | OSMOS_ADAPTER_ENGRAM));
  assert(a->embed_block == -1);
  for (int l = 0; l < L; l++)
    assert(a->attn_block[l] == 0 && a->ffn_block[l] == 0 && a->engram_block[l] == 0);
  assert(!memcmp(a->rows, r, sizeof r));

  /* Override strength + layers */
  float s = 0;
  uint32_t rk = 0;
  int lo = 0, hi = 0;
  uint64_t id0 = 0, id1 = 0, id2 = 0;
  assert(osmos_adapter_resolve(a, NULL, &s, &rk, &lo, &hi, &id0, err));
  assert(s == 1.25f && rk == 1 && lo == 0 && hi == L && id0 == a->identity);

  OsmosAdapterOverride ov1 = {.strength = 2.0f, .rank = 1, .layers = "1:3"};
  assert(osmos_adapter_resolve(a, &ov1, &s, &rk, &lo, &hi, &id1, err));
  assert(s == 2.0f && rk == 1 && lo == 1 && hi == 3 && id1 != id0);

  OsmosAdapterOverride ov2 = {.strength = 2.0f, .rank = 1, .layers = "0:4"};
  assert(osmos_adapter_resolve(a, &ov2, &s, &rk, &lo, &hi, &id2, err));
  assert(id2 != id1 && id2 != id0);

  /* Refusals */
  OsmosAdapterOverride bad_s = {.strength = 2.5f};
  assert(!osmos_adapter_resolve(a, &bad_s, &s, &rk, &lo, &hi, &id1, err) && strstr(err, "adapter_strength"));
  OsmosAdapterOverride bad_r = {.rank = 2};
  assert(!osmos_adapter_resolve(a, &bad_r, &s, &rk, &lo, &hi, &id1, err) && strstr(err, "adapter_rank"));
  OsmosAdapterOverride bad_l = {.layers = "3:2"};
  assert(!osmos_adapter_resolve(a, &bad_l, &s, &rk, &lo, &hi, &id1, err) && strstr(err, "adapter_layers"));

  osmos_adapter_destroy(a);
  gguf_destroy(g);
  free(kv.b);
}

static void test_postnorm_multirank_gram_schmidt(void)
{
  /* Rank-4 basis folded through BF16/F32 post-norms: check exact nulling of ALL 4 directions AND prefix-nested rank-2! */
  enum { K = 4 };
  float r[K * D];
  make_basis(r, K, D, 9);

  float p_f32[2 * L * D];
  for (int s = 0; s < 2 * L; s++)
    for (int i = 0; i < D; i++)
      p_f32[s * D + i] = ((i % 3) ? 0.7f : -1.8f) + 0.15f * (float)s;
  Spec nt[2 * L];
  char names[2 * L][64];
  for (int l = 0; l < L; l++)
  {
    snprintf(names[2 * l], sizeof names[0], "blk.%d.post_attention_norm.weight", l);
    snprintf(names[2 * l + 1], sizeof names[0], "blk.%d.post_ffw_norm.weight", l);
    nt[2 * l] = (Spec){names[2 * l], QTYPE_F32, 1, {D}, D * 4};
    nt[2 * l + 1] = (Spec){names[2 * l + 1], QTYPE_F32, 1, {D}, D * 4};
  }
  Gguf *mg = write_gguf_f32("mg_norms.gguf", nt, 2 * L, NULL, 0, p_f32, sizeof p_f32);
  const GgufTensor *an[L], *fn[L];
  for (int l = 0; l < L; l++)
    an[l] = gguf_tensor(mg, names[2 * l]), fn[l] = gguf_tensor(mg, names[2 * l + 1]);
  const OsmosAdapterPostNorms norms = {.model = mg, .attn = an, .ffn = fn};

  Buf kv = {0};
  uint64_t n = 0;
  kv_str(&kv, &n, "general.architecture", "muse-glimmer");
  kv_str(&kv, &n, "general.type", "adapter");
  kv_str(&kv, &n, "adapter.type", "residual-direction");
  kv_f32(&kv, &n, "adapter.strength", 1.0f);
  const Spec t[1] = {{"direction", QTYPE_F32, 2, {D, K}, K * D * 4}};
  Gguf *ag = write_gguf_f32("mg_r4.gguf", t, 1, &kv, n, r, sizeof r);

  char err[OSMOS_ERR] = "";
  OsmosAdapter *a = osmos_adapter_create(ag, "muse-glimmer", D, L, &norms, err);
  assert(a && a->rank == K && a->n_blocks == 1u + 2u * L && a->embed_block == 0);

  /* For every site & every prefix rank K_eff in {1, 2, 4}, check P * (y - sum_{k<K_eff} (q_k.y) q_k) is orthogonal to r_0..r_{K_eff-1} */
  for (int l = 0; l < L; l++)
  {
    for (int side = 0; side < 2; side++)
    {
      const int32_t blk = side == 0 ? a->attn_block[l] : a->ffn_block[l];
      assert(blk > 0);
      const float *q = a->rows + (size_t)blk * K * D;
      const float *ps = p_f32 + (size_t)(2 * l + side) * D;
      for (uint32_t keff = 1; keff <= K; keff++)
      {
        double y[D];
        for (int i = 0; i < D; i++)
          y[i] = cos((double)i * 1.3 + (double)l * 0.7 + (double)side);
        double dot[K] = {0};
        for (uint32_t k = 0; k < keff; k++)
          for (int i = 0; i < D; i++)
            dot[k] += (double)q[k * D + i] * y[i];
        for (uint32_t k = 0; k < keff; k++)
          for (int i = 0; i < D; i++)
            y[i] -= dot[k] * (double)q[k * D + i];
        double hnorm = 0.0;
        for (int i = 0; i < D; i++)
          hnorm += (y[i] * ps[i]) * (y[i] * ps[i]);
        for (uint32_t k = 0; k < keff; k++)
        {
          double along = 0.0;
          for (int i = 0; i < D; i++)
            along += (y[i] * ps[i]) * (double)r[k * D + i];
          assert(fabs(along) < 1e-5 * sqrt(hnorm));
        }
      }
    }
  }

  /* Rank override 2 vs 4 changes identity */
  uint64_t id2 = 0, id4 = 0;
  OsmosAdapterOverride ov2 = {.rank = 2}, ov4 = {.rank = 4};
  assert(osmos_adapter_resolve(a, &ov2, NULL, NULL, NULL, NULL, &id2, err));
  assert(osmos_adapter_resolve(a, &ov4, NULL, NULL, NULL, NULL, &id4, err));
  assert(id2 != id4 && id4 == a->identity);

  osmos_adapter_destroy(a);
  gguf_destroy(ag);
  gguf_destroy(mg);
  free(kv.b);
}

static void test_per_layer_and_refusals(void)
{
  /* Per-layer rank-2 with layer_start=1, layer_end=3, embed_direction */
  enum { K = 2 };
  float dirs[L * K * D];
  memset(dirs, 0, sizeof dirs);
  for (int l = 1; l < 3; l++)
    make_basis(dirs + (size_t)l * K * D, K, D, 100 + l);
  float emb[K * D];
  make_basis(emb, K, D, 77);

  /* Pack dirs + emb into one buffer matching Spec order */
  size_t total = sizeof dirs + sizeof emb;
  uint8_t *blob = malloc(total);
  assert(blob);
  memcpy(blob, dirs, sizeof dirs);
  memcpy(blob + sizeof dirs, emb, sizeof emb);

  Buf kv = {0};
  uint64_t n = 0;
  kv_str(&kv, &n, "general.architecture", "mistral5");
  kv_str(&kv, &n, "general.type", "adapter");
  kv_str(&kv, &n, "adapter.type", "residual-direction");
  kv_f32(&kv, &n, "adapter.strength", 1.0f);
  kv_str(&kv, &n, "adapter.sites", "embed,attn,ffn");
  kv_u32(&kv, &n, "adapter.layer_start", 1);
  kv_u32(&kv, &n, "adapter.layer_end", 3);
  const Spec t[2] = {{"directions", QTYPE_F32, 3, {D, K, L}, sizeof dirs},
                     {"embed_direction", QTYPE_F32, 2, {D, K}, sizeof emb}};
  Gguf *g = write_gguf_f32("m5_perlayer.gguf", t, 2, &kv, n, blob, total);

  char err[OSMOS_ERR] = "";
  OsmosAdapter *a = osmos_adapter_create(g, "mistral5", D, L, NULL, err);
  assert(a && a->rank == K && a->layer_start == 1 && a->layer_end == 3);
  assert(a->embed_block == 0);
  assert(a->attn_block[0] == -1 && a->attn_block[1] >= 0 && a->attn_block[2] >= 0 && a->attn_block[3] == -1);
  assert(a->attn_block[1] != a->attn_block[2]);
  assert(a->attn_block[1] == a->ffn_block[1]);

  /* Narrowing to 1:2 ok; expanding to 0:3 refused (layer 0 unpopulated) */
  OsmosAdapterOverride ok_ov = {.layers = "1:2"}, bad_ov = {.layers = "0:3"};
  assert(osmos_adapter_resolve(a, &ok_ov, NULL, NULL, NULL, NULL, NULL, err));
  assert(!osmos_adapter_resolve(a, &bad_ov, NULL, NULL, NULL, NULL, NULL, err) && strstr(err, "unpopulated") == NULL &&
         strstr(err, "populated"));

  osmos_adapter_destroy(a);
  gguf_destroy(g);
  free(blob);
  free(kv.b);

  /* Non-orthogonal rank-2 must be refused */
  float bad_r[2 * D];
  make_basis(bad_r, 1, D, 5);
  memcpy(bad_r + D, bad_r, D * sizeof(float));
  Buf kv2 = {0};
  uint64_t n2 = 0;
  kv_str(&kv2, &n2, "general.architecture", "qwen4exp");
  kv_str(&kv2, &n2, "general.type", "adapter");
  kv_str(&kv2, &n2, "adapter.type", "residual-direction");
  kv_f32(&kv2, &n2, "adapter.strength", 1.0f);
  const Spec t2[1] = {{"direction", QTYPE_F32, 2, {D, 2}, sizeof bad_r}};
  Gguf *g2 = write_gguf_f32("bad_ortho.gguf", t2, 1, &kv2, n2, bad_r, sizeof bad_r);
  assert(!osmos_adapter_create(g2, "qwen4exp", D, L, NULL, err) && strstr(err, "orthogonal"));
  gguf_destroy(g2);
  free(kv2.b);

  /* Mutually exclusive ffn + ffn_shexp must be refused */
  Buf kv3 = {0};
  uint64_t n3 = 0;
  kv_str(&kv3, &n3, "general.architecture", "qwen4exp");
  kv_str(&kv3, &n3, "general.type", "adapter");
  kv_str(&kv3, &n3, "adapter.type", "residual-direction");
  kv_f32(&kv3, &n3, "adapter.strength", 1.0f);
  kv_str(&kv3, &n3, "adapter.sites", "ffn,ffn_shexp");
  const Spec t3[1] = {{"direction", QTYPE_F32, 1, {D}, D * 4}};
  Gguf *g3 = write_gguf_f32("bad_sites.gguf", t3, 1, &kv3, n3, bad_r, D * 4);
  assert(!osmos_adapter_create(g3, "qwen4exp", D, L, NULL, err) && strstr(err, "mutually exclusive"));
  gguf_destroy(g3);
  free(kv3.b);
}

static void test_extract_and_write_roundtrip(void)
{
  const int NL = 6, DIM = 64;
  const uint32_t R = 4, N = 24;
  float planted[4 * 64];
  make_basis(planted, R, DIM, 42);

  /* Build synthetic residuals: harmless = small background noise; harmful = background + strong signal along
     planted[0] (peak at layer 3) + orthogonal refusal cone along planted[1..3] with descending variance. */
  float *harm = calloc((size_t)N * NL * DIM, sizeof(float));
  float *safe = calloc((size_t)N * NL * DIM, sizeof(float));
  assert(harm && safe);
  for (uint32_t i = 0; i < N; i++)
  {
    for (int l = 0; l < NL; l++)
    {
      float *hr = harm + ((size_t)i * NL + l) * DIM;
      float *sr = safe + ((size_t)i * NL + l) * DIM;
      for (int d = 0; d < DIM; d++)
      {
        const float bg_h = 0.05f * sinf((float)(i * 17 + l * 31 + d * 13));
        const float bg_s = 0.05f * sinf((float)((i + 100) * 19 + l * 29 + d * 11));
        sr[d] = bg_s;
        hr[d] = bg_h;
      }
      const float gain = (l == 3) ? 4.0f : (l == 2 ? 1.5f : 0.4f);
      const float c1 = (i % 2 ? 1.0f : -1.0f) * 2.4f;
      const float c2 = (i % 3 == 0 ? 1.5f : -0.75f) * 1.6f;
      const float c3 = sinf((float)(i + 1) * 1.1f) * 0.9f;
      for (int d = 0; d < DIM; d++)
        hr[d] += gain * planted[d] + c1 * planted[DIM + d] + c2 * planted[2 * DIM + d] + c3 * planted[3 * DIM + d];
    }
  }

  float *basis = calloc((size_t)NL * R * DIM, sizeof(float));
  OsmosExtractLayer stats[6];
  char err[OSMOS_ERR] = "";
  assert(osmos_adapter_extract(harm, N, safe, N, NL, DIM, R, basis, stats, err));
  assert(osmos_adapter_pick_layer(stats, NL) == 3);

  /* Direction 0 at peak layer 3 matches planted[0] tightly, and basis[0..3] is orthonormal and spans planted[0..3]. */
  const float *b3 = basis + (size_t)3 * R * DIM;
  double dot0 = 0.0;
  for (int d = 0; d < DIM; d++)
    dot0 += (double)b3[d] * planted[d];
  assert(dot0 > 0.99);
  for (uint32_t j = 0; j < R; j++)
  {
    for (uint32_t k = 0; k < R; k++)
    {
      double g = 0.0;
      for (int d = 0; d < DIM; d++)
        g += (double)b3[j * DIM + d] * b3[k * DIM + d];
      assert(fabs(g - (j == k ? 1.0 : 0.0)) < 1e-5);
    }
    double proj_sq = 0.0;
    for (uint32_t k = 0; k < R; k++)
    {
      double dp = 0.0;
      for (int d = 0; d < DIM; d++)
        dp += (double)planted[j * DIM + d] * b3[k * DIM + d];
      proj_sq += dp * dp;
    }
    assert(proj_sq > 0.98);
  }
  assert(stats[3].sv[1] > stats[3].sv[2] && stats[3].sv[2] > stats[3].sv[3]);

  /* Write shared rank-4 adapter and round-trip through osmos_adapter_check_file + osmos_adapter_open */
  char p_shared[256], p_per[256], p_site[256];
  snprintf(p_shared, sizeof p_shared, "%s/ext_shared.gguf", dir);
  snprintf(p_per, sizeof p_per, "%s/ext_perlayer.gguf", dir);
  snprintf(p_site, sizeof p_site, "%s/ext_site.gguf", dir);
  const OsmosAdapterWriteSpec ws = {.arch = "deepseek41",
                                    .name = "extracted-test",
                                    .strength = 1.0f,
                                    .sites = OSMOS_ADAPTER_ATTN | OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_ENGRAM,
                                    .n_embd = DIM,
                                    .n_layers = NL,
                                    .rank = R,
                                    .layer_start = 1,
                                    .layer_end = 5,
                                    .per_layer = false,
                                    .direction = b3};
  assert(osmos_adapter_write(p_shared, &ws, err));
  assert(osmos_adapter_check_file(p_shared, "deepseek41", err));
  OsmosAdapter *ad = osmos_adapter_open(p_shared, "deepseek41", DIM, NL, NULL, err);
  assert(ad && ad->rank == R && ad->layer_start == 1 && ad->layer_end == 5);
  assert(ad->sites == (OSMOS_ADAPTER_ATTN | OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_ENGRAM));
  assert(ad->embed_block == -1 && ad->attn_block[0] == -1 && ad->attn_block[3] == 0 && ad->engram_block[3] == 0);
  const OsmosAdapterOverride ov = {.rank = 2};
  uint32_t eff_r = 0;
  assert(osmos_adapter_resolve(ad, &ov, NULL, &eff_r, NULL, NULL, NULL, err) && eff_r == 2);
  osmos_adapter_destroy(ad);

  /* Write per-layer rank-4 adapter with embed and round-trip */
  const OsmosAdapterWriteSpec wp = {.arch = "qwen4exp",
                                    .name = "extracted-perlayer",
                                    .strength = 1.25f,
                                    .sites = OSMOS_ADAPTER_SITES_DEFAULT,
                                    .n_embd = DIM,
                                    .n_layers = NL,
                                    .rank = R,
                                    .layer_start = 0,
                                    .layer_end = NL,
                                    .per_layer = true,
                                    .directions = basis,
                                    .embed_dir = b3};
  assert(osmos_adapter_write(p_per, &wp, err));
  assert(osmos_adapter_check_file(p_per, "qwen4exp", err));
  OsmosAdapter *ap = osmos_adapter_open(p_per, "qwen4exp", DIM, NL, NULL, err);
  assert(ap && ap->rank == R && ap->embed_block == 0 && ap->attn_block[2] != ap->attn_block[3]);
  osmos_adapter_destroy(ap);

  /* A site the family has not: refused by --check and by the load alike, by name; one it has taken */
  static const struct
  {
    const char *arch;
    uint32_t site;
    const char *why; /* NULL: taken */
  } st[] = {{"lfm3", OSMOS_ADAPTER_FFN_SHEXP, "ffn_shexp"},         {"muse-glimmer", OSMOS_ADAPTER_FFN_SHEXP, "ffn_shexp"},
            {"inkling2", OSMOS_ADAPTER_FFN_SHEXP, "ffn_shexp"},     {"inkling2_loop", OSMOS_ADAPTER_ENGRAM, "engram"},
            {"mistral5", OSMOS_ADAPTER_ENGRAM, "engram"},           {"minicpm5_moe", OSMOS_ADAPTER_ENGRAM, "engram"},
            {"mistral5", OSMOS_ADAPTER_FFN_SHEXP, NULL},            {"minicpm5_moe", OSMOS_ADAPTER_FFN_SHEXP, NULL},
            {"deepseek41", OSMOS_ADAPTER_ENGRAM, NULL},             {"qwen4exp", OSMOS_ADAPTER_ENGRAM, NULL},
            {"hy_v4_flash", OSMOS_ADAPTER_FFN_SHEXP | OSMOS_ADAPTER_ENGRAM, NULL}};
  for (size_t i = 0; i < sizeof st / sizeof *st; i++)
  {
    OsmosAdapterWriteSpec wx = wp;
    wx.arch = st[i].arch, wx.sites = OSMOS_ADAPTER_ATTN | st[i].site, wx.per_layer = false, wx.direction = basis;
    assert(osmos_adapter_write(p_site, &wx, err));
    OsmosAdapter *ax = osmos_adapter_open(p_site, st[i].arch, DIM, NL, NULL, err);
    assert(!ax == !!st[i].why && (ax || strstr(err, st[i].why)));
    osmos_adapter_destroy(ax);
    err[0] = 0;
    assert(osmos_adapter_check_file(p_site, st[i].arch, err) == !st[i].why && (!st[i].why || strstr(err, st[i].why)));
  }

  /* Header-only check with model geometry & runtime overrides (osmos-api --check) */
  const OsmosAdapterOverride ok_ov = {.strength = 1.5f, .rank = 2u, .layers = "1:4"};
  assert(osmos_adapter_check_file_with(p_per, "qwen4exp", DIM, NL, &ok_ov, err));
  const OsmosAdapterOverride bad_rank = {.rank = R + 1u};
  assert(!osmos_adapter_check_file_with(p_per, "qwen4exp", DIM, NL, &bad_rank, err));
  const OsmosAdapterOverride bad_layers = {.layers = "2:7"};
  assert(!osmos_adapter_check_file_with(p_per, "qwen4exp", DIM, NL, &bad_layers, err));
  assert(!osmos_adapter_check_file_with(p_per, "qwen4exp", DIM + 1, NL, &ok_ov, err));
  assert(!osmos_adapter_check_file_with(p_per, "qwen4exp", DIM, NL + 1, &ok_ov, err));
  /* Shared file with explicit layer_start/layer_end (1..5): --check rejects overrides outside [lo, hi) */
  const OsmosAdapterOverride out_lo = {.layers = "0:4"};
  const OsmosAdapterOverride out_hi = {.layers = "2:6"};
  const OsmosAdapterOverride in_range = {.rank = 1u, .layers = "2:5"};
  assert(osmos_adapter_check_file_with(p_shared, "deepseek41", DIM, NL, &in_range, err));
  assert(!osmos_adapter_check_file_with(p_shared, "deepseek41", DIM, NL, &out_lo, err));
  assert(!osmos_adapter_check_file_with(p_shared, "deepseek41", DIM, NL, &out_hi, err));
  const OsmosAdapterOverride bad_sh_rank = {.rank = R + 1u};
  assert(!osmos_adapter_check_file_with(p_shared, "deepseek41", DIM, NL, &bad_sh_rank, err));

  /* Refusals: too few prompts, rank > n_harm, rank > n_embd, unknown site bits */
  assert(!osmos_adapter_extract(harm, 1, safe, N, NL, DIM, 1, basis, stats, err));
  assert(!osmos_adapter_extract(harm, 3, safe, N, NL, DIM, 4, basis, stats, err));
  assert(!osmos_adapter_extract(harm, N, safe, N, 1, 2, 3, basis, stats, err));
  {
    OsmosAdapterWriteSpec bad_bits = ws;
    bad_bits.sites = 1u << 20;
    assert(!osmos_adapter_write(p_site, &bad_bits, err));
    /* layer_start without explicit layer_end must preserve layer_start (lo:n_layers), not reset to 0 */
    OsmosAdapterWriteSpec start_only = ws;
    start_only.layer_start = 2;
    start_only.layer_end = 0;
    assert(osmos_adapter_write(p_site, &start_only, err));
    OsmosAdapter *as = osmos_adapter_open(p_site, "deepseek41", DIM, NL, NULL, err);
    assert(as && as->layer_start == 2 && as->layer_end == NL);
    osmos_adapter_destroy(as);
  }

  /* Complement padding at k/D >= 3/4 (D=4, rank=4, got=1) + scale invariance (1e4 & 1e-5) + canonical sign */
  {
    float h4[4 * 4], s4[4 * 4], b4[4 * 4];
    OsmosExtractLayer st4[1];
    for (int i = 0; i < 4; i++)
    {
      for (int d = 0; d < 4; d++)
      {
        h4[i * 4 + d] = (d == 0) ? 1.0f : 0.0f;
        s4[i * 4 + d] = 0.0f;
      }
    }
    assert(osmos_adapter_extract(h4, 4, s4, 4, 1, 4, 4, b4, st4, err));
    assert(st4[0].valid_rank == 1);
    OsmosAdapterWriteSpec w4 = {.arch = "deepseek41",
                                .name = "d4-pad",
                                .strength = 1.0f,
                                .sites = OSMOS_ADAPTER_ATTN,
                                .n_embd = 4,
                                .n_layers = 1,
                                .rank = 4,
                                .direction = b4};
    assert(osmos_adapter_write(p_site, &w4, err));
    OsmosAdapter *a4 = osmos_adapter_open(p_site, "deepseek41", 4, 1, NULL, err);
    assert(a4 && a4->rank == 4);
    osmos_adapter_destroy(a4);

    /* Large (1e4) & tiny (1e-5) residual scales must extract full rank-2 basis with canonical positive max-abs sign */
    const float scales[2] = {1e4f, 1e-5f};
    for (int si = 0; si < 2; si++)
    {
      const float sc = scales[si];
      float hs[4 * 8], ss[4 * 8], bs[2 * 8];
      OsmosExtractLayer sts[1];
      memset(ss, 0, sizeof ss);
      for (int i = 0; i < 4; i++)
      {
        memset(hs + i * 8, 0, 8 * sizeof(float));
        hs[i * 8 + 0] = 2.0f * sc;
        hs[i * 8 + 1] = ((i & 1) ? 1.5f : -1.5f) * sc;
      }
      assert(osmos_adapter_extract(hs, 4, ss, 4, 1, 8, 2, bs, sts, err));
      assert(sts[0].valid_rank == 2);
      int max_d = 0;
      float max_a = 0.0f;
      for (int d = 0; d < 8; d++)
        if (fabsf(bs[8 + d]) > max_a)
          max_a = fabsf(bs[8 + d]), max_d = d;
      assert(bs[8 + max_d] > 0.0f);
    }
  }

  free(basis), free(harm), free(safe);
}

int main(void)
{
  printf("[test_adapter] start\n");
  assert(mkdtemp(dir));
  test_prenorm_rank1_and_overrides();
  test_postnorm_multirank_gram_schmidt();
  test_per_layer_and_refusals();
  test_extract_and_write_roundtrip();
  const char *const files[] = {"ds4_r1.gguf", "mg_norms.gguf", "mg_r4.gguf", "m5_perlayer.gguf", "bad_ortho.gguf",
                               "bad_sites.gguf", "ext_shared.gguf", "ext_perlayer.gguf",
                               "ext_site.gguf"};
  char path[600];
  for (size_t i = 0; i < sizeof files / sizeof *files; i++)
    snprintf(path, sizeof path, "%s/%s", dir, files[i]), unlink(path);
  rmdir(dir);
  printf("[test_adapter] passed\n");
  return 0;
}
