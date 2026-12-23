/* Engine-wide residual-direction adapter loader, post-norm Gram-Schmidt binder, and runtime override resolver */
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/adapter.h"
#include "osmos/model/fnv.h"
#include "osmos/model/qtype.h"
#include "osmos/model/tensor.h"

#define KIND "residual-direction"
#define UNIT_SLACK 1e-3  /* |v|^2 tolerance for unit vectors rounded to F32 */
#define ORTHO_SLACK 1e-3 /* |v_i . v_j| tolerance for mutually orthogonal basis vectors */

static bool text_is(const Gguf *g, const char *key, const char *want)
{
  const GgufKv *kv = gguf_kv(g, key);
  return kv && kv->type == GGUF_STRING && !strcmp(kv->v.s, want);
}

static bool parse_sites(const Gguf *g, uint32_t *out, char *err)
{
  const GgufKv *kv = gguf_kv(g, "adapter.sites");
  if (!kv)
    return *out = OSMOS_ADAPTER_SITES_DEFAULT, true;
  if (kv->type != GGUF_STRING || !kv->v.s[0])
    return osmos_fail(err, "adapter.sites: must be a non-empty comma-separated string");
  uint32_t mask = 0;
  const char *p = kv->v.s;
  for (;;)
  {
    while (*p == ' ' || *p == '\t')
      p++;
    const char *start = p;
    while (*p && *p != ',')
      p++;
    const char *end = p;
    while (end > start && (end[-1] == ' ' || end[-1] == '\t'))
      end--;
    const size_t len = (size_t)(end - start);
    if (!len)
      return osmos_fail(err, "adapter.sites: empty site entry");
    uint32_t bit = 0;
    if (len == 5 && !memcmp(start, "embed", 5))
      bit = OSMOS_ADAPTER_EMBED;
    else if (len == 4 && !memcmp(start, "attn", 4))
      bit = OSMOS_ADAPTER_ATTN;
    else if (len == 3 && !memcmp(start, "ffn", 3))
      bit = OSMOS_ADAPTER_FFN;
    else if (len == 9 && !memcmp(start, "ffn_shexp", 9))
      bit = OSMOS_ADAPTER_FFN_SHEXP;
    else if (len == 6 && !memcmp(start, "engram", 6))
      bit = OSMOS_ADAPTER_ENGRAM;
    else
      return osmos_fail(err, "adapter.sites: unknown site \"%.*s\"", (int)len, start);
    if (mask & bit)
      return osmos_fail(err, "adapter.sites: duplicate site \"%.*s\"", (int)len, start);
    mask |= bit;
    if (!*p)
      break;
    p++;
  }
  if ((mask & OSMOS_ADAPTER_FFN) && (mask & OSMOS_ADAPTER_FFN_SHEXP))
    return osmos_fail(err, "adapter.sites: ffn and ffn_shexp are mutually exclusive");
  *out = mask;
  return true;
}

static bool read_strength(const Gguf *g, float *out, char *err)
{
  const GgufKv *kv = gguf_kv(g, "adapter.strength");
  if (!kv || kv->type != GGUF_FLOAT32 || !isfinite(kv->v.f) || !(kv->v.f > 0.0) ||
      kv->v.f > OSMOS_ADAPTER_STRENGTH_MAX)
    return osmos_fail(err, "adapter.strength: missing, or not a float above 0 and at most %g",
                      (double)OSMOS_ADAPTER_STRENGTH_MAX);
  *out = (float)kv->v.f;
  return true;
}

static bool read_layer_range(const Gguf *g, int n_layers, uint32_t sites, int *lo, int *hi, char *err)
{
  const GgufKv *ks = gguf_kv(g, "adapter.layer_start");
  const GgufKv *ke = gguf_kv(g, "adapter.layer_end");
  int64_t a = 0, b = n_layers;
  if (ks && (ks->type == GGUF_ARRAY || !gguf_int(ks, 0, &a) || a < 0 || a > INT_MAX || (n_layers > 0 && a > n_layers)))
    return osmos_fail(err, "adapter.layer_start: invalid or out of range");
  if (ke && (ke->type == GGUF_ARRAY || !gguf_int(ke, 0, &b) || b < 0 || b > INT_MAX || (n_layers > 0 && b > n_layers)))
    return osmos_fail(err, "adapter.layer_end: invalid or out of range");
  const bool any_layer_site = (sites & ~OSMOS_ADAPTER_EMBED) != 0;
  if ((n_layers > 0 || ke) && (any_layer_site ? (a >= b) : (a > b)))
    return osmos_fail(err, "adapter.layer_start (%lld) / layer_end (%lld): empty or inverted range", (long long)a,
                      (long long)b);
  *lo = (int)a, *hi = (int)b;
  return true;
}

bool osmos_adapter_parse_layers(const char *spec, int n_layers, int *lo, int *hi, char err[OSMOS_ERR])
{
  if (!spec || !spec[0] || !lo || !hi || n_layers < 0)
    return osmos_fail(err, "adapter_layers: invalid arguments");
  const char *colon = strchr(spec, ':');
  if (!colon || colon == spec || !colon[1] || strchr(colon + 1, ':'))
    return osmos_fail(err, "adapter_layers \"%s\": expected lo:hi", spec);
  for (const char *p = spec; p < colon; p++)
    if (!isdigit((unsigned char)*p))
      return osmos_fail(err, "adapter_layers \"%s\": expected non-negative integers lo:hi", spec);
  for (const char *p = colon + 1; *p; p++)
    if (!isdigit((unsigned char)*p))
      return osmos_fail(err, "adapter_layers \"%s\": expected non-negative integers lo:hi", spec);
  errno = 0;
  char *e1 = NULL, *e2 = NULL;
  const long a = strtol(spec, &e1, 10), b = strtol(colon + 1, &e2, 10);
  if (errno || e1 != colon || *e2 || a < 0 || b > n_layers || a >= b)
    return osmos_fail(err, "adapter_layers \"%s\": must satisfy 0 <= lo < hi <= %d", spec, n_layers);
  *lo = (int)a, *hi = (int)b;
  return true;
}

static bool check_basis(const float *v, uint32_t rank, int D, const char *what, char *err)
{
  for (uint32_t k = 0; k < rank; k++)
  {
    const float *rk = v + (size_t)k * (size_t)D;
    double ss = 0.0;
    for (int i = 0; i < D; i++)
    {
      if (!isfinite(rk[i]))
        return osmos_fail(err, "%s: non-finite value", what);
      ss += (double)rk[i] * (double)rk[i];
    }
    if (fabs(ss - 1.0) > UNIT_SLACK)
      return osmos_fail(err, "%s: row %u not of unit length (|v|^2=%.6g)", what, k, ss);
    for (uint32_t j = 0; j < k; j++)
    {
      const float *rj = v + (size_t)j * (size_t)D;
      double d = 0.0;
      for (int i = 0; i < D; i++)
        d += (double)rk[i] * (double)rj[i];
      if (fabs(d) > ORTHO_SLACK)
        return osmos_fail(err, "%s: rows %u and %u not orthogonal (dot=%.6g)", what, j, k, d);
    }
  }
  return true;
}

/* Fold post-norm p into orthonormal basis r[rank][D]: Modified Gram-Schmidt of {p * r_0, ..., p * r_{rank-1}} in f64.
   Prefix-nested: columns 0..K-1 depend only on r_0..r_{K-1}, so runtime --adapter-rank K slicing is exact. */
static bool fold_post_norm(const Gguf *model, const GgufTensor *norm, const float *r, uint32_t rank, int D, float *dst,
                           char *err)
{
  uint64_t np = 0;
  float *p = tensor_f32(model, norm, &np);
  if (!p)
    return osmos_fail(err, "%s: failed to read post-norm weights", norm->name);
  if (np != (uint64_t)D)
    return free(p), osmos_fail(err, "%s: post-norm has %llu values, expected %d", norm->name, (unsigned long long)np, D);
  double *tmp = malloc((size_t)rank * (size_t)D * sizeof *tmp);
  if (!tmp)
    return free(p), osmos_fail(err, "out of memory");
  bool ok = true;
  for (uint32_t k = 0; ok && k < rank; k++)
  {
    double *qk = tmp + (size_t)k * (size_t)D;
    const float *rk = r + (size_t)k * (size_t)D;
    for (int i = 0; i < D; i++)
      qk[i] = (double)rk[i] * (double)p[i];
    /* Two-pass Modified Gram-Schmidt (DGKS) for < 1e-14 orthogonality even under ill-conditioned post-norms */
    for (int pass = 0; pass < 2; pass++)
      for (uint32_t j = 0; j < k; j++)
      {
        const double *qj = tmp + (size_t)j * (size_t)D;
        double d = 0.0;
        for (int i = 0; i < D; i++)
          d += qj[i] * qk[i];
        for (int i = 0; i < D; i++)
          qk[i] -= d * qj[i];
      }
    double ss = 0.0;
    for (int i = 0; i < D; i++)
      ss += qk[i] * qk[i];
    if (!isfinite(ss) || !(ss > 1e-18))
      ok = osmos_fail(err, "%s: leaves adapter direction %u no length", norm->name, k);
    else
    {
      const double inv = 1.0 / sqrt(ss);
      float *out = dst + (size_t)k * (size_t)D;
      for (int i = 0; i < D; i++)
      {
        qk[i] *= inv;
        out[i] = (float)qk[i];
      }
    }
  }
  free(tmp);
  free(p);
  if (ok)
    ok = check_basis(dst, rank, D, norm->name, err);
  return ok;
}

static bool inspect_tensors(const Gguf *g, int n_embd, int n_layers, uint32_t sites, bool *per_layer, uint32_t *rank,
                            const GgufTensor **t_main, const GgufTensor **t_emb, char *err)
{
  const GgufTensor *td = gguf_tensor(g, "direction");
  const GgufTensor *tds = gguf_tensor(g, "directions");
  const GgufTensor *te = gguf_tensor(g, "embed_direction");
  if (td && tds)
    return osmos_fail(err, "adapter has both \"direction\" and \"directions\"");
  if (!td && !tds)
    return osmos_fail(err, "an adapter's tensor must be \"direction\" or \"directions\" (F32)");
  if (td)
  {
    if (g->n_tensors != 1 || td->type != QTYPE_F32 || (td->n_dims != 1 && td->n_dims != 2))
      return osmos_fail(err, "an adapter's one tensor is \"direction\", F32 [n_embd] or [n_embd, rank]");
    if (!td->dims[0] || td->dims[0] > (uint64_t)INT_MAX)
      return osmos_fail(err, "direction: invalid width %llu", (unsigned long long)td->dims[0]);
    if (n_embd > 0 && td->dims[0] != (uint64_t)n_embd)
      return osmos_fail(err, "direction: width %llu, expected %d", (unsigned long long)td->dims[0], n_embd);
    const uint64_t r = td->n_dims == 2 ? td->dims[1] : 1u;
    if (!r || r > OSMOS_ADAPTER_MAX_RANK || r > td->dims[0])
      return osmos_fail(err, "direction: rank %llu outside 1..%u (or exceeds width)", (unsigned long long)r,
                        OSMOS_ADAPTER_MAX_RANK);
    *per_layer = false, *rank = (uint32_t)r, *t_main = td, *t_emb = NULL;
    return true;
  }
  if (tds->type != QTYPE_F32 || (tds->n_dims != 2 && tds->n_dims != 3))
    return osmos_fail(err, "directions: must be F32 [n_embd, n_layers] or [n_embd, rank, n_layers]");
  if (!tds->dims[0] || tds->dims[0] > (uint64_t)INT_MAX)
    return osmos_fail(err, "directions: invalid width %llu", (unsigned long long)tds->dims[0]);
  if (n_embd > 0 && tds->dims[0] != (uint64_t)n_embd)
    return osmos_fail(err, "directions: width %llu, expected %d", (unsigned long long)tds->dims[0], n_embd);
  const uint64_t r = tds->n_dims == 3 ? tds->dims[1] : 1u;
  const uint64_t nl = tds->n_dims == 3 ? tds->dims[2] : tds->dims[1];
  if (!r || r > OSMOS_ADAPTER_MAX_RANK || r > tds->dims[0])
    return osmos_fail(err, "directions: rank %llu outside 1..%u (or exceeds width)", (unsigned long long)r,
                      OSMOS_ADAPTER_MAX_RANK);
  if (!nl || nl > (uint64_t)INT_MAX)
    return osmos_fail(err, "directions: invalid layer count %llu", (unsigned long long)nl);
  if (n_layers > 0 && nl != (uint64_t)n_layers)
    return osmos_fail(err, "directions: %llu layers, expected %d", (unsigned long long)nl, n_layers);
  const size_t want_n = te ? 2u : 1u;
  if (g->n_tensors != want_n)
    return osmos_fail(err, "directions: unexpected extra tensors in adapter");
  if ((sites & OSMOS_ADAPTER_EMBED) && !te)
    return osmos_fail(err, "directions: embed site active without \"embed_direction\" tensor");
  if (te)
  {
    const uint64_t er = te->n_dims == 2 ? te->dims[1] : 1u;
    if (te->type != QTYPE_F32 || (te->n_dims != 1 && te->n_dims != 2) || te->dims[0] != tds->dims[0] || er != r)
      return osmos_fail(err, "embed_direction: must be F32 [%llu, %u]", (unsigned long long)tds->dims[0], (unsigned)r);
  }
  *per_layer = true, *rank = (uint32_t)r, *t_main = tds, *t_emb = te;
  return true;
}

/* the sites a family writes its residual at: any other named in a file is refused, never run as nothing */
static uint32_t family_sites(const char *arch)
{
  static const struct
  {
    const char *arch;
    uint32_t more; /* past embed, attn and ffn, every family's */
  } tab[] = {
      {"muse-glimmer", 0u},
      {"lfm3", 0u},
      {"inkling2", 0u},
      {"inkling2_loop", 0u},
      {"mistral5", OSMOS_ADAPTER_FFN_SHEXP},
      {"minicpm5_moe", OSMOS_ADAPTER_FFN_SHEXP},
      {"deepseek41", OSMOS_ADAPTER_FFN_SHEXP | OSMOS_ADAPTER_ENGRAM},
      {"qwen4exp", OSMOS_ADAPTER_FFN_SHEXP | OSMOS_ADAPTER_ENGRAM},
      {"hy_v4_flash", OSMOS_ADAPTER_FFN_SHEXP | OSMOS_ADAPTER_ENGRAM},
  };
  for (size_t i = 0; arch && i < sizeof tab / sizeof *tab; i++)
    if (!strcmp(arch, tab[i].arch))
      return OSMOS_ADAPTER_SITES_DEFAULT | tab[i].more;
  return OSMOS_ADAPTER_SITES_DEFAULT;
}

static bool check_sites(const char *arch, uint32_t sites, char *err)
{
  const uint32_t none = sites & ~family_sites(arch);
  return !none || osmos_fail(err, "adapter.sites: %s has no %s to project", arch ? arch : "(none)",
                             none & OSMOS_ADAPTER_FFN_SHEXP ? "shared expert (ffn_shexp)" : "Engram (engram)");
}

static bool check_header_common(const Gguf *g, const char *arch, int n_embd, int n_layers, float *strength,
                                uint32_t *sites, int *lo, int *hi, bool *per_layer, uint32_t *rank,
                                const GgufTensor **t_main, const GgufTensor **t_emb, char *err)
{
  if (!text_is(g, "general.type", "adapter"))
    return osmos_fail(err, "not an adapter file (general.type != \"adapter\")");
  const char *farch = gguf_arch(g);
  if (!farch || !farch[0])
    return osmos_fail(err, "adapter: missing general.architecture");
  if (arch && strcmp(farch, arch) != 0)
    return osmos_fail(err, "not a %s adapter (file is %s)", arch, farch);
  if (text_is(g, "adapter.type", "lora"))
    return osmos_fail(err, "a LoRA file: convert it to a \"" KIND "\" adapter first");
  if (!text_is(g, "adapter.type", KIND))
    return osmos_fail(err, "adapter.type: not \"" KIND "\"");
  if (!read_strength(g, strength, err) || !parse_sites(g, sites, err) || !read_layer_range(g, n_layers, *sites, lo, hi, err))
    return false;
  if (!check_sites(farch, *sites, err))
    return false;
  if (!inspect_tensors(g, n_embd, n_layers, *sites, per_layer, rank, t_main, t_emb, err))
    return false;
  if (*per_layer && n_layers <= 0)
  {
    const int nl = (int)((*t_main)->n_dims == 3 ? (*t_main)->dims[2] : (*t_main)->dims[1]);
    if (!gguf_kv(g, "adapter.layer_end"))
      *hi = nl;
    const bool any_layer_site = (*sites & ~OSMOS_ADAPTER_EMBED) != 0;
    if (*lo > nl || *hi > nl || (any_layer_site ? (*lo >= *hi) : (*lo > *hi)))
      return osmos_fail(err, "adapter.layer_start (%d) / layer_end (%d): outside directions layer count %d", *lo, *hi,
                        nl);
  }
  return true;
}

bool osmos_adapter_check_file_with(const char *path, const char *arch, int n_embd, int n_layers,
                                   const OsmosAdapterOverride *ov, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!path || !path[0])
    return osmos_fail(err, "adapter: no file path");
  Gguf *g = gguf_header(path, err);
  if (!g)
    return false;
  float s = 0;
  uint32_t sites = 0, rank = 0;
  int lo = 0, hi = 0;
  bool per_layer = false;
  const GgufTensor *tm = NULL, *te = NULL;
  bool ok = check_header_common(g, arch, n_embd, n_layers, &s, &sites, &lo, &hi, &per_layer, &rank, &tm, &te, err);
  if (ok && ov)
  {
    const int eff_layers =
        n_layers > 0 ? n_layers : (per_layer ? (int)(tm->n_dims == 3 ? tm->dims[2] : tm->dims[1]) : 0);
    if (ov->strength != 0.0f &&
        (!isfinite(ov->strength) || !(ov->strength > 0.0f) || ov->strength > OSMOS_ADAPTER_STRENGTH_MAX))
      ok = osmos_fail(err, "adapter_strength: %g outside (0, %g]", (double)ov->strength,
                      (double)OSMOS_ADAPTER_STRENGTH_MAX);
    else if (ov->rank != 0u && ov->rank > rank)
      ok = osmos_fail(err, "adapter_rank: %u exceeds adapter file rank %u", ov->rank, rank);
    else if (ov->layers && ov->layers[0])
    {
      int olo = 0, ohi = 0;
      ok = osmos_adapter_parse_layers(ov->layers, eff_layers > 0 ? eff_layers : INT_MAX, &olo, &ohi, err);
      if (ok && (sites & ~OSMOS_ADAPTER_EMBED) != 0 && (olo < lo || (hi > 0 && ohi > hi)))
        ok = osmos_fail(err, "adapter_layers %d:%d: outside file's populated range %d:%d", olo, ohi, lo,
                        hi > 0 ? hi : eff_layers);
    }
  }
  gguf_destroy(g);
  return ok;
}

bool osmos_adapter_check_file(const char *path, const char *arch, char err[OSMOS_ERR])
{
  return osmos_adapter_check_file_with(path, arch, 0, 0, NULL, err);
}

static uint64_t hash_effective(const OsmosAdapter *ad, float strength, uint32_t rank, int lo, int hi)
{
  uint64_t h = FNV_SEED;
  const uint32_t meta[5] = {(uint32_t)ad->n_embd, (uint32_t)ad->n_layers, rank, ad->sites,
                            (uint32_t)(lo >= 0 ? lo : 0)};
  const uint32_t hi_u = (uint32_t)(hi >= 0 ? hi : 0);
  h = fnv(meta, sizeof meta, h);
  h = fnv(&hi_u, sizeof hi_u, h);
  h = fnv(&strength, sizeof strength, h);
  const size_t stride = (size_t)ad->rank * (size_t)ad->n_embd;
  const size_t keep = (size_t)rank * (size_t)ad->n_embd * sizeof(float);
  const int32_t eb = ad->embed_block;
  h = fnv(&eb, sizeof eb, h);
  if (eb >= 0)
    h = fnv(ad->rows + (size_t)eb * stride, keep, h);
  for (int l = lo; l < hi; l++)
  {
    const int32_t bs[3] = {ad->attn_block[l], ad->ffn_block[l], ad->engram_block[l]};
    h = fnv(bs, sizeof bs, h);
    for (int s = 0; s < 3; s++)
      if (bs[s] >= 0)
        h = fnv(ad->rows + (size_t)bs[s] * stride, keep, h);
  }
  return h;
}

bool osmos_adapter_resolve(const OsmosAdapter *ad, const OsmosAdapterOverride *ov, float *strength, uint32_t *rank,
                           int *lo, int *hi, uint64_t *identity, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!ad)
    return osmos_fail(err, "adapter: NULL adapter");
  float s = ad->strength;
  uint32_t r = ad->rank;
  int a = ad->layer_start, b = ad->layer_end;
  if (ov)
  {
    if (ov->strength != 0.0f)
    {
      if (!isfinite(ov->strength) || !(ov->strength > 0.0f) || ov->strength > OSMOS_ADAPTER_STRENGTH_MAX)
        return osmos_fail(err, "adapter_strength: %g outside (0, %g]", (double)ov->strength,
                          (double)OSMOS_ADAPTER_STRENGTH_MAX);
      s = ov->strength;
    }
    if (ov->rank != 0u)
    {
      if (ov->rank > ad->rank)
        return osmos_fail(err, "adapter_rank: %u exceeds adapter file rank %u", ov->rank, ad->rank);
      r = ov->rank;
    }
    if (ov->layers && ov->layers[0])
    {
      if (!osmos_adapter_parse_layers(ov->layers, ad->n_layers, &a, &b, err))
        return false;
      /* Verify any per-layer direction blocks in [a, b) were actually populated */
      for (int l = a; l < b; l++)
      {
        const bool want_a = (ad->sites & OSMOS_ADAPTER_ATTN) != 0;
        const bool want_f = (ad->sites & (OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_FFN_SHEXP)) != 0;
        const bool want_e = (ad->sites & OSMOS_ADAPTER_ENGRAM) != 0;
        if ((want_a && ad->attn_block[l] < 0) || (want_f && ad->ffn_block[l] < 0) || (want_e && ad->engram_block[l] < 0))
          return osmos_fail(err, "adapter_layers %d:%d: layer %d outside file's populated range %d:%d", a, b, l,
                            ad->layer_start, ad->layer_end);
      }
    }
  }
  if (strength)
    *strength = s;
  if (rank)
    *rank = r;
  if (lo)
    *lo = a;
  if (hi)
    *hi = b;
  if (identity)
    *identity = hash_effective(ad, s, r, a, b);
  return true;
}

void osmos_adapter_destroy(OsmosAdapter *a)
{
  if (!a)
    return;
  free(a->attn_block);
  free(a->ffn_block);
  free(a->engram_block);
  free(a->rows);
  free(a);
}

OsmosAdapter *osmos_adapter_create(const Gguf *file, const char *arch, int n_embd, int n_layers,
                                   const OsmosAdapterPostNorms *norms, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!file || !arch || n_embd <= 0 || n_layers <= 0 || n_layers > INT_MAX / 4)
    return osmos_fail(err, "osmos_adapter_create: invalid arguments"), NULL;
  float strength = 0.0f;
  uint32_t sites = 0, rank = 0;
  int lo = 0, hi = n_layers;
  bool per_layer = false;
  const GgufTensor *t_main = NULL, *t_emb = NULL;
  if (!check_header_common(file, arch, n_embd, n_layers, &strength, &sites, &lo, &hi, &per_layer, &rank, &t_main,
                           &t_emb, err))
    return NULL;

  const size_t blk_elems = (size_t)rank * (size_t)n_embd;
  float *raw_main = malloc(per_layer ? blk_elems * (size_t)n_layers * sizeof(float) : blk_elems * sizeof(float));
  float *raw_emb = t_emb ? malloc(blk_elems * sizeof(float)) : NULL;
  if (!raw_main || (t_emb && !raw_emb))
    return free(raw_main), free(raw_emb), osmos_fail(err, "out of memory"), NULL;

  bool ok = tensor_read(file, t_main, raw_main) || osmos_fail(err, "%s: file read failed", t_main->name);
  if (ok && t_emb)
    ok = tensor_read(file, t_emb, raw_emb) || osmos_fail(err, "%s: file read failed", t_emb->name);
  if (ok && !per_layer)
    ok = check_basis(raw_main, rank, n_embd, "direction", err);
  if (ok && per_layer)
  {
    if (t_emb)
      ok = check_basis(raw_emb, rank, n_embd, "embed_direction", err);
    for (int l = lo; ok && l < hi; l++)
      ok = check_basis(raw_main + (size_t)l * blk_elems, rank, n_embd, "directions", err);
  }
  if (!ok)
    return free(raw_main), free(raw_emb), NULL;

  /* Count unique GPU blocks needed */
  const bool want_emb = (sites & OSMOS_ADAPTER_EMBED) != 0;
  const bool want_attn = (sites & OSMOS_ADAPTER_ATTN) != 0;
  const bool want_ffn = (sites & (OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_FFN_SHEXP)) != 0;
  const bool want_eng = (sites & OSMOS_ADAPTER_ENGRAM) != 0;
  const uint32_t max_blocks = 1u + 3u * (uint32_t)n_layers;
  if (blk_elems > SIZE_MAX / (size_t)max_blocks / sizeof(float))
    return free(raw_main), free(raw_emb), osmos_fail(err, "adapter: allocation size overflow"), NULL;

  OsmosAdapter *a = calloc(1, sizeof *a);
  if (!a || !(a->attn_block = malloc((size_t)n_layers * sizeof *a->attn_block)) ||
      !(a->ffn_block = malloc((size_t)n_layers * sizeof *a->ffn_block)) ||
      !(a->engram_block = malloc((size_t)n_layers * sizeof *a->engram_block)) ||
      !(a->rows = malloc((size_t)max_blocks * blk_elems * sizeof *a->rows)))
    return free(raw_main), free(raw_emb), osmos_adapter_destroy(a), osmos_fail(err, "out of memory"), NULL;

  a->n_embd = n_embd, a->n_layers = n_layers, a->rank = rank, a->strength = strength;
  a->sites = sites, a->layer_start = lo, a->layer_end = hi, a->embed_block = -1;
  for (int l = 0; l < n_layers; l++)
    a->attn_block[l] = a->ffn_block[l] = a->engram_block[l] = -1;

  uint32_t nb = 0;
  int32_t shared_base = -1;
  if (!per_layer)
  {
    shared_base = (int32_t)nb++;
    memcpy(a->rows + (size_t)shared_base * blk_elems, raw_main, blk_elems * sizeof(float));
    if (want_emb)
      a->embed_block = shared_base;
  }
  else if (want_emb)
  {
    a->embed_block = (int32_t)nb++;
    memcpy(a->rows + (size_t)a->embed_block * blk_elems, raw_emb, blk_elems * sizeof(float));
  }

  for (int l = lo; ok && l < hi; l++)
  {
    const float *base_l = per_layer ? (raw_main + (size_t)l * blk_elems) : raw_main;
    int32_t plain_l = per_layer ? -1 : shared_base;
    const GgufTensor *an = (norms && norms->attn) ? norms->attn[l] : NULL;
    const GgufTensor *fn = (norms && norms->ffn) ? norms->ffn[l] : NULL;

    if (want_attn)
    {
      if (an)
      {
        a->attn_block[l] = (int32_t)nb++;
        ok = fold_post_norm(norms->model, an, base_l, rank, n_embd, a->rows + (size_t)a->attn_block[l] * blk_elems, err);
      }
      else
      {
        if (plain_l < 0)
        {
          plain_l = (int32_t)nb++;
          memcpy(a->rows + (size_t)plain_l * blk_elems, base_l, blk_elems * sizeof(float));
        }
        a->attn_block[l] = plain_l;
      }
    }
    if (ok && want_ffn)
    {
      if (fn)
      {
        a->ffn_block[l] = (int32_t)nb++;
        ok = fold_post_norm(norms->model, fn, base_l, rank, n_embd, a->rows + (size_t)a->ffn_block[l] * blk_elems, err);
      }
      else
      {
        if (plain_l < 0)
        {
          plain_l = (int32_t)nb++;
          memcpy(a->rows + (size_t)plain_l * blk_elems, base_l, blk_elems * sizeof(float));
        }
        a->ffn_block[l] = plain_l;
      }
    }
    if (ok && want_eng)
    {
      if (plain_l < 0)
      {
        plain_l = (int32_t)nb++;
        memcpy(a->rows + (size_t)plain_l * blk_elems, base_l, blk_elems * sizeof(float));
      }
      a->engram_block[l] = plain_l;
    }
  }

  free(raw_main);
  free(raw_emb);
  if (!ok)
    return osmos_adapter_destroy(a), NULL;
  a->n_blocks = nb;
  a->identity = hash_effective(a, a->strength, a->rank, a->layer_start, a->layer_end);
  return a;
}

OsmosAdapter *osmos_adapter_open(const char *path, const char *arch, int n_embd, int n_layers,
                                 const OsmosAdapterPostNorms *norms, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!path || !path[0])
    return osmos_fail(err, "osmos_adapter_open: no path"), NULL;
  Gguf *g = gguf_create(path, err);
  if (!g)
    return NULL;
  OsmosAdapter *a = osmos_adapter_create(g, arch, n_embd, n_layers, norms, err);
  gguf_destroy(g);
  return a;
}
