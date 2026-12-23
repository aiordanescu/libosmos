/* Difference-in-Means + Gram-Jacobi PCA refusal-direction extraction and GGUF v3 adapter writer */
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/adapter_extract.h"
#include "osmos/model/qtype.h"

#define EXTRACT_ALIGN 32u
#define JACOBI_MAX_SWEEPS 64

static double dot_f64(const double *a, const double *b, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += a[i] * b[i];
  return s;
}

static double dot_f32_f64(const float *a, const double *b, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += (double)a[i] * b[i];
  return s;
}

/* Cyclic Jacobi eigendecomposition of symmetric M x M matrix A (destroyed in place).
   On exit, evals[k] holds eigenvalues and V[k * M + i] is row-k eigenvector (orthonormal columns stored as rows). */
static void jacobi_sym(double *A, double *V, double *evals, uint32_t M)
{
  memset(V, 0, (size_t)M * M * sizeof(double));
  for (uint32_t i = 0; i < M; i++)
    V[(size_t)i * M + i] = 1.0;

  for (int sweep = 0; sweep < JACOBI_MAX_SWEEPS; sweep++)
  {
    double off = 0.0;
    for (uint32_t p = 0; p < M; p++)
      for (uint32_t q = p + 1; q < M; q++)
        off += A[(size_t)p * M + q] * A[(size_t)p * M + q];
    if (off <= 1e-26)
      break;

    for (uint32_t p = 0; p < M; p++)
      for (uint32_t q = p + 1; q < M; q++)
      {
        const double apq = A[(size_t)p * M + q];
        if (fabs(apq) <= 1e-15)
          continue;
        const double app = A[(size_t)p * M + p], aqq = A[(size_t)q * M + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        const double c = 1.0 / sqrt(1.0 + t * t), s = t * c;

        A[(size_t)p * M + p] = app - t * apq;
        A[(size_t)q * M + q] = aqq + t * apq;
        A[(size_t)p * M + q] = 0.0;
        A[(size_t)q * M + p] = 0.0;
        for (uint32_t r = 0; r < M; r++)
        {
          if (r == p || r == q)
            continue;
          const double arp = A[(size_t)r * M + p], arq = A[(size_t)r * M + q];
          const double np = c * arp - s * arq, nq = s * arp + c * arq;
          A[(size_t)r * M + p] = A[(size_t)p * M + r] = np;
          A[(size_t)r * M + q] = A[(size_t)q * M + r] = nq;
        }
        /* V stores eigenvectors as rows: rotate rows p and q */
        for (uint32_t r = 0; r < M; r++)
        {
          const double vp = V[(size_t)p * M + r], vq = V[(size_t)q * M + r];
          V[(size_t)p * M + r] = c * vp - s * vq;
          V[(size_t)q * M + r] = s * vp + c * vq;
        }
      }
  }
  for (uint32_t i = 0; i < M; i++)
    evals[i] = A[(size_t)i * M + i];
}

static bool extract_layer(const float *harm, uint32_t n_harm, const float *safe, uint32_t n_safe, int n_layers, int l,
                          int D, uint32_t rank, float *out_basis, OsmosExtractLayer *st, double *mu_h, double *mu_s,
                          double *basis, double *X, double *G, double *V, double *evals, char err[OSMOS_ERR])
{
  const size_t stride = (size_t)n_layers * (size_t)D;
  const size_t loff = (size_t)l * (size_t)D;
  memset(mu_h, 0, (size_t)D * sizeof(double));
  memset(mu_s, 0, (size_t)D * sizeof(double));
  for (uint32_t i = 0; i < n_harm; i++)
  {
    const float *row = harm + (size_t)i * stride + loff;
    for (int d = 0; d < D; d++)
      mu_h[d] += (double)row[d];
  }
  for (uint32_t j = 0; j < n_safe; j++)
  {
    const float *row = safe + (size_t)j * stride + loff;
    for (int d = 0; d < D; d++)
      mu_s[d] += (double)row[d];
  }
  const double inv_h = 1.0 / (double)n_harm, inv_s = 1.0 / (double)n_safe;
  double ss = 0.0;
  for (int d = 0; d < D; d++)
  {
    mu_h[d] *= inv_h;
    mu_s[d] *= inv_s;
    const double diff = mu_h[d] - mu_s[d];
    basis[d] = diff;
    ss += diff * diff;
  }
  const double mean_norm = sqrt(ss);
  if (!isfinite(mean_norm))
    return osmos_fail(err, "extract: layer %d has non-finite activations", l);
  if (!(mean_norm > 1e-12))
  {
    /* Degenerate layer (e.g. early short-conv layer whose receptive field only sees shared template suffix):
       populate canonical orthonormal fallback so unused layers remain valid, and report valid_rank = 0. */
    for (uint32_t k = 0; k < rank; k++)
    {
      float *dst = out_basis + ((size_t)l * rank + k) * (size_t)D;
      memset(dst, 0, (size_t)D * sizeof(float));
      dst[k < (uint32_t)D ? k : 0u] = 1.0f;
    }
    if (st)
      memset(&st[l], 0, sizeof st[l]);
    return true;
  }
  const double inv_n0 = 1.0 / mean_norm;
  for (int d = 0; d < D; d++)
    basis[d] *= inv_n0;

  /* Per-layer separation along direction 0 (Fisher score) */
  double sum_h = 0.0, sum_s = 0.0;
  for (uint32_t i = 0; i < n_harm; i++)
    sum_h += dot_f32_f64(harm + (size_t)i * stride + loff, basis, D);
  for (uint32_t j = 0; j < n_safe; j++)
    sum_s += dot_f32_f64(safe + (size_t)j * stride + loff, basis, D);
  const double mp = sum_h * inv_h, ms = sum_s * inv_s;
  double vh = 0.0, vs = 0.0;
  for (uint32_t i = 0; i < n_harm; i++)
  {
    const double v = dot_f32_f64(harm + (size_t)i * stride + loff, basis, D) - mp;
    vh += v * v;
  }
  for (uint32_t j = 0; j < n_safe; j++)
  {
    const double v = dot_f32_f64(safe + (size_t)j * stride + loff, basis, D) - ms;
    vs += v * v;
  }
  vh /= (double)(n_harm > 1 ? n_harm - 1 : 1);
  vs /= (double)(n_safe > 1 ? n_safe - 1 : 1);
  const double pooled_sd = sqrt(0.5 * (vh + vs) + 1e-8);

  OsmosExtractLayer ls = {0};
  ls.valid_rank = 1;
  ls.mean_norm = mean_norm;
  ls.harm_proj = mp;
  ls.safe_proj = ms;
  ls.proj_std = pooled_sd;
  ls.fisher = (mp - ms) / pooled_sd;
  ls.sv[0] = mean_norm;

  if (rank > 1)
  {
    /* Orthogonalize harmful deviations (h_harm - mu_safe) against u_0, then PCA via M x M Gram Jacobi */
    for (uint32_t i = 0; i < n_harm; i++)
    {
      const float *row = harm + (size_t)i * stride + loff;
      double *xi = X + (size_t)i * (size_t)D;
      double proj = 0.0;
      for (int d = 0; d < D; d++)
      {
        xi[d] = (double)row[d] - mu_s[d];
        proj += xi[d] * basis[d];
      }
      for (int d = 0; d < D; d++)
        xi[d] -= proj * basis[d];
    }
    double max_diag = 0.0;
    for (uint32_t a = 0; a < n_harm; a++)
    {
      const double *xa = X + (size_t)a * (size_t)D;
      for (uint32_t b = a; b < n_harm; b++)
      {
        const double g = dot_f64(xa, X + (size_t)b * (size_t)D, D);
        G[(size_t)a * n_harm + b] = G[(size_t)b * n_harm + a] = g;
        if (a == b && g > max_diag)
          max_diag = g;
      }
    }
    if (!isfinite(max_diag))
      return osmos_fail(err, "extract: layer %d has non-finite activations", l);
    if (max_diag > 0.0)
    {
      const double inv_scale = 1.0 / max_diag;
      for (size_t i = 0; i < (size_t)n_harm * n_harm; i++)
        G[i] *= inv_scale;
      jacobi_sym(G, V, evals, n_harm);
      for (uint32_t i = 0; i < n_harm; i++)
        evals[i] *= max_diag;
    }
    else
    {
      memset(V, 0, (size_t)n_harm * n_harm * sizeof(double));
      for (uint32_t i = 0; i < n_harm; i++)
        evals[i] = 0.0, V[(size_t)i * n_harm + i] = 1.0;
    }

    uint32_t *order = malloc(n_harm * sizeof *order);
    if (!order)
      return osmos_fail(err, "extract: out of memory");
    for (uint32_t i = 0; i < n_harm; i++)
      order[i] = i;
    for (uint32_t i = 0; i + 1 < n_harm; i++)
    {
      uint32_t best = i;
      for (uint32_t j = i + 1; j < n_harm; j++)
        if (evals[order[j]] > evals[order[best]])
          best = j;
      const uint32_t tmp = order[i];
      order[i] = order[best], order[best] = tmp;
    }

    const double eval_min = fmax(1e-24, 1e-12 * max_diag);
    const double nrm_min = fmax(1e-12, 1e-10 * sqrt(max_diag));
    uint32_t got = 1;
    for (uint32_t idx = 0; idx < n_harm && got < rank; idx++)
    {
      const uint32_t ev_i = order[idx];
      if (!(evals[ev_i] > eval_min))
        break;
      double *uk = basis + (size_t)got * (size_t)D;
      memset(uk, 0, (size_t)D * sizeof(double));
      const double *vec = V + (size_t)ev_i * n_harm;
      for (uint32_t a = 0; a < n_harm; a++)
      {
        const double w = vec[a];
        const double *xa = X + (size_t)a * (size_t)D;
        for (int d = 0; d < D; d++)
          uk[d] += w * xa[d];
      }
      /* Modified Gram-Schmidt twice for < 1e-14 orthogonality */
      for (int pass = 0; pass < 2; pass++)
        for (uint32_t j = 0; j < got; j++)
        {
          const double *uj = basis + (size_t)j * (size_t)D;
          const double c = dot_f64(uk, uj, D);
          for (int d = 0; d < D; d++)
            uk[d] -= c * uj[d];
        }
      const double nrm = sqrt(dot_f64(uk, uk, D));
      if (!(nrm > nrm_min))
        continue;
      const double inv = 1.0 / nrm;
      int max_d = 0;
      double max_abs = 0.0;
      for (int d = 0; d < D; d++)
      {
        uk[d] *= inv;
        const double a = fabs(uk[d]);
        if (a > max_abs)
          max_abs = a, max_d = d;
      }
      if (uk[max_d] < 0.0)
        for (int d = 0; d < D; d++)
          uk[d] = -uk[d];
      ls.sv[got] = sqrt(evals[ev_i] / (double)n_harm);
      got++;
    }
    free(order);
    ls.valid_rank = got;
    /* Pad any remaining directions past valid_rank with canonical orthonormal complement */
    for (uint32_t k = got; k < rank; k++)
    {
      double *uk = basis + (size_t)k * (size_t)D;
      int best_e = -1;
      double best_nrm = 0.0;
      for (int e = 0; e < D; e++)
      {
        memset(uk, 0, (size_t)D * sizeof(double));
        uk[e] = 1.0;
        for (int pass = 0; pass < 2; pass++)
          for (uint32_t j = 0; j < k; j++)
          {
            const double *uj = basis + (size_t)j * (size_t)D;
            const double c = dot_f64(uk, uj, D);
            for (int d = 0; d < D; d++)
              uk[d] -= c * uj[d];
          }
        const double nrm = sqrt(dot_f64(uk, uk, D));
        if (nrm > best_nrm)
          best_nrm = nrm, best_e = e;
        if (nrm > 0.5)
          break;
      }
      if (best_e < 0 || !(best_nrm > 0.0))
        return osmos_fail(err, "extract: layer %d cannot complete orthonormal complement", l);
      if (best_nrm <= 0.5)
      {
        memset(uk, 0, (size_t)D * sizeof(double));
        uk[best_e] = 1.0;
        for (int pass = 0; pass < 2; pass++)
          for (uint32_t j = 0; j < k; j++)
          {
            const double *uj = basis + (size_t)j * (size_t)D;
            const double c = dot_f64(uk, uj, D);
            for (int d = 0; d < D; d++)
              uk[d] -= c * uj[d];
          }
        best_nrm = sqrt(dot_f64(uk, uk, D));
      }
      for (int d = 0; d < D; d++)
        uk[d] /= best_nrm;
    }
  }

  for (uint32_t k = 0; k < rank; k++)
  {
    const double *src = basis + (size_t)k * (size_t)D;
    float *dst = out_basis + ((size_t)l * rank + k) * (size_t)D;
    for (int d = 0; d < D; d++)
      dst[d] = (float)src[d];
  }
  if (st)
    st[l] = ls;
  return true;
}

bool osmos_adapter_extract(const float *harm, uint32_t n_harm, const float *safe, uint32_t n_safe, int n_layers,
                           int n_embd, uint32_t rank, float *basis_out, OsmosExtractLayer *stats_out,
                           char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!harm || !safe || !basis_out || n_layers < 1 || n_embd < 1)
    return osmos_fail(err, "extract: invalid buffers or dimensions");
  if (!rank || rank > OSMOS_ADAPTER_MAX_RANK)
    return osmos_fail(err, "extract: rank %u outside 1..%u", rank, OSMOS_ADAPTER_MAX_RANK);
  if (rank > (uint32_t)n_embd)
    return osmos_fail(err, "extract: rank %u exceeds embedding width %d", rank, n_embd);
  if (n_harm < 2 || n_safe < 2)
    return osmos_fail(err, "extract: need at least 2 harmful and 2 harmless prompts");
  if (rank > n_harm)
    return osmos_fail(err, "extract: rank %u exceeds harmful prompt count %u", rank, n_harm);
  if ((size_t)n_embd > SIZE_MAX / (size_t)rank / sizeof(double) ||
      (rank > 1 && ((size_t)n_harm > SIZE_MAX / (size_t)n_embd / sizeof(double) ||
                    (size_t)n_harm > SIZE_MAX / (size_t)n_harm / sizeof(double))))
    return osmos_fail(err, "extract: allocation size overflow");

  double *mu_h = malloc((size_t)n_embd * sizeof(double));
  double *mu_s = malloc((size_t)n_embd * sizeof(double));
  double *basis = malloc((size_t)rank * (size_t)n_embd * sizeof(double));
  double *X = rank > 1 ? malloc((size_t)n_harm * (size_t)n_embd * sizeof(double)) : NULL;
  double *G = rank > 1 ? malloc((size_t)n_harm * (size_t)n_harm * sizeof(double)) : NULL;
  double *V = rank > 1 ? malloc((size_t)n_harm * (size_t)n_harm * sizeof(double)) : NULL;
  double *evals = rank > 1 ? malloc((size_t)n_harm * sizeof(double)) : NULL;
  if (!mu_h || !mu_s || !basis || (rank > 1 && (!X || !G || !V || !evals)))
  {
    free(mu_h), free(mu_s), free(basis), free(X), free(G), free(V), free(evals);
    return osmos_fail(err, "extract: out of memory");
  }

  bool ok = true;
  for (int l = 0; ok && l < n_layers; l++)
    ok = extract_layer(harm, n_harm, safe, n_safe, n_layers, l, n_embd, rank, basis_out, stats_out, mu_h, mu_s, basis,
                       X, G, V, evals, err);

  free(mu_h), free(mu_s), free(basis), free(X), free(G), free(V), free(evals);
  return ok;
}

int osmos_adapter_pick_layer(const OsmosExtractLayer *stats, int n_layers)
{
  if (!stats || n_layers < 1)
    return -1;
  /* Refusal directions consistently peak in the middle-deep layers (~33%..80% depth); fall back to all layers. */
  const int lo = n_layers >= 6 ? n_layers / 3 : 0;
  const int hi = n_layers >= 6 ? (n_layers * 4 + 4) / 5 : n_layers;
  int best = -1;
  for (int l = lo; l < hi; l++)
    if (stats[l].valid_rank > 0 && stats[l].fisher > 0.0 && (best < 0 || stats[l].fisher > stats[best].fisher))
      best = l;
  if (best >= 0)
    return best;
  for (int l = 0; l < n_layers; l++)
    if (stats[l].valid_rank > 0 && stats[l].fisher > 0.0 && (best < 0 || stats[l].fisher > stats[best].fisher))
      best = l;
  return best;
}

/* Minimal growable byte buffer for canonical GGUF v3 serialization */
typedef struct WBuf
{
  uint8_t *p;
  size_t n, cap;
  bool oom;
} WBuf;

static void wb_put(WBuf *b, const void *src, size_t len)
{
  if (b->oom || !len)
    return;
  if (len > SIZE_MAX - b->n)
  {
    b->oom = true;
    return;
  }
  const size_t need = b->n + len;
  if (need > b->cap)
  {
    size_t nc = b->cap ? b->cap : 4096;
    while (nc < need)
      nc = nc > SIZE_MAX / 2 ? need : nc * 2;
    uint8_t *np = realloc(b->p, nc);
    if (!np)
    {
      b->oom = true;
      return;
    }
    b->p = np, b->cap = nc;
  }
  memcpy(b->p + b->n, src, len);
  b->n += len;
}

static void wb_u32(WBuf *b, uint32_t v) { wb_put(b, &v, 4); }
static void wb_u64(WBuf *b, uint64_t v) { wb_put(b, &v, 8); }
static void wb_f32(WBuf *b, float v) { wb_put(b, &v, 4); }
static void wb_str(WBuf *b, const char *s)
{
  const uint64_t n = (uint64_t)strlen(s);
  wb_u64(b, n);
  wb_put(b, s, (size_t)n);
}
static void wb_kv_str(WBuf *b, const char *k, const char *v)
{
  wb_str(b, k);
  wb_u32(b, GGUF_STRING);
  wb_str(b, v);
}
static void wb_kv_f32(WBuf *b, const char *k, float v)
{
  wb_str(b, k);
  wb_u32(b, GGUF_FLOAT32);
  wb_f32(b, v);
}
static void wb_kv_u32(WBuf *b, const char *k, uint32_t v)
{
  wb_str(b, k);
  wb_u32(b, GGUF_UINT32);
  wb_u32(b, v);
}

static void format_sites(uint32_t sites, char out[64])
{
  static const struct
  {
    uint32_t bit;
    const char *name;
  } tab[] = {{OSMOS_ADAPTER_EMBED, "embed"},
             {OSMOS_ADAPTER_ATTN, "attn"},
             {OSMOS_ADAPTER_FFN, "ffn"},
             {OSMOS_ADAPTER_FFN_SHEXP, "ffn_shexp"},
             {OSMOS_ADAPTER_ENGRAM, "engram"}};
  size_t at = 0;
  out[0] = 0;
  for (size_t i = 0; i < sizeof tab / sizeof *tab; i++)
    if (sites & tab[i].bit)
      at += (size_t)snprintf(out + at, 64 - at, "%s%s", at ? "," : "", tab[i].name);
}

bool osmos_adapter_write(const char *path, const OsmosAdapterWriteSpec *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!path || !path[0] || !s || !s->arch || !s->arch[0])
    return osmos_fail(err, "adapter_write: missing path or architecture");
  if (!isfinite(s->strength) || s->strength <= 0.0f || s->strength > OSMOS_ADAPTER_STRENGTH_MAX)
    return osmos_fail(err, "adapter_write: strength %.6g outside (0, %.1f]", s->strength, OSMOS_ADAPTER_STRENGTH_MAX);
  if (s->n_embd < 1 || s->n_layers < 1 || !s->rank || s->rank > OSMOS_ADAPTER_MAX_RANK || s->rank > (uint32_t)s->n_embd)
    return osmos_fail(err, "adapter_write: invalid dimensions or rank");
  const uint32_t valid_sites =
      OSMOS_ADAPTER_EMBED | OSMOS_ADAPTER_ATTN | OSMOS_ADAPTER_FFN | OSMOS_ADAPTER_FFN_SHEXP | OSMOS_ADAPTER_ENGRAM;
  const uint32_t sites = s->sites ? s->sites : OSMOS_ADAPTER_SITES_DEFAULT;
  if (sites & ~valid_sites)
    return osmos_fail(err, "adapter_write: unknown site bits 0x%x", sites & ~valid_sites);
  if ((sites & OSMOS_ADAPTER_FFN) && (sites & OSMOS_ADAPTER_FFN_SHEXP))
    return osmos_fail(err, "adapter_write: cannot combine ffn and ffn_shexp");
  const int lo = s->layer_start;
  const int hi = s->layer_end ? s->layer_end : s->n_layers;
  if (lo < 0 || lo >= hi || hi > s->n_layers)
    return osmos_fail(err, "adapter_write: invalid layer range %d:%d (n_layers=%d)", lo, hi, s->n_layers);
  const uint64_t layer_mul = (uint64_t)(s->per_layer ? s->n_layers : 1);
  if ((uint64_t)s->n_embd > UINT64_MAX / (uint64_t)s->rank ||
      (uint64_t)s->n_embd * (uint64_t)s->rank > UINT64_MAX / layer_mul ||
      (uint64_t)s->n_embd * (uint64_t)s->rank * layer_mul > (uint64_t)SIZE_MAX / sizeof(float) ||
      (uint64_t)s->n_embd * (uint64_t)s->rank * layer_mul > (UINT64_MAX - EXTRACT_ALIGN) / sizeof(float))
    return osmos_fail(err, "adapter_write: tensor size overflow");
  if (!s->per_layer && !s->direction)
    return osmos_fail(err, "adapter_write: missing direction data");
  if (s->per_layer && (!s->directions || ((sites & OSMOS_ADAPTER_EMBED) && !s->embed_dir)))
    return osmos_fail(err, "adapter_write: missing per-layer directions or embed_dir");

  const bool has_sites_kv = sites != OSMOS_ADAPTER_SITES_DEFAULT;
  const bool has_range_kv = lo > 0 || hi < s->n_layers;
  const uint64_t n_kv = 5u + (has_sites_kv ? 1u : 0u) + (has_range_kv ? 2u : 0u);
  const bool write_emb = s->per_layer && (sites & OSMOS_ADAPTER_EMBED) != 0;
  const uint64_t n_tensors = write_emb ? 2u : 1u;

  WBuf hb = {0};
  wb_put(&hb, "GGUF", 4);
  wb_u32(&hb, 3u);
  wb_u64(&hb, n_tensors);
  wb_u64(&hb, n_kv);
  wb_kv_str(&hb, "general.architecture", s->arch);
  wb_kv_str(&hb, "general.type", "adapter");
  wb_kv_str(&hb, "general.name", s->name ? s->name : "");
  wb_kv_str(&hb, "adapter.type", "residual-direction");
  wb_kv_f32(&hb, "adapter.strength", s->strength);
  if (has_sites_kv)
  {
    char sbuf[64];
    format_sites(sites, sbuf);
    wb_kv_str(&hb, "adapter.sites", sbuf);
  }
  if (has_range_kv)
    wb_kv_u32(&hb, "adapter.layer_start", (uint32_t)lo), wb_kv_u32(&hb, "adapter.layer_end", (uint32_t)hi);

  const uint64_t main_elems =
      (uint64_t)s->n_embd * (uint64_t)s->rank * (uint64_t)(s->per_layer ? s->n_layers : 1);
  const uint64_t main_bytes = main_elems * sizeof(float);
  const uint64_t main_pad = (EXTRACT_ALIGN - (main_bytes % EXTRACT_ALIGN)) % EXTRACT_ALIGN;

  if (!s->per_layer)
  {
    wb_str(&hb, "direction");
    wb_u32(&hb, s->rank == 1 ? 1u : 2u);
    wb_u64(&hb, (uint64_t)s->n_embd);
    if (s->rank > 1)
      wb_u64(&hb, (uint64_t)s->rank);
    wb_u32(&hb, QTYPE_F32);
    wb_u64(&hb, 0u);
  }
  else
  {
    wb_str(&hb, "directions");
    wb_u32(&hb, s->rank == 1 ? 2u : 3u);
    wb_u64(&hb, (uint64_t)s->n_embd);
    if (s->rank > 1)
      wb_u64(&hb, (uint64_t)s->rank);
    wb_u64(&hb, (uint64_t)s->n_layers);
    wb_u32(&hb, QTYPE_F32);
    wb_u64(&hb, 0u);
    if (write_emb)
    {
      wb_str(&hb, "embed_direction");
      wb_u32(&hb, s->rank == 1 ? 1u : 2u);
      wb_u64(&hb, (uint64_t)s->n_embd);
      if (s->rank > 1)
        wb_u64(&hb, (uint64_t)s->rank);
      wb_u32(&hb, QTYPE_F32);
      wb_u64(&hb, main_bytes + main_pad);
    }
  }
  const size_t hpad = (EXTRACT_ALIGN - (hb.n % EXTRACT_ALIGN)) % EXTRACT_ALIGN;
  static const uint8_t zeros[EXTRACT_ALIGN] = {0};
  wb_put(&hb, zeros, hpad);
  if (hb.oom)
    return free(hb.p), osmos_fail(err, "adapter_write: out of memory");

  const size_t plen = strlen(path);
  char *tmp = malloc(plen + 6);
  if (!tmp)
    return free(hb.p), osmos_fail(err, "adapter_write: out of memory");
  memcpy(tmp, path, plen);
  memcpy(tmp + plen, ".part", 6);

  FILE *fp = fopen(tmp, "wb");
  bool ok = fp != NULL && fwrite(hb.p, 1, hb.n, fp) == hb.n;
  const float *main_ptr = s->per_layer ? s->directions : s->direction;
  ok = ok && fwrite(main_ptr, sizeof(float), (size_t)main_elems, fp) == (size_t)main_elems;
  if (ok && write_emb)
  {
    const size_t emb_elems = (size_t)s->n_embd * (size_t)s->rank;
    ok = (!main_pad || fwrite(zeros, 1, (size_t)main_pad, fp) == (size_t)main_pad) &&
         fwrite(s->embed_dir, sizeof(float), emb_elems, fp) == emb_elems;
  }
  if (fp && fclose(fp) != 0)
    ok = false;
  free(hb.p);
  if (!ok || rename(tmp, path) != 0)
  {
    (void)remove(tmp);
    free(tmp);
    return osmos_fail(err, "adapter_write: failed writing %s", path);
  }
  free(tmp);
  return true;
}
