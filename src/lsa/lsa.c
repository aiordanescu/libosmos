/* latent sparse attention's read, the host's reference (osmos/lsa.h). Ward's costs and the centroids' sums in double:
   lsa.py's F32 ran on a GPU, its reduction orders the device's, so no F32 order here is its bits - double makes this
   read one answer, the one the GPU's read is held to */
#include "osmos/lsa.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define POOLS (LSA_WINDOW / LSA_POOL)

static float bf16(float v)
{
  uint32_t u;
  memcpy(&u, &v, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) /* preserve sNaN as qNaN (never turn sNaN into +Inf) */
    u = (u | 0x00400000u) & 0xFFFF0000u;
  else
  {
    if ((u & 0x7F800000u) != 0x7F800000u) /* finite: to nearest, ties to even */
      u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
  }
  memcpy(&v, &u, 4);
  return v;
}

void lsa_index(const float *x, uint32_t in, const float *W, bool round_bf16, float *out)
{
  if (!x || !in || !W || !out)
    return;
  double y[LSA_DIM] = {0}, n = 0;
  for (uint32_t i = 0; i < in; i++)
    for (int d = 0; d < LSA_DIM; d++)
      y[d] += (double)x[i] * W[(uint64_t)i * LSA_DIM + d];
  for (int d = 0; d < LSA_DIM; d++)
    n += y[d] * y[d];
  n = sqrt(n);
  n = n < 1e-12 ? 1e-12 : n; /* F.normalize's eps (preserves NaN) */
  for (int d = 0; d < LSA_DIM; d++)
    out[d] = round_bf16 ? bf16((float)(y[d] / n)) : (float)(y[d] / n);
}

static double dot(const double *a, const double *b)
{
  double s = 0;
  for (int d = 0; d < LSA_DIM; d++)
    s += a[d] * b[d];
  return s;
}

/* a's dot with b0 .. b3 at once: each its own sum in dot's order (a d at a time, no contraction: the library's flags),
   so each dot()'s bits - four chains in flight, not one (Ward's dots were its time) */
static void dot4(const double *a, const double *b0, const double *b1, const double *b2, const double *b3, double *out)
{
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int d = 0; d < LSA_DIM; d++)
    s0 += a[d] * b0[d], s1 += a[d] * b1[d], s2 += a[d] * b2[d], s3 += a[d] * b3[d];
  out[0] = s0, out[1] = s1, out[2] = s2, out[3] = s3;
}

/* row i of g against the pools listed (js, n of them): dot4 four at a time, dot() the rest */
static void dots_row(double sums[POOLS][LSA_DIM], double g[POOLS][POOLS], int i, const int *js, int n)
{
  int k = 0;
  for (; k + 4 <= n; k += 4)
  {
    double o[4];
    dot4(sums[i], sums[js[k]], sums[js[k + 1]], sums[js[k + 2]], sums[js[k + 3]], o);
    for (int q = 0; q < 4; q++)
      g[i][js[k + q]] = g[js[k + q]][i] = o[q];
  }
  for (; k < n; k++)
    g[i][js[k]] = g[js[k]][i] = dot(sums[i], sums[js[k]]);
}

/* Ward's workspace (320 KB): heap-allocated per lsa_block() call so non-LSA threads never carry 320 KB TLS */
typedef struct LsaWork
{
  double g[POOLS][POOLS], cc[POOLS][POOLS]; /* (cc: each pair's cost, an's as g's) */
  double sums[POOLS][LSA_DIM];
} LsaWork;

/* Ward over a block's pools (lsa.py's ward): each round every pool's cheapest partner within the cap (cost |a| + |b|
   - |a + b|, a tie the lower index); the mutual pairs merged cheapest first (a tie the lower pool), as many as the
   bucket count still needs; a pool's label its root's rank among the pools left, in pool order. g holds every alive
   pair's dot(sums[i], sums[j]) - made once, then a merged pool's row again after its round: the same dot() on the same
   sums (a product's operands commute exactly, its sum the same order), so each cost and tie the same as each round's
   every dot again (0.18.0: 0.83 ms -> ... a block) */
static bool ward(LsaWork *w, int *label)
{
  double (*sums)[LSA_DIM] = w->sums;
  double (*g)[POOLS] = w->g, (*cc)[POOLS] = w->cc;
  int sz[POOLS], parent[POOLS], best[POOLS];
  bool alive[POOLS], moved[POOLS];
  double cost[POOLS], an[POOLS];
  for (int i = 0; i < POOLS; i++)
    sz[i] = LSA_POOL, parent[i] = i, alive[i] = true;
  int js[POOLS];
  for (int i = 0; i < POOLS; i++)
  {
    for (int j = i; j < POOLS; j++)
      js[j - i] = j;
    dots_row(sums, g, i, js, POOLS - i);
  }
  for (int i = 0; i < POOLS; i++)
    an[i] = sqrt(fmax(g[i][i], 0));
  for (int i = 0; i < POOLS; i++)
    for (int j = i + 1; j < POOLS; j++)
    {
      const double c = an[i] + an[j] - sqrt(fmax(an[i] * an[i] + an[j] * an[j] + 2 * g[i][j], 0));
      cc[i][j] = cc[j][i] = c;
    }
  int left = POOLS;
  for (int round = 0; round < POOLS - LSA_BUCKETS && left > LSA_BUCKETS; round++)
  {
    const int need = left - LSA_BUCKETS;
    for (int i = 0; i < POOLS; i++)
    {
      best[i] = -1, cost[i] = INFINITY;
      for (int j = 0; alive[i] && j < POOLS; j++)
      {
        if (j == i || !alive[j] || sz[i] + sz[j] > LSA_CAP)
          continue;
        const double c = cc[i][j];
        if (c < cost[i])
          cost[i] = c, best[i] = j;
      }
    }
    int pairs[POOLS], np = 0; /* the mutual pairs, by their lower pool */
    for (int i = 0; i < POOLS; i++)
      if (best[i] > i && best[best[i]] == i)
        pairs[np++] = i;
    if (!np)
      break;
    for (int a = 1; a < np; a++) /* cheapest first, a tie the lower pool (insertion: stable) */
      for (int b = a; b > 0 && cost[pairs[b]] < cost[pairs[b - 1]]; b--)
      {
        const int t = pairs[b];
        pairs[b] = pairs[b - 1], pairs[b - 1] = t;
      }
    for (int i = 0; i < POOLS; i++)
      moved[i] = false;
    for (int k = 0; k < np && k < need; k++)
    {
      const int i = pairs[k], j = best[i];
      for (int d = 0; d < LSA_DIM; d++)
        sums[i][d] += sums[j][d];
      sz[i] += sz[j], alive[j] = false, parent[j] = i, left--, moved[i] = true;
    }
    for (int i = 0; i < POOLS; i++) /* a merged pool's dots with every pool alive (skipping j < i already moved) */
      if (moved[i])
      {
        int n = 0;
        for (int j = 0; j < POOLS; j++)
          if (alive[j] && !(j < i && moved[j]))
            js[n++] = j;
        dots_row(sums, g, i, js, n);
      }
    for (int i = 0; i < POOLS; i++) /* its norm, then its symmetric costs (addition commutes bit-exact) */
      if (moved[i])
        an[i] = sqrt(fmax(g[i][i], 0));
    for (int i = 0; i < POOLS; i++)
      if (alive[i])
        for (int j = i + 1; j < POOLS; j++)
          if (alive[j] && (moved[i] || moved[j]))
          {
            const double c = an[i] + an[j] - sqrt(fmax(an[i] * an[i] + an[j] * an[j] + 2 * g[i][j], 0));
            cc[i][j] = cc[j][i] = c;
          }
  }
  if (left != LSA_BUCKETS)
    return false;
  int rank[POOLS], r = 0;
  for (int i = 0; i < POOLS; i++)
    rank[i] = alive[i] ? r++ : -1;
  for (int i = 0; i < POOLS; i++)
  {
    int root = i;
    while (parent[root] != root)
      root = parent[root];
    label[i] = rank[root];
  }
  return true;
}

LsaWork *lsa_work_create(void) { return malloc(sizeof(LsaWork)); }
void lsa_work_destroy(LsaWork *w) { free(w); }

bool lsa_block_with(const float *ik, uint32_t block, float *cent, int32_t *members, LsaWork *work)
{
  if (!ik || !cent || !members || (uint64_t)block * LSA_WINDOW + (LSA_WINDOW - 1u) > (uint64_t)INT_MAX)
    return false;
  for (uint64_t i = 0; i < (uint64_t)LSA_WINDOW * LSA_DIM; i++)
    if (!isfinite(ik[i]))
      return false;
  LsaWork *w = work ? work : malloc(sizeof *w);
  if (!w)
    return false;
  for (int p = 0; p < POOLS; p++)
    for (int d = 0; d < LSA_DIM; d++)
    {
      double s = 0;
      for (int k = 0; k < LSA_POOL; k++)
        s += ik[(uint64_t)(p * LSA_POOL + k) * LSA_DIM + d];
      w->sums[p][d] = s;
    }
  int label[POOLS];
  const bool ok = ward(w, label);
  if (!work)
    free(w);
  if (!ok)
    return false;
  double c[LSA_BUCKETS][LSA_DIM];
  int fill[LSA_BUCKETS] = {0};
  memset(c, 0, sizeof c);
  for (int b = 0; b < LSA_BUCKETS * LSA_CAP; b++)
    members[b] = -1;
  for (int key = 0; key < LSA_WINDOW; key++) /* ascending: a bucket's keys in position order */
  {
    const int b = label[key / LSA_POOL];
    for (int d = 0; d < LSA_DIM; d++)
      c[b][d] += ik[(uint64_t)key * LSA_DIM + d];
    if (fill[b] >= LSA_CAP)
      return false;
    members[b * LSA_CAP + fill[b]++] = (int32_t)(block * LSA_WINDOW + key);
  }
  for (int b = 0; b < LSA_BUCKETS; b++)
  {
    double n = sqrt(dot(c[b], c[b]));
    n = n > 1e-12 ? n : 1e-12;
    for (int d = 0; d < LSA_DIM; d++)
      cent[b * LSA_DIM + d] = (float)(c[b][d] / n);
  }
  return true;
}

bool lsa_block(const float *ik, uint32_t block, float *cent, int32_t *members)
{
  return lsa_block_with(ik, block, cent, members, NULL);
}

typedef struct
{
  double s;
  uint32_t b;
} Pick;

static int by_score(const void *x, const void *y) /* best first, NaN last (GPU ordered()), tie: lower bucket */
{
  const Pick *a = x, *b = y;
  const bool an = isnan(a->s), bn = isnan(b->s);
  if (an != bn)
    return an ? 1 : -1;
  if (!an && a->s != b->s)
    return a->s > b->s ? -1 : 1;
  return (a->b > b->b) - (a->b < b->b);
}

uint32_t lsa_read(const float *iq, uint32_t p, const float *cent, const int32_t *members, uint32_t blocks,
                  uint32_t *out)
{
  if (!iq || !out || p == UINT32_MAX)
    return 0;
  const uint32_t win0 = p + 1 > LSA_WINDOW ? p + 1 - LSA_WINDOW : 0;
  const uint64_t vis_p = (uint64_t)(p / LSA_WINDOW) * LSA_BUCKETS;
  const uint64_t vis_b = (uint64_t)blocks * LSA_BUCKETS;
  const uint64_t vis64 = vis_p < vis_b ? vis_p : vis_b;
  if (vis64 > UINT32_MAX)
    return 0;
  const uint32_t visible = (uint32_t)vis64;
  uint32_t n = 0;
  if (visible)
  {
    if (!cent || !members)
      return 0;
    Pick *pk = malloc((size_t)visible * sizeof *pk);
    if (!pk)
      return 0;
    for (uint32_t b = 0; b < visible; b++)
    {
      double s = 0;
      for (int d = 0; d < LSA_DIM; d++)
        s += (double)cent[(uint64_t)b * LSA_DIM + d] * iq[d];
      pk[b] = (Pick){s, b};
    }
    qsort(pk, visible, sizeof *pk, by_score);
    for (uint32_t i = 0; i < visible && i < LSA_TOP_P && n < LSA_TOP_K; i++)
      for (int k = 0; k < LSA_CAP && n < LSA_TOP_K; k++)
      {
        const int32_t m = members[(uint64_t)pk[i].b * LSA_CAP + k];
        if (m >= LSA_SINK && (uint32_t)m < win0)
          out[n++] = (uint32_t)m;
      }
    free(pk);
  }
  for (uint32_t q = win0; q <= p; q++)
    out[n++] = q;
  const uint32_t sinks = LSA_SINK < win0 ? LSA_SINK : win0;
  for (uint32_t q = 0; q < sinks; q++)
    out[n++] = q;
  return n;
}
