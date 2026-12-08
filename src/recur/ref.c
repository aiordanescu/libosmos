/* the recur module's ops on the CPU in their kernels' summation order (osmos/recur/ref.h; kernels/recur.hip) */
#include "osmos/recur/ref.h"

#include <math.h>
#include <stdlib.h>


/* block_sum's tree over RECUR_REF_THREADS partials (kernels/block.h) */
static float tree(float *lds)
{
  for (int s = RECUR_REF_THREADS / 2; s > 0; s >>= 1)
    for (int t = 0; t < s; t++)
      lds[t] += lds[t + s];
  return lds[0];
}

/* lowrank_mid_kernel's value j of one row: parts strided runs over the input, then the parts in order */
static float mid_of(const float *x, const float *a, uint32_t in, uint32_t rank, uint32_t j)
{
  const uint32_t parts = RECUR_REF_THREADS / rank;
  float s = 0.0f;
  for (uint32_t p = 0; p < parts; p++)
  {
    float acc = 0.0f;
    for (uint32_t i = p; i < in; i += parts)
      acc = fmaf(x[i], a[(uint64_t)i * rank + j], acc);
    s += acc;
  }
  return s;
}

static bool rank_ok(uint32_t r) { return r && r <= RECUR_RANK_MAX && !(r & (r - 1)); }

bool recur_ref_lora_add(const RecurLoraDev *l, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys)
{
  if (!l || !l->a || !l->b || !rank_ok(l->rank) || !l->in || !l->out || !l->groups || !n || !x || !y ||
      !isfinite(l->scale))
    return false;
  const uint64_t xw = (uint64_t)l->groups * l->in, yw = (uint64_t)l->groups * l->out;
  if (xw > UINT32_MAX || yw > UINT32_MAX || (uint64_t)xs < xw || (uint64_t)ys < yw)
    return false;
  const float *a = l->a, *b = l->b, scale = l->scale;
  const uint32_t in = l->in, out = l->out, rank = l->rank, groups = l->groups;
  float m[RECUR_RANK_MAX];
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t g = 0; g < groups; g++)
    {
      const float *ag = a + (uint64_t)g * in * rank, *bg = b + (uint64_t)g * rank * out;
      for (uint32_t j = 0; j < rank; j++)
        m[j] = mid_of(x + (uint64_t)t * xs + (uint64_t)g * in, ag, in, rank, j);
      for (uint32_t o = 0; o < out; o++)
      {
        float acc = 0.0f;
        for (uint32_t j = 0; j < rank; j++)
          acc = fmaf(m[j], bg[(uint64_t)j * out + o], acc);
        float *yo = y + (uint64_t)t * ys + (uint64_t)g * out + o;
        *yo = *yo + scale * acc;
      }
    }
  return true;
}

/* a row's sum of squares (each thread's strided fmaf run, then the tree), of v[i] / div where div is not 1 */
static float squares(const float *v, uint32_t d, float div, float *lds)
{
  for (uint32_t t = 0; t < RECUR_REF_THREADS; t++)
  {
    float s = 0.0f;
    for (uint32_t i = t; i < d; i += RECUR_REF_THREADS)
    {
      const float x = div == 1.0f ? v[i] : v[i] / div;
      s = fmaf(x, x, s);
    }
    lds[t] = s;
  }
  return tree(lds);
}

bool recur_ref_entry_r5a(const float *anchor, const float *s, const float *gs, const float *gm, const float *a,
                         const float *b, uint32_t hc, uint32_t d, uint32_t rank, uint32_t n, float *out)
{
  if (!anchor || !s || !gs || !gm || !a || !b || !hc || !d || !rank_ok(rank) || !n || !out ||
      (uint64_t)n * hc > UINT32_MAX || d > UINT32_MAX / 2u)
    return false;
  float lds[RECUR_REF_THREADS], m[RECUR_RANK_MAX];
  float *pair = malloc(2 * (size_t)d * sizeof *pair);
  if (!pair)
    return false;
  const uint32_t rows = (uint32_t)((uint64_t)n * hc);
  for (uint32_t row = 0; row < rows; row++)
  {
    const float *ar = anchor + (uint64_t)row * d, *sr = s + (uint64_t)row * d;
    const float ra = sqrtf(squares(ar, d, 1.0f, lds) / (float)d + RECUR_EPS);
    const float rs = sqrtf(squares(sr, d, 1.0f, lds) / (float)d + RECUR_EPS);
    const float rn = sqrtf(squares(sr, d, rs, lds) / (float)d + RECUR_EPS);
    for (uint32_t i = 0; i < d; i++)
      pair[i] = sr[i] / rs, pair[d + i] = ar[i] / ra;
    for (uint32_t j = 0; j < rank; j++)
      m[j] = mid_of(pair, a, 2 * d, rank, j);
    for (uint32_t i = 0; i < d; i++)
    {
      float delta = 0.0f;
      for (uint32_t j = 0; j < rank; j++)
        delta = fmaf(m[j], b[(uint64_t)j * d + i], delta);
      const uint64_t w = (uint64_t)(row % hc) * d + i;
      const float af = ar[i], ns = sr[i] / rs, s_hat = ns * (ra / rn);
      out[(uint64_t)row * d + i] = af + tanhf(gs[w]) * (s_hat - af) + gm[w] * delta;
    }
  }
  free(pair);
  return true;
}

bool recur_ref_cd(const float *fin, const float *ref, float omega, uint64_t rows, uint32_t d, float *out)
{
  float lf[RECUR_REF_THREADS], lp[RECUR_REF_THREADS];
  if (!fin || !ref || !isfinite(omega) || !rows || !d || !out)
    return false;
  for (uint64_t r = 0; r < rows; r++)
  {
    const float *f = fin + r * d, *q = ref + r * d;
    for (uint32_t t = 0; t < RECUR_REF_THREADS; t++)
    {
      float sf = 0.0f, sp = 0.0f;
      for (uint32_t i = t; i < d; i += RECUR_REF_THREADS)
      {
        const float m = f[i], p = m + omega * (m - q[i]);
        sf = fmaf(m, m, sf), sp = fmaf(p, p, sp);
      }
      lf[t] = sf, lp[t] = sp;
    }
    const float k = sqrtf(tree(lf) / (float)d + RECUR_EPS) / sqrtf(tree(lp) / (float)d + RECUR_EPS);
    for (uint32_t i = 0; i < d; i++)
    {
      const float m = f[i], p = m + omega * (m - q[i]);
      out[r * d + i] = p * k;
    }
  }
  return true;
}
