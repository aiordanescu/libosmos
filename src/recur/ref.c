/* the loop's ops on the CPU in their kernels' order (osmos/recur/ref.h): the fixed-order low-rank product, alesha-v3's
   gated entry and mixer (kernels/recur_v3.hip), the LoRA add and LoopCD (kernels/recur_base.hip) */
#include <stdlib.h>
#include <string.h>

#include "osmos/recur/ref.h"
#include "recur_math.h"

float recur_ref_sumsq(const float *v, uint32_t d)
{
  float part[RECUR_THREADS];
  for (uint32_t th = 0; th < RECUR_THREADS; th++)
  {
    float acc = 0.0f;
    for (uint32_t i = th; i < d; i += RECUR_THREADS)
      acc = fmaf(v[i], v[i], acc);
    part[th] = acc;
  }
  for (uint32_t s = RECUR_THREADS / 2; s > 0; s >>= 1)
    for (uint32_t th = 0; th < s; th++)
      part[th] += part[th + s];
  return part[0];
}

static bool rank_ok(uint32_t r) { return r && r <= RECUR_THREADS && !(r & (r - 1)); }

bool recur_ref_lowrank(const float *xin, uint32_t in, const float *a, const float *b, uint32_t rank, uint32_t out,
                       uint32_t n, float *delta)
{
  if (!rank_ok(rank) || !in || !out || !n)
    return false;
  const uint32_t np = RECUR_THREADS / rank, chunks = (in + RECUR_CHUNK - 1) / RECUR_CHUNK;
  float *mid = malloc(sizeof *mid * rank);
  if (!mid)
    return false;
  for (uint32_t t = 0; t < n; t++)
  {
    const float *x = xin + (uint64_t)t * in;
    for (uint32_t r = 0; r < rank; r++)
    {
      float m = 0.0f;
      for (uint32_t ch = 0; ch < chunks; ch++)
      {
        const uint32_t i1 = (ch + 1) * RECUR_CHUNK < in ? (ch + 1) * RECUR_CHUNK : in;
        float s = 0.0f;
        for (uint32_t p = 0; p < np; p++)
        {
          float acc = 0.0f;
          for (uint32_t i = ch * RECUR_CHUNK + p; i < i1; i += np)
            acc = fmaf(x[i], a[(uint64_t)i * rank + r], acc);
          s += acc;
        }
        m += s;
      }
      mid[r] = m;
    }
    for (uint32_t o = 0; o < out; o++)
    {
      float acc = 0.0f;
      for (uint32_t r = 0; r < rank; r++)
        acc = fmaf(mid[r], b[(uint64_t)r * out + o], acc);
      delta[(uint64_t)t * out + o] = acc;
    }
  }
  free(mid);
  return true;
}

/* xin[t][off + c d + i] = (x / rms) w, a row-stream at a time (the kernels' norm_kernel) */
static void norm_rows(const float *x, const float *w, uint32_t hc, uint32_t d, uint32_t n, float *xin, uint32_t in,
                      uint32_t off)
{
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t c = 0; c < hc; c++)
    {
      const float *xs = x + ((uint64_t)t * hc + c) * d;
      const float inv = 1.0f / recur_rms(recur_ref_sumsq(xs, d), d);
      float *o = xin + (uint64_t)t * in + off + (uint64_t)c * d;
      for (uint32_t i = 0; i < d; i++)
      {
#ifdef RECUR_BREAK_FOR_TEST
        o[i] = xs[i] * inv, (void)w;
#else
        o[i] = xs[i] * inv * w[(uint64_t)c * d + i];
#endif
      }
    }
}

static bool gated_ok(const RecurGatedDev *g, uint32_t n)
{
  return g && g->norm1 && g->a && g->b && g->g1 && g->g2 && g->hc && g->d && rank_ok(g->rank) && n;
}

bool recur_ref_v3_entry(const RecurGatedDev *e, const float *anchor, const float *s, uint32_t n, float *out)
{
  if (!gated_ok(e, n) || !e->norm2 || !anchor || !s || !out)
    return false;
  const uint32_t D = e->hc * e->d, in = 2 * D;
  float *xin = malloc(sizeof *xin * (uint64_t)n * in), *delta = malloc(sizeof *delta * (uint64_t)n * D);
  bool ok = xin && delta;
  if (ok)
  {
    norm_rows(s, e->norm1, e->hc, e->d, n, xin, in, 0);
    norm_rows(anchor, e->norm2, e->hc, e->d, n, xin, in, D);
    ok = recur_ref_lowrank(xin, in, e->a, e->b, e->rank, D, n, delta);
  }
  for (uint32_t t = 0; ok && t < n; t++)
    for (uint32_t c = 0; c < e->hc; c++)
    {
      const uint64_t at = (uint64_t)t * D + (uint64_t)c * e->d;
      const float *a = anchor + at, *ns = xin + (uint64_t)t * in + (uint64_t)c * e->d, *dl = delta + at;
      const float ra = recur_rms(recur_ref_sumsq(a, e->d), e->d);
      const float ks = e->s_hat_rms ? ra / recur_rms(recur_ref_sumsq(ns, e->d), e->d) : ra;
      const float kd = e->delta_rms ? ra / recur_rms(recur_ref_sumsq(dl, e->d), e->d) : 1.0f;
      const float *g1 = e->g1 + (uint64_t)c * e->d, *g2 = e->g2 + (uint64_t)c * e->d;
      for (uint32_t i = 0; i < e->d; i++)
      {
        const float av = a[i], dv = e->delta_rms ? dl[i] * kd : dl[i];
        out[at + i] = av + g1[i] * (ns[i] * ks - av) + g2[i] * dv;
      }
    }
  free(xin), free(delta);
  return ok;
}

bool recur_ref_v3_mixer(const RecurGatedDev *m, const float *x, const float *m_prev, uint32_t n, float *out)
{
  if (!gated_ok(m, n) || !x || !m_prev || !out)
    return false;
  const uint32_t D = m->hc * m->d;
  float *xin = malloc(sizeof *xin * (uint64_t)n * D), *delta = malloc(sizeof *delta * (uint64_t)n * D);
  bool ok = xin && delta;
  if (ok)
  {
    norm_rows(m_prev, m->norm1, m->hc, m->d, n, xin, D, 0);
    ok = recur_ref_lowrank(xin, D, m->a, m->b, m->rank, D, n, delta);
  }
  for (uint32_t t = 0; ok && t < n; t++)
    for (uint32_t c = 0; c < m->hc; c++)
    {
      const uint64_t at = (uint64_t)t * D + (uint64_t)c * m->d;
      const float *xs = x + at, *dl = delta + at;
      const float kd =
          m->delta_rms ? recur_rms(recur_ref_sumsq(xs, m->d), m->d) / recur_rms(recur_ref_sumsq(dl, m->d), m->d) : 1.0f;
      const float *g1 = m->g1 + (uint64_t)c * m->d, *g2 = m->g2 + (uint64_t)c * m->d;
      for (uint32_t i = 0; i < m->d; i++)
      {
        const float xv = xs[i], dv = m->delta_rms ? dl[i] * kd : dl[i];
        out[at + i] = xv + g1[i] * xv + g2[i] * dv;
      }
    }
  free(xin), free(delta);
  return ok;
}

bool recur_ref_lora_add(const RecurLoraDev *l, const float *x, uint32_t xs, uint32_t n, float *y, uint32_t ys)
{
  if (!l || !l->a || !l->b || !rank_ok(l->rank) || !l->in || !l->out || !l->groups || !n || !x || !y ||
      xs < l->groups * l->in || ys < l->groups * l->out)
    return false;
  const uint32_t parts = RECUR_THREADS / l->rank;
  float mid[RECUR_THREADS];
  for (uint32_t t = 0; t < n; t++)
    for (uint32_t g = 0; g < l->groups; g++)
    {
      const float *xg = x + (uint64_t)t * xs + (uint64_t)g * l->in, *ag = l->a + (uint64_t)g * l->in * l->rank;
      const float *bg = l->b + (uint64_t)g * l->rank * l->out;
      for (uint32_t j = 0; j < l->rank; j++)
      {
        float s = 0.0f;
        for (uint32_t p = 0; p < parts; p++)
        {
          float acc = 0.0f;
          for (uint32_t i = p; i < l->in; i += parts)
            acc = fmaf(xg[i], ag[(uint64_t)i * l->rank + j], acc);
          s += acc;
        }
        mid[j] = s;
      }
      for (uint32_t o = 0; o < l->out; o++)
      {
        float acc = 0.0f;
        for (uint32_t j = 0; j < l->rank; j++)
          acc = fmaf(mid[j], bg[(uint64_t)j * l->out + o], acc);
        float *yo = y + (uint64_t)t * ys + (uint64_t)g * l->out + o;
#ifdef RECUR_BREAK_FOR_TEST
        *yo = *yo + acc;
#else
        *yo = *yo + l->scale * acc;
#endif
      }
    }
  return true;
}

bool recur_ref_cd(const float *fin, const float *ref, float omega, uint64_t rows, uint32_t d, float *out)
{
  if (!fin || !ref || !rows || !d || !out)
    return false;
  float *p = malloc(sizeof *p * d);
  if (!p)
    return false;
  for (uint64_t r = 0; r < rows; r++)
  {
    const float *m = fin + r * d, *rf = ref + r * d;
    for (uint32_t i = 0; i < d; i++)
    {
#ifdef RECUR_BREAK_FOR_TEST
      p[i] = m[i] - omega * (m[i] - rf[i]);
#else
      p[i] = m[i] + omega * (m[i] - rf[i]);
#endif
    }
    const float k = recur_rms(recur_ref_sumsq(m, d), d) / recur_rms(recur_ref_sumsq(p, d), d);
    for (uint32_t i = 0; i < d; i++)
      out[r * d + i] = p[i] * k;
  }
  free(p);
  return true;
}
