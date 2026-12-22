/* Loop4-HC's depth-attention bridge on the CPU in kernels/recur_hc.hip's order (osmos/recur/ref.h): a row-stream at a
   time, the kernel's runs, trees and 4-part query sums step for step */
#include <stdlib.h>
#include <string.h>

#include "osmos/recur/ref.h"
#include "recur_math.h"

#define QPARTS (RECUR_THREADS / RECUR_QUERY)

/* out[q] = the QPARTS parts' sums in order (from 0), part p an fmaf run over i = p, p + QPARTS, ... of v[i] w[i][q] */
static void query_run(const float *v, const float *w, uint32_t d, float out[RECUR_QUERY])
{
  for (uint32_t q = 0; q < RECUR_QUERY; q++)
  {
    float s = 0.0f;
    for (uint32_t p = 0; p < QPARTS; p++)
    {
      float acc = 0.0f;
      for (uint32_t i = p; i < d; i += QPARTS)
        acc = fmaf(v[i], w[(uint64_t)i * RECUR_QUERY + q], acc);
      s += acc;
    }
    out[q] = s;
  }
}

/* one row-stream: s (into so) and the bridge's normalized inputs (xo, xo + D for an entry's na) */
static void attn_row(const RecurHistDev *h, const float *const raw[RECUR_CAND_MAX], uint32_t K, uint32_t c, float *tmp,
                     float *so, float *xo, uint64_t D)
{
  const uint32_t d = h->d;
  float m[RECUR_CAND_MAX], u[RECUR_CAND_MAX], q[RECUR_QUERY], k[RECUR_QUERY], l[RECUR_CAND_MAX];
  const float ss0 = recur_ref_sumsq(raw[0], d);
  for (uint32_t j = 0; j < K; j++)
    m[j] = j ? recur_rms(ss0, d) / recur_rms(recur_ref_sumsq(raw[j], d), d) : 1.0f;
  for (uint32_t j = 0; j < K; j++)
  {
    for (uint32_t i = 0; i < d; i++)
      tmp[i] = raw[j][i] * m[j];
    u[j] = 1.0f / recur_rms(recur_ref_sumsq(tmp, d), d);
  }
  const float *qp = h->q_proj + (uint64_t)c * d * RECUR_QUERY, *kp = h->k_proj + (uint64_t)c * d * RECUR_QUERY;
  for (uint32_t i = 0; i < d; i++)
    tmp[i] = raw[0][i] * u[0];
  query_run(tmp, qp, d, q);
  for (uint32_t qq = 0; qq < RECUR_QUERY; qq++)
    q[qq] = q[qq] + h->q_hor[c * RECUR_QUERY + qq];
  float mx = -INFINITY;
  for (uint32_t j = 0; j < K; j++)
  {
    for (uint32_t i = 0; i < d; i++)
      tmp[i] = raw[j][i] * m[j] * u[j];
    query_run(tmp, kp, d, k);
    float dot = 0.0f;
    for (uint32_t qq = 0; qq < RECUR_QUERY; qq++)
      dot = fmaf(q[qq], k[qq], dot);
#ifdef RECUR_BREAK_FOR_TEST
    l[j] = dot * RECUR_INV_SQRT_QUERY + h->bias[c];
#else
    l[j] = dot * RECUR_INV_SQRT_QUERY + h->bias[j * h->hc + c];
#endif
    mx = fmaxf(mx, l[j]);
  }
  float z = 0.0f;
  for (uint32_t j = 0; j < K; j++)
    l[j] = recur_softmax_exp(l[j] - mx), z += l[j];
  for (uint32_t j = 0; j < K; j++)
    l[j] = l[j] / z;
  for (uint32_t i = 0; i < d; i++)
  {
    float v = 0.0f;
    for (uint32_t j = 0; j < K; j++)
      v = fmaf(l[j], raw[j][i] * m[j], v);
    so[i] = v;
  }
  const float inv = 1.0f / recur_rms(recur_ref_sumsq(so, d), d);
  for (uint32_t i = 0; i < d; i++)
    xo[i] = so[i] * inv * h->norm1[(uint64_t)c * d + i];
  if (h->norm2)
    for (uint32_t i = 0; i < d; i++)
      xo[D + i] = raw[0][i] * u[0] * h->norm2[(uint64_t)c * d + i];
}

bool recur_ref_hist(const RecurHistDev *h, const float *base, const float *const *prev, uint32_t K, uint32_t n,
                    const int32_t *prompt, float *out)
{
  if (!h || !h->q_proj || !h->k_proj || !h->q_hor || !h->bias || !h->norm1 || !h->a || !h->b || !h->g1 || !h->g2 ||
      !h->hc || !h->d || !recur_rank_ok(h->rank) || !base || !K || K > RECUR_CAND_MAX || (K > 1 && !prev) || !n || !out)
    return false;
  for (uint32_t j = 0; j + 1 < K; j++)
    if (!prev[j])
      return false;
  const uint64_t D = (uint64_t)h->hc * h->d;
  const uint32_t in = h->norm2 ? 2 * (uint32_t)D : (uint32_t)D;
  float *s = malloc(sizeof *s * n * D), *xin = malloc(sizeof *xin * n * in), *delta = malloc(sizeof *delta * n * D);
  float *tmp = malloc(sizeof *tmp * h->d);
  bool ok = s && xin && delta && tmp;
  for (uint32_t t = 0; ok && t < n; t++)
    for (uint32_t c = 0; c < h->hc; c++)
    {
      const float *raw[RECUR_CAND_MAX];
      for (uint32_t j = 0; j < K; j++)
        raw[j] = (j ? prev[j - 1] : base) + t * D + (uint64_t)c * h->d;
      attn_row(h, raw, K, c, tmp, s + t * D + (uint64_t)c * h->d, xin + (uint64_t)t * in + (uint64_t)c * h->d, D);
    }
  ok = ok && recur_ref_lowrank(xin, in, h->a, h->b, h->rank, (uint32_t)D, n, delta);
  for (uint32_t t = 0; ok && t < n; t++)
    for (uint32_t c = 0; c < h->hc; c++)
    {
      const uint64_t at = t * D + (uint64_t)c * h->d;
      const float *b = base + at, *sv = s + at, *dl = delta + at;
      if (prompt && prompt[t])
      {
        if (out != base)
          memcpy(out + at, b, sizeof *b * h->d);
        continue;
      }
      const float kd = recur_rms(recur_ref_sumsq(b, h->d), h->d) / recur_rms(recur_ref_sumsq(dl, h->d), h->d);
      const float *g1 = h->g1 + (uint64_t)c * h->d, *g2 = h->g2 + (uint64_t)c * h->d;
      for (uint32_t i = 0; i < h->d; i++)
      {
        const float bv = b[i];
        out[at + i] = bv + g1[i] * (sv[i] - bv) + g2[i] * (dl[i] * kd);
      }
    }
  free(s), free(xin), free(delta), free(tmp);
  return ok;
}
