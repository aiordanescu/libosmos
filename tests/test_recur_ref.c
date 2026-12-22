/* the recur module's CPU reference (osmos/recur/ref.h) on small shapes, against the formulas in double (R5-A's
   math_ops.py: lora_delta, entry_apply, loop_cd) - within F32's error - and their properties: zero gates the anchor's
   bits, omega 0 the input's, a row's bits whatever rows are beside it, the delta added onto y. a mutation of each
   formula (the scale 1, the pair's halves swapped, omega's sign) off by far more than the tolerance */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/recur/ref.h"

#define TOL 2e-5 /* F32 against double over sums of a few hundred terms: the relative L2 an order past F32's error */

static float rnd(unsigned *s) { return (float)((*s = *s * 1103515245u + 12345u) >> 8 & 0xffff) / 32768.0f - 1.0f; }

static double rel(const float *got, const double *want, size_t n)
{
  double num = 0, den = 0;
  for (size_t i = 0; i < n; i++)
    num += (got[i] - want[i]) * (got[i] - want[i]), den += want[i] * want[i];
  return sqrt(num / (den > 0 ? den : 1));
}

static double rmsd(const float *v, uint32_t d, double div)
{
  double s = 0;
  for (uint32_t i = 0; i < d; i++)
    s += (v[i] / div) * (v[i] / div);
  return sqrt(s / d + RECUR_EPS);
}

enum { N = 3, HC = 2, D = 96, R = 8, IN = 40, OUT = 24, G = 2 };

static void entry_want(const float *an, const float *s, const float *gs, const float *gm, const float *a,
                       const float *b, bool swap, double *want)
{
  for (int row = 0; row < N * HC; row++)
  {
    const float *ar = an + row * D, *sr = s + row * D;
    const double ra = rmsd(ar, D, 1), rs = rmsd(sr, D, 1), rn = rmsd(sr, D, rs);
    double m[R] = {0}, pair[2 * D];
    for (int i = 0; i < D; i++)
      pair[swap ? D + i : i] = sr[i] / rs, pair[swap ? i : D + i] = ar[i] / ra;
    for (int j = 0; j < R; j++)
      for (int i = 0; i < 2 * D; i++)
        m[j] += pair[i] * a[i * R + j];
    for (int i = 0; i < D; i++)
    {
      double delta = 0;
      for (int j = 0; j < R; j++)
        delta += m[j] * b[j * D + i];
      const int w = (row % HC) * D + i;
      const double s_hat = sr[i] / rs * (ra / rn);
      want[row * D + i] = ar[i] + tanh(gs[w]) * (s_hat - ar[i]) + gm[w] * delta;
    }
  }
}

int main(void)
{
  printf("[test_recur_ref] start\n");
  unsigned seed = 7;
  static float a[G * IN * R], b[G * R * OUT], x[N * G * IN], y[N * G * OUT], y1[G * OUT];
  static double want[N * G * OUT], mut[N * G * OUT];
  for (size_t i = 0; i < sizeof a / sizeof *a; i++)
    a[i] = rnd(&seed) * 0.2f;
  for (size_t i = 0; i < sizeof b / sizeof *b; i++)
    b[i] = rnd(&seed) * 0.2f;
  for (size_t i = 0; i < sizeof x / sizeof *x; i++)
    x[i] = rnd(&seed);
  /* lora_add: the grouped delta, scale 2, onto y; a row alone the same bits */
  memset(y, 0, sizeof y);
  const RecurLoraDev l = {a, b, IN, OUT, R, G, 2.0f};
  assert(recur_ref_lora_add(&l, x, G * IN, N, y, G * OUT));
  for (int t = 0; t < N; t++)
    for (int g = 0; g < G; g++)
      for (int o = 0; o < OUT; o++)
      {
        double acc = 0;
        for (int j = 0; j < R; j++)
        {
          double m = 0;
          for (int i = 0; i < IN; i++)
            m += (double)x[t * G * IN + g * IN + i] * a[g * IN * R + i * R + j];
          acc += m * b[g * R * OUT + j * OUT + o];
        }
        want[t * G * OUT + g * OUT + o] = 2 * acc, mut[t * G * OUT + g * OUT + o] = acc;
      }
  printf("  lora_add       rel %.2e (mutation, scale 1: %.2e)\n", rel(y, want, N * G * OUT), rel(y, mut, N * G * OUT));
  assert(rel(y, want, N * G * OUT) < TOL && rel(y, mut, N * G * OUT) > 100 * TOL);
  memset(y1, 0, sizeof y1);
  assert(recur_ref_lora_add(&l, x + 2 * G * IN, G * IN, 1, y1, G * OUT));
  assert(!memcmp(y1, y + 2 * G * OUT, sizeof y1));
  for (int i = 0; i < G * OUT; i++)
    y1[i] = sinf((float)i);
  float onto[G * OUT];
  memcpy(onto, y1, sizeof onto);
  assert(recur_ref_lora_add(&l, x + 2 * G * IN, G * IN, 1, onto, G * OUT));
  for (int i = 0; i < G * OUT; i++)
    assert(onto[i] == y1[i] + y[2 * G * OUT + i]);
  printf("  lora_add       a row alone the same bits; added onto y\n");
  /* the entry: against the formula; zero gates the anchor's bits; in place the same bits */
  static float an[N * HC * D], s[N * HC * D], gs[HC * D], gm[HC * D], ea[2 * D * R], eb[R * D], out[N * HC * D];
  static double ew[N * HC * D], em[N * HC * D];
  for (int i = 0; i < N * HC * D; i++)
    an[i] = rnd(&seed) * 3.0f, s[i] = rnd(&seed) * 0.5f;
  for (int i = 0; i < HC * D; i++)
    gs[i] = rnd(&seed), gm[i] = rnd(&seed) * 0.5f;
  for (int i = 0; i < 2 * D * R; i++)
    ea[i] = rnd(&seed) * 0.1f;
  for (int i = 0; i < R * D; i++)
    eb[i] = rnd(&seed) * 0.1f;
  assert(recur_ref_entry_r5a(an, s, gs, gm, ea, eb, HC, D, R, N, out));
  entry_want(an, s, gs, gm, ea, eb, false, ew), entry_want(an, s, gs, gm, ea, eb, true, em);
  printf("  entry          rel %.2e (mutation, the pair's halves swapped: %.2e)\n", rel(out, ew, N * HC * D),
         rel(out, em, N * HC * D));
  assert(rel(out, ew, N * HC * D) < TOL && rel(out, em, N * HC * D) > 100 * TOL);
  static float z[HC * D], inplace[N * HC * D];
  assert(recur_ref_entry_r5a(an, s, z, z, ea, eb, HC, D, R, N, out));
  assert(!memcmp(out, an, sizeof an));
  assert(recur_ref_entry_r5a(an, s, gs, gm, ea, eb, HC, D, R, N, out));
  memcpy(inplace, s, sizeof s);
  assert(recur_ref_entry_r5a(an, inplace, gs, gm, ea, eb, HC, D, R, N, inplace));
  assert(!memcmp(inplace, out, sizeof out));
  printf("  entry          zero gates the anchor's bits; in place the same bits\n");
  /* LoopCD: against the formula; omega 0 the input's bits */
  float cd[N * D];
  double cw[N * D], cm[N * D];
  assert(recur_ref_cd(an, s, 0.3f, N, D, cd));
  for (int r = 0; r < N; r++)
    for (int sign = 0; sign < 2; sign++)
    {
      double sf = 0, sp = 0, p[D];
      const double om = sign ? -0.3 : 0.3;
      for (int i = 0; i < D; i++)
        p[i] = an[r * D + i] + om * (an[r * D + i] - s[r * D + i]), sf += (double)an[r * D + i] * an[r * D + i],
        sp += p[i] * p[i];
      const double k = sqrt(sf / D + RECUR_EPS) / sqrt(sp / D + RECUR_EPS);
      for (int i = 0; i < D; i++)
        (sign ? cm : cw)[r * D + i] = p[i] * k;
    }
  printf("  cd             rel %.2e (mutation, omega's sign: %.2e)\n", rel(cd, cw, N * D), rel(cd, cm, N * D));
  assert(rel(cd, cw, N * D) < TOL && rel(cd, cm, N * D) > 100 * TOL);
  assert(recur_ref_cd(an, s, 0.0f, N, D, cd));
  assert(!recur_ref_cd(an, s, 0.3f, 0, D, cd) && !recur_ref_lora_add(&(RecurLoraDev){a, b, IN, OUT, 12, G, 2.0f}, x,
                                                                       G * IN, N, y, G * OUT));
  /* non-finite scalars and 32-bit stride/row overflows refused without writing */
  assert(!recur_ref_cd(an, s, NAN, N, D, cd) && !recur_ref_cd(an, s, INFINITY, N, D, cd));
  assert(!recur_ref_lora_add(&(RecurLoraDev){a, b, IN, OUT, R, G, NAN}, x, G * IN, N, y, G * OUT));
  assert(!recur_ref_lora_add(&(RecurLoraDev){a, b, IN, OUT, R, G, INFINITY}, x, G * IN, N, y, G * OUT));
  assert(!recur_ref_lora_add(&(RecurLoraDev){a, b, 1u << 20, OUT, R, 1u << 16, 2.0f}, x, UINT32_MAX, N, y, G * OUT));
  assert(!recur_ref_entry_r5a(an, s, gs, gm, ea, eb, HC, (1u << 31), R, 1, out));
  assert(!recur_ref_entry_r5a(an, s, gs, gm, ea, eb, 1u << 20, D, R, 1u << 16, out));
  assert(!memcmp(cd, an, sizeof cd));
  { /* recur_ref_hist: NULL prev[j] and invalid rank must fail closed */
    static float dummy[64];
    const RecurHistDev hh = {dummy, dummy, dummy, dummy, dummy, NULL, dummy, dummy, dummy, dummy, 1, 8, 4};
    const float *bad_prev[1] = {NULL};
    assert(!recur_ref_hist(&hh, dummy, bad_prev, 2, 1, NULL, dummy));
    RecurHistDev bad_r = hh;
    bad_r.rank = 3;
    assert(!recur_ref_hist(&bad_r, dummy, NULL, 1, 1, NULL, dummy));
  }
  printf("  cd             omega 0 the input's bits\n");
  printf("[test_recur_ref] ok\n");
  return 0;
}
