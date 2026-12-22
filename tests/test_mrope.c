#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/mrope.h"

/* osmos/model/mrope.h against Hugging Face's own positions (tests/fixtures/mrope_hf.txt: tools/gen_mrope_fixtures.py,
   Qwen3_5Model.get_rope_index): every prompt whole, then read in runs of every size from 1 (each run's cells and the
   block's members before it, the continuation spans an image cut leaves), the ring a sequence keeps, the refusals */

#define MAX_TOK 2048
#define MAX_IMG 8
#define BLOCK 4 /* QSA's pooled block (compress_ratios): the members a run reads back */

typedef struct
{
  char name[64];
  uint32_t n, k;
  MropeSpan img[MAX_IMG]; /* at, n, from 0, grid */
  int32_t pos[MAX_TOK][MROPE_AXES];
} Case;

static int axis_hf[64], n_axis;
static int sections[4];

static int load(Case *cs, int cap)
{
  FILE *f = fopen("tests/fixtures/mrope_hf.txt", "r");
  assert(f);
  static char line[1 << 16];
  int n = -1, axis_row = 0;
  while (fgets(line, sizeof line, f))
  {
    char *p = line;
    if (!strncmp(line, "axis ", 5))
    {
      p += 5;
      for (int i = 0; i < 4; i++)
        sections[i] = (int)strtol(p, &p, 10);
      while (*p && *p != '\n')
        axis_hf[n_axis++] = (int)strtol(p, &p, 10);
    }
    else if (!strncmp(line, "case ", 5))
    {
      assert(++n < cap);
      unsigned tok = 0;
      assert(sscanf(line + 5, "%63s %u", cs[n].name, &tok) == 2 && tok <= MAX_TOK);
      cs[n].n = tok, cs[n].k = 0, axis_row = 0;
    }
    else if (!strncmp(line, "image ", 6))
    {
      MropeSpan *s = &cs[n].img[cs[n].k++];
      assert(sscanf(line + 6, "%u %u %u %u", &s->at, &s->grid.t, &s->grid.h, &s->grid.w) == 4);
      s->n = (uint32_t)mrope_rows(s->grid), s->from = 0;
    }
    else if (!strncmp(line, "pos ", 4))
    {
      p += 4;
      for (uint32_t i = 0; i < cs[n].n; i++)
        cs[n].pos[i][axis_row] = (int32_t)strtol(p, &p, 10);
      axis_row++;
    }
  }
  fclose(f);
  return n + 1;
}

static void same(const Case *c, const MropePos *got, uint32_t c0, uint32_t n, const char *what)
{
  for (uint32_t i = 0; i < n; i++)
    for (int a = 0; a < MROPE_AXES; a++)
      if (got[i][a] != c->pos[c0 + i][a])
      {
        printf("  %s %s: cell %u axis %d is %d, HF's %d\n", c->name, what, c0 + i, a, got[i][a], c->pos[c0 + i][a]);
        assert(0);
      }
}

/* the case read in runs of `step` tokens: each run's spans the images' parts in it (from: the rows before) */
static void runs_of(const Case *c, uint32_t step)
{
  MropeRing ring;
  memset(&ring, 0, sizeof ring);
  static MropePos out[MAX_TOK + BLOCK];
  for (uint32_t pos = 0; pos < c->n; pos += step)
  {
    const uint32_t n = c->n - pos < step ? c->n - pos : step, back = pos % BLOCK;
    MropeSpan sp[MAX_IMG];
    uint32_t k = 0;
    for (uint32_t i = 0; i < c->k; i++)
    {
      const uint32_t a = c->img[i].at > pos ? c->img[i].at : pos;
      const uint32_t e = c->img[i].at + c->img[i].n < pos + n ? c->img[i].at + c->img[i].n : pos + n;
      if (a < e)
        sp[k++] = (MropeSpan){a - pos, e - a, a - c->img[i].at, c->img[i].grid};
    }
    const char *why = mrope_run(&ring, (int32_t)pos, back, n, sp, k, out);
    if (why)
      printf("  %s step %u at %u: %s\n", c->name, step, pos, why);
    assert(!why);
    same(c, out, pos - back, back + n, "run");
    bool plain = true; /* text's alone: each cell at itself */
    for (uint32_t i = 0; i < back + n; i++)
      for (int a = 0; a < MROPE_AXES; a++)
        plain = plain && c->pos[pos - back + i][a] == (int32_t)(pos - back + i);
    assert(mrope_plain(out, (int32_t)(pos - back), back + n) == plain);
    mrope_keep(&ring, (int32_t)pos, out + back, n);
  }
  /* the ring the last MROPE_RING cells', and the text after the prompt at its greatest position + 1 */
  const uint32_t keep = c->n < MROPE_RING ? c->n : MROPE_RING;
  MropePos tail[MROPE_RING];
  mrope_cells(&ring, (int32_t)(c->n - keep), keep, tail);
  same(c, tail, c->n - keep, keep, "ring");
  int32_t most = 0;
  for (uint32_t i = 0; i < c->n; i++)
    for (int a = 0; a < MROPE_AXES; a++)
      most = c->pos[i][a] > most ? c->pos[i][a] : most;
  assert(mrope_text(&ring, (int32_t)c->n) == most + 1);
}

static void refusals(const Case *c)
{
  MropeRing ring;
  memset(&ring, 0, sizeof ring);
  static MropePos out[MAX_TOK + BLOCK];
  const MropeSpan *im = &c->img[0];
  MropeSpan sp[2] = {*im, *im};
  assert(mrope_run(&ring, 0, 1, 4, NULL, 0, out));             /* back past the sequence */
  assert(mrope_run(&ring, 64, MROPE_RING, 4, NULL, 0, out));   /* back past the ring */
  assert(mrope_run(&ring, 0, 0, c->n, sp, 2, out));            /* the same span twice: out of order */
  sp[0].n = c->n;
  assert(mrope_run(&ring, 0, 0, c->n, sp, 1, out));            /* past the run */
  sp[0] = (MropeSpan){10, 1, 0, {1, 1, 1}};
  assert(mrope_run(&ring, 0, 0, 4, sp, 1, out));               /* at past n: must not underflow n - at */
  sp[0] = (MropeSpan){0, 1, 0, {1u << 22, 1u << 21, 1u << 21}}; /* t*h*w wraps uint64 to 0: refused, not flat */
  assert(mrope_run(&ring, 0, 0, 1, sp, 1, out));
  sp[0] = *im, sp[0].from = 1;
  assert(mrope_run(&ring, 0, 0, c->n, sp, 1, out));            /* its rows past its grid's */
  sp[0] = (MropeSpan){0, 1, 1, im->grid};
  assert(mrope_run(&ring, 0, 0, 1, sp, 1, out));               /* a continuation at cell 0 */
  { /* a continuation whose cell before matches its image's row before on every axis but sits below it: a 3x2x2
       grid's row 7 is (1, 1, 1), text's cell 0 (0, 0, 0) - its origin -1, refused */
    MropeRing r0 = {0};
    const MropePos z = {0, 0, 0};
    mrope_keep(&r0, 0, &z, 1);
    const MropeSpan neg = {0, 1, 8, {3, 2, 2}};
    assert(mrope_run(&r0, 1, 0, 1, &neg, 1, out));
  }
  assert(!mrope_run(&ring, 0, 0, 3, NULL, 0, out));
  mrope_keep(&ring, 0, out, 3);                                /* text 0, 1, 2 */
  sp[0] = (MropeSpan){0, 1, 2, {1, 2, 2}};                     /* row 2 (0, 1, 0) after (2, 2, 2): not its row 1 */
  assert(mrope_run(&ring, 3, 0, 1, sp, 1, out));
  { /* int32 overflow guards: pos + n > INT32_MAX, after(INT32_MAX), and origin + g[a] > INT32_MAX */
    MropeRing ro = {0};
    const MropePos z0 = {0, 0, 0};
    mrope_keep(&ro, INT32_MAX - 2, &z0, 1);
    assert(mrope_run(&ro, INT32_MAX - 1, 0, 3, NULL, 0, out));
    const MropePos hi = {INT32_MAX, 0, 0};
    mrope_keep(&ro, 0, &hi, 1);
    assert(mrope_run(&ro, 1, 0, 1, NULL, 0, out));
    const MropePos near = {INT32_MAX - 1, 0, 0};
    mrope_keep(&ro, 0, &near, 1);
    const MropeSpan big = {0, 4, 0, {1, 2, 2}};
    assert(mrope_run(&ro, 1, 0, 4, &big, 1, out));
  }
  printf("  refusals: back past the sequence or ring, spans out of order or past the run or grid, a continuation at "
         "cell 0 or after a cell not its image's\n");
}

int main(void)
{
  printf("[test_mrope] start\n");
  static Case cs[16];
  const int n = load(cs, 16);
  assert(n >= 6 && n_axis == 32);
  uint8_t axis[32];
  assert(mrope_imrope(sections, 32, axis));
  for (int i = 0; i < 32; i++)
    assert(axis[i] == axis_hf[i]);
  const int fourth[4] = {11, 11, 9, 1};
  assert(!mrope_imrope(fourth, 32, axis)); /* a pair falls to e: refused */
  printf("  interleaved M-RoPE: sections 11/11/10's 32 pairs' axes HF's (recomposition_frequencies)\n");
  for (int i = 0; i < n; i++)
  {
    static MropePos out[MAX_TOK];
    MropeRing ring;
    memset(&ring, 0, sizeof ring);
    assert(!mrope_run(&ring, 0, 0, cs[i].n, cs[i].img, cs[i].k, out));
    same(&cs[i], out, 0, cs[i].n, "whole");
    for (uint32_t step = 1; step <= cs[i].n; step += step < 8 ? 1 : 7)
      runs_of(&cs[i], step);
    printf("  %s: %u tokens, %u images - HF's positions whole and in runs of 1 .. %u\n", cs[i].name, cs[i].n, cs[i].k,
           cs[i].n);
  }
  refusals(&cs[0]);
  assert(mrope_fits(4, 8) && !mrope_fits(32, 8) && !mrope_fits(0, 8));
  assert(!mrope_fits(UINT32_MAX, 1) && !mrope_fits(1, UINT32_MAX));
  const int neg_sec[4] = {16, 16, -2, 0};
  assert(!mrope_imrope(NULL, 32, axis) && !mrope_imrope(sections, 32, NULL) && !mrope_imrope(neg_sec, 32, axis));
  printf("[test_mrope] ok\n");
  return 0;
}
