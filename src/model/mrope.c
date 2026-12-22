#include "osmos/model/mrope.h"

/* a sequence's rotary positions with images in it (osmos/model/mrope.h) */

uint64_t mrope_rows(MropeGrid g)
{
  const uint64_t hw = (uint64_t)g.h * g.w;
  if (!g.t || !hw)
    return 0;
  return g.t > UINT64_MAX / hw ? UINT64_MAX : g.t * hw;
}

bool mrope_fits(uint32_t block, uint32_t back)
{
  return block >= 1 && block - 1 < MROPE_RING && back < MROPE_RING - (block - 1);
}

static const int32_t *cell(const MropeRing *r, int32_t c) { return r->at[(uint32_t)c % MROPE_RING]; }

static bool after_ok(const int32_t *p, int32_t *out)
{
  int32_t m = p[0];
  for (int a = 1; a < MROPE_AXES; a++)
    m = p[a] > m ? p[a] : m;
  if (m >= INT32_MAX)
    return false;
  *out = m + 1;
  return true;
}

int32_t mrope_text(const MropeRing *r, int32_t pos)
{
  int32_t v = 0;
  return pos <= 0 ? 0 : after_ok(cell(r, pos - 1), &v) ? v : INT32_MAX;
}

static void grid_at(MropeGrid g, uint64_t row, int32_t *p)
{
  const uint64_t hw = (uint64_t)g.h * g.w;
  p[0] = (int32_t)(row / hw), p[1] = (int32_t)(row / g.w % g.h), p[2] = (int32_t)(row % g.w);
}

const char *mrope_run(const MropeRing *r, int32_t pos, uint32_t back, uint32_t n, const MropeSpan *sp, uint32_t k,
                      MropePos *out)
{
  if (!r || (!out && (back || n)) || pos < 0 || back > (uint32_t)pos || back >= MROPE_RING || (k && !sp))
    return "positions: back past the sequence or the ring";
  if ((uint64_t)pos + n > (uint64_t)INT32_MAX)
    return "positions: position past INT32_MAX";
  for (uint32_t i = 0; i < back; i++)
  {
    const int32_t *p = cell(r, pos - (int32_t)back + (int32_t)i);
    for (int a = 0; a < MROPE_AXES; a++)
      out[i][a] = p[a];
  }
  MropePos *run = out + back;
  uint32_t t = 0;
  for (uint32_t s = 0; s <= k; s++)
  {
    const uint32_t end = s < k ? sp[s].at : n;
    if (s < k && (sp[s].at < t || sp[s].at >= n || !sp[s].n || sp[s].n > n - sp[s].at))
      return "an image span out of order, empty or past its run";
    for (; t < end; t++) /* text: the position after the cell before */
    {
      int32_t v = 0;
      if (pos + (int32_t)t != 0 && !after_ok(t ? run[t - 1] : cell(r, pos - 1), &v))
        return "positions: position overflow";
      for (int a = 0; a < MROPE_AXES; a++)
        run[t][a] = v;
    }
    if (s == k)
      break;
    const MropeSpan *q = &sp[s];
    const bool flat = !q->grid.t && !q->grid.h && !q->grid.w;
    if (!flat)
    {
      const uint64_t hw = (uint64_t)q->grid.h * q->grid.w;
      if (!q->grid.t || !hw || q->grid.t > UINT64_MAX / hw || (uint64_t)q->from + q->n > q->grid.t * hw ||
          q->grid.t > (uint32_t)INT32_MAX || q->grid.h > (uint32_t)INT32_MAX || q->grid.w > (uint32_t)INT32_MAX)
        return "an image span's rows past its grid";
    }
    int32_t origin = 0;
    if (q->from && !flat)
    { /* a continuation: the cell before is its image's row from - 1 */
      if (pos + (int32_t)t == 0)
        return "an image span continuing nothing (at the sequence's start)";
      const int32_t *prev = t ? run[t - 1] : cell(r, pos - 1);
      int32_t g[MROPE_AXES];
      grid_at(q->grid, q->from - 1, g);
      origin = prev[0] - g[0];
      for (int a = 1; a < MROPE_AXES; a++)
        if (prev[a] - g[a] != origin)
          return "an image span continuing a cell not its image's row before";
      if (origin < 0) /* (a cell its image's row before by its axes' differences, but past position 0) */
        return "an image span continuing a cell not its image's row before";
    }
    else if (pos + (int32_t)t != 0 && !after_ok(t ? run[t - 1] : cell(r, pos - 1), &origin))
      return "positions: position overflow";
    for (uint32_t i = 0; i < q->n; i++, t++)
    {
      if (flat) /* 1-D: each row at the text position after the one before */
      {
        int32_t v = 0;
        if (pos + (int32_t)t != 0 && !after_ok(t ? run[t - 1] : cell(r, pos - 1), &v))
          return "positions: position overflow";
        for (int a = 0; a < MROPE_AXES; a++)
          run[t][a] = v;
        continue;
      }
      int32_t g[MROPE_AXES];
      grid_at(q->grid, (uint64_t)q->from + i, g);
      for (int a = 0; a < MROPE_AXES; a++)
      {
        if (origin > INT32_MAX - g[a])
          return "positions: position overflow";
        run[t][a] = origin + g[a];
      }
    }
  }
  return 0;
}

bool mrope_plain(const MropePos *p, int32_t c0, uint32_t n)
{
  for (uint32_t i = 0; i < n; i++)
    for (int a = 0; a < MROPE_AXES; a++)
      if (p[i][a] != c0 + (int32_t)i)
        return false;
  return true;
}

void mrope_keep(MropeRing *r, int32_t c0, const MropePos *p, uint32_t n)
{
  const uint32_t skip = n > MROPE_RING ? n - MROPE_RING : 0;
  for (uint32_t i = skip; i < n; i++)
    for (int a = 0; a < MROPE_AXES; a++)
      r->at[(uint32_t)(c0 + (int32_t)i) % MROPE_RING][a] = p[i][a];
}

void mrope_cells(const MropeRing *r, int32_t c0, uint32_t n, MropePos *out)
{
  for (uint32_t i = 0; i < n; i++)
    for (int a = 0; a < MROPE_AXES; a++)
      out[i][a] = cell(r, c0 + (int32_t)i)[a];
}

bool mrope_imrope(const int sections[4], uint32_t pairs, uint8_t *axis)
{
  if (!sections || (pairs && !axis))
    return false;
  int64_t sum64 = 0;
  for (int k = 0; k < 4; k++)
  {
    if (sections[k] < 0 || sections[k] > INT32_MAX / 3)
      return false;
    sum64 += sections[k];
  }
  if (sum64 <= 0 || sum64 > INT32_MAX)
    return false;
  const int sum = (int)sum64;
  for (uint32_t i = 0; i < pairs; i++)
  {
    const int s = (int)(i % (uint32_t)sum);
    axis[i] = s % 3 == 1 && s < 3 * sections[1]   ? 1
              : s % 3 == 2 && s < 3 * sections[2] ? 2
              : s % 3 == 0 && s < 3 * sections[0] ? 0
                                                  : MROPE_AXES;
    if (axis[i] == MROPE_AXES)
      return false;
  }
  return true;
}
