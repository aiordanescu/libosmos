/* a step's picks grouped by expert (osmos/model/moe_route.h): one counting sort, then the runs, slots and entries */
#include <stdlib.h>
#include <string.h>

#include "osmos/model/moe_route.h"

uint64_t moe_route_slots(uint64_t picks, uint64_t experts, uint32_t tile)
{
  return tile ? picks + experts * (tile - 1) : picks;
}

bool moe_route(const int32_t *idx, uint32_t picks, uint32_t k, uint32_t experts, uint32_t tile, MoeRoute *r)
{
  if (!r || !k || !experts || !tile || (picks && !idx))
    return false;
  uint32_t *at = r->estart; /* expert e's rows from at[e]: its picks' count, their running sum, then its end */
  memset(at, 0, ((size_t)experts + 1) * sizeof *at);
  for (uint32_t m = 0; m < picks; m++)
  {
    if (idx[m] < 0 || (uint32_t)idx[m] >= experts)
      return false;
    at[idx[m] + 1]++;
  }
  for (uint32_t e = 0; e < experts; e++)
    at[e + 1] += at[e];
  for (uint32_t m = 0; m < picks; m++) /* pick order: an expert's rows its picks in order */
  {
    const uint32_t q = at[idx[m]]++;
    r->by[q] = m, r->row[m] = q;
  }
  uint32_t first = 0, runs = 0, slots = 0;
  for (uint32_t e = 0; e < experts; e++) /* (at[e] now e's end) */
  {
    const uint32_t end = at[e];
    if (end == first)
      continue;
    r->expert[runs] = e, r->start[runs] = first, r->count[runs] = end - first, r->slot0[runs] = slots;
    for (uint32_t q = first; q < end; q++)
      r->gidx[slots + q - first] = (int32_t)(r->by[q] / k), r->hidx[slots + q - first] = (int32_t)q;
    const uint32_t padded = (end - first + tile - 1) / tile * tile;
    for (uint32_t s = slots + end - first; s < slots + padded; s++)
      r->gidx[s] = r->hidx[s] = -1;
    slots += padded, runs++, first = end;
  }
  r->runs = runs, r->slots = slots;
  return true;
}

/* Emit remainder chunks (1 <= rem < chunk) in ascending or descending rem, ascending run order via O(runs + chunk) buckets */
static uint32_t emit_remainders(const MoeRoute *r, uint32_t chunk, const bool *keep, bool want, bool ascending,
                                MoeEntry *out)
{
  if (chunk <= 1)
    return 0;
  uint32_t stk[256];
  uint32_t *pos = chunk <= 256 ? stk : calloc(chunk, sizeof *pos);
  if (!pos)
  {
    uint32_t ne = 0;
    for (uint32_t k = 1; k < chunk; k++)
    {
      const uint32_t c = ascending ? k : chunk - k;
      for (uint32_t j = 0; j < r->runs; j++)
        if ((!keep || keep[j] == want) && r->count[j] % chunk == c)
          out[ne++] = (MoeEntry){j, r->count[j] - c, c};
    }
    return ne;
  }
  if (pos == stk)
    memset(stk, 0, chunk * sizeof *stk);
  for (uint32_t j = 0; j < r->runs; j++)
    if (!keep || keep[j] == want)
    {
      const uint32_t rem = r->count[j] % chunk;
      if (rem)
        pos[rem]++;
    }
  uint32_t base = 0;
  for (uint32_t k = 1; k < chunk; k++)
  {
    const uint32_t c = ascending ? k : chunk - k;
    const uint32_t cnt = pos[c];
    pos[c] = base;
    base += cnt;
  }
  for (uint32_t j = 0; j < r->runs; j++)
    if (!keep || keep[j] == want)
    {
      const uint32_t rem = r->count[j] % chunk;
      if (rem)
        out[pos[rem]++] = (MoeEntry){j, r->count[j] - rem, rem};
    }
  if (pos != stk)
    free(pos);
  return base;
}

uint32_t moe_q8_entries(const MoeRoute *r, uint32_t chunk, const bool *keep, bool want, MoeEntry *out)
{
  if (!r || !out || !chunk)
    return 0;
  uint32_t ne = 0;
  /* Pass 1: full chunks (count == chunk) in ascending run, ascending offset order */
  for (uint32_t j = 0; j < r->runs; j++)
    if (!keep || keep[j] == want)
      for (uint32_t off = 0; off + chunk <= r->count[j]; off += chunk)
        out[ne++] = (MoeEntry){j, off, chunk};
  return ne + emit_remainders(r, chunk, keep, want, false, out + ne);
}

bool moe_entries(const MoeRoute *r, uint32_t chunk, MoeEntry *out, uint32_t *n)
{
  /* ascending count (1 .. chunk), then ascending run, then ascending offset via O(runs + chunk) buckets */
  if (!r || !out || !n || !chunk || chunk >= (1u << MOE_CHUNK_BITS) || r->runs >= (1u << MOE_RUN_BITS))
    return false;
  uint32_t ne = emit_remainders(r, chunk, NULL, false, true, out);
  for (uint32_t j = 0; j < r->runs; j++)
    for (uint32_t off = 0; off + chunk <= r->count[j]; off += chunk)
      out[ne++] = (MoeEntry){j, off, chunk};
  *n = ne;
  return true;
}
