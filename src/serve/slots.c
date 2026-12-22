/* the kept conversations' store lifecycle, O(1) counters, pin and LRU trims (osmos/serve/slots.h, slots_impl.h) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "osmos/err.h"
#include "slots_impl.h"

bool slots_fail(char *err, const char *why) { return osmos_fail(err, "slots: %s", why); }

uint64_t slots_now_ns(void)
{
  struct timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  return t.tv_sec > 0 ? (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec : 0;
}

/* strictly later stamp than any before it on this store (two puts within a clock tick stay ordered; zero globals) */
uint64_t slots_stamp(Slots *s)
{
  const uint64_t t = slots_now_ns();
  s->last_stamp = t > s->last_stamp ? t : s->last_stamp + 1;
  return s->last_stamp;
}

/* 128-bit slot filename hash (single-pass interleaved forward + reverse FNV-1a: 2x ILP, bit-exact) */
void slots_name_of(const Slots *s, const int32_t *tokens, uint32_t n, char out[SLOTS_NAME_CAP])
{
  uint64_t h1 = fnv(&s->o.identity, sizeof s->o.identity, FNV_SEED);
  uint64_t h2 = fnv(&s->o.identity, sizeof s->o.identity, fnv(&n, sizeof n, FNV_SEED2));
  const uint8_t *fwd = (const uint8_t *)tokens;
  for (uint32_t i = 0; i < n; i++)
  {
    const uint8_t *p1 = fwd + (size_t)i * 4;
    const uint8_t *p2 = fwd + (size_t)(n - 1u - i) * 4;
    for (int k = 0; k < 4; k++)
    {
      h1 = (h1 ^ p1[k]) * FNV_PRIME;
      h2 = (h2 ^ p2[k]) * FNV_PRIME;
    }
  }
  snprintf(out, SLOTS_NAME_CAP, "slot-%016llx%016llx", (unsigned long long)h1, (unsigned long long)h2);
}

void slots_drop(Slots *s, uint32_t i)
{
  if (s->e[i].spill)
    (void)slots_async_wait_entry(s, i, true, false);
  if (s->e[i].state)
    s->n_ram--, s->ram_bytes -= s->e[i].bytes;
  else
    s->dir_bytes -= s->e[i].bytes;
  free(s->e[i].tokens), free(s->e[i].state);
  s->e[i] = s->e[--s->n];
  if (s->pin == (int64_t)i)
    s->pin = -1;
  else if (s->pin == (int64_t)s->n)
    s->pin = (int64_t)i;
}

bool slots_grow(Slots *s)
{
  if (s->n < s->cap)
    return true;
  if (s->cap > UINT32_MAX / 2)
    return false;
  const uint32_t cap = s->cap ? 2 * s->cap : 16;
  Entry *e = realloc(s->e, (size_t)cap * sizeof *e);
  if (!e)
    return false;
  s->e = e, s->cap = cap;
  return true;
}

bool slots_entry_older(const Entry *a, const Entry *b)
{
  return a->used < b->used || (a->used == b->used && strcmp(a->name, b->name) < 0);
}

uint64_t slots_live_ram_bytes(const Slots *s) { return s->ram_bytes + s->inflight_bytes; }

/* write a RAM entry synchronously to the folder and transition its counters; unlinks on write failure */
bool slots_write_entry_sync(Slots *s, Entry *e)
{
  if (!slots_write_bin(s, e->name, e->state, e->bytes) || !slots_write_meta(s, e))
  {
    slots_unlink_entry(s, e->name);
    return false;
  }
  free(e->state);
  e->state = NULL;
  s->n_ram--, s->ram_bytes -= e->bytes, s->dir_bytes += e->bytes;
  return true;
}

/* entry *idx from RAM to the folder (async when writer enabled, else synchronous .bin + .meta) */
bool slots_to_dir(Slots *s, uint32_t *idx)
{
  if (s->writer)
    return slots_async_enqueue(s, idx);
  return slots_write_entry_sync(s, &s->e[*idx]);
}

uint32_t slots_in_ram(const Slots *s) { return s ? s->n_ram : 0; }
uint32_t slots_in_dir(const Slots *s) { return s ? s->n - s->n_ram : 0; }
uint64_t slots_ram_bytes(const Slots *s) { return s ? slots_live_ram_bytes(s) : 0; }
uint64_t slots_dir_bytes(const Slots *s) { return s ? s->dir_bytes : 0; }
uint64_t slots_evictions(const Slots *s) { return s ? s->evictions : 0; }

void slots_pin(Slots *s, int64_t id)
{
  if (!s)
    return;
  s->pin = (id >= 0 && (uint64_t)id < s->n) ? id : -1;
  if (s->pin >= 0)
    s->e[s->pin].used = slots_stamp(s);
}

int64_t slots_pinned(const Slots *s) { return s ? s->pin : -1; }

/* the least recently used entry in RAM (dir false) or in the folder (true), other than `keep` and `s->pin`; -1 for none */
int64_t slots_lru(const Slots *s, bool dir, int64_t keep)
{
  int64_t best = -1;
  for (uint32_t i = 0; i < s->n; i++)
    if ((s->e[i].state == NULL) == dir && (int64_t)i != keep && (int64_t)i != s->pin &&
        (best < 0 || slots_entry_older(&s->e[i], &s->e[best])))
      best = i;
  return best;
}

static uint64_t gb_to_bytes(double gb)
{
  const double raw = gb * SLOTS_GIB;
  if (raw >= (double)UINT64_MAX)
    return UINT64_MAX;
  return (uint64_t)raw;
}

/* the folder under gb: its least recently used removed, never `keep` */
void slots_trim_dir(Slots *s, int64_t keep)
{
  if (!s->dir || s->o.gb <= 0.0)
    return;
  const uint64_t cap = gb_to_bytes(s->o.gb);
  while (s->dir_bytes > cap)
  {
    const int64_t i = slots_lru(s, true, keep);
    if (i < 0)
      return;
    if (s->e[i].spill)
      (void)slots_async_wait_entry(s, (uint32_t)i, true, true);
    else
      slots_unlink_entry(s, s->e[i].name);
    slots_drop(s, (uint32_t)i);
    s->evictions++;
    if (keep == (int64_t)s->n) /* (drop moved the last entry into i) */
      keep = i;
  }
}

/* evict RAM entry idx to folder (or drop if no folder); false if folder write failed (entry dropped) */
bool slots_evict_ram_idx(Slots *s, uint32_t idx)
{
  if (!s->dir)
  {
    slots_drop(s, idx);
    s->evictions++;
    return true;
  }
  if (!slots_to_dir(s, &idx))
  {
    slots_drop(s, idx);
    s->evictions++;
    return false;
  }
  slots_trim_dir(s, (int64_t)idx);
  return true;
}

/* evict one unpinned LRU RAM entry to folder (or drop if no folder); false if folder write failed */
bool slots_evict_ram_one(Slots *s)
{
  const int64_t i = slots_lru(s, false, -1);
  if (i < 0)
    return true; /* nothing unpinned left */
  return slots_evict_ram_idx(s, (uint32_t)i);
}

Slots *slots_create(const SlotsOptions *o, char err[OSMOS_ERR])
{
  if (!o || !o->cap)
    return slots_fail(err, "no options, or a cap of 0"), NULL;
  if (!isfinite(o->gb) || !isfinite(o->days))
    return slots_fail(err, "gb and days must be finite"), NULL;
  Slots *s = calloc(1, sizeof *s);
  if (!s)
    return slots_fail(err, "out of memory"), NULL;
  s->o = *o;
  s->dirfd = -1, s->lockfd = -1, s->pin = -1;
  if (o->dir)
  {
    if (!(s->dir = strdup(o->dir)))
      return slots_destroy(s), slots_fail(err, "out of memory"), NULL;
    if (!slots_dir_open(s, err) || !slots_index_dir(s, err) || !slots_async_start(s, err))
      return slots_destroy(s), NULL;
  }
  return s;
}

void slots_destroy(Slots *s)
{
  if (!s)
    return;
  slots_async_stop(s);
  slots_dir_close(s);
  for (uint32_t i = 0; i < s->n; i++)
    free(s->e[i].tokens), free(s->e[i].state);
  free(s->e), free(s->dir), free(s);
}
