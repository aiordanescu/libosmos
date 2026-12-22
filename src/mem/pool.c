#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>

#include "osmos/mem/pool.h"
#include "osmos/err.h"

typedef struct Slot
{
  PoolUnit u;
  uint64_t off[POOL_PARTS];   /* each part's read's place in the unit's memory */
  uint64_t head[POOL_PARTS];  /* the part's slice inside its read (a read alignment's remainder; else 0) */
  PoolRange read[POOL_PARTS]; /* what is read for each part: its range, or the aligned range around it */
  uint64_t size;            /* the memory's bytes */
  uint8_t *dev;             /* its memory, reading or pinned; NULL cold */
  PoolState state;
  int holds;
  uint64_t released, next; /* when its last hold ended (the pool's clock); when it is wanted again (the caller's) */
  bool fresh;              /* read since its last release: no place of its own yet (pool_pass) */
  bool stale;              /* passed while fresh: evict before wanted units even when p->now == 0 */
} Slot;

typedef struct Spare
{
  uint8_t *dev;
  uint64_t size;
} Spare;

struct Pool
{
  Slot *s;
  size_t n;
  uint32_t *pinned, *pin_pos; /* dense list of POOL_PINNED unit indices and each unit's slot in it */
  size_t n_pinned;
  Spare *spare;
  size_t n_spare, cap_spare;
  uint64_t budget, bytes, spare_bytes, reading_bytes; /* bytes: every allocation held, units' and spares' */
  Slots slots;
  Fetcher fetcher;
  pool_event_fn on_event;
  void *event_arg;
  uint64_t clock;
  uint64_t now;   /* the caller's clock (pool_now): a unit whose next is before it is stale */
  size_t reading; /* units reading now */
};

static void emit(const Pool *p, PoolEventKind kind, uint32_t unit, uint64_t bytes)
{
  if (!p->on_event)
    return;
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  const PoolEvent ev = {kind, unit, bytes, p->bytes, (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec};
  p->on_event(&ev, p->event_arg);
}

static void release_memory(Pool *p, uint8_t *dev, uint64_t size)
{
  p->slots.free(dev, p->slots.ctx);
  p->bytes -= size;
}

/* memory no unit holds, kept for one of its size; freed at once when the list cannot grow */
static void keep_spare(Pool *p, uint8_t *dev, uint64_t size)
{
  if (p->n_spare == p->cap_spare)
  {
    const size_t cap = p->cap_spare ? p->cap_spare * 2 : 64;
    Spare *grown = realloc(p->spare, cap * sizeof *grown);
    if (!grown)
    {
      release_memory(p, dev, size);
      return;
    }
    p->spare = grown, p->cap_spare = cap;
  }
  p->spare[p->n_spare++] = (Spare){dev, size};
  p->spare_bytes += size;
}

static uint8_t *take_spare(Pool *p, uint64_t size)
{
  for (size_t i = p->n_spare; i-- > 0;)
    if (p->spare[i].size == size)
    {
      uint8_t *dev = p->spare[i].dev;
      p->spare_bytes -= p->spare[i].size;
      p->spare[i] = p->spare[--p->n_spare];
      return dev;
    }
  return NULL;
}

static void drop_spare(Pool *p)
{
  const Spare x = p->spare[--p->n_spare];
  p->spare_bytes -= x.size;
  release_memory(p, x.dev, x.size);
}

static void pin_add(Pool *p, uint32_t unit)
{
  p->pin_pos[unit] = (uint32_t)p->n_pinned;
  p->pinned[p->n_pinned++] = unit;
}

static void pin_del(Pool *p, uint32_t unit)
{
  const uint32_t pos = p->pin_pos[unit];
  const uint32_t last = p->pinned[--p->n_pinned];
  p->pinned[pos] = last;
  p->pin_pos[last] = pos;
}

/* a pinned unit gone: cold, its memory the caller's */
static uint8_t *unpin(Pool *p, Slot *s)
{
  const uint32_t unit = (uint32_t)(s - p->s);
  uint8_t *dev = s->dev;
  s->dev = NULL, s->state = POOL_COLD;
  pin_del(p, unit);
  emit(p, POOL_EV_UNPIN, unit, s->size);
  return dev;
}

/* how far room may reach: a pin's, every unheld unit; a want's, only those wanted after its time */
typedef struct Reach
{
  bool limited;
  uint64_t after;
} Reach;

/* when a unit is wanted for room's choice: its next, or - past it, not wanted then (a decode's expert not picked again)
   - stale: after every unit still wanted, so the first to go */
static uint64_t when(const Pool *p, const Slot *c) { return !c->stale && c->next >= p->now ? c->next : UINT64_MAX; }

static bool may_go(const Pool *p, const Slot *c, Reach r)
{
  return c->holds == 0 && (!r.limited || when(p, c) > r.after);
}

/* the unit room may take wanted furthest ahead (stale first); of those, the least recently released - of `size`
   bytes alone, or any (0). NULL for none */
static Slot *furthest(Pool *p, Reach r, uint64_t size)
{
  Slot *last = NULL;
  for (size_t i = 0; i < p->n_pinned; i++)
  {
    Slot *c = &p->s[p->pinned[i]];
    if (may_go(p, c, r) && (!size || c->size == size) &&
        (!last || when(p, c) > when(p, last) ||
         (when(p, c) == when(p, last) && (c->released < last->released || (c->released == last->released && c < last)))))
      last = c;
  }
  return last;
}

/* the bytes no room can be made from: units reading, or pinned and out of room's reach */
static uint64_t kept(const Pool *p, Reach r)
{
  uint64_t k = p->reading_bytes;
  for (size_t i = 0; i < p->n_pinned; i++)
  {
    const Slot *c = &p->s[p->pinned[i]];
    if (!may_go(p, c, r))
      k += c->size;
  }
  return k;
}

/* memory for `s`: a spare of its size, else room (dead spares freed if they cover the budget, else same-size reuse or
   spares then the furthest of the units in reach) and the allocator's - which, refusing, gets more room the same way
   until it fits. NULL when it cannot fit (nothing changed) or nothing more can go */
static uint8_t *room(Pool *p, const Slot *s, Reach r)
{
  uint8_t *dev = take_spare(p, s->size);
  if (dev)
    return dev;
  if (s->size <= p->budget - p->bytes && (dev = p->slots.alloc(s->size, p->slots.ctx)))
    return p->bytes += s->size, dev;
  if (p->n_spare && s->size > p->budget - p->bytes && s->size <= p->budget - (p->bytes - p->spare_bytes))
  {
    while (p->n_spare && s->size > p->budget - p->bytes)
      drop_spare(p);
    if (s->size <= p->budget - p->bytes && (dev = p->slots.alloc(s->size, p->slots.ctx)))
      return p->bytes += s->size, dev;
  }
  Slot *same = furthest(p, r, s->size); /* its memory reused as it is: no hole to find */
  if (same)
    return unpin(p, same);
  if (s->size > p->budget - p->bytes && s->size > p->budget - kept(p, r))
    return NULL;
  while (s->size > p->budget - p->bytes)
  {
    if (p->n_spare)
    {
      drop_spare(p);
      continue;
    }
    Slot *v = furthest(p, r, 0); /* one exists: kept() counted every unit that cannot go */
    release_memory(p, unpin(p, v), v->size);
  }
  for (;;) /* the allocator refusing with the budget's room made (its memory in pieces: an arena's): more room made, the
              spares then the units furthest, until it fits or nothing more can go */
  {
    if ((dev = p->slots.alloc(s->size, p->slots.ctx)))
    {
      p->bytes += s->size;
      return dev;
    }
    if (p->n_spare)
    {
      drop_spare(p);
      continue;
    }
    Slot *v = furthest(p, r, 0);
    if (!v)
      return NULL;
    release_memory(p, unpin(p, v), v->size);
  }
}

/* a read's need on the Fetcher: a pin's 0 (waited on now), a want's its `next` + 1 - so 0 is a pin's alone */
static uint64_t want_need(uint64_t next) { return next < UINT64_MAX ? next + 1 : next; }

static void begin_read(Pool *p, Slot *s, uint8_t *dev, uint64_t need)
{
  void *dst[POOL_PARTS] = {0};
  for (int k = 0; k < s->u.n_parts; k++)
    dst[k] = dev + s->off[k];
  s->dev = dev, s->state = POOL_READING, s->fresh = true, s->stale = false, s->released = 0;
  p->reading++, p->reading_bytes += s->size; /* no place from its past */
  emit(p, POOL_EV_READ, (uint32_t)(s - p->s), s->size);
  p->fetcher.fetch((uint32_t)(s - p->s), s->read, s->u.n_parts, dst, need, p->fetcher.ctx);
}

/* a part's read: its range, or the read alignment's around it; and the memory it takes in the unit (from a POOL_ALIGN
   boundary at least) */
static PoolRange part_read(const PoolRange *r, uint64_t align, uint64_t *head, uint64_t *mem)
{
  const uint64_t a = align > POOL_ALIGN ? align : POOL_ALIGN;
  *head = align ? r->offset % align : 0;
  const uint64_t len = align ? (*head + r->bytes + align - 1) / align * align : r->bytes;
  *mem = (len + a - 1) / a * a;
  return (PoolRange){r->fd, r->offset - *head, len};
}

uint64_t pool_unit_bytes(const PoolUnit *u, uint64_t read_align)
{
  if (!u)
    return 0;
  uint64_t b = 0, head, mem;
  for (int k = 0; k < u->n_parts && k < POOL_PARTS; k++)
    part_read(&u->part[k], read_align, &head, &mem), b += mem;
  return b;
}

int pool_unit_disk_cmp(const void *a, const void *b, void *ctx)
{
  const PoolUnit *units = ctx;
  const uint32_t ua = *(const uint32_t *)a, ub = *(const uint32_t *)b;
  const PoolRange *ra = &units[ua].part[0], *rb = &units[ub].part[0];
  if (ra->fd != rb->fd)
    return (ra->fd > rb->fd) - (ra->fd < rb->fd);
  if (ra->offset != rb->offset)
    return (ra->offset > rb->offset) - (ra->offset < rb->offset);
  return (ua > ub) - (ua < ub);
}

#include "fd_size.h"

static bool check_unit(Slot *s, size_t i, uint64_t align, FdSize *cache, size_t *n_cache, size_t cap, char *err)
{
  if (s->u.n_parts < 1 || s->u.n_parts > POOL_PARTS)
  {
    osmos_fail(err, "unit %zu: %d parts (1 to %d)", i, s->u.n_parts, POOL_PARTS);
    return false;
  }
  for (int k = 0; k < s->u.n_parts; k++)
  {
    const PoolRange *r = &s->u.part[k];
    uint64_t fsz = 0;
    if (!fd_size(r->fd, cache, n_cache, cap, &fsz) || r->bytes == 0 || r->offset >= fsz || r->bytes > fsz - r->offset)
    {
      osmos_fail(err, "unit %zu part %d: 0 bytes, past its file, or a file that cannot be read", i, k);
      return false;
    }
    uint64_t head, mem;
    const uint64_t a = align > POOL_ALIGN ? align : POOL_ALIGN;
    if (align > UINT64_MAX / 4u || r->bytes > UINT64_MAX - a - 2u * align)
    {
      osmos_fail(err, "unit %zu part %d: size overflow", i, k);
      return false;
    }
    const PoolRange rd = part_read(r, align, &head, &mem);
    if (mem > UINT64_MAX - s->size)
    {
      osmos_fail(err, "unit %zu: size overflow", i);
      return false;
    }
    /* an aligned range may pass its file's end (a part that ends the file, the file not whole alignments): the part
       itself lies within it (checked above), and the readers end such a read at the end (fetchq.h) */
    s->read[k] = rd;
    s->head[k] = head;
    s->off[k] = s->size;
    s->size += mem;
  }
  return true;
}

Pool *pool_create(const PoolUnit *units, size_t n_units, uint64_t budget, Slots slots, Fetcher fetcher,
                  uint64_t read_align, pool_event_fn on_event, void *event_arg, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if ((n_units && (!units || !fetcher.fetch)) || !slots.alloc || !slots.free)
    return osmos_fail(err, "pool: missing units, allocator or fetcher"), NULL;
  if ((read_align & (read_align - 1)) || read_align > UINT64_MAX / 4u)
    return osmos_fail(err, "a read alignment of %llu: not a supported power of two", (unsigned long long)read_align),
           NULL;
  Pool *p = calloc(1, sizeof *p);
  const size_t cap = n_units ? n_units : 1;
  if (!p || !(p->s = calloc(cap, sizeof *p->s)) || !(p->pinned = malloc(cap * sizeof *p->pinned)) ||
      !(p->pin_pos = malloc(cap * sizeof *p->pin_pos)))
  {
    if (p)
      free(p->pinned), free(p->pin_pos), free(p->s), free(p);
    osmos_fail(err, "out of memory");
    return NULL;
  }
  p->budget = budget, p->slots = slots, p->fetcher = fetcher, p->on_event = on_event, p->event_arg = event_arg;
  FdSize fcache[64];
  size_t n_fcache = 0;
  for (size_t i = 0; i < n_units; i++)
  {
    Slot *s = &p->s[i];
    s->u = units[i];
    const bool fits = check_unit(s, i, read_align, fcache, &n_fcache, 64, err) && s->size <= budget;
    if (!fits && (!err || !err[0]))
      osmos_fail(err, "unit %zu: %llu bytes, more than the budget", i, (unsigned long long)s->size);
    if (!fits)
    {
      pool_destroy(p);
      return NULL;
    }
  }
  p->n = n_units;
  return p;
}

void pool_destroy(Pool *p)
{
  if (!p)
    return;
  for (size_t i = 0; i < p->n; i++)
    if (p->s[i].state != POOL_COLD)
    {
      Slot *s = &p->s[i];
      const uint64_t size = s->size;
      release_memory(p, s->state == POOL_PINNED ? unpin(p, s) : s->dev, size);
    }
  while (p->n_spare)
    drop_spare(p);
  free(p->spare);
  free(p->pinned);
  free(p->pin_pos);
  free(p->s);
  free(p);
}

static void fill(const Slot *s, const void *dev[POOL_PARTS])
{
  if (!dev)
    return;
  for (int k = 0; k < s->u.n_parts; k++)
    dev[k] = s->dev + s->off[k] + s->head[k];
}

PoolPin pool_pin(Pool *p, uint32_t unit, const void *dev[POOL_PARTS])
{
  if (!p || unit >= p->n)
    return POOL_FULL;
  Slot *s = &p->s[unit];
  if (s->state == POOL_COLD)
  {
    uint8_t *mem = room(p, s, (Reach){false, 0});
    if (!mem)
    {
      emit(p, POOL_EV_REFUSED, unit, s->size);
      return POOL_FULL;
    }
    begin_read(p, s, mem, 0);
  }
  else if (s->state == POOL_READING && p->fetcher.need)
    p->fetcher.need(unit, 0, p->fetcher.ctx);
  s->holds++;
  if (s->state != POOL_PINNED)
    return POOL_WAIT;
  fill(s, dev);
  return POOL_OK;
}

void pool_want(Pool *p, uint32_t unit, uint64_t next)
{
  if (!p || unit >= p->n || p->s[unit].holds > 0)
    return;
  Slot *s = &p->s[unit];
  if (s->state != POOL_COLD)
  {
    s->next = next, s->stale = false;
    if (s->state == POOL_READING && p->fetcher.need)
      p->fetcher.need(unit, want_need(next), p->fetcher.ctx);
    return;
  }
  uint8_t *mem = room(p, s, (Reach){true, next});
  if (mem)
    s->next = next, begin_read(p, s, mem, want_need(next));
}

PoolPin pool_place(Pool *p, uint32_t unit, const void *dev[POOL_PARTS])
{
  if (!p || unit >= p->n || p->s[unit].state != POOL_COLD || p->s[unit].holds != 0)
    return POOL_FULL;
  Slot *s = &p->s[unit];
  uint8_t *mem = room(p, s, (Reach){false, 0});
  if (!mem)
  {
    emit(p, POOL_EV_REFUSED, unit, s->size);
    return POOL_FULL;
  }
  s->dev = mem, s->state = POOL_PINNED, s->fresh = true, s->stale = false, s->released = 0, s->holds = 1;
  pin_add(p, unit);
  emit(p, POOL_EV_PIN, unit, s->size);
  fill(s, dev);
  return POOL_OK;
}

bool pool_drop(Pool *p, uint32_t unit)
{
  if (!p || unit >= p->n || p->s[unit].state != POOL_PINNED || p->s[unit].holds)
    return false;
  Slot *s = &p->s[unit];
  const uint64_t size = s->size;
  keep_spare(p, unpin(p, s), size);
  return true;
}

void pool_ready(Pool *p, uint32_t unit, bool ok)
{
  if (!p || unit >= p->n || p->s[unit].state != POOL_READING)
    return;
  Slot *s = &p->s[unit];
  p->reading--, p->reading_bytes -= s->size;
  if (ok)
  {
    s->state = POOL_PINNED;
    pin_add(p, unit);
    emit(p, POOL_EV_PIN, unit, s->size);
    return;
  }
  keep_spare(p, s->dev, s->size);
  s->dev = NULL, s->state = POOL_COLD;
  emit(p, POOL_EV_FAILED, unit, s->size);
}

bool pool_dev(const Pool *p, uint32_t unit, const void *dev[POOL_PARTS])
{
  if (!p || unit >= p->n || p->s[unit].state != POOL_PINNED)
    return false;
  fill(&p->s[unit], dev);
  return true;
}

bool pool_reading_dev(const Pool *p, uint32_t unit, const void *dev[POOL_PARTS])
{
  if (!p || unit >= p->n || p->s[unit].state == POOL_COLD || !p->s[unit].dev)
    return false;
  fill(&p->s[unit], dev);
  return true;
}

void pool_release(Pool *p, uint32_t unit, uint64_t next)
{
  if (!p || unit >= p->n || p->s[unit].holds == 0)
    return;
  Slot *s = &p->s[unit];
  if (--s->holds == 0)
    s->released = ++p->clock, s->next = next, s->fresh = false, s->stale = false;
}

void pool_now(Pool *p, uint64_t now)
{
  if (p)
    p->now = now;
}

void pool_pass(Pool *p, uint32_t unit)
{
  if (!p || unit >= p->n || p->s[unit].holds == 0)
    return;
  Slot *s = &p->s[unit];
  if (--s->holds == 0 && s->fresh) /* read for this hold: stale, the least recently released */
    s->released = 0, s->next = 0, s->fresh = false, s->stale = true;
}

PoolState pool_state(const Pool *p, uint32_t unit)
{
  return p && unit < p->n ? p->s[unit].state : POOL_COLD;
}

uint64_t pool_bytes(const Pool *p) { return p ? p->bytes : 0; }
size_t pool_reading(const Pool *p) { return p ? p->reading : 0; }
