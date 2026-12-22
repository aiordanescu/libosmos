#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/mem/arena.h"
#include "osmos/mem/pool.h"

#define KB 1024u
#define MAX_ALLOCS 4096
#define MAX_READS 4096
#define MAX_EVENTS 200000

/* the memory the binary injects is HSA's; this one is malloc's, every allocation tracked: a free names a live one */
typedef struct
{
  uint8_t *at[MAX_ALLOCS];
  uint64_t bytes[MAX_ALLOCS];
  int n, allocs, frees;
  uint64_t total;
  int refuse; /* the next allocs fail, as a driver could */
} Mem;

static void *fake_alloc(uint64_t bytes, void *ctx)
{
  Mem *m = ctx;
  if (m->refuse)
    return NULL;
  assert(m->n < MAX_ALLOCS && bytes > 0 && bytes % POOL_ALIGN == 0);
  uint8_t *p = aligned_alloc(POOL_ALIGN, bytes);
  assert(p);
  memset(p, 0xEE, bytes); /* not the file's: a unit pinned before its read would show */
  m->at[m->n] = p, m->bytes[m->n] = bytes, m->n++, m->allocs++, m->total += bytes;
  return p;
}

static void fake_free(void *dev, void *ctx)
{
  Mem *m = ctx;
  for (int i = 0; i < m->n; i++)
    if (m->at[i] == dev)
    {
      m->total -= m->bytes[i];
      free(dev);
      m->n--, m->frees++;
      m->at[i] = m->at[m->n], m->bytes[i] = m->bytes[m->n];
      return;
    }
  assert(!"a free of memory never allocated");
}

/* reads are the test's: recorded with where they go, finished by hand (the file's bytes copied in, then
   pool_ready) */
typedef struct
{
  uint32_t unit;
  PoolRange part[POOL_PARTS];
  void *dst[POOL_PARTS];
  int n;
  uint64_t need;
} Read;

typedef struct
{
  Read r[MAX_READS];
  int n;
  uint32_t moved[MAX_READS]; /* the units need was told of, in order, and their needs then */
  uint64_t moved_to[MAX_READS];
  int n_moved;
} Reads;

static void fake_fetch(uint32_t unit, const PoolRange *parts, int n, void *const dst[POOL_PARTS], uint64_t need,
                       void *ctx)
{
  Reads *rs = ctx;
  assert(rs->n < MAX_READS && n >= 1 && n <= POOL_PARTS);
  Read *r = &rs->r[rs->n++];
  r->unit = unit, r->n = n, r->need = need;
  for (int k = 0; k < n; k++)
  {
    assert(parts[k].fd >= 0 && parts[k].bytes > 0 && dst[k] && (uintptr_t)dst[k] % POOL_ALIGN == 0);
    r->part[k] = parts[k], r->dst[k] = dst[k];
  }
}

static void fake_need(uint32_t unit, uint64_t need, void *ctx)
{
  Reads *rs = ctx;
  assert(rs->n_moved < MAX_READS);
  rs->moved_to[rs->n_moved] = need;
  rs->moved[rs->n_moved++] = unit;
}

typedef struct
{
  PoolEvent ev[MAX_EVENTS];
  int n;
} Log;

static void on_event(const PoolEvent *ev, void *arg)
{
  Log *l = arg;
  assert(l->n < MAX_EVENTS);
  if (l->n)
    assert(ev->at_ns >= l->ev[l->n - 1].at_ns);
  l->ev[l->n++] = *ev;
}

static int count(const Log *l, PoolEventKind k, uint32_t unit)
{
  int c = 0;
  for (int i = 0; i < l->n; i++)
    c += l->ev[i].kind == k && l->ev[i].unit == unit;
  return c;
}

static char dir[] = "/tmp/test_pool_XXXXXX";

static uint8_t byte_at(uint64_t i) { return (uint8_t)((i * 13 + 5) & 255); }

/* a file of `bytes`, byte i = byte_at(i) */
static int file(const char *name, size_t bytes)
{
  char path[512];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f);
  for (size_t i = 0; i < bytes; i++)
    fputc(byte_at(i), f);
  fclose(f);
  const int fd = open(path, O_RDONLY);
  assert(fd >= 0);
  return fd;
}

/* the file's bytes [off, off + n) as the test file holds them (byte_at), for a caller's copy into placed memory */
static const uint8_t *file_bytes(int fd, uint64_t off, size_t n)
{
  static uint8_t buf[64 * 1024];
  assert(n <= sizeof buf);
  (void)fd;
  for (size_t i = 0; i < n; i++)
    buf[i] = byte_at(off + i);
  return buf;
}

static Mem mem;
static Reads reads;
static Log events;

static Pool *make(const PoolUnit *u, size_t n, uint64_t budget, char *err)
{
  for (int i = 0; i < mem.n; i++)
    free(mem.at[i]);
  memset(&mem, 0, sizeof mem);
  memset(&reads, 0, sizeof reads);
  memset(&events, 0, sizeof events);
  return pool_create(u, n, budget, (Slots){fake_alloc, fake_free, &mem}, (Fetcher){fake_fetch, &reads, fake_need}, 0,
                     on_event, &events, err);
}

/* the k-th read begun ends: the unit must still be reading (its memory never taken from under its read); `ok` copies
   the file's bytes in first */
static uint32_t finish(Pool *p, int k, bool ok)
{
  const Read r = reads.r[k];
  reads.r[k] = reads.r[--reads.n];
  assert(pool_state(p, r.unit) == POOL_READING);
  for (int i = 0; ok && i < r.n; i++)
    assert(pread(r.part[i].fd, r.dst[i], r.part[i].bytes, (off_t)r.part[i].offset) == (ssize_t)r.part[i].bytes);
  pool_ready(p, r.unit, ok);
  return r.unit;
}

static int find_read(uint32_t unit)
{
  for (int k = 0; k < reads.n; k++)
    if (reads.r[k].unit == unit)
      return k;
  return -1;
}

static uint64_t unit_bytes(const PoolUnit *u)
{
  uint64_t b = 0;
  for (int k = 0; k < u->n_parts; k++)
    b += (u->part[k].bytes + POOL_ALIGN - 1) / POOL_ALIGN * POOL_ALIGN;
  return b;
}

/* what must hold after every call: the pool's bytes the allocator's live ones, within the budget; every pinned unit's
   parts its file's bytes; no two units in memory (pinned or reading) overlap */
static void check(const Pool *p, const PoolUnit *u, size_t n, uint64_t budget)
{
  assert(pool_bytes(p) == mem.total && mem.total <= budget);
  uintptr_t lo[MAX_ALLOCS], hi[MAX_ALLOCS];
  int live = 0;
  size_t reading = 0;
  for (size_t i = 0; i < n; i++)
    reading += pool_state(p, (uint32_t)i) == POOL_READING;
  assert(pool_reading(p) == reading && (size_t)reads.n == reading); /* the count: the units reading, each a read */
  for (size_t i = 0; i < n; i++)
  {
    const void *dev[POOL_PARTS] = {0};
    const PoolState st = pool_state(p, (uint32_t)i);
    if (st == POOL_READING)
    {
      const int k = find_read((uint32_t)i);
      assert(k >= 0 && !pool_dev(p, (uint32_t)i, dev));
      lo[live] = (uintptr_t)reads.r[k].dst[0], hi[live++] = (uintptr_t)reads.r[k].dst[0] + unit_bytes(&u[i]);
      continue;
    }
    if (st != POOL_PINNED)
    {
      assert(!pool_dev(p, (uint32_t)i, dev) && find_read((uint32_t)i) < 0);
      continue;
    }
    assert(pool_dev(p, (uint32_t)i, dev));
    lo[live] = (uintptr_t)dev[0], hi[live++] = (uintptr_t)dev[0] + unit_bytes(&u[i]);
    for (int k = 0; k < u[i].n_parts; k++)
    {
      const uint8_t *b = dev[k];
      const uint64_t off = u[i].part[k].offset, bytes = u[i].part[k].bytes;
      assert((uintptr_t)b % POOL_ALIGN == 0);
      for (uint64_t j = 0; j < bytes; j += 1 + bytes / 7)
        assert(b[j] == byte_at(off + j));
      assert(b[bytes - 1] == byte_at(off + bytes - 1));
    }
  }
  for (int a = 0; a < live; a++)
    for (int b = a + 1; b < live; b++)
      assert(hi[a] <= lo[b] || hi[b] <= lo[a]);
}

static void test_refusals(int fd)
{
  char err[OSMOS_ERR] = "";
  const PoolUnit none = {.n_parts = 0};
  const PoolUnit four = {.n_parts = 4};
  const PoolUnit zero = {.part = {{fd, 0, 0}}, .n_parts = 1};
  const PoolUnit past = {.part = {{fd, 1 << 20, 1}}, .n_parts = 1};
  const PoolUnit closed = {.part = {{9999, 0, 1}}, .n_parts = 1};
  const PoolUnit big = {.part = {{fd, 0, 64 * KB}}, .n_parts = 1};
  const PoolUnit *bad[] = {&none, &four, &zero, &past, &closed, &big};
  for (int i = 0; i < 6; i++)
  {
    err[0] = 0;
    assert(make(bad[i], 1, 16 * KB, err) == NULL && err[0]);
    assert(make(bad[i], 1, 16 * KB, NULL) == NULL); /* NULL err allowed (osmos/err.h) */
  }
  {
    const PoolUnit ok_u = {.part = {{fd, 0, KB}}, .n_parts = 1};
    Pool *p = make(&ok_u, 1, 16 * KB, NULL);
    assert(p);
    pool_destroy(p);
  }
  pool_destroy(NULL);
  printf("  refusals: no parts, four parts, 0 bytes, past the file, a closed file, larger than the budget\n");
}

static void test_cold_to_pinned(int fd)
{
  char err[OSMOS_ERR] = "";
  const PoolUnit u[] = {{.part = {{fd, 100, 3 * KB}, {fd, 9 * KB + 7, 50}}, .n_parts = 2},
                        {.part = {{fd, 20 * KB, KB}}, .n_parts = 1}};
  Pool *p = make(u, 2, 64 * KB, err);
  assert(p && pool_state(p, 0) == POOL_COLD && pool_bytes(p) == 0);
  const void *dev[POOL_PARTS] = {0};
  assert(pool_pin(p, 0, dev) == POOL_WAIT && dev[0] == NULL);
  assert(pool_state(p, 0) == POOL_READING && reads.n == 1 && reads.r[0].unit == 0 && reads.r[0].need == 0);
  assert(reads.n_moved == 0); /* a pin: needed now */
  assert(pool_pin(p, 0, dev) == POOL_WAIT && reads.n == 1); /* a second hold, the same read */
  assert(pool_bytes(p) == 3 * KB + POOL_ALIGN); /* 3 KiB, then 50 B from the next boundary */
  check(p, u, 2, 64 * KB);
  finish(p, 0, true);
  assert(pool_state(p, 0) == POOL_PINNED && count(&events, POOL_EV_PIN, 0) == 1);
  assert(pool_dev(p, 0, dev) && (const uint8_t *)dev[1] == (const uint8_t *)dev[0] + 3 * KB);
  check(p, u, 2, 64 * KB);
  assert(pool_pin(p, 0, dev) == POOL_OK); /* pinned: at once */
  for (int i = 0; i < 4; i++)
    pool_release(p, 0, 0); /* three holds, then none left: nothing */
  assert(pool_state(p, 0) == POOL_PINNED && mem.allocs == 1);
  pool_ready(p, 0, true); /* not reading: nothing */
  pool_ready(p, 1, true);
  assert(pool_state(p, 1) == POOL_COLD);
  pool_destroy(p);
  assert(mem.n == 0 && mem.total == 0 && count(&events, POOL_EV_UNPIN, 0) == 1);
  printf("  cold to pinned: WAIT, one read for two holds, PIN, the file's bytes at aligned parts; destroy frees all\n");
}

static void test_room(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[4];
  for (int i = 0; i < 4; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 8 * KB; /* two units */
  Pool *p = make(u, 4, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  for (uint32_t i = 0; i < 2; i++)
    assert(pool_pin(p, i, dev) == POOL_WAIT), finish(p, find_read(i), true);
  pool_release(p, 1, 0); /* 1 released first, then 0: 1 is the least recently released */
  pool_release(p, 0, 0);
  assert(pool_pin(p, 2, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  assert(count(&events, POOL_EV_UNPIN, 1) == 1 && mem.allocs == 2); /* 1's memory is 2's: no allocation */
  check(p, u, 4, budget);
  /* 2 reading, 0 not held: 3 takes 0's room */
  assert(pool_pin(p, 3, dev) == POOL_WAIT && pool_state(p, 0) == POOL_COLD && mem.allocs == 2);
  check(p, u, 4, budget);
  /* both reading: 0 does not fit - no hold, nothing changed */
  assert(pool_pin(p, 0, dev) == POOL_FULL && count(&events, POOL_EV_REFUSED, 0) == 1);
  assert(pool_state(p, 2) == POOL_READING && pool_state(p, 3) == POOL_READING && reads.n == 2);
  pool_release(p, 0, 0); /* the refused pin took no hold: nothing */
  finish(p, find_read(2), true), finish(p, find_read(3), true);
  check(p, u, 4, budget);
  /* pinned and held: still no room */
  assert(pool_pin(p, 0, dev) == POOL_FULL && pool_state(p, 2) == POOL_PINNED && pool_state(p, 3) == POOL_PINNED);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  room: the least recently released goes, its memory reused; a held or reading one never; FULL changes "
         "nothing\n");
}

/* units of two sizes: memory of the wrong size is kept spare, freed when room is wanted, reused when its size is */
static void test_sizes(int fd)
{
  char err[OSMOS_ERR] = "";
  const PoolUnit u[] = {{.part = {{fd, 0, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 8 * KB, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 16 * KB, 2 * KB}}, .n_parts = 1},
                        {.part = {{fd, 32 * KB, 6 * KB}}, .n_parts = 1}};
  const uint64_t budget = 10 * KB;
  Pool *p = make(u, 4, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  for (uint32_t i = 0; i < 3; i++) /* 4 + 4 + 2: the budget's all */
    assert(pool_pin(p, i, dev) == POOL_WAIT), finish(p, find_read(i), true), pool_release(p, i, i);
  assert(mem.allocs == 3 && pool_bytes(p) == budget);
  /* 3 (6 KiB): furthest ahead first - 2 (2 KiB), then 1 (4 KiB), each freed (not its size): room for a new 6 */
  assert(pool_pin(p, 3, dev) == POOL_WAIT);
  assert(pool_state(p, 2) == POOL_COLD && pool_state(p, 1) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  assert(mem.allocs == 4 && mem.frees == 2);
  finish(p, find_read(3), true);
  check(p, u, 4, budget);
  pool_release(p, 3, 9);
  /* 2 (2 KiB) back: room from 3 (furthest), freed - its size is not 2's */
  assert(pool_pin(p, 2, dev) == POOL_WAIT && pool_state(p, 3) == POOL_COLD && mem.frees == 3);
  finish(p, find_read(2), true);
  check(p, u, 4, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  sizes: room from the furthest first whatever its size, memory of another size freed, of its size reused\n");
}

/* room from a unit of the same size first (its memory reused as it is: no hole to find - a pool of many sizes,
   evicting by the rule alone, freed 3-4 units a read before a block fit: DESIGN.md, "0.5.8"); of those the rule's
   choice; the allocator's first while the budget has room; units of another size only when none of its size can go */
static void test_same_size(int fd)
{
  char err[OSMOS_ERR] = "";
  const PoolUnit u[] = {{.part = {{fd, 0, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 8 * KB, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 16 * KB, 2 * KB}}, .n_parts = 1},
                        {.part = {{fd, 32 * KB, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 48 * KB, 4 * KB}}, .n_parts = 1}};
  const uint64_t budget = 14 * KB;
  Pool *p = make(u, 5, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  /* 0, 1 (4 KiB) and 2 (2 KiB) in: 10 of the 14 KiB. 2 wanted furthest ahead */
  assert(pool_pin(p, 0, dev) == POOL_WAIT), finish(p, find_read(0), true), pool_release(p, 0, 1);
  assert(pool_pin(p, 1, dev) == POOL_WAIT), finish(p, find_read(1), true), pool_release(p, 1, 2);
  assert(pool_pin(p, 2, dev) == POOL_WAIT), finish(p, find_read(2), true), pool_release(p, 2, 9);
  /* 3: the budget has room - the allocator's, nothing goes */
  assert(pool_pin(p, 3, dev) == POOL_WAIT && mem.allocs == 4 && count(&events, POOL_EV_UNPIN, 0) == 0);
  finish(p, find_read(3), true), pool_release(p, 3, 3);
  check(p, u, 5, budget);
  /* 4 (4 KiB), the budget full: the furthest of its size, 3 (at 3), its memory reused - not 2 (the furthest of all,
     2 KiB: its memory no use) */
  assert(pool_pin(p, 4, dev) == POOL_WAIT && pool_state(p, 3) == POOL_COLD && pool_state(p, 2) == POOL_PINNED);
  assert(mem.allocs == 4 && mem.frees == 0);
  finish(p, find_read(4), true), pool_release(p, 4, 4);
  check(p, u, 5, budget);
  /* of its size the stale first: now 3 - 0 (at 1) and 1 (at 2) stale, 4 (at 4) not: 3 back takes 0's (the least
     recent stale), though 4 is the furthest ahead */
  pool_now(p, 3);
  assert(pool_pin(p, 3, dev) == POOL_WAIT && pool_state(p, 0) == POOL_COLD && pool_state(p, 4) == POOL_PINNED);
  assert(pool_state(p, 1) == POOL_PINNED && mem.allocs == 4 && mem.frees == 0);
  finish(p, find_read(3), true), pool_release(p, 3, 5);
  check(p, u, 5, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  same size: room from a unit of its size first (the rule's of them), the allocator's while the budget has "
         "room\n");
}

/* a failed read: cold again, its memory spare, its holds kept; a pin reads it again, into that memory */
static void test_failed(int fd)
{
  char err[OSMOS_ERR] = "";
  const PoolUnit u[] = {{.part = {{fd, 0, 4 * KB}}, .n_parts = 1}, {.part = {{fd, 4 * KB, 4 * KB}}, .n_parts = 1}};
  Pool *p = make(u, 2, 8 * KB, err);
  assert(p);
  const void *dev[POOL_PARTS];
  assert(pool_pin(p, 0, dev) == POOL_WAIT);
  finish(p, 0, false);
  assert(pool_state(p, 0) == POOL_COLD && count(&events, POOL_EV_FAILED, 0) == 1 && !pool_dev(p, 0, dev));
  assert(pool_place(p, 0, dev) == POOL_FULL); /* still held from failed pin: pool_place must not overwrite holds */
  assert(pool_bytes(p) == 4 * KB && mem.n == 1); /* spare */
  assert(pool_pin(p, 0, dev) == POOL_WAIT && mem.allocs == 1); /* read again, into the spare */
  finish(p, 0, true);
  check(p, u, 2, 8 * KB);
  pool_release(p, 0, 0), pool_release(p, 0, 0), pool_release(p, 0, 0); /* two holds, one of them the failed read's */
  /* the allocator refuses, 0 held (no unit of its size to take room from): FULL, REFUSED */
  assert(pool_pin(p, 0, dev) == POOL_OK);
  mem.refuse = 1;
  assert(pool_pin(p, 1, dev) == POOL_FULL && count(&events, POOL_EV_REFUSED, 1) == 1 && pool_state(p, 1) == 0);
  mem.refuse = 0;
  pool_release(p, 0, 0);
  assert(pool_pin(p, 1, dev) == POOL_WAIT);
  finish(p, 0, true);
  check(p, u, 2, 8 * KB);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  failed: a failed read cold again, its memory spare, read again into it; the allocator's refusal FULL\n");
}

/* the prefetch: a want reads a cold unit without a hold, taking room only from units wanted later than it */
static void test_want(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[4];
  for (int i = 0; i < 4; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 8 * KB; /* two units */
  Pool *p = make(u, 4, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  assert(pool_reading(p) == 0 && pool_reading(NULL) == 0);
  pool_want(p, 0, 5); /* room free: read, no hold - needed at 5 */
  assert(pool_state(p, 0) == POOL_READING && reads.n == 1 && reads.r[0].need == 6 && pool_reading(p) == 1); /* next + 1 */
  pool_want(p, 0, 3); /* reading: no second read - the need corrected */
  assert(reads.n == 1 && reads.n_moved == 1 && reads.moved[0] == 0 && reads.moved_to[0] == 4);
  assert(pool_pin(p, 0, dev) == POOL_WAIT); /* waited on while read ahead: needed now */
  assert(reads.n == 1 && reads.n_moved == 2 && reads.moved[1] == 0 && reads.moved_to[1] == 0);
  pool_want(p, 0, 9); /* held: its release says when - not moved */
  assert(reads.n_moved == 2);
  finish(p, 0, true);
  pool_release(p, 0, 5);
  assert(pool_pin(p, 0, dev) == POOL_OK && reads.n_moved == 2); /* the prefetched unit a hit: nothing moved */
  pool_release(p, 0, 5);
  assert(pool_pin(p, 1, dev) == POOL_WAIT);
  finish(p, 0, true);
  pool_release(p, 1, 10);
  check(p, u, 4, budget);
  /* full: 0 wanted at 5, 1 at 10. a want at 12 takes no room (both wanted sooner); at 7 it takes 1's */
  pool_want(p, 2, 12);
  assert(pool_state(p, 2) == POOL_COLD && reads.n == 0 && pool_state(p, 1) == POOL_PINNED);
  pool_want(p, 2, 7);
  assert(pool_state(p, 2) == POOL_READING && pool_state(p, 1) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  finish(p, 0, true);
  check(p, u, 4, budget);
  /* a want on a pinned unit corrects its time: 0 now wanted at 20, so a want at 9 takes 0's room, not 2's (at 7) */
  pool_want(p, 0, 20);
  pool_want(p, 3, 9);
  assert(pool_state(p, 3) == POOL_READING && pool_state(p, 0) == POOL_COLD && pool_state(p, 2) == POOL_PINNED);
  finish(p, 0, true);
  /* a held unit: nothing - its release says when */
  assert(pool_pin(p, 2, dev) == POOL_OK);
  pool_want(p, 2, 99);
  pool_want(p, 1, 10); /* no room: 2 held, 3 wanted at 9, sooner than 10 */
  assert(pool_state(p, 1) == POOL_COLD);
  check(p, u, 4, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  want: a prefetch reads without a hold, takes room only from units wanted later, corrects a pinned one's "
         "time\n");
}

/* a unit not wanted when its release said (a decode's expert not picked again on the next token) is stale: it goes
   before any unit wanted from now on, the least recently released of the stale first, and a want may take its room */
static void test_stale(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[5];
  for (int i = 0; i < 5; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 8 * KB; /* two units */
  Pool *p = make(u, 5, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  for (uint32_t i = 0; i < 2; i++)
    assert(pool_pin(p, i, dev) == POOL_WAIT), finish(p, find_read(i), true);
  pool_release(p, 0, 5), pool_release(p, 1, 20);
  pool_now(p, 10); /* 0's time (5) passed unwanted: stale. 1 wanted at 20 */
  /* a want at 12: today's rule keeps 0 (wanted "at 5", sooner) and takes 1 (at 20); 0 is stale - its room goes */
  pool_want(p, 2, 12);
  assert(pool_state(p, 2) == POOL_READING && pool_state(p, 0) == POOL_COLD && pool_state(p, 1) == POOL_PINNED);
  finish(p, find_read(2), true);
  check(p, u, 5, budget);
  pool_now(p, 13); /* 2's time (12) passed, never pinned: stale; 1 still wanted at 20 */
  assert(pool_pin(p, 3, dev) == POOL_WAIT && pool_state(p, 2) == POOL_COLD && pool_state(p, 1) == POOL_PINNED);
  finish(p, find_read(3), true);
  pool_release(p, 3, 30);
  check(p, u, 5, budget);
  /* both stale (1 at 20, 3 at 30, now 40): the least recently released first - 1 - not the furthest ahead */
  pool_now(p, 40);
  assert(pool_pin(p, 4, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD && pool_state(p, 3) == POOL_PINNED);
  finish(p, find_read(4), true);
  check(p, u, 5, budget);
  pool_release(p, 4, 50);
  /* at its time a unit is wanted, not stale: now 50, 3 stale (30), 4 wanted now (50). a want at 52 takes 3; one at
     55 then finds 0 (52) and 4 (50), both wanted sooner than it - no room */
  pool_now(p, 50);
  pool_want(p, 0, 52);
  assert(pool_state(p, 0) == POOL_READING && pool_state(p, 3) == POOL_COLD && pool_state(p, 4) == POOL_PINNED);
  finish(p, find_read(0), true);
  pool_want(p, 1, 55);
  assert(pool_state(p, 1) == POOL_COLD && pool_state(p, 4) == POOL_PINNED && reads.n == 0);
  check(p, u, 5, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  stale: a unit past its time unwanted goes first (the least recently released of them), a want may take "
         "its room\n");
}

/* a pass (a prompt's step) keeps a unit's place: a unit pinned before it neither made recent nor its time moved; a
   unit read for it the first to go after - the decode's units kept over the prompt's */
static void test_pass(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[5];
  for (int i = 0; i < 5; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 12 * KB; /* three units */
  Pool *p = make(u, 5, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  /* the decode's: 0 wanted at 5, 1 at 10 */
  assert(pool_pin(p, 0, dev) == POOL_WAIT), finish(p, find_read(0), true), pool_release(p, 0, 5);
  assert(pool_pin(p, 1, dev) == POOL_WAIT), finish(p, find_read(1), true), pool_release(p, 1, 10);
  pool_now(p, 1);
  /* a prompt's step: 2 read for it, 0 a hit - both passed */
  assert(pool_pin(p, 2, dev) == POOL_WAIT);
  finish(p, find_read(2), true);
  assert(pool_pin(p, 0, dev) == POOL_OK);
  pool_pass(p, 2), pool_pass(p, 0);
  pool_pass(p, 0); /* no hold left: nothing */
  check(p, u, 5, budget);
  /* room for 3: the unit read for the prompt goes, not the decode's */
  assert(pool_pin(p, 3, dev) == POOL_WAIT && pool_state(p, 2) == POOL_COLD);
  assert(pool_state(p, 0) == POOL_PINNED && pool_state(p, 1) == POOL_PINNED);
  finish(p, find_read(3), true);
  pool_release(p, 3, 10);
  /* room for 4: 0 still wanted at 5, the soonest - kept (a pass that moved its time would make it stale: first out);
     of 1 and 3 (both at 10) the less recent, 1, goes */
  assert(pool_pin(p, 4, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD);
  assert(pool_state(p, 0) == POOL_PINNED && pool_state(p, 3) == POOL_PINNED);
  finish(p, find_read(4), true);
  pool_release(p, 4, 10);
  /* recency: 3, 4, then 0 released at 10, in that order; 3 passed by a prompt (held twice: two sub-batches) - still
     the least recent of the three, so the room for 1 is 3's (a pass that made it recent would free 4's) */
  assert(pool_pin(p, 0, dev) == POOL_OK), pool_release(p, 0, 10);
  assert(pool_pin(p, 3, dev) == POOL_OK && pool_pin(p, 3, dev) == POOL_OK);
  pool_pass(p, 3), pool_pass(p, 3);
  assert(pool_pin(p, 1, dev) == POOL_WAIT && pool_state(p, 3) == POOL_COLD);
  assert(pool_state(p, 4) == POOL_PINNED && pool_state(p, 0) == POOL_PINNED);
  finish(p, find_read(1), true);
  pool_release(p, 1, 10);
  check(p, u, 5, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  pass: a prompt's hit keeps its place and its time, a unit read for it goes first\n");
}

/* a unit read for a pass with a past of its own (pinned, released recently and wanted far ahead, then made room of):
   its old place is not its place - it goes first */
static void test_pass_fresh(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[3];
  for (int i = 0; i < 3; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 8 * KB; /* two units */
  Pool *p = make(u, 3, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  assert(pool_pin(p, 2, dev) == POOL_WAIT), finish(p, find_read(2), true), pool_release(p, 2, 100);
  assert(pool_pin(p, 1, dev) == POOL_WAIT), finish(p, find_read(1), true), pool_release(p, 1, 300);
  pool_now(p, 1);
  assert(pool_pin(p, 0, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD); /* 1 the furthest ahead */
  finish(p, find_read(0), true), pool_release(p, 0, 100);
  pool_now(p, 200); /* 2 and 0 stale; 1's old time (300) still ahead */
  assert(pool_pin(p, 1, dev) == POOL_WAIT && pool_state(p, 2) == POOL_COLD); /* 2 the least recent stale */
  finish(p, find_read(1), true);
  pool_pass(p, 1);
  /* room for 2: 1 (read for the pass) goes, not 0 - though 0 is stale and 1's old time is ahead */
  assert(pool_pin(p, 2, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  finish(p, find_read(2), true), pool_release(p, 2, 300);
  check(p, u, 3, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  pass: a unit read for it has no place from its past\n");
}

/* pool_pass when p->now == 0 still marks a fresh unit stale so it goes before a unit released at time 0;
   and a dead spare of another size is freed before evicting a live same-size unit when spares cover budget */
static void test_pass_zero_and_spares(int fd)
{
  char err[OSMOS_ERR] = "";
  const PoolUnit u[] = {{.part = {{fd, 0, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 8 * KB, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 16 * KB, 4 * KB}}, .n_parts = 1}};
  Pool *p = make(u, 3, 8 * KB, err);
  assert(p);
  const void *dev[POOL_PARTS];
  assert(pool_pin(p, 0, dev) == POOL_WAIT), finish(p, find_read(0), true), pool_release(p, 0, 0);
  assert(pool_pin(p, 1, dev) == POOL_WAIT), finish(p, find_read(1), true), pool_pass(p, 1); /* p->now is still 0 */
  /* 1 was passed (stale), 0 was released at 0 (not stale): 2 takes 1's room, keeping 0 */
  assert(pool_pin(p, 2, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  finish(p, find_read(2), true), pool_release(p, 2, 0);
  check(p, u, 3, 8 * KB);
  pool_destroy(p);
  assert(mem.n == 0);

  /* dead spare of another size freed before evicting a live same-size unit */
  const PoolUnit s[] = {{.part = {{fd, 0, 4 * KB}}, .n_parts = 1},
                        {.part = {{fd, 8 * KB, 2 * KB}}, .n_parts = 1},
                        {.part = {{fd, 16 * KB, 4 * KB}}, .n_parts = 1}};
  p = make(s, 3, 8 * KB, err);
  assert(p);
  assert(pool_pin(p, 0, dev) == POOL_WAIT), finish(p, find_read(0), true), pool_release(p, 0, 10);
  assert(pool_pin(p, 1, dev) == POOL_WAIT), finish(p, find_read(1), false); /* 2 KiB dead spare; 6 KiB of 8 KiB used */
  /* 2 (4 KiB) needs 4 KiB; 2 KiB free + 2 KiB dead spare == 4 KiB -> frees spare, keeps live unit 0 */
  assert(pool_pin(p, 2, dev) == POOL_WAIT && pool_state(p, 0) == POOL_PINNED);
  finish(p, find_read(2), true), pool_release(p, 2, 20);
  check(p, s, 3, 8 * KB);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  pass at now=0 and dead spare before evict: verified\n");
}

/* a read ahead never held (a prompt's prefetch of an expert not picked) has no place from its past either: once its
   time passes it is the first stale to go */
static void test_want_fresh(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[3];
  for (int i = 0; i < 3; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 8 * KB; /* two units */
  Pool *p = make(u, 3, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  /* 0 released at 10, then 1 (the more recent) at 20; 1 made room of by 2 (the furthest ahead) */
  assert(pool_pin(p, 0, dev) == POOL_WAIT), finish(p, find_read(0), true), pool_release(p, 0, 10);
  assert(pool_pin(p, 1, dev) == POOL_WAIT), finish(p, find_read(1), true), pool_release(p, 1, 20);
  assert(pool_pin(p, 2, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD);
  finish(p, find_read(2), true), pool_release(p, 2, 5);
  /* 1 read ahead, wanted at 30: its room only from units wanted after 30 or stale */
  pool_now(p, 6); /* 2 (at 5) stale: the want's room */
  pool_want(p, 1, 30);
  assert(pool_state(p, 1) == POOL_READING && pool_state(p, 2) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  finish(p, find_read(1), true);
  /* both past their time at 40: 0 last released at 10 (clock 1), 1 read ahead, never held - its past release (clock
     2) not its place: 1 goes first */
  pool_now(p, 40);
  assert(pool_pin(p, 2, dev) == POOL_WAIT && pool_state(p, 1) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  finish(p, find_read(2), true), pool_release(p, 2, 50);
  check(p, u, 3, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  want: a read ahead never held has no place from its past\n");
}

/* pool_unit_bytes is what a pin takes: units of unaligned ranges, one to three parts, at a read alignment and none */
static void test_unit_bytes(int fd)
{
  char err[OSMOS_ERR] = "";
  const PoolUnit u[3] = {{.part = {{fd, 7, 5000}}, .n_parts = 1},
                         {.part = {{fd, 4095, 2}, {fd, 9000, 8192}}, .n_parts = 2},
                         {.part = {{fd, 1, 1}, {fd, 4096, 4096}, {fd, 12345, 3000}}, .n_parts = 3}};
  for (int a = 0; a < 2; a++)
  {
    const uint64_t align = a ? 4096 : 0;
    for (int k = 0; k < mem.n; k++)
      free(mem.at[k]);
    memset(&mem, 0, sizeof mem), memset(&reads, 0, sizeof reads), memset(&events, 0, sizeof events);
    Pool *p = pool_create(u, 3, 1 << 20, (Slots){fake_alloc, fake_free, &mem}, (Fetcher){fake_fetch, &reads, fake_need},
                          align, on_event, &events, err);
    assert(p);
    const void *dev[POOL_PARTS];
    for (uint32_t i = 0; i < 3; i++)
    {
      const uint64_t before = pool_bytes(p);
      assert(pool_pin(p, i, dev) == POOL_WAIT);
      assert(pool_bytes(p) - before == pool_unit_bytes(&u[i], align));
    }
    while (reads.n)
      finish(p, 0, true);
    for (uint32_t i = 0; i < 3; i++)
      pool_release(p, i, 0);
    pool_destroy(p);
  }
  printf("  unit bytes: what a pin takes, aligned or not\n");
}

/* place: a cold unit pinned and held with no read, its memory the caller's to fill; room as a pin's (here from the
   furthest of its size); a unit not cold, or no room, FULL with nothing changed */
static void test_place(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[3];
  for (int i = 0; i < 3; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 8 * KB; /* two units */
  Pool *p = make(u, 3, budget, err);
  assert(p);
  const void *dev[POOL_PARTS] = {0}, *again[POOL_PARTS];
  assert(pool_place(p, 0, dev) == POOL_OK && pool_state(p, 0) == POOL_PINNED && reads.n == 0 && dev[0]);
  assert(count(&events, POOL_EV_PIN, 0) == 1 && count(&events, POOL_EV_READ, 0) == 0);
  memcpy((void *)dev[0], (const uint8_t *)file_bytes(fd, 0, 4 * KB), 4 * KB); /* the caller's copy */
  assert(pool_dev(p, 0, again) && again[0] == dev[0]);
  check(p, u, 3, budget);
  assert(pool_place(p, 0, dev) == POOL_FULL); /* not cold */
  assert(pool_pin(p, 1, dev) == POOL_WAIT), finish(p, find_read(1), true);
  assert(pool_place(p, 2, dev) == POOL_FULL && pool_state(p, 2) == POOL_COLD); /* both held: no room */
  pool_release(p, 0, 5), pool_release(p, 1, 9); /* 0's hold the place's */
  assert(pool_place(p, 2, dev) == POOL_OK && pool_state(p, 1) == POOL_COLD && pool_state(p, 0) == POOL_PINNED);
  memcpy((void *)dev[0], (const uint8_t *)file_bytes(fd, 20 * KB, 4 * KB), 4 * KB);
  pool_release(p, 2, 3);
  check(p, u, 3, budget);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  place: a cold unit pinned with no read, its memory the caller's; not cold or no room FULL\n");
}

/* a placed unit whose bytes were never written (the caller's copy failed) taken back: cold, its memory spare for the
   next unit of its size; a held, reading or cold one is not dropped */
static void test_drop(int fd)
{
  char err[OSMOS_ERR] = "";
  PoolUnit u[3];
  for (int i = 0; i < 3; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 8 * KB; /* two units */
  Pool *p = make(u, 3, budget, err);
  assert(p);
  const void *dev[POOL_PARTS] = {0};
  assert(!pool_drop(NULL, 0) && !pool_drop(p, 3) && !pool_drop(p, 0)); /* no pool, no such unit, cold */
  assert(pool_place(p, 0, dev) == POOL_OK);
  const void *placed = dev[0];
  assert(!pool_drop(p, 0) && pool_state(p, 0) == POOL_PINNED); /* held: the caller's hold first */
  pool_release(p, 0, 5);
  assert(pool_drop(p, 0) && pool_state(p, 0) == POOL_COLD && !pool_dev(p, 0, dev));
  assert(count(&events, POOL_EV_UNPIN, 0) == 1 && !pool_drop(p, 0));
  assert(pool_pin(p, 1, dev) == POOL_WAIT);
  assert(reads.r[find_read(1)].dst[0] == placed); /* the memory it left: the next unit of its size's */
  assert(!pool_drop(p, 1)); /* reading */
  finish(p, find_read(1), true);
  assert(pool_pin(p, 0, dev) == POOL_WAIT); /* read again from its file */
  finish(p, find_read(0), true);
  check(p, u, 3, budget);
  pool_release(p, 0, 1), pool_release(p, 1, 2);
  pool_destroy(p);
  assert(mem.n == 0);
  printf("  drop: an unheld pinned unit back to cold, its memory reused; held, reading or cold refused\n");
}

/* units held in turn, a round after round (the forward's layers), each released as the next is held, wanted again a
   round on: the one released longest ago is the one wanted soonest */
static int cycle(int fd, bool ahead)
{
  enum { N = 6, ROUNDS = 4 };
  char err[OSMOS_ERR] = "";
  PoolUnit u[N];
  for (int i = 0; i < N; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(10 * i) * KB, 4 * KB}}, .n_parts = 1};
  const uint64_t budget = 4 * 4 * KB; /* four of the six */
  Pool *p = make(u, N, budget, err);
  assert(p);
  const void *dev[POOL_PARTS];
  int hits = 0;
  for (uint64_t visit = 0; visit < (uint64_t)N * ROUNDS; visit++)
  {
    const uint32_t i = (uint32_t)(visit % N);
    hits += visit >= N && pool_state(p, i) == POOL_PINNED;
    if (pool_pin(p, i, dev) == POOL_WAIT)
      finish(p, find_read(i), true);
    check(p, u, N, budget);
    if (visit) /* the one before: wanted again a round after its visit (or, not ahead, all alike: the oldest goes) */
      pool_release(p, (i + N - 1) % N, ahead ? visit - 1 + N : 0);
  }
  assert(mem.allocs == 4); /* every unit the same size: room is always memory reused */
  pool_destroy(p);
  assert(mem.n == 0);
  return hits;
}

static void test_cycle(int fd)
{
  const int lru = cycle(fd, false), ahead = cycle(fd, true);
  /* least recently released: each unit is gone by its turn, every round. furthest ahead: a round keeps all but the
     two the budget cannot - the held one's room and the one taken for it */
  assert(lru == 0);
  assert(ahead >= 3 * (4 - 2));
  printf("  a cycle of 6 units, room for 4, 3 rounds after the first: %d hits least recently released, %d furthest "
         "ahead\n", lru, ahead);
}

/* property: random calls on units of random unaligned ranges in two files, reads ending in any order, some failing,
   the allocator refusing now and then; the invariants after every one */
static void test_random(int fd_a, int fd_b)
{
  enum { N = 50, STEPS = 20000 };
  PoolUnit u[N];
  uint64_t s = 0x2545f4914f6cdd1dull;
#define RND() (s ^= s << 13, s ^= s >> 7, s ^= s << 17, s)
  for (int i = 0; i < N; i++)
  {
    u[i].n_parts = 1 + (int)(RND() % 3);
    for (int k = 0; k < u[i].n_parts; k++)
    {
      const int fd = RND() % 2 ? fd_a : fd_b;
      const uint64_t bytes = 1 + RND() % (6 * KB);
      u[i].part[k] = (PoolRange){fd, RND() % ((1 << 20) - bytes), bytes};
    }
  }
  char err[OSMOS_ERR] = "";
  const uint64_t budget = 120 * KB;
  Pool *p = make(u, N, budget, err);
  if (!p)
    fprintf(stderr, "  pool_create: %s\n", err);
  assert(p);
  int holds[N] = {0};
  int ok = 0, wait = 0, full = 0, failed = 0;
  for (int step = 0; step < STEPS; step++)
  {
    const uint32_t i = (uint32_t)(RND() % N);
    const void *dev[POOL_PARTS];
    mem.refuse = RND() % 50 == 0;
    switch (RND() % 8) /* pins, releases (or passes) and reads' ends alike, a want and the clock now and then */
    {
    case 7:
      pool_now(p, RND() % 5); /* the times below it stale: any of them, ties and not */
      break;
    case 6:
      pool_want(p, i, RND() % 4);
      break;
    case 0:
    case 1:
    {
      const PoolPin r = pool_pin(p, i, dev);
      ok += r == POOL_OK, wait += r == POOL_WAIT, full += r == POOL_FULL;
      if (r != POOL_FULL)
        holds[i]++;
      break;
    }
    case 2:
    case 3:
      if (holds[i])
      {
        if (RND() % 3) /* wanted again at any of a few times: ties and not; or a prompt's pass */
          pool_release(p, i, RND() % 4);
        else
          pool_pass(p, i);
        holds[i]--;
      }
      break;
    default:
      if (reads.n) /* a read ends, any of those begun; one in ten fails */
      {
        const bool good = RND() % 10 != 0;
        failed += !good;
        finish(p, (int)(RND() % (uint64_t)reads.n), good);
      }
    }
    mem.refuse = 0;
    check(p, u, N, budget);
  }
  pool_destroy(p);
  assert(mem.n == 0 && mem.total == 0);
  printf("  random: %d calls (%d OK, %d WAIT, %d FULL, %d reads failed), every invariant after each; all freed\n", STEPS,
         ok, wait, full, failed);
}

/* a read alignment (a direct read's: 4 KiB): every read the aligned range around its part, into memory at that
   alignment; the part's pointer the slice inside it (its offset's remainder in); the slack under two alignments a part;
   a part at its file's end keeps its aligned range (read to the end: fetchq.h); an alignment not a power of two
   refused */
#define AL 4096u
static void *al_alloc(uint64_t bytes, void *ctx)
{
  (void)ctx;
  void *m = aligned_alloc(AL, (bytes + AL - 1) / AL * AL);
  assert(m);
  return m;
}
static void al_free(void *dev, void *ctx) { (void)ctx, free(dev); }

static void test_read_align(int fd)
{
  char err[OSMOS_ERR] = "";
  const int odd = file("odd.bin", (1 << 20) + 100); /* a size not a multiple of the alignment */
  const PoolUnit u[2] = {{.part = {{fd, 4096 * 3 + 2048, 10000}, {fd, 7, 4096}, {fd, 8192, 4096}}, .n_parts = 3},
                         {.part = {{odd, (1 << 20) + 50, 40}}, .n_parts = 1}}; /* 1: its aligned range past the end */
  memset(&reads, 0, sizeof reads);
  { /* a part whose aligned range passes its file's end: taken, its read the aligned range (the readers end at the end) */
    Pool *q = pool_create(u, 2, 1 << 20, (Slots){al_alloc, al_free, NULL}, (Fetcher){fake_fetch, &reads, fake_need},
                          AL, NULL, NULL, err);
    assert(q);
    const void *d[POOL_PARTS];
    assert(pool_pin(q, 1, d) == POOL_WAIT && reads.n == 1);
    const PoolRange want = u[1].part[0], got = reads.r[0].part[0];
    assert(got.offset % AL == 0 && got.bytes % AL == 0 && got.offset <= want.offset &&
           got.offset + got.bytes >= want.offset + want.bytes && got.offset + got.bytes > (1 << 20) + 100);
    pool_destroy(q);
    memset(&reads, 0, sizeof reads);
  }
  assert(!pool_create(u, 1, 1 << 20, (Slots){al_alloc, al_free, NULL}, (Fetcher){fake_fetch, &reads, fake_need}, 3000,
                      NULL, NULL, err) && err[0]);
  /* read_align = 2^63 must not underflow UINT64_MAX - a - align */
  assert(!pool_create(u + 1, 1, UINT64_MAX, (Slots){al_alloc, al_free, NULL}, (Fetcher){fake_fetch, &reads, fake_need},
                      1ull << 63, NULL, NULL, err) && err[0]);
  Pool *p = pool_create(u, 1, 1 << 20, (Slots){al_alloc, al_free, NULL}, (Fetcher){fake_fetch, &reads, fake_need}, AL,
                        NULL, NULL, err);
  assert(p);
  const void *dev[POOL_PARTS];
  assert(pool_pin(p, 0, dev) == POOL_WAIT && reads.n == 1);
  const Read r = reads.r[0];
  uint64_t slack = 0;
  for (int k = 0; k < r.n; k++)
  {
    const PoolRange want = u[0].part[k], got = r.part[k];
    assert(got.offset % AL == 0 && got.bytes % AL == 0 && (uintptr_t)r.dst[k] % AL == 0);
    assert(got.offset <= want.offset && got.offset + got.bytes >= want.offset + want.bytes);
    assert(got.offset + AL > want.offset && got.offset + got.bytes < want.offset + want.bytes + AL);
    slack += got.bytes - want.bytes;
  }
  assert(slack < 2 * AL * (uint64_t)r.n);
  finish(p, 0, true);
  assert(pool_dev(p, 0, dev));
  for (int k = 0; k < u[0].n_parts; k++)
  {
    const PoolRange want = u[0].part[k];
    assert((const uint8_t *)dev[k] == (const uint8_t *)r.dst[k] + want.offset % AL);
    for (uint64_t i = 0; i < want.bytes; i++)
      assert(((const uint8_t *)dev[k])[i] == byte_at(want.offset + i)); /* the slice's bytes at the part's pointer */
  }
  pool_release(p, 0, 0);
  pool_destroy(p);
  close(odd);
  printf("  read alignment: aligned ranges into aligned memory, the slice at the part's pointer, %llu bytes of slack for "
         "3 parts; a part at its file's end taken, not a power of two refused\n", (unsigned long long)slack);
}

/* the pool over an arena (host_slots' allocator): memory in pieces, a unit's alloc refused though the budget has room -
   the pool makes more room (spares, then the units wanted furthest) until it fits or nothing can go. random pins,
   wants, ends and releases of three sizes of unit: whenever a pin is refused FULL, either what cannot go (reading,
   held) leaves the budget too small or nothing in memory could go - never refused with room it could have made; the
   bytes the pool counts the arena's */
static void *ar_alloc(uint64_t bytes, void *ctx) { return arena_alloc(ctx, bytes); }
static void ar_free(void *dev, void *ctx) { assert(arena_free(ctx, dev)); }

static void test_arena_room(int fd)
{
  enum { U = 60, STEPS = 20000 };
  const uint64_t sizes[3] = {5 * 4096 + 100, 9 * 4096, 13 * 4096 + 7}, budget = 160 * 4096;
  PoolUnit u[U];
  for (int i = 0; i < U; i++)
    u[i] = (PoolUnit){.part = {{fd, (uint64_t)(i % 7) * 8192, sizes[i % 3]}}, .n_parts = 1};
  const uint64_t bytes = budget + 2 * 16 * 4096; /* the forward's: the budget and two of the largest unit */
  uint8_t *m = aligned_alloc(ARENA_GRAIN, bytes);
  Arena *ar = arena_create(m, bytes);
  assert(m && ar);
  char err[OSMOS_ERR] = "";
  memset(&reads, 0, sizeof reads);
  Pool *p = pool_create(u, U, budget, (Slots){ar_alloc, ar_free, ar}, (Fetcher){fake_fetch, &reads, fake_need},
                        ARENA_GRAIN, NULL, NULL, err);
  assert(p);
  int holds[U] = {0}, full = 0, pins = 0;
  srand(5);
  for (int step = 0; step < STEPS; step++)
  {
    const int i = rand() % U, op = rand() % 4;
    const void *dev[POOL_PARTS];
    if (op == 0 && holds[i] < 2)
    {
      const PoolPin r = pool_pin(p, (uint32_t)i, dev);
      if (r == POOL_FULL) /* the budget left by what cannot go too small, or nothing in memory could go */
      {
        full++;
        uint64_t stuck = 0;
        bool could_go = false;
        for (int j = 0; j < U; j++)
        {
          const PoolState st = pool_state(p, (uint32_t)j);
          const uint64_t size = (sizes[j % 3] + 4095) / 4096 * 4096; /* its read aligned: offsets on 8 KiB */
          stuck += st == POOL_READING || (st == POOL_PINNED && holds[j] > 0) ? size : 0;
          could_go |= st == POOL_PINNED && holds[j] == 0;
        }
        assert(budget - stuck < (sizes[i % 3] + 4095) / 4096 * 4096 || !could_go);
      }
      else
        holds[i]++, pins++;
    }
    else if (op == 1)
      pool_want(p, (uint32_t)i, (uint64_t)(rand() % 50));
    else if (op == 2 && reads.n)
      finish(p, rand() % reads.n, true);
    else if (op == 3 && holds[i] && pool_state(p, (uint32_t)i) == POOL_PINNED)
      pool_release(p, (uint32_t)i, (uint64_t)(rand() % 50)), holds[i]--;
    assert(arena_used(ar) == pool_bytes(p));
  }
  while (reads.n)
    finish(p, 0, true);
  for (int i = 0; i < U; i++)
    while (holds[i]--)
      pool_release(p, (uint32_t)i, 0);
  pool_destroy(p);
  assert(arena_used(ar) == 0);
  arena_destroy(ar);
  free(m);
  printf("  over an arena: %d steps, %d pins, %d refused FULL - each with no room it could have made\n", STEPS,
         pins, full);
}

int main(void)
{
  printf("[test_pool] start\n");
  assert(mkdtemp(dir));
  const int a = file("a.bin", 1 << 20), b = file("b.bin", 1 << 20);
  test_refusals(a);
  test_cold_to_pinned(a);
  test_room(a);
  test_sizes(a);
  test_same_size(a);
  test_failed(a);
  test_want(a);
  test_stale(a);
  test_pass(a);
  test_pass_fresh(a);
  test_pass_zero_and_spares(a);
  test_want_fresh(a);
  test_unit_bytes(a);
  test_place(a);
  test_drop(a);
  test_cycle(a);
  test_random(a, b);
  test_read_align(a);
  test_arena_room(a);
  close(a);
  close(b);
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
  assert(system(cmd) == 0);
  printf("[test_pool] ok\n");
  return 0;
}
