/* the ledger (osmos/mem/ledger.h) */
#include "osmos/mem/ledger_hip.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "osmos/err_hip.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

/* the room's reading (DESIGN.md, "the build ledger"): memory taken is counted at once - HIP's,
   pinned, mapped slots alike - so a reading never overstates the room; memory freed from mapped slots is counted back
   over ~1.25 ms a GiB (32 GiB: 40 ms, in steps of 1.9-6.7 GiB a 10 ms), so a reading just after a free is short. a
   refusal is final only after the room is read again once it stands still */
#define LEDGER_NAP_MS 10           /* a reading's interval: the count-back's steps seen at it */
#define LEDGER_STILL (64ull << 20) /* between the idle reading's steps (7 MiB at most) and the count-back's (1.9 GiB) */
#define LEDGER_WAIT_NAPS 45        /* 3x the longest count-back: the GPU's whole 115 GiB at 1.25 ms a GiB */

typedef struct
{
  void *p;
  uint64_t bytes;
  bool host; /* true: host RAM pool on discrete GPU; false: VRAM pool (unified ignores) */
} Entry;

struct OsmosLedger
{
  uint64_t room, taken, kept;   /* VRAM room/taken on discrete; shared room/taken on unified */
  uint64_t ram_room, ram_taken; /* discrete host RAM pool room/taken (0 on unified) */
  OsmosLedger *ram_of;          /* a stage's: the primary whose host RAM pool it shares (NULL: its own) */
  uint64_t ram_others;          /* a primary's: host RAM its sharing stages hold (in its room, not its taken) */
  int dev;                      /* discrete ledger's GPU id (-1: unified or synthetic test ledger) */
  bool read;                    /* its room this machine's (false: a test's, never read) */
  bool discrete;                /* true: VRAM and host RAM tracked independently */
  uint32_t n, cap;              /* the table's entries and slots (a power of 2, grown at half full) */
  Entry *e;
  char why[192];
};

static uint64_t vram_now(void)
{
  size_t f = 0, t = 0;
  return hipMemGetInfo(&f, &t) == hipSuccess ? (uint64_t)f : 0;
}

static uint64_t vram_now_dev(int dev)
{
  int prev = 0;
  const bool sw = dev >= 0 && hipGetDevice(&prev) == hipSuccess && prev != dev;
  if (sw && hipSetDevice(dev) != hipSuccess)
    return 0;
  const uint64_t f = vram_now();
  if (sw)
    (void)hipSetDevice(prev);
  return f;
}

static uint64_t ram_now(uint64_t kept)
{
  const uint64_t a = fit_ram_available();
  return a > kept ? a - kept : 0;
}

static uint64_t room_now(uint64_t kept)
{
  size_t f = 0, t = 0;
  if (hipMemGetInfo(&f, &t) != hipSuccess)
    return 0;
  return fit_room((uint64_t)f, fit_ram_available(), kept);
}

static void nap(long ms)
{
  struct timespec ts = {0, ms * 1000000L};
  nanosleep(&ts, NULL);
}

static uint64_t room_settled(uint64_t kept)
{
  uint64_t a = room_now(kept);
  for (int i = 0; i < LEDGER_WAIT_NAPS; i++)
  {
    nap(LEDGER_NAP_MS);
    const uint64_t b = room_now(kept);
    if ((b > a ? b - a : a - b) < LEDGER_STILL)
      return b < a ? b : a;
    a = b;
  }
  return a;
}

static void discrete_settled(uint64_t kept, uint64_t *v_out, uint64_t *r_out)
{
  uint64_t va = vram_now(), ra = ram_now(kept);
  for (int i = 0; i < LEDGER_WAIT_NAPS; i++)
  {
    nap(LEDGER_NAP_MS);
    const uint64_t vb = vram_now(), rb = ram_now(kept);
    const uint64_t dv = vb > va ? vb - va : va - vb;
    const uint64_t dr = rb > ra ? rb - ra : ra - rb;
    if (dv < LEDGER_STILL && dr < LEDGER_STILL)
    {
      *v_out = vb < va ? vb : va;
      *r_out = rb < ra ? rb : ra;
      return;
    }
    va = vb, ra = rb;
  }
  *v_out = va, *r_out = ra;
}

static void discrete_settled_dev(int dev, uint64_t kept, uint64_t *v_out, uint64_t *r_out)
{
  int prev = 0;
  const bool sw = dev >= 0 && hipGetDevice(&prev) == hipSuccess && prev != dev;
  if (sw && hipSetDevice(dev) != hipSuccess)
  {
    *v_out = 0, *r_out = ram_now(kept);
    return;
  }
  discrete_settled(kept, v_out, r_out);
  if (sw)
    (void)hipSetDevice(prev);
}

OsmosLedger *ledger_create(uint64_t ram_kept, char err[OSMOS_ERR])
{
  size_t f = 0, t = 0;
  const hipError_t e = hipMemGetInfo(&f, &t);
  if (e != hipSuccess)
    return osmos_hip(e, err, "the ledger (GPU memory info)"), NULL;
  OsmosLedger *l = calloc(1, sizeof *l);
  if (!l)
    return osmos_fail(err, "out of memory (the ledger)"), NULL;
  l->kept = ram_kept, l->read = true, l->dev = -1;
  int dev = 0;
  GpuDeviceInfo info;
  if (hipGetDevice(&dev) == hipSuccess && gpu_device_info(dev, &info) && !info.integrated)
  {
    l->discrete = true;
    l->dev = dev;
    l->room = (uint64_t)f;
    l->ram_room = ram_now(ram_kept);
  }
  else
  {
    l->discrete = false;
    l->room = fit_room((uint64_t)f, fit_ram_available(), ram_kept);
  }
  return l;
}

OsmosLedger *ledger_create_room(uint64_t room, uint64_t ram_kept)
{
  OsmosLedger *l = calloc(1, sizeof *l);
  if (l)
    l->room = room, l->kept = ram_kept, l->dev = -1;
  return l;
}

OsmosLedger *ledger_create_discrete(uint64_t vram_room, uint64_t ram_room, uint64_t ram_kept)
{
  OsmosLedger *l = calloc(1, sizeof *l);
  if (l)
    l->room = vram_room, l->ram_room = ram_room, l->kept = ram_kept, l->discrete = true, l->dev = -1;
  return l;
}

void ledger_destroy(OsmosLedger *l)
{
  if (!l)
    return;
  if (l->ram_of) /* what it still holds given back to the shared count (its owner's leak, not the machine's) */
    l->ram_of->ram_others -= l->ram_taken <= l->ram_of->ram_others ? l->ram_taken : l->ram_of->ram_others;
  free(l->e);
  free(l);
}

void ledger_share_ram(OsmosLedger *stage, OsmosLedger *primary)
{
  if (!stage || !primary || !stage->discrete || !primary->discrete || stage->ram_of || stage->ram_others)
    return;
  if (primary->ram_of)
    primary = primary->ram_of;
  if (stage == primary)
    return;
  stage->ram_of = primary;
  primary->ram_others += stage->ram_taken;
}

/* the host RAM pool a ledger counts against: its primary's when shared */
static OsmosLedger *ram_pool(const OsmosLedger *l) { return l->ram_of ? l->ram_of : (OsmosLedger *)l; }

static void ram_give(OsmosLedger *l, uint64_t bytes)
{
  const uint64_t b = bytes <= l->ram_taken ? bytes : l->ram_taken;
  l->ram_taken -= b;
  if (l->ram_of)
    l->ram_of->ram_others -= b <= l->ram_of->ram_others ? b : l->ram_of->ram_others;
}

bool ledger_is_discrete(const OsmosLedger *l) { return l && l->discrete; }
uint64_t ledger_ram_kept(const OsmosLedger *l) { return l ? l->kept : FIT_RAM_FREE; }

void ledger_read(OsmosLedger *l)
{
  if (!l || !l->read)
    return;
  if (l->discrete)
  {
    l->room = vram_now_dev(l->dev) + l->taken;
    l->ram_room = ram_now(l->kept) + l->ram_taken + l->ram_others;
  }
  else
    l->room = room_now(l->kept) + l->taken;
  if (l->ram_of)
    ledger_read(l->ram_of);
}

static void settle(OsmosLedger *l)
{
  if (!l || !l->read)
    return;
  if (l->discrete)
  {
    uint64_t vf = 0, rf = 0;
    discrete_settled_dev(l->dev, l->kept, &vf, &rf);
    l->room = vf + l->taken;
    l->ram_room = rf + l->ram_taken + l->ram_others;
  }
  else
    l->room = room_settled(l->kept) + l->taken;
  if (l->ram_of)
    settle(l->ram_of);
}

static uint64_t pool_left(uint64_t room, uint64_t taken)
{
  if (taken > UINT64_MAX - FIT_HEADROOM)
    return 0;
  const uint64_t used = taken + FIT_HEADROOM;
  return room > used ? room - used : 0;
}

uint64_t ledger_vram_left(const OsmosLedger *l) { return !l ? UINT64_MAX : pool_left(l->room, l->taken); }

uint64_t ledger_vram_left_settled(OsmosLedger *l)
{
  if (l)
    settle(l);
  return ledger_vram_left(l);
}

uint64_t ledger_ram_left(const OsmosLedger *l)
{
  if (!l)
    return UINT64_MAX;
  if (!l->discrete)
    return pool_left(l->room, l->taken);
  const OsmosLedger *r = ram_pool(l);
  const uint64_t held = r->ram_taken + r->ram_others;
  return held < r->ram_taken ? 0 : pool_left(r->ram_room, held);
}

uint64_t ledger_ram_left_settled(OsmosLedger *l)
{
  if (l)
    settle(l);
  return ledger_ram_left(l);
}

uint64_t ledger_left(const OsmosLedger *l) { return ledger_vram_left(l); }

uint64_t ledger_left_settled(OsmosLedger *l) { return ledger_vram_left_settled(l); }

uint64_t ledger_vram_taken(const OsmosLedger *l) { return l ? l->taken : 0; }
uint64_t ledger_ram_taken(const OsmosLedger *l) { return !l ? 0 : (l->discrete ? l->ram_taken : l->taken); }
uint64_t ledger_taken(const OsmosLedger *l) { return !l ? 0 : (l->discrete ? l->taken + l->ram_taken : l->taken); }

const char *ledger_why(const OsmosLedger *l) { return l ? l->why : ""; }

bool ledger_check(const OsmosLedger *l, hipError_t e, char err[OSMOS_ERR], const char *what)
{
  if (e == hipErrorOutOfMemory && l && l->why[0])
    return osmos_fail(err, "%s: refused by the ledger: %s", what, l->why);
  return osmos_hip(e, err, what);
}

static uint32_t slot(const void *p, uint32_t cap)
{
  const uint64_t h = (uint64_t)(uintptr_t)p * 0x9e3779b97f4a7c15ull; /* (Fibonacci hashing: 2^64 / the golden ratio) */
  return (uint32_t)(h >> 32) & (cap - 1);
}

static void place(Entry *e, uint32_t cap, Entry x)
{
  uint32_t i = slot(x.p, cap);
  while (e[i].p)
    i = (i + 1) & (cap - 1);
  e[i] = x;
}

/* the table twice its slots (open addressing stays short under half full) - false: no memory */
static bool grow(OsmosLedger *l)
{
  const uint32_t cap = l->cap ? 2 * l->cap : 64;
  Entry *e = calloc(cap, sizeof *e);
  if (!e)
    return false;
  for (uint32_t i = 0; i < l->cap; i++)
    if (l->e[i].p)
      place(e, cap, l->e[i]);
  free(l->e), l->e = e, l->cap = cap;
  return true;
}

/* bytes as a reader reads them: GiB, or MiB under one */
static const char *size_of(char out[24], uint64_t b)
{
  if (b >= (1ull << 30))
    snprintf(out, 24, "%.2f GiB", (double)b / (1ull << 30));
  else
    snprintf(out, 24, "%.1f MiB", (double)b / (1ull << 20));
  return out;
}

/* the allocation's bytes past the room: refused (why kept), else counted - a refusal only on a settled reading */
static bool take_pool(OsmosLedger *l, size_t bytes, bool host)
{
  if (!l)
    return true;
  const bool use_ram = l->discrete && host;
  uint64_t left = use_ram ? ledger_ram_left(l) : ledger_vram_left(l);
  if ((uint64_t)bytes > left)
  {
    settle(l);
    left = use_ram ? ledger_ram_left(l) : ledger_vram_left(l);
  }
  if ((uint64_t)bytes > left)
  {
    char asked[24], lefts[24];
    if (l->discrete)
      snprintf(l->why, sizeof l->why, "%s asked, %s %s left%s", size_of(asked, bytes), size_of(lefts, left),
               use_ram ? "host RAM" : "VRAM", use_ram ? " (past --fill)" : "");
    else
      snprintf(l->why, sizeof l->why, "%s asked, %s left (of the GPU's memory or the RAM past %.1f GiB kept)",
               size_of(asked, bytes), size_of(lefts, left), (double)l->kept / (1ull << 30));
    return false;
  }
  if (use_ram)
  {
    l->ram_taken += bytes;
    if (l->ram_of)
      l->ram_of->ram_others += bytes;
  }
  else
    l->taken += bytes;
  l->why[0] = 0; /* (a refusal said once: never another failure's) */
  return true;
}

/* the pointer kept with its bytes (no memory for the table: counted, never given back - the ledger stricter, never
   looser) */
static void note_pool(OsmosLedger *l, void *p, size_t bytes, bool host)
{
  if (!l || !p || (2 * (l->n + 1) > l->cap && !grow(l)))
    return;
  place(l->e, l->cap, (Entry){p, bytes, l->discrete && host});
  l->n++;
}

static void give_back(OsmosLedger *l, void *p)
{
  if (!l || !p || !l->n)
    return;
  const uint32_t m = l->cap - 1;
  for (uint32_t i = slot(p, l->cap); l->e[i].p; i = (i + 1) & m)
    if (l->e[i].p == p)
    {
      if (l->discrete && l->e[i].host)
        ram_give(l, l->e[i].bytes);
      else
        l->taken -= l->e[i].bytes <= l->taken ? l->e[i].bytes : l->taken;
      l->n--;
      uint32_t j = i; /* the run after it re-placed (deletion from open addressing) */
      for (;;)
      {
        l->e[j] = (Entry){NULL, 0, false};
        uint32_t k = j;
        for (;;)
        {
          k = (k + 1) & m;
          if (!l->e[k].p)
            return;
          const uint32_t h = slot(l->e[k].p, l->cap);
          if (j <= k ? (h <= j || h > k) : (h <= j && h > k))
            break;
        }
        l->e[j] = l->e[k];
        j = k;
      }
    }
}

bool ledger_reserve(OsmosLedger *l, size_t bytes) { return take_pool(l, bytes, false); }
void ledger_unreserve(OsmosLedger *l, size_t bytes)
{
  if (l)
    l->taken -= bytes <= l->taken ? bytes : l->taken;
}
void ledger_keep(OsmosLedger *l, void *p, size_t bytes) { note_pool(l, p, bytes, false); }

bool ledger_reserve_host(OsmosLedger *l, size_t bytes) { return take_pool(l, bytes, true); }
void ledger_unreserve_host(OsmosLedger *l, size_t bytes)
{
  if (!l)
    return;
  if (l->discrete)
    ram_give(l, bytes);
  else
    l->taken -= bytes <= l->taken ? bytes : l->taken;
}
void ledger_keep_host(OsmosLedger *l, void *p, size_t bytes) { note_pool(l, p, bytes, true); }
void ledger_release(OsmosLedger *l, void *p) { give_back(l, p); }

hipError_t ledger_malloc(OsmosLedger *l, void **p, size_t bytes)
{
  if (!p)
    return hipErrorInvalidValue;
  *p = NULL;
  if (!take_pool(l, bytes, false))
    return hipErrorOutOfMemory;
  const hipError_t r = hipMalloc(p, bytes);
  if (r != hipSuccess)
    ledger_unreserve(l, bytes), *p = NULL;
  else
    note_pool(l, *p, bytes, false);
  return r;
}

hipError_t ledger_host_malloc(OsmosLedger *l, void **p, size_t bytes, unsigned int flags)
{
  if (!p)
    return hipErrorInvalidValue;
  *p = NULL;
  if (!take_pool(l, bytes, true))
    return hipErrorOutOfMemory;
  const hipError_t r = hipHostMalloc(p, bytes, flags);
  if (r != hipSuccess)
    ledger_unreserve_host(l, bytes), *p = NULL;
  else
    note_pool(l, *p, bytes, true);
  return r;
}

hipError_t ledger_free(OsmosLedger *l, void *p)
{
  give_back(l, p);
  return hipFree(p);
}

hipError_t ledger_host_free(OsmosLedger *l, void *p)
{
  give_back(l, p);
  return hipHostFree(p);
}
