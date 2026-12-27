#define _GNU_SOURCE /* MADV_HUGEPAGE, MADV_POPULATE_WRITE */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/host_slots.h"
#include "osmos/err.h"

struct HostSlots
{
  uint8_t *base;
  uint64_t bytes;
  bool registered;
  Arena *arena;
  OsmosLedger *ledger; /* borrowed: what its mapping is counted in */
  bool kept;           /* its mapping in the ledger (released at destroy) */
};

static void *alloc(uint64_t bytes, void *ctx) { return arena_alloc(((HostSlots *)ctx)->arena, bytes); }
static void release(void *dev, void *ctx) { (void)arena_free(((HostSlots *)ctx)->arena, dev); }

HostSlots *host_slots_create(OsmosLedger *l, uint64_t bytes, bool huge_pages, char err[OSMOS_ERR])
{
  const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE), grain = page > ARENA_GRAIN ? page : ARENA_GRAIN;
  HostSlots *h = calloc(1, sizeof *h);
  if (!h || !bytes || bytes > UINT64_MAX - (grain - 1))
    return free(h), osmos_fail(err, "host slots: no memory, or invalid size"), NULL;
  h->bytes = (bytes + grain - 1) / grain * grain, h->ledger = l;
  if (!ledger_reserve_host(l, h->bytes))
  {
    osmos_fail(err, "host slots: refused by the ledger: %s", ledger_why(l));
    free(h);
    return NULL;
  }
  /* 2 MiB-aligned THP backing for multi-MiB host slot regions, asked for when the NPU reads them (huge_pages: its
     SVA walks the IOMMU's tables, 512x fewer on 2 MiB pages; measured -4% drag on 4 KiB) or for Nano's experts (the
     GPU's walks: DESIGN.md, "Nano's experts' down"): else the plain populated mapping below stays the default */
  const uint64_t huge = 2ull << 20;
  void *m = MAP_FAILED;
  if (huge_pages && h->bytes >= huge && h->bytes <= UINT64_MAX - huge)
  {
    void *raw = mmap(NULL, h->bytes + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw != MAP_FAILED)
    {
      const uintptr_t a = (uintptr_t)raw;
      const uintptr_t aligned = (a + (uintptr_t)huge - 1) & ~(uintptr_t)(huge - 1);
      const size_t head = (size_t)(aligned - a);
      const size_t tail = (size_t)huge - head;
      if (head)
        munmap(raw, head);
      if (tail)
        munmap((uint8_t *)aligned + h->bytes, tail);
      m = (void *)aligned;
#ifdef MADV_HUGEPAGE
      (void)madvise(m, h->bytes, MADV_HUGEPAGE);
#endif
      bool populated = false, refused = false;
#ifdef MADV_POPULATE_WRITE
      populated = madvise(m, h->bytes, MADV_POPULATE_WRITE) == 0;
      refused = !populated && errno != EINVAL; /* (EINVAL: a kernel before 5.14, touched below; else out of memory) */
#endif
      if (refused)
      {
        munmap(m, h->bytes);
        osmos_fail(err, "host slots: %llu bytes could not be populated", (unsigned long long)h->bytes);
        ledger_unreserve_host(l, h->bytes);
        free(h);
        return NULL;
      }
      if (!populated)
      {
        volatile uint8_t *p = (volatile uint8_t *)m;
        for (uint64_t off = 0; off < h->bytes; off += page)
          p[off] = 0;
      }
    }
  }
  if (m == MAP_FAILED)
    m = mmap(NULL, h->bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
  if (m == MAP_FAILED)
  {
    osmos_fail(err, "host slots: %llu bytes could not be mapped", (unsigned long long)h->bytes);
    ledger_unreserve_host(l, h->bytes);
    free(h);
    return NULL;
  }
  h->base = m;
  ledger_keep_host(l, h->base, h->bytes), h->kept = true;
  void *dev = NULL;
  if (hipHostRegister(h->base, h->bytes, hipHostRegisterMapped | hipHostRegisterPortable) != hipSuccess &&
      hipHostRegister(h->base, h->bytes, hipHostRegisterMapped) != hipSuccess)
    osmos_fail(err, "host slots: %llu bytes could not be registered with HIP", (unsigned long long)h->bytes);
  else if (h->registered = true, hipHostGetDevicePointer(&dev, h->base, 0) != hipSuccess || dev != h->base)
    osmos_fail(err, "host slots: the GPU's address of the memory is not the host's");
  else if (!(h->arena = arena_create(h->base, h->bytes)))
    osmos_fail(err, "host slots: no memory for the arena");
  else
    return h;
  host_slots_destroy(h);
  return NULL;
}

void host_slots_destroy(HostSlots *h)
{
  if (!h)
    return;
  arena_destroy(h->arena);
  if (h->registered)
    (void)hipHostUnregister(h->base);
  if (h->base)
    munmap(h->base, h->bytes);
  if (h->kept)
    ledger_release(h->ledger, h->base);
  free(h);
}

Slots host_slots(HostSlots *h) { return (Slots){alloc, release, h}; }
uint64_t host_slots_bytes(const HostSlots *h) { return h ? h->bytes : 0; }
/* the pages' first byte: host and GPU address alike (registered, mapped) - the NPU's region (npu_region) */
void *host_slots_base(const HostSlots *h) { return h ? h->base : NULL; }
