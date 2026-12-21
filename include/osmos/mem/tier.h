/* Bandwidth-ranked tiered memory placement (VRAM -> Pinned RAM -> NVMe) and multi-GPU layer partitioning */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/mem/pool.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OSMOS_MAX_TIERS 16
#define OSMOS_MAX_GPUS 8

typedef enum MemTierKind
{
  MEM_TIER_VRAM = 0, /* local device VRAM (cudaMalloc / hipMalloc) */
  MEM_TIER_RAM = 1,  /* pinned mapped host RAM (host_slots, UVA read over PCIe) */
  MEM_TIER_NVME = 2, /* O_DIRECT NVMe cold streaming (membrane) */
} MemTierKind;

typedef struct MemTier
{
  MemTierKind kind;
  int device;        /* GPU device id for MEM_TIER_VRAM; -1 for RAM/NVMe */
  double bw_gbps;    /* memory bandwidth in GB/s (primary ranking key: higher = hotter tier) */
  uint64_t capacity; /* usable byte capacity in this tier */
} MemTier;

/* Rank tiers strictly descending by bw_gbps (tie-break: lower MemTierKind, then lower device id). */
void mem_tier_sort(MemTier *tiers, uint32_t n);

/* Assign ordered expert units (order[0..n_live-1], hottest first) greedily into ranked tiers[].
   tier_of[unit] receives the chosen index into tiers[] (0..n_tiers-1), or -1 if spilled past all tiers.
   tier_used[t] (optional, length n_tiers) receives total grain-aligned bytes assigned to tier t.
   Returns the number of units placed across tiers[0..n_tiers-1]. */
size_t mem_tier_assign(const PoolUnit *units, size_t n_units, const uint32_t *order, size_t n_live, uint64_t grain,
                       const MemTier *tiers, uint32_t n_tiers, int *tier_of, uint64_t *tier_used);

/* Partition contiguous layer ranges [layer_lo[d], layer_hi[d]) covering [0, n_layers) across n_gpus devices.
   Assigns layers proportionally to bandwidth-weighted usable VRAM (dev_bw[d] * free_vram[d], respecting each
   device's VRAM headroom dev_vram[d] - dev_fixed[d] whenever total capacity suffices).
   Returns false on invalid inputs (n_gpus == 0, > OSMOS_MAX_GPUS, NULL arrays, or insufficient total capacity). */
bool mem_gpu_layer_split(uint32_t n_layers, const uint64_t *layer_bytes, uint32_t n_gpus, const uint64_t *dev_vram,
                         const uint64_t *dev_fixed, const double *dev_bw, uint32_t *layer_lo, uint32_t *layer_hi);

/* Parse "--devices" string: NULL -> 0 (default single GPU), "auto" -> *is_auto = true & returns 0,
   or comma-separated non-negative unique integers ("0,1") validated against max_devs (when > 0).
   Fails closed returning false with err on invalid syntax, duplicates, overflow, or out-of-range id. */
bool mem_parse_devices(const char *spec, int max_devs, int out_devs[OSMOS_MAX_GPUS], uint32_t *out_n, bool *is_auto,
                       char err[OSMOS_ERR]);

#ifdef __cplusplus
}
#endif
