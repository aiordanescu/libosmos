/* Bandwidth-ranked tiered memory placement (VRAM -> Pinned RAM -> NVMe) and multi-GPU layer partitioning */
#include "osmos/mem/tier.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int cmp_tier(const void *pa, const void *pb)
{
  const MemTier *a = pa, *b = pb;
  const bool an = isnan(a->bw_gbps), bn = isnan(b->bw_gbps);
  if (an != bn)
    return an ? 1 : -1;
  if (!an && a->bw_gbps != b->bw_gbps)
    return a->bw_gbps > b->bw_gbps ? -1 : 1;
  if (a->kind != b->kind)
    return a->kind < b->kind ? -1 : 1;
  if (a->device != b->device)
    return a->device < b->device ? -1 : 1;
  return 0;
}

void mem_tier_sort(MemTier *tiers, uint32_t n)
{
  if (!tiers || n < 2u)
    return;
  qsort(tiers, n, sizeof *tiers, cmp_tier);
}

size_t mem_tier_assign(const PoolUnit *units, size_t n_units, const uint32_t *order, size_t n_live, uint64_t grain,
                       const MemTier *tiers, uint32_t n_tiers, int *tier_of, uint64_t *tier_used)
{
  if (tier_of)
    for (size_t i = 0; i < n_units; i++)
      tier_of[i] = -1;
  if (tier_used)
    for (uint32_t t = 0; t < n_tiers; t++)
      tier_used[t] = 0;
  if (!units || !order || !n_units || !n_live || !tiers || !n_tiers || !grain)
    return 0;

  uint64_t used_local[OSMOS_MAX_TIERS] = {0};
  const uint32_t nt = n_tiers < OSMOS_MAX_TIERS ? n_tiers : OSMOS_MAX_TIERS;
  uint64_t *used = tier_used ? tier_used : used_local;
  const size_t limit = n_live < n_units ? n_live : n_units;
  size_t placed = 0;

  for (size_t k = 0; k < limit; k++)
  {
    const uint32_t u = order[k];
    if (u >= n_units)
      continue;
    const uint64_t b = pool_unit_bytes(&units[u], grain);
    for (uint32_t t = 0; t < nt; t++)
    {
      if (b <= tiers[t].capacity && used[t] <= tiers[t].capacity - b)
      {
        used[t] += b;
        if (tier_of)
          tier_of[u] = (int)t;
        placed++;
        break;
      }
    }
  }
  return placed;
}

bool mem_gpu_layer_split(uint32_t n_layers, const uint64_t *layer_bytes, uint32_t n_gpus, const uint64_t *dev_vram,
                         const uint64_t *dev_fixed, const double *dev_bw, uint32_t *layer_lo, uint32_t *layer_hi)
{
  if (!n_layers || !layer_bytes || !n_gpus || n_gpus > OSMOS_MAX_GPUS || !dev_vram || !dev_fixed || !dev_bw ||
      !layer_lo || !layer_hi)
    return false;

  uint64_t avail[OSMOS_MAX_GPUS];
  uint64_t total_layers = 0, total_avail = 0;
  for (uint32_t l = 0; l < n_layers; l++)
  {
    if (layer_bytes[l] > UINT64_MAX - total_layers)
      return false;
    total_layers += layer_bytes[l];
  }
  for (uint32_t d = 0; d < n_gpus; d++)
  {
    if (dev_fixed[d] > dev_vram[d] || !isfinite(dev_bw[d]))
      return false;
    avail[d] = dev_vram[d] - dev_fixed[d];
    if (avail[d] > UINT64_MAX - total_avail)
      total_avail = UINT64_MAX;
    else
      total_avail += avail[d];
  }
  if (total_avail < total_layers)
    return false;

  if (n_gpus == 1u)
  {
    layer_lo[0] = 0, layer_hi[0] = n_layers;
    return true;
  }

  /* Compute bandwidth-weighted target byte budget per device, water-filling clamped to avail[d] */
  double score[OSMOS_MAX_GPUS];
  for (uint32_t d = 0; d < n_gpus; d++)
  {
    const double bw = dev_bw[d] > 0.0 ? dev_bw[d] : 1.0;
    score[d] = bw * (double)avail[d];
  }
  double target[OSMOS_MAX_GPUS] = {0};
  bool pinned[OSMOS_MAX_GPUS] = {false};
  double rem_bytes = (double)total_layers;
  for (uint32_t pass = 0; pass < n_gpus; pass++)
  {
    double active_sum = 0.0;
    for (uint32_t d = 0; d < n_gpus; d++)
      if (!pinned[d])
        active_sum += score[d];
    if (active_sum <= 0.0)
      break;
    bool clamped = false;
    for (uint32_t d = 0; d < n_gpus; d++)
    {
      if (pinned[d])
        continue;
      const double share = rem_bytes * (score[d] / active_sum);
      if (share >= (double)avail[d])
      {
        target[d] = (double)avail[d];
        rem_bytes -= (double)avail[d];
        pinned[d] = true;
        clamped = true;
      }
      else
        target[d] = share;
    }
    if (!clamped)
      break;
  }

  /* Partition contiguous ranges respecting exact avail[d] caps (and suffix capacity for remaining GPUs) */
  uint64_t suffix_avail[OSMOS_MAX_GPUS + 1];
  suffix_avail[n_gpus] = 0;
  for (int d = (int)n_gpus - 1; d >= 0; d--)
    suffix_avail[d] = avail[d] > UINT64_MAX - suffix_avail[d + 1] ? UINT64_MAX : suffix_avail[d + 1] + avail[d];

  uint32_t cur = 0;
  uint64_t rem_layer_bytes = total_layers;
  for (uint32_t d = 0; d < n_gpus; d++)
  {
    layer_lo[d] = cur;
    if (d + 1u == n_gpus)
    {
      uint64_t used = 0;
      for (uint32_t l = cur; l < n_layers; l++)
        used += layer_bytes[l];
      if (used > avail[d])
        return false;
      cur = n_layers;
      layer_hi[d] = cur;
      break;
    }
    uint64_t used = 0;
    const uint64_t tgt = (uint64_t)(target[d] + 0.5);
    while (cur < n_layers)
    {
      const uint64_t b = layer_bytes[cur];
      if (used + b > avail[d])
        break;
      const uint64_t after_rem = rem_layer_bytes - b;
      const bool must_take = rem_layer_bytes > suffix_avail[d + 1];
      if (!must_take && used > 0 && used >= tgt)
        break;
      if (!must_take && used + b > tgt && (used + b - tgt) > (tgt - used) && rem_layer_bytes <= suffix_avail[d + 1])
        break;
      used += b;
      rem_layer_bytes = after_rem;
      cur++;
    }
    if (rem_layer_bytes > suffix_avail[d + 1])
      return false;
    layer_hi[d] = cur;
  }
  return cur == n_layers;
}

bool mem_parse_devices(const char *spec, int max_devs, int out_devs[OSMOS_MAX_GPUS], uint32_t *out_n, bool *is_auto,
                       char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (out_n)
    *out_n = 0;
  if (is_auto)
    *is_auto = false;
  if (!spec)
    return true;
  if (!*spec)
    return osmos_fail(err, "--devices cannot be empty");
  if (!strcmp(spec, "auto"))
  {
    if (is_auto)
      *is_auto = true;
    return true;
  }
  uint32_t n = 0;
  int seen[OSMOS_MAX_GPUS];
  const char *p = spec;
  for (;;)
  {
    if (n >= OSMOS_MAX_GPUS)
      return osmos_fail(err, "--devices: at most %d GPUs supported", OSMOS_MAX_GPUS);
    if (*p < '0' || *p > '9')
      return osmos_fail(err, "--devices '%s': expected non-negative GPU id or 'auto'", spec);
    char *end = NULL;
    errno = 0;
    const unsigned long v = strtoul(p, &end, 10);
    if (errno || end == p || v > (unsigned long)INT_MAX || (*end && *end != ','))
      return osmos_fail(err, "--devices '%s': invalid GPU id list", spec);
    const int id = (int)v;
    if (max_devs <= 0)
      return osmos_fail(err, "--devices: no GPUs available");
    if (id >= max_devs)
      return osmos_fail(err, "--devices: GPU %d out of range (0..%d)", id, max_devs - 1);
    for (uint32_t i = 0; i < n; i++)
      if (seen[i] == id)
        return osmos_fail(err, "--devices: duplicate GPU id %d", id);
    seen[n] = id;
    if (out_devs)
      out_devs[n] = id;
    n++;
    if (!*end)
      break;
    p = end + 1;
    if (!*p)
      return osmos_fail(err, "--devices '%s': trailing comma", spec);
  }
  if (out_n)
    *out_n = n;
  return true;
}
