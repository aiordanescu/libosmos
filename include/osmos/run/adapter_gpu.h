#ifndef OSMOS_RUN_ADAPTER_GPU_H
#define OSMOS_RUN_ADAPTER_GPU_H

/* Shared GPU upload and apply helper for OsmosAdapter across all model families (single-GPU and multi-GPU stages). */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/adapter.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OsmosAdapterGpu
{
  float *dev_rows;            /* ledger-allocated [n_blocks][rank][n_embd] on this stage's GPU (NULL = disabled) */
  uint64_t bytes;             /* device bytes allocated */
  uint32_t n_embd, n_layers;
  uint32_t rank;              /* effective rank (1..OSMOS_ADAPTER_MAX_RANK) */
  uint32_t sites;             /* active OSMOS_ADAPTER_* bitmask */
  float strength;             /* effective strength */
  int layer_start, layer_end; /* effective active layer range [layer_start, layer_end) */
  int32_t embed_block;
  int32_t *attn_block;        /* host [n_layers] compacted block index, or -1 */
  int32_t *ffn_block;         /* host [n_layers] */
  int32_t *engram_block;      /* host [n_layers] */
  uint64_t identity;          /* effective identity hash to mix into family compute_identity() */
} OsmosAdapterGpu;

/* Upload active blocks for `ad` with runtime overrides `ov` (may be NULL) onto the current HIP/CUDA device.
   When `ad` is NULL, zeroes `*out` and returns true (no-op). */
bool osmos_adapter_gpu_upload(const OsmosAdapter *ad, const OsmosAdapterOverride *ov, OsmosLedger *ledger,
                              OsmosAdapterGpu *out, char err[OSMOS_ERR]);

/* Release GPU and host memory owned by `g` (safe on zero-initialized or NULL `g`). */
void osmos_adapter_gpu_free(OsmosAdapterGpu *g, OsmosLedger *ledger);

/* True iff `g` is active at (site, layer). */
static inline bool osmos_adapter_gpu_active(const OsmosAdapterGpu *g, OsmosAdapterSite site, int layer)
{
  if (!g || !g->dev_rows)
    return false;
  if (site == OSMOS_SITE_EMBED)
    return g->embed_block >= 0;
  if (layer < g->layer_start || layer >= g->layer_end || layer < 0 || (uint32_t)layer >= g->n_layers)
    return false;
  return (site == OSMOS_SITE_ATTN ? g->attn_block[layer]
          : site == OSMOS_SITE_FFN ? g->ffn_block[layer]
                                   : g->engram_block[layer]) >= 0;
}

/* Apply adapter projection at (site, layer) on `n` rows of `y` (row stride `stride >= n_embd`).
   Returns true immediately with zero GPU launches if `g` is inactive at (site, layer) or `n == 0`. */
bool osmos_adapter_gpu_apply(const OsmosAdapterGpu *g, OsmosAdapterSite site, int layer, float *y, uint32_t n,
                             uint32_t stride, void *stream);

/* Format a concise status line for OsmosStats.adapter (empty string if `g` is disabled). */
void osmos_adapter_gpu_note(const OsmosAdapterGpu *g, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
