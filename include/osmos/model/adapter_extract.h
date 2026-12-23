#ifndef OSMOS_MODEL_ADAPTER_EXTRACT_H
#define OSMOS_MODEL_ADAPTER_EXTRACT_H

/* Host-side refusal-direction extraction (Difference-in-Means + orthogonalized Gram-Jacobi PCA cone) and
   deterministic GGUF v3 writer for Osmos runtime adapters (osmos/model/adapter.h). */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/model/adapter.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OsmosExtractLayer
{
  uint32_t valid_rank;                  /* independent directions recovered (0 if degenerate, e.g. early conv layer) */
  double mean_norm;                     /* ||mu_harm - mu_safe||_2 */
  double fisher;                        /* standardized separation (mean_p - mean_s) / pooled_sd */
  double harm_proj;                     /* mean(h_harm . u_0) */
  double safe_proj;                     /* mean(h_safe . u_0) */
  double proj_std;                      /* pooled within-class std along u_0 */
  double sv[OSMOS_ADAPTER_MAX_RANK];    /* sv[0] = mean_norm; sv[1..rank-1] = RMS singular values of orthogonal cone */
} OsmosExtractLayer;

/* Extract a prefix-nested orthonormal basis `basis_out` ([n_layers][rank][n_embd], F32) from per-prompt last-token
   residual vectors `harm` ([n_harm][n_layers][n_embd]) and `safe` ([n_safe][n_layers][n_embd]).
   Direction 0 is always unit(mu_harm - mu_safe); directions 1..rank-1 are the top principal directions of
   (harm - mu_safe) orthogonal to direction 0, ordered by descending variance so --adapter-rank 1..rank slices cleanly.
   `stats_out` (optional, [n_layers]) receives per-layer separation metrics. */
bool osmos_adapter_extract(const float *harm, uint32_t n_harm, const float *safe, uint32_t n_safe, int n_layers,
                           int n_embd, uint32_t rank, float *basis_out, OsmosExtractLayer *stats_out,
                           char err[OSMOS_ERR]);

/* Pick the best single layer index for shared-direction mode (maximum Fisher score in the middle two-thirds of
   the network, falling back to all layers). Returns -1 if no layer has positive separation. */
int osmos_adapter_pick_layer(const OsmosExtractLayer *stats, int n_layers);

typedef struct OsmosAdapterWriteSpec
{
  const char *arch;         /* general.architecture (required) */
  const char *name;         /* general.name (optional, may be NULL) */
  float strength;           /* adapter.strength in (0, OSMOS_ADAPTER_STRENGTH_MAX] */
  uint32_t sites;           /* OSMOS_ADAPTER_* bitmask (0 -> OSMOS_ADAPTER_SITES_DEFAULT) */
  int n_embd, n_layers;     /* model width and total layer count */
  uint32_t rank;            /* 1..OSMOS_ADAPTER_MAX_RANK */
  int layer_start;          /* active range [layer_start, layer_end); 0,0 -> [0, n_layers) */
  int layer_end;
  bool per_layer;           /* false: single "direction" [D, rank]; true: "directions" [D, rank, n_layers] */
  const float *direction;   /* when !per_layer: [rank][n_embd] */
  const float *directions;  /* when per_layer: [n_layers][rank][n_embd] */
  const float *embed_dir;   /* when per_layer && (sites & OSMOS_ADAPTER_EMBED): [rank][n_embd] */
} OsmosAdapterWriteSpec;

/* Atomically write a canonical GGUF v3 residual-direction adapter file readable by osmos_adapter_open(). */
bool osmos_adapter_write(const char *path, const OsmosAdapterWriteSpec *spec, char err[OSMOS_ERR]);

#ifdef __cplusplus
}
#endif

#endif
