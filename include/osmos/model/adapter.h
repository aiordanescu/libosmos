#ifndef OSMOS_MODEL_ADAPTER_H
#define OSMOS_MODEL_ADAPTER_H

/* Engine-wide runtime residual-direction adapter (v0.37.0; generalized from Muse-Glimmer's --adapter).
   Projects out K (1..8) orthonormal residual directions at each active residual write site (embed, attn, ffn /
   ffn_shexp, engram) while leaving all base weights and overlays untouched. */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OSMOS_ADAPTER_STRENGTH_MAX 2.0f /* past 2 a write's component along a direction comes back larger than before */
#define OSMOS_ADAPTER_MAX_RANK 8u

typedef enum OsmosAdapterSiteBit
{
  OSMOS_ADAPTER_EMBED = 1u << 0,
  OSMOS_ADAPTER_ATTN = 1u << 1,
  OSMOS_ADAPTER_FFN = 1u << 2,
  OSMOS_ADAPTER_FFN_SHEXP = 1u << 3,
  OSMOS_ADAPTER_ENGRAM = 1u << 4,
  OSMOS_ADAPTER_SITES_DEFAULT = OSMOS_ADAPTER_EMBED | OSMOS_ADAPTER_ATTN | OSMOS_ADAPTER_FFN,
} OsmosAdapterSiteBit;

typedef enum OsmosAdapterSite
{
  OSMOS_SITE_EMBED = 0,
  OSMOS_SITE_ATTN = 1,
  OSMOS_SITE_FFN = 2,
  OSMOS_SITE_ENGRAM = 3,
} OsmosAdapterSite;

/* Optional per-layer post-norm tensors (NULL for pre-norm, HC, or Wide-Residual families).
   When a site passes through a channelwise post-norm p before adding to the residual, its write-space basis is
   Gram-Schmidt(diag(p) * R), so removing it removes R from the post-normed residual write exactly. */
typedef struct OsmosAdapterPostNorms
{
  const Gguf *model;
  const GgufTensor *const *attn; /* [n_layers], entries may be NULL */
  const GgufTensor *const *ffn;  /* [n_layers], entries may be NULL */
} OsmosAdapterPostNorms;

/* Runtime overrides supplied via OsmosOptions / CLI / osmos.json (0 / NULL = keep file default). */
typedef struct OsmosAdapterOverride
{
  float strength;     /* 0: file default; else (0, OSMOS_ADAPTER_STRENGTH_MAX] */
  uint32_t rank;      /* 0: file rank; else 1..file_rank */
  const char *layers; /* NULL or "": file range; else "lo:hi" (half-open [lo, hi)) */
} OsmosAdapterOverride;

typedef struct OsmosAdapter
{
  int n_embd, n_layers;
  uint32_t rank;              /* rank stored in file (1..OSMOS_ADAPTER_MAX_RANK) */
  float strength;             /* file's adapter.strength */
  uint32_t sites;             /* active OSMOS_ADAPTER_* bitmask */
  int layer_start, layer_end; /* file's active layer range [layer_start, layer_end) */
  uint32_t n_blocks;          /* unique [rank][n_embd] orthonormal blocks in rows */
  int32_t embed_block;        /* block index for embed, or -1 */
  int32_t *attn_block;        /* [n_layers] block index or -1 */
  int32_t *ffn_block;         /* [n_layers] block index or -1 */
  int32_t *engram_block;      /* [n_layers] block index or -1 */
  float *rows;                /* [n_blocks][rank][n_embd] F32 orthonormal basis vectors */
  uint64_t identity;          /* FNV-1a hash of default-override effective config + all rows */
} OsmosAdapter;

/* Parse half-open layer range "lo:hi" (0 <= lo < hi <= n_layers). */
bool osmos_adapter_parse_layers(const char *spec, int n_layers, int *lo, int *hi, char err[OSMOS_ERR]);

/* A site the family does not have (ffn_shexp without a shared expert, engram without an Engram) is refused by every
   check below, not run as nothing. */

/* Header-only validation (for osmos-api --check): verifies arch, adapter.type, strength, sites, tensor shapes, and
   optional model geometry / runtime overrides (n_embd/n_layers <= 0 or ov == NULL skip the corresponding check). */
bool osmos_adapter_check_file_with(const char *path, const char *arch, int n_embd, int n_layers,
                                   const OsmosAdapterOverride *ov, char err[OSMOS_ERR]);
bool osmos_adapter_check_file(const char *path, const char *arch, char err[OSMOS_ERR]);

/* Load and bind an adapter GGUF to a model of architecture `arch`, width `n_embd`, `n_layers` layers, and optional
   `norms`. Both `file` and `norms` are borrowed only for the duration of the call. */
OsmosAdapter *osmos_adapter_create(const Gguf *file, const char *arch, int n_embd, int n_layers,
                                   const OsmosAdapterPostNorms *norms, char err[OSMOS_ERR]);

/* Convenience wrapper: gguf_create(path) -> osmos_adapter_create() -> gguf_destroy(). */
OsmosAdapter *osmos_adapter_open(const char *path, const char *arch, int n_embd, int n_layers,
                                 const OsmosAdapterPostNorms *norms, char err[OSMOS_ERR]);

/* Resolve runtime overrides (strength, rank, layers) against `ad` and compute the exact effective identity hash. */
bool osmos_adapter_resolve(const OsmosAdapter *ad, const OsmosAdapterOverride *ov, float *strength, uint32_t *rank,
                           int *lo, int *hi, uint64_t *identity, char err[OSMOS_ERR]);

/* Block index for (site, layer) in [lo, hi), or -1 if inactive. */
static inline int32_t osmos_adapter_site_block(const OsmosAdapter *ad, OsmosAdapterSite site, int layer, int lo, int hi)
{
  if (!ad)
    return -1;
  if (site == OSMOS_SITE_EMBED)
    return ad->embed_block;
  if (layer < lo || layer >= hi || layer < 0 || layer >= ad->n_layers)
    return -1;
  if (site == OSMOS_SITE_ATTN)
    return ad->attn_block[layer];
  if (site == OSMOS_SITE_FFN)
    return ad->ffn_block[layer];
  if (site == OSMOS_SITE_ENGRAM)
    return ad->engram_block[layer];
  return -1;
}

void osmos_adapter_destroy(OsmosAdapter *a);

#ifdef __cplusplus
}
#endif

#endif
