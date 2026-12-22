#ifndef OSMOS_MG_ADAPTER_H
#define OSMOS_MG_ADAPTER_H

/* a residual-direction adapter for Muse-Glimmer-1.5: one unit vector taken out of everything the model writes into its
   residual stream, applied while it runs - its 4-bit weights stay as published (DESIGN.md, "Muse-Glimmer-1.5: a
   direction taken out at run time") */

#include "osmos/err.h"
#include <stdint.h>

#include "osmos/mg/weights.h"
#include "osmos/model/gguf.h"

#define MG_ADAPTER_STRENGTH_MAX 2.0f /* past 2 a write's part along the direction comes back larger than it was */

typedef struct MgAdapter
{
  int n_embd, n_layers;
  float strength;
  float *rows; /* [mg_adapter_rows][n_embd]: each site's unit vector */
} MgAdapter;

typedef enum MgSite { MG_SITE_ATTN = 0, MG_SITE_FFN = 1 } MgSite;

MgAdapter *mg_adapter_create(const Gguf *file, const MgWeights *w, char err[OSMOS_ERR]);
void mg_adapter_destroy(MgAdapter *a);

static inline uint32_t mg_adapter_rows(int n_layers) { return 1u + 2u * (uint32_t)n_layers; }
static inline uint32_t mg_adapter_row(int layer, MgSite site) { return 1u + 2u * (uint32_t)layer + (uint32_t)site; }

#endif

/*
MgAdapter
  the file: general.architecture "muse-glimmer", general.type "adapter", adapter.type "residual-direction",
  adapter.strength (a float in (0, MG_ADAPTER_STRENGTH_MAX]), and one tensor, "direction" F32 [n_embd], of unit length.
  a write y passes its layer's post-norm, whose weights p scale it channel by channel, before the residual add: the
  residual's direction r is y's direction u = r p / |r p|. rows holds each site's u: row 0 the embedding's (r itself: its
  norm has no weights), then a layer's attention output and its FFN output (mg_adapter_row). a write becomes
  y - strength (u . y) u, before its post-norm (mg_project).

mg_adapter_create
  reads `file` and w's post-norm weights; both borrowed for the call alone. NULL with the cause in err: another
  architecture or kind of adapter (a LoRA file is refused by name: tools/install/adapter_mg.py makes this one of it), a
  direction of another width, not finite or not of unit length, a strength out of range, a tensor besides, or a
  post-norm that leaves the direction no length.

mg_adapter_destroy
  frees a; NULL is a no-op.
*/
