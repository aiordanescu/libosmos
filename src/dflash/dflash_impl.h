/* internal DFlash2/DSpark core helpers shared by hip_dflash_core.c and hip_dflash_mem.c */
#pragma once

#include "osmos/dflash/dflash_core.h"

#define DF_F sizeof(float)

/* DSpark (GQA-16) and DFlash2 (G <= 16, causal or non-causal) HD=128 rings store f16 directly when
   ring >= 16 (attn_df16::kStep) on both HIP and CUDA builds */
static inline bool df_ring_f16(const Q4xDflashGeometry *g, uint32_t ring)
{
  if (!g || g->head_dim != 128 || g->n_kv_heads < 1 || g->n_heads % g->n_kv_heads != 0 || ring < 16u || g->window < 1)
    return false;
  const int gr = g->n_heads / g->n_kv_heads;
  return (g->confidence && !g->conv_group && gr == 16) || (!g->confidence && gr >= 1 && gr <= 16);
}
