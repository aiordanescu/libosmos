#ifndef OSMOS_GPU_MOE_STAGE_GPU_H
#define OSMOS_GPU_MOE_STAGE_GPU_H

/* GPU-side MoE routing table staging and membrane acquisition shared across families (Hy4, Mc5, Q4x):
   carves Q4xExpertTiles, stages prefill/decode expert tables into one compact async H2D copy, and acquires
   each run's 3 expert pointers from either a whole-resident host table or the streaming membrane */

#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/mem/ledger.h"
#include "osmos/mem/membrane.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/moe_route.h"

/* carved device pointers for a prefill MoE layer (one compact async H2D copy) */
typedef struct MoeReadTab
{
  const void **wg, **wu, **wd;
  int32_t *rcnt, *rgidx, *rhidx, *sidx;
  uint32_t *rx, *ry, *rxd, *ryd;
  float *wsel;
} MoeReadTab;

/* carved device pointers for a streamed decode MoE layer (one compact async H2D copy) */
typedef struct MoeDecTab
{
  const void **wg, **wu, **wd;
  int32_t *gidx, *sidx, *cnt, *xrow;
  float *wsel;
  uint32_t ne;
} MoeDecTab;

/* caller-owned host/pinned/device scratch buffers used during host-side MoE routing and staging */
typedef struct MoeHostScratch
{
  int32_t *pin_idx, *h_sidx, *h_rgidx, *h_rhidx, *h_rcnt;
  float *pin_w;
  uint32_t *h_by, *h_run, *h_estart;
  MoeEntry *h_ent;
  uint8_t *moe_build, *moe_pin, *moe_dev;
  uint64_t moe_cap;
  const void *(*h_ex)[3];
} MoeHostScratch;

/* upper bounds for prefill MoE routing entries and MM_TILE-rounded padded slots */
static inline uint64_t moe_read_entries(uint64_t n, uint32_t n_used, uint32_t n_experts)
{
  return n * (uint64_t)n_used + (uint64_t)n_experts;
}

static inline uint64_t moe_read_slots(uint64_t n, uint32_t n_used, uint32_t n_experts)
{
  const uint64_t raw = n * (uint64_t)n_used + (uint64_t)n_experts * (MM_TILE - 1u);
  return (raw + MM_TILE - 1u) / MM_TILE * MM_TILE;
}

/* compute compact staging capacities for streamed host-routed (moe_cap_out) and device scratch (moe_dev_cap_out,
   covering both streamed host-routed and whole GPU-tiled Q4xExpertTiles) */
void moe_stage_caps(uint64_t n, uint32_t K, uint32_t E, uint64_t *moe_cap_out, uint64_t *moe_dev_cap_out);
/* allocate streamed-MoE host arrays + pinned staging buffers into sc (pinned buffers owned by bufs; call
   moe_stage_host_free to release the host malloc arrays) */
bool moe_stage_host_alloc(MoeHostScratch *sc, GpuBufs *bufs, OsmosLedger *l, uint64_t n, uint32_t K, uint32_t E,
                          uint64_t moe_cap, char err[OSMOS_ERR]);
void moe_stage_host_free(MoeHostScratch *sc);

/* acquire each run's 3 expert pointers into h_ex[0..rt->runs-1]: from h_tab when whole or Tier 0 VRAM-resident,
   else membrane visit/score/hold/wait; split begin/finish variants allow starting cold NVMe reads before
   independent GPU work (e.g. M5 Shortcut MoE) */
bool moe_experts_begin(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E,
                       const MoeRoute *rt, uint32_t picks, char err[OSMOS_ERR]);
bool moe_experts_finish(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E,
                        const MoeRoute *rt, const void *(*h_ex)[3], char err[OSMOS_ERR]);
bool moe_experts_in_memory(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E,
                           const MoeRoute *rt, uint32_t picks, const void *(*h_ex)[3], char err[OSMOS_ERR]);

/* carve the 11 device arrays of Q4xExpertTiles out of st */
bool moe_stage_carve_tiles(MoeStage *st, const Q4xExpertBounds *bd, uint32_t E, Q4xExpertTiles *et);

/* copy router picks and weights D2H on stream, check for per-token duplicates, and group by expert via moe_route */
bool moe_stage_picks(const int32_t *d_idx, const float *d_w, uint32_t nk, uint32_t K, uint32_t E, MoeHostScratch *sc,
                     void *stream, void *wait_ev, bool drain, MoeRoute *rt, char err[OSMOS_ERR]);

/* acquire experts and pack prefill mm_group tables into one compact async H2D copy (_held: begin already called) */
bool moe_stage_read(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                    uint32_t d_in, uint32_t d_ff, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                    uint32_t *entries, MoeReadTab *out, char err[OSMOS_ERR]);
bool moe_stage_read_held(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                         uint32_t d_in, uint32_t d_ff, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                         uint32_t *entries, MoeReadTab *out, char err[OSMOS_ERR]);

/* acquire experts and pack decode q8/mv_group_tok tables into one compact async H2D copy (_held: begin already called) */
bool moe_stage_decode(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                      uint32_t K, uint32_t chunk, const MoeRoute *rt, MoeHostScratch *sc, void *stream, MoeDecTab *out,
                      char err[OSMOS_ERR]);
bool moe_stage_decode_held(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                           uint32_t K, uint32_t chunk, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                           MoeDecTab *out, char err[OSMOS_ERR]);

#endif
