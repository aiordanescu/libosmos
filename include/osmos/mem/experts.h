/* an MoE's experts behind the membrane, sized to a budget: every family's one plan and one build */
#pragma once
#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#include "osmos/mem/membrane.h"
#include "osmos/mem/ledger.h"
#include "osmos/mem/pool.h"

typedef struct ExpertsPlan
{
  uint64_t room;        /* the membrane's pool: the warm experts' bytes it holds */
  uint64_t stream_room; /* the stream's: a cold pick's way in */
  uint64_t largest;     /* the largest unit (the slots' slack: 2 of them a side) */
  uint64_t all;         /* every unit's bytes (room == all: every expert resident) */
  size_t n_warm;        /* order's first n_warm the warm set */
  const bool *live;     /* the units the router may pick (a pruned build's, experts_keep): borrowed, outliving the
                           membrane; NULL every unit */
  size_t n_live;        /* order's first n_live: the live units (every unit: layers * experts) */
  bool huge_pages;      /* the slots on 2 MiB pages (host_slots_create's: the NPU reads them, or ExpertsSetup
                           asked) - the caller's, past experts_plan */
} ExpertsPlan;

/*
experts_plan
  the units (unit = layer * experts + expert) planned for `order` (every unit, the most wanted first): budget 0 takes
  room as given; else budget is the build's whole, fixed's bytes, the stream's and 4 units' slack taken first. room at
  least a layer's experts, at most all; the warm set order's first that fit; the stream experts_stream_room's of it
  (every unit warm: 3 units); room and stream settled together over at most EXPERTS_PASSES. sizes are
  pool_unit_bytes at grain. live (NULL: every unit) the units the router may pick - a dead one never read, never
  counted: all, largest, a layer's floor (its most live units) and the stream's live units' alone, every live unit
  warm the whole build. false for no units, an order not of every unit, or a dead unit before a live one in it.
experts_stream_room
  the stream's room for a warm set (warm[unit]) of the live units (NULL: every unit): twice the most cold bytes of any
  layer (one layer held, the next read ahead), and never under a whole layer's.
experts_keep
  a pruned build's live units: each layer's keep most-picked (picks[unit] descending, ties to the lower expert -
  experts_order's per-layer rank, so its order's first layers * keep units are these) - the shared half of keep's
  contract (osmos/run/engine.h). false for no picks, or keep 0 or past experts.
*/
#define EXPERTS_PASSES 8
#define OSMOS_EXPERT_READERS 12 /* default NVMe O_DIRECT reader threads for streamed MoE experts */

bool experts_plan(const PoolUnit *units, uint32_t layers, uint32_t experts, const uint32_t *order, const bool *live,
                  uint64_t room, uint64_t budget, uint64_t fixed, uint64_t grain, ExpertsPlan *p);
uint64_t experts_stream_room(const PoolUnit *units, uint32_t layers, uint32_t experts, const bool *warm,
                             const bool *live, uint64_t grain);
bool experts_keep(uint32_t layers, uint32_t experts, const uint64_t *picks, uint32_t keep, bool *live);
/* every unit (layers * experts) in warm-set preference order: picks NULL interleaves expert r across layers;
   picks non-NULL ranks descending (per_layer: within each layer then interleaved; else globally across all units). */
uint32_t *experts_order(uint32_t layers, uint32_t experts, const uint64_t *picks, bool per_layer);
/* promotion callback for host-pinned pools (memcpy dst <- src) */
bool experts_host_copy(void *dst, const void *src, uint64_t bytes, void *ctx);
/* whole-membrane [layers][parts][experts] device-pointer table populated via membrane_ready; NULL on OOM/unready */
const void **experts_ready_tab(const Membrane *mem, uint32_t layers, uint32_t experts, uint32_t parts);

/* Tier 0 resident VRAM slabs for source-precision routed experts on discrete GPUs (owned by Experts) */
typedef struct DevExperts
{
  OsmosLedger *ledger;
  void **slabs;    /* [n_slabs] device VRAM slabs */
  uint32_t n_slabs;
  uint64_t bytes;  /* total VRAM bytes held across slabs */
  size_t n_units;  /* count of expert units placed in VRAM */
  size_t total_units; /* total expert units across all tiers */
} DevExperts;

void dev_experts_destroy(DevExperts *de);
/* Place highest-priority live units into discrete GPU Tier-0 VRAM slabs (up to budget_cap bytes, reserving
   vram_reserve bytes past ledger headroom). Populates de, vram_tab[layers * 3 * experts], and in_vram[layers * experts]. */
bool dev_experts_load_tier0(OsmosLedger *ledger, const PoolUnit *units, uint32_t layers, uint32_t experts,
                            const uint32_t *order, const bool *live, uint64_t budget_cap, uint64_t vram_reserve,
                            DevExperts *de, const void **vram_tab, bool *in_vram, char err[OSMOS_ERR]);

/* Resident GPU W4H32 slabs for --int4 MoE experts (owned by Experts, freed by experts_destroy) */
typedef struct W4a4Experts
{
  OsmosLedger *ledger;
  void **slabs;    /* [n_slabs] device slabs (one per MoE layer) */
  uint32_t n_slabs;
  uint64_t bytes;  /* total device bytes held across slabs */
} W4a4Experts;

void w4a4_experts_destroy(W4a4Experts *we);

/* the built store: its membrane and pinned host slots (Tier 1/2), Tier 0 VRAM slabs, or W4H32 GPU slabs */
typedef struct Experts
{
  Membrane *mem;
  struct HostSlots *slots, *stream;
  DevExperts dev;
  W4a4Experts w4;
} Experts;

/*
experts_create
  the plan built: its pool's and stream's host slots (room + 2 largest, stream_room + 2 largest) and a membrane over
  them, order's first n_warm read in (membrane_warm); readers, copy, copy_ctx and ahead_limit are membrane_create's.
  the slots counted in l (borrowed; NULL counts nothing). false with err, nothing held, on any refusal.
experts_destroy
  the membrane (its readers stopped), then its memory; a zeroed one nothing.
*/
bool experts_create(OsmosLedger *l, const PoolUnit *units, uint32_t layers, uint32_t experts, const uint32_t *order,
                    const ExpertsPlan *p, uint64_t grain, int readers, membrane_copy_fn copy, void *copy_ctx,
                    uint64_t ahead_limit, bool warm_now, Experts *out, char err[OSMOS_ERR]);
void experts_destroy(Experts *e);
float experts_resident_frac(const Experts *e, bool whole);

struct Gguf;
struct GpuBufs;
struct ExpertTensors;

/* open O_DIRECT fds for model's shards, build ExpertTensors units, plan & create the membrane, and populate the
   whole-resident device/host pointer tables + per-run h_ex scratch (shared by Hy4 and Mc5) */
typedef struct ExpertsSetup
{
  const struct Gguf *model;
  const struct ExpertTensors *tensors; /* [n_moe_layers] */
  uint32_t n_moe_layers, n_experts;
  uint64_t budget, fixed_bytes;
  int readers;
  OsmosLedger *ledger;
  struct GpuBufs *bufs;
  int **xfds;               /* out: [model->n_files] O_DIRECT fds */
  Experts *ex;              /* out */
  uint64_t *pinned_bytes;   /* out */
  bool *whole;              /* out */
  const void ***exp_tab;    /* out: device table when whole */
  const void ***h_tab;      /* out: host table when whole */
  const void *(**h_ex)[3];  /* out: [n_experts][3] scratch */
  const uint64_t *picks;    /* optional [n_moe_layers * n_experts] pick counts (NULL: default interleave) */
  bool picks_per_layer;     /* false: global rank across layers; true: per-layer interleaved */
  uint64_t vram_reserve;    /* optional extra VRAM headroom past FIT_HEADROOM for post-expert allocations (0: default) */
  bool huge_pages;          /* unified memory, every live expert resident: their slots on 2 MiB pages */
} ExpertsSetup;

bool experts_setup_tensors(const ExpertsSetup *s, char err[OSMOS_ERR]);
bool experts_setup_discrete(const ExpertsSetup *s, char err[OSMOS_ERR]);

/* Per-part geometry for one MoE layer's experts ([gate, up, down], or [up, down] when no_gate is true) */
typedef struct W4a4ExpertLayer
{
  uint32_t type[3];
  uint32_t rows[3];
  uint32_t cols[3];
  bool no_gate;
} W4a4ExpertLayer;

/* --int4's routed experts: stream-repack every live routed expert from disk directly into resident GPU W4H32 slabs
   (zero raw-expert RAM spike; temporary <= 64 MiB staging buffer freed before return). All of them or none: a model's
   maths never depend on the budget (--int4-dense, the caller's, keeps every expert in source precision instead).
   - Returns true with *used_w4a4 = true when every part passes w4a4_takes(), experts and k (top-k) are within
     w4a4_route's limits, and the slabs, their table and the staging fit the budget (or room when budget == 0).
     Populates out_w4, *exp_tab_dev (device [layers][3][experts] table), and optional *h_tab_out.
   - Returns false with err naming why otherwise, or on I/O, OOM, or GPU failure (nothing leaked). */
bool experts_try_w4a4(const PoolUnit *units, const W4a4ExpertLayer *layer_info, const bool *live, uint32_t layers,
                      uint32_t experts, uint32_t k, uint64_t room, uint64_t budget, uint64_t fixed_bytes, uint64_t post_bytes,
                      OsmosLedger *ledger, struct GpuBufs *bufs, void *stream, W4a4Experts *out_w4,
                      const void ***exp_tab_dev, const void ***h_tab_out, bool *used_w4a4, char err[OSMOS_ERR]);

/* Convenience wrapper over ExpertTensors[layers]: opens regular O_RDONLY fds, derives shapes & units, calls
   experts_try_w4a4(), and closes temporary fds before returning. */
bool experts_try_w4a4_tensors(const struct Gguf *model, const struct ExpertTensors *tensors, uint32_t layers,
                              uint32_t experts, uint32_t k, uint64_t room, uint64_t budget, uint64_t fixed_bytes,
                              uint64_t post_bytes, OsmosLedger *ledger, struct GpuBufs *bufs, void *stream,
                              W4a4Experts *out_w4, const void ***exp_tab_dev, const void ***h_tab_out,
                              bool *used_w4a4, char err[OSMOS_ERR]);

/*
experts_fit_now
  experts_plan's budget (bytes) for one build on this machine as it stands: fixed (what it has built) plus what l
  leaves (ledger_left_settled, less FIT_HEADROOM and FIT_SLACK for hipHostRegister page tables and RAM wobble); 1 (the
  smallest build) when nothing is left. a NULL l: the machine read as a ledger keeping FIT_RAM_FREE would. a
  forward's own sizing (a test's, a bench's); osmos-serve sizes the whole engine (fit_sized)
*/
uint64_t experts_fit_now(OsmosLedger *l, uint64_t fixed);
/* experts_fit_now with the host RAM it counts capped at ram_cap (UINT64_MAX: experts_fit_now) */
uint64_t experts_fit_now_ram(OsmosLedger *l, uint64_t fixed, uint64_t ram_cap);
/*
experts_fit_now_split
  a multi-GPU build's host-RAM shares under the fit-now budget: the machine's RAM (read once, before any stage pins)
  split by what each stage's experts spill past its own GPU's room (by its experts' bytes when none spill) -> ram_caps[n],
  each stage's experts_fit_now_ram cap. ls: the stages' ledgers; moe: their experts' bytes
*/
void experts_fit_now_split(OsmosLedger *const *ls, const uint64_t *moe, uint32_t n, uint64_t *ram_caps);
