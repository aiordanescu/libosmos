#ifndef OSMOS_GPU_MGPU_H
#define OSMOS_GPU_MGPU_H

/* shared multi-GPU pipeline helpers (src/mem/hip_mgpu.c): uniform device-switching stream drain
   (always switches hipSetDevice for stage 0 too, safe when entered from a secondary GPU) and
   extra-stage memory reporting across DS4, Q4X, and M5 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/mem/ledger.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MgpuStageStream
{
  int device_id;
  void *st0; /* primary stream (NULL for default stream, or stage non-blocking stream) */
  void *st1; /* optional side stream (s2 for DS4/Q4X; NULL if none) */
} MgpuStageStream;

/* drain st0 and optional st1 on EVERY stage d = 0..n_stages-1, switching hipSetDevice(stages[d].device_id)
   when n_stages > 1 and unconditionally restoring stages[0].device_id on exit */
bool mgpu_drain_all(const MgpuStageStream *stages, uint32_t n_stages);

typedef struct MgpuStageMem
{
  int device_id;
  int layer_lo, layer_hi;
  const OsmosLedger *ledger;
} MgpuStageMem;

/* aggregate secondary-stage memory (stages[1..n_stages-1]) and format "%u GPUs [dev:Llo..hi (%.1f GiB), ...]" */
void mgpu_extra_mem(const MgpuStageMem *stages, uint32_t n_stages, uint64_t *vram, uint64_t *ram, uint64_t *held,
                    char *note, size_t note_cap);

#ifdef __cplusplus
}
#endif

#endif
