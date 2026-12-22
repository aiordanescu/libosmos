/* osmos/gpu/mgpu.h: shared multi-GPU stream drain and memory accounting */
#include <stdio.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/mgpu.h"
#include "osmos/run/gpu.h"

bool mgpu_drain_all(const MgpuStageStream *stages, uint32_t n_stages)
{
  if (!stages || !n_stages)
    return true;
  bool ok = true;
  if (n_stages == 1u)
  {
    if (!gpu_stream_drain(stages[0].st0))
      ok = false;
    if (stages[0].st1 && !gpu_stream_drain(stages[0].st1))
      ok = false;
    return ok;
  }
  for (uint32_t d = 0; d < n_stages; d++)
  {
    if (hipSetDevice(stages[d].device_id) != hipSuccess)
    {
      ok = false;
      continue;
    }
    if (!gpu_stream_drain(stages[d].st0))
      ok = false;
    if (stages[d].st1 && !gpu_stream_drain(stages[d].st1))
      ok = false;
  }
  (void)hipSetDevice(stages[0].device_id);
  return ok;
}

void mgpu_extra_mem(const MgpuStageMem *stages, uint32_t n_stages, uint64_t *vram, uint64_t *ram, uint64_t *held,
                    char *note, size_t note_cap)
{
  uint64_t ev = 0, er = 0, eh = 0;
  if (stages && n_stages > 1u)
  {
    for (uint32_t d = 1; d < n_stages; d++)
    {
      const OsmosLedger *l = stages[d].ledger;
      if (!l)
        continue;
      eh += ledger_taken(l);
      if (ledger_is_discrete(l))
        ev += ledger_vram_taken(l), er += ledger_ram_taken(l);
    }
    if (note && note_cap)
    {
      int off = snprintf(note, note_cap, "%u GPUs [", n_stages);
      for (uint32_t d = 0; d < n_stages && off > 0 && (size_t)off < note_cap; d++)
      {
        const double gb = stages[d].ledger ? (double)ledger_vram_taken(stages[d].ledger) / (double)(1ull << 30) : 0.0;
        off += snprintf(note + off, note_cap - (size_t)off, "%s%d:L%d..%d (%.1f GiB)", d ? ", " : "",
                        stages[d].device_id, stages[d].layer_lo, stages[d].layer_hi - 1, gb);
      }
      if (off > 0 && (size_t)off + 1u < note_cap)
        note[off] = ']', note[off + 1] = '\0';
    }
  }
  else if (note && note_cap)
    note[0] = '\0';
  if (vram)
    *vram = ev;
  if (ram)
    *ram = er;
  if (held)
    *held = eh;
}
