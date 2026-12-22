/* Shared NPU MoE tail-staging lifecycle and chunk runner (osmos/mem/npu_moe.h) */
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/err.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/npu_moe.h"
#include "osmos/run/gpu.h"

void npu_moe_tail_free(NpuMoeTail *t, OsmosLedger *l)
{
  if (!t)
    return;
  if (t->tails)
    (void)ledger_host_free(l, t->tails);
  if (t->tail_c0)
    (void)ledger_free(l, t->tail_c0);
  if (t->tail_c1)
    (void)ledger_free(l, t->tail_c1);
  free(t->c0), free(t->c1);
  memset(t, 0, sizeof *t);
}

bool npu_moe_tail_alloc(NpuMoeTail *t, OsmosLedger *l, uint32_t max_batch, uint32_t tail_cap, uint32_t d, uint32_t ff,
                        char err[OSMOS_ERR])
{
  if (!t || !max_batch || !tail_cap || !d || !ff)
    return osmos_fail(err, "the NPU: invalid tail staging dimensions");
  memset(t, 0, sizeof *t);
  const uint64_t c0_bytes = (uint64_t)tail_cap * NPU_TOKENS * (uint64_t)d * sizeof(float);
  const uint64_t c1_bytes = (uint64_t)tail_cap * NPU_TOKENS * (uint64_t)ff * sizeof(float);
  const size_t tails_bytes = (size_t)tail_cap * sizeof *t->tails;
  const unsigned mapped = hipHostMallocMapped | hipHostMallocCoherent;
  if (ledger_malloc(l, (void **)&t->tail_c0, c0_bytes) != hipSuccess ||
      ledger_malloc(l, (void **)&t->tail_c1, c1_bytes) != hipSuccess ||
      ledger_host_malloc(l, (void **)&t->tails, tails_bytes, mapped) != hipSuccess ||
      !(t->c0 = malloc((size_t)max_batch * sizeof *t->c0)) ||
      !(t->c1 = malloc((size_t)max_batch * sizeof *t->c1)))
  {
    npu_moe_tail_free(t, l);
    return osmos_fail(err, "the NPU: out of memory");
  }
  t->max_batch = max_batch;
  t->tail_cap = tail_cap;
  t->bytes = c0_bytes + c1_bytes + (uint64_t)tails_bytes;
  return true;
}

bool npu_moe_tail_register(const NpuMoeTail *t, Npu *npu, uint32_t d, uint32_t ff, char err[OSMOS_ERR])
{
  if (!t || !npu || !t->tail_cap)
    return osmos_fail(err, "the NPU: uninitialized tail staging");
  const uint64_t c0_bytes = (uint64_t)t->tail_cap * NPU_TOKENS * (uint64_t)d * sizeof(float);
  const uint64_t c1_bytes = (uint64_t)t->tail_cap * NPU_TOKENS * (uint64_t)ff * sizeof(float);
  char nerr[OSMOS_ERR] = "";
  if (!npu_device(npu, t->tail_c0, c0_bytes, nerr) || !npu_device(npu, t->tail_c1, c1_bytes, nerr))
    return osmos_fail(err, "%s", nerr[0] ? nerr : "the NPU: tail staging registration failed");
  return true;
}

bool npu_moe_run_staged(Npu *npu, const NpuMoeTail *t, NpuKind kind, uint32_t qtype, uint32_t chunk, uint32_t cols,
                        uint64_t w_bytes, const void *const *w0, const void *const *w1, uint32_t n_tails,
                        void *copy_stream, void *sync_ev, bool sync_after, char err[OSMOS_ERR])
{
  char nerr[OSMOS_ERR] = "";
  if (!npu_run(npu, kind, qtype, chunk, w0, w1, w_bytes, t->c0, t->c1, nerr))
    return osmos_fail(err, "%s", nerr[0] ? nerr : "the NPU run failed");
  if (n_tails)
  {
    if (!npu_copy_tail(t->tails, n_tails, cols, copy_stream))
      return osmos_fail(err, "the NPU's tail copy failed");
    if (sync_after && !gpu_stream_wait(sync_ev, copy_stream, false))
      return osmos_fail(err, "the NPU's tail sync failed");
  }
  return true;
}
