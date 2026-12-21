/* osmos/mem/kv_pool_hip.h: device page-table allocation & incremental H2D upload for KvPool */
#include <hip/hip_runtime_api.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/run/gpu.h"

bool kv_seq_pages_alloc(KvSeqPages *s, OsmosLedger *l, uint32_t cap_pages)
{
  if (!s || !cap_pages)
    return false;
  memset(s, 0, sizeof *s);
  const size_t bytes = (size_t)cap_pages * sizeof(int32_t);
  /* Pin host page mirror so incremental H2D page-table uploads never stall on pageable staging */
  if (ledger_host_malloc(l, (void **)&s->h_pages, bytes, hipHostMallocDefault) == hipSuccess && s->h_pages)
    s->h_pinned = true;
  else if (!(s->h_pages = malloc(bytes)))
    return false;
  for (uint32_t i = 0; i < cap_pages; i++)
    s->h_pages[i] = -1;
  s->cap_pages = cap_pages;
  if (ledger_malloc(l, (void **)&s->d_pages, bytes) != hipSuccess)
  {
    kv_seq_pages_free(NULL, s, l);
    return false;
  }
  if (hipMemset(s->d_pages, 0xFF, bytes) != hipSuccess)
  {
    kv_seq_pages_free(NULL, s, l);
    return false;
  }
  return true;
}

void kv_seq_pages_free(KvPool *p, KvSeqPages *s, OsmosLedger *l)
{
  if (!s)
    return;
  if (s->d_pages)
    (void)ledger_free(l, s->d_pages), s->d_pages = NULL;
  if (p)
    kv_pool_release(p, s);
  if (s->h_pinned)
  {
    if (s->h_pages)
      (void)ledger_host_free(l, s->h_pages);
    s->h_pages = NULL, s->h_pinned = false, s->cap_pages = 0, s->n_pages = 0;
  }
  else
    kv_seq_pages_fini(NULL, s);
}

bool kv_pool_reserve_gpu(KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n, void *stream,
                         bool *kv_full, char err[OSMOS_ERR])
{
  if (kv_full)
    *kv_full = false;
  if (!n)
    return true;
  uint32_t stack_old[64];
  uint32_t *old = n <= 64 ? stack_old : malloc((size_t)n * sizeof *old);
  if (!old)
    return osmos_fail(err, "kv pool: out of memory (reservation snapshot)");
  if (!kv_pool_reserve_host(p, seqs, target_tokens, n, old, kv_full, err))
  {
    if (old != stack_old)
      free(old);
    return false;
  }
  bool ok = true, queued = false;
  for (uint32_t i = 0; i < n; i++)
    if (seqs[i]->n_pages > old[i] && !seqs[i]->d_pages)
    {
      ok = false;
      break;
    }
  for (uint32_t i = 0; ok && i < n; i++)
  {
    KvSeqPages *s = seqs[i];
    if (s->n_pages <= old[i])
      continue;
    const uint32_t added = s->n_pages - old[i];
    ok = hipMemcpyAsync(s->d_pages + old[i], s->h_pages + old[i], (size_t)added * sizeof(int32_t),
                        hipMemcpyHostToDevice, (hipStream_t)stream) == hipSuccess;
    queued = queued || ok;
  }
  if (!ok)
  {
    if (queued)
      (void)gpu_stream_drain(stream); /* ensure no in-flight H2D DMA reads h_pages before rollback mutates it */
    for (uint32_t i = 0; i < n; i++)
      kv_pool_trim_pages(p, seqs[i], old[i]);
    if (old != stack_old)
      free(old);
    return osmos_fail(err, "kv pool: failed to upload page table to GPU");
  }
  if (old != stack_old)
    free(old);
  return true;
}

bool kv_pool_reserve_one_gpu(KvPool *p, KvSeqPages *s, uint64_t target_tokens, void *stream, bool *kv_full,
                             char err[OSMOS_ERR])
{
  return kv_pool_reserve_gpu(p, &s, &target_tokens, 1, stream, kv_full, err);
}
