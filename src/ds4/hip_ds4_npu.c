/* the NPU beside the GPU in a prompt step's routed experts (forward.h's npu: ForwardOptions'; npu.h). a layer whose
   gate and up share a format the NPU has a kernel for, or whose down has one, statically assigns npu_owns_expert(e, E,
   share) experts to the NPU (all their full 128-token parts and any partial < 128 tail parts), independent of chunk
   size, batch size, and prefix reuse. Full parts write directly into ga / upr / ye; partial tails write into registered
   tail staging slots and copy only their valid rows via npu_copy_tail. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/mem/npu_chunk.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

#define DS4_NPU_MAX_BATCH 192u
#define DS4_NPU_MAX_TAILS 64u

static void npu_free(Forward *f)
{
  npu_close(f->npu), f->npu = NULL;
  if (f->npu_packed)
    hipEventDestroy(f->npu_packed), f->npu_packed = NULL;
  if (f->npu_gpu_done)
    hipEventDestroy(f->npu_gpu_done), f->npu_gpu_done = NULL;
  if (f->npu_resumed)
    hipEventDestroy(f->npu_resumed), f->npu_resumed = NULL;
  if (f->npu_tok)
    ledger_host_free(f->ledger, f->npu_tok);
  if (f->npu_tails)
    ledger_host_free(f->ledger, f->npu_tails);
  if (f->npu_tail_c0)
    ledger_free(f->ledger, f->npu_tail_c0);
  if (f->npu_tail_c1)
    ledger_free(f->ledger, f->npu_tail_c1);
  f->npu_tok = NULL, f->npu_tails = NULL, f->npu_tail_c0 = f->npu_tail_c1 = NULL;
  free(f->npu_row), free(f->npu_valid), free(f->npu_s0);
  f->npu_row = f->npu_valid = f->npu_s0 = NULL, f->npu_gidx = NULL;
  free(f->npu_wg), free(f->npu_wu), f->npu_wg = f->npu_wu = NULL;
  free(f->npu_c0), free(f->npu_c1), f->npu_c0 = f->npu_c1 = NULL;
  f->npu_max = f->npu_cap = f->npu_tail_cap = f->npu_pack0 = 0;
}

void fwd_npu_destroy(Forward *f) { npu_free(f); }

bool fwd_npu_make(Forward *f, const char *dir, float share, char *err)
{
  const Geometry *g = f->g;
  if (!dir || !(share > 0.0f && share < 1.0f))
    return osmos_fail(err, "the NPU: a directory and a share in (0, 1)");
  /* the kernels' shapes: 2304 = 3 passes x 32 cores x NPU_GATE_UP_ROWS, 5120 = 10 x 32 x NPU_DOWN_ROWS */
  if (g->n_embd % (NPU_CORES * NPU_DOWN_ROWS) || g->expert_ff % (NPU_CORES * NPU_GATE_UP_ROWS) || g->n_embd != 5120 ||
      g->expert_ff != 2304 || g->n_experts > OPS_MAX_EXPERTS)
    return osmos_fail(err, "the NPU: the kernels are DeepSeek's (5120 -> 2304 -> 5120)");
  const uint32_t E = (uint32_t)g->n_experts;
  const uint32_t e_npu = npu_expert_count(E, share);
  if (!e_npu)
    return osmos_fail(err, "the NPU: share too small for any expert");
  npu_free(f);
  const uint64_t pairs = (uint64_t)f->max_tokens * (uint64_t)g->n_used;
  /* worst-case total parts per layer if 100% of pairs hit NPU-owned experts: at most e_npu + pairs / NPU_TOKENS */
  const uint32_t cap = e_npu + (uint32_t)(pairs / NPU_TOKENS) + 1;
  /* size per-chunk capacity with 2x skew headroom + e_npu partial tails so layers never spill to chunk 1 */
  uint32_t max = (uint32_t)(share * (double)pairs / NPU_TOKENS) * 2u + e_npu + 16u;
  if (max < 32u)
    max = 32u;
  if (max > DS4_NPU_MAX_BATCH)
    max = DS4_NPU_MAX_BATCH;
  if (max > cap)
    max = cap;
  uint32_t tail_cap = e_npu < DS4_NPU_MAX_TAILS ? e_npu : DS4_NPU_MAX_TAILS;
  if (tail_cap > max)
    tail_cap = max;
  const uint64_t tail_c0_bytes = (uint64_t)tail_cap * NPU_TOKENS * (uint64_t)g->n_embd * sizeof(float);
  const uint64_t tail_c1_bytes = (uint64_t)tail_cap * NPU_TOKENS * (uint64_t)g->expert_ff * sizeof(float);
  const unsigned mapped = hipHostMallocMapped | hipHostMallocCoherent;
  if (ledger_malloc(f->ledger, (void **)&f->npu_tail_c0, tail_c0_bytes) != hipSuccess ||
      ledger_malloc(f->ledger, (void **)&f->npu_tail_c1, tail_c1_bytes) != hipSuccess ||
      ledger_host_malloc(f->ledger, (void **)&f->npu_tok, (size_t)max * NPU_TOKENS * 4, mapped) != hipSuccess ||
      ledger_host_malloc(f->ledger, (void **)&f->npu_tails, (size_t)tail_cap * sizeof *f->npu_tails, mapped) !=
          hipSuccess ||
      !(f->npu_row = malloc(cap * sizeof *f->npu_row)) || !(f->npu_valid = malloc(cap * sizeof *f->npu_valid)) ||
      !(f->npu_s0 = malloc(cap * sizeof *f->npu_s0)) || !(f->npu_wg = malloc(cap * sizeof *f->npu_wg)) ||
      !(f->npu_wu = malloc(cap * sizeof *f->npu_wu)) || !(f->npu_c0 = malloc(max * sizeof *f->npu_c0)) ||
      !(f->npu_c1 = malloc(max * sizeof *f->npu_c1)) ||
      hipEventCreateWithFlags(&f->npu_packed, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->npu_gpu_done, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->npu_resumed, hipEventDisableTiming) != hipSuccess)
  {
    npu_free(f);
    return osmos_fail(err, "the NPU: out of memory");
  }
  char nerr[OSMOS_ERR] = "";
  void *hb = host_slots_base(f->hs), *sb = host_slots_base(f->hs_stream);
  if (!(f->npu = npu_open(f->ledger, dir, g->n_embd, g->expert_ff, max, nerr)) ||
      /* the cache's pages and the stream's: every expert a step holds (npu_run refuses one outside them) */
      !npu_region(f->npu, hb, host_slots_bytes(f->hs), nerr) ||
      !npu_region(f->npu, sb, host_slots_bytes(f->hs_stream), nerr) ||
      /* where its rows go: the step's gate, up and down outputs + tail staging slots */
      !npu_device(f->npu, f->b.ga, pairs * g->expert_ff * sizeof(float), nerr) ||
      !npu_device(f->npu, f->b.upr, pairs * g->expert_ff * sizeof(float), nerr) ||
      !npu_device(f->npu, f->b.ye, pairs * g->n_embd * sizeof(float), nerr) ||
      !npu_device(f->npu, f->npu_tail_c0, tail_c0_bytes, nerr) ||
      !npu_device(f->npu, f->npu_tail_c1, tail_c1_bytes, nerr))
  {
    npu_free(f);
    return osmos_fail(err, "%s", nerr);
  }
  f->npu_share = share, f->npu_max = max, f->npu_cap = cap, f->npu_tail_cap = tail_cap;
  return true;
}

/* what the NPU takes of layer l: bit 0 its gate and up, bit 1 its down. Always active during prompt reads
   (f->reading, at ANY chunk size for 100% split/batch invariance) and on large non-lane steps (pairs >= E) */
uint32_t fwd_npu_layer(const Forward *f, int l, uint32_t pairs)
{
  if (!f->npu || (!f->reading && pairs < (uint32_t)f->g->n_experts))
    return 0;
  const LayerWeights *L = &f->w->layer[l];
  return (uint32_t)(L->exp_gate->type == L->exp_up->type && npu_has(f->npu, NPU_GATE_UP, L->exp_gate->type)) |
         (uint32_t)npu_has(f->npu, NPU_DOWN, L->exp_down->type) << 1;
}

/* static deterministic expert assignment: every active expert satisfying npu_owns_expert(e, E, share) sends ALL of its
   tokens to the NPU in ceil(cnt / NPU_TOKENS) parts; non-NPU experts stay 100% on the GPU */
uint32_t fwd_npu_pick(const Forward *f, const uint32_t *expert, const int32_t *cnt, uint32_t nd, uint32_t *nq)
{
  const uint32_t E = (uint32_t)f->g->n_experts;
  uint32_t got = 0;
  for (uint32_t j = 0; j < nd; j++)
  {
    if (cnt[j] > 0 && npu_owns_expert(expert[j], E, f->npu_share))
    {
      nq[j] = ((uint32_t)cnt[j] + NPU_TOKENS - 1) / NPU_TOKENS;
      got += nq[j];
    }
    else
      nq[j] = 0;
  }
  return got;
}

/* how many parts starting at `off` fit into one NPU launch chunk (bounded by npu_max and npu_tail_cap) */
static uint32_t ds4_chunk_len(const Forward *f, uint32_t off, uint32_t parts)
{
  return npu_chunk_from_valid(f->npu_valid, off, parts, f->npu_max, f->npu_tail_cap);
}

static bool pack_chunk(Forward *f, NpuKind kind, uint32_t off, uint32_t n)
{
  const bool gu = kind == NPU_GATE_UP;
  for (uint32_t p = 0; p < n; p++)
  {
    const uint32_t idx = off + p;
    const uint32_t valid = f->npu_valid[idx], r0 = f->npu_row[idx], s0 = f->npu_s0[idx];
    for (uint32_t t = 0; t < NPU_TOKENS; t++)
      f->npu_tok[p * NPU_TOKENS + t] = t < valid ? (gu ? f->npu_gidx[s0 + t] : (int32_t)(r0 + t)) : -1;
  }
  return npu_pack_a(gu ? f->b.xf : f->b.hh, gu ? f->g->n_embd : f->g->expert_ff, f->npu_tok, n, npu_a(f->npu), NULL) &&
         hipEventRecord(f->npu_packed, NULL) == hipSuccess;
}

/* record all `parts` descriptors and queue packing for chunk 0 before GPU group() launches */
bool fwd_npu_pack(Forward *f, NpuKind kind, uint32_t parts, const uint32_t *nq, const int32_t *cnt, uint32_t nd,
                  const uint32_t *base, const uint32_t *slot0, const int32_t *gidx, const void *const *w0,
                  const void *const *w1)
{
  if (parts > f->npu_cap)
    return false;
  uint32_t p = 0;
  for (uint32_t j = 0; j < nd; j++)
    for (uint32_t q = 0; q < nq[j]; q++, p++)
    {
      const uint32_t left = (uint32_t)cnt[j] - q * NPU_TOKENS;
      f->npu_row[p] = base[j] + q * NPU_TOKENS;
      f->npu_s0[p] = slot0[j] + q * NPU_TOKENS;
      f->npu_valid[p] = left < NPU_TOKENS ? left : NPU_TOKENS;
      f->npu_wg[p] = w0[j], f->npu_wu[p] = w1 ? w1[j] : NULL;
    }
  if (p != parts)
    return false;
  f->npu_gidx = gidx;
  const uint32_t n0 = ds4_chunk_len(f, 0, parts);
  f->npu_pack0 = n0;
  return n0 > 0 && pack_chunk(f, kind, 0, n0);
}

/* launch the NPU over all chunks (chunk 0 already packed and overlapping GPU group() launches), staging partial tails
   through npu_tail_c0/c1 + npu_copy_tail */
bool fwd_npu_run(Forward *f, NpuKind kind, int l, uint32_t parts, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  const bool gu = kind == NPU_GATE_UP;
  const uint32_t qt = gu ? L->exp_gate->type : L->exp_down->type;
  const uint32_t cols = gu ? g->expert_ff : g->n_embd;
  const QTypeInfo *qi = qtype_info(qt);
  char nerr[OSMOS_ERR] = "";
  if (f->npu_timed)
    f->npu_timed = false;
  if (!qi || hipEventRecord(f->npu_gpu_done, NULL) != hipSuccess)
    return osmos_fail(err, "the NPU's packing failed");
  const uint64_t w_bytes = (uint64_t)g->expert_ff * g->n_embd / qi->values * qi->bytes; /* either matrix: D x FF */
  const bool ahead = hipEventQuery(f->npu_gpu_done) == hipErrorNotReady;
  for (uint32_t off = 0; off < parts;)
  {
    const uint32_t chunk = off == 0 ? f->npu_pack0 : ds4_chunk_len(f, off, parts);
    if (!chunk)
      return osmos_fail(err, "the NPU: empty chunk");
    if (off > 0 && !pack_chunk(f, kind, off, chunk))
      return osmos_fail(err, "the NPU's chunk packing failed");
    if (!gpu_event_wait(f->npu_packed, false))
      return osmos_fail(err, "the NPU's packing failed");
    uint32_t n_tails = 0;
    for (uint32_t p = 0; p < chunk; p++)
    {
      const uint32_t idx = off + p;
      const uint32_t valid = f->npu_valid[idx];
      float *dst0 = gu ? f->b.ga + (uint64_t)f->npu_row[idx] * g->expert_ff
                       : f->b.ye + (uint64_t)f->npu_row[idx] * g->n_embd;
      float *dst1 = gu ? f->b.upr + (uint64_t)f->npu_row[idx] * g->expert_ff : NULL;
      npu_stage_output(gu, valid, cols, dst0, dst1, f->npu_tail_c0, f->npu_tail_c1, f->npu_tails, &n_tails,
                       &f->npu_c0[p], &f->npu_c1[p]);
    }
    if (!npu_run(f->npu, kind, qt, chunk, f->npu_wg + off, f->npu_wu + off, w_bytes, f->npu_c0, f->npu_c1, nerr))
      return osmos_fail(err, "%s", nerr);
    if (n_tails && !npu_copy_tail(f->npu_tails, n_tails, cols, NULL))
      return osmos_fail(err, "the NPU's tail copy failed");
    off += chunk;
    if (off < parts && n_tails)
    {
      /* ensure tail staging buffers are copied before the next chunk overwrites them */
      if (hipEventRecord(f->npu_packed, NULL) != hipSuccess || !gpu_event_wait(f->npu_packed, false))
        return osmos_fail(err, "the NPU's tail sync failed");
    }
  }
  f->npu_gpu_ahead_ms += ahead && hipEventQuery(f->npu_gpu_done) == hipErrorNotReady;
  if (hipEventRecord(f->npu_resumed, NULL) != hipSuccess)
    return osmos_fail(err, "the NPU's resume event");
  f->npu_timed = true;
  return true;
}

void forward_npu_stats(const Forward *f, uint64_t *calls, uint64_t *parts, double *wait_us, double *gpu_idle_ms,
                       uint64_t *gpu_outlasted)
{
  const NpuStats st = npu_stats(f ? f->npu : NULL);
  *calls = st.calls, *parts = st.parts, *wait_us = st.wait_us;
  *gpu_idle_ms = f ? f->npu_idle_ms : 0, *gpu_outlasted = f ? (uint64_t)f->npu_gpu_ahead_ms : 0;
}
