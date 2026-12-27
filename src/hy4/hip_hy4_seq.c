/* a hy4 sequence lifecycle (osmos/hy4/forward.h): contiguous GPU state slabs, embedded 16-int token ring,
   stream-drained destroy/reset/rollback, and draft readiness */
#include <stdlib.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/run/gpu.h"

uint64_t hy4_seq_vram_bytes(const Hy4Forward *f)
{
  if (!f)
    return 0;
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t sw_each = gpu_arena_align((uint64_t)f->ring * row);
  const uint64_t sp_each = gpu_arena_align((uint64_t)f->kring * (uint64_t)g->ix_dim * F);
  uint64_t n_sw = 0, n_sp = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (g->sliding[l])
      n_sw++;
    else
      n_sp++;
  uint64_t b = (n_sp ? kv_pages_for(f->max_ctx, KV_PAGE_TOKENS) * 4ull : 0ull) + n_sw * sw_each + n_sp * sp_each;
  if (f->dfly)
  {
    const uint64_t top = (uint64_t)(g->ix_topk / g->ix_pool);
    b += gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * top * 4) +
         gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * 4) +
         gpu_arena_align((uint64_t)HY4_DFLY_KEEP * (uint64_t)g->n_embd * F);
  }
  return b + 4u * GPU_BUFS_PAD;
}

Hy4Seq *hy4_seq_create(Hy4Forward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "no forward"), NULL;
  Hy4Seq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger;
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t sw_each = gpu_arena_align((uint64_t)f->ring * row);
  const uint64_t sp_each = gpu_arena_align((uint64_t)f->kring * (uint64_t)g->ix_dim * F);
  uint64_t n_sw = 0, n_sp = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (g->sliding[l])
      n_sw++;
    else
      n_sp++;

  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, kv_pages_for(f->max_ctx, KV_PAGE_TOKENS));
  if (ok && n_sw)
    ok = hy4_alloc(&s->bufs, &s->sw_slab, n_sw * sw_each);
  if (ok && n_sp)
    ok = hy4_alloc(&s->bufs, &s->sp_slab, n_sp * sp_each);
  if (ok)
  {
    uint64_t isw = 0, isp = 0;
    for (int l = f->layer_lo; l < f->layer_hi; l++)
      if (g->sliding[l])
        s->cache[l] = s->sw_slab + (isw++) * sw_each;
      else
        s->keys[l] = (float *)(s->sp_slab + (isp++) * sp_each);
  }
  /* Allocate DFly2 snapshots on stage 0 ONLY when stage 0 holds DFly2 (single-GPU) */
  if (ok && f->dfly)
  {
    const uint64_t top = (uint64_t)(g->ix_topk / g->ix_pool);
    const uint64_t b_sel = gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * top * 4);
    const uint64_t b_dn = gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * 4);
    const uint64_t b_hid = gpu_arena_align((uint64_t)HY4_DFLY_KEEP * (uint64_t)g->n_embd * F);
    ok = hy4_alloc(&s->bufs, &s->df_slab, b_sel + b_dn + b_hid);
    if (ok)
      s->dsel = (int32_t *)s->df_slab, s->dn = (int32_t *)(s->df_slab + b_sel),
      s->dhid = (float *)(s->df_slab + b_sel + b_dn);
  }
  if (!ok)
    return hy4_seq_destroy(s), gpu_fail_alloc(f->ledger, err, "GPU memory refused (a sequence's state)"), NULL;
  if (!hy4_mgpu_seq_create(f, s, err))
    return hy4_seq_destroy(s), NULL;
  return s;
}

void hy4_seq_destroy(Hy4Seq *s)
{
  if (!s)
    return;
  if (s->f)
  {
    (void)hy4_mgpu_drain_all(s->f);
    hy4_mgpu_seq_destroy(s);
    kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  }
  gpu_bufs_free(&s->bufs);
  free(s);
}

int32_t hy4_seq_position(const Hy4Seq *s) { return s ? s->pos : -1; }
bool hy4_seq_broken(const Hy4Seq *s) { return !s || s->broken; }
uint32_t hy4_seq_pages(const Hy4Seq *s) { return s ? s->kv.n_pages : 0; }

bool hy4_seq_prompt(Hy4Seq *s, uint32_t end)
{
  if (!s || s->broken || end > s->f->max_ctx)
    return false;
  s->prompt_end = end;
  return true;
}

uint32_t hy4_seq_reach(const Hy4Seq *s) { return s && !s->broken ? s->back : 0; }

bool hy4_seq_rollback(Hy4Seq *s, uint32_t n)
{
  if (!s || s->broken || n > s->back)
    return false;
  if (n && !hy4_mgpu_drain_all(s->f))
    return s->broken = true, false;
  s->pos -= (int32_t)n, s->back -= n;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
  return true;
}

void hy4_seq_fail(Hy4Seq *s)
{
  if (s)
    s->broken = true;
}

bool hy4_seq_reset(Hy4Seq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "no sequence");
  if (!hy4_mgpu_drain_all(s->f))
  {
    s->broken = true;
    return osmos_fail(err, "a GPU call failed (before sequence reset)");
  }
  kv_pool_release(s->f->kv_pool, &s->kv);
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d])
      s->stage_seq[d]->kv_synced = 0;
  s->pos = 0, s->back = 0, s->prompt_end = 0, s->broken = false;
  s->dkeep = 0;
  return true;
}

bool hy4_seq_draft_ready(const Hy4Seq *s)
{
  const Hy4Forward *df = s ? hy4_dfly_stage(s->f) : NULL;
  if (!s || !df || !df->dfly || s->broken || s->pos < 1 || !s->dkeep)
    return false;
  const int32_t i = s->pos - 1 - s->dpos0;
  if (i < 0 || i >= (int32_t)s->dkeep || !s->dhid_ok[i])
    return false;
  return (uint64_t)s->pos + 2 <= s->f->max_ctx;
}
