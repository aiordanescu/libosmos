/* LFM3 sequence lifecycle, reset, rollback, and reach (osmos/lfm3/forward.h) */
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/err_hip.h"

uint64_t lfm3_conv_bytes(const Lfm3Geometry *g) { return (uint64_t)(g->conv_taps - 1) * (uint64_t)g->n_embd * F; }
uint64_t lfm3_kv_row_bytes(const Lfm3Geometry *g) { return q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim)); }

Lfm3Seq *lfm3_seq_create(Lfm3Forward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "no forward"), NULL;
  Lfm3Seq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger;
  const Lfm3Geometry *g = &f->w->geo;
  const uint64_t conv = lfm3_conv_ring_bytes(g), row = lfm3_kv_row_bytes(g);
  const uint32_t max_pages = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, max_pages ? max_pages : 1u);
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    if (g->kind[l] == LFM3_CONV)
      ok = lfm3_alloc(&s->bufs, &s->conv[l], conv) && hipMemset(s->conv[l], 0, conv) == hipSuccess;
    else if (g->kind[l] == LFM3_SLIDING)
      ok = lfm3_alloc(&s->bufs, &s->kc[l], (uint64_t)f->ring * row) &&
           lfm3_alloc(&s->bufs, &s->vc[l], (uint64_t)f->ring * row);
  }
  ok = ok && df_rings_alloc(&s->bufs, f->ledger, f->df ? &f->df->geo : NULL, f->df_ring, s->dk, s->dv);
  if (!ok)
    return lfm3_seq_destroy(s), gpu_fail_alloc(f->ledger, err, "GPU memory refused (a sequence's state)"), NULL;
  return s;
}

void lfm3_seq_destroy(Lfm3Seq *s)
{
  if (!s)
    return;
  /* SCOPE.md: drain async stream (e.g., in-flight DFlash2 seed) AND background closer before freeing rings/pages */
  (void)lfm3_drain_st(s->f);
  lfm3_join_closer(s->f);
  kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  gpu_bufs_free(&s->bufs);
  free(s);
}

bool lfm3_seq_reset(Lfm3Seq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "no sequence");
  const bool drained = lfm3_drain_st(s->f);
  lfm3_join_closer(s->f);
  if (!drained)
  {
    s->broken = true;
    return osmos_fail(err, "a GPU call failed (before the sequence's reset)");
  }
  kv_pool_release(s->f->kv_pool, &s->kv);
  s->pos = 0, s->back = 0, s->prompt_end = 0, s->cur = 0, s->closed = 0, s->broken = false;
  s->stage = 0, s->step_n = 0;
  df_cursor_reset(&s->df, 0, ++s->f->df_gen);
  const Lfm3Geometry *g = &s->f->w->geo;
  const uint64_t conv = lfm3_conv_ring_bytes(g);
  bool ok = true;
  for (int l = 0; ok && l < g->n_layers; l++)
    if (g->kind[l] == LFM3_CONV)
      ok = osmos_hip(hipMemset(s->conv[l], 0, conv), err, LFM3_SEQ_RESET);
  s->broken = !ok;
  return ok;
}

int32_t lfm3_seq_position(const Lfm3Seq *s) { return s ? s->pos : -1; }
uint32_t lfm3_seq_pages(const Lfm3Seq *s) { return s ? s->kv.n_pages : 0; }
uint32_t lfm3_seq_stage(const Lfm3Seq *s) { return s ? s->stage : 0; }

bool lfm3_seq_prompt(Lfm3Seq *s, uint32_t end)
{
  if (!s || s->broken || end > s->f->max_ctx)
    return false;
  s->prompt_end = end;
  return true;
}

uint32_t lfm3_seq_reach(const Lfm3Seq *s)
{
  if (!s || s->broken)
    return 0;
  const int64_t past_close = (int64_t)s->pos - (int64_t)s->closed * LSA_WINDOW;
  uint32_t r = !s->f->lsa || past_close >= (int64_t)s->back ? s->back : (uint32_t)(past_close > 0 ? past_close : 0);
  if (s->stage)
  {
    const int64_t past_from = (int64_t)s->pos - (int64_t)s->f->stage[s->stage].from - 1;
    r = past_from < (int64_t)r ? (uint32_t)(past_from > 0 ? past_from : 0) : r;
  }
  return r;
}

bool lfm3_seq_rollback(Lfm3Seq *s, uint32_t n)
{
  if (!s)
    return false;
  lfm3_join_closer(s->f);
  if (s->broken || n > lfm3_seq_reach(s))
    return false;
  if (!n)
    return true;
  if (!lfm3_drain_st(s->f))
  {
    s->broken = true;
    return false;
  }
  const uint32_t ring = lfm3_conv_ring(&s->f->w->geo);
  s->pos -= (int32_t)n, s->back -= n, s->cur = (s->cur + ring - (n % ring)) % ring;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  df_cursor_rewind(&s->df, s->f->df_ring, s->pos, ++s->f->df_gen);
  return true;
}

void lfm3_seq_fail(Lfm3Seq *s)
{
  if (s)
    s->broken = true;
}
