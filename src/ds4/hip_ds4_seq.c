/* DeepSeek-V4.1 sequence lifecycle (forward.h: seq_create, seq_destroy, seq_reset, seq_prompt, seq_reach,
   seq_rollback, seq_position, seq_pages, seq_draft_ready) */
#include <stdlib.h>
#include <string.h>

#include "ds4_draft_impl.h"
#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/run/gpu.h"

void fwd_scrub_taps(Forward *f, const Seq *s, int32_t from_pos)
{
  if (!f || !s)
    return;
  for (uint32_t i = 0; i < f->tap_n; i++)
    if (f->tap_bs[i] == s && (from_pos < 0 || f->tap_pos[i] >= from_pos))
      f->tap_bs[i] = NULL;
}

static void drain_for_seq(Forward *f, bool only_if_seeded)
{
  if (!f)
    return;
  if (only_if_seeded && (!f->drafter || !f->drafter->seed_inflight))
    return;
  (void)ds4_mgpu_drain_all(f);
  drafter_note_settled(f->drafter);
}

Seq *seq_create(Forward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  Seq *s = f ? calloc(1, sizeof *s) : NULL;
  if (!s)
    return osmos_fail(err, "no forward, or out of memory"), NULL;
  s->f = f, s->root_seq = s, s->stage_seq[0] = s, s->bufs.ledger = f->ledger;
  const Geometry *g = f->g;
  const uint64_t F = sizeof(float), hd = (uint64_t)g->head_dim;
  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, kv_pages_for(f->max_ctx, KV_PAGE_TOKENS)) &&
            (!f->drafter ||
             fwd_alloc(&s->bufs, &s->dring, (uint64_t)DRAFTER_BLOCKS * g->window * kv_row_bytes(KV_FP8, (uint32_t)hd)));
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
  {
    ok = fwd_alloc(&s->bufs, &s->ring[l], f->slots * kv_row_bytes(KV_FP8, (uint32_t)hd));
    if (ok && g->kv_source[l] && g->compress[l] >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, g->compress[l]);
      ok = fwd_alloc(&s->bufs, &s->pend_kvc[l], pend * hd * F) && fwd_alloc(&s->bufs, &s->pend_sc[l], pend * hd * F);
    }
  }
  for (int l = f->n_layers; ok && l < f->n_rings; l++)
    ok = fwd_alloc(&s->bufs, &s->ring[l], f->slots * kv_row_bytes(KV_FP8, (uint32_t)hd));
  if (ok && f->n_stages > 1u && !ds4_mgpu_seq_create(f, s, err))
    return seq_destroy(s), NULL;
  if (!ok)
  {
    seq_destroy(s);
    return osmos_fail(err, "a GPU allocation refused"), NULL;
  }
  return s;
}

void seq_destroy(Seq *s)
{
  if (!s)
    return;
  if (s->f)
  {
    drain_for_seq(s->f, false);
    fwd_scrub_taps(s->f, s, -1);
    if (s->f->ckv_f_seq == s)
      s->f->ckv_f_seq = NULL, s->f->ckv_f_src = -1, s->f->ckv_f_valid = 0;
    ds4_mgpu_seq_destroy(s);
    kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  }
  gpu_bufs_free(&s->bufs);
  free(s);
}

void fwd_seq_reset(Seq *s)
{
  if (s->f)
  {
    drain_for_seq(s->f, false);
    fwd_scrub_taps(s->f, s, -1);
    if (s->f->ckv_f_seq == s)
      s->f->ckv_f_seq = NULL, s->f->ckv_f_src = -1, s->f->ckv_f_valid = 0;
    kv_pool_release(s->f->kv_pool, &s->kv);
    for (uint32_t d = 1; d < s->f->n_stages; d++)
      if (s->stage_seq[d])
        s->stage_seq[d]->kv_synced = 0;
  }
  s->pos = 0, s->prompt_end = 0, s->staged = 0, s->dec_from = 0, s->n_last = 0, s->hi = 0, s->broken = false;
  s->dlo = 0, s->dhi = 0, s->dseeded = false;
  memset(s->last, 0, sizeof s->last);
}

bool seq_reset(Seq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "no sequence");
  fwd_seq_reset(s);
  return true;
}

int32_t seq_position(const Seq *s) { return s ? s->pos : 0; }
uint32_t seq_pages(const Seq *s) { return s ? s->kv.n_pages : 0; }

bool seq_draft_ready(const Seq *s)
{
  if (!s || !s->dring || !s->dseeded)
    return false;
  const int32_t need_lo = s->pos > (int32_t)s->f->g->window ? s->pos - (int32_t)s->f->g->window : 0;
  return s->dlo <= need_lo && s->dhi >= s->pos;
}

bool seq_prompt(Seq *s, uint32_t end)
{
  if (!s || end > s->f->max_ctx || (int64_t)end < s->prompt_end)
    return false;
  s->prompt_end = (int32_t)end;
  return true;
}

uint32_t seq_reach(const Seq *s)
{
  if (!s)
    return 0;
  const int64_t past = (int64_t)s->pos - (int64_t)s->prompt_end, left = SEQ_MAX_BACK - ((int64_t)s->hi - s->pos);
  int64_t r = left < s->n_last ? left : s->n_last;
  r = past < r ? past : r;
  return r > 0 ? (uint32_t)r : 0;
}

bool seq_rollback(Seq *s, uint32_t n)
{
  if (!s || s->broken || n > seq_reach(s))
    return false;
  drain_for_seq(s->f, true);
  const int cap = ENGRAM_MAX_NGRAM + SEQ_MAX_BACK;
  memmove(s->last, s->last + n, (size_t)(cap - (int)n) * sizeof *s->last);
  s->n_last -= (int)n, s->pos -= (int32_t)n;
  fwd_scrub_taps(s->f, s, s->pos);
  if (s->dhi > s->pos)
    s->dhi = s->pos;
  const int32_t need_lo = s->pos > (int32_t)s->f->g->window ? s->pos - (int32_t)s->f->g->window : 0;
  if (s->dhi <= s->dlo)
    s->dlo = s->dhi = 0, s->dseeded = false;
  else
    s->dseeded = s->dseeded && s->dlo <= need_lo && s->dhi >= s->pos;
  if (s->f->ckv_f_seq == s)
    s->f->ckv_f_seq = NULL, s->f->ckv_f_src = -1, s->f->ckv_f_valid = 0;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
  return true;
}
