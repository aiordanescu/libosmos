/* Inkling-2 sequence lifecycle, contiguous tail slabs, rollback, and draft-readiness (osmos/ink2/forward.h) */
#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <stdlib.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/err_hip.h"
#include "osmos/run/gpu.h"

uint32_t ink2_conv_need(const Ink2Forward *f) { return (uint32_t)f->w->geo.conv - 1u; }

uint32_t ink2_win_need(const Ink2Forward *f, int32_t pos)
{
  const uint32_t w = (uint32_t)f->w->geo.window - 1u + ATTN_TILE - 1u;
  return (uint32_t)pos < w ? (uint32_t)pos : w;
}

static uint32_t conv_row(const Ink2Forward *f, int c)
{
  const Ink2Geometry *g = &f->w->geo;
  return c == INK2_CONV_K || c == INK2_CONV_V ? (uint32_t)((uint64_t)g->n_kv_heads * (uint64_t)g->head_dim)
                                              : (uint32_t)g->n_embd;
}

void *ink2_tail_row(const Ink2Tail *t, uint32_t r) { return (uint8_t *)t->d + (uint64_t)r * t->row * t->esize; }

bool ink2_tail_room(Ink2Tail *t, uint32_t n, void *stage, uint64_t stage_bytes, void *st)
{
  if (t->held + n <= t->cap || n > t->cap - t->keep)
    return true;
  const uint64_t bytes = (uint64_t)t->keep * t->row * t->esize;
  const void *src = ink2_tail_row(t, t->held - t->keep);
  if (t->held >= 2u * t->keep)
  {
    if (hipMemcpyAsync(t->d, src, bytes, hipMemcpyDeviceToDevice, (hipStream_t)st) != hipSuccess)
      return false;
  }
  else
  {
    if (!stage || stage_bytes < bytes)
      return false;
    if (hipMemcpyAsync(stage, src, bytes, hipMemcpyDeviceToDevice, (hipStream_t)st) != hipSuccess ||
        hipMemcpyAsync(t->d, stage, bytes, hipMemcpyDeviceToDevice, (hipStream_t)st) != hipSuccess)
      return false;
  }
  t->held = t->keep;
  return true;
}

const void *ink2_tail_last(const Ink2Tail *t, uint32_t k) { return ink2_tail_row(t, t->held - k); }

void *ink2_tail_claim(Ink2Tail *t, uint32_t n)
{
  if (t->held + n > t->cap)
    return NULL;
  void *at = ink2_tail_row(t, t->held);
  t->held += n;
  return at;
}

/* F32 conv tail append (or keep-only tail overwrite when step exceeds room) */
bool ink2_tail_put(Ink2Tail *t, const float *x, uint32_t n, void *st)
{
  if (t->esize != sizeof(float))
    return false;
  if (t->held + n > t->cap && n >= t->keep)
  {
    if (hipMemcpyAsync(t->d, x + (uint64_t)(n - t->keep) * t->row, (uint64_t)t->keep * t->row * 4,
                       hipMemcpyDeviceToDevice, (hipStream_t)st) != hipSuccess)
      return false;
    t->held = t->keep;
    return true;
  }
  if (t->held + n > t->cap)
    return false;
  if (hipMemcpyAsync(ink2_tail_row(t, t->held), x, (uint64_t)n * t->row * 4, hipMemcpyDeviceToDevice,
                     (hipStream_t)st) != hipSuccess)
    return false;
  t->held += n;
  return true;
}

Ink2Seq *ink2_seq_create(Ink2Forward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "no forward"), NULL;
  Ink2Seq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f;
  const Ink2Geometry *g = &f->w->geo;
  const uint64_t kd64 = (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  const uint64_t ck = (uint64_t)ink2_conv_need(f) + INK2_MAX_BACK;
  const uint64_t conv_cap = 2 * ck + INK2_TAIL_STEP;
  const uint64_t wk = (uint64_t)g->window - 1u + ATTN_TILE - 1u + INK2_MAX_BACK;
  const uint64_t win_cap = wk + f->win_step;
  if (kd64 > UINT32_MAX || conv_cap > UINT32_MAX || win_cap > UINT32_MAX)
    return free(s), osmos_fail(err, "sequence tail dimensions overflow"), NULL;
  const uint32_t kd = (uint32_t)kd64;

  /* Compute contiguous 256-byte-aligned slab sizes (2 allocations instead of up to 272) */
  uint64_t conv_bytes = 0, win_bytes = 0, draft_bytes = 0;
  for (int l = 0; l < g->n_slots; l++)
  {
    for (int c = 0; c < INK2_CONVS; c++)
      conv_bytes = gpu_arena_align(conv_bytes + conv_cap * conv_row(f, c) * sizeof(float));
    if (ink2_slot_sliding(g, l))
    {
      win_bytes = gpu_arena_align(win_bytes + win_cap * kd * sizeof(uint16_t));
      win_bytes = gpu_arena_align(win_bytes + win_cap * kd * sizeof(uint16_t));
    }
  }
  if (f->mtp)
  {
    const uint64_t mkv = (uint64_t)f->mtp->n_kv_heads * INK2_MTP_HEAD;
    for (int l = 0; l < f->mtp->n_layers; l++)
      draft_bytes += 2ull * (uint64_t)ink2_mtp_ring_rows(f, l) * mkv * sizeof(uint16_t);
    draft_bytes += (uint64_t)f->mtp->n_taps * (uint64_t)f->mtp->n_embd * sizeof(float);
  }
  else if (f->df)
    draft_bytes = df_rings_bytes(&f->df->geo, f->df_ring);
  if (!ink2_room_left_past(f, conv_bytes + win_bytes + draft_bytes, "a sequence", err))
    return free(s), NULL;

  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, kv_pages_for(f->max_ctx, KV_PAGE_TOKENS));
  if (ok && conv_bytes)
  {
    ok = ledger_malloc(f->ledger, &s->conv_slab, conv_bytes) == hipSuccess &&
         hipMemsetAsync(s->conv_slab, 0, conv_bytes, (hipStream_t)f->st) == hipSuccess;
    s->conv_slab_bytes = conv_bytes;
    if (ok)
      f->st_busy = true;
  }
  if (ok && win_bytes)
  {
    ok = ledger_malloc(f->ledger, &s->win_slab, win_bytes) == hipSuccess &&
         hipMemsetAsync(s->win_slab, 0, win_bytes, (hipStream_t)f->st) == hipSuccess;
    s->win_slab_bytes = win_bytes;
    if (ok)
      f->st_busy = true;
  }
  if (ok)
  {
    uint64_t co = 0, wo = 0;
    const uint32_t c0 = ink2_conv_need(f);
    for (int l = 0; l < g->n_slots; l++)
    {
      for (int c = 0; c < INK2_CONVS; c++)
      {
        const uint32_t rw = conv_row(f, c);
        s->conv[l][c] = (Ink2Tail){(uint8_t *)s->conv_slab + co, rw, 4, (uint32_t)ck, (uint32_t)conv_cap, c0};
        co = gpu_arena_align(co + conv_cap * rw * 4);
      }
      if (ink2_slot_sliding(g, l))
      {
        s->kw[l] = (Ink2Tail){(uint8_t *)s->win_slab + wo, kd, 2, (uint32_t)wk, (uint32_t)win_cap, 0};
        wo = gpu_arena_align(wo + win_cap * kd * 2);
        s->vw[l] = (Ink2Tail){(uint8_t *)s->win_slab + wo, kd, 2, (uint32_t)wk, (uint32_t)win_cap, 0};
        wo = gpu_arena_align(wo + win_cap * kd * 2);
      }
    }
  }
  if (ok && f->mtp)
    ok = ink2_mtp_seq_make(s);
  if (ok && f->df)
    ok = ink2_df_seq_make(s);
  if (!ok)
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (a sequence's caches)"), ink2_seq_destroy(s), NULL;
  return s;
}

void ink2_seq_destroy(Ink2Seq *s)
{
  if (!s)
    return;
  if (s->f->st_busy && gpu_stream_drain((void *)s->f->st))
    s->f->st_busy = false;
  OsmosLedger *led = s->f->ledger;
  kv_seq_pages_free(s->f->kv_pool, &s->kv, led);
  if (s->conv_slab)
    ledger_free(led, s->conv_slab);
  if (s->win_slab)
    ledger_free(led, s->win_slab);
  ink2_mtp_seq_free(s);
  ink2_df_seq_free(s);
  free(s);
}

int32_t ink2_seq_position(const Ink2Seq *s) { return s ? s->pos : -1; }
uint32_t ink2_seq_pages(const Ink2Seq *s) { return s ? s->kv.n_pages : 0; }
uint32_t ink2_seq_reach(const Ink2Seq *s) { return s && !s->failed ? s->reach : 0; }

void ink2_seq_fail(Ink2Seq *s)
{
  if (s)
    s->failed = true;
}

bool ink2_seq_prompt(Ink2Seq *s, uint32_t end)
{
  if (!s || end > s->f->max_ctx)
    return false;
  s->prompt_end = end;
  return true;
}

bool ink2_seq_draft_ready(const Ink2Seq *s)
{
  if (!s || s->failed || s->pos < 0 || (uint64_t)s->pos + 1 >= s->f->max_ctx)
    return false;
  if (s->f->mtp)
    return s->mlast_ok && s->mend == s->pos && s->mfrom < s->mend;
  if (s->f->df)
    return s->df.pos == s->pos && !df_ovf_is_poisoned(&s->f->df_ovf_tr, s->df.seed_gen);
  return false;
}

bool ink2_seq_rollback(Ink2Seq *s, uint32_t n)
{
  if (!s || s->failed || n > s->reach)
    return false;
  if (!n)
    return true;
  if (s->f->st_busy)
  {
    if (!gpu_stream_drain((void *)s->f->st))
      return s->failed = true, false;
    s->f->st_busy = false;
  }
  const Ink2Geometry *g = &s->f->w->geo;
  for (int l = 0; l < g->n_slots; l++)
  {
    for (int c = 0; c < INK2_CONVS; c++)
      s->conv[l][c].held -= n;
    if (ink2_slot_sliding(g, l))
      s->kw[l].held -= n, s->vw[l].held -= n;
  }
  s->pos -= (int32_t)n, s->reach -= n;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint32_t)s->pos);
  if (s->mend > s->pos)
  {
    const Ink2Mtp *m = s->f->mtp;
    if (!m || s->mend - s->pos > m->block || s->mfrom >= s->pos)
      s->mfrom = s->mend = 0;
    else
      s->mend = s->pos;
    s->mlast_ok = false;
  }
  if (s->f->df)
    (void)df_cursor_rewind(&s->df, s->f->df_ring, s->pos, ++s->f->df_gen_next);
  return true;
}

bool ink2_seq_reset(Ink2Seq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "no sequence");
  const Ink2Geometry *g = &s->f->w->geo;
  if (s->f->st_busy)
  {
    if (!gpu_stream_drain((void *)s->f->st))
      return s->failed = true, osmos_fail(err, "a GPU call failed (before sequence reset)");
    s->f->st_busy = false;
  }
  kv_pool_release(s->f->kv_pool, &s->kv);
  const bool ok =
      !s->conv_slab_bytes ||
      osmos_hip(hipMemsetAsync(s->conv_slab, 0, s->conv_slab_bytes, (hipStream_t)s->f->st), err, "the sequence's reset");
  if (ok && s->conv_slab_bytes)
    s->f->st_busy = true;
  const uint32_t c0 = ink2_conv_need(s->f);
  for (int l = 0; l < g->n_slots; l++)
  {
    for (int c = 0; c < INK2_CONVS; c++)
      s->conv[l][c].held = c0;
    if (ink2_slot_sliding(g, l))
      s->kw[l].held = s->vw[l].held = 0;
  }
  s->pos = 0, s->reach = 0, s->prompt_end = 0, s->failed = !ok;
  s->mfrom = s->mend = 0, s->mlast_ok = false, s->tap_step = 0, s->tap_n = 0;
  df_cursor_reset(&s->df, 0, ++s->f->df_gen_next);
  return ok;
}

void ink2_seq_settle(Ink2Seq *s, int32_t pos)
{
  const Ink2Geometry *g = &s->f->w->geo;
  const uint32_t c0 = ink2_conv_need(s->f), w0 = ink2_win_need(s->f, pos);
  for (int l = 0; l < g->n_slots; l++)
  {
    for (int c = 0; c < INK2_CONVS; c++)
      s->conv[l][c].held = c0;
    if (ink2_slot_sliding(g, l))
      s->kw[l].held = s->vw[l].held = w0;
  }
  s->pos = pos, s->reach = 0, s->prompt_end = 0, s->failed = false;
  s->mfrom = s->mend = 0, s->mlast_ok = false;
  df_cursor_reset(&s->df, pos, ++s->f->df_gen_next);
  s->tap_step = 0, s->tap_n = 0;
}
