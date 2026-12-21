/* an mc5 sequence (osmos/mc5/forward.h): its pages of every layer's K and V rows - its whole state, so a rollback is
   its position and a mark the position alone; its state saved and loaded (state_parts.h's format) */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x53354d43u /* "CM5S" */
#define MARK_MAGIC 0x4b354d43u  /* "CM5K" */
#define STATE_VERSION 1u

static uint64_t kv_row(const Mc5Geometry *g) { return q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim)); }

Mc5Seq *mc5_seq_create(Mc5Forward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "no forward"), NULL;
  Mc5Seq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger;
  const uint32_t pages = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, pages ? pages : 1u) &&
            df_rings_alloc(&s->bufs, f->ledger, f->df ? &f->df->geo : NULL, f->df_ring, s->dk, s->dv);
  if (!ok)
    return mc5_seq_destroy(s), gpu_fail_alloc(f->ledger, err, "GPU memory refused (a sequence's state)"), NULL;
  return s;
}

static bool drain_if_busy(Mc5Forward *f)
{
  if (!f || !f->st || !f->st_busy)
    return true;
  if (!gpu_stream_drain((void *)f->st))
    return false;
  f->st_busy = false;
  return true;
}

void mc5_seq_destroy(Mc5Seq *s)
{
  if (!s)
    return;
  (void)drain_if_busy(s->f); /* SCOPE.md: drain async GPU stream before freeing rings/pages */
  kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  gpu_bufs_free(&s->bufs);
  free(s);
}

int32_t mc5_seq_position(const Mc5Seq *s) { return s ? s->pos : -1; }
uint32_t mc5_seq_pages(const Mc5Seq *s) { return s ? s->kv.n_pages : 0; }

bool mc5_seq_prompt(Mc5Seq *s, uint32_t end)
{
  if (!s || s->broken || end > s->f->max_ctx)
    return false;
  s->prompt_end = end;
  return true;
}

bool mc5_seq_draft_ready(const Mc5Seq *s)
{
  if (!s || !s->f || s->broken)
    return false;
  return !s->f->df || (s->df.pos == s->pos && !df_ovf_is_poisoned(&s->f->df_ovf_trk, s->df.seed_gen));
}

uint32_t mc5_seq_reach(const Mc5Seq *s) { return s && !s->broken ? s->back : 0; }

/* the rows past the position never read again: the position, its pages past it given back */
bool mc5_seq_rollback(Mc5Seq *s, uint32_t n)
{
  if (!s || s->broken || n > mc5_seq_reach(s))
    return false;
  if (!n)
    return true;
  if (!drain_if_busy(s->f))
    return s->broken = true, false;
  s->pos -= (int32_t)n, s->back -= n;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  df_cursor_rewind(&s->df, s->f->df_ring, s->pos, ++s->f->df_gen);
  return true;
}

void mc5_seq_fail(Mc5Seq *s)
{
  if (s)
    s->broken = true;
}

bool mc5_seq_reset(Mc5Seq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "no sequence");
  if (!drain_if_busy(s->f))
    return s->broken = true, osmos_fail(err, "a GPU call failed (before sequence reset)");
  kv_pool_release(s->f->kv_pool, &s->kv);
  s->pos = 0, s->back = 0, s->prompt_end = 0, s->broken = false;
  s->step_n = 0;
  df_cursor_reset(&s->df, 0, ++s->f->df_gen); /* no step to seed from, no context */
  return true;
}

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t pad;
} Header;

/* every layer's K and V rows below pos, in its pages */
static int parts(const Mc5Seq *s, int32_t pos, StatePart *p)
{
  const Mc5Forward *f = s->f;
  const uint64_t row = kv_row(&f->w->geo);
  int n = 0;
  for (int l = 0; l < f->w->geo.n_layers; l++)
  {
    p[n++] = state_part_paged(f->kc[l], (uint64_t)pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
    p[n++] = state_part_paged(f->vc[l], (uint64_t)pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
  }
  return n;
}

uint64_t mc5_seq_state_bytes(const Mc5Seq *s)
{
  if (!s)
    return 0;
  StatePart p[2 * MC5_MAX_LAYERS];
  return state_parts_bytes(sizeof(Header), p, parts(s, s->pos, p));
}

bool mc5_seq_save_to(const Mc5Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !sink)
    return osmos_fail(err, "no sequence or sink");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another");
  Header h = {STATE_MAGIC, STATE_VERSION, mc5_identity(s->f), s->pos, 0};
  StatePart p[2 * MC5_MAX_LAYERS];
  const char *why = state_parts_save(&h, sizeof h, p, parts(s, s->pos, p), sink, ctx, (void *)s->f->st, s->f->ledger);
  if (!why)
    ((Mc5Forward *)s->f)->st_busy = false;
  return !why || osmos_fail(err, "%s", why);
}

static bool refuse(Mc5Seq *s, char *err, const char *why)
{
  (void)mc5_seq_reset(s, NULL);
  return osmos_fail(err, "%s", why);
}

bool mc5_seq_load_from(Mc5Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !src)
    return osmos_fail(err, "no sequence or source");
  s->f->kv_full = false;
  Header h;
  if (bytes < sizeof h + sizeof(uint64_t) || !src(ctx, &h, sizeof h))
    return refuse(s, err, "a state shorter than its header, or its source failed");
  const char *bad = state_head_check(h.magic, STATE_MAGIC, h.version, STATE_VERSION, h.identity, mc5_identity(s->f));
  if (!bad && h.pad != 0)
    bad = "a state header's reserved pad is nonzero";
  if ((bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx)))
    return refuse(s, err, bad);
  StatePart p[2 * MC5_MAX_LAYERS];
  const int n = parts(s, h.pos, p);
  if (bytes != state_parts_bytes(sizeof h, p, n))
    return refuse(s, err, "a state not its position's size");
  if (!drain_if_busy(s->f))
    return s->broken = true, osmos_fail(err, "a GPU call failed (before state load)");
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, s->f->st, &s->f->kv_full, err))
    return (void)mc5_seq_reset(s, NULL), false;
  const int m = parts(s, h.pos, p); /* (the pages now reserved: their addresses the parts') */
  const char *why = state_parts_load(&h, sizeof h, p, m, src, ctx, (void *)s->f->st, s->f->ledger);
  if (why)
    return refuse(s, err, why);
  s->f->st_busy = false;
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->broken = false;
  s->step_n = 0;
  df_cursor_reset(&s->df, s->pos, ++s->f->df_gen); /* the drafter's rings not the state's: its context starts here */
  return true;
}

typedef struct MarkHeader
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t pad;
  uint64_t checksum;
} MarkHeader;

static uint64_t mark_checksum(const MarkHeader *h) { return fnv(h, offsetof(MarkHeader, checksum), FNV_SEED); }

uint64_t mc5_seq_mark_bytes(const Mc5Seq *s) { return s ? sizeof(MarkHeader) : 0; }

bool mc5_seq_mark_save(const Mc5Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !out || bytes != mc5_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark's room not its size");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: no mark of it");
  MarkHeader h = {MARK_MAGIC, STATE_VERSION, mc5_identity(s->f), s->pos, 0, 0};
  h.checksum = mark_checksum(&h);
  memcpy(out, &h, sizeof h);
  return true;
}

bool mc5_seq_mark_load(Mc5Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !in || bytes != mc5_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark not its size");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  MarkHeader h;
  memcpy(&h, in, sizeof h);
  if (h.checksum != mark_checksum(&h))
    return osmos_fail(err, "a damaged mark (checksum mismatch)");
  const char *bad = state_head_check(h.magic, MARK_MAGIC, h.version, STATE_VERSION, h.identity, mc5_identity(s->f));
  if (!bad && h.pad != 0)
    bad = "a mark header's reserved pad is nonzero";
  if ((bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos)))
    return osmos_fail(err, "%s", bad);
  if (!drain_if_busy(s->f))
    return s->broken = true, osmos_fail(err, "a GPU call failed (before the mark's load)");
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->step_n = 0;
  df_cursor_reset(&s->df, h.pos, ++s->f->df_gen); /* (the drafter's context from here: past the mark another path's) */
  return true;
}
