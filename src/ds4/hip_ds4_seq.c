#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <hip/hip_runtime_api.h>

#include "ds4_draft_impl.h"
#include "ds4_impl.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"
#include "osmos/err.h"

/* a sequence's state as one byte string (forward.h, seq_save): a header, then by position each layer's window rows
   (with seq_rollback's depth before them), its compressed rows and indexer keys, its compressor's open positions, the
   drafter's rings, then a checksum. rows are copied a contiguous run at a time (a ring's positions wrap once at most) */

#define STATE_MAGIC 0x51425553u /* "SUBQ" */
#define MARK_MAGIC 0x4B345344u  /* "DS4K" */
#define STATE_LAST (ENGRAM_MAX_NGRAM + SEQ_MAX_BACK)

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos, prompt_end, dec_from, n_last;
  int32_t last[STATE_LAST];
  uint32_t has_dring, ahead; /* ahead: hi - pos (ds4_impl.h) - a rollback's room after the load as before */
} Header;

uint64_t forward_identity(const Forward *f)
{
  if (!f)
    return 0;
  const Geometry *g = f->g;
  uint64_t h = fnv_u64(SEQ_STATE_VERSION, FNV_SEED);
  const uint64_t dims[] = {(uint64_t)f->n_layers, (uint64_t)g->n_embd, (uint64_t)g->head_dim, (uint64_t)g->window,
                           (uint64_t)g->ix_head_dim, STATE_LAST, DRAFTER_BLOCKS};
  h = fnv(dims, sizeof dims, h);
  for (int l = 0; l < f->n_layers; l++)
    h = fnv_u64((uint64_t)g->compress[l] << 2 | (uint64_t)g->kv_source[l] << 1 | g->ix_source[l], h);
  /* the files read: the model's and an overlay's (w->paths), the Engram file's - with an overlay or without, another */
  const int n = f->w->n_files + (f->w->engram ? f->w->engram->n_files : 0);
  for (int i = 0; i < n; i++)
  {
    const char *p = i < f->w->n_files ? f->w->paths[i] : f->w->engram->paths[i - f->w->n_files];
    h = fnv_file(p, h);
  }
  h = fwd_recur_identity(f, h); /* a looped forward's: its adapter's files and knobs (nothing without one) */
  if (f->npu) /* the NPU's sums its own, its static expert set by share (forward_npu): another's states */
  {
    uint32_t share;
    memcpy(&share, &f->npu_share, sizeof share);
    h = fnv_u64(0x4e50553200000000ull | share, h);
  }
  if (f->keep && f->live) /* keep: another pruned expert set, another model's states */
  {
    h = fnv_u64(0x4b45455000000000ull | f->keep, h);
    h = fnv(f->live, (size_t)f->n_layers * (size_t)g->n_experts, h);
  }
  return h;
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

/* the positions a state keeps for a ring of a layer: from back (seq_rollback's depth and the window before it) */
static int32_t ring_from(const Seq *s) { return s->pos - s->f->g->window - SEQ_MAX_BACK > 0 ? s->pos - s->f->g->window - SEQ_MAX_BACK : 0; }

/* a compressor's open positions, from the group seq_rollback's depth could reopen */
static int32_t pend_from(const Seq *s, int r)
{
  const int32_t back = s->pos - SEQ_MAX_BACK > 0 ? s->pos - SEQ_MAX_BACK : 0;
  return back / r * r;
}

/* a range of rows (contiguous, or a ring wrapping once at most) appended as 1-2 StateParts */
static void add_part(StatePart *p, int *n, uint8_t *dev, uint64_t row, uint64_t cap, uint64_t from, uint64_t cnt)
{
  if (!cnt)
    return;
  if (!cap)
  {
    p[(*n)++] = state_part(dev + from * row, cnt * row);
    return;
  }
  const uint64_t at = from % cap;
  const uint64_t first = cnt <= cap - at ? cnt : cap - at;
  p[(*n)++] = state_part(dev + at * row, first * row);
  if (first < cnt)
    p[(*n)++] = state_part(dev, (cnt - first) * row);
}

/* the state's parts for s at its position (at most 2 parts per ring + 1 per contiguous buffer) */
#define MAX_PARTS (WEIGHTS_MAX_LAYERS * 8 + FWD_MAX_RINGS * 2 + 1)
static int parts(const Seq *s, StatePart *p)
{
  const Forward *f = s->f;
  const Geometry *g = f->g;
  const uint64_t hd = (uint64_t)g->head_dim, F = sizeof(float);
  int n = 0;
  const int32_t rf = ring_from(s);
  for (int l = 0; l < f->n_layers; l++)
  {
    add_part(p, &n, s->ring[l], kv_row_bytes(KV_FP8, (uint32_t)hd), f->slots, (uint64_t)rf, (uint64_t)(s->pos - rf));
    if (!g->kv_source[l])
      continue;
    const int r = g->compress[l];
    const uint64_t rows = (uint64_t)s->pos / (uint64_t)r;
    const uint64_t page_rows = KV_PAGE_TOKENS / (uint32_t)r;
    if (rows)
    {
      const uint64_t ckb = kv_row_bytes(KV_FP4_E4M3, (uint32_t)hd);
      p[n++] = state_part_paged(f->ckv_pool[l], rows * ckb, s->kv.h_pages, page_rows * ckb);
      if (g->ix_source[l])
      {
        const uint64_t ikb = kv_row_bytes(KV_FP4_POW2, (uint32_t)g->ix_head_dim);
        p[n++] = state_part_paged(f->ik_pool[l], rows * ikb, s->kv.h_pages, page_rows * ikb);
      }
    }
    if (r >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, r), pf = (uint64_t)pend_from(s, r);
      add_part(p, &n, (uint8_t *)s->pend_kvc[l], hd * F, pend, pf, (uint64_t)s->pos - pf);
      add_part(p, &n, (uint8_t *)s->pend_sc[l], hd * F, pend, pf, (uint64_t)s->pos - pf);
    }
  }
  for (int r = f->n_layers; r < f->n_rings; r++) /* a looped core's passes' rings (none without one) */
    add_part(p, &n, s->ring[r], kv_row_bytes(KV_FP8, (uint32_t)hd), f->slots, (uint64_t)rf, (uint64_t)(s->pos - rf));
  if (seq_draft_ready(s)) /* (rings not covering [max(0, pos-W), pos): not saved) */
    add_part(p, &n, s->dring, kv_row_bytes(KV_FP8, (uint32_t)hd), 0, 0, (uint64_t)DRAFTER_BLOCKS * g->window);
  return n;
}

uint64_t seq_state_bytes(const Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, parts(s, p));
}

bool seq_save_to(const Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  if (!s || !sink)
    return osmos_fail(err, "no sequence, or no sink");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its history past its position): no save of it");
  Header h = {STATE_MAGIC, SEQ_STATE_VERSION, forward_identity(s->f), s->pos, s->prompt_end, s->dec_from, s->n_last,
              {0}, seq_draft_ready(s), (uint32_t)(s->hi - s->pos)};
  memcpy(h.last, s->last, sizeof h.last);
  StatePart p[MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, parts(s, p), sink, ctx, NULL);
  return !why || osmos_fail(err, "%s", why);
}

/* a sequence at position 0, as seq_create made it (its rows are rewritten before they are read: a position's
   state written by its step) */
static void reset(Seq *s)
{
  kv_pool_release(s->f->kv_pool, &s->kv);
  s->pos = 0, s->prompt_end = 0, s->staged = 0, s->dec_from = 0, s->n_last = 0, s->hi = 0, s->broken = false;
  s->dlo = 0, s->dhi = 0, s->dseeded = false; /* (the drafter's rings kept, not their rows) */
  memset(s->last, 0, sizeof s->last);
}

bool seq_reset(Seq *s, char err[OSMOS_ERR]) /* (host counters alone: its caches' rows past pos never read) */
{
  if (!s)
    return osmos_fail(err, "no sequence");
  reset(s);
  return true;
}

static bool refuse(Seq *s, char *err, const char *why)
{
  reset(s);
  return osmos_fail(err, "%s", why);
}

bool seq_load_from(Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  if (!s || !src)
    return osmos_fail(err, "no sequence, or no source");
  Forward *f = s->f;
  Header h;
  if (bytes < sizeof h + sizeof(uint64_t))
    return refuse(s, err, "a state shorter than its header");
  if (!src(ctx, &h, sizeof h))
    return refuse(s, err, "the source failed (the state's header)");
  const char *bad = state_head_check(h.magic, STATE_MAGIC, h.version, SEQ_STATE_VERSION, h.identity, forward_identity(f));
  if ((bad = bad ? bad : state_pos_check(h.pos, f->max_ctx)))
    return refuse(s, err, bad);
  if (h.prompt_end < 0 || (uint32_t)h.prompt_end > f->max_ctx || h.dec_from < 0 || h.n_last < 0 ||
      h.n_last > STATE_LAST || h.has_dring > 1 || h.ahead > SEQ_MAX_BACK)
    return refuse(s, err, "a state whose fields are out of range");
  if ((bad = state_tokens_check(h.last, h.n_last, (uint32_t)f->g->n_vocab))) /* (the Engram's n-grams) */
    return refuse(s, err, bad);
  /* the parts as the state laid them out: the sequence at its position (and a drafter's rings to fill) */
  /* (the drafter's rings the sequence's from its making: a state's rings read into them) */
  s->pos = h.pos;
  s->dseeded = h.has_dring; /* the rings the state's, or none (not read until drafter_seed) */
  s->dhi = h.has_dring ? h.pos : 0;
  s->dlo = h.has_dring && h.pos > (int32_t)f->g->window ? h.pos - (int32_t)f->g->window : 0;
  StatePart p[MAX_PARTS];
  const int n = parts(s, p);
  if (state_parts_bytes(sizeof h, p, n) != bytes)
    return refuse(s, err, "a state whose size does not agree with its position");
  f->kv_full = false;
  kv_pool_trim(f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(f->kv_pool, &s->kv, (uint64_t)h.pos, NULL, &f->kv_full, err))
    return reset(s), false;
  const char *why = state_parts_load(&h, sizeof h, p, n, src, ctx, NULL);
  if (why) /* (its rows already on the GPU: the reset makes them a fresh sequence's, rewritten before read) */
    return refuse(s, err, why);
  /* a state saved part-way through its prompt (osmos-serve's points) loads with its prompt's end at its
     position: the next prompt's end told again (seq_prompt), nothing behind it to roll back into */
  s->prompt_end = h.prompt_end < h.pos ? h.prompt_end : h.pos;
  s->dec_from = h.dec_from, s->n_last = h.n_last, s->staged = 0, s->hi = h.pos + (int32_t)h.ahead;
  memcpy(s->last, h.last, sizeof s->last);
  s->broken = false;
  return true;
}

/* a lightweight mark's mutable parts: every layer's window ring, every ratio >= 2 compressor's pending buffers, and
   the drafter's rings (O(1) bytes, skipping the paged compressed KV and indexer slabs which only grow past pos) */
static int mark_parts(const Seq *s, StatePart *p)
{
  const Forward *f = s->f;
  const Geometry *g = f->g;
  const uint64_t hd = (uint64_t)g->head_dim, F = sizeof(float);
  const uint64_t fp8 = kv_row_bytes(KV_FP8, (uint32_t)hd);
  int n = 0;
  for (int l = 0; l < f->n_layers; l++)
  {
    p[n++] = state_part(s->ring[l], (uint64_t)f->slots * fp8);
    if (g->kv_source[l] && g->compress[l] >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, g->compress[l]);
      p[n++] = state_part(s->pend_kvc[l], pend * hd * F);
      p[n++] = state_part(s->pend_sc[l], pend * hd * F);
    }
  }
  for (int r = f->n_layers; r < f->n_rings; r++)
    p[n++] = state_part(s->ring[r], (uint64_t)f->slots * fp8);
  if (s->dring)
    p[n++] = state_part(s->dring, (uint64_t)DRAFTER_BLOCKS * g->window * fp8);
  return n;
}

uint64_t seq_mark_bytes(const Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, mark_parts(s, p)) - sizeof(uint64_t);
}

bool seq_mark_save(const Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!s || !out || bytes != seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark's room not its size");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its history past its position): no mark of it");
  if (!gpu_stream_drain(NULL))
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  Header h;
  memset(&h, 0, sizeof h);
  h.magic = MARK_MAGIC, h.version = SEQ_STATE_VERSION, h.identity = forward_identity(s->f);
  h.pos = s->pos, h.prompt_end = s->prompt_end, h.dec_from = s->dec_from, h.n_last = s->n_last;
  memcpy(h.last, s->last, sizeof h.last);
  h.has_dring = seq_draft_ready(s);
  h.ahead = (uint32_t)(s->hi - s->pos);
  memcpy(out, &h, sizeof h);
  StatePart p[MAX_PARTS];
  const char *why = state_parts_to_host(p, mark_parts(s, p), (uint8_t *)out + sizeof h);
  return !why || osmos_fail(err, "%s", why);
}

bool seq_mark_load(Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!s || !in || bytes != seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark not its size");
  Header h;
  memcpy(&h, in, sizeof h);
  const Forward *f = s->f;
  const char *bad = state_head_check(h.magic, MARK_MAGIC, h.version, SEQ_STATE_VERSION, h.identity, forward_identity(f));
  if ((bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos)))
    return osmos_fail(err, "%s", bad);
  if (h.prompt_end < 0 || (uint32_t)h.prompt_end > f->max_ctx || h.dec_from < 0 || h.n_last < 0 ||
      h.n_last > STATE_LAST || h.has_dring > 1 || h.ahead > SEQ_MAX_BACK)
    return osmos_fail(err, "a mark whose fields are out of range");
  if ((bad = state_tokens_check(h.last, h.n_last, (uint32_t)f->g->n_vocab)))
    return osmos_fail(err, "%s", bad);
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  if (!gpu_stream_drain(NULL))
    return osmos_fail(err, "a GPU call failed (before the mark's load)");
  StatePart p[MAX_PARTS];
  if (state_parts_from_host(p, mark_parts(s, p), (const uint8_t *)in + sizeof h))
  {
    reset(s);
    return osmos_fail(err, "a GPU copy failed (the mark's load): the sequence emptied");
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  s->pos = h.pos;
  s->prompt_end = h.prompt_end < h.pos ? h.prompt_end : h.pos;
  s->dec_from = h.dec_from, s->n_last = h.n_last, s->staged = 0, s->hi = h.pos + (int32_t)h.ahead;
  s->dseeded = h.has_dring;
  s->dhi = h.has_dring ? h.pos : 0;
  s->dlo = h.has_dring && h.pos > (int32_t)f->g->window ? h.pos - (int32_t)f->g->window : 0;
  memcpy(s->last, h.last, sizeof s->last);
  s->broken = false;
  return true;
}
