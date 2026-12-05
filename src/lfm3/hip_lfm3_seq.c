/* an lfm3 sequence (osmos/lfm3/forward.h): its convolutions' state rings, its full layers' caches by position, its
   sliding layers' rings; rollback; the prompt's end; its state saved and loaded (state_parts.h's format) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/state_parts.h"
#include "osmos/model/fnv.h"
#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/err_hip.h"
#include "osmos/run/gpu.h"

static uint64_t conv_bytes(const Lfm3Geometry *g) { return (uint64_t)(g->conv_taps - 1) * (uint64_t)g->n_embd * F; }
static uint64_t kv_row(const Lfm3Geometry *g) { return q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim)); }

Lfm3Seq *lfm3_seq_create(Lfm3Forward *f, char err[OSMOS_ERR])
{
  if (!f)
    return osmos_fail(err, "no forward"), NULL;
  Lfm3Seq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger;
  const Lfm3Geometry *g = &f->w->geo;
  const uint64_t conv = LFM3_CONV_SLOTS * conv_bytes(g), row = kv_row(g);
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
  const uint64_t ring = f->df ? (uint64_t)f->df_ring * f->df->geo.n_kv_heads * f->df->geo.head_dim * F : 0;
  for (int l = 0; ok && f->df && l < f->df->geo.n_layers; l++) /* the drafter's rings (its context's keys, values) */
    ok = lfm3_alloc(&s->bufs, &s->dk[l], ring) && lfm3_alloc(&s->bufs, &s->dv[l], ring);
  if (!ok)
    return lfm3_seq_destroy(s), osmos_fail(err, "GPU memory refused (a sequence's state)"), NULL;
  return s;
}

void lfm3_seq_destroy(Lfm3Seq *s)
{
  if (!s)
    return;
  (void)lsa_closer_join(s->f->closer); /* (no job of its own still writing its buckets) */
  kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  gpu_bufs_free(&s->bufs); /* every GPU buffer it made: from its record */
  free(s);
}

int32_t lfm3_seq_position(const Lfm3Seq *s) { return s ? s->pos : -1; }
uint32_t lfm3_seq_pages(const Lfm3Seq *s) { return s ? s->kv.n_pages : 0; }

bool lfm3_seq_prompt(Lfm3Seq *s, uint32_t end)
{
  if (!s || s->broken || end > s->f->max_ctx) /* (an end past the context refused, as the other families') */
    return false;
  s->prompt_end = end;
  return true;
}

uint32_t lfm3_seq_stage(const Lfm3Seq *s) { return s ? s->stage : 0; }

uint32_t lfm3_seq_reach(const Lfm3Seq *s)
{
  if (!s || s->broken)
    return 0;
  const int64_t past_close = (int64_t)s->pos - (int64_t)s->closed * LSA_WINDOW; /* a rollback never un-closes */
  uint32_t r = !s->f->lsa || past_close >= (int64_t)s->back ? s->back : (uint32_t)(past_close > 0 ? past_close : 0);
  if (s->stage) /* never back to the stage's from or below: a sequence there is the stage before's (a
                   crossing step's own tokens rolled back past it would keep the new stage's rope at an old position) */
  {
    const int64_t past_from = (int64_t)s->pos - (int64_t)s->f->stage[s->stage].from - 1;
    r = past_from < (int64_t)r ? (uint32_t)(past_from > 0 ? past_from : 0) : r;
  }
  return r;
}

/* a convolution's state the slot before (its ring kept each of the last tokens'); a full layer's rows past the
   position never read again; a sliding ring holds the window past the reach */
bool lfm3_seq_rollback(Lfm3Seq *s, uint32_t n)
{
  if (!s || s->broken || n > lfm3_seq_reach(s))
    return false;
  s->pos -= (int32_t)n, s->back -= n, s->cur = (s->cur + LFM3_CONV_SLOTS - n) % LFM3_CONV_SLOTS;
  /* rollback never crosses a closed LSA block (lfm3_seq_reach), so trimmed pages are never owned by closer jobs */
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  if (s->df_pos > s->pos) /* the drafter's context past the position dropped (its rows written again when fed) */
    s->df_pos = s->pos, s->df_lo = s->df_lo < s->df_pos ? s->df_lo : s->df_pos;
  return true;
}

void lfm3_seq_fail(Lfm3Seq *s)
{
  if (s)
    s->broken = true;
}

#define STATE_MAGIC 0x53334d4cu /* "LM3S" */
#define MARK_MAGIC 0x4b334d4cu  /* "LM3K" */
#define STATE_VERSION 2u /* 2: its YaRN stage */

uint64_t lfm3_identity(const Lfm3Forward *f)
{
  const Lfm3Geometry *g = &f->w->geo;
  uint64_t h = fnv_u64(STATE_VERSION, 1469598103934665603ull);
  h = fnv(g, sizeof *g, h), h = fnv_u64(f->ring, h), h = fnv_u64(f->lsa, h), h = fnv_u64(f->lsa_id, h), h = fnv_u64(f->yarn_from, h), h = fnv_u64(f->stages, h), h = fnv_u64(f->yarn_static_ctx, h), h = fnv(f->stage, sizeof f->stage, h);
  for (int i = 0; i < f->w->model->n_files; i++)
    h = fnv_file(f->w->model->paths[i], h);
  if (f->npu)
    h = fnv_u64(0x4e50553200000000ull | NPU_DENSE_LFM3_COLS, h);
  return h;
}

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t closed; /* LSA's closed blocks (0 without it) */
  uint32_t stage;  /* its YaRN stage (its keys' rotation) */
} Header;

#define MAX_PARTS (5 * LFM3_MAX_LAYERS)

/* the parts at position pos, in the string's order: a convolution's state in slot `slot`; a full layer's K and V rows
   below pos (with LSA its index vectors below pos, its closed blocks' centroids and buckets); a sliding layer's whole
   ring */
static int parts(const Lfm3Seq *s, int32_t pos, uint32_t slot, uint32_t closed, StatePart *p)
{
  const Lfm3Forward *f = s->f;
  const Lfm3Geometry *g = &f->w->geo;
  const uint64_t row = kv_row(g), conv = conv_bytes(g);
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (g->kind[l] == LFM3_CONV)
      p[n++] = state_part((uint8_t *)s->conv[l] + slot * conv, conv);
    else if (g->kind[l] == LFM3_SLIDING)
    {
      p[n++] = state_part(s->kc[l], (uint64_t)f->ring * row);
      p[n++] = state_part(s->vc[l], (uint64_t)f->ring * row);
    }
    else
    {
      p[n++] = state_part_paged(f->kc_pool[l], (uint64_t)pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
      p[n++] = state_part_paged(f->vc_pool[l], (uint64_t)pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
      if (f->lsa)
        p[n++] = state_part_paged(f->ik_pool[l], (uint64_t)pos * LSA_DIM * F, s->kv.h_pages,
                                  (uint64_t)LSA_WINDOW * LSA_DIM * F),
        p[n++] = state_part_paged(f->cent_pool[l], (uint64_t)closed * LSA_BUCKETS * LSA_DIM * F, s->kv.h_pages,
                                  (uint64_t)LSA_BUCKETS * LSA_DIM * F),
        p[n++] = state_part_paged(f->mem_pool[l], (uint64_t)closed * LSA_BUCKETS * LSA_CAP * 4, s->kv.h_pages,
                                  (uint64_t)LSA_BUCKETS * LSA_CAP * 4);
    }
  return n;
}

uint64_t lfm3_seq_state_bytes(const Lfm3Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, parts(s, s->pos, s->cur, s->closed, p));
}

bool lfm3_seq_save_to(const Lfm3Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  if (!s || !sink)
    return osmos_fail(err, "no sequence or sink");
  (void)lsa_closer_join(s->f->closer); /* its buckets in place before they are read (a failed job: broken) */
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): load it, or make another");
  Header h = {STATE_MAGIC, STATE_VERSION, lfm3_identity(s->f), s->pos, s->closed, s->stage};
  StatePart p[MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, parts(s, s->pos, s->cur, s->closed, p), sink, ctx);
  return !why || osmos_fail(err, "%s", why);
}

bool lfm3_seq_reset(Lfm3Seq *s, char err[OSMOS_ERR])
{
  if (!s)
    return osmos_fail(err, "no sequence");
  (void)lsa_closer_join(s->f->closer); /* (a job of the old contents done before they are written over: never
                                          applied to the empty one after) */
  kv_pool_release(s->f->kv_pool, &s->kv);
  s->pos = 0, s->back = 0, s->prompt_end = 0, s->cur = 0, s->closed = 0, s->broken = false; /* empty */
  s->stage = 0, s->turned = 0, s->step_n = 0, s->df_lo = s->df_pos = 0; /* no step to seed from, no context */
  const Lfm3Geometry *g = &s->f->w->geo;
  bool ok = true; /* a new sequence's: zeros (the conv's from 0) - a reset that fails leaves it broken, not "empty" */
  for (int l = 0; ok && l < g->n_layers; l++)
    if (g->kind[l] == LFM3_CONV)
      ok = osmos_hip(hipMemset(s->conv[l], 0, LFM3_CONV_SLOTS * conv_bytes(g)), err, LFM3_SEQ_RESET);
  s->broken = !ok;
  return ok;
}

static bool refuse(Lfm3Seq *s, char *err, const char *why)
{
  lfm3_seq_reset(s, NULL);
  return osmos_fail(err, "%s", why);
}

bool lfm3_seq_load_from(Lfm3Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  if (!s || !src)
    return osmos_fail(err, "no sequence or source");
  (void)lsa_closer_join(s->f->closer); /* (the same: a job done before its memory is loaded over) */
  Header h;
  if (bytes < sizeof h + sizeof(uint64_t) || !src(ctx, &h, sizeof h))
    return refuse(s, err, "a state shorter than its header, or its source failed");
  const char *bad = state_head_check(h.magic, STATE_MAGIC, h.version, STATE_VERSION, h.identity, lfm3_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx)))
    return refuse(s, err, bad);
  if (h.closed > (uint32_t)h.pos / LSA_WINDOW || (!s->f->lsa && h.closed) || h.stage >= s->f->stages)
    return refuse(s, err, "a state whose closed blocks are past its position, or its stage past this forward's");
  StatePart p[MAX_PARTS];
  const int n = parts(s, h.pos, 0, h.closed, p);
  if (bytes != state_parts_bytes(sizeof h, p, n))
    return refuse(s, err, "a state not its position's size");
  s->f->kv_full = false;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, s->f->st, &s->f->kv_full, err))
    return (void)lfm3_seq_reset(s, NULL), false;
  const char *why = state_parts_load(&h, sizeof h, p, n, src, ctx);
  if (why)
    return refuse(s, err, why);
  if (!gpu_stream_drain((void *)s->f->st))
    return refuse(s, err, "a GPU call failed (the page table upload)");
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->cur = 0, s->closed = h.closed, s->broken = false;
  s->stage = h.stage, s->turned = 0;
  s->step_n = 0, s->df_lo = s->df_pos = s->pos; /* the drafter's rings not the state's: its context starts here */
  return true;
}

typedef struct MarkHeader
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t closed;
  uint32_t stage;
  uint32_t turned;
} MarkHeader;

/* a lightweight mark's mutable parts: every shortconv's current slot and every sliding layer's ring (O(1) bytes,
   skipping the full layers' paged KV/LSA slabs which only grow past pos) */
static int mark_parts(const Lfm3Seq *s, uint32_t slot, StatePart *p)
{
  const Lfm3Forward *f = s->f;
  const Lfm3Geometry *g = &f->w->geo;
  const uint64_t row = kv_row(g), conv = conv_bytes(g);
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (g->kind[l] == LFM3_CONV)
      p[n++] = state_part((uint8_t *)s->conv[l] + slot * conv, conv);
    else if (g->kind[l] == LFM3_SLIDING)
    {
      p[n++] = state_part(s->kc[l], (uint64_t)f->ring * row);
      p[n++] = state_part(s->vc[l], (uint64_t)f->ring * row);
    }
  return n;
}

uint64_t lfm3_seq_mark_bytes(const Lfm3Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(MarkHeader), p, mark_parts(s, s->cur, p)) - sizeof(uint64_t);
}

bool lfm3_seq_mark_save(const Lfm3Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!s || !out || bytes != lfm3_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark's room not its size");
  (void)lsa_closer_join(s->f->closer);
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): no mark of it");
  if (hipDeviceSynchronize() != hipSuccess)
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  MarkHeader h;
  memset(&h, 0, sizeof h);
  h.magic = MARK_MAGIC, h.version = STATE_VERSION, h.identity = lfm3_identity(s->f);
  h.pos = s->pos, h.closed = s->closed, h.stage = s->stage, h.turned = s->turned;
  memcpy(out, &h, sizeof h);
  StatePart p[MAX_PARTS];
  const char *why = state_parts_to_host(p, mark_parts(s, s->cur, p), (uint8_t *)out + sizeof h);
  return !why || osmos_fail(err, "%s", why);
}

bool lfm3_seq_mark_load(Lfm3Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!s || !in || bytes != lfm3_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark not its size");
  (void)lsa_closer_join(s->f->closer);
  MarkHeader h;
  memcpy(&h, in, sizeof h);
  const char *bad = state_head_check(h.magic, MARK_MAGIC, h.version, STATE_VERSION, h.identity, lfm3_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos)))
    return osmos_fail(err, "%s", bad);
  if (h.closed > s->closed || h.closed > (uint32_t)h.pos / LSA_WINDOW || (!s->f->lsa && h.closed))
    return osmos_fail(err, "a mark whose closed blocks are past this sequence's");
  if (h.stage != s->stage)
    return osmos_fail(err, "a mark before a YaRN stage crossing (earlier cached keys were turned since)");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  if (hipDeviceSynchronize() != hipSuccess)
    return osmos_fail(err, "a GPU call failed (before the mark's load)");
  StatePart p[MAX_PARTS];
  if (state_parts_from_host(p, mark_parts(s, 0, p), (const uint8_t *)in + sizeof h))
  {
    lfm3_seq_reset(s, NULL);
    return osmos_fail(err, "a GPU copy failed (the mark's load): the sequence emptied");
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->cur = 0, s->closed = h.closed, s->broken = false;
  s->stage = h.stage, s->turned = h.turned, s->step_n = 0, s->df_lo = s->df_pos = h.pos;
  return true;
}
