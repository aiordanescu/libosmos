#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "osmos/gpu/state_parts.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"
#include "osmos/err.h"

/* a sequence as one byte string (osmos/q4x/forward.h, q4x_seq_save): a header, the n-gram layer's conv history,
   each state slot's own (each layer's, then a looped core's passes' past them) - a DeltaNet's state and conv history,
   an attention's cache rows below the position, keys then values, then its indexer's pooled keys below the
   position's blocks and its raw keys' ring - then a checksum */

#define STATE_MAGIC 0x53583451u /* "Q4XS" */
#define STATE_VERSION 5u /* 2: the attention cache in Q8_0; 3: QSA's pooled keys and ring; 4: the MTP head's
                            cache, indexer and pending h (a forward with a head: its identity says so); 5: the last
                            cells' rotary positions (images: osmos/model/mrope.h) */

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos, n_last;
  int32_t last[Q4X_MAX_NGRAM];
  int32_t pend_pos, pad; /* the head's pending h's position (-1: none) */
  MropeRing mring;       /* the last cells' rotary positions */
} Header;

typedef StatePart Part;

#define MAX_PARTS (1 + 4 * Q4X_MAX_STATES + 5)

/* the parts of a sequence at position pos (its rings' latest slot), in the string's order: their count */
static int parts(const Q4xSeq *s, int32_t pos, Part *p)
{
  const Q4xForward *f = s->f;
  const Q4xGeometry *g = &f->w->geo;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const uint64_t kv_pb = KV_PAGE_TOKENS * sb.kv_row;
  const uint64_t ix_pb = (KV_PAGE_TOKENS / (uint64_t)g->ix_ratio) * sb.ix_block;
  int n = 0;
  p[n++] = state_part((uint8_t *)s->ple_hist + s->cur * sb.ple, sb.ple);
  for (int k = 0; k < f->n_slots; k++)
  {
    const int l = q4x_slot_layer(f, k);
    uint32_t sd = 0;
    const Q4xForward *st = q4x_mgpu_stage_for_layer(f, l, &sd);
    const Q4xSeq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    if (g->recurrent[l])
      p[n++] = state_part((uint8_t *)ss->ssm[k] + s->cur * sb.ssm, sb.ssm),
      p[n++] = state_part((uint8_t *)ss->conv[k] + s->cur * sb.conv, sb.conv);
    else
      p[n++] = state_part_paged(st->kc_pool[k], (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb),
      p[n++] = state_part_paged(st->vc_pool[k], (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb),
      p[n++] = state_part_paged(st->ixk_pool[k], (uint64_t)(pos / g->ix_ratio) * sb.ix_block, s->kv.h_pages, ix_pb),
      p[n++] = state_part(ss->ixr[k], sb.ix_ring);
  }
  /* the MTP head's: its cache, indexer and pending h - a state taken back drafts as the conversation never set aside
     did. without them the head's attention reads the rows another conversation's seeding left (it has no lower bound:
     every position from 0) */
  if (f->mtp)
    p[n++] = state_part_paged(f->mkc_pool, (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb),
    p[n++] = state_part_paged(f->mvc_pool, (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb),
    p[n++] = state_part_paged(f->mixk_pool, (uint64_t)(pos / g->ix_ratio) * sb.ix_block, s->kv.h_pages, ix_pb),
    p[n++] = state_part(s->mixr, sb.ix_ring),
    p[n++] = state_part(s->pend, (uint64_t)g->hc * g->n_embd * sizeof(float));
  return n;
}

static uint64_t bytes_at(const Q4xSeq *s, int32_t pos)
{
  Part p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, parts(s, pos, p));
}

uint64_t q4x_compute_identity(const Q4xForward *f)
{
  if (!f)
    return 0;
  const Q4xGeometry *g = &f->w->geo;
  uint64_t h = fnv_u64(STATE_VERSION, FNV_SEED);
  const uint64_t dims[] = {(uint64_t)g->n_layers, (uint64_t)g->n_embd, (uint64_t)g->hc,
                           (uint64_t)g->ssm_v_heads, (uint64_t)g->ssm_state, (uint64_t)g->ssm_groups,
                           (uint64_t)g->ssm_inner, (uint64_t)g->ssm_conv, (uint64_t)g->n_kv_heads,
                           (uint64_t)g->head_dim, (uint64_t)g->ple_conv, (uint64_t)g->ple_ngram, Q4X_MAX_NGRAM,
                           (uint64_t)g->ix_ratio, (uint64_t)g->ix_heads, (uint64_t)g->ix_top_k};
  h = fnv(dims, sizeof dims, h);
  for (int l = 0; l < g->n_layers; l++)
    h = fnv_u64(g->recurrent[l], h);
  h = fnv(&f->rope, sizeof f->rope, h); /* YaRN's or the plain rotation: another context's numbers another model's */
  if (f->mtp) /* a head's cache in the state (parts()): its file's */
    for (int i = 0; i < f->mtp->model->n_files; i++)
      h = fnv_file(f->mtp->model->paths[i], fnv_u64(0x4d5450ull, h));
  if (f->npu) /* the NPU's sums its own, its static expert set by share (q4x_forward_npu): another's states */
  {
    uint32_t share;
    memcpy(&share, &f->npu_share, sizeof share);
    h = fnv_u64(0x4e50553200000000ull | share, h);
  }
  if (f->int4)
    h = fnv_u64(0x5734413400000001ull | (f->w4a4_experts ? 2ull : 0ull), h);
  const Gguf *files[3] = {f->w->model, f->w->table, f->w->overlay}; /* external table / overlay: another model's states */
  for (int k = 0; k < 3; k++)
    if (files[k])
      for (int i = 0; i < files[k]->n_files; i++) /* each file: fnv.h's fnv_file */
        h = fnv_file(files[k]->paths[i], h);
  return recur_identity(f->recur, h); /* a looped forward's: its adapter's files and knobs (nothing without one) */
}

uint64_t q4x_identity(const Q4xForward *f) { return f ? f->identity : 0; }

bool q4x_drain_streams(const Q4xForward *f)
{
  bool ok = gpu_stream_drain(NULL) && (!f || !f->s2 || gpu_stream_drain(f->s2));
  if (f && f->n_stages > 1u)
  {
    for (uint32_t d = 1; d < f->n_stages; d++)
    {
      const Q4xForward *st = f->stages[d];
      if (!st)
        continue;
      if (hipSetDevice(st->device_id) != hipSuccess || !gpu_stream_drain(NULL) ||
          (st->s2 && !gpu_stream_drain(st->s2)))
        ok = false;
      else
        ((Q4xForward *)st)->st_busy = false;
    }
    (void)hipSetDevice(f->device_id);
  }
  if (ok && f)
    ((Q4xForward *)f)->st_busy = false;
  return ok;
}

bool q4x_seq_reset(Q4xSeq *s)
{
  const Q4xForward *f = s->f;
  const Q4xGeometry *g = &f->w->geo;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  bool ok = q4x_drain_streams(f); /* wait for any async GPU seed before releasing pages or zeroing state */
  kv_pool_release(f->kv_pool, &s->kv);
  s->cur = 0, s->back = 0; /* slot 0 the latest, zeroed: the others not read until a step writes them */
  ok = ok && hipMemset(s->ple_hist, 0, sb.ple) == hipSuccess &&
       (!s->mixr || hipMemset(s->mixr, 0, sb.ix_ring) == hipSuccess) &&
       (!s->pend || hipMemset(s->pend, 0, (uint64_t)g->hc * (uint64_t)g->n_embd * sizeof(float)) == hipSuccess);
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; ok && d < ns; d++)
  {
    const Q4xForward *st = f->stages[d] ? f->stages[d] : f;
    Q4xSeq *ss = s->stage_seq[d] ? s->stage_seq[d] : s;
    if (ns > 1u && hipSetDevice(st->device_id) != hipSuccess)
    {
      ok = false;
      break;
    }
    ss->pos = 0, ss->cur = 0, ss->back = 0, ss->kv_synced = 0;
    for (int k = 0; ok && k < st->n_slots; k++)
    {
      const int l = q4x_slot_layer(st, k);
      if (l < st->layer_lo || l >= st->layer_hi)
        continue;
      ok = g->recurrent[l]
               ? (hipMemset(ss->ssm[k], 0, sb.ssm) == hipSuccess && hipMemset(ss->conv[k], 0, sb.conv) == hipSuccess)
               : (hipMemset(ss->ixr[k], 0, sb.ix_ring) == hipSuccess);
    }
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
  s->pos = 0, s->n_last = 0, s->prompt_end = 0;
  memset(s->last, 0, sizeof s->last);
  memset(&s->mring, 0, sizeof s->mring), s->step_mpos = NULL;
  s->pend_pos = -1, s->step_n = 0, s->mtp_own = 0, s->mtp_seed_from = -1, s->mtp_seed_gen = 0; /* the head: nothing pending, no step */
  df_cursor_reset(&s->df, 0, ++s->f->df_gen_next);                        /* the drafter: no context */
  s->broken = !ok;                                                        /* a reset that failed leaves it refused */
  return ok;
}

bool q4x_seq_draft_ready(const Q4xSeq *s)
{
  if (!s || !s->f || s->broken)
    return false;
  if (s->f->df)
    return s->df.pos == s->pos;
  return s->f->mtp != NULL;
}

uint64_t q4x_seq_state_bytes(const Q4xSeq *s) { return s ? bytes_at(s, s->pos) : 0; }

/* a loaded ring's cells below pos each at positions 0 .. its cell (an image's rows never run ahead of their cells) */
static bool ring_ok(const MropeRing *r, int32_t pos)
{
  const int32_t c0 = pos > MROPE_RING ? pos - MROPE_RING : 0;
  for (int32_t c = c0; c < pos; c++)
    for (int a = 0; a < MROPE_AXES; a++)
      if (r->at[(uint32_t)c % MROPE_RING][a] < 0 || r->at[(uint32_t)c % MROPE_RING][a] > c)
        return false;
  return true;
}

void q4x_seq_positions(const Q4xSeq *s, int32_t c0, uint32_t n, MropePos *out)
{
  if (s && out)
    mrope_cells(&s->mring, c0, n, out);
}

static void fill_meta(const Q4xSeq *s, int32_t *pos, int32_t *n_last, int32_t last[Q4X_MAX_NGRAM], int32_t *pend_pos,
                      MropeRing *mring)
{
  *pos = s->pos;
  *n_last = s->n_last < Q4X_MAX_NGRAM ? s->n_last : Q4X_MAX_NGRAM;
  *pend_pos = s->f->mtp ? s->pend_pos : -1;
  memcpy(last, s->last, Q4X_MAX_NGRAM * sizeof *last);
  *mring = s->mring;
}

static const char *check_meta(const Q4xSeq *s, int32_t pos, int32_t n_last, const int32_t last[Q4X_MAX_NGRAM],
                              int32_t pend_pos, const MropeRing *mring)
{
  if (n_last < 0 || n_last > Q4X_MAX_NGRAM || n_last > pos || pend_pos < -1 || pend_pos >= pos ||
      (!s->f->mtp && pend_pos != -1) || !ring_ok(mring, pos))
    return "fields out of range";
  return state_tokens_check(last, n_last, (uint32_t)s->f->w->geo.n_vocab);
}

bool q4x_seq_save_to(const Q4xSeq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !sink)
    return osmos_fail(err, "no sequence or sink");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another");
  if (s->f->mtp && s->mtp_own < s->pos && !q4x_mtp_own_rows(s->f, (Q4xSeq *)s, s->pos))
    return osmos_fail(err, "a GPU call failed (zeroing unowned MTP rows before save)");
  if (!q4x_drain_streams(s->f))
    return osmos_fail(err, "a GPU call failed (before the state's save)");
  Header h;
  memset(&h, 0, sizeof h);
  h.magic = STATE_MAGIC, h.version = STATE_VERSION, h.identity = q4x_identity(s->f);
  fill_meta(s, &h.pos, &h.n_last, h.last, &h.pend_pos, &h.mring);
  Part p[MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, parts(s, s->pos, p), sink, ctx, NULL, s->f->ledger);
  return !why || osmos_fail(err, "%s", why);
}

bool q4x_seq_reset_to(Q4xSeq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  return !s ? osmos_fail(err, "no sequence") : q4x_seq_reset(s) || osmos_fail(err, "the sequence's reset: a GPU call failed");
}

static bool refuse(Q4xSeq *s, char *err, const char *why)
{
  q4x_seq_reset(s);
  return osmos_fail(err, "%s", why);
}

bool q4x_seq_load_from(Q4xSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (s && s->f)
    s->f->kv_full = false;
  if (!s || !src)
    return osmos_fail(err, "no sequence or source");
  Header h;
  s->prompt_end = 0; /* the loaded conversation's prompt: told again (q4x_seq_prompt) */
  memset(s->last, 0, sizeof s->last);
  if (bytes < sizeof h + sizeof(uint64_t))
    return refuse(s, err, "a state shorter than its header");
  if (!src(ctx, &h, sizeof h))
    return refuse(s, err, "the source failed (the state's header)");
  const char *bad = state_head_check(h.magic, STATE_MAGIC, h.version, STATE_VERSION, h.identity, q4x_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx)))
    return refuse(s, err, bad);
  if (bytes != bytes_at(s, h.pos))
    return refuse(s, err, "a state whose fields are out of range, or not its position's size");
  if ((bad = check_meta(s, h.pos, h.n_last, h.last, h.pend_pos, &h.mring)))
    return refuse(s, err, bad);
  if (!q4x_drain_streams(s->f))
    return refuse(s, err, "a GPU call failed (before the state's load)");
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, NULL, &s->f->kv_full, err))
    return (void)q4x_seq_reset(s), false;
  Part p[MAX_PARTS];
  s->cur = 0, s->back = 0; /* loaded into slot 0, nothing behind it */
  const char *why = state_parts_load(&h, sizeof h, p, parts(s, h.pos, p), src, ctx, NULL, s->f->ledger);
  if (why) /* (the parts part written: the reset makes the sequence empty) */
    return refuse(s, err, why);
  s->pos = h.pos, s->n_last = h.n_last;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d])
      s->stage_seq[d]->pos = s->pos, s->stage_seq[d]->cur = 0, s->stage_seq[d]->back = 0,
      s->stage_seq[d]->kv_synced = 0;
  s->pend_pos = h.pend_pos, s->step_n = 0; /* the head's cache the state's (parts()); its last step's taps not */
  s->mtp_own = s->f->mtp ? h.pos : 0, s->mtp_seed_from = -1, s->mtp_seed_gen = 0;
  df_cursor_reset(&s->df, s->pos, ++s->f->df_gen_next); /* the drafter's rings are not the state's: its context starts here */
  memcpy(s->last, h.last, sizeof h.last);
  s->mring = h.mring, s->step_mpos = NULL;
  s->broken = false;
  return true;
}

uint32_t q4x_seq_reach(const Q4xSeq *s) { return s && !s->broken ? s->back : 0; } /* (a broken one's rollback refused:
                                                                                       its reach none) */

void q4x_seq_fail(Q4xSeq *s)
{
  if (s)
    s->broken = true;
}

bool q4x_seq_rollback(Q4xSeq *s, uint32_t n)
{
  if (!s || s->broken || n > s->back)
    return false;
  if (!n)
    return true;
  if (s->f->st_busy && !q4x_drain_streams(s->f))
    return false;
  const int keep = (int)(sizeof s->last / sizeof *s->last);
  memmove(s->last, s->last + n, (size_t)(keep - (int)n) * sizeof *s->last);
  s->n_last = s->n_last > (int)n ? s->n_last - (int)n : 0;
  s->pos -= (int32_t)n, s->back -= n;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  if (s->f->df && s->df.pos > s->pos)
    (void)df_cursor_rewind(&s->df, s->f->df_ring, s->pos, ++s->f->df_gen_next);
  if (s->pend_pos >= s->pos)
    s->pend_pos = -1;
  if (s->mtp_own > s->pos)
    s->mtp_own = s->pos;
  s->mtp_seed_from = -1, s->mtp_seed_gen = 0;
  s->cur = (s->cur + Q4X_SLOTS - n) % Q4X_SLOTS;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d])
    {
      s->stage_seq[d]->pos = s->pos, s->stage_seq[d]->cur = s->cur, s->stage_seq[d]->back = s->back;
      if (s->stage_seq[d]->kv_synced > s->kv.n_pages)
        s->stage_seq[d]->kv_synced = s->kv.n_pages;
    }
  return true;
}

/* a mark (forward.h): a header, then the parts a later token changes - the n-gram conv history, each DeltaNet's state
   and conv history, each attention layer's raw keys' ring - in parts()'s order */
#define MARK_MAGIC 0x4b4d3451u /* "Q4MK" */

typedef struct MarkHeader
{
  uint32_t magic, version; /* a mark the model's, as every family's */
  uint64_t identity;
  int32_t pos, n_last;
  int32_t last[Q4X_MAX_NGRAM];
  int32_t pend_pos, pad; /* the head's pending h's (-1: none) */
  uint64_t df_gen;       /* the sequence's DFlash2 ring lineage at the mark */
  MropeRing mring;       /* the last cells' rotary positions */
} MarkHeader;

static int mark_parts(const Q4xSeq *s, Part *p)
{
  const Q4xGeometry *g = &s->f->w->geo;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  int n = 0;
  p[n++] = state_part((uint8_t *)s->ple_hist + s->cur * sb.ple, sb.ple);
  for (int k = 0; k < s->f->n_slots; k++)
  {
    const int l = q4x_slot_layer(s->f, k);
    uint32_t sd = 0;
    (void)q4x_mgpu_stage_for_layer(s->f, l, &sd);
    const Q4xSeq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    if (g->recurrent[l])
      p[n++] = state_part((uint8_t *)ss->ssm[k] + s->cur * sb.ssm, sb.ssm),
      p[n++] = state_part((uint8_t *)ss->conv[k] + s->cur * sb.conv, sb.conv);
    else
      p[n++] = state_part(ss->ixr[k], sb.ix_ring);
  }
  if (s->f->mtp) /* the head's raw keys' ring and pending h: later tokens change them (its cache rows below the mark they
                    do not - the same conversation's) */
    p[n++] = state_part(s->mixr, sb.ix_ring), p[n++] = state_part(s->pend, (uint64_t)g->hc * g->n_embd * sizeof(float));
  return n;
}

uint64_t q4x_seq_mark_bytes(const Q4xSeq *s)
{
  if (!s)
    return 0;
  Part p[MAX_PARTS];
  return state_parts_bytes(sizeof(MarkHeader), p, mark_parts(s, p)) - sizeof(uint64_t); /* a mark has no sum */
}

bool q4x_seq_mark_save(const Q4xSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !out || bytes != q4x_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark's room not its size");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its states part written): no mark of it");
  if (!q4x_drain_streams(s->f))
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  MarkHeader h;
  memset(&h, 0, sizeof h);
  h.magic = MARK_MAGIC, h.version = STATE_VERSION, h.identity = q4x_identity(s->f), h.df_gen = df_cursor_mark_gen(&s->df, s->pos);
  fill_meta(s, &h.pos, &h.n_last, h.last, &h.pend_pos, &h.mring);
  memcpy(out, &h, sizeof h);
  Part p[MAX_PARTS];
  const char *why = state_parts_to_host(p, mark_parts(s, p), (uint8_t *)out + sizeof h);
  return !why || osmos_fail(err, "%s", why);
}

bool q4x_seq_mark_load(Q4xSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !in || bytes != q4x_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark not its size");
  MarkHeader h;
  memcpy(&h, in, sizeof h);
  const char *bad = state_head_check(h.magic, MARK_MAGIC, h.version, STATE_VERSION, h.identity, q4x_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos))) /* (a mark at or below the sequence's position) */
    return osmos_fail(err, "%s", bad);
  if ((bad = check_meta(s, h.pos, h.n_last, h.last, h.pend_pos, &h.mring)))
    return osmos_fail(err, "a mark whose %s", bad);
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  if (!q4x_drain_streams(s->f)) /* its states not still being read */
    return osmos_fail(err, "a GPU call failed (before the mark's load)");
  s->cur = 0, s->back = 0; /* into slot 0, nothing behind it (as a load) */
  Part p[MAX_PARTS];
  if (state_parts_from_host(p, mark_parts(s, p), (const uint8_t *)in + sizeof h))
  {
    q4x_seq_reset(s);
    return osmos_fail(err, "a GPU copy failed (the mark's load): the sequence emptied");
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  s->pos = h.pos, s->n_last = h.n_last, s->prompt_end = 0;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d])
    {
      s->stage_seq[d]->pos = s->pos, s->stage_seq[d]->cur = 0, s->stage_seq[d]->back = 0;
      if (s->stage_seq[d]->kv_synced > s->kv.n_pages)
        s->stage_seq[d]->kv_synced = s->kv.n_pages;
    }
  memcpy(s->last, h.last, sizeof h.last);
  s->mring = h.mring, s->step_mpos = NULL;
  s->pend_pos = h.pend_pos < h.pos ? h.pend_pos : -1, s->step_n = 0; /* the head's as at the mark (mark_parts) */
  s->mtp_own = s->mtp_own < h.pos ? s->mtp_own : h.pos, s->mtp_seed_from = -1, s->mtp_seed_gen = 0;
  (void)df_cursor_mark_restore(&s->df, s->f->df ? s->f->df_ring : 0u, s->pos, h.df_gen, ++s->f->df_gen_next);
  return true;
}
