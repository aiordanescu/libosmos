#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/gpu/state_seq.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"
#include "osmos/err.h"

/* a sequence as one byte string (osmos/q4x/forward.h, q4x_seq_save): a header, the n-gram layer's conv history,
   each state slot's own (each layer's, then a looped core's passes' past them) - a DeltaNet's state and conv history,
   an attention's cache rows below the position, keys then values, then its indexer's pooled keys below the
   position's blocks and its raw keys' ring - then a checksum */

#define STATE_MAGIC 0x53583451u /* "Q4XS" */
#define STATE_VERSION 6u /* 2: the attention cache in Q8_0; 3: QSA's pooled keys and ring; 4: the MTP head's
                            cache, indexer and pending h (a forward with a head: its identity says so); 5: the last
                            cells' rotary positions (images: osmos/model/mrope.h); 6: widened Q4X_IX_RING for MTP
                            draft+rollback safety */
#define MARK_MAGIC 0x4b4d3451u /* "Q4MK" */
#define MARK_VERSION 7u        /* 6: trailing 8-byte StatePartsHash checksum; 7: widened Q4X_IX_RING */

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos, n_last;
  int32_t last[Q4X_MAX_NGRAM];
  int32_t pend_pos, pad; /* the head's pending h's position (-1: none) */
  MropeRing mring;       /* the last cells' rotary positions */
} Header;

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

typedef StatePart Part;

#define MAX_PARTS (1 + 4 * Q4X_MAX_STATES + 5)

_Static_assert(sizeof(Header) <= STATE_SEQ_MAX_HEAD, "Q4X Header fits STATE_SEQ_MAX_HEAD");
_Static_assert(sizeof(MarkHeader) <= STATE_SEQ_MAX_HEAD, "Q4X MarkHeader fits STATE_SEQ_MAX_HEAD");
_Static_assert(MAX_PARTS <= STATE_SEQ_MAX_PARTS, "Q4X MAX_PARTS fits STATE_SEQ_MAX_PARTS");

/* the parts of a sequence at position pos (slot `cur`), in the string's order: their count */
static int parts(const Q4xSeq *s, int32_t pos, uint32_t cur, Part *p)
{
  const Q4xForward *f = s->f;
  const Q4xGeometry *g = &f->w->geo;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const uint64_t kv_pb = KV_PAGE_TOKENS * sb.kv_row;
  const uint64_t ix_pb = (KV_PAGE_TOKENS / (uint64_t)g->ix_ratio) * sb.ix_block;
  const int dev0 = f->n_stages > 1u ? f->device_id : -1;
  int n = 0;
  p[n++] = state_part_dev((uint8_t *)s->ple_hist + cur * sb.ple, sb.ple, dev0);
  for (int k = 0; k < f->n_slots; k++)
  {
    const int l = q4x_slot_layer(f, k);
    uint32_t sd = 0;
    const Q4xForward *st = q4x_mgpu_stage_for_layer(f, l, &sd);
    const Q4xSeq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    const int dev = f->n_stages > 1u ? st->device_id : -1;
    if (g->recurrent[l])
      p[n++] = state_part_dev((uint8_t *)ss->ssm[k] + cur * sb.ssm, sb.ssm, dev),
      p[n++] = state_part_dev((uint8_t *)ss->conv[k] + cur * sb.conv, sb.conv, dev);
    else
      p[n++] = state_part_paged_dev(st->kc_pool[k], (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb, dev),
      p[n++] = state_part_paged_dev(st->vc_pool[k], (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb, dev),
      p[n++] = state_part_paged_dev(st->ixk_pool[k], (uint64_t)(pos / g->ix_ratio) * sb.ix_block, s->kv.h_pages, ix_pb,
                                    dev),
      p[n++] = state_part_dev(ss->ixr[k], sb.ix_ring, dev);
  }
  /* the MTP head's: its cache, indexer and pending h - a state taken back drafts as the conversation never set aside
     did. without them the head's attention reads the rows another conversation's seeding left (it has no lower bound:
     every position from 0) */
  if (f->mtp)
    p[n++] = state_part_paged_dev(f->mkc_pool, (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb, dev0),
    p[n++] = state_part_paged_dev(f->mvc_pool, (uint64_t)pos * sb.kv_row, s->kv.h_pages, kv_pb, dev0),
    p[n++] = state_part_paged_dev(f->mixk_pool, (uint64_t)(pos / g->ix_ratio) * sb.ix_block, s->kv.h_pages, ix_pb, dev0),
    p[n++] = state_part_dev(s->mixr, sb.ix_ring, dev0),
    p[n++] = state_part_dev(s->pend, (uint64_t)g->hc * g->n_embd * sizeof(float), dev0);
  return n;
}

static int mark_parts(const Q4xSeq *s, uint32_t cur, Part *p)
{
  const Q4xForward *f = s->f;
  const Q4xGeometry *g = &f->w->geo;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const int dev0 = f->n_stages > 1u ? f->device_id : -1;
  int n = 0;
  p[n++] = state_part_dev((uint8_t *)s->ple_hist + cur * sb.ple, sb.ple, dev0);
  for (int k = 0; k < f->n_slots; k++)
  {
    const int l = q4x_slot_layer(f, k);
    uint32_t sd = 0;
    const Q4xForward *st = q4x_mgpu_stage_for_layer(f, l, &sd);
    const Q4xSeq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    const int dev = f->n_stages > 1u ? st->device_id : -1;
    if (g->recurrent[l])
      p[n++] = state_part_dev((uint8_t *)ss->ssm[k] + cur * sb.ssm, sb.ssm, dev),
      p[n++] = state_part_dev((uint8_t *)ss->conv[k] + cur * sb.conv, sb.conv, dev);
    else
      p[n++] = state_part_dev(ss->ixr[k], sb.ix_ring, dev);
  }
  if (f->mtp) /* the head's raw keys' ring and pending h: later tokens change them (its cache rows below the mark they
                 do not - the same conversation's) */
    p[n++] = state_part_dev(s->mixr, sb.ix_ring, dev0),
    p[n++] = state_part_dev(s->pend, (uint64_t)g->hc * g->n_embd * sizeof(float), dev0);
  return n;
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
  if (f->dq_mode != OSMOS_DQ_NONE)
  {
    uint32_t nq5 = 0, nq8 = 0, hits = 0;
    for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
      if (f->stages[d])
        nq5 += f->stages[d]->dq_stats.n_q5k, nq8 += f->stages[d]->dq_stats.n_q8,
            hits += f->stages[d]->dq_stats.calib_hits;
    if (nq5 || nq8)
    {
      h = fnv_u64(0x4451000000000000ull | ((uint64_t)f->dq_mode << 32) | ((uint64_t)nq5 << 16) | nq8, h);
      if (f->has_calib && hits > 0)
        h = fnv_u64(f->calib_id, h);
    }
  }
  const Gguf *files[3] = {f->w->model, f->w->table, f->w->overlay}; /* external table / overlay: another model's states */
  for (int k = 0; k < 3; k++)
    if (files[k])
      for (int i = 0; i < files[k]->n_files; i++) /* each file: fnv.h's fnv_file */
        h = fnv_file(files[k]->paths[i], h);
  h = recur_identity(f->recur, h); /* a looped forward's: its adapter's files and knobs (nothing without one) */
  if (f->ad.dev_rows)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

uint64_t q4x_identity(const Q4xForward *f) { return f ? f->identity : 0; }

bool q4x_drain_streams(const Q4xForward *f)
{
  if (!f)
    return gpu_stream_drain(NULL);
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  MgpuStageStream st[OSMOS_MAX_GPUS];
  uint32_t n = 0;
  for (uint32_t d = 0; d < ns && d < OSMOS_MAX_GPUS; d++)
  {
    const Q4xForward *s = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (s)
      st[n++] = (MgpuStageStream){s->device_id, s->s0, s->s2};
  }
  const bool ok = mgpu_drain_all(st, n);
  if (ok)
    for (uint32_t d = 0; d < ns && d < OSMOS_MAX_GPUS; d++)
    {
      Q4xForward *s = (Q4xForward *)(f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL));
      if (s)
        s->st_busy = false;
    }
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

static bool q4x_s_broken(const void *seq) { return ((const Q4xSeq *)seq)->broken; }
static bool q4x_s_drain(const void *seq) { return q4x_drain_streams(((const Q4xSeq *)seq)->f); }
static void q4x_s_reset(void *seq) { (void)q4x_seq_reset((Q4xSeq *)seq); }

static bool q4x_s_pre_save(const void *seq, bool is_mark, char err[OSMOS_ERR])
{
  const Q4xSeq *s = seq;
  if (!is_mark && !s->broken && s->f->mtp && s->mtp_own < s->pos && !q4x_mtp_own_rows(s->f, (Q4xSeq *)s, s->pos))
    return osmos_fail(err, "a GPU call failed (zeroing unowned MTP rows before save)");
  return true;
}

static void q4x_s_fill_head(const void *seq, void *head, bool is_mark)
{
  const Q4xSeq *s = seq;
  if (is_mark)
  {
    MarkHeader *h = head;
    h->magic = MARK_MAGIC, h->version = MARK_VERSION, h->identity = q4x_identity(s->f);
    h->df_gen = df_cursor_mark_gen(&s->df, s->pos);
    fill_meta(s, &h->pos, &h->n_last, h->last, &h->pend_pos, &h->mring);
  }
  else
  {
    Header *h = head;
    h->magic = STATE_MAGIC, h->version = STATE_VERSION, h->identity = q4x_identity(s->f);
    fill_meta(s, &h->pos, &h->n_last, h->last, &h->pend_pos, &h->mring);
  }
}

static const char *q4x_s_check_head(const void *seq, const void *head, bool is_mark)
{
  const Q4xSeq *s = seq;
  if (is_mark)
  {
    const MarkHeader *h = head;
    const char *bad = state_head_check(h->magic, MARK_MAGIC, h->version, MARK_VERSION, h->identity, q4x_identity(s->f));
    if ((bad = bad ? bad : state_pos_check(h->pos, (uint32_t)s->pos)))
      return bad;
    return check_meta(s, h->pos, h->n_last, h->last, h->pend_pos, &h->mring);
  }
  const Header *h = head;
  const char *bad = state_head_check(h->magic, STATE_MAGIC, h->version, STATE_VERSION, h->identity, q4x_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h->pos, s->f->max_ctx)))
    return bad;
  return check_meta(s, h->pos, h->n_last, h->last, h->pend_pos, &h->mring);
}

static int32_t q4x_s_head_pos(const void *head, bool is_mark)
{
  return is_mark ? ((const MarkHeader *)head)->pos : ((const Header *)head)->pos;
}

static int q4x_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *out, int cap)
{
  (void)cap;
  const Q4xSeq *s = seq;
  const uint32_t cur = for_load ? 0u : s->cur;
  if (is_mark)
    return mark_parts(s, cur, out);
  return parts(s, ((const Header *)head)->pos, cur, out);
}

static KvSeqPages *q4x_s_kv(void *seq) { return &((Q4xSeq *)seq)->kv; }

static void q4x_s_commit(void *seq, const void *head, bool is_mark)
{
  Q4xSeq *s = seq;
  s->cur = 0, s->back = 0;
  s->prompt_end = 0; /* the loaded/marked conversation's prompt: told again (q4x_seq_prompt) */
  if (is_mark)
  {
    const MarkHeader *h = head;
    s->pos = h->pos, s->n_last = h->n_last;
    for (uint32_t d = 1; d < s->f->n_stages; d++)
      if (s->stage_seq[d])
        s->stage_seq[d]->pos = s->pos, s->stage_seq[d]->cur = 0, s->stage_seq[d]->back = 0;
    q4x_clamp_kv_synced(s);
    memcpy(s->last, h->last, sizeof h->last);
    s->mring = h->mring, s->step_mpos = NULL;
    s->pend_pos = h->pend_pos < h->pos ? h->pend_pos : -1, s->step_n = 0;
    s->mtp_own = s->mtp_own < h->pos ? s->mtp_own : h->pos, s->mtp_seed_from = -1, s->mtp_seed_gen = 0;
    (void)df_cursor_mark_restore(&s->df, s->f->df ? s->f->df_ring : 0u, s->pos, h->df_gen, ++s->f->df_gen_next);
  }
  else
  {
    const Header *h = head;
    s->pos = h->pos, s->n_last = h->n_last;
    for (uint32_t d = 1; d < s->f->n_stages; d++)
      if (s->stage_seq[d])
        s->stage_seq[d]->pos = s->pos, s->stage_seq[d]->cur = 0, s->stage_seq[d]->back = 0,
        s->stage_seq[d]->kv_synced = 0;
    s->pend_pos = h->pend_pos, s->step_n = 0;
    s->mtp_own = s->f->mtp ? h->pos : 0, s->mtp_seed_from = -1, s->mtp_seed_gen = 0;
    df_cursor_reset(&s->df, s->pos, ++s->f->df_gen_next);
    memcpy(s->last, h->last, sizeof h->last);
    s->mring = h->mring, s->step_mpos = NULL;
    s->broken = false;
  }
}

static StateSeqOps q4x_state_ops(const Q4xSeq *s)
{
  Q4xForward *f = s ? s->f : NULL;
  return (StateSeqOps){
      .state_head_bytes = sizeof(Header),
      .mark_head_bytes = sizeof(MarkHeader),
      .stream = f ? f->s0 : NULL,
      .ledger = f ? f->ledger : NULL,
      .kv_pool = f ? f->kv_pool : NULL,
      .kv_full = f ? &f->kv_full : NULL,
      .is_broken = q4x_s_broken,
      .drain = q4x_s_drain,
      .reset = q4x_s_reset,
      .pre_save = q4x_s_pre_save,
      .fill_head = q4x_s_fill_head,
      .check_head = q4x_s_check_head,
      .head_pos = q4x_s_head_pos,
      .parts = q4x_s_parts,
      .seq_kv = q4x_s_kv,
      .commit = q4x_s_commit,
  };
}

uint64_t q4x_seq_state_bytes(const Q4xSeq *s)
{
  const StateSeqOps ops = q4x_state_ops(s);
  return state_seq_bytes(&ops, s, false);
}

bool q4x_seq_save_to(const Q4xSeq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = q4x_state_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool q4x_seq_reset_to(Q4xSeq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  return !s ? osmos_fail(err, "no sequence") : q4x_seq_reset(s) || osmos_fail(err, "the sequence's reset: a GPU call failed");
}

bool q4x_seq_load_from(Q4xSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = q4x_state_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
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
      s->stage_seq[d]->pos = s->pos, s->stage_seq[d]->cur = s->cur, s->stage_seq[d]->back = s->back;
  q4x_clamp_kv_synced(s);
  return true;
}

uint64_t q4x_seq_mark_bytes(const Q4xSeq *s)
{
  const StateSeqOps ops = q4x_state_ops(s);
  return state_seq_bytes(&ops, s, true);
}

bool q4x_forward_can_mark_back(const Q4xForward *f) { return f && !f->vision; }

bool q4x_seq_mark_save(const Q4xSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = q4x_state_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool q4x_seq_mark_save_back(const Q4xSeq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!back)
    return q4x_seq_mark_save(s, out, bytes, err);
  osmos_clear(err);
  if (!s || !out)
    return osmos_fail(err, "no sequence, or no mark buffer");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): no mark of it");
  const Q4xForward *f = s->f;
  if (f->vision)
    return osmos_fail(err, "q4x: mark_save_back unsupported on vision forward");
  if (s->pos <= 0 || back > s->back || back >= (uint32_t)s->pos)
    return osmos_fail(err, "q4x: mark_save_back past rollback reach");
  const int32_t pos = s->pos - (int32_t)back;
  if (f->mtp && s->pend_pos >= pos)
    return osmos_fail(err, "q4x: MTP pending state past mark target");
  MarkHeader h;
  memset(&h, 0, sizeof h);
  h.magic = MARK_MAGIC, h.version = MARK_VERSION, h.identity = q4x_identity(f);
  h.pos = pos;
  const int nl = s->n_last > (int)back ? s->n_last - (int)back : 0;
  h.n_last = nl < Q4X_MAX_NGRAM ? nl : Q4X_MAX_NGRAM;
  if (h.n_last > 0)
    memcpy(h.last, s->last + back, (size_t)h.n_last * sizeof *h.last);
  h.pend_pos = f->mtp ? s->pend_pos : -1;
  h.df_gen = df_cursor_mark_gen(&s->df, pos);
  const int32_t c0 = pos > MROPE_RING ? pos - MROPE_RING : 0;
  for (int32_t c = c0; c < pos; c++)
    for (int a = 0; a < MROPE_AXES; a++)
      h.mring.at[(uint32_t)c % MROPE_RING][a] = c;
  const uint32_t cur = (s->cur + Q4X_SLOTS - back) % Q4X_SLOTS;
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = mark_parts(s, cur, p);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS || bytes != state_parts_bytes(sizeof h, p, n))
    return osmos_fail(err, "a mark's room not its size");
  if (!q4x_s_drain(s))
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  const char *why = state_parts_mark_save(&h, sizeof h, p, n, out, bytes, f->s0);
  return !why || osmos_fail(err, "%s", why);
}

bool q4x_seq_mark_load(Q4xSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = q4x_state_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
