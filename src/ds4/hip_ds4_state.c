/* DeepSeek-V4.1 sequence state and lightweight mark serialization (forward.h: seq_save_to, seq_load_from,
   seq_mark_save, seq_mark_load, forward_identity) */
#include <string.h>

#include "ds4_draft_impl.h"
#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/gpu/state_seq.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x51425553u /* "SUBQ" */
#define MARK_MAGIC 0x4B345344u  /* "DS4K" */
#define STATE_LAST (ENGRAM_MAX_NGRAM + SEQ_MAX_BACK)
#define MAX_PARTS (WEIGHTS_MAX_LAYERS * 8 + FWD_MAX_RINGS * 2 + 1)

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos, prompt_end, dec_from, n_last;
  int32_t last[STATE_LAST];
  uint32_t has_dring, ahead;
} Header;

_Static_assert(sizeof(Header) <= STATE_SEQ_MAX_HEAD, "DS4 Header fits STATE_SEQ_MAX_HEAD");
_Static_assert(MAX_PARTS <= STATE_SEQ_MAX_PARTS, "DS4 MAX_PARTS fits STATE_SEQ_MAX_PARTS");

uint64_t fwd_compute_identity(const Forward *f)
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
  const int n = f->w->n_files + (f->w->engram ? f->w->engram->n_files : 0);
  for (int i = 0; i < n; i++)
  {
    const char *p = i < f->w->n_files ? f->w->paths[i] : f->w->engram->paths[i - f->w->n_files];
    h = fnv_file(p, h);
  }
  h = fwd_recur_identity(f, h);
  if (f->npu)
  {
    uint32_t share;
    memcpy(&share, &f->npu_share, sizeof share);
    h = fnv_u64(0x4e50553200000000ull | share, h);
  }
  if (f->keep && f->live)
  {
    h = fnv_u64(0x4b45455000000000ull | f->keep, h);
    h = fnv(f->live, (size_t)f->n_layers * (size_t)g->n_experts, h);
  }
  if (f->int4)
    h = fnv_u64(f->w4a4_experts ? 0x57344558ull : 0x5734444eull, h);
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
  if (f->ad.dev_rows)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

uint64_t forward_identity(const Forward *f) { return f ? f->identity : 0; }

static void header_fill(const Seq *s, uint32_t magic, Header *h)
{
  memset(h, 0, sizeof *h);
  h->magic = magic, h->version = SEQ_STATE_VERSION, h->identity = forward_identity(s->f);
  h->pos = s->pos, h->prompt_end = s->prompt_end, h->dec_from = s->dec_from, h->n_last = s->n_last;
  memcpy(h->last, s->last, sizeof h->last);
  h->has_dring = seq_draft_ready(s);
  h->ahead = (uint32_t)(s->hi - s->pos);
}

static const char *header_check(const Forward *f, const Header *h, uint32_t magic, uint32_t max_pos)
{
  const char *bad = state_head_check(h->magic, magic, h->version, SEQ_STATE_VERSION, h->identity, forward_identity(f));
  if ((bad = bad ? bad : state_pos_check(h->pos, max_pos)))
    return bad;
  /* H3: validate per-field and cross-field invariants */
  if (h->prompt_end < 0 || (uint32_t)h->prompt_end > f->max_ctx || h->dec_from < 0 || h->dec_from > h->pos ||
      h->n_last < 0 || h->n_last > STATE_LAST || h->n_last > h->pos || h->has_dring > 1 ||
      (h->has_dring && !h->pos) || (h->has_dring && !f->drafter) || h->ahead > SEQ_MAX_BACK)
    return magic == MARK_MAGIC ? "a mark whose fields are out of range" : "a state whose fields are out of range";
  return state_tokens_check(h->last, h->n_last, (uint32_t)f->g->n_vocab);
}

static void header_restore(Seq *s, const Header *h)
{
  const Forward *f = s->f;
  s->pos = h->pos;
  s->prompt_end = h->prompt_end < h->pos ? h->prompt_end : h->pos;
  s->dec_from = h->dec_from, s->n_last = h->n_last, s->staged = 0, s->hi = h->pos + (int32_t)h->ahead;
  s->dseeded = h->has_dring;
  s->dhi = h->has_dring ? h->pos : 0;
  s->dlo = h->has_dring && h->pos > (int32_t)f->g->window ? h->pos - (int32_t)f->g->window : 0;
  memcpy(s->last, h->last, sizeof s->last);
  s->broken = false;
}

static int32_t ring_from_pos(const Forward *f, int32_t pos)
{
  return pos - f->g->window - SEQ_MAX_BACK > 0 ? pos - f->g->window - SEQ_MAX_BACK : 0;
}

static int32_t pend_from_pos(int32_t pos, int r)
{
  const int32_t back = pos - SEQ_MAX_BACK > 0 ? pos - SEQ_MAX_BACK : 0;
  return back / r * r;
}

static void add_part(StatePart *p, int *n, uint8_t *dev_ptr, uint64_t row, uint64_t cap, uint64_t from, uint64_t cnt,
                     int device_id)
{
  if (!cnt)
    return;
  if (!cap)
  {
    p[(*n)++] = state_part_dev(dev_ptr + from * row, cnt * row, device_id);
    return;
  }
  const uint64_t at = from % cap;
  const uint64_t first = cnt <= cap - at ? cnt : cap - at;
  p[(*n)++] = state_part_dev(dev_ptr + at * row, first * row, device_id);
  if (first < cnt)
    p[(*n)++] = state_part_dev(dev_ptr, (cnt - first) * row, device_id);
}

static int state_parts_of(const Seq *s, const Header *h, StatePart *p)
{
  const Forward *f = s->f;
  const Geometry *g = f->g;
  const uint64_t hd = (uint64_t)g->head_dim, F = sizeof(float);
  const int dev0 = f->n_stages > 1u ? f->device_id : -1;
  int n = 0;
  const int32_t pos = h->pos;
  const int32_t rf = ring_from_pos(f, pos);
  for (int l = 0; l < f->n_layers; l++)
  {
    uint32_t sd = 0;
    const Forward *st = ds4_mgpu_stage_for_layer(f, l, &sd);
    const Seq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    const int dev = f->n_stages > 1u ? st->device_id : -1;
    add_part(p, &n, ss->ring[l], kv_row_bytes(KV_FP8, (uint32_t)hd), f->slots, (uint64_t)rf, (uint64_t)(pos - rf), dev);
    if (!g->kv_source[l])
      continue;
    const int r = g->compress[l];
    const uint64_t rows = (uint64_t)pos / (uint64_t)r;
    const uint64_t page_rows = KV_PAGE_TOKENS / (uint32_t)r;
    if (rows)
    {
      const uint64_t ckb = kv_row_bytes(KV_FP4_E4M3, (uint32_t)hd);
      p[n++] = state_part_paged_dev(st->ckv_pool[l], rows * ckb, s->kv.h_pages, page_rows * ckb, dev);
      if (g->ix_source[l])
      {
        const uint64_t ikb = kv_row_bytes(KV_FP4_POW2, (uint32_t)g->ix_head_dim);
        p[n++] = state_part_paged_dev(st->ik_pool[l], rows * ikb, s->kv.h_pages, page_rows * ikb, dev);
      }
    }
    if (r >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, r), pf = (uint64_t)pend_from_pos(pos, r);
      add_part(p, &n, (uint8_t *)ss->pend_kvc[l], hd * F, pend, pf, (uint64_t)pos - pf, dev);
      add_part(p, &n, (uint8_t *)ss->pend_sc[l], hd * F, pend, pf, (uint64_t)pos - pf, dev);
    }
  }
  for (int r = f->n_layers; r < f->n_rings; r++)
    add_part(p, &n, s->ring[r], kv_row_bytes(KV_FP8, (uint32_t)hd), f->slots, (uint64_t)rf, (uint64_t)(pos - rf), dev0);
  if (h->has_dring)
    add_part(p, &n, s->dring, kv_row_bytes(KV_FP8, (uint32_t)hd), 0, 0, (uint64_t)DRAFTER_BLOCKS * g->window, dev0);
  return n;
}

static int mark_parts_of(const Seq *s, StatePart *p)
{
  const Forward *f = s->f;
  const Geometry *g = f->g;
  const uint64_t hd = (uint64_t)g->head_dim, F = sizeof(float);
  const uint64_t fp8 = kv_row_bytes(KV_FP8, (uint32_t)hd);
  const int dev0 = f->n_stages > 1u ? f->device_id : -1;
  int n = 0;
  for (int l = 0; l < f->n_layers; l++)
  {
    uint32_t sd = 0;
    const Forward *st = ds4_mgpu_stage_for_layer(f, l, &sd);
    const Seq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    const int dev = f->n_stages > 1u ? st->device_id : -1;
    p[n++] = state_part_dev(ss->ring[l], (uint64_t)f->slots * fp8, dev);
    if (g->kv_source[l] && g->compress[l] >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, g->compress[l]);
      p[n++] = state_part_dev(ss->pend_kvc[l], pend * hd * F, dev);
      p[n++] = state_part_dev(ss->pend_sc[l], pend * hd * F, dev);
    }
  }
  for (int r = f->n_layers; r < f->n_rings; r++)
    p[n++] = state_part_dev(s->ring[r], (uint64_t)f->slots * fp8, dev0);
  if (s->dring)
    p[n++] = state_part_dev(s->dring, (uint64_t)DRAFTER_BLOCKS * g->window * fp8, dev0);
  return n;
}

static bool ds4_s_broken(const void *seq) { return ((const Seq *)seq)->broken; }
static bool ds4_s_drain(const void *seq) { return ds4_mgpu_drain_all(((const Seq *)seq)->f); }
static void ds4_s_reset(void *seq) { fwd_seq_reset((Seq *)seq); }

static void ds4_s_before_kv(void *seq)
{
  Seq *s = seq;
  drafter_note_settled(s->f->drafter);
  fwd_scrub_taps(s->f, s, -1);
}

static void ds4_s_post_save(const void *seq, bool is_mark)
{
  if (is_mark)
    drafter_note_settled(((const Seq *)seq)->f->drafter);
}

static void ds4_s_fill_head(const void *seq, void *head, bool is_mark)
{
  header_fill((const Seq *)seq, is_mark ? MARK_MAGIC : STATE_MAGIC, (Header *)head);
}

static const char *ds4_s_check_head(const void *seq, const void *head, bool is_mark)
{
  const Seq *s = seq;
  return header_check(s->f, (const Header *)head, is_mark ? MARK_MAGIC : STATE_MAGIC,
                      is_mark ? (uint32_t)s->pos : s->f->max_ctx);
}

static int32_t ds4_s_head_pos(const void *head, bool is_mark)
{
  (void)is_mark;
  return ((const Header *)head)->pos;
}

static int ds4_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *out, int cap)
{
  (void)for_load;
  (void)cap;
  const Seq *s = seq;
  return is_mark ? mark_parts_of(s, out) : state_parts_of(s, (const Header *)head, out);
}

static KvSeqPages *ds4_s_kv(void *seq) { return &((Seq *)seq)->kv; }

static void ds4_s_commit(void *seq, const void *head, bool is_mark)
{
  Seq *s = seq;
  const Header *h = head;
  if (is_mark)
  {
    drafter_note_settled(s->f->drafter);
    fwd_scrub_taps(s->f, s, -1);
    ds4_clamp_kv_synced(s);
  }
  else
  {
    for (uint32_t d = 1; d < s->f->n_stages; d++)
      if (s->stage_seq[d])
        s->stage_seq[d]->kv_synced = 0;
  }
  header_restore(s, h);
}

static StateSeqOps ds4_state_ops(const Seq *s)
{
  Forward *f = s ? s->f : NULL;
  return (StateSeqOps){
      .state_head_bytes = sizeof(Header),
      .mark_head_bytes = sizeof(Header),
      .stream = NULL,
      .ledger = f ? f->ledger : NULL,
      .kv_pool = f ? f->kv_pool : NULL,
      .kv_full = f ? &f->kv_full : NULL,
      .is_broken = ds4_s_broken,
      .drain = ds4_s_drain,
      .reset = ds4_s_reset,
      .before_kv = ds4_s_before_kv,
      .post_save = ds4_s_post_save,
      .fill_head = ds4_s_fill_head,
      .check_head = ds4_s_check_head,
      .head_pos = ds4_s_head_pos,
      .parts = ds4_s_parts,
      .seq_kv = ds4_s_kv,
      .commit = ds4_s_commit,
  };
}

uint64_t seq_state_bytes(const Seq *s)
{
  const StateSeqOps ops = ds4_state_ops(s);
  return state_seq_bytes(&ops, s, false);
}

bool seq_save_to(const Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ds4_state_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool seq_load_from(Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ds4_state_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
}

uint64_t seq_mark_bytes(const Seq *s)
{
  const StateSeqOps ops = ds4_state_ops(s);
  return state_seq_bytes(&ops, s, true);
}

bool seq_mark_save(const Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ds4_state_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool seq_mark_load(Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ds4_state_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
