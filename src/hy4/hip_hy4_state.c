/* a hy4 sequence's saved state and compact checksummed lightweight marks (osmos/hy4/forward.h) */
#include <string.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/state_seq.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x53345948u /* "HY4S" */
#define MARK_MAGIC 0x4B345948u  /* "HY4K" */
#define STATE_VERSION 3u        /* 3: compact live sliding/sparse tails (eliminates stale/uninitialized ring bytes) */
#define MARK_VERSION 3u         /* 3: compact live sliding/sparse tails + 8-byte checksum trailer */
#define HISTORY HY4_STATE_HISTORY

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  int32_t last[HISTORY];
} Header;

/* Compact live tail parts at position pos (used by both marks and full states so unwritten ring slots are never read):
   - sliding layers: only live window rows [max(0, pos - window), pos) in circular f->ring (<= 2 spans)
   - sparse layers: full-state paged cache_pool + groups_pool (when !is_mark) plus unpooled trailing keys
     [pos - (pos % ix_pool), pos) in f->kring (1 span, <= ix_pool - 1 rows) */
static int hy4_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *p, int cap)
{
  (void)for_load;
  const Hy4Seq *s = seq;
  const Header *h = head;
  const Hy4Forward *f = s->f;
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t key = (uint64_t)g->ix_dim * F;
  const uint64_t cache_page = (uint64_t)KV_PAGE_TOKENS * row;
  const uint64_t groups_page = (uint64_t)(KV_PAGE_TOKENS / (uint32_t)g->ix_pool) * key;
  const uint32_t upos = (uint32_t)h->pos;
  const uint32_t sw_cnt = upos < (uint32_t)g->window ? upos : (uint32_t)g->window;
  const uint32_t sw_lo = upos - sw_cnt;
  const uint32_t sw_slot0 = sw_lo % f->ring;
  const uint32_t sw_first = sw_cnt < f->ring - sw_slot0 ? sw_cnt : f->ring - sw_slot0;
  const uint32_t sw_second = sw_cnt - sw_first;
  const uint32_t sp_cnt = upos % (uint32_t)g->ix_pool;
  const uint32_t sp_slot0 = (upos - sp_cnt) % f->kring;
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    uint32_t sd = 0;
    const Hy4Forward *st = hy4_mgpu_stage_for_layer(f, l, &sd);
    const Hy4Seq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    const int dev = f->n_stages > 1u ? st->device_id : -1;
    if (g->sliding[l])
    {
      if (sw_first)
      {
        if (n + 1 > cap)
          return -1;
        p[n++] = state_part_dev((uint8_t *)ss->cache[l] + (uint64_t)sw_slot0 * row, (uint64_t)sw_first * row, dev);
      }
      if (sw_second)
      {
        if (n + 1 > cap)
          return -1;
        p[n++] = state_part_dev(ss->cache[l], (uint64_t)sw_second * row, dev);
      }
    }
    else
    {
      if (!is_mark)
      {
        if (n + 2 > cap)
          return -1;
        p[n++] = state_part_paged_dev(st->cache_pool[l], (uint64_t)h->pos * row, s->kv.h_pages, cache_page, dev);
        p[n++] = state_part_paged_dev(st->groups_pool[l], (uint64_t)(h->pos / g->ix_pool) * key, s->kv.h_pages,
                                      groups_page, dev);
      }
      if (sp_cnt)
      {
        if (n + 1 > cap)
          return -1;
        p[n++] = state_part_dev((uint8_t *)ss->keys[l] + (uint64_t)sp_slot0 * key, (uint64_t)sp_cnt * key, dev);
      }
    }
  }
  return n;
}

static bool hy4_s_broken(const void *seq) { return ((const Hy4Seq *)seq)->broken; }
static void hy4_s_mark_broken(void *seq) { ((Hy4Seq *)seq)->broken = true; }
static bool hy4_s_drain(const void *seq) { return hy4_mgpu_drain_all(((const Hy4Seq *)seq)->f); }
static void hy4_s_reset(void *seq) { (void)hy4_seq_reset((Hy4Seq *)seq, NULL); }
static KvSeqPages *hy4_s_kv(void *seq) { return &((Hy4Seq *)seq)->kv; }

static int32_t hy4_s_pos(const void *head, bool is_mark)
{
  (void)is_mark;
  return ((const Header *)head)->pos;
}

static void hy4_s_fill_pos(const Hy4Seq *s, Header *h, bool is_mark, int32_t pos)
{
  h->magic = is_mark ? MARK_MAGIC : STATE_MAGIC;
  h->version = is_mark ? MARK_VERSION : STATE_VERSION;
  h->identity = hy4_identity(s->f);
  h->pos = pos;
  for (int j = 0; j < HISTORY; j++)
    h->last[j] = pos > j ? s->tokens[(uint32_t)(pos - 1 - j) & HY4_TOK_MASK] : -1;
}

static void hy4_s_fill(const void *seq, void *head, bool is_mark)
{
  const Hy4Seq *s = seq;
  hy4_s_fill_pos(s, head, is_mark, s->pos);
}

static const char *hy4_s_check(const void *seq, const void *head, bool is_mark)
{
  const Hy4Seq *s = seq;
  const Header *h = head;
  const char *bad = state_head_check(h->magic, is_mark ? MARK_MAGIC : STATE_MAGIC, h->version,
                                     is_mark ? MARK_VERSION : STATE_VERSION, h->identity, hy4_identity(s->f));
  bad = bad ? bad : state_pos_check(h->pos, is_mark ? (uint32_t)s->pos : s->f->max_ctx);
  return bad ? bad : state_tokens_check(h->last, h->pos < HISTORY ? h->pos : HISTORY, (uint32_t)s->f->w->geo.n_vocab);
}

static void hy4_s_commit(void *seq, const void *head, bool is_mark)
{
  Hy4Seq *s = seq;
  const Header *h = head;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d])
    {
      if (!is_mark)
        s->stage_seq[d]->kv_synced = 0;
      else if (s->stage_seq[d]->kv_synced > s->kv.n_pages)
        s->stage_seq[d]->kv_synced = s->kv.n_pages;
    }
  for (int j = 0; j < HISTORY && h->pos > j; j++)
    s->tokens[(uint32_t)(h->pos - 1 - j) & HY4_TOK_MASK] = h->last[j];
  s->pos = h->pos, s->back = 0, s->prompt_end = 0, s->dkeep = 0, s->broken = false;
}

static StateSeqOps hy4_s_ops(const Hy4Seq *s)
{
  Hy4Forward *f = s ? s->f : NULL;
  return (StateSeqOps){.state_head_bytes = sizeof(Header),
                       .mark_head_bytes = sizeof(Header),
                       .stream = f ? (void *)f->st : NULL,
                       .ledger = f ? f->ledger : NULL,
                       .kv_pool = f ? f->kv_pool : NULL,
                       .kv_full = f ? &f->kv_full : NULL,
                       .is_broken = hy4_s_broken,
                       .mark_broken = hy4_s_mark_broken,
                       .drain = hy4_s_drain,
                       .reset = hy4_s_reset,
                       .fill_head = hy4_s_fill,
                       .check_head = hy4_s_check,
                       .head_pos = hy4_s_pos,
                       .parts = hy4_s_parts,
                       .seq_kv = hy4_s_kv,
                       .commit = hy4_s_commit};
}

uint64_t hy4_seq_state_bytes(const Hy4Seq *s)
{
  const StateSeqOps ops = hy4_s_ops(s);
  return state_seq_bytes(&ops, s, false);
}

bool hy4_seq_save_to(const Hy4Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = hy4_s_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool hy4_seq_load_from(Hy4Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = hy4_s_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
}

uint64_t hy4_seq_mark_bytes(const Hy4Seq *s)
{
  const StateSeqOps ops = hy4_s_ops(s);
  return state_seq_bytes(&ops, s, true);
}

uint64_t hy4_seq_mark_bytes_back(const Hy4Seq *s, uint32_t back)
{
  if (!back)
    return hy4_seq_mark_bytes(s);
  if (!s || s->broken || s->pos <= 0 || back > s->back || back >= (uint32_t)s->pos)
    return 0;
  Header h;
  memset(&h, 0, sizeof h);
  hy4_s_fill_pos(s, &h, true, s->pos - (int32_t)back);
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = hy4_s_parts(s, &h, true, false, p, STATE_SEQ_MAX_PARTS);
  return n >= 0 && n <= STATE_SEQ_MAX_PARTS ? state_parts_bytes(sizeof h, p, n) : 0;
}

bool hy4_seq_mark_save(const Hy4Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = hy4_s_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool hy4_seq_mark_save_back(const Hy4Seq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!back)
    return hy4_seq_mark_save(s, out, bytes, err);
  osmos_clear(err);
  if (!s || !out)
    return osmos_fail(err, "no sequence, or no mark buffer");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): no mark of it");
  if (s->pos <= 0 || back > s->back || back >= (uint32_t)s->pos)
    return osmos_fail(err, "hy4: mark_save_back past rollback reach");
  Header h;
  memset(&h, 0, sizeof h);
  hy4_s_fill_pos(s, &h, true, s->pos - (int32_t)back);
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = hy4_s_parts(s, &h, true, false, p, STATE_SEQ_MAX_PARTS);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS || bytes != state_parts_bytes(sizeof h, p, n))
    return osmos_fail(err, "a mark's room not its size");
  if (!hy4_s_drain(s))
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  const char *why = state_parts_mark_save(&h, sizeof h, p, n, out, bytes, s->f->st);
  return !why || osmos_fail(err, "%s", why);
}

bool hy4_seq_mark_load(Hy4Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = hy4_s_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
