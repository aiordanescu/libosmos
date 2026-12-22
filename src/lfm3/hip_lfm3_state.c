/* LFM3 sequence state & checksummed lightweight mark serialization (osmos/lfm3/forward.h) */
#include <string.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/state_seq.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x53334d4cu /* "LM3S" */
#define MARK_MAGIC 0x4b334d4cu  /* "LM3K" */
#define STATE_VERSION 2u

/* Explicit zero-padded header (no uninitialized stack padding ever hashed or serialized) */
typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t closed;
  uint32_t stage;
  uint32_t pad;
} Header;
_Static_assert(sizeof(Header) == 32, "Header has no implicit padding");

/* Emit 1 or 2 StateParts for the h oldest-first ShortConv history rows in the flat circular ring */
static int add_conv_parts(const Lfm3Seq *s, int l, uint32_t cur, StatePart *p, int n, int cap)
{
  const Lfm3Geometry *g = &s->f->w->geo;
  const uint32_t h = (uint32_t)g->conv_taps - 1u, ring = lfm3_conv_ring(g);
  const uint64_t row_c = (uint64_t)g->n_embd * F;
  const uint32_t start = (cur + ring - h) % ring;
  if (start + h <= ring)
  {
    if (n + 1 > cap)
      return -1;
    p[n++] = state_part((uint8_t *)s->conv[l] + (uint64_t)start * row_c, (uint64_t)h * row_c);
  }
  else
  {
    if (n + 2 > cap)
      return -1;
    const uint32_t first = ring - start;
    p[n++] = state_part((uint8_t *)s->conv[l] + (uint64_t)start * row_c, (uint64_t)first * row_c);
    p[n++] = state_part(s->conv[l], (uint64_t)(h - first) * row_c);
  }
  return n;
}

static bool lfm3_s_broken(const void *seq) { return ((const Lfm3Seq *)seq)->broken; }
static void lfm3_s_mark_broken(void *seq) { ((Lfm3Seq *)seq)->broken = true; }
static void lfm3_s_reset(void *seq) { (void)lfm3_seq_reset((Lfm3Seq *)seq, NULL); }
static KvSeqPages *lfm3_s_kv(void *seq) { return &((Lfm3Seq *)seq)->kv; }

static int32_t lfm3_s_pos(const void *head, bool is_mark)
{
  (void)is_mark;
  return ((const Header *)head)->pos;
}

static bool lfm3_s_pre_save(const void *seq, bool is_mark, char err[OSMOS_ERR])
{
  (void)is_mark;
  (void)err;
  lfm3_join_closer(((const Lfm3Seq *)seq)->f);
  return true;
}

static bool lfm3_s_pre_load(void *seq, bool is_mark, char err[OSMOS_ERR])
{
  Lfm3Seq *s = seq;
  if (!is_mark)
  {
    if (!lfm3_drain_st(s->f))
      return s->broken = true, osmos_fail(err, "a GPU call failed (before the state's load)");
  }
  lfm3_join_closer(s->f);
  return true;
}

static void lfm3_s_post_save(const void *seq, bool is_mark)
{
  (void)is_mark;
  Lfm3Forward *f = ((const Lfm3Seq *)seq)->f;
  f->st_busy = false, f->tok_busy = false;
}

static void lfm3_s_fill(const void *seq, void *head, bool is_mark)
{
  const Lfm3Seq *s = seq;
  Header *h = head;
  h->magic = is_mark ? MARK_MAGIC : STATE_MAGIC;
  h->version = STATE_VERSION;
  h->identity = lfm3_identity(s->f);
  h->pos = s->pos, h->closed = s->closed, h->stage = s->stage, h->pad = 0;
}

static const char *lfm3_s_check(const void *seq, const void *head, bool is_mark)
{
  const Lfm3Seq *s = seq;
  const Header *h = head;
  const char *bad = state_head_check(h->magic, is_mark ? MARK_MAGIC : STATE_MAGIC, h->version, STATE_VERSION,
                                     h->identity, lfm3_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h->pos, is_mark ? (uint32_t)s->pos : s->f->max_ctx)))
    return bad;
  if (is_mark)
  {
    if (h->pad != 0 || h->closed > s->closed || h->closed > (uint32_t)h->pos / LSA_WINDOW || (!s->f->lsa && h->closed))
      return "a mark whose closed blocks are past this sequence's";
    if (h->stage != s->stage)
      return "a mark before a YaRN stage crossing (earlier cached keys were turned since)";
    return NULL;
  }
  if (h->pad != 0 || h->closed > (uint32_t)h->pos / LSA_WINDOW || (!s->f->lsa && h->closed) || h->stage >= s->f->stages ||
      (!s->f->yarn_static_ctx && h->stage > 0 && (uint32_t)h->pos <= s->f->stage[h->stage].from) ||
      (!s->f->yarn_static_ctx && h->stage + 1 < s->f->stages && (uint32_t)h->pos > s->f->stage[h->stage + 1].from))
    return "a state whose closed blocks or stage are invalid for its position";
  return NULL;
}

static int lfm3_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *p, int cap)
{
  const Lfm3Seq *s = seq;
  const Header *h = head;
  const Lfm3Forward *f = s->f;
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t cur = for_load ? (uint32_t)g->conv_taps - 1u : s->cur;
  const uint64_t row = lfm3_kv_row_bytes(g);
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    if (g->kind[l] == LFM3_CONV)
    {
      n = add_conv_parts(s, l, cur, p, n, cap);
      if (n < 0)
        return -1;
    }
    else if (g->kind[l] == LFM3_SLIDING)
    {
      if (n + 2 > cap)
        return -1;
      p[n++] = state_part(s->kc[l], (uint64_t)f->ring * row);
      p[n++] = state_part(s->vc[l], (uint64_t)f->ring * row);
    }
    else if (!is_mark)
    {
      const int need = f->lsa ? 5 : 2;
      if (n + need > cap)
        return -1;
      p[n++] = state_part_paged(f->kc_pool[l], (uint64_t)h->pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
      p[n++] = state_part_paged(f->vc_pool[l], (uint64_t)h->pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
      if (f->lsa)
        p[n++] = state_part_paged(f->ik_pool[l], (uint64_t)h->pos * LSA_DIM * F, s->kv.h_pages,
                                  (uint64_t)LSA_WINDOW * LSA_DIM * F),
        p[n++] = state_part_paged(f->cent_pool[l], (uint64_t)h->closed * LSA_BUCKETS * LSA_DIM * F, s->kv.h_pages,
                                  (uint64_t)LSA_BUCKETS * LSA_DIM * F),
        p[n++] = state_part_paged(f->mem_pool[l], (uint64_t)h->closed * LSA_BUCKETS * LSA_CAP * 4, s->kv.h_pages,
                                  (uint64_t)LSA_BUCKETS * LSA_CAP * 4);
    }
  }
  return n;
}

static void lfm3_s_commit(void *seq, const void *head, bool is_mark)
{
  (void)is_mark;
  Lfm3Seq *s = seq;
  const Header *h = head;
  s->f->st_busy = false, s->f->tok_busy = false;
  s->pos = h->pos, s->back = 0, s->prompt_end = 0;
  s->cur = (uint32_t)s->f->w->geo.conv_taps - 1u;
  s->closed = h->closed, s->stage = h->stage, s->step_n = 0, s->broken = false;
  df_cursor_reset(&s->df, s->pos, ++s->f->df_gen);
}

static StateSeqOps lfm3_s_ops(const Lfm3Seq *s)
{
  Lfm3Forward *f = s ? s->f : NULL;
  return (StateSeqOps){.state_head_bytes = sizeof(Header),
                       .mark_head_bytes = sizeof(Header),
                       .stream = f ? (void *)f->st : NULL,
                       .ledger = f ? f->ledger : NULL,
                       .kv_pool = f ? f->kv_pool : NULL,
                       .kv_full = f ? &f->kv_full : NULL,
                       .is_broken = lfm3_s_broken,
                       .mark_broken = lfm3_s_mark_broken,
                       .reset = lfm3_s_reset,
                       .pre_save = lfm3_s_pre_save,
                       .pre_load = lfm3_s_pre_load,
                       .post_save = lfm3_s_post_save,
                       .fill_head = lfm3_s_fill,
                       .check_head = lfm3_s_check,
                       .head_pos = lfm3_s_pos,
                       .parts = lfm3_s_parts,
                       .seq_kv = lfm3_s_kv,
                       .commit = lfm3_s_commit};
}

uint64_t lfm3_seq_state_bytes(const Lfm3Seq *s)
{
  const StateSeqOps ops = lfm3_s_ops(s);
  return state_seq_bytes(&ops, s, false);
}

bool lfm3_seq_save_to(const Lfm3Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = lfm3_s_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool lfm3_seq_load_from(Lfm3Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = lfm3_s_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
}

uint64_t lfm3_seq_mark_bytes(const Lfm3Seq *s)
{
  const StateSeqOps ops = lfm3_s_ops(s);
  return state_seq_bytes(&ops, s, true);
}

bool lfm3_seq_mark_save(const Lfm3Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = lfm3_s_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool lfm3_seq_mark_load(Lfm3Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = lfm3_s_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
