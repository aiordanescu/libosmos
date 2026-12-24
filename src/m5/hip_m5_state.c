/* Mistral 5 sequence state save/load and compact context-independent lightweight marks (osmos/m5/forward.h) */
#include <string.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/state_seq.h"
#include "osmos/run/gpu.h"

#define M5_STATE_MAGIC 0x53354D50u /* "PM5S" */
#define M5_MARK_MAGIC 0x4B354D50u  /* "PM5K" */
#define M5_STATE_VER 1u
#define M5_MARK_VER 1u

typedef struct M5StateHeader
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  int32_t mtp_pos;
  int32_t mtp_pend_pos;
  uint32_t mtp_ready;
} M5StateHeader;

/* Collect ONLY the single committed ring slot (pos - 1) % M5_RING_SLOTS per GDP layer (with stage device_id) */
static int gdp_parts_of(const M5Seq *s, int32_t pos, StatePart *p, int cap)
{
  if (pos <= 0)
    return 0;
  const M5Forward *f = s->f;
  const M5Geometry *g = &f->w->geo;
  const uint32_t slot = (uint32_t)(pos - 1) % M5_RING_SLOTS;
  const uint64_t conv_slot_b = (uint64_t)f->d_conv * (uint64_t)(g->gdp_conv - 1) * M5_F;
  const uint64_t ssm_slot_b = (uint64_t)g->gdp_v_heads * (uint64_t)g->gdp_v_dim * (uint64_t)g->gdp_qk_dim * M5_F;
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    if (!g->is_gdp[l])
      continue;
    if (n + 2 > cap)
      return -1;
    uint32_t sd = 0;
    const M5Forward *st = m5_mgpu_stage_for_layer(f, l, &sd);
    const M5Seq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    const int dev = f->n_stages > 1u ? st->device_id : -1;
    const int gi = g->gdp_idx[l];
    p[n++] = state_part_dev((uint8_t *)ss->conv_st[gi] + (uint64_t)slot * conv_slot_b, conv_slot_b, dev);
    p[n++] = state_part_dev((uint8_t *)ss->ssm_st[gi] + (uint64_t)slot * ssm_slot_b, ssm_slot_b, dev);
  }
  return n;
}

static bool m5_s_broken(const void *seq) { return ((const M5Seq *)seq)->broken; }
static void m5_s_mark_broken(void *seq) { ((M5Seq *)seq)->broken = true; }
static bool m5_s_drain(const void *seq) { return m5_mgpu_drain_all(((const M5Seq *)seq)->f); }
static void m5_s_reset(void *seq) { (void)m5_seq_reset_to((M5Seq *)seq, NULL); }
static KvSeqPages *m5_s_kv(void *seq) { return &((M5Seq *)seq)->kv; }

static int32_t m5_s_pos(const void *head, bool is_mark)
{
  (void)is_mark;
  return ((const M5StateHeader *)head)->pos;
}

static void m5_s_fill(const void *seq, void *head, bool is_mark)
{
  const M5Seq *s = seq;
  *(M5StateHeader *)head = (M5StateHeader){is_mark ? M5_MARK_MAGIC : M5_STATE_MAGIC,
                                           is_mark ? M5_MARK_VER : M5_STATE_VER,
                                           m5_identity(s->f),
                                           s->pos,
                                           s->mtp_pos,
                                           s->mtp_pend_pos,
                                           s->mtp_ready ? 1u : 0u};
}

static const char *m5_s_check(const void *seq, const void *head, bool is_mark)
{
  const M5Seq *s = seq;
  const M5StateHeader *h = head;
  const char *bad = state_head_check(h->magic, is_mark ? M5_MARK_MAGIC : M5_STATE_MAGIC, h->version,
                                     is_mark ? M5_MARK_VER : M5_STATE_VER, h->identity, m5_identity(s->f));
  bad = bad ? bad : state_pos_check(h->pos, is_mark ? (uint32_t)s->pos : s->f->max_ctx);
  const int32_t max_mtp = h->pos > 0 ? h->pos - 1 : 0;
  if (!bad && (h->mtp_pos < 0 || h->mtp_pos > max_mtp || (is_mark && h->mtp_pos > s->mtp_pos) ||
               (!s->f->has_mtp && h->mtp_pos > 0) || h->mtp_pend_pos < -1 || h->mtp_pend_pos >= h->pos ||
               (!s->f->has_mtp && h->mtp_pend_pos >= 0)))
    bad = is_mark ? "m5: invalid MTP position in mark" : "m5: invalid MTP position in saved state";
  return bad;
}

static int m5_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *p, int cap)
{
  (void)for_load;
  const M5Seq *s = seq;
  const M5StateHeader *h = head;
  const M5Forward *f = s->f;
  const M5Geometry *g = &f->w->geo;
  int n = gdp_parts_of(s, h->pos, p, cap);
  if (n < 0)
    return -1;
  if (!is_mark && h->pos > 0)
  {
    const uint64_t kv_row = (uint64_t)m5_kv_row_bytes(f->kv_fmt, (uint32_t)g->head_dim);
    const uint64_t ix_row = (uint64_t)M5_IX_FP8_BYTES;
    for (int l = 0; l < g->n_layers; l++)
    {
      if (g->is_gdp[l])
        continue;
      if (n + 2 > cap)
        return -1;
      const M5Forward *st = m5_mgpu_stage_for_layer(f, l, NULL);
      const int dev = f->n_stages > 1u ? st->device_id : -1;
      const int di = g->dsa_idx[l];
      p[n++] = state_part_paged_dev(st->kv_pool_dev[di], (uint64_t)h->pos * kv_row, s->kv.h_pages, f->kv_page_stride,
                                    dev);
      p[n++] = state_part_paged_dev(st->ix_pool_dev[di], (uint64_t)h->pos * ix_row, s->kv.h_pages, f->ix_page_stride,
                                    dev);
    }
  }
  if (!is_mark && f->has_mtp && h->mtp_pos > 0)
  {
    if (n + 2 > cap)
      return -1;
    const uint64_t mtp_kv_row = (uint64_t)m5_kv_row_bytes(f->mtp_kv_fmt, (uint32_t)g->head_dim);
    const uint64_t ix_row = (uint64_t)M5_IX_FP8_BYTES;
    p[n++] = state_part_paged(f->mtp_kv_pool, (uint64_t)h->mtp_pos * mtp_kv_row, s->kv.h_pages, f->mtp_kv_page_stride);
    p[n++] = state_part_paged(f->mtp_ix_pool, (uint64_t)h->mtp_pos * ix_row, s->kv.h_pages, f->ix_page_stride);
  }
  if (f->has_mtp && h->mtp_pend_pos >= 0)
  {
    if (n + 1 > cap)
      return -1;
    p[n++] = state_part(s->mtp_pend_h + (uint64_t)((uint32_t)h->mtp_pend_pos % M5_RING_SLOTS) * (uint64_t)g->n_embd,
                        (uint64_t)g->n_embd * M5_F);
  }
  return n;
}

static void m5_s_commit(void *seq, const void *head, bool is_mark)
{
  M5Seq *s = seq;
  const M5StateHeader *h = head;
  if (is_mark)
    m5_clamp_kv_synced(s);
  else
    for (uint32_t d = 1; d < s->f->n_stages; d++)
      if (s->stage_seq[d])
        s->stage_seq[d]->kv_synced = 0;
  s->pos = h->pos, s->mtp_pos = h->mtp_pos, s->mtp_pend_pos = h->mtp_pend_pos;
  for (uint32_t k = 0; k < M5_RING_SLOTS; k++)
    s->mtp_pend_slot[k] = -1;
  if (s->f->has_mtp && h->mtp_pend_pos >= 0)
    s->mtp_pend_slot[(uint32_t)h->mtp_pend_pos % M5_RING_SLOTS] = h->mtp_pend_pos;
  s->mtp_ready = (h->mtp_ready != 0u && s->f->has_mtp && h->pos > 0 && h->mtp_pos == h->pos - 1 &&
                  h->mtp_pend_pos == h->pos - 1);
  s->f->stream_idle = true;
  s->mtp_seed_from = -1, s->mtp_seed_step = 0, s->step_n = 0;
  s->back = 0, s->prompt_end = 0, s->broken = false;
}

static StateSeqOps m5_s_ops(const M5Seq *s)
{
  M5Forward *f = s ? s->f : NULL;
  return (StateSeqOps){.state_head_bytes = sizeof(M5StateHeader),
                       .mark_head_bytes = sizeof(M5StateHeader),
                       .stream = f ? f->st : NULL,
                       .ledger = f ? f->ledger : NULL,
                       .kv_pool = f ? f->kv_pool : NULL,
                       .kv_full = f ? &f->kv_full : NULL,
                       .is_broken = m5_s_broken,
                       .mark_broken = m5_s_mark_broken,
                       .drain = m5_s_drain,
                       .reset = m5_s_reset,
                       .fill_head = m5_s_fill,
                       .check_head = m5_s_check,
                       .head_pos = m5_s_pos,
                       .parts = m5_s_parts,
                       .seq_kv = m5_s_kv,
                       .commit = m5_s_commit};
}

uint64_t m5_seq_state_bytes(const M5Seq *s)
{
  const StateSeqOps ops = m5_s_ops(s);
  return state_seq_bytes(&ops, s, false);
}

bool m5_seq_save_to(const M5Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = m5_s_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool m5_seq_load_from(M5Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = m5_s_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
}

uint64_t m5_seq_mark_bytes(const M5Seq *s)
{
  const StateSeqOps ops = m5_s_ops(s);
  return state_seq_bytes(&ops, s, true);
}

bool m5_seq_mark_save(const M5Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = m5_s_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool m5_seq_mark_save_back(const M5Seq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!back)
    return m5_seq_mark_save(s, out, bytes, err);
  osmos_clear(err);
  if (!s || !out)
    return osmos_fail(err, "no sequence, or no mark buffer");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): no mark of it");
  if (s->pos <= 0 || back > s->back || back >= (uint32_t)s->pos)
    return osmos_fail(err, "m5: mark_save_back past rollback reach");
  const M5Forward *f = s->f;
  const int32_t pos = s->pos - (int32_t)back;
  const int32_t mtp_pos = s->mtp_pos <= pos - 1 ? s->mtp_pos : pos - 1;
  int32_t mtp_pend_pos = s->mtp_pend_pos;
  if (f->has_mtp && mtp_pend_pos >= pos)
  {
    if (s->mtp_pend_slot[(uint32_t)(pos - 1) % M5_RING_SLOTS] != pos - 1)
      return osmos_fail(err, "m5: MTP pending state past mark target");
    mtp_pend_pos = pos - 1;
  }
  const uint32_t mtp_ready = (f->has_mtp && pos > 0 && mtp_pos == pos - 1 && mtp_pend_pos == pos - 1) ? 1u : 0u;
  const M5StateHeader h = {M5_MARK_MAGIC, M5_MARK_VER, m5_identity(f), pos, mtp_pos, mtp_pend_pos, mtp_ready};
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = m5_s_parts(s, &h, true, false, p, STATE_SEQ_MAX_PARTS);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS || bytes != state_parts_bytes(sizeof h, p, n))
    return osmos_fail(err, "a mark's room not its size");
  if (!m5_s_drain(s))
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  const char *why = state_parts_mark_save(&h, sizeof h, p, n, out, bytes, f->st);
  return !why || osmos_fail(err, "%s", why);
}

bool m5_seq_mark_load(M5Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = m5_s_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
