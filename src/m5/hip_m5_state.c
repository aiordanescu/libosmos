/* Mistral 5 sequence state save/load and compact context-independent lightweight marks (osmos/m5/forward.h) */
#include <string.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/run/gpu.h"

#define M5_STATE_MAGIC 0x53354D50u /* "PM5S" */
#define M5_MARK_MAGIC 0x4B354D50u  /* "PM5K" */
#define M5_STATE_VER 1u
#define M5_MARK_VER 1u
#define M5_MAX_PARTS (2 * M5_MAX_LAYERS + 2 * M5_MAX_LAYERS + 4)

typedef struct M5StateHeader
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  int32_t mtp_pos;
  int32_t mtp_pend_pos;
  uint32_t mtp_ready;
} M5StateHeader;

/* Collect ONLY the single committed ring slot (pos - 1) % M5_RING_SLOTS per GDP layer (20.13 MiB for Nano!) */
static int gdp_parts_of(const M5Seq *s, int32_t pos, StatePart *p)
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
    uint32_t sd = 0;
    (void)m5_mgpu_stage_for_layer(f, l, &sd);
    const M5Seq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    const int gi = g->gdp_idx[l];
    p[n++] = state_part((uint8_t *)ss->conv_st[gi] + (uint64_t)slot * conv_slot_b, conv_slot_b);
    p[n++] = state_part((uint8_t *)ss->ssm_st[gi] + (uint64_t)slot * ssm_slot_b, ssm_slot_b);
  }
  return n;
}

static int state_parts_of(const M5Seq *s, int32_t pos, int32_t mtp_pos, int32_t mtp_pend_pos, StatePart *p)
{
  const M5Forward *f = s->f;
  const M5Geometry *g = &f->w->geo;
  int n = gdp_parts_of(s, pos, p);
  if (pos > 0)
  {
    const uint64_t kv_row = (uint64_t)m5_kv_row_bytes(f->kv_fmt, (uint32_t)g->head_dim);
    const uint64_t ix_row = (uint64_t)M5_IX_FP8_BYTES;
    for (int l = 0; l < g->n_layers; l++)
    {
      if (g->is_gdp[l])
        continue;
      const M5Forward *st = m5_mgpu_stage_for_layer(f, l, NULL);
      const int di = g->dsa_idx[l];
      p[n++] = state_part_paged(st->kv_pool_dev[di], (uint64_t)pos * kv_row, s->kv.h_pages, f->kv_page_stride);
      p[n++] = state_part_paged(st->ix_pool_dev[di], (uint64_t)pos * ix_row, s->kv.h_pages, f->ix_page_stride);
    }
  }
  if (f->has_mtp && mtp_pos > 0)
  {
    const uint64_t mtp_kv_row = (uint64_t)m5_kv_row_bytes(f->mtp_kv_fmt, (uint32_t)g->head_dim);
    const uint64_t ix_row = (uint64_t)M5_IX_FP8_BYTES;
    p[n++] = state_part_paged(f->mtp_kv_pool, (uint64_t)mtp_pos * mtp_kv_row, s->kv.h_pages, f->mtp_kv_page_stride);
    p[n++] = state_part_paged(f->mtp_ix_pool, (uint64_t)mtp_pos * ix_row, s->kv.h_pages, f->ix_page_stride);
  }
  if (f->has_mtp && mtp_pend_pos >= 0)
    p[n++] = state_part(s->mtp_pend_h + (uint64_t)((uint32_t)mtp_pend_pos % M5_RING_SLOTS) * (uint64_t)g->n_embd,
                        (uint64_t)g->n_embd * M5_F);
  return n;
}

static int mark_parts_of(const M5Seq *s, int32_t pos, int32_t mtp_pend_pos, StatePart *p)
{
  int n = gdp_parts_of(s, pos, p);
  if (s->f->has_mtp && mtp_pend_pos >= 0)
    p[n++] = state_part(
        s->mtp_pend_h + (uint64_t)((uint32_t)mtp_pend_pos % M5_RING_SLOTS) * (uint64_t)s->f->w->geo.n_embd,
        (uint64_t)s->f->w->geo.n_embd * M5_F);
  return n;
}

uint64_t m5_seq_state_bytes(const M5Seq *s)
{
  if (!s)
    return 0;
  StatePart p[M5_MAX_PARTS];
  return state_parts_bytes(sizeof(M5StateHeader), p, state_parts_of(s, s->pos, s->mtp_pos, s->mtp_pend_pos, p));
}

bool m5_seq_save_to(const M5Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !sink)
    return osmos_fail(err, "m5: no sequence or sink");
  if (s->broken)
    return osmos_fail(err, "m5: cannot save broken sequence");
  if (!m5_mgpu_drain_all(s->f))
    return osmos_fail(err, "m5: GPU call failed before state save");
  M5StateHeader h = {M5_STATE_MAGIC, M5_STATE_VER, m5_identity(s->f), s->pos, s->mtp_pos, s->mtp_pend_pos,
                     s->mtp_ready ? 1u : 0u};
  StatePart p[M5_MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, state_parts_of(s, s->pos, s->mtp_pos, s->mtp_pend_pos, p), sink,
                                     ctx, s->f->st, s->f->ledger);
  return !why || osmos_fail(err, "%s", why);
}

static bool refuse(M5Seq *s, char *err, const char *why)
{
  (void)m5_seq_reset_to(s, NULL);
  return osmos_fail(err, "%s", why);
}

bool m5_seq_load_from(M5Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (s && s->f)
    s->f->kv_full = false;
  if (!s)
    return osmos_fail(err, "m5: no sequence");
  if (!src)
    return refuse(s, err, "m5: no source");
  M5StateHeader h;
  if (bytes < sizeof h + sizeof(uint64_t) || !src(ctx, &h, sizeof h))
    return refuse(s, err, "m5: state shorter than header or source failed");
  const char *bad = state_head_check(h.magic, M5_STATE_MAGIC, h.version, M5_STATE_VER, h.identity, m5_identity(s->f));
  bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx);
  const int32_t max_mtp = h.pos > 0 ? h.pos - 1 : 0;
  if (!bad && (h.mtp_pos < 0 || h.mtp_pos > max_mtp || (!s->f->has_mtp && h.mtp_pos > 0) || h.mtp_pend_pos < -1 ||
               h.mtp_pend_pos >= h.pos || (!s->f->has_mtp && h.mtp_pend_pos >= 0)))
    bad = "m5: invalid MTP position in saved state";
  if (bad)
    return refuse(s, err, bad);
  StatePart p[M5_MAX_PARTS];
  const int n = state_parts_of(s, h.pos, h.mtp_pos, h.mtp_pend_pos, p);
  if (bytes != state_parts_bytes(sizeof h, p, n))
    return refuse(s, err, "m5: state byte size mismatch");
  if (!m5_mgpu_drain_all(s->f))
  {
    s->broken = true;
    return osmos_fail(err, "m5: GPU call failed before state load");
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, s->f->st, &s->f->kv_full, err))
    return (void)m5_seq_reset_to(s, NULL), false;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d])
      s->stage_seq[d]->kv_synced = 0;
  /* Recompute paged parts with newly assigned s->kv.h_pages */
  const int n2 = state_parts_of(s, h.pos, h.mtp_pos, h.mtp_pend_pos, p);
  const char *why = state_parts_load(&h, sizeof h, p, n2, src, ctx, s->f->st, s->f->ledger);
  if (why)
    return refuse(s, err, why);
  s->pos = h.pos, s->mtp_pos = h.mtp_pos, s->mtp_pend_pos = h.mtp_pend_pos;
  for (uint32_t k = 0; k < M5_RING_SLOTS; k++)
    s->mtp_pend_slot[k] = -1;
  if (s->f->has_mtp && h.mtp_pend_pos >= 0)
    s->mtp_pend_slot[(uint32_t)h.mtp_pend_pos % M5_RING_SLOTS] = h.mtp_pend_pos;
  s->mtp_ready = (h.mtp_ready != 0u && s->f->has_mtp && h.pos > 0 && h.mtp_pos == h.pos - 1 &&
                  h.mtp_pend_pos == h.pos - 1);
  s->f->stream_idle = true;
  s->mtp_seed_from = -1, s->mtp_seed_step = 0, s->step_n = 0;
  s->back = 0, s->prompt_end = 0, s->broken = false;
  return true;
}

uint64_t m5_seq_mark_bytes(const M5Seq *s)
{
  if (!s)
    return 0;
  StatePart p[M5_MAX_PARTS];
  return state_parts_bytes(sizeof(M5StateHeader), p, mark_parts_of(s, s->pos, s->mtp_pend_pos, p));
}

bool m5_seq_mark_save(const M5Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !out || bytes != m5_seq_mark_bytes(s))
    return osmos_fail(err, "m5: invalid mark arguments or size");
  if (s->broken)
    return osmos_fail(err, "m5: cannot mark broken sequence");
  if (!m5_mgpu_drain_all(s->f))
    return osmos_fail(err, "m5: GPU call failed before mark save");
  M5StateHeader h = {M5_MARK_MAGIC, M5_MARK_VER, m5_identity(s->f), s->pos, s->mtp_pos, s->mtp_pend_pos,
                     s->mtp_ready ? 1u : 0u};
  StatePart p[M5_MAX_PARTS];
  const char *why =
      state_parts_mark_save(&h, sizeof h, p, mark_parts_of(s, s->pos, s->mtp_pend_pos, p), out, bytes, s->f->st);
  return !why || osmos_fail(err, "%s", why);
}

bool m5_seq_mark_load(M5Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !in || bytes < sizeof(M5StateHeader) + sizeof(uint64_t))
    return osmos_fail(err, "m5: invalid mark buffer");
  if (s->broken)
    return osmos_fail(err, "m5: cannot load mark onto broken sequence");
  if (!m5_mgpu_drain_all(s->f))
    return osmos_fail(err, "m5: GPU call failed before mark load");
  M5StateHeader h;
  memcpy(&h, in, sizeof h);
  const char *bad = state_head_check(h.magic, M5_MARK_MAGIC, h.version, M5_MARK_VER, h.identity, m5_identity(s->f));
  bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos);
  const int32_t max_mtp = h.pos > 0 ? h.pos - 1 : 0;
  if (!bad && (h.mtp_pos < 0 || h.mtp_pos > max_mtp || h.mtp_pos > s->mtp_pos || (!s->f->has_mtp && h.mtp_pos > 0) ||
               h.mtp_pend_pos < -1 || h.mtp_pend_pos >= h.pos || (!s->f->has_mtp && h.mtp_pend_pos >= 0)))
    bad = "m5: invalid MTP position in mark";
  if (bad)
    return osmos_fail(err, "%s", bad);
  StatePart p[M5_MAX_PARTS];
  const int n = mark_parts_of(s, h.pos, h.mtp_pend_pos, p);
  const char *why = state_parts_mark_load(&h, sizeof h, p, n, in, bytes, s->f->st);
  if (why)
  {
    if (strstr(why, "copy") || strstr(why, "GPU"))
      (void)m5_seq_reset_to(s, NULL);
    return osmos_fail(err, "%s", why);
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
  s->pos = h.pos, s->mtp_pos = h.mtp_pos, s->mtp_pend_pos = h.mtp_pend_pos;
  for (uint32_t k = 0; k < M5_RING_SLOTS; k++)
    s->mtp_pend_slot[k] = -1;
  if (s->f->has_mtp && h.mtp_pend_pos >= 0)
    s->mtp_pend_slot[(uint32_t)h.mtp_pend_pos % M5_RING_SLOTS] = h.mtp_pend_pos;
  s->mtp_ready = (h.mtp_ready != 0u && s->f->has_mtp && h.pos > 0 && h.mtp_pos == h.pos - 1 &&
                  h.mtp_pend_pos == h.pos - 1);
  s->f->stream_idle = true;
  s->mtp_seed_from = -1, s->mtp_seed_step = 0, s->step_n = 0;
  s->back = 0, s->prompt_end = 0, s->broken = false;
  return true;
}
