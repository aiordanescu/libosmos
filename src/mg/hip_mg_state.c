/* Muse-Glimmer-1.5 sequence full state save/load and SWA-window prefix-cache marks */
#include <string.h>

#include "mg_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/run/gpu.h"

#define MG_STATE_MAGIC 0x53474d4fu /* "OMGS" */
#define MG_MARK_MAGIC 0x4b474d4fu  /* "OMGK" */
#define MG_STATE_VER 1u
#define MG_MAX_PARTS (4 * MG_MAX_LAYERS + 2 * MG_MAX_LAYERS)

typedef struct MgStateHeader
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t pad;
} MgStateHeader;

/* Collect live SWA ring window [lo, pos) in 1 or 2 exact ring-aligned slices per SWA layer (constant <= 82 MiB!) */
static int swa_parts(const MgSeq *s, int32_t pos, StatePart *p)
{
  if (pos <= 0)
    return 0;
  const MgForward *f = s->f;
  const MgGeometry *g = &f->w->geo;
  if (!g->n_swa)
    return 0;
  const uint32_t R = f->swa_ring;
  const uint32_t lo = (uint32_t)pos > (uint32_t)g->window ? (uint32_t)pos - (uint32_t)g->window : 0u;
  const uint32_t cnt = (uint32_t)pos - lo;
  const uint32_t s0 = lo % R;
  const uint32_t n1 = cnt <= R - s0 ? cnt : R - s0;
  const uint32_t n2 = cnt - n1;
  const uint64_t row = mg_swa_row_bytes(g);
  int n = 0;
  for (int si = 0; si < g->n_swa; si++)
  {
    uint8_t *kc = (uint8_t *)s->skc[si], *vc = (uint8_t *)s->svc[si];
    p[n++] = state_part(kc + (uint64_t)s0 * row, (uint64_t)n1 * row);
    if (n2)
      p[n++] = state_part(kc, (uint64_t)n2 * row);
    p[n++] = state_part(vc + (uint64_t)s0 * row, (uint64_t)n1 * row);
    if (n2)
      p[n++] = state_part(vc, (uint64_t)n2 * row);
  }
  return n;
}

static int state_parts_of(const MgSeq *s, int32_t pos, StatePart *p)
{
  int n = swa_parts(s, pos, p);
  const MgForward *f = s->f;
  const MgGeometry *g = &f->w->geo;
  if (pos > 0 && g->n_global > 0)
  {
    const uint64_t row = mg_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim), f->kv_type);
    const uint64_t page_b = KV_PAGE_TOKENS * row;
    for (int gi = 0; gi < g->n_global; gi++)
    {
      p[n++] = state_part_paged(f->gkc[gi], (uint64_t)pos * row, s->kv.h_pages, page_b);
      p[n++] = state_part_paged(f->gvc[gi], (uint64_t)pos * row, s->kv.h_pages, page_b);
    }
  }
  return n;
}

uint64_t mg_seq_state_bytes(const MgSeq *s)
{
  if (!s)
    return 0;
  StatePart p[MG_MAX_PARTS];
  return state_parts_bytes(sizeof(MgStateHeader), p, state_parts_of(s, s->pos, p));
}

bool mg_seq_save_to(const MgSeq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !sink)
    return osmos_fail(err, "mg: no sequence or sink");
  if (s->broken)
    return osmos_fail(err, "mg: cannot save broken sequence");
  MgStateHeader h = {MG_STATE_MAGIC, MG_STATE_VER, mg_identity(s->f), s->pos, 0};
  StatePart p[MG_MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, state_parts_of(s, s->pos, p), sink, ctx, s->f->st, s->f->ledger);
  if (!why)
    ((MgForward *)s->f)->st_busy = false;
  return !why || osmos_fail(err, "%s", why);
}

static bool refuse(MgSeq *s, char *err, const char *why)
{
  (void)mg_seq_reset(s, NULL);
  return osmos_fail(err, "%s", why);
}

bool mg_seq_load_from(MgSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !src)
    return osmos_fail(err, "mg: no sequence or source");
  s->f->kv_full = false;
  MgStateHeader h;
  if (bytes < sizeof h + sizeof(uint64_t) || !src(ctx, &h, sizeof h))
    return refuse(s, err, "mg: state shorter than header or source failed");
  const char *bad = state_head_check(h.magic, MG_STATE_MAGIC, h.version, MG_STATE_VER, h.identity, mg_identity(s->f));
  if (!bad && h.pad != 0)
    bad = "mg: state header pad is nonzero";
  if ((bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx)))
    return refuse(s, err, bad);
  StatePart p[MG_MAX_PARTS];
  const int n = state_parts_of(s, h.pos, p);
  if (bytes != state_parts_bytes(sizeof h, p, n))
    return refuse(s, err, "mg: state byte size mismatch");
  if (!mg_drain_if_busy(s->f))
    return s->broken = true, osmos_fail(err, "mg: GPU call failed before state load");
  if (s->f->kv_pool)
  {
    kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
    if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, s->f->st, &s->f->kv_full, err))
      return (void)mg_seq_reset(s, NULL), false;
  }
  const int m = state_parts_of(s, h.pos, p);
  const char *why = state_parts_load(&h, sizeof h, p, m, src, ctx, s->f->st, s->f->ledger);
  if (why)
    return refuse(s, err, why);
  s->f->st_busy = false;
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->broken = false, s->step_n = 0;
  if (s->f->df)
    df_cursor_reset(&s->df, s->pos, ++s->f->df_gen);
  return true;
}

uint64_t mg_seq_mark_bytes(const MgSeq *s)
{
  if (!s)
    return 0;
  StatePart p[MG_MAX_PARTS];
  return state_parts_bytes(sizeof(MgStateHeader), p, swa_parts(s, s->pos, p));
}

bool mg_seq_mark_save(const MgSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !out || bytes != mg_seq_mark_bytes(s))
    return osmos_fail(err, "mg: invalid mark buffer or size");
  if (s->broken)
    return osmos_fail(err, "mg: cannot mark broken sequence");
  MgStateHeader h = {MG_MARK_MAGIC, MG_STATE_VER, mg_identity(s->f), s->pos, 0};
  StatePart p[MG_MAX_PARTS];
  const char *why = state_parts_mark_save(&h, sizeof h, p, swa_parts(s, s->pos, p), out, bytes, s->f->st);
  if (!why)
    ((MgForward *)s->f)->st_busy = false;
  return !why || osmos_fail(err, "%s", why);
}

bool mg_seq_mark_load(MgSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !in || bytes < sizeof(MgStateHeader) + sizeof(uint64_t))
    return osmos_fail(err, "mg: invalid mark buffer");
  if (s->broken)
    return osmos_fail(err, "mg: cannot load mark onto broken sequence");
  MgStateHeader h;
  memcpy(&h, in, sizeof h);
  const char *bad = state_head_check(h.magic, MG_MARK_MAGIC, h.version, MG_STATE_VER, h.identity, mg_identity(s->f));
  if (!bad && h.pad != 0)
    bad = "mg: mark header pad is nonzero";
  if ((bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos)))
    return osmos_fail(err, "%s", bad);
  if (!mg_drain_if_busy(s->f))
    return s->broken = true, osmos_fail(err, "mg: GPU call failed before mark load");
  StatePart p[MG_MAX_PARTS];
  const char *why = state_parts_mark_load(&h, sizeof h, p, swa_parts(s, h.pos, p), in, bytes, s->f->st);
  if (why)
  {
    if (strstr(why, "copy") || strstr(why, "GPU"))
      (void)mg_seq_reset(s, NULL);
    return osmos_fail(err, "%s", why);
  }
  s->f->st_busy = false;
  if (s->f->kv_pool)
    kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->step_n = 0;
  if (s->f->df)
    df_cursor_reset(&s->df, h.pos, ++s->f->df_gen);
  return true;
}
