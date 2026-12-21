/* a hy4 sequence's saved state and compact checksummed lightweight marks (osmos/hy4/forward.h) */
#include <string.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x53345948u /* "HY4S" */
#define MARK_MAGIC 0x4B345948u  /* "HY4K" */
#define STATE_VERSION 2u
#define MARK_VERSION 3u /* 3: compact live sliding/sparse tails + 8-byte FNV-1a trailer */
#define HISTORY HY4_STATE_HISTORY
#define MAX_PARTS (3 * HY4_MAX_LAYERS)

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  int32_t last[HISTORY];
} Header;

static int state_parts_of(const Hy4Seq *s, int32_t pos, StatePart *p)
{
  const Hy4Forward *f = s->f;
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t key = (uint64_t)g->ix_dim * F;
  const uint64_t cache_page = (uint64_t)KV_PAGE_TOKENS * row;
  const uint64_t groups_page = (uint64_t)(KV_PAGE_TOKENS / (uint32_t)g->ix_pool) * key;
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (g->sliding[l])
      p[n++] = state_part(s->cache[l], (uint64_t)f->ring * row);
    else
      p[n++] = state_part_paged(f->cache_pool[l], (uint64_t)pos * row, s->kv.h_pages, cache_page),
      p[n++] = state_part(s->keys[l], (uint64_t)f->kring * key),
      p[n++] = state_part_paged(f->groups_pool[l], (uint64_t)(pos / g->ix_pool) * key, s->kv.h_pages, groups_page);
  return n;
}

/* Compact live tail parts for lightweight marks at position pos:
   - sliding layers: only live window rows [max(0, pos - window), pos) in the circular f->ring (<= 2 spans)
   - sparse layers: only unpooled trailing key rows [pos - (pos % ix_pool), pos) in f->kring (1 span, <= 3 rows) */
static int mark_parts_of(const Hy4Seq *s, int32_t pos, StatePart *p)
{
  const Hy4Forward *f = s->f;
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t key = (uint64_t)g->ix_dim * F;
  const uint32_t upos = (uint32_t)pos;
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
    if (g->sliding[l])
    {
      if (sw_first)
        p[n++] = state_part((uint8_t *)s->cache[l] + (uint64_t)sw_slot0 * row, (uint64_t)sw_first * row);
      if (sw_second)
        p[n++] = state_part(s->cache[l], (uint64_t)sw_second * row);
    }
    else if (sp_cnt)
    {
      p[n++] = state_part((uint8_t *)s->keys[l] + (uint64_t)sp_slot0 * key, (uint64_t)sp_cnt * key);
    }
  }
  return n;
}

static uint64_t mark_bytes_at(const Hy4Seq *s, int32_t pos)
{
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, mark_parts_of(s, pos, p));
}

uint64_t hy4_seq_state_bytes(const Hy4Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, state_parts_of(s, s->pos, p));
}

bool hy4_seq_save_to(const Hy4Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !sink)
    return osmos_fail(err, "no sequence or sink");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): load it, or make another");
  Header h;
  memset(&h, 0, sizeof h);
  h.magic = STATE_MAGIC, h.version = STATE_VERSION, h.identity = hy4_identity(s->f), h.pos = s->pos;
  for (int j = 0; j < HISTORY; j++)
    h.last[j] = s->pos > j ? s->tokens[(uint32_t)(s->pos - 1 - j) & HY4_TOK_MASK] : -1;
  StatePart p[MAX_PARTS];
  const char *why =
      state_parts_save(&h, sizeof h, p, state_parts_of(s, s->pos, p), sink, ctx, (void *)s->f->st, s->f->ledger);
  return !why || osmos_fail(err, "%s", why);
}

static bool refuse(Hy4Seq *s, char *err, const char *why)
{
  (void)hy4_seq_reset(s, NULL);
  return osmos_fail(err, "%s", why);
}

bool hy4_seq_load_from(Hy4Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (s && s->f)
    s->f->kv_full = false;
  if (!s)
    return osmos_fail(err, "no sequence");
  if (!src)
    return refuse(s, err, "no source");
  s->dkeep = 0;
  Header h;
  if (bytes < sizeof h + sizeof(uint64_t) || !src(ctx, &h, sizeof h))
    return refuse(s, err, "a state shorter than its header, or its source failed");
  const char *bad = state_head_check(h.magic, STATE_MAGIC, h.version, STATE_VERSION, h.identity, hy4_identity(s->f));
  bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx);
  bad = bad ? bad : state_tokens_check(h.last, h.pos < HISTORY ? h.pos : HISTORY, (uint32_t)s->f->w->geo.n_vocab);
  if (bad)
    return refuse(s, err, bad);
  StatePart p[MAX_PARTS];
  const int n = state_parts_of(s, h.pos, p);
  if (bytes != state_parts_bytes(sizeof h, p, n))
    return refuse(s, err, "a state not its position's size");
  if (!gpu_stream_drain((void *)s->f->st))
  {
    s->broken = true;
    return osmos_fail(err, "a GPU call failed (before the state's load)");
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, s->f->st, &s->f->kv_full, err))
    return (void)hy4_seq_reset(s, NULL), false;
  const char *why = state_parts_load(&h, sizeof h, p, n, src, ctx, (void *)s->f->st, s->f->ledger);
  if (why)
    return refuse(s, err, why);
  for (int j = 0; j < HISTORY && h.pos > j; j++)
    s->tokens[(uint32_t)(h.pos - 1 - j) & HY4_TOK_MASK] = h.last[j];
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->broken = false;
  return true;
}

uint64_t hy4_seq_mark_bytes(const Hy4Seq *s) { return s ? mark_bytes_at(s, s->pos) : 0; }

bool hy4_seq_mark_save(const Hy4Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !out || bytes != hy4_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark's room not its size");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): no mark of it");
  Header h;
  memset(&h, 0, sizeof h);
  h.magic = MARK_MAGIC, h.version = MARK_VERSION, h.identity = hy4_identity(s->f), h.pos = s->pos;
  for (int j = 0; j < HISTORY; j++)
    h.last[j] = s->pos > j ? s->tokens[(uint32_t)(s->pos - 1 - j) & HY4_TOK_MASK] : -1;
  StatePart p[MAX_PARTS];
  const int n = mark_parts_of(s, s->pos, p);
  const char *why = state_parts_mark_save(&h, sizeof h, p, n, out, bytes, (void *)s->f->st);
  return !why || osmos_fail(err, "%s", why);
}

bool hy4_seq_mark_load(Hy4Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !in || bytes < sizeof(Header) + sizeof(uint64_t))
    return osmos_fail(err, "no sequence, or a mark shorter than its header");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  Header h;
  memcpy(&h, in, sizeof h);
  const char *bad = state_head_check(h.magic, MARK_MAGIC, h.version, MARK_VERSION, h.identity, hy4_identity(s->f));
  bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos);
  bad = bad ? bad : state_tokens_check(h.last, h.pos < HISTORY ? h.pos : HISTORY, (uint32_t)s->f->w->geo.n_vocab);
  if (bad)
    return osmos_fail(err, "%s", bad);
  StatePart p[MAX_PARTS];
  const int n = mark_parts_of(s, h.pos, p);
  const char *why = state_parts_mark_load(&h, sizeof h, p, n, in, bytes, (void *)s->f->st);
  if (why)
  {
    if (strstr(why, "copy") || strstr(why, "GPU"))
      (void)hy4_seq_reset(s, NULL);
    return osmos_fail(err, "%s", why);
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  for (int j = 0; j < HISTORY && h.pos > j; j++)
    s->tokens[(uint32_t)(h.pos - 1 - j) & HY4_TOK_MASK] = h.last[j];
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->dkeep = 0, s->broken = false;
  return true;
}
