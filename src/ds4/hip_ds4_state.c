/* DeepSeek-V4.1 sequence state and lightweight mark serialization (forward.h: seq_save_to, seq_load_from,
   seq_mark_save, seq_mark_load, forward_identity) */
#include <string.h>

#include "ds4_draft_impl.h"
#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/state_parts.h"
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

static int32_t ring_from(const Seq *s)
{
  return s->pos - s->f->g->window - SEQ_MAX_BACK > 0 ? s->pos - s->f->g->window - SEQ_MAX_BACK : 0;
}

static int32_t pend_from(const Seq *s, int r)
{
  const int32_t back = s->pos - SEQ_MAX_BACK > 0 ? s->pos - SEQ_MAX_BACK : 0;
  return back / r * r;
}

static void add_part(StatePart *p, int *n, uint8_t *dev, uint64_t row, uint64_t cap, uint64_t from, uint64_t cnt)
{
  if (!cnt)
    return;
  if (!cap)
  {
    p[(*n)++] = state_part(dev + from * row, cnt * row);
    return;
  }
  const uint64_t at = from % cap;
  const uint64_t first = cnt <= cap - at ? cnt : cap - at;
  p[(*n)++] = state_part(dev + at * row, first * row);
  if (first < cnt)
    p[(*n)++] = state_part(dev, (cnt - first) * row);
}

static int parts(const Seq *s, StatePart *p)
{
  const Forward *f = s->f;
  const Geometry *g = f->g;
  const uint64_t hd = (uint64_t)g->head_dim, F = sizeof(float);
  int n = 0;
  const int32_t rf = ring_from(s);
  for (int l = 0; l < f->n_layers; l++)
  {
    uint32_t sd = 0;
    const Forward *st = ds4_mgpu_stage_for_layer(f, l, &sd);
    const Seq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    add_part(p, &n, ss->ring[l], kv_row_bytes(KV_FP8, (uint32_t)hd), f->slots, (uint64_t)rf, (uint64_t)(s->pos - rf));
    if (!g->kv_source[l])
      continue;
    const int r = g->compress[l];
    const uint64_t rows = (uint64_t)s->pos / (uint64_t)r;
    const uint64_t page_rows = KV_PAGE_TOKENS / (uint32_t)r;
    if (rows)
    {
      const uint64_t ckb = kv_row_bytes(KV_FP4_E4M3, (uint32_t)hd);
      p[n++] = state_part_paged(st->ckv_pool[l], rows * ckb, s->kv.h_pages, page_rows * ckb);
      if (g->ix_source[l])
      {
        const uint64_t ikb = kv_row_bytes(KV_FP4_POW2, (uint32_t)g->ix_head_dim);
        p[n++] = state_part_paged(st->ik_pool[l], rows * ikb, s->kv.h_pages, page_rows * ikb);
      }
    }
    if (r >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, r), pf = (uint64_t)pend_from(s, r);
      add_part(p, &n, (uint8_t *)ss->pend_kvc[l], hd * F, pend, pf, (uint64_t)s->pos - pf);
      add_part(p, &n, (uint8_t *)ss->pend_sc[l], hd * F, pend, pf, (uint64_t)s->pos - pf);
    }
  }
  for (int r = f->n_layers; r < f->n_rings; r++)
    add_part(p, &n, s->ring[r], kv_row_bytes(KV_FP8, (uint32_t)hd), f->slots, (uint64_t)rf, (uint64_t)(s->pos - rf));
  if (seq_draft_ready(s))
    add_part(p, &n, s->dring, kv_row_bytes(KV_FP8, (uint32_t)hd), 0, 0, (uint64_t)DRAFTER_BLOCKS * g->window);
  return n;
}

uint64_t seq_state_bytes(const Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, parts(s, p));
}

bool seq_save_to(const Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !sink)
    return osmos_fail(err, "no sequence, or no sink");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its history past its position): no save of it");
  if (!ds4_mgpu_drain_all(s->f))
    return osmos_fail(err, "a GPU call failed (before the state's save)");
  Header h;
  header_fill(s, STATE_MAGIC, &h);
  StatePart p[MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, parts(s, p), sink, ctx, NULL, s->f->ledger);
  return !why || osmos_fail(err, "%s", why);
}

static bool refuse(Seq *s, char *err, const char *why)
{
  fwd_seq_reset(s);
  return osmos_fail(err, "%s", why);
}

bool seq_load_from(Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (s && s->f)
    s->f->kv_full = false; /* B5: clear stale kv_full at entry */
  if (!s || !src)
    return osmos_fail(err, "no sequence, or no source");
  Forward *f = s->f;
  Header h;
  if (bytes < sizeof h + sizeof(uint64_t))
    return refuse(s, err, "a state shorter than its header");
  if (!src(ctx, &h, sizeof h))
    return refuse(s, err, "the source failed (the state's header)");
  const char *bad = header_check(f, &h, STATE_MAGIC, f->max_ctx);
  if (bad)
    return refuse(s, err, bad);
  s->pos = h.pos;
  s->dseeded = h.has_dring;
  s->dhi = h.has_dring ? h.pos : 0;
  s->dlo = h.has_dring && h.pos > (int32_t)f->g->window ? h.pos - (int32_t)f->g->window : 0;
  StatePart p[MAX_PARTS];
  const int n = parts(s, p);
  if (state_parts_bytes(sizeof h, p, n) != bytes)
    return refuse(s, err, "a state whose size does not agree with its position");
  if (!ds4_mgpu_drain_all(f))
    return refuse(s, err, "a GPU call failed (before the state's load)");
  drafter_note_settled(f->drafter);
  fwd_scrub_taps(f, s, -1);
  kv_pool_trim(f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(f->kv_pool, &s->kv, (uint64_t)h.pos, NULL, &f->kv_full, err))
    return fwd_seq_reset(s), false;
  for (uint32_t d = 1; d < f->n_stages; d++)
    if (s->stage_seq[d])
      s->stage_seq[d]->kv_synced = 0;
  const int n2 = parts(s, p);
  const char *why = state_parts_load(&h, sizeof h, p, n2, src, ctx, NULL, s->f->ledger);
  if (why)
    return refuse(s, err, why);
  header_restore(s, &h);
  return true;
}

static int mark_parts(const Seq *s, StatePart *p)
{
  const Forward *f = s->f;
  const Geometry *g = f->g;
  const uint64_t hd = (uint64_t)g->head_dim, F = sizeof(float);
  const uint64_t fp8 = kv_row_bytes(KV_FP8, (uint32_t)hd);
  int n = 0;
  for (int l = 0; l < f->n_layers; l++)
  {
    uint32_t sd = 0;
    (void)ds4_mgpu_stage_for_layer(f, l, &sd);
    const Seq *ss = s->stage_seq[sd] ? s->stage_seq[sd] : s;
    p[n++] = state_part(ss->ring[l], (uint64_t)f->slots * fp8);
    if (g->kv_source[l] && g->compress[l] >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, g->compress[l]);
      p[n++] = state_part(ss->pend_kvc[l], pend * hd * F);
      p[n++] = state_part(ss->pend_sc[l], pend * hd * F);
    }
  }
  for (int r = f->n_layers; r < f->n_rings; r++)
    p[n++] = state_part(s->ring[r], (uint64_t)f->slots * fp8);
  if (s->dring)
    p[n++] = state_part(s->dring, (uint64_t)DRAFTER_BLOCKS * g->window * fp8);
  return n;
}

uint64_t seq_mark_bytes(const Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, mark_parts(s, p));
}

bool seq_mark_save(const Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !out || bytes != seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark's room not its size");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its history past its position): no mark of it");
  if (!ds4_mgpu_drain_all(s->f))
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  Header h;
  header_fill(s, MARK_MAGIC, &h);
  StatePart p[MAX_PARTS];
  const char *why = state_parts_mark_save(&h, sizeof h, p, mark_parts(s, p), out, bytes, NULL);
  if (!why)
    drafter_note_settled(s->f->drafter);
  return !why || osmos_fail(err, "%s", why);
}

bool seq_mark_load(Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !in || bytes != seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark not its size");
  Header h;
  memcpy(&h, in, sizeof h);
  const char *bad = header_check(s->f, &h, MARK_MAGIC, (uint32_t)s->pos);
  if (bad)
    return osmos_fail(err, "%s", bad);
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  if (!ds4_mgpu_drain_all(s->f))
    return osmos_fail(err, "a GPU call failed (before the mark's load)");
  StatePart p[MAX_PARTS];
  const char *why = state_parts_mark_load(&h, sizeof h, p, mark_parts(s, p), in, bytes, NULL);
  if (why)
  {
    if (!strstr(why, "checksum") && !strstr(why, "damaged") && !strstr(why, "size"))
      fwd_seq_reset(s);
    return osmos_fail(err, "%s", why);
  }
  drafter_note_settled(s->f->drafter);
  fwd_scrub_taps(s->f, s, -1);
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
  header_restore(s, &h);
  return true;
}
