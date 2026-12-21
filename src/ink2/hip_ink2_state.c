/* Inkling-2 cached identity, sequence state save/load, and prompt marks (osmos/ink2/forward.h) */
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x32474e494b4e49ull /* "INKLNG2" */
#define MARK_MAGIC 0x4b52414d324b4e49ull
#define STATE_VERSION 2u

uint64_t ink2_compute_identity(const Ink2Forward *f)
{
  if (!f)
    return 0;
  const Ink2Geometry *g = &f->w->geo;
  uint64_t h = fnv_u64(STATE_VERSION, fnv_u64(STATE_MAGIC, FNV_SEED));
  const uint64_t dims[] = {(uint64_t)g->n_layers, (uint64_t)g->n_embd, (uint64_t)g->n_kv_heads,
                           (uint64_t)g->head_dim, (uint64_t)g->window, (uint64_t)g->conv};
  const uint64_t loop[] = {(uint64_t)g->n_slots, (uint64_t)g->loop.start, (uint64_t)g->loop.end,
                           (uint64_t)g->loop.passes};
  h = fnv(dims, sizeof dims, h);
  if (g->loop.passes)
    h = fnv(loop, sizeof loop, h);
  if (f->v8)
    h = fnv_u64(0x7638, h);
  if (f->int4)
    h = fnv_u64(f->w4a4_experts ? 0x57344558ull : 0x5734444eull, h);
  for (int l = 0; l < g->n_slots; l++)
    h = fnv_u64(ink2_slot_sliding(g, l), h);
  const Gguf *m = f->w->model;
  for (int i = 0; i < m->n_files; i++)
    h = fnv_file(m->paths[i], h);
  return h;
}

uint64_t ink2_identity(const Ink2Forward *f) { return f ? f->identity : 0; }

typedef struct Head
{
  uint64_t magic, identity;
  uint32_t version;
  int32_t pos;
} Head;

#define MAX_PARTS (INK2_MAX_LAYERS * (INK2_CONVS + 2))

static int parts(const Ink2Seq *s, int32_t pos, bool mark, bool load, StatePart *p)
{
  const Ink2Forward *f = s->f;
  const Ink2Geometry *g = &f->w->geo;
  int n = 0;
  const uint32_t cn = ink2_conv_need(f), wn = ink2_win_need(f, pos);
  for (int l = 0; l < g->n_slots; l++)
  {
    for (int c = 0; c < INK2_CONVS; c++)
    {
      const Ink2Tail *t = &s->conv[l][c];
      p[n++] = state_part(load ? t->d : (void *)ink2_tail_last(t, cn), (uint64_t)cn * t->row * t->esize);
    }
    const Ink2Tail *k = &s->kw[l], *v = &s->vw[l];
    if (ink2_slot_sliding(g, l))
    {
      p[n++] = state_part(load ? k->d : (void *)ink2_tail_last(k, wn), (uint64_t)wn * k->row * k->esize);
      p[n++] = state_part(load ? v->d : (void *)ink2_tail_last(v, wn), (uint64_t)wn * v->row * v->esize);
    }
    else if (!mark)
    {
      const uint64_t kr = (uint64_t)g->n_kv_heads * INK2_KV8_RECORD;
      const uint64_t vr = (uint64_t)g->n_kv_heads * (f->v8 ? INK2_KV8_RECORD : INK2_KV5_RECORD);
      p[n++] = state_part_paged(f->k_pool[l], (uint64_t)pos * kr, s->kv.h_pages, KV_PAGE_TOKENS * kr);
      p[n++] = state_part_paged(f->v_pool[l], (uint64_t)pos * vr, s->kv.h_pages, KV_PAGE_TOKENS * vr);
    }
  }
  return n;
}

static uint64_t bytes_at(const Ink2Seq *s, int32_t pos, bool mark)
{
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Head), p, parts(s, pos, mark, true, p));
}

uint64_t ink2_seq_state_bytes(const Ink2Seq *s) { return s ? bytes_at(s, s->pos, false) : 0; }
uint64_t ink2_seq_mark_bytes(const Ink2Seq *s) { return s ? bytes_at(s, s->pos, true) : 0; }

bool ink2_seq_save_to(const Ink2Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || s->failed || !sink)
    return osmos_fail(err, "no sequence, no sink, or a failed sequence");
  const Head h = {STATE_MAGIC, ink2_identity(s->f), STATE_VERSION, s->pos};
  StatePart p[MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, parts(s, s->pos, false, false, p), sink, ctx, (void *)s->f->st,
                                     s->f->ledger);
  if (!why)
    ((Ink2Forward *)s->f)->st_busy = false;
  return why ? osmos_fail(err, "%s (the save)", why) : true;
}

bool ink2_seq_load_from(Ink2Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "no sequence");
  s->f->kv_full = false;
  if (!src)
    return (void)ink2_seq_reset(s, NULL), osmos_fail(err, "no source");
  Head h;
  if (bytes < sizeof h || !src(ctx, &h, sizeof h))
    return (void)ink2_seq_reset(s, NULL), osmos_fail(err, "a state too short, or its source failed");
  const char *bad = state_head_check(h.magic, STATE_MAGIC, h.version, STATE_VERSION, h.identity, ink2_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx)))
    return (void)ink2_seq_reset(s, NULL), osmos_fail(err, "%s", bad);
  if (bytes != bytes_at(s, h.pos, false))
    return (void)ink2_seq_reset(s, NULL), osmos_fail(err, "a state not its position's size");
  if (s->f->st_busy)
  {
    if (!gpu_stream_drain((void *)s->f->st))
      return (void)ink2_seq_reset(s, NULL), osmos_fail(err, "a GPU call failed (the load)");
    s->f->st_busy = false;
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint32_t)h.pos);
  if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, s->f->st, &s->f->kv_full, err))
    return (void)ink2_seq_reset(s, NULL), false;
  s->f->st_busy = true;
  StatePart p[MAX_PARTS];
  const char *why = state_parts_load(&h, sizeof h, p, parts(s, h.pos, false, true, p), src, ctx, (void *)s->f->st,
                                     s->f->ledger);
  if (!why)
  {
    s->f->st_busy = false;
    ink2_seq_settle(s, h.pos);
    return true;
  }
  (void)ink2_seq_reset(s, NULL);
  return osmos_fail(err, "%s (the load)", why);
}

bool ink2_seq_mark_save(const Ink2Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || s->failed || !out || bytes != ink2_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, no output, a failed one, or not its mark's size");
  const Head h = {MARK_MAGIC, ink2_identity(s->f), STATE_VERSION, s->pos};
  StatePart p[MAX_PARTS];
  const char *why =
      state_parts_mark_save(&h, sizeof h, p, parts(s, s->pos, true, false, p), out, bytes, (void *)s->f->st);
  if (!why)
    ((Ink2Forward *)s->f)->st_busy = false;
  return why ? osmos_fail(err, "%s (the mark)", why) : true;
}

bool ink2_seq_mark_load(Ink2Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || s->failed || !in)
    return osmos_fail(err, "no sequence, no input, or a failed sequence");
  Head h;
  if (bytes < sizeof h + sizeof(uint64_t))
    return osmos_fail(err, "a mark too short");
  memcpy(&h, in, sizeof h);
  const char *bad = state_head_check(h.magic, MARK_MAGIC, h.version, STATE_VERSION, h.identity, ink2_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos)))
    return osmos_fail(err, "%s", bad);
  StatePart p[MAX_PARTS];
  const int n = parts(s, h.pos, true, true, p);
  const char *why = state_parts_mark_load(&h, sizeof h, p, n, in, bytes, (void *)s->f->st);
  if (why)
  {
    if (strstr(why, "copy") || strstr(why, "GPU"))
      s->failed = true;
    return osmos_fail(err, "%s (the mark's load)", why);
  }
  s->f->st_busy = false;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint32_t)h.pos);
  ink2_seq_settle(s, h.pos);
  return true;
}
