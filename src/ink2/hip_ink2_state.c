/* Inkling-2 cached identity, sequence state save/load, and prompt marks (osmos/ink2/forward.h) */
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/state_seq.h"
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
  if (f->dq_mode != OSMOS_DQ_NONE && (f->dq_stats.n_q5k || f->dq_stats.n_q8))
  {
    h = fnv_u64(0x4451000000000000ull | ((uint64_t)f->dq_mode << 32) | ((uint64_t)f->dq_stats.n_q5k << 16) |
                    f->dq_stats.n_q8,
                h);
    if (f->has_calib && f->dq_stats.calib_hits > 0)
      h = fnv_u64(f->calib_hash, h);
  }
  for (int l = 0; l < g->n_slots; l++)
    h = fnv_u64(ink2_slot_sliding(g, l), h);
  const Gguf *m = f->w->model;
  for (int i = 0; i < m->n_files; i++)
    h = fnv_file(m->paths[i], h);
  if (f->ad.identity)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

uint64_t ink2_identity(const Ink2Forward *f) { return f ? f->identity : 0; }

typedef struct Head
{
  uint64_t magic, identity;
  uint32_t version;
  int32_t pos;
} Head;

static bool ink2_s_broken(const void *seq) { return ((const Ink2Seq *)seq)->failed; }
static void ink2_s_mark_broken(void *seq) { ((Ink2Seq *)seq)->failed = true; }
static void ink2_s_reset(void *seq) { (void)ink2_seq_reset((Ink2Seq *)seq, NULL); }
static KvSeqPages *ink2_s_kv(void *seq) { return &((Ink2Seq *)seq)->kv; }

static bool ink2_s_drain(const void *seq)
{
  Ink2Forward *f = ((const Ink2Seq *)seq)->f;
  if (!f->st_busy)
    return true;
  if (!gpu_stream_drain((void *)f->st))
    return false;
  f->st_busy = false;
  return true;
}

static void ink2_s_post_save(const void *seq, bool is_mark)
{
  (void)is_mark;
  ((Ink2Forward *)((const Ink2Seq *)seq)->f)->st_busy = false;
}

static int32_t ink2_s_pos(const void *head, bool is_mark)
{
  (void)is_mark;
  return ((const Head *)head)->pos;
}

static void ink2_s_fill(const void *seq, void *head, bool is_mark)
{
  const Ink2Seq *s = seq;
  *(Head *)head = (Head){is_mark ? MARK_MAGIC : STATE_MAGIC, ink2_identity(s->f), STATE_VERSION, s->pos};
}

static const char *ink2_s_check(const void *seq, const void *head, bool is_mark)
{
  const Ink2Seq *s = seq;
  const Head *h = head;
  const char *bad = state_head_check(h->magic, is_mark ? MARK_MAGIC : STATE_MAGIC, h->version, STATE_VERSION,
                                     h->identity, ink2_identity(s->f));
  return bad ? bad : state_pos_check(h->pos, is_mark ? (uint32_t)s->pos : s->f->max_ctx);
}

static int ink2_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *p, int cap)
{
  const Ink2Seq *s = seq;
  const Head *h = head;
  const Ink2Forward *f = s->f;
  const Ink2Geometry *g = &f->w->geo;
  int n = 0;
  const uint32_t cn = ink2_conv_need(f), wn = ink2_win_need(f, h->pos);
  for (int l = 0; l < g->n_slots; l++)
  {
    if (n + INK2_CONVS + 2 > cap)
      return -1;
    for (int c = 0; c < INK2_CONVS; c++)
    {
      const Ink2Tail *t = &s->conv[l][c];
      p[n++] = state_part(for_load ? t->d : (void *)ink2_tail_last(t, cn), (uint64_t)cn * t->row * t->esize);
    }
    const Ink2Tail *k = &s->kw[l], *v = &s->vw[l];
    if (ink2_slot_sliding(g, l))
    {
      p[n++] = state_part(for_load ? k->d : (void *)ink2_tail_last(k, wn), (uint64_t)wn * k->row * k->esize);
      p[n++] = state_part(for_load ? v->d : (void *)ink2_tail_last(v, wn), (uint64_t)wn * v->row * v->esize);
    }
    else if (!is_mark)
    {
      const uint64_t kr = (uint64_t)g->n_kv_heads * INK2_KV8_RECORD;
      const uint64_t vr = (uint64_t)g->n_kv_heads * (f->v8 ? INK2_KV8_RECORD : INK2_KV5_RECORD);
      p[n++] = state_part_paged(f->k_pool[l], (uint64_t)h->pos * kr, s->kv.h_pages, KV_PAGE_TOKENS * kr);
      p[n++] = state_part_paged(f->v_pool[l], (uint64_t)h->pos * vr, s->kv.h_pages, KV_PAGE_TOKENS * vr);
    }
  }
  return n;
}

static void ink2_s_commit(void *seq, const void *head, bool is_mark)
{
  (void)is_mark;
  Ink2Seq *s = seq;
  const Head *h = head;
  s->f->st_busy = false;
  ink2_seq_settle(s, h->pos);
}

static StateSeqOps ink2_s_ops(const Ink2Seq *s)
{
  Ink2Forward *f = s ? s->f : NULL;
  return (StateSeqOps){.state_head_bytes = sizeof(Head),
                       .mark_head_bytes = sizeof(Head),
                       .stream = f ? (void *)f->st : NULL,
                       .ledger = f ? f->ledger : NULL,
                       .kv_pool = f ? f->kv_pool : NULL,
                       .kv_full = f ? &f->kv_full : NULL,
                       .is_broken = ink2_s_broken,
                       .mark_broken = ink2_s_mark_broken,
                       .drain = ink2_s_drain,
                       .reset = ink2_s_reset,
                       .on_partial_mark = ink2_s_mark_broken,
                       .post_save = ink2_s_post_save,
                       .fill_head = ink2_s_fill,
                       .check_head = ink2_s_check,
                       .head_pos = ink2_s_pos,
                       .parts = ink2_s_parts,
                       .seq_kv = ink2_s_kv,
                       .commit = ink2_s_commit};
}

uint64_t ink2_seq_state_bytes(const Ink2Seq *s)
{
  const StateSeqOps ops = ink2_s_ops(s);
  return state_seq_bytes(&ops, s, false);
}

uint64_t ink2_seq_mark_bytes(const Ink2Seq *s)
{
  const StateSeqOps ops = ink2_s_ops(s);
  return state_seq_bytes(&ops, s, true);
}

bool ink2_seq_save_to(const Ink2Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ink2_s_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool ink2_seq_load_from(Ink2Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ink2_s_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
}

bool ink2_seq_mark_save(const Ink2Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ink2_s_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool ink2_seq_mark_load(Ink2Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = ink2_s_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
