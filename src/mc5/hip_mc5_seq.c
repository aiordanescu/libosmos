/* an mc5 sequence (osmos/mc5/forward.h): its pages of every layer's K and V rows - its whole state, so a rollback is
   its position and a mark the position alone; its state saved and loaded (state_parts.h's format) */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/state_seq.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x53354d43u /* "CM5S" */
#define MARK_MAGIC 0x4b354d43u  /* "CM5K" */
#define STATE_VERSION 1u

static uint64_t kv_row(const Mc5Geometry *g) { return q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim)); }

Mc5Seq *mc5_seq_create(Mc5Forward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "no forward"), NULL;
  Mc5Seq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger;
  const uint32_t pages = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, pages ? pages : 1u) &&
            df_rings_alloc(&s->bufs, f->ledger, f->df ? &f->df->geo : NULL, f->df_ring, s->dk, s->dv);
  if (!ok)
    return mc5_seq_destroy(s), gpu_fail_alloc(f->ledger, err, "GPU memory refused (a sequence's state)"), NULL;
  return s;
}

static bool drain_if_busy(Mc5Forward *f)
{
  if (!f || !f->st || !f->st_busy)
    return true;
  if (!gpu_stream_drain((void *)f->st))
    return false;
  f->st_busy = false;
  return true;
}

void mc5_seq_destroy(Mc5Seq *s)
{
  if (!s)
    return;
  (void)drain_if_busy(s->f); /* SCOPE.md: drain async GPU stream before freeing rings/pages */
  kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  gpu_bufs_free(&s->bufs);
  free(s);
}

int32_t mc5_seq_position(const Mc5Seq *s) { return s ? s->pos : -1; }
uint32_t mc5_seq_pages(const Mc5Seq *s) { return s ? s->kv.n_pages : 0; }

bool mc5_seq_prompt(Mc5Seq *s, uint32_t end)
{
  if (!s || s->broken || end > s->f->max_ctx)
    return false;
  s->prompt_end = end;
  return true;
}

bool mc5_seq_draft_ready(const Mc5Seq *s)
{
  if (!s || !s->f || s->broken)
    return false;
  return !s->f->df || (s->df.pos == s->pos && !df_ovf_is_poisoned(&s->f->df_ovf_trk, s->df.seed_gen));
}

uint32_t mc5_seq_reach(const Mc5Seq *s) { return s && !s->broken ? s->back : 0; }

/* the rows past the position never read again: the position, its pages past it given back */
bool mc5_seq_rollback(Mc5Seq *s, uint32_t n)
{
  if (!s || s->broken || n > mc5_seq_reach(s))
    return false;
  if (!n)
    return true;
  if (!drain_if_busy(s->f))
    return s->broken = true, false;
  s->pos -= (int32_t)n, s->back -= n;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  df_cursor_rewind(&s->df, s->f->df_ring, s->pos, ++s->f->df_gen);
  return true;
}

void mc5_seq_fail(Mc5Seq *s)
{
  if (s)
    s->broken = true;
}

bool mc5_seq_reset(Mc5Seq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "no sequence");
  if (!drain_if_busy(s->f))
    return s->broken = true, osmos_fail(err, "a GPU call failed (before sequence reset)");
  kv_pool_release(s->f->kv_pool, &s->kv);
  s->pos = 0, s->back = 0, s->prompt_end = 0, s->broken = false;
  s->step_n = 0;
  df_cursor_reset(&s->df, 0, ++s->f->df_gen); /* no step to seed from, no context */
  return true;
}

typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t pad;
} Header;

static bool mc5_s_broken(const void *seq) { return ((const Mc5Seq *)seq)->broken; }
static void mc5_s_mark_broken(void *seq) { ((Mc5Seq *)seq)->broken = true; }
static bool mc5_s_drain(const void *seq) { return drain_if_busy(((const Mc5Seq *)seq)->f); }
static void mc5_s_reset(void *seq) { (void)mc5_seq_reset((Mc5Seq *)seq, NULL); }
static void mc5_s_post_save(const void *seq, bool is_mark)
{
  if (!is_mark)
    ((Mc5Forward *)((const Mc5Seq *)seq)->f)->st_busy = false;
}
static int32_t mc5_s_pos(const void *head, bool is_mark)
{
  (void)is_mark;
  return ((const Header *)head)->pos;
}
static KvSeqPages *mc5_s_kv(void *seq) { return &((Mc5Seq *)seq)->kv; }

static void mc5_s_fill(const void *seq, void *head, bool is_mark)
{
  const Mc5Seq *s = seq;
  *(Header *)head = (Header){is_mark ? MARK_MAGIC : STATE_MAGIC, STATE_VERSION, mc5_identity(s->f), s->pos, 0};
}

static const char *mc5_s_check(const void *seq, const void *head, bool is_mark)
{
  const Mc5Seq *s = seq;
  const Header *h = head;
  const char *bad = state_head_check(h->magic, is_mark ? MARK_MAGIC : STATE_MAGIC, h->version, STATE_VERSION,
                                     h->identity, mc5_identity(s->f));
  if (!bad && h->pad != 0)
    bad = is_mark ? "a mark header's reserved pad is nonzero" : "a state header's reserved pad is nonzero";
  return bad ? bad : state_pos_check(h->pos, is_mark ? (uint32_t)s->pos : s->f->max_ctx);
}

static int mc5_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *p, int cap)
{
  (void)for_load;
  if (is_mark)
    return 0;
  const Mc5Seq *s = seq;
  const Header *h = head;
  const Mc5Forward *f = s->f;
  if (2 * f->w->geo.n_layers > cap)
    return -1;
  const uint64_t row = kv_row(&f->w->geo);
  int n = 0;
  for (int l = 0; l < f->w->geo.n_layers; l++)
  {
    p[n++] = state_part_paged(f->kc[l], (uint64_t)h->pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
    p[n++] = state_part_paged(f->vc[l], (uint64_t)h->pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
  }
  return n;
}

static void mc5_s_commit(void *seq, const void *head, bool is_mark)
{
  (void)is_mark;
  Mc5Seq *s = seq;
  const Header *h = head;
  s->f->st_busy = false;
  s->pos = h->pos, s->back = 0, s->prompt_end = 0, s->broken = false, s->step_n = 0;
  df_cursor_reset(&s->df, s->pos, ++s->f->df_gen);
}

static StateSeqOps mc5_s_ops(const Mc5Seq *s)
{
  Mc5Forward *f = s ? s->f : NULL;
  return (StateSeqOps){.state_head_bytes = sizeof(Header),
                       .mark_head_bytes = sizeof(Header),
                       .stream = f ? f->st : NULL,
                       .ledger = f ? f->ledger : NULL,
                       .kv_pool = f ? f->kv_pool : NULL,
                       .kv_full = f ? &f->kv_full : NULL,
                       .is_broken = mc5_s_broken,
                       .mark_broken = mc5_s_mark_broken,
                       .drain = mc5_s_drain,
                       .reset = mc5_s_reset,
                       .post_save = mc5_s_post_save,
                       .fill_head = mc5_s_fill,
                       .check_head = mc5_s_check,
                       .head_pos = mc5_s_pos,
                       .parts = mc5_s_parts,
                       .seq_kv = mc5_s_kv,
                       .commit = mc5_s_commit};
}

uint64_t mc5_seq_state_bytes(const Mc5Seq *s)
{
  const StateSeqOps ops = mc5_s_ops(s);
  return state_seq_bytes(&ops, s, false);
}

bool mc5_seq_save_to(const Mc5Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = mc5_s_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool mc5_seq_load_from(Mc5Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  const StateSeqOps ops = mc5_s_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
}

uint64_t mc5_seq_mark_bytes(const Mc5Seq *s)
{
  const StateSeqOps ops = mc5_s_ops(s);
  return state_seq_bytes(&ops, s, true);
}

bool mc5_seq_mark_save(const Mc5Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = mc5_s_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool mc5_seq_mark_load(Mc5Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  const StateSeqOps ops = mc5_s_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
