#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
#include "osmos/ds4/drafter.h"
#include "osmos/ds4/forward.h"

/* DeepSeek-V4.1-Flash behind the engine: each call the forward's and the drafter's own - its decode in the lane's
   order (ForwardOptions' lane, cpu_threads 0: every expert on the GPU) */

_Static_assert(DRAFTER_BLOCK <= OSMOS_MAX_BLOCK, "DSpark's block within the engine's");

typedef struct Model
{
  Gguf *g, *table, *overlay;
  Weights *w;
} Model;

typedef struct Eng
{
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  Forward *f;
  Drafter *d;      /* or NULL */
  uint64_t *picks; /* or NULL: held while the forward is */
  Seq **seqs;      /* a batch's sequences, FORWARD_MAX_TOKENS of them */
  uint32_t rows;   /* the forward's logit_rows: a decode step's most tokens (the facts' round_tokens) */
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  weights_destroy(m->w);
  gguf_destroy(m->g);
  gguf_destroy(m->table);
  gguf_destroy(m->overlay);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  if (files->lsa)
    return osmos_fail(err, "this family reads no LSA maps (--lsa: LFM3's)"), NULL;
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  char gerr[OSMOS_ERR] = "";
  if (!(m->g = gguf_create(files->model, gerr)) || (files->table && !(m->table = gguf_create(files->table, gerr))) ||
      (files->overlay && !(m->overlay = gguf_create(files->overlay, gerr))))
    return osmos_fail(err, "%s", gerr), m_close(m), NULL;
  const WeightsOptions wo = {m->g, m->table, m->overlay};
  if (!(m->w = weights_create_with(&wo, err)))
    return m_close(m), NULL;
  const Geometry *geo = &m->w->geo;
  const GgufKv *ctx = gguf_kv(m->g, "deepseek41.context_length");
  *facts = (OsmosFacts){"deepseek41", (uint32_t)geo->n_vocab,
                         ctx && ctx->type == GGUF_UINT32 ? (uint32_t)ctx->v.u : 0,
                         (uint32_t)((geo->n_experts - 1) / geo->n_used), (uint32_t)geo->window, true};
  if (!facts->native_ctx)
    return osmos_fail(err, "deepseek41.context_length: missing"), m_close(m), NULL;
  return m;
}

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  forward_destroy(e->f);
  free(e->picks);
  free(e->seqs);
  free(e);
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  Eng *e = calloc(1, sizeof *e);
  if (!e || !(e->seqs = malloc(FORWARD_MAX_TOKENS * sizeof *e->seqs)))
    return free(e), osmos_fail(err, "out of memory"), NULL;
  const size_t n_picks = (size_t)m->w->geo.n_layers * (size_t)m->w->geo.n_experts;
  if (o->picks && !(e->picks = osmos_read_picks(o->picks, n_picks, err)))
    return e_destroy(e), NULL;
  e->rows = (uint32_t)((m->w->geo.n_experts - 1) / m->w->geo.n_used); /* m_open's round_tokens */
  uint32_t kv_tokens = o->kv_tokens;
  if (o->kv_bytes)
  {
    const Geometry *g = &m->w->geo;
    uint64_t page_b = 0;
    for (int l = 0; l < g->n_layers; l++)
      if (g->kv_source[l] && g->compress[l])
      {
        const uint64_t rows = KV_PAGE_TOKENS / (uint32_t)g->compress[l];
        page_b += rows * kv_row_bytes(KV_FP4_E4M3, (uint32_t)g->head_dim);
        if (g->ix_source[l])
          page_b += rows * kv_row_bytes(KV_FP4_POW2, (uint32_t)g->ix_head_dim);
      }
    if (!osmos_kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
      return e_destroy(e), NULL;
  }
  /* whole: the lane (every engine's, all its experts on the GPU), the NPU, the drafter - the forward's own */
  const ForwardOptions fo = {m->w->geo.n_layers,
                             o->max_ctx,
                             o->budget,
                             e->picks,
                             osmos_step_tokens(o, FORWARD_MAX_TOKENS),
                             o->no_guess,
                             o->fill_set,
                             o->fill,
                             0,
                             e->rows,
                             ledger,
                             true,
                             0,
                             NULL,
                             o->npu,
                             o->npu_share > 0 ? o->npu_share : OSMOS_NPU_SHARE_DS,
                             o->drafter,
                             o->no_int8,
                             kv_tokens,
                             {o->loop, o->loop_passes, o->loop_cd,
                              o->loop_cd_first ? DS4_LOOP_REF_FIRST : DS4_LOOP_REF_PREV}};
  if (!(e->f = forward_create_with(m->w, &fo, err)))
    return e_destroy(e), NULL;
  e->d = forward_drafter(e->f); /* (borrowed: the forward's) */
  return e;
}

static uint64_t e_identity(const void *p) { return forward_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Forward *f = ((const Eng *)p)->f;
  s->budget = forward_budget(f), s->cpu_picks = forward_cpu_picks(f);
  forward_guesses(f, &s->streamed, &s->guessed, &s->guess_read);
  forward_waits(f, s->waits, s->wait_ns);
  s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = forward_kv_bytes(f), s->kv_pages = forward_kv_pages(f);
  s->kv_used = forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
}

static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  Eng *e = p;
  uint32_t n = 0; /* (the forward takes a token's sequence each: the runs laid out) */
  for (uint32_t r = 0; r < runs; r++)
    for (uint32_t t = 0; t < len[r]; t++, n++)
    {
      if (n == FORWARD_MAX_TOKENS)
        return osmos_fail(err, "a batch of more than the forward's max_tokens");
      e->seqs[n] = run[r];
    }
  forward_reading(e->f, read); /* a prompt's read: the large steps' math at any size */
  const bool ok = forward_batch(e->f, e->seqs, tokens, n, err);
  forward_reading(e->f, false);
  return ok;
}

/* a prompt's read: osmos_batch with the forward reading (forward_reading) - its bits a prompt's, not a decode's, at
   any step size, so a turn continued after a reused prefix reads its rest as a fresh read reads it */

/* the batch's row r among the rows the forward keeps (the last kept of n), or -1 */
static void e_kept(const void *p, KeptView *k) { forward_kept_view(((const Eng *)p)->f, k); }

static uint32_t e_block(const void *p) { return ((const Eng *)p)->d ? DRAFTER_BLOCK : 0; }
static bool e_whole(const void *p) { return forward_whole(((const Eng *)p)->f); }

static void *s_create(void *p, char err[OSMOS_ERR]) { return seq_create(((Eng *)p)->f, err); }
static void s_destroy(void *s) { seq_destroy(s); }
static bool s_reset(void *s, char err[OSMOS_ERR]) { return seq_reset(s, err); }
static bool s_prompt(void *s, uint32_t end) { return seq_prompt(s, end); }
static bool s_rollback(void *s, uint32_t n) { return seq_rollback(s, n); }
static uint32_t s_reach(const void *s) { return seq_reach(s); }
static int32_t s_position(const void *s) { return seq_position(s); }
static uint64_t s_state_bytes(const void *s) { return seq_state_bytes(s); }

static bool s_save_to(const void *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  return seq_save_to(s, sink, ctx, err);
}

static bool s_load_from(void *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  return seq_load_from(s, bytes, src, ctx, err);
}

static uint64_t s_mark_bytes(const void *s) { return seq_mark_bytes(s); }
static bool s_mark_save(const void *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  return seq_mark_save(s, out, bytes, err);
}
static bool s_mark_load(void *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  return seq_mark_load(s, in, bytes, err);
}

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return drafter_seed(((Eng *)p)->d, s, from, to, err);
}

/* the sequences' drafts in passes of DRAFTER_LANES (drafter_draft_all: the drafter once a pass for them all) */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  _Static_assert(DRAFTER_BLOCK <= OSMOS_MAX_BLOCK, "a lane's drafts within the engine's row");
  Eng *e = p;
  Seq *s[DRAFTER_LANES];
  for (uint32_t at = 0; at < n; at += DRAFTER_LANES)
  {
    const uint32_t k = n - at < DRAFTER_LANES ? n - at : DRAFTER_LANES;
    for (uint32_t i = 0; i < k; i++)
      s[i] = oseq_impl(seqs[at + i]);
    if (!drafter_draft_all(e->d, s, y + at, k, conf_min, cum_min, drafts[at], conf[at], OSMOS_MAX_BLOCK, counts + at,
                           err))
      return false;
    e->draft_passes++;
  }
  return true;
}

static bool e_kv_full(const void *p) { return forward_kv_full(((const Eng *)p)->f); }
static uint32_t s_pages(const void *s) { return seq_pages(s); }

const OsmosFamily osmos_ds4 = {
    "deepseek41",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_PICKS | OSMOS_TAKES_NO_GUESS | OSMOS_TAKES_DRAFTER | OSMOS_TAKES_NPU |
        OSMOS_TAKES_LOOP, /* its options (engine_impl.h) */
    m_open,   m_close,   e_create, e_destroy,  e_identity,    e_stats,
    e_step,       e_kept,  e_block,  s_create,   s_destroy, s_reset,     s_prompt, s_rollback,
    s_reach,      s_position, s_state_bytes, s_save_to, s_load_from, s_seed,        s_draft_all, /* its drafts one sequence at a time */
    true, /* a prompt's read: the large steps' math at any size (forward_reading) */
    s_mark_bytes, s_mark_save, s_mark_load, /* lightweight marks (window/pending/drafter rings; trims paged KV) */
    NULL, /* (its reads apart always) */
    e_whole,
    NULL,
    e_kv_full,
    s_pages,
};
