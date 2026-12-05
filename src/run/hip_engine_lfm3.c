#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/lfm3/forward.h"
#include "osmos/lsa.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"

/* LiquidAI's LFM3 (lfm3: osmos1.7b) behind the engine: every weight resident, lfm3's sequence (DESIGN.md, "LFM3 step
   2"). a batch is a decode's math, a prompt's read the matrix cores' (two maths, as q35's and hy4's), each a token's
   bits however its step is split or shared; the logits of the kept rows alone. its drafter o->drafter's GGUF, a
   DFlash2 (lfm3_dflash_*: q4x's drafter on LFM3's taps), or none: block 0 */
_Static_assert(LFM3_MAX_BACK >= OSMOS_MAX_BLOCK, "a drafted round's tokens within a rollback's reach");
_Static_assert(Q4X_DFLASH_BLOCK_MAX - 1 <= OSMOS_MAX_BLOCK, "a DFlash block's drafts within the engine's");

/* a step's most tokens when the server names none (a prompt's chunk), and a round's most kept rows */
#define LFM3_STEP_TOKENS 2048
#define LFM3_LOGIT_ROWS (OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1))

typedef struct Model
{
  Gguf *g;
  Lfm3Weights *w;
  char *lsa; /* the maps' path (its forwards' lsa), NULL dense */
} Model;

typedef struct Eng
{
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  Lfm3Forward *f;
  Gguf *dg;      /* the drafter's file, or NULL */
  Q4xDflash *df; /* its DFlash2, or NULL */
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  lfm3_weights_destroy(m->w);
  free(m->lsa);
  gguf_destroy(m->g);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  if (files->table || files->overlay)
    return osmos_fail(err, "no table file or overlay is read"), NULL;
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if (!(m->g = gguf_create(files->model, err)) || !(m->w = lfm3_weights_create(m->g, err)))
    return m_close(m), NULL;
  if (files->lsa && !(m->lsa = strdup(files->lsa)))
    return osmos_fail(err, "out of memory"), m_close(m), NULL;
  const Lfm3Geometry *geo = &m->w->geo;
  /* seed_window: a DFlash2 drafter's context the prompt's last Q4X_DFLASH_WINDOW_MAX positions (its sliding window at
     most, the loader's check) - 0 would leave every prompt unseeded, a drafted turn refused */
  *facts = (OsmosFacts){"lfm3", (uint32_t)geo->n_vocab, geo->native_ctx, LFM3_LOGIT_ROWS, Q4X_DFLASH_WINDOW_MAX, false};
  return m;
}

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  lfm3_forward_destroy(e->f);
  q4x_dflash_destroy(e->df);
  gguf_destroy(e->dg);
  free(e);
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  Eng *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  if (o->drafter)
  {
    if (!(e->dg = gguf_create(o->drafter, err)))
      return e_destroy(e), NULL;
    const Lfm3Geometry *geo = &m->w->geo;
    const Q4xDflashTarget t = {geo->n_embd, geo->n_vocab, geo->n_layers, 0, false};
    if (!(e->df = q4x_dflash_create_for(e->dg, &t, err)))
      return e_destroy(e), NULL;
  }
  const uint32_t steps = osmos_step_tokens(o, LFM3_STEP_TOKENS);
  Lfm3Stage stages[LFM3_MAX_STAGES]; /* (the forward copies its table at its making) */
  uint32_t n_stages = 0;
  if (o->rope_stages && !lfm3_stages_parse(o->rope_stages, stages, &n_stages))
    return osmos_fail(err, "rope_stages: not from:factor,... (at most %d, each a 32-bit integer)", LFM3_MAX_STAGES),
           e_destroy(e), NULL;
  uint32_t kv_tokens = o->kv_tokens;
  if (o->kv_bytes)
  {
    const Lfm3Geometry *g = &m->w->geo;
    const uint64_t kv_slab = (uint64_t)KV_PAGE_TOKENS * q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim));
    const uint64_t lsa_slab = m->lsa ? (uint64_t)LSA_WINDOW * LSA_DIM * 4u + (uint64_t)LSA_BUCKETS * LSA_DIM * 4u +
                                           (uint64_t)LSA_BUCKETS * LSA_CAP * 4u
                                     : 0;
    uint64_t page_b = 0;
    for (int l = 0; l < g->n_layers; l++)
      if (g->kind[l] == LFM3_FULL)
        page_b += 2 * kv_slab + lsa_slab;
    if (!osmos_kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
      return e_destroy(e), NULL;
  }
  const Lfm3Options ho = {.max_tokens = steps,
                          .max_ctx = o->max_ctx,
                          .logit_rows = LFM3_LOGIT_ROWS,
                          .head = LFM3_HEAD_Q8_0,
                          .lsa = m->lsa,
                          .stages = o->rope_stages ? stages : NULL,
                          .n_stages = n_stages,
                          .dflash = e->df,
                          .ledger = ledger,
                          .npu = o->npu,
                          .npu_share = o->npu_share,
                          .kv_tokens = kv_tokens};
  if (!(e->f = lfm3_forward_create(m->w, &ho, err)))
    return e_destroy(e), NULL;
  return e;
}

static uint64_t e_identity(const void *p) { return lfm3_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Lfm3Forward *f = ((const Eng *)p)->f;
  s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = lfm3_forward_kv_bytes(f), s->kv_pages = lfm3_forward_kv_pages(f);
  s->kv_used = lfm3_forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
}

/* the batch's sequences one step (each one's consecutive tokens a run), LFM3_MAX_RUNS at a time */
static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  _Static_assert(LFM3_MAX_RUNS == OSMOS_FAMILY_RUNS, "a step's runs the engine's");
  return (read ? lfm3_step_read : lfm3_step_runs)(((Eng *)p)->f, (Lfm3Seq *const *)run, len, runs, tokens, err);
}

static void e_kept(const void *p, KeptView *k) { lfm3_kept(((const Eng *)p)->f, k); }

static uint32_t e_block(const void *p)
{
  const Eng *e = p;
  return e->df ? (uint32_t)e->df->geo.block - 1 : 0;
}

static void *s_create(void *p, char err[OSMOS_ERR]) { return lfm3_seq_create(((Eng *)p)->f, err); }
static void s_destroy(void *s) { lfm3_seq_destroy(s); }
static bool s_reset(void *s, char err[OSMOS_ERR]) { return lfm3_seq_reset(s, err); }
static bool s_prompt(void *s, uint32_t end) { return lfm3_seq_prompt(s, end); }
static bool s_rollback(void *s, uint32_t n) { return lfm3_seq_rollback(s, n); }
static uint32_t s_reach(const void *s) { return lfm3_seq_reach(s); }
static int32_t s_position(const void *s) { return lfm3_seq_position(s); }
static uint64_t s_state_bytes(const void *s) { return lfm3_seq_state_bytes(s); }

static bool s_save_to(const void *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  return lfm3_seq_save_to(s, sink, ctx, err);
}

static bool s_load_from(void *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  return lfm3_seq_load_from(s, bytes, src, ctx, err);
}

static uint64_t s_mark_bytes(const void *s) { return lfm3_seq_mark_bytes(s); }
static bool s_mark_save(const void *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  return lfm3_seq_mark_save(s, out, bytes, err);
}
static bool s_mark_load(void *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  return lfm3_seq_mark_load(s, in, bytes, err);
}

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  Eng *e = p;
  return !e->df || lfm3_dflash_seed(e->f, s, from, to, err); /* no drafter: nothing to seed */
}

static int s_draft(void *p, void *s, int32_t y, float conf_min, float cum_min, int32_t *drafts, float *conf,
                   char err[OSMOS_ERR])
{
  Eng *e = p;
  return e->df ? lfm3_dflash_draft(e->f, s, y, e_block(e), conf_min, cum_min, drafts, conf, err) : 0;
}

/* the drafter not yet batched: one sequence after another, each a pass (engine_draft_each) */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  return engine_draft_each(p, s_draft, seqs, y, n, conf_min, cum_min, drafts, conf, counts,
                           &((Eng *)p)->draft_passes, err);
}

static bool e_kv_full(const void *p) { return lfm3_forward_kv_full(((const Eng *)p)->f); }
static uint32_t s_pages(const void *s) { return lfm3_seq_pages(s); }

const OsmosFamily osmos_lfm3 = {
    "lfm3",
    OSMOS_TAKES_DRAFTER | OSMOS_TAKES_ROPE_STAGES | OSMOS_TAKES_NPU, /* its options (engine_impl.h) */
    m_open,     m_close,       e_create,  e_destroy,   e_identity, e_stats,
    e_step,       e_kept,      e_block,   s_create,    s_destroy, s_reset,  s_prompt, s_rollback,
    s_reach,       s_position, s_state_bytes, s_save_to, s_load_from, s_seed,     s_draft_all,
    true, /* a prompt's read the matrix cores' math, a decode's the matvecs': two maths (lfm3_step_read)  */
    s_mark_bytes, s_mark_save, s_mark_load, /* lightweight marks (conv + sliding rings; trims full KV pages) */
    NULL, /* (its reads apart always) */
    NULL, NULL,
    e_kv_full,
    s_pages,
    NULL,
};
