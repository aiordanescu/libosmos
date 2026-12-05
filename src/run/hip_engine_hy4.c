#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <string.h>
#include "engine_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/hy4/forward.h"
#include "osmos/run/fit.h"
#include "osmos/model/gguf.h"

/* Tencent's Hy4-flash (hy_v4_flash) behind the engine: every weight resident but the Engram table (its rows read from
   the model's file a step at a time), hy4's sequence. a batch is a decode's math, a prompt's read the matrix cores'
   (two maths, as DeepSeek's and q35's), each a token's bits however its step is split or shared; the logits of the
   kept rows alone. the drafter, when named, DFly2 (the release's model-00148-of-00148.safetensors): HY4_DFLY_DRAFTS
   a round, verified in a decode's step */
_Static_assert(HY4_MAX_BACK >= OSMOS_MAX_BLOCK, "a drafted round's tokens within a rollback's reach");

/* a step's most tokens when the server names none (a prompt's chunk), and a round's most kept rows */
#define HY4_STEP_TOKENS 2048
#define HY4_LOGIT_ROWS (OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1))
#define HY4_MAX_FILES 16

typedef struct Model
{
  Gguf *g;
  Hy4Weights *w;
  int fds[HY4_MAX_FILES]; /* the model's files, open: the Engram rows' reads */
} Model;

typedef struct Eng
{
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  Hy4Forward *f;
  uint32_t drafts; /* a round's drafts (DFly2's), 0 without a drafter */
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  for (int i = 0; i < HY4_MAX_FILES; i++)
    if (m->fds[i] >= 0)
      close(m->fds[i]);
  hy4_weights_destroy(m->w);
  gguf_destroy(m->g);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  if (files->lsa)
    return osmos_fail(err, "this family reads no LSA maps (--lsa: LFM3's)"), NULL;
  if (files->table || files->overlay)
    return osmos_fail(err, "hy_v4_flash: its Engram table is the model's own; no table file or overlay is read"), NULL;
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  for (int i = 0; i < HY4_MAX_FILES; i++)
    m->fds[i] = -1;
  if (!(m->g = gguf_create(files->model, err)) || !(m->w = hy4_weights_create(m->g, err)))
    return m_close(m), NULL;
  if (m->g->n_files > HY4_MAX_FILES)
    return osmos_fail(err, "hy_v4_flash: more files than this build opens"), m_close(m), NULL;
  for (int i = 0; i < m->g->n_files; i++)
    if ((m->fds[i] = open(m->g->paths[i], O_RDONLY)) < 0)
      return osmos_fail(err, "hy_v4_flash: a model file not opened (its Engram rows' reads)"), m_close(m), NULL;
  const Hy4Geometry *geo = &m->w->geo;
  *facts = (OsmosFacts){"hy_v4_flash", (uint32_t)geo->n_vocab, geo->native_ctx, HY4_LOGIT_ROWS, 0, true};
  return m;
}

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  hy4_forward_destroy(e->f);
  free(e);
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  Eng *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  uint32_t kv_tokens = o->kv_tokens;
  if (o->kv_bytes)
  {
    const Hy4Geometry *g = &m->w->geo;
    const uint64_t cache_slab = (uint64_t)KV_PAGE_TOKENS * hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, true);
    const uint64_t groups_slab = g->ix_pool ? (uint64_t)(KV_PAGE_TOKENS / (uint32_t)g->ix_pool) * (uint32_t)g->ix_dim * 4u : 0;
    uint64_t page_b = 0;
    for (int l = 0; l < g->n_layers; l++)
      if (!g->sliding[l])
        page_b += cache_slab + groups_slab;
    if (!osmos_kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
      return e_destroy(e), NULL;
  }
  const uint32_t steps = osmos_step_tokens(o, HY4_STEP_TOKENS);
  /* the experts sized to the budget (budget auto's builds: 0 the first, the smallest - a byte, not Hy4Options' 0,
     every expert resident) */
  const Hy4Options ho = {steps, o->max_ctx, HY4_LOGIT_ROWS, false, true,
                         o->budget, ledger, o->drafter, true, o->no_int8, kv_tokens}; /* (DFly2 Q8_0: half its reads) */
  if (!(e->f = hy4_forward_create(m->w, m->fds, &ho, err)))
    return e_destroy(e), NULL;
  e->drafts = o->drafter ? HY4_DFLY_DRAFTS : 0;
  return e;
}

static uint64_t e_identity(const void *p) { return hy4_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Hy4Forward *f = ((const Eng *)p)->f;
  s->budget = hy4_forward_bytes(f), s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = hy4_forward_kv_bytes(f), s->kv_pages = hy4_forward_kv_pages(f);
  s->kv_used = hy4_forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
}

/* the batch's sequences one step (each one's consecutive tokens a run), HY4_MAX_RUNS at a time */
static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  _Static_assert(HY4_MAX_RUNS == OSMOS_FAMILY_RUNS, "a step's runs the engine's");
  return (read ? hy4_step_read : hy4_step_runs)(((Eng *)p)->f, (Hy4Seq *const *)run, len, runs, tokens, err);
}

static void e_kept(const void *p, KeptView *k) { hy4_kept(((const Eng *)p)->f, k); }

static uint32_t e_block(const void *p) { return ((const Eng *)p)->drafts; }
static bool e_whole(const void *p) { return hy4_forward_whole(((const Eng *)p)->f); }

static void *s_create(void *p, char err[OSMOS_ERR]) { return hy4_seq_create(((Eng *)p)->f, err); }
static void s_destroy(void *s) { hy4_seq_destroy(s); }
static bool s_reset(void *s, char err[OSMOS_ERR]) { return hy4_seq_reset(s, err); }
static bool s_prompt(void *s, uint32_t end) { return hy4_seq_prompt(s, end); }
static bool s_rollback(void *s, uint32_t n) { return hy4_seq_rollback(s, n); }
static uint32_t s_reach(const void *s) { return hy4_seq_reach(s); }
static int32_t s_position(const void *s) { return hy4_seq_position(s); }
static uint64_t s_state_bytes(const void *s) { return hy4_seq_state_bytes(s); }

static bool s_save_to(const void *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  return hy4_seq_save_to(s, sink, ctx, err);
}

static bool s_load_from(void *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  return hy4_seq_load_from(s, bytes, src, ctx, err);
}

static uint64_t s_mark_bytes(const void *s) { return hy4_seq_mark_bytes(s); }
static bool s_mark_save(const void *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  return hy4_seq_mark_save(s, out, bytes, err);
}
static bool s_mark_load(void *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  return hy4_seq_mark_load(s, in, bytes, err);
}

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  (void)p, (void)s, (void)from, (void)to, (void)err;
  return true; /* DFly2 reads the target's own state (every step keeps its snapshot): nothing to seed */
}

/* a round's drafts while their probabilities' product is at least this: a verified token reads its own experts, so
   an unlikely one costs more than it brings */
#define HY4_DRAFT_CUM_MIN 0.45f

/* the sequences' drafts in passes of HY4_DRAFT_LANES, a pass's lanes each the same block (hy4_seq_draft_most's: a
   lane near its context's end its own pass; none, 0 drafts) - hy4_seq_draft_all the drafter once a pass */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  _Static_assert(HY4_DFLY_DRAFTS <= OSMOS_MAX_BLOCK, "a lane's drafts within the engine's row");
  Eng *e = p;
  if (cum_min < HY4_DRAFT_CUM_MIN)
    cum_min = HY4_DRAFT_CUM_MIN;
  uint32_t most[OSMOS_MAX_LANES];
  bool done[OSMOS_MAX_LANES];
  for (uint32_t i = 0; i < n; i++)
    most[i] = e->drafts ? hy4_seq_draft_most(e->f, oseq_impl(seqs[i]), y[i], e->drafts) : 0, done[i] = !most[i],
    counts[i] = 0;
  for (uint32_t i = 0; i < n; i++)
  {
    if (done[i])
      continue;
    Hy4Seq *s[HY4_DRAFT_LANES];
    int32_t ys[HY4_DRAFT_LANES];
    uint32_t at[HY4_DRAFT_LANES], k = 0;
    for (uint32_t j = i; j < n && k < HY4_DRAFT_LANES; j++) /* the lanes of i's block, in order */
      if (!done[j] && most[j] == most[i])
        at[k] = j, s[k] = oseq_impl(seqs[j]), ys[k++] = y[j], done[j] = true;
    int32_t d[HY4_DRAFT_LANES][OSMOS_MAX_BLOCK];
    float c[HY4_DRAFT_LANES][OSMOS_MAX_BLOCK];
    int got[HY4_DRAFT_LANES];
    if (!hy4_seq_draft_all(e->f, s, ys, k, most[i], conf_min, cum_min, d[0], c[0], OSMOS_MAX_BLOCK, got, err))
      return false;
    e->draft_passes++;
    for (uint32_t m = 0; m < k; m++)
    {
      counts[at[m]] = got[m];
      memcpy(drafts[at[m]], d[m], sizeof d[m]), memcpy(conf[at[m]], c[m], sizeof c[m]);
    }
  }
  return true;
}

static bool e_kv_full(const void *p) { return hy4_forward_kv_full(((const Eng *)p)->f); }
static uint32_t s_pages(const void *s) { return hy4_seq_pages(s); }

const OsmosFamily osmos_hy4 = {
    "hy_v4_flash",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_DRAFTER, /* its options (engine_impl.h) */
    m_open,     m_close,       e_create,  e_destroy,   e_identity, e_stats,
    e_step,       e_kept,      e_block,   s_create,    s_destroy, s_reset,  s_prompt, s_rollback,
    s_reach,       s_position, s_state_bytes, s_save_to, s_load_from, s_seed,     s_draft_all,
    true, /* a prompt's read the matrix cores' math, a decode's the matvecs': two maths (hy4_step_read)  */
    s_mark_bytes, s_mark_save, s_mark_load, /* lightweight marks (sliding + sparse key rings; trims sparse KV pages) */
    NULL, /* (its reads apart always) */
    e_whole,
    NULL,
    e_kv_full,
    s_pages,
    NULL,
};
