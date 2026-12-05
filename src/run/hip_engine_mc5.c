#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/mc5/forward.h"
#include "osmos/q4x/dflash.h"
#include "osmos/model/gguf.h"
#include "osmos/run/fit.h"

/* OpenBMB's MiniCPM5 (minicpm5_moe) behind the engine: the dense weights resident, the routed experts through the
   membrane (every one resident at the packs' sizes), mc5's sequence - its pages its whole state. a batch is a
   decode's math, a prompt's read the matrix cores' (two maths), each a token's bits however its step is split or
   shared; the logits of the kept rows alone. its drafter o->drafter's GGUF - OpenBMB's DSpark (mc5_dspark_*: the
   DFlash core's DSpark mode on MiniCPM5's taps) - or none: block 0 */
_Static_assert(MC5_MAX_BACK >= OSMOS_MAX_BLOCK, "a drafted round's tokens within a rollback's reach");
_Static_assert(Q4X_DFLASH_BLOCK_MAX <= OSMOS_MAX_BLOCK, "a DSpark block's drafts (its every place) within the engine's");

/* a step's most tokens when the server names none (a prompt's chunk: MM_MAX_TOKENS, the matrix cores' launch), and a
   round's most kept rows */
#define MC5_STEP_TOKENS 2048
#define MC5_LOGIT_ROWS (OSMOS_MAX_LANES * (OSMOS_MAX_BLOCK + 1))

typedef struct Model
{
  Gguf *g;
  Mc5Weights *w;
} Model;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  mc5_weights_destroy(m->w);
  gguf_destroy(m->g);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  if (files->lsa)
    return osmos_fail(err, "this family reads no LSA maps (--lsa: LFM3's)"), NULL;
  if (files->table || files->overlay)
    return osmos_fail(err, "minicpm5_moe: no table file or overlay is read"), NULL;
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if (!(m->g = gguf_create(files->model, err)) || !(m->w = mc5_weights_create(m->g, err)))
    return m_close(m), NULL;
  const Mc5Geometry *geo = &m->w->geo;
  /* seed_window: the drafter's context the prompt's last Q4X_DFLASH_WINDOW_MAX positions (its window at most) */
  *facts = (OsmosFacts){"minicpm5_moe", (uint32_t)geo->n_vocab, geo->native_ctx, MC5_LOGIT_ROWS,
                        Q4X_DFLASH_WINDOW_MAX, true};
  return m;
}

typedef struct Eng
{
  Mc5Forward *f;
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  Gguf *dg;              /* the drafter's file, or NULL */
  Q4xDflash *df;         /* its DSpark, or NULL */
} Eng;

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  mc5_forward_destroy(e->f);
  q4x_dflash_destroy(e->df);
  gguf_destroy(e->dg);
  free(e);
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  const Mc5Geometry *g = &m->w->geo;
  Eng *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  uint32_t kv_tokens = o->kv_tokens;
  const uint64_t page_b =
      2ull * (uint64_t)g->n_layers * KV_PAGE_TOKENS * q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim));
  if (!osmos_kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
    return e_destroy(e), NULL;
  if (o->drafter)
  {
    const Q4xDflashTarget t = {g->n_embd, g->n_vocab, g->n_layers, 0, false};
    if (!(e->dg = gguf_create(o->drafter, err)) || !(e->df = q4x_dflash_create_for(e->dg, &t, err)))
      return e_destroy(e), NULL;
  }
  /* the experts sized to the budget (budget auto's builds: the first the smallest) */
  const Mc5Options mo = {.max_tokens = osmos_step_tokens(o, MC5_STEP_TOKENS), .max_ctx = o->max_ctx,
                         .logit_rows = MC5_LOGIT_ROWS, .budget = o->budget, .ledger = ledger, .no_int8 = o->no_int8,
                         .kv_tokens = kv_tokens, .dspark = e->df,
                         .dspark_q8 = true}; /* (its Q8_0 copy: 7.0 ms a draft against BF16's 11.1, acceptance the same:
                                                test_mc5_dspark_gpu) */
  if (!(e->f = mc5_forward_create(m->w, &mo, err)))
    return e_destroy(e), NULL;
  return e;
}

static Mc5Forward *fwd(const void *p) { return ((const Eng *)p)->f; }

static uint64_t e_identity(const void *p) { return mc5_identity(fwd(p)); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Mc5Forward *f = fwd(p);
  s->budget = mc5_forward_bytes(f), s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = mc5_forward_kv_bytes(f), s->kv_pages = mc5_forward_kv_pages(f);
  s->kv_used = mc5_forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
}

static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  _Static_assert(MC5_MAX_RUNS == OSMOS_FAMILY_RUNS, "a step's runs the engine's");
  return (read ? mc5_step_read : mc5_step_runs)(fwd(p), (Mc5Seq *const *)run, len, runs, tokens, err);
}

static void e_kept(const void *p, KeptView *k) { mc5_kept(fwd(p), k); }
/* a round's drafts: DSpark's every block place (from the anchor's), within a rollback's reach */
static uint32_t e_block(const void *p)
{
  const Eng *e = p;
  return e->df ? ((uint32_t)e->df->geo.block < MC5_MAX_BACK ? (uint32_t)e->df->geo.block : MC5_MAX_BACK - 1) : 0;
}
static bool e_whole(const void *p) { return mc5_forward_whole(fwd(p)); }
static bool e_kv_full(const void *p) { return mc5_forward_kv_full(fwd(p)); }

static void *s_create(void *p, char err[OSMOS_ERR]) { return mc5_seq_create(fwd(p), err); }
static void s_destroy(void *s) { mc5_seq_destroy(s); }
static bool s_reset(void *s, char err[OSMOS_ERR]) { return mc5_seq_reset(s, err); }
static bool s_prompt(void *s, uint32_t end) { return mc5_seq_prompt(s, end); }
static bool s_rollback(void *s, uint32_t n) { return mc5_seq_rollback(s, n); }
static uint32_t s_reach(const void *s) { return mc5_seq_reach(s); }
static int32_t s_position(const void *s) { return mc5_seq_position(s); }
static uint64_t s_state_bytes(const void *s) { return mc5_seq_state_bytes(s); }
static uint32_t s_pages(const void *s) { return mc5_seq_pages(s); }

static bool s_save_to(const void *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  return mc5_seq_save_to(s, sink, ctx, err);
}

static bool s_load_from(void *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  return mc5_seq_load_from(s, bytes, src, ctx, err);
}

static uint64_t s_mark_bytes(const void *s) { return mc5_seq_mark_bytes(s); }
static bool s_mark_save(const void *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  return mc5_seq_mark_save(s, out, bytes, err);
}
static bool s_mark_load(void *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  return mc5_seq_mark_load(s, in, bytes, err);
}

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return !((const Eng *)p)->df || mc5_dspark_seed(fwd(p), s, from, to, err); /* no drafter: nothing to seed */
}

static bool s_seed_all(void *p, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                       char err[OSMOS_ERR])
{
  Eng *e = p;
  if (!e->df)
    return true;
  Mc5Seq *s[MC5_MAX_RUNS];
  for (uint32_t at = 0; at < n; at += MC5_MAX_RUNS)
  {
    const uint32_t k = n - at < MC5_MAX_RUNS ? n - at : MC5_MAX_RUNS;
    for (uint32_t i = 0; i < k; i++)
      s[i] = oseq_impl(seqs[at + i]);
    if (!mc5_dspark_seed_all(e->f, s, from + at, to + at, k, err))
      return false;
  }
  return true;
}

/* the round's sequences in passes of MC5_DRAFT_LANES (mc5_dspark_draft_all: the lanes' blocks one drafter pass, each
   lane's drafts the bits of drafting it alone) */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  if (!e->df)
  {
    for (uint32_t i = 0; i < n; i++)
      counts[i] = 0;
    return true;
  }
  for (uint32_t at = 0; at < n; at += MC5_DRAFT_LANES)
  {
    const uint32_t k = n - at < MC5_DRAFT_LANES ? n - at : MC5_DRAFT_LANES;
    Mc5Seq *s[MC5_DRAFT_LANES];
    for (uint32_t i = 0; i < k; i++)
      s[i] = oseq_impl(seqs[at + i]);
    if (!mc5_dspark_draft_all(e->f, s, y + at, k, e_block(p), conf_min, cum_min, drafts[at], conf[at],
                              OSMOS_MAX_BLOCK, counts + at, err))
      return false;
    e->draft_passes++;
  }
  return true;
}

const OsmosFamily osmos_mc5 = {
    "minicpm5_moe",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_DRAFTER, /* its options (engine_impl.h) */
    m_open,       m_close,     e_create,    e_destroy, e_identity, e_stats,
    e_step,       e_kept,      e_block,     s_create,  s_destroy,  s_reset, s_prompt, s_rollback,
    s_reach,      s_position,  s_state_bytes, s_save_to, s_load_from,
    s_seed,       s_draft_all,
    true,         /* a prompt's read the matrix cores' math, a decode's the matvecs': two maths (mc5_step_read) */
    s_mark_bytes, s_mark_save, s_mark_load, /* a mark: the position alone */
    NULL,         e_whole,     NULL,        e_kv_full, s_pages,
    s_seed_all,
};
