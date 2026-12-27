#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/mc5/forward.h"
#include "osmos/model/adapter.h"
#include "osmos/q4x/dflash.h"
#include "osmos/model/gguf.h"

/* OpenBMB's MiniCPM5 (minicpm5_moe) behind the engine: the dense weights resident, the routed experts through the
   membrane (every one resident at the packs' sizes), mc5's sequence - its pages its whole state. a batch is a
   decode's math, a prompt's read the matrix cores' (two maths), each a token's bits however its step is split or
   shared; the logits of the kept rows alone. its drafter o->drafter's GGUF - OpenBMB's DSpark (mc5_dspark_*: the
   DFlash core's DSpark mode on MiniCPM5's taps) - or none: block 0 */
_Static_assert(MC5_MAX_BACK >= 8, "a drafted round's tokens within a rollback's reach");
_Static_assert(Q4X_DFLASH_BLOCK_MAX <= OSMOS_MAX_BLOCK, "a DSpark block's drafts (its every place) within the engine's");

/* a step's most tokens when the server names none (a prompt's chunk: MM_MAX_TOKENS, the matrix cores' launch), and a
   round's most kept rows */
#define MC5_STEP_TOKENS 2048
#define MC5_LOGIT_ROWS OSMOS_LOGIT_ROWS

typedef struct Model
{
  Gguf *g;
  Mc5Weights *w;
  OsmosAdapter *ad; /* or NULL */
} Model;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  osmos_adapter_destroy(m->ad);
  mc5_weights_destroy(m->w);
  gguf_destroy(m->g);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if (!(m->g = gguf_create(files->model, err)) || !(m->w = mc5_weights_create(m->g, err)))
    return m_close(m), NULL;
  const Mc5Geometry *geo = &m->w->geo;
  if (files->adapter &&
      !(m->ad = osmos_adapter_open(files->adapter, "minicpm5_moe", geo->n_embd, geo->n_layers, NULL, err)))
    return m_close(m), NULL;
  /* seed_window: the drafter's context the prompt's last Q4X_DFLASH_WINDOW_MAX positions (its window at most) */
  *facts = (OsmosFacts){"minicpm5_moe", (uint32_t)geo->n_vocab, geo->native_ctx, MC5_LOGIT_ROWS,
                        Q4X_DFLASH_WINDOW_MAX, true, (uint32_t)geo->n_experts, (uint32_t)geo->n_used, false, false, 0,
                        0, 0, 0, 0, 0, 0, (uint32_t)geo->n_layers, (uint32_t)geo->n_embd, 0};
  osmos_gguf_bytes(m->g, NULL, &facts->model_bytes, &facts->int4_bytes);
  facts->kv_page_bytes =
      2ull * (uint64_t)geo->n_layers * KV_PAGE_TOKENS * q4x_kv_row_bytes((uint32_t)(geo->n_kv_heads * geo->head_dim));
  return m;
}

typedef struct Eng
{
  Mc5Forward *f;
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  Gguf *dg;              /* the drafter's file, or NULL */
  Q4xDflash *df;         /* its DSpark, or NULL */
  uint32_t round_tokens;
  OsmosTapFn tap;
  void *tap_ctx;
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
  if (!kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
    return e_destroy(e), NULL;
  if (o->drafter)
  {
    const Q4xDflashTarget t = {g->n_embd, g->n_vocab, g->n_layers, 0, false, false};
    if (!(e->dg = gguf_create(o->drafter, err)) || !(e->df = q4x_dflash_create_for(e->dg, &t, err)))
      return e_destroy(e), NULL;
  }
  OsmosCalib *calib = NULL;
  if (o->calib && o->calib[0] && !(calib = osmos_calib_open(o->calib, "minicpm5_moe", err)))
    return e_destroy(e), NULL;
  /* the experts sized to the budget (budget auto's builds: the first the smallest) */
  const Mc5Options mo = {.max_tokens = osmos_step_tokens(o, MC5_STEP_TOKENS), .max_ctx = o->max_ctx,
                         .logit_rows = MC5_LOGIT_ROWS, .budget = o->budget, .ledger = ledger, .no_int8 = o->no_int8,
                         .kv_tokens = kv_tokens, .dspark = e->df,
                         .dspark_q8 = true, .int4 = o->int4,
                         .int4_dense = o->int4_dense, /* (its Q8_0 copy: 7.0 ms a draft against BF16's 11.1,
                                                                 acceptance the same: test_mc5_dspark_gpu) */
                         .dense_quant = o->dense_quant, .calib = calib,
                         .adapter = m->ad,
                         .adapter_ov = {o->adapter_strength, o->adapter_rank, o->adapter_layers}};
  e->f = mc5_forward_create(m->w, &mo, err);
  osmos_calib_destroy(calib);
  if (!e->f)
    return e_destroy(e), NULL;
  e->round_tokens = osmos_round_tokens_for(mc5_forward_whole(e->f), g->n_experts, g->n_used, MC5_LOGIT_ROWS, 0);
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
  s->resident_frac = mc5_forward_resident_frac(f);
  mc5_forward_dq_note(f, s->dense_quant, sizeof s->dense_quant);
  mc5_forward_adapter_note(f, s->adapter, sizeof s->adapter);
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
static uint32_t e_round_tokens(const void *p) { return ((const Eng *)p)->round_tokens; }
static uint32_t e_seed_window(const void *p) { const Eng *e = p; return e->df ? (uint32_t)e->df->geo.window : 0u; }
static bool e_kv_full(const void *p) { return mc5_forward_kv_full(fwd(p)); }

static bool s_draft_ready(const void *s) { return mc5_seq_draft_ready((const Mc5Seq *)s); }

OSMOS_SEQ_WRAPPERS(mc5_seq_, mc5_seq_reset)

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return mc5_dspark_seed(fwd(p), s, from, to, err);
}

static bool s_seed_all(void *p, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                       char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_SEED_BATCH(Mc5Seq, MC5_MAX_RUNS, mc5_dspark_seed_all, e->f, seqs, from, to, n, err);
  return true;
}

/* the round's sequences in passes of MC5_DRAFT_LANES (mc5_dspark_draft_all: the lanes' blocks one drafter pass, each
   lane's drafts the bits of drafting it alone) */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_DRAFT_BATCH(Mc5Seq, MC5_DRAFT_LANES, mc5_dspark_draft_all, e->f, e_block(p), seqs, y, n, conf_min, cum_min,
                    drafts, conf, counts, &e->draft_passes, err);
  return true;
}

static bool e_calib_register(const void *p, struct OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  return mc5_calib_register(fwd(p), tap, err);
}

static void mc5_tap_wrap(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t dim)
{
  const Eng *e = arg;
  if (e->tap)
    e->tap(e->tap_ctx, layer, dev_h, n, 1u, dim);
}

static void e_tap(void *p, OsmosTapFn fn, void *ctx)
{
  Eng *e = p;
  e->tap = fn, e->tap_ctx = ctx;
  mc5_forward_tap(e->f, fn ? mc5_tap_wrap : NULL, fn ? e : NULL);
}

const OsmosFamily osmos_mc5 = {
    "minicpm5_moe",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_DRAFTER | OSMOS_TAKES_INT4, /* its options (engine_impl.h) */
    OSMOS_FILES_ADAPTER,
    m_open,       m_close,     e_create,    e_destroy, e_identity, e_stats,
    e_step,       e_kept,      e_block,     s_create,  s_destroy,  s_reset, s_prompt, s_rollback,
    s_reach,      s_position,  s_state_bytes, s_save_to, s_load_from,
    s_seed,       s_draft_all,
    true,         /* attn_dec16 (!read) vs attn_q4x (read) remain distinct attention paths under both baseline & --int4 */
    s_mark_bytes, s_mark_save, s_mark_load, /* a mark: the position alone */
    NULL,         e_whole,     e_round_tokens, e_kv_full, s_pages,
    s_seed_all,   s_draft_ready,
    NULL, /* no image rows (OSMOS_TAKES_VISION) */
    e_seed_window,
    e_calib_register,
    e_tap,
    NULL,
    NULL,
    NULL,
};
