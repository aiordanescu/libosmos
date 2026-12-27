#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/lfm3/forward.h"
#include "osmos/lsa.h"
#include "osmos/model/adapter.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"

/* LiquidAI's LFM3 (lfm3: osmos1.7b) behind the engine: every weight resident, lfm3's sequence (DESIGN.md, "LFM3 step
   2"). a batch is a decode's math, a prompt's read the matrix cores' (two maths, as q35's and hy4's), each a token's
   bits however its step is split or shared; the logits of the kept rows alone. its drafter o->drafter's GGUF, a
   DFlash2 (lfm3_dflash_*: q4x's drafter on LFM3's taps), or none: block 0 */
_Static_assert(LFM3_MAX_BACK >= 8, "a drafted round's tokens within a rollback's reach");
_Static_assert(Q4X_DFLASH_BLOCK_MAX - 1 <= OSMOS_MAX_BLOCK, "a DFlash block's drafts within the engine's");

/* a step's most tokens when the server names none (a prompt's chunk), and a round's most kept rows */
#define LFM3_STEP_TOKENS 2048
#define LFM3_LOGIT_ROWS OSMOS_LOGIT_ROWS

typedef struct Model
{
  Gguf *g;
  Lfm3Weights *w;
  char *lsa; /* the maps' path (its forwards' lsa), NULL dense */
  OsmosAdapter *ad; /* or NULL */
} Model;

typedef struct Eng
{
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  Lfm3Forward *f;
  Gguf *dg;      /* the drafter's file, or NULL */
  Q4xDflash *df; /* its DFlash2, or NULL */
  OsmosTapFn tap;
  void *tap_ctx;
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  osmos_adapter_destroy(m->ad);
  lfm3_weights_destroy(m->w);
  free(m->lsa);
  gguf_destroy(m->g);
  free(m);
}

static bool adapter_open(Model *m, const char *path, char err[OSMOS_ERR])
{
  const Lfm3Geometry *geo = &m->w->geo;
  const GgufTensor *an[LFM3_MAX_LAYERS], *fn[LFM3_MAX_LAYERS];
  for (int l = 0; l < geo->n_layers; l++)
    an[l] = m->w->layer[l].post_attn_norm, fn[l] = m->w->layer[l].post_ffn_norm;
  const OsmosAdapterPostNorms norms = {m->g, an, fn};
  m->ad = osmos_adapter_open(path, "lfm3", geo->n_embd, geo->n_layers, &norms, err);
  return m->ad != NULL;
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if (!(m->g = gguf_create(files->model, err)) || !(m->w = lfm3_weights_create(m->g, err)))
    return m_close(m), NULL;
  if (files->lsa && !(m->lsa = strdup(files->lsa)))
    return osmos_fail(err, "out of memory"), m_close(m), NULL;
  if (files->adapter && !adapter_open(m, files->adapter, err))
    return m_close(m), NULL;
  const Lfm3Geometry *geo = &m->w->geo;
  /* seed_window: a DFlash2 drafter's context the prompt's last Q4X_DFLASH_WINDOW_MAX positions (its sliding window at
     most, the loader's check) - 0 would leave every prompt unseeded, a drafted turn refused */
  *facts = (OsmosFacts){"lfm3", (uint32_t)geo->n_vocab, geo->native_ctx, LFM3_LOGIT_ROWS, Q4X_DFLASH_WINDOW_MAX, false,
                        0, 0, false, false, 0, 0, 0, 0, 0, 0, 0, (uint32_t)geo->n_layers, (uint32_t)geo->n_embd, 0};
  osmos_gguf_bytes(m->g, NULL, &facts->model_bytes, &facts->int4_bytes);
  facts->kv_page_bytes = lfm3_kv_page_bytes(geo, m->lsa != NULL);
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
    const Q4xDflashTarget t = {geo->n_embd, geo->n_vocab, geo->n_layers, 0, false, false};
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
    const uint64_t page_b = lfm3_kv_page_bytes(&m->w->geo, m->lsa != NULL);
    if (!kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
      return e_destroy(e), NULL;
  }
  OsmosCalib *calib = NULL;
  if (o->calib && o->calib[0] && !(calib = osmos_calib_open(o->calib, "lfm3", err)))
    return e_destroy(e), NULL;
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
                          .kv_tokens = kv_tokens,
                          .int4 = o->int4,
                          .dense_quant = o->dense_quant,
                          .calib = calib,
                          .adapter = m->ad,
                          .adapter_ov = {o->adapter_strength, o->adapter_rank, o->adapter_layers}};
  e->f = lfm3_forward_create(m->w, &ho, err);
  osmos_calib_destroy(calib);
  if (!e->f)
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
  lfm3_forward_dq_note(f, s->dense_quant, sizeof s->dense_quant);
  lfm3_forward_adapter_note(f, s->adapter, sizeof s->adapter);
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
  const uint32_t raw = e->df ? (uint32_t)e->df->geo.block - 1 : 0;
  return raw < LFM3_MAX_BACK ? raw : LFM3_MAX_BACK;
}
static bool e_kv_full(const void *p) { return lfm3_forward_kv_full(((const Eng *)p)->f); }
static bool e_apart(const void *p) { return lfm3_forward_reads_apart(((const Eng *)p)->f); }
static uint32_t e_seed_window(const void *p) { const Eng *e = p; return e->df ? (uint32_t)e->df->geo.window : 0u; }

OSMOS_SEQ_WRAPPERS(lfm3_seq_, lfm3_seq_reset)

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return lfm3_dflash_seed(((Eng *)p)->f, s, from, to, err);
}

static bool s_seed_all(void *p, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                       char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_SEED_BATCH(Lfm3Seq, LFM3_MAX_RUNS, lfm3_dflash_seed_all, e->f, seqs, from, to, n, err);
  return true;
}

static bool s_draft_ready(const void *s) { return lfm3_dflash_ready((const Lfm3Seq *)s); }

/* the round's sequences in passes of LFM3_DRAFT_LANES (lfm3_dflash_draft_all: one drafter pass per chunk, each lane
   bit-exact with drafting it alone) */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_DRAFT_BATCH(Lfm3Seq, LFM3_DRAFT_LANES, lfm3_dflash_draft_all, e->f, e_block(e), seqs, y, n, conf_min, cum_min,
                    drafts, conf, counts, &e->draft_passes, err);
  return true;
}

static bool e_calib_register(const void *p, struct OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  return lfm3_calib_register(((const Eng *)p)->f, tap, err);
}

static void lfm3_tap_wrap(void *arg, int layer, const char *what, const float *dev, uint32_t n, uint32_t dim)
{
  (void)what;
  const Eng *e = arg;
  if (e->tap)
    e->tap(e->tap_ctx, layer, dev, n, 1u, dim);
}

static void e_tap(void *p, OsmosTapFn fn, void *ctx)
{
  Eng *e = p;
  e->tap = fn, e->tap_ctx = ctx;
  lfm3_forward_tap(e->f, fn ? lfm3_tap_wrap : NULL, fn ? e : NULL);
}

const OsmosFamily osmos_lfm3 = {
    "lfm3",
    OSMOS_TAKES_DRAFTER | OSMOS_TAKES_ROPE_STAGES | OSMOS_TAKES_NPU | OSMOS_TAKES_INT4, /* its options (engine_impl.h) */
    OSMOS_FILES_LSA | OSMOS_FILES_ADAPTER,
    m_open,     m_close,       e_create,  e_destroy,   e_identity, e_stats,
    e_step,       e_kept,      e_block,   s_create,    s_destroy, s_reset,  s_prompt, s_rollback,
    s_reach,       s_position, s_state_bytes, s_save_to, s_load_from, s_seed,     s_draft_all,
    false, /* one 0-ULP math under --int4 (without LSA); otherwise two maths via e_apart */
    s_mark_bytes, s_mark_save, s_mark_load, /* lightweight marks (conv + sliding rings; trims full KV pages) */
    e_apart,
    NULL, NULL,
    e_kv_full,
    s_pages,
    s_seed_all,
    s_draft_ready,
    NULL, /* no image rows (OSMOS_TAKES_VISION) */
    e_seed_window,
    e_calib_register,
    e_tap,
    NULL,
    NULL,
    NULL,
};
