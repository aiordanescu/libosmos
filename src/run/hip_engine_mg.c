/* Meta Muse-Glimmer-1.5 (general.architecture = "muse-glimmer") behind the Osmos engine interface */
#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/mg/forward.h"
#include "osmos/mg/weights.h"
#include "osmos/model/adapter.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"
#include "osmos/q4x/dflash_llama.h"

#define MG_STEP_TOKENS 2048
#define MG_LOGIT_ROWS OSMOS_LOGIT_ROWS_FOR(MG_MAX_BACK - 1u)

_Static_assert(MG_MAX_BACK >= OSMOS_MAX_BLOCK, "Muse rollback depth covers drafted round");
_Static_assert(Q4X_DFLASH_BLOCK_MAX - 1 <= OSMOS_MAX_BLOCK, "DFlash-2 drafts fit in engine block");
_Static_assert(MG_MAX_RUNS == OSMOS_FAMILY_RUNS, "Muse max runs matches engine runs");

typedef struct Model
{
  Gguf *g;
  MgWeights *w;
  OsmosAdapter *ad; /* or NULL */
} Model;

typedef struct Eng
{
  MgForward *f;
  Gguf *dg;
  Q4xDflash *df;
  uint64_t draft_passes;
  uint32_t round_tokens;
  uint32_t seed_window;
  OsmosTapFn tap;
  void *tap_ctx;
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  osmos_adapter_destroy(m->ad);
  mg_weights_destroy(m->w);
  gguf_destroy(m->g);
  free(m);
}

static bool adapter_open(Model *m, const char *path, char err[OSMOS_ERR])
{
  const MgGeometry *geo = &m->w->geo;
  const GgufTensor *an[MG_MAX_LAYERS], *fn[MG_MAX_LAYERS];
  for (int l = 0; l < geo->n_layers; l++)
    an[l] = m->w->layer[l].attn_post_norm, fn[l] = m->w->layer[l].ffn_post_norm;
  const OsmosAdapterPostNorms norms = {m->g, an, fn};
  m->ad = osmos_adapter_open(path, "muse-glimmer", geo->n_embd, geo->n_layers, &norms, err);
  return m->ad != NULL;
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if (!(m->g = gguf_create(files->model, err)) || !(m->w = mg_weights_create(m->g, err)))
    return m_close(m), NULL;
  if (files->adapter && !adapter_open(m, files->adapter, err))
    return m_close(m), NULL;
  const MgGeometry *geo = &m->w->geo;
  *facts = (OsmosFacts){"muse-glimmer", (uint32_t)geo->n_vocab, geo->native_ctx, MG_LOGIT_ROWS,
                        Q4X_DFLASH_WINDOW_MAX, false, 0, 0, false, true, (uint32_t)geo->n_embd, 0, 0, 0, 0, 0, 0,
                        (uint32_t)geo->n_layers, (uint32_t)geo->n_embd, 0};
  osmos_gguf_bytes(m->g, NULL, &facts->model_bytes, &facts->int4_bytes);
  facts->kv_page_bytes = mg_kv_page_bytes(geo, MG_KV_Q4_1);
  return m;
}

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  mg_forward_destroy(e->f);
  q4x_dflash_destroy(e->df);
  gguf_destroy(e->dg);
  free(e);
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  const MgGeometry *g = &m->w->geo;
  Eng *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  if (o->drafter)
  {
    const Q4xDflashTarget t = {g->n_embd, g->n_vocab, g->n_layers, 0, false, false};
    if (!(e->dg = gguf_create(o->drafter, err)))
      return e_destroy(e), NULL;
    e->df = q4x_dflash_llama_is(e->dg)
                ? q4x_dflash_llama_create_for(e->dg, &t, Q4X_DF_FEATURE_FILE, err)
                : q4x_dflash_create_for(e->dg, &t, err);
    if (!e->df)
      return e_destroy(e), NULL;
  }
  OsmosCalib *calib = NULL;
  if (o->calib && o->calib[0] && !(calib = osmos_calib_open(o->calib, "muse-glimmer", err)))
    return e_destroy(e), NULL;
  const uint32_t step = osmos_step_tokens(o, MG_STEP_TOKENS);
  const uint32_t want_lr = e->df ? MG_LOGIT_ROWS : OSMOS_MAX_LANES;
  const uint32_t lr = want_lr < step ? want_lr : step;
  const MgOptions mo = {
      .max_tokens = step,
      .max_ctx = o->max_ctx,
      .logit_rows = lr,
      .kv_tokens = o->kv_tokens,
      .kv_bytes = o->kv_bytes,
      .kv_type = o->kv_q8 ? MG_KV_Q8_0 : MG_KV_Q4_1,
      .no_w4a8 = o->no_int8,
      .int4 = o->int4,
      .vision = o->vision,
      .ledger = ledger,
      .dflash = e->df,
      .dense_quant = o->dense_quant,
      .calib = calib,
      .adapter = m->ad,
      .adapter_ov = {o->adapter_strength, o->adapter_rank, o->adapter_layers},
  };
  e->f = mg_forward_create(m->w, &mo, err);
  osmos_calib_destroy(calib);
  if (!e->f)
    return e_destroy(e), NULL;
  e->round_tokens = lr;
  e->seed_window = e->df ? (uint32_t)e->df->geo.window : 0u;
  return e;
}

static MgForward *fwd(const void *p) { return ((const Eng *)p)->f; }
static uint64_t e_identity(const void *p) { return mg_identity(fwd(p)); }

static void e_stats(const void *p, OsmosStats *s)
{
  const MgForward *f = fwd(p);
  s->budget = mg_forward_bytes(f);
  s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = mg_forward_kv_bytes(f);
  s->kv_pages = mg_forward_kv_pages(f);
  s->kv_used = mg_forward_kv_used(f);
  s->kv_page_tokens = KV_PAGE_TOKENS;
  s->resident_frac = 1.0f;
  mg_forward_dq_note(f, s->dense_quant, sizeof s->dense_quant);
  mg_forward_adapter_note(f, s->adapter, sizeof s->adapter);
}

static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  (void)read;
  return mg_step_runs(fwd(p), (MgSeq *const *)run, len, runs, tokens, err);
}

static bool e_step_spans(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens,
                         bool read, const OsmosSpan *spans, uint32_t n_spans, char err[OSMOS_ERR])
{
  (void)read;
  MgSpan ms_buf[64];
  MgSpan *ms = n_spans <= 64 ? ms_buf : malloc((size_t)n_spans * sizeof *ms);
  if (!ms)
    return osmos_fail(err, "out of memory");
  for (uint32_t k = 0; k < n_spans; k++)
  {
    const OsmosImage *im = spans[k].image;
    ms[k] = (MgSpan){spans[k].at, spans[k].n, im->data + (uint64_t)spans[k].from * im->embd};
  }
  const bool ok = mg_step_spans(fwd(p), (MgSeq *const *)run, len, runs, tokens, n_spans ? ms : NULL, n_spans, err);
  if (ms != ms_buf)
    free(ms);
  return ok;
}

static void e_kept(const void *p, KeptView *k) { mg_kept(fwd(p), k); }

static uint32_t e_block(const void *p)
{
  const Eng *e = p;
  if (!e->df)
    return 0;
  const uint32_t raw = (uint32_t)e->df->geo.block - 1u;
  return raw < MG_MAX_BACK ? raw : MG_MAX_BACK;
}

static bool e_whole(const void *p) { (void)p; return true; }
static uint32_t e_round_tokens(const void *p) { return ((const Eng *)p)->round_tokens; }
static uint32_t e_seed_window(const void *p) { return ((const Eng *)p)->seed_window; }
static bool e_kv_full(const void *p) { return mg_forward_kv_full(fwd(p)); }
static bool s_draft_ready(const void *s) { return mg_seq_draft_ready((const MgSeq *)s); }

OSMOS_SEQ_WRAPPERS(mg_seq_, mg_seq_reset)

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return mg_dflash_seed(fwd(p), s, from, to, err);
}

static bool s_seed_all(void *p, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                       char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_SEED_BATCH(MgSeq, MG_MAX_RUNS, mg_dflash_seed_all, e->f, seqs, from, to, n, err);
  return true;
}

static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_DRAFT_BATCH(MgSeq, MG_DRAFT_LANES, mg_dflash_draft_all, e->f, e_block(p), seqs, y, n, conf_min, cum_min, drafts,
                    conf, counts, &e->draft_passes, err);
  return true;
}

static bool e_calib_register(const void *p, struct OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  return mg_calib_register(fwd(p), tap, err);
}

static void mg_tap_wrap(void *arg, int layer, const float *dev_h, uint32_t n, uint32_t dim)
{
  const Eng *e = arg;
  if (e->tap)
    e->tap(e->tap_ctx, layer, dev_h, n, 1u, dim);
}

static void e_tap(void *p, OsmosTapFn fn, void *ctx)
{
  Eng *e = p;
  e->tap = fn, e->tap_ctx = ctx;
  mg_forward_tap(e->f, fn ? mg_tap_wrap : NULL, fn ? e : NULL);
}

const OsmosFamily osmos_mg = {
    "muse-glimmer",
    OSMOS_TAKES_DRAFTER | OSMOS_TAKES_KV_Q8 | OSMOS_TAKES_VISION | OSMOS_TAKES_INT4,
    OSMOS_FILES_ADAPTER,
    m_open,
    m_close,
    e_create,
    e_destroy,
    e_identity,
    e_stats,
    e_step,
    e_kept,
    e_block,
    s_create,
    s_destroy,
    s_reset,
    s_prompt,
    s_rollback,
    s_reach,
    s_position,
    s_state_bytes,
    s_save_to,
    s_load_from,
    s_seed,
    s_draft_all,
    false, /* one unified 0-ULP math for prefill and decode */
    s_mark_bytes,
    s_mark_save,
    s_mark_load,
    NULL,
    e_whole,
    e_round_tokens,
    e_kv_full,
    s_pages,
    s_seed_all,
    s_draft_ready,
    e_step_spans,
    e_seed_window,
    e_calib_register,
    e_tap,
    NULL,
    NULL,
    NULL,
};
