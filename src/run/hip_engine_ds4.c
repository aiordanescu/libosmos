#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/tier.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/gguf.h"
#include "osmos/model/weights.h"
#include "osmos/ds4/drafter.h"
#include "osmos/ds4/forward.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

/* DeepSeek-V4.1-Flash behind the engine: each call the forward's and the drafter's own - its decode in the lane's
   order (ForwardOptions' lane, cpu_threads 0: every expert on the GPU) */

_Static_assert(DRAFTER_BLOCK <= OSMOS_MAX_BLOCK, "DSpark's block within the engine's");

typedef struct Model
{
  Gguf *g, *table, *overlay;
  Weights *w;
  OsmosAdapter *ad; /* or NULL */
} Model;

typedef struct Eng
{
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  Forward *f;
  Drafter *d;      /* or NULL */
  uint64_t *picks; /* or NULL: held while the forward is */
  Seq **seqs;       /* a batch's sequences, FORWARD_MAX_TOKENS of them */
  uint32_t experts; /* a layer's routed experts (OsmosStats' keep_of) */
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  osmos_adapter_destroy(m->ad);
  weights_destroy(m->w);
  gguf_destroy(m->g);
  gguf_destroy(m->table);
  gguf_destroy(m->overlay);
  free(m);
}

static uint64_t ds4_kv_page_bytes(const Geometry *geo)
{
  uint64_t page_b = 0;
  for (int l = 0; l < geo->n_layers; l++)
    if (geo->kv_source[l] && geo->compress[l])
    {
      const uint64_t rows = KV_PAGE_TOKENS / (uint32_t)geo->compress[l];
      page_b += rows * kv_row_bytes(KV_FP4_E4M3, (uint32_t)geo->head_dim);
      if (geo->ix_source[l])
        page_b += rows * kv_row_bytes(KV_FP4_POW2, (uint32_t)geo->ix_head_dim);
    }
  return page_b;
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  char gerr[OSMOS_ERR] = "";
  if ((files->table && !(m->table = gguf_header(files->table, gerr))) ||
      !(m->g = gguf_open_model(files->model, files->table != NULL, gerr)) ||
      (files->overlay && !(m->overlay = gguf_create(files->overlay, gerr))))
    return osmos_fail(err, "%s", gerr), m_close(m), NULL;
  const WeightsOptions wo = {m->g, m->table, m->overlay};
  if (!(m->w = weights_create_with(&wo, err)))
    return m_close(m), NULL;
  const Geometry *geo = &m->w->geo;
  if (files->adapter &&
      !(m->ad = osmos_adapter_open(files->adapter, "deepseek41", (int)geo->n_embd, geo->n_layers, NULL, err)))
    return m_close(m), NULL;
  const GgufKv *ctx = gguf_kv(m->g, "deepseek41.context_length");
  *facts = (OsmosFacts){"deepseek41", (uint32_t)geo->n_vocab,
                         ctx && ctx->type == GGUF_UINT32 ? (uint32_t)ctx->v.u : 0,
                         osmos_stream_round_tokens(geo->n_experts, geo->n_used), (uint32_t)geo->window, true,
                         (uint32_t)geo->n_experts, (uint32_t)geo->n_used, true, false, 0, 0, 0, 0, 0, 0, 0,
                         (uint32_t)geo->n_layers, (uint32_t)geo->n_embd, 0};
  osmos_gguf_bytes(m->g, m->table, &facts->model_bytes, &facts->int4_bytes);
  facts->kv_page_bytes = ds4_kv_page_bytes(geo);
  facts->lane_state_bytes = 512ull << 20;
  facts->read_batch_cap = MM_MAX_TOKENS; /* DSpark tap ring holds last FWD_MAX_BATCH rows per step */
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

static void ds4_sub_dq(uint64_t *need, const GgufTensor *t, OsmosDenseQuant mode, bool skip_w4)
{
  if (!t || mode == OSMOS_DQ_NONE || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX)
    return;
  if (skip_w4 && w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return;
  const uint32_t ty = osmos_dq_target_type(mode, t->type, t->dims[1], t->dims[0]);
  const uint64_t dq_b = ty ? osmos_dq_bytes(ty, t->dims[1], t->dims[0]) : 0;
  if (dq_b && t->bytes > dq_b && *need > t->bytes - dq_b)
    *need -= t->bytes - dq_b;
}

static uint64_t ds4_total_need_est(const Model *m, const OsmosOptions *o, uint32_t kv_tokens, uint64_t page_b)
{
  uint64_t raw_b = 0, w4_b = 0;
  osmos_gguf_bytes(m->g, m->table, &raw_b, &w4_b);
  uint64_t need = (o->int4 && !o->int4_dense && w4_b) ? w4_b : raw_b;
  if (o->dense_quant != OSMOS_DQ_NONE)
  {
    const Weights *w = m->w;
    const int sh_from = (w->geo.n_layers * 2) / 3;
    if (w->output != w->embed)
      ds4_sub_dq(&need, w->output, o->dense_quant, false);
    for (int l = 0; l < w->geo.n_layers; l++)
    {
      const LayerWeights *L = &w->layer[l];
      ds4_sub_dq(&need, L->q_a, o->dense_quant, o->int4);
      ds4_sub_dq(&need, L->q_b, o->dense_quant, o->int4);
      ds4_sub_dq(&need, L->out_b, o->dense_quant, false);
      if (l >= sh_from)
      {
        ds4_sub_dq(&need, L->sh_gate, o->dense_quant, o->int4);
        ds4_sub_dq(&need, L->sh_up, o->dense_quant, o->int4);
        ds4_sub_dq(&need, L->sh_down, o->dense_quant, o->int4);
      }
    }
  }
  const uint32_t kvt = kv_tokens ? kv_tokens : o->max_ctx;
  need += (uint64_t)kv_pages_for(kvt, KV_PAGE_TOKENS) * page_b;
  if (o->drafter)
    need += DRAFTER_VRAM_EST;
  const uint32_t nl = o->lanes ? o->lanes : 1u;
  need += (uint64_t)nl * (512ull << 20) + (1536ull << 20);
  return need;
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
  const uint32_t rows = osmos_stream_round_tokens(m->w->geo.n_experts, m->w->geo.n_used); /* m_open's round_tokens */
  const uint64_t page_b = ds4_kv_page_bytes(&m->w->geo);
  uint32_t kv_tokens = o->kv_tokens;
  if (o->kv_bytes && !kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
    return e_destroy(e), NULL;
  /* 6 MiB decode speculative cap: 6 of 12 readers saturate Gen4 NVMe on 1 MiB split guesses while 6 stay free for
     zero-head-of-line demand misses; automatically lifted to 0 during passing prompt visits (membrane_visit). */
  const uint64_t ahead_bytes = 6ull << 20;
  OsmosCalib *calib = NULL;
  if (o->calib && o->calib[0] && !(calib = osmos_calib_open(o->calib, "deepseek41", err)))
    return e_destroy(e), NULL;
  /* whole: the lane (every engine's, all its experts on the GPU), the NPU, the drafter - the forward's own */
  ForwardOptions fo = {m->w->geo.n_layers,
                       o->max_ctx,
                       o->budget,
                       e->picks,
                       osmos_step_tokens(o, FORWARD_MAX_TOKENS),
                       o->no_guess,
                       o->fill_set,
                       o->fill,
                       ahead_bytes,
                       rows,
                       ledger,
                       true,
                       o->cpu_threads,
                       NULL,
                       o->npu,
                       o->npu_share == 0.0f ? OSMOS_NPU_SHARE_DS : o->npu_share,
                       o->drafter,
                       o->no_int8,
                       kv_tokens,
                       o->keep,
                       {o->recur, o->recur_passes, o->recur_cd, o->recur_cd_first, o->recur_prompt_split},
                       o->no_draft_depth,
                       o->int4,
                       o->int4_dense,
                       {0},
                       0,
                       o->dense_quant,
                       calib,
                       m->ad,
                       {o->adapter_strength, o->adapter_rank, o->adapter_layers}};
  if (!osmos_resolve_devices(o->devices, ds4_total_need_est(m, o, kv_tokens, page_b), fo.devices, &fo.n_devices, err))
    return osmos_calib_destroy(calib), e_destroy(e), NULL;
  e->experts = (uint32_t)m->w->geo.n_experts;
  e->f = forward_create_with(m->w, &fo, err);
  osmos_calib_destroy(calib);
  if (!e->f)
    return e_destroy(e), NULL;
  e->d = forward_drafter(e->f); /* (borrowed: the forward's) */
  return e;
}

static uint64_t e_identity(const void *p) { return forward_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Forward *f = ((const Eng *)p)->f;
  s->budget = forward_budget(f), s->cpu_picks = forward_cpu_picks(f);
  s->keep = forward_keep(f), s->keep_of = s->keep ? ((const Eng *)p)->experts : 0;
  forward_guesses(f, &s->streamed, &s->guessed, &s->guess_read);
  forward_waits(f, s->waits, s->wait_ns);
  s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = forward_kv_bytes(f), s->kv_pages = forward_kv_pages(f);
  s->kv_used = forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
  s->resident_frac = forward_resident_frac(f);
  snprintf(s->recur, sizeof s->recur, "%s", forward_recur_line(f));
  forward_adapter_note(f, s->adapter, sizeof s->adapter);
  forward_extra_mem(f, &s->vram_held, &s->ram_held, &s->held, s->devices_note, sizeof s->devices_note);
  forward_dq_note(f, s->dense_quant, sizeof s->dense_quant);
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
static bool e_apart(const void *p) { return forward_apart(((const Eng *)p)->f); }
static bool e_whole(const void *p) { return forward_whole(((const Eng *)p)->f); }
static bool e_kv_full(const void *p) { return forward_kv_full(((const Eng *)p)->f); }

OSMOS_SEQ_WRAPPERS(seq_, seq_reset)

static bool s_draft_ready(const void *s) { return seq_draft_ready(s); }

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return drafter_seed(((Eng *)p)->d, s, from, to, err);
}

static bool ds4_draft_batch(Drafter *d, Seq *const *seqs, const int32_t *y, uint32_t k, uint32_t block, float conf_min,
                            float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                            char err[OSMOS_ERR])
{
  (void)block;
  return drafter_draft_all(d, seqs, y, k, conf_min, cum_min, drafts, conf, stride, counts, err);
}

/* the sequences' drafts in passes of DRAFTER_LANES (drafter_draft_all: the drafter once a pass for them all) */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_DRAFT_BATCH(Seq, DRAFTER_LANES, ds4_draft_batch, e->d, DRAFTER_BLOCK, seqs, y, n, conf_min, cum_min, drafts,
                    conf, counts, &e->draft_passes, err);
  return true;
}

static bool e_calib_register(const void *p, struct OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  return forward_calib_register(((const Eng *)p)->f, tap, err);
}

static void e_tap(void *p, OsmosTapFn fn, void *ctx) { forward_tap(((Eng *)p)->f, fn, ctx); }

const OsmosFamily osmos_ds4 = {
    "deepseek41",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_PICKS | OSMOS_TAKES_NO_GUESS | OSMOS_TAKES_DRAFTER | OSMOS_TAKES_NPU |
        OSMOS_TAKES_KEEP | OSMOS_TAKES_RECUR | OSMOS_TAKES_DRAFT_DEPTH | OSMOS_TAKES_INT4 | OSMOS_TAKES_DEVICES |
        OSMOS_TAKES_CPU_THREADS, /* its options (engine_impl.h) */
    OSMOS_FILES_TABLE | OSMOS_FILES_OVERLAY | OSMOS_FILES_ADAPTER,
    m_open,   m_close,   e_create, e_destroy,  e_identity,    e_stats,
    e_step,       e_kept,  e_block,  s_create,   s_destroy, s_reset,     s_prompt, s_rollback,
    s_reach,      s_position, s_state_bytes, s_save_to, s_load_from, s_seed,        s_draft_all, /* batched across DRAFTER_LANES */
    false, /* e_apart reports dynamically: baseline/streamed split read vs lane; resident W4A4 is 0-ULP unified */
    s_mark_bytes, s_mark_save, s_mark_load, /* lightweight marks (window/pending/drafter rings; trims paged KV) */
    e_apart,
    e_whole,
    NULL,
    e_kv_full,
    s_pages,
    NULL,
    s_draft_ready,
    NULL, /* no image rows (OSMOS_TAKES_VISION) */
    NULL, /* seed_window: facts.seed_window */
    e_calib_register,
    e_tap,
    NULL,
    NULL,
    NULL,
};
