/* Mistral 5 (general.architecture = "mistral5", NemoChonk-Nano-95B) behind the Osmos engine interface */
#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/m5/forward.h"
#include "osmos/m5/weights.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/mem/tier.h"
#include "osmos/model/gguf.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

#define M5_STEP_TOKENS 4096

_Static_assert(M5_MTP_BLOCK <= OSMOS_MAX_BLOCK, "M5 MTP depth within engine max block");
_Static_assert(M5_MAX_BACK >= M5_MTP_BLOCK, "M5 rollback depth covers drafted round");
_Static_assert(M5_MAX_RUNS == OSMOS_FAMILY_RUNS, "M5 max runs matches engine runs");

typedef struct Model
{
  Gguf *g, *ov;
  M5Weights *w;
} Model;

typedef struct Eng
{
  uint64_t draft_passes;
  uint32_t round_tokens;
  uint32_t seed_window;
  M5Forward *f;
  uint64_t *picks; /* or NULL: held while the forward is */
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  m5_weights_destroy(m->w);
  gguf_destroy(m->g);
  gguf_destroy(m->ov);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if (!(m->g = gguf_open_model(files->model, false, err)) ||
      (files->overlay && !(m->ov = gguf_create(files->overlay, err))) ||
      !(m->w = m5_weights_create_with(m->g, m->ov, err)))
    return m_close(m), NULL;
  const M5Geometry *geo = &m->w->geo;
  const uint32_t ctx = geo->native_ctx > 0 && geo->native_ctx <= INT32_MAX ? (uint32_t)geo->native_ctx : 0u;
  if (!ctx)
    return osmos_fail(err, "mistral5.context_length: missing"), m_close(m), NULL;
  const uint32_t sr = geo->n_moe > 0 ? osmos_stream_round_tokens(geo->n_experts, geo->n_used) : OSMOS_LOGIT_ROWS;
  *facts = (OsmosFacts){"mistral5", (uint32_t)geo->n_vocab, ctx, sr, 0, geo->n_moe > 0, (uint32_t)geo->n_experts,
                        (uint32_t)geo->n_used, false, false, 0, 0, 0, 0, 0};
  facts->seed_window = ctx;
  facts->vision = true, facts->embd = (uint32_t)geo->n_embd;
  osmos_gguf_bytes(m->g, NULL, &facts->model_bytes, &facts->int4_bytes);
  facts->kv_page_bytes = m5_kv_page_bytes(geo, geo->mtp_layers > 0);
  facts->kv_q4_page_bytes = m5_kv_page_bytes_fmt(geo, geo->mtp_layers > 0, true);
  return m;
}

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  m5_forward_destroy(e->f);
  free(e->picks);
  free(e);
}

static uint64_t m5_total_need_est(const M5Weights *w, const OsmosOptions *o, bool inline_mtp)
{
  const M5Geometry *g = &w->geo;
  uint64_t b = 0;
  for (size_t i = 0; i < w->model->n_tensors; i++)
  {
    const GgufTensor *t = &w->model->tensors[i];
    if (w->overlay && gguf_tensor(w->overlay, t->name))
      continue;
    b += t->bytes;
  }
  if (w->overlay)
    for (size_t i = 0; i < w->overlay->n_tensors; i++)
      b += w->overlay->tensors[i].bytes;
  const uint32_t kvt = o->kv_tokens ? o->kv_tokens : o->max_ctx;
  const uint32_t kv_pages = kv_pages_for(kvt, KV_PAGE_TOKENS);
  const M5KvFmt kf = o->kv_q4 ? M5_KV_Q4_0 : (g->fp8_kv_cache ? M5_KV_FP8 : M5_KV_BF16);
  const uint64_t kv_row = (uint64_t)m5_kv_row_bytes(kf, (uint32_t)g->head_dim);
  b += (uint64_t)kv_pages * KV_PAGE_TOKENS * (uint64_t)(g->n_dsa + (inline_mtp ? 1 : 0)) * (kv_row + M5_IX_FP8_BYTES);
  const uint32_t nl = o->lanes ? o->lanes : 1u;
  b += (uint64_t)nl * (512ull << 20) + (1536ull << 20);
  return b;
}

static bool resolve_m5_devices(const M5Weights *w, const OsmosOptions *o, bool inline_mtp, int out_devs[OSMOS_MAX_GPUS],
                               uint32_t *out_n, char err[OSMOS_ERR])
{
  *out_n = 0;
  if (!o->devices || !o->devices[0])
    return true;
  const int ng = gpu_device_count();
  bool is_auto = false;
  if (!mem_parse_devices(o->devices, ng, out_devs, out_n, &is_auto, err))
    return false;
  if (!is_auto)
    return true;
  if (ng <= 0)
    return osmos_fail(err, "devices: no GPU devices available");
  const uint64_t need = m5_total_need_est(w, o, inline_mtp);
  if (!gpu_auto_devices(need, out_devs, OSMOS_MAX_GPUS, out_n))
    return osmos_fail(err, "devices: could not query GPU device info");
  return true;
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  const M5Geometry *geo = &m->w->geo;
  Eng *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;

  const bool inline_mtp = o->drafter && geo->mtp_layers > 0 && geo->mtp_depth > 0 &&
                          (!strcmp(o->drafter, "inline") || !strcmp(o->drafter, m->g->paths[0]));
  if (o->drafter && !inline_mtp)
    return osmos_fail(err, "drafter %s: mistral5 uses its inline MTP layer (--drafter inline)", o->drafter),
           e_destroy(e), NULL;

  const size_t n_moe_all = (size_t)geo->n_moe + (geo->mtp_layers > 0 ? 1u : 0u);
  const size_t n_picks = n_moe_all * (size_t)geo->n_experts;
  if (o->picks && (!n_picks || !(e->picks = osmos_read_picks(o->picks, n_picks, err))))
    return e_destroy(e), NULL;

  const uint32_t step = osmos_step_tokens(o, M5_STEP_TOKENS);
  M5Options mo = {
      .max_ctx = o->max_ctx,
      .max_tokens = step,
      .budget = o->budget,
      .ledger = ledger,
      .no_int8 = o->no_int8,
      .kv_tokens = o->kv_tokens,
      .kv_bytes = o->kv_bytes,
      .no_mtp = !inline_mtp,
      .no_draft_depth = o->no_draft_depth,
      .vision = o->vision,
      .logit_rows = OSMOS_LOGIT_ROWS,
      .picks = e->picks,
      .int4 = o->int4,
      .int4_dense = o->int4_dense,
      .kv_q4 = o->kv_q4,
      .lanes = o->lanes,
      .cpu_threads = o->cpu_threads,
  };
  if (!resolve_m5_devices(m->w, o, inline_mtp, mo.devices, &mo.n_devices, err))
    return e_destroy(e), NULL;
  if (!(e->f = m5_forward_create_with(m->w, &mo, err)))
    return e_destroy(e), NULL;

  const uint32_t whole_r = OSMOS_LOGIT_ROWS < step ? OSMOS_LOGIT_ROWS : step;
  const uint32_t stream_r = geo->n_moe > 0 ? osmos_stream_round_tokens(geo->n_experts, geo->n_used) : whole_r;
  e->round_tokens = m5_forward_whole(e->f) ? whole_r : (stream_r < step ? stream_r : step);
  e->seed_window = m5_forward_has_mtp(e->f) ? (uint32_t)geo->native_ctx : 0u;
  return e;
}

static uint64_t e_identity(const void *p) { return m5_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Eng *e = p;
  const M5Forward *f = e->f;
  s->budget = m5_forward_bytes(f);
  m5_forward_streamed(f, &s->streamed, &s->guessed, &s->guess_read);
  m5_forward_waits(f, s->waits, s->wait_ns);
  s->draft_passes = e->draft_passes;
  s->kv_bytes = m5_forward_kv_bytes(f);
  s->kv_pages = m5_forward_kv_pages(f);
  s->kv_used = m5_forward_kv_used(f);
  s->kv_page_tokens = KV_PAGE_TOKENS;
  s->resident_frac = m5_forward_resident_frac(f);
  m5_forward_extra_mem(f, &s->vram_held, &s->ram_held, &s->held, s->devices_note, sizeof s->devices_note);
}

static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  return m5_step_mode(((Eng *)p)->f, (M5Seq *const *)run, len, runs, tokens, NULL, 0, NULL, read, err);
}

static bool e_step_spans(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens,
                         bool read, const OsmosSpan *spans, uint32_t n_spans, char err[OSMOS_ERR])
{
  M5Span ms_buf[64];
  M5Span *ms = n_spans <= 64 ? ms_buf : malloc((size_t)n_spans * sizeof *ms);
  if (!ms)
    return osmos_fail(err, "out of memory");
  for (uint32_t k = 0; k < n_spans; k++)
  {
    const OsmosImage *im = spans[k].image;
    ms[k] = (M5Span){spans[k].at, spans[k].n, im->data + (uint64_t)spans[k].from * im->embd};
  }
  const bool ok = m5_step_mode(((Eng *)p)->f, (M5Seq *const *)run, len, runs, tokens, n_spans ? ms : NULL, n_spans,
                               NULL, read, err);
  if (ms != ms_buf)
    free(ms);
  return ok;
}

static void e_kept(const void *p, KeptView *k) { *k = m5_kept(((const Eng *)p)->f); }
static uint32_t e_block(const void *p) { return m5_forward_mtp_depth(((const Eng *)p)->f); }
static bool e_whole(const void *p) { return m5_forward_whole(((const Eng *)p)->f); }
static uint32_t e_round_tokens(const void *p) { return ((const Eng *)p)->round_tokens; }
static uint32_t e_seed_window(const void *p) { return ((const Eng *)p)->seed_window; }
static bool e_kv_full(const void *p) { return m5_forward_kv_full(((const Eng *)p)->f); }

OSMOS_SEQ_WRAPPERS(m5_seq_, m5_seq_reset_to)
static bool s_draft_ready(const void *s) { return m5_seq_draft_ready(s); }

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return m5_mtp_seed_seq(((Eng *)p)->f, s, from, to, err);
}

static bool s_seed_all(void *p, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                       char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_SEED_BATCH(M5Seq, M5_MAX_RUNS, m5_mtp_seed_all, e->f, seqs, from, to, n, err);
  return true;
}

static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  OSMOS_DRAFT_BATCH(M5Seq, M5_MAX_RUNS, m5_mtp_draft_all, e->f, e_block(e), seqs, y, n, conf_min, cum_min, drafts,
                    conf, counts, &e->draft_passes, err);
  return true;
}

const OsmosFamily osmos_m5 = {
    "mistral5",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_PICKS | OSMOS_TAKES_DRAFTER | OSMOS_TAKES_DRAFT_DEPTH | OSMOS_TAKES_VISION |
        OSMOS_TAKES_INT4 | OSMOS_TAKES_KV_Q4 | OSMOS_TAKES_DEVICES | OSMOS_TAKES_CPU_THREADS,
    OSMOS_FILES_OVERLAY,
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
    true, /* reads_apart: prompt reads use WMMA f16 + mm_group, decode batches use mv_strided + q8 */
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
};
