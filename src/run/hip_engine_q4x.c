#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/tier.h"
#include "osmos/model/adapter.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/q4x/dflash.h"
#include "osmos/q4x/dflash_llama.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

#define Q4X_STEP_TOKENS 4096 /* a step's most tokens at max_tokens 0: the Qwen packs' own (packs.json) */

/* Qwen3.8-Flash-Next behind the engine: every weight resident (no budget, no picks, nothing streamed); its drafter
   o->drafter's GGUF - DFlash2 (general.architecture dflash2: q4x_dflash_*) or the MTP head (q4x_mtp_*). a batch one
   step for its sequences (q4x_step: every weight read once for all of them; Q4X_MAX_RUNS sequences a step), each
   run's logits at its own rows - every row kept but a told prompt's before its end - 1 (s_prompt: q4x_seq_prompt).
   a rollback steps its states' rings back (q4x_seq_rollback) */

_Static_assert(Q4X_MTP_BLOCK <= OSMOS_MAX_BLOCK, "the head's drafts within the engine's");
_Static_assert(Q4X_DFLASH_BLOCK_MAX - 1 <= OSMOS_MAX_BLOCK, "a DFlash block's drafts within the engine's");
_Static_assert(Q4X_MAX_BACK >= Q4X_MTP_BLOCK, "a drafted round's tokens within a rollback's reach");

typedef struct Model
{
  Gguf *g, *table, *ov; /* the model's files; an external Engram table (--engram), an overlay's, or NULL */
  Q4xWeights *w;
  OsmosAdapter *ad; /* or NULL */
} Model;

typedef struct Eng
{
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  uint32_t round_tokens; /* a decode round's most tokens: full round when whole, else (E - 1) / K */
  uint32_t seed_window;  /* built drafter's seed window: DFlash2's sliding window, or MTP's native_ctx */
  Q4xForward *f;
  Gguf *mg;      /* the drafter's file, or NULL */
  Q4xMtp *mtp;   /* the MTP head, or NULL */
  Q4xDflash *df; /* DFlash2, or NULL */
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  osmos_adapter_destroy(m->ad);
  q4x_weights_destroy(m->w);
  gguf_destroy(m->g), gguf_destroy(m->table), gguf_destroy(m->ov);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if ((files->table && !(m->table = gguf_header(files->table, err))) ||
      !(m->g = gguf_open_model(files->model, files->table != NULL, err)))
    return m_close(m), NULL;
  if ((files->overlay && !(m->ov = gguf_create(files->overlay, err))) ||
      !(m->w = q4x_weights_create_with(m->g, m->table, m->ov, err)))
    return m_close(m), NULL;
  const Q4xGeometry *geo = &m->w->geo;
  if (files->adapter &&
      !(m->ad = osmos_adapter_open(files->adapter, "qwen4exp", (int)geo->n_embd, geo->n_layers, NULL, err)))
    return m_close(m), NULL;
  /* a decode round's most tokens: below every expert's read (a step past it reads them all, as a prompt's) */
  *facts = (OsmosFacts){"qwen4exp", (uint32_t)geo->n_vocab,
                        geo->native_ctx > 0 ? (uint32_t)geo->native_ctx : 0,
                        osmos_stream_round_tokens(geo->n_experts, geo->n_used), 0, true,
                        (uint32_t)geo->n_experts, (uint32_t)geo->n_used, false, false, 0, 0, 0, 0, 0, 0, 0,
                        (uint32_t)geo->n_layers, (uint32_t)geo->n_embd, 0};
  facts->seed_window = facts->native_ctx; /* the MTP head's cache: every position seeded, as llama.cpp's process() */
  facts->vision = q4x_vision(geo, NULL), facts->embd = (uint32_t)geo->n_embd; /* (interleaved M-RoPE: image rows) */
  osmos_gguf_bytes(m->g, m->table, &facts->model_bytes, &facts->int4_bytes);
  uint32_t n_attn = 0;
  for (int l = 0; l < geo->n_layers; l++)
    n_attn += !geo->recurrent[l];
  facts->kv_page_bytes = q4x_kv_page_bytes(geo, geo->has_mtp, n_attn);
  facts->lane_state_bytes = 600ull << 20; /* DeltaNet recurrent state + QSA per lane */
  facts->engram_bytes = m->w->ple_table ? m->w->ple_table->bytes : 0;
  if (!facts->native_ctx)
    return osmos_fail(err, "qwen4exp.context_length: missing"), m_close(m), NULL;
  return m;
}

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  q4x_forward_destroy(e->f);
  q4x_mtp_destroy(e->mtp);
  q4x_dflash_destroy(e->df);
  gguf_destroy(e->mg);
  free(e);
}

static void q4x_sub_dq(uint64_t *bytes, const GgufTensor *t, OsmosDenseQuant mode, bool skip_w4)
{
  if (!t || mode == OSMOS_DQ_NONE || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX)
    return;
  if (skip_w4 && w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return;
  const uint32_t ty = osmos_dq_target_type(mode, t->type, t->dims[1], t->dims[0]);
  const uint64_t dq_b = ty ? osmos_dq_bytes(ty, t->dims[1], t->dims[0]) : 0;
  if (dq_b && t->bytes > dq_b && *bytes > t->bytes - dq_b)
    *bytes -= t->bytes - dq_b;
}

static uint64_t q4x_total_need_est(const Model *m, const OsmosOptions *o, bool has_mtp, bool inline_mtp)
{
  const Q4xGeometry *geo = &m->w->geo;
  uint64_t raw_b = 0, w4_b = 0;
  osmos_gguf_bytes(m->g, m->table, &raw_b, &w4_b);
  uint64_t bytes = (o->int4 && !o->int4_dense && w4_b) ? w4_b : raw_b;
  if (o->stream_ngram && m->w->ple_table && m->w->ple_table->bytes < bytes)
    bytes -= m->w->ple_table->bytes;
  if (o->dense_quant != OSMOS_DQ_NONE)
  {
    const Q4xWeights *w = m->w;
    if (w->output != w->embed)
      q4x_sub_dq(&bytes, w->output, o->dense_quant, false);
    for (int l = 0; l < geo->n_layers; l++)
    {
      const Q4xLayer *L = &w->layer[l];
      if (geo->recurrent[l])
      {
        q4x_sub_dq(&bytes, L->qkv, o->dense_quant, o->int4);
        if (L->gate != L->qkv)
          q4x_sub_dq(&bytes, L->gate, o->dense_quant, o->int4);
        q4x_sub_dq(&bytes, L->ssm_out, o->dense_quant, false);
      }
      else
      {
        q4x_sub_dq(&bytes, L->q, o->dense_quant, o->int4);
        if (osmos_dq_takes_sensitive(o->dense_quant))
        {
          q4x_sub_dq(&bytes, L->k, o->dense_quant, false);
          q4x_sub_dq(&bytes, L->v, o->dense_quant, false);
        }
        q4x_sub_dq(&bytes, L->out, o->dense_quant, false);
      }
      q4x_sub_dq(&bytes, L->sh_gate, o->dense_quant, o->int4);
      q4x_sub_dq(&bytes, L->sh_up, o->dense_quant, o->int4);
      q4x_sub_dq(&bytes, L->sh_down, o->dense_quant, o->int4);
    }
  }
  uint32_t n_attn = 0;
  for (int l = 0; l < geo->n_layers; l++)
    n_attn += !geo->recurrent[l];
  const uint32_t kvt = o->kv_tokens ? o->kv_tokens : o->max_ctx;
  bytes += (uint64_t)kv_pages_for(kvt, KV_PAGE_TOKENS) * q4x_kv_page_bytes(geo, has_mtp, n_attn);
  if (o->drafter && !inline_mtp)
    bytes += osmos_file_bytes(o->drafter);
  if (has_mtp && geo->n_embd % QTYPE_Q4_0_VALUES == 0)
  {
    const uint64_t dv = (uint64_t)Q4X_MTP_VOCAB < (uint64_t)geo->n_vocab ? (uint64_t)Q4X_MTP_VOCAB
                                                                         : (uint64_t)geo->n_vocab;
    bytes += dv * ((uint64_t)geo->n_embd / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
  }
  const uint32_t nl = o->lanes ? o->lanes : 1u;
  return bytes + (uint64_t)nl * (600ull << 20) + (2ull << 30);
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  Eng *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  const bool inline_mtp = o->drafter && m->w->geo.has_mtp &&
                          (!strcmp(o->drafter, "inline") || !strcmp(o->drafter, m->g->paths[0]));
  if (o->drafter_feature && (inline_mtp || !o->drafter))
    return osmos_fail(err, "drafter_feature %s: for llama.cpp's DFlash2 layout alone, not %s", o->drafter_feature,
                      o->drafter ? "the inline MTP head" : "no drafter"),
           e_destroy(e), NULL;
  if (inline_mtp)
  {
    if (!(e->mtp = q4x_mtp_create(m->g, m->w, err)))
      return e_destroy(e), NULL;
  }
  else
  {
    if (o->drafter && !(e->mg = gguf_create(o->drafter, err)))
      return e_destroy(e), NULL;
    /* the file's kind: architecture dflash2 (dflash2_gguf.py's DFlash2), dflash with a candidate selector (llama.cpp's
       DFlash2: the published Qwen4 drafter, osmos/q4x/dflash_llama.h), dflash without one (DSpark's: MiniCPM5's
       drafter, not this family's), else its MTP head */
    const char *arch = e->mg ? gguf_arch(e->mg) : NULL;
    const bool df2 = arch && !strcmp(arch, "dflash2"), df_llama = q4x_dflash_llama_is(e->mg);
    if (arch && !strcmp(arch, "dflash") && !df_llama)
      return osmos_fail(err, "%s: architecture dflash without selector_hidden.weight - DSpark's drafter (MiniCPM5's), "
                        "not a DFlash2 one this model runs", o->drafter), e_destroy(e), NULL;
    /* a pack's feature for a file that records none: llama.cpp's layout alone (dflash2_gguf.py's writes its own) */
    const char *feat = o->drafter_feature;
    if (feat && !df_llama)
      return osmos_fail(err, "drafter_feature %s: for llama.cpp's DFlash2 layout alone (architecture dflash with a "
                        "candidate selector), not %s", feat, o->drafter), e_destroy(e), NULL;
    if (feat && strcmp(feat, "mean") != 0 && strcmp(feat, "hc_mixed") != 0)
      return osmos_fail(err, "drafter_feature %s: mean or hc_mixed", feat), e_destroy(e), NULL;
    const int feature = !feat ? Q4X_DF_FEATURE_FILE : !strcmp(feat, "hc_mixed") ? Q4X_DF_FEATURE_HC_MIXED
                                                                                : Q4X_DF_FEATURE_MEAN;
    if (e->mg && (df2 || df_llama) &&
        !(e->df = df2 ? q4x_dflash_create(e->mg, m->w, err)
                      : q4x_dflash_llama_create(e->mg, m->w, feature, err)))
      return osmos_context(err, o->drafter), e_destroy(e), NULL; /* (the file, then the key or the tensor and why) */
    if (e->mg && !e->df && !(e->mtp = q4x_mtp_create(e->mg, m->w, err)))
      return e_destroy(e), NULL;
  }
  /* the experts sized to the budget (budget auto's builds: 0 the first, the smallest - a byte, not Q4xOptions' 0, every
     expert resident) */
  /* (kv_bytes: the forward's to turn into tokens - a looped adapter's extra attention slots are a page's too) */
  OsmosCalib *calib = NULL;
  if (o->calib && o->calib[0] && !(calib = osmos_calib_open(o->calib, "qwen4exp", err)))
    return e_destroy(e), NULL;
  const uint32_t step = osmos_step_tokens(o, Q4X_STEP_TOKENS);
  Q4xOptions qo = {.max_ctx = o->max_ctx,
                   .max_tokens = step,
                   .stream_ngram = o->stream_ngram,
                   .dflash = e->df,
                   .budget = o->budget,
                   .ledger = ledger,
                   .npu = o->npu,
                   .npu_share = o->npu_share == 0.0f ? OSMOS_NPU_SHARE_QWEN : o->npu_share,
                   .no_int8 = o->no_int8,
                   .no_draft_depth = o->no_draft_depth,
                   .kv_tokens = o->kv_tokens,
                   .kv_bytes = o->kv_bytes,
                   .recur = {o->recur, o->recur_passes, o->recur_cd, o->recur_cd_first, o->recur_prompt_split},
                   .vision = o->vision,
                   .df_vocab = e->df ? Q4X_DF_VOCAB : 0,
                   .logit_rows = OSMOS_LOGIT_ROWS,
                   .int4 = o->int4,
                   .int4_dense = o->int4_dense,
                   .lanes = o->lanes,
                   .dense_quant = o->dense_quant,
                   .calib = calib,
                   .adapter = m->ad,
                   .adapter_ov = {o->adapter_strength, o->adapter_rank, o->adapter_layers}};
  if (!osmos_resolve_devices(o->devices, q4x_total_need_est(m, o, e->mtp != NULL, inline_mtp), qo.devices,
                             &qo.n_devices, err))
    return osmos_calib_destroy(calib), e_destroy(e), NULL;
  e->f = q4x_forward_create_with(m->w, e->mtp, &qo, err);
  osmos_calib_destroy(calib);
  if (!e->f)
    return e_destroy(e), NULL;
  e->round_tokens =
      osmos_round_tokens_for(q4x_forward_whole(e->f), m->w->geo.n_experts, m->w->geo.n_used, OSMOS_LOGIT_ROWS, step);
  e->seed_window = e->df ? (uint32_t)e->df->geo.window : e->mtp ? (uint32_t)m->w->geo.native_ctx : 0;
  return e;
}

static uint64_t e_identity(const void *p) { return q4x_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Q4xForward *f = ((const Eng *)p)->f;
  s->budget = q4x_forward_bytes(f), s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = q4x_forward_kv_bytes(f), s->kv_pages = q4x_forward_kv_pages(f);
  s->kv_used = q4x_forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
  s->resident_frac = q4x_forward_resident_frac(f);
  snprintf(s->recur, sizeof s->recur, "%s", q4x_forward_recur_line(f));
  q4x_forward_adapter_note(f, s->adapter, sizeof s->adapter);
  q4x_forward_extra_mem(f, &s->vram_held, &s->ram_held, &s->held, s->devices_note, sizeof s->devices_note);
  q4x_forward_dq_note(f, s->dense_quant, sizeof s->dense_quant);
}

/* the batch's sequences one step (each one's consecutive tokens a run, at their rows), Q4X_MAX_RUNS at a time; a
   sequence met again after another's refused */
static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  _Static_assert(Q4X_MAX_RUNS == OSMOS_FAMILY_RUNS, "a step's runs the engine's");
  q4x_forward_reading(((Eng *)p)->f, read); /* (apart's: a prompt's read never int8, at any size) */
  const bool ok = q4x_step(((Eng *)p)->f, (Q4xSeq *const *)run, len, runs, tokens, 0, err);
  q4x_forward_reading(((Eng *)p)->f, false);
  return ok;
}

/* e_step with image rows: each span the image's rows from its `from` (the engine checked them) */
static bool e_step_spans(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens,
                         bool read, const OsmosSpan *spans, uint32_t n_spans, char err[OSMOS_ERR])
{
  Q4xSpan qs_buf[64];
  Q4xSpan *qs = n_spans <= 64 ? qs_buf : malloc(n_spans * sizeof *qs);
  if (!qs)
    return osmos_fail(err, "out of memory");
  for (uint32_t k = 0; k < n_spans; k++)
  {
    const OsmosImage *im = spans[k].image;
    qs[k] = (Q4xSpan){spans[k].at, spans[k].n, spans[k].from, {im->t, im->h, im->w},
                      im->data + (uint64_t)spans[k].from * im->embd};
  }
  q4x_forward_reading(((Eng *)p)->f, read);
  const bool ok = q4x_step_spans(((Eng *)p)->f, (Q4xSeq *const *)run, len, runs, tokens, 0, qs, n_spans, err);
  q4x_forward_reading(((Eng *)p)->f, false);
  if (qs != qs_buf)
    free(qs);
  return ok;
}

static void e_kept(const void *p, KeptView *k) { q4x_kept_view(((const Eng *)p)->f, k); }

/* (the int8 decode on: a prompt's read f16; Prompt-Split: a prompt's rows unbridged - either a prompt's math apart) */
static bool e_apart(const void *p)
{
  const Q4xForward *f = ((const Eng *)p)->f;
  return q4x_forward_int8(f) || q4x_forward_split(f);
}
static bool e_whole(const void *p) { return q4x_forward_whole(((const Eng *)p)->f); }
static uint32_t e_round_tokens(const void *p) { return ((const Eng *)p)->round_tokens; }
static uint32_t e_seed_window(const void *p) { return ((const Eng *)p)->seed_window; }

static uint32_t e_block(const void *p)
{
  const Eng *e = p;
  const uint32_t raw = e->df ? (uint32_t)e->df->geo.block - 1 : e->mtp ? Q4X_MTP_BLOCK : 0;
  return raw < Q4X_MAX_BACK ? raw : Q4X_MAX_BACK;
}
static bool e_kv_full(const void *p) { return q4x_forward_kv_full(((const Eng *)p)->f); }

OSMOS_SEQ_WRAPPERS(q4x_seq_, q4x_seq_reset_to)
static bool s_draft_ready(const void *s) { return q4x_seq_draft_ready(s); }

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  Eng *e = p;
  return e->df ? q4x_dflash_seed(e->f, s, from, to, err) : q4x_mtp_seed(e->f, s, from, to, err);
}

static bool s_seed_all(void *p, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                       char err[OSMOS_ERR])
{
  Eng *e = p;
  if (e->df)
  {
    OSMOS_SEED_BATCH(Q4xSeq, Q4X_MAX_RUNS, q4x_dflash_seed_all, e->f, seqs, from, to, n, err);
    return true;
  }
  OSMOS_SEED_BATCH(Q4xSeq, Q4X_MAX_RUNS, q4x_mtp_seed_all, e->f, seqs, from, to, n, err);
  return true;
}

/* the sequences' drafts together: DFlash2's up to Q4X_DF_DRAFT_LANES in one pass; the MTP head's Q4X_MAX_RUNS at a
   time (q4x_mtp_draft_all: a depth one head step for them all) */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  if (e->df)
  {
    OSMOS_DRAFT_BATCH(Q4xSeq, Q4X_DF_DRAFT_LANES, q4x_dflash_draft_all, e->f, e_block(e), seqs, y, n, conf_min, cum_min,
                      drafts, conf, counts, &e->draft_passes, err);
    return true;
  }
  OSMOS_DRAFT_BATCH(Q4xSeq, Q4X_MAX_RUNS, q4x_mtp_draft_all, e->f, Q4X_MTP_BLOCK, seqs, y, n, conf_min, cum_min,
                    drafts, conf, counts, &e->draft_passes, err);
  return true;
}

static bool e_calib_register(const void *p, struct OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  return q4x_calib_register(((const Eng *)p)->f, tap, err);
}

static void e_tap(void *p, OsmosTapFn fn, void *ctx) { q4x_forward_tap(((Eng *)p)->f, fn, ctx); }
static bool e_can_mark_back(const void *p) { return q4x_forward_can_mark_back(((const Eng *)p)->f); }
static bool s_mark_save_back(const void *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  return q4x_seq_mark_save_back(s, back, out, bytes, err);
}

const OsmosFamily osmos_q4x = {
    "qwen4exp",
    /* its options (engine_impl.h) */
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_DRAFTER | OSMOS_TAKES_STREAM_NGRAM | OSMOS_TAKES_NPU | OSMOS_TAKES_DRAFT_DEPTH |
        OSMOS_TAKES_DRAFTER_FEATURE |
        OSMOS_TAKES_RECUR | OSMOS_TAKES_VISION | OSMOS_TAKES_INT4 | OSMOS_TAKES_DEVICES,
    OSMOS_FILES_TABLE | OSMOS_FILES_OVERLAY | OSMOS_FILES_ADAPTER,
    m_open,     m_close,       e_create, e_destroy, e_identity, e_stats,
    e_step,     e_kept,      e_block,  s_create,  s_destroy, s_reset,  s_prompt,   s_rollback,
    s_reach,    s_position, s_state_bytes, s_save_to, s_load_from, s_seed,     s_draft_all,
    false, /* f16 alone: its small and large steps one math (the same bits on every path) */
    s_mark_bytes, s_mark_save, s_mark_load, /* a mark the states a later token changes (q4x_seq_mark_save) */
    e_apart,  /* the int8 decode on (a prompt's read f16 at any size) or Prompt-Split (its rows unbridged) - apart */
    e_whole,
    e_round_tokens,
    e_kv_full,
    s_pages,
    s_seed_all,
    s_draft_ready,
    e_step_spans, /* image rows (q4x_step_spans: interleaved M-RoPE on the attention and the QSA indexer) */
    e_seed_window, /* built drafter's window: DFlash2's sliding window (2048), or MTP's native_ctx */
    e_calib_register,
    e_tap,
    e_can_mark_back,
    s_mark_save_back,
    NULL,
};
