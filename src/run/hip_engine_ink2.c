/* Inkling-2-Small: its model opened and every tensor checked (osmos/ink2/weights.h: the reference's names or
   llama.cpp's, unsloth's packs), its engine osmos/ink2/forward.h's - the dense weights resident, the experts streamed
   through the membrane at the budget's room, a sequence's caches and tails, a step a run at a time; the drafter
   (--dspark: the checkpoint's mtp.safetensors as ink2_mtp_gguf.py's GGUF, DSpark with the RNN Markov head) its seed
   and draft, block - 1 drafts a round */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <hip/hip_runtime_api.h>

#include "engine_impl.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/ink2/forward.h"
#include "osmos/ink2/weights.h"
#include "osmos/model/adapter.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/dflash.h"

typedef struct Model
{
  Gguf *g;
  Ink2Weights *w;
  OsmosAdapter *ad; /* or NULL */
} Model;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  osmos_adapter_destroy(m->ad);
  ink2_weights_destroy(m->w);
  gguf_destroy(m->g);
  free(m);
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  char werr[OSMOS_ERR] = "";
  if (!(m->g = gguf_create(files->model, werr)) || !(m->w = ink2_weights_create(m->g, werr)))
  {
    if (err)
      osmos_fail(err, "%s", werr);
    return m_close(m), NULL;
  }
  const Ink2Geometry *geo = &m->w->geo;
  if (files->adapter &&
      !(m->ad = osmos_adapter_open(files->adapter, gguf_arch(m->g) ? gguf_arch(m->g) : "inkling2", geo->n_embd,
                                   geo->n_layers, NULL, err)))
    return m_close(m), NULL;
  /* a decode round's most tokens below every expert's read (a step past it reads them all, as a prompt's) */
  *facts = (OsmosFacts){"inkling2", (uint32_t)geo->n_vocab, geo->native_ctx,
                        osmos_stream_round_tokens(geo->n_experts, geo->n_used), geo->native_ctx, true,
                        (uint32_t)geo->n_experts, (uint32_t)geo->n_used, false, false, 0, 0, 0, 0, 0, 0, 0,
                        (uint32_t)geo->n_layers, (uint32_t)geo->n_embd, 0};
  osmos_gguf_bytes(m->g, NULL, &facts->model_bytes, &facts->int4_bytes);
  facts->kv_page_bytes = ink2_kv_page_bytes(geo, true, NULL);
  facts->lane_state_bytes = 64ull << 20; /* linear-attention per-lane recurrent state */
  /* (seed_window: a drafter's context every position - its full layer's attention reads them all) */
  return m;
}

_Static_assert(INK2_MAX_BACK >= 8, "a drafted round's tokens within a rollback's reach");

/* a step's most tokens when the server names none: a prompt's chunk. a prompt step reads every expert not in memory
   once, so its count is the prompt's speed - against the forward's memory, the logits' [max_tokens][n_vocab] with it */
#define INK2_STEP_TOKENS 8192

/* the logits' rows a step keeps at most: a prompt's last row, a decode's or a drafted round's every row, each
   --parallel lane's */
#define INK2_LOGIT_ROWS OSMOS_LOGIT_ROWS
/* the floor swept at temperature 0 (every floor the same tokens) */
#define INK2_DRAFT_CUM_MIN 0.5f

/* the profile's round accounting (OsmosOptions' profile, a measurement's): the steps' time by their tokens (1 .. 16,
   then more), the drafter's seeds and drafts and the drafts they gave, printed at e_destroy - the engine's own */
#define PROF_N 17
typedef struct Rounds
{
  bool on;
  double step_s[PROF_N], seed_s, draft_s;
  uint64_t steps[PROF_N], seeds, drafts, drafted;
} Rounds;

static double now_s(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void rp_print(const Rounds *rp)
{
  if (!rp->on)
    return;
  fprintf(stderr, "ink2 rounds: steps by tokens (count, ms each):");
  for (int k = 1; k < PROF_N; k++)
    if (rp->steps[k])
      fprintf(stderr, " %d%s:%llu/%.1f", k, k == PROF_N - 1 ? "+" : "", (unsigned long long)rp->steps[k],
              1e3 * rp->step_s[k] / (double)rp->steps[k]);
  fprintf(stderr, "\nink2 rounds: %llu seeds %.2f ms each, %llu drafts %.2f ms each (%llu tokens drafted)\n",
          (unsigned long long)rp->seeds, rp->seeds ? 1e3 * rp->seed_s / (double)rp->seeds : 0.0,
          (unsigned long long)rp->drafts, rp->drafts ? 1e3 * rp->draft_s / (double)rp->drafts : 0.0,
          (unsigned long long)rp->drafted);
}

typedef struct Eng
{
  uint64_t draft_passes; /* the drafter's passes (OsmosStats' draft_passes) */
  uint32_t round_tokens; /* a decode round's most tokens: INK2_LOGIT_ROWS when whole, else (E - 1) / K */
  uint32_t seed_window;  /* built drafter's seed window: DFlash2's sliding window, or MTP's native_ctx */
  Rounds rp;           /* the profile's rounds (OsmosOptions' profile) */
  Ink2Forward *f;
  Gguf *mg;        /* the drafter's file, or NULL */
  Ink2Mtp *mtp;    /* the drafter (DSpark MTP), or NULL */
  Q4xDflash *df;   /* the drafter (DFlash2), or NULL */
  uint64_t *picks; /* the picks file's counts, or NULL */
  int n_layers;
  OsmosTapFn tap;
  void *tap_ctx;
} Eng;

static void e_destroy(void *p)
{
  Eng *e = p;
  if (!e)
    return;
  rp_print(&e->rp);
  ink2_forward_destroy(e->f);
  ink2_mtp_destroy(e->mtp);
  q4x_dflash_destroy(e->df);
  gguf_destroy(e->mg);
  free(e->picks);
  free(e);
}

static void *e_create(const void *pm, const OsmosOptions *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  const Model *m = pm;
  Eng *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  e->rp.on = o->profile;
  const size_t n_picks = (size_t)m->w->geo.n_layers * (size_t)m->w->geo.n_experts;
  if (o->picks && !(e->picks = osmos_read_picks(o->picks, n_picks, err)))
    return e_destroy(e), NULL;
  /* the drafter: DSpark MTP (ink2_mtp_gguf.py) or DFlash2 (dflash2_gguf.py) - a directory holding ink2-mtp.gguf, or the file */
  if (o->drafter)
  {
    char path[4096], ierr[OSMOS_ERR] = "";
    int pn = snprintf(path, sizeof path, "%s/ink2-mtp.gguf", o->drafter);
    if (pn < 0 || (size_t)pn >= sizeof path)
      return osmos_fail(err, "drafter path too long"), e_destroy(e), NULL;
    FILE *probe = fopen(path, "rb");
    if (probe)
      fclose(probe);
    else
    {
      pn = snprintf(path, sizeof path, "%s", o->drafter);
      if (pn < 0 || (size_t)pn >= sizeof path)
        return osmos_fail(err, "drafter path too long"), e_destroy(e), NULL;
    }
    if (!(e->mg = gguf_create(path, err)))
      return e_destroy(e), NULL;
    const bool dflash = gguf_arch(e->mg) && !strcmp(gguf_arch(e->mg), "dflash2");
    if (dflash)
    {
      const Ink2Geometry *geo = &m->w->geo;
      const Q4xDflashTarget dt = {geo->n_embd, (int)m->w->output->dims[1], geo->n_slots, geo->n_vocab, true, false};
      if (!(e->df = q4x_dflash_create_for(e->mg, &dt, ierr)))
        return osmos_fail(err, "%s", ierr), e_destroy(e), NULL;
    }
    else if (!(e->mtp = ink2_mtp_create(e->mg, m->w, ierr)))
      return osmos_fail(err, "%s", ierr), e_destroy(e), NULL;
  }
  uint32_t kv_tokens = o->kv_tokens;
  if (o->kv_bytes)
  {
    const uint64_t page_b = ink2_kv_page_bytes(&m->w->geo, o->kv_q8, e->mtp);
    if (!kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
      return e_destroy(e), NULL;
  }
  OsmosCalib *calib = NULL;
  if (o->calib && o->calib[0] && !(calib = osmos_calib_open(o->calib, "inkling2", err)))
    return e_destroy(e), NULL;
  const uint32_t step = osmos_step_tokens(o, INK2_STEP_TOKENS);
  const Ink2Options io = {.max_ctx = o->max_ctx, .max_tokens = step, .picks = e->picks, .mtp = e->mtp,
                          .budget = o->budget, .logit_rows = INK2_LOGIT_ROWS, .values_q8 = o->kv_q8, .ledger = ledger,
                          .profile = o->profile, .no_int8 = o->no_int8, .int4 = o->int4, .int4_dense = o->int4_dense, .dflash = e->df,
                          .kv_tokens = kv_tokens, .dense_quant = o->dense_quant, .calib = calib,
                          .adapter = m->ad,
                          .adapter_ov = {o->adapter_strength, o->adapter_rank, o->adapter_layers}};
  e->f = ink2_forward_create(m->w, &io, err);
  osmos_calib_destroy(calib);
  if (!e->f)
    return e_destroy(e), NULL;
  e->round_tokens =
      osmos_round_tokens_for(ink2_forward_whole(e->f), m->w->geo.n_experts, m->w->geo.n_used, INK2_LOGIT_ROWS, step);
  e->seed_window = e->df ? (uint32_t)e->df->geo.window : e->mtp ? (uint32_t)m->w->geo.native_ctx : 0u;
  e->n_layers = m->w->geo.n_layers;
  return e;
}

static uint64_t e_identity(const void *p) { return ink2_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Ink2Forward *f = ((const Eng *)p)->f;
  s->budget = ink2_forward_bytes(f), s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = ink2_forward_kv_bytes(f), s->kv_pages = ink2_forward_kv_pages(f);
  s->kv_used = ink2_forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
  s->resident_frac = ink2_forward_resident_frac(f);
  ink2_forward_dq_note(f, s->dense_quant, sizeof s->dense_quant);
  ink2_forward_adapter_note(f, s->adapter, sizeof s->adapter);
}

/* the batch's sequences one step (each one's consecutive tokens a run, INK2_MAX_RUNS of them at most); a sequence
   met again after another's refused */
static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  _Static_assert(INK2_MAX_RUNS == OSMOS_FAMILY_RUNS, "a step's runs the engine's");
  Eng *e = p;
  ink2_forward_reading(e->f, read); /* (apart's: a prompt's read never int8, at any size) */
  uint32_t n = 0;
  for (uint32_t r = 0; r < runs; r++)
    n += len[r];
  const double t0 = e->rp.on ? now_s() : 0;
  const bool ok = ink2_step(e->f, (Ink2Seq *const *)run, len, runs, tokens, err);
  ink2_forward_reading(e->f, false);
  if (!ok)
    return false;
  if (e->rp.on) /* (ink2_step synchronizes: its time the step's) */
  {
    const int k = n < PROF_N - 1 ? (int)n : PROF_N - 1;
    e->rp.step_s[k] += now_s() - t0, e->rp.steps[k]++;
  }
  return true;
}

static void e_kept(const void *p, KeptView *k) { ink2_kept_view(((const Eng *)p)->f, k); }

static bool e_apart(const void *p) { return ink2_forward_int8(((const Eng *)p)->f); }
static bool e_whole(const void *p) { return ink2_forward_whole(((const Eng *)p)->f); }
static uint32_t e_round_tokens(const void *p) { return ((const Eng *)p)->round_tokens; }
static uint32_t e_seed_window(const void *p) { return ((const Eng *)p)->seed_window; }

static uint32_t e_block(const void *p)
{
  const Eng *e = p;
  const uint32_t raw = e->df ? (uint32_t)e->df->geo.block - 1 : e->mtp ? (uint32_t)e->mtp->block - 1 : 0;
  return raw < INK2_MAX_BACK ? raw : INK2_MAX_BACK;
}

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  const double t0 = ((Eng *)p)->rp.on ? now_s() : 0;
  const bool ok = ink2_seq_seed(((Eng *)p)->f, s, from, to, err);
  if (((Eng *)p)->rp.on)
    (void)hipDeviceSynchronize(), ((Eng *)p)->rp.seed_s += now_s() - t0, ((Eng *)p)->rp.seeds++;
  return ok;
}


static bool s_seed_all(void *p, OsmosSeq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n,
                       char err[OSMOS_ERR])
{
  Eng *e = p;
  const double t0 = e->rp.on ? now_s() : 0;
  OSMOS_SEED_BATCH(Ink2Seq, INK2_MAX_RUNS, ink2_seq_seed_all, e->f, seqs, from, to, n, err);
  if (e->rp.on)
    (void)hipDeviceSynchronize(), e->rp.seed_s += now_s() - t0, e->rp.seeds += n;
  return true;
}

/* the sequences' drafts: DFlash2 and DSpark MTP both in passes of INK2_DRAFT_LANES */
static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  Eng *e = p;
  /* for MTP, a verified token reads its own experts, not the engine's ~free one: raise floor to INK2_DRAFT_CUM_MIN */
  if (!e->df && cum_min < INK2_DRAFT_CUM_MIN)
    cum_min = INK2_DRAFT_CUM_MIN;
  const double t0 = e->rp.on ? now_s() : 0;
  OSMOS_DRAFT_BATCH(Ink2Seq, INK2_DRAFT_LANES, ink2_seq_draft_all, e->f, e_block(e), seqs, y, n, conf_min, cum_min,
                    drafts, conf, counts, &e->draft_passes, err);
  if (e->rp.on)
  {
    e->rp.draft_s += now_s() - t0;
    for (uint32_t i = 0; i < n; i++)
      e->rp.drafts++, e->rp.drafted += (uint64_t)counts[i];
  }
  return true;
}

static bool e_kv_full(const void *p) { return ink2_forward_kv_full(((const Eng *)p)->f); }
static bool s_draft_ready(const void *s) { return ink2_seq_draft_ready(s); }

static bool e_calib_register(const void *p, struct OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  return ink2_calib_register(((const Eng *)p)->f, tap, err);
}

OSMOS_SEQ_WRAPPERS(ink2_seq_, ink2_seq_reset)

static void ink2_tap_wrap(void *arg, int slot, const char *what, const float *dev, uint32_t n, uint32_t dim)
{
  (void)what;
  const Eng *e = arg;
  if (e->tap && slot >= 0 && slot < e->n_layers)
    e->tap(e->tap_ctx, slot, dev, n, 1u, dim);
}

static void e_tap(void *p, OsmosTapFn fn, void *ctx)
{
  Eng *e = p;
  e->tap = fn, e->tap_ctx = ctx;
  ink2_forward_tap(e->f, fn ? ink2_tap_wrap : NULL, fn ? e : NULL);
}

const OsmosFamily osmos_ink2 = {
    "inkling2",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_PICKS | OSMOS_TAKES_DRAFTER | OSMOS_TAKES_KV_Q8 | OSMOS_TAKES_PROFILE |
        OSMOS_TAKES_INT4, /* its options (engine_impl.h) */
    OSMOS_FILES_ADAPTER,
    m_open,     m_close,       e_create,  e_destroy,   e_identity, e_stats,
    e_step,     e_kept,      e_block,   s_create,    s_destroy, s_reset,  s_prompt, s_rollback,
    s_reach,    s_position, s_state_bytes, s_save_to, s_load_from, s_seed,     s_draft_all,
    false, /* f16 alone: one math for every step */
    s_mark_bytes, s_mark_save, s_mark_load, /* a mark the conv tails and windows (ink2_seq_mark_save) */
    e_apart,  /* the int8 decode on: a decode's experts int8, a prompt's read f16 at any size - apart */
    e_whole,
    e_round_tokens,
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
