/* the engine (osmos/run/engine.h): a model opened by its family, an engine built on the ledger, a step's runs, its
   kept rows' logits, their picks and draws - each call its family's (engine_impl.h's table) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engine_impl.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/adapter.h"
#include "osmos/model/gguf.h"
#include "osmos/text/answer.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/tier.h"
#include "osmos/err_hip.h"

_Static_assert(OSMOS_MAX_GPUS == OSMOS_MAX_DEVICES, "GPU device caps match");

/* the dispatch: a model's family by its file's general.architecture, then every call that family's */

static const OsmosFamily *const families[] = {&osmos_ds4, &osmos_q4x, &osmos_ink2, &osmos_lfm3,
                                              &osmos_hy4, &osmos_mc5, &osmos_m5,   &osmos_mg};
static const struct
{
  const char *arch;
  const OsmosFamily *fam;
} aliases[] = {
    {"inkling2_loop", &osmos_ink2},
};


void *oseq_impl(const OsmosSeq *s) { return s ? s->impl : NULL; }

/* a family's failure named once, by the family (osmos_context: its own cause kept, "<arch>: " before it) */
bool engine_named(const OsmosFamily *fam, char err[OSMOS_ERR], bool ok)
{
  if (!ok)
    osmos_context(err, fam->arch);
  return ok;
}

OsmosModel *osmos_open(const OsmosFiles *files, char err[OSMOS_ERR])
{
  osmos_clear(err); /* (osmos/err.h: an earlier failure's cause never reported as this one's) */
  if (!files || !files->model)
    return osmos_fail(err, "no model file named"), NULL;
  char gerr[OSMOS_ERR] = "";
  Gguf *h = gguf_header(files->model, gerr);
  if (!h)
    return osmos_fail(err, "%s", gerr), NULL;
  char arch[64] = "";
  snprintf(arch, sizeof arch, "%s", gguf_arch(h) ? gguf_arch(h) : "");
  gguf_destroy(h);
  const OsmosFamily *fam = NULL;
  for (size_t i = 0; i < sizeof families / sizeof *families; i++)
    if (!strcmp(arch, families[i]->arch))
      fam = families[i];
  for (size_t i = 0; !fam && i < sizeof aliases / sizeof *aliases; i++)
    if (!strcmp(arch, aliases[i].arch))
      fam = aliases[i].fam;
  if (!fam)
  { /* the families named from the table itself, never a hand-kept list */
    char known[OSMOS_ERR / 2] = "";
    size_t at = 0;
    for (size_t i = 0; i < sizeof families / sizeof *families && at < sizeof known; i++)
      at += (size_t)snprintf(known + at, sizeof known - at, "%s%s", i ? ", " : "", families[i]->arch);
    for (size_t i = 0; i < sizeof aliases / sizeof *aliases && at < sizeof known; i++)
      at += (size_t)snprintf(known + at, sizeof known - at, ", %s", aliases[i].arch);
    return osmos_fail(err, "the architecture %s: no family here runs it (%s)", arch[0] ? arch : "(none)", known), NULL;
  }
  if (files->lsa && !(fam->files & OSMOS_FILES_LSA))
    return engine_named(fam, err, osmos_fail(err, "this family reads no LSA maps (--lsa: LFM3's)")), NULL;
  if (files->table && !(fam->files & OSMOS_FILES_TABLE))
    return engine_named(fam, err, osmos_fail(err, "this family reads no external table file (--engram)")), NULL;
  if (files->overlay && !(fam->files & OSMOS_FILES_OVERLAY))
    return engine_named(fam, err, osmos_fail(err, "this family reads no overlay file (--overlay)")), NULL;
  if (files->adapter && !(fam->files & OSMOS_FILES_ADAPTER))
    return engine_named(fam, err, osmos_fail(err, "this family reads no adapter file (--adapter)")), NULL;
  OsmosModel *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  m->fam = fam;
  m->has_adapter = files->adapter != NULL;
  if (!engine_named(fam, err, (m->impl = fam->open(files, &m->facts, err)) != NULL))
    return free(m), NULL;
  m->facts.keeps = (fam->takes & OSMOS_TAKES_KEEP) != 0;
  m->facts.vision = m->facts.vision && (fam->takes & OSMOS_TAKES_VISION) && fam->step_spans;
  m->facts.embd = m->facts.vision ? m->facts.embd : 0;
  return m;
}

void osmos_close(OsmosModel *m)
{
  if (!m)
    return;
  m->fam->close(m->impl);
  free(m);
}

OsmosFacts osmos_facts(const OsmosModel *m)
{
  const OsmosFacts none = {0};
  return m ? m->facts : none;
}

/* the first option set that the family does not take, or NULL (engine_impl.h's OSMOS_TAKES_*) */
static const char *untaken(const OsmosFamily *f, const OsmosOptions *o)
{
  const struct
  {
    bool set;
    uint32_t bit;
    const char *name;
  } opt[] = {
      {o->budget != 0, OSMOS_TAKES_BUDGET, "budget (its every weight resident)"},
      {o->picks != NULL, OSMOS_TAKES_PICKS, "picks"},
      {o->no_guess, OSMOS_TAKES_NO_GUESS, "no_guess"},
      {o->drafter != NULL, OSMOS_TAKES_DRAFTER, "drafter"},
      {o->stream_ngram, OSMOS_TAKES_STREAM_NGRAM, "stream_ngram (Qwen's n-gram table)"},
      {o->npu != NULL || o->npu_share != 0.0f, OSMOS_TAKES_NPU, "npu (no NPU kernels for it)"},
      {o->kv_q8, OSMOS_TAKES_KV_Q8, "kv_q8 (Inkling's)"},
      {o->profile, OSMOS_TAKES_PROFILE, "profile (Inkling's)"},
      {o->rope_stages != NULL, OSMOS_TAKES_ROPE_STAGES, "rope_stages (osmos1.7b's)"},
      {o->keep != 0, OSMOS_TAKES_KEEP, "keep (DeepSeek's)"},
      {o->no_draft_depth, OSMOS_TAKES_DRAFT_DEPTH, "no_draft_depth (Qwen's MTP and DeepSeek's DSpark)"},
      {o->drafter_feature != NULL, OSMOS_TAKES_DRAFTER_FEATURE, "drafter_feature (Qwen's DFlash2 drafter's)"},
      {o->recur != NULL || o->recur_passes || o->recur_cd != 0.0f || o->recur_cd_first || o->recur_prompt_split,
       OSMOS_TAKES_RECUR,
       "recur (a looped adapter: DeepSeek-V4.1's R5-A, Qwen4's and Qwen3.8's alesha-v3 and Loop4-HC)"},
      {o->vision, OSMOS_TAKES_VISION, "vision (image rows)"},
      {o->int4, OSMOS_TAKES_INT4, "int4 (opt-in W4A4 execution)"},
      {o->kv_q4, OSMOS_TAKES_KV_Q4, "kv_q4 (Mistral 5's Q4_0 KV cache)"},
      {o->devices != NULL, OSMOS_TAKES_DEVICES, "devices (DeepSeek, Mistral 5, Qwen4 & Hy4's multi-GPU layer split)"},
      {o->cpu_threads != 0, OSMOS_TAKES_CPU_THREADS, "cpu_threads (DeepSeek & Mistral 5's CPU offload)"},
  };
  for (size_t i = 0; i < sizeof opt / sizeof *opt; i++)
    if (opt[i].set && !(f->takes & opt[i].bit))
      return opt[i].name;
  return NULL;
}

#define OSMOS_SAMPLE_MAX 576

Osmos *osmos_create(const OsmosModel *m, const OsmosOptions *o, char err[OSMOS_ERR])
{
  osmos_clear(err); /* (osmos/err.h: an earlier failure's cause never reported as this one's) */
  if (!m || !o)
    return osmos_fail(err, "no model or options"), NULL;
  if (o->kv_tokens && o->kv_bytes)
    return osmos_fail(err, "both kv_tokens and kv_bytes given"), NULL;
  if (o->int4 && o->no_int8)
    return osmos_fail(err, "both int4 and no_int8 given"), NULL;
  if (o->int4_dense && !o->int4)
    return osmos_fail(err, "int4_dense without int4"), NULL;
  if (o->cpu_threads < 0)
    return osmos_fail(err, "cpu_threads must be >= 0"), NULL;
  if (o->dense_quant != OSMOS_DQ_NONE && o->dense_quant != OSMOS_DQ_Q8 && o->dense_quant != OSMOS_DQ_Q5K)
    return osmos_fail(err, "invalid dense_quant mode (%d)", (int)o->dense_quant), NULL;
  if (o->calib && o->calib[0] && o->dense_quant == OSMOS_DQ_NONE)
    return osmos_fail(err, "calib requires --q8-dense or --q5k-dense"), NULL;
  if (o->calib && o->calib[0] && !osmos_calib_check_file(o->calib, m->fam->arch, err))
    return NULL;
  if ((o->adapter_strength != 0.0f || o->adapter_rank != 0u || (o->adapter_layers && o->adapter_layers[0])) &&
      !m->has_adapter)
    return osmos_fail(err, "adapter_strength, adapter_rank and adapter_layers require an adapter (--adapter)"), NULL;
  if (o->adapter_strength != 0.0f &&
      (!isfinite(o->adapter_strength) || !(o->adapter_strength > 0.0f) || o->adapter_strength > OSMOS_ADAPTER_STRENGTH_MAX))
    return osmos_fail(err, "adapter_strength: %g outside (0, %g]", (double)o->adapter_strength,
                      (double)OSMOS_ADAPTER_STRENGTH_MAX), NULL;
  if (o->adapter_rank > OSMOS_ADAPTER_MAX_RANK)
    return osmos_fail(err, "adapter_rank: %u exceeds max rank %u", o->adapter_rank, OSMOS_ADAPTER_MAX_RANK), NULL;
  const char *opt = untaken(m->fam, o);
  if (opt) /* (refused before anything is made, the family named) */
    return engine_named(m->fam, err, osmos_fail(err, "an option it does not take: %s", opt)), NULL;
  if (o->vision && !m->facts.vision)
    return engine_named(m->fam, err, osmos_fail(err, "vision: this model's rotation takes no image rows")), NULL;
  Osmos *e = calloc(1, sizeof *e);
  if (!e)
    return osmos_fail(err, "out of memory"), NULL;
  e->fam = m->fam, e->vocab = (uint32_t)m->facts.vocab;
  e->streams = m->facts.streams, e->round_tokens = m->facts.round_tokens, e->seed_window = m->facts.seed_window;
  e->step_cap = o->max_tokens && (!o->max_ctx || o->max_tokens < o->max_ctx) ? o->max_tokens : o->max_ctx;
  e->vision = o->vision, e->embd = m->facts.embd;
  if (!(e->row = malloc((size_t)e->vocab * sizeof *e->row)))
    return free(e), osmos_fail(err, "out of memory"), NULL;
  e->ram_kept = o->fill_set ? o->fill : FIT_RAM_FREE;
  /* When --devices specifies a primary GPU (explicit or highest-BW for "auto"), select it before ledger_create
     so the engine's ledger and sampling buffers live on devices[0]. */
  if (o->devices && o->devices[0])
  {
    int devs[OSMOS_MAX_GPUS] = {0};
    uint32_t nd = 0;
    bool is_auto = false;
    const int ng = gpu_device_count();
    if (!mem_parse_devices(o->devices, ng, devs, &nd, &is_auto, err))
      return osmos_destroy(e), NULL;
    int primary = -1;
    if (nd > 0)
      primary = devs[0];
    else if (is_auto && ng > 0)
    {
      double best_bw = -1.0;
      for (int d = 0; d < ng; d++)
      {
        GpuDeviceInfo info;
        if (gpu_device_info(d, &info) && info.bw_gbps > best_bw)
          best_bw = info.bw_gbps, primary = d;
      }
    }
    if (primary >= 0 && hipSetDevice(primary) != hipSuccess)
      return osmos_destroy(e), osmos_fail(err, "devices: hipSetDevice(%d) failed", primary), NULL;
  }
  /* the ledger first (the family's build borrows it), then the engine's own buffers - made whole, here */
  if (!(e->ledger = ledger_create(e->ram_kept, err)) ||
      !ledger_check(e->ledger, ledger_malloc(e->ledger, (void **)&e->drow, (size_t)e->vocab * sizeof *e->drow), err,
                    "the engine's sampling row") ||
      !ledger_check(e->ledger, ledger_malloc(e->ledger, (void **)&e->dpick, OSMOS_SAMPLE_MAX * sizeof *e->dpick), err,
                    "the engine's sampling picks") ||
      !ledger_check(e->ledger,
                    ledger_host_malloc(e->ledger, (void **)&e->hpick, OSMOS_SAMPLE_MAX * sizeof *e->hpick, 0), err,
                    "the engine's sampling host picks") ||
      !ledger_check(e->ledger, ledger_malloc(e->ledger, &e->samp_scr, ops_sample_scratch(OSMOS_SAMPLE_MAX)), err,
                    "the engine's sampling scratch") ||
      !engine_named(m->fam, err, (e->impl = m->fam->create(m->impl, o, e->ledger, err)) != NULL))
    return osmos_destroy(e), NULL;
  e->apart = m->fam->reads_apart || (m->fam->apart && m->fam->apart(e->impl));
  return e;
}

void osmos_destroy(Osmos *e)
{
  if (!e)
    return;
  osmos_calib_end(e);
  if (e->impl)
    e->fam->destroy(e->impl); /* (the family's build, its borrowed ledger still here) */
  ledger_free(e->ledger, e->samp_scr), ledger_host_free(e->ledger, e->hpick);
  ledger_free(e->ledger, e->drow), ledger_free(e->ledger, e->dpick);
  ledger_destroy(e->ledger); /* last: everything it counted returned */
  free(e->row), free(e);
}

uint64_t osmos_identity(const Osmos *e) { return e ? e->fam->identity(e->impl) : 0; }

/* the room a build left: on unified APU, min(gpu_free, ram past ram_kept) (fit_room);
   on discrete GPU, combined tiered VRAM + host RAM room past each pool's FIT_HEADROOM (if either pool is below
   FIT_HEADROOM, returns that short value so auto-fit backs off). */
static uint64_t machine_room_of(uint64_t gpu_free, uint64_t ram_kept, bool discrete)
{
  const uint64_t ram_avail = fit_ram_available();
  if (!discrete)
    return fit_room(gpu_free, ram_avail, ram_kept);
  if (gpu_free < FIT_HEADROOM)
    return gpu_free;
  const uint64_t r_raw = ram_avail > ram_kept ? ram_avail - ram_kept : 0;
  if (r_raw < FIT_HEADROOM)
    return r_raw;
  const uint64_t v_use = gpu_free - FIT_HEADROOM;
  const uint64_t r_use = r_raw - FIT_HEADROOM;
  const uint64_t tot = v_use <= UINT64_MAX - r_use ? v_use + r_use : UINT64_MAX;
  return tot <= UINT64_MAX - FIT_HEADROOM ? tot + FIT_HEADROOM : UINT64_MAX;
}

bool osmos_room(const Osmos *e, uint64_t *bytes)
{
  uint64_t free_b = 0;
  if (!e || !bytes || !osmos_gpu_room(&free_b))
    return false;
  *bytes = machine_room_of(free_b, e->ram_kept, ledger_is_discrete(e->ledger));
  return true;
}

bool osmos_machine_room(uint64_t ram_kept, uint64_t *bytes)
{
  uint64_t free_b = 0;
  if (!bytes || !osmos_gpu_room(&free_b))
    return false;
  int dev = 0;
  GpuDeviceInfo info;
  const bool discrete = hipGetDevice(&dev) == hipSuccess && gpu_device_info(dev, &info) && !info.integrated;
  *bytes = machine_room_of(free_b, ram_kept, discrete);
  return true;
}

void osmos_stats(const Osmos *e, OsmosStats *s)
{
  if (!s)
    return;
  memset(s, 0, sizeof *s);
  if (e)
  {
    s->resident_frac = osmos_whole(e) ? 1.0f : 0.0f;
    e->fam->stats(e->impl, s);
    s->held += ledger_taken(e->ledger);
    if (ledger_is_discrete(e->ledger))
      s->vram_held += ledger_vram_taken(e->ledger), s->ram_held += ledger_ram_taken(e->ledger);
  }
}

void osmos_tap(Osmos *e, OsmosTapFn fn, void *ctx)
{
  if (e && e->fam->tap)
    e->fam->tap(e->impl, fn, ctx);
}

/* a batch's step, every family's one path: the checks, the runs, the family's step; the rows the kept view reads its
   batch's */
/* a step's spans (osmos/run/engine.h's vision): the engine built with vision, each span within the batch and one
   sequence's run, in order and apart, its rows its image's and embd wide - why not, or NULL */
static const char *spans_bad(const Osmos *e, OsmosSeq *const *seqs, uint32_t n, const OsmosSpan *sp, uint32_t k)
{
  if (!k)
    return NULL;
  if (!e->vision || !e->fam->step_spans)
    return "image rows: the engine built without vision (OsmosOptions' vision)";
  if (!sp)
    return "image spans: none given";
  for (uint32_t i = 0; i < k; i++)
  {
    const OsmosSpan *s = &sp[i];
    const OsmosImage *im = s->image;
    if (!s->n || s->at >= n || s->n > n - s->at || (i && s->at < sp[i - 1].at + sp[i - 1].n))
      return "an image span empty, past the batch, out of order or over another";
    if (seqs[s->at] != seqs[s->at + s->n - 1])
      return "an image span over two sequences' tokens";
    if (!im || !im->data || !im->rows || im->embd != e->embd)
      return "an image's rows missing or not the model's embedding width";
    if (im->t || im->h || im->w)
    {
      const uint64_t hw = (uint64_t)im->h * im->w;
      if (!im->t || !hw || im->t > UINT64_MAX / hw || im->t * hw != im->rows)
        return "an image's grid not its rows (t h w)";
    }
    if ((uint64_t)s->from + s->n > im->rows)
      return "an image span's rows past its image's";
  }
  return NULL;
}

static bool step_with(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, bool read,
                      const OsmosSpan *spans, uint32_t n_spans, char err[OSMOS_ERR])
{
  osmos_clear(err); /* (osmos/err.h: an earlier failure's cause never reported as this one's) */
  if (!e || !seqs || !tokens || !n)
    return osmos_fail(err, "a batch of no tokens");
  e->last_n = 0, e->kv_refused = false; /* (no row kept until a step holds; no refusal but this step's) */
  for (uint32_t i = 0; i < n; i++)
    if (!seqs[i] || seqs[i]->e != e)
      return osmos_fail(err, "a batch's sequence not this engine's");
  for (uint32_t i = 0; i < n; i++) /* every family's, before any reads one */
    if (tokens[i] < 0 || (uint32_t)tokens[i] >= e->vocab)
      return osmos_fail(err, "a token outside the vocabulary");
  uint32_t first[OSMOS_MAX_RUNS], len[OSMOS_MAX_RUNS], runs = 0;
  if (!osmos_runs_consecutive(seqs, n, err))
    return false;
  if (osmos_runs(seqs, n, 0, first, len, &runs) < n) /* counted before any step: refused whole */
    return osmos_fail(err, "a batch of more than %d sequences (a step's most: OSMOS_MAX_RUNS)", OSMOS_MAX_RUNS);
  const char *bad = spans_bad(e, seqs, n, spans, n_spans);
  if (bad)
    return osmos_fail(err, "%s", bad);
  void *run[OSMOS_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
    run[r] = seqs[first[r]]->impl;
  const bool ok = n_spans ? e->fam->step_spans(e->impl, run, len, runs, tokens, read && e->apart, spans, n_spans, err)
                          : e->fam->step(e->impl, run, len, runs, tokens, read && e->apart, err);
  e->kv_refused = !ok && e->fam->kv_full && e->fam->kv_full(e->impl);
  if (!engine_named(e->fam, err, ok))
    return false;
  e->last_n = n;
  return true;
}

static bool step(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, bool read, char err[OSMOS_ERR])
{
  return step_with(e, seqs, tokens, n, read, NULL, 0, err);
}

bool osmos_read(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR])
{
  return step(e, seqs, tokens, n, true, err);
}

bool osmos_read_spans(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, const OsmosSpan *spans,
                      uint32_t n_spans, char err[OSMOS_ERR])
{
  return step_with(e, seqs, tokens, n, true, spans, n_spans, err);
}

bool osmos_reads_apart(const Osmos *e) { return e && e->apart; }

bool osmos_can_mark_back(const Osmos *e)
{
  return e && e->fam->mark_save_back && (!e->fam->can_mark_back || e->fam->can_mark_back(e->impl));
}

bool osmos_whole(const Osmos *e) { return e && (e->fam->whole ? e->fam->whole(e->impl) : !e->streams); }

bool osmos_discrete(const Osmos *e) { return e && ledger_is_discrete(e->ledger); }

uint32_t osmos_round_tokens(const Osmos *e)
{
  if (!e)
    return 0;
  const uint32_t r = e->fam->round_tokens ? e->fam->round_tokens(e->impl) : e->round_tokens;
  return e->step_cap && r > e->step_cap ? e->step_cap : r;
}

uint32_t osmos_seed_window(const Osmos *e)
{
  return !e ? 0 : e->fam->seed_window ? e->fam->seed_window(e->impl) : e->seed_window;
}

bool osmos_kv_full(const Osmos *e)
{
  return e && e->kv_refused;
}

bool osmos_batch(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR])
{
  return step(e, seqs, tokens, n, false, err);
}

/* the last step's kept rows, the family's view (osmos/gpu/kept.h) */
static KeptView kept_of(const Osmos *e)
{
  KeptView k = {0};
  e->fam->kept(e->impl, &k);
  k.rows = e->last_n < k.rows ? e->last_n : k.rows; /* (the last batch's rows: a row past it another step's) */
  return k;
}

static const float *row_of(const Osmos *e, uint32_t row)
{
  const KeptView k = kept_of(e);
  const float *dev = kept_row(&k, row);
  if (!dev || !kept_need(&k, row, 1, INFINITY) || (k.settle && !k.settle(k.settle_ctx)))
    return NULL;
  return dev;
}

const float *osmos_logits(const Osmos *e, uint32_t row) { return e ? row_of(e, row) : NULL; }

bool osmos_greedy(Osmos *e, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  osmos_clear(err); /* (osmos/err.h: an earlier failure's cause never reported as this one's) */
  if (!e || !ids)
    return osmos_fail(err, "no engine");
  const KeptView k = kept_of(e);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}

static bool sample_wait(const KeptView *k, hipStream_t st)
{
  if (k && k->settle)
    return k->settle(k->settle_ctx);
  return gpu_stream_drain(st);
}

bool osmos_greedy_except(Osmos *e, uint32_t row, const int32_t *except, uint32_t n, int32_t *id, char err[OSMOS_ERR])
{
  osmos_clear(err); /* (osmos/err.h: an earlier failure's cause never reported as this one's) */
  if (!e || !id || (n && !except))
    return osmos_fail(err, "no engine, or no exceptions list");
  const KeptView k = kept_of(e);
  const float *dev = kept_row(&k, row);
  if (!dev)
    return osmos_fail(err, "the row's logits not kept");
  if (!kept_need(&k, row, 1, INFINITY) || !sample_wait(&k, (hipStream_t)k.stream) ||
      hipMemcpy(e->row, dev, (size_t)e->vocab * sizeof *e->row, hipMemcpyDeviceToHost) != hipSuccess)
    return osmos_fail(err, "a GPU call failed (a row's logits)");
  *id = answer_best(e->row, e->vocab, except, n);
  return *id >= 0 || osmos_fail(err, "every token of the row excepted or NaN");
}

bool osmos_sampled(const OsmosSampling *s) { return s && isfinite(s->temperature) && s->temperature > 0; }

static bool sampling_valid(const OsmosSampling *s, char err[OSMOS_ERR])
{
  if (!(s->temperature < 1e30f) || !(s->top_p > 0 && s->top_p <= 1) || !(s->min_p >= 0 && s->min_p <= 1))
    return osmos_fail(err, "sampling: temperature finite and above 0, top_p in (0, 1], min_p in [0, 1]");
  return true;
}

static bool draw_batch_u(Osmos *e, const float *dev, uint32_t rows, uint32_t stride, const KeptView *k,
                         const OsmosSampling *s, const uint64_t *seeds, const uint64_t *pos, uint64_t pos0,
                         int32_t *ids, char err[OSMOS_ERR])
{
  if (!sampling_valid(s, err))
    return false;
  const hipStream_t st = (hipStream_t)(k ? k->stream : NULL);
  for (uint32_t off = 0; off < rows; off += OSMOS_SAMPLE_MAX)
  {
    const uint32_t nr = rows - off < OSMOS_SAMPLE_MAX ? rows - off : OSMOS_SAMPLE_MAX;
    float u[OSMOS_SAMPLE_MAX];
    for (uint32_t i = 0; i < nr; i++)
      u[i] = ops_draw_uniform(seeds ? seeds[off + i] : s->seed, pos ? pos[off + i] : pos0 + off + i);
    if (!ops_sample_batch(dev + (uint64_t)off * stride, e->vocab, nr, stride, s->temperature, s->top_p, s->top_k,
                          s->min_p, u, e->dpick, e->samp_scr, k ? k->stream : NULL) ||
        hipMemcpyAsync(e->hpick, e->dpick, (size_t)nr * sizeof *ids, hipMemcpyDeviceToHost, st) != hipSuccess ||
        !sample_wait(k, st))
      return osmos_fail(err, "a GPU call failed (a sampled token)");
    memcpy(ids + off, e->hpick, (size_t)nr * sizeof *ids);
    for (uint32_t i = 0; i < nr; i++)
      if (ids[off + i] < 0)
        return osmos_fail(err, "a sampled row with a NaN or +inf (or every token excepted)");
  }
  return true;
}

static bool kept_contiguous(const Osmos *e, uint32_t row0, uint32_t rows, KeptView *k, char err[OSMOS_ERR])
{
  *k = kept_of(e);
  if (row0 + rows < row0 || row0 + rows > k->rows)
    return osmos_fail(err, "the row's logits not kept");
  for (uint32_t r = 0; r < rows; r++)
    if (k->slot[row0 + r] < 0 || k->slot[row0 + r] != k->slot[row0] + (int32_t)r)
      return osmos_fail(err, "the row's logits not kept");
  return true;
}

/* the rows' view, their scores as far as s draws from them */
static bool kept_drawable(const Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, KeptView *k,
                          char err[OSMOS_ERR])
{
  return sampling_valid(s, err) && kept_contiguous(e, row0, rows, k, err) &&
         (kept_need(k, row0, rows, kept_margin(s->temperature, s->min_p)) ||
          osmos_fail(err, "a GPU call failed (the rows' scores)"));
}

bool osmos_sample_batch(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, uint64_t pos0, int32_t *ids,
                        char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (s && (!isfinite(s->temperature) || s->temperature < 0))
    return osmos_fail(err, "sampling: temperature must be finite and >= 0");
  if (!osmos_sampled(s))
    return osmos_greedy(e, row0, rows, ids, err);
  if (!e || !ids || !rows)
    return osmos_fail(err, "no engine or rows");
  KeptView k;
  if (!kept_drawable(e, row0, rows, s, &k, err))
    return false;
  return draw_batch_u(e, k.logits + (uint64_t)k.slot[row0] * k.V, rows, k.V, &k, s, NULL, NULL, pos0, ids, err);
}

bool osmos_sample_rows(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, const uint64_t *seeds,
                       const uint64_t *pos, int32_t *ids, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (s && (!isfinite(s->temperature) || s->temperature < 0))
    return osmos_fail(err, "sampling: temperature must be finite and >= 0");
  if (!osmos_sampled(s))
    return osmos_greedy(e, row0, rows, ids, err);
  if (!e || !seeds || !pos || !ids || !rows)
    return osmos_fail(err, "no engine, seeds, positions, or rows");
  KeptView k;
  if (!kept_drawable(e, row0, rows, s, &k, err))
    return false;
  return draw_batch_u(e, k.logits + (uint64_t)k.slot[row0] * k.V, rows, k.V, &k, s, seeds, pos, 0, ids, err);
}

bool osmos_sample_except(Osmos *e, uint32_t row, const OsmosSampling *s, uint64_t position, const int32_t *except,
                         uint32_t n, int32_t *id, char err[OSMOS_ERR])
{
  osmos_clear(err); /* (osmos/err.h: an earlier failure's cause never reported as this one's) */
  if (s && (!isfinite(s->temperature) || s->temperature < 0))
    return osmos_fail(err, "sampling: temperature must be finite and >= 0");
  if (!osmos_sampled(s))
    return osmos_greedy_except(e, row, except, n, id, err);
  if (!e || !id || (n && !except))
    return osmos_fail(err, "no engine, or no exceptions list");
  if (!sampling_valid(s, err))
    return false;
  const KeptView k = kept_of(e);
  const float *dev = kept_row(&k, row);
  if (!dev)
    return osmos_fail(err, "the row's logits not kept");
  const size_t bytes = (size_t)e->vocab * sizeof *e->drow;
  static const float ninf = -__builtin_inff();
  const hipStream_t st = (hipStream_t)k.stream;
  if (!kept_need(&k, row, 1, INFINITY) ||
      hipMemcpyAsync(e->drow, dev, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess)
    return osmos_fail(err, "a GPU call failed (a row's copy)");
  for (uint32_t i = 0; i < n; i++)
    if (except[i] >= 0 && (uint32_t)except[i] < e->vocab &&
        hipMemcpyAsync(e->drow + except[i], &ninf, sizeof ninf, hipMemcpyHostToDevice, st) != hipSuccess)
      return osmos_fail(err, "a GPU call failed (a row's copy)");
  return draw_batch_u(e, e->drow, 1, e->vocab, &k, s, NULL, NULL, position, id, err);
}

uint32_t osmos_block(const Osmos *e) { return e ? e->fam->block(e->impl) : 0; }

bool osmos_calib_begin(Osmos *e, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!e)
    return osmos_fail(err, "calib_begin: NULL engine");
  if (e->calib_tap)
    return osmos_fail(err, "calib_begin: calibration already active on this engine");
  if (g_osmos_calib_tap)
    return osmos_fail(err, "calib_begin: another engine is already calibrating");
  if (!e->fam->calib_register)
    return engine_named(e->fam, err, osmos_fail(err, "activation calibration not wired for this family"));
  OsmosCalibTap *tap = calib_tap_create(e->ledger, err);
  if (!tap)
    return false;
  if (!e->fam->calib_register(e->impl, tap, err) || !calib_tap_finalize(tap, err))
    return calib_tap_destroy(tap), false;
  e->calib_tap = tap;
  g_osmos_calib_tap = tap;
  return true;
}

bool osmos_calib_save(Osmos *e, const char *path, uint32_t samples, size_t *n_written, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!e || !e->calib_tap)
    return osmos_fail(err, "calib_save: calibration is not active");
  return calib_tap_write(e->calib_tap, path, e->fam->arch, samples, n_written, err);
}

void osmos_calib_end(Osmos *e)
{
  if (!e || !e->calib_tap)
    return;
  calib_tap_destroy(e->calib_tap);
  e->calib_tap = NULL;
}
