#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/hy4/forward.h"
#include "osmos/model/adapter.h"
#include "osmos/model/gguf.h"

_Static_assert(HY4_MAX_BACK >= HY4_DFLY_DRAFTS, "a drafted round's tokens within a rollback's reach");

#define HY4_STEP_TOKENS 2048
#define HY4_LOGIT_ROWS OSMOS_LOGIT_ROWS
#define HY4_DRAFT_CUM_MIN 0.45f

typedef struct Model
{
  Gguf *g;
  Hy4Weights *w;
  int *fds;
  int n_fds;
  OsmosAdapter *ad; /* or NULL */
} Model;

typedef struct Eng
{
  uint64_t draft_passes;
  Hy4Forward *f;
  uint32_t drafts;
  uint32_t round_tokens;
} Eng;

static void m_close(void *p)
{
  Model *m = p;
  if (!m)
    return;
  for (int i = 0; m->fds && i < m->n_fds; i++)
    if (m->fds[i] >= 0)
      close(m->fds[i]);
  free(m->fds);
  osmos_adapter_destroy(m->ad);
  hy4_weights_destroy(m->w);
  gguf_destroy(m->g);
  free(m);
}

static bool adapter_open(Model *m, const char *path, char err[OSMOS_ERR])
{
  const Hy4Geometry *geo = &m->w->geo;
  const GgufTensor *an[HY4_MAX_LAYERS], *fn[HY4_MAX_LAYERS];
  for (int l = 0; l < geo->n_layers; l++)
    an[l] = m->w->layer[l].post_attn_norm, fn[l] = m->w->layer[l].post_ffn_norm;
  const OsmosAdapterPostNorms norms = {m->g, an, fn};
  m->ad = osmos_adapter_open(path, "hy_v4_flash", geo->n_embd, geo->n_layers, &norms, err);
  return m->ad != NULL;
}

static void *m_open(const OsmosFiles *files, OsmosFacts *facts, char err[OSMOS_ERR])
{
  Model *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  if (!(m->g = gguf_create(files->model, err)) || !(m->w = hy4_weights_create(m->g, err)))
    return m_close(m), NULL;
  const int n_fds = m->g->n_files;
  if (!(m->fds = malloc((size_t)(n_fds > 0 ? n_fds : 1) * sizeof *m->fds)))
    return osmos_fail(err, "out of memory"), m_close(m), NULL;
  m->n_fds = n_fds;
  for (int i = 0; i < m->n_fds; i++)
    m->fds[i] = -1;
  for (int i = 0; i < m->n_fds; i++)
    if ((m->fds[i] = open(m->g->paths[i], O_RDONLY)) < 0)
      return osmos_fail(err, "a model file not opened (its Engram rows' reads)"), m_close(m), NULL;
  const Hy4Geometry *geo = &m->w->geo;
  if (files->adapter && !adapter_open(m, files->adapter, err))
    return m_close(m), NULL;
  *facts = (OsmosFacts){"hy_v4_flash", (uint32_t)geo->n_vocab, geo->native_ctx, HY4_LOGIT_ROWS, 0, true,
                        (uint32_t)geo->n_experts, (uint32_t)geo->n_used, false, false, 0, 0, 0, 0, 0, 0, 0,
                        (uint32_t)geo->n_layers, (uint32_t)geo->n_embd, 0};
  osmos_gguf_bytes(m->g, NULL, &facts->model_bytes, &facts->int4_bytes);
  facts->kv_page_bytes = hy4_kv_page_bytes(geo, false);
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
    const uint64_t page_b = hy4_kv_page_bytes(&m->w->geo, false);
    if (!kv_tokens_from_bytes(o->kv_bytes, page_b, &kv_tokens, err))
      return e_destroy(e), NULL;
  }
  OsmosCalib *calib = NULL;
  if (o->calib && o->calib[0] && !(calib = osmos_calib_open(o->calib, "hy_v4_flash", err)))
    return e_destroy(e), NULL;
  const uint32_t steps = osmos_step_tokens(o, HY4_STEP_TOKENS);
  const Hy4Options ho = {.max_tokens = steps,
                         .max_ctx = o->max_ctx,
                         .logit_rows = HY4_LOGIT_ROWS,
                         .kv_f32 = false,
                         .head_q8 = true,
                         .budget = o->budget,
                         .ledger = ledger,
                         .dfly = o->drafter,
                         .dfly_q8 = true,
                         .no_int8 = o->no_int8,
                         .int4 = o->int4,
                         .int4_dense = o->int4_dense,
                         .kv_tokens = kv_tokens,
                         .dense_quant = o->dense_quant,
                         .calib = calib,
                         .adapter = m->ad,
                         .adapter_ov = {o->adapter_strength, o->adapter_rank, o->adapter_layers}};
  e->f = hy4_forward_create(m->w, m->fds, &ho, err);
  osmos_calib_destroy(calib);
  if (!e->f)
    return e_destroy(e), NULL;
  e->drafts = o->drafter ? HY4_DFLY_DRAFTS : 0;
  const Hy4Geometry *g = &m->w->geo;
  e->round_tokens = osmos_round_tokens_for(hy4_forward_whole(e->f), g->n_experts, g->n_used, HY4_LOGIT_ROWS, 0);
  return e;
}

static uint64_t e_identity(const void *p) { return hy4_identity(((const Eng *)p)->f); }

static void e_stats(const void *p, OsmosStats *s)
{
  const Hy4Forward *f = ((const Eng *)p)->f;
  s->budget = hy4_forward_bytes(f), s->draft_passes = ((const Eng *)p)->draft_passes;
  s->kv_bytes = hy4_forward_kv_bytes(f), s->kv_pages = hy4_forward_kv_pages(f);
  s->kv_used = hy4_forward_kv_used(f), s->kv_page_tokens = KV_PAGE_TOKENS;
  s->resident_frac = hy4_forward_resident_frac(f);
  hy4_forward_dq_note(f, s->dense_quant, sizeof s->dense_quant);
  hy4_forward_adapter_note(f, s->adapter, sizeof s->adapter);
}

static bool e_step(void *p, void *const *run, const uint32_t *len, uint32_t runs, const int32_t *tokens, bool read,
                   char err[OSMOS_ERR])
{
  _Static_assert(HY4_MAX_RUNS == OSMOS_FAMILY_RUNS, "a step's runs the engine's");
  return (read ? hy4_step_read : hy4_step_runs)(((Eng *)p)->f, (Hy4Seq *const *)run, len, runs, tokens, err);
}

static void e_kept(const void *p, KeptView *k) { hy4_kept(((const Eng *)p)->f, k); }
static uint32_t e_block(const void *p) { return ((const Eng *)p)->drafts; }
static bool e_whole(const void *p) { return hy4_forward_whole(((const Eng *)p)->f); }
static uint32_t e_round_tokens(const void *p) { return ((const Eng *)p)->round_tokens; }
static bool e_kv_full(const void *p) { return hy4_forward_kv_full(((const Eng *)p)->f); }
static bool s_draft_ready(const void *s) { return hy4_seq_draft_ready((const Hy4Seq *)s); }

OSMOS_SEQ_WRAPPERS(hy4_seq_, hy4_seq_reset)

static bool s_seed(void *p, void *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  (void)p;
  const Hy4Seq *seq = s;
  if (!seq || hy4_seq_broken(seq) || from < 0 || from > to || to > hy4_seq_position(seq))
    return osmos_fail(err, "invalid or broken sequence or seed range");
  return true; /* DFly2 uses per-step snapshots: no separate GPU seed pass */
}

static bool s_draft_all(void *p, OsmosSeq *const *seqs, const int32_t *y, uint32_t n, float conf_min, float cum_min,
                        int32_t (*drafts)[OSMOS_MAX_BLOCK], float (*conf)[OSMOS_MAX_BLOCK], int *counts,
                        char err[OSMOS_ERR])
{
  _Static_assert(HY4_DFLY_DRAFTS <= OSMOS_MAX_BLOCK, "a lane's drafts within the engine's row");
  Eng *e = p;
  if (cum_min < HY4_DRAFT_CUM_MIN)
    cum_min = HY4_DRAFT_CUM_MIN;
  for (uint32_t base = 0; base < n; base += OSMOS_MAX_LANES)
  {
    const uint32_t chunk = n - base < OSMOS_MAX_LANES ? n - base : OSMOS_MAX_LANES;
    uint32_t most[OSMOS_MAX_LANES];
    bool done[OSMOS_MAX_LANES];
    for (uint32_t i = 0; i < chunk; i++)
    {
      Hy4Seq *sq = oseq_impl(seqs[base + i]);
      counts[base + i] = 0;
      if (!sq || (e->drafts && (hy4_seq_broken(sq) || hy4_seq_position(sq) < 0)))
        return osmos_fail(err, "drafter: invalid or broken sequence");
      most[i] = e->drafts ? hy4_seq_draft_most(e->f, sq, y[base + i], e->drafts) : 0;
      if (e->drafts && !most[i] && hy4_seq_draft_ready(sq))
        return osmos_fail(err, "drafter: invalid token or broken sequence");
      done[i] = !most[i];
    }
    for (uint32_t i = 0; i < chunk; i++)
    {
      if (done[i])
        continue;
      Hy4Seq *s[HY4_DRAFT_LANES];
      int32_t ys[HY4_DRAFT_LANES];
      uint32_t at[HY4_DRAFT_LANES], k = 0;
      for (uint32_t j = i; j < chunk && k < HY4_DRAFT_LANES; j++)
        if (!done[j] && most[j] == most[i])
          at[k] = base + j, s[k] = oseq_impl(seqs[base + j]), ys[k++] = y[base + j], done[j] = true;
      int32_t d[HY4_DRAFT_LANES][OSMOS_MAX_BLOCK];
      float c[HY4_DRAFT_LANES][OSMOS_MAX_BLOCK];
      int got[HY4_DRAFT_LANES];
      if (!hy4_seq_draft_all(e->f, s, ys, k, most[i], conf_min, cum_min, d[0], c[0], OSMOS_MAX_BLOCK, got, err))
        return false;
      e->draft_passes++;
      for (uint32_t m = 0; m < k; m++)
      {
        if (got[m] < 0 || got[m] > OSMOS_MAX_BLOCK)
          return osmos_fail(err, "drafter returned invalid count");
        counts[at[m]] = got[m];
        if (got[m])
          memcpy(drafts[at[m]], d[m], (size_t)got[m] * sizeof *drafts[at[m]]),
              memcpy(conf[at[m]], c[m], (size_t)got[m] * sizeof *conf[at[m]]);
      }
    }
  }
  return true;
}

static bool e_calib_register(const void *p, struct OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  return hy4_calib_register(((const Eng *)p)->f, tap, err);
}

static void e_tap(void *p, OsmosTapFn fn, void *ctx) { hy4_forward_tap(((Eng *)p)->f, fn, ctx); }

const OsmosFamily osmos_hy4 = {
    "hy_v4_flash",
    OSMOS_TAKES_BUDGET | OSMOS_TAKES_DRAFTER | OSMOS_TAKES_INT4,
    OSMOS_FILES_ADAPTER,
    m_open, m_close, e_create, e_destroy, e_identity, e_stats,
    e_step, e_kept, e_block, s_create, s_destroy, s_reset, s_prompt, s_rollback,
    s_reach, s_position, s_state_bytes, s_save_to, s_load_from, s_seed, s_draft_all,
    true,
    s_mark_bytes, s_mark_save, s_mark_load,
    NULL,
    e_whole,
    e_round_tokens,
    e_kv_full,
    s_pages,
    NULL,
    s_draft_ready,
    NULL,
    NULL,
    e_calib_register,
    e_tap,
    NULL,
    NULL,
};
