/* engine build and auto-fit sizing with durable versioned fit hints (serve.h, fit_hint.h) */
#include <string.h>

#include "fit_hint.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/run/fit.h"
#include "serve.h"

#define SERVE_AUTO_KV_SPARE_DIV 2u /* split surplus room 50/50 between shared KV pool and OS/Slots/scratch headroom */
#define SERVE_ENGRAM_MARGIN (4u * FIT_HEADROOM) /* buffers, activations, MTP head, workspace, safety margin */
#define SERVE_ENGRAM_GPU0_EXTRA (12ull << 30)   /* stage-0 fixed weights/KV/MTP headroom on multi-GPU */

/* Deterministic resident-vs-streamed Engram policy when neither --stream-ngram nor --no-stream-ngram is given:
   keep Qwen4's Engram table resident in GPU 0 VRAM (0-ULP bit-identical to SSD streaming, ~1 ms GPU gather, no cold
   NVMe faults) whenever hardware capacity comfortably holds weights + Engram + base KV + lane states + margin;
   otherwise stream from SSD (e.g. <= 64 GiB systems or multi-GPU cards whose GPU 0 cannot hold the table). */
bool serve_auto_stream_ngram(uint64_t gpu0_room, uint64_t total_room, uint64_t weight_est, uint64_t engram_bytes,
                             uint64_t base_kv_bytes, uint64_t lane_state_bytes, uint64_t budget_cap, bool multi_gpu)
{
  if (!engram_bytes)
    return false;
  if (budget_cap > 0 && budget_cap < weight_est)
    return true;
  if (multi_gpu)
  {
    const uint64_t gpu0_min =
        engram_bytes <= UINT64_MAX - SERVE_ENGRAM_GPU0_EXTRA ? engram_bytes + SERVE_ENGRAM_GPU0_EXTRA : UINT64_MAX;
    if (gpu0_room < gpu0_min)
      return true;
  }
  if (!total_room)
    return true;
  uint64_t need = weight_est;
  if (need > UINT64_MAX - base_kv_bytes)
    return true;
  need += base_kv_bytes;
  if (need > UINT64_MAX - lane_state_bytes)
    return true;
  need += lane_state_bytes;
  if (need > UINT64_MAX - SERVE_ENGRAM_MARGIN)
    return true;
  need += SERVE_ENGRAM_MARGIN;
  return total_room < need;
}

uint32_t serve_auto_kv_tokens(uint32_t max_ctx, int lanes, uint64_t start_room, uint64_t model_bytes,
                              uint64_t kv_page_bytes, uint64_t budget_cap, bool streams)
{
  const uint64_t min_auto = (uint64_t)(lanes > 0 ? lanes : 1) * KV_PAGE_TOKENS;
  const uint32_t base = (uint64_t)max_ctx >= min_auto ? max_ctx : (uint32_t)min_auto;
  if (lanes <= 1 || !start_room || !model_bytes || !kv_page_bytes)
    return base;
  if (budget_cap > 0 && streams && budget_cap < model_bytes)
    return base;
  const uint64_t base_pages = kv_pages_for(base, KV_PAGE_TOKENS);
  const uint64_t want_pages = (uint64_t)lanes * kv_pages_for(max_ctx, KV_PAGE_TOKENS);
  if (want_pages <= base_pages || base_pages > UINT64_MAX / kv_page_bytes)
    return base;
  const uint64_t base_kv = base_pages * kv_page_bytes;
  const double est_d = (double)model_bytes * FIT_FIRST_COST;
  if (est_d >= (double)UINT64_MAX)
    return base;
  const uint64_t est_model = (uint64_t)est_d;
  if (est_model > UINT64_MAX - base_kv || est_model + base_kv > UINT64_MAX - FIT_HEADROOM)
    return base;
  const uint64_t need = est_model + base_kv + FIT_HEADROOM;
  if (start_room <= need)
    return base;
  const uint64_t extra_pages = ((start_room - need) / SERVE_AUTO_KV_SPARE_DIV) / kv_page_bytes;
  if (!extra_pages)
    return base;
  const uint64_t target_pages = base_pages + extra_pages < want_pages ? base_pages + extra_pages : want_pages;
  const uint64_t max_pages = (uint64_t)UINT32_MAX / KV_PAGE_TOKENS;
  const uint64_t clamped_pages = target_pages < max_pages ? target_pages : max_pages;
  const uint32_t out_toks = (uint32_t)(clamped_pages * KV_PAGE_TOKENS);
  return out_toks > base ? out_toks : base;
}

void serve_unbuild(Server *sv, Conv *conv, int lanes)
{
  for (int i = 0; i < lanes; i++)
    conv_destroy(&conv[i]);
  osmos_destroy(sv->e);
  sv->e = NULL;
}

static bool is_memory_refusal(const char *err)
{
  if (!err || !err[0])
    return false;
  return strstr(err, "ledger") || strstr(err, "memory") || strstr(err, "room") || strstr(err, "budget") ||
         strstr(err, "RAM") || strstr(err, "VRAM") || strstr(err, "free") || strstr(err, "fit") ||
         strstr(err, "alloc");
}

static bool build_once(Server *sv, Conv *conv, int lanes, const OsmosModel *m, const OsmosOptions *o,
                       char err[OSMOS_ERR])
{
  OsmosOptions opt = *o;
  if (!opt.lanes && lanes > 0)
    opt.lanes = (uint32_t)lanes;
  if (!(sv->e = osmos_create(m, &opt, err)))
    return false;
  uint64_t room = 0;
  const bool int4_experts = o->int4 && !o->int4_dense && osmos_facts(m).streams;
  if (int4_experts && !osmos_room(sv->e, &room))
    room = 0;
  for (int i = 0; i < lanes; i++)
    if (!conv_create(&conv[i], sv))
    {
      /* --int4's experts take what they need, the lanes after them: their refusal is --int4's, as an expert's */
      if (int4_experts && is_memory_refusal(conv[i].err))
        osmos_fail(err,
                   "--int4: the routed experts as W4H32 left %.2f GiB, not enough for %d lane%s (%s); --int4-dense "
                   "keeps the routed experts in source precision",
                   (double)room / SERVE_GIB, lanes, lanes == 1 ? "" : "s", conv[i].err);
      else
        osmos_fail(err, "%s", conv[i].err);
      serve_unbuild(sv, conv, lanes);
      return false;
    }
  return true;
}

static void cache_kv_geometry(Server *sv)
{
  OsmosStats st;
  osmos_stats(sv->e, &st);
  sv->kv_pages = st.kv_pages;
  sv->kv_page_tokens = st.kv_page_tokens ? st.kv_page_tokens : KV_PAGE_TOKENS;
}


typedef struct Sizing
{
  Server *sv;
  Conv *conv;
  int lanes;
  const OsmosModel *m;
  OsmosOptions o;
} Sizing;

static bool sized_build(void *ctx, uint64_t budget, uint64_t *built, uint64_t *room, char err[OSMOS_ERR])
{
  Sizing *z = ctx;
  char ferr[OSMOS_ERR] = "";
  z->o.budget = budget;
  if (!build_once(z->sv, z->conv, z->lanes, z->m, &z->o, ferr) || !osmos_room(z->sv->e, room))
  {
    serve_unbuild(z->sv, z->conv, z->lanes);
    return osmos_fail(err, "%s", ferr[0] ? ferr : "the GPU's free memory could not be read"), false;
  }
  OsmosStats st;
  osmos_stats(z->sv->e, &st);
  *built = st.budget;
  out("NOTE sizing: a build at %.2f GiB took %.2f, left %.2f GiB\n", (double)budget / SERVE_GIB,
      (double)*built / SERVE_GIB, (double)*room / SERVE_GIB);
  return true;
}

static void sized_unbuild(void *ctx)
{
  Sizing *z = ctx;
  serve_unbuild(z->sv, z->conv, z->lanes);
}

bool serve_build(Server *sv, Conv *conv, int lanes, const OsmosModel *m, OsmosOptions o, char err[OSMOS_ERR])
{
  const OsmosFacts facts = osmos_facts(m);
  sv->vocab = facts.vocab;
  const bool streams = facts.streams;
  if (o.budget || !streams || (o.int4 && !o.int4_dense) || (o.devices && o.devices[0]))
  {
    if (!o.budget && streams)
      o.budget = FIT_BUDGET_NOW;
    if (!build_once(sv, conv, lanes, m, &o, err))
      return false;
    cache_kv_geometry(sv);
    return true;
  }
  Sizing z = {sv, conv, lanes, m, o};
  uint64_t budget = 0, room = 0;
  char ferr[OSMOS_ERR] = "";
  FitHint hint = {0, 0, 0, 0, false};
  uint64_t start_room = 0;
  if (!osmos_machine_room(o.fill_set ? o.fill : sv->ram_kept, &start_room))
    start_room = 0;
  (void)serve_fit_hint_read(sv->fit_hint, &hint);
  if (hint.budget)
    out("NOTE sizing: the last start's budget first (%.2f GiB, %s)\n", (double)hint.budget / SERVE_GIB,
        sv->fit_hint);
  if (!fit_sized_hint(sized_build, sized_unbuild, &z, FIT_HEADROOM, start_room, &hint, &budget, ferr))
  {
    if (is_memory_refusal(ferr))
      return osmos_fail(err, "%s; the smallest build does not fit (a smaller --fill, pack or --max-context)", ferr);
    return osmos_fail(err, "%s", ferr);
  }
  cache_kv_geometry(sv);
  if (sv->fit_hint[0] && !serve_fit_hint_write(sv->fit_hint, &hint))
    out("NOTE sizing: the hint not kept (%s)\n", sv->fit_hint);
  osmos_room(sv->e, &room);
  out("NOTE the budget sized to this GPU: %.2f GiB (%.2f GiB left free; %.2f GiB of RAM kept free, --fill)\n",
      (double)budget / SERVE_GIB, (double)room / SERVE_GIB, (double)sv->ram_kept / SERVE_GIB);
  return true;
}
