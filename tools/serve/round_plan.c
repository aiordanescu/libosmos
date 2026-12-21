/* decode round planning: mandatory page guarantee (Tier 1/3/4), lane selection, batched drafting with
   KV-full graceful degradation, and Tier 2 draft page-budget trim (multi.h) */
#include <stdio.h>
#include <string.h>

#include "multi.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/run/draft.h"

#define MAX_LANES OSMOS_MAX_LANES
_Static_assert(MAX_LANES <= DRAFT_RANK_MAX_LANES, "draft_rank_alloc covers every lane");

/* pages needed for lane ln's single mandatory next decode token */
static uint32_t lane_next_page_need(const Lane *ln, uint32_t pt)
{
  const uint32_t cur = oseq_pages(ln->c->s);
  const uint32_t want = kv_pages_for((uint64_t)oseq_position(ln->c->s) + 1, pt);
  return want > cur ? want - cur : 0;
}

/* true iff an ANSWERING lane will feed a token in this round (not ending on its pending token ln->t) */
bool round_lane_will_step(const Multi *m, const Lane *ln)
{
  if (ln->st != ANSWERING)
    return false;
  if (ln->t_emitted)
    return true;
  return !server_eos(m->sv, ln->t) && ln->produced + 1 < ln->limit &&
         (uint32_t)oseq_position(ln->c->s) + 1 < m->sv->max_ctx;
}

/* emit already-sampled pending token (if not already emitted) and judge whether the lane continues into this batch */
static bool greedy_goes_on(Multi *m, Lane *ln)
{
  if (ln->t_emitted)
    return ln->t_emitted = false, true;
  if (!multi_emit_pending(m, ln))
    return false;
  ln->t_emitted = false;
  return true;
}

/* a drafting lane's k drafts capped by --draft-max, remaining limit - 1 (feeding ln->t alone already yields the final
   token), and max_ctx */
int round_lane_cap(const Multi *m, const Lane *ln, int k)
{
  if (m->sv->draft_max && k > (int)m->sv->draft_max)
    k = (int)m->sv->draft_max;
  const long long left = ln->limit - ln->produced - 1;
  if (k > left)
    k = left > 0 ? (int)left : 0;
  const uint32_t pos = (uint32_t)oseq_position(ln->c->s);
  if (pos + (uint32_t)k + 2 >= m->sv->max_ctx)
    k = pos + 3 <= m->sv->max_ctx ? (int)(m->sv->max_ctx - pos - 3) : 0;
  return k > 0 ? k : 0;
}

/* Step A: before printing any token, guarantee enough free KV pages for every stepping ANSWERING lane's mandatory
   next token via Tier 1 (idle eviction) -> Tier 3 (lossless READING preemption) -> Tier 4 (youngest ANSWERING) */
void round_ensure_decode_pages(Multi *m)
{
  if (!m->kv_pages || m->fatal)
    return;
  const uint32_t pt = multi_kv_page_tokens(m);
  for (;;)
  {
    uint32_t need = 0, ending = 0;
    for (int i = 0; i < m->n; i++)
    {
      const Lane *ln = &m->lane[i];
      if (ln->st == ANSWERING && !round_lane_will_step(m, ln))
        ending += oseq_pages(ln->c->s);
      if (round_lane_will_step(m, ln))
        need += lane_next_page_need(ln, pt);
    }
    if (!need)
      return;
    const uint32_t want = need > ending ? need - ending : 0;
    if (!want || multi_reclaim_idle(m, want, -1) >= want || m->fatal)
      return;
    if (multi_preempt_reading(m, 0))
      continue;
    if (m->fatal)
      return;
    int victim = -1;
    for (int i = 0; i < m->n; i++)
    {
      const Lane *ln = &m->lane[i];
      if (!round_lane_will_step(m, ln) || !oseq_pages(ln->c->s))
        continue;
      if (victim < 0 || ln->used > m->lane[victim].used)
        victim = i;
    }
    if (victim < 0)
      return;
    multi_refuse_kv_full(m, &m->lane[victim], victim);
    if (m->fatal)
      return;
  }
}

/* emit pending tokens, flush stdout, and run batched drafting (oseq_draft_all) with per-lane fallback;
   on osmos_kv_full degrade gracefully to k = 0 rather than killing an active ANSWERING lane */
int round_plan_lanes(Multi *m, Lane **go, int32_t (*dr)[OSMOS_MAX_BLOCK], float (*cf)[OSMOS_MAX_BLOCK], int *k,
                     uint32_t *need1_out)
{
  OsmosSeq *ds[MAX_LANES];
  int32_t ys[MAX_LANES];
  int n = 0, nd = 0, at[MAX_LANES];
  bool emitted = false;
  for (int i = 0; i < m->n; i++)
  {
    Lane *ln = &m->lane[i];
    if (ln->st != ANSWERING)
      continue;
    if (!ln->t_emitted)
      emitted = true;
    if (!greedy_goes_on(m, ln))
      continue;
    k[n] = 0, go[n] = ln;
    n++;
  }
  if (emitted && !multi_flush(m))
    return *need1_out = 0, 0;
  const int slack = (int)m->sv->round_tokens - n;
  const uint32_t pt = multi_kv_page_tokens(m), block = osmos_block(m->sv->e);
  uint32_t need1 = 0;
  if (m->kv_pages)
    for (int j = 0; j < n; j++)
      need1 += lane_next_page_need(go[j], pt);
  uint32_t free_p = m->kv_pages ? multi_kv_free(m, NULL) : 0;
  if (m->kv_pages && free_p < need1)
    free_p = multi_reclaim_idle(m, need1, -1);
  if (m->fatal)
    return *need1_out = 0, 0;
  uint32_t need_draft = need1;
  for (int j = 0; j < n; j++)
  {
    const int cap_j = block ? round_lane_cap(m, go[j], (int)block) : 0;
    if (!go[j]->g.spec || !oseq_draft_ready(go[j]->c->s) || slack <= 0 || cap_j <= 0)
      continue;
    if (m->kv_pages)
    {
      const uint32_t pos = (uint32_t)oseq_position(go[j]->c->s);
      const uint32_t p1 = kv_pages_for((uint64_t)pos + 1, pt),
                     pd = kv_pages_for((uint64_t)pos + (uint32_t)cap_j + 1, pt);
      const uint32_t extra = pd > p1 ? pd - p1 : 0;
      if (extra > 0)
      {
        /* never evict a warm IDLE conversation just for an optional speculative page boundary */
        if (free_p < need_draft + extra)
          continue;
        need_draft += extra;
      }
    }
    at[nd] = j, ds[nd] = go[j]->c->s, ys[nd++] = go[j]->t;
  }
  int cnt[MAX_LANES];
  char err[OSMOS_ERR] = "";
  /* B=16 whole-resident drafters (Muse-Glimmer DFlash-2): S=1 (16 rows) and S=2 (~14 rows at 1e-3) fit inside a single
     16-row WMMA tile for free; S>=3 spill into multiple tiles where draft_lane_cum_min (0.30) peaks */
  const float cum_min = m->sv->draft_cum > 0.0f ? m->sv->draft_cum
                        : (block >= 15u && m->sv->whole && n == 1) ? 0.0f
                        : (block >= 15u && m->sv->whole && n == 2) ? 0.001f
                                                                   : draft_lane_cum_min((uint32_t)n, m->sv->whole,
                                                                                        m->sv->resident_frac,
                                                                                        OSMOS_DRAFT_CUM_MIN);
  const float conf_min = cum_min < OSMOS_DRAFT_CONF_MIN ? cum_min : OSMOS_DRAFT_CONF_MIN;
  if (nd && !oseq_draft_all(ds, ys, (uint32_t)nd, conf_min, cum_min, dr, cf, cnt, err))
  {
    if (osmos_kv_full(m->sv->e))
      return *need1_out = need1, n; /* drafting is optional: skip drafts on KV pressure, keep every lane alive */
    bool bad[MAX_LANES] = {false};
    int k_ok[MAX_LANES] = {0};
    int32_t dr_ok[MAX_LANES][OSMOS_MAX_BLOCK];
    float cf_ok[MAX_LANES][OSMOS_MAX_BLOCK];
    if (nd == 1)
      bad[at[0]] = true, snprintf(go[at[0]]->c->err, sizeof go[at[0]]->c->err, "%s", err);
    else
      for (int d = 0; d < nd; d++)
      {
        cnt[d] = oseq_draft(ds[d], ys[d], conf_min, cum_min, dr[d], cf[d], go[at[d]]->c->err);
        if (cnt[d] < 0)
        {
          if (osmos_kv_full(m->sv->e))
            osmos_clear(go[at[d]]->c->err), cnt[d] = 0;
          else
            bad[at[d]] = true;
        }
        if (!bad[at[d]] && cnt[d] > 0)
        {
          const size_t c_n = (size_t)cnt[d];
          k_ok[at[d]] = cnt[d];
          memcpy(dr_ok[at[d]], dr[d], c_n * sizeof dr[0][0]);
          memcpy(cf_ok[at[d]], cf[d], c_n * sizeof cf[0][0]);
        }
      }
    int kept = 0;
    uint32_t need1_kept = 0;
    for (int j = 0; j < n; j++)
    {
      if (bad[j])
        lane_fail(m, go[j]);
      else
      {
        go[kept] = go[j], k[kept] = k_ok[j];
        if (k_ok[j] > 0)
        {
          const size_t c_n = (size_t)k_ok[j];
          memcpy(dr[kept], dr_ok[j], c_n * sizeof dr[0][0]);
          memcpy(cf[kept], cf_ok[j], c_n * sizeof cf[0][0]);
        }
        if (m->kv_pages)
          need1_kept += lane_next_page_need(go[kept], pt);
        kept++;
      }
    }
    *need1_out = need1_kept;
    return m->fatal ? 0 : kept;
  }
  for (int j = nd - 1; j >= 0; j--)
  {
    k[at[j]] = cnt[j];
    if (at[j] != j && cnt[j] > 0)
    {
      const size_t c_n = (size_t)cnt[j];
      memcpy(dr[at[j]], dr[j], c_n * sizeof dr[0][0]);
      memcpy(cf[at[j]], cf[j], c_n * sizeof cf[0][0]);
    }
  }
  *need1_out = need1;
  return n;
}

/* Tier 2 verify page budget: trim draft overshoot if spare KV pages are tight (no-op when non-pooled) */
void round_trim_draft_pages(const Multi *m, Lane *const *go, int n, uint32_t need1, int *take)
{
  if (!m->kv_pages)
    return;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t free_p = multi_kv_free(m, NULL);
  uint32_t spare = free_p > need1 ? free_p - need1 : 0;
  for (int j = 0; j < n; j++)
  {
    if (!take[j])
      continue;
    const uint64_t pos = (uint64_t)(uint32_t)oseq_position(go[j]->c->s);
    const uint32_t p1 = kv_pages_for(pos + 1, pt), pk = kv_pages_for(pos + 1 + (uint32_t)take[j], pt);
    const uint32_t extra = pk > p1 ? pk - p1 : 0;
    if (extra <= spare)
      spare -= extra;
    else
    {
      const uint64_t max_pos = (uint64_t)(p1 + spare) * pt;
      take[j] = max_pos > pos + 1 ? (int)(max_pos - (pos + 1)) : 0;
      spare = 0;
    }
  }
}
