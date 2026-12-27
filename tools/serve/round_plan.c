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

/* a drafting lane's k drafts capped by --draft-max, remaining thinking budget - 1 (while inside reasoning),
   remaining limit - 1 (feeding ln->t alone already yields the final token), and max_ctx */
int round_lane_cap(const Multi *m, const Lane *ln, int k)
{
  if (ln->think_st == THINK_FORCE || k <= 0)
    return 0;
  if (m->sv->draft_max && k > (int)m->sv->draft_max)
    k = (int)m->sv->draft_max;
  if (ln->think_st == THINK_IN)
  {
    const uint32_t rem = ln->g.think_budget > ln->think_count ? ln->g.think_budget - ln->think_count : 0;
    const uint32_t tcap = rem > 1 ? rem - 1 : 0;
    if ((uint32_t)k > tcap)
      k = (int)tcap;
  }
  const long long left = ln->limit - ln->produced - 1;
  if (k > left)
    k = left > 0 ? (int)left : 0;
  const uint32_t pos = (uint32_t)oseq_position(ln->c->s);
  if (pos + (uint32_t)k + 2 >= m->sv->max_ctx)
    k = pos + 3 <= m->sv->max_ctx ? (int)(m->sv->max_ctx - pos - 3) : 0;
  return k > 0 ? k : 0;
}

/* Step A: guarantee enough free KV pages for every ANSWERING lane's mandatory next token via
   Tier 1 (idle eviction) -> Tier 3 (lossless READING preemption) -> Tier 4 (youngest ANSWERING) */
void round_ensure_decode_pages(Multi *m)
{
  if (!m->kv_pages || m->fatal)
    return;
  const uint32_t pt = multi_kv_page_tokens(m);
  for (;;)
  {
    uint32_t need = 0;
    for (int i = 0; i < m->n; i++)
      if (m->lane[i].st == ANSWERING)
        need += lane_next_page_need(&m->lane[i], pt);
    if (!need || multi_reclaim_idle(m, need, -1) >= need || m->fatal)
      return;
    if (multi_preempt_reading(m, 0))
      continue;
    if (m->fatal)
      return;
    int victim = -1;
    for (int i = 0; i < m->n; i++)
    {
      const Lane *ln = &m->lane[i];
      if (ln->st != ANSWERING || !oseq_pages(ln->c->s))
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

/* collect active ANSWERING lanes and run batched drafting (oseq_draft_all) with per-lane fallback;
   on osmos_kv_full degrade gracefully to k = 0 rather than killing an active ANSWERING lane */
int round_plan_lanes(Multi *m, Lane **go, int32_t (*dr)[OSMOS_MAX_BLOCK], float (*cf)[OSMOS_MAX_BLOCK], int *k,
                     uint32_t *need1_out)
{
  OsmosSeq *ds[MAX_LANES];
  int32_t ys[MAX_LANES];
  int n = 0, nd = 0, at[MAX_LANES];
  for (int i = 0; i < m->n; i++)
  {
    Lane *ln = &m->lane[i];
    if (ln->st != ANSWERING)
      continue;
    k[n] = 0, go[n] = ln;
    n++;
  }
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
    int cap_j = block ? round_lane_cap(m, go[j], (int)block) : 0;
    if (!go[j]->g.spec || !oseq_draft_ready(go[j]->c->s) || slack <= 0 || cap_j <= 0)
      continue;
    if (m->kv_pages)
    {
      const uint64_t pos = (uint64_t)(uint32_t)oseq_position(go[j]->c->s);
      const uint32_t p1 = kv_pages_for(pos + 1, pt), pd = kv_pages_for(pos + (uint32_t)cap_j + 1, pt);
      const uint32_t extra = pd > p1 ? pd - p1 : 0;
      if (extra > 0)
      {
        /* never evict a warm IDLE conversation just for an optional speculative page boundary;
           clamp cap_j to tokens fitting inside already-available pages instead of skipping drafting */
        const uint32_t spare_j = free_p > need_draft ? free_p - need_draft : 0;
        const uint32_t allow = extra < spare_j ? extra : spare_j;
        if (allow < extra)
        {
          const uint64_t max_pos = (uint64_t)(p1 + allow) * pt;
          cap_j = max_pos > pos + 1 ? (int)(max_pos - (pos + 1)) : 0;
          if (cap_j <= 0)
            continue;
        }
        need_draft += allow;
      }
    }
    at[nd] = j, ds[nd] = go[j]->c->s, ys[nd++] = go[j]->t;
  }
  int cnt[MAX_LANES];
  char err[OSMOS_ERR] = "";
  const float cum_min = m->sv->draft_cum > 0.0f
                            ? m->sv->draft_cum
                            : draft_lane_cum_min_for((uint32_t)n, block, m->sv->whole, m->sv->discrete,
                                                     m->sv->resident_frac, OSMOS_DRAFT_CUM_MIN);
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
      {
        lane_fail(m, go[j]);
        if (m->fatal)
          break; /* FATAL is terminal: never emit ERR lines for remaining lanes after FATAL */
      }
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

/* Tier 2 verify page budget: trim lowest-confidence marginal draft pages first if spare KV pages are tight */
void round_trim_draft_pages(const Multi *m, Lane *const *go, int n, uint32_t need1,
                            const float (*cf)[OSMOS_MAX_BLOCK], int *take)
{
  if (!m->kv_pages || n <= 0)
    return;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t free_p = multi_kv_free(m, NULL);
  const uint32_t spare = free_p > need1 ? free_p - need1 : 0;
  uint32_t p1[MAX_LANES], extra[MAX_LANES], total_extra = 0;
  uint64_t pos[MAX_LANES];
  for (int j = 0; j < n; j++)
  {
    pos[j] = (uint64_t)(uint32_t)oseq_position(go[j]->c->s);
    p1[j] = kv_pages_for(pos[j] + 1, pt);
    if (!take[j])
    {
      extra[j] = 0;
      continue;
    }
    const uint32_t pk = kv_pages_for(pos[j] + 1 + (uint32_t)take[j], pt);
    extra[j] = pk > p1[j] ? pk - p1[j] : 0;
    total_extra += extra[j];
  }
  while (total_extra > spare)
  {
    int worst = -1;
    float worst_cum = 2.0f;
    for (int j = 0; j < n; j++)
    {
      if (!extra[j])
        continue;
      float c = 1.0f;
      if (cf)
      {
        for (int d = 0; d < take[j]; d++)
        {
          const float p = cf[j][d];
          c = (p >= 0.0f && p <= 1.0f) ? c * p : 0.0f;
        }
      }
      if (worst < 0 || c < worst_cum || (c == worst_cum && j > worst))
        worst = j, worst_cum = c;
    }
    if (worst < 0)
      break;
    extra[worst]--;
    total_extra--;
    const uint64_t max_pos = (uint64_t)(p1[worst] + extra[worst]) * pt;
    take[worst] = max_pos > pos[worst] + 1 ? (int)(max_pos - (pos[worst] + 1)) : 0;
  }
}
