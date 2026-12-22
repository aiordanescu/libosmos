/* shared KV-pool admission, Tier 1 idle eviction, Tier 2 prefill pacing, and Tier 3 lossless preemption (multi.h) */
#include "multi.h"
#include "osmos/mem/kv_pool.h"

uint32_t multi_kv_page_tokens(const Multi *m)
{
  return m->kv_page_tokens ? m->kv_page_tokens : KV_PAGE_TOKENS;
}

/* fast O(lanes) free page count using cached immutable kv_pages and sum of oseq_pages() (zero osmos_stats per round) */
uint32_t multi_kv_free(const Multi *m, uint32_t *total_out)
{
  if (total_out)
    *total_out = m->kv_pages;
  if (!m->kv_pages)
    return 0;
  uint32_t used = 0;
  for (int i = 0; i < m->n; i++)
    used += oseq_pages(m->lane[i].c->s);
  return m->kv_pages > used ? m->kv_pages - used : 0;
}

uint32_t multi_count_state(const Multi *m, LaneState st)
{
  uint32_t n = 0;
  for (int i = 0; i < m->n; i++)
    n += m->lane[i].st == st;
  return n;
}

/* uncommitted prompt pages (+ 1st answer token page boundary) already promised to READING lanes */
uint32_t multi_committed_reading_pages(const Multi *m, uint32_t pt)
{
  uint32_t sum = 0;
  for (int i = 0; i < m->n; i++)
  {
    const Lane *ln = &m->lane[i];
    if (ln->st != READING)
      continue;
    const uint32_t want = kv_pages_for((uint64_t)ln->g.n + 1, pt), cur = oseq_pages(ln->c->s);
    if (want > cur)
      sum += want - cur;
  }
  return sum;
}

/* Tier 1: evict LRU IDLE lanes holding GPU KV pages (saving to Slots if kept) until free_pages >= want */
uint32_t multi_reclaim_idle(Multi *m, uint32_t want, int skip_lane)
{
  uint32_t free_p = multi_kv_free(m, NULL);
  while (free_p < want && !m->fatal)
  {
    int victim = -1;
    for (int i = 0; i < m->n; i++)
    {
      if (i == skip_lane || m->lane[i].st != IDLE || !oseq_pages(m->lane[i].c->s))
        continue;
      if (victim < 0 || m->lane[i].used < m->lane[victim].used)
        victim = i;
    }
    if (victim < 0)
      break;
    Lane *ln = &m->lane[victim];
    const uint32_t had = oseq_pages(ln->c->s);
    conv_set_aside(ln->c, m->sv);
    if (!conv_restart(ln->c, m->sv))
    {
      char fwhy[OSMOS_ERR] = "";
      if (!conv_failed(ln->c, m->sv, fwhy))
      {
        multi_fatal(m, fwhy);
        break;
      }
    }
    ln->used = 0;
    free_p = multi_kv_free(m, NULL);
    out("NOTE kv-pool: evicted idle lane %d (%u pages freed, %u free)\n", victim, had, free_p);
  }
  return free_p;
}

/* Tier 3: losslessly preempt the youngest READING lane admitted after `after` (0 tokens emitted) back to the front of
   the wait deque - never one older than the lane it makes room for (0: any) */
bool multi_preempt_reading(Multi *m, uint64_t after)
{
  if (m->fatal)
    return false;
  int victim = -1;
  for (int i = 0; i < m->n; i++)
  {
    if (m->lane[i].st != READING || m->lane[i].used <= after || !oseq_pages(m->lane[i].c->s))
      continue;
    if (victim < 0 || m->lane[i].used > m->lane[victim].used)
      victim = i;
  }
  if (victim < 0)
    return false;
  Lane *ln = &m->lane[victim];
  const Gen saved = ln->g;
  if (!multi_wait_push_front_t0(m, &saved, ln->t0))
    return false;
  const uint32_t had = oseq_pages(ln->c->s);
  ln->g.ids = NULL, ln->g.img = NULL, ln->g.n_img = 0, ln->st = IDLE;
  char fwhy[OSMOS_ERR] = "";
  if (!conv_cancel_read(ln->c, m->sv) && !conv_failed(ln->c, m->sv, fwhy))
    return multi_fatal(m, fwhy), false;
  conv_set_aside(ln->c, m->sv);
  if (!conv_restart(ln->c, m->sv) && !conv_failed(ln->c, m->sv, fwhy))
    return multi_fatal(m, fwhy), false;
  ln->used = 0;
  out("NOTE kv-pool: preempted reading lane %d rid=%lld (%u pages freed, %u free)\n", victim, saved.rid, had,
      multi_kv_free(m, NULL));
  return true;
}

/* unified KV-full recovery: reclaim Tier 1 IDLE pages, then optionally Tier 3 READING preemption; true if pages freed */
bool multi_reclaim_any(Multi *m, bool allow_preempt, uint64_t after)
{
  const uint32_t before = multi_kv_free(m, NULL);
  uint32_t after_p = multi_reclaim_idle(m, before + 1, -1);
  if (after_p <= before && allow_preempt && multi_preempt_reading(m, after))
    after_p = multi_kv_free(m, NULL);
  return !m->fatal && after_p > before;
}

/* unified Tier 4 refusal when all reclaim tiers are exhausted */
void multi_refuse_kv_full(Multi *m, Lane *v, int lane_idx)
{
  if (lane_idx >= 0)
    out("NOTE kv-pool: refusing lane %d rid=%lld (KV cache pool full; %u pages freed)\n", lane_idx, v->g.rid,
        oseq_pages(v->c->s));
  else
    out("NOTE kv-pool: refusing lane rid=%lld (KV cache pool full; %u pages freed)\n", v->g.rid,
        oseq_pages(v->c->s));
  osmos_fail(v->c->err, "KV cache pool full");
  lane_fail(m, v);
}

uint32_t multi_pages_reachable(const Multi *m)
{
  uint32_t p = multi_kv_free(m, NULL);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st == IDLE)
      p += oseq_pages(m->lane[i].c->s);
  return p;
}

/* Tier 1 + Tier 2 admission gate: account for prompt + 1st answer token boundary, already-committed READING pages,
   and 1 reserve page per ANSWERING lane; reuses pick_lane's LaneMatch without repeating conv_reach/slots_find */
bool multi_can_admit(Multi *m, const Gen *g, LaneMatch *lm)
{
  uint32_t total_p = 0;
  multi_kv_free(m, &total_p);
  if (!total_p)
    return true;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t want_p = kv_pages_for((uint64_t)g->n + 1, pt);
  const uint32_t had_i = oseq_pages(m->lane[lm->lane].c->s);
  const uint32_t committed = multi_committed_reading_pages(m, pt);
  const uint32_t reserve = multi_count_state(m, ANSWERING);
  const uint32_t target = want_p + committed + reserve;
  if (multi_pages_reachable(m) < target)
    return false;
  /* lazy reclaim: only reclaim pages immediately required by conv_continue's slot load (if any);
     pin lm->slot_id across idle reclaim so saving evicted idle lanes cannot drop or stale-index it */
  uint32_t need_now = 0;
  if (m->sv->slots && lm->slot_id >= 0)
  {
    const uint32_t sp = kv_pages_for(lm->slot_len, pt);
    need_now = sp + reserve > had_i ? sp + reserve - had_i : 0;
  }
  if (!need_now)
    return true;
  if (m->sv->slots && lm->slot_id >= 0)
    slots_pin(m->sv->slots, lm->slot_id);
  const bool ok = multi_reclaim_idle(m, need_now, lm->lane) >= need_now;
  if (m->sv->slots && lm->slot_id >= 0)
  {
    lm->slot_id = slots_pinned(m->sv->slots);
    slots_pin(m->sv->slots, -1);
  }
  return ok;
}

uint32_t multi_piece_budget(const Multi *m, uint32_t n_ans)
{
  const uint32_t max_tok = m->sv->max_tokens;
  if (!m->sv->whole || !n_ans)
    return max_tok;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t cap = SERVE_INTERLEAVE_CHUNK_PAGES * pt;
  return cap < max_tok ? cap : max_tok;
}

uint32_t multi_piece_need_k(const Lane *ln, uint32_t k, uint32_t pt)
{
  const uint32_t cur = oseq_pages(ln->c->s), want = kv_pages_for((uint64_t)ln->c->held.n + k, pt);
  return want > cur ? want - cur : 0;
}

uint32_t multi_piece_len(const Multi *m, const Lane *ln, uint32_t pt, uint32_t reach, uint32_t reserve,
                         uint32_t budget)
{
  const uint32_t rem = ln->g.n - ln->c->held.n;
  const uint32_t k = rem < budget ? rem : budget;
  if (!k || !m->kv_pages)
    return k;
  const uint32_t need = multi_piece_need_k(ln, k, pt);
  if (!need || reach >= need + reserve)
    return k;
  /* partial-page chunking when reach cannot cover full budget: advance up to available pages without stealing reserve */
  const uint32_t cur = oseq_pages(ln->c->s);
  const uint32_t avail_p = reach > reserve ? reach - reserve : 0;
  const uint64_t max_pos = (uint64_t)(cur + avail_p) * pt;
  if (max_pos <= ln->c->held.n)
    return 0;
  const uint64_t cap = max_pos - ln->c->held.n;
  const uint32_t lim = cap < (uint64_t)rem ? (uint32_t)cap : rem;
  return lim < k ? lim : k;
}

uint32_t multi_piece_need(const Multi *m, const Lane *ln, uint32_t pt)
{
  const uint32_t rem = ln->g.n - ln->c->held.n, k = rem < m->sv->max_tokens ? rem : m->sv->max_tokens;
  return multi_piece_need_k(ln, k, pt);
}

bool multi_piece_fits(const Multi *m, const Lane *ln, uint32_t pt, uint32_t reach, uint32_t reserve)
{
  return multi_piece_len(m, ln, pt, reach, reserve, multi_piece_budget(m, reserve)) > 0;
}

bool multi_can_read_piece(const Multi *m)
{
  if (!m->kv_pages)
  {
    for (int i = 0; i < m->n; i++)
      if (m->lane[i].st == READING)
        return true;
    return false;
  }
  const uint32_t pt = multi_kv_page_tokens(m), reach = multi_pages_reachable(m);
  const uint32_t reserve = multi_count_state(m, ANSWERING);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st == READING && multi_piece_fits(m, &m->lane[i], pt, reach, reserve))
      return true;
  return false;
}
