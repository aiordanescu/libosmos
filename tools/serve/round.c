/* a round of --parallel's answering lanes, drafting ones among them (multi.h) */
#include <stdio.h>
#include <string.h>

#include "multi.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/run/draft.h"

#define MAX_LANES OSMOS_MAX_LANES
_Static_assert(MAX_LANES <= DRAFT_RANK_MAX_LANES, "draft_rank_alloc covers every lane");

typedef struct Entry
{
  Lane *ln;
  int off, k; /* its tokens in the step: off .. off + k (its token, then its k drafts) */
  int32_t pos;
} Entry;

/* an answering lane's pending token printed and its end judged before it is fed (both greedy and drafting lanes:
   emits the already-sampled first/bonus token immediately instead of holding it through the next draft+verify round).
   false when the lane is done */
static bool greedy_goes_on(Multi *m, Lane *ln)
{
  lane_tok_q(m, ln, ln->t), ln->produced++;
  if (server_eos(m->sv, ln->t))
    return lane_finish_q(m, ln, "stop"), false;
  if (ln->produced >= ln->limit || (uint32_t)oseq_position(ln->c.s) + 1 >= m->sv->max_ctx)
    return lane_finish_q(m, ln, "length"), false;
  return true;
}

/* a drafting lane's k drafts cut to its own room (its --draft-max, limit and context); called after ln->t is emitted */
static int lane_cap(Multi *m, Lane *ln, int k)
{
  if (m->sv->draft_max && k > (int)m->sv->draft_max) /* --draft-max: the verify's rows a lane */
    k = (int)m->sv->draft_max;
  const long long left = ln->limit - ln->produced;
  if (k > left)
    k = left > 0 ? (int)left : 0;
  const uint32_t pos = (uint32_t)oseq_position(ln->c.s);
  if (pos + (uint32_t)k + 2 >= m->sv->max_ctx)
    k = pos + 3 <= m->sv->max_ctx ? (int)(m->sv->max_ctx - pos - 3) : 0;
  return k > 0 ? k : 0;
}

typedef struct Settle
{
  int acc, keep;
  const char *end;
} Settle;

/* phase 1 of settling a drafting lane after verify: print accepted drafts (toks[0] == ln->t was already emitted in
   lanes_of), roll back rejected tails, and report kept count so all surviving drafting lanes can seed together */
static bool settle_prepare(Multi *m, const Entry *e, const int32_t *toks, const int32_t *picks, Settle *st)
{
  Lane *ln = e->ln;
  const int32_t *dr = toks + e->off + 1, *pk = picks + e->off;
  int acc = 0;
  while (acc < e->k && pk[acc] == dr[acc])
    acc++;
  ln->drafted += e->k, ln->accepted += acc;
  int printed = 1; /* toks[e->off + 0] (ln->t) was emitted and counted in lanes_of (non-EOS, under limit/max_ctx) */
  const char *end = NULL;
  for (int i = 1; i <= acc && !end; i++, printed++)
  {
    const int32_t x = toks[e->off + i];
    lane_tok_q(m, ln, x), ln->produced++;
    end = server_eos(m->sv, x) ? "stop" : ln->produced >= ln->limit ? "length" : NULL;
  }
  int keep = end ? printed - 1 : acc + 1;
  if (end && e->k + 1 - keep == 1 && !oseq_reach(ln->c.s)) /* a round ending at a block's close: kept fed, not refused */
    keep++;
  if (!oseq_rollback(ln->c.s, (uint32_t)(e->k + 1 - keep)))
  {
    osmos_fail(ln->c.err, "rollback failed");
    lane_fail(m, ln);
    return false;
  }
  *st = (Settle){acc, keep, end};
  return true;
}

/* phase 2 of settling a drafting lane after batched drafter seeding: update held tokens, next token, and end state */
static void settle_finish(Multi *m, const Entry *e, const Settle *st, const int32_t *toks, const int32_t *picks)
{
  Lane *ln = e->ln;
  if (!ids_push_n(&ln->c.held, toks + e->off, (uint32_t)st->keep))
  {
    osmos_fail(ln->c.err, "out of memory");
    lane_fail(m, ln);
    return;
  }
  ln->t = picks[e->off + st->acc];
  if (st->end)
    lane_finish_q(m, ln, st->end);
  else if ((uint32_t)oseq_position(ln->c.s) + 1 >= m->sv->max_ctx) /* the context's last position: its pick printed,
                                                                      not fed - a greedy lane's last (a drafted answer
                                                                      never a token short of the plain one) */
  {
    lane_tok_q(m, ln, ln->t), ln->produced++;
    lane_finish_q(m, ln, server_eos(m->sv, ln->t) ? "stop" : "length");
  }
}

/* true iff an ANSWERING lane will feed a token in this round (not ending on its pending token ln->t) */
static bool lane_will_step(const Multi *m, const Lane *ln)
{
  if (ln->st != ANSWERING)
    return false;
  return !server_eos(m->sv, ln->t) && ln->produced + 1 < ln->limit &&
         (uint32_t)oseq_position(ln->c.s) + 1 < m->sv->max_ctx;
}

/* Step A: before printing any token, guarantee enough free KV pages for every stepping ANSWERING lane's mandatory
   next token using Tier 1 (idle eviction) -> Tier 3 (lossless READING preemption) -> Tier 4 (youngest ANSWERING
   victim refusal, leaving sibling lanes untouched) */
static void ensure_decode_pages(Multi *m)
{
  const uint32_t pt = multi_kv_page_tokens(m);
  for (;;)
  {
    uint32_t need = 0, ending = 0; /* ending: the pages of lanes this round ends (their last token pending) */
    for (int i = 0; i < m->n; i++)
    {
      const Lane *ln = &m->lane[i];
      if (ln->st == ANSWERING && !lane_will_step(m, ln))
        ending += oseq_pages(ln->c.s);
      if (!lane_will_step(m, ln))
        continue;
      const uint32_t cur = oseq_pages(ln->c.s);
      const uint32_t want = kv_pages_for((uint64_t)oseq_position(ln->c.s) + 1, pt);
      if (want > cur)
        need += want - cur;
    }
    if (!need)
      return;
    /* an ending lane goes IDLE in lanes_of, before the batch: its pages the batch's retry reclaims (Tier 1) */
    if (multi_reclaim_idle(m, need, -1) + ending >= need)
      return;
    if (multi_preempt_reading(m, 0))
      continue;
    int victim = -1; /* a stepping lane holding pages: one ending this round (its last token pending) ends whole */
    for (int i = 0; i < m->n; i++)
    {
      const Lane *ln = &m->lane[i];
      if (!lane_will_step(m, ln) || !oseq_pages(ln->c.s))
        continue;
      if (victim < 0 || ln->used > m->lane[victim].used)
        victim = i;
    }
    if (victim < 0)
      return;
    Lane *v = &m->lane[victim];
    out("NOTE kv-pool: refusing lane %d rid=%lld (KV cache pool full; %u pages freed)\n", victim, v->g.rid,
        oseq_pages(v->c.s));
    osmos_fail(v->c.err, "KV cache pool full");
    lane_fail(m, v);
  }
}

/* the round's lanes in order (a greedy one's token printed first: one at its end left out); the drafting ones' drafts
   and per-token confidences all at once (oseq_draft_all), falling back per-lane on batch refusal so one bad lane
   never poisons sibling lanes */
static int lanes_of(Multi *m, Lane **go, int32_t (*dr)[OSMOS_MAX_BLOCK], float (*cf)[OSMOS_MAX_BLOCK], int *k,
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
    if (!greedy_goes_on(m, ln))
      continue;
    k[n] = 0, go[n] = ln;
    n++;
  }
  out_flush(); /* deliver every lane's already-sampled token / DONE before starting GPU draft or verify */
  const int slack = (int)m->sv->round_tokens - n;
  const uint32_t pt = multi_kv_page_tokens(m), block = osmos_block(m->sv->e);
  uint32_t need1 = 0;
  for (int j = 0; j < n; j++)
  {
    const uint32_t cur = oseq_pages(go[j]->c.s);
    const uint32_t p1 = kv_pages_for((uint64_t)oseq_position(go[j]->c.s) + 1, pt);
    if (p1 > cur)
      need1 += p1 - cur;
  }
  uint32_t free_p = multi_kv_free(m, NULL);
  if (free_p < need1)
    free_p = multi_reclaim_idle(m, need1, -1);
  uint32_t need_draft = need1;
  for (int j = 0; j < n; j++)
  {
    if (!go[j]->g.spec || !oseq_draft_ready(go[j]->c.s) || slack <= 0 || lane_cap(m, go[j], 1) <= 0)
      continue;
    /* Tier 2 draft pressure guard: track cumulative need_draft across lanes crossing a 512-token page boundary */
    const uint32_t pos = (uint32_t)oseq_position(go[j]->c.s);
    const uint32_t p1 = kv_pages_for((uint64_t)pos + 1, pt), pd = kv_pages_for((uint64_t)pos + block + 1, pt);
    const uint32_t extra = pd > p1 ? pd - p1 : 0;
    if (extra > 0)
    {
      if (free_p < need_draft + extra)
        free_p = multi_reclaim_idle(m, need_draft + extra, -1);
      if (free_p < need_draft + extra)
        continue;
      need_draft += extra;
    }
    at[nd] = j, ds[nd] = go[j]->c.s, ys[nd++] = go[j]->t;
  }
  int cnt[MAX_LANES];
  char err[OSMOS_ERR] = "";
  const float cum_min = m->sv->draft_cum > 0.0f
                            ? m->sv->draft_cum
                            : draft_lane_cum_min((uint32_t)n, m->sv->whole, OSMOS_DRAFT_CUM_MIN);
  if (nd && !oseq_draft_all(ds, ys, (uint32_t)nd, OSMOS_DRAFT_CONF_MIN, cum_min, dr, cf, cnt, err))
  {
    bool bad[MAX_LANES] = {false};
    if (nd == 1)
      bad[at[0]] = true, snprintf(go[at[0]]->c.err, sizeof go[at[0]]->c.err, "%s", err);
    else
      for (int d = 0; d < nd; d++)
      {
        cnt[d] = oseq_draft(ds[d], ys[d], OSMOS_DRAFT_CONF_MIN, cum_min, dr[d], cf[d], go[at[d]]->c.err);
        if (cnt[d] < 0)
          bad[at[d]] = true;
      }
    int32_t dr_ok[MAX_LANES][OSMOS_MAX_BLOCK];
    float cf_ok[MAX_LANES][OSMOS_MAX_BLOCK];
    int k_ok[MAX_LANES];
    for (int d = 0; d < nd; d++)
      if (!bad[at[d]])
        k_ok[at[d]] = cnt[d], memcpy(dr_ok[at[d]], dr[d], sizeof dr[d]), memcpy(cf_ok[at[d]], cf[d], sizeof cf[d]);
    int kept = 0;
    uint32_t need1_kept = 0;
    for (int j = 0; j < n; j++)
    {
      if (bad[j])
        lane_fail(m, go[j]);
      else
      {
        const bool was_d = false;
        (void)was_d;
        go[kept] = go[j], k[kept] = 0;
        for (int d = 0; d < nd; d++)
          if (at[d] == j)
            k[kept] = k_ok[j], memcpy(dr[kept], dr_ok[j], sizeof dr[kept]), memcpy(cf[kept], cf_ok[j], sizeof cf[kept]);
        const uint32_t cur = oseq_pages(go[kept]->c.s);
        const uint32_t p1 = kv_pages_for((uint64_t)oseq_position(go[kept]->c.s) + 1, pt);
        if (p1 > cur)
          need1_kept += p1 - cur;
        kept++;
      }
    }
    *need1_out = need1_kept;
    return kept;
  }
  for (int j = nd - 1; j >= 0; j--) /* the drafts and confidences to their lanes' rows: at[j] >= j, so the last first */
  {
    k[at[j]] = cnt[j];
    if (at[j] != j)
      memcpy(dr[at[j]], dr[j], sizeof dr[j]), memcpy(cf[at[j]], cf[j], sizeof cf[j]);
  }
  *need1_out = need1;
  return n;
}

void round_all(Multi *m)
{
  Server *sv = m->sv;
  OsmosSeq *seqs[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t toks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)], picks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t dr[MAX_LANES][OSMOS_MAX_BLOCK];
  float cf[MAX_LANES][OSMOS_MAX_BLOCK];
  Lane *go[MAX_LANES];
  int kd[MAX_LANES], cap[MAX_LANES], take[MAX_LANES];
  Entry in[MAX_LANES];
  int nin = 0, total = 0;
  uint32_t need1 = 0;
  ensure_decode_pages(m);
  const int n = lanes_of(m, go, dr, cf, kd, &need1);
  for (int j = 0; j < n; j++)
    cap[j] = go[j]->g.spec ? lane_cap(m, go[j], kd[j]) : 0;
  const uint32_t slack = (int)sv->round_tokens > n ? sv->round_tokens - (uint32_t)n : 0;
  draft_rank_alloc((uint32_t)n, kd, cap, cf[0], OSMOS_MAX_BLOCK, slack, take);
  /* Tier 2 verify page budget: trim draft overshoot if spare KV pages are tight */
  {
    const uint32_t pt = multi_kv_page_tokens(m);
    const uint32_t free_p = multi_kv_free(m, NULL);
    uint32_t spare = free_p > need1 ? free_p - need1 : 0;
    for (int j = 0; j < n; j++)
    {
      if (!take[j])
        continue;
      const uint32_t pos = (uint32_t)oseq_position(go[j]->c.s);
      const uint32_t p1 = kv_pages_for((uint64_t)pos + 1, pt),
                     pk = kv_pages_for((uint64_t)pos + 1 + (uint32_t)take[j], pt);
      const uint32_t extra = pk > p1 ? pk - p1 : 0;
      if (extra <= spare)
        spare -= extra;
      else
      {
        const uint32_t max_pos = (p1 + spare) * pt;
        take[j] = max_pos > pos + 1 ? (int)(max_pos - (pos + 1)) : 0;
        spare = 0;
      }
    }
  }
  for (int j = 0; j < n; j++)
  {
    Lane *ln = go[j];
    const int k = take[j];
    in[nin++] = (Entry){ln, total, k, oseq_position(ln->c.s)};
    toks[total] = ln->t;
    memcpy(toks + total + 1, dr[j], (size_t)k * sizeof *toks);
    for (int i = 0; i <= k; i++)
      seqs[total + i] = ln->c.s;
    total += k + 1;
  }
  if (!total)
    return;
  char err[OSMOS_ERR] = "";
  for (;;)
  {
    if (osmos_batch(sv->e, seqs, toks, (uint32_t)total, err))
      break;
    if (osmos_kv_full(sv->e))
    {
      const uint32_t before = multi_kv_free(m, NULL);
      uint32_t after = multi_reclaim_idle(m, before + 1, -1);
      if (after <= before && multi_preempt_reading(m, 0))
        after = multi_kv_free(m, NULL);
      if (after > before)
        continue;
      /* Tier 4 fallback: drop only the youngest ANSWERING lane in this batch and retry surviving lanes */
      int v = 0;
      for (int j = 1; j < nin; j++)
        if (in[j].ln->used > in[v].ln->used)
          v = j;
      Lane *vl = in[v].ln;
      out("NOTE kv-pool: refusing lane rid=%lld (KV cache pool full; %u pages freed)\n", vl->g.rid, oseq_pages(vl->c.s));
      osmos_fail(vl->c.err, "KV cache pool full");
      lane_fail(m, vl);
      for (int j = v; j + 1 < nin; j++)
        in[j] = in[j + 1];
      nin--;
      if (!nin)
        return;
      total = 0;
      for (int j = 0; j < nin; j++)
      {
        const int len = in[j].k + 1;
        if (in[j].off != total)
          memmove(toks + total, toks + in[j].off, (size_t)len * sizeof *toks);
        in[j].off = total;
        for (int i = 0; i < len; i++)
          seqs[total + i] = in[j].ln->c.s;
        total += len;
      }
      continue;
    }
    for (int j = 0; j < nin; j++)
      snprintf(in[j].ln->c.err, sizeof in[j].ln->c.err, "%s", err), lane_fail(m, in[j].ln);
    return;
  }
  bool failed[MAX_LANES] = {false};
  bool all_greedy = true;
  for (int j = 0; j < nin; j++)
    all_greedy &= !osmos_sampled(&in[j].ln->g.samp);
  /* run one batched osmos_greedy when every lane is greedy (with per-lane fallback on refusal); in mixed rounds run
     greedy only over greedy lanes so sampled lanes' rows are never needlessly argmaxed or cross-poisoned */
  bool greedy_done = false;
  if (all_greedy && osmos_greedy(sv->e, 0, (uint32_t)total, picks, err))
    greedy_done = true;
  for (int j = 0; j < nin; j++) /* a lane's row i: its held, then its toks[off .. off + i]; stop on draft mismatch */
  {
    if (osmos_sampled(&in[j].ln->g.samp))
    {
      if (!osmos_sample_batch(sv->e, (uint32_t)in[j].off, (uint32_t)in[j].k + 1, &in[j].ln->g.samp,
                              (uint64_t)in[j].ln->c.held.n + 1, picks + in[j].off, in[j].ln->c.err))
      {
        failed[j] = true, lane_fail(m, in[j].ln);
        continue;
      }
    }
    else if (!greedy_done &&
             !osmos_greedy(sv->e, (uint32_t)in[j].off, (uint32_t)in[j].k + 1, picks + in[j].off, in[j].ln->c.err))
    {
      failed[j] = true, lane_fail(m, in[j].ln);
      continue;
    }
    for (int i = 0; i <= in[j].k && !failed[j]; i++)
    {
      if (!server_answer(sv, &in[j].ln->g.samp, &in[j].ln->c.held, toks + in[j].off, (uint32_t)i + 1,
                         (uint32_t)(in[j].off + i), &picks[in[j].off + i], in[j].ln->c.err))
        failed[j] = true, lane_fail(m, in[j].ln);
      else if (i < in[j].k && picks[in[j].off + i] != toks[in[j].off + i + 1])
        break;
    }
  }
  Settle st[MAX_LANES];
  OsmosSeq *seed_s[MAX_LANES];
  int32_t seed_from[MAX_LANES], seed_to[MAX_LANES];
  int seed_j[MAX_LANES], ns = 0;
  for (int j = 0; j < nin; j++)
  {
    Lane *ln = in[j].ln;
    if (failed[j] || !ln->g.spec)
      continue;
    if (!settle_prepare(m, &in[j], toks, picks, &st[j]))
      failed[j] = true;
    else if (st[j].keep > 0)
      seed_j[ns] = j, seed_s[ns] = ln->c.s, seed_from[ns] = in[j].pos, seed_to[ns] = in[j].pos + st[j].keep, ns++;
  }
  out_flush(); /* flush all accepted draft tokens in one write before GPU drafter seeding runs */
  /* one batch refused (one lane's sequence, or a GPU call): each lane again on its own, so only the lanes that still
     refuse fail (a seed rewrites its positions' rows and cursor, so one seeded twice is the same) */
  char serr[OSMOS_ERR];
  if (ns && !oseq_seed_all(seed_s, seed_from, seed_to, (uint32_t)ns, serr))
    for (int q = 0; q < ns; q++)
    {
      const int j = seed_j[q];
      if (!oseq_seed(seed_s[q], seed_from[q], seed_to[q], in[j].ln->c.err))
        lane_fail(m, in[j].ln), failed[j] = true;
    }
  for (int j = 0; j < nin; j++)
  {
    Lane *ln = in[j].ln;
    if (failed[j])
      continue;
    if (ln->g.spec)
      settle_finish(m, &in[j], &st[j], toks, picks);
    else if (!ids_push(&ln->c.held, toks[in[j].off]))
      osmos_fail(ln->c.err, "out of memory"), lane_fail(m, ln);
    else
      ln->t = picks[in[j].off];
  }
  out_flush();
}
