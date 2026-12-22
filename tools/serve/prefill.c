/* prefill scheduling (SRPT with bounded oldest-lane deferral), multi-lane batched prompt reading,
   and coalesced first-token sampling (multi.h) */
#include <stdio.h>
#include <string.h>

#include "multi.h"
#include "osmos/err.h"

/* pick the READING lane to advance: shortest remaining prompt first (tie-break oldest admission) so simultaneous
   multi-chunk cold prompts finish sequentially instead of multiplying every lane's TTFT via round-robin chunking,
   while capping deferral of the oldest READING lane at SERVE_SHORT_STREAK_MAX pieces (zero starvation) */
static int pick_reading_lane(Multi *m, uint32_t pt, uint32_t reach, uint32_t n_ans, uint32_t budget, int *oldest_out)
{
  int oldest = -1, shortest = -1;
  uint32_t shortest_rem = UINT32_MAX;
  for (int i = 0; i < m->n; i++)
  {
    const Lane *ln = &m->lane[i];
    if (ln->st != READING || !multi_piece_len(m, ln, pt, reach, n_ans, budget))
      continue;
    const uint32_t rem = ln->g.n - ln->c->held.n;
    if (oldest < 0 || ln->used < m->lane[oldest].used)
      oldest = i;
    if (shortest < 0 || rem < shortest_rem || (rem == shortest_rem && ln->used < m->lane[shortest].used))
      shortest = i, shortest_rem = rem;
  }
  if (oldest_out)
    *oldest_out = oldest;
  if (oldest < 0)
  {
    if (!n_ans)
      for (int i = 0; i < m->n; i++)
        if (m->lane[i].st == READING && (oldest < 0 || m->lane[i].used < m->lane[oldest].used))
          oldest = i;
    if (oldest_out)
      *oldest_out = oldest;
    if (oldest >= 0)
      m->short_streak = 0;
    return oldest;
  }
  if (shortest == oldest)
    return m->short_streak = 0, oldest;
  if (m->short_streak < SERVE_SHORT_STREAK_MAX)
    return m->short_streak++, shortest;
  return m->short_streak = 0, oldest;
}

static bool lane_has_pending_mark(const Lane *ln, uint32_t k)
{
  const uint32_t stop = conv_prompt_end(ln->c, ln->g.n, ln->g.mark);
  return stop < ln->g.n && stop <= ln->c->held.n + k;
}

static void finish_prefill_one(Multi *m, Lane *ln, uint32_t row, bool pre_picked, int32_t picked_tok, double t1)
{
  Server *sv = m->sv;
  if (pre_picked)
    ln->t = picked_tok;
  else if (!osmos_sample_batch(sv->e, row, 1, &ln->g.samp, (uint64_t)ln->c->held.n, &ln->t, ln->c->err))
  {
    lane_fail(m, ln);
    return;
  }
  if (!server_answer(sv, &ln->g.samp, &ln->c->held, NULL, 0, row, &ln->t, ln->c->err))
  {
    lane_fail(m, ln);
    return;
  }
  ln->st = ANSWERING, ln->t1 = t1;
  (void)multi_emit_pending(m, ln);
}

/* coalesce contiguous finishing prefill rows (always contiguous on reads_apart Phase 2) into one GPU sync per group */
static void finish_prefill_batch(Multi *m, Lane *const *bl, const uint32_t *rows, uint32_t nb, double done_ms)
{
  Server *sv = m->sv;
  Lane *fin[OSMOS_MAX_RUNS];
  uint32_t frow[OSMOS_MAX_RUNS], nf = 0;
  for (uint32_t i = 0; i < nb; i++)
    if (bl[i]->c->held.n >= bl[i]->g.n)
      fin[nf] = bl[i], frow[nf] = rows[i], nf++;
  if (!nf)
    return;
  int32_t picks[OSMOS_MAX_RUNS] = {0};
  bool picked[OSMOS_MAX_RUNS] = {false};
  for (uint32_t j = 0; j < nf;)
  {
    const bool sampled = osmos_sampled(&fin[j]->g.samp);
    uint32_t end = j + 1;
    while (end < nf && frow[end] == frow[j] + (end - j) && osmos_sampled(&fin[end]->g.samp) == sampled &&
           (!sampled || multi_same_samp_params(&fin[j]->g.samp, &fin[end]->g.samp)))
      end++;
    const uint32_t cnt = end - j;
    if (!sampled)
    {
      char gerr[OSMOS_ERR] = "";
      if (osmos_greedy(sv->e, frow[j], cnt, picks + j, gerr))
        for (uint32_t q = j; q < end; q++)
          picked[q] = true;
    }
    else if (cnt > 1)
    {
      uint64_t rseeds[OSMOS_MAX_RUNS], rpos[OSMOS_MAX_RUNS];
      for (uint32_t q = 0; q < cnt; q++)
        rseeds[q] = fin[j + q]->g.samp.seed, rpos[q] = (uint64_t)fin[j + q]->c->held.n;
      char serr[OSMOS_ERR] = "";
      if (osmos_sample_rows(sv->e, frow[j], cnt, &fin[j]->g.samp, rseeds, rpos, picks + j, serr))
        for (uint32_t q = j; q < end; q++)
          picked[q] = true;
    }
    j = end;
  }
  for (uint32_t j = 0; j < nf; j++)
  {
    finish_prefill_one(m, fin[j], frow[j], picked[j], picks[j], done_ms);
    if (m->fatal)
      return;
  }
  (void)multi_flush(m);
}

void multi_prefill_piece(Multi *m)
{
  Server *sv = m->sv;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t n_ans = multi_count_state(m, ANSWERING), reach = multi_pages_reachable(m);
  const uint32_t budget = multi_piece_budget(m, n_ans);
  int oldest = -1;
  const int pick = pick_reading_lane(m, pt, reach, n_ans, budget, &oldest);
  if (pick < 0)
    return;
  Lane *bl[OSMOS_MAX_RUNS];
  uint32_t bk[OSMOS_MAX_RUNS], bneed[OSMOS_MAX_RUNS];
  bool in_batch[OSMOS_MAX_LANES] = {false};
  bl[0] = &m->lane[pick];
  in_batch[pick] = true;
  uint32_t k0 = multi_piece_len(m, bl[0], pt, reach, n_ans, budget);
  if (!k0)
  {
    const uint32_t rem0 = bl[0]->g.n - bl[0]->c->held.n;
    k0 = rem0 < budget ? rem0 : budget;
  }
  bk[0] = k0;
  bneed[0] = m->kv_pages ? multi_piece_need_k(bl[0], k0, pt) : 0;
  uint32_t nb = 1, total_tok = k0, total_need = bneed[0];
  uint32_t n_fin = bl[0]->c->held.n + k0 == bl[0]->g.n ? 1u : 0u;
  bool has_oldest = oldest < 0 || pick == oldest;

  const uint32_t batch_budget =
      (osmos_block(sv->e) && sv->read_batch_cap && budget > sv->read_batch_cap) ? sv->read_batch_cap : budget;
  const bool primary_batchable =
      !lane_has_pending_mark(bl[0], k0) && !(bl[0]->g.n_img && conv_piece_has_images(&bl[0]->g, bl[0]->c->held.n, k0));
  if (primary_batchable && total_tok < batch_budget)
  {
    while (nb < OSMOS_MAX_RUNS && n_fin < sv->round_tokens)
    {
      const uint32_t rem_budget = batch_budget - total_tok;
      int best_j = -1;
      uint32_t best_rem = UINT32_MAX, best_need = 0;
      for (int j = 0; j < m->n; j++)
      {
        if (in_batch[j] || m->lane[j].st != READING)
          continue;
        if (!has_oldest && j != oldest && m->short_streak >= SERVE_SHORT_STREAK_MAX)
          continue;
        const Lane *cand = &m->lane[j];
        const uint32_t rem_j = cand->g.n - cand->c->held.n;
        if (!rem_j || rem_j > rem_budget)
          continue;
        if (lane_has_pending_mark(cand, rem_j))
          continue;
        if (cand->g.n_img && conv_piece_has_images(&cand->g, cand->c->held.n, rem_j))
          continue;
        const uint32_t add_need = m->kv_pages ? multi_piece_need_k(cand, rem_j, pt) : 0;
        if (m->kv_pages && total_need + add_need + n_ans > reach)
          continue;
        if (best_j < 0 || rem_j < best_rem || (rem_j == best_rem && cand->used < m->lane[best_j].used))
          best_j = j, best_rem = rem_j, best_need = add_need;
      }
      if (best_j < 0)
        break;
      in_batch[best_j] = true;
      bl[nb] = &m->lane[best_j], bk[nb] = best_rem, bneed[nb] = best_need;
      nb++, total_tok += best_rem, total_need += best_need, n_fin++;
      if (best_j == oldest)
        has_oldest = true, m->short_streak = 0;
      else if (!has_oldest)
        m->short_streak++;
    }
    /* Phase 2: partial-chunk multi-lane prefill packing — when budget remains after packing all whole-finishing lanes,
       piggyback partial chunks of queued multi-chunk READING lanes to amortize weight sweeps (always on streamed
       models where every sweep pays full NVMe/RAM I/O; on resident models only when total_tok is in [64, 256] so tiny
       turns <64 tok keep instant TTFT and already-saturated >=256 tok tails preserve SRPT sequential completion).
       discrete GPUs only: on Strix Halo a queued short turn waited 5-7x longer for its first token behind the piece
       (150 tok on Qwen4-35B: 0.20 s -> 0.95 s), the long prompt done at most 3% sooner. */
    if (sv->discrete && total_tok < batch_budget && nb < OSMOS_MAX_RUNS &&
        (!sv->whole || (total_tok >= 64u && total_tok <= 256u)))
    {
      while (total_tok < batch_budget && nb < OSMOS_MAX_RUNS)
      {
        const uint32_t rem_budget = batch_budget - total_tok;
        int best_j = -1;
        uint32_t best_rem = UINT32_MAX, best_k = 0, best_need = 0;
        for (int j = 0; j < m->n; j++)
        {
          if (in_batch[j] || m->lane[j].st != READING)
            continue;
          if (!has_oldest && j != oldest && m->short_streak >= SERVE_SHORT_STREAK_MAX)
            continue;
          const Lane *cand = &m->lane[j];
          const uint32_t held = cand->c->held.n, rem_j = cand->g.n - held;
          if (!rem_j)
            continue;
          uint32_t k_part = multi_piece_len(m, cand, pt, reach, total_need + n_ans, rem_budget);
          if (!k_part)
            continue;
          if (k_part >= rem_j && n_fin >= sv->round_tokens)
          {
            if (rem_j <= 1)
              continue;
            k_part = rem_j - 1;
          }
          const uint32_t stop = conv_prompt_end(cand->c, cand->g.n, cand->g.mark);
          if (stop < cand->g.n && held + k_part >= stop)
          {
            if (stop <= held + 1)
              continue;
            k_part = stop - held - 1;
          }
          if (!k_part || (cand->g.n_img && conv_piece_has_images(&cand->g, held, k_part)))
            continue;
          const uint32_t add_need = m->kv_pages ? multi_piece_need_k(cand, k_part, pt) : 0;
          if (m->kv_pages && total_need + add_need + n_ans > reach)
            continue;
          if (best_j < 0 || rem_j < best_rem || (rem_j == best_rem && cand->used < m->lane[best_j].used))
            best_j = j, best_rem = rem_j, best_k = k_part, best_need = add_need;
        }
        if (best_j < 0)
          break;
        in_batch[best_j] = true;
        bl[nb] = &m->lane[best_j], bk[nb] = best_k, bneed[nb] = best_need;
        nb++, total_tok += best_k, total_need += best_need;
        if (m->lane[best_j].c->held.n + best_k == m->lane[best_j].g.n)
          n_fin++;
        if (best_j == oldest)
          has_oldest = true, m->short_streak = 0;
        else if (!has_oldest)
          m->short_streak++;
      }
    }
  }

  if (total_need)
  {
    uint32_t free_p = multi_reclaim_idle(m, total_need + n_ans, -1);
    while (!m->fatal && !n_ans && free_p < total_need && nb == 1 && multi_preempt_reading(m, bl[0]->used))
      free_p = multi_kv_free(m, NULL);
    if (m->fatal)
      return;
  }

  if (nb == 1)
  {
    Lane *ln = bl[0];
    const uint32_t n = ln->g.n, end = ln->c->held.n + bk[0];
    uint32_t row = 0;
    for (;;)
    {
      if (conv_read(ln->c, sv, &ln->g, end - ln->c->held.n, n, ln->g.mark, ln->g.spec, &row))
        break;
      if (osmos_kv_full(sv->e))
      {
        if (multi_reclaim_any(m, !n_ans, ln->used))
          continue;
        if (m->fatal)
          return;
        if (n_ans)
        {
          osmos_clear(ln->c->err);
          return;
        }
        osmos_fail(ln->c->err, "KV cache pool full");
      }
      lane_fail(m, ln);
      return;
    }
    const double done_ms = now_ms();
    emit_pp(m, ln, n, done_ms - ln->t0);
    if (ferror(stdout) && !multi_flush(m))
      return;
    if (ln->c->held.n < n)
      return;
    finish_prefill_one(m, ln, row, false, 0, done_ms);
    (void)multi_flush(m);
    return;
  }

  uint32_t ends[OSMOS_MAX_RUNS], rows[OSMOS_MAX_RUNS];
  for (uint32_t i = 0; i < nb; i++)
    ends[i] = bl[i]->c->held.n + bk[i];
  char berr[OSMOS_ERR] = "";
  for (;;)
  {
    Conv *cs[OSMOS_MAX_RUNS];
    const Gen *gs[OSMOS_MAX_RUNS];
    uint32_t rem_k[OSMOS_MAX_RUNS];
    for (uint32_t i = 0; i < nb; i++)
      cs[i] = bl[i]->c, gs[i] = &bl[i]->g, rem_k[i] = ends[i] - bl[i]->c->held.n;
    if (conv_read_batch(cs, gs, rem_k, nb, sv, rows, berr))
      break;
    if (osmos_kv_full(sv->e))
    {
      /* never preempt within a batch: a member could be the victim, its ids then gone (one lane may, as above) */
      if (multi_reclaim_any(m, !n_ans && nb == 1, bl[0]->used))
        continue;
      if (m->fatal)
        return;
      if (nb > 1)
      {
        nb = 1;
        continue;
      }
      if (n_ans)
        return;
      snprintf(berr, sizeof berr, "KV cache pool full");
    }
    for (uint32_t i = 0; i < nb; i++)
    {
      snprintf(bl[i]->c->err, sizeof bl[i]->c->err, "%s", berr[0] ? berr : "prefill failed");
      lane_fail(m, bl[i]);
      if (m->fatal)
        return;
    }
    return;
  }
  const double done_ms = now_ms();
  for (uint32_t i = 0; i < nb; i++)
    emit_pp_q(m, bl[i], bl[i]->g.n, done_ms - bl[i]->t0);
  if (!multi_flush(m))
    return;
  finish_prefill_batch(m, bl, rows, nb, done_ms);
}
