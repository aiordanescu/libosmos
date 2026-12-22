/* libevt-driven multi-conversation server loop: command dispatch, circular wait deque,
   prefix-aware lane admission, fair prefill/decode interleaving, and clean shutdown (multi.h) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "libevt/runtime/context.h"
#include "multi.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"

#define SERVE_WAIT_MAX 4096
#define SERVE_IMG_EXTRA_LANES 16u /* extra queued api connections staging images before GEN */

static void turn(void *scope);

static bool grow_wait_deque(Multi *m)
{
  if (m->nwait < m->capwait)
    return true;
  const int ncap = m->capwait ? 2 * m->capwait : 16;
  Gen *nw = malloc((size_t)ncap * sizeof *nw);
  if (!nw)
    return false;
  for (int i = 0; i < m->nwait; i++)
    nw[i] = m->wait[(m->wait_head + i) % m->capwait];
  free(m->wait);
  m->wait = nw, m->wait_head = 0, m->capwait = ncap;
  return true;
}

bool multi_wait_push_back(Multi *m, const Gen *g)
{
  if (!grow_wait_deque(m))
    return false;
  m->wait[(m->wait_head + m->nwait) % m->capwait] = *g;
  m->nwait++;
  return true;
}

bool multi_wait_push_front(Multi *m, const Gen *g)
{
  if (!grow_wait_deque(m))
    return false;
  m->wait_head = (m->wait_head + m->capwait - 1) % m->capwait;
  m->wait[m->wait_head] = *g;
  m->nwait++;
  return true;
}

Gen multi_wait_pop_front(Multi *m)
{
  Gen g = m->wait[m->wait_head];
  m->wait_head = (m->wait_head + 1) % m->capwait;
  m->nwait--;
  if (!m->nwait)
    m->wait_head = 0;
  return g;
}

Gen *multi_wait_at(Multi *m, int pos) { return &m->wait[(m->wait_head + pos) % m->capwait]; }

void multi_wait_remove_at(Multi *m, int pos)
{
  for (int i = pos; i + 1 < m->nwait; i++)
    *multi_wait_at(m, i) = *multi_wait_at(m, i + 1);
  m->nwait--;
  if (!m->nwait)
    m->wait_head = 0;
}

void multi_fatal(Multi *m, const char *why)
{
  if (!m->fatal)
  {
    m->fatal = true;
    out("FATAL %s\n", why && *why ? why : "fatal engine error");
  }
  images_drop_all(&m->sv->img);
  stdin_reader_signal_stop(&m->reader);
  engine_stop(m->evt);
}

bool multi_flush(Multi *m)
{
  if (out_flush())
    return true;
  m->stdout_closed = true;
  stdin_reader_signal_stop(&m->reader);
  engine_stop(m->evt);
  return false;
}

static void queue_turn(Multi *m)
{
  if (m->turn_queued || m->fatal || m->stdout_closed || engine_stopped(m->evt))
    return;
  Context *ctx = context_create(m, turn);
  m->turn_queued = ctx && engine_add(m->evt, ctx, PRIO_TURN) != 0;
  if (!m->turn_queued)
  {
    context_destroy(ctx);
    if (!engine_stopped(m->evt))
      multi_fatal(m, "out of memory (scheduler turn queue)");
  }
}

void lane_finish_q(Multi *m, Lane *ln, const char *why)
{
  const double prompt_ms = ln->st == ANSWERING ? ln->t1 - ln->t0 : now_ms() - ln->t0;
  const double decode_ms = ln->st == ANSWERING ? now_ms() - ln->t1 : 0.0;
  emit_done_q(m, ln->g.rid, ln->produced, ln->g.n, prompt_ms, decode_ms, why, ln->accepted, ln->drafted, ln->reused);
  gen_free(&ln->g);
  ln->st = IDLE, ln->t_emitted = false;
}

void lane_finish(Multi *m, Lane *ln, const char *why)
{
  lane_finish_q(m, ln, why);
  (void)multi_flush(m);
}

void lane_fail(Multi *m, Lane *ln)
{
  emit_err(m, true, ln->g.rid, ln->c->err);
  gen_free(&ln->g);
  ln->st = IDLE, ln->t_emitted = false, ln->used = 0;
  char fwhy[OSMOS_ERR] = "";
  if (!conv_failed(ln->c, m->sv, fwhy))
    multi_fatal(m, fwhy);
}

bool multi_emit_pending(Multi *m, Lane *ln)
{
  emit_tok_q(m, ln, ln->t), ln->produced++;
  if (server_eos(m->sv, ln->t))
    return lane_finish_q(m, ln, "stop"), false;
  if (ln->produced >= ln->limit || (uint32_t)oseq_position(ln->c->s) + 1 >= m->sv->max_ctx)
    return lane_finish_q(m, ln, "length"), false;
  ln->t_emitted = true;
  return true;
}

static int pick_lane(const Multi *m, const Gen *g)
{
  int best = -1, empty = -1, lru = -1;
  uint32_t reach = 0;
  for (int i = 0; i < m->n; i++)
  {
    const Lane *ln = &m->lane[i];
    if (ln->st != IDLE)
      continue;
    if (!ln->c->held.n)
    {
      if (empty < 0)
        empty = i;
    }
    else if (ln->c->held.n > reach)
    {
      const uint32_t r = conv_reach(ln->c, m->sv, g->ids, g->n);
      if (r > reach)
        reach = r, best = i;
    }
    if (lru < 0 || ln->used < m->lane[lru].used)
      lru = i;
  }
  if (best >= 0)
  {
    /* if Slots holds a strictly longer prefix than the best warm lane, conv_continue will discard that lane anyway:
       prefer an already-empty lane (or LRU) so we keep the warm lane alive */
    uint32_t slot_len = 0;
    if (m->sv->slots && g->n > 1 && slots_find(m->sv->slots, g->ids, g->n - 1, reach, &slot_len) >= 0)
      return empty >= 0 ? empty : lru;
    return best;
  }
  return empty >= 0 ? empty : lru;
}

static void admit(Multi *m, int i, Gen *g)
{
  Lane *ln = &m->lane[i];
  osmos_clear(ln->c->err);
  ln->g = *g, ln->st = READING, ln->t_emitted = false, ln->produced = ln->accepted = ln->drafted = 0;
  ln->t0 = now_ms(), ln->t1 = ln->t0, ln->used = ++m->clock;
  ln->limit = g->max_new > 0 ? g->max_new : (long long)m->sv->max_ctx - g->n;
  if (!conv_continue(ln->c, m->sv, g->ids, g->n))
  {
    lane_fail(m, ln);
    return;
  }
  ln->reused = ln->c->held.n;
  for (int k = 0; k < m->n; k++)
  {
    const Lane *o = &m->lane[k];
    if (k != i && o->st == READING)
      conv_share_with(ln->c, m->sv, o->g.ids, o->g.n, g->ids, g->n);
    else if (k != i)
      conv_share_with(ln->c, m->sv, o->c->held.v, o->c->held.n, g->ids, g->n);
  }
  if (!oseq_prompt(ln->c->s, conv_prompt_end(ln->c, g->n, g->mark)))
  {
    osmos_fail(ln->c->err, "the prompt's end not past the conversation's");
    lane_fail(m, ln);
  }
}

static void admit_waiting(Multi *m)
{
  while (m->nwait && !m->fatal && !m->stdout_closed)
  {
    const Gen *front = multi_wait_at(m, 0);
    const int i0 = pick_lane(m, front);
    if (i0 >= 0 && multi_can_admit(m, front, i0))
    {
      m->wait_backfill_streak = 0;
      Gen g = multi_wait_pop_front(m);
      admit(m, i0, &g);
      continue;
    }
    if (m->wait_backfill_streak >= SERVE_SHORT_STREAK_MAX)
      return;
    int picked_pos = -1, picked_lane = -1;
    for (int pos = 1; pos < m->nwait; pos++)
    {
      const Gen *cand = multi_wait_at(m, pos);
      const int ic = pick_lane(m, cand);
      if (ic >= 0 && multi_can_admit(m, cand, ic))
      {
        picked_pos = pos, picked_lane = ic;
        break;
      }
    }
    if (picked_pos < 0)
      return;
    m->wait_backfill_streak++;
    Gen g = *multi_wait_at(m, picked_pos);
    multi_wait_remove_at(m, picked_pos);
    admit(m, picked_lane, &g);
  }
}

static Lane *lane_of(Multi *m, long long rid)
{
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st != IDLE && m->lane[i].g.rid == rid)
      return &m->lane[i];
  return NULL;
}

static bool waiting_rid(Multi *m, long long rid)
{
  for (int k = 0; k < m->nwait; k++)
    if (multi_wait_at(m, k)->rid == rid)
      return true;
  return false;
}

static void stop_lanes(Multi *m, bool all, long long rid, bool drop_wait)
{
  for (int i = 0; i < m->n; i++)
  {
    Lane *ln = &m->lane[i];
    if (ln->st == IDLE || (!all && ln->g.rid != rid))
      continue;
    if (ln->st == READING && !conv_cancel_read(ln->c, m->sv))
    {
      char fwhy[OSMOS_ERR] = "";
      if (!conv_failed(ln->c, m->sv, fwhy))
        multi_fatal(m, fwhy);
    }
    lane_finish(m, ln, "cancel");
  }
  for (int k = 0; drop_wait && k < m->nwait;)
  {
    Gen *w = multi_wait_at(m, k);
    if (all || w->rid == rid)
    {
      emit_done_q(m, w->rid, 0, w->n, 0.0, 0.0, "cancel", 0, 0, 0);
      (void)multi_flush(m);
      gen_free(w);
      multi_wait_remove_at(m, k);
    }
    else
      k++;
  }
}

static void cmd_gen_parsed(Multi *m, Gen *g)
{
  char ierr[OSMOS_ERR] = "";
  uint32_t total_p = 0;
  multi_kv_free(m, &total_p);
  const bool dup_rid = m->framed && g->has_rid && (lane_of(m, g->rid) || waiting_rid(m, g->rid));
  const char *bad = m->framed && !g->has_rid ? "this engine runs several conversations: GEN needs rid=<id>"
                    : dup_rid ? "a rid already running"
                    : g->spec > 0 && !osmos_block(m->sv->e) ? "spec=1 without a drafter (--dspark)"
                    : g->n >= m->sv->max_ctx ? "a prompt past the context"
                    : total_p && kv_pages_for((uint64_t)g->n + 1, multi_kv_page_tokens(m)) > total_p
                        ? "a prompt past the KV cache pool (its answer's first token included)"
                        : NULL;
  if (bad)
  {
    emit_err(m, g->has_rid, g->rid, bad);
    if (!dup_rid && (!m->framed || g->has_rid))
      images_drop(&m->sv->img, m->framed ? g->rid : -1);
    gen_free(g);
    return;
  }
  if ((g->n_img || m->sv->img.n) &&
      (!images_take(&m->sv->img, m->framed ? g->rid : -1, g, ierr) || !gen_keys(g, ierr, sizeof ierr)))
  {
    emit_err(m, g->has_rid, g->rid, ierr);
    gen_free(g);
    return;
  }
  g->spec = server_spec(m->sv, g);
  const int i = !m->nwait ? pick_lane(m, g) : -1;
  if (i >= 0 && multi_can_admit(m, g, i))
    admit(m, i, g);
  else if (m->nwait >= SERVE_WAIT_MAX || !multi_wait_push_back(m, g))
  {
    emit_err(m, true, g->rid, m->nwait >= SERVE_WAIT_MAX ? "wait queue full" : "out of memory");
    gen_free(g);
  }
}

static void cmd_gen(Multi *m, char *line)
{
  Gen g;
  char why[256];
  if (!gen_parse(line, &g, why, sizeof why))
  {
    emit_err(m, g.has_rid, g.rid, why);
    if ((!m->framed || g.has_rid) && (!m->framed || (!lane_of(m, g.rid) && !waiting_rid(m, g.rid))))
      images_drop(&m->sv->img, m->framed ? g.rid : -1);
    return;
  }
  cmd_gen_parsed(m, &g);
}

static void cmd_img(Multi *m, char *line)
{
  ImgCmd ic;
  char why[256] = "", err[OSMOS_ERR] = "";
  const bool parsed = img_parse(line, &ic, why, sizeof why);
  OsmosImage im;
  const char *bad = !parsed ? why
                    : m->framed != ic.has_rid
                        ? (m->framed ? "this engine runs several conversations: IMG needs rid=<id>"
                                     : "IMG's rid= is a --parallel engine's")
                    : m->framed && (lane_of(m, ic.rid) || waiting_rid(m, ic.rid)) ? "a rid already running"
                                                                                  : NULL;
  if (!bad && !images_give(&m->sv->img, m->framed ? ic.rid : -1, ic.hash, ic.path, m->sv->embd, &im, err))
    bad = err;
  if (bad)
    emit_err(m, ic.has_rid, ic.rid, bad);
  else
    emit_img(m, ic.has_rid, ic.rid, ic.hash_hex, &im);
}

void multi_on_line(void *scope)
{
  LineEv *ev = scope;
  Multi *m = ev->m;
  const LineKind kind = ev->kind;
  const bool has_rid = ev->has_rid;
  const long long rid = ev->rid;
  char *line = ev->line;
  Gen gen = ev->gen;
  stdin_reader_release_ev(&m->reader, ev);
  free(ev);
  if (kind == LINE_QUIT || stdin_reader_sig_stopped(&m->reader))
  {
    if (kind == LINE_GEN)
      gen_free(&gen);
    stop_lanes(m, true, 0, true);
    images_drop_all(&m->sv->img);
    stdin_reader_signal_stop(&m->reader);
    engine_stop(m->evt);
    free(line);
    return;
  }
  if (kind == LINE_GEN)
    cmd_gen_parsed(m, &gen);
  else if (kind == LINE_ERR)
  {
    emit_err(m, has_rid, rid, line ? line : "command error");
    if ((!m->framed || has_rid) && (!m->framed || (!lane_of(m, rid) && !waiting_rid(m, rid))))
      images_drop(&m->sv->img, m->framed ? rid : -1);
  }
  else if (!strcmp(line, "STOP"))
    stop_lanes(m, true, 0, true), images_drop_all(&m->sv->img);
  else if (!strncmp(line, "STOP ", 5))
  {
    long long srid = 0;
    if (!m->framed)
      emit_err(m, false, 0, "STOP takes no arguments in unframed mode");
    else if (gen_rid(line + 5, &srid))
      stop_lanes(m, false, srid, true), images_drop(&m->sv->img, srid);
    else
      emit_err(m, false, 0, "STOP's rid not a whole number");
  }
  else if (!strncmp(line, "GEN ", 4))
    cmd_gen(m, line);
  else if (!strncmp(line, "IMG ", 4))
    cmd_img(m, line);
  else if (*line)
  {
    char safe[33], msg[96];
    size_t k = 0;
    for (; k < 32 && line[k]; k++)
      safe[k] = (unsigned char)line[k] >= 0x20 && (unsigned char)line[k] < 0x7f ? line[k] : '?';
    safe[k] = '\0';
    snprintf(msg, sizeof msg, "unsupported command '%s' (GEN, IMG, STOP and QUIT)", safe);
    emit_err(m, false, 0, msg);
  }
  free(line);
  if (ferror(stdout))
    (void)multi_flush(m);
  queue_turn(m);
}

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

static void finish_prefill_lane(Multi *m, Lane *ln, uint32_t row)
{
  Server *sv = m->sv;
  if (!osmos_sample_batch(sv->e, row, 1, &ln->g.samp, (uint64_t)ln->c->held.n, &ln->t, ln->c->err) ||
      !server_answer(sv, &ln->g.samp, &ln->c->held, NULL, 0, row, &ln->t, ln->c->err))
  {
    lane_fail(m, ln);
    return;
  }
  ln->st = ANSWERING, ln->t1 = now_ms();
  (void)multi_emit_pending(m, ln);
}

static void piece(Multi *m)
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
      (osmos_block(sv->e) && sv->window && sv->window < 2048u && budget > 2048u) ? 2048u : budget;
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
    emit_pp(m, ln, n, now_ms() - ln->t0);
    if (ferror(stdout) && !multi_flush(m))
      return;
    if (ln->c->held.n < n)
      return;
    finish_prefill_lane(m, ln, row);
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
    emit_pp(m, bl[i], bl[i]->g.n, done_ms - bl[i]->t0);
  if (ferror(stdout) && !multi_flush(m))
    return;
  bool any_fin = false;
  for (uint32_t i = 0; i < nb; i++)
  {
    if (bl[i]->c->held.n < bl[i]->g.n)
      continue;
    finish_prefill_lane(m, bl[i], rows[i]);
    any_fin = true;
    if (m->fatal)
      return;
  }
  if (any_fin)
    (void)multi_flush(m);
}

static void turn(void *scope)
{
  Multi *m = scope;
  m->turn_queued = false;
  if (m->fatal || m->stdout_closed || engine_stopped(m->evt))
    return;
  if (stdin_reader_sig_stopped(&m->reader))
  {
    stop_lanes(m, true, 0, true);
    images_drop_all(&m->sv->img);
    stdin_reader_signal_stop(&m->reader);
    engine_stop(m->evt);
    return;
  }
  bool answering = false, reading = false;
  for (int i = 0; i < m->n; i++)
    answering |= m->lane[i].st == ANSWERING, reading |= m->lane[i].st == READING;
  const bool read_ok = reading && (!answering || multi_can_read_piece(m));
  if (answering && (!read_ok || m->last_piece))
    round_all(m), m->last_piece = false;
  else if (reading)
    piece(m), m->last_piece = true;
  if (m->fatal || m->stdout_closed || engine_stopped(m->evt))
    return;
  admit_waiting(m);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st != IDLE)
    {
      queue_turn(m);
      return;
    }
}

int serve_multi_fd(Server *sv, Conv *lanes, int n, bool framed, int in_fd, bool install_signals)
{
  if (n <= 0 || n > OSMOS_MAX_LANES || (uint32_t)n > sv->round_tokens)
    return fprintf(stderr, "osmos-serve: invalid lane count %d (1..%u)\n", n,
                   sv->round_tokens < OSMOS_MAX_LANES ? sv->round_tokens : (uint32_t)OSMOS_MAX_LANES),
           SERVE_SETUP;
  Multi m;
  memset(&m, 0, sizeof m);
  m.reader.wake_rfd = m.reader.wake_wfd = -1; /* (zeroed fds are stdin's: a failure before the reader's init is not
                                                  to tear down fd 0) */
  m.sv = sv, m.n = n, m.framed = framed;
  m.kv_pages = sv->kv_pages, m.kv_page_tokens = sv->kv_page_tokens;
  if (!m.kv_pages && !m.kv_page_tokens)
  {
    OsmosStats st;
    osmos_stats(sv->e, &st);
    m.kv_pages = st.kv_pages, m.kv_page_tokens = st.kv_page_tokens ? st.kv_page_tokens : KV_PAGE_TOKENS;
  }
  m.lane = calloc((size_t)n, sizeof *m.lane);
  m.evt = engine_create(NULL, NULL, 0);
  if (!m.lane || !m.evt || !stdin_reader_init(&m.reader, in_fd, install_signals))
  {
    if (m.reader.wake_rfd >= 0)
      stdin_reader_join_and_destroy(&m.reader);
    engine_destroy(m.evt), free(m.lane);
    return fprintf(stderr, "osmos-serve: the lanes could not be made\n"), SERVE_SETUP;
  }
  for (int i = 0; i < n; i++)
    m.lane[i].c = &lanes[i];
  sv->img.cap_max = ((uint32_t)n + SERVE_IMG_EXTRA_LANES) * GEN_IMAGES_MAX;
  /* start reader BEFORE advertising READY so startup failure never emits a bogus READY */
  if (!stdin_reader_start(&m))
  {
    stdin_reader_join_and_destroy(&m.reader);
    engine_destroy(m.evt), free(m.lane);
    return fprintf(stderr, "osmos-serve: the reader could not start\n"), SERVE_SETUP;
  }
  if (framed)
    out("READY %u stop multi=%d\n", sv->max_ctx, n);
  else
    out("READY %u stop\n", sv->max_ctx);
  engine_run(m.evt);
  stdin_reader_join_and_destroy(&m.reader);
  for (int i = 0; i < n; i++)
  {
    if (!m.fatal && m.lane[i].st == READING && !conv_cancel_read(m.lane[i].c, sv))
      (void)conv_restart(m.lane[i].c, sv);
    gen_free(&m.lane[i].g);
  }
  for (int k = 0; k < m.nwait; k++)
    gen_free(multi_wait_at(&m, k));
  engine_destroy(m.evt);
  free(m.lane), free(m.wait);
  if (m.fatal)
    return SERVE_FATAL;
  if (m.stdout_closed || m.reader.oom_error || m.reader.io_error)
  {
    if (m.reader.oom_error)
      fprintf(stderr, "osmos-serve: stdin reader out of memory\n");
    else if (m.reader.io_error)
      fprintf(stderr, "osmos-serve: stdin read error\n");
    return SERVE_CUT;
  }
  return SERVE_OK;
}

int serve_multi(Server *sv, Conv *lanes, int n, bool framed)
{
  return serve_multi_fd(sv, lanes, n, framed, STDIN_FILENO, true);
}
