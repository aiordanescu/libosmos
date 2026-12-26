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

static size_t gen_mem_bytes(const Gen *g)
{
  size_t b = (size_t)g->n * sizeof *g->ids + (size_t)g->n_img * sizeof *g->img;
  for (uint32_t i = 0; i < g->n_img; i++)
  {
    bool dup = false;
    for (uint32_t j = 0; j < i; j++)
      if (g->img[j].rows_ref && g->img[j].rows_ref == g->img[i].rows_ref)
        dup = true;
    if (!dup)
      b += (size_t)g->img[i].im.rows * (size_t)g->img[i].im.embd * sizeof(float);
  }
  return b;
}

static bool grow_wait_deque(Multi *m)
{
  if (m->nwait < m->capwait)
    return true;
  const int ncap = m->capwait ? 2 * m->capwait : 16;
  WaitEntry *nw = malloc((size_t)ncap * sizeof *nw);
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
  m->wait[(m->wait_head + m->nwait) % m->capwait] = (WaitEntry){*g, 0.0};
  m->nwait++;
  m->wait_bytes += gen_mem_bytes(g);
  return true;
}

bool multi_wait_push_front_t0(Multi *m, const Gen *g, double t0)
{
  if (!grow_wait_deque(m))
    return false;
  m->wait_head = (m->wait_head + m->capwait - 1) % m->capwait;
  m->wait[m->wait_head] = (WaitEntry){*g, t0};
  m->nwait++;
  m->wait_bytes += gen_mem_bytes(g);
  return true;
}

Gen multi_wait_pop_front_t0(Multi *m, double *t0_out)
{
  WaitEntry we = m->wait[m->wait_head];
  const size_t b = gen_mem_bytes(&we.g);
  m->wait_bytes = m->wait_bytes >= b ? m->wait_bytes - b : 0;
  m->wait_head = (m->wait_head + 1) % m->capwait;
  m->nwait--;
  if (!m->nwait)
    m->wait_head = 0;
  if (t0_out)
    *t0_out = we.t0;
  return we.g;
}

Gen *multi_wait_at(Multi *m, int pos) { return &m->wait[(m->wait_head + pos) % m->capwait].g; }

double multi_wait_t0_at(const Multi *m, int pos) { return m->wait[(m->wait_head + pos) % m->capwait].t0; }

void multi_wait_remove_at(Multi *m, int pos)
{
  const size_t b = gen_mem_bytes(multi_wait_at(m, pos));
  m->wait_bytes = m->wait_bytes >= b ? m->wait_bytes - b : 0;
  if (pos == 0)
  {
    m->wait_head = (m->wait_head + 1) % m->capwait;
    m->nwait--;
    if (!m->nwait)
      m->wait_head = 0;
    return;
  }
  for (int i = pos; i + 1 < m->nwait; i++)
    m->wait[(m->wait_head + i) % m->capwait] = m->wait[(m->wait_head + i + 1) % m->capwait];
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
  ln->st = IDLE;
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
  ln->st = IDLE, ln->used = 0;
  char fwhy[OSMOS_ERR] = "";
  if (!conv_failed(ln->c, m->sv, fwhy))
    multi_fatal(m, fwhy);
}

void lane_think_on_emit(Lane *ln, int32_t tok)
{
  if (ln->think_st == THINK_IN)
  {
    if (tok == ln->g.think_close)
    {
      ln->think_st = ln->g.think_multi ? THINK_WAIT : THINK_OFF;
      ln->think_match = 0;
      return;
    }
    if (++ln->think_count >= ln->g.think_budget)
    {
      ln->think_st = THINK_FORCE;
      ln->think_force_pos = 0;
      ln->think_use_force2 = ln->g.think_multi && ln->think_forced_once;
    }
    return;
  }
  if (ln->think_st == THINK_WAIT)
  {
    const int32_t *op = ln->g.think_open;
    const uint8_t on = ln->g.n_think_open;
    if (!on)
      return;
    uint8_t k = ln->think_match;
    while (k > 0 && op[k] != tok)
    {
      uint8_t p = k - 1;
      while (p > 0 && memcmp(op, op + (k - p), (size_t)p * sizeof *op) != 0)
        p--;
      k = p;
    }
    if (op[k] == tok)
      k++;
    if (k == on)
    {
      ln->think_match = 0;
      if (ln->think_count >= ln->g.think_budget)
      {
        ln->think_st = THINK_FORCE;
        ln->think_force_pos = 0;
        ln->think_use_force2 = ln->g.think_multi && ln->think_forced_once;
      }
      else
        ln->think_st = THINK_IN;
    }
    else
      ln->think_match = k;
  }
}

bool multi_emit_forced(Multi *m, Lane *ln)
{
  emit_tok_q(m, ln, ln->t), ln->produced++;
  if (server_eos(m->sv, ln->t))
    return lane_finish_q(m, ln, "stop"), false;
  if (ln->produced >= ln->limit || (uint32_t)oseq_position(ln->c->s) + 1 >= m->sv->max_ctx)
    return lane_finish_q(m, ln, "length"), false;
  return true;
}

bool multi_emit_pending(Multi *m, Lane *ln)
{
  if (!multi_emit_forced(m, ln))
    return false;
  lane_think_on_emit(ln, ln->t);
  return true;
}

static bool pick_lane(const Multi *m, const Gen *g, LaneMatch *out)
{
  *out = (LaneMatch){-1, 0, -1, 0};
  const bool no_cache = m->sv->no_cache_prompt || g->no_cache;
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
    else if (!no_cache && ln->c->held.n > reach)
    {
      const uint32_t r = conv_reach(ln->c, m->sv, g->ids, g->n);
      if (r > reach)
        reach = r, best = i;
    }
    if (lru < 0 || ln->used < m->lane[lru].used)
      lru = i;
  }
  if (lru < 0)
    return false;
  uint32_t slot_len = 0;
  const int64_t sid =
      (!no_cache && m->sv->slots && g->n > 1) ? slots_find(m->sv->slots, g->ids, g->n - 1, reach, &slot_len) : -1;
  /* an empty lane rather than a rollback over a conversation Slots would not keep */
  const Conv *bc = best >= 0 ? m->lane[best].c : NULL;
  const bool loses = bc && conv_drops_prompt(bc, reach) && !slots_keeps(m->sv->slots, bc->held.n);
  if (best >= 0 && sid < 0 && !(loses && empty >= 0))
  {
    *out = (LaneMatch){best, reach, -1, 0};
    return true;
  }
  /* Slots has a strictly longer prefix than any warm lane (or no warm lane to take): prefer an empty or LRU lane */
  const int chosen = empty >= 0 ? empty : lru;
  *out = (LaneMatch){chosen, 0, sid, sid >= 0 ? slot_len : 0};
  return true;
}

static void admit(Multi *m, const LaneMatch *lm, Gen *g, double saved_t0)
{
  Lane *ln = &m->lane[lm->lane];
  osmos_clear(ln->c->err);
  ln->g = *g, ln->st = READING, ln->produced = ln->accepted = ln->drafted = 0;
  ln->think_st = g->think_budget > 0 ? (g->n_think_open > 0 ? THINK_WAIT : THINK_IN) : THINK_OFF;
  ln->think_count = 0, ln->think_match = 0, ln->think_force_pos = 0;
  ln->think_forced_once = false, ln->think_use_force2 = false;
  const double now = now_ms();
  ln->t0 = saved_t0 > 0.0 ? saved_t0 : now;
  ln->t1 = now, ln->used = ++m->clock;
  ln->limit = g->max_new > 0 ? g->max_new : (long long)m->sv->max_ctx - g->n;
  const bool no_cache = m->sv->no_cache_prompt || g->no_cache;
  if (no_cache)
  {
    conv_set_aside(ln->c, m->sv);
    ln->c->via = "none";
    if (!conv_restart(ln->c, m->sv))
    {
      lane_fail(m, ln);
      return;
    }
    ln->c->no_cache = true;
  }
  else
  {
    if (!conv_continue_match(ln->c, m->sv, g->ids, g->n, true, lm->slot_id, lm->slot_len))
    {
      lane_fail(m, ln);
      return;
    }
    for (int k = 0; k < m->n; k++)
    {
      const Lane *o = &m->lane[k];
      if (k == lm->lane || o->c->no_cache)
        continue;
      if (o->st == READING)
        conv_share_with(ln->c, m->sv, o->g.ids, o->g.n, g->ids, g->n);
      else
        conv_share_with(ln->c, m->sv, o->c->held.v, o->c->held.n, g->ids, g->n);
    }
  }
  if (!conv_prompt(ln->c, m->sv, g->n, g->mark))
  {
    lane_fail(m, ln);
    return;
  }
  ln->reused = ln->c->held.n;
}

/* admit waiting requests into IDLE lanes; pace synchronous disk slot loads to at most `max_admit` per decode round
   (0: unlimited) while allowing fast in-memory IDLE admissions to coalesce into the next interleaved prefill batch */
static void admit_waiting(Multi *m, int max_admit)
{
  int io_admitted = 0;
  while (m->nwait && !m->fatal && !m->stdout_closed && (!max_admit || io_admitted < max_admit))
  {
    if (!multi_count_state(m, IDLE))
      return;
    uint32_t avail_p = UINT32_MAX, pt = 0;
    if (m->kv_pages)
    {
      pt = multi_kv_page_tokens(m);
      const uint32_t reach = multi_pages_reachable(m);
      const uint32_t floor_p = multi_committed_reading_pages(m, pt) + multi_count_state(m, ANSWERING);
      if (reach <= floor_p)
        return;
      avail_p = reach - floor_p;
    }
    const Gen *front = multi_wait_at(m, 0);
    if (!m->kv_pages || kv_pages_for((uint64_t)front->n + 1, pt) <= avail_p)
    {
      LaneMatch lm;
      if (pick_lane(m, front, &lm) && multi_can_admit(m, front, &lm))
      {
        m->wait_backfill_streak = 0;
        double saved_t0 = 0.0;
        Gen g = multi_wait_pop_front_t0(m, &saved_t0);
        admit(m, &lm, &g, saved_t0);
        if (lm.slot_id >= 0)
          io_admitted++;
        continue;
      }
    }
    if (m->wait_backfill_streak >= SERVE_SHORT_STREAK_MAX)
      return;
    int picked_pos = -1;
    LaneMatch picked_lm = {0};
    for (int pos = 1; pos < m->nwait; pos++)
    {
      const Gen *cand = multi_wait_at(m, pos);
      if (m->kv_pages && kv_pages_for((uint64_t)cand->n + 1, pt) > avail_p)
        continue;
      LaneMatch lm;
      if (pick_lane(m, cand, &lm) && multi_can_admit(m, cand, &lm))
      {
        picked_pos = pos, picked_lm = lm;
        break;
      }
    }
    if (picked_pos < 0)
      return;
    m->wait_backfill_streak++;
    Gen g = *multi_wait_at(m, picked_pos);
    const double saved_t0 = multi_wait_t0_at(m, picked_pos);
    multi_wait_remove_at(m, picked_pos);
    admit(m, &picked_lm, &g, saved_t0);
    if (picked_lm.slot_id >= 0)
      io_admitted++;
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
  bool emitted = false;
  for (int i = 0; i < m->n; i++)
  {
    Lane *ln = &m->lane[i];
    if (ln->st == IDLE || (!all && ln->g.rid != rid))
      continue;
    if (ln->st == READING && !conv_cancel_read(ln->c, m->sv))
    {
      char fwhy[OSMOS_ERR] = "";
      if (!conv_failed(ln->c, m->sv, fwhy))
      {
        if (emitted)
          (void)multi_flush(m);
        multi_fatal(m, fwhy);
        return; /* FATAL is terminal: never emit DONE after FATAL (serve_multi_fd cleans up ln->g & wait) */
      }
    }
    lane_finish_q(m, ln, "cancel");
    emitted = true;
  }
  for (int k = 0; drop_wait && k < m->nwait;)
  {
    Gen *w = multi_wait_at(m, k);
    if (all || w->rid == rid)
    {
      emit_done_q(m, w->rid, 0, w->n, 0.0, 0.0, "cancel", 0, 0, 0);
      emitted = true;
      gen_free(w);
      multi_wait_remove_at(m, k);
    }
    else
      k++;
  }
  if (emitted)
    (void)multi_flush(m);
}

static bool think_ids_valid(const Server *sv, const Gen *g)
{
  if (!g->think_budget || !sv->vocab)
    return true;
  if (g->think_close < 0 || (uint32_t)g->think_close >= sv->vocab)
    return false;
  if (g->think_ban >= 0 && (uint32_t)g->think_ban >= sv->vocab)
    return false;
  for (uint8_t i = 0; i < g->n_think_open; i++)
    if (g->think_open[i] < 0 || (uint32_t)g->think_open[i] >= sv->vocab)
      return false;
  for (uint8_t i = 0; i < g->n_think_force; i++)
    if (g->think_force[i] < 0 || (uint32_t)g->think_force[i] >= sv->vocab || server_eos(sv, g->think_force[i]))
      return false;
  for (uint8_t i = 0; i < g->n_think_force2; i++)
    if (g->think_force2[i] < 0 || (uint32_t)g->think_force2[i] >= sv->vocab || server_eos(sv, g->think_force2[i]))
      return false;
  return true;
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
                    : !think_ids_valid(m->sv, g) ? "think_* token id past the vocabulary"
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
  /* Always enqueue into m->wait here so PRIO_LINE never blocks active decode on synchronous Slots/GPU I/O;
     turn() paces admission into IDLE lanes interleaved with decode rounds. */
  const size_t wmax = m->wait_bytes_max ? m->wait_bytes_max : SERVE_WAIT_BYTES_MAX;
  const size_t gbytes = gen_mem_bytes(g);
  const bool over_cap = m->nwait >= SERVE_WAIT_MAX || (m->nwait > 0 && gbytes > wmax - (m->wait_bytes < wmax ? m->wait_bytes : wmax));
  if (over_cap || !multi_wait_push_back(m, g))
  {
    emit_err(m, true, g->rid, over_cap ? "wait queue full" : "out of memory");
    gen_free(g);
  }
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
  /* When no lane is actively decoding, admit waiting requests into IDLE lanes BEFORE picking a prefill batch
     so newly arrived sibling requests coalesce into one conv_read_batch call without stalling decode */
  if (!answering && m->nwait)
  {
    admit_waiting(m, 0);
    if (m->fatal || m->stdout_closed || engine_stopped(m->evt))
      return;
    for (int i = 0; i < m->n; i++)
      reading |= m->lane[i].st == READING;
  }
  const bool read_ok = reading && (!answering || multi_can_read_piece(m));
  if (answering && (!read_ok || m->last_piece))
    round_all(m), m->last_piece = false;
  else if (reading)
    multi_prefill_piece(m), m->last_piece = true;
  if (m->fatal || m->stdout_closed || engine_stopped(m->evt))
    return;
  answering = false;
  for (int i = 0; i < m->n; i++)
    answering |= m->lane[i].st == ANSWERING;
  /* Pace new admissions to 1 per decode round while lanes are actively decoding so bursts don't stall decode */
  admit_waiting(m, answering ? 1 : 0);
  if (m->fatal || m->stdout_closed || engine_stopped(m->evt))
    return;
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st != IDLE)
    {
      queue_turn(m);
      return;
    }
  /* Server went idle: reap completed async slot spill buffers promptly */
  slots_poll(m->sv->slots);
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
  m.sv = sv, m.n = n, m.framed = framed, m.wait_bytes_max = SERVE_WAIT_BYTES_MAX;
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
  if (!sv->img.bytes_max)
    sv->img.bytes_max = SERVE_IMG_BYTES_MAX;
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
