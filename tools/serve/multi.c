/* several conversations at once: N lanes, each a conversation; the loop libevt's - stdin's
   lines and the turns are its events, a line outranking a turn. a turn is a round (every answering lane's next token
   in one osmos_batch: a decode step, each token's bits its own) or a piece of one prompt (a step of max_tokens,
   alone: a prompt's step) - never both in one step, so neither changes the other's bits. pieces and rounds take turns;
   a prompt whole in one piece goes ahead of the longer reads (multi.h; the rounds: round.c) */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libevt/runtime/context.h"
#include "multi.h"
#include "osmos/gpu/mm.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/err.h"

typedef struct LineEv
{
  Multi *m;
  char *line;
} LineEv;

static void turn(void *scope);

static void queue_turn(Multi *m)
{
  if (m->turn_queued)
    return;
  Context *ctx = context_create(m, turn);
  m->turn_queued = ctx && engine_add(m->evt, ctx, PRIO_TURN) != 0;
  if (ctx && !m->turn_queued)
    context_destroy(ctx);
}

void lane_tok(const Multi *m, const Lane *ln, int32_t tok)
{
  if (m->framed)
    out("T %lld %d\n", ln->g.rid, tok);
  else
    out("T %d\n", tok);
}

void lane_finish(Multi *m, Lane *ln, const char *why)
{
  const double prompt_ms = ln->st == ANSWERING ? ln->t1 - ln->t0 : now_ms() - ln->t0;
  const double decode_ms = ln->st == ANSWERING ? now_ms() - ln->t1 : 0.0;
  if (m->framed)
    out("DONE %lld %lld %u %.1f %.1f %s %lld %lld %u 0 0\n", ln->g.rid, ln->produced, ln->g.n, prompt_ms, decode_ms,
        why, ln->accepted, ln->drafted, ln->reused);
  else
    out("DONE %lld %u %.1f %.1f %s %lld %lld %u 0 0\n", ln->produced, ln->g.n, prompt_ms, decode_ms, why,
        ln->accepted, ln->drafted, ln->reused);
  free(ln->g.ids);
  ln->g.ids = NULL, ln->st = IDLE;
}

void lane_fail(Multi *m, Lane *ln)
{
  if (m->framed)
    out("ERR %lld %s\n", ln->g.rid, ln->c.err);
  else
    out("ERR %s\n", ln->c.err);
  free(ln->g.ids);
  ln->g.ids = NULL, ln->st = IDLE;
  conv_failed(&ln->c, m->sv);
}

/* the idle lane a request takes: the one whose conversation it continues furthest, else the least recently used
   (its conversation set aside); -1 for none idle */
static int pick_lane(const Multi *m, const Gen *g)
{
  int best = -1, lru = -1;
  uint32_t reach = 0;
  for (int i = 0; i < m->n; i++)
  {
    const Lane *ln = &m->lane[i];
    if (ln->st != IDLE)
      continue;
    const uint32_t r = conv_reach(&ln->c, m->sv, g->ids, g->n);
    if (r > reach)
      reach = r, best = i;
    if (lru < 0 || ln->used < m->lane[lru].used)
      lru = i;
  }
  return best >= 0 ? best : lru;
}

static uint32_t pages_for(uint32_t tokens, uint32_t pt)
{
  return tokens ? (tokens + pt - 1) / pt : 0;
}

uint32_t multi_kv_page_tokens(const Multi *m)
{
  OsmosStats st;
  osmos_stats(m->sv->e, &st);
  return st.kv_page_tokens ? st.kv_page_tokens : KV_PAGE_TOKENS;
}

uint32_t multi_kv_free(const Multi *m, uint32_t *total_out)
{
  OsmosStats st;
  osmos_stats(m->sv->e, &st);
  if (total_out)
    *total_out = st.kv_pages;
  return st.kv_pages > st.kv_used ? st.kv_pages - st.kv_used : 0;
}

static uint32_t count_state(const Multi *m, LaneState st)
{
  uint32_t n = 0;
  for (int i = 0; i < m->n; i++)
    n += m->lane[i].st == st;
  return n;
}

/* uncommitted prompt pages already promised to READING lanes */
static uint32_t committed_reading_pages(const Multi *m, uint32_t pt)
{
  uint32_t sum = 0;
  for (int i = 0; i < m->n; i++)
  {
    const Lane *ln = &m->lane[i];
    if (ln->st != READING)
      continue;
    const uint32_t want = pages_for(ln->g.n, pt), cur = oseq_pages(ln->c.s);
    if (want > cur)
      sum += want - cur;
  }
  return sum;
}

static bool grow_wait(Multi *m)
{
  if (m->nwait < m->capwait)
    return true;
  const int ncap = m->capwait ? 2 * m->capwait : 16;
  Gen *nw = realloc(m->wait, (size_t)ncap * sizeof *m->wait);
  if (!nw)
    return false;
  m->wait = nw, m->capwait = ncap;
  return true;
}

/* Tier 1: evict LRU IDLE lanes holding GPU KV pages (saving to Slots if kept) until free_pages >= want */
uint32_t multi_reclaim_idle(Multi *m, uint32_t want, int skip_lane)
{
  uint32_t free_p = multi_kv_free(m, NULL);
  while (free_p < want)
  {
    int victim = -1;
    for (int i = 0; i < m->n; i++)
    {
      if (i == skip_lane || m->lane[i].st != IDLE || !oseq_pages(m->lane[i].c.s))
        continue;
      if (victim < 0 || m->lane[i].used < m->lane[victim].used)
        victim = i;
    }
    if (victim < 0)
      break;
    Lane *ln = &m->lane[victim];
    const uint32_t had = oseq_pages(ln->c.s);
    conv_set_aside(&ln->c, m->sv);
    if (!conv_restart(&ln->c, m->sv))
      conv_failed(&ln->c, m->sv);
    free_p = multi_kv_free(m, NULL);
    out("NOTE kv-pool: evicted idle lane %d (%u pages freed, %u free)\n", victim, had, free_p);
  }
  return free_p;
}

/* Tier 3: losslessly preempt the youngest READING lane admitted after `after` (0 tokens emitted) back to the front of
   m->wait[] - never one older than the lane it makes room for (0: any) */
bool multi_preempt_reading(Multi *m, uint64_t after)
{
  int victim = -1;
  for (int i = 0; i < m->n; i++)
  {
    if (m->lane[i].st != READING || m->lane[i].used <= after || !oseq_pages(m->lane[i].c.s))
      continue;
    if (victim < 0 || m->lane[i].used > m->lane[victim].used)
      victim = i;
  }
  if (victim < 0 || !grow_wait(m))
    return false;
  Lane *ln = &m->lane[victim];
  const uint32_t had = oseq_pages(ln->c.s);
  if (!conv_cancel_read(&ln->c, m->sv))
    conv_failed(&ln->c, m->sv);
  conv_set_aside(&ln->c, m->sv);
  if (!conv_restart(&ln->c, m->sv))
    conv_failed(&ln->c, m->sv);
  memmove(m->wait + 1, m->wait, (size_t)m->nwait * sizeof *m->wait);
  m->wait[0] = ln->g, m->nwait++;
  ln->g.ids = NULL, ln->st = IDLE;
  out("NOTE kv-pool: preempted reading lane %d rid=%lld (%u pages freed, %u free)\n", victim, m->wait[0].rid, had,
      multi_kv_free(m, NULL));
  return true;
}

/* Tier 1 + Tier 2 admission gate: verify free pages (after reclaiming other IDLE lanes) cover g's prompt plus
   already-committed READING pages and 1 reserve page per ANSWERING lane */
static bool can_admit(Multi *m, const Gen *g, int lane_idx)
{
  uint32_t total_p = 0;
  multi_kv_free(m, &total_p);
  if (!total_p)
    return true;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t want_p = pages_for(g->n, pt);
  const uint32_t had_i = oseq_pages(m->lane[lane_idx].c.s);
  const uint32_t committed = committed_reading_pages(m, pt);
  const uint32_t reserve = count_state(m, ANSWERING);
  const uint32_t target = want_p + committed + reserve;
  const uint32_t need_before = target > had_i ? target - had_i : 0;
  return multi_reclaim_idle(m, need_before, lane_idx) >= need_before;
}

/* a request into lane i: its conversation continued (or another taken back), its prompt read from there */
static void admit(Multi *m, int i, Gen *g)
{
  Lane *ln = &m->lane[i];
  osmos_clear(ln->c.err); /* (osmos/err.h: an earlier request's cause never this one's) */
  ln->g = *g, ln->st = READING, ln->produced = ln->accepted = ln->drafted = 0, ln->t0 = now_ms(), ln->t1 = ln->t0, ln->used = ++m->clock;
  ln->limit = g->max_new > 0 ? g->max_new : (long long)m->sv->max_ctx - g->n;
  if (!conv_continue(&ln->c, m->sv, g->ids, g->n))
  {
    lane_fail(m, ln);
    return;
  }
  ln->reused = ln->c.held.n;
  if (!oseq_prompt(ln->c.s, conv_prompt_end(&ln->c, g->n, g->mark)))
  {
    osmos_fail(ln->c.err, "the prompt's end not past the conversation's");
    lane_fail(m, ln);
  }
}

/* Strict FIFO admission: only ever consider m->wait[0], never jumping smaller requests ahead of it */
static void admit_waiting(Multi *m)
{
  while (m->nwait)
  {
    const int i = pick_lane(m, &m->wait[0]);
    if (i < 0 || !can_admit(m, &m->wait[0], i))
      return;
    Gen g = m->wait[0];
    memmove(m->wait, m->wait + 1, (size_t)--m->nwait * sizeof *m->wait);
    admit(m, i, &g);
  }
}

static Lane *lane_of(Multi *m, long long rid)
{
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st != IDLE && m->lane[i].g.rid == rid)
      return &m->lane[i];
  return NULL;
}

static bool waiting_rid(const Multi *m, long long rid)
{
  for (int k = 0; k < m->nwait; k++)
    if (m->wait[k].rid == rid)
      return true;
  return false;
}

/* STOP: a reading lane's state is not kept (its prompt's end past it: back to its furthest point, conv_cancel_read),
   an answering one's is (to its last fed); drop_wait also cancels queued waiting requests */
static void stop(Multi *m, bool all, long long rid, bool drop_wait)
{
  for (int i = 0; i < m->n; i++)
  {
    Lane *ln = &m->lane[i];
    if (ln->st == IDLE || (!all && ln->g.rid != rid))
      continue;
    if (ln->st == READING)
      conv_cancel_read(&ln->c, m->sv);
    lane_finish(m, ln, "cancel");
  }
  for (int k = 0; drop_wait && k < m->nwait;)
    if (all || m->wait[k].rid == rid)
    {
      if (m->framed)
        out("DONE %lld 0 %u 0.0 0.0 cancel 0 0 0 0 0\n", m->wait[k].rid, m->wait[k].n);
      else
        out("DONE 0 %u 0.0 0.0 cancel 0 0 0 0 0\n", m->wait[k].n);
      free(m->wait[k].ids);
      memmove(m->wait + k, m->wait + k + 1, (size_t)(--m->nwait - k) * sizeof *m->wait);
    }
    else
      k++;
}

static void gen(Multi *m, char *line)
{
  Gen g;
  char why[256];
  if (!gen_parse(line, &g, why, sizeof why))
  {
    out("ERR %s\n", why);
    return;
  }
  uint32_t total_p = 0;
  multi_kv_free(m, &total_p);
  const char *bad = m->framed && !g.has_rid ? "this engine runs several conversations: GEN needs rid=<id>"
                    : g.spec > 0 && !osmos_block(m->sv->e) ? "spec=1 without a drafter (--dspark)"
                    : g.n >= m->sv->max_ctx ? "a prompt past the context"
                    : total_p && pages_for(g.n + 1, multi_kv_page_tokens(m)) > total_p
                        ? "a prompt past the KV cache pool (its answer's first token included)"
                    : m->framed && (lane_of(m, g.rid) || waiting_rid(m, g.rid)) ? "a rid already running"
                                                                                 : NULL;
  if (bad)
  {
    if (m->framed)
      out("ERR %lld %s\n", g.rid, bad);
    else
      out("ERR %s\n", bad);
    free(g.ids);
    return;
  }
  g.spec = server_spec(m->sv, &g); /* (resolved: the lane's rounds read it as 0 or 1) */
  /* Strict FIFO: if any request is already queued, append behind it rather than jumping ahead */
  const int i = !m->nwait ? pick_lane(m, &g) : -1;
  if (i >= 0 && can_admit(m, &g, i))
    admit(m, i, &g);
  else
  {
    if (!grow_wait(m))
    {
      if (m->framed)
        out("ERR %lld out of memory\n", g.rid);
      else
        out("ERR out of memory\n");
      free(g.ids);
      return;
    }
    m->wait[m->nwait++] = g;
  }
}

static void on_line(void *scope)
{
  LineEv *ev = scope;
  Multi *m = ev->m;
  char *line = ev->line;
  free(ev);
  if (!strcmp(line, "QUIT"))
  {
    stop(m, true, 0, true);
    engine_stop(m->evt);
  }
  else if (!strcmp(line, "STOP"))
    stop(m, true, 0, m->framed);
  else if (!strncmp(line, "STOP ", 5))
  {
    long long rid = 0;
    if (!m->framed)
      stop(m, true, 0, false);
    else if (gen_rid(line + 5, &rid)) /* (whole: "STOP 7x" refused, not 7) */
      stop(m, false, rid, true);
    else
      out("ERR STOP's rid not a whole number (%.24s)\n", line + 5);
  }
  else if (!strncmp(line, "GEN ", 4))
    gen(m, line);
  else if (*line)
    out("ERR unsupported command '%.32s' (GEN, STOP and QUIT)\n", line);
  free(line);
  queue_turn(m);
}

/* the pages lane ln's next piece adds: its prompt's next max_tokens from held */
static uint32_t piece_need(const Multi *m, const Lane *ln, uint32_t pt)
{
  const uint32_t rem = ln->g.n - ln->c.held.n, k = rem < m->sv->max_tokens ? rem : m->sv->max_tokens;
  const uint32_t cur = oseq_pages(ln->c.s), want = pages_for(ln->c.held.n + k, pt);
  return want > cur ? want - cur : 0;
}

/* pages free now plus those IDLE lanes hold (Tier 1's to reclaim) */
static uint32_t pages_reachable(const Multi *m)
{
  uint32_t p = multi_kv_free(m, NULL);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st == IDLE)
      p += oseq_pages(m->lane[i].c.s);
  return p;
}

/* Tier 2 prefill pacing: lane ln's next piece fits beside 1 reserve page per ANSWERING lane */
static bool piece_fits(const Multi *m, const Lane *ln, uint32_t pt, uint32_t reach, uint32_t reserve)
{
  const uint32_t need = piece_need(m, ln, pt);
  return !need || reach >= need + reserve;
}

/* Tier 2: true if at least one READING lane can advance a piece without breaching the decode reserve */
static bool can_read_piece(const Multi *m)
{
  const uint32_t pt = multi_kv_page_tokens(m), reach = pages_reachable(m), reserve = count_state(m, ANSWERING);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st == READING && piece_fits(m, &m->lane[i], pt, reach, reserve))
      return true;
  return false;
}

/* a piece: the next step of one prompt - one whole in a piece first (a short question ahead of long reads), else in
   turn, either one whose piece fits (Tier 2); none fitting, the oldest reading lane while no lane answers (younger
   reads preempted for it, Tier 3), else none - the answering lanes' rounds go on. its last piece picks the answer's
   first token */
static void piece(Multi *m)
{
  Server *sv = m->sv;
  const uint32_t pt = multi_kv_page_tokens(m);
  const uint32_t n_ans = count_state(m, ANSWERING), reach = pages_reachable(m);
  int pick = -1;
  for (int i = 0; i < m->n && pick < 0; i++)
    if (m->lane[i].st == READING && m->lane[i].g.n - m->lane[i].c.held.n <= sv->max_tokens &&
        piece_fits(m, &m->lane[i], pt, reach, n_ans))
      pick = i;
  for (int s = 1; s <= m->n && pick < 0; s++)
  {
    const int i = (m->rr + s) % m->n;
    if (m->lane[i].st == READING && piece_fits(m, &m->lane[i], pt, reach, n_ans))
      pick = m->rr = i;
  }
  if (pick < 0 && !n_ans)
    for (int i = 0; i < m->n; i++)
      if (m->lane[i].st == READING && (pick < 0 || m->lane[i].used < m->lane[pick].used))
        pick = i;
  if (pick < 0)
    return;
  Lane *ln = &m->lane[pick];
  const uint32_t n = ln->g.n;
  const uint32_t end = ln->c.held.n + (n - ln->c.held.n < sv->max_tokens ? n - ln->c.held.n : sv->max_tokens);
  const uint32_t need = piece_need(m, ln, pt);
  if (need)
  {
    uint32_t free_p = multi_reclaim_idle(m, need + n_ans, -1);
    while (!n_ans && free_p < need && multi_preempt_reading(m, ln->used))
      free_p = multi_kv_free(m, NULL);
  }
  uint32_t row = 0;
  for (;;)
  {
    /* (a refused sub-piece leaves those before it read: the piece goes on from held, never past its end) */
    if (conv_read(&ln->c, sv, ln->g.ids, end - ln->c.held.n, n, ln->g.mark, ln->g.spec, &row))
      break;
    if (osmos_kv_full(sv->e))
    {
      const uint32_t before = multi_kv_free(m, NULL);
      uint32_t after = multi_reclaim_idle(m, before + 1, -1);
      if (after <= before && !n_ans && multi_preempt_reading(m, ln->used))
        after = multi_kv_free(m, NULL);
      if (after > before)
        continue;
      if (n_ans) /* paused, not refused (Tier 2): the answering lanes' rounds free pages as they end */
      {
        osmos_clear(ln->c.err);
        return;
      }
      osmos_fail(ln->c.err, "KV cache pool full");
    }
    lane_fail(m, ln);
    return;
  }
  const double ms = now_ms() - ln->t0;
  if (m->framed)
    out("PP %lld %u %u %.1f %.1f %u %s\n", ln->g.rid, ln->c.held.n, n, ms, (ln->c.held.n - ln->reused) / (ms / 1e3),
        ln->reused, ln->c.via ? ln->c.via : "none");
  else
    out("PP %u %u %.1f %.1f %u %s\n", ln->c.held.n, n, ms, (ln->c.held.n - ln->reused) / (ms / 1e3), ln->reused,
        ln->c.via ? ln->c.via : "none");
  if (ln->c.held.n < n)
    return;
  if (!server_picks(sv, &ln->g.samp, row, 1, (uint64_t)ln->c.held.n, &ln->t, ln->c.err) ||
      !server_answer(sv, &ln->g.samp, &ln->c.held, NULL, 0, row, &ln->t, ln->c.err))
  {
    lane_fail(m, ln);
    return;
  }
  ln->st = ANSWERING, ln->t1 = now_ms();
}

static void turn(void *scope)
{
  Multi *m = scope;
  m->turn_queued = false;
  bool answering = false, reading = false;
  for (int i = 0; i < m->n; i++)
    answering |= m->lane[i].st == ANSWERING, reading |= m->lane[i].st == READING;
  const bool read_ok = reading && (!answering || can_read_piece(m));
  if (answering && (!read_ok || m->last_piece))
    round_all(m), m->last_piece = false;
  else if (reading)
    piece(m), m->last_piece = true;
  admit_waiting(m);
  for (int i = 0; i < m->n; i++)
    if (m->lane[i].st != IDLE)
    {
      queue_turn(m);
      return;
    }
}

/* stdin's lines, each an event; its end (or an error/OOM) stops the engine */
static void *reader(void *arg)
{
  Multi *m = arg;
  char *buf = NULL;
  size_t cap = 0;
  bool quit_sent = false;
  for (ssize_t len; (len = getline(&buf, &cap, stdin)) >= 0;)
  {
    while (len && (buf[len - 1] == '\n' || buf[len - 1] == '\r'))
      buf[--len] = 0;
    LineEv *ev = malloc(sizeof *ev);
    Context *ctx = ev ? context_create(ev, on_line) : NULL;
    if (!ctx || !(ev->m = m, ev->line = strdup(buf)) || !engine_add(m->evt, ctx, PRIO_LINE))
    {
      free(ev ? ev->line : NULL), free(ev), context_destroy(ctx);
      break;
    }
    if (!strcmp(buf, "QUIT"))
    {
      quit_sent = true;
      break;
    }
  }
  if (!quit_sent)
  {
    LineEv *ev = malloc(sizeof *ev);
    Context *ctx = ev ? context_create(ev, on_line) : NULL;
    if (!ctx || !(ev->m = m, ev->line = strdup("QUIT")) || !engine_add(m->evt, ctx, PRIO_LINE))
    {
      free(ev ? ev->line : NULL), free(ev), context_destroy(ctx);
      engine_stop(m->evt);
    }
  }
  free(buf);
  return NULL;
}

int serve_multi(Server *sv, Conv *lanes, int n, bool framed)
{
  Multi m = {sv, calloc((size_t)n, sizeof(Lane)), n, framed, engine_create(NULL, NULL, 0), NULL, 0, 0, false, false, 0, 0};
  if (!m.lane || !m.evt || (uint32_t)n > sv->round_tokens)
  {
    engine_destroy(m.evt), free(m.lane);
    return fprintf(stderr, "osmos-serve: the lanes could not be made (at most %u: a round's tokens)\n",
                   sv->round_tokens), 2;
  }
  for (int i = 0; i < n; i++)
    m.lane[i].c = lanes[i];
  if (framed)
    out("READY %u stop multi=%d\n", sv->max_ctx, n);
  else
    out("READY %u stop\n", sv->max_ctx);
  pthread_t th;
  if (pthread_create(&th, NULL, reader, &m) != 0)
  {
    engine_destroy(m.evt), free(m.lane);
    return fprintf(stderr, "osmos-serve: the reader could not start\n"), 2;
  }
  engine_run(m.evt);
  pthread_join(th, NULL); /* (it ends after the QUIT it read, or stdin's end it posted as one) */
  for (int i = 0; i < n; i++)
    lanes[i] = m.lane[i].c;
  engine_destroy(m.evt);
  free(m.lane);
  free(m.wait);
  return 0;
}
