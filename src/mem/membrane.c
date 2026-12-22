#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "osmos/mem/membrane.h"
#include "osmos/mem/reads.h"
#include "osmos/err.h"

struct Membrane
{
  PoolUnit *units;
  bool *live; /* MembraneOptions' (copied), or NULL: every unit live */
  uint32_t n_units, n_layers;
  Reads *reads; /* both pools' (fetcher 0 the membrane's, 1 the stream's) */
  Pool *pool, *stream;
  membrane_copy_fn copy;
  void *copy_ctx;
  uint32_t *warm;
  size_t n_warm;
  uint64_t visits;  /* the layers' expert steps so far: pool_release's clock */
  int64_t layer;    /* the layer being visited, -1: none */
  bool passing;
  uint32_t *held; /* the visit's holds, 2 a unit at most (a promotion's: the stream's copy and the membrane's) */
  Pool **held_in;
  bool *held_from_guess; /* hold k came from a speculative guess in m->stream */
  bool *held_promoted;   /* hold k was deterministically promoted to m->pool during membrane_commit */
  uint32_t n_held;
  bool *is_held;
  bool *promote_pend; /* unit held from m->stream, pending promotion to m->pool at commit */
  uint32_t *pend; /* membrane_begin's non-guess units still reading, and the pool each was pinned in (a failed read
                     leaves it cold there: its hold that pool's, not looked up again - else the stream's slot held for
                     good). decode-guess hits go straight into held[] so promotion and release order match hold() */
  Pool **pend_in;
  uint32_t n_pend;
  uint64_t *guessed;   /* the visit a unit was guessed for */
  uint32_t *guess_u;   /* decode guesses placed into m->stream, cleared deterministically on next visit */
  uint32_t n_guess;
  bool *in_guess;      /* unit is currently tracked in guess_u */
  uint32_t *failed;  /* promotions whose copy failed: pinned in the membrane's pool, their bytes never written -
                        every call refused until membrane_end drops them */
  uint32_t n_failed;
  uint64_t room, all_bytes; /* the membrane's pool's room, and every unit's bytes in it (membrane_whole) */
  uint64_t ahead_limit, ahead_now; /* the option's bound, and the readers' now (none while a visit is passing) */
  MembraneStats stats;
};

static bool dead(const Membrane *m, uint32_t unit) { return m->live && unit < m->n_units && !m->live[unit]; }

static const char kBroken[] = "the membrane refused: a promotion's copy failed - membrane_end, the GPU past it, first";

static uint64_t now_ns(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

/* the pool a unit is pinned or reading in - the membrane's first, else the stream's; NULL in neither */
static Pool *pool_in(const Membrane *m, uint32_t unit)
{
  return pool_state(m->pool, unit) != POOL_COLD ? m->pool : pool_state(m->stream, unit) != POOL_COLD ? m->stream : NULL;
}

/* where a unit is, or - cold - where this visit reads it */
static Pool *pool_for(const Membrane *m, uint32_t unit, bool passing)
{
  Pool *in = pool_in(m, unit);
  return in ? in : passing ? m->stream : m->pool;
}

static bool pump(Membrane *m, bool wait, char *err)
{
  char rerr[OSMOS_ERR] = "";
  return reads_pump(m->reads, (Pool *[READS_POOLS]){m->pool, m->stream}, wait, rerr) || osmos_fail(err, "%s", rerr);
}

static void held(Membrane *m, Pool *in, uint32_t unit)
{
  const uint32_t k = m->n_held++;
  m->held_in[k] = in, m->held[k] = unit, m->held_from_guess[k] = false, m->held_promoted[k] = false;
}

Membrane *membrane_create(const MembraneOptions *o, char err[OSMOS_ERR])
{
  if (!o || !o->units || !o->n_layers || !o->per_layer || !o->copy || (o->n_warm && !o->warm))
    return osmos_fail(err, "the membrane: no options, units, layers or copy"), NULL;
  const uint64_t n = (uint64_t)o->n_layers * o->per_layer;
  if (n > UINT32_MAX)
    return osmos_fail(err, "the membrane: more units than it numbers"), NULL;
  for (size_t i = 0; i < o->n_warm; i++)
    if (o->warm[i] >= n || (o->live && !o->live[o->warm[i]]))
      return osmos_fail(err, "the membrane: a warm unit past its units, or a pruned one"), NULL;
  Membrane *m = calloc(1, sizeof *m);
  if (!m)
    return osmos_fail(err, "out of memory"), NULL;
  m->n_units = (uint32_t)n, m->n_layers = o->n_layers, m->copy = o->copy, m->copy_ctx = o->copy_ctx, m->layer = -1;
  m->n_warm = o->n_warm;
  char perr[OSMOS_ERR] = "";
  const bool ok = (m->units = malloc(n * sizeof *m->units)) && (m->held = malloc(2 * n * sizeof *m->held)) &&
                  (m->held_in = malloc(2 * n * sizeof *m->held_in)) &&
                  (m->held_from_guess = calloc(2 * n, sizeof *m->held_from_guess)) &&
                  (m->held_promoted = calloc(2 * n, sizeof *m->held_promoted)) &&
                  (m->is_held = calloc(n, sizeof *m->is_held)) &&
                  (m->promote_pend = calloc(n, sizeof *m->promote_pend)) &&
                  (m->pend = malloc(n * sizeof *m->pend)) &&
                  (m->pend_in = malloc(n * sizeof *m->pend_in)) && (m->failed = malloc(n * sizeof *m->failed)) &&
                  (m->guessed = calloc(n, sizeof *m->guessed)) && (m->guess_u = malloc(n * sizeof *m->guess_u)) &&
                  (m->in_guess = calloc(n, sizeof *m->in_guess)) &&
                  (!o->n_warm || (m->warm = malloc(o->n_warm * sizeof *m->warm))) &&
                  (!o->live || (m->live = malloc(n * sizeof *m->live)));
  if (!ok)
    return membrane_destroy(m), osmos_fail(err, "out of memory"), NULL;
  memcpy(m->units, o->units, n * sizeof *m->units);
  if (o->live)
    memcpy(m->live, o->live, n * sizeof *m->live);
  m->room = o->room;
  for (uint64_t u = 0; u < n; u++)
    m->all_bytes += dead(m, (uint32_t)u) ? 0 : pool_unit_bytes(&m->units[u], o->read_align);
  if (o->n_warm)
    memcpy(m->warm, o->warm, o->n_warm * sizeof *m->warm);
  if (!(m->reads = reads_create(m->n_units, o->readers, perr)) ||
      !(m->pool = pool_create(m->units, m->n_units, o->room, o->slots, reads_fetcher(m->reads, 0), o->read_align, NULL,
                              NULL, perr)) ||
      !(m->stream = pool_create(m->units, m->n_units, o->stream_room, o->stream_slots, reads_fetcher(m->reads, 1),
                                o->read_align, NULL, NULL, perr)))
    return membrane_destroy(m), osmos_fail(err, "%s", perr[0] ? perr : "the membrane's pools refused"), NULL;
  m->ahead_limit = o->ahead_limit, m->ahead_now = o->ahead_limit;
  reads_ahead_limit(m->reads, o->ahead_limit);
  return m;
}

void membrane_destroy(Membrane *m)
{
  if (!m)
    return;
  reads_destroy(m->reads); /* its readers stopped before the pools they feed go */
  pool_destroy(m->pool), pool_destroy(m->stream);
  free(m->units), free(m->held), free(m->held_in), free(m->held_from_guess), free(m->held_promoted), free(m->is_held),
      free(m->promote_pend), free(m->pend), free(m->pend_in), free(m->failed), free(m->guessed), free(m->guess_u),
      free(m->in_guess), free(m->warm), free(m->live);
  free(m);
}

bool membrane_warm(Membrane *m, char err[OSMOS_ERR])
{
  if (!m)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  const size_t n = m->n_warm;
  m->n_warm = 0; /* once, read or refused */
  uint32_t *ord = n > 1 ? malloc(n * sizeof *ord) : NULL;
  if (ord)
  { /* read in file-offset order for sequential NVMe I/O; release in reverse warm order below to preserve eviction rank */
    memcpy(ord, m->warm, n * sizeof *ord);
    qsort_r(ord, n, sizeof *ord, pool_unit_disk_cmp, m->units);
  }
  const uint32_t *pin_ord = ord ? ord : m->warm;
  size_t pinned = 0;
  bool ok = true;
  for (; ok && pinned < n; pinned++)
    if (pool_pin(m->pool, pin_ord[pinned], (const void *[POOL_PARTS]){0}) == POOL_FULL)
      ok = osmos_fail(err, "an expert the budget holds the pool could not");
  if (!ok)
    pinned--; /* the one refused holds nothing */
  while (ok && n && pool_reading(m->pool))
    ok = pump(m, true, err);
  for (size_t k = 0; ok && k < n; k++)
    if (pool_state(m->pool, m->warm[k]) != POOL_PINNED)
      ok = osmos_fail(err, "an expert's read from its file failed");
  const uint32_t *rel_ord = pinned == n ? m->warm : pin_ord;
  for (size_t k = pinned; k-- > 0;) /* every hold the warm start took ended, refused or not (else the room held
                                       for good) */
    pool_release(m->pool, rel_ord[k], 0);
  free(ord);
  return ok;
}

/* a read drop_guesses may cancel: a decode guess's (guess_u), never a prompt's read ahead still queued - that one is
   read whatever the SSD's pace, so which units the stream holds is the input's, not timing's */
static bool guess_read(uint32_t unit, void *arg)
{
  const Membrane *m = arg;
  return unit < m->n_units && m->in_guess[unit];
}

/* cancel unstarted chunks of decode guesses tracked in guess_u and discard every unneeded guess from m->stream.
   with drain=true, also waits for any partially in-flight unneeded guesses to land so every unneeded guess ends
   POOL_COLD in m->stream regardless of SSD timing */
static bool drop_guesses(Membrane *m, bool drain, bool all, char *err)
{
  if (!m->n_guess)
    return true;
  const uint64_t cutoff = all ? UINT64_MAX : m->visits + 1;
  if (reads_drop_before(m->reads, cutoff, guess_read, m) && !pump(m, false, err))
    return false;
  uint32_t keep = 0;
  for (uint32_t k = 0; k < m->n_guess; k++)
  {
    const uint32_t u = m->guess_u[k];
    if (!all && m->guessed[u] > m->visits)
    {
      m->guess_u[keep++] = u;
      continue;
    }
    if (m->is_held[u])
    {
      m->in_guess[u] = false;
      continue;
    }
    if (drain)
      while (pool_state(m->stream, u) == POOL_READING)
        if (!pump(m, true, err))
          return false;
    if (pool_state(m->stream, u) == POOL_PINNED)
      pool_drop(m->stream, u);
    if (pool_state(m->stream, u) == POOL_COLD)
      m->in_guess[u] = false;
    else
      m->guess_u[keep++] = u;
  }
  m->n_guess = keep;
  return true;
}

/* wait for every held decode-guess hit still reading (whether held via membrane_hold or membrane_begin) so promotion
   and eviction rank never depend on SSD timing; ordinary non-guess CPU-lane reads in m->pend are never waited for */
static bool wait_held_guesses(Membrane *m, char *err)
{
  for (;;)
  {
    bool reading = false;
    for (uint32_t k = 0; k < m->n_held && !reading; k++)
      reading = m->held_from_guess[k] && pool_state(m->held_in[k], m->held[k]) == POOL_READING;
    if (!reading)
      return true;
    if (!reads_out(m->reads)) /* no read in flight: no end will ever wake the wait */
      return osmos_fail(err, "an expert's read from its file failed (nothing left reading to wait for)");
    if (!pump(m, true, err))
      return false;
  }
}

/* promote every pending m->stream hit into m->pool in exact hold/begin order */
static bool promote_pending(Membrane *m, char *err)
{
  if (m->passing)
    return true;
  if (!wait_held_guesses(m, err))
    return false;
  for (uint32_t k = 0; k < m->n_held; k++)
  {
    const uint32_t u = m->held[k];
    if (!m->promote_pend[u] || m->held_in[k] != m->stream)
      continue;
    m->promote_pend[u] = false;
    if (pool_state(m->stream, u) != POOL_PINNED || pool_state(m->pool, u) != POOL_COLD)
      continue;
    const void *src[POOL_PARTS], *dst[POOL_PARTS];
    if (!pool_dev(m->stream, u, src) || pool_place(m->pool, u, dst) != POOL_OK)
      continue;
    m->held_promoted[k] = true;
    for (int p = 0; p < m->units[u].n_parts; p++)
      if (!m->copy((void *)dst[p], src[p], m->units[u].part[p].bytes, m->copy_ctx))
        return m->failed[m->n_failed++] = u, osmos_fail(err, "an expert's copy into the membrane failed");
  }
  return true;
}

/* the visit's holds ended: releases m->pool holds in exact membrane_hold order and drops decode-guess stream copies */
static void end_holds(Membrane *m)
{
  membrane_settle(m);
  const uint64_t next = (m->visits ? m->visits - 1 : 0) + (uint64_t)m->n_layers;
  for (uint32_t k = 0; k < m->n_held; k++) /* the layer they came from next visited a whole round on */
  {
    const uint32_t u = m->held[k];
    if (m->held_promoted[k])
    {
      pool_release(m->pool, u, next);
      pool_release(m->stream, u, 0);
      if (m->held_from_guess[k] || !m->n_failed)
        (void)pool_drop(m->stream, u);
    }
    else if (m->passing && m->held_in[k] == m->pool) /* a prompt's hit in the membrane: its order kept */
      pool_pass(m->pool, u);
    else
    {
      pool_release(m->held_in[k], u, next);
      if (!m->passing && m->held_in[k] == m->stream && m->held_from_guess[k])
        (void)pool_drop(m->stream, u);
    }
    m->held_promoted[k] = false;
    m->held_from_guess[k] = false;
    m->promote_pend[u] = false;
    m->is_held[u] = false;
  }
  m->n_held = 0;
  m->layer = -1;
}

void membrane_end(Membrane *m)
{
  if (!m)
    return;
  char perr[OSMOS_ERR] = "";
  (void)drop_guesses(m, true, true, perr);
  if (!m->n_failed)
    (void)promote_pending(m, perr);
  else
    (void)wait_held_guesses(m, perr);
  while (m->n_pend)
  {
    membrane_settle(m);
    if (!m->n_pend)
      break;
    if (!reads_out(m->reads) || !pump(m, true, perr))
    {
      for (uint32_t k = 0; k < m->n_pend; k++)
      {
        pool_release(m->pend_in[k], m->pend[k], 0);
        m->promote_pend[m->pend[k]] = false;
        m->is_held[m->pend[k]] = false;
      }
      m->n_pend = 0;
      break;
    }
  }
  end_holds(m);
  uint32_t keep = 0;
  for (uint32_t k = 0; k < m->n_failed; k++) /* back to cold: read from its file when next picked */
    if (!pool_drop(m->pool, m->failed[k]))
      m->failed[keep++] = m->failed[k];
  m->n_failed = keep;
}

bool membrane_visit(Membrane *m, uint32_t layer, bool passing, char err[OSMOS_ERR])
{
  if (!m)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  if (layer >= m->n_layers)
    return osmos_fail(err, "the membrane: a layer past its layers");
  if (!pump(m, false, err))
    return false;
  if (m->layer == (int64_t)layer)
    return true;
  if (m->n_guess && !drop_guesses(m, true, false, err))
    return false;
  if (!promote_pending(m, err))
    return false;
  end_holds(m);
  m->visits++, m->layer = layer, m->passing = passing;
  const uint64_t bound = passing ? 0 : m->ahead_limit; /* a prompt's reads ahead are its reads: the SSD's whole */
  if (bound != m->ahead_now)
    reads_ahead_limit(m->reads, m->ahead_now = bound);
  if (passing && m->n_guess && !drop_guesses(m, true, false, err))
    return false;
  pool_now(m->pool, m->visits), pool_now(m->stream, m->visits);
  return true;
}

void membrane_score(Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || dead(m, unit))
    return;
  if (pool_state(m->pool, unit) != POOL_PINNED)
    m->stats.streamed++, m->stats.guessed += m->guessed[unit] == m->visits;
}

void membrane_guess(Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || dead(m, unit))
    return;
  m->guessed[unit] = m->visits + 1;
  if (pool_in(m, unit) == m->pool || reads_cancelled(m->reads, unit))
    return;
  const bool cold = pool_state(m->stream, unit) == POOL_COLD;
  pool_want(m->stream, unit, m->visits + 1);
  if (pool_state(m->stream, unit) == POOL_COLD && m->n_guess)
  {
    /* tiny stream pool blocked by draining stale guesses: drain deterministically and retry */
    char perr[OSMOS_ERR] = "";
    if (drop_guesses(m, true, false, perr))
      pool_want(m->stream, unit, m->visits + 1);
  }
  const bool in_stream = pool_state(m->stream, unit) != POOL_COLD;
  if (in_stream && !m->in_guess[unit])
    m->in_guess[unit] = true, m->guess_u[m->n_guess++] = unit;
  m->stats.guess_read += cold && in_stream;
}

void membrane_ahead(Membrane *m, uint32_t unit)
{
  if (m && unit < m->n_units && !dead(m, unit) && pool_in(m, unit) != m->pool && !reads_cancelled(m->reads, unit))
    pool_want(m->stream, unit, m->visits + 1);
}

/* non-blocking: cancel unstarted chunks of unneeded decode guesses and drop any that already finished */
bool membrane_drop_stale(Membrane *m, char err[OSMOS_ERR])
{
  if (!m)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  if (!m->visits || m->passing)
    return true;
  return drop_guesses(m, false, false, err);
}

/* blocking finish: drain any remaining partially-cancelled unneeded guesses so every unneeded guess ends POOL_COLD
   in m->stream, and promote decode guess hits into m->pool in exact membrane_hold order */
bool membrane_commit(Membrane *m, char err[OSMOS_ERR])
{
  if (!m)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  if (!m->visits || m->passing)
    return true;
  return drop_guesses(m, true, false, err) && promote_pending(m, err);
}

/* a decode's unit the stream holds copied into the membrane's memory, so a prompt's later reads cannot push it out:
   the stream's copy held until the visit's end (the copy reads it). *done false, the unit not yet held for the
   visit, where the stream has it not pinned or the membrane no room */
static bool promote(Membrane *m, uint32_t unit, bool *done, char *err)
{
  const void *src[POOL_PARTS], *dst[POOL_PARTS];
  *done = false;
  if (pool_state(m->stream, unit) != POOL_PINNED || pool_pin(m->stream, unit, src) != POOL_OK)
    return true;
  held(m, m->stream, unit);
  if (pool_place(m->pool, unit, dst) != POOL_OK)
  {
    m->is_held[unit] = true;
    *done = true; /* already pinned in m->stream: do not fall through and double-pin */
    return true;
  }
  held(m, m->pool, unit), m->is_held[unit] = true;
  for (int k = 0; k < m->units[unit].n_parts; k++)
    if (!m->copy((void *)dst[k], src[k], m->units[unit].part[k].bytes, m->copy_ctx))
      return m->failed[m->n_failed++] = unit, osmos_fail(err, "an expert's copy into the membrane failed");
  *done = true;
  return true;
}

static bool refuse_dead(uint32_t unit, char *err)
{
  return osmos_fail(err, "a pruned expert (unit %u) asked for: the router's mask let it through", unit);
}

bool membrane_hold(Membrane *m, uint32_t unit, char err[OSMOS_ERR])
{
  if (!m)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  if (unit >= m->n_units)
    return osmos_fail(err, "an expert past the membrane's units");
  if (dead(m, unit))
    return refuse_dead(unit, err);
  if (m->is_held[unit])
    return true;
  while (reads_cancelled(m->reads, unit))
    if (!pump(m, true, err))
      return false;
  bool promoted = false;
  const bool from_guess = !m->passing && m->in_guess[unit] && pool_in(m, unit) == m->stream;
  if (!m->passing && !from_guess && pool_in(m, unit) == m->stream && !promote(m, unit, &promoted, err))
    return false;
  if (promoted)
    return true;
  Pool *in = pool_for(m, unit, m->passing);
  PoolPin pin;
  while ((pin = pool_pin(in, unit, (const void *[POOL_PARTS]){0})) == POOL_FULL && pool_reading(in))
    if (!pump(m, true, err))
      return false;
  if (pin == POOL_FULL)
    return osmos_fail(err, "an expert the pool cannot hold (its room, or GPU memory refused)");
  held(m, in, unit), m->is_held[unit] = true;
  if (from_guess)
    m->held_from_guess[m->n_held - 1] = true, m->promote_pend[unit] = true;
  else if (!m->passing && in == m->stream)
    m->promote_pend[unit] = true;
  return true;
}

bool membrane_ready(const Membrane *m, uint32_t unit, const void *dev[POOL_PARTS])
{
  if (!m || unit >= m->n_units || m->n_failed || dead(m, unit))
    return false;
  const Pool *in = pool_in(m, unit);
  return in && pool_dev(in, unit, dev);
}

bool membrane_reading(const Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || m->n_failed || dead(m, unit))
    return false;
  const Pool *in = pool_in(m, unit);
  return in && pool_state(in, unit) == POOL_READING;
}

bool membrane_parts_ready(const Membrane *m, uint32_t unit, uint32_t mask, const void *dev[POOL_PARTS])
{
  if (!m || !dev || unit >= m->n_units || m->n_failed || dead(m, unit))
    return false;
  if (membrane_ready(m, unit, dev))
    return true;
  const Pool *in = pool_in(m, unit);
  if (!in || pool_state(in, unit) != POOL_READING || reads_cancelled(m->reads, unit))
    return false;
  return (reads_parts_ready(m->reads, unit) & mask) == mask && pool_reading_dev(in, unit, dev);
}

bool membrane_pump(Membrane *m, char err[OSMOS_ERR])
{
  if (!m)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  return pump(m, false, err);
}

bool membrane_pump_wait(Membrane *m, uint32_t unit_hint, char err[OSMOS_ERR])
{
  if (!m)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  if (!reads_out(m->reads)) /* no read in flight: no end will ever wake the wait (a failed read, its end pumped) */
    return osmos_fail(err, "an expert's read from its file failed (nothing left reading to wait for)");
  const int k = unit_hint < m->n_units && m->guessed[unit_hint] == m->visits;
  const uint64_t t0 = now_ns();
  if (!pump(m, true, err))
    return false;
  m->stats.waits[k]++, m->stats.wait_ns[k] += now_ns() - t0;
  return true;
}

bool membrane_in_stream(const Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || m->n_failed || dead(m, unit))
    return false;
  return pool_state(m->pool, unit) == POOL_COLD && pool_state(m->stream, unit) == POOL_READING;
}

bool membrane_in_pool(const Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || m->n_failed || dead(m, unit))
    return false;
  return pool_state(m->pool, unit) == POOL_PINNED;
}

bool membrane_was_guessed(const Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || m->n_failed || dead(m, unit) || !m->visits)
    return false;
  return m->guessed[unit] == m->visits;
}

bool membrane_wait(Membrane *m, uint32_t unit, const void *dev[POOL_PARTS], char err[OSMOS_ERR])
{
  if (!m || !dev)
    return osmos_fail(err, "the membrane: no handle");
  if (m->n_failed)
    return osmos_fail(err, "%s", kBroken);
  if (unit >= m->n_units)
    return osmos_fail(err, "an expert past the membrane's units");
  if (dead(m, unit))
    return refuse_dead(unit, err);
  Pool *p = pool_in(m, unit);
  if (p && pool_state(p, unit) == POOL_READING)
  {
    const int k = m->guessed[unit] == m->visits;
    const uint64_t t0 = now_ns();
    while (pool_state(p, unit) == POOL_READING)
      if (!pump(m, true, err))
        return false;
    m->stats.waits[k]++, m->stats.wait_ns[k] += now_ns() - t0;
  }
  if (!p || !pool_dev(p, unit, dev))
    return osmos_fail(err, "an expert's read from its file failed");
  return true;
}

bool membrane_whole(const Membrane *m)
{
  if (!m || m->n_failed || m->all_bytes > m->room)
    return false;
  for (uint32_t u = 0; u < m->n_units; u++)
    if (!dead(m, u) && pool_state(m->pool, u) != POOL_PINNED)
      return false;
  return true;
}

float membrane_resident_frac(const Membrane *m)
{
  if (!m)
    return 0.0f;
  if (!m->all_bytes || m->room >= m->all_bytes)
    return 1.0f;
  return (float)((double)m->room / (double)m->all_bytes);
}

bool membrane_pruned(const Membrane *m, uint32_t unit)
{
  return m && unit < m->n_units && dead(m, unit);
}

bool membrane_in_memory(const Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || m->n_failed || dead(m, unit))
    return false;
  const Pool *in = pool_in(m, unit);
  return in && pool_state(in, unit) == POOL_PINNED;
}

bool membrane_begin(Membrane *m, uint32_t unit)
{
  if (!m || unit >= m->n_units || m->n_failed || dead(m, unit))
    return false;
  if (m->is_held[unit])
    return true;
  char perr[OSMOS_ERR] = "";
  while (reads_cancelled(m->reads, unit))
    if (!pump(m, true, perr))
      return false;
  const bool from_guess = !m->passing && m->in_guess[unit] && pool_in(m, unit) == m->stream;
  Pool *in = pool_for(m, unit, false);
  const PoolPin pin = pool_pin(in, unit, NULL);
  if (pin == POOL_FULL)
    return false;
  if (pin == POOL_WAIT && !from_guess)
    m->pend_in[m->n_pend] = in, m->pend[m->n_pend++] = unit;
  else
  {
    held(m, in, unit);
    if (from_guess)
      m->held_from_guess[m->n_held - 1] = true;
  }
  if (!m->passing && in == m->stream)
    m->promote_pend[unit] = true;
  m->is_held[unit] = true;
  return true;
}

void membrane_settle(Membrane *m)
{
  if (!m)
    return;
  uint32_t keep = 0;
  for (uint32_t k = 0; k < m->n_pend; k++)
  {
    const uint32_t u = m->pend[k];
    Pool *in = m->pend_in[k];
    if (pool_state(in, u) == POOL_READING)
      m->pend_in[keep] = in, m->pend[keep++] = u;
    else
      held(m, in, u); /* (read or failed: its hold where it was pinned) */
  }
  m->n_pend = keep;
}

uint64_t membrane_clock(const Membrane *m) { return m ? m->visits : 0; }

void membrane_stats(const Membrane *m, MembraneStats *s)
{
  if (m && s)
    *s = m->stats;
}
