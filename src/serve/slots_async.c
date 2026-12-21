/* Background writer thread for non-blocking RAM -> folder Slots spills (slots_impl.h) */
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "slots_impl.h"

struct SlotWriter
{
  int dirfd;
  uint64_t identity;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  pthread_cond_t done_cv;
  SlotSpill *q_head;
  SlotSpill *q_tail;
  bool stopping;
  bool started;
  pthread_t th;
};

static void *writer_main(void *arg)
{
  SlotWriter *w = arg;
  for (;;)
  {
    pthread_mutex_lock(&w->mu);
    while (!w->q_head && !w->stopping)
      pthread_cond_wait(&w->cv, &w->mu);
    if (!w->q_head)
    {
      pthread_mutex_unlock(&w->mu);
      break;
    }
    SlotSpill *j = w->q_head;
    w->q_head = j->next;
    if (!w->q_head)
      w->q_tail = NULL;
    j->next = NULL;
    const bool cancelled = j->cancel;
    pthread_mutex_unlock(&w->mu);

    bool ok = false;
    if (!cancelled)
    {
      ok = slots_write_bin_fd(w->dirfd, j->name, j->seq_bin, j->state, j->bytes) &&
           slots_write_meta_fd(w->dirfd, w->identity, j->name, j->seq_meta, j->tokens, j->n, j->bytes, j->used);
      if (!ok)
        slots_unlink_entry_fd(w->dirfd, j->name);
    }

    pthread_mutex_lock(&w->mu);
    j->ok = ok;
    j->done = true;
    pthread_cond_broadcast(&w->done_cv);
    pthread_mutex_unlock(&w->mu);
  }
  return NULL;
}

bool slots_async_start(Slots *s, char *err)
{
  if (!s || !s->dir || s->dirfd < 0 || !s->o.async_spill)
    return true;
  SlotWriter *w = calloc(1, sizeof *w);
  if (!w)
    return slots_fail(err, "out of memory (async slot writer)");
  w->dirfd = s->dirfd;
  w->identity = s->o.identity;
  if (pthread_mutex_init(&w->mu, NULL) != 0)
    return free(w), slots_fail(err, "slot writer mutex init failed");
  if (pthread_cond_init(&w->cv, NULL) != 0)
  {
    pthread_mutex_destroy(&w->mu);
    return free(w), slots_fail(err, "slot writer cond init failed");
  }
  if (pthread_cond_init(&w->done_cv, NULL) != 0)
  {
    pthread_cond_destroy(&w->cv);
    pthread_mutex_destroy(&w->mu);
    return free(w), slots_fail(err, "slot writer done cond init failed");
  }
  if (pthread_create(&w->th, NULL, writer_main, w) != 0)
  {
    pthread_cond_destroy(&w->done_cv);
    pthread_cond_destroy(&w->cv);
    pthread_mutex_destroy(&w->mu);
    return free(w), slots_fail(err, "slot writer thread start failed");
  }
  w->started = true;
  s->writer = w;
  return true;
}

static void free_job(SlotSpill *j)
{
  if (!j)
    return;
  free(j->state);
  free(j->tokens);
  free(j);
}

bool slots_async_wait_entry(Slots *s, uint32_t i, bool cancel, bool unlink_if_ok)
{
  if (!s || !s->writer || i >= s->n || !s->e[i].spill)
    return true;
  SlotWriter *w = s->writer;
  SlotSpill *j = s->e[i].spill;
  pthread_mutex_lock(&w->mu);
  if (cancel)
    j->cancel = true;
  while (!j->done)
    pthread_cond_wait(&w->done_cv, &w->mu);
  const bool ok = j->ok;
  pthread_mutex_unlock(&w->mu);

  s->e[i].spill = NULL;
  s->inflight_n--;
  s->inflight_bytes -= j->bytes;
  if (unlink_if_ok && ok)
    slots_unlink_entry(s, j->name);
  free_job(j);
  return ok;
}

void slots_async_reap(Slots *s)
{
  if (!s || !s->writer || !s->inflight_n)
    return;
  SlotWriter *w = s->writer;
  for (uint32_t i = 0; i < s->n;)
  {
    SlotSpill *j = s->e[i].spill;
    if (!j)
    {
      i++;
      continue;
    }
    pthread_mutex_lock(&w->mu);
    const bool done = j->done;
    const bool ok = j->ok;
    pthread_mutex_unlock(&w->mu);
    if (!done)
    {
      i++;
      continue;
    }
    s->e[i].spill = NULL;
    s->inflight_n--;
    s->inflight_bytes -= j->bytes;
    free_job(j);
    if (!ok)
    {
      s->async_err = true;
      slots_drop(s, i);
      s->evictions++;
      continue;
    }
    i++;
  }
}

void slots_async_cancel_name(Slots *s, const char *name)
{
  if (!s || !s->writer || !s->inflight_n || !name)
    return;
  for (uint32_t i = 0; i < s->n; i++)
    if (s->e[i].spill && strcmp(s->e[i].name, name) == 0)
      (void)slots_async_wait_entry(s, i, true, false);
}

void slots_async_drain(Slots *s)
{
  if (!s || !s->writer || !s->inflight_n)
    return;
  for (uint32_t i = 0; i < s->n;)
  {
    if (!s->e[i].spill)
    {
      i++;
      continue;
    }
    if (!slots_async_wait_entry(s, i, false, false))
    {
      s->async_err = true;
      slots_drop(s, i);
      s->evictions++;
      continue;
    }
    i++;
  }
}

static void enforce_backpressure(Slots *s, uint64_t next_bytes)
{
  slots_async_reap(s);
  const uint64_t floor_cap = (uint64_t)STATE_CHUNK * SLOTS_ASYNC_MIN_CAP_CHUNKS;
  const uint64_t cap = s->o.ram_bytes > floor_cap ? s->o.ram_bytes : floor_cap;
  while (s->inflight_n >= SLOTS_ASYNC_MAX_JOBS || (s->inflight_n > 0 && s->inflight_bytes > cap - (next_bytes < cap ? next_bytes : cap)))
  {
    int64_t oldest = -1;
    for (uint32_t k = 0; k < s->n; k++)
      if (s->e[k].spill && (oldest < 0 || s->e[k].spill->seq_bin < s->e[oldest].spill->seq_bin))
        oldest = (int64_t)k;
    if (oldest < 0)
      break;
    if (!slots_async_wait_entry(s, (uint32_t)oldest, false, false))
    {
      s->async_err = true;
      slots_drop(s, (uint32_t)oldest);
      s->evictions++;
    }
    slots_async_reap(s);
  }
}

bool slots_async_enqueue(Slots *s, uint32_t *idx)
{
  if (!s || !s->writer || !idx || *idx >= s->n || !s->e[*idx].state)
    return false;
  uint32_t i = *idx;
  /* Hold entry name/identity across backpressure reap (reap can drop failed entries and shift indices) */
  Entry *e = &s->e[i];
  const uint64_t need_bytes = e->bytes;
  if (s->inflight_n > 0)
  {
    char target_name[SLOTS_NAME_CAP];
    memcpy(target_name, e->name, sizeof target_name);
    const uint8_t *target_state = e->state;
    enforce_backpressure(s, need_bytes);
    /* Re-locate entry in case a failed spill was dropped and shifted indices */
    bool found = false;
    for (uint32_t k = 0; k < s->n; k++)
      if (s->e[k].state == target_state && strcmp(s->e[k].name, target_name) == 0)
      {
        i = k, found = true;
        break;
      }
    if (!found)
      return false;
    e = &s->e[i];
  }
  *idx = i;
  SlotSpill *j = calloc(1, sizeof *j);
  if (!j)
    return false;
  const uint64_t tb = (uint64_t)e->n * sizeof *e->tokens;
  j->tokens = malloc(tb);
  if (!j->tokens)
    return free(j), false;
  memcpy(j->name, e->name, sizeof j->name);
  memcpy(j->tokens, e->tokens, tb);
  j->n = e->n;
  j->state = e->state;
  j->bytes = e->bytes;
  j->used = e->used;
  j->seq_bin = ++s->tmp_seq;
  j->seq_meta = ++s->tmp_seq;

  e->state = NULL;
  e->spill = j;
  s->n_ram--, s->ram_bytes -= e->bytes, s->dir_bytes += e->bytes;
  s->inflight_n++, s->inflight_bytes += j->bytes;

  SlotWriter *w = s->writer;
  pthread_mutex_lock(&w->mu);
  if (w->q_tail)
    w->q_tail->next = j;
  else
    w->q_head = j;
  w->q_tail = j;
  pthread_cond_signal(&w->cv);
  pthread_mutex_unlock(&w->mu);
  return true;
}

void slots_async_stop(Slots *s)
{
  if (!s || !s->writer)
    return;
  SlotWriter *w = s->writer;
  pthread_mutex_lock(&w->mu);
  for (uint32_t i = 0; i < s->n; i++)
    if (s->e[i].spill)
      s->e[i].spill->cancel = true;
  w->stopping = true;
  pthread_cond_broadcast(&w->cv);
  pthread_mutex_unlock(&w->mu);
  if (w->started)
    pthread_join(w->th, NULL);
  for (uint32_t i = 0; i < s->n; i++)
    if (s->e[i].spill)
    {
      free_job(s->e[i].spill);
      s->e[i].spill = NULL;
    }
  s->inflight_n = 0;
  s->inflight_bytes = 0;
  pthread_cond_destroy(&w->done_cv);
  pthread_cond_destroy(&w->cv);
  pthread_mutex_destroy(&w->mu);
  free(w);
  s->writer = NULL;
}
