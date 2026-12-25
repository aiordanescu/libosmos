/* bounded stdin line reader thread with self-pipe SIGTERM/SIGINT wakeup, condvar backpressure,
   and per-instance LineEv tracking (zero mutable globals except POSIX sig_atomic_t wake fd) */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "libevt/runtime/context.h"
#include "multi.h"

#define SERVE_LINE_MIN (16u << 20)
#define SERVE_LINE_CAP (256u << 20)
#define SERVE_IN_CHUNK 65536u
#define SERVE_OWN_THRESH (256u << 10) /* reuse reader buffer up to 256 KiB across GEN lines (avoids realloc cascade) */
#define SERVE_LINE_Q_MAX 64u
#define SERVE_LINE_BYTES_MAX (64u << 20)

/* POSIX sigaction passes no user context; lock-free atomics are async-signal-safe and TSan-clean across threads */
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "atomic int must be lock-free for signal handler");
static _Atomic int g_sig_wfd = -1;
static _Atomic int g_sig_stop = 0;

static void on_term_signal(int sig)
{
  (void)sig;
  atomic_store_explicit(&g_sig_stop, 1, memory_order_relaxed);
  const int fd = atomic_load_explicit(&g_sig_wfd, memory_order_relaxed);
  if (fd >= 0)
  {
    const char b = 's';
    const ssize_t r = write(fd, &b, 1);
    (void)r;
  }
}

bool stdin_reader_sig_stopped(const StdinReader *r)
{
  return r && r->install_signals && atomic_load_explicit(&g_sig_stop, memory_order_relaxed) != 0;
}

typedef struct StdinBuf
{
  int fd;
  int wake_fd;
  bool check_sig;
  char data[SERVE_IN_CHUNK];
  size_t pos, len;
  bool eof, io_err, woken;
} StdinBuf;

/* buffered chunked stdin line read with poll() wakeup on wake_fd; returns length >= 0, -1 EOF/wake, -2 OOM, -3 I/O err */
static ssize_t read_bounded_line(StdinBuf *in, char **buf, size_t *cap, size_t line_max, bool *too_long, bool *has_nul)
{
  *too_long = false, *has_nul = false;
  size_t len = 0;
  for (;;)
  {
    if (in->check_sig && atomic_load_explicit(&g_sig_stop, memory_order_relaxed))
    {
      in->woken = true;
      break;
    }
    if (in->pos == in->len)
    {
      if (in->eof || in->woken || in->io_err)
        break;
      struct pollfd pfds[2] = {{in->fd, POLLIN, 0}, {in->wake_fd, POLLIN, 0}};
      int pr;
      do
        pr = poll(pfds, 2, -1);
      while (pr < 0 && errno == EINTR);
      if (pr < 0)
      {
        in->io_err = true;
        break;
      }
      if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))
      {
        in->woken = true;
        break;
      }
      ssize_t k;
      do
        k = read(in->fd, in->data, sizeof in->data);
      while (k < 0 && errno == EINTR);
      if (k < 0)
      {
        in->io_err = true;
        break;
      }
      if (k == 0)
      {
        in->eof = true;
        break;
      }
      in->pos = 0, in->len = (size_t)k;
    }
    const char *p = in->data + in->pos;
    const size_t avail = in->len - in->pos;
    const char *nl = memchr(p, '\n', avail);
    const size_t seg = nl ? (size_t)(nl - p) : avail;
    if (seg && memchr(p, '\0', seg))
      *has_nul = true;
    if (!*too_long && seg)
    {
      const size_t room = line_max - len;
      const size_t take = seg > room ? room : seg;
      if (seg > room)
        *too_long = true;
      if (take)
      {
        if (len + take + 1 > *cap)
        {
          size_t nc = *cap ? *cap : 4096;
          while (nc < len + take + 1)
            nc = nc > (line_max + 1) / 2 ? line_max + 1 : nc * 2;
          char *nb = realloc(*buf, nc);
          if (!nb)
            return -2;
          *buf = nb, *cap = nc;
        }
        memcpy(*buf + len, p, take);
        len += take;
      }
    }
    in->pos += seg + (nl ? 1 : 0);
    if (nl)
    {
      if (!*buf)
      {
        *buf = malloc(256);
        if (!*buf)
          return -2;
        *cap = 256;
      }
      (*buf)[len] = 0;
      return (ssize_t)len;
    }
  }
  if (in->io_err)
    return -3;
  /* woken (a signal, a stop) mid-line: the bytes so far are not a command - dropped, never run cut short (EOF's
     unterminated last line alone is taken whole) */
  if (in->woken || (!len && !*too_long && !*has_nul))
    return -1;
  if (!*buf)
  {
    *buf = malloc(256);
    if (!*buf)
      return -2;
    *cap = 256;
  }
  (*buf)[len] = 0;
  return (ssize_t)len;
}

static bool post_ev_gen(Multi *m, LineKind kind, bool has_rid, long long rid, char *owned_line, const Gen *gen,
                        size_t bytes)
{
  StdinReader *r = &m->reader;
  if (kind != LINE_QUIT)
  {
    pthread_mutex_lock(&r->mu);
    while (!r->stopping &&
           (r->queued_n >= SERVE_LINE_Q_MAX || (r->queued_n > 0 && r->queued_bytes >= SERVE_LINE_BYTES_MAX)))
      pthread_cond_wait(&r->cv, &r->mu);
    const bool stop = r->stopping;
    pthread_mutex_unlock(&r->mu);
    if (stop)
      return free(owned_line), false;
  }
  LineEv *ev = calloc(1, sizeof *ev);
  Context *ctx = ev ? context_create(ev, multi_on_line) : NULL;
  if (!ctx)
  {
    pthread_mutex_lock(&r->mu);
    if (!r->stopping)
      r->oom_error = true;
    pthread_mutex_unlock(&r->mu);
    return free(owned_line), free(ev), false;
  }
  ev->m = m, ev->kind = kind, ev->has_rid = has_rid, ev->rid = rid, ev->line = owned_line, ev->bytes = bytes;
  if (gen)
    ev->gen = *gen;
  pthread_mutex_lock(&r->mu);
  ev->next = r->head;
  if (r->head)
    r->head->prev = ev;
  r->head = ev;
  r->queued_n++, r->queued_bytes += bytes;
  pthread_mutex_unlock(&r->mu);
  const int prio = kind == LINE_QUIT ? PRIO_CTRL : PRIO_LINE;
  if (!engine_add(m->evt, ctx, prio))
  {
    stdin_reader_release_ev(r, ev);
    pthread_mutex_lock(&r->mu);
    if (!r->stopping)
      r->oom_error = true;
    pthread_mutex_unlock(&r->mu);
    free(ev->line), free(ev), context_destroy(ctx);
    return false;
  }
  return true;
}

static bool post_ev(Multi *m, LineKind kind, bool has_rid, long long rid, char *owned_line, size_t bytes)
{
  return post_ev_gen(m, kind, has_rid, rid, owned_line, NULL, bytes);
}

/* Return true iff a complete '\n'-terminated line is already available without blocking (refilling in->data via
   at most one poll(0)-guarded read so simultaneous multi-agent bursts coalesce without ever stalling on a partial line) */
static bool stdin_has_complete_line(StdinBuf *in)
{
  if (in->pos < in->len && memchr(in->data + in->pos, '\n', in->len - in->pos))
    return true;
  if (in->eof || in->woken || in->io_err)
    return false;
  if (in->check_sig && atomic_load_explicit(&g_sig_stop, memory_order_relaxed))
  {
    in->woken = true;
    return false;
  }
  struct pollfd pfds[2] = {{in->fd, POLLIN, 0}, {in->wake_fd, POLLIN, 0}};
  int pr;
  do
    pr = poll(pfds, 2, 0);
  while (pr < 0 && errno == EINTR);
  if (pr <= 0)
    return false;
  if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))
  {
    in->woken = true;
    return false;
  }
  if (!(pfds[0].revents & POLLIN))
    return false;
  const size_t rem = (in->pos < in->len && in->len <= sizeof in->data) ? in->len - in->pos : 0;
  if (rem && in->pos)
    memmove(in->data, in->data + in->pos, rem);
  in->pos = 0, in->len = rem;
  if (rem >= sizeof in->data)
    return false;
  char *const dst = in->data + rem;
  const size_t room = sizeof in->data - rem;
  ssize_t k;
  do
    k = read(in->fd, dst, room);
  while (k < 0 && errno == EINTR);
  if (k < 0)
  {
    in->io_err = true;
    return false;
  }
  if (k == 0)
  {
    in->eof = true;
    return false;
  }
  in->len = rem + (size_t)k;
  return memchr(in->data, '\n', in->len) != NULL;
}

typedef struct PendingGen
{
  Gen g;
  size_t bytes;
} PendingGen;

static bool flush_pending_gen(Multi *m, PendingGen *pend, size_t *np, size_t *pbytes)
{
  for (size_t i = 0; i < *np; i++)
  {
    if (!post_ev_gen(m, LINE_GEN, pend[i].g.has_rid, pend[i].g.rid, NULL, &pend[i].g, pend[i].bytes))
    {
      for (size_t j = i; j < *np; j++)
        gen_free(&pend[j].g);
      *np = 0, *pbytes = 0;
      return false;
    }
  }
  *np = 0, *pbytes = 0;
  return true;
}

static void *reader_thread(void *arg)
{
  Multi *m = arg;
  StdinReader *r = &m->reader;
  const size_t need = (size_t)m->sv->max_ctx * 12 + 4096;
  const size_t line_max = need > SERVE_LINE_CAP ? SERVE_LINE_CAP : need > SERVE_LINE_MIN ? need : SERVE_LINE_MIN;
  StdinBuf *in = calloc(1, sizeof *in);
  if (!in)
  {
    pthread_mutex_lock(&r->mu);
    r->oom_error = true;
    pthread_mutex_unlock(&r->mu);
    if (!post_ev(m, LINE_QUIT, false, 0, NULL, 0))
      engine_stop(m->evt);
    return NULL;
  }
  in->fd = r->in_fd, in->wake_fd = r->wake_rfd, in->check_sig = r->install_signals;
  char *buf = NULL;
  size_t cap = 0;
  bool quit_sent = false, too_long = false, has_nul = false;
  PendingGen pend[OSMOS_MAX_LANES];
  size_t np = 0, pbytes = 0;
  size_t max_batch = m->n > 1 ? (size_t)m->n : 1u;
  if (max_batch > OSMOS_MAX_LANES)
    max_batch = OSMOS_MAX_LANES;
  if (max_batch > SERVE_LINE_Q_MAX / 2u)
    max_batch = SERVE_LINE_Q_MAX / 2u;
  ssize_t len;
  while ((len = read_bounded_line(in, &buf, &cap, line_max, &too_long, &has_nul)) >= 0)
  {
    if (too_long || has_nul)
    {
      if (np && !flush_pending_gen(m, pend, &np, &pbytes))
        break;
      const char *why = too_long ? "command line past maximum length" : "NUL byte in command line";
      long long rid = 0;
      const bool hr = m->framed && gen_line_rid(buf, (size_t)len, &rid);
      free(buf), buf = NULL, cap = 0; /* never pin a 256 MiB buffer after a rejected line */
      char *msg = strdup(why);
      if (!msg || !post_ev(m, LINE_ERR, hr, rid, msg, strlen(why) + 1))
      {
        if (!msg)
        {
          pthread_mutex_lock(&r->mu);
          r->oom_error = true;
          pthread_mutex_unlock(&r->mu);
        }
        break;
      }
      continue;
    }
    while (len && buf[len - 1] == '\r')
      buf[--len] = 0;
    if (!strcmp(buf, "QUIT"))
    {
      if (np && !flush_pending_gen(m, pend, &np, &pbytes))
        break;
      quit_sent = post_ev(m, LINE_QUIT, false, 0, NULL, 0);
      break;
    }
    if (!strncmp(buf, "GEN ", 4))
    {
      Gen g;
      char why[256] = "";
      if (!gen_parse(buf, &g, why, sizeof why))
      {
        if (np && !flush_pending_gen(m, pend, &np, &pbytes))
          break;
        char *msg = strdup(why);
        if (!msg || !post_ev(m, LINE_ERR, g.has_rid, g.rid, msg, strlen(why) + 1))
        {
          if (!msg)
          {
            pthread_mutex_lock(&r->mu);
            r->oom_error = true;
            pthread_mutex_unlock(&r->mu);
          }
          break;
        }
      }
      else
      {
        const size_t gbytes = (size_t)g.n * sizeof *g.ids + (size_t)g.n_img * sizeof *g.img + sizeof g;
        pend[np++] = (PendingGen){g, gbytes};
        pbytes += gbytes;
        /* Coalesce immediately-available sibling GEN lines before waking PRIO_TURN so simultaneous multi-agent
           arrivals deterministically batch into one conv_read_batch with zero added latency on S=1 */
        if ((np >= max_batch || pbytes >= SERVE_LINE_BYTES_MAX / 2u || !stdin_has_complete_line(in)) &&
            !flush_pending_gen(m, pend, &np, &pbytes))
          break;
      }
      if (cap > SERVE_OWN_THRESH)
        free(buf), buf = NULL, cap = 0;
      continue;
    }
    if (np && !flush_pending_gen(m, pend, &np, &pbytes))
      break;
    char *owned;
    if ((size_t)len >= SERVE_OWN_THRESH)
      owned = buf, buf = NULL, cap = 0;
    else if (!(owned = strdup(buf)))
    {
      pthread_mutex_lock(&r->mu);
      r->oom_error = true;
      pthread_mutex_unlock(&r->mu);
      break;
    }
    if (!post_ev(m, LINE_CMD, false, 0, owned, (size_t)len + 1))
      break;
  }
  if (np)
    (void)flush_pending_gen(m, pend, &np, &pbytes);
  if (len == -2)
  {
    pthread_mutex_lock(&r->mu);
    r->oom_error = true;
    pthread_mutex_unlock(&r->mu);
  }
  else if (len == -3)
  {
    pthread_mutex_lock(&r->mu);
    r->io_error = true;
    pthread_mutex_unlock(&r->mu);
  }
  if (!quit_sent && !post_ev(m, LINE_QUIT, false, 0, NULL, 0))
    engine_stop(m->evt);
  free(buf), free(in);
  return NULL;
}

bool stdin_reader_init(StdinReader *r, int in_fd, bool install_signals)
{
  memset(r, 0, sizeof *r);
  r->in_fd = in_fd, r->wake_rfd = -1, r->wake_wfd = -1, r->install_signals = install_signals;
  int fds[2];
  if (pipe2(fds, O_NONBLOCK | O_CLOEXEC) != 0)
    return false;
  if (pthread_mutex_init(&r->mu, NULL) != 0)
    return close(fds[0]), close(fds[1]), false;
  if (pthread_cond_init(&r->cv, NULL) != 0)
    return pthread_mutex_destroy(&r->mu), close(fds[0]), close(fds[1]), false;
  r->wake_rfd = fds[0], r->wake_wfd = fds[1];
  if (install_signals)
  {
    atomic_store_explicit(&g_sig_stop, 0, memory_order_relaxed);
    atomic_store_explicit(&g_sig_wfd, r->wake_wfd, memory_order_relaxed);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_term_signal;
    /* SA_RESTART: the signal may land on the thread writing stdout (a T / DONE line to a slow client): its write
       restarted, not failed with EINTR - stdio would drop the unwritten bytes of a protocol line */
    sa.sa_flags = SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
  }
  return true;
}

bool stdin_reader_start(Multi *m)
{
  if (pthread_create(&m->reader.th, NULL, reader_thread, m) != 0)
    return false;
  m->reader.started = true;
  return true;
}

void stdin_reader_signal_stop(StdinReader *r)
{
  pthread_mutex_lock(&r->mu);
  r->stopping = true;
  pthread_cond_broadcast(&r->cv);
  pthread_mutex_unlock(&r->mu);
  if (r->wake_wfd >= 0)
  {
    const char b = 'q';
    const ssize_t w = write(r->wake_wfd, &b, 1);
    (void)w;
  }
}

void stdin_reader_release_ev(StdinReader *r, LineEv *ev)
{
  pthread_mutex_lock(&r->mu);
  if (ev->prev)
    ev->prev->next = ev->next;
  else if (r->head == ev)
    r->head = ev->next;
  if (ev->next)
    ev->next->prev = ev->prev;
  ev->prev = ev->next = NULL;
  if (r->queued_n)
    r->queued_n--;
  r->queued_bytes = r->queued_bytes >= ev->bytes ? r->queued_bytes - ev->bytes : 0;
  pthread_cond_signal(&r->cv);
  pthread_mutex_unlock(&r->mu);
}

void stdin_reader_join_and_destroy(StdinReader *r)
{
  stdin_reader_signal_stop(r);
  if (r->started)
    pthread_join(r->th, NULL), r->started = false;
  if (r->install_signals)
  {
    /* Restore SIG_DFL via sigaction before closing wake_wfd so no signal can enter on_term_signal on fd reuse */
    struct sigaction dfl;
    memset(&dfl, 0, sizeof dfl);
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(SIGTERM, &dfl, NULL);
    sigaction(SIGINT, &dfl, NULL);
    atomic_store_explicit(&g_sig_wfd, -1, memory_order_relaxed);
    atomic_store_explicit(&g_sig_stop, 0, memory_order_relaxed);
  }
  LineEv *ev = r->head;
  r->head = NULL;
  while (ev)
  {
    LineEv *nx = ev->next;
    if (ev->kind == LINE_GEN)
      gen_free(&ev->gen);
    free(ev->line), free(ev);
    ev = nx;
  }
  if (r->wake_rfd >= 0)
    close(r->wake_rfd), r->wake_rfd = -1;
  if (r->wake_wfd >= 0)
    close(r->wake_wfd), r->wake_wfd = -1;
  pthread_cond_destroy(&r->cv);
  pthread_mutex_destroy(&r->mu);
}
