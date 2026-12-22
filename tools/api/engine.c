/* osmos-serve child process lifecycle, bounded non-blocking pipe writes, metrics, and deadlock-free shutdown */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include "api_util.h"
#include "engine_impl.h"
#include "osmos/err.h"

static MetricFinish finish_bucket(const char *finish)
{
  if (!strcmp(finish, "stop"))
    return METRIC_STOP;
  if (!strcmp(finish, "length"))
    return METRIC_LENGTH;
  if (!strcmp(finish, "cancel"))
    return METRIC_CANCEL;
  return METRIC_ERROR;
}

static MetricVia via_bucket(const char *via)
{
  if (!strcmp(via, "held"))
    return METRIC_VIA_HELD;
  if (!strcmp(via, "rollback"))
    return METRIC_VIA_ROLLBACK;
  if (!strcmp(via, "prompt-point"))
    return METRIC_VIA_PROMPT_POINT;
  if (!strcmp(via, "user-point"))
    return METRIC_VIA_USER_POINT;
  if (!strcmp(via, "slot"))
    return METRIC_VIA_SLOT;
  return METRIC_VIA_NONE;
}

/* lock order: e->mu -> r->mu; accumulates lifetime metrics once when r->done transitions false -> true */
void engine_end_locked(Engine *e, Run *r, const char *finish, const char *why)
{
  pthread_mutex_lock(&r->mu);
  if (!r->done)
  {
    snprintf(r->finish, sizeof r->finish, "%s", finish);
    if (why)
      snprintf(r->err, sizeof r->err, "%s", why);
    r->done = true;
    /* only count runs whose GEN was actually dispatched (not pre-GEN cancelled vision staging runs) */
    if (r->gen_sent)
    {
      const MetricFinish fb = finish_bucket(finish);
      e->metrics.prompt_tokens_computed += r->prompt_done;
      e->metrics.prompt_tokens_cached += r->reused;
      e->metrics.generation_tokens += (uint64_t)r->n;
      if (r->prompt_ms > 0.0 && isfinite(r->prompt_ms))
        e->metrics.prompt_seconds += r->prompt_ms / 1e3;
      if (r->decode_ms > 0.0 && isfinite(r->decode_ms))
        e->metrics.decode_seconds += r->decode_ms / 1e3;
      e->metrics.requests[fb]++;
      r->counted = true, r->counted_bucket = fb;
      if (r->pp_seq > 0)
        e->metrics.prompt_reuse[via_bucket(r->via)]++;
    }
    if (e->metrics.running > 0)
      e->metrics.running--;
    pthread_cond_broadcast(&r->cv);
  }
  pthread_mutex_unlock(&r->mu);
}

void engine_end(Engine *e, Run *r, const char *finish, const char *why)
{
  pthread_mutex_lock(&e->mu);
  engine_end_locked(e, r, finish, why);
  pthread_mutex_unlock(&e->mu);
}

void engine_mark_error(Engine *e, Run *r)
{
  pthread_mutex_lock(&e->mu);
  pthread_mutex_lock(&r->mu);
  const bool was_done = r->done;
  if (r->counted && r->counted_bucket != METRIC_ERROR)
  {
    if (e->metrics.requests[r->counted_bucket] > 0)
      e->metrics.requests[r->counted_bucket]--;
    e->metrics.requests[METRIC_ERROR]++;
    r->counted_bucket = METRIC_ERROR;
  }
  pthread_mutex_unlock(&r->mu);
  if (!was_done)
    engine_end_locked(e, r, "error", "out of memory");
  pthread_mutex_unlock(&e->mu);
}

Run *engine_find_locked(Engine *e, long long rid)
{
  for (Run *r = e->runs; r; r = r->next)
    if (r->rid == rid)
      return r;
  return NULL;
}

/* write bytes to child stdin (under wmu); bounded by timeout_ms and woken promptly by e->quitting;
   closes e->in_fd on any partial-write failure/timeout so a truncated line never corrupts framing */
bool engine_send_msg(Engine *e, const char *msg, size_t w, int timeout_ms, bool allow_during_quit)
{
  bool ok = true;
  pthread_mutex_lock(&e->wmu);
  if (e->in_fd < 0 || (!allow_during_quit && atomic_load_explicit(&e->quitting, memory_order_acquire)))
  {
    pthread_mutex_unlock(&e->wmu);
    return false;
  }
  const int64_t deadline = timeout_ms >= 0 ? api_now_ms() + timeout_ms : 0;
  size_t at = 0;
  bool pipe_err = false;
  while (ok && at < w)
  {
    if (!allow_during_quit && atomic_load_explicit(&e->quitting, memory_order_acquire))
    {
      ok = false;
      break;
    }
    int slice = ENGINE_POLL_SLICE_MS;
    if (timeout_ms >= 0)
    {
      const int64_t rem = deadline - api_now_ms();
      if (rem <= 0)
      {
        ok = false;
        break;
      }
      if (rem < slice)
        slice = (int)rem;
    }
    struct pollfd p = {e->in_fd, POLLOUT, 0};
    const int pr = poll(&p, 1, slice);
    if (pr == 0)
      continue;
    if (pr < 0)
    {
      if (errno == EINTR)
        continue;
      ok = false, pipe_err = true;
      break;
    }
    if (p.revents & (POLLERR | POLLHUP | POLLNVAL))
    {
      ok = false, pipe_err = true;
      break;
    }
    ssize_t k;
    do
      k = write(e->in_fd, msg + at, w - at);
    while (k < 0 && errno == EINTR);
    if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
      continue;
    if (k <= 0)
    {
      ok = false, pipe_err = true;
      break;
    }
    at += (size_t)k;
  }
  if (!ok && (pipe_err || at > 0) && e->in_fd >= 0)
    close(e->in_fd), e->in_fd = -1; /* fail closed: never leave a half-written command in the pipe */
  pthread_mutex_unlock(&e->wmu);
  return ok;
}

bool engine_start(Engine *e, char *const argv[], bool spec, int wake_fd, char err[OSMOS_ERR])
{
  memset(e, 0, sizeof *e);
  e->in_fd = e->out_fd = -1, e->wake_fd = wake_fd;
  atomic_init(&e->quitting, false);
  int in[2] = {-1, -1}, out[2] = {-1, -1};
  if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC))
  {
    const int se = errno;
    if (in[0] >= 0)
      close(in[0]), close(in[1]);
    if (out[0] >= 0)
      close(out[0]), close(out[1]);
    return osmos_fail(err, "pipes: %s", strerror(se));
  }
#ifdef F_SETPIPE_SZ
  (void)fcntl(in[1], F_SETPIPE_SZ, ENGINE_PIPE_IN_BYTES);
  (void)fcntl(out[1], F_SETPIPE_SZ, ENGINE_PIPE_OUT_BYTES);
#endif
  pthread_mutex_init(&e->mu, NULL);
  pthread_mutex_init(&e->wmu, NULL);
  e->spec = spec, e->next_rid = 1;
  const pid_t ppid = getpid();
  e->pid = fork();
  if (e->pid < 0)
  {
    const int se = errno;
    close(in[0]), close(in[1]), close(out[0]), close(out[1]);
    pthread_mutex_destroy(&e->mu), pthread_mutex_destroy(&e->wmu);
    return osmos_fail(err, "fork: %s", strerror(se));
  }
  if (e->pid == 0)
  {
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() != ppid) /* parent died before prctl ran */
      _exit(127);
    if (out[1] == STDIN_FILENO)
    {
      const int moved = fcntl(out[1], F_DUPFD_CLOEXEC, 3);
      if (moved < 0)
        _exit(127);
      out[1] = moved;
    }
    if (in[0] == STDIN_FILENO ? fcntl(STDIN_FILENO, F_SETFD, 0) < 0 : dup2(in[0], STDIN_FILENO) < 0)
      _exit(127);
    if (out[1] == STDOUT_FILENO ? fcntl(STDOUT_FILENO, F_SETFD, 0) < 0 : dup2(out[1], STDOUT_FILENO) < 0)
      _exit(127);
    execv(argv[0], argv);
    fprintf(stderr, "osmos-api: %s: %s\n", argv[0], strerror(errno));
    _exit(127);
  }
  close(in[0]), close(out[1]);
  /* non-blocking write-end so bounded poll() writes never deadlock on a full pipe */
  const int fl = fcntl(in[1], F_GETFL, 0);
  if (fl >= 0)
    (void)fcntl(in[1], F_SETFL, fl | O_NONBLOCK);
  e->in_fd = in[1], e->out_fd = out[0], e->reader_started = false;
  signal(SIGPIPE, SIG_IGN);
  if (pthread_create(&e->reader, NULL, engine_reader_main, e))
  {
    close(e->in_fd), close(e->out_fd), e->in_fd = e->out_fd = -1;
    kill(e->pid, SIGTERM);
    while (waitpid(e->pid, NULL, 0) < 0 && errno == EINTR)
      ;
    e->pid = 0;
    pthread_mutex_destroy(&e->mu), pthread_mutex_destroy(&e->wmu);
    return osmos_fail(err, "the engine's reader did not start");
  }
  e->reader_started = true;
  return true;
}

void engine_snapshot(Engine *e, EngineSnapshot *out)
{
  pthread_mutex_lock(&e->mu);
  out->metrics = e->metrics;
  out->ready = e->ready && !e->dead;
  out->dead = e->dead;
  out->max_ctx = out->ready ? e->max_ctx : 0;
  out->kv_tokens = e->kv_tokens;
  pthread_mutex_unlock(&e->mu);
}

bool engine_ready(Engine *e, unsigned *max_ctx)
{
  EngineSnapshot s;
  engine_snapshot(e, &s);
  if (s.ready && max_ctx)
    *max_ctx = s.max_ctx;
  return s.ready;
}

void engine_note_stuck(Engine *e)
{
  pthread_mutex_lock(&e->mu);
  e->metrics.loop_stuck++;
  pthread_mutex_unlock(&e->mu);
}

Run *engine_open(Engine *e, char err[OSMOS_ERR])
{
  Run *r = calloc(1, sizeof *r);
  if (!r)
    return osmos_fail(err, "out of memory"), NULL;
  pthread_mutex_init(&r->mu, NULL);
  api_cond_init_monotonic(&r->cv);
  pthread_mutex_lock(&e->mu);
  if (!e->ready || e->dead)
  {
    const bool dead = e->dead;
    pthread_mutex_unlock(&e->mu);
    pthread_mutex_destroy(&r->mu), pthread_cond_destroy(&r->cv);
    return free(r), osmos_fail(err, "%s", dead ? "the engine exited" : "the engine is not ready (loading)"), NULL;
  }
  r->rid = e->next_rid++;
  r->next = e->runs, e->runs = r;
  e->metrics.running++;
  pthread_mutex_unlock(&e->mu);
  return r;
}

void engine_release(Engine *e, Run *r)
{
  pthread_mutex_lock(&e->mu);
  engine_end_locked(e, r, "cancel", NULL);
  for (Run **p = &e->runs; *p; p = &(*p)->next)
    if (*p == r)
    {
      *p = r->next;
      break;
    }
  pthread_mutex_unlock(&e->mu);
  free(r->tok);
  pthread_mutex_destroy(&r->mu), pthread_cond_destroy(&r->cv);
  free(r);
}

static void log_child_status(int st)
{
  if (WIFEXITED(st))
  {
    const int code = WEXITSTATUS(st);
    if (code != 0)
      fprintf(stderr, "osmos-api: engine exited with status %d\n", code);
  }
  else if (WIFSIGNALED(st))
  {
    const int sig = WTERMSIG(st);
    fprintf(stderr, "osmos-api: engine killed by signal %d (%s)%s\n", sig, strsignal(sig),
            sig == SIGKILL ? " — check dmesg/OOM" : "");
  }
}

/* graceful shutdown: sets quitting (unblocking any blocked GEN/IMG writer within 50ms); on forced stop (wait_s <= 0)
   SIGKILLs child immediately without waiting on wmu; otherwise sends bounded QUIT\n, closes stdin, waits up to wait_s
   before SIGKILL (sooner if *stops reaches 2), and joins reader thread */
bool engine_quit(Engine *e, int wait_s, const _Atomic int *stops)
{
  atomic_store_explicit(&e->quitting, true, memory_order_release);
  pthread_mutex_lock(&e->mu);
  const bool ready = e->ready, dead = e->dead;
  pthread_mutex_unlock(&e->mu);
  bool clean = true;
  if (wait_s <= 0)
  {
    if (e->pid > 0)
    {
      kill(e->pid, SIGKILL);
      int st = 0;
      while (waitpid(e->pid, &st, 0) < 0 && errno == EINTR)
        ;
      e->pid = 0;
      clean = false;
    }
    pthread_mutex_lock(&e->wmu);
    if (e->in_fd >= 0)
      close(e->in_fd), e->in_fd = -1;
    pthread_mutex_unlock(&e->wmu);
  }
  else
  {
    if (ready && !dead)
      (void)engine_send_msg(e, "QUIT\n", 5, ENGINE_QUIT_WRITE_MS, true);
    pthread_mutex_lock(&e->wmu);
    if (e->in_fd >= 0)
      close(e->in_fd), e->in_fd = -1;
    pthread_mutex_unlock(&e->wmu);
    if (!ready && !dead && e->pid > 0)
      kill(e->pid, SIGTERM);
    if (e->pid > 0)
    {
      const int cap_s = (ready && !dead) ? wait_s : (wait_s < ENGINE_EXIT_WAIT_S ? wait_s : ENGINE_EXIT_WAIT_S);
      const int64_t deadline = api_now_ms() + (int64_t)cap_s * 1000;
      int pfd = -1;
#ifdef SYS_pidfd_open
      pfd = (int)syscall(SYS_pidfd_open, e->pid, 0u);
#endif
      bool reaped = false;
      int st = 0;
      for (int iter = 0;; iter++)
      {
        const pid_t w = waitpid(e->pid, &st, WNOHANG);
        if (w == e->pid)
        {
          reaped = true;
          log_child_status(st);
          break;
        }
        if (w < 0 && errno == ECHILD)
        {
          reaped = true;
          break;
        }
        if (iter && stops && atomic_load_explicit(stops, memory_order_relaxed) >= 2)
          break;
        const int64_t rem = deadline - api_now_ms();
        if (rem <= 0)
          break;
        const int slice = rem < ENGINE_WAIT_SLICE_MS ? (int)rem : ENGINE_WAIT_SLICE_MS;
        if (pfd >= 0)
        {
          struct pollfd q = {pfd, POLLIN, 0};
          (void)poll(&q, 1, slice);
        }
        else
          (void)poll(NULL, 0, slice);
      }
      if (pfd >= 0)
        close(pfd);
      if (!reaped)
      {
        kill(e->pid, SIGKILL);
        while (waitpid(e->pid, &st, 0) < 0 && errno == EINTR)
          ;
        clean = false;
      }
      e->pid = 0;
    }
  }
  if (e->reader_started)
  {
    pthread_join(e->reader, NULL);
    e->reader_started = false;
  }
  return clean;
}

void engine_destroy(Engine *e)
{
  if (!e)
    return;
  if (e->reader_started || e->pid > 0)
    (void)engine_quit(e, 0, NULL);
  if (e->in_fd >= 0)
    close(e->in_fd), e->in_fd = -1;
  if (e->out_fd >= 0)
    close(e->out_fd), e->out_fd = -1;
  pthread_mutex_destroy(&e->mu);
  pthread_mutex_destroy(&e->wmu);
}
