#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include "api.h"
#include "osmos/err.h"

/* osmos-serve as the child: started with --parallel (every line carries its rid), its lines read by one thread and
   handed to the run they name; a run's GEN written under the lock. the child gone: every run ends with why */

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
static void end_locked(Engine *e, Run *r, const char *finish, const char *why)
{
  pthread_mutex_lock(&r->mu);
  if (!r->done)
  {
    snprintf(r->finish, sizeof r->finish, "%s", finish);
    if (why)
      snprintf(r->err, sizeof r->err, "%s", why);
    r->done = true;
    e->metrics.prompt_tokens_computed += r->prompt_done;
    e->metrics.prompt_tokens_cached += r->reused;
    e->metrics.generation_tokens += (uint64_t)r->n;
    if (r->prompt_ms > 0.0 && isfinite(r->prompt_ms))
      e->metrics.prompt_seconds += r->prompt_ms / 1e3;
    if (r->decode_ms > 0.0 && isfinite(r->decode_ms))
      e->metrics.decode_seconds += r->decode_ms / 1e3;
    e->metrics.requests[finish_bucket(finish)]++;
    if (r->pp_seq > 0)
      e->metrics.prompt_reuse[via_bucket(r->via)]++;
    if (e->metrics.running > 0)
      e->metrics.running--;
    pthread_cond_broadcast(&r->cv);
  }
  pthread_mutex_unlock(&r->mu);
}

static void end(Engine *e, Run *r, const char *finish, const char *why)
{
  pthread_mutex_lock(&e->mu);
  end_locked(e, r, finish, why);
  pthread_mutex_unlock(&e->mu);
}

static Run *find(Engine *e, long long rid) /* (under e->mu) */
{
  for (Run *r = e->runs; r; r = r->next)
    if (r->rid == rid)
      return r;
  return NULL;
}

static void token(Engine *e, Run *r, int tok)
{
  (void)e;
  pthread_mutex_lock(&r->mu);
  if (r->done || r->local_oom)
  {
    pthread_mutex_unlock(&r->mu);
    return;
  }
  if (r->n == r->cap)
  {
    int32_t *t = realloc(r->tok, (r->cap ? 2 * r->cap : 256) * sizeof *t);
    if (!t)
    {
      r->local_oom = true;
      pthread_cond_signal(&r->cv);
      pthread_mutex_unlock(&r->mu);
      return;
    }
    r->tok = t, r->cap = r->cap ? 2 * r->cap : 256;
  }
  r->tok[r->n++] = tok;
  pthread_cond_signal(&r->cv);
  pthread_mutex_unlock(&r->mu);
}

static void flush_tokens(Engine *e, long long rid, const int32_t *toks, size_t count)
{
  if (!count)
    return;
  pthread_mutex_lock(&e->mu);
  Run *r = find(e, rid);
  if (r)
  {
    pthread_mutex_lock(&r->mu);
    if (!r->done && !r->local_oom)
    {
      if (r->n + count > r->cap)
      {
        size_t ncap = r->cap ? r->cap : 256;
        while (ncap < r->n + count)
          ncap *= 2;
        int32_t *t = realloc(r->tok, ncap * sizeof *t);
        if (!t)
          r->local_oom = true;
        else
          r->tok = t, r->cap = ncap;
      }
      if (!r->local_oom)
        memcpy(r->tok + r->n, toks, count * sizeof *toks), r->n += count;
      pthread_cond_signal(&r->cv);
    }
    pthread_mutex_unlock(&r->mu);
  }
  pthread_mutex_unlock(&e->mu);
}

/* fast inline parse of "T <rid> <tok>" (no sscanf); non-canonical spacing falls back to line() */
static bool parse_tok_line(const char *s, long long *rid_out, int32_t *tok_out)
{
  if (s[0] != 'T' || s[1] != ' ')
    return false;
  const char *p = s + 2;
  if (*p < '0' || *p > '9')
    return false;
  unsigned long long rid = 0;
  while (*p >= '0' && *p <= '9')
  {
    if (rid > ((unsigned long long)INT64_MAX - (unsigned long long)(*p - '0')) / 10)
      return false;
    rid = rid * 10 + (unsigned long long)(*p - '0');
    p++;
  }
  if (*p != ' ')
    return false;
  p++;
  bool neg = false;
  if (*p == '-')
    neg = true, p++;
  if (*p < '0' || *p > '9')
    return false;
  unsigned long long tok = 0;
  const unsigned long long lim = (unsigned long long)INT32_MAX + (neg ? 1ull : 0ull);
  while (*p >= '0' && *p <= '9')
  {
    if (tok > (lim - (unsigned long long)(*p - '0')) / 10)
      return false;
    tok = tok * 10 + (unsigned long long)(*p - '0');
    p++;
  }
  if (*p != '\0')
    return false;
  *rid_out = (long long)rid;
  *tok_out = neg ? (tok == (unsigned long long)INT32_MAX + 1ull ? INT32_MIN : -(int32_t)tok) : (int32_t)tok;
  return true;
}

/* a run's line (under e->mu: its run held) */
static void run_line(Engine *e, Run *r, const char *what, const char *l)
{
  if (r->done)
    return;
  long long rid, produced;
  int tok;
  unsigned held, total, reused, prompt;
  double ms, rate, pms, dms;
  char via[16] = "none";
  char finish[16] = "stop";
  unsigned gt, gh, gw;
  if (!strcmp(what, "T") && sscanf(l, "T %lld %d", &rid, &tok) == 2)
    token(e, r, tok);
  else if (!strcmp(what, "IMG") && sscanf(l, "IMG %lld %*16s %u %u %u", &rid, &gt, &gh, &gw) == 4)
  {
    pthread_mutex_lock(&r->mu);
    r->img_grid[0] = gt, r->img_grid[1] = gh, r->img_grid[2] = gw, r->imgs++;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
  }
  else if (!strcmp(what, "PP") &&
           sscanf(l, "PP %lld %u %u %lf %lf %u %15s", &rid, &held, &total, &ms, &rate, &reused, via) >= 6)
  {
    const unsigned to_read = total > reused ? total - reused : 0, done = held > reused ? held - reused : 0;
    const unsigned computed = done < to_read ? done : to_read;
    pthread_mutex_lock(&r->mu);
    r->prompt_n = total, r->prompt_done = computed, r->prompt_ms = ms, r->reused = reused;
    r->pp_held = held, r->pp_seq++;
    snprintf(r->via, sizeof r->via, "%s", via);
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    /* a request's prompt: what it reused and from where, what it read (a long wait's cause in the log -
       held: the conversation as kept; rollback, prompt-point, user-point: back to there; slot: a kept one taken
       back; none: read whole) - a line a step, how far it is (held: the tokens in the state so far) */
    fprintf(stderr, "osmos-api: request %lld: a %u-token prompt, %u reused (%s), %u of %u read in %.1f s\n", rid,
            total, reused, via, computed, to_read, ms / 1e3);
  }
  else if (!strcmp(what, "DONE"))
  {
    if (sscanf(l, "DONE %lld %lld %u %lf %lf %15s", &rid, &produced, &prompt, &pms, &dms, finish) == 6)
    {
      pthread_mutex_lock(&r->mu);
      r->decode_ms = dms;
      if (!r->prompt_n)
        r->prompt_n = prompt;
      pthread_mutex_unlock(&r->mu);
    }
    end_locked(e, r, finish, NULL);
  }
  else if (!strcmp(what, "ERR"))
  {
    const char *why = strchr(l + 4, ' ');
    end_locked(e, r, "error", why ? why + 1 : "the engine refused it");
  }
}

static void line(Engine *e, char *l)
{
  unsigned ctx;
  if (sscanf(l, "READY %u", &ctx) == 1)
  {
    pthread_mutex_lock(&e->mu);
    e->ready = true, e->max_ctx = ctx;
    pthread_cond_broadcast(&e->ready_cv);
    pthread_mutex_unlock(&e->mu);
    fprintf(stderr, "osmos-api: the engine is ready (%u tokens of context)\n", ctx);
    return;
  }
  if (!strncmp(l, "NOTE ", 5))
  {
    unsigned kvt = 0;
    if (sscanf(l + 5, "kv-pool: %*u pages (%u tokens,", &kvt) == 1 && kvt > 0)
    {
      pthread_mutex_lock(&e->mu);
      e->kv_tokens = kvt;
      pthread_mutex_unlock(&e->mu);
    }
    fprintf(stderr, "osmos-api: engine: %s\n", l + 5);
    return;
  }
  long long rid;
  char what[8] = "";
  pthread_mutex_lock(&e->mu);
  Run *r = sscanf(l, "%7s %lld", what, &rid) == 2 ? find(e, rid) : NULL;
  if (r)
    run_line(e, r, what, l);
  else if (!strncmp(l, "ERR ", 4) || !strncmp(l, "FATAL ", 6)) /* FATAL: the engine exits next (its runs then ended) */
    fprintf(stderr, "osmos-api: engine: %s\n", l);
  pthread_mutex_unlock(&e->mu);
}

static void *reader(void *arg)
{
  Engine *e = arg;
  const int fd = e->out_fd;
  e->out_fd = -1;
  char rbuf[16384];
  char *acc = NULL;
  size_t acc_n = 0, acc_cap = 0;
  long long batch_rid = -1;
  int32_t batch_tok[256];
  size_t batch_n = 0;
  for (;;)
  {
    if (fd < 0)
      break;
    ssize_t k;
    do
      k = read(fd, rbuf, sizeof rbuf - 1);
    while (k < 0 && errno == EINTR);
    if (k <= 0)
      break;
    size_t pos = 0, end = (size_t)k;
    while (pos < end)
    {
      char *nl = memchr(rbuf + pos, '\n', end - pos);
      if (!nl)
      {
        const size_t seg = end - pos;
        if (acc_n + seg + 1 > acc_cap)
        {
          size_t nc = acc_cap ? acc_cap : 4096;
          while (nc < acc_n + seg + 1)
            nc *= 2;
          char *na = realloc(acc, nc);
          if (!na) /* a line cut: its tail never read as a line of its own (a DONE lost, its run held) */
            goto lost;
          acc = na, acc_cap = nc;
        }
        memcpy(acc + acc_n, rbuf + pos, seg), acc_n += seg;
        break;
      }
      const size_t seg = (size_t)(nl - (rbuf + pos));
      char *s;
      if (acc_n)
      {
        if (acc_n + seg + 1 > acc_cap)
        {
          size_t nc = acc_cap ? acc_cap : 4096;
          while (nc < acc_n + seg + 1)
            nc *= 2;
          char *na = realloc(acc, nc);
          if (!na) /* a line cut: its tail never read as a line of its own (a DONE lost, its run held) */
            goto lost;
          acc = na, acc_cap = nc;
        }
        memcpy(acc + acc_n, rbuf + pos, seg), acc[acc_n + seg] = 0;
        s = acc, acc_n = 0;
      }
      else
      {
        *nl = 0;
        s = rbuf + pos;
      }
      pos = (size_t)(nl - rbuf) + 1;
      long long rid;
      int32_t tok;
      if (parse_tok_line(s, &rid, &tok))
      {
        if (batch_n && (rid != batch_rid || batch_n == sizeof batch_tok / sizeof *batch_tok))
          flush_tokens(e, batch_rid, batch_tok, batch_n), batch_n = 0;
        batch_rid = rid, batch_tok[batch_n++] = tok;
      }
      else
      {
        if (batch_n)
          flush_tokens(e, batch_rid, batch_tok, batch_n), batch_n = 0;
        line(e, s);
      }
    }
    if (batch_n)
      flush_tokens(e, batch_rid, batch_tok, batch_n), batch_n = 0;
  }
  if (false)
  {
  lost: /* out of memory for a line: the engine's every run ended (fail closed) - the same as the engine gone */
    if (batch_n)
      flush_tokens(e, batch_rid, batch_tok, batch_n), batch_n = 0;
    acc_n = 0;
    fprintf(stderr, "osmos-api: out of memory reading the engine's lines\n");
  }
  if (acc_n && acc)
  {
    acc[acc_n] = 0;
    long long rid;
    int32_t tok;
    if (parse_tok_line(acc, &rid, &tok))
      flush_tokens(e, rid, &tok, 1);
    else
      line(e, acc);
  }
  free(acc);
  if (fd >= 0)
    close(fd);
  pthread_mutex_lock(&e->mu); /* the child is gone: every run ends, no new one starts */
  e->dead = true;
  pthread_cond_broadcast(&e->ready_cv);
  for (Run *r = e->runs; r; r = r->next)
    end_locked(e, r, "error", "the engine exited");
  pthread_mutex_unlock(&e->mu);
  fprintf(stderr, "osmos-api: the engine exited\n");
  return NULL;
}

bool engine_start(Engine *e, char *const argv[], bool spec, char err[OSMOS_ERR])
{
  int in[2] = {-1, -1}, out[2] = {-1, -1};
  if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC))
  {
    const int se = errno;
    if (in[0] >= 0)
      close(in[0]), close(in[1]);
    if (out[0] >= 0)
      close(out[0]), close(out[1]);
    return osmos_fail(err, "pipes: %s", strerror(se)), false;
  }
#ifdef F_SETPIPE_SZ
  (void)fcntl(in[1], F_SETPIPE_SZ, 1024 * 1024); /* best-effort larger pipe so long GEN lines write in fewer trips */
  (void)fcntl(out[1], F_SETPIPE_SZ, 256 * 1024);
#endif
  pthread_mutex_init(&e->mu, NULL);
  pthread_mutex_init(&e->wmu, NULL);
  pthread_cond_init(&e->ready_cv, NULL);
  memset(&e->metrics, 0, sizeof e->metrics);
  e->spec = spec, e->next_rid = 1, e->in_fd = -1, e->out_fd = -1;
  e->pid = fork();
  if (e->pid < 0)
  {
    const int se = errno;
    close(in[0]), close(in[1]), close(out[0]), close(out[1]);
    pthread_mutex_destroy(&e->mu), pthread_mutex_destroy(&e->wmu), pthread_cond_destroy(&e->ready_cv);
    return osmos_fail(err, "fork: %s", strerror(se)), false;
  }
  if (e->pid == 0)
  {
    prctl(PR_SET_PDEATHSIG, SIGTERM); /* this server gone (rig's stop): the engine with it */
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
  e->in_fd = in[1], e->out_fd = out[0], e->reader_started = false;
  signal(SIGPIPE, SIG_IGN); /* a write to a closed connection or a dead child: an error, not the end */
  if (pthread_create(&e->reader, NULL, reader, e))
  {
    close(e->in_fd), close(e->out_fd), e->in_fd = e->out_fd = -1;
    kill(e->pid, SIGTERM);
    while (waitpid(e->pid, NULL, 0) < 0 && errno == EINTR)
      ;
    e->pid = 0;
    pthread_mutex_destroy(&e->mu), pthread_mutex_destroy(&e->wmu), pthread_cond_destroy(&e->ready_cv);
    return osmos_fail(err, "the engine's reader did not start"), false;
  }
  e->reader_started = true;
  return true;
}

bool engine_ready(Engine *e, unsigned *max_ctx)
{
  pthread_mutex_lock(&e->mu);
  const bool ok = e->ready && !e->dead;
  if (ok && max_ctx)
    *max_ctx = e->max_ctx;
  pthread_mutex_unlock(&e->mu);
  return ok;
}

unsigned engine_kv_tokens(Engine *e)
{
  pthread_mutex_lock(&e->mu);
  const unsigned kvt = e->kv_tokens;
  pthread_mutex_unlock(&e->mu);
  return kvt;
}

void engine_metrics(Engine *e, EngineMetrics *out)
{
  pthread_mutex_lock(&e->mu);
  *out = e->metrics;
  pthread_mutex_unlock(&e->mu);
}

void engine_note_stuck(Engine *e)
{
  pthread_mutex_lock(&e->mu);
  e->metrics.loop_stuck++;
  pthread_mutex_unlock(&e->mu);
}

static bool appendf(char *buf, size_t cap, size_t *w, const char *fmt, ...)
{
  if (*w >= cap)
    return false;
  va_list ap;
  va_start(ap, fmt);
  const int n = vsnprintf(buf + *w, cap - *w, fmt, ap);
  va_end(ap);
  if (n < 0 || (size_t)n >= cap - *w)
    return false;
  *w += (size_t)n;
  return true;
}

static bool append_i32(char *buf, size_t cap, size_t *w, bool comma, int32_t v)
{
  char tmp[16];
  int n = 0;
  unsigned int u = v < 0 ? 0u - (unsigned int)v : (unsigned int)v;
  do
    tmp[n++] = (char)('0' + u % 10), u /= 10;
  while (u);
  const size_t need = (size_t)n + (comma ? 1 : 0) + (v < 0 ? 1 : 0);
  if (*w + need >= cap)
    return false;
  char *p = buf + *w;
  if (comma)
    *p++ = ',';
  if (v < 0)
    *p++ = '-';
  while (n)
    *p++ = tmp[--n];
  *w += need;
  return true;
}

/* bytes to the child's stdin whole (under wmu); false: its input closed */
static bool send(Engine *e, const char *msg, size_t w)
{
  bool ok = true;
  pthread_mutex_lock(&e->wmu);
  ok = e->in_fd >= 0;
  for (size_t at = 0; ok && at < w;)
  {
    ssize_t k;
    do
      k = write(e->in_fd, msg + at, w - at);
    while (k < 0 && errno == EINTR);
    ok = k > 0, at += k > 0 ? (size_t)k : 0;
  }
  pthread_mutex_unlock(&e->wmu);
  return ok;
}

Run *engine_open(Engine *e, char err[OSMOS_ERR])
{
  Run *r = calloc(1, sizeof *r);
  if (!r)
    return osmos_fail(err, "out of memory"), NULL;
  pthread_mutex_init(&r->mu, NULL);
  pthread_condattr_t cattr;
  pthread_condattr_init(&cattr);
  pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
  pthread_cond_init(&r->cv, &cattr);
  pthread_condattr_destroy(&cattr);
  pthread_mutex_lock(&e->mu);
  if (!e->ready || e->dead)
  {
    pthread_mutex_unlock(&e->mu);
    pthread_mutex_destroy(&r->mu), pthread_cond_destroy(&r->cv);
    return free(r), osmos_fail(err, "the engine is not ready"), NULL;
  }
  r->rid = e->next_rid++;
  r->next = e->runs, e->runs = r; /* registered before its first line: no line of it comes unclaimed */
  e->metrics.running++;
  pthread_mutex_unlock(&e->mu);
  return r;
}

bool engine_image(Engine *e, Run *r, uint64_t hash, const char *path, unsigned grid[3], char err[OSMOS_ERR])
{
  char msg[PATH_MAX + 96];
  const int w = snprintf(msg, sizeof msg, "IMG rid=%lld %016llx %s\n", r->rid, (unsigned long long)hash, path);
  pthread_mutex_lock(&r->mu);
  const unsigned before = r->imgs;
  pthread_mutex_unlock(&r->mu);
  if (w <= 0 || (size_t)w >= sizeof msg || strchr(path, '\n') || !send(e, msg, (size_t)w))
    return end(e, r, "error", "the engine's input closed (an image)"), osmos_fail(err, "the engine's input closed");
  pthread_mutex_lock(&r->mu); /* its answer, or the run's end (an ERR: why) */
  while (r->imgs == before && !r->done)
    pthread_cond_wait(&r->cv, &r->mu);
  const bool ok = r->imgs > before;
  if (ok)
    memcpy(grid, r->img_grid, sizeof r->img_grid);
  else
    osmos_fail(err, "%s", r->err[0] ? r->err : "the engine refused the image");
  pthread_mutex_unlock(&r->mu);
  return ok;
}

void engine_gen(Engine *e, Run *r, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, const Sampling *s,
                const GenImg *img, size_t k)
{
  const size_t cap = 256 + 12 * n + 32 * k;
  char *msg = malloc(cap);
  if (!msg)
    return end(e, r, "error", "out of memory");
  size_t w = 0;
  bool fmt_ok = appendf(msg, cap, &w, "GEN %u rid=%lld spec=%d ", max_new, r->rid, e->spec ? 1 : 0);
  if (fmt_ok && mark) /* a point osmos-serve keeps besides the prompt's (its last user turn's) */
    fmt_ok = appendf(msg, cap, &w, "mark=%u ", mark);
  if (fmt_ok && s && s->temperature > 0) /* sampled: the tokens of (seed, position) - the same seed, the same answer */
  {
    fmt_ok = appendf(msg, cap, &w, "temp=%.9g top_p=%.9g seed=%llu ", s->temperature, s->top_p, s->seed);
    if (fmt_ok && s->top_k)
      fmt_ok = appendf(msg, cap, &w, "top_k=%u ", s->top_k);
  }
  for (size_t i = 0; fmt_ok && i < k; i++) /* its images' places (each rows its grid's, IMG's answer) */
    fmt_ok = appendf(msg, cap, &w, "%s%u:%016llx%s", i ? "" : "img=", img[i].at, (unsigned long long)img[i].hash,
                     i + 1 < k ? "," : " ");
  for (size_t i = 0; fmt_ok && i < n; i++)
    fmt_ok = append_i32(msg, cap, &w, i != 0, ids[i]);
  fmt_ok = fmt_ok && w + 1 < cap;
  if (fmt_ok)
    msg[w++] = '\n';
  const bool ok = fmt_ok && send(e, msg, w);
  free(msg);
  if (!ok)
    end(e, r, "error", fmt_ok ? "the engine's input closed" : "GEN message buffer overflow");
}

Run *engine_run(Engine *e, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, const Sampling *s,
                char err[OSMOS_ERR])
{
  Run *r = engine_open(e, err);
  if (r)
    engine_gen(e, r, ids, n, max_new, mark, s, NULL, 0);
  return r;
}

void engine_stop(Engine *e, Run *r)
{
  char msg[64];
  const int n = snprintf(msg, sizeof msg, "STOP %lld\n", r->rid);
  pthread_mutex_lock(&e->mu);
  const bool dead = e->dead;
  pthread_mutex_unlock(&e->mu);
  pthread_mutex_lock(&e->wmu);
  if (!dead && e->in_fd >= 0)
  {
    size_t at = 0;
    while (at < (size_t)n)
    {
      ssize_t k;
      do
        k = write(e->in_fd, msg + at, (size_t)n - at);
      while (k < 0 && errno == EINTR);
      if (k <= 0)
      {
        fprintf(stderr, "osmos-api: STOP %lld not sent\n", r->rid);
        break;
      }
      at += (size_t)k;
    }
  }
  pthread_mutex_unlock(&e->wmu);
}

void engine_release(Engine *e, Run *r)
{
  pthread_mutex_lock(&e->mu);
  end_locked(e, r, "cancel", NULL);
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

/* the end: QUIT sent when ready (osmos-serve sets every conversation aside and writes its RAM's to their folder) or
   SIGTERM immediately while loading, then awaited before SIGKILL. true when it exited without SIGKILL */
bool engine_quit(Engine *e, int wait_s)
{
  pthread_mutex_lock(&e->mu);
  const bool ready = e->ready, dead = e->dead;
  pthread_mutex_unlock(&e->mu);
  pthread_mutex_lock(&e->wmu);
  if (ready && !dead && e->in_fd >= 0)
  {
    const char q[] = "QUIT\n";
    for (size_t at = 0; at < 5;)
    {
      ssize_t k;
      do
        k = write(e->in_fd, q + at, 5 - at);
      while (k < 0 && errno == EINTR);
      if (k <= 0)
        break;
      at += (size_t)k;
    }
  }
  if (e->in_fd >= 0)
    close(e->in_fd), e->in_fd = -1; /* its stdin's end: a QUIT too, should the line not have gone */
  pthread_mutex_unlock(&e->wmu);
  if (!ready && !dead && e->pid > 0)
    kill(e->pid, SIGTERM);
  bool clean = true;
  if (e->pid > 0)
  {
    const int limit = dead ? 30 : ready ? wait_s * 10 : 30;
    bool reaped = false;
    for (int i = 0; i < limit; i++)
    {
      int st;
      const pid_t w = waitpid(e->pid, &st, WNOHANG);
      if (w == e->pid || (w < 0 && errno == ECHILD))
      {
        reaped = true;
        break;
      }
      usleep(100 * 1000);
    }
    if (!reaped)
    {
      kill(e->pid, SIGKILL);
      while (waitpid(e->pid, NULL, 0) < 0 && errno == EINTR)
        ;
      clean = false;
    }
    e->pid = 0;
  }
  if (e->reader_started)
  {
    pthread_join(e->reader, NULL);
    e->reader_started = false;
  }
  return clean;
}

/* lifecycle teardown after engine_quit and all connections have drained (SCOPE.md) */
void engine_destroy(Engine *e)
{
  if (!e)
    return;
  if (e->in_fd >= 0)
    close(e->in_fd), e->in_fd = -1;
  if (e->out_fd >= 0)
    close(e->out_fd), e->out_fd = -1;
  pthread_mutex_destroy(&e->mu);
  pthread_mutex_destroy(&e->wmu);
  pthread_cond_destroy(&e->ready_cv);
}
