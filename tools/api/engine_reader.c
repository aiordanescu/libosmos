/* osmos-serve stdout protocol reader thread (engine_impl.h): batches T lines, parses READY/NOTE/IMG/PP/DONE/ERR,
   bounds accumulated line length, and wakes server accept loop immediately on engine exit */
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine_impl.h"

static void append_tokens_locked(Run *r, const int32_t *toks, size_t count)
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

static void flush_tokens(Engine *e, long long rid, const int32_t *toks, size_t count)
{
  if (!count)
    return;
  pthread_mutex_lock(&e->mu);
  Run *r = engine_find_locked(e, rid);
  if (r)
    append_tokens_locked(r, toks, count);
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

static void run_line(Engine *e, Run *r, const char *what, const char *l, char pp_log[192])
{
  if (r->done)
    return;
  long long rid, produced;
  int32_t tok;
  unsigned held, total, reused, prompt;
  double ms, rate, pms, dms;
  char via[16] = "none";
  char finish[16] = "stop";
  unsigned gt, gh, gw;
  if (!strcmp(what, "T") && sscanf(l, "T %lld %" SCNd32, &rid, &tok) == 2)
    append_tokens_locked(r, &tok, 1);
  else if (!strcmp(what, "IMG"))
  {
    if (sscanf(l, "IMG %lld %*16s %u %u %u", &rid, &gt, &gh, &gw) == 4)
    {
      pthread_mutex_lock(&r->mu);
      r->img_grid[0] = gt, r->img_grid[1] = gh, r->img_grid[2] = gw, r->imgs++;
      pthread_cond_broadcast(&r->cv);
      pthread_mutex_unlock(&r->mu);
    }
    else
      engine_end_locked(e, r, "error", "malformed IMG line from engine");
  }
  else if (!strcmp(what, "PP") &&
           sscanf(l, "PP %lld %u %u %lf %lf %u %15s", &rid, &held, &total, &ms, &rate, &reused, via) >= 6)
  {
    const unsigned reused_c = reused <= total ? reused : total;
    const unsigned to_read = total - reused_c, done = held > reused_c ? held - reused_c : 0;
    const unsigned computed = done < to_read ? done : to_read;
    pthread_mutex_lock(&r->mu);
    r->prompt_n = total, r->prompt_done = computed, r->prompt_ms = ms, r->reused = reused_c;
    r->pp_held = held, r->pp_seq++;
    snprintf(r->via, sizeof r->via, "%s", via);
    if (held < total) /* final PP (held >= total) emits no SSE progress comment; first T wakes the worker */
      pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    snprintf(pp_log, 192, "osmos-api: request %lld: a %u-token prompt, %u reused (%s), %u of %u read in %.1f s\n", rid,
             total, reused_c, via, computed, to_read, ms / 1e3);
  }
  else if (!strcmp(what, "DONE"))
  {
    if (sscanf(l, "DONE %lld %lld %u %lf %lf %15s", &rid, &produced, &prompt, &pms, &dms, finish) == 6)
    {
      pthread_mutex_lock(&r->mu);
      r->decode_ms = dms;
      if (!r->prompt_n)
        r->prompt_n = prompt;
      if (!r->pp_seq && isfinite(pms) && pms >= 0.0)
        r->prompt_ms = pms;
      pthread_mutex_unlock(&r->mu);
      engine_end_locked(e, r, finish, NULL);
    }
    else
      engine_end_locked(e, r, "error", "malformed DONE line from engine");
  }
  else if (!strcmp(what, "ERR"))
  {
    const char *why = strchr(l + 4, ' ');
    engine_end_locked(e, r, "error", why ? why + 1 : "the engine refused it");
  }
}

static void handle_line(Engine *e, char *l)
{
  unsigned ctx;
  if (sscanf(l, "READY %u", &ctx) == 1)
  {
    pthread_mutex_lock(&e->mu);
    e->ready = true, e->max_ctx = ctx;
    pthread_mutex_unlock(&e->mu);
    fprintf(stderr, "osmos-api: the engine is ready (%u tokens of context)\n", ctx);
    return;
  }
  if (!strncmp(l, "NOTE ", 5))
  {
    unsigned long long kvt = 0;
    if (sscanf(l + 5, "kv-pool: %*u pages (%llu tokens,", &kvt) == 1 && kvt > 0)
    {
      pthread_mutex_lock(&e->mu);
      e->kv_tokens = (uint64_t)kvt;
      pthread_mutex_unlock(&e->mu);
    }
    fprintf(stderr, "osmos-api: engine: %s\n", l + 5);
    return;
  }
  long long rid;
  char what[8] = "";
  char pp_log[192] = "";
  bool unmatched_err = false;
  const bool has_rid = sscanf(l, "%7s %lld", what, &rid) == 2;
  pthread_mutex_lock(&e->mu);
  Run *r = has_rid ? engine_find_locked(e, rid) : NULL;
  if (r)
    run_line(e, r, what, l, pp_log);
  else if (!strncmp(l, "ERR ", 4) || !strncmp(l, "FATAL ", 6))
    unmatched_err = true;
  pthread_mutex_unlock(&e->mu);
  if (pp_log[0])
    fputs(pp_log, stderr);
  else if (unmatched_err)
    fprintf(stderr, "osmos-api: engine: %s\n", l);
}

static bool acc_grow(char **acc, size_t *cap, size_t need)
{
  if (need > ENGINE_LINE_MAX)
    return false;
  if (need <= *cap)
    return true;
  size_t nc = *cap ? *cap : 4096;
  while (nc < need)
    nc = nc > ENGINE_LINE_MAX / 2 ? ENGINE_LINE_MAX : nc * 2;
  char *na = realloc(*acc, nc);
  if (!na)
    return false;
  *acc = na, *cap = nc;
  return true;
}

void *engine_reader_main(void *arg)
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
        if (!acc_grow(&acc, &acc_cap, acc_n + seg + 1))
          goto lost;
        memcpy(acc + acc_n, rbuf + pos, seg), acc_n += seg;
        break;
      }
      const size_t seg = (size_t)(nl - (rbuf + pos));
      char *s;
      if (acc_n)
      {
        if (!acc_grow(&acc, &acc_cap, acc_n + seg + 1))
          goto lost;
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
        handle_line(e, s);
      }
    }
    if (batch_n)
      flush_tokens(e, batch_rid, batch_tok, batch_n), batch_n = 0;
  }
  if (false)
  {
  lost:
    if (batch_n)
      flush_tokens(e, batch_rid, batch_tok, batch_n), batch_n = 0;
    acc_n = 0;
    fprintf(stderr, "osmos-api: engine output line too long or out of memory (failing closed)\n");
  }
  if (acc_n && acc)
  {
    acc[acc_n] = 0;
    long long rid;
    int32_t tok;
    if (parse_tok_line(acc, &rid, &tok))
      flush_tokens(e, rid, &tok, 1);
    else
      handle_line(e, acc);
  }
  free(acc);
  if (fd >= 0)
    close(fd);
  pthread_mutex_lock(&e->mu);
  e->dead = true;
  for (Run *r = e->runs; r; r = r->next)
    engine_end_locked(e, r, "error", "the engine exited");
  pthread_mutex_unlock(&e->mu);
  if (e->wake_fd >= 0)
  {
    const char b = 'd';
    const ssize_t wr = write(e->wake_fd, &b, 1);
    (void)wr;
  }
  fprintf(stderr, "osmos-api: the engine exited\n");
  return NULL;
}
