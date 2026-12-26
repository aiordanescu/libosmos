/* osmos-serve stdin protocol encoders: IMG, GEN, STOP (api.h, engine_impl.h) */
#define _GNU_SOURCE
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine_impl.h"
#include "osmos/err.h"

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

bool engine_image(Engine *e, Run *r, uint64_t hash, const char *path, unsigned grid[3], bool *server_err,
                  char err[OSMOS_ERR])
{
  if (server_err)
    *server_err = false;
  char msg[PATH_MAX + 96];
  const int w = snprintf(msg, sizeof msg, "IMG rid=%lld %016llx %s\n", r->rid, (unsigned long long)hash, path);
  pthread_mutex_lock(&r->mu);
  const unsigned before = r->imgs;
  pthread_mutex_unlock(&r->mu);
  if (w <= 0 || (size_t)w >= sizeof msg || strpbrk(path, "\r\n") ||
      !engine_send_msg(e, msg, (size_t)w, ENGINE_WRITE_MS, false))
  {
    if (server_err)
      *server_err = true;
    engine_end(e, r, "error", "the engine's input closed (an image)");
    return osmos_fail(err, "the engine's input closed");
  }
  pthread_mutex_lock(&r->mu);
  while (r->imgs == before && !r->done)
    pthread_cond_wait(&r->cv, &r->mu);
  const bool ok = r->imgs > before;
  if (ok)
    memcpy(grid, r->img_grid, sizeof r->img_grid);
  else
  {
    osmos_fail(err, "%s", r->err[0] ? r->err : "the engine refused the image");
    if (server_err &&
        (!strcmp(err, "the engine exited") || !strcmp(err, "out of memory") || !strncmp(err, "malformed ", 10)))
      *server_err = true;
  }
  pthread_mutex_unlock(&r->mu);
  return ok;
}

static bool append_key_ids(char *buf, size_t cap, size_t *w, const char *key, const int32_t *ids, uint8_t n)
{
  if (!appendf(buf, cap, w, "%s=", key))
    return false;
  for (uint8_t i = 0; i < n; i++)
    if (!append_i32(buf, cap, w, i != 0, ids[i]))
      return false;
  return appendf(buf, cap, w, " ");
}

void engine_gen(Engine *e, Run *r, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, bool no_cache,
                const Sampling *s, const GenThink *think, const GenImg *img, size_t k)
{
  pthread_mutex_lock(&r->mu);
  r->gen_sent = true;
  pthread_mutex_unlock(&r->mu);
  const size_t think_cap = think && think->budget ? 768 : 0;
  const size_t cap = 256 + think_cap + 12 * n + 32 * k;
  char *msg = malloc(cap);
  if (!msg)
    return engine_end(e, r, "error", "out of memory");
  size_t w = 0;
  bool fmt_ok = appendf(msg, cap, &w, "GEN %u rid=%lld spec=%d ", max_new, r->rid, e->spec ? 1 : 0);
  if (fmt_ok && mark)
    fmt_ok = appendf(msg, cap, &w, "mark=%u ", mark);
  if (fmt_ok && no_cache)
    fmt_ok = appendf(msg, cap, &w, "cache=0 ");
  if (fmt_ok && s && s->temperature > 0)
  {
    fmt_ok = appendf(msg, cap, &w, "temp=%.9g top_p=%.9g seed=%llu ", s->temperature, s->top_p, s->seed);
    if (fmt_ok && s->top_k)
      fmt_ok = appendf(msg, cap, &w, "top_k=%u ", s->top_k);
    if (fmt_ok && s->min_p > 0.0)
      fmt_ok = appendf(msg, cap, &w, "min_p=%.9g ", s->min_p);
  }
  if (fmt_ok && think && think->budget)
  {
    fmt_ok = appendf(msg, cap, &w, "think_budget=%u think_close=%d ", think->budget, think->close);
    if (fmt_ok)
      fmt_ok = append_key_ids(msg, cap, &w, "think_force", think->force, think->n_force);
    if (fmt_ok && think->n_open)
      fmt_ok = append_key_ids(msg, cap, &w, "think_open", think->open, think->n_open);
    if (fmt_ok && think->ban >= 0)
      fmt_ok = appendf(msg, cap, &w, "think_ban=%d ", think->ban);
    if (fmt_ok && think->multi)
    {
      fmt_ok = appendf(msg, cap, &w, "think_multi=1 ");
      if (fmt_ok)
        fmt_ok = append_key_ids(msg, cap, &w, "think_force2", think->force2, think->n_force2);
    }
  }
  for (size_t i = 0; fmt_ok && i < k; i++)
    fmt_ok = appendf(msg, cap, &w, "%s%u:%016llx%s", i ? "" : "img=", img[i].at, (unsigned long long)img[i].hash,
                     i + 1 < k ? "," : " ");
  for (size_t i = 0; fmt_ok && i < n; i++)
    fmt_ok = append_i32(msg, cap, &w, i != 0, ids[i]);
  fmt_ok = fmt_ok && w + 1 < cap;
  if (fmt_ok)
    msg[w++] = '\n';
  const bool ok = fmt_ok && engine_send_msg(e, msg, w, ENGINE_WRITE_MS, false);
  free(msg);
  if (!ok)
    engine_end(e, r, "error", fmt_ok ? "the engine's input closed" : "GEN message buffer overflow");
}

Run *engine_run(Engine *e, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, bool no_cache,
                const Sampling *s, const GenThink *think, char err[OSMOS_ERR])
{
  Run *r = engine_open(e, err);
  if (r)
    engine_gen(e, r, ids, n, max_new, mark, no_cache, s, think, NULL, 0);
  return r;
}

bool engine_stop(Engine *e, Run *r)
{
  char msg[64];
  const int n = snprintf(msg, sizeof msg, "STOP %lld\n", r->rid);
  EngineSnapshot s;
  engine_snapshot(e, &s);
  if (s.dead)
    return true;
  if (n <= 0 || !engine_send_msg(e, msg, (size_t)n, ENGINE_STOP_WRITE_MS, false))
  {
    fprintf(stderr, "osmos-api: STOP %lld not sent\n", r->rid);
    return false;
  }
  return true;
}
