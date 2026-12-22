/* HTTP/1.1 body reader (api.h, http_impl.h): incremental Content-Length allocation (no upfront reservation DoS),
   rate-bounded progress deadlines + per-poll idle timeout, Expect: 100-continue error checks, and chunked decoding */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "api_util.h"
#include "http_impl.h"
#include "osmos/err.h"

#define HTTP_100_CONTINUE "HTTP/1.1 100 Continue\r\n\r\n"
#define HTTP_BODY_INIT_CAP 4096u
#define HTTP_CHUNK_LINE_MAX 1024u

static int chunk_fill(int fd, char *buf, size_t cap, size_t *at, size_t *len, double deadline, char err[OSMOS_ERR])
{
  if (*at > 0)
  {
    const size_t rem = *len - *at;
    if (rem)
      memmove(buf, buf + *at, rem);
    *len = rem, *at = 0;
  }
  if (*len >= cap)
    return osmos_fail(err, "chunk header too long"), 400;
  const ssize_t k = http_recv_by(fd, buf + *len, cap - *len, deadline);
  if (k == -2)
    return osmos_fail(err, "the request's body not whole within its deadline (%d s and %d s a MB)", API_REQUEST_S,
                      API_BODY_S_MB),
           408;
  if (k <= 0)
    return osmos_fail(err, "the connection closed in the body"), 400;
  *len += (size_t)k;
  return 0;
}

static double body_deadline(double base, size_t received)
{
  return base + (double)API_BODY_S_MB * ((double)received / (1u << 20));
}

static int read_chunked_body(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  const size_t body_max = h->body_max ? h->body_max : API_BODY_MAX;
  char *buf = rd->buf;
  size_t at = rd->body_off, len = rd->len;
  const size_t cap = API_HEAD_MAX;
  if (rd->cont && at == len && !http_stream_raw(h->fd, HTTP_100_CONTINUE, sizeof HTTP_100_CONTINUE - 1))
    return http_head_free(rd), osmos_fail(err, "the connection closed before the body"), 400;
  char *out = NULL;
  size_t out_n = 0, out_cap = 0;
  for (;;)
  {
    const double deadline = body_deadline(rd->deadline, out_n);
    char *le = NULL;
    while (!(le = memmem(buf + at, len - at, "\r\n", 2)))
    {
      if (len - at >= HTTP_CHUNK_LINE_MAX)
        return free(out), http_head_free(rd), osmos_fail(err, "chunk header too long"), 400;
      const int st = chunk_fill(h->fd, buf, cap, &at, &len, deadline, err);
      if (st)
        return free(out), http_head_free(rd), st;
    }
    const size_t llen = (size_t)(le - (buf + at));
    if (!llen || llen >= HTTP_CHUNK_LINE_MAX || memchr(buf + at, '\n', llen) || memchr(buf + at, '\r', llen) ||
        memchr(buf + at, 0, llen))
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk header"), 400;
    size_t sz = 0, i = 0;
    int hv;
    while (i < llen && (hv = api_hex_val((unsigned char)buf[at + i])) >= 0)
    {
      if (sz > (body_max - (size_t)hv) / 16)
        return free(out), http_head_free(rd), osmos_fail(err, "a body past %zu bytes", body_max), 413;
      sz = sz * 16 + (size_t)hv;
      i++;
    }
    if (!i)
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk size"), 400;
    while (i < llen && (buf[at + i] == ' ' || buf[at + i] == '\t'))
      i++;
    if (i < llen && buf[at + i] != ';')
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk header"), 400;
    at = (size_t)(le + 2 - buf);
    if (!sz)
    {
      size_t tbytes = 0;
      for (;;)
      {
        char *te = NULL;
        while (!(te = memmem(buf + at, len - at, "\r\n", 2)))
        {
          if (tbytes + (len - at) >= API_HEAD_MAX)
            return free(out), http_head_free(rd), osmos_fail(err, "chunk trailers too large"), 431;
          const int st = chunk_fill(h->fd, buf, cap, &at, &len, deadline, err);
          if (st)
            return free(out), http_head_free(rd), st;
        }
        const size_t tl = (size_t)(te - (buf + at));
        if (memchr(buf + at, '\n', tl) || memchr(buf + at, '\r', tl) || memchr(buf + at, 0, tl))
          return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk trailer"), 400;
        at = (size_t)(te + 2 - buf);
        tbytes += tl + 2;
        if (!tl)
          break;
        if (tbytes >= API_HEAD_MAX)
          return free(out), http_head_free(rd), osmos_fail(err, "chunk trailers too large"), 431;
      }
      if (!out && !(out = malloc(1)))
        return http_head_free(rd), osmos_fail(err, "out of memory"), 500;
      out[out_n] = 0;
      h->body = out, h->body_n = out_n;
      http_head_free(rd);
      return 0;
    }
    if (sz > body_max - out_n)
      return free(out), http_head_free(rd), osmos_fail(err, "a body past %zu bytes", body_max), 413;
    size_t got = 0;
    while (got < sz)
    {
      if (at < len)
      {
        const size_t take = (len - at) < (sz - got) ? (len - at) : (sz - got);
        const size_t need = out_n + take + 1;
        if (need > out_cap)
        {
          size_t nc = out_cap ? out_cap : HTTP_BODY_INIT_CAP;
          while (nc < need)
            nc = nc > (body_max + 1) / 2 ? body_max + 1 : nc * 2;
          char *no = realloc(out, nc);
          if (!no)
            return free(out), http_head_free(rd), osmos_fail(err, "out of memory"), 500;
          out = no, out_cap = nc;
        }
        memcpy(out + out_n, buf + at, take);
        out_n += take, got += take, at += take;
      }
      else
      {
        const int st = chunk_fill(h->fd, buf, cap, &at, &len, body_deadline(rd->deadline, out_n), err);
        if (st)
          return free(out), http_head_free(rd), st;
      }
    }
    while (len - at < 2)
    {
      const int st = chunk_fill(h->fd, buf, cap, &at, &len, body_deadline(rd->deadline, out_n), err);
      if (st)
        return free(out), http_head_free(rd), st;
    }
    if (buf[at] != '\r' || buf[at + 1] != '\n')
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunked body"), 400;
    at += 2;
  }
}

/* incremental Content-Length allocation (bounded by actual bytes received) + progress & idle deadlines */
int http_read_body(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  if (rd->chunked)
    return read_chunked_body(h, rd, err);
  const size_t length = rd->content_len;
  const size_t have = rd->len - rd->body_off;
  size_t got = have < length ? have : length;
  size_t cap = got + 1 < HTTP_BODY_INIT_CAP ? HTTP_BODY_INIT_CAP : got + 1;
  if (cap > length + 1)
    cap = length + 1;
  char *body = malloc(cap);
  if (!body)
    return http_head_free(rd), osmos_fail(err, "out of memory"), 500;
  if (got)
    memcpy(body, rd->buf + rd->body_off, got);
  const bool want_cont = rd->cont;
  const double base_dl = rd->deadline;
  http_head_free(rd);
  if (want_cont && got < length && !http_stream_raw(h->fd, HTTP_100_CONTINUE, sizeof HTTP_100_CONTINUE - 1))
    return free(body), osmos_fail(err, "the connection closed before the body"), 400;
  while (got < length)
  {
    if (got == cap - 1)
    {
      const size_t nc = cap > (length + 1) / 2 ? length + 1 : cap * 2;
      char *nb = realloc(body, nc);
      if (!nb)
        return free(body), osmos_fail(err, "out of memory"), 500;
      body = nb, cap = nc;
    }
    const size_t space = (cap - 1) - got;
    const size_t rem = length - got;
    const ssize_t k = http_recv_by(h->fd, body + got, space < rem ? space : rem, body_deadline(base_dl, got));
    if (k == -2)
      return free(body),
             osmos_fail(err, "the request's body not whole within its deadline (%d s and %d s a MB)", API_REQUEST_S,
                        API_BODY_S_MB),
             408;
    if (k <= 0)
      return free(body), osmos_fail(err, "the connection closed in the body"), 400;
    got += (size_t)k;
  }
  body[got] = 0;
  h->body = body, h->body_n = got;
  return 0;
}
