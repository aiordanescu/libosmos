/* HTTP/1.1 header reader (api.h, http_impl.h): strict RFC 9112 syntax, EINTR-safe deadline + per-poll idle recv,
   and incremental O(H) end-of-headers search */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>

#include "api_util.h"
#include "http_impl.h"
#include "osmos/err.h"
#include "server.h"

/* EINTR-safe deadline recv bounded by both total deadline and per-read API_IDLE_S idle timeout:
   >0 bytes read, 0 EOF, -1 error, -2 deadline or idle timeout passed */
ssize_t http_recv_by(int fd, void *p, size_t n, double deadline)
{
  const double idle_dl = api_now_s() + (double)API_IDLE_S;
  const double eff_dl = idle_dl < deadline ? idle_dl : deadline;
  for (;;)
  {
    const double left = eff_dl - api_now_s();
    if (left <= 0)
      return -2;
    struct pollfd q = {fd, POLLIN, 0};
    const int ms = (int)(left * 1000.0) + 1;
    const int r = poll(&q, 1, ms > 0 ? ms : 1);
    if (r == 0)
      return -2;
    if (r < 0)
    {
      if (errno == EINTR)
        continue;
      return -1;
    }
    ssize_t k;
    do
      k = recv(fd, p, n, MSG_DONTWAIT);
    while (k < 0 && errno == EINTR);
    if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
      continue; /* spurious poll wakeup: loop and recheck deadline */
    return k;
  }
}

/* RFC 9110 tchar: token characters permitted in HTTP method and header field names */
static bool is_tchar(unsigned char c)
{
  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))
    return true;
  return c == '!' || c == '#' || c == '$' || c == '%' || c == '&' || c == '\'' || c == '*' || c == '+' || c == '-' ||
         c == '.' || c == '^' || c == '_' || c == '`' || c == '|' || c == '~';
}

static bool valid_token(const char *s, size_t n)
{
  if (!n)
    return false;
  for (size_t i = 0; i < n; i++)
    if (!is_tchar((unsigned char)s[i]))
      return false;
  return true;
}

static bool valid_req_id(const char *v, size_t n)
{
  if (!n || n > 128)
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)v[i];
    if (c < 0x21 || c > 0x7e)
      return false;
  }
  return true;
}

static bool valid_header_list(const char *v, size_t n)
{
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)v[i];
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                    c == '_' || c == '.' || c == ',' || c == ' ' || c == '\t';
    if (!ok)
      return false;
  }
  return n > 0;
}

static void trim_ows(const char **v, const char **e)
{
  while (*v < *e && (**v == ' ' || **v == '\t'))
    (*v)++;
  while (*e > *v && ((*e)[-1] == ' ' || (*e)[-1] == '\t'))
    (*e)--;
}

static bool hdr_is(const char *name, size_t nlen, const char *lit)
{
  const size_t n = strlen(lit);
  return nlen == n && !strncasecmp(name, lit, n);
}

void http_head_free(HttpHead *rd)
{
  if (rd->buf)
    api_scrub(rd->buf, rd->len);
  free(rd->buf);
  rd->buf = NULL;
}

/* read and validate headers: 0 ok, -1 clean 0-byte EOF (caller closes silently), else HTTP status (err why) */
static void free_head_scrub(char *head, size_t n)
{
  if (head && n)
    api_scrub(head, n);
  free(head);
}

int http_read_head(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  memset(rd, 0, sizeof *rd);
  const size_t body_max = h->body_max ? h->body_max : API_BODY_MAX;
  char *head = malloc(API_HEAD_MAX + 1);
  if (!head)
    return osmos_fail(err, "out of memory"), 500;
  size_t n = 0;
  char *end = NULL;
  double deadline = api_now_s() + API_REQUEST_S;
  while (!end)
  {
    if (n == API_HEAD_MAX)
      return free_head_scrub(head, n), osmos_fail(err, "headers past %u bytes", API_HEAD_MAX), 431;
    const ssize_t k = http_recv_by(h->fd, head + n, API_HEAD_MAX - n, deadline);
    if (k == -2)
      return free_head_scrub(head, n), osmos_fail(err, "the request's headers not whole within %d s", API_REQUEST_S), 408;
    if (k <= 0)
    {
      free_head_scrub(head, n);
      if (!n && k == 0)
        return -1; /* idle peer closed cleanly without sending bytes */
      return osmos_fail(err, "the connection closed in the headers"), 400;
    }
    const size_t prev_n = n;
    if (!n)
      deadline = api_now_s() + API_REQUEST_S, rd->any_bytes = true;
    n += (size_t)k, head[n] = 0;
    const size_t off = prev_n > 3 ? prev_n - 3 : 0;
    end = memmem(head + off, n - off, "\r\n\r\n", 4);
  }
  const size_t head_len = (size_t)(end + 2 - head);
  if (memchr(head, 0, head_len))
    return free_head_scrub(head, n), osmos_fail(err, "NUL byte in HTTP headers"), 400;
  for (const char *p = head; p < head + head_len; p++)
    if (*p == '\r')
    {
      if (p + 1 >= head + head_len || p[1] != '\n')
        return free_head_scrub(head, n), osmos_fail(err, "bare CR in HTTP headers"), 400;
      p++;
    }
    else if (*p == '\n')
      return free_head_scrub(head, n), osmos_fail(err, "bare LF in HTTP headers"), 400;
  const char *rl_end = memmem(head, head_len, "\r\n", 2);
  const char *sp1 = rl_end ? memchr(head, ' ', (size_t)(rl_end - head)) : NULL;
  const char *sp2 = sp1 ? memchr(sp1 + 1, ' ', (size_t)(rl_end - (sp1 + 1))) : NULL;
  const size_t mlen = sp1 ? (size_t)(sp1 - head) : 0;
  const size_t plen = sp2 ? (size_t)(sp2 - (sp1 + 1)) : 0;
  const size_t vlen = sp2 ? (size_t)(rl_end - (sp2 + 1)) : 0;
  if (!sp1 || !sp2 || !valid_token(head, mlen) || mlen >= sizeof h->method || !plen || vlen != 8 ||
      memcmp(sp2 + 1, "HTTP/1.", 7) || (sp2[8] != '0' && sp2[8] != '1') || memchr(sp2 + 1, ' ', vlen))
    return free_head_scrub(head, n), osmos_fail(err, "not an HTTP/1.x request line"), 400;
  if (plen >= sizeof h->path)
    return free_head_scrub(head, n), osmos_fail(err, "request URI too long"), 414;
  memcpy(h->method, head, mlen), h->method[mlen] = 0;
  memcpy(h->path, sp1 + 1, plen), h->path[plen] = 0;
  rd->http10 = (sp2[8] == '0');
  size_t length = 0;
  bool has_length = false, has_te = false, has_origin = false, has_host = false, has_auth = false,
       has_x_api_key = false, has_req_id = false, cont = false;
  for (char *l = (char *)rl_end + 2; l < end;)
  {
    char *le = memmem(l, (size_t)(end + 2 - l), "\r\n", 2);
    if (!le)
      break;
    if (*l == ' ' || *l == '\t')
      return free_head_scrub(head, n), osmos_fail(err, "obsolete line folding in HTTP headers"), 400;
    const char *colon = memchr(l, ':', (size_t)(le - l));
    if (!colon || !valid_token(l, (size_t)(colon - l)))
      return free_head_scrub(head, n), osmos_fail(err, "malformed HTTP header line"), 400;
    const size_t nlen = (size_t)(colon - l);
    const char *v = colon + 1, *e = le;
    trim_ows(&v, &e);
    const size_t vn = (size_t)(e - v);
    if (hdr_is(l, nlen, "Content-Length"))
    {
      char *endp = NULL;
      errno = 0;
      const unsigned long long cl = vn && *v >= '0' && *v <= '9' ? strtoull(v, &endp, 10) : 0;
      if (!vn || *v < '0' || *v > '9' || endp != e)
        return free_head_scrub(head, n), osmos_fail(err, "a Content-Length not one number of bytes"), 400;
      if (errno == ERANGE || cl > body_max)
        return free_head_scrub(head, n), osmos_fail(err, "a body past %zu bytes", body_max), 413;
      if (has_length && cl != length)
        return free_head_scrub(head, n), osmos_fail(err, "a Content-Length not one number of bytes"), 400;
      length = (size_t)cl, has_length = true;
    }
    else if (hdr_is(l, nlen, "Transfer-Encoding"))
    {
      if (has_te || vn != 7 || strncasecmp(v, "chunked", 7))
        return free_head_scrub(head, n), osmos_fail(err, "unsupported Transfer-Encoding (chunked only)"), 400;
      has_te = true;
    }
    else if (hdr_is(l, nlen, "Origin"))
    {
      if (has_origin)
        return free_head_scrub(head, n), osmos_fail(err, "two Origin headers"), 400;
      has_origin = true;
      if (!vn || vn >= sizeof h->origin)
        h->origin_invalid = true, h->origin[0] = 0;
      else
        memcpy(h->origin, v, vn), h->origin[vn] = 0;
    }
    else if (hdr_is(l, nlen, "Host"))
    {
      if (has_host || vn >= sizeof h->host)
        return free_head_scrub(head, n), osmos_fail(err, "a Host header too long, or two"), 400;
      has_host = true;
      memcpy(h->host, v, vn), h->host[vn] = 0;
    }
    else if (hdr_is(l, nlen, "Authorization"))
    {
      if (has_auth || !vn || vn >= sizeof h->auth)
        h->auth_invalid = true, h->auth[0] = 0;
      else
        memcpy(h->auth, v, vn), h->auth[vn] = 0;
      has_auth = true;
    }
    else if (hdr_is(l, nlen, "x-api-key"))
    {
      if (has_x_api_key || !vn || vn >= sizeof h->x_api_key)
        h->x_api_key_invalid = true, h->x_api_key[0] = 0;
      else
        memcpy(h->x_api_key, v, vn), h->x_api_key[vn] = 0;
      has_x_api_key = true;
    }
    else if (hdr_is(l, nlen, "Access-Control-Request-Headers"))
    {
      if (vn && valid_header_list(v, vn))
      {
        const size_t cur = strlen(h->req_headers);
        if (!cur && vn < sizeof h->req_headers)
          memcpy(h->req_headers, v, vn), h->req_headers[vn] = 0;
        else if (cur && cur + 2 + vn < sizeof h->req_headers)
          memcpy(h->req_headers + cur, ", ", 2), memcpy(h->req_headers + cur + 2, v, vn),
              h->req_headers[cur + 2 + vn] = 0;
      }
    }
    else if (hdr_is(l, nlen, "X-Request-Id"))
    {
      if (!has_req_id && valid_req_id(v, vn) && vn < sizeof h->req_id)
        memcpy(h->req_id, v, vn), h->req_id[vn] = 0;
      else
        h->req_id[0] = 0;
      has_req_id = true;
    }
    else if (hdr_is(l, nlen, "Expect"))
    {
      if (vn != 12 || strncasecmp(v, "100-continue", 12))
        return free_head_scrub(head, n), osmos_fail(err, "unsupported Expect header (100-continue only)"), 417;
      if (!rd->http10)
        cont = true;
    }
    l = le + 2;
  }
  if (has_te && has_length)
    return free_head_scrub(head, n), osmos_fail(err, "both Content-Length and Transfer-Encoding"), 400;
  rd->buf = head, rd->len = n, rd->body_off = (size_t)(end + 4 - head);
  rd->content_len = length, rd->has_length = has_length, rd->chunked = has_te, rd->cont = cont, rd->deadline = deadline;
  return 0;
}
