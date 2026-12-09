#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <poll.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <time.h>

#include "api.h"
#include "osmos/err.h"

/* HTTP/1.1, as little as a local OpenAI client needs: one request a connection (Connection: close), its body by
   Content-Length or bounded Transfer-Encoding: chunked, headers and body each capped; answers whole or as
   server-sent events */

static bool send_all(int fd, const char *p, size_t n)
{
  while (n)
  {
    ssize_t k;
    do
      k = send(fd, p, n, MSG_NOSIGNAL);
    while (k < 0 && errno == EINTR);
    if (k <= 0)
      return false;
    p += k, n -= (size_t)k;
  }
  return true;
}

static bool send_iov(int fd, struct iovec *iov, int iovcnt)
{
  int i = 0;
  while (i < iovcnt)
  {
    if (!iov[i].iov_len)
    {
      i++;
      continue;
    }
    struct msghdr msg = {.msg_iov = iov + i, .msg_iovlen = (size_t)(iovcnt - i)};
    ssize_t k;
    do
      k = sendmsg(fd, &msg, MSG_NOSIGNAL);
    while (k < 0 && errno == EINTR);
    if (k <= 0)
      return false;
    size_t sent = (size_t)k;
    while (i < iovcnt && sent >= iov[i].iov_len)
      sent -= iov[i].iov_len, i++;
    if (i < iovcnt && sent)
      iov[i].iov_base = (char *)iov[i].iov_base + sent, iov[i].iov_len -= sent;
  }
  return true;
}

static const char *reason(int status)
{
  switch (status)
  {
  case 200: return "OK";
  case 400: return "Bad Request";
  case 403: return "Forbidden";
  case 404: return "Not Found";
  case 405: return "Method Not Allowed";
  case 411: return "Length Required";
  case 408: return "Request Timeout";
  case 413: return "Payload Too Large";
  case 431: return "Request Header Fields Too Large";
  case 500: return "Internal Server Error";
  case 501: return "Not Implemented";
  case 503: return "Service Unavailable";
  default: return "Error";
  }
}

static double now_s(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* recv within the request's deadline: what it read, 0 the connection closed, -1 an error, -2 the deadline passed */
static ssize_t recv_by(int fd, void *p, size_t n, double deadline)
{
  const double left = deadline - now_s();
  if (left <= 0)
    return -2;
  struct pollfd q = {fd, POLLIN, 0};
  const int r = poll(&q, 1, (int)(left * 1000) + 1);
  if (r == 0)
    return -2;
  return r < 0 ? -1 : recv(fd, p, n, 0);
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

static int hex_val(unsigned char c)
{
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

void http_head_free(HttpHead *rd)
{
  free(rd->buf);
  rd->buf = NULL;
}

/* the request's headers read and validated before Host/Origin checks and body allocation: 0, or the status to answer
   with (err why). caller must pass rd to http_read_body or http_head_free */
int http_read_head(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  memset(rd, 0, sizeof *rd);
  char *head = malloc(API_HEAD_MAX + 1);
  size_t n = 0;
  char *end = NULL;
  if (!head)
    return osmos_fail(err, "out of memory"), 500;
  double deadline = 0; /* (from the first byte: an idle keep-alive connection's wait the idle timeout's) */
  while (!end)
  {
    if (n == API_HEAD_MAX)
      return free(head), osmos_fail(err, "headers past %u bytes", API_HEAD_MAX), 431;
    const ssize_t k = n ? recv_by(h->fd, head + n, API_HEAD_MAX - n, deadline) : recv(h->fd, head, API_HEAD_MAX, 0);
    if (k == -2)
      return free(head), osmos_fail(err, "the request's headers not whole within %d s", API_REQUEST_S), 408;
    if (k <= 0)
      return free(head), osmos_fail(err, "the connection closed in the headers"), 400;
    if (!n)
      deadline = now_s() + API_REQUEST_S, rd->any_bytes = true;
    n += (size_t)k, head[n] = 0;
    end = memmem(head, n, "\r\n\r\n", 4);
  }
  const size_t head_len = (size_t)(end + 2 - head); /* through the last header's CRLF */
  if (memchr(head, 0, head_len))
    return free(head), osmos_fail(err, "NUL byte in HTTP headers"), 400;
  for (const char *p = head; p < head + head_len; p++)
    if (*p == '\r')
    {
      if (p + 1 >= head + head_len || p[1] != '\n')
        return free(head), osmos_fail(err, "bare CR in HTTP headers"), 400;
      p++;
    }
    else if (*p == '\n')
      return free(head), osmos_fail(err, "bare LF in HTTP headers"), 400;
  const char *rl_end = memmem(head, head_len, "\r\n", 2);
  const char *sp1 = rl_end ? memchr(head, ' ', (size_t)(rl_end - head)) : NULL;
  const char *sp2 = sp1 ? memchr(sp1 + 1, ' ', (size_t)(rl_end - (sp1 + 1))) : NULL;
  const size_t mlen = sp1 ? (size_t)(sp1 - head) : 0;
  const size_t plen = sp2 ? (size_t)(sp2 - (sp1 + 1)) : 0;
  const size_t vlen = sp2 ? (size_t)(rl_end - (sp2 + 1)) : 0;
  if (!sp1 || !sp2 || !mlen || mlen >= sizeof h->method || !plen || plen >= sizeof h->path || vlen != 8 ||
      memcmp(sp2 + 1, "HTTP/1.", 7) || (sp2[8] != '0' && sp2[8] != '1') || memchr(sp2 + 1, ' ', vlen))
    return free(head), osmos_fail(err, "not an HTTP/1.x request line"), 400;
  memcpy(h->method, head, mlen), h->method[mlen] = 0;
  memcpy(h->path, sp1 + 1, plen), h->path[plen] = 0;
  size_t length = 0;
  bool has_length = false, has_te = false, has_origin = false, has_host = false, cont = false;
  for (char *l = (char *)rl_end + 2; l < end;)
  {
    char *le = memmem(l, (size_t)(end + 2 - l), "\r\n", 2);
    if (!le)
      break;
    if (!strncasecmp(l, "Content-Length:", 15))
    { /* digits alone, then the line's end (RFC 9110: 1*DIGIT: no "-1", no "12xyz"); a second one that says otherwise
         refused, not the last taken */
      const char *d = l + 15;
      while (d < le && (*d == ' ' || *d == '\t'))
        d++;
      char *e;
      const unsigned long long v = d < le && *d >= '0' && *d <= '9' ? strtoull(d, &e, 10) : 0;
      if (d >= le || *d < '0' || *d > '9' || (strspn(e, " \t") + e) != le || (has_length && v != length))
        return free(head), osmos_fail(err, "a Content-Length not one number of bytes"), 400;
      if (v > API_BODY_MAX)
        return free(head), osmos_fail(err, "a body past %u bytes", API_BODY_MAX), 413;
      length = (size_t)v, has_length = true;
    }
    else if (!strncasecmp(l, "Transfer-Encoding:", 18))
    {
      const char *v = l + 18, *e = le;
      while (v < e && (*v == ' ' || *v == '\t'))
        v++;
      while (e > v && (e[-1] == ' ' || e[-1] == '\t'))
        e--;
      if (has_te || (size_t)(e - v) != 7 || strncasecmp(v, "chunked", 7))
        return free(head), osmos_fail(err, "unsupported Transfer-Encoding (chunked only)"), 400;
      has_te = true;
    }
    else if (!strncasecmp(l, "Origin:", 7))
    { /* its value, spaces around it dropped; one longer than the buffer kept as unmatchable (refused: a browser's);
         two refused (never let a second Origin shadow the first) */
      if (has_origin)
        return free(head), osmos_fail(err, "two Origin headers"), 400;
      has_origin = true;
      const char *v = l + 7, *e = le;
      while (v < e && (*v == ' ' || *v == '\t'))
        v++;
      while (e > v && (e[-1] == ' ' || e[-1] == '\t'))
        e--;
      const size_t on = (size_t)(e - v) < sizeof h->origin ? (size_t)(e - v) : 0;
      memcpy(h->origin, on ? v : "?", on ? on : 1), h->origin[on ? on : 1] = 0;
    }
    else if (!strncasecmp(l, "Host:", 5))
    { /* its value, spaces around it dropped; one longer than the buffer refused (no Host of ours is) */
      const char *v = l + 5, *e = le;
      while (v < e && (*v == ' ' || *v == '\t'))
        v++;
      while (e > v && (e[-1] == ' ' || e[-1] == '\t'))
        e--;
      if (has_host || (size_t)(e - v) >= sizeof h->host)
        return free(head), osmos_fail(err, "a Host header too long, or two"), 400;
      has_host = true;
      memcpy(h->host, v, (size_t)(e - v)), h->host[e - v] = 0;
    }
    else if (!strncasecmp(l, "Access-Control-Request-Headers:", 31))
    {
      const char *v = l + 31, *e = le;
      while (v < e && (*v == ' ' || *v == '\t'))
        v++;
      while (e > v && (e[-1] == ' ' || e[-1] == '\t'))
        e--;
      const size_t rn = (size_t)(e - v);
      if (rn && valid_header_list(v, rn))
      {
        const size_t cur = strlen(h->req_headers);
        if (!cur && rn < sizeof h->req_headers)
          memcpy(h->req_headers, v, rn), h->req_headers[rn] = 0;
        else if (cur && cur + 2 + rn < sizeof h->req_headers)
          memcpy(h->req_headers + cur, ", ", 2), memcpy(h->req_headers + cur + 2, v, rn),
              h->req_headers[cur + 2 + rn] = 0;
      }
    }
    else if (!strncasecmp(l, "Expect:", 7))
    {
      const char *c100 = strcasestr(l + 7, "100-continue");
      if (c100 && c100 < le)
        cont = true;
    }
    l = le + 2;
  }
  if (has_te && has_length)
    return free(head), osmos_fail(err, "both Content-Length and Transfer-Encoding"), 400;
  if (strcmp(h->method, "POST") == 0 && !has_length && !has_te)
    return free(head), osmos_fail(err, "a POST without Content-Length"), 411;
  rd->buf = head, rd->len = n, rd->body_off = (size_t)(end + 4 - head);
  rd->content_len = length, rd->chunked = has_te, rd->cont = cont, rd->deadline = deadline;
  return 0;
}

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
  const ssize_t k = recv_by(fd, buf + *len, cap - *len, deadline);
  if (k == -2)
    return osmos_fail(err, "the request's body not whole within its deadline (%d s and %d s a MB)", API_REQUEST_S,
                      API_BODY_S_MB),
           408;
  if (k <= 0)
    return osmos_fail(err, "the connection closed in the body"), 400;
  *len += (size_t)k;
  return 0;
}

static int read_chunked_body(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  char *buf = rd->buf;
  size_t at = rd->body_off, len = rd->len;
  const size_t cap = API_HEAD_MAX;
  if (rd->cont)
    send_all(h->fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
  char *out = NULL;
  size_t out_n = 0, out_cap = 0;
  for (;;)
  {
    /* read chunk-size line up to CRLF (max 1024 bytes) */
    const double deadline = rd->deadline + (double)API_BODY_S_MB * ((double)out_n / (1u << 20));
    char *le = NULL;
    while (!(le = memmem(buf + at, len - at, "\r\n", 2)))
    {
      if (len - at >= 1024)
        return free(out), http_head_free(rd), osmos_fail(err, "chunk header too long"), 400;
      const int st = chunk_fill(h->fd, buf, cap, &at, &len, deadline, err);
      if (st)
        return free(out), http_head_free(rd), st;
    }
    const size_t llen = (size_t)(le - (buf + at));
    if (llen == 0 || llen >= 1024 || memchr(buf + at, '\n', llen) || memchr(buf + at, '\r', llen) ||
        memchr(buf + at, 0, llen))
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk header"), 400;
    size_t sz = 0, i = 0;
    int hv;
    while (i < llen && (hv = hex_val((unsigned char)buf[at + i])) >= 0)
    {
      if (sz > (API_BODY_MAX - (size_t)hv) / 16)
        return free(out), http_head_free(rd), osmos_fail(err, "a body past %u bytes", API_BODY_MAX), 413;
      sz = sz * 16 + (size_t)hv;
      i++;
    }
    if (i == 0)
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk size"), 400;
    while (i < llen && (buf[at + i] == ' ' || buf[at + i] == '\t'))
      i++;
    if (i < llen && buf[at + i] != ';')
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunk header"), 400;
    at = (size_t)(le + 2 - buf);
    if (sz == 0)
    {
      /* drain optional trailers until empty line CRLF (capped at API_HEAD_MAX) */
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
        if (tl == 0)
          break;
        if (tbytes >= API_HEAD_MAX)
          return free(out), http_head_free(rd), osmos_fail(err, "chunk trailers too large"), 431;
      }
      if (!out)
      {
        out = malloc(1);
        if (!out)
          return http_head_free(rd), osmos_fail(err, "out of memory"), 500;
      }
      out[out_n] = 0;
      h->body = out, h->body_n = out_n;
      http_head_free(rd);
      return 0;
    }
    if (sz > API_BODY_MAX - out_n)
      return free(out), http_head_free(rd), osmos_fail(err, "a body past %u bytes", API_BODY_MAX), 413;
    const size_t need = out_n + sz + 1;
    if (need > out_cap)
    {
      size_t nc = out_cap ? out_cap : 4096;
      while (nc < need)
        nc = nc > (API_BODY_MAX + 1) / 2 ? API_BODY_MAX + 1 : nc * 2;
      char *no = realloc(out, nc);
      if (!no)
        return free(out), http_head_free(rd), osmos_fail(err, "out of memory"), 500;
      out = no, out_cap = nc;
    }
    size_t got = 0;
    while (got < sz)
    {
      if (at < len)
      {
        const size_t take = (len - at) < (sz - got) ? (len - at) : (sz - got);
        memcpy(out + out_n, buf + at, take);
        out_n += take, got += take, at += take;
      }
      else
      {
        const double dl = rd->deadline + (double)API_BODY_S_MB * ((double)out_n / (1u << 20));
        const int st = chunk_fill(h->fd, buf, cap, &at, &len, dl, err);
        if (st)
          return free(out), http_head_free(rd), st;
      }
    }
    while (len - at < 2)
    {
      const double dl = rd->deadline + (double)API_BODY_S_MB * ((double)out_n / (1u << 20));
      const int st = chunk_fill(h->fd, buf, cap, &at, &len, dl, err);
      if (st)
        return free(out), http_head_free(rd), st;
    }
    if (buf[at] != '\r' || buf[at + 1] != '\n')
      return free(out), http_head_free(rd), osmos_fail(err, "malformed chunked body"), 400;
    at += 2;
  }
}

int http_read_body(Http *h, HttpHead *rd, char err[OSMOS_ERR])
{
  if (rd->chunked)
    return read_chunked_body(h, rd, err);
  const size_t length = rd->content_len;
  h->body = malloc(length + 1);
  if (!h->body)
    return http_head_free(rd), osmos_fail(err, "out of memory"), 500;
  const size_t have = rd->len - rd->body_off;
  h->body_n = have < length ? have : length;
  if (h->body_n)
    memcpy(h->body, rd->buf + rd->body_off, h->body_n);
  http_head_free(rd);
  if (rd->cont && h->body_n < length) /* the client waits for this before its body (curl's, past 1 KB:
                                         else a second lost a request) */
    send_all(h->fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
  const double deadline = rd->deadline + (double)API_BODY_S_MB * ((double)length / (1u << 20));
  while (h->body_n < length)
  {
    const ssize_t k = recv_by(h->fd, h->body + h->body_n, length - h->body_n, deadline);
    if (k == -2)
      return osmos_fail(err, "the request's body not whole within its deadline (%d s and %d s a MB)", API_REQUEST_S,
                        API_BODY_S_MB),
             408;
    if (k <= 0)
      return osmos_fail(err, "the connection closed in the body"), 400;
    h->body_n += (size_t)k;
  }
  h->body[h->body_n] = 0;
  return 0;
}

bool http_send(const Http *h, int status, const char *type, const char *body, size_t n)
{
  return http_send_h(h, status, type, body, n, NULL);
}

/* with head: more header lines ("Name: value\r\n" each) before the blank line */
/* (every response's: an allowed origin's CORS lines its own, h->cors) */
bool http_send_h(const Http *h, int status, const char *type, const char *body, size_t n, const char *head)
{
  char t[1536];
  const int k = snprintf(t, sizeof t,
                         "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n%s%s\r\n",
                         status, reason(status), type, n, h->cors, head ? head : "");
  if (k <= 0 || (size_t)k >= sizeof t)
    return false;
  struct iovec iov[2] = {{t, (size_t)k}, {(void *)body, n}};
  return send_iov(h->fd, iov, n ? 2 : 1);
}

bool http_send_head(const Http *h, int status, const char *type, size_t n, const char *head)
{
  char t[1536];
  const int k = snprintf(t, sizeof t,
                         "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n%s%s\r\n",
                         status, reason(status), type, n, h->cors, head ? head : "");
  return k > 0 && (size_t)k < sizeof t && send_all(h->fd, t, (size_t)k);
}

bool http_preflight(const Http *h)
{
  char t[1536];
  const char *hdrs = h->req_headers[0] ? h->req_headers : "Content-Type, Authorization";
  const int k = snprintf(t, sizeof t,
                         "HTTP/1.1 204 No Content\r\n%sAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                         "Access-Control-Allow-Headers: %s\r\nAccess-Control-Max-Age: 600\r\n"
                         "Content-Length: 0\r\nConnection: close\r\n\r\n",
                         h->cors, hdrs);
  return k > 0 && (size_t)k < sizeof t && send_all(h->fd, t, (size_t)k);
}

bool http_stream_open_h(const Http *h, const char *head)
{
  char t[1536];
  const int k = snprintf(t, sizeof t, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                      "Connection: close\r\n%s%s\r\n", h->cors, head ? head : "");
  return k > 0 && (size_t)k < sizeof t && send_all(h->fd, t, (size_t)k);
}

bool http_stream_raw(int fd, const char *data, size_t n) { return send_all(fd, data, n); }

bool http_stream_event(int fd, const char *data, size_t n)
{
  struct iovec iov[3] = {{"data: ", 6}, {(void *)data, n}, {"\n\n", 2}};
  return send_iov(fd, iov, 3);
}

bool http_stream_comment_text(int fd, const char *text)
{
  struct iovec iov[3] = {{": ", 2}, {(void *)text, strlen(text)}, {"\n\n", 2}};
  return send_iov(fd, iov, 3);
}

bool http_stream_comment(int fd) { return http_stream_comment_text(fd, "keep-alive"); }

bool http_error(const Http *h, int status, const char *message) { return http_error_code(h, status, message, NULL, NULL); }

/* with OpenAI's param and code (or NULL): a client's own handling keyed on them - context_length_exceeded the one
   harnesses compact a conversation on */
bool http_error_code(const Http *h, int status, const char *message, const char *param, const char *code)
{
  return http_error_head(h, status, message, param, code, NULL);
}

bool http_error_head(const Http *h, int status, const char *message, const char *param, const char *code,
                     const char *head)
{
  JsonBuf b = {0};
  json_puts(&b, "{\"error\": {\"message\": ");
  json_dump_string(&b, message, strlen(message));
  json_puts(&b, status >= 500 ? ", \"type\": \"server_error\"" : ", \"type\": \"invalid_request_error\"");
  if (param)
    json_puts(&b, ", \"param\": "), json_dump_string(&b, param, strlen(param));
  if (code)
    json_puts(&b, ", \"code\": "), json_dump_string(&b, code, strlen(code));
  json_puts(&b, "}}");
  const bool ok = !b.oom && http_send_h(h, status, "application/json", b.p, b.n, head);
  free(b.p);
  return ok;
}

/* an answer sent before the request was read whole (a refusal: 413, 400, 503): this end's writing shut, the rest of
   the client's bytes read and dropped - API_LINGER_MS at most - then the close. a close with bytes unread is a reset,
   and a client still sending sees that, never the status */
void http_linger(int fd, bool wait)
{
  (void)shutdown(fd, SHUT_WR);
  if (!wait) /* the accept loop's own refusal (503): what came already drained, nothing waited for - it holds no thread
                of its own to wait in */
  {
    char sink[16384];
    while (recv(fd, sink, sizeof sink, MSG_DONTWAIT) > 0)
      ;
    return;
  }
  const struct timeval t = {API_LINGER_MS / 1000, (API_LINGER_MS % 1000) * 1000};
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof t);
  char sink[16384];
  struct timespec a, b;
  clock_gettime(CLOCK_MONOTONIC, &a);
  for (;;)
  {
    if (recv(fd, sink, sizeof sink, 0) <= 0)
      return;
    clock_gettime(CLOCK_MONOTONIC, &b);
    if ((b.tv_sec - a.tv_sec) * 1000 + (b.tv_nsec - a.tv_nsec) / 1000000 > API_LINGER_MS)
      return;
  }
}
