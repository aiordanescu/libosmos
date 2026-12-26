/* HTTP/1.1 response writer, SSE stream helpers, shared JSON error builder, and bounded socket linger (api.h) */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>

#include "api.h"
#include "api_util.h"
#include "server.h"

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
  case 401: return "Unauthorized";
  case 403: return "Forbidden";
  case 404: return "Not Found";
  case 405: return "Method Not Allowed";
  case 408: return "Request Timeout";
  case 411: return "Length Required";
  case 413: return "Payload Too Large";
  case 414: return "URI Too Long";
  case 417: return "Expectation Failed";
  case 431: return "Request Header Fields Too Large";
  case 500: return "Internal Server Error";
  case 503: return "Service Unavailable";
  case 529: return "Overloaded";
  default: return "Error";
  }
}

static int format_http_head(char *buf, size_t cap, const Http *h, int status, const char *type, size_t n,
                            const char *head)
{
  char rid[160] = "";
  if (h->req_id[0])
    snprintf(rid, sizeof rid, "X-Request-Id: %s\r\n", h->req_id);
  const int k = snprintf(buf, cap,
                         "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
                         "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
                         "Connection: close\r\n%s%s%s\r\n",
                         status, reason(status), type, n, rid, h->cors, head ? head : "");
  return k > 0 && (size_t)k < cap ? k : -1;
}

bool http_send(const Http *h, int status, const char *type, const char *body, size_t n)
{
  return http_send_h(h, status, type, body, n, NULL);
}

bool http_send_h(const Http *h, int status, const char *type, const char *body, size_t n, const char *head)
{
  if (!strcmp(h->method, "HEAD"))
    return http_send_head(h, status, type, n, head);
  char t[2048];
  const int k = format_http_head(t, sizeof t, h, status, type, n, head);
  if (k < 0)
    return false;
  struct iovec iov[2] = {{t, (size_t)k}, {(void *)body, n}};
  return send_iov(h->fd, iov, n ? 2 : 1);
}

bool http_send_head(const Http *h, int status, const char *type, size_t n, const char *head)
{
  char t[2048];
  const int k = format_http_head(t, sizeof t, h, status, type, n, head);
  return k > 0 && send_all(h->fd, t, (size_t)k);
}

void http_send_buf(const Http *h, const char *type, JsonBuf *b, bool head_only)
{
  if (b->oom)
    http_error(h, 500, "out of memory");
  else if (head_only)
    http_send_head(h, 200, type, b->n, NULL);
  else
    http_send(h, 200, type, b->p, b->n);
  free(b->p);
  b->p = NULL, b->n = b->cap = 0;
}

bool http_preflight(const Http *h)
{
  char t[2048], rid[160] = "";
  if (h->req_id[0])
    snprintf(rid, sizeof rid, "X-Request-Id: %s\r\n", h->req_id);
  const char *hdrs = h->req_headers[0] ? h->req_headers
                                       : "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta";
  /* RFC 9110 §8.6: 204 No Content MUST NOT include a Content-Length header */
  const int k = snprintf(t, sizeof t,
                         "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: %s\r\n"
                         "Access-Control-Expose-Headers: " API_CORS_EXPOSE_HEADERS "\r\n"
                         "Access-Control-Allow-Methods: GET, HEAD, POST, OPTIONS\r\n"
                         "Access-Control-Allow-Headers: %s\r\nAccess-Control-Max-Age: %d\r\n"
                         "Vary: Origin, Access-Control-Request-Headers\r\n%sConnection: close\r\n\r\n",
                         h->origin, hdrs, API_CORS_MAX_AGE_S, rid);
  return k > 0 && (size_t)k < sizeof t && send_all(h->fd, t, (size_t)k);
}

bool http_stream_open_raw_h(const Http *h, const char *head, const char *first, size_t n)
{
  char t[2048], rid[160] = "";
  if (h->req_id[0])
    snprintf(rid, sizeof rid, "X-Request-Id: %s\r\n", h->req_id);
  const int k = snprintf(t, sizeof t,
                         "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                         "Cache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\n"
                         "X-Content-Type-Options: nosniff\r\nConnection: close\r\n%s%s%s\r\n",
                         rid, h->cors, head ? head : "");
  if (k <= 0 || (size_t)k >= sizeof t)
    return false;
  struct iovec iov[2] = {{t, (size_t)k}, {(void *)first, n}};
  return send_iov(h->fd, iov, n ? 2 : 1);
}

bool http_stream_raw(int fd, const char *data, size_t n) { return send_all(fd, data, n); }

bool http_stream_event(int fd, const char *data, size_t n)
{
  struct iovec iov[3] = {{"data: ", 6}, {(void *)data, n}, {"\n\n", 2}};
  return send_iov(fd, iov, 3);
}

bool http_stream_named_event(int fd, const char *event, const char *data, size_t n)
{
  struct iovec iov[5] = {
      {"event: ", 7}, {(void *)event, strlen(event)}, {"\ndata: ", 7}, {(void *)data, n}, {"\n\n", 2}};
  return send_iov(fd, iov, 5);
}

bool http_stream_comment_text(int fd, const char *text)
{
  struct iovec iov[3] = {{": ", 2}, {(void *)text, strlen(text)}, {"\n\n", 2}};
  return send_iov(fd, iov, 3);
}

bool http_stream_comment(int fd) { return http_stream_comment_text(fd, "keep-alive"); }

void api_error_json(JsonBuf *b, int status, const char *message, const char *param, const char *code,
                    const JsonBuf *completion, const char *eos, const char *eos2)
{
  json_puts(b, "{\"error\": {\"message\": ");
  json_dump_string(b, message, strlen(message));
  json_puts(b, status >= 500 ? ", \"type\": \"server_error\"" : ", \"type\": \"invalid_request_error\"");
  json_puts(b, ", \"param\": ");
  if (param)
    json_dump_string(b, param, strlen(param));
  else
    json_puts(b, "null");
  json_puts(b, ", \"code\": ");
  if (code)
    json_dump_string(b, code, strlen(code));
  else
    json_puts(b, "null");
  if (completion && eos)
  {
    const size_t n = api_strip_eos2(completion->p, completion->n, eos, eos2);
    json_puts(b, ", \"completion\": "), json_dump_string(b, n ? completion->p : "", n);
  }
  json_puts(b, "}}");
}

static const char *anthropic_err_type(int status)
{
  switch (status)
  {
  case 401: return "authentication_error";
  case 403: return "permission_error";
  case 404: return "not_found_error";
  case 413: return "request_too_large";
  case 429: return "rate_limit_error";
  case 503:
  case 529: return "overloaded_error";
  default: return status >= 500 ? "api_error" : "invalid_request_error";
  }
}

void api_anthropic_error_json(JsonBuf *b, int status, const char *message)
{
  const char *ty = anthropic_err_type(status);
  json_puts(b, "{\"type\": \"error\", \"error\": {\"type\": ");
  json_dump_string(b, ty, strlen(ty));
  json_puts(b, ", \"message\": ");
  json_dump_string(b, message, strlen(message));
  json_puts(b, "}}");
}

bool http_error(const Http *h, int status, const char *message) { return http_error_code(h, status, message, NULL, NULL); }

bool http_error_code(const Http *h, int status, const char *message, const char *param, const char *code)
{
  return http_error_head(h, status, message, param, code, NULL);
}

bool http_error_head(const Http *h, int status, const char *message, const char *param, const char *code,
                     const char *head)
{
  static const char kAnthOom[] = "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"out of memory\"}}";
  JsonBuf b = {0};
  if (h->anthropic)
    api_anthropic_error_json(&b, status, message);
  else
    api_error_json(&b, status, message, param, code, NULL, NULL, NULL);
  const char *oom_body = h->anthropic ? kAnthOom : API_OOM_ERROR_BODY;
  const size_t oom_len = h->anthropic ? sizeof kAnthOom - 1 : sizeof API_OOM_ERROR_BODY - 1;
  const bool ok = b.oom ? http_send_h(h, 500, "application/json", oom_body, oom_len, head)
                        : http_send_h(h, status, "application/json", b.p, b.n, head);
  free(b.p);
  return ok;
}

/* graceful half-close drain after early refusal: non-blocking mode capped at API_LINGER_NONBLOCK_MAX (never DoS
   accept thread); blocking mode strictly bounded to API_LINGER_MS via poll() + MSG_DONTWAIT */
void http_linger(int fd, bool wait)
{
  (void)shutdown(fd, SHUT_WR);
  char sink[16384];
  if (!wait)
  {
    size_t drained = 0;
    while (drained < API_LINGER_NONBLOCK_MAX)
    {
      const size_t want = API_LINGER_NONBLOCK_MAX - drained < sizeof sink ? API_LINGER_NONBLOCK_MAX - drained
                                                                          : sizeof sink;
      ssize_t k;
      do
        k = recv(fd, sink, want, MSG_DONTWAIT);
      while (k < 0 && errno == EINTR);
      if (k <= 0)
        return;
      drained += (size_t)k;
    }
    return;
  }
  const int64_t deadline = api_now_ms() + API_LINGER_MS;
  for (;;)
  {
    const int64_t rem = deadline - api_now_ms();
    if (rem <= 0)
      return;
    struct pollfd p = {fd, POLLIN, 0};
    const int r = poll(&p, 1, (int)rem);
    if (r == 0)
      return;
    if (r < 0)
    {
      if (errno == EINTR)
        continue;
      return;
    }
    ssize_t k;
    do
      k = recv(fd, sink, sizeof sink, MSG_DONTWAIT);
    while (k < 0 && errno == EINTR);
    if (k == 0)
      return;
    if (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK)
      return;
  }
}
