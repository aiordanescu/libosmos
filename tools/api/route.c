/* HTTP policy enforcement (Host, Origin/CORS, constant-time Bearer auth) and pre-body route/method dispatch */
#define _GNU_SOURCE
#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "api_util.h"
#include "osmos/err.h"
#include "server.h"

/* strict origin validator: http(s)://host[:port] with no path, query, fragment, trailing '/', control chars, or '*' */
bool server_valid_origin(const char *s)
{
  if (!s || !s[0] || strlen(s) >= 256)
    return false;
  const char *p = NULL;
  if (!strncmp(s, "http://", 7))
    p = s + 7;
  else if (!strncmp(s, "https://", 8))
    p = s + 8;
  else
    return false;
  if (!*p)
    return false;
  if (*p == '[')
  {
    p++;
    const char *start = p;
    while (*p && *p != ']')
    {
      const unsigned char c = (unsigned char)*p;
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') || c == ':'))
        return false;
      p++;
    }
    if (p == start || *p != ']')
      return false;
    p++;
  }
  else
  {
    const char *start = p;
    while (*p && *p != ':')
    {
      const unsigned char c = (unsigned char)*p;
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '.'))
        return false;
      p++;
    }
    if (p == start)
      return false;
  }
  if (*p == ':')
  {
    p++;
    if (*p < '0' || *p > '9')
      return false;
    unsigned long port = 0;
    while (*p >= '0' && *p <= '9')
    {
      port = port * 10 + (unsigned long)(*p - '0');
      if (port > 65535)
        return false;
      p++;
    }
    if (port < 1)
      return false;
  }
  return *p == '\0';
}

static bool host_ours(const Api *a, const char *host)
{
  const char *names[4] = {"localhost", "127.0.0.1", "[::1]", a->host_bound[0] ? a->host_bound : NULL};
  for (size_t i = 0; i < sizeof names / sizeof *names; i++)
  {
    if (!names[i])
      continue;
    const size_t n = strlen(names[i]);
    if (strncasecmp(host, names[i], n))
      continue;
    if (!host[n])
      return true;
    /* any port: a reverse proxy keeps its client's Host; a rebinding page's Host carries its own name */
    char *e = NULL;
    if (host[n] == ':' && host[n + 1] >= '0' && host[n + 1] <= '9')
    {
      const long port = strtol(host + n + 1, &e, 10);
      if (port > 0 && port <= UINT16_MAX && !*e)
        return true;
    }
  }
  return false;
}

/* constant-time full-width Bearer key check: never short-circuits on length mismatch */
bool server_auth_ok(const Api *a, const Http *h)
{
  if (!a->api_key[0])
    return true;
  if (strncasecmp(h->auth, "Bearer ", 7) != 0)
    return false;
  const char *got = h->auth + 7;
  while (*got == ' ')
    got++; /* RFC 9110 §11.6.2 permits 1*SP between scheme and credentials */
  const size_t glen = strlen(got), klen = strlen(a->api_key);
  unsigned char gbuf[API_KEY_MAX];
  memset(gbuf, 0, sizeof gbuf);
  const size_t cn = glen < sizeof gbuf ? glen : sizeof gbuf;
  if (cn)
    memcpy(gbuf, got, cn);
  volatile unsigned char diff = (unsigned char)(glen != klen);
  for (size_t i = 0; i < sizeof gbuf; i++)
    diff |= (unsigned char)(gbuf[i] ^ (unsigned char)a->api_key[i]);
  api_scrub(gbuf, sizeof gbuf);
  return diff == 0;
}

typedef enum RouteKind
{
  ROUTE_NOT_FOUND = 0,
  ROUTE_HEALTH,
  ROUTE_MODELS,
  ROUTE_MODEL_ONE,
  ROUTE_METRICS,
  ROUTE_CHAT,
} RouteKind;

static RouteKind classify_route(const char *path)
{
  if (!strcmp(path, "/health"))
    return ROUTE_HEALTH;
  if (!strcmp(path, "/v1/models"))
    return ROUTE_MODELS;
  if (!strncmp(path, "/v1/models/", 11) && path[11]) /* (an id may hold '/': org/model) */
    return ROUTE_MODEL_ONE;
  if (!strcmp(path, "/metrics"))
    return ROUTE_METRICS;
  if (!strcmp(path, "/v1/chat/completions"))
    return ROUTE_CHAT;
  return ROUTE_NOT_FOUND;
}

static void refuse_early(const Http *h, HttpHead *rd, int status, const char *msg, const char *param, const char *code,
                         const char *head)
{
  http_error_head(h, status, msg, param, code, head);
  http_linger(h->fd, true);
  http_head_free(rd);
}

void server_handle_conn(Api *a, Http *h)
{
  char err[OSMOS_ERR] = "";
  HttpHead rd;
  int status = http_read_head(h, &rd, err);
  if (status < 0)
  {
    http_head_free(&rd);
    return; /* silent clean 0-byte EOF */
  }
  if (!h->req_id[0])
  {
    const uint64_t seq = atomic_fetch_add_explicit(&a->next_req_id, 1, memory_order_relaxed) + 1;
    snprintf(h->req_id, sizeof h->req_id, "req-%s%" PRIu64, a->boot_tag, seq);
  }
  if (status)
  {
    http_error(h, status, err);
    if (rd.any_bytes && status != 408)
      http_linger(h->fd, true);
    http_head_free(&rd);
    return;
  }
  if (!h->host[0])
    return refuse_early(h, &rd, 400, "no Host header (HTTP/1.1 requires one)", NULL, NULL, NULL);
  if (a->loopback && !host_ours(a, h->host))
    return refuse_early(h, &rd, 403,
                        "a Host not this server's (localhost, 127.0.0.1 or [::1], any port): refused", NULL, NULL, NULL);
  if (h->origin[0] || h->origin_invalid)
  {
    bool allowed = false;
    if (!h->origin_invalid)
      for (int i = 0; !allowed && i < a->n_allow; i++)
        allowed = !strcmp(h->origin, a->allow[i]);
    if (!allowed)
      return refuse_early(h, &rd, 403,
                          "a browser's request (an Origin header): osmos-api serves local clients and the origins "
                          "--allow-origin names, not this page",
                          NULL, NULL, NULL);
    snprintf(h->cors, sizeof h->cors,
             "Access-Control-Allow-Origin: %s\r\n"
             "Access-Control-Expose-Headers: " API_CORS_EXPOSE_HEADERS "\r\n"
             "Vary: Origin\r\n",
             h->origin);
    if (!strcmp(h->method, "OPTIONS"))
    {
      http_preflight(h), http_head_free(&rd);
      return;
    }
  }
  char path[sizeof h->path];
  snprintf(path, sizeof path, "%s", h->path);
  char *q = strchr(path, '?');
  if (q)
    *q = 0;
  const RouteKind route = classify_route(path);
  const bool get = !strcmp(h->method, "GET"), head = !strcmp(h->method, "HEAD"), post = !strcmp(h->method, "POST");
  /* check optional Bearer auth BEFORE route/body allocation (exempting /health probes) */
  if (route != ROUTE_HEALTH && !server_auth_ok(a, h))
    return refuse_early(h, &rd, 401, "missing or invalid API key (Authorization: Bearer <key>)", NULL,
                        "invalid_api_key", "WWW-Authenticate: Bearer\r\n");
  /* validate route, method, and body eligibility BEFORE http_read_body (never send 100 Continue or read bodies on
     404/405/GET/HEAD routes) */
  if (route == ROUTE_NOT_FOUND)
    return refuse_early(h, &rd, 404,
                        "not found (POST /v1/chat/completions, GET /v1/models, GET /v1/models/<id>, GET /health, GET /metrics)",
                        NULL, NULL, NULL);
  if (route == ROUTE_HEALTH)
  {
    if (!get && !head)
      return refuse_early(h, &rd, 405, "method not allowed", NULL, NULL, "Allow: GET, HEAD\r\n");
    if (rd.chunked || rd.content_len)
      return refuse_early(h, &rd, 400, "/health takes no request body", NULL, NULL, NULL);
    http_head_free(&rd);
    const bool ready = engine_ready(&a->engine, NULL);
    const char *b = ready ? "{\"status\": \"ok\"}" : "{\"status\": \"loading\"}";
    const char *hdr = ready ? NULL : API_RETRY_AFTER_HEALTH_LOAD;
    if (head)
      http_send_head(h, ready ? 200 : 503, "application/json", strlen(b), hdr);
    else
      http_send_h(h, ready ? 200 : 503, "application/json", b, strlen(b), hdr);
    return;
  }
  if (route == ROUTE_MODELS || route == ROUTE_MODEL_ONE || route == ROUTE_METRICS)
  {
    if (!get && !head)
      return refuse_early(h, &rd, 405, "method not allowed", NULL, NULL, "Allow: GET, HEAD\r\n");
    if (rd.chunked || rd.content_len)
      return refuse_early(h, &rd, 400, "this endpoint takes no request body", NULL, NULL, NULL);
    http_head_free(&rd);
    if (route == ROUTE_MODELS)
      api_models(a, h, head);
    else if (route == ROUTE_MODEL_ONE)
      api_model_one(a, h, path + 11, head);
    else
      api_metrics(a, h, head);
    return;
  }
  if (!post)
    return refuse_early(h, &rd, 405, "method not allowed", NULL, NULL, "Allow: POST\r\n");
  if (!rd.has_length && !rd.chunked)
    return refuse_early(h, &rd, 411, "a POST without Content-Length", NULL, NULL, NULL);
  status = http_read_body(h, &rd, err);
  if (status)
  {
    http_error(h, status, err);
    if (status != 408)
      http_linger(h->fd, true);
    return;
  }
  api_chat(a, h);
}
