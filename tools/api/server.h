#pragma once
/* HTTP listener, accept loop, connection tracking, auth/Host/Origin enforcement, and routing (server.c) */
#include <stdbool.h>

#include "api.h"

#define API_PORT 8091  /* default port (tools/install/rig.py PORT_BASE) */
#define API_CONNS 16   /* base concurrent connections (scales with parallel + API_CONNS when parallel > 1) */
#define API_POLL_MS 1000
#define API_IDLE_S 10  /* header read idle timeout */
#define API_STALL_S 60 /* reply send timeout before declaring client gone */
#define API_QUIT_S 120 /* max seconds to wait for osmos-serve to save slots on clean SIGTERM */
#define API_DRAIN_S 2  /* graceful wait for active workers on clean stop/engine death before shutdown(SHUT_RDWR) */
#define API_REJECT_TIMEO_US 50000  /* 50ms send timeout on fast 503 reject (never stall accept loop) */
#define API_EMFILE_BACKOFF_US 20000 /* 20ms backoff on EMFILE/ENFILE accept exhaustion */
#define API_KEEPALIVE_MIN_MS 100
#define API_KEEPALIVE_MAX_MS 600000
#define API_CORS_MAX_AGE_S 600
#define API_CORS_EXPOSE_HEADERS \
  "x-osmos-loop, x-osmos-seed, x-osmos-prompt, x-should-retry, retry-after, x-request-id"
#define API_RETRY_AFTER_BUSY "Retry-After: 1\r\n"        /* connection saturation */
#define API_RETRY_AFTER_BUSY_POOL "Retry-After: 5\r\n"   /* KV pool / wait queue / image staging full */
#define API_RETRY_AFTER_HEALTH_LOAD "Retry-After: 5\r\n" /* /health poll interval while loading */
#define API_RETRY_AFTER_CHAT_LOAD "Retry-After: 10\r\n"  /* /v1/chat/completions backoff while loading */

/* validate --host string (localhost, IPv4, or IPv6, with optional brackets) without binding a socket */
bool server_valid_host(const char *host, char err[OSMOS_ERR]);
/* bind IPv4/IPv6 (or "localhost" -> 127.0.0.1) non-blocking listening socket; sets *port_out (for --port 0),
   *loopback_out, and normalized host_out; returns >= 0 fd or -1 with err populated */
int server_listen(const char *host, int port, int backlog, int *port_out, bool *loopback_out, char host_out[64],
                  char err[OSMOS_ERR]);
bool server_valid_origin(const char *origin);
bool server_valid_allow_host(const char *host);
bool server_auth_ok(const Api *a, const Http *h);
void server_handle_conn(Api *a, Http *h);
int server_run(Api *a, int lfd);
