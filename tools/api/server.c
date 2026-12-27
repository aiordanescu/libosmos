/* HTTP listener, accept loop, lock-free signal bridge, and joinable connection worker lifecycle (server.h) */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "api_util.h"
#include "osmos/err.h"
#include "server.h"

_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "_Atomic int must be lock-free for async-signal safety");

/* async-signal-safe and TSan-clean bridge for SIGTERM/SIGINT -> self-pipe wakeup */
static _Atomic int g_stop_count = 0;
static _Atomic int g_wake_fd = -1;

static void on_stop(int sig)
{
  (void)sig;
  atomic_fetch_add_explicit(&g_stop_count, 1, memory_order_relaxed);
  const int fd = atomic_load_explicit(&g_wake_fd, memory_order_relaxed);
  if (fd >= 0)
  {
    const char b = 's';
    const ssize_t wr = write(fd, &b, 1);
    (void)wr;
  }
}

static bool parse_host_addr(const char *host, int port, struct sockaddr_storage *ss, socklen_t *slen, int *family,
                            bool *is_loop, char host_out[64], char err[OSMOS_ERR])
{
  const char *addr_s = !strcmp(host, "localhost") ? "127.0.0.1" : host;
  char stripped[64];
  const size_t alen = strlen(addr_s);
  if (alen >= 2 && addr_s[0] == '[' && addr_s[alen - 1] == ']' && alen - 2 < sizeof stripped)
  {
    memcpy(stripped, addr_s + 1, alen - 2);
    stripped[alen - 2] = 0;
    addr_s = stripped;
  }
  memset(ss, 0, sizeof *ss);
  struct sockaddr_in *a4 = (struct sockaddr_in *)ss;
  struct sockaddr_in6 *a6 = (struct sockaddr_in6 *)ss;
  if (inet_pton(AF_INET, addr_s, &a4->sin_addr) == 1)
  {
    a4->sin_family = AF_INET, a4->sin_port = htons((uint16_t)port);
    *slen = sizeof *a4, *family = AF_INET;
    *is_loop = (ntohl(a4->sin_addr.s_addr) >> 24) == 127u;
    if (host_out)
      snprintf(host_out, 64, "%s", addr_s);
    return true;
  }
  if (inet_pton(AF_INET6, addr_s, &a6->sin6_addr) == 1)
  {
    a6->sin6_family = AF_INET6, a6->sin6_port = htons((uint16_t)port);
    *slen = sizeof *a6, *family = AF_INET6;
    *is_loop = IN6_IS_ADDR_LOOPBACK(&a6->sin6_addr) != 0;
    if (host_out)
      snprintf(host_out, 64, "[%.60s]", addr_s);
    return true;
  }
  return osmos_fail(err, "--host %.64s: not localhost, an IPv4 address, or an IPv6 address", host);
}

bool server_valid_host(const char *host, char err[OSMOS_ERR])
{
  struct sockaddr_storage ss;
  socklen_t slen = 0;
  int family = AF_INET;
  bool is_loop = false;
  return parse_host_addr(host, 0, &ss, &slen, &family, &is_loop, NULL, err);
}

/* bind IPv4 / IPv6 / localhost non-blocking listening socket; supports port == 0 (OS ephemeral port) */
int server_listen(const char *host, int port, int backlog, int *port_out, bool *loopback_out, char host_out[64],
                  char err[OSMOS_ERR])
{
  struct sockaddr_storage ss;
  socklen_t slen = 0;
  int family = AF_INET;
  bool is_loop = false;
  if (!parse_host_addr(host, port, &ss, &slen, &family, &is_loop, host_out, err))
    return -1;
  const int fd = socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0), one = 1;
  if (fd < 0)
    return osmos_fail(err, "socket(%s): %s", host, strerror(errno)), -1;
  if (family == AF_INET6)
    (void)setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof one);
  if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) || bind(fd, (struct sockaddr *)&ss, slen) ||
      listen(fd, backlog))
  {
    const int se = errno;
    close(fd);
    if (se == EADDRINUSE)
      osmos_fail(err, "port %d on %s is in use (another osmos-api, or rig's: --port another)", port, host);
    else if (se == EACCES)
      osmos_fail(err, "port %d on %s: not permitted (a port under 1024 needs root)", port, host);
    else
      osmos_fail(err, "could not listen on %s:%d (%s)", host, port, strerror(se));
    return -1;
  }
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  struct sockaddr_storage bound;
  socklen_t blen = sizeof bound;
  if (getsockname(fd, (struct sockaddr *)&bound, &blen) == 0)
    *port_out = bound.ss_family == AF_INET6 ? (int)ntohs(((struct sockaddr_in6 *)&bound)->sin6_port)
                                            : (int)ntohs(((struct sockaddr_in *)&bound)->sin_port);
  else
    *port_out = port;
  *loopback_out = is_loop;
  return fd;
}

typedef enum SlotState
{
  SLOT_FREE = 0,
  SLOT_ACTIVE,
  SLOT_EXITED,
} SlotState;

typedef struct ConnSlot
{
  Api *a;
  int fd;
  int idx;
  pthread_t tid;
  SlotState state;
} ConnSlot;

static void *conn_worker(void *arg)
{
  ConnSlot *slot = arg;
  Api *a = slot->a;
  const int fd = slot->fd, idx = slot->idx;
  Http h = {.fd = fd, .body_max = a->body_max};
  const int one = 1;
  const struct timeval idle = {API_IDLE_S, 0}, stall = {API_STALL_S, 0};
  (void)setsockopt(h.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  (void)setsockopt(h.fd, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle);
  (void)setsockopt(h.fd, SOL_SOCKET, SO_SNDTIMEO, &stall, sizeof stall);
  server_handle_conn(a, &h);
  api_scrub(h.auth, sizeof h.auth);
  api_scrub(h.x_api_key, sizeof h.x_api_key);
  free(h.body);
  pthread_mutex_lock(&a->conn_mu);
  a->conn_fds[idx] = -1;
  close(fd);
  slot->state = SLOT_EXITED;
  a->conns--;
  if (a->conns == 0)
    pthread_cond_broadcast(&a->conn_cv);
  pthread_mutex_unlock(&a->conn_mu);
  if (a->wake_wfd >= 0)
  {
    const char b = 'c';
    const ssize_t wr = write(a->wake_wfd, &b, 1);
    (void)wr;
  }
  return NULL;
}

/* reap exited worker threads (called solely from accept thread so SLOT_EXITED -> SLOT_FREE is single-owner) */
static void reap_exited_slots(Api *a, ConnSlot slots[API_CONNS_MAX])
{
  int idxs[API_CONNS_MAX];
  pthread_t tids[API_CONNS_MAX];
  int nr = 0;
  pthread_mutex_lock(&a->conn_mu);
  for (int i = 0; i < API_CONNS_MAX; i++)
    if (slots[i].state == SLOT_EXITED)
      idxs[nr] = i, tids[nr] = slots[i].tid, nr++;
  pthread_mutex_unlock(&a->conn_mu);
  if (!nr)
    return;
  for (int k = 0; k < nr; k++)
    pthread_join(tids[k], NULL);
  pthread_mutex_lock(&a->conn_mu);
  for (int k = 0; k < nr; k++)
    slots[idxs[k]].state = SLOT_FREE;
  pthread_mutex_unlock(&a->conn_mu);
}

static void shutdown_active_conns(Api *a)
{
  pthread_mutex_lock(&a->conn_mu);
  for (int i = 0; i < API_CONNS_MAX; i++)
    if (a->conn_fds[i] >= 0)
      (void)shutdown(a->conn_fds[i], SHUT_RDWR);
  pthread_mutex_unlock(&a->conn_mu);
}

static bool drain_conns(Api *a, int wait_s)
{
  struct timespec dl;
  clock_gettime(CLOCK_MONOTONIC, &dl);
  dl.tv_sec += wait_s;
  pthread_mutex_lock(&a->conn_mu);
  while (a->conns > 0)
    if (pthread_cond_timedwait(&a->conn_cv, &a->conn_mu, &dl) == ETIMEDOUT)
      break;
  const bool empty = a->conns == 0;
  pthread_mutex_unlock(&a->conn_mu);
  return empty;
}

/* wait briefly for clean responses, force-close remaining sockets, then unconditionally join every worker thread
   so no worker can ever outlive slots[] or Api teardown (SCOPE.md ownership invariant) */
static void finish_active_conns(Api *a, ConnSlot slots[API_CONNS_MAX], int wait_s)
{
  if (wait_s <= 0 || !drain_conns(a, wait_s))
    shutdown_active_conns(a);
  for (int i = 0; i < API_CONNS_MAX; i++)
  {
    pthread_mutex_lock(&a->conn_mu);
    const bool live = slots[i].state != SLOT_FREE;
    const pthread_t tid = slots[i].tid;
    pthread_mutex_unlock(&a->conn_mu);
    if (!live)
      continue;
    pthread_join(tid, NULL);
    pthread_mutex_lock(&a->conn_mu);
    slots[i].state = SLOT_FREE;
    pthread_mutex_unlock(&a->conn_mu);
  }
}

static void reject_fast(Api *a, int fd, const char *msg)
{
  const struct timeval quick = {0, API_REJECT_TIMEO_US};
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &quick, sizeof quick);
  Http h = {.fd = fd};
  const uint64_t seq = atomic_fetch_add_explicit(&a->next_req_id, 1, memory_order_relaxed) + 1;
  snprintf(h.req_id, sizeof h.req_id, "req-%s%" PRIu64, a->boot_tag, seq);
  http_error_head(&h, 503, msg, NULL, NULL, API_RETRY_AFTER_BUSY);
  http_linger(fd, false);
  close(fd);
}

int server_run(Api *a, int lfd)
{
  ConnSlot slots[API_CONNS_MAX];
  memset(slots, 0, sizeof slots);
  for (int i = 0; i < API_CONNS_MAX; i++)
    a->conn_fds[i] = -1, slots[i] = (ConnSlot){.a = a, .fd = -1, .idx = i, .state = SLOT_FREE};
  atomic_store_explicit(&g_stop_count, 0, memory_order_relaxed);
  atomic_store_explicit(&g_wake_fd, a->wake_wfd, memory_order_release);
  struct sigaction sa, old_term, old_int;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_stop;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, &old_term);
  sigaction(SIGINT, &sa, &old_int);
  int exit_code = 0;
  for (;;)
  {
    reap_exited_slots(a, slots);
    const int stops = atomic_load_explicit(&g_stop_count, memory_order_relaxed);
    if (stops)
    {
      close(lfd);
      const bool was_ready = engine_ready(&a->engine, NULL);
      const bool force = stops >= 2;
      fprintf(stderr, "osmos-api: %s\n",
              force       ? "forced stop (second signal): terminating engine immediately"
              : was_ready ? "stopping: the engine's conversations set aside"
                          : "stopping while engine is loading");
      const bool clean = engine_quit(&a->engine, force ? 0 : API_QUIT_S, &g_stop_count);
      const bool force_after = atomic_load_explicit(&g_stop_count, memory_order_relaxed) >= 2;
      finish_active_conns(a, slots, force_after ? 0 : API_DRAIN_S);
      fprintf(stderr, "osmos-api: %s\n", clean ? "the engine ended" : "the engine killed (it did not end in time)");
      exit_code = clean ? 0 : 1;
      break;
    }
    EngineSnapshot snap;
    engine_snapshot(&a->engine, &snap);
    if (snap.dead)
    {
      close(lfd);
      (void)engine_quit(&a->engine, API_DRAIN_S, &g_stop_count);
      finish_active_conns(a, slots, API_DRAIN_S);
      fprintf(stderr, "osmos-api: the engine exited: this server with it\n");
      exit_code = 1;
      break;
    }
    struct pollfd pfds[2] = {{.fd = lfd, .events = POLLIN}, {.fd = a->wake_rfd, .events = POLLIN}};
    const int pr = poll(pfds, a->wake_rfd >= 0 ? 2 : 1, a->wake_rfd >= 0 ? -1 : API_POLL_MS);
    if (pr <= 0)
      continue;
    if (a->wake_rfd >= 0 && (pfds[1].revents & POLLIN))
    {
      char drain[64];
      while (read(a->wake_rfd, drain, sizeof drain) > 0)
        ;
    }
    if (!(pfds[0].revents & POLLIN))
      continue;
    const int accept_cap = a->max_conns > 0 ? a->max_conns : API_CONNS;
    for (int accepted = 0; accepted < accept_cap; accepted++)
    {
      if (atomic_load_explicit(&g_stop_count, memory_order_relaxed))
        break;
      const int fd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
      if (fd < 0)
      {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
          break;
        if (errno == EMFILE || errno == ENFILE)
        {
          fprintf(stderr, "osmos-api: accept4: %s (backing off)\n", strerror(errno));
          usleep(API_EMFILE_BACKOFF_US);
        }
        break;
      }
      reap_exited_slots(a, slots);
      int slot = -1;
      pthread_mutex_lock(&a->conn_mu);
      if (a->conns < a->max_conns)
      {
        for (int i = 0; i < API_CONNS_MAX; i++)
          if (slots[i].state == SLOT_FREE)
          {
            slot = i, a->conn_fds[i] = fd, slots[i].fd = fd, slots[i].state = SLOT_ACTIVE, a->conns++;
            break;
          }
      }
      if (slot < 0)
        a->conns_rejected++;
      pthread_mutex_unlock(&a->conn_mu);
      if (slot < 0)
      {
        reject_fast(a, fd, "too many connections");
        continue;
      }
      if (pthread_create(&slots[slot].tid, NULL, conn_worker, &slots[slot]))
      {
        pthread_mutex_lock(&a->conn_mu);
        a->conn_fds[slot] = -1, slots[slot].state = SLOT_FREE, a->conns--, a->conns_rejected++;
        if (a->conns == 0)
          pthread_cond_broadcast(&a->conn_cv);
        pthread_mutex_unlock(&a->conn_mu);
        reject_fast(a, fd, "no thread for it");
        continue;
      }
    }
  }
  sigaction(SIGTERM, &old_term, NULL);
  sigaction(SIGINT, &old_int, NULL);
  atomic_store_explicit(&g_wake_fd, -1, memory_order_release);
  return exit_code;
}
