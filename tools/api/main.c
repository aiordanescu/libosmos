/* osmos-api: the engine as an OpenAI-compatible server (DESIGN.md, "osmos-api").

     osmos-api --config <pack>/osmos.json [--port N] [--host A] [--engine <osmos-serve>] [--ctx N|Nk|Nm]
               [--allow-origin <origin>]... [--keepalive-ms N]
     osmos-api --tokenize --model <first shard>     (stdin's text as the prompt's ids, one line: for tests)
     osmos-api --version

   POST /v1/chat/completions, GET /v1/models, GET /health (503 while the engine loads), GET /metrics (Prometheus).
   osmos-serve - beside this
   binary unless --engine names another - runs as the child with the pack's settings (osmos.json, the installer's);
   its exit ends this server (the launcher restarts it). --allow-origin (repeatable): a web page's origin whose
   requests are taken - its preflight answered, every response carrying CORS's headers for it; any other browser's
   request (an Origin header) refused. --ctx overrides the pack's max_context; --keepalive-ms a stream's keep-alive */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <limits.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "api.h"
#include "config.h"
#include "dialect.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/gguf.h"
#include "osmos/version.h"

#define API_PORT 8091  /* the installer's first (tools/install/rig.py PORT_BASE) */
#define API_CONNS 16   /* connections at once: past it a 503 (a local client's handful; the engine runs few) */
#define API_POLL_MS 1000
#define API_IDLE_S 10  /* a request's bytes awaited this long at most: an idle connection closed, not held */
#define API_STALL_S 60 /* a reply's send blocked this long: its client taken as gone (a stream's run STOPped) */
#define API_QUIT_S 120 /* the engine's end awaited this long on a stop: its conversations written to their folder */

static const char *opt(int argc, char **argv, const char *name, const char *dflt)
{
  for (int i = 1; i + 1 < argc; i++)
    if (!strcmp(argv[i], name))
      return argv[i + 1];
  return dflt;
}

static bool has(int argc, char **argv, const char *name)
{
  for (int i = 1; i < argc; i++)
    if (!strcmp(argv[i], name))
      return true;
  return false;
}

static int die(const char *why)
{
  fprintf(stderr, "osmos-api: %s\n", why);
  return 1;
}

static Api api;
static bool loopback; /* bound to a loopback address: a Host not its names refused (DNS rebinding) */
static int port_bound;
static pthread_mutex_t conns_mu = PTHREAD_MUTEX_INITIALIZER;
static int conns;

/* a Host one of this loopback server's names - localhost, 127.0.0.1, [::1] (case aside) - with its port or none */
static bool host_ours(const char *host)
{
  static const char *const names[] = {"localhost", "127.0.0.1", "[::1]"};
  for (size_t i = 0; i < sizeof names / sizeof *names; i++)
  {
    const size_t n = strlen(names[i]);
    if (strncasecmp(host, names[i], n))
      continue;
    if (!host[n])
      return true;
    char *e;
    if (host[n] == ':' && host[n + 1] >= '0' && host[n + 1] <= '9' && strtol(host + n + 1, &e, 10) == port_bound && !*e)
      return true;
  }
  return false;
}

static void answer(Http *h)
{
  char err[OSMOS_ERR] = "";
  const int status = http_read(h, err);
  if (status)
  {
    http_error(h, status, err);
    http_linger(h->fd, true); /* its bytes unread: drained, so the client reads the status, not a reset */
    return;
  }
  /* a web page's request refused before anything is read into the engine: any page can POST text/plain to
     localhost with no preflight - a browser says its Origin, and DNS rebinding a Host not this server's */
  if (h->origin[0]) /* a browser's: its origin named by --allow-origin taken (CORS), any other refused */
  {
    bool allowed = false;
    for (int i = 0; !allowed && i < api.n_allow; i++)
      allowed = !strcmp(h->origin, api.allow[i]);
    if (!allowed)
      return (void)http_error(h, 403, "a browser's request (an Origin header): osmos-api serves local clients and the "
                                      "origins --allow-origin names, not this page");
    snprintf(h->cors, sizeof h->cors, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", h->origin);
    if (!strcmp(h->method, "OPTIONS")) /* the preflight: what a page may send */
      return (void)http_preflight(h);
  }
  if (!h->host[0])
    return (void)http_error(h, 400, "no Host header (HTTP/1.1 requires one)");
  if (loopback && !host_ours(h->host))
    return (void)http_error(h, 403, "a Host not this server's (localhost, 127.0.0.1 or [::1], its port): refused");
  char *q = strchr(h->path, '?');
  if (q)
    *q = 0;
  const bool get = !strcmp(h->method, "GET"), post = !strcmp(h->method, "POST");
  if (!strcmp(h->path, "/health"))
  {
    const bool ready = engine_ready(&api.engine, NULL);
    const char *b = ready ? "{\"status\": \"ok\"}" : "{\"status\": \"loading\"}";
    http_send(h, ready ? 200 : 503, "application/json", b, strlen(b));
  }
  else if (!strcmp(h->path, "/v1/models") && get)
    api_models(&api, h);
  else if (!strcmp(h->path, "/metrics") && get)
    api_metrics(&api, h);
  else if (!strcmp(h->path, "/v1/chat/completions") && post)
    api_chat(&api, h);
  else if (!strcmp(h->path, "/v1/chat/completions") || !strcmp(h->path, "/v1/models") || !strcmp(h->path, "/metrics"))
    http_error(h, 405, "method not allowed");
  else
    http_error(h, 404, "not found (POST /v1/chat/completions, GET /v1/models, GET /health, GET /metrics)");
}

static volatile sig_atomic_t stopping; /* SIGTERM / SIGINT: the engine QUIT, then this server's end */

static void on_stop(int sig) { (void)sig, stopping = 1; }

static void *connection(void *arg)
{
  Http h = {.fd = (int)(intptr_t)arg};
  const struct timeval idle = {API_IDLE_S, 0}, stall = {API_STALL_S, 0};
  (void)setsockopt(h.fd, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle); /* http_read's recv: a timeout an error */
  (void)setsockopt(h.fd, SOL_SOCKET, SO_SNDTIMEO, &stall, sizeof stall); /* send_all's send: a timeout a failure */
  answer(&h);
  free(h.body);
  close(h.fd);
  pthread_mutex_lock(&conns_mu);
  conns--;
  pthread_mutex_unlock(&conns_mu);
  return NULL;
}

static int listen_on(const char *host, int port)
{
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
  if (inet_pton(AF_INET, host, &a.sin_addr) != 1)
    return -1;
  const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), one = 1;
  if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) ||
      bind(fd, (struct sockaddr *)&a, sizeof a) || listen(fd, API_CONNS))
    return fd >= 0 ? close(fd), -1 : -1;
  return fd;
}

static int tokenize(const char *model)
{
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_header(model, err); /* the tokenizer: the first shard's metadata */
  Tokenizer *t = g ? tokenizer_create(g, err) : NULL;
  gguf_destroy(g);
  if (!t)
    return die(err);
  JsonBuf in = {0};
  char buf[1 << 16];
  size_t k;
  while ((k = fread(buf, 1, sizeof buf, stdin)) > 0)
    json_put(&in, buf, k);
  int32_t *ids = malloc((in.n + 1) * sizeof *ids);
  const int64_t n = ids ? tokenizer_encode(t, in.p ? in.p : "", in.n, true, ids, in.n + 1) : -1;
  for (int64_t i = 0; i < n; i++)
    printf(i ? ",%d" : "%d", ids[i]);
  printf("\n");
  free(ids), free(in.p), tokenizer_destroy(t);
  return n < 0;
}

/* --ctx: a context length as N, Nk (x 1,024) or Nm (x 1,048,576); 0 when it is not one, or outside API_CTX */
#define API_CTX_MIN 4096u
#define API_CTX_MAX 1048576u /* the largest any pack's model reads (DeepSeek-V4.1's 1M; Qwen's YaRN to it) */
static unsigned ctx_of(const char *s)
{
  if (!s || *s < '0' || *s > '9')
    return 0;
  errno = 0;
  char *end = NULL;
  const unsigned long long v = strtoull(s, &end, 10);
  const unsigned long long m = !*end ? 1 : (*end == 'k' || *end == 'K') && !end[1] ? 1024
                               : (*end == 'm' || *end == 'M') && !end[1] ? 1048576 : 0;
  if (errno || end == s || !m || v > API_CTX_MAX / m)
    return 0;
  const unsigned long long n = v * m;
  return n >= API_CTX_MIN ? (unsigned)n : 0;
}

int main(int argc, char **argv)
{
  if (argc == 2 && !strcmp(argv[1], "--version"))
    return printf("osmos %s\n", OSMOS_VERSION), 0;
  if (has(argc, argv, "--tokenize"))
    return opt(argc, argv, "--model", NULL) ? tokenize(opt(argc, argv, "--model", NULL))
                                            : die("usage: osmos-api --tokenize --model <first shard>");
  const char *cfg_path = opt(argc, argv, "--config", NULL);
  if (!cfg_path)
    return die("usage: osmos-api --config <pack>/osmos.json [--port N] [--host A] [--engine <osmos-serve>] "
               "[--ctx N|Nk|Nm] [--kv-tokens N|auto | --kv-gb GiB]");
  char err[OSMOS_ERR], self[PATH_MAX], engine[PATH_MAX];
  const ssize_t sn = readlink("/proc/self/exe", self, sizeof self - 1);
  self[sn > 0 ? sn : 0] = 0;
  char *slash = strrchr(self, '/');
  snprintf(engine, sizeof engine, "%.*s/osmos-serve", slash ? (int)(slash - self) : 1, slash ? self : ".");
  Config c;
  if (!config_read(cfg_path, &c, err))
    return die(err);
  api.fill_orphans = c.fill_orphans;
  api.temperature = c.temperature, api.top_p = c.top_p, api.top_k = c.top_k;
  pthread_mutex_init(&api.seen_mu, NULL);
  if (opt(argc, argv, "--ctx", NULL)) /* the pack's max_context, overridden: a shorter context (less memory) or 1M */
  {
    const unsigned ctx = ctx_of(opt(argc, argv, "--ctx", NULL));
    if (!ctx)
      return die("--ctx takes a length from 4096 to 1048576: N, Nk or Nm (524288, 512k, 1m)");
    fprintf(stderr, "osmos-api: context %u (--ctx; the pack's %u)\n", ctx, c.max_context);
    c.max_context = ctx;
  }
  if (opt(argc, argv, "--kv-tokens", NULL) && opt(argc, argv, "--kv-gb", NULL))
    return die("--kv-tokens and --kv-gb cannot both be given");
  if (opt(argc, argv, "--kv-tokens", NULL)) /* the pack's KV pool, overridden (auto: osmos-serve's own size) */
  {
    uint32_t kv = 0;
    if (!kv_tokens_parse(opt(argc, argv, "--kv-tokens", NULL), &kv))
      return die("--kv-tokens takes auto or a token count from 512 to 4294967295: N, Nk or Nm");
    c.kv_tokens = kv, c.kv_gb = 0;
  }
  if (opt(argc, argv, "--kv-gb", NULL))
  {
    char *end = NULL;
    const double gb = strtod(opt(argc, argv, "--kv-gb", NULL), &end);
    if (end == opt(argc, argv, "--kv-gb", NULL) || *end || !(gb > 0) || gb > 1e6)
      return die("--kv-gb takes a positive number of GiB");
    c.kv_gb = gb, c.kv_tokens = 0;
  }
  snprintf(api.model, sizeof api.model, "osmos-%s", c.pack);
  snprintf(api.pack, sizeof api.pack, "%s", c.pack);
  api_models_read(&api, c.model, c.engram, c.overlay);
  Gguf *g = gguf_header(c.model, err); /* the tokenizer and the family alone: osmos-serve opens the model */
  const char *arch = gguf_arch(g);
  const GgufKv *tmpl = g ? gguf_kv(g, "tokenizer.chat_template") : NULL, *pre = g ? gguf_kv(g, "tokenizer.ggml.pre") : NULL;
  api.d = arch ? dialect_of(arch, pre && pre->type == GGUF_STRING ? pre->v.s : NULL,
                            tmpl && tmpl->type == GGUF_STRING ? tmpl->v.s : NULL)
               : NULL;
  api.tok = g && api.d ? tokenizer_create(g, err) : NULL;
  api.preserve_thinking = c.preserve_set ? c.preserve_thinking : api.d && api.d->preserves;
  if (g && !api.d)
    snprintf(err, sizeof err, "the model: no chat dialect for its architecture %.64s (deepseek41, qwen4exp, lfm3, minicpm5_moe, inkling2, inkling2_loop, hy_v4_flash)", arch ? arch : "(none)");
  gguf_destroy(g);
  if (!api.tok)
    return die(err);
  api.eos = tokenizer_find(api.tok, api.d->eos);
  if (api.eos < 0)
    return snprintf(err, sizeof err, "the tokenizer has no %s", api.d->eos), die(err);
  char *args[CONFIG_ARGS_MAX]; /* osmos-serve's rule: no end before an answer past the dialect's think_end */
  if (!config_argv(&c, opt(argc, argv, "--engine", engine), api.eos, api.d->answer_after, args, err))
    return die(err);
  char dport[16];
  snprintf(dport, sizeof dport, "%d", API_PORT);
  if (opt(argc, argv, "--keepalive-ms", NULL)) /* (a test's shorter one) */
  {
    char *e;
    const long v = strtol(opt(argc, argv, "--keepalive-ms", NULL), &e, 10);
    if (*e || v < 100 || v > 600000)
      return die("--keepalive-ms: a whole number of milliseconds, 100 to 600000");
    api.keepalive_ms = (uint32_t)v;
  }
  for (int i = 1; i + 1 < argc; i++) /* --allow-origin, each its own */
    if (!strcmp(argv[i], "--allow-origin"))
    {
      if (api.n_allow == API_ORIGINS_MAX || !argv[i + 1][0] || strpbrk(argv[i + 1], "\r\n *"))
        return die("--allow-origin: an origin a page says (scheme://host[:port]), 16 at most, never *");
      api.allow[api.n_allow++] = argv[++i];
    }
  const int port = atoi(opt(argc, argv, "--port", dport));
  const int lfd = listen_on(opt(argc, argv, "--host", "127.0.0.1"), port);
  loopback = !strncmp(opt(argc, argv, "--host", "127.0.0.1"), "127.", 4), port_bound = port;
  if (lfd < 0)
  {
    char why[256];
    snprintf(why, sizeof why, errno == EADDRINUSE ? "port %d on %s is in use (another osmos-api, or rig's: --port another)"
                              : errno == EACCES   ? "port %d on %s: not permitted (a port under 1024 needs root)"
                                                  : "could not listen on port %d on %s (--host an IPv4 address, --port)",
             port, opt(argc, argv, "--host", "127.0.0.1"));
    return die(why);
  }
  if (!engine_start(&api.engine, args, c.drafter[0] != 0, err))
    return die(err);
  fprintf(stderr, "osmos-api: %s on %s:%d (the engine loading)\n", api.model, opt(argc, argv, "--host", "127.0.0.1"),
          port);
  struct sigaction sa = {.sa_handler = on_stop}; /* no SA_RESTART: poll wakes */
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, NULL), sigaction(SIGINT, &sa, NULL);
  for (;;)
  {
    if (stopping)
    {
      close(lfd); /* no new connections; the engine's conversations set aside and written before the end */
      fprintf(stderr, "osmos-api: stopping: the engine's conversations set aside\n");
      const bool clean = engine_quit(&api.engine, API_QUIT_S);
      fprintf(stderr, "osmos-api: %s\n", clean ? "the engine ended" : "the engine killed (it did not end in time)");
      return clean ? 0 : 1;
    }
    struct pollfd p = {.fd = lfd, .events = POLLIN};
    if (poll(&p, 1, API_POLL_MS) > 0)
    {
      const int fd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
      if (fd < 0)
        continue;
      pthread_mutex_lock(&conns_mu);
      const bool room = conns < API_CONNS;
      conns += room;
      pthread_mutex_unlock(&conns_mu);
      pthread_t t;
      if (!room)
        http_error(&(Http){.fd = fd}, 503, "too many connections"), http_linger(fd, false), close(fd);
      else if (pthread_create(&t, NULL, connection, (void *)(intptr_t)fd))
        http_error(&(Http){.fd = fd}, 503, "no thread for it"), close(fd), pthread_mutex_lock(&conns_mu), conns--,
            pthread_mutex_unlock(&conns_mu);
      else
        pthread_detach(t);
    }
    pthread_mutex_lock(&api.engine.mu);
    const bool dead = api.engine.dead;
    pthread_mutex_unlock(&api.engine.mu);
    if (dead)
      return die("the engine exited: this server with it");
  }
}
