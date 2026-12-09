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
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "api.h"
#include "config.h"
#include "dialect.h"
#include "osmos/err.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/model/gguf.h"
#include "osmos/version.h"

#define API_PORT 8091  /* the installer's first (tools/install/rig.py PORT_BASE) */
#define API_CONNS 16   /* base concurrent connections (scales with parallel + 16 when parallel > 1) */
#define API_POLL_MS 1000
#define API_IDLE_S 10  /* a request's bytes awaited this long at most: an idle connection closed, not held */
#define API_STALL_S 60 /* a reply's send blocked this long: its client taken as gone (a stream's run STOPped) */
#define API_QUIT_S 120 /* the engine's end awaited this long on a stop: its conversations written to their folder */

static const char kUsage[] =
    "usage:\n"
    "  osmos-api --config <pack>/osmos.json [--port N] [--host A] [--engine <osmos-serve>]\n"
    "            [--ctx N|Nk|Nm] [--kv-tokens N|auto | --kv-gb GiB]\n"
    "            [--allow-origin <origin>]... [--keepalive-ms N]\n"
    "  osmos-api --tokenize --model <first shard>\n"
    "  osmos-api --version | --help\n";

static int die(const char *why)
{
  fprintf(stderr, "osmos-api: %s\n", why);
  return 1;
}

static Api api;
static bool loopback; /* bound to a loopback address: a Host not its names refused (DNS rebinding) */
static int port_bound;
static char host_bound[64];
static pthread_mutex_t conns_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t conns_cv;
static int conns;

/* a Host one of this loopback server's names - localhost, 127.0.0.1, [::1], or the bound address (case aside) - with
   its port or none */
static bool host_ours(const char *host)
{
  const char *names[4] = {"localhost", "127.0.0.1", "[::1]", host_bound[0] ? host_bound : NULL};
  for (size_t i = 0; i < sizeof names / sizeof *names; i++)
  {
    if (!names[i])
      continue;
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
  HttpHead rd;
  int status = http_read_head(h, &rd, err);
  if (status)
  {
    http_error(h, status, err);
    if (rd.any_bytes)
      http_linger(h->fd, true); /* unread body bytes drained; skip 2s linger on 0-byte idle timeouts */
    http_head_free(&rd);
    return;
  }
  /* validate Host and Origin BEFORE 100-Continue or body allocation (and Host before OPTIONS preflight) */
  if (!h->host[0])
  {
    http_error(h, 400, "no Host header (HTTP/1.1 requires one)");
    http_linger(h->fd, true), http_head_free(&rd);
    return;
  }
  if (loopback && !host_ours(h->host))
  {
    http_error(h, 403, "a Host not this server's (localhost, 127.0.0.1 or [::1], its port): refused");
    http_linger(h->fd, true), http_head_free(&rd);
    return;
  }
  if (h->origin[0]) /* a browser's: its origin named by --allow-origin taken (CORS), any other refused */
  {
    bool allowed = false;
    for (int i = 0; !allowed && i < api.n_allow; i++)
      allowed = !strcmp(h->origin, api.allow[i]);
    if (!allowed)
    {
      http_error(h, 403,
                 "a browser's request (an Origin header): osmos-api serves local clients and the origins "
                 "--allow-origin names, not this page");
      http_linger(h->fd, true), http_head_free(&rd);
      return;
    }
    snprintf(h->cors, sizeof h->cors,
             "Access-Control-Allow-Origin: %s\r\n"
             "Access-Control-Expose-Headers: x-osmos-loop, x-osmos-seed, x-osmos-prompt, x-should-retry\r\n"
             "Vary: Origin\r\n",
             h->origin);
    if (!strcmp(h->method, "OPTIONS")) /* the preflight: what a page may send */
    {
      http_preflight(h), http_head_free(&rd);
      return;
    }
  }
  status = http_read_body(h, &rd, err);
  if (status)
  {
    http_error(h, status, err);
    http_linger(h->fd, true);
    return;
  }
  char *q = strchr(h->path, '?');
  if (q)
    *q = 0;
  const bool get = !strcmp(h->method, "GET"), head = !strcmp(h->method, "HEAD"), post = !strcmp(h->method, "POST");
  if (!strcmp(h->path, "/health"))
  {
    if (!get && !head)
      http_error(h, 405, "method not allowed");
    else
    {
      const bool ready = engine_ready(&api.engine, NULL);
      const char *b = ready ? "{\"status\": \"ok\"}" : "{\"status\": \"loading\"}";
      if (head)
        http_send_head(h, ready ? 200 : 503, "application/json", strlen(b), NULL);
      else
        http_send(h, ready ? 200 : 503, "application/json", b, strlen(b));
    }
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

static bool drain_conns(int wait_s)
{
  struct timespec dl;
  clock_gettime(CLOCK_MONOTONIC, &dl);
  dl.tv_sec += wait_s;
  pthread_mutex_lock(&conns_mu);
  while (conns > 0)
    if (pthread_cond_timedwait(&conns_cv, &conns_mu, &dl) == ETIMEDOUT)
      break;
  const bool drained = conns == 0;
  pthread_mutex_unlock(&conns_mu);
  return drained;
}

static void *connection(void *arg)
{
  Http h = {.fd = (int)(intptr_t)arg};
  const int one = 1;
  const struct timeval idle = {API_IDLE_S, 0}, stall = {API_STALL_S, 0};
  (void)setsockopt(h.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); /* no Nagle wait on SSE/small replies */
  (void)setsockopt(h.fd, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle); /* http_read's recv: a timeout an error */
  (void)setsockopt(h.fd, SOL_SOCKET, SO_SNDTIMEO, &stall, sizeof stall); /* send_all's send: a timeout a failure */
  answer(&h);
  free(h.body);
  close(h.fd);
  pthread_mutex_lock(&conns_mu);
  conns--;
  if (conns == 0)
    pthread_cond_broadcast(&conns_cv);
  pthread_mutex_unlock(&conns_mu);
  return NULL;
}

static int listen_on(const char *host, int port, int backlog)
{
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
  if (inet_pton(AF_INET, host, &a.sin_addr) != 1)
    return -1;
  const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), one = 1;
  if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one) ||
      bind(fd, (struct sockaddr *)&a, sizeof a) || listen(fd, backlog))
    return fd >= 0 ? close(fd), -1 : -1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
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

static int parse_port(const char *s)
{
  if (!s || *s < '0' || *s > '9')
    return -1;
  errno = 0;
  char *end = NULL;
  const long v = strtol(s, &end, 10);
  return errno || *end || v < 1 || v > 65535 ? -1 : (int)v;
}

/* osmos.json's vision: images taken, their caps (each its default unless given lower), the dialect's placeholder,
   a directory of this server's own (0700) their bytes wait in for osmos-serve */
static bool vision_of(Api *a, const Config *c, char err[OSMOS_ERR])
{
  ApiVision *v = &a->vision;
  v->pad = a->d->image_pad ? tokenizer_find(a->tok, a->d->image_pad) : -1;
  if (!c->vision_rows[0] && !c->vision_mmproj[0])
    return true;
  if (v->pad < 0)
    return osmos_fail(err, "osmos.json: vision: this model's chat takes no images (no image placeholder)");
  v->on = true;
  snprintf(v->rows, sizeof v->rows, "%s", c->vision_mmproj[0] ? c->vision_mmproj : c->vision_rows);
  v->tokens = c->vision_mmproj[0] ? (c->vision_tokens ? c->vision_tokens : 1024) : 0;
  v->max_images = c->vision_max_images > 0 && c->vision_max_images < GEN_IMAGES_MAX ? (unsigned)c->vision_max_images
                                                                                    : GEN_IMAGES_MAX;
  v->max_bytes = c->vision_max_bytes > 0 && c->vision_max_bytes < API_BODY_MAX ? (size_t)c->vision_max_bytes
                                                                               : API_BODY_MAX;
  v->max_pixels = c->vision_max_pixels > 0 && c->vision_max_pixels < API_IMAGE_PIXELS ? (uint64_t)c->vision_max_pixels
                                                                                    : API_IMAGE_PIXELS;
  const char *tmp = getenv("TMPDIR");
  snprintf(v->dir, sizeof v->dir, "%s/osmos-api-images-XXXXXX", tmp && *tmp ? tmp : "/tmp");
  if (!mkdtemp(v->dir))
    return osmos_fail(err, "vision: the images' directory not made under %s", tmp && *tmp ? tmp : "/tmp");
  return true;
}

int main(int argc, char **argv)
{
  bool want_tokenize = false, want_version = false, want_help = false;
  const char *cfg_path = NULL, *model_path = NULL, *engine_arg = NULL;
  const char *host = "127.0.0.1", *port_arg = NULL;
  const char *ctx_arg = NULL, *kv_tok_arg = NULL, *kv_gb_arg = NULL, *ka_arg = NULL;
  for (int i = 1; i < argc; i++)
  {
    const char *a = argv[i];
    if (!strcmp(a, "--help") || !strcmp(a, "-h"))
      want_help = true;
    else if (!strcmp(a, "--version"))
      want_version = true;
    else if (!strcmp(a, "--tokenize"))
      want_tokenize = true;
    else if (!strcmp(a, "--config") || !strcmp(a, "--model") || !strcmp(a, "--engine") || !strcmp(a, "--host") ||
             !strcmp(a, "--port") || !strcmp(a, "--ctx") || !strcmp(a, "--kv-tokens") || !strcmp(a, "--kv-gb") ||
             !strcmp(a, "--keepalive-ms") || !strcmp(a, "--allow-origin"))
    {
      if (i + 1 >= argc)
      {
        char why[128];
        snprintf(why, sizeof why, "%s requires a value", a);
        return die(why);
      }
      const char *v = argv[++i];
      if (!strcmp(a, "--config"))
        cfg_path = v;
      else if (!strcmp(a, "--model"))
        model_path = v;
      else if (!strcmp(a, "--engine"))
        engine_arg = v;
      else if (!strcmp(a, "--host"))
        host = v;
      else if (!strcmp(a, "--port"))
        port_arg = v;
      else if (!strcmp(a, "--ctx"))
        ctx_arg = v;
      else if (!strcmp(a, "--kv-tokens"))
        kv_tok_arg = v;
      else if (!strcmp(a, "--kv-gb"))
        kv_gb_arg = v;
      else if (!strcmp(a, "--keepalive-ms"))
        ka_arg = v;
      else if (!strcmp(a, "--allow-origin"))
      {
        if (api.n_allow == API_ORIGINS_MAX || !v[0] || strpbrk(v, "\r\n *"))
          return die("--allow-origin: an origin a page says (scheme://host[:port]), 16 at most, never *");
        api.allow[api.n_allow++] = v;
      }
    }
    else
    {
      char why[160];
      snprintf(why, sizeof why, "unknown flag %.64s (try --help)", a);
      return die(why);
    }
  }
  if (want_help)
    return fputs(kUsage, stdout), 0;
  if (want_version)
    return printf("osmos %s\n", OSMOS_VERSION), 0;
  if (want_tokenize)
    return model_path ? tokenize(model_path) : die("usage: osmos-api --tokenize --model <first shard>");
  if (!cfg_path)
    return fputs(kUsage, stderr), 1;
  const int port = port_arg ? parse_port(port_arg) : API_PORT;
  if (port < 0)
    return die("--port takes an integer from 1 to 65535");
  char err[OSMOS_ERR] = "", self[PATH_MAX], engine[PATH_MAX];
  const ssize_t sn = readlink("/proc/self/exe", self, sizeof self - 1);
  self[sn > 0 ? sn : 0] = 0;
  char *slash = strrchr(self, '/');
  snprintf(engine, sizeof engine, "%.*s/osmos-serve", slash ? (int)(slash - self) : 1, slash ? self : ".");
  Config c;
  if (!config_read(cfg_path, &c, err))
    return die(err);
  api.fill_orphans = c.fill_orphans;
  api.temperature = c.temperature, api.top_p = c.top_p, api.top_k = c.top_k;
  api.started = (long long)time(NULL);
  pthread_mutex_init(&api.seen_mu, NULL);
  pthread_condattr_t cattr;
  pthread_condattr_init(&cattr);
  pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
  pthread_cond_init(&conns_cv, &cattr);
  pthread_condattr_destroy(&cattr);
  if (ctx_arg) /* the pack's max_context, overridden: a shorter context (less memory) or 1M */
  {
    const unsigned ctx = ctx_of(ctx_arg);
    if (!ctx)
      return die("--ctx takes a length from 4096 to 1048576: N, Nk or Nm (524288, 512k, 1m)");
    fprintf(stderr, "osmos-api: context %u (--ctx; the pack's %u)\n", ctx, c.max_context);
    c.max_context = ctx;
  }
  if (kv_tok_arg && kv_gb_arg)
    return die("--kv-tokens and --kv-gb cannot both be given");
  if (kv_tok_arg) /* the pack's KV pool, overridden (auto: osmos-serve's own size) */
  {
    uint32_t kv = 0;
    if (!kv_tokens_parse(kv_tok_arg, &kv))
      return die("--kv-tokens takes auto or a token count from 512 to 4294967295: N, Nk or Nm");
    c.kv_tokens = kv, c.kv_gb = 0;
  }
  if (kv_gb_arg)
  {
    char *end = NULL;
    const double gb = strtod(kv_gb_arg, &end);
    if (end == kv_gb_arg || *end || !(gb > 0) || gb > 1e6)
      return die("--kv-gb takes a positive number of GiB");
    c.kv_gb = gb, c.kv_tokens = 0;
  }
  if (ka_arg) /* (a test's shorter one) */
  {
    char *e = NULL;
    errno = 0;
    const long v = strtol(ka_arg, &e, 10);
    if (errno || e == ka_arg || *e || v < 100 || v > 600000)
      return die("--keepalive-ms: a whole number of milliseconds, 100 to 600000");
    api.keepalive_ms = (uint32_t)v;
  }
  if (c.served_name[0]) /* (osmos.json's served_name: the id clients already name, e.g. another server's) */
    snprintf(api.model, sizeof api.model, "%s", c.served_name);
  else
    snprintf(api.model, sizeof api.model, "osmos-%s", c.pack);
  api.ignore = c.ignore;
  snprintf(api.pack, sizeof api.pack, "%s", c.pack);
  if (c.recur[0]) /* (the adapter's name: its path's last part, a trailing slash aside) */
  {
    size_t n = strlen(c.recur);
    while (n > 1 && c.recur[n - 1] == '/')
      n--;
    size_t at = n;
    while (at && c.recur[at - 1] != '/')
      at--;
    snprintf(api.recur, sizeof api.recur, "%.*s", (int)(n - at), c.recur + at);
    api.recur_passes = c.recur_passes, api.recur_prompt_split = c.recur_prompt_split;
  }
  api_models_read(&api, c.model, c.engram, c.overlay);
  osmos_clear(err);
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
    return tokenizer_destroy(api.tok), snprintf(err, sizeof err, "the tokenizer has no %s", api.d->eos), die(err);
  if (!vision_of(&api, &c, err))
    return tokenizer_destroy(api.tok), die(err);
  osmos_clear(err);
  char *args[CONFIG_ARGS_MAX]; /* osmos-serve's rule: no end before an answer past the dialect's think_end */
  if (!config_argv(&c, engine_arg ? engine_arg : engine, api.eos, api.d->answer_after, args, err))
    return api_vision_cleanup(&api.vision), tokenizer_destroy(api.tok), die(err);
  const int max_conns = c.parallel > 1 ? (int)c.parallel + 16 : API_CONNS;
  const int lfd = listen_on(host, port, max_conns);
  loopback = !strncmp(host, "127.", 4), port_bound = port;
  snprintf(host_bound, sizeof host_bound, "%s", host);
  if (lfd < 0)
  {
    char why[256];
    snprintf(why, sizeof why, errno == EADDRINUSE ? "port %d on %s is in use (another osmos-api, or rig's: --port another)"
                              : errno == EACCES   ? "port %d on %s: not permitted (a port under 1024 needs root)"
                                                  : "could not listen on port %d on %s (--host an IPv4 address, --port)",
             port, host);
    return api_vision_cleanup(&api.vision), tokenizer_destroy(api.tok), die(why);
  }
  osmos_clear(err);
  if (!engine_start(&api.engine, args, c.drafter[0] != 0, err))
    return close(lfd), api_vision_cleanup(&api.vision), tokenizer_destroy(api.tok), die(err);
  fprintf(stderr, "osmos-api: %s on %s:%d (the engine loading)\n", api.model, host, port);
  struct sigaction sa = {.sa_handler = on_stop}; /* no SA_RESTART: poll wakes */
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, NULL), sigaction(SIGINT, &sa, NULL);
  const struct timeval quick_send = {1, 0};
  for (;;)
  {
    if (stopping)
    {
      close(lfd); /* no new connections; the engine's conversations set aside and written before the end */
      fprintf(stderr, "osmos-api: stopping: the engine's conversations set aside\n");
      const bool clean = engine_quit(&api.engine, API_QUIT_S);
      if (drain_conns(2))
      {
        engine_destroy(&api.engine);
        api_vision_cleanup(&api.vision);
        tokenizer_destroy(api.tok), api.tok = NULL;
        pthread_mutex_destroy(&api.seen_mu);
        pthread_cond_destroy(&conns_cv);
      }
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
      const bool room = conns < max_conns;
      conns += room;
      pthread_mutex_unlock(&conns_mu);
      pthread_t t;
      if (!room)
      {
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &quick_send, sizeof quick_send);
        http_error_head(&(Http){.fd = fd}, 503, "too many connections", NULL, NULL, "Retry-After: 1\r\n");
        http_linger(fd, false), close(fd);
      }
      else if (pthread_create(&t, NULL, connection, (void *)(intptr_t)fd))
      {
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &quick_send, sizeof quick_send);
        http_error_head(&(Http){.fd = fd}, 503, "no thread for it", NULL, NULL, "Retry-After: 1\r\n");
        http_linger(fd, false), close(fd);
        pthread_mutex_lock(&conns_mu);
        conns--;
        if (conns == 0)
          pthread_cond_broadcast(&conns_cv);
        pthread_mutex_unlock(&conns_mu);
      }
      else
        pthread_detach(t);
    }
    pthread_mutex_lock(&api.engine.mu);
    const bool dead = api.engine.dead;
    pthread_mutex_unlock(&api.engine.mu);
    if (dead)
    {
      close(lfd);
      (void)engine_quit(&api.engine, 2);
      if (drain_conns(2))
      {
        engine_destroy(&api.engine);
        api_vision_cleanup(&api.vision);
        tokenizer_destroy(api.tok), api.tok = NULL;
        pthread_mutex_destroy(&api.seen_mu);
        pthread_cond_destroy(&conns_cv);
      }
      return die("the engine exited: this server with it");
    }
  }
}
