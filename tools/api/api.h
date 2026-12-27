/* osmos-api's shared shapes: the engine (osmos-serve, its child, over the protocol), a request's run on it, a
   connection's HTTP, and the per-server Api state (zero mutable globals). design: DESIGN.md, "osmos-api" */
#pragma once

#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "dialect.h"
#include "image.h"
#include "osmos/model/quant_report.h"
#include "osmos/text/chat.h"
#include "osmos/text/json.h"
#include "osmos/text/tokenizer.h"

#define API_LINGER_MS 2000             /* refused request's unread bytes drained at most this long (http_linger) */
#define API_LINGER_NONBLOCK_MAX (64u << 10) /* accept-thread nonblocking drain cap (never DoS accept loop) */
#define API_BODY_MAX (32u << 20)       /* default request body cap: 32 MiB (configurable 1..128 MiB via max_body_mb) */
#define API_BODY_MAX_CAP (128u << 20)  /* maximum configurable body cap (128 MiB) */
#define API_TREE_MAX (34u << 20)       /* default JSON tree memory budget (fits 32 MiB text/base64, blocks tiny-value DoS) */
#define API_HEAD_MAX (64u << 10)       /* request line and headers cap */
#define API_REQUEST_S 10               /* headers deadline from first byte (and first-byte idle timeout) */
#define API_BODY_S_MB 1                /* extra deadline seconds per MiB of body */
#define API_ORIGINS_MAX 16             /* --allow-origin entries at most */
#define API_HOSTS_MAX 16               /* --allow-host entries at most */
#define API_KEY_MAX 256                /* --api-key / OSMOS_API_KEY max length */
#define API_CONNS_MAX 128              /* upper bound on tracked active connection FDs */

static inline size_t api_tree_budget(size_t body_max)
{
  const size_t eff = body_max ? body_max : API_BODY_MAX;
  return eff > API_BODY_MAX ? eff + (2u << 20) : API_TREE_MAX;
}

/* osmos.json's ignore_fields: unknown request fields named by the operator to be dropped unread instead of refused */
#define API_IGNORE_MAX 32
#define API_IGNORE_NAME 64
typedef struct ApiIgnore
{
  bool any; /* "*": every field osmos-api does not know */
  unsigned n;
  char name[API_IGNORE_MAX][API_IGNORE_NAME];
} ApiIgnore;

/* per-server dedup table for stderr ignored-field logging (replaces static function-local mutex/array) */
typedef struct ApiIgnoreLog
{
  pthread_mutex_t mu;
  char said[API_IGNORE_MAX][API_IGNORE_NAME];
  unsigned n_said;
} ApiIgnoreLog;

typedef enum
{
  METRIC_STOP = 0,
  METRIC_LENGTH,
  METRIC_CANCEL,
  METRIC_ERROR,
  METRIC_FINISH_COUNT
} MetricFinish;

typedef enum
{
  METRIC_VIA_HELD = 0,
  METRIC_VIA_ROLLBACK,
  METRIC_VIA_PROMPT_POINT,
  METRIC_VIA_USER_POINT,
  METRIC_VIA_SLOT,
  METRIC_VIA_NONE,
  METRIC_VIA_COUNT
} MetricVia;

/* a GEN's run: the tokens as they come, then its DONE (or ERR); its owner waits on cv */
typedef struct Run
{
  long long rid;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  int32_t *tok;
  size_t n, cap;
  bool done, local_oom, gen_sent, counted;
  MetricFinish counted_bucket;
  char finish[16]; /* stop / length / cancel; "error" with err */
  char err[OSMOS_ERR];
  unsigned prompt_n, prompt_done, reused;
  unsigned pp_held, pp_seq;
  char via[16]; /* prompt reuse source from PP (held, rollback, prompt-point, user-point, slot, none) */
  double prompt_ms, decode_ms;
  unsigned imgs; /* IMG answers received for this run */
  unsigned img_grid[3];
  struct Run *next;
} Run;

/* lifetime counters and active gauge for GET /metrics (under Engine.mu) */
typedef struct EngineMetrics
{
  uint64_t prompt_tokens_computed;
  uint64_t prompt_tokens_cached;
  uint64_t generation_tokens;
  double prompt_seconds;
  double decode_seconds;
  uint64_t requests[METRIC_FINISH_COUNT];
  uint64_t prompt_reuse[METRIC_VIA_COUNT];
  uint64_t loop_stuck;
  uint64_t running;
} EngineMetrics;

typedef struct EngineSnapshot
{
  EngineMetrics metrics;
  bool ready;
  bool dead;
  unsigned max_ctx;
  uint64_t kv_tokens;
} EngineSnapshot;

typedef struct Engine
{
  pid_t pid;
  int in_fd, out_fd;
  int wake_fd;         /* optional eventfd/pipe write-end signaled when reader sees engine exit (-1: none) */
  _Atomic bool quitting;
  pthread_mutex_t mu;  /* runs, state, and metrics */
  pthread_mutex_t wmu; /* child's stdin (separate so a full pipe never blocks reader) */
  Run *runs;
  long long next_rid;
  bool ready, dead;
  unsigned max_ctx;
  uint64_t kv_tokens;
  bool spec; /* drafter configured: GEN spec=1 */
  EngineMetrics metrics;
  pthread_t reader;
  bool reader_started;
} Engine;

bool engine_start(Engine *e, char *const argv[], bool spec, int wake_fd, char err[OSMOS_ERR]);

/* a run's sampling (GEN temp= top_p= top_k= min_p= seed=): temperature 0 greedy; top_k 0 every token; min_p 0 off */
typedef struct Sampling
{
  double temperature, top_p, min_p;
  unsigned long long seed;
  unsigned top_k;
} Sampling;

typedef struct GenImg
{
  unsigned at;
  uint64_t hash;
} GenImg;

Run *engine_run(Engine *e, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, bool no_cache,
                const Sampling *s, const GenThink *think, char err[OSMOS_ERR]);
Run *engine_open(Engine *e, char err[OSMOS_ERR]);
bool engine_image(Engine *e, Run *r, uint64_t hash, const char *path, unsigned grid[3], bool *server_err,
                  char err[OSMOS_ERR]);
void engine_gen(Engine *e, Run *r, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, bool no_cache,
                const Sampling *s, const GenThink *think, const GenImg *img, size_t k);
bool engine_stop(Engine *e, Run *r);
void engine_release(Engine *e, Run *r);
bool engine_ready(Engine *e, unsigned *max_ctx);
void engine_snapshot(Engine *e, EngineSnapshot *out);
void engine_mark_error(Engine *e, Run *r);
void engine_note_stuck(Engine *e);
bool engine_quit(Engine *e, int wait_s, const _Atomic int *stops);
void engine_destroy(Engine *e);

/* a connection's request: method, path, headers, body */
typedef struct Http
{
  int fd;
  size_t body_max;       /* 0 => API_BODY_MAX */
  char method[16];
  char path[256];
  char *body;
  size_t body_n;
  char origin[256];      /* Origin header value ("" if absent or invalid) */
  bool origin_invalid;   /* true when Origin header was present but empty or overlong (refused, never aliased to "?") */
  char host[256];              /* Host header value ("" if absent) */
  char auth[512];              /* Authorization header value ("" if absent or invalid) */
  bool auth_invalid;           /* duplicate, empty, or overlong Authorization header */
  char x_api_key[API_KEY_MAX]; /* x-api-key header value ("" if absent or invalid) */
  bool x_api_key_invalid;      /* duplicate, empty, or overlong x-api-key header */
  char req_headers[512]; /* validated Access-Control-Request-Headers for CORS preflight */
  char req_id[136];      /* validated client X-Request-Id or server-generated request id */
  char cors[640];        /* allowed origin's CORS response header lines */
  bool anthropic;        /* /v1/messages* route: emit Anthropic {"type":"error","error":{...}} envelope */
} Http;

typedef struct HttpHead
{
  char *buf;
  size_t len, body_off, content_len;
  bool has_length, chunked, cont, any_bytes, http10;
  double deadline;
} HttpHead;

int http_read_head(Http *h, HttpHead *rd, char err[OSMOS_ERR]);
int http_read_body(Http *h, HttpHead *rd, char err[OSMOS_ERR]);
void http_head_free(HttpHead *rd);
bool http_send(const Http *h, int status, const char *type, const char *body, size_t n);
bool http_send_h(const Http *h, int status, const char *type, const char *body, size_t n, const char *head);
bool http_send_head(const Http *h, int status, const char *type, size_t n, const char *head);
void http_send_buf(const Http *h, const char *type, JsonBuf *b, bool head_only);
bool http_preflight(const Http *h);
bool http_stream_open_raw_h(const Http *h, const char *head, const char *first, size_t n);
bool http_stream_raw(int fd, const char *data, size_t n);
bool http_stream_event(int fd, const char *data, size_t n);
bool http_stream_named_event(int fd, const char *event, const char *data, size_t n);
bool http_stream_comment(int fd);
bool http_stream_comment_text(int fd, const char *text);
void api_error_json(JsonBuf *b, int status, const char *message, const char *param, const char *code,
                    const JsonBuf *completion, const char *eos, const char *eos2);
void api_anthropic_error_json(JsonBuf *b, int status, const char *message);
bool http_error(const Http *h, int status, const char *message);
bool http_error_code(const Http *h, int status, const char *message, const char *param, const char *code);
bool http_error_head(const Http *h, int status, const char *message, const char *param, const char *code,
                     const char *head);
void http_linger(int fd, bool wait);

#define API_PROMPT_RING 16 /* recent multi-turn prompt hashes tracked for cross-request retry loops */

typedef struct PromptSeen
{
  uint64_t hash;
  size_t n;
  unsigned repeats;
  uint64_t seq;
} PromptSeen;

/* the server: single owned instance constructed in main() and passed to workers (no mutable globals) */
typedef struct Api
{
  Engine engine;
  Tokenizer *tok;
  DialectStore dialect_store;
  const Dialect *d;
  char model[128];
  char pack[64];
  char recur[64];
  unsigned recur_passes;
  bool recur_prompt_split;
  bool has_quant;
  QuantReport quant;
  int32_t eos;
  int32_t eos2;
  bool has_default_effort;   /* true when osmos.json sets a default thinking reasoning_effort */
  char reasoning_effort[16]; /* canonical level string (Qwen/Hy4/M5/Muse), or "" */
  int default_effort;        /* DeepSeek effort budget (1..100), or 0 */
  Json *default_effort_value; /* Inkling-2 effort value (owned), or NULL */
  unsigned parallel;
  size_t body_max;
  size_t tree_max;
  bool fill_orphans;
  bool preserve_thinking;
  bool preserve_set; /* true when osmos.json explicitly set preserve_thinking */
  double temperature, top_p, min_p;
  unsigned top_k;
  const char *allow[API_ORIGINS_MAX];
  int n_allow;
  const char *allow_hosts[API_HOSTS_MAX];
  int n_allow_hosts;
  uint32_t keepalive_ms;
  ApiIgnore ignore;
  ApiIgnoreLog ignore_log;
  ApiVision vision;
  char api_key[API_KEY_MAX]; /* empty = auth disabled */
  char boot_tag[16];         /* base-36 startup timestamp tag for unique call/completion IDs */
  _Atomic uint64_t next_req_id; /* monotonic request counter for X-Request-Id */
  long long started;
  /* network & active connection tracking (server.c) */
  bool loopback;
  int port_bound;
  char host_bound[64];
  int max_conns;
  int wake_rfd, wake_wfd; /* self-pipe for instant SIGTERM / engine-death wakeup */
  pthread_mutex_t conn_mu;
  pthread_cond_t conn_cv;
  int conns;
  int conn_fds[API_CONNS_MAX];
  uint64_t conns_rejected;
  /* prompt retry ring */
  pthread_mutex_t seen_mu;
  PromptSeen seen[API_PROMPT_RING];
  uint64_t seen_seq;
} Api;

void api_chat(Api *a, Http *h);
void api_anthropic_messages(Api *a, Http *h);
void api_anthropic_count_tokens(Api *a, Http *h);
void api_metrics(Api *a, Http *h, bool head_only);
void api_models_read(Api *a, const char *model, const char *engram, const char *overlay);
void api_models(Api *a, Http *h, bool head_only);
void api_model_one(Api *a, Http *h, const char *id, bool head_only);
