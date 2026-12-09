/* osmos-api's shared shapes: the engine (osmos-serve, its child, over the protocol), a request's run on it, a
   connection's HTTP. design: DESIGN.md, "osmos-api" */
#pragma once

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "osmos/model/quant_report.h"
#include "osmos/text/chat.h"
#include "osmos/text/json.h"
#include "osmos/text/tokenizer.h"
#include "image.h"

#define API_LINGER_MS 2000 /* a refused request's bytes drained this long at most (http_linger) */
#define API_BODY_MAX (8u << 20) /* a request's body: twice the largest real one - 1M tokens (API_CTX_MAX) x ~3 bytes a
                                   token x 1.2 for escaping (DESIGN.md, "phase 5, the design") */
#define API_TREE_MAX (4 * API_BODY_MAX) /* a body's tree, or a call's arguments' parsed (one at a time, each freed):
                                           past any real shape's; a body of tiny values past it refused */
#define API_HEAD_MAX (64u << 10) /* its request line and headers */
/* a request whole within a deadline from its first byte (a slow sender never holds a connection): API_REQUEST_S (s)
   for its headers, API_BODY_S_MB (s) a MB of its body past them - a slow tunnel's 1 MB/s; past it 408, the connection
   closed */
#define API_REQUEST_S 10
#define API_ORIGINS_MAX 16 /* --allow-origin's at most */

/* osmos.json's ignore_fields: request fields osmos-api does not know, named by the operator to be dropped unread
   instead of refused (a client or a gateway that always sends its own, e.g. LiteLLM's max_thinking_tokens); "*" any
   field osmos-api does not know. a field osmos-api knows keeps its meaning and its refusals (stop, n, penalties) */
#define API_IGNORE_MAX 32
#define API_IGNORE_NAME 64
typedef struct ApiIgnore
{
  bool any;  /* "*": every field osmos-api does not know */
  unsigned n;
  char name[API_IGNORE_MAX][API_IGNORE_NAME];
} ApiIgnore;
#define API_BODY_S_MB 1

/* a GEN's run: the tokens as they come, then its DONE (or ERR); its owner waits on cv */
typedef struct Run
{
  long long rid;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  int32_t *tok;
  size_t n, cap;
  bool done, local_oom;
  char finish[16];     /* stop / length / cancel; "error" with err */
  char err[OSMOS_ERR];
  unsigned prompt_n, prompt_done, reused;
  unsigned pp_held, pp_seq;
  char via[16]; /* prompt reuse source from PP (held, rollback, prompt-point, user-point, slot, none) */
  double prompt_ms, decode_ms;
  unsigned imgs;          /* IMG answers it has had (engine_image's: each its grid in img_grid) */
  unsigned img_grid[3];
  struct Run *next;
} Run;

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

typedef struct Engine
{
  pid_t pid;
  int in_fd, out_fd;
  pthread_mutex_t mu;  /* the runs and metrics (the reader holds it a line through: a run is not freed under it) */
  pthread_mutex_t wmu; /* the child's stdin (apart: a write blocked on a full pipe never holds the reader up) */
  pthread_cond_t ready_cv;
  Run *runs;
  long long next_rid;
  bool ready, dead;
  unsigned max_ctx, kv_tokens;
  bool spec;          /* a drafter: GEN spec=1 */
  EngineMetrics metrics;
  pthread_t reader;
  bool reader_started;
} Engine;

bool engine_start(Engine *e, char *const argv[], bool spec, char err[OSMOS_ERR]);
/* a run's sampling (GEN temp= top_p= top_k= seed=): temperature 0 greedy, the keys not written; top_k 0 every token */
typedef struct Sampling
{
  double temperature, top_p;
  unsigned long long seed;
  unsigned top_k;
} Sampling;
Run *engine_run(Engine *e, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, const Sampling *s,
                char err[OSMOS_ERR]);
/* a run in parts (images first): engine_open its rid; engine_image an IMG for it (its grid answered, or the run ended
   with why: false); engine_gen its GEN, each image's rows at at[i] (img=) */
typedef struct GenImg
{
  unsigned at;
  uint64_t hash;
} GenImg;
Run *engine_open(Engine *e, char err[OSMOS_ERR]);
bool engine_image(Engine *e, Run *r, uint64_t hash, const char *path, unsigned grid[3], char err[OSMOS_ERR]);
void engine_gen(Engine *e, Run *r, const int32_t *ids, size_t n, unsigned max_new, unsigned mark, const Sampling *s,
                const GenImg *img, size_t k);
void engine_stop(Engine *e, Run *r);
void engine_release(Engine *e, Run *r);
bool engine_ready(Engine *e, unsigned *max_ctx);
unsigned engine_kv_tokens(Engine *e);
void engine_metrics(Engine *e, EngineMetrics *out);
void engine_note_stuck(Engine *e);
bool engine_quit(Engine *e, int wait_s);
void engine_destroy(Engine *e);

/* a connection's request: its method, path, body */
typedef struct Http
{
  int fd;
  char method[8];
  char path[256];
  char *body;
  size_t body_n;
  char origin[256];      /* the Origin header's value ("" none: a local client's; one past it refused - a browser's) */
  char host[256];        /* the Host header's value ("" none) */
  char req_headers[512]; /* validated Access-Control-Request-Headers for CORS preflight */
  char cors[512];        /* an allowed origin's (--allow-origin) CORS header lines, every response's: "" none */
} Http;

typedef struct HttpHead
{
  char *buf;
  size_t len, body_off, content_len;
  bool chunked, cont, any_bytes;
  double deadline;
} HttpHead;

int http_read_head(Http *h, HttpHead *rd, char err[OSMOS_ERR]);
int http_read_body(Http *h, HttpHead *rd, char err[OSMOS_ERR]);
void http_head_free(HttpHead *rd);
bool http_send(const Http *h, int status, const char *type, const char *body, size_t n);
bool http_send_h(const Http *h, int status, const char *type, const char *body, size_t n, const char *head);
bool http_send_head(const Http *h, int status, const char *type, size_t n, const char *head);
/* a CORS preflight's answer (OPTIONS from an allowed origin): 204, the methods and headers a page may send */
bool http_preflight(const Http *h);
bool http_stream_open_h(const Http *h, const char *head);
bool http_stream_raw(int fd, const char *data, size_t n);
bool http_stream_event(int fd, const char *data, size_t n);
/* an SSE comment (": keep-alive"), every client's to pass over: a long prompt's read not silent */
bool http_stream_comment(int fd);
bool http_stream_comment_text(int fd, const char *text);
bool http_error(const Http *h, int status, const char *message);
bool http_error_code(const Http *h, int status, const char *message, const char *param, const char *code);
/* the same with header lines of its own ("Name: value\r\n" each, or NULL): a 503's Retry-After */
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

/* the server: what a request needs */
typedef struct Api
{
  Engine engine;
  Tokenizer *tok;
  const struct Dialect *d; /* the model family's chat */
  char model[128];
  char pack[64];      /* osmos.json's pack (GET /v1/models: osmos.pack) */
  char recur[64];     /* osmos.json's recur: the adapter's name, its path's last part ("": none) - GET /v1/models'
                         osmos.recur, /metrics' osmos_recur_info */
  unsigned recur_passes;
  bool recur_prompt_split; /* its mode: Prompt-Split, else Uniform (every row bridged) */
  bool has_quant;     /* quant read: its headers all there (else the fields left out, the engine the gate) */
  QuantReport quant;  /* the served weights as stored (GET /v1/models: quantization, osmos.bpw, osmos.engram) */
  int32_t eos;
  bool fill_orphans; /* the pack's fill_orphans: a request's osmos.fill_orphans unset, this */
  bool preserve_thinking; /* the pack's preserve_thinking, else its template's: a request's unset, this (LFM3's
                             and Qwen4's readers) */
  double temperature, top_p; /* the pack's sampling: a request's unset, these (temperature 0 greedy) */
  unsigned top_k;            /* likewise (0 every token) */
  const char *allow[API_ORIGINS_MAX]; /* --allow-origin's: browsers' origins taken (CORS), any other refused */
  uint32_t keepalive_ms; /* a stream's keep-alive comment past this quiet (--keepalive-ms) */
  int n_allow;
  ApiIgnore ignore; /* osmos.json's ignore_fields: unknown request fields dropped unread, not refused */
  ApiVision vision; /* images taken (osmos.json's vision), their caps and placeholder */
  long long started;
  pthread_mutex_t seen_mu;
  PromptSeen seen[API_PROMPT_RING];
  uint64_t seen_seq;
} Api;

void api_chat(Api *a, Http *h);
void api_metrics(Api *a, Http *h);
void api_models_read(Api *a, const char *model, const char *engram, const char *overlay);
void api_models(Api *a, Http *h);
