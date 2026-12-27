#pragma once
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "loop.h"
#include "osmos/err.h"
#include "osmos/text/chat.h"
#include "osmos/text/json.h"

/* exact match of a JSON string/key (length-checked so embedded NUL never aliases a shorter literal) */
static inline bool json_eq(const char *s, size_t len, const char *lit)
{
  const size_t n = strlen(lit);
  return s && len == n && !memcmp(s, lit, n);
}

static inline bool json_has_nul(const Json *v) { return v && v->type == JSON_STRING && memchr(v->s, '\0', v->len) != NULL; }

static inline bool json_num_f64(const Json *v, double *out)
{
  if (!v || (v->type != JSON_INT && v->type != JSON_FLOAT))
    return false;
  const double x = v->type == JSON_INT ? strtod(v->s, NULL) : v->f;
  if (!isfinite(x))
    return false;
  *out = x;
  return true;
}

static inline bool json_num_i64(const Json *v, long long lo, long long hi, long long *out)
{
  if (!v || v->type != JSON_INT || !v->s || !v->len)
    return false;
  errno = 0;
  char *end = NULL;
  const long long x = strtoll(v->s, &end, 10);
  if (errno || end != v->s + v->len || x < lo || x > hi)
    return false;
  *out = x;
  return true;
}

struct Dialect;
struct ApiIgnore;
struct ApiIgnoreLog;

/* a chat request as the model family's template takes it (request.c, then the dialect's reader) */
typedef struct Request
{
  Json *messages; /* the template's messages (owned) */
  Json *tools;    /* OpenAI function tools apart from them (owned; NULL: none, or the template's own place) */
  const Json *branch;       /* the messages the template's choices read (NULL: messages) - the text's, for shape render */
  const Json *branch_tools; /* the tools the template's choices read (NULL: tools) - the text's, for shape render */
  const Json *branch_response_format; /* un-defused response_format guide for shape render (NULL: response_format) */
  ChatMode mode;
  bool reasoning_ignored; /* osmos.json's ignore_fields names reasoning: its effort is not read */
  bool effort_given;      /* true when the request itself passed a non-null reasoning_effort */
  int effort;             /* DeepSeek's reasoning budget */
  char level[16];         /* Qwen/Hy4's reasoning effort as asked ("": the template's default) */
  bool preserve;          /* preserve_thinking / preserved_thinking resolved value */
  bool preserve_given;    /* true when request or osmos.json explicitly set preserve_thinking / preserved_thinking */
  bool preserve_default;  /* the pack's preserve_thinking (else template default) */
  bool preserve_set;      /* true when osmos.json explicitly set preserve_thinking (honored by Hy4 too) */
  Json *effort_value;     /* Inkling's reasoning effort as asked - a name or a number (owned; NULL: template default) */
  Json *response_format;  /* Muse-Glimmer's response_format schema wrapper (owned; NULL: none) */
  unsigned max_tokens;    /* 0: as many as the context leaves */
  unsigned reasoning_budget_tokens; /* hard cap on reasoning tokens before forcing close (0: unlimited) */
  double temperature, top_p, min_p; /* as asked, else the pack's (temperature 0 greedy; min_p 0 off) */
  unsigned top_k;                   /* as asked (0 or -1 every token), else the pack's */
  unsigned long long seed;   /* as asked, else drawn (sampled: returned in x-osmos-seed) */
  bool sampled;              /* temperature above 0 */
  bool stream, usage, no_cache;
  size_t tree_budget; /* JSON tree memory budget for this request (default API_TREE_MAX) */
  Loop loop;          /* the history's loop signals (loop.h): reported beside the answer */
} Request;

/* ignore: osmos.json's ignore_fields (api.h), the unknown fields dropped unread (NULL: every unknown one refused);
   ig_log: optional per-server dedup log for ignored fields (NULL: log without dedup or silent in unit tests) */
bool request_read_with(const Json *body, const struct Dialect *d, bool fill_orphans, bool preserve_default,
                       bool preserve_set, double temperature, double top_p, unsigned top_k, double min_p,
                       size_t tree_budget, const struct ApiIgnore *ignore, struct ApiIgnoreLog *ig_log, Request *r,
                       char err[OSMOS_ERR]);
bool request_read(const Json *body, const struct Dialect *d, bool fill_orphans, bool preserve_default,
                  double temperature, double top_p, unsigned top_k, const struct ApiIgnore *ignore, Request *r,
                  char err[OSMOS_ERR]);
void request_free(Request *r);
bool request_field_known(const char *name);
bool request_field_passive(const char *name); /* known, yet ignore_fields may name it */

/* shared by the readers: the effort asked (reasoning_effort, else chat_template_kwargs', else reasoning's), the tools as OpenAI
   function tools (each in its {"type": "function", "function"} wrapper; NULL: none), and response_format schema */
const Json *request_effort(const Json *body, const Request *r);
bool request_tools(const Json *body, size_t budget, Json **out, char err[OSMOS_ERR]);
bool request_format(const Json *body, JsonBuf *out, char err[OSMOS_ERR]);

/* direct owned deep clone of a Json tree within *rem bytes (NULL on OOM or budget exhaustion; *budget_hit set true on
   budget exhaustion, false on OOM) - avoids serialize+reparse round-trips while keeping strict single ownership */
Json *json_clone_within(const Json *j, size_t *rem, bool *budget_hit);
Json *json_new_string(const char *s, size_t len, size_t *rem, bool *budget_hit);
Json *json_new_container(JsonType type, size_t n, size_t *rem, bool *budget_hit);
char *json_dup_key(const char *s, size_t len, size_t *rem, bool *budget_hit);
bool json_obj_put(Json *o, const char *k, size_t kl, Json *v, size_t *rem, bool *budget_hit);
bool json_obj_append_str(Json *o, const char *k, size_t kl, const char *v, size_t vl);
void json_msg_reasoning_flags(const Json *m, bool *has_rc, bool *drop_rc);

typedef struct JsonMsgClone
{
  bool ensure_role;
  bool skip_tools;
  bool skip_rf;
  Json **attach_tools;
  Json **attach_rf;
  /* returns true if key was handled (storing cloned value or NULL on failure into *val_out) */
  bool (*on_field)(const char *k, size_t kl, const Json *v, Json **val_out, size_t *rem, bool *budget_hit, char *err);
} JsonMsgClone;

Json *json_clone_message(const Json *m, const JsonMsgClone *opt, size_t *rem, bool *budget_hit, char *err);

/* the messages as Qwen/Inkling/LFM3/Hy4/MiniCPM5 templates take them (request_messages.c): `reasoning` as
   reasoning_content, a call's arguments given as a JSON string parsed into an object - *out owned, NULL on refusal */
bool request_messages(const Json *msgs, size_t budget, Json **out, char err[OSMOS_ERR]);
