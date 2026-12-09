#pragma once
#include <stdbool.h>
#include <string.h>

#include "api.h"
#include "loop.h"

/* exact match of a JSON string/key (length-checked so embedded NUL never aliases a shorter literal) */
static inline bool json_eq(const char *s, size_t len, const char *lit)
{
  const size_t n = strlen(lit);
  return s && len == n && !memcmp(s, lit, n);
}

struct Dialect;

/* a chat request as the model family's template takes it (request.c, then the dialect's reader) */
typedef struct Request
{
  Json *messages; /* the template's messages (owned) */
  Json *tools;    /* OpenAI function tools apart from them (owned; NULL: none, or the template's own place) */
  const Json *branch; /* the messages the template's choices read (NULL: messages) - the text's, for the shape's render */
  ChatMode mode;
  int effort;          /* DeepSeek's reasoning budget */
  char level[16];      /* Qwen's reasoning effort as asked ("": the template's default) */
  bool preserve;       /* Qwen's preserve_thinking (its default: true); Hy4's preserved_thinking where given */
  bool preserve_given; /* Hy4's: preserved_thinking given (else its template's default: on with tools) */
  bool preserve_default; /* the pack's preserve_thinking (LFM3's reader: a request's unset, this) */
  Json *effort_value;  /* Inkling's reasoning effort as asked - a name or a number (owned; NULL: the template's 0.9) */
  unsigned max_tokens; /* 0: as many as the context leaves */
  double temperature, top_p; /* as asked, else the pack's (temperature 0 greedy) */
  unsigned top_k;            /* as asked (0 or -1 every token), else the pack's */
  unsigned long long seed;   /* as asked, else drawn (sampled: returned in x-osmos-seed) */
  bool sampled;              /* temperature above 0 */
  bool stream, usage;
  Loop loop; /* the history's loop signals (loop.h): reported beside the answer */
} Request;

/* ignore: osmos.json's ignore_fields (api.h), the unknown fields dropped unread (NULL: every unknown one refused) */
bool request_read(const Json *body, const struct Dialect *d, bool fill_orphans, bool preserve_default,
                  double temperature, double top_p, unsigned top_k, const struct ApiIgnore *ignore, Request *r,
                  char err[OSMOS_ERR]);
void request_free(Request *r);
bool request_field_known(const char *name);

/* shared by the readers: the effort asked (reasoning_effort, else chat_template_kwargs'), a failure, the tools as
   OpenAI function tools (each in its {"type": "function", "function"} wrapper; NULL: none) */
const Json *request_effort(const Json *body);
bool request_tools(const Json *body, Json **out, char err[OSMOS_ERR]);
bool request_format(const Json *body, JsonBuf *out, char err[OSMOS_ERR]);
/* direct owned deep clone of a Json tree within *rem bytes (NULL on OOM or budget exhaustion; *oom_budget set true on
   budget exhaustion, false on OOM) - avoids serialize+reparse round-trips while keeping strict single ownership */
Json *json_clone_within(const Json *j, size_t *rem, bool *budget_hit);
Json *json_new_string(const char *s, size_t len, size_t *rem, bool *budget_hit);
Json *json_new_container(JsonType type, size_t n, size_t *rem, bool *budget_hit);
char *json_dup_key(const char *s, size_t len, size_t *rem, bool *budget_hit);
/* the messages as Qwen's and Inkling's templates take them (request_messages.c): `reasoning` as reasoning_content,
   a call's arguments given as a JSON string parsed into an object - *out owned, NULL with why on a refusal */
bool request_messages(const Json *msgs, Json **out, char err[OSMOS_ERR]);
