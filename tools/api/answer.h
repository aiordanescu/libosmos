#pragma once
#include "api.h"
#include "dialect.h"
#include "loop.h"
#include "osmos/text/tokenizer.h"

/* an answer as it streams (answer.c): the completion's text, how much of it went out, and in which field */
typedef enum Phase
{
  PHASE_REASONING, /* before </think> (thinking mode) */
  PHASE_CONTENT,
  PHASE_DONE, /* at a calls block or the EOS: nothing more streams; the parse at DONE says the rest */
} Phase;

typedef struct Answer
{
  int fd;
  const struct Http *http; /* its connection (the fd's): a response's headers its (an allowed origin's CORS) */
  uint32_t keepalive_ms;   /* a stream's keep-alive comment past this quiet (Api's) */
  bool stream;
  const char *model;
  const Dialect *d; /* the markers it is cut at */
  char id[48];
  long long created;
  JsonBuf text; /* every piece so far, special tokens' text included (chat_parse reads it through the EOS) */
  JsonBuf shape; /* text with the special tokens' text its plain pieces spell defused: its markers are read here */
  JsonBuf chunk_head; /* pre-formatted SSE chunk prefix ("data: {\"id\": ..., \"delta\": ") built once per stream */
  JsonBuf scratch;    /* reusable per-chunk SSE buffer (avoids per-token malloc/free) */
  size_t run;    /* where shape's run of plain pieces starts (past the last special token) */
  size_t sent;  /* text's bytes streamed or passed over */
  Phase phase;
  Phase cut;  /* the phase DONE was reached in (a flush sends what was held in its field) */
  bool begun; /* the phase has streamed text (until then a trimming dialect's whitespace is passed over) */
  bool boundary; /* a block-shaped dialect's: the next bytes a block's header (its field theirs to say) */
  bool gone; /* the client stopped reading or local OOM aborted the stream */
  bool oom;  /* local OOM caused gone (fail closed) */
  int64_t last_emit_ms; /* monotonic ms of stream open or last token/comment (keep-alive past keepalive_ms) */
  int64_t last_closed_ms; /* monotonic ms of last non-streaming disconnect probe */
  unsigned pp_seen; /* latest PP sequence emitted to the SSE stream */
  const Loop *loop; /* the request's loop signals: beside the answer's usage, its header */
  bool sampled;     /* the answer drawn - its seed in x-osmos-seed (sent again, the same answer) */
  unsigned long long seed;
} Answer;

bool answer_take(Answer *s, const Tokenizer *t, int32_t id);
bool answer_chunk(Answer *s, const char *delta_json, const char *finish, const char *extra);
void answer_advance(Answer *s);
void answer_flush(Answer *s);
void answer_free(Answer *s);
