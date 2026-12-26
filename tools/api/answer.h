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

typedef struct AnswerMarks
{
  const char *marks[3 + DIALECT_REFUSED_MAX];
  size_t mlen[3 + DIALECT_REFUSED_MAX];
  int nm;
  int refused_from; /* index where refused special-token marks begin (2, or 3 when Dialect.eos2 is set) */
  size_t max_mlen;
  uint64_t lead_bits[4]; /* 256-bit first-byte mask of active markers */
  int single_lead;       /* >= 0 if all markers share one lead byte, else -1 */
  Phase built_for;
  bool ready;
} AnswerMarks;

typedef struct Answer
{
  int fd;
  const struct Http *http; /* connection (fd + allowed origin CORS headers) */
  uint32_t keepalive_ms;   /* SSE keep-alive comment interval when no bytes have been emitted */
  bool stream;
  bool include_usage; /* stream_options.include_usage: null on content/finish chunks, final choices:[] usage chunk */
  const char *model;
  const Dialect *d; /* markers where streaming switches phase or stops */
  char id[48];
  long long created;
  JsonBuf text;       /* every piece so far, special tokens' text included (parse reads through EOS) */
  JsonBuf shape;      /* lazy COW copy of text when plain-piece special tokens are defused (NULL => text) */
  JsonBuf chunk_head; /* pre-formatted SSE chunk prefix built once per stream */
  JsonBuf scratch;    /* reusable per-chunk SSE buffer */
  uint16_t *tok_lens; /* decoded byte length of each generated token (avoids re-decoding for reasoning_tokens) */
  size_t tok_n, tok_cap;
  AnswerMarks mc;     /* cached marker table & first-byte filter per (Dialect, Phase) */
  size_t run;         /* where shape's run of plain pieces starts (past the last special token) */
  size_t sent;        /* bytes of text streamed or passed over */
  size_t scanned;     /* marker-scan cursor in shape (>= sent; avoids O(T^2) rescanning of held whitespace) */
  bool held_ws;       /* the bytes held at the last scan (sent .. scanned) all whitespace - none a marker's prefix */
  size_t reasoning_tokens; /* generated tokens emitted in PHASE_REASONING (for completion_tokens_details) */
  Phase phase;
  Phase cut;       /* phase DONE was reached in (a flush sends held bytes in this field) */
  bool begun;      /* phase has streamed text (until then a trimming dialect skips leading whitespace) */
  bool boundary;   /* block-shaped dialect: next bytes are a block header */
  bool opened;     /* HTTP 200 SSE response headers have been written to fd */
  bool wrote_any;  /* set whenever bytes are written to fd (used by reply_more for keep-alive timer) */
  bool gone;       /* client closed connection or local OOM aborted the stream */
  bool oom;        /* local OOM caused gone (fail closed) */
  int64_t last_emit_ms;   /* monotonic ms of stream open or last bytes flushed to fd */
  int64_t last_closed_ms; /* monotonic ms of last disconnect probe */
  unsigned pp_seen;       /* latest PP sequence emitted to the SSE stream */
  const Loop *loop;       /* request's loop signals */
  bool sampled;
  unsigned long long seed;
  unsigned reused; /* latest PP reused count captured from Run under r->mu */
  bool has_pp;     /* true once at least one PP line has been observed for this Run */
  void (*on_delta)(struct Answer *s, Phase phase, const char *p, size_t n); /* NULL: OpenAI SSE chunk */
  bool (*on_ping)(struct Answer *s);                                        /* NULL: OpenAI ": keep-alive\n\n" */
  void *proto_ctx; /* optional protocol-specific streaming context (e.g. AnthropicStream) */
} Answer;

static inline const char *answer_shape_ptr(const Answer *s)
{
  return s->shape.p ? s->shape.p : (s->text.p ? s->text.p : "");
}

bool answer_take(Answer *s, const Tokenizer *t, int32_t id);
bool answer_open_stream(Answer *s, const char *head);
bool answer_chunk(Answer *s, const char *delta_json, const char *finish, const char *extra);
bool answer_usage_chunk(Answer *s, const char *extra);
void answer_advance(Answer *s);
void answer_flush(Answer *s);
void answer_free(Answer *s);
