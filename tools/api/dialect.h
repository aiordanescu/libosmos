/* a model family's chat as osmos-api speaks it (dialect.c): its request read into the template's inputs, the prompt
   rendered, a completion parsed, and the markers its stream is cut at - chosen once by the model's
   general.architecture */
#pragma once

#include "osmos/text/chat_hy4.h"
#include "osmos/text/tokenizer.h"
#include "request.h"

#define DIALECT_REFUSED_MAX 36 /* the most refused texts a dialect names (headroom above Mistral-5's 26 / MC5's 23) */
#define API_THINK_SEQ_MAX 16   /* matches GEN_THINK_SEQ_MAX in osmos/serve/gen.h */

typedef enum ThinkForceKind
{
  THINK_FORCE_TIGHT = 0, /* prompt-opened: force single think_end token (DS4, Qwen4, Hy4, LFM3) */
  THINK_FORCE_NL2,       /* prompt-opened: force </think>\n\n (Qwen3.8, MiniCPM5) */
  THINK_FORCE_M5,        /* [THINK] ... [/THINK] */
  THINK_FORCE_INK2,      /* <|message_model|><|content_thinking|> ... <|end_message|> */
  THINK_FORCE_MUSE,      /*  to=self<|message|> ... <|eom|> */
} ThinkForceKind;

typedef struct GenThink
{
  uint32_t budget; /* 0: disabled */
  int32_t close;
  int32_t ban; /* -1: none */
  int32_t open[API_THINK_SEQ_MAX];
  int32_t force[API_THINK_SEQ_MAX];
  int32_t force2[API_THINK_SEQ_MAX];
  uint8_t n_open, n_force, n_force2;
  bool multi;
} GenThink;

/* the field a block-shaped dialect's next block streams into (its header hook's) */
typedef enum DialectField
{
  DIALECT_REASONING,
  DIALECT_CONTENT,
  DIALECT_DONE, /* a call, the end of turn, or a block the stream stops at: the parse at DONE says the rest */
} DialectField;

typedef struct Dialect
{
  const char *arch;       /* general.architecture */
  const char *eos;        /* the end of turn's token text (osmos-serve's --eos) */
  const char *eos2;       /* optional alternate end-of-turn token text (Muse's <|end_of_text|>), or NULL */
  const char *think_end;  /* the reasoning's end */
  const char *calls_open; /* a tool calls block's start, as the parse cuts the content there */
  bool trims;             /* its parse trims the reasoning and the content: their streams start past whitespace */
  const char *const *refused; /* special tokens' text its parse refuses in a completion: never streamed */
  bool (*read)(const struct Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
  bool (*render)(const struct Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR]);
  bool (*parse)(const struct Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                char err[OSMOS_ERR]); /* markers read from shape (the said special tokens' text defused) */
  /* the template drops this prompt's latest reasoning when a user message follows (a point kept before it: mark=) */
  bool (*drops)(const Request *r);
  const char *answer_after; /* osmos-serve's --answer-after (no end while the answer past it is blank), or NULL */
  /* a block-shaped turn (Inkling's): each block's header says its field - header at a boundary returns the header's
     length and its field, or -1 while more bytes could change it; block_end ends a block (the next a boundary);
     loose reads a completion out of the format (cut by max_tokens). NULL: the reasoning to think_end, the content
     to calls_open */
  long (*header)(const char *p, size_t n, DialectField *field);
  const char *block_end;
  void (*loose)(const struct Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out);
  bool (*msg_order)(const Json *messages, size_t *order, char err[OSMOS_ERR]); /* NULL: original message order */
  bool preserves;    /* its template's preserve_thinking default: osmos.json's preserve_thinking unset, this */
  bool has_preserve; /* true when the template supports chat_template_kwargs.preserve_thinking */
  bool has_format;   /* true when the template supports response_format (DeepSeek only; others refuse non-text once) */
  const char *image_pad; /* its image placeholder token's text, or NULL: no images */
  const char *off_effort; /* dialect-specific off effort alias besides "none" ("off", "no_think", or NULL) */
  const HchatTokens *hy4; /* per-instance Hy4 template tokens (owned by DialectStore; NULL for static dialects) */
  ThinkForceKind think_kind; /* dialect's thinking-budget open/close/force token strategy */
  const char *think_start;   /* prompt-opened reasoning start token (for pre-closed continuation detection), or NULL */
} Dialect;

/* caller-owned storage for template-derived dialects (Hy4-flash): eliminates process-global mutable dialect state */
typedef struct DialectStore
{
  Dialect custom;
  HchatTokens hy4_t;
  const char *hy4_refused[HCHAT_REFUSED + 1];
} DialectStore;

/* resolve the dialect for (arch, pre, tmpl), populating store if template-derived (Hy4-flash); NULL if unsupported
   or if the dialect exceeds DIALECT_REFUSED_MAX */
const Dialect *dialect_resolve(const char *arch, const char *pre, const char *tmpl, DialectStore *store);
/* convenience wrapper for static (non-Hy4) dialects (returns NULL for hy_v4_flash without a DialectStore) */
const Dialect *dialect_of(const char *arch, const char *pre, const char *tmpl);
/* resolve per-request thinking budget token IDs for osmos-serve's GEN line (no-op with budget=0 when unset) */
bool dialect_think_budget(const Dialect *d, const Tokenizer *tok, const Request *r, GenThink *out, char err[OSMOS_ERR]);
/* for prompt-opened dialects (n_open == 0): true iff rendered prompt ids end inside an unclosed think_start block */
bool dialect_prompt_opened_think(const Dialect *d, const Tokenizer *tok, const int32_t *ids, size_t n);

/* family request readers (request_ds.c, request_family.c) */
bool request_ds(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_qwen(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_qwen4(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_ink2(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_lfm3(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_hy4(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_mc5(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_m5(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_cascade(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
bool request_muse(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR]);
