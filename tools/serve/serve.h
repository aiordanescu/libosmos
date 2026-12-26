/* osmos-serve's shared shapes: the server (the engine, its drafter and slots), a conversation (a sequence and the
   tokens it holds), image rows and a GEN's fields. one conversation or --parallel N over the same loop (multi.c) */
#pragma once

#include <limits.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/run/engine.h"
#include "osmos/serve/gen.h"
#include "osmos/serve/slots.h"
#include "osmos/text/answer.h"

#define SERVE_MAX_EOS 16
#define SERVE_PATH_CAP PATH_MAX
#define SERVE_GIB ((double)(1ull << 30))
#define SERVE_READ_POINT 16384u /* tokens between a long read's points: what a cancel reads again, and a step at most */
#define SERVE_IMG_BYTES_MAX (2048ull << 20) /* staged IMG rows at most, all clients: 19 of Muse's largest (4096 x 6656 F32) */

static inline uint64_t serve_gib_to_bytes(double gib)
{
  const double b = gib * SERVE_GIB;
  return b >= (double)UINT64_MAX ? UINT64_MAX : (uint64_t)b;
}

typedef struct Ids
{
  int32_t *v;
  uint32_t n, cap;
} Ids;

/* immutable refcounted float row buffer shared across vision cache hits and duplicate images in one GEN */
typedef struct ServeRows
{
  _Atomic uint32_t refs;
  float *data;
} ServeRows;

ServeRows *serve_rows_wrap(float *data);
ServeRows *serve_rows_get(ServeRows *r);
void serve_rows_put(void *p);

/* where an IMG's rows come from (the encoder seam: images.c's rows directory or vision.c's native encoder) */
typedef struct ImageSource
{
  void *ctx;
  bool (*encode)(void *ctx, const char *path, uint64_t hash, uint32_t embd, OsmosImage *im, ServeRows **rows,
                 char err[OSMOS_ERR]);
  void (*destroy)(void *ctx);
} ImageSource;

/* an image given (IMG) and not yet taken by its request's GEN */
typedef struct Given
{
  long long rid; /* its request's (-1: an unframed engine's one) */
  uint64_t hash;
  uint64_t seq;  /* monotonic arrival order for orphan eviction */
  size_t bytes;  /* rows * embd * sizeof(float) */
  OsmosImage im;
  ServeRows *rows;
} Given;

typedef struct Images
{
  ImageSource src; /* NULL encode: no images taken */
  Given *v;
  uint32_t n, cap, cap_max; /* cap_max: the given at most - GEN_IMAGES_MAX a lane */
  size_t bytes, bytes_max;  /* live staged row bytes and cap (0: SERVE_IMG_BYTES_MAX) */
  uint64_t seq;
} Images;

bool images_rows_dir(ImageSource *src, const char *dir, char err[OSMOS_ERR]);
/* tokens: an image's merged patches at most; 0 in is the projector's own default, told back */
bool images_encoder(ImageSource *src, const char *mmproj, uint32_t *tokens, uint64_t ram_kept, uint32_t embd,
                    uint64_t *reserved, char err[OSMOS_ERR]);
bool images_give(Images *s, long long rid, uint64_t hash, const char *path, uint32_t embd, OsmosImage *im,
                 char err[OSMOS_ERR]);
bool images_take(Images *s, long long rid, Gen *g, char err[OSMOS_ERR]);
void images_drop(Images *s, long long rid);
void images_drop_all(Images *s);
void images_destroy(Images *s);

typedef struct Server
{
  Osmos *e;        /* the model's engine: its drafter when osmos_block is not 0 */
  Slots *slots;         /* or NULL (--no-slots / --no-cache-prompt) */
  bool slot_shared;     /* opt-in (--slot-shared): checkpoint prefixes shared across conversations */
  bool no_cache_prompt; /* --no-cache-prompt: disable in-lane and slot prompt prefix reuse */
  uint32_t max_tokens, max_ctx;
  uint32_t vocab;          /* vocabulary size (OsmosFacts' vocab; 0 when unknown in unit tests) */
  uint32_t round_tokens;   /* a decode step's most tokens: osmos_round_tokens after build */
  uint32_t read_batch_cap; /* max tokens in a multi-lane batched prefill when drafting (0: none) */
  bool whole;              /* every routed expert resident in GPU memory (osmos_whole) */
  bool discrete;           /* the GPU has its own VRAM (osmos_discrete); false: a unified APU */
  float resident_frac;   /* expert cache pool room / live expert bytes (0..1; 1.0 when whole) */
  uint32_t window;       /* a drafter seed's window: the positions it reads back from a prompt's end */
  uint32_t draft_max;    /* a lane's most drafts a round (--draft-max; 0: its drafter's block) */
  float draft_cum;       /* cumulative draft confidence floor (--draft-cum; 0: engine default) */
  uint32_t kv_pages;       /* cached immutable total KV pages (0: non-pooled) */
  uint32_t kv_page_tokens; /* cached immutable tokens per KV page */
  uint64_t ram_kept;       /* the system's RAM kept free (--fill; FIT_RAM_FREE by default) */
  uint64_t vision_reserve; /* lazy --vision GPU/pinned bytes reserved in sizing & slots until first image */
  char fit_hint[SERVE_PATH_CAP]; /* cached auto-fit hint file path ("": none) */
  int32_t eos[SERVE_MAX_EOS];
  int n_eos;
  AnswerRule answer; /* --answer-after's: no end before a turn's answer has begun (blank NULL: off) */
  Images img;        /* images given, their source (--vision or --vision-rows) */
  uint32_t embd;     /* an image row's width (OsmosFacts' embd) */
} Server;

typedef struct Point
{
  void *buf;
  uint64_t bytes, cap;
  uint32_t n;
} Point;

typedef struct Conv
{
  OsmosSeq *s;
  Ids held;            /* the tokens the sequence holds: oseq_position(s) of them */
  uint32_t share;      /* where this prompt leaves the conversation it shares most with: the read stops there
                          and the start is kept as one more (0: nowhere) */
  uint32_t prompt_len; /* held tokens computed with prompt math (held.n > prompt_len means decoded tokens appended) */
  bool no_cache;       /* current/last request ran with cache=0: never reused or saved to Slots */
  const char *via;     /* held, rollback, prompt-point, user-point, slot, none */
  Point prompt;        /* last prompt's point, one token short of its end */
  Point user;          /* last user turn's point (GEN mark=, osmos-api's) */
  Point read;          /* the furthest point on the way through a long prompt: where a cancelled read goes on from */
  uint32_t read_every; /* tokens between those (0: none - a family that does not read apart keeps its position) */
  OsmosSeq **read_seqs;
  uint32_t read_seqs_cap;
  int32_t *read_toks;
  uint32_t read_toks_cap;
  OsmosSpan *read_spans;
  uint32_t read_spans_cap;
  char err[OSMOS_ERR];
} Conv;

/* proto.c */
double now_ms(void);
void out(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void out_q(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
bool out_flush(void);
bool ids_push(Ids *a, int32_t x);
bool ids_push_n(Ids *a, const int32_t *src, uint32_t k);
bool server_eos(const Server *sv, int32_t t);
bool server_answer(Server *sv, const OsmosSampling *samp, const Ids *held, const int32_t *extra, uint32_t n,
                   uint32_t row, int32_t *pick, char err[OSMOS_ERR]);
bool server_spec(const Server *sv, const Gen *g);

/* conv.c / conv_read.c */
bool conv_create(Conv *c, const Server *sv);
void conv_destroy(Conv *c);
bool conv_restart(Conv *c, const Server *sv);
bool conv_cancel_read(Conv *c, const Server *sv);
bool conv_failed(Conv *c, const Server *sv, char fatal_why[OSMOS_ERR]);
void conv_set_aside(Conv *c, const Server *sv);
void conv_keep_start(Conv *c, const Server *sv);
void conv_share_with(Conv *c, const Server *sv, const int32_t *q, uint32_t m, const int32_t *p, uint32_t n);
void conv_take_point(Conv *c, Point *pt, const char *what);
void conv_take_point_back(Conv *c, Point *pt, uint32_t back, const char *what);
uint32_t conv_reach(const Conv *c, const Server *sv, const int32_t *p, uint32_t n);
/* whether a rollback to its first k tokens takes prompt tokens with it, more than a drafted round's: another
   conversation's or an edit's, not its last prompt again */
bool conv_drops_prompt(const Conv *c, uint32_t k);
bool conv_continue(Conv *c, const Server *sv, const int32_t *p, uint32_t n);
bool conv_continue_match(Conv *c, const Server *sv, const int32_t *p, uint32_t n, bool have_slot, int64_t slot_id,
                         uint32_t slot_len);
uint32_t conv_prompt_end(const Conv *c, uint32_t n, uint32_t mark);
/* the sequence told where its prompt of n ends, after conv_continue: from the start again where what it holds cannot
   take that end */
bool conv_prompt(Conv *c, const Server *sv, uint32_t n, uint32_t mark);
bool conv_piece_has_images(const Gen *g, uint32_t at, uint32_t k);
bool conv_read(Conv *c, const Server *sv, const Gen *g, uint32_t k, uint32_t n, uint32_t mark, bool seed,
               uint32_t *row);
bool conv_read_batch(Conv **cs, const Gen *const *gs, const uint32_t *ks, uint32_t nb, const Server *sv,
                     uint32_t *row_out, char err[OSMOS_ERR]);

/* build.c / multi.c */
bool serve_auto_stream_ngram(uint64_t gpu0_room, uint64_t total_room, uint64_t weight_est, uint64_t engram_bytes,
                             uint64_t base_kv_bytes, uint64_t lane_state_bytes, uint64_t budget_cap, bool multi_gpu);
uint32_t serve_auto_kv_tokens(uint32_t max_ctx, int lanes, uint64_t start_room, uint64_t model_bytes,
                              uint64_t kv_page_bytes, uint64_t budget_cap, bool streams);
bool serve_build(Server *sv, Conv *conv, int lanes, const OsmosModel *m, OsmosOptions o, char err[OSMOS_ERR]);
void serve_unbuild(Server *sv, Conv *conv, int lanes);
/* serve_multi's ends: SERVE_FATAL alone (a GPU failure) leaves the lanes not to be set aside into the slots; a cut
   stdout or stdin (SERVE_CUT) leaves every lane whole */
enum
{
  SERVE_OK = 0,
  SERVE_FATAL = 1,
  SERVE_SETUP = 2,
  SERVE_CUT = 3
};
int serve_multi(Server *sv, Conv *lanes, int n, bool framed);
int serve_multi_fd(Server *sv, Conv *lanes, int n, bool framed, int in_fd, bool install_signals);
