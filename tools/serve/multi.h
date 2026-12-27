/* --parallel's lanes, event loop, stdin reader, KV scheduler, prefill and rounds (multi.c, prefill.c,
   stdin_reader.c, kv_sched.c, round_plan.c, round.c) */
#pragma once

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "libevt/scheduler/engine.h"
#include "serve.h"

#define SERVE_INTERLEAVE_CHUNK_PAGES 4u /* 2048-tok prefill chunk cap when resident & decoding concurrently */
#define SERVE_SHORT_STREAK_MAX 4        /* max consecutive SRPT / wait-backfill bypasses ahead of oldest request */
#define SERVE_WAIT_BYTES_MAX (512ull << 20) /* default cap on queued Gen token/image bytes in Multi.wait */

enum
{
  PRIO_TURN = 1,
  PRIO_LINE = 2,
  PRIO_CTRL = 3
};

typedef enum
{
  IDLE,
  READING,
  ANSWERING
} LaneState;

typedef enum
{
  THINK_OFF = 0, /* no active thinking budget tracking (unset, or closed/disabled) */
  THINK_WAIT,    /* waiting for g.think_open sequence to enter reasoning */
  THINK_IN,      /* inside reasoning block; think_count tokens counted so far */
  THINK_FORCE,   /* budget reached: injecting active force sequence (think_force or think_force2) */
} ThinkState;

typedef enum
{
  LINE_CMD = 0,
  LINE_ERR = 1,
  LINE_QUIT = 2,
  LINE_GEN = 3
} LineKind;

typedef struct Multi Multi;

typedef struct LineEv
{
  Multi *m;
  LineKind kind;
  long long rid;
  bool has_rid;
  char *line;
  Gen gen;
  size_t bytes;
  struct LineEv *prev, *next;
} LineEv;

typedef struct StdinReader
{
  pthread_mutex_t mu;
  pthread_cond_t cv;
  LineEv *head;
  size_t queued_n;
  size_t queued_bytes;
  int in_fd;
  int wake_rfd;
  int wake_wfd;
  bool install_signals;
  bool stopping;
  bool io_error;
  bool oom_error;
  pthread_t th;
  bool started;
} StdinReader;

typedef struct Lane
{
  Conv *c; /* borrowed from serve_multi_fd's caller-owned Conv[n] array (SCOPE.md: single owner) */
  LaneState st;
  Gen g;
  uint32_t reused;
  int32_t t; /* an answering lane's next token: already emitted, fed at the next decode round */
  long long produced, limit, accepted, drafted;
  double t0, t1;
  uint64_t used; /* when it last took a request (the loop's count): the least recently used is set aside first */
  ThinkState think_st;
  uint32_t think_count;
  uint8_t think_match;
  uint8_t think_force_pos;
  bool think_forced_once;
  bool think_use_force2;
} Lane;

typedef struct WaitEntry
{
  Gen g;
  double t0; /* original start clock preserved across KV-full preemption (0.0 until first admission) */
} WaitEntry;

typedef struct LaneMatch
{
  int lane;
  uint32_t local;
  int64_t slot_id;
  uint32_t slot_len;
} LaneMatch;

struct Multi
{
  Server *sv;
  Lane *lane;
  int n;
  bool framed; /* --parallel N: every GEN needs rid=, every T/PP/DONE/ERR carries it; false: single unframed */
  Engine *evt;
  WaitEntry *wait; /* circular deque of waiting requests in arrival order */
  int wait_head, nwait, capwait;
  size_t wait_bytes, wait_bytes_max;
  bool turn_queued, last_piece, fatal, stdout_closed;
  int short_streak; /* consecutive pieces given to a shorter READING lane ahead of the oldest READING lane */
  int wait_backfill_streak; /* consecutive shorter queued requests admitted ahead of a blocked wait[0] */
  uint64_t clock;
  uint32_t kv_pages, kv_page_tokens;
  StdinReader reader;
};

/* proto.c framed/unframed emitters */
void emit_tok_q(const Multi *m, const Lane *ln, int32_t tok);
void emit_err(const Multi *m, bool has_rid, long long rid, const char *why);
void emit_done_q(const Multi *m, long long rid, long long produced, uint32_t prompt, double pms, double dms,
                 const char *why, long long acc, long long drafted, uint32_t reused);
void emit_pp_q(const Multi *m, const Lane *ln, uint32_t n, double ms);
void emit_pp(const Multi *m, const Lane *ln, uint32_t n, double ms);
void emit_img(const Multi *m, bool has_rid, long long rid, const char *hash, const OsmosImage *im);

/* multi.c lane transitions, fatal/flush control & wait deque */
void multi_fatal(Multi *m, const char *why);
bool multi_flush(Multi *m);
void lane_finish(Multi *m, Lane *ln, const char *why);
void lane_finish_q(Multi *m, Lane *ln, const char *why);
void lane_fail(Multi *m, Lane *ln);
void lane_think_on_emit(Lane *ln, int32_t tok);
bool multi_emit_pending(Multi *m, Lane *ln);
bool multi_emit_forced(Multi *m, Lane *ln);
bool multi_wait_push_back(Multi *m, const Gen *g);
bool multi_wait_push_front_t0(Multi *m, const Gen *g, double t0);
Gen multi_wait_pop_front_t0(Multi *m, double *t0_out);
void multi_wait_remove_at(Multi *m, int pos);
Gen *multi_wait_at(Multi *m, int pos);
double multi_wait_t0_at(const Multi *m, int pos);
void multi_on_line(void *scope);

/* prefill.c */
void multi_prefill_piece(Multi *m);

/* stdin_reader.c */
bool stdin_reader_init(StdinReader *r, int in_fd, bool install_signals);
bool stdin_reader_start(Multi *m);
bool stdin_reader_sig_stopped(const StdinReader *r);
void stdin_reader_signal_stop(StdinReader *r);
void stdin_reader_release_ev(StdinReader *r, LineEv *ev);
void stdin_reader_join_and_destroy(StdinReader *r);

/* kv_sched.c */
uint32_t multi_kv_page_tokens(const Multi *m);
uint32_t multi_kv_free(const Multi *m, uint32_t *total_out);
uint32_t multi_count_state(const Multi *m, LaneState st);
uint32_t multi_committed_reading_pages(const Multi *m, uint32_t pt);
uint32_t multi_pages_reachable(const Multi *m);
uint32_t multi_reclaim_idle(Multi *m, uint32_t want, int skip_lane);
bool multi_preempt_reading(Multi *m, uint64_t after);
bool multi_reclaim_any(Multi *m, bool allow_preempt, uint64_t after);
void multi_refuse_kv_full(Multi *m, Lane *v, int lane_idx);
bool multi_can_admit(Multi *m, const Gen *g, LaneMatch *lm);
uint32_t multi_piece_budget(const Multi *m, uint32_t n_ans);
uint32_t multi_piece_need_k(const Lane *ln, uint32_t k, uint32_t pt);
uint32_t multi_piece_len(const Multi *m, const Lane *ln, uint32_t pt, uint32_t reach, uint32_t reserve,
                         uint32_t budget);
uint32_t multi_piece_need(const Multi *m, const Lane *ln, uint32_t pt);
bool multi_piece_fits(const Multi *m, const Lane *ln, uint32_t pt, uint32_t reach, uint32_t reserve);
bool multi_can_read_piece(const Multi *m);

/* round_plan.c & round.c */
bool multi_same_samp_params(const OsmosSampling *a, const OsmosSampling *b);
int round_lane_cap(const Multi *m, const Lane *ln, int k);
void round_ensure_decode_pages(Multi *m);
int round_plan_lanes(Multi *m, Lane **go, int32_t (*dr)[OSMOS_MAX_BLOCK], float (*cf)[OSMOS_MAX_BLOCK], int *k,
                     uint32_t *need1_out);
void round_trim_draft_pages(const Multi *m, Lane *const *go, int n, uint32_t need1,
                            const float (*cf)[OSMOS_MAX_BLOCK], int *take);
void round_all(Multi *m);
