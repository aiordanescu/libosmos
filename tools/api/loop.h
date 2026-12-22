#pragma once
#include <stdbool.h>
#include <stddef.h>

#include "osmos/text/json.h"

/* the loop signals: what a request's own history says about the agent sending it - a pure function of its
   messages (no model, no state kept), reported beside the answer (its `osmos` field, the x-osmos-loop header). */

#define LOOP_TURNS 3          /* assistant turns since last tool call that flag `stuck` (only when tools/calls exist) */
#define LOOP_TEXT_REPEATS 3   /* consecutive trailing assistant turns with identical non-empty text (and, with calls,
                                 the same calls or the same results) that flag `stuck` */
#define LOOP_PROMPT_REPEATS 3 /* identical multi-turn tokenized prompt resent this many times -> `stuck` */
#define LOOP_UNCHANGED 2      /* last call (or turn batch) repeated in a row after identical results -> `stuck` */
#define LOOP_REPEAT_ANY 6     /* backstop: one call repeated this many times in LOOP_WINDOW regardless of results */
#define LOOP_WINDOW 16        /* recent calls examined */
#define LOOP_IDS 16           /* orphaned ids listed (past it, counted) */
#define LOOP_ID_MAX 64        /* bytes per listed id */
#define LOOP_NAME_MAX 64      /* bytes for repeated call's name */
#define LOOP_ORPHAN_TEXT "[tool result dropped from the conversation's history - run the call again if its result is needed]"

typedef struct Loop
{
  unsigned turns_without_call;
  unsigned assistant_repeats;
  unsigned prompt_repeats;
  unsigned repeat_count;
  unsigned unchanged_repeats;
  char repeat_name[LOOP_NAME_MAX];
  unsigned n_orphan_calls, n_orphan_results;
  char orphan_calls[LOOP_IDS][LOOP_ID_MAX], orphan_results[LOOP_IDS][LOOP_ID_MAX];
  bool has_assistant; /* true when messages contains at least one assistant turn */
  bool had_call;      /* true when messages contains at least one assistant tool_calls turn */
  bool filled;        /* orphaned calls given LOOP_ORPHAN_TEXT as their result */
  bool stuck;
} Loop;

/* signals of messages (has_tools: request passed a non-empty tools list; turns_without_call only triggers stuck when
   has_tools || had_call so ordinary multi-turn chats without tools are never falsely marked stuck) */
void loop_read_with(const Json *messages, bool has_tools, size_t tree_budget, Loop *l);
void loop_read_for(const Json *messages, bool has_tools, Loop *l);
void loop_read(const Json *messages, Loop *l);
/* shallow overlay of body with synthetic orphan tool-result messages (avoids serializing/reparsing whole body);
   strict single-ownership: loop_fill_view_destroy frees only synthetic nodes and pointer arrays, never body's children */
typedef struct LoopFillView
{
  Json body;
  Json messages;
  Json **body_items;
  Json **msg_items;
  Json **synth;
  size_t n_synth;
} LoopFillView;
bool loop_fill_view_create(const Json *body, size_t budget, LoopFillView *v, char err[OSMOS_ERR]);
void loop_fill_view_destroy(LoopFillView *v);
void loop_json_obj(JsonBuf *b, const Loop *l);
void loop_header(char *out, size_t cap, const Loop *l);
