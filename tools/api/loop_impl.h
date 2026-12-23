/* Internal call/result matching shared between loop_match.c, loop.c (detection), and loop_fmt.c (fill/format) */
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "loop.h"

#define LOOP_STACK_CALLS 64

bool loop_str_field(const Json *o, const char *key, const char **s_out, size_t *len_out);
static inline bool loop_tool_id(const Json *o, const char **s_out, size_t *len_out)
{
  return loop_str_field(o, "tool_call_id", s_out, len_out) || loop_str_field(o, "call_id", s_out, len_out) ||
         loop_str_field(o, "id", s_out, len_out);
}
bool loop_is_role(const Json *m, const char *role);
const Json *loop_calls_of(const Json *m);
void loop_keep_bytes(char (*list)[LOOP_ID_MAX], unsigned *n, const char *s, size_t len);
static inline size_t loop_tool_run_end(const Json *ms, size_t i)
{
  size_t end = i + 1;
  while (end < ms->n && loop_is_role(ms->item[end], "tool"))
    end++;
  return end;
}
/* O((C + T) log C) matcher: writes call_to_tool[q] = tool message index (or SIZE_MAX if orphaned);
   returns false only on OOM. Uses stk[] when c->n <= LOOP_STACK_CALLS else heap-allocates *map_out. */
bool loop_match_calls(const Json *ms, size_t i, size_t end, const Json *c, size_t stk[LOOP_STACK_CALLS],
                      size_t **map_out, Loop *l);
