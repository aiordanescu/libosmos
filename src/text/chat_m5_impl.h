/* internal Mistral 5 (v15) chat-template structures shared by chat_m5_read.c, chat_m5.c, and chat_m5_parse.c */
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "chat_common.h"
#include "osmos/err.h"
#include "osmos/text/chat_m5.h"

enum { M5_R_SYS = 1, M5_R_USER = 2, M5_R_ASST = 3, M5_R_TOOL = 4 };
enum { M5_CK_TEXT = 1, M5_CK_THINK = 2, M5_CK_IMG = 3 };

typedef struct M5Chunk
{
  int kind;
  const char *p;
  size_t n;
  bool owned;  /* true when p was heap-allocated by joining consecutive text parts */
  bool closed; /* M5_CK_THINK: whether to emit [/THINK] (default true) */
} M5Chunk;

typedef struct M5AggMsg
{
  int role;
  M5Chunk *chunks;
  size_t nc, cap_c;
  const Json **calls;
  size_t n_calls, cap_calls;
} M5AggMsg;

/* valid Mistral v15 tool call function name: non-empty, no control chars (< 0x20), '[' or '<' */
static inline bool m5chat_name_ok(const char *s, size_t n)
{
  if (!s || !n)
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)s[i];
    if (c < 0x20u || c == '[' || c == '<')
      return false;
  }
  return true;
}

M5AggMsg *m5chat_read(const Json *messages, const Json *branch, size_t *na_out, char err[OSMOS_ERR]);
void m5chat_agg_free(M5AggMsg *a, size_t n);
