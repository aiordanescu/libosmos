/* shared completion-parser helpers across chat_*_parse.c and chat_parse.c */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/text/json.h"

typedef struct Span
{
  const char *p;
  size_t n;
} Span;

static inline bool cspan_is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

static inline Span cspan_lstrip(Span s)
{
  while (s.n && cspan_is_ws(*s.p))
    s.p++, s.n--;
  return s;
}

static inline bool cspan_starts(Span s, const char *lit)
{
  const size_t k = strlen(lit);
  return s.n >= k && !memcmp(s.p, lit, k);
}

static inline bool cspan_starts_at(const char *p, size_t n, const char *lit)
{
  const size_t k = strlen(lit);
  return p && n >= k && !memcmp(p, lit, k);
}

/* true iff p[0..n) is a strict prefix of lit (safe on p == NULL when n == 0) */
static inline bool cspan_begins(const char *p, size_t n, const char *lit)
{
  const size_t k = strlen(lit);
  if (!n)
    return k > 0;
  return p && n < k && !memcmp(p, lit, n);
}

static inline bool cspan_has(Span s, const char *lit) { return memmem(s.p, s.n, lit, strlen(lit)) != NULL; }
static inline void cspan_put(JsonBuf *b, Span s) { json_put(b, s.p, s.n); }

static inline Span cspan_past(Span s, size_t n) { return (Span){s.p + n, s.n - n}; }

/* map a span within `shape` onto the corresponding slice of `text` without cross-allocation pointer subtraction UB */
static inline Span cspan_on(Span s, const char *shape, const char *text)
{
  return s.n ? (Span){text + (size_t)(s.p - shape), s.n} : (Span){"", 0};
}

static inline bool cspan_take(Span *s, const char *lit)
{
  const size_t k = strlen(lit);
  if (s->n < k || memcmp(s->p, lit, k))
    return false;
  s->p += k, s->n -= k;
  return true;
}

static inline bool cspan_upto(Span *s, const char *stop, Span *before)
{
  const size_t k = strlen(stop);
  const char *at = memmem(s->p, s->n, stop, k);
  if (!at)
    return false;
  *before = (Span){s->p, (size_t)(at - s->p)};
  const size_t past = (size_t)(at - s->p) + k;
  s->p += past, s->n -= past;
  return true;
}

/* true iff none of the NULL-terminated refused special tokens appear in s */
static inline bool cspan_clean(Span s, const char *const *refused)
{
  for (size_t i = 0; refused[i]; i++)
    if (memmem(s.p, s.n, refused[i], strlen(refused[i])))
      return false;
  return true;
}

/* XML entity unescaping (&lt; &gt; &quot; &amp; + html_apos ? &#39; : &apos;), zero-copy when no '&', bulk-copied */
static inline Span cspan_unescape_xml(Span s, JsonBuf *u, bool html_apos)
{
  if (!memchr(s.p, '&', s.n))
    return s;
  const struct
  {
    const char *ent;
    size_t len;
    char ch;
  } map[5] = {
      {"&lt;", 4, '<'},
      {"&gt;", 4, '>'},
      {"&quot;", 6, '"'},
      {html_apos ? "&#39;" : "&apos;", html_apos ? 5u : 6u, '\''},
      {"&amp;", 5, '&'},
  };
  size_t i = 0;
  while (i < s.n)
  {
    const char *hit = memchr(s.p + i, '&', s.n - i);
    if (!hit)
    {
      json_put(u, s.p + i, s.n - i);
      break;
    }
    const size_t at = (size_t)(hit - s.p);
    if (at > i)
      json_put(u, s.p + i, at - i);
    size_t e = 0;
    for (; e < 5; e++)
      if (s.n - at >= map[e].len && !memcmp(s.p + at, map[e].ent, map[e].len))
        break;
    if (e < 5)
      json_put(u, &map[e].ch, 1), i = at + map[e].len;
    else
      json_put(u, "&", 1), i = at + 1;
  }
  return (Span){u->p ? u->p : "", u->n};
}

/* dynamic parameter-name deduplicator (zero heap alloc up to 64 params, grows cleanly past 64);
   when copy == true, copies names into an internal arena (for unescaped temporary strings) */
typedef struct ChatParams
{
  Span stk[64];
  size_t off_stk[64];
  Span *v;
  size_t *offs;
  size_t n, cap;
  JsonBuf pool;
  bool copy;
} ChatParams;

static inline void chat_params_init(ChatParams *p, bool copy)
{
  p->v = p->stk, p->offs = p->off_stk, p->n = 0, p->cap = 64;
  p->pool = (JsonBuf){0};
  p->copy = copy;
}

static inline void chat_params_free(ChatParams *p)
{
  if (p->v && p->v != p->stk)
    free(p->v);
  if (p->offs && p->offs != p->off_stk)
    free(p->offs);
  free(p->pool.p);
}

/* returns 1 if added, 0 if duplicate, -1 on OOM */
static inline int chat_params_add(ChatParams *p, const char *name, size_t len)
{
  for (size_t i = 0; i < p->n; i++)
  {
    const char *prev = p->copy ? p->pool.p + p->offs[i] : p->v[i].p;
    const size_t plen = p->v[i].n;
    if (plen == len && (!len || !memcmp(prev, name, len)))
      return 0;
  }
  if (p->n == p->cap)
  {
    const size_t nc = p->cap * 2;
    Span *nv = p->v == p->stk ? malloc(nc * sizeof *nv) : realloc(p->v, nc * sizeof *nv);
    if (!nv)
      return -1;
    if (p->v == p->stk)
      memcpy(nv, p->stk, p->n * sizeof *nv);
    p->v = nv;
    if (p->copy)
    {
      size_t *no = p->offs == p->off_stk ? malloc(nc * sizeof *no) : realloc(p->offs, nc * sizeof *no);
      if (!no)
        return -1;
      if (p->offs == p->off_stk)
        memcpy(no, p->off_stk, p->n * sizeof *no);
      p->offs = no;
    }
    p->cap = nc;
  }
  if (p->copy)
  {
    const size_t off = p->pool.n;
    json_put(&p->pool, name, len);
    if (p->pool.oom)
      return -1;
    p->offs[p->n] = off;
    p->v[p->n] = (Span){NULL, len};
  }
  else
    p->v[p->n] = (Span){name, len};
  p->n++;
  return 1;
}

/* emit {"type": "function", "function": {"name": ..., "arguments": ...}} into calls */
static inline void chat_emit_call(JsonBuf *calls, const char *name, size_t name_n, const char *args, size_t args_n)
{
  json_puts(calls, "{\"type\": \"function\", \"function\": {\"name\": ");
  json_dump_string(calls, name, name_n);
  json_puts(calls, ", \"arguments\": ");
  json_dump_string(calls, args ? args : "", args_n);
  json_puts(calls, "}}");
}

/* emit {"role": "assistant", "content": ..., "reasoning_content": ..., "tool_calls": ...} into out */
static inline void chat_emit_assistant(JsonBuf *out, const char *content, size_t content_n, const char *reasoning,
                                       size_t reasoning_n, const char *calls_json, size_t calls_n)
{
  json_puts(out, "{\"role\": \"assistant\", \"content\": ");
  json_dump_string(out, content ? content : "", content_n);
  json_puts(out, ", \"reasoning_content\": ");
  json_dump_string(out, reasoning ? reasoning : "", reasoning_n);
  json_puts(out, ", \"tool_calls\": ");
  if (calls_json)
    json_put(out, calls_json, calls_n);
  else
    json_puts(out, "[]");
  json_puts(out, "}");
}
