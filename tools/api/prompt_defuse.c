/* Prompt special-token defusing & pre-scan (prompt_impl.h): single shared memory budget aligned with
   CHAT_ARGS_BUDGET, rolling-window multi-part boundary scan, and escape-aware arguments check */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "osmos/err.h"
#include "prompt_impl.h"

#define DEFUSE_OVERLAP (TOKENIZER_PIECE_MAX - 1)

typedef void (*LeafFn)(Json *leaf, void *ctx);

/* a thinking part's leaf: its "thinking" in the thinking view (Mistral 5 renders that), its "text" in the text view
   (Qwen renders a part's text whatever its type) - each view a renderer's join, scanned on its own */
static void visit_leaves(Json *item, bool output, bool join_str, bool thk_text, LeafFn fn, void *ctx)
{
  if (!item)
    return;
  if (item->type == JSON_STRING)
  {
    if (join_str)
      fn(item, ctx);
    return;
  }
  if (item->type != JSON_OBJECT)
    return;
  Json *out = output ? (Json *)json_get(item, "output") : NULL;
  if (out)
  {
    if (out->type == JSON_STRING)
      fn(out, ctx);
    else if (out->type == JSON_ARRAY)
      for (size_t i = 0; i < out->n; i++)
        visit_leaves(out->item[i], false, true, thk_text, fn, ctx);
    return;
  }
  const char *ty = json_str(item, "type");
  Json *txt = (Json *)json_get(item, "text");
  Json *thk = (Json *)json_get(item, "thinking");
  const bool thk_s = thk && thk->type == JSON_STRING, txt_s = txt && txt->type == JSON_STRING;
  if (thk_text)
  {
    if (txt_s)
      fn(txt, ctx);
  }
  else if (ty && !strcmp(ty, "thinking") && thk_s)
    fn(thk, ctx);
  else if (txt_s)
    fn(txt, ctx);
  else if (thk_s)
    fn(thk, ctx);
}

/* any part carrying a "thinking" string (with or without "text"): text-only renderers either emit its "text" or skip
   the part, so the text view must be scanned independently of the thinking view */
static bool has_thinking_part(const Json *arr)
{
  for (size_t i = 0; i < arr->n; i++)
  {
    const Json *it = arr->item[i];
    if (it->type != JSON_OBJECT)
      continue;
    const Json *thk = json_get(it, "thinking");
    if (thk && thk->type == JSON_STRING)
      return true;
  }
  return false;
}

static bool has_output(const Json *arr)
{
  for (size_t i = 0; i < arr->n; i++)
    if (arr->item[i]->type == JSON_OBJECT && json_get(arr->item[i], "output"))
      return true;
  return false;
}

typedef struct CollectCtx
{
  JsonBuf *all;
  Json ***leaves;
  size_t *n;
  size_t *cap;
  bool *oom;
} CollectCtx;

static void collect_leaf(Json *leaf, void *vctx)
{
  CollectCtx *c = vctx;
  if (*c->oom)
    return;
  if (*c->n == *c->cap)
  {
    const size_t nc = *c->cap ? *c->cap * 2 : 16;
    Json **p = realloc(*c->leaves, nc * sizeof *p);
    if (!p)
    {
      *c->oom = true;
      return;
    }
    *c->leaves = p, *c->cap = nc;
  }
  (*c->leaves)[(*c->n)++] = leaf;
  json_put(c->all, leaf->s, leaf->len);
}

typedef struct SeamWin
{
  const Tokenizer *t;
  char buf[2 * TOKENIZER_PIECE_MAX];
  size_t len;
  size_t leaves;
  bool hit;
} SeamWin;

static void seam_feed(Json *leaf, void *vctx)
{
  SeamWin *w = vctx;
  const char *s = leaf->s;
  const size_t n = leaf->len;
  const Tokenizer *t = w->t;
  if (w->hit || !n)
    return;
  w->leaves++;
  if (w->len + n <= sizeof w->buf)
  {
    memcpy(w->buf + w->len, s, n);
    w->len += n;
    return;
  }
  if (w->len > DEFUSE_OVERLAP)
  {
    if (tokenizer_has_special(t, w->buf, w->len))
    {
      w->hit = true;
      return;
    }
    memmove(w->buf, w->buf + (w->len - DEFUSE_OVERLAP), DEFUSE_OVERLAP);
    w->len = DEFUSE_OVERLAP;
  }
  if (w->len + n <= sizeof w->buf) /* a short leaf joins the kept tail: the window still holds both sides of a seam */
  {
    memcpy(w->buf + w->len, s, n);
    w->len += n;
    return;
  }
  /* a leaf longer than the room past the tail (so longer than DEFUSE_OVERLAP): the seam, then the leaf alone */
  memcpy(w->buf + w->len, s, DEFUSE_OVERLAP);
  if (tokenizer_has_special(t, w->buf, w->len + DEFUSE_OVERLAP) || tokenizer_has_special(t, s, n))
  {
    w->hit = true;
    return;
  }
  memcpy(w->buf, s + (n - DEFUSE_OVERLAP), DEFUSE_OVERLAP);
  w->len = DEFUSE_OVERLAP;
}

static bool parts_need_defuse(const Json *arr, bool output, bool join_str, bool thk_text, const Tokenizer *t)
{
  SeamWin w;
  w.t = t, w.len = 0, w.leaves = 0, w.hit = false;
  for (size_t i = 0; i < arr->n && !w.hit; i++)
    visit_leaves(arr->item[i], output, join_str, thk_text, seam_feed, &w);
  if (w.hit)
    return true;
  return w.leaves > 1 && w.len > 0 && tokenizer_has_special(t, w.buf, w.len);
}

static bool arg_may_hide_special(const char *s, size_t n)
{
  const char *p = s, *end = s + n;
  while (p < end)
  {
    const char *bs = memchr(p, '\\', (size_t)(end - p));
    if (!bs || bs + 1 >= end)
      return false;
    const char next = bs[1];
    if (next == 'u' || next == '/' || (next == '\\' && bs + 2 < end && (bs[2] == 'u' || bs[2] == '/')))
      return true;
    p = bs + 2;
  }
  return false;
}

static size_t defuse_parts_as(Json *arr, bool output, bool thk_text, const Tokenizer *t, bool *oom)
{
  JsonBuf all = {0};
  Json **leaves = NULL;
  size_t parts = 0, cap = 0, changed = 0;
  CollectCtx ctx = {&all, &leaves, &parts, &cap, oom};
  for (size_t i = 0; i < arr->n; i++)
    visit_leaves(arr->item[i], output, true, thk_text, collect_leaf, &ctx);
  if (all.oom || *oom)
    return free(all.p), free(leaves), *oom = true, (size_t)0;
  if (parts > 1)
  {
    changed = tokenizer_defuse(t, all.p, all.n);
    size_t at = 0;
    for (size_t i = 0; i < parts; i++)
      memcpy(leaves[i]->s, all.p + at, leaves[i]->len), at += leaves[i]->len;
  }
  free(all.p), free(leaves);
  return changed;
}

static size_t defuse_parts(Json *arr, const Tokenizer *t, bool *oom)
{
  size_t changed = defuse_parts_as(arr, false, false, t, oom);
  if (!*oom && has_thinking_part(arr))
    changed += defuse_parts_as(arr, false, true, t, oom);
  return changed + (!*oom && has_output(arr) ? defuse_parts_as(arr, true, false, t, oom) : 0);
}

size_t prompt_defuse_json(Json *j, const Tokenizer *t, size_t *rem, bool in_call, bool *oom, bool *budget_fail)
{
  size_t changed = j->type == JSON_STRING ? tokenizer_defuse(t, j->s, j->len) : 0;
  if (j->type == JSON_ARRAY)
    changed += defuse_parts(j, t, oom);
  for (size_t i = 0; !*oom && !*budget_fail && i < j->n; i++)
  {
    Json *v = j->item[i];
    if (in_call && j->key && json_eq(j->key[i], j->klen[i], "arguments") && v->type == JSON_STRING)
    {
      char jerr[OSMOS_ERR] = "";
      Json *o = NULL;
      for (int d = 0; d < 2 && (o ? o : v)->type == JSON_STRING; d++)
      {
        const Json *cur = o ? o : v;
        const size_t lim = *rem < CHAT_ARGS_BUDGET ? *rem : CHAT_ARGS_BUDGET;
        size_t used = 0;
        Json *next = json_parse_within(cur->s, cur->len, lim, &used, jerr);
        if (!next)
        {
          if (strstr(jerr, "out of memory"))
            *oom = true;
          else if (strstr(jerr, "memory budget"))
            *budget_fail = true;
          break;
        }
        *rem = used <= *rem ? *rem - used : 0;
        json_free(o), o = next;
      }
      if (*oom || *budget_fail)
        return json_free(o), changed;
      const size_t q = o && o->type == JSON_OBJECT ? prompt_defuse_json(o, t, rem, false, oom, budget_fail) : 0;
      if (q && !*oom && !*budget_fail)
        json_free(v), j->item[i] = v = o, o = NULL, changed += q;
      json_free(o);
      if (q)
        continue;
    }
    const bool child_call =
        j->type == JSON_ARRAY ? in_call
                              : (j->key && (json_eq(j->key[i], j->klen[i], "tool_calls") ||
                                            (in_call && json_eq(j->key[i], j->klen[i], "function"))));
    changed += prompt_defuse_json(v, t, rem, child_call, oom, budget_fail);
    if (j->key)
      changed += tokenizer_defuse(t, j->key[i], j->klen[i]);
  }
  return changed;
}

bool prompt_needs_defuse(const Json *j, const Tokenizer *t, bool in_call, bool join_str)
{
  if (!j)
    return false;
  if (j->type == JSON_STRING)
    return tokenizer_has_special(t, j->s, j->len);
  if (j->type == JSON_ARRAY)
  {
    if (parts_need_defuse(j, false, join_str, false, t) ||
        (has_thinking_part(j) && parts_need_defuse(j, false, join_str, true, t)) ||
        (has_output(j) && parts_need_defuse(j, true, join_str, false, t)))
      return true;
  }
  for (size_t i = 0; i < j->n; i++)
  {
    const Json *v = j->item[i];
    if (j->key && tokenizer_has_special(t, j->key[i], j->klen[i]))
      return true;
    if (in_call && j->key && json_eq(j->key[i], j->klen[i], "arguments") && v->type == JSON_STRING &&
        arg_may_hide_special(v->s, v->len))
      return true;
    const bool child_call =
        j->type == JSON_ARRAY ? in_call
                              : (j->key && (json_eq(j->key[i], j->klen[i], "tool_calls") ||
                                            (in_call && json_eq(j->key[i], j->klen[i], "function"))));
    const bool child_join = j->key && (json_eq(j->key[i], j->klen[i], "content") ||
                                       json_eq(j->key[i], j->klen[i], "output") ||
                                       json_eq(j->key[i], j->klen[i], "reasoning_content") ||
                                       json_eq(j->key[i], j->klen[i], "reasoning"));
    if (prompt_needs_defuse(v, t, child_call, child_join))
      return true;
  }
  return false;
}
