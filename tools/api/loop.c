/* Conversation loop & orphan detection (loop.h, loop_impl.h): O((C+T) log C) indexed call/result matcher with
   unified call_to_tool mapping, length-safe IDs, and trailing call identity cache */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "api_util.h"
#include "loop_impl.h"

#define CALL_CACHE_MAX 64

static const Json *fn_of(const Json *call)
{
  const Json *f = json_get(call, "function");
  return f ? f : call;
}

static const JsonStyle kCanon = {true, true};

typedef struct CallCache
{
  const Json *call[CALL_CACHE_MAX];
  JsonBuf buf[CALL_CACHE_MAX];
  size_t n;
  size_t tree_budget;
} CallCache;

static void call_cache_free(CallCache *cc)
{
  for (size_t i = 0; i < cc->n; i++)
    free(cc->buf[i].p);
}

static void compute_identity(const Json *call, size_t budget, JsonBuf *b)
{
  const Json *f = fn_of(call), *a = json_get(f, "arguments");
  const char *name = NULL;
  size_t nlen = 0;
  if (loop_str_field(f, "name", &name, &nlen))
    json_put(b, name, nlen);
  json_puts(b, "\n");
  if (a && a->type == JSON_STRING)
  {
    char jerr[OSMOS_ERR] = "";
    Json *o = json_parse_within(a->s, a->len, budget ? budget : API_TREE_MAX, NULL, jerr);
    if (o)
      json_dump_with(b, o, kCanon), json_free(o);
    else
      json_put(b, a->s, a->len);
  }
  else if (a)
    json_dump_with(b, a, kCanon);
}

static const JsonBuf *cached_identity(CallCache *cc, const Json *call, JsonBuf *fallback)
{
  for (size_t i = 0; i < cc->n; i++)
    if (cc->call[i] == call)
      return &cc->buf[i];
  if (cc->n < CALL_CACHE_MAX)
  {
    JsonBuf *b = &cc->buf[cc->n];
    *b = (JsonBuf){0};
    compute_identity(call, cc->tree_budget, b);
    cc->call[cc->n++] = call;
    return b;
  }
  *fallback = (JsonBuf){0};
  compute_identity(call, cc->tree_budget, fallback);
  return fallback;
}

static void append_identity(CallCache *cc, const Json *call, JsonBuf *out)
{
  JsonBuf fb = {0};
  const JsonBuf *id = cached_identity(cc, call, &fb);
  if (id->oom)
    out->oom = true;
  else
    json_put(out, id->p, id->n);
  free(fb.p);
}

static void norm_put(JsonBuf *b, const char *s, size_t n, bool *pending_sp)
{
  for (size_t i = 0; i < n; i++)
  {
    const char ch = s[i];
    if (api_is_ascii_ws((unsigned char)ch))
    {
      if (b->n)
        *pending_sp = true;
      continue;
    }
    if (*pending_sp)
      json_put(b, " ", 1), *pending_sp = false;
    json_put(b, &ch, 1);
  }
}

static void assistant_text(const Json *m, JsonBuf *b)
{
  const Json *c = json_get(m, "content");
  if (!c)
    return;
  bool pending_sp = false;
  if (c->type == JSON_STRING)
    norm_put(b, c->s, c->len, &pending_sp);
  else if (c->type == JSON_ARRAY)
    for (size_t i = 0; i < c->n; i++)
    {
      const Json *p = c->item[i];
      const char *t = NULL;
      size_t tl = 0;
      const Json *tx =
          loop_str_field(p, "type", &t, &tl) && tl == 4 && !memcmp(t, "text", 4) ? json_get(p, "text") : NULL;
      if (tx && tx->type == JSON_STRING)
        norm_put(b, tx->s, tx->len, &pending_sp);
    }
}

static bool buf_same(const JsonBuf *a, const JsonBuf *b)
{
  return !a->oom && !b->oom && a->n == b->n && (!a->n || !memcmp(a->p, b->p, a->n));
}

static void turn_calls_results(const Json *ms, size_t i, CallCache *cc, JsonBuf *calls, JsonBuf *results)
{
  const Json *c = loop_calls_of(ms->item[i]);
  if (!c)
    return;
  size_t stk[LOOP_STACK_CALLS], *map = NULL;
  if (!loop_match_calls(ms, i, loop_tool_run_end(ms, i), c, stk, &map, NULL))
  {
    calls->oom = results->oom = true;
    return;
  }
  for (size_t q = 0; q < c->n; q++)
  {
    json_put(calls, "\x1f", 1), append_identity(cc, c->item[q], calls);
    const Json *r = map[q] != SIZE_MAX ? json_get(ms->item[map[q]], "content") : NULL;
    json_put(results, "\x1f", 1);
    if (r)
      json_dump_with(results, r, kCanon);
    else
      json_put(results, "\x1d", 1);
  }
  if (map != stk)
    free(map);
}

static unsigned assistant_text_run(const Json *ms, CallCache *cc)
{
  JsonBuf want_text = {0}, want_calls = {0}, want_results = {0};
  size_t want_i = 0;
  bool want_has_cr = false;
  unsigned run = 0;
  for (size_t i = ms->n; i-- > 0;)
  {
    if (!loop_is_role(ms->item[i], "assistant"))
      continue;
    JsonBuf cur_text = {0};
    assistant_text(ms->item[i], &cur_text);
    if (!run)
    {
      if (!cur_text.n || cur_text.oom)
      {
        free(cur_text.p);
        break;
      }
      want_text = cur_text, want_i = i, run = 1;
      continue;
    }
    const bool text_same = buf_same(&cur_text, &want_text);
    free(cur_text.p);
    if (!text_same)
      break;
    if (!want_has_cr)
      turn_calls_results(ms, want_i, cc, &want_calls, &want_results), want_has_cr = true;
    JsonBuf cur_calls = {0}, cur_results = {0};
    turn_calls_results(ms, i, cc, &cur_calls, &cur_results);
    const bool same = !want_calls.oom && !want_results.oom && !cur_calls.oom && !cur_results.oom &&
                      (buf_same(&cur_calls, &want_calls) || buf_same(&cur_results, &want_results));
    free(cur_calls.p), free(cur_results.p);
    if (same)
      run++;
    else
      break;
  }
  free(want_text.p), free(want_calls.p), free(want_results.p);
  return run;
}

static bool dump_turn_results(const Json *ms, size_t i, const Json *c, JsonBuf *out)
{
  size_t stk[LOOP_STACK_CALLS], *map = NULL;
  if (!loop_match_calls(ms, i, loop_tool_run_end(ms, i), c, stk, &map, NULL))
    return out->oom = true, false;
  bool all_res = true;
  for (size_t q = 0; q < c->n; q++)
  {
    const Json *r = map[q] != SIZE_MAX ? json_get(ms->item[map[q]], "content") : NULL;
    if (r)
      json_dump_with(out, r, kCanon);
    else
      all_res = false;
    json_put(out, "\x1e", 1);
  }
  if (map != stk)
    free(map);
  return all_res;
}

static unsigned unchanged_turn_run(const Json *ms, CallCache *cc)
{
  JsonBuf want_calls = {0}, want_res = {0};
  const Json *want_c = NULL;
  size_t want_i = 0;
  bool want_res_ready = false, want_has_res = false;
  unsigned run = 0;
  for (size_t i = ms->n; i-- > 0;)
  {
    const Json *c = loop_calls_of(ms->item[i]);
    if (!c)
      continue;
    if (run && c->n != want_c->n)
      break;
    JsonBuf cur_calls = {0};
    for (size_t q = 0; q < c->n; q++)
      append_identity(cc, c->item[q], &cur_calls), json_put(&cur_calls, "\x1f", 1);
    if (!run)
    {
      want_calls = cur_calls, want_c = c, want_i = i, run = 1;
      continue;
    }
    const bool calls_same = buf_same(&cur_calls, &want_calls);
    free(cur_calls.p);
    if (!calls_same)
      break;
    if (!want_res_ready)
      want_has_res = dump_turn_results(ms, want_i, want_c, &want_res), want_res_ready = true;
    if (!want_has_res || want_res.oom)
      break;
    JsonBuf cur_res = {0};
    const bool all_res = dump_turn_results(ms, i, c, &cur_res);
    const bool same = all_res && buf_same(&cur_res, &want_res);
    free(cur_res.p);
    if (same)
      run++;
    else
      break;
  }
  free(want_calls.p), free(want_res.p);
  return run;
}

static unsigned unchanged_run(const Json *ms, CallCache *cc)
{
  const JsonBuf *want = NULL;
  JsonBuf want_fb = {0}, wres = {0};
  const Json *want_r = NULL;
  bool wres_ready = false, done = false;
  unsigned run = 0;
  for (size_t i = ms->n; !done && i-- > 0;)
  {
    const Json *c = loop_calls_of(ms->item[i]);
    if (!c)
      continue;
    size_t stk[LOOP_STACK_CALLS], *map = NULL;
    if (!loop_match_calls(ms, i, loop_tool_run_end(ms, i), c, stk, &map, NULL))
      break;
    for (size_t j = c->n; !done && j-- > 0;)
    {
      JsonBuf fb = {0};
      const JsonBuf *id = cached_identity(cc, c->item[j], &fb);
      const Json *r = map[j] != SIZE_MAX ? json_get(ms->item[map[j]], "content") : NULL;
      if (!run)
      {
        if (id == &fb)
          want_fb = fb, want = &want_fb, fb = (JsonBuf){0};
        else
          want = id;
        want_r = r, run = 1;
        free(fb.p);
        continue;
      }
      const bool id_same = buf_same(id, want);
      free(fb.p);
      if (!id_same)
      {
        done = true;
        break;
      }
      if (!wres_ready)
      {
        if (want_r)
          json_dump_with(&wres, want_r, kCanon);
        wres_ready = true;
      }
      if (!r || !want_r || wres.oom)
      {
        done = true;
        break;
      }
      JsonBuf res = {0};
      json_dump_with(&res, r, kCanon);
      const bool same = buf_same(&res, &wres);
      free(res.p);
      if (same)
        run++;
      else
        done = true;
    }
    if (map != stk)
      free(map);
  }
  free(want_fb.p), free(wres.p);
  return run;
}

void loop_read_with(const Json *ms, bool has_tools, size_t tree_budget, Loop *l)
{
  memset(l, 0, sizeof *l);
  if (!ms || ms->type != JSON_ARRAY)
    return;
  for (size_t i = ms->n; i-- > 0;)
  {
    if (!loop_is_role(ms->item[i], "assistant"))
      continue;
    l->has_assistant = true;
    if (loop_calls_of(ms->item[i]))
    {
      l->had_call = true;
      break;
    }
    l->turns_without_call++;
  }
  CallCache cc;
  memset(&cc, 0, sizeof cc);
  cc.tree_budget = tree_budget ? tree_budget : API_TREE_MAX;
  l->assistant_repeats = assistant_text_run(ms, &cc);
  const JsonBuf *wid[LOOP_WINDOW] = {0};
  JsonBuf wfb[LOOP_WINDOW] = {{0}};
  const char *names[LOOP_WINDOW] = {0};
  size_t nlens[LOOP_WINDOW] = {0};
  unsigned k = 0;
  for (size_t i = ms->n; i-- > 0 && k < LOOP_WINDOW;)
  {
    const Json *c = loop_calls_of(ms->item[i]);
    for (size_t j = c ? c->n : 0; j-- > 0 && k < LOOP_WINDOW;)
    {
      wid[k] = cached_identity(&cc, c->item[j], &wfb[k]);
      (void)loop_str_field(fn_of(c->item[j]), "name", &names[k], &nlens[k]);
      k++;
    }
  }
  for (unsigned a = 0; a < k; a++)
  {
    if (wid[a]->oom)
      continue;
    unsigned same = 0;
    for (unsigned b = 0; b < k; b++)
      same += buf_same(wid[a], wid[b]);
    if (same > l->repeat_count)
    {
      l->repeat_count = same;
      const size_t copy = names[a] ? (nlens[a] < LOOP_NAME_MAX - 1 ? nlens[a] : LOOP_NAME_MAX - 1) : 0;
      for (size_t p = 0; p < copy; p++)
        l->repeat_name[p] = names[a][p] ? names[a][p] : '?';
      l->repeat_name[copy] = 0;
    }
  }
  for (unsigned a = 0; a < k; a++)
    free(wfb[a].p);
  for (size_t i = 0; i < ms->n; i++)
  {
    const Json *c = loop_calls_of(ms->item[i]);
    if (loop_is_role(ms->item[i], "tool") && (i == 0 || !loop_is_role(ms->item[i - 1], "tool")))
    {
      if (i == 0 || !loop_calls_of(ms->item[i - 1]))
        for (size_t t = i; t < ms->n && loop_is_role(ms->item[t], "tool"); t++)
        {
          const char *rid = NULL;
          size_t rlen = 0;
          (void)loop_str_field(ms->item[t], "tool_call_id", &rid, &rlen);
          loop_keep_bytes(l->orphan_results, &l->n_orphan_results, rid, rlen);
        }
    }
    if (!c)
      continue;
    const size_t end = loop_tool_run_end(ms, i);
    size_t stk[LOOP_STACK_CALLS], *map = NULL;
    if (loop_match_calls(ms, i, end, c, stk, &map, l))
    {
      for (size_t q = 0; q < c->n; q++)
        if (map[q] == SIZE_MAX)
        {
          const char *cid = NULL;
          size_t clen = 0;
          (void)loop_str_field(c->item[q], "id", &cid, &clen);
          loop_keep_bytes(l->orphan_calls, &l->n_orphan_calls, cid, clen);
        }
      if (map != stk)
        free(map);
    }
  }
  const unsigned ur_call = unchanged_run(ms, &cc), ur_turn = unchanged_turn_run(ms, &cc);
  call_cache_free(&cc);
  l->unchanged_repeats = ur_turn > ur_call ? ur_turn : ur_call;
  const bool tool_ctx = has_tools || l->had_call;
  l->stuck = (tool_ctx && l->turns_without_call >= LOOP_TURNS) || l->assistant_repeats >= LOOP_TEXT_REPEATS ||
             l->unchanged_repeats >= LOOP_UNCHANGED || l->repeat_count >= LOOP_REPEAT_ANY;
}

void loop_read_for(const Json *ms, bool has_tools, Loop *l) { loop_read_with(ms, has_tools, API_TREE_MAX, l); }

void loop_read(const Json *ms, Loop *l) { loop_read_with(ms, false, API_TREE_MAX, l); }
