/* Loop orphan filling (JSON text & zero-serialize shallow overlay view) and JSON/header formatters (loop.h) */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "loop_impl.h"
#include "osmos/err.h"
#include "request.h"

static void call_id_bytes(const Json *call, const char **s_out, size_t *len_out)
{
  const Json *v = json_get(call, "id");
  if (v && v->type == JSON_STRING)
    *s_out = v->s, *len_out = v->len;
  else
    *s_out = "", *len_out = 0;
}

static void call_name_bytes(const Json *call, const char **s_out, size_t *len_out)
{
  const Json *fn = call && call->type == JSON_OBJECT ? json_get(call, "function") : NULL;
  const Json *src = fn && fn->type == JSON_OBJECT ? fn : call;
  const Json *v = src && src->type == JSON_OBJECT ? json_get(src, "name") : NULL;
  if (v && v->type == JSON_STRING && v->len)
    *s_out = v->s, *len_out = v->len;
  else
    *s_out = "", *len_out = 0;
}

static bool call_id_taken(const Json *calls, const char *cand, size_t clen)
{
  for (size_t k = 0; calls && calls->type == JSON_ARRAY && k < calls->n; k++)
  {
    const char *s = NULL;
    size_t n = 0;
    call_id_bytes(calls->item[k], &s, &n);
    if (n == clen && !memcmp(s, cand, clen))
      return true;
  }
  return false;
}

static Json *clone_call_with_id(const Json *orig, const char *cid, size_t clen, size_t *rem, bool *budget_hit)
{
  if (!orig || orig->type != JSON_OBJECT)
    return json_clone_within(orig, rem, budget_hit);
  size_t count = 1;
  for (size_t k = 0; k < orig->n; k++)
    if (!json_eq(orig->key[k], orig->klen[k], "id"))
      count++;
  Json *c = json_new_container(JSON_OBJECT, count, rem, budget_hit);
  if (!c)
    return NULL;
  if (!json_obj_put(c, "id", 2, json_new_string(cid, clen, rem, budget_hit), rem, budget_hit))
    return json_free(c), NULL;
  for (size_t k = 0; k < orig->n; k++)
  {
    if (json_eq(orig->key[k], orig->klen[k], "id"))
      continue;
    if (!json_obj_put(c, orig->key[k], orig->klen[k], json_clone_within(orig->item[k], rem, budget_hit), rem,
                      budget_hit))
      return json_free(c), NULL;
  }
  return c;
}

static Json *clone_asst_with_synth_ids(const Json *asst, const Json *calls, char (*synth_ids)[32], size_t *rem,
                                       bool *budget_hit)
{
  Json *c = json_new_container(JSON_OBJECT, asst->n, rem, budget_hit);
  if (!c)
    return NULL;
  for (size_t k = 0; k < asst->n; k++)
  {
    Json *val = NULL;
    if (asst->item[k] == calls)
    {
      val = json_new_container(JSON_ARRAY, calls->n, rem, budget_hit);
      for (size_t q = 0; val && q < calls->n; q++)
      {
        val->item[q] = synth_ids[q][0]
                           ? clone_call_with_id(calls->item[q], synth_ids[q], strlen(synth_ids[q]), rem, budget_hit)
                           : json_clone_within(calls->item[q], rem, budget_hit);
        if (!val->item[q])
          json_free(val), val = NULL;
        else
          val->n = q + 1;
      }
    }
    else
      val = json_clone_within(asst->item[k], rem, budget_hit);
    if (!json_obj_put(c, asst->key[k], asst->klen[k], val, rem, budget_hit))
      return json_free(c), NULL;
  }
  return c;
}

static Json *make_orphan_msg(const char *cid, size_t clen, const char *fn_name, size_t fn_len, size_t *rem,
                             bool *budget_hit)
{
  Json *o = json_new_container(JSON_OBJECT, fn_len ? 4u : 3u, rem, budget_hit);
  if (!o)
    return NULL;
  if (!json_obj_put(o, "role", 4, json_new_string("tool", 4, rem, budget_hit), rem, budget_hit) ||
      !json_obj_put(o, "tool_call_id", 12, json_new_string(cid, clen, rem, budget_hit), rem, budget_hit) ||
      (fn_len && !json_obj_put(o, "name", 4, json_new_string(fn_name, fn_len, rem, budget_hit), rem, budget_hit)) ||
      !json_obj_put(o, "content", 7, json_new_string(LOOP_ORPHAN_TEXT, strlen(LOOP_ORPHAN_TEXT), rem, budget_hit), rem,
                    budget_hit))
    return json_free(o), NULL;
  return o;
}

static bool push_synth(LoopFillView *v, size_t *scap, Json *node)
{
  if (v->n_synth == *scap)
  {
    Json **sp = realloc(v->synth, (*scap) * 2 * sizeof *sp);
    if (!sp)
      return false;
    v->synth = sp, *scap *= 2;
  }
  v->synth[v->n_synth++] = node;
  return true;
}

void loop_fill_view_destroy(LoopFillView *v)
{
  if (!v)
    return;
  for (size_t i = 0; i < v->n_synth; i++)
    json_free(v->synth[i]);
  free(v->synth), free(v->msg_items), free(v->body_items);
  memset(v, 0, sizeof *v);
}

/* shallow overlay of body with synthetic orphan tool-result Json nodes: zero serialization/reparsing of body */
bool loop_fill_view_create(const Json *body, size_t budget, LoopFillView *v, char err[OSMOS_ERR])
{
  memset(v, 0, sizeof *v);
  const Json *ms = json_get(body, "messages");
  if (!ms || ms->type != JSON_ARRAY || body->type != JSON_OBJECT)
    return osmos_fail(err, "messages: an array");
  size_t rem = budget ? budget : API_TREE_MAX;
  bool budget_hit = false;
  size_t mcap = ms->n + 16, mn = 0, scap = 16, synth_seq = 0;
  v->msg_items = malloc(mcap * sizeof *v->msg_items);
  v->synth = malloc(scap * sizeof *v->synth);
  v->body_items = malloc((body->n ? body->n : 1) * sizeof *v->body_items);
  if (!v->msg_items || !v->synth || !v->body_items)
    return loop_fill_view_destroy(v), osmos_fail(err, "out of memory (the orphans' results)");
  for (size_t i = 0; i < ms->n; i++)
  {
    const Json *c = loop_calls_of(ms->item[i]);
    const size_t end = c ? loop_tool_run_end(ms, i) : i + 1;
    const size_t span = end - i;
    if (mn + span > mcap)
    {
      size_t nc = mcap * 2;
      while (nc < mn + span)
        nc *= 2;
      Json **p = realloc(v->msg_items, nc * sizeof *p);
      if (!p)
        return loop_fill_view_destroy(v), osmos_fail(err, "out of memory (the orphans' results)");
      v->msg_items = p, mcap = nc;
    }
    const size_t asst_slot = mn;
    for (size_t t = i; t < end; t++)
      v->msg_items[mn++] = ms->item[t];
    if (!c)
      continue;
    size_t stk[LOOP_STACK_CALLS], *map = NULL;
    if (!loop_match_calls(ms, i, end, c, stk, &map, NULL))
      return loop_fill_view_destroy(v), osmos_fail(err, "out of memory (the orphans' results)");
    char (*synth_ids)[32] = NULL;
    bool need_asst_clone = false;
    for (size_t q = 0; q < c->n; q++)
    {
      if (map[q] != SIZE_MAX)
        continue;
      const char *cid = "";
      size_t clen = 0;
      call_id_bytes(c->item[q], &cid, &clen);
      if (!clen && c->item[q] && c->item[q]->type == JSON_OBJECT)
      {
        if (!synth_ids)
        {
          synth_ids = calloc(c->n, sizeof *synth_ids);
          if (!synth_ids)
          {
            if (map != stk)
              free(map);
            return loop_fill_view_destroy(v), osmos_fail(err, "out of memory (the orphans' results)");
          }
        }
        do
          snprintf(synth_ids[q], sizeof synth_ids[q], "osmos_orphan_%zu", synth_seq++);
        while (call_id_taken(c, synth_ids[q], strlen(synth_ids[q])));
        need_asst_clone = true;
      }
    }
    if (need_asst_clone)
    {
      Json *ca = clone_asst_with_synth_ids(ms->item[i], c, synth_ids, &rem, &budget_hit);
      if (!ca || !push_synth(v, &scap, ca))
      {
        json_free(ca);
        free(synth_ids);
        if (map != stk)
          free(map);
        return loop_fill_view_destroy(v),
               osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory (the orphans' results)");
      }
      v->msg_items[asst_slot] = ca;
    }
    for (size_t q = 0; q < c->n; q++)
    {
      if (map[q] != SIZE_MAX)
        continue;
      const char *cid = "", *fn_name = "";
      size_t clen = 0, fn_len = 0;
      if (synth_ids && synth_ids[q][0])
        cid = synth_ids[q], clen = strlen(cid);
      else
        call_id_bytes(c->item[q], &cid, &clen);
      call_name_bytes(c->item[q], &fn_name, &fn_len);
      Json *smsg = make_orphan_msg(cid, clen, fn_name, fn_len, &rem, &budget_hit);
      if (!smsg)
      {
        free(synth_ids);
        if (map != stk)
          free(map);
        return loop_fill_view_destroy(v),
               osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory (the orphans' results)");
      }
      if (mn == mcap)
      {
        Json **mp = realloc(v->msg_items, mcap * 2 * sizeof *mp);
        if (!mp)
        {
          json_free(smsg);
          free(synth_ids);
          if (map != stk)
            free(map);
          return loop_fill_view_destroy(v), osmos_fail(err, "out of memory (the orphans' results)");
        }
        v->msg_items = mp, mcap *= 2;
      }
      if (!push_synth(v, &scap, smsg))
      {
        json_free(smsg);
        free(synth_ids);
        if (map != stk)
          free(map);
        return loop_fill_view_destroy(v), osmos_fail(err, "out of memory (the orphans' results)");
      }
      v->msg_items[mn++] = smsg;
    }
    free(synth_ids);
    if (map != stk)
      free(map);
    i = end - 1;
  }
  v->messages = (Json){.type = JSON_ARRAY, .n = mn, .item = v->msg_items};
  v->body = *body;
  v->body.item = v->body_items;
  for (size_t k = 0; k < body->n; k++)
    v->body_items[k] = body->item[k] == ms ? &v->messages : body->item[k];
  return true;
}

static void ids(JsonBuf *b, char (*list)[LOOP_ID_MAX], unsigned n)
{
  json_puts(b, "[");
  for (unsigned i = 0; i < n && i < LOOP_IDS; i++)
    json_puts(b, i ? ", " : ""), json_dump_string(b, list[i], strlen(list[i]));
  json_puts(b, "]");
}

void loop_json_obj(JsonBuf *b, const Loop *l)
{
  char t[192];
  snprintf(t, sizeof t,
           "{\"turns_without_call\": %u, \"assistant_repeats\": %u, \"prompt_repeats\": %u, "
           "\"repeated_call\": {\"name\": ",
           l->turns_without_call, l->assistant_repeats, l->prompt_repeats);
  json_puts(b, t), json_dump_string(b, l->repeat_name, strlen(l->repeat_name));
  snprintf(t, sizeof t, ", \"count\": %u}, \"unchanged_repeats\": %u, \"orphan_calls\": ", l->repeat_count,
           l->unchanged_repeats);
  json_puts(b, t), ids(b, (char (*)[LOOP_ID_MAX])l->orphan_calls, l->n_orphan_calls);
  json_puts(b, ", \"orphan_results\": "), ids(b, (char (*)[LOOP_ID_MAX])l->orphan_results, l->n_orphan_results);
  snprintf(t, sizeof t, ", \"orphans_filled\": %s, \"stuck\": %s}", l->filled ? "true" : "false",
           l->stuck ? "true" : "false");
  json_puts(b, t);
}

void loop_header(char *out, size_t cap, const Loop *l)
{
  char name[LOOP_NAME_MAX];
  size_t k = 0;
  for (const char *p = l->repeat_name; *p && k + 1 < sizeof name; p++)
    if (*p > ' ' && *p < 127 && *p != ';' && *p != ',')
      name[k++] = *p;
  name[k] = 0;
  snprintf(out, cap,
           "turns-without-call=%u; assistant-repeats=%u; prompt-repeats=%u; repeated-call=%u%s%s; "
           "unchanged-repeats=%u; orphan-calls=%u; orphan-results=%u; orphans-filled=%d; stuck=%d",
           l->turns_without_call, l->assistant_repeats, l->prompt_repeats, l->repeat_count, k ? " " : "", name,
           l->unchanged_repeats, l->n_orphan_calls, l->n_orphan_results, l->filled, l->stuck);
}
