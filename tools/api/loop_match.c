/* O((C + T) log C) indexed tool-call / tool-result matcher with length-safe IDs (loop_impl.h) */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "loop_impl.h"

bool loop_str_field(const Json *o, const char *key, const char **s_out, size_t *len_out)
{
  const Json *v = json_get(o, key);
  if (!v || v->type != JSON_STRING || !v->len)
    return *s_out = NULL, *len_out = 0, false;
  *s_out = v->s, *len_out = v->len;
  return true;
}

bool loop_is_role(const Json *m, const char *role)
{
  const char *s = NULL;
  size_t len = 0;
  const size_t rlen = strlen(role);
  return loop_str_field(m, "role", &s, &len) && len == rlen && !memcmp(s, role, rlen);
}

const Json *loop_calls_of(const Json *m)
{
  const Json *c = loop_is_role(m, "assistant") ? json_get(m, "tool_calls") : NULL;
  return c && c->type == JSON_ARRAY && c->n ? c : NULL;
}

void loop_keep_bytes(char (*list)[LOOP_ID_MAX], unsigned *n, const char *s, size_t len)
{
  if (*n < LOOP_IDS)
  {
    const size_t copy = s ? (len < LOOP_ID_MAX - 1 ? len : LOOP_ID_MAX - 1) : 0;
    for (size_t i = 0; i < copy; i++)
      list[*n][i] = s[i] ? s[i] : '?';
    list[*n][copy] = 0;
  }
  (*n)++;
}

typedef struct CallKey
{
  const char *s;
  size_t len;
  size_t q;
} CallKey;

typedef struct IdGroup
{
  const char *s;
  size_t len;
  size_t cur;
  size_t end;
} IdGroup;

static int cmp_bytes(const char *a, size_t al, const char *b, size_t bl)
{
  const size_t m = al < bl ? al : bl;
  const int d = m ? memcmp(a, b, m) : 0;
  return d ? d : (al < bl ? -1 : al > bl ? 1 : 0);
}

static int cmp_call_key(const void *pa, const void *pb)
{
  const CallKey *a = pa, *b = pb;
  const int d = cmp_bytes(a->s, a->len, b->s, b->len);
  return d ? d : (a->q < b->q ? -1 : a->q > b->q ? 1 : 0);
}

static IdGroup *find_group(IdGroup *groups, size_t n_grp, const char *s, size_t len)
{
  size_t lo = 0, hi = n_grp;
  while (lo < hi)
  {
    const size_t mid = lo + (hi - lo) / 2;
    const int d = cmp_bytes(groups[mid].s, groups[mid].len, s, len);
    if (d == 0)
      return &groups[mid];
    if (d < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  return NULL;
}

/* maps each call q -> answering tool message index (or SIZE_MAX if orphaned); exact non-empty (bytes, len) match
   first (lowest unmatched q on duplicate IDs), then monotonic positional fallback */
bool loop_match_calls(const Json *ms, size_t i, size_t end, const Json *c, size_t stk[LOOP_STACK_CALLS],
                      size_t **map_out, Loop *l)
{
  size_t *map = c->n <= LOOP_STACK_CALLS ? stk : malloc(c->n * sizeof *map);
  if (!map)
    return false;
  for (size_t q = 0; q < c->n; q++)
    map[q] = SIZE_MAX;
  if (i + 1 >= end)
    return *map_out = map, true;
  CallKey kstk[LOOP_STACK_CALLS];
  IdGroup gstk[LOOP_STACK_CALLS];
  CallKey *keys = c->n <= LOOP_STACK_CALLS ? kstk : malloc(c->n * sizeof *keys);
  IdGroup *groups = c->n <= LOOP_STACK_CALLS ? gstk : malloc(c->n * sizeof *groups);
  if (!keys || !groups)
  {
    if (keys != kstk)
      free(keys);
    if (groups != gstk)
      free(groups);
    if (map != stk)
      free(map);
    return false;
  }
  size_t n_id = 0;
  for (size_t q = 0; q < c->n; q++)
  {
    const char *cid = NULL;
    size_t clen = 0;
    if (loop_str_field(c->item[q], "id", &cid, &clen))
      keys[n_id++] = (CallKey){cid, clen, q};
  }
  if (n_id > 1)
    qsort(keys, n_id, sizeof *keys, cmp_call_key);
  size_t n_grp = 0;
  for (size_t k = 0; k < n_id;)
  {
    size_t stop = k + 1;
    while (stop < n_id && cmp_bytes(keys[k].s, keys[k].len, keys[stop].s, keys[stop].len) == 0)
      stop++;
    groups[n_grp++] = (IdGroup){keys[k].s, keys[k].len, k, stop};
    k = stop;
  }
  size_t next_any = 0, next_noid = 0;
  for (size_t t = i + 1; t < end; t++)
  {
    const char *rid = NULL;
    size_t rlen = 0;
    const bool has_rid = loop_tool_id(ms->item[t], &rid, &rlen);
    bool found = false;
    if (has_rid && n_grp)
    {
      IdGroup *g = find_group(groups, n_grp, rid, rlen);
      if (g)
      {
        while (g->cur < g->end && map[keys[g->cur].q] != SIZE_MAX)
          g->cur++;
        if (g->cur < g->end)
          map[keys[g->cur].q] = t, g->cur++, found = true;
      }
    }
    if (!found)
    {
      if (!has_rid)
      {
        while (next_any < c->n && map[next_any] != SIZE_MAX)
          next_any++;
        if (next_any < c->n)
          map[next_any] = t, next_any++, found = true;
      }
      else
      {
        const char *ds = NULL;
        size_t dl = 0;
        while (next_noid < c->n && (map[next_noid] != SIZE_MAX || loop_str_field(c->item[next_noid], "id", &ds, &dl)))
          next_noid++;
        if (next_noid < c->n)
          map[next_noid] = t, next_noid++, found = true;
      }
    }
    if (!found && l)
      loop_keep_bytes(l->orphan_results, &l->n_orphan_results, rid, rlen);
  }
  if (keys != kstk)
    free(keys);
  if (groups != gstk)
    free(groups);
  *map_out = map;
  return true;
}
