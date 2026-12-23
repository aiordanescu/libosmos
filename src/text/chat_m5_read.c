/* Mistral 5 (v15.jinja) message validation, turn aggregation, and tool-group reordering (chat_m5_impl.h) */
#include <stdlib.h>
#include <string.h>

#include "chat_m5_impl.h"
#include "osmos/text/chat_part.h"

void m5chat_agg_free(M5AggMsg *a, size_t n)
{
  for (size_t i = 0; i < n; i++)
  {
    for (size_t j = 0; j < a[i].nc; j++)
      if (a[i].chunks[j].owned)
        free((char *)a[i].chunks[j].p);
    free(a[i].chunks);
    free(a[i].calls);
  }
  free(a);
}

static bool push_chunk(M5AggMsg *m, M5Chunk c)
{
  if (m->nc == m->cap_c)
  {
    const size_t nc = m->cap_c ? m->cap_c * 2 : 8;
    M5Chunk *p = realloc(m->chunks, nc * sizeof *p);
    if (!p)
      return false;
    m->chunks = p, m->cap_c = nc;
  }
  m->chunks[m->nc++] = c;
  return true;
}

static bool push_call(M5AggMsg *m, const Json *tc)
{
  if (m->n_calls == m->cap_calls)
  {
    const size_t nc = m->cap_calls ? m->cap_calls * 2 : 4;
    const Json **p = realloc(m->calls, nc * sizeof *p);
    if (!p)
      return false;
    m->calls = p, m->cap_calls = nc;
  }
  m->calls[m->n_calls++] = tc;
  return true;
}

static int role_of(const Json *msg, char err[OSMOS_ERR])
{
  if (!msg || msg->type != JSON_OBJECT)
    return osmos_fail(err, "each message must be an object"), 0;
  const Json *r = json_get(msg, "role");
  if (is_jstr(r, "system") || is_jstr(r, "developer"))
    return M5_R_SYS;
  if (is_jstr(r, "user"))
    return M5_R_USER;
  if (is_jstr(r, "assistant"))
    return M5_R_ASST;
  if (is_jstr(r, "tool"))
    return M5_R_TOOL;
  return osmos_fail(err, "Only user, assistant, system and tool roles are supported"), 0;
}

static bool transition_ok(int prev, int next)
{
  if (prev == M5_R_SYS)
    return next == M5_R_USER || next == M5_R_ASST || next == M5_R_SYS;
  if (prev == M5_R_USER)
    return next == M5_R_ASST || next == M5_R_SYS || next == M5_R_USER;
  if (prev == M5_R_ASST)
    return next == M5_R_ASST || next == M5_R_USER || next == M5_R_TOOL || next == M5_R_SYS;
  return prev == M5_R_TOOL && (next == M5_R_ASST || next == M5_R_TOOL || next == M5_R_USER || next == M5_R_SYS);
}

static const Json *str_field(const Json *o, const char *k)
{
  const Json *v = json_get(o, k);
  return v && v->type == JSON_STRING && v->len ? v : NULL;
}

/* flush pending msg text parts into agg's text buffer, joining different messages with "\n\n" */
static bool flush_texts(M5AggMsg *agg, JsonBuf *tb, char err[OSMOS_ERR])
{
  if (!tb->n)
    return true;
  if (tb->oom)
    return osmos_fail(err, "out of memory");
  char *copy = malloc(tb->n + 1);
  if (!copy)
    return osmos_fail(err, "out of memory");
  memcpy(copy, tb->p, tb->n + 1);
  if (!push_chunk(agg, (M5Chunk){M5_CK_TEXT, copy, tb->n, true, true}))
    return free(copy), osmos_fail(err, "out of memory");
  tb->n = 0;
  return true;
}

/* append one message's reasoning + content + tool_calls into an aggregated group (matches v15.jinja lines 159-225) */
static bool append_msg(M5AggMsg *agg, const Json *msg, const Json *bmsg, JsonBuf *tb, char err[OSMOS_ERR])
{
  const Json *r = json_get(msg, "reasoning_content"), *br = json_get(bmsg, "reasoning_content");
  if (!r || r->type == JSON_NULL)
    r = json_get(msg, "reasoning"), br = json_get(bmsg, "reasoning");
  if (r && r->type != JSON_NULL && r->type != JSON_STRING)
    return osmos_fail(err, "reasoning must be a string");
  const Json *c = json_get(msg, "content"), *bc = json_get(bmsg, "content");
  if (r && r->type == JSON_STRING && br && br->type == JSON_STRING && br->len)
  {
    if (c && c->type == JSON_ARRAY)
      for (size_t i = 0; i < c->n; i++)
        if (c->item[i]->type == JSON_OBJECT && is_jstr(json_get(c->item[i], "type"), "thinking"))
          return osmos_fail(err, "Message cannot have both thinking chunks in content and reasoning");
    if (!flush_texts(agg, tb, err) || !push_chunk(agg, (M5Chunk){M5_CK_THINK, r->s, r->len, false, true}))
      return osmos_fail(err, "out of memory");
  }
  if (c && c->type == JSON_STRING)
  {
    if (bc && bc->type == JSON_STRING && bc->len)
    {
      if (tb->n)
        json_puts(tb, "\n\n");
      json_put(tb, c->s, c->len);
    }
  }
  else if (c && c->type == JSON_ARRAY)
  {
    JsonBuf mt = {0};
    const size_t bn = bc && bc->type == JSON_ARRAY ? bc->n : 0;
    for (size_t i = 0; i < c->n; i++)
    {
      const Json *blk = c->item[i], *bblk = i < bn ? bc->item[i] : blk;
      if (blk->type != JSON_OBJECT)
        return free(mt.p), osmos_fail(err, "each content chunk must be an object");
      const Json *ty = json_get(bblk, "type");
      if (chat_part_is_text(bblk))
      {
        const Json *tx = json_get(blk, "text"), *btx = json_get(bblk, "text");
        if (!tx || tx->type != JSON_STRING)
          return free(mt.p), osmos_fail(err, "text chunk missing string text");
        if (btx && btx->type == JSON_STRING && btx->len)
          json_put(&mt, tx->s, tx->len);
      }
      else
      {
        if (mt.oom)
          return free(mt.p), osmos_fail(err, "out of memory");
        if (mt.n)
        {
          if (tb->n)
            json_puts(tb, "\n\n");
          json_put(tb, mt.p, mt.n);
          mt.n = 0;
        }
        if (!flush_texts(agg, tb, err))
          return free(mt.p), false;
        if (chat_part_is_image(bblk))
        {
          if (!push_chunk(agg, (M5Chunk){M5_CK_IMG, M5CHAT_IMAGE_PAD, strlen(M5CHAT_IMAGE_PAD), false, true}))
            return free(mt.p), osmos_fail(err, "out of memory");
        }
        else if (is_jstr(ty, "thinking"))
        {
          const Json *th = json_get(blk, "thinking");
          if (!th || th->type != JSON_STRING)
            return free(mt.p), osmos_fail(err, "thinking chunk missing string thinking");
          const Json *cl = json_get(bblk, "closed");
          const bool closed = !cl || cl->type != JSON_FALSE;
          if (!push_chunk(agg, (M5Chunk){M5_CK_THINK, th->s, th->len, false, closed}))
            return free(mt.p), osmos_fail(err, "out of memory");
        }
        else
          return free(mt.p), osmos_fail(err, "unsupported content chunk type");
      }
    }
    if (mt.oom)
      return free(mt.p), osmos_fail(err, "out of memory");
    if (mt.n)
    {
      if (tb->n)
        json_puts(tb, "\n\n");
      json_put(tb, mt.p, mt.n);
    }
    free(mt.p);
  }
  else if (c && c->type != JSON_NULL)
    return osmos_fail(err, "message content must be a string, array, or null");

  const Json *tcs = json_get(msg, "tool_calls");
  if (tcs && tcs->type != JSON_NULL)
  {
    if (tcs->type != JSON_ARRAY)
      return osmos_fail(err, "tool_calls must be an array");
    for (size_t i = 0; i < tcs->n; i++)
      if (!push_call(agg, tcs->item[i]))
        return osmos_fail(err, "out of memory");
  }
  return true;
}

/* reorder tool group [g0..g1) to match preceding assistant's pending call IDs (v15.jinja lines 123-157) */
static bool order_tools(const Json *branch, size_t g0, size_t g1, const Json *const *pcalls, size_t np, size_t *ord,
                        char err[OSMOS_ERR])
{
  const size_t nt = g1 - g0;
  if (nt != np)
    return osmos_fail(err, "Tool result count (%zu) does not match pending tool calls (%zu)", nt, np);
  bool *used = calloc(np ? np : 1, sizeof *used);
  size_t *slot = malloc(nt * sizeof *slot);
  if (!used || !slot)
    return free(used), free(slot), osmos_fail(err, "out of memory");
  for (size_t t = 0; t < nt; t++)
  {
    const Json *bm = branch->item[g0 + t];
    const Json *tid = str_field(bm, "tool_call_id");
    if (!tid)
      tid = str_field(bm, "call_id");
    if (!tid)
      return free(used), free(slot), osmos_fail(err, "Tool message must have a call_id or tool_call_id.");
    size_t match = SIZE_MAX;
    for (size_t k = 0; k < np; k++)
    {
      const Json *cid = str_field(pcalls[k], "id");
      if (cid && cid->len == tid->len && !memcmp(cid->s, tid->s, tid->len))
      {
        match = k;
        break;
      }
    }
    if (match == SIZE_MAX)
      return free(used), free(slot), osmos_fail(err, "Unexpected tool call id in tool results");
    if (used[match])
      return free(used), free(slot), osmos_fail(err, "Duplicate tool call id in tool results");
    used[match] = true;
    slot[t] = match;
  }
  for (size_t t = 0; t < nt; t++)
    ord[t] = t;
  for (size_t i = 1; i < nt; i++)
  {
    const size_t key = ord[i];
    size_t j = i;
    while (j && slot[ord[j - 1]] > slot[key])
      ord[j] = ord[j - 1], j--;
    ord[j] = key;
  }
  free(used), free(slot);
  return true;
}

M5AggMsg *m5chat_read(const Json *messages, const Json *branch, size_t *na_out, char err[OSMOS_ERR])
{
  *na_out = 0;
  if (messages->n == 1)
  {
    const int r0 = role_of(branch->item[0], err);
    if (!r0)
      return NULL;
    if (r0 != M5_R_USER && r0 != M5_R_SYS)
      return osmos_fail(err, "Conversation must start with a user message or system message"), NULL;
  }
  M5AggMsg *agg = calloc(messages->n, sizeof *agg);
  const Json **pend_bcalls = NULL;
  size_t na = 0, n_pend = 0;
  if (!agg)
    return osmos_fail(err, "out of memory"), NULL;

  bool ok = true;
  int prev_role = 0;
  for (size_t i = 0; ok && i < messages->n;)
  {
    const int r = role_of(branch->item[i], err);
    if (!r)
    {
      ok = false;
      break;
    }
    if (!prev_role)
    {
      if (r != M5_R_USER && r != M5_R_SYS && r != M5_R_ASST)
      {
        ok = osmos_fail(err, "Conversation must start with a user, system or assistant message");
        break;
      }
    }
    else if (!transition_ok(prev_role, r))
    {
      ok = osmos_fail(err, "Unexpected role transition in conversation");
      break;
    }
    size_t j = i + 1;
    if (r != M5_R_SYS)
      while (j < messages->n && role_of(branch->item[j], NULL) == r)
        j++;
    if (r == M5_R_TOOL)
    {
      size_t *ord = malloc((j - i) * sizeof *ord);
      if (!ord)
        ok = osmos_fail(err, "out of memory");
      else if (order_tools(branch, i, j, pend_bcalls, n_pend, ord, err))
      {
        for (size_t k = 0; ok && k < j - i; k++)
        {
          const Json *tc = json_get(messages->item[i + ord[k]], "content");
          if (!tc || !(tc->type == JSON_STRING || (tc->type == JSON_ARRAY && tc->n)))
          {
            ok = osmos_fail(err, "tool message contents must have non-empty content");
            break;
          }
          JsonBuf tb = {0};
          agg[na].role = M5_R_TOOL;
          ok = append_msg(&agg[na], messages->item[i + ord[k]], branch->item[i + ord[k]], &tb, err) &&
               flush_texts(&agg[na], &tb, err);
          free(tb.p);
          na++;
        }
      }
      else
        ok = false;
      free(ord);
      free(pend_bcalls), pend_bcalls = NULL, n_pend = 0;
    }
    else
    {
      JsonBuf tb = {0};
      agg[na].role = r;
      for (size_t k = i; ok && k < j; k++)
        ok = append_msg(&agg[na], messages->item[k], branch->item[k], &tb, err);
      if (ok)
        ok = flush_texts(&agg[na], &tb, err);
      free(tb.p);
      free(pend_bcalls), pend_bcalls = NULL, n_pend = 0;
      if (ok && r == M5_R_ASST && j < messages->n && role_of(branch->item[j], NULL) == M5_R_TOOL)
      {
        size_t cap = 0;
        for (size_t k = i; ok && k < j; k++)
        {
          const Json *tcs = json_get(branch->item[k], "tool_calls");
          if (tcs && tcs->type == JSON_ARRAY)
            for (size_t c = 0; c < tcs->n; c++)
            {
              if (n_pend == cap)
              {
                const size_t nc = cap ? cap * 2 : 4;
                const Json **p = realloc(pend_bcalls, nc * sizeof *p);
                if (!p)
                {
                  ok = osmos_fail(err, "out of memory");
                  break;
                }
                pend_bcalls = p, cap = nc;
              }
              pend_bcalls[n_pend++] = tcs->item[c];
            }
        }
      }
      na++;
    }
    prev_role = r;
    i = j;
  }
  free(pend_bcalls);
  if (!ok)
    return m5chat_agg_free(agg, na), NULL;
  *na_out = na;
  return agg;
}

bool m5chat_message_order(const Json *messages, size_t *order, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!messages || messages->type != JSON_ARRAY || (!order && messages->n))
    return true;
  for (size_t i = 0; i < messages->n; i++)
    order[i] = i;
  const Json **pend_calls = NULL;
  size_t n_pend = 0;
  bool ok = true;
  for (size_t i = 0; ok && i < messages->n;)
  {
    const int r = role_of(messages->item[i], NULL);
    if (!r)
      break;
    size_t j = i + 1;
    if (r != M5_R_SYS)
      while (j < messages->n && role_of(messages->item[j], NULL) == r)
        j++;
    if (r == M5_R_TOOL)
    {
      size_t *ord = malloc((j - i) * sizeof *ord);
      if (!ord)
        ok = osmos_fail(err, "out of memory");
      else
      {
        char oerr[OSMOS_ERR] = "";
        if (order_tools(messages, i, j, pend_calls, n_pend, ord, oerr))
        {
          for (size_t k = 0; k < j - i; k++)
            order[i + k] = i + ord[k];
        }
        else if (!strcmp(oerr, "out of memory"))
          ok = osmos_fail(err, "out of memory");
        free(ord);
      }
      free(pend_calls), pend_calls = NULL, n_pend = 0;
    }
    else
    {
      free(pend_calls), pend_calls = NULL, n_pend = 0;
      if (r == M5_R_ASST && j < messages->n && role_of(messages->item[j], NULL) == M5_R_TOOL)
      {
        size_t cap = 0;
        for (size_t k = i; ok && k < j; k++)
        {
          const Json *tcs = json_get(messages->item[k], "tool_calls");
          if (tcs && tcs->type == JSON_ARRAY)
            for (size_t c = 0; c < tcs->n; c++)
            {
              if (n_pend == cap)
              {
                const size_t nc = cap ? cap * 2 : 4;
                const Json **p = realloc(pend_calls, nc * sizeof *p);
                if (!p)
                {
                  ok = osmos_fail(err, "out of memory");
                  break;
                }
                pend_calls = p, cap = nc;
              }
              pend_calls[n_pend++] = tcs->item[c];
            }
        }
      }
    }
    i = j;
  }
  free(pend_calls);
  return ok;
}
