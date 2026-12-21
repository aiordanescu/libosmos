#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "osmos/err.h"
#include "osmos/text/chat_m5.h"

/* Mistral 5 (v15.jinja) chat prompt renderer (osmos/text/chat_m5.h) */

enum { R_SYS = 1, R_USER = 2, R_ASST = 3, R_TOOL = 4 };
enum { CK_TEXT = 1, CK_THINK = 2, CK_IMG = 3 };

typedef struct Chunk
{
  int kind;
  const char *p;
  size_t n;
  bool owned;  /* true when p was heap-allocated by joining consecutive text parts */
  bool closed; /* CK_THINK: whether to emit [/THINK] (default true) */
} Chunk;

typedef struct AggMsg
{
  int role;
  Chunk *chunks;
  size_t nc, cap_c;
  const Json **calls;
  size_t n_calls, cap_calls;
} AggMsg;

static void agg_free(AggMsg *a, size_t n)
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

static bool push_chunk(AggMsg *m, Chunk c)
{
  if (m->nc == m->cap_c)
  {
    const size_t nc = m->cap_c ? m->cap_c * 2 : 8;
    Chunk *p = realloc(m->chunks, nc * sizeof *p);
    if (!p)
      return false;
    m->chunks = p, m->cap_c = nc;
  }
  m->chunks[m->nc++] = c;
  return true;
}

static bool push_call(AggMsg *m, const Json *tc)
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
    return R_SYS;
  if (is_jstr(r, "user"))
    return R_USER;
  if (is_jstr(r, "assistant"))
    return R_ASST;
  if (is_jstr(r, "tool"))
    return R_TOOL;
  return osmos_fail(err, "Only user, assistant, system and tool roles are supported"), 0;
}

static bool transition_ok(int prev, int next)
{
  if (prev == R_SYS)
    return next == R_USER || next == R_ASST || next == R_SYS;
  if (prev == R_USER)
    return next == R_ASST || next == R_SYS || next == R_USER;
  if (prev == R_ASST)
    return next == R_ASST || next == R_USER || next == R_TOOL || next == R_SYS;
  return prev == R_TOOL && (next == R_ASST || next == R_TOOL || next == R_USER || next == R_SYS);
}

static const Json *str_field(const Json *o, const char *k)
{
  const Json *v = json_get(o, k);
  return v && v->type == JSON_STRING && v->len ? v : NULL;
}

/* flush pending msg text parts into agg's text buffer, joining different messages with "\n\n" */
static bool flush_texts(AggMsg *agg, JsonBuf *tb, char err[OSMOS_ERR])
{
  if (!tb->n)
    return true;
  if (tb->oom)
    return osmos_fail(err, "out of memory");
  char *copy = malloc(tb->n + 1);
  if (!copy)
    return osmos_fail(err, "out of memory");
  memcpy(copy, tb->p, tb->n + 1);
  if (!push_chunk(agg, (Chunk){CK_TEXT, copy, tb->n, true, true}))
    return free(copy), osmos_fail(err, "out of memory");
  tb->n = 0;
  return true;
}

/* append one message's reasoning + content + tool_calls into an aggregated group (matches v15.jinja lines 159-225) */
static bool append_msg(AggMsg *agg, const Json *msg, const Json *bmsg, JsonBuf *tb, char err[OSMOS_ERR])
{
  const Json *r = json_get(msg, "reasoning_content");
  const Json *br = json_get(bmsg, "reasoning_content");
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
    if (!flush_texts(agg, tb, err) || !push_chunk(agg, (Chunk){CK_THINK, r->s, r->len, false, true}))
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
      if (is_jstr(ty, "text"))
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
        if (is_jstr(ty, "image") || is_jstr(ty, "image_url"))
        {
          if (!push_chunk(agg, (Chunk){CK_IMG, M5CHAT_IMAGE_PAD, strlen(M5CHAT_IMAGE_PAD), false, true}))
            return free(mt.p), osmos_fail(err, "out of memory");
        }
        else if (is_jstr(ty, "thinking"))
        {
          const Json *th = json_get(blk, "thinking");
          if (!th || th->type != JSON_STRING)
            return free(mt.p), osmos_fail(err, "thinking chunk missing string thinking");
          const Json *cl = json_get(bblk, "closed");
          const bool closed = !cl || cl->type != JSON_FALSE;
          if (!push_chunk(agg, (Chunk){CK_THINK, th->s, th->len, false, closed}))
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

static bool emit_content(JsonBuf *out, const AggMsg *m, bool allow_think, bool allow_img, char err[OSMOS_ERR])
{
  for (size_t i = 0; i < m->nc; i++)
  {
    if (m->chunks[i].kind == CK_THINK && !allow_think)
      return osmos_fail(err, "thinking chunks are only supported in assistant messages");
    if (m->chunks[i].kind == CK_IMG && !allow_img)
      return osmos_fail(err, "image chunks are only supported in user and tool messages");
  }
  /* v15.jinja trailing single-image-first reordering: 1 image after >=1 non-empty text blocks and nothing after */
  size_t img_idx = SIZE_MAX, n_text = 0;
  bool reorder = allow_img;
  for (size_t i = 0; reorder && i < m->nc; i++)
  {
    if (m->chunks[i].kind == CK_TEXT)
    {
      if (m->chunks[i].n)
      {
        if (img_idx != SIZE_MAX)
          reorder = false;
        else
          n_text++;
      }
    }
    else if (m->chunks[i].kind == CK_IMG && img_idx == SIZE_MAX)
      img_idx = i;
    else
      reorder = false;
  }
  if (reorder && img_idx != SIZE_MAX && n_text > 0)
  {
    json_puts(out, M5CHAT_IMAGE_PAD);
    for (size_t i = 0; i < m->nc; i++)
      if (m->chunks[i].kind == CK_TEXT)
        json_put(out, m->chunks[i].p, m->chunks[i].n);
    return true;
  }
  for (size_t i = 0; i < m->nc; i++)
  {
    const Chunk *ck = &m->chunks[i];
    if (ck->kind == CK_TEXT)
      json_put(out, ck->p, ck->n);
    else if (ck->kind == CK_IMG)
      json_puts(out, M5CHAT_IMAGE_PAD);
    else
    {
      json_puts(out, M5CHAT_THINK);
      json_put(out, ck->p, ck->n);
      if (ck->closed)
        json_puts(out, M5CHAT_THINK_END);
    }
  }
  return true;
}

static bool emit_tools(JsonBuf *out, const Json *tools, char err[OSMOS_ERR])
{
  if (!tools || tools->type == JSON_NULL || (tools->type == JSON_ARRAY && !tools->n))
    return true;
  if (tools->type != JSON_ARRAY)
    return osmos_fail(err, "tools must be an array");
  json_puts(out, M5CHAT_TOOLS "[");
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!t || t->type != JSON_OBJECT)
      return osmos_fail(err, "each tool must be an object");
    const Json *fn = json_get(t, "function");
    if (!fn || fn->type != JSON_OBJECT)
      return osmos_fail(err, "tool missing function object");
    const Json *nm = json_get(fn, "name");
    if (!nm || nm->type != JSON_STRING || !nm->len)
      return osmos_fail(err, "tool function missing name");
    const Json *ty = json_get(t, "type");
    if (ty && ty->type != JSON_STRING)
      return osmos_fail(err, "tool type must be a string");
    const Json *desc = json_get(fn, "description");
    if (desc && desc->type != JSON_STRING && desc->type != JSON_NULL)
      return osmos_fail(err, "tool description must be a string");
    const Json *params = json_get(fn, "parameters");
    if (i)
      json_puts(out, ", ");
    json_puts(out, "{\"type\": ");
    if (ty)
      json_dump_string(out, ty->s, ty->len);
    else
      json_puts(out, "\"function\"");
    json_puts(out, ", \"function\": {\"name\": ");
    json_dump_string(out, nm->s, nm->len);
    json_puts(out, ", \"description\": ");
    if (desc && desc->type == JSON_STRING)
      json_dump_string(out, desc->s, desc->len);
    else
      json_puts(out, "\"\"");
    json_puts(out, ", \"parameters\": ");
    if (params && params->type != JSON_NULL)
      json_dump(out, params);
    else
      json_puts(out, "{}");
    json_puts(out, "}}");
  }
  json_puts(out, "]" M5CHAT_TOOLS_END);
  return true;
}

static bool name_ok(const char *s, size_t n)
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

static bool emit_calls(JsonBuf *out, const Json *const *calls, size_t n, char err[OSMOS_ERR])
{
  for (size_t i = 0; i < n; i++)
  {
    const Json *tc = calls[i];
    if (!tc || tc->type != JSON_OBJECT)
      return osmos_fail(err, "each tool call must be an object");
    const Json *fn = json_get(tc, "function");
    if (!fn || fn->type != JSON_OBJECT)
      return osmos_fail(err, "tool call missing function object");
    const Json *nm = json_get(fn, "name");
    if (!nm || nm->type != JSON_STRING || !name_ok(nm->s, nm->len))
      return osmos_fail(err, "tool call name must be a non-empty string without control chars, '[' or '<'");
    const Json *args = json_get(fn, "arguments");
    json_puts(out, M5CHAT_CALLS);
    json_put(out, nm->s, nm->len);
    json_puts(out, M5CHAT_ARGS);
    if (!args || args->type == JSON_NULL)
      json_puts(out, "{}");
    else if (args->type == JSON_STRING)
    {
      if (!args->len)
        json_puts(out, "{}");
      else
        json_put(out, args->s, args->len);
    }
    else
      json_dump(out, args);
  }
  return true;
}

/* reorder tool group [g0..g1) to match preceding assistant's pending call IDs (v15.jinja lines 123-157) */
static bool order_tools(const Json *msgs, const Json *branch, size_t g0, size_t g1, const Json *const *pcalls,
                        size_t np, size_t *ord, char err[OSMOS_ERR])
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
  /* sort indices by matched assistant call index (insertion sort: nt is small, stable) */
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
  (void)msgs;
  free(used), free(slot);
  return true;
}

bool m5chat_render_with(const Json *messages, const Json *branch, const Json *tools, const char *effort, JsonBuf *out,
                        char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!out)
    return osmos_fail(err, "no output buffer");
  if (!messages || messages->type != JSON_ARRAY || !messages->n)
    return osmos_fail(err, "Conversation must have at least one message");
  if (!branch)
    branch = messages;
  if (branch->type != JSON_ARRAY || branch->n != messages->n)
    return osmos_fail(err, "branch messages mismatch");
  const char *eff = effort ? effort : "high";
  if (strcmp(eff, "none") && strcmp(eff, "low") && strcmp(eff, "high") && strcmp(eff, "max"))
    return osmos_fail(err, "reasoning_effort must be one of none, low, high, max");

  if (messages->n == 1)
  {
    const int r0 = role_of(branch->item[0], err);
    if (!r0)
      return false;
    if (r0 != R_USER && r0 != R_SYS)
      return osmos_fail(err, "Conversation must start with a user message or system message");
  }

  /* pass 1: validate role transitions and aggregate consecutive user/assistant turns & reorder tool groups */
  AggMsg *agg = calloc(messages->n, sizeof *agg);
  const Json **pend_bcalls = NULL;
  size_t na = 0, n_pend = 0;
  if (!agg)
    return osmos_fail(err, "out of memory");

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
      if (r != R_USER && r != R_SYS && r != R_ASST)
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
    if (r != R_SYS)
      while (j < messages->n && role_of(branch->item[j], err) == r)
        j++;
    if (r == R_TOOL)
    {
      size_t *ord = malloc((j - i) * sizeof *ord);
      if (!ord)
        ok = osmos_fail(err, "out of memory");
      else if (order_tools(messages, branch, i, j, pend_bcalls, n_pend, ord, err))
      {
        for (size_t k = 0; ok && k < j - i; k++)
        {
          /* v15.jinja renders a tool message's own content (tool results aren't aggregated): "" is fine, null or [] is
             refused; user/system/assistant groups are joined to a string first, so their empty content renders "" */
          const Json *tc = json_get(messages->item[i + ord[k]], "content");
          if (!tc || !((tc->type == JSON_STRING) || (tc->type == JSON_ARRAY && tc->n)))
          {
            ok = osmos_fail(err, "tool message contents must have non-empty content");
            break;
          }
          JsonBuf tb = {0};
          agg[na].role = R_TOOL;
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
      if (ok && r == R_ASST && j < messages->n && role_of(branch->item[j], err) == R_TOOL)
      {
        /* collect branch tool_calls for ID matching of the following tool group */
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

  /* pass 2: emit Mistral v15 wire framing */
  if (ok)
  {
    json_puts(out, M5CHAT_BOS);
    bool emitted_settings = false;
    for (size_t i = 0; ok && i < na; i++)
    {
      const AggMsg *m = &agg[i];
      if (m->role == R_SYS)
      {
        json_puts(out, M5CHAT_SYS);
        ok = emit_content(out, m, false, false, err);
        json_puts(out, M5CHAT_SYS_END);
      }
      else if (m->role == R_USER)
      {
        if (!emitted_settings)
        {
          ok = emit_tools(out, tools, err);
          if (ok)
          {
            json_puts(out, M5CHAT_SETTINGS "{\"reasoning_effort\": \"");
            json_puts(out, eff);
            json_puts(out, "\"}" M5CHAT_SETTINGS_END);
            emitted_settings = true;
          }
        }
        if (ok)
        {
          json_puts(out, M5CHAT_INST);
          ok = emit_content(out, m, false, true, err);
          json_puts(out, M5CHAT_INST_END);
        }
      }
      else if (m->role == R_ASST)
      {
        if (!m->nc && !m->n_calls)
          ok = osmos_fail(err, "Assistant message must have content or tool calls");
        if (ok && m->nc)
          ok = emit_content(out, m, true, false, err);
        if (ok && m->n_calls)
          ok = emit_calls(out, m->calls, m->n_calls, err);
        if (ok)
          json_puts(out, M5CHAT_EOS);
      }
      else
      {
        json_puts(out, M5CHAT_RESULTS);
        ok = emit_content(out, m, false, true, err);
        json_puts(out, M5CHAT_RESULTS_END);
      }
    }
    if (ok && out->oom)
      ok = osmos_fail(err, "out of memory");
  }
  agg_free(agg, na);
  return ok;
}

bool m5chat_render(const Json *messages, const Json *tools, const char *effort, JsonBuf *out, char err[OSMOS_ERR])
{
  return m5chat_render_with(messages, messages, tools, effort, out, err);
}
