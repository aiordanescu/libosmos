/* Anthropic Messages API request translation (anthropic.h): converts POST /v1/messages and /v1/messages/count_tokens
   payloads into canonical OpenAI-shape Json within the request tree budget and validates via request_read_with */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "anthropic.h"
#include "osmos/err.h"

#define ANTH_MAX_TOKENS_CAP 999999999u

static Json *new_bool(bool v, size_t *rem, bool *budget_hit)
{
  if (sizeof(Json) > *rem)
  {
    if (budget_hit)
      *budget_hit = true;
    return NULL;
  }
  *rem -= sizeof(Json);
  Json *j = calloc(1, sizeof *j);
  if (j)
    j->type = v ? JSON_TRUE : JSON_FALSE;
  return j;
}

static Json *new_u64(unsigned long long v, size_t *rem, bool *budget_hit)
{
  char buf[32];
  const int n = snprintf(buf, sizeof buf, "%llu", v);
  if (n <= 0)
    return NULL;
  Json *j = json_new_string(buf, (size_t)n, rem, budget_hit);
  if (j)
    j->type = JSON_INT;
  return j;
}

static bool obj_take(Json *o, const char *k, size_t kl, Json **vp, size_t *rem, bool *budget_hit)
{
  Json *v = *vp;
  *vp = NULL;
  return json_obj_put(o, k, kl, v, rem, budget_hit);
}

static bool fail_alloc(bool budget_hit, char err[OSMOS_ERR])
{
  return osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
}

static bool valid_media_type(const Json *v)
{
  if (!v || v->type != JSON_STRING || !v->len || v->len > 128 || json_has_nul(v))
    return false;
  bool slash = false;
  for (size_t i = 0; i < v->len; i++)
  {
    const unsigned char c = (unsigned char)v->s[i];
    if (c == '/')
    {
      if (slash || i == 0 || i + 1 == v->len)
        return false;
      slash = true;
    }
    else if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '.' ||
               c == '+' || c == '_'))
      return false;
  }
  return slash;
}

/* convert an Anthropic {"type":"image","source":{"type":"base64","media_type":"...","data":"..."}} block into an
   OpenAI {"type":"image_url","image_url":{"url":"data:<media_type>;base64,<data>"}} object */
static Json *translate_image_block(const Json *blk, size_t *rem, bool *budget_hit, char err[OSMOS_ERR])
{
  const Json *src = json_get(blk, "source");
  if (!src || src->type != JSON_OBJECT)
    return osmos_fail(err, "image block: source must be an object"), NULL;
  const Json *sty = json_get(src, "type");
  if (!sty || sty->type != JSON_STRING || json_has_nul(sty))
    return osmos_fail(err, "image block: source.type must be a string"), NULL;
  if (!json_eq(sty->s, sty->len, "base64"))
    return osmos_fail(err, "image block: source.type=base64 only (url images are not fetched)"), NULL;
  const Json *mt = json_get(src, "media_type");
  const Json *dt = json_get(src, "data");
  if (!valid_media_type(mt))
    return osmos_fail(err, "image block: invalid source.media_type"), NULL;
  if (!dt || dt->type != JSON_STRING || !dt->len || json_has_nul(dt))
    return osmos_fail(err, "image block: source.data must be a non-empty base64 string"), NULL;
  const size_t ulen = 5 + mt->len + 8 + dt->len; /* "data:" + mt + ";base64," + dt */
  if (ulen > *rem)
    return (*budget_hit = true), fail_alloc(true, err), NULL;
  char *url = malloc(ulen + 1);
  if (!url)
    return fail_alloc(false, err), NULL;
  memcpy(url, "data:", 5);
  memcpy(url + 5, mt->s, mt->len);
  memcpy(url + 5 + mt->len, ";base64,", 8);
  memcpy(url + 5 + mt->len + 8, dt->s, dt->len);
  url[ulen] = '\0';
  Json *url_s = json_new_string(url, ulen, rem, budget_hit);
  free(url);
  Json *iu = url_s ? json_new_container(JSON_OBJECT, 1, rem, budget_hit) : NULL;
  Json *part = iu ? json_new_container(JSON_OBJECT, 2, rem, budget_hit) : NULL;
  if (!part || !obj_take(iu, "url", 3, &url_s, rem, budget_hit) ||
      !json_obj_put(part, "type", 4, json_new_string("image_url", 9, rem, budget_hit), rem, budget_hit) ||
      !obj_take(part, "image_url", 9, &iu, rem, budget_hit))
    return json_free(part), json_free(iu), json_free(url_s), fail_alloc(*budget_hit, err), NULL;
  return part;
}

/* a block's words: a text block's text, or a tool_reference's (Claude Code's ToolSearch result: the tool it names is
   already in the request's tools) */
static void put_block_text(JsonBuf *b, const Json *blk)
{
  const Json *nm = json_get(blk, "tool_name"), *tx = json_get(blk, "text");
  const Json *ty = json_get(blk, "type");
  if (json_eq(ty->s, ty->len, "tool_reference"))
    json_puts(b, "Tool loaded: "), json_put(b, nm->s, nm->len);
  else
    json_put(b, tx->s, tx->len);
}

/* translate an array of Anthropic text/image blocks into either a single JSON_STRING (when text-only, so all 9 dialects
   accept it) or an OpenAI content-parts JSON_ARRAY (when any image block is present) */
static Json *translate_text_image_blocks(const Json *const *blks, size_t n, const char *prefix, size_t *rem,
                                         bool *budget_hit, char err[OSMOS_ERR])
{
  bool has_img = false;
  for (size_t i = 0; i < n; i++)
  {
    const Json *b = blks[i];
    if (!b || b->type != JSON_OBJECT)
      return osmos_fail(err, "content blocks must be objects"), NULL;
    const Json *ty = json_get(b, "type");
    if (!ty || ty->type != JSON_STRING || json_has_nul(ty))
      return osmos_fail(err, "content block missing string type"), NULL;
    if (json_eq(ty->s, ty->len, "image"))
      has_img = true;
    else if (json_eq(ty->s, ty->len, "text"))
    {
      const Json *tx = json_get(b, "text");
      if (!tx || tx->type != JSON_STRING || json_has_nul(tx))
        return osmos_fail(err, "text content block missing string text"), NULL;
    }
    else if (json_eq(ty->s, ty->len, "tool_reference"))
    {
      const Json *nm = json_get(b, "tool_name");
      if (!nm || nm->type != JSON_STRING || !nm->len || json_has_nul(nm))
        return osmos_fail(err, "tool_reference block missing non-empty string tool_name"), NULL;
    }
    else
      return osmos_fail(err, "unsupported content block type '%.48s'", ty->s), NULL;
  }
  const size_t plen = prefix ? strlen(prefix) : 0;
  if (!has_img)
  {
    JsonBuf joined = {0};
    if (plen)
      json_put(&joined, prefix, plen);
    for (size_t i = 0; i < n; i++)
    {
      const Json *tx = json_get(blks[i], "text");
      if (i > 0 && joined.n > plen && (!tx || tx->len > 0))
        json_put(&joined, "\n", 1);
      put_block_text(&joined, blks[i]);
    }
    if (joined.oom)
      return free(joined.p), fail_alloc(false, err), NULL;
    Json *s = json_new_string(joined.p ? joined.p : "", joined.n, rem, budget_hit);
    free(joined.p);
    if (!s)
      return fail_alloc(*budget_hit, err), NULL;
    return s;
  }
  const size_t extra = plen ? 1 : 0;
  Json *arr = json_new_container(JSON_ARRAY, n + extra, rem, budget_hit);
  if (!arr)
    return fail_alloc(*budget_hit, err), NULL;
  if (plen)
  {
    Json *p = json_new_container(JSON_OBJECT, 2, rem, budget_hit);
    if (!p || !json_obj_put(p, "type", 4, json_new_string("text", 4, rem, budget_hit), rem, budget_hit) ||
        !json_obj_put(p, "text", 4, json_new_string(prefix, plen, rem, budget_hit), rem, budget_hit))
      return json_free(p), json_free(arr), fail_alloc(*budget_hit, err), NULL;
    arr->item[arr->n++] = p;
  }
  for (size_t i = 0; i < n; i++)
  {
    const Json *ty = json_get(blks[i], "type");
    Json *part = NULL;
    if (json_eq(ty->s, ty->len, "image"))
    {
      part = translate_image_block(blks[i], rem, budget_hit, err);
      if (!part)
        return json_free(arr), NULL;
    }
    else
    {
      JsonBuf words = {0};
      put_block_text(&words, blks[i]);
      Json *tx = words.oom ? NULL : json_new_string(words.p ? words.p : "", words.n, rem, budget_hit);
      free(words.p);
      part = tx ? json_new_container(JSON_OBJECT, 2, rem, budget_hit) : NULL;
      if (!part || !json_obj_put(part, "type", 4, json_new_string("text", 4, rem, budget_hit), rem, budget_hit) ||
          !obj_take(part, "text", 4, &tx, rem, budget_hit))
        return json_free(tx), json_free(part), json_free(arr), fail_alloc(*budget_hit, err), NULL;
    }
    arr->item[arr->n++] = part;
  }
  return arr;
}

static bool translate_system(const Json *sys, Json **msg_out, size_t *rem, bool *budget_hit, char err[OSMOS_ERR])
{
  *msg_out = NULL;
  if (!sys || sys->type == JSON_NULL)
    return true;
  JsonBuf buf = {0};
  if (sys->type == JSON_STRING)
  {
    if (json_has_nul(sys))
      return osmos_fail(err, "system: string holds a NUL byte");
    if (!sys->len)
      return true;
    json_put(&buf, sys->s, sys->len);
  }
  else if (sys->type == JSON_ARRAY)
  {
    for (size_t i = 0; i < sys->n; i++)
    {
      const Json *b = sys->item[i];
      if (!b || b->type != JSON_OBJECT)
        return free(buf.p), osmos_fail(err, "system: each block must be an object");
      const Json *ty = json_get(b, "type");
      if (!ty || ty->type != JSON_STRING || !json_eq(ty->s, ty->len, "text"))
        return free(buf.p), osmos_fail(err, "system: only text blocks are supported");
      const Json *tx = json_get(b, "text");
      if (!tx || tx->type != JSON_STRING || json_has_nul(tx))
        return free(buf.p), osmos_fail(err, "system: text block missing string text");
      if (!tx->len)
        continue;
      if (buf.n)
        json_put(&buf, "\n\n", 2);
      json_put(&buf, tx->s, tx->len);
    }
    if (!buf.n && !buf.oom)
      return free(buf.p), true;
  }
  else
    return osmos_fail(err, "system: must be a string or an array of text blocks");
  if (buf.oom)
    return free(buf.p), fail_alloc(false, err);
  Json *m = json_new_container(JSON_OBJECT, 2, rem, budget_hit);
  Json *c = m ? json_new_string(buf.p ? buf.p : "", buf.n, rem, budget_hit) : NULL;
  free(buf.p);
  if (!m || !c || !json_obj_put(m, "role", 4, json_new_string("system", 6, rem, budget_hit), rem, budget_hit) ||
      !obj_take(m, "content", 7, &c, rem, budget_hit))
    return json_free(m), json_free(c), fail_alloc(*budget_hit, err);
  *msg_out = m;
  return true;
}

static bool translate_tools(const Json *tools, bool drop_tools, Json **out, size_t *rem, bool *budget_hit,
                            char err[OSMOS_ERR])
{
  *out = NULL;
  if (!tools || tools->type == JSON_NULL)
    return true;
  if (tools->type != JSON_ARRAY)
    return osmos_fail(err, "tools: must be an array");
  if (!tools->n)
    return true;
  /* Pass 1: validate every custom tool and count kept tools */
  size_t kept = 0;
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    if (!t || t->type != JSON_OBJECT)
      return osmos_fail(err, "tools[%zu]: must be an object", i);
    const Json *schema = json_get(t, "input_schema");
    const Json *ty = json_get(t, "type");
    if (!schema && ty && ty->type == JSON_STRING && !json_has_nul(ty) && !json_eq(ty->s, ty->len, "custom"))
      continue; /* built-in Anthropic server tool (e.g. web_search_*): skip cleanly */
    const Json *nm = json_get(t, "name");
    if (!nm || nm->type != JSON_STRING || !nm->len || json_has_nul(nm))
      return osmos_fail(err, "tools[%zu]: name must be a non-empty string", i);
    const Json *desc = json_get(t, "description");
    if (desc && desc->type != JSON_NULL && (desc->type != JSON_STRING || json_has_nul(desc)))
      return osmos_fail(err, "tools[%zu]: description must be a string", i);
    if (!schema || schema->type != JSON_OBJECT)
      return osmos_fail(err, "tools[%zu]: input_schema must be a JSON object", i);
    kept++;
  }
  if (drop_tools || !kept)
    return true;
  Json *arr = json_new_container(JSON_ARRAY, kept, rem, budget_hit);
  if (!arr)
    return fail_alloc(*budget_hit, err);
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *t = tools->item[i];
    const Json *schema = json_get(t, "input_schema");
    const Json *ty = json_get(t, "type");
    if (!schema && ty && ty->type == JSON_STRING && !json_eq(ty->s, ty->len, "custom"))
      continue;
    const Json *nm = json_get(t, "name");
    const Json *desc = json_get(t, "description");
    const bool has_desc = desc && desc->type == JSON_STRING;
    Json *fn = json_new_container(JSON_OBJECT, 2 + (has_desc ? 1 : 0), rem, budget_hit);
    Json *wrap = fn ? json_new_container(JSON_OBJECT, 2, rem, budget_hit) : NULL;
    bool ok = wrap && json_obj_put(fn, "name", 4, json_new_string(nm->s, nm->len, rem, budget_hit), rem, budget_hit);
    if (ok && has_desc)
      ok = json_obj_put(fn, "description", 11, json_new_string(desc->s, desc->len, rem, budget_hit), rem, budget_hit);
    if (ok)
      ok = json_obj_put(fn, "parameters", 10, json_clone_within(schema, rem, budget_hit), rem, budget_hit);
    if (ok)
      ok = json_obj_put(wrap, "type", 4, json_new_string("function", 8, rem, budget_hit), rem, budget_hit) &&
           obj_take(wrap, "function", 8, &fn, rem, budget_hit);
    if (!ok)
      return json_free(wrap), json_free(fn), json_free(arr), fail_alloc(*budget_hit, err);
    arr->item[arr->n++] = wrap;
  }
  *out = arr;
  return true;
}

static bool push_msg(Json ***list, size_t *n, size_t *cap, Json *m, char err[OSMOS_ERR])
{
  if (*n == *cap)
  {
    const size_t nc = *cap ? *cap * 2 : 16;
    Json **p = realloc(*list, nc * sizeof *p);
    if (!p)
      return json_free(m), osmos_fail(err, "out of memory");
    *list = p, *cap = nc;
  }
  (*list)[(*n)++] = m;
  return true;
}

static bool translate_assistant(const Json *c, Json **out, size_t *rem, bool *budget_hit, char err[OSMOS_ERR])
{
  *out = NULL;
  if (!c || (c->type != JSON_STRING && c->type != JSON_ARRAY))
    return osmos_fail(err, "assistant message content must be a string or an array of blocks");
  if (c->type == JSON_STRING)
  {
    if (json_has_nul(c))
      return osmos_fail(err, "assistant message content holds a NUL byte");
    Json *m = json_new_container(JSON_OBJECT, 2, rem, budget_hit);
    if (!m || !json_obj_put(m, "role", 4, json_new_string("assistant", 9, rem, budget_hit), rem, budget_hit) ||
        !json_obj_put(m, "content", 7, json_new_string(c->s, c->len, rem, budget_hit), rem, budget_hit))
      return json_free(m), fail_alloc(*budget_hit, err);
    *out = m;
    return true;
  }
  JsonBuf text = {0}, think = {0};
  size_t n_calls = 0;
  for (size_t i = 0; i < c->n; i++)
  {
    const Json *b = c->item[i];
    if (!b || b->type != JSON_OBJECT)
      return free(text.p), free(think.p), osmos_fail(err, "assistant content blocks must be objects");
    const Json *ty = json_get(b, "type");
    if (!ty || ty->type != JSON_STRING || json_has_nul(ty))
      return free(text.p), free(think.p), osmos_fail(err, "assistant content block missing string type");
    if (json_eq(ty->s, ty->len, "text"))
    {
      const Json *tx = json_get(b, "text");
      if (!tx || tx->type != JSON_STRING || json_has_nul(tx))
        return free(text.p), free(think.p), osmos_fail(err, "assistant text block missing string text");
      json_put(&text, tx->s, tx->len);
    }
    else if (json_eq(ty->s, ty->len, "thinking"))
    {
      const Json *th = json_get(b, "thinking");
      if (!th || th->type != JSON_STRING || json_has_nul(th))
        return free(text.p), free(think.p), osmos_fail(err, "assistant thinking block missing string thinking");
      json_put(&think, th->s, th->len);
    }
    else if (json_eq(ty->s, ty->len, "redacted_thinking"))
      continue;
    else if (json_eq(ty->s, ty->len, "tool_use"))
    {
      const Json *id = json_get(b, "id"), *nm = json_get(b, "name"), *inp = json_get(b, "input");
      if (!id || id->type != JSON_STRING || !id->len || json_has_nul(id))
        return free(text.p), free(think.p), osmos_fail(err, "tool_use block missing non-empty string id");
      if (!nm || nm->type != JSON_STRING || !nm->len || json_has_nul(nm))
        return free(text.p), free(think.p), osmos_fail(err, "tool_use block missing non-empty string name");
      if (inp && inp->type != JSON_NULL && inp->type != JSON_OBJECT)
        return free(text.p), free(think.p), osmos_fail(err, "tool_use block input must be a JSON object");
      n_calls++;
    }
    else
      return free(text.p), free(think.p), osmos_fail(err, "unsupported assistant block type '%.48s'", ty->s);
  }
  if (text.oom || think.oom)
    return free(text.p), free(think.p), fail_alloc(false, err);
  Json *calls = NULL;
  if (n_calls)
  {
    calls = json_new_container(JSON_ARRAY, n_calls, rem, budget_hit);
    if (!calls)
      return free(text.p), free(think.p), fail_alloc(*budget_hit, err);
    for (size_t i = 0; i < c->n; i++)
    {
      const Json *b = c->item[i];
      const Json *ty = json_get(b, "type");
      if (!json_eq(ty->s, ty->len, "tool_use"))
        continue;
      const Json *id = json_get(b, "id"), *nm = json_get(b, "name"), *inp = json_get(b, "input");
      Json *args = (inp && inp->type == JSON_OBJECT) ? json_clone_within(inp, rem, budget_hit)
                                                     : json_new_container(JSON_OBJECT, 0, rem, budget_hit);
      Json *fn = args ? json_new_container(JSON_OBJECT, 2, rem, budget_hit) : NULL;
      Json *tc = fn ? json_new_container(JSON_OBJECT, 3, rem, budget_hit) : NULL;
      bool ok = tc && json_obj_put(fn, "name", 4, json_new_string(nm->s, nm->len, rem, budget_hit), rem, budget_hit) &&
                obj_take(fn, "arguments", 9, &args, rem, budget_hit);
      if (ok)
        ok = json_obj_put(tc, "id", 2, json_new_string(id->s, id->len, rem, budget_hit), rem, budget_hit) &&
             json_obj_put(tc, "type", 4, json_new_string("function", 8, rem, budget_hit), rem, budget_hit) &&
             obj_take(tc, "function", 8, &fn, rem, budget_hit);
      if (!ok)
        return json_free(tc), json_free(fn), json_free(args), json_free(calls), free(text.p), free(think.p),
               fail_alloc(*budget_hit, err);
      calls->item[calls->n++] = tc;
    }
  }
  const size_t nfields = 2 + (think.n > 0 ? 1 : 0) + (calls ? 1 : 0);
  Json *m = json_new_container(JSON_OBJECT, nfields, rem, budget_hit);
  bool ok = m && json_obj_put(m, "role", 4, json_new_string("assistant", 9, rem, budget_hit), rem, budget_hit) &&
            json_obj_put(m, "content", 7, json_new_string(text.p ? text.p : "", text.n, rem, budget_hit), rem,
                         budget_hit);
  if (ok && think.n > 0)
    ok = json_obj_put(m, "reasoning_content", 17, json_new_string(think.p, think.n, rem, budget_hit), rem, budget_hit);
  if (ok && calls)
  {
    Json *tc_arr = calls;
    calls = NULL;
    ok = json_obj_put(m, "tool_calls", 10, tc_arr, rem, budget_hit);
  }
  free(text.p), free(think.p);
  if (!ok)
    return json_free(m), json_free(calls), fail_alloc(*budget_hit, err);
  *out = m;
  return true;
}

static bool translate_tool_result(const Json *blk, Json **out, size_t *rem, bool *budget_hit, char err[OSMOS_ERR])
{
  *out = NULL;
  const Json *tid = json_get(blk, "tool_use_id");
  if (!tid || tid->type != JSON_STRING || !tid->len || json_has_nul(tid))
    return osmos_fail(err, "tool_result block missing non-empty string tool_use_id");
  const Json *ie = json_get(blk, "is_error");
  if (ie && ie->type != JSON_NULL && ie->type != JSON_TRUE && ie->type != JSON_FALSE)
    return osmos_fail(err, "tool_result.is_error must be a boolean");
  const bool is_err = ie && ie->type == JSON_TRUE;
  const char *pfx = is_err ? "Error: " : NULL;
  const Json *rc = json_get(blk, "content");
  Json *content = NULL;
  if (!rc || rc->type == JSON_NULL)
    content = json_new_string(is_err ? "Error" : "", is_err ? 5 : 0, rem, budget_hit);
  else if (rc->type == JSON_STRING)
  {
    if (json_has_nul(rc))
      return osmos_fail(err, "tool_result content string holds a NUL byte");
    if (is_err)
    {
      JsonBuf b = {0};
      json_puts(&b, "Error: ");
      json_put(&b, rc->s, rc->len);
      if (b.oom)
        return free(b.p), fail_alloc(false, err);
      content = json_new_string(b.p, b.n, rem, budget_hit);
      free(b.p);
    }
    else
      content = json_new_string(rc->s, rc->len, rem, budget_hit);
  }
  else if (rc->type == JSON_ARRAY)
  {
    content = translate_text_image_blocks((const Json *const *)rc->item, rc->n, pfx, rem, budget_hit, err);
    if (!content)
      return false;
  }
  else
    return osmos_fail(err, "tool_result content must be a string, array, or null");
  if (!content)
    return fail_alloc(*budget_hit, err);
  Json *m = json_new_container(JSON_OBJECT, 3, rem, budget_hit);
  if (!m || !json_obj_put(m, "role", 4, json_new_string("tool", 4, rem, budget_hit), rem, budget_hit) ||
      !json_obj_put(m, "tool_call_id", 12, json_new_string(tid->s, tid->len, rem, budget_hit), rem, budget_hit) ||
      !obj_take(m, "content", 7, &content, rem, budget_hit))
    return json_free(m), json_free(content), fail_alloc(*budget_hit, err);
  *out = m;
  return true;
}

static bool translate_user(const Json *c, Json ***msgs, size_t *nm, size_t *cap, size_t *rem, bool *budget_hit,
                           char err[OSMOS_ERR])
{
  if (!c || (c->type != JSON_STRING && c->type != JSON_ARRAY))
    return osmos_fail(err, "user message content must be a string or an array of blocks");
  if (c->type == JSON_STRING)
  {
    if (json_has_nul(c))
      return osmos_fail(err, "user message content holds a NUL byte");
    Json *m = json_new_container(JSON_OBJECT, 2, rem, budget_hit);
    if (!m || !json_obj_put(m, "role", 4, json_new_string("user", 4, rem, budget_hit), rem, budget_hit) ||
        !json_obj_put(m, "content", 7, json_new_string(c->s, c->len, rem, budget_hit), rem, budget_hit))
      return json_free(m), fail_alloc(*budget_hit, err);
    return push_msg(msgs, nm, cap, m, err);
  }
  if (!c->n)
  {
    Json *m = json_new_container(JSON_OBJECT, 2, rem, budget_hit);
    if (!m || !json_obj_put(m, "role", 4, json_new_string("user", 4, rem, budget_hit), rem, budget_hit) ||
        !json_obj_put(m, "content", 7, json_new_string("", 0, rem, budget_hit), rem, budget_hit))
      return json_free(m), fail_alloc(*budget_hit, err);
    return push_msg(msgs, nm, cap, m, err);
  }
  /* Pass 1: emit all tool_result blocks FIRST as role:"tool" messages, collecting remaining user blocks */
  const Json **rest = calloc(c->n, sizeof *rest);
  if (!rest)
    return fail_alloc(false, err);
  size_t n_rest = 0;
  for (size_t i = 0; i < c->n; i++)
  {
    const Json *b = c->item[i];
    if (!b || b->type != JSON_OBJECT)
      return free(rest), osmos_fail(err, "user content blocks must be objects");
    const Json *ty = json_get(b, "type");
    if (!ty || ty->type != JSON_STRING || json_has_nul(ty))
      return free(rest), osmos_fail(err, "user content block missing string type");
    if (json_eq(ty->s, ty->len, "tool_result"))
    {
      Json *tm = NULL;
      if (!translate_tool_result(b, &tm, rem, budget_hit, err) || !push_msg(msgs, nm, cap, tm, err))
        return free(rest), false;
    }
    else
      rest[n_rest++] = b;
  }
  if (!n_rest)
    return free(rest), true;
  Json *uc = translate_text_image_blocks(rest, n_rest, NULL, rem, budget_hit, err);
  free(rest);
  if (!uc)
    return false;
  Json *um = json_new_container(JSON_OBJECT, 2, rem, budget_hit);
  if (!um || !json_obj_put(um, "role", 4, json_new_string("user", 4, rem, budget_hit), rem, budget_hit) ||
      !obj_take(um, "content", 7, &uc, rem, budget_hit))
    return json_free(um), json_free(uc), fail_alloc(*budget_hit, err);
  return push_msg(msgs, nm, cap, um, err);
}

/* a role:"system" turn inside messages (Claude Code sends its environment and reminders so): a user turn at its own
   place, its words in <system-reminder> - every dialect renders one there, and the prompt before it stays the cached
   one (some templates take a system turn first only, or move it to the front). A turn with no words (an effort-only
   one) renders nothing */
static bool translate_system_turn(const Json *c, Json ***msgs, size_t *nm, size_t *cap, size_t *rem, bool *budget_hit,
                                  char err[OSMOS_ERR])
{
  Json *sm = NULL;
  if (!c)
    return osmos_fail(err, "system message content must be a string or an array of text blocks");
  if (!translate_system(c, &sm, rem, budget_hit, err))
    return false;
  if (!sm)
    return true;
  const Json *words = json_get(sm, "content");
  JsonBuf b = {0};
  json_puts(&b, "<system-reminder>\n"), json_put(&b, words->s, words->len), json_puts(&b, "\n</system-reminder>");
  json_free(sm);
  if (b.oom)
    return free(b.p), fail_alloc(false, err);
  Json *um = json_new_container(JSON_OBJECT, 2, rem, budget_hit);
  const bool ok = um && json_obj_put(um, "role", 4, json_new_string("user", 4, rem, budget_hit), rem, budget_hit) &&
                  json_obj_put(um, "content", 7, json_new_string(b.p, b.n, rem, budget_hit), rem, budget_hit);
  free(b.p);
  if (!ok)
    return json_free(um), fail_alloc(*budget_hit, err);
  return push_msg(msgs, nm, cap, um, err);
}

/* Map Anthropic output_config.effort ("low"|"medium"|"high"|"xhigh"|"max") into a valid effort word for dialect d */
static const char *map_effort_for_dialect(const Dialect *d, const char *eff)
{
  if (!strcmp(d->arch, "muse-glimmer"))
    return !strcmp(eff, "max") ? "xhigh" : eff;
  if (!strcmp(d->arch, "qwen4exp"))
  {
    if (d->off_effort && !strcmp(d->off_effort, "off")) /* Qwen4: low, high, xhigh */
      return !strcmp(eff, "max") ? "xhigh" : !strcmp(eff, "medium") ? "high" : eff;
    /* Qwen3.8: low, medium, high, xhigh */
    return !strcmp(eff, "max") ? "xhigh" : eff;
  }
  if (!strcmp(d->arch, "hy_v4_flash"))
    return d->hy4 && d->hy4->efforts[0][0] ? eff : NULL; /* request_hy4 maps it to a level the template names */
  if (!strcmp(d->arch, "mistral5"))
    return !strcmp(eff, "xhigh") ? "max" : eff;
  if (!strcmp(d->arch, "lfm3") || !strcmp(d->arch, "minicpm5_moe"))
    return "high";
  return eff; /* deepseek41, inkling2, inkling2_loop accept low/medium/high/xhigh/max */
}

bool anthropic_request_read_with(const Json *body, const Dialect *d, bool fill_orphans, bool preserve_default,
                                 bool preserve_set, double temperature, double top_p, unsigned top_k, double min_p,
                                 size_t tree_budget, bool count_only, Request *r, char err[OSMOS_ERR])
{
  memset(r, 0, sizeof *r);
  if (!body || body->type != JSON_OBJECT)
    return osmos_fail(err, "the body: a JSON object");
  const Json *model = json_get(body, "model");
  if (!model || model->type != JSON_STRING || !model->len || json_has_nul(model))
    return osmos_fail(err, "model: a non-empty string is required");
  /* max_tokens: required positive int on /v1/messages, optional on /v1/messages/count_tokens */
  const Json *mt = json_get(body, "max_tokens");
  unsigned max_tokens = 0;
  if (mt && mt->type != JSON_NULL)
  {
    long long v = 0;
    if (mt->type != JSON_INT || mt->s[0] == '-')
      return osmos_fail(err, "max_tokens: a positive integer");
    if (json_num_i64(mt, 1, ANTH_MAX_TOKENS_CAP, &v))
      max_tokens = (unsigned)v;
    else if (mt->len > 9 || json_num_i64(mt, (long long)ANTH_MAX_TOKENS_CAP + 1, INT64_MAX, &v))
      max_tokens = ANTH_MAX_TOKENS_CAP;
    else
      return osmos_fail(err, "max_tokens: a positive integer");
  }
  else if (!count_only)
    return osmos_fail(err, "max_tokens: field required");
  const Json *st = json_get(body, "stream");
  if (st && st->type != JSON_NULL && st->type != JSON_TRUE && st->type != JSON_FALSE)
    return osmos_fail(err, "stream: true or false");
  const Json *stops = json_get(body, "stop_sequences");
  if (stops && stops->type != JSON_NULL)
  {
    if (stops->type != JSON_ARRAY)
      return osmos_fail(err, "stop_sequences: must be an array of strings");
    for (size_t i = 0; i < stops->n; i++)
      if (!stops->item[i] || stops->item[i]->type != JSON_STRING || json_has_nul(stops->item[i]))
        return osmos_fail(err, "stop_sequences: each entry must be a string");
    if (stops->n > 0)
      return osmos_fail(err, "stop_sequences: custom stop sequences are not built (the model's own end of turn ends it)");
  }
  const Json *meta = json_get(body, "metadata");
  if (meta && meta->type != JSON_NULL && meta->type != JSON_OBJECT)
    return osmos_fail(err, "metadata: must be an object");
  const Json *cp = json_get(body, "cache_prompt");
  if (cp && cp->type != JSON_NULL && cp->type != JSON_TRUE && cp->type != JSON_FALSE)
    return osmos_fail(err, "cache_prompt: true or false");
  /* tool_choice */
  bool drop_tools = false;
  const Json *tc = json_get(body, "tool_choice");
  if (tc && tc->type != JSON_NULL)
  {
    if (tc->type != JSON_OBJECT)
      return osmos_fail(err, "tool_choice: must be an object");
    const Json *tct = json_get(tc, "type");
    if (!tct || tct->type != JSON_STRING || json_has_nul(tct))
      return osmos_fail(err, "tool_choice.type: auto or none");
    if (json_eq(tct->s, tct->len, "none"))
      drop_tools = true;
    else if (!json_eq(tct->s, tct->len, "auto"))
      return osmos_fail(err, "tool_choice: auto or none only (forced tool choice is not built)");
    const Json *dptu = json_get(tc, "disable_parallel_tool_use");
    if (dptu && dptu->type != JSON_NULL && dptu->type != JSON_TRUE && dptu->type != JSON_FALSE)
      return osmos_fail(err, "tool_choice.disable_parallel_tool_use: true or false");
  }
  /* output_config.effort */
  const char *effort_in = NULL;
  const Json *oc = json_get(body, "output_config");
  if (oc && oc->type != JSON_NULL)
  {
    if (oc->type != JSON_OBJECT)
      return osmos_fail(err, "output_config: must be an object");
    const Json *fmt = json_get(oc, "format");
    if (fmt && fmt->type != JSON_NULL)
      return osmos_fail(err, "output_config.format: structured outputs are not supported on /v1/messages");
    const Json *ef = json_get(oc, "effort");
    if (ef && ef->type != JSON_NULL)
    {
      if (ef->type != JSON_STRING || json_has_nul(ef) ||
          (!json_eq(ef->s, ef->len, "low") && !json_eq(ef->s, ef->len, "medium") && !json_eq(ef->s, ef->len, "high") &&
           !json_eq(ef->s, ef->len, "xhigh") && !json_eq(ef->s, ef->len, "max")))
        return osmos_fail(err, "output_config.effort: low, medium, high, xhigh, or max");
      effort_in = ef->s;
    }
  }
  /* thinking */
  const bool is_muse = !strcmp(d->arch, "muse-glimmer");
  bool think_on = false;
  unsigned think_budget = 0;
  const Json *th = json_get(body, "thinking");
  if (th && th->type != JSON_NULL)
  {
    if (th->type != JSON_OBJECT)
      return osmos_fail(err, "thinking: must be an object");
    const Json *tt = json_get(th, "type");
    if (!tt || tt->type != JSON_STRING || json_has_nul(tt))
      return osmos_fail(err, "thinking.type: enabled, adaptive, or disabled");
    const Json *bt = json_get(th, "budget_tokens");
    if (json_eq(tt->s, tt->len, "disabled"))
    {
      if (bt && bt->type != JSON_NULL)
        return osmos_fail(err, "thinking.budget_tokens cannot be set when thinking.type is disabled");
      if (is_muse)
        return osmos_fail(err, "muse-glimmer always reasons; thinking.type=disabled is not supported");
      think_on = false;
    }
    else if (json_eq(tt->s, tt->len, "enabled") || json_eq(tt->s, tt->len, "adaptive"))
    {
      think_on = true;
      if (bt && bt->type != JSON_NULL)
      {
        long long bv = 0;
        if (!json_num_i64(bt, 1, ANTH_MAX_TOKENS_CAP, &bv))
          return osmos_fail(err, "thinking.budget_tokens: a positive integer (1..%u)", ANTH_MAX_TOKENS_CAP);
        if (!count_only && max_tokens > 0 && (unsigned)bv >= max_tokens)
          return osmos_fail(err, "thinking.budget_tokens must be less than max_tokens");
        think_budget = (unsigned)bv;
      }
    }
    else
      return osmos_fail(err, "thinking.type: enabled, adaptive, or disabled");
  }
  else
    think_on = is_muse; /* Anthropic default: thinking off unless enabled (Muse always reasons -> low effort) */

  /* messages */
  const Json *msgs = json_get(body, "messages");
  if (!msgs || msgs->type != JSON_ARRAY || !msgs->n)
    return osmos_fail(err, "messages: a non-empty list is needed");

  size_t rem = tree_budget ? tree_budget : API_TREE_MAX;
  bool budget_hit = false;
  Json **mlist = NULL;
  size_t nm = 0, mcap = 0;

  Json *sys_msg = NULL;
  if (!translate_system(json_get(body, "system"), &sys_msg, &rem, &budget_hit, err))
    return false;
  if (sys_msg && !push_msg(&mlist, &nm, &mcap, sys_msg, err))
    return false;

  for (size_t i = 0; i < msgs->n; i++)
  {
    const Json *m = msgs->item[i];
    if (!m || m->type != JSON_OBJECT)
    {
      for (size_t k = 0; k < nm; k++)
        json_free(mlist[k]);
      return free(mlist), osmos_fail(err, "messages[%zu]: must be an object", i);
    }
    const Json *rv = json_get(m, "role");
    const Json *cv = json_get(m, "content");
    bool ok = false;
    if (rv && rv->type == JSON_STRING && json_eq(rv->s, rv->len, "assistant"))
    {
      Json *am = NULL;
      ok = translate_assistant(cv, &am, &rem, &budget_hit, err) && push_msg(&mlist, &nm, &mcap, am, err);
    }
    else if (rv && rv->type == JSON_STRING && json_eq(rv->s, rv->len, "user"))
      ok = translate_user(cv, &mlist, &nm, &mcap, &rem, &budget_hit, err);
    else if (rv && rv->type == JSON_STRING && json_eq(rv->s, rv->len, "system"))
      ok = translate_system_turn(cv, &mlist, &nm, &mcap, &rem, &budget_hit, err);
    else
      osmos_fail(err, "messages[%zu].role: must be 'user', 'assistant' or 'system'", i);
    if (!ok)
    {
      for (size_t k = 0; k < nm; k++)
        json_free(mlist[k]);
      return free(mlist), false;
    }
  }

  Json *oai_msgs = json_new_container(JSON_ARRAY, nm, &rem, &budget_hit);
  if (!oai_msgs)
  {
    for (size_t k = 0; k < nm; k++)
      json_free(mlist[k]);
    return free(mlist), fail_alloc(budget_hit, err);
  }
  for (size_t k = 0; k < nm; k++)
    oai_msgs->item[oai_msgs->n++] = mlist[k];
  free(mlist);

  Json *oai_tools = NULL;
  if (!translate_tools(json_get(body, "tools"), drop_tools, &oai_tools, &rem, &budget_hit, err))
    return json_free(oai_msgs), false;

  /* Assemble normalized OpenAI-shape body for request_read_with */
  Json *oai = json_new_container(JSON_OBJECT, 12, &rem, &budget_hit);
  bool ok = oai && json_obj_put(oai, "model", 5, json_new_string(model->s, model->len, &rem, &budget_hit), &rem,
                                &budget_hit) &&
            obj_take(oai, "messages", 8, &oai_msgs, &rem, &budget_hit);
  if (ok && oai_tools)
    ok = obj_take(oai, "tools", 5, &oai_tools, &rem, &budget_hit);
  if (ok && max_tokens > 0)
    ok = json_obj_put(oai, "max_tokens", 10, new_u64(max_tokens, &rem, &budget_hit), &rem, &budget_hit);
  if (ok && st && st->type != JSON_NULL)
    ok = json_obj_put(oai, "stream", 6, new_bool(st->type == JSON_TRUE, &rem, &budget_hit), &rem, &budget_hit);
  if (ok && cp && cp->type != JSON_NULL)
    ok = json_obj_put(oai, "cache_prompt", 12, new_bool(cp->type == JSON_TRUE, &rem, &budget_hit), &rem, &budget_hit);
  const char *const passthru[] = {"temperature", "top_p", "top_k"};
  for (size_t i = 0; ok && i < sizeof passthru / sizeof *passthru; i++)
  {
    const Json *v = json_get(body, passthru[i]);
    if (v && v->type != JSON_NULL)
      ok = json_obj_put(oai, passthru[i], strlen(passthru[i]), json_clone_within(v, &rem, &budget_hit), &rem,
                        &budget_hit);
  }
  if (ok)
  {
    Json *tho = json_new_container(JSON_OBJECT, think_budget ? 2 : 1, &rem, &budget_hit);
    const char *ts = think_on ? "enabled" : "disabled";
    bool tok = tho && json_obj_put(tho, "type", 4, json_new_string(ts, strlen(ts), &rem, &budget_hit), &rem,
                                   &budget_hit);
    if (tok && think_budget)
      tok = json_obj_put(tho, "budget_tokens", 13, new_u64(think_budget, &rem, &budget_hit), &rem, &budget_hit);
    ok = tok && json_obj_put(oai, "thinking", 8, tho, &rem, &budget_hit);
    if (!tok)
      json_free(tho);
  }
  if (ok && think_on)
  {
    const char *eff = effort_in ? map_effort_for_dialect(d, effort_in) : (is_muse && !th ? "low" : NULL);
    if (eff)
      ok = json_obj_put(oai, "reasoning_effort", 16, json_new_string(eff, strlen(eff), &rem, &budget_hit), &rem,
                        &budget_hit);
  }
  if (!ok)
    return json_free(oai), json_free(oai_msgs), json_free(oai_tools), fail_alloc(budget_hit, err);

  const bool parsed = request_read_with(oai, d, fill_orphans, preserve_default, preserve_set, temperature, top_p,
                                        top_k, min_p, tree_budget ? tree_budget : API_TREE_MAX, NULL, NULL, r, err);
  json_free(oai);
  return parsed;
}
