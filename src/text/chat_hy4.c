#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_part.h"
#include "osmos/err.h"

/* Hy4-flash's chat template rendered (osmos/text/chat_hy4.h): its macros and loop in its order */

static bool fmt_tok(char dst[64], const char *fmt, const char *tag)
{
  const int w = snprintf(dst, 64, fmt, tag);
  return w > 0 && (size_t)w < 64;
}

bool hchat_tokens(const char *tag, HchatTokens *t, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!t)
    return osmos_fail(err, "no token output");
  const size_t n = tag ? strlen(tag) : 0;
  if (!n || n > HCHAT_TAG_MAX)
    return osmos_fail(err, "no special tokens' suffix, or one past HCHAT_TAG_MAX");
  for (size_t i = 0; i < n; i++)
    if (!((tag[i] >= 'a' && tag[i] <= 'z') || (tag[i] >= 'A' && tag[i] <= 'Z') || (tag[i] >= '0' && tag[i] <= '9') ||
          tag[i] == '_' || tag[i] == '-'))
      return osmos_fail(err, "a special tokens' suffix not of letters, digits, '_' and '-'");
  if (!fmt_tok(t->start, "<｜hy_start:%s｜>", tag) || !fmt_tok(t->middle, "<｜hy_middle:%s｜>", tag) ||
      !fmt_tok(t->end, "<｜hy_end:%s｜>", tag) || !fmt_tok(t->mode, "<｜reasoning_mode:%s｜>", tag) ||
      !fmt_tok(t->think, "<think:%s>", tag) || !fmt_tok(t->think_end, "</think:%s>", tag) ||
      !fmt_tok(t->calls, "<tool_calls:%s>", tag) || !fmt_tok(t->calls_end, "</tool_calls:%s>", tag) ||
      !fmt_tok(t->call, "<tool_call:%s>", tag) || !fmt_tok(t->call_end, "</tool_call:%s>", tag) ||
      !fmt_tok(t->key, "<arg_key:%s>", tag) || !fmt_tok(t->key_end, "</arg_key:%s>", tag) ||
      !fmt_tok(t->value, "<arg_value:%s>", tag) || !fmt_tok(t->value_end, "</arg_value:%s>", tag) ||
      !fmt_tok(t->resp, "<tool_response:%s>", tag) || !fmt_tok(t->resp_end, "</tool_response:%s>", tag))
    return osmos_fail(err, "a special token's formatted text exceeded buffer capacity");
  const char *release[] = {"no_think", "high", "max"};
  memset(t->efforts, 0, sizeof t->efforts);
  for (int i = 0; i < 3; i++)
    snprintf(t->efforts[i], sizeof t->efforts[i], "%s", release[i]);
  return true;
}

/* the text between `open` and the next `close` after it, or NULL */
static const char *between(const char *s, const char *open, char close, size_t *n)
{
  const char *a = s ? strstr(s, open) : NULL;
  const char *b = a ? strchr(a + strlen(open), close) : NULL;
  if (!b)
    return NULL;
  *n = (size_t)(b - a - strlen(open));
  return a + strlen(open);
}

bool hchat_from_template(const char *tmpl, HchatTokens *t, char err[OSMOS_ERR])
{
  osmos_clear(err);
  size_t n = 0, m = 0;
  const char *tag = between(tmpl, "set HYTK = ':", '\'', &n);
  const char *list = between(tmpl, "reasoning_effort not in [", ']', &m);
  char buf[HCHAT_TAG_MAX + 1];
  if (!tag || !n || n > HCHAT_TAG_MAX || !list)
    return osmos_fail(err, "not Hy4-flash's template (its HYTK suffix, or its reasoning efforts' check)");
  memcpy(buf, tag, n), buf[n] = 0;
  if (!hchat_tokens(buf, t, err))
    return false;
  memset(t->efforts, 0, sizeof t->efforts);
  int k = 0;
  for (const char *p = list; p < list + m;)
  {
    const char *a = memchr(p, '\'', (size_t)(list + m - p));
    const char *b = a ? memchr(a + 1, '\'', (size_t)(list + m - a - 1)) : NULL;
    if (!b)
      break;
    const size_t elen = (size_t)(b - a - 1);
    if (!elen || elen >= sizeof t->efforts[0] || k >= HCHAT_EFFORTS)
      return osmos_fail(err, "a reasoning effort's name empty, past the most kept, or too many efforts");
    memcpy(t->efforts[k], a + 1, elen), k++;
    p = b + 1;
  }
  return k > 0 || osmos_fail(err, "the template names no reasoning effort");
}

static bool effort_known(const HchatTokens *t, const char *e)
{
  for (int i = 0; i < HCHAT_EFFORTS && t->efforts[i][0]; i++)
    if (!strcmp(t->efforts[i], e))
      return true;
  return false;
}

void hchat_refused(const HchatTokens *t, const char *out[HCHAT_REFUSED + 1])
{
  const char *all[HCHAT_REFUSED] = {t->start, t->middle,   t->end,      t->mode,  t->think, t->think_end,
                                    t->calls, t->calls_end, t->call,    t->call_end, t->key, t->key_end,
                                    t->value, t->value_end, t->resp,    t->resp_end};
  for (int i = 0; i < HCHAT_REFUSED; i++)
    out[i] = all[i];
  out[HCHAT_REFUSED] = NULL;
}

static bool equal(const Json *a, const Json *b) /* Python's == of two ids (strings or numbers, as JSON gives them) */
{
  if (!a || !b || a->type != b->type)
    return false;
  if (a->type == JSON_STRING || a->type == JSON_INT)
    return a->len == b->len && !memcmp(a->s, b->s, a->len);
  return a->type == JSON_FLOAT ? a->f == b->f : a->type == JSON_NULL || a->type == JSON_TRUE || a->type == JSON_FALSE;
}

/* render_content: a string, text parts (or strings), null - an image or a video refused (text only) */
static bool content(JsonBuf *b, const Json *c, char *err)
{
  if (!c || c->type == JSON_NULL)
    return true;
  if (c->type == JSON_STRING)
    return json_put(b, c->s, c->len), true;
  if (c->type != JSON_ARRAY)
    return osmos_fail(err, "a message's content not a string, parts or null");
  for (size_t i = 0; i < c->n; i++)
  {
    const Json *it = c->item[i];
    if (it->type == JSON_STRING)
    {
      json_put(b, it->s, it->len);
      continue;
    }
    const Json *type = json_get(it, "type");
    const bool untyped = !type || type->type == JSON_NULL;
    if (chat_part_is_image(it) || is_jstr(type, "video") || is_jstr(type, "video_url") ||
        (untyped && (chat_part_has_nonnull(it, "video") || chat_part_has_nonnull(it, "video_url"))))
      return osmos_fail(err, "an image or a video part (osmos reads text alone)");
    const Json *text = json_get(it, "text");
    if (!chat_part_is_text(it) || !text || text->type != JSON_STRING)
      return osmos_fail(err, "a content part not text");
    json_put(b, text->s, text->len);
  }
  return true;
}

/* tool_to_json: the tool's keys in order but defer_loading and strict, each '"key": ' and its JSON */
static bool tool_json(JsonBuf *b, const Json *t, char *err)
{
  if (!t || t->type != JSON_OBJECT)
    return osmos_fail(err, "a tool not an object");
  static const char *const skip[2] = {"defer_loading", "strict"};
  chat_dump_obj_except(b, t, skip, 2);
  return true;
}

static bool tools_prompt(JsonBuf *b, const Json *tools, const HchatTokens *t, char *err)
{
  json_puts(b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
               "function signatures within <tools></tools> XML tags:\n<tools>\n");
  bool first = true;
  for (size_t i = 0; i < tools->n; i++)
  {
    const Json *f = chat_fn_of(tools->item[i]);
    if (f && f->type == JSON_OBJECT && json_truthy(json_get(f, "defer_loading")))
      continue;
    json_puts(b, first ? "" : "\n");
    if (!tool_json(b, f, err))
      return false;
    first = false;
  }
  json_puts(b, "\n</tools>\n\nFor function call returns, you should first print "), json_puts(b, t->calls);
  json_puts(b, "\nFor each function call, you should return object like:\n"), json_puts(b, t->call);
  json_puts(b, "{function-name}");
  for (int k = 1; k <= 2; k++)
    json_puts(b, t->key), json_puts(b, k == 1 ? "{arg-key-1}" : "{arg-key-2}"), json_puts(b, t->key_end),
        json_puts(b, t->value), json_puts(b, k == 1 ? "{arg-value-1}" : "{arg-value-2}"), json_puts(b, t->value_end);
  json_puts(b, "..."), json_puts(b, t->call_end);
  json_puts(b, "\nAt the end of function call returns, you should print "), json_puts(b, t->calls_end);
  return true;
}

static bool head(JsonBuf *b, const HchatTokens *t, const char *role, size_t n)
{
  json_puts(b, t->start), json_put(b, role, n), json_puts(b, t->middle);
  return true;
}

/* a tool message's id: tool_call_id where present (even null), else call_id, else id */
static const Json *response_id(const Json *m)
{
  const Json *id = json_get(m, "tool_call_id");
  if (!id)
    id = json_get(m, "call_id");
  return id ? id : json_get(m, "id");
}

static bool tool_response(JsonBuf *b, const Json *m, const HchatTokens *t, char *err)
{
  const Json *c = json_get(m, "content");
  json_puts(b, t->resp);
  if (c && c->type == JSON_ARRAY)
    for (size_t i = 0; i < c->n; i++)
    {
      const Json *it = c->item[i];
      if (is_jstr(json_get(it, "type"), "tool_search_output"))
        return osmos_fail(err, "a tool_search_output part (not read by this build)");
      const Json *out = it->type == JSON_OBJECT ? json_get(it, "output") : NULL;
      if (out ? !content(b, out, err) : !content(b, &(Json){.type = JSON_ARRAY, .item = (Json **)&c->item[i], .n = 1}, err))
        return false;
    }
  else if (!content(b, c, err))
    return false;
  json_puts(b, t->resp_end);
  return true;
}

/* a cluster of tool messages: in the previous turn's calls' order when each id matches exactly one, else as given */
static bool cluster(JsonBuf *b, const Json *const *msgs, const Json *const *bmsgs, size_t n, const Json *const *ids,
                    size_t n_ids, const HchatTokens *t, char *err)
{
  const Json *stk[64];
  const Json **order = n <= 64 ? stk : malloc(n * sizeof *order);
  if (!order)
    return osmos_fail(err, "out of memory");
  bool matched = n_ids && n_ids == n;
  for (size_t k = 0; matched && k < n_ids; k++)
  {
    size_t hits = 0;
    for (size_t i = 0; i < n; i++)
      if (equal(response_id(bmsgs[i]), ids[k]))
        hits++, order[k] = msgs[i];
    matched = hits == 1;
  }
  head(b, t, "tool", 4);
  bool ok = true;
  for (size_t i = 0; ok && i < n; i++)
    ok = tool_response(b, matched ? order[i] : msgs[i], t, err);
  if (order != stk)
    free(order);
  if (ok)
    json_puts(b, t->end);
  return ok;
}

static bool name_ok(const Json *s)
{
  return s && s->type == JSON_STRING && s->len > 0 && !memchr(s->s, '<', s->len) && !memchr(s->s, '\0', s->len);
}

/* an assistant turn: its think block, content, calls; its calls' ids (all, or none: *n_ids 0) */
static bool assistant(JsonBuf *b, const Json *m, const Json *bm, bool think_kept, const HchatTokens *t,
                      const Json ***ids_buf, size_t *ids_cap, size_t *n_ids, char *err)
{
  const Json *r = json_get(m, "reasoning"), *rc = json_get(m, "reasoning_content");
  const Json *text = r && r->type == JSON_STRING && r->len ? r : rc && rc->type == JSON_STRING && rc->len ? rc : NULL;
  head(b, t, "assistant", 9);
  json_puts(b, t->think);
  if (think_kept && text)
    json_put(b, text->s, text->len);
  json_puts(b, t->think_end);
  if (!content(b, json_get(m, "content"), err))
    return false;
  const Json *calls = json_get(m, "tool_calls"), *bcalls = json_get(bm, "tool_calls");
  *n_ids = 0;
  if (calls && calls->type != JSON_NULL && calls->type != JSON_ARRAY)
    return osmos_fail(err, "an assistant's tool_calls not an array");
  if (calls && calls->type == JSON_ARRAY && calls->n)
  {
    const Json *id_src = bcalls && bcalls->type == JSON_ARRAY && bcalls->n == calls->n ? bcalls : calls;
    if (id_src->n > *ids_cap)
    {
      const Json **nv = realloc(*ids_buf, id_src->n * sizeof *nv);
      if (!nv)
        return osmos_fail(err, "out of memory");
      *ids_buf = nv, *ids_cap = id_src->n;
    }
    bool complete = true;
    for (size_t i = 0; i < id_src->n; i++)
    {
      const Json *id = json_get(id_src->item[i], "id");
      if (!json_truthy(id))
        id = json_get(id_src->item[i], "tool_call_id");
      if (json_truthy(id))
        (*ids_buf)[(*n_ids)++] = id;
      else
        complete = false;
    }
    if (!complete)
      *n_ids = 0;
    json_puts(b, t->calls);
    for (size_t i = 0; i < calls->n; i++)
    {
      const Json *f = chat_fn_of(calls->item[i]), *name = json_get(f, "name"), *args = json_get(f, "arguments");
      if (!name_ok(name))
        return osmos_fail(err, "a tool call without a name, or its name empty / holding '<' or NUL");
      if (args && args->type != JSON_NULL && args->type != JSON_OBJECT)
        return osmos_fail(err, "a tool call's arguments not an object");
      json_puts(b, t->call), json_put(b, name->s, name->len);
      for (size_t k = 0; args && args->type == JSON_OBJECT && k < args->n; k++)
      {
        if (memchr(args->key[k], '<', args->klen[k]) || memchr(args->key[k], '\0', args->klen[k]))
          return osmos_fail(err, "a tool call's argument key holding '<' or NUL");
        json_puts(b, t->key), json_put(b, args->key[k], args->klen[k]), json_puts(b, t->key_end), json_puts(b, t->value);
        if (args->item[k]->type == JSON_STRING)
          json_put(b, args->item[k]->s, args->item[k]->len);
        else
          json_dump(b, args->item[k]);
        json_puts(b, t->value_end);
      }
      json_puts(b, t->call_end);
    }
    json_puts(b, t->calls_end);
  }
  json_puts(b, t->end);
  return true;
}

bool hchat_render_with(const Json *messages, const Json *branch, const Json *tools, const char *effort, int preserve,
                       const HchatTokens *t, JsonBuf *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!t)
    return osmos_fail(err, "no tokens");
  if (!chat_validate_render(messages, branch, tools, true, NULL, out, err))
    return false;
  if (tools && tools->type == JSON_NULL)
    tools = NULL;
  const char *e = effort ? effort : "high";
  if (!effort_known(t, e))
  {
    char why[OSMOS_ERR];
    snprintf(why, sizeof why, "reasoning_effort error : %.64s, not one the template names", e);
    return osmos_fail(err, "%s", why);
  }
  const Json *br = branch ? branch : messages;
  const bool has_tools = json_truthy(tools), keep = preserve < 0 ? has_tools : preserve > 0;
  const bool thinks = strcmp(e, "no_think") != 0;
  /* the normed messages' count and the last user turn's place among them (a tool run one) */
  size_t last_user = (size_t)-1, normed = 0;
  for (size_t i = 0; i < br->n; normed++)
  {
    const bool tool = is_jstr(chat_role_of(br->item[i]), "tool");
    if (is_jstr(chat_role_of(br->item[i]), "user"))
      last_user = normed;
    for (i++; tool && i < br->n && is_jstr(chat_role_of(br->item[i]), "tool");)
      i++;
  }
  if (!messages->n || !is_jstr(chat_role_of(br->item[0]), "system"))
  {
    head(out, t, "system", 6);
    if (has_tools && !tools_prompt(out, tools, t, err))
      return false;
    json_puts(out, t->mode), json_puts(out, "reasoning_effort:"), json_puts(out, e), json_puts(out, t->end);
  }
  const Json **ids = NULL;
  size_t ids_cap = 0, n_ids = 0;
  bool last_assistant = false, ok = true;
  for (size_t i = 0, k = 0; ok && i < messages->n; k++)
  {
    const Json *m = messages->item[i], *bm = br->item[i];
    const Json *role = chat_role_of(bm);
    if (!chat_role_ok(role))
    {
      ok = osmos_fail(err, "a message's role: non-empty string without control chars or '<'/'>'");
      break;
    }
    if (is_jstr(role, "tool"))
    {
      const size_t i0 = i;
      while (i < messages->n && is_jstr(chat_role_of(br->item[i]), "tool"))
        i++;
      ok = cluster(out, (const Json *const *)&messages->item[i0], (const Json *const *)&br->item[i0], i - i0, ids, n_ids,
                   t, err);
      n_ids = 0, last_assistant = false;
      continue;
    }
    i++;
    if (is_jstr(role, "system"))
    {
      head(out, t, "system", 6);
      if (k == 0)
      {
        JsonBuf c = {0};
        ok = content(&c, json_get(m, "content"), err);
        if (ok && c.oom)
          ok = osmos_fail(err, "out of memory");
        if (ok && has_tools)
          ok = tools_prompt(out, tools, t, err);
        if (ok && has_tools && c.n)
          json_puts(out, "\n\n");
        if (ok)
          json_put(out, c.p ? c.p : "", c.n);
        free(c.p);
        if (ok)
          json_puts(out, t->mode), json_puts(out, "reasoning_effort:"), json_puts(out, e);
      }
      else
        ok = content(out, json_get(m, "content"), err);
      if (ok)
        json_puts(out, t->end);
      n_ids = 0;
    }
    else if (is_jstr(role, "assistant"))
    {
      const bool kept = thinks && (keep || last_user == (size_t)-1 || k > last_user);
      ok = assistant(out, m, bm, kept, t, &ids, &ids_cap, &n_ids, err);
    }
    else
    {
      const Json *mr = chat_role_of(m);
      if (!chat_role_ok(mr))
        ok = osmos_fail(err, "a message's role: non-empty string without control chars or '<'/'>'");
      else
      {
        head(out, t, mr->s, mr->len);
        ok = content(out, json_get(m, "content"), err);
        if (ok)
          json_puts(out, t->end);
      }
      n_ids = 0;
    }
    last_assistant = is_jstr(role, "assistant");
  }
  free(ids);
  if (ok && !last_assistant)
  {
    head(out, t, "assistant", 9), json_puts(out, t->think);
    if (!thinks)
      json_puts(out, t->think_end);
  }
  return ok && (!out->oom || osmos_fail(err, "out of memory"));
}

bool hchat_render(const Json *messages, const Json *tools, const char *effort, int preserve, const HchatTokens *t,
                  JsonBuf *out, char err[OSMOS_ERR])
{
  return hchat_render_with(messages, NULL, tools, effort, preserve, t, out, err);
}
