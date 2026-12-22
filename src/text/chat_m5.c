/* Mistral 5 (v15.jinja) wire-framing chat prompt renderer (osmos/text/chat_m5.h) */
#include <stdlib.h>
#include <string.h>

#include "chat_m5_impl.h"

static bool emit_content(JsonBuf *out, const M5AggMsg *m, bool allow_think, bool allow_img, char err[OSMOS_ERR])
{
  for (size_t i = 0; i < m->nc; i++)
  {
    if (m->chunks[i].kind == M5_CK_THINK && !allow_think)
      return osmos_fail(err, "thinking chunks are only supported in assistant messages");
    if (m->chunks[i].kind == M5_CK_IMG && !allow_img)
      return osmos_fail(err, "image chunks are only supported in user and tool messages");
  }
  /* v15.jinja trailing single-image-first reordering: 1 image after >=1 non-empty text blocks and nothing after */
  size_t img_idx = SIZE_MAX, n_text = 0;
  bool reorder = allow_img;
  for (size_t i = 0; reorder && i < m->nc; i++)
  {
    if (m->chunks[i].kind == M5_CK_TEXT)
    {
      if (m->chunks[i].n)
      {
        if (img_idx != SIZE_MAX)
          reorder = false;
        else
          n_text++;
      }
    }
    else if (m->chunks[i].kind == M5_CK_IMG && img_idx == SIZE_MAX)
      img_idx = i;
    else
      reorder = false;
  }
  if (reorder && img_idx != SIZE_MAX && n_text > 0)
  {
    json_puts(out, M5CHAT_IMAGE_PAD);
    for (size_t i = 0; i < m->nc; i++)
      if (m->chunks[i].kind == M5_CK_TEXT)
        json_put(out, m->chunks[i].p, m->chunks[i].n);
    return true;
  }
  for (size_t i = 0; i < m->nc; i++)
  {
    const M5Chunk *ck = &m->chunks[i];
    if (ck->kind == M5_CK_TEXT)
      json_put(out, ck->p, ck->n);
    else if (ck->kind == M5_CK_IMG)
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
    if (!nm || nm->type != JSON_STRING || !m5chat_name_ok(nm->s, nm->len))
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

bool m5chat_render_with(const Json *messages, const Json *branch, const Json *tools, const char *effort, JsonBuf *out,
                        char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!chat_validate_render(messages, branch, NULL, false, "Conversation must have at least one message", out, err))
    return false;
  if (!branch)
    branch = messages;
  const char *eff = effort ? effort : "high";
  if (strcmp(eff, "none") && strcmp(eff, "low") && strcmp(eff, "high") && strcmp(eff, "max"))
    return osmos_fail(err, "reasoning_effort must be one of none, low, high, max");

  size_t na = 0;
  M5AggMsg *agg = m5chat_read(messages, branch, &na, err);
  if (!agg)
    return false;

  bool ok = true, emitted_settings = false;
  json_puts(out, M5CHAT_BOS);
  for (size_t i = 0; ok && i < na; i++)
  {
    const M5AggMsg *m = &agg[i];
    if (m->role == M5_R_SYS)
    {
      json_puts(out, M5CHAT_SYS);
      ok = emit_content(out, m, false, false, err);
      json_puts(out, M5CHAT_SYS_END);
    }
    else if (m->role == M5_R_USER)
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
    else if (m->role == M5_R_ASST)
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
  m5chat_agg_free(agg, na);
  return ok;
}

bool m5chat_render(const Json *messages, const Json *tools, const char *effort, JsonBuf *out, char err[OSMOS_ERR])
{
  return m5chat_render_with(messages, messages, tools, effort, out, err);
}
