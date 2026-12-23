#include <stdlib.h>
#include <string.h>

#include "chat_impl.h"

/* encoding.py's messages read for text: process_image_messages' text parts joined (an image refused), and
   merge_tool_messages - a tool message a user turn's tool result, consecutive user turns one */

static bool add_block(Msg *m, int kind, const Json *v, const char *id, size_t idlen)
{
  if (m->nb == m->cap)
  {
    Block *b = realloc(m->blocks, (m->cap = m->cap ? 2 * m->cap : 4) * sizeof *b);
    if (!b)
      return false;
    m->blocks = b;
  }
  m->blocks[m->nb++] = (Block){kind, v, id, idlen};
  return true;
}

/* the image placeholder's text in a string, or in any text part of a list (by length: past a NUL too) - encoding.py
   refuses it in a user's text and its parts and in a tool's content, string or parts */
static bool placeholder(const Json *c)
{
  if (c && c->type == JSON_STRING)
    return memmem(c->s, c->len, CHAT_IMAGE, strlen(CHAT_IMAGE)) != NULL;
  for (size_t k = 0; c && c->type == JSON_ARRAY && k < c->n; k++)
  {
    const Json *x = json_get(c->item[k], "text");
    if (x && x->type == JSON_STRING && memmem(x->s, x->len, CHAT_IMAGE, strlen(CHAT_IMAGE)))
      return true;
  }
  return false;
}

static bool image(const Json *part) /* an image part: text-only here */
{
  const Json *t = json_get(part, "type");
  return is_jstr(t, "image") || is_jstr(t, "image_url");
}

/* a message's content as text: a string, or text parts joined by blank lines (none for null); bc is branch twin */
static bool text_of(Msg *m, const Json *c, const Json *bc, char *err)
{
  if (!c || c->type == JSON_NULL)
    return true;
  if (c->type == JSON_STRING)
  {
    if (placeholder(bc) || placeholder(c))
      return chat_fail(err, m->role, "the image placeholder in its text (images: not taken yet)");
    m->content = c->s, m->clen = c->len;
    return true;
  }
  if (c->type != JSON_ARRAY)
    return chat_fail(err, m->role, "content not a string nor parts");
  if (placeholder(bc) || placeholder(c))
    return chat_fail(err, m->role, "the image placeholder in its text (images: not taken yet)");
  JsonBuf b = {0};
  for (size_t i = 0, k = 0; i < c->n; i++)
  {
    if (image(c->item[i]))
      return free(b.p), chat_fail(err, m->role, "an image part (images: not taken yet)");
    const Json *t = json_get(c->item[i], "type"), *x = json_get(c->item[i], "text");
    if (is_jstr(t, "text")) /* by its length: a NUL in it kept */
      json_puts(&b, k++ ? "\n\n" : ""),
          json_put(&b, x && x->type == JSON_STRING ? x->s : "", x && x->type == JSON_STRING ? x->len : 0);
  }
  json_puts(&b, "");
  if (b.oom)
    return free(b.p), chat_fail(err, m->role, "out of memory");
  m->joined = b.p, m->content = b.p, m->clen = b.n;
  return true;
}

static Msg *last_user_turn(Msg *ms, size_t n)
{
  return n && strcmp(ms[n - 1].role, "user") == 0 ? &ms[n - 1] : NULL; /* encoding.py's: any user turn, its blocks
                                                                           none or many */
}

static Msg *read_fail(Msg *ms, size_t n)
{
  for (size_t i = 0; ms && i < n; i++)
    free(ms[i].blocks), free(ms[i].joined);
  free(ms);
  return NULL;
}

Msg *chat_read(const Json *src, const Json *branch, size_t *n_out, char *err)
{
  *n_out = 0;
  Msg *ms = calloc(src->n + 1, sizeof *ms);
  size_t n = 0;
  if (!ms)
    return chat_fail(err, "messages", "out of memory"), NULL;
  for (size_t i = 0; i < src->n; i++)
  {
    const Json *s = src->item[i], *bs = branch ? branch->item[i] : s;
    const Json *c = json_get(s, "content"), *bc = json_get(bs, "content");
    const Json *rj_role = json_get(bs, "role");
    if (!rj_role || rj_role->type != JSON_STRING)
      return chat_fail(err, "a message", "no role"), read_fail(ms, n);
    const char *role = rj_role->s;
    if (json_get(s, "task") || json_get(s, "content_blocks"))
      return chat_fail(err, role, "an internal field (task, content_blocks)"), read_fail(ms, n);
    const Json *rj = json_get(s, "reasoning_content"), *brj = json_get(bs, "reasoning_content");
    const char *rc = rj && rj->type == JSON_STRING ? rj->s : NULL;
    const char *brc = brj && brj->type == JSON_STRING ? brj->s : NULL;
    if ((brc && memmem(brc, brj->len, CHAT_IMAGE, strlen(CHAT_IMAGE))) ||
        (rc && memmem(rc, rj->len, CHAT_IMAGE, strlen(CHAT_IMAGE))))
      return chat_fail(err, role, "the image placeholder in its reasoning"), read_fail(ms, n);
    if (is_jstr(rj_role, "tool") || is_jstr(rj_role, "user"))
    {
      if (c && c->type == JSON_NULL)
        return chat_fail(err, role, "content null"), read_fail(ms, n);
      Msg *u = last_user_turn(ms, n), *m = u ? u : &ms[n];
      if (!u)
        *m = (Msg){.role = "user", .src = s, .bsrc = bs}, n++;
      bool ok = true;
      if (placeholder(bc) || placeholder(c))
        return chat_fail(err, role, "the image placeholder in its text"), read_fail(ms, n);
      if (is_jstr(rj_role, "tool"))
      {
        if (c && c->type == JSON_ARRAY)
          for (size_t k = 0; k < c->n; k++)
            if (image(c->item[k]))
              return chat_fail(err, role, "an image part (images: not taken yet)"), read_fail(ms, n);
        if (c && c->type == JSON_OBJECT) /* encoding.py writes its Python repr ({'a': 1}): refused, not guessed */
          return chat_fail(err, role, "content an object (a string, text parts or a number)"), read_fail(ms, n);
        const Json *idj = json_get(bs, "tool_call_id");
        if (!idj || idj->type != JSON_STRING || !idj->len)
          idj = json_get(bs, "call_id");
        const char *id = idj && idj->type == JSON_STRING ? idj->s : "";
        const size_t idlen = idj && idj->type == JSON_STRING ? idj->len : 0;
        ok = add_block(m, BLK_TOOL, c, id, idlen);
      }
      else if (c && c->type == JSON_ARRAY)
        for (size_t k = 0; ok && k < c->n; k++)
        {
          if (image(c->item[k]))
            return chat_fail(err, role, "an image part (images: not taken yet)"), read_fail(ms, n);
          const bool is_text = is_jstr(json_get(c->item[k], "type"), "text");
          ok = add_block(m, is_text ? BLK_TEXT : BLK_OTHER, is_text ? json_get(c->item[k], "text") : c->item[k], NULL, 0);
        }
      else if (!c || c->type == JSON_STRING)
        ok = add_block(m, BLK_TEXT, c, NULL, 0);
      else
        return chat_fail(err, role, "content not a string nor parts"), read_fail(ms, n);
      if (!ok)
        return chat_fail(err, role, "out of memory"), read_fail(ms, n);
      continue;
    }
    if (!is_jstr(rj_role, "system") && !is_jstr(rj_role, "assistant") && !is_jstr(rj_role, "latest_reminder"))
      return chat_fail(err, role, "a role the encoding does not take"), read_fail(ms, n);
    ms[n] = (Msg){.role = role, .src = s, .bsrc = bs, .reasoning = rc, .rlen = rc ? rj->len : 0};
    if (!text_of(&ms[n++], c, bc, err))
      return read_fail(ms, n);
    if (is_jstr(rj_role, "latest_reminder") && !ms[n - 1].content)
      return chat_fail(err, role, "no content"), read_fail(ms, n);
  }
  *n_out = n;
  return ms;
}
