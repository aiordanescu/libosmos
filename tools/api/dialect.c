#include <string.h>

#include "chat_impl.h"
#include "dialect.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/chat_qwen4.h"

/* each family's chat: DeepSeek's encoding (osmos/text/chat.h), Qwen's template (osmos/text/chat_qwen.h), Inkling's
   (osmos/text/chat_ink2.h) */

static bool ds_render(const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  return chat_render(r->messages, r->mode, r->effort, out, err);
}

static bool ds_parse(const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out, char err[OSMOS_ERR])
{
  return chat_parse_shaped(text, shape, n, r->mode, out, err);
}

static bool qwen_render(const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  return qchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode,
                           r->level[0] ? r->level : NULL, r->preserve, out, err);
}

static bool qwen4_render(const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  return q4chat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode,
                            r->level[0] ? r->level : NULL, r->preserve, out, err);
}

static bool qwen_parse(const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  return qchat_parse_shaped(text, shape, n, r->mode, r->tools, out, err);
}

/* the last message an answer or a tool's result: reasoning since the last user message, which a new one ends */
static bool past_user(const Request *r)
{
  const Json *ms = r->messages;
  const Json *last = ms && ms->n ? ms->item[ms->n - 1] : NULL;
  const char *role = last ? json_str(last, "role") : NULL;
  return role && strcmp(role, "user") != 0;
}

/* DeepSeek's encoding drops an earlier answer's reasoning unless tools are given (chat.c's drop) */
static bool ds_drops(const Request *r)
{
  for (size_t i = 0; r->messages && i < r->messages->n; i++)
  {
    const Json *t = json_get(r->messages->item[i], "tools");
    if (t && t->type == JSON_ARRAY && t->n)
      return false;
  }
  return r->mode == CHAT_THINKING && past_user(r);
}

/* Qwen's template drops it unless preserve_thinking (the request's, on unless false) */
static bool qwen_drops(const Request *r) { return r->mode == CHAT_THINKING && !r->preserve && past_user(r); }

static bool lfm3_render(const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  return lchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode, r->preserve, out, err);
}

static bool lfm3_parse(const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  return lchat_parse_shaped(text, shape, n, r->mode, r->tools, out, err);
}

static bool ink2_render(const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  return ichat_render(r->messages, r->tools, r->effort_value, out, err);
}

static bool ink2_parse(const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  (void)r;
  return ichat_parse_shaped(text, shape, n, out, err);
}

static bool mc5_render(const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  return mchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode, out, err);
}

static bool mc5_parse(const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                      char err[OSMOS_ERR])
{
  return mchat_parse_shaped(text, shape, n, r->mode, r->tools, out, err);
}

static long ink2_header(const char *p, size_t n, DialectField *field)
{
  IchatBlock kind;
  const long h = ichat_header(p, n, &kind);
  if (h < 0)
    return h;
  *field = kind == ICHAT_BLOCK_THINKING ? DIALECT_REASONING : kind == ICHAT_BLOCK_TEXT ? DIALECT_CONTENT : DIALECT_DONE;
  return h;
}

/* Hy4-flash's (osmos/text/chat_hy4.h): its special tokens and efforts its template's, set once by dialect_of */
static HchatTokens hy4_t;
static const char *hy4_refused[HCHAT_REFUSED + 1];

static const char *hy4_effort(const Request *r) { return r->mode == CHAT_PLAIN ? "no_think" : r->level[0] ? r->level : NULL; }

static bool hy4_render(const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  if (r->mode == CHAT_PLAIN && r->level[0])
  {
    bool ok = false;
    for (int i = 0; i < HCHAT_EFFORTS && hy4_t.efforts[i][0]; i++)
      ok = ok || !strcmp(hy4_t.efforts[i], r->level);
    if (!ok)
      return osmos_fail(err, "reasoning_effort error : %.64s, not one the template names", r->level);
  }
  return hchat_render(r->messages, r->tools, hy4_effort(r), r->preserve_given ? r->preserve : -1, &hy4_t, out, err);
}

static bool hy4_parse(const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                      char err[OSMOS_ERR])
{
  return hchat_parse_shaped(text, shape, n, r->mode == CHAT_THINKING, r->tools, &hy4_t, out, err);
}

/* Hy4's template drops it unless preserved_thinking (given, or on with tools) */
static bool hy4_drops(const Request *r)
{
  const bool keep = r->preserve_given ? r->preserve : r->tools && r->tools->n;
  return r->mode == CHAT_THINKING && !keep && past_user(r);
}

static Dialect hy4_dialect = {"hy_v4_flash", NULL, NULL, NULL, false, hy4_refused, request_hy4, hy4_render, hy4_parse,
                              hy4_drops, NULL, NULL, NULL, NULL, false, false, NULL};

/* the hy4 dialect's markers from the model's template, or NULL: not Hy4-flash's template */
static const Dialect *hy4_of(const char *tmpl)
{
  char err[OSMOS_ERR] = "";
  if (!tmpl || !hchat_from_template(tmpl, &hy4_t, err))
    return NULL;
  hchat_refused(&hy4_t, hy4_refused);
  hy4_dialect.eos = hy4_t.end, hy4_dialect.think_end = hy4_t.think_end, hy4_dialect.calls_open = hy4_t.calls;
  hy4_dialect.answer_after = hy4_t.think_end;
  return &hy4_dialect;
}

static const Dialect kDialects[] = {
    {"deepseek41", CHAT_EOS, CHAT_THINK_END, CHAT_CALLS_START, false, chat_refused, request_ds, ds_render, ds_parse,
     ds_drops, CHAT_THINK_END, NULL, NULL, NULL, false, true, NULL},
    {"qwen4exp", QCHAT_EOS, QCHAT_THINK_END, QCHAT_CALL_OPEN, true, qchat_refused, request_qwen, qwen_render, qwen_parse,
     qwen_drops, QCHAT_THINK_END, NULL, NULL, NULL, true, false, QCHAT_IMAGE_PAD},
    /* LFM3's (osmos1.7b): ChatML with <think>, Qwen3.5's calls - its template drops reasoning before the last user
       message unless preserve_thinking (the request's, off unless true: the template's default) */
    {"lfm3", LCHAT_EOS, QCHAT_THINK_END, QCHAT_CALL_OPEN, true, lchat_refused, request_lfm3, lfm3_render, lfm3_parse,
     qwen_drops, QCHAT_THINK_END, NULL, NULL, NULL, false, false, NULL},
    /* MiniCPM5's: ChatML with <think>, its calls <function name=".."> after the content (the parse cuts there) */
    {"minicpm5_moe", MCHAT_EOS, QCHAT_THINK_END, "<function", true, mchat_refused, request_mc5, mc5_render, mc5_parse,
     NULL, QCHAT_THINK_END, NULL, NULL, NULL, false, false, NULL},
    /* Inkling's turn: blocks, the thinking optional (none at effort 0) - no answer-after (a block's end is every
       block's: the rule would refuse a text block's end of turn) */
    {"inkling2", ICHAT_EOS, ICHAT_END, ICHAT_CALL, false, ichat_refused, request_ink2, ink2_render, ink2_parse,
     NULL, NULL, ink2_header, ICHAT_END, ichat_loose, false, false, NULL},
    {"inkling2_loop", ICHAT_EOS, ICHAT_END, ICHAT_CALL, false, ichat_refused, request_ink2, ink2_render, ink2_parse,
     NULL, NULL, ink2_header, ICHAT_END, ichat_loose, false, false, NULL},
};

static const Dialect kQwen4Dialect = {"qwen4exp",  QCHAT_EOS, QCHAT_THINK_END, QCHAT_CALL_OPEN, true, qchat_refused,
                                      request_qwen4, qwen4_render, qwen_parse, qwen_drops, QCHAT_THINK_END, NULL, NULL,
                                      NULL, true, false, QCHAT_IMAGE_PAD};

const Dialect *dialect_of(const char *arch, const char *pre, const char *tmpl)
{
  if (arch && !strcmp(arch, "hy_v4_flash"))
    return hy4_of(tmpl);
  /* Qwen4 and Qwen3.8 one architecture (qwen4exp): Qwen4 by its pre-tokenizer's name (the tokenizer's own choice
     too), not by its template - a file with no template, or another, is still Qwen4's */
  if (arch && !strcmp(arch, "qwen4exp") && pre && !strcmp(pre, "qwen4"))
    return &kQwen4Dialect;
  for (size_t i = 0; arch && i < sizeof kDialects / sizeof *kDialects; i++)
    if (!strcmp(arch, kDialects[i].arch))
    {
      size_t n = 0;
      while (kDialects[i].refused[n])
        n++;
      return n <= DIALECT_REFUSED_MAX ? &kDialects[i] : NULL;
    }
  return NULL;
}
