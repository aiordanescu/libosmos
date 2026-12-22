/* each family's chat dialect (dialect.h): zero mutable globals (Hy4 template tokens live in caller-owned
   DialectStore), DIALECT_REFUSED_MAX enforced on every dialect */
#include <stdio.h>
#include <string.h>

#include "chat_impl.h"
#include "osmos/text/chat_cascade.h"
#include "dialect.h"
#include "osmos/text/chat_hy4.h"
#include "osmos/text/chat_ink2.h"
#include "osmos/text/chat_lfm3.h"
#include "osmos/text/chat_m5.h"
#include "osmos/text/chat_mc5.h"
#include "osmos/text/chat_muse.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/chat_qwen4.h"

static bool ds_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return chat_render_with(r->messages, r->branch ? r->branch : r->messages, r->mode, r->effort, out, err);
}

static bool ds_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                     char err[OSMOS_ERR])
{
  (void)d;
  return chat_parse_shaped(text, shape, n, r->mode, out, err);
}

static void ds_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d;
  chat_loose(text, shape, n, r->mode, out);
}

static bool qwen_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return qchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode,
                           r->level[0] ? r->level : NULL, r->preserve, out, err);
}

static bool qwen4_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return q4chat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode,
                            r->level[0] ? r->level : NULL, r->preserve, out, err);
}

static bool qwen_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  (void)d;
  return qchat_parse_shaped(text, shape, n, r->mode, r->tools, out, err);
}

static void qwen_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d;
  qchat_loose(text, shape, n, r->mode, r->tools, out);
}

static bool qwen4_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                        char err[OSMOS_ERR])
{
  (void)d;
  return q4chat_parse_shaped(text, shape, n, r->mode, r->tools, out, err);
}

static void qwen4_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d;
  q4chat_loose(text, shape, n, r->mode, r->tools, out);
}

static bool past_user(const Request *r)
{
  const Json *ms = r->messages;
  const Json *last = ms && ms->n ? ms->item[ms->n - 1] : NULL;
  const char *role = last ? json_str(last, "role") : NULL;
  return role && strcmp(role, "user") != 0;
}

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

static bool qwen_drops(const Request *r) { return r->mode == CHAT_THINKING && !r->preserve && past_user(r); }

static bool lfm3_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return lchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode, r->preserve, out, err);
}

static bool lfm3_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  (void)d;
  return lchat_parse_shaped(text, shape, n, r->mode, r->tools, out, err);
}

static void lfm3_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d;
  lchat_loose(text, shape, n, r->mode, r->tools, out);
}

static bool ink2_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return ichat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools,
                           r->branch_tools ? r->branch_tools : r->tools, r->effort_value, out, err);
}

static bool ink2_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  (void)d, (void)r;
  return ichat_parse_shaped(text, shape, n, out, err);
}

static void ink2_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d, (void)r;
  ichat_loose(text, shape, n, out);
}

static bool mc5_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return mchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode, out, err);
}

static bool mc5_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                      char err[OSMOS_ERR])
{
  (void)d;
  return mchat_parse_shaped(text, shape, n, r->mode, r->tools, out, err);
}

static void mc5_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d;
  mchat_loose(text, shape, n, r->mode, r->tools, out);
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

static bool m5_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  const char *eff = r->level[0] ? r->level : (r->mode == CHAT_PLAIN ? "none" : "high");
  return m5chat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, eff, out, err);
}

static bool m5_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                     char err[OSMOS_ERR])
{
  (void)d, (void)r;
  return m5chat_parse_shaped(text, shape, n, out, err);
}

static void m5_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d, (void)r;
  m5chat_loose(text, shape, n, out);
}

static long m5_header(const char *p, size_t n, DialectField *field)
{
  M5chatBlock kind;
  const long h = m5chat_header(p, n, &kind);
  if (h < 0)
    return h;
  *field = kind == M5CHAT_BLOCK_THINKING ? DIALECT_REASONING
         : kind == M5CHAT_BLOCK_TEXT     ? DIALECT_CONTENT
                                         : DIALECT_DONE;
  return h;
}

static bool muse_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return musechat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools,
                              r->branch_tools ? r->branch_tools : r->tools, r->response_format,
                              r->branch_response_format ? r->branch_response_format : r->response_format,
                              r->level[0] ? r->level : NULL, out, err);
}

static bool muse_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                       char err[OSMOS_ERR])
{
  (void)d;
  return musechat_parse_shaped(text, shape, n, r->tools, out, err);
}

static void muse_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  (void)d;
  musechat_loose_with(text, shape, n, r->tools, out);
}

static long muse_header(const char *p, size_t n, DialectField *field)
{
  MuseBlock kind;
  const long h = musechat_header(p, n, &kind);
  if (h < 0)
    return h;
  *field = kind == MUSE_BLOCK_SELF                                         ? DIALECT_REASONING
         : (kind == MUSE_BLOCK_COMMENTARY || kind == MUSE_BLOCK_USER) ? DIALECT_CONTENT
                                                                      : DIALECT_DONE;
  return h;
}

static const char *hy4_effort(const Request *r)
{
  return r->mode == CHAT_PLAIN ? "no_think" : r->level[0] ? r->level : NULL;
}

static bool hy4_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  const HchatTokens *ht = d->hy4;
  if (!ht)
    return osmos_fail(err, "hy4 dialect missing template tokens");
  return hchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, hy4_effort(r),
                           r->preserve_given ? (int)r->preserve : -1, ht, out, err);
}

static bool hy4_parse(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out,
                      char err[OSMOS_ERR])
{
  return d->hy4 ? hchat_parse_shaped(text, shape, n, r->mode == CHAT_THINKING, r->tools, d->hy4, out, err)
                : osmos_fail(err, "hy4 dialect missing template tokens");
}

static void hy4_loose(const Dialect *d, const Request *r, const char *text, const char *shape, size_t n, JsonBuf *out)
{
  hchat_loose(text, shape, n, r->mode == CHAT_THINKING, r->tools, d->hy4, out);
}

static bool hy4_drops(const Request *r)
{
  const bool keep = r->preserve_given ? r->preserve : (r->tools && r->tools->n);
  return r->mode == CHAT_THINKING && !keep && past_user(r);
}

static bool refused_within_cap(const Dialect *d)
{
  size_t n = 0;
  while (d->refused && d->refused[n])
    n++;
  return n <= DIALECT_REFUSED_MAX;
}

static const Dialect *hy4_of(const char *tmpl, DialectStore *store)
{
  if (!tmpl || !store)
    return NULL;
  memset(store, 0, sizeof *store);
  char err[OSMOS_ERR] = "";
  if (!hchat_from_template(tmpl, &store->hy4_t, err))
    return NULL;
  hchat_refused(&store->hy4_t, store->hy4_refused);
  store->custom = (Dialect){
      .arch = "hy_v4_flash",
      .eos = store->hy4_t.end,
      .think_end = store->hy4_t.think_end,
      .calls_open = store->hy4_t.calls,
      .trims = false,
      .refused = store->hy4_refused,
      .read = request_hy4,
      .render = hy4_render,
      .parse = hy4_parse,
      .drops = hy4_drops,
      .answer_after = store->hy4_t.think_end,
      .loose = hy4_loose,
      .has_preserve = true,
      .off_effort = "no_think",
      .hy4 = &store->hy4_t,
  };
  return refused_within_cap(&store->custom) ? &store->custom : NULL;
}

static bool cascade_render(const Dialect *d, const Request *r, JsonBuf *out, char err[OSMOS_ERR])
{
  (void)d;
  return cchat_render_with(r->messages, r->branch ? r->branch : r->messages, r->tools, r->mode, out, err);
}

static const Dialect kDialects[] = {
    {"deepseek41", CHAT_EOS, NULL, CHAT_THINK_END, CHAT_CALLS_START, false, chat_refused, request_ds, ds_render,
     ds_parse, ds_drops, CHAT_THINK_END, NULL, NULL, ds_loose, NULL, false, false, true, NULL, NULL, NULL},
    {"qwen4exp", QCHAT_EOS, NULL, QCHAT_THINK_END, QCHAT_CALL_OPEN, true, qchat_refused, request_qwen, qwen_render,
     qwen_parse, qwen_drops, QCHAT_THINK_END, NULL, NULL, qwen_loose, NULL, true, true, false, QCHAT_IMAGE_PAD, NULL,
     NULL},
    {"nemotron_h_moe", QCHAT_EOS, NULL, QCHAT_THINK_END, QCHAT_CALL_OPEN, true, qchat_refused, request_cascade,
     cascade_render, qwen_parse, NULL, QCHAT_THINK_END, NULL, NULL, qwen_loose, NULL, false, false, false, NULL, NULL,
     NULL},
    {"lfm3", LCHAT_EOS, NULL, QCHAT_THINK_END, QCHAT_CALL_OPEN, true, lchat_refused, request_lfm3, lfm3_render,
     lfm3_parse, qwen_drops, QCHAT_THINK_END, NULL, NULL, lfm3_loose, NULL, false, true, false, NULL, NULL, NULL},
    {"minicpm5_moe", MCHAT_EOS, MCHAT_EOS2, QCHAT_THINK_END, MCHAT_CALL_OPEN, true, mchat_refused, request_mc5,
     mc5_render, mc5_parse, NULL, QCHAT_THINK_END, NULL, NULL, mc5_loose, NULL, false, false, false, NULL, NULL, NULL},
    {"inkling2", ICHAT_EOS, NULL, ICHAT_END, ICHAT_CALL, false, ichat_refused, request_ink2, ink2_render, ink2_parse,
     NULL, NULL, ink2_header, ICHAT_END, ink2_loose, NULL, false, false, false, NULL, NULL, NULL},
    {"inkling2_loop", ICHAT_EOS, NULL, ICHAT_END, ICHAT_CALL, false, ichat_refused, request_ink2, ink2_render,
     ink2_parse, NULL, NULL, ink2_header, ICHAT_END, ink2_loose, NULL, false, false, false, NULL, NULL, NULL},
    {"mistral5", M5CHAT_EOS, NULL, M5CHAT_THINK_END, M5CHAT_CALLS, false, m5chat_refused, request_m5, m5_render,
     m5_parse, NULL, M5CHAT_THINK_END, m5_header, NULL, m5_loose, m5chat_message_order, true, false, false,
     M5CHAT_IMAGE_PAD, NULL, NULL},
    {"muse-glimmer", MUSECHAT_EOT, MUSECHAT_EOS, MUSECHAT_EOM, MUSECHAT_CALLS_OPEN, false, musechat_refused,
     request_muse, muse_render, muse_parse, NULL, NULL, muse_header, MUSECHAT_EOM, muse_loose, NULL, false, false,
     true, MUSECHAT_IMAGE_PAD, NULL, NULL},
};

static const Dialect kQwen4Dialect = {"qwen4exp",     QCHAT_EOS,        Q4CHAT_EOS2,
                                      QCHAT_THINK_END, QCHAT_CALL_OPEN,  true,
                                      qchat_refused,  request_qwen4,    qwen4_render,
                                      qwen4_parse,    qwen_drops,       QCHAT_THINK_END,
                                      NULL,           NULL,             qwen4_loose,
                                      q4chat_message_order, true,       true,
                                      false,          QCHAT_IMAGE_PAD,  "off",
                                      NULL};

const Dialect *dialect_resolve(const char *arch, const char *pre, const char *tmpl, DialectStore *store)
{
  if (!arch)
    return NULL;
  if (!strcmp(arch, "hy_v4_flash"))
    return hy4_of(tmpl, store);
  if (!strcmp(arch, "qwen4exp") && pre && !strcmp(pre, "qwen4"))
    return refused_within_cap(&kQwen4Dialect) ? &kQwen4Dialect : NULL;
  for (size_t i = 0; i < sizeof kDialects / sizeof *kDialects; i++)
    if (!strcmp(arch, kDialects[i].arch))
      return refused_within_cap(&kDialects[i]) ? &kDialects[i] : NULL;
  return NULL;
}

const Dialect *dialect_of(const char *arch, const char *pre, const char *tmpl)
{
  return dialect_resolve(arch, pre, tmpl, NULL);
}
