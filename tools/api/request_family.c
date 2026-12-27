/* Family-specific chat request readers (Qwen3.8, Qwen4, Hy4-flash, Inkling-2, LFM3, MiniCPM5):
   preserve_thinking is validated once in request.c; here each family validates its own reasoning_effort and builds
   canonical messages + tools */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api.h"
#include "dialect.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"

static bool effort_short_str(const Json *eff, size_t cap)
{
  return eff->type == JSON_STRING && eff->len < cap && !json_has_nul(eff);
}

static bool finish_family(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const size_t budget = r->tree_budget ? r->tree_budget : API_TREE_MAX;
  if (!request_messages(json_get(body, "messages"), budget, &r->messages, err))
    return false;
  return request_tools(body, budget, &r->tools, err);
}

static bool check_binary_effort(const Json *eff, const char *family, char err[OSMOS_ERR])
{
  if (eff && eff->type != JSON_NULL &&
      (eff->type != JSON_STRING || (!json_eq(eff->s, eff->len, "none") && !json_eq(eff->s, eff->len, "high"))))
    return osmos_fail(err, "reasoning_effort: %s's template has no effort levels (high: thinking on, none: off)",
                      family);
  return true;
}

bool request_qwen(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body, r);
  if (eff && eff->type != JSON_NULL)
  {
    if (!effort_short_str(eff, sizeof r->level) ||
        (!json_eq(eff->s, eff->len, "none") && !json_eq(eff->s, eff->len, "low") &&
         !json_eq(eff->s, eff->len, "medium") && !json_eq(eff->s, eff->len, "high") &&
         !json_eq(eff->s, eff->len, "xhigh")))
      return osmos_fail(err, "reasoning_effort: invalid reasoning effort (expected low, medium, high, xhigh or none)");
    if (r->mode == CHAT_THINKING)
      memcpy(r->level, eff->s, eff->len + 1);
  }
  return finish_family(body, r, err);
}

bool request_qwen4(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body, r);
  if (eff && eff->type != JSON_NULL)
  {
    if (!effort_short_str(eff, sizeof r->level))
      return osmos_fail(
          err, "reasoning_effort: invalid reasoning effort (expected xhigh, high, medium, low, minimal, off or none)");
    if (r->mode == CHAT_THINKING)
    {
      const char *word = json_eq(eff->s, eff->len, "xhigh")                                    ? "xhigh"
                         : json_eq(eff->s, eff->len, "high") || json_eq(eff->s, eff->len, "medium") ? "high"
                         : json_eq(eff->s, eff->len, "low") || json_eq(eff->s, eff->len, "minimal") ? "low"
                                                                                                    : NULL;
      if (!word)
        return osmos_fail(
            err, "reasoning_effort: invalid reasoning effort (expected xhigh, high, medium, low, minimal, off or none)");
      snprintf(r->level, sizeof r->level, "%s", word);
    }
  }
  return finish_family(body, r, err);
}

static bool hy4_has_effort(const HchatTokens *ht, const char *name)
{
  for (int i = 0; i < HCHAT_EFFORTS && ht->efforts[i][0]; i++)
    if (!strcmp(ht->efforts[i], name))
      return true;
  return false;
}

bool request_hy4(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *eff = request_effort(body, r);
  if (eff && eff->type != JSON_NULL && !effort_short_str(eff, sizeof r->level))
  {
    char list[128] = "no_think, high, max";
    if (d && d->hy4 && d->hy4->efforts[0][0])
    {
      size_t w = 0;
      for (int i = 0; i < HCHAT_EFFORTS && d->hy4->efforts[i][0] && w + 20 < sizeof list; i++)
        w += (size_t)snprintf(list + w, sizeof list - w, "%s%s", i ? ", " : "", d->hy4->efforts[i]);
    }
    return osmos_fail(err, "reasoning_effort: %s or none", list);
  }
  if (eff && eff->type == JSON_STRING && r->mode == CHAT_THINKING)
  {
    const char *mapped = NULL;
    if (d && d->hy4 && d->hy4->efforts[0][0])
    {
      for (int i = 0; i < HCHAT_EFFORTS && d->hy4->efforts[i][0]; i++)
        if (json_eq(eff->s, eff->len, d->hy4->efforts[i]))
          mapped = d->hy4->efforts[i];
      if (!mapped)
      {
        const bool hi_tier = json_eq(eff->s, eff->len, "xhigh") || json_eq(eff->s, eff->len, "max");
        const bool std_tier = json_eq(eff->s, eff->len, "minimal") || json_eq(eff->s, eff->len, "low") ||
                              json_eq(eff->s, eff->len, "medium") || json_eq(eff->s, eff->len, "high");
        if (hi_tier && hy4_has_effort(d->hy4, "max"))
          mapped = "max";
        else if ((hi_tier || std_tier) && hy4_has_effort(d->hy4, "high"))
          mapped = "high";
      }
      if (!mapped)
        return osmos_fail(err, "reasoning_effort error : %.64s, not one the template names", eff->s);
    }
    if (mapped)
      snprintf(r->level, sizeof r->level, "%s", mapped);
    else
      memcpy(r->level, eff->s, eff->len + 1);
  }
  if (!r->preserve_given && r->preserve_set)
    r->preserve_given = true, r->preserve = r->preserve_default;
  return finish_family(body, r, err);
}

bool request_ink2(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body, r);
  if (eff && eff->type != JSON_NULL)
  {
    if (eff->type == JSON_STRING)
    {
      if (json_has_nul(eff))
        return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
      const char *p = eff->s + qchat_space_lead(eff->s, eff->len), *q = eff->s + eff->len;
      q -= q > p ? qchat_space_trail(p, (size_t)(q - p)) : 0;
      static const char *const names[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
      bool ok = false;
      for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        ok = ok || json_eq(p, (size_t)(q - p), names[i]);
      if (!ok)
        return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
    }
    else if (eff->type == JSON_INT || eff->type == JSON_FLOAT)
    {
      double v = 0;
      if (!json_num_f64(eff, &v) || v < 0.0 || v > 0.99)
        return osmos_fail(err, "reasoning_effort must be in [0.0, 0.99]");
    }
    else
      return osmos_fail(err, "reasoning_effort: a name (none, minimal, low, medium, high, xhigh, max) or a number");
  }
  static const Json off = {.type = JSON_STRING, .s = (char *)"none", .len = 4};
  if (r->mode == CHAT_PLAIN)
    eff = &off;
  if (eff && eff->type != JSON_NULL)
  {
    size_t rem = r->tree_budget ? r->tree_budget : API_TREE_MAX;
    bool budget_hit = false;
    r->effort_value = json_clone_within(eff, &rem, &budget_hit);
    if (!r->effort_value)
      return osmos_fail(err, "%s", budget_hit ? "json: past its memory budget" : "out of memory");
  }
  return finish_family(body, r, err);
}

bool request_lfm3(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  return check_binary_effort(request_effort(body, r), "LFM3", err) && finish_family(body, r, err);
}

bool request_mc5(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  return check_binary_effort(request_effort(body, r), "MiniCPM5", err) && finish_family(body, r, err);
}

bool request_cascade(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  return check_binary_effort(request_effort(body, r), "Cascade 3", err) && finish_family(body, r, err);
}

bool request_m5(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  const Json *eff = request_effort(body, r);
  if (eff && eff->type != JSON_NULL && !effort_short_str(eff, sizeof r->level))
    return osmos_fail(err, "reasoning_effort: none, minimal, low, medium, high, or max");
  if (r->mode == CHAT_PLAIN)
    snprintf(r->level, sizeof r->level, "none");
  else if (eff && eff->type == JSON_STRING)
  {
    /* the pack's own levels, plus OpenAI's words mapped as Qwen4 does (medium, a client's default -> high) */
    const char *word = json_eq(eff->s, eff->len, "low") || json_eq(eff->s, eff->len, "minimal") ? "low"
                       : json_eq(eff->s, eff->len, "high") || json_eq(eff->s, eff->len, "medium") ? "high"
                       : json_eq(eff->s, eff->len, "max")                                         ? "max"
                                                                                                  : NULL;
    if (!word)
      return osmos_fail(err, "reasoning_effort: none, minimal, low, medium, high, or max");
    snprintf(r->level, sizeof r->level, "%s", word);
  }
  return finish_family(body, r, err);
}

bool request_muse(const Dialect *d, const Json *body, Request *r, char err[OSMOS_ERR])
{
  (void)d;
  if (r->mode == CHAT_PLAIN)
    return osmos_fail(err, "muse-glimmer always reasons; set reasoning_effort to low, medium, high, or xhigh");
  const Json *eff = request_effort(body, r);
  if (eff && eff->type != JSON_NULL)
  {
    if (!effort_short_str(eff, sizeof r->level) ||
        (!json_eq(eff->s, eff->len, "low") && !json_eq(eff->s, eff->len, "medium") &&
         !json_eq(eff->s, eff->len, "high") && !json_eq(eff->s, eff->len, "xhigh")))
      return osmos_fail(err, "reasoning_effort: low, medium, high, or xhigh");
    memcpy(r->level, eff->s, eff->len + 1);
  }
  JsonBuf rf = {0};
  if (!request_format(body, &rf, err))
    return free(rf.p), false;
  if (rf.n > 0)
  {
    JsonBuf wrap = {0};
    json_puts(&wrap, "{\"type\": \"json_schema\", \"json_schema\": {\"schema\": ");
    json_put(&wrap, rf.p, rf.n);
    json_puts(&wrap, "}}");
    free(rf.p);
    if (wrap.oom)
      return free(wrap.p), osmos_fail(err, "out of memory");
    const size_t budget = r->tree_budget ? r->tree_budget : API_TREE_MAX;
    char jerr[OSMOS_ERR] = "";
    r->response_format = json_parse_within(wrap.p, wrap.n, budget, NULL, jerr);
    free(wrap.p);
    if (!r->response_format)
      return osmos_fail(err, "%s", jerr[0] ? jerr : "out of memory");
  }
  else
    free(rf.p);
  return finish_family(body, r, err);
}
