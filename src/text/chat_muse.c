/* Meta Muse-Glimmer-1.5 ATEM Harmony chat prompt renderer (osmos/text/chat_muse.h) */
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "chat_common.h"
#include "chat_muse_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_muse.h"

static bool render_content(JsonBuf *out, const Json *content, const Json *bcontent, char err[OSMOS_ERR])
{
  if (!content || content->type == JSON_NULL)
    return true;
  if (content->type == JSON_STRING)
  {
    muse_esc_g(out, content->s, content->len, muse_guide(content, bcontent), content->len);
    return !out->oom || osmos_fail(err, "out of memory");
  }
  if (content->type != JSON_ARRAY)
    return osmos_fail(err, "message content must be a string, array, or null");
  const size_t bn = bcontent && bcontent->type == JSON_ARRAY ? bcontent->n : 0;
  for (size_t i = 0; i < content->n; i++)
  {
    const Json *p = content->item[i], *bp = i < bn ? bcontent->item[i] : p;
    if (!p || p->type != JSON_OBJECT)
      return osmos_fail(err, "each content part must be an object");
    const Json *ty = json_get(bp, "type");
    const Json *im = json_get(bp, "image"), *iu = json_get(bp, "image_url");
    const bool untyped_img = (!ty || ty->type == JSON_NULL) &&
                             ((im && im->type != JSON_NULL) || (iu && iu->type != JSON_NULL));
    if (is_jstr(ty, "image") || is_jstr(ty, "input_image") || is_jstr(ty, "image_url") || untyped_img)
      json_puts(out, MUSECHAT_IMAGE);
    else if (is_jstr(ty, "video") || is_jstr(ty, "input_video") || is_jstr(ty, "video_url"))
      return osmos_fail(err, "a video: osmos reads text only (no vision placeholder rendered)");
    else if (is_jstr(ty, "text") || is_jstr(ty, "input_text") || is_jstr(ty, "output_text"))
    {
      const Json *tx = json_get(p, "text");
      if (tx && tx->type == JSON_STRING)
        muse_esc_g(out, tx->s, tx->len, muse_guide(tx, json_get(bp, "text")), tx->len);
    }
  }
  return !out->oom || osmos_fail(err, "out of memory");
}

static bool has_ci_needle(const char *s, size_t n, const char *needle)
{
  const size_t m = strlen(needle);
  if (m > n)
    return false;
  for (size_t i = 0; i + m <= n; i++)
  {
    size_t j = 0;
    while (j < m && tolower((unsigned char)s[i + j]) == (unsigned char)needle[j])
      j++;
    if (j == m)
      return true;
  }
  return false;
}

static void rewrite_effort_words(JsonBuf *out, const char *s, size_t n)
{
  static const struct
  {
    const char *from, *to;
    size_t flen;
  } reps[4] = {
      {"Reasoning effort", "Reasoning strength", 16},
      {"Reasoning Effort", "Reasoning Strength", 16},
      {"reasoning effort", "reasoning strength", 16},
      {"REASONING EFFORT", "REASONING STRENGTH", 16},
  };
  for (size_t i = 0; i < n;)
  {
    bool hit = false;
    for (int k = 0; k < 4; k++)
      if (i + reps[k].flen <= n && !memcmp(s + i, reps[k].from, reps[k].flen))
      {
        json_puts(out, reps[k].to), i += reps[k].flen, hit = true;
        break;
      }
    if (!hit)
      json_put(out, s + i, 1), i++;
  }
}

static const char *effort_strength(const char *effort)
{
  if (!effort || !strcmp(effort, "xhigh"))
    return "512";
  if (!strcmp(effort, "high"))
    return "256";
  if (!strcmp(effort, "medium"))
    return "32";
  if (!strcmp(effort, "low"))
    return "8";
  return NULL;
}

typedef struct MuseCallRef
{
  const Json *bid, *fnm, *bfnm;
  size_t ord;
} MuseCallRef;

typedef struct MuseCallIndex
{
  MuseCallRef *v;
  size_t n;
  bool built;
} MuseCallIndex;

static int cmp_jstr(const Json *a, const Json *b)
{
  const size_t n = a->len < b->len ? a->len : b->len;
  const int c = n ? memcmp(a->s, b->s, n) : 0;
  return c ? c : (a->len > b->len) - (a->len < b->len);
}

static int cmp_mcall(const void *pa, const void *pb)
{
  const MuseCallRef *a = pa, *b = pb;
  const int c = cmp_jstr(a->bid, b->bid);
  return c ? c : (a->ord > b->ord) - (a->ord < b->ord);
}

static bool build_call_index(const Json *messages, const Json *branch, MuseCallIndex *idx, char err[OSMOS_ERR])
{
  if (idx->built)
    return true;
  size_t total = 0;
  for (size_t i = 0; i < branch->n; i++)
  {
    const Json *btcs = json_get(branch->item[i], "tool_calls");
    if (btcs && btcs->type == JSON_ARRAY)
      total += btcs->n;
  }
  idx->built = true;
  if (!total)
    return true;
  idx->v = malloc(total * sizeof *idx->v);
  if (!idx->v)
    return osmos_fail(err, "out of memory");
  size_t ord = 0;
  for (size_t i = 0; i < branch->n; i++)
  {
    const Json *tcs = json_get(messages->item[i], "tool_calls"), *btcs = json_get(branch->item[i], "tool_calls");
    if (!btcs || btcs->type != JSON_ARRAY)
      continue;
    const bool aligned = tcs && tcs->type == JSON_ARRAY && tcs->n == btcs->n;
    for (size_t j = 0; j < btcs->n; j++)
    {
      const Json *btc = btcs->item[j], *tc = aligned ? tcs->item[j] : btc;
      const Json *bid = json_get(btc, "id");
      const Json *bfn = json_get(btc, "function"), *fn = json_get(tc, "function");
      const Json *bfnm = bfn && bfn->type == JSON_OBJECT ? json_get(bfn, "name") : NULL;
      const Json *fnm = fn && fn->type == JSON_OBJECT ? json_get(fn, "name") : NULL;
      if (bid && bid->type == JSON_STRING && bid->len && bfnm && bfnm->type == JSON_STRING && bfnm->len)
        idx->v[idx->n++] = (MuseCallRef){bid, (fnm && fnm->type == JSON_STRING && fnm->len) ? fnm : bfnm, bfnm, ord++};
    }
  }
  if (idx->n > 1)
    qsort(idx->v, idx->n, sizeof *idx->v, cmp_mcall);
  return true;
}

/* resolve a tool message's (defused name, branch guide) via O(C log C) index; last matching tool_call_id wins */
static bool resolve_tool_name(const Json *msg, const Json *bmsg, const Json *messages, const Json *branch,
                              MuseCallIndex *idx, const Json **tn_out, const Json **btn_out, char err[OSMOS_ERR])
{
  *tn_out = *btn_out = NULL;
  const Json *bnm = json_get(bmsg, "name"), *nm = json_get(msg, "name");
  if (bnm && bnm->type == JSON_STRING && bnm->len)
    return *btn_out = bnm, *tn_out = (nm && nm->type == JSON_STRING && nm->len) ? nm : bnm, true;
  const Json *btcid = json_get(bmsg, "tool_call_id"), *tcid = json_get(msg, "tool_call_id");
  if (!btcid || btcid->type != JSON_STRING || !btcid->len)
    btcid = json_get(bmsg, "call_id"), tcid = json_get(msg, "call_id");
  if (!btcid || btcid->type != JSON_STRING || !btcid->len)
    return osmos_fail(err, "tool message has no name and no matching tool_call_id");
  if (!build_call_index(messages, branch, idx, err))
    return false;
  /* upper_bound on btcid so v[hi - 1] is the last matching call in conversation order */
  size_t lo = 0, hi = idx->n;
  while (lo < hi)
  {
    const size_t mid = lo + (hi - lo) / 2;
    if (cmp_jstr(idx->v[mid].bid, btcid) <= 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (hi > 0 && cmp_jstr(idx->v[hi - 1].bid, btcid) == 0)
    return *tn_out = idx->v[hi - 1].fnm, *btn_out = idx->v[hi - 1].bfnm, true;
  *btn_out = btcid;
  *tn_out = (tcid && tcid->type == JSON_STRING && tcid->len) ? tcid : btcid;
  return true;
}

static const Json *rf_schema_of(const Json *rf)
{
  if (!rf || rf->type != JSON_OBJECT)
    return NULL;
  if (!is_jstr(json_get(rf, "type"), "json_schema"))
    return NULL;
  const Json *js = json_get(rf, "json_schema");
  const Json *sc = js && js->type == JSON_OBJECT ? json_get(js, "schema") : NULL;
  return sc && sc->type == JSON_OBJECT ? sc : NULL;
}

static bool emit_assistant(JsonBuf *out, const Json *m, const Json *bm, const char *end_tok, char err[OSMOS_ERR])
{
  const Json *r = json_get(m, "reasoning_content"), *br = json_get(bm, "reasoning_content");
  if (!br || br->type == JSON_NULL || (br->type == JSON_STRING && !br->len))
    r = json_get(m, "reasoning"), br = json_get(bm, "reasoning");
  if (r && r->type != JSON_NULL && r->type != JSON_STRING)
    return osmos_fail(err, "reasoning must be a string");
  const bool has_r = r && r->type == JSON_STRING && br && br->type == JSON_STRING && br->len > 0;
  if (has_r)
  {
    json_puts(out, MUSECHAT_START "assistant to=self" MUSECHAT_MSG);
    muse_esc_g(out, r->s, r->len, muse_guide(r, br), r->len);
    json_puts(out, MUSECHAT_EOM);
  }
  JsonBuf body = {0};
  if (!render_content(&body, json_get(m, "content"), json_get(bm, "content"), err))
    return free(body.p), false;
  const Json *tcs = json_get(m, "tool_calls"), *btcs = json_get(bm, "tool_calls");
  if (btcs && btcs->type != JSON_NULL)
  {
    if (btcs->type != JSON_ARRAY || !tcs || tcs->type != JSON_ARRAY || tcs->n != btcs->n)
      return free(body.p), osmos_fail(err, "tool_calls must be an array");
    if (btcs->n)
    {
      if (body.n)
      {
        json_puts(out, MUSECHAT_START "assistant to=commentary" MUSECHAT_MSG);
        json_put(out, body.p, body.n);
        json_puts(out, MUSECHAT_EOM);
      }
      for (size_t i = 0; i < tcs->n; i++)
      {
        const Json *fn = json_get(tcs->item[i], "function");
        const Json *nm = fn && fn->type == JSON_OBJECT ? json_get(fn, "name") : NULL;
        if (!nm || nm->type != JSON_STRING || !nm->len)
          return free(body.p), osmos_fail(err, "tool call missing function name");
        const Json *bf = json_get(btcs->item[i], "function");
        json_puts(out, MUSECHAT_START "assistant to=");
        muse_esc_header_g(out, nm->s, nm->len, muse_guide(nm, json_get(bf, "name")), nm->len);
        json_puts(out, MUSECHAT_MSG);
        if (!muse_render_atem(out, tcs->item[i], btcs->item[i], err))
          return free(body.p), false;
        json_puts(out, i + 1 == tcs->n ? end_tok : MUSECHAT_EOM);
      }
      free(body.p);
      return !out->oom || osmos_fail(err, "out of memory");
    }
  }
  if (body.n || !has_r)
  {
    const Json *rv = json_get(m, "recipient"), *brv = json_get(bm, "recipient");
    const bool has_rec = brv && brv->type == JSON_STRING && brv->len;
    const char *brec = has_rec ? brv->s : "user";
    const size_t brec_n = has_rec ? brv->len : 4;
    const char *rec = (has_rec && rv && rv->type == JSON_STRING && rv->len) ? rv->s : brec;
    const size_t rec_n = (has_rec && rv && rv->type == JSON_STRING && rv->len) ? rv->len : brec_n;
    bool end_turn = false;
    if (brec_n == 4 && !memcmp(brec, "user", 4))
      end_turn = true;
    else if ((brec_n == 4 && !memcmp(brec, "self", 4)) || (brec_n == 10 && !memcmp(brec, "commentary", 10)))
      end_turn = false;
    else
    {
      const Json *et = json_get(bm, "end_turn");
      end_turn = et && et->type == JSON_TRUE;
    }
    json_puts(out, MUSECHAT_START "assistant to=");
    muse_esc_header_g(out, rec, rec_n, has_rec ? muse_guide(rv, brv) : NULL, rec_n);
    json_puts(out, MUSECHAT_MSG);
    if (body.n)
      json_put(out, body.p, body.n);
    json_puts(out, end_turn ? MUSECHAT_EOT : MUSECHAT_EOM);
  }
  free(body.p);
  return !out->oom || osmos_fail(err, "out of memory");
}

bool musechat_render_with(const Json *messages, const Json *branch, const Json *tools, const Json *btools,
                          const Json *response_format, const Json *bresponse_format, const char *effort, JsonBuf *out,
                          char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!chat_validate_render(messages, branch, tools, false, "Conversation must have at least one message", out, err))
    return false;
  if (!branch)
    branch = messages;
  const char *strength = effort_strength(effort);
  if (!strength)
    return osmos_fail(err, "Unsupported reasoning_effort: %.32s. Expected one of: low, medium, high, xhigh.", effort);

  size_t start = 0;
  JsonBuf inst = {0};
  const Json *m0 = messages->item[0], *b0 = branch->item[0];
  const Json *r0 = json_get(b0, "role");
  if (is_jstr(r0, "system") || is_jstr(r0, "developer"))
  {
    JsonBuf raw = {0};
    if (!render_content(&raw, json_get(m0, "content"), json_get(b0, "content"), err))
      return free(raw.p), false;
    rewrite_effort_words(&inst, raw.p, raw.n);
    free(raw.p);
    if (inst.oom)
      return free(inst.p), osmos_fail(err, "out of memory");
    start = 1;
  }

  json_puts(out, MUSECHAT_BOS MUSECHAT_START "system" MUSECHAT_MSG
                 "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                 "Knowledge cutoff: 2026-02-28.");
  if (inst.n)
    json_puts(out, "\n\n"), json_put(out, inst.p, inst.n);
  if (tools && tools->type == JSON_ARRAY && tools->n)
  {
    json_puts(out, "\n\n");
    if (!muse_render_tool_defs(out, tools, btools, err))
      return free(inst.p), false;
  }
  const Json *sc = rf_schema_of(response_format);
  if (sc)
  {
    const Json *bsc = rf_schema_of(bresponse_format ? bresponse_format : response_format);
    json_puts(out, "\n\nIn your final response to the user's latest message the output must adhere to the following "
                   "json schema: ");
    muse_esc_dump_g(out, sc, bsc);
  }
  if (!has_ci_needle(inst.p, inst.n, "reasoning strength:"))
    json_puts(out, "\n\nReasoning strength: "), json_puts(out, strength), json_puts(out, ".");
  free(inst.p);
  json_puts(out, "\n\n");
  if (!muse_render_recipients(out, tools, btools, err))
    return false;
  json_puts(out, MUSECHAT_EOT);

  MuseCallIndex idx = {0};
  bool ok = true;
  for (size_t i = start; ok && i < messages->n; i++)
  {
    const Json *m = messages->item[i], *bm = branch->item[i];
    const Json *role = json_get(bm, "role");
    const Json *nrole = i + 1 < messages->n ? json_get(branch->item[i + 1], "role") : NULL;
    const bool same_next = nrole && role && role->type == JSON_STRING && nrole->type == JSON_STRING &&
                           role->len == nrole->len && !memcmp(role->s, nrole->s, role->len);
    const char *end_tok = same_next ? MUSECHAT_EOM : MUSECHAT_EOT;
    if (is_jstr(role, "system") || is_jstr(role, "developer"))
    {
      json_puts(out, MUSECHAT_START), json_put(out, role->s, role->len), json_puts(out, MUSECHAT_MSG);
      ok = render_content(out, json_get(m, "content"), json_get(bm, "content"), err);
      json_puts(out, MUSECHAT_EOT);
    }
    else if (is_jstr(role, "user"))
    {
      json_puts(out, MUSECHAT_START "user" MUSECHAT_MSG);
      const Json *rt = json_get(bm, "render_timestamp"), *ts = json_get(m, "timestamp");
      if (rt && rt->type == JSON_TRUE && ts && ts->type == JSON_STRING && ts->len)
        json_puts(out, "["), muse_esc_header_g(out, ts->s, ts->len, muse_guide(ts, json_get(bm, "timestamp")), ts->len),
            json_puts(out, "] ");
      ok = render_content(out, json_get(m, "content"), json_get(bm, "content"), err);
      json_puts(out, MUSECHAT_EOT);
    }
    else if (is_jstr(role, "tool"))
    {
      const Json *tn = NULL, *btn = NULL;
      if (!resolve_tool_name(m, bm, messages, branch, &idx, &tn, &btn, err))
      {
        ok = false;
        break;
      }
      const char *gt = muse_guide(tn, btn);
      json_puts(out, MUSECHAT_START "tool ");
      muse_esc_header_g(out, tn->s, tn->len, gt, tn->len);
      json_puts(out, MUSECHAT_MSG "<tool_output name=\"");
      muse_esc_attr_g(out, tn->s, tn->len, gt, tn->len);
      json_puts(out, "\">\n");
      ok = render_content(out, json_get(m, "content"), json_get(bm, "content"), err);
      json_puts(out, "\n</tool_output>" MUSECHAT_EOT);
    }
    else if (is_jstr(role, "assistant"))
      ok = emit_assistant(out, m, bm, end_tok, err);
    else
      ok = osmos_fail(err, "unsupported message role (expected system, developer, user, assistant, or tool)");
  }
  free(idx.v);
  if (ok)
    json_puts(out, MUSECHAT_START "assistant");
  return ok && (!out->oom || osmos_fail(err, "out of memory"));
}

bool musechat_render(const Json *messages, const Json *tools, const Json *response_format, const char *effort,
                     JsonBuf *out, char err[OSMOS_ERR])
{
  return musechat_render_with(messages, messages, tools, tools, response_format, response_format, effort, out, err);
}
