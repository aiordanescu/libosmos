/* POST /v1/chat/completions response assembly (reply.h): streaming & whole replies, safe OOM parser fallback,
   streaming OOM static error event, accurate SSE keep-alives + disconnect detection, and typed errors */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

#include "answer.h"
#include "api.h"
#include "api_util.h"
#include "osmos/err.h"
#include "osmos/text/chat_qwen.h"
#include "reply.h"

void reply_make_boot_tag(char out[16])
{
  unsigned long long t = (unsigned long long)time(NULL);
  char rev[16];
  int n = 0;
  do
    rev[n++] = "0123456789abcdefghijklmnopqrstuvwxyz"[t % 36], t /= 36;
  while (t && n < 12);
  for (int k = 0; k < n; k++)
    out[k] = rev[n - 1 - k];
  out[n] = '-', out[n + 1] = 0;
}

/* fetch tokens since *seen; keepalive timer advances ONLY on actual bytes flushed to s->fd */
bool reply_more(Api *a, Run *r, size_t *seen, Answer *s)
{
  if (!s->last_emit_ms)
    s->last_emit_ms = api_now_ms();
  if (s->wrote_any)
    s->last_emit_ms = api_now_ms(), s->wrote_any = false;
  bool ping = false, pp_prog = false;
  char pp_via[16] = "none";
  unsigned pp_reused = 0, pp_done = 0, pp_total = 0;
  double pp_ms = 0.0;
  pthread_mutex_lock(&r->mu);
  while (*seen == r->n && !r->done)
  {
    if (r->local_oom && !s->gone)
      break;
    if (s->stream && !s->gone && r->pp_seq != s->pp_seen)
    {
      s->pp_seen = r->pp_seq;
      if (r->pp_held < r->prompt_n)
      {
        pp_prog = true;
        snprintf(pp_via, sizeof pp_via, "%s", r->via[0] ? r->via : "none");
        pp_reused = r->reused, pp_done = r->prompt_done, pp_total = r->prompt_n, pp_ms = r->prompt_ms;
        break;
      }
    }
    int64_t wait_ms = REPLY_WAIT_MS;
    if (s->stream && !s->gone)
    {
      const int64_t elapsed = api_now_ms() - s->last_emit_ms;
      if (elapsed >= (int64_t)s->keepalive_ms)
      {
        ping = true;
        break;
      }
      const int64_t rem = (int64_t)s->keepalive_ms - elapsed;
      if (rem < wait_ms)
        wait_ms = rem > 0 ? rem : 1;
    }
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    t.tv_sec += wait_ms / 1000;
    t.tv_nsec += (wait_ms % 1000) * 1000000L;
    t.tv_sec += t.tv_nsec / 1000000000L, t.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(&r->cv, &r->mu, &t);
    if (*seen == r->n && !r->done && !s->gone && api_fd_closed(s->fd))
    {
      s->gone = true;
      break;
    }
  }
  if (r->local_oom)
    s->gone = s->oom = true;
  if (r->pp_seq > 0 || r->done)
    s->reused = r->reused, s->has_pp = s->has_pp || r->pp_seq > 0;
  const size_t from = *seen, to = r->n;
  if (s->gone)
  {
    const bool done = r->done;
    pthread_mutex_unlock(&r->mu);
    *seen = to;
    return !done;
  }
  int32_t stk[64];
  const size_t count = to - from;
  int32_t *tok = count == 0 ? NULL : count <= sizeof stk / sizeof *stk ? stk : malloc(count * sizeof *tok);
  if (tok)
    memcpy(tok, r->tok + from, count * sizeof *tok);
  const bool done = r->done && (tok || count == 0);
  pthread_mutex_unlock(&r->mu);
  const int64_t now = api_now_ms();
  /* check keepalive even when tokens are arriving (e.g. during PHASE_DONE tool calls or held whitespace) */
  if (!ping && !pp_prog && s->stream && !s->gone && now - s->last_emit_ms >= (int64_t)s->keepalive_ms)
    ping = true;
  if (pp_prog)
  {
    if (s->on_ping)
      s->last_emit_ms = now, s->gone = s->gone || !s->on_ping(s);
    else
    {
      char msg[160];
      snprintf(msg, sizeof msg, "osmos-prefill via=%s reused=%u done=%u total=%u ms=%.0f", pp_via, pp_reused, pp_done,
               pp_total, pp_ms);
      s->last_emit_ms = now, s->gone = s->gone || !http_stream_comment_text(s->fd, msg);
    }
  }
  else if (ping)
    s->last_emit_ms = now, s->gone = s->gone || !(s->on_ping ? s->on_ping(s) : http_stream_comment(s->fd));
  if (count && !tok)
    return s->gone = s->oom = true, false;
  for (size_t i = 0; i < count; i++)
  {
    if (!answer_take(s, a->tok, tok[i]))
      return (tok != stk ? free(tok) : (void)0), s->gone = s->oom = true, false;
    if (s->stream && !s->gone)
    {
      answer_advance(s);
      if (s->gone)
        break;
    }
  }
  if (tok != stk)
    free(tok);
  *seen = to;
  /* check client disconnect periodically when nothing has been written recently (both non-stream and quiet stream) */
  if (!done && !s->gone && now - s->last_closed_ms >= REPLY_CLOSE_PROBE_MS &&
      (!s->stream || now - s->last_emit_ms >= REPLY_CLOSE_PROBE_MS))
  {
    s->last_closed_ms = now;
    if (api_fd_closed(s->fd))
      s->gone = true;
  }
  return !done;
}

static Json *parse_or_err(const JsonBuf *b, size_t budget, char err[OSMOS_ERR])
{
  if (b->oom)
    return osmos_fail(err, "out of memory"), NULL;
  char jerr[OSMOS_ERR] = "";
  Json *m = json_parse_within(b->p, b->n, budget, NULL, jerr);
  if (!m)
    osmos_fail(err, "%s", jerr[0] ? jerr : "out of memory");
  return m;
}

static Json *assign_call_ids(Json *m, const char *tag, long long rid, char err[OSMOS_ERR])
{
  if (!m)
    return NULL;
  const Json *calls = json_get(m, "tool_calls");
  for (size_t i = 0; calls && i < calls->n; i++)
  {
    char cid[48];
    const int idn = snprintf(cid, sizeof cid, "call_%s%lld_%zu", tag, rid, i);
    const size_t clen = idn < 0 ? 0 : (size_t)(idn >= (int)sizeof cid ? (int)sizeof cid - 1 : idn);
    if (!json_obj_append_str(calls->item[i], "id", 2, cid, clen))
      return json_free(m), osmos_fail(err, "out of memory"), NULL;
  }
  return m;
}

Json *reply_message(const Answer *s, const Request *rq, const char *boot_tag, long long rid, bool *parsed,
                    char err[OSMOS_ERR])
{
  JsonBuf b = {0};
  const ChatMode mode = rq->mode;
  const size_t budget = rq->tree_budget ? rq->tree_budget : API_TREE_MAX;
  const char *tag = boot_tag ? boot_tag : "";
  const char *tp = s->text.p ? s->text.p : "";
  const char *sp = answer_shape_ptr(s);
  if ((*parsed = s->d->parse(s->d, rq, tp, sp, s->text.n, &b, err)))
  {
    Json *m = parse_or_err(&b, budget, err);
    free(b.p);
    return assign_call_ids(m, tag, rid, err);
  }
  free(b.p);
  b = (JsonBuf){0};
  if (s->d->loose)
  {
    JsonBuf l = {0};
    s->d->loose(s->d, rq, tp, sp, s->text.n, &l);
    Json *m = parse_or_err(&l, budget, err);
    free(l.p);
    return assign_call_ids(m, tag, rid, err);
  }
  size_t n = api_strip_eos2(sp, s->text.n, s->d->eos, s->d->eos2);
  const char *think_end = s->d->think_end;
  const char *end = mode == CHAT_THINKING ? memmem(sp, n, think_end, strlen(think_end)) : NULL;
  size_t rn = mode != CHAT_THINKING ? 0 : end ? (size_t)(end - sp) : n;
  size_t c0 = mode != CHAT_THINKING ? 0 : end ? rn + strlen(think_end) : n, r0 = 0;
  if (s->d->trims)
  {
    r0 = qchat_space_lead(sp, rn), c0 += qchat_space_lead(sp + c0, n - c0);
    if (end)
      rn -= qchat_space_trail(sp + r0, rn - r0);
  }
  json_puts(&b, "{\"role\": \"assistant\", \"content\": "), json_dump_string(&b, tp + c0, n - c0);
  json_puts(&b, ", \"reasoning_content\": "), json_dump_string(&b, tp + r0, rn - r0);
  json_puts(&b, ", \"tool_calls\": []}");
  Json *m = parse_or_err(&b, budget, err);
  free(b.p);
  return m;
}

void reply_fail_at(const Http *h, int status, bool stream, const char *why, const char *param, const char *code,
                   const JsonBuf *completion, const char *eos, const char *eos2)
{
  JsonBuf e = {0};
  api_error_json(&e, status, why, param, code, completion, eos, eos2);
  if (e.oom)
  {
    if (stream)
      http_stream_event(h->fd, API_OOM_ERROR_BODY, sizeof API_OOM_ERROR_BODY - 1);
    else
      http_send_h(h, 500, "application/json", API_OOM_ERROR_BODY, sizeof API_OOM_ERROR_BODY - 1,
                  completion ? "x-should-retry: false\r\n" : NULL);
  }
  else if (stream)
    http_stream_event(h->fd, e.p, e.n);
  else
    http_send_h(h, status, "application/json", e.p, e.n, completion ? "x-should-retry: false\r\n" : NULL);
  free(e.p);
}

void reply_fail(const Http *h, bool stream, const char *why, const JsonBuf *completion, const char *eos,
                const char *eos2)
{
  reply_fail_at(h, 500, stream, why, NULL, NULL, completion, eos, eos2);
}

void reply_loop_head(char *out, size_t cap, const Answer *s)
{
  char v[512];
  loop_header(v, sizeof v, s->loop);
  const int w = snprintf(out, cap, "x-osmos-loop: %s\r\n", v);
  if (s->sampled && w > 0 && (size_t)w < cap)
    snprintf(out + w, cap - (size_t)w, "x-osmos-seed: %llu\r\n", s->seed);
}

static void osmos_json(JsonBuf *b, const Loop *l, const Run *r, size_t prompt_n)
{
  const char *via = r->via[0] ? r->via : "none";
  char t[160];
  json_puts(b, ", \"osmos\": {\"loop\": ");
  loop_json_obj(b, l);
  json_puts(b, ", \"prompt\": {\"via\": ");
  json_dump_string(b, via, strlen(via));
  snprintf(t, sizeof t, ", \"reused\": %u, \"prompt_tokens\": %zu, \"computed\": %u}}", r->reused, prompt_n,
           r->prompt_done);
  json_puts(b, t);
}

static double safe_f(double v) { return isfinite(v) && v >= 0.0 ? v : 0.0; }

static void usage(JsonBuf *b, const Run *r, size_t prompt_n, size_t reasoning_tokens)
{
  char t[640];
  const unsigned cached = r->reused <= prompt_n ? r->reused : (unsigned)prompt_n;
  const size_t computed = prompt_n - cached;
  const double pms = safe_f(r->prompt_ms), dms = safe_f(r->decode_ms);
  const double pps = pms > 0.0 ? safe_f(1e3 * (double)computed / pms) : 0.0;
  const double dps = dms > 0.0 ? safe_f(1e3 * (double)r->n / dms) : 0.0;
  snprintf(t, sizeof t,
           ", \"usage\": {\"prompt_tokens\": %zu, \"completion_tokens\": %zu, \"total_tokens\": %zu, "
           "\"prompt_tokens_details\": {\"cached_tokens\": %u}, "
           "\"completion_tokens_details\": {\"reasoning_tokens\": %zu}}, "
           "\"timings\": {\"prompt_n\": %zu, \"prompt_ms\": %.3f, \"prompt_per_second\": %.3f, "
           "\"predicted_n\": %zu, \"predicted_ms\": %.3f, \"predicted_per_second\": %.3f}",
           prompt_n, r->n, prompt_n + r->n, cached, reasoning_tokens, prompt_n, pms, pps, r->n, dms, dps);
  json_puts(b, t);
}

static const char *finish_of(const Run *r, const Json *m)
{
  if (!strcmp(r->finish, "length"))
    return "length";
  const Json *calls = json_get(m, "tool_calls");
  if (calls && calls->n)
    return "tool_calls";
  return "stop";
}

static void stream_oom(const Answer *s)
{
  if (s->opened)
    http_stream_event(s->fd, API_OOM_ERROR_BODY, sizeof API_OOM_ERROR_BODY - 1);
}

void reply_stream_end(Answer *s, const Request *rq, const Run *r, const Json *m, size_t prompt_n)
{
  if (s->gone)
  {
    if (s->oom)
      stream_oom(s);
    return;
  }
  const Json *calls = json_get(m, "tool_calls");
  if (calls && calls->n)
  {
    JsonBuf d = {0};
    json_puts(&d, "{\"tool_calls\": [");
    for (size_t i = 0; i < calls->n; i++)
    {
      char ix[48];
      snprintf(ix, sizeof ix, "%s{\"index\": %zu", i ? ", " : "", i);
      json_puts(&d, ix);
      for (size_t k = 0; k < calls->item[i]->n; k++)
        json_puts(&d, ", "), json_dump_string(&d, calls->item[i]->key[k], calls->item[i]->klen[k]),
            json_puts(&d, ": "), json_dump(&d, calls->item[i]->item[k]);
      json_puts(&d, "}");
    }
    json_puts(&d, "]}");
    if (d.oom)
    {
      s->gone = s->oom = true;
      stream_oom(s);
      free(d.p);
      return;
    }
    answer_chunk(s, d.p, NULL, "");
    free(d.p);
    if (s->gone)
    {
      if (s->oom)
        stream_oom(s);
      return;
    }
  }
  JsonBuf u = {0};
  if (rq->usage)
  {
    /* OpenAI streaming spec: finish_reason chunk first, then separate final chunk with choices:[] + usage */
    answer_chunk(s, "{}", finish_of(r, m), "");
    if (s->gone)
    {
      if (s->oom)
        stream_oom(s);
      return;
    }
    usage(&u, r, prompt_n, s->reasoning_tokens);
    osmos_json(&u, &rq->loop, r, prompt_n);
    if (u.oom)
    {
      s->gone = s->oom = true;
      stream_oom(s);
    }
    else if (!answer_usage_chunk(s, u.p ? u.p : "") && s->oom)
      stream_oom(s);
  }
  else
  {
    osmos_json(&u, &rq->loop, r, prompt_n);
    if (u.oom)
    {
      s->gone = s->oom = true;
      stream_oom(s);
    }
    else if (!answer_chunk(s, "{}", finish_of(r, m), u.p ? u.p : "") && s->oom)
      stream_oom(s);
  }
  free(u.p);
  if (!s->gone)
    s->gone = !http_stream_event(s->fd, "[DONE]", 6);
}

void reply_whole(Answer *s, const Run *r, const Json *m, size_t prompt_n)
{
  JsonBuf b = {0};
  char t[128];
  json_puts(&b, "{\"id\": \""), json_puts(&b, s->id), json_puts(&b, "\", \"object\": \"chat.completion\"");
  snprintf(t, sizeof t, ", \"created\": %lld, \"model\": ", s->created);
  json_puts(&b, t), json_dump_string(&b, s->model, strlen(s->model));
  json_puts(&b, ", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\"");
  for (size_t k = 0; k < m->n; k++)
  {
    const Json *v = m->item[k];
    if (!strcmp(m->key[k], "role") || (v->type == JSON_ARRAY && !v->n) ||
        (!strcmp(m->key[k], "reasoning_content") && !v->len))
      continue;
    json_puts(&b, ", "), json_dump_string(&b, m->key[k], m->klen[k]), json_puts(&b, ": "), json_dump(&b, v);
  }
  json_puts(&b, "}, \"logprobs\": null, \"finish_reason\": "),
      json_dump_string(&b, finish_of(r, m), strlen(finish_of(r, m)));
  json_puts(&b, "}]");
  usage(&b, r, prompt_n, s->reasoning_tokens);
  osmos_json(&b, s->loop, r, prompt_n);
  json_puts(&b, "}");
  char head[768];
  reply_loop_head(head, sizeof head, s);
  const size_t hl = strlen(head);
  const char *via = r->via[0] ? r->via : "none";
  if (hl < sizeof head)
    snprintf(head + hl, sizeof head - hl, "x-osmos-prompt: via=%s; reused=%u; prompt=%zu; computed=%u\r\n", via,
             r->reused, prompt_n, r->prompt_done);
  if (b.oom)
    http_error(s->http, 500, "out of memory");
  else
    http_send_h(s->http, 200, "application/json", b.p, b.n, head);
  free(b.p);
}
