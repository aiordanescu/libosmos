/* Anthropic Messages API endpoints (anthropic.h): POST /v1/messages (streaming SSE + non-streaming JSON) and
   POST /v1/messages/count_tokens. Shares prompt building, vision staging, thinking budget, and Answer/reply_message
   plumbing with /v1/chat/completions across all 9 dialects. */
#define _GNU_SOURCE
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "answer.h"
#include "anthropic.h"
#include "api_util.h"
#include "osmos/err.h"
#include "reply.h"
#include "server.h"

#define ANTH_SIG "osmos-unsigned"
#define ANTH_OOM_SSE "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"out of memory\"}}"

typedef enum AnthBlockKind
{
  ANTH_BLK_NONE = 0,
  ANTH_BLK_THINKING,
  ANTH_BLK_TEXT,
} AnthBlockKind;

typedef struct AnthropicStream
{
  const char *msg_id;
  const char *model;
  const char *head;
  size_t prompt_n;
  unsigned cached;
  bool msg_started;
  bool err_sent;
  int next_index;
  AnthBlockKind open_kind;
  int open_index;
  JsonBuf buf;
} AnthropicStream;

static const char *anth_stop_reason(const Run *r, const Json *m)
{
  if (!strcmp(r->finish, "length"))
    return "max_tokens";
  const Json *calls = json_get(m, "tool_calls");
  if (calls && calls->n)
    return "tool_use";
  return "end_turn";
}

static void anth_emit_oom_once(Answer *s, AnthropicStream *as)
{
  if (s->opened && !as->err_sent)
  {
    as->err_sent = true;
    (void)http_stream_named_event(s->fd, "error", ANTH_OOM_SSE, sizeof ANTH_OOM_SSE - 1);
  }
}

static bool anth_send_event(Answer *s, AnthropicStream *as, const char *ev_name)
{
  if (as->buf.oom)
  {
    s->gone = s->oom = true;
    anth_emit_oom_once(s, as);
    return false;
  }
  if (http_stream_named_event(s->fd, ev_name, as->buf.p, as->buf.n))
    s->wrote_any = true;
  else
    s->gone = true;
  return !s->gone;
}

static void anth_send_sse_error(const Http *h, int status, const char *why)
{
  JsonBuf b = {0};
  api_anthropic_error_json(&b, status, why);
  if (b.oom)
    http_stream_named_event(h->fd, "error", ANTH_OOM_SSE, sizeof ANTH_OOM_SSE - 1);
  else
    http_stream_named_event(h->fd, "error", b.p, b.n);
  free(b.p);
}

static bool anth_ensure_http_open(Answer *s, AnthropicStream *as)
{
  if (s->opened || s->gone)
    return !s->gone;
  if (http_stream_open_raw_h(s->http, as->head, NULL, 0))
    s->opened = s->wrote_any = true;
  else
    s->gone = true;
  return !s->gone;
}

static bool anth_ensure_msg_start(Answer *s, AnthropicStream *as, unsigned reused)
{
  if (as->msg_started || s->gone)
    return !s->gone;
  if (!anth_ensure_http_open(s, as))
    return false;
  as->cached = reused <= as->prompt_n ? reused : (unsigned)as->prompt_n;
  const size_t uncached = as->prompt_n - as->cached;
  as->buf.n = 0, as->buf.oom = false;
  json_puts(&as->buf, "{\"type\": \"message_start\", \"message\": {\"id\": ");
  json_dump_string(&as->buf, as->msg_id, strlen(as->msg_id));
  json_puts(&as->buf, ", \"type\": \"message\", \"role\": \"assistant\", \"model\": ");
  json_dump_string(&as->buf, as->model, strlen(as->model));
  char u[256];
  snprintf(u, sizeof u,
           ", \"content\": [], \"stop_reason\": null, \"stop_sequence\": null, "
           "\"usage\": {\"input_tokens\": %zu, \"cache_creation_input_tokens\": 0, "
           "\"cache_read_input_tokens\": %u, \"output_tokens\": 0}}}",
           uncached, as->cached);
  json_puts(&as->buf, u);
  if (!anth_send_event(s, as, "message_start"))
    return false;
  as->msg_started = true;
  return true;
}

static bool anth_close_block(Answer *s, AnthropicStream *as)
{
  if (as->open_kind == ANTH_BLK_NONE || s->gone)
    return !s->gone;
  char t[160];
  if (as->open_kind == ANTH_BLK_THINKING)
  {
    as->buf.n = 0, as->buf.oom = false;
    snprintf(t, sizeof t,
             "{\"type\": \"content_block_delta\", \"index\": %d, "
             "\"delta\": {\"type\": \"signature_delta\", \"signature\": \"" ANTH_SIG "\"}}",
             as->open_index);
    json_puts(&as->buf, t);
    if (!anth_send_event(s, as, "content_block_delta"))
      return false;
  }
  as->buf.n = 0, as->buf.oom = false;
  snprintf(t, sizeof t, "{\"type\": \"content_block_stop\", \"index\": %d}", as->open_index);
  json_puts(&as->buf, t);
  as->open_kind = ANTH_BLK_NONE;
  return anth_send_event(s, as, "content_block_stop");
}

static void anth_on_delta(Answer *s, Phase phase, const char *p, size_t n)
{
  AnthropicStream *as = s->proto_ctx;
  if (!as || s->gone || !n)
    return;
  if (!anth_ensure_msg_start(s, as, s->reused))
    return;
  const AnthBlockKind want = phase == PHASE_REASONING ? ANTH_BLK_THINKING : ANTH_BLK_TEXT;
  if (as->open_kind != want)
  {
    if (!anth_close_block(s, as))
      return;
    as->open_index = as->next_index++;
    as->open_kind = want;
    as->buf.n = 0, as->buf.oom = false;
    char t[160];
    snprintf(t, sizeof t,
             want == ANTH_BLK_THINKING
                 ? "{\"type\": \"content_block_start\", \"index\": %d, \"content_block\": {\"type\": \"thinking\", \"thinking\": \"\", \"signature\": \"\"}}"
                 : "{\"type\": \"content_block_start\", \"index\": %d, \"content_block\": {\"type\": \"text\", \"text\": \"\"}}",
             as->open_index);
    json_puts(&as->buf, t);
    if (!anth_send_event(s, as, "content_block_start"))
      return;
  }
  as->buf.n = 0, as->buf.oom = false;
  char t[128];
  snprintf(t, sizeof t,
           want == ANTH_BLK_THINKING
               ? "{\"type\": \"content_block_delta\", \"index\": %d, \"delta\": {\"type\": \"thinking_delta\", \"thinking\": "
               : "{\"type\": \"content_block_delta\", \"index\": %d, \"delta\": {\"type\": \"text_delta\", \"text\": ",
           as->open_index);
  json_puts(&as->buf, t);
  json_dump_string(&as->buf, p, n);
  json_puts(&as->buf, "}}");
  (void)anth_send_event(s, as, "content_block_delta");
}

static bool anth_on_ping(Answer *s)
{
  AnthropicStream *as = s->proto_ctx;
  if (!as || s->gone)
    return false;
  if (!as->msg_started && !s->has_pp)
  {
    if (!anth_ensure_http_open(s, as))
      return false;
    if (http_stream_comment(s->fd))
    {
      s->wrote_any = true;
      return true;
    }
    s->gone = true;
    return false;
  }
  if (!as->msg_started)
    if (!anth_ensure_msg_start(s, as, s->reused))
      return false;
  static const char kPing[] = "{\"type\": \"ping\"}";
  if (http_stream_named_event(s->fd, "ping", kPing, sizeof kPing - 1))
  {
    s->wrote_any = true;
    return true;
  }
  s->gone = true;
  return false;
}

static void anth_dump_tool_input(JsonBuf *b, const Json *args, size_t budget)
{
  if (!args || args->type == JSON_NULL)
  {
    json_puts(b, "{}");
    return;
  }
  if (args->type == JSON_OBJECT)
  {
    json_dump(b, args);
    return;
  }
  if (args->type == JSON_STRING)
  {
    if (!args->len || api_all_ascii_ws(args->s, args->len))
    {
      json_puts(b, "{}");
      return;
    }
    char jerr[OSMOS_ERR] = "";
    Json *parsed = json_parse_within(args->s, args->len, budget, NULL, jerr);
    if (parsed && parsed->type == JSON_OBJECT)
      json_dump(b, parsed);
    else if (!parsed && (strstr(jerr, "out of memory") || strstr(jerr, "memory budget")))
      b->oom = true;
    else
      json_puts(b, "{}");
    json_free(parsed);
    return;
  }
  json_puts(b, "{}");
}

static void anth_stream_end(Answer *s, AnthropicStream *as, const Run *r, const Json *m, size_t budget)
{
  if (s->gone)
  {
    if (s->oom)
      anth_emit_oom_once(s, as);
    return;
  }
  if (!anth_ensure_msg_start(s, as, r->reused) || !anth_close_block(s, as))
    return;
  const Json *calls = json_get(m, "tool_calls");
  for (size_t i = 0; calls && i < calls->n; i++)
  {
    const Json *c = calls->item[i];
    const Json *fn = json_get(c, "function");
    const Json *cid = json_get(c, "id");
    const Json *nm = fn ? json_get(fn, "name") : NULL;
    const Json *args = fn ? json_get(fn, "arguments") : NULL;
    if (!cid || cid->type != JSON_STRING || !nm || nm->type != JSON_STRING)
      continue;
    const int idx = as->next_index++;
    char t[128];
    as->buf.n = 0, as->buf.oom = false;
    snprintf(t, sizeof t, "{\"type\": \"content_block_start\", \"index\": %d, \"content_block\": {\"type\": \"tool_use\", \"id\": ",
             idx);
    json_puts(&as->buf, t);
    json_dump_string(&as->buf, cid->s, cid->len);
    json_puts(&as->buf, ", \"name\": ");
    json_dump_string(&as->buf, nm->s, nm->len);
    json_puts(&as->buf, ", \"input\": {}}}");
    if (!anth_send_event(s, as, "content_block_start"))
      return;

    JsonBuf ab = {0};
    anth_dump_tool_input(&ab, args, budget);
    if (ab.oom)
    {
      free(ab.p);
      s->gone = s->oom = true;
      anth_emit_oom_once(s, as);
      return;
    }
    as->buf.n = 0, as->buf.oom = false;
    snprintf(t, sizeof t,
             "{\"type\": \"content_block_delta\", \"index\": %d, \"delta\": {\"type\": \"input_json_delta\", \"partial_json\": ",
             idx);
    json_puts(&as->buf, t);
    json_dump_string(&as->buf, ab.p ? ab.p : "{}", ab.n);
    json_puts(&as->buf, "}}");
    free(ab.p);
    if (!anth_send_event(s, as, "content_block_delta"))
      return;

    as->buf.n = 0, as->buf.oom = false;
    snprintf(t, sizeof t, "{\"type\": \"content_block_stop\", \"index\": %d}", idx);
    json_puts(&as->buf, t);
    if (!anth_send_event(s, as, "content_block_stop"))
      return;
  }
  const char *sr = anth_stop_reason(r, m);
  const size_t uncached = as->prompt_n - as->cached;
  as->buf.n = 0, as->buf.oom = false;
  char u[320];
  json_puts(&as->buf, "{\"type\": \"message_delta\", \"delta\": {\"stop_reason\": ");
  json_dump_string(&as->buf, sr, strlen(sr));
  snprintf(u, sizeof u,
           ", \"stop_sequence\": null}, \"usage\": {\"input_tokens\": %zu, \"cache_creation_input_tokens\": 0, "
           "\"cache_read_input_tokens\": %u, \"output_tokens\": %zu}}",
           uncached, as->cached, r->n);
  json_puts(&as->buf, u);
  if (!anth_send_event(s, as, "message_delta"))
    return;
  as->buf.n = 0, as->buf.oom = false;
  json_puts(&as->buf, "{\"type\": \"message_stop\"}");
  (void)anth_send_event(s, as, "message_stop");
}

static void anth_reply_whole(Answer *s, const Run *r, const Json *m, size_t prompt_n, size_t budget)
{
  JsonBuf b = {0};
  json_puts(&b, "{\"id\": ");
  json_dump_string(&b, s->id, strlen(s->id));
  json_puts(&b, ", \"type\": \"message\", \"role\": \"assistant\", \"model\": ");
  json_dump_string(&b, s->model, strlen(s->model));
  json_puts(&b, ", \"content\": [");
  bool sep = false;
  const Json *rc = json_get(m, "reasoning_content");
  if (rc && rc->type == JSON_STRING && rc->len > 0)
  {
    json_puts(&b, "{\"type\": \"thinking\", \"thinking\": ");
    json_dump_string(&b, rc->s, rc->len);
    json_puts(&b, ", \"signature\": \"" ANTH_SIG "\"}");
    sep = true;
  }
  const Json *ct = json_get(m, "content");
  if (ct && ct->type == JSON_STRING && ct->len > 0)
  {
    if (sep)
      json_puts(&b, ", ");
    json_puts(&b, "{\"type\": \"text\", \"text\": ");
    json_dump_string(&b, ct->s, ct->len);
    json_puts(&b, "}");
    sep = true;
  }
  const Json *calls = json_get(m, "tool_calls");
  for (size_t i = 0; calls && i < calls->n; i++)
  {
    const Json *c = calls->item[i];
    const Json *fn = json_get(c, "function");
    const Json *cid = json_get(c, "id");
    const Json *nm = fn ? json_get(fn, "name") : NULL;
    const Json *args = fn ? json_get(fn, "arguments") : NULL;
    if (!cid || cid->type != JSON_STRING || !nm || nm->type != JSON_STRING)
      continue;
    if (sep)
      json_puts(&b, ", ");
    json_puts(&b, "{\"type\": \"tool_use\", \"id\": ");
    json_dump_string(&b, cid->s, cid->len);
    json_puts(&b, ", \"name\": ");
    json_dump_string(&b, nm->s, nm->len);
    json_puts(&b, ", \"input\": ");
    anth_dump_tool_input(&b, args, budget);
    json_puts(&b, "}");
    sep = true;
  }
  const char *sr = anth_stop_reason(r, m);
  json_puts(&b, "], \"stop_reason\": ");
  json_dump_string(&b, sr, strlen(sr));
  const unsigned cached = r->reused <= prompt_n ? r->reused : (unsigned)prompt_n;
  const size_t uncached = prompt_n - cached;
  char u[256];
  snprintf(u, sizeof u,
           ", \"stop_sequence\": null, \"usage\": {\"input_tokens\": %zu, \"cache_creation_input_tokens\": 0, "
           "\"cache_read_input_tokens\": %u, \"output_tokens\": %zu}}",
           uncached, cached, r->n);
  json_puts(&b, u);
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

static void anth_send_prep_err(const Http *h, ChatPrepErr pe, size_t n, uint64_t lim, const char *err)
{
  if (pe == CHAT_PREP_GONE)
    return;
  if (pe == CHAT_PREP_OVER_CTX)
  {
    char msg[OSMOS_ERR + 32];
    if (lim > 0)
      snprintf(msg, sizeof msg, "prompt is too long: %zu tokens > %" PRIu64 " maximum", n, lim);
    else
      snprintf(msg, sizeof msg, "prompt is too long: %.220s", err);
    http_error(h, 400, msg);
  }
  else if (pe == CHAT_PREP_BAD_IMG || pe == CHAT_PREP_BAD_REQ)
    http_error(h, 400, err);
  else if (pe == CHAT_PREP_SERVER_ERR)
    http_error(h, 500, err);
  else if (pe == CHAT_PREP_BUSY)
    http_error_head(h, 529, err, NULL, NULL, API_RETRY_AFTER_BUSY_POOL);
  else
    http_error_head(h, 529, err, NULL, NULL, API_RETRY_AFTER_CHAT_LOAD);
}

void api_anthropic_count_tokens(Api *a, Http *h)
{
  char err[OSMOS_ERR] = "", jerr[OSMOS_ERR] = "";
  const size_t budget = a->tree_max ? a->tree_max : API_TREE_MAX;
  Json *body = json_parse_within(h->body, h->body_n, budget, NULL, jerr);
  if (!body || body->type != JSON_OBJECT)
  {
    osmos_fail(err, "the body is not a JSON object%s%s", body ? "" : ": ", body ? "" : jerr);
    json_free(body), http_error(h, 400, err);
    return;
  }
  Request rq;
  const bool ok = anthropic_request_read_with(body, a->d, a->fill_orphans, a->preserve_thinking, a->preserve_set,
                                              a->temperature, a->top_p, a->top_k, a->min_p, budget, true, &rq, err);
  json_free(body);
  if (!ok)
  {
    http_error(h, 400, err);
    return;
  }
  size_t n = 0;
  uint64_t lim = 0;
  const ChatPrepErr pe = chat_prepare(a, h->fd, &rq, true, NULL, &n, &lim, err);
  request_free(&rq);
  if (pe != CHAT_PREP_OK)
  {
    anth_send_prep_err(h, pe, n, lim, err);
    return;
  }
  char resp[64];
  const int w = snprintf(resp, sizeof resp, "{\"input_tokens\": %zu}", n);
  http_send(h, 200, "application/json", resp, w > 0 ? (size_t)w : 0);
}

void api_anthropic_messages(Api *a, Http *h)
{
  char err[OSMOS_ERR] = "", jerr[OSMOS_ERR] = "";
  const size_t budget = a->tree_max ? a->tree_max : API_TREE_MAX;
  Json *body = json_parse_within(h->body, h->body_n, budget, NULL, jerr);
  if (!body || body->type != JSON_OBJECT)
  {
    osmos_fail(err, "the body is not a JSON object%s%s", body ? "" : ": ", body ? "" : jerr);
    json_free(body), http_error(h, 400, err);
    return;
  }
  Request rq;
  const bool ok = anthropic_request_read_with(body, a->d, a->fill_orphans, a->preserve_thinking, a->preserve_set,
                                              a->temperature, a->top_p, a->top_k, a->min_p, budget, false, &rq, err);
  json_free(body);
  if (!ok)
  {
    http_error(h, 400, err);
    return;
  }
  Run *r = NULL;
  size_t n = 0;
  uint64_t lim = 0;
  const ChatPrepErr pe = chat_prepare(a, h->fd, &rq, false, &r, &n, &lim, err);
  if (pe != CHAT_PREP_OK)
  {
    anth_send_prep_err(h, pe, n, lim, err);
    request_free(&rq);
    return;
  }
  Answer s = {.fd = h->fd,
              .http = h,
              .keepalive_ms = a->keepalive_ms ? a->keepalive_ms : REPLY_KEEPALIVE_MS,
              .stream = rq.stream,
              .model = a->model,
              .d = a->d,
              .created = (long long)time(NULL),
              .phase = rq.mode == CHAT_THINKING ? PHASE_REASONING : PHASE_CONTENT,
              .loop = &rq.loop,
              .sampled = rq.sampled,
              .seed = rq.seed,
              .boundary = a->d->header != NULL};
  snprintf(s.id, sizeof s.id, "msg_osmos_%s%lld", a->boot_tag, r->rid);
  char head[768];
  reply_loop_head(head, sizeof head, &s);
  AnthropicStream as = {.msg_id = s.id, .model = a->model, .head = head, .prompt_n = n};
  if (rq.stream)
  {
    s.on_delta = anth_on_delta;
    s.on_ping = anth_on_ping;
    s.proto_ctx = &as;
  }
  size_t seen = 0;
  while (!s.gone && reply_more(a, r, &seen, &s))
    if (rq.stream)
      answer_advance(&s);
  if (s.gone)
  {
    if (engine_stop(&a->engine, r))
    {
      const int64_t drain_dl = api_now_ms() + REPLY_STOP_DRAIN_MS;
      while (reply_more(a, r, &seen, &s) && api_now_ms() < drain_dl)
        ;
    }
    if (s.oom)
    {
      engine_mark_error(&a->engine, r);
      if (rq.stream && s.opened)
        anth_emit_oom_once(&s, &as);
      else
        http_error(h, 500, "out of memory");
    }
  }
  else if (!strcmp(r->finish, "error"))
  {
    int st = 500;
    const char *retry = NULL;
    char msg[OSMOS_ERR + 32];
    snprintf(msg, sizeof msg, "%s", r->err);
    if (strstr(r->err, "KV cache pool full") || strstr(r->err, "wait queue full"))
      st = 529, retry = API_RETRY_AFTER_BUSY_POOL;
    else if (strstr(r->err, "past the KV cache pool"))
      st = 400, snprintf(msg, sizeof msg, "prompt is too long: %.220s", r->err);
    if (rq.stream && s.opened)
      anth_send_sse_error(h, st, msg);
    else
      http_error_head(h, st, msg, NULL, NULL, retry);
  }
  else if (!strcmp(r->finish, "cancel"))
  {
    const char *why = "the server stopped before the answer's end (osmos-api shutting down)";
    if (rq.stream && s.opened)
      anth_send_sse_error(h, 529, why);
    else
      http_error_head(h, 529, why, NULL, NULL, API_RETRY_AFTER_BUSY_POOL);
  }
  else
  {
    if (rq.stream)
      answer_advance(&s);
    char perr[OSMOS_ERR] = "";
    bool parsed;
    Json *m = reply_message(&s, &rq, a->boot_tag, r->rid, &parsed, perr);
    if (m && !parsed && !strcmp(r->finish, "stop"))
    {
      engine_mark_error(&a->engine, r);
      const char *shp = answer_shape_ptr(&s);
      const bool called = s.text.n && memmem(shp, s.text.n, a->d->calls_open, strlen(a->d->calls_open)) != NULL;
      snprintf(err, sizeof err, "the model's %s did not parse (%.200s)", called ? "tool call" : "answer", perr);
      if (rq.stream && s.opened)
        anth_send_sse_error(h, 500, err);
      else
        http_error_head(h, 500, err, NULL, NULL, "x-should-retry: false\r\n");
    }
    else if (!m)
    {
      engine_mark_error(&a->engine, r);
      const char *why = perr[0] ? perr : "out of memory";
      if (rq.stream && s.opened)
        anth_send_sse_error(h, 500, why);
      else
        http_error(h, 500, why);
    }
    else
    {
      s.reasoning_tokens = reply_reasoning_tokens(&s, &rq);
      if (rq.stream)
      {
        if (!parsed)
          answer_flush(&s);
        anth_stream_end(&s, &as, r, m, budget);
        if (s.oom)
          engine_mark_error(&a->engine, r);
      }
      else
        anth_reply_whole(&s, r, m, n, budget);
    }
    json_free(m);
  }
  free(as.buf.p);
  answer_free(&s);
  request_free(&rq);
  engine_release(&a->engine, r);
}
