/* POST /v1/chat/completions, the answer (reply.h): the engine's tokens streamed as they land (answer.c) or
   answered whole; at DONE the completion parsed for its tool calls, then the finish, usage and timings (DESIGN.md,
   "osmos-api: the answer") */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include "answer.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/err.h"
#include "api.h"
#include "reply.h"


/* this run's tag in its ids (its start time, base 36): a run's request numbers start at 1 again after a restart, and
   a conversation across one would hold two calls of one id (a harness matches a result to its call by it) */
static char boot[16];
static void boot_make(void)
{
  unsigned long long t = (unsigned long long)time(NULL);
  char rev[16];
  int n = 0;
  do
    rev[n++] = "0123456789abcdefghijklmnopqrstuvwxyz"[t % 36], t /= 36;
  while (t && n < 12);
  for (int k = 0; k < n; k++)
    boot[k] = rev[n - 1 - k];
  boot[n] = '-', boot[n + 1] = 0;
}
const char *reply_boot_tag(void)
{
  static pthread_once_t once = PTHREAD_ONCE_INIT; /* (the request threads': made once) */
  pthread_once(&once, boot_make);
  return boot;
}



/* the client closed its end (a stream's reader gone: its run STOPped) */
static bool closed(int fd)
{
  char c;
  const ssize_t k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  return k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
}

static int64_t now_ms(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

/* the run's tokens since `seen` as text; false when the run is done (and all of it read) */
bool reply_more(Api *a, Run *r, size_t *seen, Answer *s)
{
  if (!s->last_emit_ms)
    s->last_emit_ms = now_ms();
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
    int64_t wait_ms = WAIT_MS;
    if (s->stream && !s->gone)
    {
      const int64_t elapsed = now_ms() - s->last_emit_ms;
      if (elapsed >= (int64_t)s->keepalive_ms)
      {
        ping = true; /* written below, the lock let go: a slow client never holds the engine's appends */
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
    if (*seen == r->n && !r->done && !s->gone && closed(s->fd))
    {
      s->gone = true; /* found gone: back to STOP it (once gone, the wait is for its DONE) */
      break;
    }
  }
  if (r->local_oom)
    s->gone = s->oom = true;
  const size_t from = *seen, to = r->n;
  if (s->gone) /* draining after client disconnect or OOM: wait for r->done without allocating or decoding */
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
  const int64_t now = (count || pp_prog || ping || (!done && !s->stream)) ? now_ms() : 0;
  if (count)
    s->last_emit_ms = now;
  if (pp_prog)
  {
    char msg[160];
    snprintf(msg, sizeof msg, "osmos-prefill via=%s reused=%u done=%u total=%u ms=%.0f", pp_via, pp_reused, pp_done,
             pp_total, pp_ms);
    s->last_emit_ms = now, s->gone = s->gone || !http_stream_comment_text(s->fd, msg);
  }
  else if (ping)
    s->last_emit_ms = now, s->gone = s->gone || !http_stream_comment(s->fd);
  if (count && !tok)
    return s->gone = s->oom = true, false; /* out of memory: given up as a client gone */
  for (size_t i = 0; i < count; i++)
    if (!answer_take(s, a->tok, tok[i]))
      return (tok != stk ? free(tok) : (void)0), s->gone = s->oom = true, false; /* out of memory: given up */
  if (tok != stk)
    free(tok);
  *seen = to;
  if (!done && !s->stream && !s->gone && now - s->last_closed_ms >= 100)
  {
    s->last_closed_ms = now;
    if (closed(s->fd))
      s->gone = true; /* a whole answer writes nothing until its end: check client disconnect periodically */
  }
  return !done;
}

/* the message parsed - tool calls given their ids - or, out of the format, its text as it streamed (*parsed false,
   err the parse's why) */
Json *reply_message(const Answer *s, const Request *rq, long long rid, bool *parsed, char err[OSMOS_ERR])
{
  char jerr[OSMOS_ERR] = "";
  JsonBuf b = {0};
  const ChatMode mode = rq->mode;
  if ((*parsed = s->d->parse(rq, s->text.p ? s->text.p : "", s->shape.p ? s->shape.p : "", s->text.n, &b, err)))
  {
    Json *m = json_parse_within(b.p, b.n, API_TREE_MAX, NULL, jerr);
    free(b.p);
    const Json *calls = json_get(m, "tool_calls");
    for (size_t i = 0; calls && i < calls->n; i++)
    {
      Json *c = calls->item[i];
      Json **item = realloc(c->item, (c->n + 1) * sizeof *item);
      char **key = realloc(c->key, (c->n + 1) * sizeof *key);
      size_t *klen = realloc(c->klen, (c->n + 1) * sizeof *klen);
      Json *id = calloc(1, sizeof *id);
      if (item)
        c->item = item;
      if (key)
        c->key = key;
      if (klen)
        c->klen = klen;
      if (!item || !key || !klen || !id || !(id->s = malloc(48)) || !(c->key[c->n] = strdup("id")))
        return free(id ? id->s : NULL), free(id), json_free(m), NULL;
      id->type = JSON_STRING, id->len = (size_t)snprintf(id->s, 48, "call_%s%lld_%zu", reply_boot_tag(), rid, i);
      c->item[c->n] = id, c->klen[c->n] = 2, c->n++;
    }
    return m;
  }
  free(b.p);
  if (s->d->loose) /* a block-shaped turn out of the format: its open blocks' text (the stream's) */
  {
    JsonBuf l = {0};
    s->d->loose(s->text.p ? s->text.p : "", s->shape.p ? s->shape.p : "", s->text.n, &l);
    Json *m = l.oom ? NULL : json_parse_within(l.p, l.n, API_TREE_MAX, NULL, jerr);
    free(l.p);
    return m;
  }
  /* out of the format: reasoning before </think>, the content after (the EOS dropped) */
  const char *p = s->text.p ? s->text.p : "", *sh = s->shape.p ? s->shape.p : "";
  size_t n = s->text.n;
  const char *eos_text = s->d->eos, *think_end = s->d->think_end;
  const size_t eos = strlen(eos_text);
  if (n >= eos && !memcmp(sh + n - eos, eos_text, eos))
    n -= eos;
  const char *end = mode == CHAT_THINKING ? memmem(sh, n, think_end, strlen(think_end)) : NULL;
  size_t rn = mode != CHAT_THINKING ? 0 : end ? (size_t)(end - sh) : n;
  size_t c0 = mode != CHAT_THINKING ? 0 : end ? rn + strlen(think_end) : n, r0 = 0;
  if (s->d->trims) /* as the stream passed it over: a phase's leading whitespace, and a closed reasoning's trailing
                      (held before </think>, never sent) */
  {
    r0 = qchat_space_lead(sh, rn), c0 += qchat_space_lead(sh + c0, n - c0);
    if (end)
      rn -= qchat_space_trail(sh + r0, rn - r0);
  }
  json_puts(&b, "{\"role\": \"assistant\", \"content\": "), json_dump_string(&b, p + c0, n - c0);
  json_puts(&b, ", \"reasoning_content\": "), json_dump_string(&b, p + r0, rn - r0);
  json_puts(&b, ", \"tool_calls\": []}");
  Json *m = b.oom ? NULL : json_parse_within(b.p, b.n, API_TREE_MAX, NULL, jerr);
  free(b.p);
  return m;
}

/* a run that gives no answer: a streamed one's error event (no [DONE]), or a 500. a completion its parse refused
   goes with it as its text (the EOS dropped): greedy, the same messages again are the same completion, so a client
   can only get past one by showing the model what it wrote - sent back, a client's text is defused as any */
void reply_fail_at(const Http *h, int status, bool stream, const char *why, const JsonBuf *completion, const char *eos)
{
  JsonBuf e = {0};
  json_puts(&e, "{\"error\": {\"message\": "), json_dump_string(&e, why, strlen(why));
  json_puts(&e, ", \"type\": \"server_error\"");
  if (completion)
  {
    size_t n = completion->n;
    if (n >= strlen(eos) && !memcmp(completion->p + n - strlen(eos), eos, strlen(eos)))
      n -= strlen(eos);
    json_puts(&e, ", \"completion\": "), json_dump_string(&e, n ? completion->p : "", n);
  }
  json_puts(&e, "}}");
  if (e.oom)
  {
    if (!stream) /* an open stream takes no status line: its end without [DONE] the error */
      http_error(h, 500, why);
  }
  else if (stream)
    http_stream_event(h->fd, e.p, e.n);
  else /* the model's answer attached (it did not parse): the same request the same answer - an OpenAI client told
          not to retry it (x-should-retry: theirs) */
    http_send_h(h, status, "application/json", e.p, e.n, completion ? "x-should-retry: false\r\n" : NULL);
  free(e.p);
}

void reply_fail(const Http *h, bool stream, const char *why, const JsonBuf *completion, const char *eos)
{
  reply_fail_at(h, 500, stream, why, completion, eos);
}

/* the x-osmos-loop header line (loop.h's value, "\r\n" ended) */
void reply_loop_head(char *out, size_t cap, const Answer *s)
{
  char v[512];
  loop_header(v, sizeof v, s->loop);
  const int w = snprintf(out, cap, "x-osmos-loop: %s\r\n", v);
  if (s->sampled && w > 0 && (size_t)w < cap)
    snprintf(out + w, cap - (size_t)w, "x-osmos-seed: %llu\r\n", s->seed);
}

/* ", \"osmos\": {\"loop\": {...}, \"prompt\": {\"via\": ..., \"reused\": ..., \"prompt_tokens\": ..., \"computed\": ...}}" */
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

/* usage and timings, as fields after a response's choices (", ...") */
static void usage(JsonBuf *b, const Run *r, size_t prompt_n)
{
  char t[512];
  const size_t computed = prompt_n > r->reused ? prompt_n - r->reused : 0;
  const double pps = r->prompt_ms > 0 ? 1e3 * (double)computed / r->prompt_ms : 0;
  const double dps = r->decode_ms > 0 ? 1e3 * (double)r->n / r->decode_ms : 0;
  snprintf(t, sizeof t,
           ", \"usage\": {\"prompt_tokens\": %zu, \"completion_tokens\": %zu, \"total_tokens\": %zu, "
           "\"prompt_tokens_details\": {\"cached_tokens\": %u}}, \"timings\": {\"prompt_n\": %zu, \"prompt_ms\": "
           "%.3f, \"prompt_per_second\": %.3f, \"predicted_n\": %zu, \"predicted_ms\": %.3f, \"predicted_per_second\": "
           "%.3f}",
           prompt_n, r->n, prompt_n + r->n, r->reused, prompt_n, r->prompt_ms, pps, r->n, r->decode_ms, dps);
  json_puts(b, t);
}

static const char *finish_of(const Run *r, const Json *m)
{
  const Json *calls = json_get(m, "tool_calls");
  if (calls && calls->n)
    return "tool_calls";
  return !strcmp(r->finish, "length") ? "length" : "stop";
}

/* the end of a streamed answer: its tool calls, its finish (usage beside it when asked), [DONE] */
void reply_stream_end(Answer *s, const Request *rq, const Run *r, const Json *m, size_t prompt_n)
{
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
      free(d.p);
      return;
    }
    answer_chunk(s, d.p, NULL, "");
    free(d.p);
  }
  JsonBuf u = {0};
  if (rq->usage)
    usage(&u, r, prompt_n);
  osmos_json(&u, &rq->loop, r, prompt_n); /* loop signals and prompt reuse source, every stream's last chunk */
  if (u.oom)
    s->gone = s->oom = true;
  else
    answer_chunk(s, "{}", finish_of(r, m), u.p ? u.p : "");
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
  json_puts(&b, "}, \"finish_reason\": "), json_dump_string(&b, finish_of(r, m), strlen(finish_of(r, m)));
  json_puts(&b, "}]");
  usage(&b, r, prompt_n);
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
