/* POST /v1/chat/completions (api.h's api_chat): single-snapshot dead vs loading limit check, fast prompt_build,
   zero-redecode reasoning_tokens accounting, streaming OOM error event, and accurate error finish metrics */
#define _GNU_SOURCE
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "answer.h"
#include "api.h"
#include "api_util.h"
#include "osmos/err.h"
#include "prompt.h"
#include "reply.h"
#include "server.h"

typedef enum ImgErr
{
  IMG_OK = 0,
  IMG_REFUSED,
  IMG_LOADING,
  IMG_BUSY,
  IMG_OVER,
  IMG_SERVER_ERR,
  IMG_OOM,
  IMG_GONE,
} ImgErr;

typedef enum LimitStatus
{
  LIM_OK = 0,
  LIM_LOADING,
  LIM_DEAD,
  LIM_OVER,
} LimitStatus;

/* atomic check of engine readiness, death, context, and KV pool cap */
static LimitStatus check_prompt_limit(Engine *e, size_t n, uint64_t *lim_out, unsigned *ctx_out, uint64_t *kvt_out,
                                      char err[OSMOS_ERR])
{
  EngineSnapshot snap;
  engine_snapshot(e, &snap);
  if (snap.dead)
    return osmos_fail(err, "the engine exited"), LIM_DEAD;
  if (!snap.ready)
    return osmos_fail(err, "the engine is not ready (loading)"), LIM_LOADING;
  const uint64_t lim = snap.kv_tokens && snap.kv_tokens < snap.max_ctx ? snap.kv_tokens : (uint64_t)snap.max_ctx;
  if (lim_out)
    *lim_out = lim;
  if (ctx_out)
    *ctx_out = snap.max_ctx;
  if (kvt_out)
    *kvt_out = snap.kv_tokens;
  if (n >= lim)
  {
    if (snap.kv_tokens && snap.kv_tokens < snap.max_ctx)
      osmos_fail(err, "the prompt is %zu tokens: the KV cache pool holds %" PRIu64, n, snap.kv_tokens);
    else
      osmos_fail(err, "the prompt is %zu tokens: the context is %u", n, snap.max_ctx);
    return LIM_OVER;
  }
  return LIM_OK;
}

static int32_t *with_images(Api *a, int client_fd, int32_t *ids, size_t *n, unsigned *mark, ApiImages *im,
                            bool check_lim, Run **run, GenImg **at, uint64_t *lim_out, ImgErr *err_kind,
                            char err[OSMOS_ERR])
{
  *err_kind = IMG_OK;
  size_t pads = 0, rows = 0;
  for (size_t i = 0; i < *n; i++)
    pads += ids[i] == a->vision.pad;
  if (pads != im->n)
    return *err_kind = IMG_REFUSED, free(ids),
           osmos_fail(err, "the prompt's image placeholders (%zu) not its images (%zu)", pads, im->n), NULL;
  if (!(*run = engine_open(&a->engine, err)))
  {
    *err_kind = !strcmp(err, "out of memory") ? IMG_OOM
                : strstr(err, "not ready")    ? IMG_LOADING
                                              : IMG_SERVER_ERR;
    return free(ids), NULL;
  }
  for (size_t k = 0; k < im->n; k++)
  {
    if (k > 0 && api_fd_closed(client_fd))
      return *err_kind = IMG_GONE, free(ids), NULL;
    size_t dup = k;
    for (size_t j = 0; j < k; j++)
      if (im->v[j].hash == im->v[k].hash && im->v[j].n == im->v[k].n &&
          !memcmp(im->v[j].bytes, im->v[k].bytes, im->v[k].n))
      {
        dup = j;
        break;
      }
    unsigned grid[3];
    if (dup < k)
      grid[0] = im->v[dup].t, grid[1] = im->v[dup].h, grid[2] = im->v[dup].w;
    else
    {
      char path[PATH_MAX];
      if (!api_image_file(&a->vision, &im->v[k], path, err))
        return *err_kind = IMG_SERVER_ERR, free(ids), NULL;
      bool srv_err = false;
      const bool ok = engine_image(&a->engine, *run, im->v[k].hash, path, grid, &srv_err, err);
      unlink(path);
      if (!ok)
      {
        *err_kind = srv_err ? IMG_SERVER_ERR
                    : (strstr(err, "more images waiting") || strstr(err, "staged image limit")) ? IMG_BUSY
                                                                                                 : IMG_REFUSED;
        return free(ids), NULL;
      }
    }
    im->v[k].t = grid[0], im->v[k].h = grid[1], im->v[k].w = grid[2];
    const uint64_t r = (uint64_t)grid[0] * grid[1] * grid[2];
    if (!r || r > UINT32_MAX || rows > (size_t)UINT32_MAX - (size_t)r)
      return *err_kind = IMG_REFUSED, free(ids), osmos_fail(err, "an image's grid from the engine has no rows"), NULL;
    rows += (size_t)r;
  }
  if (*n - pads > (size_t)UINT32_MAX - rows)
    return *err_kind = IMG_OVER, free(ids), osmos_fail(err, "the prompt with images exceeds maximum length"), NULL;
  const size_t total = *n - pads + rows;
  if (check_lim)
  {
    const LimitStatus ls = check_prompt_limit(&a->engine, total, lim_out, NULL, NULL, err);
    if (ls != LIM_OK)
    {
      if (ls == LIM_OVER)
        *n = total;
      *err_kind = ls == LIM_LOADING ? IMG_LOADING : ls == LIM_OVER ? IMG_OVER : IMG_SERVER_ERR;
      return free(ids), NULL;
    }
  }
  int32_t *out = malloc(total * sizeof *out);
  *at = calloc(im->n, sizeof **at);
  if (!out || !*at)
    return *err_kind = IMG_OOM, free(out), free(ids), osmos_fail(err, "out of memory"), NULL;
  size_t w = 0, k = 0;
  const unsigned m = *mark;
  for (size_t i = 0; i < *n; i++)
  {
    if (ids[i] != a->vision.pad)
    {
      out[w++] = ids[i];
      continue;
    }
    const size_t r = (size_t)im->v[k].t * im->v[k].h * im->v[k].w;
    (*at)[k] = (GenImg){(unsigned)w, im->v[k].hash};
    if (m && i < m)
      *mark += (unsigned)(r - 1);
    for (size_t j = 0; j < r; j++)
      out[w++] = ids[i];
    k++;
  }
  free(ids);
  *n = w;
  return out;
}

/* compute reasoning token count using lengths recorded during answer_take (zero tokenizer_piece re-decodes) */
size_t reply_reasoning_tokens(const Answer *s, const Request *rq)
{
  if (!s->tok_n || !s->text.p || !s->text.n)
    return 0;
  const char *shp = answer_shape_ptr(s);
  const size_t n = s->text.n;
  const size_t lim = api_strip_eos2(shp, n, s->d->eos, s->d->eos2);
  if (s->d->header && s->d->block_end)
  {
    size_t rtoks = 0, tok_i = 0, tok_off = 0, pos = 0;
    const size_t end_n = strlen(s->d->block_end);
    while (pos < lim && tok_i < s->tok_n)
    {
      DialectField field;
      const long h = s->d->header(shp + pos, lim - pos, &field);
      if (h <= 0 || field == DIALECT_DONE)
        break;
      const size_t body_start = pos + (size_t)h;
      const char *be = memmem(shp + body_start, lim - body_start, s->d->block_end, end_n);
      const size_t body_end = be ? (size_t)(be - shp) : lim;
      while (tok_i < s->tok_n && tok_off < body_end)
      {
        const size_t next = tok_off + s->tok_lens[tok_i];
        if (field == DIALECT_REASONING && tok_off >= body_start && next <= body_end && s->tok_lens[tok_i] > 0)
          rtoks++;
        tok_off = next, tok_i++;
      }
      pos = be ? body_end + end_n : lim;
    }
    return rtoks;
  }
  if (s->d->header)
  {
    DialectField field;
    const long h = s->d->header(shp, lim, &field);
    if (h <= 0 || field != DIALECT_REASONING)
      return 0;
    const size_t body_start = (size_t)h;
    const char *te = memmem(shp + body_start, lim > body_start ? lim - body_start : 0, s->d->think_end,
                            strlen(s->d->think_end));
    const size_t body_end = te ? (size_t)(te - shp) : lim;
    size_t rtoks = 0, off = 0;
    for (size_t i = 0; i < s->tok_n && off < body_end; i++)
    {
      const size_t next = off + s->tok_lens[i];
      if (off >= body_start && next <= body_end && s->tok_lens[i] > 0)
        rtoks++;
      off = next;
    }
    return rtoks;
  }
  if (rq->mode != CHAT_THINKING)
    return 0;
  const char *te = memmem(shp, lim, s->d->think_end, strlen(s->d->think_end));
  const size_t r_end = te ? (size_t)(te - shp) : lim;
  size_t rtoks = 0, off = 0;
  for (size_t i = 0; i < s->tok_n && off < r_end; i++)
  {
    off += s->tok_lens[i];
    if (off <= r_end && s->tok_lens[i] > 0)
      rtoks++;
  }
  return rtoks;
}

ChatPrepErr chat_prepare(Api *a, int client_fd, Request *rq, bool count_only, Run **run_out, size_t *n_out,
                         uint64_t *lim_out, char err[OSMOS_ERR])
{
  if (run_out)
    *run_out = NULL;
  if (n_out)
    *n_out = 0;
  if (lim_out)
    *lim_out = 0;
  const size_t budget = a->tree_max ? a->tree_max : API_TREE_MAX;
  if (rq->mode == CHAT_THINKING && !rq->effort_given && a->has_default_effort)
  {
    if (a->reasoning_effort[0] && !rq->level[0])
      snprintf(rq->level, sizeof rq->level, "%s", a->reasoning_effort);
    if (a->default_effort > 0)
      rq->effort = a->default_effort;
    if (a->default_effort_value && !rq->effort_value)
    {
      size_t rem = budget;
      rq->effort_value = json_clone_within(a->default_effort_value, &rem, NULL);
      if (!rq->effort_value)
        return osmos_fail(err, "out of memory"), CHAT_PREP_SERVER_ERR;
    }
  }
  GenThink think = {0};
  think.close = -1, think.ban = -1;
  if (!count_only && !dialect_think_budget(a->d, a->tok, rq, &think, err))
    return CHAT_PREP_SERVER_ERR;
  ApiImages im;
  bool img_oom = false;
  size_t *img_order = NULL;
  if (a->d->msg_order && rq->messages && rq->messages->type == JSON_ARRAY && rq->messages->n)
  {
    img_order = malloc(rq->messages->n * sizeof *img_order);
    if (!img_order || !a->d->msg_order(rq->messages, img_order, err))
      return free(img_order), osmos_fail(err, "%s", err[0] ? err : "out of memory"), CHAT_PREP_SERVER_ERR;
  }
  const bool img_ok = api_images_read_ordered(&a->vision, rq->messages, img_order, &im, &img_oom, err);
  free(img_order);
  if (!img_ok)
    return img_oom ? CHAT_PREP_SERVER_ERR : CHAT_PREP_BAD_IMG;
  size_t n = 0;
  unsigned mark = 0;
  bool prompt_oom = false;
  int32_t *ids = count_only ? prompt_ids(a, rq, &n, &prompt_oom, err) : prompt_build(a, rq, &n, &mark, &prompt_oom, err);
  Run *pre = NULL;
  GenImg *spans = NULL;
  ImgErr img_err = IMG_OK;
  if (ids && im.n)
    ids = with_images(a, client_fd, ids, &n, &mark, &im, !count_only, &pre, &spans, lim_out, &img_err, err);
  else if (ids && a->vision.pad >= 0)
  {
    for (size_t i = 0; i < n; i++)
      if (ids[i] == a->vision.pad)
      {
        free(ids), ids = NULL, img_err = IMG_REFUSED;
        osmos_fail(err, "the prompt has an image placeholder without an image");
        break;
      }
  }
  if (n_out)
    *n_out = n;
  if (count_only)
  {
    const bool have_ids = ids != NULL;
    if (pre)
      (void)engine_stop(&a->engine, pre), engine_release(&a->engine, pre);
    free(ids), free(spans), api_images_free(&im);
    if (have_ids)
      return CHAT_PREP_OK;
    if (img_err == IMG_GONE)
      return CHAT_PREP_GONE;
    if (img_err == IMG_REFUSED)
      return CHAT_PREP_BAD_IMG;
    if (img_err == IMG_OVER)
      return CHAT_PREP_OVER_CTX;
    if (img_err == IMG_BUSY)
      return CHAT_PREP_BUSY;
    if (img_err == IMG_LOADING)
      return CHAT_PREP_LOADING;
    return prompt_oom || img_err == IMG_SERVER_ERR || img_err == IMG_OOM ? CHAT_PREP_SERVER_ERR : CHAT_PREP_BAD_REQ;
  }
  bool loading = img_err == IMG_LOADING, over = img_err == IMG_OVER;
  const bool busy = img_err == IMG_BUSY, img_gone = img_err == IMG_GONE;
  bool server_err = img_err == IMG_SERVER_ERR || img_err == IMG_OOM || prompt_oom;
  const bool refused = img_err == IMG_REFUSED;
  if (ids)
  {
    unsigned ctx = 0;
    uint64_t kvt = 0, lim = 0;
    const LimitStatus ls = check_prompt_limit(&a->engine, n, &lim, &ctx, &kvt, err);
    if (lim_out)
      *lim_out = lim;
    if (ls != LIM_OK)
    {
      free(ids), ids = NULL;
      if (ls == LIM_LOADING)
        loading = true;
      else if (ls == LIM_OVER)
        over = true;
      else
        server_err = true;
    }
    else if ((rq->max_tokens && n + rq->max_tokens > lim) || (!rq->max_tokens && kvt && kvt < ctx))
      rq->max_tokens = (unsigned)(lim - n);
  }
  if (ids && think.budget && !think.n_open && !dialect_prompt_opened_think(a->d, a->tok, ids, n))
    memset(&think, 0, sizeof think), think.close = -1, think.ban = -1;
  const Sampling samp = {rq->temperature, rq->top_p, rq->min_p, rq->seed, rq->top_k};
  const GenThink *tp = think.budget ? &think : NULL;
  Run *r = !ids ? NULL
           : pre ? (engine_gen(&a->engine, pre, ids, n, rq->max_tokens, mark, rq->no_cache, &samp, tp, spans, im.n), pre)
                 : engine_run(&a->engine, ids, n, rq->max_tokens, mark, rq->no_cache, &samp, tp, err);
  const uint64_t phash =
      r && rq->loop.has_assistant ? prompt_hash_ids(ids, n, &samp, rq->reasoning_budget_tokens, spans, im.n) : 0;
  if (ids && !r)
  {
    if (!strcmp(err, "out of memory") || !strcmp(err, "the engine exited"))
      server_err = true;
    else if (strstr(err, "not ready"))
      loading = true;
    else
      server_err = true;
  }
  if (pre && !r)
    (void)engine_stop(&a->engine, pre), engine_release(&a->engine, pre);
  free(ids), free(spans), api_images_free(&im);
  if (!r)
  {
    if (img_gone)
      return CHAT_PREP_GONE;
    if (refused)
      return CHAT_PREP_BAD_IMG;
    if (over)
      return CHAT_PREP_OVER_CTX;
    if (server_err)
      return CHAT_PREP_SERVER_ERR;
    if (busy)
      return CHAT_PREP_BUSY;
    return loading ? CHAT_PREP_LOADING : CHAT_PREP_BAD_REQ;
  }
  /* check for immediate local error from engine_gen (e.g. OOM or closed pipe) BEFORE opening 200 OK SSE */
  pthread_mutex_lock(&r->mu);
  const bool imm_err = r->done && !strcmp(r->finish, "error");
  if (imm_err)
    snprintf(err, OSMOS_ERR, "%s", r->err[0] ? r->err : "engine error");
  pthread_mutex_unlock(&r->mu);
  if (imm_err)
    return engine_release(&a->engine, r), CHAT_PREP_SERVER_ERR;
  if (rq->loop.has_assistant)
  {
    rq->loop.prompt_repeats = prompt_record(a, phash, n);
    if (rq->loop.prompt_repeats >= LOOP_PROMPT_REPEATS)
      rq->loop.stuck = true;
  }
  if (rq->loop.stuck)
  {
    engine_note_stuck(&a->engine);
    fprintf(stderr, "osmos-api: request %lld: loop stuck (turns=%u text=%u calls=%u unchanged=%u prompt=%u)\n", r->rid,
            rq->loop.turns_without_call, rq->loop.assistant_repeats, rq->loop.repeat_count, rq->loop.unchanged_repeats,
            rq->loop.prompt_repeats);
  }
  *run_out = r;
  return CHAT_PREP_OK;
}

void api_chat(Api *a, Http *h)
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
  const bool ok = request_read_with(body, a->d, a->fill_orphans, a->preserve_thinking, a->preserve_set, a->temperature,
                                    a->top_p, a->top_k, a->min_p, budget, &a->ignore, &a->ignore_log, &rq, err);
  json_free(body);
  if (!ok)
  {
    http_error(h, 400, err);
    return;
  }
  Run *r = NULL;
  size_t n = 0;
  const ChatPrepErr pe = chat_prepare(a, h->fd, &rq, false, &r, &n, NULL, err);
  if (pe != CHAT_PREP_OK)
  {
    if (pe == CHAT_PREP_GONE)
      ;
    else if (pe == CHAT_PREP_BAD_IMG)
      http_error_code(h, 400, err, "messages", "invalid_image");
    else if (pe == CHAT_PREP_OVER_CTX)
      http_error_code(h, 400, err, "messages", "context_length_exceeded");
    else if (pe == CHAT_PREP_SERVER_ERR)
      http_error(h, 500, err);
    else if (pe == CHAT_PREP_BUSY)
      http_error_head(h, 503, err, NULL, NULL, API_RETRY_AFTER_BUSY_POOL);
    else
      http_error_head(h, pe == CHAT_PREP_LOADING ? 503 : 400, err, NULL, NULL,
                      pe == CHAT_PREP_LOADING ? API_RETRY_AFTER_CHAT_LOAD : NULL);
    request_free(&rq);
    return;
  }
  Answer s = {.fd = h->fd,
              .http = h,
              .keepalive_ms = a->keepalive_ms ? a->keepalive_ms : REPLY_KEEPALIVE_MS,
              .stream = rq.stream,
              .include_usage = rq.usage,
              .model = a->model,
              .d = a->d,
              .created = (long long)time(NULL),
              .phase = rq.mode == CHAT_THINKING ? PHASE_REASONING : PHASE_CONTENT,
              .loop = &rq.loop,
              .sampled = rq.sampled,
              .seed = rq.seed,
              .boundary = a->d->header != NULL};
  snprintf(s.id, sizeof s.id, "chatcmpl-osmos-%s%lld", a->boot_tag, r->rid);
  char head[768];
  reply_loop_head(head, sizeof head, &s);
  if (rq.stream)
    (void)answer_open_stream(&s, head);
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
        http_stream_event(h->fd, API_OOM_ERROR_BODY, sizeof API_OOM_ERROR_BODY - 1);
      else
        http_error(h, 500, "out of memory");
    }
  }
  else if (!strcmp(r->finish, "error"))
  {
    if (strstr(r->err, "KV cache pool full") || strstr(r->err, "wait queue full"))
    {
      if (rq.stream)
        reply_fail_at(h, 503, true, r->err, NULL, NULL, NULL, NULL, NULL);
      else
        http_error_head(h, 503, r->err, NULL, NULL, API_RETRY_AFTER_BUSY_POOL);
    }
    else if (strstr(r->err, "past the KV cache pool"))
    {
      if (rq.stream)
        reply_fail_at(h, 400, true, r->err, "messages", "context_length_exceeded", NULL, NULL, NULL);
      else
        http_error_code(h, 400, r->err, "messages", "context_length_exceeded");
    }
    else
      reply_fail(h, rq.stream, r->err, NULL, NULL, NULL);
  }
  else if (!strcmp(r->finish, "cancel"))
  {
    if (rq.stream)
      reply_fail_at(h, 503, true, "the server stopped before the answer's end (osmos-api shutting down)", NULL, NULL,
                    NULL, NULL, NULL);
    else
      http_error_head(h, 503, "the server stopped before the answer's end (osmos-api shutting down)", NULL, NULL,
                      API_RETRY_AFTER_BUSY_POOL);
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
      reply_fail(h, rq.stream, err, &s.text, a->d->eos, a->d->eos2);
    }
    else if (!m)
    {
      engine_mark_error(&a->engine, r);
      reply_fail(h, rq.stream, perr[0] ? perr : "out of memory", NULL, NULL, NULL);
    }
    else
    {
      s.reasoning_tokens = reply_reasoning_tokens(&s, &rq);
      if (rq.stream)
      {
        if (!parsed)
          answer_flush(&s);
        reply_stream_end(&s, &rq, r, m, n);
        if (s.oom)
          engine_mark_error(&a->engine, r);
      }
      else
        reply_whole(&s, r, m, n);
    }
    json_free(m);
  }
  answer_free(&s);
  request_free(&rq);
  engine_release(&a->engine, r);
}
