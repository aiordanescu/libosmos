/* POST /v1/chat/completions (api.h's api_chat): the request's messages copied, their special tokens defused, rendered
   (the chat encoding) and tokenized, its mark found, run on the engine - its answer reply.c's */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include "answer.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/err.h"
#include "api.h"
#include "reply.h"

/* a deep copy of j; NULL for NULL or out of memory (*oom) */
static Json *copy(const Json *j, bool *oom)
{
  if (!j)
    return NULL;
  size_t rem = SIZE_MAX;
  Json *c = json_clone_within(j, &rem, NULL);
  if (!c)
    *oom = true;
  return c;
}

/* the string leaves a template joins from a content array element: bare JSON_STRING (Qwen4/LFM3/Hy4), {"text": ...},
   or - output true, Hy4's tool message alone - its {"output": "..." | [...]} in the text's place. every other template
   renders "text" whatever else a part holds, so each reading is defused (defuse_parts): the joined string defused must
   be the one a template renders */
static void collect_leaves(Json *item, bool output, JsonBuf *all, Json ***leaves, size_t *n, size_t *cap, bool *oom)
{
  if (!item || *oom)
    return;
  if (item->type == JSON_STRING)
  {
    if (*n == *cap)
    {
      const size_t nc = *cap ? *cap * 2 : 16;
      Json **p = realloc(*leaves, nc * sizeof *p);
      if (!p)
      {
        *oom = true;
        return;
      }
      *leaves = p, *cap = nc;
    }
    (*leaves)[(*n)++] = item;
    json_put(all, item->s, item->len);
    return;
  }
  if (item->type == JSON_OBJECT)
  {
    Json *out = output ? (Json *)json_get(item, "output") : NULL;
    if (out)
    {
      if (out->type == JSON_STRING)
        collect_leaves(out, false, all, leaves, n, cap, oom);
      else if (out->type == JSON_ARRAY)
        for (size_t i = 0; i < out->n; i++)
          collect_leaves(out->item[i], false, all, leaves, n, cap, oom);
      return;
    }
    Json *txt = (Json *)json_get(item, "text");
    if (txt && txt->type == JSON_STRING)
      collect_leaves(txt, false, all, leaves, n, cap, oom);
  }
}

static size_t count_leaves(const Json *item, bool output, bool join_str)
{
  if (!item)
    return 0;
  if (item->type == JSON_STRING)
    return join_str ? 1 : 0;
  if (item->type == JSON_OBJECT)
  {
    const Json *out = output ? json_get(item, "output") : NULL;
    if (out)
    {
      if (out->type == JSON_STRING)
        return 1;
      if (out->type == JSON_ARRAY)
      {
        size_t total = 0;
        for (size_t i = 0; i < out->n; i++)
          total += count_leaves(out->item[i], false, true);
        return total;
      }
      return 0;
    }
    const Json *txt = json_get(item, "text");
    return txt && txt->type == JSON_STRING ? 1 : 0;
  }
  return 0;
}

static bool has_output(const Json *arr)
{
  for (size_t i = 0; i < arr->n; i++)
    if (arr->item[i]->type == JSON_OBJECT && json_get(arr->item[i], "output"))
      return true;
  return false;
}

/* an array's text parts' strings as one (a template joins them with nothing between), defused, the bytes written back:
   a special token's text cut across two parts is text too. fails closed via *oom */
static size_t defuse_parts_as(Json *arr, bool output, const Tokenizer *t, bool *oom)
{
  JsonBuf all = {0};
  Json **leaves = NULL;
  size_t parts = 0, cap = 0, changed = 0;
  for (size_t i = 0; i < arr->n; i++)
    collect_leaves(arr->item[i], output, &all, &leaves, &parts, &cap, oom);
  if (all.oom || *oom)
    return free(all.p), free(leaves), *oom = true, (size_t)0;
  if (parts > 1)
  {
    changed = tokenizer_defuse(t, all.p, all.n);
    size_t at = 0;
    for (size_t i = 0; i < parts; i++)
      memcpy(leaves[i]->s, all.p + at, leaves[i]->len), at += leaves[i]->len;
  }
  free(all.p), free(leaves);
  return changed;
}

static size_t defuse_parts(Json *arr, const Tokenizer *t, bool *oom)
{
  const size_t changed = defuse_parts_as(arr, false, t, oom);
  return changed + (!*oom && has_output(arr) ? defuse_parts_as(arr, true, t, oom) : 0);
}

/* j's strings and keys defused in place (tokenizer_defuse), the bytes changed. a call's "arguments" as a JSON string
   (inside tool_calls) the template reads as its object (chat_tools.c's arguments(): decoded twice at most): an escaped
   special token's text in it is that text once decoded - so its object, decoded and defused, in its place */
static size_t defuse(Json *j, const Tokenizer *t, bool in_call, bool *oom)
{
  size_t changed = j->type == JSON_STRING ? tokenizer_defuse(t, j->s, j->len) : 0;
  if (j->type == JSON_ARRAY)
    changed += defuse_parts(j, t, oom);
  for (size_t i = 0; !*oom && i < j->n; i++)
  {
    Json *v = j->item[i];
    if (in_call && j->key && !strcmp(j->key[i], "arguments") && v->type == JSON_STRING)
    {
      char jerr[OSMOS_ERR] = "";
      Json *o = NULL;
      for (int d = 0; d < 2 && (o ? o : v)->type == JSON_STRING; d++)
      {
        Json *next = json_parse_within((o ? o : v)->s, (o ? o : v)->len, API_TREE_MAX, NULL, jerr);
        if (!next)
          break;
        json_free(o), o = next;
      }
      const size_t q = o && o->type == JSON_OBJECT ? defuse(o, t, false, oom) : 0;
      if (q && !*oom)
        json_free(v), j->item[i] = v = o, o = NULL, changed += q;
      json_free(o);
      if (q)
        continue;
    }
    const bool child_call =
        j->type == JSON_ARRAY ? in_call : (j->key && (!strcmp(j->key[i], "tool_calls") || (in_call && !strcmp(j->key[i], "function"))));
    changed += defuse(v, t, child_call, oom);
    if (j->key)
      changed += tokenizer_defuse(t, j->key[i], j->klen[i]);
  }
  return changed;
}

/* read-only pre-check: whether j may contain any special token text (or multi-part text / escaped tool arguments
   that need full copy+defuse); skips deep-cloning messages/tools in the common clean case */
static bool needs_defuse(const Json *j, const Tokenizer *t, bool in_call, bool join_str)
{
  if (!j)
    return false;
  if (j->type == JSON_STRING)
    return tokenizer_has_special(t, j->s, j->len);
  if (j->type == JSON_ARRAY)
  {
    size_t parts = 0, as_output = 0;
    for (size_t i = 0; i < j->n; i++)
    {
      parts += count_leaves(j->item[i], false, join_str), as_output += count_leaves(j->item[i], true, join_str);
      if (parts > 1 || as_output > 1)
        return true;
    }
  }
  for (size_t i = 0; i < j->n; i++)
  {
    const Json *v = j->item[i];
    if (j->key && tokenizer_has_special(t, j->key[i], j->klen[i]))
      return true;
    if (in_call && j->key && !strcmp(j->key[i], "arguments") && v->type == JSON_STRING && memchr(v->s, '\\', v->len))
      return true;
    const bool child_call =
        j->type == JSON_ARRAY ? in_call : (j->key && (!strcmp(j->key[i], "tool_calls") || (in_call && !strcmp(j->key[i], "function"))));
    const bool child_join =
        j->key && (!strcmp(j->key[i], "content") || !strcmp(j->key[i], "output") ||
                   !strcmp(j->key[i], "reasoning_content") || !strcmp(j->key[i], "reasoning"));
    if (needs_defuse(v, t, child_call, child_join))
      return true;
  }
  return false;
}

/* the prompt's ids: the rendered messages, a special token only where the template put one. a client's string that
   holds a special token's text (a tool's result quoting a chat's markup) is that text: the request rendered again
   from its strings defused is the shape (tokenizer_encode_shaped), and the two renders must differ only in the
   bytes defused - else refused, never guessed */
static int32_t *prompt_ids(Api *a, const Request *rq, size_t *n, char err[OSMOS_ERR])
{
  char cerr[OSMOS_ERR] = "";
  JsonBuf text = {0}, shape = {0};
  if (!a->d->render(rq, &text, cerr))
    return free(text.p), osmos_fail(err, "%s", cerr), NULL;
  size_t changed = 0;
  bool oom = text.oom;
  if (!oom && (needs_defuse(rq->messages, a->tok, false, false) || needs_defuse(rq->tools, a->tok, false, false)))
  {
    Request sh = *rq;
    sh.messages = copy(rq->messages, &oom), sh.tools = copy(rq->tools, &oom);
    sh.branch = rq->messages; /* the template's choices the text's (a defused string reads otherwise) */
    if (sh.messages && !oom)
      changed += defuse(sh.messages, a->tok, false, &oom);
    if (sh.tools && !oom)
      changed += defuse(sh.tools, a->tok, false, &oom);
    if (!oom && changed && !a->d->render(&sh, &shape, cerr))
      oom = false, changed = 0, shape.oom = false, free(shape.p), shape.p = NULL, shape.n = (size_t)-1; /* flagged below */
    json_free(sh.messages), json_free(sh.tools);
  }
  const char *why = oom ? "out of memory"
                        : shape.n == (size_t)-1 ? "the request's strings defused, its prompt refused"
                        : changed && (shape.oom || shape.n != text.n)
                            ? (shape.oom ? "out of memory"
                                         : "the prompt's own special tokens could not be told from its strings' text")
                            : NULL;
  int32_t *ids = why ? NULL : malloc((text.n + 1) * sizeof *ids); /* a token is a byte or more */
  const int64_t k = !ids ? -1 : changed ? tokenizer_encode_shaped(a->tok, text.p, shape.p, text.n, ids, text.n + 1)
                                        : tokenizer_encode(a->tok, text.p, text.n, true, ids, text.n + 1);
  free(text.p), free(shape.p);
  if (k < 0 || (size_t)k > text.n + 1) /* (encode_shaped's -1: a shape not the text defused) */
    return free(ids),
           osmos_fail(err, "%s", why ? why : ids ? "the prompt's own special tokens could not be told from its "
                                                          "strings' text" : "out of memory"), NULL;
  *n = (size_t)k;
  return ids;
}

/* where a turn after a new user message leaves this prompt, when the template then drops its latest reasoning
   (Dialect.drops): the tokens this prompt shares with its next turn rendered (one more user message) - a point
   osmos-serve keeps (GEN mark=). 0: none, or no shorter than the prompt's own point (n - 1).
   borrows rq->messages' children via a shallow array wrapper (SCOPE.md: caller owns children, never freed here) */
static unsigned next_mark(Api *a, const Request *rq, const int32_t *ids, size_t n)
{
  if (!a->d->drops || !a->d->drops(rq) || !rq->messages || rq->messages->type != JSON_ARRAY)
    return 0;
  const size_t mn = rq->messages->n;
  Json **items = malloc((mn + 1) * sizeof *items);
  if (!items)
    return 0;
  if (mn)
    memcpy(items, rq->messages->item, mn * sizeof *items);
  Json role_v = {.type = JSON_STRING, .s = (char *)"user", .len = 4};
  Json cont_v = {.type = JSON_STRING, .s = (char *)"next", .len = 4};
  char *keys[2] = {(char *)"role", (char *)"content"};
  size_t klens[2] = {4, 7};
  Json *vals[2] = {&role_v, &cont_v};
  Json user_msg = {.type = JSON_OBJECT, .n = 2, .key = keys, .klen = klens, .item = vals};
  items[mn] = &user_msg;
  Json next = {.type = JSON_ARRAY, .n = mn + 1, .item = items};
  Request nx = *rq;
  nx.messages = &next, nx.branch = NULL;
  char err[OSMOS_ERR] = "";
  size_t m = 0;
  int32_t *nid = prompt_ids(a, &nx, &m, err);
  free(items);
  size_t k = 0;
  while (nid && k < m && k < n && nid[k] == ids[k])
    k++;
  free(nid);
  return k + 1 < n ? (unsigned)k : 0;
}

static uint64_t fnv(uint64_t h, const void *p, size_t n)
{
  const uint8_t *b = p;
  for (size_t i = 0; i < n; i++)
    h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

/* 64-bit FNV-1a over a prompt's token ids and what decides its answer beside them: a frozen prompt is one that gets
   the same answer again. greedy: the ids alone (any seed the same answer); sampled: its temperature, top_p, top_k and
   seed too - a regeneration, best-of-N or a client's retry with no seed (one drawn each time) is a new answer, not a
   loop. the bounded ring on Api counts the exact retries */
static uint64_t prompt_hash_ids(const int32_t *ids, size_t n, const Sampling *s)
{
  uint64_t h = fnv(14695981039346656037ull, ids, n * sizeof *ids);
  if (s->temperature > 0)
  {
    const double v[2] = {s->temperature, s->top_p};
    h = fnv(fnv(fnv(h, v, sizeof v), &s->top_k, sizeof s->top_k), &s->seed, sizeof s->seed);
  }
  return h;
}

static unsigned prompt_record(Api *a, uint64_t hash, size_t n)
{
  pthread_mutex_lock(&a->seen_mu);
  int slot = -1, lru = 0;
  for (int i = 0; i < API_PROMPT_RING; i++)
  {
    if (a->seen[i].seq && a->seen[i].hash == hash && a->seen[i].n == n)
    {
      slot = i;
      break;
    }
    if (a->seen[i].seq < a->seen[lru].seq)
      lru = i;
  }
  const uint64_t seq = ++a->seen_seq;
  unsigned repeats;
  if (slot >= 0)
    a->seen[slot].seq = seq, repeats = ++a->seen[slot].repeats;
  else
    a->seen[lru] = (PromptSeen){hash, n, 1, seq}, repeats = 1;
  pthread_mutex_unlock(&a->seen_mu);
  return repeats;
}

/* the request's images given to osmos-serve (each IMG answered with its grid) under a run opened for them, then the
   prompt's placeholders - the template's own, one an image - each repeated to its image's rows (rows its grid's), at[]
   where each image's rows begin, *mark moved past the rows before it. NULL with why: placeholders not the images'
   count, an image osmos-serve refused (*refused: the request's 400), or no memory */
static int32_t *with_images(Api *a, int32_t *ids, size_t *n, unsigned *mark, ApiImages *im, Run **run, GenImg **at,
                            bool *refused, char err[OSMOS_ERR])
{
  size_t pads = 0, rows = 0;
  for (size_t i = 0; i < *n; i++)
    pads += ids[i] == a->vision.pad;
  if (pads != im->n)
    return *refused = true, free(ids),
           osmos_fail(err, "the prompt's image placeholders (%zu) not its images (%zu)", pads, im->n), NULL;
  if (!(*run = engine_open(&a->engine, err)))
    return free(ids), NULL;
  for (size_t k = 0; k < im->n; k++)
  {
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
        return free(ids), NULL;
      const bool ok = engine_image(&a->engine, *run, im->v[k].hash, path, grid, err);
      unlink(path);
      if (!ok)
      {
        if (engine_ready(&a->engine, NULL) && strcmp(err, "out of memory"))
          *refused = true;
        return free(ids), NULL;
      }
    }
    im->v[k].t = grid[0], im->v[k].h = grid[1], im->v[k].w = grid[2];
    const uint64_t r = (uint64_t)grid[0] * grid[1] * grid[2];
    if (!r || r > UINT32_MAX || rows > (size_t)UINT32_MAX - (size_t)r)
      return *refused = true, free(ids), osmos_fail(err, "an image's grid from the engine has no rows"), NULL;
    rows += (size_t)r;
  }
  if (*n - pads > (size_t)UINT32_MAX - rows)
    return *refused = true, free(ids), osmos_fail(err, "the prompt with images exceeds maximum length"), NULL;
  int32_t *out = malloc((*n - pads + rows) * sizeof *out);
  *at = calloc(im->n, sizeof **at);
  if (!out || !*at)
    return free(out), free(ids), osmos_fail(err, "out of memory"), NULL;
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

void api_chat(Api *a, Http *h)
{
  char err[OSMOS_ERR] = "", jerr[OSMOS_ERR] = "";
  Json *body = json_parse_within(h->body, h->body_n, API_TREE_MAX, NULL, jerr);
  if (!body || body->type != JSON_OBJECT)
  {
    osmos_fail(err, "the body is not a JSON object%s%s", body ? "" : ": ", body ? "" : jerr);
    json_free(body), http_error(h, 400, err);
    return;
  }
  Request rq;
  const bool ok = request_read(body, a->d, a->fill_orphans, a->preserve_thinking, a->temperature, a->top_p, a->top_k, &a->ignore, &rq,
                               err);
  json_free(body);
  if (!ok)
  {
    http_error(h, 400, err);
    return;
  }
  ApiImages im;
  if (!api_images_read(&a->vision, rq.messages, &im, err))
  {
    http_error(h, 400, err);
    request_free(&rq);
    return;
  }
  size_t n = 0;
  int32_t *ids = prompt_ids(a, &rq, &n, err);
  unsigned ctx = 0, mark = ids ? next_mark(a, &rq, ids, n) : 0;
  Run *pre = NULL; /* a run opened for its images: their IMG answers before its prompt's length is known */
  GenImg *spans = NULL;
  bool refused = false;
  if (ids && im.n)
    ids = with_images(a, ids, &n, &mark, &im, &pre, &spans, &refused, err);
  bool loading = false, over = false, oom = !ids && !strcmp(err, "out of memory");
  if (ids && !engine_ready(&a->engine, &ctx)) /* loading: no context known yet (its 503 below, said as it is) */
    snprintf(err, sizeof err, "the engine is not ready (loading)"), free(ids), ids = NULL, loading = true;
  else if (ids)
  {
    const unsigned kvt = engine_kv_tokens(&a->engine);
    const unsigned lim = kvt && kvt < ctx ? kvt : ctx;
    if (n >= lim)
    {
      if (kvt && kvt < ctx)
        snprintf(err, sizeof err, "the prompt is %zu tokens: the KV cache pool holds %u", n, kvt);
      else
        snprintf(err, sizeof err, "the prompt is %zu tokens: the context is %u", n, ctx);
      free(ids), ids = NULL, over = true;
    }
    else if ((rq.max_tokens && n + rq.max_tokens > lim) || (!rq.max_tokens && kvt && kvt < ctx))
      rq.max_tokens = (unsigned)(lim - n); /* past the limit (or unbounded under a smaller KV pool): finish "length" */
  }
  const Sampling samp = {rq.temperature, rq.top_p, rq.seed, rq.top_k};
  Run *r = !ids ? NULL
           : pre ? (engine_gen(&a->engine, pre, ids, n, rq.max_tokens, mark, &samp, spans, im.n), pre)
                 : engine_run(&a->engine, ids, n, rq.max_tokens, mark, &samp, err);
  /* hash prompt after dispatching GEN so prefill starts immediately in osmos-serve while we record loop state */
  const uint64_t phash = r && rq.loop.has_assistant ? prompt_hash_ids(ids, n, &samp) : 0;
  if (ids && !r)
  {
    if (!strcmp(err, "out of memory"))
      oom = true;
    else if (strstr(err, "not ready"))
      loading = true;
  }
  if (pre && !r) /* its images given, no GEN: osmos-serve's dropped (STOP), the run gone */
    engine_stop(&a->engine, pre), engine_release(&a->engine, pre);
  free(ids), free(spans), api_images_free(&im);
  if (!r)
  {
    if (refused)
      http_error_code(h, 400, err, "messages", "invalid_image");
    else if (over)
      http_error_code(h, 400, err, "messages", "context_length_exceeded");
    else if (oom)
      http_error(h, 500, err);
    else
      http_error_head(h, loading ? 503 : 400, err, NULL, NULL,
                      loading ? "Retry-After: 10\r\n" : NULL); /* (a load takes minutes: a client's retries spaced) */
    request_free(&rq);
    return;
  }
  if (rq.loop.has_assistant)
  {
    rq.loop.prompt_repeats = prompt_record(a, phash, n);
    if (rq.loop.prompt_repeats >= LOOP_PROMPT_REPEATS)
      rq.loop.stuck = true;
  }
  if (rq.loop.stuck)
  {
    engine_note_stuck(&a->engine);
    fprintf(stderr, "osmos-api: request %lld: loop stuck (turns=%u text=%u calls=%u unchanged=%u prompt=%u)\n", r->rid,
            rq.loop.turns_without_call, rq.loop.assistant_repeats, rq.loop.repeat_count, rq.loop.unchanged_repeats,
            rq.loop.prompt_repeats);
  }
  Answer s = {.fd = h->fd, .http = h, .keepalive_ms = a->keepalive_ms ? a->keepalive_ms : KEEPALIVE_MS, .stream = rq.stream, .model = a->model, .d = a->d, .created = (long long)time(NULL),
              .phase = rq.mode == CHAT_THINKING ? PHASE_REASONING : PHASE_CONTENT, .loop = &rq.loop,
              .sampled = rq.sampled, .seed = rq.seed,
              .boundary = a->d->header != NULL};
  snprintf(s.id, sizeof s.id, "chatcmpl-osmos-%s%lld", reply_boot_tag(), r->rid);
  char head[768];
  reply_loop_head(head, sizeof head, &s);
  if (rq.stream && !http_stream_open_h(h, head))
    s.gone = true;
  answer_chunk(&s, "{\"role\": \"assistant\", \"content\": \"\"}", NULL, "");
  size_t seen = 0;
  while (reply_more(a, r, &seen, &s) && !s.gone)
    if (rq.stream)
      answer_advance(&s);
  if (s.gone)
  {
    engine_stop(&a->engine, r);
    while (reply_more(a, r, &seen, &s)) /* its DONE (cancel) awaited: the run is the engine's until then */
      ;
    if (s.oom && !rq.stream)
      http_error(h, 500, "out of memory");
  }
  else if (!strcmp(r->finish, "error"))
  {
    if (strstr(r->err, "KV cache pool full"))
    {
      if (rq.stream)
        reply_fail_at(h, 503, true, r->err, NULL, NULL);
      else
        http_error_head(h, 503, r->err, NULL, NULL, "Retry-After: 5\r\n");
    }
    else if (strstr(r->err, "past the KV cache pool"))
    {
      if (rq.stream)
        reply_fail_at(h, 400, true, r->err, NULL, NULL);
      else
        http_error_code(h, 400, r->err, "messages", "context_length_exceeded");
    }
    else
      reply_fail(h, rq.stream, r->err, NULL, NULL);
  }
  else if (!strcmp(r->finish, "cancel")) /* cancelled with its client still here: the engine's QUIT (this server
                                            stopping) - a cut answer, never a "stop": a stream's error event,
                                            no [DONE]; a whole answer's 503, its retry for the next server */
    reply_fail_at(h, 503, rq.stream, "the server stopped before the answer's end (osmos-api shutting down)", NULL, NULL);
  else
  {
    if (rq.stream)
      answer_advance(&s);
    char perr[OSMOS_ERR] = "";
    bool parsed;
    Json *m = reply_message(&s, &rq, r->rid, &parsed, perr);
    if (m && !parsed && !strcmp(r->finish, "stop"))
    { /* the turn ended out of the format (a calls block, a special token's text, no </think>): an error, never its
         text as the answer. cut by max_tokens ("length"), its text goes as it is */
      const bool called = s.shape.p && memmem(s.shape.p, s.shape.n, a->d->calls_open, strlen(a->d->calls_open)) != NULL;
      snprintf(err, sizeof err, "the model's %s did not parse (%.200s)", called ? "tool call" : "answer", perr);
      reply_fail(h, rq.stream, err, &s.text, a->d->eos);
    }
    else if (!m)
      reply_fail(h, rq.stream, "out of memory", NULL, NULL); /* a stream's open: its error event, not a status line */
    else if (rq.stream)
    {
      if (!parsed)
        answer_flush(&s); /* cut by max_tokens: what was held, as the whole answer's content has it */
      reply_stream_end(&s, &rq, r, m, n);
    }
    else
      reply_whole(&s, r, m, n);
    json_free(m);
  }
  answer_free(&s);
  request_free(&rq);
  engine_release(&a->engine, r);
}
