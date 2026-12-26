/* Prompt rendering, tokenization, fast byte-diff prefix-cache mark, and FNV-1a prompt retry ring (prompt.h) */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/model/fnv.h"
#include "prompt.h"
#include "prompt_impl.h"

static Json *copy_json(const Json *j, bool *oom)
{
  if (!j)
    return NULL;
  size_t rem = SIZE_MAX;
  Json *c = json_clone_within(j, &rem, NULL);
  if (!c)
    *oom = true;
  return c;
}

typedef struct RenderedPrompt
{
  JsonBuf text, shape;
  size_t changed;
} RenderedPrompt;

static void rendered_free(RenderedPrompt *p)
{
  free(p->text.p), free(p->shape.p);
  memset(p, 0, sizeof *p);
}

static bool render_prompt(Api *a, const Request *rq, RenderedPrompt *out, bool *oom_out, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  char cerr[OSMOS_ERR] = "";
  if (!a->d->render(a->d, rq, &out->text, cerr))
  {
    if (oom_out && (out->text.oom || !strcmp(cerr, "out of memory")))
      *oom_out = true;
    return rendered_free(out), osmos_fail(err, "%s", cerr);
  }
  bool oom = out->text.oom, budget_fail = false;
  size_t rem = rq->tree_budget ? rq->tree_budget : API_TREE_MAX;
  if (!oom && (prompt_needs_defuse(rq->messages, a->tok, false, false) ||
               prompt_needs_defuse(rq->tools, a->tok, false, false) ||
               prompt_needs_defuse(rq->response_format, a->tok, false, false)))
  {
    Request sh = *rq;
    sh.messages = copy_json(rq->messages, &oom);
    sh.tools = copy_json(rq->tools, &oom);
    sh.response_format = copy_json(rq->response_format, &oom);
    sh.branch = rq->messages, sh.branch_tools = rq->tools, sh.branch_response_format = rq->response_format;
    if (sh.messages && !oom && !budget_fail)
      out->changed += prompt_defuse_json(sh.messages, a->tok, &rem, false, &oom, &budget_fail);
    if (sh.tools && !oom && !budget_fail)
      out->changed += prompt_defuse_json(sh.tools, a->tok, &rem, false, &oom, &budget_fail);
    if (sh.response_format && !oom && !budget_fail)
      out->changed += prompt_defuse_json(sh.response_format, a->tok, &rem, false, &oom, &budget_fail);
    if (!oom && !budget_fail && out->changed && !a->d->render(a->d, &sh, &out->shape, cerr))
    {
      if (out->shape.oom || !strcmp(cerr, "out of memory"))
        oom = true;
      else
        out->changed = 0, out->shape.oom = false, free(out->shape.p), out->shape.p = NULL, out->shape.n = (size_t)-1;
    }
    json_free(sh.messages), json_free(sh.tools), json_free(sh.response_format);
  }
  const bool is_oom = oom || (out->changed && out->shape.oom);
  const char *why = is_oom        ? "out of memory"
                    : budget_fail ? "tool_calls: a call's arguments: json: past its memory budget"
                    : out->shape.n == (size_t)-1 ? "the request's strings defused, its prompt refused"
                    : out->changed && out->shape.n != out->text.n
                        ? "the prompt's own special tokens could not be told from its strings' text"
                        : NULL;
  if (why)
  {
    if (oom_out)
      *oom_out = is_oom;
    return rendered_free(out), osmos_fail(err, "%s", why);
  }
  return true;
}

static int32_t *encode_slice(const Tokenizer *tok, const RenderedPrompt *p, size_t off, size_t max_byte,
                             size_t *sync_tok, size_t *sync_byte, size_t *n_out, bool *oom_out, char err[OSMOS_ERR])
{
  const size_t slen = p->text.n - off;
  int32_t *ids = malloc((slen + 1) * sizeof *ids);
  if (!ids)
  {
    if (oom_out)
      *oom_out = true;
    return osmos_fail(err, "out of memory"), NULL;
  }
  const char *tp = p->text.p ? p->text.p + off : "";
  const char *sp = p->changed ? p->shape.p + off : NULL;
  const int64_t k = tokenizer_encode_mark(tok, tp, sp, slen, true, ids, slen + 1, max_byte, sync_tok, sync_byte);
  if (k < 0 || (size_t)k > slen + 1)
    return free(ids), osmos_fail(err, "the prompt's own special tokens could not be told from its strings' text"), NULL;
  *n_out = (size_t)k;
  return ids;
}

static bool render_next_prompt(Api *a, const Request *rq, RenderedPrompt *nxt)
{
  if (!a->d->drops || !a->d->drops(rq) || !rq->messages || rq->messages->type != JSON_ARRAY)
    return false;
  const size_t mn = rq->messages->n;
  Json **items = malloc((mn + 1) * sizeof *items);
  if (!items)
    return false;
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
  nx.messages = &next, nx.branch = NULL, nx.branch_tools = NULL, nx.branch_response_format = NULL;
  char err[OSMOS_ERR] = "";
  const bool rok = render_prompt(a, &nx, nxt, NULL, err);
  free(items);
  return rok;
}

static size_t rendered_safe_end(const RenderedPrompt *cur, const RenderedPrompt *nxt)
{
  const size_t min_len = cur->text.n < nxt->text.n ? cur->text.n : nxt->text.n;
  const char *cs = cur->changed ? cur->shape.p : cur->text.p;
  const char *ns = nxt->changed ? nxt->shape.p : nxt->text.p;
  size_t div = 0;
  while (div < min_len && cur->text.p[div] == nxt->text.p[div] && cs[div] == ns[div])
    div++;
  return div > TOKENIZER_PIECE_MAX ? div - TOKENIZER_PIECE_MAX : 0;
}

static unsigned mark_from_sync(const Tokenizer *tok, const RenderedPrompt *nxt, const int32_t *ids, size_t n,
                               size_t sync_tok, size_t sync_byte)
{
  char err[OSMOS_ERR] = "";
  size_t tail_m = 0;
  int32_t *tail = encode_slice(tok, nxt, sync_byte, 0, NULL, NULL, &tail_m, NULL, err);
  if (!tail)
    return 0;
  size_t k = sync_tok;
  for (size_t j = 0; j < tail_m && k < n && tail[j] == ids[k]; j++)
    k++;
  free(tail);
  return k + 1 < n ? (unsigned)k : 0;
}

int32_t *prompt_build(Api *a, const Request *rq, size_t *n, unsigned *mark_out, bool *oom_out, char err[OSMOS_ERR])
{
  if (oom_out)
    *oom_out = false;
  if (mark_out)
    *mark_out = 0;
  RenderedPrompt cur, nxt = {0};
  if (!render_prompt(a, rq, &cur, oom_out, err))
    return NULL;
  const bool has_nxt = mark_out && render_next_prompt(a, rq, &nxt);
  const size_t safe_end = has_nxt ? rendered_safe_end(&cur, &nxt) : 0;
  size_t sync_tok = 0, sync_byte = 0;
  int32_t *ids = encode_slice(a->tok, &cur, 0, safe_end, has_nxt ? &sync_tok : NULL, has_nxt ? &sync_byte : NULL, n,
                              oom_out, err);
  if (ids && has_nxt)
    *mark_out = mark_from_sync(a->tok, &nxt, ids, *n, sync_tok, sync_byte);
  if (has_nxt)
    rendered_free(&nxt);
  rendered_free(&cur);
  return ids;
}

int32_t *prompt_ids(Api *a, const Request *rq, size_t *n, bool *oom_out, char err[OSMOS_ERR])
{
  return prompt_build(a, rq, n, NULL, oom_out, err);
}

unsigned prompt_next_mark(Api *a, const Request *rq, const int32_t *ids, size_t n)
{
  RenderedPrompt nxt;
  if (!render_next_prompt(a, rq, &nxt))
    return 0;
  const unsigned m = mark_from_sync(a->tok, &nxt, ids, n, 0, 0);
  rendered_free(&nxt);
  return m;
}

/* 64-bit FNV-1a over token IDs, image span hashes (A10), thinking budget, and sampling parameters */
uint64_t prompt_hash_ids(const int32_t *ids, size_t n, const Sampling *s, uint32_t think_budget, const GenImg *spans,
                         size_t n_spans)
{
  uint64_t h = fnv(ids, (uint64_t)(n * sizeof *ids), FNV_SEED);
  for (size_t i = 0; i < n_spans; i++)
    h = fnv_u64(spans[i].hash, fnv_u64(spans[i].at, h));
  if (think_budget)
    h = fnv_u64(think_budget, h);
  if (s->temperature > 0)
  {
    const double v[3] = {s->temperature, s->top_p, s->min_p};
    h = fnv(&s->seed, sizeof s->seed, fnv(&s->top_k, sizeof s->top_k, fnv(v, sizeof v, h)));
  }
  return h;
}

unsigned prompt_record(Api *a, uint64_t hash, size_t n)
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
