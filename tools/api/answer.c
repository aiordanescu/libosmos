/* Streamed answer state machine (answer.h): lazy COW s->shape, cached AnswerMarks + 256-bit lead-byte filter,
   bounded marks[], O(T) incremental scanning, and per-token length recording for zero-redecode reasoning_tokens */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "answer.h"
#include "api_util.h"
#include "osmos/text/chat_qwen.h"

static bool record_tok_len(Answer *s, uint16_t len)
{
  if (s->tok_n == s->tok_cap)
  {
    const size_t nc = s->tok_cap ? s->tok_cap * 2 : 256;
    uint16_t *p = realloc(s->tok_lens, nc * sizeof *p);
    if (!p)
      return false;
    s->tok_lens = p, s->tok_cap = nc;
  }
  s->tok_lens[s->tok_n++] = len;
  return true;
}

bool answer_take(Answer *s, const Tokenizer *t, int32_t id)
{
  char piece[TOKENIZER_PIECE_MAX];
  const int k = tokenizer_piece(t, id, true, piece);
  if (k <= 0)
    return true;
  if (!record_tok_len(s, (uint16_t)k))
    return false;
  const size_t was = s->text.n;
  json_put(&s->text, piece, (size_t)k);
  if (s->text.oom)
    return false;
  if (s->shape.p)
  {
    json_put(&s->shape, piece, (size_t)k);
    if (s->shape.oom)
      return false;
  }
  if (tokenizer_special(t, id))
  {
    s->run = s->text.n;
    return true;
  }
  const size_t from = was > s->run + TOKENIZER_PIECE_MAX - 1 ? was - (TOKENIZER_PIECE_MAX - 1) : s->run;
  if (s->shape.p)
    tokenizer_defuse(t, s->shape.p + from, s->shape.n - from);
  else if (tokenizer_has_special(t, s->text.p + from, s->text.n - from))
  {
    /* lazy copy-on-write: materialize s->shape only on the first forged special-token spelling */
    json_put(&s->shape, s->text.p, s->text.n);
    if (s->shape.oom)
      return false;
    tokenizer_defuse(t, s->shape.p + from, s->shape.n - from);
  }
  return true;
}

static bool ensure_chunk_head(Answer *s)
{
  if (s->chunk_head.n)
    return !s->chunk_head.oom;
  json_puts(&s->chunk_head, "data: {\"id\": \"");
  json_puts(&s->chunk_head, s->id);
  json_puts(&s->chunk_head, "\", \"object\": \"chat.completion.chunk\"");
  char t[64];
  snprintf(t, sizeof t, ", \"created\": %lld, \"model\": ", s->created);
  json_puts(&s->chunk_head, t);
  json_dump_string(&s->chunk_head, s->model, strlen(s->model));
  json_puts(&s->chunk_head, ", \"choices\": [{\"index\": 0, \"delta\": ");
  return !s->chunk_head.oom;
}

void answer_free(Answer *s)
{
  free(s->text.p), free(s->shape.p), free(s->chunk_head.p), free(s->scratch.p), free(s->tok_lens);
  s->text.p = s->shape.p = s->chunk_head.p = s->scratch.p = NULL;
  s->tok_lens = NULL, s->tok_n = s->tok_cap = 0;
}

static bool prepare_chunk(Answer *s)
{
  if (!ensure_chunk_head(s))
    return s->gone = s->oom = true, false;
  s->scratch.n = 0;
  s->scratch.oom = false;
  json_put(&s->scratch, s->chunk_head.p, s->chunk_head.n);
  return true;
}

static bool emit_scratch(Answer *s)
{
  if (s->scratch.oom)
    return s->gone = s->oom = true, false;
  if (http_stream_raw(s->fd, s->scratch.p, s->scratch.n))
    s->wrote_any = true;
  else
    s->gone = true;
  return !s->gone;
}

static bool build_chunk(Answer *s, const char *delta, const char *finish, const char *extra)
{
  if (!prepare_chunk(s))
    return false;
  json_puts(&s->scratch, delta);
  json_puts(&s->scratch, ", \"logprobs\": null, \"finish_reason\": ");
  if (finish)
    json_dump_string(&s->scratch, finish, strlen(finish));
  else
    json_puts(&s->scratch, "null");
  json_puts(&s->scratch, "}]");
  if (s->include_usage)
    json_puts(&s->scratch, ", \"usage\": null");
  json_puts(&s->scratch, extra), json_puts(&s->scratch, "}\n\n");
  if (s->scratch.oom)
    return s->gone = s->oom = true, false;
  return true;
}

bool answer_open_stream(Answer *s, const char *head)
{
  if (s->gone || !s->stream)
    return !s->gone;
  if (!build_chunk(s, "{\"role\": \"assistant\", \"content\": \"\"}", NULL, ""))
    return false;
  if (http_stream_open_raw_h(s->http, head, s->scratch.p, s->scratch.n))
    s->opened = s->wrote_any = true;
  else
    s->gone = true;
  return !s->gone;
}

bool answer_chunk(Answer *s, const char *delta, const char *finish, const char *extra)
{
  if (s->gone || !s->stream)
    return !s->gone;
  return build_chunk(s, delta, finish, extra) && emit_scratch(s);
}

bool answer_usage_chunk(Answer *s, const char *extra)
{
  if (s->gone || !s->stream)
    return !s->gone;
  s->scratch.n = 0;
  s->scratch.oom = false;
  json_puts(&s->scratch, "data: {\"id\": \"");
  json_puts(&s->scratch, s->id);
  json_puts(&s->scratch, "\", \"object\": \"chat.completion.chunk\"");
  char t[64];
  snprintf(t, sizeof t, ", \"created\": %lld, \"model\": ", s->created);
  json_puts(&s->scratch, t);
  json_dump_string(&s->scratch, s->model, strlen(s->model));
  json_puts(&s->scratch, ", \"choices\": []");
  json_puts(&s->scratch, extra);
  json_puts(&s->scratch, "}\n\n");
  return emit_scratch(s);
}

static void delta(Answer *s, const char *p, size_t n)
{
  if (!n)
    return;
  s->begun = true;
  if (s->gone || !s->stream)
    return;
  if (s->on_delta)
  {
    s->on_delta(s, s->phase, p, n);
    return;
  }
  if (!prepare_chunk(s))
    return;
  json_puts(&s->scratch, s->phase == PHASE_REASONING ? "{\"reasoning_content\": " : "{\"content\": ");
  json_dump_string(&s->scratch, p, n);
  json_puts(&s->scratch, "}, \"logprobs\": null, \"finish_reason\": null}]");
  if (s->include_usage)
    json_puts(&s->scratch, ", \"usage\": null");
  json_puts(&s->scratch, "}\n\n");
  (void)emit_scratch(s);
}

static void ensure_marks(Answer *s)
{
  AnswerMarks *mc = &s->mc;
  if (mc->ready && mc->built_for == s->phase)
    return;
  memset(mc, 0, sizeof *mc);
  const char *own = s->phase == PHASE_REASONING ? s->d->think_end : s->d->block_end ? s->d->block_end : s->d->calls_open;
  mc->marks[0] = own, mc->mlen[0] = strlen(own);
  mc->marks[1] = s->d->eos, mc->mlen[1] = strlen(s->d->eos);
  mc->nm = 2;
  mc->max_mlen = mc->mlen[0] > mc->mlen[1] ? mc->mlen[0] : mc->mlen[1];
  if (s->d->eos2 && s->d->eos2[0] && strcmp(s->d->eos2, mc->marks[0]) && strcmp(s->d->eos2, mc->marks[1]))
  {
    mc->marks[mc->nm] = s->d->eos2, mc->mlen[mc->nm] = strlen(s->d->eos2);
    if (mc->mlen[mc->nm] > mc->max_mlen)
      mc->max_mlen = mc->mlen[mc->nm];
    mc->nm++;
  }
  mc->refused_from = mc->nm;
  for (int k = 0; s->d->refused && s->d->refused[k] && mc->nm < mc->refused_from + DIALECT_REFUSED_MAX; k++)
  {
    bool dup = false;
    for (int j = 0; !dup && j < mc->refused_from; j++)
      dup = strcmp(s->d->refused[k], mc->marks[j]) == 0;
    if (!dup)
    {
      mc->marks[mc->nm] = s->d->refused[k], mc->mlen[mc->nm] = strlen(mc->marks[mc->nm]);
      if (mc->mlen[mc->nm] > mc->max_mlen)
        mc->max_mlen = mc->mlen[mc->nm];
      mc->nm++;
    }
  }
  int lead = -2;
  for (int m = 0; m < mc->nm; m++)
  {
    if (!mc->mlen[m])
      continue;
    const unsigned char b = (unsigned char)mc->marks[m][0];
    mc->lead_bits[b >> 6] |= 1ull << (b & 63);
    lead = lead == -2 ? (int)b : (lead == (int)b ? lead : -1);
  }
  mc->single_lead = lead >= 0 ? lead : -1;
  mc->built_for = s->phase;
  mc->ready = true;
}

static size_t held_suffix(const char *p, size_t n, const AnswerMarks *mc)
{
  size_t keep = 0;
  if (mc->max_mlen > 1 && n)
  {
    const size_t start = n > mc->max_mlen - 1 ? n - (mc->max_mlen - 1) : 0;
    for (size_t pos = start; pos < n && !keep; pos++)
    {
      const unsigned char c = (unsigned char)p[pos];
      if (!(mc->lead_bits[c >> 6] & (1ull << (c & 63))))
        continue;
      const size_t rem = n - pos;
      for (int m = 0; m < mc->nm; m++)
        if (mc->mlen[m] > rem && (unsigned char)mc->marks[m][0] == c && !memcmp(p + pos, mc->marks[m], rem))
        {
          keep = rem;
          break;
        }
    }
  }
  size_t j = n;
  while (j && n - j < 3 && ((unsigned char)p[j - 1] & 0xC0) == 0x80)
    j--;
  if (j)
  {
    const unsigned char lead = (unsigned char)p[j - 1];
    const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (n - (j - 1) < need && n - (j - 1) > keep)
      keep = n - (j - 1);
  }
  return keep;
}

void answer_advance(Answer *s)
{
  if (!s->text.p || s->sent >= s->text.n)
    return;
  const char *shp = answer_shape_ptr(s);
  while (s->phase != PHASE_DONE)
  {
    if (s->sent >= s->text.n)
      return;
    if (s->d->header && s->boundary)
    {
      DialectField field;
      const long h = s->d->header(shp + s->sent, s->text.n - s->sent, &field);
      if (h < 0)
        return;
      if (field == DIALECT_DONE)
      {
        s->cut = s->phase, s->phase = PHASE_DONE;
        return;
      }
      const Phase next = field == DIALECT_REASONING ? PHASE_REASONING : PHASE_CONTENT;
      s->begun = s->begun && next == s->phase, s->phase = next, s->sent += (size_t)h, s->scanned = s->sent,
      s->boundary = false;
      continue;
    }
    if (s->d->trims && !s->begun)
    {
      s->sent += qchat_space_lead(shp + s->sent, s->text.n - s->sent);
      if (s->scanned < s->sent)
        s->scanned = s->sent;
    }
    const char *p = shp + s->sent, *said = s->text.p + s->sent;
    const size_t n = s->text.n - s->sent;
    if (!n)
      return;
    ensure_marks(s);
    const AnswerMarks *mc = &s->mc;
    /* only search the newly arrived tail plus (max_mlen - 1) overlap so held runs stay O(T), not O(T^2) */
    const size_t prev_scanned = s->scanned > s->sent ? s->scanned : s->sent;
    const size_t scan_off =
        prev_scanned > s->sent + mc->max_mlen - 1 ? prev_scanned - (mc->max_mlen - 1) - s->sent : 0;
    const char *at = NULL;
    int which = 0;
    const bool maybe = mc->single_lead < 0 || memchr(p + scan_off, mc->single_lead, n - scan_off) != NULL;
    if (maybe)
    {
      for (int m = 0; m < mc->nm; m++)
      {
        const char *q = memmem(p + scan_off, n - scan_off, mc->marks[m], mc->mlen[m]);
        if (q && (!at || q < at))
          at = q, which = m;
      }
    }
    if (!at)
    {
      const size_t keep = held_suffix(p, n, mc);
      size_t out = n - keep;
      if (s->d->trims && out > 0)
      {
        /* fast O(delta) check when previous held buffer was already all trailing whitespace and new bytes are too */
        const size_t prev_rel = prev_scanned - s->sent;
        if (prev_rel > 0 && s->held_ws && prev_rel <= out && api_all_ascii_ws(p + prev_rel, out - prev_rel))
          out = 0;
        else
          out -= qchat_space_trail(p, out);
      }
      delta(s, said, out);
      s->sent += out;
      s->scanned = s->text.n;
      s->held_ws = api_all_ascii_ws(p + n - keep, keep); /* (the rest held is trailing whitespace) */
      return;
    }
    size_t e = (size_t)(at - p);
    if (which >= mc->refused_from)
      e -= held_suffix(p, e, mc);
    if (s->d->trims)
      e -= qchat_space_trail(p, e);
    delta(s, said, e);
    if (which == 0 && s->d->header && s->d->block_end)
      s->sent += (size_t)(at - p) + mc->mlen[0], s->scanned = s->sent, s->boundary = true;
    else if (which == 0 && s->phase == PHASE_REASONING)
      s->phase = PHASE_CONTENT, s->begun = false, s->sent += (size_t)(at - p) + mc->mlen[0], s->scanned = s->sent;
    else
      s->cut = s->phase, s->phase = PHASE_DONE, s->sent += e, s->scanned = s->sent;
  }
}

void answer_flush(Answer *s)
{
  if (!s->text.p || s->sent >= s->text.n)
    return;
  const char *shp = answer_shape_ptr(s);
  size_t n = api_strip_eos2(shp, s->text.n, s->d->eos, s->d->eos2);
  if (n <= s->sent)
    return;
  n -= s->sent;
  if (s->phase == PHASE_DONE)
    s->phase = s->cut;
  if (s->d->header && s->d->block_end)
  {
    const size_t end_n = strlen(s->d->block_end), limit = s->sent + n;
    while (s->sent < limit)
    {
      if (s->boundary)
      {
        DialectField field;
        const long h = s->d->header(shp + s->sent, limit - s->sent, &field);
        if (h <= 0 || (field != DIALECT_REASONING && field != DIALECT_CONTENT))
          break;
        s->phase = field == DIALECT_REASONING ? PHASE_REASONING : PHASE_CONTENT;
        s->sent += (size_t)h, s->boundary = false;
      }
      const char *e = memmem(shp + s->sent, limit - s->sent, s->d->block_end, end_n);
      const size_t r = e ? (size_t)(e - (shp + s->sent)) : limit - s->sent;
      delta(s, s->text.p + s->sent, r);
      s->sent += r + (e ? end_n : 0);
      if (e)
        s->boundary = true;
    }
    return;
  }
  if (s->d->header && s->boundary)
  {
    DialectField field;
    long h = s->d->header(shp + s->sent, n, &field);
    if (h < 0) /* the cut's last bytes only begin a header ("[", "[THI"): text, as the non-stream parse reads them */
      h = 0, field = DIALECT_CONTENT;
    if (field == DIALECT_DONE)
      return;
    s->phase = field == DIALECT_REASONING ? PHASE_REASONING : PHASE_CONTENT;
    s->sent += (size_t)h, n -= (size_t)h, s->boundary = false;
  }
  if (s->phase == PHASE_REASONING)
  {
    const char *end = memmem(shp + s->sent, n, s->d->think_end, strlen(s->d->think_end));
    const size_t r = end ? (size_t)(end - (shp + s->sent)) : n;
    const size_t trail = end && s->d->trims ? qchat_space_trail(shp + s->sent, r) : 0;
    delta(s, s->text.p + s->sent, r - trail);
    s->phase = PHASE_CONTENT, s->sent += r, n -= r;
    const size_t skip = end ? strlen(s->d->think_end) : 0;
    s->sent += skip, n -= skip;
    if (end && s->d->trims)
    {
      const size_t lead = qchat_space_lead(shp + s->sent, n);
      s->sent += lead, n -= lead;
    }
  }
  if (s->d->loose && s->d->calls_open && s->d->calls_open[0] && n)
  {
    const char *at_call = memmem(shp + s->sent, n, s->d->calls_open, strlen(s->d->calls_open));
    if (at_call)
    {
      n = (size_t)(at_call - (shp + s->sent));
      if (s->d->trims)
        n -= qchat_space_trail(shp + s->sent, n);
    }
  }
  delta(s, s->text.p + s->sent, n);
  s->sent += n;
}
