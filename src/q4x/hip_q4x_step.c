#include <string.h>

#include "osmos/mem/membrane.h"
#include "osmos/q4x/ple.h"
#include "osmos/gpu/mm.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"
#include "osmos/err.h"

/* a step: the tokens' embedding into hc streams, their n-gram rows, the layers, the end mixer, the logits - every
   sequence's tokens at once through the weights, each sequence's own through its own (its runs: Q4xRun) */

bool q4x_pin_wait(Q4xForward *f) { return gpu_event_wait(f->pin_free, false); }

bool q4x_pin_sent(Q4xForward *f) { return hipEventRecord(f->pin_free, NULL) == hipSuccess; }

/* the step's tokens' embedding into hc streams: tokens (an image row's the model's image token: its n-gram rows), the
   step's image rows (f->vspan, already in b.vrow) over theirs, its rotary tables (b.pin_mpos' first pos_rows) sent */
static bool embed(Q4xForward *f, const Q4xRun *r, uint32_t runs, const int32_t *tokens, uint32_t n, uint64_t pos_rows)
{
  const Q4xGeometry *g = &f->w->geo;
  const GgufTensor *e = f->w->embed;
  Q4xBuf *b = &f->b;
  int32_t prev[Q4X_MAX_NGRAM];
  if (!q4x_pin_wait(f)) /* b.pin_rows and b.pin_tok written below: their last copies done */
    return false;
  for (uint32_t i = 0; i < runs; i++)
    for (uint32_t t = 0; t < r[i].n; t++) /* a token's predecessors: its run's before it, then the sequence's last */
    {
      const Q4xSeq *s = r[i].s;
      const int32_t *tok = tokens + r[i].t0;
      int np = 0;
      for (int k = 1; k < g->ple_ngram; k++)
      {
        const int64_t at = (int64_t)t - k;
        if (at >= 0)
          prev[np++] = tok[at];
        else if (-at - 1 < s->n_last)
          prev[np++] = s->last[-at - 1];
      }
      q4x_ple_rows(g, tok[t], prev, np, &b->pin_rows[(uint64_t)(r[i].t0 + t) * g->ple_heads]);
    }
  memcpy(b->pin_tok, tokens, n * sizeof *tokens);
  if (f->stream_ngram && !q4x_ple_issue(f, n)) /* the rows read while the GPU embeds and runs the layers before */
    return false;
  const uint64_t D = (uint64_t)g->n_embd;
  bool ok = hipMemcpyAsync(b->tok, b->pin_tok, n * 4, hipMemcpyHostToDevice, NULL) == hipSuccess &&
            (f->stream_ngram ||
             hipMemcpyAsync(b->ple_rows, b->pin_rows, (uint64_t)n * g->ple_heads * 4, hipMemcpyHostToDevice, NULL) ==
                 hipSuccess) &&
            (!pos_rows || hipMemcpyAsync(b->mpos, b->pin_mpos, pos_rows * MROPE_AXES * 4, hipMemcpyHostToDevice,
                                         NULL) == hipSuccess) &&
            q4x_pin_sent(f) &&
            q4x_rows(e->type, q4x_dev(f, e), e->bytes / e->dims[1], (uint32_t)e->dims[0], b->tok, n, b->x, NULL);
  for (uint32_t k = 0; ok && k < f->n_vspan; k++) /* an image's rows in place of its tokens' embeddings */
    ok = hipMemcpyAsync(b->x + f->vspan[k].t * D, b->vrow + f->vspan[k].row * D, f->vspan[k].n * D * sizeof(float),
                        hipMemcpyDeviceToDevice, NULL) == hipSuccess;
  return ok && q4x_streams(b->x, n, (uint32_t)g->hc, (uint32_t)g->n_embd, b->h, NULL);
}

/* the hc-mixed taps (sglang's qwen4_exp.py _prepare_attn_stage captures layer id + 1's hyper-connection mix, gufo's
   target_feature hc_mixed the same): b.mixed's rows as the attention reads them - the hc_attn norm's streams, gated,
   their mean - one strided copy into the tap's column of b.taps ([token][n_taps][n_embd], the step's rows: b.taps is
   no sub-batch's view, so the rows from k0) - beside a looped core on the layer's last visit alone (f->visit->later
   false: a core layer's pass T - 1). probe "hc_mixed": the rows at every visit (the copy's on the last), the tests'
   reference */
bool q4x_tap_mixed(Q4xForward *f, int l, uint32_t k0, uint32_t n)
{
  if (f->tap_feature != Q4X_DF_FEATURE_HC_MIXED)
    return true;
  const uint64_t D = (uint64_t)f->w->geo.n_embd, T = (uint64_t)f->n_taps * D;
  const bool keep = !f->visit || !f->visit->later;
  bool ok = true;
  for (uint32_t k = 0; ok && k < f->n_taps; k++)
    if (f->tap_layer[k] + 1 == l)
    {
      ok = !keep || hipMemcpy2DAsync(f->b.taps + (uint64_t)k0 * T + k * D, T * sizeof(float), f->b.mixed,
                                     D * sizeof(float), D * sizeof(float), n, hipMemcpyDeviceToDevice,
                                     NULL) == hipSuccess;
      if (ok)
        q4x_seen(f, "hc_mixed", l, f->b.mixed, n * D);
    }
  return ok;
}

/* a layer's part before its routed experts, over n tokens (b's rows from 0, the runs' t0 from 0; the step's from k0):
   the n-gram layer, the mixer (an HC_MIXED tap's rows kept: q4x_tap_mixed), the DeltaNet or the attention (its state
   slot's: the layer's own, or a looped core's pass's), the FFN's mixer into b.mixed, the shared expert. pending: the
   layer before's MoE output not yet in b.h - combined in the mixer's norm launch, or alone where the residual is read
   first (the n-gram layer, a probe) */
static bool layer_part(Q4xForward *f, const Q4xRun *r, uint32_t runs, int l, int slot, uint32_t k0, uint32_t n,
                       bool pending)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xLayer *L = &f->w->layer[l];
  Q4xBuf *b = &f->b;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const float inv = 1.0f / (float)hc; /* the inject's scale (llama.cpp's 1 / hc before the sigmoid) */
  Q4xCache c[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++)
    c[i] = (Q4xCache){f->kc_pool[slot], f->vc_pool[slot], f->ixk_pool[slot], r[i].s->ixr[slot], r[i].s->kv.d_pages,
                      r[i].s->pos, r[i].t0, r[i].n, r[i].mpos};
  bool ok = true;
  if (pending && (l == g->ple_layer || f->probe))
    ok = q4x_inj_wait(f) && q4x_hc_combine(b->h, b->out, b->inj, n, hc, D, inv, NULL), pending = false;
  return ok && (l != g->ple_layer || q4x_ple(f, r, runs, l, n)) &&
         q4x_mix(f, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, L->hc_attn_inject, n, pending) &&
         q4x_tap_mixed(f, l, k0, n) && (g->recurrent[l] ? q4x_deltanet(f, r, runs, l, slot, n) : q4x_attention(f, L, c, runs, n)) &&
         q4x_mix(f, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, L->hc_ffn_inject, n, true) &&
         q4x_moe_shared(f, L, n);
}

/* tokens k0 .. k0 + m of the step as a step of their own: b's token rows from k0 (f->rows), and each run's part in
   it - its sequence at the part's first token (the rings' cur and the position moved on by the run's tokens before:
   a ring's slot for a run's token t is cur + 1 + t, q4x_ops.h - so a part reads the slot the part before wrote, as a
   step reads the step before's). *saved: b before, restored by sub_end */
static uint32_t sub_begin(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t k0, uint32_t m, Q4xRun *sr,
                          Q4xBuf *saved)
{
  *saved = f->b;
  for (uint32_t i = 0; i < f->n_rows; i++)
    *(uint8_t **)f->rows[i].p += (uint64_t)k0 * f->rows[i].row;
  uint32_t n = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    const uint32_t a = r[i].t0 > k0 ? r[i].t0 : k0, e = r[i].t0 + r[i].n < k0 + m ? r[i].t0 + r[i].n : k0 + m;
    if (a >= e)
      continue;
    const uint32_t o = a - r[i].t0; /* the run's tokens before the part */
    Q4xSeq *s = &f->sub_seq[n];
    *s = *r[i].s;
    s->pos += (int32_t)o, s->cur = (s->cur + o) % Q4X_SLOTS;
    sr[n++] = (Q4xRun){s, a - k0, e - a, r[i].mpos ? r[i].mpos + (uint64_t)o * MROPE_AXES : NULL};
  }
  return n;
}

static void sub_end(Q4xForward *f, const Q4xBuf *saved) { f->b = *saved; }

/* a layer at its visit (v's layer, its state slot); *pending: the layer before's MoE output not yet in b.h (in, then
   this layer's: out). a step past MM_MAX_TOKENS: its part a sub-batch of MM_MAX_TOKENS at a time - a 2K step's
   activations stay in the cache, the bigger step's would not - then its experts over the step whole (each expert's
   weights read once for all its tokens: more of them a read). the same bits as steps of MM_MAX_TOKENS */
static bool layer(Q4xForward *f, const Q4xRun *r, uint32_t runs, const RecurVisit *v, uint32_t n, bool *pending)
{
  const int l = v->layer, slot = v->slot;
  f->visit = f->recur ? v : NULL; /* (its LoRAs: q4x_lora's) */
  const Q4xGeometry *g = &f->w->geo;
  const Q4xLayer *L = &f->w->layer[l];
  Q4xBuf *b = &f->b;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const float inv = 1.0f / (float)hc;
  bool ok = true;
  if (n <= MM_MAX_TOKENS)
    ok = layer_part(f, r, runs, l, slot, 0, n, *pending);
  else
    for (uint32_t k0 = 0; ok && k0 < n; k0 += MM_MAX_TOKENS)
    {
      const uint32_t m = n - k0 < MM_MAX_TOKENS ? n - k0 : MM_MAX_TOKENS;
      Q4xRun sr[Q4X_MAX_RUNS];
      Q4xBuf saved;
      const uint32_t sn = sub_begin(f, r, runs, k0, m, sr, &saved);
      ok = layer_part(f, sr, sn, l, slot, k0, m, *pending);
      sub_end(f, &saved);
    }
  ok = ok && q4x_moe(f, L, n);
  *pending = true;
  if (ok && f->probe) /* the layer's residual whole for the probe (l_last) */
    ok = q4x_inj_wait(f) && q4x_hc_combine(b->h, b->out, b->inj, n, hc, D, inv, NULL), *pending = false;
  /* a MEAN tap: the layer's residual whole, its streams' mean (HC_MIXED's: q4x_tap_mixed, the layer after's) - at
     its last visit (a looped core's pass T - 1: RecurVisit.later) */
  for (uint32_t k = 0; ok && f->tap_feature == Q4X_DF_FEATURE_MEAN && k < f->n_taps; k++)
    if (f->tap_layer[k] == l && !v->later)
    {
      if (*pending)
        ok = q4x_inj_wait(f) && q4x_hc_combine(b->h, b->out, b->inj, n, hc, D, inv, NULL), *pending = false;
      ok = ok && q4x_tap(b->h, n, hc, D, b->taps + (uint64_t)k * D, f->n_taps * D, NULL);
    }
  return ok;
}

/* the step's runs from seqs and lens (each sequence once, of this forward, within its context): their tokens' count,
   0 when refused */
static uint32_t runs_of(const Q4xForward *f, Q4xSeq *const *seqs, const uint32_t *lens, uint32_t runs, Q4xRun *r)
{
  uint32_t n = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    if (!seqs[i] || seqs[i]->f != f || !lens[i] || (uint64_t)seqs[i]->pos + lens[i] > f->max_ctx)
      return 0;
    for (uint32_t j = 0; j < i; j++)
      if (seqs[j] == seqs[i])
        return 0;
    r[i] = (Q4xRun){seqs[i], n, lens[i], NULL};
    n += lens[i];
  }
  return n;
}

/* a step's sequences after it: their last tokens, positions (cells and rotary: tab[i] the run's, NULL text's) and
   rings' latest; with a head, the step's place and table */
static void advance(Q4xForward *f, const Q4xRun *r, uint32_t runs, const int32_t *tokens, uint32_t row0,
                    MropePos *const *tab)
{
  for (uint32_t i = 0; i < runs; i++)
  {
    Q4xSeq *s = r[i].s;
    const int32_t *tok = tokens + r[i].t0;
    const uint32_t n = r[i].n;
    if (tab && tab[i])
      mrope_keep(&s->mring, s->pos, tab[i], n);
    else /* text's: each cell at itself */
      for (uint32_t t = n > MROPE_RING ? n - MROPE_RING : 0; t < n; t++)
        for (int a = 0; a < MROPE_AXES; a++)
          s->mring.at[(uint32_t)(s->pos + (int32_t)t) % MROPE_RING][a] = s->pos + (int32_t)t;
    s->step_mpos = r[i].mpos;
    if (f->mtp)
      memcpy(s->step_tok, tok, n * sizeof *tok);
    if (f->mtp || f->df) /* the step's place: the head's seed reads its rows, the drafter's feed its taps */
      s->step_pos0 = s->pos, s->step_row0 = row0 + r[i].t0, s->step_n = n, s->step_t0 = r[i].t0, s->step_id = f->steps;
    const int keep = (int)(sizeof s->last / sizeof *s->last);
    for (uint32_t t = 0; t < n; t++) /* the latest first */
    {
      memmove(s->last + 1, s->last, (size_t)(keep - 1) * sizeof *s->last);
      s->last[0] = tok[t], s->n_last += s->n_last < keep;
    }
    s->pos += (int32_t)n;
    s->cur = (s->cur + n) % Q4X_SLOTS; /* the rings' latest: the step's last token's (q4x_ops.h) */
    s->back = s->back + n < Q4X_MAX_BACK ? s->back + n : Q4X_MAX_BACK;
    s->broken = false;
  }
}

/* a run's first tokens whose logits its sequence reads none of: those before its prompt's end - 1 (q4x_seq_prompt) */
static uint32_t unwanted(const Q4xRun *r)
{
  const int64_t skip = (int64_t)r->s->prompt_end - 1 - r->s->pos;
  return skip <= 0 ? 0 : skip < (int64_t)r->n ? (uint32_t)skip : r->n;
}

/* the output head over the step's mixed rows: every row in one call, or - when some runs skip tokens before their
   prompt's end - coalesced contiguous spans, or gathered into b.x / b.ga for a single weight read when spans are
   scattered (each row's logits land at row0 + t, untouched rows stay untouched, and every token's bits are its own) */
static bool head(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, uint32_t row0)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t V = (uint32_t)g->n_vocab, D = (uint32_t)g->n_embd;
  uint32_t sp_t[Q4X_MAX_RUNS], sp_k[Q4X_MAX_RUNS], ns = 0, total = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    const uint32_t u = unwanted(&r[i]), t = r[i].t0 + u, k = r[i].n - u;
    if (!k)
      continue;
    if (ns && sp_t[ns - 1] + sp_k[ns - 1] == t)
      sp_k[ns - 1] += k;
    else
      sp_t[ns] = t, sp_k[ns] = k, ns++;
    total += k;
  }
  if (!total)
    return true;
  if (ns == 1)
  {
    const bool all = sp_t[0] == 0 && sp_k[0] == n;
    return q4x_mat(f, f->w->output, V, D, b->mixed + (uint64_t)sp_t[0] * D, D, sp_k[0],
                   b->logits + (uint64_t)(row0 + sp_t[0]) * V, V, all && n <= MM_MAX_TOKENS);
  }
  const uint64_t ga_floats = (uint64_t)f->max_tokens * (uint64_t)g->n_used * (uint64_t)g->ff_exp;
  if ((uint64_t)total * V <= ga_floats)
  {
    uint32_t dst = 0;
    for (uint32_t s = 0; s < ns; s++)
    {
      if (hipMemcpyAsync(b->x + (uint64_t)dst * D, b->mixed + (uint64_t)sp_t[s] * D,
                         (uint64_t)sp_k[s] * D * sizeof(float), hipMemcpyDeviceToDevice, NULL) != hipSuccess)
        return false;
      dst += sp_k[s];
    }
    if (!q4x_mat(f, f->w->output, V, D, b->x, D, total, b->ga, V, false))
      return false;
    dst = 0;
    for (uint32_t s = 0; s < ns; s++)
    {
      if (hipMemcpyAsync(b->logits + (uint64_t)(row0 + sp_t[s]) * V, b->ga + (uint64_t)dst * V,
                         (uint64_t)sp_k[s] * V * sizeof(float), hipMemcpyDeviceToDevice, NULL) != hipSuccess)
        return false;
      dst += sp_k[s];
    }
    return true;
  }
  for (uint32_t s = 0; s < ns; s++)
    if (!q4x_mat(f, f->w->output, V, D, b->mixed + (uint64_t)sp_t[s] * D, D, sp_k[s],
                 b->logits + (uint64_t)(row0 + sp_t[s]) * V, V, false))
      return false;
  return true;
}

/* the runs' rotary tables (a vision build's, b.pin_mpos): each run's cells from its first pooled block's first member,
   tab[i] its own cells' (its first token's row), r[i].mpos the device's - NULL for a run whose cells are each at
   themselves (text's: no table, the bits as ever). *rows the table's rows to send (0: none); why refused, or NULL */
static const char *tables(Q4xForward *f, Q4xRun *r, uint32_t runs, const Q4xSpan *sp, uint32_t k, MropePos **tab,
                          uint64_t *rows)
{
  const uint32_t ratio = f->w->geo.ix_ratio > 0 ? (uint32_t)f->w->geo.ix_ratio : 1;
  MropePos *pin = (MropePos *)f->b.pin_mpos;
  uint64_t at = 0;
  uint32_t s = 0;
  *rows = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    MropeSpan *ms = f->mspan; /* (a run's spans: within its tokens, so max_tokens of them at most) */
    uint32_t m = 0;
    for (; s < k && sp[s].t < r[i].t0 + r[i].n; s++, m++)
    {
      if (sp[s].t < r[i].t0 || sp[s].n > r[i].t0 + r[i].n - sp[s].t)
        return "an image span past its run";
      ms[m] = (MropeSpan){sp[s].t - r[i].t0, sp[s].n, sp[s].from, sp[s].grid};
    }
    const int32_t pos = r[i].s->pos;
    const uint32_t back = (uint32_t)pos % ratio;
    const char *why = mrope_run(&r[i].s->mring, pos, back, r[i].n, ms, m, pin + at);
    if (why)
      return why;
    tab[i] = pin + at + back;
    r[i].mpos = mrope_plain(pin + at, pos - (int32_t)back, back + r[i].n) ? NULL : f->b.mpos + (at + back) * MROPE_AXES;
    at += back + r[i].n;
    *rows = r[i].mpos ? at : *rows;
  }
  return s < k ? "an image span past the step's runs" : NULL;
}

bool q4x_step(Q4xForward *f, Q4xSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
              uint32_t row0, char err[OSMOS_ERR])
{
  return q4x_step_spans(f, seqs, lens, runs, tokens, row0, NULL, 0, err);
}

bool q4x_step_spans(Q4xForward *f, Q4xSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                    uint32_t row0, const Q4xSpan *spans, uint32_t n_spans, char err[OSMOS_ERR])
{
  Q4xRun r[Q4X_MAX_RUNS];
  if (!f || !seqs || !lens || !tokens || !runs || runs > Q4X_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or runs not 1 .. Q4X_MAX_RUNS");
  f->kv_full = false; /* (this step's refusal alone: a check failing first leaves no earlier one's) */
  if (!overflow_settle(&f->ovf, err)) /* (a reset the last step owes: refused with its cause while it fails) */
    return false;
  for (uint32_t i = 0; i < runs; i++)
    if (seqs[i] && seqs[i]->broken)
      return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another");
  const uint32_t n = runs_of(f, seqs, lens, runs, r);
  if (!n || (uint64_t)row0 + n > f->max_tokens)
    return osmos_fail(err, "a run of no tokens, a sequence twice, of another forward or past its context, or the rows "
                         "past the forward's max_tokens");
  for (uint32_t i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
  if (n_spans && (!f->vision || !spans))
    return osmos_fail(err, "a step with image rows: the forward made without vision (Q4xOptions' vision)");
  for (uint32_t k = 0; k < n_spans; k++)
    if (!spans[k].rows || !spans[k].n || spans[k].t >= n || spans[k].n > n - spans[k].t ||
        (k && spans[k].t < spans[k - 1].t + spans[k - 1].n))
      return osmos_fail(err, "an image span without rows, empty, past the step or out of order");
  MropePos *tab[Q4X_MAX_RUNS] = {0};
  uint64_t pos_rows = 0;
  if (f->vision)
  {
    const char *why = q4x_pin_wait(f) ? tables(f, r, runs, spans, n_spans, tab, &pos_rows)
                                      : "a GPU call failed (the rotary tables' pinned copy)";
    if (why)
      return osmos_fail(err, "%s", why);
  }
  {
    KvSeqPages *qpages[Q4X_MAX_RUNS];
    uint64_t need_tok[Q4X_MAX_RUNS];
    for (uint32_t i = 0; i < runs; i++)
      qpages[i] = &r[i].s->kv, need_tok[i] = (uint64_t)r[i].s->pos + r[i].n;
    if (!kv_pool_reserve_gpu(f->kv_pool, qpages, need_tok, runs, NULL, &f->kv_full, err))
      return false; /* non-breaking refusal: every sequence untouched and healthy */
  }
  f->steps++;
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint64_t hd = (uint64_t)g->hc * g->n_embd;
  const int32_t *fed = tokens; /* the step's tokens as its n-gram layer and head read them: an image row's the image token */
  if (f->vision)
  {
    f->n_vspan = 0;
    if (n_spans)
    {
      memcpy(f->vtok, tokens, n * sizeof *tokens), fed = f->vtok;
      const int32_t image = g->ple_image ? g->ple_image : g->ple_eos;
      uint32_t row = 0;
      for (uint32_t k = 0; k < n_spans; k++, f->n_vspan++)
      {
        for (uint32_t t = 0; t < spans[k].n; t++)
          f->vtok[spans[k].t + t] = image;
        f->vspan[k] = (Q4xVspan){spans[k].t, spans[k].n, row};
        row += spans[k].n;
      }
    }
  }
  for (uint32_t i = 0; i < runs; i++) /* from here a failure leaves the rings part written: advance clears it */
    r[i].s->broken = true;
  memset(b->slot + row0, 0xff, n * sizeof *b->slot); /* the step's rows: none kept until it is whole (-1) */
  const char *stage = "the image rows";
  bool ok = true;
  for (uint32_t k = 0; k < n_spans && ok; k++) /* (the caller's host rows: copied before this call returns) */
    ok = hipMemcpy(b->vrow + (uint64_t)f->vspan[k].row * g->n_embd, spans[k].rows,
                   (uint64_t)spans[k].n * g->n_embd * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
  if (ok)
    stage = "the embedding", ok = embed(f, r, runs, fed, n, pos_rows);
  bool pending = false;
  /* the visits: the layers in order (the stock forward), or a looped adapter's schedule - the module around each */
  const RecurSchedule *sch = recur_schedule_of(f->recur);
  const int visits = sch ? sch->n_visits : g->n_layers;
  for (int i = 0; ok && i < visits; i++)
  {
    const RecurVisit stock = {.layer = (int16_t)i, .slot = (int16_t)i, .core_step = -1};
    const RecurVisit *v = sch ? &sch->v[i] : &stock;
    stage = "a layer";
    ok = q4x_recur_in(f, v, n, &pending, err) && layer(f, r, runs, v, n, &pending) &&
         q4x_recur_out(f, v, n, &pending, err);
    if (ok)
      q4x_seen(f, "l_last", v->layer, b->h, n * hd);
  }
  f->visit = NULL; /* (the MTP head's layer, after: no visit's) */
  const Q4xWeights *w = f->w;
  if (ok)
    stage = "the end mixer", ok = q4x_mix(f, w->out_hc_norm, w->out_hc_down, w->out_hc_up, NULL, n, pending);
  /* the head's h: the residual the end mixer read, at the step's rows (each sequence's place: advance) */
  if (ok && f->mtp)
    stage = "the MTP head's rows",
    ok = hipMemcpyAsync(f->m.hid + (uint64_t)row0 * hd, b->h, (uint64_t)n * hd * sizeof(float), hipMemcpyDeviceToDevice,
                        NULL) == hipSuccess;
  if (ok)
    q4x_seen(f, "result_norm", -1, b->mixed, (uint64_t)n * g->n_embd), stage = "the logits";
  const bool done = ok && head(f, r, runs, n, row0) && q4x_overflow_read(f) &&
                    gpu_stream_wait(f->wait_ev, NULL, n <= Q4X_SIDE_STEP);
  if (!done)
  {
    (void)hipDeviceSynchronize(); /* drain any side-stream work before releasing membrane holds */
    f->inj_side = false;
    f->moe_side = false;
    f->st = NULL;
  }
  if (f->mem)
    membrane_end(f->mem); /* the step's holds ended (its experts' kernels done) */
  if (!done)
  {
    for (uint32_t i = 0; i < runs; i++)
      kv_pool_trim(f->kv_pool, &r[i].s->kv, (uint64_t)r[i].s->pos);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->ovf, rerr);
    return osmos_fail(err, "a GPU call failed (%s)", stage);
  }
  if (!q4x_overflow_ok(f, err))
  {
    for (uint32_t i = 0; i < runs; i++)
      kv_pool_trim(f->kv_pool, &r[i].s->kv, (uint64_t)r[i].s->pos);
    return false;
  }
  for (uint32_t i = 0; i < runs; i++)
    for (uint32_t t = 0; t < r[i].n; t++)
      b->slot[row0 + r[i].t0 + t] = t >= unwanted(&r[i]) ? (int32_t)(row0 + r[i].t0 + t) : -1;
  advance(f, r, runs, fed, row0, f->vision ? tab : NULL);
  return true;
}

bool q4x_batch(Q4xForward *f, Q4xSeq *s, const int32_t *tokens, uint32_t n, uint32_t row0, char err[OSMOS_ERR])
{
  return q4x_step(f, &s, &n, 1, tokens, row0, err);
}

const float *q4x_logits(const Q4xForward *f) { return f ? f->b.logits : NULL; }
void q4x_kept_view(const Q4xForward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f) /* (the picks' scratch: b->tok is always max_tokens * 4 and free between steps) */
    *k = (KeptView){f->b.slot, f->max_tokens, f->b.logits, (uint32_t)f->w->geo.n_vocab, f->b.tok, f->b.top_part, NULL,
                    NULL, NULL, NULL};
}

bool q4x_kept(const Q4xForward *f, uint32_t row)
{
  KeptView k;
  q4x_kept_view(f, &k);
  return kept_row(&k, row) != NULL;
}

bool q4x_seq_prompt(Q4xSeq *s, uint32_t end)
{
  if (!s || end > s->f->max_ctx)
    return false;
  s->prompt_end = (int32_t)end;
  return true;
}
const float *q4x_taps(const Q4xForward *f) { return f && f->n_taps ? f->b.taps : NULL; }

bool q4x_greedy(Q4xForward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  KeptView k;
  q4x_kept_view(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}
