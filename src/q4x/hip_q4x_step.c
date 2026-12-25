#include <stddef.h>
#include <string.h>

#include "osmos/mem/membrane.h"
#include "osmos/q4x/ple.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q8.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"
#include "osmos/err.h"
#include "osmos/mem/host_slots.h"

/* a step: the tokens' embedding into hc streams, their n-gram rows, the layers, the end mixer, the logits - every
   sequence's tokens at once through the weights, each sequence's own through its own (its runs: Q4xRun) */

bool q4x_pin_wait(Q4xForward *f) { return gpu_event_wait(f->pin_free, false); }

bool q4x_pin_sent(Q4xForward *f) { return hipEventRecord(f->pin_free, f->s0) == hipSuccess; }

/* the step's tokens' embedding into hc streams: tokens (an image row's the model's image token: its n-gram rows), the
   step's image rows (f->vspan, already in b.vrow) over theirs, its rotary tables (b.pin_mpos' first pos_rows) sent */
static bool embed(Q4xForward *f, const Q4xRun *r, uint32_t runs, const int32_t *tokens, uint32_t n, uint64_t pos_rows,
                  bool pin_waited)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  int32_t prev[Q4X_MAX_NGRAM];
  if (!pin_waited && !q4x_pin_wait(f)) /* b.pin_rows and b.pin_tok written below: their last copies done */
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
  bool ok = hipMemcpyAsync(b->tok, b->pin_tok, n * 4, hipMemcpyHostToDevice, f->s0) == hipSuccess &&
            (f->stream_ngram ||
             hipMemcpyAsync(b->ple_rows, b->pin_rows, (uint64_t)n * g->ple_heads * 4, hipMemcpyHostToDevice, f->s0) ==
                 hipSuccess) &&
            (!pos_rows || hipMemcpyAsync(b->mpos, b->pin_mpos, pos_rows * MROPE_AXES * 4, hipMemcpyHostToDevice,
                                         f->s0) == hipSuccess) &&
            q4x_pin_sent(f) && q4x_embed_rows(f, b->tok, n, b->x) &&
            osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_EMBED, -1, b->x, n, (uint32_t)D, f->s0);
  for (uint32_t k = 0; ok && k < f->n_vspan; k++) /* an image's rows in place of its tokens' embeddings */
    ok = hipMemcpyAsync(b->x + f->vspan[k].t * D, b->vrow + f->vspan[k].row * D, f->vspan[k].n * D * sizeof(float),
                        hipMemcpyDeviceToDevice, f->s0) == hipSuccess;
  return ok && q4x_streams(b->x, n, (uint32_t)g->hc, (uint32_t)g->n_embd, b->h, f->s0);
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
                                     f->s0) == hipSuccess;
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
    ok = q4x_inj_wait(f) && q4x_hc_combine(b->h, b->out, b->inj, n, hc, D, inv, f->s0), pending = false;
  bool attn_x16;
  if (g->recurrent[l])
  {
    const uint32_t vh = (uint32_t)g->ssm_v_heads, in = (uint32_t)g->ssm_inner;
    const uint32_t ch = 2u * (uint32_t)g->ssm_groups * (uint32_t)g->ssm_state + in;
    attn_x16 = q4x_mm_takes(f, L->qkv, ch, D, D, ch) || q4x_mm_takes(f, L->gate, in, D, D, in) ||
               q4x_mm_takes(f, L->alpha, vh, D, D, vh) || q4x_mm_takes(f, L->beta, vh, D, D, vh);
  }
  else
  {
    const uint32_t q = (uint32_t)g->n_heads * (uint32_t)g->head_dim;
    const uint32_t kv = (uint32_t)g->n_kv_heads * (uint32_t)g->head_dim;
    const uint32_t ixq = (uint32_t)g->ix_heads * Q4X_IX_DIM;
    attn_x16 = q4x_mm_takes(f, L->q, 2 * q, D, D, 2 * q) || q4x_mm_takes(f, L->k, kv, D, D, kv) ||
               q4x_mm_takes(f, L->v, kv, D, D, kv) || q4x_mm_takes(f, L->ix_k, Q4X_IX_DIM, D, D, Q4X_IX_DIM) ||
               q4x_mm_takes(f, L->ix_q, ixq, D, D, ixq);
  }
  const uint32_t sff = (uint32_t)g->ff_shexp, E = (uint32_t)g->n_experts;
  const bool ffn_x16 = q4x_mm_takes(f, L->sh_gate, sff, D, D, sff) || q4x_mm_takes(f, L->sh_up, sff, D, D, sff) ||
                       (n <= Q4X_SIDE_STEP && (q4x_mm_takes(f, L->router, E, D, D, E) || !f->w4a4_experts));
  return ok && (l != g->ple_layer || q4x_ple(f, r, runs, l, n)) &&
         q4x_mix(f, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, L->hc_attn_inject, n, pending, attn_x16) &&
         q4x_tap_mixed(f, l, k0, n) && (g->recurrent[l] ? q4x_deltanet(f, r, runs, l, slot, n) : q4x_attention(f, L, c, runs, n)) &&
         osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ATTN, l, b->out, n, D, f->s0) &&
         q4x_mix(f, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, L->hc_ffn_inject, n, true, ffn_x16) &&
         q4x_moe_shared(f, L, n);
}

/* tokens k0 .. k0 + m of the step as a step of their own: b's token rows from k0 (f->rows), and each run's part in
   it - its sequence at the part's first token (the rings' cur and the position moved on by the run's tokens before:
   a ring's slot for a run's token t is cur + 1 + t, q4x_ops.h - so a part reads the slot the part before wrote, as a
   step reads the step before's). *saved: b before, restored by sub_end */
void q4x_sub_rows_begin(Q4xForward *f, uint32_t k0, Q4xBuf *saved)
{
  *saved = f->b;
  for (uint32_t i = 0; i < f->n_rows; i++)
    *(uint8_t **)f->rows[i].p += (uint64_t)k0 * f->rows[i].row;
}

static uint32_t sub_begin(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t k0, uint32_t m, Q4xRun *sr,
                          Q4xBuf *saved)
{
  q4x_sub_rows_begin(f, k0, saved);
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

void q4x_sub_end(Q4xForward *f, const Q4xBuf *saved) { f->b = *saved; }

/* a layer at its visit (v's layer, its state slot); *pending: the layer before's MoE output not yet in b.h (in, then
   this layer's: out). a step past MM_MAX_TOKENS: its part a sub-batch of MM_MAX_TOKENS at a time - a 2K step's
   activations stay in the cache, the bigger step's would not - then its experts over the step whole (each expert's
   weights read once for all its tokens: more of them a read). the same bits as steps of MM_MAX_TOKENS */
bool q4x_layer_run(Q4xForward *f, const Q4xRun *r, uint32_t runs, const RecurVisit *v, uint32_t n, bool *pending,
                   char err[OSMOS_ERR])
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
  {
    f->sub_step = true;
    for (uint32_t k0 = 0; ok && k0 < n; k0 += MM_MAX_TOKENS)
    {
      const uint32_t m = n - k0 < MM_MAX_TOKENS ? n - k0 : MM_MAX_TOKENS;
      Q4xRun sr[Q4X_MAX_RUNS];
      Q4xBuf saved;
      const uint32_t sn = sub_begin(f, r, runs, k0, m, sr, &saved);
      ok = layer_part(f, sr, sn, l, slot, k0, m, *pending);
      q4x_sub_end(f, &saved);
    }
    f->sub_step = false;
  }
  ok = ok && q4x_moe(f, L, n, err) &&
       (!(f->ad.sites & OSMOS_ADAPTER_FFN_SHEXP) ? osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, b->out, n, D, f->s0)
                                                 : true);
  *pending = true;
  if (ok && (f->probe || f->tap)) /* the layer's residual whole for the probe / layer tap */
    ok = q4x_inj_wait(f) && q4x_hc_combine(b->h, b->out, b->inj, n, hc, D, inv, f->s0), *pending = false;
  if (ok && f->tap && !v->later && (ok = gpu_stream_drain(f->s0)))
    f->tap(f->tap_arg, l, b->h, n, hc, D);
  /* a MEAN tap: the layer's residual whole, its streams' mean (HC_MIXED's: q4x_tap_mixed, the layer after's) - at
     its last visit (a looped core's pass T - 1: RecurVisit.later) */
  for (uint32_t k = 0; ok && f->tap_feature == Q4X_DF_FEATURE_MEAN && k < f->n_taps; k++)
    if (f->tap_layer[k] == l && !v->later)
    {
      if (*pending)
        ok = q4x_inj_wait(f) && q4x_hc_combine(b->h, b->out, b->inj, n, hc, D, inv, f->s0), *pending = false;
      ok = ok && q4x_tap(b->h, n, hc, D, b->taps + (uint64_t)k * D, f->n_taps * D, f->s0);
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
      memcpy(s->step_tok, tok, n * sizeof *tok), s->mtp_seed_from = -1;
    if (f->mtp || f->df) /* the step's place: the head's seed reads its rows, the drafter's feed its taps */
      s->step_pos0 = s->pos, s->step_row0 = row0 + r[i].t0, s->step_n = n, s->step_t0 = r[i].t0, s->step_id = f->steps;
    const int keep = (int)(sizeof s->last / sizeof *s->last);
    const uint32_t take = n < (uint32_t)keep ? n : (uint32_t)keep; /* the latest first */
    if (take < (uint32_t)keep)
      memmove(s->last + take, s->last, (size_t)((uint32_t)keep - take) * sizeof *s->last);
    for (uint32_t t = 0; t < take; t++)
      s->last[t] = tok[n - 1 - t];
    s->n_last = n >= (uint32_t)(keep - s->n_last) ? keep : s->n_last + (int)n;
    s->pos += (int32_t)n;
    s->cur = (s->cur + n) % Q4X_SLOTS; /* the rings' latest: the step's last token's (q4x_ops.h) */
    s->back = s->back + n < Q4X_MAX_BACK ? s->back + n : Q4X_MAX_BACK;
    for (uint32_t d = 1; d < f->n_stages; d++)
      if (s->stage_seq[d])
        s->stage_seq[d]->pos = s->pos, s->stage_seq[d]->cur = s->cur, s->stage_seq[d]->back = s->back;
    s->broken = false;
  }
}

/* a run's first tokens whose logits its sequence reads none of: those before its prompt's end - 1 (q4x_seq_prompt) */
static uint32_t unwanted(const Q4xRun *r)
{
  const int64_t skip = (int64_t)r->s->prompt_end - 1 - r->s->pos;
  return skip <= 0 ? 0 : skip < (int64_t)r->n ? (uint32_t)skip : r->n;
}

/* coalesced contiguous kept spans (tokens not skipped before prompt_end - 1): returns total kept tokens */
static uint32_t kept_spans(const Q4xRun *r, uint32_t runs, uint32_t *sp_t, uint32_t *sp_k, uint32_t *out_ns)
{
  uint32_t ns = 0, total = 0;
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
  *out_ns = ns;
  return total;
}

/* the output head over the step's kept spans: every row in one call, or coalesced contiguous spans, or gathered into
   b.x / b.ga for a single weight read when spans are scattered (each row's logits land at row0 + t, untouched rows stay
   untouched, and every token's bits are its own) */
static bool head(Q4xForward *f, const uint32_t *sp_t, const uint32_t *sp_k, uint32_t ns, uint32_t total, uint32_t row0,
                 bool x16_ready)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t V = (uint32_t)g->n_vocab, D = (uint32_t)g->n_embd;
  if (!total)
    return true;
  const bool compact = f->logit_rows < f->max_tokens;
  if (ns == 1)
  {
    const uint64_t out_row = compact ? 0u : (uint64_t)(row0 + sp_t[0]);
    return q4x_mat(f, f->w->output, V, D, b->mixed + (uint64_t)sp_t[0] * D, D, sp_k[0], b->logits + out_row * V, V,
                   x16_ready);
  }
  if (compact)
  {
    uint32_t dst = 0;
    for (uint32_t s = 0; s < ns; s++)
    {
      if (hipMemcpyAsync(b->x + (uint64_t)dst * D, b->mixed + (uint64_t)sp_t[s] * D,
                         (uint64_t)sp_k[s] * D * sizeof(float), hipMemcpyDeviceToDevice, f->s0) != hipSuccess)
        return false;
      dst += sp_k[s];
    }
    return q4x_mat(f, f->w->output, V, D, b->x, D, total, b->logits, V, false);
  }
  const uint64_t ga_floats = (uint64_t)f->max_tokens * (uint64_t)g->n_used * (uint64_t)g->ff_exp;
  if ((uint64_t)total * V <= ga_floats)
  {
    uint32_t dst = 0;
    for (uint32_t s = 0; s < ns; s++)
    {
      if (hipMemcpyAsync(b->x + (uint64_t)dst * D, b->mixed + (uint64_t)sp_t[s] * D,
                         (uint64_t)sp_k[s] * D * sizeof(float), hipMemcpyDeviceToDevice, f->s0) != hipSuccess)
        return false;
      dst += sp_k[s];
    }
    if (!q4x_mat(f, f->w->output, V, D, b->x, D, total, b->ga, V, false))
      return false;
    dst = 0;
    for (uint32_t s = 0; s < ns; s++)
    {
      if (hipMemcpyAsync(b->logits + (uint64_t)(row0 + sp_t[s]) * V, b->ga + (uint64_t)dst * V,
                         (uint64_t)sp_k[s] * V * sizeof(float), hipMemcpyDeviceToDevice, f->s0) != hipSuccess)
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

/* end mixer over rows [k0, k0 + k), chunked to MM_MAX_TOKENS (matches b.xn/b.lo/b.gate part_n sizing) */
static bool end_mix_span(Q4xForward *f, uint32_t k0, uint32_t k, bool pending)
{
  const Q4xWeights *w = f->w;
  const Q4xGeometry *g = &w->geo;
  const bool out_x16 = q4x_mm_takes(f, w->output, (uint32_t)g->n_vocab, (uint32_t)g->n_embd, (uint32_t)g->n_embd,
                                    (uint32_t)g->n_vocab);
  if (!k0 && k <= MM_MAX_TOKENS)
    return q4x_mix(f, w->out_hc_norm, w->out_hc_down, w->out_hc_up, NULL, k, pending, out_x16);
  for (uint32_t off = 0; off < k; off += MM_MAX_TOKENS)
  {
    const uint32_t m = k - off < MM_MAX_TOKENS ? k - off : MM_MAX_TOKENS;
    Q4xBuf saved;
    q4x_sub_rows_begin(f, k0 + off, &saved);
    const bool ok = q4x_mix(f, w->out_hc_norm, w->out_hc_down, w->out_hc_up, NULL, m, pending, out_x16);
    q4x_sub_end(f, &saved);
    if (!ok)
      return false;
  }
  return true;
}

#ifdef OSMOS_HAS_CUDA_GRAPHS
static bool stage_body(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, int start_l, int end_l,
                       bool pending_in, bool with_tail, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const uint64_t hd = (uint64_t)hc * D;
  bool pending = pending_in;
  bool ok = true;
  for (int l = start_l; ok && l < end_l; l++)
  {
    const RecurVisit stock = {.layer = (int16_t)l, .slot = (int16_t)l, .core_step = -1};
    ok = q4x_layer_run(f, r, runs, &stock, n, &pending, err);
  }
  if (!ok)
    return false;
  if (with_tail)
  {
    const uint32_t sp_t[1] = {0u}, sp_k[1] = {n};
    return end_mix_span(f, 0, n, pending) &&
           (!f->mtp || hipMemcpyAsync(f->m.hid, f->b.h, (uint64_t)n * hd * sizeof(float), hipMemcpyDeviceToDevice,
                                      f->s0) == hipSuccess) &&
           head(f, sp_t, sp_k, 1, n, 0, n <= MM_MAX_TOKENS);
  }
  if (pending)
    ok = q4x_inj_wait(f) && q4x_hc_combine(f->b.h, f->b.out, f->b.inj, n, hc, D, 1.0f / (float)hc, f->s0);
  return ok;
}
#endif

bool q4x_graph_stage(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, int start_l, int end_l,
                     bool pending_in, bool with_tail, bool *ran, char err[OSMOS_ERR])
{
  *ran = false;
#ifndef OSMOS_HAS_CUDA_GRAPHS
  (void)f, (void)r, (void)runs, (void)n, (void)start_l, (void)end_l, (void)pending_in, (void)with_tail, (void)err;
  return true;
#else
  const Q4xGeometry *g = &f->w->geo;
  if (f->graphs_off || g_osmos_calib_tap || !f->dev_ctrl || !f->pin_ctrl || !f->exp_tab || f->probe || f->tap ||
      f->recur || f->vision || f->npu ||
      f->reading || start_l >= end_l || !runs || runs > Q4X_GRAPH_MAX_RUNS || !n || n > Q4X_GRAPH_MAX_TOK ||
      g->ssm_conv != 4 || g->head_dim != Q4X_HEAD_DIM || g->ssm_state != Q4X_SSM_STATE || g->ix_ratio < 2)
    return true;
  const uint32_t ratio = (uint32_t)g->ix_ratio, blocks = (uint32_t)g->ix_top_k / ratio;
  const uint64_t dense_lim = (uint64_t)blocks * ratio + ratio - 1u;
  uint32_t max_len = 0, max_nv_scored = 0, max_dense_end = 0;
  uint64_t score_used = 0;
  bool any_sparse = false;
  for (uint32_t i = 0; i < runs; i++)
  {
    if (r[i].n > max_len)
      max_len = r[i].n;
    const uint64_t end_pos = (uint64_t)r[i].s->pos + r[i].n;
    const uint32_t nv = (uint32_t)(end_pos / ratio);
    if (end_pos > dense_lim)
    {
      any_sparse = true;
      if (nv > max_nv_scored)
        max_nv_scored = nv;
      score_used += (uint64_t)r[i].n * nv;
    }
    else if ((uint32_t)end_pos > max_dense_end)
      max_dense_end = (uint32_t)end_pos;
  }
  if (!max_len || max_len > Q4X_GRAPH_MAX_LEN)
    return true;
  const uint64_t ix_scr = q4x_ix_scratch(f->max_ctx, ratio);
  if (any_sparse && score_used > ix_scr)
    return true;
  const uint32_t len_bucket = max_len == 1u ? 1u : (max_len <= 4u ? 4u : Q4X_GRAPH_MAX_LEN);
  uint32_t ix_nv_cap = 0u;
  bool ix_chunked = false;
  if (any_sparse)
  {
    ix_nv_cap = max_nv_scored <= 4096u ? ((max_nv_scored + 255u) & ~255u) : ((max_nv_scored + 1023u) & ~1023u);
    const uint64_t cw = (uint64_t)n * 32ull * (2ull * blocks + 1ull);
    if (n <= 16u && blocks > 0u && ix_nv_cap >= 128u * blocks && score_used + cw <= ix_scr)
      ix_chunked = true;
  }
  const uint32_t max_sparse_ch = (uint32_t)((dense_lim - 1ull) / 128ull + 1ull);
  uint32_t attn_chunks = max_sparse_ch;
  if (!any_sparse)
  {
    const uint32_t need_ch = (uint32_t)((max_dense_end - 1u) / 128u + 1u);
    attn_chunks = (need_ch + 3u) & ~3u;
    if (attn_chunks > max_sparse_ch)
      attn_chunks = max_sparse_ch;
  }
  if ((uint64_t)n * attn_chunks > 8192u)
    return true;
  Q4xGraphShape gs;
  memset(&gs, 0, sizeof gs);
  gs.runs = runs;
  gs.n = n;
  gs.max_len = len_bucket;
  gs.attn_chunks = attn_chunks;
  gs.ix_nv_cap = ix_nv_cap;
  gs.sparse = any_sparse ? 1u : 0u;
  gs.ix_chunked = ix_chunked ? 1u : 0u;
  gs.step_q8 = f->step_q8 ? 1u : 0u;
  gs.pending_in = pending_in ? 1u : 0u;
  int hit_idx = -1;
  for (uint32_t i = 0; i < f->n_graphs; i++)
    if (memcmp(&f->graphs[i].shape, &gs, sizeof gs) == 0)
    {
      hit_idx = (int)i;
      break;
    }
  if (hit_idx < 0)
  {
    const uint32_t need = len_bucket == 1u ? Q4X_GRAPH_WARM_DEC : Q4X_GRAPH_WARM_VER;
    uint32_t wi = f->n_graph_warm;
    for (uint32_t i = 0; i < f->n_graph_warm; i++)
      if (memcmp(&f->graph_warm[i].shape, &gs, sizeof gs) == 0)
      {
        wi = i;
        break;
      }
    uint32_t hits = 1u;
    if (wi < f->n_graph_warm)
    {
      hits = ++f->graph_warm[wi].hits;
      if (wi + 1u < f->n_graph_warm)
      {
        Q4xGraphWarm w = f->graph_warm[wi];
        memmove(&f->graph_warm[wi], &f->graph_warm[wi + 1u], (f->n_graph_warm - 1u - wi) * sizeof w);
        f->graph_warm[f->n_graph_warm - 1u] = w;
      }
    }
    else
    {
      if (f->n_graph_warm == Q4X_GRAPH_WARM_CAP)
      {
        memmove(&f->graph_warm[0], &f->graph_warm[1], (Q4X_GRAPH_WARM_CAP - 1u) * sizeof f->graph_warm[0]);
        f->n_graph_warm--;
      }
      f->graph_warm[f->n_graph_warm++] = (Q4xGraphWarm){gs, 1u};
    }
    if (hits < need)
      return true;
  }
  /* Drain any eager side-stream inject (e.g. from ple_layer) on s0 before entering graph capture/replay. */
  if (!q4x_inj_wait(f))
    return false;
  Q4xStepCtrl *pc = f->pin_ctrl;
  uint64_t soff = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    Q4xSeq *s = r[i].s;
    pc->pos0[i] = s->pos;
    pc->off[i] = r[i].t0;
    pc->len[i] = r[i].n;
    pc->cur[i] = s->cur;
    const uint32_t nv = (uint32_t)(((uint64_t)s->pos + r[i].n) / ratio);
    pc->nv_last[i] = nv;
    pc->score_off[i] = soff;
    if (nv > blocks)
      soff += (uint64_t)r[i].n * nv;
    pc->pages[i] = s->kv.d_pages;
    for (uint32_t t = 0; t < r[i].n; t++)
      pc->run_of[r[i].t0 + t] = i, pc->tok_in[r[i].t0 + t] = t;
  }
  for (int l = start_l; l < end_l; l++)
  {
    if (g->recurrent[l])
      for (uint32_t i = 0; i < runs; i++)
        pc->state[l][0][i] = r[i].s->conv[l], pc->state[l][1][i] = r[i].s->ssm[l];
    else
      for (uint32_t i = 0; i < runs; i++)
        pc->state[l][0][i] = r[i].s->ixr[l], pc->state[l][1][i] = NULL;
  }
  if (f->dev_ctrl != pc)
  {
    const size_t bytes = offsetof(Q4xStepCtrl, state) + (size_t)end_l * sizeof(pc->state[0]);
    if (hipMemcpyAsync(f->dev_ctrl, pc, bytes, hipMemcpyHostToDevice, f->s0) != hipSuccess)
      return false;
  }
  if (hit_idx >= 0)
  {
    const uint32_t i = (uint32_t)hit_idx;
    void *exec = f->graphs[i].exec;
    if (i + 1u < f->n_graphs)
    {
      Q4xGraphEntry hit = f->graphs[i];
      memmove(&f->graphs[i], &f->graphs[i + 1u], (f->n_graphs - 1u - i) * sizeof hit);
      f->graphs[f->n_graphs - 1u] = hit;
    }
    *ran = true;
    return hipGraphLaunch((hipGraphExec_t)exec, f->s0) == hipSuccess;
  }
  if (hipStreamBeginCapture(f->s0, hipStreamCaptureModeThreadLocal) == hipSuccess)
  {
    f->gs = &gs;
    const bool body_ok = stage_body(f, r, runs, n, start_l, end_l, pending_in, with_tail, err);
    f->gs = NULL;
    if (!body_ok)
    {
      hipStreamCaptureStatus st2 = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(f->s2, &st2) == hipSuccess && st2 != hipStreamCaptureStatusNone)
      {
        (void)hipEventRecord(f->e_out, f->s2);
        (void)hipStreamWaitEvent(f->s0, f->e_out, 0);
      }
    }
    hipGraph_t gr = NULL;
    const hipError_t eend = hipStreamEndCapture(f->s0, &gr);
    if (eend != hipSuccess)
    {
      hipStreamCaptureStatus st2 = hipStreamCaptureStatusNone, st0 = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(f->s2, &st2) == hipSuccess && st2 != hipStreamCaptureStatusNone)
      {
        (void)hipEventRecord(f->e_out, f->s2);
        (void)hipStreamWaitEvent(f->s0, f->e_out, 0);
      }
      if (hipStreamIsCapturing(f->s0, &st0) == hipSuccess && st0 != hipStreamCaptureStatusNone)
      {
        hipGraph_t gr2 = NULL;
        (void)hipStreamEndCapture(f->s0, &gr2);
        if (gr2)
          (void)hipGraphDestroy(gr2);
      }
    }
    hipGraphExec_t ge = NULL;
    if (body_ok && eend == hipSuccess && gr && osmos_graph_instantiate(&ge, gr) == hipSuccess)
    {
      if (f->n_graphs == Q4X_GRAPH_CAP)
      {
        (void)hipGraphExecDestroy((hipGraphExec_t)f->graphs[0].exec);
        memmove(&f->graphs[0], &f->graphs[1], (Q4X_GRAPH_CAP - 1u) * sizeof f->graphs[0]);
        f->n_graphs--;
      }
      f->graphs[f->n_graphs++] = (Q4xGraphEntry){gs, (void *)ge};
      (void)hipGraphDestroy(gr);
      *ran = true;
      return hipGraphLaunch(ge, f->s0) == hipSuccess;
    }
    if (gr)
      (void)hipGraphDestroy(gr);
  }
  /* Fail-closed: disable graphs on this stage and fall back to eager execution. */
  f->gs = NULL;
  f->inj_side = false;
  f->moe_side = false;
  f->sh_x16_ready = false;
  f->sh_w4_ready = false;
  f->st = f->s0;
  f->graphs_off = true;
  (void)hipGetLastError();
  osmos_clear(err);
  return true;
#endif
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
  osmos_clear(err);
  if (f)
    f->kv_full = false; /* (this step's refusal alone: a check failing first leaves no earlier one's) */
  if (!f || !seqs || !lens || !tokens || !runs || runs > Q4X_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or runs not 1 .. Q4X_MAX_RUNS");
  if (!q4x_overflow_settle_all(f, err)) /* (a reset the last step owes: refused with its cause while it fails) */
    return false;
  for (uint32_t i = 0; i < runs; i++)
    if (seqs[i] && seqs[i]->broken)
      return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another");
  const uint32_t n = runs_of(f, seqs, lens, runs, r);
  if (!n || (uint64_t)row0 + n > f->max_tokens)
    return osmos_fail(err, "a run of no tokens, a sequence twice, of another forward or past its context, or the rows "
                         "past the forward's max_tokens");
  uint32_t sp_t[Q4X_MAX_RUNS], sp_k[Q4X_MAX_RUNS], ns = 0;
  const uint32_t kept = kept_spans(r, runs, sp_t, sp_k, &ns);
  if (f->logit_rows < f->max_tokens && (row0 != 0 || kept > f->logit_rows))
    return osmos_fail(err, "a step's kept rows past the logits' (Q4xOptions' logit_rows)");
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
    if (!kv_pool_reserve_gpu(f->kv_pool, qpages, need_tok, runs, f->s0, &f->kv_full, err))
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
      const int32_t image = g->ple_image;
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
  if (f->logit_rows < f->max_tokens)
    memset(b->slot, 0xff, (size_t)f->max_tokens * sizeof *b->slot); /* compact logits overwritten: clear prior slots */
  else
    memset(b->slot + row0, 0xff, n * sizeof *b->slot); /* the step's rows: none kept until it is whole (-1) */
  const char *stage = "the image rows";
  bool ok = true;
  for (uint32_t k = 0; k < n_spans && ok; k++) /* (the caller's host rows: synced before this call returns) */
    ok = hipMemcpyAsync(b->vrow + (uint64_t)f->vspan[k].row * g->n_embd, spans[k].rows,
                        (uint64_t)spans[k].n * g->n_embd * sizeof(float), hipMemcpyHostToDevice, f->s0) == hipSuccess;
  if (ok)
    stage = "the embedding", ok = embed(f, r, runs, fed, n, pos_rows, f->vision);
  f->step_q8 = !f->no_int8 && q8_enabled();
  bool pending = false;
  /* the visits: the layers in order (the stock forward), or a looped adapter's schedule - the module around each */
  const RecurSchedule *sch = recur_schedule_of(f->recur);
  const int visits = f->n_stages > 1u ? f->layer_hi : (sch ? sch->n_visits : g->n_layers);
  const bool pipe_2gpu = f->n_stages == 2u && f->whole && f->stages[1] && f->stages[1]->whole &&
                         !host_slots_bytes(f->ex.slots) && !host_slots_bytes(f->stages[1]->ex.slots) && !f->probe && !f->tap &&
                         !f->recur && !f->npu && n >= Q4X_PIPE_MIN_TOK && f->pipe_ev[0] && f->stages[1]->pipe_ev[0];
  bool graphed = false;
  if (ok && pipe_2gpu)
  {
    stage = "a pipelined multi-GPU step";
    ok = q4x_mgpu_step_piped(f, r, runs, n, pos_rows, err);
  }
  else
  {
    const bool try_graph = !f->graphs_off && !g_osmos_calib_tap && f->dev_ctrl && f->exp_tab && !f->probe &&
                           !f->tap && !f->recur && !f->vision &&
                           !f->npu && !f->reading && n <= Q4X_GRAPH_MAX_TOK && runs <= Q4X_GRAPH_MAX_RUNS &&
                           g->ple_layer + 1 < visits && (f->n_stages > 1u || (kept == n && row0 == 0));
    const int eager_hi = try_graph ? g->ple_layer + 1 : visits;
    for (int i = 0; ok && i < eager_hi; i++)
    {
      const RecurVisit stock = {.layer = (int16_t)i, .slot = (int16_t)i, .core_step = -1};
      const RecurVisit *v = sch ? &sch->v[i] : &stock;
      stage = "a layer";
      ok = q4x_recur_in(f, v, n, &pending, err) && q4x_layer_run(f, r, runs, v, n, &pending, err) &&
           q4x_recur_out(f, v, n, &pending, err);
      if (ok)
        q4x_seen(f, "l_last", v->layer, b->h, n * hd);
    }
    if (ok && try_graph)
    {
      stage = "a layer";
      ok = q4x_graph_stage(f, r, runs, n, g->ple_layer + 1, visits, pending, f->n_stages == 1u, &graphed, err);
      if (ok && graphed && f->n_stages > 1u)
        pending = false;
    }
    if (ok && try_graph && !graphed)
    {
      for (int i = eager_hi; ok && i < visits; i++)
      {
        const RecurVisit stock = {.layer = (int16_t)i, .slot = (int16_t)i, .core_step = -1};
        const RecurVisit *v = sch ? &sch->v[i] : &stock;
        stage = "a layer";
        ok = q4x_recur_in(f, v, n, &pending, err) && q4x_layer_run(f, r, runs, v, n, &pending, err) &&
             q4x_recur_out(f, v, n, &pending, err);
        if (ok)
          q4x_seen(f, "l_last", v->layer, b->h, n * hd);
      }
    }
    if (ok && f->n_stages > 1u)
    {
      if (pending)
        stage = "the stage combine",
        ok = q4x_inj_wait(f) &&
             q4x_hc_combine(b->h, b->out, b->inj, n, (uint32_t)g->hc, (uint32_t)g->n_embd, 1.0f / (float)g->hc, f->s0),
        pending = false;
      if (ok)
        stage = "a multi-GPU stage", ok = q4x_mgpu_step(f, r, runs, n, pos_rows, err);
    }
  }
  const bool graphed_tail = graphed && f->n_stages == 1u;
  f->visit = NULL; /* (the MTP head's layer, after: no visit's) */
  const bool narrow_mix = !f->probe && kept < n;
  if (ok && !graphed_tail)
  {
    if (!narrow_mix)
    {
      stage = "the end mixer", ok = end_mix_span(f, 0, n, pending);
      /* the head's h: the residual the end mixer read, at the step's rows (each sequence's place: advance) */
      if (ok && f->mtp)
        stage = "the MTP head's rows",
        ok = hipMemcpyAsync(f->m.hid + (uint64_t)row0 * hd, b->h, (uint64_t)n * hd * sizeof(float),
                            hipMemcpyDeviceToDevice, f->s0) == hipSuccess;
      if (ok)
        q4x_seen(f, "result_norm", -1, b->mixed, (uint64_t)n * g->n_embd);
    }
    else
    {
      if (f->mtp)
      {
        if (pending)
          stage = "the end combine",
          ok = q4x_inj_wait(f) &&
               q4x_hc_combine(b->h, b->out, b->inj, n, (uint32_t)g->hc, (uint32_t)g->n_embd, 1.0f / (float)g->hc,
                              f->s0),
          pending = false;
        if (ok)
          stage = "the MTP head's rows",
          ok = hipMemcpyAsync(f->m.hid + (uint64_t)row0 * hd, b->h, (uint64_t)n * hd * sizeof(float),
                              hipMemcpyDeviceToDevice, f->s0) == hipSuccess;
      }
      if (ok)
      {
        stage = "the end mixer";
        if (!kept)
          ok = q4x_inj_wait(f);
        else
          for (uint32_t s = 0; ok && s < ns; s++)
            ok = end_mix_span(f, sp_t[s], sp_k[s], pending);
      }
    }
  }
  if (ok && !graphed_tail)
    stage = "the logits";
  const bool x16_head =
      !f->probe && ns == 1 && sp_k[0] <= MM_MAX_TOKENS && (narrow_mix || (sp_t[0] == 0 && sp_k[0] == n));
  const bool done = ok && (graphed_tail || head(f, sp_t, sp_k, ns, kept, row0, x16_head)) &&
                    gpu_stream_wait(f->wait_ev, f->s0, n <= Q4X_SIDE_STEP);
  if (done)
    f->st_busy = false;
  if (!done)
  {
    (void)q4x_drain_streams(f); /* drain all stages and side streams before releasing membrane holds */
    f->inj_side = false;
    f->moe_side = false;
    f->st = f->s0;
  }
  if (f->ex.mem)
    membrane_end(f->ex.mem); /* the step's holds ended (its experts' kernels done) */
  if (!done)
  {
    for (uint32_t i = 0; i < runs; i++)
    {
      kv_pool_trim(f->kv_pool, &r[i].s->kv, (uint64_t)r[i].s->pos);
      q4x_clamp_kv_synced(r[i].s);
    }
    q4x_overflow_reset_all(f);
    return (err && err[0]) ? false : osmos_fail(err, "a GPU call failed (%s)", stage);
  }
  if (!q4x_overflow_ok(f, err))
  {
    for (uint32_t i = 0; i < runs; i++)
    {
      kv_pool_trim(f->kv_pool, &r[i].s->kv, (uint64_t)r[i].s->pos);
      q4x_clamp_kv_synced(r[i].s);
    }
    return false;
  }
  if (f->logit_rows < f->max_tokens)
  {
    int32_t slot = 0;
    for (uint32_t i = 0; i < runs; i++)
    {
      const uint32_t u = unwanted(&r[i]);
      for (uint32_t t = u; t < r[i].n; t++)
        b->slot[r[i].t0 + t] = slot++;
    }
  }
  else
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

static bool q4x_kept_settle(void *ctx)
{
  Q4xForward *f = ctx;
  const bool ok = gpu_stream_wait(f->wait_ev, f->s0, true);
  if (ok)
    f->st_busy = false;
  return ok;
}

const float *q4x_logits(const Q4xForward *f) { return f ? f->b.logits : NULL; }
void q4x_kept_view(const Q4xForward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f) /* (the picks' scratch: b->tok is always max_tokens * 4 and free between steps) */
    *k = (KeptView){f->b.slot, f->max_tokens, f->b.logits, (uint32_t)f->w->geo.n_vocab, f->b.tok, f->b.top_part, f->s0,
                    f->b.pin_ids, q4x_kept_settle, (void *)f, NULL};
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
  osmos_clear(err);
  KeptView k;
  q4x_kept_view(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}
