#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "lane.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/err.h"
#include "ds4_draft_impl.h"

Seq *seq_create(Forward *f, char err[OSMOS_ERR])
{
  Seq *s = f ? calloc(1, sizeof *s) : NULL;
  if (!s)
    return osmos_fail(err, "no forward, or out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger;
  const Geometry *g = f->g;
  const uint64_t F = sizeof(float), hd = (uint64_t)g->head_dim;
  /* the drafter's rings made with it, whole (a drafter's seed fills them, a state's load reads them) */
  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, kv_pages_for(f->max_ctx, KV_PAGE_TOKENS)) &&
            fwd_alloc(&s->bufs, &s->dring, (uint64_t)DRAFTER_BLOCKS * g->window * kv_row_bytes(KV_FP8, (uint32_t)hd));
  for (int l = 0; ok && l < f->n_rings; l++) /* (the loop's passes' rings past the layers': no compressor of theirs) */
  {
    /* the window's keys and compressor pending rows (compressed KV & indexer keys live in f->ckv_pool / f->ik_pool) */
    ok = fwd_alloc(&s->bufs, &s->ring[l], f->slots * kv_row_bytes(KV_FP8, (uint32_t)hd));
    if (ok && l < f->n_layers && g->kv_source[l] && g->compress[l] >= 2)
    {
      const uint64_t pend = FWD_PEND_ROWS(f->step, g->compress[l]);
      ok = fwd_alloc(&s->bufs, &s->pend_kvc[l], pend * hd * F) && fwd_alloc(&s->bufs, &s->pend_sc[l], pend * hd * F);
    }
  }
  if (!ok)
  {
    seq_destroy(s);
    return osmos_fail(err, "a GPU allocation refused"), NULL;
  }
  return s;
}

void seq_destroy(Seq *s)
{
  if (!s)
    return;
  if (s->f)
    kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  gpu_bufs_free(&s->bufs); /* every GPU buffer it made: from its record */
  free(s);
}

static const float *fv(const Forward *f, const GgufTensor *t) { return (const float *)fwd_dev(f, t); }

/* a layer up to its experts' input: Engram, the attention's mixes, the attention, its hc_post, the FFN's mixes - into
   the sub-batch's xf (its rows of the step's), mid, f_post, f_comb */
static bool layer_in(Forward *f, int l, const float *pre, int *nth, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t hc = g->hc, D = g->n_embd, n = f->n;
  const int p = f->at;
  /* a drafter's tap: the layer's last FWD_MAX_BATCH rows (f->taps' room), whichever sub-batches hold them - a seed
     reads a sequence's last window of positions, which a short last sub-batch alone does not hold. this sub-batch's
     rows from j0, at their place past the cut */
  if (f->taps && f->tapped[l])
  {
    const uint32_t r0 = f->sub[f->cur].xrow, cut = f->tap_rows > FWD_MAX_BATCH ? f->tap_rows - FWD_MAX_BATCH : 0;
    const uint32_t j0 = cut > r0 ? cut - r0 : 0;
    if (j0 < n)
    {
      const uint32_t at = r0 + j0 - cut, m = n - j0;
      if (!ops_hc_mean(b->h + (uint64_t)j0 * hc * D, hc, D, m,
                       f->taps + ((uint64_t)at * f->n_tap + f->tap_of[l]) * D, (uint32_t)f->n_tap * D, NULL))
        return osmos_fail(err, "a GPU call failed (the drafter's tap)");
      f->tap_n = at + m;
      memcpy(f->tap_pos + at, f->pin->pos + j0, m * sizeof *f->tap_pos);
      memcpy(f->tap_bs + at, f->bs + j0, m * sizeof *f->tap_bs);
    }
  }
  double pt = f->pf.on ? fwd_now() : 0;
  if (g->engram[l] && !fwd_engram(f, l, (*nth)++, err))
    return false;
  (void)fwd_part(f, 1, &pt);
  fwd_probe(f, "h_in", l, p, b->h, n * hc * D, false);
  /* the mixes and the norm one launch (ops_hc_mix_pre_rms); a probe may stand the oracle's in for x: its x16 the
     attention's own then. the mixes' sums written already when the last layer's end did (layer_out) */
  const bool done = f->hcp_next;
  f->hcp_next = false;
  bool ok = (done || ops_hc_dot(fv(f, L->hc_attn_fn), b->h, hc, D, n, b->hcp, NULL)) &&
            ops_hc_mix_pre_rms(b->hcp, fv(f, L->hc_attn_scale), fv(f, L->hc_attn_base), hc, D, g->rms_eps, g->hc_eps,
                               g->sinkhorn_iters, n, b->a_pre, b->a_post, b->a_comb, b->h, pre, fv(f, L->attn_norm),
                               b->x, f->probe ? NULL : b->x16, f->probe ? NULL : b->overflow, NULL, NULL, NULL);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the attention's mixes)");
  (void)fwd_part(f, 2, &pt);
  fwd_probe(f, "a_pre", l, p, b->a_pre, n * hc, false);
  fwd_probe(f, "a_post", l, p, b->a_post, n * hc, false);
  fwd_probe(f, "a_comb", l, p, b->a_comb, n * hc * hc, false);
  fwd_probe(f, "attn_x", l, p, b->x, n * D, false);
  if (!fwd_attention(f, l, err))
    return false;
  (void)fwd_part(f, 3, &pt);
  /* the FFN's input's x16 beside it for the shared expert (shared(): its rows the step's when one sub-batch is all of
     them; not with a probe, which may stand the oracle's in) */
  f->xf_x16 = f->n_sub == 1 && !f->probe;
  /* and, a lane's small step over int8 experts: its int8 too (the lane's q8_round of xf, in this launch) */
  f->xf_q8 = f->xf_x16 && fwd_small(f, n * (uint32_t)g->n_used) && D % LANE_Q8_VALUES == 0 && fwd_lane_q8(f, l);
  ok = ops_hc_post_dot(b->y, b->h, b->a_post, b->a_comb, hc, D, n, b->mid, fv(f, L->hc_ffn_fn), b->hcp, NULL) &&
       ops_hc_mix_pre_rms(b->hcp, fv(f, L->hc_ffn_scale), fv(f, L->hc_ffn_base), hc, D, g->rms_eps, g->hc_eps,
                          g->sinkhorn_iters, n, b->f_pre, b->f_post, b->f_comb, b->mid, b->a_pre, fv(f, L->ffn_norm),
                          b->xf, f->xf_x16 ? b->x16 : NULL, f->xf_x16 ? b->overflow : NULL,
                          f->xf_q8 ? f->lane_xq : NULL, f->xf_q8 ? f->lane_xqd : NULL, NULL);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the FFN's mixes)");
  (void)fwd_part(f, 4, &pt);
  fwd_probe(f, "h_mid", l, p, b->mid, n * hc * D, false);
  fwd_probe(f, "f_pre", l, p, b->f_pre, n * hc, false);
  fwd_probe(f, "f_post", l, p, b->f_post, n * hc, false);
  fwd_probe(f, "f_comb", l, p, b->f_comb, n * hc * hc, false);
  fwd_probe(f, "ffn_x", l, p, b->xf, n * D, false);
  return true;
}

/* the layer's end, the experts' output (its rows of the step's moe) back into the streams - and with them the next
   visit's attention mixes' sums (ops_hc_post_dot: its layer_in's ops_hc_dot, one launch fewer) when nothing comes
   between: one sub-batch (b.hcp is the Forward's), no probe (it may stand h in), no Engram next (it changes h), not
   the decoder's compaction (it changes the tokens), not the loop's core's end (its entry or LoopCD changes h) */
static bool layer_out_(Forward *f, int l, char *err);
static bool layer_out(Forward *f, int l, char *err)
{
  double pt = f->pf.on ? fwd_now() : 0;
  const bool ok = layer_out_(f, l, err);
  (void)fwd_part(f, 6, &pt);
  return ok;
}
static bool layer_out_(Forward *f, int l, char *err)
{
  Scratch *b = &f->b;
  const uint32_t hc = f->g->hc, D = f->g->n_embd, n = f->n;
  f->hcp_next = f->n_sub == 1 && !f->probe && f->next < f->n_layers && !f->g->engram[f->next] && l != f->dec &&
                !fwd_loop_edge(f, l);
  const bool ok = f->hcp_next ? ops_hc_post_dot(b->moe, b->mid, b->f_post, b->f_comb, hc, D, n, b->h,
                                                fv(f, f->w->layer[f->next].hc_attn_fn), b->hcp, NULL)
                              : ops_hc_post(b->moe, b->mid, b->f_post, b->f_comb, hc, D, n, b->h, NULL);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the FFN's hc_post)");
  fwd_probe(f, "h_out", l, f->at, b->h, n * hc * D, false);
  return true;
}

/* a layer's routed and shared experts for every sub-batch at once (their xf rows one after another, xrow on): each
   expert read and decoded once for the layer's every token - a token's rows the same bits as alone (mm's) */
static bool layer_experts(Forward *f, int l, uint32_t rows, char *err)
{
  if (!rows)
    return true;
  f->n = rows, f->at = f->sub[0].at, f->b.xf = f->xf0, f->b.moe = f->moe0;
  double pt = f->pf.on ? fwd_now() : 0;
  const bool ok = fwd_moe(f, l, err);
  (void)fwd_part(f, 5, &pt);
  return ok;
}

/* sub-batch k's state into the Forward (and its Scratch), to run its next layer; and back */
static void enter(Forward *f, uint32_t k)
{
  const Sub *s = &f->sub[k];
  Scratch *b = &f->b;
  f->cur = k;
  b->h = s->h, b->f_pre = s->f_pre, b->pos = s->pos, b->sel = s->sel, b->n_sel = s->n_sel, b->oa_cnt = s->oa_cnt;
  b->keep = s->keep, b->back = s->back, f->pin = s->pin, f->rows = s->rows, b->cand = s->cand;
  f->n = s->n, f->n_all = s->n_all, f->n_keep = s->n_keep, f->at = s->at;
  const uint64_t B = f->step, hc = f->g->hc, D = f->g->n_embd;
  b->mid = f->mid0 + k * B * hc * D, b->f_post = f->f_post0 + k * B * hc, b->f_comb = f->f_comb0 + k * B * hc * hc;
  b->xf = f->xf0 + (uint64_t)s->xrow * D, b->moe = f->moe0 + (uint64_t)s->xrow * D;
  memcpy(f->bs, s->bs, s->n_all * sizeof *f->bs);
  memcpy(f->row, s->row, s->n_all * sizeof *f->row);
  memcpy(f->want, s->want, s->n_all * sizeof *f->want);
}

static void leave(Forward *f, uint32_t k)
{
  Sub *s = &f->sub[k];
  s->n = f->n, s->n_all = f->n_all, s->n_keep = f->n_keep, s->at = f->at;
  memcpy(s->bs, f->bs, f->n_all * sizeof *f->bs);
  memcpy(s->row, f->row, f->n_all * sizeof *f->row);
  memcpy(s->want, f->want, f->n_all * sizeof *f->want);
}

/* the batch's tokens checked and placed: each at its sequence's next free position (a sequence's tokens in the
   batch's order), its last tokens for Engram's hash updated, its rows hashed - token i to sub-batch i / FWD_MAX_BATCH.
   nothing of a sequence changes before every token has passed */
static bool place(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, bool *placed, char *err)
{
  const Geometry *g = f->g;
  const int ng = engram_ngram(f->hash);
  for (uint32_t i = 0; i < n; i++)
  {
    if (!seqs[i] || seqs[i]->f != f)
      return osmos_fail(err, "a token of no sequence, or another forward's");
    if (tokens[i] < 0 || tokens[i] >= g->n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
    seqs[i]->staged = 0;
  }
  for (uint32_t i = 0; i < n; i++)
    if ((uint32_t)(seqs[i]->pos + seqs[i]->staged++) >= f->max_ctx)
      return osmos_fail(err, "a sequence past max_ctx");
  { /* atomic page reservation before *placed = true: pool-full refusal leaves every sequence untouched */
    KvSeqPages *sp_buf[64], **sp = sp_buf;
    uint64_t need_buf[64], *need = need_buf;
    uint32_t n_uniq = 0;
    for (uint32_t i = 0; i < n; i++)
      if (seqs[i]->staged > 0)
        n_uniq++, seqs[i]->staged = -seqs[i]->staged;
    if (n_uniq > 64)
    {
      sp = malloc((size_t)n_uniq * sizeof *sp);
      need = malloc((size_t)n_uniq * sizeof *need);
      if (!sp || !need)
      {
        free(sp), free(need);
        for (uint32_t i = 0; i < n; i++)
          seqs[i]->staged = 0;
        return osmos_fail(err, "out of memory");
      }
    }
    uint32_t u = 0;
    for (uint32_t i = 0; i < n; i++)
      if (seqs[i]->staged < 0)
      {
        sp[u] = &seqs[i]->kv;
        need[u] = (uint64_t)seqs[i]->pos + (uint32_t)(-seqs[i]->staged);
        u++;
        seqs[i]->staged = 0;
      }
    const bool rok = kv_pool_reserve_gpu(f->kv_pool, sp, need, n_uniq, NULL, &f->kv_full, err);
    if (sp != sp_buf)
      free(sp), free(need);
    if (!rok)
      return false;
  }
  *placed = true; /* from here a sequence's history moves (a refusal before: every sequence as it was) */
  f->n_sub = (n + FWD_MAX_BATCH - 1) / FWD_MAX_BATCH;
  for (uint32_t i = 0; i < n; i++)
  {
    Sub *b = &f->sub[i / FWD_MAX_BATCH];
    const uint32_t j = i % FWD_MAX_BATCH;
    Seq *s = seqs[i];
    b->bs[j] = s, b->pin->tok[j] = tokens[i], b->pin->pos[j] = s->pos + s->staged++;
    b->n = b->n_all = j + 1, b->at = b->pin->pos[0];
    const int cap = ENGRAM_MAX_NGRAM + SEQ_MAX_BACK;
    memmove(s->last + 1, s->last, (size_t)(cap - 1) * sizeof *s->last);
    s->last[0] = tokens[i];
    s->n_last = s->n_last < cap ? s->n_last + 1 : cap;
    if (!engram_rows(f->hash, s->last, s->n_last < ng ? s->n_last : ng,
                     b->rows + (uint64_t)j * WEIGHTS_MAX_LAYERS * g->engram_cols))
      return osmos_fail(err, "a token the Engram hash refused");
  }
  return true;
}

/* a sub-batch's start: its plan (hip_ds4_skip.c), its tokens and positions to the GPU, its streams embedded */
static bool begin(Forward *f, char *err)
{
  const Geometry *g = f->g;
  fwd_plan(f);
  for (int k = 0; k < g->o_groups; k++)
    f->pin->oa_cnt[k] = (int32_t)f->n;
  if (!fwd_put_async(f->b.ids, f->pin->tok, f->n * 4) ||
      !fwd_put_async(f->b.oa_cnt, f->pin->oa_cnt, (uint64_t)g->o_groups * 4) ||
      !fwd_put_async(f->b.pos, f->pin->pos, f->n * 4) ||
      !ops_embed(f->w->embed->type, fwd_dev(f, f->w->embed), g->n_embd, f->b.ids, f->n, g->hc, f->b.h, NULL))
    return osmos_fail(err, "a GPU call failed (the embedding)");
  return true;
}

/* a step that failed once its layers began: its experts' units still held (the next step's first layer releases a
   last layer's, but not its own - a failure in layer 0 left them held and its next visit added to them, no bound on
   held[]). the GPU and the CPU lane done with them first (their errors this step's, already reported), then each
   released as a finished step releases it */
static bool fail_held(Forward *f)
{
  (void)rowstream_wait(&f->eg_rs);
  (void)hipDeviceSynchronize();
  if (f->cpu)
    (void)cpu_lane_wait(f->cpu);
  { char rerr_[OSMOS_ERR] = ""; overflow_reset(&f->ovf, rerr_); } /* what the failed step may have set: not the next step's to answer for (failing: owed) */
  membrane_end(f->mem);
  return false;
}

static bool batch(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, bool *placed, char err[OSMOS_ERR]);

/* a step; one that fails once its tokens are placed leaves each sequence's n-gram history (last[]) past its position:
   the sequence broken - refused until it is reset or loaded - not stepped again on a phantom history */
bool forward_batch(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < n; i++)
    if (seqs[i] && seqs[i]->broken)
      return osmos_fail(err, "a sequence a failed step left (its history past its position): reset or load it");
  if (!overflow_settle(&f->ovf, err)) /* (a reset the last step owes: refused with its cause while it fails) */
    return false;
  bool placed = false;
  const bool ok = batch(f, seqs, tokens, n, &placed, err);
  if (!ok && placed)
  {
    const bool synced = hipDeviceSynchronize() == hipSuccess;
    for (uint32_t i = 0; i < n; i++)
    {
      if (synced)
        kv_pool_trim(f->kv_pool, &seqs[i]->kv, (uint64_t)seqs[i]->pos);
      seqs[i]->broken = true;
    }
  }
  return ok;
}

static bool batch(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, bool *placed, char err[OSMOS_ERR])
{
  f->kv_full = false; /* (this step's refusal alone: a check failing first leaves no earlier one's) */
  const Geometry *g = f->g;
  if (!n || n > f->max_tokens)
    return osmos_fail(err, "a batch of no tokens, or more than the forward's max_tokens");
  if (!membrane_warm(f->mem, err)) /* the budget's experts, at the first step (nothing to do after it) */
    return false;
  fwd_whole_init(f);
  f->vocab_rows = 0, f->tap_n = 0; /* (its head's and taps', when it runs them) */
  f->step_n = n;
  f->pf.kind = n > MV_MAX_TOKENS;
  const double pf0 = f->pf.on ? fwd_now() : 0;
  double pt = pf0;
  memset(f->slot, 0xff, n * sizeof *f->slot); /* (no row kept until a head computes it) */
  if (!place(f, seqs, tokens, n, placed, err) || !fwd_engram_issue(f, err)) /* (placed: past its checks) */
    return false;
  f->hcp_next = false;
  bool ok = true;
  for (uint32_t k = 0; ok && k < f->n_sub; k++)
  {
    enter(f, k);
    ok = begin(f, err);
    leave(f, k);
  }
  (void)fwd_part(f, 0, &pt);
  /* visit by visit (a layer's one, or the loop's core's T: fwd_visit), every sub-batch through it before the next:
     each up to the experts' input, its rows one after another; the experts once for them all; then each sub-batch's
     end of the layer. (a sub-batch's attention reads the earlier ones' keys of the layer, which its experts do not
     touch) */
  for (int v = 0, nth = 0; ok && v < f->n_visits; v++)
  {
    int pass;
    const int l = fwd_visit(f, v, &pass);
    uint32_t rows = 0;
    f->tap_rows = 0; /* the layer's rows, every sub-batch's (their counts final: past dec, compacted at its end) */
    for (uint32_t k = 0; k < f->n_sub; k++)
      f->tap_rows += f->sub[k].n;
    for (uint32_t k = 0; ok && k < f->n_sub; k++)
    {
      f->sub[k].xrow = rows;
      enter(f, k);
      int at_nth = nth;
      if (f->n) /* past dec, the kept tokens: maybe none */
        ok = fwd_loop_in(f, l, pass, err) && layer_in(f, l, l ? f->b.f_pre : f->b.pre0, &at_nth, err);
      rows += f->n;
      leave(f, k);
    }
    ok = ok && layer_experts(f, l, rows, err);
    for (uint32_t k = 0; ok && k < f->n_sub; k++)
    {
      enter(f, k);
      if (f->n)
        ok = layer_out(f, l, err) && (l != f->dec || fwd_compact(f, err)) && fwd_loop_out(f, l, pass, err);
      leave(f, k);
    }
    nth += pass ? 0 : g->engram[l]; /* (a pass of the core's again: no Engram layer in it, loop.h's check) */
  }
  /* the head: the last block's pre mixes the streams, normed, then the vocabulary (the wanted tokens'); only the last
     sub-batch's logits survive unless probing */
  for (uint32_t k = f->probe ? 0 : f->n_sub - 1; ok && k < f->n_sub; k++)
  {
    enter(f, k);
    ok = fwd_head(f, err);
    leave(f, k);
  }
  pt = f->pf.on ? fwd_now() : 0; /* (the head's own: synced next, with the step's end) */
  if (!ok)
    return fail_held(f);
  /* the step's one wait: the last layer's experts are read, the pinned buffers free for the next step */
  if (hipMemcpyAsync(f->pin->overflow, f->b.overflow, 8, hipMemcpyDeviceToHost, NULL) != hipSuccess ||
      !fwd_settle(f))
    return osmos_fail(err, "a GPU call failed (the step)"), fail_held(f);
  if (f->cpu && !cpu_lane_wait(f->cpu))
    return osmos_fail(err, "the CPU lane's experts failed"), fail_held(f);
  if (f->pf.on)
    f->pf.s[f->pf.kind][7] += fwd_now() - pt, f->pf.steps[f->pf.kind]++, f->pf.tokens[f->pf.kind] += n,
        f->pf.step_s[f->pf.kind] += fwd_now() - pf0;
  membrane_end(f->mem);
  if (f->pin->overflow[1])
    return overflow_reset(&f->ovf, NULL),
           osmos_fail(err, "a pruned expert asked for: the router's mask let it through");
  if (f->pin->overflow[0]) /* the flag cleared here and after a failed step (fail_held), not every step: a launch a step */
    return overflow_reset(&f->ovf, NULL),
           osmos_fail(err, "an activation past f16's range: the step's results are not to be trusted");
  for (uint32_t i = 0; i < n; i++)
    seqs[i]->pos++, seqs[i]->hi = seqs[i]->pos > seqs[i]->hi ? seqs[i]->pos : seqs[i]->hi;
  return true;
}

bool seq_prompt(Seq *s, uint32_t end)
{
  if (!s || end > s->f->max_ctx || (int64_t)end < s->prompt_end)
    return false;
  s->prompt_end = (int32_t)end;
  return true;
}

void fwd_taps_plan(Forward *f, const bool *at)
{
  f->n_tap = 0;
  for (int l = 0; l < f->n_layers; l++)
    f->tapped[l] = at[l], f->tap_of[l] = at[l] ? f->n_tap++ : -1;
}

uint32_t seq_reach(const Seq *s)
{
  if (!s)
    return 0;
  const int64_t past = (int64_t)s->pos - (int64_t)s->prompt_end, left = SEQ_MAX_BACK - ((int64_t)s->hi - s->pos);
  int64_t r = left < s->n_last ? left : s->n_last;
  r = past < r ? past : r;
  return r > 0 ? (uint32_t)r : 0;
}

bool seq_rollback(Seq *s, uint32_t n)
{
  if (!s || s->broken || n > seq_reach(s))
    return false;
  const int cap = ENGRAM_MAX_NGRAM + SEQ_MAX_BACK;
  memmove(s->last, s->last + n, (size_t)(cap - (int)n) * sizeof *s->last);
  s->n_last -= (int)n, s->pos -= (int32_t)n;
  if (s->dhi > s->pos)
    s->dhi = s->pos;
  const int32_t need_lo = s->pos > (int32_t)s->f->g->window ? s->pos - (int32_t)s->f->g->window : 0;
  if (s->dhi <= s->dlo)
    s->dlo = s->dhi = 0, s->dseeded = false;
  else
    s->dseeded = s->dseeded && s->dlo <= need_lo && s->dhi >= s->pos;
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  return true;
}

bool forward_step(Forward *f, Seq *s, int32_t token, char err[OSMOS_ERR])
{
  return forward_batch(f, &s, &token, 1, err);
}
