/* DeepSeek-V4.1 step execution (forward.h: forward_batch, forward_step) */
#include <stdlib.h>
#include <string.h>
#include <hip/hip_runtime_api.h>

#include "ds4_draft_impl.h"
#include "ds4_impl.h"
#include "lane.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/run/gpu.h"

static bool layer_in(Forward *f, int l, const float *pre, int *nth, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t hc = g->hc, D = g->n_embd, n = f->n;
  const int p = f->at;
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
      memcpy(f->tap_pos + at, f->pos_h + j0, m * sizeof *f->tap_pos);
      memcpy(f->tap_bs + at, f->bs + j0, m * sizeof *f->tap_bs);
    }
  }
  double pt = f->pf.on ? osmos_now_s() : 0;
  if (g->engram[l] && !fwd_engram(f, l, (*nth)++, err))
    return false;
  (void)fwd_part(f, 1, &pt);
  fwd_probe(f, "h_in", l, p, b->h, n * hc * D, false);
  const bool done = f->hcp_next;
  f->hcp_next = false;
  /* (--int4's: the x16 only for a matrix that reads it; without it every step's, as before) */
  const bool attn_x16 = !f->probe && (!f->int4 || fwd_mm_takes(fwd_type(f, L->q_a), g->q_lora, D) ||
                                      fwd_mm_takes(fwd_type(f, L->kv), g->head_dim, D) ||
                                      (g->compress[l] && g->kv_source[l] &&
                                       (fwd_mm_takes(fwd_type(f, L->comp_kv), g->head_dim, D) ||
                                        (L->comp_gate && fwd_mm_takes(fwd_type(f, L->comp_gate), g->head_dim, D)))) ||
                                      (g->compress[l] && g->ix_source[l] &&
                                       fwd_mm_takes(fwd_type(f, L->ix_proj), g->ix_heads, D)));
  bool ok = (done || ops_hc_dot(fwd_f32(f, L->hc_attn_fn), b->h, hc, D, n, b->hcp, NULL)) &&
            ops_hc_mix_pre_rms(b->hcp, fwd_f32(f, L->hc_attn_scale), fwd_f32(f, L->hc_attn_base), hc, D, g->rms_eps,
                               g->hc_eps, g->sinkhorn_iters, n, b->a_pre, b->a_post, b->a_comb, b->h, pre,
                               fwd_f32(f, L->attn_norm), b->x, attn_x16 ? b->x16 : NULL,
                               attn_x16 ? f->ovf_dev : NULL, NULL, NULL, NULL);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the attention's mixes)");
  (void)fwd_part(f, 2, &pt);
  fwd_probe(f, "a_pre", l, p, b->a_pre, n * hc, false);
  fwd_probe(f, "a_post", l, p, b->a_post, n * hc, false);
  fwd_probe(f, "a_comb", l, p, b->a_comb, n * hc * hc, false);
  fwd_probe(f, "attn_x", l, p, b->x, n * D, false);
  if (!fwd_attention(f, l, err))
    return false;
  if (!osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ATTN, l, b->y, n, D, NULL))
    return osmos_fail(err, "a GPU call failed (the attention adapter)");
  (void)fwd_part(f, 3, &pt);
  f->xf_x16 = f->n_sub == 1 && !f->probe &&
              (!f->w4a4_experts || fwd_mm_takes(fwd_type(f, L->router), g->n_experts, D) ||
               fwd_mm_takes(fwd_type(f, L->sh_gate), g->expert_ff, D) ||
               fwd_mm_takes(fwd_type(f, L->sh_up), g->expert_ff, D));
  f->xf_q8 = !f->w4a4_experts && f->xf_x16 && fwd_small(f, n * (uint32_t)g->n_used) && D % LANE_Q8_VALUES == 0 &&
             fwd_lane_q8(f, l);
  ok = ops_hc_post_dot(b->y, b->h, b->a_post, b->a_comb, hc, D, n, b->mid, fwd_f32(f, L->hc_ffn_fn), b->hcp, NULL) &&
       ops_hc_mix_pre_rms(b->hcp, fwd_f32(f, L->hc_ffn_scale), fwd_f32(f, L->hc_ffn_base), hc, D, g->rms_eps, g->hc_eps,
                          g->sinkhorn_iters, n, b->f_pre, b->f_post, b->f_comb, b->mid, b->a_pre,
                          fwd_f32(f, L->ffn_norm), b->xf, f->xf_x16 ? b->x16 : NULL, f->xf_x16 ? f->ovf_dev : NULL,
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

static bool layer_out_(Forward *f, int l, char *err)
{
  Scratch *b = &f->b;
  const uint32_t hc = f->g->hc, D = f->g->n_embd, n = f->n;
  f->hcp_next = f->n_sub == 1 && !f->probe && !f->tap && f->next < f->layer_hi && !f->g->engram[f->next] &&
                l != f->dec && !fwd_recur_edge(f);
  if (!(f->ad.sites & OSMOS_ADAPTER_FFN_SHEXP) && !osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, b->moe, n, D, NULL))
    return osmos_fail(err, "a GPU call failed (the FFN adapter)");
  const bool ok = f->hcp_next ? ops_hc_post_dot(b->moe, b->mid, b->f_post, b->f_comb, hc, D, n, b->h,
                                                fwd_f32(f, f->w->layer[f->next].hc_attn_fn), b->hcp, NULL)
                              : ops_hc_post(b->moe, b->mid, b->f_post, b->f_comb, hc, D, n, b->h, NULL);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the FFN's hc_post)");
  fwd_probe(f, "h_out", l, f->at, b->h, n * hc * D, false);
  if (f->tap)
  {
    if (!gpu_stream_drain(NULL))
      return osmos_fail(err, "a GPU call failed (the layer tap sync)");
    f->tap(f->tap_arg, l, b->h, n, hc, D);
  }
  return true;
}

static bool layer_out(Forward *f, int l, char *err)
{
  double pt = f->pf.on ? osmos_now_s() : 0;
  const bool ok = layer_out_(f, l, err);
  (void)fwd_part(f, 6, &pt);
  return ok;
}

static bool layer_experts(Forward *f, int l, uint32_t rows, char *err)
{
  if (!rows)
    return true;
  f->n = rows, f->at = f->sub[0].at, f->b.xf = f->xf0, f->b.moe = f->moe0;
  double pt = f->pf.on ? osmos_now_s() : 0;
  const bool ok = fwd_moe(f, l, err);
  (void)fwd_part(f, 5, &pt);
  return ok;
}

static void enter(Forward *f, uint32_t k)
{
  Sub *s = &f->sub[k];
  Scratch *b = &f->b;
  f->cur = k;
  b->h = s->h, b->f_pre = s->f_pre, b->pos = s->pos, b->sel = s->sel, b->n_sel = s->n_sel, b->oa_cnt = s->oa_cnt;
  b->keep = s->keep, b->back = s->back, f->pin = s->pin, f->pos_h = s->pos_h, f->rows = s->rows, b->cand = s->cand;
  f->n = s->n, f->n_all = s->n_all, f->n_keep = s->n_keep, f->at = s->at;
  const uint64_t B = f->step, hc = f->g->hc, D = f->g->n_embd;
  b->mid = f->mid0 + k * B * hc * D, b->f_post = f->f_post0 + k * B * hc, b->f_comb = f->f_comb0 + k * B * hc * hc;
  b->xf = f->xf0 + (uint64_t)s->xrow * D, b->moe = f->moe0 + (uint64_t)s->xrow * D;
  f->bs = s->bs, f->row = s->row, f->want = s->want;
}

static void leave(Forward *f, uint32_t k)
{
  Sub *s = &f->sub[k];
  s->n = f->n, s->n_all = f->n_all, s->n_keep = f->n_keep, s->at = f->at, s->pos_h = f->pos_h;
}

static bool place(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, bool *placed, char *err)
{
  const Geometry *g = f->g;
  const int ng = f->eg_layers ? engram_ngram(f->hash) : 0;
  const uint64_t row_stride = (uint64_t)f->eg_hash_layers * (uint64_t)g->engram_cols;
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
  {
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
  *placed = true;
  f->n_sub = (n + FWD_MAX_BATCH - 1) / FWD_MAX_BATCH;
  for (uint32_t i = 0; i < n; i++)
  {
    Sub *b = &f->sub[i / FWD_MAX_BATCH];
    const uint32_t j = i % FWD_MAX_BATCH;
    Seq *s = seqs[i];
    b->bs[j] = s, b->pin->tok[j] = tokens[i], b->pin->pos[j] = s->pos + s->staged++;
    b->pos_h = b->pin->pos;
    b->n = b->n_all = j + 1, b->at = b->pin->pos[0];
    const int cap = ENGRAM_MAX_NGRAM + SEQ_MAX_BACK;
    memmove(s->last + 1, s->last, (size_t)(cap - 1) * sizeof *s->last);
    s->last[0] = tokens[i];
    s->n_last = s->n_last < cap ? s->n_last + 1 : cap;
    if (f->eg_layers && !engram_rows(f->hash, s->last, s->n_last < ng ? s->n_last : ng, b->rows + (uint64_t)j * row_stride))
      return osmos_fail(err, "a token the Engram hash refused");
  }
  return true;
}

static bool begin(Forward *f, char *err)
{
  const Geometry *g = f->g;
  Sub *sub = &f->sub[f->cur];
  f->pos_h = f->pin->pos;
  fwd_plan(f);
  const bool send_oa = sub->oa_cnt_val != f->n;
  if (send_oa)
  {
    for (int k = 0; k < g->o_groups; k++)
      f->pin->oa_cnt[k] = (int32_t)f->n;
    sub->oa_cnt_val = f->n;
  }
  if (!fwd_put_async(f->b.ids, f->pin->tok, f->n * 4) ||
      (send_oa && !fwd_put_async(f->b.oa_cnt, f->pin->oa_cnt, (uint64_t)g->o_groups * 4)) ||
      !fwd_put_async(f->b.pos, f->pin->pos, f->n * 4) ||
      !ops_embed(f->w->embed->type, fwd_dev(f, f->w->embed), g->n_embd, f->b.ids, f->n, g->hc, f->b.h, NULL) ||
      !osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_EMBED, -1, f->b.h, f->n * g->hc, g->n_embd, NULL))
  {
    if (send_oa)
      sub->oa_cnt_val = 0;
    return osmos_fail(err, "a GPU call failed (the embedding)");
  }
  return true;
}

static void overflow_reset_all(Forward *f)
{
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    Forward *st = f->stages[d];
    if (!st)
      continue;
    if (ns > 1u)
      (void)hipSetDevice(st->device_id);
    char rerr_[OSMOS_ERR] = "";
    overflow_reset(&st->ovf, rerr_);
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
}

static bool overflow_settle_all(Forward *f, char *err)
{
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    Forward *st = f->stages[d];
    if (!st)
      continue;
    if (ns > 1u && hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
    if (!overflow_settle(&st->ovf, err))
    {
      if (ns > 1u)
        (void)hipSetDevice(f->device_id);
      return false;
    }
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
  return true;
}

static bool fail_held(Forward *f)
{
  if (f->eg_layers)
    (void)rowstream_wait(&f->eg_rs);
  (void)ds4_mgpu_drain_all(f);
  drafter_note_settled(f->drafter);
  if (f->cpu)
    (void)cpu_lane_wait(f->cpu);
  overflow_reset_all(f);
  if (f->mem)
    membrane_end(f->mem);
  return false;
}

static bool run_visit(Forward *f, int v, int *nth, char *err)
{
  const Geometry *g = f->g;
  int pass;
  const int l = fwd_visit(f, v, &pass);
  uint32_t rows = 0;
  f->tap_rows = 0;
  for (uint32_t k = 0; k < f->n_sub; k++)
    f->tap_rows += f->sub[k].n;
  bool ok = true;
  for (uint32_t k = 0; ok && k < f->n_sub; k++)
  {
    f->sub[k].xrow = rows;
    enter(f, k);
    int at_nth = *nth;
    if (f->n)
      ok = fwd_recur_in(f, err) && layer_in(f, l, l ? f->b.f_pre : f->b.pre0, &at_nth, err);
    rows += f->n;
    leave(f, k);
  }
  ok = ok && layer_experts(f, l, rows, err);
  for (uint32_t k = 0; ok && k < f->n_sub; k++)
  {
    enter(f, k);
    if (f->n)
      ok = layer_out(f, l, err) && (l != f->dec || fwd_compact(f, err)) && fwd_recur_out(f, err);
    leave(f, k);
  }
  *nth += pass ? 0 : g->engram[l];
  return ok;
}

static bool batch(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, bool *placed, char err[OSMOS_ERR]);

bool forward_batch(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false; /* B5: clear stale kv_full before any validation check */
  /* B9: validate pointers and token count before dereferencing seqs or f->ovf */
  if (!f || !seqs || !tokens || !n || n > f->max_tokens)
    return osmos_fail(err, "a batch of no forward, no tokens, or more than the forward's max_tokens");
  for (uint32_t i = 0; i < n; i++)
    if (seqs[i] && seqs[i]->broken)
      return osmos_fail(err, "a sequence a failed step left (its history past its position): reset or load it");
  if (!overflow_settle_all(f, err))
    return false;
  bool placed = false;
  const bool ok = batch(f, seqs, tokens, n, &placed, err);
  if (!ok && placed)
  {
    const bool synced = ds4_mgpu_drain_all(f);
    for (uint32_t i = 0; i < n; i++)
    {
      if (synced)
      {
        kv_pool_trim(f->kv_pool, &seqs[i]->kv, (uint64_t)seqs[i]->pos);
        ds4_clamp_kv_synced(seqs[i]);
      }
      seqs[i]->broken = true;
    }
  }
  return ok;
}

static bool batch(Forward *f, Seq *const *seqs, const int32_t *tokens, uint32_t n, bool *placed, char err[OSMOS_ERR])
{
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  if (f->mem && !membrane_warm(f->mem, err))
    return false;
  for (uint32_t d = 0; d < ns; d++)
  {
    if (ns > 1u)
      (void)hipSetDevice(f->stages[d]->device_id);
    (void)fwd_whole_init(f->stages[d], NULL);
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
  f->vocab_rows = 0, f->tap_n = 0;
  f->ckv_f_seq = NULL, f->ckv_f_src = -1, f->ckv_f_valid = 0;
  f->clist_sub = -1;
  f->use_q8 = !f->no_int8 && q8_enabled();
  f->step_n = n;
  f->pf.kind = n > MV_MAX_TOKENS;
  const double pf0 = f->pf.on ? osmos_now_s() : 0;
  double pt = pf0;
  memset(f->slot, 0xff, n * sizeof *f->slot);
  if (!place(f, seqs, tokens, n, placed, err) || !fwd_engram_issue(f, err))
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
  if (ns == 1u)
  {
    for (int v = 0, nth = 0; ok && v < f->n_visits; v++)
      ok = run_visit(f, v, &nth, err);
  }
  else
  {
    int nth = 0;
    for (uint32_t d = 0; ok && d < ns; d++)
    {
      Forward *cur = f->stages[d];
      if (d > 0u)
      {
        ok = ds4_mgpu_handoff_to(f, d - 1u, d, err);
        if (!ok || f->ovf_host[0] || f->ovf_host[1])
          break;
      }
      for (int l = cur->layer_lo; ok && l < cur->layer_hi; l++)
        ok = run_visit(cur, l, &nth, err);
      if (f->pf.on && d > 0u)
        for (int p = 0; p < 8; p++)
          f->pf.s[f->pf.kind][p] += cur->pf.s[cur->pf.kind][p], cur->pf.s[cur->pf.kind][p] = 0.0;
    }
    if (ok && !f->ovf_host[0] && !f->ovf_host[1])
      ok = ds4_mgpu_handoff_back(f, ns - 1u, err);
  }
  memset(f->slot, 0xff, f->step_n * sizeof *f->slot);
  f->vocab_rows = 0;
  uint32_t total_want = 0;
  for (uint32_t k = 0; k < f->n_sub; k++)
    for (uint32_t j = 0; j < f->sub[k].n; j++)
      total_want += f->sub[k].want[j];
  const uint32_t vocab_cap = (f->logit_rows && f->logit_rows < FWD_MAX_BATCH) ? f->logit_rows : FWD_MAX_BATCH;
  const bool compact_head = !f->probe && f->logit_rows && total_want <= vocab_cap;
  for (uint32_t k = (f->probe || compact_head) ? 0 : f->n_sub - 1;
       ok && !f->ovf_host[0] && !f->ovf_host[1] && k < f->n_sub; k++)
  {
    enter(f, k);
    ok = fwd_head(f, compact_head, err);
    leave(f, k);
  }
  pt = f->pf.on ? osmos_now_s() : 0;
  if (!ok)
    return fail_held(f);
  if (!fwd_settle(f))
    return osmos_fail(err, "a GPU call failed (the step)"), fail_held(f);
  drafter_note_settled(f->drafter);
  if (f->cpu && !cpu_lane_wait(f->cpu))
    return osmos_fail(err, "the CPU lane's experts failed"), fail_held(f);
  if (f->pf.on)
    f->pf.s[f->pf.kind][7] += osmos_now_s() - pt, f->pf.steps[f->pf.kind]++, f->pf.tokens[f->pf.kind] += n,
        f->pf.step_s[f->pf.kind] += osmos_now_s() - pf0;
  if (f->mem)
    membrane_end(f->mem);
  if (f->ovf_host[1])
    return overflow_reset_all(f),
           osmos_fail(err, "a pruned expert asked for: the router's mask let it through");
  if (f->ovf_host[0])
    return overflow_reset_all(f),
           osmos_fail(err, "an activation past f16's range: the step's results are not to be trusted");
  for (uint32_t i = 0; i < n; i++)
    seqs[i]->pos++, seqs[i]->hi = seqs[i]->pos > seqs[i]->hi ? seqs[i]->pos : seqs[i]->hi;
  return true;
}

void fwd_taps_plan(Forward *f, const bool *at)
{
  f->n_tap = 0;
  for (int l = 0; l < f->n_layers; l++)
    f->tapped[l] = at[l], f->tap_of[l] = at[l] ? f->n_tap++ : -1;
}

bool forward_step(Forward *f, Seq *s, int32_t token, char err[OSMOS_ERR])
{
  return forward_batch(f, &s, &token, 1, err);
}
