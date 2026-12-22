/* DSpark drafter runtime: seeding rings from trunk taps and drafting rounds (lifecycle in hip_ds4_draft_make.c) */
#include <math.h>
#include <string.h>

#include "ds4_draft_impl.h"
#include "osmos/err.h"
#include "osmos/run/draft.h"
#include "osmos/run/gpu.h"

/* each block's ring row for a run of tapped positions: main_x = rms(main_proj taps) main_norm, then a block's
   ops_kv_finish(wkv main_x) directly into s->dring; tap_pos is ring-buffered across DRAFTER_LANES slots with
   per-slot H2D events so seeding requires zero GPU drains */
static bool seed_run(Drafter *d, Seq *s, uint32_t i0, uint32_t n)
{
  Forward *f = d->f;
  const Geometry *g = f->g;
  const uint32_t D = g->n_embd, hd = g->head_dim, W = (uint32_t)g->window, nt = (uint32_t)f->n_tap * D;
  const uint32_t rb = (uint32_t)kv_row_bytes(KV_FP8, hd);
  const uint32_t slot = d->tap_slot++ % DRAFTER_LANES;
  if (d->tap_busy[slot])
  {
    if (!gpu_event_wait(d->tap_ev[slot], true))
      return false;
    d->tap_busy[slot] = false;
  }
  memcpy(d->pin->tap_pos[slot], f->tap_pos + i0, n * sizeof *f->tap_pos);
  const bool put_ok = fwd_put_async(d->tap_pos, d->pin->tap_pos[slot], (uint64_t)n * 4);
  if (put_ok && hipEventRecord(d->tap_ev[slot], NULL) == hipSuccess)
    d->tap_busy[slot] = true;
  bool ok = put_ok && d->tap_busy[slot] &&
            mv_strided(d->main_type, d->main_proj, D, nt, f->taps + (uint64_t)i0 * nt, nt, n, d->main_x, D, NULL) &&
            ops_rms(d->main_x, D, D, d->main_norm, g->rms_eps, n, d->main_x, D, NULL);
  for (int b = 0; ok && b < DRAFTER_BLOCKS; b++)
    ok = mv_strided(QTYPE_Q8_0, d->b[b].wkv, hd, D, d->main_x, D, n, d->kvs, hd, NULL) &&
         ops_kv_finish(d->kvs, hd, d->b[b].kv_norm, g->rms_eps, g->rope_dim, f->freqs_win, d->tap_pos,
                       s->dring + (uint64_t)b * W * rb, W, NULL, 0, n, NULL);
  if (!ok && put_ok)
  {
    (void)gpu_stream_drain(NULL);
    drafter_note_settled(d);
  }
  else if (ok)
    d->seed_inflight = true;
  return ok;
}

bool drafter_seed(Drafter *d, Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  osmos_clear(err);
  Forward *f = d ? d->f : NULL;
  if (!f || !s || s->f != f || !s->dring)
    return osmos_fail(err, "no drafter, or a sequence of another forward");
  if (s->broken)
    return osmos_fail(err, "a sequence a failed step left: reset or load it");
  if (from < 0 || from >= to || to > s->pos)
    return osmos_fail(err, "a seed's range outside the sequence");
  const uint32_t W = (uint32_t)f->g->window;
  if (to - from > (int32_t)W) /* only the window's last positions stay in the ring */
    from = to - (int32_t)W;
  /* B7: pre-validate full [from, to) tap coverage before mutating s->dring */
  int32_t want = from;
  for (uint32_t i = 0; i < f->tap_n;)
  {
    if (f->tap_bs[i] != s || f->tap_pos[i] < from || f->tap_pos[i] >= to)
    {
      i++;
      continue;
    }
    uint32_t e = i + 1;
    while (e < f->tap_n && f->tap_bs[e] == s && f->tap_pos[e] == f->tap_pos[e - 1] + 1 && f->tap_pos[e] < to)
      e++;
    if (f->tap_pos[i] != want)
      return osmos_fail(err, "a position the last step did not tap");
    want = f->tap_pos[e - 1] + 1, i = e;
  }
  if (want != to)
    return osmos_fail(err, "a position the last step did not tap");
  for (uint32_t i = 0; i < f->tap_n;)
  {
    if (f->tap_bs[i] != s || f->tap_pos[i] < from || f->tap_pos[i] >= to)
    {
      i++;
      continue;
    }
    uint32_t e = i + 1;
    while (e < f->tap_n && f->tap_bs[e] == s && f->tap_pos[e] == f->tap_pos[e - 1] + 1 && f->tap_pos[e] < to)
      e++;
    if (!seed_run(d, s, i, e - i))
    {
      s->dseeded = false, s->dlo = s->dhi = 0; /* ring was partially written: never leave stale dseeded */
      return osmos_fail(err, "a GPU call failed (the drafter's seed)");
    }
    i = e;
  }
  if (s->dhi >= from && s->dlo <= from)
  {
    if (to > s->dhi)
      s->dhi = to;
    if (s->dhi - s->dlo > (int32_t)W)
      s->dlo = s->dhi - (int32_t)W;
  }
  else
    s->dlo = from, s->dhi = to;
  const int32_t need_lo = to > (int32_t)W ? to - (int32_t)W : 0;
  s->dseeded = s->dlo <= need_lo && s->dhi >= to; /* true only when the full window [max(0, to-W), to) is populated */
  return true;
}

/* a pass past f16's range: every lane's drafts none (the round plain), the flag cleared for the next */
static bool drafter_none(Drafter *d, int *counts, uint32_t lanes, char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < lanes; i++)
    counts[i] = 0;
  return overflow_reset(&d->ovf, err);
}

static bool drafter_fail(Drafter *d, char err[OSMOS_ERR], const char *why)
{
  (void)gpu_stream_drain(NULL);
  drafter_note_settled(d);
  char rerr[OSMOS_ERR] = "";
  overflow_reset(&d->ovf, rerr);
  return (err && err[0]) ? false : osmos_fail(err, "%s", why);
}

bool drafter_draft_all(Drafter *d, Seq *const *s, const int32_t *y, uint32_t lanes, float conf_min, float cum_min,
                       int32_t *drafts, float *conf, uint32_t stride, int *counts, char err[OSMOS_ERR])
{
  osmos_clear(err);
  Forward *f = d ? d->f : NULL;
  if (f)
    f->kv_full = false; /* B5: clear stale KV-full flag before any validation or error path */
  if (!f || !s || !y || !drafts || !conf || !counts || !lanes || lanes > DRAFTER_LANES || stride < DRAFTER_BLOCK)
    return osmos_fail(err, "no drafter, no sequences or room, or not 1 .. DRAFTER_LANES of them");
  const Geometry *g = f->g;
  const uint32_t D = g->n_embd, V = (uint32_t)g->n_vocab, T = DRAFTER_BLOCK, C = D + d->rank, n = lanes * T;
  for (uint32_t i = 0; i < lanes; i++)
  {
    const int32_t need_lo = s[i] && s[i]->pos > (int32_t)g->window ? s[i]->pos - (int32_t)g->window : 0;
    if (!s[i] || s[i]->f != f || !s[i]->dring || !s[i]->dseeded || s[i]->dlo > need_lo || s[i]->dhi < s[i]->pos ||
        y[i] < 0 || y[i] >= g->n_vocab)
      return osmos_fail(err, "no drafter, an unseeded sequence or a token outside the vocabulary");
    if (s[i]->broken)
      return osmos_fail(err, "a sequence a failed step left: reset or load it");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    counts[i] = 0;
    for (uint32_t t = 0; t < T; t++)
      d->pin->ids[i * T + t] = t ? DRAFTER_NOISE : y[i], d->pin->pos_q[i * T + t] = s[i]->pos + (int32_t)t,
                  d->pin->pos_a[i * T + t] = s[i]->pos - 1;
  }
  if (!overflow_settle(&d->ovf, err))
    return false;
  for (int g_ = 0; g_ < g->o_groups; g_++)
    d->pin->oa_cnt[g_] = (int32_t)n;
  if (!fwd_put_async(d->ids, d->pin->ids, (uint64_t)n * 4) ||
      !fwd_put_async(d->pos_q, d->pin->pos_q, (uint64_t)n * 4) ||
      !fwd_put_async(d->pos_a, d->pin->pos_a, (uint64_t)n * 4) ||
      !fwd_put_async(d->oa_cnt, d->pin->oa_cnt, (uint64_t)g->o_groups * 4) || !drafter_blocks(d, s, lanes, err))
    return drafter_fail(d, err, "a GPU call failed (the drafter's blocks)");
  int32_t prev[DRAFTER_LANES];
  float cum[DRAFTER_LANES];
  DraftRound rd[DRAFTER_LANES];
  bool live[DRAFTER_LANES], head = false;
  uint32_t nlive = lanes;
  DraftDepth depth = {0};
  float base_cost = 1.0f;
  const bool use_depth = f->draft_depth && (conf_min > 0.0f || cum_min > 0.0f) &&
                         draft_ds4_depth(forward_whole(f), forward_resident_frac(f), &base_cost, &depth);
  for (uint32_t i = 0; i < lanes; i++)
    prev[i] = y[i], cum[i] = 1.0f, rd[i] = draft_round_start_at(base_cost), live[i] = true;
  const uint32_t out_type = fwd_type(f, f->w->output);
  const void *out_w = fwd_dev(f, f->w->output);
  const bool head_x16 = n <= MM_MAX_TOKENS && mm_known(out_type) && mm_fits(out_type, V, D);
  for (uint32_t t = 0; nlive && t < T; t++)
  {
    /* fused confidence cat + BF16 embed widen across all lanes (1 launch instead of 2 * lanes), coherent mapped cval/overflow */
    bool ok = ops_draft_cat(d->cat, d->xc + (uint64_t)t * D, T * D, D, (const uint16_t *)d->mk_embed, d->rank, prev,
                            lanes, NULL) &&
              mv_strided(QTYPE_F32, d->conf_w, 1, C, d->cat, C, lanes, d->cval, 1, NULL) && fwd_settle_spin(d->f);
    if (!ok)
      return drafter_fail(d, err, "a GPU call failed (the drafter's confidence)");
    drafter_note_settled(d);
    if (t == 0 && *d->overflow_h)
      return drafter_none(d, counts, lanes, err);
    bool any = false;
    for (uint32_t i = 0; i < lanes; i++)
    {
      if (!live[i])
        continue;
      if (use_depth)
      {
        /* exact upper bound at max clamped margin: skips head/markov only when impossible to accept */
        const float p_max =
            draft_margin_prob(d->cval_h[i], DRAFT_MARGIN_CLAMP, DRAFT_DS4_WC, DRAFT_DS4_WM, DRAFT_DS4_BIAS);
        float c_probe = cum[i];
        DraftRound r_probe = rd[i];
        if (!draft_accept(p_max, conf_min, cum_min, &c_probe) || !draft_depth_keep(&depth, p_max, &r_probe))
        {
          conf[(uint64_t)i * stride + t] = p_max;
          live[i] = false, nlive--;
        }
        else
          any = true;
      }
      else
      {
        const float c = 1.0f / (1.0f + expf(-d->cval_h[i]));
        conf[(uint64_t)i * stride + t] = c;
        if (!draft_accept(c, conf_min, cum_min, &cum[i]))
          live[i] = false, nlive--;
        else
          any = true;
      }
    }
    if (!any)
      break;
    bool head_ran = false;
    if (!head)
    {
      bool held_head = head_x16;
      head = (head_x16 ? ops_rms_x16(d->xc, D, D, d->norm, g->rms_eps, n, NULL, D, d->x16, d->overflow, NULL)
                       : ops_rms(d->xc, D, D, d->norm, g->rms_eps, n, d->xn, D, NULL)) &&
             drafter_mat(d, out_type, out_w, V, d->vocab, NULL, 0, NULL, D, d->xn, n, &held_head);
      if (!head)
        return drafter_fail(d, err, "a GPU call failed (the drafter's head)");
      head_ran = true;
    }
    ok = mv_strided(QTYPE_BF16, d->mk_head, V, d->rank, d->cat + D, C, lanes, d->mk, V, NULL) &&
         ops_argmax_add_margin(d->vocab + (uint64_t)t * V, T * V, d->mk, V, V, lanes, d->best, d->margin, d->best_part,
                               NULL) &&
         fwd_settle_spin(d->f);
    if (!ok)
      return drafter_fail(d, err, "a GPU call failed (the drafter's markov step)");
    drafter_note_settled(d);
    if (head_ran && *d->overflow_h)
      return drafter_none(d, counts, lanes, err);
    for (uint32_t i = 0; i < lanes; i++)
    {
      if (!live[i])
        continue;
      if (d->best_h[i] < 0) /* a NaN in the row: no draft from it, nor past it */
      {
        live[i] = false, nlive--;
        continue;
      }
      if (use_depth)
      {
        const float p = draft_margin_prob(d->cval_h[i], d->margin_h[i], DRAFT_DS4_WC, DRAFT_DS4_WM, DRAFT_DS4_BIAS);
        conf[(uint64_t)i * stride + t] = p;
        if (!draft_accept(p, conf_min, cum_min, &cum[i]) || !draft_depth_keep(&depth, p, &rd[i]))
        {
          live[i] = false, nlive--;
          continue;
        }
      }
      drafts[(uint64_t)i * stride + t] = prev[i] = d->best_h[i]; /* greedy: the most, ties to the lowest token */
      counts[i] = (int)t + 1;
    }
  }
  return true;
}

int drafter_draft(Drafter *d, Seq *s, int32_t y, float conf_min, float cum_min, int32_t drafts[DRAFTER_BLOCK],
                  float conf[DRAFTER_BLOCK], char err[OSMOS_ERR])
{
  int n = 0;
  return drafter_draft_all(d, &s, &y, 1, conf_min, cum_min, drafts, conf, DRAFTER_BLOCK, &n, err) ? n : -1;
}
