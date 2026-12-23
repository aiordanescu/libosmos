/* Inkling-2 DSpark MTP drafter runtime: tap capture, batched context seeding, and batched multi-lane drafting */
#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/draft.h"
#include "osmos/run/gpu.h"

static uint32_t kvw(const Ink2Mtp *m) { return (uint32_t)m->n_kv_heads * INK2_MTP_HEAD; }
static uint32_t qw(const Ink2Mtp *m) { return (uint32_t)m->n_heads * INK2_MTP_HEAD; }

static uint32_t mtp_x16_rows(const Ink2Forward *f)
{
  const uint32_t nb = INK2_DRAFT_LANES * (uint32_t)f->mtp->block;
  return (nb + MM_TILE - 1u) / MM_TILE * MM_TILE;
}

static bool dmat(Ink2Forward *f, const GgufTensor *t0, const void *w0, float *y0, const GgufTensor *t1, const void *w1,
                 float *y1, const float *x, uint32_t n, bool *held)
{
  Ink2MtpDev *d = &f->md;
  const uint32_t type = ink2_type(t0), cols = (uint32_t)t0->dims[0], r0 = (uint32_t)t0->dims[1],
                 r1 = t1 ? (uint32_t)t1->dims[1] : 0;
  const bool mm = ink2_mm_takes(f, type, r0, cols) &&
                  (!t1 || (ink2_type(t1) == type && (uint32_t)t1->dims[0] == cols &&
                           ink2_mm_takes(f, type, r1, cols)));
  if (!mm)
    return ink2_mv(t0, w0, x, n, y0, f->st) && (!t1 || ink2_mv(t1, w1, x, n, y1, f->st));
  if (*held && n <= mtp_x16_rows(f))
    return mm_tokens_x16(type, w0, r0, y0, r0, t1 ? w1 : NULL, r1, y1, r1, cols, d->x16, n, f->st);
  *held = mm_tokens(type, w0, r0, y0, r0, t1 ? w1 : NULL, r1, y1, r1, cols, x, cols, n, d->x16, d->overflow, false,
                    f->st);
  return *held;
}

bool ink2_mtp_tap(Ink2Forward *f, int slot, const float *x, uint32_t n)
{
  const uint32_t C = (uint32_t)f->mtp->n_embd, K = (uint32_t)f->mtp->n_taps;
  return hipMemcpy2DAsync(f->md.taps + (uint64_t)(uint32_t)slot * C, (uint64_t)K * C * 4, x, (uint64_t)C * 4,
                          (uint64_t)C * 4, n, hipMemcpyDeviceToDevice, f->st) == hipSuccess;
}

static void fill_lane_positions(Ink2Forward *f, Ink2Seq *const *s, uint32_t lanes, uint32_t B)
{
  Ink2MtpDev *d = &f->md;
  for (uint32_t i = 0; i < lanes; i++)
    for (uint32_t r = 0; r < B; r++)
    {
      const int64_t p = (int64_t)s[i]->pos + (int64_t)r;
      d->pin_pos[i * B + r] = p <= INT32_MAX ? (int32_t)p : INT32_MAX;
    }
}

static bool mtp_seed_check_one(const Ink2Forward *f, const Ink2Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  if (!s || s->f != f)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (s->failed)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another");
  if (from > to)
    return osmos_fail(err, "seed range inverted (from > to)");
  if (from == to)
    return true;
  if (!s->tap_step || s->tap_step != f->steps)
    return osmos_fail(err, "a seed after another step, or a load: the taps are not this sequence's (step it first)");
  return df_seed_bounds_ok(s->tap_step, f->steps, s->tap_n, s->tap_pos0, s->pos, from, to, err);
}

bool ink2_seq_seed_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                       char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (f && f->df)
    return ink2_df_seed_all(f, s, from, to, lanes, err);
  if (!f || !f->mtp || !s || !from || !to || !lanes || lanes > INK2_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past INK2_MAX_RUNS");

  Ink2Seq *as[INK2_MAX_RUNS];
  int32_t af[INK2_MAX_RUNS], at_to[INK2_MAX_RUNS];
  uint32_t an[INK2_MAX_RUNS], active = 0;
  uint64_t total64 = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!mtp_seed_check_one(f, s[i], from[i], to[i], err))
      return false;
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    if (from[i] < to[i])
    {
      as[active] = s[i], af[active] = from[i], at_to[active] = to[i];
      an[active] = (uint32_t)(to[i] - from[i]);
      total64 += an[active++];
    }
  }
  if (!active)
    return true;
  if (total64 > f->max_tokens)
  {
    for (uint32_t i = 0; i < active; i++)
      if (!ink2_seq_seed(f, as[i], af[i], at_to[i], err))
        return false;
    return true;
  }

  const Ink2Mtp *m = f->mtp;
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, KV = kvw(m), KH = (uint32_t)m->n_kv_heads, K = (uint32_t)m->n_taps;
  const uint32_t total = (uint32_t)total64;
  const float *src0 = d->taps + ((uint64_t)as[0]->tap_row0 + (uint32_t)(af[0] - as[0]->tap_pos0)) * K * C;
  bool contig = true;
  for (uint32_t i = 0, off = 0; i < active; i++)
  {
    const float *srci = d->taps + ((uint64_t)as[i]->tap_row0 + (uint32_t)(af[i] - as[i]->tap_pos0)) * K * C;
    if (srci != src0 + (uint64_t)off * K * C)
      contig = false;
    off += an[i];
  }
  const uint64_t seed_end =
      gpu_arena_align((uint64_t)((uint8_t *)d->vctx - (uint8_t *)f->scratch) + (uint64_t)f->max_tokens * KV * 4);
  const uint64_t gather_bytes = (uint64_t)total * K * C * 4;
  if (!contig && seed_end + gather_bytes > f->scratch_bytes)
  {
    for (uint32_t i = 0; i < active; i++)
      if (!ink2_seq_seed(f, as[i], af[i], at_to[i], err))
        return false;
    return true;
  }
  if (!overflow_settle(&d->ovf, err))
    return false;

  const float *taps = src0;
  if (!contig)
  {
    float *dst = (float *)((uint8_t *)f->scratch + seed_end);
    for (uint32_t i = 0, off = 0; i < active; off += an[i], i++)
    {
      const float *srci = d->taps + ((uint64_t)as[i]->tap_row0 + (uint32_t)(af[i] - as[i]->tap_pos0)) * K * C;
      if (hipMemcpyAsync(dst + (uint64_t)off * K * C, srci, (uint64_t)an[i] * K * C * 4, hipMemcpyDeviceToDevice,
                         f->st) != hipSuccess)
      {
        (void)gpu_stream_drain(f->st);
        return osmos_fail(err, "a GPU call failed (the drafter's taps)");
      }
    }
    taps = dst;
  }

  int32_t new_mfrom[INK2_MAX_RUNS];
  for (uint32_t i = 0; i < active; i++)
    new_mfrom[i] = (af[i] > as[i]->mend || af[i] < as[i]->mfrom) ? af[i] : as[i]->mfrom;

  bool ok = true;
  for (int l = 0; ok && l < m->n_layers; l++)
  {
    const Ink2MtpLayer *L = &m->layer[l];
    const uint32_t type = ink2_type(L->k_ctx), cols = (uint32_t)L->k_ctx->dims[0], r0 = (uint32_t)L->k_ctx->dims[1],
                   r1 = (uint32_t)L->v_ctx->dims[1];
    const bool mm = ink2_mm_takes(f, type, r0, cols) && ink2_type(L->v_ctx) == type &&
                    (uint32_t)L->v_ctx->dims[0] == cols && ink2_mm_takes(f, type, r1, cols);
    const bool x16_ok = mm && total <= f->x16_rows;
    ok = ink2_mtp_mix(taps, K, d->alpha + (size_t)l * K, total, C, d->mix, f->st);
    if (x16_ok)
      ok = ok && ops_rms_x16(d->mix, C, C, d->dflare[l], m->eps, total, NULL, C, f->x16, d->overflow, f->st) &&
           mm_tokens_x16(type, d->wkc[l], r0, d->kctx, r0, d->wvc[l], r1, d->vctx, r1, cols, f->x16, total, f->st);
    else
      ok = ok && ops_rms(d->mix, C, C, d->dflare[l], m->eps, total, d->mix, C, f->st) &&
           (mm ? mm_tokens(type, d->wkc[l], r0, d->kctx, r0, d->wvc[l], r1, d->vctx, r1, cols, d->mix, cols, total,
                           f->x16, d->overflow, false, f->st)
               : ink2_mv(L->k_ctx, d->wkc[l], d->mix, total, d->kctx, f->st) &&
                     ink2_mv(L->v_ctx, d->wvc[l], d->mix, total, d->vctx, f->st));
    if (!ok)
      break;
    if (m->local[l])
    {
      for (uint32_t i0 = 0, t0 = 0; ok && i0 < active; i0 += Q4X_DF_RING_RUNS)
      {
        Q4xDfRingRun rr[Q4X_DF_RING_RUNS];
        const uint32_t cnt = active - i0 < Q4X_DF_RING_RUNS ? active - i0 : Q4X_DF_RING_RUNS;
        for (uint32_t j = 0; j < cnt; j++)
        {
          const uint32_t i = i0 + j;
          rr[j] = (Q4xDfRingRun){(float *)as[i]->mk[l], (float *)as[i]->mv[l], as[i]->mrows[l], t0, an[i], af[i]};
          t0 += an[i];
        }
        ok = q4x_df_k_rms_rope_ring_f16(rr, cnt, d->kctx, d->vctx, KH, KV, d->k_norm_ctx[l], m->eps, m->rope_base,
                                        d->overflow, f->st);
      }
    }
    else
    {
      Ink2MtpPagedRun pr[INK2_MAX_RUNS];
      for (uint32_t i = 0, t0 = 0; i < active; t0 += an[i], i++)
        pr[i] = (Ink2MtpPagedRun){f->mk_pool[l], f->mv_pool[l], as[i]->kv.d_pages, t0, an[i], af[i]};
      ok = ink2_mtp_k_rms_rope_paged_runs(pr, active, KV_PAGE_TOKENS, d->kctx, d->vctx, KH, KV, d->k_norm_ctx[l],
                                          m->eps, m->rope_base, d->overflow, f->st);
    }
  }
  for (uint32_t i = 0, off = 0; ok && i < active; off += an[i], i++)
    ok = hipMemcpyAsync(as[i]->mlast, taps + (uint64_t)(off + an[i] - 1) * K * C, (uint64_t)K * C * 4,
                        hipMemcpyDeviceToDevice, f->st) == hipSuccess;
  f->st_busy = true;
  ok = ok && gpu_stream_wait(d->ev, f->st, total <= INK2_SPIN_TOKENS);
  if (ok)
    f->st_busy = false;
  if (!ok || *d->pin_overflow)
  {
    const bool ovf = ok && *d->pin_overflow;
    if (!ok && gpu_stream_drain(f->st))
      f->st_busy = false;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&d->ovf, rerr);
    /* ring/KV writes may have partially clobbered live context: invalidate until cleanly re-seeded */
    for (uint32_t i = 0; i < active; i++)
      as[i]->mfrom = as[i]->mend = 0, as[i]->mlast_ok = false;
    return osmos_fail(err, ovf ? "the drafter's context past f16's range" : "a GPU call failed (the drafter's context)");
  }
  for (uint32_t i = 0; i < active; i++)
    as[i]->mfrom = new_mfrom[i], as[i]->mend = at_to[i], as[i]->mlast_ok = true;
  return true;
}

bool ink2_seq_seed(Ink2Forward *f, Ink2Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return ink2_seq_seed_all(f, &s, &from, &to, 1, err);
}

static bool layer(Ink2Forward *f, Ink2Seq *const *s, uint32_t lanes, int l, uint32_t B)
{
  const Ink2Mtp *m = f->mtp;
  const Ink2MtpLayer *L = &m->layer[l];
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, KV = kvw(m), Q = qw(m), H = (uint32_t)m->n_heads,
                 KH = (uint32_t)m->n_kv_heads, F = (uint32_t)m->ff, n = lanes * B, x16_max = mtp_x16_rows(f);
  const uint32_t q_type = ink2_type(L->q);
  const bool qkv_mm = ink2_mm_takes(f, q_type, Q, C) && ink2_type(L->k) == q_type && ink2_mm_takes(f, q_type, KV, C) &&
                      ink2_type(L->v) == q_type && ink2_mm_takes(f, q_type, KV, C) && n <= x16_max;
  const bool qkv_batch = qkv_mm && n <= MM_BATCH_TOKENS;
  const bool use_add_rms = C <= OPS_RMS_ADD_MAX_DIM;
  bool ok = true;
  bool held = false, att = false, post = false, act = false;
  if (l == 0)
  {
    /* d->res already holds layer-0 embedded anchor + mask rows directly */
    ok = qkv_mm ? ops_rms_x16(d->res, C, C, d->in_norm[l], m->eps, n, NULL, C, d->x16, d->overflow, f->st)
                : ops_rms(d->res, C, C, d->in_norm[l], m->eps, n, d->nrm, C, f->st);
    held = qkv_mm;
  }
  else if (use_add_rms)
  {
    ok = qkv_mm ? ops_rms_add_rms_x16(d->res, d->ob, NULL, d->in_norm[l], m->eps, C, n, NULL, d->x16, d->overflow, f->st)
                : ops_rms_add_rms(d->res, d->ob, NULL, d->in_norm[l], m->eps, C, n, d->nrm, f->st);
    held = qkv_mm;
  }
  else
  {
    ok = ink2_axpy(d->res, d->ob, (uint64_t)n * C, 1.0f, f->st) &&
         (qkv_mm ? ops_rms_x16(d->res, C, C, d->in_norm[l], m->eps, n, NULL, C, d->x16, d->overflow, f->st)
                 : ops_rms(d->res, C, C, d->in_norm[l], m->eps, n, d->nrm, C, f->st));
    held = qkv_mm;
  }
  if (qkv_batch)
  {
    const MmPart parts[3] = {{d->wq[l], Q, d->x16, d->q, Q},
                             {d->wk[l], KV, d->x16, d->kb, KV},
                             {d->wv[l], KV, d->x16, d->vb, KV}};
    ok = ok && mm_batch(q_type, C, parts, 3, n, f->st);
  }
  else
  {
    ok = ok && dmat(f, L->q, d->wq[l], d->q, NULL, NULL, NULL, d->nrm, n, &held) &&
         dmat(f, L->k, d->wk[l], d->kb, L->v, d->wv[l], d->vb, d->nrm, n, &held);
  }
  ok = ok && q4x_df_qk_rms_rope(d->q, d->kb, n, H, KH, Q, KV, d->q_norm[l], d->k_norm[l], m->eps, d->pos, 0,
                                m->rope_base, f->st);
  AttnStep ast[INK2_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
  {
    const int32_t pos = s[i]->pos;
    int32_t from = s[i]->mfrom;
    if (m->local[l] && (int64_t)pos - from > (int64_t)s[i]->mrows[l])
      from = pos - (int32_t)s[i]->mrows[l];
    const uint64_t r0 = (uint64_t)i * B;
    ast[i] = (AttnStep){.q = d->q + r0 * Q,
                        .n_tok = B,
                        .pos0 = (uint32_t)pos,
                        .out = d->att + r0 * Q,
                        .keys = {.k = m->local[l] ? s[i]->mk[l] : f->mk_pool[l],
                                 .v = m->local[l] ? s[i]->mv[l] : f->mv_pool[l],
                                 .key0 = (uint32_t)from,
                                 .own_k = d->kb + r0 * KV,
                                 .own_v = d->vb + r0 * KV,
                                 .block_table = m->local[l] ? NULL : s[i]->kv.d_pages}};
  }
  ok = ok && attn_core_run_many(d->attn[l], ast, lanes, f->st) &&
       dmat(f, L->o, d->wo[l], d->ob, NULL, NULL, NULL, d->att, n, &att);

  const uint32_t g_type = ink2_type(L->gate);
  const bool ffn_mm = ink2_mm_takes(f, g_type, F, C) && ink2_type(L->up) == g_type && ink2_mm_takes(f, g_type, F, C) &&
                      n <= x16_max;
  if (use_add_rms)
    ok = ok && (ffn_mm ? ops_rms_add_rms_x16(d->res, d->ob, NULL, d->post_norm[l], m->eps, C, n, NULL, d->x16,
                                             d->overflow, f->st)
                       : ops_rms_add_rms(d->res, d->ob, NULL, d->post_norm[l], m->eps, C, n, d->nrm, f->st));
  else
    ok = ok && ink2_axpy(d->res, d->ob, (uint64_t)n * C, 1.0f, f->st) &&
         (ffn_mm ? ops_rms_x16(d->res, C, C, d->post_norm[l], m->eps, n, NULL, C, d->x16, d->overflow, f->st)
                 : ops_rms(d->res, C, C, d->post_norm[l], m->eps, n, d->nrm, C, f->st));
  post = ffn_mm;
  ok = ok && dmat(f, L->gate, d->wgate[l], d->g, L->up, d->wup[l], d->u, d->nrm, n, &post);

  const uint32_t down_type = ink2_type(L->down);
  const bool down_mm = ink2_mm_takes(f, down_type, C, F) && n <= x16_max && F % MM_TILE == 0;
  if (down_mm)
  {
    const Q4xX16 side = {d->x16, d->overflow, F, 0};
    ok = ok && q4x_swiglu(d->g, d->u, (uint64_t)n * F, d->g, &side, f->st);
    act = true;
  }
  else
  {
    ok = ok && q4x_swiglu(d->g, d->u, (uint64_t)n * F, d->g, NULL, f->st);
  }
  return ok && dmat(f, L->down, d->wdown[l], d->ob, NULL, NULL, NULL, d->g, n, &act);
}

bool ink2_seq_draft_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                        float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                        char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (f && f->df)
    return ink2_df_draft_all(f, s, y, lanes, max, conf_min, cum_min, drafts, conf, stride, counts, err);
  if (!f || !f->mtp || !s || !y || !counts || !lanes || lanes > INK2_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, no sequences or room, or not 1 .. INK2_DRAFT_LANES of them");
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "a sequence of another forward");
    if (s[i]->failed)
      return osmos_fail(err, "a sequence after a failed step: load it, or make another");
    if (y[i] < 0 || y[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "a token not of the vocabulary");
    if (s[i]->mend != s[i]->pos || s[i]->mfrom >= s[i]->mend || !s[i]->mlast_ok)
      return osmos_fail(err, "the drafter's context not seeded to the sequence's position");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
  }
  memset(counts, 0, (size_t)lanes * sizeof *counts);
  if (!overflow_settle(&f->md.ovf, err))
    return false;
  const Ink2Mtp *m = f->mtp;
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, B = (uint32_t)m->block, R = (uint32_t)m->rank, K = (uint32_t)m->n_taps,
                 VR = (uint32_t)f->w->output->dims[1], V = (uint32_t)f->w->geo.n_vocab, n = lanes * B;
  const uint32_t cap_max = max < B - 1 ? max : B - 1;
  uint32_t lane_cap[INK2_DRAFT_LANES], steps = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    const uint32_t room = (uint32_t)s[i]->pos + 1 < f->max_ctx ? f->max_ctx - 1 - (uint32_t)s[i]->pos : 0;
    lane_cap[i] = room < cap_max ? room : cap_max;
    if (lane_cap[i] > steps)
      steps = lane_cap[i];
  }
  if (!steps)
    return true;
  /* Coherent mapped d->pin_pos / d->pin_y: visible directly to GPU as d->pos / d->prev without H2D copies */
  fill_lane_positions(f, s, lanes, B);
  memcpy(d->pin_y, y, (size_t)lanes * 4);
  /* Write embedded anchors + mask directly into d->res (eliminates layer-0 D2D copy) */
  bool ok = ops_embed(f->w->embed->type, f->embed, C, d->prev, lanes, 1, d->nrm, f->st) &&
            ops_rms(d->nrm, C, C, f->embed_norm, f->w->geo.rms_eps, lanes, d->res, B * C, f->st) &&
            ink2_mtp_fill_mask(d->res, d->mask, lanes, B, C, f->st);
  for (int l = 0; ok && l < m->n_layers; l++)
    ok = layer(f, s, lanes, l, B);
  const float *mlasts[INK2_DRAFT_LANES];
  for (uint32_t i = 0; i < lanes; i++)
    mlasts[i] = s[i]->mlast;
  const bool use_add_rms = C <= OPS_RMS_ADD_MAX_DIM;
  ok = ok && (use_add_rms ? ops_rms_add_rms(d->res, d->ob, NULL, d->norm, m->eps, C, n, d->nrm, f->st)
                          : (ink2_axpy(d->res, d->ob, (uint64_t)n * C, 1.0f, f->st) &&
                             ops_rms(d->res, C, C, d->norm, m->eps, n, d->nrm, C, f->st))) &&
       ink2_mtp_mix_ptrs(mlasts, lanes, K, d->alpha + (size_t)m->n_layers * K, C, d->f_rnn, f->st) &&
       ops_rms(d->f_rnn, C, C, d->m_dflare, m->eps, lanes, d->f_rnn, C, f->st);

  const uint32_t out_type = ink2_mat_type(f, f->w->output);
  const bool head_mm = ink2_mm_takes(f, out_type, VR, C);
  const uint32_t base_row = head_mm ? (V + MM_TILE - 1u) / MM_TILE * MM_TILE : V;
  const uint32_t ns = lanes * steps;
  if (head_mm && ns <= mtp_x16_rows(f))
  {
    ok = ok && ink2_mtp_pack_hf_x16(d->nrm, d->f_rnn, lanes, B, steps, C, d->hf, NULL, d->x16, d->overflow, f->st) &&
         mm_tokens_x16(out_type, f->output, base_row, d->base, base_row, NULL, 0, NULL, 0, C, d->x16, ns, f->st);
  }
  else
  {
    ok = ok && ink2_mtp_pack_hf(d->nrm, d->f_rnn, lanes, B, steps, C, d->hf, d->x, f->st) &&
         (head_mm ? mm_tokens(out_type, f->output, base_row, d->base, base_row, NULL, 0, NULL, 0, C, d->x, C, ns,
                              d->x16, d->overflow, false, f->st)
                  : mv_strided(out_type, f->output, V, C, d->x, C, ns, d->base, V, f->st));
  }
  ok = ok && mv_strided(QTYPE_F32, d->w_hf, 3 * R, 2 * C, d->hf, 2 * C, ns, d->inv, 3 * R, f->st) &&
       hipMemsetAsync(d->state, 0, (uint64_t)lanes * R * 4, f->st) == hipSuccess;

  const bool fused_step = R <= INK2_MTP_STEP_MAX_RANK && (2u * R) % 8u == 0u;
  const bool fused_fold = R <= INK2_MTP_FOLD_MAX_RANK && R % 32u == 0u && lanes <= INK2_DRAFT_LANES;
  for (uint32_t st = 0; ok && st < steps; st++)
  {
    const int32_t *prev = st ? d->ids + st - 1 : d->prev;
    const uint32_t pstride = st ? B : 1;
    const float *inv_st = d->inv + (uint64_t)st * 3 * R;
    if (fused_step)
    {
      const float *s_in = (st & 1u) ? d->vec : d->state;
      float *s_out = (st & 1u) ? d->state : d->vec;
      ok = ink2_mtp_markov_step_many(s_in, d->w1, prev, pstride, d->w_sp, inv_st, steps * 3 * R, d->rnn_b, lanes, R,
                                     s_out, d->latent, f->st);
    }
    else
    {
      ok = ink2_mtp_markov_in_many(d->state, d->w1, prev, pstride, lanes, R, d->vec, f->st) &&
           mv_run(QTYPE_F32, d->w_sp, 3 * R, 2 * R, d->vec, lanes, d->p, f->st) &&
           ink2_mtp_markov_gru_many(d->p, inv_st, steps * 3 * R, d->rnn_b, lanes, R, d->state, d->latent, f->st);
    }
    if (fused_fold)
      ok = ok && ink2_mtp_fold_pick_many(d->fold, d->latent, R, d->base + (uint64_t)st * base_row, steps * base_row,
                                         d->fold_b, f->w->geo.logit_softcap, V, lanes, d->lg, d->ids + st, B,
                                         d->probs + st, B, f->st);
    else
      ok = ok && mv_run(QTYPE_Q8_0, d->fold, V, R, d->latent, lanes, d->corr, f->st) &&
           ink2_mtp_markov_pick_many(d->base + (uint64_t)st * base_row, steps * base_row, d->corr, V, d->fold_b,
                                     f->w->geo.logit_softcap, V, lanes, d->lg, d->ids + st, B, d->probs + st, B, f->st);
  }
  f->st_busy = true;
  ok = ok && gpu_stream_wait(d->ev, f->st, true);
  if (ok)
    f->st_busy = false;
  if (!ok)
  {
    if (gpu_stream_drain(f->st))
      f->st_busy = false;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&d->ovf, rerr);
    return osmos_fail(err, "a GPU call failed (a draft)");
  }
  if (*d->pin_overflow)
  {
    for (uint32_t i = 0; i < lanes; i++)
      counts[i] = 0;
    return overflow_reset(&d->ovf, err);
  }
  for (uint32_t i = 0; i < lanes; i++)
  {
    float cum = 1.0f;
    int k = 0;
    for (; k < (int)lane_cap[i]; k++)
    {
      const int32_t tok = d->pin_ids[i * B + k];
      const float prob = d->pin_probs[i * B + k];
      if (tok < 0 || tok >= (int32_t)V || !draft_accept(prob, conf_min, cum_min, &cum))
        break;
      drafts[(uint64_t)i * stride + k] = tok, conf[(uint64_t)i * stride + k] = prob;
    }
    counts[i] = k;
  }
  return true;
}

int ink2_seq_draft(Ink2Forward *f, Ink2Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                   float *conf, char err[OSMOS_ERR])
{
  int n = 0;
  return ink2_seq_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &n, err) ? n : -1;
}
