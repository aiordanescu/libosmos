/* Mistral 5 inline MoE MTP KV-only batched seeding from the trunk's last step hiddens (osmos/m5/forward.h) */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

static bool zero_paged(void *slab, const int32_t *pages, uint64_t row_bytes, uint64_t a, uint64_t b, void *st)
{
  while (a < b)
  {
    const uint64_t pg = a / KV_PAGE_TOKENS, off = a % KV_PAGE_TOKENS;
    const uint64_t n = b - a < KV_PAGE_TOKENS - off ? b - a : KV_PAGE_TOKENS - off;
    if (pages[pg] < 0)
      return false;
    uint8_t *at = (uint8_t *)slab + ((uint64_t)pages[pg] * KV_PAGE_TOKENS + off) * row_bytes;
    if (hipMemsetAsync(at, 0, n * row_bytes, (hipStream_t)st) != hipSuccess)
      return false;
    a += n;
  }
  return true;
}

/* n positions' ring rows: the hiddens copied, the draft head's picks made from the step's logits while they are still the
   step's (a draft writes over them), or copied where the target's screening made them. row: each one's row of the step */
static bool save_tail(M5Forward *f, const M5TailCopy *h, uint8_t *const *at, const uint32_t *row, uint32_t n)
{
  if (!m5_copy_rows(h, n, (uint32_t)f->w->geo.n_embd, f->st))
    return false;
  if (!f->mtp_bands)
    return true;
  M5TailCopy made[M5_TAIL_BATCH_MAX];
  BandsPick pick[M5_TAIL_BATCH_MAX];
  uint32_t nm = 0, np = 0;
  for (uint32_t i = 0; i < n; i++)
  {
    const uint8_t *best = NULL;
    const float *y = NULL; /* (no row kept: every band's first id) */
    if (row[i] < f->rows && f->slot[row[i]] >= 0 && !m5_head_picks(f, (uint32_t)f->slot[row[i]], &y, &best))
      return false;
    if (best)
      made[nm++] = (M5TailCopy){(float *)at[i], (const float *)best};
    else
      pick[np++] = (BandsPick){y, at[i]};
  }
  return (!nm || m5_copy_rows(made, nm, f->mtp_bands / (uint32_t)M5_F, f->st)) &&
         (!np || bands_pick(pick, np, (uint32_t)f->w->geo.n_vocab, f->mtp_prefix, f->st));
}
_Static_assert(M5_TAIL_BATCH_MAX <= BANDS_MAX_ROWS, "a tail batch's picks in one launch");

/* Overwrite seeded token embeddings in f->mtp_tmp with the last step's vision rows (matching mtp.py) */
static bool apply_seed_spans(M5Forward *f, M5Seq *const *seqs, const int32_t *pstart, const int32_t *to, uint32_t ntodo)
{
  if (!f->last_n_spans)
    return true;
  const uint64_t D = (uint64_t)f->w->geo.n_embd;
  uint64_t off = 0;
  for (uint32_t i = 0; i < ntodo; i++)
  {
    const M5Seq *s = seqs[i];
    const int32_t ps = pstart[i], pe = to[i];
    if (ps >= pe)
      continue;
    for (uint32_t k = 0; k < f->last_n_spans; k++)
    {
      const M5StepSpan *sp = &f->last_spans[k];
      if (!sp->n || sp->t < s->step_off || sp->t >= s->step_off + s->step_n)
        continue;
      const int64_t s0 = (int64_t)s->step_pos0 + (int64_t)(sp->t - s->step_off), s1 = s0 + sp->n;
      const int64_t a = s0 > ps ? s0 : ps, b = s1 < pe ? s1 : pe;
      if (a < b && !m5_d2d(f->mtp_tmp + (off + (uint64_t)(a - ps)) * D, f->vis_dev + (sp->vis_off + (uint64_t)(a - s0)) * D,
                           (uint64_t)(b - a) * D * M5_F, f->st))
        return false;
    }
    off += (uint64_t)(pe - ps);
  }
  return true;
}

/* KV-only MTP seeding pass: computes [norm_e(e), norm_h(h)] -> mtp_linear -> attn_norm -> K, V, ix_k -> MTP KV pool!
   Skips attention Q@K^T, o_proj, and MoE (0-ULP exact for all downstream drafts; never touches f->h_out) */
static bool mtp_seed_kv(M5Forward *f, M5Seq *const *seqs, const int32_t *pstart, const int32_t *to, uint32_t ntodo,
                        uint32_t n_seqs_kv, uint32_t total_kv, bool read)
{
  const M5Geometry *g = &f->w->geo;
  const M5MtpLayer *M = &f->w->mtp;
  const M5MtpF32 *F = &f->mf;
  const uint32_t D = (uint32_t)g->n_embd, HD = (uint32_t)g->head_dim, ID = (uint32_t)g->ix_dim;

  f->x16 = f->x16_mtp;
  const uint32_t lint = m5_type(f, M->linear), dkt = m5_type(f, M->dsa.k);
  const bool lin_side = read && total_kv <= f->x16_tokens && m5_mm_known(lint) && mm_fits(lint, D, 2u * D);
  const Q4xX16 s_cat = {f->x16_mtp, f->overflow, 2u * D, 0};
  bool cat_ready = lin_side;

  const bool dsa_side = read && total_kv <= f->x16_tokens && m5_mm_known(dkt) && mm_fits(dkt, HD, D);
  bool dsa_ready = dsa_side;
  const M5DsaBatch db = {.n_seqs = n_seqs_kv, .n_tokens = total_kv, .page_shift = KV_PAGE_SHIFT,
                         .kv_page_stride = f->mtp_kv_page_stride, .ix_page_stride = f->ix_page_stride,
                         .kv_base = f->mtp_kv_pool, .ix_base = f->mtp_ix_pool, .seq_of = f->seq_of,
                         .pos_of = f->pos_of, .pages = f->d_pages};

  bool ok = ops_embed(f->w->embed->type, m5_dev(f, f->w->embed), D, f->tok, total_kv, 1u, f->mtp_tmp, f->st) &&
            apply_seed_spans(f, seqs, pstart, to, ntodo) &&
            ops_rms(f->mtp_tmp, D, D, F->norm_e, g->rms_eps, total_kv, f->mtp_e, D, f->st) &&
            ops_rms(f->mtp_x, D, D, F->norm_h, g->rms_eps, total_kv, f->mtp_h, D, f->st) &&
            m5_concat2(f->mtp_e, f->mtp_h, total_kv, D, f->mtp_cat, lin_side ? &s_cat : NULL, f->st) &&
            m5_mat_on(f, M->linear, D, f->mtp_x, f->mtp_cat, 2u * D, total_kv, read, &cat_ready);
  f->x16 = f->x16_dsa;
  ok = ok &&
       (dsa_side ? ops_rms_x16(f->mtp_x, D, D, F->attn_norm, g->rms_eps, total_kv, f->xn, D, f->x16_dsa, f->overflow,
                               f->st)
                 : ops_rms(f->mtp_x, D, D, F->attn_norm, g->rms_eps, total_kv, f->xn, D, f->st)) &&
       m5_mat_pair(f, M->dsa.k, HD, f->dsa_k, M->dsa.v, HD, f->dsa_v, f->xn, D, total_kv, read, &dsa_ready) &&
       m5_mat_on(f, M->dsa.ix_k, ID, f->dsa_ik, f->xn, D, total_kv, read, &dsa_ready) &&
       m5_dsa_kv_store(&db, f->dsa_k, f->dsa_v, HD, f->mtp_kv_fmt, f->st) &&
       m5_dsa_ix_k_store(&db, f->dsa_ik, F->ix_k_norm_w, F->ix_k_norm_b, g->ix_eps, ID, f->st);
  return ok;
}

bool m5_mtp_seed_all(M5Forward *f, M5Seq *const *seqs, const int32_t *from, const int32_t *to, uint32_t n_seqs,
                     char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->has_mtp || !seqs || !from || !to || !n_seqs || n_seqs > M5_MAX_RUNS)
    return osmos_fail(err, "m5_mtp_seed_all: invalid arguments or MTP disabled");
  if (!overflow_settle(&f->ovf, err))
    return false;

  M5Seq *todo[M5_MAX_RUNS];
  int32_t t_from[M5_MAX_RUNS], t_ps[M5_MAX_RUNS], t_to[M5_MAX_RUNS];
  uint32_t ntodo = 0;
  for (uint32_t i = 0; i < n_seqs; i++)
  {
    M5Seq *s = seqs[i];
    if (!s || s->f != f)
      return osmos_fail(err, "m5_mtp_seed_all: invalid sequence");
    if (s->broken)
      return osmos_fail(err, "m5_mtp_seed_all: broken sequence");
    for (uint32_t j = 0; j < i; j++)
      if (seqs[j] == s)
        return osmos_fail(err, "m5_mtp_seed_all: duplicate sequence");
    if (!s->step_n || s->step_id != f->step_id)
      return osmos_fail(err, "m5_mtp_seed_all: seed must immediately follow the sequence's step");
    if (from[i] < s->step_pos0 || from[i] >= to[i] || to[i] > s->step_pos0 + (int32_t)s->step_n || to[i] > s->pos)
      return osmos_fail(err, "m5_mtp_seed_all: range outside sequence's last step");
    if (s->mtp_seed_step == f->step_id && s->mtp_pend_pos == to[i] - 1 && s->mtp_pos == to[i] - 1 &&
        s->mtp_seed_from >= 0 && from[i] >= s->mtp_seed_from)
      continue; /* idempotent retry */
    todo[ntodo] = s, t_from[ntodo] = from[i], t_ps[ntodo] = from[i] == 0 ? 1 : from[i], t_to[ntodo] = to[i], ntodo++;
  }
  if (!ntodo)
    return true;

  const M5Geometry *g = &f->w->geo;
  const uint64_t D = (uint64_t)g->n_embd;
  const uint64_t mtp_kv_row = (uint64_t)m5_kv_row_bytes(f->mtp_kv_fmt, (uint32_t)g->head_dim);
  bool ok = true;
  uint32_t kv_seq = 0, off = 0;
  M5TailCopy seed_cp[M5_TAIL_BATCH_MAX];
  uint32_t n_seed_cp = 0;
  for (uint32_t i = 0; ok && i < ntodo; i++)
  {
    M5Seq *s = todo[i];
    const int32_t ps = t_ps[i], pe = t_to[i];
    if (ps >= pe)
      continue;
    const uint32_t cnt = (uint32_t)(pe - ps);
    const uint32_t at = (uint32_t)(ps - s->step_pos0);
    /* an unseeded gap (spec=0 -> spec=1 mid-conversation) keeps drafting: zero it (shared pages never expose another
       lane's KV) and draft from there - the drafts are only proposals, verify keeps the output exact */
    if (ps - 1 > s->mtp_pos)
      ok = zero_paged(f->mtp_kv_pool, s->kv.h_pages, mtp_kv_row, (uint64_t)s->mtp_pos, (uint64_t)(ps - 1), f->st) &&
           zero_paged(f->mtp_ix_pool, s->kv.h_pages, M5_IX_FP8_BYTES, (uint64_t)s->mtp_pos, (uint64_t)(ps - 1), f->st);
    memcpy(f->pin_tok + off, f->last_tok + s->step_off + at, (size_t)cnt * 4);
    f->pin_pages[kv_seq] = s->kv.d_pages;
    for (uint32_t k = 0; k < cnt; k++)
      f->pin_seq_of[off + k] = kv_seq, f->pin_pos_of[off + k] = (uint32_t)(ps - 1 + (int32_t)k);
    /* Assemble h_{p-1} rows into f->mtp_x (never modifies f->h_out!) */
    const float *step_h = f->h_out + (uint64_t)s->step_off * D;
    float *dst = f->mtp_x + (uint64_t)off * D;
    if (ok && at > 0)
      ok = m5_d2d(dst, step_h + (uint64_t)(at - 1u) * D, (uint64_t)cnt * D * M5_F, f->st);
    else if (ok)
    {
      /* h_{ps-1}: the ring's row when it holds ps - 1, else zero (the gap above) */
      const bool held = s->mtp_pend_pos == ps - 1 && s->mtp_pend_slot[(uint32_t)(ps - 1) % M5_RING_SLOTS] == ps - 1;
      if (held)
      {
        seed_cp[n_seed_cp++] = (M5TailCopy){dst, m5_mtp_slot_h(s, ps - 1)};
        if (n_seed_cp == M5_TAIL_BATCH_MAX)
          ok = m5_copy_rows(seed_cp, n_seed_cp, (uint32_t)D, f->st), n_seed_cp = 0;
      }
      else
        ok = hipMemsetAsync(dst, 0, D * M5_F, (hipStream_t)f->st) == hipSuccess;
      if (ok && cnt > 1u)
        ok = m5_d2d(dst + D, step_h, (uint64_t)(cnt - 1u) * D * M5_F, f->st);
    }
    off += cnt, kv_seq++;
  }
  if (ok && n_seed_cp > 0)
    ok = m5_copy_rows(seed_cp, n_seed_cp, (uint32_t)D, f->st);
  const bool read = f->last_read;
  bool launched = (off > 0);
  if (ok && off > 0)
    ok = m5_ctrl_sync(f) && mtp_seed_kv(f, todo, t_ps, t_to, ntodo, kv_seq, off, read);
  /* Save up to M5_RING_SLOTS tail trunk hiddens into each sequence's ring in batched GPU launches */
  M5TailCopy tail_batch[M5_TAIL_BATCH_MAX];
  uint8_t *tail_at[M5_TAIL_BATCH_MAX];
  uint32_t tail_row[M5_TAIL_BATCH_MAX];
  uint32_t n_tail = 0;
  for (uint32_t i = 0; ok && i < ntodo; i++)
  {
    const M5Seq *s = todo[i];
    const int32_t tail_end = t_to[i];
    const int32_t tail_lo = tail_end - (int32_t)M5_RING_SLOTS > t_from[i] ? tail_end - (int32_t)M5_RING_SLOTS : t_from[i];
    for (int32_t p = tail_lo; ok && p < tail_end; p++)
    {
      const uint32_t row = s->step_off + (uint32_t)(p - s->step_pos0);
      tail_at[n_tail] = m5_mtp_slot_at(s, p), tail_row[n_tail] = row;
      tail_batch[n_tail++] = (M5TailCopy){m5_mtp_slot_h(s, p), f->h_out + (uint64_t)row * D};
      if (n_tail == M5_TAIL_BATCH_MAX)
      {
        ok = save_tail(f, tail_batch, tail_at, tail_row, n_tail);
        launched = true, n_tail = 0;
      }
    }
  }
  if (ok && n_tail > 0)
  {
    ok = save_tail(f, tail_batch, tail_at, tail_row, n_tail);
    launched = true;
  }
  if (launched)
    f->stream_idle = false;
  bool drained = !launched || gpu_stream_wait(f->wait_ev, f->st, !read);
  if (!drained)
    drained = gpu_stream_drain(f->st);
  if (drained)
    f->stream_idle = true;
  ok = ok && drained;
  const int32_t over = ok ? f->pin_flags[0] : 0, fault = ok ? f->pin_flags[1] : 0;
  if (!ok || over || fault)
  {
    for (uint32_t i = 0; i < ntodo; i++)
    {
      todo[i]->mtp_pend_pos = -1, todo[i]->mtp_seed_from = -1, todo[i]->mtp_ready = false;
      for (uint32_t k = 0; k < M5_RING_SLOTS; k++)
        todo[i]->mtp_pend_slot[k] = -1;
      if (!drained)
        todo[i]->broken = true;
    }
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->ovf, rerr);
    return osmos_fail(err, "m5_mtp_seed_all: GPU seeding step failed");
  }
  for (uint32_t i = 0; i < ntodo; i++)
  {
    M5Seq *s = todo[i];
    const int32_t tail_end = t_to[i];
    const int32_t tail_lo = tail_end - (int32_t)M5_RING_SLOTS > t_from[i] ? tail_end - (int32_t)M5_RING_SLOTS : t_from[i];
    for (int32_t p = tail_lo; p < tail_end; p++)
      s->mtp_pend_slot[(uint32_t)p % M5_RING_SLOTS] = p;
    s->mtp_pend_pos = t_to[i] - 1;
    s->mtp_pos = t_to[i] - 1;
    s->mtp_seed_from = t_from[i];
    s->mtp_seed_step = f->step_id;
    s->mtp_ready = (s->mtp_pos == s->pos - 1 && s->mtp_pend_pos == s->pos - 1);
  }
  return true;
}

bool m5_mtp_seed_seq(M5Forward *f, M5Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return m5_mtp_seed_all(f, &s, &from, &to, 1u, err);
}
