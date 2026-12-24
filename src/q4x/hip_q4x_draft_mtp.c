#include <string.h>

#include "osmos/gpu/mm.h"
#include "osmos/gpu/q8.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"
#include "osmos/run/draft.h"
#include "osmos/err.h"

/* Qwen's MTP head (osmos/q4x/forward.h, q4x_mtp_seed / q4x_mtp_draft): llama.cpp's graph_mtp - h normed a stream, the
   token's embedding normed, both through eh_proj; then one attention layer and the MoE, hyper-connected; then its
   own head mixer and the main model's output */

#define F sizeof(float)

static bool copy(const Q4xForward *f, void *to, const void *from, uint64_t bytes)
{
  return hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToDevice, f->s0) == hipSuccess;
}

/* the head's tokens' embeddings into m.emb: tokens on the device in b.tok, n of them */
static bool head_emb(Q4xForward *f, uint32_t n) { return q4x_embed_rows(f, f->b.tok, n, f->m.emb); }

/* the head's input rows into b.h from m.emb (its tokens') and hin (indexed by h_idx when non-NULL), n of them */
static bool head_in(Q4xForward *f, uint32_t n, const float *hin, const int32_t *h_idx)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xMtp *mtp = f->mtp;
  Q4xBuf *b = &f->b;
  Q4xMtpBuf *m = &f->m;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const uint64_t rows = (uint64_t)n * hc;
  const bool use_side = rows <= MM_MAX_TOKENS && q4x_mm_takes(f, mtp->eh_proj, D, 2 * D, 2 * D, D);
  Q4xX16 sd;
  const Q4xX16 *side = use_side ? q4x_side(f, (uint32_t)rows, 2 * D, &sd) : NULL;
  return q4x_mtp_head_in(m->emb, (const float *)q4x_dev(f, mtp->enorm), hin, (const float *)q4x_dev(f, mtp->hnorm),
                         h_idx, n, hc, D, g->rms_eps, side ? NULL : m->join, side, f->s0) &&
         q4x_mat(f, mtp->eh_proj, D, 2 * D, m->join, 2 * D, (uint32_t)rows, b->h, D, side != NULL);
}

/* position p - 1's h for the head's first row: the pending one, or zeros. none pending is pend_pos -1, which at
   position 0 is p - 1 too: s.pend never written then (its memory not cleared), so zeros */
static bool first_h(Q4xForward *f, Q4xSeq *s, int32_t p, float *to)
{
  const uint64_t hd = (uint64_t)f->w->geo.hc * f->w->geo.n_embd * F;
  return s->pend_pos >= 0 && s->pend_pos == p - 1 ? copy(f, to, s->pend, hd)
                                                   : hipMemsetAsync(to, 0, hd, f->s0) == hipSuccess;
}

/* rows [a, b) of a paged slab of rows_per_page rows a page zeroed, on stream s0 */
static bool zero_rows(const Q4xForward *f, void *slab, const int32_t *pages, uint64_t row_bytes, uint64_t rows_per_page,
                      uint64_t a, uint64_t b)
{
  while (a < b)
  {
    const uint64_t pg = a / rows_per_page, off = a % rows_per_page;
    const uint64_t n = b - a < rows_per_page - off ? b - a : rows_per_page - off;
    if (pages[pg] < 0)
      return false;
    uint8_t *at = (uint8_t *)slab + ((uint64_t)pages[pg] * rows_per_page + off) * row_bytes;
    if (hipMemsetAsync(at, 0, n * row_bytes, f->s0) != hipSuccess)
      return false;
    a += n;
  }
  return true;
}

/* rows [z0, b) of the circular raw-key ring (ring_rows rows of Q4X_IX_DIM floats) zeroed, on stream s0 */
static bool zero_ring(const Q4xForward *f, float *ring, uint64_t ring_rows, uint64_t z0, uint64_t b)
{
  const uint64_t row_b = (uint64_t)Q4X_IX_DIM * F;
  while (z0 < b)
  {
    const uint64_t off = z0 % ring_rows;
    const uint64_t n = b - z0 < ring_rows - off ? b - z0 : ring_rows - off;
    if (hipMemsetAsync(ring + off * Q4X_IX_DIM, 0, n * row_b, f->s0) != hipSuccess)
      return false;
    z0 += n;
  }
  return true;
}

/* the head's rows below a seed's first position no seed of this conversation wrote (serve seeds a long prompt's last
   window alone) zeroed: its attention reads every position from 0, and a shared page's rows are another lane's; the
   unwritten tail of block from / ix_ratio in mixr is zeroed too so ix_pool never blends stale raw keys */
bool q4x_mtp_own_rows(Q4xForward *f, Q4xSeq *s, int32_t from)
{
  if (from <= s->mtp_own)
    return true;
  const Q4xSeqBytes sb = q4x_seq_bytes(&f->w->geo);
  const uint64_t r = (uint64_t)f->w->geo.ix_ratio, a = (uint64_t)s->mtp_own, b = (uint64_t)from;
  const uint64_t z0 = a > (b / r) * r ? a : (b / r) * r;
  return zero_rows(f, f->mkc_pool, s->kv.h_pages, sb.kv_row, KV_PAGE_TOKENS, a, b) &&
         zero_rows(f, f->mvc_pool, s->kv.h_pages, sb.kv_row, KV_PAGE_TOKENS, a, b) &&
         zero_rows(f, f->mixk_pool, s->kv.h_pages, sb.ix_block, KV_PAGE_TOKENS / r, a / r, b / r) &&
         zero_ring(f, s->mixr, Q4X_IX_RING(r), z0, b);
}

/* a seed's image rows (its step's, b.vrow) over their tokens' embeddings in m.emb: the head reads an image's position as
   the main model did (its row, not the image token's embedding) - each sequence's rows from .. to - 1 at m.emb's rows
   from the seed's offset */
static bool seed_rows(Q4xForward *f, Q4xSeq *const *s, const int32_t *from, const int32_t *to, uint32_t n)
{
  const uint64_t D = (uint64_t)f->w->geo.n_embd;
  uint64_t off = 0;
  for (uint32_t i = 0; i < n; off += (uint64_t)(to[i] - from[i]), i++)
    for (uint32_t k = 0; k < f->n_vspan; k++)
    { /* the span's tokens' positions in this sequence (its step's tokens step_t0 .. at step_pos0 ..) */
      const Q4xVspan *v = &f->vspan[k];
      if (v->t < s[i]->step_t0 || v->t >= s[i]->step_t0 + s[i]->step_n)
        continue;
      const int64_t p0 = s[i]->step_pos0 + (int64_t)(v->t - s[i]->step_t0), p1 = p0 + v->n;
      const int64_t a = p0 > from[i] ? p0 : from[i], b = p1 < to[i] ? p1 : to[i];
      if (a < b && hipMemcpyAsync(f->m.emb + (off + (uint64_t)(a - from[i])) * D, f->b.vrow + (v->row + (a - p0)) * D,
                                  (uint64_t)(b - a) * D * sizeof(float), hipMemcpyDeviceToDevice, f->s0) != hipSuccess)
        return false;
    }
  return true;
}

static bool sweep_mtp_overflow(Q4xForward *f, char err[OSMOS_ERR])
{
  if (!f->df_pin_overflow || !*f->df_pin_overflow)
    return true;
  if (!q4x_drain_streams(f))
    return osmos_fail(err, "a GPU call failed (the MTP head's overflow check)");
  if (!overflow_reset(&f->df_ovf, err))
    return false;
  df_ovf_record_overflow(&f->mtp_ovf_tr);
  if (f->df)
    df_ovf_record_overflow(&f->df_ovf_tr);
  return true;
}

static bool seed_chunk(Q4xForward *f, Q4xSeq *const *todo_s, const int32_t *todo_from, const int32_t *todo_to,
                       uint32_t ntodo, uint64_t total, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xLayer *L = &f->mtp->layer;
  Q4xMtpBuf *m = &f->m;
  const uint64_t hd = (uint64_t)g->hc * g->n_embd;
  if (!q4x_pin_wait(f))
    return osmos_fail(err, "a GPU call failed (the MTP head's seeding)");
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  Q4xCache c[Q4X_MAX_RUNS];
  bool ok = true;
  uint32_t off = 0;
  for (uint32_t i = 0; ok && i < ntodo; i++)
  {
    const uint32_t n = (uint32_t)(todo_to[i] - todo_from[i]);
    const int32_t at = todo_from[i] - todo_s[i]->step_pos0;
    const float *rows = m->hid + (uint64_t)todo_s[i]->step_row0 * hd;
    float *hin = m->hin + (uint64_t)off * hd;
    memcpy(f->b.pin_tok + off, todo_s[i]->step_tok + at, n * sizeof *f->b.pin_tok);
    ok = q4x_mtp_own_rows(f, todo_s[i], todo_from[i]);
    if (ok && at > 0)
      ok = copy(f, hin, rows + (uint64_t)(at - 1) * hd, n * hd * F);
    else if (ok)
      ok = first_h(f, todo_s[i], todo_from[i], hin) && (n == 1 || copy(f, hin + hd, rows, (n - 1) * hd * F));
    const int32_t *mp = todo_s[i]->step_mpos; /* its step's table (the step's cells' rows from step_pos0) */
    c[i] = (Q4xCache){f->mkc_pool, f->mvc_pool, f->mixk_pool, todo_s[i]->mixr, todo_s[i]->kv.d_pages, todo_from[i], off,
                      n, mp ? mp + (uint64_t)at * MROPE_AXES : NULL};
    off += n;
  }
  ok = ok && hipMemcpyAsync(f->b.tok, f->b.pin_tok, total * 4, hipMemcpyHostToDevice, f->s0) == hipSuccess &&
       q4x_pin_sent(f) && head_emb(f, (uint32_t)total) && seed_rows(f, todo_s, todo_from, todo_to, ntodo) &&
       head_in(f, (uint32_t)total, m->hin, NULL) &&
       q4x_mix(f, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, NULL, (uint32_t)total, false, true) &&
       q4x_attention_kv(f, L, c, ntodo, (uint32_t)total);
  for (uint32_t i = 0; ok && i < ntodo; i++)
  {
    const float *rows = m->hid + (uint64_t)todo_s[i]->step_row0 * hd;
    ok = copy(f, todo_s[i]->pend, rows + (uint64_t)(todo_to[i] - 1 - todo_s[i]->step_pos0) * hd, hd * F);
  }
  f->b.overflow = saved_ovf;
  if (ok)
    f->st_busy = true;
  if (!ok) /* fail closed: drain async work, reset drafter overflow, and clear pend_pos / mtp_seed_from */
  {
    (void)q4x_drain_streams(f);
    f->inj_side = false, f->moe_side = false, f->st = f->s0;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
    for (uint32_t i = 0; i < ntodo; i++)
      todo_s[i]->pend_pos = -1, todo_s[i]->mtp_seed_from = -1, todo_s[i]->mtp_seed_gen = 0;
    return osmos_fail(err, "a GPU call failed (the MTP head's seeding)");
  }
  for (uint32_t i = 0; i < ntodo; i++)
  {
    todo_s[i]->pend_pos = todo_to[i] - 1;
    todo_s[i]->mtp_own = todo_to[i] > todo_s[i]->mtp_own ? todo_to[i] : todo_s[i]->mtp_own;
    df_ovf_mark_seeded(&f->mtp_ovf_tr, &todo_s[i]->mtp_seed_gen);
  }
  return true;
}

bool q4x_mtp_seed_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *from, const int32_t *to, uint32_t runs,
                      char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->mtp || !s || !from || !to || !runs || runs > Q4X_MAX_RUNS)
    return osmos_fail(err, "no forward with an MTP head, no sequences or bounds, or past Q4X_MAX_RUNS");
  if (!overflow_settle(&f->df_ovf, err) || !sweep_mtp_overflow(f, err))
    return false;
  /* validate every lane upfront before any GPU or state mutation; skip lanes already seeded covering [from, to)
     so a per-lane retry after a batched refusal is strictly idempotent */
  Q4xSeq *todo_s[Q4X_MAX_RUNS];
  int32_t todo_from[Q4X_MAX_RUNS], todo_to[Q4X_MAX_RUNS];
  uint32_t ntodo = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no sequence, or a sequence of another forward");
    if (s[i]->broken)
      return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    if (s[i]->step_n && s[i]->step_id != f->steps)
      return osmos_fail(err, "the head's h another step's: seed right after the sequence's step (a batch of at most 64 "
                             "sequences)");
    if (!s[i]->step_n || from[i] < s[i]->step_pos0 || from[i] >= to[i] ||
        to[i] > s[i]->step_pos0 + (int32_t)s[i]->step_n || to[i] > s[i]->pos)
      return osmos_fail(err, "positions not of the sequence's last step");
    if ((uint64_t)(to[i] - from[i]) > f->max_tokens)
      return osmos_fail(err, "positions past the forward's step (max_tokens)");
    if (df_ovf_is_poisoned(&f->mtp_ovf_tr, s[i]->mtp_seed_gen))
      s[i]->pend_pos = -1, s[i]->mtp_seed_from = -1, s[i]->mtp_own = 0, s[i]->mtp_seed_gen = 0;
    if (s[i]->pend_pos == to[i] - 1 && s[i]->mtp_own >= to[i] && s[i]->mtp_seed_from >= 0 &&
        from[i] >= s[i]->mtp_seed_from)
      continue; /* already seeded covering [from, to) for this step: idempotent no-op */
    todo_s[ntodo] = s[i], todo_from[ntodo] = from[i], todo_to[ntodo] = to[i], ntodo++;
  }
  if (!ntodo)
    return true;
  /* pack multiple sequences into <= part_n chunks (matches b.part_scratch / m.hin sizing) so each chunk reads the
     MTP layer's weights once; a single sequence never appears twice in the same chunk */
  const uint32_t part_n = f->max_tokens < MM_MAX_TOKENS ? f->max_tokens : MM_MAX_TOKENS;
  Q4xSeq *cs[Q4X_MAX_RUNS];
  int32_t cf[Q4X_MAX_RUNS], ct[Q4X_MAX_RUNS], fin_from[Q4X_MAX_RUNS];
  uint32_t nc = 0;
  uint64_t ctot = 0;
  for (uint32_t i = 0; i < ntodo; i++)
  {
    for (int32_t c0 = todo_from[i]; c0 < todo_to[i];)
    {
      const uint32_t rem = (uint32_t)(todo_to[i] - c0);
      if (nc && (ctot == part_n || (rem <= part_n && ctot + rem > part_n)))
      {
        if (!seed_chunk(f, cs, cf, ct, nc, ctot, err))
          return false;
        for (uint32_t k = 0; k < nc; k++)
          if (fin_from[k] >= 0)
            cs[k]->mtp_seed_from = fin_from[k];
        nc = 0, ctot = 0;
      }
      const uint32_t take = rem <= part_n - ctot ? rem : (uint32_t)(part_n - ctot);
      const int32_t c1 = c0 + (int32_t)take;
      cs[nc] = todo_s[i], cf[nc] = c0, ct[nc] = c1;
      fin_from[nc] = c1 == todo_to[i] ? todo_from[i] : -1;
      nc++, ctot += take, c0 = c1;
      if (ctot == part_n)
      {
        if (!seed_chunk(f, cs, cf, ct, nc, ctot, err))
          return false;
        for (uint32_t k = 0; k < nc; k++)
          if (fin_from[k] >= 0)
            cs[k]->mtp_seed_from = fin_from[k];
        nc = 0, ctot = 0;
      }
    }
  }
  if (nc)
  {
    if (!seed_chunk(f, cs, cf, ct, nc, ctot, err))
      return false;
    for (uint32_t k = 0; k < nc; k++)
      if (fin_from[k] >= 0)
        cs[k]->mtp_seed_from = fin_from[k];
  }
  return true;
}

bool q4x_mtp_seed(Q4xForward *f, Q4xSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return q4x_mtp_seed_all(f, &s, &from, &to, 1, err);
}

/* a draft step's rotary tables (a vision build's): sequence i's draft token at cell pos[i] and its pooled block's
   members before it - below the sequence's position its ring's, from it the text after it (drafts are text) - into
   coherent mapped m.dpos_host / m.dpos_dev, c[i].mpos its row; none (NULL) for plain text cells */
static void draft_tables(Q4xForward *f, Q4xSeq *const *s, const int32_t *pos, uint32_t n, Q4xCache *c)
{
  if (!f->vision)
    return;
  const uint32_t ratio = f->w->geo.ix_ratio > 0 ? (uint32_t)f->w->geo.ix_ratio : 1;
  MropePos *pin = (MropePos *)f->m.dpos_host;
  uint64_t at = 0;
  for (uint32_t i = 0; i < n; i++)
  {
    const uint32_t back = (uint32_t)pos[i] % ratio;
    const int32_t c0 = pos[i] - (int32_t)back, text = mrope_text(&s[i]->mring, s[i]->pos);
    for (uint32_t k = 0; k <= back; k++)
    {
      const int32_t cell = c0 + (int32_t)k;
      if (cell < s[i]->pos)
        mrope_cells(&s[i]->mring, cell, 1, pin + at + k);
      else
        for (int a = 0; a < MROPE_AXES; a++)
          pin[at + k][a] = text + (cell - s[i]->pos);
    }
    if (!mrope_plain(pin + at, c0, back + 1))
      c[i].mpos = f->m.dpos_dev + (at + back) * MROPE_AXES;
    at += back + 1;
  }
}

/* a draft step for n sequences, row i sequence s[i]'s at position pos[i] from token tok[i] and hin[h_idx ? h_idx[i] : i]:
   each one's greatest token and its probability; b.h then holds the head's own residuals (the next draft's hin, zero
   D2D copies). sets *ovf_hit and returns false on f16 overflow (caller stops drafting cleanly without erroring) */
static bool step(Q4xForward *f, Q4xSeq *const *s, const int32_t *tok, const int32_t *pos, uint32_t n, const float *hin,
                 const int32_t *h_idx, int32_t *id, float *prob, bool *ovf_hit)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xMtp *mtp = f->mtp;
  const Q4xLayer *L = &mtp->layer;
  Q4xBuf *b = &f->b;
  Q4xMtpBuf *m = &f->m;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  const uint32_t dv = Q4X_MTP_VOCAB < V ? Q4X_MTP_VOCAB : V; /* the draft's shortlist: the vocabulary's first rows */
  *ovf_hit = false;
  Q4xCache c[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < n; i++)
    c[i] = (Q4xCache){f->mkc_pool, f->mvc_pool, f->mixk_pool, s[i]->mixr, s[i]->kv.d_pages, pos[i], i, 1, NULL};
  memcpy(m->tok_host, tok, n * sizeof *tok);
  draft_tables(f, s, pos, n, c);
  const bool use_mm_head = f->mtp_head && n > MV_MAX_TOKENS && n <= MM_MAX_TOKENS &&
                           mm_known(f->mtp_head_type) && mm_fits(f->mtp_head_type, dv, D);
  const bool head_x16 =
      use_mm_head || (!f->mtp_head && n <= MM_MAX_TOKENS && q4x_mm_takes(f, f->w->output, dv, D, D, dv));
  const bool ok =
      q4x_embed_rows(f, m->tok_dev, n, m->emb) && head_in(f, n, hin, h_idx) &&
      q4x_mix(f, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, L->hc_attn_inject, n, false, true) &&
      q4x_attention(f, L, c, n, n) && /* each block's output into b.h in the next mixer's norm launch */
      q4x_mix(f, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, L->hc_ffn_inject, n, true, true) &&
      q4x_moe_shared(f, L, n) && q4x_moe(f, L, n, NULL) &&
      q4x_mix(f, mtp->head_norm, mtp->head_down, mtp->head_up, NULL, n, true, head_x16) &&
      (use_mm_head
           ? mm_tokens(f->mtp_head_type, f->mtp_head, dv, m->logits, dv, NULL, 0, NULL, 0, D, b->mixed, D, n, b->x16,
                       b->overflow, true, f->s0)
       : f->mtp_head
           ? mv_strided(f->mtp_head_type, f->mtp_head, dv, D, b->mixed, D, n, m->logits, dv, f->s0)
           : q4x_mat(f, f->w->output, dv, D, b->mixed, D, n, m->logits, dv, head_x16)) &&
      q4x_top_fast(m->logits, dv, n, dv, m->id_dev, m->p_dev, m->top_part, f->s0) &&
      gpu_stream_wait(f->wait_ev, f->s0, true);
  if (!ok)
    return false;
  f->st_busy = false;
  if (*f->df_pin_overflow)
  {
    *ovf_hit = true;
    return false;
  }
  memcpy(id, m->id_host, n * 4), memcpy(prob, m->p_host, n * 4);
  return true;
}

bool q4x_mtp_draft_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *y, uint32_t n, uint32_t max, float conf_min,
                       float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->mtp || !s || !y || !counts || !n || n > Q4X_MAX_RUNS || n > f->max_tokens ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with an MTP head, no sequences or room, or not 1 .. Q4X_MAX_RUNS of them");
  for (uint32_t i = 0; i < n; i++)
  {
    if (s[i] && s[i]->broken)
      return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another");
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "a sequence of another forward");
    if (y[i] < 0 || y[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
  }
  if (!overflow_settle(&f->df_ovf, err) || !sweep_mtp_overflow(f, err))
    return false;
  f->step_q8 = !f->no_int8 && q8_enabled();
  const uint64_t hd = (uint64_t)f->w->geo.hc * f->w->geo.n_embd;
  const uint32_t max_d = max < Q4X_MAX_BACK ? max : Q4X_MAX_BACK; /* never wrap s->mixr past committed raw keys */
  Q4xSeq *as[Q4X_MAX_RUNS];
  uint32_t who[Q4X_MAX_RUNS], limit[Q4X_MAX_RUNS], na = 0; /* sequences still drafting, m.hin's rows in their order */
  int32_t tok[Q4X_MAX_RUNS], pos[Q4X_MAX_RUNS], id[Q4X_MAX_RUNS];
  float cum[Q4X_MAX_RUNS], p[Q4X_MAX_RUNS];
  DraftRound rd[Q4X_MAX_RUNS]; /* each drafting sequence's round so far (draft_depth_*) */
  float row_cost = 0.0f, step_cost = 0.0f, gamma = 0.0f;
  q4x_mtp_depth_costs(n, f->int4, f->mtp_head != NULL, &row_cost, &step_cost, &gamma);
  const DraftDepth depth = {row_cost, step_cost, gamma};
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  bool ok = true, ovf_hit = false;
  const char *stage = "the MTP head's h";
  /* Pre-reserve MTP draft pages across all eligible lanes in one batched call (fallback per-lane if pool near full) */
  KvSeqPages *need_kv[Q4X_MAX_RUNS];
  uint64_t need_tok[Q4X_MAX_RUNS];
  uint32_t n_need = 0;
  for (uint32_t i = 0; i < n; i++)
  {
    if (df_ovf_is_poisoned(&f->mtp_ovf_tr, s[i]->mtp_seed_gen) || !max_d || (uint32_t)s[i]->pos + 1 >= f->max_ctx)
      continue;
    const uint32_t room = f->max_ctx - 1u - (uint32_t)s[i]->pos;
    const uint32_t lane_max = max_d < room ? max_d : room;
    const uint64_t want = (uint64_t)s[i]->pos + lane_max;
    if (want > (uint64_t)s[i]->kv.n_pages * KV_PAGE_TOKENS)
      need_kv[n_need] = &s[i]->kv, need_tok[n_need] = want, n_need++;
  }
  if (n_need && !kv_pool_reserve_gpu(f->kv_pool, need_kv, need_tok, n_need, f->s0, NULL, NULL))
    for (uint32_t i = 0; i < n_need; i++)
      (void)kv_pool_reserve_one_gpu(f->kv_pool, need_kv[i], need_tok[i], f->s0, NULL, NULL);
  for (uint32_t i = 0; i < n; i++)
  {
    counts[i] = 0, limit[i] = 0;
    if (df_ovf_is_poisoned(&f->mtp_ovf_tr, s[i]->mtp_seed_gen))
    {
      s[i]->pend_pos = -1, s[i]->mtp_seed_from = -1, s[i]->mtp_own = 0, s[i]->mtp_seed_gen = 0;
      continue;
    }
    /* leave room for anchor y + drafts in verify: pos + 1 + d <= max_ctx -> d <= max_ctx - 1 - pos */
    if (!max_d || (uint32_t)s[i]->pos + 1 >= f->max_ctx)
      continue;
    const uint32_t room = f->max_ctx - 1u - (uint32_t)s[i]->pos;
    const uint32_t lane_max = max_d < room ? max_d : room;
    const uint64_t cap = (uint64_t)s[i]->kv.n_pages * KV_PAGE_TOKENS;
    const uint32_t avail = cap > (uint64_t)s[i]->pos ? (uint32_t)(cap - (uint64_t)s[i]->pos) : 0;
    limit[i] = lane_max < avail ? lane_max : avail;
    if (limit[i] > 0)
    {
      who[na] = i, as[na] = s[i], tok[na] = y[i], cum[na] = 1, rd[na] = draft_round_start(), pos[na] = s[i]->pos;
      ok = ok && q4x_mtp_own_rows(f, s[i], s[i]->pos) && first_h(f, s[i], s[i]->pos, f->m.hin + na * hd);
      if (ok && s[i]->pos > s[i]->mtp_own)
        s[i]->mtp_own = s[i]->pos;
      na++;
    }
  }
  const bool had_unverified = df_ovf_has_unverified(&f->mtp_ovf_tr);
  const float *hin = f->m.hin;
  const int32_t *h_idx = NULL;
  uint32_t round = 0;
  bool retried = false;
  while (ok && na)
  {
    if (!step(f, as, tok, pos, na, hin, h_idx, id, p, &ovf_hit))
    {
      if (!ovf_hit)
      {
        stage = "an MTP draft";
        ok = false;
        break;
      }
      if (!q4x_drain_streams(f))
      {
        stage = "an MTP draft";
        ok = false, ovf_hit = false;
        break;
      }
      if (!overflow_reset(&f->df_ovf, err))
      {
        ok = false, ovf_hit = false;
        break;
      }
      df_ovf_record_overflow(&f->mtp_ovf_tr);
      if (f->df)
        df_ovf_record_overflow(&f->df_ovf_tr);
      bool poisoned[Q4X_MAX_RUNS] = {false};
      for (uint32_t i = 0; i < n; i++)
        if (df_ovf_is_poisoned(&f->mtp_ovf_tr, s[i]->mtp_seed_gen))
          poisoned[i] = true, s[i]->pend_pos = -1, s[i]->mtp_seed_from = -1, s[i]->mtp_own = 0, s[i]->mtp_seed_gen = 0;
      if (round == 0 && had_unverified && !retried)
      {
        retried = true, ovf_hit = false;
        uint32_t clean_na = 0;
        for (uint32_t j = 0; ok && j < na; j++)
        {
          const uint32_t i = who[j];
          if (poisoned[i])
            continue;
          who[clean_na] = i, as[clean_na] = s[i], tok[clean_na] = y[i], cum[clean_na] = 1,
          rd[clean_na] = draft_round_start(), pos[clean_na] = s[i]->pos;
          ok = ok && first_h(f, s[i], s[i]->pos, f->m.hin + clean_na * hd);
          clean_na++;
        }
        na = clean_na, hin = f->m.hin, h_idx = NULL;
        continue;
      }
      break;
    }
    if (round == 0)
    {
      df_ovf_mark_clean(&f->mtp_ovf_tr);
      for (uint32_t j = 0; j < na; j++)
        as[j]->mtp_seed_gen = 0;
    }
    round++;
    uint32_t kept = 0;
    bool shifted = false;
    for (uint32_t j = 0; j < na; j++)
    {
      const uint32_t i = who[j];
      if (!draft_accept(p[j], conf_min, cum_min, &cum[j]) || (f->draft_depth && !draft_depth_keep(&depth, p[j], &rd[j])))
        continue;
      drafts[(uint64_t)i * stride + counts[i]] = id[j], conf[(uint64_t)i * stride + counts[i]] = p[j], counts[i]++;
      if ((uint32_t)counts[i] >= limit[i] || (f->draft_depth && !draft_depth_more(&depth, p[j], &rd[j])))
        continue;
      f->m.hrow_host[kept] = (int32_t)j;
      if (kept != j)
        shifted = true;
      who[kept] = i, as[kept] = as[j], tok[kept] = id[j], cum[kept] = cum[j], rd[kept] = rd[j],
      pos[kept] = pos[j] + 1, kept++;
    }
    na = kept;
    hin = f->b.h;
    h_idx = shifted ? f->m.hrow_dev : NULL;
  }
  f->b.overflow = saved_ovf;
  const bool drained = (ok && !ovf_hit) || q4x_drain_streams(f);
  if (!ok)
  {
    f->inj_side = false, f->moe_side = false, f->st = f->s0;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  for (uint32_t i = 0; i < n; i++)
    if (drained)
    {
      kv_pool_trim(f->kv_pool, &s[i]->kv, (uint64_t)s[i]->pos);
      for (uint32_t d = 1; d < f->n_stages; d++)
        if (s[i]->stage_seq[d] && s[i]->stage_seq[d]->kv_synced > s[i]->kv.n_pages)
          s[i]->stage_seq[d]->kv_synced = s[i]->kv.n_pages;
    }
    else
      s[i]->broken = true;
  if (ovf_hit)
    return true;
  return ok || (err && err[0] ? false : osmos_fail(err, "a GPU call failed (%s)", stage));
}

int q4x_mtp_draft(Q4xForward *f, Q4xSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR])
{
  int n = 0;
  return q4x_mtp_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &n, err) ? n : -1;
}
