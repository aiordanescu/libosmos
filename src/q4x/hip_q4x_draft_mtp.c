#include <string.h>

#include "osmos/gpu/mm.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"
#include "osmos/run/draft.h"
#include "osmos/err.h"

/* Qwen's MTP head (osmos/q4x/forward.h, q4x_mtp_seed / q4x_mtp_draft): llama.cpp's graph_mtp - h normed a stream, the
   token's embedding normed, both through eh_proj; then one attention layer and the MoE, hyper-connected; then its
   own head mixer and the main model's output */

#define F sizeof(float)

static bool copy(void *to, const void *from, uint64_t bytes)
{
  return hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToDevice, NULL) == hipSuccess;
}

/* the head's tokens' embeddings into m.emb: tokens on the device in b.tok, n of them */
static bool head_emb(Q4xForward *f, uint32_t n)
{
  const GgufTensor *e = f->w->embed;
  return q4x_rows(e->type, q4x_dev(f, e), e->bytes / e->dims[1], (uint32_t)f->w->geo.n_embd, f->b.tok, n, f->m.emb,
                  NULL);
}

/* the head's input rows into b.h from m.emb (its tokens') and h (m.hin), n of them */
static bool head_in(Q4xForward *f, uint32_t n)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xMtp *mtp = f->mtp;
  Q4xBuf *b = &f->b;
  Q4xMtpBuf *m = &f->m;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  return q4x_hc_norm(m->emb, (const float *)q4x_dev(f, mtp->enorm), n, 1, D, g->rms_eps, b->x, NULL, NULL) &&
         q4x_hc_norm(m->hin, (const float *)q4x_dev(f, mtp->hnorm), n, hc, D, g->rms_eps, m->hn, NULL, NULL) &&
         q4x_join(b->x, m->hn, n, hc, D, m->join, NULL) &&
         q4x_mat(f, mtp->eh_proj, D, 2 * D, m->join, 2 * D, n * hc, b->h, D, false);
}

static bool tokens_in(Q4xForward *f, const int32_t *tokens, uint32_t n)
{
  if (!q4x_pin_wait(f)) /* a seed's copy still queued (the GPU busy) reads b.pin_tok yet: not written over */
    return false;
  memcpy(f->b.pin_tok, tokens, n * sizeof *tokens);
  return hipMemcpyAsync(f->b.tok, f->b.pin_tok, n * 4, hipMemcpyHostToDevice, NULL) == hipSuccess && q4x_pin_sent(f);
}

/* position p - 1's h for the head's first row: the pending one, or zeros. none pending is pend_pos -1, which at
   position 0 is p - 1 too: s.pend never written then (its memory not cleared), so zeros */
static bool first_h(Q4xForward *f, Q4xSeq *s, int32_t p, float *to)
{
  const uint64_t hd = (uint64_t)f->w->geo.hc * f->w->geo.n_embd * F;
  return s->pend_pos >= 0 && s->pend_pos == p - 1 ? copy(to, s->pend, hd)
                                                   : hipMemsetAsync(to, 0, hd, NULL) == hipSuccess;
}

/* rows [a, b) of a paged slab of rows_per_page rows a page zeroed, on the NULL stream */
static bool zero_rows(void *slab, const int32_t *pages, uint64_t row_bytes, uint64_t rows_per_page, uint64_t a,
                      uint64_t b)
{
  while (a < b)
  {
    const uint64_t pg = a / rows_per_page, off = a % rows_per_page;
    const uint64_t n = b - a < rows_per_page - off ? b - a : rows_per_page - off;
    if (pages[pg] < 0)
      return false;
    uint8_t *at = (uint8_t *)slab + ((uint64_t)pages[pg] * rows_per_page + off) * row_bytes;
    if (hipMemsetAsync(at, 0, n * row_bytes, NULL) != hipSuccess)
      return false;
    a += n;
  }
  return true;
}

/* rows [z0, b) of the circular raw-key ring (ring_rows rows of Q4X_IX_DIM floats) zeroed, on the NULL stream */
static bool zero_ring(float *ring, uint64_t ring_rows, uint64_t z0, uint64_t b)
{
  const uint64_t row_b = (uint64_t)Q4X_IX_DIM * F;
  while (z0 < b)
  {
    const uint64_t off = z0 % ring_rows;
    const uint64_t n = b - z0 < ring_rows - off ? b - z0 : ring_rows - off;
    if (hipMemsetAsync(ring + off * Q4X_IX_DIM, 0, n * row_b, NULL) != hipSuccess)
      return false;
    z0 += n;
  }
  return true;
}

/* the head's rows below a seed's first position no seed of this conversation wrote (serve seeds a long prompt's last
   window alone) zeroed: its attention reads every position from 0, and a shared page's rows are another lane's; the
   unwritten tail of block from / ix_ratio in mixr is zeroed too so ix_pool never blends stale raw keys */
static bool own_rows(Q4xForward *f, Q4xSeq *s, int32_t from)
{
  if (from <= s->mtp_own)
    return true;
  const Q4xSeqBytes sb = q4x_seq_bytes(&f->w->geo);
  const uint64_t r = (uint64_t)f->w->geo.ix_ratio, a = (uint64_t)s->mtp_own, b = (uint64_t)from;
  const uint64_t z0 = a > (b / r) * r ? a : (b / r) * r;
  return zero_rows(f->mkc_pool, s->kv.h_pages, sb.kv_row, KV_PAGE_TOKENS, a, b) &&
         zero_rows(f->mvc_pool, s->kv.h_pages, sb.kv_row, KV_PAGE_TOKENS, a, b) &&
         zero_rows(f->mixk_pool, s->kv.h_pages, sb.ix_block, KV_PAGE_TOKENS / r, a / r, b / r) &&
         zero_ring(s->mixr, Q4X_IX_RING(r), z0, b);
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
                                  (uint64_t)(b - a) * D * sizeof(float), hipMemcpyDeviceToDevice, NULL) != hipSuccess)
        return false;
    }
  return true;
}

bool q4x_mtp_seed_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *from, const int32_t *to, uint32_t runs,
                      char err[OSMOS_ERR])
{
  if (!f || !f->mtp || !s || !from || !to || !runs || runs > Q4X_MAX_RUNS)
    return osmos_fail(err, "no forward with an MTP head, no sequences or bounds, or past Q4X_MAX_RUNS");
  /* validate every lane upfront before any GPU or state mutation; skip lanes already seeded for [from, to)
     so a per-lane retry after a batched refusal is strictly idempotent */
  Q4xSeq *todo_s[Q4X_MAX_RUNS];
  int32_t todo_from[Q4X_MAX_RUNS], todo_to[Q4X_MAX_RUNS];
  uint32_t ntodo = 0;
  uint64_t total = 0;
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
    if (s[i]->pend_pos == to[i] - 1 && s[i]->mtp_own >= to[i])
      continue; /* already seeded for this step's range: idempotent no-op */
    todo_s[ntodo] = s[i], todo_from[ntodo] = from[i], todo_to[ntodo] = to[i], ntodo++;
    total += (uint64_t)(to[i] - from[i]);
  }
  if (!ntodo)
    return true;
  if (total > f->max_tokens) /* the runs one at a time (each individually validated <= max_tokens above) */
  {
    for (uint32_t i = 0; i < ntodo; i++)
      if (!q4x_mtp_seed_all(f, todo_s + i, todo_from + i, todo_to + i, 1, err))
        return false;
    return true;
  }
  const Q4xGeometry *g = &f->w->geo;
  const Q4xLayer *L = &f->mtp->layer;
  Q4xMtpBuf *m = &f->m;
  const uint64_t hd = (uint64_t)g->hc * g->n_embd;
  if (!q4x_pin_wait(f))
    return osmos_fail(err, "a GPU call failed (the MTP head's seeding)");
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
    ok = own_rows(f, todo_s[i], todo_from[i]);
    if (ok && at > 0)
      ok = copy(hin, rows + (uint64_t)(at - 1) * hd, n * hd * F);
    else if (ok)
      ok = first_h(f, todo_s[i], todo_from[i], hin) && (n == 1 || copy(hin + hd, rows, (n - 1) * hd * F));
    const int32_t *mp = todo_s[i]->step_mpos; /* its step's table (the step's cells' rows from step_pos0) */
    c[i] = (Q4xCache){f->mkc_pool, f->mvc_pool, f->mixk_pool, todo_s[i]->mixr, todo_s[i]->kv.d_pages, todo_from[i], off,
                      n, mp ? mp + (uint64_t)at * MROPE_AXES : NULL};
    off += n;
  }
  ok = ok && hipMemcpyAsync(f->b.tok, f->b.pin_tok, total * 4, hipMemcpyHostToDevice, NULL) == hipSuccess &&
       q4x_pin_sent(f) && head_emb(f, (uint32_t)total) && seed_rows(f, todo_s, todo_from, todo_to, ntodo) &&
       head_in(f, (uint32_t)total) &&
       q4x_mix(f, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, NULL, (uint32_t)total, false) &&
       q4x_attention_kv(f, L, c, ntodo, (uint32_t)total);
  bool pend_touched = false;
  for (uint32_t i = 0; ok && i < ntodo; i++)
  {
    pend_touched = true;
    const float *rows = m->hid + (uint64_t)todo_s[i]->step_row0 * hd;
    ok = copy(todo_s[i]->pend, rows + (uint64_t)(todo_to[i] - 1 - todo_s[i]->step_pos0) * hd, hd * F);
  }
  if (!ok) /* fail closed: clear pend_pos if pend may have been partially overwritten */
  {
    if (pend_touched)
      for (uint32_t i = 0; i < ntodo; i++)
        todo_s[i]->pend_pos = -1;
    return osmos_fail(err, "a GPU call failed (the MTP head's seeding)");
  }
  for (uint32_t i = 0; i < ntodo; i++)
  {
    todo_s[i]->pend_pos = todo_to[i] - 1;
    todo_s[i]->mtp_own = todo_to[i] > todo_s[i]->mtp_own ? todo_to[i] : todo_s[i]->mtp_own;
  }
  return true;
}

bool q4x_mtp_seed(Q4xForward *f, Q4xSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  return q4x_mtp_seed_all(f, &s, &from, &to, 1, err);
}

/* a draft step's rotary tables (a vision build's): sequence i's draft token at cell pos[i] and its pooled block's
   members before it - below the sequence's position its ring's, from it the text after it (drafts are text) - into
   b.dpos, c[i].mpos its row; none (NULL) for a sequence whose cells are each at themselves */
static bool draft_tables(Q4xForward *f, Q4xSeq *const *s, const int32_t *pos, uint32_t n, Q4xCache *c)
{
  if (!f->vision)
    return true;
  const uint32_t ratio = f->w->geo.ix_ratio > 0 ? (uint32_t)f->w->geo.ix_ratio : 1;
  MropePos *pin = (MropePos *)f->b.pin_dpos;
  uint64_t at = 0;
  bool any = false;
  if (!q4x_pin_wait(f))
    return false;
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
      c[i].mpos = f->b.dpos + (at + back) * MROPE_AXES, any = true;
    at += back + 1;
  }
  return !any || (hipMemcpyAsync(f->b.dpos, f->b.pin_dpos, at * MROPE_AXES * 4, hipMemcpyHostToDevice, NULL) ==
                      hipSuccess &&
                  q4x_pin_sent(f));
}

/* a draft step for n sequences, row i sequence s[i]'s at position pos[i] from token tok[i] and m.hin's row i: each
   one's greatest token and its probability; m.hin's rows then the head's own residuals (each one's next h) */
static bool step(Q4xForward *f, Q4xSeq *const *s, const int32_t *tok, const int32_t *pos, uint32_t n, int32_t *id,
                 float *prob)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xMtp *mtp = f->mtp;
  const Q4xLayer *L = &mtp->layer;
  Q4xBuf *b = &f->b;
  Q4xMtpBuf *m = &f->m;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  const uint32_t dv = Q4X_MTP_VOCAB < V ? Q4X_MTP_VOCAB : V; /* the draft's shortlist: the vocabulary's first rows */
  Q4xCache c[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < n; i++)
    c[i] = (Q4xCache){f->mkc_pool, f->mvc_pool, f->mixk_pool, s[i]->mixr, s[i]->kv.d_pages, pos[i], i, 1, NULL};
  const bool ok =
      tokens_in(f, tok, n) && draft_tables(f, s, pos, n, c) && head_emb(f, n) && head_in(f, n) &&
      q4x_mix(f, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, L->hc_attn_inject, n, false) &&
      q4x_attention(f, L, c, n, n) && /* each block's output into b.h in the next mixer's norm launch */
      q4x_mix(f, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, L->hc_ffn_inject, n, true) &&
      q4x_moe_shared(f, L, n) && q4x_moe(f, L, n) &&
      q4x_mix(f, mtp->head_norm, mtp->head_down, mtp->head_up, NULL, n, true) &&
      copy(m->hin, b->h, (uint64_t)n * hc * D * F) && /* the residual the head mixer read: the next draft's h */
      q4x_mat(f, f->w->output, dv, D, b->mixed, D, n, m->logits, dv, n <= MM_MAX_TOKENS) && /* the head mixer's x16 */
      q4x_top_fast(m->logits, dv, n, dv, m->top_id, m->top_p, m->top_part, NULL) &&
      hipMemcpyAsync(m->pin_id, m->top_id, n * 4, hipMemcpyDeviceToHost, NULL) == hipSuccess &&
      hipMemcpyAsync(m->pin_p, m->top_p, n * 4, hipMemcpyDeviceToHost, NULL) == hipSuccess && q4x_overflow_read(f) &&
      gpu_stream_wait(f->wait_ev, NULL, true);
  memcpy(id, m->pin_id, n * 4), memcpy(prob, m->pin_p, n * 4);
  return ok && q4x_overflow_ok(f, NULL);
}

bool q4x_mtp_draft_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *y, uint32_t n, uint32_t max, float conf_min,
                       float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR])
{
  if (!f || !f->mtp || !s || !y || !drafts || !conf || !counts || !n || n > Q4X_MAX_RUNS || n > f->max_tokens ||
      stride < max)
    return osmos_fail(err, "no forward with an MTP head, no sequences or room, or not 1 .. Q4X_MAX_RUNS of them");
  if (!overflow_settle(&f->ovf, err))
    return false;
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
  const uint64_t hd = (uint64_t)f->w->geo.hc * f->w->geo.n_embd;
  Q4xSeq *as[Q4X_MAX_RUNS];
  uint32_t who[Q4X_MAX_RUNS], limit[Q4X_MAX_RUNS], na = 0; /* sequences still drafting, m.hin's rows in their order */
  int32_t tok[Q4X_MAX_RUNS], pos[Q4X_MAX_RUNS], id[Q4X_MAX_RUNS];
  float cum[Q4X_MAX_RUNS], p[Q4X_MAX_RUNS];
  DraftRound rd[Q4X_MAX_RUNS]; /* each drafting sequence's round so far (draft_depth_*) */
  const DraftDepth depth = Q4X_MTP_DEPTH;
  bool ok = true;
  for (uint32_t i = 0; i < n; i++)
  {
    counts[i] = 0, limit[i] = 0;
    if (!max || (uint32_t)s[i]->pos >= f->max_ctx)
      continue;
    /* MTP writes draft rows at pos .. pos + max - 1 into mkc_pool/mvc_pool/mixk_pool: best-effort pre-reserve pages
       past s[i]->pos (trimmed back on exit). If the pool is full, cap this lane's drafts to its owned page horizon. */
    uint64_t want = (uint64_t)s[i]->pos + max;
    if (want > f->max_ctx)
      want = f->max_ctx;
    if (want > (uint64_t)s[i]->kv.n_pages * KV_PAGE_TOKENS)
      (void)kv_pool_reserve_one_gpu(f->kv_pool, &s[i]->kv, want, NULL, NULL, NULL);
    const uint64_t cap = (uint64_t)s[i]->kv.n_pages * KV_PAGE_TOKENS;
    const uint32_t avail = cap > (uint64_t)s[i]->pos ? (uint32_t)(cap - (uint64_t)s[i]->pos) : 0;
    limit[i] = max < avail ? max : avail;
    if (limit[i] > 0)
      who[na] = i, as[na] = s[i], tok[na] = y[i], cum[na] = 1, rd[na] = draft_round_start(), pos[na] = s[i]->pos,
      ok = ok && first_h(f, s[i], s[i]->pos, f->m.hin + na * hd), na++;
  }
  while (ok && na)
  {
    if (!step(f, as, tok, pos, na, id, p))
    {
      const bool d0 = gpu_stream_drain(NULL);
      const bool d1 = !f->s2 || gpu_stream_drain(f->s2);
      const bool drained = d0 && d1;
      f->inj_side = false, f->moe_side = false, f->st = NULL;
      char rerr[OSMOS_ERR] = "";
      overflow_reset(&f->ovf, rerr);
      for (uint32_t i = 0; i < n; i++)
        if (drained)
          kv_pool_trim(f->kv_pool, &s[i]->kv, (uint64_t)s[i]->pos);
        else
          s[i]->broken = true;
      return osmos_fail(err, "a GPU call failed (an MTP draft)");
    }
    uint32_t kept = 0;
    for (uint32_t j = 0; ok && j < na; j++)
    {
      const uint32_t i = who[j];
      if (!draft_accept(p[j], conf_min, cum_min, &cum[j]) || (f->draft_depth && !draft_depth_keep(&depth, p[j], &rd[j])))
        continue;
      drafts[(uint64_t)i * stride + counts[i]] = id[j], conf[(uint64_t)i * stride + counts[i]] = p[j], counts[i]++;
      if ((uint32_t)counts[i] >= limit[i] || (uint32_t)(pos[j] + 1) >= f->max_ctx ||
          (f->draft_depth && !draft_depth_more(&depth, p[j], &rd[j])))
        continue;
      if (kept != j) /* its h down to its new row (rows in order: a row only ever moves up) */
        ok = copy(f->m.hin + kept * hd, f->m.hin + j * hd, hd * F);
      who[kept] = i, as[kept] = as[j], tok[kept] = id[j], cum[kept] = cum[j], rd[kept] = rd[j],
      pos[kept] = pos[j] + 1, kept++;
    }
    na = kept;
  }
  const bool drained = ok || (gpu_stream_drain(NULL) && (!f->s2 || gpu_stream_drain(f->s2)));
  if (!ok)
  {
    f->inj_side = false, f->moe_side = false, f->st = NULL;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->ovf, rerr);
  }
  for (uint32_t i = 0; i < n; i++)
    if (drained)
      kv_pool_trim(f->kv_pool, &s[i]->kv, (uint64_t)s[i]->pos);
    else
      s[i]->broken = true;
  return ok || osmos_fail(err, "a GPU call failed (the MTP head's h)");
}

int q4x_mtp_draft(Q4xForward *f, Q4xSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR])
{
  int n = 0;
  return q4x_mtp_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &n, err) ? n : -1;
}
