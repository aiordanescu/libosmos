/* Qwen's layer blocks (q4x_impl.h), each llama.cpp's math: the matrices, the mixer into b.mixed and b.inj, the
   DeltaNet and the attention (its index's keys and picks) */
#include "osmos/mem/membrane.h"
#include "osmos/model/moe_route.h"
#include "osmos/gpu/mm.h"
#include "osmos/model/qtype.h"
#include "q4x_impl.h"
#include "osmos/err.h"


#define TY(t) q4x_type(f, (t))
bool q4x_mm_takes(const Q4xForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, uint32_t xs, uint32_t ys)
{
  const bool ok_t = mm_known(TY(t)) || (f->bf16_mm && TY(t) == QTYPE_BF16);
  return ok_t && mm_fits(TY(t), rows, cols) && xs >= cols && ys >= rows;
}

/* a small step's work beside the main stream's on s2 (the shared expert's way): only a matvec's - an mm converts its
   input into b.x16, which the main stream's matmuls read meanwhile. `ts` the work's weights (rows, cols each): every
   one the matvec's, else none goes to s2 */
static bool beside(const Q4xForward *f, const GgufTensor *const *ts, const uint32_t *rows, const uint32_t *cols,
                   int nt, uint32_t n)
{
  if (n > Q4X_SIDE_STEP)
    return false;
  for (int i = 0; i < nt; i++)
    if (q4x_mm_takes(f, ts[i], rows[i], cols[i], cols[i], rows[i]))
      return false;
  return true;
}

/* s2 to wait for the main stream's work so far (its inputs written), then take the calls; side_spin's delay first */
static bool to_side(Q4xForward *f)
{
  if (hipEventRecord(f->e_mix, NULL) != hipSuccess || hipStreamWaitEvent(f->s2, f->e_mix, 0) != hipSuccess)
    return false;
  f->st = f->s2;
  return !f->side_spin || q4x_spin(f->side_spin, f->s2);
}

/* a matrix's device bytes, sliced at row `row0` for concatenated weights (Qwen4's down+inject, qkv+gate, beta+alpha) */
static const void *dev_at(const Q4xForward *f, const GgufTensor *t, uint64_t row0)
{
  const uint8_t *p = q4x_dev(f, t);
  return row0 ? p + row0 * (t->bytes / t->dims[1]) : p;
}

static bool mat_at(Q4xForward *f, const GgufTensor *t, uint64_t row0, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready)
{
  const void *w = dev_at(f, t, row0);
  if (!q4x_mm_takes(f, t, rows, cols, xs, ys))
    return mv_strided(TY(t), w, rows, cols, x, xs, n, y, ys, f->st);
  return mm_tokens(TY(t), w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->b.x16, f->b.overflow, ready, f->st);
}

static bool mat2_at(Q4xForward *f, const GgufTensor *t0, uint64_t row0, uint32_t rows0, float *y0, uint32_t ys0,
                    const GgufTensor *t1, uint64_t row1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
                    const float *x, uint32_t xs, uint32_t n, bool ready)
{
  if (!q4x_mm_takes(f, t0, rows0, cols, xs, ys0) || !q4x_mm_takes(f, t1, rows1, cols, xs, ys1) || TY(t0) != TY(t1))
    return mat_at(f, t0, row0, rows0, cols, x, xs, n, y0, ys0, ready) &&
           mat_at(f, t1, row1, rows1, cols, x, xs, n, y1, ys1, ready || q4x_mm_takes(f, t0, rows0, cols, xs, ys0));
  return mm_tokens(TY(t0), dev_at(f, t0, row0), rows0, y0, ys0, dev_at(f, t1, row1), rows1, y1, ys1, cols, x, xs, n,
                   f->b.x16, f->b.overflow, ready, f->st);
}

bool q4x_mat(Q4xForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs,
             uint32_t n, float *y, uint32_t ys, bool ready)
{
  return mat_at(f, t, 0, rows, cols, x, xs, n, y, ys, ready);
}

bool q4x_mat2(Q4xForward *f, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
              uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
              bool ready)
{
  return mat2_at(f, t0, 0, rows0, y0, ys0, t1, 0, rows1, y1, ys1, cols, x, xs, n, ready);
}

/* an op's output also as mm's f16 (b.x16), for the matmul after it - a step within one x16's tokens; else NULL (the
   matmul converts) */
const Q4xX16 *q4x_side(Q4xForward *f, uint32_t n, uint32_t cols, Q4xX16 *s)
{
  if (n > MM_MAX_TOKENS)
    return NULL;
  *s = (Q4xX16){f->b.x16, f->b.overflow, cols, 0};
  return s;
}

bool q4x_overflow_read(Q4xForward *f)
{
  return overflow_read(&f->ovf, NULL);
}

bool q4x_overflow_ok(Q4xForward *f, char *err)
{
  if (!*f->b.pin_overflow)
    return true;
  *f->b.pin_overflow = 0;
  char rerr[OSMOS_ERR] = ""; /* (a reset that fails: owed - the next step's start says so) */
  overflow_reset(&f->ovf, rerr);
  return osmos_fail(err, "an activation past f16's range (mm's): the step refused, its results not to be read");
}

#define mat(f, t, rows, cols, x, xs, n, y, ys) q4x_mat(f, t, rows, cols, x, xs, n, y, ys, false)

const float *q4x_fv(const Q4xForward *f, const GgufTensor *t) { return (const float *)q4x_dev(f, t); }

bool q4x_inj_wait(Q4xForward *f)
{
  if (!f->inj_side)
    return true;
  f->inj_side = false;
  return hipStreamWaitEvent(NULL, f->e_inj, 0) == hipSuccess;
}

/* the inject (b.inj = inject . b.xn): a small step's on s2, from the norm's output, beside the down, silu, up and
   gated mean - the same kernel on the same inputs, the same bits (the shared expert's way, q4x_moe_shared) */
static bool inject_of(Q4xForward *f, const GgufTensor *inject, uint64_t row0, uint32_t n, uint32_t hc, uint32_t hd)
{
  Q4xBuf *b = &f->b;
  if (!beside(f, &inject, &hc, &hd, 1, n))
    return mat_at(f, inject, row0, hc, hd, b->xn, hd, n, b->inj, hc, false);
  const bool ok = to_side(f) && mat_at(f, inject, row0, hc, hd, b->xn, hd, n, b->inj, hc, false);
  f->st = NULL;
  return ok && hipEventRecord(f->e_inj, f->s2) == hipSuccess && (f->inj_side = true);
}

/* the mixer's up and gated mean (b.mixed, its f16 beside): mm_run_gated_mean - the mean the up's epilogue, the up's
   F32 (b.gate, hc n_embd a token) neither written nor read back - from the silu's f16 at x16 (NULL: the two calls,
   the up from b.lo). the same bits either way */
static bool up_mean(Q4xForward *f, const GgufTensor *up, uint32_t n, uint32_t hc, uint32_t D, uint32_t r,
                    const void *x16)
{
  Q4xBuf *b = &f->b;
  const uint32_t hd = hc * D;
  Q4xX16 sd;
  const Q4xX16 *ms = q4x_side(f, n, D, &sd);
  if (x16 && q4x_mm_takes(f, up, hd, r, r, hd) &&
      mm_run_gated_mean(TY(up), q4x_dev(f, up), hc, D, r, x16, n, b->xn, b->mixed, ms ? ms->x16 : NULL,
                        ms ? ms->row0 : 0, b->overflow, f->st))
    return true;
  return (x16 && q4x_mm_takes(f, up, hd, r, r, hd) ? mm_run(TY(up), q4x_dev(f, up), hd, r, x16, n, b->gate, hd, f->st)
                                                   : q4x_mat(f, up, hd, r, b->lo, r, n, b->gate, hd, false)) &&
         q4x_hc_gated_mean(b->xn, b->gate, n, hc, D, b->mixed, ms, NULL);
}

/* the mixer's down, silu, then up_mean: a small step's down and silu one launch (mm_run_silu: its f16 into b.x16b -
   b.x16 the down's own input meanwhile), the same bits as the two; otherwise the two, the silu's f16 into b.xe16 -
   the routed experts' f16, theirs only after the mixer in the stream's order (a step past Q4X_SIDE_STEP is one
   stream's), so no memory more: a buffer of its own can tip a big step past the GPU's memory */
static bool down_up(Q4xForward *f, const GgufTensor *down, const GgufTensor *up, uint32_t n, uint32_t hc, uint32_t D,
                    uint32_t r, bool ready)
{
  Q4xBuf *b = &f->b;
  const uint32_t hd = hc * D;
  const float scale = 1.0f / (float)hc;
  if (ready && n <= MM_SILU_MAX_TOKENS && q4x_mm_takes(f, down, r, hd, hd, r) && q4x_mm_takes(f, up, hd, r, r, hd) &&
      mm_run_silu(TY(down), q4x_dev(f, down), r, hd, b->x16, n, b->lo, r, scale, b->x16b, b->overflow, f->st))
    return up_mean(f, up, n, hc, D, r, b->x16b);
  const Q4xX16 sx = {b->xe16, b->overflow, r, 0}; /* the silu's f16 for up_mean: b.x16 the mixer's input meanwhile */
  return q4x_mat(f, down, r, hd, b->xn, hd, n, b->lo, r, ready) &&
         q4x_scale_silu(b->lo, (uint64_t)n * r, scale, ready ? &sx : NULL, NULL) &&
         up_mean(f, up, n, hc, D, r, ready ? b->xe16 : NULL);
}

bool q4x_mix(Q4xForward *f, const GgufTensor *norm, const GgufTensor *down, const GgufTensor *up,
             const GgufTensor *inject, uint32_t n, bool combine)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd, hd = hc * D, r = (uint32_t)g->hc_rank;
  Q4xX16 sd;
  /* each op's output its f16 too (side): the matmul after it ready; b.x16 then the mixed input's, for the block's */
  const bool ready = n <= MM_MAX_TOKENS;
  if (!q4x_inj_wait(f)) /* the last inject done: b.inj read here, b.xn written */
    return false;
  /* a prompt's step (past Q4X_SIDE_STEP, where s2 stops and n blocks saturate all CUs): the norm and its inject one
     launch (q4x_hc_norm_inject_t: xn not read back, mv's bits) where the inject is F32, BF16 or Q8_0. smaller steps
     keep the two (4*n parallel blocks for the norm, inject overlapped on s2) */
  const uint64_t inj_row0 = inject && inject == down ? r : 0; /* fused hc_*_down_inject: [down (r); inject (hc)] */
  if (n > Q4X_SIDE_STEP && inject &&
      (TY(inject) == QTYPE_F32 || TY(inject) == QTYPE_Q8_0 || TY(inject) == QTYPE_BF16) && inject->dims[0] == hd &&
      inject->dims[1] >= inj_row0 + hc &&
      q4x_hc_norm_inject_t(b->h, b->out, b->inj, n, hc, D, 1.0f / (float)hc, q4x_fv(f, norm), g->rms_eps, b->xn,
                           q4x_side(f, n, hd, &sd), TY(inject), dev_at(f, inject, inj_row0), b->inj, combine, NULL))
    return down_up(f, down, up, n, hc, D, r, ready);
  return (combine ? q4x_hc_combine_norm(b->h, b->out, b->inj, n, hc, D, 1.0f / (float)hc, q4x_fv(f, norm), g->rms_eps,
                                        b->xn, q4x_side(f, n, hd, &sd), NULL)
                  : q4x_hc_norm(b->h, q4x_fv(f, norm), n, hc, D, g->rms_eps, b->xn, q4x_side(f, n, hd, &sd), NULL)) &&
         (!inject || inject_of(f, inject, inj_row0, n, hc, hd)) && down_up(f, down, up, n, hc, D, r, ready);
}

bool q4x_deltanet(Q4xForward *f, const Q4xRun *r, uint32_t runs, int l, int slot, uint32_t n)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xLayer *L = &f->w->layer[l];
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, vh = (uint32_t)g->ssm_v_heads, in = (uint32_t)g->ssm_inner;
  const uint32_t ch = 2u * (uint32_t)g->ssm_groups * (uint32_t)g->ssm_state + in;
  Q4xX16 sd;
  const bool ready = n <= MM_MAX_TOKENS; /* b.x16 the mixer's mixed (q4x_mix), then the gated norm's */
  /* the gates (alpha, beta: vh rows, latency-bound) read b.mixed alone and only the delta reads them: a small step's
     on s2 beside the qkv / gate matmul and the conv, waited for before the delta - the same kernels, the same bits */
  const uint64_t alpha_row0 = L->alpha == L->beta ? vh : 0; /* fused ssm_beta_alpha: [beta (vh); alpha (vh)] */
  const uint64_t gate_row0 = L->gate == L->qkv ? ch : 0;    /* fused attn_qkv_gate: [qkv (ch); gate (in)] */
  const GgufTensor *gt[2] = {L->alpha, L->beta};
  const uint32_t gr[2] = {vh, vh}, gc[2] = {D, D};
  const bool side_gates = beside(f, gt, gr, gc, 2, n);
  const uint32_t kh = (uint32_t)g->ssm_groups, dim = (uint32_t)g->ssm_state;
  uint32_t max_tok = 0;
  for (uint32_t i = 0; i < runs; i++)
    if (r[i].n > max_tok)
      max_tok = r[i].n;
  const bool fused_prep = (uint32_t)g->ssm_conv == 4 && dim == Q4X_SSM_STATE && max_tok > 0 && max_tok <= 8;
  const bool prep_gates = fused_prep && !side_gates;
  bool ok = true;
  if (!side_gates && ready && n <= MM_BATCH_TOKENS &&
      TY(L->qkv) == TY(L->gate) && TY(L->qkv) == TY(L->beta) && TY(L->qkv) == TY(L->alpha) &&
      q4x_mm_takes(f, L->qkv, ch, D, D, ch) && q4x_mm_takes(f, L->gate, in, D, D, in) &&
      q4x_mm_takes(f, L->beta, vh, D, D, vh) && q4x_mm_takes(f, L->alpha, vh, D, D, vh))
  {
    const MmPart parts[4] = {
        {dev_at(f, L->qkv, 0), ch, b->x16, b->qkv, ch},
        {dev_at(f, L->gate, gate_row0), in, b->x16, b->z, in},
        {dev_at(f, L->beta, 0), vh, b->x16, b->be, vh},
        {dev_at(f, L->alpha, alpha_row0), vh, b->x16, b->al, vh},
    };
    ok = mm_batch(TY(L->qkv), D, parts, 4, n, NULL) && q4x_lora(f, Q4X_SITE_LIN_QKV, b->mixed, D, n, b->qkv, ch) &&
         q4x_lora(f, Q4X_SITE_LIN_Z, b->mixed, D, n, b->z, in) &&
         q4x_lora(f, Q4X_SITE_LIN_A, b->mixed, D, n, b->al, vh) &&
         q4x_lora(f, Q4X_SITE_LIN_B, b->mixed, D, n, b->be, vh) &&
         (prep_gates || q4x_ssm_gates(b->al, b->be, q4x_fv(f, L->dt), q4x_fv(f, L->a), n, vh, b->g, b->b, NULL));
  }
  else
  {
    ok = !side_gates || to_side(f);
    ok = ok &&
         mat2_at(f, L->alpha, alpha_row0, vh, b->al, vh, L->beta, 0, vh, b->be, vh, D, b->mixed, D, n,
                 !side_gates && ready) &&
         q4x_lora(f, Q4X_SITE_LIN_A, b->mixed, D, n, b->al, vh) &&
         q4x_lora(f, Q4X_SITE_LIN_B, b->mixed, D, n, b->be, vh) &&
         (prep_gates || q4x_ssm_gates(b->al, b->be, q4x_fv(f, L->dt), q4x_fv(f, L->a), n, vh, b->g, b->b, f->st));
    f->st = NULL;
    ok = ok && (!side_gates || hipEventRecord(f->e_gates, f->s2) == hipSuccess) &&
         mat2_at(f, L->qkv, 0, ch, b->qkv, ch, L->gate, gate_row0, in, b->z, in, D, b->mixed, D, n, ready) &&
         q4x_lora(f, Q4X_SITE_LIN_QKV, b->mixed, D, n, b->qkv, ch) &&
         q4x_lora(f, Q4X_SITE_LIN_Z, b->mixed, D, n, b->z, in);
  }
  const bool fuse_norm = dim == Q4X_SSM_STATE && (runs >= 4 || max_tok <= 8);
  if (fused_prep)
  {
    Q4xSsmPrepRun pr[Q4X_MAX_RUNS];
    Q4xDeltaNormRun dr[Q4X_MAX_RUNS];
    for (uint32_t i = 0; i < runs; i++)
    {
      const Q4xSeq *s = r[i].s;
      const uint64_t t0 = r[i].t0;
      pr[i] = (Q4xSsmPrepRun){b->qkv + t0 * ch, prep_gates ? b->al + t0 * vh : NULL,
                              prep_gates ? b->be + t0 * vh : NULL, s->conv[slot], b->cv + t0 * ch,
                              b->qkn + t0 * 2 * kh * dim, prep_gates ? b->g + t0 * vh : NULL,
                              prep_gates ? b->b + t0 * vh : NULL, r[i].n, s->cur};
      dr[i] = (Q4xDeltaNormRun){b->cv + t0 * ch, b->g + t0 * vh, b->b + t0 * vh, fuse_norm ? b->z + t0 * in : NULL,
                                b->qkn + t0 * 2 * kh * dim, s->ssm[slot], (fuse_norm ? b->fo : b->ro) + t0 * in, r[i].n,
                                s->cur, (uint32_t)t0};
    }
    ok = ok &&
         q4x_ssm_prep_runs(pr, runs, kh, vh, dim, (uint32_t)g->ssm_conv, q4x_fv(f, L->conv),
                           prep_gates ? q4x_fv(f, L->dt) : NULL, prep_gates ? q4x_fv(f, L->a) : NULL, g->rms_eps,
                           Q4X_SLOTS, NULL) &&
         (!side_gates || hipStreamWaitEvent(NULL, f->e_gates, 0) == hipSuccess) && /* the gates done */
         q4x_delta_fused_runs(dr, runs, kh, vh, dim, g->rms_eps, Q4X_SLOTS, true,
                              fuse_norm ? q4x_fv(f, L->ssm_norm) : NULL, fuse_norm ? q4x_side(f, n, in, &sd) : NULL,
                              NULL);
  }
  else
  {
    Q4xConvRun cr[Q4X_MAX_RUNS];
    Q4xDeltaRun dr[Q4X_MAX_RUNS];
    for (uint32_t i = 0; i < runs; i++)
    {
      const Q4xSeq *s = r[i].s;
      const uint64_t t0 = r[i].t0;
      cr[i] = (Q4xConvRun){b->qkv + t0 * ch, s->conv[slot], b->cv + t0 * ch, r[i].n, s->cur};
      dr[i] = (Q4xDeltaRun){b->cv + t0 * ch, b->g + t0 * vh, b->b + t0 * vh, b->qkn + t0 * 2 * kh * dim, s->ssm[slot],
                            b->ro + t0 * in, r[i].n, s->cur};
    }
    ok = ok && q4x_conv_runs(cr, runs, ch, (uint32_t)g->ssm_conv, 1, q4x_fv(f, L->conv), Q4X_SLOTS, NULL) &&
         (!side_gates || hipStreamWaitEvent(NULL, f->e_gates, 0) == hipSuccess) && /* the gates done */
         q4x_delta_runs(dr, runs, kh, vh, dim, g->rms_eps, Q4X_SLOTS, NULL);
  }
  return ok &&
         ((fused_prep && fuse_norm) ||
          q4x_gated_norm(b->ro, q4x_fv(f, L->ssm_norm), b->z, n, vh, (uint32_t)g->ssm_state, g->rms_eps, b->fo,
                         q4x_side(f, n, in, &sd), NULL)) &&
         q4x_mat(f, L->ssm_out, D, in, b->fo, in, n, b->out, D, ready) &&
         q4x_lora(f, Q4X_SITE_LIN_OUT, b->fo, in, n, b->out, D);
}

/* QSA's keys: the step's raw indexer keys (b.ikr, from b.mixed), each run's blocks it completes pooled into its own
   (q4x_ix_pool_runs), its ring then its last raw keys. proj_done: b.ikr already computed in mm_batch */
static bool runs_ix_keys(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n, bool ready,
                         bool proj_done)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, ratio = (uint32_t)g->ix_ratio;
  Q4xIxPoolRun pr[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++)
    pr[i] = (Q4xIxPoolRun){.raw = b->ikr + (uint64_t)c[i].t0 * Q4X_IX_DIM, .ring = c[i].ixr, .pooled = c[i].ixk,
                           .n_tok = c[i].n, .pos0 = c[i].pos, .block_table = c[i].block_table,
                           .page_size = KV_PAGE_TOKENS, .mpos = c[i].mpos};
  return (proj_done || q4x_mat(f, L->ix_k, Q4X_IX_DIM, D, b->mixed, D, n, b->ikr, Q4X_IX_DIM, ready)) &&
         q4x_ix_pool_runs(pr, runs, ratio, Q4X_IX_RING(ratio), &f->rope, q4x_fv(f, L->ix_k_norm), g->rms_eps, f->st);
}

/* QSA's picks: the step's indexer queries (b.iqr, from `mixed`), each run's normed and roped at its positions
   (b.iq), its tokens' blocks picked from its pooled keys (b.sel, b.npick at its rows) */
static bool runs_ix_pick(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n,
                         const float *mixed, bool ready, bool proj_done)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, ratio = (uint32_t)g->ix_ratio, blocks = (uint32_t)g->ix_top_k / ratio;
  const uint32_t heads = (uint32_t)g->ix_heads, ixq = heads * Q4X_IX_DIM;
  Q4xIxQRun qr[Q4X_MAX_RUNS];
  Q4xIxPickRun pkr[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++)
  {
    const uint64_t t0 = c[i].t0;
    qr[i] = (Q4xIxQRun){b->iqr + t0 * ixq, b->iq + t0 * ixq, c[i].n, c[i].pos, c[i].mpos};
    pkr[i] = (Q4xIxPickRun){.q = b->iq + t0 * ixq, .pooled = c[i].ixk, .sel = b->sel + t0 * blocks,
                            .npick = b->npick + t0, .n_tok = c[i].n, .pos0 = c[i].pos,
                            .block_table = c[i].block_table, .page_size = KV_PAGE_TOKENS};
  }
  return (proj_done || q4x_mat(f, L->ix_q, ixq, D, mixed, D, n, b->iqr, ixq, ready)) &&
         q4x_ix_q_runs(qr, runs, heads, &f->rope, q4x_fv(f, L->ix_q_norm), g->rms_eps, f->st) &&
         q4x_ix_pick_runs(pkr, runs, heads, ratio, blocks, b->ixs, q4x_ix_scratch(f->max_ctx, ratio), f->st);
}

/* each run's k normed and roped at its own positions (b.kr -> b.kq; with heads, q and its gate too: b.qf -> b.q,
   b.gt), then its k and v (b.vr) into its cache's rows (Q8_0: q4x_kv_put_runs) */
static bool runs_kv(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t heads)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t kvh = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim, q = (uint32_t)g->n_heads * hd;
  const uint32_t kv = kvh * hd;
  Q4xQkRun qr[Q4X_MAX_RUNS];
  Q4xKvPutRun pr[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++)
  {
    const uint64_t t0 = c[i].t0;
    qr[i] = (Q4xQkRun){b->qf + t0 * 2 * q, b->kr + t0 * kv, b->q + t0 * q, b->gt + t0 * q, b->kq + t0 * kv, c[i].n,
                       c[i].pos, c[i].mpos};
    pr[i] = (Q4xKvPutRun){.k = b->kq + t0 * kv, .v = b->vr + t0 * kv, .kc = c[i].kc, .vc = c[i].vc, .n_tok = c[i].n,
                          .pos0 = c[i].pos, .block_table = c[i].block_table, .page_size = KV_PAGE_TOKENS};
  }
  return q4x_qk_runs(qr, runs, heads, kvh, hd, &f->rope, q4x_fv(f, L->q_norm), q4x_fv(f, L->k_norm), g->rms_eps,
                     NULL) &&
         q4x_kv_put_runs(pr, runs, kv, NULL);
}

bool q4x_attention(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, heads = (uint32_t)g->n_heads, kvh = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = heads * hd, kv = kvh * hd;
  Q4xX16 sd;
  const Q4xX16 *all = q4x_side(f, n, q, &sd);
  const bool ready = n <= MM_MAX_TOKENS; /* b.x16 the mixer's mixed (q4x_mix), then the attention's output */
  const uint32_t ratio = (uint32_t)g->ix_ratio, blocks = (uint32_t)g->ix_top_k / ratio;
  /* positions below dense_lim have (pos + 1) / ratio <= blocks so every visible block is picked (0-ULP identical to
     dense attention): skip runs_ix_pick on dense prefixes/runs and unlock fa_whole_kernel<256> */
  const uint64_t dense_lim = (uint64_t)blocks * ratio + ratio - 1;
  uint32_t split_dense = 0;
  bool any_sparse = false;
  if (runs == 1 && (uint64_t)c[0].pos < dense_lim && (uint64_t)c[0].pos + c[0].n > dense_lim)
    split_dense = (uint32_t)(dense_lim - (uint64_t)c[0].pos), any_sparse = true;
  else
    for (uint32_t i = 0; i < runs; i++)
      if ((uint64_t)c[i].pos + c[i].n > dense_lim)
        any_sparse = true;
  Q4xCache c_sp;
  const Q4xCache *pick_c = c;
  uint32_t pick_runs = runs, pick_n = n;
  const float *pick_mixed = b->mixed;
  if (split_dense)
  {
    c_sp = c[0];
    c_sp.t0 = 0;
    c_sp.n = c[0].n - split_dense;
    c_sp.pos = c[0].pos + (int32_t)split_dense;
    c_sp.mpos = c[0].mpos ? c[0].mpos + (uint64_t)split_dense * MROPE_AXES : NULL;
    pick_c = &c_sp, pick_runs = 1, pick_n = c_sp.n, pick_mixed = b->mixed + ((uint64_t)c[0].t0 + split_dense) * D;
  }
  /* the indexer (its keys and picks from b.mixed, read by the attention alone): a small step's on s2 beside q, k, v and
     the cache's rows, waited for before the attention - else before the attention, b.x16 the mixed until the
     attention's output overwrites it */
  const uint32_t ixq = (uint32_t)g->ix_heads * Q4X_IX_DIM;
  const GgufTensor *it[2] = {L->ix_k, L->ix_q};
  const uint32_t ir[2] = {Q4X_IX_DIM, ixq}, ic[2] = {D, D};
  const bool side_ix = beside(f, it, ir, ic, any_sparse ? 2 : 1, n);
  bool ok = !side_ix || (to_side(f) && runs_ix_keys(f, L, c, runs, n, false, false) &&
                         (!any_sparse || runs_ix_pick(f, L, pick_c, pick_runs, pick_n, pick_mixed, false, false)));
  f->st = NULL;
  ok = ok && (!side_ix || hipEventRecord(f->e_ix, f->s2) == hipSuccess);
  bool ixk_batched = false, ixq_batched = false;
  if (ok && ready && n <= MM_BATCH_TOKENS && TY(L->q) == TY(L->k) && TY(L->q) == TY(L->v) &&
      q4x_mm_takes(f, L->q, 2 * q, D, D, 2 * q) && q4x_mm_takes(f, L->k, kv, D, D, kv) &&
      q4x_mm_takes(f, L->v, kv, D, D, kv))
  {
    MmPart parts[5] = {
        {q4x_dev(f, L->q), 2 * q, b->x16, b->qf, 2 * q},
        {q4x_dev(f, L->k), kv, b->x16, b->kr, kv},
        {q4x_dev(f, L->v), kv, b->x16, b->vr, kv},
    };
    uint32_t np = 3;
    if (!side_ix && TY(L->ix_k) == TY(L->q) && q4x_mm_takes(f, L->ix_k, Q4X_IX_DIM, D, D, Q4X_IX_DIM))
    {
      parts[np++] = (MmPart){q4x_dev(f, L->ix_k), Q4X_IX_DIM, b->x16, b->ikr, Q4X_IX_DIM};
      ixk_batched = true;
    }
    if (!side_ix && any_sparse && !split_dense && TY(L->ix_q) == TY(L->q) && q4x_mm_takes(f, L->ix_q, ixq, D, D, ixq))
    {
      parts[np++] = (MmPart){q4x_dev(f, L->ix_q), ixq, b->x16, b->iqr, ixq};
      ixq_batched = true;
    }
    ok = mm_batch(TY(L->q), D, parts, np, n, NULL);
  }
  else
  {
    ok = ok && q4x_mat(f, L->q, 2 * q, D, b->mixed, D, n, b->qf, 2 * q, ready) &&
         q4x_mat2(f, L->k, kv, b->kr, kv, L->v, kv, b->vr, kv, D, b->mixed, D, n, ready);
  }
  ok = ok && q4x_lora(f, Q4X_SITE_ATTN_Q, b->mixed, D, n, b->qf, 2 * q) &&
       q4x_lora(f, Q4X_SITE_ATTN_K, b->mixed, D, n, b->kr, kv) &&
       q4x_lora(f, Q4X_SITE_ATTN_V, b->mixed, D, n, b->vr, kv);
  ok = ok && runs_kv(f, L, c, runs, heads) &&
       (side_ix || (runs_ix_keys(f, L, c, runs, n, ready, ixk_batched) &&
                    (!any_sparse || runs_ix_pick(f, L, pick_c, pick_runs, pick_n, pick_mixed, ready && !split_dense,
                                                 ixq_batched)))) &&
       (!side_ix || hipStreamWaitEvent(NULL, f->e_ix, 0) == hipSuccess); /* the picks done */
  if (split_dense)
  {
    const uint64_t t0 = c[0].t0, ts = t0 + split_dense;
    const AttnStep st_d = {.q = b->q + t0 * q,
                           .n_tok = split_dense,
                           .pos0 = (uint32_t)c[0].pos,
                           .keys = {.k = c[0].kc, .v = c[0].vc, .n_keys = (uint32_t)c[0].pos + split_dense,
                                    .block_table = c[0].block_table},
                           .gate = b->gt + t0 * q,
                           .out = b->ao + t0 * q,
                           .x16 = all ? all->x16 : NULL,
                           .overflow = all ? all->overflow : NULL,
                           .x16_row0 = (uint32_t)t0};
    const AttnStep st_s = {.q = b->q + ts * q,
                           .n_tok = c_sp.n,
                           .pos0 = (uint32_t)c_sp.pos,
                           .keys = {.k = c[0].kc, .v = c[0].vc, .n_keys = (uint32_t)c[0].pos + c[0].n,
                                    .sel = b->sel, .npick = b->npick, .stride = blocks,
                                    .block_table = c[0].block_table},
                           .gate = b->gt + ts * q,
                           .out = b->ao + ts * q,
                           .x16 = all ? all->x16 : NULL,
                           .overflow = all ? all->overflow : NULL,
                           .x16_row0 = (uint32_t)ts};
    return ok && attn_core_run(f->attn, &st_d, NULL) && attn_core_run(f->attn, &st_s, NULL) &&
           q4x_mat(f, L->out, D, q, b->ao, q, n, b->out, D, ready) &&
           q4x_lora(f, Q4X_SITE_ATTN_O, b->ao, q, n, b->out, D);
  }
  AttnStep st[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++) /* each run over its own cache and picks, its output at its rows */
  {
    const uint64_t t0 = c[i].t0;
    const bool sparse = (uint64_t)c[i].pos + c[i].n > dense_lim;
    st[i] = (AttnStep){.q = b->q + t0 * q,
                       .n_tok = c[i].n,
                       .pos0 = (uint32_t)c[i].pos,
                       .keys = {.k = c[i].kc, .v = c[i].vc, .n_keys = (uint32_t)c[i].pos + c[i].n,
                                .sel = sparse ? b->sel + t0 * blocks : NULL,
                                .npick = sparse ? b->npick + t0 : NULL,
                                .stride = sparse ? blocks : 0,
                                .block_table = c[i].block_table},
                       .gate = b->gt + t0 * q,
                       .out = b->ao + t0 * q,
                       .x16 = all ? all->x16 : NULL,
                       .overflow = all ? all->overflow : NULL,
                       .x16_row0 = (uint32_t)t0};
  }
  return ok && attn_core_run_many(f->attn, st, runs, NULL) &&
         q4x_mat(f, L->out, D, q, b->ao, q, n, b->out, D, ready) &&
         q4x_lora(f, Q4X_SITE_ATTN_O, b->ao, q, n, b->out, D);
}

/* the cache rows alone (the MTP head's seeding): k and v of b.mixed's tokens, k normed and roped; the indexer's keys */
bool q4x_attention_kv(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, kvh = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim, kv = kvh * hd;
  const bool ready = n <= MM_MAX_TOKENS;
  return q4x_mat2(f, L->k, kv, b->kr, kv, L->v, kv, b->vr, kv, D, b->mixed, D, n, ready) && /* b.x16: mixed */
         runs_kv(f, L, c, runs, 0) && runs_ix_keys(f, L, c, runs, n, ready, false);
}
