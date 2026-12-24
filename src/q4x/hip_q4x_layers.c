/* Qwen's layer blocks (q4x_impl.h), each llama.cpp's math: the matrices, the mixer into b.mixed and b.inj, and
   DeltaNet (attention and QSA live in hip_q4x_attn.c) */
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
#include "q4x_impl.h"
#include "osmos/err.h"


#define TY(t) q4x_type(f, (t))
bool q4x_mm_takes(const Q4xForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, uint32_t xs, uint32_t ys)
{
  if (q4x_is_w4a4(f, t))
    return false;
  const bool ok_t = mm_known(TY(t)) || (f->bf16_mm && TY(t) == QTYPE_BF16);
  return ok_t && mm_fits(TY(t), rows, cols) && xs >= cols && ys >= rows;
}

/* a small step's work beside the main stream's on s2 (the shared expert's way): only a matvec's - an mm converts its
   input into b.x16, which the main stream's matmuls read meanwhile. `ts` the work's weights (rows, cols each): every
   one the matvec's, else none goes to s2 */
bool q4x_beside(const Q4xForward *f, const GgufTensor *const *ts, const uint32_t *rows, const uint32_t *cols,
                int nt, uint32_t n)
{
  if (f->sub_step || n > Q4X_SIDE_STEP)
    return false;
  for (int i = 0; i < nt; i++)
    if (q4x_mm_takes(f, ts[i], rows[i], cols[i], cols[i], rows[i]))
      return false;
  return true;
}

/* s2 to wait for the main stream's work so far (its inputs written), then take the calls; side_spin's delay first */
bool q4x_to_side(Q4xForward *f)
{
  if (hipEventRecord(f->e_mix, f->s0) != hipSuccess || hipStreamWaitEvent(f->s2, f->e_mix, 0) != hipSuccess)
    return false;
  f->st = f->s2;
  return !f->side_spin || q4x_spin(f->side_spin, f->s2);
}

bool q4x_embed_rows(const Q4xForward *f, const int32_t *tok, uint32_t n, float *out)
{
  const GgufTensor *e = f->w->embed;
  return q4x_rows(e->type, q4x_dev(f, e), e->bytes / e->dims[1], (uint32_t)e->dims[0], tok, n, out, f->s0);
}

/* a matrix's device bytes, sliced at row `row0` for concatenated weights (Qwen4's down+inject, qkv+gate, beta+alpha) */
static const void *dev_at(const Q4xForward *f, const GgufTensor *t, uint64_t row0)
{
  const uint8_t *p = q4x_dev(f, t);
  if (!row0)
    return p;
  if (q4x_is_w4a4(f, t))
    return p + (row0 / W4A4_TILE_ROWS) * ((uint64_t)t->dims[0] / W4A4_GROUP) * W4A4_SUBTILE_BYTES;
  const uint64_t tb = gpu_tensor_bytes_dq(t, q4x_dq_type(f, t));
  return p + row0 * (tb / t->dims[1]);
}

static W4a4Act w4_act_for(const Q4xForward *f, uint32_t cols, uint32_t n)
{
  const bool on_s2 = f->st && f->st == f->s2;
  return on_s2 ? (W4a4Act){f->b.w4_sq, f->b.w4_ssx, cols, n} : (W4a4Act){f->b.w4_q, f->b.w4_sx, cols, n};
}

static bool mat_at(Q4xForward *f, const GgufTensor *t, uint64_t row0, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready)
{
  const void *w = dev_at(f, t, row0);
  if (q4x_is_w4a4(f, t))
  {
    const W4a4Act act = w4_act_for(f, cols, n);
    return w4a4_quant_x(x, xs, n, cols, &act, f->st) && w4a4_mat(w, rows, cols, &act, n, y, ys, f->st);
  }
  if (!q4x_mm_takes(f, t, rows, cols, xs, ys))
    return mv_strided(TY(t), w, rows, cols, x, xs, n, y, ys, f->st);
  return mm_tokens(TY(t), w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->b.x16, f->b.overflow, ready, f->st);
}

static bool mat2_at(Q4xForward *f, const GgufTensor *t0, uint64_t row0, uint32_t rows0, float *y0, uint32_t ys0,
                    const GgufTensor *t1, uint64_t row1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
                    const float *x, uint32_t xs, uint32_t n, bool ready)
{
  if (q4x_is_w4a4(f, t0) && q4x_is_w4a4(f, t1))
  {
    const W4a4Act act = w4_act_for(f, cols, n);
    const W4a4Out outs[2] = {
        {dev_at(f, t0, row0), rows0, y0, ys0},
        {dev_at(f, t1, row1), rows1, y1, ys1},
    };
    return w4a4_quant_x(x, xs, n, cols, &act, f->st) && w4a4_mat_multi(outs, 2, cols, &act, n, f->st);
  }
  const bool mm0 = q4x_mm_takes(f, t0, rows0, cols, xs, ys0), mm1 = q4x_mm_takes(f, t1, rows1, cols, xs, ys1);
  if (!mm0 && !mm1 && t0 == t1 && ys0 >= rows0 && ys1 >= rows1 && (row0 + rows0 == row1 || row1 + rows1 == row0))
  {
    const bool flip = row1 + rows1 == row0;
    const MvOut out[2] = {
        {flip ? y1 : y0, flip ? rows1 : rows0, flip ? ys1 : ys0},
        {flip ? y0 : y1, flip ? rows0 : rows1, flip ? ys0 : ys1},
    };
    return mv_joint(TY(t0), dev_at(f, t0, flip ? row1 : row0), cols, x, xs, n, out, 2, f->st);
  }
  if (!mm0 || !mm1 || TY(t0) != TY(t1))
    return mat_at(f, t0, row0, rows0, cols, x, xs, n, y0, ys0, ready) &&
           mat_at(f, t1, row1, rows1, cols, x, xs, n, y1, ys1, ready || mm0);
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

bool q4x_mat_n(Q4xForward *f, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
               uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  if (k == 1)
    return q4x_mat(f, t[0], rows[0], cols, x, xs, n, y[0], ys[0], ready);
  if (k == 2)
    return q4x_mat2(f, t[0], rows[0], y[0], ys[0], t[1], rows[1], y[1], ys[1], cols, x, xs, n, ready);
  if (f->int4 && k <= W4A4_JOINT_MAX)
  {
    bool all_w4 = true;
    for (uint32_t i = 0; all_w4 && i < k; i++)
      all_w4 = q4x_is_w4a4(f, t[i]);
    if (all_w4)
    {
      const W4a4Act act = w4_act_for(f, cols, n);
      W4a4Out outs[W4A4_JOINT_MAX];
      for (uint32_t i = 0; i < k; i++)
        outs[i] = (W4a4Out){q4x_dev(f, t[i]), rows[i], y[i], ys[i]};
      return w4a4_quant_x(x, xs, n, cols, &act, f->st) && w4a4_mat_multi(outs, k, cols, &act, n, f->st);
    }
  }
  const uint32_t type = TY(t[0]);
  bool all_mm = k <= MM_BATCH_MAX && n <= MM_MAX_TOKENS && q4x_mm_takes(f, t[0], rows[0], cols, xs, ys[0]);
  for (uint32_t i = 1; all_mm && i < k; i++)
    all_mm = TY(t[i]) == type && q4x_mm_takes(f, t[i], rows[i], cols, xs, ys[i]);
  if (all_mm)
  {
    MmPart parts[MM_BATCH_MAX];
    for (uint32_t i = 0; i < k; i++)
      parts[i] = (MmPart){q4x_dev(f, t[i]), rows[i], f->b.x16, y[i], ys[i]};
    return (ready || mm_x16(x, xs, n, cols, f->b.x16, f->b.overflow, f->st)) &&
           mm_batch(type, cols, parts, k, n, f->st);
  }
  for (uint32_t i = 0; i < k; i++) /* b.x16 holds x once ready or an mm converted it (mat2_at's) */
  {
    if (!mat_at(f, t[i], 0, rows[i], cols, x, xs, n, y[i], ys[i], ready))
      return false;
    ready = ready || q4x_mm_takes(f, t[i], rows[i], cols, xs, ys[i]);
  }
  return true;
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

bool q4x_overflow_ok(Q4xForward *f, char *err)
{
  bool hit = false;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    Q4xForward *st = f->stages[d] ? f->stages[d] : f;
    if (st->b.pin_overflow && *st->b.pin_overflow)
    {
      hit = true;
      char rerr[OSMOS_ERR] = "";
      if (ns > 1u)
        (void)hipSetDevice(st->device_id);
      overflow_reset(&st->ovf, rerr);
    }
  }
  if (hit && ns > 1u)
    (void)hipSetDevice(f->device_id);
  if (!hit)
    return true;
  return osmos_fail(err, "an activation past f16's range (mm's): the step refused, its results not to be read");
}

bool q4x_overflow_settle_all(Q4xForward *f, char *err)
{
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    Q4xForward *st = f->stages[d] ? f->stages[d] : f;
    if (ns > 1u && hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: hipSetDevice(%d) failed", st->device_id);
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

void q4x_overflow_reset_all(Q4xForward *f)
{
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    Q4xForward *st = f->stages[d] ? f->stages[d] : f;
    if (ns > 1u)
      (void)hipSetDevice(st->device_id);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&st->ovf, rerr);
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
}

const float *q4x_fv(const Q4xForward *f, const GgufTensor *t) { return (const float *)q4x_dev(f, t); }

bool q4x_inj_wait(Q4xForward *f)
{
  if (!f->inj_side)
    return true;
  f->inj_side = false;
  return hipStreamWaitEvent(f->s0, f->e_inj, 0) == hipSuccess;
}

/* the inject (b.inj = inject . b.xn): a small step's on s2, from the norm's output, beside the down, silu, up and
   gated mean - the same kernel on the same inputs, the same bits (the shared expert's way, q4x_moe_shared) */
static bool inject_of(Q4xForward *f, const GgufTensor *inject, uint64_t row0, uint32_t n, uint32_t hc, uint32_t hd)
{
  Q4xBuf *b = &f->b;
  if (!q4x_beside(f, &inject, &hc, &hd, 1, n))
    return mat_at(f, inject, row0, hc, hd, b->xn, hd, n, b->inj, hc, false);
  const bool ok = q4x_to_side(f) && mat_at(f, inject, row0, hc, hd, b->xn, hd, n, b->inj, hc, false);
  f->st = f->s0;
  return ok && hipEventRecord(f->e_inj, f->s2) == hipSuccess && (f->inj_side = true);
}

/* the mixer's up and gated mean (b.mixed, its f16 beside): mm_run_gated_mean - the mean the up's epilogue, the up's
   F32 (b.gate, hc n_embd a token) neither written nor read back - from the silu's f16 at x16 (NULL: the two calls,
   the up from b.lo). the same bits either way */
static bool up_mean(Q4xForward *f, const GgufTensor *up, uint32_t n, uint32_t hc, uint32_t D, uint32_t r,
                    const void *x16, bool need_x16)
{
  Q4xBuf *b = &f->b;
  const uint32_t hd = hc * D;
  Q4xX16 sd;
  const Q4xX16 *ms = need_x16 ? q4x_side(f, n, D, &sd) : NULL;
  if (x16 && q4x_mm_takes(f, up, hd, r, r, hd) &&
      mm_run_gated_mean(TY(up), q4x_dev(f, up), hc, D, r, x16, n, b->xn, b->mixed, ms ? ms->x16 : NULL,
                        ms ? ms->row0 : 0, b->overflow, f->st))
    return true;
  return (x16 && q4x_mm_takes(f, up, hd, r, r, hd) ? mm_run(TY(up), q4x_dev(f, up), hd, r, x16, n, b->gate, hd, f->st)
                                                   : q4x_mat(f, up, hd, r, b->lo, r, n, b->gate, hd, false)) &&
         q4x_hc_gated_mean(b->xn, b->gate, n, hc, D, b->mixed, ms, f->s0);
}

/* the mixer's down, silu, then up_mean: a small step's down and silu one launch (mm_run_silu: its f16 into b.x16b -
   b.x16 the down's own input meanwhile), the same bits as the two; otherwise the two, the silu's f16 into b.xe16 -
   the routed experts' f16, theirs only after the mixer in the stream's order (a step past Q4X_SIDE_STEP is one
   stream's), so no memory more: a buffer of its own can tip a big step past the GPU's memory */
static bool down_up(Q4xForward *f, const GgufTensor *down, const GgufTensor *up, uint32_t n, uint32_t hc, uint32_t D,
                    uint32_t r, bool ready, bool need_x16)
{
  Q4xBuf *b = &f->b;
  const uint32_t hd = hc * D;
  const float scale = 1.0f / (float)hc;
  const bool up_mm = ready && q4x_mm_takes(f, up, hd, r, r, hd);
  if (ready && n <= MM_SILU_MAX_TOKENS && q4x_mm_takes(f, down, r, hd, hd, r) && up_mm &&
      mm_run_silu(TY(down), q4x_dev(f, down), r, hd, b->x16, n, b->lo, r, scale, b->x16b, b->overflow, f->st))
    return up_mean(f, up, n, hc, D, r, b->x16b, need_x16);
  const Q4xX16 sx = {b->xe16, b->overflow, r, 0}; /* the silu's f16 for up_mean: b.x16 the mixer's input meanwhile */
  return q4x_mat(f, down, r, hd, b->xn, hd, n, b->lo, r, ready) &&
         q4x_scale_silu(b->lo, (uint64_t)n * r, scale, up_mm ? &sx : NULL, f->s0) &&
         up_mean(f, up, n, hc, D, r, up_mm ? b->xe16 : NULL, need_x16);
}

bool q4x_mix(Q4xForward *f, const GgufTensor *norm, const GgufTensor *down, const GgufTensor *up,
             const GgufTensor *inject, uint32_t n, bool combine, bool need_x16)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd, hd = hc * D, r = (uint32_t)g->hc_rank;
  Q4xX16 sd;
  /* each op's output its f16 too (side): the matmul after it ready; b.x16 then the mixed input's, for the block's */
  const bool ready = n <= MM_MAX_TOKENS;
  const bool down_mm = ready && q4x_mm_takes(f, down, r, hd, hd, r);
  if (!q4x_inj_wait(f)) /* the last inject done: b.inj read here, b.xn written */
    return false;
  /* a prompt's step (past Q4X_SIDE_STEP, where s2 stops and n blocks saturate all CUs): the norm and its inject one
     launch (q4x_hc_norm_inject_t: xn not read back, mv's bits) where the inject is F32, BF16 or Q8_0. smaller steps
     keep the two (4*n parallel blocks for the norm, inject overlapped on s2) */
  const uint64_t inj_row0 = inject && inject == down ? r : 0; /* fused hc_*_down_inject: [down (r); inject (hc)] */
  const Q4xX16 *dsd = down_mm ? q4x_side(f, n, hd, &sd) : NULL;
  if (n > Q4X_SIDE_STEP && inject &&
      (TY(inject) == QTYPE_F32 || TY(inject) == QTYPE_Q8_0 || TY(inject) == QTYPE_BF16) && inject->dims[0] == hd &&
      inject->dims[1] >= inj_row0 + hc &&
      q4x_hc_norm_inject_t(b->h, b->out, b->inj, n, hc, D, 1.0f / (float)hc, q4x_fv(f, norm), g->rms_eps, b->xn, dsd,
                           TY(inject), dev_at(f, inject, inj_row0), b->inj, combine, f->s0))
    return down_up(f, down, up, n, hc, D, r, ready, need_x16);
  return (combine ? q4x_hc_combine_norm(b->h, b->out, b->inj, n, hc, D, 1.0f / (float)hc, q4x_fv(f, norm), g->rms_eps,
                                        b->xn, dsd, f->s0)
                  : q4x_hc_norm(b->h, q4x_fv(f, norm), n, hc, D, g->rms_eps, b->xn, dsd, f->s0)) &&
         (!inject || inject_of(f, inject, inj_row0, n, hc, hd)) && down_up(f, down, up, n, hc, D, r, ready, need_x16);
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
  const bool side_gates = q4x_beside(f, gt, gr, gc, 2, n);
  const uint32_t kh = (uint32_t)g->ssm_groups, dim = (uint32_t)g->ssm_state;
  uint32_t max_tok = 0;
  if (f->gs)
    max_tok = f->gs->max_len;
  else
    for (uint32_t i = 0; i < runs; i++)
      if (r[i].n > max_tok)
        max_tok = r[i].n;
  const bool fused_prep = (uint32_t)g->ssm_conv == 4 && dim == Q4X_SSM_STATE && max_tok > 0;
  const bool prep_gates = fused_prep && !side_gates && max_tok <= 8;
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
    ok = mm_batch(TY(L->qkv), D, parts, 4, n, f->s0) && q4x_lora(f, Q4X_SITE_LIN_QKV, b->mixed, D, n, b->qkv, ch) &&
         q4x_lora(f, Q4X_SITE_LIN_Z, b->mixed, D, n, b->z, in) &&
         q4x_lora(f, Q4X_SITE_LIN_A, b->mixed, D, n, b->al, vh) &&
         q4x_lora(f, Q4X_SITE_LIN_B, b->mixed, D, n, b->be, vh) &&
         (prep_gates || q4x_ssm_gates(b->al, b->be, q4x_fv(f, L->dt), q4x_fv(f, L->a), n, vh, b->g, b->b, f->s0));
  }
  else
  {
    ok = !side_gates || q4x_to_side(f);
    ok = ok &&
         mat2_at(f, L->alpha, alpha_row0, vh, b->al, vh, L->beta, 0, vh, b->be, vh, D, b->mixed, D, n,
                 !side_gates && ready) &&
         q4x_lora(f, Q4X_SITE_LIN_A, b->mixed, D, n, b->al, vh) &&
         q4x_lora(f, Q4X_SITE_LIN_B, b->mixed, D, n, b->be, vh) &&
         (prep_gates || q4x_ssm_gates(b->al, b->be, q4x_fv(f, L->dt), q4x_fv(f, L->a), n, vh, b->g, b->b, f->st));
    f->st = f->s0;
    ok = ok && (!side_gates || hipEventRecord(f->e_gates, f->s2) == hipSuccess) &&
         mat2_at(f, L->qkv, 0, ch, b->qkv, ch, L->gate, gate_row0, in, b->z, in, D, b->mixed, D, n, ready) &&
         q4x_lora(f, Q4X_SITE_LIN_QKV, b->mixed, D, n, b->qkv, ch) &&
         q4x_lora(f, Q4X_SITE_LIN_Z, b->mixed, D, n, b->z, in);
  }
  const bool out_mm = ready && q4x_mm_takes(f, L->ssm_out, D, in, in, D);
  const Q4xX16 *out_sd = out_mm ? q4x_side(f, n, in, &sd) : NULL;
  const bool drop_fo = out_sd != NULL && (!f->recur || !f->visit);
  const bool fuse_norm = f->gs != NULL || (dim == Q4X_SSM_STATE && max_tok <= 8);
  if (f->gs)
  {
    const Q4xSsmPrepCtrl pc = {b->qkv, prep_gates ? b->al : NULL, prep_gates ? b->be : NULL, b->cv, b->qkn,
                               prep_gates ? b->g : NULL, prep_gates ? b->b : NULL, f->dev_ctrl->state[slot][0],
                               f->dev_ctrl->off, f->dev_ctrl->len, f->dev_ctrl->cur, runs, f->gs->max_len == 1u};
    const Q4xDeltaFusedCtrl dc = {b->cv, b->g, b->b, b->z, b->qkn, b->fo, f->dev_ctrl->state[slot][1],
                                  f->dev_ctrl->off, f->dev_ctrl->len, f->dev_ctrl->cur, runs, n, f->gs->max_len};
    ok = ok &&
         q4x_ssm_prep_ctrl(&pc, kh, vh, dim, (uint32_t)g->ssm_conv, q4x_fv(f, L->conv),
                           prep_gates ? q4x_fv(f, L->dt) : NULL, prep_gates ? q4x_fv(f, L->a) : NULL, g->rms_eps,
                           Q4X_SLOTS, f->s0) &&
         (!side_gates || hipStreamWaitEvent(f->s0, f->e_gates, 0) == hipSuccess) &&
         q4x_delta_fused_ctrl(&dc, kh, vh, dim, g->rms_eps, Q4X_SLOTS, q4x_fv(f, L->ssm_norm), out_sd, f->s0);
  }
  else if (fused_prep)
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
                           Q4X_SLOTS, f->s0) &&
         (!side_gates || hipStreamWaitEvent(f->s0, f->e_gates, 0) == hipSuccess) && /* the gates done */
         q4x_delta_fused_runs(dr, runs, kh, vh, dim, g->rms_eps, Q4X_SLOTS, true,
                              fuse_norm ? q4x_fv(f, L->ssm_norm) : NULL, fuse_norm ? out_sd : NULL, f->s0);
  }
  else if (fuse_norm)
  {
    Q4xConvRun cr[Q4X_MAX_RUNS];
    Q4xDeltaNormRun dr[Q4X_MAX_RUNS];
    for (uint32_t i = 0; i < runs; i++)
    {
      const Q4xSeq *s = r[i].s;
      const uint64_t t0 = r[i].t0;
      cr[i] = (Q4xConvRun){b->qkv + t0 * ch, s->conv[slot], b->cv + t0 * ch, r[i].n, s->cur};
      dr[i] = (Q4xDeltaNormRun){b->cv + t0 * ch, b->g + t0 * vh, b->b + t0 * vh, b->z + t0 * in,
                                b->qkn + t0 * 2 * kh * dim, s->ssm[slot], b->fo + t0 * in, r[i].n, s->cur, (uint32_t)t0};
    }
    ok = ok && q4x_conv_runs(cr, runs, ch, (uint32_t)g->ssm_conv, 1, q4x_fv(f, L->conv), Q4X_SLOTS, f->s0) &&
         (!side_gates || hipStreamWaitEvent(f->s0, f->e_gates, 0) == hipSuccess) && /* the gates done */
         q4x_delta_fused_runs(dr, runs, kh, vh, dim, g->rms_eps, Q4X_SLOTS, false, q4x_fv(f, L->ssm_norm), out_sd,
                              f->s0);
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
    ok = ok && q4x_conv_runs(cr, runs, ch, (uint32_t)g->ssm_conv, 1, q4x_fv(f, L->conv), Q4X_SLOTS, f->s0) &&
         (!side_gates || hipStreamWaitEvent(f->s0, f->e_gates, 0) == hipSuccess) && /* the gates done */
         q4x_delta_runs(dr, runs, kh, vh, dim, g->rms_eps, Q4X_SLOTS, f->s0);
  }
  return ok &&
         (fuse_norm ||
          q4x_gated_norm(b->ro, q4x_fv(f, L->ssm_norm), b->z, n, vh, (uint32_t)g->ssm_state, g->rms_eps,
                         drop_fo ? NULL : b->fo, out_sd, f->s0)) &&
         q4x_mat(f, L->ssm_out, D, in, b->fo, in, n, b->out, D, ready) &&
         q4x_lora(f, Q4X_SITE_LIN_OUT, b->fo, in, n, b->out, D);
}
