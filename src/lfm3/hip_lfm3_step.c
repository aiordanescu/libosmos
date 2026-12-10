/* the lfm3 forward's step (osmos/lfm3/forward.h): the runs checked; the tokens' embedding; each layer - its operator
   (the short convolution, or attention full or in a window: a run's each, its own state) and its SwiGLU, each normed
   after and added to the residual (Liquid's sandwich norms); then the kept rows' final norm and the tied head. one
   math: every matrix the matvec's over the whole step (mv_strided: a token's sums its own), the attention the
   decode's (q35_attn_decode, Q35_ATTN_DECODE_MAX tokens a call) - a token's bits however its sequence is split into
   steps or shares one */
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/cpu/par.h"
#include "osmos/gpu/attn_shape.h"
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"
#include "lfm3_impl.h"
#include "osmos/err.h"

/* a read's matrix on mm: its table's types (mm_known), and BF16 where the model's matrices are (f->bf16_mm: mm takes
   BF16 by name - its f16 the value's where f16 holds it, a read's sums not the matvec's bits; osmos1.7b reads apart) */
static bool mm_takes(const Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  return (mm_known(t->type) || (t->type == QTYPE_BF16 && f->bf16_mm)) && mm_fits(t->type, rows, cols);
}

/* y = W x: a decode's the matvec (mv_strided: a token's sums its own), a read's the matrix cores where mm takes the
   type and shape (mm_tokens, f16 x: a token's sums its own), else the matvec */
static bool mat(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
                bool read)
{
  if (read && mm_takes(f, t, rows, cols))
    return mm_tokens(t->type, lfm3_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow,
                     false, f->st);
  return mv_strided(t->type, lfm3_dev(f, t), rows, cols, x, cols, n, y, rows, f->st);
}

/* x's f16 once for the matrices on it (mm_x16_whole): true when x16 holds all n rows (a read on the matrix cores) -
   then mat16's matrices read it, not each converting x again; false (not a read, or refused): each converts its own */
static bool x16_once(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                     bool read)
{
  return read && mm_takes(f, t, rows, cols) && n <= f->max_tokens &&
         mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st);
}

/* mat on x, its f16 already whole in x16 (have16: x16_once's) where the matrix is mm's - the same bits */
static bool mat16(Lfm3Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                  float *y, bool read, bool have16)
{
  if (have16 && read && mm_takes(f, t, rows, cols))
    return mm_tokens_x16(t->type, lfm3_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
  return mat(f, t, rows, cols, x, n, y, read);
}

/* two matrices on x (its f16 already whole in x16 when have16): one paired mm_tokens_x16 launch when mm takes both and
   their types match (reads x16 once, identical per-matrix math), else each matrix on its own */
static bool mat2_16(Lfm3Forward *f, const GgufTensor *t0, uint32_t r0, float *y0, const GgufTensor *t1, uint32_t r1,
                    float *y1, uint32_t cols, const float *x, uint32_t n, bool read, bool have16)
{
  if (have16 && read && t0->type == t1->type && mm_takes(f, t0, r0, cols) && mm_takes(f, t1, r1, cols))
    return mm_tokens_x16(t0->type, lfm3_dev(f, t0), r0, y0, r0, lfm3_dev(f, t1), r1, y1, r1, cols, f->x16, n, f->st);
  return mat16(f, t0, r0, cols, x, n, y0, read, have16) && mat16(f, t1, r1, cols, x, n, y1, read, have16);
}

static bool op_takes(const Lfm3Forward *f, int l, uint32_t D)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  return g->kind[l] == LFM3_CONV ? mm_takes(f, L->in_proj, 3 * D, D)
                                 : mm_takes(f, L->q, (uint32_t)(g->n_heads * g->head_dim), D);
}

/* the FFN's gate and up on xn, its f16 once (fused with the norm before it when have16) and paired in one launch;
   when f->npu is active during prompt reads, statically splits [0, NPU_DENSE_LFM3_COLS) to XDNA 2 (direct strided
   drain into ga/up, 100% split & batch invariant!) and [NPU_DENSE_LFM3_COLS, ff) to GPU mm_tokens_x16 concurrently */
static bool ffn_in(Lfm3Forward *f, const Lfm3Layer *L, uint32_t ff, uint32_t D, uint32_t n, float *ga, float *up,
                   bool read, bool have16)
{
  const bool xn16 = have16 || x16_once(f, L->ffn_gate, ff, D, f->xn, n, read);
  if (read && f->npu && xn16 && L->ffn_gate->type == QTYPE_Q8_0 && L->ffn_up->type == QTYPE_Q8_0 &&
      ff > NPU_DENSE_LFM3_COLS && ga == f->ga && up == f->up)
  {
    const uint32_t nc = NPU_DENSE_LFM3_COLS, gpu_r = ff - nc;
    const uint32_t slices = (n + NPU_DENSE_TOKENS - 1) / NPU_DENSE_TOKENS;
    const uint64_t row_bytes = (uint64_t)(D / 32u) * 34u;
    const uint64_t w_npu_bytes = (uint64_t)nc * row_bytes;
    const uint8_t *wg = (const uint8_t *)lfm3_dev(f, L->ffn_gate);
    const uint8_t *wu = (const uint8_t *)lfm3_dev(f, L->ffn_up);
    if (slices > f->npu_slices ||
        hipEventRecord(f->npu_ready, (hipStream_t)f->st) != hipSuccess ||
        hipStreamWaitEvent(f->npu_st, f->npu_ready, 0) != hipSuccess ||
        !npu_pack_a_dense(f->xn, n, D, NPU_DENSE_LFM3_MTILE, (uint8_t *)npu_a(f->npu), f->npu_st) ||
        hipEventRecord(f->npu_packed, f->npu_st) != hipSuccess ||
        !mm_tokens_x16(QTYPE_Q8_0, wg + w_npu_bytes, gpu_r, ga + nc, ff, wu + w_npu_bytes, gpu_r, up + nc, ff, D,
                       f->x16, n, f->st) ||
        !gpu_event_wait(f->npu_packed, false))
      return false;
    for (uint32_t s = 0; s < slices; s++)
    {
      f->npu_wg[s] = wg, f->npu_wu[s] = wu;
      f->npu_c0[s] = ga + (uint64_t)s * NPU_DENSE_TOKENS * ff;
      f->npu_c1[s] = up + (uint64_t)s * NPU_DENSE_TOKENS * ff;
    }
    char nerr[OSMOS_ERR] = "";
    if (!npu_run(f->npu, NPU_DENSE_GU, QTYPE_Q8_0, slices, f->npu_wg, f->npu_wu, w_npu_bytes, f->npu_c0, f->npu_c1,
                 nerr))
      return fprintf(stderr, "lfm3: the NPU: %s\n", nerr), false;
    return true;
  }
  return mat2_16(f, L->ffn_gate, ff, ga, L->ffn_up, ff, up, D, f->xn, n, read, xn16);
}

static bool conv(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool have16)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd;
  Lfm3ConvRun cr[LFM3_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
    cr[r] = (Lfm3ConvRun){f->bcx + (uint64_t)run[r].off * 3 * D, run[r].s->conv[l],
                          f->u + (uint64_t)run[r].off * D, run[r].len, run[r].s->cur};
  return mat16(f, L->in_proj, 3 * D, D, f->xn, n, f->bcx, read, have16) &&
         lfm3_shortconv_runs(cr, runs, D, (uint32_t)g->conv_taps, lfm3_fv(f, L->conv), LFM3_CONV_SLOTS, f->st) &&
         mat(f, L->out_proj, D, D, f->u, n, f->y, read);
}

/* every run's K and V rows into its cache in one launch: a full layer's at their positions, a sliding layer's ring at
   pos % ring - a step's rows past the ring's end wrapped to its start */
static bool kv_put_runs(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, const float *vf, int l, bool sliding,
                        uint32_t kv)
{
  const uint64_t row = q4x_kv_row_bytes(kv);
  Q4xKvPutRun pr[2 * LFM3_MAX_RUNS];
  uint32_t n_pr = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    const Lfm3Run *r = &run[i];
    const float *k = f->kr + (uint64_t)r->off * kv, *v = vf + (uint64_t)r->off * kv;
    const uint32_t p = (uint32_t)r->s->pos;
    if (!sliding)
    {
      pr[n_pr++] = (Q4xKvPutRun){.k = k, .v = v, .kc = f->kc_pool[l], .vc = f->vc_pool[l], .n_tok = r->len,
                                 .pos0 = p, .block_table = r->s->kv.d_pages, .page_size = KV_PAGE_TOKENS};
      continue;
    }
    uint8_t *kc = r->s->kc[l], *vc = r->s->vc[l];
    const uint32_t at = p % f->ring;
    const uint32_t first = at + r->len > f->ring ? f->ring - at : r->len;
    pr[n_pr++] = (Q4xKvPutRun){.k = k, .v = v, .kc = kc + at * row, .vc = vc + at * row, .n_tok = first};
    if (first < r->len)
      pr[n_pr++] = (Q4xKvPutRun){.k = k + (uint64_t)first * kv, .v = v + (uint64_t)first * kv, .kc = kc, .vc = vc,
                                 .n_tok = r->len - first};
  }
  return q4x_kv_put_runs(pr, n_pr, kv, f->st);
}

typedef struct
{
  const float *ik;
  float *cent;
  int32_t *mem;
  uint32_t b0;
  atomic_bool failed;
} Lfm3ClosePar;

static void lfm3_close_range(void *arg, uint64_t r0, uint64_t r1)
{
  Lfm3ClosePar *p = arg;
  for (uint64_t i = r0; i < r1; i++)
    if (!lsa_block(p->ik + i * LSA_WINDOW * LSA_DIM, p->b0 + (uint32_t)i, p->cent + i * LSA_BUCKETS * LSA_DIM,
                   p->mem + i * LSA_BUCKETS * LSA_CAP))
      atomic_store_explicit(&p->failed, true, memory_order_relaxed);
}

/* a full layer's blocks closed up to `want` (each its 512 keys indexed): its index vectors to the host, Ward there
   (src/lsa's lsa_block), its buckets back - every full layer's at once (the count the sequence's) */
static bool close_blocks(Lfm3Forward *f, Lfm3Seq *s, int l, uint32_t want, uint32_t from, bool defer)
{
  /* defer: the step reads none of them (every read below sparse_from) - the closer's (osmos/gpu/lsa_close.h), the
     step's GPU never waiting on the host; a batch it refused closed here as before */
  for (uint32_t b0 = from; b0 < want; b0 += f->close_max)
  {
    const uint32_t k = want - b0 < f->close_max ? want - b0 : f->close_max;
    const int32_t *pg = s->kv.h_pages + b0;
    if (defer && lsa_closer_queue(f->closer, f->ik_pool[l], b0, k, pg, f->cent_pool[l], f->mem_pool[l], &s->broken, f->st))
      continue;
    for (uint32_t i = 0; i < k; i++)
      if (hipMemcpyAsync(f->h_ik + (uint64_t)i * LSA_WINDOW * LSA_DIM,
                         f->ik_pool[l] + (uint64_t)(uint32_t)pg[i] * LSA_WINDOW * LSA_DIM,
                         (uint64_t)LSA_WINDOW * LSA_DIM * F, hipMemcpyDeviceToHost, f->st) != hipSuccess)
        return false;
    if (!gpu_stream_drain((void *)f->st))
      return false;
    if (k > 1)
    {
      Lfm3ClosePar p = {f->h_ik, f->h_cent, f->h_mem, b0, false};
      cpu_par_rows(k, 1, lfm3_close_range, &p);
      if (atomic_load_explicit(&p.failed, memory_order_relaxed))
        return false;
    }
    else
    {
      for (uint32_t i = 0; i < k; i++)
        if (!lsa_block(f->h_ik + (uint64_t)i * LSA_WINDOW * LSA_DIM, b0 + i,
                       f->h_cent + (uint64_t)i * LSA_BUCKETS * LSA_DIM, f->h_mem + (uint64_t)i * LSA_BUCKETS * LSA_CAP))
          return false;
    }
    for (uint32_t i = 0; i < k; i++)
    {
      const uint64_t p = (uint32_t)pg[i];
      if (hipMemcpyAsync(f->cent_pool[l] + p * LSA_BUCKETS * LSA_DIM,
                         f->h_cent + (uint64_t)i * LSA_BUCKETS * LSA_DIM, (uint64_t)LSA_BUCKETS * LSA_DIM * F,
                         hipMemcpyHostToDevice, f->st) != hipSuccess ||
          hipMemcpyAsync(f->mem_pool[l] + p * LSA_BUCKETS * LSA_CAP, f->h_mem + (uint64_t)i * LSA_BUCKETS * LSA_CAP,
                         (uint64_t)LSA_BUCKETS * LSA_CAP * 4, hipMemcpyHostToDevice, f->st) != hipSuccess)
        return false;
    }
    if (!gpu_stream_drain((void *)f->st))
      return false;
  }
  return true;
}

/* LSA on a full layer's run: its keys indexed (the zero tail's dims, post-norm; the rotation leaves them), the blocks
   they close bucketed; a decode's tokens each its read (the blocks closed before its window) and its attention over
   the read alone; a prompt's tokens from sparse_from the same reads in a batch (F32 scores) and their attention on
   the matrix cores over them, those before dense (*dense: the run's first tokens left to the dense attention) */
static bool lsa_attention(Lfm3Forward *f, const Lfm3Run *R, int l, const float *gt, bool read, uint32_t *dense)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim;
  const uint32_t q = H * hd, kv = KV * hd, P = (uint32_t)R->s->pos, n = R->len;
  const LsaDims fd = lfm3_free_dims(g);
  Lfm3Seq *s = R->s;
  *dense = n;
  if (!lsa_index_paged_gpu(f->kr + (uint64_t)R->off * kv, n, kv, KV, 1, hd, &fd, f->wk[l], true, f->ik_pool[l], P,
                           s->kv.d_pages, KV_PAGE_TOKENS, f->st))
    return false;
  if (read)
  {
    const uint32_t d = P >= f->sparse_from ? 0 : f->sparse_from - P < n ? f->sparse_from - P : n, m = n - d;
    if (!close_blocks(f, s, l, (P + n) / LSA_WINDOW, s->closed, !m)) /* (none of them read: the closer's) */
      return false;
    *dense = d;
    if (!m)
      return true;
    const uint64_t at = (uint64_t)R->off + d;
    const AttnStep st = {.q = f->qr + at * q,
                         .n_tok = m,
                         .pos0 = P + d,
                         .keys = {.k = f->kc_pool[l], .v = f->vc_pool[l], .n_keys = P + n,
                                  .block_table = s->kv.d_pages, .lists = f->lists, .counts = f->counts,
                                  .stride = LSA_READ_MAX},
                         .gate = gt + at * H,
                         .out = f->att + at * q,
                         .read = true};
    return lsa_index_gpu(f->qr + at * q, m, q, KV, H / KV, hd, &fd, f->wq[l], false, f->iqb, f->st) &&
           lsa_read_batch_paged_gpu(f->iqb, m, P + d, f->cent_pool[l], f->mem_pool[l], (P + n) / LSA_WINDOW,
                                    s->kv.d_pages, f->lsa_sc, f->sub_n, f->max_buckets, f->lists, f->counts, f->st) &&
           attn_core_run(f->attn[0], &st, f->st);
  }
  if (P + n <= f->sparse_from) /* a decode below sparse_from: the dense attention's, as a prompt's rows there (its
                                  blocks still closed: the reads past it) - LSA's read every step cost 6% of decode */
    return close_blocks(f, s, l, (P + n) / LSA_WINDOW, s->closed, true);
  uint32_t closed = s->closed;
  for (uint32_t t = 0; t < n; t++)
  {
    const uint64_t at = (uint64_t)R->off + t;
    const uint32_t want = (P + t) / LSA_WINDOW;
    if (!close_blocks(f, s, l, want, closed, false) ||
        !lsa_index_gpu(f->qr + at * q, 1, q, KV, H / KV, hd, &fd, f->wq[l], false, f->iq, f->st) ||
        !lsa_read_paged_gpu(f->iq, P + t, f->cent_pool[l], f->mem_pool[l], want, s->kv.d_pages, f->lsa_s, f->list,
                            f->list_n, f->st) ||
        !attn_core_run(f->attn[0],
                       &(AttnStep){.q = f->qr + at * q,
                                   .n_tok = 1,
                                   .pos0 = P + t,
                                   .keys = {.k = f->kc_pool[l], .v = f->vc_pool[l], .n_keys = P + t + 1,
                                            .block_table = s->kv.d_pages, .lists = f->list,
                                            .counts = (const int32_t *)f->list_n, .stride = LSA_READ_MAX},
                                   .gate = gt + at * H,
                                   .out = f->att + at * q},
                       f->st))
      return false;
    closed = want > closed ? want : closed;
  }
  *dense = 0;
  return close_blocks(f, s, l, (P + n) / LSA_WINDOW, closed, true);
}

/* batched LSA on a full layer's decode step (!read): indexes all runs' keys in one launch, all sparse runs' queries
   in one launch, runs exact double-precision LSA reads across sequences in one batch, and attends via attn_core_run_many;
   runs still below sparse_from are appended to dsteps for batched dense attention */
static bool lsa_decode_runs(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, const float *gt, AttnStep *dsteps,
                            uint32_t *n_dense)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim;
  const uint32_t q = H * hd, kv = KV * hd;
  const LsaDims fd = lfm3_free_dims(g);
  LsaIndexRun kidx[LFM3_MAX_RUNS], qidx[LFM3_MAX_RUNS];
  uint32_t sparse_run[LFM3_MAX_RUNS], n_qidx = 0;
  for (uint32_t r = 0; r < runs; r++)
    kidx[r] = (LsaIndexRun){.src = f->kr + (uint64_t)run[r].off * kv, .out = f->ik_pool[l], .n = run[r].len,
                            .pos0 = (uint32_t)run[r].s->pos, .block_table = run[r].s->kv.d_pages,
                            .page_size = KV_PAGE_TOKENS};
  bool ok = lsa_index_runs_gpu(kidx, runs, kv, KV, 1, hd, &fd, f->wk[l], true, f->st);
  for (uint32_t r = 0; ok && r < runs; r++)
  {
    const Lfm3Run *R = &run[r];
    Lfm3Seq *s = R->s;
    const uint32_t P = (uint32_t)s->pos, nr = R->len;
    const uint64_t o = R->off;
    if (P + nr <= f->sparse_from)
    {
      ok = close_blocks(f, s, l, (P + nr) / LSA_WINDOW, s->closed, true);
      if (ok)
        dsteps[(*n_dense)++] = (AttnStep){.q = f->qr + o * q,
                                          .n_tok = nr,
                                          .pos0 = P,
                                          .keys = {.k = f->kc_pool[l], .v = f->vc_pool[l], .n_keys = f->max_ctx,
                                                   .block_table = s->kv.d_pages},
                                          .gate = gt + o * H,
                                          .out = f->att + o * q};
      continue;
    }
    const uint32_t want = (P + nr - 1) / LSA_WINDOW;
    ok = close_blocks(f, s, l, want, s->closed, false);
    const uint32_t closed = want > s->closed ? want : s->closed;
    ok = ok && close_blocks(f, s, l, (P + nr) / LSA_WINDOW, closed, true);
    qidx[n_qidx] = (LsaIndexRun){.src = f->qr + o * q, .out = f->iqb + o * LSA_DIM, .n = nr};
    sparse_run[n_qidx++] = r;
  }
  if (!ok || !n_qidx)
    return ok;
  ok = lsa_index_runs_gpu(qidx, n_qidx, q, KV, H / KV, hd, &fd, f->wq[l], false, f->st);
  uint64_t *ksc = f->sub_n >= 2 ? (uint64_t *)f->lsa_sc : lsa_scratch_keys(f->lsa_s);
  const uint32_t kcap = f->sub_n >= 2 ? f->sub_n / 2 : 1;
  LsaReadRun rb[LSA_RUNS_MAX];
  AttnStep ast[LSA_RUNS_MAX];
  uint32_t nb = 0;
  for (uint32_t si = 0; ok && si < n_qidx; si++)
  {
    const Lfm3Run *R = &run[sparse_run[si]];
    Lfm3Seq *s = R->s;
    const uint32_t P = (uint32_t)s->pos;
    for (uint32_t t = 0; ok && t < R->len; t++)
    {
      const uint64_t at = (uint64_t)R->off + t;
      rb[nb] = (LsaReadRun){.iq = f->iqb + at * LSA_DIM, .cent = f->cent_pool[l], .members = f->mem_pool[l],
                            .p = P + t, .blocks = (P + t) / LSA_WINDOW, .out = f->lists + at * LSA_READ_MAX,
                            .n = (uint32_t *)f->counts + at, .block_table = s->kv.d_pages};
      ast[nb] = (AttnStep){.q = f->qr + at * q,
                           .n_tok = 1,
                           .pos0 = P + t,
                           .keys = {.k = f->kc_pool[l], .v = f->vc_pool[l], .n_keys = P + t + 1,
                                    .block_table = s->kv.d_pages, .lists = f->lists + at * LSA_READ_MAX,
                                    .counts = f->counts + at, .stride = LSA_READ_MAX},
                           .gate = gt + at * H,
                           .out = f->att + at * q};
      if (++nb == LSA_RUNS_MAX)
      {
        ok = lsa_read_runs_gpu(rb, nb, ksc, kcap, f->max_buckets, f->st) &&
             attn_core_run_many(f->attn[0], ast, nb, f->st);
        nb = 0;
      }
    }
  }
  if (ok && nb)
    ok = lsa_read_runs_gpu(rb, nb, ksc, kcap, f->max_buckets, f->st) &&
         attn_core_run_many(f->attn[0], ast, nb, f->st);
  return ok;
}

static bool attention(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool have16)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = H * hd, kv = KV * hd;
  const bool sliding = g->kind[l] == LFM3_SLIDING;
  /* q, k, v and the gate on xn: n == 1 into contiguous f->jo (zero JointOut SGPR overhead at U=8), n > 1 via mv_joint */
  const bool joint = !read && f->j_attn[l];
  const bool joint1 = joint && n == 1;
  float *qf = joint1 ? f->jo : f->qf, *kf = joint1 ? f->jo + q : f->kf, *vf = joint1 ? f->jo + q + kv : f->vf;
  float *gt = joint1 ? f->jo + q + 2 * kv : f->g;
  const MvOut aout[4] = {{f->qf, q, q}, {f->kf, kv, kv}, {f->vf, kv, kv}, {f->g, H, H}};
  const bool xn16 = !joint && (have16 || x16_once(f, L->q, q, D, f->xn, n, read)); /* (q, k, v and the gate on one f16) */
  bool ok = joint1  ? mv_strided(L->q->type, f->j_attn[l], q + 2 * kv + H, D, f->xn, D, 1, f->jo, q + 2 * kv + H, f->st)
            : joint ? mv_joint(L->q->type, f->j_attn[l], D, f->xn, D, n, aout, 4, f->st)
                    : mat2_16(f, L->q, q, f->qf, L->k, kv, f->kf, D, f->xn, n, read, xn16) &&
                          mat2_16(f, L->v, kv, f->vf, L->gate, H, f->g, D, f->xn, n, read, xn16);
  const float *qn = lfm3_fv(f, L->q_norm), *kn = lfm3_fv(f, L->k_norm);
  if (ok && sliding)
  {
    Q4xQkRun qr[LFM3_MAX_RUNS];
    for (uint32_t r = 0; r < runs; r++)
    {
      const uint64_t o = run[r].off;
      qr[r] = (Q4xQkRun){qf + o * q, kf + o * kv, f->qr + o * q, NULL, f->kr + o * kv, run[r].len, run[r].s->pos, NULL};
    }
    ok = q4x_qk_runs(qr, runs, H, KV, hd, &f->rope_swa, qn, kn, g->rms_eps, f->st);
  }
  else
  {
    for (uint32_t stg = 0; ok && stg < f->stages; stg++)
    {
      Q4xQkRun qr[LFM3_MAX_RUNS];
      uint32_t nr = 0;
      for (uint32_t r = 0; r < runs; r++)
        if (run[r].s->stage == stg)
        {
          const uint64_t o = run[r].off;
          qr[nr++] = (Q4xQkRun){qf + o * q, kf + o * kv, f->qr + o * q, NULL, f->kr + o * kv, run[r].len,
                                run[r].s->pos, NULL};
        }
      if (nr)
        ok = q4x_qk_runs(qr, nr, H, KV, hd, &f->rope_full[stg], qn, kn, g->rms_eps, f->st);
    }
  }
  ok = ok && kv_put_runs(f, run, runs, vf, l, sliding, kv);
  AttnStep dsteps[LFM3_MAX_RUNS];
  uint32_t n_dense = 0;
  if (ok && f->lsa && g->kind[l] == LFM3_FULL && !read)
    ok = lsa_decode_runs(f, run, runs, l, gt, dsteps, &n_dense);
  else
    for (uint32_t r = 0; ok && r < runs; r++)
    {
      const Lfm3Run *R = &run[r];
      const uint64_t o = R->off;
      uint32_t dense = R->len; /* the run's first tokens the dense attention's (LSA's reads the rest) */
      if (f->lsa && g->kind[l] == LFM3_FULL)
        ok = lsa_attention(f, R, l, gt, read, &dense);
      if (ok && dense)
        dsteps[n_dense++] = (AttnStep){.q = f->qr + o * q,
                                       .n_tok = read ? dense : R->len,
                                       .pos0 = (uint32_t)R->s->pos,
                                       .keys = {.k = sliding ? R->s->kc[l] : f->kc_pool[l],
                                                .v = sliding ? R->s->vc[l] : f->vc_pool[l],
                                                .n_keys = sliding ? f->ring : f->max_ctx,
                                                .block_table = sliding ? NULL : R->s->kv.d_pages},
                                       .gate = gt + o * H,
                                       .out = f->att + o * q,
                                       .read = read};
    }
  if (ok && n_dense)
    ok = attn_core_run_many(f->attn[sliding], dsteps, n_dense, f->st);
  return ok && mat(f, L->out, D, q, f->att, n, f->y, read);
}

/* a layer: its operator and its SwiGLU, each on xn (the norm before it, already made) and each one launch after into
   the residual with the next norm (ops_rms_add_rms: the post-norm, the add, the next pre-norm - the FFN's, then the
   next layer's attention's; the last layer's none) */
static bool layer(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool *xn16)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  const float *next = l + 1 < g->n_layers ? lfm3_fv(f, f->w->layer[l + 1].attn_norm) : NULL;
  const bool joint = !read && f->j_ffn[l];
  const bool joint1 = joint && n == 1;
  float *ga = joint1 ? f->jo : f->ga, *up = joint1 ? f->jo + ff : f->up;
  const MvOut fout[2] = {{f->ga, ff, ff}, {f->up, ff, ff}};
  const bool can_x16 = read && n <= f->max_tokens && n <= MM_X16_ROWS_MAX;
  const bool ffn16 = can_x16 && mm_takes(f, L->ffn_gate, ff, D);
  const bool dn16 = can_x16 && mm_takes(f, L->ffn_down, D, ff);
  const bool next16 = next && can_x16 && op_takes(f, l + 1, D);
  const bool ok =
      (g->kind[l] == LFM3_CONV ? conv(f, run, runs, l, n, read, *xn16) : attention(f, run, runs, l, n, read, *xn16)) &&
      (ffn16 ? ops_rms_add_rms_x16(f->h, f->y, lfm3_fv(f, L->post_attn_norm), lfm3_fv(f, L->ffn_norm), g->rms_eps, D,
                                   n, f->xn, f->x16, f->overflow, f->st)
             : ops_rms_add_rms(f->h, f->y, lfm3_fv(f, L->post_attn_norm), lfm3_fv(f, L->ffn_norm), g->rms_eps, D, n,
                               f->xn, f->st)) &&
      (joint1  ? mv_strided(L->ffn_gate->type, f->j_ffn[l], 2 * ff, D, f->xn, D, 1, f->jo, 2 * ff, f->st)
       : joint ? mv_joint(L->ffn_gate->type, f->j_ffn[l], D, f->xn, D, n, fout, 2, f->st)
               : ffn_in(f, L, ff, D, n, ga, up, read, ffn16)) &&
      (dn16 ? ops_swiglu_x16(ga, up, ff, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->st) &&
                  mm_tokens_x16(L->ffn_down->type, lfm3_dev(f, L->ffn_down), D, f->y, D, NULL, 0, NULL, 0, ff, f->x16,
                                n, f->st)
            : ops_swiglu(ga, up, ff, INFINITY, NULL, n, f->act, f->st) && mat(f, L->ffn_down, D, ff, f->act, n, f->y, read)) &&
      (next16 ? ops_rms_add_rms_x16(f->h, f->y, lfm3_fv(f, L->post_ffn_norm), next, g->rms_eps, D, n, f->xn, f->x16,
                                    f->overflow, f->st)
              : ops_rms_add_rms(f->h, f->y, lfm3_fv(f, L->post_ffn_norm), next, g->rms_eps, D, n, f->xn, f->st));
  *xn16 = next16;
  return ok;
}

/* the step (lfm3_step_runs); keep_from: rows below it not kept whatever the prompts say (lfm3_step's: its last rows) */
static bool step(Lfm3Forward *f, Lfm3Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                 bool read, uint32_t keep_from, bool honor_prompt, char *err)
{
  if (!f || !seqs || !lens || !tokens || !runs || runs > LFM3_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or past LFM3_MAX_RUNS runs");
  f->kv_full = false; /* (this step's refusal alone: a check failing first leaves no earlier one's) */
  if (!overflow_settle(&f->ovf, err)) /* (a reset the last step owes: refused with its cause while it fails) */
    return false;
  (void)lsa_closer_join(f->closer); /* every bucket an earlier step queued in place (a failed one: its sequence
                                       broken - refused below) */
  f->rows = 0; /* no row kept until the step runs: a refused one leaves none, not the step before's through a
                  half-rewritten slot table */
  Lfm3Run run[LFM3_MAX_RUNS];
  uint32_t n = 0, kept = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    Lfm3Seq *s = seqs[r];
    if (!s || s->f != f || !lens[r])
      return osmos_fail(err, "a run of no sequence, of another forward, or of no tokens");
    if (s->broken)
      return osmos_fail(err, "a sequence after a failed step: load it, or make another");
    for (uint32_t k = 0; k < r; k++)
      if (seqs[k] == s)
        return osmos_fail(err, "a sequence twice in one step");
    if ((uint64_t)n + lens[r] > f->max_tokens || (uint64_t)s->pos + lens[r] > f->max_ctx)
      return osmos_fail(err, "the tokens past the forward's step, or a sequence past its context");
    run[r] = (Lfm3Run){s, n, lens[r]};
    for (uint32_t t = 0; t < lens[r]; t++)
    {
      const bool keep = n + t >= keep_from && (!honor_prompt || !s->prompt_end || s->pos + t + 1 >= s->prompt_end);
      f->slot[n + t] = keep ? (int32_t)kept : -1;
      kept += keep;
    }
    n += lens[r];
  }
  if (kept > f->logit_rows)
    return osmos_fail(err, "a step's kept rows past the logits' (Lfm3Options' logit_rows)");
  const Lfm3Geometry *g = &f->w->geo;
  uint32_t stage[LFM3_MAX_RUNS]; /* each run's stage after the step: the least whose span holds its positions */
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t end = (uint64_t)run[r].s->pos + run[r].len;
    stage[r] = run[r].s->stage;
    while (stage[r] + 1 < f->stages && end > f->stage[stage[r] + 1].from)
      stage[r]++;
  }
  for (uint32_t i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= g->n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
  {
    KvSeqPages *sp[LFM3_MAX_RUNS];
    uint64_t target[LFM3_MAX_RUNS];
    for (uint32_t r = 0; r < runs; r++)
      sp[r] = &run[r].s->kv, target[r] = (uint64_t)run[r].s->pos + run[r].len;
    if (!kv_pool_reserve_gpu(f->kv_pool, sp, target, runs, f->st, &f->kv_full, err))
      return false;
  }
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  bool ok = true;
  for (uint32_t r = 0; r < runs; r++) /* a crossing: the full layers' cached keys turned to the new stage first */
  {
    Lfm3Seq *s = run[r].s;
    for (int l = 0; ok && stage[r] != s->stage && l < g->n_layers; l++)
      if (g->kind[l] == LFM3_FULL)
        ok = lfm3_kv_turn_paged(f->kc_pool[l], (uint32_t)s->pos, (uint32_t)g->n_kv_heads, (uint32_t)g->head_dim,
                                &f->rope_full[s->stage], &f->rope_full[stage[r]], s->kv.d_pages, KV_PAGE_TOKENS, f->st);
    if (stage[r] != s->stage)
      s->stage = stage[r], s->turned = (uint32_t)s->pos, s->back = 0;
  }
  memcpy(f->pin_tok, tokens, (size_t)n * 4);
  bool xn16 = read && n <= f->max_tokens && n <= MM_X16_ROWS_MAX && g->n_layers > 0 && op_takes(f, 0, D);
  ok = ok && hipMemcpyAsync(f->tok, f->pin_tok, (size_t)n * 4, hipMemcpyHostToDevice, f->st) == hipSuccess &&
            ops_embed(f->w->embd->type, lfm3_dev(f, f->w->embd), D, f->tok, n, 1, f->h, f->st) &&
            (xn16 ? ops_rms_x16(f->h, D, D, lfm3_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, f->xn, D, f->x16,
                                f->overflow, f->st)
                  : ops_rms(f->h, D, D, lfm3_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, f->xn, D, f->st));
  const uint64_t T = f->df ? (uint64_t)f->df->geo.n_taps * D : 0; /* a token's taps (the drafter's) */
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    ok = layer(f, run, runs, l, n, read, &xn16);
    if (ok && f->df && f->tap_of[l] >= 0) /* the drafter's feature: the layer's output, every row of the step */
      ok = hipMemcpy2DAsync(f->taps + (uint64_t)f->tap_of[l] * D, T * F, f->h, (uint64_t)D * F, (uint64_t)D * F, n,
                            hipMemcpyDeviceToDevice, (hipStream_t)f->st) == hipSuccess;
    if (ok && f->tap && (ok = gpu_stream_drain((void *)f->st)))
      f->tap(f->tap_arg, l, "residual", f->h, n, D);
  }
  /* the kept rows' residuals gathered (skipped when every row is kept in place), then final norm and tied head */
  const float *h_kept = kept == n ? f->h : f->hk;
  if (kept && kept < n)
    for (uint32_t row = 0; ok && row < n; row++)
      if (f->slot[row] >= 0)
        ok = hipMemcpyAsync(f->hk + (uint64_t)f->slot[row] * D, f->h + (uint64_t)row * D, (uint64_t)D * F,
                            hipMemcpyDeviceToDevice, f->st) == hipSuccess;
  if (ok && kept)
    ok = ops_rms(h_kept, D, D, lfm3_fv(f, f->w->out_norm), g->rms_eps, kept, f->xf, D, f->st) &&
         mv_strided(f->head_type, f->head, V, D, f->xf, D, kept, f->logits, V, f->st);
  /* f->overflow is only written by mm_x16 during reads: skip its D2H on decode steps; spin-wait on decode */
  ok = ok && (!read || overflow_read(&f->ovf, f->st)) && gpu_stream_wait(f->wait_ev, f->st, !read);
  const int32_t over = ok && read ? *f->pin_overflow : 0;
  f->rows = ok && !over ? n : 0;
  if (!ok || over)
  {
    (void)lsa_closer_join(f->closer);
    if (f->npu_st)
      (void)gpu_stream_drain(f->npu_st);
    (void)gpu_stream_drain((void *)f->st);
    for (uint32_t r = 0; r < runs; r++)
    {
      kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos);
      run[r].s->broken = true;
    }
    if (read)
      { char rerr_[OSMOS_ERR] = ""; overflow_reset(&f->ovf, rerr_); } /* (failing: owed, the next step says so) */
    return osmos_fail(err, "%s", over ? "an activation past f16's range in a read (the step refused)"
                                       : "a GPU call failed in the step (its sequences refused until a load)");
  }
  f->steps++;
  for (uint32_t r = 0; r < runs; r++)
  {
    Lfm3Seq *s = run[r].s;
    s->step_pos0 = s->pos, s->step_t0 = run[r].off, s->step_n = run[r].len, s->step_id = f->steps; /* its taps' rows */
    s->pos += (int32_t)run[r].len, s->cur = (s->cur + run[r].len) % LFM3_CONV_SLOTS;
    if (f->lsa)
      s->closed = (uint32_t)s->pos / LSA_WINDOW; /* every full layer's blocks closed to here (lsa_attention's) */
    s->back = s->back + run[r].len < LFM3_MAX_BACK ? s->back + run[r].len : LFM3_MAX_BACK;
  }
  return true;
}

bool lfm3_step_runs(Lfm3Forward *f, Lfm3Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                    char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, false, 0, true, err);
}

bool lfm3_step_read(Lfm3Forward *f, Lfm3Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                    char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, true, 0, true, err);
}

bool lfm3_step(Lfm3Forward *f, Lfm3Seq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[OSMOS_ERR])
{
  if (!f || !s || !n || !rows || rows > n || rows > f->logit_rows)
    return osmos_fail(err, "a step of no tokens, or more rows than tokens or the logits'");
  if (!step(f, &s, &n, 1, tokens, n > LFM3_MV_TOKENS, n - rows, false, err))
    return false;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (!f->pin_logits && !gpu_bufs_host(&f->bufs, f->ledger, &f->pin_logits, (uint64_t)f->logit_rows * V * F))
    return osmos_fail(err, "out of pinned host memory (the logits)");
  return hipMemcpy(f->pin_logits, f->logits, (uint64_t)rows * V * F, hipMemcpyDeviceToHost) == hipSuccess ||
         osmos_fail(err, "a GPU call failed (the logits' copy)");
}

const float *lfm3_logits(const Lfm3Forward *f) { return f ? f->pin_logits : NULL; }

void lfm3_kept(const Lfm3Forward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot, f->rows, f->logits, (uint32_t)f->w->geo.n_vocab, f->ids, f->argmax, f->st, NULL, NULL, NULL};
}

const float *lfm3_row_logits(const Lfm3Forward *f, uint32_t row)
{
  KeptView k;
  lfm3_kept(f, &k);
  return kept_row(&k, row);
}

bool lfm3_greedy(Lfm3Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  KeptView k;
  lfm3_kept(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}
