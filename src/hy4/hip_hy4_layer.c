/* a hy4 layer's blocks (the reference's HYV4FlashDecoderLayer): Engram's residual; iHC around MLA (a sparse layer's
   indexer choosing its keys, a sliding one's window in its ring); iHC around the MLP (dense, or the latent MoE: each
   expert read once for the tokens that picked it). every op a token's own sums: its bits whatever the step */
#include <math.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "hy4_impl.h"

/* y = W x: a decode's the matvec (mv_strided: a token's sums its own), a read's the matrix cores where mm takes the
   type and shape (mm_tokens: MM_MAX_TOKENS a launch through f->x16, a token's sums its own), else the matvec */
static bool mat(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                float *y, bool read)
{
  if (read && mm_known(type) && mm_fits(type, rows, cols))
    return mm_tokens(type, w, rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false, f->st);
  return mv_strided(type, w, rows, cols, x, cols, n, y, rows, f->st);
}

bool hy4_mat_raw(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                 float *y, bool read)
{
  return mat(f, type, w, rows, cols, x, n, y, read);
}

bool hy4_mat(Hy4Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read)
{
  return mat(f, t->type, hy4_dev(f, t), rows, cols, x, n, y, read);
}

/* a read's matrices on one x (t1 NULL: one): a pair of one type in one launch where mm takes both, x's f16 made once
   for a run of them (ready: f->x16 holds x's already - set after a call whose x16 is x's whole, a step of at most
   MM_MAX_TOKENS), else each its own mat - every matrix's sums its own, the same bits either way */
static bool mat_on(Hy4Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols,
                   uint32_t n, bool read, bool *ready)
{
  if (!(read && mm_known(t->type) && mm_fits(t->type, rows, cols)))
    return mat(f, t->type, hy4_dev(f, t), rows, cols, x, n, y, read);
  const bool ok = mm_tokens(t->type, hy4_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16,
                            f->overflow, *ready, f->st);
  *ready = ok && n <= MM_MAX_TOKENS;
  return ok;
}

bool hy4_mat_pair(Hy4Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const bool both = t1 && read && t1->type == t0->type && mm_known(t0->type) && mm_fits(t0->type, rows0, cols) &&
                    mm_fits(t1->type, rows1, cols);
  if (!both)
    return mat_on(f, t0, rows0, y0, x, cols, n, read, ready) && (!t1 || mat_on(f, t1, rows1, y1, x, cols, n, read, ready));
  const bool ok = mm_tokens(t0->type, hy4_dev(f, t0), rows0, y0, rows0, hy4_dev(f, t1), rows1, y1, rows1, cols, x, cols,
                            n, f->x16, f->overflow, *ready, f->st);
  *ready = ok && n <= MM_MAX_TOKENS;
  return ok;
}

bool hy4_joint(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, float *out)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
    ok = mat(f, j->run[r].type, j->run[r].w, j->run[r].rows, cols, x, 1, out + j->run[r].off, false);
  return ok;
}

bool hy4_joint_n(Hy4Forward *f, const Hy4Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
  {
    const uint32_t nm = j->run[r].n_mem;
    if (nm == 1)
    {
      const uint32_t m = j->run[r].mem[0], rows = j->run[r].m_rows[0];
      ok = mv_strided(j->run[r].type, j->run[r].w, rows, cols, x, cols, n, dsts[m], rows, f->st);
    }
    else
    {
      MvOut outs[HY4_JOINT_MAX];
      for (uint32_t k = 0; k < nm; k++)
      {
        const uint32_t m = j->run[r].mem[k], rows = j->run[r].m_rows[k];
        outs[k] = (MvOut){dsts[m], rows, rows};
      }
      ok = mv_joint(j->run[r].type, j->run[r].w, cols, x, cols, n, outs, nm, f->st);
    }
  }
  return ok;
}

/* a read's per-head absorption: every head's slice of x packed to contiguous per-head tiled f16 once (mm_x16_heads,
   skipping unused rope columns for k_b and keeping xts = cols for tight L2 locality), then one mm_group over the
   layer's heads - each head's sums mm_run's, the same bits as a head at a time. MM_MAX_TOKENS a chunk */
static bool heads_mm(Hy4Forward *f, const void *const *tab, uint32_t heads, uint32_t rows, uint32_t cols,
                     const float *x, uint32_t xs, uint32_t xh, uint32_t n, float *y, uint32_t ys, const uint32_t *yo)
{
  bool ok = true;
  for (uint32_t a = 0; ok && a < n; a += MM_MAX_TOKENS)
  {
    const uint32_t c = n - a < MM_MAX_TOKENS ? n - a : MM_MAX_TOKENS;
    const uint32_t c16 = (c + MM_TILE - 1) / MM_TILE * MM_TILE;
    ok = mm_x16_heads(x + (uint64_t)a * xs, xs, c, heads, xh, cols, f->x16, f->overflow, f->st) &&
         hy4_head_meta(f->hcnt, f->head_xo, heads, (int32_t)c, c16 * cols, f->st) &&
         mm_group(QTYPE_Q8_0, tab, f->hcnt, heads, c, rows, cols, f->x16, f->head_xo, cols, y + (uint64_t)a * ys, yo,
                  ys, f->st);
  }
  return ok;
}

/* Engram's residual. its projection on the matvec in a read too: its gate a signed square root of a normed dot - a
   dot near 0 magnifies its input's rounding (the matrix cores' f16 too coarse there) */
static bool engram(Hy4Forward *f, uint32_t n, int l)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  int e = 0;
  for (int k = 0; k < l; k++)
    e += g->engram[k];
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc, dim = (uint32_t)g->engram_dim;
  const uint32_t cols = (uint32_t)((g->engram_ngram - 1) * g->engram_heads);
  return hy4_engram_layer(f, e, n) && hy4_engram_rows(f->eg_rows, hy4_fv(f, L->eg_lookup_norm), cols, dim, n, f->emb, f->st) &&
         hy4_seen(f, "eg_x", l, f->emb, (uint64_t)n * cols * dim, false) &&
         hy4_mat(f, L->eg_kv, (hc + 1) * D, cols * dim, f->emb, n, f->ekv, false) && /* (both maths: see engram()) */
         hy4_engram_update(f->h, f->ekv, hy4_fv(f, L->eg_kv_b), hy4_fv(f, L->eg_gate), hy4_fv(f, L->eg_hc_scale),
                           hy4_fv(f, L->eg_pre_gamma), hc, D, n, f->st);
}

/* a run's selections, HY4_SCORE_ROWS tokens at a time (the score scratch's) */
static bool select_runs(Hy4Forward *f, const float *ixw, const float *groups, const int32_t *block_table, uint32_t off,
                        uint32_t len, uint32_t IH, uint32_t ID, uint32_t pool, uint32_t top, bool read)
{
  bool ok = true;
  for (uint32_t a = 0; ok && a < len; a += HY4_SCORE_ROWS)
  {
    const uint32_t m = len - a < HY4_SCORE_ROWS ? len - a : HY4_SCORE_ROWS, o = off + a;
    const uint32_t mg = (uint32_t)f->pin_pos[o + m - 1] / pool + 1;
    ok = hy4_ix_select_paged(f->ixq + (uint64_t)o * IH * ID, ixw + (uint64_t)o * IH, groups, IH, ID, pool, top,
                             f->pos + o, m, mg, f->scores, f->sel + (uint64_t)o * top, f->n_sel + o, read,
                             f->ix_spread, block_table, KV_PAGE_TOKENS, f->st);
  }
  return ok;
}

/* a sparse layer's indexer across all runs: one ops_rms over all n tokens, then batched rows_at, ix_pool_at and
   ix_select across the runs (2..4 launches instead of 15 * runs) */
static bool indexer_runs(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, const float *ixk,
                         const float *ixw, bool read)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t ID = (uint32_t)g->ix_dim, IH = (uint32_t)g->ix_heads, pool = (uint32_t)g->ix_pool;
  const uint32_t top = (uint32_t)(g->ix_topk / g->ix_pool);
  const uint64_t score_floats =
      (uint64_t)(f->max_tokens < HY4_SCORE_ROWS ? f->max_tokens : HY4_SCORE_ROWS) * ((uint64_t)f->max_ctx / pool + 1);
  Hy4RowsAtRun rruns[HY4_MAX_RUNS];
  Hy4IxPoolRun pruns[HY4_MAX_RUNS];
  Hy4IxSelectRun sruns[HY4_MAX_RUNS];
  bool all_small = !read;
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    const uint32_t m = run[r].len;
    Hy4Seq *s = run[r].s;
    rruns[r] = (Hy4RowsAtRun){s->keys[l], f->ixkn + o * ID, f->pos + o, m};
    pruns[r] = (Hy4IxPoolRun){s->keys[l], f->pos + o, f->groups_pool[l], m, s->kv.d_pages, KV_PAGE_TOKENS};
    const uint32_t mg = (uint32_t)f->pin_pos[o + m - 1] / pool + 1;
    sruns[r] = (Hy4IxSelectRun){f->ixq + o * IH * ID, ixw + o * IH, f->groups_pool[l], f->pos + o, f->sel + o * top,
                                f->n_sel + o, m, mg, s->kv.d_pages, KV_PAGE_TOKENS};
    if (m > HY4_SCORE_ROWS)
      all_small = false;
  }
  bool ok = ops_rms(ixk, ID, ID, hy4_fv(f, L->ix_k_norm), g->rms_eps, n, f->ixkn, ID, f->st) &&
            hy4_rows_at_runs(rruns, runs, ID, f->kring, f->st) &&
            hy4_ix_pool_at_runs(pruns, runs, f->kring, hy4_dev(f, L->ix_pool_value), hy4_dev(f, L->ix_pool_gate),
                                hy4_fv(f, L->ix_pool_ape), hy4_fv(f, L->ix_pool_norm), ID, pool, (uint32_t)g->rope_dim,
                                g->rms_eps, f->freqs_sparse, f->st);
  if (ok && all_small)
    return hy4_ix_select_runs(sruns, runs, IH, ID, pool, top, f->scores, score_floats, false, f->ix_spread, f->st);
  for (uint32_t r = 0; ok && r < runs; r++)
    ok = select_runs(f, ixw, f->groups_pool[l], run[r].s->kv.d_pages, run[r].off, run[r].len, IH, ID, pool, top, read);
  return ok;
}

/* DFly2's snapshot (a draft layer reads this one): the run's last rows' picks and counts, into its sequence's */
static bool dfly_snap(Hy4Forward *f, Hy4Seq *s, int l, uint32_t off, uint32_t len)
{
  const int slot = f->dfly ? f->dfly_slot[l] : -1;
  if (slot < 0)
    return true;
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t top = (uint32_t)(g->ix_topk / g->ix_pool), keep = len < HY4_DFLY_KEEP ? len : HY4_DFLY_KEEP;
  const uint32_t from = off + len - keep;
  return hipMemcpyAsync(s->dsel + (uint64_t)slot * HY4_DFLY_KEEP * top, f->sel + (uint64_t)from * top,
                        (uint64_t)keep * top * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess &&
         hipMemcpyAsync(s->dn + (uint64_t)slot * HY4_DFLY_KEEP, f->n_sel + from, (uint64_t)keep * 4,
                        hipMemcpyDeviceToDevice, f->st) == hipSuccess;
}

static bool attention(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, bool read)
{
  double t = f->pf.on > 1 ? hy4_now() : 0;
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const bool sw = g->sliding[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads[l], ql = (uint32_t)g->q_lora;
  const uint32_t nope = (uint32_t)g->nope_dim, rd = (uint32_t)g->rope_dim, lat = (uint32_t)g->kv_lora;
  const uint32_t vd = (uint32_t)g->v_dim, qk = nope + rd, row = lat + rd, ID = (uint32_t)g->ix_dim;
  const uint32_t IH = (uint32_t)g->ix_heads, top = (uint32_t)(g->ix_topk / g->ix_pool);
  const float *freqs = sw ? f->freqs_swa : f->freqs_sparse; /* (the scale qk's: the core's desc) */
  /* the matrices on xn: a token's one joint (its outputs in jo_attn), n > 1 decode mv_joint straight into each buffer */
  const bool joint1 = n == 1 && !read, joint_n = n > 1 && !read;
  const Hy4Joint *J = &f->j_attn[l];
  float *qr = joint1 ? f->jo_attn + J->off[0] : f->qr, *kva = joint1 ? f->jo_attn + J->off[1] : f->kva;
  float *gt = joint1 ? f->jo_attn + J->off[2] : f->gt, *ixk = joint1 ? f->jo_attn + J->off[3] : f->ixk;
  float *ixw = joint1 ? f->jo_attn + J->off[4] : f->ixw;
  float *dsts[5] = {qr, kva, gt, ixk, ixw};
  bool on_xn = false, on_qres = false; /* (each input's f16 made once: hy4_mat_pair's ready) */
  bool ok = hy4_seen(f, "attn_x", l, f->xn, (uint64_t)n * D, false) &&
            (joint1    ? hy4_joint(f, J, D, f->xn, f->jo_attn)
             : joint_n ? hy4_joint_n(f, J, D, f->xn, n, dsts)
                       : hy4_mat_pair(f, L->q_a, ql, qr, L->kv_a, row, kva, f->xn, D, n, read, &on_xn) &&
                             hy4_mat_pair(f, L->gate, H * vd, gt, sw ? NULL : L->ix_k, ID, ixk, f->xn, D, n, read, &on_xn) &&
                             (sw || hy4_mat(f, L->ix_proj, IH, D, f->xn, n, ixw, read)));
  ok = ok && hy4_part_done(f, 8, &t);
  ok = ok && ops_rms(qr, ql, ql, hy4_fv(f, L->q_a_norm), g->rms_eps, n, f->qres, ql, f->st) &&
       hy4_seen(f, "q_x", l, f->qres, (uint64_t)n * ql, false) &&
       hy4_mat_pair(f, L->q_b, H * qk, f->q, sw ? NULL : L->ix_q_b, IH * ID, f->ixq, f->qres, ql, n, read, &on_qres);
  if (ok && !sw)
    ok = hy4_ix_query(f->ixq, ixw, IH, ID, rd, f->freqs_sparse, f->pos, n, f->st);
  ok = ok && hy4_part_done(f, 9, &t);
  ok = ok && (read ? heads_mm(f, f->kb_tab + (uint64_t)l * HY4_MAX_HEADS, H, lat, nope, f->q, H * qk, qk, n, f->qa,
                              H * row, f->kb_yo) &&
                         hy4_mla_qrope(f->q, H, qk, row, rd, freqs, f->pos, n, f->qa, f->st)
                   : hy4_mla_q(f->q, hy4_dev(f, L->k_b), H, nope, lat, rd, freqs, f->pos, n, f->qa, f->table, f->st));
  Hy4KvRun kv_runs[HY4_MAX_RUNS];
  AttnStep asteps[HY4_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    const uint32_t m = run[r].len;
    Hy4Seq *s = run[r].s;
    void *cache = sw ? (void *)s->cache[l] : f->cache_pool[l];
    const int32_t *bt = sw ? NULL : s->kv.d_pages;
    kv_runs[r] = (Hy4KvRun){kva + o * row, f->pos + o, cache, m, bt, sw ? 0u : KV_PAGE_TOKENS};
    asteps[r] = (AttnStep){.q = f->qa + o * H * row, .n_tok = m, .pos = f->pos + o, .sink = hy4_fv(f, L->sinks),
                           .out = f->olat + o * H * lat, .read = read,
                           .keys = {.k = cache, .v = cache, .sel = sw ? NULL : f->sel + o * top,
                                    .npick = sw ? NULL : f->n_sel + o, .stride = sw ? 0 : top,
                                    .block_table = bt}};
  }
  ok = ok && hy4_mla_kv_runs(kv_runs, runs, hy4_fv(f, L->kv_a_norm), lat, rd, g->rms_eps, freqs, sw ? f->ring : 0,
                             f->kv8, f->st) &&
       hy4_part_done(f, 10, &t) &&
       (sw || indexer_runs(f, run, runs, n, l, ixk, ixw, read)) &&
       hy4_part_done(f, 11, &t);
  for (uint32_t r = 0; ok && r < runs; r++)
    ok = dfly_snap(f, run[r].s, l, run[r].off, run[r].len);
  ok = ok && attn_core_run_many(f->mla[l], asteps, runs, f->st) && hy4_part_done(f, 12, &t);
  ok = ok && (read ? heads_mm(f, f->vb_tab + (uint64_t)l * HY4_MAX_HEADS, H, vd, lat, f->olat, H * lat, lat, n, f->ao,
                              H * vd, f->vb_yo) &&
                         hy4_gate_mul(f->ao, gt, (uint64_t)n * H * vd, f->st)
                    : hy4_mla_out(f->olat, hy4_dev(f, L->v_b), gt, H, lat, vd, n, f->ao, f->table, f->st));
  ok = ok && hy4_part_done(f, 13, &t);
  return ok && hy4_seen(f, "attn_out_x", l, f->ao, (uint64_t)n * H * vd, false) &&
         hy4_mat(f, L->out, D, H * vd, f->ao, n, f->out, read) &&
         hy4_rms_hc_post(f->h, f->out, NULL, hy4_fv(f, L->post_attn_norm), g->rms_eps, f->post, (uint32_t)g->hc, D, n,
                         f->st) &&
         hy4_part_done(f, 14, &t);
}

/* the dense layer's FFN: gate and up, SwiGLU, down, the post norm into the streams */
static bool dense(Hy4Forward *f, uint32_t n, int l, bool read)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  const bool joint1 = n == 1 && !read, joint_n = n > 1 && !read;
  float *ga = joint1 ? f->jo_ffn + f->j_ffn[l].off[0] : f->ga, *up = joint1 ? f->jo_ffn + f->j_ffn[l].off[1] : f->up;
  float *dsts[2] = {ga, up};
  bool on_xn = false;
  return hy4_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         (joint1    ? hy4_joint(f, &f->j_ffn[l], D, f->xn, f->jo_ffn)
          : joint_n ? hy4_joint_n(f, &f->j_ffn[l], D, f->xn, n, dsts)
                    : hy4_mat_pair(f, L->ffn_gate, ff, ga, L->ffn_up, ff, up, f->xn, D, n, read, &on_xn)) &&
         ops_swiglu(ga, up, ff, INFINITY, NULL, n, f->act, f->st) &&
         hy4_seen(f, "ffn_down_x", l, f->act, (uint64_t)n * ff, false) &&
         hy4_mat(f, L->ffn_down, D, ff, f->act, n, f->out, read) &&
         hy4_rms_hc_post(f->h, f->out, NULL, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post, (uint32_t)g->hc, D, n,
                         f->st);
}

bool hy4_layer(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, bool read)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc;
  double t = f->pf.on > 1 ? hy4_now() : 0;
  return (!g->engram[l] || engram(f, n, l)) && hy4_part_done(f, 0, &t) &&
         hy4_hc_pre(f->h, f->fn_attn[l], hy4_fv(f, L->hc_attn_scale), hy4_fv(f, L->hc_attn_base), 2 * hc, hc, D,
                    g->rms_eps, g->hc_eps, g->hc_magnitude, hy4_fv(f, L->attn_norm), n, f->xn, f->post, f->hcs, f->st) &&
         hy4_part_done(f, 1, &t) && attention(f, run, runs, n, l, read) && hy4_part_done(f, 2, &t) &&
         hy4_hc_pre(f->h, f->fn_ffn[l], hy4_fv(f, L->hc_ffn_scale), hy4_fv(f, L->hc_ffn_base), 2 * hc, hc, D,
                    g->rms_eps, g->hc_eps, g->hc_magnitude, hy4_fv(f, L->ffn_norm), n, f->xn, f->post, f->hcs, f->st) &&
         hy4_part_done(f, 3, &t) &&
         (l < g->n_dense ? dense(f, n, l, read) && hy4_part_done(f, 5, &t)
                         : hy4_moe(f, n, l, read) && hy4_part_done(f, 4, &t)); /* (each ends in the streams' update) */
}
