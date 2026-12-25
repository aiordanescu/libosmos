/* Qwen's attention and QSA indexer blocks (q4x_impl.h): indexer keys/picks, fused q/k norm+rope+Q8_0 KV put,
   sparse/dense attention core dispatch, and MTP head KV-only seeding */
#include "osmos/gpu/mm.h"
#include "q4x_impl.h"

#define TY(t) q4x_type(f, (t))

/* QSA's keys: the step's raw indexer keys (b.ikr, from b.mixed), each run's blocks it completes pooled into its own
   (q4x_ix_pool_runs), its ring then its last raw keys. proj_done: b.ikr already computed in mm_batch */
static bool runs_ix_keys(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n, bool ready,
                         bool proj_done)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, ratio = (uint32_t)g->ix_ratio;
  if (f->gs)
  {
    const int l = (int)(L - f->w->layer);
    const Q4xIxPoolCtrl pc = {b->ikr, c[0].ixk, f->dev_ctrl->state[l][0], f->dev_ctrl->pos0, f->dev_ctrl->off,
                              f->dev_ctrl->len, f->dev_ctrl->pages, KV_PAGE_TOKENS, runs, f->gs->max_len};
    return (proj_done || q4x_mat(f, L->ix_k, Q4X_IX_DIM, D, b->mixed, D, n, b->ikr, Q4X_IX_DIM, ready)) &&
           q4x_ix_pool_ctrl(&pc, ratio, Q4X_IX_RING(ratio), &f->rope, q4x_fv(f, L->ix_k_norm), g->rms_eps, f->st);
  }
  Q4xIxPoolRun pr[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++)
    pr[i] = (Q4xIxPoolRun){.raw = b->ikr + (uint64_t)c[i].t0 * Q4X_IX_DIM, .ring = c[i].ixr, .pooled = c[i].ixk,
                           .n_tok = c[i].n, .pos0 = c[i].pos, .block_table = c[i].block_table,
                           .page_size = KV_PAGE_TOKENS, .mpos = c[i].mpos};
  return (proj_done || q4x_mat(f, L->ix_k, Q4X_IX_DIM, D, b->mixed, D, n, b->ikr, Q4X_IX_DIM, ready)) &&
         q4x_ix_pool_runs(pr, runs, ratio, Q4X_IX_RING(ratio), &f->rope, q4x_fv(f, L->ix_k_norm), g->rms_eps, f->st);
}

/* QSA's picks: the step's indexer queries (b.iqr, from `mixed`), each run's normed and roped at its positions
   (b.iq), its tokens' blocks picked from its pooled keys (b.sel, b.npick at its rows). `pick_c` holds only sparse runs
   (dense runs skipped completely); when !proj_done, L->ix_q projects only the needed slice when pick_runs == 1 */
static bool runs_ix_pick(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n,
                         const float *mixed, uint32_t proj_t0, bool ready, bool proj_done)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, ratio = (uint32_t)g->ix_ratio, blocks = (uint32_t)g->ix_top_k / ratio;
  const uint32_t heads = (uint32_t)g->ix_heads, ixq = heads * Q4X_IX_DIM;
  if (f->gs)
  {
    const Q4xIxQCtrl qc = {b->iqr, b->iq, f->dev_ctrl->pos0, f->dev_ctrl->off, f->dev_ctrl->len, runs, f->gs->max_len};
    const Q4xIxPickCtrl pkc = {b->iq, c[0].ixk, b->sel, b->npick, f->dev_ctrl->pos0, f->dev_ctrl->off,
                               f->dev_ctrl->len, f->dev_ctrl->nv_last, f->dev_ctrl->score_off, f->dev_ctrl->pages,
                               KV_PAGE_TOKENS, runs, n, f->gs->max_len, f->gs->ix_nv_cap, f->gs->ix_chunked != 0};
    return (proj_done || q4x_mat(f, L->ix_q, ixq, D, mixed, D, n, b->iqr + (uint64_t)proj_t0 * ixq, ixq, ready)) &&
           q4x_ix_q_ctrl(&qc, heads, &f->rope, q4x_fv(f, L->ix_q_norm), g->rms_eps, f->st) &&
           q4x_ix_pick_ctrl(&pkc, heads, ratio, blocks, b->ixs, q4x_ix_scratch(f->max_ctx, ratio), f->st);
  }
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
  return (proj_done || q4x_mat(f, L->ix_q, ixq, D, mixed, D, n, b->iqr + (uint64_t)proj_t0 * ixq, ixq, ready)) &&
         q4x_ix_q_runs(qr, runs, heads, &f->rope, q4x_fv(f, L->ix_q_norm), g->rms_eps, f->st) &&
         q4x_ix_pick_runs(pkr, runs, heads, ratio, blocks, b->ixs, q4x_ix_scratch(f->max_ctx, ratio), f->st);
}

/* each run's k normed, roped, and quantized directly into its paged Q8_0 cache (alongside v, and q + gate when
   heads > 0): single fused launch with k_out == NULL (eliminates b.kq round-trip at 0-ULP) */
static bool runs_kv(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t heads)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t kvh = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim, q = (uint32_t)g->n_heads * hd;
  const uint32_t kv = kvh * hd;
  if (f->gs)
  {
    const Q4xQkKvCtrl kc = {heads ? b->qf : NULL, b->kr, b->vr, heads ? b->q : NULL, heads ? b->gt : NULL,
                            c[0].kc, c[0].vc, f->dev_ctrl->pos0, f->dev_ctrl->off, f->dev_ctrl->len,
                            f->dev_ctrl->pages, KV_PAGE_TOKENS, runs, f->gs->max_len};
    return q4x_qk_kv_put_ctrl(&kc, heads, kvh, hd, &f->rope, q4x_fv(f, L->q_norm), q4x_fv(f, L->k_norm), g->rms_eps,
                              f->s0);
  }
  Q4xQkKvRun kr[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++)
  {
    const uint64_t t0 = c[i].t0;
    kr[i] = (Q4xQkKvRun){.qfull = heads ? b->qf + t0 * 2 * q : NULL,
                         .k = b->kr + t0 * kv,
                         .v = b->vr + t0 * kv,
                         .q = heads ? b->q + t0 * q : NULL,
                         .gate = heads ? b->gt + t0 * q : NULL,
                         .k_out = NULL,
                         .kc = c[i].kc,
                         .vc = c[i].vc,
                         .n_tok = c[i].n,
                         .pos0 = c[i].pos,
                         .block_table = c[i].block_table,
                         .page_size = KV_PAGE_TOKENS,
                         .mpos = c[i].mpos};
  }
  return q4x_qk_kv_put_runs(kr, runs, heads, kvh, hd, &f->rope, q4x_fv(f, L->q_norm), q4x_fv(f, L->k_norm),
                            g->rms_eps, f->s0);
}

bool q4x_attention(Q4xForward *f, const Q4xLayer *L, const Q4xCache *c, uint32_t runs, uint32_t n)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, heads = (uint32_t)g->n_heads, kvh = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = heads * hd, kv = kvh * hd;
  Q4xX16 sd;
  const bool out_mm = q4x_mm_takes(f, L->out, D, q, q, D);
  const Q4xX16 *all = out_mm ? q4x_side(f, n, q, &sd) : NULL;
  const bool ready = n <= MM_MAX_TOKENS; /* b.x16 the mixer's mixed (q4x_mix), then the attention's output */
  const uint32_t ratio = (uint32_t)g->ix_ratio, blocks = (uint32_t)g->ix_top_k / ratio;
  /* positions below dense_lim have (pos + 1) / ratio <= blocks so every visible block is picked (0-ULP identical to
     dense attention): skip runs_ix_pick on dense prefixes/runs and unlock fa_whole_kernel<256> */
  const uint64_t dense_lim = (uint64_t)blocks * ratio + ratio - 1;
  uint32_t split_dense = 0;
  bool any_sparse = false;
  if (f->gs)
    any_sparse = f->gs->sparse != 0;
  else if (runs == 1 && (uint64_t)c[0].pos < dense_lim && (uint64_t)c[0].pos + c[0].n > dense_lim)
    split_dense = (uint32_t)(dense_lim - (uint64_t)c[0].pos), any_sparse = true;
  else
    for (uint32_t i = 0; i < runs; i++)
      if ((uint64_t)c[i].pos + c[i].n > dense_lim)
        any_sparse = true;
  Q4xCache sp_c[Q4X_MAX_RUNS];
  const Q4xCache *pick_c = c;
  uint32_t pick_runs = runs, pick_n = n, pick_proj_t0 = 0;
  const float *pick_mixed = b->mixed;
  bool pick_full = true;
  if (!f->gs && split_dense)
  {
    sp_c[0] = c[0];
    sp_c[0].t0 = 0;
    sp_c[0].n = c[0].n - split_dense;
    sp_c[0].pos = c[0].pos + (int32_t)split_dense;
    sp_c[0].mpos = c[0].mpos ? c[0].mpos + (uint64_t)split_dense * MROPE_AXES : NULL;
    pick_c = sp_c, pick_runs = 1, pick_n = sp_c[0].n;
    pick_mixed = b->mixed + ((uint64_t)c[0].t0 + split_dense) * D;
    pick_full = false;
  }
  else if (!f->gs && any_sparse && runs > 1)
  {
    uint32_t ns = 0;
    for (uint32_t i = 0; i < runs; i++)
      if ((uint64_t)c[i].pos + c[i].n > dense_lim)
        sp_c[ns++] = c[i];
    if (ns < runs)
    {
      pick_c = sp_c, pick_runs = ns;
      if (ns == 1)
      {
        pick_n = sp_c[0].n, pick_proj_t0 = sp_c[0].t0;
        pick_mixed = b->mixed + (uint64_t)sp_c[0].t0 * D;
        pick_full = false;
      }
    }
  }
  /* the indexer (its keys and picks from b.mixed, read by the attention alone): a small step's on s2 beside q, k, v and
     the cache's rows, waited for before the attention - else before the attention, b.x16 the mixed until the
     attention's output overwrites it */
  const uint32_t ixq = (uint32_t)g->ix_heads * Q4X_IX_DIM;
  const GgufTensor *it[2] = {L->ix_k, L->ix_q};
  const uint32_t ir[2] = {Q4X_IX_DIM, ixq}, ic[2] = {D, D};
  const bool side_ix = q4x_beside(f, it, ir, ic, any_sparse ? 2 : 1, n);
  bool ok = !side_ix || (q4x_to_side(f) && runs_ix_keys(f, L, c, runs, n, false, false) &&
                         (!any_sparse ||
                          runs_ix_pick(f, L, pick_c, pick_runs, pick_n, pick_mixed, pick_proj_t0, false, false)));
  f->st = f->s0;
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
    ok = mm_batch(TY(L->q), D, parts, np, n, f->s0);
  }
  else if (ok && f->int4 && q4x_is_w4a4(f, L->q) && q4x_is_w4a4(f, L->k) && q4x_is_w4a4(f, L->v))
  {
    const W4a4Act act = {b->w4_q, b->w4_sx, D, n};
    W4a4Out outs[W4A4_JOINT_MAX] = {
        {q4x_dev(f, L->q), 2 * q, b->qf, 2 * q},
        {q4x_dev(f, L->k), kv, b->kr, kv},
        {q4x_dev(f, L->v), kv, b->vr, kv},
    };
    uint32_t np = 3;
    if (!side_ix && q4x_is_w4a4(f, L->ix_k))
    {
      outs[np++] = (W4a4Out){q4x_dev(f, L->ix_k), Q4X_IX_DIM, b->ikr, Q4X_IX_DIM};
      ixk_batched = true;
    }
    ok = w4a4_quant_x(b->mixed, D, n, D, &act, f->s0) && w4a4_mat_multi(outs, np, D, &act, n, f->s0);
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
                    (!any_sparse || runs_ix_pick(f, L, pick_c, pick_runs, pick_n, pick_mixed, pick_proj_t0,
                                                 ready && pick_full, ixq_batched)))) &&
       (!side_ix || hipStreamWaitEvent(f->s0, f->e_ix, 0) == hipSuccess); /* the picks done */
  const bool drop_ao = all && (!f->recur || !f->visit) && q4x_mm_takes(f, L->out, D, q, q, D);
  if (f->gs)
  {
    const AttnQ4xCtrl ac = {.q = b->q,
                            .gate = b->gt,
                            .out = drop_ao ? NULL : b->ao,
                            .x16 = all ? all->x16 : NULL,
                            .overflow = all ? all->overflow : NULL,
                            .kc = c[0].kc,
                            .vc = c[0].vc,
                            .sel = any_sparse ? b->sel : NULL,
                            .npick = any_sparse ? b->npick : NULL,
                            .pos0 = f->dev_ctrl->pos0,
                            .run_of = f->dev_ctrl->run_of,
                            .tok_in = f->dev_ctrl->tok_in,
                            .pages = f->dev_ctrl->pages,
                            .blocks = any_sparse ? blocks : 0u,
                            .n_tok = n,
                            .max_chunks = f->gs->attn_chunks};
    return ok && attn_core_run_q4x_ctrl(f->attn, &ac, f->s0) &&
           q4x_mat(f, L->out, D, q, b->ao, q, n, b->out, D, ready) &&
           q4x_lora(f, Q4X_SITE_ATTN_O, b->ao, q, n, b->out, D);
  }
  if (split_dense)
  {
    const uint64_t t0 = c[0].t0, ts = t0 + split_dense;
    const AttnStep st_d = {.q = b->q + t0 * q,
                           .n_tok = split_dense,
                           .pos0 = (uint32_t)c[0].pos,
                           .keys = {.k = c[0].kc, .v = c[0].vc, .n_keys = (uint32_t)c[0].pos + split_dense,
                                    .block_table = c[0].block_table},
                           .gate = b->gt + t0 * q,
                           .out = drop_ao ? NULL : b->ao + t0 * q,
                           .x16 = all ? all->x16 : NULL,
                           .overflow = all ? all->overflow : NULL,
                           .x16_row0 = (uint32_t)t0};
    const AttnStep st_s = {.q = b->q + ts * q,
                           .n_tok = sp_c[0].n,
                           .pos0 = (uint32_t)sp_c[0].pos,
                           .keys = {.k = c[0].kc, .v = c[0].vc, .n_keys = (uint32_t)c[0].pos + c[0].n,
                                    .sel = b->sel, .npick = b->npick, .stride = blocks,
                                    .block_table = c[0].block_table},
                           .gate = b->gt + ts * q,
                           .out = drop_ao ? NULL : b->ao + ts * q,
                           .x16 = all ? all->x16 : NULL,
                           .overflow = all ? all->overflow : NULL,
                           .x16_row0 = (uint32_t)ts};
    return ok && attn_core_run(f->attn, &st_d, f->s0) && attn_core_run(f->attn, &st_s, f->s0) &&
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
                       .out = drop_ao ? NULL : b->ao + t0 * q,
                       .x16 = all ? all->x16 : NULL,
                       .overflow = all ? all->overflow : NULL,
                       .x16_row0 = (uint32_t)t0};
  }
  return ok && attn_core_run_many(f->attn, st, runs, f->s0) &&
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
  bool ixk_batched = false, ok = true;
  if (ready && n <= MM_BATCH_TOKENS && TY(L->k) == TY(L->v) && TY(L->k) == TY(L->ix_k) &&
      q4x_mm_takes(f, L->k, kv, D, D, kv) && q4x_mm_takes(f, L->v, kv, D, D, kv) &&
      q4x_mm_takes(f, L->ix_k, Q4X_IX_DIM, D, D, Q4X_IX_DIM))
  {
    const MmPart parts[3] = {
        {q4x_dev(f, L->k), kv, b->x16, b->kr, kv},
        {q4x_dev(f, L->v), kv, b->x16, b->vr, kv},
        {q4x_dev(f, L->ix_k), Q4X_IX_DIM, b->x16, b->ikr, Q4X_IX_DIM},
    };
    ok = mm_batch(TY(L->k), D, parts, 3, n, f->s0);
    ixk_batched = true;
  }
  else
  {
    ok = q4x_mat2(f, L->k, kv, b->kr, kv, L->v, kv, b->vr, kv, D, b->mixed, D, n, ready); /* b.x16: mixed */
  }
  return ok && runs_kv(f, L, c, runs, 0) && runs_ix_keys(f, L, c, runs, n, ready, ixk_batched);
}
