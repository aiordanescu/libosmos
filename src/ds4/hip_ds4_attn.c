#include <math.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "osmos/err.h"

#define FP4_LATENT_BLOCK KV_FP4_E4M3_BLOCK /* ref.py: the compressed rows' fp4_round(lat, 16, True) */
#define FP4_INDEX_BLOCK KV_FP4_POW2_BLOCK  /* and the indexer's keys and queries', fp4_round(x, 32, False) */

/* each run of one sequence's tokens (i, run) in turn: each(f, i, run, arg) */
static bool runs(Forward *f, bool (*each)(Forward *, uint32_t, uint32_t, void *), void *arg)
{
  bool ok = true;
  for (uint32_t i = 0, run; ok && i < f->n; i += run)
  {
    for (run = 1; i + run < f->n && f->bs[i + run] == f->bs[i]; run++)
      ;
    ok = each(f, i, run, arg);
  }
  return ok;
}

/* each run's positions into its sequence's pending rows, then (only when any token completes a row) the rows they
   complete (b->lat), batched across runs */
static bool pend_runs(Forward *f, int l, uint32_t r, bool any_complete)
{
  Scratch *b = &f->b;
  const uint32_t hd = f->g->head_dim, pend = FWD_PEND_ROWS(f->step, r), n = f->n;
  OpsPutRun pk[FWD_MAX_BATCH], ps[FWD_MAX_BATCH];
  OpsCompressRun cr[FWD_MAX_BATCH];
  uint32_t nr = 0;
  for (uint32_t i = 0, run; i < n; i += run)
  {
    for (run = 1; i + run < n && f->bs[i + run] == f->bs[i]; run++)
      ;
    Seq *s = f->bs[i];
    pk[nr] = (OpsPutRun){s->pend_kvc[l], b->kvc + (uint64_t)i * hd, b->pos + i, run, NULL, 0};
    ps[nr] = (OpsPutRun){s->pend_sc[l], b->scg + (uint64_t)i * hd, b->pos + i, run, NULL, 0};
    cr[nr] = (OpsCompressRun){s->pend_kvc[l], s->pend_sc[l], b->pos + i, b->lat + (uint64_t)i * hd, run};
    nr++;
  }
  return ops_put_rows_runs(pk, nr, pend, 1, KV_F32, hd, NULL) &&
         ops_put_rows_runs(ps, nr, pend, 1, KV_F32, hd, NULL) &&
         (!any_complete || ops_compress_runs(cr, nr, pend, r, hd, NULL));
}

/* each run's finished rows into its sequence's paged pool slabs: the indexer's keys (index sources), then the rows */
static bool keep_runs(Forward *f, int l, uint32_t r)
{
  const Geometry *g = f->g;
  Scratch *b = &f->b;
  const uint32_t page_rows = KV_PAGE_TOKENS / r, n = f->n;
  const uint32_t ib = (uint32_t)kv_row_bytes(KV_FP4_POW2, g->ix_head_dim);
  const uint32_t lb = (uint32_t)kv_row_bytes(KV_FP4_E4M3, g->head_dim);
  OpsPutRun pik[FWD_MAX_BATCH], pckv[FWD_MAX_BATCH];
  uint32_t nr = 0;
  for (uint32_t i = 0, run; i < n; i += run)
  {
    for (run = 1; i + run < n && f->bs[i + run] == f->bs[i]; run++)
      ;
    Seq *s = f->bs[i];
    pik[nr] = (OpsPutRun){f->ik_pool[l], b->ikr_p + (uint64_t)i * ib, b->pos + i, run, s->kv.d_pages, page_rows};
    pckv[nr] = (OpsPutRun){f->ckv_pool[l], b->lat_p + (uint64_t)i * lb, b->pos + i, run, s->kv.d_pages, page_rows};
    nr++;
  }
  return (!g->ix_source[l] || ops_put_rows_runs(pik, nr, 0, r, KV_FP4_POW2, g->ix_head_dim, NULL)) &&
         ops_put_rows_runs(pckv, nr, 0, r, KV_FP4_E4M3, g->head_dim, NULL);
}

/* finish a KV source's compressor after comp_kv/comp_gate have already projected b->x -> b->lat or b->kvc/b->scg
   (reusing layer_in's x16(b->x)): pend_runs, comp_norm, ix_k, fused rms+rope+fp4 tails, and keep_runs */
static bool compress_rows_finish(Forward *f, int l, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t r = (uint32_t)g->compress[l], hd = g->head_dim, n = f->n;
  const uint32_t RD = g->rope_dim, ih = g->ix_head_dim;
  bool any_complete = r == 1;
  for (uint32_t i = 0; !any_complete && i < n; i++)
    any_complete = (uint32_t)(f->pos_h[i] + 1) % r == 0;
  bool ok = r == 1 ? true : pend_runs(f, l, r, any_complete);
  if (!any_complete)
    return ok || osmos_fail(err, "a GPU call failed (the compressor)");
  ok = ok && ops_rms(b->lat, hd, hd, fwd_f32(f, L->comp_norm), g->rms_eps, n, b->lat, hd, NULL);
  const int32_t *rpos = b->pos; /* r == 1: pos_h[i] + 1 - 1 == pos_h[i], skip rpos H2D */
  if (r > 1)
  {
    for (uint32_t i = 0; i < n; i++) /* a row's first position (a token completing none: unused) */
      f->pin->rpos[l][i] = f->pos_h[i] + 1 - (int32_t)r;
    ok = ok && fwd_put_async(b->rpos, f->pin->rpos[l], (uint64_t)n * 4);
    rpos = b->rpos;
  }
  const bool fuse_ik = ih <= OPS_MAX_KV_DIM && ih % FP4_INDEX_BLOCK == 0 && ih % 4 == 0;
  const bool fuse_lat = hd <= OPS_MAX_KV_DIM && hd % FP4_LATENT_BLOCK == 0 && hd % 4 == 0;
  if (ok && g->ix_source[l])
    ok = fwd_mat(f, L->ix_k, fwd_dev(f, L->ix_k), ih, hd, b->lat, hd, n, b->ikr, ih) &&
         (fuse_ik ? ops_rms_rope_fp4(b->ikr, ih, fwd_f32(f, L->ix_k_norm), g->rms_eps, RD, f->freqs_comp, rpos,
                                     FP4_INDEX_BLOCK, false, n, b->ikr_p, NULL)
                  : ops_rms(b->ikr, ih, ih, fwd_f32(f, L->ix_k_norm), g->rms_eps, n, b->ikr, ih, NULL) &&
                        ops_rope(b->ikr, 1, ih, RD, ih, f->freqs_comp, rpos, false, n, NULL) &&
                        ops_fp4_round(b->ikr, (uint64_t)n * ih, FP4_INDEX_BLOCK, false, b->ikr_p, ih, NULL));
  ok = ok &&
       (fuse_lat ? ops_rms_rope_fp4(b->lat, hd, NULL, 0.0f, RD, f->freqs_comp, rpos, FP4_LATENT_BLOCK, true, n,
                                    b->lat_p, NULL)
                 : ops_rope(b->lat, 1, hd, RD, hd, f->freqs_comp, rpos, false, n, NULL) &&
                       ops_fp4_round(b->lat, (uint64_t)n * hd, FP4_LATENT_BLOCK, true, b->lat_p, hd, NULL)) &&
       keep_runs(f, l, r);
  f->ckv_f_seq = NULL, f->ckv_f_src = -1, f->ckv_f_valid = 0; /* new compressed rows invalidate unpacked cache */
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the compressor)");
  /* a probe's row: the kept one read back, then packed again (a forced probe may have stood the oracle's in) */
  const uint64_t lb = kv_row_bytes(KV_FP4_E4M3, hd);
  const uint32_t pr = KV_PAGE_TOKENS / r;
  for (uint32_t i = 0; ok && f->probe && i < n; i++)
    if ((uint32_t)(f->pos_h[i] + 1) % r == 0)
    {
      const int32_t m = (f->pos_h[i] + 1) / (int32_t)r - 1;
      const Seq *s0 = f->bs[i]->root_seq ? f->bs[i]->root_seq : f->bs[i];
      const uint64_t phys_m = (uint64_t)(uint32_t)s0->kv.h_pages[(uint32_t)m / pr] * pr + ((uint32_t)m % pr);
      uint8_t *row = f->ckv_pool[l] + phys_m * lb;
      ok = ops_kv_unpack(KV_FP4_E4M3, row, 1, hd, b->row_f, NULL);
      fwd_probe(f, "ckv", l, m, b->row_f, hd, false);
      ok = ok && ops_kv_pack(KV_FP4_E4M3, b->row_f, 1, hd, row, NULL);
    }
  return ok || osmos_fail(err, "a GPU call failed (the compressor's probe)");
}

/* finish an index source's row selection after ix_proj (x16(b->x)) and ix_q_b (x16(b->qa)) already ran (or skipped
   entirely when !need && !masked && max_vis <= ix_topk) */
static bool select_rows_finish(Forward *f, int l, int src, bool need, bool masked, bool skip_ix, char *err)
{
  const Geometry *g = f->g;
  Scratch *b = &f->b;
  const uint32_t nh = g->ix_heads, ih = g->ix_head_dim, RD = g->rope_dim, n = f->n;
  const uint32_t ratio = (uint32_t)g->compress[l];
  if (skip_ix)
    return ops_iota_sel(b->pos, ratio, n, b->sel, OPS_MAX_SELECT, b->n_sel, NULL) ||
           osmos_fail(err, "a GPU call failed (the indexer)");
  const float w_scale = (float)(pow(ih, -0.5) * pow(nh, -0.5));
  const bool fuse_qix = ih % 32 == 0 && (ih - RD) % 32 == 0 && RD / 2 <= 256;
  bool ok = (fuse_qix ? ops_rope_fp4(b->qix, nh, ih, RD, f->freqs_comp, b->pos, n, NULL)
                      : ops_rope(b->qix, nh, ih, RD, nh * ih, f->freqs_comp, b->pos, false, n, NULL) &&
                            ops_fp4_round(b->qix, (uint64_t)n * nh * ih, FP4_INDEX_BLOCK, false, NULL, 0, NULL)) &&
            ops_scale(b->wix, (uint64_t)n * nh, w_scale, NULL);
  /* in chunks of score_rows tokens (a token's scores, bits and picks its own: the chunks change no bit) */
  const uint32_t W = f->cand_words;
  for (uint32_t c0 = 0; ok && c0 < n; c0 += f->score_rows)
  {
    const uint32_t cn = n - c0 < f->score_rows ? n - c0 : f->score_rows;
    uint32_t *cand = W ? b->cand + (uint64_t)c0 * W : NULL; /* this chunk's bits (none: max_ctx under the blocks) */
    const uint32_t CB = (uint32_t)g->cand_blocks, blk = (uint32_t)g->cand_block;
    /* cache b->clist across masked layers (24, 28, 32, 36) sharing the same candidate bits and chunk */
    if (masked && (f->clist_sub != (int)f->cur || f->clist_c0 != c0 || f->clist_cn != cn))
    {
      ok = ok && ops_cand_list(cand, W, cn, b->clist, CB, b->clist_n, NULL);
      if (ok)
        f->clist_sub = (int)f->cur, f->clist_c0 = c0, f->clist_cn = cn;
      else
        f->clist_sub = -1;
    }
    OpsIndexRun iruns[FWD_MAX_BATCH];
    uint32_t n_iruns = 0, chunk_max_vis = 0;
    for (uint32_t i = c0, run; ok && i < c0 + cn; i += run) /* collect each sequence's run in this chunk */
    {
      for (run = 1; i + run < c0 + cn && f->bs[i + run] == f->bs[i]; run++)
        ;
      const uint32_t max_n = (uint32_t)(f->pos_h[i + run - 1] + 1) / ratio; /* a run's positions ascend */
      if (max_n > chunk_max_vis)
        chunk_max_vis = max_n;
      if (!max_n)
        continue;
      float *sc = b->score + (uint64_t)(i - c0) * f->score_stride;
      iruns[n_iruns++] = (OpsIndexRun){b->qix + (uint64_t)i * nh * ih, f->ik_pool[src], b->wix + (uint64_t)i * nh,
                                       b->pos + i, b->clist + (uint64_t)(i - c0) * CB, b->clist_n + (i - c0), sc, run,
                                       max_n, f->bs[i]->kv.d_pages, KV_PAGE_TOKENS / ratio};
    }
    if (ok && n_iruns)
    {
      if (masked)
        ok = ops_index_score_rows_runs(iruns, n_iruns, KV_FP4_POW2, ratio, CB, blk, nh, ih, f->score_stride, NULL);
      else if (ih == 128)
        ok = ops_index_score_dot4_runs(iruns, n_iruns, ratio, nh, ih, f->score_stride, NULL, NULL);
      else
        for (uint32_t r = 0; ok && r < n_iruns; r++)
          ok = ops_index_score_fp4_paged(iruns[r].q, iruns[r].keys, iruns[r].w, iruns[r].pos, ratio, iruns[r].max_n, nh,
                                         ih, iruns[r].n_tok, iruns[r].score, f->score_stride, NULL,
                                         iruns[r].block_table, iruns[r].page_rows, NULL);
    }
    if (ok && l == g->cand_source && need)
    {
      f->clist_sub = -1;
      const uint32_t chunk_nb = (chunk_max_vis + blk - 1) / blk;
      void *c_scr = ops_select_chunked(cn, chunk_nb, CB) ? b->sel_chunk : NULL;
      ok = ops_cand_blocks_max(b->score, f->score_stride, b->pos + c0, ratio, blk, CB, cn, cand, W, b->bmax,
                               (f->score_stride + blk - 1) / blk, c_scr, c_scr ? f->sel_chunk_bytes : 0, NULL);
    }
    /* a masked layer's top k over its listed rows; unmasked gates chunked scratch on actual chunk_max_vis */
    void *t_scr = !masked && ops_select_chunked(cn, chunk_max_vis, (uint32_t)g->ix_topk) ? b->sel_chunk : NULL;
    ok = ok && (masked ? ops_topk_rows(b->score, f->score_stride, b->pos + c0, ratio, (uint32_t)g->ix_topk, b->clist,
                                       b->clist_n, CB, blk, cn, b->sel + (uint64_t)c0 * OPS_MAX_SELECT,
                                       OPS_MAX_SELECT, b->n_sel + c0, NULL)
                       : ops_topk(b->score, f->score_stride, b->pos + c0, ratio, (uint32_t)g->ix_topk, NULL, blk, W, cn,
                                  b->sel + (uint64_t)c0 * OPS_MAX_SELECT, OPS_MAX_SELECT, b->n_sel + c0, t_scr,
                                  t_scr ? f->sel_chunk_bytes : 0, NULL));
  }
  if (ok && l == g->cand_source && need)
    fwd_probe(f, "cand", l, f->at, b->cand, (uint64_t)n * f->cand_words, true);
  return ok || osmos_fail(err, "a GPU call failed (the indexer)");
}

/* a run's keys into its sequence's window, as they are (a probe's: after it may have stood the oracle's in) */
static bool put_run(Forward *f, uint32_t i, uint32_t run, void *arg)
{
  (void)arg;
  const uint32_t HD = f->g->head_dim, rb = (uint32_t)kv_row_bytes(KV_FP8, HD);
  uint8_t *p = f->b.kv_p + (uint64_t)i * rb; /* rounded already (or the oracle's): each packs to itself */
  return ops_kv_pack(KV_FP8, f->b.kv + (uint64_t)i * HD, run, HD, p, NULL) &&
         ops_put_rows(f->bs[i]->ring[f->ring], f->slots, p, f->b.pos + i, 1, KV_FP8, HD, run, NULL);
}

/* every run's keys finished - normed, roped, FP8 - and into its sequence's window, its queries roped, one launch
   (ops_kv_finish_runs) */
static bool ring_runs(Forward *f, int l)
{
  const Geometry *g = f->g;
  const uint32_t HD = g->head_dim, n = f->n;
  const float *freqs = g->compress[l] ? f->freqs_comp : f->freqs_win;
  OpsKvFinishRun kruns[FWD_MAX_BATCH];
  uint32_t nr = 0;
  for (uint32_t i = 0, run; i < n; i += run)
  {
    for (run = 1; i + run < n && f->bs[i + run] == f->bs[i]; run++)
      ;
    kruns[nr++] = (OpsKvFinishRun){f->b.kv + (uint64_t)i * HD, f->b.pos + i, f->bs[i]->ring[f->ring],
                                   f->b.q + (uint64_t)i * g->n_heads * HD, run};
  }
  return ops_kv_finish_runs(kruns, nr, HD, fwd_f32(f, f->w->layer[l].kv_norm), g->rms_eps, g->rope_dim, freqs,
                            f->slots, g->n_heads, NULL);
}

bool fwd_attention(Forward *f, int l, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t H = g->n_heads, HD = g->head_dim, RD = g->rope_dim, QL = g->q_lora, D = g->n_embd, n = f->n;
  const uint32_t OG = g->o_groups, OL = g->o_lora, oin = H * HD / OG, ratio = (uint32_t)g->compress[l];
  const uint32_t nh = g->ix_heads, ih = g->ix_head_dim;
  const float *freqs = ratio ? f->freqs_comp : f->freqs_win;
  const bool kv_src = ratio && g->kv_source[l];
  const bool ix_src = ratio && g->ix_source[l];
  /* decide indexer skip & candidate state up front so ix_proj/ix_q_b can reuse x16(b->x) and x16(b->qa) */
  bool ix_need = false, ix_masked = false, ix_skip = false;
  if (ix_src)
  {
    Sub *sb = &f->sub[f->cur];
    uint32_t max_vis = 0;
    for (uint32_t i = 0; i < n; i++)
    {
      const uint32_t vis = (uint32_t)(f->pos_h[i] + 1) / ratio;
      if (vis > max_vis)
        max_vis = vis;
      if (l == g->cand_source)
        ix_need |= (vis + (uint32_t)g->cand_block - 1) / (uint32_t)g->cand_block > (uint32_t)g->cand_blocks;
    }
    if (l == g->cand_source)
      sb->cand_on = ix_need;
    ix_masked = g->cand_source >= 0 && l > g->cand_source && sb->cand_on;
    if ((ix_need || ix_masked) && !f->cand_words)
      return osmos_fail(err, "the candidate blocks without their bits (max_ctx under them)");
    ix_skip = !ix_need && !ix_masked && max_vis <= (uint32_t)g->ix_topk;
  }
  /* q_a, kv, comp_kv/comp_gate, and ix_proj all share layer_in's x16(b->x); then q_a_norm writes x16(b->qa),
     shared by q_b and ix_q_b (skipping redundant mm_x16 conversions across all 4 KV and 8 IX source layers) */
  const bool x_ready = !f->probe;
  bool ok = fwd_mat2(f, L->q_a, fwd_dev(f, L->q_a), QL, b->qa, QL, L->kv, fwd_dev(f, L->kv), HD, b->kv, HD, D, b->x, D,
                     n, x_ready) &&
            fwd_lora(f, DS4_SITE_Q_A, b->x, D, NULL, n, b->qa, QL) &&
            fwd_lora(f, DS4_SITE_KV, b->x, D, NULL, n, b->kv, HD);
  if (ok && kv_src)
    ok = ratio == 1 ? fwd_mat_ready(f, L->comp_kv, fwd_dev(f, L->comp_kv), HD, D, b->x, D, n, b->lat, HD, x_ready)
                    : fwd_mat2(f, L->comp_kv, fwd_dev(f, L->comp_kv), HD, b->kvc, HD, L->comp_gate,
                               fwd_dev(f, L->comp_gate), HD, b->scg, HD, D, b->x, D, n, x_ready);
  if (ok && ix_src && !ix_skip)
    ok = fwd_mat_ready(f, L->ix_proj, fwd_dev(f, L->ix_proj), nh, D, b->x, D, n, b->wix, nh, x_ready);
  const bool qa_x16 = !f->int4 || fwd_mm_takes(fwd_type(f, L->q_b), H * HD, QL) ||
                      (ix_src && !ix_skip && fwd_mm_takes(fwd_type(f, L->ix_q_b), nh * ih, QL));
  ok = ok && (qa_x16 ? ops_rms_x16(b->qa, QL, QL, fwd_f32(f, L->q_a_norm), g->rms_eps, n, b->qa, QL, b->x16,
                                   f->ovf_dev, NULL)
                     : ops_rms(b->qa, QL, QL, fwd_f32(f, L->q_a_norm), g->rms_eps, n, b->qa, QL, NULL)) &&
       fwd_mat_ready(f, L->q_b, fwd_dev(f, L->q_b), H * HD, QL, b->qa, QL, n, b->q, H * HD, qa_x16) &&
       (!ix_src || ix_skip ||
        fwd_mat_ready(f, L->ix_q_b, fwd_dev(f, L->ix_q_b), nh * ih, QL, b->qa, QL, n, b->qix, nh * ih, qa_x16)) &&
       fwd_lora(f, DS4_SITE_Q_B, b->qa, QL, NULL, n, b->q, H * HD) &&
       (!f->probe || ops_rope(b->q, H, HD, RD, H * HD, freqs, b->pos, false, n, NULL));
  /* every token's keys finished and into its sequence's window before any attends (a later one of a sequence reads
     an earlier's), its queries roped: one launch a run; with a probe the steps apart, the keys probed (or stood in)
     before the window takes them */
  if (f->probe)
  {
    ok = ok && ops_rms(b->kv, HD, HD, fwd_f32(f, L->kv_norm), g->rms_eps, n, b->kv, HD, NULL) &&
         ops_rope(b->kv, 1, HD, RD, HD, freqs, b->pos, false, n, NULL) &&
         ops_fp8_round(b->kv, (uint64_t)n * HD, NULL, 0, NULL);
    fwd_probe(f, "q", l, f->at, b->q, n * H * HD, false);
    fwd_probe(f, "kv", l, f->at, b->kv, n * HD, false);
    ok = ok && runs(f, put_run, &l);
  }
  else
    ok = ok && ring_runs(f, l);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (q, the window's keys)");
  const int src = g->kv_from[l];
  if (kv_src && !compress_rows_finish(f, l, err))
    return false;
  if (ix_src && !select_rows_finish(f, l, src, ix_need, ix_masked, ix_skip, err))
    return false;
  if (ratio)
  {
    const uint32_t vis = (uint32_t)(f->at + 1) / ratio;
    fwd_probe(f, "sel", l, f->at, b->sel, vis < (uint32_t)g->ix_topk ? vis : (uint32_t)g->ix_topk, true);
  }
  AttnCore *core = f->latent[ratio];
  AttnStep asteps[FWD_MAX_BATCH];
  const Seq *step_seq[FWD_MAX_BATCH];
  uint32_t step_rows[FWD_MAX_BATCH], step_rrows[FWD_MAX_BATCH];
  bool unpack_ckv[FWD_MAX_BATCH], unpack_ring[FWD_MAX_BATCH];
  uint32_t n_asteps = 0;
  bool any_unpack = false;
  for (uint32_t i = 0, run; ok && i < n; i += run)
  {
    for (run = 1; i + run < n && f->bs[i + run] == f->bs[i]; run++)
      ;
    const uint8_t *ckv = ratio ? f->ckv_pool[src] : NULL;
    int32_t last = 0;
    for (uint32_t k = i; k < i + run; k++)
      last = f->pos_h[k] > last ? f->pos_h[k] : last;
    const uint32_t rows = ckv ? (uint32_t)(last + 1) / ratio : 0;
    /* P0 #1: keep decode/verify (run < 16 = attn_ds4::kSmallTok) on attn_core_run_many; cap ring unpack to active rows */
    const bool uc = run >= 16 && rows && rows <= f->ckv_f_rows && (uint64_t)run * (uint32_t)g->ix_topk > rows;
    const bool ur = run >= 16 && (uint64_t)run * (uint32_t)g->window > f->slots;
    any_unpack |= uc || ur;
    step_seq[n_asteps] = f->bs[i];
    step_rows[n_asteps] = rows;
    step_rrows[n_asteps] = (uint32_t)(last + 1) < f->slots ? (uint32_t)(last + 1) : f->slots;
    unpack_ckv[n_asteps] = uc, unpack_ring[n_asteps] = ur;
    const int32_t floor = f->dec >= 0 && l > f->dec ? f->bs[i]->dec_from : 0;
    asteps[n_asteps++] = (AttnStep){.q = b->q + (uint64_t)i * H * HD,
                                    .n_tok = run,
                                    .pos = b->pos + i,
                                    .sink = fwd_f32(f, L->sinks),
                                    .out = b->o + (uint64_t)i * H * HD,
                                    .keys = {.k = f->bs[i]->ring[f->ring],
                                             .v = f->bs[i]->ring[f->ring],
                                             .rows = ckv,
                                             .k_wide = false,
                                             .rows_wide = false,
                                             .floor = floor,
                                             .sel = ckv ? b->sel + (uint64_t)i * OPS_MAX_SELECT : NULL,
                                             .npick = ckv ? b->n_sel + i : NULL,
                                             .stride = ckv ? OPS_MAX_SELECT : 0,
                                             .block_table = ckv ? f->bs[i]->kv.d_pages : NULL}};
  }
  if (ok && !any_unpack)
    ok = attn_core_run_many(core, asteps, n_asteps, NULL);
  else
    for (uint32_t s = 0; ok && s < n_asteps; s++) /* a prompt run unpacks into shared ckv_f / ring_f */
    {
      AttnStep st = asteps[s];
      if (unpack_ckv[s])
      {
        /* P0 #2: reuse unpacked ckv_f across layers sharing kv_from[l] (2..7, 8..13, 14..19, 20..39) */
        if (f->ckv_f_seq != step_seq[s] || f->ckv_f_src != src || step_rows[s] > f->ckv_f_valid)
        {
          ok = ops_kv_unpack_paged(KV_FP4_E4M3, st.keys.rows, step_rows[s], HD, st.keys.block_table,
                                   KV_PAGE_TOKENS / ratio, b->ckv_f, NULL);
          if (ok)
            f->ckv_f_seq = step_seq[s], f->ckv_f_src = src, f->ckv_f_valid = step_rows[s];
          else
            f->ckv_f_seq = NULL, f->ckv_f_src = -1, f->ckv_f_valid = 0;
        }
        st.keys.rows = b->ckv_f, st.keys.rows_wide = true, st.keys.block_table = NULL;
      }
      if (ok && unpack_ring[s])
      {
        ok = ops_kv_unpack(KV_FP8, st.keys.k, step_rrows[s], HD, b->ring_f, NULL);
        st.keys.k = st.keys.v = b->ring_f, st.keys.k_wide = true;
      }
      ok = ok && attn_core_run(core, &st, NULL);
    }
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the attention)");
  fwd_probe(f, "o", l, f->at, b->o, n * H * HD, false);
  /* wo_a: the tokens' attention to f16 once - its rope back and FP8 on the way, o read once (mm_x16_attn) - then
     every group in one launch, group k over its 4,096 of each (the groups' token counts the step's: forward_batch
     sends them) */
  ok = mm_x16_attn(b->o, H * HD, n, H * HD, HD, RD, freqs, b->pos, b->x16, f->ovf_dev, NULL) &&
       mm_group(fwd_type(f, L->out_a), f->oa_tab + (size_t)l * OG, b->oa_cnt, OG, n, OL, oin, b->x16, f->oa_xoff,
                H * HD, b->oa, f->oa_yoff, OG * OL, NULL);
  /* a looped visit's wo_a adapter on the groups' x16 (wo_a's own input), its wo_b one on their outputs */
  ok = ok && fwd_lora(f, DS4_SITE_O_A, NULL, 0, b->x16, n, b->oa, OG * OL) &&
       fwd_mat(f, L->out_b, fwd_dev(f, L->out_b), D, OG * OL, b->oa, OG * OL, n, b->y, D) &&
       fwd_lora(f, DS4_SITE_O_B, b->oa, OG * OL, NULL, n, b->y, D);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the attention's output)");
  fwd_probe(f, "attn_out", l, f->at, b->y, n * D, false);
  return true;
}
