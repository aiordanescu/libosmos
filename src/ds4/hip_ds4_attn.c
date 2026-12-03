#include <math.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "osmos/err.h"

#define FP4_LATENT_BLOCK KV_FP4_E4M3_BLOCK /* ref.py: the compressed rows' fp4_round(lat, 16, True) */
#define FP4_INDEX_BLOCK KV_FP4_POW2_BLOCK  /* and the indexer's keys and queries', fp4_round(x, 32, False) */

static const float *F(const Forward *f, const GgufTensor *t) { return (const float *)fwd_dev(f, t); }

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

/* each run's positions into its sequence's pending rows, then the rows they complete (b->lat), batched across runs */
static bool pend_runs(Forward *f, int l, uint32_t r)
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
         ops_compress_runs(cr, nr, pend, r, hd, NULL);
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

/* a KV source's compressor over the batch, every step batched: the projections; each sequence's positions into its
   pending rows and the rows they complete (a token whose position completes one: the ratio positions ending at it);
   the rows' indexer keys (index sources) and the rows, each roped at the row's first position and FP4-rounded, into
   their sequences' - before any token selects (a later token of the same sequence then sees them) */
static bool compress_rows(Forward *f, int l, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t r = (uint32_t)g->compress[l], hd = g->head_dim, D = g->n_embd, n = f->n;
  const uint32_t RD = g->rope_dim, ih = g->ix_head_dim;
  bool ok = r == 1 ? fwd_mat(f, L->comp_kv, fwd_dev(f, L->comp_kv), hd, D, b->x, D, n, b->lat, hd)
                   : fwd_mat2(f, L->comp_kv, fwd_dev(f, L->comp_kv), hd, b->kvc, hd, L->comp_gate,
                              fwd_dev(f, L->comp_gate), hd, b->scg, hd, D, b->x, D, n, false) &&
                         pend_runs(f, l, r);
  bool any_complete = r == 1;
  for (uint32_t i = 0; !any_complete && i < n; i++)
    any_complete = (uint32_t)(f->pin->pos[i] + 1) % r == 0;
  if (!any_complete)
    return ok || osmos_fail(err, "a GPU call failed (the compressor)");
  ok = ok && ops_rms(b->lat, hd, hd, F(f, L->comp_norm), g->rms_eps, n, b->lat, hd, NULL);
  for (uint32_t i = 0; i < n; i++) /* a row's first position (a token completing none: unused) */
    f->pin->rpos[l][i] = f->pin->pos[i] + 1 - (int32_t)r;
  ok = ok && fwd_put_async(b->rpos, f->pin->rpos[l], (uint64_t)n * 4);
  if (ok && g->ix_source[l])
    ok = fwd_mat(f, L->ix_k, fwd_dev(f, L->ix_k), ih, hd, b->lat, hd, n, b->ikr, ih) &&
         ops_rms(b->ikr, ih, ih, F(f, L->ix_k_norm), g->rms_eps, n, b->ikr, ih, NULL) &&
         ops_rope(b->ikr, 1, ih, RD, ih, f->freqs_comp, b->rpos, false, n, NULL) &&
         ops_fp4_round(b->ikr, (uint64_t)n * ih, FP4_INDEX_BLOCK, false, b->ikr_p, ih, NULL);
  ok = ok && ops_rope(b->lat, 1, hd, RD, hd, f->freqs_comp, b->rpos, false, n, NULL) &&
       ops_fp4_round(b->lat, (uint64_t)n * hd, FP4_LATENT_BLOCK, true, b->lat_p, hd, NULL) && keep_runs(f, l, r);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the compressor)");
  /* a probe's row: the kept one read back, then packed again (a forced probe may have stood the oracle's in) */
  const uint64_t lb = kv_row_bytes(KV_FP4_E4M3, hd);
  const uint32_t pr = KV_PAGE_TOKENS / r;
  for (uint32_t i = 0; ok && f->probe && i < n; i++)
    if ((uint32_t)(f->pin->pos[i] + 1) % r == 0)
    {
      const int32_t m = (f->pin->pos[i] + 1) / (int32_t)r - 1;
      const uint64_t phys_m = (uint64_t)(uint32_t)f->bs[i]->kv.h_pages[(uint32_t)m / pr] * pr + ((uint32_t)m % pr);
      uint8_t *row = f->ckv_pool[l] + phys_m * lb;
      ok = ops_kv_unpack(KV_FP4_E4M3, row, 1, hd, b->row_f, NULL);
      fwd_probe(f, "ckv", l, m, b->row_f, hd, false);
      ok = ok && ops_kv_pack(KV_FP4_E4M3, b->row_f, 1, hd, row, NULL);
    }
  return ok || osmos_fail(err, "a GPU call failed (the compressor's probe)");
}

/* an index source's rows for each token: its query against its sequence's source's keys, weighted a head, the top k
   of the rows its position sees */
static bool select_rows(Forward *f, int l, int src, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t nh = g->ix_heads, ih = g->ix_head_dim, D = g->n_embd, RD = g->rope_dim, n = f->n;
  const uint32_t ratio = (uint32_t)g->compress[l];
  const float w_scale = (float)(pow(ih, -0.5) * pow(nh, -0.5));
  bool ok = fwd_mat(f, L->ix_q_b, fwd_dev(f, L->ix_q_b), nh * ih, g->q_lora, b->qa, g->q_lora, n, b->qix, nh * ih) &&
            ops_rope(b->qix, nh, ih, RD, nh * ih, f->freqs_comp, b->pos, false, n, NULL) &&
            ops_fp4_round(b->qix, (uint64_t)n * nh * ih, FP4_INDEX_BLOCK, false, NULL, 0, NULL) &&
            fwd_mat(f, L->ix_proj, fwd_dev(f, L->ix_proj), nh, D, b->x, D, n, b->wix, nh) &&
            ops_scale(b->wix, (uint64_t)n * nh, w_scale, NULL);
  /* the candidate blocks (DESIGN.md, "past 64K"): at the source layer, built when a token of the sub-batch has more
     blocks than kept; its later index sources' rows outside them masked */
  Sub *sb = &f->sub[f->cur];
  bool need = false;
  for (uint32_t i = 0; i < n; i++)
    need |= ((uint32_t)(f->pin->pos[i] + 1) / ratio + g->cand_block - 1) / g->cand_block > (uint32_t)g->cand_blocks;
  if (l == g->cand_source)
    sb->cand_on = need;
  const bool masked = g->cand_source >= 0 && l > g->cand_source && sb->cand_on;
  if ((need || masked) && !f->cand_words)
    return osmos_fail(err, "the candidate blocks without their bits (max_ctx under them)");
  /* in chunks of score_rows tokens (a token's scores, bits and picks its own: the chunks change no bit) */
  const uint32_t W = f->cand_words;
  for (uint32_t c0 = 0; ok && c0 < n; c0 += f->score_rows)
  {
    const uint32_t cn = n - c0 < f->score_rows ? n - c0 : f->score_rows;
    uint32_t *cand = W ? b->cand + (uint64_t)c0 * W : NULL; /* this chunk's bits (none: max_ctx under the blocks) */
    /* a masked layer: only the kept blocks' rows scored (ops_topk reads no other row's score) - the chunk's tokens'
       blocks listed from their bits, each kept row's score the bits the full scoring gives it */
    const uint32_t CB = (uint32_t)g->cand_blocks, blk = (uint32_t)g->cand_block;
    ok = ok && (!masked || ops_cand_list(cand, W, cn, b->clist, CB, b->clist_n, NULL));
    OpsIndexRun iruns[FWD_MAX_BATCH];
    uint32_t n_iruns = 0;
    for (uint32_t i = c0, run; ok && i < c0 + cn; i += run) /* collect each sequence's run in this chunk */
    {
      for (run = 1; i + run < c0 + cn && f->bs[i + run] == f->bs[i]; run++)
        ;
      const uint32_t max_n = (uint32_t)(f->pin->pos[i + run - 1] + 1) / ratio; /* a run's positions ascend */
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
    ok = ok && (l != g->cand_source || !need ||
                ops_cand_blocks_max(b->score, f->score_stride, b->pos + c0, ratio, (uint32_t)g->cand_block,
                                    (uint32_t)g->cand_blocks, cn, cand, W, b->bmax,
                                    (f->score_stride + blk - 1) / blk, b->sel_chunk, f->sel_chunk_bytes, NULL));
    /* a masked layer's top k over its listed rows (ops_topk_rows: the rows ops_topk takes under the bits) */
    ok = ok && (masked ? ops_topk_rows(b->score, f->score_stride, b->pos + c0, ratio, (uint32_t)g->ix_topk, b->clist,
                                       b->clist_n, CB, blk, cn, b->sel + (uint64_t)c0 * OPS_MAX_SELECT,
                                       OPS_MAX_SELECT, b->n_sel + c0, NULL)
                       : ops_topk(b->score, f->score_stride, b->pos + c0, ratio, (uint32_t)g->ix_topk, NULL,
                                  (uint32_t)g->cand_block, W, cn, b->sel + (uint64_t)c0 * OPS_MAX_SELECT,
                                  OPS_MAX_SELECT, b->n_sel + c0, b->sel_chunk, f->sel_chunk_bytes, NULL));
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
  return ops_kv_finish_runs(kruns, nr, HD, F(f, f->w->layer[l].kv_norm), g->rms_eps, g->rope_dim, freqs, f->slots,
                            g->n_heads, NULL);
}

bool fwd_attention(Forward *f, int l, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t H = g->n_heads, HD = g->head_dim, RD = g->rope_dim, QL = g->q_lora, D = g->n_embd, n = f->n;
  const uint32_t OG = g->o_groups, OL = g->o_lora, oin = H * HD / OG, ratio = (uint32_t)g->compress[l];
  const float *freqs = ratio ? f->freqs_comp : f->freqs_win;
  /* q_a and kv on the same input, one launch on the x16 layer_in's mix left (ops_hc_pre_rms_x16; not with a probe,
     which may have stood the oracle's x in); q_a's norm writes q_b's x16 (ops_rms_x16). a looped visit's adapter
     (fwd_lora: nothing on a stock one) onto q_a's and kv's before their norms, q_b's before RoPE - the indexer reads
     the adapted latent, as the reference's */
  bool ok = fwd_mat2(f, L->q_a, fwd_dev(f, L->q_a), QL, b->qa, QL, L->kv, fwd_dev(f, L->kv), HD, b->kv, HD, D, b->x, D,
                     n, !f->probe) &&
            fwd_lora(f, DS4_LORA_Q_A, b->x, D, NULL, n, b->qa, QL) &&
            fwd_lora(f, DS4_LORA_KV, b->x, D, NULL, n, b->kv, HD) &&
            ops_rms_x16(b->qa, QL, QL, F(f, L->q_a_norm), g->rms_eps, n, b->qa, QL, b->x16, b->overflow, NULL) &&
            fwd_mat_ready(f, L->q_b, fwd_dev(f, L->q_b), H * HD, QL, b->qa, QL, n, b->q, H * HD, true) &&
            fwd_lora(f, DS4_LORA_Q_B, b->qa, QL, NULL, n, b->q, H * HD) &&
            (!f->probe || ops_rope(b->q, H, HD, RD, H * HD, freqs, b->pos, false, n, NULL));
  /* every token's keys finished and into its sequence's window before any attends (a later one of a sequence reads
     an earlier's), its queries roped: one launch a run; with a probe the steps apart, the keys probed (or stood in)
     before the window takes them */
  if (f->probe)
  {
    ok = ok && ops_rms(b->kv, HD, HD, F(f, L->kv_norm), g->rms_eps, n, b->kv, HD, NULL) &&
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
  if (ratio && g->kv_source[l] && !compress_rows(f, l, err))
    return false;
  if (ratio && g->ix_source[l] && !select_rows(f, l, src, err))
    return false;
  if (ratio)
  {
    const uint32_t vis = (uint32_t)(f->at + 1) / ratio;
    fwd_probe(f, "sel", l, f->at, b->sel, vis < (uint32_t)g->ix_topk ? vis : (uint32_t)g->ix_topk, true);
  }
  AttnCore *core = f->latent[ratio];
  AttnStep asteps[FWD_MAX_BATCH];
  uint32_t n_asteps = 0;
  bool any_unpack = false;
  for (uint32_t i = 0, run; ok && i < n; i += run)
  {
    for (run = 1; i + run < n && f->bs[i + run] == f->bs[i]; run++)
      ;
    const uint8_t *ckv = ratio ? f->ckv_pool[src] : NULL;
    int32_t last = 0;
    for (uint32_t k = i; k < i + run; k++)
      last = f->pin->pos[k] > last ? f->pin->pos[k] : last;
    const uint32_t rows = ckv ? (uint32_t)(last + 1) / ratio : 0;
    if ((rows && rows <= f->ckv_f_rows && (uint64_t)run * (uint32_t)g->ix_topk > rows) ||
        (uint64_t)run * g->window > f->slots)
      any_unpack = true;
    const int32_t floor = f->dec >= 0 && l > f->dec ? f->bs[i]->dec_from : 0;
    asteps[n_asteps++] = (AttnStep){.q = b->q + (uint64_t)i * H * HD, .n_tok = run, .pos = b->pos + i,
                                    .sink = F(f, L->sinks), .out = b->o + (uint64_t)i * H * HD,
                                    .keys = {.k = f->bs[i]->ring[f->ring], .v = f->bs[i]->ring[f->ring], .rows = ckv,
                                             .k_wide = false, .rows_wide = false, .floor = floor,
                                             .sel = ckv ? b->sel + (uint64_t)i * OPS_MAX_SELECT : NULL,
                                             .npick = ckv ? b->n_sel + i : NULL, .stride = ckv ? OPS_MAX_SELECT : 0,
                                             .block_table = ckv ? f->bs[i]->kv.d_pages : NULL}};
  }
  if (ok && !any_unpack)
    ok = attn_core_run_many(core, asteps, n_asteps, NULL);
  else
    for (uint32_t i = 0, run; ok && i < n; i += run) /* a prompt run unpacks into shared ckv_f / ring_f */
    {
      for (run = 1; i + run < n && f->bs[i + run] == f->bs[i]; run++)
        ;
      const uint8_t *ckv = ratio ? f->ckv_pool[src] : NULL;
      uint32_t fmt = KV_FP4_E4M3;
      int32_t last = 0;
      for (uint32_t k = i; k < i + run; k++)
        last = f->pin->pos[k] > last ? f->pin->pos[k] : last;
      const uint32_t rows = ckv ? (uint32_t)(last + 1) / ratio : 0;
      if (rows && rows <= f->ckv_f_rows && (uint64_t)run * (uint32_t)g->ix_topk > rows)
      {
        ok = ops_kv_unpack_paged(KV_FP4_E4M3, ckv, rows, HD, f->bs[i]->kv.d_pages, KV_PAGE_TOKENS / ratio, b->ckv_f,
                                 NULL);
        ckv = (const uint8_t *)b->ckv_f, fmt = KV_F32;
      }
      const void *ring = f->bs[i]->ring[f->ring];
      uint32_t rfmt = KV_FP8;
      if ((uint64_t)run * g->window > f->slots)
      {
        ok = ok && ops_kv_unpack(KV_FP8, ring, f->slots, HD, b->ring_f, NULL);
        ring = b->ring_f, rfmt = KV_F32;
      }
      const int32_t floor = f->dec >= 0 && l > f->dec ? f->bs[i]->dec_from : 0;
      ok = ok && attn_core_run(core,
                               &(AttnStep){.q = b->q + (uint64_t)i * H * HD, .n_tok = run, .pos = b->pos + i,
                                           .sink = F(f, L->sinks), .out = b->o + (uint64_t)i * H * HD,
                                           .keys = {.k = ring, .v = ring, .rows = ckv, .k_wide = rfmt == KV_F32,
                                                    .rows_wide = fmt == KV_F32, .floor = floor,
                                                    .sel = ckv ? b->sel + (uint64_t)i * OPS_MAX_SELECT : NULL,
                                                    .npick = ckv ? b->n_sel + i : NULL,
                                                    .stride = ckv ? OPS_MAX_SELECT : 0,
                                                    .block_table = (ckv && fmt != KV_F32) ? f->bs[i]->kv.d_pages
                                                                                           : NULL}},
                               NULL);
    }
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the attention)");
  fwd_probe(f, "o", l, f->at, b->o, n * H * HD, false);
  /* wo_a: the tokens' attention to f16 once - its rope back and FP8 on the way, o read once (mm_x16_attn) - then
     every group in one launch, group k over its 4,096 of each (the groups' token counts the step's: forward_batch
     sends them) */
  ok = mm_x16_attn(b->o, H * HD, n, H * HD, HD, RD, freqs, b->pos, b->x16, b->overflow, NULL) &&
       mm_group(fwd_type(f, L->out_a), f->oa_tab + (size_t)l * OG, b->oa_cnt, OG, n, OL, oin, b->x16, f->oa_xoff,
                H * HD, b->oa, f->oa_yoff, OG * OL, NULL);
  /* a looped visit's wo_a adapter on the groups' x16 (wo_a's own input), its wo_b one on their outputs */
  ok = ok && fwd_lora(f, DS4_LORA_O_A, NULL, 0, b->x16, n, b->oa, OG * OL) &&
       fwd_mat(f, L->out_b, fwd_dev(f, L->out_b), D, OG * OL, b->oa, OG * OL, n, b->y, D) &&
       fwd_lora(f, DS4_LORA_O_B, b->oa, OG * OL, NULL, n, b->y, D);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the attention's output)");
  fwd_probe(f, "attn_out", l, f->at, b->y, n * D, false);
  return true;
}
