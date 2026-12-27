/* a hy4 layer's blocks (HYV4FlashDecoderLayer): Engram residual, iHC + MLA (sliding or sparse+indexer), iHC + MLP */
#include <hip/hip_runtime_api.h>
#include <math.h>

#include "hy4_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"

/* Engram's residual (always matvec on eg_kv: signed-sqrt gate magnifies f16 rounding) */
static bool engram(Hy4Forward *f, uint32_t n, int l)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  int e = 0;
  for (int k = 0; k < l; k++)
    e += g->engram[k];
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc, dim = (uint32_t)g->engram_dim;
  const uint32_t cols = (uint32_t)((g->engram_ngram - 1) * g->engram_heads);
  return hy4_engram_layer(f, e, n) &&
         (f->w->engram_table->type == QTYPE_BF16
              ? hy4_engram_rows_bf16(f->eg_raw, hy4_fv(f, L->eg_lookup_norm), cols, dim, n, f->emb, f->st)
              : hy4_engram_rows(f->eg_rows, hy4_fv(f, L->eg_lookup_norm), cols, dim, n, f->emb, f->st)) &&
         hy4_seen(f, "eg_x", l, f->emb, (uint64_t)n * cols * dim, false) &&
         hy4_mat(f, L->eg_kv, (hc + 1) * D, cols * dim, f->emb, n, f->ekv, false) &&
         osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ENGRAM, l, f->ekv + (size_t)hc * D, n, (hc + 1) * D, f->st) &&
         hy4_engram_update(f->h, f->ekv, hy4_fv(f, L->eg_kv_b), hy4_fv(f, L->eg_gate), hy4_fv(f, L->eg_hc_scale),
                           hy4_fv(f, L->eg_pre_gamma), hc, D, n, f->st);
}

static bool select_runs(Hy4Forward *f, const float *ixw, const float *groups, const int32_t *block_table,
                        const int32_t *pos, const int32_t *pin_pos, uint32_t off, uint32_t len, uint32_t IH,
                        uint32_t ID, uint32_t pool, uint32_t top, bool read)
{
  bool ok = true;
  for (uint32_t a = 0; ok && a < len; a += HY4_SCORE_ROWS)
  {
    const uint32_t m = len - a < HY4_SCORE_ROWS ? len - a : HY4_SCORE_ROWS, o = off + a;
    const uint32_t mg = (uint32_t)pin_pos[o + m - 1] / pool + 1;
    ok = hy4_ix_select_paged(f->ixq + (uint64_t)o * IH * ID, ixw + (uint64_t)o * IH, groups, IH, ID, pool, top,
                             pos + o, m, mg, f->scores, f->sel + (uint64_t)o * top, f->n_sel + o, read,
                             f->ix_spread, block_table, KV_PAGE_TOKENS, f->st);
  }
  return ok;
}

static bool indexer_runs(Hy4Forward *f, const Hy4Run *run, uint32_t runs, const int32_t *pos, const int32_t *pin_pos,
                         int l, const float *ixk, const float *ixw, bool read)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t ID = (uint32_t)g->ix_dim, IH = (uint32_t)g->ix_heads, pool = (uint32_t)g->ix_pool;
  const uint32_t top = (uint32_t)(g->ix_topk / g->ix_pool);
  const uint64_t cn = f->chunk_tokens ? f->chunk_tokens : f->max_tokens;
  const uint64_t an = cn < HY4_ATTN_CHUNK ? cn : HY4_ATTN_CHUNK;
  const uint64_t score_floats =
      (uint64_t)(an < HY4_SCORE_ROWS ? an : HY4_SCORE_ROWS) * ((uint64_t)f->max_ctx / pool + 1);
  Hy4RowsAtRun rruns[HY4_MAX_RUNS];
  Hy4IxPoolRun pruns[HY4_MAX_RUNS];
  Hy4IxSelectRun sruns[HY4_MAX_RUNS];
  bool all_small = !read;
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    const uint32_t m = run[r].len;
    Hy4Seq *s = run[r].s;
    rruns[r] = (Hy4RowsAtRun){s->keys[l], ixk + o * ID, pos + o, m};
    pruns[r] = (Hy4IxPoolRun){s->keys[l], pos + o, f->groups_pool[l], m, s->kv.d_pages, KV_PAGE_TOKENS};
    const uint32_t mg = (uint32_t)pin_pos[o + m - 1] / pool + 1;
    sruns[r] = (Hy4IxSelectRun){f->ixq + o * IH * ID, ixw + o * IH, f->groups_pool[l], pos + o, f->sel + o * top,
                                f->n_sel + o, m, mg, s->kv.d_pages, KV_PAGE_TOKENS};
    if (m > HY4_SCORE_ROWS)
      all_small = false;
  }
  bool ok = hy4_ix_k_norm_put_runs(rruns, runs, hy4_fv(f, L->ix_k_norm), ID, g->rms_eps, f->kring, f->st) &&
            hy4_ix_pool_at_runs(pruns, runs, f->kring, hy4_dev(f, L->ix_pool_value), hy4_dev(f, L->ix_pool_gate),
                                hy4_fv(f, L->ix_pool_ape), hy4_fv(f, L->ix_pool_norm), ID, pool, (uint32_t)g->rope_dim,
                                g->rms_eps, f->freqs_sparse, f->st);
  if (ok && all_small)
    return hy4_ix_select_runs(sruns, runs, IH, ID, pool, top, f->scores, score_floats, false, f->ix_spread, f->st);
  for (uint32_t r = 0; ok && r < runs; r++)
    ok = select_runs(f, ixw, f->groups_pool[l], run[r].s->kv.d_pages, pos, pin_pos, run[r].off, run[r].len, IH, ID,
                     pool, top, read);
  return ok;
}

static bool dfly_snap_all(Hy4Forward *f, const Hy4Run *run, uint32_t runs, const bool *snap_run, int l)
{
  const int slot = f->dfly ? f->dfly_slot[l] : -1;
  if (slot < 0)
    return true;
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t top = (uint32_t)(g->ix_topk / g->ix_pool);
  Hy4DflySnapSelRun sr[HY4_MAX_RUNS];
  uint32_t ns = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    if (snap_run && !snap_run[r])
      continue;
    const uint32_t len = run[r].len, keep = len < HY4_DFLY_KEEP ? len : HY4_DFLY_KEEP;
    const uint32_t from = run[r].off + len - keep;
    Hy4Seq *s = run[r].s;
    sr[ns++] = (Hy4DflySnapSelRun){s->dsel + (uint64_t)slot * HY4_DFLY_KEEP * top,
                                   s->dn + (uint64_t)slot * HY4_DFLY_KEEP, f->sel + (uint64_t)from * top,
                                   f->n_sel + from, keep};
  }
  return !ns || hy4_dfly_snap_sel_runs(sr, ns, top, f->st);
}

static bool attention_slice(Hy4Forward *f, const Hy4Run *run, uint32_t runs, const bool *snap_run, uint32_t tok0,
                            uint32_t n, int l, bool read, bool on_xn, void *x16_in)
{
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const bool sw = g->sliding[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads[l], ql = (uint32_t)g->q_lora;
  const uint32_t nope = (uint32_t)g->nope_dim, rd = (uint32_t)g->rope_dim, lat = (uint32_t)g->kv_lora;
  const uint32_t vd = (uint32_t)g->v_dim, qk = nope + rd, row = lat + rd, ID = (uint32_t)g->ix_dim;
  const uint32_t IH = (uint32_t)g->ix_heads, top = (uint32_t)(g->ix_topk / g->ix_pool);
  const float *xn = f->xn + (uint64_t)tok0 * D;
  const int32_t *pos = f->pos + tok0;
  const int32_t *pin_pos = f->pin_pos + tok0;
  float *h_out = f->h + (uint64_t)tok0 * (uint64_t)g->hc * D;
  const float *post_in = f->post + (uint64_t)tok0 * (uint64_t)g->hc;
  float *hcs_out = f->hcs + hy4_hc_scratch(tok0);
  const float *freqs = sw ? f->freqs_swa : f->freqs_sparse;
  float *const jo_attn = sw ? f->jo_attn_sw : f->jo_attn_sp;
  float *const gt_buf = sw ? f->gt_sw : f->gt_sp;
  float *const qa_buf = sw ? f->qa_sw : f->qa_sp;
  float *const olat_buf = sw ? f->olat_sw : f->olat_sp;
  float *const ao_buf = sw ? f->ao_sw : f->ao_sp;
  float *const out_buf = sw ? f->out_sw : f->out_sp;
  float *const q_buf = sw ? f->q_sw : f->q_sp;
  float *const qr_buf = sw ? f->qr_sw : f->qr_sp;
  float *const qres_buf = sw ? f->qres_sw : f->qres_sp;
  float *const kva_buf = sw ? f->kva_sw : f->kva_sp;
  f->x16 = x16_in ? (void *)((uint16_t *)x16_in + (uint64_t)tok0 * D) : (sw ? f->x16_sw1 : f->x16_sp1);

  const bool joint1 = n == 1 && !read, joint_n = n > 1 && !read;
  const GpuJoint *J = &f->j_attn[l];
  float *qr = joint1 ? jo_attn + J->off[0] : qr_buf, *kva = joint1 ? jo_attn + J->off[1] : kva_buf;
  float *gt = joint1 ? jo_attn + J->off[2] : gt_buf, *ixk = joint1 ? jo_attn + J->off[3] : f->ixk;
  float *ixw = joint1 ? jo_attn + J->off[4] : f->ixw;
  float *dsts[5] = {qr, kva, gt, ixk, ixw};
  bool on_qres = false;
  bool ok = hy4_seen(f, "attn_x", l, (void *)xn, (uint64_t)n * D, false) &&
            (joint1    ? hy4_joint(f, J, D, xn, jo_attn)
             : joint_n ? hy4_joint_n(f, J, D, xn, n, dsts)
                       : hy4_mat_pair(f, L->q_a, ql, qr, L->kv_a, row, kva, xn, D, n, read, &on_xn) &&
                             hy4_mat_on(f, L->gate, H * vd, gt, xn, D, n, read, &on_xn) &&
                             (sw || hy4_mat_pair(f, L->ix_k, ID, ixk, L->ix_proj, IH, ixw, xn, D, n, read, &on_xn)));
  ok = ok && hy4_part_done(f, 8, &t);
  f->x16 = sw ? f->x16_sw1 : f->x16_sp1;
  float *qb_dsts[2] = {q_buf, f->ixq};
  /* a prompt's attention on f16 sides where the kernels take them: its queries split as they come (the keys part f16,
     the rotary part F32: q_rope, past it in q's room), its queries and output f16 rows in qa's and olat's room, its
     values gated straight into out's x16 - the same bits, no F32 between */
  const bool out_mm = read && n <= f->x16_tokens && !((H * vd) % MM_TILE) && hy4_mm_ok(f, L->out, D, H * vd);
  const bool sides = read && !f->probe && attn_core_f16(f->mla[l]);
  const bool o16 = sides && out_mm && mm_group_put_ok(QTYPE_Q8_0, vd, lat, n);
  const bool qb_mm = read && n <= f->x16_tokens && !(ql % MM_TILE) && hy4_mm_ok(f, L->q_b, H * qk, ql) &&
                     (sw || hy4_mm_ok(f, L->ix_q_b, IH * ID, ql));
  const bool q16 = sides && qb_mm && !(rd % 8) && mm_group_put_ok(QTYPE_Q8_0, lat, nope, n) &&
                   mm_heads_split_ok(hy4_mm_type(f, L->q_b), H, qk, nope, ql, n);
  float *const q_rope = q16 ? (float *)((uint16_t *)q_buf + (uint64_t)n * H * nope) : q_buf;
  if (qb_mm)
  {
    ok = ok && ops_rms_x16(qr, ql, ql, hy4_fv(f, L->q_a_norm), g->rms_eps, n, f->probe ? qres_buf : NULL, ql, f->x16,
                           f->overflow, f->st);
    on_qres = ok;
  }
  else
  {
    ok = ok && ops_rms(qr, ql, ql, hy4_fv(f, L->q_a_norm), g->rms_eps, n, qres_buf, ql, f->st);
  }
  ok = ok && hy4_seen(f, "q_x", l, qres_buf, (uint64_t)n * ql, false) &&
       (q16 ? mm_heads_split(hy4_mm_type(f, L->q_b), hy4_dev(f, L->q_b), H, qk, nope, ql, f->x16, n, q_buf, q_rope,
                             f->overflow, f->st) &&
                  (sw || hy4_mat_on(f, L->ix_q_b, IH * ID, f->ixq, qres_buf, ql, n, read, &on_qres))
        : !read && !sw
            ? hy4_joint_n(f, &f->j_qb[l], ql, qres_buf, n, qb_dsts)
                     : hy4_mat_pair(f, L->q_b, H * qk, q_buf, sw ? NULL : L->ix_q_b, IH * ID, f->ixq, qres_buf, ql, n,
                                    read, &on_qres));
  if (ok && !sw)
    ok = hy4_ix_query(f->ixq, ixw, IH, ID, rd, f->freqs_sparse, pos, n, f->st);
  ok = ok && hy4_part_done(f, 9, &t);
  ok = ok && (q16    ? hy4_heads_q16(f, f->kb_tab + (uint64_t)l * HY4_MAX_HEADS, H, lat, nope, q_buf, n, qa_buf,
                                     H * row, f->kb_yo) &&
                           hy4_mla_qrope16(q_rope, H, rd, row, rd, freqs, pos, n, qa_buf, f->st)
              : read ? hy4_heads_mm(f, f->kb_tab + (uint64_t)l * HY4_MAX_HEADS, H, lat, nope, q_buf, H * qk, qk, n,
                                    qa_buf, H * row, f->kb_yo) &&
                           hy4_mla_qrope(q_buf, H, qk, row, rd, freqs, pos, n, qa_buf, f->st)
                     : hy4_mla_q(q_buf, hy4_dev(f, L->k_b), H, nope, lat, rd, freqs, pos, n, qa_buf, f->st));
  Hy4KvRun kv_runs[HY4_MAX_RUNS];
  AttnStep asteps[HY4_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    const uint32_t m = run[r].len;
    Hy4Seq *s = run[r].s;
    void *cache = sw ? s->cache[l] : f->cache_pool[l];
    const int32_t *bt = sw ? NULL : s->kv.d_pages;
    kv_runs[r] = (Hy4KvRun){kva + o * row, pos + o, cache, m, bt, sw ? 0u : KV_PAGE_TOKENS};
    const int32_t last_p = pin_pos[o + m - 1];
    asteps[r] = (AttnStep){.q = q16 ? NULL : qa_buf + o * H * row,
                           .q16 = q16 ? (const uint16_t *)qa_buf + o * H * row : NULL,
                           .n_tok = m,
                           .pos = pos + o,
                           .sink = hy4_fv(f, L->sinks),
                           .out = o16 ? NULL : olat_buf + o * H * lat,
                           .out16 = o16 ? olat_buf : NULL,
                           .out16_rows = o16 ? n : 0,
                           .x16_row0 = o16 ? (uint32_t)o : 0,
                           .overflow = o16 ? f->overflow : NULL,
                           .read = read,
                           .keys = {.k = cache,
                                    .v = cache,
                                    .n_keys = last_p >= 0 ? (uint32_t)last_p + 1u : 0u,
                                    .sel = sw ? NULL : f->sel + o * top,
                                    .npick = sw ? NULL : f->n_sel + o,
                                    .stride = sw ? 0 : top,
                                    .block_table = bt}};
  }
  ok = ok && hy4_mla_kv_runs(kv_runs, runs, hy4_fv(f, L->kv_a_norm), lat, rd, g->rms_eps, freqs, sw ? f->ring : 0,
                             f->kv8, f->st) &&
       hy4_part_done(f, 10, &t) && (sw || indexer_runs(f, run, runs, pos, pin_pos, l, ixk, ixw, read)) &&
       hy4_part_done(f, 11, &t);
  ok = ok && dfly_snap_all(f, run, runs, snap_run, l);
  ok = ok && attn_core_run_many(f->mla[l], asteps, runs, f->st) && hy4_part_done(f, 12, &t);
  f->x16 = sw ? f->x16_sw3 : f->x16_sp3;
  ok = ok && (o16    ? hy4_heads_gate(f, f->vb_tab + (uint64_t)l * HY4_MAX_HEADS, H, vd, lat, olat_buf, n, gt, H * vd,
                                      f->vb_yo)
              : read ? hy4_heads_mm(f, f->vb_tab + (uint64_t)l * HY4_MAX_HEADS, H, vd, lat, olat_buf, H * lat, lat, n,
                                  ao_buf, H * vd, f->vb_yo) &&
                         (out_mm ? hy4_gate_mul_x16(ao_buf, gt, H * vd, n, f->probe ? ao_buf : NULL, f->x16,
                                                    f->overflow, f->st)
                                 : hy4_gate_mul(ao_buf, gt, (uint64_t)n * H * vd, f->st))
                   : hy4_mla_out(olat_buf, hy4_dev(f, L->v_b), gt, H, lat, vd, n, ao_buf, f->st));
  ok = ok && hy4_part_done(f, 13, &t);
  return ok && hy4_seen(f, "attn_out_x", l, ao_buf, (uint64_t)n * H * vd, false) &&
         (out_mm ? mm_tokens_x16(hy4_mm_type(f, L->out), hy4_dev(f, L->out), D, out_buf, D, NULL, 0, NULL, 0, H * vd,
                                 f->x16, n, f->st)
                 : hy4_mat(f, L->out, D, H * vd, ao_buf, n, out_buf, read)) &&
         osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ATTN, l, out_buf, n, D, f->st) &&
         hy4_rms_hc_post_dot_r(h_out, out_buf, NULL, hy4_fv(f, L->post_attn_norm), g->rms_eps, post_in, (uint32_t)g->hc,
                               D, n, f->fn_ffn[l], 2 * (uint32_t)g->hc, hcs_out, f->hc_r, f->st) &&
         hy4_part_done(f, 14, &t);
}

static bool attn_chunks_aligned(const Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n)
{
  if (n <= HY4_ATTN_CHUNK)
    return true;
  for (uint32_t cur = 0; cur < n;)
  {
    if (cur % MM_TILE)
      return false;
    const uint32_t rem = n - cur;
    uint32_t m = rem < HY4_ATTN_CHUNK ? rem : HY4_ATTN_CHUNK;
    if (f->dfly && cur + m < n)
    {
      const uint32_t cut = cur + m;
      for (uint32_t r = 0; r < runs; r++)
      {
        const uint32_t r_end = run[r].off + run[r].len;
        if (run[r].off < cut && cut < r_end)
        {
          const uint32_t keep = run[r].len < HY4_DFLY_KEEP ? run[r].len : HY4_DFLY_KEEP;
          if (r_end - cut < keep && r_end - keep > cur)
            m = (r_end - keep) - cur;
          break;
        }
      }
    }
    cur += m;
  }
  return true;
}

static bool attention(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, bool read, bool on_xn,
                      void *x16_in)
{
  if (n <= HY4_ATTN_CHUNK)
    return attention_slice(f, run, runs, NULL, 0u, n, l, read, on_xn, NULL);
  for (uint32_t cur = 0; cur < n;)
  {
    const uint32_t rem = n - cur;
    uint32_t m = rem < HY4_ATTN_CHUNK ? rem : HY4_ATTN_CHUNK;
    if (f->dfly && cur + m < n)
    {
      const uint32_t cut = cur + m;
      for (uint32_t r = 0; r < runs; r++)
      {
        const uint32_t r_end = run[r].off + run[r].len;
        if (run[r].off < cut && cut < r_end)
        {
          const uint32_t keep = run[r].len < HY4_DFLY_KEEP ? run[r].len : HY4_DFLY_KEEP;
          if (r_end - cut < keep && r_end - keep > cur)
            m = (r_end - keep) - cur;
          break;
        }
      }
    }
    Hy4Run arun[HY4_MAX_RUNS];
    bool snap[HY4_MAX_RUNS];
    uint32_t aruns = 0;
    for (uint32_t r = 0; r < runs; r++)
    {
      const uint32_t a = run[r].off > cur ? run[r].off : cur;
      const uint32_t e = run[r].off + run[r].len < cur + m ? run[r].off + run[r].len : cur + m;
      if (a >= e)
        continue;
      arun[aruns] = (Hy4Run){run[r].s, a - cur, e - a};
      snap[aruns] = (e == run[r].off + run[r].len);
      aruns++;
    }
    if (!attention_slice(f, arun, aruns, snap, cur, m, l, read, x16_in != NULL, x16_in))
      return false;
    cur += m;
  }
  return true;
}

static bool dense(Hy4Forward *f, uint32_t n, int l, bool read, bool on_xn, const float *next_fn, uint32_t next_rows)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  f->x16 = f->x16_dense;
  const bool joint1 = n == 1 && !read, joint_n = n > 1 && !read;
  float *ga = joint1 ? f->jo_dense + f->j_ffn[l].off[0] : f->dense_ga;
  float *up = joint1 ? f->jo_dense + f->j_ffn[l].off[1] : f->dense_up;
  float *dsts[2] = {ga, up};
  const bool dn_mm = read && n <= f->x16_tokens && !(ff % MM_TILE) && hy4_mm_ok(f, L->ffn_down, D, ff);
  if (!f->probe && hy4_is_w4(f, L->ffn_gate) && hy4_is_w4(f, L->ffn_up) && hy4_is_w4(f, L->ffn_down) &&
      f->w4_h_q && f->w4_h_sx)
  {
    const W4a4Act x_act = {f->w4_x_q, f->w4_x_sx, D, f->chunk_tokens};
    const W4a4Act h_act = {f->w4_h_q, f->w4_h_sx, ff, f->chunk_tokens};
    return w4a4_quant_x(f->xn, D, n, D, &x_act, f->st) &&
           w4a4_gate_up_swiglu(hy4_dev(f, L->ffn_gate), hy4_dev(f, L->ffn_up), ff, D, &x_act, n, &h_act, f->st) &&
           w4a4_mat(hy4_dev(f, L->ffn_down), D, ff, &h_act, n, f->dense_out, D, f->st) &&
           (!(f->ad.sites & OSMOS_ADAPTER_FFN) ||
            osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->dense_out, n, D, f->st)) &&
           (next_fn ? hy4_rms_hc_post_dot_r(f->h, f->dense_out, NULL, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                            (uint32_t)g->hc, D, n, next_fn, next_rows, f->hcs, f->hc_r, f->st)
                    : hy4_rms_hc_post(f->h, f->dense_out, NULL, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                      (uint32_t)g->hc, D, n, f->st));
  }
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const bool dn_fused = dn_mm && on_xn && !f->probe && n16 * 2u <= (uint64_t)f->chunk_tokens * 4u &&
                        hy4_type(f, L->ffn_gate) == hy4_type(f, L->ffn_up) &&
                        mm_swiglu_x16_ok(hy4_type(f, L->ffn_gate), ff, D);
  return hy4_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         (dn_fused ? mm_tokens_swiglu_x16(hy4_type(f, L->ffn_gate), hy4_dev(f, L->ffn_gate), hy4_dev(f, L->ffn_up), ff,
                                          D, f->x16, n, INFINITY, f->dense_ga, f->overflow, f->st) &&
                         mm_tokens_x16(hy4_mm_type(f, L->ffn_down), hy4_dev(f, L->ffn_down), D, f->dense_out, D, NULL,
                                       0,
                                       NULL, 0, ff, f->dense_ga, n, f->st)
                   : ((joint1    ? hy4_joint(f, &f->j_ffn[l], D, f->xn, f->jo_dense)
                       : joint_n ? hy4_joint_n(f, &f->j_ffn[l], D, f->xn, n, dsts)
                                 : hy4_mat_pair(f, L->ffn_gate, ff, ga, L->ffn_up, ff, up, f->xn, D, n, read, &on_xn)) &&
                      (dn_mm ? ops_swiglu_x16(ga, up, ff, INFINITY, NULL, n, f->probe ? f->dense_act : NULL, f->x16,
                                              f->overflow, f->st)
                             : ops_swiglu(ga, up, ff, INFINITY, NULL, n, f->dense_act, f->st)) &&
                      hy4_seen(f, "ffn_down_x", l, f->dense_act, (uint64_t)n * ff, false) &&
                      (dn_mm ? mm_tokens_x16(hy4_mm_type(f, L->ffn_down), hy4_dev(f, L->ffn_down), D, f->dense_out, D,
                                             NULL, 0, NULL, 0, ff, f->x16, n, f->st)
                             : hy4_mat(f, L->ffn_down, D, ff, f->dense_act, n, f->dense_out, read)))) &&
         (!(f->ad.sites & OSMOS_ADAPTER_FFN) ||
          osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->dense_out, n, D, f->st)) &&
         (next_fn ? hy4_rms_hc_post_dot_r(f->h, f->dense_out, NULL, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                          (uint32_t)g->hc, D, n, next_fn, next_rows, f->hcs, f->hc_r, f->st)
                  : hy4_rms_hc_post(f->h, f->dense_out, NULL, hy4_fv(f, L->post_ffn_norm), g->rms_eps, f->post,
                                    (uint32_t)g->hc, D, n, f->st));
}

bool hy4_layer(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, int l, bool read, bool dot_ready,
               const float *next_fn, uint32_t next_rows)
{
  const Hy4Geometry *g = &f->w->geo;
  const Hy4Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc;
  const bool sw = g->sliding[l];
  /* F32 weights (router, ix_proj, ix_k) read F32 f->xn via mv_strided without clearing *ready, so keep fused x16 on
     for all mm-eligible projections and write f->xn alongside x16 only when an F32 projection or probe needs it */
  const bool attn_mm_base = read && !(D % MM_TILE) && hy4_mm_ok(f, L->q_a, (uint32_t)g->q_lora, D) &&
                            hy4_mm_ok(f, L->kv_a, (uint32_t)(g->kv_lora + g->rope_dim), D) &&
                            hy4_mm_ok(f, L->gate, (uint32_t)g->n_heads[l] * (uint32_t)g->v_dim, D);
  const bool attn_xn = f->probe || (!sw && (!hy4_mm_ok(f, L->ix_k, (uint32_t)g->ix_dim, D) ||
                                            !hy4_mm_ok(f, L->ix_proj, (uint32_t)g->ix_heads, D)));
  const bool attn_x16_in_xn = attn_mm_base && n > HY4_ATTN_CHUNK && n <= f->chunk_tokens && n <= f->x16_tokens &&
                              n >= MM_TILE && !attn_xn && attn_chunks_aligned(f, run, runs, n);
  const bool attn_x16 = (attn_mm_base && n <= HY4_ATTN_CHUNK && n <= f->x16_tokens) || attn_x16_in_xn;
  const bool ffn_x16 =
      read && n <= f->x16_tokens && !(D % MM_TILE) &&
      (l < g->n_dense
           ? hy4_mm_ok(f, L->ffn_gate, (uint32_t)g->n_ff, D) && hy4_mm_ok(f, L->ffn_up, (uint32_t)g->n_ff, D)
           : hy4_mm_ok(f, L->routed_down, (uint32_t)g->latent, D) &&
                 hy4_mm_ok(f, L->sh_gate, (uint32_t)g->ff_exp * (uint32_t)g->n_shexp, D) &&
                 hy4_mm_ok(f, L->sh_up, (uint32_t)g->ff_exp * (uint32_t)g->n_shexp, D));
  const bool ffn_xn = f->probe || (l >= g->n_dense && !hy4_mm_ok(f, L->router, (uint32_t)g->n_experts, D));
  void *attn_x16_buf = attn_x16_in_xn ? (void *)f->xn : (sw ? f->x16_sw1 : f->x16_sp1);
  void *ffn_x16_buf = l < g->n_dense ? f->x16_dense : f->x16_moe;
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  return (!g->engram[l] || engram(f, n, l)) && hy4_part_done(f, 0, &t) &&
         (dot_ready ? (attn_x16 ? hy4_hc_pre_from_dot_x16(f->h, hy4_fv(f, L->hc_attn_scale), hy4_fv(f, L->hc_attn_base),
                                                          2 * hc, hc, D, g->rms_eps, g->hc_eps, g->hc_magnitude,
                                                          hy4_fv(f, L->attn_norm), n, attn_xn ? f->xn : NULL, f->post,
                                                          f->hcs, attn_x16_buf, f->overflow, f->st)
                                : hy4_hc_pre_from_dot(f->h, hy4_fv(f, L->hc_attn_scale), hy4_fv(f, L->hc_attn_base),
                                                      2 * hc, hc, D, g->rms_eps, g->hc_eps, g->hc_magnitude,
                                                      hy4_fv(f, L->attn_norm), n, f->xn, f->post, f->hcs, f->st))
                    : (attn_x16 ? hy4_hc_pre_x16(f->h, f->fn_attn[l], hy4_fv(f, L->hc_attn_scale),
                                                 hy4_fv(f, L->hc_attn_base), 2 * hc, hc, D, g->rms_eps, g->hc_eps,
                                                 g->hc_magnitude, hy4_fv(f, L->attn_norm), n, attn_xn ? f->xn : NULL,
                                                 f->post, f->hcs, attn_x16_buf, f->overflow, f->st)
                                : hy4_hc_pre(f->h, f->fn_attn[l], hy4_fv(f, L->hc_attn_scale),
                                             hy4_fv(f, L->hc_attn_base), 2 * hc, hc, D, g->rms_eps, g->hc_eps,
                                             g->hc_magnitude, hy4_fv(f, L->attn_norm), n, f->xn, f->post, f->hcs,
                                             f->st))) &&
         hy4_part_done(f, 1, &t) && attention(f, run, runs, n, l, read, attn_x16, attn_x16_in_xn ? f->xn : NULL) &&
         hy4_part_done(f, 2, &t) &&
         (ffn_x16 ? hy4_hc_pre_from_dot_x16(f->h, hy4_fv(f, L->hc_ffn_scale), hy4_fv(f, L->hc_ffn_base), 2 * hc, hc, D,
                                            g->rms_eps, g->hc_eps, g->hc_magnitude, hy4_fv(f, L->ffn_norm), n,
                                            ffn_xn ? f->xn : NULL, f->post, f->hcs, ffn_x16_buf, f->overflow, f->st)
                  : hy4_hc_pre_from_dot(f->h, hy4_fv(f, L->hc_ffn_scale), hy4_fv(f, L->hc_ffn_base), 2 * hc, hc, D,
                                        g->rms_eps, g->hc_eps, g->hc_magnitude, hy4_fv(f, L->ffn_norm), n, f->xn,
                                        f->post, f->hcs, f->st)) &&
         hy4_part_done(f, 3, &t) &&
         (l < g->n_dense ? dense(f, n, l, read, ffn_x16, next_fn, next_rows) && hy4_part_done(f, 5, &t)
                         : hy4_moe(f, n, l, read, ffn_x16, next_fn, next_rows) && hy4_part_done(f, 4, &t));
}
