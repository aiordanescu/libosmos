/* Mistral 5 decoder block forward: Wide Residual (fused write+next-read) + GDP / DSA + Dense FFN / Shortcut MoE */
#include "m5_impl.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/run/gpu.h"

bool m5_dsa_run(M5Forward *f, const M5DsaTensors *dt, const float *ix_qnw, const float *ix_qnb, const float *ix_knw,
                const float *ix_knb, uint8_t *kv_base, uint8_t *ix_base, uint64_t kv_page_stride, M5KvFmt kv_fmt,
                uint32_t n_seqs, uint32_t n, uint32_t min_pos, uint32_t max_pos, uint32_t max_len, const float *x_in,
                bool on_x, bool read, float *out, int layer_id)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, HQ = (uint32_t)g->n_heads, HD = (uint32_t)g->head_dim;
  const uint32_t IH = (uint32_t)g->ix_heads, ID = (uint32_t)g->ix_dim, TOPK = (uint32_t)g->ix_topk;
  f->x16 = on_x ? (void *)f->h_out : f->x16_dsa;

  /* 1. Main MQA Q, K, V + indexer K (always stored so future tokens > topk have full indexer history!) */
  bool ready = on_x;
  const void *j_dsa = layer_id >= 0 ? f->j_dsa[g->dsa_idx[layer_id]] : f->j_mtp_dsa;
  bool ok, ix_in = false; /* ix_in: ix_k went with q, k, v */
  if (f->int4 && m5_is_w4a4(f, dt->q) && m5_is_w4a4(f, dt->k) && m5_is_w4a4(f, dt->v))
  {
    const W4a4Act act = {f->w4_q, f->w4_sx, D, n};
    W4a4Out outs[W4A4_JOINT_MAX] = {
        {m5_dev(f, dt->q), HQ * HD, f->dsa_q, HQ * HD},
        {m5_dev(f, dt->k), HD, f->dsa_k, HD},
        {m5_dev(f, dt->v), HD, f->dsa_v, HD},
    };
    const bool ixk_w4 = m5_is_w4a4(f, dt->ix_k);
    if (ixk_w4)
      outs[3] = (W4a4Out){m5_dev(f, dt->ix_k), ID, f->dsa_ik, ID};
    ok = w4a4_quant_x(x_in, D, n, D, &act, f->st) && w4a4_mat_multi(outs, ixk_w4 ? 4u : 3u, D, &act, n, f->st) &&
         (ixk_w4 || m5_mat_on(f, dt->ix_k, ID, f->dsa_ik, x_in, D, n, read, &ready));
  }
  else
  {
    if (!read && j_dsa)
    {
      const MvOut outs[3] = {{f->dsa_q, HQ * HD, HQ * HD}, {f->dsa_k, HD, HD}, {f->dsa_v, HD, HD}};
      const MvOut ix_out = {f->dsa_ik, ID, ID};
      const MvSlab qkv = {m5_type(f, dt->q), D, j_dsa, x_in, D, 3u, outs};
      const MvSlab ixk = {m5_type(f, dt->ix_k), D, m5_dev(f, dt->ix_k), x_in, D, 1u, &ix_out};
      ix_in = m5_merges(f) && !m5_is_w4a4(f, dt->ix_k) && ixk.type == QTYPE_BF16;
      ok = m5_inputs(f, &qkv, ix_in ? &ixk : &(MvSlab){0}, n);
    }
    else if (!m5_is_w4a4(f, dt->k) && !m5_is_w4a4(f, dt->v) &&
             (m5_is_w4a4(f, dt->q) || (m5_type(f, dt->q) != m5_type(f, dt->k) && m5_type(f, dt->k) == m5_type(f, dt->v))))
      ok = m5_mat_on(f, dt->q, HQ * HD, f->dsa_q, x_in, D, n, read, &ready) &&
           m5_mat_pair(f, dt->k, HD, f->dsa_k, dt->v, HD, f->dsa_v, x_in, D, n, read, &ready);
    else
      ok = m5_mat_pair(f, dt->q, HQ * HD, f->dsa_q, dt->k, HD, f->dsa_k, x_in, D, n, read, &ready) &&
           m5_mat_on(f, dt->v, HD, f->dsa_v, x_in, D, n, read, &ready);
    ok = ok && (ix_in || m5_mat_on(f, dt->ix_k, ID, f->dsa_ik, x_in, D, n, read, &ready));
  }
  f->x16 = f->x16_dsa;
  ok = ok && m5_ride_route(f, n);
  const M5DsaBatch db = {.n_seqs = n_seqs, .n_tokens = n, .page_shift = KV_PAGE_SHIFT, .kv_page_stride = kv_page_stride,
                         .ix_page_stride = f->ix_page_stride, .kv_base = kv_base, .ix_base = ix_base,
                         .seq_of = f->seq_of, .pos_of = f->pos_of, .pages = f->d_pages, .min_pos = min_pos,
                         .max_pos = max_pos, .tok_off = f->tok_off, .tok_len = f->tok_len, .max_len = max_len,
                         .overflow = f->overflow};
  ok = ok && m5_dsa_kv_store(&db, f->dsa_k, f->dsa_v, HD, kv_fmt, f->st) &&
       m5_dsa_ix_k_store(&db, f->dsa_ik, ix_knw, ix_knb, g->ix_eps, ID, f->st);

  /* 2. Indexer Q + sparse top-K selection ONLY when at least one token has pos + 1 > topk */
  const bool sparse = max_pos + 1u > TOPK;
  if (ok && sparse)
  {
    const uint32_t iqt = m5_type(f, dt->ix_q);
    const bool iqn_side = read && n <= f->x16_tokens && m5_mm_known(iqt) && mm_fits(iqt, IH * ID, D);
    const Q4xX16 s_iqn = {f->x16_dsa, f->overflow, D, 0};
    bool iqn_ready = iqn_side;
    ok = m5_mat(f, dt->ix_w, IH, D, x_in, n, f->dsa_iw, read) &&
         m5_layernorm(x_in, ix_qnw, ix_qnb, g->ix_eps, n, D, false, iqn_side ? NULL : f->dsa_iqn,
                      iqn_side ? &s_iqn : NULL, f->st) &&
         m5_mat_on(f, dt->ix_q, IH * ID, f->dsa_iq, f->dsa_iqn, D, n, read, &iqn_ready) &&
         m5_dsa_ix_q_prep(f->dsa_iq, f->dsa_iw, n, IH, ID, f->dsa_iq_deq, f->dsa_iw_sc, f->st);
  /* DSA indexer score scratch overhead per token row: align256(8*128*2) + align256(8*4) (m5_dsa.hip) */
  enum { M5_DSA_IX_ROW_META_BYTES = 2304u, M5_DSA_IX_CHUNK_ALIGN = 64u };
  const uint32_t max_ctx_step = max_pos + 1u;
  const uint64_t row_b = (uint64_t)max_ctx_step * M5_F + M5_DSA_IX_ROW_META_BYTES;
  uint64_t dyn_c = f->dsa_ix_scr_bytes / (row_b ? row_b : 1u);
  if (dyn_c > n)
    dyn_c = n;
  if (read && dyn_c > M5_DSA_IX_CHUNK_ALIGN && dyn_c < n)
    dyn_c &= ~(uint64_t)(M5_DSA_IX_CHUNK_ALIGN - 1u);
  if (dyn_c < 1u)
    dyn_c = 1u;
  uint32_t chunk = (uint32_t)dyn_c;
  while (chunk > 1u && m5_dsa_ix_scratch(chunk, max_ctx_step) > f->dsa_ix_scr_bytes)
    chunk = chunk > M5_DSA_IX_CHUNK_ALIGN ? (chunk - M5_DSA_IX_CHUNK_ALIGN) : (chunk >> 1);
  for (uint32_t a = 0; ok && a < n; a += chunk)
  {
    const uint32_t c = n - a < chunk ? n - a : chunk;
    const bool whole_b = (a == 0u && c == n);
    const M5DsaBatch sub = {.n_seqs = n_seqs, .n_tokens = c, .page_shift = KV_PAGE_SHIFT,
                            .kv_page_stride = kv_page_stride, .ix_page_stride = f->ix_page_stride,
                            .kv_base = kv_base, .ix_base = ix_base, .seq_of = f->seq_of + a,
                            .pos_of = f->pos_of + a, .pages = f->d_pages, .min_pos = min_pos, .max_pos = max_pos,
                            .tok_off = whole_b ? f->tok_off : NULL, .tok_len = whole_b ? f->tok_len : NULL,
                            .max_len = whole_b ? max_len : 0u, .overflow = f->overflow};
    ok = m5_dsa_ix_select(&sub, f->dsa_iq_deq + (uint64_t)a * IH * ID, f->dsa_iw_sc + (uint64_t)a * IH, IH, ID, TOPK,
                          max_ctx_step, read, f->dsa_sel + (uint64_t)a * TOPK, f->dsa_npick + a, f->dsa_ix_scr, f->st);
  }
  }

  /* 3. Sparse MQA attention (read=true single-pass WMMA Flash-Attention; decode split-K FP32) + output projection */
  const uint32_t aot = m5_type(f, dt->out);
  const bool ao_side = read && n <= f->x16_tokens && m5_mm_known(aot) && mm_fits(aot, D, HQ * HD);
  const bool ao_need_f32 = !ao_side || f->probe != NULL;
  bool ao_ready = ao_side;
  if (ok && read)
  {
    const Q4xX16 s_ao = {f->x16_dsa, f->overflow, HQ * HD, 0};
    ok = m5_dsa_attn(&db, f->dsa_q, sparse ? f->dsa_sel : NULL, sparse ? f->dsa_npick : NULL, HQ, HD, TOPK, kv_fmt,
                     true, ao_need_f32 ? f->dsa_ao : NULL, ao_side ? &s_ao : NULL, NULL, f->st);
  }
  else
  {
    for (uint32_t a = 0; ok && a < n; a += f->attn_chunk)
    {
      const uint32_t c = n - a < f->attn_chunk ? n - a : f->attn_chunk;
      const M5DsaBatch sub = {.n_seqs = n_seqs, .n_tokens = c, .page_shift = KV_PAGE_SHIFT,
                              .kv_page_stride = kv_page_stride, .ix_page_stride = f->ix_page_stride,
                              .kv_base = kv_base, .ix_base = ix_base, .seq_of = f->seq_of + a,
                              .pos_of = f->pos_of + a, .pages = f->d_pages, .min_pos = min_pos, .max_pos = max_pos,
                              .overflow = f->overflow};
      ok = m5_dsa_attn(&sub, f->dsa_q + (uint64_t)a * HQ * HD, sparse ? f->dsa_sel + (uint64_t)a * TOPK : NULL,
                       sparse ? f->dsa_npick + a : NULL, HQ, HD, TOPK, kv_fmt, false, f->dsa_ao + (uint64_t)a * HQ * HD,
                       NULL, f->dsa_attn_scr, f->st);
    }
  }
  ok = ok && m5_seen(f, "dsa_ao", layer_id, f->dsa_ao, (uint64_t)n * HQ * HD, false) &&
       (f->ride || m5_mat_on(f, dt->out, D, out, f->dsa_ao, HQ * HD, n, read, &ao_ready));
  return ok;
}

static bool gdp_prenorm_ok(const M5Forward *f)
{
  const M5Geometry *g = &f->w->geo;
  return g->gdp_conv == 4 && g->gdp_qk_dim == M5_KERNEL_GDP_K && g->gdp_v_dim == M5_KERNEL_GDP_V &&
         g->gdp_householder == 3 && (f->d_conv & 127u) == 0u;
}

static bool gdp_db_mm(const M5Forward *f, int l, uint32_t n, bool read)
{
  const M5Geometry *g = &f->w->geo;
  const M5Layer *L = &f->w->layer[l];
  if (!read || n > f->x16_tokens || !g->is_gdp[l] || !L->gdp_decay || !f->j_gdp_db[g->gdp_idx[l]])
    return false;
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->gdp_v_heads, P = (uint32_t)g->gdp_householder;
  const uint32_t dbt = m5_type(f, L->gdp_decay);
  return gdp_prenorm_ok(f) && m5_mm_known(dbt) && mm_fits(dbt, H + H * P, D);
}

static bool gdp_run(M5Forward *f, int l, uint32_t n_seqs, uint32_t n, uint32_t max_len, bool on_x, bool read)
{
  const M5Geometry *g = &f->w->geo;
  const M5Layer *L = &f->w->layer[l];
  const M5LayerF32 *F = &f->lf[l];
  const uint32_t D = (uint32_t)g->n_embd;
  const uint32_t H = (uint32_t)g->gdp_v_heads, K = (uint32_t)g->gdp_qk_dim, V = (uint32_t)g->gdp_v_dim;
  const uint32_t P = (uint32_t)g->gdp_householder, HV = H * V;
  const int gi = g->gdp_idx[l];
  f->x16 = on_x ? (void *)f->h_out : f->x16_gdp;

  bool ok;
  const bool db_packed = gdp_db_mm(f, l, n, read);
  if (!read && f->j_gdp[gi])
  {
    const MvOut outs[4] = {{f->gdp_qkv_in, f->d_conv, f->d_conv},
                           {f->gdp_z, HV, HV},
                           {f->gdp_decay, H, H},
                           {f->gdp_beta, H * P, H * P}};
    const MvSlab in = {m5_type(f, L->gdp_qkv), D, f->j_gdp[gi], f->xn, D, 4u, outs};
    ok = m5_inputs(f, &in, &(MvSlab){0}, n);
  }
  else if (!read && f->j_gdp_qo[gi] && f->j_gdp_db[gi])
  {
    const MvOut qo_outs[2] = {{f->gdp_qkv_in, f->d_conv, f->d_conv}, {f->gdp_z, HV, HV}};
    const MvOut db_outs[2] = {{f->gdp_decay, H, H}, {f->gdp_beta, H * P, H * P}};
    const MvSlab qo = {m5_type(f, L->gdp_qkv), D, f->j_gdp_qo[gi], f->xn, D, 2u, qo_outs};
    const MvSlab db = {m5_type(f, L->gdp_decay), D, f->j_gdp_db[gi], f->xn, D, 2u, db_outs};
    ok = m5_inputs(f, &qo, &db, n);
  }
  else
  {
    bool ready = on_x;
    if (!read && f->j_gdp_qo[gi])
    {
      const MvOut qo_outs[2] = {{f->gdp_qkv_in, f->d_conv, f->d_conv}, {f->gdp_z, HV, HV}};
      ok = mv_joint(m5_type(f, L->gdp_qkv), f->j_gdp_qo[gi], D, f->xn, D, n, qo_outs, 2u, f->st);
    }
    else
      ok = m5_mat_pair(f, L->gdp_qkv, f->d_conv, f->gdp_qkv_in, L->gdp_o_gate, HV, f->gdp_z, f->xn, D, n, read, &ready);
    if (ok && db_packed)
      ok = (ready || mm_x16_whole(f->xn, D, n, D, f->x16, f->overflow, f->st)) &&
           mm_tokens_x16(m5_type(f, L->gdp_decay), f->j_gdp_db[gi], H + H * P, f->gdp_og, H + H * P, NULL, 0, NULL, 0,
                         D, f->x16, n, f->st);
    else if (ok && !read && f->j_gdp_db[gi])
    {
      const MvOut db_outs[2] = {{f->gdp_decay, H, H}, {f->gdp_beta, H * P, H * P}};
      ok = mv_joint(m5_type(f, L->gdp_decay), f->j_gdp_db[gi], D, f->xn, D, n, db_outs, 2u, f->st);
    }
    else if (ok)
      ok = m5_mat_on(f, L->gdp_decay, H, f->gdp_decay, f->xn, D, n, read, &ready) &&
           m5_mat_on(f, L->gdp_beta, H * P, f->gdp_beta, f->xn, D, n, read, &ready);
  }
  f->x16 = f->x16_gdp;

  const M5GdpBatch gb = {n_seqs, f->tok_off, f->tok_len, f->pos0, M5_RING_SLOTS,
                         f->d_conv_ptrs + (uint64_t)gi * M5_MAX_RUNS, f->d_ssm_ptrs + (uint64_t)gi * M5_MAX_RUNS,
                         max_len};
  const uint32_t ogt = m5_type(f, L->gdp_out);
  const bool og_side = read && n <= f->x16_tokens && m5_mm_known(ogt) && mm_fits(ogt, D, HV);
  const Q4xX16 s_og = {f->x16_gdp, f->overflow, HV, 0};
  bool og_ready = og_side;
  const bool prenorm = gdp_prenorm_ok(f);
  const bool chunk_gdp = prenorm && read && n_seqs == 1u && n > 256u;
  const bool scan =
      !read && !f->probe && m5_merges(f) && m5_gdp_scan_ok(n, f->d_conv, (uint32_t)g->gdp_conv, H, K, V, P);
  const M5GdpScan gs = {f->gdp_qkv_in, F->gdp_qkv_conv, F->gdp_a_log, F->gdp_dt_bias, f->gdp_z, F->gdp_o_norm,
                        f->gdp_qkv_out, f->gdp_decay, f->gdp_beta, f->gdp_o, f->gdp_og, f->d_conv, H,
                        g->gdp_decay_min, g->rms_eps};
  if (ok && !scan)
    ok = m5_ride_route(f, n);
  ok = ok &&
       (scan ? m5_gdp_scan(&gb, &gs, n, f->ride ? &f->ride->route : NULL, f->st)
        : chunk_gdp
            ? m5_gdp_prefill_chunked(&gb, f->gdp_qkv_in, F->gdp_qkv_conv, f->d_conv, (uint32_t)g->gdp_conv,
                                     f->gdp_qkv_out, db_packed ? f->gdp_og : NULL, f->gdp_decay, f->gdp_beta,
                                     F->gdp_a_log, F->gdp_dt_bias, g->gdp_decay_min, H, K, V, P, f->gdp_z,
                                     F->gdp_o_norm, g->rms_eps, n, f->gdp_o, (og_side && !f->probe) ? NULL : f->gdp_og,
                                     og_side ? &s_og : NULL, f->st)
            : ((prenorm ? m5_gdp_conv_norm_gates(&gb, f->gdp_qkv_in, F->gdp_qkv_conv, f->d_conv, (uint32_t)g->gdp_conv,
                                                 f->gdp_qkv_out, db_packed ? f->gdp_og : NULL, f->gdp_decay,
                                                 f->gdp_beta, F->gdp_a_log, F->gdp_dt_bias, g->gdp_decay_min, H, K, V,
                                                 P, n, f->st)
                        : m5_gdp_conv_silu(&gb, f->gdp_qkv_in, F->gdp_qkv_conv, f->d_conv, (uint32_t)g->gdp_conv,
                                           f->gdp_qkv_out, f->st)) &&
               m5_gdp_recur(&gb, f->gdp_qkv_out, f->gdp_decay, f->gdp_beta, F->gdp_a_log, F->gdp_dt_bias,
                            g->gdp_decay_min, H, K, V, P, prenorm, f->gdp_o, f->st) &&
               m5_gdp_o_gate_norm(f->gdp_o, f->gdp_z, F->gdp_o_norm, g->rms_eps, n, H, V,
                                  (og_side && !f->probe) ? NULL : f->gdp_og, og_side ? &s_og : NULL, f->st))) &&
       m5_seen(f, "gdp_og", l, f->gdp_og, (uint64_t)n * HV, false) &&
       (f->ride || m5_mat_on(f, L->gdp_out, D, f->gdp_out, f->gdp_og, HV, n, read, &og_ready));
  return ok;
}

static bool mix_side(const M5Forward *f, int nl, uint32_t n, bool read, Q4xX16 *out, bool *skip_f32)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd;
  *skip_f32 = false;
  if (!read || !m5_side_fits_d(f, n))
    return false;
  /* Cross-phase D-wide x16 lives in persistent f->h_out (dead until final layer readout): zero scratch aliasing */
  *out = (Q4xX16){(void *)f->h_out, f->overflow, D, 0};
  if (gdp_db_mm(f, nl, n, read))
  {
    const M5Layer *L = &f->w->layer[nl];
    const uint32_t qt = m5_type(f, L->gdp_qkv), gt = m5_type(f, L->gdp_o_gate);
    const uint32_t HV = (uint32_t)(g->gdp_v_heads * g->gdp_v_dim);
    *skip_f32 = m5_mm_known(qt) && mm_fits(qt, f->d_conv, D) && m5_mm_known(gt) && mm_fits(gt, HV, D);
  }
  return true;
}

static bool write_next(M5Forward *f, int l, uint32_t n, bool read, const float *u, const float *extra_u, const float *wl,
                       const float *rl, bool *on_x)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  *on_x = false;
  if (l + 1 < f->layer_hi)
  {
    const M5LayerF32 *N = &f->lf[l + 1];
    const bool n_moe = g->ffn_kind[l + 1] == M5_FFN_MOE, use_s2 = m5_sc_side_ok(f, l + 1, n, read);
    Q4xX16 s1 = {0}, s2 = {(void *)f->x_sc, f->overflow, D, 0};
    bool skip_f32 = false;
    const bool use_s1 = mix_side(f, l + 1, n, read, &s1, &skip_f32);
    *on_x = use_s1;
    return m5_wide_write_read_norm(f->R, u, extra_u, wl, rl, g->max_forget, N->attn_res_read, N->attn_norm,
                                   n_moe ? N->sc_res_read : NULL, n_moe ? N->sc_norm : NULL, g->rms_eps, n, S, D,
                                   skip_f32 ? NULL : f->xn, use_s1 ? &s1 : NULL, (n_moe && !use_s2) ? f->x_sc : NULL,
                                   use_s2 ? &s2 : NULL, f->st);
  }
  if (!f->is_last)
    /* Stage boundary: write R on this GPU; next GPU runs m5_layer_prep_at (0-ULP identical to fused write_read_norm) */
    return m5_wide_write(f->R, u, extra_u, wl, rl, g->max_forget, n, S, D, f->st);
  return m5_wide_write_read_norm(f->R, u, extra_u, wl, rl, g->max_forget, f->out_res_read_f, f->out_norm_f, NULL, NULL,
                                 g->rms_eps, n, S, D, f->h_out, NULL, NULL, NULL, f->st);
}

bool m5_layer_prep_at(M5Forward *f, int l, uint32_t n, bool read, bool *on_x)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  *on_x = false;
  if (!g->n_layers)
    return m5_wide_read_norm(f->R, f->out_res_read_f, f->out_norm_f, g->rms_eps, n, S, D, f->h_out, NULL, f->st);
  const M5LayerF32 *F = &f->lf[l];
  Q4xX16 s1 = {0}, s2 = {(void *)f->x_sc, f->overflow, D, 0};
  bool skip_f32 = false;
  const bool use_s1 = mix_side(f, l, n, read, &s1, &skip_f32), use_s2 = m5_sc_side_ok(f, l, n, read);
  *on_x = use_s1;
  return (g->ffn_kind[l] == M5_FFN_MOE)
             ? m5_wide_read_norm2(f->R, F->attn_res_read, F->attn_norm, F->sc_res_read, F->sc_norm, g->rms_eps, n, S, D,
                                  skip_f32 ? NULL : f->xn, use_s1 ? &s1 : NULL, use_s2 ? NULL : f->x_sc,
                                  use_s2 ? &s2 : NULL, f->st)
             : m5_wide_read_norm(f->R, F->attn_res_read, F->attn_norm, g->rms_eps, n, S, D, skip_f32 ? NULL : f->xn,
                                 use_s1 ? &s1 : NULL, f->st);
}

bool m5_layer_prep0(M5Forward *f, uint32_t n, bool read, bool *on_x) { return m5_layer_prep_at(f, 0, n, read, on_x); }

bool m5_layer(M5Forward *f, uint32_t n_seqs, uint32_t n, uint32_t min_pos, uint32_t max_pos, uint32_t max_len, int l,
              bool read, bool *on_x)
{
  const M5Geometry *g = &f->w->geo;
  const M5Layer *L = &f->w->layer[l];
  const M5LayerF32 *F = &f->lf[l];
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams, FF = (uint32_t)g->n_ff;
  const bool is_gdp = g->is_gdp[l];
  const uint8_t ffn = g->ffn_kind[l];

  /* 0. Shortcut MoE exact prefetch: x_sc is already ready before the mixer, so start either cold NVMe reads
        (streamed builds) or early router + lat_down + D2H (CPU-offload decode) BEFORE GDP/DSA runs on GPU! */
  M5MoePrefetch pf = {0};
  if (!f->whole && ffn == M5_FFN_MOE &&
      !m5_moe_prefetch(f, &L->moe, F->router_bias, (uint32_t)g->moe_idx[l] - f->moe_slot_base, l, n, read, f->x_sc,
                       &pf))
    return false;
  if (!read && f->cpu && f->whole && ffn == M5_FFN_MOE &&
      !m5_moe_cpu_prefetch(f, &L->moe, F->router_bias, (uint32_t)g->moe_idx[l] - f->moe_slot_base, l, n, f->x_sc, &pf))
    return false;

  /* 1. Run mixer (GDP or DSA) on pre-prepared f->xn; ride: with the block's experts, its output projection left to them */
  M5Ride ride;
  f->ride = m5_ride_make(f, l, n, read, &ride) ? &ride : NULL;
  float *mix_out = is_gdp ? f->gdp_out : f->dsa_out;
  bool ok = is_gdp ? gdp_run(f, l, n_seqs, n, max_len, *on_x, read)
                   : m5_dsa_run(f, &L->dsa, F->ix_q_norm_w, F->ix_q_norm_b, F->ix_k_norm_w, F->ix_k_norm_b,
                                f->kv_pool_dev[g->dsa_idx[l]], f->ix_pool_dev[g->dsa_idx[l]], f->kv_page_stride,
                                f->kv_fmt, n_seqs, n, min_pos, max_pos, max_len, f->xn, *on_x, read, f->dsa_out, l);
  if (f->ride)
  {
    ok = ok && m5_ride_moe(f, l, n, mix_out);
    f->ride = NULL;
    return ok && write_next(f, l, n, read, f->out_moe, f->sh_o, F->ffn_res_write, F->ffn_res_ret, on_x);
  }
  ok = ok && osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ATTN, l, mix_out, n, D, f->st);
  if (!ok)
    return false;

  /* 2. Fused write-back + next read (either this block's FFN or next block's mixer / final readout) */
  if (ffn == M5_FFN_NONE)
    ok = write_next(f, l, n, read, mix_out, NULL, F->attn_res_write, F->attn_res_ret, on_x);
  else if (ffn == M5_FFN_DENSE)
  {
    const uint32_t upt = m5_type(f, L->ffn_up), dnt = m5_type(f, L->ffn_down);
    const bool in_side = read && m5_side_fits_d(f, n) && m5_mm_known(upt) && mm_fits(upt, FF, D);
    const Q4xX16 s_in = {(void *)f->h_out, f->overflow, D, 0};
    const bool dn_side = read && n <= f->x16_tokens && m5_mm_known(dnt) && mm_fits(dnt, D, FF);
    const bool fused_dn = in_side && dn_side && n > MM_BATCH_TOKENS && !f->probe && mm_clamped_relu2_x16_ok(upt, FF, D);
    const bool fused_w4 = f->int4 && !f->probe && m5_is_w4a4(f, L->ffn_up) && m5_is_w4a4(f, L->ffn_down) &&
                          (FF % W4A4_GROUP) == 0u && (D % W4A4_GROUP) == 0u;
    const Q4xX16 s_act = {f->x16_dense, f->overflow, FF, 0};
    bool in_ready = in_side, act_ready = dn_side;
    ok = m5_wide_write_read_norm(f->R, mix_out, NULL, F->attn_res_write, F->attn_res_ret, g->max_forget,
                                 F->ffn_res_read, F->ffn_norm, NULL, NULL, g->rms_eps, n, S, D,
                                 in_side ? NULL : f->xn, in_side ? &s_in : NULL, NULL, NULL, f->st);
    if (ok && fused_w4)
    {
      const W4a4Act in_act = {f->w4_q, f->w4_sx, D, n};
      const W4a4Act mid_act = {(uint8_t *)f->ff_u, f->ff_a, FF, n};
      ok = w4a4_quant_x(f->xn, D, n, D, &in_act, f->st) &&
           w4a4_mat_crelu2(m5_dev(f, L->ffn_up), FF, D, &in_act, n, g->clamp_scale, &mid_act, f->st) &&
           w4a4_mat(m5_dev(f, L->ffn_down), D, FF, &mid_act, n, f->ff_o, D, f->st);
    }
    else if (ok && fused_dn)
      ok = mm_tokens_clamped_relu2_x16(upt, m5_dev(f, L->ffn_up), FF, D, f->h_out, n, g->clamp_scale, f->ff_u,
                                       f->overflow, f->st) &&
           mm_tokens_x16(dnt, m5_dev(f, L->ffn_down), D, f->ff_o, D, NULL, 0, NULL, 0, FF, f->ff_u, n, f->st);
    else if (ok && !read && !f->probe && !m5_is_w4a4(f, L->ffn_up) && mv_strided_crelu2_ok(upt))
      ok = mv_strided_crelu2(upt, m5_dev(f, L->ffn_up), FF, D, f->xn, D, n, g->clamp_scale, f->ff_a, FF, f->st) &&
           m5_mat(f, L->ffn_down, D, FF, f->ff_a, n, f->ff_o, false);
    else if (ok)
    {
      f->x16 = in_side ? (void *)f->h_out : f->x16_dense;
      ok = m5_mat_on(f, L->ffn_up, FF, f->ff_u, f->xn, D, n, read, &in_ready);
      f->x16 = f->x16_dense;
      ok = ok && m5_clamped_relu2(f->ff_u, n, FF, g->clamp_scale, NULL, dn_side ? NULL : f->ff_a,
                                  dn_side ? &s_act : NULL, f->st) &&
           m5_mat_on(f, L->ffn_down, D, f->ff_o, f->ff_a, FF, n, read, &act_ready);
    }
    ok = ok && (!(f->ad.sites & OSMOS_ADAPTER_FFN_SHEXP) ? osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->ff_o, n, D, f->st) : true) &&
         write_next(f, l, n, read, f->ff_o, NULL, F->ffn_res_write, F->ffn_res_ret, on_x);
  }
  else
  {
    const uint32_t sh = (uint32_t)(g->ff_exp * g->n_shared), sht = m5_type(f, L->moe.sh_up);
    const bool in_side = read && m5_side_fits_d(f, n) && m5_mm_known(sht) && mm_fits(sht, sh, D);
    const Q4xX16 s_in = {(void *)f->h_out, f->overflow, D, 0};
    ok = m5_wide_write_read_norm(f->R, mix_out, NULL, F->attn_res_write, F->attn_res_ret, g->max_forget,
                                 F->ffn_res_read, F->ffn_norm, NULL, NULL, g->rms_eps, n, S, D,
                                 in_side ? NULL : f->xn, in_side ? &s_in : NULL, NULL, NULL, f->st) &&
         m5_moe_run(f, &L->moe, F->router_bias, F->lat_norm, (uint32_t)g->moe_idx[l] - f->moe_slot_base, n, read,
                    f->xn, in_side, f->x_sc, m5_sc_side_ok(f, l, n, read), f->out_moe, f->sh_o, l, &pf) &&
         (!(f->ad.sites & OSMOS_ADAPTER_FFN) ||
          osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->out_moe, n, D, f->st)) &&
         osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->sh_o, n, D, f->st) &&
         write_next(f, l, n, read, f->out_moe, f->sh_o, F->ffn_res_write, F->ffn_res_ret, on_x);
  }
  if (ok && f->tap && (ok = gpu_stream_drain(f->st)))
    f->tap(f->tap_arg, l, f->R, n, S, D);
  return ok && m5_seen(f, "block_R", l, f->R, (uint64_t)n * S * D, false);
}
