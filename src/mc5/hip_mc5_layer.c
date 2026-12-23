/* a MiniCPM5 layer's blocks (transformers' MiniCPM5MoeDecoderLayer): gated attention - q and its gate from their
   matrices, the whole head roped in-place (no q/k norm), the paged Q8_0 cache, sigmoid(gate) a value times the output
   - then the MLP (the dense SwiGLU, or the MoE: mc5_moe), each added into the residual, the next norm after. every op
   a token's own sums: its bits whatever the step */
#include <math.h>
#include <stdlib.h>

#include "mc5_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"

/* every run's q and k roped (no norms; q in-place) and its K and V rows into its pages, then the attention over each
   run's positions, the gate a value, into att; the output projection into y */
static bool attention(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = H * hd, kv = KV * hd;
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  bool ready = !f->probe && n <= f->x16_rows && mc5_attn_x16(f, l);
  const uint32_t qt = mc5_type(f, L->q);
  const bool batch4 = ready && n <= MM_BATCH_TOKENS && mc5_type(f, L->gate) == qt && mc5_type(f, L->k) == qt &&
                      mc5_type(f, L->v) == qt && mc5_mm_takes(f, L->q, q, D) && mc5_mm_takes(f, L->gate, q, D) &&
                      mc5_mm_takes(f, L->k, kv, D) && mc5_mm_takes(f, L->v, kv, D);
  const bool w4_all = f->int4 && mc5_is_w4a4(f, L->q) && mc5_is_w4a4(f, L->gate) && mc5_is_w4a4(f, L->k) &&
                      mc5_is_w4a4(f, L->v);
  MmPart ap[4] = {{mc5_dev(f, L->q), q, f->x16, f->q, q},
                  {mc5_dev(f, L->gate), q, f->x16, f->gate, q},
                  {mc5_dev(f, L->k), kv, f->x16, f->k, kv},
                  {mc5_dev(f, L->v), kv, f->x16, f->v, kv}};
  const W4a4Act w4_a = {f->w4_q, f->w4_sx, D, n};
  const W4a4Out w4_o[4] = {{mc5_dev(f, L->q), q, f->q, q},
                           {mc5_dev(f, L->gate), q, f->gate, q},
                           {mc5_dev(f, L->k), kv, f->k, kv},
                           {mc5_dev(f, L->v), kv, f->v, kv}};
  bool ok = mc5_seen(f, "attn_x", l, f->xn, (uint64_t)n * D, false) &&
            (w4_all ? (w4a4_quant_x(f->xn, D, n, D, &w4_a, f->st) && w4a4_mat_multi(w4_o, 4, D, &w4_a, n, f->st))
             : batch4 ? mm_batch(qt, D, ap, 4, n, f->st)
                      : (mc5_mat_pair(f, L->q, q, f->q, L->gate, q, f->gate, f->xn, D, n, &ready) &&
                         mc5_mat_pair(f, L->k, kv, f->k, L->v, kv, f->v, f->xn, D, n, &ready))) &&
            mc5_part(f, 0, &t);
  const bool att_x16 = !f->probe && (read || n <= MC5_ATT_X16_DECODE) && n <= f->x16_rows &&
                       mc5_mm_takes(f, L->out, D, q);
  Q4xQkKvRun qkr[MC5_MAX_RUNS];
  AttnStep st[MC5_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    Mc5Seq *s = run[r].s;
    /* q roped in-place (f->q -> f->q): qk_norm_rope_cs reads the entire head into LDS before writing */
    qkr[r] = (Q4xQkKvRun){.qfull = f->q + o * q,
                          .k = f->k + o * kv,
                          .v = f->v + o * kv,
                          .q = f->q + o * q,
                          .gate = NULL,
                          .k_out = NULL,
                          .kc = f->kc[l],
                          .vc = f->vc[l],
                          .n_tok = run[r].len,
                          .pos0 = s->pos,
                          .block_table = s->kv.d_pages,
                          .page_size = KV_PAGE_TOKENS};
    st[r] = (AttnStep){.q = f->q + o * q,
                       .n_tok = run[r].len,
                       .pos0 = (uint32_t)s->pos,
                       .keys = {.k = f->kc[l], .v = f->vc[l], .n_keys = f->max_ctx, .block_table = s->kv.d_pages},
                       .gate = f->gate + o * q,
                       .out = att_x16 ? NULL : f->att + o * q,
                       .read = read,
                       .x16 = att_x16 ? f->x16 : NULL,
                       .overflow = att_x16 ? f->overflow : NULL,
                       .x16_row0 = att_x16 ? (uint32_t)o : 0u};
  }
  return ok && q4x_qk_kv_put_runs(qkr, runs, H, KV, hd, &f->rope, NULL, NULL, 0.0f, f->st) && mc5_part(f, 1, &t) &&
         attn_core_run_many(f->attn, st, runs, f->st) && mc5_part(f, 2, &t) &&
         mc5_seen(f, "attn_out_x", l, f->att, (uint64_t)n * q, false) &&
         mc5_mat_ready(f, L->out, D, q, f->att, n, f->y, att_x16) && mc5_part(f, 3, &t);
}

/* the dense layer's SwiGLU on xn into y */
static bool dense(Mc5Forward *f, uint32_t n, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  bool ready = !f->probe && n <= f->x16_rows && mc5_ffn_x16(f, l);
  const bool sw_x16 = !f->probe && n <= f->x16_rows && mc5_mm_takes(f, L->ffn_down, D, ff);
  if (f->int4 && !f->probe && mc5_is_w4a4(f, L->ffn_gate) && mc5_is_w4a4(f, L->ffn_up) && mc5_is_w4a4(f, L->ffn_down))
  {
    const W4a4Act in_a = {f->w4_q, f->w4_sx, D, n}, mid_a = {f->w4_hq, f->w4_hsx, ff, n};
    return w4a4_quant_x(f->xn, D, n, D, &in_a, f->st) &&
           w4a4_gate_up_swiglu(mc5_dev(f, L->ffn_gate), mc5_dev(f, L->ffn_up), ff, D, &in_a, n, &mid_a, f->st) &&
           w4a4_mat(mc5_dev(f, L->ffn_down), D, ff, &mid_a, n, f->y, D, f->st) && mc5_part(f, 9, &t);
  }
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const uint32_t gt = mc5_type(f, L->ffn_gate), dt = mc5_type(f, L->ffn_down);
  const bool fused_gu = ready && sw_x16 && gt == mc5_type(f, L->ffn_up) &&
                        !mc5_is_w4a4(f, L->ffn_gate) && !mc5_is_w4a4(f, L->ffn_up) &&
                        mm_swiglu_x16_ok(gt, ff, D) && n16 * ff * 2u <= (uint64_t)f->max_tokens * ff * F;
  if (fused_gu)
    return mm_tokens_swiglu_x16(gt, mc5_dev(f, L->ffn_gate), mc5_dev(f, L->ffn_up), ff, D, f->x16, n,
                                INFINITY, f->ga, f->overflow, f->st) &&
           mm_tokens_x16(dt, mc5_dev(f, L->ffn_down), D, f->y, D, NULL, 0, NULL, 0, ff, f->ga, n, f->st) &&
           mc5_part(f, 9, &t);
  return mc5_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         mc5_mat_pair(f, L->ffn_gate, ff, f->ga, L->ffn_up, ff, f->up, f->xn, D, n, &ready) &&
         (sw_x16 ? ops_swiglu_x16(f->ga, f->up, ff, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->st)
                 : ops_swiglu(f->ga, f->up, ff, INFINITY, NULL, n, f->act, f->st)) &&
         mc5_seen(f, "ffn_down_x", l, f->act, (uint64_t)n * ff, false) &&
         mc5_mat_ready(f, L->ffn_down, D, ff, f->act, n, f->y, sw_x16) && mc5_part(f, 9, &t);
}

/* y into the residual, then h normed (w) into xn (x16 when the next block uses mm; xq/xqd on MoE decodes when the
   routed experts use q8; skip_xn drops the dead F32 xn write when every consumer reads x16; suppressed under f->probe) */
static bool residual(Mc5Forward *f, uint32_t n, const GgufTensor *w, bool read, bool make_x16, bool make_q8,
                     bool skip_xn)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd;
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  const bool use_q8 = !f->probe && !read && w && make_q8;
  const bool use_x16 = !f->probe && w && make_x16 && n <= f->x16_rows;
  float *xn_dst = (use_x16 && !use_q8 && skip_xn) ? NULL : f->xn;
  const bool ok =
      (use_q8 && use_x16)
          ? ops_rms_add_rms_x16_q8(f->h, f->y, NULL, mc5_fv(f, w), g->rms_eps, D, n, f->xn, f->x16, f->overflow, f->xq,
                                   f->xqd, f->st)
          : use_q8
                ? ops_rms_add_rms_q8(f->h, f->y, NULL, mc5_fv(f, w), g->rms_eps, D, n, f->xn, f->xq, f->xqd, f->st)
                : use_x16
                      ? ops_rms_add_rms_x16(f->h, f->y, NULL, mc5_fv(f, w), g->rms_eps, D, n, xn_dst, f->x16,
                                            f->overflow, f->st)
                      : ops_rms_add_rms(f->h, f->y, NULL, w ? mc5_fv(f, w) : NULL, g->rms_eps, D, n, f->xn, f->st);
  return ok && mc5_part(f, 4, &t);
}

bool mc5_layer(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read, bool fuse_out,
               bool head_x16, bool head_rem, bool *tap_done)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd;
  const bool last = l + 1 == g->n_layers;
  const GgufTensor *next = !last ? f->w->layer[l + 1].attn_norm : (fuse_out ? f->w->output_norm : NULL);
  const bool next_x16 = !f->probe && next != NULL && n <= f->x16_rows && (last ? head_x16 : mc5_attn_x16(f, l + 1));
  const bool next_all_mm = next != NULL && (last ? !head_rem : mc5_attn_all_mm(f, l + 1));
  const bool moe_q8 = !f->w4a4_experts && l >= g->n_dense && mc5_moe_q8(f, l);
  /* on overlapped resident decodes, route_tok_scored_q8 rounds xn -> xq/xqd in parallel with routing */
  const bool defer_q8 = moe_q8 && f->whole && mc5_moe_side(f, n, read);
  const bool xq_prepared = !f->probe && !read && moe_q8 && !defer_q8;
  if (tap_done)
    *tap_done = false;
  if (!attention(f, run, runs, n, l, read) ||
      !osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ATTN, l, f->y, n, D, f->st) ||
      !residual(f, n, L->ffn_norm, read, mc5_ffn_x16(f, l), moe_q8 && !defer_q8,
                l < g->n_dense && mc5_dense_all_mm(f, l)))
    return false;
  if (l < g->n_dense)
    return dense(f, n, l) &&
           (!(f->ad.sites & OSMOS_ADAPTER_FFN) ||
            osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->y, n, D, f->st)) &&
           residual(f, n, next, read, next_x16, false, next_all_mm);
  float *tap_dst = f->df && f->tap_of[l] >= 0 ? f->taps + (uint64_t)f->tap_of[l] * D : NULL;
  const uint32_t tap_stride = tap_dst ? (uint32_t)f->df->geo.n_taps * D : 0;
  /* next_xn uses persistent f->xn (never f->xf, which aliases f->sh in Phase C!) */
  float *next_xn = (!next || (next_x16 && next_all_mm)) ? NULL : f->xn;
  bool post_done = false;
  if (!mc5_moe(f, n, l, read, xq_prepared, next, next_xn, next_x16, tap_dst, tap_stride, &post_done))
    return false;
  if (post_done)
  {
    if (tap_done && tap_dst)
      *tap_done = true;
    return true;
  }
  if ((f->ad.sites & OSMOS_ADAPTER_FFN) && !osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->y, n, D, f->st))
    return false;
  return residual(f, n, next, read, next_x16, false, next_all_mm);
}
