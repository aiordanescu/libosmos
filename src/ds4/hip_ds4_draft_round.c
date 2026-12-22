#include "ds4_draft_impl.h"
#include "lane.h"
#include "osmos/err.h"

/* a pass's three blocks on its lanes' DRAFTER_BLOCK rows each (DeepSeek's DSparkBlock: the trunk's layer in small) */

bool drafter_mat(Drafter *d, uint32_t type, const void *w0, uint32_t r0, float *y0, const void *w1, uint32_t r1,
                 float *y1, uint32_t cols, const float *x, uint32_t n, bool *held)
{
  const bool mm = mm_known(type) && mm_fits(type, r0, cols) && (!w1 || mm_fits(type, r1, cols));
  if (!mm)
    return mv_strided(type, w0, r0, cols, x, cols, n, y0, r0, NULL) &&
           (!w1 || mv_strided(type, w1, r1, cols, x, cols, n, y1, r1, NULL));
  *held = mm_tokens(type, w0, r0, y0, r0, w1, r1, y1, r1, cols, x, cols, n, d->x16, d->overflow, *held, NULL);
  return *held;
}

static bool attention(Drafter *d, const DBlock *k, Seq *const *s, uint32_t lanes, int b, bool held_in)
{
  const Geometry *g = d->f->g;
  const uint32_t T = DRAFTER_BLOCK, D = g->n_embd, H = g->n_heads, HD = g->head_dim, RD = g->rope_dim;
  const uint32_t QL = g->q_lora, G = g->o_groups, OL = g->o_lora, oin = H * HD / G, n = lanes * T;
  const uint32_t W = (uint32_t)g->window;
  const uint64_t rb = kv_row_bytes(KV_FP8, HD);
  const float *fr = d->f->freqs_win;
  const bool qb_x16 = n <= MM_MAX_TOKENS && mm_known(QTYPE_Q8_0) && mm_fits(QTYPE_Q8_0, H * HD, QL);
  bool held_qb = qb_x16, held_ob = false;
  bool ok = drafter_mat(d, QTYPE_Q8_0, k->wq_a, QL, d->qa, k->wkv, HD, d->kv, D, d->x, n, &held_in) &&
            (qb_x16 ? ops_rms_x16(d->qa, QL, QL, k->q_norm, g->rms_eps, n, NULL, QL, d->x16, d->overflow, NULL)
                    : ops_rms(d->qa, QL, QL, k->q_norm, g->rms_eps, n, d->qa, QL, NULL)) &&
            drafter_mat(d, QTYPE_Q8_0, k->wq_b, H * HD, d->q, NULL, 0, NULL, QL, d->qa, n, &held_qb) &&
            ops_kv_finish(d->kv, HD, k->kv_norm, g->rms_eps, RD, fr, d->pos_q, NULL, 0, d->q, H, n, NULL);
  /* each lane's: the ring's rows before its p0 (every row's window: positions p0 - window .. p0 - 1), then its
     block's own T rows - every row's, no causal mask - as the selected rows */
  AttnStep ast[DRAFTER_LANES];
  for (uint32_t i = 0; i < lanes; i++)
  {
    const uint64_t r0 = (uint64_t)i * T;
    const uint8_t *ring = s[i]->dring + (uint64_t)b * W * rb;
    ast[i] = (AttnStep){.q = d->q + r0 * H * HD,
                        .n_tok = T,
                        .pos = d->pos_a + r0,
                        .sink = k->sink,
                        .out = d->o + r0 * H * HD,
                        .keys = {.k = ring,
                                 .v = ring,
                                 .rows = d->kv + r0 * HD,
                                 .sel = d->sel,
                                 .npick = d->n_sel,
                                 .stride = DRAFTER_BLOCK}};
  }
  ok = ok && attn_core_run_many(d->latent, ast, lanes, NULL);
  if (ok && mm_fits(QTYPE_Q8_0, OL, oin))
    ok = mm_x16_attn(d->o, H * HD, n, H * HD, HD, RD, fr, d->pos_q, d->x16, d->overflow, NULL) &&
         mm_group(QTYPE_Q8_0, k->oa_tab, d->oa_cnt, G, n, OL, oin, d->x16, d->f->oa_xoff, H * HD, d->oa,
                  d->f->oa_yoff, G * OL, NULL);
  else
    ok = ok && ops_rope(d->o, H, HD, RD, H * HD, fr, d->pos_q, true, n, NULL) &&
         ops_fp8_round(d->o, (uint64_t)n * H * HD, NULL, 0, NULL) &&
         mv_group(QTYPE_Q8_0, k->oa_tab, n * G, OL, oin, d->o, oin, 1, d->oa, NULL);
  return ok && drafter_mat(d, QTYPE_Q8_0, k->wo_b, D, d->y, NULL, 0, NULL, G * OL, d->oa, n, &held_ob);
}

/* the routed experts (DRAFTER_TOPK a row: grouped via route_tok_scored + q8_experts where q8 takes them, reading each
   active expert once per chunk across all lanes' blocks instead of P independent matvecs; else mv_group) and the shared
   one */
static bool moe(Drafter *d, const DBlock *k, uint32_t lanes, bool held_sh, bool use_q8)
{
  const Geometry *g = d->f->g;
  const uint32_t T = lanes * DRAFTER_BLOCK, D = g->n_embd, FF = g->expert_ff, P = lanes * DRAFTER_PAIRS,
                 K = DRAFTER_TOPK, LP = DRAFTER_LANE_PAIRS;
  const uint32_t ptr = sizeof(void *) / sizeof(float);
  /* shared expert first (consumes FFN pre-norm's x16 when held_sh, fuses swiglu + x16 for sh2, and its output d->sye
     is folded into the routed experts' gather-sum via ops_gather_sum_add) */
  const bool dn_x16 = T <= MM_MAX_TOKENS && mm_known(QTYPE_Q8_0) && mm_fits(QTYPE_Q8_0, D, FF);
  bool held_dn = dn_x16;
  bool ok = drafter_mat(d, QTYPE_Q8_0, k->sh1, FF, d->sga, k->sh3, FF, d->sup, D, d->xf, T, &held_sh) &&
            (dn_x16 ? ops_swiglu_x16(d->sga, d->sup, FF, DRAFTER_SWIGLU_LIMIT, NULL, T, NULL, d->x16, d->overflow, NULL)
                    : ops_swiglu(d->sga, d->sup, FF, DRAFTER_SWIGLU_LIMIT, NULL, T, d->shh, NULL)) &&
            drafter_mat(d, QTYPE_Q8_0, k->sh2, D, d->sye, NULL, 0, NULL, FF, d->shh, T, &held_dn) &&
            mv_strided(QTYPE_BF16, k->gate, DRAFTER_EXPERTS, D, d->xf, D, T, d->logits, DRAFTER_EXPERTS, NULL);
  if (ok && use_q8)
  {
    const uint32_t chunk = q8_decode_chunk(T);
    const bool fuse_h = q8_experts_round_fused(d->ex_type, d->ex_type, D, FF, Q8_ACT_LANE);
    const Q8Experts q8 = {.act = Q8_ACT_LANE,
                          .gate_type = d->ex_type,
                          .up_type = d->ex_type,
                          .down_type = d->ex_type,
                          .wg = d->tab,
                          .wu = d->tab + P,
                          .wd = d->tab + 2 * (uint64_t)P,
                          .cnt = d->q_cnt,
                          .xrow = d->q_xrow,
                          .xin = d->q_gidx,
                          .n = P,
                          .max_cnt = chunk,
                          .max_entries = route_tok_max_entries(P, DRAFTER_EXPERTS, chunk),
                          .by_count = true,
                          .d = D,
                          .ff = FF,
                          .x = NULL, /* d->q_x / d->q_xd fused into ops_hc_mix_pre_rms */
                          .x_rows = T,
                          .xq = d->q_x,
                          .xqd = d->q_xd,
                          .scale = d->q_wsel,
                          .lim = DRAFTER_SWIGLU_LIMIT,
                          .h = fuse_h ? NULL : d->hh,
                          .h_rows = P,
                          .hq = d->q_h,
                          .hqd = d->q_hd,
                          .y = d->ye};
    return route_tok_scored(d->logits, k->gate_bias, T, K, DRAFTER_EXPERTS, g->expert_scale, OPS_SCORE_SQRT_SOFTPLUS,
                            chunk, k->ex_tab, d->ridx, d->rw, d->q_gidx, d->q_sidx, d->q_wsel, d->q_cnt, d->q_xrow,
                            d->tab, d->overflow, NULL) &&
           q8_experts(&q8, NULL) && ops_gather_sum_add(d->moe, d->ye, d->q_sidx, K, T, D, d->sye, NULL);
  }
  ok = ok && ops_router(d->logits, k->gate_bias, DRAFTER_EXPERTS, K, g->expert_scale, T, d->ridx, d->rw, NULL);
  for (int r = 0; ok && r < 3; r++)
    ok = ops_gather_rows((float *)(d->tab + (uint64_t)r * LP), (const float *)k->ex[r], d->ridx, P, ptr, NULL);
  return ok && mv_group(d->ex_type, d->tab, P, FF, D, d->xf, D, K, d->ga, NULL) &&
         mv_group(d->ex_type, d->tab + LP, P, FF, D, d->xf, D, K, d->up, NULL) &&
         ops_swiglu(d->ga, d->up, FF, DRAFTER_SWIGLU_LIMIT, d->rw, P, d->hh, NULL) &&
         mv_group(d->ex_type, d->tab + 2 * LP, P, D, FF, d->hh, FF, 1, d->ye, NULL) &&
         ops_gather_sum_add(d->moe, d->ye, d->pair, K, T, D, d->sye, NULL);
}

bool drafter_blocks(Drafter *d, Seq *const *s, uint32_t lanes, char *err)
{
  Forward *f = d->f;
  const Geometry *g = f->g;
  const uint32_t T = lanes * DRAFTER_BLOCK, D = g->n_embd, hc = g->hc; /* (the positions d->pos_q / pos_a's) */
  const bool attn_x16 = T <= MM_MAX_TOKENS && mm_known(QTYPE_Q8_0) && mm_fits(QTYPE_Q8_0, g->q_lora, D) &&
                        mm_fits(QTYPE_Q8_0, g->head_dim, D);
  const bool sh_x16 = T <= MM_MAX_TOKENS && mm_known(QTYPE_Q8_0) && mm_fits(QTYPE_Q8_0, g->expert_ff, D);
  const bool use_q8 = !f->no_int8 && d->q_x && q8_takes(d->ex_type) && D % LANE_Q8_VALUES == 0 &&
                      g->expert_ff % LANE_Q8_VALUES == 0 && (q8_enabled() || !d->hh);
  bool ok = ops_embed(f->w->embed->type, fwd_dev(f, f->w->embed), D, d->ids, T, hc, d->h, NULL) &&
            ops_hc_dot(d->b[0].hca_fn, d->h, hc, D, T, d->hcp, NULL);
  const float *pre = d->pre0; /* the first block's: stream 0 */
  for (int b = 0; ok && b < DRAFTER_BLOCKS; b++)
  {
    const DBlock *k = &d->b[b];
    ok = ops_hc_mix_pre_rms(d->hcp, k->hca_scale, k->hca_base, hc, D, g->rms_eps, g->hc_eps, g->sinkhorn_iters, T,
                            d->a_pre, d->a_post, d->a_comb, d->h, pre, k->attn_norm, d->x, attn_x16 ? d->x16 : NULL,
                            attn_x16 ? d->overflow : NULL, NULL, NULL, NULL) &&
         attention(d, k, s, lanes, b, attn_x16) &&
         ops_hc_post_dot(d->y, d->h, d->a_post, d->a_comb, hc, D, T, d->mid, k->hcf_fn, d->hcp, NULL) &&
         ops_hc_mix_pre_rms(d->hcp, k->hcf_scale, k->hcf_base, hc, D, g->rms_eps, g->hc_eps, g->sinkhorn_iters, T,
                            d->f_pre, d->f_post, d->f_comb, d->mid, d->a_pre, k->ffn_norm, d->xf,
                            sh_x16 ? d->x16 : NULL, sh_x16 ? d->overflow : NULL, use_q8 ? d->q_x : NULL,
                            use_q8 ? d->q_xd : NULL, NULL) &&
         moe(d, k, lanes, sh_x16, use_q8) &&
         (b + 1 < DRAFTER_BLOCKS
              ? ops_hc_post_dot(d->moe, d->mid, d->f_post, d->f_comb, hc, D, T, d->h, d->b[b + 1].hca_fn, d->hcp, NULL)
              : ops_hc_post(d->moe, d->mid, d->f_post, d->f_comb, hc, D, T, d->h, NULL));
    pre = d->f_pre; /* the next block's attention pre: this one's FFN mix (the trunk's lag) */
  }
  ok = ok && ops_hc_pre(d->h, d->f_pre, hc, D, T, d->xc, NULL);
  return ok || osmos_fail(err, "a GPU call failed (the drafter's blocks)");
}
