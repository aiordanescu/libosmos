/* MiniCPM5's MoE (mc5_impl.h's mc5_moe): the router (sigmoid, the bias to choose, the chosen normalized x scale), the
   routed experts on the layer's normed input - each read once for the tokens that picked it, a decode's on the
   matvec or int8 (route_tok's tables when every expert is resident, else the host's over the membrane), a read's on
   the matrix cores (mm_group) - and the shared expert, summed into y. Hy4's MoE without its latent projections or
   clamp: a token's sums its own in either math, its picks' order and its sum's (slot order) its own */
#include <math.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "mc5_impl.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/moe_route.h"

uint64_t mc5_read_entries(uint64_t n, const Mc5Geometry *g)
{
  return moe_read_entries(n, (uint32_t)g->n_used, (uint32_t)g->n_experts);
}

uint64_t mc5_read_slots(uint64_t n, const Mc5Geometry *g)
{
  return moe_read_slots(n, (uint32_t)g->n_used, (uint32_t)g->n_experts);
}

static MoeHostScratch host_scratch(Mc5Forward *f)
{
  MoeHostScratch sc = f->moe_sc;
  sc.moe_dev = f->moe_dev, sc.h_ex = f->h_ex;
  return sc;
}

bool mc5_moe_q8(const Mc5Forward *f, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ffe = (uint32_t)g->ff_exp;
  return f->q8 && q8_enabled() && !(D % 32) && !(ffe % 32) && q8_takes(L->exp_gate->type) &&
         q8_takes(L->exp_up->type) && q8_takes(L->exp_down->type);
}

/* a decode's routed experts: the tables (route_tok / route_tok_scored on the GPU, whole; else the host's over the
   membrane), then the int8 experts or the matvecs - into eg_y by slot */
static bool decode_experts(Mc5Forward *f, int l, uint32_t n, const int32_t **sidx, bool fused_router, bool xq_prepared)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t D = (uint32_t)g->n_embd, ffe = (uint32_t)g->ff_exp;
  const bool use_q8 = mc5_moe_q8(f, l);
  const uint32_t chunk = use_q8 ? q8_decode_chunk(n) : (n < MV_MAX_TOKENS ? n : MV_MAX_TOKENS);
  MoeDecTab dt = {(const void **)f->wptr, (const void **)f->wptr + nk, (const void **)f->wptr + 2 * nk,
                  f->gidx, f->sidx, f->cnt, f->xrow, f->wsel, nk};
  if (f->whole)
  {
    const void *const *tab = f->exp_tab + (uint64_t)(l - g->n_dense) * 3 * E;
    const bool routed =
        fused_router
            ? route_tok_scored_q8(f->logit_r, mc5_fv(f, L->router_bias), n, K, E, g->expert_scale, OPS_SCORE_SIGMOID,
                                  chunk, tab, nk <= ROUTE_MAX_EXPERTS ? NULL : f->idx,
                                  nk <= ROUTE_MAX_EXPERTS ? NULL : f->wtok, f->gidx, f->sidx, f->wsel, f->cnt, f->xrow,
                                  dt.wg, f->fault, NULL, use_q8 ? f->xn : NULL, use_q8 ? D : 0, use_q8 ? f->xq : NULL,
                                  use_q8 ? f->xqd : NULL, f->st)
            : route_tok(f->idx, f->wtok, n, K, E, chunk, tab, f->gidx, f->sidx, f->wsel, f->cnt, f->xrow, dt.wg,
                        f->fault, f->st);
    if (!routed)
      return false;
  }
  else
  {
    MoeHostScratch sc = host_scratch(f);
    MoeRoute rt;
    if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt, NULL) ||
        !moe_stage_decode(f->ex.mem, f->whole, f->h_tab, (uint32_t)(l - g->n_dense), E, nk, K, chunk, &rt, &sc, f->st,
                          &dt, NULL))
      return false;
  }
  *sidx = dt.sidx;
  if (use_q8)
  {
    const bool fuse_h = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, D, ffe, Q8_ACT_LANE);
    /* xq/xqd are ready iff residual() rounded them (xq_prepared) or fused whole route_tok_scored_q8 just rounded them */
    const bool q8_ready = xq_prepared || (f->whole && fused_router);
    const Q8Experts e = {.gate_type = L->exp_gate->type,
                         .up_type = L->exp_up->type,
                         .down_type = L->exp_down->type,
                         .wg = dt.wg,
                         .wu = dt.wu,
                         .wd = dt.wd,
                         .cnt = dt.cnt,
                         .xrow = dt.xrow,
                         .xin = dt.gidx,
                         .n = dt.ne,
                         .max_cnt = chunk,
                         .max_entries = f->whole ? route_tok_max_entries(nk, E, chunk) : 0,
                         .by_count = f->whole,
                         .h_cnt = f->whole ? NULL : f->moe_sc.h_rcnt,
                         .d = D,
                         .ff = ffe,
                         .x = q8_ready ? NULL : f->xn,
                         .x_rows = n,
                         .xq = f->xq,
                         .xqd = f->xqd,
                         .scale = dt.wsel,
                         .lim = INFINITY,
                         .ga = f->eg_g,
                         .up = f->eg_u,
                         .h = fuse_h ? NULL : f->eg_h,
                         .h_rows = nk,
                         .hq = f->hq,
                         .hqd = f->hqd,
                         .y = f->eg_y};
    return q8_experts(&e, f->st);
  }
  /* f->xg aliases f->eg_y (xg dies at up before down writes eg_y); f->eg_h == f->eg_g (in-place swiglu) */
  return ops_gather_rows(f->xg, f->xn, dt.gidx, nk, D, f->st) &&
         mv_group_tok(L->exp_gate->type, dt.wg, dt.cnt, dt.xrow, dt.ne, chunk, ffe, D, f->xg, D, f->eg_g, ffe, f->st) &&
         mv_group_tok(L->exp_up->type, dt.wu, dt.cnt, dt.xrow, dt.ne, chunk, ffe, D, f->xg, D, f->eg_u, ffe, f->st) &&
         ops_swiglu(f->eg_g, f->eg_u, ffe, INFINITY, dt.wsel, nk, f->eg_h, f->st) &&
         mv_group_tok(L->exp_down->type, dt.wd, dt.cnt, dt.xrow, dt.ne, chunk, D, ffe, f->eg_h, ffe, f->eg_y, D, f->st);
}

/* a read's routed experts on the matrix cores: every expert resident - mm_group's tables built on the GPU
   (q4x_expert_tiles), the SwiGLU fused into xe16; else the host's tables over the membrane */
static bool read_experts(Mc5Forward *f, int l, uint32_t n, bool x16_ready, const int32_t **sidx)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t D = (uint32_t)g->n_embd, ffe = (uint32_t)g->ff_exp;
  if (f->whole)
  {
    MoeStage st = {NULL, f->moe_dev, 0, f->moe_dev_cap};
    Q4xExpertBounds bd;
    q4x_expert_bounds(nk, E, &bd);
    Q4xExpertTiles et = {.where = f->sidx, .fault = f->fault, .wtok = f->wtok, .wsel = f->wsel};
    const uint64_t ml = (uint64_t)(l - g->n_dense);
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
      et.tab[j] = f->exp_tab + (ml * 3 + (uint64_t)j) * E;
    if (!moe_stage_carve_tiles(&st, &bd, E, &et))
      return false;
    *sidx = f->sidx;
    const bool fused_gu = x16_ready && L->exp_gate->type == L->exp_up->type &&
                          mm_group_swiglu_ok(L->exp_gate->type, ffe, D);
    /* eg_g_rd / eg_u_rd alias eg_y: ops_swiglu_x16_rows finishes reading them before down writes eg_y */
    return q4x_expert_tiles(f->idx, nk, K, E, D, ffe, &et, f->st) &&
           (fused_gu ? mm_group_tile_runs_swiglu(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                                 Q4X_TILE_RUNS, n, ffe, D, f->x16, et.xg, et.gidx, f->wsel, et.yg,
                                                 INFINITY, f->xe16, f->overflow, f->st)
                     : (mm_x16_rows(f->xn, D, et.gidx, bd.slots, D, f->xe16, f->overflow, f->st) &&
                        mm_group_tile_runs(L->exp_gate->type, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n,
                                           ffe, D, f->xe16, et.xg, f->eg_g_rd, et.yg, f->st) &&
                        mm_group_tile_runs(L->exp_up->type, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n,
                                           ffe, D, f->xe16, et.xg, f->eg_u_rd, et.yg, f->st) &&
                        ops_swiglu_x16_rows(f->eg_g_rd, f->eg_u_rd, ffe, INFINITY, f->wsel, et.hidx, bd.slots, f->xe16,
                                            f->overflow, f->st))) &&
           mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, D, ffe,
                              f->xe16, et.xd, f->eg_y, et.yd, f->st);
  }
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  MoeReadTab tab = {0};
  uint32_t e_n = 0;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt, NULL) ||
      !moe_stage_read(f->ex.mem, f->whole, f->h_tab, (uint32_t)(l - g->n_dense), E, nk, D, ffe, &rt, &sc, f->st, &e_n,
                      &tab, NULL))
    return false;
  *sidx = tab.sidx;
  const bool fused_gu = x16_ready && L->exp_gate->type == L->exp_up->type &&
                        mm_group_swiglu_ok(L->exp_gate->type, ffe, D);
  return (fused_gu
              ? mm_group_runs_swiglu(L->exp_gate->type, tab.wg, tab.wu, f->moe_sc.h_rcnt, tab.rcnt, e_n, ffe, D, f->x16,
                                     tab.rx, tab.rgidx, tab.wsel, tab.ry, INFINITY, f->xe16, f->overflow, f->st)
              : (mm_x16_rows(f->xn, D, tab.rgidx, rt.slots, D, f->xe16, f->overflow, f->st) &&
                 mm_group_runs(L->exp_gate->type, tab.wg, f->moe_sc.h_rcnt, tab.rcnt, e_n, ffe, D, f->xe16, tab.rx,
                               f->eg_g_rd, tab.ry, ffe, f->st) &&
                 mm_group_runs(L->exp_up->type, tab.wu, f->moe_sc.h_rcnt, tab.rcnt, e_n, ffe, D, f->xe16, tab.rx,
                               f->eg_u_rd, tab.ry, ffe, f->st) &&
                 ops_swiglu_x16_rows(f->eg_g_rd, f->eg_u_rd, ffe, INFINITY, tab.wsel, tab.rhidx, rt.slots, f->xe16,
                                     f->overflow, f->st))) &&
         mm_group_runs(L->exp_down->type, tab.wd, f->moe_sc.h_rcnt, tab.rcnt, e_n, D, ffe, f->xe16, tab.rxd, f->eg_y,
                       tab.ryd, D, f->st);
}

static bool w4a4_routed_experts(Mc5Forward *f, int l, uint32_t n, const int32_t **sidx, bool fused_router)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t D = (uint32_t)g->n_embd, ffe = (uint32_t)g->ff_exp;
  const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
  const uint32_t max_ent = w4a4_route_max_entries(nk, E, chunk);
  const void *const *tab = f->exp_tab + (uint64_t)(l - g->n_dense) * 3 * E;
  const W4a4Act x_act = {f->w4_q, f->w4_sx, D, n};
  const W4a4Act h_act = {f->w4_hq, f->w4_hsx, ffe, nk};
  *sidx = f->sidx;
  const bool routed =
      fused_router
          ? w4a4_route_scored_quant(f->logit_r, mc5_fv(f, L->router_bias), n, K, E, g->expert_scale, OPS_SCORE_SIGMOID,
                                    chunk, tab, nk > W4A4_ROUTE_MAX_EXPERTS ? f->idx : NULL,
                                    nk > W4A4_ROUTE_MAX_EXPERTS ? f->wtok : NULL, f->gidx, f->sidx, f->wsel, f->cnt,
                                    f->xrow, (const void **)f->wptr, f->fault, NULL, f->xn, D, &x_act, f->st)
          : (w4a4_route(f->idx, f->wtok, n, K, E, chunk, tab, NULL, f->gidx, f->sidx, f->wsel, NULL, NULL, f->cnt,
                        f->xrow, (const void **)f->wptr, f->fault, NULL, f->st) &&
             w4a4_quant_x(f->xn, D, n, D, &x_act, f->st));
  return routed &&
         w4a4_group_gate_up_swiglu((const void *const *)f->wptr, (const void *const *)f->wptr + max_ent, f->cnt,
                                   f->xrow, f->gidx, max_ent, chunk, ffe, D, &x_act, INFINITY, f->wsel, &h_act,
                                   f->st) &&
         w4a4_group((const void *const *)f->wptr + 2 * (uint64_t)max_ent, f->cnt, f->xrow, NULL, max_ent, chunk, D, ffe,
                    &h_act, f->eg_y, D, f->st);
}

bool mc5_moe(Mc5Forward *f, uint32_t n, int l, bool read, bool xq_prepared, const GgufTensor *next_w, float *next_xn,
             bool next_x16, float *tap_dst, uint32_t tap_stride, bool *post_done)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t sh = (uint32_t)(g->ff_exp * g->n_shexp);
  const int32_t *sidx = f->sidx;
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  bool ready = !f->probe && n <= f->x16_rows && mc5_ffn_x16(f, l);
  const bool sw_x16 = !f->probe && n <= f->x16_rows && mc5_mm_takes(f, L->sh_down, D, sh);
  const bool sh_w4 = f->int4 && !f->probe && mc5_is_w4a4(f, L->sh_gate) && mc5_is_w4a4(f, L->sh_up) &&
                     mc5_is_w4a4(f, L->sh_down);
  const bool sh_any_mm = mc5_mm_takes(f, L->sh_gate, sh, D) || mc5_mm_takes(f, L->sh_up, sh, D);
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const uint32_t shgt = mc5_type(f, L->sh_gate), shdt = mc5_type(f, L->sh_down);
  const bool fused_sh = !sh_w4 && ready && sw_x16 && shgt == mc5_type(f, L->sh_up) &&
                        !mc5_is_w4a4(f, L->sh_gate) && !mc5_is_w4a4(f, L->sh_up) &&
                        mm_swiglu_x16_ok(shgt, sh, D) && n16 * sh * 2u <= (uint64_t)f->max_tokens * sh * F;
  const bool ad_ffn = (f->ad.sites & OSMOS_ADAPTER_FFN) && osmos_adapter_gpu_active(&f->ad, OSMOS_SITE_FFN, l);
  const bool ad_shexp = !ad_ffn && (f->ad.sites & OSMOS_ADAPTER_FFN_SHEXP) &&
                        osmos_adapter_gpu_active(&f->ad, OSMOS_SITE_FFN, l);
  const bool fuse_post = !ad_ffn && D <= OPS_RMS_ADD_MAX_DIM && K <= OPS_MAX_TOPK;
  if (post_done)
    *post_done = fuse_post;
  /* on decode (no probe/part-profiling): run the shared expert on s2 beside the router and routed experts - same
     kernels, same read-only xn, disjoint buffers (x16/ga_sh/up_sh/act_sh/sh vs router F32 & q8 xq/xqd), bit-exact
     with st (including mixed-type shared experts via mc5_mat_pair_on) */
  const bool side = mc5_moe_side(f, n, read);
  const bool w4_fused_ok = f->w4a4_experts && !f->probe && E <= OPS_MAX_EXPERTS &&
                           E <= W4A4_ROUTE_SCORED_MAX_EXPERTS && K <= OPS_MAX_TOPK && K <= W4A4_ROUTE_MAX_K;
  if (side)
  {
    const bool fused_router = f->w4a4_experts ? w4_fused_ok : f->whole;
    bool sh_ready = ready;
    const W4a4Act sh_in = {f->w4_sq, f->w4_ssx, D, n}, sh_mid = {f->w4_shq, f->w4_shsx, sh, n};
    const bool ok =
        hipEventRecord(f->e_sh_in, (hipStream_t)f->st) == hipSuccess &&
        hipStreamWaitEvent((hipStream_t)f->s2, f->e_sh_in, 0) == hipSuccess &&
        (sh_w4 ? (w4a4_quant_x(f->xn, D, n, D, &sh_in, f->s2) &&
                  w4a4_gate_up_swiglu(mc5_dev(f, L->sh_gate), mc5_dev(f, L->sh_up), sh, D, &sh_in, n, &sh_mid, f->s2) &&
                  w4a4_mat(mc5_dev(f, L->sh_down), D, sh, &sh_mid, n, f->sh, D, f->s2))
         : fused_sh
             ? (mm_tokens_swiglu_x16(shgt, mc5_dev(f, L->sh_gate), mc5_dev(f, L->sh_up), sh, D, f->x16, n, INFINITY,
                                     f->ga_sh, f->overflow, f->s2) &&
                mm_tokens_x16(shdt, mc5_dev(f, L->sh_down), D, f->sh, D, NULL, 0, NULL, 0, sh, f->ga_sh, n, f->s2))
             : ((sh_any_mm || mc5_is_w4a4(f, L->sh_gate) || mc5_is_w4a4(f, L->sh_up)
                     ? mc5_mat_pair_on(f, L->sh_gate, sh, f->ga_sh, L->sh_up, sh, f->up_sh, f->xn, D, n, &sh_ready,
                                       f->s2)
                     : mc5_joint_on(&f->j_ffn[l], D, f->xn, n, (float *const[]){f->ga_sh, f->up_sh}, f->s2)) &&
                (sw_x16 ? ops_swiglu_x16(f->ga_sh, f->up_sh, sh, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->s2)
                        : ops_swiglu(f->ga_sh, f->up_sh, sh, INFINITY, NULL, n, f->act_sh, f->s2)) &&
                (sw_x16
                     ? mm_tokens_x16(shdt, mc5_dev(f, L->sh_down), D, f->sh, D, NULL, 0, NULL, 0, sh, f->x16, n, f->s2)
                 : mc5_is_w4a4(f, L->sh_down)
                     ? mc5_mat_ready_on(f, L->sh_down, D, sh, f->act_sh, n, f->sh, false, f->s2)
                     : mv_strided(shdt, mc5_dev(f, L->sh_down), D, sh, f->act_sh, sh, n, f->sh, D, f->s2)))) &&
        (!ad_shexp || osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->sh, n, D, f->s2)) &&
        hipEventRecord(f->e_sh_out, (hipStream_t)f->s2) == hipSuccess &&
        mv_strided(L->router->type, mc5_dev(f, L->router), E, D, f->xn, D, n, f->logit_r, E, f->st) &&
        (fused_router || ops_router_scored(f->logit_r, mc5_fv(f, L->router_bias), E, K, g->expert_scale,
                                           OPS_SCORE_SIGMOID, n, f->idx, f->wtok, f->st)) &&
        (f->w4a4_experts ? w4a4_routed_experts(f, l, n, &sidx, fused_router)
                         : decode_experts(f, l, n, &sidx, fused_router, xq_prepared)) &&
        hipStreamWaitEvent((hipStream_t)f->st, f->e_sh_out, 0) == hipSuccess &&
        (fuse_post ? ops_gather_sum_add_rms_x16(f->h, f->eg_y, sidx, K, n, D, f->sh,
                                                next_w ? mc5_fv(f, next_w) : NULL, g->rms_eps, next_xn,
                                                next_x16 ? f->x16 : NULL, next_x16 ? f->overflow : NULL, tap_dst,
                                                tap_stride, f->st)
                   : ops_gather_sum_add(f->y, f->eg_y, sidx, K, n, D, f->sh, f->st));
    return ok;
  }
  /* the router F32 on the matvec in both maths (its sigmoid's picks: f16's rounding would move near-ties) */
  const W4a4Act sh_in = {f->w4_q, f->w4_sx, D, n}, sh_mid = {f->w4_hq, f->w4_hsx, sh, n};
  return mc5_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         mv_strided(L->router->type, mc5_dev(f, L->router), E, D, f->xn, D, n, f->logit_r, E, f->st) &&
         (w4_fused_ok || ops_router_scored(f->logit_r, mc5_fv(f, L->router_bias), E, K, g->expert_scale,
                                           OPS_SCORE_SIGMOID, n, f->idx, f->wtok, f->st)) &&
         mc5_part(f, 5, &t) &&
         (f->w4a4_experts ? w4a4_routed_experts(f, l, n, &sidx, w4_fused_ok)
          : read          ? read_experts(f, l, n, ready, &sidx)
                          : decode_experts(f, l, n, &sidx, false, xq_prepared)) &&
         mc5_part(f, 6, &t) &&
         (sh_w4 ? ((f->w4a4_experts || w4a4_quant_x(f->xn, D, n, D, &sh_in, f->st)) &&
                   w4a4_gate_up_swiglu(mc5_dev(f, L->sh_gate), mc5_dev(f, L->sh_up), sh, D, &sh_in, n, &sh_mid, f->st) &&
                   w4a4_mat(mc5_dev(f, L->sh_down), D, sh, &sh_mid, n, f->sh, D, f->st))
          : fused_sh
              ? (mm_tokens_swiglu_x16(shgt, mc5_dev(f, L->sh_gate), mc5_dev(f, L->sh_up), sh, D, f->x16, n, INFINITY,
                                      f->ga_sh, f->overflow, f->st) &&
                 mm_tokens_x16(shdt, mc5_dev(f, L->sh_down), D, f->sh, D, NULL, 0, NULL, 0, sh, f->ga_sh, n, f->st))
              : (mc5_mat_pair(f, L->sh_gate, sh, f->ga_sh, L->sh_up, sh, f->up_sh, f->xn, D, n, &ready) &&
                 (sw_x16 ? ops_swiglu_x16(f->ga_sh, f->up_sh, sh, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->st)
                         : ops_swiglu(f->ga_sh, f->up_sh, sh, INFINITY, NULL, n, f->act_sh, f->st)) &&
                 mc5_seen(f, "sh_down_x", l, f->act_sh, (uint64_t)n * sh, false) &&
                 mc5_mat_ready(f, L->sh_down, D, sh, f->act_sh, n, f->sh, sw_x16))) &&
         (!ad_shexp || osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, f->sh, n, D, f->st)) &&
         mc5_part(f, 8, &t) &&
         (fuse_post ? ops_gather_sum_add_rms_x16(f->h, f->eg_y, sidx, K, n, D, f->sh,
                                                 next_w ? mc5_fv(f, next_w) : NULL, g->rms_eps, next_xn,
                                                 next_x16 ? f->x16 : NULL, next_x16 ? f->overflow : NULL, tap_dst,
                                                 tap_stride, f->st)
                    : ops_gather_sum_add(f->y, f->eg_y, sidx, K, n, D, f->sh, f->st)) &&
         mc5_part(f, 7, &t);
}
