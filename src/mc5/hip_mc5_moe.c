/* MiniCPM5's MoE (mc5_impl.h's mc5_moe): the router (sigmoid, the bias to choose, the chosen normalized x scale), the
   routed experts on the layer's normed input - each read once for the tokens that picked it, a decode's on the
   matvec or int8 (route_tok's tables when every expert is resident, else the host's over the membrane), a read's on
   the matrix cores (mm_group) - and the shared expert, summed into y. Hy4's MoE without its latent projections or
   clamp: a token's sums its own in either math, its picks' order and its sum's (slot order) its own */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/hy4_ops.h" /* hy4_scatter_f32: a scatter, any family's */
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/moe_route.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"
#include "mc5_impl.h"

uint64_t mc5_read_entries(uint64_t n, const Mc5Geometry *g)
{
  return n * (uint64_t)g->n_used + (uint64_t)g->n_experts; /* each expert's chunks: picks / MM_MAX_TOKENS + 1 */
}

uint64_t mc5_read_slots(uint64_t n, const Mc5Geometry *g)
{
  return n * (uint64_t)g->n_used + (uint64_t)g->n_experts * (MM_TILE - 1); /* each expert's padded to a tile */
}

static MoeHostScratch host_scratch(Mc5Forward *f)
{
  return (MoeHostScratch){f->pin_idx, f->h_sidx, f->h_rgidx, f->h_rhidx, f->h_rcnt, f->pin_w, f->h_by, f->h_run,
                          f->h_estart, f->rkey, f->h_ent, f->moe_build, f->moe_pin, f->moe_dev, f->moe_cap, f->h_ex};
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
static bool decode_experts(Mc5Forward *f, int l, uint32_t n, const int32_t **sidx, bool fused_router)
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
            ? route_tok_scored(f->logit_r, mc5_fv(f, L->router_bias), n, K, E, g->expert_scale, OPS_SCORE_SIGMOID,
                               chunk, tab, f->idx, f->wtok, f->gidx, f->sidx, f->wsel, f->cnt, f->xrow, dt.wg, f->fault,
                               f->st)
            : route_tok(f->idx, f->wtok, n, K, E, chunk, tab, f->gidx, f->sidx, f->wsel, f->cnt, f->xrow, dt.wg,
                        f->fault, f->st);
    if (!routed)
      return false;
  }
  else
  {
    MoeHostScratch sc = host_scratch(f);
    MoeRoute rt;
    if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt) ||
        !moe_stage_decode(f->ex.mem, f->whole, f->h_tab, (uint32_t)(l - g->n_dense), E, nk, K, chunk, &rt, &sc, f->st,
                          &dt))
      return false;
  }
  *sidx = dt.sidx;
  if (use_q8)
  {
    const bool fuse_h = L->exp_gate->type == QTYPE_Q8_0 && L->exp_up->type == QTYPE_Q8_0 && D < 4096;
    const Q8Experts e = {.gate_type = L->exp_gate->type, .up_type = L->exp_up->type, .down_type = L->exp_down->type,
                         .wg = dt.wg, .wu = dt.wu, .wd = dt.wd, .cnt = dt.cnt, .xrow = dt.xrow, .xin = dt.gidx,
                         .n = dt.ne, .max_cnt = chunk, .max_entries = f->whole ? route_tok_max_entries(nk, E, chunk) : 0,
                         .by_count = f->whole, .h_cnt = f->whole ? NULL : f->h_rcnt, .d = D, .ff = ffe, .x = NULL,
                         .x_rows = n, .xq = f->xq, .xqd = f->xqd, .scale = dt.wsel, .lim = INFINITY, .ga = f->eg_g,
                         .up = f->eg_u, .h = fuse_h ? NULL : f->eg_h, .h_rows = nk, .hq = f->hq, .hqd = f->hqd,
                         .y = f->eg_y};
    return q8_experts(&e, f->st);
  }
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
    MoeStage st = {f->moe_build, f->moe_dev, 0, f->moe_cap};
    Q4xExpertBounds bd;
    q4x_expert_bounds(nk, E, &bd);
    Q4xExpertTiles et = {.where = f->sidx};
    const uint64_t ml = (uint64_t)(l - g->n_dense);
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
      et.tab[j] = f->exp_tab + (ml * 3 + (uint64_t)j) * E;
    if (!moe_stage_carve_tiles(&st, &bd, E, &et))
      return false;
    *sidx = f->sidx;
    const bool fused_gu = x16_ready && L->exp_gate->type == L->exp_up->type &&
                          mm_group_swiglu_ok(L->exp_gate->type, ffe, D);
    return q4x_expert_tiles(f->idx, nk, K, E, D, ffe, &et, f->st) &&
           hy4_scatter_f32(f->wsel, f->wtok, f->sidx, nk, f->st) &&
           (fused_gu ? mm_group_tile_runs_swiglu(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count,
                                                 Q4X_TILE_RUNS, nk, ffe, D, f->x16, et.xg, et.gidx, f->wsel, et.yg,
                                                 INFINITY, f->xe16, f->overflow, f->st)
                     : (mm_x16_rows(f->xn, D, et.gidx, bd.slots, D, f->xe16, f->overflow, f->st) &&
                        mm_group_tile_runs(L->exp_gate->type, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk,
                                           ffe, D, f->xe16, et.xg, f->eg_g, et.yg, f->st) &&
                        mm_group_tile_runs(L->exp_up->type, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk,
                                           ffe, D, f->xe16, et.xg, f->eg_u, et.yg, f->st) &&
                        ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, INFINITY, f->wsel, et.hidx, bd.slots, f->xe16,
                                            f->overflow, f->st))) &&
           mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, D, ffe,
                              f->xe16, et.xd, f->eg_y, et.yd, f->st);
  }
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  MoeReadTab tab = {0};
  uint32_t e_n = 0;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt) ||
      !moe_stage_read(f->ex.mem, f->whole, f->h_tab, (uint32_t)(l - g->n_dense), E, nk, D, ffe, &rt, &sc, f->st, &e_n,
                      &tab))
    return false;
  *sidx = tab.sidx;
  return mm_x16_rows(f->xn, D, tab.rgidx, rt.slots, D, f->xe16, f->overflow, f->st) &&
         mm_group_runs(L->exp_gate->type, tab.wg, f->h_rcnt, tab.rcnt, e_n, ffe, D, f->xe16, tab.rx, f->eg_g, tab.ry,
                       ffe, f->st) &&
         mm_group_runs(L->exp_up->type, tab.wu, f->h_rcnt, tab.rcnt, e_n, ffe, D, f->xe16, tab.rx, f->eg_u, tab.ry,
                       ffe, f->st) &&
         ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, INFINITY, tab.wsel, tab.rhidx, rt.slots, f->xe16, f->overflow,
                             f->st) &&
         mm_group_runs(L->exp_down->type, tab.wd, f->h_rcnt, tab.rcnt, e_n, D, ffe, f->xe16, tab.rxd, f->eg_y, tab.ryd,
                       D, f->st);
}

bool mc5_moe(Mc5Forward *f, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t sh = (uint32_t)(g->ff_exp * g->n_shexp);
  const int32_t *sidx = f->sidx;
  double t = f->pf.on > 1 ? mc5_now() : 0;
  bool ready = read && n <= f->x16_rows && mc5_ffn_x16(f, l);
  const bool sw_x16 = n <= f->x16_rows && mm_known(L->sh_down->type) && mm_fits(L->sh_down->type, D, sh);
  const bool sh_mm = L->sh_gate->type == L->sh_up->type && mm_known(L->sh_gate->type) &&
                     mm_fits(L->sh_gate->type, sh, D) && mm_fits(L->sh_up->type, sh, D);
  /* on decode (no probe/part-profiling): run the shared expert on s2 beside the router and routed experts - same
     kernels, same read-only xn, disjoint buffers (x16/ga/up/act/sh vs router F32 & q8 xq/xqd), bit-exact with st */
  const bool side = !read && !f->probe && f->pf.on < 2;
  if (side)
  {
    const bool fused_router = f->whole;
    const bool ok =
        hipEventRecord(f->e_sh_in, (hipStream_t)f->st) == hipSuccess &&
        hipStreamWaitEvent((hipStream_t)f->s2, f->e_sh_in, 0) == hipSuccess &&
        (sh_mm ? mm_tokens(L->sh_gate->type, mc5_dev(f, L->sh_gate), sh, f->ga, sh, mc5_dev(f, L->sh_up), sh, f->up, sh,
                           D, f->xn, D, n, f->x16, f->overflow, false, f->s2)
               : mc5_joint_on(&f->j_ffn[l], D, f->xn, n, (float *const[]){f->ga, f->up}, f->s2)) &&
        (sw_x16 ? ops_swiglu_x16(f->ga, f->up, sh, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->s2)
                : ops_swiglu(f->ga, f->up, sh, INFINITY, NULL, n, f->act, f->s2)) &&
        (sw_x16 ? mm_tokens_x16(L->sh_down->type, mc5_dev(f, L->sh_down), D, f->sh, D, NULL, 0, NULL, 0, sh, f->x16, n,
                                f->s2)
                : mv_strided(L->sh_down->type, mc5_dev(f, L->sh_down), D, sh, f->act, sh, n, f->sh, D, f->s2)) &&
        hipEventRecord(f->e_sh_out, (hipStream_t)f->s2) == hipSuccess &&
        mv_strided(L->router->type, mc5_dev(f, L->router), E, D, f->xn, D, n, f->logit_r, E, f->st) &&
        (fused_router || ops_router_scored(f->logit_r, mc5_fv(f, L->router_bias), E, K, g->expert_scale,
                                           OPS_SCORE_SIGMOID, n, f->idx, f->wtok, f->st)) &&
        decode_experts(f, l, n, &sidx, fused_router) &&
        hipStreamWaitEvent((hipStream_t)f->st, f->e_sh_out, 0) == hipSuccess &&
        ops_gather_sum_add(f->y, f->eg_y, sidx, K, n, D, f->sh, f->st);
    return ok;
  }
  /* the router F32 on the matvec in both maths (its sigmoid's picks: f16's rounding would move near-ties) */
  return mc5_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         mv_strided(L->router->type, mc5_dev(f, L->router), E, D, f->xn, D, n, f->logit_r, E, f->st) &&
         ops_router_scored(f->logit_r, mc5_fv(f, L->router_bias), E, K, g->expert_scale, OPS_SCORE_SIGMOID, n, f->idx,
                           f->wtok, f->st) && mc5_part(f, 5, &t) &&
         (read ? read_experts(f, l, n, ready, &sidx) : decode_experts(f, l, n, &sidx, false)) && mc5_part(f, 6, &t) &&
         mc5_mat_pair(f, L->sh_gate, sh, f->ga, L->sh_up, sh, f->up, f->xn, D, n, read, &ready) &&
         (sw_x16 ? ops_swiglu_x16(f->ga, f->up, sh, INFINITY, NULL, n, f->probe ? f->act : NULL, f->x16, f->overflow,
                                  f->st)
                 : ops_swiglu(f->ga, f->up, sh, INFINITY, NULL, n, f->act, f->st)) &&
         mc5_seen(f, "sh_down_x", l, f->act, (uint64_t)n * sh, false) &&
         mc5_mat_ready(f, L->sh_down, D, sh, f->act, n, f->sh, read, sw_x16) && mc5_part(f, 8, &t) &&
         ops_gather_sum_add(f->y, f->eg_y, sidx, K, n, D, f->sh, f->st) && mc5_part(f, 7, &t);
}
