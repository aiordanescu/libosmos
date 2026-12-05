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
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/moe_route.h"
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

/* each run's expert in memory, its parts' addresses into f->h_ex[run]: whole - the table's host copy; else the
   membrane's (the layer visited, a decode's picks scored, each held, then waited for) */
static bool in_memory(Mc5Forward *f, int l, const MoeRoute *rt, uint32_t picks)
{
  const uint32_t E = (uint32_t)f->w->geo.n_experts, ml = (uint32_t)(l - f->w->geo.n_dense);
  if (f->whole)
  {
    for (uint32_t j = 0; j < rt->runs; j++)
      for (int k = 0; k < 3; k++)
        f->h_ex[j][k] = f->h_tab[((uint64_t)ml * 3 + (uint64_t)k) * E + rt->expert[j]];
    return true;
  }
  char merr[OSMOS_ERR] = "";
  Membrane *m = f->ex.mem;
  if (!membrane_visit(m, ml, picks >= E, merr))
    return false;
  for (uint32_t j = 0; picks < E && j < rt->runs; j++)
    for (uint32_t q = 0; q < rt->count[j]; q++)
      membrane_score(m, ml * E + rt->expert[j]);
  for (uint32_t j = 0; j < rt->runs; j++)
    if (!membrane_hold(m, ml * E + rt->expert[j], merr))
      return false;
  for (uint32_t j = 0; j < rt->runs; j++)
    if (!membrane_wait(m, ml * E + rt->expert[j], f->h_ex[j], merr))
      return false;
  return true;
}

/* the picks and weights to the host, grouped by expert (moe_route) */
static bool picks_host(Mc5Forward *f, uint32_t nk, uint32_t K, MoeRoute *rt)
{
  const uint32_t E = (uint32_t)f->w->geo.n_experts;
  if (hipMemcpyAsync(f->pin_idx, f->idx, (size_t)nk * 4, hipMemcpyDeviceToHost, (hipStream_t)f->st) != hipSuccess ||
      hipMemcpyAsync(f->pin_w, f->wtok, (size_t)nk * F, hipMemcpyDeviceToHost, (hipStream_t)f->st) != hipSuccess ||
      !gpu_stream_wait(f->wait_ev, f->st, true))
    return false;
  for (uint32_t m = 0; m < nk; m++) /* a pick twice in a token's: the router's fault */
    for (uint32_t s = m - m % K; s < m; s++)
      if (f->pin_idx[s] == f->pin_idx[m])
        return false;
  *rt = (MoeRoute){f->h_by, (uint32_t *)f->h_sidx, f->h_run, f->h_run + E, f->h_run + 2 * E, f->h_run + 3 * E,
                   f->h_rgidx, f->h_rhidx, f->h_estart, 0, 0};
  return moe_route(f->pin_idx, nk, K, E, MM_TILE, rt);
}

/* a decode's routed experts: the tables (route_tok's on the GPU, whole; else the host's over the membrane), then the
   int8 experts or the matvecs - into eg_y by slot */
static bool decode_experts(Mc5Forward *f, int l, uint32_t n, const int32_t **sidx)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t D = (uint32_t)g->n_embd, ffe = (uint32_t)g->ff_exp;
  const bool use_q8 = f->q8 && q8_enabled() && q8_takes(L->exp_gate->type) && q8_takes(L->exp_up->type) &&
                      q8_takes(L->exp_down->type);
  const uint32_t chunk = use_q8 ? q8_decode_chunk(n) : (n < MV_MAX_TOKENS ? n : MV_MAX_TOKENS);
  const void **wg = (const void **)f->wptr, **wu = wg + nk, **wd = wg + 2 * nk;
  int32_t *gidx = f->gidx, *cnt = f->cnt, *xrow = f->xrow; /* the tables (the membrane's: carved, the staging's) */
  float *wsel = f->wsel;
  uint32_t ne = nk;
  *sidx = f->sidx;
  if (f->whole)
  {
    const void *const *tab = f->exp_tab + (uint64_t)(l - g->n_dense) * 3 * E;
    if (!route_tok(f->idx, f->wtok, n, K, E, chunk, tab, f->gidx, f->sidx, f->wsel, f->cnt, f->xrow, wg, f->fault,
                   f->st))
      return false;
  }
  else
  {
    MoeRoute rt;
    if (!picks_host(f, nk, K, &rt) || !in_memory(f, l, &rt, nk))
      return false;
    ne = moe_q8_entries(&rt, chunk, NULL, false, f->h_ent);
    MoeStage st = {f->moe_build, f->moe_dev, 0, f->moe_cap};
    int32_t *h_gidx = moe_stage_carve(&st, (uint64_t)nk * 4, (void **)&gidx);
    int32_t *h_si = moe_stage_carve(&st, (uint64_t)nk * 4, (void **)sidx);
    float *h_wsel = moe_stage_carve(&st, (uint64_t)nk * F, (void **)&wsel);
    int32_t *h_cnt = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&cnt);
    int32_t *h_xrow = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&xrow);
    const void **hg = moe_stage_carve(&st, (uint64_t)ne * sizeof(void *), (void **)&wg);
    const void **hu = moe_stage_carve(&st, (uint64_t)ne * sizeof(void *), (void **)&wu);
    const void **hd = moe_stage_carve(&st, (uint64_t)ne * sizeof(void *), (void **)&wd);
    if (!h_gidx || !h_si || !h_wsel || !h_cnt || !h_xrow || !hg || !hu || !hd)
      return false;
    memcpy(h_si, f->h_sidx, (size_t)nk * 4);
    for (uint32_t q = 0; q < nk; q++)
      h_gidx[q] = (int32_t)(rt.by[q] / K), h_wsel[q] = f->pin_w[rt.by[q]];
    for (uint32_t m = 0; m < ne; m++)
    {
      const MoeEntry *en = &f->h_ent[m];
      f->h_rcnt[m] = h_cnt[m] = (int32_t)en->cnt, h_xrow[m] = (int32_t)(rt.start[en->run] + en->off);
      hg[m] = f->h_ex[en->run][0], hu[m] = f->h_ex[en->run][1], hd[m] = f->h_ex[en->run][2];
    }
    memcpy(f->moe_pin, f->moe_build, st.used);
    if (hipMemcpyAsync(f->moe_dev, f->moe_pin, st.used, hipMemcpyHostToDevice, (hipStream_t)f->st) != hipSuccess)
      return false;
  }
  if (use_q8)
  {
    const Q8Experts e = {.gate_type = L->exp_gate->type, .up_type = L->exp_up->type, .down_type = L->exp_down->type,
                         .wg = wg, .wu = wu, .wd = wd, .cnt = cnt, .xrow = xrow, .xin = gidx, .n = ne,
                         .max_cnt = chunk, .max_entries = f->whole ? route_tok_max_entries(nk, E, chunk) : 0,
                         .by_count = f->whole, .h_cnt = f->whole ? NULL : f->h_rcnt, .d = D,
                         .ff = ffe, .x = f->xn, .x_rows = n, .xq = f->xq, .xqd = f->xqd, .scale = wsel,
                         .lim = INFINITY, .ga = f->eg_g, .up = f->eg_u, .h = f->eg_h, .h_rows = nk, .hq = f->hq,
                         .hqd = f->hqd, .y = f->eg_y};
    return q8_experts(&e, f->st);
  }
  return ops_gather_rows(f->xg, f->xn, gidx, nk, D, f->st) &&
         mv_group_tok(L->exp_gate->type, wg, cnt, xrow, ne, chunk, ffe, D, f->xg, D, f->eg_g, ffe, f->st) &&
         mv_group_tok(L->exp_up->type, wu, cnt, xrow, ne, chunk, ffe, D, f->xg, D, f->eg_u, ffe, f->st) &&
         ops_swiglu(f->eg_g, f->eg_u, ffe, INFINITY, wsel, nk, f->eg_h, f->st) &&
         mv_group_tok(L->exp_down->type, wd, cnt, xrow, ne, chunk, D, ffe, f->eg_h, ffe, f->eg_y, D, f->st);
}

/* a read's routed experts on the matrix cores: every expert resident - mm_group's tables built on the GPU
   (q4x_expert_tiles), the SwiGLU fused into xe16; else the host's tables over the membrane */
static bool read_experts(Mc5Forward *f, int l, uint32_t n, const int32_t **sidx)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t D = (uint32_t)g->n_embd, ffe = (uint32_t)g->ff_exp;
  MoeStage st = {f->moe_build, f->moe_dev, 0, f->moe_cap};
  if (f->whole)
  {
    Q4xExpertBounds bd;
    q4x_expert_bounds(nk, E, &bd);
    Q4xExpertTiles et = {.where = f->sidx};
    const uint64_t ml = (uint64_t)(l - g->n_dense);
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
      et.tab[j] = f->exp_tab + (ml * 3 + (uint64_t)j) * E;
    if (!moe_stage_carve(&st, (uint64_t)bd.entries * 4, (void **)&et.cnt) ||
        !moe_stage_carve(&st, (uint64_t)bd.entries * 4, (void **)&et.xg) ||
        !moe_stage_carve(&st, (uint64_t)bd.entries * 4, (void **)&et.yg) ||
        !moe_stage_carve(&st, (uint64_t)bd.entries * 4, (void **)&et.xd) ||
        !moe_stage_carve(&st, (uint64_t)bd.entries * 4, (void **)&et.yd) ||
        !moe_stage_carve(&st, (uint64_t)bd.entries * sizeof(void *), (void **)&et.ptr[0]) ||
        !moe_stage_carve(&st, (uint64_t)bd.entries * sizeof(void *), (void **)&et.ptr[1]) ||
        !moe_stage_carve(&st, (uint64_t)bd.entries * sizeof(void *), (void **)&et.ptr[2]) ||
        !moe_stage_carve(&st, (uint64_t)bd.slots * 4, (void **)&et.gidx) ||
        !moe_stage_carve(&st, (uint64_t)bd.slots * 4, (void **)&et.hidx) ||
        !moe_stage_carve(&st, (uint64_t)3 * E * 4, (void **)&et.off))
      return false;
    *sidx = f->sidx;
    return q4x_expert_tiles(f->idx, nk, K, E, D, ffe, &et, f->st) &&
           hy4_scatter_f32(f->wsel, f->wtok, f->sidx, nk, f->st) &&
           mm_x16_rows(f->xn, D, et.gidx, bd.slots, D, f->xe16, f->overflow, f->st) &&
           mm_group_tile_runs(L->exp_gate->type, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, ffe, D,
                              f->xe16, et.xg, f->eg_g, et.yg, f->st) &&
           mm_group_tile_runs(L->exp_up->type, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, ffe, D,
                              f->xe16, et.xg, f->eg_u, et.yg, f->st) &&
           ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, INFINITY, f->wsel, et.hidx, bd.slots, f->xe16, f->overflow,
                               f->st) &&
           mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, D, ffe,
                              f->xe16, et.xd, f->eg_y, et.yd, f->st);
  }
  MoeRoute rt;
  uint32_t e_n = 0;
  if (!picks_host(f, nk, K, &rt) || !moe_entries(&rt, MM_MAX_TOKENS, f->h_ent, f->rkey, &e_n) ||
      !in_memory(f, l, &rt, nk))
    return false;
  const void **wg, **wu, **wd;
  int32_t *rcnt, *rgidx, *rhidx;
  uint32_t *rx, *ry, *rxd, *ryd;
  float *wsel = f->wsel; /* (carved: the staging's) */
  int32_t *si = moe_stage_carve(&st, (uint64_t)nk * 4, (void **)sidx);
  float *h_wsel = moe_stage_carve(&st, (uint64_t)nk * F, (void **)&wsel);
  const void **hg = moe_stage_carve(&st, (uint64_t)e_n * sizeof(void *), (void **)&wg);
  const void **hu = moe_stage_carve(&st, (uint64_t)e_n * sizeof(void *), (void **)&wu);
  const void **hd = moe_stage_carve(&st, (uint64_t)e_n * sizeof(void *), (void **)&wd);
  int32_t *hc = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&rcnt);
  uint32_t *hx = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&rx);
  uint32_t *hy = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&ry);
  uint32_t *hxd = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&rxd);
  uint32_t *hyd = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&ryd);
  int32_t *hgi = moe_stage_carve(&st, (uint64_t)rt.slots * 4, (void **)&rgidx);
  int32_t *hhi = moe_stage_carve(&st, (uint64_t)rt.slots * 4, (void **)&rhidx);
  if (!si || !h_wsel || !hg || !hu || !hd || !hc || !hx || !hy || !hxd || !hyd || !hgi || !hhi)
    return false;
  memcpy(si, f->h_sidx, (size_t)nk * 4);
  for (uint32_t q = 0; q < nk; q++)
    h_wsel[q] = f->pin_w[rt.by[q]];
  for (uint32_t k = 0; k < e_n; k++)
  {
    const MoeEntry *en = &f->h_ent[k];
    const uint32_t slot = rt.slot0[en->run] + en->off, row = rt.start[en->run] + en->off;
    hg[k] = f->h_ex[en->run][0], hu[k] = f->h_ex[en->run][1], hd[k] = f->h_ex[en->run][2];
    f->h_rcnt[k] = hc[k] = (int32_t)en->cnt;
    hx[k] = slot * D, hy[k] = row * ffe, hxd[k] = slot * ffe, hyd[k] = row * D;
  }
  memcpy(hgi, f->h_rgidx, (size_t)rt.slots * 4);
  memcpy(hhi, f->h_rhidx, (size_t)rt.slots * 4);
  memcpy(f->moe_pin, f->moe_build, st.used);
  return hipMemcpyAsync(f->moe_dev, f->moe_pin, st.used, hipMemcpyHostToDevice, (hipStream_t)f->st) == hipSuccess &&
         mm_x16_rows(f->xn, D, rgidx, rt.slots, D, f->xe16, f->overflow, f->st) &&
         mm_group_runs(L->exp_gate->type, wg, f->h_rcnt, rcnt, e_n, ffe, D, f->xe16, rx, f->eg_g, ry, ffe, f->st) &&
         mm_group_runs(L->exp_up->type, wu, f->h_rcnt, rcnt, e_n, ffe, D, f->xe16, rx, f->eg_u, ry, ffe, f->st) &&
         ops_swiglu_x16_rows(f->eg_g, f->eg_u, ffe, INFINITY, wsel, rhidx, rt.slots, f->xe16, f->overflow, f->st) &&
         mm_group_runs(L->exp_down->type, wd, f->h_rcnt, rcnt, e_n, D, ffe, f->xe16, rxd, f->eg_y, ryd, D, f->st);
}

bool mc5_moe(Mc5Forward *f, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t sh = (uint32_t)(g->ff_exp * g->n_shexp);
  const int32_t *sidx = f->sidx;
  double t = f->pf.on > 1 ? mc5_now() : 0;
  bool ready = read && n <= MM_MAX_TOKENS;
  const bool sw_x16 = read && n <= MM_MAX_TOKENS && mm_known(L->sh_down->type) && mm_fits(L->sh_down->type, D, sh);
  /* on decode (no probe/part-profiling): run the shared expert on s2 beside the router and routed experts - same
     kernels, same read-only xn, disjoint buffers (ga/up/act/sh), so 0-ULP identical bits */
  const bool side = !read && !f->probe && f->pf.on < 2;
  if (side)
  {
    const bool ok =
        hipEventRecord(f->e_sh_in, (hipStream_t)f->st) == hipSuccess &&
        hipStreamWaitEvent((hipStream_t)f->s2, f->e_sh_in, 0) == hipSuccess &&
        mc5_joint_on(&f->j_ffn[l], D, f->xn, n, (float *const[]){f->ga, f->up}, f->s2) &&
        ops_swiglu(f->ga, f->up, sh, INFINITY, NULL, n, f->act, f->s2) &&
        mv_strided(L->sh_down->type, mc5_dev(f, L->sh_down), D, sh, f->act, sh, n, f->sh, D, f->s2) &&
        hipEventRecord(f->e_sh_out, (hipStream_t)f->s2) == hipSuccess &&
        mc5_mat(f, L->router, E, D, f->xn, n, f->logit_r, false) &&
        ops_router_scored(f->logit_r, mc5_fv(f, L->router_bias), E, K, g->expert_scale, OPS_SCORE_SIGMOID, n, f->idx,
                          f->wtok, f->st) &&
        decode_experts(f, l, n, &sidx) &&
        hipStreamWaitEvent((hipStream_t)f->st, f->e_sh_out, 0) == hipSuccess &&
        ops_gather_sum_add(f->y, f->eg_y, sidx, K, n, D, f->sh, f->st);
    return ok;
  }
  /* the router F32 on the matvec in both maths (its sigmoid's picks: f16's rounding would move near-ties) */
  return mc5_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         mc5_mat(f, L->router, E, D, f->xn, n, f->logit_r, false) &&
         ops_router_scored(f->logit_r, mc5_fv(f, L->router_bias), E, K, g->expert_scale, OPS_SCORE_SIGMOID, n, f->idx,
                           f->wtok, f->st) && mc5_part(f, 5, &t) &&
         (read ? read_experts(f, l, n, &sidx) : decode_experts(f, l, n, &sidx)) && mc5_part(f, 6, &t) &&
         (read ? mc5_mat_pair(f, L->sh_gate, sh, f->ga, L->sh_up, sh, f->up, f->xn, D, n, read, &ready)
               : mc5_joint(f, &f->j_ffn[l], D, f->xn, n, (float *const[]){f->ga, f->up})) &&
         (sw_x16 ? ops_swiglu_x16(f->ga, f->up, sh, INFINITY, NULL, n, f->probe ? f->act : NULL, f->x16, f->overflow,
                                  f->st)
                 : ops_swiglu(f->ga, f->up, sh, INFINITY, NULL, n, f->act, f->st)) &&
         mc5_seen(f, "sh_down_x", l, f->act, (uint64_t)n * sh, false) &&
         mc5_mat_ready(f, L->sh_down, D, sh, f->act, n, f->sh, read, sw_x16) && mc5_part(f, 8, &t) &&
         ops_gather_sum_add(f->y, f->eg_y, sidx, K, n, D, f->sh, f->st) && mc5_part(f, 7, &t);
}
