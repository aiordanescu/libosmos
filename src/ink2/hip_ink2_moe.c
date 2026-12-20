/* Inkling-2 MoE routing, whole-resident GPU dispatch, and streamed membrane dispatch (ink2_impl.h) */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/run/gpu.h"

static bool use_q8_layer(const Ink2Forward *f, int l, uint32_t n, uint32_t P)
{
  const Ink2Geometry *g = &f->w->geo;
  return f->step_q8 && f->q8_ok[l] && n && n <= f->max_tokens && P <= MV_MAX_GROUP &&
         (!f->whole || ((uint32_t)g->n_experts <= ROUTE_MAX_EXPERTS && (uint32_t)g->n_used <= ROUTE_MAX_K));
}

static bool moe_whole(Ink2Forward *f, int l, uint32_t n, char *err)
{
  const Ink2Geometry *g = &f->w->geo;
  const Ink2Layer *L = &f->w->layer[l];
  const Ink2Dev *d = &f->L[l];
  const uint32_t C = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used,
                 F = (uint32_t)g->ff_exp, P = n * K;
  Q4xExpertBounds bd;
  q4x_expert_bounds(P, E, &bd);
  Q4xExpertTiles et = {.cnt = f->t_cnt,
                       .gidx = f->t_gidx,
                       .hidx = f->t_hidx,
                       .xg = f->t_xg,
                       .yg = f->t_yg,
                       .xd = f->t_xd,
                       .yd = f->t_yd,
                       .where = f->t_where,
                       .off = f->t_off,
                       .fault = f->overflow};
  for (int i = 0; i < 3; i++)
    et.ptr[i] = f->t_ptr + (uint64_t)i * f->t_entries,
    et.tab[i] = f->exp_tab + ((uint64_t)l * 3 + (uint64_t)i) * E;
  const GgufTensor *t[3] = {L->exp_gate, L->exp_up, L->exp_down};
  const uint32_t rows[3] = {F, F, C}, cols[3] = {C, C, F};
  float *const y[3] = {f->eg, f->eu, f->ed};
  const uint32_t *xo[3] = {f->t_xg, f->t_xg, f->t_xd}, *yo[3] = {f->t_yg, f->t_yg, f->t_yd};
  float *pw = (float *)(f->pick + P);
  const float *scales = f->scale_tab + (uint64_t)l * 3 * E;
  uint32_t *picks = f->picks_d + (uint64_t)l * E;
  bool ok = ink2_mat2(f, L->router, d->router, f->logit, NULL, NULL, NULL, f->xn, n, f->router16);
  if (f->w4a4_experts)
  {
    const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
    const uint32_t max_ent = w4a4_route_max_entries(P, E, chunk);
    const W4a4Act x_act = {f->w4_q, f->w4_sx, C, f->max_tokens};
    const W4a4Act h_act = {f->w4_q, f->w4_sx, F, f->max_tokens * K};
    ok = ok &&
         ops_router_scored(f->logit, d->router_bias, E, K, g->route_scale, OPS_SCORE_SIGMOID, n, f->pick, pw, f->st) &&
         w4a4_route(f->pick, pw, n, K, E, chunk, et.tab[0], scales, f->w4_gidx, f->w4_sidx, f->t_sg, f->t_su, f->t_a,
                    f->w4_cnt, f->w4_xrow, f->w4_wptr, f->overflow, picks, f->st) &&
         w4a4_quant_x(f->xn, C, n, C, &x_act, f->st) &&
         w4a4_group(f->w4_wptr, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, F, C, &x_act, f->eg, F, f->st) &&
         w4a4_group(f->w4_wptr + max_ent, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, F, C, &x_act, f->w4_eu, F,
                    f->st) &&
         ink2_swiglu_rows(f->eg, f->w4_eu, f->t_sg, f->t_su, F, g->gate_softcap, g->up_softcap, P, f->eg, f->st) &&
         w4a4_quant_x(f->eg, F, P, F, &h_act, f->st) &&
         w4a4_group(f->w4_wptr + 2 * (uint64_t)max_ent, f->w4_cnt, f->w4_xrow, NULL, max_ent, chunk, C, F, &h_act,
                    f->ed, C, f->st);
    f->m_a = f->t_a, f->m_row = f->w4_sidx;
    return ok || osmos_fail(err, "a GPU call failed (the experts on int4, their tables on the GPU)");
  }
  if (use_q8_layer(f, l, n, P))
  {
    const uint32_t chunk = q8_decode_chunk(n);
    const bool fused_h = q8_experts_round_fused(t[0]->type, t[1]->type, C, F, Q8_ACT_INK2);
    const Q8Experts q8 = {.act = Q8_ACT_INK2,
                          .gate_type = t[0]->type,
                          .up_type = t[1]->type,
                          .down_type = t[2]->type,
                          .wg = f->q_wptr,
                          .wu = f->q_wptr + P,
                          .wd = f->q_wptr + 2 * (uint64_t)P,
                          .cnt = f->q_cnt,
                          .xrow = f->q_xrow,
                          .xin = f->q_gidx,
                          .n = P,
                          .max_cnt = chunk,
                          .max_entries = route_tok_max_entries(P, E, chunk),
                          .by_count = true,
                          .d = C,
                          .ff = F,
                          .x = NULL, /* rounded in parallel inside route_tok_scored_ink2 */
                          .x_rows = n,
                          .xq = f->q_x,
                          .xqd = f->q_xd,
                          .sg = f->t_sg,
                          .su = f->t_su,
                          .gcap = g->gate_softcap,
                          .ucap = g->up_softcap,
                          .h = fused_h ? NULL : f->eg,
                          .h_rows = P,
                          .hq = f->q_h,
                          .hqd = f->q_hd,
                          .y = f->ed};
    ok = ok &&
         route_tok_scored_ink2(f->logit, d->router_bias, n, K, E, g->route_scale, chunk, et.tab[0], scales,
                               P > ROUTE_MAX_EXPERTS ? f->pick : NULL, P > ROUTE_MAX_EXPERTS ? pw : NULL, f->q_gidx,
                               f->q_sidx, f->t_sg, f->t_su, f->t_a, f->q_cnt, f->q_xrow, f->q_wptr, f->overflow, picks,
                               f->xn, C, f->q_x, f->q_xd, f->st) &&
         q8_experts(&q8, f->st);
    f->m_a = f->t_a, f->m_row = f->q_sidx;
    return ok || osmos_fail(err, "a GPU call failed (the experts on int8, their tables on the GPU)");
  }
  if (ok && P <= INK2_MOE_PREP_PICKS && E <= INK2_MOE_PREP_EXPERTS && K <= OPS_MAX_TOPK)
    ok = ink2_moe_prep(f->logit, d->router_bias, E, K, g->route_scale, n, f->pick, pw, C, F, &et, scales, f->t_sg,
                       f->t_su, f->t_a, picks, f->st);
  else
    ok = ok &&
         ops_router_scored(f->logit, d->router_bias, E, K, g->route_scale, OPS_SCORE_SIGMOID, n, f->pick, pw, f->st) &&
         q4x_expert_tiles(f->pick, P, K, E, C, F, &et, f->st) &&
         ink2_moe_scales(f->pick, pw, f->t_where, scales, E, P, f->t_sg, f->t_su, f->t_a, picks, f->st);
  /* Fuse gate+up+SwiGLU above MM_BATCH_TOKENS where eg/eu spill L2; small-batch FP16 decode prefers full-occupancy mm_group */
  const bool fused_swiglu =
      n > MM_BATCH_TOKENS && t[0]->type == t[1]->type && mm_group_swiglu_ink2_ok(t[0]->type, F, C) && n <= f->x16_rows;
  const bool reuse_x16 = n == 1 && f->router16;
  if (fused_swiglu)
  {
    if (!f->router16)
      ok = ok && mm_x16_whole(f->xn, C, n, C, f->x16, f->overflow, f->st);
    ok = ok &&
         mm_group_tile_runs_swiglu_ink2(t[0]->type, et.ptr[0], et.ptr[1], f->t_cnt, bd.first, bd.count, Q4X_TILE_RUNS,
                                        n, F, C, f->x16, f->t_xg, f->t_gidx, f->t_sg, f->t_su, f->t_yg, g->gate_softcap,
                                        g->up_softcap, f->xe16, f->overflow, f->st) &&
         mm_group_tile_runs(t[2]->type, et.ptr[2], f->t_cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, C, F, f->xe16,
                            f->t_xd, f->ed, f->t_yd, f->st);
  }
  else
  {
    if (!reuse_x16)
      ok = ok && mm_x16_rows(f->xn, C, f->t_gidx, bd.slots, C, f->xe16, f->overflow, f->st);
    const void *xin = reuse_x16 ? f->x16 : f->xe16;
    const uint32_t *xoff = reuse_x16 ? NULL : f->t_xg;
    if (t[0]->type == t[1]->type)
      ok = ok && mm_group_tile_runs_pair(t[0]->type, et.ptr[0], et.ptr[1], f->t_cnt, bd.first, bd.count, Q4X_TILE_RUNS,
                                         n, F, C, xin, xoff, f->eg, f->eu, f->t_yg, f->st);
    else
      ok = ok &&
           mm_group_tile_runs(t[0]->type, et.ptr[0], f->t_cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, F, C, xin, xoff,
                              f->eg, f->t_yg, f->st) &&
           mm_group_tile_runs(t[1]->type, et.ptr[1], f->t_cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, F, C, xin, xoff,
                              f->eu, f->t_yg, f->st);
    ok = ok &&
         ink2_swiglu_x16(f->eg, f->eu, f->t_sg, f->t_su, F, g->gate_softcap, g->up_softcap, f->t_hidx, bd.slots,
                         f->xe16, f->overflow, f->st) &&
         mm_group_tile_runs(t[2]->type, et.ptr[2], f->t_cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, rows[2], cols[2],
                            f->xe16, xo[2], y[2], yo[2], f->st);
  }
  f->m_a = f->t_a, f->m_row = f->t_where;
  return ok || osmos_fail(err, "a GPU call failed (the experts, their tables on the GPU)");
}

void ink2_forward_reading(Ink2Forward *f, bool on)
{
  if (f)
    f->reading = on;
}

bool ink2_forward_int8(const Ink2Forward *f) { return f && f->q8_any && q8_enabled(); }

static bool moe_q8(Ink2Forward *f, int l, uint32_t n, const MoeRoute *rt, const float *hw, uint8_t *cb,
                   uint64_t cb_cap, char *err)
{
  const Ink2Geometry *g = &f->w->geo;
  const Ink2Layer *L = &f->w->layer[l];
  const Ink2Dev *d = &f->L[l];
  const uint32_t C = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used,
                 F = (uint32_t)g->ff_exp, P = n * K, R = rt->runs;
  const uint32_t chunk = q8_decode_chunk(n);
  const uint32_t NE = moe_q8_entries(rt, chunk, NULL, false, f->m_ent);
  MoeStage st = {cb, (uint8_t *)f->m_dev, 0, cb_cap};
  int32_t *gidx, *dgidx, *row, *drow;
  float *a, *da, *sg, *dsg, *su, *dsu;
  gidx = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&dgidx);
  row = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&drow);
  a = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&da);
  sg = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&dsg);
  su = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&dsu);
  if (!gidx || !row || !a || !sg || !su)
    return osmos_fail(err, "the experts' int8 staging buffer overflowed");
  for (uint32_t q = 0; q < P; q++)
    gidx[q] = (int32_t)(rt->by[q] / K), row[q] = (int32_t)rt->row[q];
  for (uint32_t j = 0; j < R; j++)
  {
    const uint32_t e = rt->expert[j];
    for (uint32_t q = rt->start[j]; q < rt->start[j] + rt->count[j]; q++)
    {
      const uint32_t m = rt->by[q];
      sg[q] = d->scale[0][e], su[q] = d->scale[1][e], a[m] = hw[m] * d->scale[2][e];
    }
  }
  bool *cold = f->m_cold;
  uint32_t ne_cold = 0;
  for (uint32_t j = 0; j < R; j++)
    if ((cold[j] = !membrane_in_memory(f->mem, (uint32_t)l * E + rt->expert[j])))
      ne_cold += (rt->count[j] + chunk - 1) / chunk;
  uint8_t *dv = f->m_dev, *hp = f->m_host;
  f->m_a = da, f->m_row = drow;
  const bool fused_h = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, C, F, Q8_ACT_INK2);
  const double x0 = f->pf.on ? ink2_pf_now() : 0;
  double waited = 0;
  bool sent_picks = false;
  for (int s = 0; s < 2; s++)
  {
    if (s == 1)
      for (uint32_t j = 0; j < R; j++)
        if (cold[j])
        {
          const double wt = f->pf.on ? ink2_pf_now() : 0;
          if (!membrane_wait(f->mem, (uint32_t)l * E + rt->expert[j], f->m_ex[j], err))
            return false;
          if (f->pf.on)
            waited += ink2_pf_now() - wt;
        }
    if (s == 0)
      for (uint32_t j = 0; j < R; j++)
        if (!cold[j] && !membrane_wait(f->mem, (uint32_t)l * E + rt->expert[j], f->m_ex[j], err))
          return false;
    const uint32_t mn = moe_q8_entries(rt, chunk, cold, s == 1, f->m_ent);
    if (mn != (s ? ne_cold : NE - ne_cold))
      return osmos_fail(err, "an expert's picks past the step's tokens");
    if (!mn)
      continue;
    const uint64_t at = sent_picks ? st.used : 0;
    const void **tg, **tu, **td, **dg, **du, **dd;
    int32_t *cnt, *dcnt, *rows, *drows;
    tg = moe_stage_carve(&st, (uint64_t)mn * sizeof *tg, (void **)&dg);
    tu = moe_stage_carve(&st, (uint64_t)mn * sizeof *tu, (void **)&du);
    td = moe_stage_carve(&st, (uint64_t)mn * sizeof *td, (void **)&dd);
    cnt = moe_stage_carve(&st, (uint64_t)mn * 4, (void **)&dcnt);
    rows = moe_stage_carve(&st, (uint64_t)mn * 4, (void **)&drows);
    if (!tg || !tu || !td || !cnt || !rows)
      return osmos_fail(err, "the experts' int8 staging buffer overflowed");
    for (uint32_t m = 0; m < mn; m++)
    {
      const MoeEntry *en = &f->m_ent[m];
      tg[m] = f->m_ex[en->run][0], tu[m] = f->m_ex[en->run][1], td[m] = f->m_ex[en->run][2];
      cnt[m] = (int32_t)en->cnt, rows[m] = (int32_t)(rt->start[en->run] + en->off);
    }
    const uint64_t bytes = st.used - at;
    memcpy(hp + at, cb + at, bytes);
    const Q8Experts q8 = {.act = Q8_ACT_INK2,
                          .gate_type = L->exp_gate->type,
                          .up_type = L->exp_up->type,
                          .down_type = L->exp_down->type,
                          .wg = dg,
                          .wu = du,
                          .wd = dd,
                          .cnt = dcnt,
                          .xrow = drows,
                          .xin = dgidx,
                          .n = mn,
                          .max_cnt = chunk,
                          .h_cnt = cnt,
                          .d = C,
                          .ff = F,
                          .x = sent_picks ? NULL : f->xn,
                          .x_rows = n,
                          .xq = f->q_x,
                          .xqd = f->q_xd,
                          .sg = dsg,
                          .su = dsu,
                          .gcap = g->gate_softcap,
                          .ucap = g->up_softcap,
                          .h = fused_h ? NULL : f->eg,
                          .h_rows = P,
                          .hq = f->q_h,
                          .hqd = f->q_hd,
                          .y = f->ed};
    sent_picks = true;
    if (hipMemcpyAsync(dv + at, hp + at, bytes, hipMemcpyHostToDevice, f->st) != hipSuccess || !q8_experts(&q8, f->st))
      return osmos_fail(err, "a GPU call failed (the experts on int8)");
  }
  if (f->pf.on)
    (void)hipDeviceSynchronize(), f->pf.step[PF_WAIT] += waited, f->pf.step[PF_XK] += ink2_pf_now() - x0 - waited;
  return true;
}

bool ink2_moe(Ink2Forward *f, int l, int next_l, uint32_t n, char *err)
{
  if (f->whole)
    return moe_whole(f, l, n, err);
  const Ink2Geometry *g = &f->w->geo;
  const Ink2Layer *L = &f->w->layer[l];
  const Ink2Dev *d = &f->L[l];
  const uint32_t C = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used,
                 F = (uint32_t)g->ff_exp, P = n * K;
  const double r0 = f->pf.on ? ink2_pf_now() : 0;
  const bool next = next_l >= 0 && next_l < g->n_layers && P >= E && f->gpick != NULL;
  const Ink2Layer *L1 = next ? &f->w->layer[next_l] : NULL;
  float *pw = (float *)(f->pick + P), *hw = (float *)(f->hpick + P);
  if (!ink2_mat2(f, L->router, d->router, f->logit, NULL, NULL, NULL, f->xn, n, f->router16) ||
      !ops_router_scored(f->logit, d->router_bias, E, K, g->route_scale, OPS_SCORE_SIGMOID, n, f->pick, pw, f->st) ||
      (next && (!ink2_mat2(f, L1->router, f->L[next_l].router, f->logit, NULL, NULL, NULL, f->xn, n, f->router16) ||
                !ops_router_scored(f->logit, f->L[next_l].router_bias, E, K, g->route_scale, OPS_SCORE_SIGMOID, n,
                                   f->gpick, f->gw, f->st) ||
                hipMemcpyAsync(f->hgpick, f->gpick, P * 4, hipMemcpyDeviceToHost, f->st) != hipSuccess)) ||
      hipMemcpyAsync(f->hpick, f->pick, 2 * P * 4, hipMemcpyDeviceToHost, f->st) != hipSuccess ||
      !gpu_stream_wait(f->wait_ev, f->st, P < E))
    return osmos_fail(err, "a GPU call failed (the router)");
  if (f->pf.on)
    f->pf.step[PF_ROUTE] += ink2_pf_now() - r0;
  if (!membrane_visit(f->mem, (uint32_t)l, P >= E, err))
    return false;
  for (uint32_t m = 0; P < E && m < P; m++)
    membrane_score(f->mem, (uint32_t)l * E + (uint32_t)f->hpick[m]);
  uint32_t *row_tmp = (uint32_t *)f->m_build;
  MoeRoute rt = {f->m_by, row_tmp, f->m_run, f->m_run + E, f->m_run + 2 * E, f->m_run + 3 * E, f->m_gidx, f->m_hidx,
                 f->m_at, 0, 0};
  if (!moe_route(f->hpick, P, K, E, MM_TILE, &rt))
    return osmos_fail(err, "the router picked an expert the model does not have");
  for (uint32_t m = 0; m < P; m++)
    f->picks[(uint32_t)l * E + (uint32_t)f->hpick[m]]++;
  for (uint32_t j = 0; j < rt.runs; j++)
    if (!membrane_hold(f->mem, (uint32_t)l * E + rt.expert[j], err))
      return false;
  for (uint32_t m = 0; next && m < P; m++)
    if (f->hgpick[m] >= 0 && (uint32_t)f->hgpick[m] < E)
      membrane_ahead(f->mem, (uint32_t)next_l * E + (uint32_t)f->hgpick[m]);
  const uint64_t tb_cap = ink2_table_bytes((uint64_t)f->max_tokens * K, E);
  if (use_q8_layer(f, l, n, P))
  {
    const uint64_t off0 = moe_stage_align((uint64_t)P * 4);
    return moe_q8(f, l, n, &rt, hw, f->m_build + off0, tb_cap - off0, err);
  }
  uint32_t ne = 0;
  if (!moe_entries(&rt, MM_MAX_TOKENS, f->m_ent, f->m_key, &ne))
    return osmos_fail(err, "the experts' entries refused");
  const uint32_t slots = rt.slots;
  MoeStage st = {f->m_build, (uint8_t *)f->m_dev, 0, ink2_table_bytes((uint64_t)f->max_tokens * K, E)};
  int32_t *row, *drow, *cnt, *dcnt, *gidx, *dgidx, *hidx, *dhidx;
  const void **tg, **tu, **td, **dg, **du, **dd;
  uint32_t *xg, *yg, *xd, *yd, *dxg, *dyg, *dxd, *dyd;
  float *a, *da, *sg, *dsg, *su, *dsu;
  row = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&drow);
  tg = moe_stage_carve(&st, (uint64_t)ne * sizeof *tg, (void **)&dg);
  tu = moe_stage_carve(&st, (uint64_t)ne * sizeof *tu, (void **)&du);
  td = moe_stage_carve(&st, (uint64_t)ne * sizeof *td, (void **)&dd);
  cnt = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&dcnt);
  xg = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&dxg);
  yg = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&dyg);
  xd = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&dxd);
  yd = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&dyd);
  gidx = moe_stage_carve(&st, (uint64_t)slots * 4, (void **)&dgidx);
  hidx = moe_stage_carve(&st, (uint64_t)slots * 4, (void **)&dhidx);
  a = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&da);
  sg = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&dsg);
  su = moe_stage_carve(&st, (uint64_t)P * 4, (void **)&dsu);
  if (!row || !tg || !tu || !td || !cnt || !xg || !yg || !xd || !yd || !gidx || !hidx || !a || !sg || !su)
    return osmos_fail(err, "the experts' staging buffer overflowed");
  memcpy(gidx, f->m_gidx, (uint64_t)slots * 4);
  memcpy(hidx, f->m_hidx, (uint64_t)slots * 4);
  for (uint32_t j = 0; j < rt.runs; j++)
  {
    const uint32_t e = rt.expert[j], unit = (uint32_t)l * E + e;
    const double wt = f->pf.on ? ink2_pf_now() : 0;
    if (!membrane_wait(f->mem, unit, f->m_ex[j], err))
      return false;
    if (f->pf.on)
      f->pf.step[PF_WAIT] += ink2_pf_now() - wt;
    for (uint32_t q = rt.start[j]; q < rt.start[j] + rt.count[j]; q++)
    {
      const uint32_t m = rt.by[q];
      sg[q] = d->scale[0][e], su[q] = d->scale[1][e], a[m] = hw[m] * d->scale[2][e];
    }
  }
  for (uint32_t k = 0; k < ne; k++)
  {
    const MoeEntry *en = &f->m_ent[k];
    const uint32_t s0 = rt.slot0[en->run] + en->off, q = rt.start[en->run] + en->off;
    tg[k] = f->m_ex[en->run][0], tu[k] = f->m_ex[en->run][1], td[k] = f->m_ex[en->run][2], cnt[k] = (int32_t)en->cnt;
    xg[k] = s0 * C, yg[k] = q * F, xd[k] = s0 * F, yd[k] = q * C;
  }
  const double x0 = f->pf.on ? ink2_pf_now() : 0;
  memcpy(f->m_host, f->m_build, st.used);
  const bool fused_swiglu = n > MM_BATCH_TOKENS && L->exp_gate->type == L->exp_up->type &&
                            mm_group_swiglu_ink2_ok(L->exp_gate->type, F, C) && n <= f->x16_rows;
  const bool reuse_x16 = n == 1 && f->router16;
  bool ok = hipMemcpyAsync(f->m_dev, f->m_host, st.used, hipMemcpyHostToDevice, f->st) == hipSuccess;
  if (fused_swiglu)
  {
    if (!f->router16)
      ok = ok && mm_x16_whole(f->xn, C, n, C, f->x16, f->overflow, f->st);
    ok = ok &&
         mm_group_runs_swiglu_ink2(L->exp_gate->type, dg, du, cnt, dcnt, ne, F, C, f->x16, dxg, dgidx, dsg, dsu, dyg,
                                   g->gate_softcap, g->up_softcap, f->xe16, f->overflow, f->st) &&
         mm_group_runs(L->exp_down->type, dd, cnt, dcnt, ne, C, F, f->xe16, dxd, f->ed, dyd, C, f->st);
  }
  else
    ok = ok && (reuse_x16 || mm_x16_rows(f->xn, C, dgidx, slots, C, f->xe16, f->overflow, f->st)) &&
         mm_group_runs(L->exp_gate->type, dg, cnt, dcnt, ne, F, C, reuse_x16 ? f->x16 : f->xe16,
                       reuse_x16 ? NULL : dxg, f->eg, dyg, F, f->st) &&
         mm_group_runs(L->exp_up->type, du, cnt, dcnt, ne, F, C, reuse_x16 ? f->x16 : f->xe16, reuse_x16 ? NULL : dxg,
                       f->eu, dyg, F, f->st) &&
         ink2_swiglu_x16(f->eg, f->eu, dsg, dsu, F, g->gate_softcap, g->up_softcap, dhidx, slots, f->xe16, f->overflow,
                         f->st) &&
         mm_group_runs(L->exp_down->type, dd, cnt, dcnt, ne, C, F, f->xe16, dxd, f->ed, dyd, C, f->st);
  f->m_a = da, f->m_row = drow;
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the experts)");
  if (f->pf.on)
    (void)hipDeviceSynchronize(), f->pf.step[PF_XK] += ink2_pf_now() - x0;
  return true;
}
