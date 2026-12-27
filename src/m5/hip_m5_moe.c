/* Mistral 5 Shortcut Latent MoE (2-part MXFP4 routed experts + clamped squared-ReLU + shared expert) */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "lane.h"
#include "m5_impl.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/run/gpu.h"

static MoeHostScratch host_scratch(M5Forward *f)
{
  MoeHostScratch sc = f->moe_sc;
  sc.moe_dev = f->moe_dev, sc.h_ex = f->h_ex;
  return sc;
}

static void count_host_picks_buf(M5Forward *f, uint32_t moe_slot, const int32_t *idx, uint32_t nk, uint32_t E)
{
  if (!f->picks_all || moe_slot >= f->n_moe_slots)
    return;
  const uint32_t dst_slot =
      (f->is_primary && f->has_mtp && moe_slot == f->mtp_moe_slot) ? (uint32_t)f->w->geo.n_moe : moe_slot;
  uint64_t *dst = f->picks_all + (size_t)dst_slot * E;
  for (uint32_t i = 0; i < nk; i++)
    if ((uint32_t)idx[i] < E)
      dst[(uint32_t)idx[i]]++;
}

static void count_host_picks(M5Forward *f, uint32_t moe_slot, uint32_t nk, uint32_t E)
{
  count_host_picks_buf(f, moe_slot, f->moe_sc.pin_idx, nk, E);
}

static bool stage_decode(M5Forward *f, uint32_t moe_slot, uint32_t n, uint32_t chunk, const M5MoePrefetch *pf,
                         MoeDecTab *out)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  if (pf && pf->active)
    return moe_stage_decode_held(f->ex.mem, f->whole, f->h_tab, moe_slot, E, nk, K, chunk, &pf->rt, &sc, f->st, out, NULL);
  MoeRoute rt;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt, NULL))
    return false;
  count_host_picks(f, moe_slot, nk, E);
  return moe_stage_decode(f->ex.mem, f->whole, f->h_tab, moe_slot, E, nk, K, chunk, &rt, &sc, f->st, out, NULL);
}

static bool stage_read(M5Forward *f, uint32_t moe_slot, uint32_t n, const M5MoePrefetch *pf, uint32_t *entries,
                       uint32_t *slots, MoeReadTab *out)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  const MoeRoute *rp = (pf && pf->active) ? &pf->rt : &rt;
  if (!(pf && pf->active))
  {
    if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, true, &rt, NULL))
      return false;
    count_host_picks(f, moe_slot, nk, E);
  }
  const bool ok = (pf && pf->active)
                      ? moe_stage_read_held(f->ex.mem, f->whole, f->h_tab, moe_slot, E, nk, (uint32_t)g->latent_dim,
                                            (uint32_t)g->ff_exp, rp, &sc, f->st, entries, out, NULL)
                      : moe_stage_read(f->ex.mem, f->whole, f->h_tab, moe_slot, E, nk, (uint32_t)g->latent_dim,
                                       (uint32_t)g->ff_exp, rp, &sc, f->st, entries, out, NULL);
  if (ok)
    *slots = rp->slots;
  return ok;
}

bool m5_moe_prefetch(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, uint32_t moe_slot, int layer_id,
                     uint32_t n, bool read, const float *x_sc, M5MoePrefetch *pf)
{
  pf->active = false, pf->guess_k = 0;
  if (f->whole)
    return true;
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used, nk = n * K;
  const OpsScore rscore = g->router_logit_bias ? OPS_SCORE_SIGMOID_LOGIT_BIAS : OPS_SCORE_SIGMOID;
  bool r_ready = layer_id >= 0 && m5_sc_side_ok(f, layer_id, n, read);
  f->x16 = r_ready ? (void *)x_sc : f->x16_moe;
  MoeHostScratch sc = host_scratch(f);
  if (!m5_mat_on(f, mt->router, E, f->logit_r, x_sc, D, n, read, &r_ready) ||
      !ops_router_scored(f->logit_r, router_bias, E, K, g->routed_scale, rscore, n, f->idx, f->wtok, f->st) ||
      (read && !m5_ahead_queue(f, layer_id, n, &pf->guess_k)) ||
      !moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, read, &pf->rt, NULL))
    return false;
  count_host_picks(f, moe_slot, nk, E);
  if (!moe_experts_begin(f->ex.mem, false, f->h_tab, moe_slot, E, &pf->rt, nk, NULL))
    return false;
  return (pf->active = true);
}

static bool carve_whole_tiles(M5Forward *f, uint32_t moe_slot, uint32_t nk, uint32_t E, uint32_t *run_live,
                              Q4xExpertBounds *bd, Q4xExpertTiles *et)
{
  q4x_expert_bounds(nk, E, bd);
  *et = (Q4xExpertTiles){.where = f->sidx, .fault = f->fault, .wtok = f->wtok, .wsel = f->wsel, .run_live = run_live};
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
    et->tab[j] = f->exp_tab + ((uint64_t)moe_slot * 3u + (uint64_t)j) * E;
  MoeStage st = {NULL, f->moe_dev, 0, f->moe_dev_cap};
  return moe_stage_carve_tiles(&st, bd, E, et);
}

static bool whole_exp_mm(M5Forward *f, const M5MoeTensors *mt, const Q4xExpertBounds *bd, const Q4xExpertTiles *et,
                         const uint32_t *counts, uint32_t nk, const float *rin, bool fused_up)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t lat = (uint32_t)g->latent_dim, ffe = (uint32_t)g->ff_exp;
  return (fused_up ? mm_group_tile_runs_clamped_relu2(mt->exp_up->type, et->ptr[0], et->cnt, bd->first, counts,
                                                      Q4X_TILE_RUNS, nk, ffe, lat, f->x16_moe, et->xg, et->gidx,
                                                      f->wsel, et->yg, g->clamp_scale, f->xe16, f->overflow, f->st)
                   : (mm_x16_rows(rin, lat, et->gidx, bd->slots, lat, f->xe16, f->overflow, f->st) &&
                      mm_group_tile_runs(mt->exp_up->type, et->ptr[0], et->cnt, bd->first, counts, Q4X_TILE_RUNS, nk,
                                         ffe, lat, f->xe16, et->xg, f->eg_u, et->yg, f->st) &&
                      m5_clamped_relu2_x16_rows(f->eg_u, ffe, g->clamp_scale, f->wsel, et->hidx, bd->slots, f->xe16,
                                                f->overflow, f->st))) &&
         (f->down_planes
              ? m5_down_mm(et->ptr[1], et->cnt, bd->first, counts, Q4X_TILE_RUNS, nk, lat, ffe,
                           f->xe16, et->xd, f->eg_y, et->yd, f->st)
              : mm_group_tile_runs(mt->exp_down->type, et->ptr[1], et->cnt, bd->first, counts, Q4X_TILE_RUNS, nk,
                                   lat, ffe, f->xe16, et->xd, f->eg_y, et->yd, f->st));
}

static bool routed_run(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, uint32_t moe_slot, int layer_id,
                       uint32_t n, bool read, const float *logit, const float *rin, const M5MoePrefetch *pf,
                       const int32_t **sidx_out)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t lat = (uint32_t)g->latent_dim, ffe = (uint32_t)g->ff_exp;
  const OpsScore rscore = g->router_logit_bias ? OPS_SCORE_SIGMOID_LOGIT_BIAS : OPS_SCORE_SIGMOID;
  const bool pre = pf && pf->active;

  if (f->w4a4_experts)
  {
    const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
    const uint32_t max_ent = w4a4_route_max_entries(nk, E, chunk);
    const void *const *tab = f->exp_tab + (uint64_t)moe_slot * 3u * E;
    uint32_t *picks_slot = f->picks_d && moe_slot < f->n_moe_slots ? f->picks_d + (uint64_t)moe_slot * E : NULL;
    const W4a4Act x_act = {f->w4_q, f->w4_sx, lat, n};
    const W4a4Act h_act = {f->w4_hq, f->w4_hsx, ffe, nk};
    *sidx_out = f->sidx;
    const bool can_fuse_route = !f->probe && K <= OPS_MAX_TOPK && E <= W4A4_ROUTE_SCORED_MAX_EXPERTS;
    const bool can_fuse_up = !f->probe && (ffe % W4A4_GROUP) == 0u;
    const bool route_ok =
        can_fuse_route
            ? w4a4_route_scored_quant(logit, router_bias, n, K, E, g->routed_scale, (int)rscore, chunk, tab,
                                      nk > W4A4_ROUTE_MAX_EXPERTS ? f->idx : NULL,
                                      nk > W4A4_ROUTE_MAX_EXPERTS ? f->wtok : NULL, f->w4_gidx, f->sidx, f->wsel,
                                      f->w4_cnt, f->w4_xrow, f->w4_wptr, f->fault, picks_slot, rin, lat, &x_act, f->st)
            : (ops_router_scored(logit, router_bias, E, K, g->routed_scale, rscore, n, f->idx, f->wtok, f->st) &&
               w4a4_route(f->idx, f->wtok, n, K, E, chunk, tab, NULL, f->w4_gidx, f->sidx, f->wsel, NULL, NULL,
                          f->w4_cnt, f->w4_xrow, f->w4_wptr, f->fault, picks_slot, f->st) &&
               w4a4_quant_x(rin, lat, n, lat, &x_act, f->st));
    const bool up_ok =
        can_fuse_up
            ? w4a4_group_up_crelu2(f->w4_wptr, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, ffe, lat, &x_act,
                                   g->clamp_scale, f->wsel, &h_act, f->st)
            : (w4a4_group(f->w4_wptr, f->w4_cnt, f->w4_xrow, f->w4_gidx, max_ent, chunk, ffe, lat, &x_act, f->eg_u, ffe,
                          f->st) &&
               m5_clamped_relu2(f->eg_u, nk, ffe, g->clamp_scale, f->wsel, f->eg_u, NULL, f->st) &&
               w4a4_quant_x(f->eg_u, ffe, nk, ffe, &h_act, f->st));
    return route_ok && up_ok &&
           w4a4_group(f->w4_wptr + max_ent, f->w4_cnt, f->w4_xrow, NULL, max_ent, chunk, lat, ffe, &h_act, f->eg_y,
                      lat, f->st);
  }

  /* 2-part (no_gate) expert pointers: slot 0 (wg/ptr[0]) = exp_up, slot 1 (wu/ptr[1]) = exp_down */
  if (!read)
  {
    const bool use_q8 = f->q8 && !(lat % 32u) && !(ffe % 32u) && q8_takes(mt->exp_up->type) &&
                        q8_takes(mt->exp_down->type);
    const uint32_t chunk = use_q8 ? q8_decode_chunk(n) : (n < MV_MAX_TOKENS ? n : MV_MAX_TOKENS);
    const void *const *tab = f->exp_tab + (uint64_t)moe_slot * 3u * E;
    MoeDecTab dt = {(const void **)f->wptr, (const void **)f->wptr + nk, (const void **)f->wptr + 2 * nk,
                    f->gidx, f->sidx, f->cnt, f->xrow, f->wsel, nk};
    const bool fused_route = f->whole && !f->probe;
    uint32_t *picks_slot = f->picks_d && moe_slot < f->n_moe_slots ? f->picks_d + (uint64_t)moe_slot * E : NULL;
    bool ok = true;
    if (pre)
    {
      /* Launch q8_round on GPU before blocking on membrane_wait so rounding overlaps any remaining NVMe tail */
      ok = (!use_q8 || q8_round(rin, n, lat, lat, f->xq, f->xqd, f->st)) &&
           stage_decode(f, moe_slot, n, chunk, pf, &dt);
    }
    else
      ok = fused_route
               ? route_tok_scored_q8(logit, router_bias, n, K, E, g->routed_scale, rscore, chunk, tab,
                                     nk > ROUTE_MAX_EXPERTS ? f->idx : NULL, nk > ROUTE_MAX_EXPERTS ? f->wtok : NULL,
                                     f->gidx, f->sidx, f->wsel, f->cnt, f->xrow, dt.wg, f->fault, picks_slot,
                                     use_q8 ? rin : NULL, lat, f->xq, f->xqd, f->st)
               : (ops_router_scored(logit, router_bias, E, K, g->routed_scale, rscore, n, f->idx, f->wtok, f->st) &&
                  (f->whole ? route_tok(f->idx, f->wtok, n, K, E, chunk, tab, f->gidx, f->sidx, f->wsel, f->cnt,
                                        f->xrow, dt.wg, f->fault, f->st)
                            : stage_decode(f, moe_slot, n, chunk, NULL, &dt)));
    *sidx_out = dt.sidx;
    if (use_q8)
    {
      const uint32_t max_e = f->whole ? route_tok_max_entries(nk, E, chunk) : 0u;
      const int32_t *h_cnt = f->whole ? NULL : f->moe_sc.h_rcnt;
      const bool fused_crelu = !f->probe && q8_group_crelu2_q8_ok(mt->exp_up->type, ffe, lat);
      const M5Experts down = {mt->exp_down->type, dt.wu, dt.cnt, dt.xrow, NULL, dt.ne, chunk, max_e, lat, ffe,
                              f->hq, f->hqd};
      return ok && (fused_route || pre || q8_round(rin, n, lat, lat, f->xq, f->xqd, f->st)) &&
             (fused_crelu
                  ? q8_group_crelu2_q8(mt->exp_up->type, dt.wg, h_cnt, dt.cnt, dt.xrow, dt.gidx, dt.ne, chunk, max_e,
                                       f->whole, ffe, lat, f->xq, f->xqd, g->clamp_scale, dt.wsel, f->hq, f->hqd, f->st)
                  : (q8_group_by_count(mt->exp_up->type, dt.wg, h_cnt, dt.cnt, dt.xrow, dt.gidx, dt.ne, chunk, max_e,
                                       f->whole, ffe, lat, f->xq, f->xqd, f->eg_u, ffe, f->st) &&
                     m5_clamped_relu2_q8(f->eg_u, nk, ffe, ffe, g->clamp_scale, dt.wsel, f->hq, f->hqd, f->st))) &&
             (f->down_planes
                  ? m5_down_mv(&down, f->eg_y, lat, NULL, 0, f->st)
                  : q8_group_by_count(mt->exp_down->type, dt.wu, h_cnt, dt.cnt, dt.xrow, NULL, dt.ne, chunk, max_e,
                                      f->whole, lat, ffe, f->hq, f->hqd, f->eg_y, lat, f->st));
    }
    return ok && ops_gather_rows(f->xg, rin, dt.gidx, nk, lat, f->st) &&
           mv_group_tok(mt->exp_up->type, dt.wg, dt.cnt, dt.xrow, dt.ne, chunk, ffe, lat, f->xg, lat, f->eg_u, ffe, f->st) &&
           m5_clamped_relu2(f->eg_u, nk, ffe, g->clamp_scale, dt.wsel, f->eg_h, NULL, f->st) &&
           mv_group_tok(mt->exp_down->type, dt.wu, dt.cnt, dt.xrow, dt.ne, chunk, lat, ffe, f->eg_h, ffe, f->eg_y, lat, f->st);
  }

  /* Prefill (WMMA mm_group; fused exp_up + clamped_relu2 * wsel -> xe16 skips eg_u DRAM round-trip & mm_x16_rows) */
  if (!pre && !ops_router_scored(logit, router_bias, E, K, g->routed_scale, rscore, n, f->idx, f->wtok, f->st))
    return false;
  const bool fused_up = n <= f->x16_tokens && !(lat % MM_TILE) && mm_group_clamped_relu2_ok(mt->exp_up->type, ffe, lat);
  if (f->whole)
  {
    Q4xExpertBounds bd;
    Q4xExpertTiles et;
    if (!carve_whole_tiles(f, moe_slot, nk, E, NULL, &bd, &et))
      return false;
    *sidx_out = f->sidx;
    return q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) &&
           (!fused_up || mm_x16_whole(rin, lat, n, lat, f->x16_moe, f->overflow, f->st)) &&
           whole_exp_mm(f, mt, &bd, &et, bd.count, nk, rin, fused_up);
  }
  uint32_t entries = 0, slots = 0;
  MoeReadTab rt = {0};
  if (!stage_read(f, moe_slot, n, pf, &entries, &slots, &rt))
    return false;
  *sidx_out = rt.sidx;
  const bool rok =
      (fused_up ? (mm_x16_whole(rin, lat, n, lat, f->x16_moe, f->overflow, f->st) &&
                   mm_group_runs_clamped_relu2(mt->exp_up->type, rt.wg, f->moe_sc.h_rcnt, rt.rcnt, entries, ffe, lat,
                                               f->x16_moe, rt.rx, rt.rgidx, rt.wsel, rt.ry, g->clamp_scale, f->xe16,
                                               f->overflow, f->st))
                : (mm_x16_rows(rin, lat, rt.rgidx, slots, lat, f->xe16, f->overflow, f->st) &&
                   mm_group_runs(mt->exp_up->type, rt.wg, f->moe_sc.h_rcnt, rt.rcnt, entries, ffe, lat, f->xe16, rt.rx,
                                 f->eg_u, rt.ry, ffe, f->st) &&
                   m5_clamped_relu2_x16_rows(f->eg_u, ffe, g->clamp_scale, rt.wsel, rt.rhidx, slots, f->xe16,
                                             f->overflow, f->st))) &&
      mm_group_runs(mt->exp_down->type, rt.wu, f->moe_sc.h_rcnt, rt.rcnt, entries, lat, ffe, f->xe16, rt.rxd, f->eg_y,
                    rt.ryd, lat, f->st);
  if (rok && pf && pf->guess_k)
    m5_ahead_issue(f, layer_id, n, pf->guess_k);
  return rok;
}

static bool shared_run(M5Forward *f, const M5MoeTensors *mt, uint32_t n, bool read, const float *x_ffn, bool on_ffn,
                       float *out_sh);

/* Shortcut MoE CPU-offload early router + lat_down + 3 KB D2H: runs BEFORE GDP/DSA mixer using dedicated 48 KB
   buffers (zero scratch aliasing), so CPU workers execute Tier-1 RAM experts in parallel with GDP/DSA + shared + VRAM */
bool m5_moe_cpu_prefetch(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, uint32_t moe_slot,
                         int layer_id, uint32_t n, const float *x_sc, M5MoePrefetch *pf)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent_dim, nk = n * K;
  pf->cpu_pre = false;
  if (!f->cpu || !f->whole || f->probe || n > f->cpu_max_tokens || nk > f->cpu_max_rows ||
      !f->cpu_slot || moe_slot >= f->n_moe_slots || !f->cpu_slot[moe_slot])
    return true;
  const OpsScore rscore = g->router_logit_bias ? OPS_SCORE_SIGMOID_LOGIT_BIAS : OPS_SCORE_SIGMOID;
  bool sc_ready = false;
  const void *j_moe = layer_id >= 0 ? f->j_moe[g->moe_idx[layer_id]] : f->j_mtp_moe;
  const MvOut outs[2] = {{f->cpu_logit_r, E, E}, {f->cpu_rin_d, lat, lat}};
  const bool ok =
      (j_moe ? mv_joint(m5_type(f, mt->router), j_moe, D, x_sc, D, n, outs, 2u, f->st)
             : m5_mat_pair(f, mt->router, E, f->cpu_logit_r, mt->lat_down, lat, f->cpu_rin_d, x_sc, D, n, false,
                           &sc_ready)) &&
      ops_router_scored(f->cpu_logit_r, router_bias, E, K, g->routed_scale, rscore, n, f->cpu_idx_d, f->cpu_wtok_d,
                        f->st) &&
      q8_round(f->cpu_rin_d, n, lat, lat, f->cpu_xq_d, f->cpu_xqd_d, f->st) &&
      hipMemcpyAsync(f->cpu_rin, f->cpu_rin_d, (size_t)n * lat * M5_F, hipMemcpyDeviceToHost,
                     (hipStream_t)f->st) == hipSuccess &&
      hipEventRecord((hipEvent_t)f->wait_ev, (hipStream_t)f->st) == hipSuccess;
  if (ok)
    pf->cpu_pre = true;
  return ok;
}

/* Hybrid Tier-0 VRAM (GPU) + Tier-1 pinned-RAM (AVX-512 VNNI CPU) decode/verify MoE:
   When called from m5_layer with pf->cpu_pre, router + lat_down + D2H already ran BEFORE GDP/DSA; otherwise queues
   them inline before shared_run. Waits on wait_ev after queuing shared_run so GPU stays 100% busy while CPU runs. */
static bool m5_moe_cpu_decode(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, uint32_t moe_slot,
                              int layer_id, uint32_t n, const float *x_ffn, bool on_ffn, const float *x_sc,
                              float *out_sh, bool cpu_pre, const int32_t **sidx_out)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent_dim, ffe = (uint32_t)g->ff_exp, nk = n * K;
  bool ok = true;
  if (!cpu_pre)
  {
    M5MoePrefetch tmp = {0};
    ok = m5_moe_cpu_prefetch(f, mt, router_bias, moe_slot, layer_id, n, x_sc, &tmp) && tmp.cpu_pre;
  }
  /* Queue shared_run immediately so GPU stays busy (on top of GDP/DSA when cpu_pre) while host launches CPU workers */
  ok = ok && shared_run(f, mt, n, false, x_ffn, on_ffn, out_sh);
  if (!ok || !gpu_event_wait(f->wait_ev, true))
    return false;

  count_host_picks_buf(f, moe_slot, f->cpu_idx, nk, E);

  /* Sort (expert_id, pair) ascending (nk <= 256: tiny insertion sort, ~0.2 us) */
  int32_t rows[M5_CPU_MAX_ROWS][2];
  for (uint32_t m = 0; m < nk; m++)
  {
    const int32_t eid = f->cpu_idx[m];
    if ((uint32_t)eid >= E)
      return false;
    uint32_t pos = m;
    while (pos > 0 && (rows[pos - 1][0] > eid || (rows[pos - 1][0] == eid && rows[pos - 1][1] > (int32_t)m)))
      rows[pos][0] = rows[pos - 1][0], rows[pos][1] = rows[pos - 1][1], pos--;
    rows[pos][0] = eid, rows[pos][1] = (int32_t)m;
  }

  /* Partition sorted groups into Tier-0 VRAM (rows [0..n_gpu)) and Tier-1 RAM (rows [n_gpu..nk)) */
  const void *const *tab = f->h_tab + (size_t)moe_slot * 3u * E;
  uint32_t g_lo[M5_CPU_MAX_ROWS], g_cnt[M5_CPU_MAX_ROWS], c_lo[M5_CPU_MAX_ROWS], c_cnt[M5_CPU_MAX_ROWS];
  uint32_t ng_grp = 0, nc_grp = 0, n_gpu = 0;
  for (uint32_t i = 0; i < nk;)
  {
    const int32_t eid = rows[i][0];
    uint32_t j = i + 1;
    while (j < nk && rows[j][0] == eid)
      j++;
    const void *up_ptr = tab[eid];
    if (!up_ptr || !tab[E + eid])
      return false;
    const uintptr_t up_addr = (uintptr_t)up_ptr;
    if (up_addr >= f->ram_lo && up_addr < f->ram_hi)
      c_lo[nc_grp] = i, c_cnt[nc_grp] = j - i, nc_grp++;
    else
      g_lo[ng_grp] = i, g_cnt[ng_grp] = j - i, ng_grp++, n_gpu += j - i;
    i = j;
  }

  M5CpuGpuTab *th = f->cpu_tab_h, *td = f->cpu_tab_d;
  const uint32_t chunk = q8_decode_chunk(n);
  uint32_t ng = 0, r_gpu = 0;
  for (uint32_t gi = 0; gi < ng_grp; gi++)
  {
    const uint32_t i0 = g_lo[gi], cnt = g_cnt[gi];
    const int32_t eid = rows[i0][0];
    const void *up_ptr = tab[eid], *dn_ptr = tab[E + eid];
    for (uint32_t off = 0; off < cnt; off += chunk)
    {
      const uint32_t c = cnt - off < chunk ? cnt - off : chunk;
      th->wg[ng] = up_ptr, th->wu[ng] = dn_ptr;
      th->cnt[ng] = (int32_t)c, th->xrow[ng] = (int32_t)r_gpu;
      ng++;
      for (uint32_t t = 0; t < c; t++)
      {
        const int32_t pair = rows[i0 + off + t][1];
        th->gidx[r_gpu] = pair / (int32_t)K;
        th->wsel[r_gpu] = f->cpu_wtok[pair];
        th->sidx[pair] = (int32_t)r_gpu;
        r_gpu++;
      }
    }
  }

  uint32_t nc = 0, n_cpu = 0, r_cpu = n_gpu;
  if (nc_grp > 0)
  {
    if (!cpu_lane_wait(f->cpu))
      return false;
    for (uint32_t ci = 0; ci < nc_grp; ci++)
    {
      const uint32_t i0 = c_lo[ci], cnt = c_cnt[ci];
      const int32_t eid = rows[i0][0];
      f->cpu_e[nc++] = (CpuLaneExpert){NULL, tab[eid], tab[E + eid], r_cpu, cnt};
      for (uint32_t t = 0; t < cnt; t++)
      {
        const int32_t pair = rows[i0 + t][1];
        const uint32_t tok = (uint32_t)pair / K;
        memcpy(f->cpu_x + (size_t)r_cpu * lat, f->cpu_rin + (size_t)tok * lat, (size_t)lat * sizeof(float));
        f->cpu_w[r_cpu] = f->cpu_wtok[pair];
        th->cpu_row[n_cpu++] = (int32_t)r_cpu;
        th->sidx[pair] = (int32_t)r_cpu;
        r_cpu++;
      }
    }
    const CpuLaneJob job = {mt->exp_up->type, mt->exp_down->type, lat, ffe, g->clamp_scale, f->cpu_x, f->cpu_w, nk,
                            f->cpu_e,         nc,                 f->cpu_y, f->cpu_seq,    ++f->cpu_value};
    if (!cpu_lane_submit_m5(f->cpu, &job))
      return false;
  }

  /* Sort GPU entries ascending by cnt (q8_group_by_count groups contiguous equal-cnt runs) */
  for (uint32_t a = 1; a < ng; a++)
  {
    const void *wg = th->wg[a], *wu = th->wu[a];
    const int32_t cc = th->cnt[a], xr = th->xrow[a];
    uint32_t c = a;
    while (c > 0 && th->cnt[c - 1] > cc)
    {
      th->wg[c] = th->wg[c - 1], th->wu[c] = th->wu[c - 1], th->cnt[c] = th->cnt[c - 1], th->xrow[c] = th->xrow[c - 1];
      c--;
    }
    th->wg[c] = wg, th->wu[c] = wu, th->cnt[c] = cc, th->xrow[c] = xr;
  }

  /* Mirror routing table to VRAM in one tiny H2D copy so GPU kernels avoid uncached PCIe reads */
  *sidx_out = td->sidx;
  ok = ok && hipMemcpyAsync(td, th, sizeof(M5CpuGpuTab), hipMemcpyHostToDevice, (hipStream_t)f->st) == hipSuccess;
  if (ng > 0)
  {
    const bool fused_crelu = q8_group_crelu2_q8_ok(mt->exp_up->type, ffe, lat);
    ok = ok &&
         (fused_crelu
              ? q8_group_crelu2_q8(mt->exp_up->type, td->wg, th->cnt, td->cnt, td->xrow, td->gidx, ng, chunk, 0u, false,
                                   ffe, lat, f->cpu_xq_d, f->cpu_xqd_d, g->clamp_scale, td->wsel, f->hq, f->hqd, f->st)
              : (q8_group_by_count(mt->exp_up->type, td->wg, th->cnt, td->cnt, td->xrow, td->gidx, ng, chunk, 0u, false,
                                   ffe, lat, f->cpu_xq_d, f->cpu_xqd_d, f->eg_u, ffe, f->st) &&
                 m5_clamped_relu2_q8(f->eg_u, n_gpu, ffe, ffe, g->clamp_scale, td->wsel, f->hq, f->hqd, f->st))) &&
         q8_group_by_count(mt->exp_down->type, td->wu, th->cnt, td->cnt, td->xrow, NULL, ng, chunk, 0u, false, lat, ffe,
                           f->hq, f->hqd, f->eg_y, lat, f->st);
  }
  if (nc > 0)
    ok = ok && ops_wait(f->cpu_seq_dev, f->cpu_value, f->st) &&
         ops_copy_rows(f->eg_y, f->cpu_y_dev, td->cpu_row, n_cpu, lat, f->st);
  return ok;
}

static bool shared_run(M5Forward *f, const M5MoeTensors *mt, uint32_t n, bool read, const float *x_ffn, bool on_ffn,
                       float *out_sh)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, sh = (uint32_t)(g->ff_exp * g->n_shared);
  const uint32_t sut = m5_type(f, mt->sh_up), sdt = m5_type(f, mt->sh_down);
  if (f->int4 && !f->probe && m5_is_w4a4(f, mt->sh_up) && m5_is_w4a4(f, mt->sh_down) && (sh % W4A4_GROUP) == 0u &&
      (D % W4A4_GROUP) == 0u && f->w4_hq && f->w4_hsx)
  {
    const uint64_t nk = (uint64_t)n * (uint64_t)g->n_used;
    const uint64_t w4_ffe = ((uint64_t)g->ff_exp + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
    if (w4a4_act_q_bytes(n, sh) <= w4a4_act_q_bytes((uint32_t)nk, (uint32_t)w4_ffe) &&
        w4a4_act_sx_bytes(n, sh) <= w4a4_act_sx_bytes((uint32_t)nk, (uint32_t)w4_ffe))
    {
      const W4a4Act in_act = {f->w4_q, f->w4_sx, D, n};
      const W4a4Act mid_act = {f->w4_hq, f->w4_hsx, sh, n};
      return w4a4_quant_x(x_ffn, D, n, D, &in_act, f->st) &&
             w4a4_mat_crelu2(m5_dev(f, mt->sh_up), sh, D, &in_act, n, g->clamp_scale, &mid_act, f->st) &&
             w4a4_mat(m5_dev(f, mt->sh_down), D, sh, &mid_act, n, out_sh, D, f->st);
    }
  }
  if (!read && !f->probe && !m5_is_w4a4(f, mt->sh_up) && mv_strided_crelu2_ok(sut))
    return mv_strided_crelu2(sut, m5_dev(f, mt->sh_up), sh, D, x_ffn, D, n, g->clamp_scale, f->sh_a, sh, f->st) &&
           m5_mat(f, mt->sh_down, D, sh, f->sh_a, n, out_sh, false);
  const bool sh_dn_side = read && n <= f->x16_tokens && m5_mm_known(sdt) && mm_fits(sdt, D, sh);
  const bool sh_fused = on_ffn && sh_dn_side && n > MM_BATCH_TOKENS && !f->probe && mm_clamped_relu2_x16_ok(sut, sh, D);
  if (sh_fused)
    return mm_tokens_clamped_relu2_x16(sut, m5_dev(f, mt->sh_up), sh, D, f->h_out, n, g->clamp_scale, f->sh_u,
                                       f->overflow, f->st) &&
           mm_tokens_x16(sdt, m5_dev(f, mt->sh_down), D, out_sh, D, NULL, 0, NULL, 0, sh, f->sh_u, n, f->st);
  const Q4xX16 s_sha = {f->x16_moe, f->overflow, sh, 0};
  bool ffn_ready = on_ffn, sha_ready = sh_dn_side;
  f->x16 = on_ffn ? (void *)f->h_out : f->x16_moe;
  const bool up_ok = m5_mat_on(f, mt->sh_up, sh, f->sh_u, x_ffn, D, n, read, &ffn_ready);
  f->x16 = f->x16_moe;
  return up_ok &&
         m5_clamped_relu2(f->sh_u, n, sh, g->clamp_scale, NULL, sh_dn_side ? NULL : f->sh_a,
                          sh_dn_side ? &s_sha : NULL, f->st) &&
         m5_mat_on(f, mt->sh_down, D, out_sh, f->sh_a, sh, n, read, &sha_ready);
}

bool m5_moe_run(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, const float *lat_norm, uint32_t moe_slot,
                uint32_t n, bool read, const float *x_ffn, bool on_ffn, const float *x_sc, bool on_sc, float *out_moe,
                float *out_sh, int layer_id, const M5MoePrefetch *pf)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent_dim, ffe = (uint32_t)g->ff_exp, nk = n * K;
  M5MoePrefetch local_pf = {0};
  const M5MoePrefetch *apf = pf;
  if (!f->whole && (!apf || !apf->active) &&
      !m5_moe_prefetch(f, mt, router_bias, moe_slot, layer_id, n, read, x_sc, (M5MoePrefetch *)(apf = &local_pf)))
    return false;
  const uint32_t lut = m5_type(f, mt->lat_up);
  const bool up_mm = read && n <= f->x16_tokens && !(lat % MM_TILE) && m5_mm_known(lut) && mm_fits(lut, D, lat);
  const bool fused_up =
      !f->w4a4_experts && read && n <= f->x16_tokens && !(lat % MM_TILE) && mm_group_clamped_relu2_ok(mt->exp_up->type, ffe, lat);
  const uint64_t sc_x16_b = (uint64_t)((n + MM_TILE - 1u) & ~(MM_TILE - 1u)) * D * 2u;
  const int32_t *sidx = f->sidx;
  bool ok = true;
  if (!read && f->cpu && f->whole && !f->probe && n <= f->cpu_max_tokens && nk <= f->cpu_max_rows &&
      f->cpu_slot && moe_slot < f->n_moe_slots && f->cpu_slot[moe_slot])
  {
    ok = m5_moe_cpu_decode(f, mt, router_bias, moe_slot, layer_id, n, x_ffn, on_ffn, x_sc, out_sh,
                           apf && apf->cpu_pre, &sidx);
  }
  else if (f->whole && fused_up && n > MM_BATCH_TOKENS && !f->probe && (on_sc || sc_x16_b <= (uint64_t)nk * ffe * M5_F))
  {
    /* For large prefills (n >= 512), skip the per-layer host spin-wait on run_live_h (28 sync stalls/prefill):
       moe_tiles.h zeros unused cnt slots up to bd.count[r], so whole_exp_mm can launch straight on bd.count! */
    const bool sync_live = n < 512u;
    Q4xExpertBounds bd;
    Q4xExpertTiles et;
    if (!carve_whole_tiles(f, moe_slot, nk, E, sync_live ? f->run_live_d : NULL, &bd, &et))
      return false;
    const OpsScore rscore = g->router_logit_bias ? OPS_SCORE_SIGMOID_LOGIT_BIAS : OPS_SCORE_SIGMOID;
    bool sc_ready = on_sc;
    f->x16 = on_sc ? (void *)x_sc : (void *)f->eg_u;
    ok = m5_mat_pair(f, mt->router, E, f->logit_r, mt->lat_down, lat, f->rin, x_sc, D, n, read, &sc_ready) &&
         ops_router_scored(f->logit_r, router_bias, E, K, g->routed_scale, rscore, n, f->idx, f->wtok, f->st) &&
         q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) &&
         (!sync_live || hipEventRecord((hipEvent_t)f->wait_ev, (hipStream_t)f->st) == hipSuccess);
    f->x16 = f->x16_moe;
    ok = ok && shared_run(f, mt, n, read, x_ffn, on_ffn, out_sh) &&
         mm_x16_whole(f->rin, lat, n, lat, f->x16_moe, f->overflow, f->st) &&
         (!sync_live || gpu_event_wait(f->wait_ev, true));
    uint32_t live[Q4X_TILE_RUNS];
    if (sync_live)
    {
      const volatile uint32_t *rl = f->run_live_h;
      for (uint32_t r = 0; ok && r < Q4X_TILE_RUNS; r++)
        live[r] = rl[r] < bd.count[r] ? rl[r] : bd.count[r];
    }
    ok = ok && whole_exp_mm(f, mt, &bd, &et, sync_live ? live : bd.count, nk, f->rin, true);
  }
  else
  {
    ok = shared_run(f, mt, n, read, x_ffn, on_ffn, out_sh);
    bool sc_ready = on_sc;
    f->x16 = on_sc ? (void *)x_sc : f->x16_moe;
    const void *j_moe = layer_id >= 0 ? f->j_moe[g->moe_idx[layer_id]] : f->j_mtp_moe;
    const MvOut outs[2] = {{f->logit_r, E, E}, {f->rin, lat, lat}};
    ok = ok && (apf && apf->active ? m5_mat_on(f, mt->lat_down, lat, f->rin, x_sc, D, n, read, &sc_ready)
                : !read && j_moe   ? mv_joint(m5_type(f, mt->router), j_moe, D, x_sc, D, n, outs, 2u, f->st)
                                   : m5_mat_pair(f, mt->router, E, f->logit_r, mt->lat_down, lat, f->rin, x_sc, D, n,
                                                 read, &sc_ready));
    f->x16 = f->x16_moe;
    ok = ok && routed_run(f, mt, router_bias, moe_slot, layer_id, n, read, f->logit_r, f->rin, apf, &sidx);
  }
  const Q4xX16 s_rn = {f->x16_moe, f->overflow, lat, 0};
  return ok &&
         m5_gather_sum_rms(f->eg_y, sidx, K, n, lat, lat_norm, g->rms_eps, up_mm ? NULL : f->rnorm,
                           up_mm ? &s_rn : NULL, f->st) &&
         (up_mm ? mm_tokens_x16(lut, m5_dev(f, mt->lat_up), D, out_moe, D, NULL, 0, NULL, 0, lat, f->x16_moe, n, f->st)
                : m5_mat(f, mt->lat_up, D, lat, f->rnorm, n, out_moe, read)) &&
         m5_seen(f, "moe_out", layer_id, out_moe, (uint64_t)n * D, false);
}
