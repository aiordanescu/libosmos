/* Qwen's MoE and PLE blocks (q4x_impl.h), llama.cpp's math: the routed experts (the
   membrane's, a host's tiles where a run is small), the shared expert, the n-gram layer's rows into b.h */
#include <math.h>
#include <string.h>

#include "osmos/mem/membrane.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/moe_route.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"
#include "osmos/err.h"

#define TY(t) ((t)->type)

/* an expert tensor over the tables' runs, a launch each (mm_group: a part's slab decoded once for its 16 << r tokens) */
static bool experts(const GgufTensor *t, const void **ptr, const int32_t *cnt, const Q4xBuf *b,
                    const Q4xExpertBounds *bd, uint32_t n, uint32_t rows, uint32_t cols, const uint32_t *xo, float *y,
                    const uint32_t *yo, void *stream)
{
  return mm_group_tile_runs(TY(t), ptr, cnt, bd->first, bd->count, Q4X_TILE_RUNS, n, rows, cols, b->xe16, xo, y, yo,
                            stream);
}

/* a streamed layer's tables on the host, q4x_expert_tiles' layout (its bounds' runs: an entry a part of at most 128
   of an expert's rows, in the run of its tiles, experts ascending in each; slots -1 where padded): the picks by expert
   (moe_route), each run's expert from the membrane (visited - the GPU past the last layer's experts: the picks' copy
   waited for it - scored at a decode, held, waited for). false for a pick out of range, a refusal */
static int run_of(uint32_t c) { return c <= MM_TILE ? 0 : c <= 2 * MM_TILE ? 1 : c <= 4 * MM_TILE ? 2 : 3; }

/* the picks by expert on the host (moe_route), each run's expert from the membrane (visited - the GPU past the last
   layer's experts: the picks' copy waited for it - scored at a decode, every distinct pick held first, then each
   waited for: its addresses f->h_ex[run]) */
static bool host_route(Q4xForward *f, int l, uint32_t e, MoeRoute *rt)
{
  Q4xBuf *b = &f->b;
  const uint32_t E = (uint32_t)f->w->geo.n_experts, k = (uint32_t)f->w->geo.n_used;
  if (hipMemcpyAsync(f->h_pin_ids, b->ids, (size_t)e * 4, hipMemcpyDeviceToHost, f->s0) != hipSuccess ||
      !gpu_stream_wait(f->wait_ev, f->s0, e < E))
    return false;
  *rt = (MoeRoute){f->h_by, f->h_row, f->h_run, f->h_run + E, f->h_run + 2 * E, f->h_run + 3 * E, f->h_gidx, f->h_hidx,
                   f->h_est, 0, 0};
  return moe_route(f->h_pin_ids, e, k, E, MM_TILE, rt) &&
         moe_experts_in_memory(f->ex.mem, false, f->h_tab, (uint32_t)l, E, rt, e, f->h_ex, NULL);
}

static bool host_tiles(Q4xForward *f, int l, uint32_t e, Q4xExpertBounds *bd, Q4xExpertTiles *et, uint32_t D, uint32_t ff)
{
  const uint32_t part = MM_TILE << (Q4X_TILE_RUNS - 1);
  MoeRoute rt;
  if (!host_route(f, l, e, &rt))
    return false;
  uint32_t rcnt[Q4X_TILE_RUNS] = {0}, ne = 0;
  for (uint32_t j = 0; j < rt.runs; j++)
    for (uint32_t off = 0; off < rt.count[j]; off += part)
    {
      const uint32_t c = rt.count[j] - off < part ? rt.count[j] - off : part;
      rcnt[run_of(c)]++, ne++;
    }
  uint32_t at[Q4X_TILE_RUNS];
  for (int r = 0, pos = 0; r < Q4X_TILE_RUNS; r++)
    bd->first[r] = at[r] = (uint32_t)pos, bd->count[r] = rcnt[r], pos += (int)rcnt[r];
  bd->entries = ne, bd->slots = rt.slots;
  MoeStage st = {f->moe_build, f->moe_dev, 0, f->moe_cap};
  int32_t *cnt = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&et->cnt);
  uint32_t *xg = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&et->xg);
  uint32_t *yg = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&et->yg);
  uint32_t *xd = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&et->xd);
  uint32_t *yd = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&et->yd);
  /* the three tensors' pointers one block, stride ne (bd->entries): the layout npu_select_q4x reads */
  const void **ptr[Q4X_GROUP_TENSORS], **ptr_dev = NULL;
  ptr[0] = moe_stage_carve(&st, (uint64_t)Q4X_GROUP_TENSORS * ne * sizeof *ptr[0], (void **)&ptr_dev);
  for (int t = 0; t < Q4X_GROUP_TENSORS; t++)
    ptr[t] = ptr[0] ? ptr[0] + (uint64_t)t * ne : NULL, et->ptr[t] = ptr_dev ? ptr_dev + (uint64_t)t * ne : NULL;
  int32_t *gidx = moe_stage_carve(&st, (uint64_t)rt.slots * 4, (void **)&et->gidx);
  int32_t *hidx = moe_stage_carve(&st, (uint64_t)rt.slots * 4, (void **)&et->hidx);
  int32_t *where = moe_stage_carve(&st, (uint64_t)e * 4, (void **)&et->where);
  if (!cnt || !xg || !yg || !xd || !yd || !ptr[0] || !ptr[1] || !ptr[2] || !gidx || !hidx || !where)
    return false;
  for (uint32_t j = 0; j < rt.runs; j++)
  {
    for (uint32_t off = 0; off < rt.count[j]; off += part)
    {
      const uint32_t c = rt.count[j] - off < part ? rt.count[j] - off : part, en = at[run_of(c)]++;
      const uint32_t slot = rt.slot0[j] + off, place = rt.start[j] + off;
      cnt[en] = (int32_t)c, xg[en] = slot * D, xd[en] = slot * ff, yg[en] = place * ff, yd[en] = place * D;
      for (int t = 0; t < Q4X_GROUP_TENSORS; t++)
        ptr[t][en] = f->h_ex[j][t];
    }
  }
  memcpy(gidx, f->h_gidx, (size_t)rt.slots * 4);
  memcpy(hidx, f->h_hidx, (size_t)rt.slots * 4);
  memcpy(where, f->h_row, (size_t)e * 4);
  memcpy(f->moe_pin, f->moe_build, st.used);
  return hipMemcpyAsync(f->moe_dev, f->moe_pin, st.used, hipMemcpyHostToDevice, f->s0) == hipSuccess;
}

/* a streamed layer's int8 tables on the host (a decode's: an expert's picks in parts of `chunk` rows - Q8_MAX_TOKENS
   at most): host_route's runs' parts sorted descending by count, staged compact via MoeStage in one async pinned copy */
static bool host_q8(Q4xForward *f, int l, uint32_t chunk, uint32_t e, Q8Experts *q8n, const int32_t **sidx_out)
{
  const uint32_t k = (uint32_t)f->w->geo.n_used;
  MoeRoute rt;
  if (!host_route(f, l, e, &rt))
    return false;
  const uint32_t R = moe_q8_entries(&rt, chunk, NULL, false, f->h_ent); /* the entries: each run's parts */
  MoeStage st = {f->moe_build, f->moe_dev, 0, f->moe_cap};
  int32_t *dcnt, *dxrow, *dgidx, *dsidx;
  const void **dwg, **dwu, **dwd;
  int32_t *cnt = moe_stage_carve(&st, (uint64_t)R * 4, (void **)&dcnt);
  int32_t *rows = moe_stage_carve(&st, (uint64_t)R * 4, (void **)&dxrow);
  int32_t *tok = moe_stage_carve(&st, (uint64_t)e * 4, (void **)&dgidx);
  int32_t *sidx = moe_stage_carve(&st, (uint64_t)e * 4, (void **)&dsidx);
  const void **wg = moe_stage_carve(&st, (uint64_t)R * sizeof *wg, (void **)&dwg);
  const void **wu = moe_stage_carve(&st, (uint64_t)R * sizeof *wu, (void **)&dwu);
  const void **wd = moe_stage_carve(&st, (uint64_t)R * sizeof *wd, (void **)&dwd);
  if (!cnt || !rows || !tok || !sidx || !wg || !wu || !wd)
    return false;
  for (uint32_t m = 0; m < R; m++)
  {
    const MoeEntry *en = &f->h_ent[m];
    f->h_cnt[m] = cnt[m] = (int32_t)en->cnt, rows[m] = (int32_t)(rt.start[en->run] + en->off);
    wg[m] = f->h_ex[en->run][0], wu[m] = f->h_ex[en->run][1], wd[m] = f->h_ex[en->run][2];
  }
  for (uint32_t q = 0; q < e; q++)
    tok[q] = (int32_t)(rt.by[q] / k), sidx[q] = (int32_t)rt.row[q];
  memcpy(f->moe_pin, f->moe_build, st.used);
  if (hipMemcpyAsync(f->moe_dev, f->moe_pin, st.used, hipMemcpyHostToDevice, f->s0) != hipSuccess)
    return false;
  q8n->wg = dwg, q8n->wu = dwu, q8n->wd = dwd, q8n->cnt = dcnt, q8n->xrow = dxrow, q8n->xin = dgidx;
  q8n->n = R, q8n->h_cnt = f->h_cnt, q8n->by_count = true;
  *sidx_out = dsidx;
  return true;
}

void q4x_forward_reading(Q4xForward *f, bool on)
{
  if (f)
    f->reading = on;
}

bool q4x_forward_int8(const Q4xForward *f) { return f && f->q8_any && q8_enabled(); }

bool q4x_moe(Q4xForward *f, const Q4xLayer *L, uint32_t n, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, k = (uint32_t)g->n_used, ff = (uint32_t)g->ff_exp;
  const uint32_t e = n * k;
  Q4xExpertBounds bd;
  q4x_expert_bounds(e, E, &bd);
  const GgufTensor *t[Q4X_GROUP_TENSORS] = {L->exp_gate, L->exp_up, L->exp_down};
  Q4xExpertTiles et = {.cnt = b->cnt, .gidx = b->gidx, .hidx = b->hidx, .xg = b->xg, .yg = b->yg, .xd = b->xd,
                       .yd = b->yd, .where = b->where, .off = b->eoff};
  /* a layer of the model's with its experts on the membrane, or the MTP head's uploaded experts: their addresses the
     table's (enabling route_tok + q8_experts on decode and draft steps) */
  const bool model_layer = L >= f->w->layer && L < f->w->layer + g->n_layers;
  const bool mtp_layer = f->mtp && L == &f->mtp->layer;
  const bool tab = (f->exp_tab && model_layer) || (f->mtp_exp_tab && mtp_layer);
  const bool streamed = f->ex.mem && !f->exp_tab && model_layer;
  for (int i = 0; i < Q4X_GROUP_TENSORS; i++)
  {
    et.ptr[i] = b->ptr + (uint64_t)i * bd.entries;
    if (f->exp_tab && model_layer)
      et.tab[i] = (const void *const *)f->exp_tab +
                  ((uint64_t)((int)(L - f->w->layer) - f->layer_lo) * Q4X_GROUP_TENSORS + (uint64_t)i) * E;
    else if (f->mtp_exp_tab && mtp_layer)
      et.tab[i] = f->mtp_exp_tab + (uint64_t)i * E;
    else if (!streamed)
      et.base[i] = q4x_dev(f, t[i]), et.bytes[i] = t[i]->bytes / E;
  }
  /* router: when q4x_moe_shared ran on s2 using b.x16b for swiglu, or ran fused into b.xe16, b.x16 still holds
     b.mixed's f16; when n > MM_MAX_TOKENS and n rows of width D fit inside b.x16, convert once with mm_x16_whole so
     both an mm-eligible router and fused_gu below share b.x16 without a second pass or mm_x16_rows */
  const bool sh_x16_ready = f->sh_x16_ready;
  const bool sh_w4_ready = f->sh_w4_ready;
  f->sh_x16_ready = false;
  f->sh_w4_ready = false;
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const bool x16_fits = n <= MM_X16_ROWS_MAX && n16 * D * 2 <= b->x16_bytes;
  bool router_x16 = false, router_w4_ready = false;
  if (sh_w4_ready && q4x_is_w4a4(f, L->router))
  {
    const W4a4Act r_act = {b->w4_q, b->w4_sx, D, n};
    if (!w4a4_mat(q4x_dev(f, L->router), E, D, &r_act, n, b->rl, E, f->s0) ||
        !q4x_lora(f, Q4X_SITE_ROUTER, b->mixed, D, n, b->rl, E))
      return false;
    router_w4_ready = !f->recur || !f->visit;
  }
  else if (n > MM_MAX_TOKENS && x16_fits && q4x_mm_takes(f, L->router, E, D, D, E))
  {
    if (!mm_x16_whole(b->mixed, D, n, D, b->x16, b->overflow, f->s0) ||
        !mm_tokens_x16(q4x_type(f, L->router), q4x_dev(f, L->router), E, b->rl, E, NULL, 0, NULL, 0, D, b->x16, n,
                       f->s0) ||
        !q4x_lora(f, Q4X_SITE_ROUTER, b->mixed, D, n, b->rl, E))
      return false;
    router_x16 = true;
  }
  else
  {
    if (!q4x_mat(f, L->router, E, D, b->mixed, D, n, b->rl, E, (f->moe_side || sh_x16_ready) && n <= MM_MAX_TOKENS) ||
        !q4x_lora(f, Q4X_SITE_ROUTER, b->mixed, D, n, b->rl, E))
      return false;
    router_w4_ready = q4x_is_w4a4(f, L->router) && (!f->recur || !f->visit);
  }
  if (f->w4a4_experts && model_layer)
  {
    const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
    const uint32_t max_ent = w4a4_route_max_entries(e, E, chunk);
    const W4a4Act x_act = {b->w4_q, b->w4_sx, D, n};
    const W4a4Act h_act = {b->w4_hq, b->w4_hsx, ff, e};
    const bool wait_sh = f->moe_side;
    f->moe_side = false;
    const bool need_q = !sh_w4_ready && !router_w4_ready;
    const bool fused_rt = E <= W4A4_ROUTE_SOFTMAX_MAX_EXPERTS && k <= W4A4_ROUTE_SOFTMAX_MAX_K;
    const bool routed =
        fused_rt
            ? w4a4_route_softmax_quant(b->rl, n, k, E, chunk, et.tab[0], e > W4A4_ROUTE_MAX_EXPERTS ? b->ids : NULL,
                                       b->w, b->w4_gidx, b->w4_sidx, b->w4_cnt, b->w4_xrow, b->w4_wptr, b->overflow,
                                       need_q ? b->mixed : NULL, need_q ? D : 0u, need_q ? &x_act : NULL, f->s0)
            : (q4x_route(b->rl, n, E, k, b->ids, b->w, b->rows, f->s0) &&
               w4a4_route(b->ids, b->w, n, k, E, chunk, et.tab[0], NULL, b->w4_gidx, b->w4_sidx, NULL, NULL, NULL,
                          b->w4_cnt, b->w4_xrow, b->w4_wptr, b->overflow, NULL, f->s0) &&
               (!need_q || w4a4_quant_x(b->mixed, D, n, D, &x_act, f->s0)));
    return routed &&
           w4a4_group_gate_up_swiglu(b->w4_wptr, b->w4_wptr + max_ent, b->w4_cnt, b->w4_xrow, b->w4_gidx, max_ent,
                                     chunk, ff, D, &x_act, INFINITY, NULL, &h_act, f->s0) &&
           w4a4_group(b->w4_wptr + 2 * (uint64_t)max_ent, b->w4_cnt, b->w4_xrow, NULL, max_ent, chunk, D, ff, &h_act,
                      b->y, D, f->s0) &&
           (!wait_sh || hipStreamWaitEvent(f->s0, f->e_out, 0) == hipSuccess) &&
           q4x_moe_sum(b->y, b->w4_sidx, b->w, n, k, D, b->sh, b->sl, b->out, f->s0);
  }
  /* a decode's or a verify's experts on int8 (q8_experts): every expert in memory route_tok's tables (each expert's
     picks one entry; its fault - a pick out of range or twice, q4x_route's never - b.overflow's: the step refused),
     streamed the host's (host_q8: the membrane's addresses); each token's row
     rounded once, read by token; the activation unweighted (Qwen's weights at the sum), every row's output where sidx
     puts its pick. a prompt's on the matrix cores (f16, below): the two computed apart */
  const bool layer_q8 = model_layer ? f->q8_ok[L - f->w->layer] : mtp_layer ? f->mtp_q8_ok : false;
  if (f->step_q8 && layer_q8 && n && n <= f->max_tokens && !f->reading && e <= MV_MAX_GROUP)
  {
    const uint32_t chunk = q8_decode_chunk(n); /* an expert's picks in parts: int8 at any size */
    Q8Experts q8n = {.gate_type = TY(t[0]), .up_type = TY(t[1]), .down_type = TY(t[2]), .wg = b->q_wptr,
                     .wu = b->q_wptr + e, .wd = b->q_wptr + 2 * (uint64_t)e, .cnt = b->q_cnt, .xrow = b->q_xrow,
                     .xin = b->q_gidx, .n = e, .max_cnt = chunk,
                     .max_entries = tab ? route_tok_max_entries(e, E, chunk) : 0, .by_count = true, .d = D, .ff = ff,
                     .x = b->mixed, .x_rows = n, .xq = b->q_x, .xqd = b->q_xd, .lim = INFINITY, .ga = b->ga,
                     .up = b->up, .h = b->ga, .h_rows = e, .hq = b->q_h, .hqd = b->q_hd, .y = b->y};
    const int32_t *sidx = b->q_sidx;
    const bool fused_rt = tab && E <= 256 && k <= 32 && e <= 1024 && chunk <= ROUTE_MAX_CHUNK;
    if (fused_rt)
      q8n.x = NULL; /* b->mixed quantized in parallel with routing on idle CUs inside q4x_route_tok */
    const bool tables =
        fused_rt ? q4x_route_tok(b->rl, n, E, k, chunk, et.tab[0], b->ids, b->w, b->rows, b->q_gidx, b->q_sidx,
                                 b->q_wsel, b->q_cnt, b->q_xrow, b->q_wptr, b->overflow, b->mixed, D, b->q_x, b->q_xd,
                                 f->s0)
                 : (q4x_route(b->rl, n, E, k, b->ids, b->w, b->rows, f->s0) &&
                    (tab ? route_tok(b->ids, b->w, n, k, E, chunk, et.tab[0], b->q_gidx, b->q_sidx, b->q_wsel,
                                     b->q_cnt, b->q_xrow, b->q_wptr, b->overflow, f->s0)
                         : host_q8(f, (int)(L - f->w->layer) - f->layer_lo, chunk, e, &q8n, &sidx)));
    const bool wait_sh = f->moe_side;
    f->moe_side = false;
    return tables && q8_experts(&q8n, f->s0) &&
           (!wait_sh || hipStreamWaitEvent(f->s0, f->e_out, 0) == hipSuccess) && /* the shared expert's done */
           q4x_moe_sum(b->y, sidx, b->w, n, k, D, b->sh, b->sl, b->out, f->s0);
  }
  if (!q4x_route(b->rl, n, E, k, b->ids, b->w, b->rows, f->s0))
    return false;
  /* each expert read once for up to 128 of the step's tokens that picked it (q4x_expert_tiles, mm_group) */
  if ((streamed ? !host_tiles(f, (int)(L - f->w->layer) - f->layer_lo, e, &bd, &et, D, ff)
                : !q4x_expert_tiles(b->ids, e, k, E, D, ff, &et, f->s0)))
    return false;
  /* the NPU's share of a prompt step's whole entries, taken from the step's tables (et: b's, or a streamed layer's
     compact ones - hip_q4x_npu.c): each kind's packed
     before the GPU's matmuls of it are queued, run beside them, its rows where theirs go */
  const int npu_res = q4x_npu_take(f, L, n, &bd, &et, D, ff);
  if (npu_res < 0)
    return false;
  const bool npu = npu_res > 0;
  const bool wait_sh = f->moe_side;
  f->moe_side = false;
  const bool fused_gu = !npu && x16_fits && TY(t[0]) == TY(t[1]) && mm_group_swiglu_ok(TY(t[0]), ff, D);
  if (fused_gu)
  {
    const bool x16_ready = router_x16 || (n <= MM_MAX_TOKENS && (wait_sh || sh_x16_ready || q4x_mm_takes(f, L->router, E, D, D, E)));
    return (x16_ready || (n <= MM_MAX_TOKENS ? mm_x16(b->mixed, D, n, D, b->x16, b->overflow, f->s0)
                                             : mm_x16_whole(b->mixed, D, n, D, b->x16, b->overflow, f->s0))) &&
           mm_group_tile_runs_swiglu(TY(t[0]), et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, ff,
                                     D, b->x16, et.xg, et.gidx, NULL, et.yg, INFINITY, b->xe16, b->overflow, f->s0) &&
           experts(t[2], et.ptr[2], et.cnt, b, &bd, n, D, ff, et.xd, b->y, et.yd, f->s0) &&
           (!wait_sh || hipStreamWaitEvent(f->s0, f->e_out, 0) == hipSuccess) &&
           q4x_moe_sum(b->y, et.where, b->w, n, k, D, b->sh, b->sl, b->out, f->s0);
  }
  /* At n == 1 with moe_side active, b->x16 already holds b->mixed's exact f16 bits (written by q4x_mix and read-only
     on s2), so all k experts read b->x16 at offset 0 directly without running mm_x16_rows */
  const bool reuse_x16 = n == 1 && wait_sh && !npu;
  const void *gx16 = reuse_x16 ? b->x16 : b->xe16;
  const uint32_t *gxo = reuse_x16 ? NULL : et.xg;
  const bool pair_gu = !npu && TY(t[0]) == TY(t[1]);
  return (reuse_x16 || mm_x16_rows(b->mixed, D, et.gidx, bd.slots, D, b->xe16, b->overflow, f->s0)) &&
         (pair_gu ? mm_group_tile_runs_pair(TY(t[0]), et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS,
                                            n, ff, D, gx16, gxo, b->ga, b->up, et.yg, f->s0)
                  : (mm_group_tile_runs(TY(t[0]), et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, ff, D, gx16,
                                        gxo, b->ga, et.yg, f->s0) &&
                     mm_group_tile_runs(TY(t[1]), et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, ff, D, gx16,
                                        gxo, b->up, et.yg, f->s0))) &&
         (!npu || q4x_npu_gate_up(f, L, D, ff, err)) &&
         q4x_swiglu_rows(b->ga, b->up, ff, et.hidx, bd.slots, b->xe16, b->overflow, f->s0) &&
         (!npu || q4x_npu_pack_down(f, ff)) &&
         experts(t[2], et.ptr[2], et.cnt, b, &bd, n, D, ff, et.xd, b->y, et.yd, f->s0) &&
         (!npu || q4x_npu_down(f, L, D, ff, err)) &&
         (!wait_sh || hipStreamWaitEvent(f->s0, f->e_out, 0) == hipSuccess) && /* the shared expert's done */
         q4x_moe_sum(b->y, et.where, b->w, n, k, D, b->sh, b->sl, b->out, f->s0);
}

/* the shared expert and its gate's logit (b.sh, b.sl) - after the FFN's mixer, b.x16 its mixed (q4x_mix): a token's
   own, so with the layer's part (a step past MM_MAX_TOKENS: a sub-batch at a time, b.x16 the mixer's still) */
bool q4x_moe_shared(Q4xForward *f, const Q4xLayer *L, uint32_t n)
{
  const Q4xGeometry *g = &f->w->geo;
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, sff = (uint32_t)g->ff_shexp;
  const int sh_layer = (L >= f->w->layer && L < f->w->layer + g->n_layers) ? (int)(L - f->w->layer) : -1;
  const bool sh_ad = sh_layer >= 0 && (f->ad.sites & OSMOS_ADAPTER_FFN_SHEXP) != 0;
  Q4xX16 sd;
  /* a small step's (decode, a draft's verify): the shared expert on the second stream, beside the routed experts -
     both latency-bound at a few tokens, together nearer the memory's bandwidth. it reads b.mixed and b.x16 read-only
     and writes its swiglu f16 into b.x16b (sized to MM_SILU_MAX_TOKENS * max(hc_rank, sff)), so L->router on the main
     stream may also read b.x16 safely without a race */
  const bool side_stream = !f->sub_step && n <= Q4X_SIDE_STEP && n <= MM_SILU_MAX_TOKENS;
  f->moe_side = false;
  f->sh_x16_ready = false;
  f->sh_w4_ready = false;
  const bool sh_down_mm = q4x_mm_takes(f, L->sh_down, D, sff, sff, D);
  /* Prompt-sized shared expert: fuse sh_gate + sh_up + SwiGLU directly from b.x16 (b.mixed's f16) into b.xe16 (free
     during layer_part before q4x_moe), avoiding F32 b.shg/b.shu round-trips and leaving b.x16 intact for q4x_moe. */
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const uint32_t shg_ty = q4x_type(f, L->sh_gate), shu_ty = q4x_type(f, L->sh_up), shd_ty = q4x_type(f, L->sh_down);
  if (!side_stream && n > Q4X_SIDE_STEP && n <= MM_MAX_TOKENS && sh_down_mm && (!f->recur || !f->visit) &&
      shg_ty == shu_ty && q4x_mm_takes(f, L->sh_gate, sff, D, D, sff) && mm_swiglu_x16_ok(shg_ty, sff, D) &&
      n16 * sff * 2 <= b->xe16_bytes)
  {
    const bool ok = mm_tokens_swiglu_x16(shg_ty, q4x_dev(f, L->sh_gate), q4x_dev(f, L->sh_up), sff, D, b->x16, n,
                                         INFINITY, b->xe16, b->overflow, f->s0) &&
                    mm_run(shd_ty, q4x_dev(f, L->sh_down), D, sff, b->xe16, n, b->sh, D, f->s0) &&
                    (!sh_ad || osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, sh_layer, b->sh, n, D, f->s0)) &&
                    q4x_mat(f, L->sh_gate_inp, 1, D, b->mixed, D, n, b->sl, 1, false);
    if (ok && !f->sub_step)
      f->sh_x16_ready = true;
    return ok;
  }
  if (side_stream && (hipEventRecord(f->e_in, f->s0) != hipSuccess || hipStreamWaitEvent(f->s2, f->e_in, 0) != hipSuccess))
    return false;
  if (side_stream)
    f->st = f->s2;
  if (side_stream && f->side_spin && !q4x_spin(f->side_spin, f->s2)) /* side_spin: the shared expert last */
  {
    f->st = f->s0;
    return false;
  }
  if (f->int4 && (!f->recur || !f->visit) && q4x_is_w4a4(f, L->sh_gate) && q4x_is_w4a4(f, L->sh_up) &&
      q4x_is_w4a4(f, L->sh_down))
  {
    const W4a4Act in_act = side_stream ? (W4a4Act){b->w4_sq, b->w4_ssx, D, n} : (W4a4Act){b->w4_q, b->w4_sx, D, n};
    const W4a4Act mid_act =
        side_stream ? (W4a4Act){b->w4_shq, b->w4_shsx, sff, n} : (W4a4Act){b->w4_hq, b->w4_hsx, sff, n};
    const bool ok = w4a4_quant_x(b->mixed, D, n, D, &in_act, f->st) &&
                    w4a4_gate_up_swiglu(q4x_dev(f, L->sh_gate), q4x_dev(f, L->sh_up), sff, D, &in_act, n, &mid_act,
                                        f->st) &&
                    w4a4_mat(q4x_dev(f, L->sh_down), D, sff, &mid_act, n, b->sh, D, f->st) &&
                    (!sh_ad || osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, sh_layer, b->sh, n, D, f->st)) &&
                    q4x_mat(f, L->sh_gate_inp, 1, D, b->mixed, D, n, b->sl, 1, false);
    f->st = f->s0;
    if (ok && side_stream)
    {
      if (hipEventRecord(f->e_out, f->s2) != hipSuccess)
        return false;
      f->moe_side = true;
    }
    else if (ok && !side_stream && !f->sub_step)
      f->sh_w4_ready = true;
    return ok;
  }
  const Q4xX16 side_b = {b->x16b, b->overflow, sff, 0};
  const Q4xX16 *sw_side = side_stream ? (sh_down_mm ? &side_b : NULL) : q4x_side(f, n, sff, &sd);
  const bool need_shg = !sh_down_mm || (!side_stream && n > MM_MAX_TOKENS) ||
                        (f->recur && f->visit && recur_lora_on(f->recur, f->visit, Q4X_SITE_SH_DOWN));
  const bool ok = q4x_mat2(f, L->sh_gate, sff, b->shg, sff, L->sh_up, sff, b->shu, sff, D, b->mixed, D, n,
                           n <= MM_MAX_TOKENS) &&
                  q4x_lora(f, Q4X_SITE_SH_GATE, b->mixed, D, n, b->shg, sff) &&
                  q4x_lora(f, Q4X_SITE_SH_UP, b->mixed, D, n, b->shu, sff) &&
                  q4x_swiglu(b->shg, b->shu, (uint64_t)n * sff, need_shg ? b->shg : NULL, sw_side, f->st) &&
                  (side_stream && sh_down_mm
                       ? mm_run(q4x_type(f, L->sh_down), q4x_dev(f, L->sh_down), D, sff, b->x16b, n, b->sh, D, f->st)
                       : q4x_mat(f, L->sh_down, D, sff, b->shg, sff, n, b->sh, D, n <= MM_MAX_TOKENS)) &&
                  q4x_lora(f, Q4X_SITE_SH_DOWN, b->shg, sff, n, b->sh, D) &&
                  (!sh_ad || osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, sh_layer, b->sh, n, D, f->st)) &&
                  q4x_mat(f, L->sh_gate_inp, 1, D, b->mixed, D, n, b->sl, 1, false);
  f->st = f->s0;
  if (ok && side_stream)
  {
    if (hipEventRecord(f->e_out, f->s2) != hipSuccess)
      return false;
    f->moe_side = true;
  }
  return ok;
}

/* the step's tokens' rows already in b.ple_rows */
/* stream_ngram: the step's n tokens' rows (b.pin_rows', ple_heads a token) begun on the readers into the stage - once
   the last step's copy of it is done (ple_copied); a step that failed before its n-gram layer: its rows waited for first */
bool q4x_ple_issue(Q4xForward *f, uint32_t n)
{
  const GgufTensor *tab = f->w->ple_table;
  const uint64_t rb = tab->bytes / tab->dims[1];
  const uint32_t rows = n * (uint32_t)f->w->geo.ple_heads;
  if (!rowstream_wait(&f->ple_rs) || !gpu_event_wait(f->ple_copied, false)) /* (a failed step's batch first) */
    return false;
  for (uint32_t i = 0; i < rows; i++)
    f->ple_off[i] = tab->offset + (uint64_t)f->b.pin_rows[i] * rb;
  f->ple_rs.read = f->ple_read, f->ple_rs.fd = f->ple_fd, f->ple_rs.off = f->ple_off, f->ple_rs.stage = f->ple_stage;
  if (!rowstream_issue(&f->ple_rs, 0, rows, rb))
    return false;
  f->ple_n = rows;
  return true;
}

/* the n-gram table's rows of the n tokens: the held table's own, or (stream_ngram) the stage's - read for the step,
   copied in whole at its first part (sub-batch 0: b's views at their start), each part's in its view of ple_sbuf */
static bool ple_table_rows(Q4xForward *f, uint32_t n)
{
  const GgufTensor *tab = f->w->ple_table;
  Q4xBuf *b = &f->b;
  const uint64_t rb = tab->bytes / tab->dims[1];
  const uint32_t heads = (uint32_t)f->w->geo.ple_heads;
  if (!f->stream_ngram)
    return q4x_rows(TY(tab), q4x_dev(f, tab), rb, (uint32_t)tab->dims[0], b->ple_rows, n * heads, b->emb, f->s0);
  if (f->ple_rs.pending) /* (the step's first part: its rows waited for and copied in whole) */
  {
    if (!rowstream_wait(&f->ple_rs) ||
        hipMemcpyAsync(b->ple_sbuf, f->ple_stage, (uint64_t)f->ple_n * rb, hipMemcpyHostToDevice, f->s0) != hipSuccess ||
        hipEventRecord(f->ple_copied, f->s0) != hipSuccess)
      return false;
  }
  return q4x_rows(TY(tab), b->ple_sbuf, rb, (uint32_t)tab->dims[0], b->ple_iota, n * heads, b->emb, f->s0);
}

bool q4x_ple(Q4xForward *f, const Q4xRun *r, uint32_t runs, int l, uint32_t n)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xLayer *L = &f->w->layer[l];
  Q4xBuf *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc, hd = hc * D;
  bool ok = ple_table_rows(f, n) &&
         q4x_mat2(f, L->ple_key, hd, b->key, hd, L->ple_value, D, b->val, D, D, b->emb, D, n, false) &&
         osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ENGRAM, l, b->val, n, D, f->s0) &&
         q4x_ple_gate_norm(b->key, b->h, b->val, q4x_fv(f, L->ple_norm_key), q4x_fv(f, L->ple_norm_query),
                           q4x_fv(f, L->ple_norm_conv), n, hc, D, g->rms_eps, NULL, b->gated, b->nrm, f->s0);
  Q4xConvRun cr[Q4X_MAX_RUNS];
  for (uint32_t i = 0; i < runs; i++) /* a sequence's conv history over its own tokens */
  {
    const uint64_t t0 = r[i].t0 * (uint64_t)hd;
    cr[i] = (Q4xConvRun){b->nrm + t0, r[i].s->ple_hist, b->conv + t0, r[i].n, r[i].s->cur};
  }
  return ok &&
         q4x_conv_runs(cr, runs, hd, (uint32_t)g->ple_conv, (uint32_t)g->ple_ngram,
                       f->ple_conv_f32 ? f->ple_conv_f32 : q4x_fv(f, L->ple_conv), Q4X_SLOTS, f->s0) &&
         q4x_add2(b->h, b->gated, b->conv, (uint64_t)n * hd, f->s0);
}
