#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/ds4/ahead.h"
#include "ds4_impl.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/model/moe_route.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/err.h"

static int cmp_u64(const void *a, const void *b)
{
  const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

/* a matrix's GPU entries past each distinct expert's first nq[j] x NPU_TOKENS rows (the NPU's: forward_npu), in parts
   of MM_MAX_TOKENS sorted as the layer's (count, expert, part); nmat matrices' tables a part (gate and up share their
   rows), x at its slots' xs, y at its rows' ys. the host's count (group()'s tiles) and the device's tables */
typedef struct Rest
{
  const void **dtab;
  int32_t *cnt, *dcnt;
  uint32_t n, *dx, *dy;
} Rest;

static Rest rest_entries(MoeStage *c, uint32_t nd, const int32_t *cnt_j, const uint32_t *nq, const void *const *w0,
                         const void *const *w1, uint32_t nmat, const uint32_t *slot0, const uint32_t *base, uint32_t xs,
                         uint32_t ys)
{
  uint64_t key[OPS_MAX_EXPERTS + FWD_MAX_STEP * OPS_MAX_TOPK / MM_MAX_TOKENS];
  Rest r = {0};
  for (uint32_t j = 0; j < nd; j++)
    for (uint32_t q = 0, from = nq[j] * NPU_TOKENS; from + q * MM_MAX_TOKENS < (uint32_t)cnt_j[j]; q++)
    {
      const uint32_t left = (uint32_t)cnt_j[j] - from - q * MM_MAX_TOKENS;
      key[r.n++] = (uint64_t)(left < MM_MAX_TOKENS ? left : MM_MAX_TOKENS) << 40 | (uint64_t)j << 16 | q;
    }
  qsort(key, r.n, sizeof *key, cmp_u64);
  const uint32_t room = r.n ? r.n : 1;
  const void **tab = moe_stage_carve(c, nmat * room * sizeof *tab, (void **)&r.dtab);
  uint32_t *x, *y;
  r.cnt = moe_stage_carve(c, room * 4, (void **)&r.dcnt);
  x = moe_stage_carve(c, room * 4, (void **)&r.dx), y = moe_stage_carve(c, room * 4, (void **)&r.dy);
  if (!tab || !r.cnt || !x || !y) /* the staging buffer overflowed: r.cnt NULL, the caller's refusal (never n == 0) */
    return (Rest){0};
  for (uint32_t p = 0; p < r.n; p++)
  {
    const uint32_t j = (uint32_t)(key[p] >> 16 & 0xFFFFFF), q = (uint32_t)(key[p] & 0xFFFF);
    const uint32_t at = nq[j] * NPU_TOKENS + q * MM_MAX_TOKENS;
    tab[p] = w0[j], r.cnt[p] = (int32_t)(key[p] >> 40);
    if (nmat > 1)
      tab[r.n + p] = w1[j];
    x[p] = (slot0[j] + at) * xs, y[p] = (base[j] + at) * ys;
  }
  return r;
}

static inline bool xf_x16_fits(const Forward *f, uint32_t n)
{
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  return n <= MM_X16_ROWS_MAX && n16 * (uint64_t)f->g->n_embd * 2u <= f->x16_bytes;
}

/* the shared expert, batched, into its own buffers: queued before the router's result is read, so the GPU has it to
   do while the host pins the routed ones (or on side stream s2 overlapped with GPU-routed whole decode) */
static bool shared_on(Forward *f, int l, void *stream)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t D = g->n_embd, FF = g->expert_ff, n = f->n;
  const uint32_t shg_ty = fwd_type(f, L->sh_gate), shu_ty = fwd_type(f, L->sh_up), shd_ty = fwd_type(f, L->sh_down);
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  /* Prompt-sized shared expert: fuse sh_gate + sh_up + SwiGLU directly from tiled x16(b->xf) into b->xe16 (free
     before routed experts run), avoiding F32 b->sga/b->sup round-trips and leaving b->x16 intact for routed experts */
  if (!stream && !f->probe && n > MM_BATCH_TOKENS && xf_x16_fits(f, n) && n16 * FF * 2u <= f->xe16_bytes &&
      !fwd_lora_on(f, DS4_SITE_SH_GATE) && !fwd_lora_on(f, DS4_SITE_SH_UP) && !fwd_lora_on(f, DS4_SITE_SH_DOWN) &&
      shg_ty == shu_ty && mm_swiglu_x16_ok(shg_ty, FF, D) && fwd_mm_takes(shd_ty, D, FF))
  {
    const bool ok = (f->xf_x16 || mm_x16_whole(b->xf, D, n, D, b->x16, f->ovf_dev, NULL)) &&
                    mm_tokens_swiglu_x16(shg_ty, fwd_dev(f, L->sh_gate), fwd_dev(f, L->sh_up), FF, D, b->x16, n,
                                         g->clamp_shexp[l], b->xe16, f->ovf_dev, NULL) &&
                    mm_tokens_x16(shd_ty, fwd_dev(f, L->sh_down), D, b->sye, D, NULL, 0, NULL, 0, FF, b->xe16, n, NULL) &&
                    (!(f->ad.sites & OSMOS_ADAPTER_FFN_SHEXP) ||
                     osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, b->sye, n, D, NULL));
    if (ok)
      f->xf_x16 = true;
    return ok;
  }
  /* the swiglu writes the down's x16 (--int4's: only for a down that reads it) */
  const bool fits = n <= MM_MAX_TOKENS && (!f->int4 || fwd_mm_takes(shd_ty, D, FF));
  const bool drop_shh = fits && !f->probe && !fwd_lora_on(f, DS4_SITE_SH_DOWN) && fwd_mm_takes(shd_ty, D, FF);
  /* the input's x16 the FFN's mix wrote (f->xf_x16; the router's and the guess's matrices, between, read F32 - or
     write this same x16 of xf). a looped visit's adapter (fwd_lora_at: nothing on a stock one) onto w1's and w3's before
     the SwiGLU, w2's onto the output */
  const bool ok = fwd_mat2_on(f, L->sh_gate, fwd_dev(f, L->sh_gate), FF, b->sga, FF, L->sh_up, fwd_dev(f, L->sh_up), FF,
                              b->sup, FF, D, b->xf, D, n, f->xf_x16, stream) &&
                  fwd_lora_at(f, DS4_SITE_SH_GATE, b->xf, D, NULL, n, b->sga, FF, stream) &&
                  fwd_lora_at(f, DS4_SITE_SH_UP, b->xf, D, NULL, n, b->sup, FF, stream) &&
                  (fits ? ops_swiglu_x16(b->sga, b->sup, FF, g->clamp_shexp[l], NULL, n, drop_shh ? NULL : b->shh,
                                         b->x16, f->ovf_dev, stream)
                        : ops_swiglu(b->sga, b->sup, FF, g->clamp_shexp[l], NULL, n, b->shh, stream)) &&
                  fwd_mat_ready_on(f, L->sh_down, fwd_dev(f, L->sh_down), D, FF, b->shh, FF, n, b->sye, D, fits,
                                   stream) &&
                  fwd_lora_at(f, DS4_SITE_SH_DOWN, b->shh, FF, NULL, n, b->sye, D, stream) &&
                  (!(f->ad.sites & OSMOS_ADAPTER_FFN_SHEXP) ||
                   osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_FFN, l, b->sye, n, D, stream));
  f->xf_x16 = false; /* fallback overwrites b->x16 with shh's f16 (or partial chunks of xf) */
  return ok;
}

static bool shared(Forward *f, int l) { return shared_on(f, l, NULL); }

/* the next layer's experts a prompt's step will pick read into the stream while this one runs (a decode's few would
   make the reads waste): the union of the next router's picks for its tokens (fwd_guess_queue's; ahead.h) - not every
   expert of the layer, many of which it never picks. those read and not picked are stale once the next layer is past
   (pool_now): the first to go */
static void prefetch(Forward *f, int l, uint32_t picks)
{
  const uint32_t E = (uint32_t)f->g->n_experts;
  if (picks < E || !f->mem || membrane_whole(f->mem))
    return;
  const uint32_t next = (uint32_t)(f->next % f->n_layers) * E; /* the next visit's (the loop's: maybe its core's first) */
  bool named[OPS_MAX_EXPERTS];
  if (fwd_prompt_ahead(f, l)) /* the experts the next router picks for these tokens (fwd_guess_queue's), not all */
  {
    const uint32_t pk = (uint32_t)f->g->n_used < FWD_GUESS_K ? (uint32_t)f->g->n_used : FWD_GUESS_K;
    ahead_union(f->r_guess, f->n, pk, pk, E, named);
  }
  else /* the last layer's: the next step's first, no guess for it */
    for (uint32_t e = 0; e < E; e++)
      named[e] = true;
  for (uint32_t e = 0; e < E; e++)
    if (named[e])
      membrane_ahead(f->mem, next + e);
}

/* whole-resident GPU-routed decode (zero host syncs, bit-exact with fwd_lane_experts): shared expert overlapped on side
   stream s2 (disjoint buffers: b->x16/sga/sup/shh/sye vs router F32 & q8 lane_xq/ga/upr/hh/ye), fused router + table
   build via route_tok_scored_picks (fail-closed on NULL pruned entries via f->ovf_dev[1]), q8_experts by_count, and
   ascending-expert-id gather sum */
static bool fwd_moe_whole_small(Forward *f, int l, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, FF = (uint32_t)g->expert_ff, E = (uint32_t)g->n_experts,
                 K = (uint32_t)g->n_used, n = f->n, P = n * K;
  const uint32_t chunk = q8_decode_chunk(n);
  MoeStage c = {f->r_up, (uint8_t *)b->up, 0, f->up_cap};
  int32_t *dgidx, *dsidx, *dcnt, *dxrow;
  const void **dwptr;
  if (!moe_stage_carve(&c, (uint64_t)P * 4, (void **)&dgidx) ||
      !moe_stage_carve(&c, (uint64_t)P * 4, (void **)&dsidx) ||
      !moe_stage_carve(&c, (uint64_t)P * 4, (void **)&dcnt) ||
      !moe_stage_carve(&c, (uint64_t)P * 4, (void **)&dxrow) ||
      !moe_stage_carve(&c, 3ull * P * sizeof *dwptr, (void **)&dwptr))
    return osmos_fail(err, "the experts' staging buffer overflowed");
  const void *const *tab = f->exp_tab + (uint64_t)l * 3 * E;
  const bool side = f->s2 && n <= 2 && !fwd_mm_takes(fwd_type(f, L->router), E, D);
  bool ok = true;
  if (side)
    ok = hipEventRecord(f->e_sh_in, NULL) == hipSuccess &&
         hipStreamWaitEvent(f->s2, f->e_sh_in, 0) == hipSuccess &&
         shared_on(f, l, f->s2) &&
         hipEventRecord(f->e_sh_out, f->s2) == hipSuccess;
  else
    ok = shared_on(f, l, NULL);
  ok = ok && fwd_mat(f, L->router, fwd_dev(f, L->router), E, D, b->xf, D, n, b->logits, E);
  const uint32_t E_live = f->keep ? f->keep : E;
  const bool fuse_h = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, D, FF, Q8_ACT_LANE);
  const Q8Experts q8 = {.gate_type = L->exp_gate->type, .up_type = L->exp_up->type, .down_type = L->exp_down->type,
                        .wg = dwptr, .wu = dwptr + P, .wd = dwptr + 2 * (uint64_t)P, .cnt = dcnt, .xrow = dxrow,
                        .xin = dgidx, .n = P, .max_cnt = chunk, .max_entries = route_tok_max_entries(P, E_live, chunk),
                        .by_count = true, .d = D, .ff = FF, .x = f->xf_q8 ? NULL : b->xf, .x_rows = n,
                        .xq = f->lane_xq, .xqd = f->lane_xqd, .scale = b->rwp, .lim = g->clamp_exp[l],
                        .ga = b->ga, .up = b->upr, .h = fuse_h ? NULL : b->hh, .h_rows = P, .hq = f->lane_q,
                        .hqd = f->lane_qd, .y = b->ye};
  ok = ok &&
       route_tok_scored_picks(b->logits, (const float *)fwd_dev(f, L->router_bias), n, K, E, g->expert_scale,
                              OPS_SCORE_SQRT_SOFTPLUS, chunk, tab, b->ridx, b->rw, dgidx, dsidx, b->rwp, dcnt, dxrow,
                              dwptr, f->ovf_dev + 1, f->picks_d + (uint64_t)l * E, NULL) &&
       q8_experts(&q8, NULL) &&
       (!side || hipStreamWaitEvent(NULL, f->e_sh_out, 0) == hipSuccess) &&
       ops_gather_sum_add_asc(b->moe, b->ye, dsidx, K, n, D, b->sye, NULL);
  return ok || osmos_fail(err, "a GPU call failed (the whole-resident decode experts)");
}

/* whole-resident GPU-routed prefill (zero host syncs, bit-exact with host fwd_moe): q4x_expert_tiles (fail-closed on
   NULL pruned entries via f->ovf_dev[1]) + mm_group_tile_runs + ascending-expert-id gather sum */
static bool fwd_moe_whole_large(Forward *f, int l, bool *fell_back, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, FF = (uint32_t)g->expert_ff, E = (uint32_t)g->n_experts,
                 K = (uint32_t)g->n_used, n = f->n, P = n * K;
  const uint32_t E_live = f->keep ? f->keep : E;
  Q4xExpertBounds bd;
  q4x_expert_bounds(P, E_live, &bd);
  MoeStage c = {f->r_up, (uint8_t *)b->up, 0, f->up_cap};
  int32_t *dwhere = NULL;
  Q4xExpertTiles et = {0};
  if (bd.slots > FWD_MAX_SLOTS((uint64_t)f->max_tokens * K, E) ||
      !moe_stage_carve(&c, (uint64_t)P * 4, (void **)&dwhere) ||
      !moe_stage_carve_tiles(&c, &bd, E, &et))
  {
    *fell_back = true;
    return true;
  }
  et.where = dwhere;
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
    et.tab[j] = f->exp_tab + ((uint64_t)l * Q4X_GROUP_TENSORS + (uint64_t)j) * E;
  et.fault = f->ovf_dev + 1;
  et.picks = f->picks_d + (uint64_t)l * E;
  et.max_live = f->keep;
  bool ok = shared_on(f, l, NULL);
  const uint32_t r_ty = fwd_type(f, L->router);
  const bool r_mm = fwd_mm_takes(r_ty, E, D);
  if (ok)
  {
    if (f->xf_x16 && r_mm)
      ok = mm_tokens_x16(r_ty, fwd_dev(f, L->router), E, b->logits, E, NULL, 0, NULL, 0, D, b->x16, n, NULL);
    else
    {
      ok = fwd_mat(f, L->router, fwd_dev(f, L->router), E, D, b->xf, D, n, b->logits, E);
      if (r_mm)
        f->xf_x16 = false;
    }
  }
  ok = ok &&
       ops_router(b->logits, (const float *)fwd_dev(f, L->router_bias), E, K, g->expert_scale, n, b->ridx, b->rw, NULL) &&
       q4x_expert_tiles(b->ridx, P, K, E, D, FF, &et, NULL) &&
       hy4_scatter_f32(b->rwp, b->rw, et.where, P, NULL);
  /* Fused group_gemm_swiglu<2,2,2,4> wins decisively once experts average > 64 tokens (n > 4*MM_TILE); below that
     crossover (e.g. E=384 at 4K or E=252 at 2K), unfused 4-wave group_ct<4> on contiguous xe16 is faster */
  const bool fused_gu = !f->probe && P > E_live * (4u * MM_TILE) && xf_x16_fits(f, n) &&
                        L->exp_gate->type == L->exp_up->type && mm_group_swiglu_ok(L->exp_gate->type, FF, D);
  if (ok && fused_gu)
    ok = (f->xf_x16 || mm_x16_whole(b->xf, D, n, D, b->x16, f->ovf_dev, NULL)) &&
         mm_group_tile_runs_swiglu(L->exp_gate->type, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS,
                                   n, FF, D, b->x16, et.xg, et.gidx, b->rwp, et.yg, g->clamp_exp[l], b->xe16,
                                   f->ovf_dev, NULL);
  else if (ok)
    ok = mm_x16_rows(b->xf, D, et.gidx, bd.slots, D, b->xe16, f->ovf_dev, NULL) &&
         mm_group_tile_runs(L->exp_gate->type, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, FF, D, b->xe16,
                            et.xg, b->ga, et.yg, NULL) &&
         mm_group_tile_runs(L->exp_up->type, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, FF, D, b->xe16,
                            et.xg, b->upr, et.yg, NULL) &&
         ops_swiglu_x16_rows(b->ga, b->upr, FF, g->clamp_exp[l], b->rwp, et.hidx, bd.slots, b->xe16, f->ovf_dev, NULL);
  ok = ok &&
       mm_group_tile_runs(L->exp_down->type, et.ptr[2], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, n, D, FF, b->xe16,
                          et.xd, b->ye, et.yd, NULL) &&
       ops_gather_sum_add_asc(b->moe, b->ye, et.where, K, n, D, b->sye, NULL);
  return ok || osmos_fail(err, "a GPU call failed (the whole-resident prompt experts)");
}

/* whole-resident W4A4 routed experts (0-ULP unified across M = 1..max_tokens, zero host syncs) */
static bool fwd_moe_w4a4(Forward *f, int l, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, FF = (uint32_t)g->expert_ff, E = (uint32_t)g->n_experts,
                 K = (uint32_t)g->n_used, n = f->n, P = n * K;
  const uint32_t chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
  const uint32_t max_ent = w4a4_route_max_entries(P, E, chunk);
  MoeStage c = {f->r_up, (uint8_t *)b->up, 0, f->up_cap};
  int32_t *dgidx, *dsidx, *dcnt, *dxrow;
  const void **dwptr;
  if (!moe_stage_carve(&c, (uint64_t)P * 4, (void **)&dgidx) ||
      !moe_stage_carve(&c, (uint64_t)P * 4, (void **)&dsidx) ||
      !moe_stage_carve(&c, (uint64_t)max_ent * 4, (void **)&dcnt) ||
      !moe_stage_carve(&c, (uint64_t)max_ent * 4, (void **)&dxrow) ||
      !moe_stage_carve(&c, 3ull * max_ent * sizeof *dwptr, (void **)&dwptr))
    return osmos_fail(err, "the experts' staging buffer overflowed");
  const void *const *tab = f->exp_tab + (uint64_t)l * 3 * E;
  const bool side = f->s2 && n <= 2 && !f->probe && !fwd_mm_takes(fwd_type(f, L->router), E, D);
  bool ok = true;
  if (side)
    ok = hipEventRecord(f->e_sh_in, NULL) == hipSuccess &&
         hipStreamWaitEvent(f->s2, f->e_sh_in, 0) == hipSuccess &&
         shared_on(f, l, f->s2) &&
         hipEventRecord(f->e_sh_out, f->s2) == hipSuccess;
  else
    ok = shared_on(f, l, NULL);
  ok = ok && fwd_mat(f, L->router, fwd_dev(f, L->router), E, D, b->xf, D, n, b->logits, E);
  if (ok && f->probe)
    fwd_probe(f, "router_logits", l, f->at, b->logits, (uint64_t)n * E, false);
  ok = ok && ops_router(b->logits, (const float *)fwd_dev(f, L->router_bias), E, K, g->expert_scale, n, b->ridx, b->rw,
                        NULL);
  if (ok && f->probe)
  {
    fwd_probe(f, "route_idx", l, f->at, b->ridx, P, true);
    fwd_probe(f, "route_w", l, f->at, b->rw, P, false);
  }
  const W4a4Act x_act = {f->w4_x_q, f->w4_x_sx, D, f->max_tokens};
  const W4a4Act h_act = {f->w4_moe_q, f->w4_moe_sx, FF, f->max_tokens * K};
  ok = ok &&
       w4a4_route(b->ridx, b->rw, n, K, E, chunk, tab, NULL, dgidx, dsidx, b->rwp, NULL, NULL, dcnt, dxrow, dwptr,
                  f->ovf_dev + 1, f->picks_d + (uint64_t)l * E, NULL) &&
       w4a4_quant_x(b->xf, D, n, D, &x_act, NULL) &&
       w4a4_group_gate_up_swiglu(dwptr, dwptr + max_ent, dcnt, dxrow, dgidx, max_ent, chunk, FF, D, &x_act,
                                 g->clamp_exp[l], b->rwp, &h_act, NULL) &&
       w4a4_group(dwptr + 2 * (uint64_t)max_ent, dcnt, dxrow, NULL, max_ent, chunk, D, FF, &h_act, b->ye, D, NULL) &&
       (!side || hipStreamWaitEvent(NULL, f->e_sh_out, 0) == hipSuccess) &&
       ops_gather_sum_add_asc(b->moe, b->ye, dsidx, K, n, D, b->sye, NULL);
  if (ok && f->probe)
    fwd_probe(f, "moe_out", l, f->at, b->moe, (uint64_t)n * D, false);
  return ok || osmos_fail(err, "a GPU call failed (the int4 routed experts)");
}

/* the routed experts: each distinct one resident or held in the pool (their reads at once) and read once for
   all the tokens routed to it - gate, up, swiglu (each pair its weight, before the down projection, as ref.py) and
   down, a launch each (mm_group); each token's summed in ascending expert id (ref.py's index_add order), the shared
   expert last. nothing here waits for the GPU but the routing event; the experts are held for the layer's every
   sub-batch and released at the next layer's routing event (or the step's end), when the stream is past them */
bool fwd_moe(Forward *f, int l, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t D = g->n_embd, FF = g->expert_ff, E = g->n_experts, K = g->n_used, n = f->n, P = n * K;
  if (f->w4a4_experts)
    return fwd_moe_w4a4(f, l, err);
  const bool host_staged = ledger_is_discrete(f->ledger) && f->mem && f->stage_ring.slab_bytes > 0;
  if (f->whole && !f->probe && !host_staged)
  {
    if (!f->cpu && fwd_small(f, P) && fwd_lane_q8(f, l))
      return fwd_moe_whole_small(f, l, err);
    if (!fwd_small(f, P) && !f->npu)
    {
      bool fell_back = false;
      const bool ok = fwd_moe_whole_large(f, l, &fell_back, err);
      if (!fell_back)
        return ok;
    }
  }
  bool ok = fwd_mat(f, L->router, fwd_dev(f, L->router), E, D, b->xf, D, n, b->logits, E);
  if (ok)
    fwd_probe(f, "router_logits", l, f->at, b->logits, (uint64_t)n * E, false);
  /* the picks to the host and marked, then the shared expert queued: the GPU runs it while the host waits. the router
     writes them into the host's mapped r_ids (the routing event covers the kernel); a probe's into ridx, copied */
  /* a quantized router or guess router running fwd_mat on n > MM_MAX_TOKENS overwrites b->x16 with partial chunks */
  const bool router_clobbers =
      fwd_mm_takes(fwd_type(f, L->router), E, D) ||
      (f->mem && !membrane_whole(f->mem) && f->next < f->n_layers &&
       fwd_mm_takes(fwd_type(f, f->w->layer[f->next].router), E, D));
  ok = ok && ops_router(b->logits, (const float *)fwd_dev(f, L->router_bias), E, K, g->expert_scale, n,
                        f->probe ? b->ridx : f->r_ids_dev, b->rw, NULL) &&
       (!f->probe ||
        hipMemcpyAsync(f->r_ids, b->ridx, P * sizeof(int32_t), hipMemcpyDeviceToHost, NULL) == hipSuccess) &&
       (!f->cpu || !fwd_small(f, P) || /* the CPU lane's: the step's FFN inputs and weights, with the picks */
        (hipMemcpyAsync(f->cpu_xf, b->xf, (uint64_t)n * D * sizeof(float), hipMemcpyDeviceToHost, NULL) ==
             hipSuccess &&
         hipMemcpyAsync(f->cpu_rw, b->rw, P * sizeof(float), hipMemcpyDeviceToHost, NULL) == hipSuccess)) &&
       fwd_guess_queue(f, l) && hipEventRecord(f->routed, NULL) == hipSuccess;
  if (router_clobbers)
    f->xf_x16 = false;
  ok = ok && shared(f, l) && fwd_wait(f, f->routed);
  if (!ok)
    return osmos_fail(err, "a GPU call failed (the router, the shared expert)");
  /* the stream is past the last layer's experts (the router came after them): the visit ends their holds */
  if (f->mem && !membrane_visit(f->mem, (uint32_t)l, P >= E, err))
    return false;
  const int32_t *ids = f->r_ids;
  if (f->mem)
    for (uint32_t m = 0; l && P < E && m < P; m++) /* a small step's picks scored against its last layer's guess */
      if (ids[m] >= 0 && (uint32_t)ids[m] < E)
        membrane_score(f->mem, (uint32_t)l * E + (uint32_t)ids[m]);
  fwd_probe(f, "route_idx", l, f->at, b->ridx, P, true);
  fwd_probe(f, "route_w", l, f->at, b->rw, P, false);
  /* the distinct experts in ascending id (moe_route), each with its pairs (in token order: at most one a token): an
     expert's rows start .. start + count, its slots those tokens; one launch of mm_group reads each once for all of
     its tokens */
  uint32_t at[OPS_MAX_EXPERTS + 1], rexp[OPS_MAX_EXPERTS], rcnt[OPS_MAX_EXPERTS];
  MoeRoute rt = {f->m_by, f->m_row, rexp, f->m_base, rcnt, f->m_slot0, f->m_gidx, f->m_hidx, at, 0, 0};
  if (E > OPS_MAX_EXPERTS || !moe_route(ids, P, K, E, MM_TILE, &rt))
    return osmos_fail(err, "the router picked an expert the model does not have");
  for (uint32_t m = 0; m < P; m++)
    f->picks[(uint32_t)l * E + (uint32_t)ids[m]]++;
  const uint32_t nd = rt.runs, slots = rt.slots, *base = rt.start, *slot0 = rt.slot0, *row_of = rt.row;
  uint32_t unit_of[OPS_MAX_EXPERTS];
  uint32_t ram_cand[OPS_MAX_EXPERTS], n_ram = 0, n_cold = 0;
  bool gpu_ram[OPS_MAX_EXPERTS] = {false};
  uint64_t cold_bytes = 0;
  for (uint32_t j = 0; j < nd; j++)
  {
    const uint32_t unit = (uint32_t)l * E + rt.expert[j];
    unit_of[j] = unit;
    if (fwd_vram_ready(f, unit, NULL))
    {
      if (P < E)
        f->look_in_pool[rt.expert[j]] = true;
      continue;
    }
    if (P < E)
    {
      const bool in_p = membrane_in_pool(f->mem, unit);
      f->look_in_pool[rt.expert[j]] = in_p;
      if (!in_p && !membrane_was_guessed(f->mem, unit))
        cold_bytes += pool_unit_bytes(&f->units[unit], 0);
    }
    if (fwd_cpu_takes(f, unit, P))
      ram_cand[n_ram++] = j;
    else if (f->mem && !membrane_in_memory(f->mem, unit))
      n_cold++;
  }
  /* Discrete Tier-1 RAM CPU+GPU co-scheduling: GPU finishes Tier-0 VRAM experts (~1.5 ms/step) long before the CPU
     lane finishes all Tier-1 RAM experts (~25-41 ms/step). Handing ~20% of highest-token-reuse Tier-1 RAM experts
     (minus any cold NVMe experts already keeping GPU busy) to Ds4StageRing overlaps PCIe DMA + GPU compute with CPU
     AVX-512 at strict 0-ULP (measured on 2x5090 ud-q2_k_xl: 0% -> 20.3, 20% -> 21.0, 33% -> 19.7 tok/s). */
  enum { DS4_GPU_RAM_PCT = 20u };
  if (fwd_small(f, P) && f->cpu && host_staged && n_ram >= 2u)
  {
    int n_gpu = (int)((n_ram * DS4_GPU_RAM_PCT + 50u) / 100u) - (int)n_cold;
    if (n_gpu > 0)
    {
      if ((uint32_t)n_gpu >= n_ram)
        n_gpu = (int)n_ram - 1;
      /* Deterministic descending rt.count[j] sort (tie-break ascending j == ascending expert id) for max PCIe reuse */
      for (uint32_t a = 1; a < n_ram; a++)
      {
        const uint32_t vj = ram_cand[a], vc = rt.count[vj];
        uint32_t c = a;
        while (c > 0 && (rt.count[ram_cand[c - 1]] < vc ||
                         (rt.count[ram_cand[c - 1]] == vc && ram_cand[c - 1] > vj)))
          ram_cand[c] = ram_cand[c - 1], c--;
        ram_cand[c] = vj;
      }
      for (int k = 0; k < n_gpu; k++)
        gpu_ram[ram_cand[k]] = true;
    }
  }
  for (uint32_t j = 0; j < nd; j++)
  {
    const uint32_t unit = unit_of[j];
    if (fwd_vram_ready(f, unit, NULL))
      continue;
    if (!gpu_ram[j] && fwd_cpu_takes(f, unit, P))
    {
      f->on_cpu[unit] = membrane_clock(f->mem);
      if (membrane_in_memory(f->mem, unit))
      {
        if (!membrane_hold(f->mem, unit, err))
          return false;
      }
      else
        (void)membrane_begin(f->mem, unit);
    }
    else if (!membrane_hold(f->mem, unit, err)) /* once for the sub-batches */
      return false;
  }
  if (f->mem && P < E && !membrane_drop_stale(f->mem, err))
    return false;
  /* early guess issue: queue layer l+1's top-K guesses immediately behind layer l's INT_MAX demand reads so idle
     NVMe workers fill tail bubbles while layer l's experts run; when unguessed cold demand bytes trigger stall-time GPU
     lookahead, fwd_lane_experts issues refined layer l+1 guesses as soon as lookahead finishes mid-stall */
  const bool will_look = fwd_small(f, P) && fwd_lookahead_ready(f, l, P, cold_bytes);
  const bool early_guess = P < E && f->next != l && !will_look;
  if (early_guess)
    fwd_guess_want(f, l);
  prefetch(f, l, P);
  if (fwd_small(f, P)) /* the lane's small step: every expert in the matvec's order (hip_ds4_lane.c) */
  {
    if (!fwd_lane_experts(f, l, ids, P, will_look, err))
      return false;
    if (f->mem)
    {
      membrane_settle(f->mem);
      if (!membrane_commit(f->mem, err))
        return false;
    }
    if (!early_guess && !will_look)
      fwd_guess_want(f, l);
    fwd_probe(f, "moe_out", l, f->at, b->moe, (uint64_t)n * D, false);
    return true;
  }
  uint32_t ne = 0; /* the tables' entries: an expert a part of at most MM_MAX_TOKENS of its pairs (mm_group's) */
  for (uint32_t j = 0; j < nd; j++)
    ne += (rt.count[j] + MM_MAX_TOKENS - 1) / MM_MAX_TOKENS;
  /* the layer's tables, carved from one pinned region and sent in one copy */
  MoeStage c = {f->r_up, (uint8_t *)b->up, 0, f->up_cap};
  const void **tab, **dtab;
  int32_t *cnt, *order, *gidx, *hidx, *pidx, *dcnt, *dorder, *dgidx, *dhidx, *dpidx;
  uint32_t *xg, *yg, *xd, *yd, *dxg, *dyg, *dxd, *dyd;
  tab = moe_stage_carve(&c, 3 * ne * sizeof *tab, (void **)&dtab);
  cnt = moe_stage_carve(&c, ne * 4, (void **)&dcnt);
  order = moe_stage_carve(&c, P * 4, (void **)&dorder);
  pidx = moe_stage_carve(&c, P * 4, (void **)&dpidx);
  /* an expert's slots: its tokens, padded to whole tiles - at most P + (MM_TILE - 1) an expert */
  gidx = moe_stage_carve(&c, slots * 4, (void **)&dgidx);
  hidx = moe_stage_carve(&c, slots * 4, (void **)&dhidx);
  xg = moe_stage_carve(&c, ne * 4, (void **)&dxg);
  yg = moe_stage_carve(&c, ne * 4, (void **)&dyg);
  xd = moe_stage_carve(&c, ne * 4, (void **)&dxd);
  yd = moe_stage_carve(&c, ne * 4, (void **)&dyd);
  if (!tab || !cnt || !order || !pidx || !gidx || !hidx || !xg || !yg || !xd || !yd)
    return osmos_fail(err, "the experts' staging buffer overflowed");
  memcpy(gidx, rt.gidx, slots * 4), memcpy(hidx, rt.hidx, slots * 4);
  for (uint32_t r = 0; r < P; r++)
    pidx[r] = (int32_t)rt.by[r];
  /* the entries (an expert's parts of MM_MAX_TOKENS: its slots and rows from part q's first) in ascending count,
     then expert, then part: group()'s runs of the same column tiles contiguous */
  int32_t cnt_j[OPS_MAX_EXPERTS];
  for (uint32_t j = 0; j < nd; j++)
    cnt_j[j] = (int32_t)rt.count[j];
  /* the NPU's parts (forward_npu): statically assigned experts (npu_owns_expert) — all their full and partial parts
     go to the NPU where it has the layer's kernel (npu_gu / npu_dn); non-NPU experts go to the GPU via rest_entries */
  const uint32_t takes = fwd_npu_layer(f, l, P);
  const bool npu_gu = takes & 1, npu_dn = takes & 2;
  uint32_t nq[OPS_MAX_EXPERTS], parts = takes ? fwd_npu_pick(f, rt.expert, cnt_j, nd, nq) : 0;
  /* Discrete-GPU wave-pipelined VRAM staging ring: Wave 0 (Tier-0 VRAM) -> Wave 1 (Tier-1 pinned RAM staged at
     ~56 GB/s PCIe DMA overlapped with compute) -> Wave 2 (Tier-2 cold NVMe experts staged as they land).
     0-ULP identical to direct mm_group_runs; avoids 6.7 GB/s zero-copy PCIe GEMM bottleneck (~8.4x faster!). */
  if (ok && f->stage_ring.slab_bytes > 0 && !parts && nd > 0)
  {
    MoeStage sc = {f->r_up, (uint8_t *)b->up, 0, f->up_cap};
    int32_t *s_order, *s_pidx, *sd_order, *sd_pidx;
    s_order = moe_stage_carve(&sc, (uint64_t)P * 4, (void **)&sd_order);
    s_pidx = moe_stage_carve(&sc, (uint64_t)P * 4, (void **)&sd_pidx);
    if (!s_order || !s_pidx)
      return osmos_fail(err, "the experts' staging buffer overflowed");
    for (uint32_t r = 0; r < P; r++)
      s_pidx[r] = (int32_t)rt.by[r], s_order[r] = (int32_t)row_of[r];
    ok = fwd_put_async(b->up, f->r_up, sc.used) && ops_gather_rows(b->rwp, b->rw, sd_pidx, P, 1, NULL);

    const PoolUnit *u0 = &f->units[unit_of[0]];
    const Ds4StageJob job = {
        .q_gate = L->exp_gate->type,
        .q_up = L->exp_up->type,
        .q_down = L->exp_down->type,
        .D = D,
        .FF = FF,
        .clamp = g->clamp_exp[l],
        .g_bytes = u0->part[0].bytes,
        .u_bytes = u0->part[1].bytes,
        .d_bytes = u0->part[2].bytes,
        .xf = b->xf,
        .rwp = b->rwp,
        .xe16 = b->xe16,
        .ga = b->ga,
        .upr = b->upr,
        .ye = b->ye,
        .ovf = f->ovf_dev,
        .gidx = rt.gidx,
        .hidx = rt.hidx,
        .base = base,
        .slot0 = slot0,
        .cnt = cnt_j,
    };

    uint32_t w0_idx[OPS_MAX_EXPERTS], w1_idx[OPS_MAX_EXPERTS], w2_idx[OPS_MAX_EXPERTS];
    const void *w0_g[OPS_MAX_EXPERTS], *w0_u[OPS_MAX_EXPERTS], *w0_d[OPS_MAX_EXPERTS];
    const void *w1_g[OPS_MAX_EXPERTS], *w1_u[OPS_MAX_EXPERTS], *w1_d[OPS_MAX_EXPERTS];
    uint32_t n_w0 = 0, n_w1 = 0, n_w2 = 0;
    for (uint32_t j = 0; ok && j < nd; j++)
    {
      const void *ex[POOL_PARTS];
      if (fwd_vram_ready(f, unit_of[j], ex))
        w0_idx[n_w0] = j, w0_g[n_w0] = ex[0], w0_u[n_w0] = ex[1], w0_d[n_w0] = ex[2], n_w0++;
      else if (f->mem && membrane_ready(f->mem, unit_of[j], ex))
        w1_idx[n_w1] = j, w1_g[n_w1] = ex[0], w1_u[n_w1] = ex[1], w1_d[n_w1] = ex[2], n_w1++;
      else
        w2_idx[n_w2++] = j;
    }
    if (ok && n_w0)
      ok = ds4_stage_ring_run(&f->stage_ring, &job, w0_idx, w0_g, w0_u, w0_d, n_w0, false, NULL, err);
    if (ok && n_w1)
      ok = ds4_stage_ring_run(&f->stage_ring, &job, w1_idx, w1_g, w1_u, w1_d, n_w1, true, NULL, err);

    while (ok && n_w2 > 0)
    {
      if (!membrane_pump(f->mem, err))
        return false;
      uint32_t nr = 0, keep_n = 0;
      for (uint32_t i = 0; i < n_w2; i++)
      {
        const uint32_t j = w2_idx[i];
        const void *ex[POOL_PARTS];
        if (membrane_ready(f->mem, unit_of[j], ex))
          w1_idx[nr] = j, w1_g[nr] = ex[0], w1_u[nr] = ex[1], w1_d[nr] = ex[2], nr++;
        else
          w2_idx[keep_n++] = j;
      }
      n_w2 = keep_n;
      if (nr > 0)
      {
        ok = ds4_stage_ring_run(&f->stage_ring, &job, w1_idx, w1_g, w1_u, w1_d, nr, true, NULL, err);
        continue;
      }
      for (uint32_t i = 0; i < n_w2; i++)
      {
        const uint32_t u = unit_of[w2_idx[i]];
        const void *ex[POOL_PARTS];
        if (!membrane_ready(f->mem, u, ex) && !membrane_reading(f->mem, u) && !membrane_wait(f->mem, u, ex, err))
          return false;
      }
      if (!membrane_pump_wait(f->mem, unit_of[w2_idx[0]], err))
        return false;
    }
    if (ok && f->mem && P < E)
    {
      ok = membrane_commit(f->mem, err);
      if (ok && !early_guess)
        fwd_guess_want(f, l);
    }
    ok = ok && ops_gather_sum_add_asc(b->moe, b->ye, sd_order, K, n, D, b->sye, NULL);
    if (!ok)
      return (err && err[0]) ? false : osmos_fail(err, "a GPU call failed (the staged experts)");
    fwd_probe(f, "moe_out", l, f->at, b->moe, (uint64_t)n * D, false);
    return true;
  }
  /* (moe_entries: in ascending count, then expert, then part - group()'s runs of one column-tile count) */
  MoeEntry ent[OPS_MAX_EXPERTS + FWD_MAX_STEP * OPS_MAX_TOPK / MM_MAX_TOKENS];
  uint32_t ne2 = 0;
  ok = ok && moe_entries(&rt, MM_MAX_TOKENS, ent, &ne2) && ne2 == ne;
  const void *ex_g[OPS_MAX_EXPERTS], *ex_u[OPS_MAX_EXPERTS], *ex_d[OPS_MAX_EXPERTS];
  for (uint32_t j = 0; ok && j < nd; j++) /* wait once per distinct expert instead of per part */
  {
    const void *ex[POOL_PARTS];
    if (!fwd_vram_ready(f, unit_of[j], ex))
      ok = membrane_wait(f->mem, unit_of[j], ex, err);
    ex_g[j] = ex[0], ex_u[j] = ex[1], ex_d[j] = ex[2];
  }
  if (ok && f->mem && P < E)
  {
    ok = membrane_commit(f->mem, err);
    if (ok && !early_guess)
      fwd_guess_want(f, l);
  }
  for (uint32_t p = 0; ok && p < ne; p++)
  {
    const uint32_t j = ent[p].run, s0 = slot0[j] + ent[p].off, r0 = base[j] + ent[p].off;
    tab[p] = ex_g[j], tab[ne + p] = ex_u[j], tab[2 * ne + p] = ex_d[j], cnt[p] = (int32_t)ent[p].cnt;
    xg[p] = s0 * D, yg[p] = r0 * FF, xd[p] = s0 * FF, yd[p] = r0 * D;
  }
  /* moe_route assigns row indices in ascending expert id order, so ascending row index == ascending expert id */
  for (uint32_t r = 0; r < P; r++)
    order[r] = (int32_t)row_of[r];
  /* the GPU's entries: the layer's, or with NPU parts the rows past them for each matrix the NPU takes */
  Rest gu = {dtab, cnt, dcnt, ne, dxg, dyg}, dn = {dtab + 2 * ne, cnt, dcnt, ne, dxd, dyd};
  if (ok && parts && npu_gu)
    gu = rest_entries(&c, nd, cnt_j, nq, ex_g, ex_u, 2, slot0, base, D, FF);
  if (ok && parts && npu_dn)
    dn = rest_entries(&c, nd, cnt_j, nq, ex_d, NULL, 1, slot0, base, FF, D);
  if (ok && (!gu.cnt || !dn.cnt)) /* a table not staged: refused, never its entries skipped */
    return osmos_fail(err, "the experts' staging buffer overflowed");
  const bool gu_on = parts && npu_gu, dn_on = parts && npu_dn;
  const uint32_t E_live = f->keep ? f->keep : E;
  const bool fused_gu = !f->probe && !gu_on && !dn_on && P > E_live * (4u * MM_TILE) && xf_x16_fits(f, n) &&
                        L->exp_gate->type == L->exp_up->type && mm_group_swiglu_ok(L->exp_gate->type, FF, D);
  ok = ok && fwd_put_async(b->up, f->r_up, c.used) && ops_gather_rows(b->rwp, b->rw, dpidx, P, 1, NULL);
  if (ok && fused_gu)
    ok = (f->xf_x16 || mm_x16_whole(b->xf, D, n, D, b->x16, f->ovf_dev, NULL)) &&
         mm_group_runs_swiglu(L->exp_gate->type, gu.dtab, gu.dtab + gu.n, gu.cnt, gu.dcnt, gu.n, FF, D, b->x16, gu.dx,
                              dgidx, b->rwp, gu.dy, g->clamp_exp[l], b->xe16, f->ovf_dev, NULL);
  else if (ok)
    ok = (!gu_on || fwd_npu_pack(f, NPU_GATE_UP, parts, nq, cnt_j, nd, base, slot0, gidx, ex_g, ex_u)) &&
         mm_x16_rows(b->xf, D, dgidx, slots, D, b->xe16, f->ovf_dev, NULL) &&
         mm_group_runs(L->exp_gate->type, gu.dtab, gu.cnt, gu.dcnt, gu.n, FF, D, b->xe16, gu.dx, b->ga, gu.dy, FF,
                       NULL) &&
         mm_group_runs(L->exp_up->type, gu.dtab + gu.n, gu.cnt, gu.dcnt, gu.n, FF, D, b->xe16, gu.dx, b->upr, gu.dy,
                       FF, NULL) &&
         (!gu_on || fwd_npu_run(f, NPU_GATE_UP, l, parts, err)) &&
         (dn_on ? ops_swiglu(b->ga, b->upr, FF, g->clamp_exp[l], b->rwp, P, b->hh, NULL) &&
                      fwd_npu_pack(f, NPU_DOWN, parts, nq, cnt_j, nd, base, slot0, gidx, ex_d, NULL) &&
                      mm_x16_rows(b->hh, FF, dhidx, slots, FF, b->xe16, f->ovf_dev, NULL)
                : ops_swiglu_x16_rows(b->ga, b->upr, FF, g->clamp_exp[l], b->rwp, dhidx, slots, b->xe16, f->ovf_dev,
                                      NULL));
  ok = ok &&
       mm_group_runs(L->exp_down->type, dn.dtab, dn.cnt, dn.dcnt, dn.n, D, FF, b->xe16, dn.dx, b->ye, dn.dy, D, NULL) &&
       (!dn_on || fwd_npu_run(f, NPU_DOWN, l, parts, err)) &&
       ops_gather_sum_add_asc(b->moe, b->ye, dorder, K, n, D, b->sye, NULL);
  if (!ok)
    return (err && err[0]) ? false : osmos_fail(err, "a GPU call failed (the experts)");
  fwd_probe(f, "moe_out", l, f->at, b->moe, (uint64_t)n * D, false);
  return true;
}
