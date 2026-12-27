/* Hy4 GPU buffers, phase-aliased scratch arena, coherent mapped staging, shared KV pool, and lazy streamed-MoE
   host/pinned buffers (hy4_impl.h) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

uint64_t hy4_kv_page_bytes(const Hy4Geometry *g, bool kv_f32)
{
  if (!g || !g->ix_pool || (KV_PAGE_TOKENS % g->ix_pool) != 0)
    return 0;
  const uint64_t cache_slab =
      (uint64_t)KV_PAGE_TOKENS * hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, !kv_f32);
  const uint64_t groups_slab = (uint64_t)(KV_PAGE_TOKENS / (uint32_t)g->ix_pool) * (uint32_t)g->ix_dim * F;
  uint64_t page_b = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (!g->sliding[l])
      page_b += cache_slab + groups_slab;
  return page_b;
}

static uint32_t sparse_max_keys(const Hy4Geometry *g)
{
  const uint32_t top = (uint32_t)(g->ix_topk / g->ix_pool);
  const uint32_t rows = HY4_DFLY_MAX_ROWS;
  const uint64_t cap = (uint64_t)top + ((uint64_t)rows + (uint32_t)g->ix_pool - 1) / (uint32_t)g->ix_pool + 1;
  const uint64_t mk = cap * (uint64_t)g->ix_pool;
  return mk < HY4_MLA_MAX_KEYS ? (uint32_t)mk : HY4_MLA_MAX_KEYS;
}

AttnCoreDesc hy4_mla_desc(const Hy4Forward *f, int l)
{
  const Hy4Geometry *g = &f->w->geo;
  const bool sw = g->sliding[l];
  const uint32_t lat = (uint32_t)g->kv_lora, rd = (uint32_t)g->rope_dim, qk = (uint32_t)(g->nope_dim + g->rope_dim);
  const uint32_t cn = f->chunk_tokens ? f->chunk_tokens : f->max_tokens;
  const uint32_t an = cn < HY4_ATTN_CHUNK ? cn : HY4_ATTN_CHUNK;
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads[l],
                        .kv_heads = 1,
                        .dk = lat + rd,
                        .dv = lat,
                        .k_rows = f->kv8 ? ATTN_ROWS_MLA_Q8 : ATTN_ROWS_MLA_F32,
                        .v_rows = f->kv8 ? ATTN_ROWS_MLA_Q8 : ATTN_ROWS_MLA_F32,
                        .window = sw ? (uint32_t)g->window : 0,
                        .scaling = 1.0f / sqrtf((float)qk),
                        .term = ATTN_TERM_NONE,
                        .sink = ATTN_SINK_HEAD,
                        .gate = ATTN_GATE_NONE,
                        .block = ATTN_BLOCK_HEADS,
                        .ratio = sw ? 0 : (uint32_t)g->ix_pool,
                        .unit = ATTN_UNIT_MLA,
                        .slots = sw ? f->ring : 0,
                        .apart = true,
                        .max_tokens = an,
                        .max_keys = sw ? (uint32_t)g->window : sparse_max_keys(g),
                        .page_size = sw ? 0 : KV_PAGE_TOKENS};
}

static bool fail_alloc(Hy4Forward *f, char *err, const char *fallback)
{
  return gpu_fail_alloc(f->ledger, err, fallback);
}

bool hy4_bufs_make(Hy4Forward *f, uint32_t kv_tokens, char *err)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t max_n = f->max_tokens, n = f->chunk_tokens ? f->chunk_tokens : max_n, lr = f->logit_rows;
  const uint64_t D = (uint64_t)g->n_embd, hc = (uint64_t)g->hc;
  const uint64_t qk = (uint64_t)(g->nope_dim + g->rope_dim), row = (uint64_t)(g->kv_lora + g->rope_dim);
  const uint64_t K = (uint64_t)g->n_used, E = (uint64_t)g->n_experts;
  const uint64_t L = (uint64_t)g->latent, ffe = (uint64_t)g->ff_exp, sh = ffe * (uint64_t)g->n_shexp;
  const uint64_t ql = (uint64_t)g->q_lora, vd = (uint64_t)g->v_dim, lat = (uint64_t)g->kv_lora;
  const uint64_t eg_cols = (uint64_t)(g->engram_ngram - 1) * (uint64_t)g->engram_heads;
  const uint64_t eg_in = eg_cols * (uint64_t)g->engram_dim;
  const uint64_t an = n < HY4_ATTN_CHUNK ? n : HY4_ATTN_CHUNK;
  const uint64_t x16_t = (f->x16_tokens + MM_TILE - 1) / MM_TILE * MM_TILE;
  const uint64_t x16_at = ((an < f->x16_tokens ? an : f->x16_tokens) + MM_TILE - 1) / MM_TILE * MM_TILE;
  const uint64_t x16_h = ((an < MM_MAX_TOKENS ? an : MM_MAX_TOKENS) + MM_TILE - 1) / MM_TILE * MM_TILE;
  const uint64_t nk = n * K;
  const uint64_t scap = moe_read_slots(n, (uint32_t)K, (uint32_t)E);
  const uint64_t xe = L > ffe ? L : ffe;
  const uint64_t top = (uint64_t)(g->ix_topk / g->ix_pool);
  const uint64_t scores_b =
      (an < HY4_SCORE_ROWS ? an : HY4_SCORE_ROWS) * ((uint64_t)f->max_ctx / (uint64_t)g->ix_pool + 1) * F;

  const int l_lo = f->layer_hi > f->layer_lo ? f->layer_lo : 0;
  const int l_hi = f->layer_hi > f->layer_lo ? f->layer_hi : g->n_layers;
  const bool is_primary = f->layer_hi > f->layer_lo ? f->is_primary : true;
  const bool is_last = f->layer_hi > f->layer_lo ? f->is_last : true;
  uint64_t h_sw = 0, h_sp = 0;
  bool has_engram = false;
  f->attn_part_sw_bytes = 0, f->attn_part_sp_bytes = 0;
  for (int l = l_lo; l < l_hi; l++)
  {
    if (g->engram[l])
      has_engram = true;
    const AttnCoreDesc d = hy4_mla_desc(f, l);
    const uint64_t need = attn_core_scratch(&d);
    if (g->sliding[l])
    {
      if ((uint64_t)g->n_heads[l] > h_sw)
        h_sw = (uint64_t)g->n_heads[l];
      if (need > f->attn_part_sw_bytes)
        f->attn_part_sw_bytes = need;
    }
    else
    {
      if ((uint64_t)g->n_heads[l] > h_sp)
        h_sp = (uint64_t)g->n_heads[l];
      if (need > f->attn_part_sp_bytes)
        f->attn_part_sp_bytes = need;
    }
  }

  /* MoE staging cap (covers both streamed host-routed and whole GPU-tiled) */
  moe_stage_caps(n, (uint32_t)K, (uint32_t)E, &f->moe_cap, &f->moe_dev_cap);

  /* 1. Persistent step buffers (live across sublayers or read after step) */
  const uint64_t w4_d0 = max_u64(max_u64(D, (uint64_t)g->n_ff), max_u64(ql, max_u64(sh, L)));
  const uint64_t w4_d1 = max_u64(w4_d0, max_u64(h_sw, h_sp) * vd);
  const uint64_t w4_dcols = (w4_d1 + W4A4_GROUP - 1) / W4A4_GROUP * W4A4_GROUP;
  const uint64_t xn_rows = is_primary && lr > n ? lr : n;
  const GpuWant persist[] = {
      {&f->h, n * hc * D * F},
      {&f->xn, xn_rows * D * F},
      {&f->post, n * hc * F},
      {&f->hcs, hy4_hc_scratch((uint32_t)n) * F},
      {&f->hc_r, n * F},
      {&f->logits, is_primary ? lr * (uint64_t)g->n_vocab * F : 0},
      {&f->ids, is_primary ? lr * 4 : 0},
      {&f->argmax, is_primary ? ops_argmax_scratch((uint32_t)lr) : 0},
  };
  if (!gpu_bufs_alloc(&f->bufs, f->ledger, persist, sizeof persist / sizeof *persist) ||
      (f->int4 && /* (--int4's alone: the default build's bytes as they were) */
       (!gpu_bufs_one(&f->bufs, f->ledger, &f->w4_x_q, w4a4_act_q_bytes((uint32_t)n, (uint32_t)w4_dcols)) ||
        !gpu_bufs_one(&f->bufs, f->ledger, &f->w4_x_sx, w4a4_act_sx_bytes((uint32_t)n, (uint32_t)w4_dcols)))) ||
      (is_primary && !hy4_pinned(&f->bufs, &f->pin_ids, lr * 4)))
    return fail_alloc(f, err, "GPU memory refused (a step's persistent buffers)");

  /* 2. Coherent mapped controls: tok (primary), pos, overflow+fault (zero H2D/D2H SDMA copies per step) */
  if ((is_primary && !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_tok, &f->tok, max_n * 4)) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_pos, &f->pos, max_n * 4) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_flags, &f->overflow, 8))
    return fail_alloc(f, err, "mapped host memory refused (step controls)");
  f->pin_flags[0] = 0, f->pin_flags[1] = 0;
  f->fault = f->overflow + 1;
  f->ovf = (OverflowFlag){f->overflow, 8, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;

  /* 3. Phase-aliased device scratch arena */
  const uint64_t one_eg = n * eg_cols;
  const GpuArenaSlice ph_engram[] = {
      {(void **)&f->eg_raw, has_engram ? one_eg * f->eg_row_bytes : 0},
      {(void **)&f->eg_rows, has_engram ? one_eg * (uint64_t)g->engram_dim * F : 0},
      {(void **)&f->emb, has_engram ? n * eg_in * F : 0},
      {(void **)&f->ekv, has_engram ? n * (hc + 1) * D * F : 0},
  };
  const uint64_t hx_rows = lr < n ? lr : n;
  const uint64_t lr16 = ((lr < MM_MAX_TOKENS ? lr : MM_MAX_TOKENS) + MM_TILE - 1) / MM_TILE * MM_TILE;
  const GpuArenaSlice ph_head[] = {
      {(void **)&f->hx, is_last ? hx_rows * hc * D * F : 0},
      {(void **)&f->x16_head, is_primary ? lr16 * D * 2 : 0},
  };
  const bool has_dense = l_lo < g->n_dense && l_hi > l_lo;
  const uint64_t dense_w = max_u64(D, (uint64_t)g->n_ff);
  const bool w4_dense_h = f->int4 && has_dense && ((uint64_t)g->n_ff % W4A4_GROUP) == 0;
  const GpuArenaSlice ph_dense[] = {
      {(void **)&f->dense_ga, has_dense ? n * (uint64_t)g->n_ff * F : 0},
      {(void **)&f->dense_up, has_dense ? n * (uint64_t)g->n_ff * F : 0},
      {(void **)&f->dense_act, has_dense ? n * (uint64_t)g->n_ff * F : 0},
      {(void **)&f->dense_out, has_dense ? n * D * F : 0},
      {(void **)&f->x16_dense, has_dense ? x16_t * dense_w * 2 : 0},
      {(void **)&f->jo_dense, has_dense ? (uint64_t)f->joint_most * F : 0},
      {(void **)&f->w4_h_q, w4_dense_h ? w4a4_act_q_bytes((uint32_t)n, (uint32_t)g->n_ff) : 0},
      {(void **)&f->w4_h_sx, w4_dense_h ? w4a4_act_sx_bytes((uint32_t)n, (uint32_t)g->n_ff) : 0},
  };

  /* Sliding attention sub-phases (sized for an <= HY4_ATTN_CHUNK): Region0=gt_sw+jo_attn_sw, Region1=max(qa_sw, ao_sw+out_sw+x16_sw3), Region2=max(SW1, SW2) */
  const uint64_t sw1_b = max_u64(x16_at * max_u64(D, ql), x16_h * h_sw * qk) * 2;
  const uint64_t sw3_b = max_u64(x16_at * h_sw * vd, x16_h * h_sw * lat) * 2;
  const GpuArenaSlice sw_r0[] = {
      {(void **)&f->gt_sw, h_sw ? an * h_sw * vd * F : 0},
      {(void **)&f->jo_attn_sw, h_sw ? (uint64_t)f->joint_most * F : 0},
  };
  const GpuArenaSlice sw_r1a[] = {{(void **)&f->qa_sw, h_sw ? an * h_sw * row * F : 0}};
  const GpuArenaSlice sw_r1b[] = {
      {(void **)&f->ao_sw, h_sw ? an * h_sw * vd * F : 0},
      {(void **)&f->out_sw, h_sw ? an * D * F : 0},
      {(void **)&f->x16_sw3, h_sw ? sw3_b : 0},
  };
  const GpuArenaSlice sw_r2a[] = {
      {(void **)&f->q_sw, h_sw ? an * h_sw * qk * F : 0},
      {(void **)&f->x16_sw1, h_sw ? sw1_b : 0},
      {(void **)&f->qr_sw, h_sw ? an * ql * F : 0},
      {(void **)&f->qres_sw, h_sw ? an * ql * F : 0},
      {(void **)&f->kva_sw, h_sw ? an * row * F : 0},
  };
  const GpuArenaSlice sw_r2b[] = {
      {(void **)&f->olat_sw, h_sw ? an * h_sw * lat * F : 0},
      {(void **)&f->attn_part_sw, f->attn_part_sw_bytes},
  };
  const uint64_t sw_b1 = gpu_arena_bytes(0, sw_r0, 2);
  const uint64_t sw_b2 = max_u64(gpu_arena_bytes(sw_b1, sw_r1a, 1), gpu_arena_bytes(sw_b1, sw_r1b, 3));
  const uint64_t sw_end = max_u64(gpu_arena_bytes(sw_b2, sw_r2a, 5), gpu_arena_bytes(sw_b2, sw_r2b, 2));

  /* Sparse attention sub-phases (sized for an <= HY4_ATTN_CHUNK): Region0=gt_sp+jo_attn_sp, Region1=max(qa_sp+sel+n_sel, ao_sp+out_sp+x16_sp3),
     Region2=max(ix* + max(SP1a_tail, scores), olat_sp + attn_part_sp) */
  const uint64_t sp1_b = max_u64(x16_at * max_u64(D, ql), x16_h * h_sp * qk) * 2;
  const uint64_t sp3_b = max_u64(x16_at * h_sp * vd, x16_h * h_sp * lat) * 2;
  const GpuArenaSlice sp_r0[] = {
      {(void **)&f->gt_sp, h_sp ? an * h_sp * vd * F : 0},
      {(void **)&f->jo_attn_sp, h_sp ? (uint64_t)f->joint_most * F : 0},
  };
  const GpuArenaSlice sp_r1a[] = {
      {(void **)&f->qa_sp, h_sp ? an * h_sp * row * F : 0},
      {(void **)&f->sel, h_sp ? an * top * 4 : 0},
      {(void **)&f->n_sel, h_sp ? an * 4 : 0},
  };
  const GpuArenaSlice sp_r1b[] = {
      {(void **)&f->ao_sp, h_sp ? an * h_sp * vd * F : 0},
      {(void **)&f->out_sp, h_sp ? an * D * F : 0},
      {(void **)&f->x16_sp3, h_sp ? sp3_b : 0},
  };
  const GpuArenaSlice sp_ix[] = {
      {(void **)&f->ixk, h_sp ? an * (uint64_t)g->ix_dim * F : 0},
      {(void **)&f->ixq, h_sp ? an * (uint64_t)g->ix_heads * (uint64_t)g->ix_dim * F : 0},
      {(void **)&f->ixw, h_sp ? an * (uint64_t)g->ix_heads * F : 0},
  };
  const GpuArenaSlice sp_r2a[] = {
      {(void **)&f->q_sp, h_sp ? an * h_sp * qk * F : 0},
      {(void **)&f->x16_sp1, h_sp ? sp1_b : 0},
      {(void **)&f->qr_sp, h_sp ? an * ql * F : 0},
      {(void **)&f->qres_sp, h_sp ? an * ql * F : 0},
      {(void **)&f->kva_sp, h_sp ? an * row * F : 0},
  };
  const GpuArenaSlice sp_r2sc[] = {{(void **)&f->scores, h_sp ? scores_b : 0}};
  const GpuArenaSlice sp_r2b[] = {
      {(void **)&f->olat_sp, h_sp ? an * h_sp * lat * F : 0},
      {(void **)&f->attn_part_sp, f->attn_part_sp_bytes},
  };
  const uint64_t sp_b1 = gpu_arena_bytes(0, sp_r0, 2);
  const uint64_t sp_b2 = max_u64(gpu_arena_bytes(sp_b1, sp_r1a, 3), gpu_arena_bytes(sp_b1, sp_r1b, 3));
  const uint64_t sp_ix_end = gpu_arena_bytes(sp_b2, sp_ix, 3);
  const uint64_t sp_p1_end = max_u64(gpu_arena_bytes(sp_ix_end, sp_r2a, 5), gpu_arena_bytes(sp_ix_end, sp_r2sc, 1));
  const uint64_t sp_p2_end = gpu_arena_bytes(sp_b2, sp_r2b, 2);
  const uint64_t sp_end = max_u64(sp_p1_end, sp_p2_end);

  /* MoE phase: on discrete GPUs place eg_u & eg_h past max(engram, head, dense, sw, sp, moe_core) so Tier-1 RAM->VRAM
     ping-pong staging slots never alias attention and can overlap across the entire attention phase (0 extra bytes on
     unified APUs). */
  const bool has_moe = l_hi > g->n_dense && l_hi > l_lo;
  const bool discrete_stage = has_moe && !(f->int4 && !f->int4_dense) && f->ledger && ledger_is_discrete(f->ledger);
  const uint64_t moe_w = max_u64(max_u64(D, sh), L);
  const uint64_t slot0_b = has_moe ? max_u64(nk * L, nk * ffe) * F : 0;
  const uint64_t slot1_b = has_moe ? nk * ffe * F : 0;
  const uint64_t slot2_b = has_moe ? max_u64((nk + MV_MAX_TOKENS) * ffe, (nk + MV_MAX_TOKENS) * L) * F : 0;
  const uint64_t stage_slot_b =
      discrete_stage ? max_u64(max_u64(slot1_b, slot2_b), 224ull << 20) : (slot1_b < slot2_b ? slot1_b : slot2_b);
  const GpuArenaSlice moe_base[] = {
      {(void **)&f->sh_ga, has_moe ? n * sh * F : 0},
      {(void **)&f->sh_up, has_moe ? n * sh * F : 0},
      {(void **)&f->sh_act, has_moe ? n * sh * F : 0},
      {(void **)&f->logit_r, has_moe ? n * E * F : 0},
      {(void **)&f->wtok, has_moe ? nk * F : 0},
      {(void **)&f->rin, has_moe ? n * L * F : 0},
      {(void **)&f->idx, has_moe ? nk * 4 : 0},
      {(void **)&f->sidx, has_moe ? nk * 4 : 0},
      {(void **)&f->wsel, has_moe ? nk * F : 0},
      {(void **)&f->rsum, has_moe ? n * L * F : 0},
      {(void **)&f->out_moe, has_moe ? n * D * F : 0},
      {(void **)&f->sh, has_moe ? n * D * F : 0},
      {(void **)&f->x16_moe, has_moe ? x16_t * moe_w * 2 : 0},
      {(void **)&f->jo_ffn, has_moe ? (uint64_t)f->joint_most * F : 0},
      {(void **)&f->eg_y, slot0_b},
      {(void **)&f->eg_u, discrete_stage ? 0 : slot1_b},
      {(void **)&f->eg_h, discrete_stage ? 0 : slot2_b},
      {(void **)&f->moe_dev, has_moe ? f->moe_dev_cap : 0},
  };
  const GpuArenaSlice moe_read[] = {
      {(void **)&f->xe16, has_moe ? scap * xe * 2 : 0},
  };
  const GpuArenaSlice moe_dec[] = {
      {(void **)&f->xq, has_moe ? n * L : 0},
      {(void **)&f->xqd, has_moe ? n * (L / 32) * F : 0},
      {(void **)&f->hq, has_moe ? (nk + MV_MAX_TOKENS) * ffe : 0},
      {(void **)&f->hqd, has_moe ? (nk + MV_MAX_TOKENS) * (ffe / 32) * F : 0},
      {(void **)&f->gidx, has_moe ? nk * 4 : 0},
      {(void **)&f->cnt, has_moe ? nk * 4 : 0},
      {(void **)&f->xrow, has_moe ? nk * 4 : 0},
      {(void **)&f->wptr, has_moe ? 3 * nk * sizeof(void *) : 0},
  };
  const bool w4_moe = f->int4 && has_moe && E <= W4A4_ROUTE_MAX_EXPERTS && K <= W4A4_ROUTE_MAX_K &&
                      L % W4A4_GROUP == 0 && ffe % W4A4_GROUP == 0;
  const uint64_t w4_chunk = n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK;
  const uint64_t w4_ent = w4_moe ? (uint64_t)w4a4_route_max_entries((uint32_t)nk, (uint32_t)E, (uint32_t)w4_chunk) : 0;
  const GpuArenaSlice moe_w4[] = {
      {(void **)&f->w4_q, w4_moe ? max_u64(w4a4_act_q_bytes((uint32_t)n, (uint32_t)L),
                                           w4a4_act_q_bytes((uint32_t)nk, (uint32_t)ffe)) : 0},
      {(void **)&f->w4_sx, w4_moe ? max_u64(w4a4_act_sx_bytes((uint32_t)n, (uint32_t)L),
                                            w4a4_act_sx_bytes((uint32_t)nk, (uint32_t)ffe)) : 0},
      {(void **)&f->w4_gidx, w4_moe ? nk * 4 : 0},
      {(void **)&f->w4_cnt, w4_moe ? w4_ent * 4 : 0},
      {(void **)&f->w4_xrow, w4_moe ? w4_ent * 4 : 0},
      {(void **)&f->w4_wptr, w4_moe ? 3 * w4_ent * sizeof(void *) : 0},
  };
  const uint64_t moe_b1 = gpu_arena_bytes(0, moe_base, sizeof moe_base / sizeof *moe_base);
  const uint64_t moe_end =
      max_u64(max_u64(gpu_arena_bytes(moe_b1, moe_read, sizeof moe_read / sizeof *moe_read),
                      gpu_arena_bytes(moe_b1, moe_dec, sizeof moe_dec / sizeof *moe_dec)),
              gpu_arena_bytes(moe_b1, moe_w4, sizeof moe_w4 / sizeof *moe_w4));

  uint64_t peak = gpu_arena_bytes(0, ph_engram, 4);
  peak = max_u64(peak, gpu_arena_bytes(0, ph_head, 2));
  peak = max_u64(peak, gpu_arena_bytes(0, ph_dense, 8));
  peak = max_u64(peak, sw_end);
  peak = max_u64(peak, sp_end);
  peak = max_u64(peak, moe_end);
  const uint64_t stage_base = gpu_arena_align(peak);
  const GpuArenaSlice ph_stage[] = {
      {(void **)&f->eg_u, discrete_stage ? stage_slot_b : 0},
      {(void **)&f->eg_h, discrete_stage ? stage_slot_b : 0},
  };
  f->scratch_bytes = gpu_arena_align(discrete_stage ? gpu_arena_bytes(stage_base, ph_stage, 2) : peak);

  if (!hy4_alloc(&f->bufs, &f->scratch, f->scratch_bytes))
    return fail_alloc(f, err, "GPU memory refused (the phase-aliased scratch arena)");

  /* Carve every phase out of f->scratch */
  gpu_arena_carve(f->scratch, 0, ph_engram, 4);
  gpu_arena_carve(f->scratch, 0, ph_head, 2);
  gpu_arena_carve(f->scratch, 0, ph_dense, 8);
  gpu_arena_carve(f->scratch, 0, sw_r0, 2);
  gpu_arena_carve(f->scratch, sw_b1, sw_r1a, 1);
  gpu_arena_carve(f->scratch, sw_b1, sw_r1b, 3);
  gpu_arena_carve(f->scratch, sw_b2, sw_r2a, 5);
  gpu_arena_carve(f->scratch, sw_b2, sw_r2b, 2);
  gpu_arena_carve(f->scratch, 0, sp_r0, 2);
  gpu_arena_carve(f->scratch, sp_b1, sp_r1a, 3);
  gpu_arena_carve(f->scratch, sp_b1, sp_r1b, 3);
  gpu_arena_carve(f->scratch, sp_b2, sp_ix, 3);
  gpu_arena_carve(f->scratch, sp_ix_end, sp_r2a, 5);
  gpu_arena_carve(f->scratch, sp_ix_end, sp_r2sc, 1);
  gpu_arena_carve(f->scratch, sp_b2, sp_r2b, 2);
  f->attn_part_sp_off = f->attn_part_sp ? (uint64_t)((uint8_t *)f->attn_part_sp - f->scratch) : f->scratch_bytes;
  f->attn_part_sp_end =
      f->attn_part_sp ? gpu_arena_align(f->attn_part_sp_off + f->attn_part_sp_bytes) : f->scratch_bytes;
  gpu_arena_carve(f->scratch, 0, moe_base, sizeof moe_base / sizeof *moe_base);
  gpu_arena_carve(f->scratch, moe_b1, moe_read, sizeof moe_read / sizeof *moe_read);
  gpu_arena_carve(f->scratch, moe_b1, moe_dec, sizeof moe_dec / sizeof *moe_dec);
  gpu_arena_carve(f->scratch, moe_b1, moe_w4, sizeof moe_w4 / sizeof *moe_w4);
  if (discrete_stage)
    gpu_arena_carve(f->scratch, stage_base, ph_stage, 2);
  f->eg_g = f->eg_y; /* disjoint lifetimes: eg_g dies at ops_swiglu before down writes eg_y */
  f->xg = f->eg_h;   /* disjoint lifetimes: xg dies at up before ops_swiglu writes eg_h */
  f->staged_layer = -1;
  f->staged_slot0 = 0;
  f->stage_disjoint = discrete_stage;
  /* Tier-1 pinned RAM -> VRAM double-buffered DMA staging slots */
  if (has_moe && f->eg_u && f->eg_h && stage_slot_b)
  {
    f->moe_stage_vram[0] = (uint8_t *)f->eg_u;
    f->moe_stage_vram[1] = (uint8_t *)f->eg_h;
    f->moe_stage_vram_cap = stage_slot_b;
  }
  else
  {
    f->moe_stage_vram[0] = f->moe_stage_vram[1] = NULL;
    f->moe_stage_vram_cap = 0;
    f->stage_disjoint = false;
  }

  /* 4. Per-layer MLA attention cores borrowing attn_part_sw / attn_part_sp */
  for (int l = l_lo; l < l_hi; l++)
  {
    const AttnCoreDesc d = hy4_mla_desc(f, l);
    void *part = g->sliding[l] ? (void *)f->attn_part_sw : (void *)f->attn_part_sp;
    const uint64_t pb = g->sliding[l] ? f->attn_part_sw_bytes : f->attn_part_sp_bytes;
    if (!(f->mla[l] = attn_core_create(&d, part, pb, err)))
      return false;
  }

  /* 5. Shared paged KV + indexer-group pool for sparse layers */
  const uint32_t kvt = kv_tokens ? kv_tokens : f->max_ctx;
  const uint32_t pages = kv_pages_for(kvt, KV_PAGE_TOKENS);
  if (is_primary && !(f->kv_pool = kv_pool_create(pages, KV_PAGE_TOKENS, err)))
    return false;
  const uint64_t mla_row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t cache_slab = (uint64_t)pages * KV_PAGE_TOKENS * mla_row;
  const uint64_t groups_slab = (uint64_t)pages * (KV_PAGE_TOKENS / (uint32_t)g->ix_pool) * (uint32_t)g->ix_dim * F;
  for (int l = l_lo; l < l_hi; l++)
    if (!g->sliding[l])
    {
      if (!hy4_alloc(&f->bufs, &f->cache_pool[l], cache_slab) ||
          !hy4_alloc(&f->bufs, &f->groups_pool[l], groups_slab))
        return fail_alloc(f, err, "GPU memory refused (the shared KV pool)");
      f->kv_bytes += cache_slab + groups_slab;
    }

  if (is_primary && !(f->slot = malloc(max_n * 4)))
    return osmos_fail(err, "out of memory (kept slot table)");
  return true;
}

/* Lazy streamed-MoE host/pinned buffers: allocated ONLY when !f->whole */
bool hy4_stream_bufs_make(Hy4Forward *f, char *err)
{
  const Hy4Geometry *g = &f->w->geo;
  if (f->whole || !f->n_moe_slots)
    return true;
  return moe_stage_host_alloc(&f->moe_sc, &f->bufs, f->ledger, f->chunk_tokens ? f->chunk_tokens : f->max_tokens,
                              (uint32_t)g->n_used, (uint32_t)g->n_experts, f->moe_cap, err);
}
