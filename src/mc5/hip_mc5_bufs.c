/* MiniCPM5 GPU buffers, phase-aliased scratch arena, coherent mapped step controls, shared KV pool, and lazy
   streamed-MoE host/pinned staging buffers (mc5_impl.h) */
#include <math.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

bool mc5_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool mc5_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

bool mc5_mapped(GpuBufs *b, void *host_p, void *dev_p, uint64_t bytes)
{
  return gpu_bufs_mapped_ptr(b, b->ledger, host_p, dev_p, bytes);
}

AttnCoreDesc mc5_attn_desc(const Mc5Forward *f)
{
  const Mc5Geometry *g = &f->w->geo;
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads,
                        .kv_heads = (uint32_t)g->n_kv_heads,
                        .dk = (uint32_t)g->head_dim,
                        .dv = (uint32_t)g->head_dim,
                        .k_rows = ATTN_ROWS_Q8_0,
                        .v_rows = ATTN_ROWS_Q8_0,
                        .scaling = 1.0f / sqrtf((float)g->head_dim),
                        .term = ATTN_TERM_NONE,
                        .gate = ATTN_GATE_VALUE,
                        .block = ATTN_BLOCK_HEADS,
                        .unit = 128,
                        .apart = false,
                        .max_tokens = f->max_tokens,
                        .max_keys = f->max_ctx,
                        .page_size = KV_PAGE_TOKENS};
}

bool mc5_kv_make(Mc5Forward *f, uint32_t kv_tokens, char *err)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t pages = kv_pages_for(kv_tokens ? kv_tokens : f->max_ctx, KV_PAGE_TOKENS);
  if (!(f->kv_pool = kv_pool_create(pages ? pages : 1u, KV_PAGE_TOKENS, err)))
    return false;
  const uint64_t slab = kv_pool_total(f->kv_pool) * KV_PAGE_TOKENS *
                        q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim));
  for (int l = 0; l < g->n_layers; l++)
    if (!mc5_alloc(&f->bufs, &f->kc[l], slab) || !mc5_alloc(&f->bufs, &f->vc[l], slab))
      return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the KV cache pool)");
  f->kv_bytes = 2 * (uint64_t)g->n_layers * slab;
  return true;
}

bool mc5_bufs_make(Mc5Forward *f, const Q4xDflashGeometry *df_gw, uint64_t df_scratch, char *err)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, lr = f->logit_rows, D = (uint64_t)g->n_embd, V = (uint64_t)g->n_vocab;
  const uint64_t q = (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  const uint64_t kv = (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  const uint64_t K = (uint64_t)g->n_used, ffe = (uint64_t)g->ff_exp, E = (uint64_t)g->n_experts;
  const uint64_t sh = ffe * (uint64_t)g->n_shexp, ff_dense = (uint64_t)g->n_ff;
  const bool has_dense = g->n_dense > 0, has_moe = g->n_layers > g->n_dense;
  const uint64_t nk = has_moe ? n * K : 0;
  const uint64_t ecap = has_moe ? mc5_read_entries(n, g) : 0;
  const uint64_t scap = has_moe ? mc5_read_slots(n, g) : 0;

  /* x16 row slab: cover max(n16, df_block16) without inflating small steps, capped at MC5_X16_ROWS_MAX */
  uint64_t wide = max_u64(max_u64(has_dense ? ff_dense : 0, sh), max_u64(q, D));
  uint64_t df_b16 = 0;
  if (df_gw)
  {
    const uint64_t dt = (uint64_t)df_gw->n_taps * (uint64_t)df_gw->n_embd;
    const uint64_t dq = (uint64_t)df_gw->n_heads * (uint64_t)df_gw->head_dim;
    const uint64_t df = (uint64_t)df_gw->ff;
    wide = max_u64(wide, max_u64(dt, max_u64(dq, df)));
    df_b16 = ((uint64_t)df_gw->block + MM_TILE - 1u) / MM_TILE * MM_TILE;
  }
  const uint64_t n16 = (n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  uint64_t x16_rows = max_u64(n16, df_b16);
  if (x16_rows > MC5_X16_ROWS_MAX)
    x16_rows = MC5_X16_ROWS_MAX;
  f->x16_rows = (uint32_t)x16_rows;

  const AttnCoreDesc ad = mc5_attn_desc(f);
  f->attn_scratch_bytes = attn_core_scratch(&ad);

  /* MoE staging cap (covers both streamed host-routed and whole GPU-tiled) */
  if (has_moe)
  {
    f->moe_cap = (3 * nk + 2 * scap + 5 * ecap + 3 * E) * 4 + 3 * ecap * sizeof(void *) + 16 * MOE_STAGE_ALIGN;
    Q4xExpertBounds bd;
    q4x_expert_bounds((uint32_t)nk, (uint32_t)E, &bd);
    const uint64_t whole_cap =
        (5 * (uint64_t)bd.entries + 2 * (uint64_t)bd.slots + 3 * E) * 4 + 3 * (uint64_t)bd.entries * sizeof(void *) +
        16 * MOE_STAGE_ALIGN;
    f->moe_dev_cap = max_u64(f->moe_cap, whole_cap);
  }

  /* 1. Persistent step buffers (live across sublayers or read after step) */
  const GpuWant persist[] = {
      {&f->h, n * D * F},
      {&f->xn, n * D * F},
      {&f->x16, x16_rows * wide * 2},
      {&f->xq, has_moe ? n * D : 0},
      {&f->xqd, has_moe ? n * (D / 32) * F : 0},
      {&f->logits, lr * V * F},
      {&f->ids, lr * 4},
      {&f->argmax, ops_argmax_scratch((uint32_t)lr)},
  };
  if (!gpu_bufs_alloc(&f->bufs, f->ledger, persist, sizeof persist / sizeof *persist) ||
      !mc5_pinned(&f->bufs, &f->pin_ids, lr * 4))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (a step's persistent buffers)");
  if (f->int4)
  {
    const uint64_t w4_w = (wide + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
    const uint64_t w4_sff = (max_u64(D, sh) + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
    const uint64_t w4_sh = (sh + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
    const GpuWant w4_bufs[] = {
        {&f->w4_q, w4a4_act_q_bytes((uint32_t)n, (uint32_t)w4_w)},
        {&f->w4_sx, w4a4_act_sx_bytes((uint32_t)n, (uint32_t)w4_w)},
        {&f->w4_sq, has_moe ? w4a4_act_q_bytes(MC5_W4_SIDE_TOKENS, (uint32_t)w4_sff) : 0},
        {&f->w4_ssx, has_moe ? w4a4_act_sx_bytes(MC5_W4_SIDE_TOKENS, (uint32_t)w4_sff) : 0},
        {&f->w4_shq, has_moe ? w4a4_act_q_bytes(MC5_W4_SIDE_TOKENS, (uint32_t)w4_sh) : 0},
        {&f->w4_shsx, has_moe ? w4a4_act_sx_bytes(MC5_W4_SIDE_TOKENS, (uint32_t)w4_sh) : 0},
    };
    if (!gpu_bufs_alloc(&f->bufs, f->ledger, w4_bufs, sizeof w4_bufs / sizeof *w4_bufs))
      return gpu_fail_alloc(f->ledger, err, "GPU memory refused (mc5 W4A4 activation buffers)");
  }

  /* 2. Coherent mapped controls: tok, overflow+fault (zero H2D/D2H SDMA copies per step) */
  if (!mc5_mapped(&f->bufs, &f->pin_tok, &f->tok, n * 4) ||
      !mc5_mapped(&f->bufs, &f->pin_flags, &f->overflow, 8))
    return gpu_fail_alloc(f->ledger, err, "mapped host memory refused (step controls)");
  f->pin_flags[0] = 0, f->pin_flags[1] = 0;
  f->fault = f->overflow + 1;
  f->ovf = (OverflowFlag){f->overflow, 8, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;

  /* 3. Phase-aliased device scratch arena:
     - offset 0: f->y (written at end of Attn / Dense / MoE, read immediately by residual before next phase)
     - Phase A (Attention): q (in-place RoPE), gate, k, v, att, attn_scratch
     - Phase B (Dense FFN): ga, up, act
     - Phase C (MoE): common {sh, ga_sh, up_sh, act_sh, logit_r, idx, wtok, sidx, wsel, moe_dev} + eg_y slab
                      (aliases xg on !q8 decode and eg_g_rd/eg_u_rd on !fused_gu read) +
                      max(C1 prefill {xe16}, C2 decode {gidx, cnt, xrow, wptr, eg_g(==eg_h), max(eg_u, hq+hqd)})
     - Phase D (Head): hk, xf
     - Phase E (DSpark DfBuf borrowed from offset 0 when target step is idle): df_scratch */
  const GpuArenaSlice s_y[] = {{(void **)&f->y, n * D * F}};
  const GpuArenaSlice s_attn[] = {
      {(void **)&f->q, n * q * F},
      {(void **)&f->gate, n * q * F},
      {(void **)&f->k, n * kv * F},
      {(void **)&f->v, n * kv * F},
      {(void **)&f->att, n * q * F},
      {(void **)&f->attn_scratch, f->attn_scratch_bytes},
  };
  const GpuArenaSlice s_dense[] = {
      {(void **)&f->ga, has_dense ? n * ff_dense * F : 0},
      {(void **)&f->up, has_dense ? n * ff_dense * F : 0},
  };
  const uint64_t eg_g_b = has_moe ? (nk + MV_MAX_TOKENS) * ffe * F : 0;
  const uint64_t eg_u_b = has_moe ? nk * ffe * F : 0;
  const uint64_t eg_y_b = has_moe ? max_u64((nk + MV_MAX_TOKENS) * D * F, gpu_arena_align(eg_u_b) + eg_u_b) : 0;
  const GpuArenaSlice s_moe_c[] = {
      {(void **)&f->sh, has_moe ? n * D * F : 0},
      {(void **)&f->ga_sh, has_moe ? n * sh * F : 0},
      {(void **)&f->up_sh, has_moe ? n * sh * F : 0},
      {(void **)&f->logit_r, has_moe ? n * E * F : 0},
      {(void **)&f->idx, has_moe ? nk * 4 : 0},
      {(void **)&f->wtok, has_moe ? nk * F : 0},
      {(void **)&f->sidx, has_moe ? nk * 4 : 0},
      {(void **)&f->wsel, has_moe ? nk * F : 0},
      {(void **)&f->moe_dev, has_moe ? f->moe_dev_cap : 0},
      {(void **)&f->eg_y, eg_y_b},
  };
  const GpuArenaSlice s_moe_rd[] = {
      {(void **)&f->xe16, has_moe ? scap * max_u64(D, ffe) * 2 : 0},
  };
  const GpuArenaSlice s_moe_dec[] = {
      {(void **)&f->gidx, has_moe ? nk * 4 : 0},
      {(void **)&f->cnt, has_moe ? nk * 4 : 0},
      {(void **)&f->xrow, has_moe ? nk * 4 : 0},
      {(void **)&f->wptr, has_moe ? 3 * nk * sizeof(void *) : 0},
      {(void **)&f->eg_g, eg_g_b},
  };
  const GpuArenaSlice s_moe_u[] = {{(void **)&f->eg_u, eg_u_b}};
  const GpuArenaSlice s_moe_q8[] = {
      {(void **)&f->hq, has_moe ? (nk + MV_MAX_TOKENS) * ffe : 0},
      {(void **)&f->hqd, has_moe ? (nk + MV_MAX_TOKENS) * (ffe / 32) * F : 0},
  };
  const uint64_t w4_ffe = (ffe + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
  const uint64_t w4_m_w = max_u64(has_dense ? ff_dense : 0, sh);
  const uint64_t w4_mw = (w4_m_w + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
  const uint64_t w4_hq_b = (f->int4 && has_moe) ? max_u64(w4a4_act_q_bytes((uint32_t)nk, (uint32_t)w4_ffe),
                                                          w4a4_act_q_bytes((uint32_t)n, (uint32_t)w4_mw))
                           : (f->int4 && has_dense) ? w4a4_act_q_bytes((uint32_t)n, (uint32_t)w4_mw)
                                                    : 0;
  const uint64_t w4_hsx_b = (f->int4 && has_moe) ? max_u64(w4a4_act_sx_bytes((uint32_t)nk, (uint32_t)w4_ffe),
                                                           w4a4_act_sx_bytes((uint32_t)n, (uint32_t)w4_mw))
                            : (f->int4 && has_dense) ? w4a4_act_sx_bytes((uint32_t)n, (uint32_t)w4_mw)
                                                     : 0;
  const GpuArenaSlice s_moe_w4[] = {
      {(void **)&f->w4_hq, w4_hq_b},
      {(void **)&f->w4_hsx, w4_hsx_b},
  };
  const GpuArenaSlice s_head[] = {
      {(void **)&f->hk, lr * D * F},
      {(void **)&f->xf, lr * D * F},
  };

  const uint64_t b_y = gpu_arena_bytes(0, s_y, 1);
  const uint64_t b_attn = gpu_arena_bytes(b_y, s_attn, 6);
  const uint64_t b_dense = gpu_arena_bytes(b_y, s_dense, sizeof s_dense / sizeof *s_dense);
  const uint64_t b_moe_c = gpu_arena_bytes(b_y, s_moe_c, sizeof s_moe_c / sizeof *s_moe_c);
  const uint64_t b_moe_rd = gpu_arena_bytes(b_moe_c, s_moe_rd, 1);
  const uint64_t b_moe_dec0 = gpu_arena_bytes(b_moe_c, s_moe_dec, 5);
  uint64_t b_moe_dec = max_u64(gpu_arena_bytes(b_moe_dec0, s_moe_u, 1), gpu_arena_bytes(b_moe_dec0, s_moe_q8, 2));
  b_moe_dec = max_u64(b_moe_dec, gpu_arena_bytes(b_moe_dec0, s_moe_w4, 2));
  const uint64_t b_head = gpu_arena_bytes(b_y, s_head, 2);

  uint64_t peak = max_u64(max_u64(b_attn, b_dense), max_u64(max_u64(b_moe_rd, b_moe_dec), b_head));
  peak = max_u64(peak, df_scratch);
  f->scratch_bytes = gpu_arena_align(peak);
  if (!mc5_alloc(&f->bufs, &f->scratch, f->scratch_bytes))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the phase-aliased scratch arena)");

  gpu_arena_carve(f->scratch, 0, s_y, 1);
  gpu_arena_carve(f->scratch, b_y, s_attn, 6);
  gpu_arena_carve(f->scratch, b_y, s_dense, sizeof s_dense / sizeof *s_dense);
  gpu_arena_carve(f->scratch, b_y, s_moe_c, sizeof s_moe_c / sizeof *s_moe_c);
  gpu_arena_carve(f->scratch, b_moe_c, s_moe_rd, 1);
  gpu_arena_carve(f->scratch, b_moe_c, s_moe_dec, 5);
  gpu_arena_carve(f->scratch, b_moe_dec0, s_moe_u, 1);
  gpu_arena_carve(f->scratch, b_moe_dec0, s_moe_q8, 2);
  gpu_arena_carve(f->scratch, b_moe_dec0, s_moe_w4, 2);
  gpu_arena_carve(f->scratch, b_y, s_head, 2);

  /* Disjoint sub-phase aliases (in-place ops_swiglu on ga/ga_sh; Phase C routed aliases) */
  f->act = f->ga;
  f->act_sh = f->ga_sh;
  f->xg = f->eg_y;
  f->eg_h = f->eg_g;
  f->eg_g_rd = f->eg_y;
  f->eg_u_rd = has_moe ? (float *)((uint8_t *)f->eg_y + gpu_arena_align(eg_u_b)) : NULL;

  if (!(f->attn = attn_core_create(&ad, f->attn_scratch, f->attn_scratch_bytes, err)))
    return false;
  if (!(f->slot = malloc(n * 4)))
    return osmos_fail(err, "out of memory (kept slot table)");
  return true;
}

/* Lazy streamed-MoE host/pinned buffers: allocated ONLY when !f->whole */
bool mc5_stream_bufs_make(Mc5Forward *f, char *err)
{
  const Mc5Geometry *g = &f->w->geo;
  if (f->whole || g->n_dense >= g->n_layers)
    return true;
  const uint64_t n = f->max_tokens, K = (uint64_t)g->n_used, nk = n * K, E = (uint64_t)g->n_experts;
  const uint64_t ecap = mc5_read_entries(n, g), scap = mc5_read_slots(n, g);
  const bool ok = (f->h_sidx = malloc(nk * 4)) && (f->h_by = malloc(nk * 4)) && (f->h_rcnt = malloc(ecap * 4)) &&
                  (f->rkey = malloc(ecap * 8)) && (f->h_rgidx = malloc(scap * 4)) && (f->h_rhidx = malloc(scap * 4)) &&
                  (f->moe_build = malloc(f->moe_cap)) && (f->h_estart = malloc((E + 1) * 4)) &&
                  (f->h_run = malloc(E * 16)) && (f->h_ent = malloc(ecap * sizeof *f->h_ent)) &&
                  mc5_pinned(&f->bufs, &f->moe_pin, f->moe_cap) && mc5_pinned(&f->bufs, &f->pin_idx, nk * 4) &&
                  mc5_pinned(&f->bufs, &f->pin_w, nk * F);
  return ok || gpu_fail_alloc(f->ledger, err, "out of memory (streamed MoE staging)");
}
