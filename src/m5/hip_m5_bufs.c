/* Mistral 5 GPU buffers, phase-aliased scratch arena, coherent mapped controls, shared KV pool & streamed MoE */
#include <hip/hip_runtime_api.h>
#include <stdlib.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/run/gpu.h"

static uint64_t align16(uint64_t v) { return (v + 15u) & ~15ull; }

bool m5_ctrl_sync(const M5Forward *f)
{
  if (!f || !f->dev_ctrl)
    return true;
  return hipMemcpyAsync(f->dev_ctrl, f->pin_ctrl, f->ctrl_bytes, hipMemcpyHostToDevice, (hipStream_t)f->st) ==
         hipSuccess;
}

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

static bool fail_alloc(M5Forward *f, char *err, const char *why) { return gpu_fail_alloc(f->ledger, err, why); }

uint64_t m5_kv_page_bytes_fmt(const M5Geometry *g, bool has_mtp, bool kv_q4)
{
  if (!g)
    return 0;
  const M5KvFmt kf = kv_q4 ? M5_KV_Q4_0 : (g->fp8_kv_cache ? M5_KV_FP8 : M5_KV_BF16);
  const uint64_t kv_row = (uint64_t)m5_kv_row_bytes(kf, (uint32_t)g->head_dim);
  const uint64_t ix_row = (uint64_t)M5_IX_FP8_BYTES;
  uint64_t per_tok = (uint64_t)g->n_dsa * (kv_row + ix_row);
  if (has_mtp)
  {
    const M5KvFmt mf = kv_q4 ? M5_KV_Q4_0 : (g->mtp_fp8_kv ? M5_KV_FP8 : M5_KV_BF16);
    const uint64_t mtp_kv_row = (uint64_t)m5_kv_row_bytes(mf, (uint32_t)g->head_dim);
    per_tok += mtp_kv_row + ix_row;
  }
  return (uint64_t)KV_PAGE_TOKENS * per_tok;
}

uint64_t m5_kv_page_bytes(const M5Geometry *g, bool has_mtp) { return m5_kv_page_bytes_fmt(g, has_mtp, false); }

bool m5_bufs_make(M5Forward *f, uint32_t kv_tokens, char *err)
{
  const M5Geometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, lr = f->logit_rows;
  const uint64_t D = (uint64_t)g->n_embd, S = (uint64_t)g->n_streams, V = (uint64_t)g->n_vocab;
  const uint64_t HQ = (uint64_t)g->n_heads, HD = (uint64_t)g->head_dim;
  const uint64_t IH = (uint64_t)g->ix_heads, ID = (uint64_t)g->ix_dim, TOPK = (uint64_t)g->ix_topk;
  const uint64_t GH = (uint64_t)g->gdp_v_heads, GV = (uint64_t)g->gdp_v_dim, GP = (uint64_t)g->gdp_householder;
  const uint64_t K = (uint64_t)g->n_used, E = (uint64_t)g->n_experts;
  const uint64_t L = (uint64_t)g->latent_dim, ffe = (uint64_t)g->ff_exp;
  const uint64_t sh = ffe * (uint64_t)g->n_shared;
  const uint64_t nk = n * K;
  const uint64_t x16_t = (f->x16_tokens + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const uint64_t lr16 = ((lr < MM_MAX_TOKENS ? lr : MM_MAX_TOKENS) + MM_TILE - 1u) / MM_TILE * MM_TILE;

  /* Indexer score scratch aliases dsa_attn_scr (disjoint lifetimes): floor at <= 128 MiB when attn_scr is smaller */
  const uint64_t row_bytes = (uint64_t)f->max_ctx * M5_F + 2304u;
  uint64_t ixc = M5_IX_SCORE_CAP_BYTES / (row_bytes ? row_bytes : 1u);
  if (ixc < 1u)
    ixc = 1u;
  if (ixc > n)
    ixc = n;
  f->ix_chunk = (uint32_t)ixc;
  const uint64_t ix_min = m5_dsa_ix_scratch(f->ix_chunk, f->max_ctx);
  const uint64_t attn_one = m5_dsa_attn_scratch(1u, (uint32_t)HQ, (uint32_t)HD);
  uint64_t ac = M5_ATTN_SCR_CAP_BYTES / (attn_one ? attn_one : 1u);
  if (ac > n)
    ac = n;
  else if (ac >= MM_TILE)
    ac &= ~(uint64_t)(MM_TILE - 1u);
  f->attn_chunk = (uint32_t)(ac ? ac : 1u);
  f->dsa_attn_scr_bytes = m5_dsa_attn_scratch(f->attn_chunk, (uint32_t)HQ, (uint32_t)HD);
  f->dsa_ix_scr_bytes = max_u64(ix_min, f->dsa_attn_scr_bytes);

  const uint64_t ecap = moe_read_entries(n, (uint32_t)K, (uint32_t)E);
  const uint64_t scap = moe_read_slots(n, (uint32_t)K, (uint32_t)E);
  const uint64_t xe = max_u64(L, ffe);
  f->moe_cap = (3 * nk + 2 * scap + 5 * ecap + 3 * E) * 4 + 3 * ecap * sizeof(void *) + 16 * MOE_STAGE_ALIGN;
  Q4xExpertBounds bd;
  q4x_expert_bounds((uint32_t)nk, (uint32_t)E, &bd);
  const uint64_t whole_cap =
      (5 * (uint64_t)bd.entries + 2 * (uint64_t)bd.slots + 3 * E) * 4 + 3 * (uint64_t)bd.entries * sizeof(void *) +
      16 * MOE_STAGE_ALIGN;
  f->moe_dev_cap = max_u64(f->moe_cap, whole_cap);

  /* 1. Persistent step buffers (secondary stages skip logits/ids/argmax) */
  const GpuWant persist[] = {
      {&f->R, n * S * D * M5_F},
      {&f->xn, n * D * M5_F},
      {&f->x_sc, n * D * M5_F},
      {&f->h_out, n * D * M5_F},
      {&f->logits, f->is_primary ? lr * V * M5_F : 0},
      {&f->ids, f->is_primary ? lr * 4 : 0},
      {&f->argmax, f->is_primary ? ops_argmax_scratch((uint32_t)lr) : 0},
  };
  if (!gpu_bufs_alloc(&f->bufs, f->ledger, persist, sizeof persist / sizeof *persist) ||
      (f->is_primary && !m5_pinned(&f->bufs, &f->pin_ids, lr * 4)))
    return fail_alloc(f, err, "m5: GPU memory refused (persistent step buffers)");

  /* 2. Step controls: unified APU uses zero-copy mapped host memory; discrete GPU stages into a single
        contiguous pinned buffer mirrored to VRAM in one tiny async H2D copy per step (avoids PCIe stalls). */
  const uint64_t gdp_ptr_bytes = (uint64_t)(g->n_gdp ? g->n_gdp : 1) * M5_MAX_RUNS * sizeof(float *);
  if (ledger_is_discrete(f->ledger))
  {
    uint64_t off = 0;
    const uint64_t o_toff = off; off = align16(off + M5_MAX_RUNS * 4u);
    const uint64_t o_tlen = off; off = align16(off + M5_MAX_RUNS * 4u);
    const uint64_t o_pos0 = off; off = align16(off + M5_MAX_RUNS * 4u);
    const uint64_t o_pages = off; off = align16(off + M5_MAX_RUNS * sizeof(int32_t *));
    const uint64_t o_conv = off; off = align16(off + gdp_ptr_bytes);
    const uint64_t o_ssm = off; off = align16(off + gdp_ptr_bytes);
    const uint64_t o_tok = off; off = align16(off + n * 4u);
    const uint64_t o_seq = off; off = align16(off + n * 4u);
    const uint64_t o_pos = off; off = align16(off + n * 4u);
    f->ctrl_bytes = off;
    if (!m5_pinned(&f->bufs, &f->pin_ctrl, off) || !m5_alloc(&f->bufs, &f->dev_ctrl, off) ||
        !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_flags, &f->overflow, (2u + Q4X_TILE_RUNS) * 4u))
      return fail_alloc(f, err, "m5: step control allocation refused");
    f->pin_tok_off = (uint32_t *)(f->pin_ctrl + o_toff), f->tok_off = (uint32_t *)(f->dev_ctrl + o_toff);
    f->pin_tok_len = (uint32_t *)(f->pin_ctrl + o_tlen), f->tok_len = (uint32_t *)(f->dev_ctrl + o_tlen);
    f->pin_pos0 = (int32_t *)(f->pin_ctrl + o_pos0), f->pos0 = (int32_t *)(f->dev_ctrl + o_pos0);
    f->pin_pages = (const int32_t **)(f->pin_ctrl + o_pages), f->d_pages = (const int32_t **)(f->dev_ctrl + o_pages);
    f->pin_conv_ptrs = (float **)(f->pin_ctrl + o_conv), f->d_conv_ptrs = (float **)(f->dev_ctrl + o_conv);
    f->pin_ssm_ptrs = (float **)(f->pin_ctrl + o_ssm), f->d_ssm_ptrs = (float **)(f->dev_ctrl + o_ssm);
    f->pin_tok = (int32_t *)(f->pin_ctrl + o_tok), f->tok = (int32_t *)(f->dev_ctrl + o_tok);
    f->pin_seq_of = (uint32_t *)(f->pin_ctrl + o_seq), f->seq_of = (uint32_t *)(f->dev_ctrl + o_seq);
    f->pin_pos_of = (uint32_t *)(f->pin_ctrl + o_pos), f->pos_of = (uint32_t *)(f->dev_ctrl + o_pos);
  }
  else if (!gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_tok, &f->tok, n * 4) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_seq_of, &f->seq_of, n * 4) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_pos_of, &f->pos_of, n * 4) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_tok_off, &f->tok_off, M5_MAX_RUNS * 4) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_tok_len, &f->tok_len, M5_MAX_RUNS * 4) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_pos0, &f->pos0, M5_MAX_RUNS * 4) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_pages, &f->d_pages, M5_MAX_RUNS * sizeof(int32_t *)) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_conv_ptrs, &f->d_conv_ptrs, gdp_ptr_bytes) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_ssm_ptrs, &f->d_ssm_ptrs, gdp_ptr_bytes) ||
           !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_flags, &f->overflow, (2u + Q4X_TILE_RUNS) * 4u))
    return fail_alloc(f, err, "m5: mapped host memory refused (step controls)");
  f->pin_flags[0] = 0, f->pin_flags[1] = 0;
  f->fault = f->overflow + 1, f->run_live_h = (uint32_t *)(f->pin_flags + 2), f->run_live_d = (uint32_t *)(f->overflow + 2);
  f->ovf = (OverflowFlag){f->overflow, 8, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;

  /* 3. Phase-aliased device scratch arena */
  const GpuArenaSlice ph_head[] = {
      {(void **)&f->hx, lr * D * M5_F},
      {(void **)&f->x16_head, lr16 * D * 2},
  };
  const GpuArenaSlice ph_gdp[] = {
      {(void **)&f->gdp_qkv_in, n * (uint64_t)f->d_conv * M5_F},
      {(void **)&f->gdp_qkv_out, n * (uint64_t)f->d_conv * M5_F},
      {(void **)&f->gdp_z, n * GH * GV * M5_F},
      {(void **)&f->gdp_decay, n * GH * M5_F},
      {(void **)&f->gdp_beta, n * GH * GP * M5_F},
      {(void **)&f->gdp_o, n * GH * GV * M5_F},
      {(void **)&f->gdp_og, n * GH * GV * M5_F},
      {(void **)&f->gdp_out, n * D * M5_F},
      {(void **)&f->x16_gdp, x16_t * max_u64(D, GH * GV) * 2},
  };
  const GpuArenaSlice ph_dsa[] = {
      {(void **)&f->dsa_q, n * HQ * HD * M5_F},
      {(void **)&f->dsa_k, n * HD * M5_F},
      {(void **)&f->dsa_v, n * HD * M5_F},
      {(void **)&f->dsa_ik, n * ID * M5_F},
      {(void **)&f->dsa_iw, n * IH * M5_F},
      {(void **)&f->dsa_iqn, n * D * M5_F},
      {(void **)&f->dsa_iq, n * IH * ID * M5_F},
      {(void **)&f->dsa_iq_deq, n * IH * ID * M5_F},
      {(void **)&f->dsa_iw_sc, n * IH * M5_F},
      {(void **)&f->dsa_ao, n * HQ * HD * M5_F},
      {(void **)&f->dsa_out, n * D * M5_F},
      {(void **)&f->dsa_sel, n * TOPK * 4},
      {(void **)&f->dsa_npick, n * 4},
      {(void **)&f->dsa_ix_scr, f->dsa_ix_scr_bytes},
      {(void **)&f->x16_dsa, x16_t * max_u64(D, HQ * HD) * 2},
  };
  const GpuArenaSlice ph_dense[] = {
      {(void **)&f->ff_u, g->n_dense ? n * (uint64_t)g->n_ff * M5_F : 0},
      {(void **)&f->ff_a, g->n_dense ? n * (uint64_t)g->n_ff * M5_F : 0},
      {(void **)&f->ff_o, g->n_dense ? n * D * M5_F : 0},
      {(void **)&f->x16_dense, g->n_dense ? x16_t * max_u64(D, (uint64_t)g->n_ff) * 2 : 0},
  };
  bool stage_has_moe = f->has_mtp;
  for (int l = f->layer_lo; !stage_has_moe && l < f->layer_hi; l++)
    if (g->ffn_kind[l] == M5_FFN_MOE)
      stage_has_moe = true;
  const bool has_moe = stage_has_moe;
  bool need_eg_h = false;
  if (has_moe)
  {
    need_eg_h = !f->q8 || (L % 32u != 0u) || (ffe % 32u != 0u);
    for (int l = f->layer_lo; !need_eg_h && l < f->layer_hi; l++)
      if (g->ffn_kind[l] == M5_FFN_MOE &&
          (!q8_takes(f->w->layer[l].moe.exp_up->type) || !q8_takes(f->w->layer[l].moe.exp_down->type)))
        need_eg_h = true;
    if (!need_eg_h && f->has_mtp &&
        (!q8_takes(f->w->mtp.moe.exp_up->type) || !q8_takes(f->w->mtp.moe.exp_down->type)))
      need_eg_h = true;
  }
  const uint64_t moe_w = max_u64(max_u64(D, sh), L);
  const GpuArenaSlice moe_base[] = {
      {(void **)&f->sh_u, has_moe ? n * sh * M5_F : 0},
      {(void **)&f->sh_a, has_moe ? n * sh * M5_F : 0},
      {(void **)&f->sh_o, has_moe ? n * D * M5_F : 0},
      {(void **)&f->logit_r, has_moe ? n * E * M5_F : 0},
      {(void **)&f->wtok, has_moe ? nk * M5_F : 0},
      {(void **)&f->rin, has_moe ? n * L * M5_F : 0},
      {(void **)&f->idx, has_moe ? nk * 4 : 0},
      {(void **)&f->sidx, has_moe ? nk * 4 : 0},
      {(void **)&f->wsel, has_moe ? nk * M5_F : 0},
      {(void **)&f->rnorm, has_moe ? n * L * M5_F : 0},
      {(void **)&f->out_moe, has_moe ? n * D * M5_F : 0},
      {(void **)&f->x16_moe, has_moe ? x16_t * moe_w * 2 : 0},
      {(void **)&f->eg_u, has_moe ? nk * ffe * M5_F : 0},
      {(void **)&f->eg_y, has_moe ? nk * L * M5_F : 0},
      {(void **)&f->moe_dev, has_moe ? f->moe_dev_cap : 0},
  };
  const GpuArenaSlice moe_read[] = {
      {(void **)&f->xe16, has_moe ? scap * xe * 2 : 0},
  };
  const GpuArenaSlice moe_dec[] = {
      {(void **)&f->xq, has_moe ? n * L : 0},
      {(void **)&f->xqd, has_moe ? n * (L / 32u) * M5_F : 0},
      {(void **)&f->hq, has_moe ? (nk + MV_MAX_TOKENS) * ffe : 0},
      {(void **)&f->hqd, has_moe ? (nk + MV_MAX_TOKENS) * (ffe / 32u) * M5_F : 0},
      {(void **)&f->gidx, has_moe ? nk * 4 : 0},
      {(void **)&f->cnt, has_moe ? nk * 4 : 0},
      {(void **)&f->xrow, has_moe ? nk * 4 : 0},
      {(void **)&f->wptr, has_moe ? 3 * nk * sizeof(void *) : 0},
      {(void **)&f->eg_h, need_eg_h ? max_u64((nk + MV_MAX_TOKENS) * ffe, (nk + MV_MAX_TOKENS) * L) * M5_F : 0},
  };
  const uint64_t moe_b1 = gpu_arena_bytes(0, moe_base, sizeof moe_base / sizeof *moe_base);
  const uint32_t w4_chunk = (uint32_t)(n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK);
  const uint64_t w4_ent =
      (f->int4 && has_moe) ? (uint64_t)w4a4_route_max_entries((uint32_t)nk, (uint32_t)E, w4_chunk) : 0;
  const uint64_t w4_ffe = (ffe + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
  const GpuArenaSlice moe_w4[] = {
      {(void **)&f->w4_hq, (f->int4 && has_moe) ? w4a4_act_q_bytes((uint32_t)nk, (uint32_t)w4_ffe) : 0},
      {(void **)&f->w4_hsx, (f->int4 && has_moe) ? w4a4_act_sx_bytes((uint32_t)nk, (uint32_t)w4_ffe) : 0},
      {(void **)&f->w4_gidx, (f->int4 && has_moe) ? nk * 4 : 0},
      {(void **)&f->w4_cnt, (f->int4 && has_moe) ? w4_ent * 4 : 0},
      {(void **)&f->w4_xrow, (f->int4 && has_moe) ? w4_ent * 4 : 0},
      {(void **)&f->w4_wptr, (f->int4 && has_moe) ? 3 * w4_ent * sizeof(void *) : 0},
  };
  uint64_t moe_end = max_u64(gpu_arena_bytes(moe_b1, moe_read, 1), gpu_arena_bytes(moe_b1, moe_dec, 9));
  moe_end = max_u64(moe_end, gpu_arena_bytes(moe_b1, moe_w4, sizeof moe_w4 / sizeof *moe_w4));

  const GpuArenaSlice ph_mtp[] = {
      {(void **)&f->x16_mtp, f->has_mtp ? x16_t * (2 * D) * 2 : 0},
      {(void **)&f->mtp_e, f->has_mtp ? n * D * M5_F : 0},
      {(void **)&f->mtp_cat, f->has_mtp ? n * 2 * D * M5_F : 0},
  };
  uint64_t peak = gpu_arena_bytes(0, ph_head, 2);
  peak = max_u64(peak, gpu_arena_bytes(0, ph_gdp, sizeof ph_gdp / sizeof *ph_gdp));
  peak = max_u64(peak, gpu_arena_bytes(0, ph_dsa, sizeof ph_dsa / sizeof *ph_dsa));
  peak = max_u64(peak, gpu_arena_bytes(0, ph_dense, 4));
  peak = max_u64(peak, gpu_arena_bytes(0, ph_mtp, 3));
  peak = max_u64(peak, moe_end);
  f->scratch_bytes = gpu_arena_align(peak);
  if (!m5_alloc(&f->bufs, &f->scratch, f->scratch_bytes))
    return fail_alloc(f, err, "m5: GPU memory refused (phase-aliased scratch arena)");
  /* a vision build's image rows, a step's worth (spans lie within the step's tokens), made here so the fit counts
     them: not grown mid-serve past what auto-fit sized */
  if (f->vision && !m5_alloc(&f->bufs, &f->vis_dev, n * D * M5_F))
    return fail_alloc(f, err, "m5: GPU memory refused (vision span buffer)");
  f->vis_cap_rows = f->vision ? n : 0;
  if (f->int4)
  {
    uint64_t mw = max_u64(D, max_u64(HQ * HD, GH * GV));
    mw = max_u64(mw, max_u64(g->n_dense ? (uint64_t)g->n_ff : 0, max_u64(sh, L)));
    const uint64_t w4_w = (mw + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
    if (!m5_alloc(&f->bufs, &f->w4_q, w4a4_act_q_bytes((uint32_t)n, (uint32_t)w4_w)) ||
        !m5_alloc(&f->bufs, &f->w4_sx, w4a4_act_sx_bytes((uint32_t)n, (uint32_t)w4_w)))
      return fail_alloc(f, err, "m5: GPU memory refused (W4A4 activation buffer)");
  }

  gpu_arena_carve(f->scratch, 0, ph_head, 2);
  gpu_arena_carve(f->scratch, 0, ph_gdp, sizeof ph_gdp / sizeof *ph_gdp);
  gpu_arena_carve(f->scratch, 0, ph_dsa, sizeof ph_dsa / sizeof *ph_dsa);
  gpu_arena_carve(f->scratch, 0, ph_dense, 4);
  gpu_arena_carve(f->scratch, 0, ph_mtp, 3);
  gpu_arena_carve(f->scratch, 0, moe_base, sizeof moe_base / sizeof *moe_base);
  gpu_arena_carve(f->scratch, moe_b1, moe_read, 1);
  gpu_arena_carve(f->scratch, moe_b1, moe_dec, 9);
  gpu_arena_carve(f->scratch, moe_b1, moe_w4, sizeof moe_w4 / sizeof *moe_w4);
  f->dsa_attn_scr = f->dsa_ix_scr; /* disjoint: ix_select completes before m5_dsa_attn reads dsa_attn_scr */
  f->xg = f->eg_h; /* disjoint: xg dies before clamped_relu2 writes eg_h */

  /* 4. Optional MTP working buffers (mtp_e/cat in ph_mtp; mtp_x/tmp/h alias dead trunk f->R when S >= 3) */
  if (f->has_mtp)
  {
    const GpuWant mtp_small[] = {
        {&f->mtp_in_h, (uint64_t)M5_MAX_RUNS * D * M5_F},
        {&f->mtp_out_h, (uint64_t)M5_MAX_RUNS * D * M5_F},
        {&f->mtp_top_scr, q4x_top_scratch(M5_MAX_RUNS)},
    };
    const GpuWant mtp_work[] = {{&f->mtp_x, n * D * M5_F}, {&f->mtp_tmp, n * D * M5_F}, {&f->mtp_h, n * D * M5_F}};
    if (S >= 3u)
      f->mtp_x = f->R, f->mtp_tmp = f->R + n * D, f->mtp_h = f->R + 2 * n * D;
    if ((S < 3u && !gpu_bufs_alloc(&f->bufs, f->ledger, mtp_work, sizeof mtp_work / sizeof *mtp_work)) ||
        !gpu_bufs_alloc(&f->bufs, f->ledger, mtp_small, sizeof mtp_small / sizeof *mtp_small) ||
        !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->mtp_id_host, &f->mtp_id_dev, M5_MAX_RUNS * 4) ||
        !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->mtp_p_host, &f->mtp_p_dev, M5_MAX_RUNS * M5_F))
      return fail_alloc(f, err, "m5: GPU memory refused (MTP working buffers)");
  }

  /* 5. Shared paged KV + indexer K pool (primary owns logical KvPool; each stage allocates its DSA layers' slabs) */
  const uint32_t kvt = kv_tokens ? kv_tokens : f->max_ctx;
  const uint32_t pages = kv_pages_for(kvt, KV_PAGE_TOKENS);
  if (f->is_primary && !(f->kv_pool = kv_pool_create(pages, KV_PAGE_TOKENS, err)))
    return false;
  const uint64_t kv_row = (uint64_t)m5_kv_row_bytes(f->kv_fmt, (uint32_t)HD);
  const uint64_t ix_row = (uint64_t)M5_IX_FP8_BYTES;
  f->kv_page_stride = (uint64_t)KV_PAGE_TOKENS * kv_row;
  f->ix_page_stride = (uint64_t)KV_PAGE_TOKENS * ix_row;
  const uint64_t kv_slab = (uint64_t)pages * f->kv_page_stride;
  const uint64_t ix_slab = (uint64_t)pages * f->ix_page_stride;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    if (g->is_gdp[l])
      continue;
    const int d = g->dsa_idx[l];
    if (!m5_alloc(&f->bufs, &f->kv_pool_dev[d], kv_slab) || !m5_alloc(&f->bufs, &f->ix_pool_dev[d], ix_slab))
      return fail_alloc(f, err, "m5: GPU memory refused (shared KV pool)");
    f->kv_bytes += kv_slab + ix_slab;
  }
  if (f->is_primary && f->has_mtp)
  {
    const uint64_t mtp_kv_row = (uint64_t)m5_kv_row_bytes(f->mtp_kv_fmt, (uint32_t)HD);
    f->mtp_kv_page_stride = (uint64_t)KV_PAGE_TOKENS * mtp_kv_row;
    const uint64_t mtp_kv_slab = (uint64_t)pages * f->mtp_kv_page_stride;
    if (!m5_alloc(&f->bufs, &f->mtp_kv_pool, mtp_kv_slab) || !m5_alloc(&f->bufs, &f->mtp_ix_pool, ix_slab))
      return fail_alloc(f, err, "m5: GPU memory refused (MTP KV pool)");
    f->kv_bytes += mtp_kv_slab + ix_slab;
  }

  if (f->is_primary && (!(f->slot = malloc(n * 4)) || !(f->last_tok = malloc(n * 4))))
    return osmos_fail(err, "out of memory (kept slot / token table)");
  return true;
}

bool m5_stream_bufs_make(M5Forward *f, char *err)
{
  const M5Geometry *g = &f->w->geo;
  if (f->whole || !f->n_moe_slots)
    return true;
  const uint64_t n = f->max_tokens, K = (uint64_t)g->n_used, nk = n * K;
  const uint64_t ecap = moe_read_entries(n, (uint32_t)K, (uint32_t)g->n_experts);
  const uint64_t scap = moe_read_slots(n, (uint32_t)K, (uint32_t)g->n_experts);
  const bool ok = (f->h_rcnt = malloc(ecap * 4)) && (f->rkey = malloc(ecap * 8)) &&
                  (f->h_rgidx = malloc(scap * 4)) && (f->h_rhidx = malloc(scap * 4)) &&
                  (f->moe_build = malloc(f->moe_cap)) && (f->h_estart = malloc(((size_t)g->n_experts + 1) * 4)) &&
                  (f->h_run = malloc((size_t)g->n_experts * 16)) && (f->h_ent = malloc(ecap * sizeof *f->h_ent)) &&
                  (f->h_sidx = malloc(nk * 4)) && (f->h_by = malloc(nk * 4)) &&
                  m5_pinned(&f->bufs, &f->moe_pin, f->moe_cap) && m5_pinned(&f->bufs, &f->pin_idx, nk * 4) &&
                  m5_pinned(&f->bufs, &f->pin_gidx, nk * 4) && m5_pinned(&f->bufs, &f->pin_w, nk * M5_F);
  return ok || fail_alloc(f, err, "out of memory (streamed MoE staging)");
}
