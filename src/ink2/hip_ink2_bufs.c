/* Inkling-2 GPU buffers, phase-aliased scratch arena, KV pool, and headroom checks (ink2_impl.h) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

bool ink2_dalloc(Ink2Forward *f, void **p, uint64_t bytes) { return gpu_bufs_one(&f->bufs, f->ledger, p, bytes); }

static bool mem_left(uint64_t *left)
{
  size_t free_b = 0, total = 0;
  if (hipMemGetInfo(&free_b, &total) != hipSuccess)
    return false;
  *left = fit_room((uint64_t)free_b, fit_ram_available(), FIT_RAM_FREE);
  return true;
}

bool ink2_room_left_past(Ink2Forward *f, uint64_t more, const char *after, char *err)
{
  uint64_t left = 0;
  if (f->ledger)
    left = ledger_left_settled(f->ledger) + FIT_HEADROOM;
  else if (!mem_left(&left))
    return osmos_fail(err, "a GPU call failed (the memory left)");
  if (left >= more && left - more >= FIT_HEADROOM)
    return true;
  if (err)
    snprintf(err, OSMOS_ERR,
             "GPU memory: %.2f GiB left after %s, under the %.0f GiB headroom required",
             left >= more ? (double)(left - more) / (1ull << 30) : -(double)(more - left) / (1ull << 30), after,
             (double)FIT_HEADROOM / (1ull << 30));
  return false;
}

bool ink2_room_left(Ink2Forward *f, const char *after, char *err) { return ink2_room_left_past(f, 0, after, err); }

uint64_t ink2_kv_page_bytes(const Ink2Geometry *g, bool values_q8, const Ink2Mtp *mtp)
{
  if (!g)
    return 0;
  const uint64_t kv_r = (uint64_t)KV_PAGE_TOKENS * (uint64_t)g->n_kv_heads *
                        (INK2_KV8_RECORD + (values_q8 ? INK2_KV8_RECORD : INK2_KV5_RECORD));
  uint64_t page_b = 0;
  for (int sl = 0; sl < g->n_slots; sl++)
    if (!ink2_slot_sliding(g, sl))
      page_b += kv_r;
  if (mtp)
  {
    const uint64_t mb = (uint64_t)KV_PAGE_TOKENS * (uint64_t)mtp->n_kv_heads * INK2_MTP_HEAD * sizeof(uint16_t);
    for (int l = 0; l < mtp->n_layers; l++)
      if (!mtp->local[l])
        page_b += 2 * mb;
  }
  return page_b;
}

static AttnCoreDesc attn_desc(const Ink2Forward *f, bool full)
{
  const Ink2Geometry *g = &f->w->geo;
  const uint32_t window = (uint32_t)g->window, D = (uint32_t)g->head_dim;
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads,
                        .kv_heads = (uint32_t)g->n_kv_heads,
                        .dk = D,
                        .dv = D,
                        .k_rows = full ? ATTN_ROWS_KV8 : ATTN_ROWS_F16,
                        .v_rows = full ? (f->v8 ? ATTN_ROWS_KV8 : ATTN_ROWS_KV5) : ATTN_ROWS_F16,
                        .window = full ? 0u : window,
                        .scaling = 1.0f / sqrtf((float)D),
                        .term = ATTN_TERM_REL,
                        .d_rel = (uint32_t)g->d_rel,
                        .extent = full ? (uint32_t)g->rel_extent : window,
                        .sink = ATTN_SINK_TOKEN,
                        .gate = ATTN_GATE_VALUE,
                        .block = ATTN_BLOCK_TOKENS,
                        .max_tokens = f->max_tokens,
                        .max_keys = full ? f->max_ctx : window + f->max_tokens + ATTN_TILE,
                        .page_size = full ? KV_PAGE_TOKENS : 0u};
}

uint64_t ink2_mtp_attn_scratch_one(const Ink2Forward *f, uint32_t B)
{
  if (!f || !f->mtp)
    return 0;
  uint64_t need = 0;
  for (int l = 0; l < f->mtp->n_layers; l++)
  {
    const AttnCoreDesc ad = ink2_mtp_desc(f, l, B);
    const uint64_t s = attn_core_scratch(&ad);
    if (s > need)
      need = s;
  }
  return need;
}

static void mtp_slices(const Ink2Forward *f, GpuArenaSlice seed[3], GpuArenaSlice draft[22])
{
  const Ink2Mtp *m = f->mtp;
  Ink2MtpDev *d = (Ink2MtpDev *)&f->md;
  const uint64_t C = (uint64_t)m->n_embd, R = (uint64_t)m->rank, T = f->max_tokens, B = (uint64_t)m->block,
                 VR = f->w->output->dims[1], KV = (uint64_t)m->n_kv_heads * INK2_MTP_HEAD,
                 Q = (uint64_t)m->n_heads * INK2_MTP_HEAD, F = (uint64_t)m->ff,
                 wide = max_u64(max_u64(F, Q), C), N = INK2_DRAFT_LANES, NB = N * B, NS = N * (B - 1),
                 X16 = (NB + MM_TILE - 1) / MM_TILE * MM_TILE;
  seed[0] = (GpuArenaSlice){(void **)&d->mix, T * C * 4};
  seed[1] = (GpuArenaSlice){(void **)&d->kctx, T * KV * 4};
  seed[2] = (GpuArenaSlice){(void **)&d->vctx, T * KV * 4};
  const GpuArenaSlice dr[22] = {
      {(void **)&d->x, NB * C * 4},
      {(void **)&d->res, NB * C * 4},
      {(void **)&d->nrm, NB * C * 4},
      {(void **)&d->q, NB * Q * 4},
      {(void **)&d->kb, NB * KV * 4},
      {(void **)&d->vb, NB * KV * 4},
      {(void **)&d->att, NB * Q * 4},
      {(void **)&d->ob, NB * C * 4},
      {(void **)&d->g, NB * F * 4},
      {(void **)&d->u, NB * F * 4},
      {(void **)&d->hf, NS * 2 * C * 4},
      {(void **)&d->inv, NS * 3 * R * 4},
      {(void **)&d->vec, N * 2 * R * 4},
      {(void **)&d->p, N * 3 * R * 4},
      {(void **)&d->state, N * R * 4},
      {(void **)&d->latent, N * R * 4},
      {(void **)&d->corr, N * VR * 4},
      {(void **)&d->base, NS * VR * 4},
      {(void **)&d->lg, N * ink2_mtp_pick_scratch()},
      {(void **)&d->scr, N * ink2_mtp_attn_scratch_one(f, (uint32_t)B)},
      {(void **)&d->f_rnn, N * C * 4},
      {&d->x16, X16 * wide * 2},
  };
  for (int i = 0; i < 22; i++)
    draft[i] = dr[i];
}

uint64_t ink2_mtp_scratch_bytes(const Ink2Forward *f)
{
  if (!f->mtp)
    return 0;
  GpuArenaSlice seed[3], draft[22];
  mtp_slices(f, seed, draft);
  return max_u64(gpu_arena_bytes(0, seed, 3), gpu_arena_bytes(0, draft, 22));
}

void ink2_mtp_bind_scratch(Ink2Forward *f)
{
  if (!f->mtp)
    return;
  GpuArenaSlice seed[3], draft[22];
  mtp_slices(f, seed, draft);
  (void)gpu_arena_carve(f->scratch, 0, seed, 3);
  (void)gpu_arena_carve(f->scratch, 0, draft, 22);
}

bool ink2_buffers(Ink2Forward *f, char *err)
{
  const Ink2Geometry *g = &f->w->geo;
  const uint64_t T = f->max_tokens, C = (uint64_t)g->n_embd, H = (uint64_t)g->n_heads,
                 KV = (uint64_t)g->n_kv_heads, D = (uint64_t)g->head_dim, R = (uint64_t)g->d_rel,
                 taps = (uint64_t)g->conv, E = (uint64_t)g->n_experts, K = (uint64_t)g->n_used,
                 F = (uint64_t)g->ff_exp, VR = f->w->output->dims[1], P = T * K,
                 G = g->loop.passes ? (uint64_t)g->loop.gate_rank : 0;
  const uint64_t max_cf = max_u64(C, F);
  const uint64_t xe_slots = ink2_table_slots(P, E);
  if (xe_slots * max_cf > UINT32_MAX)
    return osmos_fail(err, "ink2: MoE tile offset exceeds uint32_t (reduce max_tokens)");

  uint64_t ch = max_u64(H * D, C);
  if (g->loop.passes)
    ch = max_u64(ch, max_u64(2 * C, G));
  uint64_t x16_rows = (T + MM_TILE - 1) / MM_TILE * MM_TILE;
  if (f->df)
  {
    const Q4xDflashGeometry *dg = &f->df->geo;
    const uint64_t df_wide = max_u64((uint64_t)dg->n_taps * (uint64_t)dg->n_embd,
                                     max_u64((uint64_t)dg->ff, (uint64_t)dg->n_heads * (uint64_t)dg->head_dim));
    ch = max_u64(ch, df_wide);
    const uint64_t df_r = ((uint64_t)dg->block * INK2_DRAFT_LANES + MM_TILE - 1) / MM_TILE * MM_TILE;
    x16_rows = max_u64(x16_rows, df_r);
    f->df_ring = df_ring_size((uint32_t)dg->window, INK2_MAX_BACK, f->max_ctx);
    Q4xDflashGeometry gw = *dg;
    gw.block = dg->block * INK2_DRAFT_LANES;
    f->df_scratch_end = df_buffers_scratch_bytes(&gw, f->max_tokens, f->max_ctx, f->df_ring);
  }
  f->x16_rows = (uint32_t)x16_rows;

  const uint32_t head = ink2_mat_type(f, f->w->output);
  f->head_rows =
      ink2_mm_takes(f, head, (uint32_t)VR, (uint32_t)C) ? MM_TILE * mm_col_tiles(head, MM_MAX_TOKENS) : MV_MAX_TOKENS;
  if (f->head_rows > f->logit_rows && !f->df)
    f->head_rows = f->logit_rows;
  const uint64_t head_bytes = VR > f->vocab ? (uint64_t)f->head_rows * VR * 4 : 0;

  /* compact bx16 offsets: 0..1 k/v norms (C), 2..4 loop ctrl concats (2*C), 5 packed 3*G gates */
  uint64_t bx_off = 0;
  for (int i = 0; i < 2; i++)
    f->bx16_off[i] = bx_off, bx_off = gpu_arena_align(bx_off + (uint64_t)MM_BATCH_TOKENS * C * 2);
  if (g->loop.passes)
  {
    for (int i = 2; i < 5; i++)
      f->bx16_off[i] = bx_off, bx_off = gpu_arena_align(bx_off + (uint64_t)MM_BATCH_TOKENS * 2 * C * 2);
    f->bx16_off[5] = bx_off, bx_off = gpu_arena_align(bx_off + 3ull * MM_BATCH_TOKENS * G * 2);
  }

  /* sliding-window large-run staging (runs > win_step) & compaction staging (wk rows) */
  f->win_step = f->max_tokens < INK2_WIN_STEP ? f->max_tokens : INK2_WIN_STEP;
  const uint64_t wk = (uint64_t)g->window - 1 + ATTN_TILE - 1 + INK2_MAX_BACK;
  const uint64_t max_large = T > f->win_step ? T / (f->win_step + 1) : 0;
  f->sw_rows = (uint32_t)(max_large ? T + max_large * wk : 0);
  f->sw_stage_bytes = wk * KV * D * 2;

  const AttnCoreDesc full = attn_desc(f, true), win = attn_desc(f, false);
  f->fa_bytes = max_u64(attn_core_scratch(&full), attn_core_scratch(&win));

  /* Phase A (Attention + Loop Control): base (msg + q..dyn) + max(A1 pre-attn, A2 attn+out+sw) */
  const GpuArenaSlice ph_a_base[] = {
      {(void **)&f->msg, g->loop.passes ? INK2_CTRLS * T * C * 4 : 0},
      {(void **)&f->q, T * H * D * 4},
      {(void **)&f->gate, T * H * D * 4},
      {(void **)&f->rel, T * H * R * 4},
      {(void **)&f->sink, T * H * 4},
      {(void **)&f->k, T * KV * D * 4},
      {(void **)&f->v, T * KV * D * 4},
      {(void **)&f->dyn, 2 * T * KV * taps * 4},
  };
  const uint64_t a_sub = gpu_arena_bytes(0, ph_a_base, sizeof ph_a_base / sizeof *ph_a_base);
  const GpuArenaSlice ph_a1_pre[] = {
      {(void **)&f->cgate, g->loop.passes ? T * G * 4 : 0},
      {(void **)&f->cgain, g->loop.passes ? T * C * 4 : 0},
      {(void **)&f->cforget, g->loop.passes ? T * C * 4 : 0},
      {(void **)&f->ccat, (g->loop.passes && !f->ctrl_down_all_mm) ? 2 * T * C * 4 : 0},
      {(void **)&f->cgate3, g->loop.passes ? 3ull * MM_BATCH_TOKENS * G * 4 : 0},
      {(void **)&f->cgain3, g->loop.passes ? 3ull * MM_BATCH_TOKENS * C * 4 : 0},
      {(void **)&f->cforget3, g->loop.passes ? 3ull * MM_BATCH_TOKENS * C * 4 : 0},
  };
  const GpuArenaSlice ph_a1_post[] = {
      {(void **)&f->a3, 3 * T * C * 4}, /* f->tmp aliases f->a3 (disjoint: A1 vs A3/Phase C) */
      {(void **)&f->kn, T * C * 4},
      {(void **)&f->vn, T * C * 4},
      {(void **)&f->ctl, g->loop.passes ? 3 * T * C * 4 : 0},
  };
  const GpuArenaSlice ph_a2[] = {
      {(void **)&f->att, T * H * D * 4},
      {(void **)&f->o, T * C * 4},
      {&f->fa_sc, f->fa_bytes},
      {&f->sw_stage, f->sw_stage_bytes},
      {(void **)&f->sw_k, (uint64_t)f->sw_rows * KV * D * 2},
      {(void **)&f->sw_v, (uint64_t)f->sw_rows * KV * D * 2},
  };
  const uint64_t tmp_off = gpu_arena_bytes(a_sub, ph_a1_pre, sizeof ph_a1_pre / sizeof *ph_a1_pre);
  const uint64_t ph_a_end = max_u64(gpu_arena_bytes(tmp_off, ph_a1_post, sizeof ph_a1_post / sizeof *ph_a1_post),
                                    gpu_arena_bytes(a_sub, ph_a2, sizeof ph_a2 / sizeof *ph_a2));

  /* Phase C (Final Norm & LM Head): f->tmp sits at a3's offset; f->head follows max(f->tmp, f->df_buf) */
  const uint64_t head_off = gpu_arena_align(max_u64(tmp_off + T * C * 4, f->df_scratch_end));
  const uint64_t ph_c_end = head_bytes ? head_off + head_bytes : 0;

  /* Phase B (MoE): common (logit, pick, ed, moe, eg, t_sg/su/a) + max(FP16 eu+xe16+whole_t, Q8 q_x..q_wptr) */
  Q4xExpertBounds bd;
  q4x_expert_bounds((uint32_t)P, (uint32_t)E, &bd);
  f->t_entries = bd.entries;
  const GpuArenaSlice ph_b_base[] = {
      {(void **)&f->logit, T * E * 4},
      {(void **)&f->pick, 2 * P * 4},
      {(void **)&f->ed, P * C * 4},
      {(void **)&f->moe, T * C * 4},
      {(void **)&f->eg, P * F * 4},
      {(void **)&f->t_sg, P * 4},
      {(void **)&f->t_su, P * 4},
      {(void **)&f->t_a, P * 4},
  };
  const uint64_t b_sub = gpu_arena_bytes(0, ph_b_base, sizeof ph_b_base / sizeof *ph_b_base);
  const GpuArenaSlice ph_b_fp16[] = {
      {(void **)&f->eu, P * F * 4},
      {&f->xe16, xe_slots * max_cf * 2},
      {(void **)&f->t_ptr, 3ull * bd.entries * sizeof(void *)},
      {(void **)&f->t_cnt, (uint64_t)bd.entries * 4},
      {(void **)&f->t_xg, (uint64_t)bd.entries * 4},
      {(void **)&f->t_yg, (uint64_t)bd.entries * 4},
      {(void **)&f->t_xd, (uint64_t)bd.entries * 4},
      {(void **)&f->t_yd, (uint64_t)bd.entries * 4},
      {(void **)&f->t_gidx, (uint64_t)bd.slots * 4},
      {(void **)&f->t_hidx, (uint64_t)bd.slots * 4},
      {(void **)&f->t_where, P * 4},
      {(void **)&f->t_off, 3 * E * 4},
  };
  const GpuArenaSlice ph_b_q8[] = {
      {(void **)&f->q_x, f->q8_any ? T * C : 0},
      {(void **)&f->q_xd, f->q8_any ? T * (C / 32) * 4 : 0},
      {(void **)&f->q_h, f->q8_any ? P * F : 0},
      {(void **)&f->q_hd, f->q8_any ? P * (F / 32) * 4 : 0},
      {(void **)&f->q_gidx, f->q8_any ? P * 4 : 0},
      {(void **)&f->q_sidx, f->q8_any ? P * 4 : 0},
      {(void **)&f->q_cnt, f->q8_any ? P * 4 : 0},
      {(void **)&f->q_xrow, f->q8_any ? P * 4 : 0},
      {(void **)&f->q_wptr, f->q8_any ? 3 * P * sizeof(void *) : 0},
  };
  const bool w4_moe =
      f->int4 && E <= W4A4_ROUTE_MAX_EXPERTS && K <= W4A4_ROUTE_MAX_K && C % W4A4_GROUP == 0 && F % W4A4_GROUP == 0;
  const uint64_t w4_chunk = T < W4A4_GROUP_CHUNK ? T : W4A4_GROUP_CHUNK;
  const uint64_t w4_ent = w4_moe ? (uint64_t)w4a4_route_max_entries((uint32_t)P, (uint32_t)E, (uint32_t)w4_chunk) : 0;
  const GpuArenaSlice ph_b_w4[] = {
      {(void **)&f->w4_eu, w4_moe ? P * F * 4 : 0},
      {(void **)&f->w4_q, w4_moe ? max_u64(w4a4_act_q_bytes((uint32_t)T, (uint32_t)C),
                                           w4a4_act_q_bytes((uint32_t)P, (uint32_t)F)) : 0},
      {(void **)&f->w4_sx, w4_moe ? max_u64(w4a4_act_sx_bytes((uint32_t)T, (uint32_t)C),
                                            w4a4_act_sx_bytes((uint32_t)P, (uint32_t)F)) : 0},
      {(void **)&f->w4_gidx, w4_moe ? P * 4 : 0},
      {(void **)&f->w4_sidx, w4_moe ? P * 4 : 0},
      {(void **)&f->w4_cnt, w4_moe ? w4_ent * 4 : 0},
      {(void **)&f->w4_xrow, w4_moe ? w4_ent * 4 : 0},
      {(void **)&f->w4_wptr, w4_moe ? 3 * w4_ent * sizeof(void *) : 0},
  };
  const uint64_t ph_b_end = max_u64(
      max_u64(gpu_arena_bytes(b_sub, ph_b_fp16, sizeof ph_b_fp16 / sizeof *ph_b_fp16),
              gpu_arena_bytes(b_sub, ph_b_q8, sizeof ph_b_q8 / sizeof *ph_b_q8)),
      gpu_arena_bytes(b_sub, ph_b_w4, sizeof ph_b_w4 / sizeof *ph_b_w4));

  const uint64_t ph_d_end = max_u64(ink2_mtp_scratch_bytes(f), f->df_scratch_end);
  f->scratch_bytes = max_u64(max_u64(ph_a_end, ph_b_end), max_u64(ph_c_end, ph_d_end));

  if (g->loop.passes)
  {
    const uint64_t core = (uint64_t)(g->loop.end - g->loop.start);
    f->maxbank = core / (uint64_t)g->res_block > 1 ? (uint32_t)(core / (uint64_t)g->res_block - 1) : 0;
  }

  /* Persistent cross-layer / cross-step device buffers */
  const uint64_t w4_ch = (ch + W4A4_GROUP - 1) / W4A4_GROUP * W4A4_GROUP;
  const GpuArenaSlice persist[] = {
      {&f->scratch, f->scratch_bytes},
      {(void **)&f->h, T * C * 4},
      {(void **)&f->blocks, T * f->maxb * C * 4},
      {(void **)&f->xn, T * C * 4},
      {(void **)&f->r, T * C * 4},
      {&f->x16, x16_rows * ch * 2},
      {&f->bx16, bx_off},
      {(void **)&f->w4_x_q, f->int4 ? w4a4_act_q_bytes((uint32_t)T, (uint32_t)w4_ch) : 0},
      {(void **)&f->w4_x_sx, f->int4 ? w4a4_act_sx_bytes((uint32_t)T, (uint32_t)w4_ch) : 0},
      {(void **)&f->logits, (uint64_t)f->logit_rows * f->vocab * 4},
      {(void **)&f->gid, T * 4},
      {&f->amax, ops_argmax_scratch((uint32_t)T)},
      {(void **)&f->res_sc, INK2_RES_SCRATCH * 4},
      {(void **)&f->pre_h, g->loop.passes ? T * C * 4 : 0},
      {(void **)&f->bank, (g->loop.passes && f->maxbank) ? T * f->maxbank * C * 4 : 0},
      {(void **)&f->bank_out, g->loop.passes ? T * C * 4 : 0},
  };
  for (size_t i = 0; i < sizeof persist / sizeof *persist; i++)
    if (persist[i].bytes && !ink2_dalloc(f, persist[i].p, persist[i].bytes))
      return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the step's buffers)");

  /* Carve disjoint phases inside f->scratch */
  (void)gpu_arena_carve(f->scratch, 0, ph_a_base, sizeof ph_a_base / sizeof *ph_a_base);
  (void)gpu_arena_carve(f->scratch, a_sub, ph_a1_pre, sizeof ph_a1_pre / sizeof *ph_a1_pre);
  (void)gpu_arena_carve(f->scratch, tmp_off, ph_a1_post, sizeof ph_a1_post / sizeof *ph_a1_post);
  (void)gpu_arena_carve(f->scratch, a_sub, ph_a2, sizeof ph_a2 / sizeof *ph_a2);
  f->tmp = f->a3;
  f->head = head_bytes ? (float *)((uint8_t *)f->scratch + head_off) : NULL;
  (void)gpu_arena_carve(f->scratch, 0, ph_b_base, sizeof ph_b_base / sizeof *ph_b_base);
  (void)gpu_arena_carve(f->scratch, b_sub, ph_b_fp16, sizeof ph_b_fp16 / sizeof *ph_b_fp16);
  (void)gpu_arena_carve(f->scratch, b_sub, ph_b_q8, sizeof ph_b_q8 / sizeof *ph_b_q8);
  (void)gpu_arena_carve(f->scratch, b_sub, ph_b_w4, sizeof ph_b_w4 / sizeof *ph_b_w4);
  ink2_mtp_bind_scratch(f);

  for (int k = 0; k < 2; k++)
    if (!(f->attn[k] = attn_core_create(k ? &full : &win, f->fa_sc, f->fa_bytes, err)))
      return false;

  /* Coherent mapped tokens & overflow flag (zero H2D/D2H SDMA copies per step) */
  if (!gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_tok, &f->ids_d, T * 4) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->pin_overflow, &f->overflow, 4))
    return gpu_fail_alloc(f->ledger, err, "mapped memory refused (tokens or overflow flag)");
  *f->pin_overflow = 0;
  f->ovf = (OverflowFlag){f->overflow, 4, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;
  if (!(f->slot = malloc(T * sizeof *f->slot)))
    return osmos_fail(err, "out of memory (logit slots)");
  return true;
}

bool ink2_kv_pool_make(Ink2Forward *f, uint32_t kv_tokens, char *err)
{
  const Ink2Geometry *g = &f->w->geo;
  const uint32_t kv_pages = kv_pages_for(kv_tokens, KV_PAGE_TOKENS);
  if (!(f->kv_pool = kv_pool_create(kv_pages, KV_PAGE_TOKENS, err)))
    return false;
  const uint64_t kv = (uint64_t)g->n_kv_heads;
  const uint64_t kb = (uint64_t)kv_pages * KV_PAGE_TOKENS * kv * INK2_KV8_RECORD;
  const uint64_t vb = (uint64_t)kv_pages * KV_PAGE_TOKENS * kv * (f->v8 ? INK2_KV8_RECORD : INK2_KV5_RECORD);
  for (int sl = 0; sl < g->n_slots; sl++)
  {
    if (ink2_slot_sliding(g, sl))
      continue;
    if (!ink2_dalloc(f, &f->k_pool[sl], kb) || !ink2_dalloc(f, &f->v_pool[sl], vb))
      return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the KV cache pool)");
    f->kv_bytes += kb + vb;
  }
  return true;
}

/* Streamed-MoE staging buffers: allocated ONLY when !f->whole (saves ~17 MiB GPU/pinned/heap on whole builds) */
bool ink2_stream_bufs_make(Ink2Forward *f, char *err)
{
  if (f->whole)
    return true;
  const Ink2Geometry *g = &f->w->geo;
  const uint64_t T = f->max_tokens, E = (uint64_t)g->n_experts, K = (uint64_t)g->n_used, P = T * K;
  const uint64_t tb = ink2_table_bytes(P, E);
  const bool need_guess = P >= E;
  if (!ink2_dalloc(f, &f->m_dev, tb) ||
      (need_guess && (!ink2_dalloc(f, (void **)&f->gpick, P * 4) || !ink2_dalloc(f, (void **)&f->gw, P * 4))) ||
      !gpu_bufs_host(&f->bufs, f->ledger, &f->hpick, 2 * P * 4) ||
      (need_guess && !gpu_bufs_host(&f->bufs, f->ledger, &f->hgpick, P * 4)) ||
      !gpu_bufs_host(&f->bufs, f->ledger, &f->m_host, tb))
    return gpu_fail_alloc(f->ledger, err, "GPU/pinned memory refused (streamed MoE staging)");
  f->m_at = malloc((E + 1) * sizeof *f->m_at);
  f->m_by = malloc(P * sizeof *f->m_by);
  f->m_ent = malloc(ink2_table_entries(P, E) * sizeof *f->m_ent);
  f->m_run = malloc(4 * E * sizeof *f->m_run);
  f->m_ex = malloc(E * sizeof *f->m_ex);
  f->m_cold = malloc(E * sizeof *f->m_cold);
  f->m_gidx = malloc(ink2_table_slots(P, E) * 4);
  f->m_hidx = malloc(ink2_table_slots(P, E) * 4);
  f->m_build = malloc(tb);
  if (!f->m_at || !f->m_by || !f->m_ent || !f->m_run || !f->m_ex || !f->m_cold || !f->m_gidx ||
      !f->m_hidx || !f->m_build)
    return osmos_fail(err, "out of memory (streamed MoE tables)");
  return true;
}
