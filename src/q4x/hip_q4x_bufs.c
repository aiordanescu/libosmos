/* Qwen's forward buffers (q4x_impl.h): step buffers (layer_part-only capped to min(max_tokens, MM_MAX_TOKENS) and
   aliased across mutually exclusive PLE / DeltaNet / Attention / Shared / Mixer / MTP transient phases), isolated
   drafter overflow slot, MTP buffers, and DFlash2 buffers */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q8.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/qtype.h"
#include "q4x_impl.h"

#define F sizeof(float)

bool q4x_alloc(Q4xForward *f, void *p, uint64_t bytes) { return gpu_bufs_one(&f->bufs, f->ledger, p, bytes); }
bool q4x_pinned(Q4xForward *f, void *p, uint64_t bytes) { return gpu_bufs_host(&f->bufs, f->ledger, p, bytes); }
static bool q4x_mapped(Q4xForward *f, void *host_p, void *dev_p, uint64_t bytes)
{
  return gpu_bufs_mapped_ptr(&f->bufs, f->ledger, host_p, dev_p, bytes);
}
bool q4x_seq_alloc(Q4xSeq *s, void *p, uint64_t bytes) { return gpu_bufs_one(&s->bufs, s->f->ledger, p, bytes); }

/* a row of the n-gram table: its bytes in the file (the held table's row stride) */
uint64_t q4x_ple_row_bytes(const Q4xForward *f) { return f->w->ple_table->bytes / f->w->ple_table->dims[1]; }

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

static uint64_t part_tokens(const Q4xForward *f)
{
  return f->max_tokens < MM_MAX_TOKENS ? f->max_tokens : MM_MAX_TOKENS;
}

/* the attention's core: Qwen's heads block (a token's query heads, its QSA picks, chunks of 128 merged max-first:
   q4x_attn's bits); layer_part and MTP draft never run past part_tokens */
static AttnCoreDesc attn_desc(const Q4xForward *f)
{
  const Q4xGeometry *g = &f->w->geo;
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
                        .ratio = (uint32_t)g->ix_ratio,
                        .unit = ATTN_UNIT_HEADS,
                        .max_tokens = (uint32_t)part_tokens(f),
                        .max_keys = f->max_ctx,
                        .page_size = KV_PAGE_TOKENS};
}

bool q4x_stage_has_taps(const Q4xForward *f)
{
  if (!f || !f->n_taps)
    return false;
  if (f->is_primary)
    return true;
  const int off = f->tap_feature == Q4X_DF_FEATURE_HC_MIXED ? 1 : 0;
  for (uint32_t k = 0; k < f->n_taps; k++)
  {
    const int l = f->tap_layer[k] + off;
    if (l >= f->layer_lo && l < f->layer_hi)
      return true;
  }
  return false;
}

static bool any_q8_layer(const Q4xForward *f)
{
  const Q4xGeometry *g = &f->w->geo;
  if (f->no_int8 || g->n_embd % QTYPE_Q8_0_VALUES != 0 || g->ff_exp % QTYPE_Q8_0_VALUES != 0)
    return false;
  for (int l = f->layer_lo; f->exp_units && l < f->layer_hi; l++)
  {
    const Q4xLayer *L = &f->w->layer[l];
    if (L->exp_gate->type == L->exp_up->type && q8_takes(L->exp_gate->type) && q8_takes(L->exp_down->type))
      return true;
  }
  if (f->is_primary && f->mtp)
  {
    const Q4xLayer *L = &f->mtp->layer;
    if (L->exp_gate->type == L->exp_up->type && q8_takes(L->exp_gate->type) && q8_takes(L->exp_down->type))
      return true;
  }
  return false;
}

bool q4x_buffers(Q4xForward *f, char *err)
{
  const Q4xGeometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, pn = part_tokens(f);
  const uint64_t D = (uint64_t)g->n_embd, hd = (uint64_t)g->hc * D, k = (uint64_t)g->n_used;
  const uint64_t ch = 2ull * g->ssm_groups * g->ssm_state + (uint64_t)g->ssm_inner, in = (uint64_t)g->ssm_inner;
  const uint64_t q = (uint64_t)g->n_heads * g->head_dim, kv = (uint64_t)g->n_kv_heads * g->head_dim;
  const uint64_t vh = (uint64_t)g->ssm_v_heads, ff = (uint64_t)g->ff_exp, sff = (uint64_t)g->ff_shexp;
  const uint32_t ratio = (uint32_t)g->ix_ratio;
  const uint64_t ixq = (uint64_t)g->ix_heads * Q4X_IX_DIM, blocks = ratio ? (uint64_t)g->ix_top_k / ratio : 1;
  if (n * k > UINT32_MAX)
    return osmos_fail(err, "a step's expert picks overflow uint32_t");
  Q4xExpertBounds bd;
  q4x_expert_bounds((uint32_t)(n * k), (uint32_t)g->n_experts, &bd);
  const uint64_t entries = bd.entries, slots = (uint64_t)bd.slots + 8 * MM_TILE;
  if ((uint64_t)bd.slots * (D > ff ? D : ff) > UINT32_MAX)
    return osmos_fail(err, "expert tile offsets overflow uint32_t");
  const uint64_t dk = n * k;
  const bool need_q8 = any_q8_layer(f);
  const uint32_t w4_chunk = (uint32_t)(n < W4A4_GROUP_CHUNK ? n : W4A4_GROUP_CHUNK);
  const uint64_t w4_ent = f->int4 ? (uint64_t)w4a4_route_max_entries((uint32_t)dk, (uint32_t)g->n_experts, w4_chunk) : 0;
  uint64_t wide = (uint64_t)f->n_taps * D > hd ? (uint64_t)f->n_taps * D : hd;
  wide = max_u64(wide, in);
  wide = max_u64(wide, q);
  wide = max_u64(wide, sff);
  if (f->int4) /* (a mixer's up's W4A4 input: --int4's alone, the default build's bytes as they were) */
    wide = max_u64(wide, (uint64_t)g->hc_rank);
  if (f->mtp)
    wide = max_u64(wide, 2 * D);
  if (f->df)
  {
    wide = max_u64(wide, (uint64_t)f->df->geo.ff);
    wide = max_u64(wide, (uint64_t)f->df->geo.n_heads * (uint64_t)f->df->geo.head_dim);
    wide = max_u64(wide, (uint64_t)f->df->geo.n_embd);
  }
  const uint64_t w4_wide = (wide + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
  const uint64_t w4_d = (D + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
  const uint64_t w4_ff = (ff + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
  const uint64_t w4_sff = (sff + W4A4_GROUP - 1u) & ~((uint64_t)W4A4_GROUP - 1u);
  const uint64_t w4_side_w = max_u64(w4_d, w4_sff);
  const uint64_t w4_q_b = f->int4 ? max_u64(w4a4_act_q_bytes((uint32_t)n, (uint32_t)w4_d),
                                            w4a4_act_q_bytes((uint32_t)pn, (uint32_t)w4_wide))
                                  : 0;
  const uint64_t w4_sx_b = f->int4 ? max_u64(w4a4_act_sx_bytes((uint32_t)n, (uint32_t)w4_d),
                                             w4a4_act_sx_bytes((uint32_t)pn, (uint32_t)w4_wide))
                                   : 0;
  const uint64_t w4_hq_b = f->int4 ? max_u64(w4a4_act_q_bytes((uint32_t)dk, (uint32_t)w4_ff),
                                             w4a4_act_q_bytes((uint32_t)pn, (uint32_t)w4_sff))
                                   : 0;
  const uint64_t w4_hsx_b = f->int4 ? max_u64(w4a4_act_sx_bytes((uint32_t)dk, (uint32_t)w4_ff),
                                              w4a4_act_sx_bytes((uint32_t)pn, (uint32_t)w4_sff))
                                    : 0;
  const uint64_t w4_sq_b = f->int4 ? w4a4_act_q_bytes(Q4X_SIDE_STEP, (uint32_t)w4_side_w) : 0;
  const uint64_t w4_ssx_b = f->int4 ? w4a4_act_sx_bytes(Q4X_SIDE_STEP, (uint32_t)w4_side_w) : 0;
  const uint64_t w4_shq_b = f->int4 ? w4a4_act_q_bytes(Q4X_SIDE_STEP, (uint32_t)w4_sff) : 0;
  const uint64_t w4_shsx_b = f->int4 ? w4a4_act_sx_bytes(Q4X_SIDE_STEP, (uint32_t)w4_sff) : 0;
  const uint64_t x16 = (uint64_t)MM_MAX_TOKENS * wide * 2, xe16 = slots * (D > ff ? D : ff) * 2;
  /* b.xe16 also holds a mixer's up's f16 input (hip_q4x_layers.c down_up: pn tokens x hc_rank, whole tiles) */
  if (xe16 < (pn + MM_TILE - 1) / MM_TILE * MM_TILE * (uint64_t)g->hc_rank * 2)
    return osmos_fail(err, "the experts' f16 buffer smaller than a mixer's up's input (hc_rank past the experts' dims)");
  Q4xBuf *b = &f->b;
  /* mutually exclusive layer_part + MTP transient phases (each capped to pn <= MM_MAX_TOKENS rows, per_token = 0):
     Phase A (PLE), Phase B (DeltaNet), Phase C (Attention + QSA), Phase D (Shared expert), Phase E (Mixer transient),
     and Phase M (MTP head_in / hin transient, carved in q4x_mtp_buffers). b.xn stays dedicated because inject_of on s2
     reads it concurrently with Phases B/C/D and q4x_moe. */
  const GpuArenaSlice ph_ple[] = {
      {(void **)&b->emb, pn * D * F},     {(void **)&b->key, pn * hd * F},    {(void **)&b->val, pn * D * F},
      {(void **)&b->gated, pn * hd * F},  {(void **)&b->nrm, pn * hd * F},    {(void **)&b->conv, pn * hd * F},
  };
  const GpuArenaSlice ph_ssm[] = {
      {(void **)&b->qkv, pn * ch * F},    {(void **)&b->z, pn * in * F},      {(void **)&b->al, pn * vh * F},
      {(void **)&b->be, pn * vh * F},     {(void **)&b->g, pn * vh * F},      {(void **)&b->b, pn * vh * F},
      {(void **)&b->cv, pn * ch * F},     {(void **)&b->qkn, pn * 2 * (uint64_t)g->ssm_groups * g->ssm_state * F},
      {(void **)&b->ro, pn * in * F},     {(void **)&b->fo, pn * in * F},
  };
  const GpuArenaSlice ph_attn[] = {
      {(void **)&b->qf, pn * 2 * q * F},  {(void **)&b->kr, pn * kv * F},     {(void **)&b->vr, pn * kv * F},
      {(void **)&b->q, pn * q * F},       {(void **)&b->iqr, pn * ixq * F},   {(void **)&b->iq, pn * ixq * F},
      {(void **)&b->ikr, pn * Q4X_IX_DIM * F},
      {(void **)&b->ixs, q4x_ix_scratch(f->max_ctx, ratio) * F},
      {(void **)&b->sel, pn * blocks * 4}, {(void **)&b->npick, pn * 4},
      {(void **)&b->gt, pn * q * F},      {(void **)&b->ao, pn * q * F},
  };
  const GpuArenaSlice ph_shared[] = {
      {(void **)&b->shg, pn * sff * F},   {(void **)&b->shu, pn * sff * F},
  };
  const GpuArenaSlice ph_mix[] = {
      {(void **)&b->lo, pn * (uint64_t)g->hc_rank * F},
      {(void **)&b->gate, pn * hd * F},
  };
  const GpuArenaSlice ph_mtp[] = {
      {(void **)&f->m.hin, pn * hd * F},
      {(void **)&f->m.emb, pn * D * F},
      {(void **)&f->m.join, 2 * pn * hd * F},
  };
  uint64_t pool = gpu_arena_bytes(0, ph_ple, sizeof ph_ple / sizeof *ph_ple);
  pool = max_u64(pool, gpu_arena_bytes(0, ph_ssm, sizeof ph_ssm / sizeof *ph_ssm));
  pool = max_u64(pool, gpu_arena_bytes(0, ph_attn, sizeof ph_attn / sizeof *ph_attn));
  pool = max_u64(pool, gpu_arena_bytes(0, ph_shared, sizeof ph_shared / sizeof *ph_shared));
  pool = max_u64(pool, gpu_arena_bytes(0, ph_mix, sizeof ph_mix / sizeof *ph_mix));
  if (f->mtp)
    pool = max_u64(pool, gpu_arena_bytes(0, ph_mtp, sizeof ph_mtp / sizeof *ph_mtp));
  b->part_scratch_bytes = pool;
  b->x16_bytes = x16;
  b->xe16_bytes = xe16;

  const AttnCoreDesc ad = attn_desc(f);
  const bool prim = f->is_primary;
  const bool need_taps = q4x_stage_has_taps(f);
  const struct
  {
    void *p;
    uint64_t bytes;
    int per_token; /* n rows live across sub-batches (sub_begin shifts these by k0 * row) */
  } want[] = {
      {&b->h, n * hd * F, 1},
      {&b->xn, pn * hd * F, 0},
      {&b->mixed, n * D * F, 1},
      {&b->inj, n * g->hc * F, 1},
      {&b->out, n * D * F, 1},
      {&b->x, prim ? n * D * F : 0, 0},
      {&b->part_scratch, pool, 0},
      {&b->fa, attn_core_scratch(&ad), 0},
      {&b->rl, n * (uint64_t)g->n_experts * F, 0},
      {&b->w, n * k * F, 0},
      {&b->ga, n * k * ff * F, 0},
      {&b->up, n * k * ff * F, 0},
      {&b->y, n * k * D * F, 0},
      {&b->sh, n * D * F, 1},
      {&b->sl, n * F, 1},
      {&b->ids, n * k * 4, 0},
      {&b->rows, n * k * 4, 0},
      {&b->cnt, entries * 4, 0},
      {&b->gidx, slots * 4, 0},
      {&b->hidx, slots * 4, 0},
      {&b->eoff, 3ull * (uint64_t)g->n_experts * 4, 0},
      {&b->where, n * k * 4, 0},
      {&b->xg, entries * 4, 0},
      {&b->yg, entries * 4, 0},
      {&b->xd, entries * 4, 0},
      {&b->yd, entries * 4, 0},
      {&b->x16, x16, 0},
      {&b->xe16, xe16, 0},
      {&b->q_gidx, need_q8 ? dk * 4 : 0, 0},
      {&b->q_sidx, need_q8 ? dk * 4 : 0, 0},
      {&b->q_cnt, need_q8 ? dk * 4 : 0, 0},
      {&b->q_xrow, need_q8 ? dk * 4 : 0, 0},
      {&b->q_wsel, need_q8 ? dk * F : 0, 0},
      {&b->q_wptr, need_q8 ? 3 * dk * sizeof(void *) : 0, 0},
      {&b->q_x, need_q8 ? n * D : 0, 0},
      {&b->q_xd, need_q8 ? n * (D / QTYPE_Q8_0_VALUES) * F : 0, 0},
      {&b->q_h, need_q8 ? dk * ff : 0, 0},
      {&b->q_hd, need_q8 ? dk * (ff / QTYPE_Q8_0_VALUES) * F : 0, 0},
      {&b->w4_q, w4_q_b, 0},
      {&b->w4_sx, w4_sx_b, 0},
      {&b->w4_hq, w4_hq_b, 0},
      {&b->w4_hsx, w4_hsx_b, 0},
      {&b->w4_sq, w4_sq_b, 0},
      {&b->w4_ssx, w4_ssx_b, 0},
      {&b->w4_shq, w4_shq_b, 0},
      {&b->w4_shsx, w4_shsx_b, 0},
      {&b->w4_gidx, f->int4 ? dk * 4 : 0, 0},
      {&b->w4_sidx, f->int4 ? dk * 4 : 0, 0},
      {&b->w4_cnt, f->int4 ? w4_ent * 4 : 0, 0},
      {&b->w4_xrow, f->int4 ? w4_ent * 4 : 0, 0},
      {&b->w4_wptr, f->int4 ? 3 * w4_ent * sizeof(void *) : 0, 0},
      {&b->x16b, (uint64_t)MM_SILU_MAX_TOKENS * max_u64(sff, (uint64_t)g->hc_rank) * 2, 0},
      {&b->ptr, Q4X_GROUP_TENSORS * entries * sizeof(void *), 0},
      {&b->ple_rows, prim && !f->stream_ngram ? n * (uint64_t)g->ple_heads * 4 : 0, 1},
      {&b->ple_sbuf, prim && f->stream_ngram ? n * (uint64_t)g->ple_heads * q4x_ple_row_bytes(f) : 0, 1},
      {&b->ple_iota, prim && f->stream_ngram ? pn * (uint64_t)g->ple_heads * 4 : 0, 0},
      {&b->taps, need_taps ? n * (uint64_t)f->n_taps * D * F : 0, 0},
      {&b->tok, prim ? n * 4 : 0, 0},
      {&b->top_part, prim ? ops_argmax_scratch(f->logit_rows) : 0, 0},
      {&b->logits, prim ? (uint64_t)f->logit_rows * (uint64_t)g->n_vocab * F : 0, 0},
  };
  _Static_assert(sizeof want / sizeof *want <= Q4X_ROW_BUFS, "Q4X_ROW_BUFS: the table's");
  for (size_t i = 0; i < sizeof want / sizeof *want; i++)
    if (want[i].bytes && !q4x_alloc(f, want[i].p, want[i].bytes))
      return osmos_fail(err, "GPU memory refused (a step's buffers)");
  gpu_arena_carve(b->part_scratch, 0, ph_ple, sizeof ph_ple / sizeof *ph_ple);
  gpu_arena_carve(b->part_scratch, 0, ph_ssm, sizeof ph_ssm / sizeof *ph_ssm);
  gpu_arena_carve(b->part_scratch, 0, ph_attn, sizeof ph_attn / sizeof *ph_attn);
  gpu_arena_carve(b->part_scratch, 0, ph_shared, sizeof ph_shared / sizeof *ph_shared);
  gpu_arena_carve(b->part_scratch, 0, ph_mix, sizeof ph_mix / sizeof *ph_mix);
  f->n_rows = 0;
  for (size_t i = 0; i < sizeof want / sizeof *want; i++)
    if (want[i].per_token && want[i].bytes)
      f->rows[f->n_rows].p = want[i].p, f->rows[f->n_rows++].row = want[i].bytes / n;
  if (!q4x_mapped(f, &b->pin_overflow, &f->main_overflow, 4))
    return osmos_fail(err, "mapped memory refused (the overflow flag)");
  *b->pin_overflow = 0;
  b->overflow = f->main_overflow;
  f->ovf = (OverflowFlag){f->main_overflow, 4, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;
#ifdef OSMOS_HAS_CUDA_GRAPHS
  if (f->ledger && ledger_is_discrete(f->ledger))
  {
    if (!q4x_pinned(f, &f->pin_ctrl, sizeof(Q4xStepCtrl)) || !q4x_alloc(f, &f->dev_ctrl, sizeof(Q4xStepCtrl)))
      return osmos_fail(err, "memory refused (graph step control block)");
  }
  else if (!q4x_mapped(f, &f->pin_ctrl, &f->dev_ctrl, sizeof(Q4xStepCtrl)))
    return osmos_fail(err, "mapped memory refused (graph step control block)");
#endif
  if (prim && (f->mtp || f->df))
  {
    if (!q4x_mapped(f, &f->df_pin_overflow, &f->df_overflow, 4))
      return osmos_fail(err, "mapped memory refused (the drafter's overflow flag)");
    *f->df_pin_overflow = 0;
    f->df_ovf = (OverflowFlag){f->df_overflow, 4, false, NULL};
    if (!overflow_reset(&f->df_ovf, err))
      return false;
  }
  if (prim && f->stream_ngram)
  {
    const uint64_t ni = pn * (uint64_t)g->ple_heads;
    int32_t *iota = malloc(ni * 4);
    for (uint64_t i = 0; iota && i < ni; i++)
      iota[i] = (int32_t)i;
    const bool put = iota && hipMemcpy(b->ple_iota, iota, ni * 4, hipMemcpyHostToDevice) == hipSuccess;
    free(iota);
    if (!put)
      return osmos_fail(err, "a GPU call failed (the n-gram rows' places)");
  }
  if (!(f->attn = attn_core_create(&ad, b->fa, attn_core_scratch(&ad), err)))
    return false;
  if (f->vision)
  {
    const uint64_t pos = Q4X_POS_ROWS(f) * MROPE_AXES * 4;
    if (!q4x_alloc(f, &b->mpos, pos) ||
        (prim && (!gpu_bufs_host_portable(&f->bufs, f->ledger, &b->pin_mpos, pos) || !q4x_alloc(f, &b->vrow, n * D * F) ||
                  !(f->vspan = calloc(n, sizeof *f->vspan)) || !(f->vtok = calloc(n, sizeof *f->vtok)) ||
                  !(f->mspan = calloc(n, sizeof *f->mspan)))))
      return osmos_fail(err, "memory refused (a vision build's rotary tables and image rows)");
  }
  if (!prim)
    return true;
  const bool rows_ok = f->stream_ngram ? (b->pin_rows = malloc(n * (uint64_t)g->ple_heads * 4)) != NULL
                                       : q4x_pinned(f, &b->pin_rows, n * (uint64_t)g->ple_heads * 4);
  return (rows_ok && q4x_pinned(f, &b->pin_tok, n * 4) && q4x_pinned(f, &b->pin_ids, (uint64_t)f->logit_rows * 4) &&
          (b->slot = malloc(n * sizeof *b->slot)) && memset(b->slot, 0xff, n * sizeof *b->slot)) ||
         osmos_fail(err, "pinned memory refused (a step's tokens)");
}

bool q4x_mtp_buffers(Q4xForward *f, char *err)
{
  const Q4xGeometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, pn = part_tokens(f), D = (uint64_t)g->n_embd, hd = (uint64_t)g->hc * D;
  /* a draft step's rows: a sequence each (q4x_mtp_draft_all), over the shortlist */
  const uint64_t rows = n < Q4X_MAX_RUNS ? n : Q4X_MAX_RUNS, dv = Q4X_MTP_VOCAB < g->n_vocab ? Q4X_MTP_VOCAB : g->n_vocab;
  const uint32_t E = (uint32_t)g->n_experts;
  const GgufTensor *mt[Q4X_GROUP_TENSORS] = {f->mtp->layer.exp_gate, f->mtp->layer.exp_up, f->mtp->layer.exp_down};
  const uint64_t tab_bytes = (uint64_t)Q4X_GROUP_TENSORS * E * sizeof(void *);
  const void **htab = malloc(tab_bytes);
  if (!htab)
    return osmos_fail(err, "out of memory (the MTP head's expert table)");
  for (int i = 0; i < Q4X_GROUP_TENSORS; i++)
  {
    const uint8_t *base = q4x_dev(f, mt[i]);
    const uint64_t stride = mt[i]->bytes / E;
    for (uint32_t e = 0; e < E; e++)
      htab[(uint64_t)i * E + e] = base + (uint64_t)e * stride;
  }
  Q4xMtpBuf *m = &f->m;
  const GpuArenaSlice ph_mtp[] = {
      {(void **)&m->hin, pn * hd * F},
      {(void **)&m->emb, pn * D * F},
      {(void **)&m->join, 2 * pn * hd * F},
  };
  if (gpu_arena_bytes(0, ph_mtp, sizeof ph_mtp / sizeof *ph_mtp) > f->b.part_scratch_bytes)
    return free(htab), osmos_fail(err, "internal error: part_scratch smaller than MTP transient buffers");
  gpu_arena_carve(f->b.part_scratch, 0, ph_mtp, sizeof ph_mtp / sizeof *ph_mtp);
  const uint64_t dpos = (uint64_t)Q4X_MAX_RUNS * (uint32_t)(g->ix_ratio > 0 ? g->ix_ratio : 1) * MROPE_AXES * 4;
  const bool ok = q4x_alloc(f, &f->mtp_exp_tab, tab_bytes) &&
                  hipMemcpy(f->mtp_exp_tab, htab, tab_bytes, hipMemcpyHostToDevice) == hipSuccess &&
                  q4x_alloc(f, &m->hid, n * hd * F) &&
                  q4x_alloc(f, &m->logits, (uint64_t)rows * dv * F) &&
                  q4x_alloc(f, &m->top_part, q4x_top_scratch((uint32_t)rows)) &&
                  q4x_mapped(f, &m->tok_host, &m->tok_dev, rows * 4) &&
                  q4x_mapped(f, &m->hrow_host, &m->hrow_dev, rows * 4) &&
                  q4x_mapped(f, &m->id_host, &m->id_dev, rows * 4) &&
                  q4x_mapped(f, &m->p_host, &m->p_dev, rows * 4) &&
                  (!f->vision || q4x_mapped(f, &m->dpos_host, &m->dpos_dev, dpos));
  free(htab);
  return ok || osmos_fail(err, "GPU memory refused (the MTP head's buffers)");
}

/* the drafter's buffers (the DFlash2 core's): a feed's max_tokens context rows, up to Q4X_DF_DRAFT_LANES blocks */
bool q4x_df_buffers(Q4xForward *f, char *err)
{
  Q4xDflashGeometry gw = f->df->geo;
  gw.block = f->df->geo.block * Q4X_DF_DRAFT_LANES;
  gw.valid_vocab = (int)f->df_vocab;
  return df_buffers(&f->d, f->ledger, &gw, f->max_tokens, f->max_ctx, f->df_ring) ||
         osmos_fail(err, "GPU memory refused (the drafter's buffers)");
}
