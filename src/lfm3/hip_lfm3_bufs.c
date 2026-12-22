/* LFM3 GPU buffers, phase-aliased scratch arena, coherent mapped step controls, and shared KV+LSA pool (lfm3_impl.h) */
#include <math.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

_Static_assert(LSA_WINDOW == KV_PAGE_TOKENS, "LSA blocks align 1:1 with KV pages");

static uint64_t max_u64(uint64_t a, uint64_t b) { return a > b ? a : b; }

bool lfm3_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool lfm3_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

bool lfm3_mapped(GpuBufs *b, void *host_p, void *dev_p, uint64_t bytes)
{
  return gpu_bufs_mapped_ptr(b, b->ledger, host_p, dev_p, bytes);
}

bool lfm3_drain_st(Lfm3Forward *f)
{
  if (!f || !f->st_busy)
    return true;
  const bool ok = gpu_stream_drain((void *)f->st);
  if (ok)
    f->st_busy = false, f->tok_busy = false;
  return ok;
}

AttnCoreDesc lfm3_attn_desc(const Lfm3Forward *f, bool sliding)
{
  const Lfm3Geometry *g = &f->w->geo;
  return (AttnCoreDesc){
      .heads = (uint32_t)g->n_heads,
      .kv_heads = (uint32_t)g->n_kv_heads,
      .dk = (uint32_t)g->head_dim,
      .dv = (uint32_t)g->head_dim,
      .k_rows = ATTN_ROWS_Q8_0,
      .v_rows = ATTN_ROWS_Q8_0,
      .window = sliding ? (uint32_t)g->window : 0,
      .slots = sliding ? f->ring : 0,
      .scaling = 1.0f / sqrtf((float)g->head_dim),
      .term = ATTN_TERM_NONE,
      .gate = ATTN_GATE_HEAD,
      .block = ATTN_BLOCK_HEADS,
      .unit = ATTN_UNIT_HEADS,
      .apart = !f->int4 || f->lsa,
      .max_tokens = f->max_tokens,
      .max_keys = sliding && f->ring > f->max_ctx ? f->ring : f->max_ctx,
      .page_size = sliding ? 0 : KV_PAGE_TOKENS,
  };
}

/* a page's slabs, per full layer: keys and values (each), and LSA's index keys, centroids and bucket members */
static uint64_t kv_page_slab(const Lfm3Geometry *g)
{
  return (uint64_t)KV_PAGE_TOKENS * q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim));
}
static const uint64_t ik_page_slab = (uint64_t)LSA_WINDOW * LSA_DIM * F;
static const uint64_t cent_page_slab = (uint64_t)LSA_BUCKETS * LSA_DIM * F;
static const uint64_t mem_page_slab = (uint64_t)LSA_BUCKETS * LSA_CAP * 4;

uint64_t lfm3_kv_page_bytes(const Lfm3Geometry *g, bool lsa)
{
  uint64_t full = 0;
  for (int l = 0; l < g->n_layers; l++)
    full += g->kind[l] == LFM3_FULL;
  return full * (2 * kv_page_slab(g) + (lsa ? ik_page_slab + cent_page_slab + mem_page_slab : 0));
}

bool lfm3_kv_pool_make(Lfm3Forward *f, uint32_t kv_tokens, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t tok = kv_tokens ? kv_tokens : f->max_ctx;
  const uint32_t pages = kv_pages_for(tok, KV_PAGE_TOKENS);
  if (!(f->kv_pool = kv_pool_create(pages ? pages : 1u, KV_PAGE_TOKENS, err)))
    return false;
  const uint64_t np = kv_pool_total(f->kv_pool);
  const uint64_t kv_slab = np * kv_page_slab(g);
  const uint64_t ik_slab = np * ik_page_slab, cent_slab = np * cent_page_slab, mem_slab = np * mem_page_slab;
  uint64_t bytes = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    if (g->kind[l] != LFM3_FULL)
      continue;
    if (!lfm3_alloc(&f->bufs, &f->kc_pool[l], kv_slab) || !lfm3_alloc(&f->bufs, &f->vc_pool[l], kv_slab))
      return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the KV cache pool)");
    bytes += 2 * kv_slab;
    if (f->lsa)
    {
      if (!lfm3_alloc(&f->bufs, &f->ik_pool[l], ik_slab) || !lfm3_alloc(&f->bufs, &f->cent_pool[l], cent_slab) ||
          !lfm3_alloc(&f->bufs, &f->mem_pool[l], mem_slab))
        return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the LSA KV pool)");
      bytes += ik_slab + cent_slab + mem_slab;
    }
  }
  f->kv_bytes = bytes;
  return true;
}

bool lfm3_bufs_make(Lfm3Forward *f, const Q4xDflashGeometry *df_gw, uint64_t df_scratch, bool has_npu, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, lr = f->logit_rows, D = (uint64_t)g->n_embd, ff = (uint64_t)g->n_ff;
  const uint64_t V = (uint64_t)g->n_vocab;
  const uint64_t q = (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  const uint64_t kv = (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;

  /* x16 row slab capped at LFM3_X16_ROWS_MAX; skip when every layer matrix is repacked into W4A4 and no drafter */
  bool need_x16 = !f->int4 || df_gw != NULL;
  for (int l = 0; !need_x16 && l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &f->w->layer[l];
    if ((g->kind[l] == LFM3_CONV && (!lfm3_w4a4(f, L->in_proj) || !lfm3_w4a4(f, L->out_proj))) ||
        (g->kind[l] != LFM3_CONV &&
         (!lfm3_w4a4(f, L->q) || !lfm3_w4a4(f, L->k) || !lfm3_w4a4(f, L->v) || !lfm3_w4a4(f, L->gate) ||
          !lfm3_w4a4(f, L->out))) ||
        !lfm3_w4a4(f, L->ffn_gate) || !lfm3_w4a4(f, L->ffn_up) || !lfm3_w4a4(f, L->ffn_down))
      need_x16 = true;
  }
  uint64_t wide = max_u64(max_u64(ff, 3 * D), q);
  uint64_t df_b16 = 0;
  if (df_gw)
  {
    const uint64_t dt = (uint64_t)df_gw->n_taps * (uint64_t)df_gw->n_embd;
    const uint64_t dq = (uint64_t)df_gw->n_heads * (uint64_t)df_gw->head_dim;
    wide = max_u64(wide, max_u64(dt, max_u64(dq, (uint64_t)df_gw->ff)));
    df_b16 = ((uint64_t)df_gw->block + MM_TILE - 1u) / MM_TILE * MM_TILE;
  }
  const uint64_t n16 = (n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  uint64_t x16_rows = need_x16 ? max_u64(n16, df_b16) : 0;
  if (x16_rows > LFM3_X16_ROWS_MAX)
    x16_rows = LFM3_X16_ROWS_MAX;
  f->x16_rows = (uint32_t)x16_rows;

  const AttnCoreDesc ad[2] = {lfm3_attn_desc(f, false), lfm3_attn_desc(f, true)};
  const uint64_t sc0 = attn_core_scratch(&ad[0]), sc1 = attn_core_scratch(&ad[1]);
  f->fa_scratch_bytes = max_u64(sc0, sc1);

  const bool need_w4_q = f->int4 && !(q % W4A4_GROUP);
  const bool need_w4_ff = f->int4 && !(ff % W4A4_GROUP);

  /* 1. Persistent step buffers (live across sublayers or after step).
        When NPU is enabled, ga/up are dedicated hipMalloc slabs for XRT registration; otherwise phase-aliased. */
  const uint64_t n_ga = has_npu ? (n + NPU_DENSE_TOKENS - 1) / NPU_DENSE_TOKENS * NPU_DENSE_TOKENS : 0;
  const GpuWant persist[] = {
      {&f->h, n * D * F},
      {&f->xn, n * D * F},
      {&f->x16, x16_rows * wide * 2},
      {&f->logits, lr * V * F},
      {&f->ids, lr * 4},
      {&f->argmax, ops_argmax_scratch((uint32_t)lr)},
  };
  const GpuWant w4_d[] = {
      {&f->w4_d.q, w4a4_act_q_bytes((uint32_t)n, (uint32_t)D)},
      {&f->w4_d.sx, w4a4_act_sx_bytes((uint32_t)n, (uint32_t)D)},
  };
  if (!gpu_bufs_alloc(&f->bufs, f->ledger, persist, sizeof persist / sizeof *persist) ||
      (f->int4 && !gpu_bufs_alloc(&f->bufs, f->ledger, w4_d, sizeof w4_d / sizeof *w4_d)) ||
      (has_npu && (!lfm3_alloc(&f->bufs, &f->ga, n_ga * ff * F) || !lfm3_alloc(&f->bufs, &f->up, n_ga * ff * F))) ||
      !lfm3_pinned(&f->bufs, &f->pin_ids, lr * 4))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (a step's persistent buffers)");
  if (f->int4)
    f->w4_d.cols = (uint32_t)D, f->w4_d.cap_rows = (uint32_t)n;

  /* 2. Coherent mapped controls: tok & overflow (zero H2D/D2H SDMA copies per step) */
  if (!lfm3_mapped(&f->bufs, &f->pin_tok, &f->tok, n * 4) ||
      !lfm3_mapped(&f->bufs, &f->pin_overflow, &f->overflow, 4))
    return gpu_fail_alloc(f->ledger, err, "mapped host memory refused (step controls)");
  *f->pin_overflow = 0;
  f->ovf = (OverflowFlag){f->overflow, 4, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;

  /* 3. Phase-aliased device scratch arena:
     - Offset 0: f->y (sublayer output) + f->jo (1-token joint projection buffer, ~60 KB)
     - Phase A (ShortConv): bcx, u
     - Phase B (Attention + optional LSA sparse read scratch when max_ctx > sparse_from):
                 qf (in-place RoPE), kf (in-place RoPE), vf, g, att, fa_scratch, [iqb, lists, counts, lsa_sc]
     - Phase C (Dense FFN, when !has_npu): ga (in-place SwiGLU -> no f->act!), up
     - Phase D (Head): hk, xf
     - Phase E (DFlash2 DfBuf borrowed from offset 0 when target step is idle): df_scratch */
  const uint64_t jo_floats = max_u64(2 * ff, q + 2 * kv + (uint64_t)g->n_heads);
  const GpuArenaSlice s_base[] = {
      {(void **)&f->y, n * D * F},
      {(void **)&f->jo, jo_floats * F},
  };
  const GpuArenaSlice s_conv[] = {
      {(void **)&f->bcx, n * 3 * D * F},
      {(void **)&f->u, n * D * F},
  };
  /* lsa_sc holds at least max(sub_n, 2) * max_buckets floats so kcap = max(sub_n/2, 1) always fits without LsaScratch */
  const uint64_t lsa_sc_b =
      f->lsa_sparse_bufs ? max_u64(lsa_batch_scratch(f->sub_n, f->max_buckets) * F, (uint64_t)f->max_buckets * 8u) : 0;
  const GpuArenaSlice s_attn[] = {
      {(void **)&f->qf, n * q * F},
      {(void **)&f->kf, n * kv * F},
      {(void **)&f->vf, n * kv * F},
      {(void **)&f->g, n * (uint64_t)g->n_heads * F},
      {(void **)&f->att, n * q * F},
      {(void **)&f->w4_q.q, need_w4_q ? w4a4_act_q_bytes((uint32_t)n, (uint32_t)q) : 0},
      {(void **)&f->w4_q.sx, need_w4_q ? w4a4_act_sx_bytes((uint32_t)n, (uint32_t)q) : 0},
      {(void **)&f->fa_scratch, f->fa_scratch_bytes},
      {(void **)&f->iqb, f->lsa_sparse_bufs ? n * LSA_DIM * F : 0},
      {(void **)&f->lists, f->lsa_sparse_bufs ? n * LSA_READ_MAX * 4 : 0},
      {(void **)&f->counts, f->lsa_sparse_bufs ? n * 4 : 0},
      {(void **)&f->lsa_sc, lsa_sc_b},
  };
  const GpuArenaSlice s_ffn[] = {
      {(void **)&f->w4_ff.q, need_w4_ff ? w4a4_act_q_bytes((uint32_t)n, (uint32_t)ff) : 0},
      {(void **)&f->w4_ff.sx, need_w4_ff ? w4a4_act_sx_bytes((uint32_t)n, (uint32_t)ff) : 0},
      {(void **)&f->ga, (has_npu || f->all_ffn_w4a4) ? 0 : n * ff * F},
      {(void **)&f->up, (has_npu || f->all_ffn_w4a4) ? 0 : n * ff * F},
  };
  const GpuArenaSlice s_head[] = {
      {(void **)&f->hk, lr * D * F},
      {(void **)&f->xf, lr * D * F},
  };

  const uint64_t b_base = gpu_arena_bytes(0, s_base, sizeof s_base / sizeof *s_base);
  const uint64_t b_conv = gpu_arena_bytes(b_base, s_conv, sizeof s_conv / sizeof *s_conv);
  const uint64_t b_attn = gpu_arena_bytes(b_base, s_attn, sizeof s_attn / sizeof *s_attn);
  const uint64_t b_ffn = gpu_arena_bytes(b_base, s_ffn, sizeof s_ffn / sizeof *s_ffn);
  const uint64_t b_head = gpu_arena_bytes(b_base, s_head, sizeof s_head / sizeof *s_head);

  uint64_t peak = max_u64(max_u64(b_conv, b_attn), max_u64(b_ffn, b_head));
  peak = max_u64(peak, df_scratch);
  f->scratch_bytes = gpu_arena_align(peak);
  if (!lfm3_alloc(&f->bufs, &f->scratch, f->scratch_bytes))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the phase-aliased scratch arena)");

  gpu_arena_carve(f->scratch, 0, s_base, sizeof s_base / sizeof *s_base);
  gpu_arena_carve(f->scratch, b_base, s_conv, sizeof s_conv / sizeof *s_conv);
  gpu_arena_carve(f->scratch, b_base, s_attn, sizeof s_attn / sizeof *s_attn);
  if (!has_npu)
    gpu_arena_carve(f->scratch, b_base, s_ffn, sizeof s_ffn / sizeof *s_ffn);
  gpu_arena_carve(f->scratch, b_base, s_head, sizeof s_head / sizeof *s_head);
  f->w4_q.cols = (uint32_t)q, f->w4_q.cap_rows = (uint32_t)n;
  f->w4_ff.cols = (uint32_t)ff, f->w4_ff.cap_rows = (uint32_t)n;

  for (int s = 0; s < 2; s++)
    if (!(f->attn[s] = attn_core_create(&ad[s], f->fa_scratch, f->fa_scratch_bytes, err)))
      return false;
  if (!(f->slot = malloc(n * 4)))
    return osmos_fail(err, "out of memory (kept slot table)");
  return true;
}
