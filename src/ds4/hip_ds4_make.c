/* DeepSeek's forward made (osmos/ds4/forward.h): its scratch, sub-buffers and rope, the build in order
   (hip_ds4_resident.c's parts), destroyed in reverse; its reads (budget, room, stream, picks, waits) and the kept rows'
   view */
#define _GNU_SOURCE /* O_DIRECT */
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/model/rope.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

#define FWD_ROW_THREADS 64 /* Engram's readers: past 64 threads no faster (DESIGN.md) */

static bool subs(Forward *f)
{
  const Geometry *g = f->g;
  Scratch *b = &f->b;
  const uint64_t B = f->step, hc = g->hc, F = sizeof(float);
  const size_t row_elems = (size_t)B * f->eg_hash_layers * (size_t)g->engram_cols;
  Sub *s0 = &f->sub[0];
  s0->h = b->h, s0->f_pre = b->f_pre, s0->pos = b->pos, s0->sel = b->sel, s0->n_sel = b->n_sel, s0->cand = b->cand;
  s0->oa_cnt = b->oa_cnt, s0->keep = b->keep, s0->back = b->back, s0->pin = f->pin, s0->rows = f->rows;
  bool ok = true;
  for (uint32_t k = 1; ok && k < f->n_subs; k++)
  {
    Sub *s = &f->sub[k];
    const GpuWant want[] = {
        {&s->h, B * hc * g->n_embd * F},
        {&s->f_pre, B * hc * F},
        {&s->pos, B * 4},
        {&s->sel, B * OPS_MAX_SELECT * 4},
        {&s->n_sel, B * 4},
        {&s->cand, B * (uint64_t)f->cand_words * 4},
        {&s->oa_cnt, FWD_MAX_GROUPS * 4},
        {&s->keep, B * 4},
        {&s->back, B * 4},
    };
    ok = gpu_bufs_alloc(&f->bufs, f->ledger, want, sizeof want / sizeof *want) &&
         fwd_pinned(&f->bufs, &s->pin, sizeof *s->pin) &&
         (!f->is_primary || !f->eg_layers || (s->rows = calloc(row_elems, sizeof *s->rows)) != NULL);
  }
  return ok;
}

static bool scratch(Forward *f, bool has_npu)
{
  const Geometry *g = f->g;
  Scratch *b = &f->b;
  const uint64_t D = g->n_embd, hc = g->hc, F = sizeof(float), HQ = (uint64_t)g->n_heads * g->head_dim;
  const uint64_t row = f->eg_layers ? fwd_engram_row_bytes(f->w, f->n_layers) : 0;
  const uint64_t cols = g->engram_cols, K = (uint64_t)g->n_used, FF = (uint64_t)g->expert_ff, hd = g->head_dim;
  const uint64_t ih = g->ix_head_dim, nh = g->ix_heads, egv = cols * (uint64_t)g->engram_head_dim;
  const uint64_t B = f->step, Fs = OPS_MAX_SELECT, NS = f->n_subs;
  const uint64_t S = f->max_tokens, P = S * K, E = (uint64_t)g->n_experts;
  const uint64_t hh_rows = (has_npu || f->int4) ? P : (P < E ? P : E);
  uint64_t widest = (uint64_t)g->o_groups * g->o_lora > D ? (uint64_t)g->o_groups * g->o_lora : D;
  widest = HQ > widest ? HQ : widest;
  if (f->eg_layers && egv > widest)
    widest = egv;
  /* H2: b->score doubles as fwd_compact()'s gather scratch for b->sel (B*Fs) and b->cand (B*cand_words) */
  uint64_t score_floats = (uint64_t)f->score_rows * (uint64_t)f->score_stride;
  if (B * Fs > score_floats)
    score_floats = B * Fs;
  if (B * (uint64_t)f->cand_words > score_floats)
    score_floats = B * (uint64_t)f->cand_words;
  f->up_cap = fwd_up_bytes(P, (uint32_t)E, has_npu);
  f->x16_bytes = B * widest * 2;
  f->xe16_bytes = (FWD_MAX_SLOTS(P, E) + 8 * MM_TILE) * (D > FF ? D : FF) * 2;
  const GpuWant want[] = {
      {&b->h, B * hc * D * F},
      {&b->hcp, B * ((2 + hc) * hc + 1) * OPS_HC_PARTS * F},
      {&b->a_pre, B * hc * F},
      {&b->a_post, B * hc * F},
      {&b->a_comb, B * hc * hc * F},
      {&b->f_pre, B * hc * F},
      {&b->f_post, NS * B * hc * F},
      {&b->f_comb, NS * B * hc * hc * F},
      {&b->pre0, B * hc * F},
      {&b->x, B * D * F},
      {&b->qa, B * (uint64_t)g->q_lora * F},
      {&b->q, B * HQ * F},
      {&b->kv, B * hd * F},
      {&b->o, B * HQ * F},
      {&b->oa, B * (uint64_t)g->o_groups * g->o_lora * F},
      {&b->y, B * D * F},
      {&b->mid, NS * B * hc * D * F},
      {&b->xf, S * D * F},
      {&b->logits, S * E * F},
      {&b->vocab, f->is_primary ? (f->logit_rows && f->logit_rows < B ? f->logit_rows : B) * (uint64_t)g->n_vocab * F : 0},
      {&b->rw, S * K * F},
      {&b->ga, P * FF * F},
      {&b->upr, P * FF * F},
      {&b->hh, hh_rows * FF * F},
      {&b->ye, P * D * F},
      {&b->moe, S * D * F},
      {&b->sga, S * FF * F},
      {&b->sup, S * FF * F},
      {&b->shh, S * FF * F},
      {&b->sye, S * D * F},
      {&b->up, f->up_cap},
      {&b->lat, B * hd * F},
      {&b->kvc, B * hd * F},
      {&b->scg, B * hd * F},
      {&b->ikr, B * ih * F},
      {&b->qix, B * nh * ih * F},
      {&b->wix, B * nh * F},
      {&b->kv_p, B * kv_row_bytes(KV_FP8, (uint32_t)hd)},
      {&b->lat_p, B * kv_row_bytes(KV_FP4_E4M3, (uint32_t)hd)},
      {&b->ikr_p, B * kv_row_bytes(KV_FP4_POW2, (uint32_t)ih)},
      {&b->row_f, hd * F},
      {&b->ckv_f, (uint64_t)f->ckv_f_rows * hd * F},
      {&b->ring_f, (uint64_t)f->slots * hd * F},
      {&b->score, score_floats * F},
      {&b->att, OPS_ATTN_SCRATCH(B, g->n_heads, (uint64_t)g->window + g->ix_topk) * F},
      {&b->erow, f->eg_layers ? B * cols * row : 0},
      {&b->erow_f, f->eg_layers ? B * egv * F : 0},
      {&b->ekv, f->eg_layers ? B * (hc + 1) * D * F : 0},
      {&b->ids, B * 4},
      {&b->pos, B * 4},
      {&b->rpos, B * 4},
      {&b->ridx, S * K * 4},
      {&b->sel, B * Fs * 4},
      {&b->n_sel, B * 4},
      {&b->cand, B * (uint64_t)f->cand_words * 4},
      {&b->clist, f->cand_words ? (uint64_t)f->score_rows * (uint64_t)g->cand_blocks * 4 : 0},
      {&b->clist_n, f->cand_words ? (uint64_t)f->score_rows * 4 : 0},
      {&b->bmax, f->cand_words ? (uint64_t)f->score_rows * (((uint64_t)f->score_stride + g->cand_block - 1) / g->cand_block) * F : 0},
      {&b->sel_chunk, f->sel_chunk_bytes},
      {&b->rwp, P * F},
      {&b->x16, f->x16_bytes},
      /* past the last slot, a part's tiles read whole: group_gemm_kernel loads up to 8 tiles past its own */
      {&b->xe16, f->xe16_bytes},
      {&b->oa_cnt, FWD_MAX_GROUPS * 4},
      {&b->keep, B * 4},
      {&b->back, B * 4},
      {&b->gw, S * FWD_GUESS_K * F},
  };
  _Static_assert(sizeof want / sizeof *want == sizeof(Scratch) / sizeof(void *), "every buffer of Scratch, once");
  if (!gpu_bufs_alloc(&f->bufs, f->ledger, want, sizeof want / sizeof *want) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->ovf_host, &f->ovf_dev, 8))
    return false;
  if (f->int4)
  {
    uint64_t dc = D > FF ? D : FF;
    if ((uint64_t)g->q_lora > dc)
      dc = (uint64_t)g->q_lora;
    if ((uint64_t)g->o_groups * (uint64_t)g->o_lora > dc)
      dc = (uint64_t)g->o_groups * (uint64_t)g->o_lora;
    if (hd > dc)
      dc = hd;
    dc = (dc + W4A4_GROUP - 1) / W4A4_GROUP * W4A4_GROUP;
    const uint64_t s2c = ((D > FF ? D : FF) + W4A4_GROUP - 1) / W4A4_GROUP * W4A4_GROUP;
    const bool w4_moe = E <= W4A4_ROUTE_MAX_EXPERTS && K <= W4A4_ROUTE_MAX_K && (D % W4A4_GROUP) == 0 &&
                        (FF % W4A4_GROUP) == 0;
    const uint64_t mq = w4_moe ? (w4a4_act_q_bytes((uint32_t)S, (uint32_t)D) > w4a4_act_q_bytes((uint32_t)P, (uint32_t)FF)
                                      ? w4a4_act_q_bytes((uint32_t)S, (uint32_t)D)
                                      : w4a4_act_q_bytes((uint32_t)P, (uint32_t)FF))
                               : 0;
    const uint64_t msx = w4_moe ? (w4a4_act_sx_bytes((uint32_t)S, (uint32_t)D) >
                                           w4a4_act_sx_bytes((uint32_t)P, (uint32_t)FF)
                                       ? w4a4_act_sx_bytes((uint32_t)S, (uint32_t)D)
                                       : w4a4_act_sx_bytes((uint32_t)P, (uint32_t)FF))
                                : 0;
    const GpuWant w4_want[] = {
        {&f->w4_x_q, w4a4_act_q_bytes((uint32_t)S, (uint32_t)dc)},
        {&f->w4_x_sx, w4a4_act_sx_bytes((uint32_t)S, (uint32_t)dc)},
        {&f->w4_s2_q, w4a4_act_q_bytes(2u, (uint32_t)s2c)},
        {&f->w4_s2_sx, w4a4_act_sx_bytes(2u, (uint32_t)s2c)},
        {&f->w4_moe_q, mq},
        {&f->w4_moe_sx, msx},
    };
    if (!gpu_bufs_alloc(&f->bufs, f->ledger, w4_want, sizeof w4_want / sizeof *w4_want))
      return false;
  }
  f->ovf_host[0] = f->ovf_host[1] = 0;
  float pre0[FWD_MAX_BATCH * OPS_MAX_HC] = {0};
  for (uint64_t i = 0; i < B; i++)
    pre0[i * hc] = 1.0f;
  bool need_taps = f->is_primary ? (f->n_tap > 0) : false;
  for (int l = f->layer_lo; !need_taps && l < f->layer_hi; l++)
    need_taps |= f->tapped[l];
  f->xf0 = b->xf, f->moe0 = b->moe, f->mid0 = b->mid, f->f_post0 = b->f_post, f->f_comb0 = b->f_comb;
  f->ovf = (OverflowFlag){f->ovf_dev, 8, false, NULL};
  return fwd_put(b->pre0, pre0, B * hc * F) &&
         (!f->is_primary || fwd_alloc(&f->bufs, &f->argmax_part, ops_argmax_scratch((uint32_t)B))) &&
         (!need_taps || fwd_alloc(&f->bufs, &f->taps, (uint64_t)f->step * f->n_tap * f->g->n_embd * F)) &&
         gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->r_ids, &f->r_ids_dev, P * 4) &&
         gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &f->r_guess, &f->r_guess_dev, S * FWD_GUESS_K * 4) &&
         fwd_pinned(&f->bufs, &f->r_up, f->up_cap) &&
         (f->m_by = malloc(P * 4)) && (f->m_row = malloc(P * 4)) && (f->m_base = malloc(P * 4)) &&
         (f->m_slot0 = malloc(P * 4)) &&
         (f->m_gidx = malloc(FWD_MAX_SLOTS(P, E) * 4)) &&
         (f->m_hidx = malloc(FWD_MAX_SLOTS(P, E) * 4)) &&
         (!f->is_primary || !f->eg_layers ||
          gpu_bufs_host_portable(&f->bufs, f->ledger, &f->stage, NS * B * (uint64_t)f->eg_layers * cols * row)) &&
         fwd_pinned(&f->bufs, &f->pin, sizeof *f->pin) && subs(f) &&
         (!f->is_primary ||
          ((f->slot = malloc(f->max_tokens * sizeof *f->slot)) &&
           memset(f->slot, 0xff, f->max_tokens * sizeof *f->slot))) &&
         hipEventCreateWithFlags(&f->routed, hipEventDisableTiming) == hipSuccess &&
         hipEventCreateWithFlags(&f->passed, hipEventDisableTiming) == hipSuccess;
}

static bool freqs(Forward *f)
{
  const Geometry *g = f->g;
  float a[ROPE_MAX_DIM / 2], c[ROPE_MAX_DIM / 2];
  const Rope win = {g->rope_dim, g->rope_base, 0, g->rope_factor, g->yarn_beta_fast, g->yarn_beta_slow};
  const Rope comp = {g->rope_dim, g->compress_rope_base, g->rope_original, g->rope_factor, g->yarn_beta_fast,
                     g->yarn_beta_slow};
  const uint64_t bytes = (uint64_t)g->rope_dim / 2 * sizeof(float);
  return rope_freqs(&win, a) && rope_freqs(&comp, c) && fwd_alloc(&f->bufs, &f->freqs_win, bytes) &&
         fwd_alloc(&f->bufs, &f->freqs_comp, bytes) && fwd_put(f->freqs_win, a, bytes) && fwd_put(f->freqs_comp, c, bytes);
}

bool fwd_stage_init_bufs(Forward *f, bool has_npu, uint32_t kv_tokens, char *err)
{
  const Geometry *geo = f->g;
  if (!(freqs(f) && scratch(f, has_npu)))
    return osmos_fail(err, "a GPU allocation refused");
  const uint64_t sb = OPS_ATTN_SCRATCH(f->step, geo->n_heads, (uint64_t)geo->window + geo->ix_topk) * sizeof(float);
  bool want_r[OPS_MAX_RATIO + 1] = {true};
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (geo->compress[l])
      want_r[geo->compress[l]] = true;
  bool ok = true;
  for (uint32_t r = 0; ok && r <= OPS_MAX_RATIO; r++)
  {
    if (!want_r[r])
      continue;
    const AttnCoreDesc d = {.heads = geo->n_heads,
                            .kv_heads = 1,
                            .dk = geo->head_dim,
                            .dv = geo->head_dim,
                            .k_rows = ATTN_ROWS_FP8,
                            .v_rows = ATTN_ROWS_FP8,
                            .s_rows = ATTN_ROWS_FP4,
                            .max_sel = (uint32_t)geo->ix_topk,
                            .window = (uint32_t)geo->window,
                            .slots = f->slots,
                            .scaling = (float)pow(geo->head_dim, -0.5),
                            .term = ATTN_TERM_NONE,
                            .sink = ATTN_SINK_HEAD,
                            .gate = ATTN_GATE_NONE,
                            .block = ATTN_BLOCK_HEADS,
                            .max_tokens = (uint32_t)f->step,
                            .max_keys = (uint32_t)geo->window + (uint32_t)geo->ix_topk,
                            .page_size = r ? KV_PAGE_TOKENS / r : 0u};
    ok = (f->latent[r] = attn_core_create(&d, f->b.att, sb, err)) != NULL;
  }
  if (!ok)
    return false;
  const uint32_t kv_toks = kv_tokens ? kv_tokens : f->max_ctx;
  f->kv_pages = kv_pages_for(kv_toks, KV_PAGE_TOKENS);
  if (f->is_primary)
  {
    f->kv_pool = kv_pool_create(f->kv_pages, KV_PAGE_TOKENS, err);
    if (!f->kv_pool)
      return false;
  }
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
  {
    if (!geo->kv_source[l])
      continue;
    const uint64_t rows = (uint64_t)f->kv_pages * (KV_PAGE_TOKENS / (uint32_t)geo->compress[l]);
    const uint64_t ckb = rows * kv_row_bytes(KV_FP4_E4M3, (uint32_t)geo->head_dim);
    const uint64_t ikb = geo->ix_source[l] ? rows * kv_row_bytes(KV_FP4_POW2, (uint32_t)geo->ix_head_dim) : 0;
    ok = (fwd_alloc(&f->bufs, &f->ckv_pool[l], ckb) && (!ikb || fwd_alloc(&f->bufs, &f->ik_pool[l], ikb))) ||
         osmos_fail(err, "GPU memory refused (the shared KV pool)");
    if (ok)
      f->kv_bytes += ckb + ikb;
  }
  return ok;
}

Forward *forward_create(const Weights *w, int n_layers, uint32_t max_ctx, uint64_t budget, char err[OSMOS_ERR])
{
  return forward_create_ranked(w, n_layers, max_ctx, budget, NULL, err);
}

Forward *forward_create_ranked(const Weights *w, int n_layers, uint32_t max_ctx, uint64_t budget,
                               const uint64_t *picks, char err[OSMOS_ERR])
{
  const ForwardOptions o = {.n_layers = n_layers,
                            .max_ctx = max_ctx,
                            .budget = budget,
                            .picks = picks,
                            .max_tokens = FORWARD_MAX_TOKENS};
  return forward_create_with(w, &o, err);
}

Forward *forward_create_with(const Weights *w, const ForwardOptions *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  const int n_layers = o ? o->n_layers : 0;
  const uint32_t max_ctx = o ? o->max_ctx : 0, max_tokens = o && o->max_tokens ? o->max_tokens : FORWARD_MAX_TOKENS;
  const uint64_t *picks = o ? o->picks : NULL;
  const uint64_t budget = o ? o->budget : 0;
  const uint32_t ctx_cap = (uint32_t)INT32_MAX - FORWARD_MAX_TOKENS - SEQ_MAX_BACK;
  if (!w || n_layers < 1 || n_layers > w->geo.n_layers || !max_ctx || max_ctx > ctx_cap ||
      max_tokens > FORWARD_MAX_TOKENS)
    return osmos_fail(err, "no weights, or layers, a context or a step it cannot run"), NULL;
  /* B2: validate all fixed-capacity geometry bounds up front */
  const Geometry *geo = &w->geo;
  if (geo->hc < 1 || geo->hc > OPS_MAX_HC || geo->n_experts < 1 || geo->n_experts > OPS_MAX_EXPERTS ||
      geo->n_used < 1 || geo->n_used > OPS_MAX_TOPK || geo->n_used > geo->n_experts ||
      geo->window < 1 || geo->window > OPS_MAX_WINDOW || geo->ix_topk < 0 || geo->ix_topk > OPS_MAX_SELECT ||
      geo->o_groups < 1 || geo->o_groups > FWD_MAX_GROUPS)
    return osmos_fail(err, "ds4: model geometry exceeds build limits"), NULL;
  if (w->n_files > FWD_MAX_FILES)
    return osmos_fail(err, "more files than this build maps"), NULL;
  if (o->npu && !(o->npu_share > 0.0f && o->npu_share < 1.0f))
    return osmos_fail(err, "the NPU: a directory and a share in (0, 1)"), NULL;
  if (o->int4 && o->no_int8)
    return osmos_fail(err, "ds4: --int4 cannot be combined with --no-int8"), NULL;
  if (o->int4 && o->npu)
    return osmos_fail(err, "ds4: --int4 cannot be combined with --npu"), NULL;
  if (o->n_devices >= 2u && o->npu)
    return osmos_fail(err, "ds4: --devices cannot be combined with --npu"), NULL;
  if (o->n_devices >= 2u && o->recur.path)
    return osmos_fail(err, "ds4: --devices cannot be combined with --recur"), NULL;
  if (!fwd_keep_check(w, o ? o->keep : 0, picks, err))
    return NULL;
  for (int l = 0; l < n_layers; l++)
  {
    const int r = geo->compress[l];
    if (r && (r < 1 || r > OPS_MAX_RATIO || (r & (r - 1)) != 0 || KV_PAGE_TOKENS % r != 0))
      return osmos_fail(err, "ds4: compress ratio must be a power of two dividing KV_PAGE_TOKENS"), NULL;
  }
  int dev0 = 0;
  if (o->n_devices >= 1u)
  {
    dev0 = o->devices[0];
    if (hipSetDevice(dev0) != hipSuccess)
      return osmos_fail(err, "ds4: hipSetDevice(%d) failed", dev0), NULL;
  }
  else
    (void)hipGetDevice(&dev0);

  const uint32_t n_stages = o->n_devices >= 2u ? o->n_devices : 1u;
  uint32_t layer_lo[OSMOS_MAX_GPUS] = {0}, layer_hi[OSMOS_MAX_GPUS] = {(uint32_t)n_layers};
  const uint32_t kv_pages_plan = kv_pages_for(o->kv_tokens ? o->kv_tokens : max_ctx, KV_PAGE_TOKENS);
  if (n_stages > 1u && !ds4_mgpu_plan(w, n_layers, o, kv_pages_plan, layer_lo, layer_hi, err))
    return NULL;

  Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->root = f, f->device_id = dev0;
  f->layer_lo = (int)layer_lo[0], f->layer_hi = (int)layer_hi[0];
  f->is_primary = true, f->is_last = (n_stages == 1u);
  f->n_stages = n_stages, f->stages[0] = f;
  f->ledger = o->ledger, f->bufs.ledger = o->ledger;
  f->w = w, f->g = geo, f->n_layers = n_layers, f->n_visits = f->n_rings = n_layers, f->max_ctx = max_ctx;
  f->no_guess = o->no_guess, f->budget = budget, f->ahead_limit = o->ahead_limit, f->logit_rows = o->logit_rows;
  f->ram_kept = o->fill_set ? o->fill : FIT_RAM_FREE;
  f->eg_layers = fwd_engram_layers(w, n_layers);
  f->eg_hash_layers = fwd_engram_layers(w, geo->n_layers);
  f->max_tokens = max_tokens;
  if (max_tokens < FWD_MAX_BATCH)
    f->n_subs = 1, f->step = (max_tokens + MM_TILE - 1) / MM_TILE * MM_TILE;
  else
    f->n_subs = (max_tokens + FWD_MAX_BATCH - 1) / FWD_MAX_BATCH, f->step = FWD_MAX_BATCH;
  f->slots = (uint32_t)geo->window + f->step;
  fwd_decoder(f);
  f->score_stride = 1;
  for (int l = 0; l < n_layers; l++)
    if (geo->compress[l] && max_ctx / (uint32_t)geo->compress[l] > f->score_stride)
      f->score_stride = max_ctx / (uint32_t)geo->compress[l];
  /* A6: ckv_f only unpacks when run * ix_topk > rows (at most step * ix_topk rows) */
  uint64_t ckv_cap = f->score_stride < FWD_CKV_F32_ROWS ? f->score_stride : FWD_CKV_F32_ROWS;
  const uint64_t step_ckv = (uint64_t)f->step * (uint64_t)(geo->ix_topk ? geo->ix_topk : 1);
  if (step_ckv < ckv_cap)
    ckv_cap = step_ckv;
  f->ckv_f_rows = ckv_cap ? (uint32_t)ckv_cap : 1u;
  const uint64_t fit = FWD_SCORE_BYTES / ((uint64_t)f->score_stride * sizeof(float));
  f->score_rows = fit >= f->step ? f->step : fit ? (uint32_t)fit : 1;
  if (geo->cand_source >= 0 && geo->cand_source < n_layers && geo->compress[geo->cand_source] && geo->cand_block > 0 &&
      ((uint64_t)max_ctx / (uint32_t)geo->compress[geo->cand_source] + (uint64_t)geo->cand_block - 1) /
              (uint64_t)geo->cand_block >
          (uint64_t)geo->cand_blocks)
    f->cand_words = (uint32_t)((((uint64_t)f->score_stride + (uint64_t)geo->cand_block - 1) / (uint64_t)geo->cand_block +
                                31ull) /
                               32ull);
  {
    const uint32_t topk = (uint32_t)geo->ix_topk, cb = (uint32_t)geo->cand_blocks;
    const uint64_t nb = geo->cand_block ? ((uint64_t)f->score_stride + (uint64_t)geo->cand_block - 1) /
                                              (uint64_t)geo->cand_block
                                        : 0;
    uint64_t need = 0;
    if (ops_select_chunked(1u, f->score_stride, topk))
      need = ops_select_scratch(f->score_rows, topk);
    const uint32_t nb32 = nb > UINT32_MAX ? UINT32_MAX : (uint32_t)nb;
    if (f->cand_words && ops_select_chunked(1u, nb32, cb))
    {
      const uint64_t cneed = ops_select_scratch(f->score_rows, cb);
      if (cneed > need)
        need = cneed;
    }
    f->sel_chunk_bytes = need;
  }
  f->eg_fd = -1;
  f->pf.on = getenv("DS4_PROFILE") != NULL;
  f->no_int8 = o && o->no_int8;
  f->int4 = o && o->int4;
  f->int4_dense = o && o->int4_dense;
  f->dq_mode = o ? o->dense_quant : OSMOS_DQ_NONE;
  f->dq_calib = o ? o->calib : NULL;
  f->has_calib = o && o->calib != NULL;
  f->calib_id = (o && o->calib) ? o->calib->identity : 0ull;
  f->draft_depth = !(o && o->no_draft_depth);
  for (int i = 0; i < FWD_MAX_FILES; i++)
    f->fds[i] = f->dfds[i] = -1;
  DsparkIndex *dix = NULL;
  bool at[WEIGHTS_MAX_LAYERS] = {false};
  if (o->drafter && !fwd_drafter_plan(f, o->drafter, &dix, at, err))
    return forward_destroy(f), NULL;
  if (o->drafter)
    fwd_taps_plan(f, at);
  if (!fwd_recur_make(f, &o->recur, err))
    return dspark_index_destroy(dix), forward_destroy(f), NULL;
  bool ok = true, direct = true;
  for (int i = 0; ok && i < w->n_files; i++)
    ok = (f->fds[i] = open(w->paths[i], O_RDONLY)) >= 0 &&
         (direct = (f->dfds[i] = open(w->paths[i], O_RDONLY | O_DIRECT)) >= 0);
  char eerr[OSMOS_ERR] = "";
  if (!ok && !direct)
    osmos_fail(err, "a model file could not be opened O_DIRECT (its filesystem: tmpfs and some FUSE ones refuse it)");
  else if (!ok)
    osmos_fail(err, "a model file could not be opened");
  else if (f->eg_layers && (f->eg_fd = fwd_engram_fd(f, w)) < 0)
    ok = osmos_fail(err, "the Engram's file could not be opened (or spans multiple shards)");
  else if (f->eg_layers && !(f->hash = engram_create(w, f->fds, eerr)))
    ok = osmos_fail(err, "%s", eerr);
  else if (!fwd_gates(f, w, err))
    ok = false;
  else if (f->eg_layers &&
           (!(f->rows = calloc((size_t)f->step * f->eg_hash_layers * (size_t)geo->engram_cols, sizeof *f->rows)) ||
            !(f->eg_off = calloc((size_t)f->n_subs * f->step * f->eg_layers * (size_t)geo->engram_cols + 1,
                                 sizeof *f->eg_off))))
    ok = osmos_fail(err, "out of memory");
  else if (f->eg_layers &&
           !(f->eg_read = rowread_create_cached(FWD_ROW_THREADS, (uint32_t)fwd_engram_row_bytes(w, n_layers),
                                                ROWREAD_CACHE_DEFAULT)))
    ok = osmos_fail(err, "Engram's readers could not start");
  const size_t nu = (size_t)n_layers * geo->n_experts;
  ok = ok && fwd_dense(f, err) && fwd_oa_tables(f, err) &&
       ((f->picks = calloc(nu, sizeof *f->picks)) || osmos_fail(err, "out of memory")) &&
       fwd_stage_init_bufs(f, o->npu != NULL, o->kv_tokens, err) &&
       fwd_lane_make(f, o->cpu_threads, o->cpu_cores, err);
  if (ok)
    f->lane = o->lane;
  if (ok && dix)
    ok = (f->drafter = fwd_drafter_make(f, dix, err)) != NULL, dix = NULL;
  dspark_index_destroy(dix);
  if (ok && n_stages > 1u)
    ok = ds4_mgpu_create_stages(f, o, o->kv_tokens, layer_lo, layer_hi, err);
  if (ok && o->adapter && (o->adapter->n_embd != geo->n_embd || o->adapter->n_layers != n_layers))
    ok = osmos_fail(err, "ds4: an adapter made for other weights");
  for (uint32_t d = 0; ok && o->adapter && d < n_stages; d++)
  {
    Forward *st = f->stages[d];
    if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      ok = osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
    else
      ok = osmos_adapter_gpu_upload(o->adapter, &o->adapter_ov, st->ledger, &st->ad, err);
  }
  if (n_stages > 1u)
    (void)hipSetDevice(f->device_id);
  ok = ok && fwd_experts(f, budget, picks, o->keep, o->npu != NULL, err);
  for (uint32_t d = 0; ok && d < n_stages; d++)
  {
    Forward *st = f->stages[d];
    if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      ok = osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
    else
      ok = fwd_keep_routers(st, err);
    if (ok && !st->look_on && !ledger_is_discrete(st->ledger))
      fwd_lookahead_make(st, st->mem && membrane_resident_frac(st->mem) < 1.0f);
    if (ok && f->pf.on)
      fprintf(stderr,
              "ds4 profile stage %u (dev %d L%d..%d): look_on=%d stage_ring=%.1f MiB vram_left=%.1f MiB ram_left=%.1f MiB\n",
              d, st->device_id, st->layer_lo, st->layer_hi - 1, (int)st->look_on,
              (double)st->stage_ring.slab_bytes / (1ull << 20),
              (double)ledger_vram_left(st->ledger) / (1ull << 20),
              (double)ledger_ram_left(st->ledger) / (1ull << 20));
  }
  if (n_stages > 1u)
    (void)hipSetDevice(f->device_id);
  ok = ok && (!o->npu || fwd_npu_make(f, o->npu, o->npu_share, err));
  if (!ok)
  {
    forward_destroy(f);
    return NULL;
  }
  f->clist_sub = -1;
  f->use_q8 = !f->no_int8 && q8_enabled();
  for (uint32_t d = 1; d < n_stages; d++)
    f->stages[d]->use_q8 = f->use_q8;
  f->identity = fwd_compute_identity(f);
  return f;
}

struct Drafter *forward_drafter(const Forward *f) { return f ? f->drafter : NULL; }

uint64_t forward_budget(const Forward *f) { return f ? f->budget : 0; }
void forward_adapter_note(const Forward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}

bool forward_room(const Forward *f, uint64_t *bytes)
{
  size_t free_b = 0, total = 0;
  if (!f || !bytes || hipMemGetInfo(&free_b, &total) != hipSuccess)
    return false;
  *bytes = fit_room((uint64_t)free_b, fit_ram_available(), f->ram_kept);
  return true;
}

void fwd_stage_destroy_body(Forward *f)
{
  if (!f)
    return;
  (void)hipDeviceSynchronize();
  for (int r = 0; r <= OPS_MAX_RATIO; r++)
    attn_core_destroy(f->latent[r]), f->latent[r] = NULL;
  w4a4_experts_destroy(&f->w4_ex);
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  ds4_stage_ring_destroy(&f->stage_ring);
  dev_experts_destroy(&f->dev_ex);
  free((void *)f->vram_tab), f->vram_tab = NULL;
  resident_destroy(f->res), f->res = NULL;
  hip_slots_destroy(f->gpu_slots), f->gpu_slots = NULL;
  if (f->xf0)
    f->b.xf = f->xf0, f->b.moe = f->moe0, f->b.mid = f->mid0, f->b.f_post = f->f_post0, f->b.f_comb = f->f_comb0;
  free(f->m_by), free(f->m_row), free(f->m_base), free(f->m_slot0), free(f->m_gidx), free(f->m_hidx);
  free(f->picks_all), free(f->picks_tmp);
  if (f->sub[0].h)
  {
    const Sub *s = &f->sub[0];
    f->b.h = s->h, f->b.f_pre = s->f_pre, f->b.pos = s->pos, f->b.sel = s->sel, f->b.n_sel = s->n_sel;
    f->b.cand = s->cand;
    f->b.oa_cnt = s->oa_cnt, f->b.keep = s->keep, f->b.back = s->back, f->pin = s->pin, f->rows = s->rows;
  }
  gpu_bufs_free(&f->bufs);
  free(f->tdev), f->tdev = NULL;
  free(f->ttype), f->ttype = NULL;
  if (f->routed)
    hipEventDestroy(f->routed), f->routed = NULL;
  if (f->passed)
    hipEventDestroy(f->passed), f->passed = NULL;
  if (f->look_ev)
    hipEventDestroy(f->look_ev), f->look_ev = NULL;
  if (f->e_sh_in)
    hipEventDestroy(f->e_sh_in), f->e_sh_in = NULL;
  if (f->e_sh_out)
    hipEventDestroy(f->e_sh_out), f->e_sh_out = NULL;
  for (int i = 0; i < 2; i++)
    if (f->bounce_ev[i])
      hipEventDestroy(f->bounce_ev[i]), f->bounce_ev[i] = NULL;
  if (f->s2)
    hipStreamDestroy(f->s2), f->s2 = NULL;
}

void forward_destroy(Forward *f)
{
  if (!f)
    return;
  static const char *const part[8] = {"embed", "engram", "attn mixes", "attention", "ffn mixes", "experts",
                                      "layer out", "head + settle"};
  for (int k = 0; f->pf.on && k < 2; k++)
  {
    if (!f->pf.steps[k])
      continue;
    fprintf(stderr, "ds4 profile (%s steps): %llu steps, %llu tokens, %.2f ms a step\n", k ? "prompt" : "small",
            (unsigned long long)f->pf.steps[k], (unsigned long long)f->pf.tokens[k],
            1e3 * f->pf.step_s[k] / (double)f->pf.steps[k]);
    for (int p = 0; p < 8; p++)
      fprintf(stderr, "  %-14s %8.2f ms a step\n", part[p], 1e3 * f->pf.s[k][p] / (double)f->pf.steps[k]);
  }
  (void)ds4_mgpu_drain_all(f);
  fwd_drafter_destroy(f->drafter);
  ds4_mgpu_destroy_stages(f);
  fwd_recur_destroy(f);
  kv_pool_destroy(f->kv_pool);
  membrane_destroy(f->mem);
  fwd_npu_destroy(f);
  host_slots_destroy(f->hs), host_slots_destroy(f->hs_stream);
  rowread_destroy(f->eg_read);
  free(f->eg_off);
  free(f->picks), free(f->units), free(f->live);
  fwd_cpu_destroy(f);
  for (int k = 1; k < FWD_MAX_SUBS; k++)
    free(f->sub[k].rows);
  fwd_stage_destroy_body(f);
  for (int i = 0; i < FWD_MAX_FILES; i++)
  {
    if (f->fds[i] >= 0)
      close(f->fds[i]);
    if (f->dfds[i] >= 0)
      close(f->dfds[i]);
  }
  if (f->eg_fd >= 0)
    close(f->eg_fd);
  engram_destroy(f->hash);
  free(f->slot);
  free(f->rows);
  free(f);
}

void forward_probe(Forward *f, OsmosProbe fn, void *arg)
{
  if (!f)
    return;
  f->probe = fn;
  f->probe_arg = arg;
}

void forward_tap(Forward *f, ds4_tap_fn fn, void *arg)
{
  if (!f)
    return;
  f->tap = fn, f->tap_arg = arg;
  for (uint32_t s = 0; s < f->n_stages; s++)
    if (f->stages[s])
      f->stages[s]->tap = fn, f->stages[s]->tap_arg = arg;
}

const float *forward_stream(const Forward *f) { return f ? f->b.h : NULL; }
bool forward_whole(const Forward *f) { return f && (f->w4a4_experts || !f->mem || membrane_whole(f->mem)); }
bool forward_apart(const Forward *f) { return !f || !f->w4a4_experts; }
float forward_resident_frac(const Forward *f)
{
  if (!f)
    return 0.0f;
  if (f->w4a4_experts || !f->mem)
    return 1.0f;
  const float mf = membrane_resident_frac(f->mem);
  size_t vram_u = 0;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
    if (f->stages[d])
      vram_u += f->stages[d]->dev_ex.n_units;
  size_t total_u = (size_t)f->n_layers * (size_t)f->g->n_experts;
  if (f->live)
  {
    size_t nl = 0;
    for (size_t u = 0; u < total_u; u++)
      nl += f->live[u] ? 1u : 0u;
    total_u = nl;
  }
  if (!vram_u || !total_u || vram_u >= total_u)
    return mf;
  const double vf = (double)vram_u / (double)total_u;
  return (float)(vf + (1.0 - vf) * (double)mf);
}
uint64_t forward_kv_bytes(const Forward *f)
{
  if (!f)
    return 0;
  uint64_t tot = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      tot += f->stages[d]->kv_bytes;
  return tot;
}
uint32_t forward_kv_pages(const Forward *f) { return f ? f->kv_pages : 0; }
uint32_t forward_kv_used(const Forward *f) { return f ? kv_pool_used(f->kv_pool) : 0; }
bool forward_kv_full(const Forward *f) { return f && f->kv_full; }
void forward_kv_shuffle(Forward *f, uint64_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, (uint32_t)seed);
}
const uint64_t *forward_picks(const Forward *f)
{
  if (!f || !f->whole || !f->picks_d || !f->picks_all || !f->picks_tmp)
    return f ? f->picks : NULL;
  const uint32_t E = (uint32_t)f->g->n_experts;
  const size_t n = (size_t)f->n_layers * E;
  memcpy(f->picks_all, f->picks, n * sizeof *f->picks_all);
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Forward *st = f->stages[d];
    if (!st || !st->whole || !st->picks_d || !st->picks_tmp)
      continue;
    if (ns > 1u && d > 0u)
      (void)hipSetDevice(st->device_id);
    if (hipMemcpy(st->picks_tmp, st->picks_d, n * sizeof *st->picks_tmp, hipMemcpyDeviceToHost) != hipSuccess)
    {
      if (ns > 1u)
        (void)hipSetDevice(f->device_id);
      return NULL;
    }
    for (int l = st->layer_lo; l < st->layer_hi; l++)
      for (uint32_t e = 0; e < E; e++)
      {
        const size_t u = (size_t)l * E + e;
        f->picks_all[u] += st->picks_tmp[u];
      }
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
  return f->picks_all;
}
void forward_extra_mem(const Forward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note, size_t note_cap)
{
  MgpuStageMem st[OSMOS_MAX_GPUS];
  uint32_t n = 0;
  if (f && f->n_stages > 1u)
    for (uint32_t d = 0; d < f->n_stages && d < OSMOS_MAX_GPUS; d++)
    {
      const Forward *s = f->stages[d];
      st[n++] = s ? (MgpuStageMem){s->device_id, s->layer_lo, s->layer_hi, s->ledger} : (MgpuStageMem){0};
    }
  mgpu_extra_mem(st, n, vram, ram, held, note, note_cap);
}

void forward_dq_note(const Forward *f, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  uint32_t nq5 = 0, nq8 = 0, hits = 0;
  int64_t delta = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
    {
      nq5 += f->stages[d]->dq_stats.n_q5k;
      nq8 += f->stages[d]->dq_stats.n_q8;
      hits += f->stages[d]->dq_stats.calib_hits;
      delta += f->stages[d]->dq_stats.delta_bytes;
    }
  osmos_dq_note(f->dq_mode, nq5, nq8, delta, hits, f->has_calib, out, cap);
}

bool forward_calib_register(const Forward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "ds4: invalid calibration register arguments");
  if (f->n_stages > 1u)
    return osmos_fail(err, "ds4: activation calibration requires a single GPU");
  const Weights *w = f->w;
  if (w->output && w->output->n_dims == 2 && w->output->dims[0] <= UINT32_MAX && fwd_dev(f, w->output))
    if (!calib_tap_add_tensor(tap, w->output->name, fwd_dev(f, w->output), (uint32_t)w->output->dims[0], err))
      return false;
  const size_t per_layer = sizeof(LayerWeights) / sizeof(const GgufTensor *);
  for (int l = 0; l < f->n_layers; l++)
  {
    const LayerWeights *L = &w->layer[l];
    const GgufTensor *const *ts = (const GgufTensor *const *)L;
    for (size_t i = 0; i < per_layer; i++)
    {
      const GgufTensor *t = ts[i];
      if (!t || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t == L->eg_embd || t == L->exp_gate || t == L->exp_up ||
          t == L->exp_down || t == L->eg_q || t == L->eg_k || t == L->eg_gate)
        continue;
      const void *dev = fwd_dev(f, t);
      if (dev && !calib_tap_add_tensor(tap, t->name, dev, (uint32_t)t->dims[0], err))
        return false;
    }
  }
  return true;
}
void forward_guesses(const Forward *f, uint64_t *streamed, uint64_t *guessed, uint64_t *read)
{
  MembraneStats s = {0};
  if (f && f->mem)
    membrane_stats(f->mem, &s);
  if (streamed)
    *streamed = s.streamed;
  if (guessed)
    *guessed = s.guessed;
  if (read)
    *read = s.guess_read;
}
void forward_waits(const Forward *f, uint64_t n[2], uint64_t ns[2])
{
  MembraneStats s = {0};
  if (f && f->mem)
    membrane_stats(f->mem, &s);
  if (n)
    n[0] = s.waits[0], n[1] = s.waits[1];
  if (ns)
    ns[0] = s.wait_ns[0], ns[1] = s.wait_ns[1];
}
const float *forward_logits(const Forward *f) { return f ? f->b.vocab : NULL; }
uint32_t forward_logit_rows(const Forward *f) { return f ? f->vocab_rows : 0; }

static bool settle(void *f) { return fwd_settle(f); }

void forward_kept_view(const Forward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot, f->step_n, f->b.vocab, (uint32_t)f->g->n_vocab, f->b.ids, f->argmax_part,
                    NULL,    f->pin->greedy, settle, (void *)f, NULL};
}

bool forward_greedy(Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  osmos_clear(err);
  KeptView k;
  forward_kept_view(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}
