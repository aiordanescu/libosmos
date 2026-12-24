/* Qwen4 multi-GPU bandwidth-weighted pipeline layer split (q4x_impl.h) */
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/membrane.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"
#include "q4x_impl.h"

#define F sizeof(float)

static uint64_t t_bytes(const GgufTensor *t) { return t ? t->bytes : 0; }

static uint64_t t_w4_bytes(const Q4xForward *f, const GgufTensor *t, bool w4, bool dq_elig)
{
  if (!t)
    return 0;
  if (w4 && t->n_dims == 2 && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
      w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  if (dq_elig && f->dq_mode != OSMOS_DQ_NONE && t->n_dims == 2)
    return gpu_tensor_bytes_dq(t, osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]));
  return t->bytes;
}

static uint64_t expert_w4_bytes(const GgufTensor *t, uint32_t E, bool w4)
{
  if (!t)
    return 0;
  if (w4 && t->n_dims == 3 && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
      w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return (uint64_t)E * w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  return t->bytes;
}

static uint64_t layer_weight_bytes(const Q4xForward *f, int l, uint32_t kv_pages, uint32_t lanes)
{
  const Q4xWeights *w = f->w;
  const Q4xGeometry *g = &w->geo;
  const Q4xLayer *L = &w->layer[l];
  const bool w4d = f->int4;
  const bool w4e = f->int4 && !f->int4_dense;
  const uint32_t E = (uint32_t)g->n_experts;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  uint64_t b = t_bytes(L->hc_attn_norm) + t_bytes(L->hc_attn_down) + t_bytes(L->hc_attn_up) +
               t_bytes(L->hc_ffn_norm) + t_bytes(L->hc_ffn_down) + t_bytes(L->hc_ffn_up);
  if (L->hc_attn_inject != L->hc_attn_down)
    b += t_bytes(L->hc_attn_inject);
  if (L->hc_ffn_inject != L->hc_ffn_down)
    b += t_bytes(L->hc_ffn_inject);
  if (l == g->ple_layer)
    b += t_bytes(L->ple_key) + t_bytes(L->ple_value) + t_bytes(L->ple_norm_key) + t_bytes(L->ple_norm_query) +
         t_bytes(L->ple_norm_conv) + t_bytes(L->ple_conv);
  if (g->recurrent[l])
  {
    b += t_w4_bytes(f, L->qkv, w4d, true) + (L->gate != L->qkv ? t_w4_bytes(f, L->gate, w4d, true) : 0) +
         t_bytes(L->alpha) + (L->beta != L->alpha ? t_bytes(L->beta) : 0) +
         t_bytes(L->conv) + t_bytes(L->a) + t_bytes(L->dt) + t_bytes(L->ssm_norm) +
         t_w4_bytes(f, L->ssm_out, false, true);
    b += (uint64_t)lanes * Q4X_SLOTS * (sb.ssm + sb.conv);
  }
  else
  {
    const uint64_t kv_slab = (uint64_t)kv_pages * KV_PAGE_TOKENS * sb.kv_row;
    const uint64_t ix_slab = (uint64_t)kv_pages * (KV_PAGE_TOKENS / (uint32_t)g->ix_ratio) * sb.ix_block;
    const bool sens = osmos_dq_takes_sensitive(f->dq_mode);
    b += t_w4_bytes(f, L->q, w4d, true) + t_w4_bytes(f, L->k, false, sens) + t_w4_bytes(f, L->v, false, sens) +
         t_w4_bytes(f, L->out, false, true) +
         t_bytes(L->q_norm) + t_bytes(L->k_norm) +
         t_bytes(L->ix_k) + t_bytes(L->ix_q) +
         t_bytes(L->ix_k_norm) + t_bytes(L->ix_q_norm) +
         2u * kv_slab + ix_slab + (uint64_t)lanes * sb.ix_ring;
  }
  b += t_bytes(L->router) + t_bytes(L->sh_gate_inp) +
       t_w4_bytes(f, L->sh_gate, w4d, true) + t_w4_bytes(f, L->sh_up, w4d, true) + t_w4_bytes(f, L->sh_down, w4d, true) +
       expert_w4_bytes(L->exp_gate, E, w4e) + expert_w4_bytes(L->exp_up, E, w4e) + expert_w4_bytes(L->exp_down, E, w4e);
  return b;
}

static uint64_t stage_moe_est(const Q4xForward *f, int lo, int hi)
{
  const Q4xWeights *w = f->w;
  const uint32_t E = (uint32_t)w->geo.n_experts;
  const bool w4e = f->int4 && !f->int4_dense;
  uint64_t b = 0;
  for (int l = lo; l < hi; l++)
  {
    const Q4xLayer *L = &w->layer[l];
    b += expert_w4_bytes(L->exp_gate, E, w4e) + expert_w4_bytes(L->exp_up, E, w4e) +
         expert_w4_bytes(L->exp_down, E, w4e);
  }
  return b;
}

static uint64_t primary_fixed_bytes(const Q4xForward *f, uint32_t kv_pages)
{
  const Q4xWeights *w = f->w;
  const Q4xGeometry *g = &w->geo;
  uint64_t b = t_bytes(w->embed) + (w->output != w->embed ? t_w4_bytes(f, w->output, false, true) : 0) +
               t_bytes(w->out_hc_norm) + t_bytes(w->out_hc_down) + t_bytes(w->out_hc_up) +
               (uint64_t)f->logit_rows * (uint64_t)g->n_vocab * F;
  if (!f->stream_ngram && w->ple_table)
    b += t_bytes(w->ple_table);
  if (f->mtp)
  {
    const Q4xSeqBytes sb = q4x_seq_bytes(g);
    const uint64_t kv_slab = (uint64_t)kv_pages * KV_PAGE_TOKENS * sb.kv_row;
    const uint64_t ix_slab = (uint64_t)kv_pages * (KV_PAGE_TOKENS / (uint32_t)g->ix_ratio) * sb.ix_block;
    b += 2u * kv_slab + ix_slab + q4x_mtp_head_bytes(f) + (128ull << 20);
    if (f->mtp->model != w->model)
    {
      for (size_t i = 0; i < f->mtp->model->n_tensors; i++)
        if (!q4x_skip_mtp(&f->mtp->model->tensors[i]))
          b += f->mtp->model->tensors[i].bytes;
    }
    else
    {
      const Q4xLayer *L = &f->mtp->layer;
      b += t_bytes(f->mtp->eh_proj) + t_bytes(f->mtp->head_down) + t_bytes(f->mtp->head_up) +
           t_bytes(f->mtp->head_norm) + t_bytes(f->mtp->hnorm) + t_bytes(f->mtp->enorm) +
           t_bytes(L->exp_gate) + t_bytes(L->exp_up) + t_bytes(L->exp_down) +
           t_bytes(L->sh_gate) + t_bytes(L->sh_up) + t_bytes(L->sh_down) +
           t_bytes(L->q) + t_bytes(L->k) + t_bytes(L->v) + t_bytes(L->out);
    }
  }
  if (f->df)
  {
    for (size_t i = 0; i < f->df->model->n_tensors; i++)
      b += f->df->model->tensors[i].bytes;
    b += (128ull << 20);
  }
  return b;
}

bool q4x_mgpu_plan(const Q4xForward *f, const Q4xOptions *o, uint32_t kv_pages, uint32_t layer_lo[OSMOS_MAX_GPUS],
                   uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t ng = o->n_devices;
  if (ng < 2u || ng > OSMOS_MAX_GPUS)
    return osmos_fail(err, "q4x: invalid multi-GPU count %u", ng);
  if (g->n_layers < (int)ng)
    return osmos_fail(err, "q4x: model has %d layers, fewer than %u requested GPUs", g->n_layers, ng);

  const uint32_t nl = f->lanes ? f->lanes : 1u;
  uint64_t lbytes[Q4X_MAX_LAYERS];
  uint64_t total_layers = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    lbytes[l] = layer_weight_bytes(f, l, kv_pages, nl);
    total_layers += lbytes[l];
  }

  uint64_t vram[OSMOS_MAX_GPUS], fixed[OSMOS_MAX_GPUS];
  double bw[OSMOS_MAX_GPUS];
  const uint64_t stage_scr = (1024ull << 20) + FIT_HEADROOM;
  uint64_t total_avail = 0;
  for (uint32_t d = 0; d < ng; d++)
  {
    GpuDeviceInfo info;
    if (!gpu_device_info(o->devices[d], &info))
      return osmos_fail(err, "q4x: GPU device %d not available", o->devices[d]);
    vram[d] = info.free_bytes;
    bw[d] = info.bw_gbps > 0.0 ? info.bw_gbps : 1.0;
    fixed[d] = stage_scr + (d == 0u ? primary_fixed_bytes(f, kv_pages) : 0u);
    if (fixed[d] >= vram[d])
      fixed[d] = vram[d] / 4u;
    total_avail += vram[d] - fixed[d];
  }

  if (total_avail < total_layers)
  {
    const uint64_t deficit = total_layers - total_avail + (256ull << 20) * ng;
    for (uint32_t d = 0; d < ng; d++)
    {
      const uint64_t a = vram[d] - fixed[d];
      const uint64_t add = total_avail ? (uint64_t)((__uint128_t)deficit * a / total_avail) + (256ull << 20)
                                       : deficit / ng + (256ull << 20);
      vram[d] += add;
    }
  }
  if (!mem_gpu_layer_split((uint32_t)g->n_layers, lbytes, ng, vram, fixed, bw, layer_lo, layer_hi))
    return osmos_fail(err, "q4x: could not partition %d layers across %u GPUs", g->n_layers, ng);
  for (uint32_t d = 0; d < ng; d++)
    if (layer_lo[d] >= layer_hi[d])
      return osmos_fail(err, "q4x: GPU %d received empty layer range (too many GPUs for model)", o->devices[d]);
  if (g->ple_layer >= (int)layer_hi[0])
    return osmos_fail(err, "q4x: ple_layer %d falls past primary GPU stage (%u..%u)", g->ple_layer, layer_lo[0],
                      layer_hi[0]);
  return true;
}

bool q4x_mgpu_create_stages(Q4xForward *f, const Q4xOptions *o, uint32_t kv_tokens,
                            const uint32_t layer_lo[OSMOS_MAX_GPUS], const uint32_t layer_hi[OSMOS_MAX_GPUS],
                            char err[OSMOS_ERR])
{
  const Q4xWeights *w = f->w;
  const Q4xGeometry *g = &w->geo;
  const uint64_t n = f->max_tokens, hd = (uint64_t)g->hc * (uint64_t)g->n_embd, D = (uint64_t)g->n_embd;
  if (!gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_h, n * hd * F))
    return gpu_fail_alloc(f->ledger, err, "q4x: pinned host memory refused (multi-GPU residual bounce)");
  if (f->n_taps > 0 && !gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_taps, (uint64_t)f->n_taps * n * D * F))
    return gpu_fail_alloc(f->ledger, err, "q4x: pinned host memory refused (multi-GPU tap bounce)");
  if (f->n_stages == 2u)
    for (uint32_t i = 0; i < Q4X_PIPE_MAX_CHUNKS; i++)
      if (hipEventCreateWithFlags(&f->pipe_ev[i], hipEventDisableTiming) != hipSuccess)
        return osmos_fail(err, "q4x: GPU %d pipeline event refused", f->device_id);

  f->stage_moe_bytes = stage_moe_est(f, f->layer_lo, f->layer_hi);
  f->stages[0] = f;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    if (hipSetDevice(o->devices[d]) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: hipSetDevice(%d) failed", o->devices[d]);
    Q4xForward *s = calloc(1, sizeof *s);
    if (!s)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (multi-GPU stage)");
    /* a stage is put in f->stages only once its ledger is made: teardown's body reads its weights (s->w) */
    if (!(s->stage_ledger = ledger_create(ledger_ram_kept(f->ledger), err)))
      return free(s), (void)hipSetDevice(f->device_id), false;
    ledger_share_ram(s->stage_ledger, f->ledger);
    f->stages[d] = s;
    s->w = w;
    s->max_ctx = f->max_ctx;
    s->max_tokens = f->max_tokens;
    s->logit_rows = f->logit_rows;
    s->bf16_mm = f->bf16_mm;
    s->int4 = f->int4;
    s->int4_dense = f->int4_dense;
    s->dq_mode = f->dq_mode;
    s->dq_calib = o->calib;
    s->has_calib = f->has_calib;
    s->calib_id = f->calib_id;
    s->lanes = f->lanes;
    s->no_int8 = f->no_int8;
    s->vision = f->vision;
    s->ledger = s->stage_ledger;
    s->n_taps = f->n_taps;
    s->tap_feature = f->tap_feature;
    memcpy(s->tap_layer, f->tap_layer, sizeof s->tap_layer);
    s->rope = f->rope;
    s->n_slots = g->n_layers;
    s->exp_units = f->exp_units;
    s->ple_fd = -1;
    s->device_id = o->devices[d];
    s->layer_lo = (int)layer_lo[d];
    s->layer_hi = (int)layer_hi[d];
    s->is_primary = false;
    s->n_stages = 1u;
    s->stages[0] = s;
    s->stage_moe_bytes = stage_moe_est(s, s->layer_lo, s->layer_hi);
    if (hipStreamCreateWithFlags(&s->s0, 0) != hipSuccess ||
        hipStreamCreateWithFlags(&s->s2, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&s->e_in, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&s->e_out, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&s->pin_free, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&s->e_mix, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&s->e_inj, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&s->e_gates, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&s->e_ix, hipEventDisableTiming) != hipSuccess ||
        !(s->wait_ev = gpu_event_create()) || !(s->sub_seq = calloc(Q4X_MAX_RUNS, sizeof *s->sub_seq)))
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: GPU %d streams/events refused", s->device_id);
    if (f->n_stages == 2u)
      for (uint32_t i = 0; i < Q4X_PIPE_MAX_CHUNKS; i++)
        if (hipEventCreateWithFlags(&s->pipe_ev[i], hipEventDisableTiming) != hipSuccess)
          return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: GPU %d pipeline event refused", s->device_id);
    s->st = s->s0;
    const bool ok = q4x_upload(s->ledger, s, w->model, w->overlay, NULL, &s->dev, err) &&
                    (!w->overlay || q4x_upload_overlay(s->ledger, s, w->overlay, NULL, &s->ov_dev, err)) &&
                    q4x_buffers(s, err) && q4x_kv_pool_make(s, kv_tokens, err) &&
                    q4x_repack_w4a4(s, err) && q4x_repack_bf16r(s, err);
    s->dq_calib = NULL;
    if (!ok)
      return (void)hipSetDevice(f->device_id), false;
    const uint64_t raw_fixed = gpu_table_bytes_dq(w->model, s->dev, NULL, s->dq_m) +
                               (w->overlay ? gpu_table_bytes_dq(w->overlay, s->ov_dev, NULL, s->dq_ov) : 0) +
                               s->bufs.bytes;
    s->fixed_bytes = (uint64_t)((int64_t)raw_fixed + s->w4_dense_delta);
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void q4x_mgpu_destroy_stages(Q4xForward *f)
{
  if (!f || f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Q4xForward *s = f->stages[d];
    if (!s)
      continue;
    (void)hipSetDevice(s->device_id);
    q4x_stage_destroy_body(s);
    ledger_destroy(s->stage_ledger);
    free(s);
    f->stages[d] = NULL;
  }
  (void)hipSetDevice(f->device_id);
}

const Q4xForward *q4x_mgpu_stage_for_layer(const Q4xForward *f, int l, uint32_t *idx_out)
{
  if (!f || f->n_stages <= 1u)
  {
    if (idx_out)
      *idx_out = 0u;
    return f;
  }
  for (uint32_t d = 0; d < f->n_stages; d++)
  {
    const Q4xForward *s = f->stages[d];
    if (s && l >= s->layer_lo && l < s->layer_hi)
    {
      if (idx_out)
        *idx_out = d;
      return s;
    }
  }
  if (idx_out)
    *idx_out = 0u;
  return f;
}

bool q4x_mgpu_seq_create(Q4xForward *f, Q4xSeq *s, char err[OSMOS_ERR])
{
  s->stage_seq[0] = s;
  if (f->n_stages <= 1u)
    return true;
  const Q4xGeometry *g = &f->w->geo;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const uint32_t max_pg = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Q4xForward *st = f->stages[d];
    if (hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: hipSetDevice(%d) failed", st->device_id);
    Q4xSeq *ss = calloc(1, sizeof *ss);
    if (!ss)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (stage sequence)");
    ss->f = st;
    s->stage_seq[d] = ss;
    bool ok = q4x_seq_alloc(ss, &ss->kv.d_pages, (uint64_t)(max_pg ? max_pg : 1u) * sizeof(int32_t));
    for (int k = st->layer_lo; ok && k < st->layer_hi; k++)
      ok = g->recurrent[k]
               ? q4x_seq_alloc(ss, &ss->ssm[k], Q4X_SLOTS * sb.ssm) && q4x_seq_alloc(ss, &ss->conv[k], Q4X_SLOTS * sb.conv)
               : q4x_seq_alloc(ss, &ss->ixr[k], sb.ix_ring);
    if (!ok)
      return (void)hipSetDevice(f->device_id),
             gpu_fail_alloc(st->ledger, err, "q4x: GPU memory refused (multi-GPU sequence state)");
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void q4x_mgpu_seq_destroy(Q4xSeq *s)
{
  if (!s || !s->f || s->f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
  {
    Q4xSeq *ss = s->stage_seq[d];
    if (!ss)
      continue;
    (void)hipSetDevice(ss->f->device_id);
    (void)gpu_stream_drain(ss->f->s0);
    if (ss->f->s2)
      (void)gpu_stream_drain(ss->f->s2);
    gpu_bufs_free(&ss->bufs);
    free(ss);
    s->stage_seq[d] = NULL;
  }
  (void)hipSetDevice(s->f->device_id);
}

static bool bounce_stage_taps_d2h_at(const Q4xForward *root, const Q4xForward *st, uint32_t off_tok, uint32_t n)
{
  if (!root->n_taps || !st->b.taps)
    return true;
  const uint64_t D = (uint64_t)root->w->geo.n_embd, T = (uint64_t)root->n_taps * D;
  const int off = root->tap_feature == Q4X_DF_FEATURE_HC_MIXED ? 1 : 0;
  for (uint32_t k = 0; k < root->n_taps; k++)
  {
    const int l = root->tap_layer[k] + off;
    if (l >= st->layer_lo && l < st->layer_hi)
    {
      if (hipMemcpy2DAsync(root->h_bounce_taps + ((uint64_t)k * root->max_tokens + off_tok) * D, D * F,
                           st->b.taps + (uint64_t)k * D, T * F, D * F, n, hipMemcpyDeviceToHost, st->s0) != hipSuccess)
        return false;
    }
  }
  return true;
}

static bool bounce_stage_taps_d2h(const Q4xForward *root, const Q4xForward *st, uint32_t n)
{
  return bounce_stage_taps_d2h_at(root, st, 0u, n);
}

bool q4x_mgpu_step(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, uint64_t pos_rows, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const float inv = 1.0f / (float)hc;
  const size_t h_bytes = (size_t)n * hc * D * F;
  bool ok = true;

  for (uint32_t d = 1; ok && d < f->n_stages; d++)
  {
    Q4xForward *prev = f->stages[d - 1u];
    Q4xForward *cur = f->stages[d];
    ok = hipMemcpyAsync(f->h_bounce_h, prev->b.h, h_bytes, hipMemcpyDeviceToHost, prev->s0) == hipSuccess &&
         (d == 1u || bounce_stage_taps_d2h(f, prev, n)) &&
         gpu_stream_wait(prev->wait_ev, prev->s0, n <= Q4X_SIDE_STEP);
    if (prev->ex.mem && ok)
      membrane_end(prev->ex.mem);
    if (!ok)
      break;
    if (hipSetDevice(cur->device_id) != hipSuccess)
    {
      ok = osmos_fail(err, "q4x: hipSetDevice(%d) failed", cur->device_id);
      break;
    }
    if (pos_rows > 0 &&
        hipMemcpyAsync(cur->b.mpos, f->b.pin_mpos, pos_rows * MROPE_AXES * 4, hipMemcpyHostToDevice, cur->s0) !=
            hipSuccess)
    {
      ok = false;
      break;
    }
    Q4xRun sr[Q4X_MAX_RUNS];
    for (uint32_t i = 0; i < runs; i++)
    {
      const Q4xSeq *s0 = r[i].s;
      Q4xSeq *sd = s0->stage_seq[d];
      sd->pos = s0->pos, sd->cur = s0->cur, sd->back = s0->back;
      if (s0->kv.n_pages < sd->kv_synced)
        sd->kv_synced = 0;
      if (s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
      {
        const uint32_t from = sd->kv_synced;
        const uint32_t cnt = s0->kv.n_pages - from;
        if (hipMemcpyAsync(sd->kv.d_pages + from, s0->kv.h_pages + from, (size_t)cnt * sizeof(int32_t),
                           hipMemcpyHostToDevice, cur->s0) != hipSuccess)
        {
          ok = false;
          break;
        }
        sd->kv_synced = s0->kv.n_pages;
      }
      const int32_t *mpos = (pos_rows > 0 && r[i].mpos) ? cur->b.mpos + (r[i].mpos - f->b.mpos) : NULL;
      sr[i] = (Q4xRun){sd, r[i].t0, r[i].n, mpos};
    }
    ok = ok && hipMemcpyAsync(cur->b.h, f->h_bounce_h, h_bytes, hipMemcpyHostToDevice, cur->s0) == hipSuccess;
    cur->step_q8 = f->step_q8;
    cur->reading = f->reading;
    cur->probe = f->probe;
    cur->probe_arg = f->probe_arg;
    bool graphed = false;
    if (ok)
      ok = q4x_graph_stage(cur, sr, runs, n, cur->layer_lo, cur->layer_hi, false, false, &graphed, err);
    if (ok && !graphed)
    {
      bool pending = false;
      for (int l = cur->layer_lo; ok && l < cur->layer_hi; l++)
      {
        const RecurVisit stock = {.layer = (int16_t)l, .slot = (int16_t)l, .core_step = -1};
        ok = q4x_layer_run(cur, sr, runs, &stock, n, &pending, err);
        if (ok)
          q4x_seen(cur, "l_last", l, cur->b.h, (uint64_t)n * hc * D);
      }
      if (ok && pending)
        ok = q4x_inj_wait(cur) && q4x_hc_combine(cur->b.h, cur->b.out, cur->b.inj, n, hc, D, inv, cur->s0);
    }
  }

  if (ok)
  {
    Q4xForward *last = f->stages[f->n_stages - 1u];
    ok = hipMemcpyAsync(f->h_bounce_h, last->b.h, h_bytes, hipMemcpyDeviceToHost, last->s0) == hipSuccess &&
         bounce_stage_taps_d2h(f, last, n) &&
         gpu_stream_wait(last->wait_ev, last->s0, n <= Q4X_SIDE_STEP);
    if (last->ex.mem && ok)
      membrane_end(last->ex.mem);
    if (ok)
      for (uint32_t d = 1; d < f->n_stages; d++)
      {
        Q4xForward *st = f->stages[d];
        if (st && st->b.pin_overflow && *st->b.pin_overflow)
        {
          *f->b.pin_overflow |= *st->b.pin_overflow;
          (void)hipSetDevice(st->device_id);
          char rerr[OSMOS_ERR] = "";
          overflow_reset(&st->ovf, rerr);
        }
      }
  }
  if (!ok)
  {
    for (uint32_t d = 1; d < f->n_stages; d++)
    {
      Q4xForward *st = f->stages[d];
      if (!st)
        continue;
      (void)hipSetDevice(st->device_id);
      (void)hipDeviceSynchronize();
      st->inj_side = false;
      st->moe_side = false;
      st->st = st->s0;
      if (st->ex.mem)
        membrane_end(st->ex.mem);
    }
  }
  (void)hipSetDevice(f->device_id);
  if (ok)
  {
    ok = hipMemcpyAsync(f->b.h, f->h_bounce_h, h_bytes, hipMemcpyHostToDevice, f->s0) == hipSuccess;
    if (ok && f->n_taps > 0 && f->b.taps)
    {
      const uint64_t T = (uint64_t)f->n_taps * D;
      const int off = f->tap_feature == Q4X_DF_FEATURE_HC_MIXED ? 1 : 0;
      for (uint32_t k = 0; ok && k < f->n_taps; k++)
      {
        const int l = f->tap_layer[k] + off;
        if (l >= f->layer_hi)
          ok = hipMemcpy2DAsync(f->b.taps + (uint64_t)k * D, T * F,
                                f->h_bounce_taps + (uint64_t)k * f->max_tokens * D, D * F, D * F, n,
                                hipMemcpyHostToDevice, f->s0) == hipSuccess;
      }
    }
  }
  return ok;
}

static uint32_t slice_chunk_runs(const Q4xRun *r, uint32_t runs, uint32_t k0, uint32_t m, uint32_t stage_d,
                                 const int32_t *base_mpos, const int32_t *dst_mpos, Q4xSeq *seq_buf, Q4xRun *sr)
{
  uint32_t sn = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    const uint32_t a = r[i].t0 > k0 ? r[i].t0 : k0;
    const uint32_t e = r[i].t0 + r[i].n < k0 + m ? r[i].t0 + r[i].n : k0 + m;
    if (a >= e)
      continue;
    const uint32_t o = a - r[i].t0;
    const Q4xSeq *src = stage_d ? r[i].s->stage_seq[stage_d] : r[i].s;
    seq_buf[sn] = *src;
    seq_buf[sn].pos = r[i].s->pos + (int32_t)o;
    seq_buf[sn].cur = (r[i].s->cur + o) % Q4X_SLOTS;
    seq_buf[sn].back = r[i].s->back;
    const int32_t *mp =
        (r[i].mpos && dst_mpos) ? dst_mpos + (r[i].mpos - base_mpos) + (uint64_t)o * MROPE_AXES : NULL;
    sr[sn] = (Q4xRun){&seq_buf[sn], a - k0, e - a, mp};
    sn++;
  }
  return sn;
}

static bool pipe_stage0_chunk(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t off_c, uint32_t len_c,
                              hipEvent_t ev, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const uint64_t hd = (uint64_t)hc * D;
  const float inv = 1.0f / (float)hc;
  Q4xSeq sb[Q4X_MAX_RUNS];
  Q4xRun sr[Q4X_MAX_RUNS];
  Q4xBuf saved;
  const uint32_t sn = slice_chunk_runs(r, runs, off_c, len_c, 0u, f->b.mpos, f->b.mpos, sb, sr);
  q4x_sub_rows_begin(f, off_c, &saved);
  if (f->b.taps)
    f->b.taps += (uint64_t)off_c * (uint64_t)f->n_taps * D;
  bool pending = false;
  bool ok = true;
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
  {
    const RecurVisit stock = {.layer = (int16_t)l, .slot = (int16_t)l, .core_step = -1};
    ok = q4x_layer_run(f, sr, sn, &stock, len_c, &pending, err);
  }
  if (ok && pending)
    ok = q4x_inj_wait(f) && q4x_hc_combine(f->b.h, f->b.out, f->b.inj, len_c, hc, D, inv, f->s0);
  if (ok)
    ok = hipMemcpyAsync(f->h_bounce_h + (uint64_t)off_c * hd, f->b.h, (size_t)len_c * hd * F,
                        hipMemcpyDeviceToHost, f->s0) == hipSuccess &&
         hipEventRecord(ev, f->s0) == hipSuccess;
  q4x_sub_end(f, &saved);
  return ok;
}

static bool pipe_stage1_chunk(Q4xForward *f, Q4xForward *st1, const Q4xRun *r, uint32_t runs, uint32_t off_c,
                              uint32_t len_c, hipEvent_t ev, char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const uint64_t hd = (uint64_t)hc * D;
  const float inv = 1.0f / (float)hc;
  Q4xSeq sb[Q4X_MAX_RUNS];
  Q4xRun sr[Q4X_MAX_RUNS];
  const uint32_t sn = slice_chunk_runs(r, runs, off_c, len_c, 1u, f->b.mpos, st1->b.mpos, sb, sr);
  bool ok = hipMemcpyAsync(st1->b.h, f->h_bounce_h + (uint64_t)off_c * hd, (size_t)len_c * hd * F,
                           hipMemcpyHostToDevice, st1->s0) == hipSuccess;
  bool pending = false;
  for (int l = st1->layer_lo; ok && l < st1->layer_hi; l++)
  {
    const RecurVisit stock = {.layer = (int16_t)l, .slot = (int16_t)l, .core_step = -1};
    ok = q4x_layer_run(st1, sr, sn, &stock, len_c, &pending, err);
  }
  if (ok && pending)
    ok = q4x_inj_wait(st1) && q4x_hc_combine(st1->b.h, st1->b.out, st1->b.inj, len_c, hc, D, inv, st1->s0);
  if (ok)
    ok = hipMemcpyAsync(f->h_bounce_h + (uint64_t)off_c * hd, st1->b.h, (size_t)len_c * hd * F,
                        hipMemcpyDeviceToHost, st1->s0) == hipSuccess &&
         bounce_stage_taps_d2h_at(f, st1, off_c, len_c) && hipEventRecord(ev, st1->s0) == hipSuccess;
  return ok;
}

/* 2-GPU causal micro-batch pipelined prefill: splits n >= Q4X_PIPE_MIN_TOK into K=2..4 causal chunks so GPU 0 executes
   chunk c+1 while GPU 1 executes chunk c concurrently. Each chunk owns its disjoint slice [off_c, off_c+len_c) of
   h_bounce_h (and h_bounce_taps), requiring zero extra pinned RAM and preserving strict 0-ULP split invariance. */
bool q4x_mgpu_step_piped(Q4xForward *f, const Q4xRun *r, uint32_t runs, uint32_t n, uint64_t pos_rows,
                         char err[OSMOS_ERR])
{
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t hc = (uint32_t)g->hc, D = (uint32_t)g->n_embd;
  const uint64_t hd = (uint64_t)hc * D;
  Q4xForward *st1 = f->stages[1];

  const uint32_t want_k = n >= 1536u ? Q4X_PIPE_MAX_CHUNKS : 2u;
  uint32_t off[Q4X_PIPE_MAX_CHUNKS], len[Q4X_PIPE_MAX_CHUNKS];
  uint32_t n_chunks = 0, cur = 0;
  const uint32_t base = ((n / want_k + MM_TILE - 1u) / MM_TILE) * MM_TILE;
  const uint32_t step = base ? base : n;
  while (cur < n && n_chunks < Q4X_PIPE_MAX_CHUNKS)
  {
    const uint32_t rem = n - cur;
    const uint32_t m = (n_chunks + 1u == Q4X_PIPE_MAX_CHUNKS || rem <= step) ? rem : step;
    off[n_chunks] = cur, len[n_chunks] = m;
    cur += m, n_chunks++;
  }

  /* Sync stage 1 KV page tables & vision rotary tables once before pipelined chunks begin */
  bool ok = hipSetDevice(st1->device_id) == hipSuccess;
  if (!ok)
    return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: hipSetDevice(%d) failed", st1->device_id);
  if (pos_rows > 0 &&
      hipMemcpyAsync(st1->b.mpos, f->b.pin_mpos, pos_rows * MROPE_AXES * 4, hipMemcpyHostToDevice, st1->s0) !=
          hipSuccess)
    ok = false;
  for (uint32_t i = 0; ok && i < runs; i++)
  {
    const Q4xSeq *s0 = r[i].s;
    Q4xSeq *sd = s0->stage_seq[1];
    sd->pos = s0->pos, sd->cur = s0->cur, sd->back = s0->back;
    if (s0->kv.n_pages < sd->kv_synced)
      sd->kv_synced = 0;
    if (s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
    {
      const uint32_t from = sd->kv_synced, cnt = s0->kv.n_pages - from;
      if (hipMemcpyAsync(sd->kv.d_pages + from, s0->kv.h_pages + from, (size_t)cnt * sizeof(int32_t),
                         hipMemcpyHostToDevice, st1->s0) != hipSuccess)
        ok = false;
      else
        sd->kv_synced = s0->kv.n_pages;
    }
  }
  st1->step_q8 = f->step_q8, st1->reading = f->reading, st1->probe = f->probe, st1->probe_arg = f->probe_arg;

  /* Prime GPU 0 with chunks 0 and 1 back-to-back so GPU 0 transitions to chunk 1 with zero bubble as GPU 1 starts 0 */
  if (ok)
    ok = hipSetDevice(f->device_id) == hipSuccess &&
         pipe_stage0_chunk(f, r, runs, off[0], len[0], f->pipe_ev[0], err);
  if (ok && n_chunks > 1u)
    ok = pipe_stage0_chunk(f, r, runs, off[1], len[1], f->pipe_ev[1], err);

  for (uint32_t c = 0; ok && c < n_chunks; c++)
  {
    ok = hipSetDevice(f->device_id) == hipSuccess && gpu_event_wait(f->pipe_ev[c], false) &&
         hipSetDevice(st1->device_id) == hipSuccess &&
         pipe_stage1_chunk(f, st1, r, runs, off[c], len[c], st1->pipe_ev[c], err);
    if (ok && c + 2u < n_chunks)
      ok = hipSetDevice(f->device_id) == hipSuccess &&
           pipe_stage0_chunk(f, r, runs, off[c + 2u], len[c + 2u], f->pipe_ev[c + 2u], err);
  }
  if (ok)
    ok = hipSetDevice(st1->device_id) == hipSuccess && gpu_event_wait(st1->pipe_ev[n_chunks - 1u], false);
  if (ok && st1->b.pin_overflow && *st1->b.pin_overflow)
  {
    *f->b.pin_overflow |= *st1->b.pin_overflow;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&st1->ovf, rerr);
  }
  if (!ok)
  {
    (void)hipSetDevice(st1->device_id);
    (void)hipDeviceSynchronize();
    st1->inj_side = false, st1->moe_side = false, st1->st = st1->s0;
    if (st1->ex.mem)
      membrane_end(st1->ex.mem);
  }
  (void)hipSetDevice(f->device_id);
  if (ok)
  {
    ok = hipMemcpyAsync(f->b.h, f->h_bounce_h, (size_t)n * hd * F, hipMemcpyHostToDevice, f->s0) == hipSuccess;
    if (ok && f->n_taps > 0 && f->b.taps)
    {
      const uint64_t T = (uint64_t)f->n_taps * D;
      const int toff = f->tap_feature == Q4X_DF_FEATURE_HC_MIXED ? 1 : 0;
      for (uint32_t k = 0; ok && k < f->n_taps; k++)
      {
        const int l = f->tap_layer[k] + toff;
        if (l >= f->layer_hi)
          ok = hipMemcpy2DAsync(f->b.taps + (uint64_t)k * D, T * F,
                                f->h_bounce_taps + (uint64_t)k * f->max_tokens * D, D * F, D * F, n,
                                hipMemcpyHostToDevice, f->s0) == hipSuccess;
      }
    }
  }
  return ok;
}
