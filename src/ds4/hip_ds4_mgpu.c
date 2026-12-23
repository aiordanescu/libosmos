/* DeepSeek-V4.1 multi-GPU topology-aware pipeline layer split (ds4_impl.h) */
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_impl.h"
#include "osmos/ds4/drafter.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/dense_quant.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

#define TENSORS_A_LAYER (sizeof(LayerWeights) / sizeof(const GgufTensor *))
#define DS4_MGPU_STAGE_SCR (2560ull << 20) /* per-stage activation & routing scratch estimate */
#define DS4_MGPU_BOUNCE_MAX 256u           /* max rows transferred per host bounce chunk */

static uint64_t ds4_plan_tensor_bytes(const GgufTensor *t, OsmosDenseQuant dq_mode, bool int4, bool dq_elig)
{
  if (!t)
    return 0;
  if (int4 && t->n_dims == 2 && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
      w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  if (dq_elig && dq_mode != OSMOS_DQ_NONE && t->n_dims == 2)
    return gpu_tensor_bytes_dq(t, osmos_dq_target_type(dq_mode, t->type, t->dims[1], t->dims[0]));
  return t->bytes;
}

static uint64_t layer_total_bytes(const Weights *w, int l, uint32_t kv_pages, OsmosDenseQuant dq_mode, bool int4)
{
  const Geometry *g = &w->geo;
  const LayerWeights *L = &w->layer[l];
  const GgufTensor *const *t = (const GgufTensor *const *)L;
  const int sh_from = (g->n_layers * 2) / 3;
  uint64_t b = 0;
  for (size_t i = 0; i < TENSORS_A_LAYER; i++)
    if (t[i] && t[i] != L->eg_embd && t[i] != L->eg_q && t[i] != L->eg_k && t[i] != L->eg_gate)
    {
      const bool w4_elig = t[i] == L->q_a || t[i] == L->q_b || t[i] == L->sh_gate || t[i] == L->sh_up ||
                           t[i] == L->sh_down;
      const bool dq_elig = t[i] == L->q_a || t[i] == L->q_b || t[i] == L->out_b ||
                           (l >= sh_from && (t[i] == L->sh_gate || t[i] == L->sh_up || t[i] == L->sh_down));
      b += ds4_plan_tensor_bytes(t[i], dq_mode, int4 && w4_elig, dq_elig);
    }
  if (g->kv_source[l] && g->compress[l])
  {
    const uint64_t rows = (uint64_t)kv_pages * (KV_PAGE_TOKENS / (uint32_t)g->compress[l]);
    b += rows * kv_row_bytes(KV_FP4_E4M3, (uint32_t)g->head_dim);
    if (g->ix_source[l])
      b += rows * kv_row_bytes(KV_FP4_POW2, (uint32_t)g->ix_head_dim);
  }
  return b;
}

/* Split point s in (0, n_layers) is valid iff no layer >= s depends on KV, IX, or candidate state produced < s. */
static bool valid_split(const Geometry *g, int n_layers, int s)
{
  if (s <= 0 || s >= n_layers)
    return false;
  bool seen_ix = false;
  for (int l = s; l < n_layers; l++)
  {
    if (g->ix_source[l])
      seen_ix = true;
    if (g->compress[l] > 0)
    {
      if (g->kv_from[l] < s)
        return false;
      if (!seen_ix)
        return false;
    }
  }
  if (g->cand_source >= 0 && g->cand_source < s)
  {
    for (int l = s; l < n_layers; l++)
      if (g->ix_source[l])
        return false;
  }
  return true;
}

bool ds4_mgpu_plan(const Weights *w, int n_layers, const ForwardOptions *o, uint32_t kv_pages,
                   uint32_t layer_lo[OSMOS_MAX_GPUS], uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const Geometry *g = &w->geo;
  const uint32_t ng = o->n_devices;
  if (ng < 2u || ng > OSMOS_MAX_GPUS)
    return osmos_fail(err, "ds4: invalid multi-GPU count %u", ng);
  if (n_layers < (int)ng)
    return osmos_fail(err, "ds4: model has %d layers, fewer than %u requested GPUs", n_layers, ng);

  /* Collect valid KV/IX boundary cut points including endpoints 0 and n_layers. */
  int pts[WEIGHTS_MAX_LAYERS + 2];
  int n_pts = 0;
  pts[n_pts++] = 0;
  for (int s = 1; s < n_layers; s++)
    if (valid_split(g, n_layers, s))
      pts[n_pts++] = s;
  pts[n_pts++] = n_layers;
  if (n_pts - 1 < (int)ng)
    return osmos_fail(err, "ds4: model has only %d valid KV/IX pipeline segments for %u requested GPUs", n_pts - 1, ng);

  uint64_t prefix[WEIGHTS_MAX_LAYERS + 1];
  prefix[0] = 0;
  for (int l = 0; l < n_layers; l++)
    prefix[l + 1] = prefix[l] + layer_total_bytes(w, l, kv_pages, o->dense_quant, o->int4);

  const uint64_t top_b = (w->embed ? w->embed->bytes : 0) +
                         ds4_plan_tensor_bytes(w->output, o->dense_quant, false, w->output != w->embed) +
                         (w->output_norm ? w->output_norm->bytes : 0);
  const uint64_t draft_est = o->drafter ? DRAFTER_VRAM_EST : 0;
  const uint64_t stage_scr = DS4_MGPU_STAGE_SCR + FIT_HEADROOM;

  double cap[OSMOS_MAX_GPUS];
  for (uint32_t d = 0; d < ng; d++)
  {
    GpuDeviceInfo info;
    if (!gpu_device_info(o->devices[d], &info))
      return osmos_fail(err, "ds4: GPU device %d not available", o->devices[d]);
    uint64_t fixed = stage_scr + (d == 0u ? top_b + draft_est : 0u);
    if (fixed >= info.free_bytes)
      fixed = info.free_bytes / 4u;
    const uint64_t avail = info.free_bytes > fixed ? info.free_bytes - fixed : 1ull;
    const double bw = info.bw_gbps > 0.0 ? info.bw_gbps : 1.0;
    cap[d] = (double)avail * bw;
  }

  /* DP over valid boundary points minimizing peak VRAM-pressure ratio max_d (stage_bytes[d] / cap[d]). */
  double dp[OSMOS_MAX_GPUS + 1][WEIGHTS_MAX_LAYERS + 2];
  int prev_pt[OSMOS_MAX_GPUS + 1][WEIGHTS_MAX_LAYERS + 2];
  const double inf = 1e300;
  for (uint32_t d = 0; d <= ng; d++)
    for (int i = 0; i < n_pts; i++)
      dp[d][i] = inf, prev_pt[d][i] = -1;
  dp[0][0] = 0.0;
  for (uint32_t d = 1; d <= ng; d++)
    for (int i = (int)d; i < n_pts; i++)
      for (int j = (int)d - 1; j < i; j++)
      {
        if (dp[d - 1][j] >= inf)
          continue;
        const uint64_t seg = prefix[pts[i]] - prefix[pts[j]];
        const double ratio = (double)seg / cap[d - 1];
        const double cost = ratio > dp[d - 1][j] ? ratio : dp[d - 1][j];
        if (cost < dp[d][i])
          dp[d][i] = cost, prev_pt[d][i] = j;
      }
  if (prev_pt[ng][n_pts - 1] < 0)
    return osmos_fail(err, "ds4: could not partition %d layers across %u GPUs", n_layers, ng);

  int cur = n_pts - 1;
  for (int d = (int)ng - 1; d >= 0; d--)
  {
    const int p = prev_pt[d + 1][cur];
    layer_lo[d] = (uint32_t)pts[p];
    layer_hi[d] = (uint32_t)pts[cur];
    cur = p;
  }
  return true;
}

static uint32_t engram_layers_in_range(const Weights *w, int lo, int hi)
{
  uint32_t n = 0;
  for (int l = lo; l < hi; l++)
    n += w->geo.engram[l] != 0;
  return n;
}

static uint32_t stage_tap_count(const Forward *s)
{
  uint32_t n = 0;
  for (int l = s->layer_lo; l < s->layer_hi; l++)
    n += s->tapped[l] ? 1u : 0u;
  return n;
}

bool ds4_mgpu_create_stages(Forward *f, const ForwardOptions *o, uint32_t kv_tokens,
                            const uint32_t layer_lo[OSMOS_MAX_GPUS], const uint32_t layer_hi[OSMOS_MAX_GPUS],
                            char err[OSMOS_ERR])
{
  const Geometry *g = f->g;
  const uint64_t hc = (uint64_t)g->hc, D = (uint64_t)g->n_embd, F = sizeof(float);
  f->bounce_rows = f->step < DS4_MGPU_BOUNCE_MAX ? f->step : DS4_MGPU_BOUNCE_MAX;
  if (!gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_h, (uint64_t)f->bounce_rows * hc * D * F) ||
      !gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_fpre, (uint64_t)f->bounce_rows * hc * F) ||
      (f->n_tap > 0 &&
       !gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_taps,
                               (uint64_t)f->bounce_rows * (uint64_t)f->n_tap * D * F)))
    return gpu_fail_alloc(f->ledger, err, "ds4: pinned host memory refused (multi-GPU bounce buffers)");
  for (int i = 0; i < 2; i++)
    if (hipEventCreateWithFlags(&f->bounce_ev[i], hipEventDisableTiming) != hipSuccess)
      return osmos_fail(err, "ds4: GPU %d bounce event creation failed", f->device_id);

  f->stages[0] = f;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    if (hipSetDevice(o->devices[d]) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "ds4: hipSetDevice(%d) failed", o->devices[d]);
    Forward *s = calloc(1, sizeof *s);
    if (!s)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (multi-GPU stage)");
    f->stages[d] = s;
    s->root = f;
    s->device_id = o->devices[d];
    s->layer_lo = (int)layer_lo[d];
    s->layer_hi = (int)layer_hi[d];
    s->is_primary = false;
    s->is_last = (d + 1u == f->n_stages);
    s->n_stages = 1u;
    s->stages[0] = s;
    if (!(s->stage_ledger = ledger_create(f->ram_kept, err)))
      return (void)hipSetDevice(f->device_id), false;
    ledger_share_ram(s->stage_ledger, f->ledger);
    s->ledger = s->stage_ledger;
    s->bufs.ledger = s->stage_ledger;
    s->w = f->w, s->g = f->g;
    s->n_layers = f->n_layers, s->n_visits = f->n_visits, s->n_rings = f->n_rings;
    s->max_ctx = f->max_ctx, s->max_tokens = f->max_tokens;
    s->n_subs = f->n_subs, s->step = f->step, s->slots = f->slots;
    s->dec = f->dec, s->reach = f->reach;
    s->score_stride = f->score_stride, s->score_rows = f->score_rows;
    s->cand_words = f->cand_words, s->sel_chunk_bytes = f->sel_chunk_bytes;
    s->ckv_f_rows = f->ckv_f_rows;
    s->no_guess = f->no_guess, s->ahead_limit = f->ahead_limit, s->logit_rows = 0u;
    s->ram_kept = f->ram_kept;
    s->no_int8 = f->no_int8, s->int4 = f->int4, s->int4_dense = f->int4_dense;
    s->dq_mode = f->dq_mode, s->dq_calib = o->calib, s->has_calib = f->has_calib, s->calib_id = f->calib_id;
    s->draft_depth = f->draft_depth;
    s->lane = f->lane, s->lane_threads = f->lane_threads, s->use_q8 = f->use_q8;
    s->pf.on = f->pf.on;
    s->eg_fd = -1;
    s->eg_layers = engram_layers_in_range(f->w, s->layer_lo, s->layer_hi);
    s->eg_hash_layers = f->eg_hash_layers;
    memcpy(s->fds, f->fds, sizeof s->fds);
    memcpy(s->dfds, f->dfds, sizeof s->dfds);
    s->n_tap = f->n_tap;
    memcpy(s->tapped, f->tapped, sizeof s->tapped);
    memcpy(s->tap_of, f->tap_of, sizeof s->tap_of);
    s->units = f->units; /* borrowed from root */
    s->picks = f->picks; /* borrowed from root */
    s->n_expert_units = f->n_expert_units;
    s->keep = f->keep;
    s->live = f->live; /* borrowed from root */
    s->clist_sub = -1;

    const bool ok = fwd_gates(s, f->w, err) && fwd_dense(s, err) && fwd_oa_tables(s, err) &&
                    fwd_stage_init_bufs(s, false, kv_tokens, err) && fwd_lane_make_stage(s, err) &&
                    (hipEventCreateWithFlags(&s->bounce_ev[0], hipEventDisableTiming) == hipSuccess &&
                     hipEventCreateWithFlags(&s->bounce_ev[1], hipEventDisableTiming) == hipSuccess
                         ? true
                         : osmos_fail(err, "ds4: GPU %d bounce event creation failed", s->device_id));
    if (!ok)
      return (void)hipSetDevice(f->device_id), false;
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void ds4_mgpu_destroy_stages(Forward *f)
{
  if (!f || f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Forward *s = f->stages[d];
    if (!s)
      continue;
    (void)hipSetDevice(s->device_id);
    fwd_stage_destroy_body(s);
    ledger_destroy(s->stage_ledger);
    free(s);
    f->stages[d] = NULL;
  }
  (void)hipSetDevice(f->device_id);
}

bool ds4_mgpu_drain_all(const Forward *f)
{
  if (!f)
    return true;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  MgpuStageStream st[OSMOS_MAX_GPUS];
  uint32_t n = 0;
  for (uint32_t d = 0; d < ns && d < OSMOS_MAX_GPUS; d++)
  {
    const Forward *s = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (s)
      st[n++] = (MgpuStageStream){s->device_id, NULL, s->s2};
  }
  bool ok = mgpu_drain_all(st, n);
  for (uint32_t d = 0; d < ns && d < OSMOS_MAX_GPUS; d++)
  {
    const Forward *s = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (!s || !s->stage_ring.copy_st)
      continue;
    if ((ns > 1u && hipSetDevice(s->device_id) != hipSuccess) || !gpu_stream_drain(s->stage_ring.copy_st))
      ok = false;
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
  return ok;
}

const Forward *ds4_mgpu_stage_for_layer(const Forward *f, int l, uint32_t *idx_out)
{
  if (!f || f->n_stages <= 1u)
  {
    if (idx_out)
      *idx_out = 0u;
    return f;
  }
  for (uint32_t d = 0; d < f->n_stages; d++)
  {
    const Forward *s = f->stages[d];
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

bool ds4_mgpu_seq_create(Forward *f, Seq *s, char err[OSMOS_ERR])
{
  s->root_seq = s;
  s->stage_seq[0] = s;
  if (f->n_stages <= 1u)
    return true;
  const Geometry *g = f->g;
  const uint64_t F = sizeof(float), hd = (uint64_t)g->head_dim;
  const uint32_t max_pg = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Forward *st = f->stages[d];
    if (hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
    Seq *sd = calloc(1, sizeof *sd);
    if (!sd)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (stage sequence)");
    sd->f = st, sd->root_seq = s, sd->bufs.ledger = st->ledger;
    s->stage_seq[d] = sd;
    bool ok = fwd_alloc(&sd->bufs, &sd->kv.d_pages, (uint64_t)(max_pg ? max_pg : 1u) * sizeof(int32_t));
    for (int l = st->layer_lo; ok && l < st->layer_hi; l++)
    {
      ok = fwd_alloc(&sd->bufs, &sd->ring[l], st->slots * kv_row_bytes(KV_FP8, (uint32_t)hd));
      if (ok && g->kv_source[l] && g->compress[l] >= 2)
      {
        const uint64_t pend = FWD_PEND_ROWS(st->step, g->compress[l]);
        ok = fwd_alloc(&sd->bufs, &sd->pend_kvc[l], pend * hd * F) &&
             fwd_alloc(&sd->bufs, &sd->pend_sc[l], pend * hd * F);
      }
    }
    if (!ok)
      return (void)hipSetDevice(f->device_id),
             gpu_fail_alloc(st->ledger, err, "ds4: GPU memory refused (multi-GPU sequence state)");
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void ds4_mgpu_seq_destroy(Seq *s)
{
  if (!s || !s->f || s->f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
  {
    Seq *sd = s->stage_seq[d];
    if (!sd)
      continue;
    (void)hipSetDevice(sd->f->device_id);
    (void)gpu_stream_drain(NULL);
    gpu_bufs_free(&sd->bufs);
    free(sd);
    s->stage_seq[d] = NULL;
  }
  (void)hipSetDevice(s->f->device_id);
}

/* Double-buffered async cross-GPU copy through pinned host bounce: splits `chunk_rows` in half when multi-chunk
   so src_dev D2H of chunk c+1 overlaps dst_dev H2D of chunk c with zero extra pinned host RAM. */
static bool bounce_copy_2gpu(Forward *src_st, const void *src, Forward *dst_st, void *dst, void *bounce,
                             uint64_t total_rows, uint64_t row_bytes, uint32_t chunk_rows)
{
  if (!total_rows)
    return true;
  if (total_rows <= chunk_rows || chunk_rows < 2u || !src_st->bounce_ev[0] || !dst_st->bounce_ev[0])
  {
    for (uint64_t off = 0; off < total_rows; off += chunk_rows)
    {
      const uint64_t cnt = total_rows - off < chunk_rows ? total_rows - off : chunk_rows;
      const size_t bytes = (size_t)(cnt * row_bytes);
      if (hipSetDevice(src_st->device_id) != hipSuccess ||
          hipMemcpyAsync(bounce, (const uint8_t *)src + off * row_bytes, bytes, hipMemcpyDeviceToHost, NULL) !=
              hipSuccess ||
          hipEventRecord(src_st->bounce_ev[0], NULL) != hipSuccess ||
          !gpu_event_wait(src_st->bounce_ev[0], bytes <= (1u << 20)) ||
          hipSetDevice(dst_st->device_id) != hipSuccess ||
          hipMemcpyAsync((uint8_t *)dst + off * row_bytes, bounce, bytes, hipMemcpyHostToDevice, NULL) != hipSuccess ||
          hipEventRecord(dst_st->bounce_ev[0], NULL) != hipSuccess)
        return false;
      /* Wait on the last chunk too: the caller reuses `bounce` for the next sub-batch / buffer */
      if (!gpu_event_wait(dst_st->bounce_ev[0], bytes <= (1u << 20)))
        return false;
    }
    return true;
  }
  const uint32_t half = chunk_rows / 2u;
  uint8_t *slot_buf[2] = {(uint8_t *)bounce, (uint8_t *)bounce + (uint64_t)half * row_bytes};
  bool h2d_armed[2] = {false, false};
  uint64_t off = 0;
  uint32_t s = 0;
  while (off < total_rows)
  {
    const uint64_t cnt = total_rows - off < half ? total_rows - off : half;
    const size_t bytes = (size_t)(cnt * row_bytes);
    if (h2d_armed[s] && (hipSetDevice(dst_st->device_id) != hipSuccess || !gpu_event_wait(dst_st->bounce_ev[s], false)))
      return false;
    if (hipSetDevice(src_st->device_id) != hipSuccess ||
        hipMemcpyAsync(slot_buf[s], (const uint8_t *)src + off * row_bytes, bytes, hipMemcpyDeviceToHost, NULL) !=
            hipSuccess ||
        hipEventRecord(src_st->bounce_ev[s], NULL) != hipSuccess || !gpu_event_wait(src_st->bounce_ev[s], false) ||
        hipSetDevice(dst_st->device_id) != hipSuccess ||
        hipMemcpyAsync((uint8_t *)dst + off * row_bytes, slot_buf[s], bytes, hipMemcpyHostToDevice, NULL) !=
            hipSuccess ||
        hipEventRecord(dst_st->bounce_ev[s], NULL) != hipSuccess)
      return false;
    h2d_armed[s] = true;
    off += cnt;
    s ^= 1u;
  }
  /* Wait for the last H2D(s) before caller reuses `bounce` for the next sub-batch / buffer */
  for (uint32_t i = 0; i < 2; i++)
    if (h2d_armed[i] && (hipSetDevice(dst_st->device_id) != hipSuccess || !gpu_event_wait(dst_st->bounce_ev[i], false)))
      return false;
  return true;
}

static bool sync_stage_seq_pages(Forward *cur, uint32_t cur_d, char err[OSMOS_ERR])
{
  for (uint32_t k = 0; k < cur->n_sub; k++)
  {
    const Sub *cs = &cur->sub[k];
    for (uint32_t j = 0; j < cs->n; j++)
    {
      Seq *sd = cs->bs[j];
      const Seq *s0 = sd->root_seq;
      if (s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
      {
        const uint32_t from = s0->kv.n_pages > sd->kv_synced ? sd->kv_synced : 0u;
        const uint32_t cnt = s0->kv.n_pages - from;
        if (hipMemcpyAsync(sd->kv.d_pages + from, s0->kv.h_pages + from, (size_t)cnt * sizeof(int32_t),
                           hipMemcpyHostToDevice, NULL) != hipSuccess)
          return osmos_fail(err, "ds4: GPU %d page table sync failed", cur->device_id);
        sd->kv_synced = s0->kv.n_pages;
      }
    }
  }
  (void)cur_d;
  return true;
}

bool ds4_mgpu_handoff_to(Forward *root, uint32_t prev_d, uint32_t cur_d, char err[OSMOS_ERR])
{
  Forward *prev = root->stages[prev_d], *cur = root->stages[cur_d];
  const Geometry *g = root->g;
  const uint64_t hc = (uint64_t)g->hc, D = (uint64_t)g->n_embd, F = sizeof(float);
  const uint64_t h_row_b = hc * D * F, fpre_row_b = hc * F;

  const bool fast = prev->n_sub == 1u && prev->sub[0].n > 0u && prev->sub[0].n <= root->bounce_rows;
  if (fast)
  {
    const Sub *ps = &prev->sub[0];
    if (hipMemcpyAsync(root->h_bounce_h, ps->h, (size_t)ps->n * h_row_b, hipMemcpyDeviceToHost, NULL) != hipSuccess ||
        hipMemcpyAsync(root->h_bounce_fpre, ps->f_pre, (size_t)ps->n * fpre_row_b, hipMemcpyDeviceToHost, NULL) !=
            hipSuccess ||
        !fwd_settle(prev))
      return osmos_fail(err, "ds4: GPU %d handoff D2H failed", prev->device_id);
  }
  else
  {
    if (!fwd_settle(prev))
      return osmos_fail(err, "ds4: GPU %d settle failed before handoff", prev->device_id);
  }

  root->ovf_host[0] |= prev->ovf_host[0];
  root->ovf_host[1] |= prev->ovf_host[1];
  if (root->ovf_host[0] || root->ovf_host[1])
    return hipSetDevice(root->device_id) == hipSuccess;

  cur->n_sub = prev->n_sub;
  cur->step_n = prev->step_n;
  cur->reading = prev->reading;
  cur->lane = prev->lane;
  cur->use_q8 = prev->use_q8;
  cur->probe = prev->probe;
  cur->probe_arg = prev->probe_arg;
  cur->pf.kind = prev->pf.kind;
  cur->hcp_next = false;
  cur->ckv_f_seq = NULL, cur->ckv_f_src = -1, cur->ckv_f_valid = 0;
  cur->clist_sub = -1;
  cur->tap_n = 0;

  for (uint32_t k = 0; k < prev->n_sub; k++)
  {
    const Sub *ps = &prev->sub[k];
    Sub *cs = &cur->sub[k];
    cs->n = ps->n, cs->n_all = ps->n_all, cs->n_keep = ps->n_keep, cs->at = ps->at;
    cs->cand_on = false;
    cs->pos_h = cs->pin->pos;
    if (ps->n > 0)
    {
      memcpy(cs->pin->pos, ps->pos_h, ps->n * sizeof(int32_t));
      if (ps->n_keep > 0)
        memcpy(cs->row, ps->row, ps->n_keep * sizeof(int32_t));
      memcpy(cs->want, ps->want, ps->n * sizeof(bool));
      for (uint32_t j = 0; j < ps->n; j++)
      {
        Seq *s0 = ps->bs[j]->root_seq;
        Seq *sd = s0->stage_seq[cur_d];
        sd->dec_from = s0->dec_from;
        sd->prompt_end = s0->prompt_end;
        cs->bs[j] = sd;
      }
    }
  }

  if (fast)
  {
    if (hipSetDevice(cur->device_id) != hipSuccess)
      return osmos_fail(err, "ds4: hipSetDevice(%d) failed", cur->device_id);
    Sub *cs = &cur->sub[0];
    if (hipMemcpyAsync(cs->h, root->h_bounce_h, (size_t)cs->n * h_row_b, hipMemcpyHostToDevice, NULL) != hipSuccess ||
        hipMemcpyAsync(cs->f_pre, root->h_bounce_fpre, (size_t)cs->n * fpre_row_b, hipMemcpyHostToDevice, NULL) !=
            hipSuccess)
      return osmos_fail(err, "ds4: GPU %d handoff H2D failed", cur->device_id);
  }
  else
  {
    for (uint32_t k = 0; k < prev->n_sub; k++)
    {
      const Sub *ps = &prev->sub[k];
      Sub *cs = &cur->sub[k];
      if (!ps->n)
        continue;
      if (!bounce_copy_2gpu(prev, ps->h, cur, cs->h, root->h_bounce_h, ps->n, h_row_b, root->bounce_rows) ||
          !bounce_copy_2gpu(prev, ps->f_pre, cur, cs->f_pre, root->h_bounce_fpre, ps->n, fpre_row_b,
                            root->bounce_rows))
        return osmos_fail(err, "ds4: cross-GPU transfer %d -> %d failed", prev->device_id, cur->device_id);
    }
    if (hipSetDevice(cur->device_id) != hipSuccess)
      return osmos_fail(err, "ds4: hipSetDevice(%d) failed", cur->device_id);
  }

  if (!sync_stage_seq_pages(cur, cur_d, err))
    return false;
  for (uint32_t k = 0; k < cur->n_sub; k++)
  {
    Sub *cs = &cur->sub[k];
    if (!cs->n)
      continue;
    const bool send_oa = cs->oa_cnt_val != cs->n;
    if (send_oa)
    {
      for (int grp = 0; grp < g->o_groups; grp++)
        cs->pin->oa_cnt[grp] = (int32_t)cs->n;
      cs->oa_cnt_val = cs->n;
    }
    if (!fwd_put_async(cs->pos, cs->pin->pos, (uint64_t)cs->n * 4) ||
        (send_oa && !fwd_put_async(cs->oa_cnt, cs->pin->oa_cnt, (uint64_t)g->o_groups * 4)))
    {
      if (send_oa)
        cs->oa_cnt_val = 0;
      return osmos_fail(err, "ds4: GPU %d control upload failed", cur->device_id);
    }
  }
  return true;
}

static bool copy_stage_taps_back(Forward *root, Forward *st, char err[OSMOS_ERR])
{
  if (!root->taps || !st->taps || !st->tap_n)
    return true;
  const uint64_t D = (uint64_t)root->g->n_embd, F = sizeof(float);
  const uint32_t st_nt = stage_tap_count(st);
  const uint64_t row_b = (uint64_t)root->n_tap * D * F;
  if (st_nt == (uint32_t)root->n_tap)
  {
    if (!bounce_copy_2gpu(st, st->taps, root, root->taps, root->h_bounce_taps, st->tap_n, row_b, root->bounce_rows))
      return osmos_fail(err, "ds4: GPU %d drafter taps copy failed", st->device_id);
  }
  else
  {
    for (uint32_t off = 0; off < st->tap_n; off += root->bounce_rows)
    {
      const uint32_t cnt = st->tap_n - off < root->bounce_rows ? st->tap_n - off : root->bounce_rows;
      if (hipSetDevice(st->device_id) != hipSuccess ||
          hipMemcpy(root->h_bounce_taps, st->taps + (uint64_t)off * (uint64_t)root->n_tap * D,
                    (size_t)cnt * row_b, hipMemcpyDeviceToHost) != hipSuccess ||
          hipSetDevice(root->device_id) != hipSuccess)
        return osmos_fail(err, "ds4: GPU %d drafter taps D2H failed", st->device_id);
      for (int l = st->layer_lo; l < st->layer_hi; l++)
      {
        if (!st->tapped[l])
          continue;
        const int slot = st->tap_of[l];
        for (uint32_t i = 0; i < cnt; i++)
        {
          const float *src = root->h_bounce_taps + ((uint64_t)i * (uint64_t)root->n_tap + (uint64_t)slot) * D;
          float *dst = root->taps + ((uint64_t)(off + i) * (uint64_t)root->n_tap + (uint64_t)slot) * D;
          if (hipMemcpy(dst, src, (size_t)(D * F), hipMemcpyHostToDevice) != hipSuccess)
            return osmos_fail(err, "ds4: drafter tap slot H2D failed");
        }
      }
    }
  }
  root->tap_n = st->tap_n;
  memcpy(root->tap_pos, st->tap_pos, st->tap_n * sizeof *root->tap_pos);
  for (uint32_t i = 0; i < st->tap_n; i++)
    root->tap_bs[i] = st->tap_bs[i] ? st->tap_bs[i]->root_seq : NULL;
  return true;
}

bool ds4_mgpu_handoff_back(Forward *root, uint32_t last_d, char err[OSMOS_ERR])
{
  Forward *last = root->stages[last_d];
  const Geometry *g = root->g;
  const uint64_t hc = (uint64_t)g->hc, D = (uint64_t)g->n_embd, F = sizeof(float);
  const uint64_t h_row_b = hc * D * F, fpre_row_b = hc * F;
  uint32_t total_want = 0;
  for (uint32_t k = 0; k < last->n_sub; k++)
    for (uint32_t j = 0; j < last->sub[k].n; j++)
      total_want += last->sub[k].want[j];
  const uint32_t vocab_cap = (root->logit_rows && root->logit_rows < FWD_MAX_BATCH) ? root->logit_rows : FWD_MAX_BATCH;
  const bool compact_head = !root->probe && root->logit_rows && total_want <= vocab_cap;
  const uint32_t k0 = (root->probe || compact_head) ? 0u : last->n_sub - 1u;

  bool other_taps = false;
  for (uint32_t d = 1; d < last_d; d++)
    if (root->stages[d] && root->stages[d]->tap_n > 0)
      other_taps = true;
  const bool last_full_taps = root->taps && last->taps && last->tap_n > 0 &&
                              stage_tap_count(last) == (uint32_t)root->n_tap;
  const bool fast = last->n_sub == 1u && !root->probe && !other_taps && last->sub[0].n <= root->bounce_rows &&
                    (!last->tap_n || (last_full_taps && last->tap_n <= root->bounce_rows));

  if (fast)
  {
    const Sub *ls = &last->sub[0];
    bool ok = true;
    if (ls->n > 0)
      ok = hipMemcpyAsync(root->h_bounce_h, ls->h, (size_t)ls->n * h_row_b, hipMemcpyDeviceToHost, NULL) ==
               hipSuccess &&
           hipMemcpyAsync(root->h_bounce_fpre, ls->f_pre, (size_t)ls->n * fpre_row_b, hipMemcpyDeviceToHost, NULL) ==
               hipSuccess;
    if (ok && last_full_taps)
      ok = hipMemcpyAsync(root->h_bounce_taps, last->taps,
                          (size_t)last->tap_n * (size_t)root->n_tap * D * F, hipMemcpyDeviceToHost, NULL) == hipSuccess;
    if (!ok || !fwd_settle(last))
      return (void)hipSetDevice(root->device_id), osmos_fail(err, "ds4: GPU %d return D2H failed", last->device_id);
  }
  else
  {
    if (!fwd_settle(last))
      return (void)hipSetDevice(root->device_id), osmos_fail(err, "ds4: GPU %d settle failed", last->device_id);
  }

  root->ovf_host[0] |= last->ovf_host[0];
  root->ovf_host[1] |= last->ovf_host[1];
  if (root->ovf_host[0] || root->ovf_host[1])
    return hipSetDevice(root->device_id) == hipSuccess;

  for (uint32_t k = k0; k < last->n_sub; k++)
  {
    const Sub *ls = &last->sub[k];
    Sub *rs = &root->sub[k];
    rs->n = ls->n, rs->n_all = ls->n_all, rs->n_keep = ls->n_keep, rs->at = ls->at;
    if (ls->n > 0)
    {
      memcpy(rs->pin->pos_comp, ls->pos_h, ls->n * sizeof(int32_t));
      rs->pos_h = rs->pin->pos_comp;
      memcpy(rs->row, ls->row, ls->n * sizeof(int32_t));
      memcpy(rs->want, ls->want, ls->n * sizeof(bool));
      for (uint32_t j = 0; j < ls->n; j++)
        rs->bs[j] = ls->bs[j]->root_seq;
    }
  }

  if (fast)
  {
    if (hipSetDevice(root->device_id) != hipSuccess)
      return osmos_fail(err, "ds4: hipSetDevice(%d) failed", root->device_id);
    Sub *rs = &root->sub[0];
    if (rs->n > 0 &&
        (hipMemcpyAsync(rs->h, root->h_bounce_h, (size_t)rs->n * h_row_b, hipMemcpyHostToDevice, NULL) != hipSuccess ||
         hipMemcpyAsync(rs->f_pre, root->h_bounce_fpre, (size_t)rs->n * fpre_row_b, hipMemcpyHostToDevice, NULL) !=
             hipSuccess))
      return osmos_fail(err, "ds4: GPU %d return H2D failed", root->device_id);
    if (last_full_taps)
    {
      if (hipMemcpyAsync(root->taps, root->h_bounce_taps,
                         (size_t)last->tap_n * (size_t)root->n_tap * D * F, hipMemcpyHostToDevice, NULL) != hipSuccess)
        return osmos_fail(err, "ds4: GPU %d taps return H2D failed", root->device_id);
      root->tap_n = last->tap_n;
      memcpy(root->tap_pos, last->tap_pos, last->tap_n * sizeof *root->tap_pos);
      for (uint32_t i = 0; i < last->tap_n; i++)
        root->tap_bs[i] = last->tap_bs[i] ? last->tap_bs[i]->root_seq : NULL;
    }
    return true;
  }

  for (uint32_t k = k0; k < last->n_sub; k++)
  {
    const Sub *ls = &last->sub[k];
    Sub *rs = &root->sub[k];
    if (!ls->n)
      continue;
    if (!bounce_copy_2gpu(last, ls->h, root, rs->h, root->h_bounce_h, ls->n, h_row_b, root->bounce_rows) ||
        !bounce_copy_2gpu(last, ls->f_pre, root, rs->f_pre, root->h_bounce_fpre, ls->n, fpre_row_b,
                          root->bounce_rows))
      return (void)hipSetDevice(root->device_id),
             osmos_fail(err, "ds4: return transfer %d -> %d failed", last->device_id, root->device_id);
  }
  for (uint32_t d = 1; d <= last_d; d++)
    if (!copy_stage_taps_back(root, root->stages[d], err))
      return (void)hipSetDevice(root->device_id), false;
  if (hipSetDevice(root->device_id) != hipSuccess)
    return osmos_fail(err, "ds4: hipSetDevice(%d) failed", root->device_id);
  return true;
}
