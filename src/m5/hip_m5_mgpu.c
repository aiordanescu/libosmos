/* Mistral 5 multi-GPU bandwidth-weighted pipeline layer split (m5_impl.h) */
#include <hip/hip_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

typedef struct M5PipeChunk
{
  uint32_t off, len, n_seqs;
  uint32_t min_pos, max_pos, max_len;
  uint32_t seq_idx[M5_MAX_RUNS];
  uint32_t tok_off[M5_MAX_RUNS];
  uint32_t tok_len[M5_MAX_RUNS];
  int32_t pos0[M5_MAX_RUNS];
} M5PipeChunk;

struct M5PipeWorker
{
  pthread_t thr;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  bool started, stop, active, done, abort, ok;
  M5Forward *root;
  const M5Run *run;
  uint32_t n_seqs, n_chunks, produced;
  M5PipeChunk ch[M5_PIPE_MAX_CHUNKS];
  char err[OSMOS_ERR];
};

static void m5_pipe_fill_ctrl(M5Forward *st, uint32_t stage_d, const M5Run *run, const M5PipeChunk *c,
                              const int32_t *tokens)
{
  const M5Geometry *g = &st->w->geo;
  if (stage_d == 0u && tokens)
    memcpy(st->pin_tok, tokens + c->off, (size_t)c->len * 4);
  for (uint32_t sr = 0; sr < c->n_seqs; sr++)
  {
    const M5Seq *s0 = run[c->seq_idx[sr]].s;
    M5Seq *sd = stage_d ? s0->stage_seq[stage_d] : (M5Seq *)s0;
    st->pin_tok_off[sr] = c->tok_off[sr];
    st->pin_tok_len[sr] = c->tok_len[sr];
    st->pin_pos0[sr] = c->pos0[sr];
    st->pin_pages[sr] = sd->kv.d_pages;
    for (uint32_t t = 0; t < c->tok_len[sr]; t++)
    {
      st->pin_seq_of[c->tok_off[sr] + t] = sr;
      st->pin_pos_of[c->tok_off[sr] + t] = (uint32_t)(c->pos0[sr] + 1 + (int32_t)t);
    }
    for (int l = st->layer_lo; l < st->layer_hi; l++)
      if (g->is_gdp[l])
      {
        const int gi = g->gdp_idx[l];
        st->pin_conv_ptrs[(size_t)gi * M5_MAX_RUNS + sr] = sd->conv_st[gi];
        st->pin_ssm_ptrs[(size_t)gi * M5_MAX_RUNS + sr] = sd->ssm_st[gi];
      }
  }
}

static void *m5_pipe_worker_main(void *arg)
{
  struct M5PipeWorker *w = (struct M5PipeWorker *)arg;
  M5Forward *root = w->root;
  M5Forward *st1 = root->stages[1];
  const M5Geometry *g = &root->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;

  for (;;)
  {
    pthread_mutex_lock(&w->mu);
    while (!w->active && !w->stop)
      pthread_cond_wait(&w->cv, &w->mu);
    if (w->stop)
    {
      pthread_mutex_unlock(&w->mu);
      return NULL;
    }
    const M5Run *run = w->run;
    const uint32_t n_seqs = w->n_seqs;
    const uint32_t n_chunks = w->n_chunks;
    pthread_mutex_unlock(&w->mu);

    osmos_clear(w->err);
    bool ok = hipSetDevice(st1->device_id) == hipSuccess;
    if (!ok)
      osmos_fail(w->err, "m5: hipSetDevice(%d) failed", st1->device_id);
    if (ok && !overflow_settle(&st1->ovf, w->err))
      ok = false;
    for (uint32_t r = 0; ok && r < n_seqs; r++)
    {
      const M5Seq *s0 = run[r].s;
      M5Seq *sd = s0->stage_seq[1];
      if (s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
      {
        const uint32_t from = s0->kv.n_pages > sd->kv_synced ? sd->kv_synced : 0u;
        const uint32_t cnt = s0->kv.n_pages - from;
        if (hipMemcpyAsync(sd->kv.d_pages + from, s0->kv.h_pages + from, (size_t)cnt * sizeof(int32_t),
                           hipMemcpyHostToDevice, (hipStream_t)st1->st) != hipSuccess)
          ok = false;
        else
          sd->kv_synced = s0->kv.n_pages;
      }
    }
    if (!ok)
    {
      pthread_mutex_lock(&w->mu);
      w->abort = true;
      pthread_mutex_unlock(&w->mu);
    }

    for (uint32_t c = 0; ok && c < n_chunks; c++)
    {
      pthread_mutex_lock(&w->mu);
      while (w->produced <= c && !w->abort)
        pthread_cond_wait(&w->cv, &w->mu);
      const bool aborted = w->abort;
      pthread_mutex_unlock(&w->mu);
      if (aborted)
        break;

      const M5PipeChunk *ch = &w->ch[c];
      const size_t r_bytes = (size_t)ch->len * S * D * M5_F;
      const size_t h_bytes = (size_t)ch->len * D * M5_F;
      m5_pipe_fill_ctrl(st1, 1u, run, ch, NULL);
      bool on_x1 = false;
      ok = m5_ctrl_sync(st1) &&
           hipMemcpyAsync(st1->R, root->h_bounce_R + (uint64_t)ch->off * S * D, r_bytes, hipMemcpyHostToDevice,
                          (hipStream_t)st1->st) == hipSuccess &&
           m5_layer_prep_at(st1, st1->layer_lo, ch->len, true, &on_x1);
      for (int l = st1->layer_lo; ok && l < st1->layer_hi; l++)
        ok = m5_layer(st1, ch->n_seqs, ch->len, ch->min_pos, ch->max_pos, ch->max_len, l, true, &on_x1);
      ok = ok &&
           hipMemcpyAsync(root->h_bounce_h + (uint64_t)ch->off * D, st1->h_out, h_bytes, hipMemcpyDeviceToHost,
                          (hipStream_t)st1->st) == hipSuccess &&
           gpu_stream_wait(st1->wait_ev, st1->st, false);
      if (!ok || st1->pin_flags[0] || st1->pin_flags[1])
      {
        pthread_mutex_lock(&w->mu);
        w->abort = true;
        pthread_mutex_unlock(&w->mu);
        break;
      }
    }

    pthread_mutex_lock(&w->mu);
    w->ok = ok;
    w->active = false;
    w->done = true;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
  }
}

static struct M5PipeWorker *m5_pipe_worker_create(M5Forward *root, char err[OSMOS_ERR])
{
  struct M5PipeWorker *w = calloc(1, sizeof *w);
  if (!w)
    return osmos_fail(err, "out of memory (m5 pipeline worker)"), NULL;
  w->root = root;
  if (pthread_mutex_init(&w->mu, NULL) != 0)
    return free(w), osmos_fail(err, "m5: pipeline mutex init failed"), NULL;
  if (pthread_cond_init(&w->cv, NULL) != 0)
    return pthread_mutex_destroy(&w->mu), free(w), osmos_fail(err, "m5: pipeline cond init failed"), NULL;
  if (pthread_create(&w->thr, NULL, m5_pipe_worker_main, w) != 0)
    return pthread_cond_destroy(&w->cv), pthread_mutex_destroy(&w->mu), free(w),
           osmos_fail(err, "m5: pipeline worker thread creation failed"), NULL;
  w->started = true;
  return w;
}

static void m5_pipe_worker_destroy(struct M5PipeWorker *w)
{
  if (!w)
    return;
  if (w->started)
  {
    pthread_mutex_lock(&w->mu);
    w->stop = true;
    w->abort = true;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
    (void)pthread_join(w->thr, NULL);
  }
  pthread_cond_destroy(&w->cv);
  pthread_mutex_destroy(&w->mu);
  free(w);
}

static uint64_t t_bytes(const GgufTensor *t) { return t ? t->bytes : 0; }
static uint64_t t_bytes_dq(const M5Forward *f, const GgufTensor *t, bool dq_elig, bool w4_elig)
{
  if (!t)
    return 0;
  if (w4_elig && f->int4 && t->n_dims == 2 && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
      w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
  if (dq_elig && f->dq_mode != OSMOS_DQ_NONE && t->n_dims == 2)
    return gpu_tensor_bytes_dq(t, osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]));
  return t->bytes;
}
static uint64_t t_bytes_w4(const M5Forward *f, const GgufTensor *t, bool eligible)
{
  return m5_w4_tensor_bytes(t, eligible && f->int4);
}

static uint64_t dsa_bytes(const M5Forward *f, const M5DsaTensors *d, bool w4_dense)
{
  const bool sens = osmos_dq_takes_sensitive(f->dq_mode);
  return t_bytes_dq(f, d->q, true, w4_dense) + t_bytes_dq(f, d->k, sens, false) + t_bytes_dq(f, d->v, sens, false) +
         t_bytes_dq(f, d->out, sens, false) + t_bytes(d->ix_q_norm_w) + t_bytes(d->ix_q_norm_b) + t_bytes(d->ix_q) +
         t_bytes(d->ix_k) + t_bytes(d->ix_k_norm_w) + t_bytes(d->ix_k_norm_b) + t_bytes(d->ix_w);
}

static uint64_t moe_bytes(const M5Forward *f, const M5MoeTensors *m, bool w4_dense)
{
  const bool w4_exp = f->int4 && !f->int4_dense;
  const bool sens = osmos_dq_takes_sensitive(f->dq_mode);
  return t_bytes(m->sc_norm) + t_bytes(m->router) + t_bytes(m->router_bias) + t_bytes_w4(f, m->lat_down, w4_dense) +
         t_bytes(m->lat_norm) + t_bytes_w4(f, m->lat_up, w4_dense) + t_bytes_w4(f, m->exp_up, w4_exp) +
         t_bytes_w4(f, m->exp_down, w4_exp) + t_bytes_dq(f, m->sh_up, sens, w4_dense) +
         t_bytes_dq(f, m->sh_down, sens, w4_dense);
}

static uint64_t layer_weight_bytes(const M5Forward *f, int l, uint32_t kv_pages, uint32_t lanes)
{
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  const M5Layer *L = &w->layer[l];
  uint64_t b = t_bytes(L->attn_norm) + t_bytes(L->attn_res_read) + t_bytes(L->attn_res_write) + t_bytes(L->attn_res_ret);
  if (g->is_gdp[l])
  {
    uint64_t conv_e = 0, ssm_e = 0;
    m5_gdp_slab_bytes(f, &conv_e, &ssm_e);
    b += t_bytes_dq(f, L->gdp_qkv, true, true) + t_bytes(L->gdp_qkv_conv) + t_bytes_dq(f, L->gdp_o_gate, true, true) +
         t_bytes(L->gdp_decay) + t_bytes(L->gdp_beta) + t_bytes(L->gdp_a_log) + t_bytes(L->gdp_dt_bias) +
         t_bytes(L->gdp_o_norm) + t_bytes(L->gdp_out) + (uint64_t)lanes * (conv_e + ssm_e);
  }
  else
  {
    const uint64_t kv_row = (uint64_t)m5_kv_row_bytes(f->kv_fmt, (uint32_t)g->head_dim);
    b += dsa_bytes(f, &L->dsa, true) + (uint64_t)kv_pages * KV_PAGE_TOKENS * (kv_row + M5_IX_FP8_BYTES);
  }
  if (g->ffn_kind[l] != M5_FFN_NONE)
    b += t_bytes(L->ffn_norm) + t_bytes(L->ffn_res_read) + t_bytes(L->ffn_res_write) + t_bytes(L->ffn_res_ret);
  if (g->ffn_kind[l] == M5_FFN_DENSE)
    b += t_bytes_dq(f, L->ffn_up, true, true) + t_bytes_dq(f, L->ffn_down, true, true);
  else if (g->ffn_kind[l] == M5_FFN_MOE)
    b += t_bytes(L->sc_res_read) + moe_bytes(f, &L->moe, true);
  return b;
}

static uint64_t primary_fixed_bytes(const M5Forward *f, uint32_t kv_pages)
{
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  uint64_t b = t_bytes(w->embed) + t_bytes_dq(f, w->output, w->output != w->embed, false) +
               (uint64_t)f->logit_rows * (uint64_t)g->n_vocab * M5_F;
  if (f->has_mtp)
  {
    const M5MtpLayer *m = &w->mtp;
    const uint64_t mtp_kv = (uint64_t)m5_kv_row_bytes(f->mtp_kv_fmt, (uint32_t)g->head_dim);
    /* MTP dense projections stay in source precision (repack_w4a4_dense covers trunk layers only) */
    b += t_bytes(m->norm_e) + t_bytes(m->norm_h) + t_bytes(m->linear) + t_bytes(m->output_norm) +
         t_bytes(m->attn_norm) + t_bytes(m->ffn_norm) + dsa_bytes(f, &m->dsa, false) + moe_bytes(f, &m->moe, false) +
         (uint64_t)kv_pages * KV_PAGE_TOKENS * (mtp_kv + M5_IX_FP8_BYTES) + (128ull << 20);
  }
  return b;
}

bool m5_mgpu_plan(const M5Forward *f, const M5Options *o, uint32_t kv_pages, uint32_t layer_lo[OSMOS_MAX_GPUS],
                  uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t ng = o->n_devices;
  if (ng < 2u || ng > OSMOS_MAX_GPUS)
    return osmos_fail(err, "m5: invalid multi-GPU count %u", ng);
  if (g->n_layers < (int)ng)
    return osmos_fail(err, "m5: model has %d layers, fewer than %u requested GPUs", g->n_layers, ng);

  const uint32_t nl = f->lanes ? f->lanes : 1u;
  uint64_t lbytes[M5_MAX_LAYERS];
  uint64_t total_layers = 0, max_layer = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    lbytes[l] = layer_weight_bytes(f, l, kv_pages, nl);
    total_layers += lbytes[l];
    if (lbytes[l] > max_layer)
      max_layer = lbytes[l];
  }

  uint64_t vram[OSMOS_MAX_GPUS], fixed[OSMOS_MAX_GPUS];
  double bw[OSMOS_MAX_GPUS];
  const uint64_t stage_scr = (1280ull << 20) + FIT_HEADROOM;
  uint64_t total_avail = 0;
  for (uint32_t d = 0; d < ng; d++)
  {
    GpuDeviceInfo info;
    if (!gpu_device_info(o->devices[d], &info))
      return osmos_fail(err, "m5: GPU device %d not available", o->devices[d]);
    vram[d] = info.free_bytes;
    bw[d] = info.bw_gbps > 0.0 ? info.bw_gbps : 1.0;
    fixed[d] = stage_scr + (d == 0u ? primary_fixed_bytes(f, kv_pages) : 0u);
    if (fixed[d] >= vram[d])
      fixed[d] = vram[d] / 4u;
    total_avail += vram[d] - fixed[d];
  }

  /* If model exceeds sum of VRAM across GPUs, inflate virtual capacity proportionally so mem_gpu_layer_split
     still partitions layers by bandwidth-weighted headroom and each GPU spills its overflow to Tier 1 RAM. */
  const uint64_t slack = max_layer > (256ull << 20) ? max_layer : (256ull << 20);
  if (total_avail < total_layers)
  {
    const uint64_t deficit = total_layers - total_avail + slack * ng;
    for (uint32_t d = 0; d < ng; d++)
    {
      const uint64_t a = vram[d] - fixed[d];
      const uint64_t add = total_avail ? (uint64_t)((__uint128_t)deficit * a / total_avail) + slack
                                       : deficit / ng + slack;
      vram[d] += add;
    }
  }
  /* Retry with discrete-layer granularity slack if a tight fit misses a layer boundary between GPUs. */
  bool split_ok = mem_gpu_layer_split((uint32_t)g->n_layers, lbytes, ng, vram, fixed, bw, layer_lo, layer_hi);
  for (int retry = 0; !split_ok && retry < 4; retry++)
  {
    for (uint32_t d = 0; d < ng; d++)
      vram[d] += slack;
    split_ok = mem_gpu_layer_split((uint32_t)g->n_layers, lbytes, ng, vram, fixed, bw, layer_lo, layer_hi);
  }
  if (!split_ok)
    return osmos_fail(err, "m5: could not partition %d layers across %u GPUs", g->n_layers, ng);
  for (uint32_t d = 0; d < ng; d++)
    if (layer_lo[d] >= layer_hi[d])
      return osmos_fail(err, "m5: GPU %d received empty layer range (too many GPUs for model)", o->devices[d]);
  return true;
}

bool m5_mgpu_create_stages(M5Forward *f, const M5Options *o, uint32_t kvt, const uint32_t layer_lo[OSMOS_MAX_GPUS],
                           const uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const M5Geometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, S = (uint64_t)g->n_streams, D = (uint64_t)g->n_embd;
  if (!gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_R, n * S * D * M5_F) ||
      !gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_h, n * D * M5_F))
    return gpu_fail_alloc(f->ledger, err, "m5: pinned host memory refused (multi-GPU bounce buffers)");

  f->stages[0] = f;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    if (hipSetDevice(o->devices[d]) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "m5: hipSetDevice(%d) failed", o->devices[d]);
    M5Forward *s = calloc(1, sizeof *s);
    if (!s)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (multi-GPU stage)");
    /* a stage is put in f->stages only once its ledger is made: teardown's body reads its weights (s->w) */
    if (!(s->stage_ledger = ledger_create(ledger_ram_kept(f->ledger), err)))
      return free(s), (void)hipSetDevice(f->device_id), false;
    ledger_share_ram(s->stage_ledger, f->ledger);
    f->stages[d] = s;
    m5_stage_init_fields(s, f->w, o, s->stage_ledger, o->devices[d], (int)layer_lo[d], (int)layer_hi[d], false,
                         d + 1u == f->n_stages);
    const bool ok = (hipStreamCreateWithFlags((hipStream_t *)&s->st, 0) == hipSuccess ||
                     osmos_fail(err, "m5: GPU %d stream not created", s->device_id)) &&
                    ((s->wait_ev = gpu_event_create()) != NULL ||
                     osmos_fail(err, "m5: GPU %d wait event not created", s->device_id)) &&
                    m5_resident_load(s, err) && m5_bufs_make(s, kvt, err);
    if (!ok)
      return (void)hipSetDevice(f->device_id), false;
    const uint64_t raw_fixed = gpu_table_bytes_dq(f->w->model, s->dev, s->in_joint, s->dq_m) +
                               (f->w->overlay ? gpu_table_bytes_dq(f->w->overlay, s->ov_dev, s->in_joint_ov, s->dq_ov) : 0) +
                               s->repack_extra + s->bufs.bytes;
    s->fixed_bytes = (uint64_t)((int64_t)raw_fixed + s->w4_dense_delta);
  }
  (void)hipSetDevice(f->device_id);
  if (f->n_stages == 2u)
  {
    f->pipe = m5_pipe_worker_create(f, err);
    if (!f->pipe)
      return false;
  }
  return true;
}

void m5_mgpu_destroy_stages(M5Forward *f)
{
  if (!f || f->n_stages <= 1u)
    return;
  m5_pipe_worker_destroy(f->pipe);
  f->pipe = NULL;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    M5Forward *s = f->stages[d];
    if (!s)
      continue;
    (void)hipSetDevice(s->device_id);
    m5_stage_destroy_body(s);
    ledger_destroy(s->stage_ledger);
    free(s);
    f->stages[d] = NULL;
  }
  (void)hipSetDevice(f->device_id);
}

bool m5_mgpu_drain_all(const M5Forward *f)
{
  if (!f)
    return true;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  MgpuStageStream st[OSMOS_MAX_GPUS];
  uint32_t cnt = 0;
  for (uint32_t d = 0; d < ns; d++)
  {
    const M5Forward *s = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (s && s->st)
      st[cnt++] = (MgpuStageStream){s->device_id, s->st, NULL};
  }
  bool ok = mgpu_drain_all(st, cnt);
  for (uint32_t d = 0; d < ns; d++)
  {
    const M5Forward *s = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (s && s->cpu && !cpu_lane_wait(s->cpu))
      ok = false;
  }
  return ok;
}

const M5Forward *m5_mgpu_stage_for_layer(const M5Forward *f, int l, uint32_t *idx_out)
{
  if (!f || f->n_stages <= 1u)
  {
    if (idx_out)
      *idx_out = 0u;
    return f;
  }
  for (uint32_t d = 0; d < f->n_stages; d++)
  {
    const M5Forward *s = f->stages[d];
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

bool m5_mgpu_seq_create(M5Forward *f, M5Seq *s, char err[OSMOS_ERR])
{
  s->stage_seq[0] = s;
  if (f->n_stages <= 1u)
    return true;
  const M5Geometry *g = &f->w->geo;
  const uint32_t max_pg = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  uint64_t conv_each = 0, ssm_each = 0;
  m5_gdp_slab_bytes(f, &conv_each, &ssm_each);
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    M5Forward *st = f->stages[d];
    if (hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "m5: hipSetDevice(%d) failed", st->device_id);
    M5Seq *ss = calloc(1, sizeof *ss);
    if (!ss)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (stage sequence)");
    ss->f = st, ss->bufs.ledger = st->ledger;
    s->stage_seq[d] = ss;
    int ngdp = 0;
    for (int l = st->layer_lo; l < st->layer_hi; l++)
      if (g->is_gdp[l])
        ngdp++;
    bool ok = m5_alloc(&ss->bufs, &ss->kv.d_pages, (uint64_t)(max_pg ? max_pg : 1u) * sizeof(int32_t));
    if (ok && ngdp > 0)
      ok = m5_alloc(&ss->bufs, &ss->conv_slab, (uint64_t)ngdp * conv_each) &&
           m5_alloc(&ss->bufs, &ss->ssm_slab, (uint64_t)ngdp * ssm_each);
    if (!ok)
      return (void)hipSetDevice(f->device_id),
             gpu_fail_alloc(st->ledger, err, "m5: GPU memory refused (multi-GPU sequence state)");
    int k = 0;
    for (int l = st->layer_lo; l < st->layer_hi; l++)
      if (g->is_gdp[l])
      {
        const int gi = g->gdp_idx[l];
        ss->conv_st[gi] = (float *)(ss->conv_slab + (uint64_t)k * conv_each);
        ss->ssm_st[gi] = (float *)(ss->ssm_slab + (uint64_t)k * ssm_each);
        k++;
      }
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void m5_mgpu_seq_destroy(M5Seq *s)
{
  if (!s || !s->f || s->f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
  {
    M5Seq *ss = s->stage_seq[d];
    if (!ss)
      continue;
    (void)hipSetDevice(ss->f->device_id);
    if (ss->f->st)
      (void)gpu_stream_drain(ss->f->st);
    gpu_bufs_free(&ss->bufs);
    free(ss);
    s->stage_seq[d] = NULL;
  }
  (void)hipSetDevice(s->f->device_id);
}

#ifdef OSMOS_HAS_CUDA_GRAPHS
typedef struct M5StageCapCtx
{
  M5Forward *cur;
  uint32_t n_seqs, n, graph_pos, graph_max_len;
  bool *on_x;
} M5StageCapCtx;

static bool m5_stage_capture(void *arg)
{
  M5StageCapCtx *c = arg;
  bool ok = m5_layer_prep_at(c->cur, c->cur->layer_lo, c->n, false, c->on_x);
  for (int l = c->cur->layer_lo; ok && l < c->cur->layer_hi; l++)
    ok = m5_layer(c->cur, c->n_seqs, c->n, 0u, c->graph_pos, c->graph_max_len, l, false, c->on_x);
  return ok;
}
#endif

bool m5_mgpu_step(M5Forward *f, const M5Run *run, uint32_t n_seqs, uint32_t n, uint32_t min_pos, uint32_t max_pos,
                  uint32_t max_len, bool read, bool *on_x, char err[OSMOS_ERR])
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  const size_t r_bytes = (size_t)n * S * D * M5_F;
  const size_t h_bytes = (size_t)n * D * M5_F;
  bool ok = true;

  for (uint32_t d = 1; ok && d < f->n_stages; d++)
  {
    M5Forward *prev = f->stages[d - 1u];
    M5Forward *cur = f->stages[d];
    ok = hipMemcpyAsync(f->h_bounce_R, prev->R, r_bytes, hipMemcpyDeviceToHost, (hipStream_t)prev->st) == hipSuccess &&
         gpu_stream_wait(prev->wait_ev, prev->st, !read);
    if (prev->cpu && !cpu_lane_wait(prev->cpu))
      ok = false;
    if (prev->ex.mem && ok)
      membrane_end(prev->ex.mem);
    if (ok && (prev->pin_flags[0] || prev->pin_flags[1]))
    {
      if (prev->pin_flags[0])
        f->pin_flags[0] = prev->pin_flags[0];
      if (prev->pin_flags[1])
        f->pin_flags[1] = prev->pin_flags[1];
      break;
    }
    if (!ok)
      break;
    if (hipSetDevice(cur->device_id) != hipSuccess)
    {
      ok = osmos_fail(err, "m5: hipSetDevice(%d) failed", cur->device_id);
      break;
    }
    if (!overflow_settle(&cur->ovf, err))
    {
      ok = false;
      break;
    }
    memcpy(cur->pin_seq_of, f->pin_seq_of, (size_t)n * 4);
    memcpy(cur->pin_pos_of, f->pin_pos_of, (size_t)n * 4);
    for (uint32_t r = 0; r < n_seqs; r++)
    {
      const M5Seq *s0 = run[r].s;
      M5Seq *sd = s0->stage_seq[d];
      cur->pin_tok_off[r] = run[r].off;
      cur->pin_tok_len[r] = run[r].len;
      cur->pin_pos0[r] = s0->pos - 1;
      cur->pin_pages[r] = sd->kv.d_pages;
      if (s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
      {
        const uint32_t from = s0->kv.n_pages > sd->kv_synced ? sd->kv_synced : 0u;
        const uint32_t cnt = s0->kv.n_pages - from;
        if (hipMemcpyAsync(sd->kv.d_pages + from, s0->kv.h_pages + from, (size_t)cnt * sizeof(int32_t),
                           hipMemcpyHostToDevice, (hipStream_t)cur->st) != hipSuccess)
        {
          ok = false;
          break;
        }
        sd->kv_synced = s0->kv.n_pages;
      }
      for (int l = cur->layer_lo; l < cur->layer_hi; l++)
        if (g->is_gdp[l])
        {
          const int gi = g->gdp_idx[l];
          cur->pin_conv_ptrs[(size_t)gi * M5_MAX_RUNS + r] = sd->conv_st[gi];
          cur->pin_ssm_ptrs[(size_t)gi * M5_MAX_RUNS + r] = sd->ssm_st[gi];
        }
    }
    ok = ok && m5_ctrl_sync(cur) &&
         hipMemcpyAsync(cur->R, f->h_bounce_R, r_bytes, hipMemcpyHostToDevice, (hipStream_t)cur->st) == hipSuccess;
#ifdef OSMOS_HAS_CUDA_GRAPHS
    const uint32_t ix_bucket = m5_ix_bucket(cur, max_pos);
    const uint32_t graph_pos =
        ix_bucket ? (ix_bucket - 1u) : (g->ix_topk > 0 ? (uint32_t)g->ix_topk - 1u : 0u);
    const uint32_t graph_max_len = n - n_seqs + 1u;
    const bool stage_graph =
        ok && !cur->graphs_off && !cur->tap && !g_osmos_calib_tap && cur->whole && !read && !cur->probe && !cur->cpu;
    bool graphed = false;
    const bool on_x0 = *on_x;
    if (stage_graph)
    {
      M5StageCapCtx cap = {cur, n_seqs, n, graph_pos, graph_max_len, on_x};
#ifdef __HIP_PLATFORM_AMD__
      const uint32_t warm_need = (n > n_seqs && n_seqs > 1u) ? 3u : 2u;
#else
      const uint32_t warm_need = 1u;
#endif
      ok = m5_graph_exec(cur->graphs, &cur->n_graphs, &cur->graphs_off, cur->st,
                         (struct M5GraphEntry){n_seqs, n, 0, ix_bucket, 0u, false, NULL}, warm_need, m5_stage_capture,
                         &cap, &graphed);
      if (!graphed)
        *on_x = on_x0;
    }
    if (!graphed)
#endif
    {
      ok = ok && m5_layer_prep_at(cur, cur->layer_lo, n, read, on_x);
      for (int l = cur->layer_lo; ok && l < cur->layer_hi; l++)
        ok = m5_layer(cur, n_seqs, n, min_pos, max_pos, max_len, l, read, on_x);
    }
  }

  if (ok && !f->pin_flags[0] && !f->pin_flags[1])
  {
    M5Forward *last = f->stages[f->n_stages - 1u];
    ok = hipMemcpyAsync(f->h_bounce_h, last->h_out, h_bytes, hipMemcpyDeviceToHost, (hipStream_t)last->st) ==
             hipSuccess &&
         gpu_stream_wait(last->wait_ev, last->st, !read);
    if (last->cpu && !cpu_lane_wait(last->cpu))
      ok = false;
    if (last->ex.mem && ok)
      membrane_end(last->ex.mem);
    if (ok)
    {
      if (last->pin_flags[0])
        f->pin_flags[0] = last->pin_flags[0];
      if (last->pin_flags[1])
        f->pin_flags[1] = last->pin_flags[1];
    }
  }
  (void)hipSetDevice(f->device_id);
  if (ok && !f->pin_flags[0] && !f->pin_flags[1])
    ok = hipMemcpyAsync(f->h_out, f->h_bounce_h, h_bytes, hipMemcpyHostToDevice, (hipStream_t)f->st) == hipSuccess;
  return ok;
}

/* 2-GPU causal micro-batch pipelined prefill: splits n >= M5_PIPE_MIN_TOK into K=2..4 causal chunks while a persistent
   stage-1 host worker thread drives GPU 1 concurrently with GPU 0 (m5_moe_run waits on run_live_h per layer, so two
   threads are required to overlap GPU 0 chunk c+1 with GPU 1 chunk c). Zero extra pinned RAM, 0-ULP split-invariant. */
bool m5_mgpu_step_piped(M5Forward *f, const M5Run *run, uint32_t n_seqs, uint32_t n, const int32_t *tokens,
                        char err[OSMOS_ERR])
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  struct M5PipeWorker *w = f->pipe;
  M5Forward *st1 = f->stages[1];

  const uint32_t want_k = M5_PIPE_MAX_CHUNKS;
  const uint32_t base = ((n / want_k + MM_TILE - 1u) / MM_TILE) * MM_TILE;
  const uint32_t step = base ? base : n;
  uint32_t n_chunks = 0, cur = 0;
  M5PipeChunk ch[M5_PIPE_MAX_CHUNKS];
  while (cur < n && n_chunks < M5_PIPE_MAX_CHUNKS)
  {
    const uint32_t rem = n - cur;
    const uint32_t m = (n_chunks + 1u == M5_PIPE_MAX_CHUNKS || rem <= step) ? rem : step;
    M5PipeChunk *c = &ch[n_chunks];
    memset(c, 0, sizeof *c);
    c->off = cur, c->len = m, c->min_pos = UINT32_MAX;
    for (uint32_t r = 0; r < n_seqs; r++)
    {
      const uint32_t a = run[r].off > cur ? run[r].off : cur;
      const uint32_t e = run[r].off + run[r].len < cur + m ? run[r].off + run[r].len : cur + m;
      if (a >= e)
        continue;
      const uint32_t consumed = a - run[r].off;
      const uint32_t sr = c->n_seqs++;
      const uint32_t slen = e - a;
      const uint32_t spos = (uint32_t)(run[r].s->pos + (int32_t)consumed);
      const uint32_t epos = spos + slen - 1u;
      c->seq_idx[sr] = r;
      c->tok_off[sr] = a - cur;
      c->tok_len[sr] = slen;
      c->pos0[sr] = (int32_t)spos - 1;
      if (spos < c->min_pos)
        c->min_pos = spos;
      if (epos > c->max_pos)
        c->max_pos = epos;
      if (slen > c->max_len)
        c->max_len = slen;
    }
    cur += m, n_chunks++;
  }

  /* Dispatch step metadata to stage-1 worker before launching chunk 0 on GPU 0 */
  pthread_mutex_lock(&w->mu);
  w->run = run;
  w->n_seqs = n_seqs;
  w->n_chunks = n_chunks;
  memcpy(w->ch, ch, n_chunks * sizeof ch[0]);
  w->produced = 0u;
  w->abort = false;
  w->done = false;
  w->ok = true;
  w->active = true;
  pthread_cond_signal(&w->cv);
  pthread_mutex_unlock(&w->mu);

  bool ok = true;
  for (uint32_t c = 0; ok && c < n_chunks; c++)
  {
    const M5PipeChunk *cc = &ch[c];
    const size_t r_bytes = (size_t)cc->len * S * D * M5_F;
    m5_pipe_fill_ctrl(f, 0u, run, cc, tokens);
    bool on_x = false;
    ok = m5_ctrl_sync(f) && m5_embed_plain(f, cc->len, err) && m5_layer_prep0(f, cc->len, true, &on_x);
    for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
      ok = m5_layer(f, cc->n_seqs, cc->len, cc->min_pos, cc->max_pos, cc->max_len, l, true, &on_x);
    ok = ok &&
         hipMemcpyAsync(f->h_bounce_R + (uint64_t)cc->off * S * D, f->R, r_bytes, hipMemcpyDeviceToHost,
                        (hipStream_t)f->st) == hipSuccess &&
         gpu_stream_wait(f->wait_ev, f->st, false);
    if (!ok || f->pin_flags[0] || f->pin_flags[1])
    {
      pthread_mutex_lock(&w->mu);
      w->abort = true;
      pthread_cond_signal(&w->cv);
      pthread_mutex_unlock(&w->mu);
      break;
    }
    pthread_mutex_lock(&w->mu);
    const bool aborted = w->abort;
    if (!aborted)
    {
      w->produced = c + 1u;
      pthread_cond_signal(&w->cv);
    }
    pthread_mutex_unlock(&w->mu);
    if (aborted)
      break;
  }

  /* Wait for stage-1 worker to finish (or unwind on abort) before reading stage-1 flags or bounce output */
  pthread_mutex_lock(&w->mu);
  while (!w->done)
    pthread_cond_wait(&w->cv, &w->mu);
  const bool w_ok = w->ok;
  pthread_mutex_unlock(&w->mu);

  if (st1->pin_flags[0])
    f->pin_flags[0] = st1->pin_flags[0];
  if (st1->pin_flags[1])
    f->pin_flags[1] = st1->pin_flags[1];
  if (!w_ok && ok)
  {
    if (err && !*err && w->err[0])
      osmos_fail(err, "%s", w->err);
    ok = false;
  }
  (void)hipSetDevice(f->device_id);
  if (ok && !f->pin_flags[0] && !f->pin_flags[1])
    ok = hipMemcpyAsync(f->h_out, f->h_bounce_h, (size_t)n * D * M5_F, hipMemcpyHostToDevice, (hipStream_t)f->st) ==
         hipSuccess;
  return ok;
}
