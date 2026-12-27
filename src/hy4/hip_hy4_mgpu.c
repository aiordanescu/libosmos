/* Hy4 multi-GPU bandwidth-weighted pipeline layer split (hy4_impl.h) */
#include <hip/hip_runtime_api.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "hy4_draft_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/qtype.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

#define HY4_DFLY_VRAM_EST (1408ull << 20) /* DFly2/DFly2.1 Q8_0 weights + scratch estimate */

typedef struct Hy4PipeChunk
{
  uint32_t off, len, n_seqs;
  uint32_t kept, kept_slot0;
  bool dense_kept;
  uint32_t seq_idx[HY4_MAX_RUNS];
  uint32_t tok_off[HY4_MAX_RUNS];
  uint32_t tok_len[HY4_MAX_RUNS];
  int32_t pos0[HY4_MAX_RUNS];
  bool is_run_end[HY4_MAX_RUNS];
} Hy4PipeChunk;

struct Hy4PipeWorker
{
  pthread_t thr;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  bool started, stop, active, done, abort, ok;
  Hy4Forward *root;
  const Hy4Run *run;
  uint32_t runs, n_tokens, n_chunks, produced;
  Hy4PipeChunk ch[HY4_PIPE_MAX_CHUNKS];
  char err[OSMOS_ERR];
};

static void hy4_pipe_fill_ctrl(Hy4Forward *st, uint32_t stage_d, const Hy4Run *run, const Hy4PipeChunk *c,
                               const int32_t *tokens, Hy4Run srun[HY4_MAX_RUNS])
{
  if (stage_d == 0u && tokens)
    memcpy(st->pin_tok, tokens + c->off, (size_t)c->len * 4);
  for (uint32_t sr = 0; sr < c->n_seqs; sr++)
  {
    Hy4Seq *s0 = run[c->seq_idx[sr]].s;
    Hy4Seq *sd = stage_d ? s0->stage_seq[stage_d] : s0;
    srun[sr] = (Hy4Run){sd, c->tok_off[sr], c->tok_len[sr]};
    for (uint32_t t = 0; t < c->tok_len[sr]; t++)
      st->pin_pos[c->tok_off[sr] + t] = c->pos0[sr] + (int32_t)t;
  }
}

static void *hy4_pipe_worker_main(void *arg)
{
  struct Hy4PipeWorker *w = (struct Hy4PipeWorker *)arg;
  Hy4Forward *root = w->root;
  Hy4Forward *st1 = root->stages[1];
  const Hy4Geometry *g = &root->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc;
  Hy4Run srun[HY4_MAX_RUNS];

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
    const Hy4Run *run = w->run;
    const uint32_t runs = w->runs;
    const uint32_t n_tokens = w->n_tokens;
    const uint32_t n_chunks = w->n_chunks;
    pthread_mutex_unlock(&w->mu);

    osmos_clear(w->err);
    bool ok = hipSetDevice(st1->device_id) == hipSuccess;
    if (!ok)
      osmos_fail(w->err, "hy4: hipSetDevice(%d) failed", st1->device_id);
    if (ok && !overflow_settle(&st1->ovf, w->err))
      ok = false;
    for (uint32_t r = 0; ok && r < runs; r++)
    {
      const Hy4Seq *s0 = run[r].s;
      Hy4Seq *sd = s0->stage_seq[1];
      if (sd->kv.d_pages && s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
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

    st1->pf.read = true;
    for (uint32_t c = 0; ok && c < n_chunks; c++)
    {
      pthread_mutex_lock(&w->mu);
      while (w->produced <= c && !w->abort)
        pthread_cond_wait(&w->cv, &w->mu);
      const bool aborted = w->abort;
      pthread_mutex_unlock(&w->mu);
      if (aborted)
        break;

      const Hy4PipeChunk *ch = &w->ch[c];
      const size_t h_bytes = (size_t)ch->len * hc * D * F;
      hy4_pipe_fill_ctrl(st1, 1u, run, ch, NULL, srun);
      st1->eg_preloaded = root->eg_stage;
      st1->eg_stride_n = n_tokens;
      st1->eg_tok_off = ch->off;
      ok = hipMemcpyAsync(st1->h, root->h_bounce_h + (uint64_t)ch->off * hc * D, h_bytes, hipMemcpyHostToDevice,
                          (hipStream_t)st1->st) == hipSuccess &&
           hy4_moe_prime_step(st1, ch->len, true);
      bool dot_ready = false;
      for (int l = st1->layer_lo; ok && l < st1->layer_hi; l++)
      {
        const float *next_fn = NULL;
        uint32_t next_rows = 0;
        if (l + 1 < st1->layer_hi)
        {
          if (!g->engram[l + 1])
            next_fn = st1->fn_attn[l + 1], next_rows = 2 * hc;
        }
        else if (ch->dense_kept && ch->kept)
          next_fn = st1->fn_out, next_rows = hc;
        ok = hy4_layer(st1, srun, ch->n_seqs, ch->len, l, true, dot_ready, next_fn, next_rows);
        dot_ready = next_fn != NULL;
      }
      if (ok && ch->kept && !ch->dense_kept)
        for (uint32_t i = 0; ok && i < ch->len; i++)
        {
          const int32_t gsl = root->slot[ch->off + i];
          if (gsl >= 0)
            ok = hipMemcpyAsync(st1->hx + (uint64_t)(gsl - (int32_t)ch->kept_slot0) * hc * D,
                                st1->h + (uint64_t)i * hc * D, (uint64_t)hc * D * F, hipMemcpyDeviceToDevice,
                                (hipStream_t)st1->st) == hipSuccess;
        }
      ok = ok && (!ch->kept || (dot_ready && ch->dense_kept
                                    ? hy4_hc_pre_from_dot(st1->h, hy4_fv(st1, st1->w->out_hc_scale),
                                                          hy4_fv(st1, st1->w->out_hc_base), hc, hc, D, g->rms_eps,
                                                          g->hc_eps, g->hc_magnitude, hy4_fv(st1, st1->w->output_norm),
                                                          ch->kept, st1->xn, NULL, st1->hcs, st1->st)
                                    : hy4_hc_pre(ch->dense_kept ? st1->h : st1->hx, st1->fn_out,
                                                 hy4_fv(st1, st1->w->out_hc_scale), hy4_fv(st1, st1->w->out_hc_base),
                                                 hc, hc, D, g->rms_eps, g->hc_eps, g->hc_magnitude,
                                                 hy4_fv(st1, st1->w->output_norm), ch->kept, st1->xn, NULL, st1->hcs,
                                                 st1->st)));
      if (ok && st1->dfly)
      {
        Hy4DflySnapHidRun hsnaps[HY4_MAX_RUNS];
        uint32_t nh = 0;
        for (uint32_t sr = 0; sr < ch->n_seqs; sr++)
        {
          if (!ch->is_run_end[sr])
            continue;
          const uint32_t r = ch->seq_idx[sr];
          const uint32_t len = run[r].len, keep = len < HY4_DFLY_KEEP ? len : HY4_DFLY_KEEP;
          bool any = false;
          Hy4DflySnapHidRun hr = {.dst = srun[sr].s->dhid, .src = st1->xn, .keep = keep};
          for (uint32_t i = 0; i < keep; i++)
          {
            const int32_t gsl = root->slot[run[r].off + len - keep + i];
            run[r].s->dhid_ok[i] = gsl >= 0;
            hr.slots[i] = gsl >= 0 ? (gsl - (int32_t)ch->kept_slot0) : -1;
            if (gsl >= 0)
              any = true;
          }
          if (any)
            hsnaps[nh++] = hr;
        }
        if (nh)
          ok = hy4_dfly_snap_hid_runs(hsnaps, nh, D, st1->st);
      }
      if (ok && ch->kept)
        ok = hipMemcpyAsync(root->h_bounce_xn + (uint64_t)ch->kept_slot0 * D, st1->xn, (size_t)ch->kept * D * F,
                            hipMemcpyDeviceToHost, (hipStream_t)st1->st) == hipSuccess;
      ok = ok && gpu_stream_wait(st1->wait_ev, st1->st, false);
      if (ok && st1->ex.mem)
        membrane_end(st1->ex.mem);
      if (!ok || st1->pin_flags[0] || st1->pin_flags[1])
      {
        hy4_moe_abort_stage(st1);
        pthread_mutex_lock(&w->mu);
        w->abort = true;
        pthread_mutex_unlock(&w->mu);
        break;
      }
    }
    st1->eg_preloaded = NULL;
    st1->eg_stride_n = 0;
    st1->eg_tok_off = 0;

    pthread_mutex_lock(&w->mu);
    w->ok = ok;
    w->active = false;
    w->done = true;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
  }
}

static struct Hy4PipeWorker *hy4_pipe_worker_create(Hy4Forward *root, char err[OSMOS_ERR])
{
  struct Hy4PipeWorker *w = calloc(1, sizeof *w);
  if (!w)
    return osmos_fail(err, "out of memory (hy4 pipeline worker)"), NULL;
  w->root = root;
  if (pthread_mutex_init(&w->mu, NULL) != 0)
    return free(w), osmos_fail(err, "hy4: pipeline mutex init failed"), NULL;
  if (pthread_cond_init(&w->cv, NULL) != 0)
    return pthread_mutex_destroy(&w->mu), free(w), osmos_fail(err, "hy4: pipeline cond init failed"), NULL;
  if (pthread_create(&w->thr, NULL, hy4_pipe_worker_main, w) != 0)
    return pthread_cond_destroy(&w->cv), pthread_mutex_destroy(&w->mu), free(w),
           osmos_fail(err, "hy4: pipeline worker thread creation failed"), NULL;
  w->started = true;
  return w;
}

static void hy4_pipe_worker_destroy(struct Hy4PipeWorker *w)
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

static uint64_t plan_tensor_bytes(const Hy4Forward *f, const GgufTensor *t, bool dq_elig, bool w4_elig)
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

static uint64_t output_bytes_est(const Hy4Forward *f)
{
  const GgufTensor *t = f->w->output;
  if (!t)
    return 0;
  if (f->skip_output)
    return (t->dims[0] * t->dims[1]) / QTYPE_Q8_0_VALUES * QTYPE_Q8_0_BYTES;
  return plan_tensor_bytes(f, t, true, false);
}

static uint64_t layer_total_bytes(const Hy4Forward *f, int l, uint32_t kv_pages, uint32_t lanes)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  const Hy4Layer *L = &w->layer[l];
  const bool w4_exp = f->int4 && !f->int4_dense;
  const GgufTensor *const *p = (const GgufTensor *const *)L;
  const size_t n = sizeof(*L) / sizeof(*p);
  uint64_t b = 0;
  for (size_t i = 0; i < n; i++)
  {
    const GgufTensor *t = p[i];
    if (!t)
      continue;
    if (t == L->exp_gate || t == L->exp_up || t == L->exp_down)
    {
      b += w4_exp && t->n_dims == 3 && t->dims[0] <= UINT32_MAX && t->dims[1] <= UINT32_MAX &&
                   w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0])
               ? t->dims[2] * w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0])
               : t->bytes;
      continue;
    }
    const bool w4 = t == L->q_a || t == L->gate || t == L->q_b ||
                    (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down)) ||
                    (l >= g->n_dense && (t == L->routed_down || t == L->routed_up || t == L->sh_gate ||
                                         t == L->sh_up || t == L->sh_down));
    const bool dq = t == L->q_a || t == L->q_b || t == L->gate || t == L->out ||
                    (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down)) ||
                    (l >= g->n_dense && (t == L->routed_up || t == L->sh_gate || t == L->sh_up || t == L->sh_down));
    b += plan_tensor_bytes(f, t, dq, w4);
  }
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  if (g->sliding[l])
    b += (uint64_t)lanes * (uint64_t)f->ring * row;
  else
  {
    const uint64_t key = (uint64_t)g->ix_dim * F;
    b += (uint64_t)kv_pages * KV_PAGE_TOKENS * row +
         (uint64_t)kv_pages * (KV_PAGE_TOKENS / (uint32_t)g->ix_pool) * key + (uint64_t)lanes * (uint64_t)f->kring * key;
  }
  return b;
}

static bool split_with_slack(uint32_t n_layers, const uint64_t *lbytes, uint32_t ng, uint64_t *vram,
                             const uint64_t *fixed, const double *bw, uint64_t slack, uint32_t *layer_lo,
                             uint32_t *layer_hi)
{
  uint64_t total_layers = 0, total_avail = 0;
  for (uint32_t l = 0; l < n_layers; l++)
    total_layers += lbytes[l];
  for (uint32_t d = 0; d < ng; d++)
    total_avail += vram[d] > fixed[d] ? vram[d] - fixed[d] : 0;
  if (total_avail < total_layers)
  {
    const uint64_t deficit = total_layers - total_avail + slack * ng;
    for (uint32_t d = 0; d < ng; d++)
    {
      const uint64_t a = vram[d] > fixed[d] ? vram[d] - fixed[d] : 0;
      const uint64_t add =
          total_avail ? (uint64_t)((__uint128_t)deficit * a / total_avail) + slack : deficit / ng + slack;
      vram[d] += add;
    }
  }
  bool ok = mem_gpu_layer_split(n_layers, lbytes, ng, vram, fixed, bw, layer_lo, layer_hi);
  for (int retry = 0; !ok && retry < 4; retry++)
  {
    for (uint32_t d = 0; d < ng; d++)
      vram[d] += slack;
    ok = mem_gpu_layer_split(n_layers, lbytes, ng, vram, fixed, bw, layer_lo, layer_hi);
  }
  return ok;
}

bool hy4_mgpu_plan(const Hy4Forward *f, const Hy4Options *o, uint32_t kv_pages, uint32_t layer_lo[OSMOS_MAX_GPUS],
                   uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t ng = o->n_devices;
  if (ng < 2u || ng > OSMOS_MAX_GPUS)
    return osmos_fail(err, "hy4: invalid multi-GPU count %u", ng);
  if (g->n_layers < (int)ng)
    return osmos_fail(err, "hy4: model has %d layers, fewer than %u requested GPUs", g->n_layers, ng);

  const uint32_t nl = f->lanes ? f->lanes : 1u;
  uint64_t lbytes[HY4_MAX_LAYERS];
  uint64_t max_layer = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    lbytes[l] = layer_total_bytes(f, l, kv_pages, nl);
    if (lbytes[l] > max_layer)
      max_layer = lbytes[l];
  }

  const uint64_t emb_b = f->w->embed ? f->w->embed->bytes : 0;
  const uint64_t out_b = output_bytes_est(f);
  const uint64_t log_b = (uint64_t)f->logit_rows * (uint64_t)g->n_vocab * F;
  const uint64_t scr_mb = f->chunk_tokens > 2048u ? 1408ull : 1280ull;
  const uint64_t stage_scr = (scr_mb << 20) + FIT_HEADROOM;
  uint64_t vram[OSMOS_MAX_GPUS], fixed[OSMOS_MAX_GPUS], vram_orig[OSMOS_MAX_GPUS];
  double bw[OSMOS_MAX_GPUS];
  for (uint32_t d = 0; d < ng; d++)
  {
    GpuDeviceInfo info;
    if (!gpu_device_info(o->devices[d], &info))
      return osmos_fail(err, "hy4: GPU device %d not available", o->devices[d]);
    vram_orig[d] = vram[d] = info.free_bytes;
    bw[d] = info.bw_gbps > 0.0 ? info.bw_gbps : 1.0;
    uint64_t fx = stage_scr;
    if (d == 0u)
      fx += emb_b + out_b + log_b;
    if (d + 1u == ng && o->dfly)
      fx += HY4_DFLY_VRAM_EST + emb_b + out_b;
    if (fx >= vram[d])
      fx = vram[d] / 4u;
    fixed[d] = fx;
  }

  const uint64_t slack = max_layer > (256ull << 20) ? max_layer : (256ull << 20);
  if (!split_with_slack((uint32_t)g->n_layers, lbytes, ng, vram, fixed, bw, slack, layer_lo, layer_hi))
    return osmos_fail(err, "hy4: could not partition %d layers across %u GPUs", g->n_layers, ng);

  /* DFly2 / DFly2.1 attends directly to target sparse layers {25,29,33,37,41}: keep all of them on the last stage */
  if (o->dfly)
  {
    int min_t = HY4_DFLY_TARGETS[0];
    for (int i = 1; i < HY4_DFLY_LAYERS; i++)
      if (HY4_DFLY_TARGETS[i] < min_t)
        min_t = HY4_DFLY_TARGETS[i];
    if (min_t >= g->n_layers)
      return osmos_fail(err, "hy4: DFly2 target layer %d past model layers %d", min_t, g->n_layers);
    if (layer_lo[ng - 1u] > (uint32_t)min_t)
    {
      if (min_t < (int)(ng - 1u))
        return osmos_fail(err, "hy4: DFly2 requires target layers >= %d on the last GPU (too many GPUs: %u)", min_t,
                          ng);
      if (ng == 2u)
        layer_hi[0] = (uint32_t)min_t, layer_lo[1] = (uint32_t)min_t;
      else
      {
        uint64_t vsub[OSMOS_MAX_GPUS];
        memcpy(vsub, vram_orig, sizeof vsub);
        if (!split_with_slack((uint32_t)min_t, lbytes, ng - 1u, vsub, fixed, bw, slack, layer_lo, layer_hi))
          return osmos_fail(err, "hy4: could not partition layers 0..%d before DFly2 stage across %u GPUs", min_t - 1,
                            ng - 1u);
        layer_lo[ng - 1u] = (uint32_t)min_t;
        layer_hi[ng - 1u] = (uint32_t)g->n_layers;
      }
    }
  }

  for (uint32_t d = 0; d < ng; d++)
    if (layer_lo[d] >= layer_hi[d])
      return osmos_fail(err, "hy4: GPU %d received empty layer range (too many GPUs for model)", o->devices[d]);
  return true;
}

bool hy4_mgpu_create_stages(Hy4Forward *f, const int *fds, const Hy4Options *o, const uint32_t layer_lo[OSMOS_MAX_GPUS],
                            const uint32_t layer_hi[OSMOS_MAX_GPUS], char err[OSMOS_ERR])
{
  const Hy4Geometry *g = &f->w->geo;
  const uint64_t bounce_b = (uint64_t)f->max_tokens * (uint64_t)g->hc * (uint64_t)g->n_embd * F;
  const uint64_t xn_bounce_b = (uint64_t)f->logit_rows * (uint64_t)g->n_embd * F;
  if (!gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_h, bounce_b) ||
      !gpu_bufs_host_portable(&f->bufs, f->ledger, &f->h_bounce_xn, xn_bounce_b))
    return gpu_fail_alloc(f->ledger, err, "hy4: pinned host memory refused (multi-GPU bounce buffers)");

  f->stages[0] = f;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    if (hipSetDevice(o->devices[d]) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "hy4: hipSetDevice(%d) failed", o->devices[d]);
    Hy4Forward *s = calloc(1, sizeof *s);
    if (!s)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (multi-GPU stage)");
    if (f->ledger)
    {
      if (!(s->stage_ledger = ledger_create(ledger_ram_kept(f->ledger), err)))
        return free(s), (void)hipSetDevice(f->device_id), false;
      ledger_share_ram(s->stage_ledger, f->ledger);
    }
    f->stages[d] = s;
    hy4_stage_init_fields(s, f, f->w, o, s->stage_ledger, o->devices[d], (int)layer_lo[d], (int)layer_hi[d], false,
                          d + 1u == f->n_stages);
    s->eg_row_bytes = f->eg_row_bytes;
    if (!hy4_stage_build_resident(s, fds, o, err))
      return (void)hipSetDevice(f->device_id), false;
  }
  (void)hipSetDevice(f->device_id);
  if (f->n_stages == 2u)
  {
    f->pipe = hy4_pipe_worker_create(f, err);
    if (!f->pipe)
      return false;
  }
  return true;
}

void hy4_mgpu_destroy_stages(Hy4Forward *f)
{
  if (!f || f->n_stages <= 1u)
    return;
  hy4_pipe_worker_destroy(f->pipe);
  f->pipe = NULL;
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Hy4Forward *s = f->stages[d];
    if (!s)
      continue;
    if (f->pf.on > 1)
      for (int k = 0; k < 28; k++)
        f->pf.part_s[k] += s->pf.part_s[k];
    (void)hipSetDevice(s->device_id);
    hy4_stage_destroy_body(s);
    ledger_destroy(s->stage_ledger);
    free(s);
    f->stages[d] = NULL;
  }
  (void)hipSetDevice(f->device_id);
}

bool hy4_mgpu_drain_all(const Hy4Forward *f)
{
  if (!f)
    return true;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  MgpuStageStream st[OSMOS_MAX_GPUS];
  uint32_t cnt = 0;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Hy4Forward *s = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (s && s->st)
      st[cnt++] = (MgpuStageStream){s->device_id, s->st, s->copy_st};
  }
  return mgpu_drain_all(st, cnt);
}

const Hy4Forward *hy4_mgpu_stage_for_layer(const Hy4Forward *f, int l, uint32_t *idx_out)
{
  if (!f || f->n_stages <= 1u)
  {
    if (idx_out)
      *idx_out = 0u;
    return f;
  }
  for (uint32_t d = 0; d < f->n_stages; d++)
  {
    const Hy4Forward *s = f->stages[d];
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

bool hy4_mgpu_seq_create(Hy4Forward *f, Hy4Seq *s, char err[OSMOS_ERR])
{
  s->stage_seq[0] = s;
  if (f->n_stages <= 1u)
    return true;
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t max_pg = kv_pages_for(f->max_ctx, KV_PAGE_TOKENS);
  const uint64_t row = hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, f->kv8);
  const uint64_t sw_each = gpu_arena_align((uint64_t)f->ring * row);
  const uint64_t sp_each = gpu_arena_align((uint64_t)f->kring * (uint64_t)g->ix_dim * F);
  for (uint32_t d = 1; d < f->n_stages; d++)
  {
    Hy4Forward *st = f->stages[d];
    if (hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "hy4: hipSetDevice(%d) failed", st->device_id);
    Hy4Seq *ss = calloc(1, sizeof *ss);
    if (!ss)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "out of memory (stage sequence)");
    ss->f = st, ss->bufs.ledger = st->ledger;
    s->stage_seq[d] = ss;
    uint64_t n_sw = 0, n_sp = 0;
    for (int l = st->layer_lo; l < st->layer_hi; l++)
      if (g->sliding[l])
        n_sw++;
      else
        n_sp++;
    bool ok = true;
    if (n_sp)
      ok = hy4_alloc(&ss->bufs, &ss->kv.d_pages, (uint64_t)(max_pg ? max_pg : 1u) * sizeof(int32_t));
    if (ok && n_sw)
      ok = hy4_alloc(&ss->bufs, &ss->sw_slab, n_sw * sw_each);
    if (ok && n_sp)
      ok = hy4_alloc(&ss->bufs, &ss->sp_slab, n_sp * sp_each);
    if (ok)
    {
      uint64_t isw = 0, isp = 0;
      for (int l = st->layer_lo; l < st->layer_hi; l++)
        if (g->sliding[l])
          ss->cache[l] = ss->sw_slab + (isw++) * sw_each;
        else
          ss->keys[l] = (float *)(ss->sp_slab + (isp++) * sp_each);
    }
    if (ok && st->dfly)
    {
      const uint64_t top = (uint64_t)(g->ix_topk / g->ix_pool);
      const uint64_t b_sel = gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * top * 4);
      const uint64_t b_dn = gpu_arena_align((uint64_t)HY4_DFLY_LAYERS * HY4_DFLY_KEEP * 4);
      const uint64_t b_hid = gpu_arena_align((uint64_t)HY4_DFLY_KEEP * (uint64_t)g->n_embd * F);
      ok = hy4_alloc(&ss->bufs, &ss->df_slab, b_sel + b_dn + b_hid);
      if (ok)
        ss->dsel = (int32_t *)ss->df_slab, ss->dn = (int32_t *)(ss->df_slab + b_sel),
        ss->dhid = (float *)(ss->df_slab + b_sel + b_dn);
    }
    if (!ok)
      return (void)hipSetDevice(f->device_id),
             gpu_fail_alloc(st->ledger, err, "hy4: GPU memory refused (multi-GPU sequence state)");
  }
  (void)hipSetDevice(f->device_id);
  return true;
}

void hy4_mgpu_seq_destroy(Hy4Seq *s)
{
  if (!s || !s->f || s->f->n_stages <= 1u)
    return;
  for (uint32_t d = 1; d < s->f->n_stages; d++)
  {
    Hy4Seq *ss = s->stage_seq[d];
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

bool hy4_mgpu_step(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, uint32_t kept, bool read,
                   char err[OSMOS_ERR])
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc;
  const size_t h_bytes = (size_t)n * hc * D * F;
  const bool dense_kept = kept == n;
  bool ok = true;
  bool last_dot_ready = false;
  Hy4Run srun[HY4_MAX_RUNS];

  for (uint32_t d = 1; ok && d < f->n_stages; d++)
  {
    Hy4Forward *prev = f->stages[d - 1u];
    Hy4Forward *cur = f->stages[d];
    ok = hipMemcpyAsync(f->h_bounce_h, prev->h, h_bytes, hipMemcpyDeviceToHost, (hipStream_t)prev->st) == hipSuccess &&
         gpu_stream_wait(prev->wait_ev, prev->st, !read);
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
      ok = osmos_fail(err, "hy4: hipSetDevice(%d) failed", cur->device_id);
      break;
    }
    if (!overflow_settle(&cur->ovf, err))
    {
      ok = false;
      break;
    }
    memcpy(cur->pin_pos, f->pin_pos, (size_t)n * 4);
    for (uint32_t r = 0; r < runs; r++)
    {
      const Hy4Seq *s0 = run[r].s;
      Hy4Seq *sd = s0->stage_seq[d];
      srun[r] = (Hy4Run){sd, run[r].off, run[r].len};
      if (sd->kv.d_pages && s0->kv.n_pages > 0 && s0->kv.n_pages != sd->kv_synced)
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
    }
    ok = ok && hipMemcpyAsync(cur->h, f->h_bounce_h, h_bytes, hipMemcpyHostToDevice, (hipStream_t)cur->st) == hipSuccess;
    ok = ok && hy4_moe_prime_step(cur, n, read);
    cur->pf.read = read;
    bool dot_ready = false;
    for (int l = cur->layer_lo; ok && l < cur->layer_hi; l++)
    {
      const float *next_fn = NULL;
      uint32_t next_rows = 0;
      if (!f->tap)
      {
        if (l + 1 < cur->layer_hi)
        {
          if (!g->engram[l + 1])
            next_fn = cur->fn_attn[l + 1], next_rows = 2 * hc;
        }
        else if (cur->is_last && dense_kept && kept)
          next_fn = cur->fn_out, next_rows = hc;
      }
      ok = hy4_layer(cur, srun, runs, n, l, read, dot_ready, next_fn, next_rows);
      dot_ready = next_fn != NULL;
      if (ok && f->tap && (ok = gpu_stream_drain(cur->st)))
        f->tap(f->tap_arg, l, cur->h, n, hc, D);
    }
    if (cur->is_last)
      last_dot_ready = dot_ready;
  }

  /* Final iHC + output_norm + DFly2/DFly2.1 hidden snapshot run locally on the last stage, bouncing only [kept, D] */
  if (ok && !f->pin_flags[0] && !f->pin_flags[1])
  {
    Hy4Forward *last = f->stages[f->n_stages - 1u];
    if (kept && !dense_kept)
      for (uint32_t row = 0; ok && row < n; row++)
        if (f->slot[row] >= 0)
          ok = hipMemcpyAsync(last->hx + (uint64_t)f->slot[row] * hc * D, last->h + (uint64_t)row * hc * D,
                              (uint64_t)hc * D * F, hipMemcpyDeviceToDevice, (hipStream_t)last->st) == hipSuccess;
    ok = ok && (!kept || (last_dot_ready && dense_kept
                              ? hy4_hc_pre_from_dot(last->h, hy4_fv(last, last->w->out_hc_scale),
                                                    hy4_fv(last, last->w->out_hc_base), hc, hc, D, g->rms_eps,
                                                    g->hc_eps, g->hc_magnitude, hy4_fv(last, last->w->output_norm),
                                                    kept, last->xn, NULL, last->hcs, last->st)
                              : hy4_hc_pre(dense_kept ? last->h : last->hx, last->fn_out,
                                           hy4_fv(last, last->w->out_hc_scale), hy4_fv(last, last->w->out_hc_base), hc,
                                           hc, D, g->rms_eps, g->hc_eps, g->hc_magnitude,
                                           hy4_fv(last, last->w->output_norm), kept, last->xn, NULL, last->hcs,
                                           last->st)));
    if (ok && last->dfly)
    {
      Hy4DflySnapHidRun hsnaps[HY4_MAX_RUNS];
      uint32_t nh = 0;
      for (uint32_t r = 0; r < runs; r++)
      {
        const uint32_t len = run[r].len, keep = len < HY4_DFLY_KEEP ? len : HY4_DFLY_KEEP;
        bool any = false;
        Hy4DflySnapHidRun hr = {.dst = srun[r].s->dhid, .src = last->xn, .keep = keep};
        for (uint32_t i = 0; i < keep; i++)
        {
          const int32_t sl = f->slot[run[r].off + len - keep + i];
          run[r].s->dhid_ok[i] = sl >= 0;
          hr.slots[i] = sl;
          if (sl >= 0)
            any = true;
        }
        if (any)
          hsnaps[nh++] = hr;
      }
      if (nh)
        ok = hy4_dfly_snap_hid_runs(hsnaps, nh, D, last->st);
    }
    if (ok && kept)
      ok = hipMemcpyAsync(f->h_bounce_h, last->xn, (size_t)kept * D * F, hipMemcpyDeviceToHost,
                          (hipStream_t)last->st) == hipSuccess;
    ok = ok && gpu_stream_wait(last->wait_ev, last->st, !read);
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
  if (ok && !f->pin_flags[0] && !f->pin_flags[1] && kept)
    ok = hipMemcpyAsync(f->xn, f->h_bounce_h, (size_t)kept * D * F, hipMemcpyHostToDevice, (hipStream_t)f->st) ==
         hipSuccess;
  return ok;
}

/* 2-GPU causal micro-batch pipelined prefill: splits read steps into causal chunks <= chunk_tokens while a persistent
   stage-1 host worker drives GPU 1 concurrently with GPU 0. Engram rows for all layers are preloaded once into pinned
   eg_stage (read-only during pipeline), and DFly2/DFly2.1 trailing snapshots are protected at chunk cuts. 0-ULP exact. */
bool hy4_mgpu_step_piped(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, uint32_t kept,
                         const int32_t *tokens, char err[OSMOS_ERR])
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc;
  struct Hy4PipeWorker *w = f->pipe;
  Hy4Forward *st1 = f->stages[1];

  const uint32_t cap = f->chunk_tokens;
  const uint32_t min_k = (n + cap - 1u) / cap;
  const uint32_t want_k = min_k < 2u ? 2u : min_k;
  const uint32_t base = ((n / want_k + MM_TILE - 1u) / MM_TILE) * MM_TILE;
  const uint32_t step = base > cap ? cap : (base ? base : (n < cap ? n : cap));

  Hy4PipeChunk ch[HY4_PIPE_MAX_CHUNKS];
  uint32_t n_chunks = 0, cur = 0;
  while (cur < n && n_chunks < HY4_PIPE_MAX_CHUNKS)
  {
    const uint32_t rem = n - cur;
    uint32_t m = rem <= step ? rem : step;
    if (st1->dfly && cur + m < n)
    {
      /* Never leave a run's trailing chunk shorter than min(run[r].len, HY4_DFLY_KEEP) so DFly2 snapshots match 1-GPU */
      const uint32_t cut = cur + m;
      for (uint32_t r = 0; r < runs; r++)
      {
        const uint32_t r_end = run[r].off + run[r].len;
        if (run[r].off < cut && cut < r_end)
        {
          const uint32_t keep = run[r].len < HY4_DFLY_KEEP ? run[r].len : HY4_DFLY_KEEP;
          if (r_end - cut < keep)
          {
            if (r_end - cur <= cap)
              m = r_end - cur;
            else if (r_end - keep > cur)
              m = (r_end - keep) - cur;
          }
          break;
        }
      }
    }
    Hy4PipeChunk *c = &ch[n_chunks];
    memset(c, 0, sizeof *c);
    c->off = cur, c->len = m;
    for (uint32_t i = 0; i < m; i++)
    {
      const int32_t sl = f->slot[cur + i];
      if (sl >= 0)
      {
        if (c->kept == 0u)
          c->kept_slot0 = (uint32_t)sl;
        c->kept++;
      }
    }
    c->dense_kept = c->kept == m;
    for (uint32_t r = 0; r < runs; r++)
    {
      const uint32_t a = run[r].off > cur ? run[r].off : cur;
      const uint32_t e = run[r].off + run[r].len < cur + m ? run[r].off + run[r].len : cur + m;
      if (a >= e)
        continue;
      const uint32_t consumed = a - run[r].off;
      const uint32_t sr = c->n_seqs++;
      c->seq_idx[sr] = r;
      c->tok_off[sr] = a - cur;
      c->tok_len[sr] = e - a;
      c->pos0[sr] = run[r].s->pos + (int32_t)consumed;
      c->is_run_end[sr] = (e == run[r].off + run[r].len);
    }
    cur += m, n_chunks++;
  }
  if (cur < n)
    return osmos_fail(err, "hy4: pipeline chunk count exceeded HY4_PIPE_MAX_CHUNKS");

  /* Kick off minimal chunk-0 Engram read asynchronously; remaining Engram rows load in background behind GPU 0 chunk 0
     and settle right before signaling w->produced = 1 so eg_stage is immutable read-only once GPU 1 starts. */
  const bool has_eg = g->n_engram > 0 && f->eg != NULL;
  uint32_t e_gpu0 = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (g->engram[l])
      e_gpu0++;
  if (has_eg)
  {
    const uint64_t cols = (uint64_t)engram_cols(f->eg);
    const uint64_t one = (uint64_t)n * cols;
    const uint64_t total = (uint64_t)g->n_engram * one;
    const uint64_t first_rows = e_gpu0 == 0u ? total : (e_gpu0 == 1u ? (uint64_t)ch[0].len * cols : one);
    if (!rowstream_issue(&f->eg_rs, 0, (uint32_t)first_rows, f->eg_row_bytes))
      return false;
  }

  /* Dispatch step metadata to stage-1 worker before launching chunk 0 on GPU 0 */
  pthread_mutex_lock(&w->mu);
  w->run = run;
  w->runs = runs;
  w->n_tokens = n;
  w->n_chunks = n_chunks;
  memcpy(w->ch, ch, n_chunks * sizeof ch[0]);
  w->produced = 0u;
  w->abort = false;
  w->done = false;
  w->ok = true;
  w->active = true;
  pthread_cond_signal(&w->cv);
  pthread_mutex_unlock(&w->mu);

  Hy4Run srun0[HY4_MAX_RUNS];
  bool ok = true;
  for (uint32_t c = 0; ok && c < n_chunks; c++)
  {
    const Hy4PipeChunk *cc = &ch[c];
    const size_t h_bytes = (size_t)cc->len * hc * D * F;
    hy4_pipe_fill_ctrl(f, 0u, run, cc, tokens, srun0);
    f->eg_preloaded = f->eg_stage;
    f->eg_stride_n = n;
    f->eg_tok_off = cc->off;
    f->eg_pipe_c0 = (c == 0u && has_eg && e_gpu0 > 0u);
    f->eg_pipe_e0_end = e_gpu0;
    double t0 = f->pf.on > 1 ? osmos_now_s() : 0;
    ok = hy4_embed(f, cc->len);
    if (ok && f->pf.on > 1 && f->pf.on > 2)
      ok = gpu_stream_drain((void *)f->st), f->pf.part_s[6] += osmos_now_s() - t0;
    ok = ok && hy4_moe_prime_step(f, cc->len, true);
    bool dot_ready = false;
    for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
    {
      const float *next_fn = NULL;
      uint32_t next_rows = 0;
      if (l + 1 < f->layer_hi && !g->engram[l + 1])
        next_fn = f->fn_attn[l + 1], next_rows = 2 * hc;
      ok = hy4_layer(f, srun0, cc->n_seqs, cc->len, l, true, dot_ready, next_fn, next_rows);
      dot_ready = next_fn != NULL;
    }
    ok = ok &&
         hipMemcpyAsync(f->h_bounce_h + (uint64_t)cc->off * hc * D, f->h, h_bytes, hipMemcpyDeviceToHost,
                        (hipStream_t)f->st) == hipSuccess &&
         gpu_stream_wait(f->wait_ev, f->st, false);
    if (ok && f->ex.mem)
      membrane_end(f->ex.mem);
    if (c == 0u && has_eg)
    {
      f->eg_pipe_c0 = false;
      ok = rowstream_wait(&f->eg_rs) && ok;
    }
    if (!ok || f->pin_flags[0] || f->pin_flags[1])
    {
      hy4_moe_abort_stage(f);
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
  f->eg_preloaded = NULL;
  f->eg_stride_n = 0;
  f->eg_tok_off = 0;
  f->eg_pipe_c0 = false;
  f->eg_pipe_e0_end = 0;

  /* Wait for stage-1 worker to finish (or unwind on abort) before reading flags or bounce output */
  pthread_mutex_lock(&w->mu);
  while (!w->done)
    pthread_cond_wait(&w->cv, &w->mu);
  const bool w_ok = w->ok;
  pthread_mutex_unlock(&w->mu);

  if (st1->pin_flags[0])
    f->pin_flags[0] = st1->pin_flags[0];
  if (st1->pin_flags[1])
    f->pin_flags[1] = st1->pin_flags[1];
  if (!w_ok)
  {
    if (err && !*err && w->err[0])
      osmos_fail(err, "%s", w->err);
    ok = false;
  }
  (void)hipSetDevice(f->device_id);
  if (ok && !f->pin_flags[0] && !f->pin_flags[1])
  {
    if (f->ex.mem)
      membrane_end(f->ex.mem);
    if (st1->ex.mem)
      membrane_end(st1->ex.mem);
    if (kept)
      ok = hipMemcpyAsync(f->xn, f->h_bounce_xn, (size_t)kept * D * F, hipMemcpyHostToDevice, (hipStream_t)f->st) ==
           hipSuccess;
  }
  return ok;
}
