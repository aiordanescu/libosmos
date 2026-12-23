/* Inkling-2 forward lifecycle (osmos/ink2/forward.h): create, destroy, stats, picks, and profile timer */
#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/upload.h"
#include "osmos/mem/experts.h"
#include "osmos/model/qtype.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"

static const char *const kPfName[PF_N] = {"inputs",         "attn sliding",  "attn full",     "mid",           "moe",
                                          "  of it waits", "  of it router", "  of it kernels", "head"};

double ink2_pf_now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

void ink2_pf(Ink2Forward *f, int b)
{
  if (!f->pf.on)
    return;
  (void)hipDeviceSynchronize();
  const double t = ink2_pf_now();
  if (b >= 0)
    f->pf.step[b] += t - f->pf.at;
  f->pf.at = t;
}

Ink2Forward *ink2_forward_create(const Ink2Weights *w, const Ink2Options *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !o || !o->max_ctx || !o->max_tokens)
    return osmos_fail(err, "no weights, or max_ctx / max_tokens 0"), NULL;
  if (o->max_ctx > (uint32_t)INT_MAX)
    return osmos_fail(err, "max_ctx past INT32_MAX"), NULL;
  if (o->max_tokens > MM_X16_ROWS_MAX)
    return osmos_fail(err, "max_tokens past MM_X16_ROWS_MAX"), NULL;
  if (o->mtp && o->dflash)
    return osmos_fail(err, "ink2: both mtp and dflash drafters set"), NULL;
  if (o->int4 && o->no_int8)
    return osmos_fail(err, "ink2: --int4 cannot be combined with --no-int8"), NULL;
  Ink2Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->ledger = o->ledger;
  f->pf.on = o->profile;
  f->no_int8 = o->no_int8;
  f->int4 = o->int4;
  f->int4_dense = o->int4_dense;
  f->dq_mode = o->dense_quant;
  f->dq_calib = o->calib;
  f->has_calib = o->calib != NULL;
  f->calib_hash = o->calib ? o->calib->identity : 0;
  f->bf16_mm = w->layer[0].q && ink2_type(w->layer[0].q) == QTYPE_BF16;
  f->w = w;
  f->v8 = o->values_q8;
  f->max_ctx = o->max_ctx;
  f->max_tokens = o->max_tokens;
  f->vocab = (uint32_t)w->geo.n_vocab;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  f->maxb = (uint32_t)((w->geo.n_layers + w->geo.res_block - 1) / w->geo.res_block);
  f->mtp = o->mtp;
  f->df = o->dflash;

  const Ink2Geometry *g = &w->geo;
  const uint32_t C = (uint32_t)g->n_embd, F = (uint32_t)g->ff_exp;
  const bool q8_dims = !f->no_int8 && C % 32 == 0 && F % 32 == 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Ink2Layer *L = &w->layer[l];
    if (!ink2_mm_takes(f, L->exp_gate->type, F, C) || !ink2_mm_takes(f, L->exp_up->type, F, C) ||
        !ink2_mm_takes(f, L->exp_down->type, C, F))
      return osmos_fail(err, "an expert tensor of a type or shape mm has no kernel for"),
             ink2_forward_destroy(f), NULL;
    if (q8_dims && L->exp_gate->type == L->exp_up->type && q8_takes(L->exp_gate->type) && q8_takes(L->exp_down->type))
      f->q8_ok[l] = true, f->q8_any = true;
  }
  if (!ink2_upload(f, err))
    return f->dq_calib = NULL, ink2_forward_destroy(f), NULL;
  f->dq_calib = NULL;
  f->ctrl_down_all_mm = g->loop.passes > 0;
  for (int l = g->loop.start; f->ctrl_down_all_mm && l < g->loop.end; l++)
    for (int c = 0; f->ctrl_down_all_mm && c < INK2_CTRLS; c++)
    {
      const GgufTensor *cd = w->layer[l].ctrl_down[c];
      f->ctrl_down_all_mm = ink2_mm_takes(f, ink2_mat_type(f, cd), (uint32_t)cd->dims[1], (uint32_t)cd->dims[0]);
    }

  if (!ink2_buffers(f, err) ||
      !ink2_kv_pool_make(f, o->kv_tokens ? o->kv_tokens : o->max_ctx, err))
    return ink2_forward_destroy(f), NULL;
  if (!(f->wait_ev = gpu_event_create()))
    return osmos_fail(err, "the wait event not made"), ink2_forward_destroy(f), NULL;
  if (f->mtp && !ink2_mtp_up(f, err))
    return ink2_forward_destroy(f), NULL;
  if (f->df && !ink2_df_make(f, err))
    return ink2_forward_destroy(f), NULL;
  if (o->adapter && (o->adapter->n_embd != g->n_embd || o->adapter->n_layers != g->n_layers))
    return osmos_fail(err, "adapter dimensions (%d x %d) mismatch model (%d x %d)", o->adapter->n_embd,
                      o->adapter->n_layers, g->n_embd, g->n_layers),
           ink2_forward_destroy(f), NULL;
  if (!osmos_adapter_gpu_upload(o->adapter, &o->adapter_ov, f->ledger, &f->ad, err))
    return ink2_forward_destroy(f), NULL;

  const uint64_t bufs_pre_exp = f->bufs.bytes;
  f->fixed_bytes = f->bufs.bytes + f->dense_bytes + f->ad.bytes +
                   (f->df ? gpu_table_bytes(f->df->model, f->df_dev, NULL) + f->df_buf.bufs.bytes : 0);
  const uint64_t budget = o->budget == FIT_BUDGET_NOW ? experts_fit_now(f->ledger, f->fixed_bytes) : o->budget;
  if (!ink2_experts(f, o->room, budget, o->picks, err) || !ink2_whole_tables(f, err) ||
      !ink2_stream_bufs_make(f, err) || !ink2_room_left(f, "the forward", err))
    return ink2_forward_destroy(f), NULL;
  if (f->w4a4_experts)
  {
    f->fixed_bytes += f->w4_ex.bytes;
    f->q8_any = false;
    memset(f->q8_ok, 0, sizeof f->q8_ok);
  }
  f->fixed_bytes += f->bufs.bytes - bufs_pre_exp;
  if (!f->whole && !(f->picks = calloc((size_t)g->n_layers * (size_t)g->n_experts, sizeof *f->picks)))
    return osmos_fail(err, "out of memory"), ink2_forward_destroy(f), NULL;
  f->identity = ink2_compute_identity(f);
  return f;
}

void ink2_forward_destroy(Ink2Forward *f)
{
  if (!f)
    return;
  for (int k = 0; f->pf.on && k < 2; k++)
  {
    double all = 0;
    for (int b = 0; b < PF_N; b++)
      all += b == PF_WAIT || b == PF_ROUTE || b == PF_XK ? 0 : f->pf.total[k][b];
    if (!f->pf.steps[k])
      continue;
    fprintf(stderr, "ink2 profile (%s steps): %llu steps, %llu tokens, %.3f s\n", k ? "prompt" : "decode",
            (unsigned long long)f->pf.steps[k], (unsigned long long)f->pf.tokens[k], all);
    for (int b = 0; b < PF_N; b++)
      fprintf(stderr, "  %-13s %8.2f ms a step  %5.1f%%\n", kPfName[b], 1e3 * f->pf.total[k][b] / (double)f->pf.steps[k],
              all > 0.0 ? 100.0 * f->pf.total[k][b] / all : 0.0);
  }
  if (f->pf.on && (f->pf.steps[0] || f->pf.steps[1]) && f->mem)
  {
    MembraneStats ms;
    membrane_stats(f->mem, &ms);
    fprintf(stderr,
            "  membrane (all steps): %llu picks not in memory, %llu of them guessed; %llu guesses read; waits "
            "%llu unguessed %.1f s, %llu guessed %.1f s\n",
            (unsigned long long)ms.streamed, (unsigned long long)ms.guessed, (unsigned long long)ms.guess_read,
            (unsigned long long)ms.waits[0], ms.wait_ns[0] * 1e-9, (unsigned long long)ms.waits[1],
            ms.wait_ns[1] * 1e-9);
  }
  (void)hipDeviceSynchronize();
  gpu_event_destroy(f->wait_ev);
  gpu_event_destroy(f->md.ev);
  attn_core_destroy(f->attn[0]), attn_core_destroy(f->attn[1]);
  for (int l = 0; l < INK2_MTP_MAX_LAYERS; l++)
    attn_core_destroy(f->md.attn[l]);
  ink2_df_free(f);
  w4a4_experts_destroy(&f->w4_ex);
  membrane_destroy(f->mem);
  host_slots_destroy(f->slots), host_slots_destroy(f->stream);
  for (int i = 0; f->fds && i < f->w->model->n_files; i++)
    if (f->fds[i] >= 0)
      close(f->fds[i]);
  free(f->fds);
  for (int l = 0; l < INK2_MAX_LAYERS; l++)
    for (int k = 0; k < 3; k++)
      free(f->L[l].scale[k]);
  if (f->dense_dev)
    gpu_free_table(f->ledger, f->w->model, f->dense_dev, NULL), f->dense_dev = NULL;
  free(f->dq_m);
  free(f->w4_m);
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  gpu_bufs_free(&f->bufs);
  kv_pool_destroy(f->kv_pool);
  free(f->picks), free(f->picks_all), free(f->slot), free(f->m_at), free(f->m_by);
  free(f->m_build), free(f->m_ent), free(f->m_run), free(f->m_ex), free(f->m_cold);
  free(f->m_gidx), free(f->m_hidx);
  free(f);
}

uint64_t ink2_forward_bytes(const Ink2Forward *f) { return f ? f->fixed_bytes + f->pinned_bytes : 0; }
uint64_t ink2_forward_kv_bytes(const Ink2Forward *f) { return f ? f->kv_bytes : 0; }
uint32_t ink2_forward_kv_pages(const Ink2Forward *f) { return f ? kv_pool_total(f->kv_pool) : 0; }
uint32_t ink2_forward_kv_used(const Ink2Forward *f) { return f ? kv_pool_used(f->kv_pool) : 0; }
bool ink2_forward_kv_full(const Ink2Forward *f) { return f && f->kv_full; }

void ink2_forward_kv_shuffle(Ink2Forward *f, uint32_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, seed);
}

bool ink2_forward_whole(const Ink2Forward *f) { return f && f->whole; }
void ink2_forward_adapter_note(const Ink2Forward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}
float ink2_forward_resident_frac(const Ink2Forward *f)
{
  return !f ? 0.0f : (f->whole || !f->mem) ? 1.0f : membrane_resident_frac(f->mem);
}

const uint64_t *ink2_forward_picks(const Ink2Forward *f)
{
  if (!f)
    return NULL;
  if (!f->whole)
    return f->picks;
  if (!f->picks_d || !f->picks_all)
    return NULL;
  const size_t n = (size_t)f->w->geo.n_layers * (size_t)f->w->geo.n_experts;
  uint32_t *d = malloc(n * sizeof *d);
  if (!d || !gpu_stream_drain((void *)f->st) ||
      hipMemcpy(d, f->picks_d, n * sizeof *d, hipMemcpyDeviceToHost) != hipSuccess)
    return free(d), NULL;
  /* picks_d is monotonic from forward create; fold into 64-bit picks_all without mutating device counters */
  for (size_t u = 0; u < n; u++)
    f->picks_all[u] = (f->picks ? f->picks[u] : 0) + (uint64_t)d[u];
  free(d);
  return f->picks_all;
}

void ink2_forward_dq_note(const Ink2Forward *f, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  osmos_dq_note(f->dq_mode, f->dq_stats.n_q5k, f->dq_stats.n_q8, f->dq_stats.delta_bytes, f->dq_stats.calib_hits,
                f->has_calib, out, cap);
}

bool ink2_calib_register(const Ink2Forward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "ink2: invalid calibration register arguments");
  const Gguf *m = f->w->model;
  for (size_t i = 0; i < m->n_tensors; i++)
  {
    const GgufTensor *t = &m->tensors[i];
    if (!f->dense_dev || !f->dense_dev[i] || t->n_dims != 2 || t == f->w->embed || t->dims[0] > UINT32_MAX ||
        (f->w4_m && f->w4_m[i]))
      continue;
    if (!calib_tap_add_tensor(tap, t->name, f->dense_dev[i], (uint32_t)t->dims[0], err))
      return false;
  }
  return true;
}
