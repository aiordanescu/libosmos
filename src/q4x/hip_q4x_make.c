/* Qwen's forward made (osmos/q4x/forward.h): the build in order (hip_q4x_resident.c's parts), destroyed in reverse,
   its reads; a sequence's buffers made and freed */
#define _GNU_SOURCE /* O_DIRECT */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q8.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/membrane.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"
#include "osmos/model/qtype.h"
#include "q4x_impl.h"
#include "osmos/err.h"

#define F sizeof(float)

static bool df_takes_q4x(void *ctx, uint32_t type, uint32_t rows, uint32_t cols)
{
  const Q4xForward *f = ctx;
  const bool ok_t = mm_known(type) || (f->bf16_mm && type == QTYPE_BF16);
  return ok_t && mm_fits(type, rows, cols);
}

void q4x_stage_destroy_body(Q4xForward *f)
{
  if (!f)
    return;
  (void)hipDeviceSynchronize(); /* a failed step's kernels done: the experts' host memory is unmapped below */
  q4x_npu_destroy(f);            /* its imports of the buffers and weights first: freed below */
  q4x_recur_destroy(f);
  experts_destroy(&f->ex); /* its readers stopped, then its memory (VRAM slabs + pinned host slots) */
  w4a4_experts_destroy(&f->w4_ex);
  free((void *)f->h_tab);
  for (int i = 0; f->exp_fds && i < f->w->model->n_files; i++)
    if (f->exp_fds[i] >= 0)
      close(f->exp_fds[i]);
  free(f->exp_fds);
  free(f->h_ex), free(f->h_by), free(f->h_row), free(f->h_run), free(f->h_est), free(f->h_gidx);
  free(f->h_hidx), free(f->h_cnt), free(f->h_ent), free(f->moe_build);
  free(f->bf16r_m), free(f->bf16r_ov), free(f->bf16r_mtp);
  free(f->w4_m), free(f->w4_ov);
  free(f->dq_m), free(f->dq_ov);
  q4x_free_table(f, f->w->model, f->dev);
  if (f->w->table && f->tab_dev)
    q4x_free_table(f, f->w->table, f->tab_dev);
  if (f->w->overlay && f->ov_dev)
    q4x_free_table(f, f->w->overlay, f->ov_dev);
  if (f->mtp && f->mtp_dev)
    q4x_free_table(f, f->mtp->model, f->mtp_dev);
  if (f->df && f->df_dev)
    q4x_free_table(f, f->df->model, f->df_dev);
  df_buffers_free(&f->d);
  if (f->stream_ngram)
    free(f->b.pin_rows), f->b.pin_rows = NULL;
  free(f->b.slot);
  free(f->vspan), free(f->vtok), free(f->mspan);
#ifdef OSMOS_HAS_CUDA_GRAPHS
  for (uint32_t i = 0; i < f->n_graphs; i++)
    if (f->graphs[i].exec)
      (void)hipGraphExecDestroy((hipGraphExec_t)f->graphs[i].exec);
  f->n_graphs = 0;
#endif
  if (f->s0)
    (void)hipStreamDestroy(f->s0);
  if (f->s2)
    (void)hipStreamDestroy(f->s2);
  if (f->e_in)
    (void)hipEventDestroy(f->e_in);
  if (f->e_out)
    (void)hipEventDestroy(f->e_out);
  if (f->pin_free)
    (void)hipEventDestroy(f->pin_free);
  if (f->e_mix)
    (void)hipEventDestroy(f->e_mix);
  if (f->e_inj)
    (void)hipEventDestroy(f->e_inj);
  if (f->e_gates)
    (void)hipEventDestroy(f->e_gates);
  if (f->e_ix)
    (void)hipEventDestroy(f->e_ix);
  for (uint32_t i = 0; i < Q4X_PIPE_MAX_CHUNKS; i++)
    if (f->pipe_ev[i])
      (void)hipEventDestroy(f->pipe_ev[i]), f->pipe_ev[i] = NULL;
  if (f->wait_ev)
    gpu_event_destroy(f->wait_ev);
  if (f->ple_read)
    rowread_destroy(f->ple_read); /* (a pending step's rows waited for first) */
  if (f->ple_fd >= 0)
    close(f->ple_fd);
  free(f->ple_off);
  if (f->ple_copied)
    (void)hipEventDestroy(f->ple_copied);
  attn_core_destroy(f->attn);
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  gpu_bufs_free(&f->bufs); /* every GPU and pinned buffer the forward made (the step's, the KV pool's, the MTP head's,
                              the experts' table, the n-gram stage): from the record - the readers stopped above */
  kv_pool_destroy(f->kv_pool);
  free(f->sub_seq);
}

void q4x_forward_destroy(Q4xForward *f)
{
  if (!f)
    return;
  q4x_mgpu_destroy_stages(f);
  q4x_stage_destroy_body(f);
  free(f);
}

Q4xForward *q4x_forward_create(const Q4xWeights *w, const Q4xMtp *mtp, uint32_t max_ctx, uint32_t max_tokens,
                               char err[OSMOS_ERR])
{
  const Q4xOptions o = {.max_ctx = max_ctx, .max_tokens = max_tokens, .budget = FIT_BUDGET_NOW}; /* (fit now) */
  return q4x_forward_create_with(w, mtp, &o, err);
}

Q4xForward *q4x_forward_create_with(const Q4xWeights *w, const Q4xMtp *mtp, const Q4xOptions *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  const uint32_t max_ctx = o ? o->max_ctx : 0, max_tokens = o ? o->max_tokens : 0;
  if (!w || !o || !max_ctx || max_ctx > OPS_Q4X_MAX_KEYS || !max_tokens || max_tokens > max_ctx)
    return osmos_fail(err, "no weights, or a context past the dense attention's reach, or no tokens a step"), NULL;
  if (o->kv_tokens && o->kv_bytes)
    return osmos_fail(err, "kv_tokens and kv_bytes cannot both be set"), NULL;
  if (mtp && memcmp(&mtp->geo, &w->geo, sizeof w->geo) != 0)
    return osmos_fail(err, "an MTP head not of these weights"), NULL;
  if (o->npu && !(o->npu_share > 0.0f && o->npu_share < 1.0f))
    return osmos_fail(err, "the NPU: a directory and a share in (0, 1)"), NULL;
  if (o->int4 && o->no_int8)
    return osmos_fail(err, "q4x: --int4 cannot be combined with --no-int8"), NULL;
  if (o->int4 && o->npu)
    return osmos_fail(err, "q4x: --int4 cannot be combined with --npu"), NULL;
  if (o->n_devices >= 2u && o->recur.path)
    return osmos_fail(err, "q4x: --devices cannot be combined with --recur"), NULL;
  if (o->n_devices >= 2u && o->npu)
    return osmos_fail(err, "q4x: --devices cannot be combined with --npu"), NULL;
  if (o->adapter && (o->adapter->n_embd != w->geo.n_embd || o->adapter->n_layers != w->geo.n_layers))
    return osmos_fail(err, "q4x: an adapter made for other weights"), NULL;
  int dev0 = 0;
  if (o->n_devices >= 1u)
  {
    dev0 = o->devices[0];
    if (hipSetDevice(dev0) != hipSuccess)
      return osmos_fail(err, "q4x: hipSetDevice(%d) failed", dev0), NULL;
  }
  else
    (void)hipGetDevice(&dev0);
  Q4xForward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->w = w, f->mtp = mtp, f->max_ctx = max_ctx, f->max_tokens = max_tokens, f->stream_ngram = o->stream_ngram;
  f->logit_rows = o->logit_rows && o->logit_rows < max_tokens ? o->logit_rows : max_tokens;
  f->bf16_mm = w->output->type == QTYPE_BF16;
  f->int4 = o->int4;
  f->int4_dense = o->int4_dense;
  f->dq_mode = o->dense_quant;
  f->dq_calib = o->calib;
  f->has_calib = o->calib != NULL;
  f->calib_id = o->calib ? o->calib->identity : 0ull;
  f->lanes = o->lanes;
  f->no_int8 = o->no_int8;
  f->draft_depth = !o->no_draft_depth;
  f->vision = o->vision;
  f->ledger = o->ledger;
  if (f->ledger && !ledger_is_discrete(f->ledger))
    f->graphs_off = true;
  f->device_id = dev0;
  f->layer_lo = 0;
  f->layer_hi = w->geo.n_layers;
  f->is_primary = true;
  f->n_stages = 1u;
  f->stages[0] = f;
  const Q4xDflash *df = o->dflash;
  /* a drafter's: its geometry these weights' (q4x_dflash_create's checks), its codebooks the selector's Q8_0 */
  const bool df_ok = !df || (df->geo.n_embd == w->geo.n_embd && df->geo.n_vocab == w->geo.n_vocab &&
                             df->geo.valid_vocab == w->geo.n_vocab && !df->geo.confidence && df->geo.conv_group > 0 &&
                             df->sel_pred->type == QTYPE_Q8_0 && df->sel_succ->type == QTYPE_Q8_0 &&
                             (!o->n_taps || (o->tap_layers && o->n_taps == (uint32_t)df->geo.n_taps)));
  const int32_t *tl = df ? df->geo.taps : o->tap_layers; /* a drafter's taps: its own */
  const uint32_t nt = df ? (uint32_t)df->geo.n_taps : o->n_taps;
  bool taps_ok = df_ok && nt <= Q4X_MAX_TAPS && (!nt || tl);
  f->tap_feature = df ? df->geo.feature : Q4X_DF_FEATURE_MEAN; /* HC_MIXED: a layer after each tap's (q4x_tap_mixed) */
  for (uint32_t i = 0; taps_ok && i < nt; i++)
    taps_ok = tl[i] >= 0 && tl[i] < w->geo.n_layers - (f->tap_feature == Q4X_DF_FEATURE_HC_MIXED) &&
              (!i || tl[i] > tl[i - 1]) &&
              (!df || !o->n_taps || o->tap_layers[i] == tl[i]),
    f->tap_layer[i] = tl[i];
  f->n_taps = taps_ok ? nt : 0;
  f->df = taps_ok ? df : NULL;
  /* the window and the positions a rollback leaves seeded past the sequence (Q4X_SLOTS - 1 at most): theirs never a
     window's slot (a ring of the window alone: a rollback, then a shorter seed, reads dropped positions' keys as the
     window's oldest) */
  f->df_ring = df ? df_ring_size((uint32_t)df->geo.window, Q4X_SLOTS, max_ctx) : max_ctx;
  f->ple_fd = -1;
  if (hipStreamCreateWithFlags(&f->s0, 0) != hipSuccess ||
      hipStreamCreateWithFlags(&f->s2, hipStreamNonBlocking) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_in, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_out, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->pin_free, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_mix, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_inj, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_gates, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_ix, hipEventDisableTiming) != hipSuccess ||
      !(f->wait_ev = gpu_event_create()))
    return osmos_fail(err, "a stream or event refused"), q4x_forward_destroy(f), NULL;
  f->st = f->s0;
  if (!df_ok)
    return osmos_fail(err, "a drafter not of these weights, its codebooks not Q8_0, or its taps not tap_layers"),
           q4x_forward_destroy(f), NULL;
  if (!taps_ok)
    return osmos_fail(err, "tap layers past the model's, out of order, or more than Q4X_MAX_TAPS"), q4x_forward_destroy(f), NULL;
  if (f->df)
  {
    if (o->df_vocab && o->df_vocab < (uint32_t)f->df->geo.sel_top_k)
      return osmos_fail(err, "df_vocab smaller than the drafter's selector top-k"), q4x_forward_destroy(f), NULL;
    const uint32_t vv = (uint32_t)f->df->geo.valid_vocab;
    f->df_vocab = (o->df_vocab && o->df_vocab < vv) ? o->df_vocab : vv;
  }
  if (!(f->sub_seq = calloc(Q4X_MAX_RUNS, sizeof *f->sub_seq)))
    return osmos_fail(err, "out of memory"), q4x_forward_destroy(f), NULL;
  if (!q4x_rope((uint32_t)w->geo.rope_dim, (uint32_t)w->geo.rope_dim / 2, w->geo.rope_base, w->geo.native_ctx, max_ctx, Q4X_THETA_GGML, &f->rope))
    return osmos_fail(err, "no rotation for this context (q4x_rope: past 64 times the native)"), q4x_forward_destroy(f),
           NULL;
  if (f->vision && !q4x_vision(&w->geo, f->rope.axis))
    return osmos_fail(err, "vision: the model's rotation not interleaved M-RoPE's t, h and w, or its QSA block past the "
                           "positions' ring"),
           q4x_forward_destroy(f), NULL;
  /* a looped adapter: read and checked (its GPU part before the KV pool and the experts, which take what is left), its
     schedule's state slots the pool's and the sequences' */
  if (!q4x_recur_make(f, &o->recur, err))
    return q4x_forward_destroy(f), NULL;
  if (f->recur && o->npu)
    return osmos_fail(err, "recur: not beside the NPU (its experts' share not run under a looped core)"),
           q4x_forward_destroy(f), NULL;
  uint32_t kv_tokens = o->kv_tokens ? o->kv_tokens : max_ctx;
  uint32_t full_attn_slots = q4x_attn_slots(f);
  if (o->kv_bytes && !kv_tokens_from_bytes(o->kv_bytes, q4x_kv_page_bytes(&w->geo, mtp != NULL, full_attn_slots),
                                           &kv_tokens, err))
    return q4x_forward_destroy(f), NULL;
  uint32_t layer_lo[OSMOS_MAX_GPUS] = {0}, layer_hi[OSMOS_MAX_GPUS] = {(uint32_t)w->geo.n_layers};
  const uint32_t n_stages = o->n_devices >= 2u ? o->n_devices : 1u;
  if (n_stages > 1u)
  {
    const uint32_t kv_pages = kv_pages_for(kv_tokens, KV_PAGE_TOKENS);
    if (!q4x_mgpu_plan(f, o, kv_pages, layer_lo, layer_hi, err))
      return q4x_forward_destroy(f), NULL;
    f->layer_lo = (int)layer_lo[0];
    f->layer_hi = (int)layer_hi[0];
    f->n_stages = n_stages;
  }
  /* the weights' bytes - every file's tensors (but skipped/shadowed/membrane/unused inline MTP) - against the memory
     left, before any is read: a forward that cannot fit takes nothing */
  f->exp_units = q4x_weights_experts(w, NULL, NULL, 0) > 0;
  uint64_t weights = 0;
  for (size_t i = 0; i < w->model->n_tensors; i++)
    if (!q4x_skip_model(f, &w->model->tensors[i]))
      weights += gpu_tensor_bytes_dq(&w->model->tensors[i], q4x_dq_target(f, &w->model->tensors[i]));
  if (w->table && !f->stream_ngram)
    for (size_t i = 0; i < w->table->n_tensors; i++)
      weights += w->table->tensors[i].bytes;
  const GgufTensor *ov_skip = f->stream_ngram ? w->ple_table : NULL;
  if (w->overlay)
    for (size_t i = 0; i < w->overlay->n_tensors; i++)
      if (!q4x_skip_overlay(f, &w->overlay->tensors[i], ov_skip))
        weights += gpu_tensor_bytes_dq(&w->overlay->tensors[i], q4x_dq_target(f, &w->overlay->tensors[i]));
  if (mtp && mtp->model != w->model)
    for (size_t i = 0; i < mtp->model->n_tensors; i++)
      if (!q4x_skip_mtp(&mtp->model->tensors[i]))
        weights += mtp->model->tensors[i].bytes;
  if (f->df)
    for (size_t i = 0; i < f->df->model->n_tensors; i++)
      weights += f->df->model->tensors[i].bytes;
  if (w->layer[w->geo.ple_layer].ple_conv->type != QTYPE_F32)
    weights += gguf_values(w->layer[w->geo.ple_layer].ple_conv) * F;
  weights += q4x_mtp_head_bytes(f);
  const uint32_t attn_slots = q4x_attn_slots(f);
  const uint64_t kv_est = q4x_kv_pool_bytes(&w->geo, mtp != NULL, attn_slots, kv_tokens);
  if (!q4x_room_left_past(f, weights + kv_est, "the forward", err))
    return q4x_forward_destroy(f), NULL;
  if (!q4x_upload(f->ledger, f, w->model, w->overlay, NULL, &f->dev, err) ||
      (w->table && !f->stream_ngram && !q4x_upload(f->ledger, NULL, w->table, NULL, NULL, &f->tab_dev, err)) ||
      (w->overlay && !q4x_upload_overlay(f->ledger, f, w->overlay, ov_skip, &f->ov_dev, err)) ||
      !q4x_ple_conv(f, err) || !q4x_buffers(f, err) || !q4x_kv_pool_make(f, kv_tokens, err) ||
      (f->stream_ngram && !q4x_ple_stream(f, err)) ||
      (mtp && ((mtp->model != w->model && !q4x_upload_mtp(f->ledger, mtp->model, &f->mtp_dev, err)) ||
               !q4x_mtp_buffers(f, err))) ||
      (f->df && (!q4x_upload(f->ledger, NULL, f->df->model, NULL, NULL, &f->df_dev, err) || !q4x_df_buffers(f, err))) ||
      !q4x_repack_w4a4(f, err) || !q4x_build_mtp_head(f, err) || !q4x_repack_bf16r(f, err))
    return f->dq_calib = NULL, q4x_forward_destroy(f), NULL;
  f->dq_calib = NULL;
  /* the fixed part, counted (experts_plan's): the tables read, the records' buffers (incl. kv_pool) and recur - not
     the GPU's free memory before and after, which anything else moves */
  const uint64_t raw_fixed = gpu_table_bytes_dq(w->model, f->dev, NULL, f->dq_m) +
                             (w->table && f->tab_dev ? gpu_table_bytes(w->table, f->tab_dev, NULL) : 0) +
                             gpu_table_bytes_dq(w->overlay, f->ov_dev, NULL, f->dq_ov) +
                             (mtp && f->mtp_dev ? gpu_table_bytes(mtp->model, f->mtp_dev, NULL) : 0) +
                             (f->df ? gpu_table_bytes(f->df->model, f->df_dev, NULL) + f->d.bufs.bytes : 0) +
                             f->bufs.bytes + recur_device_bytes(f->recur) + rowread_cache_bytes(f->ple_read);
  f->fixed_bytes = (uint64_t)((int64_t)raw_fixed + f->w4_dense_delta);
  if (n_stages > 1u && !q4x_mgpu_create_stages(f, o, kv_tokens, layer_lo, layer_hi, err))
    return q4x_forward_destroy(f), NULL;
  for (uint32_t d = 0; o->adapter && d < n_stages; d++)
  {
    Q4xForward *st = f->stages[d];
    if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: hipSetDevice(%d) failed", st->device_id),
             q4x_forward_destroy(f), NULL;
    if (!osmos_adapter_gpu_upload(o->adapter, &o->adapter_ov, st->ledger, &st->ad, err))
      return (void)(n_stages > 1u && hipSetDevice(f->device_id)), q4x_forward_destroy(f), NULL;
    st->fixed_bytes += st->ad.bytes;
  }
  if (n_stages > 1u)
    (void)hipSetDevice(f->device_id);
  uint64_t total_fixed = 0, total_moe = 0;
  for (uint32_t d = 0; d < n_stages; d++)
    total_fixed += f->stages[d]->fixed_bytes, total_moe += f->stages[d]->stage_moe_bytes;
  /* fit-now over several GPUs: each stage's ledger reads the machine's whole host RAM, so the first stage sized alone
     would pin it all and leave the next none - the RAM split between them up front */
  uint64_t ram_cap[OSMOS_MAX_GPUS];
  for (uint32_t d = 0; d < n_stages; d++)
    ram_cap[d] = UINT64_MAX;
  if (o->budget == FIT_BUDGET_NOW && n_stages > 1u)
  {
    OsmosLedger *sl[OSMOS_MAX_GPUS];
    uint64_t sm[OSMOS_MAX_GPUS];
    for (uint32_t d = 0; d < n_stages; d++)
      sl[d] = f->stages[d]->ledger, sm[d] = f->stages[d]->stage_moe_bytes;
    experts_fit_now_split(sl, sm, n_stages, ram_cap);
  }
  for (uint32_t d = 0; d < n_stages; d++)
  {
    Q4xForward *st = f->stages[d];
    if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      return (void)hipSetDevice(f->device_id), osmos_fail(err, "q4x: hipSetDevice(%d) failed", st->device_id),
             q4x_forward_destroy(f), NULL;
    uint64_t sb = 0;
    if (o->budget == FIT_BUDGET_NOW)
      sb = experts_fit_now_ram(st->ledger, st->fixed_bytes, ram_cap[d]);
    else if (n_stages == 1u)
      sb = o->budget;
    else if (o->budget > 0u)
    {
      const uint64_t extra = o->budget > total_fixed ? o->budget - total_fixed : 0u;
      sb = st->fixed_bytes +
           (total_moe ? (uint64_t)((__uint128_t)extra * st->stage_moe_bytes / total_moe) : 0u);
    }
    const uint64_t bufs_pre_exp = st->bufs.bytes;
    if (!q4x_experts(st, sb, d == 0u && o->npu != NULL, err) ||
        (d == 0u && o->npu && !q4x_npu_make(st, o->npu, o->npu_share, err)) ||
        !q4x_room_left(st, "the forward", err))
      return (void)(n_stages > 1u && hipSetDevice(f->device_id)), q4x_forward_destroy(f), NULL;
    st->fixed_bytes += (st->bufs.bytes - bufs_pre_exp) + st->w4_ex.bytes + st->npu_bytes;
    const bool q8_dims =
        !st->no_int8 && st->b.q_gidx && w->geo.n_embd % QTYPE_Q8_0_VALUES == 0 && w->geo.ff_exp % QTYPE_Q8_0_VALUES == 0;
    if (q8_dims && !st->w4a4_experts && (st->exp_tab || st->ex.mem))
      for (int l = st->layer_lo; l < st->layer_hi; l++)
      {
        const Q4xLayer *L = &w->layer[l];
        st->q8_ok[l] = L->exp_gate->type == L->exp_up->type && q8_takes(L->exp_gate->type) && q8_takes(L->exp_down->type);
        if (st->q8_ok[l])
          st->q8_any = true, f->q8_any = true;
      }
  }
  if (n_stages > 1u)
    (void)hipSetDevice(f->device_id);
  const bool q8_dims =
      !f->no_int8 && f->b.q_gidx && w->geo.n_embd % QTYPE_Q8_0_VALUES == 0 && w->geo.ff_exp % QTYPE_Q8_0_VALUES == 0;
  if (q8_dims && f->mtp && f->mtp_exp_tab)
  {
    const Q4xLayer *L = &f->mtp->layer;
    f->mtp_q8_ok = L->exp_gate->type == L->exp_up->type && q8_takes(L->exp_gate->type) && q8_takes(L->exp_down->type);
  }
  if (f->df)
    f->df_all_mm = df_all_mm_ok(f->df, NULL, df_takes_q4x, f);
  f->identity = q4x_compute_identity(f);
  return f;
}

uint64_t q4x_forward_bytes(const Q4xForward *f)
{
  if (!f)
    return 0;
  uint64_t b = 0;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
    if (f->stages[d])
      b += f->stages[d]->fixed_bytes + f->stages[d]->pinned_bytes;
  return b;
}
uint64_t q4x_forward_kv_bytes(const Q4xForward *f)
{
  if (!f)
    return 0;
  uint64_t b = 0;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
    if (f->stages[d])
      b += f->stages[d]->kv_bytes;
  return b;
}
uint32_t q4x_forward_kv_pages(const Q4xForward *f) { return f ? kv_pool_total(f->kv_pool) : 0; }
uint32_t q4x_forward_kv_used(const Q4xForward *f) { return f ? kv_pool_used(f->kv_pool) : 0; }
bool q4x_forward_kv_full(const Q4xForward *f) { return f && f->kv_full; }
void q4x_forward_kv_shuffle(Q4xForward *f, uint32_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, seed);
}

bool q4x_forward_whole(const Q4xForward *f)
{
  if (!f)
    return false;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Q4xForward *st = f->stages[d];
    if (st && !(st->whole || !st->ex.mem || membrane_whole(st->ex.mem)))
      return false;
  }
  return true;
}
float q4x_forward_resident_frac(const Q4xForward *f)
{
  if (!f)
    return 0.0f;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  if (ns <= 1u)
    return experts_resident_frac(&f->ex, f->whole);
  double num = 0.0, den = 0.0;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Q4xForward *st = f->stages[d];
    if (!st)
      continue;
    const double w = (double)(st->layer_hi - st->layer_lo);
    num += w * (double)experts_resident_frac(&st->ex, st->whole);
    den += w;
  }
  return den > 0.0 ? (float)(num / den) : 1.0f;
}

void q4x_forward_extra_mem(const Q4xForward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note,
                           size_t note_cap)
{
  MgpuStageMem st[OSMOS_MAX_GPUS];
  uint32_t n = 0;
  if (f && f->n_stages > 1u)
    for (uint32_t d = 0; d < f->n_stages && d < OSMOS_MAX_GPUS; d++)
    {
      const Q4xForward *s = f->stages[d];
      st[n++] = s ? (MgpuStageMem){s->device_id, s->layer_lo, s->layer_hi, s->ledger} : (MgpuStageMem){0};
    }
  mgpu_extra_mem(st, n, vram, ram, held, note, note_cap);
}

void q4x_forward_dq_note(const Q4xForward *f, char *out, size_t cap)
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

bool q4x_calib_register(const Q4xForward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "q4x: invalid calibration register arguments");
  if (f->n_stages > 1u)
    return osmos_fail(err, "q4x: activation calibration requires a single GPU");
  const Q4xWeights *w = f->w;
  for (size_t i = 0; i < w->model->n_tensors; i++)
  {
    const GgufTensor *t = &w->model->tensors[i];
    if (!f->dev || !f->dev[i] || t->n_dims != 2 || t == w->embed || t == w->ple_table || t->dims[0] > UINT32_MAX)
      continue;
    if (!calib_tap_add_tensor(tap, t->name, f->dev[i], (uint32_t)t->dims[0], err))
      return false;
  }
  if (w->overlay && f->ov_dev)
    for (size_t i = 0; i < w->overlay->n_tensors; i++)
    {
      const GgufTensor *t = &w->overlay->tensors[i];
      if (!f->ov_dev[i] || t->n_dims != 2 || t == w->embed || t == w->ple_table || t->dims[0] > UINT32_MAX)
        continue;
      if (!calib_tap_add_tensor(tap, t->name, f->ov_dev[i], (uint32_t)t->dims[0], err))
        return false;
    }
  return true;
}

void q4x_forward_side_spin(Q4xForward *f, uint32_t us)
{
  if (f)
    f->side_spin = us;
}

void q4x_forward_probe(Q4xForward *f, OsmosProbe fn, void *arg)
{
  if (f)
    f->probe = fn, f->probe_arg = arg;
}

void q4x_forward_tap(Q4xForward *f, q4x_tap_fn fn, void *arg)
{
  if (!f)
    return;
  f->tap = fn, f->tap_arg = arg;
  for (uint32_t s = 0; s < f->n_stages; s++)
    if (f->stages[s])
      f->stages[s]->tap = fn, f->stages[s]->tap_arg = arg;
}

void q4x_forward_adapter_note(const Q4xForward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}

Q4xSeqBytes q4x_seq_bytes(const Q4xGeometry *g)
{
  const uint64_t ch = 2ull * g->ssm_groups * g->ssm_state + (uint64_t)g->ssm_inner;
  return (Q4xSeqBytes){(uint64_t)g->ssm_v_heads * g->ssm_state * g->ssm_state * F,
                       (uint64_t)(g->ssm_conv - 1) * ch * F,
                       q4x_kv_row_bytes((uint32_t)((uint64_t)g->n_kv_heads * (uint64_t)g->head_dim)),
                       (uint64_t)(g->ple_conv - 1) * g->ple_ngram * g->hc * g->n_embd * F, Q4X_IX_DIM * F,
                       (uint64_t)Q4X_IX_RING(g->ix_ratio) * Q4X_IX_DIM * F};
}

void q4x_seq_destroy(Q4xSeq *s)
{
  if (!s)
    return;
  (void)q4x_drain_streams(s->f); /* drain async GPU work (e.g. MTP/DFlash seed) before freeing pages/buffers */
  q4x_mgpu_seq_destroy(s);
  kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  gpu_bufs_free(&s->bufs); /* every GPU buffer it made: from its record */
  free(s->step_tok);
  free(s);
}

Q4xSeq *q4x_seq_create(Q4xForward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "no forward"), NULL;
  const Q4xGeometry *g = &f->w->geo;
  Q4xSeq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f;
  s->stage_seq[0] = s;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, kv_pages_for(f->max_ctx, KV_PAGE_TOKENS)) &&
            q4x_seq_alloc(s, &s->ple_hist, Q4X_SLOTS * sb.ple);
  for (int k = 0; ok && k < f->n_slots; k++) /* every state slot on stage 0 */
  {
    const int l = q4x_slot_layer(f, k);
    if (l < f->layer_lo || l >= f->layer_hi)
      continue;
    ok = g->recurrent[l]
             ? q4x_seq_alloc(s, &s->ssm[k], Q4X_SLOTS * sb.ssm) && q4x_seq_alloc(s, &s->conv[k], Q4X_SLOTS * sb.conv)
             : q4x_seq_alloc(s, &s->ixr[k], sb.ix_ring);
  }
  if (ok && f->mtp) /* the head's O(1) raw keys ring, its pending h, its last step's tokens (KV/ixk live in f->kv_pool) */
    ok = q4x_seq_alloc(s, &s->mixr, sb.ix_ring) &&
         q4x_seq_alloc(s, &s->pend, (uint64_t)g->hc * g->n_embd * F) && (s->step_tok = calloc(f->max_tokens, 4));
  ok = ok && df_rings_alloc(&s->bufs, f->ledger, f->df ? &f->df->geo : NULL, f->df_ring, s->dk, s->dv);
  if (ok && f->n_stages > 1u && !q4x_mgpu_seq_create(f, s, err))
    return q4x_seq_destroy(s), NULL;
  if (!ok || !q4x_seq_reset(s))
    return q4x_seq_destroy(s), osmos_fail(err, "GPU memory refused (a sequence's state)"), NULL;
  if (!q4x_room_left(s->f, "the sequence", err))
    return q4x_seq_destroy(s), NULL;
  return s;
}

int32_t q4x_seq_position(const Q4xSeq *s) { return s ? s->pos : -1; }
uint32_t q4x_seq_pages(const Q4xSeq *s) { return s ? s->kv.n_pages : 0; }
