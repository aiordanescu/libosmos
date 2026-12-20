/* Qwen's forward made (osmos/q4x/forward.h): the build in order (hip_q4x_resident.c's parts), destroyed in reverse,
   its reads; a sequence's buffers made and freed */
#define _GNU_SOURCE /* O_DIRECT */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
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

void q4x_forward_destroy(Q4xForward *f)
{
  if (!f)
    return;
  (void)hipDeviceSynchronize(); /* a failed step's kernels done: the experts' host memory is unmapped below */
  q4x_npu_destroy(f);            /* its imports of the buffers and weights first: freed below */
  q4x_recur_destroy(f);
  membrane_destroy(f->mem); /* its readers stopped, then its memory */
  host_slots_destroy(f->exp_slots), host_slots_destroy(f->exp_stream);
  w4a4_experts_destroy(&f->w4_ex);
  for (int i = 0; f->exp_fds && i < f->w->model->n_files; i++)
    if (f->exp_fds[i] >= 0)
      close(f->exp_fds[i]);
  free(f->exp_fds);
  free(f->h_ex), free(f->h_by), free(f->h_row), free(f->h_run), free(f->h_est), free(f->h_gidx);
  free(f->h_hidx), free(f->h_cnt), free(f->h_ent), free(f->moe_build);
  free(f->bf16r_m), free(f->bf16r_ov), free(f->bf16r_mtp);
  free(f->w4_m), free(f->w4_ov);
  q4x_free_table(f, f->w->model, f->dev);
  if (f->w->table && f->tab_dev)
    q4x_free_table(f, f->w->table, f->tab_dev);
  if (f->w->overlay)
    q4x_free_table(f, f->w->overlay, f->ov_dev);
  if (f->mtp && f->mtp_dev)
    q4x_free_table(f, f->mtp->model, f->mtp_dev);
  if (f->df)
    q4x_free_table(f, f->df->model, f->df_dev);
  df_buffers_free(&f->d);
  if (f->stream_ngram)
    free(f->b.pin_rows), f->b.pin_rows = NULL;
  free(f->b.slot);
  free(f->vspan), free(f->vtok), free(f->mspan);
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
  gpu_bufs_free(&f->bufs); /* every GPU and pinned buffer the forward made (the step's, the KV pool's, the MTP head's,
                              the experts' table, the n-gram stage): from the record - the readers stopped above */
  kv_pool_destroy(f->kv_pool);
  free(f->sub_seq);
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
  Q4xForward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->w = w, f->mtp = mtp, f->max_ctx = max_ctx, f->max_tokens = max_tokens, f->stream_ngram = o->stream_ngram;
  f->logit_rows = o->logit_rows && o->logit_rows < max_tokens ? o->logit_rows : max_tokens;
  f->bf16_mm = w->output->type == QTYPE_BF16;
  f->int4 = o->int4;
  f->int4_dense = o->int4_dense;
  f->no_int8 = o->no_int8;
  f->draft_depth = !o->no_draft_depth;
  f->vision = o->vision;
  f->ledger = o->ledger;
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
  if (hipStreamCreateWithFlags(&f->s2, hipStreamNonBlocking) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_in, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_out, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->pin_free, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_mix, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_inj, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_gates, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->e_ix, hipEventDisableTiming) != hipSuccess ||
      !(f->wait_ev = gpu_event_create()))
    return osmos_fail(err, "a stream or event refused"), q4x_forward_destroy(f), NULL;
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
  /* the weights' bytes - every file's tensors (but skipped/shadowed/membrane/unused inline MTP) - against the memory
     left, before any is read: a forward that cannot fit takes nothing */
  f->exp_units = q4x_weights_experts(w, NULL, NULL, 0) > 0;
  uint64_t weights = 0;
  for (size_t i = 0; i < w->model->n_tensors; i++)
    if (!q4x_skip_model(f, &w->model->tensors[i]))
      weights += w->model->tensors[i].bytes;
  if (w->table && !f->stream_ngram)
    for (size_t i = 0; i < w->table->n_tensors; i++)
      weights += w->table->tensors[i].bytes;
  if (w->overlay)
    for (size_t i = 0; i < w->overlay->n_tensors; i++)
      if (!f->stream_ngram || &w->overlay->tensors[i] != w->ple_table)
        weights += w->overlay->tensors[i].bytes;
  if (mtp && mtp->model != w->model)
    for (size_t i = 0; i < mtp->model->n_tensors; i++)
      if (!q4x_skip_mtp(&mtp->model->tensors[i]))
        weights += mtp->model->tensors[i].bytes;
  if (f->df)
    for (size_t i = 0; i < f->df->model->n_tensors; i++)
      weights += f->df->model->tensors[i].bytes;
  if (w->layer[w->geo.ple_layer].ple_conv->type != QTYPE_F32)
    weights += gguf_values(w->layer[w->geo.ple_layer].ple_conv) * F;
  uint32_t kv_tokens = o->kv_tokens ? o->kv_tokens : max_ctx;
  const uint32_t attn_slots = q4x_attn_slots(f);
  if (o->kv_bytes && !kv_tokens_from_bytes(o->kv_bytes, q4x_kv_page_bytes(&w->geo, mtp != NULL, attn_slots),
                                           &kv_tokens, err))
    return q4x_forward_destroy(f), NULL;
  const uint64_t kv_est = q4x_kv_pool_bytes(&w->geo, mtp != NULL, attn_slots, kv_tokens);
  if (!q4x_room_left_past(f, weights + kv_est, "the forward", err))
    return q4x_forward_destroy(f), NULL;
  const GgufTensor *ov_skip = f->stream_ngram ? w->ple_table : NULL;
  if (!q4x_upload(f->ledger, f, w->model, w->overlay, NULL, &f->dev, err) ||
      (w->table && !f->stream_ngram && !q4x_upload(f->ledger, NULL, w->table, NULL, NULL, &f->tab_dev, err)) ||
      (w->overlay && !q4x_upload(f->ledger, NULL, w->overlay, NULL, ov_skip, &f->ov_dev, err)) ||
      !q4x_ple_conv(f, err) || !q4x_buffers(f, err) || !q4x_kv_pool_make(f, kv_tokens, err) ||
      (f->stream_ngram && !q4x_ple_stream(f, err)) ||
      (mtp && ((mtp->model != w->model && !q4x_upload_mtp(f->ledger, mtp->model, &f->mtp_dev, err)) ||
               !q4x_mtp_buffers(f, err))) ||
      (f->df && (!q4x_upload(f->ledger, NULL, f->df->model, NULL, NULL, &f->df_dev, err) || !q4x_df_buffers(f, err))) ||
      !q4x_repack_w4a4(f, err) || !q4x_repack_bf16r(f, err))
    return q4x_forward_destroy(f), NULL;
  /* the fixed part, counted (experts_plan's): the tables read, the records' buffers (incl. kv_pool) and recur - not
     the GPU's free memory before and after, which anything else moves */
  const uint64_t bufs_pre_exp = f->bufs.bytes;
  const uint64_t raw_fixed = gpu_table_bytes(w->model, f->dev, NULL) +
                             (w->table && f->tab_dev ? gpu_table_bytes(w->table, f->tab_dev, NULL) : 0) +
                             gpu_table_bytes(w->overlay, f->ov_dev, NULL) +
                             (mtp && f->mtp_dev ? gpu_table_bytes(mtp->model, f->mtp_dev, NULL) : 0) +
                             (f->df ? gpu_table_bytes(f->df->model, f->df_dev, NULL) + f->d.bufs.bytes : 0) +
                             f->bufs.bytes + recur_device_bytes(f->recur) + rowread_cache_bytes(f->ple_read);
  f->fixed_bytes = (uint64_t)((int64_t)raw_fixed + f->w4_dense_delta);
  const uint64_t budget = o->budget == FIT_BUDGET_NOW ? experts_fit_now(f->ledger, f->fixed_bytes) : o->budget;
  if (!q4x_experts(f, budget, o->npu != NULL, err) ||
      (o->npu && !q4x_npu_make(f, o->npu, o->npu_share, err)) ||
      !q4x_room_left(f, "the forward", err)) /* room check after NPU allocs so NPU cannot bypass FIT_HEADROOM */
    return q4x_forward_destroy(f), NULL;
  f->fixed_bytes += (f->bufs.bytes - bufs_pre_exp) + f->w4_ex.bytes + f->npu_bytes;
  const bool q8_dims = !f->no_int8 && f->b.q_gidx && w->geo.n_embd % 32 == 0 && w->geo.ff_exp % 32 == 0;
  if (q8_dims && !f->w4a4_experts && (f->exp_tab || f->mem))
    for (int l = 0; l < w->geo.n_layers; l++)
    {
      const Q4xLayer *L = &w->layer[l];
      f->q8_ok[l] = L->exp_gate->type == L->exp_up->type && q8_takes(L->exp_gate->type) && q8_takes(L->exp_down->type);
      if (f->q8_ok[l])
        f->q8_any = true;
    }
  if (q8_dims && f->mtp && f->mtp_exp_tab)
  {
    const Q4xLayer *L = &f->mtp->layer;
    f->mtp_q8_ok = L->exp_gate->type == L->exp_up->type && q8_takes(L->exp_gate->type) && q8_takes(L->exp_down->type);
  }
  if (f->df)
  {
    const Q4xDflashGeometry *dg = &f->df->geo;
    const uint32_t D = (uint32_t)dg->n_embd, q = (uint32_t)(dg->n_heads * dg->head_dim), ff = (uint32_t)dg->ff;
    const uint32_t kv = (uint32_t)(dg->n_kv_heads * dg->head_dim);
    bool all_mm = dg->n_layers > 0;
    for (int l = 0; all_mm && l < dg->n_layers; l++)
    {
      const Q4xDflashLayer *L = &f->df->layer[l];
      all_mm = q4x_mm_takes(f, L->q, q, D, D, q) && q4x_mm_takes(f, L->k, kv, D, D, kv) &&
               q4x_mm_takes(f, L->v, kv, D, D, kv) && q4x_mm_takes(f, L->out, D, q, q, D) &&
               q4x_mm_takes(f, L->gate, ff, D, D, ff) && q4x_mm_takes(f, L->up, ff, D, D, ff) &&
               q4x_mm_takes(f, L->down, D, ff, ff, D);
    }
    f->df_all_mm = all_mm;
  }
  f->identity = q4x_compute_identity(f);
  return f;
}

uint64_t q4x_forward_bytes(const Q4xForward *f) { return f ? f->fixed_bytes + f->pinned_bytes : 0; }
uint64_t q4x_forward_kv_bytes(const Q4xForward *f) { return f ? f->kv_bytes : 0; }
uint32_t q4x_forward_kv_pages(const Q4xForward *f) { return f ? kv_pool_total(f->kv_pool) : 0; }
uint32_t q4x_forward_kv_used(const Q4xForward *f) { return f ? kv_pool_used(f->kv_pool) : 0; }
bool q4x_forward_kv_full(const Q4xForward *f) { return f && f->kv_full; }
void q4x_forward_kv_shuffle(Q4xForward *f, uint32_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, seed);
}

bool q4x_forward_whole(const Q4xForward *f) { return f && (!f->mem || membrane_whole(f->mem)); }
float q4x_forward_resident_frac(const Q4xForward *f)
{
  return !f ? 0.0f : !f->mem ? 1.0f : membrane_resident_frac(f->mem);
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
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, kv_pages_for(f->max_ctx, KV_PAGE_TOKENS)) &&
            q4x_seq_alloc(s, &s->ple_hist, Q4X_SLOTS * sb.ple);
  for (int k = 0; ok && k < f->n_slots; k++) /* every state slot: a layer's own, a looped core's passes' past them */
    ok = g->recurrent[q4x_slot_layer(f, k)]
             ? q4x_seq_alloc(s, &s->ssm[k], Q4X_SLOTS * sb.ssm) && q4x_seq_alloc(s, &s->conv[k], Q4X_SLOTS * sb.conv)
             : q4x_seq_alloc(s, &s->ixr[k], sb.ix_ring);
  if (ok && f->mtp) /* the head's O(1) raw keys ring, its pending h, its last step's tokens (KV/ixk live in f->kv_pool) */
    ok = q4x_seq_alloc(s, &s->mixr, sb.ix_ring) &&
         q4x_seq_alloc(s, &s->pend, (uint64_t)g->hc * g->n_embd * F) && (s->step_tok = calloc(f->max_tokens, 4));
  ok = ok && df_rings_alloc(&s->bufs, f->ledger, f->df ? &f->df->geo : NULL, f->df_ring, s->dk, s->dv);
  if (!ok || !q4x_seq_reset(s))
    return q4x_seq_destroy(s), osmos_fail(err, "GPU memory refused (a sequence's state)"), NULL;
  if (!q4x_room_left(s->f, "the sequence", err))
    return q4x_seq_destroy(s), NULL;
  return s;
}

int32_t q4x_seq_position(const Q4xSeq *s) { return s ? s->pos : -1; }
uint32_t q4x_seq_pages(const Q4xSeq *s) { return s ? s->kv.n_pages : 0; }
