/* the hy4 forward's step (osmos/hy4/forward.h) */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

/* Reuse idle f->xn for decoded embedding rows and broadcast across hc streams in one launch */
bool hy4_embed(Hy4Forward *f, uint32_t n)
{
  const Hy4Geometry *g = &f->w->geo;
  const GgufTensor *t = f->w->embed;
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc;
  return q4x_rows(t->type, hy4_dev(f, t), t->bytes / t->dims[1], D, f->tok, n, f->xn, f->st) &&
         osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_EMBED, -1, f->xn, n, D, f->st) &&
         q4x_streams(f->xn, n, hc, D, f->h, f->st);
}

static bool hy4_use_pipe(const Hy4Forward *f, uint32_t n, bool read)
{
  const Hy4Forward *st1 = f->n_stages == 2u ? f->stages[1] : NULL;
  const bool slow_moe =
      st1 && (!f->whole || !st1->whole || f->ram_batches != NULL || st1->ram_batches != NULL);
  const uint32_t pipe_min = slow_moe ? HY4_PIPE_MIN_TOK : 256u;
  return f->n_stages == 2u && f->pipe && read && !f->tap && !f->probe && (n >= pipe_min || n > f->chunk_tokens);
}

static bool launches(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, uint32_t kept, const int32_t *tokens,
                     bool read, bool use_pipe, char *err)
{
  _Static_assert(HY4_DFLY_KEEP <= HY4_DFLY_SNAP_MAX, "DFly2 snapshot rows fit Hy4DflySnapHidRun");
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, hc = (uint32_t)g->hc, V = (uint32_t)g->n_vocab;
  const bool dense_kept = kept == n;
  const uint32_t out_type = f->head8 ? QTYPE_Q8_0 : hy4_type(f, f->w->output);
  const void *out_w = f->head8 ? f->head8 : hy4_dev(f, f->w->output);
  const bool head_mm = read && kept > 0 && kept <= MM_MAX_TOKENS && kept <= f->x16_tokens && !(D % MM_TILE) &&
                       mm_known(out_type) && mm_fits(out_type, V, D);
  if (use_pipe)
  {
    bool ok = hy4_mgpu_step_piped(f, run, runs, n, kept, tokens, err);
    if (ok && !f->pin_flags[0] && !f->pin_flags[1])
    {
      f->x16 = f->x16_head;
      ok = (!kept || hy4_seen(f, "head_x", -1, f->xn, (uint64_t)kept * D, false));
      double t0 = f->pf.on > 1 ? osmos_now_s() : 0;
      ok = ok && (!kept || (head_mm ? mm_x16_whole(f->xn, D, kept, D, f->x16_head, f->overflow, f->st) &&
                                          mm_tokens_x16(out_type, out_w, V, f->logits, V, NULL, 0, NULL, 0, D,
                                                        f->x16_head, kept, f->st)
                                    : hy4_mat_raw(f, out_type, out_w, V, D, f->xn, kept, f->logits, read)));
      if (ok && f->pf.on > 1 && read == (f->pf.on > 2))
        ok = gpu_stream_drain((void *)f->st), f->pf.part_s[7] += osmos_now_s() - t0;
    }
    return ok;
  }
  double t0 = f->pf.on > 1 ? osmos_now_s() : 0;
  bool ok = hy4_embed(f, n);
  if (ok && f->pf.on > 1 && read == (f->pf.on > 2))
    ok = gpu_stream_drain((void *)f->st), f->pf.part_s[6] += osmos_now_s() - t0;
  ok = ok && hy4_moe_prime_step(f, n, read);
  bool dot_ready = false;
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
  {
    const float *next_fn = NULL;
    uint32_t next_rows = 0;
    if (!f->tap)
    {
      if (l + 1 < f->layer_hi)
      {
        if (!g->engram[l + 1])
          next_fn = f->fn_attn[l + 1], next_rows = 2 * hc;
      }
      else if (f->is_last && dense_kept && kept)
        next_fn = f->fn_out, next_rows = hc;
    }
    ok = hy4_layer(f, run, runs, n, l, read, dot_ready, next_fn, next_rows);
    dot_ready = next_fn != NULL;
    if (ok && f->tap && (ok = gpu_stream_drain(f->st)))
      f->tap(f->tap_arg, l, f->h, n, hc, D);
  }
  f->x16 = f->x16_head;
  if (f->n_stages > 1u)
  {
    ok = ok && hy4_mgpu_step(f, run, runs, n, kept, read, err);
    if (ok && !f->pin_flags[0] && !f->pin_flags[1])
    {
      ok = (!kept || hy4_seen(f, "head_x", -1, f->xn, (uint64_t)kept * D, false));
      t0 = f->pf.on > 1 ? osmos_now_s() : 0;
      ok = ok && (!kept || (head_mm ? mm_x16_whole(f->xn, D, kept, D, f->x16_head, f->overflow, f->st) &&
                                          mm_tokens_x16(out_type, out_w, V, f->logits, V, NULL, 0, NULL, 0, D,
                                                        f->x16_head, kept, f->st)
                                    : hy4_mat_raw(f, out_type, out_w, V, D, f->xn, kept, f->logits, read)));
      if (ok && f->pf.on > 1 && read == (f->pf.on > 2))
        ok = gpu_stream_drain((void *)f->st), f->pf.part_s[7] += osmos_now_s() - t0;
    }
    return ok;
  }
  if (!dense_kept)
    for (uint32_t row = 0; ok && row < n; row++)
      if (f->slot[row] >= 0)
        ok = hipMemcpyAsync(f->hx + (uint64_t)f->slot[row] * hc * D, f->h + (uint64_t)row * hc * D,
                            (uint64_t)hc * D * F, hipMemcpyDeviceToDevice, f->st) == hipSuccess;
  float *head_xn = (!head_mm || f->dfly || f->probe) ? f->xn : NULL;
  ok = ok && (!kept ||
              (head_mm ? (dot_ready && dense_kept
                              ? hy4_hc_pre_from_dot_x16(f->h, hy4_fv(f, f->w->out_hc_scale), hy4_fv(f, f->w->out_hc_base),
                                                        hc, hc, D, g->rms_eps, g->hc_eps, g->hc_magnitude,
                                                        hy4_fv(f, f->w->output_norm), kept, head_xn, NULL, f->hcs,
                                                        f->x16_head, f->overflow, f->st)
                              : hy4_hc_pre_x16(dense_kept ? f->h : f->hx, f->fn_out, hy4_fv(f, f->w->out_hc_scale),
                                               hy4_fv(f, f->w->out_hc_base), hc, hc, D, g->rms_eps, g->hc_eps,
                                               g->hc_magnitude, hy4_fv(f, f->w->output_norm), kept, head_xn, NULL,
                                               f->hcs, f->x16_head, f->overflow, f->st))
                       : (dot_ready && dense_kept
                              ? hy4_hc_pre_from_dot(f->h, hy4_fv(f, f->w->out_hc_scale), hy4_fv(f, f->w->out_hc_base),
                                                    hc, hc, D, g->rms_eps, g->hc_eps, g->hc_magnitude,
                                                    hy4_fv(f, f->w->output_norm), kept, f->xn, NULL, f->hcs, f->st)
                              : hy4_hc_pre(dense_kept ? f->h : f->hx, f->fn_out, hy4_fv(f, f->w->out_hc_scale),
                                           hy4_fv(f, f->w->out_hc_base), hc, hc, D, g->rms_eps, g->hc_eps,
                                           g->hc_magnitude, hy4_fv(f, f->w->output_norm), kept, f->xn, NULL, f->hcs,
                                           f->st))));
  if (ok && f->dfly)
  {
    Hy4DflySnapHidRun hsnaps[HY4_MAX_RUNS];
    uint32_t nh = 0;
    for (uint32_t r = 0; r < runs; r++)
    {
      const uint32_t len = run[r].len, keep = len < HY4_DFLY_KEEP ? len : HY4_DFLY_KEEP;
      bool any = false;
      Hy4DflySnapHidRun hr = {.dst = run[r].s->dhid, .src = f->xn, .keep = keep};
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
      ok = hy4_dfly_snap_hid_runs(hsnaps, nh, D, f->st);
  }
  ok = ok && (!kept || hy4_seen(f, "head_x", -1, f->xn, (uint64_t)kept * D, false));
  t0 = f->pf.on > 1 ? osmos_now_s() : 0;
  ok = ok && (!kept || (head_mm ? mm_tokens_x16(out_type, out_w, V, f->logits, V, NULL, 0, NULL, 0, D, f->x16_head,
                                                kept, f->st)
                                : hy4_mat_raw(f, out_type, out_w, V, D, f->xn, kept, f->logits, read)));
  if (ok && f->pf.on > 1 && read == (f->pf.on > 2))
    ok = gpu_stream_drain((void *)f->st), f->pf.part_s[7] += osmos_now_s() - t0;
  return ok;
}

typedef struct Hy4StepCheckCtx
{
  const Hy4Forward *f;
  bool read;
} Hy4StepCheckCtx;

static bool hy4_step_extra(void *ctx, uint32_t n, uint32_t kept, char err[OSMOS_ERR])
{
  (void)kept;
  const Hy4StepCheckCtx *c = ctx;
  if (!c->read && c->f->w->geo.n_dense < c->f->w->geo.n_layers &&
      (uint64_t)n * (uint64_t)c->f->w->geo.n_used > MV_MAX_GROUP)
    return osmos_fail(err, "a decode step's routed picks past MV_MAX_GROUP");
  if (n > c->f->chunk_tokens && (!c->read || c->f->tap || c->f->probe || c->f->n_stages != 2u || !c->f->pipe))
    return osmos_fail(err, "hy4: step %u past chunk_tokens %u requires 2-GPU pipelined read without tap/probe", n,
                      c->f->chunk_tokens);
  return true;
}

static bool step(Hy4Forward *f, Hy4Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                 bool read, uint32_t keep_from, char *err)
{
  osmos_clear(err);
  if (f)
    f->kv_full = false, f->rows = 0;
  if (!f || !seqs || !lens || !tokens || !runs || runs > HY4_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or past HY4_MAX_RUNS runs");
  if (!overflow_settle(&f->ovf, err))
    return false;
  StepRunIn in[HY4_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    Hy4Seq *s = seqs[r];
    in[r] = s ? (StepRunIn){s->f, s, s->pos, lens[r], s->prompt_end, s->broken, &s->kv} : (StepRunIn){0};
  }
  Hy4StepCheckCtx chk = {f, read};
  StepPlan plan;
  if (!step_validate_and_reserve(in, runs, HY4_MAX_RUNS, f, tokens, f->w->geo.n_vocab, f->max_tokens, f->max_ctx,
                                 f->logit_rows, keep_from, true, hy4_step_extra, &chk, f->kv_pool, f->st, &f->kv_full,
                                 f->slot, &plan, err))
    return false;
  const uint32_t n = plan.n_tokens, kept = plan.kept;
  Hy4Run run[HY4_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    run[r] = (Hy4Run){seqs[r], plan.off[r], lens[r]};
    for (uint32_t t = 0; t < run[r].len; t++)
      f->pin_pos[run[r].off + t] = run[r].s->pos + (int32_t)t;
  }
  /* Coherent mapped host/device buffers: zero H2D/D2H SDMA copies for tok, pos, overflow+fault */
  memcpy(f->pin_tok, tokens, (size_t)n * 4);
  const double pf0 = f->pf.on ? osmos_now_s() : 0;
  f->pf.read = read;
  const bool use_pipe = hy4_use_pipe(f, n, read);
  bool ok = hy4_engram_offsets(f, run, runs, n, tokens, !use_pipe);
  ok = ok && launches(f, run, runs, n, kept, tokens, read, use_pipe, err);
  bool drained = gpu_stream_wait(f->wait_ev, f->st, !read);
  if (!drained)
    drained = gpu_stream_drain(f->st);
  ok = ok && drained;
  if (f->pf.on)
    f->pf.steps++, f->pf.dsteps += read == (f->pf.on > 2), f->pf.tokens += n, f->pf.step_s += osmos_now_s() - pf0;
  if (f->n_stages <= 1u && f->ex.mem && drained)
    membrane_end(f->ex.mem); /* release expert holds ONLY once GPU stream is confirmed drained */
  const int32_t over = ok ? f->pin_flags[0] : 0, fault = ok ? f->pin_flags[1] : 0;
  f->rows = ok && !over && !fault ? n : 0;
  if (!ok || over || fault)
  {
    (void)rowstream_wait(&f->eg_rs);
    if (f->n_stages > 1u)
    {
      drained = hy4_mgpu_drain_all(f) && drained;
      for (uint32_t d = 0; d < f->n_stages; d++)
      {
        Hy4Forward *st = f->stages[d];
        if (!st)
          continue;
        if (st->ex.mem && drained)
          membrane_end(st->ex.mem);
        if (hipSetDevice(st->device_id) == hipSuccess)
        {
          hy4_moe_abort_stage(st);
          char rerr[OSMOS_ERR] = "";
          overflow_reset(&st->ovf, rerr);
        }
      }
      (void)hipSetDevice(f->device_id);
    }
    else
    {
      hy4_moe_abort_stage(f);
      char rerr[OSMOS_ERR] = "";
      overflow_reset(&f->ovf, rerr);
    }
    for (uint32_t r = 0; r < runs; r++)
    {
      if (drained)
      {
        kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos);
        for (uint32_t d = 1; d < f->n_stages; d++)
          if (run[r].s->stage_seq[d] && run[r].s->stage_seq[d]->kv_synced > run[r].s->kv.n_pages)
            run[r].s->stage_seq[d]->kv_synced = run[r].s->kv.n_pages;
      }
      run[r].s->broken = true;
    }
    if (err && *err)
      return false;
    return osmos_fail(err, "%s", over    ? "an activation past f16's range (the step refused)"
                                 : fault ? "the router picked an expert out of range or twice (the step refused)"
                                         : "a GPU call or an Engram read failed in the step");
  }
  for (uint32_t r = 0; r < runs; r++)
  {
    Hy4Seq *s = run[r].s;
    const uint32_t len = run[r].len;
    const uint32_t t0 = len > HY4_TOK_RING ? len - HY4_TOK_RING : 0;
    for (uint32_t t = t0; t < len; t++)
      s->tokens[(uint32_t)(s->pos + (int32_t)t) & HY4_TOK_MASK] = tokens[run[r].off + t];
    s->dkeep = len < HY4_DFLY_KEEP ? len : HY4_DFLY_KEEP;
    s->dpos0 = s->pos + (int32_t)(len - s->dkeep);
    s->pos += (int32_t)len;
    s->back = s->back + len < HY4_MAX_BACK ? s->back + len : HY4_MAX_BACK;
  }
  return true;
}

bool hy4_step_runs(Hy4Forward *f, Hy4Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, false, 0, err);
}

bool hy4_step_read(Hy4Forward *f, Hy4Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, true, 0, err);
}

bool hy4_step(Hy4Forward *f, Hy4Seq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false, f->rows = 0;
  if (!f || !s || !n || !rows || rows > n || rows > f->logit_rows)
    return osmos_fail(err, "a step of no tokens, or more rows than tokens or the logits'");
  if (s->prompt_end && (uint64_t)s->pos + (n - rows) + 1 < s->prompt_end)
    return osmos_fail(err, "hy4_step: prompt_end suppresses requested logit rows");
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (!kept_ensure_pin_logits(&f->bufs, f->ledger, &f->pin_logits, &f->fixed_bytes, f->logit_rows, V, err))
    return false;
  if (!step(f, &s, &n, 1, tokens, n > HY4_MV_TOKENS, n - rows, err))
    return false;
  return kept_copy_host_logits(f->pin_logits, f->logits, rows, V, err);
}

const float *hy4_logits(const Hy4Forward *f) { return f ? f->pin_logits : NULL; }

static bool kept_settle(void *ctx)
{
  const Hy4Forward *f = ctx;
  return gpu_stream_wait(f->wait_ev, f->st, true);
}

void hy4_kept(const Hy4Forward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot, f->rows, f->logits, (uint32_t)f->w->geo.n_vocab, f->ids, f->argmax, f->st, f->pin_ids,
                    kept_settle, (void *)f, NULL};
}

const float *hy4_row_logits(const Hy4Forward *f, uint32_t row)
{
  KeptView k;
  hy4_kept(f, &k);
  return kept_row(&k, row);
}

bool hy4_greedy(Hy4Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  KeptView k;
  hy4_kept(f, &k);
  return kept_greedy_err(&k, row0, rows, ids, err);
}
