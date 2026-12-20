/* Muse-Glimmer-1.5 forward step: embedding + optional vision spans + weightless embd_norm + 52 layers +
   output norm + head projection + logit_scale + tanh softcap + kept logits / greedy view */
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "mg_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

void mg_forward_tap(MgForward *f, mg_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

void mg_forward_probe(MgForward *f, OsmosProbe fn, void *arg)
{
  if (f)
    f->probe = fn, f->probe_arg = arg;
}

static bool embed_and_norm0(MgForward *f, uint32_t n, const MgSpan *spans, uint32_t n_spans)
{
  const MgGeometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd;
  if (!ops_embed(f->w->embed->type, mg_dev(f, f->w->embed), D, f->tok, n, 1u, f->xn, f->st))
    return false;
  for (uint32_t i = 0; i < n_spans; i++)
  {
    if (!spans[i].n)
      continue;
    if (hipMemcpyAsync(f->xn + (uint64_t)spans[i].t * D, spans[i].rows, (uint64_t)spans[i].n * D * MG_F,
                       hipMemcpyHostToDevice, (hipStream_t)f->st) != hipSuccess)
      return false;
  }
  /* Weightless embd_norm (Muse-Glimmer: rms_norm(h, NULL, rms_eps) immediately after embed + vision injection) */
  if (!fq4_rms_quant(f->xn, D, NULL, g->rms_eps, n, D, f->h, D, NULL, f->st))
    return false;
  if (!g->n_layers)
    return true;

  const MgLayer *L0 = &f->w->layer[0];
  const uint32_t q = (uint32_t)(g->n_heads * g->head_dim), kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  const bool w4_q = mg_w4a4(f, L0->q) != NULL, w4_k = mg_w4a4(f, L0->k) != NULL;
  const bool w4_v = mg_w4a4(f, L0->v) != NULL, w4_g = mg_w4a4(f, L0->gate) != NULL;
  const bool fq_q = mg_fq4(f, L0->q) != NULL, fq_k = mg_fq4(f, L0->k) != NULL;
  const bool fq_v = mg_fq4(f, L0->v) != NULL, fq_g = mg_fq4(f, L0->gate) != NULL;
  const bool any_w4 = w4_q || w4_k || w4_v || w4_g;
  const bool any_fq = fq_q || fq_k || fq_v || fq_g;
  const bool p_q = w4_q || fq_q, p_k = w4_k || fq_k, p_v = w4_v || fq_v, p_g = w4_g || fq_g;
  const bool any_mm = (!p_q && mg_mm_takes(L0->q, q, D)) || (!p_k && mg_mm_takes(L0->k, kv, D)) ||
                      (!p_v && mg_mm_takes(L0->v, kv, D)) || (!p_g && mg_mm_takes(L0->gate, q, D));
  const bool l0_x16 = !f->probe && n <= f->x16_rows && any_mm;
  const bool l0_xn = !(p_q && p_k && p_v && p_g) || (any_w4 && any_fq) || f->probe != NULL;
  if (any_w4)
  {
    if (!w4a4_rms_quant(f->h, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, D, l0_xn ? f->xn : NULL, D, &f->w4_d, f->st))
      return false;
    return !l0_x16 || mm_x16_whole(f->xn, D, n, D, f->x16, f->overflow, f->st);
  }
  if (any_fq)
  {
    if (!fq4_rms_quant(f->h, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, D, l0_xn ? f->xn : NULL, D, &f->act_d, f->st))
      return false;
    return !l0_x16 || mm_x16_whole(f->xn, D, n, D, f->x16, f->overflow, f->st);
  }
  return l0_x16 ? ops_rms_x16(f->h, D, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, f->xn, D, f->x16, f->overflow, f->st)
                : ops_rms(f->h, D, D, mg_fv(f, L0->attn_norm), g->rms_eps, n, f->xn, D, f->st);
}

static bool launches(MgForward *f, const MgRun *run, uint32_t runs, uint32_t n, uint32_t kept, const MgSpan *spans,
                     uint32_t n_spans)
{
  const MgGeometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  double t = f->pf.on > 1 ? mg_now() : 0.0;
  bool ok = embed_and_norm0(f, n, spans, n_spans) && mg_part(f, 0, &t);

  const GgufTensor *ot = f->w->output;
  const void *out_fq = mg_fq4(f, ot);
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const bool head_mm = !out_fq && v16 && (!rem || !(V % 8)) && mm_known(ot->type) && mm_fits(ot->type, v16, D);
  const bool head_x16 = !f->probe && head_mm && kept <= f->x16_rows;
  const bool fuse_out = kept == n && !f->probe && !f->tap && g->n_layers > 0;
  const uint64_t T = f->df ? (uint64_t)f->df->geo.n_taps * D : 0;

  for (int l = 0; ok && l < g->n_layers; l++)
  {
    bool tap_done = false;
    ok = mg_layer(f, run, runs, n, l, fuse_out && l + 1 == g->n_layers, head_x16, &tap_done);
    if (ok && f->df && f->tap_of[l] >= 0 && !tap_done)
      ok = hipMemcpy2DAsync(f->taps + (uint64_t)f->tap_of[l] * D, T * MG_F, f->h, (uint64_t)D * MG_F,
                            (uint64_t)D * MG_F, n, hipMemcpyDeviceToDevice, (hipStream_t)f->st) == hipSuccess;
    if (ok && f->tap && (ok = gpu_stream_drain(f->st)))
      f->tap(f->tap_arg, l, f->h, n, D);
  }

  const float *hk = f->h;
  if (ok && kept && kept < n)
    ok = (hk = kept_gather_device(f->h, D, f->slot, n, kept, f->hk, f->st)) != NULL;

  t = f->pf.on > 1 ? mg_now() : 0.0;
  if (ok && kept)
  {
    const float *head_in = fuse_out ? f->xn : f->xf;
    if (!fuse_out)
    {
      if (out_fq)
        ok = fq4_rms_quant(hk, D, mg_fv(f, f->w->output_norm), g->rms_eps, kept, D, f->probe ? f->xf : NULL, D,
                           &f->act_d, f->st);
      else
      {
        float *xf_dst = (head_x16 && !rem) ? NULL : f->xf;
        ok = head_x16 ? ops_rms_x16(hk, D, D, mg_fv(f, f->w->output_norm), g->rms_eps, kept, xf_dst, D, f->x16,
                                    f->overflow, f->st)
                      : ops_rms(hk, D, D, mg_fv(f, f->w->output_norm), g->rms_eps, kept, f->xf, D, f->st);
      }
      ok = ok && mg_seen(f, "head_x", -1, f->xf, (uint64_t)kept * D, false);
    }
    if (ok && out_fq)
      ok = fq4_mat(out_fq, V, D, &f->act_d, kept, f->logits, V, f->st);
    else if (ok && head_mm)
    {
      const uint8_t *ow = mg_dev(f, ot);
      ok = (head_x16 ? mm_tokens_x16(ot->type, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, f->x16, kept, f->st)
                     : mm_tokens(ot->type, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, head_in, D, kept, f->x16,
                                 f->overflow, false, f->st)) &&
           (!rem || mv_strided(ot->type, ow + (uint64_t)v16 * (ot->bytes / V), rem, D, head_in, D, kept,
                               f->logits + v16, V, f->st));
    }
    else if (ok)
      ok = mv_strided(ot->type, mg_dev(f, ot), V, D, head_in, D, kept, f->logits, V, f->st);
    if (ok)
      ok = mg_scale_softcap(f->logits, (uint64_t)kept * V, g->logit_scale, g->softcap, f->st);
  }
  return ok && mg_part(f, 7, &t);
}

static bool step_impl(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                      const MgSpan *spans, uint32_t n_spans, uint32_t keep_from, char *err)
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "mg: no forward");
  f->kv_full = false, f->rows = 0;
  if (!seqs || !lens || !tokens || !runs || runs > MG_MAX_RUNS)
    return osmos_fail(err, "mg: invalid step arguments or past MG_MAX_RUNS");
  if (n_spans && (!spans || !f->vision))
    return osmos_fail(err, "mg: vision spans given without vision enabled");
  if (!overflow_settle(&f->ovf, err))
    return false;

  MgRun run[MG_MAX_RUNS];
  uint32_t n = 0, kept = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    MgSeq *s = seqs[r];
    if (!s || s->f != f || !lens[r])
      return osmos_fail(err, "mg: invalid sequence or zero-length run");
    if (s->broken)
      return osmos_fail(err, "mg: sequence is broken after prior failure");
    for (uint32_t k = 0; k < r; k++)
      if (seqs[k] == s)
        return osmos_fail(err, "mg: duplicate sequence in one step");
    if ((uint64_t)n + lens[r] > f->max_tokens || (uint64_t)s->pos + lens[r] > f->max_ctx)
      return osmos_fail(err, "mg: step past max_tokens or sequence max_ctx");
    run[r] = (MgRun){s, n, lens[r]};
    for (uint32_t t = 0; t < lens[r]; t++)
      kept += (n + t >= keep_from && (!s->prompt_end || (uint64_t)s->pos + t + 1u >= s->prompt_end));
    n += lens[r];
  }
  if (kept > f->logit_rows)
    return osmos_fail(err, "mg: kept rows past logit_rows");
  for (uint32_t i = 0; i < n_spans; i++)
  {
    if (spans[i].n && !spans[i].rows)
      return osmos_fail(err, "mg: vision span missing rows");
    if ((uint64_t)spans[i].t + spans[i].n > n)
      return osmos_fail(err, "mg: vision span exceeds step tokens");
  }
  for (uint32_t i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "mg: token outside vocabulary");

  if (f->kv_pool)
  {
    KvSeqPages *sp[MG_MAX_RUNS];
    uint64_t need[MG_MAX_RUNS];
    bool need_res = false;
    for (uint32_t r = 0; r < runs; r++)
    {
      sp[r] = &run[r].s->kv, need[r] = (uint64_t)run[r].s->pos + run[r].len;
      if (kv_pages_for(need[r], KV_PAGE_TOKENS) > sp[r]->n_pages)
        need_res = true;
    }
    if (need_res && !kv_pool_reserve_gpu(f->kv_pool, sp, need, runs, f->st, &f->kv_full, err))
      return false;
  }

  for (uint32_t r = 0, kslot = 0; r < runs; r++)
  {
    MgSeq *s = run[r].s;
    for (uint32_t t = 0; t < run[r].len; t++)
    {
      const uint32_t row = run[r].off + t;
      const bool keep = row >= keep_from && (!s->prompt_end || (uint64_t)s->pos + t + 1u >= s->prompt_end);
      f->slot[row] = keep ? (int32_t)(kslot++) : -1;
    }
  }
  memcpy(f->pin_tok, tokens, (size_t)n * 4u);

  const double t0 = f->pf.on > 0 ? mg_now() : 0.0;
  bool ok = launches(f, run, runs, n, kept, spans, n_spans);
  const bool drained = gpu_stream_wait(f->wait_ev, f->st, n <= 32u);
  if (drained)
    f->st_busy = false;
  ok = ok && drained;
  const int32_t over = ok ? f->pin_flags[0] : 0;
  f->rows = ok && !over ? n : 0;
  if (!ok || over)
  {
    const bool st_ok = drained || gpu_stream_drain(f->st);
    if (st_ok)
      f->st_busy = false;
    for (uint32_t r = 0; r < runs; r++)
      run[r].s->broken = true;
    if (st_ok)
    {
      if (f->kv_pool)
        for (uint32_t r = 0; r < runs; r++)
          kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos);
      char rerr[OSMOS_ERR] = "";
      overflow_reset(&f->ovf, rerr);
    }
    else
      f->ovf.owed = true;
    return osmos_fail(err, "%s", over ? "mg: activation past f16 range (step refused)"
                                      : "mg: GPU call failed in step (sequences refused until load)");
  }
  if (f->pf.on > 0)
  {
    const double dt = mg_now() - t0;
    if (n > 32u)
      f->pf.read_steps++, f->pf.read_wall_s += dt;
    else
      f->pf.dec_steps++, f->pf.dec_wall_s += dt;
  }
  f->steps++;
  for (uint32_t r = 0; r < runs; r++)
  {
    MgSeq *s = run[r].s;
    s->step_pos0 = s->pos, s->step_t0 = run[r].off, s->step_n = run[r].len, s->step_id = f->steps;
    s->pos += (int32_t)run[r].len;
    s->back = s->back + run[r].len < MG_MAX_BACK ? s->back + run[r].len : MG_MAX_BACK;
  }
  return true;
}

bool mg_step_runs(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                  char err[OSMOS_ERR])
{
  return step_impl(f, seqs, lens, runs, tokens, NULL, 0, 0, err);
}

bool mg_step_spans(MgForward *f, MgSeq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   const MgSpan *spans, uint32_t n_spans, char err[OSMOS_ERR])
{
  return step_impl(f, seqs, lens, runs, tokens, spans, n_spans, 0, err);
}

bool mg_step(MgForward *f, MgSeq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !s || !n || !rows || rows > n || rows > f->logit_rows)
    return osmos_fail(err, "mg: invalid step token/row count");
  if (s->f != f)
    return osmos_fail(err, "mg: sequence of another forward");
  if (s->prompt_end && (uint64_t)s->pos + (n - rows) + 1u < s->prompt_end)
    return osmos_fail(err, "mg_step: requested rows suppressed by prompt_end");
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (!f->pin_logits)
  {
    const uint64_t before = f->bufs.bytes;
    if (!mg_pinned(&f->bufs, &f->pin_logits, (uint64_t)f->logit_rows * V * MG_F))
      return gpu_fail_alloc(f->ledger, err, "out of memory (logits pinned buffer)");
    f->fixed_bytes += f->bufs.bytes - before;
  }
  if (!step_impl(f, &s, &n, 1, tokens, NULL, 0, n - rows, err))
    return false;
  return hipMemcpy(f->pin_logits, f->logits, (uint64_t)rows * V * MG_F, hipMemcpyDeviceToHost) == hipSuccess ||
         osmos_fail(err, "mg: GPU copy failed (logits)");
}

const float *mg_logits(const MgForward *f) { return f ? f->pin_logits : NULL; }

static bool mg_kept_settle(void *ctx)
{
  MgForward *f = ctx;
  const bool ok = gpu_stream_wait(f->wait_ev, f->st, true);
  if (ok)
    f->st_busy = false;
  return ok;
}

void mg_kept(const MgForward *f, KeptView *k)
{
  if (!k)
    return;
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot,   f->rows,    f->logits, (uint32_t)f->w->geo.n_vocab, f->ids,
                    f->argmax, f->st,      f->pin_ids, mg_kept_settle,             (void *)f};
}

const float *mg_row_logits(const MgForward *f, uint32_t row)
{
  KeptView k;
  mg_kept(f, &k);
  return kept_row(&k, row);
}

bool mg_greedy(MgForward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  osmos_clear(err);
  KeptView k;
  mg_kept(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}
