/* the mc5 forward's step (osmos/mc5/forward.h): the runs checked, their pages reserved, the embedding, the layers
   (hip_mc5_layer.c), the kept rows' final norm and head - the reference's order, one stream */
#include <stdio.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/kept.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"
#include "mc5_impl.h"
#include "osmos/err.h"

void mc5_forward_tap(Mc5Forward *f, mc5_tap_fn fn, void *arg) { f->tap = fn, f->tap_arg = arg; }
void mc5_forward_probe(Mc5Forward *f, OsmosProbe fn, void *arg) { f->probe = fn, f->probe_arg = arg; }

/* the embedding, the first norm, the layers (a tap after each), the kept rows' residuals gathered, their norm, the head */
static bool launches(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, uint32_t kept, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  double t = f->pf.on > 1 ? mc5_now() : 0;
  const bool x16_0 = n <= f->x16_rows && g->n_layers > 0 && mc5_attn_x16(f, 0);
  bool ok = ops_embed(f->w->embed->type, mc5_dev(f, f->w->embed), D, f->tok, n, 1, f->h, f->st) &&
            (x16_0 ? ops_rms_x16(f->h, D, D, mc5_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, f->xn, D, f->x16,
                                 f->overflow, f->st)
                   : ops_rms(f->h, D, D, mc5_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, f->xn, D, f->st)) &&
            mc5_part(f, 11, &t);
  const uint64_t T = f->df ? (uint64_t)f->df->geo.n_taps * D : 0; /* a token's taps (the drafter's) */
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    ok = mc5_layer(f, run, runs, n, l, read);
    if (ok && f->df && f->tap_of[l] >= 0) /* the drafter's feature: the layer's output, every row of the step */
      ok = hipMemcpy2DAsync(f->taps + (uint64_t)f->tap_of[l] * D, T * F, f->h, (uint64_t)D * F, (uint64_t)D * F, n,
                            hipMemcpyDeviceToDevice, (hipStream_t)f->st) == hipSuccess;
    if (ok && f->tap && (ok = gpu_stream_drain((void *)f->st)))
      f->tap(f->tap_arg, l, f->h, n, D);
  }
  const float *hk = kept == n ? f->h : f->hk;
  if (kept && kept < n)
  {
    uint32_t first = n, last = 0;
    for (uint32_t row = 0; row < n; row++)
      if (f->slot[row] >= 0)
      {
        if (first == n)
          first = row;
        last = row;
      }
    if (last - first + 1 == kept)
      hk = f->h + (uint64_t)first * D;
    else
      for (uint32_t row = 0; ok && row < n;)
      {
        if (f->slot[row] < 0)
        {
          row++;
          continue;
        }
        uint32_t end = row + 1;
        while (end < n && f->slot[end] == f->slot[row] + (int32_t)(end - row))
          end++;
        ok = hipMemcpyAsync(f->hk + (uint64_t)f->slot[row] * D, f->h + (uint64_t)row * D,
                            (uint64_t)(end - row) * D * F, hipMemcpyDeviceToDevice, (hipStream_t)f->st) == hipSuccess;
        row = end;
      }
  }
  t = f->pf.on > 1 ? mc5_now() : 0;
  if (ok && kept)
  {
    const GgufTensor *ot = f->w->output;
    const uint32_t v16 = V & ~15u, rem = V - v16;
    const bool head_mm = v16 && (!rem || !(V % 8)) && mm_known(ot->type) && mm_fits(ot->type, v16, D);
    const bool head_x16 = head_mm && kept <= f->x16_rows;
    ok = (head_x16 ? ops_rms_x16(hk, D, D, mc5_fv(f, f->w->output_norm), g->rms_eps, kept, f->xf, D, f->x16,
                                 f->overflow, f->st)
                   : ops_rms(hk, D, D, mc5_fv(f, f->w->output_norm), g->rms_eps, kept, f->xf, D, f->st)) &&
         mc5_seen(f, "head_x", -1, f->xf, (uint64_t)kept * D, false);
    if (ok && head_mm)
    {
      const uint8_t *ow = mc5_dev(f, ot);
      ok = (head_x16 ? mm_tokens_x16(ot->type, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, f->x16, kept, f->st)
                     : mm_tokens(ot->type, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, f->xf, D, kept, f->x16,
                                 f->overflow, false, f->st)) &&
           (!rem || mv_strided(ot->type, ow + (uint64_t)v16 * (ot->bytes / V), rem, D, f->xf, D, kept, f->logits + v16,
                               V, f->st));
    }
    else if (ok)
      ok = mc5_mat(f, ot, V, D, f->xf, kept, f->logits, read);
  }
  return ok && mc5_part(f, 11, &t);
}

/* the step (mc5_step_runs); keep_from: rows below it not kept whatever the prompts say (mc5_step's: its last rows) */
static bool step(Mc5Forward *f, Mc5Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                 bool read, uint32_t keep_from, char *err)
{
  if (!f || !seqs || !lens || !tokens || !runs || runs > MC5_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or past MC5_MAX_RUNS runs");
  f->kv_full = false;
  if (!overflow_settle(&f->ovf, err))
    return false;
  f->rows = 0; /* no row kept until the step runs */
  Mc5Run run[MC5_MAX_RUNS];
  uint32_t n = 0, kept = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    Mc5Seq *s = seqs[r];
    if (!s || s->f != f || !lens[r])
      return osmos_fail(err, "a run of no sequence, of another forward, or of no tokens");
    if (s->broken)
      return osmos_fail(err, "a sequence after a failed step: load it, or make another");
    for (uint32_t k = 0; k < r; k++)
      if (seqs[k] == s)
        return osmos_fail(err, "a sequence twice in one step");
    if ((uint64_t)n + lens[r] > f->max_tokens || (uint64_t)s->pos + lens[r] > f->max_ctx)
      return osmos_fail(err, "the tokens past the forward's step, or a sequence past its context");
    run[r] = (Mc5Run){s, n, lens[r]};
    for (uint32_t t = 0; t < lens[r]; t++)
    {
      const bool keep = n + t >= keep_from && (!s->prompt_end || s->pos + t + 1 >= s->prompt_end);
      f->slot[n + t] = keep ? (int32_t)kept : -1;
      kept += keep;
    }
    n += lens[r];
  }
  if (kept > f->logit_rows)
    return osmos_fail(err, "a step's kept rows past the logits' (Mc5Options' logit_rows)");
  for (uint32_t i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
  { /* every run's pages reserved before any state moves: a full pool refuses, no sequence broken */
    KvSeqPages *sp[MC5_MAX_RUNS];
    uint64_t need[MC5_MAX_RUNS];
    for (uint32_t r = 0; r < runs; r++)
      sp[r] = &run[r].s->kv, need[r] = (uint64_t)run[r].s->pos + run[r].len;
    if (!kv_pool_reserve_gpu(f->kv_pool, sp, need, runs, f->st, &f->kv_full, err))
      return false;
  }
  memcpy(f->pin_tok, tokens, (size_t)n * 4);
  f->pf.read = read, f->pf.steps += f->pf.on > 1 && !read;
  bool ok = hipMemcpyAsync(f->tok, f->pin_tok, (size_t)n * 4, hipMemcpyHostToDevice, (hipStream_t)f->st) == hipSuccess &&
            launches(f, run, runs, n, kept, read) && overflow_read(&f->ovf, f->st);
  const bool drained = gpu_stream_wait(f->wait_ev, f->st, !read);
  ok = ok && drained;
  const int32_t over = ok ? f->pin_flags[0] : 0, fault = ok ? f->pin_flags[1] : 0;
  f->rows = ok && !over && !fault ? n : 0;
  if (!ok || over || fault)
  {
    if (!drained)
      (void)gpu_stream_drain((void *)f->st);
    (void)gpu_stream_drain((void *)f->s2);
    if (f->ex.mem)
      membrane_end(f->ex.mem); /* release holds only after all GPU streams are drained */
    for (uint32_t r = 0; r < runs; r++)
      kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos), run[r].s->broken = true;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->ovf, rerr); /* (failing: owed, the next step says so) */
    return osmos_fail(err, "%s", over    ? "an activation past f16's range (the step refused)"
                                 : fault ? "the router picked an expert out of range or twice (the step refused)"
                                         : "a GPU call failed in the step (its sequences refused until a load)");
  }
  if (f->ex.mem)
    membrane_end(f->ex.mem); /* the step's holds ended (its experts' kernels done) */
  f->steps++;
  for (uint32_t r = 0; r < runs; r++)
  {
    Mc5Seq *s = run[r].s;
    s->step_pos0 = s->pos, s->step_t0 = run[r].off, s->step_n = run[r].len, s->step_id = f->steps; /* its taps' rows */
    s->pos += (int32_t)run[r].len;
    s->back = s->back + run[r].len < MC5_MAX_BACK ? s->back + run[r].len : MC5_MAX_BACK;
  }
  return true;
}

bool mc5_step_runs(Mc5Forward *f, Mc5Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, false, 0, err);
}

bool mc5_step_read(Mc5Forward *f, Mc5Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                   char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, true, 0, err);
}

bool mc5_step(Mc5Forward *f, Mc5Seq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[OSMOS_ERR])
{
  if (!f || !s || !n || !rows || rows > n || rows > f->logit_rows)
    return osmos_fail(err, "a step of no tokens, or more rows than tokens or the logits'");
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (!f->pin_logits && !mc5_pinned(&f->bufs, &f->pin_logits, (uint64_t)f->logit_rows * V * F))
    return osmos_fail(err, "out of memory (the logits' pinned buffer)");
  if (!step(f, &s, &n, 1, tokens, n > MC5_MV_TOKENS, n - rows, err))
    return false;
  return hipMemcpy(f->pin_logits, f->logits, (uint64_t)rows * V * F, hipMemcpyDeviceToHost) == hipSuccess ||
         osmos_fail(err, "a GPU call failed (the logits' copy)");
}

const float *mc5_logits(const Mc5Forward *f) { return f ? f->pin_logits : NULL; }

void mc5_kept(const Mc5Forward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot, f->rows, f->logits, (uint32_t)f->w->geo.n_vocab, f->ids, f->argmax, f->st, NULL, NULL, NULL};
}

const float *mc5_row_logits(const Mc5Forward *f, uint32_t row)
{
  KeptView k;
  mc5_kept(f, &k);
  return kept_row(&k, row);
}

bool mc5_greedy(Mc5Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  KeptView k;
  mc5_kept(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}

