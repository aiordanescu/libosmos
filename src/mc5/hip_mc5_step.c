/* the mc5 forward's step (osmos/mc5/forward.h): the runs checked, their pages reserved, the embedding, the layers
   (hip_mc5_layer.c), the kept rows' final norm and head - the reference's order, one stream */
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

void mc5_forward_tap(Mc5Forward *f, mc5_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

void mc5_forward_probe(Mc5Forward *f, OsmosProbe fn, void *arg)
{
  if (f)
    f->probe = fn, f->probe_arg = arg;
}

/* the embedding, the first norm, the layers (a tap after each), the kept rows' residuals gathered, their norm, the head */
static bool launches(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, uint32_t kept, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  double t = f->pf.on > 1 ? osmos_now_s() : 0;
  const bool x16_0 = !f->probe && n <= f->x16_rows && g->n_layers > 0 && mc5_attn_x16(f, 0);
  float *xn0 = (x16_0 && mc5_attn_all_mm(f, 0)) ? NULL : f->xn;
  bool ok = ops_embed(f->w->embed->type, mc5_dev(f, f->w->embed), D, f->tok, n, 1, f->h, f->st) &&
            osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_EMBED, -1, f->h, n, D, f->st) &&
            (x16_0 ? ops_rms_x16(f->h, D, D, mc5_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, xn0, D, f->x16,
                                 f->overflow, f->st)
                   : ops_rms(f->h, D, D, mc5_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, f->xn, D, f->st)) &&
            mc5_part(f, 10, &t);
  const GgufTensor *ot = f->w->output;
  const uint32_t oty = mc5_type(f, ot);
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const bool head_mm = v16 && (!rem || !(V % 8)) && mm_known(oty) && mm_fits(oty, v16, D);
  const bool head_x16 = !f->probe && head_mm && kept <= f->x16_rows;
  const bool fuse_out = kept == n && !f->probe && !f->tap && g->n_layers > 0;
  const uint64_t T = f->df ? (uint64_t)f->df->geo.n_taps * D : 0; /* a token's taps (the drafter's) */
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    bool tap_done = false;
    ok = mc5_layer(f, run, runs, n, l, read, fuse_out && l + 1 == g->n_layers, head_x16, rem != 0, &tap_done);
    if (ok && f->df && f->tap_of[l] >= 0 && !tap_done) /* fallback copy if layer didn't fuse the tap write */
      ok = hipMemcpy2DAsync(f->taps + (uint64_t)f->tap_of[l] * D, T * F, f->h, (uint64_t)D * F, (uint64_t)D * F, n,
                            hipMemcpyDeviceToDevice, (hipStream_t)f->st) == hipSuccess;
    if (ok && f->tap && (ok = gpu_stream_drain((void *)f->st)))
      f->tap(f->tap_arg, l, f->h, n, D);
  }
  const float *hk = f->h;
  if (ok && kept && kept < n)
    ok = (hk = kept_gather_device(f->h, D, f->slot, n, kept, f->hk, f->st)) != NULL;
  t = f->pf.on > 1 ? osmos_now_s() : 0;
  if (ok && kept)
  {
    const float *head_in = fuse_out ? f->xn : f->xf;
    if (!fuse_out)
    {
      float *xf_dst = (head_x16 && !rem) ? NULL : f->xf;
      ok = (head_x16 ? ops_rms_x16(hk, D, D, mc5_fv(f, f->w->output_norm), g->rms_eps, kept, xf_dst, D, f->x16,
                                   f->overflow, f->st)
                     : ops_rms(hk, D, D, mc5_fv(f, f->w->output_norm), g->rms_eps, kept, f->xf, D, f->st)) &&
           mc5_seen(f, "head_x", -1, f->xf, (uint64_t)kept * D, false);
    }
    if (ok && head_mm)
    {
      const uint8_t *ow = mc5_dev(f, ot);
      const uint64_t orb = gpu_tensor_bytes_dq(ot, mc5_dq_type(f, ot)) / V;
      ok = (head_x16 ? mm_tokens_x16(oty, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, f->x16, kept, f->st)
                     : mm_tokens(oty, ow, v16, f->logits, V, NULL, 0, NULL, 0, D, head_in, D, kept, f->x16,
                                 f->overflow, false, f->st)) &&
           (!rem || mv_strided(oty, ow + (uint64_t)v16 * orb, rem, D, head_in, D, kept, f->logits + v16, V, f->st));
    }
    else if (ok)
      ok = mc5_mat(f, ot, V, D, head_in, kept, f->logits);
  }
  return ok && mc5_part(f, 10, &t);
}

typedef struct Mc5StepCheckCtx
{
  const Mc5Forward *f;
  bool read;
} Mc5StepCheckCtx;

static bool mc5_step_extra(void *ctx, uint32_t n, uint32_t kept, char err[OSMOS_ERR])
{
  (void)kept;
  const Mc5StepCheckCtx *c = ctx;
  const Mc5Forward *f = c->f;
  if (!c->read && !f->w4a4_experts && f->w->geo.n_layers > f->w->geo.n_dense &&
      (uint64_t)n * (uint64_t)f->w->geo.n_used > MV_MAX_GROUP)
    for (int l = f->w->geo.n_dense; l < f->w->geo.n_layers; l++)
      if (!mc5_moe_q8(f, l))
        return osmos_fail(err, "tokens * expert_used_count past MV_MAX_GROUP (use mc5_step_read or int8 experts)");
  return true;
}

/* the step (mc5_step_runs); keep_from: rows below it not kept whatever the prompts say (mc5_step's: its last rows) */
static bool step(Mc5Forward *f, Mc5Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                 bool read, uint32_t keep_from, char *err)
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "no forward, sequences or tokens, or past MC5_MAX_RUNS runs");
  f->kv_full = false;
  f->rows = 0; /* no row kept until the step runs */
  if (!seqs || !lens || !tokens || !runs || runs > MC5_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or past MC5_MAX_RUNS runs");
  if (!overflow_settle(&f->ovf, err))
    return false;
  StepRunIn in[MC5_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    Mc5Seq *s = seqs[r];
    in[r] = s ? (StepRunIn){s->f, s, s->pos, lens[r], s->prompt_end, s->broken, &s->kv} : (StepRunIn){0};
  }
  Mc5StepCheckCtx chk = {f, read};
  StepPlan plan;
  if (!step_validate_and_reserve(in, runs, MC5_MAX_RUNS, f, tokens, f->w->geo.n_vocab, f->max_tokens, f->max_ctx,
                                 f->logit_rows, keep_from, true, mc5_step_extra, &chk, f->kv_pool, f->st, &f->kv_full,
                                 f->slot, &plan, err))
    return false;
  const uint32_t n = plan.n_tokens, kept = plan.kept;
  Mc5Run run[MC5_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
    run[r] = (Mc5Run){seqs[r], plan.off[r], lens[r]};
  /* coherent mapped pin_tok: prior step() already drained f->st, and async dspark_seed never reads f->tok */
  memcpy(f->pin_tok, tokens, (size_t)n * 4);
  const double t0 = f->pf.on > 0 ? osmos_now_s() : 0.0;
  f->pf.read = read;
  bool ok = launches(f, run, runs, n, kept, read);
  const bool drained = gpu_stream_wait(f->wait_ev, f->st, !read);
  if (drained)
    f->st_busy = false;
  ok = ok && drained;
  const int32_t over = ok ? f->pin_flags[0] : 0, fault = ok ? f->pin_flags[1] : 0;
  f->rows = ok && !over && !fault ? n : 0;
  if (!ok || over || fault)
  {
    const bool st_ok = drained || gpu_stream_drain((void *)f->st);
    if (st_ok)
      f->st_busy = false;
    const bool s2_ok = gpu_stream_drain((void *)f->s2);
    for (uint32_t r = 0; r < runs; r++)
      run[r].s->broken = true;
    if (st_ok && s2_ok)
    {
      if (f->ex.mem)
        membrane_end(f->ex.mem); /* release holds ONLY after both GPU streams are confirmed drained */
      for (uint32_t r = 0; r < runs; r++)
        kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos);
      char rerr[OSMOS_ERR] = "";
      overflow_reset(&f->ovf, rerr); /* (failing: owed, the next step says so) */
    }
    else
    {
      f->ovf.owed = true;
    }
    return osmos_fail(err, "%s", over    ? "an activation past f16's range (the step refused)"
                                 : fault ? "the router picked an expert out of range or twice (the step refused)"
                                         : "a GPU call failed in the step (its sequences refused until a load)");
  }
  if (f->pf.on > 0)
  {
    const double dt = osmos_now_s() - t0;
    if (read)
      f->pf.read_steps++, f->pf.read_wall_s += dt;
    else
      f->pf.dec_steps++, f->pf.dec_wall_s += dt;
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
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !s || !n || !rows || rows > n || rows > f->logit_rows)
    return osmos_fail(err, "a step of no tokens, or more rows than tokens or the logits'");
  if (s->f != f)
    return osmos_fail(err, "a sequence of another forward");
  if (s->prompt_end && (uint64_t)s->pos + (n - rows) + 1 < s->prompt_end)
    return osmos_fail(err, "mc5_step: requested rows suppressed by prompt_end");
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (!kept_ensure_pin_logits(&f->bufs, f->ledger, &f->pin_logits, &f->fixed_bytes, f->logit_rows, V, err))
    return false;
  if (!step(f, &s, &n, 1, tokens, n > MC5_MV_TOKENS, n - rows, err))
    return false;
  return kept_copy_host_logits(f->pin_logits, f->logits, rows, V, err);
}

const float *mc5_logits(const Mc5Forward *f) { return f ? f->pin_logits : NULL; }

static bool mc5_kept_settle(void *ctx)
{
  Mc5Forward *f = ctx;
  const bool ok = gpu_stream_wait(f->wait_ev, f->st, true);
  if (ok)
    f->st_busy = false;
  return ok;
}

void mc5_kept(const Mc5Forward *f, KeptView *k)
{
  if (!k)
    return;
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot,   f->rows,    f->logits,       (uint32_t)f->w->geo.n_vocab,
                    f->ids,    f->argmax,  f->st,           f->pin_ids,
                    mc5_kept_settle,       (void *)f, NULL};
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
  return kept_greedy_err(&k, row0, rows, ids, err);
}
