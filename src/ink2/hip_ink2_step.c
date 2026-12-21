/* Inkling-2 forward step orchestration, LM head, and kept-logits view (osmos/ink2/forward.h) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/run/gpu.h"

static int slot_layer(const Ink2Geometry *g, int step, int *pass_out, int *slot_out)
{
  const int core = g->loop.passes ? g->loop.end - g->loop.start : 0;
  const int passes = core ? g->loop.passes : 1;
  const int cs = core ? g->loop.start : g->n_layers;
  const int in = step - cs;
  const int pass = core && in >= 0 && in < passes * core ? in / core : -1;
  const int l = pass >= 0 ? cs + in % core : step < cs ? step : step - (passes - 1) * core;
  if (pass_out)
    *pass_out = pass;
  if (slot_out)
    *slot_out = pass > 0 ? g->n_layers + (pass - 1) * core + in % core : l;
  return l;
}

static bool run(Ink2Forward *f, Ink2Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tok,
                uint32_t n, char *err)
{
  const Ink2Weights *W = f->w;
  const Ink2Geometry *g = &W->geo;
  const uint32_t C = (uint32_t)g->n_embd, taps = (uint32_t)g->conv, maxb = f->maxb;
  uint32_t at[INK2_MAX_RUNS];
  for (uint32_t r = 0, a = 0; r < runs; a += lens[r++])
    at[r] = a;
  const bool bare = g->keys == INK2_KEYS_UNSLOTH_SMALL;
  const float res_scale = 1.0f / sqrtf((float)C), conv_res = bare ? 0.0f : 1.0f,
              conv_scale = bare ? 1.0f : 1.0f / sqrtf((float)taps + 1),
              dyn_scale = bare ? 1.0f : 1.0f / sqrtf(2.0f * taps + 1);
#define GPU(x)                                                                                                         \
  do                                                                                                                   \
  {                                                                                                                    \
    if (!(x))                                                                                                          \
      return osmos_fail(err, "a GPU call failed: " #x);                                                                \
  } while (0)
  ink2_pf(f, -1);
  memcpy(f->pin_tok, tok, (size_t)n * 4); /* coherent mapped -> f->ids_d visible directly on device */
  GPU(ops_embed(W->embed->type, f->embed, C, f->ids_d, n, 1, f->h, f->st));
  GPU(ops_rms(f->h, C, C, f->embed_norm, g->rms_eps, n, f->h, C, f->st));
  for (uint32_t r = 0; r < runs; r++)
    for (int c = 0; c < INK2_CONVS; c++)
      for (int sl = 0; sl < g->n_slots; sl++)
        GPU(ink2_tail_room(&seqs[r]->conv[sl][c], lens[r], f->scratch, f->scratch_bytes, f->st));
  uint32_t nb = 0;
  f->passes++;
  ink2_pf(f, PF_HEAD);
  for (uint32_t r = 0; (f->mtp || f->df) && r < runs; r++)
    seqs[r]->tap_row0 = at[r], seqs[r]->tap_n = lens[r], seqs[r]->tap_pos0 = seqs[r]->pos, seqs[r]->tap_step = f->steps;

  const int core = g->loop.passes ? g->loop.end - g->loop.start : 0, cs = core ? g->loop.start : g->n_layers;
  const uint64_t nC = (uint64_t)n * C;
  uint32_t pre_nb = 0, nbank = 0;
  for (int step = 0; step < g->n_slots; step++)
  {
    int pass = -1, slot = 0;
    const int l = slot_layer(g, step, &pass, &slot);
    const int next_l = step + 1 < g->n_slots ? slot_layer(g, step + 1, NULL, NULL) : -1;
    const bool looped = pass > 0;
    if (core && step == cs)
    {
      GPU(hipMemcpyAsync(f->pre_h, f->h, nC * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
      pre_nb = nb;
    }
    if (looped && l == cs)
    {
      nbank = nb - pre_nb - 1;
      if (nbank > f->maxbank)
        return osmos_fail(err, "a pass's blocks past the loop's bank");
      if (nbank)
        GPU(hipMemcpy2DAsync(f->bank, (uint64_t)f->maxbank * C * 4, f->blocks + (uint64_t)(pre_nb + 1) * C,
                             (uint64_t)maxb * C * 4, (uint64_t)nbank * C * 4, n, hipMemcpyDeviceToDevice,
                             f->st) == hipSuccess);
      GPU(hipMemcpyAsync(f->bank_out, f->h, nC * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess &&
          hipMemcpyAsync(f->h, f->pre_h, nC * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
      nb = pre_nb;
    }
    if (!ink2_run_layer(f, seqs, lens, at, runs, n, step, l, next_l, slot, looped, &nb, nbank, res_scale, conv_res,
                        conv_scale, dyn_scale, err))
      return false;
  }
  ink2_pf(f, PF_MID);

  /* Phase C: final norm & LM head on kept rows */
  const uint32_t VR = (uint32_t)W->output->dims[1], V = f->vocab, slot0 = f->n_slots;
  const uint32_t out_type = ink2_type(W->output);
  const bool head_mm = ink2_mm_takes(f, out_type, VR, C);
  uint32_t first[INK2_MAX_RUNS], kept = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint32_t pos = (uint32_t)seqs[r]->pos, end = seqs[r]->prompt_end;
    first[r] = end && end - 1 > pos ? (end - 1 - pos < lens[r] ? end - 1 - pos : lens[r]) : 0;
    for (uint32_t t = 0; t < lens[r]; t++)
      f->slot[at[r] + t] = t >= first[r] ? (int32_t)(slot0 + kept + t - first[r]) : -1;
    kept += lens[r] - first[r];
  }
  if (slot0 + kept > f->logit_rows)
    return osmos_fail(err, "a step's kept rows past the logits' (Ink2Options' logit_rows)");
  f->n_slots += kept;
  bool head_x16 = false;
  const float *xk = f->xn;
  if (kept && !f->mtp && !f->df && runs == 1)
  {
    GPU(ink2_attn_res(f->out_res_q, 1, f->blocks + (uint64_t)first[0] * maxb * C, nb, maxb,
                      f->h + (uint64_t)first[0] * C, kept, C, g->rms_eps, res_scale, f->tmp, f->res_sc, f->st));
    if (head_mm && kept <= f->x16_rows)
    {
      GPU(ops_rms_x16(f->tmp, C, C, f->out_norm, g->rms_eps, kept, NULL, C, f->x16, f->overflow, f->st));
      head_x16 = true;
    }
    else
      GPU(ops_rms(f->tmp, C, C, f->out_norm, g->rms_eps, kept, f->xn, C, f->st));
  }
  else if (kept || f->mtp || f->df)
  {
    GPU(ink2_attn_res(f->out_res_q, 1, f->blocks, nb, maxb, f->h, n, C, g->rms_eps, res_scale, f->tmp, f->res_sc,
                      f->st));
    const bool compact = kept && (runs == 1 ? first[0] == 0 : kept == n);
    if (compact && head_mm && kept <= f->x16_rows)
    {
      GPU(ops_rms_x16(f->tmp, C, C, f->out_norm, g->rms_eps, n, f->xn, C, f->x16, f->overflow, f->st));
      head_x16 = true;
    }
    else
      GPU(ops_rms(f->tmp, C, C, f->out_norm, g->rms_eps, n, f->xn, C, f->st));
    if (f->mtp)
      GPU(ink2_mtp_tap(f, f->mtp->n_taps - 1, f->xn, n));
    else if (f->df)
      GPU(ink2_df_tap(f, f->df->geo.n_taps - 1, f->xn, n));
    xk = f->xn + (uint64_t)first[0] * C;
    if (runs > 1 && kept && kept < n)
    {
      for (uint32_t r = 0, to = 0; r < runs; to += lens[r] - first[r], r++)
        if (lens[r] > first[r])
          GPU(hipMemcpyAsync(f->tmp + (uint64_t)to * C, f->xn + (uint64_t)(at[r] + first[r]) * C,
                             (uint64_t)(lens[r] - first[r]) * C * 4, hipMemcpyDeviceToDevice, f->st) == hipSuccess);
      xk = f->tmp;
    }
  }
  const bool need_slice = head_mm && (V % MM_TILE != 0);
  const uint32_t V16 = need_slice ? (V + MM_TILE - 1) / MM_TILE * MM_TILE : V;
  for (uint32_t a = 0; a < kept; a += f->head_rows)
  {
    const uint32_t k = kept - a < f->head_rows ? kept - a : f->head_rows;
    float *dst = f->logits + (uint64_t)(slot0 + a) * V;
    float *out_y = need_slice ? f->head : dst;
    if (!head_mm)
      GPU(mv_strided(out_type, f->output, V, C, xk + (uint64_t)a * C, C, k, dst, V, f->st));
    else if (head_x16 && a % MM_TILE == 0)
      GPU(mm_tokens_x16(out_type, f->output, V16, out_y, V16, NULL, 0, NULL, 0, C,
                        (const uint8_t *)f->x16 + (uint64_t)a * C * 2, k, f->st));
    else
      GPU(mm_tokens(out_type, f->output, V16, out_y, V16, NULL, 0, NULL, 0, C, xk + (uint64_t)a * C, C, k, f->x16,
                    f->overflow, false, f->st));
    if (need_slice)
      GPU(ink2_softcap_slice(dst, f->head, V, V16, k, g->logit_softcap, f->st));
  }
  if (kept && !need_slice)
    GPU(ops_softcap(f->logits + (uint64_t)slot0 * V, (uint64_t)kept * V, g->logit_softcap, f->st));
#undef GPU
  ink2_pf(f, PF_HEAD);
  const int kind = n > MV_MAX_TOKENS;
  for (int b = 0; f->pf.on && b < PF_N; b++)
    f->pf.total[kind][b] += f->pf.step[b], f->pf.step[b] = 0;
  if (f->pf.on)
    f->pf.tokens[kind] += n, f->pf.steps[kind]++;
  return true;
}

uint64_t ink2_forward_passes(const Ink2Forward *f) { return f ? f->passes : 0; }

void ink2_forward_tap(Ink2Forward *f, ink2_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

bool ink2_step(Ink2Forward *f, Ink2Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
               char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !seqs || !lens || !tokens || !runs || runs > INK2_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or a step's runs not 1 .. INK2_MAX_RUNS");
  f->kv_full = false;
  if (!overflow_settle(&f->ovf, err))
    return false;
  uint64_t total = 0, kept = 0;
  for (uint32_t i = 0; i < runs; i++)
  {
    if (!seqs[i] || seqs[i]->f != f || seqs[i]->failed || !lens[i])
      return osmos_fail(err, "a run of no tokens, or a sequence of another forward or failed");
    for (uint32_t j = 0; j < i; j++)
      if (seqs[j] == seqs[i])
        return osmos_fail(err, "a sequence twice in a step");
    if ((uint64_t)seqs[i]->pos + lens[i] > f->max_ctx)
      return osmos_fail(err, "a sequence past max_ctx");
    total += lens[i];
    const uint32_t pos = (uint32_t)seqs[i]->pos, end = seqs[i]->prompt_end;
    const uint32_t first = end && end - 1 > pos ? (end - 1 - pos < lens[i] ? end - 1 - pos : lens[i]) : 0;
    kept += lens[i] - first;
  }
  if (total > f->max_tokens)
    return osmos_fail(err, "a step's tokens past max_tokens");
  if (kept > f->logit_rows)
    return osmos_fail(err, "a step's kept rows past the logits' (Ink2Options' logit_rows)");
  for (uint64_t i = 0; i < total; i++)
    if (tokens[i] < 0 || tokens[i] >= f->w->geo.n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
  {
    KvSeqPages *qpages[INK2_MAX_RUNS];
    uint64_t need_tok[INK2_MAX_RUNS];
    for (uint32_t i = 0; i < runs; i++)
      qpages[i] = &seqs[i]->kv, need_tok[i] = (uint64_t)seqs[i]->pos + lens[i];
    if (!kv_pool_reserve_gpu(f->kv_pool, qpages, need_tok, runs, f->st, &f->kv_full, err))
      return false;
  }
  f->n = 0;
  for (uint32_t r = 0; r < f->max_tokens; r++)
    f->slot[r] = -1;
  f->n_slots = 0;
  f->step_q8 = f->q8_any && !f->reading && q8_enabled();
  f->steps++;
  f->st_busy = true;
  bool ok = run(f, seqs, lens, runs, tokens, (uint32_t)total, err);
  ok = ok && (gpu_stream_wait(f->wait_ev, f->st, total <= 64u) || osmos_fail(err, "a GPU call failed"));
  bool drained = ok;
  if (!ok)
    drained = gpu_stream_drain((void *)f->st);
  if (drained)
    f->st_busy = false;
  if (drained && f->mem)
    membrane_end(f->mem);
  const int32_t overflow = ok ? *f->pin_overflow : 0;
  if (ok && overflow)
    ok = osmos_fail(err, "an activation past f16's range: the step's results are not to be trusted");
  if (!ok)
  {
    char rerr_[OSMOS_ERR] = "";
    overflow_reset(&f->ovf, rerr_);
    for (uint32_t i = 0; i < runs; i++)
    {
      if (drained)
        kv_pool_trim(f->kv_pool, &seqs[i]->kv, (uint32_t)seqs[i]->pos);
      ink2_seq_fail(seqs[i]);
    }
    return false;
  }
  for (uint32_t r = 0; r < runs; r++)
  {
    Ink2Seq *s = seqs[r];
    s->pos += (int32_t)lens[r];
    const uint64_t nr64 = (uint64_t)s->reach + lens[r];
    s->reach = nr64 < INK2_MAX_BACK ? (uint32_t)nr64 : INK2_MAX_BACK;
  }
  f->n = (uint32_t)total;
  return true;
}

const float *ink2_logits(const Ink2Forward *f) { return f ? f->logits : NULL; }

static bool kept_settle(void *ctx)
{
  Ink2Forward *f = ctx;
  const bool ok = gpu_stream_wait(f->wait_ev, f->st, true);
  if (ok)
    f->st_busy = false;
  return ok;
}

void ink2_kept_view(const Ink2Forward *f, KeptView *k)
{
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot, f->n, f->logits, f->vocab, f->gid, f->amax, f->st, f->pin_tok, kept_settle, (void *)f};
}

const float *ink2_row_logits(const Ink2Forward *f, uint32_t row)
{
  KeptView k;
  ink2_kept_view(f, &k);
  return kept_row(&k, row);
}

bool ink2_kept(const Ink2Forward *f, uint32_t row) { return ink2_row_logits(f, row) != NULL; }

bool ink2_greedy(Ink2Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  KeptView k;
  ink2_kept_view(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return why ? osmos_fail(err, "%s", why) : true;
}
