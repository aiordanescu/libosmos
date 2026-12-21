/* LFM3 step orchestration, kept-row gather, final head, greedy picks, and LFM3_PROFILE=1/2 (osmos/lfm3/forward.h) */
#include <string.h>
#include <time.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

static double now_us(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static bool kept_settle(void *ctx)
{
  Lfm3Forward *f = ctx;
  const bool ok = gpu_stream_wait(f->wait_ev, f->st, true);
  if (ok)
    f->st_busy = false, f->tok_busy = false;
  return ok;
}

static bool step(Lfm3Forward *f, Lfm3Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                 bool read, uint32_t keep_from, bool honor_prompt, char *err)
{
  osmos_clear(err);
  if (!f || !seqs || !lens || !tokens || !runs || runs > LFM3_MAX_RUNS)
    return osmos_fail(err, "no forward, sequences or tokens, or past LFM3_MAX_RUNS runs");
  f->kv_full = false;
  f->rows = 0;
  if (!overflow_settle(&f->ovf, err))
    return false;
  lfm3_join_closer(f);

  Lfm3Run run[LFM3_MAX_RUNS];
  uint32_t n = 0, kept = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    Lfm3Seq *s = seqs[r];
    if (!s || s->f != f || !lens[r])
      return osmos_fail(err, "a run of no sequence, of another forward, or of no tokens");
    if (s->broken)
      return osmos_fail(err, "a sequence after a failed step: load it, or make another");
    for (uint32_t k = 0; k < r; k++)
      if (seqs[k] == s)
        return osmos_fail(err, "a sequence twice in one step");
    if ((uint64_t)n + lens[r] > f->max_tokens || (uint64_t)s->pos + lens[r] > f->max_ctx)
      return osmos_fail(err, "the tokens past the forward's step, or a sequence past its context");
    run[r] = (Lfm3Run){s, n, lens[r]};
    for (uint32_t t = 0; t < lens[r]; t++)
    {
      const bool keep = n + t >= keep_from && (!honor_prompt || !s->prompt_end || s->pos + t + 1 >= s->prompt_end);
      f->slot[n + t] = keep ? (int32_t)kept : -1;
      kept += keep;
    }
    n += lens[r];
  }
  if (kept > f->logit_rows)
    return osmos_fail(err, "a step's kept rows past the logits' (Lfm3Options' logit_rows)");
  const Lfm3Geometry *g = &f->w->geo;
  uint32_t stage[LFM3_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t end = (uint64_t)run[r].s->pos + run[r].len;
    stage[r] = run[r].s->stage;
    while (stage[r] + 1 < f->stages && end > f->stage[stage[r] + 1].from)
      stage[r]++;
  }
  for (uint32_t i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= g->n_vocab)
      return osmos_fail(err, "a token outside the vocabulary");
  {
    bool need_kv = false;
    KvSeqPages *sp[LFM3_MAX_RUNS];
    uint64_t target[LFM3_MAX_RUNS];
    for (uint32_t r = 0; r < runs; r++)
    {
      sp[r] = &run[r].s->kv, target[r] = (uint64_t)run[r].s->pos + run[r].len;
      if (target[r] > (uint64_t)sp[r]->n_pages * KV_PAGE_TOKENS)
        need_kv = true;
    }
    if (need_kv && !kv_pool_reserve_gpu(f->kv_pool, sp, target, runs, f->st, &f->kv_full, err))
      return false;
  }

  const double step_t0 = f->prof.level ? now_us() : 0.0;
  double part_t0 = f->prof.level >= 2 ? step_t0 : 0.0;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  bool ok = true;
  uint32_t prev_stage[LFM3_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
    prev_stage[r] = run[r].s->stage;
  for (uint32_t r = 0; ok && r < runs; r++)
  {
    Lfm3Seq *s = run[r].s;
    for (int l = 0; ok && stage[r] != s->stage && l < g->n_layers; l++)
      if (g->kind[l] == LFM3_FULL)
        ok = lfm3_kv_turn_paged(f->kc_pool[l], (uint32_t)s->pos, (uint32_t)g->n_kv_heads, (uint32_t)g->head_dim,
                                &f->rope_full[s->stage], &f->rope_full[stage[r]], s->kv.d_pages, KV_PAGE_TOKENS, f->st);
    if (ok && stage[r] != s->stage)
      s->stage = stage[r], s->back = 0;
  }
  /* Drain only if an earlier deferred step may still read coherent mapped pin_tok (async DFlash2 seed never reads it) */
  if (ok && f->tok_busy)
    ok = lfm3_drain_st(f);
  if (ok)
    memcpy(f->pin_tok, tokens, (size_t)n * 4);
  bool l0_all_w4 = false, l0_any_w4 = false;
  if (g->n_layers > 0)
    lfm3_op_w4a4(f, 0, &l0_all_w4, &l0_any_w4);
  bool xn16 = !l0_any_w4 && read && n <= f->x16_rows && g->n_layers > 0 && lfm3_op_takes(f, 0, D);
  ok = ok && ops_embed(f->w->embd->type, lfm3_dev(f, f->w->embd), D, f->tok, n, 1, f->h, f->st) &&
       (l0_any_w4 ? w4a4_rms_quant(f->h, D, lfm3_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, D,
                                   l0_all_w4 ? NULL : f->xn, D, &f->w4_d, f->st)
        : xn16    ? ops_rms_x16(f->h, D, D, lfm3_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, NULL, D, f->x16,
                                f->overflow, f->st)
                  : ops_rms(f->h, D, D, lfm3_fv(f, f->w->layer[0].attn_norm), g->rms_eps, n, f->xn, D, f->st));
  if (f->prof.level >= 2)
  {
    (void)gpu_stream_drain((void *)f->st);
    const double t1 = now_us();
    f->prof.t_emb += t1 - part_t0;
    part_t0 = t1;
  }
  /* Fuse final out_norm into last layer's post_ffn_norm when every token is kept (decode/verify): -1 launch + -1 f->h read */
  const bool fuse_out = kept == n && !f->tap && g->n_layers > 0;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    ok = lfm3_layer(f, run, runs, l, n, read, fuse_out && l + 1 == g->n_layers, &xn16, err);
    if (ok && f->tap && (ok = gpu_stream_drain((void *)f->st)))
      f->tap(f->tap_arg, l, "residual", f->h, n, D);
  }
  if (f->prof.level >= 2)
    part_t0 = now_us();
  const float *h_kept = NULL;
  if (ok && kept)
    ok = (h_kept = kept_gather_device(f->h, D, f->slot, n, kept, f->hk, f->st)) != NULL &&
         (fuse_out || ops_rms(h_kept, D, D, lfm3_fv(f, f->w->out_norm), g->rms_eps, kept, f->xf, D, f->st)) &&
         mv_strided(f->head_type, f->head, V, D, f->xf, D, kept, f->logits, V, f->st);
  if (f->prof.level >= 2)
  {
    (void)gpu_stream_drain((void *)f->st);
    const double t1 = now_us();
    f->prof.t_head += t1 - part_t0;
    part_t0 = t1;
  }
  /* Defer host sync on decode/verify steps (!read && honor_prompt && kept) so osmos_greedy / osmos_sample_batch
     run back-to-back on f->st with a single wait; coherent mapped overflow still checked synchronously on read */
  const bool need_sync = read || !honor_prompt || !kept || f->prof.level != 0;
  if (ok && need_sync)
    ok = gpu_stream_wait(f->wait_ev, f->st, !read);
  if (ok)
    f->st_busy = !need_sync, f->tok_busy = !need_sync;
  if (f->prof.level >= 2)
    f->prof.t_wait += now_us() - part_t0;
  const int32_t over = ok && read ? *f->pin_overflow : 0;
  f->rows = ok && !over ? n : 0;
  if (!ok || over)
  {
    lfm3_join_closer(f);
    const bool npu_drained = !f->npu_st || gpu_stream_drain(f->npu_st);
    const bool st_drained = gpu_stream_drain((void *)f->st);
    if (st_drained)
      f->st_busy = false, f->tok_busy = false;
    for (uint32_t r = 0; r < runs; r++)
    {
      run[r].s->stage = prev_stage[r];
      if (st_drained && npu_drained)
        kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos);
      run[r].s->broken = true;
    }
    if (read)
    {
      if (st_drained)
      {
        char rerr_[OSMOS_ERR] = "";
        (void)overflow_reset(&f->ovf, rerr_);
      }
      else
        f->ovf.owed = true;
    }
    if (err && err[0])
      return false;
    return osmos_fail(err, "%s",
                      over ? "an activation past f16's range in a read (the step refused)"
                           : "a GPU call failed in the step (its sequences refused until a load)");
  }
  f->steps++;
  const uint32_t conv_ring = lfm3_conv_ring(g);
  for (uint32_t r = 0; r < runs; r++)
  {
    Lfm3Seq *s = run[r].s;
    s->step_pos0 = s->pos, s->step_t0 = run[r].off, s->step_n = run[r].len, s->step_id = f->steps;
    s->pos += (int32_t)run[r].len, s->cur = (uint32_t)(((uint64_t)s->cur + run[r].len) % conv_ring);
    if (f->lsa)
      s->closed = (uint32_t)s->pos / LSA_WINDOW;
    s->back = s->back + run[r].len < LFM3_MAX_BACK ? s->back + run[r].len : LFM3_MAX_BACK;
  }
  if (f->prof.level)
  {
    const double dt = now_us() - step_t0;
    if (read)
      f->prof.rd_steps++, f->prof.rd_toks += n, f->prof.rd_us += dt;
    else
      f->prof.dec_steps++, f->prof.dec_toks += n, f->prof.dec_us += dt;
  }
  return true;
}

bool lfm3_step_runs(Lfm3Forward *f, Lfm3Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                    char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, false, 0, true, err);
}

bool lfm3_step_read(Lfm3Forward *f, Lfm3Seq *const *seqs, const uint32_t *lens, uint32_t runs, const int32_t *tokens,
                    char err[OSMOS_ERR])
{
  return step(f, seqs, lens, runs, tokens, true, 0, true, err);
}

bool lfm3_step(Lfm3Forward *f, Lfm3Seq *s, const int32_t *tokens, uint32_t n, uint32_t rows, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !s || !n || !rows || rows > n || rows > f->logit_rows)
    return osmos_fail(err, "a step of no tokens, or more rows than tokens or the logits'");
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  /* Allocate host staging BEFORE running step() so allocation failure leaves sequence state untouched */
  if (!f->pin_logits && !lfm3_pinned(&f->bufs, &f->pin_logits, (uint64_t)f->logit_rows * V * F))
    return gpu_fail_alloc(f->ledger, err, "out of pinned host memory (the logits)");
  if (!step(f, &s, &n, 1, tokens, n > LFM3_MV_TOKENS, n - rows, false, err))
    return false;
  return hipMemcpy(f->pin_logits, f->logits, (uint64_t)rows * V * F, hipMemcpyDeviceToHost) == hipSuccess ||
         osmos_fail(err, "a GPU call failed (the logits' copy)");
}

const float *lfm3_logits(const Lfm3Forward *f) { return f ? f->pin_logits : NULL; }

void lfm3_kept(const Lfm3Forward *f, KeptView *k)
{
  if (!k)
    return;
  *k = (KeptView){0};
  if (f)
    *k = (KeptView){f->slot, f->rows, f->logits, (uint32_t)f->w->geo.n_vocab, f->ids, f->argmax, f->st, f->pin_ids,
                    kept_settle, (void *)f};
}

const float *lfm3_row_logits(const Lfm3Forward *f, uint32_t row)
{
  if (f && f->st_busy && !lfm3_drain_st((Lfm3Forward *)f))
    return NULL;
  KeptView k;
  lfm3_kept(f, &k);
  return kept_row(&k, row);
}

bool lfm3_greedy(Lfm3Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  osmos_clear(err);
  KeptView k;
  lfm3_kept(f, &k);
  const char *why = kept_greedy(&k, row0, rows, ids);
  return !why || osmos_fail(err, "%s", why);
}
