/* Mistral 5 forward step, vision embedding spans, kept logits & greedy pick (osmos/m5/forward.h) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/mem/host_slots.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

static bool kept_settle(void *ctx)
{
  M5Forward *f = ctx;
  const bool ok = gpu_stream_wait(f->wait_ev, f->st, true);
  if (ok)
    f->stream_idle = true;
  return ok;
}

static bool embed_with_spans(M5Forward *f, uint32_t n, const M5Span *spans, uint32_t n_spans, char *err)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  if (!ops_embed(f->w->embed->type, m5_dev(f, f->w->embed), D, f->tok, n, 1u, f->xn, f->st) ||
      !osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_EMBED, -1, f->xn, n, D, f->st))
    return osmos_fail(err, "m5: embedding lookup failed");

  f->last_n_spans = 0;
  if (n_spans)
  {
    if (n_spans > f->last_spans_cap)
    {
      M5StepSpan *ns = realloc(f->last_spans, (size_t)n_spans * sizeof *ns);
      if (!ns)
        return osmos_fail(err, "out of memory (vision span metadata)");
      f->last_spans = ns, f->last_spans_cap = n_spans;
    }
    uint64_t total_rows = 0;
    for (uint32_t i = 0; i < n_spans; i++)
      total_rows += spans[i].n;
    if (total_rows > f->vis_cap_rows)
      return osmos_fail(err, "m5: vision spans of %llu rows past the step's %llu (a vision build, M5Options.vision)",
                        (unsigned long long)total_rows, (unsigned long long)f->vis_cap_rows);
    uint64_t off = 0;
    for (uint32_t i = 0; i < n_spans; i++)
    {
      f->last_spans[i] = (M5StepSpan){spans[i].t, spans[i].n, off};
      if (!spans[i].n)
        continue;
      const uint64_t bytes = (uint64_t)spans[i].n * D * M5_F;
      float *dst = f->vis_dev + off * D;
      if (hipMemcpyAsync(dst, spans[i].rows, bytes, hipMemcpyHostToDevice, (hipStream_t)f->st) != hipSuccess ||
          !m5_embed_overwrite(f->xn, spans[i].t, dst, spans[i].n, D, f->st))
        return osmos_fail(err, "m5: vision span overwrite failed");
      off += spans[i].n;
    }
    f->last_n_spans = n_spans;
  }
  return m5_wide_init(f->xn, f->R, n, S, D, f->st) || osmos_fail(err, "m5: wide residual init failed");
}

bool m5_embed_plain(M5Forward *f, uint32_t n, char *err) { return embed_with_spans(f, n, NULL, 0, err); }

#ifdef OSMOS_HAS_CUDA_GRAPHS
typedef struct M5StepCapCtx
{
  M5Forward *f;
  uint32_t n_seqs, n, kept, graph_pos, graph_max_len, V, D;
  bool graph_head;
  bool *on_x;
  char *err;
} M5StepCapCtx;

static bool m5_step_capture(void *arg)
{
  M5StepCapCtx *c = arg;
  bool ok = embed_with_spans(c->f, c->n, NULL, 0, c->err) && m5_layer_prep0(c->f, c->n, false, c->on_x);
  for (int l = c->f->layer_lo; ok && l < c->f->layer_hi; l++)
    ok = m5_layer(c->f, c->n_seqs, c->n, 0u, c->graph_pos, c->graph_max_len, l, false, c->on_x);
  if (ok && c->graph_head && c->kept)
  {
    c->f->x16 = c->f->x16_head;
    ok = m5_mat(c->f, c->f->w->output, c->V, c->D, c->f->h_out, c->kept, c->f->logits, false);
  }
  return ok;
}
#endif

static bool step_impl(M5Forward *f, M5Seq *const *seqs, const uint32_t *lens, uint32_t n_seqs, const int32_t *tokens,
                      const M5Span *spans, uint32_t n_spans, const bool *keep, int read_mode, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false, f->rows = 0, f->kept_rows = 0, f->last_n_spans = 0, f->head.rows = 0;
  if (!f || !seqs || !lens || !tokens || !n_seqs || n_seqs > M5_MAX_RUNS)
    return osmos_fail(err, "m5: invalid step arguments or past M5_MAX_RUNS");
  if (n_spans && !f->vision)
    return osmos_fail(err, "m5: vision spans without vision enabled");
  if (n_spans && !spans)
    return osmos_fail(err, "m5: n_spans > 0 with NULL spans");
  if (!overflow_settle(&f->ovf, err))
    return false;

  const M5Geometry *g = &f->w->geo;
  uint32_t n = 0, kept = 0, min_pos = UINT32_MAX, max_pos = 0, max_len = 0;
  M5Run run[M5_MAX_RUNS];
  for (uint32_t r = 0; r < n_seqs; r++)
  {
    M5Seq *s = seqs[r];
    if (!s || s->f != f || !lens[r])
      return osmos_fail(err, "m5: invalid sequence or zero length");
    if (s->broken)
      return osmos_fail(err, "m5: sequence is broken after prior failure");
    for (uint32_t k = 0; k < r; k++)
      if (seqs[k] == s)
        return osmos_fail(err, "m5: duplicate sequence in batch");
    if ((uint64_t)n + lens[r] > f->max_tokens || (uint64_t)s->pos + lens[r] > f->max_ctx)
      return osmos_fail(err, "m5: step exceeds max_tokens or sequence max_ctx");
    run[r] = (M5Run){s, n, lens[r]};
    const uint32_t start_pos = (uint32_t)s->pos;
    const uint32_t end_pos = (uint32_t)(s->pos + (int32_t)lens[r] - 1);
    if (start_pos < min_pos)
      min_pos = start_pos;
    if (end_pos > max_pos)
      max_pos = end_pos;
    if (lens[r] > max_len)
      max_len = lens[r];
    n += lens[r];
  }
  for (uint32_t i = 0; i < n_spans; i++)
  {
    if (!spans[i].rows && spans[i].n)
      return osmos_fail(err, "m5: vision span missing rows");
    if ((uint64_t)spans[i].t + spans[i].n > n)
      return osmos_fail(err, "m5: vision span exceeds step token count");
  }
  for (uint32_t i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= g->n_vocab)
      return osmos_fail(err, "m5: token outside vocabulary");

  /* Determine kept logit rows (NULL keep = every row at/past prompt_end, matching speculative verification) */
  for (uint32_t r = 0; r < n_seqs; r++)
  {
    const M5Seq *s = run[r].s;
    for (uint32_t t = 0; t < run[r].len; t++)
    {
      const uint32_t row = run[r].off + t;
      const bool want = keep ? keep[row] : true;
      const bool ok_keep = want && (!s->prompt_end || (uint64_t)s->pos + t + 1u >= s->prompt_end);
      f->slot[row] = ok_keep ? (int32_t)(kept++) : -1;
    }
  }
  if (kept > f->logit_rows)
    return osmos_fail(err, "m5: kept rows exceed logit_rows");

  const bool read = read_mode < 0 ? (n > M5_MV_TOKENS) : (read_mode != 0);
  if (!read && g->n_moe > 0 && (uint64_t)n * (uint64_t)g->n_used > MV_MAX_GROUP)
    return osmos_fail(err, "m5: decode routed picks exceed MV_MAX_GROUP");

  /* Reserve paged KV across all sequences */
  f->stream_idle = false;
  {
    KvSeqPages *sp[M5_MAX_RUNS];
    uint64_t need[M5_MAX_RUNS];
    for (uint32_t r = 0; r < n_seqs; r++)
      sp[r] = &run[r].s->kv, need[r] = (uint64_t)run[r].s->pos + run[r].len;
    if (!kv_pool_reserve_gpu(f->kv_pool, sp, need, n_seqs, f->st, &f->kv_full, err))
      return false;
  }

  /* Populate coherent mapped batch metadata & save host tokens for MTP seeding */
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  const bool dense_kept = (kept == n);
  const bool pipe_vram = host_slots_bytes(f->ex.slots) * 20u <= f->stage_moe_bytes &&
                         f->stages[1] && host_slots_bytes(f->stages[1]->ex.slots) * 20u <= f->stages[1]->stage_moe_bytes;
  const bool use_pipe = read && f->n_stages == 2u && f->pipe && f->whole && f->stages[1] && f->stages[1]->whole &&
                        pipe_vram && !n_spans && !f->probe && !f->tap && n >= M5_PIPE_MIN_TOK;
  memcpy(f->last_tok, tokens, (size_t)n * 4);
  bool on_x = false;
  bool ok = true;
  bool graphed = false;
  if (use_pipe)
  {
    ok = m5_mgpu_step_piped(f, run, n_seqs, n, tokens, err);
    if (ok && kept)
    {
      f->x16 = f->x16_head;
      const float *h_src = dense_kept ? f->h_out : kept_gather_device(f->h_out, D, f->slot, n, kept, f->hx, f->st);
      ok = h_src != NULL && m5_mat(f, f->w->output, V, D, h_src, kept, f->logits, true);
    }
    graphed = true;
  }
  else
  {
    memcpy(f->pin_tok, tokens, (size_t)n * 4);
    for (uint32_t r = 0; r < n_seqs; r++)
    {
      M5Seq *s = run[r].s;
      f->pin_tok_off[r] = run[r].off;
      f->pin_tok_len[r] = run[r].len;
      f->pin_pos0[r] = s->pos - 1;
      f->pin_pages[r] = s->kv.d_pages;
      for (uint32_t t = 0; t < run[r].len; t++)
      {
        f->pin_seq_of[run[r].off + t] = r;
        f->pin_pos_of[run[r].off + t] = (uint32_t)(s->pos + (int32_t)t);
      }
      for (int l = f->layer_lo; l < f->layer_hi; l++)
        if (g->is_gdp[l])
        {
          const int gi = g->gdp_idx[l];
          f->pin_conv_ptrs[(size_t)gi * M5_MAX_RUNS + r] = s->conv_st[gi];
          f->pin_ssm_ptrs[(size_t)gi * M5_MAX_RUNS + r] = s->ssm_st[gi];
        }
    }

    /* 1. Sync step controls (VRAM mirror on discrete GPU) + Embed + Wide Residual init + block 0 pre-read */
    ok = m5_ctrl_sync(f);
  }

#ifdef OSMOS_HAS_CUDA_GRAPHS
  const uint32_t ix_bucket = m5_ix_bucket(f, max_pos);
  const uint32_t graph_pos =
      ix_bucket ? (ix_bucket - 1u) : (g->ix_topk > 0 ? (uint32_t)g->ix_topk - 1u : 0u);
  const uint32_t graph_max_len = n - n_seqs + 1u;
  const bool use_graph = ok && !graphed && !f->graphs_off && !f->head.q4 && !g_osmos_calib_tap && f->whole && !read &&
                         !n_spans && !f->probe && !f->tap && !f->cpu && dense_kept;
  const bool graph_head = use_graph && f->n_stages == 1u;
  if (use_graph)
  {
    M5StepCapCtx cap = {f, n_seqs, n, kept, graph_pos, graph_max_len, V, D, graph_head, &on_x, err};
#ifdef __HIP_PLATFORM_AMD__
    const uint32_t warm_need = (n > n_seqs && n_seqs > 1u) ? 3u : 2u;
#else
    const uint32_t warm_need = 1u;
#endif
    ok = m5_graph_exec(f->graphs, &f->n_graphs, &f->graphs_off, f->st,
                       (struct M5GraphEntry){n_seqs, n, kept, ix_bucket, 0u, graph_head, NULL}, warm_need,
                       m5_step_capture, &cap, &graphed);
    if (!graphed)
    {
      if (err)
        err[0] = 0;
      on_x = false;
    }
    if (graphed && ok && f->n_stages > 1u)
    {
      ok = m5_mgpu_step(f, run, n_seqs, n, min_pos, max_pos, max_len, false, &on_x, err);
      if (ok && kept && !f->pin_flags[0] && !f->pin_flags[1])
      {
        f->x16 = f->x16_head;
        ok = m5_mat(f, f->w->output, V, D, f->h_out, kept, f->logits, false);
      }
    }
  }
#endif
  if (!graphed)
  {
    ok = ok && embed_with_spans(f, n, spans, n_spans, err) && m5_layer_prep0(f, n, read, &on_x);

    /* 2. Run primary stage decoder blocks [layer_lo..layer_hi), then any secondary GPU pipeline stages */
    for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
      ok = m5_layer(f, n_seqs, n, min_pos, max_pos, max_len, l, read, &on_x);
    if (ok && f->n_stages > 1u)
      ok = m5_mgpu_step(f, run, n_seqs, n, min_pos, max_pos, max_len, read, &on_x, err);

    const bool clean_flags = !f->pin_flags[0] && !f->pin_flags[1];
    if (ok && clean_flags)
      ok = m5_seen(f, "head_x", -1, f->h_out, (uint64_t)n * D, false);

    /* 4. Output LM head for kept rows (skipped when a secondary stage already flagged overflow or router fault), or
       left to their readers (hip_m5_head.c) */
    if (ok && kept && clean_flags && !m5_head_defer(f, kept, read))
    {
      f->x16 = f->x16_head;
      const float *h_src = dense_kept ? f->h_out : kept_gather_device(f->h_out, D, f->slot, n, kept, f->hx, f->st);
      ok = h_src != NULL && m5_mat(f, f->w->output, V, D, h_src, kept, f->logits, read);
    }
  }

  bool drained = gpu_stream_wait(f->wait_ev, f->st, !read);
  if (!drained)
    drained = gpu_stream_drain(f->st);
  if (drained)
    f->stream_idle = true;
  if (f->cpu && !cpu_lane_wait(f->cpu))
    ok = false;
  ok = ok && drained;
  if (f->ex.mem && drained)
    membrane_end(f->ex.mem);

  const int32_t over = ok ? f->pin_flags[0] : 0;
  const int32_t fault = ok ? f->pin_flags[1] : 0;
  if (!ok || over || fault)
  {
    f->head.rows = 0;
    char rerr[OSMOS_ERR] = "";
    bool all_drained = drained;
    if (f->n_stages > 1u)
    {
      for (uint32_t d = 1; d < f->n_stages; d++)
      {
        M5Forward *st = f->stages[d];
        if (!st)
          continue;
        const bool sw = hipSetDevice(st->device_id) == hipSuccess;
        const bool sd = sw && gpu_stream_drain(st->st);
        const bool sc = !st->cpu || cpu_lane_wait(st->cpu);
        if (!sd || !sc)
          all_drained = false;
        if (sd && st->ex.mem)
          membrane_end(st->ex.mem);
        if (sw)
          overflow_reset(&st->ovf, rerr);
        else
          st->ovf.owed = true;
      }
      (void)hipSetDevice(f->device_id);
    }
    overflow_reset(&f->ovf, rerr);
    /* Return shared KV pool pages ONLY after every GPU stage has confirmed drained */
    for (uint32_t r = 0; r < n_seqs; r++)
    {
      if (all_drained)
      {
        kv_pool_trim(f->kv_pool, &run[r].s->kv, (uint64_t)run[r].s->pos);
        m5_clamp_kv_synced(run[r].s);
      }
      run[r].s->broken = true;
    }
    if (!err || !*err)
      osmos_fail(err, "%s",
                 over    ? "m5: activation overflowed f16 range (step refused)"
                 : fault ? "m5: router fault (step refused)"
                         : "m5: GPU call failed during step");
    return false;
  }

  f->rows = n, f->kept_rows = kept, f->last_read = read;
  f->step_id++;
  for (uint32_t r = 0; r < n_seqs; r++)
  {
    M5Seq *s = run[r].s;
    s->step_id = f->step_id;
    s->step_pos0 = s->pos;
    s->step_off = run[r].off;
    s->step_n = run[r].len;
    s->pos += (int32_t)run[r].len;
    const uint32_t nb = s->back + run[r].len;
    s->back = nb < M5_MAX_BACK ? nb : M5_MAX_BACK;
    if (s->mtp_pos != s->pos - 1 || s->mtp_pend_pos != s->pos - 1)
      s->mtp_ready = false;
  }
  return true;
}

bool m5_step_mode(M5Forward *f, M5Seq *const *seqs, const uint32_t *lens, uint32_t n_seqs, const int32_t *tokens,
                  const M5Span *spans, uint32_t n_spans, const bool *keep, bool read, char err[OSMOS_ERR])
{
  return step_impl(f, seqs, lens, n_seqs, tokens, spans, n_spans, keep, read ? 1 : 0, err);
}

bool m5_step_spans(M5Forward *f, M5Seq *const *seqs, const uint32_t *lens, uint32_t n_seqs, const int32_t *tokens,
                   const M5Span *spans, uint32_t n_spans, const bool *keep, char err[OSMOS_ERR])
{
  return step_impl(f, seqs, lens, n_seqs, tokens, spans, n_spans, keep, -1, err);
}

bool m5_step(M5Forward *f, M5Seq *const *seqs, const uint32_t *lens, uint32_t n_seqs, const int32_t *tokens,
             const bool *keep, char err[OSMOS_ERR])
{
  return step_impl(f, seqs, lens, n_seqs, tokens, NULL, 0, keep, -1, err);
}

KeptView m5_kept(const M5Forward *f)
{
  KeptView k = {0};
  if (f)
    k = (KeptView){f->slot, f->rows, f->logits, (uint32_t)f->w->geo.n_vocab, f->ids, f->argmax, f->st, f->pin_ids,
                   kept_settle, (void *)f, m5_head_need};
  return k;
}

const float *m5_logits(const M5Forward *f, uint32_t row)
{
  if (!f || row >= f->rows || f->slot[row] < 0)
    return NULL;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  M5Forward *fm = (M5Forward *)f;
  if (!kept_ensure_pin_logits(&fm->bufs, fm->ledger, &fm->pin_logits, &fm->fixed_bytes, fm->logit_rows, V, NULL))
    return NULL;
  const KeptView k = m5_kept(f);
  if (!kept_need(&k, row, 1u, INFINITY) || !kept_settle(fm))
    return NULL;
  const int32_t sl = f->slot[row];
  float *dst = f->pin_logits + (uint64_t)sl * V;
  return kept_copy_host_logits(dst, f->logits + (uint64_t)sl * V, 1u, V, NULL) ? dst : NULL;
}

bool m5_greedy(M5Forward *f, uint32_t row0, uint32_t rows, int32_t *ids, char err[OSMOS_ERR])
{
  KeptView k = m5_kept(f);
  return kept_greedy_err(&k, row0, rows, ids, err);
}

void *m5_stream(const M5Forward *f) { return f ? f->st : NULL; }
const float *m5_step_hidden(const M5Forward *f) { return f && f->rows ? f->h_out : NULL; }
