/* Mistral 5 inline MoE MTP multi-lane speculative drafting with Tekken shortlist & lane-scaled DraftDepth
   (osmos/m5/forward.h; seeding lives in hip_m5_mtp_seed.c) */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/run/draft.h"
#include "osmos/run/gpu.h"

static bool d2d(void *dst, const void *src, uint64_t bytes, void *st)
{
  return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, (hipStream_t)st) == hipSuccess;
}

/* Full single-pass MTP block (used during speculative drafting: writes temporary KV + outputs h_out for lm_head) */
static bool mtp_block(M5Forward *f, uint32_t n_seqs, uint32_t n, uint32_t max_pos, const float *h_in, float *h_out)
{
  const M5Geometry *g = &f->w->geo;
  const M5MtpLayer *M = &f->w->mtp;
  const M5MtpF32 *F = &f->mf;
  const uint32_t D = (uint32_t)g->n_embd;
  bool cat_ready = false;

  M5MoePrefetch pf = {0};
  bool ok = ops_embed(f->w->embed->type, m5_dev(f, f->w->embed), D, f->tok, n, 1u, f->mtp_tmp, f->st) &&
            ops_rms(f->mtp_tmp, D, D, F->norm_e, g->rms_eps, n, f->mtp_e, D, f->st) &&
            ops_rms(h_in, D, D, F->norm_h, g->rms_eps, n, f->mtp_h, D, f->st) &&
            m5_concat2(f->mtp_e, f->mtp_h, n, D, f->mtp_cat, NULL, f->st) &&
            m5_mat_on(f, M->linear, D, f->mtp_x, f->mtp_cat, 2u * D, n, false, &cat_ready) &&
            ops_rms(f->mtp_x, D, D, F->attn_norm, g->rms_eps, n, f->xn, D, f->st) &&
            (!g->mtp_shortcut_moe || ops_rms(f->mtp_x, D, D, F->sc_norm, g->rms_eps, n, f->x_sc, D, f->st));
  if (ok && !f->whole && g->mtp_shortcut_moe)
    ok = m5_moe_prefetch(f, &M->moe, F->router_bias, f->mtp_moe_slot, -2, n, false, f->x_sc, &pf);
  if (ok && f->cpu && f->whole && g->mtp_shortcut_moe)
    ok = m5_moe_cpu_prefetch(f, &M->moe, F->router_bias, f->mtp_moe_slot, -2, n, f->x_sc, &pf);
  return ok &&
         m5_dsa_run(f, &M->dsa, F->ix_q_norm_w, F->ix_q_norm_b, F->ix_k_norm_w, F->ix_k_norm_b, f->mtp_kv_pool,
                    f->mtp_ix_pool, f->mtp_kv_page_stride, f->mtp_kv_fmt, n_seqs, n, 0u, max_pos, 1u, f->xn, false,
                    false, f->dsa_out, -2) &&
         ops_rms_add_rms(f->mtp_x, f->dsa_out, NULL, F->ffn_norm, g->rms_eps, D, n, f->xn, f->st) &&
         m5_moe_run(f, &M->moe, F->router_bias, F->lat_norm, f->mtp_moe_slot, n, false, f->xn, false,
                    g->mtp_shortcut_moe ? f->x_sc : f->xn, false, f->out_moe, f->sh_o, -2, &pf) &&
         ops_add(f->mtp_x, f->out_moe, (uint64_t)n * D, f->st) &&
         ops_rms_add_rms(f->mtp_x, f->sh_o, NULL, F->output_norm, g->rms_eps, D, n, h_out, f->st);
}

bool m5_mtp_draft_all(M5Forward *f, M5Seq *const *seqs, const int32_t *y, uint32_t n_seqs, uint32_t max_depth,
                      float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                      char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false, f->rows = 0, f->kept_rows = 0;
  if (!f || !f->has_mtp || !seqs || !y || !counts || !n_seqs || n_seqs > M5_MAX_RUNS || n_seqs > f->logit_rows ||
      (max_depth && (!drafts || !conf || stride < max_depth)))
    return osmos_fail(err, "m5_mtp_draft_all: invalid arguments or MTP disabled");
  if (!overflow_settle(&f->ovf, err))
    return false;

  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  const uint32_t dv = M5_MTP_VOCAB < V ? M5_MTP_VOCAB : V; /* Tekken v15 BPE-frequency shortlist (0-ULP lossless) */
  const uint32_t cap_d = max_depth < f->mtp_depth ? max_depth : f->mtp_depth;
  /* deterministic lane-scaled verify & draft cost (measured gfx1151 curves: lossless BF16 vs Q8_0 vs --int4) */
  const bool quant_dense = f->w->output->type != QTYPE_BF16;
  static const uint32_t lanes[] = M5_MTP_LANES;
  static const float row_bf16[] = M5_MTP_ROW_BF16, row_q8[] = M5_MTP_ROW_Q8, row_int4[] = M5_MTP_ROW_INT4;
  _Static_assert(sizeof row_bf16 / sizeof *row_bf16 == sizeof lanes / sizeof *lanes + 1, "a cost per lane bucket");
  _Static_assert(sizeof row_q8 / sizeof *row_q8 == sizeof lanes / sizeof *lanes + 1, "a cost per lane bucket");
  _Static_assert(sizeof row_int4 / sizeof *row_int4 == sizeof lanes / sizeof *lanes + 1, "a cost per lane bucket");
  size_t bucket = 0;
  while (bucket < sizeof lanes / sizeof *lanes && n_seqs > lanes[bucket])
    bucket++;
  const float row_cost = f->int4 ? row_int4[bucket] : (quant_dense ? row_q8[bucket] : row_bf16[bucket]);
  const float step_cost = f->int4 ? M5_MTP_STEP_INT4 : (quant_dense ? M5_MTP_STEP_Q8 : M5_MTP_STEP);
  const DraftDepth depth_cfg = {row_cost, step_cost, M5_MTP_GAMMA};
  for (uint32_t i = 0; i < n_seqs; i++)
  {
    if (!seqs[i] || seqs[i]->f != f || seqs[i]->broken)
      return osmos_fail(err, "m5_mtp_draft_all: invalid or broken sequence");
    if (y[i] < 0 || y[i] >= g->n_vocab)
      return osmos_fail(err, "m5_mtp_draft_all: anchor token outside vocabulary");
    for (uint32_t j = 0; j < i; j++)
      if (seqs[j] == seqs[i])
        return osmos_fail(err, "m5_mtp_draft_all: duplicate sequence");
  }

  M5Seq *as[M5_MAX_RUNS];
  uint32_t who[M5_MAX_RUNS], limit[M5_MAX_RUNS], na = 0;
  int32_t tok[M5_MAX_RUNS], pos[M5_MAX_RUNS];
  float cum[M5_MAX_RUNS];
  DraftRound rd[M5_MAX_RUNS];
  KvSeqPages *r_sp[M5_MAX_RUNS];
  uint64_t r_need[M5_MAX_RUNS];
  uint32_t n_res = 0;
  for (uint32_t i = 0; i < n_seqs; i++)
  {
    M5Seq *s = seqs[i];
    counts[i] = 0, limit[i] = 0;
    if (!cap_d || !m5_seq_draft_ready(s))
      continue;
    const uint32_t room = f->max_ctx - 1u - (uint32_t)s->pos;
    const uint32_t lane_max = cap_d < room ? cap_d : room;
    const uint64_t want = (uint64_t)s->mtp_pos + lane_max;
    if (want > (uint64_t)s->kv.n_pages * KV_PAGE_TOKENS)
      r_sp[n_res] = &s->kv, r_need[n_res] = want, n_res++;
  }
  if (n_res)
  {
    f->stream_idle = false;
    (void)kv_pool_reserve_gpu(f->kv_pool, r_sp, r_need, n_res, f->st, NULL, NULL);
  }
  bool ok = true;
  float *in_h = f->mtp_in_h, *out_h = f->mtp_out_h;
  for (uint32_t i = 0; i < n_seqs; i++)
  {
    M5Seq *s = seqs[i];
    if (!cap_d || !m5_seq_draft_ready(s))
      continue;
    const uint32_t room = f->max_ctx - 1u - (uint32_t)s->pos;
    const uint32_t lane_max = cap_d < room ? cap_d : room;
    const uint64_t cap = (uint64_t)s->kv.n_pages * KV_PAGE_TOKENS;
    const uint32_t avail = cap > (uint64_t)s->mtp_pos ? (uint32_t)(cap - (uint64_t)s->mtp_pos) : 0u;
    limit[i] = lane_max < avail ? lane_max : avail;
    if (limit[i] > 0)
    {
      who[na] = i, as[na] = s, tok[na] = y[i], pos[na] = s->mtp_pos, cum[na] = 1.0f, rd[na] = draft_round_start();
      const float *pend = s->mtp_pend_h + (uint64_t)((uint32_t)s->mtp_pend_pos % M5_RING_SLOTS) * D;
      ok = ok && d2d(in_h + (uint64_t)na * D, pend, (uint64_t)D * M5_F, f->st);
      na++;
    }
  }

  while (ok && na > 0)
  {
    uint32_t max_pos = 0;
    memcpy(f->pin_tok, tok, (size_t)na * 4);
    for (uint32_t j = 0; j < na; j++)
    {
      f->pin_pages[j] = as[j]->kv.d_pages;
      f->pin_seq_of[j] = j;
      f->pin_pos_of[j] = (uint32_t)pos[j];
      if ((uint32_t)pos[j] > max_pos)
        max_pos = (uint32_t)pos[j];
    }
    f->stream_idle = false;
    ok = m5_ctrl_sync(f);
#ifdef OSMOS_HAS_CUDA_GRAPHS
    const uint32_t ix_bucket = m5_ix_bucket(f, max_pos);
    const uint32_t graph_pos =
        ix_bucket ? (ix_bucket - 1u) : (g->ix_topk > 0 ? (uint32_t)g->ix_topk - 1u : 0u);
    const bool swapped = (in_h != f->mtp_in_h);
    const bool mtp_graph = ok && !f->graphs_off && f->whole && !f->probe && !f->cpu && na <= M5_MAX_RUNS;
    bool graphed = false;
    if (mtp_graph)
    {
      void *exec = NULL;
      for (uint32_t i = 0; i < f->n_mtp_graphs; i++)
        if (f->mtp_graphs[i].na == na && f->mtp_graphs[i].ix_bucket == ix_bucket &&
            f->mtp_graphs[i].swapped == swapped)
        {
          exec = f->mtp_graphs[i].exec;
          break;
        }
      if (exec)
      {
        graphed = true;
        ok = hipGraphLaunch((hipGraphExec_t)exec, (hipStream_t)f->st) == hipSuccess;
      }
      else if (hipStreamBeginCapture((hipStream_t)f->st, hipStreamCaptureModeThreadLocal) == hipSuccess)
      {
        ok = mtp_block(f, na, na, graph_pos, in_h, out_h) &&
             (f->mtp_head ? mv_strided(f->mtp_head_type, f->mtp_head, dv, D, out_h, D, na, f->logits, dv, f->st)
                          : m5_mat(f, f->w->output, dv, D, out_h, na, f->logits, false)) &&
             q4x_top_fast(f->logits, dv, na, dv, f->mtp_id_dev, f->mtp_p_dev, f->mtp_top_scr, f->st);
        hipGraph_t gr = NULL;
        const hipError_t eend = hipStreamEndCapture((hipStream_t)f->st, &gr);
        hipGraphExec_t ge = NULL;
        if (ok && eend == hipSuccess && gr && hipGraphInstantiate(&ge, gr) == hipSuccess)
        {
          if (f->n_mtp_graphs == M5_GRAPH_CAP)
          {
            (void)hipGraphExecDestroy((hipGraphExec_t)f->mtp_graphs[0].exec);
            memmove(&f->mtp_graphs[0], &f->mtp_graphs[1], (M5_GRAPH_CAP - 1u) * sizeof f->mtp_graphs[0]);
            f->n_mtp_graphs--;
          }
          f->mtp_graphs[f->n_mtp_graphs++] = (struct M5MtpGraphEntry){na, ix_bucket, swapped, (void *)ge};
          graphed = true;
          ok = hipGraphLaunch(ge, (hipStream_t)f->st) == hipSuccess;
        }
        if (gr)
          (void)hipGraphDestroy(gr);
      }
      /* a capture refused (nothing ran) - this forward's graphs off from now on, this draft eager */
      if (!graphed)
      {
        f->graphs_off = true;
        (void)hipGetLastError();
        ok = true;
      }
    }
    if (!graphed)
#endif
    {
      ok = ok && mtp_block(f, na, na, max_pos, in_h, out_h) &&
           (f->mtp_head ? mv_strided(f->mtp_head_type, f->mtp_head, dv, D, out_h, D, na, f->logits, dv, f->st)
                        : m5_mat(f, f->w->output, dv, D, out_h, na, f->logits, false)) &&
           q4x_top_fast(f->logits, dv, na, dv, f->mtp_id_dev, f->mtp_p_dev, f->mtp_top_scr, f->st);
    }
    /* wait even when a launch failed (as step_impl does): the membrane's holds end only once the stream drained */
    bool drained = gpu_stream_wait(f->wait_ev, f->st, true);
    if (!drained)
      drained = gpu_stream_drain(f->st);
    if (drained)
      f->stream_idle = true;
    if (f->cpu && !cpu_lane_wait(f->cpu))
      ok = false;
    ok = ok && drained;
    if (f->ex.mem && drained)
      membrane_end(f->ex.mem);
    if (!ok || f->pin_flags[0] || f->pin_flags[1])
    {
      ok = false;
      break;
    }
    uint32_t kept = 0, src_idx[M5_MAX_RUNS];
    for (uint32_t j = 0; j < na; j++)
    {
      const uint32_t i = who[j];
      const int32_t id = f->mtp_id_host[j];
      const float p = f->mtp_p_host[j];
      if (id < 0 || id >= (int32_t)dv || !draft_accept(p, conf_min, cum_min, &cum[j]) ||
          (f->draft_depth && !draft_depth_keep(&depth_cfg, p, &rd[j])))
        continue;
      drafts[(uint64_t)i * stride + (uint32_t)counts[i]] = id;
      conf[(uint64_t)i * stride + (uint32_t)counts[i]] = p;
      counts[i]++;
      if ((uint32_t)counts[i] >= limit[i] || (f->draft_depth && !draft_depth_more(&depth_cfg, p, &rd[j])))
        continue;
      src_idx[kept] = j;
      who[kept] = i, as[kept] = as[j], tok[kept] = id, pos[kept] = pos[j] + 1, cum[kept] = cum[j], rd[kept] = rd[j],
      kept++;
    }
    if (kept == na)
    {
      float *tmp = in_h;
      in_h = out_h, out_h = tmp;
    }
    else
    {
      for (uint32_t k = 0; ok && k < kept; k++)
        ok = d2d(in_h + (uint64_t)k * D, out_h + (uint64_t)src_idx[k] * D, (uint64_t)D * M5_F, f->st);
    }
    na = kept;
  }

  const bool drained = ok || gpu_stream_drain(f->st);
  for (uint32_t i = 0; i < n_seqs; i++)
    if (drained)
    {
      kv_pool_trim(f->kv_pool, &seqs[i]->kv, (uint64_t)seqs[i]->pos);
      for (uint32_t d = 1; d < f->n_stages; d++)
        if (seqs[i]->stage_seq[d] && seqs[i]->stage_seq[d]->kv_synced > seqs[i]->kv.n_pages)
          seqs[i]->stage_seq[d]->kv_synced = seqs[i]->kv.n_pages;
    }
    else
      seqs[i]->broken = true;

  if (!ok)
  {
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->ovf, rerr);
    return osmos_fail(err, "m5_mtp_draft_all: speculative MTP step failed");
  }
  return true;
}
