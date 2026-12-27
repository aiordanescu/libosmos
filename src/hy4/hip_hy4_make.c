/* Hy4's forward lifecycle (osmos/hy4/forward.h): validation, build in order, cached identity, destroy in reverse */
#include <hip/hip_runtime_api.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mgpu.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/fnv.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

void hy4_stage_destroy_body(Hy4Forward *f)
{
  if (!f)
    return;
  if (f->st)
    (void)gpu_stream_drain((void *)f->st);
  if (f->copy_st)
    (void)gpu_stream_drain((void *)f->copy_st);
  hy4_dfly_free(f);
  gpu_event_destroy(f->wait_ev);
  if (f->stage_start_ev)
    (void)hipEventDestroy((hipEvent_t)f->stage_start_ev), f->stage_start_ev = NULL;
  for (int i = 0; i < 2; i++)
  {
    if (f->copy_done_ev[i])
      (void)hipEventDestroy((hipEvent_t)f->copy_done_ev[i]), f->copy_done_ev[i] = NULL;
    if (f->comp_done_ev[i])
      (void)hipEventDestroy((hipEvent_t)f->comp_done_ev[i]), f->comp_done_ev[i] = NULL;
  }
  if (f->copy_st)
    (void)hipStreamDestroy((hipStream_t)f->copy_st), f->copy_st = NULL;
  if (f->st)
    hipStreamDestroy((hipStream_t)f->st), f->st = NULL;
  for (int l = 0; l < HY4_MAX_LAYERS; l++)
    attn_core_destroy(f->mla[l]);
  if (f->is_primary && f->pf.on && f->pf.steps)
    fprintf(stderr,
            "hy4 profile: %llu steps, %llu tokens; a step %.2f ms; the Engram read %.3f ms a step (preads %.3f, copy and "
            "decode %.3f), %.1f rows and %.1f KB a step\n",
            (unsigned long long)f->pf.steps, (unsigned long long)f->pf.tokens, 1e3 * f->pf.step_s / (double)f->pf.steps,
            1e3 * (f->pf.rowread_s + f->pf.copy_s) / (double)f->pf.steps, 1e3 * f->pf.rowread_s / (double)f->pf.steps,
            1e3 * f->pf.copy_s / (double)f->pf.steps, (double)f->pf.rows / (double)f->pf.steps,
            (double)f->pf.bytes / 1024.0 / (double)f->pf.steps);
  if (f->is_primary && f->pf.on > 1 && f->pf.dsteps)
  {
    static const char *const part[24] = {"engram update", "iHC attn", "attention", "iHC ffn", "experts", "dense ffn",
                                         "embed", "head", "  proj in", "  q_b", "  kv, q absorb", "  indexer",
                                         "  mla attn", "  v absorb", "  proj out", "  x: router, down, shared in",
                                         "  router picks", "  route, gather", "  experts gate", "  experts up",
                                         "  swiglu, down", "  routed up", "  shared down, post", "  gather sum"};
    for (int k = 0; k < 24; k++)
      fprintf(stderr, "  %-14s %7.2f ms a %s step\n", part[k], 1e3 * f->pf.part_s[k] / (double)f->pf.dsteps,
              f->pf.on > 2 ? "prompt" : "decode");
    static const char *const dpart[4] = {"draft: embed, fusion", "draft: 5 layers", "draft: corrections",
                                         "draft: head + pick"};
    for (int k = 0; f->pf.drafts && k < 4; k++)
      fprintf(stderr, "  %-22s %7.2f ms a draft\n", dpart[k], 1e3 * f->pf.part_s[24 + k] / (double)f->pf.drafts);
  }
  experts_destroy(&f->ex);
  for (int i = 0; f->xfds && i < f->w->model->n_files; i++)
    if (f->xfds[i] >= 0)
      close(f->xfds[i]);
  free(f->xfds);
  free((void *)f->h_tab), free(f->h_ex), free(f->picks_all), free(f->ram_batches);
  gpu_free_table(f->ledger, f->w->model, f->dev, f->in_joint);
  free(f->w4_m), free(f->dq_m);
  rowread_destroy(f->eg_read);
  kv_pool_destroy(f->kv_pool);
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  gpu_bufs_free(&f->bufs);
  free(f->joints), free(f->in_joint);
  engram_destroy(f->eg);
  free(f->eg_off), free(f->slot);
  moe_stage_host_free(&f->moe_sc);
}

void hy4_forward_destroy(Hy4Forward *f)
{
  if (!f)
    return;
  hy4_mgpu_destroy_stages(f);
  hy4_stage_destroy_body(f);
  free(f);
}

static void hy4_agg_dq_stats(const Hy4Forward *f, GpuDqStats *out)
{
  memset(out, 0, sizeof *out);
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Hy4Forward *st = f->stages[d] ? f->stages[d] : (d == 0u ? f : NULL);
    if (!st)
      continue;
    out->n_q5k += st->dq_stats.n_q5k;
    out->n_q8 += st->dq_stats.n_q8;
    out->delta_bytes += st->dq_stats.delta_bytes;
    out->calib_hits += st->dq_stats.calib_hits;
  }
  /* Secondary last stage uploads a duplicate w->output for DFly2: subtract it so identity & dq_note match 1-GPU */
  if (ns > 1u && f->stages[ns - 1u] && f->stages[ns - 1u]->want_dfly && !f->stages[ns - 1u]->skip_output)
  {
    const Hy4Forward *last = f->stages[ns - 1u];
    const GgufTensor *ot = f->w->output;
    const uint32_t odqt = hy4_dq_type(last, ot);
    if ((odqt == QTYPE_Q5_K || odqt == OSMOS_DQ_TYPE_Q5_KR) && out->n_q5k)
      out->n_q5k--;
    else if (odqt == QTYPE_Q8_0 && out->n_q8)
      out->n_q8--;
    if (odqt)
      out->delta_bytes -= (int64_t)gpu_tensor_bytes_dq(ot, odqt) - (int64_t)ot->bytes;
  }
}

static uint64_t compute_identity(const Hy4Forward *f)
{
  const Hy4Geometry *g = &f->w->geo;
  uint64_t h = FNV_SEED;
  h = fnv_u64((uint64_t)g->n_layers, h), h = fnv_u64((uint64_t)g->n_embd, h);
  h = fnv_u64((uint64_t)g->n_vocab, h), h = fnv_u64((uint64_t)g->n_ff, h);
  h = fnv_u64((uint64_t)g->hc, h), h = fnv_u64((uint64_t)g->q_lora, h);
  h = fnv_u64((uint64_t)g->kv_lora, h), h = fnv_u64((uint64_t)g->nope_dim, h);
  h = fnv_u64((uint64_t)g->rope_dim, h), h = fnv_u64((uint64_t)g->v_dim, h);
  h = fnv_u64((uint64_t)g->window, h), h = fnv_u64((uint64_t)g->ix_heads, h);
  h = fnv_u64((uint64_t)g->ix_dim, h), h = fnv_u64((uint64_t)g->ix_topk, h);
  h = fnv_u64((uint64_t)g->ix_pool, h), h = fnv_u64((uint64_t)g->n_dense, h);
  h = fnv_u64((uint64_t)g->n_experts, h), h = fnv_u64((uint64_t)g->n_used, h);
  h = fnv_u64((uint64_t)g->ff_exp, h), h = fnv_u64((uint64_t)g->latent, h);
  h = fnv_u64((uint64_t)g->n_shexp, h), h = fnv_u64((uint64_t)g->n_engram, h);
  for (int l = 0; l < g->n_layers; l++)
    h = fnv_u64((uint64_t)g->n_heads[l], h), h = fnv_u64((uint64_t)g->sliding[l], h),
    h = fnv_u64((uint64_t)g->engram[l], h);
  h = fnv_u64(f->ring, h);
  h = fnv_u64(f->kring, h);
  h = fnv_u64(f->kv8, h);
  if (f->int4)
  {
    bool any_w4e = false;
    for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
      if (f->stages[d] && f->stages[d]->w4a4_experts)
        any_w4e = true;
    h = fnv_u64(any_w4e ? 0x57344558ull : 0x5734444eull, h);
  }
  GpuDqStats dq;
  hy4_agg_dq_stats(f, &dq);
  if (f->dq_mode != OSMOS_DQ_NONE && (dq.n_q5k || dq.n_q8))
  {
    h = fnv_u64(0x4451000000000000ull | ((uint64_t)f->dq_mode << 32) | ((uint64_t)dq.n_q5k << 16) | dq.n_q8, h);
    if (f->has_calib && dq.calib_hits > 0)
      h = fnv_u64(f->calib_id, h);
  }
  for (int i = 0; i < f->w->model->n_files; i++)
    h = fnv_file(f->w->model->paths[i], h);
  if (f->ad.identity)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

static bool head_tables(Hy4Forward *f, char *err)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t L = (uint32_t)g->n_layers, M = HY4_MAX_HEADS;
  const uint32_t lat = (uint32_t)g->kv_lora, vd = (uint32_t)g->v_dim, nope = (uint32_t)g->nope_dim;
  const uint32_t row = lat + (uint32_t)g->rope_dim;
  const void **kb = calloc((size_t)L * M, sizeof *kb);
  const void **vb = calloc((size_t)L * M, sizeof *vb);
  if (!kb || !vb)
    return free(kb), free(vb), osmos_fail(err, "out of memory (heads' tables)");
  uint32_t kyo[HY4_MAX_HEADS], vyo[HY4_MAX_HEADS];
  for (uint32_t h = 0; h < M; h++)
    kyo[h] = h * row, vyo[h] = h * vd;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const Hy4Layer *Ly = &f->w->layer[l];
    if (Ly->k_b->type != QTYPE_Q8_0 || Ly->v_b->type != QTYPE_Q8_0 ||
        (!g->sliding[l] && (Ly->ix_pool_value->type != QTYPE_Q8_0 || Ly->ix_pool_gate->type != QTYPE_Q8_0)))
      return free(kb), free(vb), osmos_fail(err, "hy4: k_b, v_b, and indexer compressor weights must be Q8_0");
    for (uint32_t h = 0; h < (uint32_t)g->n_heads[l]; h++)
    {
      kb[(size_t)l * M + h] =
          (const uint8_t *)hy4_dev(f, Ly->k_b) + (uint64_t)h * lat * nope / QTYPE_Q8_0_VALUES * QTYPE_Q8_0_BYTES;
      vb[(size_t)l * M + h] =
          (const uint8_t *)hy4_dev(f, Ly->v_b) + (uint64_t)h * vd * lat / QTYPE_Q8_0_VALUES * QTYPE_Q8_0_BYTES;
    }
  }
  const uint64_t tb = (uint64_t)L * M * sizeof *vb;
  const bool ok = hy4_alloc(&f->bufs, &f->kb_tab, tb) && hy4_alloc(&f->bufs, &f->vb_tab, tb) &&
                  hy4_alloc(&f->bufs, &f->kb_yo, M * 4) && hy4_alloc(&f->bufs, &f->vb_yo, M * 4) &&
                  hy4_alloc(&f->bufs, &f->head_xo, 4 * M * 4) && hy4_alloc(&f->bufs, &f->hcnt, 4 * M * 4) &&
                  hipMemcpy(f->kb_tab, kb, tb, hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(f->vb_tab, vb, tb, hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(f->kb_yo, kyo, M * 4, hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(f->vb_yo, vyo, M * 4, hipMemcpyHostToDevice) == hipSuccess;
  free(kb), free(vb);
  if (!ok)
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (the heads' tables)");
  return true;
}

static bool validate_options(const Hy4Weights *w, const Hy4Options *o, char *err)
{
  const Hy4Geometry *g = &w->geo;
  if (!o->max_tokens || o->max_tokens > o->max_ctx)
    return osmos_fail(err, "no tokens, or a step past the context");
  if (o->max_ctx > (uint32_t)INT32_MAX)
    return osmos_fail(err, "hy4: max_ctx past INT32_MAX");
  if (o->int4 && o->no_int8)
    return osmos_fail(err, "hy4: --int4 cannot be combined with --no-int8");
  if (g->engram_ngram - 1 > HY4_STATE_HISTORY)
    return osmos_fail(err, "an n-gram longer than a saved state's history keeps");
  if (!g->ix_pool || (g->ix_pool & (g->ix_pool - 1)) || KV_PAGE_TOKENS % g->ix_pool)
    return osmos_fail(err, "hy4: ix_pool must be a power of two dividing KV_PAGE_TOKENS");
  if (!o->kv_f32 && hy4_mla_row_bytes((uint32_t)g->kv_lora, (uint32_t)g->rope_dim, true) % 16 != 0)
    return osmos_fail(err, "hy4: Q8 MLA cache row not 16-byte aligned");
  const uint64_t n = o->max_tokens;
  if (g->n_used && n > (uint64_t)INT32_MAX / (uint64_t)g->n_used)
    return osmos_fail(err, "hy4: max_tokens * n_used overflows int32");
  const uint64_t scap = moe_read_slots(n, (uint32_t)g->n_used, (uint32_t)g->n_experts);
  const uint64_t xe = (uint64_t)(g->latent > g->ff_exp ? g->latent : g->ff_exp);
  if (scap > UINT32_MAX / xe)
    return osmos_fail(err, "hy4: MoE read slots overflow 32-bit element index");
  const uint64_t eg_cols = (uint64_t)(g->engram_ngram - 1) * (uint64_t)g->engram_heads;
  const uint64_t eg_layers = g->n_engram > 0 ? (uint64_t)g->n_engram : 1ull;
  if (eg_layers * n * eg_cols > UINT32_MAX)
    return osmos_fail(err, "hy4: Engram row count overflows uint32");
  if ((uint64_t)g->window + n + HY4_MAX_BACK > UINT32_MAX ||
      n + (uint64_t)g->ix_pool + HY4_MAX_BACK + (uint64_t)g->ix_pool - 1 > UINT32_MAX)
    return osmos_fail(err, "hy4: ring size overflows uint32");
  return true;
}

void hy4_stage_init_fields(Hy4Forward *f, Hy4Forward *root, const Hy4Weights *w, const Hy4Options *o,
                           OsmosLedger *ledger, int device_id, int layer_lo, int layer_hi, bool is_primary,
                           bool is_last)
{
  const Hy4Geometry *g = &w->geo;
  f->ledger = ledger, f->bufs.ledger = ledger;
  f->w = w, f->root = root;
  f->device_id = device_id, f->layer_lo = layer_lo, f->layer_hi = layer_hi;
  f->is_primary = is_primary, f->is_last = is_last, f->want_dfly = o->dfly != NULL;
  f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx, f->kv8 = !o->kv_f32;
  /* On 2-GPU forwards, bound per-chunk GPU scratch to HY4_PIPE_CHUNK_CAP (4096) so 8K+ steps pipeline in 4K VRAM */
  const uint32_t min_ch = (o->max_tokens + (HY4_PIPE_MAX_CHUNKS / 2u) - 1u) / (HY4_PIPE_MAX_CHUNKS / 2u);
  const uint32_t ch_cap = HY4_PIPE_CHUNK_CAP > min_ch ? HY4_PIPE_CHUNK_CAP : min_ch;
  f->chunk_tokens = (o->n_devices == 2u && o->max_tokens > ch_cap) ? ch_cap : o->max_tokens;
  f->lanes = o->lanes;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  f->x16_tokens = f->chunk_tokens < MM_X16_ROWS_MAX ? f->chunk_tokens : MM_X16_ROWS_MAX;
  f->ring = (uint32_t)g->window + f->chunk_tokens + HY4_MAX_BACK;
  f->kring = (f->chunk_tokens + (uint32_t)g->ix_pool + HY4_MAX_BACK + (uint32_t)g->ix_pool - 1) / (uint32_t)g->ix_pool *
             (uint32_t)g->ix_pool;
  f->pf.on = osmos_env_int("HY4_PROFILE", 0, 0, 3);
  f->q8 = !o->no_int8;
  f->int4 = o->int4;
  f->int4_dense = o->int4_dense;
  f->dq_mode = o->dense_quant, f->dq_calib = o->calib, f->has_calib = o->calib != NULL,
  f->calib_id = o->calib ? o->calib->identity : 0ull;
  f->skip_output = o->head_q8 && w->output->type == QTYPE_BF16 && o->dense_quant != OSMOS_DQ_Q5K;
  f->stage_moe_bytes = hy4_stage_moe_bytes(f);
  for (int l = 0; l < HY4_MAX_LAYERS; l++)
    f->dfly_slot[l] = -1;
}

bool hy4_stage_build_resident(Hy4Forward *f, const int *fds, const Hy4Options *o, char *err)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  bool ok = (hipStreamCreate((hipStream_t *)&f->st) == hipSuccess || osmos_fail(err, "the step's stream not made"));
  ok = ok && ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "the wait event not made"));
  ok = ok && hy4_upload(f, err);
  ok = ok && head_tables(f, err);
  if (ok && f->skip_output && (f->is_primary || (f->is_last && f->want_dfly)))
  { /* chunked BF16->Q8_0 head upload (avoids 1.88 GB host RAM peak) */
    ok = gpu_head_quant_up(&f->bufs, f->w->model, f->w->output, false, &f->head8) ||
         gpu_fail_alloc(f->ledger, err, "the head's Q8_0 copy not made");
  }
  ok = ok && (((f->in_joint = calloc(w->model->n_tensors, sizeof *f->in_joint)) && hy4_joints_make(f, &f->joint_most)) ||
              gpu_fail_alloc(f->ledger, err, "the joint matrices not made"));
  ok = ok && ledger_check(f->ledger, hy4_alloc(&f->bufs, &f->ix_spread, hy4_ix_spread_bytes()) ? hipSuccess
                                                                                              : hipErrorOutOfMemory,
                          err, HY4_IX_SPREAD);
  bool fn_sync = false;
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
    ok = (hy4_as_f32(f, w->layer[l].hc_attn_fn, &f->fn_attn[l], &fn_sync) &&
          hy4_as_f32(f, w->layer[l].hc_ffn_fn, &f->fn_ffn[l], &fn_sync)) ||
         osmos_fail(err, "iHC's mixes not made F32");
  if (ok && f->is_last)
    ok = hy4_as_f32(f, w->out_hc_fn, &f->fn_out, &fn_sync) || osmos_fail(err, "the head's iHC not made F32");
  if (ok && fn_sync)
  {
    ok = gpu_stream_drain(f->st) || osmos_fail(err, "a GPU call failed (iHC dequant)");
    if (ok)
    {
      for (int l = f->layer_lo; l < f->layer_hi; l++)
      {
        const GgufTensor *ts[2] = {w->layer[l].hc_attn_fn, w->layer[l].hc_ffn_fn};
        for (int k = 0; k < 2; k++)
          if (ts[k]->type != QTYPE_F32)
          {
            const size_t idx = (size_t)(ts[k] - w->model->tensors);
            if (f->dev[idx] && (!f->in_joint || !f->in_joint[idx]))
              ledger_free(f->ledger, f->dev[idx]), f->dev[idx] = NULL;
          }
      }
      if (f->is_last && w->out_hc_fn->type != QTYPE_F32)
      {
        const size_t idx = (size_t)(w->out_hc_fn - w->model->tensors);
        if (f->dev[idx] && (!f->in_joint || !f->in_joint[idx]))
          ledger_free(f->ledger, f->dev[idx]), f->dev[idx] = NULL;
      }
    }
  }
  ok = ok && ((hy4_freqs(f, g->rope_base_swa, (uint32_t)g->rope_dim, &f->freqs_swa) &&
               hy4_freqs(f, g->rope_base, (uint32_t)g->rope_dim, &f->freqs_sparse)) ||
              osmos_fail(err, "the ropes' tables not made"));
  if (ok && f->is_primary)
    ok = hy4_engram_reader(f, fds, err);
  ok = ok && hy4_bufs_make(f, o->kv_tokens, err);
  if (ok && f->is_last && o->dfly)
    ok = hy4_dfly_load(f, o->dfly, o->dfly_q8, err);
  if (ok)
    f->fixed_bytes = (uint64_t)((int64_t)gpu_table_bytes_dq(w->model, f->dev, f->in_joint, f->dq_m) +
                                f->w4_dense_delta) +
                     f->bufs.bytes + (f->dfly ? hy4_dfly_bytes(f) : 0ull) +
                     (f->eg_read ? rowread_cache_bytes(f->eg_read) : 0ull);
  return ok;
}

Hy4Forward *hy4_forward_create(const Hy4Weights *w, const int *fds, const Hy4Options *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !fds || !o)
    return osmos_fail(err, "no weights, files or options"), NULL;
  if (!validate_options(w, o, err))
    return NULL;
  const Hy4Geometry *g = &w->geo;
  int hmax = 0;
  for (int l = 0; l < g->n_layers; l++)
    hmax = g->n_heads[l] > hmax ? g->n_heads[l] : hmax;
  if ((uint64_t)hmax > HY4_MAX_HEADS)
    return osmos_fail(err, "more heads than this build's tables"), NULL;
  if (o->adapter && (o->adapter->n_embd != g->n_embd || o->adapter->n_layers != g->n_layers))
    return osmos_fail(err, "adapter dimensions (%d x %d) mismatch model (%d x %d)", o->adapter->n_embd,
                      o->adapter->n_layers, g->n_embd, g->n_layers),
           NULL;
  if (o->n_devices > OSMOS_MAX_GPUS)
    return osmos_fail(err, "hy4: too many devices (%u > %u)", o->n_devices, OSMOS_MAX_GPUS), NULL;

  Hy4Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;

  int dev0 = 0;
  (void)hipGetDevice(&dev0);
  const uint32_t n_stages = o->n_devices >= 2u ? o->n_devices : 1u;
  if (o->n_devices >= 1u)
  {
    dev0 = o->devices[0];
    if (hipSetDevice(dev0) != hipSuccess)
      return free(f), osmos_fail(err, "hy4: hipSetDevice(%d) failed", dev0), NULL;
  }

  uint32_t layer_lo[OSMOS_MAX_GPUS] = {0}, layer_hi[OSMOS_MAX_GPUS] = {(uint32_t)g->n_layers};
  hy4_stage_init_fields(f, f, w, o, o->ledger, dev0, 0, g->n_layers, true, n_stages == 1u);
  f->n_stages = n_stages;
  f->stages[0] = f;
  if (n_stages > 1u)
  {
    const uint32_t kvt = o->kv_tokens ? o->kv_tokens : o->max_ctx;
    const uint32_t kv_pages = kv_pages_for(kvt, KV_PAGE_TOKENS);
    if (!hy4_mgpu_plan(f, o, kv_pages, layer_lo, layer_hi, err))
      return free(f), NULL;
    f->layer_lo = (int)layer_lo[0];
    f->layer_hi = (int)layer_hi[0];
    f->stage_moe_bytes = hy4_stage_moe_bytes(f);
  }

  bool ok = hy4_stage_build_resident(f, fds, o, err);
  if (ok && n_stages > 1u)
  {
    const uint64_t b0 = f->bufs.bytes;
    ok = hy4_mgpu_create_stages(f, fds, o, layer_lo, layer_hi, err);
    if (ok)
      f->fixed_bytes += f->bufs.bytes - b0; /* include h_bounce_h in stage 0 fixed_bytes */
  }
  for (uint32_t d = 0; ok && o->adapter && d < n_stages; d++)
  {
    Hy4Forward *st = f->stages[d];
    if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      ok = osmos_fail(err, "hy4: hipSetDevice(%d) failed", st->device_id);
    else if ((ok = osmos_adapter_gpu_upload(o->adapter, &o->adapter_ov, st->ledger, &st->ad, err)))
      st->fixed_bytes += st->ad.bytes;
  }
  if (n_stages > 1u)
    (void)hipSetDevice(f->device_id);

  if (ok)
  {
    uint64_t total_fixed = 0, total_moe = 0;
    for (uint32_t d = 0; d < n_stages; d++)
      total_fixed += f->stages[d]->fixed_bytes, total_moe += f->stages[d]->stage_moe_bytes;
    uint64_t ram_cap[OSMOS_MAX_GPUS];
    for (uint32_t d = 0; d < n_stages; d++)
      ram_cap[d] = UINT64_MAX;
    if (o->budget == FIT_BUDGET_NOW && n_stages > 1u && f->ledger)
    {
      OsmosLedger *sl[OSMOS_MAX_GPUS];
      uint64_t sm[OSMOS_MAX_GPUS];
      for (uint32_t d = 0; d < n_stages; d++)
        sl[d] = f->stages[d]->ledger, sm[d] = f->stages[d]->stage_moe_bytes;
      experts_fit_now_split(sl, sm, n_stages, ram_cap);
    }
    for (uint32_t d = 0; ok && d < n_stages; d++)
    {
      Hy4Forward *st = f->stages[d];
      if (n_stages > 1u && hipSetDevice(st->device_id) != hipSuccess)
      {
        ok = osmos_fail(err, "hy4: hipSetDevice(%d) failed", st->device_id);
        break;
      }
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
      const uint64_t bufs_before = st->bufs.bytes;
      st->picks = o->picks;
      ok = hy4_experts(st, sb, err) && hy4_stream_bufs_make(st, err);
      st->picks = NULL;
      if (ok)
      {
        if (st->w4a4_experts)
          st->fixed_bytes += st->ex.w4.bytes;
        st->fixed_bytes += st->bufs.bytes - bufs_before;
      }
    }
    if (n_stages > 1u)
      (void)hipSetDevice(f->device_id);
  }
  if (ok)
  {
    hy4_engram_advise_random(f);
    f->identity = compute_identity(f);
  }
  if (!ok)
    return hy4_forward_destroy(f), (err && !*err ? osmos_fail(err, "the forward not made") : false), NULL;
  return f;
}

uint64_t hy4_forward_bytes(const Hy4Forward *f)
{
  if (!f)
    return 0;
  uint64_t tot = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      tot += f->stages[d]->fixed_bytes + f->stages[d]->pinned_bytes;
  return tot;
}
bool hy4_forward_whole(const Hy4Forward *f)
{
  if (!f)
    return false;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d] && !f->stages[d]->whole)
      return false;
  return true;
}
float hy4_forward_resident_frac(const Hy4Forward *f)
{
  if (!f)
    return 0.0f;
  if (f->n_stages <= 1u)
    return experts_resident_frac(&f->ex, f->whole);
  double num = 0.0, den = 0.0;
  for (uint32_t d = 0; d < f->n_stages; d++)
  {
    const Hy4Forward *st = f->stages[d];
    if (!st || !st->n_moe_slots)
      continue;
    num += (double)st->n_moe_slots * (double)experts_resident_frac(&st->ex, st->whole);
    den += (double)st->n_moe_slots;
  }
  return den > 0.0 ? (float)(num / den) : 1.0f;
}
const uint64_t *hy4_forward_picks(const Hy4Forward *f)
{
  if (!f || !f->picks_all)
    return NULL;
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t E = (uint32_t)g->n_experts;
  const uint32_t ML = g->n_layers > g->n_dense ? (uint32_t)(g->n_layers - g->n_dense) : 0u;
  if (!ML || !E)
    return NULL;
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Hy4Forward *st = f->stages[d];
    if (!st || !st->n_moe_slots)
      continue;
    if (ns > 1u && d > 0u && hipSetDevice(st->device_id) != hipSuccess)
      continue;
    if (st->whole && st->picks_d)
    {
      const size_t np = (size_t)st->n_moe_slots * E;
      uint32_t *tmp = malloc(np * sizeof *tmp);
      if (tmp && gpu_stream_drain(st->st) &&
          hipMemcpy(tmp, st->picks_d, np * sizeof *tmp, hipMemcpyDeviceToHost) == hipSuccess)
      {
        uint64_t *dst = f->picks_all + (size_t)st->moe_slot0 * E;
        for (size_t i = 0; i < np; i++)
          dst[i] += tmp[i];
        (void)hipMemset(st->picks_d, 0, np * sizeof *tmp);
      }
      free(tmp);
    }
    if (d > 0u && st->picks_all)
    {
      const size_t np = (size_t)st->n_moe_slots * E;
      uint64_t *dst = f->picks_all + (size_t)st->moe_slot0 * E;
      for (size_t i = 0; i < np; i++)
        dst[i] += st->picks_all[i], st->picks_all[i] = 0;
    }
  }
  if (ns > 1u)
    (void)hipSetDevice(f->device_id);
  return f->picks_all;
}
uint64_t hy4_forward_kv_bytes(const Hy4Forward *f)
{
  if (!f)
    return 0;
  uint64_t tot = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      tot += f->stages[d]->kv_bytes;
  return tot;
}
uint32_t hy4_forward_kv_pages(const Hy4Forward *f) { return f && f->kv_pool ? kv_pool_total(f->kv_pool) : 0; }
uint32_t hy4_forward_kv_used(const Hy4Forward *f) { return f ? kv_pool_used(f->kv_pool) : 0; }
bool hy4_forward_kv_full(const Hy4Forward *f) { return f && f->kv_full; }
void hy4_forward_kv_shuffle(Hy4Forward *f, uint64_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, (uint32_t)seed);
}
uint64_t hy4_identity(const Hy4Forward *f) { return f ? f->identity : 0; }
void hy4_forward_dq_note(const Hy4Forward *f, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  GpuDqStats dq;
  hy4_agg_dq_stats(f, &dq);
  osmos_dq_note(f->dq_mode, dq.n_q5k, dq.n_q8, dq.delta_bytes, dq.calib_hits, f->has_calib, out, cap);
}

void hy4_forward_extra_mem(const Hy4Forward *f, uint64_t *vram, uint64_t *ram, uint64_t *held, char *note,
                           size_t note_cap)
{
  MgpuStageMem st[OSMOS_MAX_GPUS];
  const uint32_t ns = f && f->n_stages > 1u ? f->n_stages : 0u;
  for (uint32_t d = 0; d < ns; d++)
  {
    const Hy4Forward *s = f->stages[d];
    st[d] = (MgpuStageMem){s ? s->device_id : 0, s ? s->layer_lo : 0, s ? s->layer_hi : 0, s ? s->ledger : NULL};
  }
  mgpu_extra_mem(st, ns, vram, ram, held, note, note_cap);
}

bool hy4_calib_register(const Hy4Forward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "hy4: invalid calibration register arguments");
  if (f->n_stages > 1u)
    return osmos_fail(err, "hy4: activation calibration requires a single GPU");
  const Hy4Weights *w = f->w;
  if (f->head8 && w->output && w->output->n_dims == 2 && w->output->dims[0] <= UINT32_MAX)
    if (!calib_tap_add_tensor(tap, w->output->name, f->head8, (uint32_t)w->output->dims[0], err))
      return false;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
  {
    const Hy4Forward *st = f->stages[d];
    if (!st || !st->dev)
      continue;
    for (size_t i = 0; i < w->model->n_tensors; i++)
    {
      const GgufTensor *t = &w->model->tensors[i];
      if (!st->dev[i] || t->n_dims != 2 || t == w->embed || (d > 0u && t == w->output) || t->dims[0] > UINT32_MAX)
        continue;
      if (!calib_tap_add_tensor(tap, t->name, st->dev[i], (uint32_t)t->dims[0], err))
        return false;
    }
  }
  return true;
}

void hy4_forward_adapter_note(const Hy4Forward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}
