/* MiniCPM5's forward made (osmos/mc5/forward.h): the dense tensors uploaded, the routed experts behind the membrane
   (every one resident at these sizes, the membrane's path kept for a small budget), the paged KV, the attention core,
   phase-aliased buffers and optional DSpark drafter - destroyed in reverse */
#define _GNU_SOURCE
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

#define MC5_ID_W4A4_TAG 0x5734413400000001ull /* "W4A4" identity salt (bit 1: w4a4_experts) */

static bool routed_expert(const Mc5Weights *w, const GgufTensor *t)
{
  for (int l = w->geo.n_dense; l < w->geo.n_layers; l++)
    if (t == w->layer[l].exp_gate || t == w->layer[l].exp_up || t == w->layer[l].exp_down)
      return true;
  return false;
}

static bool not_resident(const GgufTensor *t, void *arg) { return routed_expert(((Mc5Forward *)arg)->w, t); }

static bool mc5_w4_will_take(const Mc5Forward *f, const GgufTensor *t)
{
  if (!f->int4 || !t || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX ||
      !w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return false;
  const Mc5Weights *w = f->w;
  const Mc5Geometry *g = &w->geo;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Mc5Layer *L = &w->layer[l];
    if (t == L->q || t == L->gate)
      return true;
    if (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down))
      return true;
    if (l >= g->n_dense && (t == L->sh_gate || t == L->sh_up || t == L->sh_down))
      return true;
  }
  return false;
}

static bool mc5_dq_eligible(const Mc5Forward *f, const GgufTensor *t)
{
  const Mc5Weights *w = f->w;
  const Mc5Geometry *g = &w->geo;
  if (!t || t->n_dims != 2 || t == w->embed)
    return false;
  if (t == w->output)
    return true;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Mc5Layer *L = &w->layer[l];
    if (t == L->q || t == L->gate || t == L->out)
      return true;
    if (t == L->k || t == L->v)
      return osmos_dq_takes_sensitive(f->dq_mode);
    if (l < g->n_dense && (t == L->ffn_gate || t == L->ffn_up || t == L->ffn_down))
      return true;
    if (l >= g->n_dense && (t == L->sh_gate || t == L->sh_up || t == L->sh_down))
      return true;
  }
  return false;
}

static uint32_t mc5_dq_policy(const GgufTensor *t, void *arg)
{
  const Mc5Forward *f = (const Mc5Forward *)arg;
  if (f->dq_mode == OSMOS_DQ_NONE || !mc5_dq_eligible(f, t) || mc5_w4_will_take(f, t))
    return 0u;
  return osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]);
}

static uint64_t compute_identity(const Mc5Forward *f)
{
  const Mc5Weights *w = f->w;
  const Mc5Geometry *g = &w->geo;
  const uint64_t fields[] = {
      (uint64_t)g->n_layers,   (uint64_t)g->n_dense,   (uint64_t)g->n_embd,   (uint64_t)g->n_vocab,
      (uint64_t)g->n_heads,    (uint64_t)g->n_kv_heads,(uint64_t)g->head_dim, (uint64_t)g->rope_dim,
      (uint64_t)g->n_ff,       (uint64_t)g->n_experts, (uint64_t)g->n_used,   (uint64_t)g->ff_exp,
      (uint64_t)g->n_shexp,    (uint64_t)g->native_ctx,
  };
  uint64_t h = fnv(fields, sizeof fields, FNV_SEED);
  uint32_t fb[3];
  memcpy(&fb[0], &g->rms_eps, 4);
  memcpy(&fb[1], &g->rope_base, 4);
  memcpy(&fb[2], &g->expert_scale, 4);
  h = fnv(fb, sizeof fb, h);
  for (int i = 0; i < w->model->n_files; i++)
    h = fnv_file(w->model->paths[i], h);
  if (f->int4)
    h = fnv_u64(MC5_ID_W4A4_TAG | (f->w4a4_experts ? 2ull : 0ull), h);
  if (f->dq_mode != OSMOS_DQ_NONE && (f->dq_stats.n_q5k || f->dq_stats.n_q8))
  {
    h = fnv_u64(0x4451000000000000ull | ((uint64_t)f->dq_mode << 32) | ((uint64_t)f->dq_stats.n_q5k << 16) |
                    f->dq_stats.n_q8,
                h);
    if (f->has_calib && f->dq_stats.calib_hits > 0)
      h = fnv_u64(f->calib_id, h);
  }
  if (f->ad.identity)
    h = fnv_u64(f->ad.identity, h);
  return h;
}

/* the routed experts behind the membrane: the MoE layers' units, sized to the budget (experts_plan), read in;
   every one resident: their addresses' device table for route_tok */
bool mc5_experts(Mc5Forward *f, uint64_t budget, char *err)
{
  const Mc5Weights *w = f->w;
  const uint32_t E = (uint32_t)w->geo.n_experts, D0 = (uint32_t)w->geo.n_dense, ML = (uint32_t)w->geo.n_layers - D0;
  ExpertTensors t[MC5_MAX_LAYERS];
  for (uint32_t l = 0; l < ML; l++)
  {
    const Mc5Layer *L = &w->layer[D0 + l];
    t[l] = (ExpertTensors){L->exp_gate, L->exp_up, L->exp_down, false, false};
  }
  if (ML && f->int4 && !f->int4_dense)
  {
    if (!experts_try_w4a4_tensors(w->model, t, ML, E, (uint32_t)w->geo.n_used, 0, budget, f->fixed_bytes, 0, f->ledger, &f->bufs, f->st,
                                  &f->ex.w4, &f->exp_tab, &f->h_tab, &f->w4a4_experts, err))
      return false;
    if (f->w4a4_experts)
      return f->whole = true, true;
  }
  const ExpertsSetup s = {w->model, t, ML, E, budget, f->fixed_bytes, OSMOS_EXPERT_READERS, f->ledger, &f->bufs,
                          &f->xfds, &f->ex, &f->pinned_bytes, &f->whole, &f->exp_tab, &f->h_tab, &f->h_ex, NULL, false,
                          0, false};
  return experts_setup_tensors(&s, err);
}

static void print_profile(const Mc5Forward *f)
{
  if (f->pf.on <= 0)
    return;
  if (f->pf.dec_steps || f->pf.read_steps || f->pf.seed_calls || f->pf.draft_calls)
  {
    fprintf(stderr, "mc5 profile (MC5_PROFILE=%d):\n", f->pf.on);
    if (f->pf.dec_steps)
      fprintf(stderr, "  decode steps: %llu, avg %.3f ms\n", (unsigned long long)f->pf.dec_steps,
              1e3 * f->pf.dec_wall_s / (double)f->pf.dec_steps);
    if (f->pf.read_steps)
      fprintf(stderr, "  read steps:   %llu, avg %.3f ms\n", (unsigned long long)f->pf.read_steps,
              1e3 * f->pf.read_wall_s / (double)f->pf.read_steps);
    if (f->pf.seed_calls)
      fprintf(stderr, "  dspark seed:  %llu, avg %.3f ms\n", (unsigned long long)f->pf.seed_calls,
              1e3 * f->pf.seed_wall_s / (double)f->pf.seed_calls);
    if (f->pf.draft_calls)
      fprintf(stderr, "  dspark draft: %llu, avg %.3f ms\n", (unsigned long long)f->pf.draft_calls,
              1e3 * f->pf.draft_wall_s / (double)f->pf.draft_calls);
  }
  if (f->pf.on < 2)
    return;
  static const char *const part[MC5_PARTS] = {"attn q, gate, k, v", "qk rope, kv put", "attention", "attn out",
                                              "residual + norm",    "router",          "routed experts",
                                              "gather sum",         "shared expert",   "dense ffn",
                                              "embed, head"};
  const struct
  {
    const char *label;
    uint64_t steps;
    const double *s;
  } modes[2] = {
      {"decode", f->pf.dec_steps, f->pf.dec_part_s},
      {"read", f->pf.read_steps, f->pf.read_part_s},
  };
  for (int m = 0; m < 2; m++)
  {
    if (!modes[m].steps)
      continue;
    double sum = 0.0;
    for (int k = 0; k < MC5_PARTS; k++)
      sum += modes[m].s[k];
    if (!(sum > 0.0))
      continue;
    fprintf(stderr, "  [%s breakdown, %llu steps]\n", modes[m].label, (unsigned long long)modes[m].steps);
    for (int k = 0; k < MC5_PARTS; k++)
      fprintf(stderr, "    %-20s %7.3f ms (%4.1f%%)\n", part[k], 1e3 * modes[m].s[k] / (double)modes[m].steps,
              100.0 * modes[m].s[k] / sum);
  }
}

void mc5_forward_destroy(Mc5Forward *f)
{
  if (!f)
    return;
  if (f->s2)
    gpu_stream_drain((void *)f->s2), hipStreamDestroy((hipStream_t)f->s2);
  if (f->st)
    gpu_stream_drain((void *)f->st), hipStreamDestroy((hipStream_t)f->st);
  if (f->e_sh_in)
    (void)hipEventDestroy(f->e_sh_in);
  if (f->e_sh_out)
    (void)hipEventDestroy(f->e_sh_out);
  print_profile(f);
  gpu_event_destroy(f->wait_ev);
  attn_core_destroy(f->attn);
  df_buffers_free(&f->d); /* before gpu_bufs_free: d->attn borrows f->scratch */
  if (f->df)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, f->df_in_joint);
  experts_destroy(&f->ex); /* its readers stopped, then its memory */
  for (int i = 0; f->xfds && i < f->w->model->n_files; i++)
    if (f->xfds[i] >= 0)
      close(f->xfds[i]);
  free(f->xfds);
  free((void *)f->h_tab), free(f->h_ex);
  gpu_free_table(f->ledger, f->w->model, f->dev, f->in_joint); /* (a joint's members its buffer's) */
  kv_pool_destroy(f->kv_pool);
  osmos_adapter_gpu_free(&f->ad, f->ledger);
  gpu_bufs_free(&f->bufs);
  free(f->joints), free(f->in_joint), free(f->w4_m), free(f->dq_m), free(f->df_type), free(f->df_in_joint),
      free(f->slot);
  moe_stage_host_free(&f->moe_sc);
  free(f);
}

Mc5Forward *mc5_forward_create(const Mc5Weights *w, const Mc5Options *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !o || !o->max_tokens || o->max_tokens > o->max_ctx)
    return osmos_fail(err, "no weights or options, or a step past the context"), NULL;
  const Mc5Geometry *g = &w->geo;
  if (o->max_ctx > OPS_ATTN_MAX_KEYS)
    return osmos_fail(err, "max_ctx past OPS_ATTN_MAX_KEYS"), NULL;
  if (o->max_ctx > g->native_ctx)
    return osmos_fail(err, "a context past the model's native one (no YaRN here)"), NULL;
  if (g->n_layers > g->n_dense)
  {
    const uint64_t nk = (uint64_t)o->max_tokens * (uint64_t)g->n_used;
    const uint64_t scap = mc5_read_slots(o->max_tokens, g);
    const uint64_t max_w = (uint64_t)g->n_embd > (uint64_t)g->ff_exp ? (uint64_t)g->n_embd : (uint64_t)g->ff_exp;
    if (nk > (uint64_t)INT32_MAX || scap > (uint64_t)UINT32_MAX / max_w)
      return osmos_fail(err, "max_tokens past MoE slot/index bounds"), NULL;
  }
  if (o->int4 && o->no_int8)
    return osmos_fail(err, "mc5: --int4 cannot be combined with --no-int8"), NULL;
  Mc5Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  f->ledger = o->ledger, f->bufs.ledger = o->ledger, f->w = w, f->q8 = !o->no_int8, f->int4 = o->int4,
  f->int4_dense = o->int4_dense;
  f->dq_mode = o->dense_quant, f->dq_calib = o->calib, f->has_calib = o->calib != NULL,
  f->calib_id = o->calib ? o->calib->identity : 0ull;
  f->pf.on = osmos_env_int("MC5_PROFILE", 0, 0, 2);
  f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;

  Q4xDflashGeometry df_gw = {0};
  uint64_t df_scratch = 0;
  bool ok = mc5_df_validate(f, o->dspark, o->dspark_window, &df_gw, &df_scratch, err);
  ok = ok && (q4x_rope((uint32_t)g->head_dim, (uint32_t)g->rope_dim / 2, g->rope_base, g->native_ctx,
                       o->max_ctx < g->native_ctx ? o->max_ctx : g->native_ctx, Q4X_THETA_HF, &f->rope) ||
              osmos_fail(err, "the rope refused"));
  ok = ok && ((hipStreamCreate((hipStream_t *)&f->st) == hipSuccess &&
               hipStreamCreateWithFlags((hipStream_t *)&f->s2, hipStreamNonBlocking) == hipSuccess &&
               hipEventCreateWithFlags(&f->e_sh_in, hipEventDisableTiming) == hipSuccess &&
               hipEventCreateWithFlags(&f->e_sh_out, hipEventDisableTiming) == hipSuccess) ||
              osmos_fail(err, "the step's streams or events not made"));
  ok = ok && ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "the wait event not made"));
  ok = ok && gpu_upload_table_dq(f->ledger, w->model, GPU_READ_PIECE, not_resident, f,
                                 f->dq_mode != OSMOS_DQ_NONE ? mc5_dq_policy : NULL, f, f->dq_calib, f->st, &f->dev,
                                 &f->dq_m, &f->dq_stats, err);
  f->dq_calib = NULL;
  ok = ok && mc5_repack_w4a4(f, err);
  ok = ok && (mc5_joints_make(f) || osmos_fail(err, "the joint matrices not made (GPU memory)"));
  ok = ok && mc5_kv_make(f, o->kv_tokens, err);
  ok = ok && mc5_bufs_make(f, o->dspark ? &df_gw : NULL, df_scratch, err);
  ok = ok && mc5_df_make(f, o->dspark, &df_gw, o->dspark_q8, err);
  ok = ok && (!o->adapter || (o->adapter->n_embd == g->n_embd && o->adapter->n_layers == g->n_layers) ||
              osmos_fail(err, "adapter dimensions (%d x %d) mismatch model (%d x %d)", o->adapter->n_embd,
                         o->adapter->n_layers, g->n_embd, g->n_layers));
  ok = ok && osmos_adapter_gpu_upload(o->adapter, &o->adapter_ov, f->ledger, &f->ad, err);
  ok = ok && (hipDeviceSynchronize() == hipSuccess || osmos_fail(err, "GPU sync failed at create"));
  if (ok)
  {
    const uint64_t raw_fixed = gpu_table_bytes_dq(w->model, f->dev, f->in_joint, f->dq_m) + f->bufs.bytes +
                               f->d.bufs.bytes + f->df_bytes + f->ad.bytes;
    f->fixed_bytes = (uint64_t)((int64_t)raw_fixed + f->w4_dense_delta);
  }
  ok = ok && mc5_experts(f, o->budget == FIT_BUDGET_NOW ? experts_fit_now(f->ledger, f->fixed_bytes) : o->budget, err);
  ok = ok && mc5_stream_bufs_make(f, err);
  if (ok) /* include exp_tab, W4H32 slabs, and any streamed staging buffers added by mc5_experts / mc5_stream_bufs_make */
  {
    const uint64_t raw_fixed = gpu_table_bytes_dq(w->model, f->dev, f->in_joint, f->dq_m) + f->bufs.bytes +
                               f->d.bufs.bytes + f->df_bytes + f->ex.w4.bytes + f->ad.bytes;
    f->fixed_bytes = (uint64_t)((int64_t)raw_fixed + f->w4_dense_delta);
    f->identity = compute_identity(f);
  }
  if (!ok)
    return mc5_forward_destroy(f), (err && !*err ? osmos_fail(err, "the forward not made") : false), NULL;
  return f;
}

uint64_t mc5_forward_bytes(const Mc5Forward *f) { return f ? f->fixed_bytes + f->pinned_bytes : 0; }
bool mc5_forward_whole(const Mc5Forward *f) { return f && f->whole; }
float mc5_forward_resident_frac(const Mc5Forward *f)
{
  return !f ? 0.0f : experts_resident_frac(&f->ex, f->whole);
}
uint64_t mc5_forward_kv_bytes(const Mc5Forward *f) { return f ? f->kv_bytes : 0; }
uint32_t mc5_forward_kv_pages(const Mc5Forward *f) { return f ? (uint32_t)kv_pool_total(f->kv_pool) : 0; }
uint32_t mc5_forward_kv_used(const Mc5Forward *f) { return f ? kv_pool_used(f->kv_pool) : 0; }
bool mc5_forward_kv_full(const Mc5Forward *f) { return f && f->kv_full; }
void mc5_forward_kv_shuffle(Mc5Forward *f, uint64_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, (uint32_t)seed);
}

uint64_t mc5_identity(const Mc5Forward *f) { return f ? f->identity : 0; }
void mc5_forward_dq_note(const Mc5Forward *f, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!f || f->dq_mode == OSMOS_DQ_NONE)
    return;
  osmos_dq_note(f->dq_mode, f->dq_stats.n_q5k, f->dq_stats.n_q8, f->dq_stats.delta_bytes, f->dq_stats.calib_hits,
                f->has_calib, out, cap);
}

bool mc5_calib_register(const Mc5Forward *f, OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!f || !tap)
    return osmos_fail(err, "mc5: invalid calibration register arguments");
  const Mc5Weights *w = f->w;
  for (size_t i = 0; i < w->model->n_tensors; i++)
  {
    const GgufTensor *t = &w->model->tensors[i];
    if (!f->dev || !f->dev[i] || t->n_dims != 2 || t == w->embed || t->dims[0] > UINT32_MAX)
      continue;
    if (!calib_tap_add_tensor(tap, t->name, f->dev[i], (uint32_t)t->dims[0], err))
      return false;
  }
  return true;
}

void mc5_forward_adapter_note(const Mc5Forward *f, char *out, size_t cap)
{
  osmos_adapter_gpu_note(f ? &f->ad : NULL, out, cap);
}
