/* MiniCPM5's forward made (osmos/mc5/forward.h): the dense tensors uploaded, the routed experts behind the membrane
   (every one resident at these sizes, the membrane's path kept for a small budget), the paged KV, the attention core,
   a step's buffers - destroyed in reverse */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"
#include "mc5_impl.h"
#include "osmos/err.h"

#define READ_PIECE (64ull << 20)

static bool routed_expert(const Mc5Weights *w, const GgufTensor *t)
{
  for (int l = w->geo.n_dense; l < w->geo.n_layers; l++)
    if (t == w->layer[l].exp_gate || t == w->layer[l].exp_up || t == w->layer[l].exp_down)
      return true;
  return false;
}

static bool not_resident(const GgufTensor *t, void *arg) { return routed_expert(((Mc5Forward *)arg)->w, t); }

/* the routed experts behind the membrane: the MoE layers' units, sized to the budget (experts_plan), read in;
   every one resident: their addresses' device table for route_tok */
bool mc5_experts(Mc5Forward *f, uint64_t budget, char *err)
{
  const Mc5Weights *w = f->w;
  const Gguf *m = w->model;
  const uint32_t E = (uint32_t)w->geo.n_experts, D0 = (uint32_t)w->geo.n_dense, ML = (uint32_t)w->geo.n_layers - D0;
  ExpertTensors t[MC5_MAX_LAYERS];
  for (uint32_t l = 0; l < ML; l++)
  {
    const Mc5Layer *L = &w->layer[D0 + l];
    t[l] = (ExpertTensors){L->exp_gate, L->exp_up, L->exp_down, false};
  }
  const size_t n = (size_t)ML * E;
  PoolUnit *units = calloc(n, sizeof *units);
  uint32_t *order = experts_order(ML, E, NULL, false);
  bool ok = units && order && (f->xfds = malloc((size_t)m->n_files * sizeof *f->xfds));
  for (int i = 0; ok && i < m->n_files; i++)
    f->xfds[i] = -1;
  for (int i = 0; ok && i < m->n_files; i++)
    ok = (f->xfds[i] = open(m->paths[i], O_RDONLY | O_DIRECT)) >= 0;
  ok = (ok && expert_units(t, ML, E, f->xfds, units, n) == n) ||
       osmos_fail(err, "out of memory, a model file not opened O_DIRECT, or the experts not n_experts equal slices");
  ExpertsPlan plan;
  char merr[OSMOS_ERR] = "";
  ok = ok && (experts_plan(units, ML, E, order, 0, budget, f->fixed_bytes, ARENA_GRAIN, &plan) ||
              osmos_fail(err, "the experts' plan refused"));
  ok = ok && (experts_create(f->ledger, units, ML, E, order, &plan, ARENA_GRAIN, MC5_EXPERT_READERS, experts_host_copy,
                             NULL, 0, true, &f->ex, merr) ||
              osmos_fail(err, "%s", merr[0] ? merr : "the experts' membrane refused"));
  if (ok)
    f->pinned_bytes = host_slots_bytes(f->ex.slots) + host_slots_bytes(f->ex.stream);
  if (ok && (f->whole = membrane_whole(f->ex.mem)))
  {
    const void **tab = experts_ready_tab(f->ex.mem, ML, E, 3);
    ok = (tab && mc5_alloc(&f->bufs, &f->exp_tab, n * 3 * sizeof *tab) &&
          hipMemcpy(f->exp_tab, tab, n * 3 * sizeof *tab, hipMemcpyHostToDevice) == hipSuccess) ||
         osmos_fail(err, "the experts' address table not made");
    f->h_tab = tab;
  }
  ok = ok && ((f->h_ex = malloc(E * sizeof *f->h_ex)) || osmos_fail(err, "out of memory"));
  free(units), free(order);
  return ok;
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
  if (f->pf.on > 1 && f->pf.steps)
  {
    static const char *const part[MC5_PARTS] = {"attn q, gate, k, v", "qk rope, kv put", "attention", "attn out",
                                                "residual + norm", "router", "routed experts", "gather sum",
                                                "shared expert", "combine", "dense ffn", "embed, head"};
    double sum = 0;
    for (int k = 0; k < MC5_PARTS; k++)
      sum += f->pf.part_s[k];
    for (int k = 0; k < MC5_PARTS; k++)
      fprintf(stderr, "  %-20s %7.3f ms a decode step (%4.1f%%)\n", part[k], 1e3 * f->pf.part_s[k] / (double)f->pf.steps,
              100 * f->pf.part_s[k] / sum);
  }
  gpu_event_destroy(f->wait_ev);
  attn_core_destroy(f->attn);
  df_buffers_free(&f->d);
  if (f->df)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, NULL);
  experts_destroy(&f->ex); /* its readers stopped, then its memory */
  for (int i = 0; f->xfds && i < f->w->model->n_files; i++)
    if (f->xfds[i] >= 0)
      close(f->xfds[i]);
  free(f->xfds);
  free((void *)f->h_tab), free(f->h_ex);
  gpu_free_table(f->ledger, f->w->model, f->dev, f->in_joint); /* (a joint's members its buffer's) */
  kv_pool_destroy(f->kv_pool);
  gpu_bufs_free(&f->bufs);
  free(f->joints), free(f->in_joint), free(f->df_type);
  free(f->slot), free(f->h_sidx), free(f->h_by), free(f->h_rcnt), free(f->rkey), free(f->h_rgidx), free(f->h_rhidx);
  free(f->moe_build), free(f->h_estart), free(f->h_run), free(f->h_ent);
  free(f);
}

/* every layer's: GQA over the paged Q8_0 rows, sigmoid(gate) a value, on the matrix cores - a prompt's by spans (its
   tokens sharing a span's keys); a decode's core the same desc with a window the whole context (attn_desc's users) */
static AttnCoreDesc attn_desc(const Mc5Forward *f)
{
  const Mc5Geometry *g = &f->w->geo;
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads, .kv_heads = (uint32_t)g->n_kv_heads,
                        .dk = (uint32_t)g->head_dim, .dv = (uint32_t)g->head_dim, .k_rows = ATTN_ROWS_Q8_0,
                        .v_rows = ATTN_ROWS_Q8_0, .scaling = 1.0f / sqrtf((float)g->head_dim),
                        .term = ATTN_TERM_NONE, .gate = ATTN_GATE_VALUE, .block = ATTN_BLOCK_HEADS, .unit = 128,
                        .apart = false, .max_tokens = f->max_tokens, .max_keys = f->max_ctx,
                        .page_size = KV_PAGE_TOKENS};
}

static bool kv_make(Mc5Forward *f, uint32_t kv_tokens, char *err)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t pages = kv_pages_for(kv_tokens ? kv_tokens : f->max_ctx, KV_PAGE_TOKENS);
  if (!(f->kv_pool = kv_pool_create(pages ? pages : 1u, KV_PAGE_TOKENS, err)))
    return false;
  const uint64_t slab = kv_pool_total(f->kv_pool) * KV_PAGE_TOKENS *
                        q4x_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim));
  for (int l = 0; l < g->n_layers; l++)
    if (!mc5_alloc(&f->bufs, &f->kc[l], slab) || !mc5_alloc(&f->bufs, &f->vc[l], slab))
      return osmos_fail(err, "GPU memory refused (the KV cache pool)");
  f->kv_bytes = 2 * (uint64_t)g->n_layers * slab;
  return true;
}

Mc5Forward *mc5_forward_create(const Mc5Weights *w, const Mc5Options *o, char err[OSMOS_ERR])
{
  if (!w || !o || !o->max_tokens || o->max_tokens > o->max_ctx)
    return osmos_fail(err, "no weights or options, or a step past the context"), NULL;
  Mc5Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  const Mc5Geometry *g = &w->geo;
  f->ledger = o->ledger, f->bufs.ledger = o->ledger, f->w = w, f->q8 = !o->no_int8;
  f->pf.on = getenv("MC5_PROFILE") ? atoi(getenv("MC5_PROFILE")) : 0; /* (Hy4's HY4_PROFILE's: a measurement's) */
  f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  const uint64_t n = o->max_tokens, lr = f->logit_rows, D = (uint64_t)g->n_embd, V = (uint64_t)g->n_vocab;
  const uint64_t q = (uint64_t)g->n_heads * g->head_dim, kv = (uint64_t)g->n_kv_heads * g->head_dim;
  const uint64_t K = (uint64_t)g->n_used, ffe = (uint64_t)g->ff_exp, E = (uint64_t)g->n_experts;
  const uint64_t ff = (uint64_t)g->n_ff > ffe * g->n_shexp ? (uint64_t)g->n_ff : ffe * g->n_shexp;
  const uint64_t nk = n * K, ecap = mc5_read_entries(n, g), scap = mc5_read_slots(n, g);
  uint64_t wide = ff > q ? ff : q;
  wide = wide > D ? wide : D;
  if (o->dspark)
  {
    const Q4xDflashGeometry *dg = &o->dspark->geo;
    const uint64_t dt = (uint64_t)dg->n_taps * (uint64_t)dg->n_embd,
                   dq = (uint64_t)dg->n_heads * (uint64_t)dg->head_dim, df = (uint64_t)dg->ff;
    if (dt > wide)
      wide = dt;
    if (dq > wide)
      wide = dq;
    if (df > wide)
      wide = df;
  }
  f->moe_cap = (3 * nk + 2 * scap + 5 * ecap + 3 * E) * 4 + 3 * ecap * sizeof(void *) + 16 * MOE_STAGE_ALIGN;
  const AttnCoreDesc ad = attn_desc(f);
  const uint64_t scratch = attn_core_scratch(&ad);
  /* (xg and eg_h a chunk's rows past the last: the matvec path's mv_group_tok reads an entry's MV_MAX_TOKENS rows) */
  const GpuWant want[] = {
      {&f->tok, n * 4}, {&f->h, n * D * F}, {&f->xn, n * D * F}, {&f->y, n * D * F}, {&f->q, n * q * F},
      {&f->gate, n * q * F}, {&f->k, n * kv * F}, {&f->v, n * kv * F}, {&f->qr, n * q * F}, {&f->kr, n * kv * F},
      {&f->att, n * q * F}, {&f->ga, n * ff * F}, {&f->up, n * ff * F}, {&f->act, n * ff * F},
      {&f->logit_r, n * E * F}, {&f->wtok, nk * F}, {&f->xg, (nk + MV_MAX_TOKENS) * D * F},
      {&f->eg_g, nk * ffe * F}, {&f->eg_u, nk * ffe * F}, {&f->eg_h, (nk + MV_MAX_TOKENS) * ffe * F},
      {&f->eg_y, nk * D * F}, {&f->wsel, nk * F}, {&f->sh, n * D * F},
      {&f->xq, n * D}, {&f->xqd, n * (D / 32) * F}, {&f->hq, (nk + MV_MAX_TOKENS) * ffe},
      {&f->hqd, (nk + MV_MAX_TOKENS) * (ffe / 32) * F}, {&f->idx, nk * 4}, {&f->gidx, nk * 4}, {&f->sidx, nk * 4},
      {&f->cnt, nk * 4}, {&f->xrow, nk * 4}, {&f->wptr, 3 * nk * sizeof(void *)}, {&f->hk, lr * D * F},
      {&f->xf, lr * D * F}, {&f->logits, lr * V * F}, {&f->ids, lr * 4}, {&f->argmax, ops_argmax_scratch((uint32_t)lr)},
      {&f->attn_scratch, scratch}, {&f->x16, (uint64_t)MM_MAX_TOKENS * wide * 2},
      {&f->xe16, scap * (D > ffe ? D : ffe) * 2}, {&f->overflow, 8}, {&f->moe_dev, f->moe_cap},
  };
  bool ok = q4x_rope((uint32_t)g->head_dim, (uint32_t)g->rope_dim / 2, g->rope_base, g->native_ctx,
                     o->max_ctx < g->native_ctx ? o->max_ctx : g->native_ctx, Q4X_THETA_HF, &f->rope) ||
            osmos_fail(err, "the rope refused");
  ok = ok && (o->max_ctx <= g->native_ctx || osmos_fail(err, "a context past the model's native one (no YaRN here)"));
  ok = ok && ((hipStreamCreate((hipStream_t *)&f->st) == hipSuccess &&
               hipStreamCreateWithFlags((hipStream_t *)&f->s2, hipStreamNonBlocking) == hipSuccess &&
               hipEventCreateWithFlags(&f->e_sh_in, hipEventDisableTiming) == hipSuccess &&
               hipEventCreateWithFlags(&f->e_sh_out, hipEventDisableTiming) == hipSuccess) ||
              osmos_fail(err, "the step's streams or events not made"));
  ok = ok && ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "the wait event not made"));
  ok = ok && gpu_upload_table(f->ledger, w->model, READ_PIECE, not_resident, f, &f->dev, err);
  ok = ok && (mc5_joints_make(f) || osmos_fail(err, "the joint matrices not made (GPU memory)"));
  ok = ok && kv_make(f, o->kv_tokens, err);
  ok = ok && (gpu_bufs_alloc(&f->bufs, f->ledger, want, sizeof want / sizeof *want) ||
              osmos_fail(err, "GPU memory refused (a step's buffers)"));
  ok = ok && mc5_pinned(&f->bufs, &f->pin_flags, 8) &&
       (f->ovf = (OverflowFlag){f->overflow, 8, false, f->pin_flags}, overflow_reset(&f->ovf, err)) &&
       (f->fault = f->overflow + 1) && mc5_pinned(&f->bufs, &f->pin_tok, n * 4) &&
       mc5_pinned(&f->bufs, &f->moe_pin, f->moe_cap) && mc5_pinned(&f->bufs, &f->pin_idx, nk * 4) &&
       mc5_pinned(&f->bufs, &f->pin_w, nk * F) && (f->slot = malloc(n * 4)) && (f->h_sidx = malloc(nk * 4)) &&
       (f->h_by = malloc(nk * 4)) && (f->h_rcnt = malloc(ecap * 4)) && (f->rkey = malloc(ecap * 8)) &&
       (f->h_rgidx = malloc(scap * 4)) && (f->h_rhidx = malloc(scap * 4)) && (f->moe_build = malloc(f->moe_cap)) &&
       (f->h_estart = malloc((E + 1) * 4)) && (f->h_run = malloc(E * 16)) &&
       (f->h_ent = malloc(ecap * sizeof *f->h_ent)) && hipDeviceSynchronize() == hipSuccess;
  ok = ok && (f->attn = attn_core_create(&ad, f->attn_scratch, scratch, err)) != NULL;
  ok = ok && mc5_df_make(f, o->dspark, o->dspark_window, o->dspark_q8, err); /* (before the experts: its bytes the fixed part's) */
  if (ok)
    f->fixed_bytes = gpu_table_bytes(w->model, f->dev, f->in_joint) + f->bufs.bytes + f->d.bufs.bytes + f->df_bytes;
  ok = ok && mc5_experts(f, o->budget == FIT_BUDGET_NOW ? experts_fit_now(f->ledger, f->fixed_bytes) : o->budget, err);
  if (!ok)
    return mc5_forward_destroy(f), (err && !*err ? osmos_fail(err, "the forward not made") : false), NULL;
  return f;
}

uint64_t mc5_forward_bytes(const Mc5Forward *f) { return f ? f->fixed_bytes + f->pinned_bytes : 0; }
bool mc5_forward_whole(const Mc5Forward *f) { return f && f->whole; }
uint64_t mc5_forward_kv_bytes(const Mc5Forward *f) { return f ? f->kv_bytes : 0; }
uint32_t mc5_forward_kv_pages(const Mc5Forward *f) { return f ? (uint32_t)kv_pool_total(f->kv_pool) : 0; }
uint32_t mc5_forward_kv_used(const Mc5Forward *f) { return f ? kv_pool_used(f->kv_pool) : 0; }
bool mc5_forward_kv_full(const Mc5Forward *f) { return f && f->kv_full; }
void mc5_forward_kv_shuffle(Mc5Forward *f, uint64_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, (uint32_t)seed);
}

uint64_t mc5_identity(const Mc5Forward *f)
{
  if (!f)
    return 0;
  uint64_t h = fnv(&f->w->geo, sizeof f->w->geo, FNV_SEED);
  for (int i = 0; i < f->w->model->n_files; i++)
    h = fnv_file(f->w->model->paths[i], h);
  return h;
}
