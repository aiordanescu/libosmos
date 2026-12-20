/* DeepSeek's forward, its weights made resident (ds4_impl.h): host-to-device copies, dense weights (Q5_K repacked),
   the experts' pool in their order, wo_a tables, and on-demand BF16 guess routers for streamed builds */
#define _GNU_SOURCE /* O_DIRECT */
#include <stdlib.h>
#include <string.h>
#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/mem/arena.h"
#include <math.h>
#include "osmos/mem/experts.h"
#include "osmos/mem/hip_slots.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/qtype.h"
#include "osmos/run/fit.h"

#define FWD_REPACK_STAGE (64u << 20)
#define FWD_FETCH_THREADS 12
#define TENSORS_A_LAYER (sizeof(LayerWeights) / sizeof(const GgufTensor *))
_Static_assert(sizeof(LayerWeights) % sizeof(const GgufTensor *) == 0, "LayerWeights is its tensors and only them");
_Static_assert(sizeof(Scratch) % sizeof(void *) == 0, "Scratch is its device buffers and only them");

bool fwd_put(void *dev, const void *host, uint64_t bytes)
{
  return hipMemcpy(dev, host, bytes, hipMemcpyHostToDevice) == hipSuccess;
}

bool fwd_put_async(void *dev, const void *pinned, uint64_t bytes)
{
  return hipMemcpyAsync(dev, pinned, bytes, hipMemcpyHostToDevice, NULL) == hipSuccess;
}

bool fwd_copy(void *dst, const void *src, uint64_t bytes)
{
  return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, NULL) == hipSuccess;
}

void fwd_probe(const Forward *f, const char *step, int layer, int index, void *dev, uint64_t n, bool ints)
{
  if (f->probe && hipDeviceSynchronize() == hipSuccess)
    f->probe(step, layer, index, dev, n, ints, f->probe_arg);
}

static bool direct_units(Forward *f, PoolUnit *all)
{
  for (uint32_t u = 0; u < f->n_expert_units; u++)
    for (int k = 0; k < all[u].n_parts; k++)
    {
      int i = 0;
      while (i < FWD_MAX_FILES && f->fds[i] != all[u].part[k].fd)
        i++;
      if (i == FWD_MAX_FILES || f->dfds[i] < 0)
        return false;
      all[u].part[k].fd = f->dfds[i];
    }
  return true;
}

static bool w4_eligible(const Weights *w, int n_layers, const GgufTensor *t)
{
  /* Keep state-boundary projections (MLA KV writers kv/comp_kv, post-attention out_b, comp_gate, and sparse
     indexer ix_k/ix_q_b) in source precision; run q_a/q_b and shared/routed MoE FFN in W4A4 */
  for (int l = 0; l < n_layers; l++)
  {
    const LayerWeights *L = &w->layer[l];
    if (t == L->q_a || t == L->q_b || t == L->sh_gate || t == L->sh_up || t == L->sh_down)
      return true;
  }
  return false;
}

static bool w4_repacks(const Forward *f, const GgufTensor *t, uint32_t *rows, uint32_t *cols)
{
  if (!f->int4 || !t || t->n_dims != 2 || !w4_eligible(f->w, f->n_layers, t))
    return false;
  if (t->dims[1] > UINT32_MAX || t->dims[0] > UINT32_MAX || !t->dims[1] || (t->bytes % t->dims[1]) != 0)
    return false;
  *rows = (uint32_t)t->dims[1], *cols = (uint32_t)t->dims[0];
  return w4a4_takes(t->type, *rows, *cols);
}

static bool repacks(const Weights *w, const GgufTensor *t, uint32_t *rows, uint32_t *cols)
{
  if (t->type != QUANT_Q5_K || t == w->embed || t->n_dims < 2)
    return false;
  uint64_t r = 1;
  for (uint32_t d = 1; d < t->n_dims; d++)
    r *= t->dims[d];
  *rows = (uint32_t)r, *cols = (uint32_t)t->dims[0];
  return r % MM_TILE == 0 && t->dims[0] % QUANT_Q5_K_VALUES == 0 && r <= UINT32_MAX;
}

static bool repack_all(Forward *f, const GgufTensor *const *t_res, size_t n_t)
{
  bool any = false;
  for (size_t i = 0; i < n_t && !any; i++)
  {
    uint32_t rows, cols;
    any = w4_repacks(f, t_res[i], &rows, &cols) || repacks(f->w, t_res[i], &rows, &cols);
  }
  if (!any)
    return true;
  void *stage = NULL;
  bool ok = ledger_malloc(f->ledger, &stage, FWD_REPACK_STAGE) == hipSuccess;
  for (size_t i = 0; ok && i < n_t; i++)
  {
    uint32_t rows, cols;
    if (w4_repacks(f, t_res[i], &rows, &cols))
    {
      uint8_t *dev = (uint8_t *)fwd_dev(f, t_res[i]);
      const uint64_t in = (t_res[i]->bytes / rows) * W4A4_TILE_ROWS;
      const uint64_t out = w4a4_mat_bytes(W4A4_TILE_ROWS, cols), tiles = rows / W4A4_TILE_ROWS;
      const uint64_t per = FWD_REPACK_STAGE / in ? FWD_REPACK_STAGE / in : 1;
      ok = per * in <= FWD_REPACK_STAGE;
      if (out <= in)
        for (uint64_t lo = 0, hi; ok && lo < tiles; lo = hi)
        {
          hi = tiles - lo < per ? tiles : lo + per;
          ok = hipMemcpyAsync(stage, dev + lo * in, (hi - lo) * in, hipMemcpyDeviceToDevice, NULL) == hipSuccess &&
               w4a4_repack(t_res[i]->type, stage, (uint32_t)((hi - lo) * W4A4_TILE_ROWS), cols, dev + lo * out, NULL);
        }
      else
        for (uint64_t hi = tiles, lo; ok && hi > 0; hi = lo)
        {
          lo = hi > per ? hi - per : 0;
          ok = hipMemcpyAsync(stage, dev + lo * in, (hi - lo) * in, hipMemcpyDeviceToDevice, NULL) == hipSuccess &&
               w4a4_repack(t_res[i]->type, stage, (uint32_t)((hi - lo) * W4A4_TILE_ROWS), cols, dev + lo * out, NULL);
        }
      f->ttype[weights_tensor_index(f->w, t_res[i])] = DS4_TYPE_W4A4;
      continue;
    }
    if (!repacks(f->w, t_res[i], &rows, &cols))
      continue;
    uint8_t *dev = (uint8_t *)fwd_dev(f, t_res[i]);
    const uint64_t in = (uint64_t)MM_TILE * (cols / QUANT_Q5_K_VALUES) * QUANT_Q5_K_BYTES;
    const uint64_t out = QUANT_Q5_KR_BYTES(MM_TILE, cols), tiles = rows / MM_TILE;
    const uint64_t per = FWD_REPACK_STAGE / in ? FWD_REPACK_STAGE / in : 1;
    ok = per * in <= FWD_REPACK_STAGE;
    for (uint64_t hi = tiles, lo; ok && hi > 0; hi = lo)
    {
      lo = hi > per ? hi - per : 0;
      ok = hipMemcpyAsync(stage, dev + lo * in, (hi - lo) * in, hipMemcpyDeviceToDevice, NULL) == hipSuccess &&
           quant_repack_q5k(stage, (uint32_t)((hi - lo) * MM_TILE), cols, dev + lo * out, NULL);
    }
    f->ttype[weights_tensor_index(f->w, t_res[i])] = QUANT_Q5_KR;
  }
  if (ok)
    ok = hipDeviceSynchronize() == hipSuccess;
  else
    (void)hipDeviceSynchronize();
  if (stage)
    ledger_free(f->ledger, stage);
  return ok;
}

static bool copy_on_stream(void *dst, const void *src, uint64_t bytes, void *ctx)
{
  (void)ctx;
  return ops_copy(dst, src, bytes, NULL);
}

bool fwd_dense(Forward *f, char *err)
{
  const Weights *w = f->w;
  const uint32_t E = (uint32_t)f->g->n_experts;
  const size_t n_res_max = 3 + (size_t)f->n_layers * TENSORS_A_LAYER;
  f->n_expert_units = (uint32_t)f->n_layers * E;
  PoolUnit *all = calloc((size_t)w->geo.n_layers * E, sizeof *all);
  PoolUnit *res = calloc(n_res_max, sizeof *res);
  const GgufTensor **t_res = calloc(n_res_max, sizeof *t_res);
  f->tdev = calloc(weights_tensors(w), sizeof *f->tdev);
  f->ttype = calloc(weights_tensors(w), sizeof *f->ttype);
  bool ok = all && res && t_res && f->tdev && f->ttype &&
            weights_experts(w, f->fds, all, (size_t)w->geo.n_layers * E) == (size_t)w->geo.n_layers * E;
  if (!ok)
  {
    free(all), free(res), free(t_res);
    return osmos_fail(err, "out of memory, or the experts' units");
  }
  size_t n_t = 0;
  t_res[n_t++] = w->embed, t_res[n_t++] = w->output, t_res[n_t++] = w->output_norm;
  for (int l = 0; l < f->n_layers; l++)
  {
    const LayerWeights *L = &w->layer[l];
    const GgufTensor *const *t = (const GgufTensor *const *)L;
    for (size_t i = 0; i < TENSORS_A_LAYER; i++)
      if (t[i] && t[i] != L->eg_embd && t[i] != L->exp_gate && t[i] != L->exp_up && t[i] != L->exp_down &&
          t[i] != L->eg_q && t[i] != L->eg_k && t[i] != L->eg_gate)
        t_res[n_t++] = t[i];
  }
  for (size_t i = 0; i < n_t; i++)
  {
    uint32_t rows, cols;
    res[i] = (PoolUnit){.part = {{f->fds[t_res[i]->file], t_res[i]->offset, t_res[i]->bytes}}, .n_parts = 1};
    if (w4_repacks(f, t_res[i], &rows, &cols))
    {
      const uint64_t w4b = w4a4_mat_bytes(rows, cols);
      if (w4b > t_res[i]->bytes)
        res[i].part[1] = (PoolRange){-1, 0, w4b - t_res[i]->bytes}, res[i].n_parts = 2;
    }
    else if (repacks(w, t_res[i], &rows, &cols))
      res[i].part[1] = (PoolRange){-1, 0, QUANT_Q5_KR_BYTES(rows, cols) - t_res[i]->bytes}, res[i].n_parts = 2;
  }
  char perr[OSMOS_ERR] = "";
  if (!(f->gpu_slots = hip_slots_create(f->ledger, perr)) ||
      !(f->res = resident_create(res, n_t, hip_slots(f->gpu_slots), FWD_FETCH_THREADS, perr)))
    ok = osmos_fail(err, "%s", perr);
  for (size_t i = 0; ok && i < n_t; i++)
  {
    const void *dev[POOL_PARTS];
    ok = resident_dev(f->res, i, dev);
    f->tdev[weights_tensor_index(w, t_res[i])] = dev[0];
  }
  ok = ok && (repack_all(f, t_res, n_t) || osmos_fail(err, "the Q5_K matrices' repack failed"));
  free(res), free(t_res);
  f->units = all;
  return ok;
}

static uint64_t built(const Forward *f)
{
  return f->bufs.bytes + resident_bytes(f->res) + f->w4_ex.bytes + fwd_drafter_bytes(f->drafter) +
         recur_device_bytes(f->recur) + rowread_cache_bytes(f->eg_read);
}

uint64_t fwd_guess_router_bytes(const Forward *f)
{
  if (f->no_guess)
    return 0;
  uint64_t total = 0;
  for (int l = 1; l < f->n_layers; l++)
  {
    const GgufTensor *t = f->w->layer[l].router;
    if (t->type == QTYPE_F32)
      total += (t->bytes / sizeof(float)) * sizeof(uint16_t);
  }
  return total;
}

/* A3: convert already-resident F32 routers to BF16 (nearest, ties to even) for streamed builds only, zero disk reads.
   Fold layer l's ffn_norm / layer l-1's ffn_norm into the copy's columns so guessing layer l from layer l-1's
   normalized FFN input matches layer l's per-channel RMSNorm scale at zero runtime cost. */
bool fwd_guess_routers(Forward *f, const Weights *w, char *err)
{
  bool ok = true;
  uint64_t max_bytes = 0;
  for (int l = 1; !f->no_guess && l < f->n_layers; l++)
    if (w->layer[l].router->type == QTYPE_F32 && w->layer[l].router->bytes > max_bytes)
      max_bytes = w->layer[l].router->bytes;
  if (!max_bytes)
    return true;
  const uint32_t D = (uint32_t)f->g->n_embd;
  float *na = malloc(D * sizeof(float));
  float *nb = malloc(D * sizeof(float));
  float *x = malloc(max_bytes);
  uint16_t *h = malloc((max_bytes / sizeof(float)) * sizeof(uint16_t));
  ok = na && nb && x && h;
  for (int l = 1; ok && l < f->n_layers; l++)
  {
    const GgufTensor *t = w->layer[l].router;
    if (t->type != QTYPE_F32)
      continue;
    const uint64_t n = t->bytes / sizeof(float);
    ok = hipMemcpy(x, fwd_dev(f, t), t->bytes, hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(na, fwd_dev(f, w->layer[l - 1].ffn_norm), D * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(nb, fwd_dev(f, w->layer[l].ffn_norm), D * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
    for (uint64_t i = 0; ok && i < n; i++)
    {
      const uint32_t c = (uint32_t)(i % D);
      const float v = fabsf(na[c]) > 1e-6f ? x[i] * (nb[c] / na[c]) : x[i];
      uint32_t u;
      memcpy(&u, &v, 4);
      h[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    ok = ok && fwd_alloc(&f->bufs, &f->guess_router[l], n * sizeof *h) && fwd_put(f->guess_router[l], h, n * sizeof *h);
  }
  free(na), free(nb), free(x), free(h);
  return ok || osmos_fail(err, "a router's copy for the guess could not be made");
}

bool fwd_experts(Forward *f, uint64_t budget, const uint64_t *picks, uint32_t keep, bool huge_pages, char *err)
{
  const uint32_t E = (uint32_t)f->g->n_experts;
  uint32_t *order = experts_order((uint32_t)f->n_layers, E, picks, true);
  ExpertsPlan plan = {0};
  uint64_t fixed = built(f);
  if (budget == FIT_BUDGET_NOW)
    budget = experts_fit_now(f->ledger, fixed);
  const uint64_t guess_b = fwd_guess_router_bytes(f);
  bool ok = (order || osmos_fail(err, "out of memory (the experts' order)")) &&
            (!keep || fwd_keep(f, keep, picks, err));
  if (ok && f->int4 && !f->int4_dense && (f->cpu || huge_pages))
    return free(order), osmos_fail(err, "--int4: the routed experts as W4H32 take neither the CPU lane nor the NPU's "
                                        "huge pages; --int4-dense keeps the routed experts in source precision");
  if (ok && f->int4 && !f->int4_dense)
  {
    const uint32_t D = (uint32_t)f->g->n_embd, FF = (uint32_t)f->g->expert_ff;
    W4a4ExpertLayer linfo[WEIGHTS_MAX_LAYERS];
    for (int l = 0; l < f->n_layers; l++)
    {
      const LayerWeights *Ly = &f->w->layer[l];
      linfo[l] = (W4a4ExpertLayer){{Ly->exp_gate->type, Ly->exp_up->type, Ly->exp_down->type},
                                   {FF, FF, D},
                                   {D, D, FF},
                                   false};
    }
    const size_t n_u = (size_t)f->n_layers * E;
    const uint64_t w4_post = (uint64_t)n_u * sizeof *f->picks_d + GPU_BUFS_PAD;
    if (!experts_try_w4a4(f->units, linfo, f->live, (uint32_t)f->n_layers, E, (uint32_t)f->g->n_used, 0, budget, fixed, w4_post, f->ledger,
                          &f->bufs, NULL, &f->w4_ex, &f->exp_tab, NULL, &f->w4a4_experts, err))
      return free(order), false;
    if (f->w4a4_experts)
    {
      const bool wok = fwd_alloc(&f->bufs, &f->picks_d, n_u * sizeof *f->picks_d) &&
                       (f->picks_all = calloc(n_u, sizeof *f->picks_all)) != NULL &&
                       (f->picks_tmp = calloc(n_u, sizeof *f->picks_tmp)) != NULL &&
                       hipStreamCreateWithFlags(&f->s2, hipStreamNonBlocking) == hipSuccess &&
                       hipEventCreateWithFlags(&f->e_sh_in, hipEventDisableTiming) == hipSuccess &&
                       hipEventCreateWithFlags(&f->e_sh_out, hipEventDisableTiming) == hipSuccess;
      free(order);
      if (!wok)
        return osmos_fail(err, "GPU/host allocation refused (W4A4 resident experts)");
      f->whole = true;
      f->whole_checked = true;
      f->budget = built(f);
      return true;
    }
  }
  ok = ok && (experts_plan(f->units, (uint32_t)f->n_layers, E, order, f->live, 0, budget, fixed, ARENA_GRAIN, &plan) ||
              osmos_fail(err, "the experts' plan (their units, or their order)"));
  /* A3: whole-resident builds never guess -> skip guess_router (-146 MiB VRAM); streamed builds account & build it */
  if (ok && plan.n_warm < plan.n_live && guess_b)
  {
    ok = fwd_guess_routers(f, f->w, err);
    fixed = built(f);
    ok = ok && (experts_plan(f->units, (uint32_t)f->n_layers, E, order, f->live, 0, budget, fixed, ARENA_GRAIN, &plan) ||
                osmos_fail(err, "the experts' plan (their units, or their order)"));
  }
  ok = ok && (direct_units(f, f->units) || osmos_fail(err, "out of memory (the pools' units)"));
  if (ok)
  {
    Experts ex;
    plan.huge_pages = huge_pages;
    ok = experts_create(f->ledger, f->units, (uint32_t)f->n_layers, E, order, &plan, ARENA_GRAIN, FWD_FETCH_THREADS,
                        copy_on_stream, NULL, f->ahead_limit, false, &ex, err);
    f->mem = ex.mem, f->hs = ex.slots, f->hs_stream = ex.stream;
  }
  free(order);
  if (ok)
    f->budget = fixed + host_slots_bytes(f->hs) + host_slots_bytes(f->hs_stream);
  return ok;
}

void fwd_whole_init(Forward *f)
{
  if (f->whole_checked)
    return;
  f->whole_checked = true;
  if (!membrane_whole(f->mem))
    return;
  const uint32_t L = (uint32_t)f->n_layers, E = (uint32_t)f->g->n_experts;
  const size_t n = (size_t)L * E;
  const void **tab = experts_ready_tab(f->mem, L, E, 3);
  if (!tab)
    return;
  const bool ok = fwd_alloc(&f->bufs, &f->exp_tab, n * 3 * sizeof *tab) &&
                  fwd_put((void *)f->exp_tab, tab, n * 3 * sizeof *tab) &&
                  fwd_alloc(&f->bufs, &f->picks_d, n * sizeof *f->picks_d) &&
                  (f->picks_all = calloc(n, sizeof *f->picks_all)) != NULL &&
                  (f->picks_tmp = calloc(n, sizeof *f->picks_tmp)) != NULL &&
                  hipStreamCreateWithFlags(&f->s2, hipStreamNonBlocking) == hipSuccess &&
                  hipEventCreateWithFlags(&f->e_sh_in, hipEventDisableTiming) == hipSuccess &&
                  hipEventCreateWithFlags(&f->e_sh_out, hipEventDisableTiming) == hipSuccess;
  free(tab);
  if (!ok)
  {
    if (f->e_sh_in)
      hipEventDestroy(f->e_sh_in), f->e_sh_in = NULL;
    if (f->e_sh_out)
      hipEventDestroy(f->e_sh_out), f->e_sh_out = NULL;
    if (f->s2)
      hipStreamDestroy(f->s2), f->s2 = NULL;
    free(f->picks_all), f->picks_all = NULL;
    free(f->picks_tmp), f->picks_tmp = NULL;
    return;
  }
  f->whole = true;
}

bool fwd_oa_tables(Forward *f, char *err)
{
  const Geometry *g = f->g;
  const uint32_t G = (uint32_t)g->o_groups, oin = (uint32_t)(g->n_heads * g->head_dim / G);
  if (G > FWD_MAX_GROUPS)
    return osmos_fail(err, "more wo_a groups than this build runs");
  const void **tab = calloc((size_t)f->n_layers * G, sizeof *tab);
  uint32_t xo[FWD_MAX_GROUPS], yo[FWD_MAX_GROUPS];
  for (uint32_t k = 0; k < G; k++)
    xo[k] = k * oin * MM_TILE, yo[k] = k * (uint32_t)g->o_lora;
  bool ok = tab && fwd_alloc(&f->bufs, &f->oa_tab, (uint64_t)f->n_layers * G * sizeof *tab) &&
            fwd_alloc(&f->bufs, &f->oa_xoff, G * 4) && fwd_alloc(&f->bufs, &f->oa_yoff, G * 4) &&
            fwd_put(f->oa_xoff, xo, G * 4) && fwd_put(f->oa_yoff, yo, G * 4);
  for (int l = 0; ok && l < f->n_layers; l++)
    for (uint32_t k = 0; k < G; k++)
      tab[(size_t)l * G + k] = fwd_dev(f, f->w->layer[l].out_a) + k * (fwd_bytes(f, f->w->layer[l].out_a) / G);
  ok = ok && fwd_put(f->oa_tab, tab, (uint64_t)f->n_layers * G * sizeof *tab);
  free(tab);
  return ok || osmos_fail(err, "a GPU allocation refused (the wo_a tables)");
}

bool fwd_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool fwd_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }
bool fwd_mapped(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_mapped(b, b->ledger, p, bytes); }
