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
#define DS4_GUESS_NORM_EPS 1e-6f
#define DS4_DISCRETE_VRAM_SLACK (512ull << 20)
#define DS4_DISCRETE_RAM_SLACK (64ull << 20)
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

static bool w4_eligible(const Weights *w, int lo, int hi, const GgufTensor *t)
{
  /* Keep state-boundary projections (MLA KV writers kv/comp_kv, post-attention out_b, comp_gate, and sparse
     indexer ix_k/ix_q_b) in source precision; run q_a/q_b and shared/routed MoE FFN in W4A4 */
  for (int l = lo; l < hi; l++)
  {
    const LayerWeights *L = &w->layer[l];
    if (t == L->q_a || t == L->q_b || t == L->sh_gate || t == L->sh_up || t == L->sh_down)
      return true;
  }
  return false;
}

static bool w4_repacks(const Forward *f, const GgufTensor *t, uint32_t *rows, uint32_t *cols)
{
  if (!f->int4 || !t || t->n_dims != 2 || !w4_eligible(f->w, f->layer_lo, f->layer_hi, t))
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

static void *vram_slot_alloc(uint64_t bytes, void *ctx)
{
  void *p = NULL;
  return ledger_malloc((OsmosLedger *)ctx, &p, bytes) == hipSuccess ? p : NULL;
}

static void vram_slot_free(void *dev, void *ctx) { ledger_free((OsmosLedger *)ctx, dev); }

Slots fwd_vram_slots(OsmosLedger *ledger) { return (Slots){vram_slot_alloc, vram_slot_free, ledger}; }

bool fwd_vram_upload(void *dev, const void *host, uint64_t bytes, void *ctx)
{
  (void)ctx;
  return !bytes || hipMemcpy(dev, host, bytes, hipMemcpyHostToDevice) == hipSuccess;
}

static bool dq_eligible(const Forward *f, const GgufTensor *t)
{
  const Weights *w = f->w;
  if (!t || t->n_dims != 2 || t == w->embed)
    return false;
  if (f->is_primary && t == w->output)
    return true;
  /* Keep MLA KV writers (kv, comp_kv, comp_gate), sparse indexer (ix_k, ix_q_b, ix_proj), Engram, HC gates,
     routers, 3-D grouped out_a, and early-layer shared experts (l < 2*n_layers/3, e.g. L0..26 on 40-layer DS4)
     in source precision; quantize q_a, q_b, out_b, late-layer shared FFN (L27..39), and lm_head. */
  const int sh_from = (w->geo.n_layers * 2) / 3;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const LayerWeights *L = &w->layer[l];
    if (t == L->q_a || t == L->q_b || t == L->out_b ||
        (l >= sh_from && (t == L->sh_gate || t == L->sh_up || t == L->sh_down)))
      return true;
  }
  return false;
}

static uint32_t dq_target_for(const Forward *f, const GgufTensor *t)
{
  uint32_t r, c;
  if (f->dq_mode == OSMOS_DQ_NONE || !dq_eligible(f, t) || w4_repacks(f, t, &r, &c))
    return 0u;
  return osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]);
}

bool fwd_dense(Forward *f, char *err)
{
  const Weights *w = f->w;
  const uint32_t E = (uint32_t)f->g->n_experts;
  const int span = f->layer_hi - f->layer_lo;
  /* Cross-stage boundary guess: non-last stages also keep next stage's first router/bias/ffn_norm (~11 MiB) so
     layer (layer_hi - 1) guesses layer_hi's cold NVMe experts ahead of the inter-GPU handoff. */
  const bool xstage_guess = !f->is_last && f->layer_hi < f->n_layers;
  const size_t n_res_max =
      (f->is_primary ? 3u : 0u) + (size_t)(span > 0 ? span : 0) * TENSORS_A_LAYER + (xstage_guess ? 3u : 0u);
  f->n_expert_units = (uint32_t)f->n_layers * E;
  PoolUnit *all = f->is_primary ? calloc((size_t)w->geo.n_layers * E, sizeof *all) : NULL;
  PoolUnit *res = calloc(n_res_max ? n_res_max : 1u, sizeof *res);
  const GgufTensor **t_res = calloc(n_res_max ? n_res_max : 1u, sizeof *t_res);
  const GgufTensor **t_dq = calloc(n_res_max ? n_res_max : 1u, sizeof *t_dq);
  uint32_t *t_dq_ty = calloc(n_res_max ? n_res_max : 1u, sizeof *t_dq_ty);
  f->tdev = calloc(weights_tensors(w), sizeof *f->tdev);
  f->ttype = calloc(weights_tensors(w), sizeof *f->ttype);
  bool ok = (!f->is_primary || all) && res && t_res && t_dq && t_dq_ty && f->tdev && f->ttype &&
            (!f->is_primary ||
             weights_experts(w, f->fds, all, (size_t)w->geo.n_layers * E) == (size_t)w->geo.n_layers * E);
  if (!ok)
  {
    free(all), free(res), free(t_res), free(t_dq), free(t_dq_ty);
    return osmos_fail(err, "out of memory, or the experts' units");
  }
  size_t n_t = 0, n_dq = 0;
  if (f->is_primary)
  {
    t_res[n_t++] = w->embed;
    const uint32_t oty = dq_target_for(f, w->output);
    if (oty)
      t_dq[n_dq] = w->output, t_dq_ty[n_dq++] = oty;
    else
      t_res[n_t++] = w->output;
    t_res[n_t++] = w->output_norm;
  }
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const LayerWeights *L = &w->layer[l];
    const GgufTensor *const *t = (const GgufTensor *const *)L;
    for (size_t i = 0; i < TENSORS_A_LAYER; i++)
      if (t[i] && t[i] != L->eg_embd && t[i] != L->exp_gate && t[i] != L->exp_up && t[i] != L->exp_down &&
          t[i] != L->eg_q && t[i] != L->eg_k && t[i] != L->eg_gate)
      {
        const uint32_t dqt = dq_target_for(f, t[i]);
        if (dqt)
          t_dq[n_dq] = t[i], t_dq_ty[n_dq++] = dqt;
        else
          t_res[n_t++] = t[i];
      }
  }
  if (xstage_guess)
  {
    const LayerWeights *Ln = &w->layer[f->layer_hi];
    if (Ln->router)
      t_res[n_t++] = Ln->router;
    if (Ln->router_bias)
      t_res[n_t++] = Ln->router_bias;
    if (Ln->ffn_norm)
      t_res[n_t++] = Ln->ffn_norm;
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
  if (ledger_is_discrete(f->ledger))
  {
    if (!(f->res = resident_create_upload(res, n_t, fwd_vram_slots(f->ledger), fwd_vram_upload, OSMOS_EXPERT_READERS, perr)))
      ok = osmos_fail(err, "%s", perr);
  }
  else if (!(f->gpu_slots = hip_slots_create(f->ledger, perr)) ||
           !(f->res = resident_create(res, n_t, hip_slots(f->gpu_slots), OSMOS_EXPERT_READERS, perr)))
    ok = osmos_fail(err, "%s", perr);
  for (size_t i = 0; ok && i < n_t; i++)
  {
    const void *dev[POOL_PARTS];
    ok = resident_dev(f->res, i, dev);
    f->tdev[weights_tensor_index(w, t_res[i])] = dev[0];
  }
  ok = ok && (repack_all(f, t_res, n_t) || osmos_fail(err, "the Q5_K matrices' repack failed"));
  if (ok && n_dq > 0)
  {
    void *pin = NULL, *stage = NULL;
    float *d_im = NULL;
    uint32_t d_im_cap = 0;
    if (ledger_host_malloc(f->ledger, &pin, GPU_READ_PIECE, 0) != hipSuccess ||
        ledger_malloc(f->ledger, &stage, GPU_READ_PIECE) != hipSuccess)
      ok = gpu_fail_alloc(f->ledger, err, "ds4: GPU memory refused (dynamic quant staging)");
    for (size_t i = 0; ok && i < n_dq; i++)
    {
      const GgufTensor *t = t_dq[i];
      const uint32_t target = t_dq_ty[i];
      const bool uses_im = target == OSMOS_DQ_TYPE_Q5_KR || target == QTYPE_Q5_K;
      const float *im = (uses_im && f->dq_calib && t->dims[0] <= UINT32_MAX)
                            ? osmos_calib_lookup(f->dq_calib, t->name, (uint32_t)t->dims[0])
                            : NULL;
      void *dev = NULL;
      const char *why = gpu_read_tensor_dq_fd(f->ledger, f->fds[t->file], t, target, im, &d_im, &d_im_cap, pin, stage,
                                              GPU_READ_PIECE, NULL, &dev);
      if (why)
      {
        if (dev)
          (void)ledger_free(f->ledger, dev);
        ok = osmos_fail(err, "%s: dynamic quantization failed (%s)", t->name, why);
        break;
      }
      const uint64_t dst_b = osmos_dq_bytes(target, t->dims[1], t->dims[0]);
      const size_t tidx = weights_tensor_index(w, t);
      f->tdev[tidx] = (const uint8_t *)dev;
      if (!gpu_bufs_adopt(&f->bufs, f->ledger, (void *)&f->tdev[tidx], dst_b))
      {
        f->tdev[tidx] = NULL;
        (void)ledger_free(f->ledger, dev);
        ok = osmos_fail(err, "out of memory (dynamic quant buffer table)");
        break;
      }
      f->ttype[tidx] = target;
      if (uses_im)
        f->dq_stats.n_q5k++;
      else if (target == QTYPE_Q8_0)
        f->dq_stats.n_q8++;
      if (im)
        f->dq_stats.calib_hits++;
      f->dq_stats.delta_bytes += (int64_t)dst_b - (int64_t)t->bytes;
    }
    (void)hipStreamSynchronize(NULL);
    if (d_im)
      (void)ledger_free(f->ledger, d_im);
    if (stage)
      (void)ledger_free(f->ledger, stage);
    if (pin)
      ledger_host_free(f->ledger, pin);
  }
  f->dq_calib = NULL;
  free(res), free(t_res), free(t_dq), free(t_dq_ty);
  if (f->is_primary)
    f->units = all;
  return ok;
}

static uint64_t built(const Forward *f)
{
  return f->bufs.bytes + resident_bytes(f->res) + f->w4_ex.bytes + fwd_drafter_bytes(f->drafter) +
         recur_device_bytes(f->recur) + rowread_cache_bytes(f->eg_read);
}

static uint64_t built_all(const Forward *f)
{
  uint64_t tot = 0;
  for (uint32_t d = 0; d < (f->n_stages ? f->n_stages : 1u); d++)
    if (f->stages[d])
      tot += built(f->stages[d]);
  return tot;
}

uint64_t fwd_guess_router_bytes(const Forward *f)
{
  if (f->no_guess)
    return 0;
  uint64_t total = 0;
  const int l0 = f->layer_lo > 0 ? f->layer_lo + 1 : 1;
  const int l_hi = (!f->is_last && f->layer_hi < f->n_layers) ? f->layer_hi + 1 : f->layer_hi;
  for (int l = l0; l < l_hi; l++)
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
  const int l0 = f->layer_lo > 0 ? f->layer_lo + 1 : 1;
  const int l_hi = (!f->is_last && f->layer_hi < f->n_layers) ? f->layer_hi + 1 : f->layer_hi;
  for (int l = l0; !f->no_guess && l < l_hi; l++)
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
  for (int l = l0; ok && l < l_hi; l++)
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
      const float v = fabsf(na[c]) > DS4_GUESS_NORM_EPS ? x[i] * (nb[c] / na[c]) : x[i];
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
  const uint32_t ns = f->n_stages ? f->n_stages : 1u;
  uint32_t *order = experts_order((uint32_t)f->n_layers, E, picks, true);
  ExpertsPlan plan = {0};
  const bool auto_fit = budget == FIT_BUDGET_NOW;
  uint64_t fixed = built_all(f);
  if (auto_fit && ns == 1u)
    budget = experts_fit_now(f->ledger, fixed);
  bool ok = (order || osmos_fail(err, "out of memory (the experts' order)")) &&
            (!keep || fwd_keep(f, keep, picks, err));
  if (ok && ns > 1u)
    for (uint32_t d = 1; d < ns; d++)
      f->stages[d]->keep = f->keep, f->stages[d]->live = f->live;
  if (ok && f->int4 && !f->int4_dense && (f->cpu || huge_pages || ns > 1u))
    return free(order), osmos_fail(err, "--int4: the routed experts as W4H32 take neither the CPU lane, multi-GPU, "
                                        "nor the NPU's huge pages; --int4-dense keeps the routed experts in source "
                                        "precision");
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
  const size_t n_u = (size_t)f->n_layers * E;
  bool *live_mem = NULL;
  uint32_t *order_mem = NULL;
  bool discrete_tier0 = false;
  uint64_t total_vram_ex = 0;
  size_t total_vram_units = 0;
  uint64_t guess_b_all = 0;
  for (uint32_t d = 0; d < ns; d++)
    guess_b_all += fwd_guess_router_bytes(f->stages[d]);

  if (ok && ledger_is_discrete(f->ledger) && !huge_pages && (auto_fit || budget > fixed))
  {
    const uint64_t exp_budget = auto_fit ? UINT64_MAX : (budget - fixed);
    uint64_t vres[OSMOS_MAX_GPUS] = {0}, vavail[OSMOS_MAX_GPUS] = {0}, sum_vavail = 0;
    for (uint32_t d = 0; ok && d < ns; d++)
    {
      Forward *st = f->stages[d];
      if (ns > 1u && hipSetDevice(st->device_id) != hipSuccess)
      {
        ok = osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
        break;
      }
      /* Reserve VRAM for guess routers, double-buffered expert staging slabs, and multi-lane Seq window rings
         (scaled with this stage's layer count: 20L -> 512 MiB on 2xGPU, 40L -> 960 MiB on 1xGPU for S=4). */
      const uint64_t stage_layers = st->layer_hi > st->layer_lo ? (uint64_t)(st->layer_hi - st->layer_lo) : 1ull;
      const uint64_t seq_res = stage_layers * (24ull << 20);
      vres[d] = fwd_guess_router_bytes(st) + 2ull * DS4_STAGE_SLAB_MAX +
                (seq_res > DS4_DISCRETE_VRAM_SLACK ? seq_res : DS4_DISCRETE_VRAM_SLACK);
      const uint64_t vl = ledger_vram_left_settled(st->ledger);
      vavail[d] = vl > vres[d] ? vl - vres[d] : 0;
      sum_vavail += vavail[d];
    }
    bool *in_vram = calloc(n_u, sizeof *in_vram);
    bool *stage_live = ns > 1u ? calloc(n_u, sizeof *stage_live) : NULL;
    bool *stage_in_vram = ns > 1u ? calloc(n_u, sizeof *stage_in_vram) : NULL;
    ok = ok && ((in_vram && (ns == 1u || (stage_live && stage_in_vram))) ||
                osmos_fail(err, "out of memory (ds4 VRAM tier0)"));
    for (uint32_t d = 0; ok && d < ns; d++)
    {
      Forward *st = f->stages[d];
      if (ns > 1u && hipSetDevice(st->device_id) != hipSuccess)
      {
        ok = osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
        break;
      }
      const uint64_t vcap =
          (auto_fit || exp_budget >= sum_vavail)
              ? vavail[d]
              : (sum_vavail ? (uint64_t)((__uint128_t)exp_budget * vavail[d] / sum_vavail) : 0u);
      if (!vcap)
        continue;
      st->vram_tab = calloc(n_u * 3u, sizeof *st->vram_tab);
      if (!st->vram_tab)
      {
        ok = osmos_fail(err, "out of memory (ds4 VRAM tier0 table)");
        break;
      }
      const bool *slive = f->live;
      bool *sinv = in_vram;
      if (ns > 1u)
      {
        memset(stage_live, 0, n_u * sizeof *stage_live);
        for (int l = st->layer_lo; l < st->layer_hi; l++)
          for (uint32_t e = 0; e < E; e++)
          {
            const uint32_t u = (uint32_t)l * E + e;
            if (!f->live || f->live[u])
              stage_live[u] = true;
          }
        slive = stage_live;
        sinv = stage_in_vram;
      }
      ok = dev_experts_load_tier0(st->ledger, f->units, (uint32_t)f->n_layers, E, order, slive, vcap, vres[d],
                                  &st->dev_ex, st->vram_tab, sinv, err);
      if (ok && st->dev_ex.n_units > 0)
      {
        total_vram_ex += st->dev_ex.bytes;
        total_vram_units += st->dev_ex.n_units;
        if (ns > 1u)
          for (size_t u = 0; u < n_u; u++)
            if (stage_in_vram[u])
              in_vram[u] = true;
      }
      else if (ok)
      {
        free((void *)st->vram_tab), st->vram_tab = NULL;
      }
    }
    if (ns > 1u)
      (void)hipSetDevice(f->device_id);
    free(stage_live), free(stage_in_vram);

    if (ok && total_vram_units > 0)
    {
      discrete_tier0 = true;
      live_mem = calloc(n_u, sizeof *live_mem);
      order_mem = malloc(n_u * sizeof *order_mem);
      ok = (live_mem && order_mem) || osmos_fail(err, "out of memory (ds4 tier1 plan)");
      if (ok)
      {
        size_t k = 0;
        for (size_t i = 0; i < n_u; i++)
          if ((!f->live || f->live[order[i]]) && !in_vram[order[i]])
            live_mem[order[i]] = true, order_mem[k++] = order[i];
        const size_t n_live_mem = k;
        for (size_t i = 0; i < n_u; i++)
          if (!live_mem[order[i]])
            order_mem[k++] = order[i];
        if (n_live_mem == 0)
        {
          free(in_vram), free(live_mem), free(order_mem), free(order);
          f->budget = fixed + total_vram_ex;
          for (uint32_t d = 0; ok && d < ns; d++)
          {
            if (ns > 1u && hipSetDevice(f->stages[d]->device_id) != hipSuccess)
              ok = osmos_fail(err, "ds4: hipSetDevice(%d) failed", f->stages[d]->device_id);
            else
              ok = fwd_whole_init(f->stages[d], err);
          }
          if (ns > 1u)
            (void)hipSetDevice(f->device_id);
          return ok;
        }
      }
    }
    free(in_vram);
  }
  const uint32_t *plan_order = discrete_tier0 ? order_mem : order;
  const bool *plan_live = discrete_tier0 ? live_mem : f->live;
  uint64_t plan_budget = budget, plan_fixed = fixed;
  if (ok && ledger_is_discrete(f->ledger))
  {
    const uint64_t rl = ledger_ram_left_settled(f->ledger);
    const uint64_t r_cap = rl > DS4_DISCRETE_RAM_SLACK ? rl - DS4_DISCRETE_RAM_SLACK : 1;
    if (auto_fit)
      plan_budget = r_cap;
    else
    {
      const uint64_t exp_b = budget > fixed ? budget - fixed : 1;
      const uint64_t rem_b = exp_b > total_vram_ex ? exp_b - total_vram_ex : 1;
      plan_budget = rem_b < r_cap ? rem_b : r_cap;
    }
    plan_fixed = 0;
  }
  ok = ok && (experts_plan(f->units, (uint32_t)f->n_layers, E, plan_order, plan_live, 0, plan_budget, plan_fixed,
                           ARENA_GRAIN, &plan) ||
              osmos_fail(err, "the experts' plan (their units, or their order)"));
  /* A3: whole-resident builds never guess -> skip guess_router (-146 MiB VRAM); streamed builds account & build it */
  if (ok && plan.n_warm < plan.n_live && guess_b_all)
  {
    for (uint32_t d = 0; ok && d < ns; d++)
    {
      Forward *st = f->stages[d];
      if (ns > 1u && hipSetDevice(st->device_id) != hipSuccess)
        ok = osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
      else
        ok = fwd_guess_routers(st, f->w, err);
    }
    if (ns > 1u)
      (void)hipSetDevice(f->device_id);
    fixed = built_all(f);
    if (!ledger_is_discrete(f->ledger))
    {
      plan_fixed = fixed;
      ok = ok && (experts_plan(f->units, (uint32_t)f->n_layers, E, plan_order, plan_live, 0, plan_budget, plan_fixed,
                               ARENA_GRAIN, &plan) ||
                  osmos_fail(err, "the experts' plan (their units, or their order)"));
    }
  }
  ok = ok && (direct_units(f, f->units) || osmos_fail(err, "out of memory (the pools' units)"));
  /* On discrete GPUs, allocate small host-pinned lookahead + staging ring descriptors BEFORE experts_create() runs
     hipHostRegister() over tens of GiB (whose ~24.5 MiB/GiB kernel scatter-gather metadata otherwise drops settled
     MemAvailable to 0) so we reclaim 100% of host RAM for Tier-1 experts with zero NVMe eviction penalty. */
  if (ok && ledger_is_discrete(f->ledger))
  {
    const bool streamed = plan.n_warm < plan.n_live;
    const uint32_t max_ent = E + (f->max_tokens * (uint32_t)f->g->n_used) / MM_MAX_TOKENS + 1u;
    for (uint32_t d = 0; ok && d < ns; d++)
    {
      Forward *st = f->stages[d];
      if (ns > 1u && hipSetDevice(st->device_id) != hipSuccess)
      {
        ok = osmos_fail(err, "ds4: hipSetDevice(%d) failed", st->device_id);
        break;
      }
      fwd_lookahead_make(st, streamed);
      ok = ds4_stage_ring_create(&st->stage_ring, st->ledger, f->units, (uint32_t)st->layer_lo, (uint32_t)st->layer_hi,
                                 E, max_ent, err);
    }
    if (ns > 1u)
      (void)hipSetDevice(f->device_id);
  }
  if (ok)
  {
    Experts ex;
    plan.huge_pages = huge_pages;
    const membrane_copy_fn copy_fn = ledger_is_discrete(f->ledger) ? experts_host_copy : copy_on_stream;
    ok = experts_create(f->ledger, f->units, (uint32_t)f->n_layers, E, plan_order, &plan, ARENA_GRAIN,
                        OSMOS_EXPERT_READERS, copy_fn, NULL, f->ahead_limit, false, &ex, err);
    f->mem = ex.mem, f->hs = ex.slots, f->hs_stream = ex.stream;
    if (ok && ns > 1u)
      for (uint32_t d = 1; d < ns; d++)
        f->stages[d]->mem = f->mem;
  }
  free(live_mem), free(order_mem), free(order);
  if (ok)
    f->budget = fixed + total_vram_ex + host_slots_bytes(f->hs) + host_slots_bytes(f->hs_stream);
  return ok;
}

bool fwd_whole_init(Forward *f, char *err)
{
  if (f->whole_checked)
    return true;
  f->whole_checked = true;
  if (f->mem && !membrane_whole(f->mem))
    return true;
  /* Discrete GPUs with Tier-1 pinned-RAM experts behind f->mem must stay on the wave-staged Ds4StageRing / hybrid
     CPU+GPU path (~56 GB/s PCIe DMA + AVX-512) rather than GPU-routed zero-copy PCIe GEMMs (~6.7 GB/s). */
  if (ledger_is_discrete(f->ledger) && f->mem && f->stage_ring.slab_bytes > 0)
    return true;
  const uint32_t L = (uint32_t)f->n_layers, E = (uint32_t)f->g->n_experts;
  const size_t n = (size_t)L * E;
  const void **tab = NULL;
  if (f->vram_tab || !f->is_primary || !f->is_last)
  {
    tab = calloc(n * 3u, sizeof *tab);
    if (!tab)
      return osmos_fail(err, "out of memory (whole-resident expert table)");
    for (int l = f->layer_lo; l < f->layer_hi; l++)
      for (uint32_t e = 0; e < E; e++)
      {
        const uint32_t u = (uint32_t)l * E + e;
        const size_t base = (size_t)l * 3u * E + e;
        const void *ex[POOL_PARTS] = {NULL, NULL, NULL};
        if (fwd_vram_ready(f, u, ex) || (f->mem && membrane_ready(f->mem, u, ex)))
          tab[base] = ex[0], tab[base + E] = ex[1], tab[base + 2u * E] = ex[2];
      }
  }
  else
  {
    tab = experts_ready_tab(f->mem, L, E, 3);
    if (!tab)
      return osmos_fail(err, "out of memory (whole-resident expert table)");
  }
  const bool ok = fwd_alloc(&f->bufs, &f->exp_tab, n * 3 * sizeof *tab) &&
                  fwd_put((void *)f->exp_tab, tab, n * 3 * sizeof *tab) &&
                  fwd_alloc(&f->bufs, &f->picks_d, n * sizeof *f->picks_d) &&
                  (!f->is_primary || (f->picks_all = calloc(n, sizeof *f->picks_all)) != NULL) &&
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
    return gpu_fail_alloc(f->ledger, err, "GPU/host allocation refused (whole-resident experts)");
  }
  f->whole = true;
  return true;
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
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
    for (uint32_t k = 0; k < G; k++)
      tab[(size_t)l * G + k] = fwd_dev(f, f->w->layer[l].out_a) + k * (fwd_bytes(f, f->w->layer[l].out_a) / G);
  ok = ok && fwd_put(f->oa_tab, tab, (uint64_t)f->n_layers * G * sizeof *tab);
  free(tab);
  return ok || osmos_fail(err, "a GPU allocation refused (the wo_a tables)");
}

bool fwd_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool fwd_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }
bool fwd_mapped(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_mapped(b, b->ledger, p, bytes); }
