/* Qwen's forward, its weights made resident (q4x_impl.h): every tensor's bytes on the device (read through a
   pinned piece) or the membrane's, the room left as it goes, the experts' pool, the KV cache pool, and PLE streaming */
#define _GNU_SOURCE /* O_DIRECT */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "osmos/gpu/upload.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/membrane.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/expert_units.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"
#include "osmos/model/qtype.h"
#include "q4x_impl.h"
#include "osmos/err.h"


#define Q4X_DISCRETE_VRAM_SLACK (256ull << 20)
#define F sizeof(float)

/* a tensor's device bytes: the model's, the external table's, the overlay's, the MTP head's or the drafter's */
const void *q4x_dev(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !t || !f->w)
    return NULL;
  const Gguf *m = f->w->model, *tab = f->w->table, *o = f->w->overlay;
  if (f->dev && m && t >= m->tensors && t < m->tensors + m->n_tensors)
    return f->dev[t - m->tensors];
  if (f->tab_dev && tab && t >= tab->tensors && t < tab->tensors + tab->n_tensors)
    return f->tab_dev[t - tab->tensors];
  if (f->ov_dev && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->ov_dev[t - o->tensors];
  const Gguf *d = f->df ? f->df->model : NULL;
  if (f->df_dev && d && t >= d->tensors && t < d->tensors + d->n_tensors)
    return f->df_dev[t - d->tensors];
  if (f->mtp && f->mtp_dev && f->mtp->model && t >= f->mtp->model->tensors &&
      t < f->mtp->model->tensors + f->mtp->model->n_tensors)
    return f->mtp_dev[t - f->mtp->model->tensors];
  return NULL;
}

uint32_t q4x_dq_type(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !t || !f->w)
    return 0u;
  const Gguf *m = f->w->model, *o = f->w->overlay;
  if (f->dq_m && m && t >= m->tensors && t < m->tensors + m->n_tensors)
    return f->dq_m[t - m->tensors];
  if (f->dq_ov && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->dq_ov[t - o->tensors];
  return 0u;
}

static bool q4x_w4_will_take(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !f->int4 || !t || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX ||
      !w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
    return false;
  const Q4xWeights *w = f->w;
  const Q4xGeometry *g = &w->geo;
  const uint64_t ch = 2u * (uint64_t)g->ssm_groups * (uint64_t)g->ssm_state + (uint64_t)g->ssm_inner;
  const uint64_t in = (uint64_t)g->ssm_inner;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const Q4xLayer *L = &w->layer[l];
    const bool qg = L->gate != L->qkv || (ch % W4A4_TILE_ROWS == 0 && in % W4A4_TILE_ROWS == 0);
    if ((qg && (t == L->qkv || t == L->gate)) || t == L->q || t == L->sh_gate || t == L->sh_up || t == L->sh_down)
      return true;
  }
  return false;
}

uint32_t q4x_dq_target(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || f->dq_mode == OSMOS_DQ_NONE || !t || t->n_dims != 2 || q4x_w4_will_take(f, t))
    return 0u;
  const Q4xWeights *w = f->w;
  const Q4xGeometry *g = &w->geo;
  if (t == w->embed || t == w->ple_table)
    return 0u;
  bool eligible = (f->is_primary && t == w->output);
  bool fused_qg_unaligned = false;
  const uint64_t ch = 2u * (uint64_t)g->ssm_groups * (uint64_t)g->ssm_state + (uint64_t)g->ssm_inner;
  const uint64_t in = (uint64_t)g->ssm_inner;
  for (int l = f->layer_lo; !eligible && l < f->layer_hi; l++)
  {
    const Q4xLayer *L = &w->layer[l];
    if (t == L->qkv || t == L->gate)
    {
      eligible = true;
      if (L->gate == L->qkv && ((ch % MM_TILE) != 0 || (in % MM_TILE) != 0))
        fused_qg_unaligned = true;
    }
    else if (t == L->k || t == L->v)
      eligible = osmos_dq_takes_sensitive(f->dq_mode);
    else if (t == L->ssm_out || t == L->q || t == L->out || t == L->sh_gate || t == L->sh_up || t == L->sh_down)
      eligible = true;
  }
  if (!eligible)
    return 0u;
  uint32_t target = osmos_dq_target_type(f->dq_mode, t->type, t->dims[1], t->dims[0]);
  if (fused_qg_unaligned && target == OSMOS_DQ_TYPE_Q5_KR)
    target = QTYPE_Q5_K; /* keep row-major when fused [qkv; gate] slices off a 16-row tile boundary */
  return target;
}

static uint32_t q4x_dq_policy_cb(const GgufTensor *t, void *arg)
{
  return q4x_dq_target((const Q4xForward *)arg, t);
}

/* the type the GPU reads a resident tensor as (dynamic quant, or QUANT_BF16R if repacked in place, else file type) */
uint32_t q4x_type(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !t)
    return t ? t->type : 0;
  const uint32_t dqt = q4x_dq_type(f, t);
  if (dqt)
    return dqt;
  if (!f->bf16_mm)
    return t->type;
  const Gguf *m = f->w->model, *o = f->w->overlay;
  if (f->bf16r_m && t >= m->tensors && t < m->tensors + m->n_tensors)
    return f->bf16r_m[t - m->tensors] ? QUANT_BF16R : t->type;
  if (f->bf16r_ov && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->bf16r_ov[t - o->tensors] ? QUANT_BF16R : t->type;
  if (f->bf16r_mtp && f->mtp && f->mtp->model != m &&
      t >= f->mtp->model->tensors && t < f->mtp->model->tensors + f->mtp->model->n_tensors)
    return f->bf16r_mtp[t - f->mtp->model->tensors] ? QUANT_BF16R : t->type;
  return t->type;
}

static bool repack_one_bf16r(Q4xForward *f, const GgufTensor *t)
{
  if (!t || t->type != QTYPE_BF16 || t->n_dims != 2 || q4x_is_w4a4(f, t) || q4x_dq_type(f, t))
    return true;
  const uint64_t cols = t->dims[0], rows = t->dims[1];
  if (!rows || rows % MM_TILE || cols < 2048 || cols > 16384 || (cols & (cols - 1)))
    return true;
  uint8_t *flag = NULL;
  const Gguf *m = f->w->model, *o = f->w->overlay;
  if (f->bf16r_m && t >= m->tensors && t < m->tensors + m->n_tensors)
    flag = &f->bf16r_m[t - m->tensors];
  else if (f->bf16r_ov && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    flag = &f->bf16r_ov[t - o->tensors];
  else if (f->bf16r_mtp && f->mtp && f->mtp->model != m &&
           t >= f->mtp->model->tensors && t < f->mtp->model->tensors + f->mtp->model->n_tensors)
    flag = &f->bf16r_mtp[t - f->mtp->model->tensors];
  if (!flag || *flag)
    return true;
  void *dev = (void *)q4x_dev(f, t);
  if (!dev || !quant_repack_bf16r(dev, (uint32_t)rows, (uint32_t)cols, dev, NULL))
    return false;
  *flag = 1;
  return true;
}

/* a fused matrix sliced at a row not a multiple of MM_TILE stays BF16 (a slice's rotation counted from its own first
   row: quant.h) - Qwen4's [beta (vh); alpha (vh)] at vh, [qkv (ch); gate (in)] at ch */
static bool repack_layer_bf16r(Q4xForward *f, const Q4xLayer *L)
{
  const Q4xGeometry *g = &f->w->geo;
  const uint64_t vh = (uint64_t)g->ssm_v_heads, ch = 2u * (uint64_t)g->ssm_groups * g->ssm_state + g->ssm_inner;
  const bool ab = L->alpha != L->beta || vh % MM_TILE == 0, qg = L->gate != L->qkv || ch % MM_TILE == 0;
  const GgufTensor *const ts[] = {
      L->hc_attn_down != L->hc_attn_inject ? L->hc_attn_down : NULL,
      L->hc_ffn_down != L->hc_ffn_inject ? L->hc_ffn_down : NULL,
      qg ? L->qkv : NULL, qg ? L->gate : NULL, ab ? L->alpha : NULL, ab ? L->beta : NULL, L->ssm_out,
      L->q, L->k, L->v, L->out, L->ix_k, L->ix_q,
      L->router, L->sh_gate, L->sh_up, L->sh_down,
      L->ple_key, L->ple_value,
  };
  for (size_t i = 0; i < sizeof ts / sizeof *ts; i++)
    if (!repack_one_bf16r(f, ts[i]))
      return false;
  return true;
}

/* repack power-of-2-wide resident BF16 mm matrices in place to QUANT_BF16R (0 extra VRAM; BF16's bits at 4,096+
   columns, its own at 2,048: quant.h): eliminates 4/8/16 KB DRAM-channel camping on dense layers while leaving lookup
   tables and mv-only tensors untouched */
bool q4x_repack_bf16r(Q4xForward *f, char *err)
{
  if (!f->bf16_mm)
    return true;
  const Q4xWeights *w = f->w;
  if (!(f->bf16r_m = calloc(w->model->n_tensors ? w->model->n_tensors : 1, 1)) ||
      (w->overlay && !(f->bf16r_ov = calloc(w->overlay->n_tensors ? w->overlay->n_tensors : 1, 1))) ||
      (f->mtp && f->mtp->model != w->model &&
       !(f->bf16r_mtp = calloc(f->mtp->model->n_tensors ? f->mtp->model->n_tensors : 1, 1))))
    return osmos_fail(err, "out of memory (bf16r table)");
  bool ok = true;
  if (f->is_primary)
    ok = (w->output == w->embed || repack_one_bf16r(f, w->output)) && repack_one_bf16r(f, w->out_hc_down);
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
    ok = repack_layer_bf16r(f, &w->layer[l]);
  if (ok && f->is_primary && f->mtp)
    ok = repack_one_bf16r(f, f->mtp->eh_proj) && repack_one_bf16r(f, f->mtp->head_down) &&
         repack_layer_bf16r(f, &f->mtp->layer);
  if (!ok || !gpu_stream_drain(NULL))
    return osmos_fail(err, "a GPU call failed (bf16r repack)");
  return true;
}

static bool q4x_mtp_head_eligible(const Q4xForward *f, uint32_t *out_ty, uint32_t *dv_out)
{
  if (!f || !f->is_primary || !f->mtp || !f->w || !f->w->output)
    return false;
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  if (!D || !V || D % QTYPE_Q4_0_VALUES != 0)
    return false;
  const uint32_t dqt = f->dq_m || f->dq_ov ? q4x_dq_type(f, f->w->output) : q4x_dq_target(f, f->w->output);
  const uint32_t ty = dqt ? dqt : f->w->output->type;
  /* Quantize wide row-major output heads (BF16/F16/Q8_0/Q6_K) to Q4_0 for 3.5x faster MTP drafting; leave already
     compact (Q4/IQ4/Q5_KR) heads in place. */
  if (ty != QTYPE_BF16 && ty != QTYPE_F16 && ty != QTYPE_Q8_0 && ty != QTYPE_Q6_K)
    return false;
  if (!quant_known(ty))
    return false;
  if (out_ty)
    *out_ty = ty;
  if (dv_out)
    *dv_out = Q4X_MTP_VOCAB < V ? Q4X_MTP_VOCAB : V;
  return true;
}

uint64_t q4x_mtp_head_bytes(const Q4xForward *f)
{
  uint32_t dv = 0;
  if (!q4x_mtp_head_eligible(f, NULL, &dv))
    return 0;
  return (uint64_t)dv * (uint64_t)((uint32_t)f->w->geo.n_embd / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
}

/* Optional quantized shortlist draft-only lm_head (Q4_0: 108 MiB @ 96K, 3.5x faster MTP head, 0-ULP lossless verify);
   must run BEFORE q4x_repack_bf16r while w->output is still row-major. */
bool q4x_build_mtp_head(Q4xForward *f, char *err)
{
  uint32_t out_ty = 0, dv = 0;
  if (!q4x_mtp_head_eligible(f, &out_ty, &dv))
    return true;
  const Q4xGeometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  const uint32_t dqt = q4x_dq_type(f, f->w->output);
  const uint64_t rb = gpu_tensor_bytes_dq(f->w->output, dqt) / (uint64_t)V;
  const uint64_t bytes = (uint64_t)dv * (uint64_t)(D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
  if (!gpu_q4_rows(f->ledger, out_ty, q4x_dev(f, f->w->output), rb, dv, D, &f->mtp_head))
    return osmos_fail(err, "GPU memory refused (the MTP head's shortlist)");
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &f->mtp_head, bytes))
    return ledger_free(f->ledger, f->mtp_head), f->mtp_head = NULL,
           osmos_fail(err, "out of memory (the MTP head's shortlist)");
  f->mtp_head_type = QTYPE_Q4_0;
  return true;
}

bool q4x_is_w4a4(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !t || !f->int4 || !f->w)
    return false;
  return gpu_tensor_flagged(f->w->model, f->w4_m, t) || gpu_tensor_flagged(f->w->overlay, f->w4_ov, t);
}

static bool repack_one_w4a4(Q4xForward *f, const GgufTensor *t, char *err)
{
  if (!t || q4x_dq_type(f, t))
    return true;
  if (f->w->overlay && t >= f->w->overlay->tensors && t < f->w->overlay->tensors + f->w->overlay->n_tensors)
    return gpu_repack_w4a4_one(f->ledger, f->w->overlay, f->ov_dev, f->w4_ov, t, &f->w4_dense_delta, NULL, err);
  return gpu_repack_w4a4_one(f->ledger, f->w->model, f->dev, f->w4_m, t, &f->w4_dense_delta, NULL, err);
}

bool q4x_repack_w4a4(Q4xForward *f, char *err)
{
  if (!f->int4)
    return true;
  const Q4xWeights *w = f->w;
  const Q4xGeometry *g = &w->geo;
  if (!(f->w4_m = calloc(w->model->n_tensors ? w->model->n_tensors : 1, 1)) ||
      (w->overlay && !(f->w4_ov = calloc(w->overlay->n_tensors ? w->overlay->n_tensors : 1, 1))))
    return osmos_fail(err, "out of memory (q4x w4a4 table)");
  const uint64_t ch = 2u * (uint64_t)g->ssm_groups * (uint64_t)g->ssm_state + (uint64_t)g->ssm_inner;
  const uint64_t in = (uint64_t)g->ssm_inner;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const Q4xLayer *L = &w->layer[l];
    const bool qg = L->gate != L->qkv || (ch % W4A4_TILE_ROWS == 0 && in % W4A4_TILE_ROWS == 0);
    /* Keep state-boundary projections (KV writers k/v, post-mixer ssm_out/out, residual hc_*, indexer ix_*,
       and Engram ple_*) in source precision; run big mixer inputs (qkv/gate/q) and FFN/MoE in W4A4 */
    const GgufTensor *const ts[] = {
        qg ? L->qkv : NULL,
        qg ? L->gate : NULL,
        L->q,
        L->sh_gate,
        L->sh_up,
        L->sh_down,
    };
    for (size_t i = 0; i < sizeof ts / sizeof *ts; i++)
      if (!repack_one_w4a4(f, ts[i], err))
        return false;
  }
  return true;
}

void q4x_seen(const Q4xForward *f, const char *step, int layer, float *dev, uint64_t n)
{
  if (f->probe && hipDeviceSynchronize() == hipSuccess)
    f->probe(step, layer, -1, dev, n, false, f->probe_arg);
}

/* the memory a build can still take (fit.h's fit_room): the GPU's free, or the system's RAM available past what a
   build leaves the system (FIT_RAM_FREE, the headroom added back) where that is less - the experts lie in host memory
   the GPU reads in place (the membrane's), which the GPU's own count does not hold, and on this machine the GPU's
   memory is the system's. so FIT_HEADROOM of it left is the GPU's headroom and the system's RAM both */
static bool mem_left(uint64_t *left)
{
  size_t free_b = 0, total = 0;
  if (hipMemGetInfo(&free_b, &total) != hipSuccess)
    return false;
  *left = fit_room((uint64_t)free_b, fit_ram_available(), FIT_RAM_FREE);
  return true;
}

/* the memory left after a build (the forward's, a sequence's) at least FIT_HEADROOM: the runtime loads a kernel's
   code at its first launch and takes the memory then (with none left, a segfault in hipLaunchKernel) - and a system
   with no RAM left kills the process. `more`: bytes about to be taken (0: the build done) - refused before they are,
   so a build that cannot fit takes none of it. false with why */
bool q4x_room_left_past(Q4xForward *f, uint64_t more, const char *after, char *err)
{
  uint64_t left = 0;
  if (f->ledger) /* the engine's: its room, --fill's RAM kept */
    left = ledger_left_settled(f->ledger) + FIT_HEADROOM;
  else if (!mem_left(&left))
    return osmos_fail(err, "a GPU call failed (the memory left)");
  if (left >= more && left - more >= FIT_HEADROOM)
    return true;
  return osmos_fail(
      err,
      "GPU memory: %.2f GiB left after %s, under the %.0f GiB its kernels need loaded as they first run (the "
      "GPU's memory, or the system's RAM past what --fill keeps): stream the n-gram table, or a smaller max_tokens "
      "or max_context",
      left >= more ? (double)(left - more) / (1ull << 30) : -(double)(more - left) / (1ull << 30), after,
      (double)FIT_HEADROOM / (1ull << 30));
}

bool q4x_room_left(Q4xForward *f, const char *after, char *err) { return q4x_room_left_past(f, 0, after, err); }

/* every tensor of g read into GPU memory through a pinned piece: *dev its table - but those `shadow` has a tensor of
   the name of (an overlay's stand-ins: their bytes never read), and `skip` (a table read from its file: stream_ngram) */
/* a tensor the experts' membrane reads (the forward's mem): a layer's exp_gate, exp_up or exp_down - not uploaded */
static bool on_membrane(const Q4xForward *f, const GgufTensor *t)
{
  for (int l = 0; f && f->exp_units && l < f->w->geo.n_layers; l++)
    if (t == f->w->layer[l].exp_gate || t == f->w->layer[l].exp_up || t == f->w->layer[l].exp_down)
      return true;
  return false;
}

static uint64_t q4x_seq_vram_bytes(const Q4xForward *f)
{
  const Q4xGeometry *g = &f->w->geo;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  uint64_t bytes = (uint64_t)kv_pages_for(f->max_ctx, KV_PAGE_TOKENS) * 4u + (f->is_primary ? Q4X_SLOTS * sb.ple : 0u);
  for (int k = 0; k < f->n_slots; k++)
  {
    const int l = q4x_slot_layer(f, k);
    if (l < f->layer_lo || l >= f->layer_hi)
      continue;
    bytes += g->recurrent[l] ? Q4X_SLOTS * (sb.ssm + sb.conv) : sb.ix_ring;
  }
  if (f->is_primary && f->mtp)
    bytes += sb.ix_ring + (uint64_t)g->hc * (uint64_t)g->n_embd * F;
  if (f->is_primary && f->df)
    bytes += 2u * (uint64_t)f->df->geo.n_layers * (uint64_t)f->df_ring *
             (uint64_t)f->df->geo.n_kv_heads * (uint64_t)f->df->geo.head_dim * F;
  return bytes;
}

static bool alloc_streamed_tables(Q4xForward *f, uint32_t E, uint64_t P, const Q4xExpertBounds *bd, uint64_t moe_cap,
                                  char *err)
{
  f->moe_cap = moe_cap;
  const bool ok = (f->h_ex || (f->h_ex = malloc(E * sizeof *f->h_ex))) && (f->h_by = malloc(P * 4)) &&
                  (f->h_row = malloc(P * 4)) && (f->h_run = malloc(4 * (size_t)E * 4)) &&
                  (f->h_est = malloc(((size_t)E + 1) * 4)) && (f->h_gidx = malloc(bd->slots * 4)) &&
                  (f->h_hidx = malloc(bd->slots * 4)) &&
                  /* (an entry's picks one at least: an int8 decode's entries the picks at most) */
                  (f->h_cnt = malloc((bd->entries > P ? bd->entries : P) * 4)) &&
                  (f->h_ent = malloc((bd->entries > P ? bd->entries : P) * sizeof *f->h_ent)) &&
                  (f->moe_build = malloc(f->moe_cap)) && q4x_pinned(f, &f->h_pin_ids, P * 4) &&
                  q4x_pinned(f, &f->moe_pin, f->moe_cap) && q4x_alloc(f, &f->moe_dev, f->moe_cap);
  if (!ok)
    osmos_fail(err, "out of memory (the experts' host tables)");
  return ok;
}

/* the experts as a membrane's units, sized to the budget (experts_plan: 0 every one, all read at once into memory the
   GPU reads in place; else what the rest of the build leaves, the warm set an expert of every layer at a time), their
   files O_DIRECT; every one resident: the device table of their addresses (q4x_expert_tiles'). on discrete GPUs with
   budget past fixed_bytes, places experts in Tier-0 VRAM first and spills overflow to Tier-1 pinned RAM / Tier-2 NVMe.
   nothing where the experts are not units (an overlay's expert tensor: uploaded with the rest) */
bool q4x_experts(Q4xForward *f, uint64_t budget, bool huge_pages, char *err)
{
  const Q4xWeights *w = f->w;
  const Gguf *m = w->model;
  const int lo = f->layer_lo, hi = f->layer_hi;
  const uint32_t E = (uint32_t)w->geo.n_experts, L = (uint32_t)(hi - lo), K = (uint32_t)w->geo.n_used;
  const size_t n_all = q4x_weights_experts(w, NULL, NULL, 0);
  if (!n_all || !L)
    return f->whole = true, true;
  if (f->int4 && !f->int4_dense)
  {
    ExpertTensors et[Q4X_MAX_LAYERS];
    for (uint32_t l = 0; l < L; l++)
      et[l] = (ExpertTensors){w->layer[lo + (int)l].exp_gate, w->layer[lo + (int)l].exp_up,
                              w->layer[lo + (int)l].exp_down, false, false};
    if (!experts_try_w4a4_tensors(m, et, L, E, K, 0, budget, f->fixed_bytes, 0, f->ledger, &f->bufs, NULL, &f->w4_ex,
                                  &f->exp_tab, NULL, &f->w4a4_experts, err))
      return false;
    if (f->w4a4_experts)
      return f->whole = true, true;
  }
  const uint64_t P = (uint64_t)f->max_tokens * K;
  Q4xExpertBounds bd;
  q4x_expert_bounds((uint32_t)P, E, &bd);
  const uint64_t moe_cap = (5 * (uint64_t)bd.entries + 2 * (uint64_t)bd.slots + P) * 4 +
                           Q4X_GROUP_TENSORS * (uint64_t)bd.entries * sizeof(void *) + 16 * MOE_STAGE_ALIGN;
  const uint64_t tab_bytes = (uint64_t)L * E * Q4X_GROUP_TENSORS * sizeof(void *);
  const uint64_t post = P * 4 + 2 * moe_cap > tab_bytes ? P * 4 + 2 * moe_cap : tab_bytes;
  if (!huge_pages && ledger_is_discrete(f->ledger) && budget > f->fixed_bytes)
  {
    ExpertTensors et[Q4X_MAX_LAYERS];
    for (uint32_t l = 0; l < L; l++)
      et[l] = (ExpertTensors){w->layer[lo + (int)l].exp_gate, w->layer[lo + (int)l].exp_up,
                              w->layer[lo + (int)l].exp_down, false, false};
    const uint32_t nl = f->lanes ? f->lanes : 1u;
    const uint64_t vres = (uint64_t)nl * (q4x_seq_vram_bytes(f) + Q4X_DISCRETE_VRAM_SLACK) + post +
                          Q4X_DISCRETE_VRAM_SLACK;
    const ExpertsSetup s = {m, et, L, E, budget, f->fixed_bytes, OSMOS_EXPERT_READERS, f->ledger, &f->bufs,
                            &f->exp_fds, &f->ex, &f->pinned_bytes, &f->whole, &f->exp_tab, &f->h_tab, &f->h_ex, NULL,
                            false, vres, false};
    if (!experts_setup_discrete(&s, err))
      return false;
    return f->whole || alloc_streamed_tables(f, E, P, &bd, moe_cap, err);
  }
  PoolUnit *all_units = calloc(n_all, sizeof *all_units);
  uint32_t *warm = experts_order(L, E, NULL, false);
  bool ok = all_units && warm && (f->exp_fds = malloc((size_t)m->n_files * sizeof *f->exp_fds));
  for (int i = 0; ok && i < m->n_files; i++)
    f->exp_fds[i] = -1;
  for (int i = 0; ok && i < m->n_files; i++)
    ok = (f->exp_fds[i] = open(m->paths[i], O_RDONLY | O_DIRECT)) >= 0;
  if (!ok)
    osmos_fail(err, "out of memory, or a model file not opened O_DIRECT (the experts' reads)");
  ok = ok && q4x_weights_experts(w, f->exp_fds, all_units, n_all) == n_all;
  PoolUnit *units = all_units ? all_units + (size_t)lo * E : NULL;
  ExpertsPlan plan;
  char merr[OSMOS_ERR] = "";
  if (ok && !experts_plan(units, L, E, warm, NULL, 0, budget, f->fixed_bytes + post, ARENA_GRAIN, &plan))
    ok = osmos_fail(err, "the experts' plan refused");
  plan.huge_pages = huge_pages;
  if (ok && !experts_create(f->ledger, units, L, E, warm, &plan, ARENA_GRAIN, OSMOS_EXPERT_READERS, experts_host_copy,
                            NULL, 0, true, &f->ex, merr))
    ok = osmos_fail(err, "%s", merr[0] ? merr : "the experts' membrane refused");
  if (ok)
    f->pinned_bytes = host_slots_bytes(f->ex.slots) + host_slots_bytes(f->ex.stream),
    f->whole = membrane_whole(f->ex.mem);
  if (ok && f->whole)
  {
    const void **tab = experts_ready_tab(f->ex.mem, L, E, Q4X_GROUP_TENSORS);
    ok = (tab && q4x_alloc(f, &f->exp_tab, tab_bytes) &&
          hipMemcpy(f->exp_tab, tab, tab_bytes, hipMemcpyHostToDevice) == hipSuccess) ||
         osmos_fail(err, "GPU memory refused (the experts' table)");
    free(tab);
  }
  else if (ok) /* streamed: a step's tables the host's (q4x_moe), staged compact via MoeStage */
    ok = alloc_streamed_tables(f, E, P, &bd, moe_cap, err);
  free(all_units), free(warm);
  return ok;
}

/* a tensor of the main model skipped at upload: shadowed by overlay or external Engram table, streamed n-gram table,
   on the experts' membrane, or an unused inline MTP layer (blk.<n_layers>.*) */
static bool unused_inline_mtp(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !f->w->geo.has_mtp || (f->mtp && f->mtp->model == f->w->model))
    return false;
  char pfx[24];
  const int n = snprintf(pfx, sizeof pfx, "blk.%d.", f->w->geo.n_layers);
  return n > 0 && strncmp(t->name, pfx, (size_t)n) == 0;
}

/* true when tensor name starts with "blk.<idx>." and writes idx into *out */
static bool parse_blk_idx(const char *name, int *out)
{
  if (!name || strncmp(name, "blk.", 4) != 0)
    return false;
  char *end = NULL;
  const long v = strtol(name + 4, &end, 10);
  if (!end || end == name + 4 || *end != '.' || v < 0 || v > 100000)
    return false;
  *out = (int)v;
  return true;
}

static bool outside_stage(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || (f->is_primary && f->layer_lo == 0 && f->layer_hi == f->w->geo.n_layers))
    return false;
  int blk = -1;
  if (parse_blk_idx(t->name, &blk))
  {
    if (blk == f->w->geo.n_layers)
      return !f->is_primary;
    return blk < f->layer_lo || blk >= f->layer_hi;
  }
  return !f->is_primary;
}

bool q4x_skip_model(const Q4xForward *f, const GgufTensor *t)
{
  if (!f)
    return false;
  if (outside_stage(f, t))
    return true;
  if (f->w->overlay && gguf_tensor(f->w->overlay, t->name))
    return true;
  if ((f->stream_ngram || f->w->table) && !strcmp(t->name, GGUF_ENGRAM_TABLE))
    return true;
  return on_membrane(f, t) || unused_inline_mtp(f, t);
}

bool q4x_skip_overlay(const Q4xForward *f, const GgufTensor *t, const GgufTensor *skip)
{
  if (t == skip)
    return true;
  return outside_stage(f, t);
}

/* a standalone MTP file's redundant copies of token_embd / output (runtime borrows the main model's) */
bool q4x_skip_mtp(const GgufTensor *t)
{
  return !strcmp(t->name, "token_embd.weight") || !strcmp(t->name, "output.weight");
}

/* a tensor not read: one the overlay stands in for, the one skipped, or one on the experts' membrane */
typedef struct UploadSkip
{
  const Q4xForward *f;
  const Gguf *shadow;
  const GgufTensor *skip;
} UploadSkip;

static bool not_uploaded(const GgufTensor *t, void *arg)
{
  const UploadSkip *u = arg;
  if (u->f)
    return q4x_skip_model(u->f, t);
  return (u->shadow && gguf_tensor(u->shadow, t->name)) || t == u->skip;
}

static bool not_uploaded_mtp(const GgufTensor *t, void *arg)
{
  (void)arg;
  return q4x_skip_mtp(t);
}

static bool not_uploaded_overlay(const GgufTensor *t, void *arg)
{
  const UploadSkip *u = arg;
  return q4x_skip_overlay(u->f, t, u->skip);
}

/* f: whose experts the membrane reads (NULL: a file of none - the external table's, the drafter's); l: ledger */
bool q4x_upload(OsmosLedger *l, Q4xForward *f, const Gguf *g, const Gguf *shadow, const GgufTensor *skip, void ***dev,
                char *err)
{
  UploadSkip u = {f, shadow, skip};
  if (f && f->dq_mode != OSMOS_DQ_NONE)
  {
    GpuDqStats st = {0};
    const bool ok = gpu_upload_table_dq(l, g, GPU_READ_PIECE, not_uploaded, &u, q4x_dq_policy_cb, f, f->dq_calib,
                                        f->s0, dev, &f->dq_m, &st, err);
    if (ok)
    {
      f->dq_stats.n_q5k += st.n_q5k;
      f->dq_stats.n_q8 += st.n_q8;
      f->dq_stats.calib_hits += st.calib_hits;
      f->dq_stats.delta_bytes += st.delta_bytes;
    }
    return ok;
  }
  return gpu_upload_table(l, g, GPU_READ_PIECE, not_uploaded, &u, dev, err);
}

bool q4x_upload_overlay(OsmosLedger *l, Q4xForward *f, const Gguf *g, const GgufTensor *skip, void ***dev, char *err)
{
  UploadSkip u = {f, NULL, skip};
  if (f && f->dq_mode != OSMOS_DQ_NONE)
  {
    GpuDqStats st = {0};
    const bool ok = gpu_upload_table_dq(l, g, GPU_READ_PIECE, not_uploaded_overlay, &u, q4x_dq_policy_cb, f,
                                        f->dq_calib, f->s0, dev, &f->dq_ov, &st, err);
    if (ok)
    {
      f->dq_stats.n_q5k += st.n_q5k;
      f->dq_stats.n_q8 += st.n_q8;
      f->dq_stats.calib_hits += st.calib_hits;
      f->dq_stats.delta_bytes += st.delta_bytes;
    }
    return ok;
  }
  return gpu_upload_table(l, g, GPU_READ_PIECE, not_uploaded_overlay, &u, dev, err);
}

bool q4x_upload_mtp(OsmosLedger *l, const Gguf *g, void ***dev, char *err)
{
  return gpu_upload_table(l, g, GPU_READ_PIECE, not_uploaded_mtp, NULL, dev, err);
}

static float f16_to_f32(uint16_t h)
{
  const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
  uint32_t u;
  if (e == 0)
  {
    if (!m)
      u = s;
    else
    {
      uint32_t exp = 127 - 14, mant = m;
      while (!(mant & 0x400u))
        mant <<= 1, exp--;
      u = s | (exp << 23) | ((mant & 0x3FFu) << 13);
    }
  }
  else if (e == 31)
    u = s | (0xFFu << 23) | (m << 13);
  else
    u = s | ((e + (127 - 15)) << 23) | (m << 13);
  float v;
  memcpy(&v, &u, sizeof v);
  return v;
}

/* Qwen4 stores ple_conv1d.weight as F16 (or BF16); widen once at load so q4x_conv_runs keeps reading F32 */
bool q4x_ple_conv(Q4xForward *f, char *err)
{
  if (!f->is_primary)
    return true;
  const GgufTensor *t = f->w->layer[f->w->geo.ple_layer].ple_conv;
  if (t->type == QTYPE_F32)
    return true;
  const uint64_t n = gguf_values(t);
  uint16_t *raw = malloc((size_t)n * sizeof *raw);
  float *wid = malloc((size_t)n * sizeof *wid);
  if (!raw || !wid)
    return free(raw), free(wid), osmos_fail(err, "out of memory (ple_conv1d)");
  bool ok = hipMemcpy(raw, q4x_dev(f, t), (size_t)n * sizeof *raw, hipMemcpyDeviceToHost) == hipSuccess;
  for (uint64_t i = 0; ok && i < n; i++)
  {
    if (t->type == QTYPE_F16)
      wid[i] = f16_to_f32(raw[i]);
    else
    {
      const uint32_t u = (uint32_t)raw[i] << 16;
      memcpy(&wid[i], &u, sizeof wid[i]);
    }
  }
  ok = ok && q4x_alloc(f, &f->ple_conv_f32, n * sizeof(float)) &&
       hipMemcpy(f->ple_conv_f32, wid, (size_t)n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
  free(raw), free(wid);
  if (ok) /* free the dead F16/BF16 device copy now that ple_conv_f32 stands in for it */
  {
    const Gguf *m = f->w->model, *o = f->w->overlay;
    void **slot = NULL;
    if (f->dev && t >= m->tensors && t < m->tensors + m->n_tensors)
      slot = &f->dev[t - m->tensors];
    else if (f->ov_dev && o && t >= o->tensors && t < o->tensors + o->n_tensors)
      slot = &f->ov_dev[t - o->tensors];
    if (slot && *slot)
      ledger_free(f->ledger, *slot), *slot = NULL;
  }
  return ok || osmos_fail(err, "GPU memory refused (ple_conv1d F32)");
}

void q4x_free_table(Q4xForward *f, const Gguf *g, void **dev) { gpu_free_table(f->ledger, g, dev, NULL); }

/* stream_ngram's: the table's file, its readers, the pinned stage of a step's rows and their offsets */
bool q4x_ple_stream(Q4xForward *f, char *err)
{
  const GgufTensor *t = f->w->ple_table;
  const Gguf *src = (f->w->table && t >= f->w->table->tensors && t < f->w->table->tensors + f->w->table->n_tensors)
                        ? f->w->table
                    : (f->w->overlay && t >= f->w->overlay->tensors &&
                       t < f->w->overlay->tensors + f->w->overlay->n_tensors)
                        ? f->w->overlay
                        : f->w->model;
  const uint64_t rows = (uint64_t)f->max_tokens * f->w->geo.ple_heads;
  const uint64_t rb = q4x_ple_row_bytes(f);
  f->ple_fd = open(src->paths[t->file], O_RDONLY);
  if (f->ple_fd < 0 || !rb || rb > UINT32_MAX ||
      !(f->ple_read = rowread_create_cached(Q4X_ROW_THREADS, (uint32_t)rb, ROWREAD_CACHE_DEFAULT)) ||
      !(f->ple_off = malloc(rows * 8)) || !q4x_pinned(f, &f->ple_stage, rows * rb) ||
      hipEventCreateWithFlags(&f->ple_copied, hipEventDisableTiming) != hipSuccess)
    return osmos_fail(err, "the n-gram table's file, its readers or their stage refused (stream_ngram)");
  return true;
}

uint32_t q4x_attn_slots(const Q4xForward *f)
{
  uint32_t n = 0;
  for (int s = 0; s < f->n_slots; s++)
  {
    const int l = q4x_slot_layer(f, s);
    if (l >= f->layer_lo && l < f->layer_hi && !f->w->geo.recurrent[l])
      n++;
  }
  return n;
}

uint64_t q4x_kv_page_bytes(const Q4xGeometry *g, bool has_mtp, uint32_t attn_slots)
{
  if (!g || !g->ix_ratio || KV_PAGE_TOKENS % (uint32_t)g->ix_ratio != 0)
    return 0;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const uint64_t kv = (uint64_t)KV_PAGE_TOKENS * sb.kv_row, ix = (uint64_t)(KV_PAGE_TOKENS / (uint32_t)g->ix_ratio) * sb.ix_block;
  return (uint64_t)(attn_slots + (has_mtp ? 1u : 0u)) * (2 * kv + ix);
}

uint64_t q4x_kv_pool_bytes(const Q4xGeometry *g, bool has_mtp, uint32_t attn_slots, uint32_t kv_tokens)
{
  return (uint64_t)kv_pages_for(kv_tokens, KV_PAGE_TOKENS) * q4x_kv_page_bytes(g, has_mtp, attn_slots);
}

bool q4x_kv_pool_make(Q4xForward *f, uint32_t kv_tokens, char *err)
{
  const Q4xGeometry *g = &f->w->geo;
  if (!g->ix_ratio || KV_PAGE_TOKENS % (uint32_t)g->ix_ratio != 0)
    return osmos_fail(err, "q4x: ix_ratio does not divide KV_PAGE_TOKENS");
  const uint32_t kv_pages = kv_pages_for(kv_tokens, KV_PAGE_TOKENS);
  if (f->is_primary && !(f->kv_pool = kv_pool_create(kv_pages, KV_PAGE_TOKENS, err)))
    return false;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const uint64_t kv_slab = (uint64_t)kv_pages * KV_PAGE_TOKENS * sb.kv_row;
  const uint64_t ix_slab = (uint64_t)kv_pages * (KV_PAGE_TOKENS / (uint32_t)g->ix_ratio) * sb.ix_block;
  for (int s = 0; s < f->n_slots; s++) /* every attention slot its slabs, under the sequences' one page table */
  {
    const int l = q4x_slot_layer(f, s);
    if (l < f->layer_lo || l >= f->layer_hi || g->recurrent[l])
      continue;
    if (!q4x_alloc(f, &f->kc_pool[s], kv_slab) || !q4x_alloc(f, &f->vc_pool[s], kv_slab) ||
        !q4x_alloc(f, &f->ixk_pool[s], ix_slab))
      return osmos_fail(err, "GPU memory refused (the KV cache pool)");
    f->kv_bytes += 2 * kv_slab + ix_slab;
  }
  if (f->is_primary && f->mtp)
  {
    if (!q4x_alloc(f, &f->mkc_pool, kv_slab) || !q4x_alloc(f, &f->mvc_pool, kv_slab) ||
        !q4x_alloc(f, &f->mixk_pool, ix_slab))
      return osmos_fail(err, "GPU memory refused (the MTP head's KV cache pool)");
    f->kv_bytes += 2 * kv_slab + ix_slab;
  }
  return true;
}
