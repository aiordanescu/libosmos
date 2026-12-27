/* DFly2 / DFly2.1 loader and scratch borrowing (hy4_draft_impl.h) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "hy4_draft_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
#include "osmos/model/safetensors.h"
#include "osmos/model/tensor.h"
#include "osmos/run/gpu.h"

#define DFLY_PREFIX "model.dfly_layers."

static const GgufTensor *need(const Gguf *g, const char *name, uint64_t d0, uint64_t d1, char *err)
{
  char full[160];
  snprintf(full, sizeof full, DFLY_PREFIX "%s", name);
  const GgufTensor *t = gguf_tensor(g, full);
  if (!t || t->type != QTYPE_BF16 || t->dims[0] != d0 || (d1 ? t->n_dims != 2 || t->dims[1] != d1 : t->n_dims != 1))
  {
    char why[OSMOS_ERR];
    snprintf(why, sizeof why, "DFly2: %s missing, not BF16 or of another shape", full);
    return osmos_fail(err, "%s", why), NULL;
  }
  return t;
}

static bool up_f32(GpuBufs *b, const float *x, uint64_t n, float **dev)
{
  return x && hy4_alloc(b, dev, n * F) && hipMemcpy(*dev, x, n * F, hipMemcpyHostToDevice) == hipSuccess;
}

static bool small(GpuBufs *b, const Gguf *g, const GgufTensor *t, float **dev)
{
  float *x = t ? tensor_f32(g, t, &(uint64_t){0}) : NULL;
  const bool ok = up_f32(b, x, t ? t->bytes / 2 : 0, dev);
  free(x);
  return ok;
}

static bool small_finite(GpuBufs *b, const Gguf *g, const GgufTensor *t, float **dev)
{
  float *x = t ? tensor_f32(g, t, &(uint64_t){0}) : NULL;
  const uint64_t n = t ? t->bytes / 2 : 0;
  bool fin = x != NULL;
  for (uint64_t i = 0; fin && i < n; i++)
    if (!isfinite(x[i]))
      fin = false;
  const bool ok = fin && up_f32(b, x, n, dev);
  free(x);
  return ok;
}

/* kv_b [heads x (nope + v_dim)] x latent split into target's absorbed k_b ([latent][nope]) and v_b ([v_dim][latent]) */
static bool split_kvb(GpuBufs *b, const Gguf *g, const GgufTensor *t, uint32_t H, uint32_t nope, uint32_t vd,
                      uint32_t lat, void **k_b, void **v_b)
{
  float *kv = tensor_f32(g, t, &(uint64_t){0});
  const uint64_t k_elems = (uint64_t)H * lat * nope, v_elems = (uint64_t)H * vd * lat;
  float *fk = malloc(k_elems * F), *fv = malloc(v_elems * F);
  bool ok = kv && fk && fv;
  for (uint32_t h = 0; ok && h < H; h++)
  {
    const float *base = kv + (uint64_t)h * (nope + vd) * lat;
    for (uint32_t j = 0; j < lat; j++)
      for (uint32_t i = 0; i < nope; i++)
        fk[((uint64_t)h * lat + j) * nope + i] = base[(uint64_t)i * lat + j];
    memcpy(fv + (uint64_t)h * vd * lat, base + (uint64_t)nope * lat, (uint64_t)vd * lat * F);
  }
  ok = ok && gpu_q8_up(b, fk, (uint64_t)H * lat, nope, k_b) && gpu_q8_up(b, fv, (uint64_t)H * vd, lat, v_b);
  free(kv), free(fk), free(fv);
  return ok;
}

/* a matrix of the file to the GPU: as BF16, or q8 its Q8_0 */
static bool matrix(struct Hy4Dfly *d, const GgufTensor *t, void *pin, const void **dev)
{
  void **slot = &d->dev[t - d->st->tensors];
  if (!*slot)
  {
    if (d->q8)
    {
      float *x = tensor_f32(d->st, t, &(uint64_t){0});
      const bool ok = gpu_q8_up(&d->bufs, x, t->dims[1], (uint32_t)t->dims[0], slot);
      free(x);
      if (!ok)
        return false;
    }
    else if (gpu_read_tensor(d->bufs.ledger, d->st, t, pin, GPU_READ_PIECE, slot) ||
             !gpu_bufs_adopt(&d->bufs, d->bufs.ledger, slot, t->bytes))
    {
      if (*slot)
        ledger_free(d->bufs.ledger, *slot);
      return *slot = NULL, false;
    }
  }
  *dev = *slot;
  return true;
}

uint64_t hy4_dfly_bytes(const Hy4Forward *f)
{
  const Hy4Forward *df = hy4_dfly_stage(f);
  return df && df->dfly ? df->dfly->bufs.bytes : 0;
}
uint32_t hy4_dfly_max_drafts(const Hy4Forward *f)
{
  const Hy4Forward *df = hy4_dfly_stage(f);
  return df && df->dfly ? df->dfly->max_drafts : 0u;
}
bool hy4_dfly_has_conf(const Hy4Forward *f)
{
  const Hy4Forward *df = hy4_dfly_stage(f);
  return df && df->dfly && df->dfly->conf_w != NULL;
}

void hy4_dfly_free(Hy4Forward *f)
{
  struct Hy4Dfly *d = f ? f->dfly : NULL;
  if (!d)
    return;
  if (f->st)
    (void)gpu_stream_drain(f->st);
  gpu_event_destroy(d->ev);
  gpu_bufs_free(&d->bufs);
  free(d->dev);
  gguf_destroy(d->st);
  free(d);
  f->dfly = NULL;
  for (int l = 0; l < HY4_MAX_LAYERS; l++)
    f->dfly_slot[l] = -1;
}

static bool fail_dfly(Hy4Forward *f, char *err, const char *fallback)
{
  return gpu_fail_alloc(f->ledger, err, fallback);
}

bool hy4_dfly_load(Hy4Forward *f, const char *path, bool q8, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !path)
    return osmos_fail(err, "no forward or drafter path");
  if (f->dfly)
    return osmos_fail(err, "DFly2: already loaded");
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, ql = (uint32_t)g->q_lora, lat = (uint32_t)g->kv_lora;
  const uint32_t nope = (uint32_t)g->nope_dim, rd = (uint32_t)g->rope_dim, vd = (uint32_t)g->v_dim;
  const int l_lo = f->layer_hi > f->layer_lo ? f->layer_lo : 0;
  const int l_hi = f->layer_hi > f->layer_lo ? f->layer_hi : g->n_layers;
  for (int i = 0; i < HY4_DFLY_LAYERS; i++)
    if (HY4_DFLY_TARGETS[i] >= g->n_layers || HY4_DFLY_TARGETS[i] < l_lo || HY4_DFLY_TARGETS[i] >= l_hi ||
        g->sliding[HY4_DFLY_TARGETS[i]] || g->n_heads[HY4_DFLY_TARGETS[i]] != g->n_heads[HY4_DFLY_TARGETS[0]])
      return osmos_fail(err, "DFly2: a target layer not one of this stage's sparse layers (each the same heads)");
  if (HY4_DFLY_MASK_TOKEN >= g->n_vocab)
    return osmos_fail(err, "DFly2: its mask token past this model's vocabulary");

  const uint32_t H = (uint32_t)g->n_heads[HY4_DFLY_TARGETS[0]];
  struct Hy4Dfly *d = calloc(1, sizeof *d);
  if (!d)
    return osmos_fail(err, "out of memory");
  f->dfly = d, d->bufs.ledger = f->ledger;
  d->q8 = q8, d->wtype = q8 ? QTYPE_Q8_0 : QTYPE_BF16;
  if (!(d->st = st_create(path, err)))
    return hy4_dfly_free(f), false;

  /* Auto-detect DFly2 (Hy4-flash: hidden_correction, slot0, 5 drafts) vs DFly2.1 (Hy4.1-flash: logit_correction,
     fuse012, sample_from_anchor, up to 7 drafts, confidence_head) from the safetensors manifest */
  const GgufTensor *hcg = gguf_tensor(d->st, DFLY_PREFIX "hidden_correction.gate_proj.weight");
  const GgufTensor *lcg = gguf_tensor(d->st, DFLY_PREFIX "logit_correction.gate_proj.weight");
  if (hcg && lcg)
    return hy4_dfly_free(f), osmos_fail(err, "DFly2: both hidden_correction and logit_correction present");
  if (!hcg && !lcg)
    return hy4_dfly_free(f), osmos_fail(err, "DFly2: missing hidden_correction or logit_correction");
  d->lc = lcg != NULL;
  d->sample_from_anchor = d->lc;
  const GgufTensor *eg1_raw = gguf_tensor(d->st, DFLY_PREFIX "mtp_fusion.gate1");
  const GgufTensor *eg2_raw = gguf_tensor(d->st, DFLY_PREFIX "mtp_fusion.gate2");
  if ((eg1_raw != NULL) != (eg2_raw != NULL))
    return hy4_dfly_free(f), osmos_fail(err, "DFly2: incomplete fuse012 gates (gate1/gate2)");
  d->fuse012 = eg1_raw != NULL;
  d->ehtype = d->fuse012 ? d->wtype : (q8 ? QTYPE_Q8_0 : QTYPE_F32);

  const GgufTensor *ss_raw = d->lc ? gguf_tensor(d->st, DFLY_PREFIX "logit_correction.slot_scale") : NULL;
  if (d->lc)
  {
    if (ss_raw)
    {
      if (ss_raw->type != QTYPE_BF16 || ss_raw->n_dims != 1 || !ss_raw->dims[0] ||
          ss_raw->dims[0] > HY4_DFLY_MAX_DRAFTS)
        return hy4_dfly_free(f), osmos_fail(err, "DFly2: invalid logit_correction.slot_scale");
      d->max_drafts = (uint32_t)ss_raw->dims[0];
    }
    else
      d->max_drafts = HY4_DFLY_MAX_DRAFTS;
    d->max_rows = d->sample_from_anchor ? d->max_drafts : d->max_drafts + 1;
    if ((uint64_t)d->max_rows * (uint64_t)g->n_vocab > UINT32_MAX)
      return hy4_dfly_free(f), osmos_fail(err, "DFly2: logit_correction stride overflows uint32");
  }
  else
  {
    d->max_drafts = HY4_DFLY_DRAFTS;
    d->max_rows = HY4_DFLY_DRAFTS + 1;
  }
  if (d->max_rows > HY4_DFLY_MAX_ROWS)
    return hy4_dfly_free(f), osmos_fail(err, "DFly2: draft block rows past HY4_DFLY_MAX_ROWS");
  if (f->chunk_tokens < d->max_rows)
    return hy4_dfly_free(f), osmos_fail(err, "DFly2: a forward's step smaller than a draft block");
  const uint64_t top = (uint64_t)(g->ix_topk / g->ix_pool);
  const uint64_t cap64 = top + (d->max_rows + (uint64_t)g->ix_pool - 1) / (uint64_t)g->ix_pool + 1;
  if (cap64 * (uint64_t)g->ix_pool > HY4_MLA_MAX_KEYS || cap64 > UINT32_MAX)
    return hy4_dfly_free(f), osmos_fail(err, "DFly2: selection cap past HY4_MLA_MAX_KEYS");
  d->cap = (uint32_t)cap64;

  void *pin = NULL;
  if (!(d->dev = calloc(d->st->n_tensors, sizeof *d->dev)) ||
      ledger_host_malloc(f->ledger, &pin, GPU_READ_PIECE, 0) != hipSuccess)
    return hy4_dfly_free(f), fail_dfly(f, err, "out of memory (DFly2's table or a pinned piece)");
  bool ok = true;
  {
    const GgufTensor *gp = gguf_tensor(d->st, DFLY_PREFIX "0.mlp.gate_proj.weight");
    const uint64_t ff64 = gp && gp->n_dims == 2 ? gp->dims[1] : 0;
    const uint64_t align = q8 ? 32u : 8u;
    d->ff = ff64 && ff64 <= INT32_MAX && ff64 % align == 0 ? (uint32_t)ff64 : 0;
    ok = d->ff || osmos_fail(err, "DFly2: invalid or missing layer 0 FFN gate");
  }
  for (int i = 0; ok && i < HY4_DFLY_LAYERS; i++)
  {
    Hy4DflyLayer *L = &d->layer[i];
    char n[96];
#define T(name, d0, d1) (snprintf(n, sizeof n, "%d." name, i), need(d->st, n, (d0), (d1), err))
    const GgufTensor *q_a = T("self_attn.q_a_proj.weight", D, ql),
                     *q_b = T("self_attn.q_b_proj.weight", ql, H * (nope + rd));
    const GgufTensor *kv_a = T("self_attn.kv_a_proj_with_mqa.weight", D, lat + rd);
    const GgufTensor *kv_b = T("self_attn.kv_b_proj.weight", lat, H * (nope + vd));
    const GgufTensor *gate = T("self_attn.linear_gate.weight", D, H * vd), *o = T("self_attn.o_proj.weight", H * vd, D);
    const GgufTensor *fg = T("mlp.gate_proj.weight", D, d->ff), *fu = T("mlp.up_proj.weight", D, d->ff);
    const GgufTensor *fd = T("mlp.down_proj.weight", d->ff, D);
    const GgufTensor *inn = T("input_layernorm.weight", D, 0), *qan = T("self_attn.q_a_layernorm.weight", ql, 0);
    const GgufTensor *kvn = T("self_attn.kv_a_layernorm.weight", lat, 0);
    const GgufTensor *ppn = T("self_attn.post_proj_norm.weight", D, 0),
                     *fn = T("post_attention_layernorm.weight", D, 0);
    const GgufTensor *sk = T("self_attn.learnable_sink_param", H, 0);
#undef T
    ok = q_a && q_b && kv_a && kv_b && gate && o && fg && fu && fd && inn && qan && kvn && ppn && fn && sk;
    ok = ok && ((matrix(d, q_a, pin, &L->q_a) && matrix(d, q_b, pin, &L->q_b) && matrix(d, kv_a, pin, &L->kv_a) &&
                 matrix(d, gate, pin, &L->gate) && matrix(d, o, pin, &L->o) && matrix(d, fg, pin, &L->ffn_gate) &&
                 matrix(d, fu, pin, &L->ffn_up) && matrix(d, fd, pin, &L->ffn_down) &&
                 small(&d->bufs, d->st, inn, &L->in_norm) && small(&d->bufs, d->st, qan, &L->q_a_norm) &&
                 small(&d->bufs, d->st, kvn, &L->kv_a_norm) && small(&d->bufs, d->st, ppn, &L->post_proj_norm) &&
                 small(&d->bufs, d->st, fn, &L->ffn_norm) && small(&d->bufs, d->st, sk, &L->sinks) &&
                 split_kvb(&d->bufs, d->st, kv_b, H, nope, vd, lat, &L->k_b, &L->v_b)) ||
                fail_dfly(f, err, "DFly2: a layer's tensors not read into GPU memory"));
  }
  const GgufTensor *eh = ok ? need(d->st, "mtp_fusion.eh_proj.weight", 2 * D, D, err) : NULL;
  const GgufTensor *eg = ok ? need(d->st, "mtp_fusion.gate", D, 0, err) : NULL;
  const GgufTensor *eg1 = ok && d->fuse012 ? need(d->st, "mtp_fusion.gate1", D, 0, err) : NULL;
  const GgufTensor *eg2 = ok && d->fuse012 ? need(d->st, "mtp_fusion.gate2", D, 0, err) : NULL;
  const GgufTensor *en = ok ? need(d->st, "mtp_fusion.enorm.weight", D, 0, err) : NULL;
  const GgufTensor *hn = ok ? need(d->st, "mtp_fusion.hnorm.weight", D, 0, err) : NULL;
  const GgufTensor *fnm = ok ? need(d->st, "final_norm.weight", D, 0, err) : NULL;
  const char *cpfx = d->lc ? "logit_correction." : "hidden_correction.";
  char cn[96];
#define C(name, d0, d1) (snprintf(cn, sizeof cn, "%s%s", cpfx, name), need(d->st, cn, (d0), (d1), err))
  const GgufTensor *chn = ok ? C("hidden_norm.weight", D, 0) : NULL;
  const GgufTensor *cen = ok ? C("embed_norm.weight", D, 0) : NULL;
  const GgufTensor *cgp = d->lc ? lcg : hcg;
  const uint64_t cff64 = cgp && cgp->n_dims == 2 ? cgp->dims[1] : 0;
  const uint64_t align = q8 ? 32u : 8u;
  d->corr_ff = cff64 && cff64 <= INT32_MAX && cff64 % align == 0 ? (uint32_t)cff64 : 0;
  if (ok && !d->corr_ff)
    ok = osmos_fail(err, "DFly2: invalid correction FFN width");
  const GgufTensor *cg = ok ? C("gate_proj.weight", 2 * D, d->corr_ff) : NULL;
  const GgufTensor *cu = cg ? C("up_proj.weight", 2 * D, d->corr_ff) : NULL;
  if (ok && d->lc)
  {
    const GgufTensor *lcd = gguf_tensor(d->st, DFLY_PREFIX "logit_correction.down_proj.weight");
    const uint64_t r64 = lcd && lcd->n_dims == 2 ? lcd->dims[1] : 0;
    d->lc_rank = r64 && r64 <= INT32_MAX && r64 % align == 0 ? (uint32_t)r64 : 0;
    if (!d->lc_rank)
      ok = osmos_fail(err, "DFly2: invalid or missing logit_correction.down_proj");
  }
  const uint64_t cd_out = d->lc ? d->lc_rank : D;
  const GgufTensor *cd = ok && cu ? C("down_proj.weight", d->corr_ff, cd_out) : NULL;
  const GgufTensor *lco = ok && d->lc ? C("out_proj.weight", d->lc_rank, (uint64_t)g->n_vocab) : NULL;
#undef C
  ok = ok && eh && eg && (!d->fuse012 || (eg1 && eg2)) && en && hn && fnm && chn && cen && cg && cu && cd &&
       (!d->lc || lco);
  if (ok)
  {
    if (d->fuse012)
    { /* fuse012 applies per-slot gates (gate, gate1, gate2) at runtime; keep eh_proj un-folded */
      ok = (matrix(d, eh, pin, &d->eh) && small_finite(&d->bufs, d->st, eg, &d->gate0) &&
            small_finite(&d->bufs, d->st, eg1, &d->gate1) && small_finite(&d->bufs, d->st, eg2, &d->gate2)) ||
           fail_dfly(f, err, "DFly2: fuse012 tensors not read into GPU memory");
    }
    else
    { /* slot0: fold gate into eh_proj row-wise (row r times gate[r]); register heap-lived d->eh_own with d->bufs */
      float *w = tensor_f32(d->st, eh, &(uint64_t){0}), *gv = tensor_f32(d->st, eg, &(uint64_t){0});
      bool fin = w && gv;
      for (uint64_t r = 0; fin && r < D; r++)
        if (!isfinite(gv[r]))
          fin = false;
      for (uint64_t r = 0; fin && r < D; r++)
        for (uint64_t c = 0; c < 2ull * D; c++)
          w[r * 2 * D + c] *= gv[r];
      const uint64_t eh_bytes = (uint64_t)D * 2 * D * F;
      ok = (fin &&
            (q8 ? gpu_q8_up(&d->bufs, w, D, 2 * D, &d->eh_own)
                : (hy4_alloc(&d->bufs, &d->eh_own, eh_bytes) &&
                   hipMemcpy(d->eh_own, w, eh_bytes, hipMemcpyHostToDevice) == hipSuccess))) ||
           fail_dfly(f, err, "DFly2: the fusion not made");
      d->eh = d->eh_own;
      free(w), free(gv);
    }
  }
  ok = ok && ((small(&d->bufs, d->st, en, &d->enorm) && small(&d->bufs, d->st, hn, &d->hnorm) &&
               small(&d->bufs, d->st, fnm, &d->final_norm) && small(&d->bufs, d->st, chn, &d->hidden_norm) &&
               small(&d->bufs, d->st, cen, &d->embed_norm) && matrix(d, cd, pin, &d->corr_down) &&
               (!d->lc || matrix(d, lco, pin, &d->lc_out)) &&
               (!ss_raw || small_finite(&d->bufs, d->st, ss_raw, &d->slot_scale))) ||
              fail_dfly(f, err, "DFly2: its shared tensors not read into GPU memory"));
  if (ok && d->lc)
  { /* Optional DFly2.1 confidence_head (trained per-position accept-rate predictor) */
    const GgufTensor *cw = gguf_tensor(d->st, DFLY_PREFIX "confidence_head.proj.weight");
    const GgufTensor *cb = gguf_tensor(d->st, DFLY_PREFIX "confidence_head.proj.bias");
    if ((cw != NULL) != (cb != NULL))
      ok = osmos_fail(err, "DFly2: incomplete confidence_head (weight/bias)");
    else if (cw)
    {
      if (cw->type != QTYPE_BF16 || cw->n_dims != 2 || cw->dims[1] != 1 ||
          (cw->dims[0] != D && cw->dims[0] != (uint64_t)D + d->lc_rank) ||
          cb->type != QTYPE_BF16 || cb->n_dims != 1 || cb->dims[0] != 1)
        ok = osmos_fail(err, "DFly2: confidence_head shape or dtype mismatch");
      else
      {
        d->conf_with_lc = cw->dims[0] == (uint64_t)D + d->lc_rank;
        float *cbv = tensor_f32(d->st, cb, &(uint64_t){0});
        if (!cbv || !isfinite(cbv[0]))
          ok = osmos_fail(err, "DFly2: invalid confidence_head bias");
        else
          d->conf_b = cbv[0];
        free(cbv);
        ok = ok && (small_finite(&d->bufs, d->st, cw, &d->conf_w) || fail_dfly(f, err, "DFly2: confidence_head upload failed"));
      }
    }
  }
  if (ok)
  { /* concatenate corr_gate and corr_up for one mv_joint launch per draft chain step */
    if (d->q8)
    {
      const uint64_t one = (uint64_t)d->corr_ff * 2 * D;
      float *xg = tensor_f32(d->st, cg, &(uint64_t){0}), *xu = tensor_f32(d->st, cu, &(uint64_t){0});
      float *both = xg && xu ? malloc(2 * one * F) : NULL;
      if (both)
        memcpy(both, xg, one * F), memcpy(both + one, xu, one * F);
      ok = (both && gpu_q8_up(&d->bufs, both, 2ull * d->corr_ff, 2 * D, &d->corr_gu)) ||
           fail_dfly(f, err, "DFly2: corr_gu Q8_0 not made");
      free(both), free(xg), free(xu);
    }
    else
    {
      void *tg = NULL, *tu = NULL;
      ok = (hy4_alloc(&d->bufs, &d->corr_gu, cg->bytes + cu->bytes) &&
            !gpu_read_tensor(d->bufs.ledger, d->st, cg, pin, GPU_READ_PIECE, &tg) &&
            !gpu_read_tensor(d->bufs.ledger, d->st, cu, pin, GPU_READ_PIECE, &tu) &&
            hipMemcpy(d->corr_gu, tg, cg->bytes, hipMemcpyDeviceToDevice) == hipSuccess &&
            hipMemcpy((uint8_t *)d->corr_gu + cg->bytes, tu, cu->bytes, hipMemcpyDeviceToDevice) == hipSuccess) ||
           fail_dfly(f, err, "DFly2: corr_gu BF16 not made");
      if (tg)
        ledger_free(d->bufs.ledger, tg);
      if (tu)
        ledger_free(d->bufs.ledger, tu);
    }
  }
  ledger_host_free(f->ledger, pin);
  if (ok && q8 && f->w->output)
  {
    const GgufTensor *out = f->w->output;
    const uint32_t out_ty = f->head8 ? QTYPE_Q8_0 : hy4_type(f, out);
    if ((!d->lc || out_ty == QTYPE_BF16 || out_ty == QTYPE_F32) &&
        (out->type == QTYPE_BF16 || out->type == QTYPE_F32))
    { /* chunked BF16/F32 -> Q4_0 drafts' head (~45 MiB peak host RAM, parallel CPU quant) */
      ok = gpu_head_quant_up(&d->bufs, f->w->model, out, true, &d->head4) ||
           fail_dfly(f, err, "DFly2: the head's Q4_0 copy");
    }
  }

  /* Transient device buffers: borrow f->scratch outside [attn_part_sp_off, attn_part_sp_end), fallback to own slab */
  const uint64_t N = HY4_DRAFT_LANES, R = N * d->max_rows, row = lat + rd, qk = nope + rd, V = (uint64_t)g->n_vocab;
  const uint64_t ffm = d->ff > d->corr_ff ? d->ff : d->corr_ff;
  uint64_t wide = D > ql ? D : ql;
  if (H * vd > wide)
    wide = H * vd;
  if (ffm > wide)
    wide = ffm;
  const uint64_t X16 = (R + MM_TILE - 1) / MM_TILE * MM_TILE;
  const GpuArenaSlice slices[] = {
      {(void **)&d->sel, R * d->cap * 4},
      {(void **)&d->n_sel, R * 4},
      {(void **)&d->h, R * D * F},
      {(void **)&d->xn, R * D * F},
      {(void **)&d->cat, N * 2 * D * F},
      {(void **)&d->y, R * D * F},
      {(void **)&d->qr, R * ql * F},
      {(void **)&d->qres, R * ql * F},
      {(void **)&d->q, R * H * qk * F},
      {(void **)&d->kva, R * row * F},
      {(void **)&d->gt, R * H * vd * F},
      {(void **)&d->qa, R * H * row * F},
      {(void **)&d->olat, R * H * lat * F},
      {(void **)&d->ao, R * H * vd * F},
      {(void **)&d->out, R * D * F},
      {(void **)&d->ga, R * ffm * F},
      {(void **)&d->up, R * ffm * F},
      {(void **)&d->act, R * ffm * F},
      {(void **)&d->z, R * D * F},
      {(void **)&d->e, N * D * F},
      {(void **)&d->c, d->lc ? 0 : N * D * F},
      {(void **)&d->lc_low, d->lc ? N * d->lc_rank * F : 0},
      {(void **)&d->logits, (d->lc ? R : N) * V * F},
      {(void **)&d->lc_delta, d->lc ? N * V * F : 0},
      {(void **)&d->prob_soft, d->conf_w ? N * F : 0},
      {(void **)&d->x16, X16 * wide * 2},
      {(void **)&d->pick_scr,
       d->lc && d->conf_w && q4x_df_markov_scratch((uint32_t)N) > hy4_dfly_pick_scratch((uint32_t)N)
           ? q4x_df_markov_scratch((uint32_t)N)
           : hy4_dfly_pick_scratch((uint32_t)N)},
  };
  if (ok)
  {
    const uint64_t need_b = gpu_arena_align(gpu_arena_bytes(0, slices, sizeof slices / sizeof *slices));
    uint8_t *base = NULL;
    if (f->scratch && need_b <= f->attn_part_sp_off)
      base = f->scratch;
    else if (f->scratch && f->attn_part_sp_end + need_b <= f->scratch_bytes)
      base = f->scratch + f->attn_part_sp_end;
    else if (hy4_alloc(&d->bufs, &d->scratch_own, need_b))
      base = d->scratch_own;
    if (!base)
      ok = false;
    else
      gpu_arena_carve(base, 0, slices, sizeof slices / sizeof *slices);
  }
  /* Coherent mapped host/device controls (zero H2D/D2H copies per draft pass) */
  ok = ok && gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->pin_ids, &d->ids, R * 4) &&
       gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->pin_pos, &d->pos, R * 4) &&
       gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->pin_y, &d->y_ids, N * 4) &&
       gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->pin_pick, &d->pick, R * 4) &&
       gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->pin_prob, &d->prob, R * F) &&
       gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->pin_overflow, &d->overflow, 4) &&
       (d->ev = gpu_event_create()) != NULL;
  if (ok)
  {
    *d->pin_overflow = 0;
    d->ovf = (OverflowFlag){d->overflow, 4, false, NULL};
    ok = overflow_reset(&d->ovf, err);
  }
  if (!ok)
  {
    if (err && !err[0])
      fail_dfly(f, err, "GPU memory refused (DFly2's buffers)");
    return hy4_dfly_free(f), false;
  }
  for (int i = 0; i < HY4_DFLY_LAYERS; i++)
    f->dfly_slot[HY4_DFLY_TARGETS[i]] = i;
  return true;
}
