/* DFly2 loader and scratch borrowing (hy4_draft_impl.h) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "hy4_draft_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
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

uint64_t hy4_dfly_bytes(const Hy4Forward *f) { return f && f->dfly ? f->dfly->bufs.bytes : 0; }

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
  for (int i = 0; i < HY4_DFLY_LAYERS; i++)
    if (HY4_DFLY_TARGETS[i] >= g->n_layers || g->sliding[HY4_DFLY_TARGETS[i]] ||
        g->n_heads[HY4_DFLY_TARGETS[i]] != g->n_heads[HY4_DFLY_TARGETS[0]])
      return osmos_fail(err, "DFly2: a target layer not one of this model's sparse layers (each the same heads)");
  if (HY4_DFLY_MASK_TOKEN >= g->n_vocab)
    return osmos_fail(err, "DFly2: its mask token past this model's vocabulary");
  if (f->max_tokens < HY4_DFLY_ROWS)
    return osmos_fail(err, "DFly2: a forward's step smaller than a draft block");
  const uint64_t top = (uint64_t)(g->ix_topk / g->ix_pool);
  const uint64_t cap64 = top + (HY4_DFLY_ROWS + (uint64_t)g->ix_pool - 1) / (uint64_t)g->ix_pool + 1;
  if (cap64 * (uint64_t)g->ix_pool > HY4_MLA_MAX_KEYS || cap64 > UINT32_MAX)
    return osmos_fail(err, "DFly2: selection cap past HY4_MLA_MAX_KEYS");

  const uint32_t H = (uint32_t)g->n_heads[HY4_DFLY_TARGETS[0]];
  struct Hy4Dfly *d = calloc(1, sizeof *d);
  if (!d)
    return osmos_fail(err, "out of memory");
  f->dfly = d, d->bufs.ledger = f->ledger;
  d->q8 = q8, d->wtype = q8 ? QTYPE_Q8_0 : QTYPE_BF16, d->ehtype = q8 ? QTYPE_Q8_0 : QTYPE_F32;
  d->cap = (uint32_t)cap64;
  if (!(d->st = st_create(path, err)))
    return hy4_dfly_free(f), false;
  void *pin = NULL;
  if (!(d->dev = calloc(d->st->n_tensors, sizeof *d->dev)) ||
      ledger_host_malloc(f->ledger, &pin, GPU_READ_PIECE, 0) != hipSuccess)
    return hy4_dfly_free(f), fail_dfly(f, err, "out of memory (DFly2's table or a pinned piece)");
  bool ok = true;
  {
    const GgufTensor *gp = gguf_tensor(d->st, DFLY_PREFIX "0.mlp.gate_proj.weight");
    const uint64_t ff64 = gp && gp->n_dims == 2 ? gp->dims[1] : 0;
    d->ff = ff64 && ff64 <= INT32_MAX && (!q8 || ff64 % 32 == 0) ? (uint32_t)ff64 : 0;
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
  const GgufTensor *en = ok ? need(d->st, "mtp_fusion.enorm.weight", D, 0, err) : NULL;
  const GgufTensor *hn = ok ? need(d->st, "mtp_fusion.hnorm.weight", D, 0, err) : NULL;
  const GgufTensor *fnm = ok ? need(d->st, "final_norm.weight", D, 0, err) : NULL;
  const GgufTensor *chn = ok ? need(d->st, "hidden_correction.hidden_norm.weight", D, 0, err) : NULL;
  const GgufTensor *cen = ok ? need(d->st, "hidden_correction.embed_norm.weight", D, 0, err) : NULL;
  const GgufTensor *cgp = gguf_tensor(d->st, DFLY_PREFIX "hidden_correction.gate_proj.weight");
  const uint64_t cff64 = cgp && cgp->n_dims == 2 ? cgp->dims[1] : 0;
  d->corr_ff = cff64 && cff64 <= INT32_MAX && (!q8 || cff64 % 32 == 0) ? (uint32_t)cff64 : 0;
  const GgufTensor *cg =
      ok && d->corr_ff ? need(d->st, "hidden_correction.gate_proj.weight", 2 * D, d->corr_ff, err) : NULL;
  const GgufTensor *cu = cg ? need(d->st, "hidden_correction.up_proj.weight", 2 * D, d->corr_ff, err) : NULL;
  const GgufTensor *cd = cu ? need(d->st, "hidden_correction.down_proj.weight", d->corr_ff, D, err) : NULL;
  ok = ok && eh && eg && en && hn && fnm && chn && cen && cg && cu && cd;
  if (ok)
  { /* the fusion's matrix with its gate folded in: row r times gate[r] */
    float *w = tensor_f32(d->st, eh, &(uint64_t){0}), *gv = tensor_f32(d->st, eg, &(uint64_t){0});
    for (uint64_t r = 0; w && gv && r < D; r++)
      for (uint64_t c = 0; c < 2ull * D; c++)
        w[r * 2 * D + c] *= gv[r];
    ok = (w && gv &&
          (q8 ? gpu_q8_up(&d->bufs, w, D, 2 * D, (void **)&d->eh)
              : up_f32(&d->bufs, w, (uint64_t)D * 2 * D, &d->eh))) ||
         fail_dfly(f, err, "DFly2: the fusion not made");
    free(w), free(gv);
  }
  ok = ok && ((small(&d->bufs, d->st, en, &d->enorm) && small(&d->bufs, d->st, hn, &d->hnorm) &&
               small(&d->bufs, d->st, fnm, &d->final_norm) && small(&d->bufs, d->st, chn, &d->hidden_norm) &&
               small(&d->bufs, d->st, cen, &d->embed_norm) && matrix(d, cd, pin, &d->corr_down)) ||
              fail_dfly(f, err, "DFly2: its shared tensors not read into GPU memory"));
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
  const GgufTensor *out = f->w->output;
  if (ok && q8 && (out->type == QTYPE_BF16 || out->type == QTYPE_F32))
  { /* chunked BF16/F32 -> Q4_0 drafts' head (~45 MiB peak host RAM, parallel CPU quant) */
    ok = gpu_head_quant_up(&d->bufs, f->w->model, out, true, &d->head4) ||
         fail_dfly(f, err, "DFly2: the head's Q4_0 copy");
  }

  /* Transient device buffers: borrow f->scratch outside [attn_part_sp_off, attn_part_sp_end), fallback to own slab */
  const uint64_t R = HY4_DFLY_LANE_ROWS, N = HY4_DRAFT_LANES, row = lat + rd, qk = nope + rd, V = (uint64_t)g->n_vocab;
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
      {(void **)&d->c, N * D * F},
      {(void **)&d->logits, N * V * F},
      {(void **)&d->x16, X16 * wide * 2},
      {(void **)&d->pick_scr, hy4_dfly_pick_scratch((uint32_t)N)},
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
