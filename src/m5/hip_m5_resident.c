/* Mistral 5 resident weight upload, overlay resolution, F32 norm conversion, joint concatenation & MTP draft head */
#include <hip/hip_runtime_api.h>
#include <stdlib.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

#define M5_READ_PIECE (64ull << 20)

static bool is_routed_expert(const M5Forward *f, const GgufTensor *t)
{
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (g->ffn_kind[l] == M5_FFN_MOE && (t == w->layer[l].moe.exp_up || t == w->layer[l].moe.exp_down))
      return true;
  if (g->mtp_layers > 0 && (t == w->mtp.moe.exp_up || t == w->mtp.moe.exp_down))
    return true;
  return false;
}

static bool is_mtp_tensor(const M5Weights *w, const GgufTensor *t)
{
  if (!w->geo.mtp_layers)
    return false;
  const M5MtpLayer *m = &w->mtp;
  return t == m->norm_e || t == m->norm_h || t == m->linear || t == m->output_norm || t == m->attn_norm ||
         t == m->ffn_norm || t == m->dsa.q || t == m->dsa.k || t == m->dsa.v || t == m->dsa.out ||
         t == m->dsa.ix_q_norm_w || t == m->dsa.ix_q_norm_b || t == m->dsa.ix_q || t == m->dsa.ix_k ||
         t == m->dsa.ix_k_norm_w || t == m->dsa.ix_k_norm_b || t == m->dsa.ix_w || t == m->moe.sc_norm ||
         t == m->moe.router || t == m->moe.router_bias || t == m->moe.lat_down || t == m->moe.lat_norm ||
         t == m->moe.lat_up || t == m->moe.exp_up || t == m->moe.exp_down || t == m->moe.sh_up || t == m->moe.sh_down;
}

static bool tensor_in_dsa(const M5DsaTensors *d, const GgufTensor *t)
{
  return t == d->q || t == d->k || t == d->v || t == d->out || t == d->ix_q_norm_w || t == d->ix_q_norm_b ||
         t == d->ix_q || t == d->ix_k || t == d->ix_k_norm_w || t == d->ix_k_norm_b || t == d->ix_w;
}

static bool tensor_in_moe_resident(const M5MoeTensors *m, const GgufTensor *t)
{
  return t == m->sc_norm || t == m->router || t == m->router_bias || t == m->lat_down || t == m->lat_norm ||
         t == m->lat_up || t == m->sh_up || t == m->sh_down;
}

static bool tensor_in_layer_resident(const M5Weights *w, int l, const GgufTensor *t)
{
  const M5Geometry *g = &w->geo;
  const M5Layer *L = &w->layer[l];
  if (t == L->attn_norm || t == L->attn_res_read || t == L->attn_res_write || t == L->attn_res_ret)
    return true;
  if (g->is_gdp[l])
  {
    if (t == L->gdp_qkv || t == L->gdp_qkv_conv || t == L->gdp_o_gate || t == L->gdp_decay || t == L->gdp_beta ||
        t == L->gdp_a_log || t == L->gdp_dt_bias || t == L->gdp_o_norm || t == L->gdp_out)
      return true;
  }
  else if (tensor_in_dsa(&L->dsa, t))
    return true;
  if (g->ffn_kind[l] != M5_FFN_NONE &&
      (t == L->ffn_norm || t == L->ffn_res_read || t == L->ffn_res_write || t == L->ffn_res_ret))
    return true;
  if (g->ffn_kind[l] == M5_FFN_DENSE && (t == L->ffn_up || t == L->ffn_down))
    return true;
  if (g->ffn_kind[l] == M5_FFN_MOE && (t == L->sc_res_read || tensor_in_moe_resident(&L->moe, t)))
    return true;
  return false;
}

bool m5_stage_owns_tensor(const M5Forward *f, const GgufTensor *t)
{
  const M5Weights *w = f->w;
  if (is_routed_expert(f, t))
    return false;
  if (f->is_primary && f->is_last)
    return f->has_mtp || !is_mtp_tensor(w, t);
  if (t == w->embed || t == w->output)
    return f->is_primary;
  if (t == w->output_norm || t == w->output_res_read)
    return f->is_last;
  if (is_mtp_tensor(w, t))
    return f->is_primary && f->has_mtp;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (tensor_in_layer_resident(w, l, t))
      return true;
  return false;
}

static bool not_resident_model(const GgufTensor *t, void *arg)
{
  const M5Forward *f = (const M5Forward *)arg;
  if (f->w->overlay && gguf_tensor(f->w->overlay, t->name))
    return true; /* shadowed by overlay: never waste VRAM uploading replaced base weight */
  return !m5_stage_owns_tensor(f, t);
}

static bool not_resident_ov(const GgufTensor *t, void *arg)
{
  const M5Forward *f = (const M5Forward *)arg;
  return !m5_stage_owns_tensor(f, t);
}

static bool as_f32(M5Forward *f, const GgufTensor *t, const float **out, bool *needs_sync)
{
  if (!t)
    return *out = NULL, true;
  if (t->type == QTYPE_F32)
    return (*out = (const float *)m5_dev(f, t)) != NULL;
  uint64_t n = 1;
  for (uint32_t i = 0; i < t->n_dims; i++)
    n *= t->dims[i];
  if (!m5_alloc(&f->bufs, out, n * M5_F))
    return false;
  if (!quant_dequant(t->type, m5_dev(f, t), n, (float *)*out, f->st))
    return false;
  *needs_sync = true;
  return true;
}

static bool convert_f32_params(M5Forward *f, char *err)
{
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  bool sync = false;
  bool ok = !f->is_last ||
            (as_f32(f, w->output_norm, &f->out_norm_f, &sync) &&
             as_f32(f, w->output_res_read, &f->out_res_read_f, &sync));
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
  {
    const M5Layer *L = &w->layer[l];
    M5LayerF32 *F = &f->lf[l];
    ok = as_f32(f, L->attn_norm, &F->attn_norm, &sync) && as_f32(f, L->attn_res_read, &F->attn_res_read, &sync) &&
         as_f32(f, L->attn_res_write, &F->attn_res_write, &sync) &&
         as_f32(f, L->attn_res_ret, &F->attn_res_ret, &sync);
    if (ok && g->is_gdp[l])
      ok = as_f32(f, L->gdp_qkv_conv, &F->gdp_qkv_conv, &sync) && as_f32(f, L->gdp_a_log, &F->gdp_a_log, &sync) &&
           as_f32(f, L->gdp_dt_bias, &F->gdp_dt_bias, &sync) && as_f32(f, L->gdp_o_norm, &F->gdp_o_norm, &sync);
    else if (ok)
      ok = as_f32(f, L->dsa.ix_q_norm_w, &F->ix_q_norm_w, &sync) &&
           as_f32(f, L->dsa.ix_q_norm_b, &F->ix_q_norm_b, &sync) &&
           as_f32(f, L->dsa.ix_k_norm_w, &F->ix_k_norm_w, &sync) &&
           as_f32(f, L->dsa.ix_k_norm_b, &F->ix_k_norm_b, &sync);
    if (ok && g->ffn_kind[l] != M5_FFN_NONE)
      ok = as_f32(f, L->ffn_norm, &F->ffn_norm, &sync) && as_f32(f, L->ffn_res_read, &F->ffn_res_read, &sync) &&
           as_f32(f, L->ffn_res_write, &F->ffn_res_write, &sync) &&
           as_f32(f, L->ffn_res_ret, &F->ffn_res_ret, &sync);
    if (ok && g->ffn_kind[l] == M5_FFN_MOE)
      ok = as_f32(f, L->sc_res_read, &F->sc_res_read, &sync) && as_f32(f, L->moe.sc_norm, &F->sc_norm, &sync) &&
           as_f32(f, L->moe.router_bias, &F->router_bias, &sync) && as_f32(f, L->moe.lat_norm, &F->lat_norm, &sync);
  }
  if (ok && f->has_mtp)
  {
    const M5MtpLayer *M = &w->mtp;
    M5MtpF32 *F = &f->mf;
    ok = as_f32(f, M->norm_e, &F->norm_e, &sync) && as_f32(f, M->norm_h, &F->norm_h, &sync) &&
         as_f32(f, M->output_norm, &F->output_norm, &sync) && as_f32(f, M->attn_norm, &F->attn_norm, &sync) &&
         as_f32(f, M->ffn_norm, &F->ffn_norm, &sync) && as_f32(f, M->dsa.ix_q_norm_w, &F->ix_q_norm_w, &sync) &&
         as_f32(f, M->dsa.ix_q_norm_b, &F->ix_q_norm_b, &sync) &&
         as_f32(f, M->dsa.ix_k_norm_w, &F->ix_k_norm_w, &sync) &&
         as_f32(f, M->dsa.ix_k_norm_b, &F->ix_k_norm_b, &sync) && as_f32(f, M->moe.sc_norm, &F->sc_norm, &sync) &&
         as_f32(f, M->moe.router_bias, &F->router_bias, &sync) && as_f32(f, M->moe.lat_norm, &F->lat_norm, &sync);
  }
  if (!ok)
    return gpu_fail_alloc(f->ledger, err, "m5: failed converting 1D norms/scales to F32");
  if (sync && !gpu_stream_drain(f->st))
    return osmos_fail(err, "m5: GPU stream failed during F32 norm conversion");
  return true;
}

static bool in_gguf(const Gguf *g, const GgufTensor *t)
{
  return g && t && t >= g->tensors && t < g->tensors + g->n_tensors;
}

/* Concatenate k same-input matrices into one contiguous slab (zero extra VRAM; 0-ULP exact via mv_joint).
   Returns true with *slot=NULL when tensors differ in type or backing GGUF (caller falls back to separate calls). */
static bool try_join(M5Forward *f, const GgufTensor *const *t, int k, void **slot)
{
  *slot = NULL;
  if (k < 2)
    return true;
  const uint32_t ty = t[0]->type;
  if (m5_repacks_q5k(f, t[0]) || m5_is_w4a4(f, t[0]))
    return true; /* Q5_K / W4H32 dense matrices repack individually (mv_joint takes row-major types only) */
  const bool ov0 = in_gguf(f->w->overlay, t[0]);
  for (int i = 1; i < k; i++)
    if (t[i]->type != ty || m5_is_w4a4(f, t[i]) || in_gguf(f->w->overlay, t[i]) != ov0)
      return true;
  const Gguf *g = ov0 ? f->w->overlay : f->w->model;
  void **dev = ov0 ? f->ov_dev : f->dev;
  bool *ij = ov0 ? f->in_joint_ov : f->in_joint;
  return gpu_joint_concat(&f->bufs, f->ledger, g, dev, ij, t, k, slot) != NULL;
}

static bool build_joints(M5Forward *f, char *err)
{
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  if (!(f->in_joint = calloc(w->model->n_tensors ? w->model->n_tensors : 1, 1)) ||
      (w->overlay && !(f->in_joint_ov = calloc(w->overlay->n_tensors ? w->overlay->n_tensors : 1, 1))))
    return osmos_fail(err, "out of memory (joint table)");
  bool ok = true;
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
  {
    const M5Layer *L = &w->layer[l];
    if (g->is_gdp[l])
    {
      const int gi = g->gdp_idx[l];
      const GgufTensor *jt[4] = {L->gdp_qkv, L->gdp_o_gate, L->gdp_decay, L->gdp_beta};
      ok = try_join(f, jt, 4, &f->j_gdp[gi]);
      if (ok)
      {
        if (f->j_gdp[gi])
          f->j_gdp_db[gi] = (uint8_t *)f->j_gdp[gi] + L->gdp_qkv->bytes + L->gdp_o_gate->bytes;
        else
        {
          const GgufTensor *db[2] = {L->gdp_decay, L->gdp_beta};
          ok = try_join(f, db, 2, &f->j_gdp_db[gi]);
        }
      }
    }
    else
    {
      const GgufTensor *jt[3] = {L->dsa.q, L->dsa.k, L->dsa.v};
      ok = try_join(f, jt, 3, &f->j_dsa[g->dsa_idx[l]]);
    }
    if (ok && g->ffn_kind[l] == M5_FFN_MOE)
    {
      const GgufTensor *jt[2] = {L->moe.router, L->moe.lat_down};
      ok = try_join(f, jt, 2, &f->j_moe[g->moe_idx[l]]);
    }
  }
  if (ok && f->has_mtp)
  {
    const GgufTensor *dt[3] = {w->mtp.dsa.q, w->mtp.dsa.k, w->mtp.dsa.v};
    const GgufTensor *mt[2] = {w->mtp.moe.router, w->mtp.moe.lat_down};
    ok = try_join(f, dt, 3, &f->j_mtp_dsa) && try_join(f, mt, 2, &f->j_mtp_moe);
  }
  return ok || gpu_fail_alloc(f->ledger, err, "m5: GPU memory refused (joint matrices)");
}

/* Optional quantized shortlist draft-only lm_head (Q4_0: 113 MiB, 3.5x faster MTP head, 0-ULP lossless trunk verify) */
static bool build_mtp_head(M5Forward *f, char *err)
{
  if (!f->is_primary || !f->has_mtp)
    return true;
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, V = (uint32_t)g->n_vocab;
  const uint32_t dv = M5_MTP_VOCAB < V ? M5_MTP_VOCAB : V;
  if (D % QTYPE_Q8_0_VALUES != 0 || !quant_known(f->w->output->type))
    return true;
  const uint64_t rb = f->w->output->bytes / (uint64_t)V;
  const uint64_t bytes = (uint64_t)dv * (uint64_t)(D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
  if (!gpu_q4_rows(f->ledger, f->w->output->type, m5_dev(f, f->w->output), rb, dv, D, &f->mtp_head))
    return gpu_fail_alloc(f->ledger, err, "m5: GPU memory refused (MTP draft head)");
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &f->mtp_head, bytes))
    return ledger_free(f->ledger, f->mtp_head), f->mtp_head = NULL, osmos_fail(err, "out of memory (MTP draft head)");
  f->mtp_head_type = QTYPE_Q4_0;
  return true;
}

/* Repack uploaded Q5_K 2D dense matrices (rows%16==0, cols%256==0) to coalesced Q5_KR in-place per tensor */
static bool repack_q5k_table(M5Forward *f, const Gguf *g, void **dev, const bool *in_joint, char *err)
{
  if (!g || !dev)
    return true;
  for (size_t i = 0; i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    if (!dev[i] || (in_joint && in_joint[i]) || !m5_repacks_q5k(f, t))
      continue;
    void *src = dev[i], *dst = NULL;
    const uint64_t packed = t->bytes / QUANT_Q5_K_BYTES * QUANT_Q5_KR_BYTES_A_BLOCK;
    if (ledger_malloc(f->ledger, &dst, packed) != hipSuccess)
      return gpu_fail_alloc(f->ledger, err, "m5: GPU memory refused (Q5_K repack)");
    if (!quant_repack_q5k(src, (uint32_t)t->dims[1], (uint32_t)t->dims[0], dst, NULL) ||
        hipDeviceSynchronize() != hipSuccess)
    {
      (void)hipDeviceSynchronize();
      ledger_free(f->ledger, dst);
      return osmos_fail(err, "m5: %s Q5_K repack failed", t->name);
    }
    ledger_free(f->ledger, src);
    dev[i] = dst;
    f->repack_extra += packed - t->bytes;
  }
  return true;
}

static bool repack_one_w4a4(M5Forward *f, const GgufTensor *t, char *err)
{
  if (!t || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX)
    return true;
  const uint32_t cols = (uint32_t)t->dims[0], rows = (uint32_t)t->dims[1];
  if (!w4a4_takes(t->type, rows, cols))
    return true;
  const bool ov = in_gguf(f->w->overlay, t);
  const Gguf *g = ov ? f->w->overlay : f->w->model;
  void **dev = ov ? f->ov_dev : f->dev;
  uint8_t *flags = ov ? f->w4_ov : f->w4_m;
  if (!g || !dev || !flags)
    return true;
  const size_t idx = (size_t)(t - g->tensors);
  if (!dev[idx] || flags[idx])
    return true;
  const uint64_t w4_bytes = w4a4_mat_bytes(rows, cols);
  void *dst = NULL;
  if (ledger_malloc(f->ledger, &dst, w4_bytes) != hipSuccess)
    return gpu_fail_alloc(f->ledger, err, "m5: GPU memory refused (W4H32 dense repack)");
  const bool ok = w4a4_repack(t->type, dev[idx], rows, cols, dst, NULL) && hipDeviceSynchronize() == hipSuccess;
  if (!ok)
  {
    (void)hipDeviceSynchronize();
    ledger_free(f->ledger, dst);
    return osmos_fail(err, "m5: W4H32 repack failed for %s", t->name);
  }
  ledger_free(f->ledger, dev[idx]);
  dev[idx] = dst;
  flags[idx] = 1;
  f->w4_dense_delta += (int64_t)w4_bytes - (int64_t)t->bytes;
  return true;
}

static bool repack_w4a4_dense(M5Forward *f, char *err)
{
  if (!f->int4)
    return true;
  const M5Weights *w = f->w;
  const M5Geometry *g = &w->geo;
  if (!(f->w4_m = calloc(w->model->n_tensors ? w->model->n_tensors : 1, 1)) ||
      (w->overlay && !(f->w4_ov = calloc(w->overlay->n_tensors ? w->overlay->n_tensors : 1, 1))))
    return osmos_fail(err, "out of memory (m5 w4a4 table)");
  for (int l = f->layer_lo; l < f->layer_hi; l++)
  {
    const M5Layer *L = &w->layer[l];
    /* Keep state-boundary projections (KV writers k/v, post-mixer gdp_out/dsa.out, and sparse indexer ix_q/ix_k)
       in source precision; run mixer inputs (gdp_qkv/gdp_o_gate/dsa.q) and FFN/MoE in W4A4 */
    if (g->is_gdp[l])
    {
      if (!repack_one_w4a4(f, L->gdp_qkv, err) || !repack_one_w4a4(f, L->gdp_o_gate, err))
        return false;
    }
    else
    {
      if (!repack_one_w4a4(f, L->dsa.q, err))
        return false;
    }
    if (g->ffn_kind[l] == M5_FFN_DENSE)
    {
      if (!repack_one_w4a4(f, L->ffn_up, err) || !repack_one_w4a4(f, L->ffn_down, err))
        return false;
    }
    else if (g->ffn_kind[l] == M5_FFN_MOE)
    {
      if (!repack_one_w4a4(f, L->moe.lat_down, err) || !repack_one_w4a4(f, L->moe.lat_up, err) ||
          !repack_one_w4a4(f, L->moe.sh_up, err) || !repack_one_w4a4(f, L->moe.sh_down, err))
        return false;
    }
  }
  return true;
}

bool m5_resident_load(M5Forward *f, char *err)
{
  const M5Weights *w = f->w;
  /* repack_w4a4_dense runs BEFORE build_joints so joints never pack W4H32 tensors; build_mtp_head runs before
     repack_q5k_table because gpu_q4_rows dequants row-major output.weight */
  return gpu_upload_table(f->ledger, w->model, M5_READ_PIECE, not_resident_model, f, &f->dev, err) &&
         (!w->overlay ||
          gpu_upload_table(f->ledger, w->overlay, M5_READ_PIECE, not_resident_ov, f, &f->ov_dev, err)) &&
         convert_f32_params(f, err) && repack_w4a4_dense(f, err) && build_joints(f, err) && build_mtp_head(f, err) &&
         repack_q5k_table(f, w->model, f->dev, f->in_joint, err) &&
         repack_q5k_table(f, w->overlay, f->ov_dev, f->in_joint_ov, err);
}
