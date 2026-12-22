#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../model/gguf_meta.h"
#include "m5_geo.h"
#include "osmos/err.h"
#include "osmos/m5/weights.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/qtype.h"

/* Mistral 5 GGUF tensor claiming and expert-unit slicing (osmos/m5/weights.h) */

#define TY(name) (1ull << QTYPE_##name)
#define NORM_TY (TY(F32) | TY(BF16))
#define F32_TY TY(F32)
#define MAT_PATH QTYPE_MV
#define EXP_PATH QTYPE_MV_TOK
#define EMB_PATH QTYPE_EMBED

typedef struct Claim
{
  M5Weights *w;
  const Gguf *g;
  const Gguf *ov;
  const M5Geometry *geo;
  bool *taken;
  bool *taken_ov;
  char *err;
} Claim;

static bool is_fp_qtype(uint32_t ty) { return ty == QTYPE_F32 || ty == QTYPE_F16 || ty == QTYPE_BF16; }

static const GgufTensor *claim_one(Claim *c, const char *name, const uint64_t *dims, int nd, uint32_t path,
                                   uint64_t types, bool allow_ov, bool keep_fp_base)
{
  const GgufTensor *mt = gguf_tensor(c->g, name);
  const GgufTensor *ot = c->ov ? gguf_tensor(c->ov, name) : NULL;
  if (!mt)
    return osmos_fail(c->err, "%s: %s", name, ot ? "an overlay tensor the model does not have" : "missing"), NULL;
  if (ot && !allow_ov)
    return osmos_fail(c->err, "%s: routed expert tensors cannot be overlaid", name), NULL;
  if (ot && !gguf_check_tensor(ot, name, dims, nd, -1, NULL, path, types, c->err))
    return NULL;
  /* Keep GDP state-boundary and MoE latent-bottleneck projections in base floating precision when a quantized dense
     overlay (Q8_0/Q5_K) is loaded, while still honoring full-precision overlays (e.g. BF16 abliteration patches). */
  const bool keep_base = ot && keep_fp_base && is_fp_qtype(mt->type) && !is_fp_qtype(ot->type);
  const GgufTensor *t = (ot && !keep_base) ? ot : mt;
  if (t == mt && !gguf_check_tensor(mt, name, dims, nd, -1, NULL, path, types, c->err))
    return NULL;
  if (keep_base)
  {
    c->w->ov_kept_base++;
    if (mt->bytes > ot->bytes)
      c->w->ov_kept_delta += mt->bytes - ot->bytes;
  }
  c->taken[mt - c->g->tensors] = true;
  if (ot)
    c->taken_ov[ot - c->ov->tensors] = true;
  return t;
}

static const GgufTensor *c1(Claim *c, const char *pfx, const char *sfx, uint64_t n, uint64_t types)
{
  char name[96];
  snprintf(name, sizeof name, "%s%s", pfx, sfx);
  return claim_one(c, name, (uint64_t[]){n}, 1, 0, types, true, false);
}

static const GgufTensor *c2(Claim *c, const char *pfx, const char *sfx, uint64_t cols, uint64_t rows, uint32_t path,
                            uint64_t types)
{
  char name[96];
  snprintf(name, sizeof name, "%s%s", pfx, sfx);
  return claim_one(c, name, (uint64_t[]){cols, rows}, 2, path, types, true, false);
}

static const GgufTensor *c2_fp(Claim *c, const char *pfx, const char *sfx, uint64_t cols, uint64_t rows, uint32_t path,
                               uint64_t types)
{
  char name[96];
  snprintf(name, sizeof name, "%s%s", pfx, sfx);
  return claim_one(c, name, (uint64_t[]){cols, rows}, 2, path, types, true, true);
}

static const GgufTensor *c3(Claim *c, const char *pfx, const char *sfx, uint64_t d0, uint64_t d1, uint64_t d2,
                            uint32_t path)
{
  char name[96];
  snprintf(name, sizeof name, "%s%s", pfx, sfx);
  return claim_one(c, name, (uint64_t[]){d0, d1, d2}, 3, path, 0, false, false);
}

static bool claim_dsa(Claim *c, const char *pfx, M5DsaTensors *d)
{
  const M5Geometry *g = c->geo;
  const uint64_t D = (uint64_t)g->n_embd;
  const uint64_t Q = (uint64_t)g->n_heads * (uint64_t)g->head_dim;
  const uint64_t KV = (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim;
  const uint64_t IXD = (uint64_t)g->ix_dim;
  const uint64_t IXQ = (uint64_t)g->ix_heads * IXD;
  const uint64_t IXH = (uint64_t)g->ix_heads;
  return (d->q = c2(c, pfx, "attn_q.weight", D, Q, MAT_PATH, 0)) &&
         (d->k = c2(c, pfx, "attn_k.weight", D, KV, MAT_PATH, 0)) &&
         (d->v = c2(c, pfx, "attn_v.weight", D, KV, MAT_PATH, 0)) &&
         (d->out = c2(c, pfx, "attn_output.weight", Q, D, MAT_PATH, 0)) &&
         (d->ix_q_norm_w = c1(c, pfx, "idx_q_norm.weight", D, NORM_TY)) &&
         (d->ix_q_norm_b = c1(c, pfx, "idx_q_norm.bias", D, NORM_TY)) &&
         (d->ix_q = c2(c, pfx, "idx_q.weight", D, IXQ, MAT_PATH, 0)) &&
         (d->ix_k = c2(c, pfx, "idx_k.weight", D, IXD, MAT_PATH, 0)) &&
         (d->ix_k_norm_w = c1(c, pfx, "idx_k_norm.weight", IXD, NORM_TY)) &&
         (d->ix_k_norm_b = c1(c, pfx, "idx_k_norm.bias", IXD, NORM_TY)) &&
         (d->ix_w = c2(c, pfx, "idx_w.weight", D, IXH, MAT_PATH, 0));
}

static bool claim_moe(Claim *c, const char *pfx, M5MoeTensors *m, bool has_shortcut)
{
  const M5Geometry *g = c->geo;
  const uint64_t D = (uint64_t)g->n_embd;
  const uint64_t E = (uint64_t)g->n_experts;
  const uint64_t EL = (uint64_t)g->latent_dim;
  const uint64_t EFF = (uint64_t)g->ff_exp;
  const uint64_t SHFF = (uint64_t)g->n_shared * EFF;
  return (!has_shortcut || (m->sc_norm = c1(c, pfx, "sc_moe_norm.weight", D, NORM_TY))) &&
         (m->router = c2(c, pfx, "ffn_gate_inp.weight", D, E, MAT_PATH, 0)) &&
         (m->router_bias = c1(c, pfx, "exp_probs_b.bias", E, F32_TY)) &&
         (m->lat_down = c2_fp(c, pfx, "ffn_lat_down.weight", D, EL, MAT_PATH, 0)) &&
         (m->lat_norm = c1(c, pfx, "ffn_lat_norm.weight", EL, NORM_TY)) &&
         (m->lat_up = c2_fp(c, pfx, "ffn_lat_up.weight", EL, D, MAT_PATH, 0)) &&
         (m->exp_up = c3(c, pfx, "ffn_up_exps.weight", EL, EFF, E, EXP_PATH)) &&
         (m->exp_down = c3(c, pfx, "ffn_down_exps.weight", EFF, EL, E, EXP_PATH)) &&
         (m->sh_up = c2(c, pfx, "ffn_up_shexp.weight", D, SHFF, MAT_PATH, 0)) &&
         (m->sh_down = c2(c, pfx, "ffn_down_shexp.weight", SHFF, D, MAT_PATH, 0));
}

static bool claim_layer(Claim *c, int i, M5Layer *L)
{
  const M5Geometry *g = c->geo;
  const uint64_t D = (uint64_t)g->n_embd;
  const uint64_t S = (uint64_t)g->n_streams;
  const uint64_t FF = (uint64_t)g->n_ff;
  char pfx[32];
  snprintf(pfx, sizeof pfx, "blk.%d.", i);

  if (!(L->attn_norm = c1(c, pfx, "attn_norm.weight", D, NORM_TY)) ||
      !(L->attn_res_read = c1(c, pfx, "attn_res_read", S, F32_TY)) ||
      !(L->attn_res_write = c1(c, pfx, "attn_res_write", S, F32_TY)) ||
      !(L->attn_res_ret = c1(c, pfx, "attn_res_ret", S, F32_TY)))
    return false;

  if (g->is_gdp[i])
  {
    const uint64_t GQK = (uint64_t)g->gdp_qk_heads * (uint64_t)g->gdp_qk_dim;
    const uint64_t GV = (uint64_t)g->gdp_v_heads * (uint64_t)g->gdp_v_dim;
    const uint64_t P = (uint64_t)g->gdp_householder;
    const uint64_t DCONV = GQK + GQK * P + GV * P;
    const uint64_t HV = (uint64_t)g->gdp_v_heads;
    if (!(L->gdp_qkv = c2(c, pfx, "gdp_qkv.weight", D, DCONV, MAT_PATH, 0)) ||
        !(L->gdp_qkv_conv = c2(c, pfx, "gdp_qkv_conv.weight", (uint64_t)g->gdp_conv, DCONV, 0, NORM_TY)) ||
        !(L->gdp_o_gate = c2(c, pfx, "gdp_o_gate.weight", D, GV, MAT_PATH, 0)) ||
        !(L->gdp_decay = c2_fp(c, pfx, "gdp_decay.weight", D, HV, MAT_PATH, 0)) ||
        !(L->gdp_beta = c2_fp(c, pfx, "gdp_beta.weight", D, HV * P, MAT_PATH, 0)) ||
        !(L->gdp_a_log = c1(c, pfx, "gdp_a_log", HV, F32_TY)) ||
        !(L->gdp_dt_bias = c1(c, pfx, "gdp_dt_bias", HV, F32_TY)) ||
        !(L->gdp_o_norm = c1(c, pfx, "gdp_o_norm.weight", GV, NORM_TY)) ||
        !(L->gdp_out = c2_fp(c, pfx, "gdp_out.weight", GV, D, MAT_PATH, 0)))
      return false;
  }
  else if (!claim_dsa(c, pfx, &L->dsa))
    return false;

  if (g->ffn_kind[i] != M5_FFN_NONE)
  {
    if (!(L->ffn_norm = c1(c, pfx, "ffn_norm.weight", D, NORM_TY)) ||
        !(L->ffn_res_read = c1(c, pfx, "ffn_res_read", S, F32_TY)) ||
        !(L->ffn_res_write = c1(c, pfx, "ffn_res_write", S, F32_TY)) ||
        !(L->ffn_res_ret = c1(c, pfx, "ffn_res_ret", S, F32_TY)))
      return false;
    if (g->ffn_kind[i] == M5_FFN_DENSE)
    {
      if (!(L->ffn_up = c2(c, pfx, "ffn_up.weight", D, FF, MAT_PATH, 0)) ||
          !(L->ffn_down = c2(c, pfx, "ffn_down.weight", FF, D, MAT_PATH, 0)))
        return false;
    }
    else
    {
      if (!(L->sc_res_read = c1(c, pfx, "sc_moe_res_read", S, F32_TY)) || !claim_moe(c, pfx, &L->moe, true))
        return false;
    }
  }
  return true;
}

static bool claim_mtp(Claim *c, M5MtpLayer *m)
{
  const uint64_t D = (uint64_t)c->geo->n_embd;
  return (m->norm_e = c1(c, "mtp.", "norm_e.weight", D, NORM_TY)) &&
         (m->norm_h = c1(c, "mtp.", "norm_h.weight", D, NORM_TY)) &&
         (m->linear = c2(c, "mtp.", "linear.weight", 2 * D, D, MAT_PATH, 0)) &&
         (m->output_norm = c1(c, "mtp.", "output_norm.weight", D, NORM_TY)) &&
         (m->attn_norm = c1(c, "mtp.blk.0.", "attn_norm.weight", D, NORM_TY)) &&
         claim_dsa(c, "mtp.blk.0.", &m->dsa) &&
         (m->ffn_norm = c1(c, "mtp.blk.0.", "ffn_norm.weight", D, NORM_TY)) &&
         claim_moe(c, "mtp.blk.0.", &m->moe, c->geo->mtp_shortcut_moe);
}

M5Weights *m5_weights_create_with(const Gguf *model, const Gguf *overlay, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!model)
    return osmos_fail(err, "no model"), NULL;
  if (overlay && !gguf_overlay_fits(model, overlay, err))
    return NULL;
  M5Weights *w = calloc(1, sizeof *w);
  bool *taken = calloc(model->n_tensors ? model->n_tensors : 1, sizeof *taken);
  bool *taken_ov = overlay ? calloc(overlay->n_tensors ? overlay->n_tensors : 1, sizeof *taken_ov) : NULL;
  if (!w || !taken || (overlay && !taken_ov))
    return free(w), free(taken), free(taken_ov), osmos_fail(err, "out of memory"), NULL;

  w->model = model, w->overlay = overlay;
  bool ok = m5_geo_read(model, &w->geo, err);
  if (ok)
  {
    Claim c = {w, model, overlay, &w->geo, taken, taken_ov, err};
    const uint64_t D = (uint64_t)w->geo.n_embd;
    const uint64_t V = (uint64_t)w->geo.n_vocab;
    const uint64_t S = (uint64_t)w->geo.n_streams;
    ok = (w->embed = c2(&c, "", "token_embd.weight", D, V, EMB_PATH, 0)) &&
         (w->output_norm = c1(&c, "", "output_norm.weight", D, NORM_TY)) &&
         (w->output_res_read = c1(&c, "", "output_res_read", S, F32_TY)) &&
         (w->output = c2(&c, "", "output.weight", D, V, MAT_PATH, 0));
    for (int i = 0; ok && i < w->geo.n_layers; i++)
      ok = claim_layer(&c, i, &w->layer[i]);
    if (ok && w->geo.mtp_layers > 0)
      ok = claim_mtp(&c, &w->mtp);
    if (ok)
      ok = gguf_check_unclaimed(model, taken, NULL, NULL, "a tensor mistral5 does not read", err);
    if (ok && overlay)
      ok = gguf_check_unclaimed(overlay, taken_ov, NULL, NULL, "an overlay tensor mistral5 does not read", err);
  }
  free(taken), free(taken_ov);
  if (!ok)
  {
    m5_weights_destroy(w);
    return NULL;
  }
  return w;
}

M5Weights *m5_weights_create(const Gguf *model, char err[OSMOS_ERR])
{
  return m5_weights_create_with(model, NULL, err);
}

void m5_weights_destroy(M5Weights *w) { free(w); }

size_t m5_weights_experts(const M5Weights *w, const int *model_fds, PoolUnit *units, size_t cap)
{
  if (!w)
    return 0;
  const int n_moe = w->geo.n_moe + (w->geo.mtp_layers > 0 ? 1 : 0);
  if (!n_moe)
    return 0;
  ExpertTensors layers[M5_MAX_LAYERS + 1];
  int slot = 0;
  for (int i = 0; i < w->geo.n_layers; i++)
    if (w->geo.ffn_kind[i] == M5_FFN_MOE)
      layers[slot++] = (ExpertTensors){NULL, w->layer[i].moe.exp_up, w->layer[i].moe.exp_down, false, true};
  if (w->geo.mtp_layers > 0)
    layers[slot++] = (ExpertTensors){NULL, w->mtp.moe.exp_up, w->mtp.moe.exp_down, false, true};
  return expert_units(layers, (uint32_t)slot, (uint32_t)w->geo.n_experts, model_fds, units, cap);
}
