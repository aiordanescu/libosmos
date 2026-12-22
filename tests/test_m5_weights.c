#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define model gw_model
#include "gguf_writer.h"
#undef model
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/m5/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

static void kv_str(Buf *w, const char *k, const char *v)
{
  str(w, k), u32(w, 8), str(w, v);
}
static void kv_u32(Buf *w, const char *k, uint32_t v)
{
  str(w, k), u32(w, 4), u32(w, v);
}
static void kv_f32(Buf *w, const char *k, float v)
{
  uint32_t u = 0;
  memcpy(&u, &v, 4);
  str(w, k), u32(w, 6), u32(w, u);
}
static void kv_bool(Buf *w, const char *k, bool v)
{
  uint8_t b = v ? 1 : 0;
  str(w, k), u32(w, 7), put(w, &b, 1);
}

static void add_t(Spec *ts, int *nt, const char *name, uint32_t ty, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2)
{
  uint64_t n = d0 * (nd > 1 ? d1 : 1) * (nd > 2 ? d2 : 1);
  ts[(*nt)++] = (Spec){name, ty, nd, {d0, d1, d2, 0}, gguf_bytes(ty, n)};
}

/* Self-contained 2-layer synthetic mistral5 (layer 0 = GDP+Dense, layer 1 = DSA+MoE) + overlay contract tests */
static void check_synthetic_and_overlay(void)
{
  assert(mkdtemp(dir) != NULL);
  const uint64_t D = 32, V = 64, S = 3, FF = 32, HQ = 2, HD = 128, IXH = 2, IXD = 32;
  const uint64_t GH = 2, GK = 16, GV = 16, GP = 2, GCONV = 4;
  const uint64_t DCONV = GH * GK + GH * GP * GK + GH * GP * GV; /* 160 */
  const uint64_t E = 4, K = 2, LAT = 32, FFE = 32;

  Buf kvs = {0};
  int nk = 0;
  kv_str(&kvs, "general.architecture", "mistral5"), nk++;
  kv_u32(&kvs, "mistral5.block_count", 2), nk++;
  kv_u32(&kvs, "mistral5.embedding_length", (uint32_t)D), nk++;
  kv_u32(&kvs, "mistral5.context_length", 1024), nk++;
  kv_u32(&kvs, "mistral5.vocab_size", (uint32_t)V), nk++;
  kv_f32(&kvs, "mistral5.attention.layer_norm_rms_epsilon", 1e-5f), nk++;
  kv_str(&kvs, "mistral5.block_mixer", "M*"), nk++;
  kv_str(&kvs, "mistral5.block_ffn", "-E"), nk++;
  kv_u32(&kvs, "mistral5.wide_residual.streams", (uint32_t)S), nk++;
  kv_f32(&kvs, "mistral5.wide_residual.max_forget", 0.5f), nk++;
  kv_u32(&kvs, "mistral5.attention.head_count", (uint32_t)HQ), nk++;
  kv_u32(&kvs, "mistral5.attention.head_count_kv", 1), nk++;
  kv_u32(&kvs, "mistral5.attention.key_length", (uint32_t)HD), nk++;
  kv_u32(&kvs, "mistral5.attention.value_length", (uint32_t)HD), nk++;
  kv_u32(&kvs, "mistral5.dsa.topk", 64), nk++;
  kv_u32(&kvs, "mistral5.dsa.head_count", (uint32_t)IXH), nk++;
  kv_u32(&kvs, "mistral5.dsa.head_dim", (uint32_t)IXD), nk++;
  kv_f32(&kvs, "mistral5.dsa.norm_eps", 1e-5f), nk++;
  kv_bool(&kvs, "mistral5.dsa.fp8_kv_cache", true), nk++;
  kv_u32(&kvs, "mistral5.gdp.qk_head_count", (uint32_t)GH), nk++;
  kv_u32(&kvs, "mistral5.gdp.v_head_count", (uint32_t)GH), nk++;
  kv_u32(&kvs, "mistral5.gdp.qk_head_dim", (uint32_t)GK), nk++;
  kv_u32(&kvs, "mistral5.gdp.v_head_dim", (uint32_t)GV), nk++;
  kv_u32(&kvs, "mistral5.gdp.conv_kernel", (uint32_t)GCONV), nk++;
  kv_u32(&kvs, "mistral5.gdp.num_householder", (uint32_t)GP), nk++;
  kv_u32(&kvs, "mistral5.feed_forward_length", (uint32_t)FF), nk++;
  kv_f32(&kvs, "mistral5.ffn.clamp_scale", 1.0f), nk++;
  kv_u32(&kvs, "mistral5.expert_count", (uint32_t)E), nk++;
  kv_u32(&kvs, "mistral5.expert_used_count", (uint32_t)K), nk++;
  kv_u32(&kvs, "mistral5.expert_feed_forward_length", (uint32_t)FFE), nk++;
  kv_u32(&kvs, "mistral5.expert_shared_count", 1), nk++;
  kv_u32(&kvs, "mistral5.expert_latent_dim", (uint32_t)LAT), nk++;
  kv_f32(&kvs, "mistral5.expert_weights_scale", 1.0f), nk++;
  kv_u32(&kvs, "mistral5.mtp.layer_count", 0), nk++;
  kv_u32(&kvs, "mistral5.mtp.depth", 0), nk++;
  kv_bool(&kvs, "mistral5.mtp.dsa.fp8_kv_cache", false), nk++;

  Spec ts[64];
  int nt = 0;
  add_t(ts, &nt, "token_embd.weight", QTYPE_BF16, 2, D, V, 0);
  add_t(ts, &nt, "output_norm.weight", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "output_res_read", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "output.weight", QTYPE_BF16, 2, D, V, 0);
  /* Layer 0: GDP + Dense */
  add_t(ts, &nt, "blk.0.attn_norm.weight", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "blk.0.attn_res_read", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.0.attn_res_write", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.0.attn_res_ret", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.0.gdp_qkv.weight", QTYPE_BF16, 2, D, DCONV, 0);
  add_t(ts, &nt, "blk.0.gdp_qkv_conv.weight", QTYPE_BF16, 2, GCONV, DCONV, 0);
  add_t(ts, &nt, "blk.0.gdp_o_gate.weight", QTYPE_BF16, 2, D, GH * GV, 0);
  add_t(ts, &nt, "blk.0.gdp_decay.weight", QTYPE_BF16, 2, D, GH, 0);
  add_t(ts, &nt, "blk.0.gdp_beta.weight", QTYPE_BF16, 2, D, GH * GP, 0);
  add_t(ts, &nt, "blk.0.gdp_a_log", QTYPE_F32, 1, GH, 0, 0);
  add_t(ts, &nt, "blk.0.gdp_dt_bias", QTYPE_F32, 1, GH, 0, 0);
  add_t(ts, &nt, "blk.0.gdp_o_norm.weight", QTYPE_F32, 1, GH * GV, 0, 0);
  add_t(ts, &nt, "blk.0.gdp_out.weight", QTYPE_BF16, 2, GH * GV, D, 0);
  add_t(ts, &nt, "blk.0.ffn_norm.weight", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "blk.0.ffn_res_read", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.0.ffn_res_write", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.0.ffn_res_ret", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.0.ffn_up.weight", QTYPE_MXFP8, 2, D, FF, 0);
  add_t(ts, &nt, "blk.0.ffn_down.weight", QTYPE_MXFP8, 2, FF, D, 0);
  /* Layer 1: DSA + MoE */
  add_t(ts, &nt, "blk.1.attn_norm.weight", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "blk.1.attn_res_read", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.1.attn_res_write", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.1.attn_res_ret", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.1.attn_q.weight", QTYPE_MXFP8, 2, D, HQ * HD, 0);
  add_t(ts, &nt, "blk.1.attn_k.weight", QTYPE_MXFP8, 2, D, HD, 0);
  add_t(ts, &nt, "blk.1.attn_v.weight", QTYPE_MXFP8, 2, D, HD, 0);
  add_t(ts, &nt, "blk.1.attn_output.weight", QTYPE_MXFP8, 2, HQ * HD, D, 0);
  add_t(ts, &nt, "blk.1.idx_q_norm.weight", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "blk.1.idx_q_norm.bias", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "blk.1.idx_q.weight", QTYPE_BF16, 2, D, IXH * IXD, 0);
  add_t(ts, &nt, "blk.1.idx_k.weight", QTYPE_BF16, 2, D, IXD, 0);
  add_t(ts, &nt, "blk.1.idx_k_norm.weight", QTYPE_F32, 1, IXD, 0, 0);
  add_t(ts, &nt, "blk.1.idx_k_norm.bias", QTYPE_F32, 1, IXD, 0, 0);
  add_t(ts, &nt, "blk.1.idx_w.weight", QTYPE_BF16, 2, D, IXH, 0);
  add_t(ts, &nt, "blk.1.ffn_norm.weight", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "blk.1.ffn_res_read", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.1.ffn_res_write", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.1.ffn_res_ret", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.1.sc_moe_res_read", QTYPE_F32, 1, S, 0, 0);
  add_t(ts, &nt, "blk.1.sc_moe_norm.weight", QTYPE_F32, 1, D, 0, 0);
  add_t(ts, &nt, "blk.1.ffn_gate_inp.weight", QTYPE_BF16, 2, D, E, 0);
  add_t(ts, &nt, "blk.1.exp_probs_b.bias", QTYPE_F32, 1, E, 0, 0);
  add_t(ts, &nt, "blk.1.ffn_lat_down.weight", QTYPE_BF16, 2, D, LAT, 0);
  add_t(ts, &nt, "blk.1.ffn_lat_norm.weight", QTYPE_F32, 1, LAT, 0, 0);
  add_t(ts, &nt, "blk.1.ffn_lat_up.weight", QTYPE_BF16, 2, LAT, D, 0);
  add_t(ts, &nt, "blk.1.ffn_up_exps.weight", QTYPE_MXFP4, 3, LAT, FFE, E);
  add_t(ts, &nt, "blk.1.ffn_down_exps.weight", QTYPE_MXFP4, 3, FFE, LAT, E);
  add_t(ts, &nt, "blk.1.ffn_up_shexp.weight", QTYPE_MXFP8, 2, D, FFE, 0);
  add_t(ts, &nt, "blk.1.ffn_down_shexp.weight", QTYPE_MXFP8, 2, FFE, D, 0);

  Buf bm = gw_model(ts, nt, 0, 0, 0, &kvs, nk);
  const Spec ok_specs[4] = {
      {"output.weight", QTYPE_Q8_0, 2, {D, V, 0, 0}, gguf_bytes(QTYPE_Q8_0, D * V)},
      {"blk.0.gdp_qkv.weight", QTYPE_Q8_0, 2, {D, DCONV, 0, 0}, gguf_bytes(QTYPE_Q8_0, D * DCONV)},
      {"blk.0.gdp_out.weight", QTYPE_Q8_0, 2, {GH * GV, D, 0, 0}, gguf_bytes(QTYPE_Q8_0, GH * GV * D)},
      {"blk.1.ffn_lat_down.weight", QTYPE_Q8_0, 2, {D, LAT, 0, 0}, gguf_bytes(QTYPE_Q8_0, D * LAT)},
  };
  const Spec bf16_patch[2] = {
      {"blk.0.gdp_out.weight", QTYPE_BF16, 2, {GH * GV, D, 0, 0}, gguf_bytes(QTYPE_BF16, GH * GV * D)},
      {"blk.1.ffn_lat_down.weight", QTYPE_BF16, 2, {D, LAT, 0, 0}, gguf_bytes(QTYPE_BF16, D * LAT)},
  };
  const Spec bad_dim = {"blk.0.gdp_out.weight", QTYPE_Q8_0, 2, {GH * GV, D + 1, 0, 0},
                        gguf_bytes(QTYPE_Q8_0, GH * GV * (D + 1))};
  const Spec unk = {"stranger.weight", QTYPE_Q8_0, 2, {32, 32, 0, 0}, gguf_bytes(QTYPE_Q8_0, 32 * 32)};
  const Spec exp_ov = {"blk.1.ffn_up_exps.weight", QTYPE_MXFP4, 3, {LAT, FFE, E, 0},
                       gguf_bytes(QTYPE_MXFP4, LAT * FFE * E)};
  Buf b_ok = gw_model(ok_specs, 4, 0, 0, 0, NULL, 0);
  Buf b_bf = gw_model(bf16_patch, 2, 0, 0, 0, NULL, 0);
  Buf b_bd = gw_model(&bad_dim, 1, 0, 0, 0, NULL, 0);
  Buf b_uk = gw_model(&unk, 1, 0, 0, 0, NULL, 0);
  Buf b_ex = gw_model(&exp_ov, 1, 0, 0, 0, NULL, 0);

  char pm[512], p_ok[512], p_bf[512], p_bd[512], p_uk[512], p_ex[512], err[OSMOS_ERR] = "";
  snprintf(pm, sizeof pm, "%s", write_file("m5.gguf", &bm));
  snprintf(p_ok, sizeof p_ok, "%s", write_file("ok.gguf", &b_ok));
  snprintf(p_bf, sizeof p_bf, "%s", write_file("bf.gguf", &b_bf));
  snprintf(p_bd, sizeof p_bd, "%s", write_file("bad_dim.gguf", &b_bd));
  snprintf(p_uk, sizeof p_uk, "%s", write_file("unk.gguf", &b_uk));
  snprintf(p_ex, sizeof p_ex, "%s", write_file("exp.gguf", &b_ex));
  free(kvs.b), free(bm.b), free(b_ok.b), free(b_bf.b), free(b_bd.b), free(b_uk.b), free(b_ex.b);

  Gguf *g = gguf_create(pm, err);
  assert(g != NULL);
  M5Weights *w = m5_weights_create(g, err);
  if (!w)
    fprintf(stderr, "synthetic m5_weights_create failed: %s\n", err);
  assert(w && !w->overlay && w->output->type == QTYPE_BF16 && w->layer[0].gdp_out->type == QTYPE_BF16);
  /* backward-compatible defaults for v0.32.0 Nano GGUFs without the new optional keys */
  assert(!w->geo.router_logit_bias && w->geo.mtp_shortcut_moe && w->geo.gdp_decay_min < -1e30f);
  /* a valid file of shapes the GPU kernels don't run: refused by m5_forward_create's check, before any step */
  osmos_clear(err);
  assert(!m5_geo_kernels_ok(&w->geo, err) && strstr(err, "attention"));
  {
    M5Geometry k = w->geo;
    k.n_heads = M5_KERNEL_HEADS, k.head_dim = M5_KERNEL_HEAD_DIM, k.ix_dim = M5_KERNEL_IX_DIM;
    k.ix_heads = M5_KERNEL_IX_HEADS, k.ix_topk = M5_KERNEL_TOPK;
    k.gdp_qk_dim = M5_KERNEL_GDP_K, k.gdp_v_dim = M5_KERNEL_GDP_V;
    assert(m5_geo_kernels_ok(&k, err));
    k.n_heads = M5_KERNEL_HEADS_MAX; /* Flash 32 heads accepted */
    assert(m5_geo_kernels_ok(&k, err));
    M5Geometry b = k;
    b.n_heads = 24;
    osmos_clear(err);
    assert(!m5_geo_kernels_ok(&b, err) && strstr(err, "attention"));
    b = k, b.ix_heads = M5_KERNEL_IX_HEADS + 1;
    osmos_clear(err);
    assert(!m5_geo_kernels_ok(&b, err) && strstr(err, ".dsa"));
    b = k, b.ix_topk = M5_KERNEL_TOPK + 1;
    osmos_clear(err);
    assert(!m5_geo_kernels_ok(&b, err) && strstr(err, "topk"));
    b = k, b.gdp_v_dim = M5_KERNEL_GDP_V * 2;
    osmos_clear(err);
    assert(!m5_geo_kernels_ok(&b, err) && strstr(err, ".gdp"));
    b.n_gdp = 0; /* no GDP layer: its dims don't matter */
    assert(m5_geo_kernels_ok(&b, err));
  }
  m5_weights_destroy(w);

  /* Valid Q8_0 overlay: bulk projections resolve to Q8_0; state-boundary (gdp_out) & MoE latent (ffn_lat_down)
     stay in base BF16 even when present in an older quantized overlay */
  Gguf *ov = gguf_create(p_ok, err);
  assert(ov != NULL);
  w = m5_weights_create_with(g, ov, err);
  if (!w)
    fprintf(stderr, "m5_weights_create_with(valid overlay) failed: %s\n", err);
  assert(w && w->overlay == ov);
  assert(w->output->type == QTYPE_Q8_0 && w->layer[0].gdp_qkv->type == QTYPE_Q8_0);
  assert(w->layer[0].gdp_out == gguf_tensor(g, "blk.0.gdp_out.weight") && w->layer[0].gdp_out->type == QTYPE_BF16);
  assert(w->layer[1].moe.lat_down == gguf_tensor(g, "blk.1.ffn_lat_down.weight") &&
         w->layer[1].moe.lat_down->type == QTYPE_BF16);
  assert(w->ov_kept_base == 2 && w->ov_kept_delta > 0);
  assert(w->layer[0].gdp_o_gate->type == QTYPE_BF16 && w->layer[1].moe.router->type == QTYPE_BF16);
  m5_weights_destroy(w);
  gguf_destroy(ov);

  /* Full-precision (BF16) patch overlay (e.g. abliteration) still overrides state-boundary & MoE latent tensors */
  ov = gguf_create(p_bf, err);
  assert(ov != NULL);
  w = m5_weights_create_with(g, ov, err);
  assert(w && w->ov_kept_base == 0 && w->ov_kept_delta == 0 &&
         w->layer[0].gdp_out == gguf_tensor(ov, "blk.0.gdp_out.weight") &&
         w->layer[1].moe.lat_down == gguf_tensor(ov, "blk.1.ffn_lat_down.weight"));
  m5_weights_destroy(w);
  gguf_destroy(ov);

  /* Mismatched dims refused */
  ov = gguf_create(p_bd, err);
  assert(ov && !m5_weights_create_with(g, ov, err) && strstr(err, "gdp_out"));
  gguf_destroy(ov);

  /* Unknown overlay tensor refused */
  ov = gguf_create(p_uk, err);
  assert(ov && !m5_weights_create_with(g, ov, err) && strstr(err, "stranger.weight"));
  gguf_destroy(ov);

  /* 3D routed expert overlay refused */
  ov = gguf_create(p_ex, err);
  assert(ov && !m5_weights_create_with(g, ov, err) && strstr(err, "routed expert"));
  gguf_destroy(ov);

  /* Kernel expert_count / expert_used_count caps enforced at geometry load */
  {
    GgufKv *ke = (GgufKv *)gguf_kv(g, "mistral5.expert_count");
    GgufKv *ku = (GgufKv *)gguf_kv(g, "mistral5.expert_used_count");
    assert(ke && ku);
    const uint64_t oe = ke->v.u, ou = ku->v.u;
    ke->v.u = OPS_MAX_EXPERTS + 1;
    osmos_clear(err);
    assert(!m5_weights_create(g, err) && strstr(err, "expert_count"));
    ke->v.u = OPS_MAX_EXPERTS;
    ku->v.u = OPS_MAX_TOPK + 1;
    osmos_clear(err);
    assert(!m5_weights_create(g, err) && strstr(err, "expert_used_count"));
    ke->v.u = oe, ku->v.u = ou;
  }

  gguf_destroy(g);

  /* Flash-style synthetic check: router_bias_space="logit", decay_lower_bound=-20.0, mtp.shortcut_moe=false */
  {
    Buf fkvs = {0};
    int fnk = 0;
    kv_str(&fkvs, "general.architecture", "mistral5"), fnk++;
    kv_u32(&fkvs, "mistral5.block_count", 1), fnk++;
    kv_u32(&fkvs, "mistral5.embedding_length", (uint32_t)D), fnk++;
    kv_u32(&fkvs, "mistral5.context_length", 1024), fnk++;
    kv_u32(&fkvs, "mistral5.vocab_size", (uint32_t)V), fnk++;
    kv_f32(&fkvs, "mistral5.attention.layer_norm_rms_epsilon", 1e-5f), fnk++;
    kv_str(&fkvs, "mistral5.block_mixer", "*"), fnk++;
    kv_str(&fkvs, "mistral5.block_ffn", "E"), fnk++;
    kv_u32(&fkvs, "mistral5.wide_residual.streams", (uint32_t)S), fnk++;
    kv_f32(&fkvs, "mistral5.wide_residual.max_forget", 0.1f), fnk++;
    kv_u32(&fkvs, "mistral5.attention.head_count", 32), fnk++;
    kv_u32(&fkvs, "mistral5.attention.head_count_kv", 1), fnk++;
    kv_u32(&fkvs, "mistral5.attention.key_length", 256), fnk++;
    kv_u32(&fkvs, "mistral5.attention.value_length", 256), fnk++;
    kv_u32(&fkvs, "mistral5.dsa.topk", 2048), fnk++;
    kv_u32(&fkvs, "mistral5.dsa.head_count", 8), fnk++;
    kv_u32(&fkvs, "mistral5.dsa.head_dim", 128), fnk++;
    kv_f32(&fkvs, "mistral5.dsa.norm_eps", 1e-6f), fnk++;
    kv_bool(&fkvs, "mistral5.dsa.fp8_kv_cache", true), fnk++;
    kv_u32(&fkvs, "mistral5.gdp.qk_head_count", 40), fnk++;
    kv_u32(&fkvs, "mistral5.gdp.v_head_count", 40), fnk++;
    kv_u32(&fkvs, "mistral5.gdp.qk_head_dim", 128), fnk++;
    kv_u32(&fkvs, "mistral5.gdp.v_head_dim", 64), fnk++;
    kv_u32(&fkvs, "mistral5.gdp.conv_kernel", 4), fnk++;
    kv_u32(&fkvs, "mistral5.gdp.num_householder", 3), fnk++;
    kv_f32(&fkvs, "mistral5.gdp.decay_lower_bound", -20.0f), fnk++;
    kv_u32(&fkvs, "mistral5.feed_forward_length", (uint32_t)FF), fnk++;
    kv_f32(&fkvs, "mistral5.ffn.clamp_scale", 16.0f), fnk++;
    kv_u32(&fkvs, "mistral5.expert_count", (uint32_t)E), fnk++;
    kv_u32(&fkvs, "mistral5.expert_used_count", (uint32_t)K), fnk++;
    kv_u32(&fkvs, "mistral5.expert_feed_forward_length", (uint32_t)FFE), fnk++;
    kv_u32(&fkvs, "mistral5.expert_shared_count", 1), fnk++;
    kv_u32(&fkvs, "mistral5.expert_latent_dim", (uint32_t)LAT), fnk++;
    kv_f32(&fkvs, "mistral5.expert_weights_scale", 3.16f), fnk++;
    kv_str(&fkvs, "mistral5.moe.router_bias_space", "logit"), fnk++;
    kv_u32(&fkvs, "mistral5.mtp.layer_count", 1), fnk++;
    kv_u32(&fkvs, "mistral5.mtp.depth", 3), fnk++;
    kv_bool(&fkvs, "mistral5.mtp.dsa.fp8_kv_cache", false), fnk++;
    kv_bool(&fkvs, "mistral5.mtp.shortcut_moe", false), fnk++;

    Spec fts[96];
    int fnt = 0;
    add_t(fts, &fnt, "token_embd.weight", QTYPE_BF16, 2, D, V, 0);
    add_t(fts, &fnt, "output_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "output_res_read", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "output.weight", QTYPE_BF16, 2, D, V, 0);
    add_t(fts, &fnt, "blk.0.attn_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "blk.0.attn_res_read", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "blk.0.attn_res_write", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "blk.0.attn_res_ret", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "blk.0.attn_q.weight", QTYPE_BF16, 2, D, 32 * 256, 0);
    add_t(fts, &fnt, "blk.0.attn_k.weight", QTYPE_BF16, 2, D, 256, 0);
    add_t(fts, &fnt, "blk.0.attn_v.weight", QTYPE_BF16, 2, D, 256, 0);
    add_t(fts, &fnt, "blk.0.attn_output.weight", QTYPE_BF16, 2, 32 * 256, D, 0);
    add_t(fts, &fnt, "blk.0.idx_q_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "blk.0.idx_q_norm.bias", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "blk.0.idx_q.weight", QTYPE_BF16, 2, D, 8 * 128, 0);
    add_t(fts, &fnt, "blk.0.idx_k.weight", QTYPE_BF16, 2, D, 128, 0);
    add_t(fts, &fnt, "blk.0.idx_k_norm.weight", QTYPE_BF16, 1, 128, 0, 0);
    add_t(fts, &fnt, "blk.0.idx_k_norm.bias", QTYPE_BF16, 1, 128, 0, 0);
    add_t(fts, &fnt, "blk.0.idx_w.weight", QTYPE_BF16, 2, D, 8, 0);
    add_t(fts, &fnt, "blk.0.ffn_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "blk.0.ffn_res_read", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "blk.0.ffn_res_write", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "blk.0.ffn_res_ret", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "blk.0.sc_moe_res_read", QTYPE_F32, 1, S, 0, 0);
    add_t(fts, &fnt, "blk.0.sc_moe_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "blk.0.ffn_gate_inp.weight", QTYPE_BF16, 2, D, E, 0);
    add_t(fts, &fnt, "blk.0.exp_probs_b.bias", QTYPE_F32, 1, E, 0, 0);
    add_t(fts, &fnt, "blk.0.ffn_lat_down.weight", QTYPE_BF16, 2, D, LAT, 0);
    add_t(fts, &fnt, "blk.0.ffn_lat_norm.weight", QTYPE_BF16, 1, LAT, 0, 0);
    add_t(fts, &fnt, "blk.0.ffn_lat_up.weight", QTYPE_BF16, 2, LAT, D, 0);
    add_t(fts, &fnt, "blk.0.ffn_up_exps.weight", QTYPE_MXFP4, 3, LAT, FFE, E);
    add_t(fts, &fnt, "blk.0.ffn_down_exps.weight", QTYPE_MXFP4, 3, FFE, LAT, E);
    add_t(fts, &fnt, "blk.0.ffn_up_shexp.weight", QTYPE_BF16, 2, D, FFE, 0);
    add_t(fts, &fnt, "blk.0.ffn_down_shexp.weight", QTYPE_BF16, 2, FFE, D, 0);
    /* MTP without sc_moe_norm */
    add_t(fts, &fnt, "mtp.norm_e.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "mtp.norm_h.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "mtp.linear.weight", QTYPE_BF16, 2, 2 * D, D, 0);
    add_t(fts, &fnt, "mtp.output_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.attn_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.attn_q.weight", QTYPE_BF16, 2, D, 32 * 256, 0);
    add_t(fts, &fnt, "mtp.blk.0.attn_k.weight", QTYPE_BF16, 2, D, 256, 0);
    add_t(fts, &fnt, "mtp.blk.0.attn_v.weight", QTYPE_BF16, 2, D, 256, 0);
    add_t(fts, &fnt, "mtp.blk.0.attn_output.weight", QTYPE_BF16, 2, 32 * 256, D, 0);
    add_t(fts, &fnt, "mtp.blk.0.idx_q_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.idx_q_norm.bias", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.idx_q.weight", QTYPE_BF16, 2, D, 8 * 128, 0);
    add_t(fts, &fnt, "mtp.blk.0.idx_k.weight", QTYPE_BF16, 2, D, 128, 0);
    add_t(fts, &fnt, "mtp.blk.0.idx_k_norm.weight", QTYPE_BF16, 1, 128, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.idx_k_norm.bias", QTYPE_BF16, 1, 128, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.idx_w.weight", QTYPE_BF16, 2, D, 8, 0);
    add_t(fts, &fnt, "mtp.blk.0.ffn_norm.weight", QTYPE_BF16, 1, D, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.ffn_gate_inp.weight", QTYPE_BF16, 2, D, E, 0);
    add_t(fts, &fnt, "mtp.blk.0.exp_probs_b.bias", QTYPE_F32, 1, E, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.ffn_lat_down.weight", QTYPE_BF16, 2, D, LAT, 0);
    add_t(fts, &fnt, "mtp.blk.0.ffn_lat_norm.weight", QTYPE_BF16, 1, LAT, 0, 0);
    add_t(fts, &fnt, "mtp.blk.0.ffn_lat_up.weight", QTYPE_BF16, 2, LAT, D, 0);
    add_t(fts, &fnt, "mtp.blk.0.ffn_up_exps.weight", QTYPE_MXFP4, 3, LAT, FFE, E);
    add_t(fts, &fnt, "mtp.blk.0.ffn_down_exps.weight", QTYPE_MXFP4, 3, FFE, LAT, E);
    add_t(fts, &fnt, "mtp.blk.0.ffn_up_shexp.weight", QTYPE_BF16, 2, D, FFE, 0);
    add_t(fts, &fnt, "mtp.blk.0.ffn_down_shexp.weight", QTYPE_BF16, 2, FFE, D, 0);

    Buf bfl = gw_model(fts, fnt, 0, 0, 0, &fkvs, fnk);
    char pf[512];
    snprintf(pf, sizeof pf, "%s", write_file("flash.gguf", &bfl));
    free(fkvs.b), free(bfl.b);
    Gguf *fg = gguf_create(pf, err);
    assert(fg != NULL);
    M5Weights *fw = m5_weights_create(fg, err);
    if (!fw)
      fprintf(stderr, "synthetic flash m5_weights_create failed: %s\n", err);
    assert(fw && fw->geo.router_logit_bias && !fw->geo.mtp_shortcut_moe && fw->geo.gdp_decay_min == -20.0f);
    assert(fw->mtp.moe.sc_norm == NULL && fw->layer[0].moe.sc_norm != NULL);
    assert(m5_geo_kernels_ok(&fw->geo, err));
    m5_weights_destroy(fw);
    gguf_destroy(fg);
  }

  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
  assert(system(cmd) == 0);
  printf("  synthetic 2-layer m5 + Flash-422B metadata + overlay checks ok\n");
}

static void check_live_gguf(void)
{
  const char *home = getenv("HOME");
  if (!home)
    return;
  char path[512];
  snprintf(path, sizeof path, "%s/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf", home);
  if (access(path, R_OK) != 0)
  {
    printf("  live m5-nano GGUF skipped (not found at %s)\n", path);
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  if (!g)
    fprintf(stderr, "gguf_create failed: %s\n", err);
  assert(g != NULL);

  M5Weights *w = m5_weights_create(g, err);
  if (!w)
    fprintf(stderr, "m5_weights_create failed: %s\n", err);
  assert(w != NULL);

  const M5Geometry *geo = &w->geo;
  assert(m5_geo_kernels_ok(geo, err)); /* the shipped model's shapes are the kernels' */
  assert(geo->n_layers == 40 && geo->n_embd == 3072 && geo->n_vocab == 262144);
  assert(geo->native_ctx == 1048576 && geo->n_streams == 3);
  assert(geo->n_gdp == 32 && geo->n_dsa == 8 && geo->n_moe == 28 && geo->n_dense == 4);
  assert(geo->n_heads == 16 && geo->n_kv_heads == 1 && geo->head_dim == 256);
  assert(geo->ix_heads == 4 && geo->ix_dim == 128 && geo->ix_topk == 2048 && geo->fp8_kv_cache);
  assert(geo->gdp_qk_heads == 24 && geo->gdp_v_heads == 24 && geo->gdp_qk_dim == 128 && geo->gdp_v_dim == 64);
  assert(geo->gdp_conv == 4 && geo->gdp_householder == 3);
  assert(geo->n_experts == 512 && geo->n_used == 10 && geo->latent_dim == 768 && geo->ff_exp == 4096);
  assert(geo->mtp_layers == 1 && geo->mtp_depth == 3 && !geo->mtp_fp8_kv);

  /* spot-check block kinds and quant types */
  assert(geo->is_gdp[0] && geo->ffn_kind[0] == M5_FFN_DENSE);
  assert(geo->is_gdp[2] && geo->ffn_kind[2] == M5_FFN_NONE);
  assert(!geo->is_gdp[3] && geo->ffn_kind[3] == M5_FFN_MOE);
  assert(w->layer[3].dsa.q->type == QTYPE_MXFP8);
  assert(w->layer[3].moe.exp_up->type == QTYPE_MXFP4);
  assert(w->layer[3].moe.exp_down->type == QTYPE_MXFP4);
  assert(w->mtp.linear->type == QTYPE_MXFP8);
  assert(w->mtp.moe.exp_up->type == QTYPE_MXFP4);

  /* expert units: (28 trunk + 1 MTP) * 512 = 14848 units, 2 parts each */
  const size_t nu = m5_weights_experts(w, NULL, NULL, 0);
  assert(nu == (size_t)(28 + 1) * 512);
  PoolUnit *units = calloc(nu, sizeof *units);
  int fds[16] = {10, 11, 12, 13, 14, 15, 16, 17};
  assert(units && m5_weights_experts(w, fds, units, nu) == nu);
  assert(units[0].n_parts == 2 && units[0].part[0].bytes > 0 && units[0].part[1].bytes > 0);
  assert(units[nu - 1].n_parts == 2 && units[nu - 1].part[0].bytes == units[0].part[0].bytes);
  free(units);

  m5_weights_destroy(w);
  gguf_destroy(g);
  printf("  live m5-nano GGUF (4 shards, 1011 tensors, %zu expert units) validated ok\n", nu);
}

int main(void)
{
  printf("[test_m5_weights] start\n");
  char err[OSMOS_ERR] = "";
  assert(m5_weights_create(NULL, err) == NULL && err[0] != 0);
  assert(m5_weights_experts(NULL, NULL, NULL, 0) == 0);
  m5_weights_destroy(NULL);
  check_synthetic_and_overlay();
  check_live_gguf();
  printf("[test_m5_weights] ok\n");
  return 0;
}
