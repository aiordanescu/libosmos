/* Muse-Glimmer-1.5 ViT-G/14 GPU encoder path (src/vision/hip_vision_impl.h):
   50-layer ViT with separate Q/K/V (Q4_1/Q8_0/BF16), adjacent-pair 2-D RoPE, sparse 32x32 block-diagonal window
   attention (global every 4th + last layer), channel-outer 2x2 pixel shuffle, and 3-layer GELU_ERF projector MLP */
#include <math.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "hip_vision_impl.h"
#include "osmos/err_hip.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/vit_ops.h"
#include "osmos/model/qtype.h"
#include "osmos/vision/muse.h"

#define RUN(call, what) (ok = ok && ((call) || osmos_fail(err, "%s: not launched", what)))

static uint32_t muse_down_cols(const OsmosVision *v, const GgufTensor *down_w)
{
  return down_w->type == QTYPE_BF16 ? v->ffp : v->s.n_ff;
}

static bool check_mat(const GgufTensor *t, uint32_t rows, uint32_t cols, char *err)
{
  if (!mm_fits(t->type, rows, cols))
    return osmos_fail(err, "%s: %u x %u (type %u), a shape the matmul does not tile", t->name, rows, cols, t->type);
  return true;
}

bool vision_muse_shapes(const OsmosVision *v, const Mmproj *m, char *err)
{
  const MmprojShape *s = &v->s;
  const uint32_t e = s->n_embd, ff = s->n_ff, wide = 4u * e, mid = s->mm_mid;
  for (uint32_t i = 0; i < s->n_layer; i++)
  {
    const MmprojLayer *L = &m->layer[i];
    const uint32_t dc = muse_down_cols(v, L->down_w);
    if (!check_mat(L->q_w, e, e, err) || !check_mat(L->k_w, e, e, err) || !check_mat(L->v_w, e, e, err) ||
        !check_mat(L->out_w, e, e, err) || !check_mat(L->up_w, ff, e, err) || !check_mat(L->down_w, e, dc, err))
      return false;
  }
  return check_mat(m->fc1_w, mid, wide, err) && check_mat(m->fc1b_w, mid, mid, err) &&
         check_mat(m->fc2_w, s->proj_dim, mid, err);
}

uint64_t vision_muse_weight_bytes(const OsmosVision *v, const Mmproj *m)
{
  uint64_t total = 0;
  const uint64_t top[] = {gguf_values(m->patch_w0) * VISION_F, m->pos->bytes, m->pre_w->bytes, m->pre_b->bytes,
                          m->post_w->bytes, m->post_b->bytes, m->fc1_w->bytes, m->fc1b_w->bytes, m->fc2_w->bytes};
  for (size_t i = 0; i < sizeof top / sizeof *top; i++)
    total += top[i] + GPU_BUFS_PAD;
  for (uint32_t i = 0; i < v->s.n_layer; i++)
  {
    const MmprojLayer *L = &m->layer[i];
    const uint64_t down_b = L->down_w->type == QTYPE_BF16 && v->ffp != v->s.n_ff
                                ? (uint64_t)v->s.n_embd * v->ffp * 2u
                                : L->down_w->bytes;
    const uint64_t lay[] = {L->ln1_w->bytes, L->ln1_b->bytes, L->q_w->bytes,  L->q_b->bytes,  L->k_w->bytes,
                            L->k_b->bytes,   L->v_w->bytes,   L->v_b->bytes,  L->out_w->bytes, L->out_b->bytes,
                            L->ln2_w->bytes, L->ln2_b->bytes, L->up_w->bytes, L->up_b->bytes,  down_b,
                            L->down_b->bytes};
    for (size_t k = 0; k < sizeof lay / sizeof *lay; k++)
      total += lay[k] + GPU_BUFS_PAD;
  }
  return total;
}

bool vision_muse_upload(OsmosVision *v, const Mmproj *m, const int *fds, uint8_t *tmp, char *err)
{
  bool ok = (m->patch_w1 ? vision_upload_patch(v, m, fds, (float *)tmp, err)
                         : vision_upload(v, fds, m->patch_w0, &v->patch_w, tmp, err)) &&
            vision_upload(v, fds, m->pos, &v->pos, tmp, err) &&
            vision_upload(v, fds, m->pre_w, &v->pre_w, tmp, err) &&
            vision_upload(v, fds, m->pre_b, &v->pre_b, tmp, err) &&
            vision_upload(v, fds, m->post_w, &v->post_w, tmp, err) &&
            vision_upload(v, fds, m->post_b, &v->post_b, tmp, err) &&
            vision_upload(v, fds, m->fc1_w, &v->fc1_w, tmp, err) &&
            vision_upload(v, fds, m->fc1b_w, &v->fc1b_w, tmp, err) &&
            vision_upload(v, fds, m->fc2_w, &v->fc2_w, tmp, err);
  v->fc1_type = m->fc1_w->type, v->fc1b_type = m->fc1b_w->type, v->fc2_type = m->fc2_w->type;
  for (uint32_t i = 0; ok && i < v->s.n_layer; i++)
  {
    const MmprojLayer *s = &m->layer[i];
    VitLayer *d = &v->layer[i];
    d->q_type = s->q_w->type, d->k_type = s->k_w->type, d->v_type = s->v_w->type;
    d->out_type = s->out_w->type, d->up_type = s->up_w->type, d->down_type = s->down_w->type;
    d->down_cols = muse_down_cols(v, s->down_w);
    const bool pad_down = s->down_w->type == QTYPE_BF16 && v->ffp != v->s.n_ff;
    ok = vision_upload(v, fds, s->ln1_w, &d->ln1_w, tmp, err) &&
         vision_upload(v, fds, s->ln1_b, &d->ln1_b, tmp, err) &&
         vision_upload(v, fds, s->q_w, &d->q_w, tmp, err) && vision_upload(v, fds, s->q_b, &d->q_b, tmp, err) &&
         vision_upload(v, fds, s->k_w, &d->k_w, tmp, err) && vision_upload(v, fds, s->k_b, &d->k_b, tmp, err) &&
         vision_upload(v, fds, s->v_w, &d->v_w, tmp, err) && vision_upload(v, fds, s->v_b, &d->v_b, tmp, err) &&
         vision_upload(v, fds, s->out_w, &d->out_w, tmp, err) &&
         vision_upload(v, fds, s->out_b, &d->out_b, tmp, err) &&
         vision_upload(v, fds, s->ln2_w, &d->ln2_w, tmp, err) &&
         vision_upload(v, fds, s->ln2_b, &d->ln2_b, tmp, err) &&
         vision_upload(v, fds, s->up_w, &d->up_w, tmp, err) && vision_upload(v, fds, s->up_b, &d->up_b, tmp, err) &&
         (pad_down ? vision_upload_down(v, fds, s->down_w, &d->down_w, tmp, err)
                   : vision_upload(v, fds, s->down_w, &d->down_w, tmp, err)) &&
         vision_upload(v, fds, s->down_b, &d->down_b, tmp, err);
  }
  return ok;
}

static bool block_muse(OsmosVision *v, const VitLayer *L, uint32_t layer_idx, uint32_t n, char *err)
{
  const MmprojShape *s = &v->s;
  const uint32_t e = s->n_embd, ff = s->n_ff, n_pad = vision_whole(n, VIT_QUERIES);
  const float scale = 1.0f / sqrtf((float)s->head_dim);
  const int32_t *rpos_w = v->muse_idx, *rpos_h = rpos_w + n;
  const int32_t *win_lo = rpos_h + n, *win_hi = win_lo + n;
  float *q_buf = v->t, *k_buf = q_buf + (uint64_t)n * e, *v_buf = k_buf + (uint64_t)n * e;
  bool ok = true;

  RUN(vit_layernorm(v->h, n, e, L->ln1_w, L->ln1_b, s->eps, NULL, v->x16, 1, v->overflow, v->stream), "ln1");
  if (L->q_type == L->k_type)
    RUN(mm_tokens_x16(L->q_type, L->q_w, e, q_buf, e, L->k_w, e, k_buf, e, e, v->x16, n, v->stream), "attn_qk");
  else
  {
    RUN(mm_tokens_x16(L->q_type, L->q_w, e, q_buf, e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "attn_q");
    RUN(mm_tokens_x16(L->k_type, L->k_w, e, k_buf, e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "attn_k");
  }
  RUN(mm_tokens_x16(L->v_type, L->v_w, e, v_buf, e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "attn_v");
  RUN(vit_qkv_rope_muse(q_buf, k_buf, v_buf, L->q_b, L->k_b, L->v_b, n, n_pad, s->n_head, s->head_dim, rpos_w, rpos_h,
                        v->cos_t, v->sin_t, v->q16, v->k16, v->vt16, v->overflow, v->stream),
      "rope_muse");
  const bool is_global = (layer_idx + 1u == s->n_layer) || ((layer_idx + 1u) % 4u == 0u);
  if (is_global)
    RUN(vit_attn(v->q16, v->k16, v->vt16, n, n_pad, s->n_head, s->head_dim, scale, v->x16, v->overflow, v->stream),
        "attn_global");
  else
    RUN(vit_attn_windows(v->q16, v->k16, v->vt16, n, n_pad, s->n_head, s->head_dim, scale, win_lo, win_hi, v->x16,
                         v->overflow, v->stream),
        "attn_window");
  RUN(mm_tokens_x16(L->out_type, L->out_w, e, v->a, e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "attn_out");
  RUN(vit_residual(v->h, v->a, NULL, L->out_b, NULL, n, e, v->stream), "attn_residual");

  RUN(vit_layernorm(v->h, n, e, L->ln2_w, L->ln2_b, s->eps, NULL, v->x16, 1, v->overflow, v->stream), "ln2");
  RUN(mm_tokens_x16(L->up_type, L->up_w, ff, v->t, ff, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "ffn_up");
  RUN(vit_bias_act(v->t, n, ff, ff, L->up_b, VIT_GELU_ERF, v->x16, v->x16_lo, L->down_cols, v->overflow, v->stream),
      "ffn_gelu");
  RUN(mm_tokens_x16(L->down_type, L->down_w, e, v->a, e, NULL, 0, NULL, 0, L->down_cols, v->x16, n, v->stream),
      "ffn_down_hi");
  RUN(mm_tokens_x16(L->down_type, L->down_w, e, v->t, e, NULL, 0, NULL, 0, L->down_cols, v->x16_lo, n, v->stream),
      "ffn_down_lo");
  RUN(vit_residual(v->h, v->a, v->t, L->down_b, NULL, n, e, v->stream), "ffn_residual");
  return ok;
}

bool vision_muse_encode(OsmosVision *v, uint32_t gh, uint32_t gw, const OsmosVisionTaps *taps, char *err)
{
  const MmprojShape *s = &v->s;
  const uint32_t n = gh * gw, mg = s->merge, e = s->n_embd, wide = mg * mg * e, mid = s->mm_mid;
  const uint32_t m = (gh / mg) * (gw / mg);
  const uint64_t k = 3ull * s->patch * s->patch, px = (uint64_t)n * k * VISION_F;
  uint8_t *p = v->pin;
  int32_t *ptaps = (int32_t *)(p + px);
  float *pwt = (float *)(p + px + (uint64_t)n * 16u);
  int32_t *pmuse = (int32_t *)(p + px + (uint64_t)n * 32u);
  int32_t *psp = pmuse + 5ull * n;
  int32_t *prw = pmuse, *prh = prw + n, *pwlo = prh + n, *pwhi = pwlo + n, *pinv = pwhi + n;

  muse_sp_perm(gh, gw, s->pos_side, psp, pinv, prw, prh, pwlo, pwhi);
  muse_pos_taps(gh, gw, s->pos_side, psp, ptaps, pwt);

  bool ok = osmos_hip(hipMemcpyAsync(v->taps, ptaps, (uint64_t)n * 16u, hipMemcpyHostToDevice, v->stream), err,
                      "the position taps") &&
            osmos_hip(hipMemcpyAsync(v->wts, pwt, (uint64_t)n * 16u, hipMemcpyHostToDevice, v->stream), err,
                      "the position weights") &&
            osmos_hip(hipMemcpyAsync(v->muse_idx, pmuse, (uint64_t)n * 20u, hipMemcpyHostToDevice, v->stream), err,
                      "the window indices");
  RUN(vit_patch_embed(v->px, n, (uint32_t)k, v->patch_w, NULL, e, v->taps, v->wts, v->pos, v->a, v->stream),
      "patch embedding");
  RUN(vit_layernorm(v->a, n, e, v->pre_w, v->pre_b, s->eps, v->h, NULL, 1, v->overflow, v->stream), "pre_ln");
  ok = ok && vision_tap(v, taps ? taps->embed : NULL, v->h, (uint64_t)n * e * VISION_F, err);

  for (uint32_t i = 0; ok && i < s->n_layer; i++)
  {
    ok = block_muse(v, &v->layer[i], i, n, err);
    ok = ok && vision_tap(v, taps && i == 0 ? taps->block_first : NULL, v->h, (uint64_t)n * e * VISION_F, err) &&
         vision_tap(v, taps && i + 1u == s->n_layer ? taps->block_last : NULL, v->h, (uint64_t)n * e * VISION_F, err) &&
         vision_tap(v, taps && taps->blocks ? taps->blocks + (uint64_t)i * n * e : NULL, v->h,
                    (uint64_t)n * e * VISION_F, err);
  }
  RUN(vit_layernorm(v->h, n, e, v->post_w, v->post_b, s->eps, v->a, NULL, 1, v->overflow, v->stream), "post_ln");
  ok = ok && vision_tap(v, taps ? taps->post_ln : NULL, v->a, (uint64_t)n * e * VISION_F, err);

  const int32_t *inv_perm = v->muse_idx + 4ull * n;
  RUN(vit_muse_shuffle(v->a, inv_perm, gh, gw, mg, e, v->x16, v->overflow, v->stream), "pixel_shuffle");
  RUN(mm_tokens_x16(v->fc1_type, v->fc1_w, mid, v->t, mid, NULL, 0, NULL, 0, wide, v->x16, m, v->stream), "mm.0");
  RUN(vit_bias_act(v->t, m, mid, mid, NULL, VIT_GELU_ERF, v->x16, NULL, mid, v->overflow, v->stream), "mm.0_gelu");
  RUN(mm_tokens_x16(v->fc1b_type, v->fc1b_w, mid, v->t, mid, NULL, 0, NULL, 0, mid, v->x16, m, v->stream), "mm.1");
  RUN(vit_bias_act(v->t, m, mid, mid, NULL, VIT_GELU_ERF, v->x16, NULL, mid, v->overflow, v->stream), "mm.1_gelu");
  RUN(mm_tokens_x16(v->fc2_type, v->fc2_w, s->proj_dim, v->out, s->proj_dim, NULL, 0, NULL, 0, mid, v->x16, m,
                    v->stream),
      "mm.2");
  return ok;
}
