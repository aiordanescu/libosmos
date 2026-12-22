/* DSpark drafter lifecycle (plan, tensor validation, resident load, scratch allocation, destroy) */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_draft_impl.h"
#include "lane.h"
#include "osmos/err.h"
#include "osmos/mem/hip_slots.h"

#define DRAFTER_READERS 4 /* the load's readers: the fetcher's (DESIGN.md) */

static uint64_t tensor_values(const DsparkTensor *t)
{
  uint64_t v = 1;
  for (uint32_t k = 0; k < t->n_dims; k++)
    v *= t->dims[k]; /* (dspark_index already checked product fits in uint64) */
  return v;
}

static const DsparkTensor *find_tensor(const DsparkIndex *ix, int b, const char *name)
{
  char full[DSPARK_NAME_MAX + 16];
  if (b >= 0)
    snprintf(full, sizeof full, "mtp.%d.%s", b, name);
  else
    snprintf(full, sizeof full, "%s", name);
  return dspark_tensor(ix, full);
}

static bool expect_mat(const DsparkIndex *ix, int b, const char *name, uint32_t want_type, uint64_t rows,
                       uint64_t cols, char *err)
{
  const DsparkTensor *t = find_tensor(ix, b, name);
  if (!t || t->n_dims != 2 || t->dims[0] != rows || t->dims[1] != cols ||
      (want_type != UINT32_MAX ? t->type != want_type : !(qtype_paths(t->type) & QTYPE_MV)))
    return osmos_fail(err, "dspark.json: %s missing or incompatible with model geometry/type", name);
  return true;
}

static bool expect_vec(const DsparkIndex *ix, int b, const char *name, bool allow_bf16, uint64_t want_vals, char *err)
{
  const DsparkTensor *t = find_tensor(ix, b, name);
  const bool type_ok = t && (t->type == QTYPE_F32 || (allow_bf16 && t->type == QTYPE_BF16));
  if (!type_ok || tensor_values(t) != want_vals)
    return osmos_fail(err, "dspark.json: %s missing or incompatible with model geometry/type", name);
  return true;
}

static const void *dev_of(Drafter *d, int b, const char *name, uint32_t *type, uint64_t *values)
{
  const DsparkTensor *t = find_tensor(d->ix, b, name);
  const void *p[POOL_PARTS];
  if (!t || !resident_dev(d->res, (size_t)(t - d->ix->t), p))
    return NULL;
  if (type)
    *type = t->type;
  if (values)
    *values = tensor_values(t);
  return p[0];
}

static const void *dev(Drafter *d, int b, const char *name, uint32_t *type) { return dev_of(d, b, name, type, NULL); }

/* a BF16 vector widened to F32 (an F32 one copied), into memory of its own */
static bool widen(Drafter *d, int b, const char *name, uint64_t n, float **out)
{
  uint32_t type = 0;
  uint64_t values = 0;
  const void *src = dev_of(d, b, name, &type, &values);
  if (!src || values != n || !fwd_alloc(&d->bufs, out, n * sizeof(float)))
    return false;
  return type == QTYPE_F32 ? fwd_copy(*out, src, n * sizeof(float)) : quant_dequant(type, src, n, *out, NULL);
}

static bool block(Drafter *d, int b)
{
  DBlock *k = &d->b[b];
  const uint32_t D = (uint32_t)d->f->g->n_embd, hd = (uint32_t)d->f->g->head_dim, ql = (uint32_t)d->f->g->q_lora;
  k->wq_a = dev(d, b, "attn.wq_a.weight", NULL), k->wq_b = dev(d, b, "attn.wq_b.weight", NULL);
  k->wkv = dev(d, b, "attn.wkv.weight", NULL), k->wo_b = dev(d, b, "attn.wo_b.weight", NULL);
  k->sh1 = dev(d, b, "ffn.shared_experts.w1.weight", NULL), k->sh3 = dev(d, b, "ffn.shared_experts.w3.weight", NULL);
  k->sh2 = dev(d, b, "ffn.shared_experts.w2.weight", NULL), k->gate = dev(d, b, "ffn.gate.weight", NULL);
  k->sink = dev(d, b, "attn.attn_sink", NULL), k->gate_bias = dev(d, b, "ffn.gate.bias", NULL);
  k->hca_fn = dev(d, b, "hc_attn_fn", NULL), k->hca_base = dev(d, b, "hc_attn_base", NULL);
  k->hca_scale = dev(d, b, "hc_attn_scale", NULL), k->hcf_fn = dev(d, b, "hc_ffn_fn", NULL);
  k->hcf_base = dev(d, b, "hc_ffn_base", NULL), k->hcf_scale = dev(d, b, "hc_ffn_scale", NULL);
  const bool wide = widen(d, b, "attn.q_norm.weight", ql, &k->q_norm) &&
                    widen(d, b, "attn.kv_norm.weight", hd, &k->kv_norm) &&
                    widen(d, b, "attn_norm.weight", D, &k->attn_norm) &&
                    widen(d, b, "ffn_norm.weight", D, &k->ffn_norm);
  const void *wo_a = dev(d, b, "attn.wo_a.weight", NULL);
  bool ok = k->wq_a && k->wq_b && k->wkv && k->wo_b && k->sh1 && k->sh3 && k->sh2 && k->gate && k->sink &&
            k->gate_bias && k->hca_fn && k->hca_base && k->hca_scale && k->hcf_fn && k->hcf_base && k->hcf_scale &&
            wide && wo_a;
  const void *host[3 * DRAFTER_EXPERTS];
  static const char *const role[3] = {"w1", "w3", "w2"};
  for (int r = 0; ok && r < 3; r++)
  {
    for (int e = 0; ok && e < DRAFTER_EXPERTS; e++)
    {
      char n[DSPARK_NAME_MAX];
      uint32_t type = 0;
      snprintf(n, sizeof n, "ffn.experts.%d.%s.weight", e, role[r]);
      ok = (host[(size_t)r * DRAFTER_EXPERTS + e] = dev(d, b, n, &type)) != NULL;
      if (ok && !d->ex_type)
        d->ex_type = type;
      ok = ok && type == d->ex_type && (qtype_paths(type) & QTYPE_MV);
    }
  }
  ok = ok && fwd_alloc(&d->bufs, &k->ex_tab, sizeof host) && fwd_put(k->ex_tab, host, sizeof host);
  for (int r = 0; ok && r < 3; r++)
    k->ex[r] = k->ex_tab + (size_t)r * DRAFTER_EXPERTS;
  const uint32_t G = (uint32_t)d->f->g->o_groups, OL = (uint32_t)d->f->g->o_lora;
  const uint32_t oin = (uint32_t)d->f->g->n_heads * hd / G;
  const void *oa[DRAFTER_ROWS * FWD_MAX_GROUPS];
  for (uint32_t t = 0; t < DRAFTER_ROWS; t++)
    for (uint32_t g = 0; g < G; g++)
      oa[t * G + g] = (const uint8_t *)wo_a + (uint64_t)g * OL * gguf_bytes(QTYPE_Q8_0, oin);
  return ok && fwd_alloc(&d->bufs, &k->oa_tab, DRAFTER_ROWS * G * sizeof *oa) &&
         fwd_put(k->oa_tab, oa, DRAFTER_ROWS * G * sizeof *oa);
}

static bool scratch(Drafter *d)
{
  const Geometry *g = d->f->g;
  const uint64_t T = DRAFTER_ROWS, B = DRAFTER_BLOCK, L = DRAFTER_LANES, D = g->n_embd, hc = g->hc, F = sizeof(float);
  const uint64_t HQ = (uint64_t)g->n_heads * g->head_dim, W = (uint64_t)g->window;
  const uint64_t FF = g->expert_ff, P = DRAFTER_LANE_PAIRS, V = g->n_vocab, hd = g->head_dim;
  const uint64_t X16 = (T + MM_TILE - 1) / MM_TILE * MM_TILE;
  uint64_t wide = D > (uint64_t)g->q_lora ? D : (uint64_t)g->q_lora;
  if (HQ > wide)
    wide = HQ;
  if ((uint64_t)g->o_groups * g->o_lora > wide)
    wide = (uint64_t)g->o_groups * g->o_lora;
  if (FF > wide)
    wide = FF;
  const bool need_q8 = !d->f->no_int8 && q8_takes(d->ex_type) && q8_enabled() &&
                       D % LANE_Q8_VALUES == 0 && FF % LANE_Q8_VALUES == 0;
  const bool need_hh = !need_q8 || !q8_experts_round_fused(d->ex_type, d->ex_type, (uint32_t)D, (uint32_t)FF, Q8_ACT_LANE);
  const GpuWant want[] = {
      {&d->h, T * hc * D * F},
      {&d->mid, T * hc * D * F},
      {&d->x, T * D * F},
      {&d->qa, T * g->q_lora * F},
      {&d->q, T * HQ * F},
      {&d->kv, T * hd * F},
      {&d->o, T * HQ * F},
      {&d->oa, T * g->o_groups * g->o_lora * F},
      {&d->y, T * D * F},
      {&d->xf, T * D * F},
      {&d->logits, T * DRAFTER_EXPERTS * F},
      {&d->rw, P * F},
      {&d->ga, P * FF * F},
      {&d->up, P * FF * F},
      {&d->ye, P * D * F},
      {&d->moe, T * D * F},
      {&d->sga, T * FF * F},
      {&d->sup, T * FF * F},
      {&d->shh, T * FF * F},
      {&d->sye, T * D * F},
      {&d->hcp, T * ((2 + hc) * hc + 1) * OPS_HC_PARTS * F},
      {&d->a_pre, T * hc * F},
      {&d->a_post, T * hc * F},
      {&d->a_comb, T * hc * hc * F},
      {&d->f_pre, T * hc * F},
      {&d->f_post, T * hc * F},
      {&d->f_comb, T * hc * hc * F},
      {&d->pre0, T * hc * F},
      {&d->att, OPS_ATTN_SCRATCH(T, g->n_heads, W + B) * F},
      {&d->xc, T * D * F},
      {&d->xn, T * D * F},
      {&d->vocab, T * V * F},
      {&d->mk, L * V * F},
      {&d->cat, L * (D + d->rank) * F},
      /* A4: drafter_seed clamps (to - from) to window W (128), never FWD_MAX_BATCH (2048) */
      {&d->main_x, W * D * F},
      {&d->kvs, W * hd * F},
      {&d->ridx, P * 4},
      {&d->sel, B * B * 4},
      {&d->n_sel, B * 4},
      {&d->pos_q, T * 4},
      {&d->pos_a, T * 4},
      {&d->ids, T * 4},
      {&d->pair, P * 4},
      {&d->tap_pos, W * 4},
      {&d->best_part, ops_argmax_margin_scratch((uint32_t)L)},
      {&d->tab, 3 * P * sizeof(void *)},
      {&d->x16, X16 * wide * 2},
      {&d->oa_cnt, FWD_MAX_GROUPS * 4},
  };
  const GpuWant qwant[] = {
      {&d->q_gidx, P * 4},
      {&d->q_sidx, P * 4},
      {&d->q_cnt, P * 4},
      {&d->q_xrow, P * 4},
      {&d->q_wsel, P * F},
      {&d->q_x, T * D},
      {&d->q_xd, T * (D / QTYPE_Q8_0_VALUES) * F},
      {&d->q_h, P * FF},
      {&d->q_hd, P * (FF / QTYPE_Q8_0_VALUES) * F},
  };
  if (!gpu_bufs_alloc(&d->bufs, d->bufs.ledger, want, sizeof want / sizeof *want) ||
      (need_hh && !fwd_alloc(&d->bufs, &d->hh, P * FF * F)) ||
      (need_q8 && !gpu_bufs_alloc(&d->bufs, d->bufs.ledger, qwant, sizeof qwant / sizeof *qwant)) ||
      !gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->cval_h, &d->cval, L * F) ||
      !gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->margin_h, &d->margin, L * F) ||
      !gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->best_h, &d->best, L * 4) ||
      !gpu_bufs_mapped_ptr(&d->bufs, d->bufs.ledger, &d->overflow_h, &d->overflow, 4))
    return false;
  for (uint32_t i = 0; i < DRAFTER_LANES; i++)
    if (hipEventCreateWithFlags(&d->tap_ev[i], hipEventDisableTiming) != hipSuccess)
      return false;
  int32_t sel[DRAFTER_BLOCK * DRAFTER_BLOCK] = {0}, n_sel[DRAFTER_BLOCK], pair[DRAFTER_LANE_PAIRS];
  float pre0[DRAFTER_ROWS * OPS_MAX_HC] = {0};
  for (uint32_t t = 0; t < B; t++)
  {
    n_sel[t] = (int32_t)B;
    for (uint32_t j = 0; j < B; j++)
      sel[t * B + j] = (int32_t)j;
  }
  for (uint32_t t = 0; t < T; t++)
    pre0[t * hc] = 1.0f;
  for (uint32_t m = 0; m < P; m++)
    pair[m] = (int32_t)m;
  const AttnCoreDesc ad = {.heads = g->n_heads,
                           .kv_heads = 1,
                           .dk = g->head_dim,
                           .dv = g->head_dim,
                           .k_rows = ATTN_ROWS_FP8,
                           .v_rows = ATTN_ROWS_FP8,
                           .s_rows = ATTN_ROWS_F32,
                           .max_sel = (uint32_t)B,
                           .window = (uint32_t)W,
                           .slots = (uint32_t)W,
                           .scaling = (float)(1.0 / sqrt((double)hd)),
                           .term = ATTN_TERM_NONE,
                           .sink = ATTN_SINK_HEAD,
                           .gate = ATTN_GATE_NONE,
                           .block = ATTN_BLOCK_HEADS,
                           .max_tokens = (uint32_t)B,
                           .max_keys = (uint32_t)W + (uint32_t)B};
  char aerr[OSMOS_ERR] = "";
  if (!(d->latent = attn_core_create(&ad, d->att, OPS_ATTN_SCRATCH(T, g->n_heads, W + B) * F, aerr)))
    return false;
  d->ovf = (OverflowFlag){d->overflow, 4, false, NULL};
  return fwd_put(d->sel, sel, sizeof sel) && fwd_put(d->n_sel, n_sel, sizeof n_sel) &&
         fwd_put(d->pair, pair, sizeof pair) && fwd_put(d->pre0, pre0, T * hc * F) &&
         fwd_pinned(&d->bufs, &d->pin, sizeof *d->pin) && overflow_reset(&d->ovf, aerr);
}

/* the trunk's layers the drafter taps: the model's GGUF's where it names them, else dspark.json's; both named, equal */
static bool targets(const Forward *f, const DsparkIndex *ix, bool *at, char *err)
{
  bool any = false, theirs[WEIGHTS_MAX_LAYERS] = {false};
  for (int l = 0; l < f->n_layers; l++)
    any |= (at[l] = f->g->dspark_target[l]);
  for (uint32_t i = 0; i < ix->n_targets; i++)
  {
    if (ix->targets[i] >= (uint32_t)f->n_layers)
      return osmos_fail(err, "dspark.json: a target layer past the model's");
    theirs[ix->targets[i]] = true;
  }
  if (any && ix->n_targets && memcmp(at, theirs, (size_t)f->n_layers * sizeof *at) != 0)
    return osmos_fail(err, "the model's DSpark target layers and dspark.json's differ");
  if (!any && !ix->n_targets)
    return osmos_fail(err, "no DSpark target layers: neither the model's GGUF nor dspark.json names them");
  if (!any)
    memcpy(at, theirs, (size_t)f->n_layers * sizeof *at);
  /* B8: taps cannot straddle f->dec (compaction changes row indices past dec) */
  if (f->dec >= 0)
  {
    bool pre = false, post = false;
    for (int l = 0; l < f->n_layers; l++)
      if (at[l])
        pre |= l <= f->dec, post |= l > f->dec;
    if (pre && post)
      return osmos_fail(err, "drafter target layers straddle the decoder boundary (layer %d)", f->dec);
  }
  return true;
}

static bool plan_tensors(const Forward *f, const DsparkIndex *ix, uint64_t n_tap, char *err)
{
  const Geometry *g = f->g;
  const uint64_t D = (uint64_t)g->n_embd, V = (uint64_t)g->n_vocab, hd = (uint64_t)g->head_dim;
  const uint64_t H = (uint64_t)g->n_heads, QL = (uint64_t)g->q_lora, FF = (uint64_t)g->expert_ff;
  const uint64_t G = (uint64_t)g->o_groups, OL = (uint64_t)g->o_lora, hc = (uint64_t)g->hc;
  if (!G || (H * hd) % G)
    return osmos_fail(err, "dspark: incompatible attention output group geometry");
  const uint64_t oin = H * hd / G;
  if (DRAFTER_NOISE >= g->n_vocab)
    return osmos_fail(err, "dspark: DRAFTER_NOISE (%d) outside vocabulary (%d)", DRAFTER_NOISE, g->n_vocab);
  const DsparkTensor *mk = find_tensor(ix, 2, "markov_head.embed.weight");
  if (!mk || mk->type != QTYPE_BF16 || mk->n_dims != 2 || mk->dims[0] != V || !mk->dims[1] || mk->dims[1] > UINT32_MAX)
    return osmos_fail(err, "dspark.json: markov_head.embed.weight missing or incompatible with vocabulary");
  const uint64_t rank = mk->dims[1];
  if (rank % 8 || (D + rank) % 8)
    return osmos_fail(err, "dspark.json: markov rank (%llu) incompatible with 8-element alignment",
                      (unsigned long long)rank);
  const DsparkTensor *mp = find_tensor(ix, 0, "main_proj.weight");
  if (!mp || mp->n_dims != 2 || !n_tap || mp->dims[1] != n_tap * D || mp->dims[0] != D ||
      !(qtype_paths(mp->type) & QTYPE_MV))
    return osmos_fail(err, "a drafter whose taps are not the model's target layers'");
  if (!expect_mat(ix, 2, "markov_head.head.weight", QTYPE_BF16, V, rank, err) ||
      !expect_vec(ix, 0, "main_norm.weight", true, D, err) ||
      !expect_vec(ix, 2, "norm.weight", true, D, err) ||
      !expect_vec(ix, 2, "confidence_head.proj.weight", true, D + rank, err))
    return false;
  uint32_t ex_type = 0;
  static const char *const role[3] = {"w1", "w3", "w2"};
  for (int b = 0; b < DRAFTER_BLOCKS; b++)
  {
    if (!expect_mat(ix, b, "attn.wq_a.weight", QTYPE_Q8_0, QL, D, err) ||
        !expect_mat(ix, b, "attn.wq_b.weight", QTYPE_Q8_0, H * hd, QL, err) ||
        !expect_mat(ix, b, "attn.wkv.weight", QTYPE_Q8_0, hd, D, err) ||
        !expect_mat(ix, b, "attn.wo_a.weight", QTYPE_Q8_0, G * OL, oin, err) ||
        !expect_mat(ix, b, "attn.wo_b.weight", QTYPE_Q8_0, D, G * OL, err) ||
        !expect_mat(ix, b, "ffn.shared_experts.w1.weight", QTYPE_Q8_0, FF, D, err) ||
        !expect_mat(ix, b, "ffn.shared_experts.w3.weight", QTYPE_Q8_0, FF, D, err) ||
        !expect_mat(ix, b, "ffn.shared_experts.w2.weight", QTYPE_Q8_0, D, FF, err) ||
        !expect_mat(ix, b, "ffn.gate.weight", QTYPE_BF16, DRAFTER_EXPERTS, D, err) ||
        !expect_vec(ix, b, "attn.attn_sink", false, H, err) ||
        !expect_vec(ix, b, "ffn.gate.bias", false, DRAFTER_EXPERTS, err) ||
        !expect_vec(ix, b, "hc_attn_fn", false, (2 + hc) * hc * hc * D, err) ||
        !expect_vec(ix, b, "hc_attn_base", false, (2 + hc) * hc, err) ||
        !expect_vec(ix, b, "hc_attn_scale", false, 3, err) ||
        !expect_vec(ix, b, "hc_ffn_fn", false, (2 + hc) * hc * hc * D, err) ||
        !expect_vec(ix, b, "hc_ffn_base", false, (2 + hc) * hc, err) ||
        !expect_vec(ix, b, "hc_ffn_scale", false, 3, err) ||
        !expect_vec(ix, b, "attn.q_norm.weight", true, QL, err) ||
        !expect_vec(ix, b, "attn.kv_norm.weight", true, hd, err) ||
        !expect_vec(ix, b, "attn_norm.weight", true, D, err) ||
        !expect_vec(ix, b, "ffn_norm.weight", true, D, err))
      return false;
    for (int r = 0; r < 3; r++)
    {
      const uint64_t er = r < 2 ? FF : D, ec = r < 2 ? D : FF;
      for (int e = 0; e < DRAFTER_EXPERTS; e++)
      {
        char n[DSPARK_NAME_MAX];
        snprintf(n, sizeof n, "ffn.experts.%d.%s.weight", e, role[r]);
        const DsparkTensor *t = find_tensor(ix, b, n);
        if (!t || t->n_dims != 2 || t->dims[0] != er || t->dims[1] != ec || !(qtype_paths(t->type) & QTYPE_MV))
          return osmos_fail(err, "dspark.json: expert tensor %s missing or incompatible", n);
        if (!ex_type)
          ex_type = t->type;
        else if (t->type != ex_type)
          return osmos_fail(err, "dspark.json: drafter experts have mixed quant types");
      }
    }
  }
  return true;
}

bool fwd_drafter_plan(const Forward *f, const char *dir, DsparkIndex **ix, bool *at, char *err)
{
  char xerr[OSMOS_ERR] = "";
  if (!(*ix = dspark_index(dir, xerr)))
    return osmos_fail(err, "%s", xerr);
  bool ok = targets(f, *ix, at, err);
  uint64_t n_tap = 0;
  for (int l = 0; ok && l < f->n_layers; l++)
    n_tap += at[l];
  ok = ok && plan_tensors(f, *ix, n_tap, err);
  if (!ok)
    dspark_index_destroy(*ix), *ix = NULL;
  return ok;
}

Drafter *fwd_drafter_make(Forward *f, DsparkIndex *ix, char *err)
{
  Drafter *d = calloc(1, sizeof *d);
  if (!d)
    return dspark_index_destroy(ix), osmos_fail(err, "out of memory (the drafter)"), NULL;
  d->f = f, d->fd = -1, d->bufs.ledger = f->ledger, d->ix = ix;
  char perr[OSMOS_ERR] = "";
  bool ok = (d->fd = open(d->ix->bin, O_RDONLY)) >= 0 || osmos_fail(err, "dspark.bin could not be opened");
  PoolUnit *u = ok ? calloc(d->ix->n, sizeof *u) : NULL;
  ok = ok && (u || osmos_fail(err, "out of memory"));
  for (uint32_t i = 0; ok && i < d->ix->n; i++)
    u[i] = (PoolUnit){.part = {{d->fd, d->ix->t[i].offset, d->ix->t[i].bytes}}, .n_parts = 1};
  if (ok && ledger_is_discrete(f->ledger))
    ok = (d->res = resident_create_upload(u, d->ix->n, fwd_vram_slots(f->ledger), fwd_vram_upload, DRAFTER_READERS,
                                          perr)) != NULL ||
         osmos_fail(err, "%s", perr);
  else
    ok = ok && (((d->slots = hip_slots_create(f->ledger, perr)) &&
                 (d->res = resident_create(u, d->ix->n, hip_slots(d->slots), DRAFTER_READERS, perr))) ||
                osmos_fail(err, "%s", perr));
  free(u);
  const DsparkTensor *mk = ok ? find_tensor(d->ix, 2, "markov_head.embed.weight") : NULL;
  const DsparkTensor *mp = ok ? find_tensor(d->ix, 0, "main_proj.weight") : NULL;
  ok = ok && ((mk && mk->n_dims == 2 && mp && mp->n_dims == 2 && f->taps) ||
              osmos_fail(err, "the drafter's taps not planned (fwd_drafter_plan)"));
  if (ok)
  {
    d->rank = (uint32_t)mk->dims[1];
    d->main_proj = dev(d, 0, "main_proj.weight", &d->main_type);
    d->mk_embed = dev(d, 2, "markov_head.embed.weight", NULL);
    d->mk_head = dev(d, 2, "markov_head.head.weight", NULL);
    const bool wide = widen(d, 0, "main_norm.weight", f->g->n_embd, &d->main_norm) &&
                      widen(d, 2, "norm.weight", f->g->n_embd, &d->norm) &&
                      widen(d, 2, "confidence_head.proj.weight", (uint64_t)f->g->n_embd + d->rank, &d->conf_w);
    ok = (d->main_proj && d->mk_embed && d->mk_head && wide) || osmos_fail(err, "a drafter without its heads");
  }
  for (int b = 0; ok && b < DRAFTER_BLOCKS; b++)
    ok = block(d, b) ||
         osmos_fail(err, "a drafter block's weights missing, its experts of mixed types or of a type the matvec "
                         "does not take, or GPU memory refused");
  ok = ok && (scratch(d) || osmos_fail(err, "GPU memory refused"));
  if (!ok)
  {
    fwd_drafter_destroy(d);
    return NULL;
  }
  return d;
}

uint64_t fwd_drafter_bytes(const Drafter *d) { return d ? d->bufs.bytes + resident_bytes(d->res) : 0; }

void fwd_drafter_destroy(Drafter *d)
{
  if (!d)
    return;
  /* B12: drain any async widen()/copy kernels before freeing device/resident memory */
  (void)hipDeviceSynchronize();
  for (uint32_t i = 0; i < DRAFTER_LANES; i++)
    if (d->tap_ev[i])
      (void)hipEventDestroy(d->tap_ev[i]), d->tap_ev[i] = NULL;
  attn_core_destroy(d->latent);
  gpu_bufs_free(&d->bufs);
  resident_destroy(d->res);
  hip_slots_destroy(d->slots);
  if (d->fd >= 0)
    close(d->fd);
  dspark_index_destroy(d->ix);
  free(d);
}
