#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_draft_impl.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/qtype.h"
#include "osmos/mem/hip_slots.h"
#include "osmos/run/draft.h"
#include "osmos/err.h"

/* the drafter: its weights in GPU memory of their own, its rings from the trunk's taps, a round's head (hip_ds4_draft.c)
   behind its blocks (hip_ds4_draft_round.c) */

#define DRAFTER_READERS 4 /* the load's readers: the fetcher's (DESIGN.md) */


/* a tensor's device bytes, by name (b >= 0: "mtp.b." + name); NULL if it has none */
static const void *dev_of(Drafter *d, int b, const char *name, uint32_t *type, uint64_t *values);

static const void *dev(Drafter *d, int b, const char *name, uint32_t *type) { return dev_of(d, b, name, type, NULL); }

static const void *dev_of(Drafter *d, int b, const char *name, uint32_t *type, uint64_t *values)
{
  char full[DSPARK_NAME_MAX];
  if (b >= 0)
    snprintf(full, sizeof full, "mtp.%d.%s", b, name);
  else
    snprintf(full, sizeof full, "%s", name);
  const DsparkTensor *t = dspark_tensor(d->ix, full);
  const void *p[POOL_PARTS];
  if (!t || !resident_dev(d->res, (size_t)(t - d->ix->t), p))
    return NULL;
  if (type)
    *type = t->type;
  if (values)
  {
    *values = 1;
    for (uint32_t k = 0; k < t->n_dims; k++)
      *values *= t->dims[k]; /* (dspark_index: their product checked against its bytes, not past 64 bits) */
  }
  return p[0];
}

/* a BF16 vector widened to F32 (an F32 one copied), into memory of its own */
static bool widen(Drafter *d, int b, const char *name, uint64_t n, float **out)
{
  uint32_t type = 0;
  uint64_t values = 0;
  const void *src = dev_of(d, b, name, &type, &values);
  if (!src || values != n || !fwd_alloc(&d->bufs, out, n * sizeof(float))) /* its n values, no fewer */
    return false;
  return type == 0 ? fwd_copy(*out, src, n * sizeof(float)) : quant_dequant(type, src, n, *out, NULL);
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
  bool wide = widen(d, b, "attn.q_norm.weight", ql, &k->q_norm) && widen(d, b, "attn.kv_norm.weight", hd, &k->kv_norm) &&
              widen(d, b, "attn_norm.weight", D, &k->attn_norm) && widen(d, b, "ffn_norm.weight", D, &k->ffn_norm);
  const void *wo_a = dev(d, b, "attn.wo_a.weight", NULL);
  bool ok = k->wq_a && k->wq_b && k->wkv && k->wo_b && k->sh1 && k->sh3 && k->sh2 && k->gate && k->sink &&
            k->gate_bias && k->hca_fn && k->hca_base && k->hca_scale && k->hcf_fn && k->hcf_base && k->hcf_scale &&
            wide && wo_a; /* (a widen that failed partway: its buffer made, its values not - refused) */
  /* the experts' tables ([3][DRAFTER_EXPERTS] contiguous for route_tok), and wo_a's groups a row */
  const void *host[3 * DRAFTER_EXPERTS];
  static const char *role[3] = {"w1", "w3", "w2"};
  for (int r = 0; ok && r < 3; r++)
  {
    for (int e = 0; ok && e < DRAFTER_EXPERTS; e++)
    {
      char n[DSPARK_NAME_MAX];
      uint32_t type = 0;
      snprintf(n, sizeof n, "ffn.experts.%d.%s.weight", e, role[r]);
      ok = (host[(size_t)r * DRAFTER_EXPERTS + e] = dev(d, b, n, &type)) != NULL;
      if (ok && !d->ex_type) /* the first expert's type: every one's (one matvec a role) */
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
      oa[t * G + g] = (const uint8_t *)wo_a + (uint64_t)g * OL * gguf_bytes(DRAFTER_Q8_0, oin);
  return ok && fwd_alloc(&d->bufs, &k->oa_tab, DRAFTER_ROWS * G * sizeof *oa) &&
         fwd_put(k->oa_tab, oa, DRAFTER_ROWS * G * sizeof *oa);
}

static bool scratch(Drafter *d)
{
  const Geometry *g = d->f->g;
  const uint64_t T = DRAFTER_ROWS, B = DRAFTER_BLOCK, L = DRAFTER_LANES, D = g->n_embd, hc = g->hc, F = sizeof(float);
  const uint64_t HQ = (uint64_t)g->n_heads * g->head_dim;
  const uint64_t FF = g->expert_ff, P = DRAFTER_LANE_PAIRS, V = g->n_vocab, hd = g->head_dim;
  const uint64_t X16 = (T + MM_TILE - 1) / MM_TILE * MM_TILE;
  uint64_t wide = D > (uint64_t)g->q_lora ? D : (uint64_t)g->q_lora;
  if (HQ > wide) wide = HQ;
  if ((uint64_t)g->o_groups * g->o_lora > wide) wide = (uint64_t)g->o_groups * g->o_lora;
  if (FF > wide) wide = FF;
  struct
  {
    void *p;
    uint64_t bytes;
  } want[] = {
      {&d->h, T * hc * D * F}, {&d->mid, T * hc * D * F}, {&d->x, T * D * F}, {&d->qa, T * g->q_lora * F},
      {&d->q, T * HQ * F}, {&d->kv, T * hd * F}, {&d->o, T * HQ * F}, {&d->oa, T * g->o_groups * g->o_lora * F},
      {&d->y, T * D * F}, {&d->xf, T * D * F}, {&d->logits, T * DRAFTER_EXPERTS * F}, {&d->rw, P * F},
      {&d->ga, P * FF * F}, {&d->up, P * FF * F}, {&d->hh, P * FF * F}, {&d->ye, P * D * F}, {&d->moe, T * D * F},
      {&d->sga, T * FF * F}, {&d->sup, T * FF * F}, {&d->shh, T * FF * F}, {&d->sye, T * D * F},
      {&d->hcp, T * ((2 + hc) * hc + 1) * OPS_HC_PARTS * F}, {&d->a_pre, T * hc * F}, {&d->a_post, T * hc * F},
      {&d->a_comb, T * hc * hc * F}, {&d->f_pre, T * hc * F}, {&d->f_post, T * hc * F},
      {&d->f_comb, T * hc * hc * F}, {&d->pre0, T * hc * F},
      {&d->att, OPS_ATTN_SCRATCH(T, g->n_heads, (uint64_t)g->window + B) * F}, {&d->xc, T * D * F},
      {&d->xn, T * D * F}, {&d->vocab, T * V * F}, {&d->mk, L * V * F}, {&d->cat, L * (D + d->rank) * F},
      {&d->cval, L * F}, {&d->main_x, (uint64_t)FWD_MAX_BATCH * D * F}, {&d->kvs, (uint64_t)FWD_MAX_BATCH * hd * F},
      {&d->kvs_p, (uint64_t)FWD_MAX_BATCH * kv_row_bytes(KV_FP8, hd)},
      {&d->ridx, P * 4}, {&d->sel, B * OPS_MAX_SELECT * 4}, {&d->n_sel, B * 4}, {&d->pos_q, T * 4},
      {&d->pos_a, T * 4}, {&d->ids, T * 4}, {&d->pair, P * 4}, {&d->tap_pos, FWD_MAX_BATCH * 4}, {&d->best, L * 4},
      {&d->best_part, ops_argmax_scratch((uint32_t)L)},
      {&d->tab, 3 * P * sizeof(void *)},
      {&d->x16, X16 * wide * 2}, {&d->overflow, 4}, {&d->oa_cnt, FWD_MAX_GROUPS * 4},
      {&d->q_gidx, P * 4}, {&d->q_sidx, P * 4}, {&d->q_cnt, P * 4}, {&d->q_xrow, P * 4},
      {&d->q_wsel, P * F}, {&d->q_x, T * D}, {&d->q_xd, T * (D / 32) * F},
      {&d->q_h, P * FF}, {&d->q_hd, P * (FF / 32) * F},
  };
  for (size_t i = 0; i < sizeof want / sizeof *want; i++)
    if (!fwd_alloc(&d->bufs, want[i].p, want[i].bytes))
      return false;
  /* constant: a block's own rows every row's selected keys (no causal mask in a block; a lane's attention its
     block's), each pair its own row in the routed sum, the first block's pre one-hot on stream 0 */
  int32_t sel[DRAFTER_BLOCK * OPS_MAX_SELECT] = {0}, n_sel[DRAFTER_BLOCK], pair[DRAFTER_LANE_PAIRS];
  float pre0[DRAFTER_ROWS * OPS_MAX_HC] = {0};
  for (uint32_t t = 0; t < B; t++)
  {
    n_sel[t] = (int32_t)B;
    for (uint32_t j = 0; j < B; j++)
      sel[t * OPS_MAX_SELECT + j] = (int32_t)j;
  }
  for (uint32_t t = 0; t < T; t++)
    pre0[t * hc] = 1.0f;
  for (uint32_t m = 0; m < P; m++)
    pair[m] = (int32_t)m;
  const uint32_t W = (uint32_t)g->window;
  const AttnCoreDesc ad = {.heads = g->n_heads, .kv_heads = 1, .dk = g->head_dim, .dv = g->head_dim,
                           .k_rows = ATTN_ROWS_FP8, .v_rows = ATTN_ROWS_FP8, .s_rows = ATTN_ROWS_F32, .max_sel = (uint32_t)B,
                           .window = W, .slots = W, .scaling = (float)(1.0 / sqrt((double)hd)), .term = ATTN_TERM_NONE,
                           .sink = ATTN_SINK_HEAD, .gate = ATTN_GATE_NONE, .block = ATTN_BLOCK_HEADS,
                           .max_tokens = (uint32_t)B, .max_keys = W + (uint32_t)B};
  char aerr[OSMOS_ERR];
  if (!(d->latent = attn_core_create(&ad, d->att, OPS_ATTN_SCRATCH(T, g->n_heads, (uint64_t)W + B) * F, aerr)))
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
  return true;
}

bool fwd_drafter_plan(const Forward *f, const char *dir, DsparkIndex **ix, bool *at, char *err)
{
  char xerr[OSMOS_ERR] = "";
  if (!(*ix = dspark_index(dir, xerr)))
    return osmos_fail(err, "%s", xerr);
  const DsparkTensor *mk = dspark_tensor(*ix, "mtp.2.markov_head.embed.weight");
  const DsparkTensor *mp = dspark_tensor(*ix, "mtp.0.main_proj.weight");
  bool ok = targets(f, *ix, at, err);
  uint64_t n_tap = 0;
  for (int l = 0; ok && l < f->n_layers; l++)
    n_tap += at[l];
  ok = ok && ((mk && mk->n_dims == 2 && mp && mp->n_dims == 2 && n_tap && mp->dims[1] == n_tap * f->g->n_embd) ||
              osmos_fail(err, "a drafter whose taps are not the model's target layers'"));
  if (!ok)
    dspark_index_destroy(*ix), *ix = NULL;
  return ok;
}

Drafter *fwd_drafter_make(Forward *f, DsparkIndex *ix, char *err)
{
  Drafter *d = calloc(1, sizeof *d);
  if (!d)
    return dspark_index_destroy(ix), osmos_fail(err, "out of memory (the drafter)"), NULL;
  d->f = f, d->fd = -1, d->bufs.ledger = f->ledger, d->ix = ix; /* (its plan's: the taps f's already) */
  char perr[OSMOS_ERR] = "";
  bool ok = (d->fd = open(d->ix->bin, O_RDONLY)) >= 0 || osmos_fail(err, "dspark.bin could not be opened");
  PoolUnit *u = ok ? calloc(d->ix->n, sizeof *u) : NULL;
  ok = ok && (u || osmos_fail(err, "out of memory"));
  for (uint32_t i = 0; ok && i < d->ix->n; i++)
    u[i] = (PoolUnit){.part = {{d->fd, d->ix->t[i].offset, d->ix->t[i].bytes}}, .n_parts = 1};
  ok = ok && (((d->slots = hip_slots_create(f->ledger, perr)) &&
               (d->res = resident_create(u, d->ix->n, hip_slots(d->slots), DRAFTER_READERS, perr))) ||
              osmos_fail(err, "%s", perr));
  free(u);
  const DsparkTensor *mk = ok ? dspark_tensor(d->ix, "mtp.2.markov_head.embed.weight") : NULL;
  const DsparkTensor *mp = ok ? dspark_tensor(d->ix, "mtp.0.main_proj.weight") : NULL;
  ok = ok && ((mk && mk->n_dims == 2 && mp && mp->n_dims == 2 && f->taps) ||
              osmos_fail(err, "the drafter's taps not planned (fwd_drafter_plan)"));
  if (ok)
  {
    d->rank = (uint32_t)mk->dims[1];
    d->main_proj = dev(d, 0, "main_proj.weight", &d->main_type);
    d->mk_embed = dev(d, 2, "markov_head.embed.weight", NULL), d->mk_head = dev(d, 2, "markov_head.head.weight", NULL);
    const bool wide = widen(d, 0, "main_norm.weight", f->g->n_embd, &d->main_norm) &&
                      widen(d, 2, "norm.weight", f->g->n_embd, &d->norm) &&
                      widen(d, 2, "confidence_head.proj.weight", (uint64_t)f->g->n_embd + d->rank, &d->conf_w);
    ok = (d->main_proj && d->mk_embed && d->mk_head && wide) ||
         osmos_fail(err, "a drafter without its heads");
  }
  for (int b = 0; ok && b < DRAFTER_BLOCKS; b++)
    ok = block(d, b) || osmos_fail(err, "a drafter block's weights missing, its experts of mixed types or of a type the matvec "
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
  attn_core_destroy(d->latent);
  gpu_bufs_free(&d->bufs); /* every GPU and pinned buffer the drafter made: from its record */
  resident_destroy(d->res);
  hip_slots_destroy(d->slots); /* after the resident set: its memory released through it */
  if (d->fd >= 0)
    close(d->fd);
  dspark_index_destroy(d->ix);
  free(d);
}

/* each block's ring row for a run of tapped positions: main_x = rms(main_proj taps) main_norm, then a block's
   rms(wkv main_x) kv_norm, roped at its position, FP8-rounded - at ring row position % window */
static bool seed_run(Drafter *d, Seq *s, uint32_t i0, uint32_t n)
{
  Forward *f = d->f;
  const Geometry *g = f->g;
  const uint32_t D = g->n_embd, hd = g->head_dim, W = (uint32_t)g->window, nt = (uint32_t)f->n_tap * D;
  const uint32_t rb = (uint32_t)kv_row_bytes(KV_FP8, hd); /* its rings' rows as the trunk's (kvfmt.h) */
  memcpy(d->pin->tap_pos, f->tap_pos + i0, n * sizeof *f->tap_pos);
  bool ok = fwd_put_async(d->tap_pos, d->pin->tap_pos, n * 4) &&
            mv_strided(d->main_type, d->main_proj, D, nt, f->taps + (uint64_t)i0 * nt, nt, n, d->main_x, D, NULL) &&
            ops_rms(d->main_x, D, D, d->main_norm, g->rms_eps, n, d->main_x, D, NULL);
  for (int b = 0; ok && b < DRAFTER_BLOCKS; b++)
    ok = mv_strided(DRAFTER_Q8_0, d->b[b].wkv, hd, D, d->main_x, D, n, d->kvs, hd, NULL) &&
         ops_rms(d->kvs, hd, hd, d->b[b].kv_norm, g->rms_eps, n, d->kvs, hd, NULL) &&
         ops_rope(d->kvs, 1, hd, g->rope_dim, hd, f->freqs_win, d->tap_pos, false, n, NULL) &&
         ops_fp8_round(d->kvs, (uint64_t)n * hd, d->kvs_p, hd, NULL) &&
         ops_put_rows(s->dring + (uint64_t)b * W * rb, W, d->kvs_p, d->tap_pos, 1, KV_FP8, hd, n, NULL);
  /* the pinned positions are read by the copy before the next seed writes them: the stream in order, and the next
     seed's memcpy is the host's - wait for this one's copy */
  return ok && fwd_settle_spin(d->f);
}

bool drafter_seed(Drafter *d, Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  Forward *f = d ? d->f : NULL;
  if (!f || !s || s->f != f)
    return osmos_fail(err, "no drafter, or a sequence of another forward");
  if (from < 0 || from >= to || to > s->pos)
    return osmos_fail(err, "a seed's range outside the sequence");
  const Geometry *g = f->g;
  const uint32_t W = (uint32_t)g->window, hd = g->head_dim;
  (void)hd; /* (the rings the sequence's from its making) */
  if (to - from > (int32_t)W) /* only the window's last positions stay in the ring */
    from = to - (int32_t)W;
  int32_t want = from;
  for (uint32_t i = 0; i < f->tap_n;)
  {
    if (f->tap_bs[i] != s || f->tap_pos[i] < from || f->tap_pos[i] >= to)
    {
      i++;
      continue;
    }
    uint32_t e = i + 1; /* a run of the sequence's positions one after another */
    while (e < f->tap_n && f->tap_bs[e] == s && f->tap_pos[e] == f->tap_pos[e - 1] + 1 && f->tap_pos[e] < to)
      e++;
    if (f->tap_pos[i] != want)
      return osmos_fail(err, "a position the last step did not tap");
    if (!seed_run(d, s, i, e - i))
      return osmos_fail(err, "a GPU call failed (the drafter's seed)");
    want = f->tap_pos[e - 1] + 1, i = e;
  }
  if (want != to)
    return osmos_fail(err, "a position the last step did not tap");
  if (s->dhi >= from && s->dlo <= from)
  {
    if (to > s->dhi)
      s->dhi = to;
    if (s->dhi - s->dlo > (int32_t)W)
      s->dlo = s->dhi - (int32_t)W;
  }
  else
    s->dlo = from, s->dhi = to;
  const int32_t need_lo = to > (int32_t)W ? to - (int32_t)W : 0;
  s->dseeded = s->dlo <= need_lo && s->dhi >= to; /* true only when the full window [max(0, to-W), to) is populated */
  return true;
}

/* a pass past f16's range: every lane's drafts none (the round plain), the flag cleared for the next */
static bool drafter_none(Drafter *d, int *counts, uint32_t lanes, char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < lanes; i++)
    counts[i] = 0;
  return overflow_reset(&d->ovf, err);
}

bool drafter_draft_all(Drafter *d, Seq *const *s, const int32_t *y, uint32_t lanes, float conf_min, float cum_min,
                       int32_t *drafts, float *conf, uint32_t stride, int *counts, char err[OSMOS_ERR])
{
  Forward *f = d ? d->f : NULL;
  if (!f || !s || !y || !drafts || !conf || !counts || !lanes || lanes > DRAFTER_LANES || stride < DRAFTER_BLOCK)
    return osmos_fail(err, "no drafter, no sequences or room, or not 1 .. DRAFTER_LANES of them");
  const Geometry *g = f->g;
  const uint32_t D = g->n_embd, V = (uint32_t)g->n_vocab, T = DRAFTER_BLOCK, C = D + d->rank, n = lanes * T;
  for (uint32_t i = 0; i < lanes; i++)
  {
    const int32_t need_lo = s[i] && s[i]->pos > (int32_t)g->window ? s[i]->pos - (int32_t)g->window : 0;
    if (!s[i] || s[i]->f != f || !s[i]->dring || !s[i]->dseeded || s[i]->dlo > need_lo || s[i]->dhi < s[i]->pos ||
        y[i] < 0 || y[i] >= g->n_vocab)
      return osmos_fail(err, "no drafter, an unseeded sequence or a token outside the vocabulary");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    counts[i] = 0;
    for (uint32_t t = 0; t < T; t++)
      d->pin->ids[i * T + t] = t ? DRAFTER_NOISE : y[i], d->pin->pos_q[i * T + t] = s[i]->pos + (int32_t)t,
                  d->pin->pos_a[i * T + t] = s[i]->pos - 1;
  }
  if (!overflow_settle(&d->ovf, err))
    return false;
  for (int g_ = 0; g_ < g->o_groups; g_++)
    d->pin->oa_cnt[g_] = (int32_t)n;
  if (!fwd_put_async(d->ids, d->pin->ids, n * 4) || !fwd_put_async(d->pos_q, d->pin->pos_q, n * 4) ||
      !fwd_put_async(d->pos_a, d->pin->pos_a, n * 4) ||
      !fwd_put_async(d->oa_cnt, d->pin->oa_cnt, (uint64_t)g->o_groups * 4) || !drafter_blocks(d, s, lanes, err))
    return (err && err[0]) ? false : osmos_fail(err, "a GPU call failed (the drafter's blocks)");
  /* the rounds' steps, every lane's together: a lane's row n's confidence sigmoid(conf_w . [x_n ; E[prev]]) - the cut
     before its head and markov step - then the head (every row of every lane, the first time a row passes: the head
     read once), the markov head on each lane's E[prev] and its row's pick. a lane past its cut computed beside the
     others, its rows unread */
  int32_t prev[DRAFTER_LANES];
  float cum[DRAFTER_LANES];
  bool live[DRAFTER_LANES], head = false;
  uint32_t nlive = lanes;
  for (uint32_t i = 0; i < lanes; i++)
    prev[i] = y[i], cum[i] = 1.0f, live[i] = true;
  for (uint32_t t = 0; nlive && t < T; t++)
  {
    bool ok = true;
    for (uint32_t i = 0; ok && i < lanes; i++) /* [x_t ; E[prev]] a lane's row of cat */
    {
      const uint8_t *e_row = (const uint8_t *)d->mk_embed + (uint64_t)prev[i] * d->rank * sizeof(uint16_t);
      ok = fwd_copy(d->cat + (uint64_t)i * C, d->xc + ((uint64_t)i * T + t) * D, (uint64_t)D * sizeof(float)) &&
           quant_dequant(DRAFTER_BF16, e_row, d->rank, d->cat + (uint64_t)i * C + D, NULL);
    }
    ok = ok && mv_strided(DRAFTER_F32, d->conf_w, 1, C, d->cat, C, lanes, d->cval, 1, NULL) &&
         hipMemcpyAsync(d->pin->conf, d->cval, lanes * 4, hipMemcpyDeviceToHost, NULL) == hipSuccess &&
         (t > 0 || hipMemcpyAsync(&d->pin->overflow, d->overflow, 4, hipMemcpyDeviceToHost, NULL) == hipSuccess) &&
         fwd_settle_spin(d->f);
    if (!ok)
      return osmos_fail(err, "a GPU call failed (the drafter's confidence)");
    if (t == 0 && d->pin->overflow) /* past f16's range: no drafts this pass (a plain round: the answers the same), never the lanes' failure */
      return drafter_none(d, counts, lanes, err);
    bool any = false;
    for (uint32_t i = 0; i < lanes; i++)
    {
      if (!live[i])
        continue;
      const float c = 1.0f / (1.0f + expf(-d->pin->conf[i]));
      conf[(uint64_t)i * stride + t] = c;
      if (!draft_accept(c, conf_min, cum_min, &cum[i]))
        live[i] = false, nlive--;
      else
        any = true;
    }
    if (!any)
      break;
    bool head_ran = false;
    if (!head)
    {
      bool held_head = false;
      head = ops_rms(d->xc, D, D, d->norm, g->rms_eps, n, d->xn, D, NULL) &&
             drafter_mat(d, fwd_type(f, f->w->output), fwd_dev(f, f->w->output), V, d->vocab, NULL, 0, NULL, D,
                         d->xn, n, &held_head);
      if (!head)
        return osmos_fail(err, "a GPU call failed (the drafter's head)");
      head_ran = true;
    }
    ok = mv_strided(DRAFTER_BF16, d->mk_head, V, d->rank, d->cat + D, C, lanes, d->mk, V, NULL) &&
         ops_add_strided(d->vocab + (uint64_t)t * V, T * V, d->mk, V, V, lanes, NULL) &&
         ops_argmax(d->vocab + (uint64_t)t * V, V, lanes, T * V, d->best, d->best_part, NULL) &&
         hipMemcpyAsync(d->pin->best, d->best, lanes * 4, hipMemcpyDeviceToHost, NULL) == hipSuccess &&
         (!head_ran || hipMemcpyAsync(&d->pin->overflow, d->overflow, 4, hipMemcpyDeviceToHost, NULL) == hipSuccess) &&
         fwd_settle_spin(d->f);
    if (!ok)
      return osmos_fail(err, "a GPU call failed (the drafter's markov step)");
    if (head_ran && d->pin->overflow) /* (the same: no drafts this pass) */
      return drafter_none(d, counts, lanes, err);
    for (uint32_t i = 0; i < lanes; i++)
    {
      if (!live[i])
        continue;
      if (d->pin->best[i] < 0) /* a NaN in the row: no draft from it, nor past it */
      {
        live[i] = false, nlive--;
        continue;
      }
      drafts[(uint64_t)i * stride + t] = prev[i] = d->pin->best[i]; /* greedy: the most, ties to the lowest token */
      counts[i] = (int)t + 1;
    }
  }
  return true;
}

int drafter_draft(Drafter *d, Seq *s, int32_t y, float conf_min, float cum_min, int32_t drafts[DRAFTER_BLOCK],
                  float conf[DRAFTER_BLOCK], char err[OSMOS_ERR])
{
  int n = 0;
  return drafter_draft_all(d, &s, &y, 1, conf_min, cum_min, drafts, conf, DRAFTER_BLOCK, &n, err) ? n : -1;
}
