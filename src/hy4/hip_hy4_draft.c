/* DFly2, Hy4-flash's drafter (osmos/hy4/forward.h: hy4_dfly_load, hy4_seq_draft; DESIGN.md, DFly2): the
   release's five draft layers read from its own safetensors (BF16 matrices, the small tensors as F32, kv_b split into
   the target's absorbed k_b / v_b as Q8_0), the draft block run as vLLM's HYV4DFlyQueryModel runs it - the anchor's
   embedding fused with the target's head input at the last accepted token, each layer reading its target sparse
   layer's picks and cache and the block's own rows, the final norm, then the hidden correction's chain through the
   target's head */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#include "osmos/model/tensor.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/run/draft.h"
#include "osmos/run/gpu.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
#include "osmos/model/safetensors.h"
#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/cpu/par.h"

/* the release's config.json: dfly_target_kv_layers (= dfly_target_index_layer), dfly_mask_token_id */
static const int TARGETS[HY4_DFLY_LAYERS] = {25, 29, 33, 37, 41};
#define MASK_TOKEN 120009
#define PREFIX "model.dfly_layers."
#define ROWS (HY4_DFLY_DRAFTS + 1)
#define LANE_ROWS (HY4_DRAFT_LANES * ROWS) /* a pass's rows: its lanes' blocks, lane i's from i * ROWS */
#define READ_PIECE (64u << 20)

typedef struct Layer
{
  const void *q_a, *q_b, *kv_a, *gate, *o, *ffn_gate, *ffn_up, *ffn_down; /* BF16 on the GPU (the file's tensors) */
  void *k_b, *v_b;                                                       /* Q8_0, built from kv_b */
  float *in_norm, *q_a_norm, *kv_a_norm, *post_proj_norm, *ffn_norm, *sinks; /* F32 on the GPU */
} Layer;

struct Hy4Dfly
{
  GpuBufs bufs; /* every GPU and pinned buffer of the drafter, recorded as made (its forward's ledger's) */
  Gguf *st;
  bool q8;           /* the matrices Q8_0 (ggml's rounding of the file's BF16), else as the file holds them */
  uint32_t wtype;    /* the layers' and the correction's matrices' type: QTYPE_Q8_0 or QTYPE_BF16 */
  uint32_t ehtype;   /* the fusion's: QTYPE_Q8_0 or QTYPE_F32 */
  void *head4;       /* q8: the drafts' head as Q4_0 (NULL: f->head8 or the target's output) */
  void **dev; /* the file's tensors on the GPU, by index (the matrices alone) */
  Layer layer[HY4_DFLY_LAYERS];
  float *eh;  /* the fusion's eh_proj, its rows times its gate (F32: gate * (W x) = (gate W) x) */
  float *enorm, *hnorm, *final_norm, *hidden_norm, *embed_norm;
  void *corr_gu; /* [corr_gate; corr_up] concatenated for one mv_joint launch per draft step */
  const void *corr_down;
  uint32_t ff, corr_ff, cap;
  /* a pass's buffers (LANE_ROWS rows; a lane's one-row ones HY4_DRAFT_LANES) */
  int32_t *ids, *pos, *sel, *n_sel, *pick, *y_ids;
  float *prob, *h, *xn, *cat, *y, *qr, *qres, *q, *kva, *gt, *qa, *olat, *ao, *out, *ga, *up, *act, *z, *e, *c;
  float *logits;
  int32_t *pin_ids, *pin_pos, *pin_pick, *pin_y, *pin_overflow;
  float *pin_prob;
  void *x16, *pick_scr, *ev;
  int32_t *overflow;
  OverflowFlag ovf;
};


/* a tensor of the file by its name under the prefix, of these dims (ggml's order), BF16 */
static const GgufTensor *need(const Gguf *g, const char *name, uint64_t d0, uint64_t d1, char *err)
{
  char full[160];
  snprintf(full, sizeof full, PREFIX "%s", name);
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

/* a small BF16 tensor to the GPU as F32 */
static bool small(GpuBufs *b, const Gguf *g, const GgufTensor *t, float **dev)
{
  float *x = t ? tensor_f32(g, t, &(uint64_t){0}) : NULL;
  const bool ok = up_f32(b, x, t ? t->bytes / 2 : 0, dev);
  free(x);
  return ok;
}

/* ggml's quantize_row_q8_0_ref: a block's d = amax / 127 (an f16), each code round(x / d) */
static void q8_row(const float *x, uint32_t n, uint8_t *out)
{
  for (uint32_t b = 0; b < n / 32; b++)
  {
    float amax = 0;
    for (int i = 0; i < 32; i++)
      amax = fmaxf(amax, fabsf(x[b * 32 + i]));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const _Float16 h = (_Float16)d;
    memcpy(out + b * 34, &h, 2);
    for (int i = 0; i < 32; i++)
      out[b * 34 + 2 + i] = (uint8_t)(int8_t)roundf(x[b * 32 + i] * id);
  }
}

/* kv_b [heads x (nope + v_dim)] x latent split as the target's GGUF holds them: k_b a head's nope rows transposed
   ([latent][nope]), v_b its v rows ([v_dim][latent]) - both Q8_0 (llama.cpp's converter's split) */
static bool split_kvb(GpuBufs *b, const Gguf *g, const GgufTensor *t, uint32_t H, uint32_t nope, uint32_t vd, uint32_t lat,
                      void **k_b, void **v_b)
{
  float *kv = tensor_f32(g, t, &(uint64_t){0});
  const uint64_t kb_row = nope / 32 * 34, vb_row = lat / 32 * 34;
  const uint64_t kb = (uint64_t)H * lat * kb_row, vb = (uint64_t)H * vd * vb_row;
  uint8_t *hk = malloc(kb), *hv = malloc(vb);
  float *tmp = malloc((uint64_t)nope * sizeof *tmp);
  bool ok = kv && hk && hv && tmp;
  for (uint32_t h = 0; ok && h < H; h++)
  {
    const float *base = kv + (uint64_t)h * (nope + vd) * lat;
    for (uint32_t j = 0; j < lat; j++)
    {
      for (uint32_t i = 0; i < nope; i++)
        tmp[i] = base[(uint64_t)i * lat + j];
      q8_row(tmp, nope, hk + ((uint64_t)h * lat + j) * kb_row);
    }
    for (uint32_t r = 0; r < vd; r++)
      q8_row(base + (uint64_t)(nope + r) * lat, lat, hv + ((uint64_t)h * vd + r) * vb_row);
  }
  ok = ok && hy4_alloc(b, k_b, kb) && hy4_alloc(b, v_b, vb) && hipMemcpy(*k_b, hk, kb, hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(*v_b, hv, vb, hipMemcpyHostToDevice) == hipSuccess;
  free(kv), free(hk), free(hv), free(tmp);
  return ok;
}

/* an F32 matrix [rows][cols] as Q8_0 on the GPU */
typedef struct Q8Up
{
  const float *x;
  uint32_t cols;
  uint8_t *q;
} Q8Up;

static void q8_rows(void *ctx, uint64_t r0, uint64_t r1)
{
  const Q8Up *u = ctx;
  const uint64_t rb = u->cols / 32 * 34;
  for (uint64_t r = r0; r < r1; r++)
    q8_row(u->x + r * u->cols, u->cols, u->q + r * rb);
}

bool hy4_q8_up(GpuBufs *b, const float *x, uint64_t rows, uint32_t cols, void **dev)
{
  const uint64_t rb = cols / 32 * 34;
  uint8_t *q = x && cols % 32 == 0 ? malloc(rows * rb) : NULL;
  if (q) /* (rows apart: the serial loop's bytes) */
    cpu_par_rows(rows, 256, q8_rows, &(Q8Up){x, cols, q});
  const bool ok = q && hy4_alloc(b, dev, rows * rb) && hipMemcpy(*dev, q, rows * rb, hipMemcpyHostToDevice) == hipSuccess;
  free(q);
  return ok;
}

/* an F32 matrix [rows][cols] as Q4_0 on the GPU (ggml's quantize_row_q4_0_ref: d = the block's signed largest / -8,
   a code min(15, x / d + 8.5), codes j and j + 16 a byte) - the drafts' head: its rounding moves their acceptance,
   never the output */
static bool q4_up(GpuBufs *b, const float *x, uint64_t rows, uint32_t cols, void **dev)
{
  const uint64_t rb = cols / 32 * 18;
  uint8_t *q = x && cols % 32 == 0 ? malloc(rows * rb) : NULL;
  for (uint64_t r = 0; q && r < rows; r++)
    for (uint32_t b = 0; b < cols / 32; b++)
    {
      const float *v = x + r * cols + b * 32;
      float amax = 0.0f, max = 0.0f;
      for (int i = 0; i < 32; i++)
        if (fabsf(v[i]) > amax)
          amax = fabsf(v[i]), max = v[i];
      const float dd = max / -8.0f, id = dd ? 1.0f / dd : 0.0f;
      uint8_t *o = q + r * rb + b * 18;
      const _Float16 h = (_Float16)dd;
      memcpy(o, &h, 2);
      for (int i = 0; i < 16; i++)
      {
        const int a = (int)(v[i] * id + 8.5f), c = (int)(v[i + 16] * id + 8.5f);
        o[2 + i] = (uint8_t)((a > 15 ? 15 : a) | (c > 15 ? 15 : c) << 4);
      }
    }
  const bool ok = q && hy4_alloc(b, dev, rows * rb) && hipMemcpy(*dev, q, rows * rb, hipMemcpyHostToDevice) == hipSuccess;
  free(q);
  return ok;
}

/* a matrix of the file to the GPU: as it is (BF16), or q8 its Q8_0 */
static bool matrix(struct Hy4Dfly *d, const GgufTensor *t, void *pin, const void **dev)
{
  void **slot = &d->dev[t - d->st->tensors];
  if (!*slot)
  {
    if (d->q8)
    {
      float *x = tensor_f32(d->st, t, &(uint64_t){0});
      const bool ok = hy4_q8_up(&d->bufs, x, t->dims[1], (uint32_t)t->dims[0], slot);
      free(x);
      if (!ok)
        return false;
    }
    else if (gpu_read_tensor(d->bufs.ledger, d->st, t, pin, READ_PIECE, slot) ||
             !gpu_bufs_adopt(&d->bufs, slot, t->bytes))
    {
      if (*slot) /* (read or not, never recorded) */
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
  gpu_event_destroy(d->ev);
  gpu_bufs_free(&d->bufs); /* every buffer it made - its weights' table's too: from the record */
  free(d->dev);
  gguf_destroy(d->st);
  free(d);
  f->dfly = NULL;
  for (int l = 0; l < HY4_MAX_LAYERS; l++)
    f->dfly_slot[l] = -1;
}

bool hy4_dfly_load(Hy4Forward *f, const char *path, bool q8, char err[OSMOS_ERR])
{
  if (!f || !path)
    return osmos_fail(err, "no forward or drafter path");
  if (f->dfly)
    return osmos_fail(err, "DFly2: already loaded");
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, ql = (uint32_t)g->q_lora, lat = (uint32_t)g->kv_lora;
  const uint32_t nope = (uint32_t)g->nope_dim, rd = (uint32_t)g->rope_dim, vd = (uint32_t)g->v_dim;
  for (int i = 0; i < HY4_DFLY_LAYERS; i++)
    if (TARGETS[i] >= g->n_layers || g->sliding[TARGETS[i]] || g->n_heads[TARGETS[i]] != g->n_heads[TARGETS[0]])
      return osmos_fail(err, "DFly2: a target layer not one of this model's sparse layers (each the same heads)");
  if (MASK_TOKEN >= g->n_vocab)
    return osmos_fail(err, "DFly2: its mask token past this model's vocabulary");
  if (f->max_tokens < ROWS) /* a draft's block in the step's buffers (its MLA table max_tokens x heads) */
    return osmos_fail(err, "DFly2: a forward's step smaller than a draft block");
  const uint32_t H = (uint32_t)g->n_heads[TARGETS[0]];
  struct Hy4Dfly *d = calloc(1, sizeof *d);
  if (!d)
    return osmos_fail(err, "out of memory");
  f->dfly = d, d->bufs.ledger = f->ledger;
  d->q8 = q8, d->wtype = q8 ? QTYPE_Q8_0 : QTYPE_BF16, d->ehtype = q8 ? QTYPE_Q8_0 : QTYPE_F32;
  if (!(d->st = st_create(path, err)))
    return hy4_dfly_free(f), false;
  void *pin = NULL;
  if (!(d->dev = calloc(d->st->n_tensors, sizeof *d->dev)) || ledger_host_malloc(f->ledger, &pin, READ_PIECE, 0) != hipSuccess)
    return hy4_dfly_free(f), osmos_fail(err, "out of memory (DFly2's table or a pinned piece)");
  bool ok = true;
  { /* the FFN's width from the file (9,216 in the release) */
    const GgufTensor *gp = gguf_tensor(d->st, PREFIX "0.mlp.gate_proj.weight");
    d->ff = gp && gp->n_dims == 2 ? (uint32_t)gp->dims[1] : 0;
    ok = d->ff || osmos_fail(err, "DFly2: no layer 0 FFN gate (not the drafter's file)");
  }
  for (int i = 0; ok && i < HY4_DFLY_LAYERS; i++)
  {
    Layer *L = &d->layer[i];
    char n[96];
#define T(name, d0, d1) (snprintf(n, sizeof n, "%d." name, i), need(d->st, n, (d0), (d1), err))
    const GgufTensor *q_a = T("self_attn.q_a_proj.weight", D, ql), *q_b = T("self_attn.q_b_proj.weight", ql, H * (nope + rd));
    const GgufTensor *kv_a = T("self_attn.kv_a_proj_with_mqa.weight", D, lat + rd);
    const GgufTensor *kv_b = T("self_attn.kv_b_proj.weight", lat, H * (nope + vd));
    const GgufTensor *gate = T("self_attn.linear_gate.weight", D, H * vd), *o = T("self_attn.o_proj.weight", H * vd, D);
    const GgufTensor *fg = T("mlp.gate_proj.weight", D, d->ff), *fu = T("mlp.up_proj.weight", D, d->ff);
    const GgufTensor *fd = T("mlp.down_proj.weight", d->ff, D);
    const GgufTensor *inn = T("input_layernorm.weight", D, 0), *qan = T("self_attn.q_a_layernorm.weight", ql, 0);
    const GgufTensor *kvn = T("self_attn.kv_a_layernorm.weight", lat, 0);
    const GgufTensor *ppn = T("self_attn.post_proj_norm.weight", D, 0), *fn = T("post_attention_layernorm.weight", D, 0);
    const GgufTensor *sk = T("self_attn.learnable_sink_param", H, 0);
#undef T
    ok = q_a && q_b && kv_a && kv_b && gate && o && fg && fu && fd && inn && qan && kvn && ppn && fn && sk;
    ok = ok && ((matrix(d, q_a, pin, &L->q_a) && matrix(d, q_b, pin, &L->q_b) && matrix(d, kv_a, pin, &L->kv_a) &&
                 matrix(d, gate, pin, &L->gate) && matrix(d, o, pin, &L->o) && matrix(d, fg, pin, &L->ffn_gate) &&
                 matrix(d, fu, pin, &L->ffn_up) && matrix(d, fd, pin, &L->ffn_down) && small(&d->bufs, d->st, inn, &L->in_norm) &&
                 small(&d->bufs, d->st, qan, &L->q_a_norm) && small(&d->bufs, d->st, kvn, &L->kv_a_norm) &&
                 small(&d->bufs, d->st, ppn, &L->post_proj_norm) && small(&d->bufs, d->st, fn, &L->ffn_norm) && small(&d->bufs, d->st, sk, &L->sinks) &&
                 split_kvb(&d->bufs, d->st, kv_b, H, nope, vd, lat, &L->k_b, &L->v_b)) ||
                osmos_fail(err, "DFly2: a layer's tensors not read into GPU memory"));
  }
  const GgufTensor *eh = ok ? need(d->st, "mtp_fusion.eh_proj.weight", 2 * D, D, err) : NULL;
  const GgufTensor *eg = ok ? need(d->st, "mtp_fusion.gate", D, 0, err) : NULL;
  const GgufTensor *en = ok ? need(d->st, "mtp_fusion.enorm.weight", D, 0, err) : NULL;
  const GgufTensor *hn = ok ? need(d->st, "mtp_fusion.hnorm.weight", D, 0, err) : NULL;
  const GgufTensor *fnm = ok ? need(d->st, "final_norm.weight", D, 0, err) : NULL;
  const GgufTensor *chn = ok ? need(d->st, "hidden_correction.hidden_norm.weight", D, 0, err) : NULL;
  const GgufTensor *cen = ok ? need(d->st, "hidden_correction.embed_norm.weight", D, 0, err) : NULL;
  const GgufTensor *cgp = gguf_tensor(d->st, PREFIX "hidden_correction.gate_proj.weight");
  d->corr_ff = cgp && cgp->n_dims == 2 ? (uint32_t)cgp->dims[1] : 0;
  const GgufTensor *cg = ok && d->corr_ff ? need(d->st, "hidden_correction.gate_proj.weight", 2 * D, d->corr_ff, err) : NULL;
  const GgufTensor *cu = cg ? need(d->st, "hidden_correction.up_proj.weight", 2 * D, d->corr_ff, err) : NULL;
  const GgufTensor *cd = cu ? need(d->st, "hidden_correction.down_proj.weight", d->corr_ff, D, err) : NULL;
  ok = ok && eh && eg && en && hn && fnm && chn && cen && cg && cu && cd;
  if (ok)
  { /* the fusion's matrix with its gate folded in: row r times gate[r] */
    float *w = tensor_f32(d->st, eh, &(uint64_t){0}), *gv = tensor_f32(d->st, eg, &(uint64_t){0});
    for (uint64_t r = 0; w && gv && r < D; r++)
      for (uint64_t c = 0; c < 2ull * D; c++)
        w[r * 2 * D + c] *= gv[r];
    ok = (w && gv && (q8 ? hy4_q8_up(&d->bufs, w, D, 2 * D, (void **)&d->eh) : up_f32(&d->bufs, w, (uint64_t)D * 2 * D, &d->eh))) ||
         osmos_fail(err, "DFly2: the fusion not made");
    free(w), free(gv);
  }
  ok = ok && ((small(&d->bufs, d->st, en, &d->enorm) && small(&d->bufs, d->st, hn, &d->hnorm) && small(&d->bufs, d->st, fnm, &d->final_norm) &&
               small(&d->bufs, d->st, chn, &d->hidden_norm) && small(&d->bufs, d->st, cen, &d->embed_norm) &&
               matrix(d, cd, pin, &d->corr_down)) ||
              osmos_fail(err, "DFly2: its shared tensors not read into GPU memory"));
  if (ok)
  { /* concatenate corr_gate and corr_up for one mv_joint launch per draft chain step */
    if (d->q8)
    {
      const uint64_t one = (uint64_t)d->corr_ff * 2 * D;
      float *xg = tensor_f32(d->st, cg, &(uint64_t){0}), *xu = tensor_f32(d->st, cu, &(uint64_t){0});
      float *both = xg && xu ? malloc(2 * one * F) : NULL;
      if (both)
        memcpy(both, xg, one * F), memcpy(both + one, xu, one * F);
      ok = (both && hy4_q8_up(&d->bufs, both, 2ull * d->corr_ff, 2 * D, &d->corr_gu)) ||
           osmos_fail(err, "DFly2: corr_gu Q8_0 not made");
      free(both), free(xg), free(xu);
    }
    else
    {
      void *tg = NULL, *tu = NULL;
      ok = (hy4_alloc(&d->bufs, &d->corr_gu, cg->bytes + cu->bytes) &&
            !gpu_read_tensor(d->bufs.ledger, d->st, cg, pin, READ_PIECE, &tg) &&
            !gpu_read_tensor(d->bufs.ledger, d->st, cu, pin, READ_PIECE, &tu) &&
            hipMemcpy(d->corr_gu, tg, cg->bytes, hipMemcpyDeviceToDevice) == hipSuccess &&
            hipMemcpy((uint8_t *)d->corr_gu + cg->bytes, tu, cu->bytes, hipMemcpyDeviceToDevice) == hipSuccess) ||
           osmos_fail(err, "DFly2: corr_gu BF16 not made");
      if (tg)
        ledger_free(d->bufs.ledger, tg);
      if (tu)
        ledger_free(d->bufs.ledger, tu);
    }
  }
  ledger_host_free(f->ledger, pin);
  const GgufTensor *out = f->w->output;
  if (ok && q8 && (out->type == QTYPE_BF16 || out->type == QTYPE_F32))
  { /* the engine's (q8) drafts' head Q4_0: a round reads it once a draft */
    float *x = tensor_f32(f->w->model, out, &(uint64_t){0});
    ok = (x && q4_up(&d->bufs, x, out->dims[1], (uint32_t)out->dims[0], &d->head4)) || osmos_fail(err, "DFly2: the head's Q4_0 copy");
    free(x);
  }
  /* the buffers: a pass's LANE_ROWS rows each, a lane's one-row ones (the fusion's and the chain's) N */
  const uint64_t R = LANE_ROWS, N = HY4_DRAFT_LANES, row = lat + rd, qk = nope + rd, V = (uint64_t)g->n_vocab,
                 top = g->ix_topk / g->ix_pool;
  d->cap = (uint32_t)(top + (ROWS + g->ix_pool - 1) / g->ix_pool + 1);
  const uint64_t ffm = d->ff > d->corr_ff ? d->ff : d->corr_ff;
  uint64_t wide = D > ql ? D : ql;
  if (H * vd > wide) wide = H * vd;
  if (ffm > wide) wide = ffm;
  const uint64_t X16 = (R + MM_TILE - 1) / MM_TILE * MM_TILE;
  ok = ok && hy4_alloc(&d->bufs, &d->ids, R * 4) && hy4_alloc(&d->bufs, &d->pos, R * 4) && hy4_alloc(&d->bufs, &d->sel, R * d->cap * 4) &&
       hy4_alloc(&d->bufs, &d->n_sel, R * 4) && hy4_alloc(&d->bufs, &d->pick, R * 4) && hy4_alloc(&d->bufs, &d->y_ids, N * 4) &&
       hy4_alloc(&d->bufs, &d->prob, R * F) &&
       hy4_alloc(&d->bufs, &d->h, R * D * F) && hy4_alloc(&d->bufs, &d->xn, R * D * F) && hy4_alloc(&d->bufs, &d->cat, N * 2 * D * F) &&
       hy4_alloc(&d->bufs, &d->y, R * D * F) && hy4_alloc(&d->bufs, &d->qr, R * ql * F) && hy4_alloc(&d->bufs, &d->qres, R * ql * F) &&
       hy4_alloc(&d->bufs, &d->q, R * H * qk * F) && hy4_alloc(&d->bufs, &d->kva, R * row * F) && hy4_alloc(&d->bufs, &d->gt, R * H * vd * F) &&
       hy4_alloc(&d->bufs, &d->qa, R * H * row * F) && hy4_alloc(&d->bufs, &d->olat, R * H * lat * F) && hy4_alloc(&d->bufs, &d->ao, R * H * vd * F) &&
       hy4_alloc(&d->bufs, &d->out, R * D * F) && hy4_alloc(&d->bufs, &d->ga, R * ffm * F) && hy4_alloc(&d->bufs, &d->up, R * ffm * F) &&
       hy4_alloc(&d->bufs, &d->act, R * ffm * F) && hy4_alloc(&d->bufs, &d->z, R * D * F) && hy4_alloc(&d->bufs, &d->e, N * D * F) &&
       hy4_alloc(&d->bufs, &d->c, N * D * F) && hy4_alloc(&d->bufs, &d->logits, N * V * F) &&
       hy4_alloc(&d->bufs, &d->x16, X16 * wide * 2) && hy4_alloc(&d->bufs, &d->pick_scr, hy4_dfly_pick_scratch(N)) &&
       hy4_alloc(&d->bufs, &d->overflow, 4) &&
       hy4_pinned(&d->bufs, &d->pin_ids, R * 4) && hy4_pinned(&d->bufs, &d->pin_pos, R * 4) &&
       hy4_pinned(&d->bufs, &d->pin_pick, R * 4) && hy4_pinned(&d->bufs, &d->pin_y, N * 4) &&
       hy4_pinned(&d->bufs, &d->pin_overflow, 4) && hy4_pinned(&d->bufs, &d->pin_prob, R * F) &&
       (d->ev = gpu_event_create()) != NULL;
  if (ok)
  {
    d->ovf = (OverflowFlag){d->overflow, 4, false, d->pin_overflow};
    ok = overflow_reset(&d->ovf, err);
  }
  if (!ok)
  {
    if (err && !err[0])
      osmos_fail(err, "GPU memory refused (DFly2's buffers)");
    return hy4_dfly_free(f), false;
  }
  for (int i = 0; i < HY4_DFLY_LAYERS; i++)
    f->dfly_slot[TARGETS[i]] = i;
  return true;
}

/* y = W x for n rows, W the file's BF16 [rows x cols] or an F32 one */
static bool mat(Hy4Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                float *y)
{
  return mv_strided(type, w, rows, cols, x, cols, n, y, rows, f->st);
}

/* DFly2 block matmul on n rows: mm_tokens for quantized types (Q8_0: reads weights once across all lanes' blocks on
   WMMA, bit-exact across lane counts), else mv_strided (BF16 reference oracle stays untouched) */
static bool dmat(Hy4Forward *f, uint32_t type, const void *w0, uint32_t r0, float *y0, const void *w1, uint32_t r1,
                 float *y1, uint32_t cols, const float *x, uint32_t n, bool *held)
{
  struct Hy4Dfly *d = f->dfly;
  const bool mm = mm_known(type) && mm_fits(type, r0, cols) && (!w1 || mm_fits(type, r1, cols));
  if (!mm)
    return mv_strided(type, w0, r0, cols, x, cols, n, y0, r0, f->st) &&
           (!w1 || mv_strided(type, w1, r1, cols, x, cols, n, y1, r1, f->st));
  *held = mm_tokens(type, w0, r0, y0, r0, w1, r1, y1, r1, cols, x, cols, n, d->x16, d->overflow, *held, f->st);
  return *held;
}

/* a lane's drafts' most (0: none - no snapshot at its anchor, past its context): hy4_seq_draft's own bounds */
static uint32_t lane_most(const Hy4Forward *f, const Hy4Seq *s, int32_t y, uint32_t most)
{
  const struct Hy4Dfly *d = f->dfly;
  if (!d || !s || s->f != f || s->broken)
    return 0;
  const int32_t anchor = s->pos, i = anchor - 1 - s->dpos0;
  if (anchor < 1 || y < 0 || y >= f->w->geo.n_vocab || !s->dkeep || i < 0 || i >= (int32_t)s->dkeep || !s->dhid_ok[i])
    return 0;
  if (most > HY4_DFLY_DRAFTS)
    most = HY4_DFLY_DRAFTS;
  if ((uint64_t)anchor + most + 1 > f->max_ctx)
    most = anchor + 1 < (int32_t)f->max_ctx ? f->max_ctx - (uint32_t)anchor - 1 : 0;
  return most;
}

uint32_t hy4_seq_draft_most(const Hy4Forward *f, const Hy4Seq *s, int32_t y, uint32_t most)
{
  return f ? lane_most(f, s, y, most) : 0;
}

bool hy4_seq_draft_all(Hy4Forward *f, Hy4Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t most,
                       float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR])
{
  struct Hy4Dfly *d = f ? f->dfly : NULL;
  if (!d || !s || !y || !counts || !lanes || lanes > HY4_DRAFT_LANES || !drafts || !conf || stride < most)
    return osmos_fail(err, "DFly2: no drafter, no sequences or room, or not 1 .. HY4_DRAFT_LANES of them");
  for (uint32_t i = 0; i < lanes; i++)
  {
    counts[i] = 0;
    if (lane_most(f, s[i], y[i], most) != most) /* a pass's lanes each the same block (s_draft_all's grouping) */
      return osmos_fail(err, "DFly2: a lane whose drafts' most is not the pass's");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "DFly2: a sequence twice");
  }
  if (!most)
    return true;
  if (!overflow_settle(&d->ovf, err))
    return false;
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t R = most + 1, D = (uint32_t)g->n_embd, ql = (uint32_t)g->q_lora, lat = (uint32_t)g->kv_lora;
  { /* DFly2 writes temporary draft rows at s[k]->pos .. s[k]->pos + most into target sparse layers' cache_pool;
       reserve any crossing tail page best-effort and trim back to s[k]->pos after sync before returning */
    KvSeqPages *sp[HY4_DRAFT_LANES];
    uint64_t need[HY4_DRAFT_LANES];
    for (uint32_t k = 0; k < lanes; k++)
      sp[k] = &s[k]->kv, need[k] = (uint64_t)s[k]->pos + R;
    bool draft_full = false;
    char derr[OSMOS_ERR] = "";
    if (!kv_pool_reserve_gpu(f->kv_pool, sp, need, lanes, f->st, &draft_full, derr))
    {
      if (draft_full)
        return true; /* pool full for temporary draft scratch: 0 drafts this pass (counts[] already 0), non-fatal */
      return osmos_fail(err, "%s", derr);
    }
  }
  const uint32_t nope = (uint32_t)g->nope_dim, rd = (uint32_t)g->rope_dim, vd = (uint32_t)g->v_dim, qk = nope + rd;
  const uint32_t row = lat + rd, H = (uint32_t)g->n_heads[TARGETS[0]], V = (uint32_t)g->n_vocab;
  const uint32_t top = (uint32_t)(g->ix_topk / g->ix_pool), pool = (uint32_t)g->ix_pool, n = lanes * R;
  const float eps = g->rms_eps;
  const GgufTensor *emb = f->w->embed;
  const uint64_t erow = emb->bytes / emb->dims[1];
  const float *dhids[HY4_DRAFT_LANES];
  for (uint32_t k = 0; k < lanes; k++)
  {
    d->pin_y[k] = y[k];
    dhids[k] = s[k]->dhid + (uint64_t)(s[k]->pos - 1 - s[k]->dpos0) * D;
    for (uint32_t j = 0; j < R; j++)
      d->pin_ids[k * R + j] = j ? MASK_TOKEN : y[k], d->pin_pos[k * R + j] = s[k]->pos + (int32_t)j;
  }
  double pt = f->pf.on > 1 ? hy4_now() : 0;
  f->pf.drafts += f->pf.on > 1;
  bool ok = hipMemcpyAsync(d->ids, d->pin_ids, n * 4, hipMemcpyHostToDevice, f->st) == hipSuccess &&
            hipMemcpyAsync(d->pos, d->pin_pos, n * 4, hipMemcpyHostToDevice, f->st) == hipSuccess &&
            hipMemcpyAsync(d->y_ids, d->pin_y, lanes * 4, hipMemcpyHostToDevice, f->st) == hipSuccess &&
            q4x_rows(emb->type, hy4_dev(f, emb), erow, D, d->ids, n, d->h, f->st) &&
            /* the fusion on each lane's anchor row: h0 += (gate W) [enorm(e0); hnorm(its target hidden)] */
            ops_rms(d->h, D, R * D, d->enorm, eps, lanes, d->cat, 2 * D, f->st) &&
            ops_rms_ptrs(dhids, lanes, D, d->hnorm, eps, d->cat + D, 2 * D, f->st) &&
            mat(f, d->ehtype, d->eh, D, 2 * D, d->cat, lanes, d->y) &&
            ops_add_strided(d->h, R * D, d->y, D, D, lanes, f->st) && hy4_draft_part(f, 24, &pt);
  for (int li = 0; ok && li < HY4_DFLY_LAYERS; li++)
  {
    const Layer *L = &d->layer[li];
    const int tl = TARGETS[li];
    Hy4KvRun kv_runs[HY4_DRAFT_LANES];
    Hy4DflySelRun sel_runs[HY4_DRAFT_LANES];
    AttnStep ast[HY4_DRAFT_LANES];
    for (uint32_t k = 0; k < lanes; k++)
    {
      const uint64_t r0 = (uint64_t)k * R;
      const int32_t anchor = s[k]->pos, i = anchor - 1 - s[k]->dpos0;
      kv_runs[k] = (Hy4KvRun){d->kva + r0 * row, d->pos + r0, f->cache_pool[tl], R, s[k]->kv.d_pages, KV_PAGE_TOKENS};
      sel_runs[k] = (Hy4DflySelRun){s[k]->dsel + ((uint64_t)li * HY4_DFLY_KEEP + (uint32_t)i) * top,
                                    s[k]->dn + (uint64_t)li * HY4_DFLY_KEEP + (uint32_t)i, anchor,
                                    d->sel + r0 * d->cap, d->n_sel + r0};
      ast[k] = (AttnStep){.q = d->qa + r0 * H * row, .n_tok = R, .pos = d->pos + r0, .sink = L->sinks,
                          .out = d->olat + r0 * H * lat,
                          .keys = {.k = f->cache_pool[tl], .v = f->cache_pool[tl], .sel = d->sel + r0 * d->cap,
                                   .npick = d->n_sel + r0, .stride = d->cap, .block_table = s[k]->kv.d_pages}};
    }
    bool held_in = false, held_qb = false, held_o = false, held_ff = false, held_dn = false;
    ok = ops_rms(d->h, D, D, L->in_norm, eps, n, d->xn, D, f->st) &&
         dmat(f, d->wtype, L->q_a, ql, d->qr, L->kv_a, row, d->kva, D, d->xn, n, &held_in) &&
         dmat(f, d->wtype, L->gate, H * vd, d->gt, NULL, 0, NULL, D, d->xn, n, &held_in) &&
         ops_rms(d->qr, ql, ql, L->q_a_norm, eps, n, d->qres, ql, f->st) &&
         dmat(f, d->wtype, L->q_b, H * qk, d->q, NULL, 0, NULL, ql, d->qres, n, &held_qb) &&
         hy4_mla_q(d->q, L->k_b, H, nope, lat, rd, f->freqs_sparse, d->pos, n, d->qa, f->st) &&
         hy4_mla_kv_runs(kv_runs, lanes, L->kv_a_norm, lat, rd, eps, f->freqs_sparse, 0, f->kv8, f->st) &&
         hy4_dfly_sel_runs(sel_runs, lanes, pool, top, R, d->cap, f->st) &&
         attn_core_run_many(f->mla[tl], ast, lanes, f->st) &&
         hy4_mla_out(d->olat, L->v_b, d->gt, H, lat, vd, n, d->ao, f->st) &&
         dmat(f, d->wtype, L->o, D, d->out, NULL, 0, NULL, H * vd, d->ao, n, &held_o) &&
         ops_rms_add_rms(d->h, d->out, L->post_proj_norm, L->ffn_norm, eps, D, n, d->xn, f->st) &&
         dmat(f, d->wtype, L->ffn_gate, d->ff, d->ga, L->ffn_up, d->ff, d->up, D, d->xn, n, &held_ff) &&
         ops_swiglu(d->ga, d->up, d->ff, INFINITY, NULL, n, d->act, f->st) &&
         dmat(f, d->wtype, L->ffn_down, D, d->y, NULL, 0, NULL, d->ff, d->act, n, &held_dn) &&
         ops_add(d->h, d->y, (uint64_t)n * D, f->st);
  }
  ok = ok && hy4_draft_part(f, 25, &pt) && ops_rms(d->h, D, D, d->final_norm, eps, n, d->z, D, f->st);
  /* the chain, every lane's together (step-major d->pick / d->prob [most][lanes]): batched norm, embed, correction,
     head and pick across all lanes */
  for (uint32_t j = 1; ok && j < R; j++)
  {
    const int32_t *prev = j == 1 ? d->y_ids : d->pick + (uint64_t)(j - 2) * lanes;
    const MvOut corr_outs[2] = {{d->ga, d->corr_ff, d->corr_ff}, {d->up, d->corr_ff, d->corr_ff}};
    ok = ops_rms(d->z + (uint64_t)j * D, D, R * D, d->hidden_norm, eps, lanes, d->cat, 2 * D, f->st) &&
         q4x_rows(emb->type, hy4_dev(f, emb), erow, D, prev, lanes, d->e, f->st) &&
         ops_rms(d->e, D, D, d->embed_norm, eps, lanes, d->cat + D, 2 * D, f->st) &&
         mv_joint(d->wtype, d->corr_gu, 2 * D, d->cat, 2 * D, lanes, corr_outs, 2, f->st) &&
         ops_swiglu(d->ga, d->up, d->corr_ff, INFINITY, NULL, lanes, d->act, f->st) &&
         mat(f, d->wtype, d->corr_down, D, d->corr_ff, d->act, lanes, d->c) &&
         ops_add_strided(d->c, D, d->z + (uint64_t)j * D, R * D, D, lanes, f->st) && hy4_draft_part(f, 26, &pt) &&
         (d->head4 ? mat(f, QTYPE_Q4_0, d->head4, V, D, d->c, lanes, d->logits)
          : f->head8 ? mat(f, QTYPE_Q8_0, f->head8, V, D, d->c, lanes, d->logits)
                     : hy4_mat(f, f->w->output, V, D, d->c, lanes, d->logits, false)) &&
         hy4_dfly_pick_fast(d->logits, V, lanes, d->pick + (uint64_t)(j - 1) * lanes,
                            d->prob + (uint64_t)(j - 1) * lanes, d->pick_scr, f->st) &&
         hy4_draft_part(f, 27, &pt);
  }
  const size_t n_out = (size_t)most * lanes;
  ok = ok && hipMemcpyAsync(d->pin_pick, d->pick, n_out * 4, hipMemcpyDeviceToHost, f->st) == hipSuccess &&
       hipMemcpyAsync(d->pin_prob, d->prob, n_out * F, hipMemcpyDeviceToHost, f->st) == hipSuccess &&
       overflow_read(&d->ovf, f->st) &&
       gpu_stream_wait(d->ev, f->st, true);
  if (!ok)
  {
    /* drained: the draft's tail pages back. not: kept (a kernel may yet write them) and the lanes refused like a
       failed step's, their pages back at the reset or load that takes them up again */
    const bool drained = gpu_stream_drain(f->st);
    for (uint32_t k = 0; k < lanes; k++)
      if (drained)
        kv_pool_trim(f->kv_pool, &s[k]->kv, (uint64_t)s[k]->pos);
      else
        s[k]->broken = true;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&d->ovf, rerr);
    return osmos_fail(err, "DFly2: a GPU call failed (a draft)");
  }
  for (uint32_t k = 0; k < lanes; k++)
    kv_pool_trim(f->kv_pool, &s[k]->kv, (uint64_t)s[k]->pos);
  if (*d->pin_overflow) /* past f16's range: no drafts this pass (a plain round: the answers the same), never the lanes' failure */
  {
    for (uint32_t k = 0; k < lanes; k++)
      counts[k] = 0;
    return overflow_reset(&d->ovf, err);
  }
  for (uint32_t k = 0; k < lanes; k++) /* each lane's drafts while they hold (draft_accept) */
  {
    float cum = 1.0f;
    int c = 0;
    for (; c < (int)most && draft_accept(d->pin_prob[(size_t)c * lanes + k], conf_min, cum_min, &cum); c++)
      drafts[(uint64_t)k * stride + c] = d->pin_pick[(size_t)c * lanes + k],
      conf[(uint64_t)k * stride + c] = d->pin_prob[(size_t)c * lanes + k];
    counts[k] = c;
  }
  return true;
}

int hy4_seq_draft(Hy4Forward *f, Hy4Seq *s, int32_t y, uint32_t most, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR])
{
  if (!f || !drafts || !conf)
    return 0;
  const uint32_t m = lane_most(f, s, y, most);
  int n = 0;
  if (!m)
    return 0;
  return hy4_seq_draft_all(f, &s, &y, 1, m, conf_min, cum_min, drafts, conf, m, &n, err) ? n : -1;
}
