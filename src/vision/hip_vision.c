/* osmos/vision/vision.h: the encoder on the GPU - the projector's weights and the scratch made once, an image's
   forward on its own stream */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#include "osmos/err_hip.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/vit_ops.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/qtype.h"
#include "osmos/vision/image.h"
#include "osmos/vision/mmproj.h"
#include "osmos/vision/qwen3vl.h"
#include "osmos/vision/vision.h"

#define F sizeof(float)
#define SLAB 128 /* mm's widest slab: ffn_down's rows padded to it */

typedef struct VitLayer
{
  float *ln1_w, *ln1_b, *qkv_b, *out_b, *ln2_w, *ln2_b, *up_b, *down_b;
  void *qkv_w, *out_w, *up_w, *down_w;
} VitLayer;

struct OsmosVision
{
  OsmosVisionOpts o;
  MmprojShape s;
  OsmosLedger *ledger;
  GpuBufs bufs;
  hipStream_t stream;
  uint32_t ffp, max_n, max_pos; /* n_ff padded to SLAB; patches at most; rotary positions at most */
  VitLayer *layer;
  float *patch_w, *patch_b, *pos, *post_w, *post_b, *fc1_b, *fc2_b;
  void *fc1_w, *fc2_w;
  float *h, *t, *a, *px, *wts, *cos_t, *sin_t, *out;
  int32_t *taps, *overflow;
  void *x16, *x16_lo, *q16, *k16, *vt16;
  uint8_t *pin; /* pinned: an image's inputs up, its rows down */
  uint64_t pin_bytes;
};

static uint32_t whole(uint32_t n, uint32_t m) { return (n + m - 1) / m * m; }

static bool read_at(const Gguf *g, int *fds, const GgufTensor *t, void *dst, char *err)
{
  if (fds[t->file] < 0)
    fds[t->file] = open(g->paths[t->file], O_RDONLY | O_CLOEXEC);
  const int fd = fds[t->file];
  if (fd < 0)
    return osmos_fail(err, "%s: its file not opened", t->name);
  uint64_t got = 0;
  while (got < t->bytes)
  {
    const ssize_t k = pread(fd, (uint8_t *)dst + got, (size_t)(t->bytes - got), (off_t)(t->offset + got));
    if (k < 0 && errno == EINTR)
      continue;
    if (k <= 0)
      break;
    got += (uint64_t)k;
  }
  return got == t->bytes || osmos_fail(err, "%s: its file's read failed", t->name);
}

static bool device(OsmosVision *v, void *p, uint64_t bytes, const char *what, char *err)
{
  return gpu_bufs_one(&v->bufs, v->ledger, p, bytes) ||
         osmos_fail(err, "%s: GPU memory refused%s%s", what, ledger_why(v->ledger)[0] ? ": " : "",
                    ledger_why(v->ledger));
}

/* t's bytes as stored into new GPU memory at *p (through the host buffer tmp, the largest tensor's size) */
static bool upload(OsmosVision *v, const Gguf *g, int *fds, const GgufTensor *t, void *p, void *tmp, char *err)
{
  return read_at(g, fds, t, tmp, err) && device(v, p, t->bytes, t->name, err) &&
         osmos_hip(hipMemcpy(*(void **)p, tmp, t->bytes, hipMemcpyHostToDevice), err, t->name);
}

/* ffn_down's BF16 rows (n_ff values) each zero-padded to ffp */
static bool upload_down(OsmosVision *v, const Gguf *g, int *fds, const GgufTensor *t, void *p, uint8_t *tmp, char *err)
{
  const uint64_t rows = v->s.n_embd, in = (uint64_t)v->s.n_ff * 2, out = (uint64_t)v->ffp * 2;
  if (!read_at(g, fds, t, tmp, err))
    return false;
  for (uint64_t r = rows; r-- > 0;) /* in place, the last row first: each row moves up, never over one unread */
  {
    memmove(tmp + r * out, tmp + r * in, in);
    memset(tmp + r * out + in, 0, out - in);
  }
  return device(v, p, rows * out, t->name, err) &&
         osmos_hip(hipMemcpy(*(void **)p, tmp, rows * out, hipMemcpyHostToDevice), err, t->name);
}

/* the two temporal slices summed: an image is its frame twice */
static bool upload_patch(OsmosVision *v, const Mmproj *m, int *fds, float *tmp, char *err)
{
  const uint64_t n = gguf_values(m->patch_w0);
  float *w1 = malloc(n * F);
  bool ok = w1 && read_at(m->g, fds, m->patch_w0, tmp, err) && read_at(m->g, fds, m->patch_w1, w1, err);
  if (!w1)
    osmos_fail(err, "v.patch_embd.weight: out of memory");
  for (uint64_t i = 0; ok && i < n; i++)
    tmp[i] = tmp[i] + w1[i];
  free(w1);
  return ok && device(v, &v->patch_w, n * F, "v.patch_embd.weight", err) &&
         osmos_hip(hipMemcpy(v->patch_w, tmp, n * F, hipMemcpyHostToDevice), err, "v.patch_embd.weight");
}

static bool weights(OsmosVision *v, const Mmproj *m, char *err)
{
  uint64_t big = (uint64_t)v->s.n_embd * v->ffp * 2;
  for (size_t i = 0; i < m->g->n_tensors; i++)
    big = m->g->tensors[i].bytes > big ? m->g->tensors[i].bytes : big;
  uint8_t *tmp = malloc(big);
  const Gguf *g = m->g;
  int *fds = malloc((size_t)(g->n_files > 0 ? g->n_files : 1) * sizeof *fds);
  if (!tmp || !fds)
    return free(tmp), free(fds), osmos_fail(err, "the weights' host buffer: out of memory");
  for (int i = 0; i < g->n_files; i++)
    fds[i] = -1;
  bool ok = upload_patch(v, m, fds, (float *)tmp, err) && upload(v, g, fds, m->patch_b, &v->patch_b, tmp, err) &&
            upload(v, g, fds, m->pos, &v->pos, tmp, err) && upload(v, g, fds, m->post_w, &v->post_w, tmp, err) &&
            upload(v, g, fds, m->post_b, &v->post_b, tmp, err) && upload(v, g, fds, m->fc1_w, &v->fc1_w, tmp, err) &&
            upload(v, g, fds, m->fc1_b, &v->fc1_b, tmp, err) && upload(v, g, fds, m->fc2_w, &v->fc2_w, tmp, err) &&
            upload(v, g, fds, m->fc2_b, &v->fc2_b, tmp, err);
  for (uint32_t i = 0; ok && i < v->s.n_layer; i++)
  {
    const MmprojLayer *s = &m->layer[i];
    VitLayer *d = &v->layer[i];
    ok = upload(v, g, fds, s->ln1_w, &d->ln1_w, tmp, err) && upload(v, g, fds, s->ln1_b, &d->ln1_b, tmp, err) &&
         upload(v, g, fds, s->qkv_w, &d->qkv_w, tmp, err) && upload(v, g, fds, s->qkv_b, &d->qkv_b, tmp, err) &&
         upload(v, g, fds, s->out_w, &d->out_w, tmp, err) && upload(v, g, fds, s->out_b, &d->out_b, tmp, err) &&
         upload(v, g, fds, s->ln2_w, &d->ln2_w, tmp, err) && upload(v, g, fds, s->ln2_b, &d->ln2_b, tmp, err) &&
         upload(v, g, fds, s->up_w, &d->up_w, tmp, err) && upload(v, g, fds, s->up_b, &d->up_b, tmp, err) &&
         upload_down(v, g, fds, s->down_w, &d->down_w, tmp, err) && upload(v, g, fds, s->down_b, &d->down_b, tmp, err);
  }
  for (int i = 0; i < g->n_files; i++)
    if (fds[i] >= 0)
      close(fds[i]);
  free(fds);
  free(tmp);
  return ok;
}

/* every matrix a shape mm runs (rows whole tiles, columns whole slabs): checked once, not found at an image */
static bool shapes(const OsmosVision *v, char *err)
{
  const MmprojShape *s = &v->s;
  const uint32_t e = s->n_embd, wide = 4 * e;
  const struct
  {
    const char *what;
    uint32_t rows, cols;
  } mats[] = {{"attn_qkv", 3 * e, e}, {"attn_out", e, e}, {"ffn_up", s->n_ff, e}, {"ffn_down", e, v->ffp},
              {"mm.0", wide, wide},   {"mm.2", s->proj_dim, wide}};
  for (size_t i = 0; i < sizeof mats / sizeof *mats; i++)
    if (!mm_fits(QTYPE_BF16, mats[i].rows, mats[i].cols))
      return osmos_fail(err, "%s: %u x %u BF16, a shape the matmul does not tile", mats[i].what, mats[i].rows,
                        mats[i].cols);
  return true;
}

static bool scratch(OsmosVision *v, char *err)
{
  const MmprojShape *s = &v->s;
  const uint64_t n = v->max_n, n_pad = whole(v->max_n, VIT_QUERIES), e = s->n_embd, k = 3ull * s->patch * s->patch;
  const uint64_t wide_t = 3 * e > s->n_ff ? 3 * e : s->n_ff;
  const uint64_t x16_cols = v->ffp > 4 * e ? v->ffp : 4 * e; /* (the merger's x16: n / 4 rows of 4 e) */
  const uint64_t head = vit_head_bytes((uint32_t)n_pad, s->n_head, s->head_dim);
  const uint64_t tables = (uint64_t)v->max_pos * (s->head_dim / 4) * F;
  const uint64_t out = n / (s->merge * s->merge) * s->proj_dim * F;
  const GpuWant want[] = {
      {&v->h, n * e * F},    {&v->t, n * wide_t * F},  {&v->a, n * e * F},     {&v->px, n * k * F},
      {&v->taps, n * 4 * 4}, {&v->wts, n * 4 * F},     {&v->cos_t, tables},    {&v->sin_t, tables},
      {&v->out, out},        {&v->overflow, 4},        {&v->q16, 2 * head},    {&v->k16, 2 * head},
      {&v->vt16, head},      {&v->x16, (uint64_t)whole((uint32_t)n, VIT_TILE) * x16_cols * 2},
      {&v->x16_lo, (uint64_t)whole((uint32_t)n, VIT_TILE) * v->ffp * 2},
  };
  v->pin_bytes = n * k * F + n * 4 * 4 + n * 4 * F + 2 * tables;
  const uint64_t out_pin = out + 4; /* rows + trailing 4-byte D2H overflow flag */
  v->pin_bytes = v->pin_bytes > out_pin ? v->pin_bytes : out_pin;
  return (gpu_bufs_alloc(&v->bufs, v->ledger, want, sizeof want / sizeof *want) &&
          gpu_bufs_host(&v->bufs, v->ledger, &v->pin, v->pin_bytes)) ||
         osmos_fail(err, "the scratch for %u patches: GPU memory refused%s%s", v->max_n,
                    ledger_why(v->ledger)[0] ? ": " : "", ledger_why(v->ledger));
}

OsmosVision *osmos_vision_create(const OsmosVisionOpts *o, OsmosLedger *ledger, char err[OSMOS_ERR])
{
  if (!o || !o->mmproj || !o->max_pixels || o->min_pixels > o->max_pixels || !o->max_source_pixels)
  {
    osmos_fail(err, "vision: no projector, or pixel bounds out of order");
    return NULL;
  }
  Mmproj *m = mmproj_create(o->mmproj, err);
  if (!m)
    return NULL;
  OsmosVision *v = calloc(1, sizeof *v);
  if (!v || !(v->layer = calloc(m->s.n_layer, sizeof *v->layer)))
  {
    free(v);
    mmproj_destroy(m);
    osmos_fail(err, "vision: out of memory");
    return NULL;
  }
  v->o = *o, v->s = m->s, v->ledger = ledger;
  const uint64_t per = (uint64_t)m->s.patch * m->s.patch, unit = per * m->s.merge * m->s.merge;
  v->ffp = whole(m->s.n_ff, SLAB);
  v->max_n = (uint32_t)(o->max_pixels / unit * (unit / per));
  const uint32_t side = (uint32_t)(VISION_IMAGE_SIDE_MAX / m->s.patch);
  v->max_pos = v->max_n < side ? v->max_n : side;
  bool ok = v->max_n && v->max_n <= MM_X16_ROWS_MAX
                ? true
                : osmos_fail(err, "vision: max_pixels %llu: %u patches, past %u", (unsigned long long)o->max_pixels,
                             v->max_n, MM_X16_ROWS_MAX);
  ok = ok && shapes(v, err) &&
       (hipStreamCreateWithFlags(&v->stream, hipStreamNonBlocking) == hipSuccess ||
        osmos_fail(err, "vision: its stream not made")) &&
       weights(v, m, err) && scratch(v, err);
  mmproj_destroy(m);
  if (!ok)
  {
    osmos_context(err, "vision");
    osmos_vision_destroy(v);
    return NULL;
  }
  return v;
}

void osmos_vision_destroy(OsmosVision *v)
{
  if (!v)
    return;
  if (v->stream)
  {
    (void)hipStreamSynchronize(v->stream);
    (void)hipStreamDestroy(v->stream);
  }
  gpu_bufs_free(&v->bufs);
  free(v->layer);
  free(v);
}

uint32_t osmos_vision_n_embd(const OsmosVision *v) { return v ? v->s.proj_dim : 0; }

void osmos_vision_shape(const OsmosVision *v, uint32_t *patch, uint32_t *merge, uint32_t *n_embd_v, float *mean,
                        float *std)
{
  *patch = v->s.patch, *merge = v->s.merge, *n_embd_v = v->s.n_embd;
  memcpy(mean, v->s.mean, sizeof v->s.mean);
  memcpy(std, v->s.std, sizeof v->s.std);
}

void osmos_vision_embeds_free(OsmosVisionEmbeds *e)
{
  if (!e)
    return;
  free(e->rows);
  e->rows = NULL;
}

static bool tap(OsmosVision *v, float *host, const float *dev, uint64_t bytes, char *err)
{
  return !host || osmos_hip(hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost, v->stream), err, "a tap's copy");
}

#define RUN(call, what) (ok = ok && ((call) || osmos_fail(err, "%s: not launched", what)))

static bool block(OsmosVision *v, const VitLayer *L, uint32_t n, uint32_t gw, char *err)
{
  const MmprojShape *s = &v->s;
  const uint32_t e = s->n_embd, n_pad = whole(n, VIT_QUERIES);
  const float scale = 1.0f / sqrtf((float)s->head_dim);
  bool ok = true;
  RUN(vit_layernorm(v->h, n, e, L->ln1_w, L->ln1_b, s->eps, NULL, v->x16, 1, v->overflow, v->stream), "ln1");
  RUN(mm_tokens_x16(QTYPE_BF16, L->qkv_w, 3 * e, v->t, 3 * e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "qkv");
  RUN(vit_qkv_rope(v->t, L->qkv_b, n, n_pad, s->n_head, s->head_dim, gw, s->merge, v->cos_t, v->sin_t, v->q16,
                   v->k16, v->vt16, v->overflow, v->stream),
      "rope");
  RUN(vit_attn(v->q16, v->k16, v->vt16, n, n_pad, s->n_head, s->head_dim, scale, v->x16, v->overflow, v->stream),
      "attention");
  if (e < 2048 && e % 64 == 0)
    RUN(vit_out_residual(L->out_w, e, e, v->x16, n, L->out_b, v->h, v->stream), "attn_out");
  else
  {
    RUN(mm_tokens_x16(QTYPE_BF16, L->out_w, e, v->a, e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "attn_out");
    RUN(vit_residual(v->h, v->a, NULL, L->out_b, n, e, v->stream), "residual");
  }
  /* up + bias + GELU fused into dual-part f16 (x16, x16_lo) when Short<kBF16> applies (zero intermediate v->t write;
     ln2 stages its tiled f16 into v->t which is strictly larger than whole(n,16)*e*2 for all n >= 4);
     down fuses both parts into one weight read + bias + residual (DESIGN.md, "the vision encoder") */
  if (e < 2048 && e % 64 == 0 && s->n_ff % VIT_TILE == 0 &&
      (uint64_t)whole(n, VIT_TILE) * e * 2 <= (uint64_t)n * (3 * e > s->n_ff ? 3 * e : s->n_ff) * F)
  {
    RUN(vit_layernorm(v->h, n, e, L->ln2_w, L->ln2_b, s->eps, NULL, v->t, 1, v->overflow, v->stream), "ln2");
    RUN(vit_up_bias_act(L->up_w, s->n_ff, e, v->t, n, L->up_b, VIT_GELU_TANH, v->x16, v->x16_lo, v->ffp, v->overflow,
                        v->stream),
        "up_gelu");
  }
  else
  {
    RUN(vit_layernorm(v->h, n, e, L->ln2_w, L->ln2_b, s->eps, NULL, v->x16, 1, v->overflow, v->stream), "ln2");
    RUN(mm_tokens_x16(QTYPE_BF16, L->up_w, s->n_ff, v->t, s->n_ff, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "up");
    RUN(vit_bias_act(v->t, n, s->n_ff, s->n_ff, L->up_b, VIT_GELU_TANH, v->x16, v->x16_lo, v->ffp, v->overflow,
                     v->stream),
        "gelu");
  }
  if (e % VIT_TILE == 0 && v->ffp >= 2048 && v->ffp % 128 == 0)
    RUN(vit_down_residual(L->down_w, e, v->ffp, v->x16, v->x16_lo, n, L->down_b, v->h, v->stream), "down");
  else
  {
    RUN(mm_tokens_x16(QTYPE_BF16, L->down_w, e, v->a, e, NULL, 0, NULL, 0, v->ffp, v->x16, n, v->stream), "down");
    RUN(mm_tokens_x16(QTYPE_BF16, L->down_w, e, v->t, e, NULL, 0, NULL, 0, v->ffp, v->x16_lo, n, v->stream), "down");
    RUN(vit_residual(v->h, v->a, v->t, L->down_b, n, e, v->stream), "residual");
  }
  return ok;
}

bool osmos_vision_encode_patches(OsmosVision *v, const float *patches, uint32_t gh, uint32_t gw,
                                 const OsmosVisionTaps *taps, OsmosVisionEmbeds *out, char err[OSMOS_ERR])
{
  const MmprojShape *s = &v->s;
  const uint32_t n = gh * gw, mg = s->merge, e = s->n_embd, wide = mg * mg * e, quarter = s->head_dim / 4;
  if (!patches || !out || !gh || !gw || gh % mg || gw % mg || (uint64_t)gh * gw > v->max_n ||
      gh > v->max_pos || gw > v->max_pos)
    return osmos_fail(err, "vision: a %ux%u patch grid (whole %u-blocks, %u patches / side %u at most)", gw, gh, mg,
                      v->max_n, v->max_pos);
  const uint32_t m = n / (mg * mg), n_pos = gh > gw ? gh : gw;
  const uint64_t k = 3ull * s->patch * s->patch, px = (uint64_t)n * k * F, tb = (uint64_t)n_pos * quarter * F;
  float *rows = malloc((uint64_t)m * s->proj_dim * F);
  if (!rows)
    return osmos_fail(err, "vision: the rows' memory");
  /* the inputs through the pinned buffer: the patches, the position taps, the rotary tables */
  uint8_t *p = v->pin;
  float *ppx = (float *)p, *pwt = (float *)(p + px + (uint64_t)n * 16), *pcos = (float *)(p + px + (uint64_t)n * 32);
  int32_t *ptaps = (int32_t *)(p + px);
  if (patches != ppx)
    memcpy(ppx, patches, px);
  qwen3vl_pos_taps(gh, gw, mg, s->pos_side, ptaps, pwt);
  qwen3vl_rope_tables(s->head_dim, MMPROJ_ROPE_THETA, n_pos, pcos, (float *)((uint8_t *)pcos + tb));
  bool ok = osmos_hip(hipMemsetAsync(v->overflow, 0, 4, v->stream), err, "the overflow flag") &&
            osmos_hip(hipMemcpyAsync(v->px, ppx, px, hipMemcpyHostToDevice, v->stream), err, "the patches") &&
            osmos_hip(hipMemcpyAsync(v->taps, ptaps, (uint64_t)n * 16, hipMemcpyHostToDevice, v->stream), err,
                      "the position taps") &&
            osmos_hip(hipMemcpyAsync(v->wts, pwt, (uint64_t)n * 16, hipMemcpyHostToDevice, v->stream), err,
                      "the position weights") &&
            osmos_hip(hipMemcpyAsync(v->cos_t, pcos, tb, hipMemcpyHostToDevice, v->stream), err, "the rotary") &&
            osmos_hip(hipMemcpyAsync(v->sin_t, (uint8_t *)pcos + tb, tb, hipMemcpyHostToDevice, v->stream), err,
                      "the rotary");
  RUN(vit_patch_embed(v->px, n, (uint32_t)k, v->patch_w, v->patch_b, e, v->taps, v->wts, v->pos, v->h, v->stream),
      "patch embedding");
  ok = ok && tap(v, taps ? taps->embed : NULL, v->h, (uint64_t)n * e * F, err);
  for (uint32_t i = 0; ok && i < s->n_layer; i++)
  {
    ok = block(v, &v->layer[i], n, gw, err);
    ok = ok && tap(v, taps && i == 0 ? taps->block_first : NULL, v->h, (uint64_t)n * e * F, err) &&
         tap(v, taps && i + 1 == s->n_layer ? taps->block_last : NULL, v->h, (uint64_t)n * e * F, err) &&
         tap(v, taps && taps->blocks ? taps->blocks + (uint64_t)i * n * e : NULL, v->h, (uint64_t)n * e * F, err);
  }
  RUN(vit_layernorm(v->h, n, e, v->post_w, v->post_b, s->eps, taps && taps->post_ln ? v->a : NULL, v->x16, mg * mg,
                    v->overflow, v->stream),
      "the merger's norm");
  ok = ok && tap(v, taps ? taps->post_ln : NULL, v->a, (uint64_t)n * e * F, err);
  RUN(mm_tokens_x16(QTYPE_BF16, v->fc1_w, wide, v->t, wide, NULL, 0, NULL, 0, wide, v->x16, m, v->stream), "mm.0");
  RUN(vit_bias_act(v->t, m, wide, wide, v->fc1_b, VIT_GELU_ERF, v->x16, NULL, wide, v->overflow, v->stream), "gelu");
  RUN(mm_tokens_x16(QTYPE_BF16, v->fc2_w, s->proj_dim, v->out, s->proj_dim, NULL, 0, NULL, 0, wide, v->x16, m,
                    v->stream),
      "mm.2");
  RUN(vit_bias(v->out, v->fc2_b, m, s->proj_dim, v->stream), "mm.2's bias");
  int32_t *flag = (int32_t *)(v->pin + (uint64_t)m * s->proj_dim * F);
  ok = ok &&
       osmos_hip(hipMemcpyAsync(v->pin, v->out, (uint64_t)m * s->proj_dim * F, hipMemcpyDeviceToHost, v->stream),
                 err, "the rows' copy") &&
       osmos_hip(hipMemcpyAsync(flag, v->overflow, 4, hipMemcpyDeviceToHost, v->stream), err, "the overflow flag") &&
       osmos_hip(hipStreamSynchronize(v->stream), err, "the encode");
  ok = ok && (!*flag || osmos_fail(err, "vision: an activation past f16's range (refused)"));
  if (!ok)
  {
    (void)hipStreamSynchronize(v->stream);
    free(rows);
    return false;
  }
  memcpy(rows, v->pin, (uint64_t)m * s->proj_dim * F);
  *out = (OsmosVisionEmbeds){m, s->proj_dim, 1, gh / mg, gw / mg, rows};
  return true;
}

/* smart_resize's size within the scratch: it can land past max_pixels (transformers' own: a thin side raised to the
   factor, both sides rounded up to min_pixels) - refused here, before the patches are written into v->pin (sized to
   max_n patches at create), not after */
static bool resized_fits(const OsmosVision *v, uint32_t h, uint32_t w, char err[OSMOS_ERR])
{
  const uint32_t gh = h / v->s.patch, gw = w / v->s.patch;
  return ((uint64_t)gh * gw <= v->max_n && gh <= v->max_pos && gw <= v->max_pos) ||
         osmos_fail(err, "vision: an image resized to %ux%u: %ux%u patches, past the encoder's %u (side %u at most; "
                         "its max_pixels, --vision-tokens)", w, h, gw, gh, v->max_n, v->max_pos);
}

bool osmos_vision_encode(OsmosVision *v, const uint8_t *bytes, size_t len, OsmosVisionEmbeds *out,
                         char err[OSMOS_ERR])
{
  if (!v || !out)
    return osmos_fail(err, "vision: no encoder");
  VisionImage *im = vision_image_decode(bytes, len, v->o.max_source_pixels, err), *sized = NULL;
  const uint32_t factor = v->s.patch * v->s.merge;
  uint32_t h = 0, w = 0;
  /* write patches directly into pinned staging buffer (v->pin) to avoid a second full-image malloc + memcpy */
  float *patches = (float *)v->pin;
  bool ok = im && qwen3vl_smart_resize(im->height, im->width, factor, v->o.min_pixels, v->o.max_pixels, &h, &w, err) &&
            resized_fits(v, h, w, err) && (sized = vision_image_resize(im, w, h, err)) &&
            qwen3vl_patches(sized, v->s.patch, v->s.merge, v->s.mean, v->s.std, patches, err) &&
            osmos_vision_encode_patches(v, patches, h / v->s.patch, w / v->s.patch, NULL, out, err);
  vision_image_destroy(sized);
  vision_image_destroy(im);
  return ok;
}
