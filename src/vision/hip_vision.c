/* osmos/vision/vision.h: the encoder on the GPU - the projector's weights and the scratch made once, an image's
   forward on its own stream */
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <hip/hip_runtime_api.h>

#include "hip_vision_impl.h"
#include "osmos/err_hip.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/vit_ops.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/qtype.h"
#include "osmos/model/tensor.h"
#include "osmos/vision/image.h"
#include "osmos/vision/mmproj.h"
#include "osmos/vision/muse.h"
#include "osmos/vision/pixtral.h"
#include "osmos/vision/qwen3vl.h"
#include "osmos/vision/vision.h"

#define F VISION_F
#define SLAB VISION_SLAB

static uint32_t whole(uint32_t n, uint32_t m) { return vision_whole(n, m); }

static void close_fds(OsmosVision *v)
{
  for (int i = 0; v->fds && i < v->n_fds; i++)
    if (v->fds[i] >= 0)
      close(v->fds[i]);
  free(v->fds);
  v->fds = NULL, v->n_fds = 0;
}

static bool open_fds(OsmosVision *v, const Gguf *g, char *err)
{
  const int n = g->n_files;
  v->fds = malloc((size_t)(n > 0 ? n : 1) * sizeof *v->fds);
  if (!v->fds)
    return osmos_fail(err, "vision: out of memory");
  v->n_fds = n;
  for (int i = 0; i < n; i++)
    v->fds[i] = -1;
  for (int i = 0; i < n; i++)
    if ((v->fds[i] = open(g->paths[i], O_RDONLY | O_CLOEXEC)) < 0)
      return osmos_fail(err, "%s: its file not opened", g->paths[i]);
  return true;
}

static bool read_at(const int *fds, const GgufTensor *t, void *dst, char *err)
{
  const int fd = fds[t->file];
  if (fd < 0)
    return osmos_fail(err, "%s: its file not opened", t->name);
  return tensor_read_fd(fd, t, dst) || osmos_fail(err, "%s: its file's read failed", t->name);
}

static bool device(OsmosVision *v, void *p, uint64_t bytes, const char *what, char *err)
{
  return gpu_bufs_one(&v->bufs, v->ledger, p, bytes) ||
         osmos_fail(err, "%s: GPU memory refused%s%s", what, ledger_why(v->ledger)[0] ? ": " : "",
                    ledger_why(v->ledger));
}

/* t's bytes as stored into new GPU memory at *p (through the host buffer tmp, the largest tensor's size) */
bool vision_upload(OsmosVision *v, const int *fds, const GgufTensor *t, void *p, void *tmp, char *err)
{
  return read_at(fds, t, tmp, err) && device(v, p, t->bytes, t->name, err) &&
         osmos_hip(hipMemcpy(*(void **)p, tmp, t->bytes, hipMemcpyHostToDevice), err, t->name);
}

/* ffn_down's BF16 rows (n_ff values) each zero-padded to ffp */
bool vision_upload_down(OsmosVision *v, const int *fds, const GgufTensor *t, void *p, uint8_t *tmp, char *err)
{
  const uint64_t rows = v->s.n_embd, in = (uint64_t)v->s.n_ff * 2, out = (uint64_t)v->ffp * 2;
  if (!read_at(fds, t, tmp, err))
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
bool vision_upload_patch(OsmosVision *v, const Mmproj *m, const int *fds, float *tmp, char *err)
{
  const uint64_t n = gguf_values(m->patch_w0);
  float *w1 = malloc(n * F);
  bool ok = w1 && read_at(fds, m->patch_w0, tmp, err) && read_at(fds, m->patch_w1, w1, err);
  if (!w1)
    osmos_fail(err, "v.patch_embd.weight: out of memory");
  for (uint64_t i = 0; ok && i < n; i++)
    tmp[i] = tmp[i] + w1[i];
  free(w1);
  return ok && device(v, &v->patch_w, n * F, "v.patch_embd.weight", err) &&
         osmos_hip(hipMemcpy(v->patch_w, tmp, n * F, hipMemcpyHostToDevice), err, "v.patch_embd.weight");
}

/* decode a BF16 1-D vector from disk into a host F32 buffer (Pixtral img_break / img_end) */
static bool read_bf16_host(const int *fds, const GgufTensor *t, float **out, uint8_t *tmp, char *err)
{
  const uint64_t n = gguf_values(t);
  if (!read_at(fds, t, tmp, err))
    return false;
  float *dst = malloc(n * F);
  if (!dst)
    return osmos_fail(err, "%s: out of memory", t->name);
  const uint16_t *src = (const uint16_t *)tmp;
  for (uint64_t i = 0; i < n; i++)
  {
    const uint32_t u = (uint32_t)src[i] << 16;
    memcpy(&dst[i], &u, 4);
  }
  *out = dst;
  return true;
}

static bool weights(OsmosVision *v, const Mmproj *m, const int *fds, char *err)
{
  uint64_t big = (uint64_t)v->s.n_embd * v->ffp * 2;
  for (size_t i = 0; i < m->g->n_tensors; i++)
    big = m->g->tensors[i].bytes > big ? m->g->tensors[i].bytes : big;
  uint8_t *tmp = malloc(big);
  if (!tmp)
    return osmos_fail(err, "the weights' host buffer: out of memory");
  bool ok = true;
  if (v->s.kind == MMPROJ_KIND_PIXTRAL)
  {
    ok = vision_upload(v, fds, m->patch_w0, &v->patch_w, tmp, err) &&
         vision_upload(v, fds, m->pre_w, &v->pre_w, tmp, err) &&
         vision_upload(v, fds, m->post_w, &v->post_w, tmp, err) &&
         vision_upload(v, fds, m->merger_w, &v->merger_w, tmp, err) &&
         vision_upload(v, fds, m->fc1_w, &v->fc1_w, tmp, err) &&
         vision_upload(v, fds, m->fc2_w, &v->fc2_w, tmp, err) &&
         read_bf16_host(fds, m->img_break, &v->img_break_h, tmp, err) &&
         read_bf16_host(fds, m->img_end, &v->img_end_h, tmp, err);
    for (uint32_t i = 0; ok && i < v->s.n_layer; i++)
    {
      const MmprojLayer *s = &m->layer[i];
      VitLayer *d = &v->layer[i];
      ok = vision_upload(v, fds, s->ln1_w, &d->ln1_w, tmp, err) &&
           vision_upload(v, fds, s->qkv_w, &d->qkv_w, tmp, err) &&
           vision_upload(v, fds, s->out_w, &d->out_w, tmp, err) &&
           vision_upload(v, fds, s->ln2_w, &d->ln2_w, tmp, err) &&
           vision_upload(v, fds, s->gate_w, &d->gate_w, tmp, err) &&
           vision_upload(v, fds, s->up_w, &d->up_w, tmp, err) &&
           vision_upload_down(v, fds, s->down_w, &d->down_w, tmp, err);
    }
  }
  else if (v->s.kind == MMPROJ_KIND_MUSE)
    ok = vision_muse_upload(v, m, fds, tmp, err);
  else
  {
    ok = vision_upload_patch(v, m, fds, (float *)tmp, err) &&
         vision_upload(v, fds, m->patch_b, &v->patch_b, tmp, err) &&
         vision_upload(v, fds, m->pos, &v->pos, tmp, err) &&
         vision_upload(v, fds, m->post_w, &v->post_w, tmp, err) &&
         vision_upload(v, fds, m->post_b, &v->post_b, tmp, err) &&
         vision_upload(v, fds, m->fc1_w, &v->fc1_w, tmp, err) &&
         vision_upload(v, fds, m->fc1_b, &v->fc1_b, tmp, err) &&
         vision_upload(v, fds, m->fc2_w, &v->fc2_w, tmp, err) &&
         vision_upload(v, fds, m->fc2_b, &v->fc2_b, tmp, err);
    for (uint32_t i = 0; ok && i < v->s.n_layer; i++)
    {
      const MmprojLayer *s = &m->layer[i];
      VitLayer *d = &v->layer[i];
      ok = vision_upload(v, fds, s->ln1_w, &d->ln1_w, tmp, err) &&
           vision_upload(v, fds, s->ln1_b, &d->ln1_b, tmp, err) &&
           vision_upload(v, fds, s->qkv_w, &d->qkv_w, tmp, err) &&
           vision_upload(v, fds, s->qkv_b, &d->qkv_b, tmp, err) &&
           vision_upload(v, fds, s->out_w, &d->out_w, tmp, err) &&
           vision_upload(v, fds, s->out_b, &d->out_b, tmp, err) &&
           vision_upload(v, fds, s->ln2_w, &d->ln2_w, tmp, err) &&
           vision_upload(v, fds, s->ln2_b, &d->ln2_b, tmp, err) &&
           vision_upload(v, fds, s->up_w, &d->up_w, tmp, err) &&
           vision_upload(v, fds, s->up_b, &d->up_b, tmp, err) &&
           vision_upload_down(v, fds, s->down_w, &d->down_w, tmp, err) &&
           vision_upload(v, fds, s->down_b, &d->down_b, tmp, err);
    }
  }
  free(tmp);
  return ok;
}

/* every matrix a shape mm runs (rows whole tiles, columns whole slabs): checked once, not found at an image */
static bool shapes(const OsmosVision *v, const Mmproj *m, char *err)
{
  const MmprojShape *s = &v->s;
  const uint32_t e = s->n_embd, wide = 4 * e;
  if (s->kind == MMPROJ_KIND_MUSE)
    return vision_muse_shapes(v, m, err);
  if (s->kind == MMPROJ_KIND_PIXTRAL)
  {
    const struct
    {
      const char *what;
      uint32_t rows, cols;
    } mats[] = {{"attn_qkv", 3 * e, e},  {"attn_out", e, e},         {"ffn_gate", s->n_ff, e},
                {"ffn_up", s->n_ff, e},  {"ffn_down", e, v->ffp},    {"mm.patch_merger", e, wide},
                {"mm.0", s->proj_dim, e}, {"mm.2", s->proj_dim, s->proj_dim}};
    for (size_t i = 0; i < sizeof mats / sizeof *mats; i++)
      if (!mm_fits(QTYPE_BF16, mats[i].rows, mats[i].cols))
        return osmos_fail(err, "%s: %u x %u BF16, a shape the matmul does not tile", mats[i].what, mats[i].rows,
                          mats[i].cols);
    return true;
  }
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

#define SCRATCH_BUFS 17

/* shared scratch plan: one shape for both exact byte accounting (osmos_vision_bytes) and GPU allocation (scratch) */
static void scratch_plan(OsmosVision *v, GpuWant want[SCRATCH_BUFS], uint64_t *tables_out, uint64_t *pin_out)
{
  const MmprojShape *s = &v->s;
  const bool is_pixtral = s->kind == MMPROJ_KIND_PIXTRAL;
  const bool is_muse = s->kind == MMPROJ_KIND_MUSE;
  const uint64_t n = v->max_n, n_pad = whole(v->max_n, VIT_QUERIES), e = s->n_embd, k = 3ull * s->patch * s->patch;
  const uint64_t ff_t = is_pixtral ? 2ull * s->n_ff : (uint64_t)s->n_ff;
  const uint64_t mid_t = is_muse ? ((uint64_t)s->mm_mid + 3u) / 4u : 0;
  const uint64_t proj_t = is_pixtral ? ((uint64_t)s->proj_dim + 3u) / 4u : 0;
  uint64_t wide_t = 3 * e > ff_t ? 3 * e : ff_t;
  if (mid_t > wide_t)
    wide_t = mid_t;
  if (proj_t > wide_t)
    wide_t = proj_t;
  uint64_t x16_cols = v->ffp > 4 * e ? v->ffp : 4 * e; /* (the merger's x16: n / 4 rows of 4 e) */
  if (s->mm_mid > x16_cols)
    x16_cols = s->mm_mid;
  if (is_pixtral && s->proj_dim > x16_cols)
    x16_cols = s->proj_dim;
  const uint64_t head = vit_head_bytes((uint32_t)n_pad, s->n_head, s->head_dim);
  const uint64_t rt_rows = is_muse ? (uint64_t)v->max_pos + 1u : (uint64_t)v->max_pos;
  const uint64_t tables = rt_rows * (s->head_dim / 4) * F;
  const uint64_t rt_bytes = is_pixtral ? 2 * tables : tables; /* Pixtral: [H | W] rotary tables */
  const uint64_t out = n / (s->merge * s->merge) * s->proj_dim * F;
  const GpuWant w[SCRATCH_BUFS] = {
      {&v->h, n * e * F},    {&v->t, n * wide_t * F},  {&v->a, n * e * F},     {&v->px, n * k * F},
      {&v->taps, is_pixtral ? 0 : n * 4 * 4},          {&v->wts, is_pixtral ? 0 : n * 4 * F},
      {&v->muse_idx, is_muse ? n * 20u : 0},
      {&v->cos_t, rt_bytes}, {&v->sin_t, rt_bytes},    {&v->out, out},         {&v->overflow, 4},
      {&v->q16, 2 * head},   {&v->k16, 2 * head},      {&v->vt16, head},
      {&v->x16, (uint64_t)whole((uint32_t)n, VIT_TILE) * x16_cols * 2},
      {&v->x16_lo, (uint64_t)whole((uint32_t)n, VIT_TILE) * v->ffp * 2},
      {&v->row_scale, is_pixtral ? n * F : 0},
  };
  memcpy(want, w, sizeof w);
  const uint64_t in_pin = n * k * F + (is_pixtral ? 0 : n * 4 * 4 + n * 4 * F) + (is_muse ? n * 24u : 0);
  const uint64_t out_pin = out + 4; /* rows + trailing 4-byte D2H overflow flag */
  *tables_out = tables;
  *pin_out = in_pin > out_pin ? in_pin : out_pin;
}

static uint64_t calc_bytes(OsmosVision *v, const Mmproj *m)
{
  uint64_t total = 0;
  const uint64_t down_padded = (uint64_t)v->s.n_embd * v->ffp * 2;
  if (v->s.kind == MMPROJ_KIND_PIXTRAL)
  {
    const uint64_t top[] = {m->patch_w0->bytes, m->pre_w->bytes, m->post_w->bytes, m->merger_w->bytes,
                            m->fc1_w->bytes, m->fc2_w->bytes};
    for (size_t i = 0; i < sizeof top / sizeof *top; i++)
      total += top[i] + GPU_BUFS_PAD;
    for (uint32_t i = 0; i < v->s.n_layer; i++)
    {
      const MmprojLayer *s = &m->layer[i];
      const uint64_t lay[] = {s->ln1_w->bytes, s->qkv_w->bytes, s->out_w->bytes, s->ln2_w->bytes,
                              s->gate_w->bytes, s->up_w->bytes, down_padded};
      for (size_t k = 0; k < sizeof lay / sizeof *lay; k++)
        total += lay[k] + GPU_BUFS_PAD;
    }
  }
  else if (v->s.kind == MMPROJ_KIND_MUSE)
    total = vision_muse_weight_bytes(v, m);
  else
  {
    const uint64_t top[] = {gguf_values(m->patch_w0) * F, m->patch_b->bytes, m->pos->bytes, m->post_w->bytes,
                            m->post_b->bytes, m->fc1_w->bytes, m->fc1_b->bytes, m->fc2_w->bytes, m->fc2_b->bytes};
    for (size_t i = 0; i < sizeof top / sizeof *top; i++)
      total += top[i] + GPU_BUFS_PAD;
    for (uint32_t i = 0; i < v->s.n_layer; i++)
    {
      const MmprojLayer *s = &m->layer[i];
      const uint64_t lay[] = {s->ln1_w->bytes, s->ln1_b->bytes, s->qkv_w->bytes, s->qkv_b->bytes,
                              s->out_w->bytes, s->out_b->bytes, s->ln2_w->bytes, s->ln2_b->bytes,
                              s->up_w->bytes,  s->up_b->bytes,  down_padded,     s->down_b->bytes};
      for (size_t k = 0; k < sizeof lay / sizeof *lay; k++)
        total += lay[k] + GPU_BUFS_PAD;
    }
  }
  GpuWant want[SCRATCH_BUFS];
  uint64_t tables = 0, pin = 0;
  scratch_plan(v, want, &tables, &pin);
  for (size_t i = 0; i < SCRATCH_BUFS; i++)
    total += want[i].bytes + GPU_BUFS_PAD;
  total += pin + GPU_BUFS_PAD;
  return total;
}

static bool scratch(OsmosVision *v, char *err)
{
  const MmprojShape *s = &v->s;
  GpuWant want[SCRATCH_BUFS];
  uint64_t tables = 0;
  scratch_plan(v, want, &tables, &v->pin_bytes);
  if (!gpu_bufs_alloc(&v->bufs, v->ledger, want, SCRATCH_BUFS) ||
      !gpu_bufs_host(&v->bufs, v->ledger, &v->pin, v->pin_bytes))
    return osmos_fail(err, "the scratch for %u patches: GPU memory refused%s%s", v->max_n,
                      ledger_why(v->ledger)[0] ? ": " : "", ledger_why(v->ledger));
  /* precompute static rotary tables up to max_pos once (row p is independent of image dimensions) */
  if (s->kind == MMPROJ_KIND_PIXTRAL)
  {
    float *rtmp = malloc(4 * tables);
    if (!rtmp)
      return osmos_fail(err, "the rotary tables: out of memory");
    float *ch = rtmp, *cw = (float *)((uint8_t *)rtmp + tables);
    float *sh = (float *)((uint8_t *)rtmp + 2 * tables), *sw = (float *)((uint8_t *)rtmp + 3 * tables);
    pixtral_rope_tables(s->head_dim, s->rope_theta, v->max_pos, ch, sh, cw, sw);
    const bool rok = osmos_hip(hipMemcpy(v->cos_t, ch, 2 * tables, hipMemcpyHostToDevice), err, "the rotary") &&
                     osmos_hip(hipMemcpy(v->sin_t, sh, 2 * tables, hipMemcpyHostToDevice), err, "the rotary");
    free(rtmp);
    return rok;
  }
  float *rtmp = malloc(2 * tables);
  if (!rtmp)
    return osmos_fail(err, "the rotary tables: out of memory");
  float *hsin = (float *)((uint8_t *)rtmp + tables);
  const uint32_t rt_rows = s->kind == MMPROJ_KIND_MUSE ? v->max_pos + 1u : v->max_pos;
  qwen3vl_rope_tables(s->head_dim, s->rope_theta, rt_rows, rtmp, hsin);
  const bool rok = osmos_hip(hipMemcpy(v->cos_t, rtmp, tables, hipMemcpyHostToDevice), err, "the rotary") &&
                   osmos_hip(hipMemcpy(v->sin_t, hsin, tables, hipMemcpyHostToDevice), err, "the rotary");
  free(rtmp);
  return rok;
}

static void unmaterialize(OsmosVision *v)
{
  if (v->stream)
  {
    (void)hipStreamSynchronize(v->stream);
    (void)hipStreamDestroy(v->stream);
    v->stream = NULL;
  }
  gpu_bufs_free(&v->bufs);
  free(v->img_break_h), free(v->img_end_h); /* read again with the weights: a failed load's retry doesn't leak them */
  v->img_break_h = v->img_end_h = NULL;
  v->ready = false;
}

static bool ensure_loaded(OsmosVision *v, char *err)
{
  if (v->ready)
    return true;
  if (!v->m || !v->fds)
    return osmos_fail(err, "vision: projector metadata unavailable");
  const bool ok = (hipStreamCreateWithFlags(&v->stream, hipStreamNonBlocking) == hipSuccess ||
                   osmos_fail(err, "vision: its stream not made")) &&
                  weights(v, v->m, v->fds, err) && scratch(v, err) &&
                  osmos_hip(hipStreamSynchronize(NULL), err, "the load");
  if (!ok)
  {
    unmaterialize(v);
    osmos_context(err, "vision");
    return false;
  }
  close_fds(v);
  mmproj_destroy(v->m);
  v->m = NULL;
  v->ready = true;
  return true;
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
  v->o = *o, v->o.mmproj = NULL, v->s = m->s, v->ledger = ledger, v->m = m;
  const uint64_t per = (uint64_t)m->s.patch * m->s.patch, unit = per * m->s.merge * m->s.merge;
  v->ffp = whole(m->s.n_ff, SLAB);
  const uint64_t max_n = o->max_pixels / unit * (unit / per);
  const uint32_t side = (uint32_t)(VISION_IMAGE_SIDE_MAX / m->s.patch);
  bool ok = max_n && max_n <= MM_X16_ROWS_MAX
                ? true
                : osmos_fail(err, "vision: max_pixels %llu: %llu patches, past %u", (unsigned long long)o->max_pixels,
                             (unsigned long long)max_n, MM_X16_ROWS_MAX);
  v->max_n = ok ? (uint32_t)max_n : 0;
  v->max_pos = v->max_n < side ? v->max_n : side;
  ok = ok && shapes(v, m, err) && open_fds(v, m->g, err);
  if (ok)
    v->need_bytes = calc_bytes(v, m);
  if (ok && !o->lazy)
    ok = ensure_loaded(v, err);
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
  unmaterialize(v);
  close_fds(v);
  mmproj_destroy(v->m);
  free(v->layer);
  free(v);
}

uint32_t osmos_vision_n_embd(const OsmosVision *v) { return v ? v->s.proj_dim : 0; }
uint64_t osmos_vision_bytes(const OsmosVision *v) { return v ? v->need_bytes : 0; }
bool osmos_vision_loaded(const OsmosVision *v) { return v ? v->ready : false; }

void osmos_vision_shape(const OsmosVision *v, uint32_t *patch, uint32_t *merge, uint32_t *n_embd_v, float *mean,
                        float *std)
{
  *patch = v->s.patch, *merge = v->s.merge, *n_embd_v = v->s.n_embd;
  memcpy(mean, v->s.mean, sizeof v->s.mean);
  memcpy(std, v->s.std, sizeof v->s.std);
}

MmprojKind osmos_vision_kind(const OsmosVision *v) { return v ? v->s.kind : MMPROJ_KIND_QWEN3VL; }

uint32_t osmos_vision_default_tokens(const OsmosVision *v)
{
  return osmos_vision_default_tokens_for_kind(osmos_vision_kind(v));
}

void osmos_vision_meta(const OsmosVision *v, uint32_t *pos_side, uint32_t *image_size)
{
  if (pos_side)
    *pos_side = v ? v->s.pos_side : 0u;
  if (image_size)
    *image_size = v ? v->s.image_size : 0u;
}

void osmos_vision_embeds_free(OsmosVisionEmbeds *e)
{
  if (!e)
    return;
  free(e->rows);
  e->rows = NULL;
}

bool vision_tap(OsmosVision *v, float *host, const float *dev, uint64_t bytes, char *err)
{
  return !host || osmos_hip(hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost, v->stream), err, "a tap's copy");
}

bool vision_layer_taps(OsmosVision *v, const OsmosVisionTaps *taps, uint32_t i, uint32_t n, char *err)
{
  if (!taps)
    return true;
  const uint64_t bytes = (uint64_t)n * v->s.n_embd * F;
  return vision_tap(v, i == 0 ? taps->block_first : NULL, v->h, bytes, err) &&
         vision_tap(v, i + 1u == v->s.n_layer ? taps->block_last : NULL, v->h, bytes, err) &&
         vision_tap(v, taps->blocks ? taps->blocks + (uint64_t)i * n * v->s.n_embd : NULL, v->h, bytes, err);
}

#define RUN(call, what) (ok = ok && ((call) || osmos_fail(err, "%s: not launched", what)))

static bool block_pixtral(OsmosVision *v, const VitLayer *L, uint32_t n, uint32_t gw, char *err)
{
  const MmprojShape *s = &v->s;
  const uint32_t e = s->n_embd, ff = s->n_ff, n_pad = whole(n, VIT_QUERIES);
  const uint64_t rstride = (uint64_t)v->max_pos * (s->head_dim / 4u);
  const float scale = 1.0f / sqrtf((float)s->head_dim);
  bool ok = true;
  RUN(vit_rmsnorm(v->h, n, e, L->ln1_w, s->eps, NULL, v->x16, 1, v->overflow, v->stream), "ln1");
  RUN(mm_tokens_x16(QTYPE_BF16, L->qkv_w, 3 * e, v->t, 3 * e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "qkv");
  RUN(vit_qkv_rope_2d(v->t, NULL, n, n_pad, s->n_head, s->head_dim, gw, s->merge, v->cos_t, v->sin_t,
                      v->cos_t + rstride, v->sin_t + rstride, v->q16, v->k16, v->vt16, v->overflow, v->stream),
      "rope");
  RUN(vit_attn(v->q16, v->k16, v->vt16, n, n_pad, s->n_head, s->head_dim, scale, v->x16, v->overflow, v->stream),
      "attention");
  RUN(mm_tokens_x16(QTYPE_BF16, L->out_w, e, v->a, e, NULL, 0, NULL, 0, e, v->x16, n, v->stream), "attn_out");
  RUN(vit_residual(v->h, v->a, NULL, NULL, NULL, n, e, v->stream), "residual");

  RUN(vit_rmsnorm(v->h, n, e, L->ln2_w, s->eps, NULL, v->x16, 1, v->overflow, v->stream), "ln2");
  float *g_ptr = v->t, *u_ptr = v->t + (uint64_t)n * ff;
  RUN(mm_tokens_x16(QTYPE_BF16, L->gate_w, ff, g_ptr, ff, L->up_w, ff, u_ptr, ff, e, v->x16, n, v->stream), "gate_up");
  RUN(vit_swiglu(g_ptr, u_ptr, n, ff, v->x16, v->x16_lo, v->ffp, v->row_scale, v->overflow, v->stream), "swiglu");
  if (e % VIT_TILE == 0 && v->ffp >= 2048 && v->ffp % 128 == 0)
    RUN(vit_down_residual(L->down_w, e, v->ffp, v->x16, v->x16_lo, n, NULL, v->row_scale, v->h, v->stream), "down");
  else
  {
    RUN(mm_tokens_x16(QTYPE_BF16, L->down_w, e, v->a, e, NULL, 0, NULL, 0, v->ffp, v->x16, n, v->stream), "down");
    RUN(mm_tokens_x16(QTYPE_BF16, L->down_w, e, v->t, e, NULL, 0, NULL, 0, v->ffp, v->x16_lo, n, v->stream), "down");
    RUN(vit_residual(v->h, v->a, v->t, NULL, v->row_scale, n, e, v->stream), "residual");
  }
  return ok;
}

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
    RUN(vit_residual(v->h, v->a, NULL, L->out_b, NULL, n, e, v->stream), "residual");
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
    RUN(vit_down_residual(L->down_w, e, v->ffp, v->x16, v->x16_lo, n, L->down_b, NULL, v->h, v->stream), "down");
  else
  {
    RUN(mm_tokens_x16(QTYPE_BF16, L->down_w, e, v->a, e, NULL, 0, NULL, 0, v->ffp, v->x16, n, v->stream), "down");
    RUN(mm_tokens_x16(QTYPE_BF16, L->down_w, e, v->t, e, NULL, 0, NULL, 0, v->ffp, v->x16_lo, n, v->stream), "down");
    RUN(vit_residual(v->h, v->a, v->t, L->down_b, NULL, n, e, v->stream), "residual");
  }
  return ok;
}

bool osmos_vision_encode_patches(OsmosVision *v, const float *patches, uint32_t gh, uint32_t gw,
                                 const OsmosVisionTaps *taps, OsmosVisionEmbeds *out, char err[OSMOS_ERR])
{
  if (!v)
    return osmos_fail(err, "vision: no encoder");
  const MmprojShape *s = &v->s;
  const uint32_t n = gh * gw, mg = s->merge, e = s->n_embd, wide = mg * mg * e;
  if (!patches || !out || !gh || !gw || gh % mg || gw % mg || (uint64_t)gh * gw > v->max_n ||
      gh > v->max_pos || gw > v->max_pos)
    return osmos_fail(err, "vision: a %ux%u patch grid (whole %u-blocks, %u patches / side %u at most)", gw, gh, mg,
                      v->max_n, v->max_pos);
  if (!ensure_loaded(v, err))
    return false;
  const uint32_t hm = gh / mg, wm = gw / mg, m = hm * wm;
  const uint32_t out_rows = s->kind == MMPROJ_KIND_PIXTRAL ? hm * (wm + 1u) : m;
  const uint64_t k = 3ull * s->patch * s->patch, px = (uint64_t)n * k * F;
  float *rows = malloc((uint64_t)out_rows * s->proj_dim * F);
  if (!rows)
    return osmos_fail(err, "vision: the rows' memory");
  uint8_t *p = v->pin;
  float *ppx = (float *)p;
  if (patches != ppx)
    memcpy(ppx, patches, px);
  bool ok = osmos_hip(hipMemsetAsync(v->overflow, 0, 4, v->stream), err, "the overflow flag") &&
            osmos_hip(hipMemcpyAsync(v->px, ppx, px, hipMemcpyHostToDevice, v->stream), err, "the patches");
  if (s->kind == MMPROJ_KIND_PIXTRAL)
  {
    RUN(vit_patch_embed(v->px, n, (uint32_t)k, v->patch_w, NULL, e, NULL, NULL, NULL, v->a, v->stream),
        "patch embedding");
    RUN(vit_rmsnorm(v->a, n, e, v->pre_w, s->eps, v->h, NULL, 1, v->overflow, v->stream), "pre_ln");
    ok = ok && vision_tap(v, taps ? taps->embed : NULL, v->h, (uint64_t)n * e * F, err);
    for (uint32_t i = 0; ok && i < s->n_layer; i++)
      ok = block_pixtral(v, &v->layer[i], n, gw, err) && vision_layer_taps(v, taps, i, n, err);
    RUN(vit_rmsnorm(v->h, n, e, v->post_w, s->eps, taps && taps->post_ln ? v->a : NULL, v->x16, mg * mg, v->overflow,
                    v->stream),
        "post_ln");
    ok = ok && vision_tap(v, taps ? taps->post_ln : NULL, v->a, (uint64_t)n * e * F, err);
    RUN(mm_tokens_x16(QTYPE_BF16, v->merger_w, e, v->a, e, NULL, 0, NULL, 0, wide, v->x16, m, v->stream),
        "patch_merger");
    RUN(mm_tokens(QTYPE_BF16, v->fc1_w, s->proj_dim, v->t, s->proj_dim, NULL, 0, NULL, 0, e, v->a, e, m, v->x16,
                  v->overflow, false, v->stream),
        "mm.0");
    RUN(vit_bias_act(v->t, m, s->proj_dim, s->proj_dim, NULL, VIT_GELU_TANH, v->x16, NULL, s->proj_dim, v->overflow,
                     v->stream),
        "gelu");
    RUN(mm_tokens_x16(QTYPE_BF16, v->fc2_w, s->proj_dim, v->out, s->proj_dim, NULL, 0, NULL, 0, s->proj_dim, v->x16, m,
                      v->stream),
        "mm.2");
  }
  else if (s->kind == MMPROJ_KIND_MUSE)
    ok = ok && vision_muse_encode(v, gh, gw, taps, err);
  else
  {
    int32_t *ptaps = (int32_t *)(p + px);
    float *pwt = (float *)(p + px + (uint64_t)n * 16);
    qwen3vl_pos_taps(gh, gw, mg, s->pos_side, ptaps, pwt);
    ok = ok &&
         osmos_hip(hipMemcpyAsync(v->taps, ptaps, (uint64_t)n * 16, hipMemcpyHostToDevice, v->stream), err,
                   "the position taps") &&
         osmos_hip(hipMemcpyAsync(v->wts, pwt, (uint64_t)n * 16, hipMemcpyHostToDevice, v->stream), err,
                   "the position weights");
    RUN(vit_patch_embed(v->px, n, (uint32_t)k, v->patch_w, v->patch_b, e, v->taps, v->wts, v->pos, v->h, v->stream),
        "patch embedding");
    ok = ok && vision_tap(v, taps ? taps->embed : NULL, v->h, (uint64_t)n * e * F, err);
    for (uint32_t i = 0; ok && i < s->n_layer; i++)
      ok = block(v, &v->layer[i], n, gw, err) && vision_layer_taps(v, taps, i, n, err);
    RUN(vit_layernorm(v->h, n, e, v->post_w, v->post_b, s->eps, taps && taps->post_ln ? v->a : NULL, v->x16, mg * mg,
                      v->overflow, v->stream),
        "the merger's norm");
    ok = ok && vision_tap(v, taps ? taps->post_ln : NULL, v->a, (uint64_t)n * e * F, err);
    RUN(mm_tokens_x16(QTYPE_BF16, v->fc1_w, wide, v->t, wide, NULL, 0, NULL, 0, wide, v->x16, m, v->stream), "mm.0");
    RUN(vit_bias_act(v->t, m, wide, wide, v->fc1_b, VIT_GELU_ERF, v->x16, NULL, wide, v->overflow, v->stream), "gelu");
    RUN(mm_tokens_x16(QTYPE_BF16, v->fc2_w, s->proj_dim, v->out, s->proj_dim, NULL, 0, NULL, 0, wide, v->x16, m,
                      v->stream),
        "mm.2");
    RUN(vit_bias(v->out, v->fc2_b, m, s->proj_dim, v->stream), "mm.2's bias");
  }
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
  if (s->kind == MMPROJ_KIND_PIXTRAL)
  {
    pixtral_interleave((const float *)v->pin, hm, wm, s->proj_dim, v->img_break_h, v->img_end_h, rows);
    *out = (OsmosVisionEmbeds){out_rows, s->proj_dim, 1, hm, wm + 1u, rows};
  }
  else
  {
    memcpy(rows, v->pin, (uint64_t)m * s->proj_dim * F);
    *out = (OsmosVisionEmbeds){m, s->proj_dim, 1, hm, wm, rows};
  }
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
  /* validate, resize, and materialize GPU buffers before writing patches directly into v->pin (bad images allocate 0) */
  bool ok = im &&
            (v->s.kind == MMPROJ_KIND_PIXTRAL
                 ? pixtral_resize(im->height, im->width, factor, v->s.image_size, v->o.max_pixels, &h, &w, err)
             : v->s.kind == MMPROJ_KIND_MUSE
                 ? muse_resize(im->height, im->width, factor, v->o.max_pixels, &h, &w, err)
                 : qwen3vl_smart_resize(im->height, im->width, factor, v->o.min_pixels, v->o.max_pixels, &h, &w, err)) &&
            resized_fits(v, h, w, err) &&
            (sized = v->s.kind == MMPROJ_KIND_MUSE ? vision_image_resize_lanczos(im, w, h, err)
                                                   : vision_image_resize(im, w, h, err)) &&
            ensure_loaded(v, err);
  float *patches = ok ? (float *)v->pin : NULL;
  if (ok && v->s.kind == MMPROJ_KIND_MUSE)
  {
    const uint32_t gh = h / v->s.patch, gw = w / v->s.patch, n = gh * gw;
    const uint64_t px = (uint64_t)n * 3ull * v->s.patch * v->s.patch * F;
    int32_t *psp = (int32_t *)(v->pin + px + (uint64_t)n * 52u);
    muse_sp_perm(gh, gw, v->s.pos_side, psp, NULL, NULL, NULL, NULL, NULL);
    ok = muse_patches(sized, v->s.patch, psp, v->s.mean, v->s.std, patches, err) &&
         osmos_vision_encode_patches(v, patches, gh, gw, NULL, out, err);
  }
  else
    ok = ok && qwen3vl_patches(sized, v->s.patch, v->s.merge, v->s.mean, v->s.std, patches, err) &&
         osmos_vision_encode_patches(v, patches, h / v->s.patch, w / v->s.patch, NULL, out, err);
  vision_image_destroy(sized);
  vision_image_destroy(im);
  return ok;
}
