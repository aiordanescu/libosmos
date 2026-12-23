/* osmos/gpu/upload.h: a tensor read into GPU memory through a pinned piece */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hip/hip_runtime_api.h>
#include <unistd.h>

#include "fd_io.h"
#include "osmos/cpu/par.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

static const char *read_tensor_fd(OsmosLedger *l, int fd, const GgufTensor *t, void *pin, uint64_t piece, void **dev)
{
  if (!piece)
    return "invalid transfer piece size";
  const hipError_t r = ledger_malloc(l, dev, t->bytes ? t->bytes : 1);
  const char *why = r == hipSuccess ? NULL : r == hipErrorOutOfMemory && ledger_why(l)[0] ? ledger_why(l) : "GPU memory refused";
  for (uint64_t at = 0; !why && at < t->bytes; at += piece)
  {
    const size_t n = t->bytes - at < piece ? (size_t)(t->bytes - at) : (size_t)piece;
    if (!fd_pread_full(fd, pin, n, t->offset + at))
      why = "its file's read failed";
    /* pin is pinned host memory: hipMemcpy H2D may return asynchronously before GPU reads pin; sync before reusing pin */
    if (!why && (hipMemcpy((uint8_t *)*dev + at, pin, n, hipMemcpyHostToDevice) != hipSuccess ||
                 hipStreamSynchronize(NULL) != hipSuccess))
      why = "the copy to GPU memory failed";
  }
  if (!why && t->bytes)
    (void)posix_fadvise(fd, (off_t)t->offset, (off_t)t->bytes, POSIX_FADV_DONTNEED);
  return why;
}

const char *gpu_read_tensor(OsmosLedger *l, const Gguf *g, const GgufTensor *t, void *pin, uint64_t piece, void **dev)
{
  if (dev)
    *dev = NULL;
  const int fd = open(g->paths[t->file], O_RDONLY);
  if (fd < 0)
    return "its file not opened";
  const char *why = read_tensor_fd(l, fd, t, pin, piece, dev);
  close(fd);
  if (!why && hipStreamSynchronize(NULL) != hipSuccess)
    return "the copy to GPU memory failed to synchronize";
  return why;
}

const char *gpu_read_tensor_dq_fd(OsmosLedger *l, int fd, const GgufTensor *t, uint32_t target_type,
                                  const float *imatrix, float **d_im_buf, uint32_t *d_im_cap, void *pin, void *stage,
                                  uint64_t piece, void *stream, void **dev)
{
  if (!piece || !stage || t->n_dims != 2 || !t->dims[0] || !t->dims[1] || t->dims[0] > UINT32_MAX ||
      t->dims[1] > UINT32_MAX)
    return "invalid dynamic quantization tensor shape";
  const uint32_t cols = (uint32_t)t->dims[0], rows = (uint32_t)t->dims[1];
  if (t->bytes == 0 || (t->bytes % rows) != 0)
    return "invalid source row layout";
  const uint64_t src_rb = t->bytes / rows;
  const uint64_t dst_bytes = osmos_dq_bytes(target_type, rows, cols);
  if (!dst_bytes || (dst_bytes % rows) != 0)
    return "unsupported dynamic quantization target";
  const uint64_t dst_rb = dst_bytes / rows;
  const uint32_t row_align = target_type == OSMOS_DQ_TYPE_Q5_KR ? 16u : 1u;
  uint64_t chunk_rows = piece / src_rb;
  chunk_rows = (chunk_rows / row_align) * row_align;
  if (chunk_rows == 0)
    return "staging buffer too small for row chunk";
  if (chunk_rows > rows)
    chunk_rows = rows;

  const hipError_t r = ledger_malloc(l, dev, dst_bytes);
  if (r != hipSuccess)
    return r == hipErrorOutOfMemory && ledger_why(l)[0] ? ledger_why(l) : "GPU memory refused";

  float *d_im = NULL;
  if (imatrix && (target_type == QTYPE_Q5_K || target_type == OSMOS_DQ_TYPE_Q5_KR))
  {
    if (!*d_im_buf || *d_im_cap < cols)
    {
      if (*d_im_buf)
        (void)ledger_free(l, *d_im_buf), *d_im_buf = NULL, *d_im_cap = 0;
      const hipError_t ir = ledger_malloc(l, (void **)d_im_buf, (uint64_t)cols * sizeof(float));
      if (ir != hipSuccess)
        return ir == hipErrorOutOfMemory && ledger_why(l)[0] ? ledger_why(l) : "GPU memory refused";
      *d_im_cap = cols;
    }
    if (hipMemcpyAsync(*d_im_buf, imatrix, (uint64_t)cols * sizeof(float), hipMemcpyHostToDevice, (hipStream_t)stream) !=
        hipSuccess)
      return "calibration weights H2D copy failed";
    d_im = *d_im_buf;
  }

  const char *why = NULL;
  for (uint32_t r0 = 0; !why && r0 < rows; r0 += (uint32_t)chunk_rows)
  {
    const uint32_t nr = rows - r0 < (uint32_t)chunk_rows ? rows - r0 : (uint32_t)chunk_rows;
    const size_t nbytes = (size_t)((uint64_t)nr * src_rb);
    if (!fd_pread_full(fd, pin, nbytes, t->offset + (uint64_t)r0 * src_rb))
    {
      why = "its file's read failed";
      break;
    }
    if (hipMemcpyAsync(stage, pin, nbytes, hipMemcpyHostToDevice, (hipStream_t)stream) != hipSuccess)
    {
      why = "the copy to GPU memory failed";
      break;
    }
    uint8_t *dst = (uint8_t *)*dev + (uint64_t)r0 * dst_rb;
    bool qok = false;
    if (target_type == QTYPE_Q8_0)
      qok = quant_pack_q8_0(t->type, stage, nr, cols, dst, stream);
    else if (target_type == QTYPE_Q5_K)
      qok = quant_pack_q5k(t->type, stage, nr, cols, d_im, dst, stream);
    else if (target_type == OSMOS_DQ_TYPE_Q5_KR)
      qok = quant_pack_q5kr(t->type, stage, nr, cols, d_im, dst, stream);
    if (!qok || !gpu_stream_drain(stream))
      why = "on-the-fly GPU quantization failed";
  }
  if (why)
    (void)gpu_stream_drain(stream);
  if (!why && t->bytes)
    (void)posix_fadvise(fd, (off_t)t->offset, (off_t)t->bytes, POSIX_FADV_DONTNEED);
  return why;
}

const char *gpu_read_tensor_dq(OsmosLedger *l, const Gguf *g, const GgufTensor *t, uint32_t target_type,
                               const float *imatrix, void *pin, void *stage, uint64_t piece, void *stream, void **dev)
{
  if (dev)
    *dev = NULL;
  const int fd = open(g->paths[t->file], O_RDONLY);
  if (fd < 0)
    return "its file not opened";
  float *d_im = NULL;
  uint32_t d_im_cap = 0;
  const char *why =
      gpu_read_tensor_dq_fd(l, fd, t, target_type, imatrix, &d_im, &d_im_cap, pin, stage, piece, stream, dev);
  if (d_im)
    (void)ledger_free(l, d_im);
  close(fd);
  return why;
}

uint64_t gpu_tensor_bytes_dq(const GgufTensor *t, uint32_t dq_type)
{
  if (!t)
    return 0;
  if (dq_type && t->n_dims == 2)
  {
    const uint64_t b = osmos_dq_bytes(dq_type, t->dims[1], t->dims[0]);
    if (b)
      return b;
  }
  return t->bytes ? t->bytes : 1;
}

bool gpu_upload_table_dq(OsmosLedger *l, const Gguf *g, uint64_t piece, gpu_upload_skip skip, void *arg,
                         gpu_dq_policy dq_policy, void *dq_arg, const OsmosCalib *calib, void *stream, void ***dev,
                         uint32_t **dq_type_out, GpuDqStats *stats, char *err)
{
  if (dq_type_out)
    *dq_type_out = NULL;
  if (stats)
    memset(stats, 0, sizeof *stats);
  if (!g || !dev || !piece)
  {
    if (err)
      osmos_fail(err, "gpu_upload_table: invalid arguments");
    return false;
  }
  void *pin = NULL, *stage = NULL;
  float *d_im = NULL;
  uint32_t d_im_cap = 0;
  int *fds = g->n_files > 0 ? malloc((size_t)g->n_files * sizeof *fds) : NULL;
  uint32_t *dq_types = dq_type_out ? calloc(g->n_tensors ? g->n_tensors : 1, sizeof *dq_types) : NULL;
  hipError_t pin_e = hipSuccess;
  if (!(*dev = calloc(g->n_tensors ? g->n_tensors : 1, sizeof **dev)) || (g->n_files > 0 && !fds) ||
      (dq_type_out && !dq_types) || (pin_e = ledger_host_malloc(l, &pin, piece, 0)) != hipSuccess)
  {
    free(fds);
    free(dq_types);
    if (err)
    {
      const char *why = pin_e == hipErrorOutOfMemory && ledger_why(l)[0] ? ledger_why(l) : NULL;
      osmos_fail(err, "out of memory (the weights' table, or a pinned piece%s%s)", why ? ": " : "", why ? why : "");
    }
    return false;
  }
  for (int f = 0; f < g->n_files; f++)
    fds[f] = -1;
  bool ok = true;
  for (size_t i = 0; ok && i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    if (skip && skip(t, arg))
      continue;
    if (fds[t->file] < 0)
      fds[t->file] = open(g->paths[t->file], O_RDONLY);
    const uint32_t target = dq_policy ? dq_policy(t, dq_arg) : 0u;
    const char *why = NULL;
    if (fds[t->file] < 0)
      why = "its file not opened";
    else if (target != 0u)
    {
      if (!stage)
      {
        const hipError_t se = ledger_malloc(l, &stage, piece);
        if (se != hipSuccess)
          why = se == hipErrorOutOfMemory && ledger_why(l)[0] ? ledger_why(l) : "GPU memory refused (quant staging)";
      }
      if (!why)
      {
        const bool uses_im = target == OSMOS_DQ_TYPE_Q5_KR || target == QTYPE_Q5_K;
        const float *im = (uses_im && calib && t->n_dims == 2 && t->dims[0] <= UINT32_MAX)
                              ? osmos_calib_lookup(calib, t->name, (uint32_t)t->dims[0])
                              : NULL;
        why = gpu_read_tensor_dq_fd(l, fds[t->file], t, target, im, &d_im, &d_im_cap, pin, stage, piece, stream,
                                    &(*dev)[i]);
        if (!why)
        {
          if (dq_types)
            dq_types[i] = target;
          if (stats)
          {
            if (uses_im)
              stats->n_q5k++;
            else if (target == QTYPE_Q8_0)
              stats->n_q8++;
            if (im)
              stats->calib_hits++;
            stats->delta_bytes += (int64_t)osmos_dq_bytes(target, t->dims[1], t->dims[0]) - (int64_t)t->bytes;
          }
        }
      }
    }
    else
      why = read_tensor_fd(l, fds[t->file], t, pin, piece, &(*dev)[i]);
    if ((ok = !why) == false && err)
      osmos_fail(err, "%s: not read into GPU memory (%s)", t->name, why);
  }
  /* hipMemcpy H2D <= 64 KB may return asynchronously on stream 0; drain both streams before freeing pin/stage/d_im. */
  if (stream)
    (void)gpu_stream_drain(stream);
  if (hipStreamSynchronize(NULL) != hipSuccess && ok)
  {
    ok = false;
    if (err)
      osmos_fail(err, "the weights' copy to GPU memory failed to synchronize");
  }
  for (int f = 0; f < g->n_files; f++)
    if (fds[f] >= 0)
      close(fds[f]);
  free(fds);
  if (d_im)
    (void)ledger_free(l, d_im);
  if (stage)
    (void)ledger_free(l, stage);
  ledger_host_free(l, pin);
  if (dq_type_out)
  {
    if (ok)
      *dq_type_out = dq_types;
    else
      free(dq_types);
  }
  return ok;
}

bool gpu_upload_table(OsmosLedger *l, const Gguf *g, uint64_t piece, gpu_upload_skip skip, void *arg, void ***dev,
                      char *err)
{
  return gpu_upload_table_dq(l, g, piece, skip, arg, NULL, NULL, NULL, NULL, dev, NULL, NULL, err);
}

uint64_t gpu_table_bytes_dq(const Gguf *g, void *const *dev, const bool *shared, const uint32_t *dq_type)
{
  uint64_t n = 0;
  for (size_t i = 0; g && dev && i < g->n_tensors; i++)
    if (dev[i] && (!shared || !shared[i]))
      n += gpu_tensor_bytes_dq(&g->tensors[i], dq_type ? dq_type[i] : 0u);
  return n;
}

uint64_t gpu_table_bytes(const Gguf *g, void *const *dev, const bool *shared)
{
  return gpu_table_bytes_dq(g, dev, shared, NULL);
}

void gpu_free_table(OsmosLedger *l, const Gguf *g, void **dev, const bool *shared)
{
  for (size_t i = 0; dev && i < g->n_tensors; i++)
    if ((!shared || !shared[i]) && dev[i])
      ledger_free(l, dev[i]);
  free(dev);
}

void *gpu_joint_concat_dq(GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint,
                          const uint32_t *dq_type, const GgufTensor *const *t, int k, void **slot_out)
{
  if (!slot_out)
    return NULL;
  *slot_out = NULL;
  if (!bufs || !g || !dev || !in_joint || k < 0 || (k > 0 && !t))
    return NULL;
  uint64_t bytes = 0;
  for (int i = 0; i < k; i++)
  {
    if (!t[i] || t[i] < g->tensors || (size_t)(t[i] - g->tensors) >= g->n_tensors)
      return NULL;
    const size_t idx = (size_t)(t[i] - g->tensors);
    if (in_joint[idx] || !dev[idx])
      return NULL;
    const uint32_t dqt = dq_type ? dq_type[idx] : 0u;
    if (dqt == OSMOS_DQ_TYPE_Q5_KR)
      return NULL; /* tiled Q5_KR cannot be row-concatenated into mv_joint */
    for (int j = 0; j < i; j++)
      if (t[j] == t[i])
        return NULL;
    const uint64_t tb = dqt ? gpu_tensor_bytes_dq(t[i], dqt) : t[i]->bytes;
    if (tb > UINT64_MAX - GPU_BUFS_PAD - bytes)
      return NULL;
    bytes += tb;
  }
  /* skip zeroing the multi-GB payload overwritten immediately below; zero only the trailing GPU_BUFS_PAD */
  const uint64_t total = bytes + GPU_BUFS_PAD;
  if (ledger_malloc(l, slot_out, total) != hipSuccess)
    return *slot_out = NULL, NULL;
  if (hipMemset((uint8_t *)*slot_out + bytes, 0, GPU_BUFS_PAD) != hipSuccess ||
      !gpu_bufs_adopt(bufs, l, slot_out, total))
    return ledger_free(l, *slot_out), *slot_out = NULL, NULL;
  uint8_t *buf = *slot_out;
  uint64_t at = 0;
  for (int i = 0; i < k; i++)
  {
    const size_t idx = (size_t)(t[i] - g->tensors);
    const uint32_t dqt = dq_type ? dq_type[idx] : 0u;
    const uint64_t tb = dqt ? gpu_tensor_bytes_dq(t[i], dqt) : t[i]->bytes;
    if (hipMemcpy(buf + at, dev[idx], tb, hipMemcpyDeviceToDevice) != hipSuccess)
      return NULL;
    ledger_free(l, dev[idx]);
    dev[idx] = buf + at, in_joint[idx] = true, at += tb;
  }
  return buf;
}

void *gpu_joint_concat(GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint,
                       const GgufTensor *const *t, int k, void **slot_out)
{
  return gpu_joint_concat_dq(bufs, l, g, dev, in_joint, NULL, t, k, slot_out);
}

static bool gpu_quant_rows(OsmosLedger *l, uint32_t type, const void *src, uint64_t row_bytes, uint32_t V, uint32_t D,
                           bool q4, void **out)
{
  if (!src || !out || !V || !D || D % 32u)
    return false;
  *out = NULL;
  const uint32_t chunk = 4096;
  const uint64_t rb = q4 ? (uint64_t)(D / 32u) * 18u : q4x_kv_row_bytes(D);
  if (!rb || (uint64_t)V > UINT64_MAX / rb || (uint64_t)chunk * D > UINT64_MAX / sizeof(float))
    return false;
  void *q = NULL;
  float *tmp = NULL;
  bool ok = ledger_malloc(l, &q, (uint64_t)V * rb) == hipSuccess &&
            ledger_malloc(l, (void **)&tmp, (uint64_t)chunk * D * sizeof(float)) == hipSuccess;
  for (uint32_t r = 0; ok && r < V; r += chunk)
  {
    const uint32_t m = V - r < chunk ? V - r : chunk;
    uint8_t *dst = (uint8_t *)q + (uint64_t)r * rb;
    ok = quant_dequant(type, (const uint8_t *)src + (uint64_t)r * row_bytes, (uint64_t)m * D, tmp, NULL) &&
         (q4 ? quant_pack_q4_0(tmp, (uint64_t)m * D, dst, NULL) : q4x_kv_put(tmp, NULL, m, D, dst, NULL, NULL));
  }
  if (hipDeviceSynchronize() != hipSuccess)
    ok = false;
  if (tmp)
    ledger_free(l, tmp);
  if (!ok && q)
    ledger_free(l, q), q = NULL;
  *out = q;
  return ok;
}

bool gpu_q8_rows(OsmosLedger *l, uint32_t type, const void *src, uint64_t row_bytes, uint32_t V, uint32_t D, void **out)
{
  return gpu_quant_rows(l, type, src, row_bytes, V, D, false, out);
}

bool gpu_q4_rows(OsmosLedger *l, uint32_t type, const void *src, uint64_t row_bytes, uint32_t V, uint32_t D, void **out)
{
  return gpu_quant_rows(l, type, src, row_bytes, V, D, true, out);
}

#define GPU_HEAD_CHUNK_ROWS 4096u

/* ggml's quantize_row_q8_0_ref: d = amax / 127 (f16), codes round(x / d), guarded against subnormals & NaN */
static void q8_block(const float v[QTYPE_Q8_0_VALUES], uint8_t *o)
{
  float amax = 0.0f;
  for (int i = 0; i < QTYPE_Q8_0_VALUES; i++)
    amax = fmaxf(amax, fabsf(v[i]));
  const float d = amax / 127.0f;
  const float id = (d != 0.0f && isfinite(1.0f / d)) ? 1.0f / d : 0.0f;
  const _Float16 h = (_Float16)(id != 0.0f ? d : 0.0f);
  memcpy(o, &h, 2);
  for (int i = 0; i < QTYPE_Q8_0_VALUES; i++)
  {
    const float s = v[i] * id;
    const int c = isfinite(s) ? (int)roundf(s) : 0;
    o[2 + i] = (uint8_t)(int8_t)(c < -127 ? -127 : c > 127 ? 127 : c);
  }
}

/* ggml's quantize_row_q4_0_ref: d = signed_max / -8 (f16), codes clamp([0, 15], x / d + 8.5), NaN/subnormal-safe */
static void q4_block(const float v[QTYPE_Q4_0_VALUES], uint8_t *o)
{
  float amax = 0.0f, mx = 0.0f;
  for (int i = 0; i < QTYPE_Q4_0_VALUES; i++)
  {
    const float a = fabsf(v[i]);
    if (a > amax)
      amax = a, mx = v[i];
  }
  const float dd = mx / -8.0f;
  const float id = (dd != 0.0f && isfinite(1.0f / dd)) ? 1.0f / dd : 0.0f;
  const _Float16 h = (_Float16)(id != 0.0f ? dd : 0.0f);
  memcpy(o, &h, 2);
  for (int i = 0; i < QTYPE_Q4_0_VALUES / 2; i++)
  {
    const float fa = v[i] * id + 8.5f, fc = v[i + QTYPE_Q4_0_VALUES / 2] * id + 8.5f;
    const int a = isfinite(fa) ? (int)fa : 8;
    const int c = isfinite(fc) ? (int)fc : 8;
    const int ca = a < 0 ? 0 : a > 15 ? 15 : a;
    const int cc = c < 0 ? 0 : c > 15 ? 15 : c;
    o[2 + i] = (uint8_t)(ca | (cc << 4));
  }
}

typedef struct Q8UpCtx
{
  const float *x;
  uint32_t cols;
  uint8_t *q;
} Q8UpCtx;

static void q8_up_rows(void *ctx, uint64_t r0, uint64_t r1)
{
  const Q8UpCtx *u = ctx;
  const uint32_t nb = u->cols / QTYPE_Q8_0_VALUES;
  const uint64_t rb = (uint64_t)nb * QTYPE_Q8_0_BYTES;
  for (uint64_t r = r0; r < r1; r++)
    for (uint32_t bl = 0; bl < nb; bl++)
      q8_block(u->x + r * u->cols + (uint64_t)bl * QTYPE_Q8_0_VALUES, u->q + r * rb + (uint64_t)bl * QTYPE_Q8_0_BYTES);
}

bool gpu_q8_up(GpuBufs *b, const float *x, uint64_t rows, uint32_t cols, void **dev)
{
  if (!b || !x || !dev || !cols || cols % QTYPE_Q8_0_VALUES != 0 || !rows)
    return false;
  const uint64_t rb = (uint64_t)(cols / QTYPE_Q8_0_VALUES) * QTYPE_Q8_0_BYTES;
  if (rows > SIZE_MAX / rb)
    return false;
  uint8_t *q = malloc(rows * rb);
  if (q)
    cpu_par_rows(rows, 256, q8_up_rows, &(Q8UpCtx){x, cols, q});
  const bool ok = q && gpu_bufs_one(b, b->ledger, dev, rows * rb) &&
                  hipMemcpy(*dev, q, rows * rb, hipMemcpyHostToDevice) == hipSuccess;
  free(q);
  return ok;
}

typedef struct HeadQuantCtx
{
  const uint8_t *raw;
  uint8_t *q;
  uint32_t cols, src_type;
  bool q4;
} HeadQuantCtx;

static void head_quant_rows(void *ctx, uint64_t r0, uint64_t r1)
{
  const HeadQuantCtx *c = ctx;
  const uint32_t nb = c->cols / QTYPE_Q8_0_VALUES;
  const uint64_t es = c->src_type == QTYPE_F32 ? 4u : 2u;
  const uint64_t src_rb = (uint64_t)c->cols * es;
  const uint64_t dst_bb = c->q4 ? QTYPE_Q4_0_BYTES : QTYPE_Q8_0_BYTES;
  const uint64_t dst_rb = (uint64_t)nb * dst_bb;
  for (uint64_t r = r0; r < r1; r++)
  {
    const uint8_t *sr = c->raw + r * src_rb;
    uint8_t *dr = c->q + r * dst_rb;
    for (uint32_t bl = 0; bl < nb; bl++)
    {
      float v[QTYPE_Q8_0_VALUES];
      if (c->src_type == QTYPE_BF16)
      {
        const uint8_t *p = sr + (uint64_t)bl * QTYPE_Q8_0_VALUES * 2u;
        for (int i = 0; i < QTYPE_Q8_0_VALUES; i++)
        {
          const uint16_t h = (uint16_t)(p[2 * i] | ((uint16_t)p[2 * i + 1] << 8));
          const uint32_t u = (uint32_t)h << 16;
          memcpy(&v[i], &u, 4);
        }
      }
      else
        memcpy(v, sr + (uint64_t)bl * QTYPE_Q8_0_VALUES * 4u, sizeof v);
      if (c->q4)
        q4_block(v, dr + (uint64_t)bl * QTYPE_Q4_0_BYTES);
      else
        q8_block(v, dr + (uint64_t)bl * QTYPE_Q8_0_BYTES);
    }
  }
}

bool gpu_head_quant_up(GpuBufs *b, const Gguf *g, const GgufTensor *t, bool q4, void **dev)
{
  if (!b || !g || !t || !dev || t->n_dims != 2)
    return false;
  const uint64_t es = t->type == QTYPE_F32 ? 4u : t->type == QTYPE_BF16 ? 2u : 0u;
  if (!es || !t->dims[0] || t->dims[0] > UINT32_MAX || t->dims[0] % QTYPE_Q8_0_VALUES != 0 || !t->dims[1])
    return false;
  const uint32_t cols = (uint32_t)t->dims[0];
  const uint64_t rows = t->dims[1];
  const uint64_t src_rb = (uint64_t)cols * es;
  if (rows > UINT64_MAX / src_rb || t->bytes != rows * src_rb || t->file < 0 || t->file >= g->n_files)
    return false;
  const uint64_t dst_rb = (uint64_t)(cols / QTYPE_Q8_0_VALUES) * (q4 ? QTYPE_Q4_0_BYTES : QTYPE_Q8_0_BYTES);
  const uint64_t chunk = rows < GPU_HEAD_CHUNK_ROWS ? rows : GPU_HEAD_CHUNK_ROWS;
  if (rows > UINT64_MAX / dst_rb || chunk > SIZE_MAX / src_rb || chunk > SIZE_MAX / dst_rb)
    return false;
  uint8_t *raw = malloc(chunk * src_rb);
  uint8_t *qbuf = malloc(chunk * dst_rb);
  int fd = raw && qbuf ? open(g->paths[t->file], O_RDONLY) : -1;
  bool ok = raw && qbuf && fd >= 0 && gpu_bufs_one(b, b->ledger, dev, rows * dst_rb);
  for (uint64_t r0 = 0; ok && r0 < rows; r0 += chunk)
  {
    const uint64_t n = rows - r0 < chunk ? rows - r0 : chunk;
    ok = fd_pread_full(fd, raw, n * src_rb, t->offset + r0 * src_rb);
    if (ok)
    {
      cpu_par_rows(n, 128, head_quant_rows, &(HeadQuantCtx){raw, qbuf, cols, t->type, q4});
      ok = hipMemcpy((uint8_t *)*dev + r0 * dst_rb, qbuf, n * dst_rb, hipMemcpyHostToDevice) == hipSuccess;
    }
  }
  if (fd >= 0)
    close(fd);
  free(raw);
  free(qbuf);
  return ok;
}

bool gpu_repack_w4a4_one(OsmosLedger *l, const Gguf *g, void **dev, uint8_t *w4_mask, const GgufTensor *t,
                         int64_t *delta_bytes, void *stream, char err[OSMOS_ERR])
{
  if (!g || !dev || !w4_mask || !t || t < g->tensors || (size_t)(t - g->tensors) >= g->n_tensors)
    return true;
  const size_t idx = (size_t)(t - g->tensors);
  if (w4_mask[idx] || !dev[idx] || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX)
    return true;
  const uint32_t cols = (uint32_t)t->dims[0], rows = (uint32_t)t->dims[1];
  if (!w4a4_takes(t->type, rows, cols))
    return true;
  const uint64_t nb = w4a4_mat_bytes(rows, cols);
  if (!nb)
    return true;
  void *dst = NULL;
  if (ledger_malloc(l, &dst, nb) != hipSuccess)
    return gpu_fail_alloc(l, err, "GPU memory refused (W4A4 dense repack)");
  if (!w4a4_repack(t->type, dev[idx], rows, cols, dst, stream) || !gpu_stream_drain(stream))
  {
    (void)ledger_free(l, dst);
    return osmos_fail(err, "%s: W4A4 repack failed", t->name);
  }
  (void)ledger_free(l, dev[idx]);
  dev[idx] = dst;
  w4_mask[idx] = 1u;
  if (delta_bytes)
    *delta_bytes += (int64_t)nb - (int64_t)t->bytes;
  return true;
}

bool gpu_repack_w4a4_table(OsmosLedger *l, const Gguf *g, void **dev, const bool *want, const uint8_t *skip_mask,
                           uint8_t *w4_mask, int64_t *delta_bytes, void *stream, char err[OSMOS_ERR])
{
  if (!g || !dev || !w4_mask)
    return true;
  for (size_t i = 0; i < g->n_tensors; i++)
  {
    if ((want && !want[i]) || (skip_mask && skip_mask[i]))
      continue;
    if (!gpu_repack_w4a4_one(l, g, dev, w4_mask, &g->tensors[i], delta_bytes, stream, err))
      return false;
  }
  return true;
}

bool gpu_repack_q5k_one(OsmosLedger *l, const Gguf *g, void **dev, const GgufTensor *t, int64_t *delta_bytes,
                        void *stream, char err[OSMOS_ERR])
{
  if (!g || !dev || !t || t < g->tensors || (size_t)(t - g->tensors) >= g->n_tensors)
    return true;
  const size_t idx = (size_t)(t - g->tensors);
  if (!dev[idx] || t->type != QUANT_Q5_K || t->n_dims != 2 || t->dims[0] > UINT32_MAX || t->dims[1] > UINT32_MAX)
    return true;
  const uint32_t cols = (uint32_t)t->dims[0], rows = (uint32_t)t->dims[1];
  if (cols % QUANT_Q5_K_VALUES != 0 || rows % 16u != 0)
    return true;
  const uint64_t nb = QUANT_Q5_KR_BYTES(rows, cols);
  void *dst = NULL;
  if (ledger_malloc(l, &dst, nb) != hipSuccess)
    return gpu_fail_alloc(l, err, "GPU memory refused (Q5_K repack)");
  if (!quant_repack_q5k(dev[idx], rows, cols, dst, stream) || !gpu_stream_drain(stream))
  {
    (void)ledger_free(l, dst);
    return osmos_fail(err, "%s: Q5_K repack failed", t->name);
  }
  (void)ledger_free(l, dev[idx]);
  dev[idx] = dst;
  if (delta_bytes)
    *delta_bytes += (int64_t)nb - (int64_t)t->bytes;
  return true;
}

bool gpu_repack_q5k_table(OsmosLedger *l, const Gguf *g, void **dev, const bool *want, const bool *skip_mask,
                          int64_t *delta_bytes, void *stream, char err[OSMOS_ERR])
{
  if (!g || !dev)
    return true;
  for (size_t i = 0; i < g->n_tensors; i++)
  {
    if ((want && !want[i]) || (skip_mask && skip_mask[i]))
      continue;
    if (!gpu_repack_q5k_one(l, g, dev, &g->tensors[i], delta_bytes, stream, err))
      return false;
  }
  return true;
}
