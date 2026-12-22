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

bool gpu_upload_table(OsmosLedger *l, const Gguf *g, uint64_t piece, gpu_upload_skip skip, void *arg, void ***dev,
                      char *err)
{
  if (!g || !dev || !piece)
  {
    if (err)
      osmos_fail(err, "gpu_upload_table: invalid arguments");
    return false;
  }
  void *pin = NULL;
  int *fds = g->n_files > 0 ? malloc((size_t)g->n_files * sizeof *fds) : NULL;
  hipError_t pin_e = hipSuccess;
  if (!(*dev = calloc(g->n_tensors ? g->n_tensors : 1, sizeof **dev)) || (g->n_files > 0 && !fds) ||
      (pin_e = ledger_host_malloc(l, &pin, piece, 0)) != hipSuccess)
  {
    free(fds);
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
    const char *why = fds[t->file] < 0 ? "its file not opened" : read_tensor_fd(l, fds[t->file], t, pin, piece, &(*dev)[i]);
    if ((ok = !why) == false && err)
      osmos_fail(err, "%s: not read into GPU memory (%s)", t->name, why);
  }
  /* hipMemcpy H2D <= 64 KB may return asynchronously on stream 0; drain stream 0 before non-blocking streams read *dev */
  if (ok && hipStreamSynchronize(NULL) != hipSuccess)
  {
    ok = false;
    if (err)
      osmos_fail(err, "the weights' copy to GPU memory failed to synchronize");
  }
  for (int f = 0; f < g->n_files; f++)
    if (fds[f] >= 0)
      close(fds[f]);
  free(fds);
  ledger_host_free(l, pin);
  return ok;
}

uint64_t gpu_table_bytes(const Gguf *g, void *const *dev, const bool *shared)
{
  uint64_t n = 0;
  for (size_t i = 0; g && dev && i < g->n_tensors; i++)
    if (dev[i] && (!shared || !shared[i]))
      n += g->tensors[i].bytes ? g->tensors[i].bytes : 1; /* (gpu_read_tensor's: a 0-byte tensor one byte) */
  return n;
}

void gpu_free_table(OsmosLedger *l, const Gguf *g, void **dev, const bool *shared)
{
  for (size_t i = 0; dev && i < g->n_tensors; i++)
    if ((!shared || !shared[i]) && dev[i])
      ledger_free(l, dev[i]);
  free(dev);
}

void *gpu_joint_concat(GpuBufs *bufs, OsmosLedger *l, const Gguf *g, void **dev, bool *in_joint,
                       const GgufTensor *const *t, int k, void **slot_out)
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
    for (int j = 0; j < i; j++)
      if (t[j] == t[i])
        return NULL;
    if (t[i]->bytes > UINT64_MAX - GPU_BUFS_PAD - bytes)
      return NULL;
    bytes += t[i]->bytes;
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
    if (hipMemcpy(buf + at, dev[idx], t[i]->bytes, hipMemcpyDeviceToDevice) != hipSuccess)
      return NULL;
    ledger_free(l, dev[idx]);
    dev[idx] = buf + at, in_joint[idx] = true, at += t[i]->bytes;
  }
  return buf;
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
