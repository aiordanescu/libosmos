/* a tensor read from its file (osmos/model/tensor.h) */
#include "osmos/model/tensor.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fd_io.h"
#include "osmos/model/qtype.h"
#include "osmos/cpu/par.h"

bool tensor_read_fd(int fd, const GgufTensor *t, void *out)
{
  if (fd < 0 || !t || (t->bytes && !out))
    return false;
  return fd_pread_full(fd, out, t->bytes, t->offset);
}

bool tensor_read(const Gguf *g, const GgufTensor *t, void *out)
{
  if (!g || !t || t->file < 0 || t->file >= g->n_files || !g->paths || !g->paths[t->file])
    return false;
  const int fd = open(g->paths[t->file], O_RDONLY);
  if (fd < 0)
    return false;
  const bool ok = tensor_read_fd(fd, t, out);
  close(fd);
  return ok;
}

/* an IEEE half's value, exactly (a subnormal's, an infinity's, a NaN's) */
static float half(uint16_t h)
{
  const uint32_t s = (uint32_t)(h >> 15) << 31, e = h >> 10 & 31, m = h & 1023;
  if (!e)
  {
    const float v = ldexpf((float)m, -24);
    return s ? -v : v;
  }
  const uint32_t u = e == 31 ? s | 0x7f800000u | m << 13 : s | (e + 112) << 23 | m << 13;
  float v;
  memcpy(&v, &u, 4);
  return v;
}

typedef struct ToF32
{
  const uint8_t *b;
  float *v;
  uint32_t type;
} ToF32;

static void to_f32(void *ctx, uint64_t i0, uint64_t i1)
{
  const ToF32 *c = ctx;
  for (uint64_t i = i0; i < i1; i++)
  {
    const uint16_t h = (uint16_t)(c->b[2 * i] | c->b[2 * i + 1] << 8);
    if (c->type == QTYPE_BF16)
    {
      const uint32_t u = (uint32_t)h << 16;
      memcpy(&c->v[i], &u, 4);
    }
    else
      c->v[i] = half(h);
  }
}

float *tensor_f32(const Gguf *g, const GgufTensor *t, uint64_t *n)
{
  if (!g || !t || !n)
    return NULL;
  const uint32_t es = t->type == QTYPE_F32 ? 4 : t->type == QTYPE_F16 || t->type == QTYPE_BF16 ? 2 : 0;
  if (!es)
    return NULL;
  *n = t->bytes / es;
  float *v = malloc(*n * 4 + 4);
  if (!v)
    return NULL;
  if (es == 4)
  {
    if (!tensor_read(g, t, v))
      return free(v), NULL;
    return v;
  }
  uint8_t *b = malloc(t->bytes ? t->bytes : 1);
  if (!b || !tensor_read(g, t, b))
    return free(b), free(v), NULL;
  cpu_par_rows(*n, 1u << 20, to_f32, &(ToF32){b, v, t->type}); /* (each value alone: the serial loop's) */
  free(b);
  return v;
}
