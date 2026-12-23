/* Engine-wide dynamic dense quantization policy and GGUF v3 imatrix loader/writer (osmos/model/dense_quant.h). */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fd_io.h"
#include "osmos/err.h"
#include "osmos/model/dense_quant.h"
#include "osmos/model/fnv.h"
#include "osmos/model/gguf.h"

#define CALIB_ALIGN 32u
#define CALIB_NAME_MAX 256u
#define CALIB_FLOOR_FRAC 1e-4f
#define CALIB_SUFFIX_SUM2 ".in_sum2"
#define CALIB_SUFFIX_COUNTS ".counts"

bool osmos_dq_parse(const char *s, OsmosDenseQuant *out)
{
  if (!s || !out)
    return false;
  if (!strcmp(s, "q8"))
    return *out = OSMOS_DQ_Q8, true;
  if (!strcmp(s, "q5k"))
    return *out = OSMOS_DQ_Q5K, true;
  return false;
}

const char *osmos_dq_name(OsmosDenseQuant mode)
{
  switch (mode)
  {
    case OSMOS_DQ_Q8: return "q8";
    case OSMOS_DQ_Q5K: return "q5k";
    default: return "none";
  }
}

static bool src_decodable(uint32_t ty)
{
  return ty == QTYPE_F32 || (qtype_paths(ty) & QTYPE_DECODE) != 0;
}

bool osmos_dq_takes_sensitive(OsmosDenseQuant mode) { return mode == OSMOS_DQ_Q8; }

uint32_t osmos_dq_target_type(OsmosDenseQuant mode, uint32_t src_type, uint64_t rows, uint64_t cols)
{
  if (mode == OSMOS_DQ_NONE || !rows || !cols || rows > UINT32_MAX || cols > UINT32_MAX || !src_decodable(src_type))
    return 0;
  if (mode == OSMOS_DQ_Q8)
  {
    if ((src_type == QTYPE_F32 || src_type == QTYPE_BF16) && (cols % QTYPE_Q8_0_VALUES) == 0)
      return QTYPE_Q8_0;
    return 0;
  }
  if (mode == OSMOS_DQ_Q5K)
  {
    const bool above_q5k = src_type == QTYPE_F32 || src_type == QTYPE_BF16 || src_type == QTYPE_MXFP8 ||
                           src_type == QTYPE_FP8_128 || src_type == QTYPE_F8_E4M3 || src_type == QTYPE_Q8_0 ||
                           src_type == QTYPE_Q6_K;
    if (!above_q5k)
      return 0;
    if ((rows % 16u) == 0 && (cols % QTYPE_Q5_K_VALUES) == 0)
      return OSMOS_DQ_TYPE_Q5_KR;
    if ((src_type == QTYPE_F32 || src_type == QTYPE_BF16) && (cols % QTYPE_Q8_0_VALUES) == 0)
      return QTYPE_Q8_0;
  }
  return 0;
}

uint64_t osmos_dq_bytes(uint32_t target_type, uint64_t rows, uint64_t cols)
{
  if (!rows || !cols || rows > UINT32_MAX || cols > UINT32_MAX)
    return 0;
  uint64_t rb = 0;
  if (target_type == QTYPE_Q8_0)
  {
    if (cols % QTYPE_Q8_0_VALUES)
      return 0;
    rb = (cols / QTYPE_Q8_0_VALUES) * QTYPE_Q8_0_BYTES;
  }
  else if (target_type == QTYPE_Q5_K)
  {
    if (cols % QTYPE_Q5_K_VALUES)
      return 0;
    rb = (cols / QTYPE_Q5_K_VALUES) * QTYPE_Q5_K_BYTES;
  }
  else if (target_type == OSMOS_DQ_TYPE_Q5_KR)
  {
    if ((rows % 16u) || (cols % QTYPE_Q5_K_VALUES))
      return 0;
    rb = (cols / QTYPE_Q5_K_VALUES) * OSMOS_DQ_Q5_KR_BYTES_A_BLOCK;
  }
  else
    return 0;
  if (rows > UINT64_MAX / rb)
    return 0;
  return rows * rb;
}

void osmos_dq_note(OsmosDenseQuant mode, uint32_t n_q5k, uint32_t n_q8, int64_t delta_bytes, uint32_t calib_hits,
                   bool has_calib, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (mode == OSMOS_DQ_NONE || (n_q5k == 0 && n_q8 == 0))
    return;
  const double gib = (double)delta_bytes / (double)(1ull << 30);
  const char *tag = mode == OSMOS_DQ_Q5K ? "Q5_KR" : "Q8_0";
  if (has_calib && n_q5k > 0)
    snprintf(out, cap, "%s (%u Q5_KR, %u Q8_0; %+.2f GiB, calib %u/%u)", tag, n_q5k, n_q8, gib, calib_hits, n_q5k);
  else
    snprintf(out, cap, "%s (%u Q5_KR, %u Q8_0; %+.2f GiB)", tag, n_q5k, n_q8, gib);
}

static int cmp_entry(const void *a, const void *b)
{
  const OsmosCalibEntry *ea = (const OsmosCalibEntry *)a, *eb = (const OsmosCalibEntry *)b;
  return strcmp(ea->name, eb->name);
}

static bool ends_with(const char *s, const char *suf, size_t *base_len)
{
  const size_t ns = strlen(s), nf = strlen(suf);
  if (ns <= nf || memcmp(s + ns - nf, suf, nf) != 0)
    return false;
  if (base_len)
    *base_len = ns - nf;
  return true;
}

static const char *canon_calib_arch(const char *arch)
{
  if (!arch)
    return "";
  if (!strcmp(arch, "inkling2_loop"))
    return "inkling2";
  return arch;
}

static bool check_header_common(const Gguf *g, const char *path, const char *expected_arch, char *arch_out,
                                uint32_t *samples_out, size_t *n_valid_out, char err[OSMOS_ERR])
{
  const GgufKv *gt = gguf_kv(g, "general.type");
  if (!gt || gt->type != GGUF_STRING || !gt->v.s || strcmp(gt->v.s, "imatrix") != 0)
    return osmos_fail(err, "calib '%s': expected general.type='imatrix' (got '%s')", path,
                      gt && gt->type == GGUF_STRING && gt->v.s ? gt->v.s : "(missing)");
  const GgufKv *ga = gguf_kv(g, "general.architecture");
  if (arch_out)
    arch_out[0] = '\0';
  if (ga && ga->type == GGUF_STRING && ga->v.s && ga->v.s[0])
  {
    if (expected_arch && expected_arch[0] && strcmp(canon_calib_arch(ga->v.s), canon_calib_arch(expected_arch)) != 0)
      return osmos_fail(err, "calib '%s': architecture '%s' does not match model '%s'", path, ga->v.s, expected_arch);
    if (arch_out)
      snprintf(arch_out, 64, "%s", ga->v.s);
  }
  const GgufKv *sc = gguf_kv(g, "imatrix.chunk_count");
  if (samples_out)
    *samples_out = (sc && sc->type == GGUF_UINT32) ? (uint32_t)sc->v.u : 0u;

  size_t n_valid = 0;
  for (size_t i = 0; i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    size_t blen = 0;
    if (!ends_with(t->name, CALIB_SUFFIX_SUM2, &blen))
      continue;
    if (t->type != QTYPE_F32)
      return osmos_fail(err, "calib '%s': tensor '%s' must be F32", path, t->name);
    if (t->n_dims == 0 || t->n_dims > 2 || t->dims[0] == 0 || t->dims[0] > UINT32_MAX)
      return osmos_fail(err, "calib '%s': tensor '%s' has invalid shape", path, t->name);
    if (t->n_dims == 2 && t->dims[1] != 1u)
      continue; /* 3D/multi-expert llama.cpp imatrix slice: skip cleanly for dense 2D quant */
    char cname[CALIB_NAME_MAX + 16];
    if (blen + sizeof CALIB_SUFFIX_COUNTS >= sizeof cname)
      return osmos_fail(err, "calib '%s': tensor name too long", path);
    memcpy(cname, t->name, blen);
    memcpy(cname + blen, CALIB_SUFFIX_COUNTS, sizeof CALIB_SUFFIX_COUNTS);
    const GgufTensor *ct = gguf_tensor(g, cname);
    if (!ct || ct->type != QTYPE_F32 || ct->bytes != sizeof(float))
      return osmos_fail(err, "calib '%s': missing or invalid F32 scalar '%s'", path, cname);
    n_valid++;
  }
  if (n_valid == 0)
    return osmos_fail(err, "calib '%s': contains no 2D imatrix entries", path);
  if (n_valid_out)
    *n_valid_out = n_valid;
  return true;
}

bool osmos_calib_check_file(const char *path, const char *expected_arch, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!path || !path[0])
    return osmos_fail(err, "calib: empty path");
  Gguf *g = gguf_header(path, err);
  if (!g)
    return false;
  const bool ok = check_header_common(g, path, expected_arch, NULL, NULL, NULL, err);
  gguf_destroy(g);
  return ok;
}

void osmos_calib_destroy(OsmosCalib *c)
{
  if (!c)
    return;
  for (size_t i = 0; i < c->n_entries; i++)
  {
    free(c->entries[i].name);
    free(c->entries[i].weights);
  }
  free(c->entries);
  free(c);
}

OsmosCalib *osmos_calib_open(const char *path, const char *expected_arch, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!path || !path[0])
  {
    osmos_fail(err, "calib: empty path");
    return NULL;
  }
  Gguf *g = gguf_header(path, err);
  if (!g)
    return NULL;
  OsmosCalib *c = calloc(1, sizeof *c);
  if (!c)
  {
    gguf_destroy(g);
    osmos_fail(err, "out of memory");
    return NULL;
  }
  size_t cap = 0;
  if (!check_header_common(g, path, expected_arch, c->arch, &c->samples, &cap, err))
    return osmos_calib_destroy(c), gguf_destroy(g), NULL;
  c->entries = calloc(cap, sizeof *c->entries);
  if (!c->entries)
  {
    osmos_calib_destroy(c);
    gguf_destroy(g);
    osmos_fail(err, "out of memory");
    return NULL;
  }

  const int fd = open(path, O_RDONLY);
  if (fd < 0)
  {
    osmos_calib_destroy(c);
    gguf_destroy(g);
    osmos_fail(err, "calib '%s': open failed: %s", path, strerror(errno));
    return NULL;
  }

  for (size_t i = 0; i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    size_t blen = 0;
    if (!ends_with(t->name, CALIB_SUFFIX_SUM2, &blen))
      continue;
    if (t->n_dims == 2 && t->dims[1] != 1u)
      continue;
    char cname[CALIB_NAME_MAX + 16];
    memcpy(cname, t->name, blen);
    memcpy(cname + blen, CALIB_SUFFIX_COUNTS, sizeof CALIB_SUFFIX_COUNTS);
    const GgufTensor *ct = gguf_tensor(g, cname);
    float count = 0.0f;
    if (!fd_pread_full(fd, &count, sizeof count, ct->offset))
    {
      close(fd);
      osmos_calib_destroy(c);
      gguf_destroy(g);
      osmos_fail(err, "calib '%s': read failed on '%s'", path, cname);
      return NULL;
    }
    if (!isfinite(count) || count < 0.0f)
    {
      close(fd);
      osmos_calib_destroy(c);
      gguf_destroy(g);
      osmos_fail(err, "calib '%s': invalid count %g on '%s'", path, (double)count, cname);
      return NULL;
    }
    if (count == 0.0f)
      continue; /* unexercised layer in external llama.cpp imatrix: skip cleanly */

    const uint32_t cols = (uint32_t)t->dims[0];
    float *buf = malloc((size_t)cols * sizeof *buf);
    char *bname = malloc(blen + 1);
    if (!buf || !bname)
    {
      free(buf);
      free(bname);
      close(fd);
      osmos_calib_destroy(c);
      gguf_destroy(g);
      osmos_fail(err, "out of memory");
      return NULL;
    }
    if (!fd_pread_full(fd, buf, (size_t)cols * sizeof *buf, t->offset))
    {
      free(buf);
      free(bname);
      close(fd);
      osmos_calib_destroy(c);
      gguf_destroy(g);
      osmos_fail(err, "calib '%s': read failed on '%s'", path, t->name);
      return NULL;
    }
    double sum = 0.0;
    for (uint32_t j = 0; j < cols; j++)
    {
      if (!isfinite(buf[j]) || buf[j] < 0.0f)
      {
        osmos_fail(err, "calib '%s': invalid value %g at %s[%u]", path, (double)buf[j], t->name, j);
        free(buf);
        free(bname);
        close(fd);
        osmos_calib_destroy(c);
        gguf_destroy(g);
        return NULL;
      }
      sum += (double)buf[j];
    }
    if (!isfinite(sum) || !(sum > 0.0))
    {
      free(buf);
      free(bname);
      if (!isfinite(sum))
      {
        close(fd);
        osmos_calib_destroy(c);
        gguf_destroy(g);
        osmos_fail(err, "calib '%s': non-finite activation sum on '%s'", path, t->name);
        return NULL;
      }
      continue; /* all-zero activations: skip cleanly */
    }
    /* count cancels in mean normalization; normalizing directly from double sum prevents FP32 div-by-tiny-count overflow. */
    const double inv_mean = (double)cols / sum;
    for (uint32_t j = 0; j < cols; j++)
    {
      float v = (float)((double)buf[j] * inv_mean);
      if (!isfinite(v) || v < CALIB_FLOOR_FRAC)
        v = CALIB_FLOOR_FRAC;
      buf[j] = v;
    }
    memcpy(bname, t->name, blen);
    bname[blen] = '\0';
    c->entries[c->n_entries++] = (OsmosCalibEntry){.name = bname, .cols = cols, .weights = buf};
  }
  close(fd);
  gguf_destroy(g);
  if (c->n_entries == 0)
  {
    osmos_calib_destroy(c);
    osmos_fail(err, "calib '%s': all imatrix entries have zero counts", path);
    return NULL;
  }

  qsort(c->entries, c->n_entries, sizeof *c->entries, cmp_entry);
  for (size_t i = 1; i < c->n_entries; i++)
    if (!strcmp(c->entries[i - 1].name, c->entries[i].name))
    {
      osmos_fail(err, "calib '%s': duplicate entry '%s'", path, c->entries[i].name);
      osmos_calib_destroy(c);
      return NULL;
    }

  uint64_t h = fnv_u64(0x43414c4942313030ull, FNV_SEED);
  h = fnv_u64((uint64_t)c->n_entries, h);
  for (size_t i = 0; i < c->n_entries; i++)
  {
    const OsmosCalibEntry *e = &c->entries[i];
    h = fnv(e->name, strlen(e->name) + 1, h);
    h = fnv_u64(e->cols, h);
    h = fnv(e->weights, (size_t)e->cols * sizeof(float), h);
  }
  c->identity = h;
  return c;
}

const float *osmos_calib_lookup(const OsmosCalib *c, const char *name, uint32_t cols)
{
  if (!c || !name || !cols || !c->n_entries)
    return NULL;
  size_t lo = 0, hi = c->n_entries;
  while (lo < hi)
  {
    const size_t mid = lo + (hi - lo) / 2;
    const int d = strcmp(c->entries[mid].name, name);
    if (d == 0)
      return c->entries[mid].cols == cols ? c->entries[mid].weights : NULL;
    if (d < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  return NULL;
}

typedef struct OutBuf
{
  uint8_t *p;
  size_t n, cap;
  bool oom;
} OutBuf;

static void ob_put(OutBuf *b, const void *src, size_t len)
{
  if (b->oom || !len)
    return;
  if (len > SIZE_MAX - b->n)
  {
    b->oom = true;
    return;
  }
  if (b->n + len > b->cap)
  {
    size_t nc = b->cap ? b->cap * 2 : 4096;
    while (nc < b->n + len)
    {
      if (nc > SIZE_MAX / 2)
      {
        nc = b->n + len;
        break;
      }
      nc *= 2;
    }
    uint8_t *np = realloc(b->p, nc);
    if (!np)
    {
      b->oom = true;
      return;
    }
    b->p = np, b->cap = nc;
  }
  memcpy(b->p + b->n, src, len);
  b->n += len;
}

static void ob_u32(OutBuf *b, uint32_t v) { ob_put(b, &v, 4); }
static void ob_u64(OutBuf *b, uint64_t v) { ob_put(b, &v, 8); }
static void ob_str(OutBuf *b, const char *s)
{
  const size_t len = strlen(s);
  ob_u64(b, (uint64_t)len);
  ob_put(b, s, len);
}
static void ob_kv_str(OutBuf *b, const char *k, const char *v) { ob_str(b, k), ob_u32(b, GGUF_STRING), ob_str(b, v); }
static void ob_kv_u32(OutBuf *b, const char *k, uint32_t v) { ob_str(b, k), ob_u32(b, GGUF_UINT32), ob_u32(b, v); }
static void ob_pad(OutBuf *b, size_t align)
{
  const size_t rem = b->n % align;
  if (rem)
  {
    static const uint8_t z[CALIB_ALIGN] = {0};
    ob_put(b, z, align - rem);
  }
}

static int cmp_wentry(const void *a, const void *b)
{
  const OsmosCalibWriteEntry *ea = *(const OsmosCalibWriteEntry *const *)a;
  const OsmosCalibWriteEntry *eb = *(const OsmosCalibWriteEntry *const *)b;
  return strcmp(ea->name, eb->name);
}

bool osmos_calib_write(const char *path, const char *arch, uint32_t samples, const OsmosCalibWriteEntry *entries,
                       size_t n_entries, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!path || !path[0] || !entries || !n_entries)
    return osmos_fail(err, "calib_write: invalid arguments");
  const OsmosCalibWriteEntry **ord = malloc(n_entries * sizeof *ord);
  if (!ord)
    return osmos_fail(err, "out of memory");
  for (size_t i = 0; i < n_entries; i++)
  {
    const OsmosCalibWriteEntry *e = &entries[i];
    if (!e->name || !e->name[0] || strlen(e->name) >= CALIB_NAME_MAX || !e->cols || !e->in_sum2 || !isfinite(e->count) ||
        !(e->count > 0.0f))
      return free(ord), osmos_fail(err, "calib_write: invalid entry %zu", i);
    for (uint32_t j = 0; j < e->cols; j++)
      if (!isfinite(e->in_sum2[j]) || e->in_sum2[j] < 0.0f)
        return free(ord), osmos_fail(err, "calib_write: non-finite/negative value at %s[%u]", e->name, j);
    ord[i] = e;
  }
  qsort(ord, n_entries, sizeof *ord, cmp_wentry);
  for (size_t i = 1; i < n_entries; i++)
    if (!strcmp(ord[i - 1]->name, ord[i]->name))
    {
      osmos_fail(err, "calib_write: duplicate tensor '%s'", ord[i]->name);
      free(ord);
      return false;
    }

  OutBuf hd = {0};
  const uint64_t n_tensors = (uint64_t)n_entries * 2u;
  const uint64_t n_kv = (arch && arch[0]) ? 3u : 2u;
  ob_put(&hd, "GGUF", 4);
  ob_u32(&hd, 3u);
  ob_u64(&hd, n_tensors);
  ob_u64(&hd, n_kv);
  ob_kv_str(&hd, "general.type", "imatrix");
  if (arch && arch[0])
    ob_kv_str(&hd, "general.architecture", arch);
  ob_kv_u32(&hd, "imatrix.chunk_count", samples);

  uint64_t off = 0;
  for (size_t i = 0; i < n_entries; i++)
  {
    const OsmosCalibWriteEntry *e = ord[i];
    char nm[CALIB_NAME_MAX + 16];
    snprintf(nm, sizeof nm, "%s%s", e->name, CALIB_SUFFIX_SUM2);
    ob_str(&hd, nm);
    ob_u32(&hd, 1u);
    ob_u64(&hd, (uint64_t)e->cols);
    ob_u32(&hd, QTYPE_F32);
    ob_u64(&hd, off);
    const uint64_t sb = (uint64_t)e->cols * sizeof(float);
    off += (sb + CALIB_ALIGN - 1u) & ~(uint64_t)(CALIB_ALIGN - 1u);

    snprintf(nm, sizeof nm, "%s%s", e->name, CALIB_SUFFIX_COUNTS);
    ob_str(&hd, nm);
    ob_u32(&hd, 1u);
    ob_u64(&hd, 1u);
    ob_u32(&hd, QTYPE_F32);
    ob_u64(&hd, off);
    off += CALIB_ALIGN;
  }
  ob_pad(&hd, CALIB_ALIGN);
  if (hd.oom)
    return free(hd.p), free(ord), osmos_fail(err, "out of memory");

  const size_t plen = strlen(path);
  char *tmp = malloc(plen + 13);
  if (!tmp)
    return free(hd.p), free(ord), osmos_fail(err, "out of memory");
  memcpy(tmp, path, plen);
  memcpy(tmp + plen, ".part.XXXXXX", 13);

  const int tfd = mkstemp(tmp);
  FILE *fp = tfd >= 0 ? fdopen(tfd, "wb") : NULL;
  if (tfd >= 0 && !fp)
    close(tfd);
  bool ok = fp && fwrite(hd.p, 1, hd.n, fp) == hd.n;
  static const uint8_t zeros[CALIB_ALIGN] = {0};
  for (size_t i = 0; ok && i < n_entries; i++)
  {
    const OsmosCalibWriteEntry *e = ord[i];
    const size_t sb = (size_t)e->cols * sizeof(float);
    const size_t spad = (CALIB_ALIGN - (sb % CALIB_ALIGN)) % CALIB_ALIGN;
    ok = fwrite(e->in_sum2, 1, sb, fp) == sb && (!spad || fwrite(zeros, 1, spad, fp) == spad);
    const float c = e->count;
    const size_t cpad = (i + 1 < n_entries) ? (CALIB_ALIGN - sizeof c) : 0u;
    ok = ok && fwrite(&c, 1, sizeof c, fp) == sizeof c && (!cpad || fwrite(zeros, 1, cpad, fp) == cpad);
  }
  if (fp && fclose(fp) != 0)
    ok = false;
  if (ok && rename(tmp, path) != 0)
    ok = false;
  if (!ok)
  {
    const int saved_errno = errno;
    if (tfd >= 0)
      unlink(tmp);
    osmos_fail(err, "calib_write: failed writing '%s': %s", path, strerror(saved_errno));
  }
  free(tmp), free(hd.p), free(ord);
  return ok;
}
