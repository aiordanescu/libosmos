/* osmos-serve's images (serve.h): refcounted immutable float row buffers, hardened .rows directory source,
   and staged IMG entries held until GEN takes them */
#define _DEFAULT_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "osmos/err.h"
#include "serve.h"

#define ROWS_MAGIC 0x5752534fu /* "OSRW": pre-encoded rows fixture file */
#define ROWS_VERSION 1u

ServeRows *serve_rows_wrap(float *data)
{
  if (!data)
    return NULL;
  ServeRows *r = malloc(sizeof *r);
  if (!r)
    return NULL;
  atomic_init(&r->refs, 1u);
  r->data = data;
  return r;
}

ServeRows *serve_rows_get(ServeRows *r)
{
  if (r)
    atomic_fetch_add_explicit(&r->refs, 1u, memory_order_relaxed);
  return r;
}

void serve_rows_put(void *p)
{
  ServeRows *r = p;
  if (!r)
    return;
  if (atomic_fetch_sub_explicit(&r->refs, 1u, memory_order_acq_rel) == 1u)
    free(r->data), free(r);
}

typedef struct RowsDir
{
  char dir[SERVE_PATH_CAP];
} RowsDir;

static bool rows_dir_encode(void *ctx, const char *path, uint64_t hash, uint32_t embd, OsmosImage *im,
                            ServeRows **rows_out, char err[OSMOS_ERR])
{
  (void)path;
  const RowsDir *d = ctx;
  char file[SERVE_PATH_CAP + 32];
  const int fw = snprintf(file, sizeof file, "%s/%016llx.rows", d->dir, (unsigned long long)hash);
  if (fw <= 0 || (size_t)fw >= sizeof file)
    return osmos_fail(err, "the image %016llx's rows path is too long", (unsigned long long)hash);
  const int fd = open(file, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0)
    return osmos_fail(err, "no rows for the image %016llx (the rows directory's)", (unsigned long long)hash);
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)(7 * sizeof(uint32_t)))
    return close(fd), osmos_fail(err, "the image %016llx's rows: not a regular rows file", (unsigned long long)hash);
  FILE *f = fdopen(fd, "rb");
  if (!f)
    return close(fd), osmos_fail(err, "out of memory");
  uint32_t h[7];
  const bool head = fread(h, sizeof h, 1, f) == 1;
  const uint64_t hw = head ? (uint64_t)h[3] * h[4] : 0;
  const bool grid_ok = head && h[0] == ROWS_MAGIC && h[1] == ROWS_VERSION && h[6] == embd && h[5] > 0 && h[2] > 0 &&
                       hw > 0 && h[2] <= UINT64_MAX / hw && (uint64_t)h[2] * hw == h[5];
  if (!grid_ok)
    return fclose(f), osmos_fail(err, "the image %016llx's rows: not a rows file, not %u wide, or not its grid's",
                                 (unsigned long long)hash, embd);
  const uint64_t n = (uint64_t)h[5] * h[6];
  if (n > (SIZE_MAX - sizeof h) / sizeof(float) || (uint64_t)st.st_size != sizeof h + n * sizeof(float))
    return fclose(f), osmos_fail(err, "the image %016llx's rows: file size does not match header",
                                 (unsigned long long)hash);
  float *r = malloc((size_t)n * sizeof *r);
  if (!r || fread(r, sizeof *r, (size_t)n, f) != (size_t)n || fgetc(f) != EOF)
    return free(r), fclose(f), osmos_fail(err, "the image %016llx's rows: short, long or no memory",
                                          (unsigned long long)hash);
  fclose(f);
  ServeRows *sr = serve_rows_wrap(r);
  if (!sr)
    return free(r), osmos_fail(err, "out of memory");
  *im = (OsmosImage){h[2], h[3], h[4], h[5], embd, r};
  *rows_out = sr;
  return true;
}

static void rows_dir_destroy(void *ctx) { free(ctx); }

bool images_rows_dir(ImageSource *src, const char *dir, char err[OSMOS_ERR])
{
  struct stat st;
  if (!dir || stat(dir, &st) != 0 || !S_ISDIR(st.st_mode))
    return osmos_fail(err, "--vision-rows '%s': not a readable directory", dir ? dir : "");
  RowsDir *d = calloc(1, sizeof *d);
  if (!d)
    return osmos_fail(err, "out of memory");
  if (snprintf(d->dir, sizeof d->dir, "%s", dir) >= (int)sizeof d->dir)
    return free(d), osmos_fail(err, "--vision-rows: a path past %zu bytes", sizeof d->dir - 1);
  *src = (ImageSource){d, rows_dir_encode, rows_dir_destroy};
  return true;
}

void images_destroy(Images *s)
{
  for (uint32_t i = 0; i < s->n; i++)
    serve_rows_put(s->v[i].rows);
  free(s->v);
  if (s->src.destroy)
    s->src.destroy(s->src.ctx);
  memset(s, 0, sizeof *s);
}

static void drop_at(Images *s, uint32_t i)
{
  s->bytes = s->bytes >= s->v[i].bytes ? s->bytes - s->v[i].bytes : 0;
  serve_rows_put(s->v[i].rows);
  s->v[i] = s->v[--s->n];
}

static bool evict_oldest_other(Images *s, long long keep_rid)
{
  int64_t best = -1;
  for (uint32_t i = 0; i < s->n; i++)
    if (s->v[i].rid != keep_rid && (best < 0 || s->v[i].seq < s->v[best].seq))
      best = (int64_t)i;
  if (best < 0)
    return false;
  drop_at(s, (uint32_t)best);
  return true;
}

bool images_give(Images *s, long long rid, uint64_t hash, const char *path, uint32_t embd, OsmosImage *im,
                 char err[OSMOS_ERR])
{
  if (!s->src.encode)
    return osmos_fail(err, "IMG: this engine takes no images (started without an image source: --vision or "
                           "--vision-rows)");
  uint32_t mine = 0;
  for (uint32_t i = 0; i < s->n;)
    if (s->v[i].rid == rid && s->v[i].hash == hash)
      drop_at(s, i);
    else
      mine += s->v[i].rid == rid, i++;
  if (mine >= GEN_IMAGES_MAX)
    return osmos_fail(err, "IMG: more images waiting for their GEN than this engine holds (%u a request, %u in all)",
                      GEN_IMAGES_MAX, s->cap_max);
  OsmosImage enc_im = {0};
  ServeRows *enc_rows = NULL;
  if (!s->src.encode(s->src.ctx, path, hash, embd, &enc_im, &enc_rows, err))
    return false;
  const uint64_t elems = (uint64_t)enc_im.rows * enc_im.embd;
  const size_t bytes_max = s->bytes_max ? s->bytes_max : SERVE_IMG_BYTES_MAX;
  if (elems > SIZE_MAX / sizeof(float) || (size_t)elems * sizeof(float) > bytes_max)
    return serve_rows_put(enc_rows),
           osmos_fail(err, "IMG: image rows exceed staged image memory limit (%.2f MiB)",
                      (double)bytes_max / (double)(1ull << 20));
  const size_t row_bytes = (size_t)elems * sizeof(float);
  /* Evict oldest staged images from other (e.g., orphaned) rids before refusing */
  while ((s->cap_max && s->n >= s->cap_max) || s->bytes > bytes_max - row_bytes)
  {
    if (!evict_oldest_other(s, rid))
    {
      serve_rows_put(enc_rows);
      return osmos_fail(err, "IMG: staged image limit reached (%u a request, %.2f MiB total)", GEN_IMAGES_MAX,
                        (double)bytes_max / (double)(1ull << 20));
    }
  }
  if (s->n == s->cap)
  {
    const uint32_t cap = s->cap ? 2 * s->cap : 16;
    Given *v = realloc(s->v, (size_t)cap * sizeof *v);
    if (!v)
      return serve_rows_put(enc_rows), osmos_fail(err, "out of memory");
    s->v = v, s->cap = cap;
  }
  s->v[s->n++] = (Given){rid, hash, ++s->seq, row_bytes, enc_im, enc_rows};
  s->bytes += row_bytes;
  *im = enc_im;
  return true;
}

bool images_take(Images *s, long long rid, Gen *g, char err[OSMOS_ERR])
{
  bool ok = true;
  for (uint32_t k = 0; k < g->n_img && ok; k++)
  {
    uint32_t i = 0;
    while (i < s->n && (s->v[i].rid != rid || s->v[i].hash != g->img[k].hash))
      i++;
    if (i == s->n)
    {
      osmos_fail(err, "img=: the image %016llx not given (IMG before its GEN)", (unsigned long long)g->img[k].hash);
      ok = false;
      break;
    }
    /* zero-copy refcounted handoff: duplicate images in one GEN share immutable ServeRows */
    ServeRows *sr = serve_rows_get(s->v[i].rows);
    g->img[k].im = s->v[i].im;
    g->img[k].rows = sr->data;
    g->img[k].rows_ref = sr;
    g->img[k].rows_free = serve_rows_put;
    bool again = false;
    for (uint32_t j = k + 1; j < g->n_img; j++)
      again |= g->img[j].hash == g->img[k].hash;
    if (!again)
      drop_at(s, i);
  }
  images_drop(s, rid); /* drop any unused staged images for this request */
  return ok;
}

void images_drop(Images *s, long long rid)
{
  for (uint32_t i = 0; i < s->n;)
    if (s->v[i].rid == rid)
      drop_at(s, i);
    else
      i++;
}

void images_drop_all(Images *s)
{
  for (uint32_t i = 0; i < s->n; i++)
    serve_rows_put(s->v[i].rows);
  s->n = 0, s->bytes = 0;
}
