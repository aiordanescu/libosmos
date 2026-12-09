/* osmos-serve's images (serve.h): where an IMG line's rows come from - its image source, the encoder seam - and the
   images given by IMG lines until the GEN that names them takes them */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "serve.h"
#include "osmos/err.h"

#define ROWS_MAGIC 0x5752534fu /* "OSRW": a rows file (an encoder's output kept: tests/serve's fixtures, the oracle's) */
#define ROWS_VERSION 1u

/* the rows directory's source: <dir>/<hash>.rows - "OSRW", its version, t, h, w, rows, embd (u32 each), then
   [rows][embd] F32 - the rows an encoder made for the image of that hash, its grid's (rows t h w) */
typedef struct RowsDir
{
  char dir[4096];
} RowsDir;

static bool rows_dir_encode(void *ctx, const char *path, uint64_t hash, uint32_t embd, OsmosImage *im, float **rows,
                            char err[OSMOS_ERR])
{
  (void)path; /* (the image's bytes are the encoder's to read: here its rows are kept, by the bytes' hash) */
  const RowsDir *d = ctx;
  char file[4200];
  snprintf(file, sizeof file, "%s/%016llx.rows", d->dir, (unsigned long long)hash);
  FILE *f = fopen(file, "rb");
  if (!f)
    return osmos_fail(err, "no rows for the image %016llx (the rows directory's)", (unsigned long long)hash);
  uint32_t h[7];
  const bool head = fread(h, sizeof h, 1, f) == 1;
  const uint64_t n = head ? (uint64_t)h[5] * h[6] : 0;
  if (!head || h[0] != ROWS_MAGIC || h[1] != ROWS_VERSION || h[6] != embd || !h[5] ||
      (uint64_t)h[2] * h[3] * h[4] != h[5])
    return fclose(f), osmos_fail(err, "the image %016llx's rows: not a rows file, not %u wide, or not its grid's",
                                 (unsigned long long)hash, embd);
  float *r = malloc(n * sizeof *r);
  if (!r || fread(r, sizeof *r, n, f) != n || fgetc(f) != EOF)
    return free(r), fclose(f), osmos_fail(err, "the image %016llx's rows: short, long or no memory",
                                          (unsigned long long)hash);
  fclose(f);
  *im = (OsmosImage){h[2], h[3], h[4], h[5], embd, r};
  *rows = r;
  return true;
}

static void rows_dir_destroy(void *ctx) { free(ctx); }

bool images_rows_dir(ImageSource *src, const char *dir, char err[OSMOS_ERR])
{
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
    free(s->v[i].rows);
  free(s->v);
  if (s->src.destroy)
    s->src.destroy(s->src.ctx);
  memset(s, 0, sizeof *s);
}

static void drop_at(Images *s, uint32_t i)
{
  free(s->v[i].rows);
  s->v[i] = s->v[--s->n];
}

bool images_give(Images *s, long long rid, uint64_t hash, const char *path, uint32_t embd, OsmosImage *im,
                 char err[OSMOS_ERR])
{
  if (!s->src.encode)
    return osmos_fail(err, "IMG: this engine takes no images (started without an image source: --vision or "
                           "--vision-rows)");
  uint32_t mine = 0;
  for (uint32_t i = 0; i < s->n; i++)
    if (s->v[i].rid == rid && s->v[i].hash == hash) /* given again: the one before replaced */
      drop_at(s, i--);
    else
      mine += s->v[i].rid == rid;
  if (mine >= GEN_IMAGES_MAX || s->n >= s->cap_max)
    return osmos_fail(err, "IMG: more images waiting for their GEN than this engine holds (%u a request, %u in all)",
                      GEN_IMAGES_MAX, s->cap_max);
  if (s->n == s->cap)
  {
    const uint32_t cap = s->cap ? 2 * s->cap : 16;
    Given *v = realloc(s->v, cap * sizeof *v);
    if (!v)
      return osmos_fail(err, "out of memory");
    s->v = v, s->cap = cap;
  }
  Given *g = &s->v[s->n];
  *g = (Given){rid, hash, {0}, NULL};
  if (!s->src.encode(s->src.ctx, path, hash, embd, &g->im, &g->rows, err))
    return false;
  s->n++;
  *im = g->im;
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
    g->img[k].im = s->v[i].im, g->img[k].rows = s->v[i].rows;
    bool again = false; /* the same image named again later: each its own rows */
    for (uint32_t j = k + 1; j < g->n_img; j++)
      again |= g->img[j].hash == g->img[k].hash;
    if (again)
    {
      const size_t bytes = (size_t)s->v[i].im.rows * s->v[i].im.embd * sizeof(float);
      float *copy = malloc(bytes);
      if (!copy)
      {
        g->img[k].rows = NULL, g->img[k].im.data = NULL;
        ok = osmos_fail(err, "out of memory");
        break;
      }
      memcpy(copy, s->v[i].rows, bytes);
      s->v[i].rows = copy, s->v[i].im.data = copy;
    }
    else
      s->v[i].rows = NULL, drop_at(s, i);
  }
  images_drop(s, rid); /* the request's images the rest: none named, none waiting */
  return ok;
}

void images_drop(Images *s, long long rid)
{
  for (uint32_t i = 0; i < s->n; i++)
    if (s->v[i].rid == rid)
      drop_at(s, i--);
}

void images_drop_all(Images *s)
{
  for (uint32_t i = 0; i < s->n; i++)
    free(s->v[i].rows);
  s->n = 0;
}
