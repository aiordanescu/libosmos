/* osmos-serve's native image source (serve.h, --vision): the image at an IMG's path encoded on the GPU by src/vision
   (osmos/vision/vision.h) - the projector read once at the start, its weights and scratch in a ledger of its own made
   before the engine's build, so the build's sizing reads the room the encoder left. an encode allocates nothing on
   the GPU; it runs on the engine's thread, between its steps (on_line: an IMG is a line), on its own stream */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "serve.h"
#include "osmos/err.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/fnv.h"
#include "osmos/vision/vision.h"

#define IMAGE_BYTES_MAX (512ull << 20) /* an image file's bytes at most (osmos-api's own cap is its request body's) */
#define IMAGE_PIXELS_MAX (1ull << 26)   /* an image's own pixels at most (osmos-api's API_IMAGE_PIXELS): 8192 x 8192 */
#define CACHE_BYTES_MAX (128ull << 20)  /* bounded LRU encoded-row cache for repeat multi-turn image prompts */
#define CACHE_SLOTS_MAX 32u

typedef struct RowCacheEntry
{
  uint64_t hash;     /* primary 64-bit FNV-1a (FNV_SEED) */
  uint64_t hash2;    /* secondary 64-bit FNV-1a (alternate seed) for collision safety */
  size_t src_len;    /* raw image byte length */
  uint32_t t, h, w;
  uint32_t n_tokens, n_embd;
  size_t row_bytes;
  float *rows;       /* owned by Encoder (SCOPE.md: freed on eviction or encoder_destroy) */
  uint64_t tick;     /* LRU access timestamp */
} RowCacheEntry;

typedef struct Encoder
{
  OsmosLedger *ledger; /* the encoder's own: its every byte, all of it given back at destroy */
  OsmosVision *v;
  RowCacheEntry cache[CACHE_SLOTS_MAX];
  uint32_t cache_n;
  size_t cache_bytes;
  uint64_t cache_tick;
} Encoder;

static void cache_drop(Encoder *c, uint32_t idx)
{
  free(c->cache[idx].rows);
  c->cache_bytes -= c->cache[idx].row_bytes;
  c->cache[idx] = c->cache[--c->cache_n];
}

static bool cache_get(Encoder *c, uint64_t hash, uint64_t hash2, size_t src_len, uint32_t embd, OsmosImage *im,
                      float **rows)
{
  for (uint32_t i = 0; i < c->cache_n; i++)
  {
    RowCacheEntry *e = &c->cache[i];
    if (e->hash == hash && e->hash2 == hash2 && e->src_len == src_len && e->n_embd == embd)
    {
      float *copy = malloc(e->row_bytes);
      if (!copy)
        return false;
      memcpy(copy, e->rows, e->row_bytes);
      e->tick = ++c->cache_tick;
      *im = (OsmosImage){e->t, e->h, e->w, e->n_tokens, e->n_embd, copy};
      *rows = copy;
      return true;
    }
  }
  return false;
}

static void cache_put(Encoder *c, uint64_t hash, uint64_t hash2, size_t src_len, const OsmosImage *im)
{
  const size_t row_bytes = (size_t)im->rows * im->embd * sizeof(float);
  if (!row_bytes || row_bytes > CACHE_BYTES_MAX)
    return;
  for (uint32_t i = 0; i < c->cache_n;)
  {
    if (c->cache[i].hash == hash && c->cache[i].hash2 == hash2 && c->cache[i].src_len == src_len)
      cache_drop(c, i);
    else
      i++;
  }
  float *copy = malloc(row_bytes);
  if (!copy)
    return;
  memcpy(copy, im->data, row_bytes);
  while (c->cache_n && (c->cache_n >= CACHE_SLOTS_MAX || c->cache_bytes + row_bytes > CACHE_BYTES_MAX))
  {
    uint32_t lru = 0;
    for (uint32_t i = 1; i < c->cache_n; i++)
      if (c->cache[i].tick < c->cache[lru].tick)
        lru = i;
    cache_drop(c, lru);
  }
  c->cache[c->cache_n++] =
      (RowCacheEntry){hash, hash2, src_len, im->t, im->h, im->w, im->rows, im->embd, row_bytes, copy, ++c->cache_tick};
  c->cache_bytes += row_bytes;
}

/* the file at path whole (*n its bytes, malloc'd), or NULL with why */
static uint8_t *slurp(const char *path, size_t *n, char err[OSMOS_ERR])
{
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode))
  {
    if (fd >= 0)
      close(fd);
    osmos_fail(err, "the image's file not read (%s)", fd < 0 ? strerror(errno) : "not a file");
    return NULL;
  }
  if (!st.st_size || (uint64_t)st.st_size > IMAGE_BYTES_MAX)
  {
    close(fd);
    osmos_fail(err, "the image's file: %lld bytes (1 .. %llu)", (long long)st.st_size,
               (unsigned long long)IMAGE_BYTES_MAX);
    return NULL;
  }
  uint8_t *b = malloc((size_t)st.st_size);
  size_t got = 0;
  while (b && got < (size_t)st.st_size)
  {
    const ssize_t k = read(fd, b + got, (size_t)st.st_size - got);
    if (k < 0 && errno == EINTR)
      continue;
    if (k <= 0)
      break;
    got += (size_t)k;
  }
  close(fd);
  if (!b || got != (size_t)st.st_size)
  {
    free(b);
    osmos_fail(err, b ? "the image's file: short" : "out of memory");
    return NULL;
  }
  *n = got;
  return b;
}

static bool encoder_encode(void *ctx, const char *path, uint64_t hash, uint32_t embd, OsmosImage *im, float **rows,
                           char err[OSMOS_ERR])
{
  Encoder *c = ctx;
  size_t n = 0;
  uint8_t *b = slurp(path, &n, err);
  if (!b)
    return false;
  /* the hash names the rows in every prefix and slot: an image whose bytes are not its name's refused, never keyed
     as another's */
  if (fnv(b, n, FNV_SEED) != hash)
    return free(b), osmos_fail(err, "the image's bytes are not its hash's (%016llx: their 64-bit FNV-1a)",
                               (unsigned long long)hash);
  const uint64_t hash2 = fnv(b, n, FNV_SEED ^ 0x9e3779b97f4a7c15ull);
  if (cache_get(c, hash, hash2, n, embd, im, rows))
    return free(b), true;
  OsmosVisionEmbeds e = {0};
  const bool ok = osmos_vision_encode(c->v, b, n, &e, err);
  free(b);
  if (!ok)
    return false;
  if (e.n_embd != embd || !e.n_tokens || (uint64_t)e.t * e.h * e.w != e.n_tokens)
    return osmos_vision_embeds_free(&e), osmos_fail(err, "the encoder's rows: %u wide (the model's %u), or not its "
                                                         "grid's", e.n_embd, embd);
  *im = (OsmosImage){e.t, e.h, e.w, e.n_tokens, e.n_embd, e.rows};
  *rows = e.rows;
  cache_put(c, hash, hash2, n, im);
  return true;
}

static void encoder_destroy(void *ctx)
{
  Encoder *c = ctx;
  for (uint32_t i = 0; i < c->cache_n; i++)
    free(c->cache[i].rows);
  c->cache_n = 0, c->cache_bytes = 0;
  osmos_vision_destroy(c->v);
  const uint64_t left = ledger_taken(c->ledger);
  if (left)
    fprintf(stderr, "osmos-serve: the encoder's ledger holds %llu bytes after it is gone\n", (unsigned long long)left);
  ledger_destroy(c->ledger);
  free(c);
}

bool images_encoder(ImageSource *src, const char *mmproj, uint32_t tokens, uint64_t ram_kept, uint32_t embd,
                    uint64_t *held, char err[OSMOS_ERR])
{
  Encoder *c = calloc(1, sizeof *c);
  if (!c)
    return osmos_fail(err, "out of memory");
  /* tokens merged rows at most: smart_resize's max_pixels (a merged row is merge x merge patches of patch^2 pixels:
     32 x 32 on qwen3vl) - a larger image resized down to it, as Qwen's processor does with its max_pixels */
  const OsmosVisionOpts o = {mmproj, OSMOS_VISION_QWEN_MIN_PIXELS, (uint64_t)tokens * 1024u, IMAGE_PIXELS_MAX};
  if (!(c->ledger = ledger_create(ram_kept, err)) || !(c->v = osmos_vision_create(&o, c->ledger, err)))
  {
    ledger_destroy(c->ledger), free(c);
    return osmos_context(err, "--vision"), false;
  }
  uint32_t patch = 0, merge = 0, ev = 0;
  float mean[3], std[3];
  osmos_vision_shape(c->v, &patch, &merge, &ev, mean, std);
  if (patch * merge != 32)
  {
    osmos_fail(err, "--vision: a projector of %u-pixel patches merged %u x %u (--vision-tokens counts 32 x 32 "
                    "pixels a row)", patch, merge, merge);
    encoder_destroy(c);
    return false;
  }
  if (osmos_vision_n_embd(c->v) != embd)
  {
    osmos_fail(err, "--vision: the projector's rows are %u wide, the model's embedding %u (another model's mmproj)",
               osmos_vision_n_embd(c->v), embd);
    encoder_destroy(c);
    return false;
  }
  *held = ledger_taken(c->ledger);
  *src = (ImageSource){c, encoder_encode, encoder_destroy};
  return true;
}
