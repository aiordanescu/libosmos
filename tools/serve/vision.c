/* osmos-serve's native image source (serve.h, --vision): single-pass dual FNV-1a verification,
   zero-copy refcounted LRU encoded-row cache, and GPU ViT projector in its own ledger */
#define _DEFAULT_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "osmos/err.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/fnv.h"
#include "osmos/vision/vision.h"
#include "serve.h"

#define IMAGE_BYTES_MAX (512ull << 20)
#define IMAGE_PIXELS_MAX (1ull << 26) /* 8192 x 8192 */
#define CACHE_BYTES_MAX (512ull << 20)
#define CACHE_SLOTS_MAX 32u
#define VISION_FNV_SEED2 (FNV_SEED ^ 0x9e3779b97f4a7c15ull)

typedef struct RowCacheEntry
{
  uint64_t hash;
  uint64_t hash2;
  size_t src_len;
  uint32_t t, h, w;
  uint32_t n_tokens, n_embd;
  size_t row_bytes;
  ServeRows *rows; /* refcounted immutable float rows (zero-copy cache hit & miss) */
  uint64_t tick;
} RowCacheEntry;

typedef struct Encoder
{
  OsmosLedger *ledger;
  OsmosVision *v;
  RowCacheEntry cache[CACHE_SLOTS_MAX];
  uint32_t cache_n;
  size_t cache_bytes;
  uint64_t cache_tick;
} Encoder;

/* single-pass dual 64-bit FNV-1a over raw image bytes (avoids two separate memory scans) */
static void fnv_pair(const uint8_t *b, size_t n, uint64_t *h1_out, uint64_t *h2_out)
{
  uint64_t h1 = FNV_SEED, h2 = VISION_FNV_SEED2;
  for (size_t i = 0; i < n; i++)
    h1 = (h1 ^ b[i]) * FNV_PRIME, h2 = (h2 ^ b[i]) * FNV_PRIME;
  *h1_out = h1, *h2_out = h2;
}

static void cache_drop(Encoder *c, uint32_t idx)
{
  serve_rows_put(c->cache[idx].rows);
  c->cache_bytes -= c->cache[idx].row_bytes;
  c->cache[idx] = c->cache[--c->cache_n];
}

static bool cache_get(Encoder *c, uint64_t hash, uint64_t hash2, size_t src_len, uint32_t embd, OsmosImage *im,
                      ServeRows **rows_out)
{
  for (uint32_t i = 0; i < c->cache_n; i++)
  {
    RowCacheEntry *e = &c->cache[i];
    if (e->hash == hash && e->hash2 == hash2 && e->src_len == src_len && e->n_embd == embd)
    {
      e->tick = ++c->cache_tick;
      *rows_out = serve_rows_get(e->rows);
      *im = (OsmosImage){e->t, e->h, e->w, e->n_tokens, e->n_embd, e->rows->data};
      return true;
    }
  }
  return false;
}

/* evict LRU entries BEFORE inserting; zero-copy refcount share with caller (eliminates 2x RAM spike) */
static void cache_put(Encoder *c, uint64_t hash, uint64_t hash2, size_t src_len, const OsmosImage *im, ServeRows *sr)
{
  const uint64_t elems = (uint64_t)im->rows * im->embd;
  if (!elems || elems > CACHE_BYTES_MAX / sizeof(float))
    return;
  const size_t row_bytes = (size_t)elems * sizeof(float);
  for (uint32_t i = 0; i < c->cache_n;)
    if (c->cache[i].hash == hash && c->cache[i].hash2 == hash2 && c->cache[i].src_len == src_len)
      cache_drop(c, i);
    else
      i++;
  while (c->cache_n && (c->cache_n >= CACHE_SLOTS_MAX || c->cache_bytes + row_bytes > CACHE_BYTES_MAX))
  {
    uint32_t lru = 0;
    for (uint32_t i = 1; i < c->cache_n; i++)
      if (c->cache[i].tick < c->cache[lru].tick)
        lru = i;
    cache_drop(c, lru);
  }
  c->cache[c->cache_n++] = (RowCacheEntry){hash,    hash2,    src_len,   im->t,
                                           im->h,   im->w,    im->rows,  im->embd,
                                           row_bytes, serve_rows_get(sr), ++c->cache_tick};
  c->cache_bytes += row_bytes;
}

static uint8_t *slurp(const char *path, size_t *n, char err[OSMOS_ERR])
{
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0)
  {
    const int e = errno;
    osmos_fail(err, "the image's file not read (%s)", strerror(e));
    return NULL;
  }
  struct stat st;
  if (fstat(fd, &st) != 0)
  {
    const int e = errno;
    close(fd);
    osmos_fail(err, "the image's file not stat'd (%s)", strerror(e));
    return NULL;
  }
  if (!S_ISREG(st.st_mode))
  {
    close(fd);
    osmos_fail(err, "the image's file not read (not a regular file)");
    return NULL;
  }
  if (st.st_size <= 0 || (uint64_t)st.st_size > IMAGE_BYTES_MAX)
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

static bool encoder_encode(void *ctx, const char *path, uint64_t hash, uint32_t embd, OsmosImage *im,
                           ServeRows **rows_out, char err[OSMOS_ERR])
{
  Encoder *c = ctx;
  size_t n = 0;
  uint8_t *b = slurp(path, &n, err);
  if (!b)
    return false;
  uint64_t h1 = 0, h2 = 0;
  fnv_pair(b, n, &h1, &h2);
  if (h1 != hash)
    return free(b), osmos_fail(err, "the image's bytes are not its hash's (%016llx: their 64-bit FNV-1a)",
                               (unsigned long long)hash);
  if (cache_get(c, hash, h2, n, embd, im, rows_out))
    return free(b), true;
  const bool was_loaded = osmos_vision_loaded(c->v);
  const double t0 = was_loaded ? 0.0 : now_ms();
  OsmosVisionEmbeds e = {0};
  const bool ok = osmos_vision_encode(c->v, b, n, &e, err);
  free(b);
  if (!ok)
    return false;
  if (!was_loaded && osmos_vision_loaded(c->v))
    out("NOTE vision: encoder loaded on first image (%.2f GiB in its ledger, %.0f ms)\n",
        (double)ledger_taken(c->ledger) / SERVE_GIB, now_ms() - t0);
  if (e.n_embd != embd || !e.n_tokens || (uint64_t)e.t * e.h * e.w != e.n_tokens)
    return osmos_vision_embeds_free(&e), osmos_fail(err, "the encoder's rows: %u wide (the model's %u), or not its "
                                                         "grid's", e.n_embd, embd);
  ServeRows *sr = serve_rows_wrap(e.rows);
  if (!sr)
    return osmos_vision_embeds_free(&e), osmos_fail(err, "out of memory");
  *im = (OsmosImage){e.t, e.h, e.w, e.n_tokens, e.n_embd, sr->data};
  *rows_out = sr;
  cache_put(c, hash, h2, n, im, sr);
  return true;
}

static void encoder_destroy(void *ctx)
{
  Encoder *c = ctx;
  for (uint32_t i = 0; i < c->cache_n; i++)
    serve_rows_put(c->cache[i].rows);
  c->cache_n = 0, c->cache_bytes = 0;
  osmos_vision_destroy(c->v);
  const uint64_t left = ledger_taken(c->ledger);
  if (left)
    fprintf(stderr, "osmos-serve: the encoder's ledger holds %llu bytes after it is gone\n", (unsigned long long)left);
  ledger_destroy(c->ledger);
  free(c);
}

#define VISION_QWEN_TOKEN_PX (32u * 32u) /* a Qwen3-VL token: 16-pixel patches merged 2 x 2 */

bool images_encoder(ImageSource *src, const char *mmproj, uint32_t *tokens, uint64_t ram_kept, uint32_t embd,
                    uint64_t *reserved, char err[OSMOS_ERR])
{
  Encoder *c = calloc(1, sizeof *c);
  if (!c)
    return osmos_fail(err, "out of memory");
  const uint32_t init_tok = *tokens ? *tokens : 1024u;
  const OsmosVisionOpts o = {mmproj, OSMOS_VISION_QWEN_MIN_PIXELS, (uint64_t)init_tok * VISION_QWEN_TOKEN_PX,
                              IMAGE_PIXELS_MAX, true};
  if (!(c->ledger = ledger_create(ram_kept, err)) || !(c->v = osmos_vision_create(&o, c->ledger, err)))
  {
    ledger_destroy(c->ledger), free(c);
    return osmos_context(err, "--vision"), false;
  }
  uint32_t patch = 0, merge = 0, ev = 0;
  float mean[3], std[3];
  osmos_vision_shape(c->v, &patch, &merge, &ev, mean, std);
  if (!patch || !merge)
  {
    osmos_fail(err, "--vision: invalid projector patch/merge dimensions (%u x %u)", patch, merge);
    encoder_destroy(c);
    return false;
  }
  /* --vision-tokens counts merged patches (0: projector native default — 4096 Muse, 1024 Qwen/Pixtral) */
  const uint32_t eff_tokens = *tokens ? *tokens : osmos_vision_default_tokens(c->v);
  const uint64_t token_px = (uint64_t)(patch * merge) * (patch * merge);
  const uint64_t want_max = (uint64_t)eff_tokens * token_px;
  uint64_t want_min = (uint64_t)OSMOS_VISION_MIN_TOKENS * token_px;
  if (want_min > want_max)
    want_min = want_max;
  if (want_max != o.max_pixels || want_min != o.min_pixels)
  {
    OsmosVisionOpts own = o;
    own.min_pixels = want_min;
    own.max_pixels = want_max;
    osmos_vision_destroy(c->v);
    if (!(c->v = osmos_vision_create(&own, c->ledger, err)))
    {
      encoder_destroy(c);
      return osmos_context(err, "--vision"), false;
    }
  }
  if (osmos_vision_n_embd(c->v) != embd)
  {
    osmos_fail(err, "--vision: the projector's rows are %u wide, the model's embedding %u (another model's mmproj)",
               osmos_vision_n_embd(c->v), embd);
    encoder_destroy(c);
    return false;
  }
  *tokens = eff_tokens;
  *reserved = osmos_vision_bytes(c->v);
  *src = (ImageSource){c, encoder_encode, encoder_destroy};
  return true;
}
