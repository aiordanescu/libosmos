#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fd_io.h"
#include "osmos/mem/rowread.h"

#define ROWREAD_CACHE_WAYS 4
#define ROWREAD_CACHE_STRIPES 256 /* power of 2: stripe = set & 255 (<0.4% collision across 64 workers) */

enum
{
  ROW_EMPTY = 0,
  ROW_INFLIGHT = 1,
  ROW_READY = 2,
};

typedef struct RowCacheStripe
{
  _Alignas(64) pthread_mutex_t mu;
  pthread_cond_t cv;
  uint32_t clk;
  uint64_t hits, misses, coalesced;
} RowCacheStripe;

typedef struct RowCacheSet
{
  uint64_t tag[ROWREAD_CACHE_WAYS];     /* file byte offset */
  uint32_t gen[ROWREAD_CACHE_WAYS];     /* valid iff gen[w] == cache->gen */
  uint32_t stamp[ROWREAD_CACHE_WAYS];   /* per-stripe LRU counter */
  uint16_t waiters[ROWREAD_CACHE_WAYS]; /* pins way against eviction while waiters wake */
  uint8_t state[ROWREAD_CACHE_WAYS];    /* ROW_EMPTY / ROW_INFLIGHT / ROW_READY */
} RowCacheSet;

typedef struct RowCache
{
  RowCacheStripe stripes[ROWREAD_CACHE_STRIPES];
  RowCacheSet *sets;
  uint8_t *data; /* [n_sets * ROWREAD_CACHE_WAYS * row_bytes] */
  uint64_t n_sets;
  uint64_t alloc_bytes;
  uint32_t row_bytes;
  uint32_t gen; /* O(1) invalidation on file identity change */
  bool has_id;
  dev_t dev;
  ino_t ino;
  off_t size;
  struct timespec mtim;
} RowCache;

struct Rowread
{
  pthread_mutex_t mu;
  pthread_cond_t go, done;
  pthread_t th[ROWREAD_MAX_THREADS];
  int n_th, busy;
  uint64_t batch; /* a call's number: a worker's cue that there is a new one */
  bool stop;
  bool pending;   /* a batch handed out and not yet waited for */
  bool use_cache; /* true for this batch when cache matches fd identity and bytes */
  int fd;
  const uint64_t *offset;
  uint32_t n, bytes, take;
  uint8_t *dst;
  atomic_uint next;
  atomic_bool failed;
  RowCache *cache;
};

static inline uint64_t hash_off(uint64_t x)
{
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

static inline uint64_t cache_set(const RowCache *c, uint64_t off)
{
  return (uint64_t)(((__uint128_t)hash_off(off) * c->n_sets) >> 64);
}

static inline uint8_t *slot_ptr(RowCache *c, uint64_t s, int w)
{
  return c->data + (s * (uint64_t)ROWREAD_CACHE_WAYS + (uint64_t)w) * (uint64_t)c->row_bytes;
}

static void rowcache_destroy(RowCache *c)
{
  if (!c)
    return;
  for (int i = 0; i < ROWREAD_CACHE_STRIPES; i++)
  {
    pthread_cond_destroy(&c->stripes[i].cv);
    pthread_mutex_destroy(&c->stripes[i].mu);
  }
  free(c->data);
  free(c->sets);
  free(c);
}

static RowCache *rowcache_create(uint32_t row_bytes, uint64_t cache_bytes)
{
  if (!row_bytes)
    return NULL;
  const uint64_t hdr = sizeof(RowCache);
  const uint64_t per_set = sizeof(RowCacheSet) + (uint64_t)ROWREAD_CACHE_WAYS * (uint64_t)row_bytes;
  if (cache_bytes <= hdr || (cache_bytes - hdr) < per_set)
    return NULL;
  const uint64_t n_sets = (cache_bytes - hdr) / per_set;
  const uint64_t data_bytes = n_sets * (uint64_t)ROWREAD_CACHE_WAYS * (uint64_t)row_bytes;
  RowCache *c = calloc(1, sizeof *c);
  if (!c)
    return NULL;
  c->sets = calloc((size_t)n_sets, sizeof *c->sets);
  c->data = malloc((size_t)data_bytes);
  if (!c->sets || !c->data)
  {
    free(c->data);
    free(c->sets);
    free(c);
    return NULL;
  }
  for (int i = 0; i < ROWREAD_CACHE_STRIPES; i++)
  {
    pthread_mutex_init(&c->stripes[i].mu, NULL);
    pthread_cond_init(&c->stripes[i].cv, NULL);
  }
  c->n_sets = n_sets;
  c->row_bytes = row_bytes;
  c->gen = 1;
  c->alloc_bytes = hdr + n_sets * per_set;
  return c;
}

uint32_t rowread_take(uint32_t n, int threads)
{
  if (threads < 1)
    return 1;
  const uint64_t even = ((uint64_t)n + (uint64_t)threads - 1u) / (uint64_t)threads;
  return even < 1 ? 1u : even > ROWREAD_TAKE ? ROWREAD_TAKE : (uint32_t)even;
}

static void read_one_cached(Rowread *r, uint64_t off, uint8_t *dst)
{
  RowCache *c = r->cache;
  const uint32_t bytes = r->bytes, gen = c->gen;
  const uint64_t s = cache_set(c, off);
  RowCacheStripe *st = &c->stripes[s & (ROWREAD_CACHE_STRIPES - 1u)];
  RowCacheSet *set = &c->sets[s];

  pthread_mutex_lock(&st->mu);
  int hit = -1, inf = -1;
  for (int w = 0; w < ROWREAD_CACHE_WAYS; w++)
  {
    if (set->gen[w] != gen || set->state[w] == ROW_EMPTY)
      continue;
    if (set->tag[w] == off)
    {
      if (set->state[w] == ROW_READY)
        hit = w;
      else
        inf = w;
      break;
    }
  }
  if (hit >= 0)
  {
    memcpy(dst, slot_ptr(c, s, hit), bytes);
    set->stamp[hit] = ++st->clk;
    st->hits++;
    pthread_mutex_unlock(&st->mu);
    return;
  }
  if (inf >= 0)
  {
    /* Single-flight dedup: pin this way via waiters[inf] until we finish copying the leader's data */
    set->waiters[inf]++;
    while (set->gen[inf] == gen && set->tag[inf] == off && set->state[inf] == ROW_INFLIGHT)
      pthread_cond_wait(&st->cv, &st->mu);
    const bool ok = set->gen[inf] == gen && set->tag[inf] == off && set->state[inf] == ROW_READY;
    if (ok)
    {
      memcpy(dst, slot_ptr(c, s, inf), bytes);
      set->stamp[inf] = ++st->clk;
      st->coalesced++;
    }
    set->waiters[inf]--;
    pthread_mutex_unlock(&st->mu);
    if (!ok)
      atomic_store(&r->failed, true);
    return;
  }

  /* Miss: choose an unpinned victim (prefer stale/empty, else LRU) */
  uint32_t min_st = UINT32_MAX;
  int vic = -1;
  for (int w = 0; w < ROWREAD_CACHE_WAYS; w++)
  {
    const bool stale = set->gen[w] != gen;
    if (!stale && (set->state[w] == ROW_INFLIGHT || set->waiters[w] > 0))
      continue;
    if (stale || set->state[w] == ROW_EMPTY)
    {
      vic = w;
      break;
    }
    if (vic < 0 || set->stamp[w] < min_st)
    {
      min_st = set->stamp[w];
      vic = w;
    }
  }
  if (vic < 0)
  {
    /* All 4 ways pinned in-flight or waking: direct unlocked pread (deadlock-free) */
    st->misses++;
    pthread_mutex_unlock(&st->mu);
    if (!fd_pread_full(r->fd, dst, bytes, off))
      atomic_store(&r->failed, true);
    return;
  }
  set->tag[vic] = off;
  set->gen[vic] = gen;
  set->state[vic] = ROW_INFLIGHT;
  set->waiters[vic] = 0;
  st->misses++;
  pthread_mutex_unlock(&st->mu);

  const bool ok = fd_pread_full(r->fd, dst, bytes, off);
  if (ok)
    memcpy(slot_ptr(c, s, vic), dst, bytes); /* way is exclusively owned while ROW_INFLIGHT */
  else
    atomic_store(&r->failed, true);

  pthread_mutex_lock(&st->mu);
  if (ok)
  {
    set->stamp[vic] = ++st->clk;
    set->state[vic] = ROW_READY;
  }
  else
  {
    set->state[vic] = ROW_EMPTY;
  }
  if (set->waiters[vic] > 0)
    pthread_cond_broadcast(&st->cv);
  pthread_mutex_unlock(&st->mu);
}

static void read_rows(Rowread *r)
{
  const bool cached = r->use_cache;
  for (;;)
  {
    const uint32_t a = atomic_fetch_add(&r->next, r->take);
    if (a >= r->n)
      return;
    const uint32_t z = r->n - a < r->take ? r->n : a + r->take;
    for (uint32_t i = a; i < z; i++)
    {
      uint8_t *dst = r->dst + (uint64_t)i * r->bytes;
      if (cached)
        read_one_cached(r, r->offset[i], dst);
      else if (!fd_pread_full(r->fd, dst, r->bytes, r->offset[i]))
        atomic_store(&r->failed, true);
    }
  }
}

static void *work(void *arg)
{
  Rowread *r = arg;
  uint64_t seen = 0;
  pthread_mutex_lock(&r->mu);
  for (;;)
  {
    while (!r->stop && r->batch == seen)
      pthread_cond_wait(&r->go, &r->mu);
    if (r->stop)
      break;
    seen = r->batch;
    r->busy++;
    pthread_mutex_unlock(&r->mu);
    read_rows(r);
    pthread_mutex_lock(&r->mu);
    if (--r->busy == 0)
      pthread_cond_signal(&r->done);
  }
  pthread_mutex_unlock(&r->mu);
  return NULL;
}

Rowread *rowread_create_cached(int threads, uint32_t row_bytes, uint64_t cache_bytes)
{
  if (threads < 1 || threads > ROWREAD_MAX_THREADS)
    return NULL;
  RowCache *cache = NULL;
  if (cache_bytes > 0)
  {
    cache = rowcache_create(row_bytes, cache_bytes);
    if (!cache)
      return NULL;
  }
  Rowread *r = calloc(1, sizeof *r);
  if (!r)
  {
    rowcache_destroy(cache);
    return NULL;
  }
  r->cache = cache;
  pthread_mutex_init(&r->mu, NULL);
  pthread_cond_init(&r->go, NULL);
  pthread_cond_init(&r->done, NULL);
  for (int i = 0; i < threads; i++)
    if (pthread_create(&r->th[i], NULL, work, r) == 0)
      r->n_th++;
    else
    {
      rowread_destroy(r);
      return NULL;
    }
  return r;
}

Rowread *rowread_create(int threads) { return rowread_create_cached(threads, 0, 0); }

uint64_t rowread_cache_bytes(const Rowread *r) { return r && r->cache ? r->cache->alloc_bytes : 0; }

void rowread_stats(const Rowread *r, RowreadStats *out)
{
  if (!out)
    return;
  out->hits = 0, out->misses = 0, out->coalesced = 0;
  if (!r || !r->cache)
    return;
  RowCache *c = r->cache;
  for (int i = 0; i < ROWREAD_CACHE_STRIPES; i++)
  {
    pthread_mutex_lock(&c->stripes[i].mu);
    out->hits += c->stripes[i].hits;
    out->misses += c->stripes[i].misses;
    out->coalesced += c->stripes[i].coalesced;
    pthread_mutex_unlock(&c->stripes[i].mu);
  }
}

void rowread_destroy(Rowread *r)
{
  if (!r)
    return;
  (void)rowread_wait(r); /* a pending batch's rows written while its dst lives */
  pthread_mutex_lock(&r->mu);
  r->stop = true;
  pthread_cond_broadcast(&r->go);
  pthread_mutex_unlock(&r->mu);
  for (int i = 0; i < r->n_th; i++)
    pthread_join(r->th[i], NULL);
  pthread_cond_destroy(&r->go);
  pthread_cond_destroy(&r->done);
  pthread_mutex_destroy(&r->mu);
  rowcache_destroy(r->cache);
  free(r);
}

bool rowread_start(Rowread *r, int fd, const uint64_t *offset, uint32_t n, uint32_t bytes, uint8_t *dst)
{
  if (!r)
    return false;
  pthread_mutex_lock(&r->mu);
  if (r->pending)
  {
    pthread_mutex_unlock(&r->mu);
    return false;
  }
  if (n == 0)
  {
    pthread_mutex_unlock(&r->mu);
    return true;
  }
  if (!offset || !dst || !bytes)
  {
    pthread_mutex_unlock(&r->mu);
    return false;
  }
  /* a worker that woke late for the last batch (after it was done) is in it still, reading its fields: they are
     changed once it is out (it takes nothing - every row was) */
  while (r->busy > 0)
    pthread_cond_wait(&r->done, &r->mu);
  r->use_cache = false;
  if (r->cache && bytes == r->cache->row_bytes)
  {
    struct stat st;
    if (fstat(fd, &st) == 0)
    {
      RowCache *c = r->cache;
      const bool same = c->has_id && c->dev == st.st_dev && c->ino == st.st_ino && c->size == st.st_size &&
                        c->mtim.tv_sec == st.st_mtim.tv_sec && c->mtim.tv_nsec == st.st_mtim.tv_nsec;
      if (!same)
      {
        c->has_id = true;
        c->dev = st.st_dev;
        c->ino = st.st_ino;
        c->size = st.st_size;
        c->mtim = st.st_mtim;
        c->gen++;
        if (c->gen == 0)
        {
          memset(c->sets, 0, (size_t)c->n_sets * sizeof *c->sets);
          c->gen = 1;
        }
      }
      r->use_cache = true;
    }
  }
  r->fd = fd, r->offset = offset, r->n = n, r->bytes = bytes, r->dst = dst;
  r->take = rowread_take(n, r->n_th + 1); /* (the waiting caller reads too) */
  atomic_store(&r->next, 0);
  atomic_store(&r->failed, false);
  r->batch++, r->pending = true;
  pthread_cond_broadcast(&r->go);
  pthread_mutex_unlock(&r->mu);
  return true;
}

bool rowread_wait(Rowread *r)
{
  if (!r)
    return false;
  pthread_mutex_lock(&r->mu);
  if (!r->pending)
  {
    pthread_mutex_unlock(&r->mu);
    return true;
  }
  /* done when every row is taken and no worker is still in one: a worker that never woke for this batch finds
     nothing left to take */
  while (r->busy > 0 || atomic_load(&r->next) < r->n)
  {
    pthread_mutex_unlock(&r->mu);
    read_rows(r); /* the caller reads too, rather than only wait */
    pthread_mutex_lock(&r->mu);
    while (r->busy > 0)
      pthread_cond_wait(&r->done, &r->mu);
  }
  r->pending = false;
  pthread_mutex_unlock(&r->mu);
  return !atomic_load(&r->failed);
}

bool rowread(Rowread *r, int fd, const uint64_t *offset, uint32_t n, uint32_t bytes, uint8_t *dst)
{
  return rowread_start(r, fd, offset, n, bytes, dst) && rowread_wait(r);
}
