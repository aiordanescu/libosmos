#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "bpe.h"
#include "pretok.h"

#define BYTE_CPS 324 /* bytes_to_unicode's code points: 0 .. 255 and 256 + the 68 bytes not printable as themselves */

typedef struct MapEntry
{
  const char *key;
  uint32_t len;
  int32_t val;
} MapEntry;

typedef struct Map /* text -> int, open addressing, keys borrowed from the arena */
{
  MapEntry *ent;
  size_t mask;
} Map;

struct Bpe
{
  char *arena;
  Map vocab;           /* every token (for bpe_id / tokenizer_find) */
  Map normal;          /* TYPE_NORMAL tokens alone (for bpe_word / bpe_whole: never emits special tokens) */
  Map merge;           /* "left right" -> rank (unused when rank_bpe is true) */
  int32_t single_byte[256]; /* O(1) normal token id for each single raw byte, or -1 */
  size_t max_normal_len;    /* longest byte-level UTF-8 text of any normal token */
  bool rank_bpe;            /* true when n_merges == 0: rank is normal token id of concatenated pair (Tekken/tiktoken) */
};

static uint16_t byte_cp[256];
static int16_t cp_byte[BYTE_CPS];
static pthread_once_t byte_once = PTHREAD_ONCE_INIT;

static void byte_map(void) /* GPT-2's: the printable bytes themselves, the others 256 + n in byte order */
{
  int n = 0;
  for (int b = 0; b < 256; b++)
  {
    const int own = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    byte_cp[b] = (uint16_t)(own ? b : 256 + n++);
  }
  for (int c = 0; c < BYTE_CPS; c++)
    cp_byte[c] = -1;
  for (int b = 0; b < 256; b++)
    cp_byte[byte_cp[b]] = (int16_t)b;
}

static uint64_t hash(const char *s, size_t n)
{
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++)
    h = (h ^ (unsigned char)s[i]) * 1099511628211ull;
  return h;
}

static bool map_init(Map *m, size_t n)
{
  if (n > SIZE_MAX / 4u - 2u)
    return false;
  size_t cap = 1;
  while (cap < 2 * n + 2)
    cap <<= 1;
  m->mask = cap - 1;
  m->ent = calloc(cap, sizeof *m->ent);
  return m->ent != NULL;
}

static void map_free(Map *m) { free(m->ent); }

static void map_put(Map *m, const char *k, size_t n, int32_t v) /* the first of a text kept (a later duplicate not) */
{
  for (size_t i = hash(k, n) & m->mask;; i = (i + 1) & m->mask)
  {
    if (!m->ent[i].key)
    {
      m->ent[i] = (MapEntry){k, (uint32_t)n, v};
      return;
    }
    if (m->ent[i].len == n && memcmp(m->ent[i].key, k, n) == 0)
      return;
  }
}

static int32_t map_get(const Map *m, const char *k, size_t n)
{
  for (size_t i = hash(k, n) & m->mask; m->ent[i].key; i = (i + 1) & m->mask)
    if (m->ent[i].len == n && memcmp(m->ent[i].key, k, n) == 0)
      return m->ent[i].val;
  return -1;
}

/* lookup "a b" directly without concatenating into a scratch buffer */
static int32_t map_get_pair(const Map *m, const char *a, size_t alen, const char *b, size_t blen)
{
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < alen; i++)
    h = (h ^ (unsigned char)a[i]) * 1099511628211ull;
  h = (h ^ (unsigned char)' ') * 1099511628211ull;
  for (size_t i = 0; i < blen; i++)
    h = (h ^ (unsigned char)b[i]) * 1099511628211ull;
  const size_t n = alen + 1 + blen;
  for (size_t i = h & m->mask; m->ent[i].key; i = (i + 1) & m->mask)
    if (m->ent[i].len == n && m->ent[i].key[alen] == ' ' && memcmp(m->ent[i].key, a, alen) == 0 &&
        memcmp(m->ent[i].key + alen + 1, b, blen) == 0)
      return m->ent[i].val;
  return -1;
}

static size_t put_cp(char *out, uint16_t c) /* a stand-in's UTF-8: one byte below 128, else two (all below 0x800) */
{
  if (c < 0x80)
    return out[0] = (char)c, 1;
  out[0] = (char)(0xC0 | (c >> 6)), out[1] = (char)(0x80 | (c & 0x3F));
  return 2;
}

Bpe *bpe_create(char **tokens, const uint8_t *types, uint8_t normal_type, size_t n_tokens, char **merges,
                size_t n_merges)
{
  pthread_once(&byte_once, byte_map);
  Bpe *b = calloc(1, sizeof *b);
  size_t bytes = 0, n_normal = 0;
  for (size_t i = 0; i < n_tokens; i++)
  {
    bytes += strlen(tokens[i]) + 1;
    if (!types || types[i] == normal_type)
      n_normal++;
  }
  for (size_t i = 0; i < n_merges; i++)
    bytes += strlen(merges[i]) + 1;
  if (!b || !(b->arena = malloc(bytes + 1)) || !map_init(&b->vocab, n_tokens) || !map_init(&b->normal, n_normal) ||
      (n_merges && !map_init(&b->merge, n_merges)))
    return bpe_destroy(b), NULL;
  b->rank_bpe = n_merges == 0;
  char *at = b->arena;
  for (size_t i = 0; i < n_tokens; i++)
  {
    const size_t n = strlen(tokens[i]);
    memcpy(at, tokens[i], n + 1);
    map_put(&b->vocab, at, n, (int32_t)i);
    if (!types || types[i] == normal_type)
    {
      map_put(&b->normal, at, n, (int32_t)i);
      if (n > b->max_normal_len)
        b->max_normal_len = n;
    }
    at += n + 1;
  }
  for (size_t i = 0; i < n_merges; i++)
  {
    const size_t n = strlen(merges[i]);
    memcpy(at, merges[i], n + 1);
    map_put(&b->merge, at, n, (int32_t)i); /* "left right": the rank its place */
    at += n + 1;
  }
  for (int byte = 0; byte < 256; byte++)
  {
    char u[2];
    const size_t ul = put_cp(u, byte_cp[byte]);
    b->single_byte[byte] = map_get(&b->normal, u, ul);
  }
  return b;
}

void bpe_destroy(Bpe *b)
{
  if (!b)
    return;
  map_free(&b->vocab), map_free(&b->normal), map_free(&b->merge);
  free(b->arena);
  free(b);
}

int32_t bpe_id(const Bpe *b, const char *text, size_t len) { return map_get(&b->vocab, text, len); }

/* compact 20-byte merge candidate: lowest rank first, leftmost among equals; stale if either side's size changed */
typedef struct Pair
{
  int32_t rank, left, right;
  uint32_t lsize, rsize;
} Pair;

static bool before(const Pair *a, const Pair *b)
{
  return a->rank != b->rank ? a->rank < b->rank : a->left < b->left;
}

static void heap_push(Pair *h, size_t *n, Pair p)
{
  size_t i = (*n)++;
  for (; i && before(&p, &h[(i - 1) / 2]); i = (i - 1) / 2)
    h[i] = h[(i - 1) / 2];
  h[i] = p;
}

static Pair heap_pop(Pair *h, size_t *n)
{
  const Pair top = h[0], last = h[--*n];
  size_t i = 0;
  for (;;)
  {
    size_t c = 2 * i + 1;
    if (c >= *n)
      break;
    if (c + 1 < *n && before(&h[c + 1], &h[c]))
      c++;
    if (!before(&h[c], &last))
      break;
    h[i] = h[c], i = c;
  }
  if (*n)
    h[i] = last;
  return top;
}

/* the pair (i, j) queued if it is a merge */
static void queue(const Bpe *b, const char *buf, const uint32_t *start, const uint32_t *size, int32_t i, int32_t j,
                  Pair *h, size_t *n)
{
  if (i < 0 || j < 0)
    return;
  int32_t r;
  if (b->rank_bpe)
  {
    const size_t nbytes = (size_t)size[i] + (size_t)size[j];
    r = nbytes <= b->max_normal_len ? map_get(&b->normal, buf + start[i], nbytes) : -1;
  }
  else
    r = map_get_pair(&b->merge, buf + start[i], size[i], buf + start[j], size[j]);
  if (r >= 0)
    heap_push(h, n, (Pair){r, i, j, size[i], size[j]});
}

int32_t bpe_whole(const Bpe *b, const unsigned char *word, size_t len)
{
  if (!len)
    return map_get(&b->normal, "", 0);
  if (len == 1)
    return b->single_byte[word[0]];
  if (len > b->max_normal_len)
    return -1;
  char stack[129];
  char *buf = len <= 64 ? stack : malloc(2 * len + 1);
  if (!buf)
    return -2;
  size_t at = 0;
  for (size_t i = 0; i < len; i++)
    at += put_cp(buf + at, byte_cp[word[i]]);
  const int32_t id = at <= b->max_normal_len ? map_get(&b->normal, buf, at) : -1;
  if (buf != stack)
    free(buf);
  return id;
}

int64_t bpe_word(const Bpe *b, const unsigned char *word, size_t len, int32_t *ids, size_t cap)
{
  if (!len)
    return 0;
  if (len == 1)
  {
    const int32_t id = b->single_byte[word[0]];
    if (id >= 0)
    {
      if (cap)
        ids[0] = id;
      return 1;
    }
    char u[2];
    const size_t ul = put_cp(u, byte_cp[word[0]]);
    size_t n = 0;
    for (size_t k = 0; k < ul; k++)
    {
      const int32_t one = map_get(&b->normal, u + k, 1);
      if (one >= 0)
      {
        if (n < cap)
          ids[n] = one;
        n++;
      }
    }
    return (int64_t)n;
  }
  if (len > (size_t)INT32_MAX / 2)
    return -1;
  enum { SMALL = 64 };
  Pair s_heap[3 * SMALL + 1];
  uint32_t s_start[SMALL], s_size[SMALL];
  int32_t s_next[SMALL], s_prev[SMALL];
  char s_buf[2 * SMALL + 1];
  void *arena = NULL;
  Pair *heap = s_heap;
  uint32_t *start = s_start, *size = s_size;
  int32_t *next = s_next, *prev = s_prev;
  char *buf = s_buf;
  if (len > SMALL)
  {
    const size_t n_heap = 3 * len + 1;
    const size_t per = 3 * sizeof *heap + 2 * sizeof *start + 2 * sizeof *next + 2;
    if (len > (SIZE_MAX - sizeof *heap - 1) / per)
      return -1;
    const size_t b_heap = n_heap * sizeof *heap, b_sz = len * sizeof *start, b_ln = len * sizeof *next;
    arena = malloc(b_heap + 2 * b_sz + 2 * b_ln + (2 * len + 1));
    if (!arena)
      return -1;
    uint8_t *p = arena;
    heap = (Pair *)p, p += b_heap;
    start = (uint32_t *)p, p += b_sz;
    size = (uint32_t *)p, p += b_sz;
    next = (int32_t *)p, p += b_ln;
    prev = (int32_t *)p, p += b_ln;
    buf = (char *)p;
  }
  uint32_t at = 0;
  size_t nh = 0;
  for (size_t i = 0; i < len; i++) /* a symbol a byte: its stand-in's UTF-8, the symbols adjacent in buf */
  {
    start[i] = at, size[i] = (uint32_t)put_cp(buf + at, byte_cp[word[i]]), at += size[i];
    next[i] = i + 1 < len ? (int32_t)(i + 1) : -1, prev[i] = (int32_t)i - 1;
  }
  for (size_t i = 0; i + 1 < len; i++)
    queue(b, buf, start, size, (int32_t)i, (int32_t)(i + 1), heap, &nh);
  /* the lowest-ranked pair merged, the leftmost among equals, until no pair is a merge - llama.cpp's queue: each
     merge's new pairs queued, a stale one skipped */
  while (nh)
  {
    const Pair p = heap_pop(heap, &nh);
    if (size[p.left] != p.lsize || next[p.left] != p.right || size[p.right] != p.rsize)
      continue; /* a side merged since: not this pair any more */
    size[p.left] += size[p.right], next[p.left] = next[p.right];
    if (next[p.right] >= 0)
      prev[next[p.right]] = p.left;
    size[p.right] = 0; /* gone: a pair still queued with it on either side is stale */
    queue(b, buf, start, size, prev[p.left], p.left, heap, &nh);
    queue(b, buf, start, size, p.left, next[p.left], heap, &nh);
  }
  size_t n = 0;
  for (int32_t i = 0; i >= 0; i = next[i])
  {
    const int32_t id = size[i] <= b->max_normal_len ? map_get(&b->normal, buf + start[i], size[i]) : -1;
    if (id >= 0)
    {
      if (n < cap)
        ids[n] = id;
      n++;
      continue;
    }
    for (uint32_t k = 0; k < size[i]; k++) /* llama.cpp's fallback: each byte of the symbol's text alone, if a token */
    {
      const int32_t one = map_get(&b->normal, buf + start[i] + k, 1);
      if (one >= 0)
      {
        if (n < cap)
          ids[n] = one;
        n++;
      }
    }
  }
  free(arena);
  return (int64_t)n;
}

int bpe_decode(const char *text, unsigned char *out, size_t cap)
{
  pthread_once(&byte_once, byte_map);
  size_t n = 0, len = strlen(text);
  for (size_t i = 0; i < len;)
  {
    size_t used;
    const uint32_t c = pretok_utf8((const unsigned char *)text + i, len - i, &used);
    if (c >= BYTE_CPS || cp_byte[c] < 0 || n >= cap)
      return -1;
    out[n++] = (unsigned char)cp_byte[c];
    i += used;
  }
  return (int)n;
}
