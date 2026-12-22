#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "pretok.h"
#include "tokenizer_impl.h"
#include "utf8.h"

/* tokenizer encoding, special-token partitioning, defusing, and shaped encoding (tokenizer.h) */

typedef struct Frag /* a stretch of the text: raw (id < 0) or a special token's */
{
  size_t off, len;
  int32_t id;
} Frag;

typedef struct RawScratch /* reusable buffers across fragments within one encode call */
{
  uint32_t *cp;
  size_t *cuts, *boff;
  unsigned char *word;
  size_t cap, word_cap;
} RawScratch;

static void scratch_free(RawScratch *sc) { free(sc->cp), free(sc->cuts), free(sc->boff), free(sc->word); }

static bool scratch_grow(RawScratch *sc, size_t len)
{
  if (len <= sc->cap)
    return true;
  if (len > SIZE_MAX / sizeof(size_t) - 2)
    return false;
  uint32_t *cp = realloc(sc->cp, (len + 1) * sizeof *cp);
  if (cp)
    sc->cp = cp;
  size_t *cuts = cp ? realloc(sc->cuts, (len + 2) * sizeof *cuts) : NULL;
  if (cuts)
    sc->cuts = cuts;
  size_t *boff = cuts ? realloc(sc->boff, (len + 1) * sizeof *boff) : NULL;
  if (boff)
    sc->boff = boff;
  if (!cp || !cuts || !boff)
    return false;
  sc->cap = len;
  return true;
}

/* O(1) lookup in t->spec_hash for exact text p[0..xl) with precomputed FNV-1a hash h; returns special index k or -1 */
static inline int32_t spec_hash_get(const Tokenizer *t, const char *p, size_t xl, uint64_t h)
{
  for (size_t s = h & t->spec_hash_mask;; s = (s + 1) & t->spec_hash_mask)
  {
    const int32_t k = t->spec_hash[s].k;
    if (k < 0)
      return -1;
    if (t->spec_hash[s].hash == h && t->special_len[k] == xl && memcmp(t->text[t->special[k]], p, xl) == 0)
      return k;
  }
}

/* longest eligible special token matching at p[0..rem) with length >= min_len, or -1 */
static inline int32_t match_longest_at(const Tokenizer *t, const char *p, size_t rem, bool parse_special, size_t min_len)
{
  const unsigned char b = (unsigned char)p[0];
  if (!t->lead_mask[b] || t->lead_max[b] < min_len)
    return -1;
  const uint32_t lo = t->spec_off[b], hi = t->spec_off[b + 1];
  if (parse_special && t->spec_hash && (hi - lo) >= TOK_HASH_BUCKET_MIN && t->lead_max[b] <= 64)
  {
    const size_t lim = rem < t->lead_max[b] ? rem : t->lead_max[b];
    const uint64_t mask = t->lead_len_mask[b];
    uint64_t h = 1469598103934665603ull;
    int32_t best = -1;
    for (size_t L = 1; L <= lim; L++)
    {
      h = (h ^ (unsigned char)p[L - 1]) * 1099511628211ull;
      if (L >= min_len && (mask & (1ull << (L - 1))))
      {
        const int32_t k = spec_hash_get(t, p, L, h);
        if (k >= 0)
          best = k; /* strictly increasing L -> overwrites with longest match */
      }
    }
    return best;
  }
  for (uint32_t j = lo; j < hi; j++)
  {
    const int32_t k = t->spec_by_lead[j];
    const size_t xl = t->special_len[k];
    if (xl < min_len)
      break; /* spec_by_lead is sorted longest-first within each lead bucket */
    const int32_t id = t->special[k];
    if (!parse_special && t->type[id] != TOK_TYPE_USER)
      continue;
    const char *x = t->text[id];
    if (xl <= rem && (xl < 2 || p[1] == x[1]) && memcmp(p, x, xl) == 0)
      return k;
  }
  return -1;
}

typedef struct Hit
{
  size_t off;
  int32_t k;
} Hit;

static bool hit_push(Hit **buf, size_t *n, size_t *cap, Hit v)
{
  if (*n == *cap)
  {
    const size_t nc = *cap ? *cap * 2 : 32;
    if (nc > SIZE_MAX / sizeof *buf)
      return false;
    Hit *g = realloc(*buf, nc * sizeof *g);
    if (!g)
      return false;
    *buf = g, *cap = nc;
  }
  (*buf)[(*n)++] = v;
  return true;
}

/* collect every eligible special-token match starting at s + off */
static bool collect_at(const Tokenizer *t, const char *s, size_t off, size_t rem, bool parse_special, Hit **hits,
                       size_t *nh, size_t *cap, int32_t *first_k, bool *multi_k)
{
  const char *p = s + off;
  const unsigned char b = (unsigned char)p[0];
  const uint32_t lo = t->spec_off[b], hi = t->spec_off[b + 1];
  if (parse_special && t->spec_hash && (hi - lo) >= TOK_HASH_BUCKET_MIN && t->lead_max[b] <= 64)
  {
    const size_t lim = rem < t->lead_max[b] ? rem : t->lead_max[b];
    const uint64_t mask = t->lead_len_mask[b];
    uint64_t h = 1469598103934665603ull;
    for (size_t L = 1; L <= lim; L++)
    {
      h = (h ^ (unsigned char)p[L - 1]) * 1099511628211ull;
      if (mask & (1ull << (L - 1)))
      {
        const int32_t k = spec_hash_get(t, p, L, h);
        if (k >= 0)
        {
          if (*first_k < 0)
            *first_k = k;
          else if (*first_k != k)
            *multi_k = true;
          if (!hit_push(hits, nh, cap, (Hit){off, k}))
            return false;
        }
      }
    }
    return true;
  }
  for (uint32_t j = lo; j < hi; j++)
  {
    const int32_t k = t->spec_by_lead[j];
    const int32_t id = t->special[k];
    if (!parse_special && t->type[id] != TOK_TYPE_USER)
      continue;
    const size_t xl = t->special_len[k];
    const char *x = t->text[id];
    if (xl <= rem && (xl < 2 || p[1] == x[1]) && memcmp(p, x, xl) == 0)
    {
      if (*first_k < 0)
        *first_k = k;
      else if (*first_k != k)
        *multi_k = true;
      if (!hit_push(hits, nh, cap, (Hit){off, k}))
        return false;
    }
  }
  return true;
}

static bool bits_free(const uint64_t *b, size_t off, size_t len)
{
  const size_t w0 = off >> 6, w1 = (off + len - 1) >> 6;
  const uint64_t m0 = ~0ull << (off & 63u);
  const uint64_t m1 = ~0ull >> (63u - ((off + len - 1) & 63u));
  if (w0 == w1)
    return (b[w0] & (m0 & m1)) == 0;
  if ((b[w0] & m0) || (b[w1] & m1))
    return false;
  for (size_t w = w0 + 1; w < w1; w++)
    if (b[w])
      return false;
  return true;
}

static void bits_set(uint64_t *b, size_t off, size_t len)
{
  const size_t w0 = off >> 6, w1 = (off + len - 1) >> 6;
  const uint64_t m0 = ~0ull << (off & 63u);
  const uint64_t m1 = ~0ull >> (63u - ((off + len - 1) & 63u));
  if (w0 == w1)
  {
    b[w0] |= (m0 & m1);
    return;
  }
  b[w0] |= m0;
  for (size_t w = w0 + 1; w < w1; w++)
    b[w] = ~0ull;
  b[w1] |= m1;
}

static int cmp_frag_off(const void *a, const void *b)
{
  const Frag *x = a, *y = b;
  return (x->off > y->off) - (x->off < y->off);
}

/* the text's fragments: each eligible special token, the longest first (ties: lower id), cut left-to-right in one
   O(N) lead-byte scan + O(M + n_special) counting sort + bitset claim */
static Frag *partition(const Tokenizer *t, const char *s, size_t len, bool parse_special, size_t *n_out)
{
  Hit *hits = NULL;
  size_t nh = 0, hcap = 0;
  int32_t first_k = -1;
  bool multi_k = false;
  if (t->n_special && len)
  {
    if (t->has_single_lead)
    {
      const char *end = s + len;
      for (const char *p = memchr(s, t->single_lead, len); p; p = memchr(p + 1, t->single_lead, (size_t)(end - (p + 1))))
        if (!collect_at(t, s, (size_t)(p - s), (size_t)(end - p), parse_special, &hits, &nh, &hcap, &first_k, &multi_k))
          return free(hits), NULL;
    }
    else
      for (size_t i = 0; i < len; i++)
        if (t->lead_mask[(unsigned char)s[i]] &&
            !collect_at(t, s, i, len - i, parse_special, &hits, &nh, &hcap, &first_k, &multi_k))
          return free(hits), NULL;
  }
  if (!nh)
  {
    free(hits);
    Frag *one = malloc(sizeof *one);
    if (!one)
      return NULL;
    one[0] = (Frag){0, len, -1}, *n_out = 1;
    return one;
  }
  Frag *chosen = NULL;
  size_t nc = 0;
  if (!multi_k)
  {
    const size_t xl = t->special_len[first_k];
    const int32_t id = t->special[first_k];
    chosen = malloc(nh * sizeof *chosen);
    if (!chosen)
      return free(hits), NULL;
    size_t pos = 0;
    for (size_t h = 0; h < nh; h++)
      if (hits[h].off >= pos)
        chosen[nc++] = (Frag){hits[h].off, xl, id}, pos = hits[h].off + xl;
    free(hits);
  }
  else
  {
    size_t stk_cnt[TOK_STACK_SPECIAL];
    size_t *cnt = (size_t)t->n_special <= TOK_STACK_SPECIAL ? stk_cnt : calloc((size_t)t->n_special, sizeof *cnt);
    if (!cnt)
      return free(hits), NULL;
    if (cnt == stk_cnt)
      memset(stk_cnt, 0, (size_t)t->n_special * sizeof *stk_cnt);
    for (size_t h = 0; h < nh; h++)
      cnt[hits[h].k]++;
    size_t sum = 0;
    for (int32_t k = 0; k < t->n_special; k++)
    {
      const size_t c = cnt[k];
      cnt[k] = sum, sum += c;
    }
    Hit *sorted = malloc(nh * sizeof *sorted);
    uint64_t stk_bits[128];
    const size_t nwords = (len + 63u) / 64u;
    uint64_t *claimed = nwords <= 128 ? stk_bits : calloc(nwords, sizeof *claimed);
    chosen = malloc(nh * sizeof *chosen);
    if (!sorted || !claimed || !chosen)
    {
      free(hits), free(sorted), free(chosen);
      if (cnt != stk_cnt)
        free(cnt);
      if (claimed && claimed != stk_bits)
        free(claimed);
      return NULL;
    }
    if (claimed == stk_bits)
      memset(stk_bits, 0, nwords * sizeof *stk_bits);
    for (size_t h = 0; h < nh; h++)
      sorted[cnt[hits[h].k]++] = hits[h];
    free(hits);
    if (cnt != stk_cnt)
      free(cnt);
    for (size_t h = 0; h < nh; h++)
    {
      const int32_t k = sorted[h].k;
      const size_t off = sorted[h].off, xl = t->special_len[k];
      if (bits_free(claimed, off, xl))
        bits_set(claimed, off, xl), chosen[nc++] = (Frag){off, xl, t->special[k]};
    }
    free(sorted);
    if (claimed != stk_bits)
      free(claimed);
    if (nc > 1)
      qsort(chosen, nc, sizeof *chosen, cmp_frag_off);
  }
  Frag *out = malloc((2 * nc + 1) * sizeof *out);
  if (!out)
    return free(chosen), NULL;
  size_t out_n = 0, pos = 0;
  for (size_t i = 0; i < nc; i++)
  {
    if (chosen[i].off > pos)
      out[out_n++] = (Frag){pos, chosen[i].off - pos, -1};
    out[out_n++] = chosen[i];
    pos = chosen[i].off + chosen[i].len;
  }
  if (pos < len)
    out[out_n++] = (Frag){pos, len - pos, -1};
  free(chosen);
  *n_out = out_n;
  return out;
}

/* a raw fragment's ids: code points (an invalid byte U+FFFD), its pre-tokens, each merged; -1 on OOM */
static int64_t raw(const Tokenizer *t, RawScratch *sc, const unsigned char *s, size_t len, int32_t *ids, size_t cap)
{
  if (!len)
    return 0;
  if (!scratch_grow(sc, len))
    return -1;
  uint32_t *cp = sc->cp;
  size_t *cuts = sc->cuts, *boff = sc->boff;
  size_t m = 0, n = 0;
  cp[0] = 0;
  bool all_valid = true;
  for (size_t i = 0, used; i < len; i += used)
  {
    boff[m] = i;
    const uint32_t c = pretok_utf8(s + i, len - i, &used);
    cp[m++] = c;
    if (c == 0xFFFD && used == 1)
      all_valid = false;
  }
  boff[m] = len;
  const int64_t k = t->split(cp, m, cuts);
  if (k < 0)
    return -1;
  if (!all_valid)
  {
    size_t max_piece = 0;
    for (size_t p = 0; p < (size_t)k; p++)
    {
      const size_t pl = cuts[p + 1] - cuts[p];
      if (pl > max_piece)
        max_piece = pl;
    }
    if (max_piece > (SIZE_MAX - 4) / 4)
      return -1;
    const size_t need = 4 * max_piece + 4;
    if (need > sc->word_cap)
    {
      unsigned char *w = realloc(sc->word, need);
      if (!w)
        return -1;
      sc->word = w, sc->word_cap = need;
    }
  }
  for (size_t p = 0; p < (size_t)k; p++)
  {
    const unsigned char *wp;
    size_t w;
    if (all_valid)
    {
      wp = s + boff[cuts[p]];
      w = boff[cuts[p + 1]] - boff[cuts[p]];
    }
    else
    {
      w = 0;
      for (size_t i = cuts[p]; i < cuts[p + 1]; i++)
        w += utf8_encode((char *)sc->word + w, cp[i]);
      wp = sc->word;
    }
    const int32_t whole = t->ignore_merges ? bpe_whole(t->bpe, wp, w) : -1;
    if (whole < -1)
      return -1;
    if (whole >= 0)
    {
      if (n < cap)
        ids[n] = whole;
      n++;
    }
    else
    {
      const int64_t added = bpe_word(t->bpe, wp, w, ids ? ids + (n < cap ? n : cap) : NULL, n < cap ? cap - n : 0);
      if (added < 0)
        return -1;
      n += (size_t)added;
    }
  }
  return (int64_t)n;
}

int64_t tokenizer_encode_mark(const Tokenizer *t, const char *text, const char *shape, size_t len, bool parse_special,
                              int32_t *ids, size_t cap, size_t max_byte, size_t *sync_tok, size_t *sync_byte)
{
  if (sync_tok)
    *sync_tok = 0;
  if (sync_byte)
    *sync_byte = 0;
  if (!t || (len && !text) || (shape && len && !shape) || (cap && !ids))
    return -1;
  if (shape)
  {
    for (size_t i = 0; i < len; i++) /* the shape is the text defused: a byte apart by one bit at most */
      if (((unsigned char)text[i] ^ (unsigned char)shape[i]) > 1)
        return -1;
    parse_special = true;
  }
  size_t nf = 0, n = 0;
  Frag *f = len ? partition(t, shape ? shape : text, len, parse_special, &nf) : NULL;
  if (len && !f)
    return -1;
  RawScratch sc = {0};
  for (size_t i = 0; i < nf; i++)
  {
    if (f[i].id >= 0)
    {
      if (shape && memcmp(text + f[i].off, shape + f[i].off, f[i].len)) /* a special token the text doesn't have */
        return scratch_free(&sc), free(f), -1;
      if (n < cap)
        ids[n] = f[i].id;
      n++;
      if (sync_tok && sync_byte && f[i].off + f[i].len <= max_byte && tokenizer_special(t, f[i].id))
        *sync_tok = n, *sync_byte = f[i].off + f[i].len;
    }
    else
    {
      const int64_t added = raw(t, &sc, (const unsigned char *)text + f[i].off, f[i].len,
                                ids ? ids + (n < cap ? n : cap) : NULL, n < cap ? cap - n : 0);
      if (added < 0)
        return scratch_free(&sc), free(f), -1;
      n += (size_t)added;
    }
  }
  scratch_free(&sc), free(f);
  return (int64_t)n;
}

int64_t tokenizer_encode(const Tokenizer *t, const char *text, size_t len, bool parse_special, int32_t *ids,
                         size_t cap)
{
  return tokenizer_encode_mark(t, text, NULL, len, parse_special, ids, cap, 0, NULL, NULL);
}

bool tokenizer_has_special(const Tokenizer *t, const char *s, size_t len)
{
  if (!t || !s || !len || !t->n_special)
    return false;
  if (t->has_single_lead)
  {
    const char *end = s + len;
    for (const char *p = memchr(s, t->single_lead, len); p; p = memchr(p + 1, t->single_lead, (size_t)(end - (p + 1))))
      if (match_longest_at(t, p, (size_t)(end - p), true, 1) >= 0)
        return true;
    return false;
  }
  for (size_t i = 0; i < len; i++)
    if (match_longest_at(t, s + i, len - i, true, 1) >= 0)
      return true;
  return false;
}

/* true iff any special token starts at j <= p and spans byte p (i.e. j + xl > p).
   uses last_lead (largest visited index < i with lead_max >= 2) to skip empty back-windows in O(1) */
static bool overlaps_special(const Tokenizer *t, const char *s, size_t len, size_t p, size_t i, size_t last_lead)
{
  const size_t back = p + 1 > t->max_special_len ? p + 1 - t->max_special_len : 0;
  if (i > back && last_lead != SIZE_MAX && last_lead >= back)
  {
    const size_t hi = last_lead < i ? last_lead : i - 1;
    for (size_t j = back; j <= hi; j++)
      if (match_longest_at(t, s + j, len - j, true, p - j + 1) >= 0)
        return true;
  }
  const size_t lo = i > back ? i : back;
  for (size_t j = lo; j <= p; j++)
    if (match_longest_at(t, s + j, len - j, true, p - j + 1) >= 0)
      return true;
  return false;
}

/* single-pass O(N) defusal using lead_mask/spec_by_lead/spec_hash: flips canonical first-char byte (or an alternate
   byte in the match if canonical causes a cascade into another special token), never flipping a byte back into an
   oscillating original special token so tokenizer_encode_shaped always fails closed when no bit-flip can clear a pair */
size_t tokenizer_defuse(const Tokenizer *t, char *s, size_t len)
{
  if (!t || !s || !len || !t->n_special)
    return 0;
  size_t changed = 0, last_lead = SIZE_MAX;
  for (size_t i = 0; i < len;)
  {
    if (t->has_single_lead)
    {
      const char *p = memchr(s + i, t->single_lead, len - i);
      if (!p)
        break;
      i = (size_t)(p - s);
    }
    const int32_t k = match_longest_at(t, s + i, len - i, true, 1);
    if (k < 0)
    {
      if (t->lead_max[(unsigned char)s[i]] >= 2)
        last_lead = i;
      i++;
      continue;
    }
    const size_t xl = t->special_len[k];
    const unsigned char lead = (unsigned char)s[i];
    const size_t w = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1; /* first UTF-8 character */
    const size_t c0 = w <= xl ? w - 1 : 0;
    s[i + c0] ^= 1;
    size_t picked = c0;
    bool clean = !overlaps_special(t, s, len, i + c0, i, last_lead);
    if (!clean)
    {
      s[i + c0] ^= 1;
      for (size_t c = 0; c < xl; c++)
      {
        if (c == c0)
          continue;
        s[i + c] ^= 1;
        if (!overlaps_special(t, s, len, i + c, i, last_lead))
        {
          picked = c, clean = true;
          break;
        }
        s[i + c] ^= 1;
      }
      if (!clean) /* every single-byte flip collides (e.g. 1-byte "<" <-> "="): keep canonical flip so shape != text */
        s[i + c0] ^= 1;
    }
    changed++;
    if (picked > 0 && clean)
    {
      /* a strictly shorter prefix special token (len <= picked) may still start at i; re-check i without advancing */
      const int32_t shorter = match_longest_at(t, s + i, len - i, true, 1);
      if (shorter >= 0 && t->special_len[shorter] < xl)
        continue;
    }
    if (t->lead_max[(unsigned char)s[i]] >= 2)
      last_lead = i;
    i++;
  }
  return changed;
}

int64_t tokenizer_encode_shaped(const Tokenizer *t, const char *text, const char *shape, size_t len, int32_t *ids,
                                size_t cap)
{
  if (len && !shape)
    return -1;
  return tokenizer_encode_mark(t, text, shape, len, true, ids, cap, 0, NULL, NULL);
}
