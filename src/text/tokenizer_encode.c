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

/* match special tokens starting with lead byte at p[0..rem); if present != NULL mark all eligible matches,
   otherwise return true on the first eligible match */
static inline bool match_lead(const Tokenizer *t, const char *p, size_t rem, uint32_t lo, uint32_t hi,
                              bool parse_special, uint8_t *present)
{
  bool hit = false;
  for (uint32_t j = lo; j < hi; j++)
  {
    const int32_t k = t->spec_by_lead[j];
    if (present && present[k])
      continue;
    const int32_t id = t->special[k];
    if (!parse_special && t->type[id] != TOK_TYPE_USER)
      continue;
    const size_t xl = t->special_len[k];
    const char *x = t->text[id];
    if (xl <= rem && (xl < 2 || p[1] == x[1]) && memcmp(p, x, xl) == 0)
    {
      if (!present)
        return true;
      present[k] = 1, hit = true;
    }
  }
  return hit;
}

/* single lead-byte scan over s[0..len): marks present[] when non-NULL, else returns whether any special token appears */
static bool scan_specials(const Tokenizer *t, const char *s, size_t len, bool parse_special, uint8_t *present)
{
  if (!t->n_special || !len)
    return false;
  bool hit = false;
  if (t->has_single_lead)
  {
    const uint32_t lo = t->spec_off[t->single_lead], hi = t->spec_off[t->single_lead + 1];
    const char *end = s + len;
    for (const char *p = memchr(s, t->single_lead, len); p; p = memchr(p + 1, t->single_lead, (size_t)(end - (p + 1))))
      if (match_lead(t, p, (size_t)(end - p), lo, hi, parse_special, present))
      {
        if (!present)
          return true;
        hit = true;
      }
    return hit;
  }
  for (size_t i = 0; i < len; i++)
  {
    const unsigned char b = (unsigned char)s[i];
    if (!t->lead_mask[b])
      continue;
    if (match_lead(t, s + i, len - i, t->spec_off[b], t->spec_off[b + 1], parse_special, present))
    {
      if (!present)
        return true;
      hit = true;
    }
  }
  return hit;
}

static bool frag_push(Frag **buf, size_t *n, size_t *cap, Frag v)
{
  if (*n == *cap)
  {
    const size_t nc = *cap ? *cap * 2 : 16;
    Frag *g = realloc(*buf, nc * sizeof *g);
    if (!g)
      return false;
    *buf = g, *cap = nc;
  }
  (*buf)[(*n)++] = v;
  return true;
}

/* the text's fragments: each eligible special token, the longest first, cut out of the raw ones left to right */
static Frag *partition(const Tokenizer *t, const char *s, size_t len, bool parse_special, size_t *n_out)
{
  size_t n = 1, cap = 16, ncap = 0;
  Frag *cur = malloc(cap * sizeof *cur), *nxt = NULL;
  if (!cur)
    return NULL;
  cur[0] = (Frag){0, len, -1};
  uint8_t stk[1024];
  uint8_t *present = (size_t)t->n_special <= sizeof stk ? stk : calloc((size_t)t->n_special, 1);
  if (!present)
    return free(cur), NULL;
  if (present == stk && t->n_special)
    memset(stk, 0, (size_t)t->n_special);
  if (scan_specials(t, s, len, parse_special, present))
  {
    for (int32_t k = 0; k < t->n_special; k++)
    {
      if (!present[k])
        continue;
      const int32_t id = t->special[k];
      const char *x = t->text[id];
      const size_t xl = t->special_len[k];
      size_t out_n = 0;
      for (size_t i = 0; i < n; i++)
      {
        if (cur[i].id >= 0 || cur[i].len < xl)
        {
          if (!frag_push(&nxt, &out_n, &ncap, cur[i]))
            goto oom;
          continue;
        }
        size_t off = cur[i].off, rem = cur[i].len;
        while (rem >= xl)
        {
          const char *hit = memmem(s + off, rem, x, xl);
          if (!hit)
            break;
          const size_t at = (size_t)(hit - s), left = at - off;
          if (left && !frag_push(&nxt, &out_n, &ncap, (Frag){off, left, -1}))
            goto oom;
          if (!frag_push(&nxt, &out_n, &ncap, (Frag){at, xl, id}))
            goto oom;
          rem -= left + xl;
          off = at + xl;
        }
        if (rem && !frag_push(&nxt, &out_n, &ncap, (Frag){off, rem, -1}))
          goto oom;
      }
      Frag *sw = cur;
      cur = nxt, nxt = sw;
      const size_t sc = cap;
      cap = ncap, ncap = sc;
      n = out_n;
    }
  }
  free(nxt);
  if (present != stk)
    free(present);
  *n_out = n;
  return cur;
oom:
  free(nxt), free(cur);
  if (present != stk)
    free(present);
  return NULL;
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
    if (whole >= 0)
    {
      if (n < cap)
        ids[n] = whole;
      n++;
    }
    else
    {
      const int64_t added = bpe_word(t->bpe, wp, w, ids + (n < cap ? n : cap), n < cap ? cap - n : 0);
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
      const int64_t added =
          raw(t, &sc, (const unsigned char *)text + f[i].off, f[i].len, ids + (n < cap ? n : cap), n < cap ? cap - n : 0);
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
  return t && s && scan_specials(t, s, len, true, NULL);
}

size_t tokenizer_defuse(const Tokenizer *t, char *s, size_t len)
{
  if (!t || !s || !len || !t->n_special)
    return 0;
  uint8_t stk[1024];
  uint8_t *present = (size_t)t->n_special <= sizeof stk ? stk : calloc((size_t)t->n_special, 1);
  if (!present && !scan_specials(t, s, len, true, NULL))
    return 0;
  size_t changed = 0;
  for (int pass = 0; pass < 4; pass++)
  {
    if (present)
    {
      memset(present, 0, (size_t)t->n_special);
      if (!scan_specials(t, s, len, true, present))
        break;
    }
    else if (pass && !scan_specials(t, s, len, true, NULL))
      break;
    const size_t before = changed;
    for (int32_t k = 0; k < t->n_special; k++)
    {
      if (present && !present[k])
        continue;
      const char *x = t->text[t->special[k]];
      const size_t xl = t->special_len[k];
      for (char *at = xl ? memmem(s, len, x, xl) : NULL; at; at = memmem(at, len - (size_t)(at - s), x, xl))
      {
        const unsigned char lead = (unsigned char)at[0];
        const size_t w = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1; /* its first character */
        at[w <= xl ? w - 1 : 0] ^= 1;
        changed++;
      }
    }
    if (changed == before)
      break;
  }
  if (present && present != stk)
    free(present);
  return changed;
}

int64_t tokenizer_encode_shaped(const Tokenizer *t, const char *text, const char *shape, size_t len, int32_t *ids,
                                size_t cap)
{
  if (len && !shape)
    return -1;
  return tokenizer_encode_mark(t, text, shape, len, true, ids, cap, 0, NULL, NULL);
}
