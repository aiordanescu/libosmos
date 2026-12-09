#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bpe.h"
#include "osmos/text/tokenizer.h"
#include "pretok.h"
#include "osmos/err.h"

/* llama.cpp's token types (tokenizer.ggml.token_type) */
enum { TYPE_NORMAL = 1, TYPE_UNKNOWN = 2, TYPE_CONTROL = 3, TYPE_USER = 4 };

struct Tokenizer
{
  Bpe *bpe;
  int32_t n;
  uint8_t *type;
  char **text;     /* each token's text (its own copies) */
  int32_t *special; /* the special tokens, the longest text first (ties: the lower id) */
  size_t *special_len; /* cached strlen(text[special[k]]) */
  int32_t n_special;
  uint32_t spec_off[257]; /* CSR offsets into spec_by_lead by first byte (longest-first within each bucket) */
  int32_t *spec_by_lead;  /* indices k into t->special[] grouped by (unsigned char)text[special[k]][0] */
  uint8_t lead_mask[256]; /* 1 iff at least one non-empty special token begins with byte b */
  bool has_single_lead;   /* true iff all non-empty special tokens share single_lead (fast memchr path) */
  unsigned char single_lead;
  size_t (*split)(const uint32_t *cp, size_t n, size_t *cuts); /* the pre-tokenizer's (pretok.h) */
  bool ignore_merges; /* a pre-token the vocabulary holds whole taken so (lfm2: its tokenizer.json's ignore_merges) */
};

static int longest_first(const void *a, const void *b, void *arg)
{
  const Tokenizer *t = arg;
  const int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
  const size_t lx = strlen(t->text[x]), ly = strlen(t->text[y]);
  return lx != ly ? (lx < ly ? 1 : -1) : (x > y) - (x < y);
}

static bool fail(char *err, const char *why)
{
  osmos_fail(err, "tokenizer: %s", why);
  return false;
}

static const GgufKv *list(const Gguf *g, const char *key, GgufValueType item)
{
  const GgufKv *kv = gguf_kv(g, key);
  return kv && kv->type == GGUF_ARRAY && kv->item == item && kv->n ? kv : NULL;
}

Tokenizer *tokenizer_create(const Gguf *g, char err[OSMOS_ERR])
{
  const GgufKv *model = g ? gguf_kv(g, "tokenizer.ggml.model") : NULL;
  const GgufKv *pre = g ? gguf_kv(g, "tokenizer.ggml.pre") : NULL;
  const GgufKv *tok = g ? list(g, "tokenizer.ggml.tokens", GGUF_STRING) : NULL;
  const GgufKv *typ = g ? gguf_kv(g, "tokenizer.ggml.token_type") : NULL;
  const GgufKv *mer = g ? list(g, "tokenizer.ggml.merges", GGUF_STRING) : NULL;
  if (!model || model->type != GGUF_STRING || strcmp(model->v.s, "gpt2"))
    return fail(err, "not a byte-level BPE (tokenizer.ggml.model gpt2)"), NULL;
  const bool qwen = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "qwen35");
  const bool qwen4 = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "qwen4");
  /* inkling (unsloth's Inkling-2-Small), inkling2 (upstream's, unsloth's Mini): one tokenizer.json, one split */
  const bool o200k = pre && pre->type == GGUF_STRING && (!strcmp(pre->v.s, "inkling") || !strcmp(pre->v.s, "inkling2"));
  const bool llama3 = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "lfm2"); /* llama.cpp's LLAMA3 split */
  /* minicpm5 (MiniCPM5's tokenizer.json): digits split 1-3, then the cl100k expression over each piece apart */
  const bool minicpm5 = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "minicpm5");
  /* hy_v4 (Hy4-flash's tokenizer.json): DeepSeek-V3's three expressions, the same in turn - its own vocabulary */
  if (!pre || pre->type != GGUF_STRING ||
      (strcmp(pre->v.s, "deepseek-v3") && strcmp(pre->v.s, "joyai-llm") && strcmp(pre->v.s, "hy_v4") && !qwen &&
       !qwen4 && !o200k && !llama3 && !minicpm5))
    return fail(err, "a pre-tokenizer this build does not split by (deepseek-v3, joyai-llm, hy_v4, qwen35, qwen4, inkling, inkling2, lfm2, "
                     "minicpm5)"),
           NULL;
  if (!tok || !mer || !typ || typ->type != GGUF_ARRAY || typ->n != tok->n || tok->n > INT32_MAX)
    return fail(err, "no tokens, token types or merges, or of unequal lengths"), NULL;
  Tokenizer *t = calloc(1, sizeof *t);
  bool ok = t != NULL;
  if (ok)
  {
    t->split = (qwen || qwen4) ? pretok_split_qwen35 : o200k ? pretok_split_o200k : llama3 ? pretok_split_llama3 : minicpm5 ? pretok_split_minicpm5 : pretok_split;
    t->ignore_merges = llama3 || qwen4; /* lfm2's & qwen4's: a pre-token the vocabulary holds whole taken so */
    t->n = (int32_t)tok->n;
    ok = (t->type = calloc(tok->n, 1)) && (t->text = calloc(tok->n, sizeof *t->text)) &&
         (t->special = malloc(tok->n * sizeof *t->special));
  }
  char **texts = ok ? (char **)tok->v.items : NULL;
  for (int32_t i = 0; ok && i < t->n; i++)
  {
    int64_t ty;
    unsigned char piece[TOKENIZER_PIECE_MAX];
    ok = gguf_int(typ, (size_t)i, &ty) && (t->text[i] = strdup(texts[i])) &&
         strlen(texts[i]) < TOKENIZER_PIECE_MAX;
    t->type[i] = ok ? (uint8_t)ty : 0;
    if (ok && (ty == TYPE_CONTROL || ty == TYPE_USER || ty == TYPE_UNKNOWN))
      t->special[t->n_special++] = i;
    else if (ok && ty == TYPE_NORMAL)
      ok = bpe_decode(texts[i], piece, sizeof piece) >= 0; /* every normal token decodes to bytes */
  }
  if (!ok)
    fail(err, "a token type, text or byte it does not read");
  else if (!(t->bpe = bpe_create(texts, tok->n, (char **)mer->v.items, mer->n)))
    ok = fail(err, "out of memory");
  if (ok)
  {
    qsort_r(t->special, (size_t)t->n_special, sizeof *t->special, longest_first, t);
    t->special_len = t->n_special ? calloc((size_t)t->n_special, sizeof *t->special_len) : NULL;
    t->spec_by_lead = t->n_special ? malloc((size_t)t->n_special * sizeof *t->spec_by_lead) : NULL;
    if (t->n_special && (!t->special_len || !t->spec_by_lead))
      ok = fail(err, "out of memory");
    else
    {
      uint32_t counts[256] = {0};
      int n_leads = 0;
      unsigned char only_lead = 0;
      for (int32_t k = 0; k < t->n_special; k++)
      {
        const char *x = t->text[t->special[k]];
        const size_t xl = strlen(x);
        t->special_len[k] = xl;
        if (!xl)
          continue;
        const unsigned char lead = (unsigned char)x[0];
        if (!t->lead_mask[lead])
          t->lead_mask[lead] = 1, only_lead = lead, n_leads++;
        counts[lead]++;
      }
      t->has_single_lead = n_leads == 1;
      t->single_lead = only_lead;
      uint32_t cur[256];
      uint32_t sum = 0;
      for (int b = 0; b < 256; b++)
        t->spec_off[b] = cur[b] = sum, sum += counts[b];
      t->spec_off[256] = sum;
      for (int32_t k = 0; k < t->n_special; k++)
      {
        if (!t->special_len[k])
          continue;
        const unsigned char lead = (unsigned char)t->text[t->special[k]][0];
        t->spec_by_lead[cur[lead]++] = k;
      }
    }
  }
  if (!ok)
  {
    tokenizer_destroy(t);
    return NULL;
  }
  return t;
}

void tokenizer_destroy(Tokenizer *t)
{
  if (!t)
    return;
  for (int32_t i = 0; t->text && i < t->n; i++)
    free(t->text[i]);
  free(t->text), free(t->type), free(t->special), free(t->special_len), free(t->spec_by_lead);
  bpe_destroy(t->bpe);
  free(t);
}

typedef struct Frag /* a stretch of the text: raw (id < 0) or a special token's */
{
  size_t off, len;
  int32_t id;
} Frag;

/* mark every special token k that appears anywhere in s[0..len) via a single lead-byte scan */
static void scan_present_specials(const Tokenizer *t, const char *s, size_t len, bool parse_special, uint8_t *present)
{
  if (!t->n_special || !len)
    return;
  if (t->has_single_lead)
  {
    const uint32_t lo = t->spec_off[t->single_lead], hi = t->spec_off[t->single_lead + 1];
    const char *end = s + len;
    for (const char *p = memchr(s, t->single_lead, len); p; p = memchr(p + 1, t->single_lead, (size_t)(end - (p + 1))))
    {
      const size_t rem = (size_t)(end - p);
      for (uint32_t j = lo; j < hi; j++)
      {
        const int32_t k = t->spec_by_lead[j];
        if (present[k])
          continue;
        const int32_t id = t->special[k];
        if (!parse_special && t->type[id] != TYPE_USER)
          continue;
        const size_t xl = t->special_len[k];
        const char *x = t->text[id];
        if (xl <= rem && (xl < 2 || p[1] == x[1]) && memcmp(p, x, xl) == 0)
          present[k] = 1;
      }
    }
    return;
  }
  for (size_t i = 0; i < len; i++)
  {
    const unsigned char b = (unsigned char)s[i];
    if (!t->lead_mask[b])
      continue;
    const size_t rem = len - i;
    const char *p = s + i;
    for (uint32_t j = t->spec_off[b], hi = t->spec_off[b + 1]; j < hi; j++)
    {
      const int32_t k = t->spec_by_lead[j];
      if (present[k])
        continue;
      const int32_t id = t->special[k];
      if (!parse_special && t->type[id] != TYPE_USER)
        continue;
      const size_t xl = t->special_len[k];
      const char *x = t->text[id];
      if (xl <= rem && (xl < 2 || p[1] == x[1]) && memcmp(p, x, xl) == 0)
        present[k] = 1;
    }
  }
}

/* the text's fragments: each eligible special token, the longest first, cut out of the raw ones left to right */
static Frag *partition(const Tokenizer *t, const char *s, size_t len, bool parse_special, size_t *n_out)
{
  size_t n = 1, cap = 16;
  Frag *f = malloc(cap * sizeof *f);
  if (!f)
    return NULL;
  f[0] = (Frag){0, len, -1};
  uint8_t stk[1024];
  uint8_t *present = (size_t)t->n_special <= sizeof stk ? stk : calloc((size_t)t->n_special, 1);
  if (!present)
    return free(f), NULL;
  if (present == stk && t->n_special)
    memset(stk, 0, (size_t)t->n_special);
  scan_present_specials(t, s, len, parse_special, present);
  for (int32_t k = 0; k < t->n_special; k++)
  {
    if (!present[k])
      continue;
    const int32_t id = t->special[k];
    const char *x = t->text[id];
    const size_t xl = t->special_len[k];
    for (size_t i = 0; i < n; i++)
    {
      if (f[i].id >= 0 || f[i].len < xl)
        continue;
      const char *hit = memmem(s + f[i].off, f[i].len, x, xl);
      if (!hit)
        continue;
      if (n + 2 > cap)
      {
        Frag *g = realloc(f, (cap *= 2) * sizeof *f);
        if (!g)
          return (present != stk ? free(present) : (void)0), free(f), NULL;
        f = g;
      }
      const size_t at = (size_t)(hit - s), end = f[i].off + f[i].len;
      const size_t left = at - f[i].off, right = end - (at + xl);
      Frag mid = {at, xl, id}, rest = {at + xl, right, -1};
      memmove(f + i + 1 + (left > 0) + (right > 0), f + i + 1, (n - i - 1) * sizeof *f);
      size_t w = i;
      if (left)
        f[w++] = (Frag){f[i].off, left, -1};
      f[w++] = mid;
      if (right)
        f[w] = rest; /* scanned next: a later match of the same token in it */
      n += (left > 0) + (right > 0);
      i = w - 1;
    }
  }
  if (present != stk)
    free(present);
  *n_out = n;
  return f;
}

/* a raw fragment's ids: code points (an invalid byte U+FFFD), its pre-tokens, each merged; -1 on OOM */
static int64_t raw(const Tokenizer *t, const unsigned char *s, size_t len, int32_t *ids, size_t cap)
{
  uint32_t *cp = malloc((len + 1) * sizeof *cp);
  size_t *cuts = malloc((len + 2) * sizeof *cuts), m = 0, n = 0;
  unsigned char *word = malloc(4 * len + 4);
  if (!cp || !cuts || !word)
    return free(cp), free(cuts), free(word), -1;
  for (size_t i = 0, used; i < len; i += used)
    cp[m++] = pretok_utf8(s + i, len - i, &used);
  const size_t k = t->split(cp, m, cuts);
  for (size_t p = 0; p < k; p++)
  {
    size_t w = 0; /* the piece's code points as UTF-8 again (U+FFFD's three bytes for an invalid byte) */
    for (size_t i = cuts[p]; i < cuts[p + 1]; i++)
    {
      const uint32_t c = cp[i];
      if (c < 0x80)
        word[w++] = (unsigned char)c;
      else if (c < 0x800)
        word[w++] = (unsigned char)(0xC0 | c >> 6), word[w++] = (unsigned char)(0x80 | (c & 0x3F));
      else if (c < 0x10000)
        word[w++] = (unsigned char)(0xE0 | c >> 12), word[w++] = (unsigned char)(0x80 | (c >> 6 & 0x3F)),
        word[w++] = (unsigned char)(0x80 | (c & 0x3F));
      else
        word[w++] = (unsigned char)(0xF0 | c >> 18), word[w++] = (unsigned char)(0x80 | (c >> 12 & 0x3F)),
        word[w++] = (unsigned char)(0x80 | (c >> 6 & 0x3F)), word[w++] = (unsigned char)(0x80 | (c & 0x3F));
    }
    const int32_t whole = t->ignore_merges ? bpe_whole(t->bpe, word, w) : -1;
    if (whole >= 0)
    {
      if (n < cap)
        ids[n] = whole;
      n++;
    }
    else
    {
      const int64_t added = bpe_word(t->bpe, word, w, ids + (n < cap ? n : cap), n < cap ? cap - n : 0);
      if (added < 0)
        return free(cp), free(cuts), free(word), -1;
      n += (size_t)added;
    }
  }
  free(cp), free(cuts), free(word);
  return (int64_t)n;
}

int64_t tokenizer_encode(const Tokenizer *t, const char *text, size_t len, bool parse_special, int32_t *ids,
                         size_t cap)
{
  if (!t || (!text && len))
    return -1;
  size_t nf = 0, n = 0;
  Frag *f = len ? partition(t, text, len, parse_special, &nf) : NULL;
  if (len && !f)
    return -1;
  for (size_t i = 0; i < nf; i++)
  {
    if (f[i].id >= 0)
    {
      if (n < cap)
        ids[n] = f[i].id;
      n++;
    }
    else
    {
      const int64_t added =
          raw(t, (const unsigned char *)text + f[i].off, f[i].len, ids + (n < cap ? n : cap), n < cap ? cap - n : 0);
      if (added < 0)
        return free(f), -1;
      n += (size_t)added;
    }
  }
  free(f);
  return (int64_t)n;
}

bool tokenizer_has_special(const Tokenizer *t, const char *s, size_t len)
{
  if (!t || !s || !len || !t->n_special)
    return false;
  if (t->has_single_lead)
  {
    const uint32_t lo = t->spec_off[t->single_lead], hi = t->spec_off[t->single_lead + 1];
    const char *end = s + len;
    for (const char *p = memchr(s, t->single_lead, len); p; p = memchr(p + 1, t->single_lead, (size_t)(end - (p + 1))))
    {
      const size_t rem = (size_t)(end - p);
      for (uint32_t j = lo; j < hi; j++)
      {
        const int32_t k = t->spec_by_lead[j];
        const size_t xl = t->special_len[k];
        const char *x = t->text[t->special[k]];
        if (xl <= rem && (xl < 2 || p[1] == x[1]) && memcmp(p, x, xl) == 0)
          return true;
      }
    }
    return false;
  }
  for (size_t i = 0; i < len; i++)
  {
    const unsigned char b = (unsigned char)s[i];
    if (!t->lead_mask[b])
      continue;
    const size_t rem = len - i;
    const char *p = s + i;
    for (uint32_t j = t->spec_off[b], hi = t->spec_off[b + 1]; j < hi; j++)
    {
      const int32_t k = t->spec_by_lead[j];
      const size_t xl = t->special_len[k];
      const char *x = t->text[t->special[k]];
      if (xl <= rem && (xl < 2 || p[1] == x[1]) && memcmp(p, x, xl) == 0)
        return true;
    }
  }
  return false;
}

size_t tokenizer_defuse(const Tokenizer *t, char *s, size_t len)
{
  if (!tokenizer_has_special(t, s, len))
    return 0;
  size_t changed = 0;
  for (int32_t k = 0; k < t->n_special; k++)
  {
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
  return changed;
}

int64_t tokenizer_encode_shaped(const Tokenizer *t, const char *text, const char *shape, size_t len, int32_t *ids,
                                size_t cap)
{
  if (!t || (len && (!text || !shape)))
    return -1;
  for (size_t i = 0; i < len; i++) /* the shape is the text defused: a byte apart by one bit at most */
    if (((unsigned char)text[i] ^ (unsigned char)shape[i]) > 1)
      return -1;
  size_t nf = 0, n = 0;
  Frag *f = len ? partition(t, shape, len, true, &nf) : NULL;
  if (len && !f)
    return -1;
  for (size_t i = 0; i < nf; i++)
  {
    if (f[i].id >= 0)
    {
      if (memcmp(text + f[i].off, shape + f[i].off, f[i].len)) /* a special token the text doesn't have */
        return free(f), -1;
      if (n < cap)
        ids[n] = f[i].id;
      n++;
    }
    else
    {
      const int64_t added =
          raw(t, (const unsigned char *)text + f[i].off, f[i].len, ids + (n < cap ? n : cap), n < cap ? cap - n : 0);
      if (added < 0) /* out of memory: refused, never a count one short */
        return free(f), -1;
      n += (size_t)added;
    }
  }
  free(f);
  return (int64_t)n;
}

bool tokenizer_special(const Tokenizer *t, int32_t id)
{
  return t && id >= 0 && id < t->n &&
         (t->type[id] == TYPE_CONTROL || t->type[id] == TYPE_USER || t->type[id] == TYPE_UNKNOWN);
}

int tokenizer_piece(const Tokenizer *t, int32_t id, bool special, char out[TOKENIZER_PIECE_MAX])
{
  if (!t || id < 0 || id >= t->n)
    return -1;
  const char *x = t->text[id];
  if (t->type[id] == TYPE_NORMAL)
    return bpe_decode(x, (unsigned char *)out, TOKENIZER_PIECE_MAX);
  if (t->type[id] == TYPE_CONTROL && !special)
    return 0;
  const size_t n = strlen(x); /* a control token's, a user-defined one's (`<think>`), an unknown's: its text */
  memcpy(out, x, n);
  return (int)n;
}

int32_t tokenizer_find(const Tokenizer *t, const char *text) { return t ? bpe_id(t->bpe, text, strlen(text)) : -1; }

int32_t tokenizer_vocab(const Tokenizer *t) { return t ? t->n : 0; }
