#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "pretok.h"
#include "tokenizer_impl.h"

/* tokenizer lifecycle, vocabulary indexing, and single-token lookup/decode (tokenizer.h) */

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
  osmos_clear(err);
  const GgufKv *model = g ? gguf_kv(g, "tokenizer.ggml.model") : NULL;
  const GgufKv *pre = g ? gguf_kv(g, "tokenizer.ggml.pre") : NULL;
  const GgufKv *tok = g ? list(g, "tokenizer.ggml.tokens", GGUF_STRING) : NULL;
  const GgufKv *typ = g ? gguf_kv(g, "tokenizer.ggml.token_type") : NULL;
  const GgufKv *mer = g ? list(g, "tokenizer.ggml.merges", GGUF_STRING) : NULL;
  if (!model || model->type != GGUF_STRING || strcmp(model->v.s, "gpt2"))
    return fail(err, "not a byte-level BPE (tokenizer.ggml.model gpt2)"), NULL;
  const bool qwen = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "qwen35");
  const bool qwen4 = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "qwen4");
  const bool o200k = pre && pre->type == GGUF_STRING &&
                     (!strcmp(pre->v.s, "inkling") || !strcmp(pre->v.s, "inkling2") || !strcmp(pre->v.s, "llama4"));
  const bool llama3 = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "lfm2");
  const bool minicpm5 = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "minicpm5");
  const bool single = pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "tekken");
  const bool tekken = single || (pre && pre->type == GGUF_STRING && !strcmp(pre->v.s, "tekken-num3"));
  if (!pre || pre->type != GGUF_STRING ||
      (strcmp(pre->v.s, "deepseek-v3") && strcmp(pre->v.s, "joyai-llm") && strcmp(pre->v.s, "hy_v4") && !qwen &&
       !qwen4 && !o200k && !llama3 && !minicpm5 && !tekken))
    return fail(err, "a pre-tokenizer this build does not split by (deepseek-v3, joyai-llm, hy_v4, qwen35, qwen4, "
                     "inkling, inkling2, llama4, lfm2, minicpm5, tekken, tekken-num3)"),
           NULL;
  if (!tok || (!mer && !tekken) || !typ || typ->type != GGUF_ARRAY || typ->n != tok->n || tok->n > INT32_MAX ||
      (mer && mer->n > INT32_MAX))
    return fail(err, "no tokens, token types or merges, or of unequal lengths"), NULL;
  Tokenizer *t = calloc(1, sizeof *t);
  bool ok = t != NULL;
  if (ok)
  {
    t->split = (qwen || qwen4) ? pretok_split_qwen35
               : o200k         ? pretok_split_o200k
               : single        ? pretok_split_tekken_single
               : tekken        ? pretok_split_tekken
               : llama3        ? pretok_split_llama3
               : minicpm5      ? pretok_split_minicpm5
                               : pretok_split;
    t->ignore_merges = llama3 || qwen4 || tekken;
    t->n = (int32_t)tok->n;
    ok = (t->type = calloc(tok->n, 1)) && (t->text = calloc(tok->n, sizeof *t->text)) &&
         (t->special = malloc(tok->n * sizeof *t->special));
  }
  char **texts = ok ? (char **)tok->v.items : NULL;
  for (int32_t i = 0; ok && i < t->n; i++)
  {
    int64_t ty;
    unsigned char piece[TOKENIZER_PIECE_MAX];
    ok = gguf_int(typ, (size_t)i, &ty) && ty >= 0 && ty <= UINT8_MAX && (t->text[i] = strdup(texts[i]));
    t->type[i] = ok ? (uint8_t)ty : 0;
    if (ok && (ty == TOK_TYPE_CONTROL || ty == TOK_TYPE_USER || ty == TOK_TYPE_UNKNOWN))
    {
      ok = strlen(texts[i]) < TOKENIZER_PIECE_MAX;
      if (ok)
        t->special[t->n_special++] = i;
    }
    else if (ok && ty == TOK_TYPE_NORMAL)
      ok = bpe_decode(texts[i], piece, TOKENIZER_PIECE_MAX - 1) >= 0;
    else if (ok)
      ok = strlen(texts[i]) < TOKENIZER_PIECE_MAX;
  }
  if (!ok)
    fail(err, "a token type, text or byte it does not read");
  else if (!(t->bpe = bpe_create(texts, t->type, TOK_TYPE_NORMAL, tok->n, mer ? (char **)mer->v.items : NULL,
                                 mer ? mer->n : 0)))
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
        if (xl > t->max_special_len)
          t->max_special_len = xl;
        const unsigned char lead = (unsigned char)x[0];
        if (!t->lead_mask[lead])
          t->lead_mask[lead] = 1, only_lead = lead, n_leads++;
        if (xl > t->lead_max[lead])
          t->lead_max[lead] = (uint16_t)xl;
        if (xl <= 64)
          t->lead_len_mask[lead] |= 1ull << (xl - 1);
        counts[lead]++;
      }
      t->has_single_lead = n_leads == 1;
      t->single_lead = only_lead;
      uint32_t cur[256], sum = 0;
      bool need_hash = false;
      for (int b = 0; b < 256; b++)
      {
        t->spec_off[b] = cur[b] = sum, sum += counts[b];
        if (counts[b] >= TOK_HASH_BUCKET_MIN && t->lead_max[b] <= 64)
          need_hash = true;
      }
      t->spec_off[256] = sum;
      for (int32_t k = 0; k < t->n_special; k++)
      {
        if (!t->special_len[k])
          continue;
        const unsigned char lead = (unsigned char)t->text[t->special[k]][0];
        t->spec_by_lead[cur[lead]++] = k;
      }
      if (need_hash && t->n_special > 0)
      {
        size_t cap = 16;
        while (cap < (size_t)t->n_special * 2u + 2u)
          cap <<= 1;
        t->spec_hash = malloc(cap * sizeof *t->spec_hash);
        if (!t->spec_hash)
          ok = fail(err, "out of memory");
        else
        {
          t->spec_hash_mask = cap - 1;
          for (size_t i = 0; i < cap; i++)
            t->spec_hash[i] = (SpecHashEnt){0, -1};
          for (int32_t k = 0; k < t->n_special; k++)
          {
            const size_t xl = t->special_len[k];
            if (!xl || xl > 64)
              continue;
            const char *x = t->text[t->special[k]];
            uint64_t h = 1469598103934665603ull;
            for (size_t j = 0; j < xl; j++)
              h = (h ^ (unsigned char)x[j]) * 1099511628211ull;
            for (size_t s = h & t->spec_hash_mask;; s = (s + 1) & t->spec_hash_mask)
            {
              if (t->spec_hash[s].k < 0)
              {
                t->spec_hash[s] = (SpecHashEnt){h, k};
                break;
              }
              const int32_t ek = t->spec_hash[s].k;
              if (t->spec_hash[s].hash == h && t->special_len[ek] == xl &&
                  memcmp(t->text[t->special[ek]], x, xl) == 0)
                break; /* duplicate text: keep earliest k (lowest id) */
            }
          }
        }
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
  free(t->text), free(t->type), free(t->special), free(t->special_len), free(t->spec_by_lead), free(t->spec_hash);
  bpe_destroy(t->bpe);
  free(t);
}

bool tokenizer_special(const Tokenizer *t, int32_t id)
{
  return t && id >= 0 && id < t->n &&
         (t->type[id] == TOK_TYPE_CONTROL || t->type[id] == TOK_TYPE_USER || t->type[id] == TOK_TYPE_UNKNOWN);
}

int tokenizer_piece(const Tokenizer *t, int32_t id, bool special, char out[TOKENIZER_PIECE_MAX])
{
  if (!t || !out || id < 0 || id >= t->n)
    return -1;
  const char *x = t->text[id];
  if (t->type[id] == TOK_TYPE_NORMAL)
  {
    const int n = bpe_decode(x, (unsigned char *)out, TOKENIZER_PIECE_MAX - 1);
    if (n >= 0)
      out[n] = '\0';
    return n;
  }
  if (t->type[id] == TOK_TYPE_CONTROL && !special)
    return out[0] = '\0', 0;
  const size_t n = strlen(x);
  if (n >= TOKENIZER_PIECE_MAX)
    return -1;
  memcpy(out, x, n + 1);
  return (int)n;
}

int32_t tokenizer_find(const Tokenizer *t, const char *text)
{
  return t && text ? bpe_id(t->bpe, text, strlen(text)) : -1;
}

int32_t tokenizer_vocab(const Tokenizer *t) { return t ? t->n : 0; }
