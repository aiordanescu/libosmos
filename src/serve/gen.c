/* osmos-serve's GEN line (osmos/serve/gen.h) */
#include "osmos/serve/gen.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GEN_LINE_RID_SCAN 4096u /* covers GEN_IMAGES_MAX (64) img= entries before rid= */
#define GEN_BAD_TOK_PREVIEW 24
#define GEN_TEMP_MAX 1e30f

enum
{
  KEY_SPEC = 1u << 0,
  KEY_RID = 1u << 1,
  KEY_MARK = 1u << 2,
  KEY_TEMP = 1u << 3,
  KEY_TOPP = 1u << 4,
  KEY_SEED = 1u << 5,
  KEY_TOPK = 1u << 6,
  KEY_IMG = 1u << 7,
  KEY_MINP = 1u << 8,
  KEY_CACHE = 1u << 9,
  KEY_THINK_BUDGET = 1u << 10,
  KEY_THINK_CLOSE = 1u << 11,
  KEY_THINK_FORCE = 1u << 12,
  KEY_THINK_OPEN = 1u << 13,
  KEY_THINK_BAN = 1u << 14,
  KEY_THINK_FORCE2 = 1u << 15,
  KEY_THINK_MULTI = 1u << 16,
};

#define KEY_THINK_ANY                                                                                                  \
  (KEY_THINK_BUDGET | KEY_THINK_CLOSE | KEY_THINK_FORCE | KEY_THINK_OPEN | KEY_THINK_BAN | KEY_THINK_FORCE2 |          \
   KEY_THINK_MULTI)

/* s a whole unsigned number at most max: digits alone to its end (no sign, no space, no trailing byte) */
static bool whole(const char *s, unsigned long long max, unsigned long long *v)
{
  if (!s || *s < '0' || *s > '9')
    return false;
  char *end;
  errno = 0;
  const unsigned long long x = strtoull(s, &end, 10);
  if (errno || *end || x > max)
    return false;
  *v = x;
  return true;
}

/* s a non-negative finite decimal float (no leading whitespace, sign, or hex float) */
static bool real(const char *s, float *v)
{
  if (!s || !((*s >= '0' && *s <= '9') || (*s == '.' && s[1] >= '0' && s[1] <= '9')))
    return false;
  if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
    return false;
  char *end;
  errno = 0;
  const float x = strtof(s, &end);
  if (end == s || *end || errno || !isfinite(x))
    return false;
  *v = x;
  return true;
}

bool gen_rid(const char *s, long long *rid)
{
  unsigned long long v;
  if (!whole(s, (unsigned long long)INT64_MAX, &v))
    return false;
  *rid = (long long)v;
  return true;
}

bool gen_line_rid(const char *buf, size_t len, long long *rid)
{
  if (!buf || len < 8 || (memcmp(buf, "GEN ", 4) != 0 && memcmp(buf, "IMG ", 4) != 0))
    return false;
  const size_t scan = len < GEN_LINE_RID_SCAN ? len : GEN_LINE_RID_SCAN;
  for (size_t i = 4; i < scan;)
  {
    while (i < scan && buf[i] == ' ')
      i++;
    const size_t s = i;
    while (i < scan && buf[i] != ' ' && buf[i] != '\0' && buf[i] != '\r')
      i++;
    if (i - s > 4 && !memcmp(buf + s, "rid=", 4) && i - s < 28)
    {
      char num[32];
      const size_t nl = i - s - 4;
      memcpy(num, buf + s + 4, nl), num[nl] = 0;
      if (gen_rid(num, rid))
        return true;
    }
    if (i < scan && (buf[i] == '\0' || buf[i] == '\r')) /* a stopper the token scan does not step past */
      break;
  }
  return false;
}

bool img_parse(char *line, ImgCmd *out, char *why, size_t wn)
{
  memset(out, 0, sizeof *out);
  out->rid = -1;
  if (!line || strncmp(line, "IMG ", 4) != 0)
    return snprintf(why, wn, "expected: IMG [rid=<r>] <hash> <path>"), false;
  char *save = NULL, *a = strtok_r(line + 4, " ", &save);
  if (a && !strncmp(a, "rid=", 4))
  {
    if (!gen_rid(a + 4, &out->rid))
      return snprintf(why, wn, "expected: IMG [rid=<r>] <hash> <path>"), false;
    out->has_rid = true;
    a = strtok_r(NULL, " ", &save);
  }
  const char *hash = a;
  const char *path = a ? strtok_r(NULL, "", &save) : NULL;
  while (path && *path == ' ')
    path++;
  if (!hash || !path || !*path)
    return snprintf(why, wn, "expected: IMG [rid=<r>] <hash> <path>"), false;
  if (strlen(hash) != 16 || strspn(hash, "0123456789abcdef") != 16)
    return snprintf(why, wn, "IMG's hash: 16 hex digits"), false;
  memcpy(out->hash_hex, hash, 17);
  out->hash = strtoull(hash, NULL, 16);
  out->path = path;
  return true;
}

void gen_free(Gen *g)
{
  free(g->ids);
  for (uint32_t i = 0; i < g->n_img; i++)
  {
    if (g->img[i].rows_free)
      g->img[i].rows_free(g->img[i].rows_ref);
    else
      free(g->img[i].rows);
  }
  free(g->img);
  g->ids = NULL, g->n = 0, g->img = NULL, g->n_img = 0;
}

int32_t gen_key(uint64_t hash, uint32_t row)
{
  uint64_t x = hash ^ ((uint64_t)row + 1) * 0x9e3779b97f4a7c15ull; /* splitmix64's finalizer: every bit of both */
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  x ^= x >> 31;
  return -1 - (int32_t)(x >> 33); /* [-2^31, -1]: never a token's */
}

bool gen_keys(Gen *g, char *why, size_t wn)
{
  for (uint32_t i = 0; i < g->n_img; i++)
  {
    GenImage *m = &g->img[i];
    const uint64_t rows = m->im.rows;
    if (!rows || m->at >= g->n || rows > g->n - m->at || (i && m->at < g->img[i - 1].at + g->img[i - 1].im.rows))
      return snprintf(why, wn, "img=: an image's rows out of order, over another's or past the prompt"), false;
    m->pad = g->ids[m->at];
    for (uint32_t r = 0; r < rows; r++)
    {
      if (g->ids[m->at + r] != m->pad)
        return snprintf(why, wn, "img=: an image's rows not one placeholder token"), false;
      g->ids[m->at + r] = gen_key(m->hash, r);
    }
  }
  return true;
}

/* img=<at>:<hash>[,<at>:<hash>...]: each at a whole token index, each hash 16 hex digits */
static bool images(char *x, Gen *g)
{
  uint32_t n = 1;
  for (const char *c = x; *c; c++)
    if (*c == ',' && ++n > GEN_IMAGES_MAX)
      return false;
  if (!(g->img = calloc(n, sizeof *g->img)))
    return false;
  for (char *c = x;;)
  {
    char *comma = strchr(c, ','), *colon = strchr(c, ':');
    if (comma)
      *comma = 0;
    if (!colon || (comma && colon > comma))
      return false;
    *colon = 0;
    unsigned long long at;
    char *end = NULL;
    if (!whole(c, UINT32_MAX, &at) || strlen(colon + 1) != 16 || strspn(colon + 1, "0123456789abcdef") != 16)
      return false;
    GenImage *m = &g->img[g->n_img++];
    m->at = (uint32_t)at, m->hash = strtoull(colon + 1, &end, 16);
    if (!comma)
      return true;
    c = comma + 1;
  }
}

/* comma-separated whole token IDs (1..cap, each in [0, INT32_MAX]) */
static bool id_list(const char *x, int32_t *out, uint8_t *n_out, uint8_t cap)
{
  if (!x || !*x)
    return false;
  uint8_t n = 0;
  for (const char *c = x;;)
  {
    if (n >= cap || *c < '0' || *c > '9')
      return false;
    unsigned long long v = 0;
    while (*c >= '0' && *c <= '9')
    {
      v = v * 10 + (unsigned long long)(*c - '0');
      if (v > INT32_MAX)
        return false;
      c++;
    }
    if (*c && *c != ',')
      return false;
    out[n++] = (int32_t)v;
    if (!*c)
      break;
    c++;
  }
  *n_out = n;
  return true;
}

/* scan remaining space-delimited tokens for rid=<r> so an early field error can still report a framed ERR <rid> */
static void scan_rid_rest(char *save, Gen *g)
{
  if (g->has_rid || !save)
    return;
  for (char *t = strtok_r(NULL, " ", &save); t; t = strtok_r(NULL, " ", &save))
    if (!strncmp(t, "rid=", 4) && gen_rid(t + 4, &g->rid))
    {
      g->has_rid = true;
      return;
    }
}

static bool bad_id_err(const char *s, Gen *g, char *why, size_t wn)
{
  const char *comma = strchr(s, ',');
  const int bad_len = comma && comma - s < GEN_BAD_TOK_PREVIEW ? (int)(comma - s) : GEN_BAD_TOK_PREVIEW;
  gen_free(g);
  snprintf(why, wn, "a GEN's id not a whole token id (%.*s)", bad_len, s);
  return false;
}

bool gen_parse(char *line, Gen *g, char *why, size_t wn)
{
  memset(g, 0, sizeof *g);
  g->spec = -1;
  g->samp.top_p = 1;
  g->think_close = -1;
  g->think_ban = -1;
  if (!line || strncmp(line, "GEN ", 4) != 0)
    return snprintf(why, wn, "expected: GEN <max_new> [keys] <id,id,...>"), false;
  char *save = NULL, *tok = strtok_r(line + 4, " ", &save);
  unsigned long long v;
  if (!tok)
    return snprintf(why, wn, "expected: GEN <max_new> [keys] <id,id,...>"), false;
  if (!whole(tok, (unsigned long long)INT64_MAX, &v))
    return scan_rid_rest(save, g), snprintf(why, wn, "GEN's max_new not a whole number (%.24s)", tok), false;
  g->max_new = (long long)v;
  uint32_t seen = 0;
  for (tok = strtok_r(NULL, " ", &save); tok; tok = strtok_r(NULL, " ", &save))
  {
    char *eq = strchr(tok, '=');
    if (!eq)
      break; /* the ids */
    *eq = 0;
    const char *x = eq + 1;
    uint32_t bit = 0;
    bool ok = false;
    if (!strcmp(tok, "spec"))
      bit = KEY_SPEC, ok = !(seen & bit) && whole(x, 1, &v), g->spec = ok ? (int)v : g->spec;
    else if (!strcmp(tok, "rid"))
    {
      bit = KEY_RID;
      long long r = 0;
      ok = !(seen & bit) && gen_rid(x, &r);
      if (ok)
        g->rid = r, g->has_rid = true;
    }
    else if (!strcmp(tok, "mark"))
      bit = KEY_MARK, ok = !(seen & bit) && whole(x, UINT32_MAX, &v), g->mark = ok ? (uint32_t)v : g->mark;
    else if (!strcmp(tok, "cache"))
      bit = KEY_CACHE, ok = !(seen & bit) && whole(x, 1, &v), g->no_cache = ok ? (v == 0) : g->no_cache;
    else if (!strcmp(tok, "temp"))
      bit = KEY_TEMP, ok = !(seen & bit) && real(x, &g->samp.temperature);
    else if (!strcmp(tok, "top_p"))
      bit = KEY_TOPP, ok = !(seen & bit) && real(x, &g->samp.top_p);
    else if (!strcmp(tok, "seed"))
      bit = KEY_SEED, ok = !(seen & bit) && whole(x, UINT64_MAX, &v), g->samp.seed = ok ? (uint64_t)v : g->samp.seed;
    else if (!strcmp(tok, "top_k")) /* 0: every token */
      bit = KEY_TOPK, ok = !(seen & bit) && whole(x, UINT32_MAX, &v), g->samp.top_k = ok ? (uint32_t)v : g->samp.top_k;
    else if (!strcmp(tok, "min_p")) /* 0: off; [0, 1] */
      bit = KEY_MINP, ok = !(seen & bit) && real(x, &g->samp.min_p);
    else if (!strcmp(tok, "img"))
      bit = KEY_IMG, ok = !(seen & bit) && images(eq + 1, g);
    else if (!strcmp(tok, "think_budget"))
      bit = KEY_THINK_BUDGET, ok = !(seen & bit) && whole(x, UINT32_MAX, &v) && v >= 1,
      g->think_budget = ok ? (uint32_t)v : g->think_budget;
    else if (!strcmp(tok, "think_close"))
      bit = KEY_THINK_CLOSE, ok = !(seen & bit) && whole(x, (unsigned long long)INT32_MAX, &v),
      g->think_close = ok ? (int32_t)v : g->think_close;
    else if (!strcmp(tok, "think_force"))
      bit = KEY_THINK_FORCE, ok = !(seen & bit) && id_list(x, g->think_force, &g->n_think_force, GEN_THINK_SEQ_MAX);
    else if (!strcmp(tok, "think_open"))
      bit = KEY_THINK_OPEN, ok = !(seen & bit) && id_list(x, g->think_open, &g->n_think_open, GEN_THINK_SEQ_MAX);
    else if (!strcmp(tok, "think_ban"))
      bit = KEY_THINK_BAN, ok = !(seen & bit) && whole(x, (unsigned long long)INT32_MAX, &v),
      g->think_ban = ok ? (int32_t)v : g->think_ban;
    else if (!strcmp(tok, "think_force2"))
      bit = KEY_THINK_FORCE2, ok = !(seen & bit) && id_list(x, g->think_force2, &g->n_think_force2, GEN_THINK_SEQ_MAX);
    else if (!strcmp(tok, "think_multi"))
      bit = KEY_THINK_MULTI, ok = !(seen & bit) && whole(x, 1, &v), g->think_multi = ok ? (v == 1) : g->think_multi;
    else
      return scan_rid_rest(save, g), gen_free(g),
             snprintf(why, wn,
                      "the key '%s' is not this engine's (rid, spec, mark, cache, temp, top_p, top_k, min_p, seed, "
                      "img, think_budget, think_close, think_force, think_open, think_ban, think_force2, think_multi)",
                      tok),
             false;
    if (!ok)
    {
      scan_rid_rest(save, g);
      gen_free(g);
      if (seen & bit)
        snprintf(why, wn, "duplicate key '%s=' in GEN", tok);
      else
        snprintf(why, wn, "%s= not a whole value of its range (%.24s)", tok, x);
      return false;
    }
    seen |= bit;
  }
  if (seen & KEY_THINK_ANY)
  {
    if (!(seen & KEY_THINK_BUDGET) || !(seen & KEY_THINK_CLOSE) || !(seen & KEY_THINK_FORCE))
      return scan_rid_rest(save, g), gen_free(g),
             snprintf(why, wn, "think_budget= requires think_close= and think_force= (and vice versa)"), false;
    if (g->think_multi && (!(seen & KEY_THINK_FORCE2) || !(seen & KEY_THINK_OPEN)))
      return scan_rid_rest(save, g), gen_free(g),
             snprintf(why, wn, "think_multi=1 requires think_force2= and think_open="), false;
    if ((seen & KEY_THINK_FORCE2) && !g->think_multi)
      return scan_rid_rest(save, g), gen_free(g),
             snprintf(why, wn, "think_force2= requires think_multi=1"), false;
  }
  if (!(g->samp.temperature >= 0 && g->samp.temperature < GEN_TEMP_MAX) || !(g->samp.top_p > 0 && g->samp.top_p <= 1) ||
      !(g->samp.min_p >= 0 && g->samp.min_p <= 1))
    return scan_rid_rest(save, g), gen_free(g),
           snprintf(why, wn, "temp= finite and at least 0, top_p= in (0, 1], min_p= in [0, 1]"), false;
  if (!tok)
    return gen_free(g), snprintf(why, wn, "a GEN with no ids"), false;
  char *extra = strtok_r(NULL, " ", &save);
  if (extra)
  {
    if (!g->has_rid && !strncmp(extra, "rid=", 4) && gen_rid(extra + 4, &g->rid))
      g->has_rid = true;
    scan_rid_rest(save, g);
    return gen_free(g), snprintf(why, wn, "a GEN's ids one list (id,id,...), nothing after it"), false;
  }
  uint32_t cap = 1;
  for (const char *c = tok; *c; c++)
    if (*c == ',')
    {
      if (cap == UINT32_MAX)
        return gen_free(g), snprintf(why, wn, "too many token ids"), false;
      cap++;
    }
  if (!(g->ids = malloc((size_t)cap * sizeof *g->ids)))
    return gen_free(g), snprintf(why, wn, "out of memory"), false;
  for (const char *c = tok;;) /* each id whole, one comma between two: none empty, none after the last */
  {
    const char *s = c;
    if (*c < '0' || *c > '9')
      return bad_id_err(s, g, why, wn);
    unsigned long long x = 0;
    while (*c >= '0' && *c <= '9')
    {
      x = x * 10 + (unsigned long long)(*c - '0');
      if (x > INT32_MAX)
        return bad_id_err(s, g, why, wn);
      c++;
    }
    if (*c && *c != ',')
      return bad_id_err(s, g, why, wn);
    g->ids[g->n++] = (int32_t)x;
    if (!*c)
      break;
    c++;
  }
  return true;
}
