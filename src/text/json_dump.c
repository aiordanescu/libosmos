#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/text/json.h"

/* the writer: Python's json.dumps(value, ensure_ascii=False), byte for byte (json.h) */

void json_put(JsonBuf *b, const char *s, size_t len)
{
  if (!b || b->oom)
    return;
  if ((len && !s) || len > SIZE_MAX - 1 - b->n)
  {
    b->oom = true;
    return;
  }
  const size_t need = b->n + len + 1;
  if (need > b->cap)
  {
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need)
      cap = cap > SIZE_MAX / 2 ? need : cap * 2;
    char *p = realloc(b->p, cap);
    if (!p)
    {
      b->oom = true;
      return;
    }
    b->p = p, b->cap = cap;
  }
  if (len)
    memcpy(b->p + b->n, s, len);
  b->n += len;
  b->p[b->n] = 0;
}

void json_puts(JsonBuf *b, const char *s)
{
  if (b && !b->oom && s)
    json_put(b, s, strlen(s));
}

/* the bytes at p of an invalid sequence's maximal subpart: its lead and the continuations a valid sequence could
   have gone on with (E0's second byte A0..BF, ED's 80..9F, F0's 90..BF, F4's 80..8F), one at least */
static size_t subpart(const unsigned char *p, size_t left)
{
  const unsigned char b = p[0];
  const size_t n = b >= 0xC2 && b <= 0xDF ? 2 : b >= 0xE0 && b <= 0xEF ? 3 : b >= 0xF0 && b <= 0xF4 ? 4 : 1;
  const unsigned char lo = b == 0xE0 ? 0xA0 : b == 0xF0 ? 0x90 : 0x80, hi = b == 0xED ? 0x9F : b == 0xF4 ? 0x8F : 0xBF;
  size_t k = 1;
  while (k < n && k < left && p[k] >= (k == 1 ? lo : 0x80) && p[k] <= (k == 1 ? hi : 0xBF))
    k++;
  return k;
}

void json_dump_string(JsonBuf *b, const char *s, size_t len)
{
  if (!b || b->oom)
    return;
  if (len && !s)
  {
    b->oom = true;
    return;
  }
  json_put(b, "\"", 1);
  size_t run = 0; /* the bytes since the last escape, written at once */
  static const char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < len && !b->oom; i++)
  {
    const unsigned char c = (unsigned char)s[i];
    if (c >= 0x80)
    {
      const size_t k = json_utf8_len((const unsigned char *)s + i, len - i);
      if (k)
      {
        run += k, i += k - 1;
        continue;
      }
      if (run)
        json_put(b, s + i - run, run), run = 0;
      json_put(b, "\xEF\xBF\xBD", 3); /* U+FFFD */
      i += subpart((const unsigned char *)s + i, len - i) - 1;
      continue;
    }
    const char *e = c == '"' ? "\\\"" : c == '\\' ? "\\\\" : c == '\n' ? "\\n" : c == '\r' ? "\\r" : c == '\t' ? "\\t"
                  : c == '\b' ? "\\b" : c == '\f' ? "\\f" : NULL;
    if (!e && c >= 0x20)
    {
      run++;
      continue;
    }
    if (run)
      json_put(b, s + i - run, run), run = 0;
    if (e)
      json_put(b, e, 2);
    else
    {
      const char u[6] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 0xf]};
      json_put(b, u, 6);
    }
  }
  if (run)
    json_put(b, s + len - run, run);
  json_put(b, "\"", 1);
}

/* Python's repr of a double: its shortest round-trip digits; fixed between 1e-4 and 1e16, else d.dde+XX; a whole
   fixed one ".0" */
static void dump_float(JsonBuf *b, double f)
{
  if (isnan(f) || isinf(f))
    return json_puts(b, isnan(f) ? "NaN" : f < 0 ? "-Infinity" : "Infinity");
  if (f == 0)
    return json_puts(b, signbit(f) ? "-0.0" : "0.0");
  /* shortest round-trip %.*e precision in [1, 17] via binary search (probes 9->13->15->16, agreeing with linear scan
     even on the 8 exact powers of 2 where 15 round-trips and 16 does not) */
  char e[40], best[40], digits[24];
  int lo = 1, hi = 17;
  snprintf(best, sizeof best, "%.16e", f);
  while (lo < hi)
  {
    const int mid = (lo + hi) / 2;
    snprintf(e, sizeof e, "%.*e", mid - 1, f);
    if (strtod(e, NULL) == f)
      memcpy(best, e, sizeof best), hi = mid;
    else
      lo = mid + 1;
  }
  const char *p = best + (best[0] == '-');
  size_t nd = 0;
  for (; *p && *p != 'e'; p++)
    if (*p != '.')
      digits[nd++] = *p;
  while (nd > 1 && digits[nd - 1] == '0')
    nd--;
  digits[nd] = 0;
  const int exp = atoi(p + 1);
  char out[64]; /* max formatted length: '-' + 16 int digits + '.' + 17 frac digits + NUL = 36 bytes */
  size_t o = 0;
  if (f < 0)
    out[o++] = '-';
  if (exp >= -4 && exp < 16)
  {
    if (exp < 0)
    {
      out[o++] = '0', out[o++] = '.';
      for (int z = 0; z < -exp - 1; z++)
        out[o++] = '0';
      memcpy(out + o, digits, nd), o += nd;
    }
    else
    {
      for (int i = 0; i <= exp; i++)
        out[o++] = (size_t)i < nd ? digits[i] : '0';
      out[o++] = '.';
      if ((size_t)exp + 1 < nd)
        memcpy(out + o, digits + exp + 1, nd - (size_t)exp - 1), o += nd - (size_t)exp - 1;
      else
        out[o++] = '0';
    }
  }
  else
  {
    out[o++] = digits[0];
    if (nd > 1)
      out[o++] = '.', memcpy(out + o, digits + 1, nd - 1), o += nd - 1;
    o += (size_t)snprintf(out + o, sizeof out - o, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
  }
  json_put(b, out, o);
}

/* an object's keys in code point order (their UTF-8's bytes: the same order), the shorter first on a tie */
static int key_cmp(const Json *j, size_t a, size_t b)
{
  const size_t n = j->klen[a] < j->klen[b] ? j->klen[a] : j->klen[b];
  const int c = memcmp(j->key[a], j->key[b], n);
  return c ? c : (j->klen[a] > j->klen[b]) - (j->klen[a] < j->klen[b]);
}

bool json_sort_keys(const Json *j, size_t *order)
{
  if (!j || j->type != JSON_OBJECT || !order)
    return false;
  if (j->n <= 32)
  {
    for (size_t i = 0; i < j->n; i++) /* insertion sort: stable, as Python's sorted */
    {
      size_t k = i;
      for (; k > 0 && key_cmp(j, order[k - 1], i) > 0; k--)
        order[k] = order[k - 1];
      order[k] = i;
    }
    return true;
  }
  size_t *tmp = malloc(j->n * sizeof *tmp);
  if (!tmp)
    return false;
  for (size_t i = 0; i < j->n; i++)
    order[i] = i;
  /* bottom-up stable merge sort: O(N log N), preserves original order on equal keys */
  size_t *src = order, *dst = tmp;
  for (size_t width = 1; width < j->n; width *= 2)
  {
    for (size_t lo = 0; lo < j->n; lo += 2 * width)
    {
      const size_t mid = lo + width < j->n ? lo + width : j->n;
      const size_t hi = lo + 2 * width < j->n ? lo + 2 * width : j->n;
      size_t a = lo, c = mid, w = lo;
      while (a < mid && c < hi)
        dst[w++] = key_cmp(j, src[a], src[c]) <= 0 ? src[a++] : src[c++];
      while (a < mid)
        dst[w++] = src[a++];
      while (c < hi)
        dst[w++] = src[c++];
    }
    size_t *sw = src;
    src = dst, dst = sw;
  }
  if (src != order)
    memcpy(order, src, j->n * sizeof *order);
  free(tmp);
  return true;
}

static void dump_container_ordered(JsonBuf *b, const Json *j, const Json *br, JsonStyle style, const size_t *order)
{
  json_puts(b, j->type == JSON_ARRAY ? "[" : "{");
  for (size_t k = 0; k < j->n && !b->oom; k++)
  {
    const size_t i = order ? order[k] : k;
    if (k)
      json_puts(b, style.compact ? "," : ", ");
    if (j->type == JSON_OBJECT)
      json_dump_string(b, j->key[i], j->klen[i]), json_puts(b, style.compact ? ":" : ": ");
    json_dump_with_branch(b, j->item[i], br->item[i], style);
  }
  json_puts(b, j->type == JSON_ARRAY ? "]" : "}");
}

/* non-inlined helper keeps the 512 B sort stack buffer off unsorted/array recursion frames (JSON_MAX_DEPTH = 256) */
static __attribute__((noinline)) void dump_object_sorted(JsonBuf *b, const Json *j, const Json *br, JsonStyle style)
{
  size_t stack[64], *order = j->n <= 64 ? stack : malloc(j->n * sizeof *order);
  if (!order || !json_sort_keys(br, order))
  {
    if (order && order != stack)
      free(order);
    b->oom = true;
    return;
  }
  dump_container_ordered(b, j, br, style, order);
  if (order != stack)
    free(order);
}

void json_dump_with_branch(JsonBuf *b, const Json *j, const Json *branch, JsonStyle style)
{
  if (!b || b->oom || !j)
    return;
  switch (j->type)
  {
  case JSON_NULL:
    return json_puts(b, "null");
  case JSON_FALSE:
    return json_puts(b, "false");
  case JSON_TRUE:
    return json_puts(b, "true");
  case JSON_INT:
    return json_put(b, j->s, j->len);
  case JSON_FLOAT:
    return dump_float(b, j->f);
  case JSON_STRING:
    return json_dump_string(b, j->s, j->len);
  case JSON_ARRAY:
  case JSON_OBJECT:
    break;
  }
  const Json *br = branch && branch->type == j->type && branch->n == j->n ? branch : j;
  if (style.sort_keys && j->type == JSON_OBJECT && j->n > 1)
    dump_object_sorted(b, j, br, style);
  else
    dump_container_ordered(b, j, br, style, NULL);
}

void json_dump_with(JsonBuf *b, const Json *j, JsonStyle style) { json_dump_with_branch(b, j, j, style); }

void json_dump(JsonBuf *b, const Json *j) { json_dump_with_branch(b, j, j, (JsonStyle){false, false}); }
