#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "osmos/text/json.h"

/* the JSON module against Python's own json (tests/fixtures/json.txt: tools/gen_json_fixtures.py) - each input read
   and written back as json.dumps(ensure_ascii=False) writes it, byte for byte; each refused input refused. */

static size_t unhex(const char *h, char *out)
{
  size_t n = 0;
  for (; h[0] && h[0] != ' ' && h[0] != '\n'; h += 2)
  {
    const int hi = h[0] <= '9' ? h[0] - '0' : h[0] - 'a' + 10, lo = h[1] <= '9' ? h[1] - '0' : h[1] - 'a' + 10;
    out[n++] = (char)(hi << 4 | lo);
  }
  out[n] = 0;
  return n;
}

int main(void)
{
  printf("[test_json] start\n");
  FILE *f = fopen("tests/fixtures/json.txt", "r");
  assert(f);
  static char line[8192], in[4096], want[4096];
  char err[OSMOS_ERR] = "";
  int good = 0, bad = 0;
  while (fgets(line, sizeof line, f))
  {
    const size_t n = unhex(line + 2, in);
    Json *j = json_parse(in, n, err);
    if (line[0] == 'X')
    {
      if (j)
        printf("  read, not refused: \"%s\"\n", in);
      assert(!j && err[0]);
      bad++;
      continue;
    }
    if (!j)
      printf("  refused \"%s\": %s\n", in, err);
    assert(j);
    const size_t wn = unhex(strchr(line + 2, ' ') + 1, want);
    JsonBuf b = {0};
    json_dump(&b, j);
    if (b.oom || b.n != wn || memcmp(b.p, want, wn) != 0)
    {
      printf("  \"%s\": wrote \"%.*s\", python \"%s\"\n", in, (int)b.n, b.p, want);
      exit(1);
    }
    free(b.p);
    json_free(j);
    good++;
  }
  fclose(f);
  Json *o = json_parse("{\"a\":1,\"s\":\"x\",\"a\":2}", 21, err);
  assert(o && json_get(o, "a") && strcmp(json_get(o, "a")->s, "2") == 0 && strcmp(json_str(o, "s"), "x") == 0);
  assert(!json_get(o, "zz") && !json_str(o, "a") && o->n == 2);
  json_free(o);
  o = json_parse("{\"ok\":true}", 11, NULL); /* NULL err allowed (osmos/err.h) */
  assert(o && json_get(o, "ok") && json_get(o, "ok")->type == JSON_TRUE);
  json_free(o);
  assert(!json_parse("{bad", 4, NULL));
  char deep[2 * JSON_MAX_DEPTH + 8];
  memset(deep, '[', JSON_MAX_DEPTH + 1), memset(deep + JSON_MAX_DEPTH + 1, ']', JSON_MAX_DEPTH + 1);
  assert(!json_parse(deep, 2 * JSON_MAX_DEPTH + 2, err) && strstr(err, "deep"));
  assert(!json_parse("\"\xff\"", 3, err));   /* invalid UTF-8 */
  assert(!json_parse("NaN", 3, err));           /* Python reads it; JSON has none */
  /* past a double's range: Python reads inf and writes Infinity, which no JSON reader (ours either) takes back - a
     client's 1e400 refused by name, not its tools dropped or its message "out of memory" (0.7.1) */
  assert(!json_parse("1e400", 5, err) && strstr(err, "range"));
  assert(!json_parse("[-1.5e999]", 10, err) && strstr(err, "range"));
  Json *edge = json_parse("[1e308, 1e-400, 123456789012345678901234567890]", 47, err);
  assert(edge && edge->n == 3 && edge->item[0]->f == 1e308 && edge->item[1]->f == 0.0 &&
         edge->item[2]->type == JSON_INT); /* the largest double, an underflow to 0 (Python's), an int any length */
  json_free(edge);
  assert(!json_parse("\"a\0b\"", 5, err));   /* a raw control character in a string */
  /* a model's bytes as a JSON string: each invalid sequence's maximal subpart U+FFFD, as Python's
     bytes.decode("utf-8", "replace") (its verdicts), valid UTF-8 as it is */
  const char *const bytes[][2] = {
      {"ok \xf0\x9f\x98", "ok \xef\xbf\xbd"},                     /* a character cut by max_tokens */
      {"\xed\xa0\x80", "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"},     /* a surrogate */
      {"\xc0\xaf", "\xef\xbf\xbd\xef\xbf\xbd"},                     /* overlong */
      {"a\xe2\x82" "b", "a\xef\xbf\xbd" "b"},
      {"\xf4\x90\x80\x80", "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"}, /* past U+10FFFF */
      {"\xff\xfe", "\xef\xbf\xbd\xef\xbf\xbd"},
      {"\xe0\x80\x80", "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"},
      {"caf\xc3\xa9 \xf0\x9f\x98\x80", "caf\xc3\xa9 \xf0\x9f\x98\x80"},
      {"\xf0\x9f\x98\x80\xf0", "\xf0\x9f\x98\x80\xef\xbf\xbd"}};
  for (size_t i = 0; i < sizeof bytes / sizeof *bytes; i++)
  {
    JsonBuf b = {0};
    json_dump_string(&b, bytes[i][0], strlen(bytes[i][0]));
    Json *j = json_parse(b.p, b.n, err);
    assert(j && j->type == JSON_STRING && j->len == strlen(bytes[i][1]) && !memcmp(j->s, bytes[i][1], j->len));
    json_free(j), free(b.p);
  }
  unsigned seed = 34;
  for (int t = 0; t < 20000; t++) /* any bytes: JSON json_parse reads back */
  {
    char r[16];
    const size_t n = (size_t)(t % 16);
    for (size_t i = 0; i < n; i++)
      seed = seed * 1103515245u + 12345u, r[i] = (char)(seed >> 16);
    JsonBuf b = {0};
    json_dump_string(&b, r, n);
    Json *j = json_parse(b.p, b.n, err);
    assert(j && j->type == JSON_STRING);
    json_free(j), free(b.p);
  }
  /* an object's duplicate keys (Python's dict): a key in its first place, its last value - on random objects of keys
     from a small set (repeated often), against a reference written out by hand */
  for (int t = 0; t < 2000; t++)
  {
    char text[4096], *w = text;
    int order[8], last[8], seen = 0, at[8];
    for (int k = 0; k < 8; k++) at[k] = -1;
    const int n = 1 + (int)(seed % 40);
    *w++ = '{';
    for (int i = 0; i < n; i++)
    {
      seed = seed * 1103515245u + 12345u;
      const int k = (int)((seed >> 16) % 8);
      w += sprintf(w, "%s\"k%d\":%d", i ? "," : "", k, i);
      if (at[k] < 0) at[k] = seen, order[seen++] = k;
      last[k] = i;
    }
    *w++ = '}', *w = 0;
    Json *j = json_parse(text, (size_t)(w - text), err);
    assert(j && j->type == JSON_OBJECT && j->n == (size_t)seen);
    for (int i = 0; i < seen; i++)
    {
      char want[8];
      snprintf(want, sizeof want, "k%d", order[i]);
      assert(!strcmp(j->key[i], want) && j->item[i]->type == JSON_INT && atoi(j->item[i]->s) == last[order[i]]);
    }
    json_free(j);
  }
  /* the work an object's keys cost grows as n log n, not n^2 (0.15.2: each key compared with every earlier one - one
     1 MB body of 80,000 keys held a core 67 s, a 32 MB one hours): 8x the keys, under 24x the time (n log n ~9.5x,
     n^2 64x) */
  {
    double took[2];
    const int ns[2] = {25000, 200000};
    for (int r = 0; r < 2; r++)
    {
      char *b = malloc((size_t)ns[r] * 16 + 16), *w = b;
      *w++ = '{';
      for (int i = 0; i < ns[r]; i++) w += sprintf(w, "%s\"k%07d\":0", i ? "," : "", i);
      *w++ = '}', *w = 0;
      struct timespec a, z;
      clock_gettime(CLOCK_MONOTONIC, &a);
      Json *j = json_parse(b, (size_t)(w - b), err);
      clock_gettime(CLOCK_MONOTONIC, &z);
      assert(j && j->n == (size_t)ns[r]);
      took[r] = (double)(z.tv_sec - a.tv_sec) + (double)(z.tv_nsec - a.tv_nsec) / 1e9;
      json_free(j), free(b);
    }
    printf("  an object's keys: %d in %.3f s, %d in %.3f s (%.1fx)\n", ns[0], took[0], ns[1], took[1], took[1] / took[0]);
    assert(took[1] < 24 * took[0] + 0.05);
  }
  printf("  invalid UTF-8 written as Python's replace reads it (%zu cases, 20000 random byte strings read back)\n",
         sizeof bytes / sizeof *bytes);
  printf("  %d inputs written back as python writes them, %d refused as it refuses them\n", good, bad);
  /* a tree's memory budget (json_parse_within, 0.16.0): every allocation counted - a conversation (a few long
     strings) within its body's bytes and the nodes', a body of tiny values (~65x its bytes) refused past the budget,
     saying so; a string's buffer its own bytes (0.16.0: the rest of the input each - a million short strings
     reserved terabytes of address space) */
  {
    const size_t n = 1u << 20;
    char *conv = malloc(n + 64), *tiny = malloc(2 * n + 8);
    size_t k = (size_t)snprintf(conv, 64, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
    memset(conv + k, 'x', n), k += n;
    k += (size_t)snprintf(conv + k, n + 64 - k, "\"}]}");
    char jerr[OSMOS_ERR] = "";
    size_t used = 0;
    Json *c = json_parse_within(conv, k, 2 * n, &used, jerr);
    assert(c && used >= n && used < n + 4096); /* (its one long string and a few nodes) */
    json_free(c);
    size_t t = 0;
    tiny[t++] = '[';
    for (size_t i = 0; i < n / 2; i++)
      tiny[t++] = '0', tiny[t++] = ',';
    tiny[t - 1] = ']';
    jerr[0] = 0;
    assert(!json_parse_within(tiny, t, 16 * n, &used, jerr) && strstr(jerr, "memory budget"));
    char many[8192];
    size_t m = 0;
    many[m++] = '[';
    for (int i = 0; i < 1000; i++)
      memcpy(many + m, "\"ab\",", 5), m += 5;
    many[m - 1] = ']';
    jerr[0] = 0;
    Json *s = json_parse_within(many, m, 1u << 20, &used, jerr);
    assert(s && s->n == 1000 && used < 200 * 1000); /* each string 3 bytes, not the input's rest */
    json_free(s);
    free(conv), free(tiny);
    printf("  a tree's budget: a 1 MiB conversation within it, a body of tiny values refused, a string its own bytes\n");
  }
  /* sort_keys on > 64 keys exercises the O(N log N) stable merge sort path in json_dump_with */
  {
    const int N = 150;
    char *in_s = malloc((size_t)N * 24 + 16), *w = in_s;
    assert(in_s);
    *w++ = '{';
    for (int i = 0; i < N; i++)
      w += sprintf(w, "%s\"k%03d\":%d", i ? "," : "", (i * 73 + 19) % N, i);
    *w++ = '}', *w = 0;
    Json *j = json_parse(in_s, (size_t)(w - in_s), err);
    assert(j && j->type == JSON_OBJECT && j->n == (size_t)N);
    JsonBuf b = {0};
    json_dump_with(&b, j, (JsonStyle){.sort_keys = true, .compact = true});
    assert(!b.oom && b.p);
    Json *sorted = json_parse(b.p, b.n, err);
    assert(sorted && sorted->type == JSON_OBJECT && sorted->n == (size_t)N);
    for (int i = 0; i < N; i++)
    {
      char want[16];
      snprintf(want, sizeof want, "k%03d", i);
      assert(strcmp(sorted->key[i], want) == 0);
    }
    json_free(sorted), free(b.p), json_free(j), free(in_s);
  }
  /* 0.31.3: json_parse_unique[_within], json_truthy, NULL/overflow guards, json_dump_with_branch, float binary search */
  {
    assert(!json_parse(NULL, 5, err) && err[0]);
    size_t used = 99;
    assert(!json_parse_within(NULL, 5, 1024, &used, err) && used == 0);
    assert(json_utf8_len(NULL, 5) == 0 && json_utf8_len((const unsigned char *)"a", 0) == 0);
    assert(!json_get(NULL, "a"));
    Json *u = json_parse_unique("{\"a\":1,\"b\":2}", 13, err);
    assert(u && u->n == 2 && !json_get(u, NULL));
    json_free(u);
    assert(!json_parse_unique("{\"a\":1,\"a\":2}", 13, err) && strstr(err, "duplicate"));
    assert(!json_parse_unique_within("{\"a\":1,\"b\":2}", 13, 16, &used, err) && strstr(err, "budget"));

    /* json_truthy across all types */
    const char *tr_s = "[null,false,true,0,1,0.0,-0.0,1.5,\"\",\"x\",[],[0],{},{\"a\":0}]";
    Json *tr = json_parse(tr_s, strlen(tr_s), err);
    assert(tr && tr->n == 14);
    const bool want_t[14] = {false, false, true, false, true, false, false, true, false, true, false, true, false, true};
    for (size_t i = 0; i < 14; i++)
      assert(json_truthy(tr->item[i]) == want_t[i]);
    assert(!json_truthy(NULL));
    json_free(tr);

    /* json_put NULL+0 (valid), NULL+nonzero (oom), SIZE_MAX overflow (oom) */
    JsonBuf jb = {0};
    json_put(&jb, NULL, 0);
    assert(!jb.oom && jb.n == 0 && jb.p && jb.p[0] == '\0');
    json_put(&jb, NULL, 3);
    assert(jb.oom);
    free(jb.p);
    jb = (JsonBuf){0};
    json_puts(&jb, "hi");
    json_put(&jb, "x", SIZE_MAX);
    assert(jb.oom && jb.n == 2);
    free(jb.p);

    /* json_dump_with_branch preserves original key order when defused key flips '<' -> '=' */
    Json *orig = json_parse("{\"<z\":1,\"=a\":2}", 15, err);
    Json *defu = json_parse("{\"=z\":1,\"=a\":2}", 15, err);
    assert(orig && defu);
    JsonBuf bo = {0}, bd = {0};
    json_dump_with_branch(&bo, orig, orig, (JsonStyle){true, true});
    json_dump_with_branch(&bd, defu, orig, (JsonStyle){true, true});
    assert(!bo.oom && !bd.oom && bo.n == bd.n && !strcmp(bo.p, "{\"<z\":1,\"=a\":2}") &&
           !strcmp(bd.p, "{\"=z\":1,\"=a\":2}"));
    free(bo.p), free(bd.p), json_free(orig), json_free(defu);

    /* float binary-search round-trip on boundary IEEE-754 values */
    const double fs[] = {0.0, -0.0, 0.1, 0.2, 0.1 + 0.2, 1.0 / 3.0, 1e-4, 1e-5, 1e15, 1e16, 1.7976931348623157e308,
                         2.2250738585072014e-308, 5e-324, 1.0, 2.0, 4.0, 1024.0, -123456.789012345};
    for (size_t i = 0; i < sizeof fs / sizeof *fs; i++)
    {
      const Json fv = {.type = JSON_FLOAT, .f = fs[i]};
      JsonBuf fb = {0};
      json_dump(&fb, &fv);
      assert(!fb.oom && fb.p);
      Json *rt = json_parse(fb.p, fb.n, err);
      assert(rt && rt->type == JSON_FLOAT && rt->f == fs[i]);
      json_free(rt), free(fb.p);
    }
    printf("  0.31.3: unique/within, truthy, NULL/overflow guards, branch sort, float binary-search round-trip ok\n");
  }
  /* 0.35.2: dedupe scratch allocation (>32 keys) must be charged against json_parse_within's budget */
  {
    enum { N = 64 };
    char big[2048], *w = big;
    *w++ = '{';
    for (int i = 0; i < N; i++)
      w += sprintf(w, "%s\"k%02d\":1", i ? "," : "", i);
    *w++ = '}', *w = 0;
    const size_t len = (size_t)(w - big);
    /* bare tree bytes: root Json + 64*(value Json + 4B key + 2B int) + 64*(ptr+ptr+size_t) */
    const size_t bare =
        sizeof(Json) + N * (sizeof(Json) + 4u + 2u) + N * (sizeof(Json *) + sizeof(char *) + sizeof(size_t));
    size_t used = 0;
    /* budget = bare + 64 bytes: fits the tree, must fail dedupe's 2*N*sizeof(size_t) = 1024B sort buffer */
    Json *tight = json_parse_within(big, len, bare + 64u, &used, err);
    assert(!tight && strstr(err, "memory budget"));
    /* with generous budget it succeeds */
    Json *ok = json_parse_within(big, len, bare + 4096u, &used, err);
    assert(ok && ok->n == N);
    json_free(ok);
  }
  printf("[test_json] ok\n");
  return 0;
}
