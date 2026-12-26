/* osmos-serve's GEN line, parsed whole (osmos/serve/gen.h; 0.16.0: each number read as its prefix - "12x" as 12, an
   id of -5 a huge index, 99999999999 wrapped): every number its field's whole - digits to its end, no sign where none
   belongs, within its range - a float finite; anything else refused, saying which */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/serve/gen.h"

static bool parses(const char *text, Gen *g, char *why)
{
  char line[4096];
  snprintf(line, sizeof line, "%s", text);
  gen_free(g);
  return gen_parse(line, g, why, 256);
}

int main(void)
{
  printf("[test_gen] start\n");
  Gen g = {0};
  char why[256] = "";
  assert(parses("GEN 16 rid=7 spec=1 mark=3 temp=0.7 top_p=0.9 top_k=40 min_p=0.005 seed=42 1,2,3", &g, why));
  assert(g.max_new == 16 && g.rid == 7 && g.has_rid && g.spec == 1 && g.mark == 3 && g.n == 3 && g.ids[2] == 3);
  assert(g.samp.top_k == 40 && g.samp.seed == 42 && g.samp.temperature > 0.69f && g.samp.top_p < 0.91f &&
         g.samp.min_p > 0.0049f && g.samp.min_p < 0.0051f);
  assert(parses("GEN 4 min_p=0 0", &g, why) && g.samp.min_p == 0.0f);
  assert(parses("GEN 4 min_p=1 0", &g, why) && g.samp.min_p == 1.0f);
  assert(parses("GEN 4 0", &g, why) && g.n == 1 && g.ids[0] == 0 && g.spec == -1 && g.samp.min_p == 0.0f);
  const char *bad[] = {
      "GEN 12x 1",          "GEN -1 1",          "GEN 4 1,2x,3",     "GEN 4 1,-5",        "GEN 4 1,,2",
      "GEN 4 1,2,",         "GEN 4 99999999999", "GEN 4 2147483648", "GEN 4 spec=2 1",    "GEN 4 spec=1x 1",
      "GEN 4 rid=7z 1",     "GEN 4 mark=-1 1",   "GEN 4 temp=nan 1", "GEN 4 temp=1e40 1", "GEN 4 temp=0.5x 1",
      "GEN 4 top_p=0 1",    "GEN 4 top_k=4294967296 1",                "GEN 4 seed=18446744073709551616 1",
      "GEN 4 min_p=1.1 1",  "GEN 4 min_p=-0.1 1",  "GEN 4 min_p=nan 1", "GEN 4 min_p=0.1 min_p=0.2 1",
      "GEN 4 seed=-3 1",    "GEN 4",             "GEN",              "GEN 4 foo=1 1",     "GEN 4 1 2",
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
  {
    why[0] = 0;
    const bool ok = parses(bad[i], &g, why);
    if (ok)
      fprintf(stderr, "  taken: %s\n", bad[i]);
    assert(!ok && why[0]);
  }
  long long rid = 0;
  assert(gen_rid("17", &rid) && rid == 17 && !gen_rid("17x", &rid) && !gen_rid("", &rid) && !gen_rid("-1", &rid));
  /* 0.25.0: invalid rid= must leave has_rid false; valid rid= before a later failure must preserve has_rid + rid */
  assert(!parses("GEN 4 rid=7z 1", &g, why) && !g.has_rid);
  assert(!parses("GEN 4 rid=7 temp=1e-45 1", &g, why) && g.has_rid && g.rid == 7);
  assert(!parses("GEN 4 rid=9 foo=1 1", &g, why) && g.has_rid && g.rid == 9);
  /* 0.27.1 (S2): valid rid= AFTER an early field error must still populate has_rid + rid so framed ERR carries rid */
  assert(!parses("GEN 4 spec=2 rid=11 1", &g, why) && g.has_rid && g.rid == 11);
  assert(!parses("GEN bad rid=12 1", &g, why) && g.has_rid && g.rid == 12);
  assert(!parses("GEN 4 foo=1 rid=13 1", &g, why) && g.has_rid && g.rid == 13);
  /* 0.27.1: a line refused unparsed (too long, a NUL) - its rid= read from its bytes as they are; a CR before any
     rid= (or none at all) ends the scan, never spins it (the reader's thread held: alarm fails the test) */
  alarm(5);
  {
    static const char nul[] = "GEN 5 rid=21 1,2\0x", cr[] = "GEN 5 1,2\r\0x\r", cr_rid[] = "GEN 5\r rid=22 1",
                      rid_cr[] = "GEN 5 rid=23\r 1", none[] = "GEN 5 1,2,3,4,5";
    assert(gen_line_rid(nul, sizeof nul - 1, &rid) && rid == 21);
    assert(!gen_line_rid(cr, sizeof cr - 1, &rid));
    assert(!gen_line_rid(cr_rid, sizeof cr_rid - 1, &rid));
    assert(gen_line_rid(rid_cr, sizeof rid_cr - 1, &rid) && rid == 23);
    assert(!gen_line_rid(none, sizeof none - 1, &rid));
    assert(!gen_line_rid("STOP 7", 6, &rid) && !gen_line_rid(NULL, 0, &rid));
  }
  alarm(0);
  gen_free(&g);
  printf("  a GEN's every number whole: %zu malformed lines refused, each saying why\n", sizeof bad / sizeof *bad);

  /* img=: each image's first row and its hash; its rows the prompt's placeholder made its keys (gen_keys) - negative,
     the hash's and the row's, so two images of one size never share a prefix and one image always does */
  assert(parses("GEN 4 rid=3 img=2:00000000000000ff,7:0123456789abcdef 1,5,9,9,9,9,6,9,9,2", &g, why));
  assert(g.n_img == 2 && g.img[0].at == 2 && g.img[0].hash == 0xff && g.img[1].at == 7 &&
         g.img[1].hash == 0x0123456789abcdefull);
  g.img[0].im.rows = 4, g.img[1].im.rows = 2; /* (osmos-serve's: the rows of the images IMG gave) */
  assert(gen_keys(&g, why, sizeof why) && g.img[0].pad == 9 && g.img[1].pad == 9);
  assert(g.ids[0] == 1 && g.ids[1] == 5 && g.ids[6] == 6 && g.ids[9] == 2);
  for (uint32_t r = 0; r < 4; r++)
    assert(g.ids[2 + r] == gen_key(0xff, r) && g.ids[2 + r] < 0);
  assert(g.ids[7] == gen_key(0x0123456789abcdefull, 0) && g.ids[7] != gen_key(0xff, 0) && g.ids[8] != g.ids[7]);
  int distinct = 0; /* one row of 4096 images apart: every key its own (a 31-bit key, the 64-bit hash mixed in) */
  for (uint64_t a = 0; a < 4096; a++)
    distinct += gen_key(a * 0x9e3779b97f4a7c15ull, 0) != gen_key((a + 1) * 0x9e3779b97f4a7c15ull, 0);
  assert(distinct == 4096);
  const char *bad_img[] = {"GEN 4 img=2:ff 1,9,9", "GEN 4 img=x:00000000000000ff 1,9,9",
                           "GEN 4 img=2:00000000000000fg 1,9,9", "GEN 4 img=2 1,9,9", "GEN 4 img=2:00000000000000FF 1,9",
                           "GEN 4 img=1:00000000000000ff img=1:00000000000000ff 1,9"};
  for (size_t i = 0; i < sizeof bad_img / sizeof *bad_img; i++)
    assert(!parses(bad_img[i], &g, why) && why[0]);
  char many[64 * 24 + 64] = "GEN 4 img=";
  for (int i = 0; i <= GEN_IMAGES_MAX; i++)
    snprintf(many + strlen(many), sizeof many - strlen(many), "%s%d:00000000000000ff", i ? "," : "", i);
  snprintf(many + strlen(many), sizeof many - strlen(many), " 1");
  assert(!parses(many, &g, why));
  const struct
  {
    const char *line;
    uint32_t rows[2];
  } keyless[] = {{"GEN 4 img=1:00000000000000ff 1,9,9,2", {3, 0}},                   /* past the prompt */
                 {"GEN 4 img=1:00000000000000ff,2:00000000000000ee 1,9,9,9", {2, 1}}, /* over each other */
                 {"GEN 4 img=1:00000000000000ff 1,9,8,2", {2, 0}}};                  /* rows two tokens */
  for (size_t i = 0; i < sizeof keyless / sizeof *keyless; i++)
  {
    assert(parses(keyless[i].line, &g, why));
    for (uint32_t k = 0; k < g.n_img; k++)
      g.img[k].im.rows = keyless[i].rows[k];
    why[0] = 0;
    assert(!gen_keys(&g, why, sizeof why) && why[0]);
  }
  /* 0.29.0 (S1, S9): exact-length prefix check (no OOB read past line+3), duplicate keys, strict float, IMG rid, >512B rid */
  {
    gen_free(&g);
    char *short_buf = malloc(4);
    assert(short_buf);
    memcpy(short_buf, "GEN", 4);
    assert(!gen_parse(short_buf, &g, why, sizeof why) && why[0]);
    free(short_buf);
    assert(!parses("FOO 4 1", &g, why));
    assert(!parses("GEN 4 spec=0 spec=1 1", &g, why));
    assert(parses("GEN 4 cache=0 1,2", &g, why) && g.no_cache);
    assert(parses("GEN 4 cache=1 1,2", &g, why) && !g.no_cache);
    assert(!parses("GEN 4 cache=2 1,2", &g, why));
    assert(!parses("GEN 4 cache=0 cache=1 1,2", &g, why));
    assert(!parses("GEN 4 rid=5 rid=6 1", &g, why) && g.has_rid && g.rid == 5);
    assert(!parses("GEN 4 rid=5 rid=bad 1", &g, why) && g.has_rid && g.rid == 5);
    assert(!parses("GEN 4 temp=0.5 temp=0.7 1", &g, why));
    assert(!parses("GEN 4 temp=0x1p0 1", &g, why));
    assert(!parses("GEN 4 temp=+0.5 1", &g, why));
    assert(!parses("GEN 4 temp=-0.0 1", &g, why));
    assert(!parses("GEN 4 1 rid=14", &g, why) && g.has_rid && g.rid == 14);
    static const char img_rid[] = "IMG rid=29 0123456789abcdef /tmp/pic.png\0junk";
    assert(gen_line_rid(img_rid, sizeof img_rid - 1, &rid) && rid == 29);
    char long_gen[2048] = "GEN 4 img=";
    for (int i = 0; i < 30; i++)
      snprintf(long_gen + strlen(long_gen), sizeof long_gen - strlen(long_gen), "%s%d:0123456789abcdef", i ? "," : "", i);
    snprintf(long_gen + strlen(long_gen), sizeof long_gen - strlen(long_gen), " rid=77 1,2,3");
    assert(strlen(long_gen) > 512);
    assert(gen_line_rid(long_gen, strlen(long_gen), &rid) && rid == 77);
  }
  gen_free(&g);
  /* 0.31.3: shared img_parse (moved from tools/serve/multi.c) */
  {
    ImgCmd ic;
    char l1[] = "IMG rid=7 0123456789abcdef /tmp/my photo.png";
    assert(img_parse(l1, &ic, why, sizeof why));
    assert(ic.has_rid && ic.rid == 7 && ic.hash == 0x0123456789abcdefull && !strcmp(ic.hash_hex, "0123456789abcdef") &&
           !strcmp(ic.path, "/tmp/my photo.png"));

    char l2[] = "IMG 00000000000000ff   /tmp/a b/c.jpg";
    assert(img_parse(l2, &ic, why, sizeof why));
    assert(!ic.has_rid && ic.rid == -1 && ic.hash == 0xffull && !strcmp(ic.path, "/tmp/a b/c.jpg"));

    assert(!img_parse(NULL, &ic, why, sizeof why) && why[0]);
    char bad1[] = "IMG rid=bad 0123456789abcdef /tmp/x";
    assert(!img_parse(bad1, &ic, why, sizeof why) && !ic.has_rid && why[0]);
    /* valid rid= preserved on late errors so framed mode emits ERR <rid> */
    char bad2[] = "IMG rid=9 0123456789abcdef";
    assert(!img_parse(bad2, &ic, why, sizeof why) && ic.has_rid && ic.rid == 9 && why[0]);
    char bad3[] = "IMG rid=10 0123456789abcdef   ";
    assert(!img_parse(bad3, &ic, why, sizeof why) && ic.has_rid && ic.rid == 10 && why[0]);
    char bad4[] = "IMG rid=11 0123456789ABCDEF /tmp/x";
    assert(!img_parse(bad4, &ic, why, sizeof why) && ic.has_rid && ic.rid == 11 && why[0]);
    char bad5[] = "IMG rid=12 0123456789abcde /tmp/x";
    assert(!img_parse(bad5, &ic, why, sizeof why) && ic.has_rid && ic.rid == 12 && why[0]);
  }
  printf("  img=: images' rows and hashes read, their rows keyed by image and row; %zu malformed and %zu misplaced "
         "refused; img_parse ok\n",
         sizeof bad_img / sizeof *bad_img + 1, sizeof keyless / sizeof *keyless);
  /* thinking budget keys */
  {
    assert(parses("GEN 32 rid=4 think_budget=16 think_close=99 think_force=99 1,2", &g, why));
    assert(g.think_budget == 16 && g.think_close == 99 && g.n_think_force == 1 && g.think_force[0] == 99 &&
           g.n_think_open == 0 && g.think_ban == -1 && !g.think_multi && g.n_think_force2 == 0);
    assert(parses("GEN 64 rid=5 think_budget=8 think_close=200007 think_force=200007,200022,140680,328 "
                  "think_open=328,19669,200023 think_ban=19669 think_multi=1 "
                  "think_force2=200007,200022,140680,328,76976,200023 1,2,3",
                  &g, why));
    assert(g.think_budget == 8 && g.think_close == 200007 && g.n_think_force == 4 && g.think_force[3] == 328 &&
           g.n_think_open == 3 && g.think_open[1] == 19669 && g.think_ban == 19669 && g.think_multi &&
           g.n_think_force2 == 6 && g.think_force2[4] == 76976);
    const char *bad_think[] = {
        "GEN 32 think_budget=0 think_close=99 think_force=99 1",
        "GEN 32 think_budget=8 1",
        "GEN 32 think_budget=8 think_close=99 1",
        "GEN 32 think_budget=8 think_force=99 1",
        "GEN 32 think_close=99 think_force=99 1",
        "GEN 32 think_budget=8 think_close=99 think_force=99 think_multi=1 1",
        "GEN 32 think_budget=8 think_close=99 think_force=99 think_multi=1 think_force2=99 1",
        "GEN 32 think_budget=8 think_close=99 think_force=99 think_force2=99 1",
        "GEN 32 think_budget=8 think_close=99 think_force=99 think_multi=2 1",
        "GEN 32 think_budget=8 think_close=99 think_force= 1",
        "GEN 32 think_budget=8 think_close=99 think_force=1,2, 1",
        "GEN 32 think_budget=8 think_close=99 think_force=1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17 1",
        "GEN 32 think_budget=8 think_close=99 think_force=99 think_budget=9 1",
        "GEN 32 think_budget=8 think_close=99 think_force=99 think_ban=-1 1",
    };
    for (size_t i = 0; i < sizeof bad_think / sizeof *bad_think; i++)
      assert(!parses(bad_think[i], &g, why) && why[0]);
    gen_free(&g);
    printf("  think_*: budget/open/close/force/ban/multi/force2 parsed & %zu malformed refused ok\n",
           sizeof bad_think / sizeof *bad_think);
  }
  printf("[test_gen] ok\n");
  return 0;
}
