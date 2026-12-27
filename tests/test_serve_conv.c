/* pure-host tests for tools/serve/conv.c state machine (0.25.0):
   - osmos_reads_apart bit-exactness when prompt.n == 0 (user-point at n == user.n + 1, mark == n - 1 swap, n == 1,
     failed prompt mark save)
   - conv_set_aside never saves decoded-math states and checks slots_keeps before go_back
   - conv_continue checks slots_find(..., beyond) past a shorter local prefix and handles failed go_back cleanly
   - every point a prompt keeps holds the drafter's full window (ds4's rule: [max(0, pos - W), pos) seeded) */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/run/engine.h"
#include "osmos/run/gpu.h"
#include "osmos/serve/slots.h"

/* mock engine/sequence state */
struct Osmos
{
  bool apart;
  bool can_mark_back;
  uint32_t block;
};

struct OsmosSeq
{
  Osmos *e;
  int32_t pos;
  int32_t prompt_end;
  bool decoded_math;
  bool seeded;
  int32_t dlo, dhi; /* the drafter's seeded rows, contiguous (ds4's drafter_seed) */
  int32_t dec_from; /* the first position not skipped (ds4's decoder skip, g_skip its reach) */
};

static int32_t g_window = 0;            /* the drafter's window the mock checks a point against (sv.window) */
static int g_marks = 0, g_marks_full = 0; /* points saved; of them, with the full window seeded */

static int32_t g_skip = 0; /* the decoder skip's reach before a prompt's end (0: none) */

static bool g_fail_mark_save = false;
static bool g_fail_mark_load = false;
static int g_mark_load_calls = 0;
static int g_save_calls = 0;

bool gpu_alive(void) { return true; }
bool osmos_reads_apart(const Osmos *e) { return e && e->apart; }
bool osmos_can_mark_back(const Osmos *e) { return e && e->can_mark_back; }
uint32_t osmos_block(const Osmos *e) { return e ? e->block : 0; }

bool osmos_sample_batch(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, uint64_t pos0, int32_t *ids,
                        char err[OSMOS_ERR])
{
  (void)e, (void)row0, (void)s, (void)pos0, (void)err;
  for (uint32_t i = 0; i < rows; i++)
    ids[i] = 1;
  return true;
}

bool osmos_sample_rows(Osmos *e, uint32_t row0, uint32_t rows, const OsmosSampling *s, const uint64_t *seeds,
                       const uint64_t *pos, int32_t *ids, char err[OSMOS_ERR])
{
  (void)e, (void)row0, (void)s, (void)seeds, (void)pos, (void)err;
  for (uint32_t i = 0; i < rows; i++)
    ids[i] = 1;
  return true;
}

bool osmos_sample_except(Osmos *e, uint32_t row, const OsmosSampling *s, uint64_t position, const int32_t *except,
                         uint32_t n, int32_t *id, char err[OSMOS_ERR])
{
  (void)e, (void)row, (void)s, (void)position, (void)except, (void)n, (void)err;
  *id = 2;
  return true;
}

OsmosSeq *oseq_create(Osmos *e, char err[OSMOS_ERR])
{
  (void)err;
  OsmosSeq *s = calloc(1, sizeof *s);
  if (s)
    s->e = e;
  return s;
}

void oseq_destroy(OsmosSeq *s) { free(s); }

bool oseq_reset(OsmosSeq *s, char err[OSMOS_ERR])
{
  (void)err;
  s->pos = 0, s->prompt_end = 0, s->decoded_math = false, s->seeded = false, s->dlo = 0, s->dhi = 0;
  s->dec_from = 0;
  return true;
}

bool oseq_prompt(OsmosSeq *s, uint32_t end)
{
  if ((int32_t)end <= s->pos || (s->dec_from && s->dec_from + g_skip > (int32_t)end))
    return false;
  s->prompt_end = (int32_t)end;
  return true;
}

bool oseq_rollback(OsmosSeq *s, uint32_t n)
{
  if (n > (uint32_t)s->pos)
    return false;
  s->pos -= (int32_t)n;
  return true;
}

static uint32_t g_reach = 0;

uint32_t oseq_reach(const OsmosSeq *s)
{
  (void)s;
  return g_reach;
}

int32_t oseq_position(const OsmosSeq *s) { return s ? s->pos : -1; }
uint64_t oseq_state_bytes(const OsmosSeq *s) { return (void)s, sizeof(int32_t) * 3; }
uint64_t oseq_mark_bytes(const OsmosSeq *s) { return (void)s, sizeof(int32_t) * 3; }
uint64_t oseq_mark_bytes_back(const OsmosSeq *s, uint32_t back) { return (void)back, oseq_mark_bytes(s); }

bool oseq_mark_save(const OsmosSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (g_fail_mark_save)
    return osmos_fail(err, "injected mark save fail");
  assert(bytes == sizeof(int32_t) * 3);
  int32_t v[3] = {s->pos, s->decoded_math ? 1 : 0, s->dec_from};
  memcpy(out, v, sizeof v);
  const int32_t need_lo = s->pos > g_window ? s->pos - g_window : 0;
  g_marks++, g_marks_full += s->dlo <= need_lo && s->dhi >= s->pos;
  return true;
}

bool oseq_mark_save_back(const OsmosSeq *s, uint32_t back, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!back)
    return oseq_mark_save(s, out, bytes, err);
  if (g_fail_mark_save)
    return osmos_fail(err, "injected mark save fail");
  assert(s && s->e && s->e->can_mark_back && (int32_t)back < s->pos);
  assert(bytes == sizeof(int32_t) * 3);
  const int32_t pos = s->pos - (int32_t)back;
  int32_t v[3] = {pos, s->decoded_math ? 1 : 0, s->dec_from};
  memcpy(out, v, sizeof v);
  const int32_t need_lo = pos > g_window ? pos - g_window : 0;
  g_marks++, g_marks_full += s->dlo <= need_lo && s->dhi == pos;
  return true;
}

bool oseq_mark_load(OsmosSeq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  g_mark_load_calls++;
  if (g_fail_mark_load)
    return osmos_fail(err, "injected mark load fail");
  assert(bytes == sizeof(int32_t) * 3);
  int32_t v[3];
  memcpy(v, in, sizeof v);
  s->pos = v[0], s->decoded_math = v[1] != 0, s->dec_from = v[2];
  return true;
}

static int32_t g_save_pos, g_save_end; /* the last whole state saved in RAM: where, and its prompt's end then */
static bool g_save_seeded;             /* whether the last whole state saved had its full drafter window seeded */

bool oseq_save(const OsmosSeq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  (void)err;
  g_save_calls++;
  g_save_pos = s->pos, g_save_end = s->prompt_end;
  const int32_t need_lo = s->pos > g_window ? s->pos - g_window : 0;
  g_save_seeded = s->dlo <= need_lo && s->dhi >= s->pos;
  assert(bytes == sizeof(int32_t) * 3);
  int32_t v[3] = {s->pos, s->decoded_math ? 1 : 0, s->dec_from};
  memcpy(out, v, sizeof v);
  return true;
}

bool oseq_save_to(const OsmosSeq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  (void)err;
  g_save_calls++;
  int32_t v[3] = {s->pos, s->decoded_math ? 1 : 0, s->dec_from};
  return sink(ctx, v, sizeof v);
}

bool oseq_load_from(OsmosSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  (void)err;
  assert(bytes == sizeof(int32_t) * 3);
  int32_t v[3];
  if (!src(ctx, v, sizeof v))
    return false;
  s->pos = v[0], s->decoded_math = v[1] != 0, s->dec_from = v[2];
  return true;
}

static uint32_t g_plain_reads;

bool osmos_read(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, char err[OSMOS_ERR])
{
  (void)tokens, (void)err;
  assert(n > 0 && seqs != NULL);
  for (uint32_t i = 0; i < n; i++)
  {
    assert(seqs[i] != NULL);
    assert(!(e->apart && seqs[i]->decoded_math)); /* reading on top of decoded_math when reads_apart is a determinism bug */
    if (g_skip && seqs[i]->pos + g_skip < seqs[i]->prompt_end)
      seqs[i]->dec_from = seqs[i]->pos + 1;
    seqs[i]->pos++;
  }
  g_plain_reads++;
  return true;
}

/* the last spans' read (osmos_read_spans): its tokens and spans, for the image test (10) */
static int32_t g_toks[64];
static OsmosSpan g_sp[8];
static uint32_t g_n_sp, g_reads;

bool osmos_read_spans(Osmos *e, OsmosSeq *const *seqs, const int32_t *tokens, uint32_t n, const OsmosSpan *spans,
                      uint32_t n_spans, char err[OSMOS_ERR])
{
  (void)e, (void)err;
  assert(n <= 64 && n_spans <= 8);
  memcpy(g_toks, tokens, n * sizeof *tokens), memcpy(g_sp, spans, n_spans * sizeof *spans);
  g_n_sp = n_spans, g_reads++;
  seqs[0]->pos += (int32_t)n;
  return true;
}

bool oseq_seed(OsmosSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  (void)err;
  s->seeded = true;
  if (s->dhi >= from && s->dlo <= from)
    s->dhi = to > s->dhi ? to : s->dhi;
  else
    s->dlo = from, s->dhi = to;
  if (g_window && s->dhi - s->dlo > g_window)
    s->dlo = s->dhi - g_window;
  return true;
}

bool oseq_seed_all(OsmosSeq *const *s, const int32_t *from, const int32_t *to, uint32_t n, char err[OSMOS_ERR])
{
  for (uint32_t i = 0; i < n; i++)
    if (!oseq_seed(s[i], from[i], to[i], err))
      return false;
  return true;
}

#include "../tools/serve/proto.c"
#include "../tools/serve/conv.c"
#include "../tools/serve/conv_read.c"

#define G(p) (&(Gen){.ids = (int32_t *)(p)}) /* a prompt of tokens alone */

static void append_decoded(Conv *c, int32_t tok)
{
  c->s->pos++;
  c->s->decoded_math = true;
  assert(ids_push(&c->held, tok));
}

int main(void)
{
  printf("[test_serve_conv] start\n");
  char err[OSMOS_ERR] = "";
  Osmos eng = {.apart = true, .block = 0};
  SlotsOptions so = {NULL, 4, 1 << 20, 0, 16, 0, 42, false};
  Slots *sl = slots_create(&so, err);
  assert(sl);
  Server sv = {.e = &eng, .slots = sl, .max_tokens = 64, .max_ctx = 4096};
  Conv c;
  assert(conv_create(&c, &sv));

  /* 1) mark == n - 1 == c.prompt.n swap must NOT wipe prompt point */
  int32_t p1[10];
  for (int i = 0; i < 10; i++)
    p1[i] = 100 + i;
  uint32_t row = 0;
  assert(conv_continue(&c, &sv, p1, 10));
  assert(conv_read(&c, &sv, G(p1), 10, 10, 0, false, &row));
  assert(c.prompt.n == 9);
  /* Turn 2 with mark == 9 == n - 1 == c.prompt.n (n = 10) */
  int32_t p2[10];
  memcpy(p2, p1, sizeof p1);
  p2[9] = 999;
  assert(conv_continue(&c, &sv, p2, 10));
  assert(c.held.n == 9);
  assert(conv_read(&c, &sv, G(p2), 1, 10, 9, false, &row));
  assert(c.prompt.n == 9);

  /* 2) user-point reuse at n == user.n + 1 must still keep prompt point and never continue on decoded math */
  assert(conv_restart(&c, &sv));
  int32_t u1[20];
  for (int i = 0; i < 20; i++)
    u1[i] = 200 + i;
  assert(conv_continue(&c, &sv, u1, 20));
  assert(conv_read(&c, &sv, G(u1), 20, 20, 10, false, &row));
  assert(c.user.n == 10 && c.prompt.n == 19);
  /* Next prompt diverges at token 10 with length 11 (n == user.n + 1) */
  int32_t u2[11];
  memcpy(u2, u1, 10 * sizeof(int32_t));
  u2[10] = 777;
  assert(conv_continue(&c, &sv, u2, 11));
  assert(c.held.n == 10 && c.prompt.n == 0);
  assert(conv_read(&c, &sv, G(u2), 1, 11, 0, false, &row));
  append_decoded(&c, 888);
  assert(c.s->decoded_math);
  int32_t u3[14];
  memcpy(u3, u2, 11 * sizeof(int32_t));
  u3[11] = 888, u3[12] = 889, u3[13] = 890;
  assert(conv_continue(&c, &sv, u3, 14));
  assert(!c.s->decoded_math);

  /* 3) n == 1 prompt + decoded tokens: osmos_reads_apart must restart instead of continuing on decoded_math */
  assert(conv_restart(&c, &sv));
  int32_t s1[1] = {42};
  assert(conv_continue(&c, &sv, s1, 1));
  assert(conv_read(&c, &sv, G(s1), 1, 1, 0, false, &row));
  append_decoded(&c, 43);
  int32_t s2[3] = {42, 43, 44};
  assert(conv_continue(&c, &sv, s2, 3));
  assert(!c.s->decoded_math && c.held.n == 0);

  /* 4) failed prompt mark save + decoded tokens: must fail closed (restart) on next turn AND never save to slots */
  assert(conv_restart(&c, &sv));
  int32_t f1[32];
  for (int i = 0; i < 32; i++)
    f1[i] = 300 + i;
  g_fail_mark_save = true;
  assert(conv_continue(&c, &sv, f1, 32));
  assert(conv_read(&c, &sv, G(f1), 32, 32, 0, false, &row));
  g_fail_mark_save = false;
  assert(c.prompt.n == 0);
  append_decoded(&c, 900);
  conv_set_aside(&c, &sv);
  assert(slots_in_ram(sl) == 0);
  int32_t f2[34];
  memcpy(f2, f1, 32 * sizeof(int32_t));
  f2[32] = 900, f2[33] = 901;
  assert(conv_continue(&c, &sv, f2, 34));
  assert(!c.s->decoded_math && c.held.n == 0);

  /* 5) conv_set_aside below slot-min must NOT call oseq_mark_load (go_back) */
  assert(conv_restart(&c, &sv));
  int32_t tiny[8];
  for (int i = 0; i < 8; i++)
    tiny[i] = 400 + i;
  assert(conv_continue(&c, &sv, tiny, 8));
  assert(conv_read(&c, &sv, G(tiny), 8, 8, 0, false, &row));
  append_decoded(&c, 499);
  g_mark_load_calls = 0;
  conv_set_aside(&c, &sv);
  assert(g_mark_load_calls == 0);

  /* 6) conv_continue with shorter local prefix must take strictly longer prefix from slots */
  assert(conv_restart(&c, &sv));
  int32_t longp[40];
  for (int i = 0; i < 40; i++)
    longp[i] = 500 + i;
  assert(conv_continue(&c, &sv, longp, 40));
  assert(conv_read(&c, &sv, G(longp), 40, 40, 0, false, &row));
  conv_set_aside(&c, &sv);
  assert(slots_in_ram(sl) == 1);
  /* Now lane holds only a 10-token shared prefix of longp */
  assert(conv_restart(&c, &sv));
  assert(conv_continue(&c, &sv, longp, 11));
  assert(conv_read(&c, &sv, G(longp), 11, 11, 0, false, &row));
  assert(c.prompt.n == 10);
  /* Next request wants longp[0..40]: should take the 39-token slot instead of stopping at local 10! */
  int32_t longp2[42];
  memcpy(longp2, longp, 40 * sizeof(int32_t));
  longp2[40] = 600, longp2[41] = 601;
  assert(conv_continue(&c, &sv, longp2, 42));
  assert(c.held.n == 39 && !strcmp(c.via, "slot"));

  /* 7) failed go_back must NOT misreport via as "prompt-point" and should fall back to slots/none */
  assert(conv_restart(&c, &sv));
  int32_t gb[24];
  for (int i = 0; i < 24; i++)
    gb[i] = 700 + i;
  assert(conv_continue(&c, &sv, gb, 24));
  assert(conv_read(&c, &sv, G(gb), 24, 24, 0, false, &row));
  int32_t gb2[24];
  memcpy(gb2, gb, 23 * sizeof(int32_t));
  gb2[23] = 799;
  g_fail_mark_load = true;
  assert(conv_continue(&c, &sv, gb2, 24));
  g_fail_mark_load = false;
  assert(c.held.n == 0 && !strcmp(c.via, "none"));

  /* 8) spec=0 on a drafter-enabled server MUST still save to slots and reuse on spec=1 (round.c gates drafting on
        oseq_draft_ready rather than discarding cached KV prefixes) */
  sv.window = 128;
  eng.block = 8;
  assert(conv_restart(&c, &sv));
  int32_t sp1[50];
  for (int i = 0; i < 50; i++)
    sp1[i] = 800 + i;
  assert(conv_continue(&c, &sv, sp1, 50));
  assert(conv_read(&c, &sv, G(sp1), 50, 50, 0, false, &row));
  conv_set_aside(&c, &sv);
  assert(slots_in_ram(sl) >= 1);
  assert(conv_restart(&c, &sv));
  int32_t sp2[60];
  memcpy(sp2, sp1, 50 * sizeof(int32_t));
  for (int i = 50; i < 60; i++)
    sp2[i] = 800 + i;
  assert(conv_continue(&c, &sv, sp2, 60));
  assert(c.held.n == 49 && !strcmp(c.via, "slot"));
  assert(conv_read(&c, &sv, G(sp2), 11, 60, 0, true, &row));
  assert(c.s->seeded);
  append_decoded(&c, 999);
  int32_t sp3[65];
  memcpy(sp3, sp2, 60 * sizeof(int32_t));
  for (int i = 60; i < 65; i++)
    sp3[i] = 800 + i;
  assert(conv_continue(&c, &sv, sp3, 65));
  assert(c.held.n == 59 && !c.s->decoded_math);

  /* 9) a seeded prompt longer than the drafter's window: its prompt point (n - 1) and its user point (mark) each hold
        the window before them - a later turn reused from either drafts at once, not after up to W more tokens */
  const uint32_t W = 128, N9 = 3 * W, M9 = 2 * W;
  int32_t lp[3 * 128];
  for (uint32_t i = 0; i < N9; i++)
    lp[i] = 2000 + (int32_t)i;
  g_window = (int32_t)W;
  for (int with_mark = 0; with_mark < 2; with_mark++)
  {
    assert(conv_restart(&c, &sv));
    assert(conv_continue(&c, &sv, lp, N9));
    g_marks = 0, g_marks_full = 0;
    assert(conv_read(&c, &sv, G(lp), N9, N9, with_mark ? M9 : 0, true, &row));
    assert(g_marks == 1 + with_mark && g_marks_full == g_marks);
  }
  g_window = 0;

  /* 10) 0.27.1 (S6): osmos_reads_apart back_to_prompt must report via="prompt-point"/"user-point", not "held" */
  assert(conv_restart(&c, &sv));
  int32_t vp[20];
  for (int i = 0; i < 20; i++)
    vp[i] = 3000 + i;
  assert(conv_continue(&c, &sv, vp, 20));
  assert(conv_read(&c, &sv, G(vp), 20, 20, 10, false, &row));
  append_decoded(&c, 3999);
  int32_t vp2[25];
  memcpy(vp2, vp, 20 * sizeof(int32_t));
  for (int i = 20; i < 25; i++)
    vp2[i] = 3999 + i - 20;
  assert(conv_continue(&c, &sv, vp2, 25));
  assert(c.held.n == 19 && !strcmp(c.via, "prompt-point"));
  /* Same with prompt.n cleared (user-point fallback): via must be "user-point" */
  assert(conv_read(&c, &sv, G(vp2), 6, 25, 10, false, &row));
  append_decoded(&c, 4999);
  c.prompt.n = 0;
  int32_t vp3[28];
  memcpy(vp3, vp2, 25 * sizeof(int32_t));
  vp3[25] = 4999, vp3[26] = 5000, vp3[27] = 5001;
  assert(conv_continue(&c, &sv, vp3, 28));
  assert(c.held.n == 10 && !strcmp(c.via, "user-point"));

  /* 11) 0.27.1 (S5): conv_continue must pin matched disk slot so conv_set_aside cannot self-evict it */
  char sdir[] = "/tmp/osmos-test-conv-pin-XXXXXX";
  assert(mkdtemp(sdir));
  const uint64_t sb = oseq_state_bytes(c.s);
  SlotsOptions dso = {sdir, 1, 0, (double)sb / (double)(1ull << 30), 16, 0, 77, false};
  Slots *dsl = slots_create(&dso, err);
  assert(dsl);
  Server dsv = {.e = &eng, .slots = dsl, .max_tokens = 64, .max_ctx = 4096};
  Conv dc;
  assert(conv_create(&dc, &dsv));
  int32_t da[30], db[30];
  for (int i = 0; i < 30; i++)
    da[i] = 6000 + i, db[i] = 7000 + i;
  assert(conv_continue(&dc, &dsv, da, 30));
  assert(conv_read(&dc, &dsv, G(da), 30, 30, 0, false, &row));
  conv_set_aside(&dc, &dsv);
  assert(slots_in_dir(dsl) == 1);
  assert(conv_restart(&dc, &dsv));
  assert(conv_continue(&dc, &dsv, db, 30));
  assert(conv_read(&dc, &dsv, G(db), 30, 30, 0, false, &row));
  /* Switching back to da: folder cap is 1*sb, so saving db would evict da unless da is pinned! */
  int32_t da2[35];
  memcpy(da2, da, 30 * sizeof(int32_t));
  for (int i = 30; i < 35; i++)
    da2[i] = 6000 + i;
  assert(conv_continue(&dc, &dsv, da2, 35));
  assert(dc.held.n == 29 && !strcmp(dc.via, "slot"));
  conv_destroy(&dc);
  slots_destroy(dsl);
  char rmcmd[128];
  snprintf(rmcmd, sizeof rmcmd, "rm -rf %s", sdir);
  assert(system(rmcmd) == 0);

  /* 12) images: a prompt's image rows held as their keys (gen_key: the image's hash and the row), the engine fed its
         placeholder and its rows - a piece that cuts the image a span from its row there; another image of the same
         size shares no row of it, the same image every one */
  {
    float rows[6 * 2] = {0};
    int32_t pk[12] = {5, 6, 9, 9, 9, 9, 9, 9, 7, 8, 1, 2};
    Gen gi = {.ids = pk, .n = 12};
    GenImage gm = {.at = 2, .hash = 0xabcdefull, .im = {1, 2, 3, 6, 2, rows}};
    gi.img = &gm, gi.n_img = 1;
    char why[OSMOS_ERR];
    assert(gen_keys(&gi, why, sizeof why) && gm.pad == 9 && pk[2] < 0);
    assert(conv_restart(&c, &sv) && conv_continue(&c, &sv, pk, 12));
    g_reads = 0;
    assert(conv_read(&c, &sv, &gi, 5, 12, 0, false, &row)); /* the image cut after its third row */
    assert(g_n_sp == 1 && g_sp[0].at == 2 && g_sp[0].n == 3 && g_sp[0].from == 0 && g_sp[0].image == &gm.im);
    assert(g_toks[0] == 5 && g_toks[2] == 9 && g_toks[4] == 9 && c.held.v[2] == pk[2] && c.held.v[4] == gen_key(0xabcdef, 2));
    assert(conv_read(&c, &sv, &gi, 6, 12, 0, false, &row));
    assert(g_n_sp == 1 && g_sp[0].at == 0 && g_sp[0].n == 3 && g_sp[0].from == 3 && g_toks[3] == 7 && g_reads == 2);
    int32_t same[12], other[12];
    memcpy(same, pk, sizeof pk), memcpy(other, pk, sizeof pk);
    for (uint32_t r = 0; r < 6; r++)
      other[2 + r] = gen_key(0x123456ull, r);
    assert(conv_reach(&c, &sv, same, 12) == 11 && conv_reach(&c, &sv, other, 12) <= 2); /* (never into the image) */
  }

  /* 13) 0.29.0 (S10): conv_continue must pick max(prompt.n, user.n) matching conv_reach; conv_read(k==0) fails closed;
         conv_cancel_read and LOC_ROLL rollback paths */
  {
    assert(conv_restart(&c, &sv));
    int32_t p13[30];
    for (int i = 0; i < 30; i++)
      p13[i] = 9000 + i;
    assert(conv_continue(&c, &sv, p13, 30));
    assert(conv_read(&c, &sv, G(p13), 30, 30, 20, false, &row));
    assert(c.user.n == 20 && c.prompt.n == 29);
    /* Force a state where both marks are <= k and user.n > prompt.n: conv_continue must match conv_reach (user.n) */
    c.prompt.n = 10;
    int32_t p13b[30];
    memcpy(p13b, p13, 25 * sizeof(int32_t));
    for (int i = 25; i < 30; i++)
      p13b[i] = 9500 + i; /* diverges at 25: prompt.n=10 <= 25, user.n=20 <= 25 */
    assert(conv_reach(&c, &sv, p13b, 30) == 20);
    assert(conv_continue(&c, &sv, p13b, 30));
    assert(c.held.n == 20 && !strcmp(c.via, "user-point"));
    /* conv_read with k == 0 must fail closed instead of setting *row = UINT32_MAX */
    row = 12345;
    assert(!conv_read(&c, &sv, G(p13b), 0, 30, 0, false, &row) && row == 12345);
    /* conv_cancel_read: keeps furthest mark <= held.n and clears stale prompt.n when user.n >= prompt.n */
    assert(conv_read(&c, &sv, G(p13b), 6, 30, 0, false, &row));
    assert(c.held.n == 26 && c.user.n == 20);
    c.prompt.n = 10;
    assert(conv_cancel_read(&c, &sv));
    assert(c.held.n == 20 && c.prompt.n == 0);
    /* LOC_ROLL path (oseq_reach > 0, non-apart family) */
    eng.apart = false;
    g_reach = 8;
    assert(conv_restart(&c, &sv));
    assert(conv_continue(&c, &sv, p13, 30));
    assert(conv_read(&c, &sv, G(p13), 30, 30, 0, false, &row));
    assert(conv_reach(&c, &sv, p13b, 30) == 25);
    assert(conv_continue(&c, &sv, p13b, 30));
    assert(c.held.n == 25 && !strcmp(c.via, "rollback") && c.s->pos == 25);
    g_reach = 0;
    eng.apart = true;
  }

  /* 14) 0.34.3: !osmos_reads_apart skips n-1 prompt split & mark, preserves assistant tokens in Slots,
         and non-destructive slots_read_stream lets multiple conversations share one cached prefix slot */
  {
    eng.apart = false;
    assert(conv_restart(&c, &sv));
    int32_t p14[32];
    for (int i = 0; i < 32; i++)
      p14[i] = 11000 + i;
    g_plain_reads = 0, g_marks = 0;
    assert(conv_continue(&c, &sv, p14, 32));
    assert(conv_read(&c, &sv, G(p14), 32, 32, 0, false, &row));
    assert(g_plain_reads == 1 && g_marks == 0 && c.prompt.n == 0 && row == 31);
    append_decoded(&c, 12000);
    append_decoded(&c, 12001);
    assert(c.held.n == 34);
    conv_set_aside(&c, &sv);
    /* assistant tokens preserved in Slots (not rolled back to prompt.n) */
    int32_t p14_next[36];
    memcpy(p14_next, p14, 32 * sizeof(int32_t));
    p14_next[32] = 12000, p14_next[33] = 12001, p14_next[34] = 12002, p14_next[35] = 12003;
    /* TWO independent conversations reuse the SAME slot non-destructively (slots_read_stream) */
    Conv c2;
    assert(conv_create(&c2, &sv));
    assert(conv_restart(&c, &sv));
    g_marks = 0;
    assert(conv_continue(&c, &sv, p14_next, 36));
    assert(c.held.n == 34 && !strcmp(c.via, "slot") && g_marks == 0);
    assert(conv_continue(&c2, &sv, p14_next, 36));
    assert(c2.held.n == 34 && !strcmp(c2.via, "slot") && g_marks == 0);
    /* !apart conv_cancel_read keeps valid prompt prefix instead of restarting */
    assert(conv_read(&c2, &sv, G(p14_next), 1, 36, 0, false, &row));
    assert(c2.held.n == 35 && conv_cancel_read(&c2, &sv) && c2.held.n == 35);

    /* 15) 0.34.3: conv_read_batch followed by a larger solo conv_read that reallocates cs[0]->read_seqs
           must refill 0..ncap-1 (not leave stale NULL / other-lane seq pointers in 0..old_cap-1) */
    {
      int32_t ba[40], bb[40], big[400];
      for (int i = 0; i < 40; i++)
        ba[i] = 13000 + i, bb[i] = 14000 + i;
      for (int i = 0; i < 400; i++)
        big[i] = 15000 + i;
      assert(conv_restart(&c, &sv) && conv_restart(&c2, &sv));
      Conv *cs[2] = {&c, &c2};
      Gen ga = {.ids = ba, .n = 40}, gb = {.ids = bb, .n = 40}, gbig = {.ids = big, .n = 400};
      const Gen *gs[2] = {&ga, &gb};
      const uint32_t ks[2] = {40, 40};
      uint32_t rows[2] = {0, 0};
      assert(conv_read_batch(cs, gs, ks, 2, &sv, rows, err));
      assert(rows[0] == 39 && rows[1] == 79 && c.held.n == 40 && c2.held.n == 40);
      assert(conv_restart(&c, &sv));
      assert(conv_read(&c, &sv, &gbig, 400, 400, 0, false, &row));
      assert(c.held.n == 400 && c.s->pos == 400 && row == 399);
    }
    conv_destroy(&c2);
    eng.apart = true;
  }

  /* 16) 0.35.2 hardening: P1-4 conv_set_aside skips oseq_mark_load / oseq_save / eviction when already cached,
         and P2-1 conv_continue skips eager oseq_mark_load on --no-slots switch and avoids double mark load on user branch */
  {
    /* P1-4: exact cached prefix already in Slots -> conv_set_aside touches recency without mark_load, save, or eviction */
    eng.apart = true;
    SlotsOptions so1 = {NULL, 1, 1 << 20, 0, 16, 0, 42, false};
    Slots *sl1 = slots_create(&so1, err);
    assert(sl1);
    Server sv1 = {.e = &eng, .slots = sl1, .max_tokens = 64, .max_ctx = 4096};
    Conv c16;
    assert(conv_create(&c16, &sv1));
    int32_t p16[30];
    for (int i = 0; i < 30; i++)
      p16[i] = 16000 + i;
    assert(conv_continue(&c16, &sv1, p16, 30));
    assert(conv_read(&c16, &sv1, G(p16), 30, 30, 0, false, &row));
    append_decoded(&c16, 16999);
    g_save_calls = 0;
    conv_set_aside(&c16, &sv1);
    assert(g_save_calls == 1 && slots_in_ram(sl1) == 1 && slots_evictions(sl1) == 0);
    /* Re-read same prompt + decoded token: exact 29-token prompt already in Slots -> zero mark_load, zero save, zero evict */
    assert(conv_restart(&c16, &sv1));
    assert(conv_continue(&c16, &sv1, p16, 30));
    assert(c16.held.n == 29 && !strcmp(c16.via, "slot"));
    assert(conv_read(&c16, &sv1, G(p16), 1, 30, 0, false, &row));
    append_decoded(&c16, 16998);
    g_mark_load_calls = 0, g_save_calls = 0;
    conv_set_aside(&c16, &sv1);
    assert(g_mark_load_calls == 0 && g_save_calls == 0 && slots_evictions(sl1) == 0 && slots_in_ram(sl1) == 1);
    conv_destroy(&c16);
    slots_destroy(sl1);

    /* P2-1a: --no-slots conversation switch after decoded turn must NOT call oseq_mark_load */
    Server sv_ns = {.e = &eng, .slots = NULL, .max_tokens = 64, .max_ctx = 4096};
    assert(conv_restart(&c, &sv_ns));
    int32_t pa[24], pb[24];
    for (int i = 0; i < 24; i++)
      pa[i] = 17000 + i, pb[i] = 18000 + i;
    assert(conv_continue(&c, &sv_ns, pa, 24));
    assert(conv_read(&c, &sv_ns, G(pa), 24, 24, 12, false, &row));
    append_decoded(&c, 17999);
    g_mark_load_calls = 0;
    assert(conv_continue(&c, &sv_ns, pb, 24));
    assert(g_mark_load_calls == 0 && c.held.n == 0 && !strcmp(c.via, "none"));

    /* P2-1b: branch/regenerate to c->user after decoded turn must call oseq_mark_load ONCE (not prompt then user) */
    assert(conv_restart(&c, &sv_ns));
    assert(conv_continue(&c, &sv_ns, pa, 24));
    assert(conv_read(&c, &sv_ns, G(pa), 24, 24, 12, false, &row));
    append_decoded(&c, 17999);
    int32_t pa_branch[20];
    memcpy(pa_branch, pa, 12 * sizeof(int32_t));
    for (int i = 12; i < 20; i++)
      pa_branch[i] = 19000 + i;
    g_mark_load_calls = 0;
    assert(conv_continue(&c, &sv_ns, pa_branch, 20));
    assert(g_mark_load_calls == 1 && c.held.n == 12 && !strcmp(c.via, "user-point"));
  }

  /* 17) a start two conversations share (a client's system prompt and tools): the second reads it whole, stops where
         they part - its prompt's end told there, in whatever pieces it is read, beside its mark - and keeps it; the
         third takes it back. a start under slot-min past what is reused is not kept */
  for (int apart = 0; apart < 2; apart++)
    for (int split = 0; split < 3; split++)
    {
      eng.apart = apart;
      Slots *s16 = slots_create(&so, err);
      assert(s16);
      Server v16 = sv;
      v16.slots = s16, v16.slot_shared = true;
      Conv k16;
      assert(conv_create(&k16, &v16));
      int32_t q[4][80];
      for (int i = 0; i < 4; i++)
        for (int t = 0; t < 80; t++)
          q[i][t] = t < 40 ? 20000 + t : 21000 + 100 * i + t;
      for (int t = 40; t < 50; t++)
        q[3][t] = q[2][t]; /* the fourth leaves the third 10 tokens past the start: under slot-min */
      for (int i = 0; i < 4; i++)
      {
        /* the mark past the start, or (the last split, from the second on) on it: that point then serves in place */
        const uint32_t mark = split == 2 && i ? 40 : 60;
        const char *via = i < 2 ? "none" : split == 2 ? "user-point" : "slot";
        assert(conv_continue(&k16, &v16, q[i], 80));
        assert(k16.held.n == (i < 2 ? 0u : 40u) && !strcmp(k16.via, via));
        assert(k16.share == (i == 1 ? 40u : 0u));
        assert(oseq_prompt(k16.s, conv_prompt_end(&k16, 80, mark)));
        const uint32_t kept = slots_in_ram(s16);
        g_save_pos = g_save_end = -1;
        while (k16.held.n < 80)
        {
          const uint32_t left = 80 - k16.held.n, k = split && left > 30 ? 30 : left;
          assert(conv_read(&k16, &v16, G(q[i]), k, 80, mark, true, &row));
        }
        assert(k16.share == 0 && k16.s->pos == 80 && k16.s->prompt_end == 80);
        assert(slots_in_ram(s16) == kept + (i == 1));
        assert(i != 1 || (g_save_pos == 40 && g_save_end == 40));
        assert(k16.user.n == mark && k16.prompt.n == (apart ? 79u : 0u));
      }
      assert(slots_shared(s16, q[1], 80) >= 40 && slots_shared(s16, q[1] + 1, 79) == 0);

      /* a longer start past one taken back: kept too */
      int32_t r[2][90];
      for (int i = 0; i < 2; i++)
        for (int t = 0; t < 90; t++)
          r[i][t] = t < 40 ? 20000 + t : t < 70 ? 22000 + t : 23000 + 100 * i + t;
      assert(conv_restart(&k16, &v16));
      for (int i = 0; i < 2; i++)
      {
        assert(conv_continue(&k16, &v16, r[i], 90));
        assert(k16.held.n == 40 && !strcmp(k16.via, "slot") && k16.share == (i ? 70u : 0u));
        assert(oseq_prompt(k16.s, conv_prompt_end(&k16, 90, 0)));
        assert(conv_read(&k16, &v16, G(r[i]), 50, 90, 0, true, &row));
      }
      uint32_t len = 0;
      assert(slots_find(s16, r[1], 89, 40, &len) >= 0 && len == 70);

      /* a prompt that ends one token past the start has nothing to keep there: its last token is read alone anyway */
      Conv o16;
      assert(conv_create(&o16, &v16) && conv_restart(&k16, &v16));
      int32_t w[2][60];
      for (int i = 0; i < 2; i++)
        for (int t = 0; t < 60; t++)
          w[i][t] = t < 40 ? 24000 + t : 25000 + 100 * i + t;
      assert(conv_continue(&k16, &v16, w[0], 41));
      conv_share_with(&k16, &v16, w[1], 60, w[0], 41);
      assert(k16.held.n == 0 && k16.share == 0);

      /* two lanes that share a start with each other, not with the store: both stop there, one keeps it */
      Conv *two[2] = {&k16, &o16};
      for (int i = 0; i < 2; i++)
      {
        assert(conv_continue(two[i], &v16, w[i], 60) && two[i]->held.n == 0 && two[i]->share == 0);
        conv_share_with(two[i], &v16, w[!i], 60, w[i], 60);
        assert(two[i]->share == 40 && oseq_prompt(two[i]->s, conv_prompt_end(two[i], 60, 0)));
      }
      uint32_t ram = slots_in_ram(s16);
      uint64_t gone = slots_evictions(s16);
      for (int i = 0; i < 2; i++)
      {
        assert(conv_read(two[i], &v16, G(w[i]), 60, 60, 0, true, &row) && two[i]->held.n == 60);
        if (!i)
          ram = slots_in_ram(s16), gone = slots_evictions(s16);
      }
      assert(slots_in_ram(s16) == ram && slots_evictions(s16) == gone);
      assert(slots_find(s16, w[1], 59, 39, &len) >= 0 && len == 40);
      conv_destroy(&o16);
      conv_destroy(&k16);
      slots_destroy(s16);
    }
  eng.apart = true;

  /* 18) shared-start review fixes:
         (a) conv_read_batch seeds drafter window before c->share and g->mark on preceding batched chunks
         (b) conv_continue sets c->share on early-return reuse paths (user-point, held, rollback) & prompt.n == 0
         (c) conv_cancel_read resets c->share and n <= 1 guards never underflow */
  {
    Slots *s18 = slots_create(&so, err);
    assert(s18);
    Server v18 = sv;
    v18.slots = s18, v18.slot_shared = true, v18.window = 32;
    g_window = 32;
    Conv c1, c2;
    assert(conv_create(&c1, &v18) && conv_create(&c2, &v18));

    /* (a) batched prefill chunk [0, 40) before c->share = 60 (n = 120, window = 32) must seed [27, 40) */
    int32_t b1[120], b2[20];
    for (int t = 0; t < 120; t++)
      b1[t] = 30000 + t;
    for (int t = 0; t < 20; t++)
      b2[t] = 31000 + t;
    for (int mode = 0; mode < 2; mode++) /* 0: c->share = 60; 1: g->mark = 60 */
    {
      assert(conv_restart(&c1, &v18) && conv_restart(&c2, &v18));
      c1.share = mode == 0 ? 60u : 0u;
      const uint32_t mark1 = mode == 1 ? 60u : 0u;
      assert(oseq_prompt(c1.s, conv_prompt_end(&c1, 120, mark1)) && oseq_prompt(c2.s, 20));
      Gen g1 = {.ids = b1, .n = 120, .mark = mark1, .spec = 1};
      Gen g2 = {.ids = b2, .n = 20, .spec = 1};
      Conv *cs[2] = {&c1, &c2};
      const Gen *gs[2] = {&g1, &g2};
      const uint32_t ks[2] = {40, 20};
      uint32_t rows[2] = {0, 0};
      assert(conv_read_batch(cs, gs, ks, 2, &v18, rows, err));
      assert(c1.held.n == 40 && c1.s->seeded && c1.s->dlo <= 27 && c1.s->dhi == 40);
      g_save_pos = g_save_end = -1, g_save_seeded = false, g_marks = g_marks_full = 0;
      assert(conv_read(&c1, &v18, &g1, 80, 120, mark1, true, &row));
      assert(c1.held.n == 120 && c1.share == 0);
      if (mode == 0)
        assert(g_save_pos == 60 && g_save_end == 60 && g_save_seeded);
      else
        assert(g_marks >= 1 && g_marks_full >= 1);
    }

    /* (b1) user-point reuse (20) with longer shared start (60) past it: share_from still checkpoints 60 */
    g_window = 0, v18.window = 0, eng.apart = true;
    int32_t u1[80], u2[80];
    for (int t = 0; t < 80; t++)
      u1[t] = t < 60 ? 32000 + t : 33000 + t, u2[t] = t < 60 ? 32000 + t : 34000 + t;
    assert(conv_restart(&c1, &v18));
    assert(conv_continue(&c1, &v18, u1, 80) && oseq_prompt(c1.s, conv_prompt_end(&c1, 80, 20)));
    assert(conv_read(&c1, &v18, G(u1), 80, 80, 20, false, &row) && c1.user.n == 20);
    append_decoded(&c1, 33999);
    assert(conv_continue(&c1, &v18, u2, 80));
    assert(c1.held.n == 20 && !strcmp(c1.via, "user-point") && c1.share == 60);
    assert(oseq_prompt(c1.s, conv_prompt_end(&c1, 80, 20)));
    assert(conv_read(&c1, &v18, G(u2), 60, 80, 20, false, &row) && c1.share == 0);
    uint32_t slen = 0;
    assert(slots_find(s18, u2, 79, 59, &slen) >= 0 && slen == 60);

    /* (b2) warm held reuse (20) + longer shared start in Slots (60): share_from still checkpoints 60 */
    int32_t h1[80], h2[80];
    for (int t = 0; t < 80; t++)
      h1[t] = t < 60 ? 35000 + t : 36000 + t, h2[t] = t < 60 ? 35000 + t : 37000 + t;
    assert(conv_restart(&c1, &v18));
    assert(conv_continue(&c1, &v18, h1, 80) && oseq_prompt(c1.s, 80));
    assert(conv_read(&c1, &v18, G(h1), 80, 80, 0, false, &row));
    conv_set_aside(&c1, &v18); /* puts h1[0..79) in Slots */
    eng.apart = false;
    assert(conv_restart(&c1, &v18));
    assert(conv_continue(&c1, &v18, h2, 20) && oseq_prompt(c1.s, 20));
    assert(conv_read(&c1, &v18, G(h2), 20, 20, 0, false, &row)); /* lane holds warm 20-token prefix */
    assert(conv_continue(&c1, &v18, h2, 80));
    assert(c1.held.n == 20 && !strcmp(c1.via, "held") && c1.share == 60);

    /* (b3) rollback reuse (24 -> 20) + longer shared start in Slots (60): share_from still checkpoints 60 */
    int32_t rb_p[24];
    memcpy(rb_p, h2, 20 * sizeof(int32_t));
    for (int t = 20; t < 24; t++)
      rb_p[t] = 38000 + t;
    assert(conv_restart(&c1, &v18));
    assert(conv_continue(&c1, &v18, rb_p, 24) && oseq_prompt(c1.s, 24));
    assert(conv_read(&c1, &v18, G(rb_p), 24, 24, 0, false, &row));
    g_reach = 8;
    assert(conv_continue(&c1, &v18, h2, 80));
    assert(c1.held.n == 20 && !strcmp(c1.via, "rollback") && c1.share == 60);
    g_reach = 0;

    /* (b4) reads_apart with prompt.n == 0 (mark save failed) + decoded token: k_share still sees full held */
    eng.apart = true;
    int32_t m1[80], m2[80];
    for (int t = 0; t < 80; t++)
      m1[t] = t < 60 ? 39000 + t : 40000 + t, m2[t] = t < 60 ? 39000 + t : 41000 + t;
    assert(conv_restart(&c1, &v18));
    g_fail_mark_save = true;
    assert(conv_continue(&c1, &v18, m1, 80) && oseq_prompt(c1.s, 80));
    assert(conv_read(&c1, &v18, G(m1), 80, 80, 0, false, &row) && c1.prompt.n == 0);
    g_fail_mark_save = false;
    append_decoded(&c1, 40999);
    assert(conv_continue(&c1, &v18, m2, 80));
    assert(c1.held.n == 0 && !strcmp(c1.via, "none") && c1.share == 60);

    /* (b5) the conversation's own next turn: the prompt goes on past the lane's prompt into its reply, which is no start
       two conversations share, however long the reply is. nothing to keep */
    int32_t t1[80], t2[160];
    for (int t = 0; t < 160; t++)
      t2[t] = 42000 + t;
    memcpy(t1, t2, sizeof t1);
    assert(conv_restart(&c1, &v18));
    assert(conv_continue(&c1, &v18, t1, 80) && oseq_prompt(c1.s, 80));
    assert(conv_read(&c1, &v18, G(t1), 80, 80, 0, false, &row) && c1.prompt.n == 79);
    for (int t = 80; t < 140; t++)
      append_decoded(&c1, t2[t]);
    assert(conv_continue(&c1, &v18, t2, 160));
    assert(c1.held.n == 79 && !strcmp(c1.via, "prompt-point") && c1.share == 0);

    /* (c) conv_cancel_read clears c->share; n <= 1 guards never underflow; default slot_shared == false stays off */
    assert(conv_cancel_read(&c1, &v18) && c1.share == 0);
    conv_share_with(&c1, &v18, m1, 80, m2, 0);
    conv_share_with(&c1, &v18, m1, 80, m2, 1);
    assert(c1.share == 0 && conv_prompt_end(&c1, 0, 0) == 0 && conv_prompt_end(&c1, 1, 0) == 1);
    Server v18_off = v18;
    v18_off.slot_shared = false;
    assert(conv_continue(&c1, &v18_off, h2, 80) && c1.share == 0);
    conv_share_with(&c1, &v18_off, m1, 80, m2, 80);
    assert(c1.share == 0);

    conv_destroy(&c2);
    conv_destroy(&c1);
    slots_destroy(s18);
  }

  /* 19) a long read cancelled part-way goes on from its last point, not from its start:
         (a) cancelled again and again, each read goes on from the last's furthest point; no stop of the read's own
         (b) the last prompt's point is still there under it, for a prompt edited before resending
         (c) set aside after the cancel, the slot holds all that was kept
         (d) a prompt that ends within the decoder skip's reach of such a point, held or from a slot: read whole
         (e) a point that could not be saved: none, so back to the start
         (f) lanes read together take theirs too
         (g) a family that does not read apart takes none */
  {
    Slots *s19 = slots_create(&so, err);
    assert(s19);
    Server v19 = sv;
    v19.slots = s19, v19.window = 8;
    g_window = 8, g_skip = 20, eng.apart = true;
    int32_t p[120], q[120];
    for (int t = 0; t < 120; t++)
      p[t] = 50000 + t, q[t] = t < 45 ? p[t] : 51000 + t;
    Conv r;
    assert(conv_create(&r, &v19) && r.read_every == SERVE_READ_POINT);
    r.read_every = 16;

    /* (a) */
    assert(conv_continue(&r, &v19, p, 100) && conv_prompt(&r, &v19, 100, 0) && r.s->prompt_end == 100);
    g_marks = 0;
    const uint32_t reads = g_plain_reads;
    for (int k = 0; k < 5; k++)
      assert(conv_read(&r, &v19, G(p), 10, 100, 0, true, &row));
    assert(g_plain_reads == reads + 5 && g_marks == 2); /* at 20 and 40, the steps as they were */
    assert(r.held.n == 50 && conv_cancel_read(&r, &v19));
    assert(r.held.n == 40 && r.s->pos == 40 && r.prompt_len == 40);
    assert(conv_continue(&r, &v19, p, 110) && r.held.n == 40 && !strcmp(r.via, "held"));
    assert(conv_prompt(&r, &v19, 110, 0) && r.held.n == 40);
    for (int k = 0; k < 3; k++)
      assert(conv_read(&r, &v19, G(p), 10, 110, 0, true, &row));
    assert(r.held.n == 70 && conv_cancel_read(&r, &v19) && r.held.n == 60);
    assert(conv_continue(&r, &v19, p, 120) && r.held.n == 60 && conv_prompt(&r, &v19, 120, 0));
    assert(conv_read(&r, &v19, G(p), 60, 120, 0, true, &row));
    assert(r.held.n == 120 && r.prompt.n == 119 && r.s->prompt_end == 120);

    /* (b) */
    assert(conv_restart(&r, &v19));
    assert(conv_continue(&r, &v19, p, 41) && conv_prompt(&r, &v19, 41, 0));
    assert(conv_read(&r, &v19, G(p), 41, 41, 0, true, &row) && r.prompt.n == 40);
    append_decoded(&r, p[41]);
    assert(conv_continue(&r, &v19, p, 120) && r.held.n == 40 && conv_prompt(&r, &v19, 120, 0));
    assert(conv_read(&r, &v19, G(p), 40, 120, 0, true, &row) && conv_read(&r, &v19, G(p), 3, 120, 0, true, &row));
    assert(conv_cancel_read(&r, &v19) && r.held.n == 80 && r.prompt.n == 40);
    assert(conv_reach(&r, &v19, p, 120) == 80 && conv_reach(&r, &v19, q, 120) == 40);

    /* (c) */
    conv_set_aside(&r, &v19);
    uint32_t len = 0;
    assert(slots_find(s19, p, 119, 0, &len) >= 0 && len == 80);

    /* (d) */
    assert(conv_continue(&r, &v19, p, 99) && r.held.n == 80 && conv_prompt(&r, &v19, 99, 0));
    assert(r.held.n == 0 && r.s->pos == 0 && r.s->prompt_end == 99 && !strcmp(r.via, "none"));
    assert(conv_continue(&r, &v19, p, 99) && !strcmp(r.via, "slot") && conv_prompt(&r, &v19, 99, 0) && !r.held.n);
    assert(conv_continue(&r, &v19, p, 100) && !strcmp(r.via, "slot") && conv_prompt(&r, &v19, 100, 0));
    assert(r.held.n == 80 && r.s->prompt_end == 100);
    /* opportunistic --slot-shared stop within the skip's reach dropped so the kept read point is not thrown away */
    assert(conv_continue(&r, &v19, p, 120) && r.held.n == 80);
    r.share = 95;
    assert(conv_prompt(&r, &v19, 120, 0) && r.held.n == 80 && r.share == 0 && r.s->prompt_end == 120);
    /* when mark is also within reach, dropping c->share still falls back to a full restart */
    r.share = 90;
    assert(conv_prompt(&r, &v19, 120, 95) && r.held.n == 0 && r.share == 0 && r.s->prompt_end == 95 &&
           !strcmp(r.via, "none"));

    /* (e) */
    assert(conv_restart(&r, &v19) && !r.read.n && conv_prompt(&r, &v19, 120, 0));
    assert(conv_read(&r, &v19, G(q), 20, 120, 0, true, &row) && r.read.n == 20);
    g_fail_mark_save = true;
    assert(conv_read(&r, &v19, G(q), 20, 120, 0, true, &row) && r.held.n == 40 && !r.read.n);
    g_fail_mark_save = false;
    assert(conv_cancel_read(&r, &v19) && r.held.n == 0);

    /* (f) */
    Conv r2;
    assert(conv_create(&r2, &v19));
    r2.read_every = 16;
    assert(conv_prompt(&r, &v19, 120, 0) && conv_prompt(&r2, &v19, 120, 0));
    Conv *two[2] = {&r, &r2};
    const Gen gp = {.ids = p, .n = 120, .spec = 1}, gq = {.ids = q, .n = 120, .spec = 1};
    const Gen *const both[2] = {&gp, &gq};
    const uint32_t ks[2] = {20, 10};
    uint32_t rows[2];
    assert(conv_read_batch(two, both, ks, 2, &v19, rows, err) && r.read.n == 20 && !r2.read.n);
    conv_destroy(&r2);

    /* (g) */
    conv_destroy(&r);
    eng.apart = false;
    assert(conv_create(&r, &v19) && r.read_every == 0);
    conv_destroy(&r);
    eng.apart = true, g_window = 0, g_skip = 0;
    slots_destroy(s19);
  }

  /* 20) a rollback deeper than a drafted round's (Muse's ring slack) that cuts into the prompt keeps the conversation
         first, as any other replaced one is:
         (a) another conversation with the same start: the first in Slots whole, its next turn takes it back
         (b) the same prompt again (only its reply dropped) and (c) a cut within a round's drafts: nothing saved */
  {
    Slots *s20 = slots_create(&so, err);
    assert(s20);
    Server v20 = sv;
    v20.slots = s20;
    eng.apart = false, g_reach = 100;
    int32_t a[80], b[80];
    for (int t = 0; t < 80; t++)
      a[t] = 60000 + t, b[t] = t < 40 ? a[t] : 61000 + t;
    Conv r;
    assert(conv_create(&r, &v20));
    assert(conv_continue(&r, &v20, a, 80) && conv_read(&r, &v20, G(a), 80, 80, 0, false, &row));
    for (int t = 0; t < 20; t++)
      append_decoded(&r, 62000 + t);
    uint32_t len = 0;

    /* (b) */
    assert(!conv_drops_prompt(&r, 79));
    assert(conv_continue(&r, &v20, a, 80) && r.held.n == 79 && !strcmp(r.via, "rollback"));
    assert(!slots_in_ram(s20));
    assert(conv_read(&r, &v20, G(a), 1, 80, 0, false, &row));

    /* (c) */
    int32_t c20[80];
    memcpy(c20, a, sizeof c20);
    c20[80 - OSMOS_MAX_BLOCK] = 63000;
    assert(conv_continue(&r, &v20, c20, 80) && r.held.n == 80 - OSMOS_MAX_BLOCK && !strcmp(r.via, "rollback"));
    assert(!slots_in_ram(s20));
    assert(conv_read(&r, &v20, G(a), OSMOS_MAX_BLOCK, 80, 0, false, &row) && r.held.n == 80);

    /* (a) */
    assert(conv_drops_prompt(&r, 40));
    assert(conv_continue(&r, &v20, b, 80) && r.held.n == 40 && r.s->pos == 40 && !strcmp(r.via, "rollback"));
    assert(slots_find(s20, a, 80, 40, &len) >= 0 && len == 80);

    /* a cut past the reach is no rollback */
    g_reach = 20;
    assert(!conv_drops_prompt(&r, 10));
    /* 21) Conv.no_cache & Server.no_cache_prompt block conv_reach, conv_set_aside, and conv_continue reuse */
    g_reach = 100;
    assert(conv_restart(&r, &v20) && conv_continue(&r, &v20, a, 80) && conv_read(&r, &v20, G(a), 80, 80, 0, false, &row));
    r.no_cache = true;
    assert(conv_reach(&r, &v20, a, 80) == 0);
    const uint32_t ram_before = slots_in_ram(s20);
    conv_set_aside(&r, &v20);
    assert(slots_in_ram(s20) == ram_before);
    /* next normal request on the same lane must not reuse r's uncacheable state (may still load Slots if present) */
    assert(conv_continue(&r, &v20, b, 80) && !r.no_cache && strcmp(r.via, "rollback") != 0 && strcmp(r.via, "held") != 0);
    v20.no_cache_prompt = true;
    assert(conv_reach(&r, &v20, b, 80) == 0);
    v20.no_cache_prompt = false;
    conv_destroy(&r);
    g_reach = 0, eng.apart = true;
    slots_destroy(s20);
  }

  /* 22) osmos_can_mark_back eliminates the (n-1)+1 prefill split on reads_apart engines in solo & batched prefill
         while preserving prompt mark position (n-1), full drafter window at n-1, final seed to n, and mark_load */
  {
    eng.apart = true, eng.can_mark_back = true;
    Server v22 = sv;
    v22.window = 32;
    g_window = 32;
    int32_t p22[120], q22[120];
    for (int t = 0; t < 120; t++)
      p22[t] = 70000 + t, q22[t] = 71000 + t;

    /* solo conv_read: 1 osmos_read, mark saved at n-1 with full window, final seed to n, next turn loads prompt-point */
    for (int with_mark = 0; with_mark < 2; with_mark++)
    {
      assert(conv_restart(&c, &v22) && conv_continue(&c, &v22, p22, 100));
      g_plain_reads = 0, g_marks = 0, g_marks_full = 0;
      assert(conv_read(&c, &v22, G(p22), 100, 100, with_mark ? 60 : 0, true, &row));
      assert(g_plain_reads == (uint32_t)(1 + with_mark));
      assert(c.prompt.n == 99 && c.held.n == 100 && row == (with_mark ? 39u : 99u));
      assert(g_marks == 1 + with_mark && g_marks_full == g_marks);
      assert(c.s->dhi == 100 && c.s->dlo <= 68);
      append_decoded(&c, 79999);
      assert(conv_continue(&c, &v22, p22, 120));
      assert(c.held.n == 99 && !strcmp(c.via, "prompt-point") && !c.s->decoded_math);
    }

    /* solo conv_read with window == 0 and seed == true must NOT call oseq_seed at all */
    v22.window = 0, g_window = 0;
    assert(conv_restart(&c, &v22) && conv_continue(&c, &v22, p22, 40));
    g_plain_reads = 0;
    assert(conv_read(&c, &v22, G(p22), 40, 40, 0, true, &row));
    assert(g_plain_reads == 1 && c.prompt.n == 39 && !c.s->seeded);

    /* conv_read_batch: 2 finishing lanes in 1 osmos_read, full drafter window at n-1, final seed to n, scattered rows */
    v22.window = 32, g_window = 32;
    Conv b1, b2;
    assert(conv_create(&b1, &v22) && conv_create(&b2, &v22));
    Conv *two[2] = {&b1, &b2};
    const Gen g1 = {.ids = p22, .n = 40, .spec = 1}, g2 = {.ids = q22, .n = 60, .spec = 1};
    const Gen *const gs[2] = {&g1, &g2};
    const uint32_t ks[2] = {40, 60};
    uint32_t rows[2] = {0, 0};
    g_plain_reads = 0, g_marks = 0, g_marks_full = 0;
    assert(conv_read_batch(two, gs, ks, 2, &v22, rows, err));
    assert(g_plain_reads == 1 && rows[0] == 39 && rows[1] == 99);
    assert(b1.prompt.n == 39 && b2.prompt.n == 59 && g_marks == 2 && g_marks_full == 2);
    assert(b1.s->dhi == 40 && b2.s->dhi == 60);

    /* conv_read_batch with lane 0 already at n-1 (k==1) and lane 1 at 0 (k==60): still 1 osmos_read */
    assert(conv_restart(&b1, &v22) && conv_restart(&b2, &v22));
    assert(conv_read(&b1, &v22, &g1, 39, 40, 0, true, &row) && b1.held.n == 39 && b1.prompt.n == 39);
    const uint32_t ks2[2] = {1, 60};
    g_plain_reads = 0, g_marks = 0, g_marks_full = 0;
    assert(conv_read_batch(two, gs, ks2, 2, &v22, rows, err));
    assert(g_plain_reads == 1 && rows[0] == 0 && rows[1] == 60 && b1.prompt.n == 39 && b2.prompt.n == 59);
    assert(g_marks == 1 && g_marks_full == 1 && b1.s->dhi == 40 && b2.s->dhi == 60);

    conv_destroy(&b2);
    conv_destroy(&b1);
    eng.can_mark_back = false, g_window = 0;
  }

  /* 23) no_cache / no_cache_prompt skips (n-1)+1 split, prompt mark, and read point even without can_mark_back */
  {
    eng.apart = true, eng.can_mark_back = false;
    int32_t p23[80], q23[80];
    for (int t = 0; t < 80; t++)
      p23[t] = 80000 + t, q23[t] = 81000 + t;
    assert(conv_restart(&c, &sv));
    c.read_every = 16;
    c.no_cache = true;
    g_plain_reads = 0, g_marks = 0;
    assert(conv_read(&c, &sv, G(p23), 80, 80, 0, false, &row));
    assert(g_plain_reads == 1 && g_marks == 0 && c.prompt.n == 0 && c.read.n == 0 && row == 79);

    Server v23 = sv;
    v23.no_cache_prompt = true;
    Conv b1, b2;
    assert(conv_create(&b1, &v23) && conv_create(&b2, &v23));
    b1.read_every = 16, b2.read_every = 16;
    Conv *two[2] = {&b1, &b2};
    const Gen g1 = {.ids = p23, .n = 40}, g2 = {.ids = q23, .n = 40};
    const Gen *const gs[2] = {&g1, &g2};
    const uint32_t ks[2] = {40, 40};
    uint32_t rows[2] = {0, 0};
    g_plain_reads = 0, g_marks = 0;
    assert(conv_read_batch(two, gs, ks, 2, &v23, rows, err));
    assert(g_plain_reads == 1 && g_marks == 0 && b1.prompt.n == 0 && b2.prompt.n == 0 && rows[0] == 39 && rows[1] == 79);
    conv_destroy(&b2);
    conv_destroy(&b1);
  }

  conv_destroy(&c);
  slots_destroy(sl);
  printf("[test_serve_conv] ok\n");
  return 0;
}
