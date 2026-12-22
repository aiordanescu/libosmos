/* the kept conversations' store (osmos/serve/slots.h): states as opaque bytes, tokens as the prefixes to match.
   RAM alone (the minimum, the longest prefix, `beyond`, take, the cap, the same tokens replaced); the folder past RAM
   (a conversation written there and taken back, its files gone); flush and a new store over the folder (a restart);
   a store of another identity's (left: another server's - 0.11.2), a damaged .meta, a .bin of the wrong size and a
   .bin alone an hour old - each removed at start, a write's fresh .tmp left (another server's, still going);
   the folder's cap (its least recently used removed, never the one just written); a conversation older than `days`;
   RAM's bytes cap (its least recently used to the folder; a state past it alone straight there, the others kept; with
   no folder not kept); a state handed over, not copied (RAM's take-back the same buffer) */
#include <assert.h>
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "osmos/serve/slots.h"
#include "../src/serve/slots_impl.h" /* slots_name_of, SLOTS_NAME_CAP: a slot's file name, to block its .meta */

enum { STATE = 4096, N = 2000 };

static char dir[] = "/tmp/test_slots_XXXXXX";
static char err[OSMOS_ERR] = "";

/* conversation k's tokens: its own from token 2 on (any two diverge there), n of them */
static int32_t *conv(int k, uint32_t n)
{
  int32_t *t = malloc(n * sizeof *t);
  assert(t);
  for (uint32_t i = 0; i < n; i++)
    t[i] = i < 2 ? (int32_t)i : (int32_t)(k * 100003 + i * 7) % 129000;
  return t;
}

static uint8_t *state(int k, uint64_t bytes)
{
  uint8_t *b = malloc(bytes);
  assert(b);
  for (uint64_t i = 0; i < bytes; i++)
    b[i] = (uint8_t)(k * 31 + i * 13);
  return b;
}

static SlotsOptions opts(const char *d, uint32_t cap, double gb, double days, uint64_t id)
{
  return (SlotsOptions){d, cap, UINT64_MAX, gb, 1024, days, id, false};
}

static void put(Slots *s, int k, uint32_t n, uint64_t bytes, bool want_kept)
{
  int32_t *t = conv(k, n);
  bool kept = !want_kept;
  assert(slots_put(s, t, n, state(k, bytes), bytes, &kept, err) && kept == want_kept); /* the state the store's */
  free(t);
}

/* a load's side of a take: the state read in pieces (a few sizes, none past STATE_CHUNK) into a buffer of its own */
typedef struct
{
  uint8_t *got;
  uint64_t bytes;
} Taken;
static bool take_load(void *ctx, uint64_t bytes, StateSource src, void *src_ctx)
{
  Taken *t = ctx;
  t->bytes = bytes, t->got = malloc(bytes ? bytes : 1);
  static const uint64_t sizes[] = {1000, 7, STATE_CHUNK, 4096};
  for (uint64_t at = 0, i = 0; at < bytes; i++)
  {
    const uint64_t n = bytes - at < sizes[i % 4] ? bytes - at : sizes[i % 4];
    if (!src(src_ctx, t->got + at, n))
      return false;
    at += n;
  }
  uint8_t past;
  return !src(src_ctx, &past, 1); /* nothing past the state's bytes */
}

/* load callback that reads a small prefix then refuses (simulating transient osmos_kv_full) */
static bool refuse_load(void *ctx, uint64_t bytes, StateSource src, void *src_ctx)
{
  (void)ctx;
  uint8_t buf[16];
  const uint64_t take = bytes < sizeof buf ? bytes : sizeof buf;
  if (take && !src(src_ctx, buf, take))
    return false;
  return false;
}

/* conversation k found by a prompt that continues it (its tokens and 50 more), taken, its bytes its own */
static void take_back(Slots *s, int k, uint32_t n, uint64_t bytes)
{
  int32_t *p = conv(k, n + 50);
  uint32_t len = 0;
  const int64_t id = slots_find(s, p, n + 50, 0, &len);
  assert(id >= 0 && len == n);
  assert(slots_find(s, p, n + 50, n, &len) < 0); /* nothing longer than what the caller holds */
  Taken t = {0};
  assert(slots_take_stream(s, id, take_load, &t, err) && t.bytes == bytes);
  uint8_t *b = state(k, bytes);
  assert(memcmp(t.got, b, bytes) == 0);
  free(t.got), free(b);
  assert(slots_find(s, p, n + 50, 0, &len) < 0); /* taken: gone */
  free(p);
}

/* a save's side of a put: the state given in pieces (a few sizes, none past STATE_CHUNK), failing past `fail_at` */
typedef struct
{
  uint8_t *b;
  uint64_t bytes, fail_at;
} Saved;
static bool save_pieces(void *ctx, StateSink sink, void *sink_ctx)
{
  const Saved *v = ctx;
  static const uint64_t sizes[] = {13, STATE_CHUNK, 999, 1};
  for (uint64_t at = 0, i = 0; at < v->bytes; i++)
  {
    const uint64_t n = v->bytes - at < sizes[i % 4] ? v->bytes - at : sizes[i % 4];
    if (at + n > v->fail_at || !sink(sink_ctx, v->b + at, n))
      return false;
    at += n;
  }
  return true;
}

static int files(const char *suffix)
{
  DIR *d = opendir(dir);
  assert(d);
  int n = 0;
  for (struct dirent *e; (e = readdir(d));)
    n += strlen(e->d_name) > strlen(suffix) && !strcmp(e->d_name + strlen(e->d_name) - strlen(suffix), suffix);
  closedir(d);
  return n;
}

/* the folder's first file ending in suffix (its path into out) */
static void first(const char *suffix, char *out, size_t cap)
{
  DIR *d = opendir(dir);
  assert(d);
  for (struct dirent *e; (e = readdir(d));)
    if (strlen(e->d_name) > strlen(suffix) && !strcmp(e->d_name + strlen(e->d_name) - strlen(suffix), suffix))
    {
      snprintf(out, cap, "%s/%s", dir, e->d_name);
      closedir(d);
      return;
    }
  assert(0);
}

static bool g_dir_made = false;

static void clear(void)
{
  if (!g_dir_made)
    return;
  (void)chmod(dir, 0700);
  DIR *d = opendir(dir);
  if (!d)
    return;
  for (struct dirent *de; (de = readdir(d));)
  {
    if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
      continue;
    char p[700];
    snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
    unlink(p);
  }
  closedir(d);
}

static void cleanup_dir(void)
{
  if (!g_dir_made)
    return;
  clear();
  rmdir(dir);
}

int main(void)
{
  printf("[test_slots] start\n");
  assert(mkdtemp(dir));
  g_dir_made = true;
  atexit(cleanup_dir);
  SlotsOptions o = opts(NULL, 0, 0, 0, 7);
  assert(!slots_create(NULL, err) && !slots_create(&o, err));
  printf("  refusals: no options, a cap of 0\n");

  /* RAM alone */
  o = opts(NULL, 2, 0, 0, 7);
  Slots *s = slots_create(&o, err);
  assert(s);
  put(s, 1, 10, STATE, false); /* under the minimum: not kept */
  put(s, 1, N, STATE, true);
  put(s, 1, N, STATE, true); /* the same tokens: replaced, not a second */
  assert(slots_in_ram(s) == 1);
  put(s, 2, N + 300, STATE * 2, true);
  take_back(s, 1, N, STATE);
  take_back(s, 2, N + 300, STATE * 2);
  put(s, 3, N, STATE, true), put(s, 4, N, STATE, true), put(s, 5, N, STATE, true); /* past the cap: 3 dropped */
  assert(slots_in_ram(s) == 2 && slots_evictions(s) == 1);
  uint32_t len;
  int32_t *c3 = conv(3, N);
  assert(slots_find(s, c3, N, 0, &len) < 0);
  free(c3);
  assert(!slots_flush(s, err)); /* no folder */
  slots_destroy(s);
  printf("  RAM: the minimum, the same tokens replaced, the longest prefix past `beyond` taken with its bytes, the "
         "cap's least recently used dropped\n");

  /* the folder past RAM */
  o = opts(dir, 1, 0, 0, 7);
  assert((s = slots_create(&o, err)));
  put(s, 1, N, STATE, true), put(s, 2, N, STATE, true); /* 1 to the folder */
  assert(slots_in_ram(s) == 1 && slots_in_dir(s) == 1 && files(".bin") == 1 && files(".meta") == 1);
  assert(slots_dir_bytes(s) == STATE);
  take_back(s, 1, N, STATE); /* from the folder: its files gone */
  assert(slots_in_dir(s) == 0 && files(".bin") == 0 && files(".meta") == 0 && files(".tmp") == 0);
  /* a flush, and a new store over the folder: a restart */
  put(s, 3, N + 10, STATE, true);
  assert(slots_flush(s, err) && slots_in_dir(s) == 2 && slots_in_ram(s) == 0 && files(".bin") == 2);
  slots_destroy(s);
  assert((s = slots_create(&o, err)) && slots_in_dir(s) == 2);
  take_back(s, 3, N + 10, STATE);
  take_back(s, 2, N, STATE);
  slots_destroy(s);
  printf("  the folder: RAM's least recently used written there and taken back (its files removed); a flush, a new "
         "store over it, every conversation found\n");

  /* another identity's left (another server's on one folder - 0.11.2: removed); a damaged .meta, a .bin not its size,
     a .bin alone an hour old removed; a write's .tmp left while fresh, removed when stale */
  assert((s = slots_create(&o, err)));
  put(s, 1, N, STATE, true), put(s, 2, N, STATE, true), slots_flush(s, err);
  slots_destroy(s);
  SlotsOptions other = opts(dir, 1, 0, 0, 8);
  assert((s = slots_create(&other, err)) && slots_in_dir(s) == 0 && files(".bin") == 2 && files(".meta") == 2);
  slots_destroy(s);
  assert((s = slots_create(&o, err)) && slots_in_dir(s) == 2); /* its own, found again */
  slots_destroy(s);
  {
    char tmp[700];
    snprintf(tmp, sizeof tmp, "%s/slot-inflight.bin.tmp", dir);
    FILE *f = fopen(tmp, "wb");
    assert(f), fputc(1, f), fclose(f);
    assert((s = slots_create(&o, err)) && access(tmp, F_OK) == 0); /* fresh: another server's write */
    slots_destroy(s);
    const struct timeval old[2] = {{time(NULL) - 7200, 0}, {time(NULL) - 7200, 0}};
    assert(utimes(tmp, old) == 0);
    assert((s = slots_create(&o, err)) && access(tmp, F_OK) != 0); /* two hours old: a write that never ended */
    slots_destroy(s);
  }
  char path[700];
  for (int damage = 0; damage < 4; damage++)
  {
    clear();
    assert((s = slots_create(&o, err)));
    put(s, 1, N, STATE, true), put(s, 2, N, STATE, true), slots_flush(s, err);
    slots_destroy(s);
    if (damage == 0) /* a .meta's byte */
    {
      first(".meta", path, sizeof path);
      FILE *f = fopen(path, "r+b");
      assert(f && fseek(f, 40, SEEK_SET) == 0);
      fputc(0x5A, f);
      fclose(f);
    }
    else if (damage == 3) /* a .meta of 0.24's format ("SUBSLOT1"): its state may be a decode's (0.25.0) */
    {
      first(".meta", path, sizeof path);
      FILE *f = fopen(path, "r+b");
      const uint64_t v1 = 0x31544f4c53425553ull;
      assert(f && fwrite(&v1, sizeof v1, 1, f) == 1);
      fclose(f);
    }
    else if (damage == 1) /* a .bin cut short */
    {
      first(".bin", path, sizeof path);
      assert(truncate(path, STATE - 1) == 0);
    }
    else /* a .meta removed: its .bin alone, an hour old (a fresh one another server's write, before its .meta) */
    {
      first(".meta", path, sizeof path);
      assert(unlink(path) == 0);
      const struct timeval old[2] = {{time(NULL) - 7200, 0}, {time(NULL) - 7200, 0}};
      DIR *dd = opendir(dir);
      for (struct dirent *de; dd && (de = readdir(dd));) /* every .bin aged: the one alone removed, its peer kept */
        if (strstr(de->d_name, ".bin"))
        {
          char bp[700];
          snprintf(bp, sizeof bp, "%s/%s", dir, de->d_name);
          assert(utimes(bp, old) == 0);
        }
      if (dd)
        closedir(dd);
    }
    assert((s = slots_create(&o, err)) && slots_in_dir(s) == 1 && files(".bin") == 1 && files(".meta") == 1);
    slots_destroy(s);
  }
  printf("  at start, removed: another identity's conversations, a damaged .meta, a .bin cut short, a .bin alone, an "
         "earlier format's .meta\n");

  /* the folder's cap: two states' bytes; a third written removes the least recently used */
  clear();
  SlotsOptions capped = opts(dir, 1, 2.0 * STATE / (1u << 30), 0, 7);
  assert((s = slots_create(&capped, err)));
  put(s, 1, N, STATE, true), put(s, 2, N, STATE, true), put(s, 3, N, STATE, true), put(s, 4, N, STATE, true);
  assert(slots_in_dir(s) == 2 && slots_dir_bytes(s) <= 2 * STATE && slots_evictions(s) == 1); /* 1 removed; 2, 3 in the folder, 4 in RAM */
  int32_t *c1 = conv(1, N), *c2 = conv(2, N);
  assert(slots_find(s, c1, N, 0, &len) < 0 && slots_find(s, c2, N, 0, &len) >= 0);
  free(c1), free(c2);
  put(s, 5, N, STATE * 3, true); /* 4 to the folder; then 5, larger than the cap alone, written last at a flush */
  int32_t *c5 = conv(5, N);
  assert(slots_flush(s, err) && slots_find(s, c5, N, 0, &len) >= 0 && slots_in_dir(s) == 1 && slots_evictions(s) == 4);
  free(c5);
  slots_destroy(s);
  printf("  the folder's cap: its least recently used removed, the one just written kept (even past the cap)\n");

  /* older than `days`: removed at start */
  clear();
  assert((s = slots_create(&o, err)));
  put(s, 1, N, STATE, true), slots_flush(s, err);
  slots_destroy(s);
  usleep(25000); /* 25 ms */
  SlotsOptions young = opts(dir, 1, 0, 0.005 / 86400.0, 7); /* 5 ms */
  assert((s = slots_create(&young, err)) && slots_in_dir(s) == 0 && files(".bin") == 0);
  slots_destroy(s);
  printf("  a conversation unused past `days`: removed at start\n");

  /* RAM's bytes cap: two states; a third sends the least recently used to the folder */
  clear();
  SlotsOptions ram = opts(dir, 8, 0, 0, 7);
  ram.ram_bytes = 2 * STATE;
  assert((s = slots_create(&ram, err)));
  put(s, 1, N, STATE, true), put(s, 2, N, STATE, true), put(s, 3, N, STATE, true);
  assert(slots_in_ram(s) == 2 && slots_in_dir(s) == 1 && slots_ram_bytes(s) <= 2 * STATE);
  int32_t *c1r = conv(1, N);
  assert(slots_find(s, c1r, N, 0, &len) >= 0);
  free(c1r);
  put(s, 4, N, STATE * 3, true); /* past the cap alone: straight to the folder, 2 and 3 stay in RAM */
  assert(slots_in_ram(s) == 2 && slots_in_dir(s) == 2 && files(".bin") == 2);
  take_back(s, 4, N, STATE * 3);
  take_back(s, 2, N, STATE);
  slots_destroy(s);
  ram = opts(NULL, 8, 0, 0, 7), ram.ram_bytes = 2 * STATE; /* no folder: past the cap alone, not kept */
  assert((s = slots_create(&ram, err)));
  put(s, 1, N, STATE * 3, false);
  assert(slots_in_ram(s) == 0);
  slots_destroy(s);
  /* room for a state about to be saved: RAM's least recently used to the folder until it fits; past the cap, none */
  ram = opts(dir, 8, 0, 0, 7), ram.ram_bytes = 2 * STATE;
  clear();
  assert((s = slots_create(&ram, err)));
  put(s, 1, N, STATE, true), put(s, 2, N, STATE, true);
  assert(slots_room(s, STATE, err) && slots_in_ram(s) == 1 && slots_in_dir(s) == 1);
  assert(slots_room(s, STATE, err) && slots_in_ram(s) == 1); /* there already */
  assert(!slots_room(s, 3 * STATE, err) && slots_in_ram(s) == 1); /* past the cap: refused, nothing moved */
  /* a conversation under min_tokens is not kept: asked first (conv.c), so its set-aside moves nothing (0.7.1: room
     was made for it - a kept one pushed to the folder, one there dropped - and then it was refused) */
  assert(slots_keeps(s, 1024) && !slots_keeps(s, 1023) && !slots_keeps(NULL, 1 << 20));
  assert(slots_evictions(s) == 0); /* (moved to the folder: kept, not evicted) */
  take_back(s, 1, N, STATE);
  slots_destroy(s);
  /* room with no folder: RAM's least recently used dropped, and counted (a set-aside's room made before its put) */
  ram = opts(NULL, 8, 0, 0, 7), ram.ram_bytes = 2 * STATE;
  assert((s = slots_create(&ram, err)));
  put(s, 1, N, STATE, true), put(s, 2, N, STATE, true);
  assert(slots_room(s, STATE, err) && slots_in_ram(s) == 1 && slots_evictions(s) == 1);
  int32_t *c1n = conv(1, N);
  assert(slots_find(s, c1n, N, 0, &len) < 0);
  free(c1n);
  put(s, 3, N, STATE, true);
  assert(slots_in_ram(s) == 2 && slots_evictions(s) == 1);
  ram.ram_bytes = 0; /* none in RAM, no folder: nothing kept */
  slots_destroy(s);
  assert((s = slots_create(&ram, err)));
  put(s, 1, N, STATE, false);
  slots_destroy(s);
  printf("  RAM's bytes cap: its least recently used to the folder; a state past it alone straight there (the others "
         "kept); with no folder, not kept; room made for a state to come (refused past the cap)\n");

  /* handed over, not copied: a byte of the buffer changed after the put comes back - the store's is the very one */
  assert((s = slots_create(&o, err)));
  int32_t *t9 = conv(9, N);
  uint8_t *b9 = state(9, STATE);
  bool kept9 = false;
  assert(slots_put(s, t9, N, b9, STATE, &kept9, err) && kept9);
  b9[STATE / 2] ^= 0x5A; /* (the store's now: a white-box probe of the hand-over) */
  int32_t *p9 = conv(9, N + 50);
  const int64_t id9 = slots_find(s, p9, N + 50, 0, &len);
  Taken t9k = {0};
  uint8_t *want9 = state(9, STATE);
  want9[STATE / 2] ^= 0x5A;
  assert(id9 >= 0 && slots_take_stream(s, id9, take_load, &t9k, err) && t9k.bytes == STATE &&
         memcmp(t9k.got, want9, STATE) == 0);
  free(t9k.got), free(want9), free(t9), free(p9);
  slots_destroy(s);

  /* streamed: straight to the folder from a save in pieces (RAM's room 0: none of it in RAM), taken back in pieces;
     a save failing part way not kept (no .tmp left); no folder, not kept */
  clear();
  SlotsOptions none = opts(dir, 8, 0, 0, 7);
  none.ram_bytes = 0;
  assert((s = slots_create(&none, err)));
  int32_t *t5 = conv(5, N);
  Saved sv = {state(5, 3 * STATE + 11), 3 * STATE + 11, UINT64_MAX};
  bool kept5 = false;
  assert(slots_put_stream(s, t5, N, sv.bytes, save_pieces, &sv, &kept5, err) && kept5);
  assert(slots_in_ram(s) == 0 && slots_in_dir(s) == 1 && files(".bin") == 1 && files(".meta") == 1 &&
         files(".tmp") == 0 && slots_dir_bytes(s) == sv.bytes);
  int32_t *p5 = conv(5, N + 50);
  const int64_t id5 = slots_find(s, p5, N + 50, 0, &len);
  Taken tk = {0};
  assert(id5 >= 0 && slots_take_stream(s, id5, take_load, &tk, err) && tk.bytes == sv.bytes &&
         memcmp(tk.got, sv.b, sv.bytes) == 0);
  assert(slots_in_dir(s) == 0 && files(".bin") == 0 && files(".meta") == 0);
  free(tk.got);
  Saved cut = {sv.b, sv.bytes, sv.bytes / 2};
  bool kept6 = true;
  assert(!slots_put_stream(s, t5, N, cut.bytes, save_pieces, &cut, &kept6, err) && !kept6);
  assert(slots_in_dir(s) == 0 && files(".bin") == 0 && files(".tmp") == 0 && files(".meta") == 0);
  slots_destroy(s);
  SlotsOptions ramonly = opts(NULL, 8, 0, 0, 7);
  assert((s = slots_create(&ramonly, err)));
  bool kept7 = true;
  assert(slots_put_stream(s, t5, N, sv.bytes, save_pieces, &sv, &kept7, err) && !kept7 && slots_in_ram(s) == 0);
  free(sv.b), free(t5), free(p5);
  slots_destroy(s);
  printf("  a state handed over, not copied: RAM's take-back the buffer put; streamed straight to the folder (none of "
         "it in RAM) and taken back in pieces, a save failing part way leaving nothing, no folder not kept\n");

  /* a put whose trim fails to write RAM's least recently used: the new one not kept, the folder's untouched (0.19.0
     review: the trim's drop moved the new one out of the last index, and the last - a folder entry - was dropped) */
  if (geteuid() != 0) /* (root writes a read-only folder) */
  {
    clear();
    SlotsOptions rw = opts(dir, 8, 0, 0, 7);
    rw.ram_bytes = 2 * STATE;
    assert((s = slots_create(&rw, err)));
    put(s, 1, N, STATE, true), put(s, 2, N, STATE * 3, true), put(s, 3, N, STATE * 3, true); /* RAM: 1; folder: 2, 3 */
    assert(slots_in_ram(s) == 1 && slots_in_dir(s) == 2);
    assert(chmod(dir, 0500) == 0);
    int32_t *t8 = conv(8, N);
    bool kept8 = true;
    assert(!slots_put(s, t8, N, state(8, 2 * STATE), 2 * STATE, &kept8, err) && !kept8);
    assert(chmod(dir, 0700) == 0);
    assert(slots_in_ram(s) == 0 && slots_in_dir(s) == 2);
    for (int k = 2; k <= 3; k++)
    {
      int32_t *p = conv(k, N + 50);
      assert(slots_find(s, p, N + 50, 0, &len) >= 0);
      free(p);
    }
    free(t8);
    slots_destroy(s);
    printf("  a put whose trim fails: the new one not kept, the folder's kept\n");
  }

  /* two identities sharing one folder with identical tokens do not overwrite each other's files */
  clear();
  SlotsOptions id_a = opts(dir, 1, 0, 0, 101), id_b = opts(dir, 1, 0, 0, 202);
  Slots *sa = slots_create(&id_a, err), *sb = slots_create(&id_b, err);
  assert(sa && sb);
  put(sa, 1, N, STATE, true);
  assert(slots_flush(sa, err));
  int32_t *t_same = conv(1, N);
  bool kept_b = false;
  assert(slots_put(sb, t_same, N, state(2, STATE), STATE, &kept_b, err) && kept_b && slots_flush(sb, err));
  free(t_same);
  assert(files(".bin") == 2 && files(".meta") == 2);
  slots_destroy(sa), slots_destroy(sb);
  assert((sa = slots_create(&id_a, err)) && slots_in_dir(sa) == 1);
  assert((sb = slots_create(&id_b, err)) && slots_in_dir(sb) == 1);
  take_back(sa, 1, N, STATE);
  slots_destroy(sa), slots_destroy(sb);
  printf("  shared folder: two identities with identical token prefixes keep distinct slot files\n");

  /* 0.25.0: slots_room must not wrap uint64_t addition when bytes is close to ram_bytes == UINT64_MAX */
  clear();
  SlotsOptions huge = opts(NULL, 4, 0, 0, 7);
  huge.ram_bytes = UINT64_MAX;
  assert((s = slots_create(&huge, err)));
  put(s, 1, N, STATE, true);
  assert(slots_in_ram(s) == 1);
  /* bytes = UINT64_MAX - STATE/2: slots_ram_bytes(s) + bytes would wrap below ram_bytes without overflow-safe subtraction */
  assert(slots_room(s, UINT64_MAX - STATE / 2, err));
  assert(slots_in_ram(s) == 0 && slots_evictions(s) == 1);
  slots_destroy(s);
  printf("  slots_room: overflow-safe check near UINT64_MAX\n");

  /* 0.27.1 (S5): slots_pin protects a chosen folder slot from self-eviction when conv_set_aside writes another */
  clear();
  SlotsOptions pin_o = opts(dir, 1, 1.0 * STATE / (1u << 30), 0, 7);
  pin_o.ram_bytes = 0; /* every put straight to folder */
  assert((s = slots_create(&pin_o, err)));
  put(s, 1, N, STATE, true);
  assert(slots_in_dir(s) == 1);
  int32_t *cp1 = conv(1, N), *cp2 = conv(2, N);
  int64_t pid = slots_find(s, cp1, N, 0, &len);
  assert(pid >= 0 && len == N);
  slots_pin(s, pid);
  put(s, 2, N, STATE, true); /* cap is 1*STATE; without pin, slot 1 would be evicted! */
  assert(slots_find(s, cp1, N, 0, &len) >= 0 && len == N);
  assert(slots_find(s, cp2, N, 0, &len) >= 0 && len == N);
  slots_pin(s, -1);
  free(cp1), free(cp2);
  slots_destroy(s);
  printf("  slots_pin: pinned folder slot protected from self-eviction during swap\n");

  /* a put the trim drops alone (no folder, RAM's one conversation pinned): not kept, so said */
  SlotsOptions ram1 = opts(NULL, 1, 4.0 * STATE / (1u << 30), 0, 7);
  assert((s = slots_create(&ram1, err)));
  put(s, 1, N, STATE, true);
  int32_t *cr1 = conv(1, N), *cr2 = conv(2, N);
  slots_pin(s, slots_find(s, cr1, N, 0, &len));
  put(s, 2, N, STATE, false);
  assert(slots_find(s, cr1, N, 0, &len) >= 0 && slots_find(s, cr2, N, 0, &len) < 0 && slots_in_ram(s) == 1);
  slots_pin(s, -1);
  free(cr1), free(cr2);
  slots_destroy(s);
  printf("  slots_pin: a put dropped by its own trim reported not kept\n");

  /* 0.29.0 (S7, S13, D3): finite options, n==0 refusal, per-identity lock, corrupt-identity cleanup,
     symlink refusal, non-destructive replacement on write fail, slots_room cap check, slots_flush newest-on-disk */
  {
    /* 1) !isfinite(gb) / !isfinite(days) refused */
    SlotsOptions bad_gb = opts(dir, 1, NAN, 0, 7);
    assert(!slots_create(&bad_gb, err));
    SlotsOptions inf_gb = opts(dir, 1, INFINITY, 0, 7);
    assert(!slots_create(&inf_gb, err));
    SlotsOptions bad_days = opts(dir, 1, 0, NAN, 7);
    assert(!slots_create(&bad_days, err));

    /* 2) per-identity flock: same identity refused while open, different identity allowed */
    clear();
    SlotsOptions id_same = opts(dir, 1, 0, 0, 303), id_diff = opts(dir, 1, 0, 0, 404);
    Slots *s1 = slots_create(&id_same, err);
    assert(s1);
    assert(!slots_create(&id_same, err) && err[0]); /* same identity locked out */
    Slots *s2 = slots_create(&id_diff, err);
    assert(s2); /* different identity still shares dir */
    slots_destroy(s2);
    slots_destroy(s1);
    assert((s1 = slots_create(&id_same, err))); /* lock released on destroy */
    slots_destroy(s1);

    /* 3) n == 0 refused cleanly even when min_tokens == 0 (frees caller state) */
    SlotsOptions min0 = opts(NULL, 2, 0, 0, 7);
    min0.min_tokens = 0;
    assert((s = slots_create(&min0, err)));
    int32_t dummy = 1;
    bool kept0 = true;
    assert(!slots_put(s, &dummy, 0, state(1, STATE), STATE, &kept0, err) && !kept0);
    slots_destroy(s);

    /* 4) corrupt .meta whose identity field got bit-flipped must be removed (not mistaken for foreign) */
    clear();
    assert((s = slots_create(&o, err)));
    put(s, 1, N, STATE, true);
    assert(slots_flush(s, err));
    slots_destroy(s);
    char mp[700];
    first(".meta", mp, sizeof mp);
    FILE *mf = fopen(mp, "r+b");
    assert(mf);
    uint64_t hdr[2];
    assert(fread(hdr, sizeof hdr, 1, mf) == 1);
    hdr[1] ^= 1ull; /* flip 1 bit in identity without updating FNV checksum */
    assert(fseek(mf, 0, SEEK_SET) == 0 && fwrite(hdr, sizeof hdr, 1, mf) == 1 && fclose(mf) == 0);
    assert((s = slots_create(&o, err)) && slots_in_dir(s) == 0 && files(".meta") == 0 && files(".bin") == 0);
    slots_destroy(s);

    /* 5) symlinked .meta rejected (not followed) */
    clear();
    char real_f[700], sym_m[700];
    snprintf(real_f, sizeof real_f, "%s/target", dir);
    FILE *tf = fopen(real_f, "wb");
    assert(tf && fwrite("junk", 1, 4, tf) == 4 && fclose(tf) == 0);
    snprintf(sym_m, sizeof sym_m, "%s/slot-00000000000000000000000000000001.meta", dir);
    assert(symlink(real_f, sym_m) == 0);
    assert((s = slots_create(&o, err)) && slots_in_dir(s) == 0);
    slots_destroy(s);

    /* 6) non-destructive replacement: failed write replacing existing disk slot keeps old slot intact */
    SlotsOptions ro_rep = opts(dir, 1, 0, 0, 7);
    ro_rep.ram_bytes = 0; /* straight to folder */
    if (geteuid() != 0) /* (root writes a read-only folder) */
    {
      clear();
      assert((s = slots_create(&ro_rep, err)));
      put(s, 1, N, STATE, true);
      assert(slots_in_dir(s) == 1);
      assert(chmod(dir, 0500) == 0);
      int32_t *tr1 = conv(1, N);
      bool kept_r = true;
      assert(!slots_put(s, tr1, N, state(9, STATE), STATE, &kept_r, err) && !kept_r);
      assert(chmod(dir, 0700) == 0);
      assert(slots_in_dir(s) == 1 && slots_find(s, tr1, N, 0, &len) >= 0);
      free(tr1);
      slots_destroy(s);
    }

    /* 6b) a put straight to the folder whose .meta cannot be written (a directory in its place): the new .bin
       removed too - no orphan uncounted in dir_bytes - and the store says so */
    clear();
    assert((s = slots_create(&ro_rep, err)));
    int32_t *tm = conv(2, N);
    char nm[SLOTS_NAME_CAP], blocker[700];
    slots_name_of(s, tm, N, nm);
    snprintf(blocker, sizeof blocker, "%s/%s.meta", dir, nm);
    assert(mkdir(blocker, 0700) == 0);
    bool kept_m = true;
    assert(!slots_put(s, tm, N, state(2, STATE), STATE, &kept_m, err) && !kept_m && err[0]);
    assert(files(".bin") == 0 && slots_in_dir(s) == 0 && slots_find(s, tm, N, 0, &len) < 0);
    assert(rmdir(blocker) == 0);
    free(tm);
    slots_destroy(s);

    /* 7) slots_room respects s->o.cap when the only RAM slot is pinned */
    SlotsOptions cap1 = opts(NULL, 1, 0, 0, 7);
    cap1.ram_bytes = 4 * STATE;
    assert((s = slots_create(&cap1, err)));
    put(s, 1, N, STATE, true);
    int32_t *cp = conv(1, N);
    slots_pin(s, slots_find(s, cp, N, 0, &len));
    assert(!slots_room(s, STATE, err)); /* cap == 1 is full & pinned -> must not claim room */
    slots_pin(s, -1);
    free(cp);
    slots_destroy(s);

    /* 8) slots_flush keeps the newest slot even when it went straight to disk (past_ram) */
    clear();
    SlotsOptions flush_o = opts(dir, 2, 1.0 * STATE / (1u << 30), 0, 7);
    flush_o.ram_bytes = STATE;
    assert((s = slots_create(&flush_o, err)));
    put(s, 1, N, STATE, true);     /* older, sits in RAM */
    put(s, 2, N, STATE * 2, true); /* newer, past_ram -> straight to folder (bigger than cap) */
    assert(slots_flush(s, err));
    int32_t *cf2 = conv(2, N);
    assert(slots_find(s, cf2, N, 0, &len) >= 0); /* newest slot kept, not evicted by older RAM flush */
    free(cf2);
    slots_destroy(s);
    printf("  0.29.0 hardening: finite opts, identity lock, corrupt/symlink cleanup, non-destructive replace, cap/flush\n");
  }

  /* 0.31.3: slots_pinned(), RAM-eviction-before-disk-unlink replacement safety, and last_stamp init on dir index */
  {
    assert(slots_pinned(NULL) == -1);
    clear();
    SlotsOptions p_o = opts(dir, 2, 0, 0, 7);
    assert((s = slots_create(&p_o, err)));
    assert(slots_pinned(s) == -1);
    put(s, 1, N, STATE, true);
    int32_t *cp1 = conv(1, N);
    const int64_t pid = slots_find(s, cp1, N, 0, &len);
    assert(pid >= 0);
    slots_pin(s, pid);
    assert(slots_pinned(s) == pid);
    slots_pin(s, -1);
    assert(slots_pinned(s) == -1);
    free(cp1);
    slots_destroy(s);

    /* in-RAM slots_put replacing an existing disk slot when RAM trim fails must leave the prior disk slot intact */
    if (geteuid() != 0)
    {
      clear();
      SlotsOptions r_o = opts(dir, 8, 0, 0, 7);
      r_o.ram_bytes = STATE;
      assert((s = slots_create(&r_o, err)));
      put(s, 1, N, STATE, true); /* RAM: 1 */
      put(s, 2, N, STATE, true); /* RAM: 2, disk: 1 */
      assert(slots_in_ram(s) == 1 && slots_in_dir(s) == 1);
      assert(chmod(dir, 0500) == 0);
      int32_t *t1 = conv(1, N);
      bool kept1 = true;
      /* replacing slot 1 (in RAM) forces evicting slot 2 to read-only dir -> fails before touching disk slot 1 */
      assert(!slots_put(s, t1, N, state(9, STATE), STATE, &kept1, err) && !kept1);
      assert(chmod(dir, 0700) == 0);
      assert(slots_in_dir(s) == 1);
      free(t1);
      take_back(s, 1, N, STATE); /* original disk bytes of slot 1 preserved intact */
      slots_destroy(s);
    }

    /* slots_index_dir initializes last_stamp from restored clamped_used so same-second new puts outrank restored slots */
    clear();
    SlotsOptions cs_o = opts(dir, 1, 1.0 * STATE / (1u << 30), 0, 7);
    assert((s = slots_create(&cs_o, err)));
    put(s, 1, N, STATE, true);
    assert(slots_flush(s, err));
    slots_destroy(s);
    assert((s = slots_create(&cs_o, err)) && slots_in_dir(s) == 1);
    put(s, 2, N, STATE, true);
    assert(slots_flush(s, err)); /* cap=1*STATE -> older restored slot 1 evicted, newly put slot 2 kept */
    int32_t *cs1 = conv(1, N), *cs2 = conv(2, N);
    assert(slots_find(s, cs1, N, 0, &len) < 0 && slots_find(s, cs2, N, 0, &len) >= 0);
    free(cs1), free(cs2);
    slots_destroy(s);
    printf("  0.31.3: slots_pinned, non-destructive RAM-trim replace, and indexed last_stamp monotonicity ok\n");
  }

  /* 0.34.3: non-destructive slots_read_stream (RAM + disk + LRU bump) and async background spill writer */
  {
    /* 1) slots_read_stream keeps slot alive across repeated reads (RAM and disk) and bumps LRU recency */
    clear();
    SlotsOptions ro = opts(dir, 2, 0, 0, 7);
    assert((s = slots_create(&ro, err)));
    put(s, 1, N, STATE, true);
    put(s, 2, N, STATE, true);
    int32_t *p1 = conv(1, N + 50), *p2 = conv(2, N + 50);
    int64_t id1 = slots_find(s, p1, N + 50, 0, &len);
    assert(id1 >= 0 && len == N);
    for (int rep = 0; rep < 3; rep++)
    {
      Taken t = {0};
      assert(slots_read_stream(s, id1, take_load, &t, err) && t.bytes == STATE);
      uint8_t *want = state(1, STATE);
      assert(memcmp(t.got, want, STATE) == 0);
      free(t.got), free(want);
      assert(slots_in_ram(s) == 2 && slots_find(s, p1, N + 50, 0, &len) == id1);
    }
    /* Reading slot 1 bumped its recency past slot 2, so putting slot 3 spills slot 2 (not slot 1) to disk */
    put(s, 3, N, STATE, true);
    assert(slots_in_ram(s) == 2 && slots_in_dir(s) == 1);
    int64_t id2 = slots_find(s, p2, N + 50, 0, &len);
    assert(id2 >= 0);
    /* Non-destructive read from disk keeps files intact for repeated reads */
    for (int rep = 0; rep < 2; rep++)
    {
      Taken t = {0};
      assert(slots_read_stream(s, id2, take_load, &t, err) && t.bytes == STATE);
      uint8_t *want = state(2, STATE);
      assert(memcmp(t.got, want, STATE) == 0);
      free(t.got), free(want);
      assert(slots_in_dir(s) == 1 && files(".bin") == 1 && files(".meta") == 1);
    }
    free(p1), free(p2);
    slots_destroy(s);

    /* 2) async_spill: background disk spills, immediate RAM read while spilling, replace/take during spill, flush */
    clear();
    SlotsOptions ao = opts(dir, 1, 0, 0, 7);
    ao.async_spill = true;
    assert((s = slots_create(&ao, err)));
    const uint64_t big = 256u * 1024u;
    for (int k = 1; k <= 6; k++)
      put(s, k, N, big, true); /* cap=1 -> spills 1..5 asynchronously while 6 stays in RAM */
    assert(slots_in_ram(s) == 1 && slots_in_dir(s) == 5 && slots_dir_bytes(s) == 5 * big);
    /* Immediate non-destructive read of every spilled entry (some still in-flight in RAM, some on disk) */
    for (int k = 1; k <= 6; k++)
    {
      int32_t *pk = conv(k, N + 50);
      int64_t idk = slots_find(s, pk, N + 50, 0, &len);
      assert(idk >= 0 && len == N);
      Taken t = {0};
      assert(slots_read_stream(s, idk, take_load, &t, err) && t.bytes == big);
      uint8_t *want = state(k, big);
      assert(memcmp(t.got, want, big) == 0);
      free(t.got), free(want), free(pk);
    }
    /* Replace an entry that may be spilling, and take another while spilling */
    put(s, 3, N, big, true);
    take_back(s, 4, N, big);
    assert(slots_flush(s, err));
    assert(slots_in_ram(s) == 0 && slots_in_dir(s) == 5 && files(".bin") == 5 && files(".meta") == 5);
    slots_destroy(s);
    /* Reopen and verify all 5 persisted entries load bit-identically */
    assert((s = slots_create(&ao, err)) && slots_in_dir(s) == 5);
    for (int k = 1; k <= 6; k++)
    {
      if (k == 4)
        continue;
      int32_t *pk = conv(k, N + 50);
      int64_t idk = slots_find(s, pk, N + 50, 0, &len);
      assert(idk >= 0 && len == N);
      Taken t = {0};
      assert(slots_read_stream(s, idk, take_load, &t, err) && t.bytes == big);
      uint8_t *want = state(k, big);
      assert(memcmp(t.got, want, big) == 0);
      free(t.got), free(want), free(pk);
    }
    slots_destroy(s);

    /* 3) async_spill destroy mid-flight without flush: no leaks, no races, clean shutdown */
    clear();
    assert((s = slots_create(&ao, err)));
    for (int k = 1; k <= 8; k++)
      put(s, k, N, big, true);
    slots_destroy(s);
    printf("  0.34.3: slots_read_stream (non-destructive + LRU) and async_spill background writer ok\n");
  }

  /* 0.35.2 hardening: ghost-entry cancel, unified RAM+inflight cap, prompt reap, broken-.bin drop, LRU determinism */
  {
    /* P0-1: cancelled/failed async spill overwritten by failing slots_put_stream leaves no ghost entry */
    if (geteuid() != 0)
    {
      clear();
      SlotsOptions g_o = opts(dir, 1, 0, 0, 7);
      g_o.async_spill = true;
      assert((s = slots_create(&g_o, err)));
      put(s, 1, N, STATE, true); /* shorter valid prefix flushed to disk first */
      assert(slots_flush(s, err) && slots_in_dir(s) == 1);
      put(s, 1, N + 100, STATE, true); /* longer prefix in RAM (cap=1) */
      assert(chmod(dir, 0500) == 0);   /* force async spill & overwrite write to fail deterministically */
      put(s, 2, N, STATE, true);       /* evicts longer conv 1 into async spill */
      int32_t *tlong = conv(1, N + 100);
      Saved sv0 = {state(1, STATE), STATE, 0};
      bool kept_g = true;
      assert(!slots_put_stream(s, tlong, N + 100, STATE, save_pieces, &sv0, &kept_g, err) && !kept_g);
      assert(chmod(dir, 0700) == 0);
      /* Ghost must NOT remain: only the shorter valid N-token prefix is in dir and findable */
      assert(slots_in_dir(s) == 1 && slots_dir_bytes(s) == STATE);
      int64_t fid = slots_find(s, tlong, N + 100, 0, &len);
      assert(fid >= 0 && len == N);
      Taken tg = {0};
      assert(slots_read_stream(s, fid, take_load, &tg, err) && tg.bytes == STATE);
      free(tg.got), free(sv0.b), free(tlong);
      slots_destroy(s);
    }

    /* P1-3: unified RAM + inflight_bytes budget never exceeds o.ram_bytes, and slots_read_stream reaps completed spills */
    clear();
    const uint64_t big = 512u * 1024u;
    SlotsOptions u_o = opts(dir, 8, 0, 0, 7);
    u_o.ram_bytes = 2 * big;
    u_o.async_spill = true;
    assert((s = slots_create(&u_o, err)));
    for (int k = 1; k <= 6; k++)
    {
      put(s, k, N, big, true);
      assert(s->ram_bytes + s->inflight_bytes <= u_o.ram_bytes);
      assert(slots_ram_bytes(s) <= u_o.ram_bytes);
    }
    slots_destroy(s);

    clear();
    SlotsOptions rp_o = opts(dir, 1, 0, 0, 7);
    rp_o.async_spill = true;
    assert((s = slots_create(&rp_o, err)));
    put(s, 1, N, STATE, true);
    put(s, 2, N, STATE, true); /* spills 1 asynchronously */
    /* Wait for tiny 4 KiB spill to finish on worker, then verify slots_read_stream reaps it */
    usleep(50000);
    int32_t *p2r = conv(2, N + 10);
    int64_t id2r = slots_find(s, p2r, N + 10, 0, &len);
    assert(id2r >= 0);
    Taken tr = {0};
    assert(slots_read_stream(s, id2r, take_load, &tr, err));
    free(tr.got), free(p2r);
    assert(s->inflight_n == 0 && s->inflight_bytes == 0);
    slots_destroy(s);

    /* P1-6: missing/truncated .bin drops broken entry (unshadowing shorter prefix); load() refusal preserves valid slot */
    clear();
    SlotsOptions io_o = opts(dir, 2, 0, 0, 7);
    assert((s = slots_create(&io_o, err)));
    put(s, 1, N, STATE, true);
    put(s, 1, N + 100, STATE, true);
    assert(slots_flush(s, err) && slots_in_dir(s) == 2 && slots_dir_bytes(s) == 2 * STATE);
    int32_t *p1long = conv(1, N + 100);
    char long_nm[SLOTS_NAME_CAP], bin_p[700];
    slots_name_of(s, p1long, N + 100, long_nm);
    snprintf(bin_p, sizeof bin_p, "%s/%s.bin", dir, long_nm);
    /* First: load() refusal on intact .bin must preserve slot */
    int64_t lid = slots_find(s, p1long, N + 100, 0, &len);
    assert(lid >= 0 && len == N + 100);
    assert(!slots_read_stream(s, lid, refuse_load, NULL, err));
    assert(slots_in_dir(s) == 2 && slots_dir_bytes(s) == 2 * STATE && files(".bin") == 2);
    Taken tok = {0};
    assert(slots_read_stream(s, lid, take_load, &tok, err) && tok.bytes == STATE);
    free(tok.got);
    /* Second: unlinking .bin externally -> slots_read_stream drops broken slot and falls back to N-token prefix */
    assert(unlink(bin_p) == 0);
    tok = (Taken){0};
    assert(!slots_read_stream(s, lid, take_load, &tok, err));
    free(tok.got);
    assert(slots_in_dir(s) == 1 && slots_dir_bytes(s) == STATE && files(".meta") == 1);
    int64_t sid = slots_find(s, p1long, N + 100, 0, &len);
    assert(sid >= 0 && len == N);
    /* Third: truncated .bin -> slots_read_stream drops broken slot */
    char short_nm[SLOTS_NAME_CAP];
    slots_name_of(s, p1long, N, short_nm);
    snprintf(bin_p, sizeof bin_p, "%s/%s.bin", dir, short_nm);
    assert(truncate(bin_p, STATE / 2) == 0);
    tok = (Taken){0};
    assert(!slots_read_stream(s, sid, take_load, &tok, err));
    free(tok.got);
    assert(slots_in_dir(s) == 0 && slots_dir_bytes(s) == 0 && files(".bin") == 0 && files(".meta") == 0);
    free(p1long);
    slots_destroy(s);

    /* P1-8: deterministic slots_lru tie-break independent of entry order */
    SlotsOptions tie_o = opts(NULL, 4, 0, 0, 7);
    assert((s = slots_create(&tie_o, err)));
    put(s, 1, N, STATE, true);
    put(s, 2, N, STATE, true);
    s->e[0].used = s->e[1].used = 123456789ull;
    const char *want_nm = strcmp(s->e[0].name, s->e[1].name) < 0 ? s->e[0].name : s->e[1].name;
    char want_copy[SLOTS_NAME_CAP];
    memcpy(want_copy, want_nm, sizeof want_copy);
    int64_t lru1 = slots_lru(s, false, -1);
    assert(lru1 >= 0 && strcmp(s->e[lru1].name, want_copy) == 0);
    Entry tmp_e = s->e[0];
    s->e[0] = s->e[1];
    s->e[1] = tmp_e;
    int64_t lru2 = slots_lru(s, false, -1);
    assert(lru2 >= 0 && strcmp(s->e[lru2].name, want_copy) == 0);
    slots_destroy(s);

    /* P1-4 + P1-2 + P1-3: slots_touch (exact match + LRU bump + prefix/miss false), slots_poll, slots_room unified cap,
       and O(1) cancel of unstarted queued async spills */
    clear();
    SlotsOptions tc_o = opts(dir, 2, 0, 0, 7);
    tc_o.async_spill = true;
    tc_o.ram_bytes = 2 * big;
    assert((s = slots_create(&tc_o, err)));
    put(s, 1, N, big, true);
    put(s, 2, N, big, true);
    int32_t *t1 = conv(1, N), *t1_short = conv(1, N - 1), *t9 = conv(9, N);
    assert(!slots_touch(NULL, t1, N) && !slots_touch(s, t1, 0));
    assert(!slots_touch(s, t1_short, N - 1) && !slots_touch(s, t9, N)); /* prefix / miss -> false */
    assert(slots_touch(s, t1, N));                                      /* exact match -> true & bumps recency */
    /* slots_room honors unified ram_bytes + inflight_bytes <= o.ram_bytes, and spills slot 2 (not touched slot 1) */
    assert(slots_room(s, big, err));
    assert(s->ram_bytes + s->inflight_bytes <= big && slots_in_ram(s) == 1);
    assert(slots_touch(s, t1, N)); /* slot 1 still in RAM (touched) */
    free(t1), free(t1_short), free(t9);
    slots_destroy(s);

    /* slots_poll reaps completed async spills; O(1) cancel of queued spills on trim/take/drop leaves no leaks */
    clear();
    SlotsOptions q_o = opts(dir, 1, 2.0 * big / (1u << 30), 0, 7);
    q_o.async_spill = true;
    assert((s = slots_create(&q_o, err)));
    for (int k = 1; k <= 6; k++)
      put(s, k, N, big, true); /* cap=1 spills asynchronously, dir cap=2*big cancels & trims queued spills */
    assert(slots_dir_bytes(s) <= 2 * big);
    usleep(50000);
    slots_poll(s);
    assert(s->inflight_n == 0 && s->inflight_bytes == 0);
    assert(slots_flush(s, err));
    slots_destroy(s);

    /* slots_shared: NULL/0, RAM + dir entries, fast-reject at best and earlier-mismatch fallback */
    clear();
    SlotsOptions sh_o = opts(dir, 2, 0, 0, 7);
    sh_o.min_tokens = 4;
    assert((s = slots_create(&sh_o, err)));
    int32_t a[16], b[16], c[16], q[16];
    for (int i = 0; i < 16; i++)
      a[i] = 100 + i, b[i] = i < 10 ? 100 + i : 200 + i, c[i] = i == 5 ? 999 : (i < 12 ? 100 + i : 300 + i),
      q[i] = i < 10 ? 100 + i : 400 + i;
    bool kept_sh = false;
    assert(slots_put(s, a, 16, state(1, STATE), STATE, &kept_sh, err) && kept_sh);
    assert(slots_put(s, b, 16, state(2, STATE), STATE, &kept_sh, err) && kept_sh);
    assert(slots_put(s, c, 16, state(3, STATE), STATE, &kept_sh, err) && kept_sh); /* spills a to dir */
    assert(slots_shared(NULL, q, 16) == 0 && slots_shared(s, NULL, 16) == 0 && slots_shared(s, q, 0) == 0);
    assert(slots_shared(s, q, 16) == 10); /* b & dir-entry a match 10; c matches index 10 but differs at index 5 */
    q[10] = a[10], q[11] = a[11];
    assert(slots_shared(s, q, 16) == 12); /* dir-entry a beats RAM-entry b (10) and c (differs at 5) */
    q[0] = 777;
    assert(slots_shared(s, q, 16) == 0);
    slots_destroy(s);
    printf("  0.35.2 hardening: ghost cancel, unified RAM+inflight, prompt reap, touch/poll, broken-.bin drop, LRU tie-break, slots_shared ok\n");
  }

  printf("[test_slots] ok\n");
  return 0;
}
