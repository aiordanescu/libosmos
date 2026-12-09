/* a kept conversation put, found and streamed (osmos/serve/slots.h, slots_impl.h): a state into RAM or the
   folder, the longest prefix found, a state streamed in and out in pieces, RAM's flushed, room made */
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "osmos/serve/slots.h"
#include "osmos/err.h"
#include "slots_impl.h"

static bool same(const Entry *e, const int32_t *t, uint32_t n)
{
  return e->n == n && !memcmp(e->tokens, t, (uint64_t)n * sizeof *t);
}

/* 128-bit slot filename hash (two independent FNV-1a passes + length mix) */
static void slot_name(const Slots *s, const int32_t *tokens, uint32_t n, char out[NAME])
{
  const uint64_t bytes = (uint64_t)n * sizeof *tokens;
  uint64_t h1 = slots_fnv(&s->o.identity, sizeof s->o.identity, FNV_SEED);
  h1 = slots_fnv(tokens, bytes, h1);
  uint64_t h2 = slots_fnv(&n, sizeof n, FNV_SEED2);
  h2 = slots_fnv(&s->o.identity, sizeof s->o.identity, h2);
  for (uint32_t i = n; i-- > 0;)
    h2 = slots_fnv(&tokens[i], sizeof *tokens, h2);
  snprintf(out, NAME, "slot-%016llx%016llx", (unsigned long long)h1, (unsigned long long)h2);
}

/* drop any existing entry with identical tokens OR identical filename (prevents file aliasing) */
static void drop_existing(Slots *s, const int32_t *tokens, uint32_t n, const char *name)
{
  for (uint32_t i = 0; i < s->n;)
    if (same(&s->e[i], tokens, n) || !strcmp(s->e[i].name, name))
    {
      if (!s->e[i].state)
        slots_unlink_entry(s, s->e[i].name);
      slots_drop(s, i);
    }
    else
      i++;
}

bool slots_keeps(const Slots *s, uint32_t n) { return s && n >= s->o.min_tokens; }

bool slots_put(Slots *s, const int32_t *tokens, uint32_t n, void *state, uint64_t bytes, bool *kept,
               char err[OSMOS_ERR])
{
  if (kept)
    *kept = false;
  if (!s || !tokens || !state || !bytes)
    return free(state), slots_fail(err, "no store, tokens or state");
  const bool past_ram = bytes > s->o.ram_bytes; /* RAM could not hold it alone: the folder's, or not kept */
  if (n < s->o.min_tokens || (past_ram && !s->dir))
    return free(state), true;
  char name[NAME];
  slot_name(s, tokens, n, name);
  drop_existing(s, tokens, n, name);
  Entry e = {malloc((uint64_t)n * sizeof *tokens), n, state, bytes, slots_stamp(), {0}};
  if (!e.tokens || !slots_grow(s))
  {
    free(e.tokens), free(state);
    return slots_fail(err, "out of memory");
  }
  memcpy(e.tokens, tokens, (uint64_t)n * sizeof *tokens);
  memcpy(e.name, name, sizeof e.name);
  s->e[s->n++] = e;
  if (past_ram) /* straight to the folder: the ones in RAM stay */
  {
    if (!slots_to_dir(s, s->n - 1))
      return slots_drop(s, s->n - 1), slots_fail(err, "a conversation could not be written to the folder");
    slots_trim_dir(s, s->n - 1);
  }
  if (!slots_trim_ram(s))
  {
    /* this one not kept if still in RAM: found by name, since a failed trim's drop moved it out of s->n - 1 (and
       one trimmed to the folder before the failure stays there) */
    for (uint32_t i = 0; i < s->n; i++)
      if (s->e[i].state && !strcmp(s->e[i].name, e.name))
      {
        slots_drop(s, i);
        break;
      }
    return slots_fail(err, "a conversation could not be written to the folder");
  }
  for (uint32_t i = 0; kept && i < s->n; i++) /* kept: still held (RAM or folder) - the trim may have dropped it alone,
                                                  every other RAM conversation pinned */
    if (!strcmp(s->e[i].name, e.name))
      *kept = true;
  return true;
}

int64_t slots_find(const Slots *s, const int32_t *prompt, uint32_t n, uint32_t beyond, uint32_t *len)
{
  int64_t best = -1;
  for (uint32_t i = 0; s && prompt && i < s->n; i++)
  {
    const Entry *e = &s->e[i];
    if (e->n > n || e->n <= beyond || (best >= 0 && e->n <= s->e[best].n))
      continue;
    if (!memcmp(e->tokens, prompt, (uint64_t)e->n * sizeof *prompt))
      best = i;
  }
  if (best >= 0 && len)
    *len = s->e[best].n;
  return best;
}

/* a file as a state's sink or source: its bytes in order, counted */
typedef struct
{
  FILE *f;
  uint64_t done;
} FilePieces;

static bool file_sink(void *ctx, const void *bytes, uint64_t n)
{
  FilePieces *p = ctx;
  if (fwrite(bytes, 1, n, p->f) != n)
    return false;
  p->done += n;
  return true;
}

static bool file_source(void *ctx, void *bytes, uint64_t n)
{
  FilePieces *p = ctx;
  if (fread(bytes, 1, n, p->f) != n)
    return false;
  p->done += n;
  return true;
}

/* RAM's state as a source */
typedef struct
{
  const uint8_t *p;
  uint64_t at, n;
} MemPieces;

static bool mem_source(void *ctx, void *bytes, uint64_t n)
{
  MemPieces *m = ctx;
  if (n > m->n - m->at)
    return false;
  memcpy(bytes, m->p + m->at, n), m->at += n;
  return true;
}

bool slots_put_stream(Slots *s, const int32_t *tokens, uint32_t n, uint64_t bytes, SlotsSave save, void *ctx,
                      bool *kept, char err[OSMOS_ERR])
{
  if (kept)
    *kept = false;
  if (!s || !tokens || !save || !bytes)
    return slots_fail(err, "no store, tokens or save");
  if (n < s->o.min_tokens || !s->dir)
    return true;
  char name[NAME];
  slot_name(s, tokens, n, name);
  drop_existing(s, tokens, n, name);
  Entry e = {malloc((uint64_t)n * sizeof *tokens), n, NULL, bytes, slots_stamp(), {0}};
  if (!e.tokens || !slots_grow(s))
    return free(e.tokens), slots_fail(err, "out of memory");
  memcpy(e.tokens, tokens, (uint64_t)n * sizeof *tokens);
  memcpy(e.name, name, sizeof e.name);
  char bin[4096], tmp[4200];
  if (!slots_path(s, e.name, ".bin", bin, sizeof bin))
    return free(e.tokens), slots_fail(err, "a slot path is too long");
  const int tw = snprintf(tmp, sizeof tmp, "%s.%ld.tmp", bin, (long)getpid());
  if (tw <= 0 || (size_t)tw >= sizeof tmp)
    return free(e.tokens), slots_fail(err, "a slot path is too long");
  FilePieces fp = {fopen(tmp, "wb"), 0};
  bool ok = fp.f && save(ctx, file_sink, &fp) && fp.done == bytes && fflush(fp.f) == 0 && fsync(fileno(fp.f)) == 0;
  if (fp.f && fclose(fp.f) != 0)
    ok = false;
  if (!ok || rename(tmp, bin) != 0)
  {
    unlink(tmp), free(e.tokens);
    return slots_fail(err, "a conversation's state could not be written to the folder");
  }
  s->e[s->n++] = e;
  if (!slots_write_meta(s, &s->e[s->n - 1]))
  {
    slots_unlink_entry(s, s->e[s->n - 1].name), slots_drop(s, s->n - 1);
    return slots_fail(err, "a conversation's .meta could not be written");
  }
  slots_trim_dir(s, s->n - 1);
  if (kept)
    *kept = true;
  return true;
}

bool slots_take_stream(Slots *s, int64_t id, SlotsLoad load, void *ctx, char err[OSMOS_ERR])
{
  if (!s || id < 0 || (uint64_t)id >= s->n || !load)
    return slots_fail(err, "no such conversation, or no load");
  Entry *e = &s->e[id];
  bool ok;
  if (e->state) /* RAM's */
  {
    MemPieces m = {e->state, 0, e->bytes};
    ok = load(ctx, e->bytes, mem_source, &m) && m.at == e->bytes;
  }
  else /* the folder's: read in pieces, its files removed */
  {
    char p[4096];
    FilePieces fp = {slots_path(s, e->name, ".bin", p, sizeof p) ? fopen(p, "rb") : NULL, 0};
    ok = fp.f && load(ctx, e->bytes, file_source, &fp) && fp.done == e->bytes;
    if (fp.f)
      fclose(fp.f);
    slots_unlink_entry(s, e->name);
  }
  slots_drop(s, (uint32_t)id);
  return ok || slots_fail(err, "a kept conversation's state could not be taken back");
}

bool slots_flush(Slots *s, char err[OSMOS_ERR])
{
  if (!s || !s->dir)
    return slots_fail(err, "no folder");
  int64_t last = -1;
  uint64_t newest = 0;
  for (uint32_t i = 0; i < s->n; i++)
  {
    if (!s->e[i].state)
      continue;
    if (!slots_to_dir(s, i))
    {
      slots_drop(s, i);
      s->evictions++;
      return slots_fail(err, "a conversation could not be written to the folder");
    }
    if (s->e[i].used >= newest)
      newest = s->e[i].used, last = i;
  }
  slots_trim_dir(s, last); /* (the most recently used kept: the last a run set aside) */
  return true;
}

bool slots_room(Slots *s, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!s || bytes > s->o.ram_bytes)
    return slots_fail(err, "a state larger than RAM's room for kept conversations");
  while (slots_ram_bytes(s) > s->o.ram_bytes - bytes)
  {
    const int64_t i = slots_lru(s, false, -1);
    if (i < 0)
      return slots_fail(err, "a pinned conversation holds RAM");
    if (!s->dir)
      slots_drop(s, (uint32_t)i), s->evictions++;
    else if (!slots_to_dir(s, (uint32_t)i))
    {
      slots_drop(s, (uint32_t)i), s->evictions++;
      return slots_fail(err, "a conversation could not be written to the folder");
    }
    else
      slots_trim_dir(s, i);
  }
  return true;
}
