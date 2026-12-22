/* a kept conversation put, found, streamed and flushed (osmos/serve/slots.h, slots_impl.h) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "slots_impl.h"

static bool same(const Entry *e, const int32_t *t, uint32_t n)
{
  return e->n == n && e->tokens[0] == t[0] && e->tokens[n - 1] == t[n - 1] &&
         !memcmp(e->tokens, t, (uint64_t)n * sizeof *t);
}

/* drop any existing entry with identical tokens OR identical filename; unlink_disk false when the new files already
   atomically replaced the same filename on disk */
static void drop_existing(Slots *s, const int32_t *tokens, uint32_t n, const char *name, bool unlink_disk)
{
  for (uint32_t i = 0; i < s->n;)
    if (same(&s->e[i], tokens, n) || !strcmp(s->e[i].name, name))
    {
      const bool rm = unlink_disk || strcmp(s->e[i].name, name) != 0;
      if (s->e[i].spill)
        (void)slots_async_wait_entry(s, i, true, rm);
      else if (!s->e[i].state && rm)
        slots_unlink_entry(s, s->e[i].name);
      slots_drop(s, i);
    }
    else
      i++;
}

/* commit an already-written .bin entry to disk (.meta write, atomic replace, dir cap trim); cleans up on error */
static bool commit_dir_entry(Slots *s, Entry *e, const int32_t *tokens, uint32_t n, const char *name, bool *kept,
                             char err[OSMOS_ERR])
{
  if (!slots_write_meta(s, e))
  {
    /* .bin already renamed over any prior entry of the same name: neither left, no orphan .bin uncounted in dir_bytes */
    slots_unlink_entry(s, e->name);
    drop_existing(s, tokens, n, name, false);
    free(e->tokens);
    return slots_fail(err, "a conversation's .meta could not be written");
  }
  drop_existing(s, tokens, n, name, false);
  e->state = NULL;
  s->e[s->n++] = *e;
  s->dir_bytes += e->bytes;
  slots_trim_dir(s, (int64_t)(s->n - 1));
  if (kept)
    *kept = true;
  return true;
}

/* evict unpinned RAM LRU entries (and wait on inflight spills) until a new RAM entry of `bytes` fits within both
   o.cap and unified o.ram_bytes (ram_bytes + inflight_bytes), excluding any existing RAM entry we will replace */
static bool make_ram_space_before_put(Slots *s, const int32_t *tokens, uint32_t n, const char *name, uint64_t bytes,
                                      bool *can_fit)
{
  *can_fit = true;
  const uint64_t room = s->o.ram_bytes - bytes;
  for (;;)
  {
    slots_async_reap(s);
    uint32_t dup_n = 0;
    uint64_t dup_b = 0;
    for (uint32_t i = 0; i < s->n; i++)
      if (s->e[i].state && (same(&s->e[i], tokens, n) || !strcmp(s->e[i].name, name)))
        dup_n++, dup_b += s->e[i].bytes;
    const uint32_t after_n = s->n_ram - dup_n + 1u;
    const uint64_t after_b = (s->ram_bytes - dup_b) + s->inflight_bytes;
    if (after_n <= s->o.cap && after_b <= room)
      return true;
    if (after_n <= s->o.cap && s->inflight_n > 0)
    {
      (void)slots_async_wait_oldest(s);
      continue;
    }
    int64_t victim = -1;
    for (uint32_t i = 0; i < s->n; i++)
      if (s->e[i].state && (int64_t)i != s->pin && !same(&s->e[i], tokens, n) && strcmp(s->e[i].name, name) != 0 &&
          (victim < 0 || slots_entry_older(&s->e[i], &s->e[victim])))
        victim = (int64_t)i;
    if (victim < 0)
    {
      *can_fit = false; /* only pinned RAM entries remain: caller drops the new entry without failing */
      return true;
    }
    if (!slots_evict_ram_idx(s, (uint32_t)victim))
      return false;
  }
}

bool slots_keeps(const Slots *s, uint32_t n) { return s && n > 0 && n >= s->o.min_tokens; }

bool slots_put(Slots *s, const int32_t *tokens, uint32_t n, void *state, uint64_t bytes, bool *kept,
               char err[OSMOS_ERR])
{
  if (kept)
    *kept = false;
  if (!s || !tokens || !n || !state || !bytes)
    return free(state), slots_fail(err, "no store, tokens or state");
  slots_async_reap(s);
  const bool past_ram = bytes > s->o.ram_bytes; /* RAM could not hold it alone: the folder's, or not kept */
  if (n < s->o.min_tokens || (past_ram && !s->dir))
    return free(state), true;
  char name[SLOTS_NAME_CAP];
  slots_name_of(s, tokens, n, name);
  Entry e = {malloc((uint64_t)n * sizeof *tokens), n, state, NULL, bytes, slots_stamp(s), {0}};
  if (!e.tokens || !slots_grow(s))
    return free(e.tokens), free(state), slots_fail(err, "out of memory");
  memcpy(e.tokens, tokens, (uint64_t)n * sizeof *tokens);
  memcpy(e.name, name, sizeof e.name);
  if (past_ram) /* straight to the folder atomically BEFORE dropping any prior entry */
  {
    slots_async_cancel_name(s, name);
    const bool bin = slots_write_bin(s, e.name, state, bytes);
    free(state);
    if (!bin) /* (the tmp file's: any prior .bin of this name untouched) */
      return free(e.tokens), slots_fail(err, "a conversation could not be written to the folder");
    return commit_dir_entry(s, &e, tokens, n, name, kept, err);
  }
  /* trim RAM BEFORE dropping/unlinking any prior disk slot of the same name (ENOSPC preserves prior disk slot) */
  bool can_fit = false;
  if (!make_ram_space_before_put(s, tokens, n, name, bytes, &can_fit))
    return free(e.tokens), free(state), slots_fail(err, "a conversation could not be written to the folder");
  if (!can_fit)
    return free(e.tokens), free(state), true;
  drop_existing(s, tokens, n, name, true);
  s->e[s->n++] = e;
  s->n_ram++, s->ram_bytes += bytes;
  if (kept)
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
    /* O(1) endpoint reject before scanning long prefixes */
    if (e->tokens[e->n - 1] != prompt[e->n - 1] || e->tokens[0] != prompt[0])
      continue;
    if (!memcmp(e->tokens, prompt, (uint64_t)e->n * sizeof *prompt))
      best = i;
  }
  if (best >= 0 && len)
    *len = s->e[best].n;
  return best;
}

bool slots_touch(Slots *s, const int32_t *tokens, uint32_t n)
{
  if (!s || !tokens || !n)
    return false;
  slots_async_reap(s);
  for (uint32_t i = 0; i < s->n; i++)
    if (same(&s->e[i], tokens, n))
    {
      s->e[i].used = slots_stamp(s);
      return true;
    }
  return false;
}

void slots_poll(Slots *s)
{
  if (s)
    slots_async_reap(s);
}

uint32_t slots_shared(const Slots *s, const int32_t *prompt, uint32_t n)
{
  uint32_t best = 0;
  for (uint32_t i = 0; s && prompt && i < s->n; i++)
  {
    const Entry *e = &s->e[i];
    const uint32_t m = e->n < n ? e->n : n;
    if (m <= best || e->tokens[best] != prompt[best])
      continue;
    uint32_t k = 0;
    while (k < m && e->tokens[k] == prompt[k])
      k++;
    best = k > best ? k : best;
  }
  return best;
}

typedef struct FilePieces
{
  FILE *f;
  uint64_t done;
  uint64_t limit;
  bool io_err;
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
  if (n > p->limit - p->done)
    return false; /* caller asked past state's bytes: not a backing-file I/O error */
  if (fread(bytes, 1, n, p->f) != n)
  {
    p->io_err = true;
    return false;
  }
  p->done += n;
  return true;
}

typedef struct MemPieces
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
  if (!s || !tokens || !n || !save || !bytes)
    return slots_fail(err, "no store, tokens or save");
  slots_async_reap(s);
  if (n < s->o.min_tokens || !s->dir)
    return true;
  char name[SLOTS_NAME_CAP];
  slots_name_of(s, tokens, n, name);
  slots_async_cancel_name(s, name);
  Entry e = {malloc((uint64_t)n * sizeof *tokens), n, NULL, NULL, bytes, slots_stamp(s), {0}};
  if (!e.tokens || !slots_grow(s))
    return free(e.tokens), slots_fail(err, "out of memory");
  memcpy(e.tokens, tokens, (uint64_t)n * sizeof *tokens);
  memcpy(e.name, name, sizeof e.name);
  char bin_fn[SLOTS_NAME_CAP + 16], tmp_fn[SLOTS_NAME_CAP + 64];
  snprintf(bin_fn, sizeof bin_fn, "%s.bin", e.name);
  FilePieces fp = {slots_open_tmp(s, bin_fn, tmp_fn, sizeof tmp_fn), 0, bytes, false};
  const bool wrote = fp.f && save(ctx, file_sink, &fp) && fp.done == bytes;
  if (!slots_commit_tmp(s, fp.f, tmp_fn, bin_fn, wrote))
    return free(e.tokens), slots_fail(err, "a conversation's state could not be written to the folder");
  return commit_dir_entry(s, &e, tokens, n, name, kept, err);
}

static bool load_entry_bytes(const Slots *s, const Entry *e, SlotsLoad load, void *ctx, bool *io_err)
{
  if (io_err)
    *io_err = false;
  const uint8_t *ram = e->state ? e->state : (e->spill ? e->spill->state : NULL);
  if (ram)
  {
    MemPieces m = {ram, 0, e->bytes};
    return load(ctx, e->bytes, mem_source, &m) && m.at == e->bytes;
  }
  FilePieces fp = {slots_open_bin_read(s, e->name), 0, e->bytes, false};
  if (!fp.f)
  {
    if (io_err)
      *io_err = true;
    return false;
  }
  const bool ok = load(ctx, e->bytes, file_source, &fp) && fp.done == e->bytes;
  fclose(fp.f);
  if (io_err)
    *io_err = fp.io_err;
  return ok;
}

bool slots_take_stream(Slots *s, int64_t id, SlotsLoad load, void *ctx, char err[OSMOS_ERR])
{
  if (!s || id < 0 || (uint64_t)id >= s->n || !load)
    return slots_fail(err, "no such conversation, or no load");
  Entry *e = &s->e[id];
  const bool ok = load_entry_bytes(s, e, load, ctx, NULL);
  if (e->spill)
    (void)slots_async_wait_entry(s, (uint32_t)id, true, true);
  else if (!e->state)
    slots_unlink_entry(s, e->name);
  slots_drop(s, (uint32_t)id);
  slots_async_reap(s);
  return ok || slots_fail(err, "a kept conversation's state could not be taken back");
}

bool slots_read_stream(Slots *s, int64_t id, SlotsLoad load, void *ctx, char err[OSMOS_ERR])
{
  if (!s || id < 0 || (uint64_t)id >= s->n || !load)
    return slots_fail(err, "no such conversation, or no load");
  bool io_err = false;
  const bool ok = load_entry_bytes(s, &s->e[id], load, ctx, &io_err);
  if (ok)
    s->e[id].used = slots_stamp(s);
  else if (io_err && !s->e[id].state && !s->e[id].spill)
  {
    /* Missing/truncated backing .bin: drop broken entry so shorter valid prefixes stay findable */
    slots_unlink_entry(s, s->e[id].name);
    slots_drop(s, (uint32_t)id);
  }
  slots_async_reap(s);
  return ok || slots_fail(err, "a kept conversation's state could not be read back");
}

bool slots_flush(Slots *s, char err[OSMOS_ERR])
{
  if (!s || !s->dir)
    return slots_fail(err, "no folder");
  slots_async_drain(s);
  bool ok = !s->async_err;
  s->async_err = false;
  for (uint32_t i = 0; i < s->n;)
  {
    if (!s->e[i].state)
    {
      i++;
      continue;
    }
    if (!slots_write_entry_sync(s, &s->e[i]))
    {
      slots_drop(s, i);
      s->evictions++;
      ok = false;
      continue; /* flush remaining RAM entries & still enforce folder cap below */
    }
    i++;
  }
  int64_t last = -1;
  uint64_t newest = 0;
  for (uint32_t i = 0; i < s->n; i++)
    if (!s->e[i].state && (last < 0 || s->e[i].used >= newest))
      newest = s->e[i].used, last = (int64_t)i;
  slots_trim_dir(s, last);
  slots_dir_sync(s);
  return ok || slots_fail(err, "a conversation could not be written to the folder");
}

bool slots_room(Slots *s, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!s || bytes > s->o.ram_bytes)
    return slots_fail(err, "a state larger than RAM's room for kept conversations");
  slots_async_reap(s);
  const uint64_t room = s->o.ram_bytes - bytes;
  while (s->n_ram >= s->o.cap || slots_live_ram_bytes(s) > room)
  {
    if (s->n_ram < s->o.cap && s->inflight_n > 0)
    {
      (void)slots_async_wait_oldest(s);
      continue;
    }
    const int64_t victim = slots_lru(s, false, -1);
    if (victim < 0)
      return slots_fail(err, "a pinned conversation holds RAM");
    if (!slots_evict_ram_idx(s, (uint32_t)victim))
      return slots_fail(err, "a conversation could not be written to the folder");
  }
  return true;
}
