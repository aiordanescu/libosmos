#ifndef SLOTS_H
#define SLOTS_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stdint.h>

#include "osmos/model/state_io.h"

#define SLOTS_META_MAGIC 0x33544f4c53425553ull /* "SUBSLOT3" (little-endian): a .meta's first bytes - raised when a
                                                   kept state's format or meaning changes (3, 0.34.3: fast 4-way FNV
                                                   state checksum and full-turn !reads_apart cache; earlier removed) */

typedef struct Slots Slots;

typedef struct SlotsOptions
{
  const char *dir;     /* the folder past RAM (NULL: RAM alone, nothing kept past the process) */
  uint32_t cap;        /* conversations in RAM; past it the least recently used goes to the folder */
  uint64_t ram_bytes;  /* their states' bytes in RAM at most, likewise (0: none in RAM); one past it alone straight
                          to the folder (with none, not kept) */
  double gb;           /* the folder's .bin bytes at most, in GiB (<= 0: no cap) */
  uint32_t min_tokens; /* a conversation shorter is not kept */
  double days;         /* a folder's conversation unused longer is removed at start (<= 0: never) */
  uint64_t identity;   /* the model and build a state is for (forward_identity): another's is ignored at start */
  bool async_spill;    /* offload RAM -> folder spills to a background writer thread (RAM stays readable until done) */
} SlotsOptions;

Slots *slots_create(const SlotsOptions *o, char err[OSMOS_ERR]);
void slots_destroy(Slots *s);
/* room in RAM for a state of `bytes` about to be saved (and put): RAM's least recently used to the folder (or dropped
   without one) until it fits under ram_bytes; false past ram_bytes alone (nothing moved), or a write that failed */
bool slots_room(Slots *s, uint64_t bytes, char err[OSMOS_ERR]);
/* whether a conversation of n tokens would be kept (min_tokens): asked before slots_room, which moves others for it */
bool slots_keeps(const Slots *s, uint32_t n);
/* tokens copied; state malloc'd and the store's from the call (kept, or freed: not kept or a failure) */
bool slots_put(Slots *s, const int32_t *tokens, uint32_t n, void *state, uint64_t bytes, bool *kept,
               char err[OSMOS_ERR]);
/* a state given in pieces to a sink (a sequence's save: oseq_save_to), or taken from a source (its load) */
typedef bool (*SlotsSave)(void *ctx, StateSink sink, void *sink_ctx);
typedef bool (*SlotsLoad)(void *ctx, uint64_t bytes, StateSource src, void *src_ctx);
/* a conversation straight into the folder from its save - never whole in RAM (STATE_CHUNK at a time): its bytes
   `bytes`, written under a temporary name then renamed, its .meta after. not kept (true, *kept false) with no folder
   or under min_tokens; false for a save or a write that failed (nothing left of it) */
bool slots_put_stream(Slots *s, const int32_t *tokens, uint32_t n, uint64_t bytes, SlotsSave save, void *ctx,
                      bool *kept, char err[OSMOS_ERR]);
int64_t slots_find(const Slots *s, const int32_t *prompt, uint32_t n, uint32_t beyond, uint32_t *len);
/* if exact (tokens, n) is already kept (RAM, spilling, or folder), bump its LRU recency and return true */
bool slots_touch(Slots *s, const int32_t *tokens, uint32_t n);
/* reap any completed background spills so finished spill buffers are freed promptly during read/idle periods */
void slots_poll(Slots *s);
uint32_t slots_shared(const Slots *s, const int32_t *prompt, uint32_t n);
/* protect entry id from LRU eviction (and bump its recency) during a swap; id < 0 clears the pin */
void slots_pin(Slots *s, int64_t id);
/* current index of the pinned entry (tracks relocations across swaps/evictions), or -1 if none */
int64_t slots_pinned(const Slots *s);
/* conversation id given to load in pieces of at most STATE_CHUNK (the folder's read from its file, RAM's from
   memory), then gone from the store (its files removed) whether or not load took it */
bool slots_take_stream(Slots *s, int64_t id, SlotsLoad load, void *ctx, char err[OSMOS_ERR]);
/* non-destructive read of conversation id in pieces of at most STATE_CHUNK (from RAM, in-flight spill buffer, or
   folder); bumps recency on success and keeps the conversation and its files intact so concurrent streams can reuse */
bool slots_read_stream(Slots *s, int64_t id, SlotsLoad load, void *ctx, char err[OSMOS_ERR]);
bool slots_flush(Slots *s, char err[OSMOS_ERR]);
uint32_t slots_in_ram(const Slots *s);
uint64_t slots_ram_bytes(const Slots *s);
uint32_t slots_in_dir(const Slots *s);
uint64_t slots_dir_bytes(const Slots *s);
uint64_t slots_evictions(const Slots *s);

#endif

/*
Slots
  conversations set aside: each a sequence's state (seq_save's bytes, opaque here) and
  the tokens it holds, kept so a request that continues one takes it back and reads only the rest of its prompt.
  RAM first; past `cap` the least recently used is written to the folder and dropped from RAM; the folder's .bin bytes
  kept under `gb` (its least recently used removed - never the one just written, so one larger than the cap stays).
  a kept conversation is two files, slot-<hash>.bin (the state) and slot-<hash>.meta (SLOTS_META_MAGIC, the identity,
  the state's bytes, when it was last used, the tokens, a checksum), each written under a temporary name and renamed.
  API calls are single-threaded (the server's loop); async_spill offloads RAM -> folder writes to a mutex-guarded worker.

slots_create
  the store, the folder (if any) created and indexed: a .meta that is damaged or of another magic, older than `days`,
  or whose .bin is missing or not its size is removed with its .bin (another identity's valid .meta/.bin is preserved so
  servers for different models can share a folder); a stale .bin without a .meta too. NULL, the reason in err, for no
  options, cap 0 or a folder that cannot be made or read.

slots_destroy
  RAM's conversations freed - not written (slots_flush first to keep them); the folder's stay. NULL is nothing.

slots_put
  a conversation set aside: its n tokens (copied) and its state (taken). n under min_tokens: not kept (*kept false,
  true returned). a kept conversation with the same tokens is replaced. then RAM past cap: the least recently used
  to the folder (without a folder, dropped); the folder past gb: its least recently used removed, not the one just
  written. false for a write that failed (the conversation then not kept).

slots_find
  the kept conversation (RAM or folder) whose tokens are a prefix of prompt[0 .. n) and longer than `beyond` (what
  the caller holds already), the longest; its id and its length in *len. -1 when none.

slots_shared
  how many of prompt[0 .. n)'s first tokens some kept conversation (RAM or folder) starts with too, the most over all
  of them: where the prompt leaves the one nearest to it. nothing is read back or marked used. 0 when none.

slots_flush
  every conversation in RAM to the folder (the end of a run), then the folder under gb. false without a folder or for
  a write that failed.

slots_in_ram / slots_ram_bytes / slots_in_dir / slots_dir_bytes
  the conversations in RAM, live RAM bytes held (RAM entries plus in-flight async spill buffers), conversations in the
  folder, and the folder's .bin bytes.
*/
