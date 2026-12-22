#pragma once
/* the kept conversations' insides (osmos/serve/slots.h): slots.c the store lifecycle, counters and trims;
   slots_fs.c safe dirfd/openat file I/O, locking and indexing; slots_put.c put, find, stream and flush */
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "osmos/model/fnv.h"
#include "osmos/serve/slots.h"

#define FNV_SEED2 0x9e3779b97f4a7c15ull
#define SLOTS_NAME_CAP 48 /* "slot-" + 32 hex digits (128-bit hash) + NUL */
#define SLOTS_META_MAX_TOKENS (1u << 26)
#define SLOTS_STALE_NS (3600ull * 1000000000ull)       /* 1 hour */
#define SLOTS_FUTURE_SKEW_NS (300ull * 1000000000ull)  /* 5 min NTP skew tolerance */
#define SLOTS_ASYNC_MAX_JOBS 4u                        /* queue bound when o.ram_bytes is unconstrained (UINT64_MAX) */
#define SLOTS_GIB ((double)(1ull << 30))

typedef struct SlotSpill
{
  char name[SLOTS_NAME_CAP];
  int32_t *tokens; /* owned copy for worker .meta write */
  uint32_t n;
  uint8_t *state; /* immutable while spilling: worker writes to disk, main thread may read via slots_read_stream */
  uint64_t bytes;
  uint64_t used;
  uint64_t seq_bin;
  uint64_t seq_meta;
  bool queued; /* guarded by SlotWriter.mu: still in q_head..q_tail, unstarted (O(1) cancellable) */
  bool done;   /* guarded by SlotWriter.mu */
  bool ok;     /* guarded by SlotWriter.mu */
  bool cancel; /* guarded by SlotWriter.mu */
  struct SlotSpill *prev;
  struct SlotSpill *next;
} SlotSpill;

typedef struct SlotWriter SlotWriter;

typedef struct Entry
{
  int32_t *tokens;
  uint32_t n;
  uint8_t *state;   /* RAM's (NULL: in the folder or spilling via spill) */
  SlotSpill *spill; /* non-NULL while an async RAM -> folder spill is in flight (state is NULL) */
  uint64_t bytes;
  uint64_t used;            /* when last used (ns, the wall clock: kept in the .meta across runs) */
  char name[SLOTS_NAME_CAP]; /* the folder's files' stem (slot-<hash>), its tokens' hash */
} Entry;

struct Slots
{
  SlotsOptions o;
  char *dir;
  int dirfd;
  int lockfd;
  Entry *e;
  uint32_t n, cap;
  uint32_t n_ram;
  uint64_t ram_bytes, dir_bytes;
  uint64_t evictions;
  uint64_t last_stamp;
  uint64_t tmp_seq;
  int64_t pin; /* entry protected from LRU eviction during conv swap (-1: none) */
  SlotWriter *writer;
  uint32_t inflight_n;
  uint64_t inflight_bytes;
  bool async_err;
};

typedef struct Meta /* a .meta's fixed part; then the tokens (int32 x n), then the FNV-1a of everything before it */
{
  uint64_t magic, identity, bytes, used;
  uint32_t n, pad;
} Meta;

/* slots.c */
bool slots_fail(char *err, const char *why);
uint64_t slots_now_ns(void);
uint64_t slots_stamp(Slots *s);
void slots_name_of(const Slots *s, const int32_t *tokens, uint32_t n, char out[SLOTS_NAME_CAP]);
bool slots_entry_older(const Entry *a, const Entry *b);
uint64_t slots_live_ram_bytes(const Slots *s);
void slots_drop(Slots *s, uint32_t i);
bool slots_grow(Slots *s);
int64_t slots_lru(const Slots *s, bool dir, int64_t keep);
bool slots_write_entry_sync(Slots *s, Entry *e);
bool slots_evict_ram_idx(Slots *s, uint32_t idx);
bool slots_evict_ram_one(Slots *s);
bool slots_to_dir(Slots *s, uint32_t *idx);
void slots_trim_dir(Slots *s, int64_t keep);

/* slots_fs.c */
bool slots_dir_open(Slots *s, char *err);
void slots_dir_close(Slots *s);
void slots_dir_sync(const Slots *s);
void slots_unlink_entry_fd(int dirfd, const char *name);
void slots_unlink_entry(const Slots *s, const char *name);
FILE *slots_open_tmp_seq(int dirfd, const char *target, uint64_t seq, char *tmp, size_t cap);
FILE *slots_open_tmp(Slots *s, const char *target, char *tmp, size_t cap);
bool slots_commit_tmp_fd(int dirfd, FILE *f, const char *tmp, const char *target, bool ok);
bool slots_commit_tmp(const Slots *s, FILE *f, const char *tmp, const char *target, bool ok);
bool slots_write_bin_fd(int dirfd, const char *name, uint64_t seq, const void *buf, uint64_t bytes);
bool slots_write_bin(Slots *s, const char *name, const void *buf, uint64_t bytes);
bool slots_write_meta_fd(int dirfd, uint64_t identity, const char *name, uint64_t seq, const int32_t *tokens,
                         uint32_t n, uint64_t bytes, uint64_t used);
bool slots_write_meta(Slots *s, const Entry *e);
FILE *slots_open_bin_read(const Slots *s, const char *name);
bool slots_index_dir(Slots *s, char *err);

/* slots_async.c */
bool slots_async_start(Slots *s, char *err);
void slots_async_stop(Slots *s);
void slots_async_reap(Slots *s);
bool slots_async_enqueue(Slots *s, uint32_t *idx);
bool slots_async_wait_entry(Slots *s, uint32_t i, bool cancel, bool unlink_if_ok);
bool slots_async_wait_oldest(Slots *s);
void slots_async_cancel_name(Slots *s, const char *name);
void slots_async_drain(Slots *s);
