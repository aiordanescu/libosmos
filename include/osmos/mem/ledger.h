#ifndef OSMOS_MEM_LEDGER_H
#define OSMOS_MEM_LEDGER_H
/* the ledger: the memory an engine holds, one count every family's build shares. an engine owns one for its life
   (osmos_create to osmos_destroy); each forward borrows it, its sequences through their forward. every allocation of
   the engine's tree goes through it, one that would leave under FIT_HEADROOM of the room refused before it is taken;
   every free given back. the room (fit_room: the less of the GPU's free memory and the RAM past ram_kept) is read at
   creation, again at a build's start, and once it stands still before a refusal is final. a NULL ledger counts
   nothing. not thread-safe: one thread at a time. HIP's allocations: osmos/mem/ledger_hip.h */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OsmosLedger OsmosLedger;

/* made, its room read (NULL, why said: no memory for it, or the GPU not read) */
OsmosLedger *ledger_create(uint64_t ram_kept, char err[OSMOS_ERR]);
/* made with this room, never read (a test's: a ledger's rules on any machine) */
OsmosLedger *ledger_create_room(uint64_t room, uint64_t ram_kept);
/* discrete-GPU test helper: separate VRAM and host RAM ceilings (never reads GPU or /proc) */
OsmosLedger *ledger_create_discrete(uint64_t vram_room, uint64_t ram_room, uint64_t ram_kept);
/* gone (what it still counts is its owner's leak) */
void ledger_destroy(OsmosLedger *l);

/* a multi-GPU stage's ledger: its host RAM pool the primary's (one machine's RAM, each stage's pinned buffers and KV
   pages counted against it once); its VRAM its own GPU's, each ledger still holding (and saying) only its own bytes.
   discrete ledgers only, before the stage's first allocation; the stage's destroyed before the primary's */
void ledger_share_ram(OsmosLedger *stage, OsmosLedger *primary);
/* true when VRAM and host RAM are independent physical pools (discrete GPU); false on unified APU */
bool ledger_is_discrete(const OsmosLedger *l);
/* host RAM kept free (--fill; FIT_RAM_FREE for a NULL ledger) */
uint64_t ledger_ram_kept(const OsmosLedger *l);
/* the room read again, what this ledger holds added back: a build's start counts what others took since */
void ledger_read(OsmosLedger *l);
/* what an allocation may still take past FIT_HEADROOM (UINT64_MAX: a NULL ledger); _settled: read once it stands
   still first (a decision sized to the room: experts_fit_now's) */
uint64_t ledger_left(const OsmosLedger *l);
uint64_t ledger_left_settled(OsmosLedger *l);
/* per-pool headroom-adjusted room and held bytes (on unified APU, both mirror the single shared pool) */
uint64_t ledger_vram_left(const OsmosLedger *l);
uint64_t ledger_vram_left_settled(OsmosLedger *l);
uint64_t ledger_ram_left(const OsmosLedger *l);
uint64_t ledger_ram_left_settled(OsmosLedger *l);
uint64_t ledger_vram_taken(const OsmosLedger *l);
uint64_t ledger_ram_taken(const OsmosLedger *l);
/* total bytes it holds now (vram_taken + ram_taken on discrete; taken on unified) */
uint64_t ledger_taken(const OsmosLedger *l);
/* its last refusal, until an allocation after it holds ("" none): the bytes asked, the room left, the RAM kept */
const char *ledger_why(const OsmosLedger *l);
/* clear sticky refusal string after a best-effort optional allocation is intentionally skipped/recovered */
void ledger_clear_why(OsmosLedger *l);
/* an allocator not HIP's (mapped host slots, HSA's pools) counted alike: reserve the bytes before (false: refused, why
   kept), then keep them with the pointer it gave - or unreserve, the allocation failed - and release the pointer when
   it is freed. _host variants charge the RAM pool on discrete GPUs and the shared pool on unified APUs. */
bool ledger_reserve(OsmosLedger *l, size_t bytes);
void ledger_unreserve(OsmosLedger *l, size_t bytes);
void ledger_keep(OsmosLedger *l, void *p, size_t bytes);
bool ledger_reserve_host(OsmosLedger *l, size_t bytes);
void ledger_unreserve_host(OsmosLedger *l, size_t bytes);
void ledger_keep_host(OsmosLedger *l, void *p, size_t bytes);
void ledger_release(OsmosLedger *l, void *p);

#ifdef __cplusplus
}
#endif

#endif
