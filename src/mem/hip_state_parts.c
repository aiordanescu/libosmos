/* osmos/gpu/state_parts.h: a state's parts moved between the device and a sink or source via pinned async DMA */
#include <hip/hip_runtime_api.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/gpu/state_parts.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/run/gpu.h"

uint64_t state_parts_bytes(uint64_t head_bytes, const StatePart *p, int n)
{
  uint64_t b = head_bytes + sizeof(uint64_t);
  for (int i = 0; i < n; i++)
    b += p[i].bytes;
  return b;
}

static bool validate_parts(const StatePart *p, int n, uint64_t *total_out)
{
  uint64_t total = 0;
  for (int i = 0; i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    if (p[i].pages)
    {
      if (!p[i].page_bytes)
        return false;
      for (uint64_t done = 0, pg = 0; done < p[i].bytes; pg++)
      {
        if (p[i].pages[pg] < 0)
          return false;
        const uint64_t take = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
        done += take;
      }
    }
    total += p[i].bytes;
  }
  if (total_out)
    *total_out = total;
  return true;
}

/* the STATE_CHUNK host bounce: pinned on the ledger when room allows (async DMA), else pageable - avoids a settle()
   stall and keeps ledger_why clean on benign tight-budget fallback */
static uint8_t *alloc_bounce(OsmosLedger *ledger, bool *pinned)
{
  void *buf = NULL;
  if ((!ledger || ledger_left(ledger) >= STATE_CHUNK) &&
      ledger_host_malloc(ledger, &buf, STATE_CHUNK, hipHostMallocDefault) == hipSuccess && buf)
  {
    *pinned = true;
    return (uint8_t *)buf;
  }
  *pinned = false;
  return (uint8_t *)malloc(STATE_CHUNK);
}

static void free_bounce(OsmosLedger *ledger, uint8_t *buf, bool pinned)
{
  if (!buf)
    return;
  if (pinned)
    (void)ledger_host_free(ledger, buf);
  else
    free(buf);
}

/* Flush queued D2H bytes in bounce[0..filled) to hash and sink after a single stream drain */
static bool flush_save_chunk(uint8_t *bounce, uint64_t *filled, bool *drained_once, void *stream, StatePartsHash *hash,
                             StateSink sink, void *ctx)
{
  if (!*filled)
    return true;
  if (!gpu_stream_drain(stream))
    return false;
  *drained_once = true;
  state_parts_hash_update(hash, bounce, *filled);
  const bool ok = sink(ctx, bounce, *filled);
  *filled = 0;
  return ok;
}

/* Queue one contiguous device span [dev, dev + bytes) into pinned bounce, draining only on STATE_CHUNK boundaries */
static bool save_span(const uint8_t *dev, uint64_t bytes, uint8_t *bounce, uint64_t *filled, bool *drained_once,
                      void *stream, StatePartsHash *hash, StateSink sink, void *ctx)
{
  const hipStream_t st = (hipStream_t)stream;
  for (uint64_t done = 0; done < bytes;)
  {
    const uint64_t room = STATE_CHUNK - *filled;
    const uint64_t n = bytes - done < room ? bytes - done : room;
    if (hipMemcpyAsync(bounce + *filled, dev + done, n, hipMemcpyDeviceToHost, st) != hipSuccess)
      return false;
    *filled += n, done += n;
    if (*filled == STATE_CHUNK && !flush_save_chunk(bounce, filled, drained_once, stream, hash, sink, ctx))
      return false;
  }
  return true;
}

const char *state_parts_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSink sink,
                             void *ctx, void *stream, OsmosLedger *ledger)
{
  if (!validate_parts(p, n, NULL))
    return "a GPU copy or the sink failed (the state's save)";
  bool pinned = false;
  uint8_t *bounce = alloc_bounce(ledger, &pinned);
  if (!bounce)
    return "out of memory (the save)";
  StatePartsHash hash;
  state_parts_hash_init(&hash);
  state_parts_hash_update(&hash, head, head_bytes);
  bool ok = sink(ctx, head, head_bytes);
  uint64_t filled = 0;
  bool drained_once = false;
  for (int i = 0; ok && i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    if (!p[i].pages)
    {
      ok = save_span((const uint8_t *)p[i].dev, p[i].bytes, bounce, &filled, &drained_once, stream, &hash, sink, ctx);
      continue;
    }
    for (uint64_t done = 0, pg = 0; ok && done < p[i].bytes; pg++)
    {
      const uint64_t take = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
      const uint8_t *dev = (const uint8_t *)p[i].dev + (uint64_t)p[i].pages[pg] * p[i].page_bytes;
      ok = save_span(dev, take, bounce, &filled, &drained_once, stream, &hash, sink, ctx);
      done += take;
    }
  }
  if (ok)
  {
    if (filled > 0)
      ok = flush_save_chunk(bounce, &filled, &drained_once, stream, &hash, sink, ctx);
    else if (!drained_once)
      ok = gpu_stream_drain(stream);
  }
  else
    (void)gpu_stream_drain(stream); /* ensure no in-flight async D2H reads/writes bounce before free */
  const uint64_t sum = state_parts_hash_final(&hash);
  ok = ok && sink(ctx, &sum, sizeof sum);
  free_bounce(ledger, bounce, pinned);
  return ok ? NULL : "a GPU copy or the sink failed (the state's save)";
}

/* Cursor over parts/pages for coalesced STATE_CHUNK H2D uploads in state_parts_load */
typedef struct PartCur
{
  int i;
  uint64_t done;
  uint64_t pg;
  uint64_t pg_off;
} PartCur;

static bool load_batch_to_dev(const StatePart *p, int n, PartCur *c, const uint8_t *bounce, uint64_t batch,
                              void *stream)
{
  const hipStream_t st = (hipStream_t)stream;
  uint64_t off = 0;
  while (off < batch && c->i < n)
  {
    const StatePart *pt = &p[c->i];
    if (c->done >= pt->bytes)
    {
      c->i++, c->done = 0, c->pg = 0, c->pg_off = 0;
      continue;
    }
    const uint64_t batch_rem = batch - off;
    const uint64_t part_rem = pt->bytes - c->done;
    if (!pt->pages)
    {
      const uint64_t take = batch_rem < part_rem ? batch_rem : part_rem;
      if (hipMemcpyAsync((uint8_t *)pt->dev + c->done, bounce + off, take, hipMemcpyHostToDevice, st) != hipSuccess)
        return false;
      c->done += take, off += take;
    }
    else
    {
      const uint64_t pg_rem = pt->page_bytes - c->pg_off;
      uint64_t take = batch_rem < part_rem ? batch_rem : part_rem;
      if (pg_rem < take)
        take = pg_rem;
      uint8_t *dev = (uint8_t *)pt->dev + (uint64_t)pt->pages[c->pg] * pt->page_bytes + c->pg_off;
      if (hipMemcpyAsync(dev, bounce + off, take, hipMemcpyHostToDevice, st) != hipSuccess)
        return false;
      c->done += take, c->pg_off += take, off += take;
      if (c->pg_off == pt->page_bytes)
        c->pg++, c->pg_off = 0;
    }
  }
  return off == batch;
}

const char *state_parts_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSource src,
                             void *ctx, void *stream, OsmosLedger *ledger)
{
  uint64_t total = 0;
  if (!validate_parts(p, n, &total))
    return "a GPU copy or the source failed (the state's load)";
  bool pinned = false;
  uint8_t *bounce = alloc_bounce(ledger, &pinned);
  if (!bounce)
    return "out of memory (the state's load)";
  StatePartsHash hash;
  state_parts_hash_init(&hash);
  state_parts_hash_update(&hash, head, head_bytes);
  PartCur cur = {0, 0, 0, 0};
  bool ok = true;
  uint64_t rem = total;
  while (ok && rem > 0)
  {
    const uint64_t batch = rem < STATE_CHUNK ? rem : STATE_CHUNK;
    if (!src(ctx, bounce, batch))
    {
      ok = false;
      break;
    }
    state_parts_hash_update(&hash, bounce, batch);
    ok = load_batch_to_dev(p, n, &cur, bounce, batch, stream);
    /* Drain after each chunk so bounce can be safely reused (and any async error is caught) */
    if (!gpu_stream_drain(stream))
      ok = false;
    rem -= batch;
  }
  if (ok && total == 0)
    ok = gpu_stream_drain(stream);
  free_bounce(ledger, bounce, pinned);
  uint64_t sum = 0;
  if (!ok || !src(ctx, &sum, sizeof sum))
    return "a GPU copy or the source failed (the state's load)";
  return state_parts_hash_final(&hash) == sum ? NULL : "a damaged state (its checksum)";
}

const char *state_head_check(uint64_t magic, uint64_t want_magic, uint32_t version, uint32_t want_version,
                             uint64_t identity, uint64_t want_identity)
{
  if (magic != want_magic || version != want_version)
    return "a state of another format, or another version's";
  return identity == want_identity ? NULL : "a state of another model or build (its identity)";
}

const char *state_pos_check(int64_t pos, uint32_t max_ctx)
{
  return pos >= 0 && pos <= (int64_t)max_ctx ? NULL : "a state past this context";
}

const char *state_tokens_check(const int32_t *t, int64_t n, uint32_t vocab)
{
  if (n < 0 || (n && !t))
    return "a state whose last tokens are outside the vocabulary";
  for (int64_t i = 0; i < n; i++)
    if (t[i] < 0 || (uint32_t)t[i] >= vocab)
      return "a state whose last tokens are outside the vocabulary";
  return NULL;
}

static const char *move_host_stream(const StatePart *p, int n, uint8_t *host, bool to_host, void *stream)
{
  const char *fail = to_host ? "a GPU copy failed (the mark's save)" : "a GPU copy failed (the mark's load)";
  const enum hipMemcpyKind kind = to_host ? hipMemcpyDeviceToHost : hipMemcpyHostToDevice;
  const hipStream_t st = (hipStream_t)stream;
  /* every part checked before the first copy: a load refused here wrote nothing (the caller's sequence untouched) */
  if (!validate_parts(p, n, NULL))
    return "a paged state part without page_bytes, or a page unmapped (nothing moved)";
  for (int i = 0; i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    if (!p[i].pages)
    {
      const hipError_t e = to_host ? hipMemcpyAsync(host, p[i].dev, p[i].bytes, kind, st)
                                   : hipMemcpyAsync(p[i].dev, host, p[i].bytes, kind, st);
      if (e != hipSuccess)
        return (void)gpu_stream_drain(stream), fail;
      host += p[i].bytes;
      continue;
    }
    for (uint64_t done = 0, pg = 0; done < p[i].bytes; pg++)
    {
      const int32_t phys = p[i].pages[pg];
      const uint64_t m = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
      uint8_t *dev = (uint8_t *)p[i].dev + (uint64_t)phys * p[i].page_bytes;
      const hipError_t e = to_host ? hipMemcpyAsync(host, dev, m, kind, st) : hipMemcpyAsync(dev, host, m, kind, st);
      if (e != hipSuccess)
        return (void)gpu_stream_drain(stream), fail;
      host += m, done += m;
    }
  }
  return gpu_stream_drain(stream) ? NULL : fail;
}

const char *state_parts_to_host(const StatePart *p, int n, uint8_t *out)
{
  return move_host_stream(p, n, out, true, NULL);
}

const char *state_parts_from_host(const StatePart *p, int n, const uint8_t *in)
{
  return move_host_stream(p, n, (uint8_t *)in, false, NULL);
}

const char *state_parts_mark_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, void *out,
                                  uint64_t bytes, void *stream)
{
  const uint64_t need = state_parts_bytes(head_bytes, p, n);
  if (!out || bytes < need)
    return "the mark buffer is too small";
  uint8_t *b = out;
  if (head_bytes)
    memcpy(b, head, head_bytes);
  const char *why = move_host_stream(p, n, b + head_bytes, true, stream);
  if (why)
    return why;
  const uint64_t sum = state_parts_hash(b, need - sizeof sum);
  memcpy(b + need - sizeof sum, &sum, sizeof sum);
  return NULL;
}

const char *state_parts_mark_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, const void *in,
                                  uint64_t bytes, void *stream)
{
  (void)head;
  const uint64_t need = state_parts_bytes(head_bytes, p, n);
  if (!in || bytes != need)
    return "a damaged mark (its size)";
  const uint8_t *b = in;
  uint64_t want = 0;
  memcpy(&want, b + need - sizeof want, sizeof want);
  if (state_parts_hash(b, need - sizeof want) != want)
    return "a damaged mark (its checksum)";
  return move_host_stream(p, n, (uint8_t *)(b + head_bytes), false, stream);
}
