/* osmos/gpu/state_parts.h: a state's parts moved between the device and a sink or source, its sum */
#include <hip/hip_runtime_api.h>
#include <stdlib.h>

#include "osmos/gpu/state_parts.h"
#include "osmos/model/fnv.h"

uint64_t state_parts_bytes(uint64_t head_bytes, const StatePart *p, int n)
{
  uint64_t b = head_bytes + sizeof(uint64_t);
  for (int i = 0; i < n; i++)
    b += p[i].bytes;
  return b;
}

/* move one contiguous device range [dev, dev + bytes) through bounce, folding bytes into sum */
static bool move_span(uint8_t *dev, uint64_t bytes, uint8_t *bounce, StateSink sink, StateSource src, void *ctx,
                      uint64_t *sum)
{
  for (uint64_t done = 0; done < bytes;)
  {
    const uint64_t n = bytes - done < STATE_CHUNK ? bytes - done : STATE_CHUNK;
    if (sink)
    {
      if (hipMemcpy(bounce, dev + done, n, hipMemcpyDeviceToHost) != hipSuccess)
        return false;
      *sum = fnv(bounce, n, *sum);
      if (!sink(ctx, bounce, n))
        return false;
    }
    else
    {
      if (!src(ctx, bounce, n))
        return false;
      *sum = fnv(bounce, n, *sum);
      if (hipMemcpy(dev + done, bounce, n, hipMemcpyHostToDevice) != hipSuccess)
        return false;
    }
    done += n;
  }
  return true;
}

/* a part between the device and a sink or source in pieces through bounce (STATE_CHUNK bytes), every byte moved
   into the sum in order (contiguous when pages == NULL, else logical pages 0 .. via pages[pg] * page_bytes) */
static bool move(const StatePart *p, uint8_t *bounce, StateSink sink, StateSource src, void *ctx, uint64_t *sum)
{
  if (!p->pages)
    return move_span((uint8_t *)p->dev, p->bytes, bounce, sink, src, ctx, sum);
  if (!p->page_bytes)
    return p->bytes == 0;
  for (uint64_t done = 0, pg = 0; done < p->bytes; pg++)
  {
    const int32_t phys = p->pages[pg];
    if (phys < 0)
      return false;
    const uint64_t n = p->bytes - done < p->page_bytes ? p->bytes - done : p->page_bytes;
    if (!move_span((uint8_t *)p->dev + (uint64_t)phys * p->page_bytes, n, bounce, sink, src, ctx, sum))
      return false;
    done += n;
  }
  return true;
}

const char *state_parts_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSink sink,
                             void *ctx)
{
  if (hipDeviceSynchronize() != hipSuccess) /* every stream's writes of the state done */
    return "a GPU call failed (before the state's save)";
  uint8_t *bounce = malloc(STATE_CHUNK);
  if (!bounce)
    return "out of memory (the save)";
  uint64_t sum = fnv(head, head_bytes, FNV_SEED);
  bool ok = sink(ctx, head, head_bytes);
  for (int i = 0; ok && i < n; i++)
    ok = move(&p[i], bounce, sink, NULL, ctx, &sum);
  ok = ok && sink(ctx, &sum, sizeof sum);
  free(bounce);
  return ok ? NULL : "a GPU copy or the sink failed (the state's save)";
}

const char *state_parts_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSource src,
                             void *ctx)
{
  if (hipDeviceSynchronize() != hipSuccess) /* the sequence's state not still being read */
    return "a GPU call failed (before the state's load)";
  uint8_t *bounce = malloc(STATE_CHUNK);
  if (!bounce)
    return "out of memory (the state's load)";
  uint64_t got = fnv(head, head_bytes, FNV_SEED), sum = 0;
  bool ok = true;
  for (int i = 0; ok && i < n; i++)
    ok = move(&p[i], bounce, NULL, src, ctx, &got);
  free(bounce);
  if (!ok || !src(ctx, &sum, sizeof sum))
    return "a GPU copy or the source failed (the state's load)";
  return got == sum ? NULL : "a damaged state (its checksum)";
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
  for (int64_t i = 0; i < n; i++)
    if (t[i] < 0 || (uint32_t)t[i] >= vocab)
      return "a state whose last tokens are outside the vocabulary";
  return NULL;
}

const char *state_parts_to_host(const StatePart *p, int n, uint8_t *out)
{
  for (int i = 0; i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    if (!p[i].pages)
    {
      if (hipMemcpy(out, p[i].dev, p[i].bytes, hipMemcpyDeviceToHost) != hipSuccess)
        return "a GPU copy failed (the mark's save)";
      out += p[i].bytes;
      continue;
    }
    if (!p[i].page_bytes)
      return "a paged state part without page_bytes";
    for (uint64_t done = 0, pg = 0; done < p[i].bytes; pg++)
    {
      const int32_t phys = p[i].pages[pg];
      const uint64_t m = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
      if (phys < 0 ||
          hipMemcpy(out, (uint8_t *)p[i].dev + (uint64_t)phys * p[i].page_bytes, m, hipMemcpyDeviceToHost) != hipSuccess)
        return "a GPU copy failed (the mark's save)";
      out += m, done += m;
    }
  }
  return NULL;
}

const char *state_parts_from_host(const StatePart *p, int n, const uint8_t *in)
{
  for (int i = 0; i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    if (!p[i].pages)
    {
      if (hipMemcpy(p[i].dev, in, p[i].bytes, hipMemcpyHostToDevice) != hipSuccess)
        return "a GPU copy failed (the mark's load)";
      in += p[i].bytes;
      continue;
    }
    if (!p[i].page_bytes)
      return "a paged state part without page_bytes";
    for (uint64_t done = 0, pg = 0; done < p[i].bytes; pg++)
    {
      const int32_t phys = p[i].pages[pg];
      const uint64_t m = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
      if (phys < 0 ||
          hipMemcpy((uint8_t *)p[i].dev + (uint64_t)phys * p[i].page_bytes, in, m, hipMemcpyHostToDevice) != hipSuccess)
        return "a GPU copy failed (the mark's load)";
      in += m, done += m;
    }
  }
  return NULL;
}
