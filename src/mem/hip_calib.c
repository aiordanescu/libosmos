/* Engine-wide activation calibration tap (osmos/gpu/calib_tap.h). */
#include <hip/hip_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/dense_quant.h"
#include "osmos/run/gpu.h"

OsmosCalibTap *g_osmos_calib_tap = NULL;

typedef struct CalibSlot
{
  const void *ptr;
  char *name;
  uint32_t cols;
  uint64_t count;
  uint64_t offset; /* element offset into d_sum2 */
} CalibSlot;

struct OsmosCalibTap
{
  OsmosLedger *ledger;
  CalibSlot *slots;
  size_t n_slots, cap;
  float *d_sum2;
  uint64_t total_elems;
  bool finalized;
};

static int cmp_slot_ptr(const void *a, const void *b)
{
  const CalibSlot *sa = (const CalibSlot *)a, *sb = (const CalibSlot *)b;
  const uintptr_t pa = (uintptr_t)sa->ptr;
  const uintptr_t pb = (uintptr_t)sb->ptr;
  if (pa != pb)
    return (pa > pb) - (pa < pb);
  return strcmp(sa->name, sb->name);
}

OsmosCalibTap *calib_tap_create(OsmosLedger *ledger, char err[OSMOS_ERR])
{
  osmos_clear(err);
  OsmosCalibTap *tap = calloc(1, sizeof *tap);
  if (!tap)
  {
    osmos_fail(err, "out of memory (calib tap)");
    return NULL;
  }
  tap->ledger = ledger;
  return tap;
}

void calib_tap_destroy(OsmosCalibTap *tap)
{
  if (!tap)
    return;
  if (g_osmos_calib_tap == tap)
    g_osmos_calib_tap = NULL;
  if (tap->d_sum2)
    (void)ledger_free(tap->ledger, tap->d_sum2);
  for (size_t i = 0; i < tap->n_slots; i++)
    free(tap->slots[i].name);
  free(tap->slots);
  free(tap);
}

bool calib_tap_add_tensor(OsmosCalibTap *tap, const char *name, const void *dev_ptr, uint32_t cols, char err[OSMOS_ERR])
{
  if (!tap || tap->finalized || !name || !name[0] || !dev_ptr || !cols)
    return true;
  if (tap->n_slots == tap->cap)
  {
    const size_t nc = tap->cap ? tap->cap * 2 : 128;
    CalibSlot *ns = realloc(tap->slots, nc * sizeof *ns);
    if (!ns)
      return osmos_fail(err, "out of memory (calib slots)");
    tap->slots = ns;
    tap->cap = nc;
  }
  char *dup = strdup(name);
  if (!dup)
    return osmos_fail(err, "out of memory (calib tensor name)");
  tap->slots[tap->n_slots++] = (CalibSlot){.ptr = dev_ptr, .name = dup, .cols = cols, .count = 0, .offset = 0};
  return true;
}

bool calib_tap_add_table(OsmosCalibTap *tap, const Gguf *g, void *const *dev, char err[OSMOS_ERR])
{
  if (!tap || !g || !dev)
    return true;
  for (size_t i = 0; i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    if (!dev[i] || t->n_dims != 2 || !t->dims[0] || t->dims[0] > UINT32_MAX || !t->dims[1])
      continue;
    if (!calib_tap_add_tensor(tap, t->name, dev[i], (uint32_t)t->dims[0], err))
      return false;
  }
  return true;
}

bool calib_tap_finalize(OsmosCalibTap *tap, char err[OSMOS_ERR])
{
  if (!tap)
    return osmos_fail(err, "calib_tap_finalize: NULL tap");
  if (tap->finalized)
    return true;
  if (tap->n_slots == 0)
    return osmos_fail(err, "calib: engine registered no 2-D resident tensors");
  qsort(tap->slots, tap->n_slots, sizeof *tap->slots, cmp_slot_ptr);
  /* Deduplicate identical device pointers (e.g. tied embeddings/head registered twice) */
  size_t out = 0;
  for (size_t i = 0; i < tap->n_slots; i++)
  {
    if (out > 0 && tap->slots[i].ptr == tap->slots[out - 1].ptr)
    {
      free(tap->slots[i].name);
      continue;
    }
    tap->slots[out++] = tap->slots[i];
  }
  tap->n_slots = out;

  uint64_t total = 0;
  for (size_t i = 0; i < tap->n_slots; i++)
  {
    tap->slots[i].offset = total;
    if (tap->slots[i].cols > UINT64_MAX / sizeof(float) - total)
      return osmos_fail(err, "calib: total accumulator elements overflow");
    total += tap->slots[i].cols;
  }
  const uint64_t bytes = total * sizeof(float);
  if (ledger_malloc(tap->ledger, (void **)&tap->d_sum2, bytes) != hipSuccess ||
      hipMemset(tap->d_sum2, 0, bytes) != hipSuccess)
    return gpu_fail_alloc(tap->ledger, err, "GPU memory refused (calib sum_x2 buffer)");
  tap->total_elems = total;
  tap->finalized = true;
  return true;
}

static CalibSlot *find_slot(OsmosCalibTap *tap, const void *w, uint32_t cols)
{
  if (!tap || !tap->finalized || !w || !tap->n_slots)
    return NULL;
  const uintptr_t key = (uintptr_t)w;
  size_t lo = 0, hi = tap->n_slots;
  while (lo < hi)
  {
    const size_t mid = lo + (hi - lo) / 2;
    const uintptr_t p = (uintptr_t)tap->slots[mid].ptr;
    if (p == key)
      return tap->slots[mid].cols == cols ? &tap->slots[mid] : NULL;
    if (p < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return NULL;
}

void calib_tap_observe_f32(OsmosCalibTap *tap, const void *w, const float *x, uint32_t xs, uint32_t n, uint32_t cols,
                           void *stream)
{
  CalibSlot *s = find_slot(tap, w, cols);
  if (!s || !x || !n)
    return;
  if (quant_calib_accum_f32(x, xs, n, cols, tap->d_sum2 + s->offset, stream))
    s->count += n;
}

void calib_tap_observe_x16(OsmosCalibTap *tap, const void *w, const void *x16, uint32_t n, uint32_t cols, void *stream)
{
  CalibSlot *s = find_slot(tap, w, cols);
  if (!s || !x16 || !n)
    return;
  if (quant_calib_accum_x16(x16, n, cols, tap->d_sum2 + s->offset, stream))
    s->count += n;
}

bool calib_tap_write(const OsmosCalibTap *tap, const char *path, const char *arch, uint32_t samples,
                     size_t *n_written_out, char err[OSMOS_ERR])
{
  if (n_written_out)
    *n_written_out = 0;
  if (!tap || !tap->finalized || !tap->d_sum2)
    return osmos_fail(err, "calib_tap_write: calibration is not active");
  if (hipDeviceSynchronize() != hipSuccess)
    return osmos_fail(err, "calib_tap_write: GPU sync failed");
  float *h_sum2 = malloc((size_t)(tap->total_elems * sizeof(float)));
  OsmosCalibWriteEntry *entries = malloc(tap->n_slots * sizeof *entries);
  if (!h_sum2 || !entries)
  {
    free(h_sum2);
    free(entries);
    return osmos_fail(err, "out of memory (calib export)");
  }
  if (hipMemcpy(h_sum2, tap->d_sum2, (size_t)(tap->total_elems * sizeof(float)), hipMemcpyDeviceToHost) != hipSuccess)
  {
    free(h_sum2);
    free(entries);
    return osmos_fail(err, "calib_tap_write: D2H copy failed");
  }
  size_t nw = 0;
  for (size_t i = 0; i < tap->n_slots; i++)
  {
    const CalibSlot *s = &tap->slots[i];
    if (s->count == 0)
      continue;
    /* Deduplicate by name in case a family registered an alias (keep higher count; break ties deterministically). */
    bool dup = false;
    for (size_t j = 0; j < nw; j++)
      if (!strcmp(entries[j].name, s->name))
      {
        const float sc = (float)s->count;
        if (sc > entries[j].count ||
            (sc == entries[j].count && memcmp(h_sum2 + s->offset, entries[j].in_sum2,
                                              (size_t)s->cols * sizeof(float)) < 0))
          entries[j] = (OsmosCalibWriteEntry){s->name, s->cols, sc, h_sum2 + s->offset};
        dup = true;
        break;
      }
    if (!dup)
      entries[nw++] = (OsmosCalibWriteEntry){s->name, s->cols, (float)s->count, h_sum2 + s->offset};
  }
  if (nw == 0)
  {
    free(h_sum2);
    free(entries);
    return osmos_fail(err, "calib_tap_write: zero activations were observed (run osmos_read/osmos_batch first)");
  }
  const bool ok = osmos_calib_write(path, arch, samples, entries, nw, err);
  if (ok && n_written_out)
    *n_written_out = nw;
  free(h_sum2);
  free(entries);
  return ok;
}
