/* Nano's target head by need (osmos/gpu/m5_head.h): a decode step leaves its kept rows unscored, and the first reader
   of a row says how much of it decides its pick - screened through a Q4_0 copy, or the full head as ever */
#include <math.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/kept.h"
#include "osmos/gpu/m5_head.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/upload.h"

/* what a pending row's scores are, a margin apart (M5Head.have): under every margin a reader asks */
#define HEAD_NONE (-2.0f)
#define HEAD_ROUGH (-1.0f) /* the copy's */

bool m5_head_make(M5Forward *f, uint64_t budget, char *err)
{
  const GgufTensor *t = f->w->output;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  const uint32_t ty = m5_type(f, t);
  if (f->n_stages != 1u || !f->whole || !m5_merges(f) || !f->graphs_off || !m5_head_shape(ty, V, D))
    return true;
  const uint64_t q4 = (uint64_t)V * (D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES, bounds = m5_head_bound_bytes(V, D);
  const uint64_t scratch = m5_head_scratch(M5_HEAD_MAX_ROWS), built = f->fixed_bytes + f->pinned_bytes;
  const bool shared = f->mtp_bands && f->mtp_head && f->mtp_head_type == QTYPE_Q4_0; /* gpu_q4_rows of the same rows */
  const uint64_t w_row = gpu_tensor_bytes_dq(t, m5_dq_type(f, t)) / V; /* the device's row, not the file's (--q8-dense) */
  const uint64_t best = f->mtp_bands ? (uint64_t)M5_HEAD_MAX_ROWS * (V / BANDS_IDS) : 0u;
  M5Head *h = &f->head;
  const GpuArenaSlice slices[] = {
      {&h->bounds, bounds},
      {&h->scratch, scratch},
      {(void **)&h->best, best},
  };
  const uint64_t slab_b = gpu_arena_align(gpu_arena_bytes(0, slices, sizeof slices / sizeof *slices));
  const uint64_t tmp_b = shared ? 0u : 4096ull * D * M5_F; /* gpu_q4_rows temporary F32 dequant chunk */
  const uint64_t need = (shared ? 0u : q4) + (tmp_b > slab_b ? tmp_b : slab_b);
  if (built + need > budget)
    return true; /* the experts' memory first: the full head needs no copy */

  void *q4_own = NULL, *slab = NULL;
  void *q4_use = shared ? f->mtp_head : NULL;
  if (!shared)
  {
    if (!gpu_q4_rows(f->ledger, ty, m5_dev(f, t), w_row, V, D, &q4_own))
      return osmos_clear(err), true; /* tight budget: fall back to full head */
    q4_use = q4_own;
  }
  if (ledger_malloc(f->ledger, &slab, slab_b) != hipSuccess)
  {
    if (q4_own)
      (void)ledger_free(f->ledger, q4_own);
    return osmos_clear(err), true; /* tight budget: fall back to full head */
  }
  gpu_arena_carve(slab, 0, slices, sizeof slices / sizeof *slices);
  if (!m5_head_bounds(ty, m5_dev(f, t), q4_use, V, D, h->bounds, f->st) || !gpu_stream_drain(f->st))
  {
    (void)ledger_free(f->ledger, slab);
    if (q4_own)
      (void)ledger_free(f->ledger, q4_own);
    *h = (M5Head){0};
    return osmos_fail(err, "m5: GPU call failed building head bounds");
  }
  h->q4 = q4_use, h->slab = slab;
  if (q4_own && !gpu_bufs_adopt(&f->bufs, f->ledger, &h->q4, q4))
  {
    (void)ledger_free(f->ledger, q4_own);
    (void)ledger_free(f->ledger, slab);
    *h = (M5Head){0};
    return osmos_fail(err, "out of memory (the head's Q4_0 copy)");
  }
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &h->slab, slab_b))
  {
    (void)ledger_free(f->ledger, slab);
    h->slab = NULL, h->bounds = NULL, h->scratch = NULL, h->best = NULL;
    if (shared)
      h->q4 = NULL;
    return osmos_fail(err, "out of memory (the head's bounds)");
  }
  return true;
}

bool m5_head_defer(M5Forward *f, uint32_t kept, bool read)
{
  M5Head *h = &f->head;
  /* Q4_0 wide_kernel beats full Q8_0 up to 12 rows (3.37 vs 3.99 ms) and full BF16 up to 24 rows (6.12 vs 9.26 ms) */
  const uint32_t cap = m5_type(f, f->w->output) == QTYPE_BF16 ? M5_HEAD_MAX_ROWS : 12u;
  if (!h->q4 || read || kept > cap || f->probe || f->tap || g_osmos_calib_tap)
    return false;
  h->rows = kept;
  for (uint32_t i = 0; i < kept; i++)
    h->have[i] = HEAD_NONE;
  return true;
}

/* the kept rows' inputs: the step's own hidden rows, gathered again when they are not one run (hx is scratch) */
static const float *head_in(const M5Forward *f)
{
  const uint32_t D = (uint32_t)f->w->geo.n_embd;
  return kept_gather_device(f->h_out, D, f->slot, f->rows, f->head.rows, f->hx, f->st);
}

bool m5_head_need(void *ctx, uint32_t slot, uint32_t n, float margin)
{
  M5Forward *f = ctx;
  M5Head *h = &f->head;
  if (!h->rows)
    return true; /* the step scored them */
  if (!n || slot >= h->rows || n > h->rows - slot)
    return false;
  if (!(margin >= 0.0f && margin <= M5_HEAD_MARGIN_MAX))
    margin = INFINITY;
  bool have = true, rough = true;
  for (uint32_t i = slot; i < slot + n; i++)
    have = have && h->have[i] >= margin, rough = rough && h->have[i] <= HEAD_ROUGH;
  if (have)
    return true;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, V = (uint32_t)f->w->geo.n_vocab;
  f->stream_idle = false;
  const float *x = head_in(f);
  bool ok = x != NULL;
  const bool full = isinf(margin) || !rough; /* (screened under a lesser margin: its rough scores are gone) */
  if (h->have[slot] == HEAD_NONE) /* the step's rows in one launch, whoever reads the others */
  {
    ok = ok && (full ? m5_mat(f, f->w->output, V, D, x, h->rows, f->logits, false)
                     : mv_strided(QTYPE_Q4_0, h->q4, V, D, x, D, h->rows, f->logits, V, f->st));
    for (uint32_t i = 0; i < h->rows; i++)
      h->have[i] = full ? INFINITY : HEAD_ROUGH;
  }
  else if (full)
    ok = ok && m5_mat(f, f->w->output, V, D, x + (uint64_t)slot * D, n, f->logits + (uint64_t)slot * V, false);
  if (!full)
    ok = ok && m5_head_screen(m5_type(f, f->w->output), m5_dev(f, f->w->output), h->bounds, V, D, x + (uint64_t)slot * D,
                              n, margin, f->logits + (uint64_t)slot * V, h->scratch, NULL,
                              h->best ? h->best + (uint64_t)slot * (V / BANDS_IDS) : NULL, f->st);
  for (uint32_t i = slot; i < slot + n; i++)
    h->have[i] = full ? INFINITY : margin;
  for (uint32_t i = 0; !ok && i < h->rows; i++)
    h->have[i] = HEAD_NONE; /* a launch refused: the next reader starts over */
  return ok;
}

bool m5_head_picks(M5Forward *f, uint32_t slot, const float **y, const uint8_t **best)
{
  const M5Head *h = &f->head;
  const uint64_t V = (uint64_t)f->w->geo.n_vocab;
  *y = f->logits + slot * V, *best = NULL;
  if (slot >= h->rows)
    return true; /* the step scored it */
  if (h->have[slot] == HEAD_NONE)
    return m5_head_need(f, slot, 1, INFINITY);
  if (h->have[slot] >= 0.0f && !isinf(h->have[slot]))
    *y = NULL, *best = h->best + slot * (V / BANDS_IDS) + f->mtp_prefix / BANDS_IDS;
  return true;
}
