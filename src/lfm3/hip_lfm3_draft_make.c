/* LFM3 DFlash2 setup: strict geometry/codebook validation, weight upload, mm eligibility, dedicated overflow flag,
   and arena-borrowed multi-lane DfBuf (lfm3_impl.h) */
#include <stdlib.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

static bool df_mm_fits_cb(void *ctx, uint32_t type, uint32_t rows, uint32_t cols)
{
  (void)ctx;
  return (mm_known(type) || type == QTYPE_BF16) && mm_fits(type, rows, cols);
}

bool lfm3_df_validate(Lfm3Forward *f, const Q4xDflash *df, Q4xDflashGeometry *gw_out, uint64_t *scratch_out, char *err)
{
  *scratch_out = 0;
  const Lfm3Geometry *g = &f->w->geo;
  if (!df_validate_taps(df ? &df->geo : NULL, g->n_layers, false, f->tap_of, LFM3_MAX_LAYERS, err))
    return false;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab)
    return osmos_fail(err, "a drafter not of these weights (its width or vocabulary)");
  if (dg->confidence || !dg->conv_group || !dg->sel_rank || dg->final_tap)
    return osmos_fail(err, "LFM3 supports DFlash2 drafters only (not DSpark or final-tap)");
  if (!df->sel_pred || !df->sel_succ || df->sel_pred->type != QTYPE_Q8_0 || df->sel_succ->type != QTYPE_Q8_0)
    return osmos_fail(err, "DFlash2 selector codebooks must be Q8_0");
  f->df_ring = df_ring_size((uint32_t)dg->window, LFM3_MAX_BACK + 1u, f->max_ctx);
  *gw_out = *dg;
  gw_out->block = dg->block * LFM3_DRAFT_LANES;
  *scratch_out = df_buffers_scratch_bytes(gw_out, f->max_tokens, f->max_ctx, f->df_ring);
  return *scratch_out > 0 || osmos_fail(err, "invalid drafter buffer geometry");
}

bool lfm3_df_make(Lfm3Forward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, char *err)
{
  if (!df)
    return true;
  f->df = df;
  const Q4xDflashGeometry *dg = &df->geo;
  const uint32_t D = (uint32_t)dg->n_embd, R = (uint32_t)dg->sel_rank;
  const uint64_t T = (uint64_t)dg->n_taps * D;
  f->df_all_mm = df->fc && df_mm_fits_cb(NULL, df->fc->type, D, (uint32_t)T) && df->sel_proj &&
                 df_mm_fits_cb(NULL, df->sel_proj->type, R, D) && df_all_mm_ok(df, NULL, df_mm_fits_cb, NULL);
  if (!gpu_upload_table(f->ledger, df->model, GPU_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  if (!(f->df_in_joint = calloc(df->model->n_tensors, sizeof *f->df_in_joint)))
    return osmos_fail(err, "out of memory");
  if (!df_join_kv(&f->bufs, f->ledger, df, f->df_dev, NULL, f->df_in_joint, f->df_joints,
                  (uint32_t)(sizeof f->df_joints / sizeof *f->df_joints), err))
    return false;
  if (!df_common_bufs_init(&f->bufs, f->ledger, gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch,
                           f->scratch_bytes, &f->taps, &f->df_pin_overflow, &f->df_overflow, &f->df_ovf, &f->d, err))
    return false;
  /* the drafter's Q4_0 head: a speed-up alone - skip proactively when VRAM is tight to avoid settle() stalls
     and sticky ledger->why pollution on best-effort fallback */
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (f->head_type == QTYPE_Q8_0 && D % QTYPE_Q4_0_VALUES == 0 && df_mm_fits_cb(NULL, QTYPE_Q4_0, V & ~15u, D))
  {
    const uint64_t q4_bytes = (uint64_t)V * (D / QTYPE_Q4_0_VALUES) * QTYPE_Q4_0_BYTES;
    const uint64_t need = q4_bytes + 4096ull * (uint64_t)D * sizeof(float);
    if (!f->ledger || ledger_vram_left(f->ledger) >= need)
    {
      if (!gpu_q4_rows(f->ledger, f->head_type, f->head, q4x_kv_row_bytes(D), V, D, &f->df_head))
      {
        (void)hipGetLastError(); /* a refused hipMalloc's error not left for the next launch's check */
        ledger_clear_why(f->ledger);
      }
      else if (!gpu_bufs_adopt(&f->bufs, f->ledger, &f->df_head, q4_bytes))
        ledger_free(f->ledger, f->df_head), f->df_head = NULL;
    }
  }
  return true;
}
