/* MiniCPM5 DSpark setup: tap/geometry validation, chunked BF16->Q8_0 conversion via gpu_q8_rows, coherent mapped
   overflow control, and DfBuf borrowing f->scratch (mc5_impl.h) */
#include <stdlib.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

/* convert the drafter's BF16 2D weight/markov matrices to Q8_0 in 4096-row chunks via gpu_q8_rows (cuts load VRAM peak
   by ~123.5 MiB and drains before freeing temp memory); confidence head stays BF16 */
static bool to_q8(Mc5Forward *f, const Q4xDflash *df)
{
  const Gguf *g = df->model;
  for (size_t i = 0; i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    if (t->type != QTYPE_BF16 || t->n_dims != 2 || t == df->conf_proj || t->dims[0] % Q4X_KV_BLOCK)
      continue;
    const uint64_t rows = t->dims[1], cols = t->dims[0];
    if (rows > UINT32_MAX || cols > UINT32_MAX)
      return false;
    void *q = NULL;
    if (!gpu_q8_rows(f->ledger, QTYPE_BF16, f->df_dev[i], cols * 2, (uint32_t)rows, (uint32_t)cols, &q))
      return false;
    ledger_free(f->ledger, f->df_dev[i]);
    f->df_dev[i] = q;
    f->df_type[i] = QTYPE_Q8_0;
  }
  return true;
}

bool mc5_df_validate(Mc5Forward *f, const Q4xDflash *df, uint32_t window, Q4xDflashGeometry *gw_out,
                     uint64_t *scratch_out, char *err)
{
  *scratch_out = 0;
  const Mc5Geometry *g = &f->w->geo;
  if (!df_validate_taps(df ? &df->geo : NULL, g->n_layers, false, f->tap_of, MC5_MAX_LAYERS, err))
    return false;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab || !dg->confidence || dg->conv_group)
    return osmos_fail(err, "a drafter not of these weights (its width, its vocabulary) or not DSpark");
  if (window && (window < (uint32_t)dg->block || window > Q4X_DFLASH_WINDOW_MAX))
    return osmos_fail(err, "the drafter's window below its block or past Q4X_DFLASH_WINDOW_MAX");
  Q4xDflashGeometry gw = *dg; /* (the window the forward's: the core's attention made for it) */
  gw.window = window ? (int)window : dg->window;
  gw.block = dg->block * MC5_DRAFT_LANES; /* (the buffers' block rows: MC5_DRAFT_LANES lanes' blocks, df_draft_lanes) */
  f->df_window = (uint32_t)gw.window < f->max_ctx ? (uint32_t)gw.window : f->max_ctx;
  f->df_ring = df_ring_size((uint32_t)gw.window, MC5_MAX_BACK + 1, f->max_ctx);
  *gw_out = gw;
  *scratch_out = df_buffers_scratch_bytes(&gw, f->max_tokens, f->max_ctx, f->df_ring);
  return *scratch_out > 0 || osmos_fail(err, "invalid drafter buffer geometry");
}

static uint64_t df_tensor_bytes(const Mc5Forward *f, size_t i)
{
  const GgufTensor *t = &f->df->model->tensors[i];
  return f->df_type[i] == t->type ? t->bytes : t->dims[1] * q4x_kv_row_bytes((uint32_t)t->dims[0]);
}

static bool df_mm_takes_init(void *ctx, uint32_t type, uint32_t rows, uint32_t cols)
{
  (void)ctx;
  return (type == QTYPE_BF16 || mm_known(type)) && mm_fits(type, rows, cols);
}

bool mc5_df_make(Mc5Forward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, bool q8, char *err)
{
  if (!df)
    return true;
  f->df = df;
  if (!(f->df_type = malloc((size_t)df->model->n_tensors * sizeof *f->df_type)) ||
      !(f->df_in_joint = calloc((size_t)df->model->n_tensors, sizeof *f->df_in_joint)))
    return osmos_fail(err, "out of memory");
  for (size_t i = 0; i < df->model->n_tensors; i++)
    f->df_type[i] = df->model->tensors[i].type;
  if (!gpu_upload_table(f->ledger, df->model, GPU_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  if (q8 && !to_q8(f, df))
    return gpu_fail_alloc(f->ledger, err, "the drafter's Q8_0 copy not made (GPU memory)");
  f->df_all_mm = df_all_mm_ok(df, f->df_type, df_mm_takes_init, NULL);
  if (!df_join_kv(&f->bufs, f->ledger, df, f->df_dev, f->df_type, f->df_in_joint, f->df_joints,
                  2 * Q4X_DFLASH_MAX_LAYERS, err))
    return false;
  f->df_bytes = 0;
  for (size_t i = 0; i < df->model->n_tensors; i++)
    if (!f->df_in_joint[i])
      f->df_bytes += df_tensor_bytes(f, i);
  return df_common_bufs_init(&f->bufs, f->ledger, gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch,
                             f->scratch_bytes, &f->taps, &f->df_pin_overflow, &f->df_overflow, &f->df_ovf, &f->d, err);
}
