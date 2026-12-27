/* a hy4 step's Engram rows: n-grams hashed from step tokens + sequence's 16-int history ring, read via rowread into
   pinned memory, copied to f->eg_raw and decoded to f->eg_rows */
#include <hip/hip_runtime_api.h>

#include "hy4_impl.h"
#include "osmos/gpu/quant.h"
#include "osmos/mem/rowstream.h"

bool hy4_engram_offsets(Hy4Forward *f, const Hy4Run *run, uint32_t runs, uint32_t n, const int32_t *tokens,
                        bool issue_first)
{
  const Hy4Geometry *g = &f->w->geo;
  const int L = g->n_engram, cols = engram_cols(f->eg), ng = engram_ngram(f->eg);
  const GgufTensor *t = f->w->engram_table;
  int64_t rows[HY4_MAX_ENGRAM * HY4_MAX_ENGRAM_COLS];
  int32_t last[ENGRAM_MAX_NGRAM];
  if (L * cols > (int)(sizeof rows / sizeof *rows))
    return false;
  (void)rowstream_wait(&f->eg_rs);
  for (uint32_t r = 0; r < runs; r++)
    for (uint32_t k = 0; k < run[r].len; k++)
    {
      const Hy4Seq *s = run[r].s;
      const int32_t p = s->pos + (int32_t)k;
      const int have = p + 1 < ng ? p + 1 : ng;
      for (int j = 0; j < have; j++)
        last[j] = (uint32_t)j <= k ? tokens[run[r].off + k - (uint32_t)j]
                                   : s->tokens[(uint32_t)(p - j) & HY4_TOK_MASK];
      if (!engram_rows(f->eg, last, have, rows))
        return false;
      const uint64_t tok = run[r].off + k;
      for (int e = 0; e < L; e++)
        for (int c = 0; c < cols; c++)
          f->eg_off[((uint64_t)e * n + tok) * cols + c] =
              t->offset + (f->eg_first[e] + (uint64_t)rows[e * cols + c]) * f->eg_row_bytes;
    }
  if (!issue_first)
    return true;
  return rowstream_issue(&f->eg_rs, 0, (uint32_t)((uint64_t)n * (uint64_t)cols), f->eg_row_bytes);
}

bool hy4_engram_layer(Hy4Forward *f, int e, uint32_t n)
{
  Hy4Forward *root = f->root ? f->root : f;
  const Hy4Geometry *g = &f->w->geo;
  const GgufTensor *t = f->w->engram_table;
  const uint64_t cols = (uint64_t)engram_cols(root->eg), count = n * cols;
  if (f->eg_preloaded)
  {
    if (f->eg_pipe_c0)
    {
      /* Single-threaded chunk 0 on GPU 0: wait only for this layer's pre-issued slice, then kick off all remaining
         Engram rows asynchronously so SSD preads finish completely hidden behind GPU 0's remaining layers. */
      const uint64_t one = (uint64_t)f->eg_stride_n * cols;
      const uint64_t total = (uint64_t)g->n_engram * one;
      bool ok = rowstream_wait(&root->eg_rs);
      if (ok)
      {
        if (f->eg_pipe_e0_end == 1u)
        {
          if (total > count)
            ok = rowstream_issue(&root->eg_rs, count, (uint32_t)(total - count), root->eg_row_bytes);
          f->eg_pipe_c0 = false;
        }
        else if (e + 1 < (int)f->eg_pipe_e0_end)
          ok = rowstream_issue(&root->eg_rs, (uint64_t)(e + 1) * one, (uint32_t)one, root->eg_row_bytes);
        else
        {
          if (e + 1 < g->n_engram)
            ok = rowstream_issue(&root->eg_rs, (uint64_t)(e + 1) * one, (uint32_t)(total - (uint64_t)(e + 1) * one),
                                 root->eg_row_bytes);
          f->eg_pipe_c0 = false;
        }
      }
      if (!ok)
        return false;
    }
    const uint64_t at = ((uint64_t)e * (uint64_t)f->eg_stride_n + (uint64_t)f->eg_tok_off) * cols;
    const uint8_t *src = f->eg_preloaded + at * root->eg_row_bytes;
    return hipMemcpyAsync(f->eg_raw, src, count * root->eg_row_bytes, hipMemcpyHostToDevice, (hipStream_t)f->st) ==
               hipSuccess &&
           (t->type == QTYPE_BF16 ||
            quant_dequant(t->type, f->eg_raw, count * (uint64_t)g->engram_dim, f->eg_rows, f->st));
  }
  const uint64_t at = (uint64_t)e * count;
  const double t0 = root->pf.on ? osmos_now_s() : 0;
  bool ok = rowstream_wait(&root->eg_rs);
  if (ok && e + 1 < g->n_engram)
    ok = rowstream_issue(&root->eg_rs, at + count, (uint32_t)count, root->eg_row_bytes);
  const double t1 = root->pf.on ? osmos_now_s() : 0;
  ok = ok && hipMemcpyAsync(f->eg_raw, rowstream_rows(&root->eg_rs, at), count * root->eg_row_bytes,
                            hipMemcpyHostToDevice, (hipStream_t)f->st) == hipSuccess &&
       (t->type == QTYPE_BF16 ||
        quant_dequant(t->type, f->eg_raw, count * (uint64_t)g->engram_dim, f->eg_rows, f->st));
  if (root->pf.on)
    root->pf.rowread_s += t1 - t0, root->pf.copy_s += osmos_now_s() - t1, root->pf.rows += count,
        root->pf.bytes += count * root->eg_row_bytes;
  return ok;
}
