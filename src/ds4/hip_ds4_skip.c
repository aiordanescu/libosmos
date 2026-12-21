#include <string.h>

#include <hip/hip_runtime_api.h>

#include "ds4_impl.h"
#include "osmos/gpu/ops.h"
#include "osmos/err.h"

/* the decoder skip. DeepSeek-V4.1's layers past the last KV source (dec: the decoder's first layer) take their
   compressed KV from dec alone and keep nothing of a token but its window; so a prompt token's decoder state past dec
   is read only through the windows - the last token's needs (layers past dec) (window - 1) positions before it
   (each layer a window more). a sequence told its prompt's end (seq_prompt) runs layers past dec only for its tokens
   within that reach of the end; dec itself runs for every token (its compressed rows and window are every position's).
   the tokens kept have every input they read - the windows past dec floored at dec_from, below which nothing kept
   reads - so their bits, and every token's after them, are the bits of the whole run */

void fwd_decoder(Forward *f)
{
  const Geometry *g = f->g;
  f->dec = -1, f->reach = 0;
  int s = -1;
  for (int l = 0; l < f->n_layers; l++)
    if (g->kv_source[l])
      s = l;
  if (s < 0 || s == f->n_layers - 1)
    return;
  for (int l = s + 1; l < f->n_layers; l++) /* past s: no state of a token's own but its window */
    if (g->kv_source[l] || g->engram[l] || (g->compress[l] && g->kv_from[l] != s))
      return;
  f->dec = s;
  f->reach = (uint32_t)(f->n_layers - 1 - s) * (uint32_t)(g->window - 1) + 1;
}

/* the step's plan: each token kept past dec or not, its logits wanted or not; a sequence's tokens ascend in the step,
   so its kept ones, and its wanted ones, are its last */
void fwd_plan(Forward *f)
{
  uint32_t k = 0;
  for (uint32_t i = 0; i < f->n; i++)
  {
    Seq *s = f->bs[i];
    const int64_t p = f->pos_h[i], end = s->prompt_end;
    const bool keep = f->dec < 0 || !end || p + f->reach >= end;
    f->want[i] = !end || p + 1 >= end;
    if (keep)
      f->row[k++] = (int32_t)i;
    else
      s->dec_from = (int32_t)p + 1;
  }
  f->n_all = f->n;
  f->n_keep = k;
}

/* past dec: the kept tokens only, their streams and the last layer's pre gathered to the step's first rows */
bool fwd_compact(Forward *f, char *err)
{
  const uint32_t nk = f->n_keep, hc = f->g->hc, D = f->g->n_embd;
  if (nk == f->n)
    return true;
  f->n = nk;
  if (!nk) /* the whole step before the reach: done at dec */
    return true;
  Scratch *b = &f->b;
  /* B1: write compacted positions/oa_cnt into disjoint pinned slots so begin()'s async DMA is never clobbered */
  for (uint32_t k = 0; k < nk; k++)
  {
    const int32_t i = f->row[k]; /* i >= k: in order, nothing read is overwritten first */
    f->pin->keep[k] = i, f->bs[k] = f->bs[i], f->pin->pos_comp[k] = f->pos_h[i], f->want[k] = f->want[i];
  }
  f->pos_h = f->pin->pos_comp;
  Sub *sub = &f->sub[f->cur];
  const bool send_oa = sub->oa_cnt_val != nk;
  if (send_oa)
  {
    for (int k = 0; k < f->g->o_groups; k++)
      f->pin->oa_cnt_comp[k] = (int32_t)nk;
    sub->oa_cnt_val = nk;
  }
  f->at = f->pos_h[0];
  f->clist_sub = -1;
  /* fast-path non-overlapping contiguous tail: direct D2D copy halves DRAM traffic and skips 5 gather kernels */
  const uint32_t r0 = (uint32_t)f->row[0];
  const bool contig = (uint32_t)f->row[nk - 1] - r0 + 1 == nk && r0 >= nk;
  bool ok = fwd_put_async(b->pos, f->pin->pos_comp, (uint64_t)nk * 4) &&
            (!send_oa || fwd_put_async(b->oa_cnt, f->pin->oa_cnt_comp, (uint64_t)f->g->o_groups * 4));
  if (ok && contig)
    ok = fwd_copy(b->h, b->h + (uint64_t)r0 * hc * D, (uint64_t)nk * hc * D * sizeof(float)) &&
         fwd_copy(b->f_pre, b->f_pre + (uint64_t)r0 * hc, (uint64_t)nk * hc * sizeof(float)) &&
         fwd_copy(b->sel, b->sel + (uint64_t)r0 * OPS_MAX_SELECT, (uint64_t)nk * OPS_MAX_SELECT * 4) &&
         fwd_copy(b->n_sel, b->n_sel + r0, (uint64_t)nk * 4) &&
         (!sub->cand_on || fwd_copy(b->cand, b->cand + (uint64_t)r0 * f->cand_words, (uint64_t)nk * f->cand_words * 4));
  else if (ok)
    ok = fwd_put_async(b->keep, f->pin->keep, (uint64_t)nk * 4) &&
         ops_gather_rows(b->mid, b->h, b->keep, nk, hc * D, NULL) &&
         fwd_copy(b->h, b->mid, (uint64_t)nk * hc * D * sizeof(float)) &&
         ops_gather_rows(b->a_pre, b->f_pre, b->keep, nk, hc, NULL) &&
         fwd_copy(b->f_pre, b->a_pre, (uint64_t)nk * hc * sizeof(float)) &&
         /* the selected rows dec chose, which the layers after reuse (CSA2's Reuse): copies, the bits */
         ops_gather_rows(b->score, (const float *)b->sel, b->keep, nk, OPS_MAX_SELECT, NULL) &&
         fwd_copy(b->sel, b->score, (uint64_t)nk * OPS_MAX_SELECT * 4) &&
         ops_gather_rows((float *)b->rpos, (const float *)b->n_sel, b->keep, nk, 1, NULL) &&
         fwd_copy(b->n_sel, b->rpos, (uint64_t)nk * 4) &&
         /* the candidate blocks' bits (built at dec's index layer, read by the index layers after): the
            kept tokens' rows, the bits copied */
         (!sub->cand_on ||
          (ops_gather_rows(b->score, (const float *)b->cand, b->keep, nk, f->cand_words, NULL) &&
           fwd_copy(b->cand, b->score, (uint64_t)nk * f->cand_words * 4)));
  if (!ok)
    sub->oa_cnt_val = 0;
  return ok || osmos_fail(err, "a GPU call failed (the decoder's compaction)");
}

/* the head for the wanted tokens - each run of them whose step rows follow one another one product, into their
   rows - then the streams back at their rows (a token not kept: its row unspecified) */
bool fwd_head(Forward *f, bool compact_head, char *err)
{
  const Geometry *g = f->g;
  Scratch *b = &f->b;
  const uint32_t n = f->n, hc = g->hc, D = g->n_embd, V = (uint32_t)g->n_vocab;
  bool ok = true;
  if (!n) /* no token past dec: no head, no stream */
  {
    f->n = f->n_all;
    return true;
  }
  if (f->n_layers == g->n_layers)
  {
    /* compact_head: all wanted rows across sub-batches fit in logit_rows (supports multi-run finishing prefill);
       otherwise keep the last sub-batch's trailing logit_rows window at slot row[r] - base */
    const uint32_t base = !compact_head && f->logit_rows && f->n_all > f->logit_rows ? f->n_all - f->logit_rows : 0;
    const uint32_t first = f->cur * FWD_MAX_BATCH; /* the sub-batch's first row of the batch */
    if (!compact_head)
      memset(f->slot, 0xff, f->step_n * sizeof *f->slot);
    bool any = false;
    const bool ready = !f->probe && fwd_mm_takes(fwd_type(f, f->w->output), V, D);
    for (uint32_t k = 0; ok && k < n;)
    {
      if (!f->want[k] || (!compact_head && (uint32_t)f->row[k] < base))
      {
        k++;
        continue;
      }
      any = true;
      uint32_t e = k + 1;
      while (e < n && f->want[e] && f->row[e] == f->row[e - 1] + 1)
        e++;
      const uint32_t run_slot = compact_head ? f->vocab_rows : (uint32_t)f->row[k] - base;
      for (uint32_t r = k; r < e; r++) /* the rows computed: kept, at their slots */
        f->slot[first + (uint32_t)f->row[r]] = (int32_t)(run_slot + (r - k));
      const uint32_t m = e - k;
      if (compact_head)
        f->vocab_rows += m;
      ok = (ready ? ops_hc_pre_rms_x16(b->h + (uint64_t)k * hc * D, b->f_pre + (uint64_t)k * hc, hc, D,
                                       fwd_f32(f, f->w->output_norm), g->rms_eps, m, b->x, b->x16, f->ovf_dev, NULL)
                  : ops_hc_pre_rms(b->h + (uint64_t)k * hc * D, b->f_pre + (uint64_t)k * hc, hc, D,
                                   fwd_f32(f, f->w->output_norm), g->rms_eps, m, b->x, NULL)) &&
           fwd_mat_ready(f, f->w->output, fwd_dev(f, f->w->output), V, D, b->x, D, m,
                         b->vocab + (uint64_t)run_slot * V, V, ready);
      k = e;
    }
    if (!ok)
      return osmos_fail(err, "a GPU call failed (the head)");
    if (!compact_head)
    {
      fwd_probe(f, "logits", -1, f->pos_h[0], b->vocab, (uint64_t)(f->n_all - base) * V, false);
      f->vocab_rows = any ? f->n_all - base : 0;
    }
  }
  if (n == f->n_all)
    return true;
  for (uint32_t i = 0; i < f->n_all; i++)
    f->pin->back[i] = 0;
  for (uint32_t k = 0; k < n; k++)
    f->pin->back[f->row[k]] = (int32_t)k;
  ok = fwd_put_async(b->back, f->pin->back, (uint64_t)f->n_all * 4) &&
       ops_gather_rows(b->mid, b->h, b->back, f->n_all, hc * D, NULL) &&
       fwd_copy(b->h, b->mid, (uint64_t)f->n_all * hc * D * sizeof(float));
  f->n = f->n_all;
  return ok || osmos_fail(err, "a GPU call failed (the stream's rows)");
}
