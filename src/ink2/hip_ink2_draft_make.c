/* Inkling-2 DSpark MTP drafter upload, fold construction, persistent pools, and sequence state (ink2_impl.h) */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
#include "osmos/model/tensor.h"
#include "osmos/run/gpu.h"

static uint32_t mtp_kvw(const Ink2Mtp *m) { return (uint32_t)m->n_kv_heads * INK2_MTP_HEAD; }

uint32_t ink2_mtp_ring_rows(const Ink2Forward *f, int l)
{
  const Ink2Mtp *m = f->mtp;
  return m->local[l] ? (uint32_t)(m->window + m->block + INK2_MAX_BACK) : 0u;
}

AttnCoreDesc ink2_mtp_desc(const Ink2Forward *f, int l, uint32_t B)
{
  const Ink2Mtp *m = f->mtp;
  const bool local = m->local[l];
  const uint32_t rows = ink2_mtp_ring_rows(f, l);
  return (AttnCoreDesc){.heads = (uint32_t)m->n_heads,
                        .kv_heads = (uint32_t)m->n_kv_heads,
                        .dk = INK2_MTP_HEAD,
                        .dv = INK2_MTP_HEAD,
                        .k_rows = ATTN_ROWS_F16,
                        .v_rows = ATTN_ROWS_F16,
                        .window = local ? (uint32_t)(m->window + m->block - 1) : 0,
                        .scaling = 1.0f / sqrtf((float)INK2_MTP_HEAD),
                        .term = ATTN_TERM_NONE,
                        .sink = ATTN_SINK_NONE,
                        .gate = ATTN_GATE_NONE,
                        .block = ATTN_BLOCK_DRAFT,
                        .slots = rows,
                        .max_tokens = B,
                        .max_keys = (local ? rows : f->max_ctx) + B,
                        .page_size = local ? 0u : KV_PAGE_TOKENS};
}

bool ink2_mtp_up(Ink2Forward *f, char *err)
{
  const Ink2Mtp *m = f->mtp;
  const Gguf *g = m->model;
  Ink2MtpDev *d = &f->md;
  const uint32_t C = (uint32_t)m->n_embd, R = (uint32_t)m->rank, T = f->max_tokens, B = (uint32_t)m->block,
                 VR = (uint32_t)f->w->output->dims[1], KV = mtp_kvw(m), N = INK2_DRAFT_LANES, NB = N * B;
  bool ok = true;
  for (int l = 0; ok && l < m->n_layers; l++)
  {
    const Ink2MtpLayer *L = &m->layer[l];
    ok = ink2_up_raw_of(f, g, L->q, true, &d->wq[l]) && ink2_up_raw_of(f, g, L->k, true, &d->wk[l]) &&
         ink2_up_raw_of(f, g, L->v, true, &d->wv[l]) && ink2_up_raw_of(f, g, L->k_ctx, true, &d->wkc[l]) &&
         ink2_up_raw_of(f, g, L->v_ctx, true, &d->wvc[l]) && ink2_up_raw_of(f, g, L->o, true, &d->wo[l]) &&
         ink2_up_raw_of(f, g, L->gate, true, &d->wgate[l]) && ink2_up_raw_of(f, g, L->up, true, &d->wup[l]) &&
         ink2_up_raw_of(f, g, L->down, true, &d->wdown[l]) && ink2_up_f32_of(f, g, L->in_norm, &d->in_norm[l]) &&
         ink2_up_f32_of(f, g, L->post_norm, &d->post_norm[l]) && ink2_up_f32_of(f, g, L->dflare_norm, &d->dflare[l]) &&
         ink2_up_f32_of(f, g, L->q_norm, &d->q_norm[l]) && ink2_up_f32_of(f, g, L->k_norm, &d->k_norm[l]) &&
         ink2_up_f32_of(f, g, L->k_norm_ctx, &d->k_norm_ctx[l]);
  }
  ok = ok && ink2_up_f32_of(f, g, m->mask, &d->mask) && ink2_up_f32_of(f, g, m->norm, &d->norm) &&
       ink2_up_f32_of(f, g, m->m_dflare, &d->m_dflare) && ink2_up_f32_of(f, g, m->m_rnn_b, &d->rnn_b) &&
       ink2_up_raw_of(f, g, m->m_w1, false, &d->w1);
  if (!ok)
    return osmos_fail(err, "the drafter: a drafter tensor not read or uploaded");

  /* Mixtures: softmax over taps per stage (reject non-finite weights / degenerate sums) */
  uint64_t n = 0;
  float *fw = tensor_f32(g, m->fuse, &n), *rnn = NULL, *hw = NULL, *hb = NULL;
  ok = fw && n == (uint64_t)(m->n_layers + 1) * (uint64_t)m->n_taps;
  for (int st = 0; ok && st <= m->n_layers; st++)
  {
    float *row = fw + (size_t)st * (size_t)m->n_taps;
    float mx = row[0], sum = 0.0f;
    for (int k = 0; k < m->n_taps; k++)
    {
      if (!isfinite(row[k]))
      {
        ok = false;
        break;
      }
      if (row[k] > mx)
        mx = row[k];
    }
    if (!ok)
      break;
    for (int k = 0; k < m->n_taps; k++)
      sum += row[k] = expf(row[k] - mx);
    if (!isfinite(sum) || !(sum > 0.0f))
    {
      ok = false;
      break;
    }
    for (int k = 0; k < m->n_taps; k++)
      row[k] /= sum;
  }
  ok = ok && ink2_up_host(f, fw, n, &d->alpha);

  /* Split rnn_proj columns into [state | prev] (2*R) and [hidden | features] (2*C) */
  ok = ok && (rnn = tensor_f32(g, m->m_rnn_w, &n)) != NULL;
  if (ok)
  {
    const uint32_t cols = 2 * R + 2 * C, rows = 3 * R;
    float *sp = malloc((size_t)rows * 2 * R * 4), *hf = malloc((size_t)rows * 2 * C * 4);
    ok = sp && hf;
    for (uint32_t r = 0; ok && r < rows; r++)
      memcpy(sp + (size_t)r * 2 * R, rnn + (size_t)r * cols, 2 * R * 4),
          memcpy(hf + (size_t)r * 2 * C, rnn + (size_t)r * cols + 2 * R, 2 * C * 4);
    ok = ok && ink2_up_host(f, sp, (uint64_t)rows * 2 * R, &d->w_sp) &&
         ink2_up_host(f, hf, (uint64_t)rows * 2 * C, &d->w_hf);
    free(sp), free(hf);
  }

  /* Fold: target output head @ hidden_out transposed to [VR][R] Q8_0 (reuse idle f->scratch when big enough) */
  ok = ok && (hw = tensor_f32(g, m->m_hidden_w, &n)) != NULL && (hb = tensor_f32(g, m->m_hidden_b, &n)) != NULL;
  float *cols = NULL, *dcols = NULL, *dt = NULL, *dt_alloc = NULL, *db = NULL;
  if (ok)
  {
    cols = malloc((size_t)R * C * 4);
    ok = cols != NULL;
    for (uint32_t r = 0; ok && r < R; r++)
      for (uint32_t c = 0; c < C; c++)
        cols[(size_t)r * C + c] = hw[(size_t)c * R + r];
    const uint64_t dt_bytes = (uint64_t)R * VR * 4;
    if (ok && f->scratch && f->scratch_bytes >= dt_bytes)
      dt = (float *)f->scratch;
    else if (ok)
    {
      ok = ledger_malloc(f->ledger, (void **)&dt_alloc, dt_bytes) == hipSuccess;
      dt = dt_alloc;
    }
    ok = ok && ledger_malloc(f->ledger, (void **)&dcols, (size_t)R * C * 4) == hipSuccess &&
         hipMemcpy(dcols, cols, (size_t)R * C * 4, hipMemcpyHostToDevice) == hipSuccess &&
         ledger_malloc(f->ledger, (void **)&db, (size_t)C * 4) == hipSuccess &&
         hipMemcpy(db, hb, (size_t)C * 4, hipMemcpyHostToDevice) == hipSuccess &&
         mv_strided(ink2_mat_type(f, f->w->output), f->output, VR, C, dcols, C, R, dt, VR, f->st) &&
         ink2_dalloc(f, &d->fold, (uint64_t)VR * R / QTYPE_Q8_0_VALUES * QTYPE_Q8_0_BYTES) &&
         ink2_transpose_q8_0(dt, R, VR, d->fold, f->st) &&
         ink2_dalloc(f, (void **)&d->fold_b, (uint64_t)VR * 4) &&
         mv_strided(ink2_mat_type(f, f->w->output), f->output, VR, C, db, C, 1, d->fold_b, VR, f->st) &&
         hipDeviceSynchronize() == hipSuccess;
    if (!ok)
      (void)hipDeviceSynchronize();
  }
  free(fw), free(rnn), free(hw), free(hb), free(cols);
  void *tmp[] = {dcols, dt_alloc, db};
  for (size_t i = 0; i < sizeof tmp / sizeof *tmp; i++)
    if (tmp[i])
      ledger_free(f->ledger, tmp[i]);
  if (!ok)
    return osmos_fail(err, "the drafter: the drafter's mixtures, Markov projections or fold not made");

  /* Persistent taps buffer; transient buffers d->mix..d->x16 are already carved inside f->scratch */
  if (!ink2_dalloc(f, (void **)&d->taps, (uint64_t)T * (uint64_t)m->n_taps * C * 4))
    return gpu_fail_alloc(f->ledger, err, "the drafter: GPU memory refused (taps)");

  /* Full MTP layer paged KV pools */
  const uint32_t total_pages = kv_pool_total(f->kv_pool);
  const uint64_t mb = (uint64_t)total_pages * KV_PAGE_TOKENS * KV * sizeof(uint16_t);
  for (int l = 0; l < m->n_layers; l++)
  {
    if (m->local[l])
      continue;
    if (!ink2_dalloc(f, (void **)&f->mk_pool[l], mb) || !ink2_dalloc(f, (void **)&f->mv_pool[l], mb))
      return gpu_fail_alloc(f->ledger, err, "the drafter: GPU memory refused (the drafter's KV cache pool)");
    f->kv_bytes += 2 * mb;
  }

  const uint64_t scr_bytes = (uint64_t)N * ink2_mtp_attn_scratch_one(f, B);
  for (int l = 0; l < m->n_layers; l++)
  {
    const AttnCoreDesc ld = ink2_mtp_desc(f, l, B);
    if (!(d->attn[l] = attn_core_create(&ld, d->scr, scr_bytes, err)))
      return false;
  }

  /* Coherent mapped control/output buffers (zero H2D/D2H SDMA copies per draft/seed) */
  if (!gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &d->pin_pos, &d->pos, (uint64_t)NB * 4) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &d->pin_y, &d->prev, (uint64_t)N * 4) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &d->pin_ids, &d->ids, (uint64_t)NB * 4) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &d->pin_probs, &d->probs, (uint64_t)NB * 4) ||
      !gpu_bufs_mapped_ptr(&f->bufs, f->ledger, &d->pin_overflow, &d->overflow, 4) || !(d->ev = gpu_event_create()))
    return gpu_fail_alloc(f->ledger, err, "the drafter: mapped staging or wait event refused");
  *d->pin_overflow = 0;
  d->ovf = (OverflowFlag){d->overflow, 4, false, NULL};
  return overflow_reset(&d->ovf, err);
}

bool ink2_mtp_seq_make(Ink2Seq *s)
{
  const Ink2Forward *f = s->f;
  const uint32_t KV = mtp_kvw(f->mtp);
  for (int l = 0; l < f->mtp->n_layers; l++)
  {
    s->mrows[l] = ink2_mtp_ring_rows(f, l);
    if (!s->mrows[l])
      continue;
    const uint64_t bytes = (uint64_t)s->mrows[l] * KV * 2;
    if (ledger_malloc(f->ledger, (void **)&s->mk[l], bytes) != hipSuccess ||
        ledger_malloc(f->ledger, (void **)&s->mv[l], bytes) != hipSuccess)
      return false;
  }
  s->mfrom = s->mend = 0, s->mlast_ok = false;
  return ledger_malloc(f->ledger, (void **)&s->mlast, (uint64_t)f->mtp->n_taps * (uint64_t)f->mtp->n_embd * 4) ==
         hipSuccess;
}

void ink2_mtp_seq_free(Ink2Seq *s)
{
  OsmosLedger *l = s->f->ledger;
  for (int i = 0; i < INK2_MTP_MAX_LAYERS; i++)
  {
    if (s->mk[i])
      ledger_free(l, s->mk[i]);
    if (s->mv[i])
      ledger_free(l, s->mv[i]);
  }
  if (s->mlast)
    ledger_free(l, s->mlast);
}
