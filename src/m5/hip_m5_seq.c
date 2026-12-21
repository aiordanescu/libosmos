/* Mistral 5 sequence lifecycle (osmos/m5/forward.h): GDP ring slabs, paged DSA KV, rollback & reset */
#include <stdlib.h>

#include "m5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/run/gpu.h"

uint64_t m5_seq_vram_bytes(const M5Forward *f)
{
  if (!f)
    return 0;
  const M5Geometry *g = &f->w->geo;
  int ngdp = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (g->is_gdp[l])
      ngdp++;
  const uint64_t conv_each =
      gpu_arena_align((uint64_t)M5_RING_SLOTS * (uint64_t)f->d_conv * (uint64_t)(g->gdp_conv - 1) * M5_F);
  const uint64_t ssm_each = gpu_arena_align((uint64_t)M5_RING_SLOTS * (uint64_t)g->gdp_v_heads *
                                            (uint64_t)g->gdp_v_dim * (uint64_t)g->gdp_qk_dim * M5_F);
  uint64_t b = (uint64_t)ngdp * (conv_each + ssm_each);
  if (f->has_mtp)
    b += (uint64_t)M5_RING_SLOTS * (uint64_t)g->n_embd * M5_F + GPU_BUFS_PAD;
  return b + 4u * GPU_BUFS_PAD;
}

M5Seq *m5_seq_create(M5Forward *f, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f)
    return osmos_fail(err, "m5: no forward"), NULL;
  M5Seq *s = calloc(1, sizeof *s);
  if (!s)
    return osmos_fail(err, "out of memory"), NULL;
  s->f = f, s->bufs.ledger = f->ledger, s->mtp_pend_pos = -1, s->mtp_seed_from = -1;
  for (uint32_t k = 0; k < M5_RING_SLOTS; k++)
    s->mtp_pend_slot[k] = -1;
  const M5Geometry *g = &f->w->geo;

  const uint64_t conv_each =
      gpu_arena_align((uint64_t)M5_RING_SLOTS * (uint64_t)f->d_conv * (uint64_t)(g->gdp_conv - 1) * M5_F);
  const uint64_t ssm_each = gpu_arena_align((uint64_t)M5_RING_SLOTS * (uint64_t)g->gdp_v_heads *
                                            (uint64_t)g->gdp_v_dim * (uint64_t)g->gdp_qk_dim * M5_F);
  int ngdp = 0;
  for (int l = f->layer_lo; l < f->layer_hi; l++)
    if (g->is_gdp[l])
      ngdp++;

  bool ok = kv_seq_pages_alloc(&s->kv, f->ledger, kv_pages_for(f->max_ctx, KV_PAGE_TOKENS));
  if (ok && ngdp > 0)
    ok = m5_alloc(&s->bufs, &s->conv_slab, (uint64_t)ngdp * conv_each) &&
         m5_alloc(&s->bufs, &s->ssm_slab, (uint64_t)ngdp * ssm_each);
  if (ok)
  {
    int k = 0;
    for (int l = f->layer_lo; l < f->layer_hi; l++)
      if (g->is_gdp[l])
      {
        const int gi = g->gdp_idx[l];
        s->conv_st[gi] = (float *)(s->conv_slab + (uint64_t)k * conv_each);
        s->ssm_st[gi] = (float *)(s->ssm_slab + (uint64_t)k * ssm_each);
        k++;
      }
  }
  if (ok && f->has_mtp)
    ok = m5_alloc(&s->bufs, &s->mtp_pend_h, (uint64_t)M5_RING_SLOTS * (uint64_t)g->n_embd * M5_F);
  if (!ok)
    return m5_seq_destroy(s), gpu_fail_alloc(f->ledger, err, "m5: GPU memory refused (sequence state)"), NULL;
  if (!m5_mgpu_seq_create(f, s, err))
    return m5_seq_destroy(s), NULL;
  return s;
}

void m5_seq_destroy(M5Seq *s)
{
  if (!s)
    return;
  m5_mgpu_seq_destroy(s);
  if (s->f)
  {
    if (s->f->st)
      (void)gpu_stream_drain(s->f->st);
    kv_seq_pages_free(s->f->kv_pool, &s->kv, s->f->ledger);
  }
  gpu_bufs_free(&s->bufs);
  free(s);
}

bool m5_seq_reset_to(M5Seq *s, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s)
    return osmos_fail(err, "m5: no sequence");
  if ((!s->f->stream_idle || s->broken) && !m5_mgpu_drain_all(s->f))
  {
    s->broken = true;
    return osmos_fail(err, "m5: GPU call failed before sequence reset");
  }
  s->f->stream_idle = true;
  kv_pool_release(s->f->kv_pool, &s->kv);
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d])
      s->stage_seq[d]->kv_synced = 0;
  s->pos = 0, s->mtp_pos = 0, s->mtp_pend_pos = -1, s->mtp_seed_from = -1, s->mtp_seed_step = 0;
  for (uint32_t k = 0; k < M5_RING_SLOTS; k++)
    s->mtp_pend_slot[k] = -1;
  s->step_id = 0, s->step_pos0 = 0, s->step_off = 0, s->step_n = 0;
  s->back = 0, s->prompt_end = 0, s->broken = false, s->mtp_ready = false;
  return true;
}

int32_t m5_seq_position(const M5Seq *s) { return s ? s->pos : -1; }
uint32_t m5_seq_pages(const M5Seq *s) { return s ? s->kv.n_pages : 0; }
uint32_t m5_seq_reach(const M5Seq *s) { return s && !s->broken ? s->back : 0; }

bool m5_seq_prompt(M5Seq *s, uint32_t end)
{
  if (!s || s->broken || end > s->f->max_ctx)
    return false;
  s->prompt_end = end;
  return true;
}

bool m5_seq_rollback(M5Seq *s, uint32_t n)
{
  if (!s || s->broken || n > s->back)
    return false;
  if (n && !s->f->stream_idle)
  {
    if (!m5_mgpu_drain_all(s->f))
      return s->broken = true, false;
    s->f->stream_idle = true;
  }
  s->pos -= (int32_t)n;
  s->back -= n;
  const int32_t max_mtp = s->pos > 0 ? s->pos - 1 : 0;
  if (s->mtp_pos > max_mtp)
    s->mtp_pos = max_mtp;
  for (uint32_t k = 0; k < M5_RING_SLOTS; k++)
    if (s->mtp_pend_slot[k] >= s->pos)
      s->mtp_pend_slot[k] = -1;
  if (s->f->has_mtp && s->pos > 0 && s->mtp_pend_slot[(uint32_t)(s->pos - 1) % M5_RING_SLOTS] == s->pos - 1)
    s->mtp_pend_pos = s->pos - 1;
  else if (s->mtp_pend_pos >= s->pos)
    s->mtp_pend_pos = -1;
  s->mtp_ready = (s->f->has_mtp && s->pos > 0 && s->mtp_pos == s->pos - 1 && s->mtp_pend_pos == s->pos - 1);
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)s->pos);
  for (uint32_t d = 1; d < s->f->n_stages; d++)
    if (s->stage_seq[d] && s->stage_seq[d]->kv_synced > s->kv.n_pages)
      s->stage_seq[d]->kv_synced = s->kv.n_pages;
  return true;
}

bool m5_seq_draft_ready(const M5Seq *s)
{
  if (!s || !s->f || !s->f->has_mtp || s->broken || !s->mtp_ready || s->pos < 1 || s->mtp_pos != s->pos - 1 ||
      s->mtp_pend_pos != s->pos - 1)
    return false;
  return (uint64_t)s->pos + 1u < s->f->max_ctx;
}

void m5_seq_fail(M5Seq *s)
{
  if (s)
    s->broken = true;
}
