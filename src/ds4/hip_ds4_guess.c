#include "ds4_impl.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"

/* the next layer's experts guessed a layer ahead, for a small step (a decode's, a verify's: picks fewer than a
   layer's experts - a prompt's step already reads the whole next layer ahead, hip_ds4_ffn.c's prefetch). the guess: the
   next layer's router on this layer's FFN input (the stream it will route moves a layer's residual on), the top
   FWD_GUESS_K a token, written into the host's mapped r_guess. queued before the routing event, so the host's one
   wait covers both; the guessed experts the next layer would stream are then wanted (their reads begun) under this
   layer's experts and the next one's attention. which experts are read ahead changes no bit */

static bool small(const Forward *f, int l)
{
  const uint32_t E = (uint32_t)f->g->n_experts;
  /* (so n < E: within r_guess's rows) */
  (void)l; /* the next visit's layer: f->next (the loop's core revisited, or l + 1) */
  return !f->no_guess && !f->reading && f->next < f->n_layers && f->n * (uint32_t)f->g->n_used < E;
}

/* a prompt's step (its picks a layer's experts at least) with a layer after it: its read ahead the union of the next
   router's picks for its tokens (ahead.h) - the router's own matmul on this layer's input, whatever no_guess says
   (the decode's guess is that; this reads less than a read ahead of every expert) */
bool fwd_prompt_ahead(const Forward *f, int l)
{
  (void)l;
  return f->next < f->n_layers && f->n * (uint32_t)f->g->n_used >= (uint32_t)f->g->n_experts;
}

#define FWD_PROMPT_GUESS_K 6u

static inline uint32_t guess_k(const Forward *f, uint32_t cap)
{
  uint32_t k = (uint32_t)f->g->n_used;
  if (k > FWD_GUESS_K)
    k = FWD_GUESS_K;
  if (k > cap)
    k = cap;
  return k;
}

bool fwd_guess_queue(Forward *f, int l)
{
  if (!f->mem || membrane_whole(f->mem))
    return true;
  if (fwd_prompt_ahead(f, l))
  {
    const LayerWeights *L1 = &f->w->layer[f->next];
    const uint32_t D = f->g->n_embd, E = f->g->n_experts, gk = guess_k(f, FWD_PROMPT_GUESS_K);
    return fwd_mat(f, L1->router, fwd_dev(f, L1->router), E, D, f->b.xf, D, f->n, f->b.logits, E) &&
           ops_router(f->b.logits, (const float *)fwd_dev(f, L1->router_bias), E, gk, f->g->expert_scale, f->n,
                      f->r_guess_dev, f->b.gw, NULL);
  }
  if (!small(f, l))
    return true;
  const Geometry *g = f->g;
  const LayerWeights *L1 = &f->w->layer[f->next];
  Scratch *b = &f->b;
  const uint32_t D = g->n_embd, E = g->n_experts, n = f->n, gk = guess_k(f, FWD_GUESS_K);
  /* b->logits is free: this layer's router has read it (the stream in order). an F32 router's BF16 copy where there
     is one (guess_routers: the guess's alone), its matvec a few tokens a call */
  bool ok = true;
  if (f->guess_router[f->next])
    for (uint32_t t0 = 0; ok && t0 < n; t0 += MV_MAX_TOKENS)
      ok = mv_strided(QTYPE_BF16, f->guess_router[f->next], E, D, b->xf + (uint64_t)t0 * D, D,
                      n - t0 < MV_MAX_TOKENS ? n - t0 : MV_MAX_TOKENS, b->logits + (uint64_t)t0 * E, E, NULL);
  else
    ok = fwd_mat(f, L1->router, fwd_dev(f, L1->router), E, D, b->xf, D, n, b->logits, E);
  return ok && ops_router(b->logits, (const float *)fwd_dev(f, L1->router_bias), E, gk, g->expert_scale, n,
                          f->r_guess_dev, b->gw, NULL); /* into the host's mapped r_guess */
}

/* Top-4 router ranks queued rank-major on decode (baseline guess and stall-time lookahead alike): capping lookahead at
   top-4 holds ~85-90% precision on 502 GB lossless while slashing wasted NVMe prefetch reads by ~77%. */
#define FWD_GUESS_DECODE_K 4u
#define FWD_LOOK_MIN_BYTES (16ull << 20) /* >= 16 MiB unguessed cold demand (~2.5+ ms Gen4 NVMe stall) */

/* after the routing event (or stall-time GPU lookahead): the guessed experts of the next layer not resident, wanted
   at the next visit (the next layer's), each marked for the score (membrane_guess) */
void fwd_guess_want_from(Forward *f, int l, const int32_t *r_guess, uint32_t k_max)
{
  if (!f->mem || membrane_whole(f->mem) || !small(f, l) || !r_guess)
    return;
  const uint32_t E = (uint32_t)f->g->n_experts, next = (uint32_t)f->next * E;
  const uint32_t stride = guess_k(f, FWD_GUESS_K);
  const uint32_t lim = k_max < stride ? k_max : stride;
  for (uint32_t r = 0; r < lim; r++)
    for (uint32_t t = 0; t < f->n; t++)
    {
      const int32_t e = r_guess[t * stride + r];
      if (e >= 0 && (uint32_t)e < E)
        membrane_guess(f->mem, next + (uint32_t)e); /* wanted at the next layer's visit */
    }
}

void fwd_guess_want(Forward *f, int l) { fwd_guess_want_from(f, l, f->r_guess, FWD_GUESS_DECODE_K); }

/* deterministic stall-time GPU lookahead: allocates ~1.6 MiB of scratch ONLY on streamed models (<100% resident). */
void fwd_lookahead_make(Forward *f, bool streamed)
{
  f->look_on = false;
  if (!f || f->no_guess || !streamed)
    return;
  const Geometry *g = f->g;
  const uint64_t M = FWD_LOOK_MAX_TOK, D = (uint64_t)g->n_embd, hc = (uint64_t)g->hc, F = sizeof(float);
  const GpuWant want[] = {
      {&f->look_mid, M * hc * D * F},
      {&f->look_f_pre, M * hc * F},
      {&f->look_f_post, M * hc * F},
      {&f->look_f_comb, M * hc * hc * F},
      {&f->look_xf, M * D * F},
      {&f->look_ovf, 8},
  };
  if (!gpu_bufs_alloc(&f->bufs, f->ledger, want, sizeof want / sizeof *want) ||
      !fwd_mapped(&f->bufs, &f->r_guess_look, M * FWD_GUESS_K * 4) ||
      hipHostGetDevicePointer((void **)&f->r_guess_look_dev, f->r_guess_look, 0) != hipSuccess ||
      hipEventCreateWithFlags(&f->look_ev, hipEventDisableTiming) != hipSuccess)
  {
    (void)hipGetLastError();
    return;
  }
  f->look_on = true;
}

/* strictly deterministic eligibility check (zero timing dependence): triggers when layer l's unguessed cold demand
   bytes in m->pool >= FWD_LOOK_MIN_BYTES (guaranteed >= 2.5+ ms Gen4 NVMe stall where GPU would otherwise sit idle). */
bool fwd_lookahead_ready(const Forward *f, int l, uint32_t picks, uint64_t cold_bytes)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  if (!f->look_on || !f->mem || membrane_whole(f->mem) || !small(f, l))
    return false;
  /* On APUs f->cpu executes cold NVMe misses (waiting on it would stall behind SSD); on discrete GPUs f->cpu executes
     fast Tier-1 pinned-RAM experts (~0.4 ms DDR5) while Membrane reads Tier-2 cold NVMe misses (~5-15 ms), so waiting
     for Tier-1 RAM rows before lookahead stays 100% deterministic with ~65% expert completeness! */
  if (cold_bytes < FWD_LOOK_MIN_BYTES || f->probe || (f->cpu && !ledger_is_discrete(f->ledger)) || f->recur ||
      f->n_sub != 1)
    return false;
  if (!f->n || f->n > FWD_LOOK_MAX_TOK || f->next != l + 1 || f->next >= f->layer_hi)
    return false;
  if (l == f->dec || g->engram[l + 1])
    return false;
  if (picks >= f->max_tokens * (uint32_t)g->n_used)
    return false;
  return fwd_lane_q8(f, l) && L->exp_gate->type == L->exp_up->type;
}

/* run partial layer l FFN (deterministic m->pool-resident experts only + shared expert) -> read-only layer l+1
   attention + hc_ffn -> real layer l+1 router into f->r_guess_look_dev.
   touches ZERO live layer l state (b->mid/f_pre/f_post/f_comb/sye/ye[0..picks-1]/lane_xq/lane_q/b->sel/b->cand/
   ckv_pool/ik_pool/pend/f->ovf_dev); writes s->ring[l+1] only at rollback-safe slots pos_h[] % slots which real layer
   l+1 unconditionally overwrites. */
bool fwd_lookahead_queue(Forward *f, int l, uint32_t picks, const int32_t *look_order_dev)
{
  const Geometry *g = f->g;
  const int nl = l + 1;
  const LayerWeights *L1 = &f->w->layer[nl];
  Scratch *b = &f->b;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t hc = (uint32_t)g->hc, n = f->n;
  const uint32_t H = (uint32_t)g->n_heads, HD = (uint32_t)g->head_dim, RD = (uint32_t)g->rope_dim;
  const uint32_t QL = (uint32_t)g->q_lora, OG = (uint32_t)g->o_groups, OL = (uint32_t)g->o_lora, oin = H * HD / OG;
  const uint32_t ratio = (uint32_t)g->compress[nl];
  const float *freqs = ratio ? f->freqs_comp : f->freqs_win;
  int32_t *const saved_ovf = f->ovf_dev;
  f->ovf_dev = f->look_ovf;
  bool ok = hipMemsetAsync(b->ye + (uint64_t)picks * D, 0, (uint64_t)D * sizeof(float), NULL) == hipSuccess &&
            ops_gather_sum_add(b->moe, b->ye, look_order_dev, K, n, D, b->sye, NULL) &&
            ops_hc_post_dot(b->moe, b->mid, b->f_post, b->f_comb, hc, D, n, b->h, fwd_f32(f, L1->hc_attn_fn), b->hcp,
                            NULL) &&
            ops_hc_mix_pre_rms(b->hcp, fwd_f32(f, L1->hc_attn_scale), fwd_f32(f, L1->hc_attn_base), hc, D, g->rms_eps,
                               g->hc_eps, g->sinkhorn_iters, n, b->a_pre, b->a_post, b->a_comb, b->h, b->f_pre,
                               fwd_f32(f, L1->attn_norm), b->x, b->x16, f->look_ovf, NULL, NULL, NULL) &&
            fwd_mat2(f, L1->q_a, fwd_dev(f, L1->q_a), QL, b->qa, QL, L1->kv, fwd_dev(f, L1->kv), HD, b->kv, HD, D, b->x,
                     D, n, true) &&
            ops_rms_x16(b->qa, QL, QL, fwd_f32(f, L1->q_a_norm), g->rms_eps, n, b->qa, QL, b->x16, f->look_ovf, NULL) &&
            fwd_mat_ready(f, L1->q_b, fwd_dev(f, L1->q_b), H * HD, QL, b->qa, QL, n, b->q, H * HD, true);
  if (ok)
  {
    OpsKvFinishRun kruns[FWD_LOOK_MAX_TOK];
    AttnStep asteps[FWD_LOOK_MAX_TOK];
    uint32_t nr = 0;
    const bool use_ckv = ratio > 0 && !g->kv_source[nl] && !g->ix_source[nl];
    const int src = use_ckv ? g->kv_from[nl] : -1;
    const uint8_t *ckv = use_ckv ? f->ckv_pool[src] : NULL;
    for (uint32_t i = 0, run; i < n; i += run)
    {
      for (run = 1; i + run < n && f->bs[i + run] == f->bs[i]; run++)
        ;
      Seq *s = f->bs[i];
      kruns[nr] = (OpsKvFinishRun){b->kv + (uint64_t)i * HD, b->pos + i, s->ring[nl],
                                   b->q + (uint64_t)i * H * HD, run};
      const int32_t floor = f->dec >= 0 && nl > f->dec ? s->dec_from : 0;
      asteps[nr] = (AttnStep){.q = b->q + (uint64_t)i * H * HD,
                              .n_tok = run,
                              .pos = b->pos + i,
                              .sink = fwd_f32(f, L1->sinks),
                              .out = b->o + (uint64_t)i * H * HD,
                              .keys = {.k = s->ring[nl],
                                       .v = s->ring[nl],
                                       .rows = ckv,
                                       .k_wide = false,
                                       .rows_wide = false,
                                       .floor = floor,
                                       .sel = ckv ? b->sel + (uint64_t)i * OPS_MAX_SELECT : NULL,
                                       .npick = ckv ? b->n_sel + i : NULL,
                                       .stride = ckv ? OPS_MAX_SELECT : 0,
                                       .block_table = ckv ? s->kv.d_pages : NULL}};
      nr++;
    }
    /* use real L1->router directly (NOT f->guess_router[nl], which has L1->ffn_norm / L0->ffn_norm folded in for
       un-advanced layer l's b->xf!) because f->look_xf is already normalized by L1->ffn_norm! */
    const uint32_t gk = guess_k(f, FWD_GUESS_K);
    ok = ops_kv_finish_runs(kruns, nr, HD, fwd_f32(f, L1->kv_norm), g->rms_eps, RD, freqs, f->slots, H, NULL) &&
         attn_core_run_many(f->latent[use_ckv ? ratio : 0u], asteps, nr, NULL) &&
         mm_x16_attn(b->o, H * HD, n, H * HD, HD, RD, freqs, b->pos, b->x16, f->look_ovf, NULL) &&
         mm_group(fwd_type(f, L1->out_a), f->oa_tab + (size_t)nl * OG, b->oa_cnt, OG, n, OL, oin, b->x16, f->oa_xoff,
                  H * HD, b->oa, f->oa_yoff, OG * OL, NULL) &&
         fwd_mat(f, L1->out_b, fwd_dev(f, L1->out_b), D, OG * OL, b->oa, OG * OL, n, b->y, D) &&
         ops_hc_post_dot(b->y, b->h, b->a_post, b->a_comb, hc, D, n, f->look_mid, fwd_f32(f, L1->hc_ffn_fn), b->hcp,
                         NULL) &&
         ops_hc_mix_pre_rms(b->hcp, fwd_f32(f, L1->hc_ffn_scale), fwd_f32(f, L1->hc_ffn_base), hc, D, g->rms_eps,
                            g->hc_eps, g->sinkhorn_iters, n, f->look_f_pre, f->look_f_post, f->look_f_comb,
                            f->look_mid, b->a_pre, fwd_f32(f, L1->ffn_norm), f->look_xf, NULL, NULL, NULL, NULL,
                            NULL) &&
         fwd_mat(f, L1->router, fwd_dev(f, L1->router), E, D, f->look_xf, D, n, b->logits, E) &&
         ops_router(b->logits, (const float *)fwd_dev(f, L1->router_bias), E, gk, g->expert_scale, n,
                    f->r_guess_look_dev, b->gw, NULL) &&
         hipEventRecord(f->look_ev, NULL) == hipSuccess;
  }
  f->ovf_dev = saved_ovf;
  return ok;
}
