/* Mistral 5: a decode's merged launches (DESIGN.md, "the decode step's launches"). a MoE block's experts ride with its
   mixer: router and lat_down beside the mixer's inputs, the routing beside its recurrence, the experts' up beside its
   output, their down beside the wide residual, their gather beside the shared expert's up. every condition is asked
   before the block's first launch: its experts ride whole or run after the mixer, the same bits either way */
#include "m5_impl.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"

/* measured on unified memory only: a discrete GPU (CPU offload, several GPUs) and CUDA run every launch apart */
bool m5_merges(const M5Forward *f)
{
#ifdef __HIP_PLATFORM_AMD__
  return !f->is_discrete;
#else
  return (void)f, false;
#endif
}

bool m5_few_make(M5Forward *f)
{
  const M5Geometry *g = &f->w->geo;
  M5FewBufs *b = &f->few;
  if (!m5_merges(f) || !f->n_moe_slots || !f->whole || !f->q8 || f->int4 || f->cpu_frac > 0.0f)
    return true;
  const uint64_t n = MV_MAX_TOKENS, nk = n * (uint64_t)g->n_used, L = (uint64_t)g->latent_dim, ffe = (uint64_t)g->ff_exp;
  const GpuArenaSlice s[] = {
      {(void **)&b->logit, n * (uint64_t)g->n_experts * M5_F},
      {(void **)&b->rin, n * L * M5_F},
      {(void **)&b->wsel, nk * M5_F},
      {(void **)&b->xq, n * L},
      {(void **)&b->xqd, n * (L / 32u) * M5_F},
      {(void **)&b->hq, (nk + MV_MAX_TOKENS) * ffe},
      {(void **)&b->hqd, (nk + MV_MAX_TOKENS) * (ffe / 32u) * M5_F},
      {(void **)&b->eg_y, nk * L * M5_F},
      {(void **)&b->gidx, nk * 4u},
      {(void **)&b->sidx, nk * 4u},
      {(void **)&b->cnt, nk * 4u},
      {(void **)&b->xrow, nk * 4u},
      {(void **)&b->wptr, 3u * nk * sizeof(void *)},
  };
  if (!m5_alloc(&f->bufs, &b->base, gpu_arena_align(gpu_arena_bytes(0, s, sizeof s / sizeof *s))))
    return false;
  gpu_arena_carve(b->base, 0, s, sizeof s / sizeof *s);
  return true;
}

/* the routed experts' up (down: from the up's rows, ungathered) as their kernels take them */
static M5Experts experts(const M5Forward *f, const M5MoeTensors *mt, uint32_t n, bool down)
{
  const M5Geometry *g = &f->w->geo;
  const M5FewBufs *b = &f->few;
  const uint32_t nk = n * (uint32_t)g->n_used, lat = (uint32_t)g->latent_dim, ffe = (uint32_t)g->ff_exp;
  const uint32_t chunk = q8_decode_chunk(n);
  const void *const *w = (const void *const *)b->wptr;
  return (M5Experts){.type = down ? mt->exp_down->type : mt->exp_up->type, .w = down ? w + nk : w, .cnt = b->cnt,
                     .xrow = b->xrow, .xin = down ? NULL : b->gidx, .n = nk, .max_cnt = chunk,
                     .max_entries = route_tok_max_entries(nk, (uint32_t)g->n_experts, chunk), .rows = down ? lat : ffe,
                     .cols = down ? ffe : lat, .q = down ? b->hq : b->xq, .d = down ? b->hqd : b->xqd};
}

static M5Gather gather(const M5Forward *f, int l)
{
  const M5Geometry *g = &f->w->geo;
  return (M5Gather){f->few.eg_y, f->few.sidx, (uint32_t)g->n_used, (uint32_t)g->latent_dim, f->lf[l].lat_norm,
                    g->rms_eps, f->rnorm};
}

static M5Wide wide(const M5Forward *f, int l, const float *mix_out)
{
  const M5Geometry *g = &f->w->geo;
  const M5LayerF32 *F = &f->lf[l];
  return (M5Wide){f->R, mix_out, NULL, F->attn_res_write, F->attn_res_ret, g->max_forget, F->ffn_res_read, F->ffn_norm,
                  g->rms_eps, (uint32_t)g->n_streams, (uint32_t)g->n_embd, f->xn};
}

/* the shared expert's down and lat_up: out[0], out[1] their outputs' storage */
static void last_two(const M5Forward *f, const M5MoeTensors *mt, MvOut out[2], MvSlab s[2])
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, sh = (uint32_t)(g->ff_exp * g->n_shared), lat = (uint32_t)g->latent_dim;
  out[0] = (MvOut){f->sh_o, D, D}, out[1] = (MvOut){f->out_moe, D, D};
  s[0] = (MvSlab){m5_type(f, mt->sh_down), sh, m5_dev(f, mt->sh_down), f->sh_a, sh, 1u, &out[0]};
  s[1] = (MvSlab){m5_type(f, mt->lat_up), lat, m5_dev(f, mt->lat_up), f->rnorm, lat, 1u, &out[1]};
}

/* whether block l's mixer reads joined matrices: only then do its inputs go through m5_inputs, which launches the ride's
   (a tiled Q5_K, --q5k-dense, stays apart) */
static bool joined(const M5Forward *f, int l)
{
  const M5Geometry *g = &f->w->geo;
  if (!g->is_gdp[l])
    return f->j_dsa[g->dsa_idx[l]] != NULL;
  const int gi = g->gdp_idx[l];
  return f->j_gdp[gi] || (f->j_gdp_qo[gi] && f->j_gdp_db[gi]);
}

/* whether block l's experts ride with its mixer, and what the mixer takes along */
bool m5_ride_make(M5Forward *f, int l, uint32_t n, bool read, M5Ride *r)
{
  const M5Geometry *g = &f->w->geo;
  const M5Layer *L = &f->w->layer[l];
  const M5MoeTensors *mt = &L->moe;
  if (read || !f->few.base || !n || n > MV_MAX_TOKENS || f->cpu || f->probe || f->tap || f->ad.dev_rows ||
      g->ffn_kind[l] != M5_FFN_MOE || !f->j_moe[g->moe_idx[l]] || !joined(f, l))
    return false;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent_dim, slot = (uint32_t)g->moe_idx[l] - f->moe_slot_base;
  const M5FewBufs *b = &f->few;
  r->in_to[0] = (MvOut){b->logit, E, E}, r->in_to[1] = (MvOut){b->rin, lat, lat};
  r->in = (MvSlab){m5_type(f, mt->router), D, f->j_moe[g->moe_idx[l]], f->x_sc, D, 2u, r->in_to};
  r->route = (M5RouteFew){
      .logits = b->logit, .bias = f->lf[l].router_bias, .n_tok = n, .k = K, .n_exp = E, .scale = g->routed_scale,
      .score = g->router_logit_bias ? OPS_SCORE_SIGMOID_LOGIT_BIAS : OPS_SCORE_SIGMOID,
      .tab = f->exp_tab + (uint64_t)slot * 3u * E, .gidx = b->gidx, .sidx = b->sidx, .wsel = b->wsel, .cnt = b->cnt,
      .xrow = b->xrow, .wptr = (const void **)b->wptr, .fault = f->fault,
      .picks = f->picks_d && slot < f->n_moe_slots ? f->picks_d + (uint64_t)slot * E : NULL, .x = b->rin,
      .x_cols = lat, .xq = b->xq, .xqd = b->xqd};
  const uint32_t cols = g->is_gdp[l] ? (uint32_t)(g->gdp_v_heads * g->gdp_v_dim) : (uint32_t)(g->n_heads * g->head_dim);
  const GgufTensor *out = g->is_gdp[l] ? L->gdp_out : L->dsa.out;
  float *mix_out = g->is_gdp[l] ? f->gdp_out : f->dsa_out;
  r->out_to[0] = (MvOut){mix_out, D, D};
  r->out = (MvSlab){m5_type(f, out), cols, m5_dev(f, out), g->is_gdp[l] ? f->gdp_og : f->dsa_ao, cols, 1u, r->out_to};
  const M5Experts up = experts(f, mt, n, false), down = experts(f, mt, n, true);
  const M5Wide w = wide(f, l, mix_out);
  const M5Gather ga = gather(f, l);
  MvOut to[2];
  MvSlab two[2];
  last_two(f, mt, to, two);
  return mv_joint_ok(r->out.type) && m5_route_few_ok(&r->route) && q8_group_crelu2_q8_ok(up.type, up.rows, up.cols) &&
         m5_experts_down_wide_ok(&down, &w, n) && m5_crelu2_gather_ok(m5_type(f, mt->sh_up), D, &ga, n) && mv_slabs_ok(two, 2u, n);
}

static bool apart(const MvSlab *s, uint32_t n, void *stream)
{
  return mv_joint(s->type, s->w, s->cols, s->x, s->xs, n, s->out, s->n_out, stream);
}

/* a mixer's input projections a and b (b->w NULL: none) and the riding router's, in one launch where mv_slabs has it */
bool m5_inputs(M5Forward *f, const MvSlab *a, const MvSlab *b, uint32_t n)
{
  MvSlab s[MV_SLABS_MAX] = {*a};
  uint32_t k = 1;
  if (b->w)
    s[k++] = *b;
  if (f->ride)
    s[k++] = f->ride->in;
  if (m5_merges(f) && mv_slabs_ok(s, k, n))
    return mv_slabs(s, k, n, f->st);
  for (uint32_t i = 0; i < k; i++)
    if (!apart(&s[i], n, f->st))
      return false;
  return true;
}

/* the riding routing in a launch of its own, for a mixer with none to share (nothing riding: true) */
bool m5_ride_route(M5Forward *f, uint32_t n)
{
  if (!f->ride)
    return true;
  const M5RouteFew *r = &f->ride->route;
  return route_tok_scored_q8(r->logits, r->bias, n, r->k, r->n_exp, r->scale, r->score, n, r->tab, NULL, NULL, r->gidx,
                             r->sidx, r->wsel, r->cnt, r->xrow, r->wptr, r->fault, r->picks, r->x, r->x_cols, r->xq,
                             r->xqd, f->st);
}

/* the experts' up and the mixer's output, in one launch at the sizes where that is the faster */
static bool up_and_out(M5Forward *f, const M5Experts *e, const MvSlab *out, uint32_t n)
{
  const float clamp = f->w->geo.clamp_scale;
  const M5FewBufs *b = &f->few;
  if (m5_experts_up_slab_ok(e, out, n))
    return m5_experts_up_slab(e, clamp, b->wsel, b->hq, b->hqd, out, n, f->st);
  return q8_group_crelu2_q8(e->type, e->w, NULL, e->cnt, e->xrow, e->xin, e->n, e->max_cnt, e->max_entries, true,
                            e->rows, e->cols, e->q, e->d, clamp, b->wsel, b->hq, b->hqd, f->st) &&
         apart(out, n, f->st);
}

/* a riding block's from its mixer's last scratch on: the mixer's output to mix_out, R, and out_moe, sh_o for the next
   block's write. each launch reads what the ones before it wrote, never its neighbours in the grid */
bool m5_ride_moe(M5Forward *f, int l, uint32_t n, const float *mix_out)
{
  const M5Geometry *g = &f->w->geo;
  const M5MoeTensors *mt = &f->w->layer[l].moe;
  const uint32_t D = (uint32_t)g->n_embd, sh = (uint32_t)(g->ff_exp * g->n_shared);
  const M5Experts up = experts(f, mt, n, false), down = experts(f, mt, n, true);
  const M5Wide w = wide(f, l, mix_out);
  const M5Gather ga = gather(f, l);
  MvOut to[2];
  MvSlab two[2];
  last_two(f, mt, to, two);
  return up_and_out(f, &up, &f->ride->out, n) &&
         (f->down_planes
              ? m5_down_mv(&down, f->few.eg_y, (uint32_t)g->latent_dim, &w, n, f->st)
              : m5_experts_down_wide(&down, f->few.eg_y, (uint32_t)g->latent_dim, &w, n, f->st)) &&
         m5_crelu2_gather(m5_type(f, mt->sh_up), m5_dev(f, mt->sh_up), sh, D, f->xn, D, n, g->clamp_scale, f->sh_a, sh,
                          &ga, f->st) &&
         mv_slabs(two, 2u, n, f->st);
}
