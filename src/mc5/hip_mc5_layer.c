/* a MiniCPM5 layer's blocks (transformers' MiniCPM5MoeDecoderLayer): gated attention - q and its gate from their
   matrices, the whole head roped (no q/k norm), the paged Q8_0 cache, sigmoid(gate) a value times the output - then the
   MLP (the dense SwiGLU, or the MoE: mc5_moe), each added into the residual, the next norm after. every op a token's
   own sums: its bits whatever the step */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/upload.h"
#include "mc5_impl.h"
#include "osmos/run/gpu.h"

bool mc5_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool mc5_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

static bool mm_takes(const GgufTensor *t, uint32_t rows, uint32_t cols)
{
  return t && mm_known(t->type) && mm_fits(t->type, rows, cols);
}

bool mc5_attn_x16(const Mc5Forward *f, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim);
  const uint32_t kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  return mm_takes(L->q, q, D) || mm_takes(L->gate, q, D) || mm_takes(L->k, kv, D) || mm_takes(L->v, kv, D);
}

bool mc5_ffn_x16(const Mc5Forward *f, int l)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd;
  if (l < g->n_dense)
  {
    const uint32_t ff = (uint32_t)g->n_ff;
    return mm_takes(L->ffn_gate, ff, D) || mm_takes(L->ffn_up, ff, D);
  }
  const uint32_t sh = (uint32_t)(g->ff_exp * g->n_shexp);
  return mm_takes(L->sh_gate, sh, D) || mm_takes(L->sh_up, sh, D);
}

bool mc5_mat_ready(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   float *y, bool read, bool ready)
{
  (void)read;
  const void *w = mc5_dev(f, t);
  if (mm_known(t->type) && mm_fits(t->type, rows, cols))
    return ready ? mm_tokens_x16(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st)
                 : mm_tokens(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, false,
                             f->st);
  return mv_strided(t->type, w, rows, cols, x, cols, n, y, rows, f->st);
}

bool mc5_mat(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n, float *y,
             bool read)
{
  return mc5_mat_ready(f, t, rows, cols, x, n, y, read, false);
}

static bool mat_on(Mc5Forward *f, const GgufTensor *t, uint32_t rows, float *y, const float *x, uint32_t cols,
                   uint32_t n, bool read, bool *ready)
{
  if (!(mm_known(t->type) && mm_fits(t->type, rows, cols)))
    return mc5_mat(f, t, rows, cols, x, n, y, read);
  if (*ready)
    return mm_tokens_x16(t->type, mc5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
  if (n > MM_MAX_TOKENS && n <= f->x16_rows)
  {
    const bool ok = mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st) &&
                    mm_tokens_x16(t->type, mc5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
    *ready = ok;
    return ok;
  }
  const bool ok = mm_tokens(t->type, mc5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16,
                            f->overflow, false, f->st);
  *ready = ok && n <= MM_MAX_TOKENS;
  return ok;
}

bool mc5_mat_pair(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const bool both = t1 && t1->type == t0->type && mm_known(t0->type) && mm_fits(t0->type, rows0, cols) &&
                    mm_fits(t1->type, rows1, cols);
  if (!both)
    return mat_on(f, t0, rows0, y0, x, cols, n, read, ready) &&
           (!t1 || mat_on(f, t1, rows1, y1, x, cols, n, read, ready));
  if (*ready)
    return mm_tokens_x16(t0->type, mc5_dev(f, t0), rows0, y0, rows0, mc5_dev(f, t1), rows1, y1, rows1, cols, f->x16, n,
                         f->st);
  if (n > MM_MAX_TOKENS && n <= f->x16_rows)
  {
    const bool ok = mm_x16_whole(x, cols, n, cols, f->x16, f->overflow, f->st) &&
                    mm_tokens_x16(t0->type, mc5_dev(f, t0), rows0, y0, rows0, mc5_dev(f, t1), rows1, y1, rows1, cols,
                                  f->x16, n, f->st);
    *ready = ok;
    return ok;
  }
  const bool ok = mm_tokens(t0->type, mc5_dev(f, t0), rows0, y0, rows0, mc5_dev(f, t1), rows1, y1, rows1, cols, x, cols,
                            n, f->x16, f->overflow, false, f->st);
  *ready = ok && n <= MM_MAX_TOKENS;
  return ok;
}

bool mc5_seen(Mc5Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain((void *)f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

/* a joint of members (NULL ones skipped; their rows, their inputs alike): grouped by type in the members' order, a
   type's two or more concatenated into one buffer (the tensors' device pointers then into it) */
static bool joint_make(Mc5Forward *f, const GgufTensor *const *m, const uint32_t *rows, int k, Mc5Joint *j)
{
  const Gguf *g = f->w->model;
  memset(j, 0, sizeof *j);
  bool done[MC5_JOINT_MAX] = {false};
  for (int a = 0; a < k; a++)
  {
    if (!m[a] || done[a])
      continue;
    const uint32_t type = m[a]->type;
    const GgufTensor *grp[MC5_JOINT_MAX];
    int count = 0;
    for (int b = a; b < k; b++)
      if (m[b] && !done[b] && m[b]->type == type)
        grp[count++] = m[b];
    const void *w = mc5_dev(f, m[a]);
    if (count > 1 && !(w = gpu_joint_concat(&f->bufs, f->ledger, g, f->dev, f->in_joint, grp, count,
                                            &f->joints[f->n_joints++])))
      return false;
    typeof(j->run[0]) *r = &j->run[j->n_runs++];
    r->type = type, r->w = w;
    for (int b = a; b < k; b++)
      if (m[b] && !done[b] && m[b]->type == type)
        r->mem[r->n_mem] = (uint8_t)b, r->rows[r->n_mem++] = rows[b], done[b] = true;
  }
  return true;
}

bool mc5_joints_make(Mc5Forward *f)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t q = (uint32_t)(g->n_heads * g->head_dim), kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  const uint32_t sh = (uint32_t)(g->ff_exp * g->n_shexp), ff = (uint32_t)g->n_ff;
  if (!(f->joints = calloc(2 * (size_t)g->n_layers * MC5_JOINT_MAX, sizeof *f->joints)) ||
      !(f->in_joint = calloc(f->w->model->n_tensors, sizeof *f->in_joint)))
    return false;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Mc5Layer *L = &f->w->layer[l];
    const bool dense = l < g->n_dense;
    const GgufTensor *a[4] = {L->q, L->gate, L->k, L->v}, *m[2] = {dense ? L->ffn_gate : L->sh_gate,
                                                                   dense ? L->ffn_up : L->sh_up};
    const uint32_t ar[4] = {q, q, kv, kv}, mr[2] = {dense ? ff : sh, dense ? ff : sh};
    if (!joint_make(f, a, ar, 4, &f->j_attn[l]) || !joint_make(f, m, mr, 2, &f->j_ffn[l]))
      return false;
  }
  return true;
}

bool mc5_joint_on(const Mc5Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts, void *st)
{
  bool ok = true;
  for (uint32_t r = 0; ok && r < j->n_runs; r++)
  {
    MvOut out[MC5_JOINT_MAX];
    for (uint32_t k = 0; k < j->run[r].n_mem; k++)
      out[k] = (MvOut){dsts[j->run[r].mem[k]], j->run[r].rows[k], j->run[r].rows[k]};
    ok = j->run[r].n_mem == 1 ? mv_strided(j->run[r].type, j->run[r].w, out[0].rows, cols, x, cols, n, out[0].y,
                                           out[0].rows, st)
                              : mv_joint(j->run[r].type, j->run[r].w, cols, x, cols, n, out, j->run[r].n_mem, st);
  }
  return ok;
}

bool mc5_joint(Mc5Forward *f, const Mc5Joint *j, uint32_t cols, const float *x, uint32_t n, float *const *dsts)
{
  return mc5_joint_on(j, cols, x, n, dsts, f->st);
}

/* every run's q and k roped (no norms) and its K and V rows into its pages, then the attention over each run's
   positions, the gate a value, into att; the output projection into y */
static bool attention(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = H * hd, kv = KV * hd;
  double t = f->pf.on > 1 ? mc5_now() : 0;
  bool ready = n <= f->x16_rows && mc5_attn_x16(f, l);
  const bool batch4 = ready && n <= MM_BATCH_TOKENS && L->gate->type == L->q->type && L->k->type == L->q->type &&
                      L->v->type == L->q->type && mm_takes(L->q, q, D) && mm_takes(L->gate, q, D) &&
                      mm_takes(L->k, kv, D) && mm_takes(L->v, kv, D);
  MmPart ap[4] = {{mc5_dev(f, L->q), q, f->x16, f->q, q},
                  {mc5_dev(f, L->gate), q, f->x16, f->gate, q},
                  {mc5_dev(f, L->k), kv, f->x16, f->k, kv},
                  {mc5_dev(f, L->v), kv, f->x16, f->v, kv}};
  bool ok = mc5_seen(f, "attn_x", l, f->xn, (uint64_t)n * D, false) &&
            (batch4 ? mm_batch(L->q->type, D, ap, 4, n, f->st)
                    : (mc5_mat_pair(f, L->q, q, f->q, L->gate, q, f->gate, f->xn, D, n, read, &ready) &&
                       mc5_mat_pair(f, L->k, kv, f->k, L->v, kv, f->v, f->xn, D, n, read, &ready))) &&
            mc5_part(f, 0, &t);
  const bool att_x16 = ((!read && n <= 32) || (read && !(n % MM_TILE))) && n <= f->x16_rows && mm_takes(L->out, D, q);
  Q4xQkKvRun qkr[MC5_MAX_RUNS];
  AttnStep st[MC5_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    Mc5Seq *s = run[r].s;
    qkr[r] = (Q4xQkKvRun){.qfull = f->q + o * q, .k = f->k + o * kv, .v = f->v + o * kv,
                          .q = f->qr + o * q, .gate = NULL, .k_out = NULL, .kc = f->kc[l], .vc = f->vc[l],
                          .n_tok = run[r].len, .pos0 = s->pos, .block_table = s->kv.d_pages,
                          .page_size = KV_PAGE_TOKENS};
    st[r] = (AttnStep){.q = f->qr + o * q, .n_tok = run[r].len, .pos0 = (uint32_t)s->pos,
                       .keys = {.k = f->kc[l], .v = f->vc[l], .n_keys = f->max_ctx, .block_table = s->kv.d_pages},
                       .gate = f->gate + o * q, .out = f->att + o * q, .read = read,
                       .x16 = att_x16 ? f->x16 : NULL, .overflow = att_x16 ? f->overflow : NULL,
                       .x16_row0 = att_x16 ? (uint32_t)o : 0u};
  }
  return ok && q4x_qk_kv_put_runs(qkr, runs, H, KV, hd, &f->rope, NULL, NULL, 0.0f, f->st) && mc5_part(f, 1, &t) &&
         attn_core_run_many(f->attn, st, runs, f->st) && mc5_part(f, 2, &t) &&
         mc5_seen(f, "attn_out_x", l, f->att, (uint64_t)n * q, false) &&
         mc5_mat_ready(f, L->out, D, q, f->att, n, f->y, read, att_x16) && mc5_part(f, 3, &t);
}

/* the dense layer's SwiGLU on xn into y */
static bool dense(Mc5Forward *f, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  double t = f->pf.on > 1 ? mc5_now() : 0;
  bool ready = n <= f->x16_rows && mc5_ffn_x16(f, l);
  const bool sw_x16 = n <= f->x16_rows && mm_known(L->ffn_down->type) && mm_fits(L->ffn_down->type, D, ff);
  return mc5_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         mc5_mat_pair(f, L->ffn_gate, ff, f->ga, L->ffn_up, ff, f->up, f->xn, D, n, read, &ready) &&
         (sw_x16 ? ops_swiglu_x16(f->ga, f->up, ff, INFINITY, NULL, n, f->probe ? f->act : NULL, f->x16, f->overflow,
                                  f->st)
                 : ops_swiglu(f->ga, f->up, ff, INFINITY, NULL, n, f->act, f->st)) &&
         mc5_seen(f, "ffn_down_x", l, f->act, (uint64_t)n * ff, false) &&
         mc5_mat_ready(f, L->ffn_down, D, ff, f->act, n, f->y, read, sw_x16) && mc5_part(f, 10, &t);
}

/* y into the residual, then h normed (w) into xn (x16 when the next block uses mm; xq/xqd on MoE decodes when the
   routed experts use q8) - none past the last layer */
static bool residual(Mc5Forward *f, uint32_t n, const GgufTensor *w, bool read, bool make_x16, bool make_q8)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd;
  double t = f->pf.on > 1 ? mc5_now() : 0;
  const bool ok = !read && w && make_q8
                      ? ops_rms_add_rms_q8(f->h, f->y, NULL, mc5_fv(f, w), g->rms_eps, D, n, f->xn, f->xq, f->xqd,
                                           f->st)
                      : w && make_x16 && n <= f->x16_rows
                          ? ops_rms_add_rms_x16(f->h, f->y, NULL, mc5_fv(f, w), g->rms_eps, D, n, f->xn, f->x16,
                                                f->overflow, f->st)
                          : ops_rms_add_rms(f->h, f->y, NULL, w ? mc5_fv(f, w) : NULL, g->rms_eps, D, n, f->xn, f->st);
  return ok && mc5_part(f, 4, &t);
}

bool mc5_layer(Mc5Forward *f, const Mc5Run *run, uint32_t runs, uint32_t n, int l, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const Mc5Layer *L = &f->w->layer[l];
  const GgufTensor *next = l + 1 < g->n_layers ? f->w->layer[l + 1].attn_norm : NULL;
  const bool moe_q8 = l >= g->n_dense && mc5_moe_q8(f, l);
  return attention(f, run, runs, n, l, read) && residual(f, n, L->ffn_norm, read, mc5_ffn_x16(f, l), moe_q8) &&
         (l < g->n_dense ? dense(f, n, l, read) : mc5_moe(f, n, l, read)) &&
         residual(f, n, next, read, next != NULL && mc5_attn_x16(f, l + 1), false);
}
