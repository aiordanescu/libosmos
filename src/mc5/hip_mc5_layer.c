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
#include "mc5_impl.h"
#include "osmos/run/gpu.h"

bool mc5_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool mc5_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

bool mc5_mat_ready(Mc5Forward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t n,
                   float *y, bool read, bool ready)
{
  const void *w = mc5_dev(f, t);
  if (read && mm_known(t->type) && mm_fits(t->type, rows, cols))
    return mm_tokens(t->type, w, rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16, f->overflow, ready, f->st);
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
  if (!(read && mm_known(t->type) && mm_fits(t->type, rows, cols)))
    return mc5_mat(f, t, rows, cols, x, n, y, read);
  const bool ok = mm_tokens(t->type, mc5_dev(f, t), rows, y, rows, NULL, 0, NULL, 0, cols, x, cols, n, f->x16,
                            f->overflow, *ready, f->st);
  *ready = ok && n <= MM_MAX_TOKENS;
  return ok;
}

bool mc5_mat_pair(Mc5Forward *f, const GgufTensor *t0, uint32_t rows0, float *y0, const GgufTensor *t1, uint32_t rows1,
                  float *y1, const float *x, uint32_t cols, uint32_t n, bool read, bool *ready)
{
  const bool both = t1 && read && t1->type == t0->type && mm_known(t0->type) && mm_fits(t0->type, rows0, cols) &&
                    mm_fits(t1->type, rows1, cols);
  if (!both)
    return mat_on(f, t0, rows0, y0, x, cols, n, read, ready) &&
           (!t1 || mat_on(f, t1, rows1, y1, x, cols, n, read, ready));
  const bool ok = mm_tokens(t0->type, mc5_dev(f, t0), rows0, y0, rows0, mc5_dev(f, t1), rows1, y1, rows1, cols, x, cols,
                            n, f->x16, f->overflow, *ready, f->st);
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
    uint64_t bytes = 0;
    int count = 0;
    for (int b = a; b < k; b++)
      if (m[b] && !done[b] && m[b]->type == type)
        bytes += m[b]->bytes, count++;
    const void *w = mc5_dev(f, m[a]);
    if (count > 1)
    {
      if (!mc5_alloc(&f->bufs, &f->joints[f->n_joints], bytes))
        return false;
      uint8_t *buf = f->joints[f->n_joints++];
      uint64_t at = 0;
      for (int b = a; b < k; b++)
        if (m[b] && !done[b] && m[b]->type == type)
        {
          const size_t i = (size_t)(m[b] - g->tensors);
          if (hipMemcpy(buf + at, f->dev[i], m[b]->bytes, hipMemcpyDeviceToDevice) != hipSuccess)
            return false;
          ledger_free(f->ledger, f->dev[i]);
          f->dev[i] = buf + at, f->in_joint[i] = true, at += m[b]->bytes;
        }
      w = buf;
    }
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
  float *const dsts[4] = {f->q, f->gate, f->k, f->v};
  bool ready = read && n <= MM_MAX_TOKENS;
  bool ok = mc5_seen(f, "attn_x", l, f->xn, (uint64_t)n * D, false) &&
            (read ? mc5_mat_pair(f, L->q, q, f->q, L->gate, q, f->gate, f->xn, D, n, read, &ready) &&
                        mc5_mat_pair(f, L->k, kv, f->k, L->v, kv, f->v, f->xn, D, n, read, &ready)
                  : mc5_joint(f, &f->j_attn[l], D, f->xn, n, dsts)) &&
            mc5_part(f, 0, &t);
  const bool att_x16 = read && n <= MM_MAX_TOKENS && !(n % MM_TILE);
  Q4xQkRun qr[MC5_MAX_RUNS];
  Q4xKvPutRun pr[MC5_MAX_RUNS];
  AttnStep st[MC5_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
  {
    const uint64_t o = run[r].off;
    Mc5Seq *s = run[r].s;
    qr[r] = (Q4xQkRun){f->q + o * q, f->k + o * kv, f->qr + o * q, NULL, f->kr + o * kv, run[r].len, s->pos};
    pr[r] = (Q4xKvPutRun){.k = f->kr + o * kv, .v = f->v + o * kv, .kc = f->kc[l], .vc = f->vc[l],
                          .n_tok = run[r].len, .pos0 = s->pos, .block_table = s->kv.d_pages,
                          .page_size = KV_PAGE_TOKENS};
    st[r] = (AttnStep){.q = f->qr + o * q, .n_tok = run[r].len, .pos0 = (uint32_t)s->pos,
                       .keys = {.k = f->kc[l], .v = f->vc[l], .n_keys = f->max_ctx, .block_table = s->kv.d_pages},
                       .gate = f->gate + o * q, .out = f->att + o * q, .read = read,
                       .x16 = att_x16 ? f->x16 : NULL, .overflow = att_x16 ? f->overflow : NULL,
                       .x16_row0 = att_x16 ? (uint32_t)o : 0u};
  }
  return ok && q4x_qk_runs(qr, runs, H, KV, hd, &f->rope, NULL, NULL, 0.0f, f->st) &&
         q4x_kv_put_runs(pr, runs, kv, f->st) && mc5_part(f, 1, &t) &&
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
  float *const dsts[2] = {f->ga, f->up};
  bool ready = read && n <= MM_MAX_TOKENS;
  const bool sw_x16 = read && n <= MM_MAX_TOKENS && mm_known(L->ffn_down->type) && mm_fits(L->ffn_down->type, D, ff);
  return mc5_seen(f, "ffn_x", l, f->xn, (uint64_t)n * D, false) &&
         (read ? mc5_mat_pair(f, L->ffn_gate, ff, f->ga, L->ffn_up, ff, f->up, f->xn, D, n, read, &ready)
               : mc5_joint(f, &f->j_ffn[l], D, f->xn, n, dsts)) &&
         (sw_x16 ? ops_swiglu_x16(f->ga, f->up, ff, INFINITY, NULL, n, f->probe ? f->act : NULL, f->x16, f->overflow,
                                  f->st)
                 : ops_swiglu(f->ga, f->up, ff, INFINITY, NULL, n, f->act, f->st)) &&
         mc5_seen(f, "ffn_down_x", l, f->act, (uint64_t)n * ff, false) &&
         mc5_mat_ready(f, L->ffn_down, D, ff, f->act, n, f->y, read, sw_x16) && mc5_part(f, 10, &t);
}

/* y into the residual, then h normed (w) into xn (and x16 on reads) - none past the last layer */
static bool residual(Mc5Forward *f, uint32_t n, const GgufTensor *w, bool read)
{
  const Mc5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd;
  double t = f->pf.on > 1 ? mc5_now() : 0;
  const bool ok = read && w && n <= MM_MAX_TOKENS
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
  return attention(f, run, runs, n, l, read) && residual(f, n, L->ffn_norm, read) &&
         (l < g->n_dense ? dense(f, n, l, read) : mc5_moe(f, n, l, read)) && residual(f, n, next, read);
}
