/* Hy4's forward, its weights made resident (hy4_impl.h): dense tensors, routed experts, joints, rope tables, Engram */
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "hy4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/model/expert_units.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

#define READ_PIECE (64ull << 20)

bool hy4_alloc(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_one(b, b->ledger, p, bytes); }
bool hy4_pinned(GpuBufs *b, void *p, uint64_t bytes) { return gpu_bufs_host(b, b->ledger, p, bytes); }

void hy4_forward_tap(Hy4Forward *f, hy4_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

void hy4_forward_probe(Hy4Forward *f, OsmosProbe fn, void *arg)
{
  if (f)
    f->probe = fn, f->probe_arg = arg;
}

bool hy4_seen(Hy4Forward *f, const char *step, int layer, void *dev, uint64_t n, bool ints)
{
  if (!f->probe)
    return true;
  if (!gpu_stream_drain((void *)f->st))
    return false;
  f->probe(step, layer, -1, dev, n, ints, f->probe_arg);
  return true;
}

static bool resident(const Hy4Weights *w, const GgufTensor *t)
{
  if (t == w->engram_table)
    return false;
  return !hy4_is_nextn_tensor(t->name, w->geo.n_layers, w->geo.n_nextn);
}

static bool routed_expert(const Hy4Weights *w, const GgufTensor *t)
{
  for (int l = w->geo.n_dense; l < w->geo.n_layers; l++)
    if (t == w->layer[l].exp_gate || t == w->layer[l].exp_up || t == w->layer[l].exp_down)
      return true;
  return false;
}

static bool not_resident(const GgufTensor *t, void *arg)
{
  const Hy4Forward *f = (const Hy4Forward *)arg;
  const Hy4Weights *w = f->w;
  return !resident(w, t) || routed_expert(w, t) || (f->skip_output && t == w->output);
}

/* Routed experts behind the membrane; budget == 0 requests the minimum (one layer's experts) per forward.h */
bool hy4_experts(Hy4Forward *f, uint64_t budget, char *err)
{
  const Hy4Weights *w = f->w;
  const uint32_t E = (uint32_t)w->geo.n_experts, K = (uint32_t)w->geo.n_used, D0 = (uint32_t)w->geo.n_dense,
                 ML = (uint32_t)w->geo.n_layers - D0;
  if (!ML)
    return f->whole = true, true;
  ExpertTensors t[HY4_MAX_LAYERS];
  for (uint32_t l = 0; l < ML; l++)
  {
    const Hy4Layer *L = &w->layer[D0 + l];
    t[l] = (ExpertTensors){L->exp_gate, L->exp_up, L->exp_down, false, false};
  }
  if (f->int4 && !f->int4_dense)
  {
    if (!experts_try_w4a4_tensors(w->model, t, ML, E, K, 0, budget, f->fixed_bytes, 0, f->ledger, &f->bufs, f->st,
                                  &f->ex.w4, &f->exp_tab, NULL, &f->w4a4_experts, err))
      return false;
    if (f->w4a4_experts)
    {
      f->whole = true;
      f->pinned_bytes = 0;
      return true;
    }
  }
  const ExpertsSetup s = {w->model, t, ML, E, budget, f->fixed_bytes, HY4_EXPERT_READERS, f->ledger, &f->bufs,
                          &f->xfds, &f->ex, &f->pinned_bytes, &f->whole, &f->exp_tab, &f->h_tab, &f->h_ex, NULL, false,
                          0};
  return experts_setup_tensors(&s, err);
}

static void mark_w4(const Gguf *m, bool *want, const GgufTensor *t)
{
  if (t && t >= m->tensors && t < m->tensors + m->n_tensors)
    want[t - m->tensors] = true;
}

static bool repack_dense_w4a4(Hy4Forward *f, char *err)
{
  if (!f->int4)
    return true;
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  const Gguf *m = w->model;
  bool *want = calloc(m->n_tensors ? m->n_tensors : 1, sizeof *want);
  f->w4_m = calloc(m->n_tensors ? m->n_tensors : 1, 1);
  if (!want || !f->w4_m)
    return free(want), osmos_fail(err, "out of memory (W4A4 dense mask)");
  for (int l = 0; l < g->n_layers; l++)
  {
    const Hy4Layer *L = &w->layer[l];
    /* Keep state-boundary projections (MLA KV writer kv_a, post-attention out, and sparse indexer ix_k/ix_q_b)
       in source precision; run q_a/q_b/gate and dense/MoE FFN in W4A4 */
    mark_w4(m, want, L->q_a), mark_w4(m, want, L->gate), mark_w4(m, want, L->q_b);
    if (l < g->n_dense)
      mark_w4(m, want, L->ffn_gate), mark_w4(m, want, L->ffn_up), mark_w4(m, want, L->ffn_down);
    else
    {
      mark_w4(m, want, L->routed_down), mark_w4(m, want, L->routed_up);
      mark_w4(m, want, L->sh_gate), mark_w4(m, want, L->sh_up), mark_w4(m, want, L->sh_down);
    }
  }
  bool ok = true;
  for (size_t i = 0; ok && i < m->n_tensors; i++)
  {
    const GgufTensor *t = &m->tensors[i];
    if (!want[i] || !f->dev[i] || t->n_dims != 2 || !w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
      continue;
    void *src = f->dev[i], *dst = NULL;
    const uint64_t packed = w4a4_mat_bytes((uint32_t)t->dims[1], (uint32_t)t->dims[0]);
    if (ledger_malloc(f->ledger, &dst, packed) != hipSuccess)
    {
      ok = gpu_fail_alloc(f->ledger, err, "GPU memory refused (W4A4 dense repack)");
      break;
    }
    if (!w4a4_repack(t->type, src, (uint32_t)t->dims[1], (uint32_t)t->dims[0], dst, f->st) ||
        !gpu_stream_drain(f->st))
    {
      (void)gpu_stream_drain(f->st);
      ledger_free(f->ledger, dst);
      ok = osmos_fail(err, "%s: W4A4 repack failed", t->name);
      break;
    }
    ledger_free(f->ledger, src);
    f->dev[i] = dst;
    f->w4_m[i] = 1;
    f->w4_dense_delta += (int64_t)packed - (int64_t)t->bytes;
  }
  free(want);
  return ok;
}

bool hy4_upload(Hy4Forward *f, char *err)
{
  return gpu_upload_table(f->ledger, f->w->model, READ_PIECE, not_resident, f, &f->dev, err) &&
         repack_dense_w4a4(f, err);
}

static bool joint_make(Hy4Forward *f, const GgufTensor *const *m, const uint32_t *rows, int k, Hy4Joint *j,
                       uint32_t *n_joints)
{
  const Gguf *g = f->w->model;
  memset(j, 0, sizeof *j);
  bool done[HY4_JOINT_MAX] = {false};
  for (int a = 0; a < k; a++)
  {
    if (!m[a] || done[a])
      continue;
    const uint32_t type = hy4_mat_type(f, m[a]);
    uint32_t sum = 0;
    const GgufTensor *grp[HY4_JOINT_MAX];
    int count = 0;
    for (int b = a; b < k; b++)
      if (m[b] && !done[b] && hy4_mat_type(f, m[b]) == type)
        j->off[b] = j->total + sum, sum += rows[b], grp[count++] = m[b];
    const void *w = hy4_dev(f, m[a]);
    if (type != HY4_TYPE_W4A4 && count > 1 &&
        !(w = gpu_joint_concat(&f->bufs, f->ledger, g, f->dev, f->in_joint, grp, count, &f->joints[(*n_joints)++])))
      return false;
    uint32_t n_mem = 0;
    uint8_t mem[HY4_JOINT_MAX] = {0};
    uint32_t m_rows[HY4_JOINT_MAX] = {0};
    const void *m_w[HY4_JOINT_MAX] = {NULL};
    for (int b = a; b < k; b++)
      if (m[b] && !done[b] && hy4_mat_type(f, m[b]) == type)
      {
        mem[n_mem] = (uint8_t)b, m_rows[n_mem] = rows[b], m_w[n_mem++] = hy4_dev(f, m[b]);
        done[b] = true;
      }
    j->run[j->n_runs] = (typeof(j->run[0])){type, sum, j->total, w, n_mem, {0}, {0}, {NULL}};
    memcpy(j->run[j->n_runs].mem, mem, n_mem);
    memcpy(j->run[j->n_runs].m_rows, m_rows, n_mem * sizeof(uint32_t));
    memcpy(j->run[j->n_runs].m_w, m_w, n_mem * sizeof(const void *));
    j->n_runs++;
    j->total += sum;
  }
  return true;
}

bool hy4_joints_make(Hy4Forward *f, uint32_t *most)
{
  const Hy4Geometry *g = &f->w->geo;
  const uint32_t ql = (uint32_t)g->q_lora, row = (uint32_t)(g->kv_lora + g->rope_dim), vd = (uint32_t)g->v_dim;
  const uint32_t qk = (uint32_t)(g->nope_dim + g->rope_dim);
  const uint32_t ID = (uint32_t)g->ix_dim, IH = (uint32_t)g->ix_heads, E = (uint32_t)g->n_experts;
  const uint32_t lat = (uint32_t)g->latent, sh = (uint32_t)(g->ff_exp * g->n_shexp), ff = (uint32_t)g->n_ff;
  if (!(f->joints = calloc(3 * (size_t)g->n_layers * HY4_JOINT_MAX, sizeof *f->joints)))
    return false;
  uint32_t n_joints = 0;
  for (int l = 0; l < g->n_layers; l++)
  {
    const Hy4Layer *L = &f->w->layer[l];
    const bool sw = g->sliding[l];
    const uint32_t H = (uint32_t)g->n_heads[l];
    const GgufTensor *a[5] = {L->q_a, L->kv_a, L->gate, sw ? NULL : L->ix_k, sw ? NULL : L->ix_proj};
    const uint32_t ar[5] = {ql, row, H * vd, ID, IH};
    const GgufTensor *qb[2] = {L->q_b, L->ix_q_b};
    const uint32_t qbr[2] = {H * qk, IH * ID};
    const GgufTensor *d[4] = {L->router, L->routed_down, L->sh_gate, L->sh_up};
    const uint32_t dr[4] = {E, lat, sh, sh};
    const GgufTensor *dd[2] = {L->ffn_gate, L->ffn_up};
    const uint32_t ddr[2] = {ff, ff};
    if (!joint_make(f, a, ar, 5, &f->j_attn[l], &n_joints) ||
        (!sw && !joint_make(f, qb, qbr, 2, &f->j_qb[l], &n_joints)) ||
        !(l < g->n_dense ? joint_make(f, dd, ddr, 2, &f->j_ffn[l], &n_joints)
                         : joint_make(f, d, dr, 4, &f->j_ffn[l], &n_joints)))
      return false;
    *most = f->j_attn[l].total > *most ? f->j_attn[l].total : *most;
    *most = f->j_ffn[l].total > *most ? f->j_ffn[l].total : *most;
  }
  return true;
}

/* Adopt already-F32 iHC mixes directly (zero D2D copy / sync); dequantize quantized mixes asynchronously on f->st */
bool hy4_as_f32(Hy4Forward *f, const GgufTensor *t, float **out, bool *needs_sync)
{
  if (t->type == QTYPE_F32)
  {
    *out = (float *)hy4_dev(f, t);
    return *out != NULL;
  }
  const uint64_t n = t->dims[0] * t->dims[1];
  if (!hy4_alloc(&f->bufs, out, n * F))
    return false;
  if (!quant_dequant(t->type, hy4_dev(f, t), n, *out, f->st))
    return false;
  *needs_sync = true;
  return true;
}

bool hy4_freqs(Hy4Forward *f, float base, uint32_t dim, float **out)
{
  float h[256];
  if (!dim || (dim & 1u) || dim / 2 > 256 || !(base > 0.0f) || !isfinite(base))
    return false;
  for (uint32_t i = 0; i < dim / 2; i++)
  {
    const float p = powf(base, (float)(2 * i) / (float)dim);
    h[i] = p > 0.0f ? 1.0f / p : INFINITY;
    if (!isfinite(h[i]))
      return false;
  }
  return hy4_alloc(&f->bufs, out, dim / 2 * F) && hipMemcpy(*out, h, dim / 2 * F, hipMemcpyHostToDevice) == hipSuccess;
}

bool hy4_engram_reader(Hy4Forward *f, const int *fds, char *err)
{
  const Hy4Weights *w = f->w;
  const Hy4Geometry *g = &w->geo;
  EngramShape shape;
  char eerr[OSMOS_ERR] = "";
  if (!hy4_engram_shape(w, &shape, err))
    return false;
  if (!(f->eg = engram_create_shape(&shape, eerr)))
    return osmos_fail(err, "%s", eerr);
  const GgufKv *offs = gguf_kv(w->model, "hy_v4_flash.ple.head_offsets");
  const int cols = (g->engram_ngram - 1) * g->engram_heads;
  for (int e = 0; e < g->n_engram; e++)
  {
    int64_t v = 0;
    if (!offs || !gguf_int(offs, (size_t)e * cols, &v) || v < 0)
      return osmos_fail(err, "hy_v4_flash.ple.head_offsets: an Engram layer's first row");
    f->eg_first[e] = (uint64_t)v;
  }
  const GgufTensor *t = w->engram_table;
  const int fd = fds[t->file];
  if (fd < 0 || !t->dims[1] || (t->bytes % t->dims[1]) != 0)
    return osmos_fail(err, "hy4: invalid Engram table descriptor or row stride");
  f->eg_row_bytes = t->bytes / t->dims[1];
  if (f->eg_row_bytes > UINT32_MAX)
    return osmos_fail(err, "hy4: Engram row bytes overflow uint32");
  const uint64_t one = (uint64_t)f->max_tokens * (uint64_t)cols;
  const uint64_t rows = one * (uint64_t)g->n_engram;
  const bool ok =
      (f->eg_read = rowread_create_cached(HY4_ROW_THREADS, (uint32_t)f->eg_row_bytes, ROWREAD_CACHE_DEFAULT)) &&
      (f->eg_off = malloc(rows * 8)) && hy4_pinned(&f->bufs, &f->eg_stage, rows * f->eg_row_bytes);
  f->eg_rs = (RowStream){f->eg_read, fd, f->eg_off, f->eg_stage, f->eg_row_bytes, 0, 0, false};
  if (!ok)
    return gpu_fail_alloc(f->ledger, err, "out of memory (the Engram rows' buffers)");
  return true;
}
