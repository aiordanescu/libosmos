/* DeepSeek-V4.1's Engram: shard validation, folded gate upload, async row prefetch, and per-layer gating */
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/quant.h"
#include "osmos/model/tensor.h"

uint32_t fwd_engram_layers(const Weights *w, int n_layers)
{
  uint32_t n = 0;
  for (int l = 0; l < n_layers; l++)
    n += w->geo.engram[l] != 0;
  return n;
}

uint64_t fwd_engram_row_bytes(const Weights *w, int n_layers)
{
  uint64_t rb = 0;
  for (int l = 0; l < n_layers; l++)
    if (w->geo.engram[l] && w->layer[l].eg_embd)
    {
      const uint64_t b = gguf_bytes(w->layer[l].eg_embd->type, w->geo.engram_head_dim);
      if (b > rb)
        rb = b;
    }
  return rb;
}

/* the file the Engram's rows are read from (its own descriptor: rowread's): ds1017's second file, or the model's own
   shard holding per_layer_token_embd. H6: fail loudly if multiple Engram layers live in different model shards. */
int fwd_engram_fd(const Forward *f, const Weights *w)
{
  if (!f->eg_layers)
    return -1;
  if (w->engram || !w->geo.engram_own)
    return w->engram && w->engram->n_files > 0 ? open(w->engram->paths[0], O_RDONLY | O_CLOEXEC) : -1;
  int file = -1;
  for (int l = 0; l < f->n_layers; l++)
  {
    if (!w->geo.engram[l])
      continue;
    if (!w->layer[l].eg_embd)
      return -1;
    const int lf = w->layer[l].eg_embd->file;
    if (file < 0)
      file = lf;
    else if (lf != file)
      return -1;
  }
  return file >= 0 ? dup(f->fds[file]) : -1;
}

/* each Engram layer's gate as ops_engram_gate reads it: F32 [hc][dim], q * k (exact in F32 for BF16 q, k) */
bool fwd_gates(Forward *f, const Weights *w, char *err)
{
  if (!f->eg_layers)
    return true;
  const uint64_t n = (uint64_t)w->geo.hc * (uint64_t)w->geo.n_embd;
  float *g = malloc(n * sizeof *g);
  uint16_t *q = w->geo.engram_own ? NULL : malloc(n * sizeof *q);
  uint16_t *k = w->geo.engram_own ? NULL : malloc(n * sizeof *k);
  bool ok = (g && (w->geo.engram_own || (q && k))) || osmos_fail(err, "out of memory (the Engram's gates)");
  for (int l = f->layer_lo; ok && l < f->layer_hi; l++)
  {
    if (!w->geo.engram[l])
      continue;
    const LayerWeights *L = &w->layer[l];
    if (w->geo.engram_own)
      ok = tensor_read_fd(f->fds[L->eg_gate->file], L->eg_gate, g);
    else if ((ok = tensor_read_fd(f->fds[L->eg_q->file], L->eg_q, q) &&
                   tensor_read_fd(f->fds[L->eg_k->file], L->eg_k, k)))
      for (uint64_t i = 0; i < n; i++)
      {
        const uint32_t a = (uint32_t)q[i] << 16, b = (uint32_t)k[i] << 16;
        float x, y;
        memcpy(&x, &a, 4), memcpy(&y, &b, 4);
        g[i] = x * y;
      }
    ok = (ok || osmos_fail(err, "the Engram's gates of layer %d could not be read", l)) &&
         (fwd_alloc(&f->bufs, &f->eg_gate[l], n * sizeof *g) ||
          osmos_fail(err, "GPU memory refused (the Engram's gates)")) &&
         (fwd_put(f->eg_gate[l], g, n * sizeof *g) || osmos_fail(err, "a GPU copy failed (the Engram's gates)"));
  }
  free(g), free(q), free(k);
  return ok;
}

static bool issue_job(Forward *f, uint32_t job)
{
  const uint32_t nth = job / f->n_sub, k = job % f->n_sub;
  return rowstream_issue(&f->eg_rs, f->eg_at[k][nth], f->eg_cnt[k][nth], f->eg_rb);
}

/* every Engram row the step reads, ordered by execution (nth, sub-batch) and issued one job ahead so layer 14's NVMe
   reads hide completely behind layers 1..13 instead of blocking layer 1 */
bool fwd_engram_issue(Forward *f, char *err)
{
  if (!f->eg_layers)
    return true;
  const Geometry *g = f->g;
  const uint32_t cols = (uint32_t)g->engram_cols, hd = (uint32_t)g->engram_head_dim;
  const uint64_t row_stride = (uint64_t)f->eg_hash_layers * cols;
  (void)rowstream_wait(&f->eg_rs); /* ensure any prior aborted step's readers are done before overwriting eg_off */
  uint64_t at = 0, rb = 0;
  for (int l = 0, nth = 0; l < f->n_layers; l++)
  {
    if (!g->engram[l])
      continue;
    if (f->dec >= 0 && l > f->dec)
      return osmos_fail(err, "an Engram layer past the decoder's first: its tokens compacted");
    const GgufTensor *t = f->w->layer[l].eg_embd;
    const uint64_t b = gguf_bytes(t->type, hd);
    if (rb && b != rb)
      return osmos_fail(err, "Engram layers of different row sizes");
    rb = b;
    for (uint32_t k = 0; k < f->n_sub; k++)
    {
      const Sub *s = &f->sub[k];
      f->eg_at[k][nth] = at;
      f->eg_cnt[k][nth] = s->n * cols;
      for (uint32_t i = 0; i < s->n; i++)
      {
        const int64_t *rows = s->rows + (uint64_t)i * row_stride + (uint64_t)nth * cols;
        for (uint32_t c = 0; c < cols; c++)
          f->eg_off[at++] = t->offset + (uint64_t)rows[c] * rb;
      }
    }
    nth++;
  }
  f->eg_rb = rb, f->eg_n_jobs = f->eg_layers * f->n_sub, f->eg_issued = 0, f->eg_done = 0;
  f->eg_rs.read = f->eg_read, f->eg_rs.fd = f->eg_fd, f->eg_rs.off = f->eg_off, f->eg_rs.stage = f->stage;
  if (!f->eg_n_jobs)
    return true;
  if (!issue_job(f, 0))
    return osmos_fail(err, "Engram's readers refused the step's rows");
  f->eg_issued = 1;
  return true;
}

/* the nth Engram layer's rows for each token, decoded (BF16), projected and gated into the streams */
bool fwd_engram(Forward *f, int l, int nth, char *err)
{
  Forward *root = f->root ? f->root : f;
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const GgufTensor *t = L->eg_embd;
  const uint32_t cols = (uint32_t)g->engram_cols, hd = (uint32_t)g->engram_head_dim, D = g->n_embd, hc = g->hc;
  const uint32_t n = f->n;
  const uint64_t rb = gguf_bytes(t->type, hd);
  const uint32_t job = (uint32_t)nth * root->n_sub + f->cur;
  while (root->eg_done <= job)
  {
    if (root->eg_issued <= root->eg_done)
    {
      if (!issue_job(root, root->eg_done))
        return osmos_fail(err, "Engram's readers refused the step's rows");
      root->eg_issued = root->eg_done + 1;
    }
    if (!rowstream_wait(&root->eg_rs))
      return osmos_fail(err, "an Engram row could not be read");
    root->eg_done++;
    if (root->eg_done < root->eg_n_jobs)
    {
      if (!issue_job(root, root->eg_done))
        return osmos_fail(err, "Engram's readers refused the step's rows");
      root->eg_issued = root->eg_done + 1;
    }
  }
  const uint8_t *stage = root->stage + root->eg_at[f->cur][nth] * rb;
  const uint64_t vals = (uint64_t)n * cols * hd;
  const bool ok = fwd_put_async(b->erow, stage, (uint64_t)n * cols * rb) &&
                  quant_dequant(t->type, b->erow, vals, b->erow_f, NULL) &&
                  (t->type == QTYPE_BF16 || ops_round_bf16(b->erow_f, vals, NULL)) &&
                  fwd_mat(f, L->eg_wkv, fwd_dev(f, L->eg_wkv), (hc + 1) * D, cols * hd, b->erow_f, cols * hd, n,
                          b->ekv, (hc + 1) * D) &&
                  osmos_adapter_gpu_apply(&f->ad, OSMOS_SITE_ENGRAM, l, b->ekv + (size_t)hc * D, n, (hc + 1) * D, NULL) &&
                  ops_engram_gate(b->h, b->ekv, f->eg_gate[l], hc, D, g->rms_eps, n, NULL);
  return ok || osmos_fail(err, "a GPU call failed (Engram)");
}
