/* Qwen's forward, its weights made resident (q4x_impl.h): every tensor's bytes on the device (read through a
   pinned piece) or the membrane's, the room left as it goes, the experts' pool, the step's and drafters' buffers */
#define _GNU_SOURCE /* O_DIRECT */
#include <math.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "osmos/gpu/upload.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/quant.h"
#include "osmos/mem/arena.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/membrane.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/run/fit.h"
#include "osmos/gpu/mv.h"
#include "osmos/model/qtype.h"
#include "q4x_impl.h"
#include "osmos/err.h"


#define READ_PIECE (256ull << 20) /* a read's bytes: under a read's ~2 GB, the staging buffer's size */
#define F sizeof(float)

/* a tensor's device bytes: the model's, the external table's, the overlay's, the MTP head's or the drafter's */
const void *q4x_dev(const Q4xForward *f, const GgufTensor *t)
{
  const Gguf *m = f->w->model, *tab = f->w->table, *o = f->w->overlay;
  if (t >= m->tensors && t < m->tensors + m->n_tensors)
    return f->dev[t - m->tensors];
  if (tab && t >= tab->tensors && t < tab->tensors + tab->n_tensors)
    return f->tab_dev[t - tab->tensors];
  if (o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->ov_dev[t - o->tensors];
  const Gguf *d = f->df ? f->df->model : NULL;
  if (d && t >= d->tensors && t < d->tensors + d->n_tensors)
    return f->df_dev[t - d->tensors];
  return f->mtp_dev[t - f->mtp->model->tensors];
}

/* the type the GPU reads a resident tensor as (QUANT_BF16R if repacked in place at load, else its file's type) */
uint32_t q4x_type(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !t || !f->bf16_mm)
    return t ? t->type : 0;
  const Gguf *m = f->w->model, *o = f->w->overlay;
  if (f->bf16r_m && t >= m->tensors && t < m->tensors + m->n_tensors)
    return f->bf16r_m[t - m->tensors] ? QUANT_BF16R : t->type;
  if (f->bf16r_ov && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    return f->bf16r_ov[t - o->tensors] ? QUANT_BF16R : t->type;
  if (f->bf16r_mtp && f->mtp && f->mtp->model != m &&
      t >= f->mtp->model->tensors && t < f->mtp->model->tensors + f->mtp->model->n_tensors)
    return f->bf16r_mtp[t - f->mtp->model->tensors] ? QUANT_BF16R : t->type;
  return t->type;
}

static bool repack_one_bf16r(Q4xForward *f, const GgufTensor *t)
{
  if (!t || t->type != QTYPE_BF16 || t->n_dims != 2)
    return true;
  const uint64_t cols = t->dims[0], rows = t->dims[1];
  if (!rows || rows % MM_TILE || cols < 2048 || cols > 16384 || (cols & (cols - 1)))
    return true;
  uint8_t *flag = NULL;
  const Gguf *m = f->w->model, *o = f->w->overlay;
  if (f->bf16r_m && t >= m->tensors && t < m->tensors + m->n_tensors)
    flag = &f->bf16r_m[t - m->tensors];
  else if (f->bf16r_ov && o && t >= o->tensors && t < o->tensors + o->n_tensors)
    flag = &f->bf16r_ov[t - o->tensors];
  else if (f->bf16r_mtp && f->mtp && f->mtp->model != m &&
           t >= f->mtp->model->tensors && t < f->mtp->model->tensors + f->mtp->model->n_tensors)
    flag = &f->bf16r_mtp[t - f->mtp->model->tensors];
  if (!flag || *flag)
    return true;
  void *dev = (void *)q4x_dev(f, t);
  if (!dev || !quant_repack_bf16r(dev, (uint32_t)rows, (uint32_t)cols, dev, NULL))
    return false;
  *flag = 1;
  return true;
}

/* a fused matrix sliced at a row not a multiple of MM_TILE stays BF16 (a slice's rotation counted from its own first
   row: quant.h) - Qwen4's [beta (vh); alpha (vh)] at vh, [qkv (ch); gate (in)] at ch */
static bool repack_layer_bf16r(Q4xForward *f, const Q4xLayer *L)
{
  const Q4xGeometry *g = &f->w->geo;
  const uint64_t vh = (uint64_t)g->ssm_v_heads, ch = 2u * (uint64_t)g->ssm_groups * g->ssm_state + g->ssm_inner;
  const bool ab = L->alpha != L->beta || vh % MM_TILE == 0, qg = L->gate != L->qkv || ch % MM_TILE == 0;
  const GgufTensor *const ts[] = {
      L->hc_attn_down != L->hc_attn_inject ? L->hc_attn_down : NULL,
      L->hc_ffn_down != L->hc_ffn_inject ? L->hc_ffn_down : NULL,
      qg ? L->qkv : NULL, qg ? L->gate : NULL, ab ? L->alpha : NULL, ab ? L->beta : NULL, L->ssm_out,
      L->q, L->k, L->v, L->out, L->ix_k, L->ix_q,
      L->router, L->sh_gate, L->sh_up, L->sh_down,
      L->ple_key, L->ple_value,
  };
  for (size_t i = 0; i < sizeof ts / sizeof *ts; i++)
    if (!repack_one_bf16r(f, ts[i]))
      return false;
  return true;
}

/* repack power-of-2-wide resident BF16 mm matrices in place to QUANT_BF16R (0 extra VRAM; BF16's bits at 4,096+
   columns, its own at 2,048: quant.h): eliminates 4/8/16 KB DRAM-channel camping on dense layers while leaving lookup
   tables and mv-only tensors untouched */
bool q4x_repack_bf16r(Q4xForward *f, char *err)
{
  if (!f->bf16_mm)
    return true;
  const Q4xWeights *w = f->w;
  if (!(f->bf16r_m = calloc(w->model->n_tensors, 1)) ||
      (w->overlay && !(f->bf16r_ov = calloc(w->overlay->n_tensors, 1))) ||
      (f->mtp && f->mtp->model != w->model && !(f->bf16r_mtp = calloc(f->mtp->model->n_tensors, 1))))
    return osmos_fail(err, "out of memory (bf16r table)");
  bool ok = (w->output == w->embed || repack_one_bf16r(f, w->output)) && repack_one_bf16r(f, w->out_hc_down);
  for (int l = 0; ok && l < w->geo.n_layers; l++)
    ok = repack_layer_bf16r(f, &w->layer[l]);
  if (ok && f->mtp)
    ok = repack_one_bf16r(f, f->mtp->eh_proj) && repack_one_bf16r(f, f->mtp->head_down) &&
         repack_layer_bf16r(f, &f->mtp->layer);
  if (!ok || hipDeviceSynchronize() != hipSuccess)
    return osmos_fail(err, "a GPU call failed (bf16r repack)");
  return true;
}

void q4x_seen(const Q4xForward *f, const char *step, int layer, float *dev, uint64_t n)
{
  if (f->probe && hipDeviceSynchronize() == hipSuccess)
    f->probe(step, layer, -1, dev, n, false, f->probe_arg);
}

/* a GPU buffer of the forward's (its ledger's, recorded: freed at its destroy), and a pinned host one alike */
static bool alloc(Q4xForward *f, void *p, uint64_t bytes) { return gpu_bufs_one(&f->bufs, f->ledger, p, bytes); }
static bool pinned(Q4xForward *f, void *p, uint64_t bytes) { return gpu_bufs_host(&f->bufs, f->ledger, p, bytes); }
/* a sequence's (its own record, its forward's ledger's) */
bool q4x_seq_alloc(Q4xSeq *s, void *p, uint64_t bytes) { return gpu_bufs_one(&s->bufs, s->f->ledger, p, bytes); }

/* the memory a build can still take (fit.h's fit_room): the GPU's free, or the system's RAM available past what a
   build leaves the system (FIT_RAM_FREE, the headroom added back) where that is less - the experts lie in host memory
   the GPU reads in place (the membrane's), which the GPU's own count does not hold, and on this machine the GPU's
   memory is the system's. so FIT_HEADROOM of it left is the GPU's headroom and the system's RAM both */
static bool mem_left(uint64_t *left)
{
  size_t free_b = 0, total = 0;
  if (hipMemGetInfo(&free_b, &total) != hipSuccess)
    return false;
  *left = fit_room((uint64_t)free_b, fit_ram_available(), FIT_RAM_FREE);
  return true;
}

/* the memory left after a build (the forward's, a sequence's) at least FIT_HEADROOM: the runtime loads a kernel's
   code at its first launch and takes the memory then (with none left, a segfault in hipLaunchKernel) - and a system
   with no RAM left kills the process. `more`: bytes about to be taken (0: the build done) - refused before they are,
   so a build that cannot fit takes none of it. false with why */
bool q4x_room_left_past(Q4xForward *f, uint64_t more, const char *after, char *err)
{
  uint64_t left = 0;
  if (f->ledger) /* the engine's: its room, --fill's RAM kept */
    left = ledger_left_settled(f->ledger) + FIT_HEADROOM;
  else if (!mem_left(&left))
    return osmos_fail(err, "a GPU call failed (the memory left)");
  if (left >= more && left - more >= FIT_HEADROOM)
    return true;
  if (err)
    snprintf(err, OSMOS_ERR,
             "GPU memory: %.2f GiB left after %s, under the %.0f GiB its kernels need loaded as they first run (the "
             "GPU's memory, or the system's RAM past what --fill keeps): stream the n-gram table, or a smaller max_tokens "
             "or max_context",
             left >= more ? (double)(left - more) / (1ull << 30) : -(double)(more - left) / (1ull << 30), after,
             (double)FIT_HEADROOM / (1ull << 30));
  return false;
}

bool q4x_room_left(Q4xForward *f, const char *after, char *err) { return q4x_room_left_past(f, 0, after, err); }

/* every tensor of g read into GPU memory through a pinned piece: *dev its table - but those `shadow` has a tensor of
   the name of (an overlay's stand-ins: their bytes never read), and `skip` (a table read from its file: stream_ngram) */
/* a tensor the experts' membrane reads (the forward's mem): a layer's exp_gate, exp_up or exp_down - not uploaded */
static bool on_membrane(const Q4xForward *f, const GgufTensor *t)
{
  for (int l = 0; f && f->exp_units && l < f->w->geo.n_layers; l++)
    if (t == f->w->layer[l].exp_gate || t == f->w->layer[l].exp_up || t == f->w->layer[l].exp_down)
      return true;
  return false;
}

/* the experts as a membrane's units, sized to the budget (experts_plan: 0 every one, all read at once into memory the
   GPU reads in place; else what the rest of the build leaves, the warm set an expert of every layer at a time), their
   files O_DIRECT; every one resident: the device table of their addresses (q4x_expert_tiles'). nothing where the
   experts are not units (an overlay's expert tensor: uploaded with the rest) */
bool q4x_experts(Q4xForward *f, uint64_t budget, bool huge_pages, char *err)
{
  const Q4xWeights *w = f->w;
  const Gguf *m = w->model;
  const uint32_t E = (uint32_t)w->geo.n_experts, L = (uint32_t)w->geo.n_layers, K = (uint32_t)w->geo.n_used;
  const size_t n = q4x_weights_experts(w, NULL, NULL, 0);
  if (!n)
    return true;
  PoolUnit *units = calloc(n, sizeof *units);
  uint32_t *warm = experts_order(L, E, NULL, false);
  bool ok = units && warm && (f->exp_fds = malloc((size_t)m->n_files * sizeof *f->exp_fds));
  for (int i = 0; ok && i < m->n_files; i++)
    f->exp_fds[i] = -1;
  for (int i = 0; ok && i < m->n_files; i++)
    ok = (f->exp_fds[i] = open(m->paths[i], O_RDONLY | O_DIRECT)) >= 0;
  if (!ok)
    osmos_fail(err, "out of memory, or a model file not opened O_DIRECT (the experts' reads)");
  ok = ok && q4x_weights_experts(w, f->exp_fds, units, n) == n;
  ExpertsPlan plan;
  Experts ex;
  char merr[OSMOS_ERR] = "";
  const uint64_t P = (uint64_t)f->max_tokens * K;
  Q4xExpertBounds bd;
  q4x_expert_bounds((uint32_t)P, E, &bd);
  const uint64_t moe_cap = (5 * (uint64_t)bd.entries + 2 * (uint64_t)bd.slots + P) * 4 +
                           Q4X_GROUP_TENSORS * (uint64_t)bd.entries * sizeof(void *) + 16 * MOE_STAGE_ALIGN;
  const uint64_t tab_bytes = n * Q4X_GROUP_TENSORS * sizeof(void *);
  const uint64_t post = P * 4 + 2 * moe_cap > tab_bytes ? P * 4 + 2 * moe_cap : tab_bytes;
  if (ok && !experts_plan(units, L, E, warm, NULL, 0, budget, f->fixed_bytes + post, ARENA_GRAIN, &plan))
    ok = osmos_fail(err, "the experts' plan refused");
  plan.huge_pages = huge_pages;
  if (ok && !experts_create(f->ledger, units, L, E, warm, &plan, ARENA_GRAIN, Q4X_EXPERT_READERS, experts_host_copy,
                            NULL, 0, true, &ex, merr))
    ok = osmos_fail(err, "%s", merr[0] ? merr : "the experts' membrane refused");
  if (ok)
    f->mem = ex.mem, f->exp_slots = ex.slots, f->exp_stream = ex.stream,
    f->pinned_bytes = host_slots_bytes(ex.slots) + host_slots_bytes(ex.stream);
  if (ok && membrane_whole(f->mem))
  {
    const void **tab = experts_ready_tab(f->mem, L, E, Q4X_GROUP_TENSORS);
    ok = (tab && alloc(f, &f->exp_tab, tab_bytes) &&
          hipMemcpy(f->exp_tab, tab, tab_bytes, hipMemcpyHostToDevice) == hipSuccess) ||
         osmos_fail(err, "GPU memory refused (the experts' table)");
    free(tab);
  }
  else if (ok) /* streamed: a step's tables the host's (q4x_moe), staged compact via MoeStage */
  {
    f->moe_cap = moe_cap;
    ok = (f->h_ex = malloc(E * sizeof *f->h_ex)) && (f->h_by = malloc(P * 4)) && (f->h_row = malloc(P * 4)) &&
         (f->h_run = malloc(4 * (size_t)E * 4)) && (f->h_est = malloc(((size_t)E + 1) * 4)) &&
         (f->h_gidx = malloc(bd.slots * 4)) && (f->h_hidx = malloc(bd.slots * 4)) &&
         /* (an entry's picks one at least: an int8 decode's entries the picks at most) */
         (f->h_cnt = malloc((bd.entries > P ? bd.entries : P) * 4)) &&
         (f->h_ent = malloc((bd.entries > P ? bd.entries : P) * sizeof *f->h_ent)) && (f->moe_build = malloc(f->moe_cap)) &&
         pinned(f, &f->h_pin_ids, P * 4) && pinned(f, &f->moe_pin, f->moe_cap) && alloc(f, &f->moe_dev, f->moe_cap);
    if (!ok)
      osmos_fail(err, "out of memory (the experts' host tables)");
  }
  free(units), free(warm);
  return ok;
}

/* a tensor of the main model skipped at upload: shadowed by overlay or external Engram table, streamed n-gram table,
   on the experts' membrane, or an unused inline MTP layer (blk.<n_layers>.*) */
static bool unused_inline_mtp(const Q4xForward *f, const GgufTensor *t)
{
  if (!f || !f->w->geo.has_mtp || (f->mtp && f->mtp->model == f->w->model))
    return false;
  char pfx[24];
  const int n = snprintf(pfx, sizeof pfx, "blk.%d.", f->w->geo.n_layers);
  return n > 0 && strncmp(t->name, pfx, (size_t)n) == 0;
}

bool q4x_skip_model(const Q4xForward *f, const GgufTensor *t)
{
  if (!f)
    return false;
  if (f->w->overlay && gguf_tensor(f->w->overlay, t->name))
    return true;
  if ((f->stream_ngram || f->w->table) && !strcmp(t->name, GGUF_ENGRAM_TABLE))
    return true;
  return on_membrane(f, t) || unused_inline_mtp(f, t);
}

/* a standalone MTP file's redundant copies of token_embd / output (runtime borrows the main model's) */
bool q4x_skip_mtp(const GgufTensor *t)
{
  return !strcmp(t->name, "token_embd.weight") || !strcmp(t->name, "output.weight");
}

/* a tensor not read: one the overlay stands in for, the one skipped, or one on the experts' membrane */
typedef struct UploadSkip
{
  const Q4xForward *f;
  const Gguf *shadow;
  const GgufTensor *skip;
} UploadSkip;

static bool not_uploaded(const GgufTensor *t, void *arg)
{
  const UploadSkip *u = arg;
  if (u->f)
    return q4x_skip_model(u->f, t);
  return (u->shadow && gguf_tensor(u->shadow, t->name)) || t == u->skip;
}

static bool not_uploaded_mtp(const GgufTensor *t, void *arg)
{
  (void)arg;
  return q4x_skip_mtp(t);
}

/* f: whose experts the membrane reads (NULL: a file of none - the overlay's, the heads'); l: the forward's ledger */
bool q4x_upload(OsmosLedger *l, const Q4xForward *f, const Gguf *g, const Gguf *shadow, const GgufTensor *skip,
                void ***dev, char *err)
{
  UploadSkip u = {f, shadow, skip};
  return gpu_upload_table(l, g, READ_PIECE, not_uploaded, &u, dev, err);
}

bool q4x_upload_mtp(OsmosLedger *l, const Gguf *g, void ***dev, char *err)
{
  return gpu_upload_table(l, g, READ_PIECE, not_uploaded_mtp, NULL, dev, err);
}

static float f16_to_f32(uint16_t h)
{
  const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
  uint32_t u;
  if (e == 0)
  {
    if (!m)
      u = s;
    else
    {
      uint32_t exp = 127 - 14, mant = m;
      while (!(mant & 0x400u))
        mant <<= 1, exp--;
      u = s | (exp << 23) | ((mant & 0x3FFu) << 13);
    }
  }
  else if (e == 31)
    u = s | (0xFFu << 23) | (m << 13);
  else
    u = s | ((e + (127 - 15)) << 23) | (m << 13);
  float v;
  memcpy(&v, &u, sizeof v);
  return v;
}

/* Qwen4 stores ple_conv1d.weight as F16 (or BF16); widen once at load so q4x_conv_runs keeps reading F32 */
bool q4x_ple_conv(Q4xForward *f, char *err)
{
  const GgufTensor *t = f->w->layer[f->w->geo.ple_layer].ple_conv;
  if (t->type == QTYPE_F32)
    return true;
  const uint64_t n = gguf_values(t);
  uint16_t *raw = malloc((size_t)n * sizeof *raw);
  float *wid = malloc((size_t)n * sizeof *wid);
  if (!raw || !wid)
    return free(raw), free(wid), osmos_fail(err, "out of memory (ple_conv1d)");
  bool ok = hipMemcpy(raw, q4x_dev(f, t), (size_t)n * sizeof *raw, hipMemcpyDeviceToHost) == hipSuccess;
  for (uint64_t i = 0; ok && i < n; i++)
  {
    if (t->type == QTYPE_F16)
      wid[i] = f16_to_f32(raw[i]);
    else
    {
      const uint32_t u = (uint32_t)raw[i] << 16;
      memcpy(&wid[i], &u, sizeof wid[i]);
    }
  }
  ok = ok && alloc(f, &f->ple_conv_f32, n * sizeof(float)) &&
       hipMemcpy(f->ple_conv_f32, wid, (size_t)n * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
  free(raw), free(wid);
  return ok || osmos_fail(err, "GPU memory refused (ple_conv1d F32)");
}

void q4x_free_table(Q4xForward *f, const Gguf *g, void **dev) { gpu_free_table(f->ledger, g, dev, NULL); }

bool q4x_mtp_buffers(Q4xForward *f, char *err)
{
  const Q4xGeometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, D = (uint64_t)g->n_embd, hd = (uint64_t)g->hc * D;
  /* a draft step's rows: a sequence each (q4x_mtp_draft_all), over the shortlist */
  const uint64_t rows = n < Q4X_MAX_RUNS ? n : Q4X_MAX_RUNS, dv = Q4X_MTP_VOCAB < g->n_vocab ? Q4X_MTP_VOCAB : g->n_vocab;
  const uint32_t E = (uint32_t)g->n_experts;
  const GgufTensor *mt[Q4X_GROUP_TENSORS] = {f->mtp->layer.exp_gate, f->mtp->layer.exp_up, f->mtp->layer.exp_down};
  const uint64_t tab_bytes = (uint64_t)Q4X_GROUP_TENSORS * E * sizeof(void *);
  const void **htab = malloc(tab_bytes);
  if (!htab)
    return osmos_fail(err, "out of memory (the MTP head's expert table)");
  for (int i = 0; i < Q4X_GROUP_TENSORS; i++)
  {
    const uint8_t *base = q4x_dev(f, mt[i]);
    const uint64_t stride = mt[i]->bytes / E;
    for (uint32_t e = 0; e < E; e++)
      htab[(uint64_t)i * E + e] = base + (uint64_t)e * stride;
  }
  Q4xMtpBuf *m = &f->m;
  const bool ok = alloc(f, &f->mtp_exp_tab, tab_bytes) &&
                  hipMemcpy(f->mtp_exp_tab, htab, tab_bytes, hipMemcpyHostToDevice) == hipSuccess &&
                  alloc(f, &m->hid, n * hd * F) && alloc(f, &m->hin, n * hd * F) && alloc(f, &m->emb, n * D * F) &&
                  alloc(f, &m->hn, n * hd * F) && alloc(f, &m->join, 2 * n * hd * F) &&
                  alloc(f, &m->logits, (uint64_t)rows * dv * F) && alloc(f, &m->top_id, rows * 4) &&
                  alloc(f, &m->top_p, rows * 4) && alloc(f, &m->top_part, q4x_top_scratch((uint32_t)rows)) &&
                  pinned(f, &m->pin_id, rows * 4) && pinned(f, &m->pin_p, rows * 4);
  free(htab);
  return ok || osmos_fail(err, "GPU memory refused (the MTP head's buffers)");
}


/* the drafter's buffers (the DFlash2 core's): a feed's max_tokens context rows, a block's */
bool q4x_df_buffers(Q4xForward *f, char *err)
{
  return df_buffers(&f->d, f->ledger, &f->df->geo, f->max_tokens, f->max_ctx, f->df_ring) ||
         osmos_fail(err, "GPU memory refused (the drafter's buffers)");
}

/* a row of the n-gram table: its bytes in the file (the held table's row stride) */
static uint64_t ple_row_bytes(const Q4xForward *f) { return f->w->ple_table->bytes / f->w->ple_table->dims[1]; }

/* stream_ngram's: the table's file, its readers, the pinned stage of a step's rows and their offsets */
bool q4x_ple_stream(Q4xForward *f, char *err)
{
  const GgufTensor *t = f->w->ple_table;
  const Gguf *src = (f->w->table && t >= f->w->table->tensors && t < f->w->table->tensors + f->w->table->n_tensors)
                        ? f->w->table
                    : (f->w->overlay && t >= f->w->overlay->tensors &&
                       t < f->w->overlay->tensors + f->w->overlay->n_tensors)
                        ? f->w->overlay
                        : f->w->model;
  const uint64_t rows = (uint64_t)f->max_tokens * f->w->geo.ple_heads;
  f->ple_fd = open(src->paths[t->file], O_RDONLY);
  if (f->ple_fd < 0 || !(f->ple_read = rowread_create(Q4X_ROW_THREADS)) || !(f->ple_off = malloc(rows * 8)) ||
      !pinned(f, &f->ple_stage, rows * ple_row_bytes(f)) ||
      hipEventCreateWithFlags(&f->ple_copied, hipEventDisableTiming) != hipSuccess)
    return osmos_fail(err, "the n-gram table's file, its readers or their stage refused (stream_ngram)");
  return true;
}

/* the attention's core: Qwen's heads block (a token's query heads, its QSA picks, chunks of 128 merged max-first:
   q4x_attn's bits) */
static AttnCoreDesc attn_desc(const Q4xForward *f)
{
  const Q4xGeometry *g = &f->w->geo;
  return (AttnCoreDesc){.heads = (uint32_t)g->n_heads,
                        .kv_heads = (uint32_t)g->n_kv_heads,
                        .dk = (uint32_t)g->head_dim,
                        .dv = (uint32_t)g->head_dim,
                        .k_rows = ATTN_ROWS_Q8_0,
                        .v_rows = ATTN_ROWS_Q8_0,
                        .scaling = 1.0f / sqrtf((float)g->head_dim),
                        .term = ATTN_TERM_NONE,
                        .gate = ATTN_GATE_VALUE,
                        .block = ATTN_BLOCK_HEADS,
                        .ratio = (uint32_t)g->ix_ratio,
                        .unit = 128,
                        .max_tokens = f->max_tokens,
                        .max_keys = f->max_ctx,
                        .page_size = KV_PAGE_TOKENS};
}

uint32_t q4x_attn_slots(const Q4xForward *f)
{
  uint32_t n = 0;
  for (int s = 0; s < f->n_slots; s++)
    n += !f->w->geo.recurrent[q4x_slot_layer(f, s)];
  return n;
}

uint64_t q4x_kv_page_bytes(const Q4xGeometry *g, bool has_mtp, uint32_t attn_slots)
{
  if (!g || !g->ix_ratio || KV_PAGE_TOKENS % (uint32_t)g->ix_ratio != 0)
    return 0;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const uint64_t kv = (uint64_t)KV_PAGE_TOKENS * sb.kv_row, ix = (uint64_t)(KV_PAGE_TOKENS / (uint32_t)g->ix_ratio) * sb.ix_block;
  return (uint64_t)(attn_slots + (has_mtp ? 1u : 0u)) * (2 * kv + ix);
}

uint64_t q4x_kv_pool_bytes(const Q4xGeometry *g, bool has_mtp, uint32_t attn_slots, uint32_t kv_tokens)
{
  return (uint64_t)kv_pages_for(kv_tokens, KV_PAGE_TOKENS) * q4x_kv_page_bytes(g, has_mtp, attn_slots);
}

bool q4x_kv_pool_make(Q4xForward *f, uint32_t kv_tokens, char *err)
{
  const Q4xGeometry *g = &f->w->geo;
  if (!g->ix_ratio || KV_PAGE_TOKENS % (uint32_t)g->ix_ratio != 0)
    return osmos_fail(err, "q4x: ix_ratio does not divide KV_PAGE_TOKENS");
  const uint32_t kv_pages = kv_pages_for(kv_tokens, KV_PAGE_TOKENS);
  if (!(f->kv_pool = kv_pool_create(kv_pages, KV_PAGE_TOKENS, err)))
    return false;
  const Q4xSeqBytes sb = q4x_seq_bytes(g);
  const uint64_t kv_slab = (uint64_t)kv_pages * KV_PAGE_TOKENS * sb.kv_row;
  const uint64_t ix_slab = (uint64_t)kv_pages * (KV_PAGE_TOKENS / (uint32_t)g->ix_ratio) * sb.ix_block;
  for (int s = 0; s < f->n_slots; s++) /* every attention slot its slabs, under the sequences' one page table */
  {
    if (g->recurrent[q4x_slot_layer(f, s)])
      continue;
    if (!alloc(f, &f->kc_pool[s], kv_slab) || !alloc(f, &f->vc_pool[s], kv_slab) ||
        !alloc(f, &f->ixk_pool[s], ix_slab))
      return osmos_fail(err, "GPU memory refused (the KV cache pool)");
    f->kv_bytes += 2 * kv_slab + ix_slab;
  }
  if (f->mtp)
  {
    if (!alloc(f, &f->mkc_pool, kv_slab) || !alloc(f, &f->mvc_pool, kv_slab) || !alloc(f, &f->mixk_pool, ix_slab))
      return osmos_fail(err, "GPU memory refused (the MTP head's KV cache pool)");
    f->kv_bytes += 2 * kv_slab + ix_slab;
  }
  return true;
}

static uint64_t attn_scratch_bytes(const Q4xForward *f)
{
  const AttnCoreDesc d = attn_desc(f);
  return attn_core_scratch(&d);
}

bool q4x_buffers(Q4xForward *f, char *err)
{
  const Q4xGeometry *g = &f->w->geo;
  const uint64_t n = f->max_tokens, D = (uint64_t)g->n_embd, hd = (uint64_t)g->hc * D, k = (uint64_t)g->n_used;
  const uint64_t ch = 2ull * g->ssm_groups * g->ssm_state + (uint64_t)g->ssm_inner, in = (uint64_t)g->ssm_inner;
  const uint64_t q = (uint64_t)g->n_heads * g->head_dim, kv = (uint64_t)g->n_kv_heads * g->head_dim;
  const uint64_t vh = (uint64_t)g->ssm_v_heads, ff = (uint64_t)g->ff_exp, sff = (uint64_t)g->ff_shexp;
  /* QSA's indexer: its heads' q, a token's blocks at most */
  const uint32_t ratio = (uint32_t)g->ix_ratio;
  const uint64_t ixq = (uint64_t)g->ix_heads * Q4X_IX_DIM, blocks = ratio ? (uint64_t)g->ix_top_k / ratio : 1;
  /* the experts: mm_group's entries and slots (q4x_expert_bounds'); mm's f16 activations, a chunk
     of MM_MAX_TOKENS rows of the widest input (hc n_embd) */
  Q4xExpertBounds bd;
  q4x_expert_bounds((uint32_t)(n * k), (uint32_t)g->n_experts, &bd);
  const uint64_t entries = bd.entries, slots = bd.slots + 8 * MM_TILE; /* past the last: a part's tiles read whole */
  const uint64_t dk = n * k; /* a decode's picks at most (the int8 experts' tables: a step of any size) */
  uint64_t wide = (uint64_t)f->n_taps * D > hd ? (uint64_t)f->n_taps * D : hd; /* the drafter's fc's columns */
  if (in > wide)
    wide = in;
  if (q > wide)
    wide = q;
  if (sff > wide)
    wide = sff;
  if (f->df && (uint64_t)f->df->geo.ff > wide)
    wide = (uint64_t)f->df->geo.ff;
  const uint64_t x16 = (uint64_t)MM_MAX_TOKENS * wide * 2, xe16 = slots * (D > ff ? D : ff) * 2;
  Q4xBuf *b = &f->b;
  const struct
  {
    void *p;
    uint64_t bytes;
    int per_token; /* n rows, a token's each (a sub-batch's view moves it) */
  } want[] = {
      {&b->h, n * hd * F, 1},          {&b->xn, n * hd * F, 1},         {&b->lo, n * g->hc_rank * F, 1}, {&b->gate, n * hd * F, 1},
      {&b->mixed, n * D * F, 1},       {&b->inj, n * g->hc * F, 1},     {&b->out, n * D * F, 1},         {&b->x, n * D * F, 1},
      {&b->qkv, n * ch * F, 1},        {&b->z, n * in * F, 1},          {&b->al, n * vh * F, 1},         {&b->be, n * vh * F, 1},
      {&b->g, n * vh * F, 1},          {&b->b, n * vh * F, 1},          {&b->cv, n * ch * F, 1},         {&b->qkn, n * 2 * g->ssm_groups * g->ssm_state * F, 1},         {&b->ro, n * in * F, 1},
      {&b->fo, n * in * F, 1},         {&b->qf, n * 2 * q * F, 1},      {&b->kr, n * kv * F, 1},         {&b->kq, n * kv * F, 1},         {&b->vr, n * kv * F, 1},         {&b->q, n * q * F, 1},
      {&b->iqr, n * ixq * F, 1},       {&b->iq, n * ixq * F, 1},        {&b->ikr, n * Q4X_IX_DIM * F, 1},
      {&b->ixs, q4x_ix_scratch(f->max_ctx, ratio) * F, 0},           {&b->sel, n * blocks * 4, 1},    {&b->npick, n * 4, 1},
      {&b->gt, n * q * F, 1},          {&b->ao, n * q * F, 1},          {&b->fa, attn_scratch_bytes(f), 0},          {&b->rl, n * g->n_experts * F, 1}, {&b->w, n * k * F, 1},
      {&b->ga, n * k * ff * F, 1},     {&b->up, n * k * ff * F, 1},     {&b->y, n * k * D * F, 1},
      {&b->shg, n * sff * F, 1},       {&b->shu, n * sff * F, 1},       {&b->sh, n * D * F, 1},          {&b->sl, n * F, 1},
      {&b->ids, n * k * 4, 1},         {&b->rows, n * k * 4, 1},        {&b->cnt, entries * 4, 0},       {&b->gidx, slots * 4, 0},
      {&b->hidx, slots * 4, 0},        {&b->eoff, 3ull * g->n_experts * 4, 0},        {&b->where, n * k * 4, 1},       {&b->xg, entries * 4, 0},        {&b->yg, entries * 4, 0},
      {&b->xd, entries * 4, 0},        {&b->yd, entries * 4, 0},        {&b->x16, x16, 0},               {&b->xe16, xe16, 0},
      {&b->overflow, 4, 0},
      {&b->q_gidx, dk * 4, 0},         {&b->q_sidx, dk * 4, 0},         {&b->q_cnt, dk * 4, 0},          {&b->q_xrow, dk * 4, 0},
      {&b->q_wsel, dk * F, 0},         {&b->q_wptr, 3 * dk * sizeof(void *), 0},
      {&b->q_x, n * D, 0},             {&b->q_xd, n * (D / 32) * F, 0},
      {&b->q_h, dk * ff, 0},           {&b->q_hd, dk * (ff / 32) * F, 0},
      {&b->x16b, (uint64_t)MM_SILU_MAX_TOKENS * (sff > (uint64_t)g->hc_rank ? sff : (uint64_t)g->hc_rank) * 2, 0},
      {&b->ptr, Q4X_GROUP_TENSORS * entries * sizeof(void *), 0},  {&b->emb, n * D * F, 1},    {&b->key, n * hd * F, 1},        {&b->val, n * D * F, 1},
      {&b->kn, n * hd * F, 1},         {&b->qn, n * hd * F, 1},         {&b->pg, n * g->hc * F, 1},      {&b->gated, n * hd * F, 1},
      {&b->nrm, n * hd * F, 1},        {&b->conv, n * hd * F, 1},
      {&b->ple_rows, f->stream_ngram ? 0 : n * g->ple_heads * 4, 1},
      {&b->ple_sbuf, f->stream_ngram ? n * g->ple_heads * ple_row_bytes(f) : 0, 1},
      {&b->ple_iota, f->stream_ngram ? n * g->ple_heads * 4 : 0, 0},
      {&b->taps, n * f->n_taps * D * F, 0},
      {&b->tok, n * 4, 1},             {&b->top_part, ops_argmax_scratch((uint32_t)n), 0},
      {&b->logits, n * (uint64_t)g->n_vocab * F, 1},
  };
  /* b.xe16 also holds a mixer's up's f16 input (hip_q4x_layers.c down_up: a step's tokens x hc_rank, whole tiles) */
  if (xe16 < (n + MM_TILE - 1) / MM_TILE * MM_TILE * (uint64_t)g->hc_rank * 2)
    return osmos_fail(err, "the experts' f16 buffer smaller than a mixer's up's input (hc_rank past the experts' dims)");
  for (size_t i = 0; i < sizeof want / sizeof *want; i++)
    if (!alloc(f, want[i].p, want[i].bytes))
      return osmos_fail(err, "GPU memory refused (a step's buffers)");
  _Static_assert(sizeof want / sizeof *want <= Q4X_ROW_BUFS, "Q4X_ROW_BUFS: the table's");
  f->n_rows = 0;
  for (size_t i = 0; i < sizeof want / sizeof *want; i++)
    if (want[i].per_token)
      f->rows[f->n_rows].p = want[i].p, f->rows[f->n_rows++].row = want[i].bytes / n;
  f->ovf = (OverflowFlag){b->overflow, 4, false, NULL};
  if (!overflow_reset(&f->ovf, err))
    return false;
  if (f->stream_ngram)
  {
    int32_t *iota = malloc(n * g->ple_heads * 4);
    for (uint64_t i = 0; iota && i < n * g->ple_heads; i++)
      iota[i] = (int32_t)i;
    const bool put = iota && hipMemcpy(b->ple_iota, iota, n * g->ple_heads * 4, hipMemcpyHostToDevice) == hipSuccess;
    free(iota);
    if (!put)
      return osmos_fail(err, "a GPU call failed (the n-gram rows' places)");
  }
  /* the attention's core: Qwen's heads block (a token's query heads, its QSA picks, chunks of 128 merged max-first:
     q4x_attn's bits), over b.fa */
  const AttnCoreDesc ad = attn_desc(f);
  if (!(f->attn = attn_core_create(&ad, b->fa, attn_core_scratch(&ad), err)))
    return false;
  if (f->vision) /* a vision build's: its rotary tables (a step's, a draft step's) and image rows, their host scratch */
  {
    const uint64_t pos = Q4X_POS_ROWS(f) * MROPE_AXES * 4, dpos = (uint64_t)Q4X_MAX_RUNS * (uint32_t)g->ix_ratio * MROPE_AXES * 4;
    if (!alloc(f, &b->mpos, pos) || !pinned(f, &b->pin_mpos, pos) || !alloc(f, &b->dpos, dpos) ||
        !pinned(f, &b->pin_dpos, dpos) || !alloc(f, &b->vrow, n * D * F) ||
        !(f->vspan = calloc(n, sizeof *f->vspan)) || !(f->vtok = calloc(n, sizeof *f->vtok)) ||
        !(f->mspan = calloc(n, sizeof *f->mspan)))
      return osmos_fail(err, "memory refused (a vision build's rotary tables and image rows)");
  }
  return (pinned(f, &b->pin_rows, n * g->ple_heads * 4) && pinned(f, &b->pin_tok, n * 4) &&
          pinned(f, &b->pin_overflow, 4) && !(*b->pin_overflow = 0) && (f->ovf.pin = b->pin_overflow) &&
          (b->slot = malloc(n * sizeof *b->slot)) && memset(b->slot, 0xff, n * sizeof *b->slot)) ||
         osmos_fail(err, "pinned memory refused (a step's tokens)");
}
