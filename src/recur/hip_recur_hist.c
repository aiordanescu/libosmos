/* the recur module's depth-attention part at run time (recur_hist.h): Loop4-HC v3.0's entry and mixers
   (0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B, Apache-2.0) over each sub-batch's history - a history layer's outputs of the
   passes before - and Prompt-Split's rows */
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/mm.h"
#include "osmos/gpu/recur_bridge_ops.h"
#include "osmos/recur/fold.h"
#include "osmos/run/gpu.h"
#include "recur_gated.h"
#include "recur_hist.h"

enum { W_NORM1, W_NORM2, W_A, W_B, W_Q, W_K, W_PARTS };  /* a bridge's weights, every pass's */
enum { G_G1, G_G2, G_QHOR, G_BIAS, G_PARTS };            /* its pass's gates, query offset and candidates' biases */

struct RecurHist
{
  int T, n_taps, entry, exit_tap;    /* entry: its bridge (-1 none); exit_tap: the core's last layer's history */
  int8_t tap[RECUR_LAYERS_MAX];      /* a history layer's index, else -1 */
  int8_t mixer[RECUR_LAYERS_MAX];    /* the bridge of the mixer after the layer, else -1 */
  uint32_t hc, d, rows, subs, chunk; /* chunk: a launch's rows at most */
  bool prompt_split;
  float *w[RECUR_BRIDGES_MAX][W_PARTS];
  float *g[RECUR_BRIDGES_MAX][RECUR_PASSES_MAX][G_PARTS];
  RecurHistDev dev[RECUR_BRIDGES_MAX][RECUR_PASSES_MAX]; /* [bridge][pass]: pass 1 .. T - 1's */
  float **hist;    /* [sub]: taps x (T - 1) blocks of rows x hc d, tap i's pass j the block i (T - 1) + j */
  float *scratch;  /* recur_bridge_scratch of chunk rows */
  int32_t *flags;  /* [rows]: a sub-batch's prompt flags, when some rows are a prompt's and some not */
  int32_t *staged; /* pinned copy of them (owned by bufs), and the rows' flags they were made from */
  void *flags_ev;  /* guards staged reuse across async H2D uploads */
  bool flags_pending;
  uint8_t *seen;
  uint32_t seen_n; /* 0: none on the GPU */
};

typedef enum Rows { ROWS_NONE, ROWS_SOME, ROWS_ALL } Rows; /* how many of a sub-batch's rows are a prompt's */

static bool upload(GpuBufs *bufs, float **dev, const float *host, uint64_t n, char *err)
{
  return recur_upload_f32(bufs, host, n, dev) ||
         osmos_fail(err, "recur: GPU memory refused or copy failed (the depth-attention bridges)");
}

static bool put_bridge(RecurHist *h, const RecurSpec *s, int bi, GpuBufs *bufs, char *err)
{
  const RecurBridge *b = &s->bridge[bi];
  const uint64_t D = (uint64_t)h->hc * h->d, R = b->rank;
  if (!recur_rank_ok(R) || b->in != (b->kind == RECUR_ENTRY_HIST ? 2 : 1) * D || s->query != RECUR_QUERY)
    return osmos_fail(err, "recur: depth-attention bridge %d: rank %u, input %u, query %u - not the kernels' shapes",
                      bi, b->rank, b->in, s->query);
  RecurBridgeHost w;
  if (!recur_fold_bridge(s, bi, &w, err))
    return false;
  float **x = h->w[bi];
  bool ok = upload(bufs, &x[W_NORM1], w.norm1, D, err) && (!w.norm2 || upload(bufs, &x[W_NORM2], w.norm2, D, err)) &&
            upload(bufs, &x[W_A], w.a, b->in * R, err) && upload(bufs, &x[W_B], w.b, R * D, err) &&
            upload(bufs, &x[W_Q], w.q_proj, D * RECUR_QUERY, err) && upload(bufs, &x[W_K], w.k_proj, D * RECUR_QUERY, err);
  recur_bridge_host_free(&w);
  for (int p = 1; ok && p < h->T; p++)
  {
    RecurPassHost g;
    if (!recur_fold_pass(s, bi, h->T, p, &g, err))
      return false;
    float **y = h->g[bi][p];
    ok = g.K == (uint32_t)p + 1 && upload(bufs, &y[G_G1], g.g1, D, err) && upload(bufs, &y[G_G2], g.g2, D, err) &&
         upload(bufs, &y[G_QHOR], g.q_hor, (uint64_t)h->hc * RECUR_QUERY, err) &&
         upload(bufs, &y[G_BIAS], g.bias, (uint64_t)g.K * h->hc, err);
    recur_pass_host_free(&g);
    h->dev[bi][p] = (RecurHistDev){x[W_Q], x[W_K], y[G_QHOR], y[G_BIAS], x[W_NORM1], x[W_NORM2], x[W_A], x[W_B],
                                   y[G_G1], y[G_G2], h->hc, h->d, b->rank};
  }
  return ok;
}

bool recur_hist_make(const RecurSpec *s, uint32_t T, bool prompt_split, const RecurBuild *b, GpuBufs *bufs,
                     RecurHist **out, char err[OSMOS_ERR])
{
  *out = NULL;
  bool any = false;
  for (int i = 0; i < s->n_bridges; i++)
    any = any || s->bridge[i].kind == RECUR_ENTRY_HIST || s->bridge[i].kind == RECUR_MIXER_HIST;
  if (!any)
    return true;
  RecurHist *h = calloc(1, sizeof *h);
  if (!h)
    return osmos_fail(err, "out of memory");
  *out = h;
  h->T = (int)T, h->hc = s->hc, h->d = s->d, h->rows = b->rows, h->subs = b->subs, h->prompt_split = prompt_split;
  h->chunk = b->rows < MM_MAX_TOKENS ? b->rows : MM_MAX_TOKENS;
  h->entry = h->exit_tap = -1;
  memset(h->tap, -1, sizeof h->tap), memset(h->mixer, -1, sizeof h->mixer);
  for (int l = s->core_start; l < s->core_end; l++)
    if (recur_hist_layer(s, l))
      h->tap[l] = (int8_t)h->n_taps++;
  h->exit_tap = h->tap[s->core_end - 1];
  uint32_t widest = 0, rank = 0;
  for (int i = 0; i < s->n_bridges; i++)
  {
    const RecurBridge *x = &s->bridge[i];
    if (x->kind != RECUR_ENTRY_HIST && x->kind != RECUR_MIXER_HIST)
      return osmos_fail(err, "recur: bridge kind %d beside depth-attention ones: not one this build runs", x->kind);
    if (x->kind == RECUR_ENTRY_HIST)
      h->entry = i;
    else
      h->mixer[x->layer] = (int8_t)i;
    widest = x->in > widest ? x->in : widest, rank = x->rank > rank ? x->rank : rank;
    if (!put_bridge(h, s, i, bufs, err))
      return false;
  }
  if (prompt_split && h->exit_tap < 0)
    return osmos_fail(err, "recur: Prompt-Split with no history of the passes' exits");
  const uint64_t D = (uint64_t)h->hc * h->d, block = (uint64_t)h->rows * D * sizeof(float);
  if (!(h->hist = calloc(h->subs, sizeof *h->hist)) || (prompt_split && !(h->seen = calloc(h->rows, 1))))
    return osmos_fail(err, "out of memory");
  bool ok = gpu_bufs_one(bufs, bufs->ledger, &h->scratch,
                         recur_bridge_scratch(h->chunk, h->hc, h->d, widest, rank) * sizeof(float)) &&
            (!prompt_split ||
             (gpu_bufs_one(bufs, bufs->ledger, &h->flags, (uint64_t)h->rows * sizeof(int32_t)) &&
              gpu_bufs_host(bufs, bufs->ledger, &h->staged, (uint64_t)h->rows * sizeof(int32_t)) &&
              (h->flags_ev = gpu_event_create()) != NULL));
  for (uint32_t k = 0; ok && k < h->subs; k++)
    ok = gpu_bufs_one(bufs, bufs->ledger, &h->hist[k], block * (uint64_t)h->n_taps * (T - 1));
  return ok || osmos_fail(err, "recur: GPU memory refused (the depth-attention history)");
}

void recur_hist_destroy(RecurHist *h)
{
  if (!h)
    return;
  gpu_event_destroy(h->flags_ev);
  free(h->hist), free(h->seen);
  free(h);
}

static float *block(const RecurHist *h, uint32_t sub, int tap, int pass)
{
  return h->hist[sub] + ((uint64_t)tap * (h->T - 1) + pass) * h->rows * h->hc * h->d;
}

/* the rows' kind; ROWS_SOME with their flags on the GPU (uploaded when they changed) */
static Rows rows_of(RecurHist *h, const RecurRows *x, bool *ok)
{
  *ok = true;
  if (!h->prompt_split || !x->prompt_row)
    return ROWS_NONE;
  uint32_t on = 0;
  for (uint32_t t = 0; t < x->n; t++)
    on += x->prompt_row[t] != 0;
  if (!on || on == x->n)
    return on ? ROWS_ALL : ROWS_NONE;
  if (h->seen_n != x->n || memcmp(h->seen, x->prompt_row, x->n))
  {
    if (h->flags_pending)
    {
      if (!gpu_event_wait(h->flags_ev, false))
        return *ok = false, ROWS_SOME;
      h->flags_pending = false;
    }
    for (uint32_t t = 0; t < x->n; t++)
      h->staged[t] = x->prompt_row[t] != 0;
    const bool copied = hipMemcpyAsync(h->flags, h->staged, x->n * sizeof *h->staged, hipMemcpyHostToDevice, NULL) ==
                        hipSuccess;
    const bool recorded = copied && hipEventRecord((hipEvent_t)h->flags_ev, NULL) == hipSuccess;
    if (copied && !recorded)
      (void)gpu_stream_drain(NULL);
    *ok = recorded;
    h->flags_pending = recorded;
    memcpy(h->seen, x->prompt_row, x->n), h->seen_n = recorded ? x->n : 0;
  }
  return ROWS_SOME;
}

/* a bridge over x's rows, a launch a chunk of them: out = the depth attention over base and prev[0 .. K - 2] */
static bool run(const RecurHist *h, const RecurHistDev *dev, const float *base, float *const *prev, uint32_t K,
                const RecurRows *x, bool some, float *out)
{
  const uint64_t D = (uint64_t)h->hc * h->d;
  for (uint32_t r0 = 0; r0 < x->n; r0 += h->chunk)
  {
    const uint32_t n = x->n - r0 < h->chunk ? x->n - r0 : h->chunk;
    const float *at[RECUR_CAND_MAX];
    for (uint32_t j = 0; j + 1 < K; j++)
      at[j] = prev[j] + r0 * D;
    if (!recur_hist(dev, base + r0 * D, at, K, n, some ? h->flags + r0 : NULL, h->scratch, out + r0 * D, NULL))
      return false;
  }
  return true;
}

static bool fits(const RecurHist *h, const RecurRows *x, char *err)
{
  return (x->n <= h->rows && x->sub < h->subs) ||
         osmos_fail(err, "recur: sub-batch %u of %u rows past the build's (%u of %u)", x->sub, x->n, h->subs, h->rows);
}

bool recur_hist_entry(RecurHist *h, const float *anchor, int pass, const RecurRows *x, char err[OSMOS_ERR])
{
  if (!h || h->entry < 0 || !x->n)
    return true;
  if (!fits(h, x, err))
    return false;
  bool ok;
  const Rows kind = rows_of(h, x, &ok);
  if (kind == ROWS_ALL) /* (every row a prompt's: the reference's entry gives it the anchor) */
    ok = ok && hipMemcpyAsync(x->h, anchor, (uint64_t)x->n * h->hc * h->d * sizeof(float), hipMemcpyDeviceToDevice,
                              NULL) == hipSuccess;
  else
  {
    float *prev[RECUR_CAND_MAX];
    for (int j = 0; j < pass; j++)
      prev[j] = block(h, x->sub, h->exit_tap, j);
    ok = ok && run(h, &h->dev[h->entry][pass], anchor, prev, (uint32_t)pass + 1, x, kind == ROWS_SOME, x->h);
  }
  return ok || osmos_fail(err, "a GPU call failed (the recur module's depth-attention entry)");
}

bool recur_hist_out(RecurHist *h, const RecurVisit *v, const RecurRows *x, char err[OSMOS_ERR])
{
  if (!h || !x->n || !(v->out & (RECUR_OUT_MIXER | RECUR_OUT_HIST)))
    return true;
  if (!fits(h, x, err))
    return false;
  const int l = v->layer, p = v->pass;
  bool ok = true;
  if ((v->out & RECUR_OUT_MIXER) && h->mixer[l] >= 0)
  {
    const Rows kind = rows_of(h, x, &ok);
    float *prev[RECUR_CAND_MAX];
    for (int j = 0; j < p; j++)
      prev[j] = block(h, x->sub, h->tap[l], j);
    ok = ok && (kind == ROWS_ALL || run(h, &h->dev[h->mixer[l]][p], x->h, prev, (uint32_t)p + 1, x,
                                        kind == ROWS_SOME, x->h)); /* (a prompt row's: its base, in place) */
  }
  if ((v->out & RECUR_OUT_HIST) && h->tap[l] >= 0)
    ok = ok && hipMemcpyAsync(block(h, x->sub, h->tap[l], p), x->h, (uint64_t)x->n * h->hc * h->d * sizeof(float),
                              hipMemcpyDeviceToDevice, NULL) == hipSuccess;
  return ok || osmos_fail(err, "a GPU call failed (the recur module's depth-attention mixer)");
}

bool recur_hist_split(RecurHist *h, const RecurRows *x, char err[OSMOS_ERR])
{
  if (!h || !h->prompt_split || !x->n || !x->prompt_row)
    return true;
  if (!fits(h, x, err))
    return false;
  const uint64_t row = (uint64_t)h->hc * h->d * sizeof(float);
  const float *exit0 = block(h, x->sub, h->exit_tap, 0);
  bool ok = true;
  for (uint32_t t = 0; ok && t < x->n;) /* (each run of prompt rows one copy) */
  {
    uint32_t e = t;
    while (e < x->n && x->prompt_row[e])
      e++;
    if (e > t)
      ok = hipMemcpyAsync((char *)x->h + t * row, (const char *)exit0 + t * row, (e - t) * row,
                          hipMemcpyDeviceToDevice, NULL) == hipSuccess;
    t = e + 1;
  }
  return ok || osmos_fail(err, "a GPU call failed (Prompt-Split's rows before the coda)");
}
