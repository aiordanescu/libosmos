#include <stdlib.h>
#include <string.h>

#include "ds4_impl.h"
#include "lane.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/err.h"

#define DS4_LOOKAHEAD_K 4u /* max next-layer experts requested from stall-time lookahead */

/* the lane's small steps (ForwardOptions' lane): the step's (token, routed expert) pairs in rows by expert (then
   token), each expert - an entry, or a few of them past MV_MAX_TOKENS tokens - once for its rows through the matvec's
   group (gate and up on the rows' FFN inputs, the lane's activation with each row's weight - over int8 inputs one
   launch - then down), each token's rows then summed in ascending expert id (ref.py's index_add order), the shared
   expert after. a row's sums are a token's alone */


/* a step's tables: written by the host in lane_up (pinned, mapped), read by the kernels there (lane_dev, its device
   address) - no upload. the host writes a layer's after its picks' wait (fwd_moe's routed event), which the stream
   passes only after the last layer's experts: the kernels are done with the last tables. the reading entries'
   weights are written after the ready ones are launched, entries those kernels do not read */
typedef struct LaneTabs
{
  /* fixed once per layer before any kernel launch (contiguous for 1 H2D memcpy on discrete GPUs when nr == ne) */
  int32_t tok[LANE_PAIRS], pair[LANE_PAIRS]; /* a row's token, and its pair (the router's order) */
  int32_t order[LANE_PAIRS];                 /* each token's rows in ascending expert id */
  int32_t look_order[LANE_PAIRS];            /* deterministic pool-resident-only rows (cold -> picks zero row) */
  int32_t cpu_row[LANE_PAIRS];               /* the rows the CPU computes (the lane's CPU half) */
  /* entries [0..nr) fixed on init; [nr..ne) mutated during cold NVMe waves */
  const void *w[3][LANE_PAIRS]; /* an entry's gate, up, down */
  int32_t cnt[LANE_PAIRS], xrow[LANE_PAIRS];
  /* monotonic sub-expert gate+up table (only used when nr < ne) */
  const void *gu_w[2][LANE_PAIRS];
  int32_t gu_cnt[LANE_PAIRS], gu_xrow[LANE_PAIRS];
} LaneTabs;

static bool lane_h2d(void *dst, const void *src, size_t bytes)
{
  return !bytes || hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, NULL) == hipSuccess;
}

static bool lane_sync_entries(const Forward *f, uint32_t a, uint32_t z)
{
  if (!ledger_is_discrete(f->ledger) || a >= z)
    return true;
  const LaneTabs *t = (const LaneTabs *)f->lane_up;
  LaneTabs *d = (LaneTabs *)f->lane_dev;
  const size_t n = (size_t)(z - a);
  return lane_h2d(d->w[0] + a, t->w[0] + a, n * sizeof(void *)) &&
         lane_h2d(d->w[1] + a, t->w[1] + a, n * sizeof(void *)) &&
         lane_h2d(d->w[2] + a, t->w[2] + a, n * sizeof(void *)) &&
         lane_h2d(d->cnt + a, t->cnt + a, n * sizeof(int32_t)) &&
         lane_h2d(d->xrow + a, t->xrow + a, n * sizeof(int32_t));
}

static bool lane_sync_gu(const Forward *f, uint32_t a, uint32_t z)
{
  if (!ledger_is_discrete(f->ledger) || a >= z)
    return true;
  const LaneTabs *t = (const LaneTabs *)f->lane_up;
  LaneTabs *d = (LaneTabs *)f->lane_dev;
  const size_t n = (size_t)(z - a);
  return lane_h2d(d->gu_w[0] + a, t->gu_w[0] + a, n * sizeof(void *)) &&
         lane_h2d(d->gu_w[1] + a, t->gu_w[1] + a, n * sizeof(void *)) &&
         lane_h2d(d->gu_cnt + a, t->gu_cnt + a, n * sizeof(int32_t)) &&
         lane_h2d(d->gu_xrow + a, t->gu_xrow + a, n * sizeof(int32_t));
}

static bool lane_sync_init(const Forward *f, uint32_t nr, uint32_t ne)
{
  if (!ledger_is_discrete(f->ledger))
    return true;
  const LaneTabs *t = (const LaneTabs *)f->lane_up;
  LaneTabs *d = (LaneTabs *)f->lane_dev;
  if (nr == ne)
    return lane_h2d(d, t, offsetof(LaneTabs, gu_w));
  return lane_h2d(d, t, offsetof(LaneTabs, w)) && lane_sync_entries(f, 0, nr);
}

bool fwd_lane_make(Forward *f, int cpu_threads, const int *cpu_cores, char *err)
{
  if (cpu_threads < 0 || cpu_threads > CPU_LANE_THREADS_MAX)
    return osmos_fail(err, "the lane: a count of CPU threads it does not take");
  const Geometry *g = f->g;
  const uint64_t D = (uint64_t)g->n_embd, FF = (uint64_t)g->expert_ff;
  const uint64_t S = (uint64_t)f->max_tokens, K = (uint64_t)g->n_used, E = (uint64_t)g->n_experts;
  /* A6: small steps have picks < E and <= S*K, and tokens <= min(S, (E-1)/K) */
  uint64_t pairs = S * K < E ? S * K : E;
  if (!pairs)
    pairs = 1;
  if (pairs > LANE_PAIRS)
    pairs = LANE_PAIRS;
  const uint64_t rows = pairs + MV_MAX_TOKENS;
  uint64_t toks = (E > 1 && K) ? ((E - 1) / K < S ? (E - 1) / K : S) : 1;
  if (!toks)
    toks = 1;
  f->lane_pairs = (uint32_t)pairs, f->lane_rows = (uint32_t)rows;
  /* B3: lane_q/lane_qd store FF-wide hidden activations; skip int8 buffers when int8 cannot run */
  const bool want_q8 = (!f->no_int8 || cpu_threads > 0 || f->lane_threads > 0) && D % LANE_Q8_VALUES == 0 &&
                       FF % LANE_Q8_VALUES == 0;
  const bool discrete = ledger_is_discrete(f->ledger);
  if ((discrete ? (!fwd_pinned(&f->bufs, &f->lane_up, sizeof(LaneTabs)) ||
                   !fwd_alloc(&f->bufs, &f->lane_dev, sizeof(LaneTabs)))
                : (!fwd_mapped(&f->bufs, &f->lane_up, sizeof(LaneTabs)) ||
                   hipHostGetDevicePointer(&f->lane_dev, f->lane_up, 0) != hipSuccess)) ||
      !fwd_alloc(&f->bufs, &f->lane_x, rows * D * sizeof(float)) ||
      !fwd_alloc(&f->bufs, &f->lane_w, rows * sizeof(float)) ||
      (want_q8 && (!fwd_alloc(&f->bufs, &f->lane_q, rows * FF) ||
                   !fwd_alloc(&f->bufs, &f->lane_qd, rows * (FF / LANE_Q8_VALUES) * sizeof(float)) ||
                   !fwd_alloc(&f->bufs, &f->lane_xq, toks * D) ||
                   !fwd_alloc(&f->bufs, &f->lane_xqd, toks * (D / LANE_Q8_VALUES) * sizeof(float)))))
    return osmos_fail(err, "memory refused (the lane's tables)");
  if (cpu_threads && !fwd_cpu_create(f, cpu_threads, cpu_cores, err))
    return false;
  f->lane_threads = cpu_threads; /* (the order: ForwardOptions' lane, then forward_lane_mode) */
  return true;
}

bool fwd_lane_make_stage(Forward *f, char *err)
{
  Forward *root = f->root;
  if (!fwd_lane_make(f, 0, NULL, err))
    return false;
  f->lane = root->lane;
  f->lane_threads = root->lane_threads;
  if (root->cpu)
  {
    f->cpu = root->cpu;
    memcpy(f->map, root->map, sizeof f->map);
    memcpy(f->map_len, root->map_len, sizeof f->map_len);
    f->cpu_xf = root->cpu_xf, f->cpu_rw = root->cpu_rw;
    f->cpu_x = root->cpu_x, f->cpu_w = root->cpu_w;
    f->cpu_y = root->cpu_y, f->cpu_seq = root->cpu_seq, f->on_cpu = root->on_cpu;
    if (hipHostGetDevicePointer((void **)&f->cpu_y_dev, f->cpu_y, 0) != hipSuccess ||
        hipHostGetDevicePointer((void **)&f->cpu_seq_dev, f->cpu_seq, 0) != hipSuccess)
      return osmos_fail(err, "ds4: GPU %d failed mapping shared CPU lane buffers", f->device_id);
  }
  return true;
}

bool fwd_lane_q8(const Forward *f, int l)
{
  const Geometry *g = f->g;
  if (g->n_embd % LANE_Q8_VALUES != 0 || g->expert_ff % LANE_Q8_VALUES != 0)
    return false;
  const LayerWeights *L = &f->w->layer[l];
  const uint32_t gt = L->exp_gate->type, ut = L->exp_up->type, dt = L->exp_down->type;
  if (f->lane_threads)
    return lane_q8_types(gt, ut, dt);
  return f->use_q8 && q8_takes(gt) && q8_takes(ut) && q8_takes(dt);
}

void forward_lane_mode(Forward *f, bool on)
{
  if (f)
    f->lane = on;
}

void forward_reading(Forward *f, bool on)
{
  if (f)
    f->reading = on;
}

static int cmp_row(const void *a, const void *b)
{
  const int32_t *x = a, *y = b; /* (expert, pair): by expert, then pair */
  return x[0] != y[0] ? (x[0] > y[0]) - (x[0] < y[0]) : (x[1] > y[1]) - (x[1] < y[1]);
}

/* an entry's place: ready VRAM entries first (ascending count), then ready host entries (ascending count), then
   reading entries in stream (promoted guesses leading the queue), then reading entries in pool (hold-issue order) */
static uint64_t entry_key(const Membrane *mem, const LaneTabs *t, const uint32_t *unit_of, const bool *is_host,
                          uint32_t k, bool wave)
{
  if (unit_of[k] == UINT32_MAX)
    return ((uint64_t)(is_host[k] ? 1u : 0u) << 32) | (uint32_t)t->cnt[k];
  if (!wave)
    return (2ull << 32) | (uint32_t)t->cnt[k];
  const uint64_t tier = membrane_in_stream(mem, unit_of[k]) ? 2ull : 3ull;
  return (tier << 32) | unit_of[k];
}

static void swap_entry(LaneTabs *t, uint32_t *unit_of, bool *is_host, uint32_t a, uint32_t b)
{
  for (int r = 0; r < 3; r++)
  {
    const void *w = t->w[r][a];
    t->w[r][a] = t->w[r][b], t->w[r][b] = w;
  }
  const int32_t cc = t->cnt[a], xr = t->xrow[a];
  const uint32_t uu = unit_of[a];
  t->cnt[a] = t->cnt[b], t->xrow[a] = t->xrow[b], unit_of[a] = unit_of[b];
  t->cnt[b] = cc, t->xrow[b] = xr, unit_of[b] = uu;
  if (is_host)
  {
    const bool ih = is_host[a];
    is_host[a] = is_host[b], is_host[b] = ih;
  }
}

static void swap_gu(LaneTabs *t, uint32_t a, uint32_t b)
{
  for (int r = 0; r < 2; r++)
  {
    const void *w = t->gu_w[r][a];
    t->gu_w[r][a] = t->gu_w[r][b], t->gu_w[r][b] = w;
  }
  const int32_t cc = t->gu_cnt[a], xr = t->gu_xrow[a];
  t->gu_cnt[a] = t->gu_cnt[b], t->gu_xrow[a] = t->gu_xrow[b];
  t->gu_cnt[b] = cc, t->gu_xrow[b] = xr;
}

static bool entries_gu(Forward *f, int l, uint32_t picks, uint32_t a0, uint32_t z0)
{
  if (a0 == z0)
    return true;
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const LaneTabs *t = (const LaneTabs *)f->lane_up, *d = (const LaneTabs *)f->lane_dev;
  const uint32_t D = g->n_embd, FF = g->expert_ff;
  const bool fuse_h = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, D, FF, Q8_ACT_LANE);
  const Q8Experts e = {.gate_type = L->exp_gate->type, .up_type = L->exp_up->type, .down_type = L->exp_down->type,
                       .wg = d->gu_w[0] + a0, .wu = d->gu_w[1] + a0, .cnt = d->gu_cnt + a0, .xrow = d->gu_xrow + a0,
                       .xin = d->tok, .n = z0 - a0, .max_cnt = (uint32_t)t->gu_cnt[z0 - 1], .h_cnt = t->gu_cnt + a0,
                       .d = D, .ff = FF, .xq = f->lane_xq, .xqd = f->lane_xqd, .scale = b->rw, .win = d->pair,
                       .lim = g->clamp_exp[l], .ga = b->ga, .up = b->upr, .h = fuse_h ? NULL : b->hh, .h_rows = picks,
                       .hq = f->lane_q, .hqd = f->lane_qd, .y = b->ye};
  return q8_experts_gu(&e, NULL);
}

static bool entries_dn(Forward *f, int l, uint32_t a0, uint32_t z0)
{
  if (a0 == z0)
    return true;
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const LaneTabs *t = (const LaneTabs *)f->lane_up, *d = (const LaneTabs *)f->lane_dev;
  const Q8Experts e = {.down_type = L->exp_down->type, .wd = d->w[2] + a0, .cnt = d->cnt + a0, .xrow = d->xrow + a0,
                       .n = z0 - a0, .max_cnt = (uint32_t)t->cnt[z0 - 1], .h_cnt = t->cnt + a0, .d = g->n_embd,
                       .ff = g->expert_ff, .hq = f->lane_q, .hqd = f->lane_qd, .y = b->ye};
  return q8_experts_dn(&e, NULL);
}

/* entries a .. z (in ascending count: a launch a count) through gate and up and the activation, the activations
   (every row: a ready row's again the same bits), then down, their rows into ye - over int8 inputs the shared driver
   (q8_experts, by the host's counts); else F32 (each of gate and up, the activation over every row, down) */
static bool entries(Forward *f, int l, uint32_t picks, uint32_t a0, uint32_t z0, bool q8)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const LaneTabs *t = (const LaneTabs *)f->lane_up, *d = (const LaneTabs *)f->lane_dev;
  const uint32_t D = g->n_embd, FF = g->expert_ff;
  if (a0 == z0)
    return true;
  if (q8)
  {
    const bool fused = L->exp_gate->type == L->exp_up->type; /* x by token, the weight by pair: neither gathered */
    const bool fuse_h = q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, D, FF, Q8_ACT_LANE);
    const Q8Experts e = {.gate_type = L->exp_gate->type, .up_type = L->exp_up->type, .down_type = L->exp_down->type,
                         .wg = d->w[0] + a0, .wu = d->w[1] + a0, .wd = d->w[2] + a0, .cnt = d->cnt + a0,
                         .xrow = d->xrow + a0, .xin = d->tok, .n = z0 - a0, .max_cnt = (uint32_t)t->cnt[z0 - 1],
                         .h_cnt = t->cnt + a0, .d = D, .ff = FF, .xq = f->lane_xq, .xqd = f->lane_xqd,
                         .scale = fused ? b->rw : f->lane_w, .win = fused ? d->pair : NULL, .lim = g->clamp_exp[l],
                         .ga = b->ga, .up = b->upr, .h = fuse_h ? NULL : b->hh, .h_rows = picks, .hq = f->lane_q,
                         .hqd = f->lane_qd, .y = b->ye};
    return q8_experts(&e, NULL);
  }
  bool ok = true;
  for (uint32_t a = a0, z; ok && a < z0; a = z)
  {
    for (z = a + 1; z < z0 && t->cnt[z] == t->cnt[a];)
      z++;
    const uint32_t c = (uint32_t)t->cnt[a];
    ok = mv_group_tok(L->exp_gate->type, d->w[0] + a, d->cnt + a, d->xrow + a, z - a, c, FF, D, f->lane_x, D, b->ga, FF,
                      NULL) &&
         mv_group_tok(L->exp_up->type, d->w[1] + a, d->cnt + a, d->xrow + a, z - a, c, FF, D, f->lane_x, D, b->upr, FF,
                      NULL);
  }
  ok = ok && ops_swiglu_lane(b->ga, b->upr, FF, g->clamp_exp[l], f->lane_w, picks, b->hh, NULL);
  for (uint32_t a = a0, z; ok && a < z0; a = z) /* down */
  {
    for (z = a + 1; z < z0 && t->cnt[z] == t->cnt[a];)
      z++;
    ok = mv_group_tok(L->exp_down->type, d->w[2] + a, d->cnt + a, d->xrow + a, z - a, (uint32_t)t->cnt[a], D, FF, b->hh,
                      FF, b->ye, D, NULL);
  }
  return ok;
}

bool fwd_lane_experts(Forward *f, int l, const int32_t *ids, uint32_t picks, bool lookahead, char *err)
{
  const Geometry *g = f->g;
  const LayerWeights *L = &f->w->layer[l];
  Scratch *b = &f->b;
  const uint32_t D = g->n_embd, E = g->n_experts, K = g->n_used, n = f->n;
  if (picks > f->lane_pairs)
    return osmos_fail(err, "a small step of more pairs than the lane's tables");
  LaneTabs *t = (LaneTabs *)f->lane_up;
  int32_t rows[LANE_PAIRS][2];
  for (uint32_t m = 0; m < picks; m++)
    rows[m][0] = ids[m], rows[m][1] = (int32_t)m;
  qsort(rows, picks, sizeof *rows, cmp_row);
  /* an expert's rows: the CPU's (fwd_moe marked it this visit) one entry of them all, the GPU's entries of at most
     MV_MAX_TOKENS */
  uint32_t ne = 0, nc = 0, n_cpu = 0, row_of[LANE_PAIRS], unit_of[LANE_PAIRS]; /* unit_of: a reading entry's */
  bool is_host[LANE_PAIRS] = {false};
  bool on_cpu = false;
  for (uint32_t r = 0; r < picks; r++)
  {
    const int32_t m = rows[r][1];
    t->tok[r] = m / (int32_t)K, t->pair[r] = m, row_of[m] = r;
    const bool same = r && rows[r][0] == rows[r - 1][0];
    if (same && on_cpu)
    {
      f->cpu_e[nc - 1].cnt++, t->cpu_row[n_cpu++] = (int32_t)r;
      continue;
    }
    if (same && (uint32_t)t->cnt[ne - 1] < MV_MAX_TOKENS)
    {
      t->cnt[ne - 1]++;
      continue;
    }
    const uint32_t u = (uint32_t)l * E + (uint32_t)rows[r][0];
    if ((on_cpu = f->cpu && f->mem && f->on_cpu[u] == membrane_clock(f->mem)))
    {
      const void *part[POOL_PARTS];
      if (!membrane_ready(f->mem, u, part) && !fwd_cpu_parts(f, u, part))
        return osmos_fail(err, "an expert's file not one the CPU lane mapped");
      f->cpu_e[nc++] = (CpuLaneExpert){part[0], part[1], part[2], r, 1};
      t->cpu_row[n_cpu++] = (int32_t)r;
      continue;
    }
    /* in GPU memory now (Tier-0 VRAM or Tier-1 pinned RAM): its pointers; else still reading */
    const void *ex[POOL_PARTS] = {NULL, NULL, NULL};
    const bool in_vram = fwd_vram_ready(f, u, ex);
    const bool ready = in_vram || (f->mem && membrane_ready(f->mem, u, ex));
    t->w[0][ne] = ex[0], t->w[1][ne] = ex[1], t->w[2][ne] = ex[2];
    unit_of[ne] = ready ? UINT32_MAX : u;
    is_host[ne] = !in_vram;
    t->cnt[ne] = 1, t->xrow[ne] = (int32_t)r, ne++;
  }
  for (uint32_t i = 0; i < n; i++) /* a token's rows: its pairs' in ascending expert id (rows ascend by expert) */
  {
    uint32_t k0 = i * K;
    int32_t r[OPS_MAX_TOPK];
    for (uint32_t k = 0; k < K; k++)
      r[k] = (int32_t)row_of[k0 + k];
    for (uint32_t a = 1; a < K; a++) /* (K is a few: insertion) */
      for (uint32_t c = a; c > 0 && r[c] < r[c - 1]; c--)
      {
        const int32_t s = r[c];
        r[c] = r[c - 1], r[c - 1] = s;
      }
    memcpy(&t->order[k0], r, K * sizeof *r);
    if (lookahead)
      for (uint32_t k = 0; k < K; k++)
        t->look_order[k0 + k] = f->look_in_pool[rows[r[k]][0]] ? r[k] : (int32_t)picks;
  }
  const bool q8 = fwd_lane_q8(f, l);
  const bool fused = q8 && L->exp_gate->type == L->exp_up->type;
  const bool wave = fused;
  /* the entries in GPU memory first (VRAM, then ready host), then the reading ones; ready entries in ascending count,
     reading entries either in completion order (stream guesses first, then hold-issue order) or ascending count */
  for (uint32_t a = 1; a < ne; a++)
    for (uint32_t c = a; c > 0 && entry_key(f->mem, t, unit_of, is_host, c, wave) <
                                      entry_key(f->mem, t, unit_of, is_host, c - 1, wave);
         c--)
      swap_entry(t, unit_of, is_host, c, c - 1);
  uint32_t nv = 0, nr = 0; /* ready VRAM: 0 .. nv; ready host: nv .. nr; reading: nr .. ne */
  while (nv < ne && unit_of[nv] == UINT32_MAX && !is_host[nv])
    nv++;
  nr = nv;
  while (nr < ne && unit_of[nr] == UINT32_MAX)
    nr++;
  /* the CPU's experts given first: its threads run while the GPU runs the others */
  if (nc && !fwd_cpu_submit(f, l, picks, nc, t->tok, t->pair, err))
    return false;
  const LaneTabs *d = (const LaneTabs *)f->lane_dev;
  const bool use_stage = ledger_is_discrete(f->ledger) && f->stage_ring.slab_bytes > 0;
  const Ds4StageLaneJob sjob = {
      .gate_type = L->exp_gate->type,
      .up_type = L->exp_up->type,
      .down_type = L->exp_down->type,
      .D = D,
      .FF = g->expert_ff,
      .picks = picks,
      .g_bytes = L->exp_gate->bytes / E,
      .u_bytes = L->exp_up->bytes / E,
      .d_bytes = L->exp_down->bytes / E,
      .clamp = g->clamp_exp[l],
      .q8 = q8,
      .fused = fused,
      .fuse_h = q8 && q8_experts_round_fused(L->exp_gate->type, L->exp_up->type, D, g->expert_ff, Q8_ACT_LANE),
      .xin = d->tok,
      .win = fused ? d->pair : NULL,
      .scale = fused ? b->rw : f->lane_w,
      .lane_x = f->lane_x,
      .lane_w = f->lane_w,
      .xq = f->lane_xq,
      .hq = f->lane_q,
      .xqd = f->lane_xqd,
      .hqd = f->lane_qd,
      .ga = b->ga,
      .upr = b->upr,
      .hh = b->hh,
      .ye = b->ye,
  };
  /* the experts over int8 inputs (q8.h: the IQ types), else the F32 matvec; either way a token's rows its own. over
     int8, each token's input rounded once and read by token (no copy a pair); the weights gathered for the unfused
     activation alone. the F32 matvec reads its rows gathered */
  bool ok = lane_sync_init(f, use_stage ? nv : nr, ne) &&
            (q8 ? f->xf_q8 || q8_round(b->xf, n, D, D, f->lane_xq, f->lane_xqd, NULL)
                : ops_gather_rows(f->lane_x, b->xf, d->tok, picks, D, NULL)) &&
            (fused || ops_gather_rows(f->lane_w, b->rw, d->pair, picks, 1, NULL));
  if (use_stage)
    ok = ok && entries(f, l, picks, 0, nv, q8) &&
         ds4_stage_ring_lane(&f->stage_ring, &sjob, DS4_STAGE_LANE_FULL, t->w[0] + nv, t->w[1] + nv, t->w[2] + nv,
                             t->cnt + nv, t->xrow + nv, nr - nv, err);
  else
    ok = ok && entries(f, l, picks, 0, nr, q8); /* the ready ones, then the reading ones as their reads end */
  const Forward *root = f->root ? f->root : f;
  bool cpu_copied = false;
  if (wave)
  {
    /* stall-time GPU lookahead: runs while GPU would otherwise sit idle waiting 5-12 ms on >= 2 cold NVMe reads. on
       discrete GPUs, pull Tier-1 pinned-RAM CPU rows (~0.4 ms) into b->ye first so lookahead sees both Tier-0 VRAM and
       Tier-1 RAM experts (~65% completeness) with zero timing dependence; its layer l+1 guesses issue at one fixed
       point - after it, before the wave loop - never at a time the GPU's pace picks */
    if (ok && lookahead)
    {
      if (nc)
      {
        ok = ops_wait(f->cpu_seq_dev, root->cpu_value, NULL) &&
             ops_copy_rows(b->ye, f->cpu_y_dev, d->cpu_row, n_cpu, D, NULL);
        cpu_copied = true;
      }
      ok = ok && fwd_lookahead_queue(f, l, picks, d->look_order) && fwd_wait(f, f->look_ev);
      if (ok)
        fwd_guess_want_from(f, l, f->r_guess_look, DS4_LOOKAHEAD_K);
    }
    /* sub-expert streaming + out-of-order wave launches: launch gate+up as soon as parts 0+1 land while part 2 (down)
       is still reading, and launch down (or full gu+dn) as soon as any cold expert finishes reading */
    bool gu_done[LANE_PAIRS] = {false};
    uint32_t gu_pos = 0;
    for (uint32_t k = nr; ok && k < ne;)
    {
      if (!membrane_pump(f->mem, err))
        return false;
      uint32_t z = k;
      for (uint32_t j = k; j < ne; j++)
      {
        const void *jx[POOL_PARTS];
        if (membrane_ready(f->mem, unit_of[j], jx))
        {
          t->w[0][j] = jx[0], t->w[1][j] = jx[1], t->w[2][j] = jx[2];
          if (j != z)
          {
            swap_entry(t, unit_of, NULL, z, j);
            const bool gtmp = gu_done[z];
            gu_done[z] = gu_done[j], gu_done[j] = gtmp;
          }
          z++;
        }
      }
      if (z > k)
      {
        uint32_t mid = k;
        for (uint32_t j = k; j < z; j++)
          if (gu_done[j])
          {
            if (j != mid)
            {
              swap_entry(t, unit_of, NULL, mid, j);
              const bool gtmp = gu_done[mid];
              gu_done[mid] = gu_done[j], gu_done[j] = gtmp;
            }
            mid++;
          }
        for (uint32_t a = k + 1; a < mid; a++)
          for (uint32_t c = a; c > k && t->cnt[c] < t->cnt[c - 1]; c--)
            swap_entry(t, unit_of, NULL, c, c - 1);
        for (uint32_t a = mid + 1; a < z; a++)
          for (uint32_t c = a; c > mid && t->cnt[c] < t->cnt[c - 1]; c--)
            swap_entry(t, unit_of, NULL, c, c - 1);
        if (use_stage)
          ok = ds4_stage_ring_lane(&f->stage_ring, &sjob, DS4_STAGE_LANE_DN, NULL, NULL, t->w[2] + k, t->cnt + k,
                                   t->xrow + k, mid - k, err) &&
               ds4_stage_ring_lane(&f->stage_ring, &sjob, DS4_STAGE_LANE_FULL, t->w[0] + mid, t->w[1] + mid,
                                   t->w[2] + mid, t->cnt + mid, t->xrow + mid, z - mid, err);
        else
          ok = lane_sync_entries(f, k, z) && entries_dn(f, l, k, mid) && entries(f, l, picks, mid, z, q8);
        k = z;
        continue;
      }
      const uint32_t gu0 = gu_pos;
      for (uint32_t j = k; j < ne; j++)
      {
        const void *jx[POOL_PARTS];
        if (!gu_done[j] && membrane_parts_ready(f->mem, unit_of[j], 0x3u, jx))
        {
          t->gu_w[0][gu_pos] = jx[0], t->gu_w[1][gu_pos] = jx[1];
          t->gu_cnt[gu_pos] = t->cnt[j], t->gu_xrow[gu_pos] = t->xrow[j];
          gu_done[j] = true, gu_pos++;
        }
      }
      if (gu_pos > gu0)
      {
        for (uint32_t a = gu0 + 1; a < gu_pos; a++)
          for (uint32_t c = a; c > gu0 && t->gu_cnt[c] < t->gu_cnt[c - 1]; c--)
            swap_gu(t, c, c - 1);
        if (use_stage)
          ok = ds4_stage_ring_lane(&f->stage_ring, &sjob, DS4_STAGE_LANE_GU, t->gu_w[0] + gu0, t->gu_w[1] + gu0, NULL,
                                   t->gu_cnt + gu0, t->gu_xrow + gu0, gu_pos - gu0, err);
        else
          ok = lane_sync_gu(f, gu0, gu_pos) && entries_gu(f, l, picks, gu0, gu_pos);
        continue;
      }
      /* a unit neither in memory nor reading (its read failed): refused with the cause before any blocking wait -
         with no read left in flight nothing would wake it */
      for (uint32_t j = k; j < ne; j++)
      {
        const void *jx[POOL_PARTS];
        if (!membrane_ready(f->mem, unit_of[j], jx) && !membrane_reading(f->mem, unit_of[j]) &&
            !membrane_wait(f->mem, unit_of[j], jx, err))
          return false;
      }
      if (!membrane_pump_wait(f->mem, unit_of[k], err))
        return false;
    }
  }
  else
  {
    for (uint32_t k = nr; ok && k < ne; k++)
    {
      const void *ex[POOL_PARTS];
      if (!membrane_wait(f->mem, unit_of[k], ex, err)) /* (its err set) */
        return false;
      t->w[0][k] = ex[0], t->w[1][k] = ex[1], t->w[2][k] = ex[2];
    }
    if (use_stage)
      ok = ok && ds4_stage_ring_lane(&f->stage_ring, &sjob, DS4_STAGE_LANE_FULL, t->w[0] + nr, t->w[1] + nr,
                                     t->w[2] + nr, t->cnt + nr, t->xrow + nr, ne - nr, err);
    else
      ok = ok && lane_sync_entries(f, nr, ne) && entries(f, l, picks, nr, ne, q8);
  }
  /* the CPU's rows: the stream waits for their post, then takes them into ye beside the GPU's (already done if
     discrete stall-time lookahead pulled them before the cold NVMe wave loop) */
  ok = ok && (!nc || cpu_copied || (ops_wait(f->cpu_seq_dev, root->cpu_value, NULL) &&
                                    ops_copy_rows(b->ye, f->cpu_y_dev, d->cpu_row, n_cpu, D, NULL)));
  ok = ok && ops_gather_sum_add(b->moe, b->ye, d->order, K, n, D, b->sye, NULL);
  return ok || ((err && *err) ? false : osmos_fail(err, "a GPU call failed (the lane's experts)"));
}
