#ifndef OSMOS_RUN_DRAFT_H
#define OSMOS_RUN_DRAFT_H
/* shared speculative-drafting helpers (one shape across every drafter family: DS4, Hy4, Ink2, Q4x/LFM3 DFlash,
   Q4x MTP) */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#define DRAFT_RANK_MAX_LANES 64

/* confidence gate for the next draft token: updates *cum and returns true iff p >= conf_min and (*cum * p) >= cum_min.
   negated >= fails closed on NaN (either p, *cum, conf_min or cum_min) rather than silently accepting NaN drafts */
static inline bool draft_accept(float p, float conf_min, float cum_min, float *cum)
{
  const float next = *cum * p;
  if (!(p >= conf_min && next >= cum_min))
    return false;
  *cum = next;
  return true;
}

/* a round's depth by its expected tokens per unit of time (Talus's cost-table depth: nsbradley88/talus-public, MIT,
   talus-spec's costdepth.rs): a round of k drafts from h head steps costs c = 1 + row * k + step * h (a one-token step
   the unit; each verified draft's row `row` more, each head step `step`) and emits e = 1 + P_1 + ... + P_k tokens on
   average, P_j the product of the first j drafts' confidences, each raised to gamma (the head's calibration). a draft is
   kept while it raises e / c, its head step already paid (draft_depth_keep); the head steps again while one more draft
   as confident as the last would raise it, its row and its step paid (draft_depth_more). a confidence outside [0, 1]
   or NaN fails closed: the draft refused. a pure function of the confidences: the same drafts every run */
typedef struct DraftDepth
{
  float row, step, gamma;
} DraftDepth;

typedef struct DraftRound
{
  float e, p, c; /* the expected tokens, the last kept draft's P_j, the round's cost */
} DraftRound;

static inline DraftRound draft_round_start(void) { return (DraftRound){1.0f, 1.0f, 1.0f}; }

static inline bool draft_depth_keep(const DraftDepth *d, float conf, DraftRound *r)
{
  r->c += d->step;
  if (!(conf >= 0.0f && conf <= 1.0f))
    return false;
  const float p = r->p * powf(conf, d->gamma);
  if (!((r->e + p) * r->c > r->e * (r->c + d->row)))
    return false;
  r->e += p, r->p = p, r->c += d->row;
  return true;
}

static inline bool draft_depth_more(const DraftDepth *d, float conf, const DraftRound *r)
{
  if (!(conf >= 0.0f && conf <= 1.0f))
    return false;
  const float p = r->p * powf(conf, d->gamma);
  return (r->e + p) * r->c > r->e * (r->c + d->row + d->step);
}

/* deterministic confidence-ranked multi-lane draft budget allocation:
   selects up to `budget` total drafts across n lanes (<= DRAFT_RANK_MAX_LANES), each with avail[j] candidate drafts
   capped at cap[j] and per-token confidences conf[j * stride + d]. repeatedly picks the next prefix token (j, out[j])
   with highest cumulative confidence prod_{t<=d} conf[j * stride + t]; ties break deterministically by smaller depth,
   then smaller lane index. NaN or out-of-[0,1] confidences fail closed for that lane's suffix. */
static inline uint32_t draft_rank_alloc(uint32_t n, const int *avail, const int *cap, const float *conf,
                                        uint32_t stride, uint32_t budget, int *out)
{
  if (!n || !out)
    return 0;
  for (uint32_t j = 0; j < n; j++)
    out[j] = 0;
  if (!budget || !avail || !cap || !conf || n > DRAFT_RANK_MAX_LANES)
    return 0;
  int lim[DRAFT_RANK_MAX_LANES];
  float cum[DRAFT_RANK_MAX_LANES];
  for (uint32_t j = 0; j < n; j++)
  {
    int l = avail[j] < cap[j] ? avail[j] : cap[j];
    if (l < 0)
      l = 0;
    if ((uint32_t)l > stride)
      l = (int)stride;
    lim[j] = l;
    cum[j] = 1.0f;
  }
  uint32_t total = 0;
  while (total < budget)
  {
    int best = -1;
    float best_cum = -1.0f;
    for (uint32_t j = 0; j < n; j++)
    {
      const int d = out[j];
      if (d >= lim[j])
        continue;
      const float p = conf[(uint64_t)j * stride + (uint32_t)d];
      const float c = cum[j] * p;
      if (!(p >= 0.0f && p <= 1.0f && c >= 0.0f))
      {
        lim[j] = d; /* fail closed on NaN or out-of-range probability */
        continue;
      }
      if (best < 0 || c > best_cum || (c == best_cum && d < out[best]))
        best = (int)j, best_cum = c;
    }
    if (best < 0)
      break;
    cum[best] = best_cum;
    out[best]++;
    total++;
  }
  return total;
}

/* deterministic multi-lane cumulative confidence floor (zero timing dependence, S=1 unchanged):
   as active lanes grow, baseline throughput R rises so marginal break-even probability p* = R * dT rises.
   measured peaks (real A1 prompts, seed 1):
   - whole (resident MoE): Q4x S=8 peaks at 0.30 (110.8 vs 108.9 at 0.10, 108.8 at 0.40); Hy4 (0.45) and
     Ink2 Mini (0.50) family floors already sit above 0.30.
   - streamed (!whole, 7 GB/s SSD): rejected drafts trigger cold SSD expert reads; DS4 S=2 peaks at 0.55
     (35.8 vs 33.9 at 0.10, 35.3 at 0.70), DS4 S=8 peaks at 0.70 (56.9 vs 48.8 at 0.10, 56.4 at 0.60),
     Ink2 Small S=4 improves through 0.70 (21.8 vs 21.4 at 0.50). */
static inline float draft_lane_cum_min(uint32_t lanes, bool whole, float base)
{
  if (lanes <= 1)
    return base;
  const float floor_ = whole ? 0.30f : (lanes < 4 ? 0.55f : 0.70f);
  return floor_ > base ? floor_ : base;
}

#endif
