#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "osmos/m5/forward.h"
#include "osmos/q4x/forward.h"
#include "osmos/run/draft.h"

static void check(bool ok, const char *what)
{
  if (!ok)
  {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
  }
}

int main(void)
{
  printf("[test_draft] start\n");
  float cum = 1.0f;
  check(draft_accept(0.8f, 0.5f, 0.5f, &cum) && fabsf(cum - 0.8f) < 1e-6f, "accept first token");
  check(draft_accept(0.7f, 0.5f, 0.5f, &cum) && fabsf(cum - 0.56f) < 1e-6f, "accept second token");
  check(!draft_accept(0.8f, 0.5f, 0.5f, &cum) && fabsf(cum - 0.56f) < 1e-6f, "reject when cumulative drops below floor");

  cum = 1.0f;
  check(!draft_accept(0.49f, 0.5f, 0.1f, &cum) && cum == 1.0f, "reject when per-token conf below floor");
  check(draft_accept(0.5f, 0.5f, 0.5f, &cum) && cum == 0.5f, "accept exact boundary");

  /* NaN and -Inf must fail closed */
  cum = 1.0f;
  check(!draft_accept(NAN, 0.5f, 0.5f, &cum) && cum == 1.0f, "reject NaN p");
  check(!draft_accept(0.9f, NAN, 0.5f, &cum) && cum == 1.0f, "reject NaN conf_min");
  check(!draft_accept(0.9f, 0.5f, NAN, &cum) && cum == 1.0f, "reject NaN cum_min");
  check(!draft_accept(-INFINITY, 0.5f, 0.5f, &cum) && cum == 1.0f, "reject -Inf p");
  cum = NAN;
  check(!draft_accept(0.9f, 0.5f, 0.5f, &cum), "reject NaN cum");

  /* draft_rank_alloc: S=1 passthrough */
  {
    const int avail[1] = {4}, cap[1] = {4};
    const float conf[4] = {0.9f, 0.8f, 0.7f, 0.6f};
    int out[1] = {-1};
    const uint32_t tot = draft_rank_alloc(1, avail, cap, conf, 4, 15, out);
    check(tot == 4 && out[0] == 4, "S=1 passthrough");
  }

  /* draft_rank_alloc: confidence-ranked across 4 lanes under tight budget (no lane-0 starvation) */
  {
    const int avail[4] = {3, 2, 2, 1}, cap[4] = {3, 2, 2, 1};
    /* lane 0: 0.90, 0.72, 0.504
       lane 1: 0.95, 0.57
       lane 2: 0.85, 0.7225
       lane 3: 0.50
       top 5: (1,0)=0.95, (0,0)=0.90, (2,0)=0.85, (2,1)=0.7225, (0,1)=0.72 -> [2, 1, 2, 0] */
    const float conf[4 * 4] = {
        0.90f, 0.80f, 0.70f, 0.0f,
        0.95f, 0.60f, 0.0f,  0.0f,
        0.85f, 0.85f, 0.0f,  0.0f,
        0.50f, 0.0f,  0.0f,  0.0f,
    };
    int out[4] = {0};
    const uint32_t tot = draft_rank_alloc(4, avail, cap, conf, 4, 5, out);
    check(tot == 5 && out[0] == 2 && out[1] == 1 && out[2] == 2 && out[3] == 0, "confidence-ranked top-5");
  }

  /* draft_rank_alloc: deterministic tie-breaking (smaller depth first, then smaller lane) */
  {
    const int avail[3] = {2, 2, 2}, cap[3] = {2, 2, 2};
    const float conf[3 * 2] = {0.8f, 1.0f, 0.8f, 1.0f, 0.8f, 1.0f};
    /* all depths have cum=0.8: depth 0 across lanes 0,1,2 before depth 1 of lane 0 */
    int out[3] = {0};
    const uint32_t tot = draft_rank_alloc(3, avail, cap, conf, 2, 4, out);
    check(tot == 4 && out[0] == 2 && out[1] == 1 && out[2] == 1, "tie-break breadth-first then lane order");
  }

  /* draft_rank_alloc: per-lane cap respected and NaN/out-of-range fails closed */
  {
    const int avail[3] = {3, 3, 2}, cap[3] = {1, 3, 2};
    const float conf[3 * 3] = {
        0.99f, 0.99f, 0.99f,
        0.90f, NAN,   0.99f,
        1.50f, 0.95f, 0.0f,
    };
    int out[3] = {0};
    const uint32_t tot = draft_rank_alloc(3, avail, cap, conf, 3, 6, out);
    check(tot == 2 && out[0] == 1 && out[1] == 1 && out[2] == 0, "cap respected and NaN/>1 fail closed");
  }

  /* draft_rank_alloc: budget=0 and n=0 edge cases */
  {
    const int avail[2] = {2, 2}, cap[2] = {2, 2};
    const float conf[4] = {0.9f, 0.8f, 0.9f, 0.8f};
    int out[2] = {9, 9};
    check(draft_rank_alloc(2, avail, cap, conf, 2, 0, out) == 0 && out[0] == 0 && out[1] == 0, "budget 0");
    check(draft_rank_alloc(0, NULL, NULL, NULL, 0, 5, NULL) == 0, "n 0");
  }

  /* draft_lane_cum_min: S=1 untouched when whole or near-resident (>=0.50), raised to 0.45 under heavy NVMe
     streaming (<0.50); fail-safe on <=0 or NaN; whole vs streamed multi-lane floors and base floor respected */
  check(fabsf(draft_lane_cum_min(1, true, 1.0f, 0.1f) - 0.1f) < 1e-6f, "S=1 whole passthrough");
  check(fabsf(draft_lane_cum_min(1, false, 0.85f, 0.1f) - 0.1f) < 1e-6f, "S=1 near-resident (0.85) passthrough");
  check(fabsf(draft_lane_cum_min(1, false, 0.68f, 0.1f) - 0.1f) < 1e-6f, "S=1 moderate streaming (0.68) passthrough");
  check(fabsf(draft_lane_cum_min(1, false, 0.50f, 0.1f) - 0.1f) < 1e-6f, "S=1 boundary (0.50) passthrough");
  check(fabsf(draft_lane_cum_min(1, false, 0.49f, 0.1f) - 0.45f) < 1e-6f, "S=1 heavy streaming (0.49) floor 0.45");
  check(fabsf(draft_lane_cum_min(1, false, 0.33f, 0.1f) - 0.45f) < 1e-6f, "S=1 heavy streaming (0.33) floor 0.45");
  check(fabsf(draft_lane_cum_min(1, false, 0.33f, 0.60f) - 0.60f) < 1e-6f, "S=1 heavy streaming preserves higher base");
  check(fabsf(draft_lane_cum_min(1, false, 0.0f, 0.1f) - 0.1f) < 1e-6f, "S=1 zero residency fails safe to base");
  check(fabsf(draft_lane_cum_min(1, false, -0.5f, 0.1f) - 0.1f) < 1e-6f, "S=1 negative residency fails safe to base");
  check(fabsf(draft_lane_cum_min(1, false, NAN, 0.1f) - 0.1f) < 1e-6f, "S=1 NaN residency fails safe to base");
  check(fabsf(draft_lane_cum_min(2, true, 1.0f, 0.1f) - 0.30f) < 1e-6f, "S=2 whole floor 0.30");
  check(fabsf(draft_lane_cum_min(8, true, 1.0f, 0.1f) - 0.30f) < 1e-6f, "S=8 whole floor 0.30");
  check(fabsf(draft_lane_cum_min(8, true, 1.0f, 0.5f) - 0.50f) < 1e-6f, "higher base preserved");
  check(fabsf(draft_lane_cum_min(2, false, 0.33f, 0.1f) - 0.55f) < 1e-6f, "S=2 streamed floor 0.55");
  check(fabsf(draft_lane_cum_min(4, false, 0.33f, 0.1f) - 0.70f) < 1e-6f, "S=4 streamed floor 0.70");
  check(fabsf(draft_lane_cum_min(8, false, 0.85f, 0.1f) - 0.70f) < 1e-6f, "S=8 streamed floor 0.70");
  /* draft_lane_cum_min_for: B>=15 whole WMMA tile floor — APU (!discrete): S=1 (0.0), S=2..4 (0.001), S=5..8 (0.30),
     S>=9 (0.15); discrete GPU: S=1 (0.0), S=2 (0.001), S=3..8 (0.30), S>=9 (0.15) */
  check(fabsf(draft_lane_cum_min_for(1, 15, true, false, 1.0f, 0.1f) - 0.0f) < 1e-6f, "B=15 whole APU S=1 -> 0.0");
  check(fabsf(draft_lane_cum_min_for(2, 15, true, false, 1.0f, 0.1f) - 0.001f) < 1e-6f, "B=15 whole APU S=2 -> 0.001");
  check(fabsf(draft_lane_cum_min_for(3, 15, true, false, 1.0f, 0.1f) - 0.001f) < 1e-6f, "B=15 whole APU S=3 -> 0.001");
  check(fabsf(draft_lane_cum_min_for(4, 15, true, false, 1.0f, 0.1f) - 0.001f) < 1e-6f, "B=15 whole APU S=4 -> 0.001");
  check(fabsf(draft_lane_cum_min_for(5, 15, true, false, 1.0f, 0.1f) - 0.30f) < 1e-6f, "B=15 whole APU S=5 -> 0.30");
  check(fabsf(draft_lane_cum_min_for(8, 15, true, false, 1.0f, 0.1f) - 0.30f) < 1e-6f, "B=15 whole APU S=8 -> 0.30");
  check(fabsf(draft_lane_cum_min_for(9, 15, true, false, 1.0f, 0.1f) - 0.15f) < 1e-6f, "B=15 whole APU S=9 -> 0.15");
  check(fabsf(draft_lane_cum_min_for(16, 15, true, false, 1.0f, 0.1f) - 0.15f) < 1e-6f, "B=15 whole APU S=16 -> 0.15");
  check(fabsf(draft_lane_cum_min_for(1, 15, true, true, 1.0f, 0.1f) - 0.0f) < 1e-6f, "B=15 whole discrete S=1 -> 0.0");
  check(fabsf(draft_lane_cum_min_for(2, 15, true, true, 1.0f, 0.1f) - 0.001f) < 1e-6f, "B=15 whole discrete S=2 -> 0.001");
  check(fabsf(draft_lane_cum_min_for(3, 15, true, true, 1.0f, 0.1f) - 0.30f) < 1e-6f, "B=15 whole discrete S=3 -> 0.30");
  check(fabsf(draft_lane_cum_min_for(4, 15, true, true, 1.0f, 0.1f) - 0.30f) < 1e-6f, "B=15 whole discrete S=4 -> 0.30");
  check(fabsf(draft_lane_cum_min_for(8, 15, true, true, 1.0f, 0.1f) - 0.30f) < 1e-6f, "B=15 whole discrete S=8 -> 0.30");
  check(fabsf(draft_lane_cum_min_for(9, 15, true, true, 1.0f, 0.1f) - 0.15f) < 1e-6f, "B=15 whole discrete S=9 -> 0.15");
  check(fabsf(draft_lane_cum_min_for(16, 15, true, true, 1.0f, 0.1f) - 0.15f) < 1e-6f, "B=15 whole discrete S=16 -> 0.15");
  check(fabsf(draft_lane_cum_min_for(1, 15, false, false, 0.33f, 0.1f) - 0.45f) < 1e-6f, "B=15 streamed S=1 -> 0.45");
  check(fabsf(draft_lane_cum_min_for(2, 8, true, false, 1.0f, 0.1f) - 0.30f) < 1e-6f, "B=8 whole S=2 -> 0.30");

  /* draft_depth_keep: the first draft kept iff its P raises e / c past the row it costs (e 1, c 1 + step: P > row / c);
     its step counted kept or not */
  {
    const DraftDepth d = {0.25f, 0.25f, 1.0f};
    DraftRound r = draft_round_start();
    check(!draft_depth_keep(&d, 0.1f, &r) && r.e == 1.0f && r.c == 1.25f, "under break-even refused, its step paid");
    r = draft_round_start();
    check(draft_depth_keep(&d, 0.25f, &r) && r.e == 1.25f && r.p == 0.25f && r.c == 1.5f, "past break-even kept");
    /* a second as confident: P 0.0625, c 1.75 -> (1.3125) 1.75 against 1.25 * 2.0: refused */
    check(!draft_depth_keep(&d, 0.25f, &r) && r.e == 1.25f && r.c == 1.75f, "the product decides the next");
    const DraftDepth g = {0.25f, 0.0f, 2.0f};
    r = draft_round_start();
    check(!draft_depth_keep(&g, 0.5f, &r), "calibrated: 0.5 ^ 2 = 0.25 is break-even, not past it (ties stop)");
  }
  /* draft_depth_keep, draft_depth_more: NaN or out-of-range confidences fail closed */
  {
    const DraftDepth d = {0.1f, 0.05f, 1.5f};
    const float bad[] = {NAN, -0.1f, 1.5f, INFINITY, -INFINITY};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
    {
      DraftRound r = draft_round_start();
      check(!draft_depth_keep(&d, bad[i], &r) && r.e == 1.0f && r.p == 1.0f, "a bad confidence refused");
    }
    DraftRound r = draft_round_start();
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++)
      check(!draft_depth_more(&d, bad[i], &r), "no more drafts after a bad confidence");
  }
  /* draft_depth_more: a certain head drafts on when a row and a step cost less than a token; never past break-even */
  {
    const DraftDepth d = {0.2f, 0.1f, 1.0f};
    DraftRound r = draft_round_start();
    check(draft_depth_keep(&d, 1.0f, &r) && draft_depth_more(&d, 1.0f, &r), "certain drafts go on");
    check(!draft_depth_more(&d, 0.0f, &r), "a draft that cannot be taken is never asked for");
  }
  /* property: with free head steps the kept prefix is the argmax of e / c over every prefix (ties the shorter) -
     P_j never rises, so e / c rises then falls and a greedy stop is the best */
  {
    uint64_t x = 88172645463325252ull;
    for (int t = 0; t < 20000; t++)
    {
      float c[8];
      for (int j = 0; j < 8; j++)
      {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        c[j] = (float)(x >> 40) / (float)(1ull << 24);
      }
      x ^= x << 13, x ^= x >> 7, x ^= x << 17;
      const DraftDepth d = {0.02f + 0.3f * (float)(x >> 40) / (float)(1ull << 24), 0.0f, t % 2 ? 1.5f : 1.0f};
      DraftRound r = draft_round_start();
      int kept = 0;
      while (kept < 8 && draft_depth_keep(&d, c[kept], &r))
        kept++;
      float e = 1.0f, p = 1.0f, best = 1.0f;
      int arg = 0;
      for (int k = 1; k <= 8; k++)
      {
        p *= powf(c[k - 1], d.gamma), e += p;
        if (e / (1.0f + d.row * (float)k) > best * (1.0f + 1e-5f))
          best = e / (1.0f + d.row * (float)k), arg = k;
      }
      if (kept != arg && fabsf(best - r.e / r.c) > 1e-5f * best)
      {
        fprintf(stderr, "case %d: kept %d, argmax %d\n", t, kept, arg);
        check(false, "the kept prefix the argmax of e / c");
      }
    }
  }

  /* draft_margin_prob + draft_round_start_at: monotonic in cval and margin, clamps +Inf margin, fails closed on NaN/neg */
  {
    const float p_lo = draft_margin_prob(0.0f, 0.1f, 0.6607f, 0.4208f, -0.8429f);
    const float p_hi = draft_margin_prob(0.0f, 6.0f, 0.6607f, 0.4208f, -0.8429f);
    const float p_inf = draft_margin_prob(0.0f, INFINITY, 0.6607f, 0.4208f, -0.8429f);
    const float p_12 = draft_margin_prob(0.0f, 12.0f, 0.6607f, 0.4208f, -0.8429f);
    check(p_lo > 0.0f && p_lo < 0.5f && p_hi > 0.8f && p_hi < 1.0f, "margin shifts calibrated prob monotonically");
    check(fabsf(p_inf - p_12) < 1e-6f, "+Inf margin clamps to 12");
    check(isnan(draft_margin_prob(NAN, 2.0f, 0.66f, 0.42f, -0.84f)), "NaN cval fails closed");
    check(isnan(draft_margin_prob(1.0f, NAN, 0.66f, 0.42f, -0.84f)), "NaN margin fails closed");
    check(isnan(draft_margin_prob(1.0f, -0.1f, 0.66f, 0.42f, -0.84f)), "negative margin fails closed");
    /* base_cost = 1.10, row = 0.42 -> k=1 break-even is 0.42 / 1.10 = 0.3818 */
    const DraftDepth dd = {0.42f, 0.0f, 1.0f};
    DraftRound r = draft_round_start_at(1.10f);
    check(!draft_depth_keep(&dd, 0.38f, &r), "under base_cost break-even refused");
    r = draft_round_start_at(1.10f);
    check(draft_depth_keep(&dd, 0.39f, &r), "over base_cost break-even kept");
    check(draft_round_start_at(0.0f).c == 1.0f && draft_round_start_at(NAN).c == 1.0f, "invalid base_cost falls back to 1");
  }

  /* draft_ds4_depth: active only under heavy streaming (< 0.65), monotonic in streaming pressure */
  {
    float bc_hi = 0.0f, bc_mid = 0.0f, bc_lo = 0.0f;
    DraftDepth d_hi = {0}, d_mid = {0}, d_lo = {0};
    check(!draft_ds4_depth(true, 1.0f, &bc_hi, &d_hi), "whole DS4 skips depth pruning");
    check(!draft_ds4_depth(false, 0.85f, &bc_hi, &d_hi), "near-resident (0.85) skips depth pruning");
    check(!draft_ds4_depth(false, 0.65f, &bc_hi, &d_hi), "boundary (0.65) skips depth pruning");
    check(!draft_ds4_depth(false, 0.0f, &bc_hi, &d_hi), "zero residency skips depth pruning");
    check(!draft_ds4_depth(false, NAN, &bc_hi, &d_hi), "NaN residency skips depth pruning");
    check(draft_ds4_depth(false, 0.60f, &bc_hi, &d_hi), "0.60 activates DS4 depth");
    check(draft_ds4_depth(false, 0.50f, &bc_mid, &d_mid), "0.50 activates DS4 depth");
    check(draft_ds4_depth(false, 0.34f, &bc_lo, &d_lo), "0.34 activates DS4 depth");
    check(d_hi.row < d_mid.row && d_mid.row < d_lo.row, "row cost rises monotonically as residency drops");
    check(fabsf(d_lo.row - 0.55f) < 1e-6f && fabsf(bc_lo - 1.06f) < 1e-6f, "heavy streaming <=0.35 clamps");
    check(fabsf(d_mid.row - 0.40f) < 1e-5f && fabsf(bc_mid - 1.09f) < 1e-5f, "0.50 interpolates midpoint");
    check(d_mid.gamma == 1.0f && d_lo.gamma == 1.0f && d_lo.step == 0.0f, "DS4 depth step=0 gamma=1");
  }

  /* m5_mtp_depth_costs: APU (gfx1151) vs discrete GPU (Blackwell sm_120 1-GPU, multi-GPU, and CPU-offload) curves */
  {
    float row = 0.0f, step = 0.0f;
    /* APU paths stay exact gfx1151 values (even if cpu_offload is set, only discrete GPUs take offload curve) */
    m5_mtp_depth_costs(1u, false, 1u, false, false, false, &row, &step);
    check(fabsf(row - 0.09f) < 1e-6f && fabsf(step - 0.046f) < 1e-6f, "M5 APU BF16 S=1");
    m5_mtp_depth_costs(1u, false, 1u, false, true, false, &row, &step);
    check(fabsf(row - 0.12f) < 1e-6f && fabsf(step - 0.040f) < 1e-6f, "M5 APU Q8 S=1");
    m5_mtp_depth_costs(8u, false, 1u, false, true, true, &row, &step);
    check(fabsf(row - 0.44f) < 1e-6f && fabsf(step - 0.040f) < 1e-6f, "M5 APU Q8 S=8");
    m5_mtp_depth_costs(4u, false, 1u, true, true, false, &row, &step);
    check(fabsf(row - 0.29f) < 1e-6f && fabsf(step - 0.071f) < 1e-6f, "M5 APU INT4 S=4");
    /* Discrete 1-GPU paths reflect higher Blackwell marginal verify row cost at S=4,8 */
    float r1 = 0.0f, r2 = 0.0f, r4 = 0.0f, r8 = 0.0f, r12 = 0.0f, s_q8 = 0.0f;
    m5_mtp_depth_costs(1u, true, 1u, false, true, false, &r1, &s_q8);
    m5_mtp_depth_costs(2u, true, 1u, false, true, false, &r2, &s_q8);
    m5_mtp_depth_costs(4u, true, 1u, false, true, false, &r4, &s_q8);
    m5_mtp_depth_costs(8u, true, 1u, false, true, false, &r8, &s_q8);
    m5_mtp_depth_costs(12u, true, 1u, false, true, false, &r12, &s_q8);
    check(r1 > 0.0f && r1 < r2 && r2 < r4 && r4 < r8 && r8 <= r12, "M5 discrete 1-GPU Q8 monotonic in lanes");
    check(r4 > 0.40f && r8 > 0.52f && s_q8 > 0.0f, "M5 discrete 1-GPU Q8 S=4,8 higher than gfx1151");
    /* Discrete multi-GPU Q8 lowers S=2,8 marginal verify cost for 2x aggregate GDDR7 bandwidth */
    float m2 = 0.0f, m8 = 0.0f;
    m5_mtp_depth_costs(2u, true, 2u, false, true, false, &m2, NULL);
    m5_mtp_depth_costs(8u, true, 2u, false, true, false, &m8, NULL);
    check(m2 < r2 && m8 < r8 && m2 > 0.0f, "M5 discrete multi-GPU Q8 lowers S=2,8 verify cost");
    float rb8 = 0.0f, sb = 0.0f, ri8 = 0.0f, si = 0.0f;
    m5_mtp_depth_costs(8u, true, 2u, false, false, false, &rb8, &sb);
    m5_mtp_depth_costs(8u, true, 2u, true, true, false, &ri8, &si);
    check(rb8 >= 0.50f && sb > 0.046f, "M5 discrete BF16 S=8 and step");
    check(ri8 > 0.40f && si > 0.071f, "M5 discrete INT4 S=8 and step");
    /* Discrete CPU-offload curve reflects DDR5 CPU expert fanout cost (tighter than all-VRAM at S=1..8) */
    float c1 = 0.0f, c2 = 0.0f, c4 = 0.0f, c8 = 0.0f, c12 = 0.0f, cs = 0.0f;
    m5_mtp_depth_costs(1u, true, 1u, false, false, true, &c1, &cs);
    m5_mtp_depth_costs(2u, true, 1u, false, false, true, &c2, NULL);
    m5_mtp_depth_costs(4u, true, 1u, false, false, true, &c4, NULL);
    m5_mtp_depth_costs(8u, true, 1u, false, false, true, &c8, NULL);
    m5_mtp_depth_costs(12u, true, 1u, false, false, true, &c12, NULL);
    check(c1 > 0.10f && c1 < c2 && c2 < c4 && c4 < c8 && c8 < c12 && c12 < 1.0f, "M5 CPU-offload monotonic in lanes");
    check(c8 > rb8 && cs > sb, "M5 CPU-offload S=8 row and step cost higher than all-VRAM");
  }

  /* q4x_mtp_depth_costs: lane-scaled verify row cost, Q4_0 vs raw shortlist step cost, and INT4 calibration gamma */
  {
    float r1 = 0.0f, r4 = 0.0f, r8 = 0.0f, r16 = 0.0f, sq4 = 0.0f, sraw = 0.0f, gf = 0.0f, gi = 0.0f, si4 = 0.0f;
    q4x_mtp_depth_costs(1u, false, true, &r1, &sq4, &gf);
    q4x_mtp_depth_costs(4u, false, false, &r4, &sraw, NULL);
    q4x_mtp_depth_costs(8u, false, true, &r8, NULL, NULL);
    q4x_mtp_depth_costs(16u, false, true, &r16, NULL, NULL);
    q4x_mtp_depth_costs(1u, true, true, NULL, &si4, &gi);
    check(r1 > 0.0f && r1 == r4 && r4 < r8 && r8 < r16, "Q4X FP8 row cost 1..4 invariant & monotonic past 4 lanes");
    check(sq4 > 0.0f && sq4 < sraw, "Q4X Q4_0 shortlist step cheaper than raw head");
    check(si4 > sq4 && gi > gf, "Q4X INT4 has higher relative step cost and stricter calibration gamma");
  }

  printf("[test_draft] ok\n");
  return 0;
}
