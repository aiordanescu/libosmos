#include <math.h>
#include <stdio.h>
#include <stdlib.h>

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

  /* draft_lane_cum_min: S=1 untouched, whole vs streamed multi-lane floors, base floor respected */
  check(fabsf(draft_lane_cum_min(1, true, 0.1f) - 0.1f) < 1e-6f, "S=1 whole passthrough");
  check(fabsf(draft_lane_cum_min(1, false, 0.1f) - 0.1f) < 1e-6f, "S=1 streamed passthrough");
  check(fabsf(draft_lane_cum_min(2, true, 0.1f) - 0.30f) < 1e-6f, "S=2 whole floor 0.30");
  check(fabsf(draft_lane_cum_min(8, true, 0.1f) - 0.30f) < 1e-6f, "S=8 whole floor 0.30");
  check(fabsf(draft_lane_cum_min(8, true, 0.5f) - 0.50f) < 1e-6f, "higher base preserved");
  check(fabsf(draft_lane_cum_min(2, false, 0.1f) - 0.55f) < 1e-6f, "S=2 streamed floor 0.55");
  check(fabsf(draft_lane_cum_min(4, false, 0.1f) - 0.70f) < 1e-6f, "S=4 streamed floor 0.70");
  check(fabsf(draft_lane_cum_min(8, false, 0.1f) - 0.70f) < 1e-6f, "S=8 streamed floor 0.70");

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

  printf("[test_draft] ok\n");
  return 0;
}
