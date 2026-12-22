/* the experts' plan (experts_plan, experts_stream_room: every MoE family's sizing) against the code it replaced -
   Inkling's experts() loop (0.12.3: room and stream settled over passes) and DeepSeek's stream_budget - on random
   units (1-3 parts, uneven sizes) at 4-48 layers of 8-256 experts: budgets from 0 to past every unit, a room given,
   a picks order and the round-robin one. one rule changed on purpose: every unit warm, the stream 3 units (Qwen's),
   not a whole layer (Inkling-2-Mini's whole build held ~0.6 GB of pinned host memory it never read through) */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/mem/experts.h"

#define GRAIN 4096

static uint64_t g_rng = 1017;
static uint64_t draw(uint64_t m)
{
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (g_rng >> 17) % m;
}

/* DeepSeek's stream_budget (ds4/hip_ds4_make.c, 0.12.3), a warm flag a unit for its rix */
static uint64_t ref_stream(const PoolUnit *u, uint32_t L, uint32_t E, const bool *warm)
{
  uint64_t most = 0, whole = 0;
  for (uint32_t l = 0; l < L; l++)
  {
    uint64_t layer = 0, cold = 0;
    for (uint32_t e = 0; e < E; e++)
    {
      const uint64_t b = pool_unit_bytes(&u[l * E + e], GRAIN);
      layer += b, cold += warm[l * E + e] ? 0 : b;
    }
    most = cold > most ? cold : most, whole = layer > whole ? layer : whole;
  }
  return 2 * most > whole ? 2 * most : whole;
}

/* Inkling's experts() sizing (ink2/hip_ink2_make.c, 0.12.3), with the plan's one change (every unit warm: 3 units) */
static ExpertsPlan ref_plan(const PoolUnit *u, uint32_t L, uint32_t E, const uint32_t *warm, uint64_t room0,
                            uint64_t budget, uint64_t fixed)
{
  const size_t n = (size_t)L * E;
  uint64_t all = 0, largest = 0;
  for (size_t i = 0; i < n; i++)
  {
    const uint64_t b = pool_unit_bytes(&u[i], GRAIN);
    all += b, largest = b > largest ? b : largest;
  }
  const uint64_t floor = (uint64_t)E * largest, whole_room = all > floor ? all : floor;
  const uint64_t whole_stream = 3 * largest, whole_rest = fixed + whole_stream + 4 * largest + 2 * GRAIN;
  if (budget && budget >= whole_rest && budget - whole_rest >= whole_room)
    return (ExpertsPlan){whole_room, whole_stream, largest, all, n, NULL, n, false};
  uint64_t stream_room = 2 * floor, room = room0;
  size_t n_warm = 0;
  for (int pass = 0; pass < EXPERTS_PASSES; pass++)
  {
    room = room0;
    if (budget)
    {
      const uint64_t rest = fixed + stream_room + 4 * largest + 2 * GRAIN;
      room = budget > rest ? budget - rest : 0;
    }
    if (room > all)
      room = all;
    if (room < (uint64_t)E * largest)
      room = (uint64_t)E * largest;
    n_warm = 0;
    for (uint64_t took = 0; n_warm < n; n_warm++)
    {
      const uint64_t b = pool_unit_bytes(&u[warm[n_warm]], GRAIN);
      if (took + b > room)
        break;
      took += b;
    }
    uint64_t worst = 0, whole = 0;
    for (uint32_t l = 0; l < L; l++)
    {
      uint64_t layer = 0, cold = 0;
      for (size_t r = 0; r < n; r++)
        if (warm[r] / E == l)
        {
          const uint64_t b = pool_unit_bytes(&u[warm[r]], GRAIN);
          layer += b, cold += r < n_warm ? 0 : b;
        }
      worst = cold > worst ? cold : worst, whole = layer > whole ? layer : whole;
    }
    uint64_t want = 2 * worst > whole ? 2 * worst : whole;
    if (n_warm == n)
      want = 3 * largest;
    const bool settled = want >= stream_room;
    stream_room = want < stream_room ? want : stream_room;
    if (settled || !budget)
      break;
  }
  return (ExpertsPlan){room, stream_room, largest, all, n_warm, NULL, n, false};
}

/* a pruned build (experts_keep's live units, each layer keep of them): its plan the plan of a model of keep experts a
   layer made of the live units alone - every field the same, the warm set the same units */
static int test_keep(void)
{
  int checked = 0;
  for (int c = 0; c < 40; c++)
  {
    const uint32_t L = 2 + (uint32_t)draw(20), E = 8 + (uint32_t)draw(120);
    const size_t n = (size_t)L * E;
    PoolUnit *u = calloc(n, sizeof *u);
    uint64_t *picks = malloc(n * sizeof *picks);
    bool *live = malloc(n), *all_live = malloc(n);
    assert(u && picks && live && all_live);
    for (size_t i = 0; i < n; i++)
    {
      u[i].n_parts = 1 + (int)draw(3);
      for (int p = 0; p < u[i].n_parts; p++)
        u[i].part[p] = (PoolRange){3, draw(1u << 30), 1000 + draw(3u << 20)};
      picks[i] = draw(c % 3 ? 1000 : 4); /* (few values: ties to the lower expert) */
      all_live[i] = true;
    }
    const uint32_t keep = 1 + (uint32_t)draw(E);
    assert(experts_keep(L, E, picks, keep, live));
    uint32_t *order = experts_order(L, E, picks, true);
    assert(order);
    for (uint32_t l = 0; l < L; l++) /* each layer's keep most-picked, ties to the lower expert */
    {
      uint32_t kept = 0;
      for (uint32_t e = 0; e < E; e++)
        kept += live[l * E + e];
      assert(kept == keep);
      for (uint32_t a = 0; a < E; a++)
        for (uint32_t b = 0; b < E; b++)
          if (live[l * E + a] && !live[l * E + b])
            assert(picks[l * E + a] > picks[l * E + b] || (picks[l * E + a] == picks[l * E + b] && a < b));
    }
    for (size_t i = 0; i < n; i++) /* experts_order's first layers * keep: the live ones */
      assert(live[order[i]] == (i < (size_t)L * keep));
    /* the model of keep experts a layer: the live units, each layer's in expert order */
    const size_t nk = (size_t)L * keep;
    PoolUnit *ku = malloc(nk * sizeof *ku);
    uint32_t *kid = malloc(n * sizeof *kid), *korder = malloc(nk * sizeof *korder);
    assert(ku && kid && korder);
    for (size_t i = 0, k = 0; i < n; i++)
      if (live[i])
        kid[i] = (uint32_t)k, ku[k++] = u[i];
    for (size_t i = 0; i < nk; i++)
      korder[i] = kid[order[i]];
    uint64_t all = 0;
    for (size_t i = 0; i < nk; i++)
      all += pool_unit_bytes(&ku[i], GRAIN);
    const uint64_t fixed = draw(8ull << 30);
    uint64_t largest_k = 0;
    for (size_t i = 0; i < nk; i++)
    {
      const uint64_t b = pool_unit_bytes(&ku[i], GRAIN);
      if (b > largest_k)
        largest_k = b;
    }
    const uint64_t floor_k = (uint64_t)keep * largest_k;
    const uint64_t whole_fit = fixed + (all > floor_k ? all : floor_k) + 7 * largest_k + 2 * GRAIN;
    const uint64_t budgets[] = {0, 1, fixed + all / 3, fixed + all, whole_fit, 2 * (fixed + all), ~0ull >> 4};
    for (size_t b = 0; b < sizeof budgets / sizeof *budgets; b++)
    {
      ExpertsPlan got, want, same;
      assert(experts_plan(u, L, E, order, live, all / 5, budgets[b], fixed, GRAIN, &got));
      assert(experts_plan(ku, L, keep, korder, NULL, all / 5, budgets[b], fixed, GRAIN, &want));
      assert(got.room == want.room && got.stream_room == want.stream_room && got.n_warm == want.n_warm &&
             got.largest == want.largest && got.all == want.all && got.n_live == nk && got.live == live);
      for (size_t i = 0; i < got.n_warm; i++)
        assert(live[order[i]] && kid[order[i]] == korder[i]);
      assert(experts_plan(u, L, E, order, all_live, all / 5, budgets[b], fixed, GRAIN, &same));
      assert(experts_plan(u, L, E, order, NULL, all / 5, budgets[b], fixed, GRAIN, &want)); /* every unit live: NULL's */
      assert(same.room == want.room && same.stream_room == want.stream_room && same.n_warm == want.n_warm &&
             same.all == want.all && same.n_live == n && want.n_live == n && !want.live);
      checked++;
    }
    if (keep < E) /* a dead unit before a live one: refused */
    {
      ExpertsPlan p;
      const uint32_t t = order[0];
      order[0] = order[n - 1], order[n - 1] = t;
      assert(!experts_plan(u, L, E, order, live, 0, 0, 0, GRAIN, &p));
    }
    assert(!experts_keep(L, E, picks, 0, live) && !experts_keep(L, E, picks, E + 1, live) &&
           !experts_keep(L, E, NULL, 1, live));
    free(u), free(picks), free(live), free(all_live), free(order), free(ku), free(kid), free(korder);
  }
  return checked;
}

int main(void)
{
  setvbuf(stdout, NULL, _IONBF, 0);
  printf("[test_experts_plan] start\n");
  int checked = 0;
  for (int c = 0; c < 60; c++)
  {
    const uint32_t L = 4 + (uint32_t)draw(45), E = 8 + (uint32_t)draw(249);
    const size_t n = (size_t)L * E;
    PoolUnit *u = calloc(n, sizeof *u);
    uint32_t *order = malloc(n * sizeof *order);
    bool *warm = calloc(n, 1);
    assert(u && order && warm);
    for (size_t i = 0; i < n; i++)
    {
      u[i].n_parts = 1 + (int)draw(3);
      for (int p = 0; p < u[i].n_parts; p++)
        u[i].part[p] = (PoolRange){3, draw(1u << 30), 1000 + draw(3u << 20)};
    }
    const bool picks = c % 2;  /* a picks order (shuffled), else round-robin over the layers */
    for (size_t i = 0; i < n; i++)
      order[i] = picks ? (uint32_t)i : (uint32_t)((i % L) * E + i / L);
    for (size_t i = n - 1; picks && i > 0; i--)
    {
      const size_t j = (size_t)draw(i + 1);
      const uint32_t t = order[i];
      order[i] = order[j], order[j] = t;
    }
    uint64_t all = 0, largest_u = 0;
    for (size_t i = 0; i < n; i++)
    {
      const uint64_t b = pool_unit_bytes(&u[i], GRAIN);
      all += b;
      if (b > largest_u)
        largest_u = b;
    }
    const uint64_t fixed = draw(8ull << 30);
    const uint64_t floor_u = (uint64_t)E * largest_u;
    const uint64_t whole_fit = fixed + (all > floor_u ? all : floor_u) + 7 * largest_u + 2 * GRAIN;
    const uint64_t budgets[] = {0, 1, fixed, fixed + all / 3, fixed + all / 2, fixed + all, whole_fit, 2 * (fixed + all), ~0ull >> 4};
    const uint64_t rooms[] = {0, all / 4, all, 2 * all};
    for (size_t b = 0; b < sizeof budgets / sizeof *budgets; b++)
      for (size_t r = 0; r < (budgets[b] ? 1 : sizeof rooms / sizeof *rooms); r++)
      {
        ExpertsPlan got;
        assert(experts_plan(u, L, E, order, NULL, rooms[r], budgets[b], fixed, GRAIN, &got));
        const ExpertsPlan want = ref_plan(u, L, E, order, rooms[r], budgets[b], fixed);
        assert(got.room == want.room && got.stream_room == want.stream_room && got.n_warm == want.n_warm &&
               got.largest == want.largest && got.all == want.all);
        /* the budget a ceiling (0.16.0): the build as made - the fixed part, both slot sets with their 2 units' slack
           and their round-up to a grain - within it, or at the floor */
        assert(!budgets[b] || budgets[b] < fixed + got.room ||
               fixed + got.room + got.stream_room + 4 * got.largest + 2 * GRAIN <= budgets[b] ||
               got.room == (uint64_t)E * got.largest);
        memset(warm, 0, n);
        for (size_t i = 0; i < got.n_warm; i++)
          warm[order[i]] = true;
        if (got.n_warm < n)
          assert(experts_stream_room(u, L, E, warm, NULL, GRAIN) == ref_stream(u, L, E, warm));
        checked++;
      }
    uint32_t bad = order[0];
    order[0] = order[1];  /* a unit twice, another never: refused */
    ExpertsPlan p;
    assert(!experts_plan(u, L, E, order, NULL, 0, 0, 0, GRAIN, &p));
    order[0] = bad;
    assert(!experts_plan(u, 0, E, order, NULL, 0, 0, 0, GRAIN, &p));
    free(u), free(order), free(warm);
  }
  printf("  %d plans: 0.12.3's room, stream and warm set (every unit warm: 3 units); DeepSeek's stream rule\n", checked);
  {
    /* experts_order: round-robin (picks NULL), per-layer ranked (DS4), global ranked (Ink2), ties to lower id */
    const uint64_t pk[6] = {10, 50, 50, /* layer 0: e1==e2==50, e0==10 */
                            30, 5, 90}; /* layer 1: e2==90, e0==30, e1==5 */
    uint32_t *rr = experts_order(2, 3, NULL, false);
    const uint32_t want_rr[6] = {0, 3, 1, 4, 2, 5};
    assert(rr && memcmp(rr, want_rr, sizeof want_rr) == 0);
    uint32_t *pl = experts_order(2, 3, pk, true);
    /* layer 0 rank: [1, 2, 0]; layer 1 rank: [2, 0, 1] -> interleaved: (0,1)=1, (1,2)=5, (0,2)=2, (1,0)=3, (0,0)=0, (1,1)=4 */
    const uint32_t want_pl[6] = {1, 5, 2, 3, 0, 4};
    assert(pl && memcmp(pl, want_pl, sizeof want_pl) == 0);
    uint32_t *gl = experts_order(2, 3, pk, false);
    /* global descending: u5(90), u1(50), u2(50), u3(30), u0(10), u4(5) */
    const uint32_t want_gl[6] = {5, 1, 2, 3, 0, 4};
    assert(gl && memcmp(gl, want_gl, sizeof want_gl) == 0);
    assert(!experts_order(0, 3, NULL, false) && !experts_order(2, 0, pk, true));
    /* layers * experts > UINT32_MAX (and size_t multiply wrap 2^62 * 4 == 0) must fail closed */
    assert(!experts_order(0x80000000u, 0x80000000u, NULL, false));
    assert(!experts_order(0x10000u, 0x10001u, NULL, false));
    char src[4] = "abc", dst[4] = {0};
    assert(experts_host_copy(dst, src, 4, NULL) && memcmp(dst, src, 4) == 0);
    free(rr), free(pl), free(gl);
    printf("  experts_order (round-robin, per-layer, global, ties) & experts_host_copy ok\n");
  }
  printf("  %d pruned plans: a model of the live units' own plan; experts_keep's ranking\n", test_keep());
  { /* 1 layer with uneven unit sizes: most * largest > all must still keep floor <= all and room <= all */
    PoolUnit u[4];
    for (int i = 0; i < 4; i++)
      u[i] = (PoolUnit){.part = {{3, (uint64_t)i * (4u << 20), i == 0 ? (3u << 20) : (64u << 10)}}, .n_parts = 1};
    const uint32_t order[4] = {0, 1, 2, 3};
    ExpertsPlan lo, hi;
    assert(experts_plan(u, 1, 4, order, NULL, 0, 1, 0, GRAIN, &lo));
    assert(experts_plan(u, 1, 4, order, NULL, 0, ~0ull >> 4, 0, GRAIN, &hi));
    assert(lo.room <= lo.all && hi.room <= hi.all && lo.room <= hi.room);
  }
  printf("[test_experts_plan] ok\n");
  return 0;
}
