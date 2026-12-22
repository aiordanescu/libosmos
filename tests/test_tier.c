/* Pure-host unit tests for bandwidth-ranked memory tiering, multi-GPU layer split, and --devices parsing */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "osmos/err.h"
#include "osmos/mem/tier.h"

#define GIB (1ull << 30)
#define MIB (1ull << 20)

static void test_tier_sort(void)
{
  MemTier t[5] = {
      {MEM_TIER_NVME, -1, 6.7, 1000 * GIB},
      {MEM_TIER_VRAM, 1, 936.0, 24 * GIB},  /* RTX 3090 */
      {MEM_TIER_RAM, -1, 54.0, 80 * GIB},   /* PCIe x16 pinned host RAM */
      {MEM_TIER_VRAM, 0, 1792.0, 32 * GIB}, /* RTX 5090 */
      {MEM_TIER_VRAM, 2, 1792.0, 32 * GIB}, /* second RTX 5090 (tie-break lower device id) */
  };
  mem_tier_sort(t, 5);
  assert(t[0].kind == MEM_TIER_VRAM && t[0].device == 0);
  assert(t[1].kind == MEM_TIER_VRAM && t[1].device == 2);
  assert(t[2].kind == MEM_TIER_VRAM && t[2].device == 1);
  assert(t[3].kind == MEM_TIER_RAM && t[3].device == -1);
  assert(t[4].kind == MEM_TIER_NVME && t[4].device == -1);

  /* Equal bandwidth tie-break: VRAM before RAM before NVMe */
  MemTier eq[3] = {
      {MEM_TIER_NVME, -1, 100.0, 10 * GIB},
      {MEM_TIER_RAM, -1, 100.0, 10 * GIB},
      {MEM_TIER_VRAM, 0, 100.0, 10 * GIB},
  };
  mem_tier_sort(eq, 3);
  assert(eq[0].kind == MEM_TIER_VRAM);
  assert(eq[1].kind == MEM_TIER_RAM);
  assert(eq[2].kind == MEM_TIER_NVME);

  /* NaN bandwidths must sort deterministically after finite tiers and preserve strict weak ordering */
  MemTier nan_t[3] = {
      {MEM_TIER_VRAM, 1, NAN, 10 * GIB},
      {MEM_TIER_VRAM, 0, NAN, 10 * GIB},
      {MEM_TIER_RAM, -1, 100.0, 10 * GIB},
  };
  mem_tier_sort(nan_t, 3);
  assert(nan_t[0].kind == MEM_TIER_RAM);
  assert(nan_t[1].kind == MEM_TIER_VRAM && nan_t[1].device == 0);
  assert(nan_t[2].kind == MEM_TIER_VRAM && nan_t[2].device == 1);
  printf("  tier_sort: ok\n");
}

static void test_tier_assign(void)
{
  /* 10 expert units of 10 MiB each (total 100 MiB) */
  PoolUnit u[10];
  uint32_t order[10];
  memset(u, 0, sizeof u);
  for (uint32_t i = 0; i < 10; i++)
  {
    u[i].n_parts = 2;
    u[i].part[0].bytes = 6 * MIB;
    u[i].part[1].bytes = 4 * MIB;
    order[i] = 9u - i; /* reverse priority: unit 9 hottest, unit 0 coldest */
  }

  /* Case 1: All fit in Tier 0 VRAM (120 MiB) */
  MemTier t1[2] = {
      {MEM_TIER_VRAM, 0, 1792.0, 120 * MIB},
      {MEM_TIER_RAM, -1, 54.0, 200 * MIB},
  };
  int tof[10];
  uint64_t used[2] = {0, 0};
  assert(mem_tier_assign(u, 10, order, 10, 4096, t1, 2, tof, used) == 10);
  for (int i = 0; i < 10; i++)
    assert(tof[i] == 0);
  assert(used[0] == 100 * MIB && used[1] == 0);

  /* Case 2: 35 MiB VRAM + 80 MiB RAM -> 3 hottest (9,8,7) in VRAM, 7 overflow (6..0) in RAM, 0 NVMe spill */
  MemTier t2[2] = {
      {MEM_TIER_VRAM, 0, 1792.0, 35 * MIB},
      {MEM_TIER_RAM, -1, 54.0, 80 * MIB},
  };
  assert(mem_tier_assign(u, 10, order, 10, 4096, t2, 2, tof, used) == 10);
  assert(tof[9] == 0 && tof[8] == 0 && tof[7] == 0);
  for (int i = 0; i <= 6; i++)
    assert(tof[i] == 1);
  assert(used[0] == 30 * MIB && used[1] == 70 * MIB);

  /* Case 3: 25 MiB VRAM + 45 MiB RAM -> 2 in VRAM (9,8), 4 in RAM (7,6,5,4), 4 spilled (-1: 3,2,1,0) */
  MemTier t3[2] = {
      {MEM_TIER_VRAM, 0, 1792.0, 25 * MIB},
      {MEM_TIER_RAM, -1, 54.0, 45 * MIB},
  };
  assert(mem_tier_assign(u, 10, order, 10, 4096, t3, 2, tof, used) == 6);
  assert(tof[9] == 0 && tof[8] == 0);
  assert(tof[7] == 1 && tof[6] == 1 && tof[5] == 1 && tof[4] == 1);
  assert(tof[3] == -1 && tof[2] == -1 && tof[1] == -1 && tof[0] == -1);
  assert(used[0] == 20 * MIB && used[1] == 40 * MIB);

  /* Case 4: zero tiers -> 0 placed, all -1 */
  assert(mem_tier_assign(u, 10, order, 10, 4096, NULL, 0, tof, NULL) == 0);
  for (int i = 0; i < 10; i++)
    assert(tof[i] == -1);
  printf("  tier_assign: ok\n");
}

static void test_gpu_layer_split(void)
{
  uint64_t lb[40];
  for (int i = 0; i < 40; i++)
    lb[i] = (i < 4) ? 200 * MIB : 1300 * MIB; /* 4 dense layers + 36 MoE layers = 47.6 GiB */
  uint32_t lo[OSMOS_MAX_GPUS], hi[OSMOS_MAX_GPUS];

  /* Case 1: Single GPU gets all 40 layers */
  {
    const uint64_t vram[1] = {60 * GIB}, fixed[1] = {5 * GIB};
    const double bw[1] = {1792.0};
    assert(mem_gpu_layer_split(40, lb, 1, vram, fixed, bw, lo, hi));
    assert(lo[0] == 0 && hi[0] == 40);
  }

  /* Case 2: 2x RTX 5090 (30 GiB usable each, 5 GiB fixed on GPU 0, 0.5 GiB scratch on GPU 1) */
  {
    const uint64_t vram[2] = {30 * GIB, 30 * GIB};
    const uint64_t fixed[2] = {5 * GIB, 512 * MIB};
    const double bw[2] = {1792.0, 1792.0};
    assert(mem_gpu_layer_split(40, lb, 2, vram, fixed, bw, lo, hi));
    assert(lo[0] == 0 && hi[0] == lo[1] && hi[1] == 40);
    assert(hi[0] > 0 && hi[1] > lo[1]);
    /* Both GPUs must strictly stay within their VRAM budgets */
    for (int d = 0; d < 2; d++)
    {
      uint64_t sum = fixed[d];
      for (uint32_t l = lo[d]; l < hi[d]; l++)
        sum += lb[l];
      assert(sum <= vram[d]);
    }
  }

  /* Case 3: Heterogeneous RTX 5090 (1792 GB/s, 30 GiB) + RTX 3090 (936 GB/s, 24 GiB) on 28 GiB model */
  {
    uint64_t lb_q[40];
    for (int i = 0; i < 40; i++)
      lb_q[i] = 600 * MIB; /* 24 GiB total layers */
    const uint64_t vram[2] = {30 * GIB, 24 * GIB};
    const uint64_t fixed[2] = {3 * GIB, 512 * MIB};
    const double bw[2] = {1792.0, 936.0};
    assert(mem_gpu_layer_split(40, lb_q, 2, vram, fixed, bw, lo, hi));
    assert(lo[0] == 0 && hi[0] == lo[1] && hi[1] == 40);
    const uint32_t n0 = hi[0] - lo[0], n1 = hi[1] - lo[1];
    assert(n0 > n1); /* Faster 5090 gets strictly more layers than 3090! */
    for (int d = 0; d < 2; d++)
    {
      uint64_t sum = fixed[d];
      for (uint32_t l = lo[d]; l < hi[d]; l++)
        sum += lb_q[l];
      assert(sum <= vram[d]);
    }
  }

  /* Case 4: Insufficient total VRAM fails closed */
  {
    const uint64_t vram[2] = {10 * GIB, 10 * GIB};
    const uint64_t fixed[2] = {2 * GIB, 512 * MIB};
    const double bw[2] = {1792.0, 1792.0};
    assert(!mem_gpu_layer_split(40, lb, 2, vram, fixed, bw, lo, hi));
  }

  /* Case 5: Invalid args fail closed */
  assert(!mem_gpu_layer_split(0, lb, 1, (uint64_t[]){10 * GIB}, (uint64_t[]){0}, (double[]){100.0}, lo, hi));
  assert(!mem_gpu_layer_split(40, lb, 0, (uint64_t[]){10 * GIB}, (uint64_t[]){0}, (double[]){100.0}, lo, hi));
  assert(!mem_gpu_layer_split(40, lb, OSMOS_MAX_GPUS + 1, (uint64_t[]){10 * GIB}, (uint64_t[]){0}, (double[]){100.0},
                              lo, hi));
  /* Non-finite bandwidths must fail closed */
  assert(!mem_gpu_layer_split(4, lb, 2, (uint64_t[]){10 * GIB, 10 * GIB}, (uint64_t[]){0, 0},
                              (double[]){INFINITY, 100.0}, lo, hi));
  assert(!mem_gpu_layer_split(4, lb, 2, (uint64_t[]){10 * GIB, 10 * GIB}, (uint64_t[]){0, 0},
                              (double[]){NAN, 100.0}, lo, hi));
  /* Near-UINT64_MAX VRAM must saturate suffix_avail without wrapping to 0 */
  {
    const uint64_t lb3[3] = {1 * GIB, 1 * GIB, 1 * GIB};
    const uint64_t vram3[3] = {2 * GIB, 1ull << 63, 1ull << 63};
    const uint64_t fixed3[3] = {0, 0, 0};
    const double bw3[3] = {100.0, 100.0, 100.0};
    assert(mem_gpu_layer_split(3, lb3, 3, vram3, fixed3, bw3, lo, hi));
    assert(lo[0] == 0 && hi[2] == 3);
  }
  printf("  gpu_layer_split: ok\n");
}

static void test_parse_devices(void)
{
  int devs[OSMOS_MAX_GPUS];
  uint32_t n = 99;
  bool is_auto = true;
  char err[OSMOS_ERR] = "";

  assert(mem_parse_devices(NULL, 2, devs, &n, &is_auto, err) && n == 0 && !is_auto);
  assert(mem_parse_devices("auto", 2, devs, &n, &is_auto, err) && n == 0 && is_auto);
  assert(mem_parse_devices("0", 2, devs, &n, &is_auto, err) && n == 1 && !is_auto && devs[0] == 0);
  assert(mem_parse_devices("1,0", 2, devs, &n, &is_auto, err) && n == 2 && !is_auto && devs[0] == 1 && devs[1] == 0);

  /* Refusals */
  assert(!mem_parse_devices("", 2, devs, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices("0,0", 2, devs, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices("0,", 2, devs, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices(",1", 2, devs, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices("-1", 2, devs, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices("0,2", 2, devs, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices("0,abc", 4, devs, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices("0,1,2,3,4,5,6,7,8", 16, devs, &n, &is_auto, err) && err[0]);
  /* Duplicate detection must still work when out_devs == NULL, and explicit IDs must fail when max_devs == 0 */
  assert(!mem_parse_devices("0,0", 2, NULL, &n, &is_auto, err) && err[0]);
  assert(!mem_parse_devices("0", 0, devs, &n, &is_auto, err) && err[0]);
  printf("  parse_devices: ok\n");
}

int main(void)
{
  printf("[test_tier] start\n");
  test_tier_sort();
  test_tier_assign();
  test_gpu_layer_split();
  test_parse_devices();
  printf("[test_tier] ok\n");
  return 0;
}
