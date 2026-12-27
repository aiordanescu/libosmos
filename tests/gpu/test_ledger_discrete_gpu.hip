// Unit tests for discrete-GPU dual-pool OsmosLedger and gpu_device_info() bandwidth discovery
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
#include "osmos/err.h"
#include "osmos/gpu/bufs.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/ledger.h"
#include "osmos/model/qtype.h"
#include "osmos/run/fit.h"
#include "osmos/run/gpu.h"
}

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

int main() {
  const uint64_t GIB = 1ull << 30;
  printf("[test_ledger_discrete_gpu] start\n");

  // 1. Unified single-pool ledger (APU mode): ledger_is_discrete == false, VRAM & RAM share 1 ceiling
  {
    OsmosLedger* u = ledger_create_room(32 * GIB, 8 * GIB);
    CHECK(u != nullptr);
    CHECK(!ledger_is_discrete(u));
    CHECK(ledger_vram_left(u) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(u) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_reserve(u, 20 * GIB));
    void* p1 = (void*) 0x1000;
    ledger_keep(u, p1, 20 * GIB);
    CHECK(ledger_vram_left(u) == 12 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(u) == 12 * GIB - FIT_HEADROOM);
    CHECK(!ledger_reserve_host(u, 15 * GIB));  // shared pool: 20 + 15 > 31 GiB -> refused!
    ledger_release(u, p1);
    CHECK(ledger_taken(u) == 0);
    ledger_destroy(u);
  }

  // 2. Discrete dual-pool ledger (e.g. RTX 5090 32 GiB VRAM + 80 GiB host RAM): independent ceilings!
  {
    OsmosLedger* d = ledger_create_discrete(32 * GIB, 80 * GIB, 8 * GIB);
    CHECK(d != nullptr);
    CHECK(ledger_is_discrete(d));
    CHECK(ledger_vram_left(d) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 80 * GIB - FIT_HEADROOM);

    // Reserve 25 GiB VRAM -> leaves 6 GiB VRAM, STILL leaves 79 GiB RAM!
    CHECK(ledger_reserve(d, 25 * GIB));
    void* pv = (void*) 0x2000;
    ledger_keep(d, pv, 25 * GIB);
    CHECK(ledger_vram_taken(d) == 25 * GIB);
    CHECK(ledger_ram_taken(d) == 0);
    CHECK(ledger_vram_left(d) == 7 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 80 * GIB - FIT_HEADROOM);

    // Reserve 40 GiB Host RAM (> 32 GiB VRAM!) -> succeeds on RAM pool, leaves VRAM untouched!
    CHECK(ledger_reserve_host(d, 40 * GIB));
    void* pr = (void*) 0x3000;
    ledger_keep_host(d, pr, 40 * GIB);
    CHECK(ledger_ram_taken(d) == 40 * GIB);
    CHECK(ledger_vram_taken(d) == 25 * GIB);
    CHECK(ledger_taken(d) == 65 * GIB);
    CHECK(ledger_vram_left(d) == 7 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 40 * GIB - FIT_HEADROOM);

    // Exceeding VRAM refuses; exceeding RAM refuses
    CHECK(!ledger_reserve(d, 7 * GIB));
    CHECK(ledger_why(d)[0] != '\0');
    CHECK(!ledger_reserve_host(d, 40 * GIB));
    CHECK(ledger_why(d)[0] != '\0');

    // Release both -> zero held, full room restored
    ledger_release(d, pv);
    ledger_release(d, pr);
    CHECK(ledger_vram_taken(d) == 0 && ledger_ram_taken(d) == 0 && ledger_taken(d) == 0);
    CHECK(ledger_vram_left(d) == 32 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(d) == 80 * GIB - FIT_HEADROOM);
    ledger_destroy(d);
  }

  // 2b. Multi-GPU stages share one host RAM (2026-12-21): a stage ledger's host pool is its primary's - each stage's
  //     pinned buffers and KV pages checked against the one machine's RAM, not each against all of it; each ledger
  //     still holds (and reports) only its own bytes; VRAM stays per GPU
  {
    OsmosLedger* root = ledger_create_discrete(32 * GIB, 80 * GIB, 8 * GIB);
    OsmosLedger* stage = ledger_create_discrete(32 * GIB, 80 * GIB, 8 * GIB);
    CHECK(root != nullptr && stage != nullptr);
    ledger_share_ram(stage, root);
    ledger_share_ram(root, stage);   // reversed call ignored (no self-cycle)

    CHECK(ledger_reserve_host(stage, 50 * GIB));
    void* ps = (void*) 0x4000;
    ledger_keep_host(stage, ps, 50 * GIB);
    CHECK(ledger_ram_taken(stage) == 50 * GIB && ledger_ram_taken(root) == 0);
    CHECK(ledger_ram_left(root) == 30 * GIB - FIT_HEADROOM);
    CHECK(ledger_ram_left(stage) == 30 * GIB - FIT_HEADROOM);
    CHECK(!ledger_reserve_host(root, 40 * GIB));   // 50 + 40 past the machine's 80: refused on either ledger
    CHECK(!ledger_reserve_host(stage, 40 * GIB));
    CHECK(ledger_reserve_host(root, 20 * GIB));
    void* pr = (void*) 0x5000;
    ledger_keep_host(root, pr, 20 * GIB);
    CHECK(ledger_ram_left(stage) == 10 * GIB - FIT_HEADROOM);
    CHECK(ledger_vram_left(stage) == 32 * GIB - FIT_HEADROOM);   // VRAM its own GPU's
    CHECK(ledger_reserve(stage, 30 * GIB) && ledger_reserve(root, 30 * GIB));
    ledger_unreserve(stage, 30 * GIB), ledger_unreserve(root, 30 * GIB);

    ledger_release(stage, ps);
    CHECK(ledger_ram_taken(stage) == 0);
    CHECK(ledger_ram_left(root) == 60 * GIB - FIT_HEADROOM);
    CHECK(ledger_reserve_host(stage, 5 * GIB));
    ledger_unreserve_host(stage, 5 * GIB);
    CHECK(ledger_ram_left(root) == 60 * GIB - FIT_HEADROOM);
    // a stage gone with bytes still held: the shared count given them back (its owner's leak, not the machine's)
    CHECK(ledger_reserve_host(stage, 7 * GIB));
    ledger_destroy(stage);
    CHECK(ledger_ram_left(root) == 60 * GIB - FIT_HEADROOM);
    ledger_release(root, pr);
    CHECK(ledger_ram_left(root) == 80 * GIB - FIT_HEADROOM);
    ledger_destroy(root);
  }

  // 3. Hardware device info & live ledger check
  const int ndev = gpu_device_count();
  if (ndev <= 0) return 77;
  for (int i = 0; i < ndev; i++) {
    GpuDeviceInfo info = {};
    CHECK(gpu_device_info(i, &info));
    CHECK(info.id == i);
    CHECK(info.total_bytes > 0);
    CHECK(info.free_bytes <= info.total_bytes);
    CHECK(info.bw_gbps > 10.0);
    CHECK(info.name[0] != '\0');
    printf("  gpu[%d]: %s (%s, %.2f/%.2f GiB, %.1f GB/s)\n", info.id, info.name,
           info.integrated ? "integrated" : "discrete", (double) info.free_bytes / GIB,
           (double) info.total_bytes / GIB, info.bw_gbps);
  }
  GpuDeviceInfo bad = {};
  CHECK(!gpu_device_info(-1, &bad));
  CHECK(!gpu_device_info(ndev, &bad));

  char err[OSMOS_ERR] = "";
  OsmosLedger* live = ledger_create(FIT_RAM_FREE, err);
  CHECK(live != nullptr);
  GpuDeviceInfo d0 = {};
  CHECK(gpu_device_info(0, &d0));
  CHECK(ledger_is_discrete(live) == !d0.integrated);
  CHECK(ledger_ram_kept(live) == FIT_RAM_FREE);
#ifdef __HIP_PLATFORM_AMD__
  if (d0.integrated) CHECK(!ledger_is_discrete(live));
#endif
  printf("  live ledger[0]: %s (ram_kept=%.1f GiB)\n", ledger_is_discrete(live) ? "discrete" : "unified",
         (double) ledger_ram_kept(live) / GIB);
  ledger_destroy(live);

  // fit-now over two GPUs (2026-12-20): the host RAM split up front by each stage's spill past its own GPU, never
  // the first stage's whole - each stage's ledger reads the machine's RAM, so sized alone stage 0 took it all
  {
    OsmosLedger* a = ledger_create_discrete(10 * GIB, 40 * GIB, 0);
    OsmosLedger* b = ledger_create_discrete(10 * GIB, 40 * GIB, 0);
    CHECK(a && b);
    OsmosLedger* const ls[2] = {a, b};
    const uint64_t vu = 10 * GIB - FIT_HEADROOM - FIT_SLACK, ram = 40 * GIB - FIT_HEADROOM - FIT_SLACK;  // (the ledger keeps FIT_HEADROOM)
    uint64_t cap[2] = {0, 0};
    const uint64_t spill[2] = {30 * GIB, 12 * GIB};  // spills past VRAM: 30 - vu, 12 - vu
    experts_fit_now_split(ls, spill, 2, cap);
    const uint64_t n0 = spill[0] - vu, n1 = spill[1] - vu;
    CHECK(cap[0] == (uint64_t) ((__uint128_t) ram * n0 / (n0 + n1)));
    CHECK(cap[1] == (uint64_t) ((__uint128_t) ram * n1 / (n0 + n1)));
    CHECK(cap[0] + cap[1] <= ram && cap[1] > 0);
    // each stage's budget: its fixed + its VRAM + only its RAM share (not the machine's)
    CHECK(experts_fit_now_ram(b, GIB, cap[1]) == GIB + vu + cap[1]);
    CHECK(experts_fit_now_ram(b, GIB, UINT64_MAX) == experts_fit_now(b, GIB));
    const uint64_t fits[2] = {4 * GIB, 6 * GIB};  // nothing spills: split by the experts' bytes
    experts_fit_now_split(ls, fits, 2, cap);
    CHECK(cap[0] == (uint64_t) ((__uint128_t) ram * 4 / 10) && cap[1] == (uint64_t) ((__uint128_t) ram * 6 / 10));
    ledger_destroy(a), ledger_destroy(b);
    printf("  fit-now RAM split: by spill (%.1f / %.1f GiB), by experts when none spills, capped budgets\n",
           cap[0] / (double) GIB, cap[1] / (double) GIB);
  }

  // Discrete --int4 W4H32 experts live solely in VRAM: fail fast with the --int4-dense hint even when experts_fit_now
  // includes ample host RAM (never attempt slab allocations past VRAM).
  {
    OsmosLedger* dl = ledger_create_discrete(4 * GIB, 80 * GIB, 0);
    CHECK(dl != nullptr);
    const uint64_t bud = experts_fit_now(dl, 1 * GIB);
    CHECK(bud > 40 * GIB);
    const QTypeInfo* qi = qtype_info(QTYPE_Q4_128);
    CHECK(qi && qi->values == 128 && qi->bytes == 68);
    const uint32_t rows = 4096, cols = 2048, n_exp = 512;
    const uint64_t raw_slice = (uint64_t) rows * (cols / qi->values) * qi->bytes;
    PoolUnit* units = (PoolUnit*) calloc(n_exp, sizeof *units);
    CHECK(units != nullptr);
    for (uint32_t e = 0; e < n_exp; e++) {
      units[e].n_parts = 3;
      for (int p = 0; p < 3; p++) units[e].part[p] = {0, 0, raw_slice};
    }
    const W4a4ExpertLayer li = {{QTYPE_Q4_128, QTYPE_Q4_128, QTYPE_Q4_128}, {rows, rows, rows}, {cols, cols, cols}, false};
    GpuBufs bufs = {};
    W4a4Experts we = {};
    const void** tab = nullptr;
    bool used = true;
    char werr[OSMOS_ERR] = "";
    CHECK(!experts_try_w4a4(units, &li, nullptr, 1, n_exp, 8, 0, bud, 1 * GIB, 0, dl, &bufs, nullptr, &we, &tab,
                            nullptr, &used, werr));
    CHECK(!used && ledger_taken(dl) == 0 && we.bytes == 0);
    CHECK(strstr(werr, "VRAM leaves") != nullptr && strstr(werr, "--int4-dense") != nullptr);
    free(units);
    ledger_destroy(dl);
    printf("  discrete --int4 W4H32 VRAM cap fail-fast: %s\n", werr);
  }

  // Multi-GPU live ledger check: ledger_vram_left_settled(l1) must query GPU 1's own VRAM even when GPU 0 is current,
  // and restore current device back to GPU 0 afterward (regression test for experts_fit_now_split).
  if (ndev >= 2 && !d0.integrated) {
    CHECK(hipSetDevice(0) == hipSuccess);
    OsmosLedger* l0 = ledger_create(FIT_RAM_FREE, err);
    CHECK(l0 != nullptr);
    CHECK(hipSetDevice(1) == hipSuccess);
    OsmosLedger* l1 = ledger_create(FIT_RAM_FREE, err);
    CHECK(l1 != nullptr);
    CHECK(hipSetDevice(0) == hipSuccess);
    void* hog = nullptr;
    const uint64_t hog_b = 1024ull << 20;  // 1 GiB held on GPU 0 only
    CHECK(hipMalloc(&hog, hog_b) == hipSuccess);
    const uint64_t v0 = ledger_vram_left_settled(l0);
    const uint64_t v1_from_g0 = ledger_vram_left_settled(l1);
    int cur = -1;
    CHECK(hipGetDevice(&cur) == hipSuccess && cur == 0);
    CHECK(hipSetDevice(1) == hipSuccess);
    const uint64_t v1_from_g1 = ledger_vram_left_settled(l1);
    CHECK(hipSetDevice(0) == hipSuccess);
    const uint64_t diff_v1 = v1_from_g0 > v1_from_g1 ? v1_from_g0 - v1_from_g1 : v1_from_g1 - v1_from_g0;
    CHECK(diff_v1 < (64ull << 20));  // settled l1 from GPU 0 matches l1 from GPU 1
    // Also verify GPU 0 and GPU 1 readings diverge by at least ~512 MiB (same-size GPUs differ by our 1 GiB hog)
    GpuDeviceInfo i0 = {}, i1 = {};
    CHECK(gpu_device_info(0, &i0) && gpu_device_info(1, &i1));
    if (i0.total_bytes == i1.total_bytes || (i0.total_bytes > i1.total_bytes ? i0.total_bytes - i1.total_bytes : i1.total_bytes - i0.total_bytes) < (128ull << 20))
      CHECK(v1_from_g0 > v0 + (512ull << 20));
    CHECK(hipFree(hog) == hipSuccess);
    ledger_destroy(l0), ledger_destroy(l1);
    printf("  multi-GPU live ledger settle: GPU 0 %.2f GiB vs GPU 1 %.2f GiB (queried from GPU 0, device restored)\n",
           v0 / (double) GIB, v1_from_g0 / (double) GIB);
  }

  printf("[test_ledger_discrete_gpu] ok\n");
  return 0;
}
