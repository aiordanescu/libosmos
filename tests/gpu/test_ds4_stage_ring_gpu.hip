// DS4 discrete-GPU double-buffered VRAM expert staging ring (Ds4StageRing, src/ds4/ds4_impl.h):
// verifies SCOPE.md lifecycle (_create/_destroy, zero leaked bytes in OsmosLedger, graceful fallback when
// VRAM is tighter than 2 * max_expert_bytes, double-destroy safety) and 0-ULP bit-exact parity of staged
// H2D-overlapped mm_group_runs (pinned HostSlots -> 2-slab VRAM ring on copy_st -> compute stream) vs direct
// VRAM mm_group_runs across Q2_K and IQ3_XXS with uneven counts, multi-slab wrap-around, and poisoned outputs.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "ds4_impl.h"
#include "lane.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static uint32_t rng = 35201u;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) (rng >> 8) / (float) (1u << 23) - 1.0f;
}

static uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static void fill_quant_blocks(uint32_t qtype, std::vector<uint8_t>& buf) {
  const QTypeInfo* qi = qtype_info(qtype);
  CHECK(qi && qi->bytes > 0);
  for (uint8_t& b : buf) b = (uint8_t) (rng = rng * 1664525u + 1013904223u, (rng >> 24) & 0xFFu);
  const size_t nb = buf.size() / qi->bytes;
  for (size_t i = 0; i < nb; i++) {
    uint8_t* blk = buf.data() + i * qi->bytes;
    const _Float16 d = (_Float16) (0.01f + std::fabs(uniform()) * 0.02f);
    if (qtype == QTYPE_Q2_K) {
      const _Float16 dm = (_Float16) (0.005f + std::fabs(uniform()) * 0.01f);
      std::memcpy(blk + 80, &d, 2);
      std::memcpy(blk + 82, &dm, 2);
    } else {
      std::memcpy(blk, &d, 2);
    }
  }
}

static void test_lifecycle(OsmosLedger* L) {
  char err[OSMOS_ERR] = "";
  const uint64_t before_v = ledger_vram_taken(L);
  const uint64_t before_r = ledger_ram_taken(L);

  /* Zeroed destroy + double destroy safety */
  Ds4StageRing r = {};
  ds4_stage_ring_destroy(&r);
  ds4_stage_ring_destroy(&r);

  /* Fake 4 units per layer, 2 layers: 2 MiB gate + 2 MiB up + 2 MiB down = 6 MiB/expert */
  std::vector<PoolUnit> units(8);
  for (auto& u : units) {
    u.n_parts = 3;
    u.part[0] = (PoolRange){-1, 0, 2u << 20};
    u.part[1] = (PoolRange){-1, 0, 2u << 20};
    u.part[2] = (PoolRange){-1, 0, 2u << 20};
  }
  CHECK(ds4_stage_ring_create(&r, L, units.data(), 0, 2, 4, 32, err));
  if (ledger_is_discrete(L)) {
    CHECK(r.slab_bytes >= r.max_expert_bytes && r.slab[0] && r.slab[1] && r.copy_st);
    CHECK(r.tab_h[0] && r.tab_h[1] && r.tab_d[0] && r.tab_d[1] && r.tab_cap > 0);
    CHECK(ledger_vram_taken(L) > before_v && ledger_ram_taken(L) > before_r);
  }
  ds4_stage_ring_destroy(&r);
  ds4_stage_ring_destroy(&r);
  CHECK(ledger_vram_taken(L) == before_v && ledger_ram_taken(L) == before_r && r.slab_bytes == 0 && !r.slab[0] &&
        !r.slab[1]);

  /* Tight VRAM fallback: expert size huge (1 TiB) -> gracefully inactive (slab_bytes == 0), returns true, 0 leaks */
  std::vector<PoolUnit> huge(1);
  huge[0].n_parts = 3;
  huge[0].part[0] = (PoolRange){-1, 0, 1ull << 40};
  huge[0].part[1] = (PoolRange){-1, 0, 1ull << 40};
  huge[0].part[2] = (PoolRange){-1, 0, 1ull << 40};
  CHECK(ds4_stage_ring_create(&r, L, huge.data(), 0, 1, 1, 32, err));
  CHECK(r.slab_bytes == 0 && !r.slab[0] && !r.slab[1] && ledger_vram_taken(L) == before_v &&
        ledger_ram_taken(L) == before_r);
  ds4_stage_ring_destroy(&r);
  CHECK(ledger_vram_taken(L) == before_v && ledger_ram_taken(L) == before_r);

  /* Tight host RAM fallback: ample VRAM, tiny host RAM -> gracefully inactive (slab_bytes == 0), returns true, 0 leaks */
  OsmosLedger* tight_ram = ledger_create_discrete(4ull << 30, 1ull << 20, 0);
  CHECK(tight_ram != NULL);
  CHECK(ds4_stage_ring_create(&r, tight_ram, units.data(), 0, 2, 4, 32, err));
  CHECK(r.slab_bytes == 0 && !r.slab[0] && !r.slab[1] && ledger_vram_taken(tight_ram) == 0 &&
        ledger_ram_taken(tight_ram) == 0);
  ds4_stage_ring_destroy(&r);
  ledger_destroy(tight_ram);
  std::printf("  Ds4StageRing lifecycle, zero-leak, and graceful tight-VRAM/RAM fallback ok\n");
}

static void test_staged_parity(OsmosLedger* L, uint32_t qtype, const char* name) {
  /* Small DS4-like dimensions (multiple of 256 & MM_TILE=16): 10 experts staged in 2-expert slabs (5 slabs = wraps!) */
  const uint32_t D = 512, FF = 256, NE = 10;
  const QTypeInfo* qi = qtype_info(qtype);
  CHECK(qi);
  const uint64_t gu_b = (uint64_t) FF * (D / qi->values) * qi->bytes;
  const uint64_t dn_b = (uint64_t) D * (FF / qi->values) * qi->bytes;
  const uint64_t ex_b = align256(gu_b) + align256(gu_b) + align256(dn_b);

  /* Force tiny 2-expert slabs via synthetic unit size check + explicit ring test */
  std::vector<PoolUnit> units(NE);
  for (uint32_t j = 0; j < NE; j++) {
    units[j].n_parts = 3;
    units[j].part[0] = (PoolRange){-1, 0, gu_b};
    units[j].part[1] = (PoolRange){-1, 0, gu_b};
    units[j].part[2] = (PoolRange){-1, 0, dn_b};
  }
  char err[OSMOS_ERR] = "";
  Ds4StageRing r = {};
  CHECK(ds4_stage_ring_create(&r, L, units.data(), 0, 1, NE, 64, err));
  if (!r.slab_bytes) {
    ds4_stage_ring_destroy(&r);
    std::printf("  %s staged parity skipped (ring inactive on non-discrete device)\n", name);
    return;
  }
  /* Clamp effective slab budget to 2 experts in test so we force 5-slab double-buffer wrap-around! */
  const uint64_t cap_per_slab = 2ull * ex_b;
  CHECK(r.slab_bytes >= cap_per_slab);

  const int32_t counts[NE] = {1, 3, 15, 16, 17, 32, 33, 5, 24, 48};
  uint32_t P = 0, slots = 0;
  std::vector<uint32_t> base(NE), slot0(NE);
  for (uint32_t j = 0; j < NE; j++) {
    base[j] = P;
    slot0[j] = slots;
    P += (uint32_t) counts[j];
    slots += ((uint32_t) counts[j] + MM_TILE - 1u) / MM_TILE * MM_TILE;
  }

  std::vector<uint8_t> h_raw(NE * ex_b);
  for (uint32_t j = 0; j < NE; j++) {
    std::vector<uint8_t> g(gu_b), u(gu_b), dn(dn_b);
    fill_quant_blocks(qtype, g);
    fill_quant_blocks(qtype, u);
    fill_quant_blocks(qtype, dn);
    std::memcpy(h_raw.data() + j * ex_b, g.data(), gu_b);
    std::memcpy(h_raw.data() + j * ex_b + align256(gu_b), u.data(), gu_b);
    std::memcpy(h_raw.data() + j * ex_b + 2 * align256(gu_b), dn.data(), dn_b);
  }
  uint8_t *h_pin = nullptr, *d_ref = nullptr;
  CHECK(hipHostMalloc(&h_pin, h_raw.size(), hipHostMallocPortable) == hipSuccess);
  CHECK(hipMalloc(&d_ref, h_raw.size()) == hipSuccess);
  std::memcpy(h_pin, h_raw.data(), h_raw.size());
  CHECK(hipMemcpy(d_ref, h_raw.data(), h_raw.size(), hipMemcpyHostToDevice) == hipSuccess);

  std::vector<float> h_xf((size_t) P * D), h_rwp(P);
  for (float& v : h_xf) v = uniform() * 0.5f;
  for (float& v : h_rwp) v = 0.25f + std::fabs(uniform());
  std::vector<int32_t> h_gidx(slots, -1), h_hidx(slots, -1);
  for (uint32_t j = 0; j < NE; j++)
    for (int32_t t = 0; t < counts[j]; t++) {
      h_gidx[slot0[j] + (uint32_t) t] = (int32_t) (base[j] + (uint32_t) t);
      h_hidx[slot0[j] + (uint32_t) t] = (int32_t) (base[j] + (uint32_t) t);
    }

  float *d_xf = nullptr, *d_rwp = nullptr, *d_ga = nullptr, *d_up = nullptr, *d_ye_ref = nullptr, *d_ye_got = nullptr;
  void* d_xe16 = nullptr;
  int32_t *d_gidx = nullptr, *d_hidx = nullptr, *d_ovf = nullptr;
  CHECK(hipMalloc(&d_xf, h_xf.size() * 4) == hipSuccess && hipMalloc(&d_rwp, P * 4) == hipSuccess);
  CHECK(hipMalloc(&d_ga, (size_t) P * FF * 4) == hipSuccess && hipMalloc(&d_up, (size_t) P * FF * 4) == hipSuccess);
  CHECK(hipMalloc(&d_ye_ref, (size_t) P * D * 4) == hipSuccess && hipMalloc(&d_ye_got, (size_t) P * D * 4) == hipSuccess);
  CHECK(hipMalloc(&d_xe16, (size_t) slots * D * 2) == hipSuccess);
  CHECK(hipMalloc(&d_gidx, slots * 4) == hipSuccess && hipMalloc(&d_hidx, slots * 4) == hipSuccess);
  CHECK(hipMalloc(&d_ovf, 8) == hipSuccess);
  CHECK(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_rwp, h_rwp.data(), P * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_gidx, h_gidx.data(), slots * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_hidx, h_hidx.data(), slots * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemset(d_ovf, 0, 8) == hipSuccess);

  /* Reference: direct VRAM mm_group_runs over all NE experts (sorted by ascending count) */
  std::vector<uint32_t> ord(NE);
  for (uint32_t j = 0; j < NE; j++) ord[j] = j;
  std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return counts[a] < counts[b]; });
  std::vector<const void*> rtab(3 * NE);
  std::vector<int32_t> rcnt(NE);
  std::vector<uint32_t> rxg(NE), ryg(NE), rxd(NE), ryd(NE);
  for (uint32_t p = 0; p < NE; p++) {
    uint32_t j = ord[p];
    rtab[p] = d_ref + j * ex_b;
    rtab[NE + p] = d_ref + j * ex_b + align256(gu_b);
    rtab[2 * NE + p] = d_ref + j * ex_b + 2 * align256(gu_b);
    rcnt[p] = counts[j];
    rxg[p] = slot0[j] * D, ryg[p] = base[j] * FF, rxd[p] = slot0[j] * FF, ryd[p] = base[j] * D;
  }
  const void** d_rtab = nullptr;
  int32_t* d_rcnt = nullptr;
  uint32_t *d_rxg = nullptr, *d_ryg = nullptr, *d_rxd = nullptr, *d_ryd = nullptr;
  CHECK(hipMalloc(&d_rtab, 3 * NE * sizeof(void*)) == hipSuccess && hipMalloc(&d_rcnt, NE * 4) == hipSuccess &&
        hipMalloc(&d_rxg, NE * 4) == hipSuccess && hipMalloc(&d_ryg, NE * 4) == hipSuccess &&
        hipMalloc(&d_rxd, NE * 4) == hipSuccess && hipMalloc(&d_ryd, NE * 4) == hipSuccess);
  CHECK(hipMemcpy(d_rtab, rtab.data(), 3 * NE * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_rcnt, rcnt.data(), NE * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_rxg, rxg.data(), NE * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_ryg, ryg.data(), NE * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_rxd, rxd.data(), NE * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_ryd, ryd.data(), NE * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(d_ye_ref, 0xFF, (size_t) P * D * 4) == hipSuccess);
  CHECK(mm_x16_rows(d_xf, D, d_gidx, slots, D, d_xe16, d_ovf, nullptr) &&
        mm_group_runs(qtype, d_rtab, rcnt.data(), d_rcnt, NE, FF, D, d_xe16, d_rxg, d_ga, d_ryg, FF, nullptr) &&
        mm_group_runs(qtype, d_rtab + NE, rcnt.data(), d_rcnt, NE, FF, D, d_xe16, d_rxg, d_up, d_ryg, FF, nullptr) &&
        ops_swiglu_x16_rows(d_ga, d_up, FF, 7.0f, d_rwp, d_hidx, slots, d_xe16, d_ovf, nullptr) &&
        mm_group_runs(qtype, d_rtab + 2 * NE, rcnt.data(), d_rcnt, NE, D, FF, d_xe16, d_rxd, d_ye_ref, d_ryd, D, nullptr));

  /* Candidate: double-buffered Ds4StageRing slabs (2 experts/slab -> 5 slabs) via ds4_stage_run_batch! */
  CHECK(hipMemset(d_ye_got, 0xFF, (size_t) P * D * 4) == hipSuccess);
  CHECK(hipMemset(d_ga, 0xFF, (size_t) P * FF * 4) == hipSuccess);
  CHECK(hipMemset(d_up, 0xFF, (size_t) P * FF * 4) == hipSuccess);
  const void *hg[NE], *hu[NE], *hd[NE];
  for (uint32_t j = 0; j < NE; j++) {
    hg[j] = h_pin + j * ex_b;
    hu[j] = h_pin + j * ex_b + align256(gu_b);
    hd[j] = h_pin + j * ex_b + 2 * align256(gu_b);
  }
  const Ds4StageJob job = {
      .q_gate = qtype, .q_up = qtype, .q_down = qtype,
      .D = D, .FF = FF, .clamp = 7.0f,
      .g_bytes = gu_b, .u_bytes = gu_b, .d_bytes = dn_b,
      .xf = d_xf, .rwp = d_rwp, .xe16 = d_xe16, .ga = d_ga, .upr = d_up, .ye = d_ye_got,
      .ovf = d_ovf,
      .gidx = h_gidx.data(), .hidx = h_hidx.data(),
      .base = base.data(), .slot0 = slot0.data(), .cnt = counts,
  };
  uint32_t cur_slot = 0;
  for (uint32_t b0 = 0; b0 < NE; b0 += 2) {
    uint32_t idx[2] = {b0, b0 + 1};
    const void *bg[2] = {hg[b0], hg[b0 + 1]}, *bu[2] = {hu[b0], hu[b0 + 1]}, *bd[2] = {hd[b0], hd[b0 + 1]};
    CHECK(ds4_stage_ring_run(&r, &job, idx, bg, bu, bd, 2, true, &cur_slot, err));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);

  std::vector<uint32_t> ref_b((size_t) P * D), got_b((size_t) P * D);
  CHECK(hipMemcpy(ref_b.data(), d_ye_ref, ref_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(got_b.data(), d_ye_got, got_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  size_t diffs = 0;
  for (size_t i = 0; i < ref_b.size(); i++)
    if (ref_b[i] != got_b[i]) diffs++;
  CHECK(diffs == 0);
  std::printf("  %s Ds4StageRing 5-slab double-buffered parity (P=%u): 0-ULP exact (0/%zu diffs)\n", name, P, ref_b.size());

  for (void* p : {(void*) d_ref, (void*) d_xf, (void*) d_rwp, (void*) d_ga, (void*) d_up, (void*) d_ye_ref,
                  (void*) d_ye_got, (void*) d_xe16, (void*) d_gidx, (void*) d_hidx, (void*) d_ovf,
                  (void*) d_rtab, (void*) d_rcnt, (void*) d_rxg, (void*) d_ryg, (void*) d_rxd, (void*) d_ryd})
    CHECK(hipFree(p) == hipSuccess);
  CHECK(hipHostFree(h_pin) == hipSuccess);
  ds4_stage_ring_destroy(&r);
}

static void test_staged_lane_parity(OsmosLedger* L, uint32_t qtype, const char* name) {
  /* Small-step decode lane staging: 10 experts across uneven counts (1..6), testing BOTH FULL and split GU+DN modes
     with forced 2-expert slab cap (5-slab wrap-around) against direct VRAM q8_experts -> strict 0-ULP exact! */
  const uint32_t D = 512, FF = 256, NE = 10, NTOK = 8;
  const QTypeInfo* qi = qtype_info(qtype);
  CHECK(qi);
  const uint64_t gu_b = (uint64_t) FF * (D / qi->values) * qi->bytes;
  const uint64_t dn_b = (uint64_t) D * (FF / qi->values) * qi->bytes;
  const uint64_t ex_b = align256(gu_b) + align256(gu_b) + align256(dn_b);

  std::vector<PoolUnit> units(NE);
  for (uint32_t j = 0; j < NE; j++) {
    units[j].n_parts = 3;
    units[j].part[0] = (PoolRange){-1, 0, gu_b};
    units[j].part[1] = (PoolRange){-1, 0, gu_b};
    units[j].part[2] = (PoolRange){-1, 0, dn_b};
  }
  char err[OSMOS_ERR] = "";
  Ds4StageRing r = {};
  CHECK(ds4_stage_ring_create(&r, L, units.data(), 0, 1, NE, 64, err));
  if (!r.slab_bytes) {
    ds4_stage_ring_destroy(&r);
    std::printf("  %s lane staged parity skipped (ring inactive on non-discrete device)\n", name);
    return;
  }
  /* Force 2-expert slab budget so 10 experts wrap the 2-slot double buffer 5 times */
  const uint64_t saved_sb = r.slab_bytes;
  r.slab_bytes = 2ull * ex_b;

  /* Sorted ascending by count (as fwd_lane_experts guarantees for each wave) */
  const int32_t counts[NE] = {1, 1, 1, 2, 2, 3, 3, 4, 4, 6};
  int32_t xrow[NE];
  uint32_t P = 0;
  for (uint32_t j = 0; j < NE; j++) {
    xrow[j] = (int32_t) P;
    P += (uint32_t) counts[j];
  }
  std::vector<int32_t> h_tok(P), h_pair(P);
  for (uint32_t p = 0; p < P; p++) {
    h_tok[p] = (int32_t) (p % NTOK);
    h_pair[p] = (int32_t) p;
  }
  std::vector<float> h_xf((size_t) NTOK * D), h_rw(P);
  for (float& v : h_xf) v = uniform() * 0.5f;
  for (float& v : h_rw) v = 0.25f + std::fabs(uniform());

  std::vector<uint8_t> h_raw(NE * ex_b);
  for (uint32_t j = 0; j < NE; j++) {
    std::vector<uint8_t> g(gu_b), u(gu_b), dn(dn_b);
    fill_quant_blocks(qtype, g);
    fill_quant_blocks(qtype, u);
    fill_quant_blocks(qtype, dn);
    std::memcpy(h_raw.data() + j * ex_b, g.data(), gu_b);
    std::memcpy(h_raw.data() + j * ex_b + align256(gu_b), u.data(), gu_b);
    std::memcpy(h_raw.data() + j * ex_b + 2 * align256(gu_b), dn.data(), dn_b);
  }
  uint8_t *h_pin = nullptr, *d_ref = nullptr;
  CHECK(hipHostMalloc(&h_pin, h_raw.size(), hipHostMallocPortable) == hipSuccess);
  CHECK(hipMalloc(&d_ref, h_raw.size()) == hipSuccess);
  std::memcpy(h_pin, h_raw.data(), h_raw.size());
  CHECK(hipMemcpy(d_ref, h_raw.data(), h_raw.size(), hipMemcpyHostToDevice) == hipSuccess);

  float *d_xf = nullptr, *d_rw = nullptr, *d_ga = nullptr, *d_up = nullptr, *d_hh = nullptr;
  float *d_ye_ref = nullptr, *d_ye_full = nullptr, *d_ye_split = nullptr, *d_xqd = nullptr, *d_hqd = nullptr;
  int8_t *d_xq = nullptr, *d_hq = nullptr;
  int32_t *d_tok = nullptr, *d_pair = nullptr, *d_cnt = nullptr, *d_xrow = nullptr;
  const void** d_rtab = nullptr;
  CHECK(hipMalloc(&d_xf, h_xf.size() * 4) == hipSuccess && hipMalloc(&d_rw, P * 4) == hipSuccess &&
        hipMalloc(&d_ga, (size_t) P * FF * 4) == hipSuccess && hipMalloc(&d_up, (size_t) P * FF * 4) == hipSuccess &&
        hipMalloc(&d_hh, (size_t) P * FF * 4) == hipSuccess &&
        hipMalloc(&d_ye_ref, (size_t) P * D * 4) == hipSuccess &&
        hipMalloc(&d_ye_full, (size_t) P * D * 4) == hipSuccess &&
        hipMalloc(&d_ye_split, (size_t) P * D * 4) == hipSuccess &&
        hipMalloc(&d_xq, (size_t) NTOK * D) == hipSuccess &&
        hipMalloc(&d_xqd, (size_t) NTOK * (D / LANE_Q8_VALUES) * 4) == hipSuccess &&
        hipMalloc(&d_hq, (size_t) P * FF) == hipSuccess &&
        hipMalloc(&d_hqd, (size_t) P * (FF / LANE_Q8_VALUES) * 4) == hipSuccess &&
        hipMalloc(&d_tok, P * 4) == hipSuccess && hipMalloc(&d_pair, P * 4) == hipSuccess &&
        hipMalloc(&d_cnt, NE * 4) == hipSuccess && hipMalloc(&d_xrow, NE * 4) == hipSuccess &&
        hipMalloc(&d_rtab, 3 * NE * sizeof(void*)) == hipSuccess);
  CHECK(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_rw, h_rw.data(), P * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_tok, h_tok.data(), P * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_pair, h_pair.data(), P * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_cnt, counts, NE * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_xrow, xrow, NE * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q8_round(d_xf, NTOK, D, D, d_xq, d_xqd, nullptr));

  std::vector<const void*> rtab(3 * NE);
  const void *hg[NE], *hu[NE], *hd[NE];
  for (uint32_t j = 0; j < NE; j++) {
    rtab[j] = d_ref + j * ex_b;
    rtab[NE + j] = d_ref + j * ex_b + align256(gu_b);
    rtab[2 * NE + j] = d_ref + j * ex_b + 2 * align256(gu_b);
    hg[j] = h_pin + j * ex_b;
    hu[j] = h_pin + j * ex_b + align256(gu_b);
    hd[j] = h_pin + j * ex_b + 2 * align256(gu_b);
  }
  CHECK(hipMemcpy(d_rtab, rtab.data(), 3 * NE * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);

  const bool fuse_h = q8_experts_round_fused(qtype, qtype, D, FF, Q8_ACT_LANE);
  const Q8Experts ref_e = {.gate_type = qtype, .up_type = qtype, .down_type = qtype,
                           .wg = d_rtab, .wu = d_rtab + NE, .wd = d_rtab + 2 * NE, .cnt = d_cnt, .xrow = d_xrow,
                           .xin = d_tok, .n = NE, .max_cnt = (uint32_t) counts[NE - 1], .h_cnt = counts,
                           .d = D, .ff = FF, .xq = d_xq, .xqd = d_xqd, .scale = d_rw, .win = d_pair, .lim = 7.0f,
                           .ga = d_ga, .up = d_up, .h = fuse_h ? nullptr : d_hh, .h_rows = P,
                           .hq = d_hq, .hqd = d_hqd, .y = d_ye_ref};
  CHECK(hipMemset(d_ye_ref, 0xFF, (size_t) P * D * 4) == hipSuccess);
  CHECK(q8_experts(&ref_e, nullptr));

  /* Candidate 1: DS4_STAGE_LANE_FULL across 5 slabs */
  CHECK(hipMemset(d_ye_full, 0xFF, (size_t) P * D * 4) == hipSuccess);
  CHECK(hipMemset(d_hq, 0x7F, (size_t) P * FF) == hipSuccess);
  Ds4StageLaneJob job = {.gate_type = qtype, .up_type = qtype, .down_type = qtype,
                         .D = D, .FF = FF, .picks = P, .g_bytes = gu_b, .u_bytes = gu_b, .d_bytes = dn_b,
                         .clamp = 7.0f, .q8 = true, .fused = true, .fuse_h = fuse_h,
                         .xin = d_tok, .win = d_pair, .scale = d_rw, .lane_x = nullptr, .lane_w = nullptr,
                         .xq = d_xq, .hq = d_hq, .xqd = d_xqd, .hqd = d_hqd,
                         .ga = d_ga, .upr = d_up, .hh = d_hh, .ye = d_ye_full};
  CHECK(ds4_stage_ring_lane(&r, &job, DS4_STAGE_LANE_FULL, hg, hu, hd, counts, xrow, NE, err));

  /* Candidate 2: Split DS4_STAGE_LANE_GU then DS4_STAGE_LANE_DN (mimicking sub-expert NVMe streaming) */
  CHECK(hipMemset(d_ye_split, 0xFF, (size_t) P * D * 4) == hipSuccess);
  CHECK(hipMemset(d_hq, 0x7F, (size_t) P * FF) == hipSuccess);
  job.ye = d_ye_split;
  CHECK(ds4_stage_ring_lane(&r, &job, DS4_STAGE_LANE_GU, hg, hu, nullptr, counts, xrow, NE, err));
  CHECK(ds4_stage_ring_lane(&r, &job, DS4_STAGE_LANE_DN, nullptr, nullptr, hd, counts, xrow, NE, err));
  CHECK(hipDeviceSynchronize() == hipSuccess);

  std::vector<uint32_t> ref_b((size_t) P * D), full_b((size_t) P * D), split_b((size_t) P * D);
  CHECK(hipMemcpy(ref_b.data(), d_ye_ref, ref_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(full_b.data(), d_ye_full, full_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(split_b.data(), d_ye_split, split_b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
  size_t diff_full = 0, diff_split = 0;
  for (size_t i = 0; i < ref_b.size(); i++) {
    if (ref_b[i] != full_b[i]) diff_full++;
    if (ref_b[i] != split_b[i]) diff_split++;
  }
  CHECK(diff_full == 0 && diff_split == 0);
  std::printf("  %s Ds4StageRing lane FULL & GU+DN 5-slab parity (P=%u): 0-ULP exact (0/%zu diffs)\n", name, P,
              ref_b.size());

  r.slab_bytes = saved_sb;
  for (void* p : {(void*) d_ref, (void*) d_xf, (void*) d_rw, (void*) d_ga, (void*) d_up, (void*) d_hh,
                  (void*) d_ye_ref, (void*) d_ye_full, (void*) d_ye_split, (void*) d_xq, (void*) d_xqd, (void*) d_hq,
                  (void*) d_hqd, (void*) d_tok, (void*) d_pair, (void*) d_cnt, (void*) d_xrow, (void*) d_rtab})
    CHECK(hipFree(p) == hipSuccess);
  CHECK(hipHostFree(h_pin) == hipSuccess);
  ds4_stage_ring_destroy(&r);
}

int main() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n < 1) return 77;
  char err[OSMOS_ERR] = "";
  OsmosLedger* L = ledger_create(0, err);
  CHECK(L != nullptr);
  std::printf("[test_ds4_stage_ring_gpu] start\n");
  test_lifecycle(L);
  test_staged_parity(L, QTYPE_Q2_K, "Q2_K");
  test_staged_parity(L, QTYPE_IQ3_XXS, "IQ3_XXS");
  test_staged_lane_parity(L, QTYPE_Q2_K, "Q2_K");
  test_staged_lane_parity(L, QTYPE_IQ3_XXS, "IQ3_XXS");
  ledger_destroy(L);
  std::printf("[test_ds4_stage_ring_gpu] ok\n");
  return 0;
}
