// Self-contained fixture-free GPU safety & edge-case tests for MiniCPM5 (mc5) kernels and entrypoints.
// Designed to fail on unpatched bugs before Wave A2 fixes land, then guard Waves B/C/D 0-ULP parity.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/mc5/forward.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/q4x/dflash.h"
}

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)
#define HIP_OK(c) do { hipError_t _e = (c); if (_e != hipSuccess) { \
  fprintf(stderr, "HIP %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); exit(1); } } while (0)

static float detf(uint32_t s) {
  s = s * 1664525u + 1013904223u;
  s ^= s >> 16;
  return ((int32_t)(s & 0x7fffffu) - 0x400000) / 4194304.0f;
}

static uint32_t fbits(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  return u;
}

// 1. MC5 forward NULL & fail-closed guards (mc5_forward_tap, mc5_forward_probe, mc5_kept, mc5_dspark_draft_all)
static void test_mc5_null_guards() {
  mc5_forward_tap(nullptr, nullptr, nullptr);
  mc5_forward_probe(nullptr, nullptr, nullptr);
  mc5_kept(nullptr, nullptr);
  char err[OSMOS_ERR];
  strcpy(err, "stale");
  int counts[1] = {7};
  // NULL forward with lanes == 0 MUST fail closed (previously returned true!)
  CHECK(!mc5_dspark_draft_all(nullptr, nullptr, nullptr, 0, 1, 0.0f, 0.0f, nullptr, nullptr, 1, counts, err));
  CHECK(err[0] != '\0' && strcmp(err, "stale") != 0);
  printf("  mc5 NULL & draft_all fail-closed guards ok\n");
}

// 2. q8_0_wave_store in q4x_qk_kv_put_runs: subnormal amax (1e-37f -> id=+INF -> -128 garbage) & NaN/eps guards
static void test_q4x_kv_subnormal_and_guards() {
  constexpr uint32_t H = 2, KV = 1, HD = 128, NT = 3;
  Q4xRope rope;
  CHECK(q4x_rope(HD, HD / 2, 5e6f, 32768, 32768, Q4X_THETA_HF, &rope));
  const uint64_t rb = q4x_kv_row_bytes(KV * HD);
  float *dq, *dk, *dv, *dqo;
  uint8_t *dkc, *dvc;
  HIP_OK(hipMalloc(&dq, NT * H * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dk, NT * KV * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dv, NT * KV * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dqo, NT * H * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dkc, NT * rb));
  HIP_OK(hipMalloc(&dvc, NT * rb));

  std::vector<float> hq(NT * H * HD, 0.0f);
  std::vector<float> hk(NT * KV * HD, 0.0f);
  std::vector<float> hv(NT * KV * HD, 0.0f);
  // Token 0: subnormal d = amax / 127 (~8e-40 -> 1/d = +INF); lane 0 = 1e-37, lanes 1..31 = 0.0f
  hk[0] = 1e-37f;
  hv[0] = 1e-37f;
  // Token 1: exact zeros
  // Token 2: NaN in block 0
  hv[2 * KV * HD + 0] = NAN;
  HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dk, hk.data(), hk.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dv, hv.data(), hv.size() * sizeof(float), hipMemcpyHostToDevice));

  Q4xQkKvRun run = {dq, dk, dv, dqo, nullptr, nullptr, dkc, dvc, NT, 0, nullptr, 0, nullptr};
  // Negative / NaN eps MUST be refused
  CHECK(!q4x_qk_kv_put_runs(&run, 1, H, KV, HD, &rope, nullptr, nullptr, -1.0f, nullptr));
  CHECK(!q4x_qk_kv_put_runs(&run, 1, H, KV, HD, &rope, nullptr, nullptr, NAN, nullptr));
  // Valid call
  CHECK(q4x_qk_kv_put_runs(&run, 1, H, KV, HD, &rope, nullptr, nullptr, 1e-6f, nullptr));
  HIP_OK(hipDeviceSynchronize());

  std::vector<uint8_t> hvc(NT * rb);
  HIP_OK(hipMemcpy(hvc.data(), dvc, hvc.size(), hipMemcpyDeviceToHost));
  // Token 0 block 0: subnormal amax must NOT produce -128 (0x80) garbage codes on zero lanes!
  for (int i = 0; i < 32; i++) {
    const int8_t code = (int8_t)hvc[2 + i];
    CHECK(code != -128);
  }
  // Token 2 block 0: NaN input must NOT be silently swallowed to finite 0 scale!
  uint16_t sc_bits = 0;
  memcpy(&sc_bits, hvc.data() + 2 * rb, 2);
  const float sc_f = __half2float(*(const __half *)&sc_bits);
  CHECK(std::isnan(sc_f));

  HIP_OK(hipFree(dq)); HIP_OK(hipFree(dk)); HIP_OK(hipFree(dv));
  HIP_OK(hipFree(dqo)); HIP_OK(hipFree(dkc)); HIP_OK(hipFree(dvc));
  printf("  q4x_qk_kv_put_runs subnormal, NaN propagation & eps guards ok\n");
}

// 3. lane_q8_inv subnormal amax (q8_round) & lane_exp(-huge) with MC5's lim = INFINITY (q8_gate_up)
static void test_lane_subnormal_and_inf_lim() {
  constexpr uint32_t COLS = 64, ROWS = 32;
  // 3a: q8_round with subnormal amax (1e-39f) -> lane_q8_inv must NOT produce +INF -> -128 codes
  float *dx, *dd;
  int8_t *dq;
  HIP_OK(hipMalloc(&dx, COLS * sizeof(float)));
  HIP_OK(hipMalloc(&dq, COLS * sizeof(int8_t)));
  HIP_OK(hipMalloc(&dd, (COLS / 32) * sizeof(float)));
  std::vector<float> hx(COLS, 0.0f);
  hx[0] = 1e-39f;
  HIP_OK(hipMemcpy(dx, hx.data(), COLS * sizeof(float), hipMemcpyHostToDevice));
  CHECK(q8_round(dx, 1, COLS, COLS, dq, dd, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<int8_t> hq(COLS);
  HIP_OK(hipMemcpy(hq.data(), dq, COLS * sizeof(int8_t), hipMemcpyDeviceToHost));
  for (uint32_t i = 0; i < COLS; i++) CHECK(hq[i] != -128);

  // 3b: q8_gate_up with lim = INFINITY and huge positive gate dot (~+1e12f) -> silu(g) must NOT be NaN!
  // Build one Q8_0 weight row with huge scale (65504) and q = 127 -> dot ~ 64 * 65504 * 127 * (huge x scale)
  const uint64_t wbytes = (uint64_t)ROWS * (COLS / 32) * 34;
  uint8_t *dwg, *dwu;
  HIP_OK(hipMalloc(&dwg, wbytes));
  HIP_OK(hipMalloc(&dwu, wbytes));
  std::vector<uint8_t> hwg(wbytes, 0), hwu(wbytes, 0);
  const __half big_h = __float2half(65504.0f);
  const __half one_h = __float2half(1.0f);
  for (uint32_t r = 0; r < ROWS; r++) {
    for (uint32_t b = 0; b < COLS / 32; b++) {
      uint8_t *pg = hwg.data() + (r * (COLS / 32) + b) * 34;
      uint8_t *pu = hwu.data() + (r * (COLS / 32) + b) * 34;
      memcpy(pg, &big_h, 2);
      memcpy(pu, &one_h, 2);
      memset(pg + 2, 127, 32);
      memset(pu + 2, 1, 32);
    }
  }
  HIP_OK(hipMemcpy(dwg, hwg.data(), wbytes, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dwu, hwu.data(), wbytes, hipMemcpyHostToDevice));
  std::vector<int8_t> hxq(COLS, 127);
  std::vector<float> hxd(COLS / 32, 1e6f); // g dot ~ 64 * 65504 * 127 * 127 * 1e6 > 1e16 -> -g overflows int k!
  HIP_OK(hipMemcpy(dq, hxq.data(), COLS, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dd, hxd.data(), (COLS / 32) * sizeof(float), hipMemcpyHostToDevice));

  const void **dwg_p, **dwu_p;
  int32_t *dcnt, *dxrow, *dxin;
  float *dscale, *dh;
  HIP_OK(hipMalloc(&dwg_p, sizeof(void *)));
  HIP_OK(hipMalloc(&dwu_p, sizeof(void *)));
  HIP_OK(hipMalloc(&dcnt, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dxrow, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dxin, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dscale, sizeof(float)));
  HIP_OK(hipMalloc(&dh, ROWS * sizeof(float)));
  const void *p_wg = dwg, *p_wu = dwu;
  int32_t c1 = 1, z0 = 0;
  float sc1 = 1.0f;
  HIP_OK(hipMemcpy(dwg_p, &p_wg, sizeof(void *), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dwu_p, &p_wu, sizeof(void *), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dcnt, &c1, sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dxrow, &z0, sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dxin, &z0, sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dscale, &sc1, sizeof(float), hipMemcpyHostToDevice));

  CHECK(q8_gate_up(QTYPE_Q8_0, dwg_p, dwu_p, dcnt, dxrow, dxin, nullptr, 1, 1, ROWS, COLS, dq, dd, dscale, INFINITY,
                   dh, ROWS, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> hh(ROWS);
  HIP_OK(hipMemcpy(hh.data(), dh, ROWS * sizeof(float), hipMemcpyDeviceToHost));
  for (uint32_t r = 0; r < ROWS; r++) CHECK(!std::isnan(hh[r]));

  HIP_OK(hipFree(dx)); HIP_OK(hipFree(dq)); HIP_OK(hipFree(dd));
  HIP_OK(hipFree(dwg)); HIP_OK(hipFree(dwu)); HIP_OK(hipFree(dwg_p)); HIP_OK(hipFree(dwu_p));
  HIP_OK(hipFree(dcnt)); HIP_OK(hipFree(dxrow)); HIP_OK(hipFree(dxin));
  HIP_OK(hipFree(dscale)); HIP_OK(hipFree(dh));
  printf("  lane_q8_inv subnormal & lane_exp(-huge) with lim=INFINITY ok\n");
}

// 4. q4x_expert_tiles fault propagation + ops_rms / route_tok_scored finiteness guards
static void test_tiles_fault_and_kernel_guards() {
  constexpr uint32_t E = 4, K = 2, N = 2, NK = N * K, D = 64, FFE = 64;
  Q4xExpertBounds bd;
  q4x_expert_bounds(NK, E, &bd);
  int32_t *didx, *dwhere, *dfault, *dcnt, *dgidx, *dhidx, *doff;
  uint32_t *dxg, *dyg, *dxd, *dyd;
  const void **dtab, **dp0, **dp1, **dp2;
  HIP_OK(hipMalloc(&didx, NK * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dwhere, NK * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dfault, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dcnt, bd.entries * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dxg, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dyg, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dxd, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dyd, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dgidx, bd.slots * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dhidx, bd.slots * sizeof(int32_t)));
  HIP_OK(hipMalloc(&doff, 3 * E * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dtab, 3 * E * sizeof(void *)));
  HIP_OK(hipMalloc(&dp0, bd.entries * sizeof(void *)));
  HIP_OK(hipMalloc(&dp1, bd.entries * sizeof(void *)));
  HIP_OK(hipMalloc(&dp2, bd.entries * sizeof(void *)));
  std::vector<const void *> htab(3 * E, (const void *)0x1000);
  HIP_OK(hipMemcpy(dtab, htab.data(), 3 * E * sizeof(void *), hipMemcpyHostToDevice));
  // Out-of-range expert pick (E + 3) MUST set *dfault = 1 and zero cnt
  int32_t bad_idx[NK] = {0, (int32_t)E + 3, 1, 2};
  int32_t zero = 0;
  HIP_OK(hipMemcpy(didx, bad_idx, sizeof bad_idx, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dfault, &zero, sizeof zero, hipMemcpyHostToDevice));
  Q4xExpertTiles et = {};
  et.tab[0] = dtab; et.tab[1] = dtab + E; et.tab[2] = dtab + 2 * E;
  et.cnt = dcnt; et.xg = dxg; et.yg = dyg; et.xd = dxd; et.yd = dyd;
  et.ptr[0] = dp0; et.ptr[1] = dp1; et.ptr[2] = dp2;
  et.gidx = dgidx; et.hidx = dhidx; et.where = dwhere; et.off = doff; et.fault = dfault;
  CHECK(q4x_expert_tiles(didx, NK, K, E, D, FFE, &et, nullptr));
  HIP_OK(hipDeviceSynchronize());
  int32_t got_fault = 0;
  HIP_OK(hipMemcpy(&got_fault, dfault, sizeof got_fault, hipMemcpyDeviceToHost));
  CHECK(got_fault == 1);

  // ops_rms / ops_rms_add_rms negative & NaN eps guards
  float *fx, *fy, *fw;
  HIP_OK(hipMalloc(&fx, D * sizeof(float)));
  HIP_OK(hipMalloc(&fy, D * sizeof(float)));
  HIP_OK(hipMalloc(&fw, D * sizeof(float)));
  CHECK(!ops_rms(fx, D, D, fw, -1.0f, 1, fy, D, nullptr));
  CHECK(!ops_rms(fx, D, D, fw, NAN, 1, fy, D, nullptr));
  CHECK(!ops_rms_add_rms(fx, fy, nullptr, fw, -1.0f, D, 1, fy, nullptr));
  CHECK(!ops_rms_add_rms(fx, fy, nullptr, fw, NAN, D, 1, fy, nullptr));
  // ops_router_scored NaN / Inf scale guards
  CHECK(!ops_router_scored(fx, fw, E, K, NAN, OPS_SCORE_SIGMOID, 1, didx, fy, nullptr));
  CHECK(!ops_router_scored(fx, fw, E, K, INFINITY, OPS_SCORE_SIGMOID, 1, didx, fy, nullptr));

  HIP_OK(hipFree(didx)); HIP_OK(hipFree(dwhere)); HIP_OK(hipFree(dfault));
  HIP_OK(hipFree(dcnt)); HIP_OK(hipFree(dxg)); HIP_OK(hipFree(dyg)); HIP_OK(hipFree(dxd)); HIP_OK(hipFree(dyd));
  HIP_OK(hipFree(dgidx)); HIP_OK(hipFree(dhidx)); HIP_OK(hipFree(doff));
  HIP_OK(hipFree(dtab)); HIP_OK(hipFree(dp0)); HIP_OK(hipFree(dp1)); HIP_OK(hipFree(dp2));
  HIP_OK(hipFree(fx)); HIP_OK(hipFree(fy)); HIP_OK(hipFree(fw));
  printf("  q4x_expert_tiles fault & kernel finiteness guards ok\n");
}

// 5. q4x_df_qk_rms_rope & q4x_df_k_rms_rope_ring_f16 finiteness guards & F16 rounding parity
static void test_dflash_kernel_safety() {
  constexpr uint32_t H = 32, KV = 2, HD = 128, NT = 4, RING = 16;
  float *dq, *dk, *dv, *dqw, *dkw;
  uint16_t *dkr, *dvr;
  int32_t *dpos;
  HIP_OK(hipMalloc(&dq, NT * H * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dk, NT * KV * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dv, NT * KV * HD * sizeof(float)));
  HIP_OK(hipMalloc(&dqw, HD * sizeof(float)));
  HIP_OK(hipMalloc(&dkw, HD * sizeof(float)));
  HIP_OK(hipMalloc(&dkr, RING * KV * HD * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dvr, RING * KV * HD * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dpos, NT * sizeof(int32_t)));

  // Negative / NaN eps and subnormal / <=1 base MUST be refused
  Q4xDfRingRun dr = {(float *)dkr, (float *)dvr, RING, 0, NT, 0};
  int32_t *dovf;
  HIP_OK(hipMalloc(&dovf, sizeof(int32_t)));
  CHECK(!q4x_df_qk_rms_rope(dq, dk, NT, H, KV, H * HD, KV * HD, dqw, dkw, -1.0f, dpos, 0, 5e6f, nullptr));
  CHECK(!q4x_df_qk_rms_rope(dq, dk, NT, H, KV, H * HD, KV * HD, dqw, dkw, NAN, dpos, 0, 5e6f, nullptr));
  CHECK(!q4x_df_k_rms_rope_ring_f16(&dr, 1, dk, dv, KV, KV * HD, dkw, -1.0f, 5e6f, dovf, nullptr));
  CHECK(!q4x_df_k_rms_rope_ring_f16(&dr, 1, dk, dv, KV, KV * HD, dkw, NAN, 5e6f, dovf, nullptr));
  CHECK(!q4x_df_k_rms_rope_ring_f16(&dr, 1, dk, dv, KV, KV * HD, dkw, 1e-6f, 1e-44f, dovf, nullptr));
  CHECK(!q4x_df_k_rms_rope_ring_f16(&dr, 1, dk, dv, KV, KV * HD, dkw, 1e-6f, 5e6f, nullptr, nullptr));  // no flag

  // attn_core ATTN_BLOCK_DRAFT (attn_df16) pos0 overflow refusal
  AttnCoreDesc ad = {};
  ad.heads = H; ad.kv_heads = KV; ad.dk = HD; ad.dv = HD;
  ad.k_rows = ATTN_ROWS_F16; ad.v_rows = ATTN_ROWS_F16;
  ad.window = RING; ad.scaling = 1.0f / sqrtf((float)HD);
  ad.block = ATTN_BLOCK_DRAFT; ad.slots = RING; ad.max_tokens = NT; ad.max_keys = RING + NT;
  const uint64_t sb = attn_core_scratch(&ad);
  void *dscr = nullptr;
  HIP_OK(hipMalloc(&dscr, sb));
  char err[OSMOS_ERR] = "";
  AttnCore *ac = attn_core_create(&ad, dscr, sb, err);
  CHECK(ac != nullptr);
  AttnStep stp = {};
  stp.q = dq; stp.n_tok = 4; stp.pos0 = INT32_MAX - 1; // pos0 + n_tok overflows int32!
  stp.out = dq;
  stp.keys.k = dkr; stp.keys.v = dvr; stp.keys.key0 = INT32_MAX - 1;
  stp.keys.own_k = dk; stp.keys.own_v = dv;
  CHECK(!attn_core_run_many(ac, &stp, 1, nullptr));
  attn_core_destroy(ac);

  HIP_OK(hipFree(dscr));
  HIP_OK(hipFree(dq)); HIP_OK(hipFree(dk)); HIP_OK(hipFree(dv));
  HIP_OK(hipFree(dqw)); HIP_OK(hipFree(dkw));
  HIP_OK(hipFree(dkr)); HIP_OK(hipFree(dvr)); HIP_OK(hipFree(dpos)); HIP_OK(hipFree(dovf));
  printf("  dflash kernel & attn_df16 safety guards ok\n");
}

// 6. mm_group_tile_runs_swiglu non-INK2 x16 0-ULP parity vs mm_group_tile_runs + ops_swiglu_x16_rows
static void test_mm_group_swiglu_parity() {
  constexpr uint32_t E = 4, K = 2, N = 24, NK = N * K, D = 128, FFE = 128;
  Q4xExpertBounds bd;
  q4x_expert_bounds(NK, E, &bd);
  const uint64_t slots16 = ((uint64_t)bd.slots + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const uint64_t w_one = (uint64_t)FFE * (D / 32) * 34;

  std::vector<uint8_t> hw(2 * E * w_one);
  for (uint32_t m = 0; m < 2 * E; m++) {
    for (uint32_t r = 0; r < FFE; r++) {
      for (uint32_t b = 0; b < D / 32; b++) {
        uint8_t *p = hw.data() + ((uint64_t)m * FFE + r) * (D / 32) * 34 + b * 34;
        const __half sc = __float2half(0.02f * (1.0f + fabsf(detf(m * 997u + r * 31u + b))));
        memcpy(p, &sc, 2);
        for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t)(int8_t)((int)(detf(m * 131u + r * 17u + b * 7u + i) * 90.0f));
      }
    }
  }
  std::vector<float> hx(N * D), hwt(NK);
  std::vector<int32_t> hidx(NK);
  for (uint32_t i = 0; i < N * D; i++) hx[i] = detf(i * 19u + 7u) * 2.0f;
  for (uint32_t t = 0; t < N; t++) {
    hidx[t * K + 0] = (int32_t)((t * 3u) % E);
    hidx[t * K + 1] = (int32_t)((t * 3u + 1u) % E);
    hwt[t * K + 0] = 0.6f + 0.1f * detf(t + 100u);
    hwt[t * K + 1] = 0.4f + 0.1f * detf(t + 200u);
  }

  uint8_t *dw;
  float *dx, *dwt, *dwsel, *dg, *du;
  int32_t *didx, *dwhere, *dfault, *dcnt, *dgidx, *dhidx, *dovf, *doff;
  uint32_t *dxg, *dyg, *dxd, *dyd;
  const void **dtab, **dp0, **dp1, **dp2;
  uint16_t *dx16, *dxe_ref, *dxe_fus;
  HIP_OK(hipMalloc(&dw, hw.size()));
  HIP_OK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&dx, N * D * sizeof(float)));
  HIP_OK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&dwt, NK * sizeof(float)));
  HIP_OK(hipMemcpy(dwt, hwt.data(), hwt.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&dwsel, NK * sizeof(float)));
  HIP_OK(hipMalloc(&dg, NK * FFE * sizeof(float)));
  HIP_OK(hipMalloc(&du, NK * FFE * sizeof(float)));
  HIP_OK(hipMalloc(&didx, NK * sizeof(int32_t)));
  HIP_OK(hipMemcpy(didx, hidx.data(), hidx.size() * sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&dwhere, NK * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dfault, sizeof(int32_t)));
  HIP_OK(hipMemset(dfault, 0, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dcnt, bd.entries * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dxg, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dyg, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dxd, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dyd, bd.entries * sizeof(uint32_t)));
  HIP_OK(hipMalloc(&dgidx, bd.slots * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dhidx, bd.slots * sizeof(int32_t)));
  HIP_OK(hipMalloc(&doff, 3 * E * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dtab, 3 * E * sizeof(void *)));
  HIP_OK(hipMalloc(&dp0, bd.entries * sizeof(void *)));
  HIP_OK(hipMalloc(&dp1, bd.entries * sizeof(void *)));
  HIP_OK(hipMalloc(&dp2, bd.entries * sizeof(void *)));
  HIP_OK(hipMalloc(&dovf, sizeof(int32_t)));
  HIP_OK(hipMemset(dovf, 0, sizeof(int32_t)));
  const uint64_t n16 = ((uint64_t)N + MM_TILE - 1u) / MM_TILE * MM_TILE;
  HIP_OK(hipMalloc(&dx16, n16 * D * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dxe_ref, slots16 * FFE * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dxe_fus, slots16 * FFE * sizeof(uint16_t)));
  HIP_OK(hipMemset(dxe_ref, 0x55, slots16 * FFE * sizeof(uint16_t)));
  HIP_OK(hipMemset(dxe_fus, 0x55, slots16 * FFE * sizeof(uint16_t)));

  std::vector<const void *> htab(3 * E);
  for (uint32_t e = 0; e < E; e++) {
    htab[e] = dw + (uint64_t)e * w_one;
    htab[E + e] = dw + (uint64_t)(E + e) * w_one;
    htab[2 * E + e] = dw + (uint64_t)e * w_one;
  }
  HIP_OK(hipMemcpy(dtab, htab.data(), 3 * E * sizeof(void *), hipMemcpyHostToDevice));
  Q4xExpertTiles et = {};
  et.tab[0] = dtab; et.tab[1] = dtab + E; et.tab[2] = dtab + 2 * E;
  et.cnt = dcnt; et.xg = dxg; et.yg = dyg; et.xd = dxd; et.yd = dyd;
  et.ptr[0] = dp0; et.ptr[1] = dp1; et.ptr[2] = dp2;
  et.gidx = dgidx; et.hidx = dhidx; et.where = dwhere; et.off = doff; et.fault = dfault;

  CHECK(q4x_expert_tiles(didx, NK, K, E, D, FFE, &et, nullptr));
  // Reference path: mm_x16_rows + 2x mm_group_tile_runs + ops_swiglu_x16_rows (using hidx/wsel)
  std::vector<int32_t> hwhere(NK);
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(hwhere.data(), dwhere, NK * sizeof(int32_t), hipMemcpyDeviceToHost));
  std::vector<float> hwsel(NK);
  for (uint32_t i = 0; i < NK; i++) hwsel[hwhere[i]] = hwt[i];
  HIP_OK(hipMemcpy(dwsel, hwsel.data(), NK * sizeof(float), hipMemcpyHostToDevice));

  CHECK(mm_x16_rows(dx, D, et.gidx, bd.slots, D, dxe_ref, dovf, nullptr));
  CHECK(mm_group_tile_runs(QTYPE_Q8_0, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, N, FFE, D, dxe_ref,
                           et.xg, dg, et.yg, nullptr));
  CHECK(mm_group_tile_runs(QTYPE_Q8_0, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, N, FFE, D, dxe_ref,
                           et.xg, du, et.yg, nullptr));
  CHECK(ops_swiglu_x16_rows(dg, du, FFE, INFINITY, dwsel, et.hidx, bd.slots, dxe_ref, dovf, nullptr));

  // Fused path: mm_x16_whole + mm_group_tile_runs_swiglu
  CHECK(mm_x16_whole(dx, D, N, D, dx16, dovf, nullptr));
  CHECK(mm_group_tile_runs_swiglu(QTYPE_Q8_0, et.ptr[0], et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, N, FFE,
                                  D, dx16, et.xg, et.gidx, dwsel, et.yg, INFINITY, dxe_fus, dovf, nullptr));
  HIP_OK(hipDeviceSynchronize());

  std::vector<uint16_t> href(slots16 * FFE), hfus(slots16 * FFE);
  HIP_OK(hipMemcpy(href.data(), dxe_ref, href.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(hfus.data(), dxe_fus, hfus.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
  // Check bit-exactness across all live slots (compare via down projection or direct non-pad elements)
  std::vector<int32_t> hhidx(bd.slots);
  HIP_OK(hipMemcpy(hhidx.data(), dhidx, bd.slots * sizeof(int32_t), hipMemcpyDeviceToHost));
  int diffs = 0;
  for (uint32_t s = 0; s < bd.slots; s++) {
    if (hhidx[s] < 0) continue;
    for (uint32_t c = 0; c < FFE; c++) {
      const uint64_t idx16 = ((uint64_t)s / 16) * (16 * FFE) + ((uint64_t)c / 16) * 256 + (s % 16) * 16 + (c % 16);
      if (href[idx16] != hfus[idx16]) diffs++;
    }
  }
  if (diffs) {
    fprintf(stderr, "FAIL mm_group_tile_runs_swiglu non-INK2 parity: %d f16 bit diffs\n", diffs);
    exit(1);
  }

  HIP_OK(hipFree(dw)); HIP_OK(hipFree(dx)); HIP_OK(hipFree(dwt)); HIP_OK(hipFree(dwsel));
  HIP_OK(hipFree(dg)); HIP_OK(hipFree(du)); HIP_OK(hipFree(didx)); HIP_OK(hipFree(dwhere));
  HIP_OK(hipFree(dfault)); HIP_OK(hipFree(dcnt)); HIP_OK(hipFree(dxg)); HIP_OK(hipFree(dyg));
  HIP_OK(hipFree(dxd)); HIP_OK(hipFree(dyd)); HIP_OK(hipFree(dgidx)); HIP_OK(hipFree(dhidx));
  HIP_OK(hipFree(doff)); HIP_OK(hipFree(dtab)); HIP_OK(hipFree(dp0)); HIP_OK(hipFree(dp1));
  HIP_OK(hipFree(dp2)); HIP_OK(hipFree(dovf)); HIP_OK(hipFree(dx16)); HIP_OK(hipFree(dxe_ref));
  HIP_OK(hipFree(dxe_fus));
  printf("  mm_group_tile_runs_swiglu non-INK2 0-ULP parity ok\n");
}

// 7. Wave B: ops_rms_add_rms_x16_q8 0-ULP parity vs ops_rms_add_rms_x16 + q8_round
static void test_rms_add_rms_x16_q8_parity() {
  const uint32_t dims[2] = {2048, 3072};
  const uint32_t row_cases[2] = {1, 17};
  for (uint32_t dim : dims) {
    for (uint32_t rows : row_cases) {
      for (int with_post = 0; with_post < 2; with_post++) {
        const uint32_t trows = (rows + MM_TILE - 1u) / MM_TILE * MM_TILE;
        const uint32_t nblk = dim / 32u;
        std::vector<float> hh(rows * dim), hy(rows * dim), hwp(dim), hwn(dim);
        for (uint32_t i = 0; i < rows * dim; i++) {
          hh[i] = detf(i * 17u + rows * 7u + dim) * 1.5f;
          hy[i] = detf(i * 29u + rows * 13u + 3u) * 0.7f;
        }
        for (uint32_t i = 0; i < dim; i++) {
          hwp[i] = 0.8f + 0.4f * detf(i * 11u + 5u);
          hwn[i] = 0.9f + 0.3f * detf(i * 23u + 9u);
        }
        float *dh1, *dh2, *dy1, *dy2, *dwp, *dwn, *dxn1, *dxn2, *dxqd1, *dxqd2;
        uint16_t *dx16_1, *dx16_2;
        int8_t *dxq1, *dxq2;
        int32_t *dov1, *dov2;
        HIP_OK(hipMalloc(&dh1, hh.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dh2, hh.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dy1, hy.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dy2, hy.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dwp, dim * sizeof(float)));
        HIP_OK(hipMalloc(&dwn, dim * sizeof(float)));
        HIP_OK(hipMalloc(&dxn1, hh.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dxn2, hh.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dx16_1, trows * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dx16_2, trows * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dxq1, rows * dim * sizeof(int8_t)));
        HIP_OK(hipMalloc(&dxq2, rows * dim * sizeof(int8_t)));
        HIP_OK(hipMalloc(&dxqd1, rows * nblk * sizeof(float)));
        HIP_OK(hipMalloc(&dxqd2, rows * nblk * sizeof(float)));
        HIP_OK(hipMalloc(&dov1, sizeof(int32_t)));
        HIP_OK(hipMalloc(&dov2, sizeof(int32_t)));
        HIP_OK(hipMemcpy(dh1, hh.data(), hh.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dh2, hh.data(), hh.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dy1, hy.data(), hy.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dy2, hy.data(), hy.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dwp, hwp.data(), dim * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dwn, hwn.data(), dim * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemset(dx16_1, 0x55, trows * dim * sizeof(uint16_t)));
        HIP_OK(hipMemset(dx16_2, 0x55, trows * dim * sizeof(uint16_t)));
        HIP_OK(hipMemset(dov1, 0, sizeof(int32_t)));
        HIP_OK(hipMemset(dov2, 0, sizeof(int32_t)));

        const float *wp = with_post ? dwp : nullptr;
        CHECK(ops_rms_add_rms_x16(dh1, dy1, wp, dwn, 1e-6f, dim, rows, dxn1, dx16_1, dov1, nullptr));
        CHECK(q8_round(dxn1, rows, dim, dim, dxq1, dxqd1, nullptr));
        CHECK(ops_rms_add_rms_x16_q8(dh2, dy2, wp, dwn, 1e-6f, dim, rows, dxn2, dx16_2, dov2, dxq2, dxqd2, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<float> oh1(rows * dim), oh2(rows * dim), ox1(rows * dim), ox2(rows * dim);
        std::vector<float> od1(rows * nblk), od2(rows * nblk);
        std::vector<uint16_t> o16_1(trows * dim), o16_2(trows * dim);
        std::vector<int8_t> oq1(rows * dim), oq2(rows * dim);
        int32_t ov1 = 0, ov2 = 0;
        HIP_OK(hipMemcpy(oh1.data(), dh1, oh1.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(oh2.data(), dh2, oh2.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(ox1.data(), dxn1, ox1.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(ox2.data(), dxn2, ox2.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(o16_1.data(), dx16_1, o16_1.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(o16_2.data(), dx16_2, o16_2.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(oq1.data(), dxq1, oq1.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(oq2.data(), dxq2, oq2.size(), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(od1.data(), dxqd1, od1.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(od2.data(), dxqd2, od2.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&ov1, dov1, sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&ov2, dov2, sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK(ov1 == ov2);
        for (size_t i = 0; i < oh1.size(); i++) CHECK(fbits(oh1[i]) == fbits(oh2[i]));
        for (size_t i = 0; i < ox1.size(); i++) CHECK(fbits(ox1[i]) == fbits(ox2[i]));
        for (size_t i = 0; i < o16_1.size(); i++) CHECK(o16_1[i] == o16_2[i]);
        for (size_t i = 0; i < oq1.size(); i++) CHECK(oq1[i] == oq2[i]);
        for (size_t i = 0; i < od1.size(); i++) CHECK(fbits(od1[i]) == fbits(od2[i]));

        HIP_OK(hipFree(dh1)); HIP_OK(hipFree(dh2)); HIP_OK(hipFree(dy1)); HIP_OK(hipFree(dy2));
        HIP_OK(hipFree(dwp)); HIP_OK(hipFree(dwn)); HIP_OK(hipFree(dxn1)); HIP_OK(hipFree(dxn2));
        HIP_OK(hipFree(dx16_1)); HIP_OK(hipFree(dx16_2)); HIP_OK(hipFree(dxq1)); HIP_OK(hipFree(dxq2));
        HIP_OK(hipFree(dxqd1)); HIP_OK(hipFree(dxqd2)); HIP_OK(hipFree(dov1)); HIP_OK(hipFree(dov2));
      }
    }
  }
  printf("  ops_rms_add_rms_x16_q8 0-ULP parity ok\n");
}

// 8. Wave B: ops_gather_sum_add_rms_x16 0-ULP parity vs ops_gather_sum_add + ops_rms_add_rms[_x16] + strided tap copy
static void test_gather_sum_add_rms_x16_parity() {
  constexpr uint32_t K = 8, NTAPS = 5, TAP_IDX = 2;
  const uint32_t dims[2] = {2048, 3072};
  const uint32_t n_cases[4] = {1, 7, 16, 37};
  for (uint32_t dim : dims) {
    for (uint32_t n : n_cases) {
      for (int mode = 0; mode < 4; mode++) {
        // mode 0: next+x16+tap; mode 1: next+x16, no tap; mode 2: next only (no x16)+tap; mode 3: last layer (no next)+tap
        const bool has_next = mode < 3;
        const bool has_x16 = mode < 2;
        const bool has_tap = mode != 1;
        const uint32_t nk = n * K;
        const uint32_t trows = (n + MM_TILE - 1u) / MM_TILE * MM_TILE;
        const uint32_t tap_stride = NTAPS * dim;
        std::vector<float> hh(n * dim), hsrc(nk * dim), hadd(n * dim), hwn(dim);
        std::vector<int32_t> hidx(nk);
        for (uint32_t i = 0; i < n * dim; i++) {
          hh[i] = detf(i * 13u + n * 7u + dim) * 2.0f;
          hadd[i] = detf(i * 31u + n * 3u + 11u) * 0.8f;
        }
        for (uint32_t i = 0; i < nk * dim; i++) hsrc[i] = detf(i * 19u + 5u) * 0.3f;
        for (uint32_t i = 0; i < dim; i++) hwn[i] = 0.85f + 0.3f * detf(i * 7u + 1u);
        for (uint32_t i = 0; i < nk; i++) hidx[i] = (int32_t)((i * 7u + 3u) % nk);

        float *dh1, *dh2, *dsrc, *dadd, *dy, *dwn, *dxn1, *dxn2, *dtap1, *dtap2;
        int32_t *didx, *dov1, *dov2;
        uint16_t *dx16_1, *dx16_2;
        HIP_OK(hipMalloc(&dh1, hh.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dh2, hh.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dsrc, hsrc.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dadd, hadd.size() * sizeof(float)));
        HIP_OK(hipMalloc(&dy, n * dim * sizeof(float)));
        HIP_OK(hipMalloc(&dwn, dim * sizeof(float)));
        HIP_OK(hipMalloc(&dxn1, n * dim * sizeof(float)));
        HIP_OK(hipMalloc(&dxn2, n * dim * sizeof(float)));
        HIP_OK(hipMalloc(&dtap1, (size_t)n * tap_stride * sizeof(float)));
        HIP_OK(hipMalloc(&dtap2, (size_t)n * tap_stride * sizeof(float)));
        HIP_OK(hipMalloc(&didx, nk * sizeof(int32_t)));
        HIP_OK(hipMalloc(&dov1, sizeof(int32_t)));
        HIP_OK(hipMalloc(&dov2, sizeof(int32_t)));
        HIP_OK(hipMalloc(&dx16_1, trows * dim * sizeof(uint16_t)));
        HIP_OK(hipMalloc(&dx16_2, trows * dim * sizeof(uint16_t)));

        HIP_OK(hipMemcpy(dh1, hh.data(), hh.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dh2, hh.data(), hh.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dsrc, hsrc.data(), hsrc.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dadd, hadd.data(), hadd.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dwn, hwn.data(), dim * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(didx, hidx.data(), nk * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMemset(dtap1, 0x33, (size_t)n * tap_stride * sizeof(float)));
        HIP_OK(hipMemset(dtap2, 0x33, (size_t)n * tap_stride * sizeof(float)));
        HIP_OK(hipMemset(dx16_1, 0x55, trows * dim * sizeof(uint16_t)));
        HIP_OK(hipMemset(dx16_2, 0x55, trows * dim * sizeof(uint16_t)));
        HIP_OK(hipMemset(dov1, 0, sizeof(int32_t)));
        HIP_OK(hipMemset(dov2, 0, sizeof(int32_t)));

        // Reference path
        CHECK(ops_gather_sum_add(dy, dsrc, didx, K, n, dim, dadd, nullptr));
        if (has_next && has_x16)
          CHECK(ops_rms_add_rms_x16(dh1, dy, nullptr, dwn, 1e-6f, dim, n, dxn1, dx16_1, dov1, nullptr));
        else
          CHECK(ops_rms_add_rms(dh1, dy, nullptr, has_next ? dwn : nullptr, 1e-6f, dim, n, dxn1, nullptr));
        if (has_tap)
          HIP_OK(hipMemcpy2DAsync(dtap1 + (uint64_t)TAP_IDX * dim, (uint64_t)tap_stride * sizeof(float), dh1,
                                  (uint64_t)dim * sizeof(float), (uint64_t)dim * sizeof(float), n,
                                  hipMemcpyDeviceToDevice, nullptr));

        // Fused path
        CHECK(ops_gather_sum_add_rms_x16(dh2, dsrc, didx, K, n, dim, dadd, has_next ? dwn : nullptr, 1e-6f,
                                         has_next ? dxn2 : nullptr, has_x16 ? dx16_2 : nullptr,
                                         has_x16 ? dov2 : nullptr,
                                         has_tap ? dtap2 + (uint64_t)TAP_IDX * dim : nullptr,
                                         has_tap ? tap_stride : 0u, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<float> oh1(n * dim), oh2(n * dim);
        HIP_OK(hipMemcpy(oh1.data(), dh1, oh1.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(oh2.data(), dh2, oh2.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < oh1.size(); i++) CHECK(fbits(oh1[i]) == fbits(oh2[i]));
        if (has_next) {
          std::vector<float> ox1(n * dim), ox2(n * dim);
          HIP_OK(hipMemcpy(ox1.data(), dxn1, ox1.size() * sizeof(float), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(ox2.data(), dxn2, ox2.size() * sizeof(float), hipMemcpyDeviceToHost));
          for (size_t i = 0; i < ox1.size(); i++) CHECK(fbits(ox1[i]) == fbits(ox2[i]));
        }
        if (has_x16) {
          std::vector<uint16_t> o16_1(trows * dim), o16_2(trows * dim);
          int32_t ov1 = 0, ov2 = 0;
          HIP_OK(hipMemcpy(o16_1.data(), dx16_1, o16_1.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(o16_2.data(), dx16_2, o16_2.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(&ov1, dov1, sizeof(int32_t), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(&ov2, dov2, sizeof(int32_t), hipMemcpyDeviceToHost));
          CHECK(ov1 == ov2);
          for (size_t i = 0; i < o16_1.size(); i++) CHECK(o16_1[i] == o16_2[i]);
        }
        if (has_tap) {
          std::vector<float> ot1((size_t)n * tap_stride), ot2((size_t)n * tap_stride);
          HIP_OK(hipMemcpy(ot1.data(), dtap1, ot1.size() * sizeof(float), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(ot2.data(), dtap2, ot2.size() * sizeof(float), hipMemcpyDeviceToHost));
          for (size_t i = 0; i < ot1.size(); i++) CHECK(fbits(ot1[i]) == fbits(ot2[i]));
        }

        HIP_OK(hipFree(dh1)); HIP_OK(hipFree(dh2)); HIP_OK(hipFree(dsrc)); HIP_OK(hipFree(dadd));
        HIP_OK(hipFree(dy)); HIP_OK(hipFree(dwn)); HIP_OK(hipFree(dxn1)); HIP_OK(hipFree(dxn2));
        HIP_OK(hipFree(dtap1)); HIP_OK(hipFree(dtap2)); HIP_OK(hipFree(didx));
        HIP_OK(hipFree(dov1)); HIP_OK(hipFree(dov2)); HIP_OK(hipFree(dx16_1)); HIP_OK(hipFree(dx16_2));
      }
    }
  }
  printf("  ops_gather_sum_add_rms_x16 0-ULP parity ok\n");
}

// 9. Wave B: q4x_qk_kv_put_runs no-norm HD=128 (GQ=2/4/8, in-place q==qfull, paged) 0-ULP parity vs q4x_qk + q4x_kv_put
static void test_qk_kv_put_nonorm128_parity() {
  constexpr uint32_t H = 32, KV = 2, HD = 128, PAGE = 16;
  Q4xRope rope;
  CHECK(q4x_rope(HD, HD / 2, 5e6f, 32768, 32768, Q4X_THETA_HF, &rope));
  const uint64_t rb = q4x_kv_row_bytes(KV * HD);
  // 3 cases exercising GQ=2 (1 run x 1 tok), GQ=4 (3 runs total 12 toks), GQ=8 (2 runs: 36 + 8 toks)
  struct Case { uint32_t runs; uint32_t lens[3]; int32_t pos0[3]; bool paged; };
  const Case cases[3] = {
      {1, {1, 0, 0}, {17, 0, 0}, false},
      {3, {4, 5, 3}, {12, 31, 7}, true},
      {2, {36, 8, 0}, {5, 19, 0}, true},
  };
  for (const Case &c : cases) {
    uint32_t ntot = 0, max_end = 0;
    for (uint32_t r = 0; r < c.runs; r++) {
      ntot += c.lens[r];
      const uint32_t end = (uint32_t)c.pos0[r] + c.lens[r];
      if (end > max_end) max_end = end;
    }
    const uint32_t npages = (max_end + PAGE - 1u) / PAGE;
    const uint32_t pool_rows = c.runs * npages * PAGE;

    std::vector<float> hq(ntot * H * HD), hk(ntot * KV * HD), hv(ntot * KV * HD);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = detf((uint32_t)i * 11u + c.runs) * 2.0f;
    for (size_t i = 0; i < hk.size(); i++) hk[i] = detf((uint32_t)i * 17u + 3u) * 1.7f;
    for (size_t i = 0; i < hv.size(); i++) hv[i] = detf((uint32_t)i * 23u + 9u) * 1.3f;

    float *dq_ref, *dk_ref, *dq_fus, *dk_in, *dv_in;
    uint8_t *dkc_ref, *dvc_ref, *dkc_fus, *dvc_fus;
    int32_t *dbt;
    HIP_OK(hipMalloc(&dq_ref, hq.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dk_ref, hk.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dq_fus, hq.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dk_in, hk.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dv_in, hv.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dkc_ref, (size_t)pool_rows * rb));
    HIP_OK(hipMalloc(&dvc_ref, (size_t)pool_rows * rb));
    HIP_OK(hipMalloc(&dkc_fus, (size_t)pool_rows * rb));
    HIP_OK(hipMalloc(&dvc_fus, (size_t)pool_rows * rb));
    HIP_OK(hipMalloc(&dbt, c.runs * npages * sizeof(int32_t)));
    HIP_OK(hipMemcpy(dq_ref, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dq_fus, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dk_in, hk.data(), hk.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dv_in, hv.data(), hv.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(dkc_ref, 0x22, (size_t)pool_rows * rb));
    HIP_OK(hipMemset(dvc_ref, 0x22, (size_t)pool_rows * rb));
    HIP_OK(hipMemset(dkc_fus, 0x22, (size_t)pool_rows * rb));
    HIP_OK(hipMemset(dvc_fus, 0x22, (size_t)pool_rows * rb));

    std::vector<int32_t> hbt(c.runs * npages);
    for (uint32_t r = 0; r < c.runs; r++)
      for (uint32_t p = 0; p < npages; p++)
        hbt[r * npages + p] = (int32_t)((r * npages + (npages - 1u - p)) % (c.runs * npages));
    HIP_OK(hipMemcpy(dbt, hbt.data(), hbt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    // Reference: q4x_qk per run + q4x_kv_put_runs (with k_out != NULL)
    Q4xKvPutRun kpr[3];
    Q4xQkKvRun qkr[3];
    uint32_t off = 0;
    for (uint32_t r = 0; r < c.runs; r++) {
      const uint64_t oq = (uint64_t)off * H * HD, okv = (uint64_t)off * KV * HD;
      const uint64_t cache_off = c.paged ? 0 : (uint64_t)r * npages * PAGE * rb;
      CHECK(q4x_qk(dq_ref + oq, dk_in + okv, c.lens[r], H, KV, HD, &rope, nullptr, nullptr, 0.0f, c.pos0[r],
                   dq_ref + oq, nullptr, dk_ref + okv, nullptr));
      kpr[r] = {dk_ref + okv, dv_in + okv, dkc_ref + cache_off, dvc_ref + cache_off, c.lens[r], c.pos0[r],
                c.paged ? dbt + r * npages : nullptr, c.paged ? PAGE : 0u};
      qkr[r] = {dq_fus + oq, dk_in + okv, dv_in + okv, dq_fus + oq, nullptr, nullptr,
                dkc_fus + cache_off, dvc_fus + cache_off, c.lens[r], c.pos0[r],
                c.paged ? dbt + r * npages : nullptr, c.paged ? PAGE : 0u, nullptr};
      off += c.lens[r];
    }
    CHECK(q4x_kv_put_runs(kpr, c.runs, KV * HD, nullptr));
    CHECK(q4x_qk_kv_put_runs(qkr, c.runs, H, KV, HD, &rope, nullptr, nullptr, 0.0f, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> oq1(hq.size()), oq2(hq.size());
    std::vector<uint8_t> ok1((size_t)pool_rows * rb), ok2((size_t)pool_rows * rb);
    std::vector<uint8_t> ov1((size_t)pool_rows * rb), ov2((size_t)pool_rows * rb);
    HIP_OK(hipMemcpy(oq1.data(), dq_ref, oq1.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(oq2.data(), dq_fus, oq2.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ok1.data(), dkc_ref, ok1.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ok2.data(), dkc_fus, ok2.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ov1.data(), dvc_ref, ov1.size(), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ov2.data(), dvc_fus, ov2.size(), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < oq1.size(); i++) CHECK(fbits(oq1[i]) == fbits(oq2[i]));
    CHECK(memcmp(ok1.data(), ok2.data(), ok1.size()) == 0);
    CHECK(memcmp(ov1.data(), ov2.data(), ov1.size()) == 0);

    HIP_OK(hipFree(dq_ref)); HIP_OK(hipFree(dk_ref)); HIP_OK(hipFree(dq_fus));
    HIP_OK(hipFree(dk_in)); HIP_OK(hipFree(dv_in));
    HIP_OK(hipFree(dkc_ref)); HIP_OK(hipFree(dvc_ref));
    HIP_OK(hipFree(dkc_fus)); HIP_OK(hipFree(dvc_fus)); HIP_OK(hipFree(dbt));
  }
  printf("  q4x_qk_kv_put_runs no-norm HD=128 (GQ=2/4/8, paged, in-place) 0-ULP parity ok\n");
}

// 10. Wave C: q4x_expert_tiles fused wtok -> wsel scatter (inline n<=256 and place_kernel n=1024 + mismatch refusal)
static void test_expert_tiles_scatter_parity() {
  constexpr uint32_t E = 64, K = 8, D = 128, FFE = 128;
  const uint32_t tok_cases[2] = {16, 128}; // nk = 128 (inline) and 1024 (place_kernel)
  for (uint32_t N : tok_cases) {
    const uint32_t NK = N * K;
    Q4xExpertBounds bd;
    q4x_expert_bounds(NK, E, &bd);
    std::vector<int32_t> hidx(NK);
    std::vector<float> hwt(NK);
    for (uint32_t t = 0; t < N; t++) {
      for (uint32_t k = 0; k < K; k++) {
        hidx[t * K + k] = (int32_t)((t * 7u + k * 5u) % E);
        hwt[t * K + k] = 0.05f + 0.1f * fabsf(detf(t * 31u + k * 17u + N));
      }
    }
    int32_t *didx, *dwhere1, *dwhere2, *dfault, *dcnt, *dgidx, *dhidx, *doff;
    uint32_t *dxg, *dyg, *dxd, *dyd;
    const void **dtab, **dp0, **dp1, **dp2;
    float *dwt, *dwsel1, *dwsel2;
    HIP_OK(hipMalloc(&didx, NK * sizeof(int32_t)));
    HIP_OK(hipMemcpy(didx, hidx.data(), NK * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_OK(hipMalloc(&dwhere1, NK * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dwhere2, NK * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dfault, sizeof(int32_t)));
    HIP_OK(hipMemset(dfault, 0, sizeof(int32_t)));
    HIP_OK(hipMalloc(&dcnt, bd.entries * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dxg, bd.entries * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&dyg, bd.entries * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&dxd, bd.entries * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&dyd, bd.entries * sizeof(uint32_t)));
    HIP_OK(hipMalloc(&dgidx, bd.slots * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dhidx, bd.slots * sizeof(int32_t)));
    HIP_OK(hipMalloc(&doff, 3 * E * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dtab, 3 * E * sizeof(void *)));
    HIP_OK(hipMalloc(&dp0, bd.entries * sizeof(void *)));
    HIP_OK(hipMalloc(&dp1, bd.entries * sizeof(void *)));
    HIP_OK(hipMalloc(&dp2, bd.entries * sizeof(void *)));
    HIP_OK(hipMalloc(&dwt, NK * sizeof(float)));
    HIP_OK(hipMemcpy(dwt, hwt.data(), NK * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMalloc(&dwsel1, NK * sizeof(float)));
    HIP_OK(hipMalloc(&dwsel2, NK * sizeof(float)));
    std::vector<const void *> htab(3 * E, (const void *)0x1000);
    HIP_OK(hipMemcpy(dtab, htab.data(), 3 * E * sizeof(void *), hipMemcpyHostToDevice));

    Q4xExpertTiles et = {};
    et.tab[0] = dtab; et.tab[1] = dtab + E; et.tab[2] = dtab + 2 * E;
    et.cnt = dcnt; et.xg = dxg; et.yg = dyg; et.xd = dxd; et.yd = dyd;
    et.ptr[0] = dp0; et.ptr[1] = dp1; et.ptr[2] = dp2;
    et.gidx = dgidx; et.hidx = dhidx; et.off = doff; et.fault = dfault;

    // Half-specified wtok/wsel MUST be refused
    et.where = dwhere1; et.wtok = dwt; et.wsel = nullptr;
    CHECK(!q4x_expert_tiles(didx, NK, K, E, D, FFE, &et, nullptr));
    et.wtok = nullptr; et.wsel = dwsel2;
    CHECK(!q4x_expert_tiles(didx, NK, K, E, D, FFE, &et, nullptr));

    // Reference: q4x_expert_tiles + hy4_scatter_f32
    et.where = dwhere1; et.wtok = nullptr; et.wsel = nullptr;
    CHECK(q4x_expert_tiles(didx, NK, K, E, D, FFE, &et, nullptr));
    CHECK(hy4_scatter_f32(dwsel1, dwt, dwhere1, NK, nullptr));

    // Fused: q4x_expert_tiles with wtok/wsel
    et.where = dwhere2; et.wtok = dwt; et.wsel = dwsel2;
    CHECK(q4x_expert_tiles(didx, NK, K, E, D, FFE, &et, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> w1(NK), w2(NK);
    HIP_OK(hipMemcpy(w1.data(), dwsel1, NK * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(w2.data(), dwsel2, NK * sizeof(float), hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < NK; i++) CHECK(fbits(w1[i]) == fbits(w2[i]));

    HIP_OK(hipFree(didx)); HIP_OK(hipFree(dwhere1)); HIP_OK(hipFree(dwhere2)); HIP_OK(hipFree(dfault));
    HIP_OK(hipFree(dcnt)); HIP_OK(hipFree(dxg)); HIP_OK(hipFree(dyg)); HIP_OK(hipFree(dxd)); HIP_OK(hipFree(dyd));
    HIP_OK(hipFree(dgidx)); HIP_OK(hipFree(dhidx)); HIP_OK(hipFree(doff)); HIP_OK(hipFree(dtab));
    HIP_OK(hipFree(dp0)); HIP_OK(hipFree(dp1)); HIP_OK(hipFree(dp2));
    HIP_OK(hipFree(dwt)); HIP_OK(hipFree(dwsel1)); HIP_OK(hipFree(dwsel2));
  }
  printf("  q4x_expert_tiles fused wtok->wsel scatter 0-ULP parity ok\n");
}

// 11. Wave C: attn_core HD=128 out==NULL + x16!=NULL (read single/multi-span & decode single/multi-chunk, non-multiple
//     of 16 with NaN-poisoned x16 tail rows) -> mm_tokens_x16 0-ULP bit-exact vs out!=NULL + mm_x16 + mm_tokens_x16
static void test_attn_null_out_x16_parity() {
  constexpr uint32_t H = 32, KV = 2, HD = 128, Q = H * HD, D = 256, MAX_CTX = 1024;
  AttnCoreDesc ad = {};
  ad.heads = H; ad.kv_heads = KV; ad.dk = HD; ad.dv = HD;
  ad.k_rows = ATTN_ROWS_Q8_0; ad.v_rows = ATTN_ROWS_Q8_0;
  ad.gate = ATTN_GATE_VALUE; ad.unit = 128; ad.block = ATTN_BLOCK_HEADS;
  ad.scaling = 1.0f / sqrtf((float)HD);
  ad.max_tokens = 64; ad.max_keys = MAX_CTX;
  const uint64_t sb = attn_core_scratch(&ad);
  void *dscr = nullptr;
  HIP_OK(hipMalloc(&dscr, sb));
  char err[OSMOS_ERR] = "";
  AttnCore *ac = attn_core_create(&ad, dscr, sb, err);
  CHECK(ac != nullptr);

  const uint64_t rb = q4x_kv_row_bytes(KV * HD);
  const uint64_t w_bytes = (uint64_t)D * (Q / 32u) * 34u;
  std::vector<float> hk(MAX_CTX * KV * HD), hv(MAX_CTX * KV * HD);
  for (size_t i = 0; i < hk.size(); i++) {
    hk[i] = detf((uint32_t)i * 7u + 1u) * 0.5f;
    hv[i] = detf((uint32_t)i * 11u + 3u) * 0.5f;
  }
  std::vector<uint8_t> hw(w_bytes);
  for (uint32_t r = 0; r < D; r++) {
    for (uint32_t b = 0; b < Q / 32u; b++) {
      uint8_t *p = hw.data() + ((uint64_t)r * (Q / 32u) + b) * 34u;
      const __half sc = __float2half(0.01f * (1.0f + fabsf(detf(r * 131u + b))));
      memcpy(p, &sc, 2);
      for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t)(int8_t)((int)(detf(r * 29u + b * 17u + i) * 60.0f));
    }
  }
  float *dk_in, *dv_in, *dq, *dg, *dout, *dy1, *dy2;
  uint8_t *dkc, *dvc, *dw;
  uint16_t *dx16_1, *dx16_2;
  int32_t *dov1, *dov2;
  HIP_OK(hipMalloc(&dk_in, hk.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dv_in, hv.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dkc, MAX_CTX * rb));
  HIP_OK(hipMalloc(&dvc, MAX_CTX * rb));
  HIP_OK(hipMalloc(&dw, w_bytes));
  HIP_OK(hipMalloc(&dq, 64 * Q * sizeof(float)));
  HIP_OK(hipMalloc(&dg, 64 * Q * sizeof(float)));
  HIP_OK(hipMalloc(&dout, 64 * Q * sizeof(float)));
  HIP_OK(hipMalloc(&dy1, 64 * D * sizeof(float)));
  HIP_OK(hipMalloc(&dy2, 64 * D * sizeof(float)));
  HIP_OK(hipMalloc(&dx16_1, 64 * Q * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dx16_2, 64 * Q * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dov1, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dov2, sizeof(int32_t)));
  HIP_OK(hipMemcpy(dk_in, hk.data(), hk.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dv_in, hv.data(), hv.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dw, hw.data(), w_bytes, hipMemcpyHostToDevice));
  CHECK(q4x_kv_put(dk_in, dv_in, MAX_CTX, KV * HD, dkc, dvc, nullptr));

  struct Case { uint32_t pos0, n; bool read; };
  // Exercises: read single-span (pos0=0, n=19), read multi-span (pos0=520, n=19),
  //            decode single-chunk (pos0=10, n=5), decode multi-chunk (pos0=520, n=5)
  const Case cases[4] = {{0, 19, true}, {520, 19, true}, {10, 5, false}, {520, 5, false}};
  for (const Case &c : cases) {
    std::vector<float> hq(c.n * Q), hg(c.n * Q);
    for (size_t i = 0; i < hq.size(); i++) {
      hq[i] = detf((uint32_t)i * 19u + c.pos0 + 5u) * 0.4f;
      hg[i] = detf((uint32_t)i * 23u + c.n + 9u) * 1.5f;
    }
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dg, hg.data(), hg.size() * sizeof(float), hipMemcpyHostToDevice));
    // Poison x16_2 with f16 NaN (0x7e00) to prove unpadded tail rows >= n cannot pollute live rows < n
    std::vector<uint16_t> hnan(64 * Q, 0x7e00u);
    HIP_OK(hipMemcpy(dx16_2, hnan.data(), hnan.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(dov1, 0, sizeof(int32_t)));
    HIP_OK(hipMemset(dov2, 0, sizeof(int32_t)));

    AttnStep s1 = {};
    s1.q = dq; s1.n_tok = c.n; s1.pos0 = c.pos0; s1.gate = dg; s1.out = dout; s1.read = c.read;
    s1.keys.k = dkc; s1.keys.v = dvc; s1.keys.n_keys = MAX_CTX;
    CHECK(attn_core_run(ac, &s1, nullptr));
    CHECK(mm_x16_whole(dout, Q, c.n, Q, dx16_1, dov1, nullptr));
    CHECK(mm_tokens_x16(QTYPE_Q8_0, dw, D, dy1, D, nullptr, 0, nullptr, 0, Q, dx16_1, c.n, nullptr));

    AttnStep s2 = s1;
    s2.out = nullptr; s2.x16 = dx16_2; s2.overflow = dov2; s2.x16_row0 = 0;
    CHECK(attn_core_run(ac, &s2, nullptr));
    CHECK(mm_tokens_x16(QTYPE_Q8_0, dw, D, dy2, D, nullptr, 0, nullptr, 0, Q, dx16_2, c.n, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> oy1(c.n * D), oy2(c.n * D);
    int32_t ov1 = 0, ov2 = 0;
    HIP_OK(hipMemcpy(oy1.data(), dy1, oy1.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(oy2.data(), dy2, oy2.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&ov1, dov1, sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&ov2, dov2, sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK(ov1 == ov2);
    for (size_t i = 0; i < oy1.size(); i++) CHECK(fbits(oy1[i]) == fbits(oy2[i]));
  }
  attn_core_destroy(ac);
  HIP_OK(hipFree(dscr)); HIP_OK(hipFree(dk_in)); HIP_OK(hipFree(dv_in)); HIP_OK(hipFree(dkc)); HIP_OK(hipFree(dvc));
  HIP_OK(hipFree(dw)); HIP_OK(hipFree(dq)); HIP_OK(hipFree(dg)); HIP_OK(hipFree(dout));
  HIP_OK(hipFree(dy1)); HIP_OK(hipFree(dy2)); HIP_OK(hipFree(dx16_1)); HIP_OK(hipFree(dx16_2));
  HIP_OK(hipFree(dov1)); HIP_OK(hipFree(dov2));
  printf("  attn_core HD=128 out==NULL + x16 (non-tile n=19/5, NaN-poisoned tail) 0-ULP parity ok\n");
}

// 12. Wave C: single-launch mm_x16_whole + mm_tokens_x16 for n = 3000 (> MM_MAX_TOKENS) 0-ULP parity vs chunked mm_tokens
static void test_mm_wide_tokens_parity() {
  constexpr uint32_t N = 3000, ROWS = 128, COLS = 256;
  const uint32_t n16 = (N + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const uint64_t w_bytes = (uint64_t)ROWS * (COLS / 32u) * 34u;
  std::vector<float> hx(N * COLS);
  std::vector<uint8_t> hw(w_bytes);
  for (size_t i = 0; i < hx.size(); i++) hx[i] = detf((uint32_t)i * 13u + 7u) * 1.2f;
  for (uint32_t r = 0; r < ROWS; r++) {
    for (uint32_t b = 0; b < COLS / 32u; b++) {
      uint8_t *p = hw.data() + ((uint64_t)r * (COLS / 32u) + b) * 34u;
      const __half sc = __float2half(0.02f * (1.0f + fabsf(detf(r * 73u + b))));
      memcpy(p, &sc, 2);
      for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t)(int8_t)((int)(detf(r * 17u + b * 11u + i) * 80.0f));
    }
  }
  float *dx, *dy1, *dy2;
  uint8_t *dw;
  uint16_t *dx16;
  int32_t *dov1, *dov2;
  HIP_OK(hipMalloc(&dx, hx.size() * sizeof(float)));
  HIP_OK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&dw, w_bytes));
  HIP_OK(hipMemcpy(dw, hw.data(), w_bytes, hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&dy1, N * ROWS * sizeof(float)));
  HIP_OK(hipMalloc(&dy2, N * ROWS * sizeof(float)));
  HIP_OK(hipMalloc(&dx16, (size_t)n16 * COLS * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dov1, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dov2, sizeof(int32_t)));
  HIP_OK(hipMemset(dov1, 0, sizeof(int32_t)));
  HIP_OK(hipMemset(dov2, 0, sizeof(int32_t)));

  // Reference: chunked mm_tokens (splits 2048 + 952 internally)
  CHECK(mm_tokens(QTYPE_Q8_0, dw, ROWS, dy1, ROWS, nullptr, 0, nullptr, 0, COLS, dx, COLS, N, dx16, dov1, false,
                  nullptr));
  // Single-launch mm_x16_whole + mm_tokens_x16
  CHECK(mm_x16_whole(dx, COLS, N, COLS, dx16, dov2, nullptr));
  CHECK(mm_tokens_x16(QTYPE_Q8_0, dw, ROWS, dy2, ROWS, nullptr, 0, nullptr, 0, COLS, dx16, N, nullptr));
  HIP_OK(hipDeviceSynchronize());

  std::vector<float> oy1(N * ROWS), oy2(N * ROWS);
  int32_t ov1 = 0, ov2 = 0;
  HIP_OK(hipMemcpy(oy1.data(), dy1, oy1.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(oy2.data(), dy2, oy2.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(&ov1, dov1, sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(&ov2, dov2, sizeof(int32_t), hipMemcpyDeviceToHost));
  CHECK(ov1 == ov2);
  for (size_t i = 0; i < oy1.size(); i++) CHECK(fbits(oy1[i]) == fbits(oy2[i]));

  HIP_OK(hipFree(dx)); HIP_OK(hipFree(dw)); HIP_OK(hipFree(dy1)); HIP_OK(hipFree(dy2));
  HIP_OK(hipFree(dx16)); HIP_OK(hipFree(dov1)); HIP_OK(hipFree(dov2));
  printf("  single-launch mm_x16_whole + mm_tokens_x16 (n=3000) 0-ULP parity ok\n");
}

// 13. Wave D: attn_df16 out==NULL + x16!=NULL across nc==1 (fused writeout) and nc==3 (zero-barrier merge_wave16),
//     F16 & F32 rings, single-lane & multi-lane with pad rows -> 0-ULP parity vs out!=NULL + mm_x16_whole
static void test_df16_null_out_x16_parity() {
  constexpr uint32_t H = 32, KV = 2, HD = 128, Q = H * HD, KVD = KV * HD, B = 7, MAX_LANES = 3;
  constexpr uint32_t RING = 1024, WINDOW = 1024;
  const AttnRows fmts[2] = {ATTN_ROWS_F16, ATTN_ROWS_F32};
  for (AttnRows fmt : fmts) {
    AttnCoreDesc ad = {};
    ad.heads = H; ad.kv_heads = KV; ad.dk = HD; ad.dv = HD;
    ad.k_rows = fmt; ad.v_rows = fmt;
    ad.block = ATTN_BLOCK_DRAFT;
    ad.scaling = 1.0f / sqrtf((float)HD);
    ad.max_tokens = B * MAX_LANES; ad.max_keys = WINDOW + B * MAX_LANES; ad.slots = RING; ad.window = WINDOW;
    const uint64_t sb = attn_core_scratch(&ad);
    void *dscr = nullptr;
    HIP_OK(hipMalloc(&dscr, sb));
    char err[OSMOS_ERR] = "";
    AttnCore *ac = attn_core_create(&ad, dscr, sb, err);
    CHECK(ac != nullptr);

    const bool is_f16 = fmt == ATTN_ROWS_F16;
    const size_t ring_bytes = (size_t)RING * KVD * (is_f16 ? 2 : 4);
    std::vector<float> hk_ref(MAX_LANES * RING * KVD), hv_ref(MAX_LANES * RING * KVD);
    void *drk[MAX_LANES], *drv[MAX_LANES];
    for (uint32_t ln = 0; ln < MAX_LANES; ln++) {
      HIP_OK(hipMalloc(&drk[ln], ring_bytes));
      HIP_OK(hipMalloc(&drv[ln], ring_bytes));
      if (is_f16) {
        std::vector<__half> hk(RING * KVD), hv(RING * KVD);
        for (size_t i = 0; i < hk.size(); i++) {
          hk[i] = __float2half(detf((uint32_t)i * 7u + ln * 131u + 1u) * 0.6f);
          hv[i] = __float2half(detf((uint32_t)i * 11u + ln * 197u + 3u) * 0.6f);
          hk_ref[(size_t)ln * RING * KVD + i] = __half2float(hk[i]);
          hv_ref[(size_t)ln * RING * KVD + i] = __half2float(hv[i]);
        }
        HIP_OK(hipMemcpy(drk[ln], hk.data(), ring_bytes, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(drv[ln], hv.data(), ring_bytes, hipMemcpyHostToDevice));
      } else {
        std::vector<float> hk(RING * KVD), hv(RING * KVD);
        for (size_t i = 0; i < hk.size(); i++) {
          hk[i] = detf((uint32_t)i * 7u + ln * 131u + 5u) * 0.6f;
          hv[i] = detf((uint32_t)i * 11u + ln * 197u + 7u) * 0.6f;
          hk_ref[(size_t)ln * RING * KVD + i] = hk[i];
          hv_ref[(size_t)ln * RING * KVD + i] = hv[i];
        }
        HIP_OK(hipMemcpy(drk[ln], hk.data(), ring_bytes, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(drv[ln], hv.data(), ring_bytes, hipMemcpyHostToDevice));
      }
    }

    const uint32_t max_n = MAX_LANES * B;
    const uint32_t max_n16 = (max_n + MM_TILE - 1u) / MM_TILE * MM_TILE;
    float *dq, *dok, *dov_v, *dout1, *dout2;
    uint16_t *dx16_ref, *dx16_1, *dx16_2;
    int32_t *do_ref, *do_1, *do_2;
    HIP_OK(hipMalloc(&dq, max_n * Q * sizeof(float)));
    HIP_OK(hipMalloc(&dok, max_n * KVD * sizeof(float)));
    HIP_OK(hipMalloc(&dov_v, max_n * KVD * sizeof(float)));
    HIP_OK(hipMalloc(&dout1, max_n * Q * sizeof(float)));
    HIP_OK(hipMalloc(&dout2, max_n * Q * sizeof(float)));
    HIP_OK(hipMalloc(&dx16_ref, max_n16 * Q * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&dx16_1, max_n16 * Q * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&dx16_2, max_n16 * Q * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&do_ref, sizeof(int32_t)));
    HIP_OK(hipMalloc(&do_1, sizeof(int32_t)));
    HIP_OK(hipMalloc(&do_2, sizeof(int32_t)));

    std::vector<float> hq(max_n * Q), hok(max_n * KVD), hov(max_n * KVD);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = detf((uint32_t)i * 13u + 9u) * 0.5f;
    for (size_t i = 0; i < hok.size(); i++) {
      hok[i] = detf((uint32_t)i * 17u + 11u) * 0.5f;
      hov[i] = detf((uint32_t)i * 19u + 13u) * 0.5f;
    }
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dok, hok.data(), hok.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dov_v, hov.data(), hov.size() * sizeof(float), hipMemcpyHostToDevice));

    struct Case { uint32_t lanes; uint32_t pos0[3]; uint32_t key0[3]; };
    // Exercises nc==1 (fused single-chunk), nc==3 (merge_wave16), mixed nc==1 + nc==3 in one multi-lane launch
    const Case cases[3] = {
      {1, {80, 0, 0}, {0, 0, 0}},
      {1, {650, 0, 0}, {50, 0, 0}},
      {3, {75, 650, 1200}, {10, 50, 500}},
    };
    for (const Case &c : cases) {
      const uint32_t N = c.lanes * B;
      const uint32_t N16 = (N + MM_TILE - 1u) / MM_TILE * MM_TILE;
      HIP_OK(hipMemset(dx16_ref, 0xaa, N16 * Q * sizeof(uint16_t)));
      HIP_OK(hipMemset(dx16_1, 0xbb, N16 * Q * sizeof(uint16_t)));
      HIP_OK(hipMemset(dx16_2, 0xcc, N16 * Q * sizeof(uint16_t)));
      HIP_OK(hipMemset(do_ref, 0, sizeof(int32_t)));
      HIP_OK(hipMemset(do_1, 0, sizeof(int32_t)));
      HIP_OK(hipMemset(do_2, 0, sizeof(int32_t)));

      AttnStep s_ref[MAX_LANES] = {}, s_both[MAX_LANES] = {}, s_null[MAX_LANES] = {};
      for (uint32_t ln = 0; ln < c.lanes; ln++) {
        s_ref[ln].q = dq + (uint64_t)ln * B * Q;
        s_ref[ln].n_tok = B;
        s_ref[ln].pos0 = c.pos0[ln];
        s_ref[ln].out = dout1 + (uint64_t)ln * B * Q;
        s_ref[ln].keys.k = drk[ln];
        s_ref[ln].keys.v = drv[ln];
        s_ref[ln].keys.key0 = c.key0[ln];
        s_ref[ln].keys.own_k = dok + (uint64_t)ln * B * KVD;
        s_ref[ln].keys.own_v = dov_v + (uint64_t)ln * B * KVD;
        s_both[ln] = s_ref[ln];
        s_both[ln].out = dout2 + (uint64_t)ln * B * Q;
        s_both[ln].x16 = dx16_1; s_both[ln].overflow = do_1; s_both[ln].x16_row0 = ln * B;
        s_null[ln] = s_both[ln];
        s_null[ln].out = nullptr;
        s_null[ln].x16 = dx16_2; s_null[ln].overflow = do_2;
      }
      if (c.lanes == 1) {
        CHECK(attn_core_run(ac, &s_ref[0], nullptr));
        CHECK(attn_core_run(ac, &s_both[0], nullptr));
        CHECK(attn_core_run(ac, &s_null[0], nullptr));
      } else {
        CHECK(attn_core_run_many(ac, s_ref, c.lanes, nullptr));
        CHECK(attn_core_run_many(ac, s_both, c.lanes, nullptr));
        CHECK(attn_core_run_many(ac, s_null, c.lanes, nullptr));
      }
      CHECK(mm_x16_whole(dout1, Q, N, Q, dx16_ref, do_ref, nullptr));
      HIP_OK(hipDeviceSynchronize());

      std::vector<float> o1(N * Q), o2(N * Q);
      std::vector<uint16_t> x0(N16 * Q), x1(N16 * Q), x2(N16 * Q);
      int32_t ov0 = 0, ov1 = 0, ov2 = 0;
      HIP_OK(hipMemcpy(o1.data(), dout1, o1.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(o2.data(), dout2, o2.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(x0.data(), dx16_ref, x0.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(x1.data(), dx16_1, x1.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(x2.data(), dx16_2, x2.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(&ov0, do_ref, sizeof(int32_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(&ov1, do_1, sizeof(int32_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(&ov2, do_2, sizeof(int32_t), hipMemcpyDeviceToHost));
      CHECK(ov0 == ov1 && ov0 == ov2);
      for (size_t i = 0; i < o1.size(); i++) CHECK(fbits(o1[i]) == fbits(o2[i]));
      CHECK(memcmp(x0.data(), x1.data(), x0.size() * sizeof(uint16_t)) == 0);
      CHECK(memcmp(x0.data(), x2.data(), x0.size() * sizeof(uint16_t)) == 0);
      // Verify against CPU F64 ground truth on every lane (tok 0 & B-1, heads 0 & 17)
      double max_err = 0.0;
      for (uint32_t ln = 0; ln < c.lanes; ln++) {
        const uint32_t toks[2] = {0, B - 1};
        const uint32_t hs[2] = {0, 17};
        for (uint32_t qt : toks) {
          const int32_t qp = (int32_t)c.pos0[ln] + (int32_t)qt;
          const int32_t lo = (int32_t)c.key0[ln] > qp - (int32_t)WINDOW + 1 ? (int32_t)c.key0[ln]
                                                                            : qp - (int32_t)WINDOW + 1;
          const uint32_t nctx = (int32_t)c.pos0[ln] > lo ? (uint32_t)((int32_t)c.pos0[ln] - lo) : 0u;
          const uint32_t nk = nctx + B;
          for (uint32_t hh : hs) {
            const uint32_t kvh = hh / 16u;
            const float *qr = hq.data() + ((size_t)(ln * B + qt) * H + hh) * HD;
            std::vector<double> sc(nk);
            double mx = -1e300;
            for (uint32_t j = 0; j < nk; j++) {
              const float *kr;
              if (j < nctx) {
                const uint32_t rp = (uint32_t)((lo + (int32_t)j) % (int32_t)RING);
                kr = hk_ref.data() + ((size_t)ln * RING + rp) * KVD + kvh * HD;
              } else {
                kr = hok.data() + ((size_t)ln * B + (j - nctx)) * KVD + kvh * HD;
              }
              double dot = 0.0;
              for (uint32_t d = 0; d < HD; d++) dot += (double)qr[d] * (double)kr[d];
              sc[j] = dot * (double)ad.scaling;
              if (sc[j] > mx) mx = sc[j];
            }
            double sum = 0.0;
            std::vector<double> out_ref(HD, 0.0);
            for (uint32_t j = 0; j < nk; j++) {
              const double w = exp(sc[j] - mx);
              sum += w;
              const float *vr;
              if (j < nctx) {
                const uint32_t rp = (uint32_t)((lo + (int32_t)j) % (int32_t)RING);
                vr = hv_ref.data() + ((size_t)ln * RING + rp) * KVD + kvh * HD;
              } else {
                vr = hov.data() + ((size_t)ln * B + (j - nctx)) * KVD + kvh * HD;
              }
              for (uint32_t d = 0; d < HD; d++) out_ref[d] += w * (double)vr[d];
            }
            const float *got = o1.data() + ((size_t)(ln * B + qt) * H + hh) * HD;
            for (uint32_t d = 0; d < HD; d++) {
              const double rv = out_ref[d] / sum;
              const double err_d = fabs((double)got[d] - rv);
              if (err_d > max_err) max_err = err_d;
              if (err_d > 5e-3 && ln == 0 && qt == 0 && hh == 0 && d < 16)
                fprintf(stderr, "    d=%u got=%.6f ref=%.6f diff=%.6f\n", d, got[d], rv, got[d] - rv);
            }
          }
        }
      }
      if (max_err > 5e-3) {
        fprintf(stderr, "FAIL df16 CPU check fmt=%d lanes=%u max_err=%.6g\n", (int)fmt, c.lanes, max_err);
        exit(1);
      }
    }

    attn_core_destroy(ac);
    HIP_OK(hipFree(dscr));
    for (uint32_t ln = 0; ln < MAX_LANES; ln++) { HIP_OK(hipFree(drk[ln])); HIP_OK(hipFree(drv[ln])); }
    HIP_OK(hipFree(dq)); HIP_OK(hipFree(dok)); HIP_OK(hipFree(dov_v));
    HIP_OK(hipFree(dout1)); HIP_OK(hipFree(dout2));
    HIP_OK(hipFree(dx16_ref)); HIP_OK(hipFree(dx16_1)); HIP_OK(hipFree(dx16_2));
    HIP_OK(hipFree(do_ref)); HIP_OK(hipFree(do_1)); HIP_OK(hipFree(do_2));
  }
  printf("  attn_df16 out==NULL + x16 (nc==1 fused, nc==3 merge_wave16, F16/F32, pad rows) 0-ULP parity ok\n");
}

// 14. Wave D: q4x_df_markov_pick_embed (MAX_T=1/4/8, WAVE_W=16/32, Q8_0/BF16, id=-1 & NaN logits) 0-ULP parity
static void test_df_markov_pick_embed_parity() {
  constexpr uint32_t ROWS = 4097, LSTRIDE = 4112;
  const uint32_t types[2] = {QTYPE_Q8_0, QTYPE_BF16};
  const uint32_t cols_list[2] = {128, 256};
  const uint32_t ntok_list[3] = {1, 4, 8};
  for (uint32_t ty : types) {
    for (uint32_t C : cols_list) {
      const uint64_t rb = ty == QTYPE_Q8_0 ? (uint64_t)(C / 32u) * 34u : (uint64_t)C * 2u;
      std::vector<uint8_t> hw1((size_t)ROWS * rb), hw2((size_t)ROWS * rb);
      for (uint32_t r = 0; r < ROWS; r++) {
        if (ty == QTYPE_Q8_0) {
          for (uint32_t b = 0; b < C / 32u; b++) {
            uint8_t *p1 = hw1.data() + ((uint64_t)r * (C / 32u) + b) * 34u;
            uint8_t *p2 = hw2.data() + ((uint64_t)r * (C / 32u) + b) * 34u;
            const __half s1 = __float2half(0.03f * (1.0f + fabsf(detf(r * 17u + b * 3u + 1u))));
            const __half s2 = __float2half(0.02f * (1.0f + fabsf(detf(r * 29u + b * 5u + 2u))));
            memcpy(p1, &s1, 2); memcpy(p2, &s2, 2);
            for (int i = 0; i < 32; i++) {
              p1[2 + i] = (uint8_t)(int8_t)(int)(detf(r * 7u + b * 31u + i) * 90.0f);
              p2[2 + i] = (uint8_t)(int8_t)(int)(detf(r * 11u + b * 37u + i) * 90.0f);
            }
          }
        } else {
          for (uint32_t c = 0; c < C; c++) {
            const float f1 = detf(r * 19u + c * 7u + 1u) * 1.1f;
            const float f2 = detf(r * 23u + c * 13u + 2u) * 0.9f;
            const uint16_t b1 = (uint16_t)(fbits(f1) >> 16), b2 = (uint16_t)(fbits(f2) >> 16);
            memcpy(hw1.data() + ((uint64_t)r * C + c) * 2u, &b1, 2);
            memcpy(hw2.data() + ((uint64_t)r * C + c) * 2u, &b2, 2);
          }
        }
      }
      uint8_t *dw1, *dw2;
      HIP_OK(hipMalloc(&dw1, hw1.size()));
      HIP_OK(hipMalloc(&dw2, hw2.size()));
      HIP_OK(hipMemcpy(dw1, hw1.data(), hw1.size(), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dw2, hw2.data(), hw2.size(), hipMemcpyHostToDevice));

      for (uint32_t nt : ntok_list) {
        std::vector<int32_t> hprev(nt);
        for (uint32_t t = 0; t < nt; t++) hprev[t] = (t == nt - 1 && nt > 1) ? -1 : (int32_t)((t * 503u + 17u) % ROWS);
        std::vector<float> hlog((size_t)nt * LSTRIDE);
        for (size_t i = 0; i < hlog.size(); i++) hlog[i] = detf((uint32_t)i * 5u + nt) * 0.5f;
        if (nt >= 4) hlog[(size_t)2 * LSTRIDE + 1024] = NAN; // verify NaN -> -1 parity

        int32_t *dprev, *do1, *do2;
        float *dlog, *dm1, *dm2;
        void *dscr;
        HIP_OK(hipMalloc(&dprev, nt * sizeof(int32_t)));
        HIP_OK(hipMemcpy(dprev, hprev.data(), nt * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_OK(hipMalloc(&dlog, hlog.size() * sizeof(float)));
        HIP_OK(hipMemcpy(dlog, hlog.data(), hlog.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_OK(hipMalloc(&dm1, nt * C * sizeof(float)));
        HIP_OK(hipMalloc(&dm2, nt * C * sizeof(float)));
        HIP_OK(hipMemset(dm2, 0x55, nt * C * sizeof(float)));
        HIP_OK(hipMalloc(&do1, nt * sizeof(int32_t)));
        HIP_OK(hipMalloc(&do2, nt * sizeof(int32_t)));
        HIP_OK(hipMalloc(&dscr, q4x_df_markov_scratch(nt)));

        CHECK(ops_embed(ty, dw1, C, dprev, nt, 1, dm1, nullptr));
        CHECK(q4x_df_markov_pick(ty, dw2, dm1, dlog, LSTRIDE, ROWS, C, nt, do1, dscr, nullptr));
        CHECK(q4x_df_markov_pick_embed(ty, dw2, ty, dw1, dprev, dm2, dlog, LSTRIDE, ROWS, C, nt, do2, dscr, nullptr));
        // Type mismatch must be refused cleanly
        CHECK(!q4x_df_markov_pick_embed(ty, dw2, ty == QTYPE_Q8_0 ? QTYPE_BF16 : QTYPE_Q8_0, dw1, dprev, dm2, dlog,
                                        LSTRIDE, ROWS, C, nt, do2, dscr, nullptr));
        HIP_OK(hipDeviceSynchronize());

        std::vector<int32_t> o1(nt), o2(nt);
        std::vector<float> m1(nt * C), m2(nt * C);
        HIP_OK(hipMemcpy(o1.data(), do1, nt * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(o2.data(), do2, nt * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(m1.data(), dm1, m1.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(m2.data(), dm2, m2.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (uint32_t t = 0; t < nt; t++) CHECK(o1[t] == o2[t]);
        for (size_t i = 0; i < m1.size(); i++) CHECK(fbits(m1[i]) == fbits(m2[i]));

        HIP_OK(hipFree(dprev)); HIP_OK(hipFree(dlog)); HIP_OK(hipFree(dm1)); HIP_OK(hipFree(dm2));
        HIP_OK(hipFree(do1)); HIP_OK(hipFree(do2)); HIP_OK(hipFree(dscr));
      }
      HIP_OK(hipFree(dw1)); HIP_OK(hipFree(dw2));
    }
  }
  printf("  q4x_df_markov_pick_embed (MAX_T=1/4/8, cols=128/256, Q8_0/BF16, id=-1/NaN) 0-ULP parity ok\n");
}

// 15. Wave D: q4x_df_conf_dots (BF16 & F32, n=7 and n=56) 0-ULP parity vs 2x mv_strided
static void test_df_conf_dots_parity() {
  constexpr uint32_t D1 = 2560, D2 = 128;
  const uint32_t types[2] = {QTYPE_BF16, QTYPE_F32};
  const uint32_t ns[2] = {7, 56};
  for (uint32_t ty : types) {
    const uint32_t bpe = ty == QTYPE_BF16 ? 2u : 4u;
    std::vector<uint8_t> hw1(D1 * bpe), hw2(D2 * bpe);
    for (uint32_t i = 0; i < D1; i++) {
      const float v = detf(i * 13u + 3u) * 0.7f;
      if (ty == QTYPE_BF16) { const uint16_t b = (uint16_t)(fbits(v) >> 16); memcpy(hw1.data() + i * 2u, &b, 2); }
      else memcpy(hw1.data() + i * 4u, &v, 4);
    }
    for (uint32_t i = 0; i < D2; i++) {
      const float v = detf(i * 29u + 7u) * 0.8f;
      if (ty == QTYPE_BF16) { const uint16_t b = (uint16_t)(fbits(v) >> 16); memcpy(hw2.data() + i * 2u, &b, 2); }
      else memcpy(hw2.data() + i * 4u, &v, 4);
    }
    uint8_t *dw1, *dw2;
    HIP_OK(hipMalloc(&dw1, hw1.size()));
    HIP_OK(hipMalloc(&dw2, hw2.size()));
    HIP_OK(hipMemcpy(dw1, hw1.data(), hw1.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dw2, hw2.data(), hw2.size(), hipMemcpyHostToDevice));
    for (uint32_t N : ns) {
      std::vector<float> hx1(N * D1), hx2(N * D2);
      for (size_t i = 0; i < hx1.size(); i++) hx1[i] = detf((uint32_t)i * 7u + N) * 1.3f;
      for (size_t i = 0; i < hx2.size(); i++) hx2[i] = detf((uint32_t)i * 11u + N) * 1.1f;
      float *dx1, *dx2, *dc1_ref, *dc2_ref, *dc1_fus, *dc2_fus;
      HIP_OK(hipMalloc(&dx1, hx1.size() * sizeof(float)));
      HIP_OK(hipMalloc(&dx2, hx2.size() * sizeof(float)));
      HIP_OK(hipMemcpy(dx1, hx1.data(), hx1.size() * sizeof(float), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(dx2, hx2.data(), hx2.size() * sizeof(float), hipMemcpyHostToDevice));
      HIP_OK(hipMalloc(&dc1_ref, N * sizeof(float)));
      HIP_OK(hipMalloc(&dc2_ref, N * sizeof(float)));
      HIP_OK(hipMalloc(&dc1_fus, N * sizeof(float)));
      HIP_OK(hipMalloc(&dc2_fus, N * sizeof(float)));

      CHECK(mv_strided(ty, dw1, 1, D1, dx1, D1, N, dc1_ref, 1, nullptr));
      CHECK(mv_strided(ty, dw2, 1, D2, dx2, D2, N, dc2_ref, 1, nullptr));
      CHECK(q4x_df_conf_dots(ty, dw1, D1, dx1, N, dc1_fus, dw2, D2, dx2, N, dc2_fus, nullptr));
      HIP_OK(hipDeviceSynchronize());

      std::vector<float> r1(N), r2(N), f1(N), f2(N);
      HIP_OK(hipMemcpy(r1.data(), dc1_ref, N * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(r2.data(), dc2_ref, N * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(f1.data(), dc1_fus, N * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(f2.data(), dc2_fus, N * sizeof(float), hipMemcpyDeviceToHost));
      for (uint32_t i = 0; i < N; i++) {
        CHECK(fbits(r1[i]) == fbits(f1[i]));
        CHECK(fbits(r2[i]) == fbits(f2[i]));
      }
      HIP_OK(hipFree(dx1)); HIP_OK(hipFree(dx2));
      HIP_OK(hipFree(dc1_ref)); HIP_OK(hipFree(dc2_ref));
      HIP_OK(hipFree(dc1_fus)); HIP_OK(hipFree(dc2_fus));
    }
    HIP_OK(hipFree(dw1)); HIP_OK(hipFree(dw2));
  }
  printf("  q4x_df_conf_dots (BF16/F32, n=7/56) 0-ULP parity ok\n");
}

// 16. Wave D: q4x_swiglu vectorized 2D path (y==NULL and y!=NULL, pad rows, overflow) 0-ULP vs scalar swiglu_2d_kernel
static void test_swiglu_2d_vec_parity() {
  struct Case { uint32_t rows, cols; bool write_y, trigger_ovf; };
  const Case cases[4] = {
    {7, 2560, false, false},
    {21, 6144, true, false},
    {7, 2560, true, true},
    {16, 1024, false, false},
  };
  for (const Case &c : cases) {
    const uint32_t rpad = (c.rows + MM_TILE - 1u) / MM_TILE * MM_TILE;
    const uint64_t n = (uint64_t)c.rows * c.cols;
    std::vector<float> hg(n), hu(n);
    for (uint64_t i = 0; i < n; i++) {
      hg[i] = detf((uint32_t)i * 7u + c.rows) * 3.0f;
      hu[i] = detf((uint32_t)i * 11u + c.cols) * 2.0f;
    }
    if (c.trigger_ovf) hg[c.cols + 13] = 2000.0f, hu[c.cols + 13] = 100.0f; // silu(2000)*100 > 65504
    // Allocate +1 float padding so +1 offset forces scalar swiglu_2d_kernel as exact reference
    float *dg_al, *du_al, *dg_un, *du_un, *dy_ref = nullptr, *dy_vec = nullptr;
    uint16_t *dx_ref, *dx_vec;
    int32_t *do_ref, *do_vec;
    HIP_OK(hipMalloc(&dg_al, n * sizeof(float)));
    HIP_OK(hipMalloc(&du_al, n * sizeof(float)));
    HIP_OK(hipMalloc(&dg_un, (n + 1) * sizeof(float)));
    HIP_OK(hipMalloc(&du_un, (n + 1) * sizeof(float)));
    HIP_OK(hipMemcpy(dg_al, hg.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(du_al, hu.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dg_un + 1, hg.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(du_un + 1, hu.data(), n * sizeof(float), hipMemcpyHostToDevice));
    if (c.write_y) {
      HIP_OK(hipMalloc(&dy_ref, (n + 1) * sizeof(float)));
      HIP_OK(hipMalloc(&dy_vec, n * sizeof(float)));
    }
    HIP_OK(hipMalloc(&dx_ref, (size_t)rpad * c.cols * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&dx_vec, (size_t)rpad * c.cols * sizeof(uint16_t)));
    HIP_OK(hipMemset(dx_ref, 0xaa, (size_t)rpad * c.cols * sizeof(uint16_t)));
    HIP_OK(hipMemset(dx_vec, 0xbb, (size_t)rpad * c.cols * sizeof(uint16_t)));
    HIP_OK(hipMalloc(&do_ref, sizeof(int32_t)));
    HIP_OK(hipMalloc(&do_vec, sizeof(int32_t)));
    HIP_OK(hipMemset(do_ref, 0, sizeof(int32_t)));
    HIP_OK(hipMemset(do_vec, 0, sizeof(int32_t)));

    const Q4xX16 s_ref = {dx_ref, do_ref, c.cols, 0u};
    const Q4xX16 s_vec = {dx_vec, do_vec, c.cols, 0u};
    CHECK(q4x_swiglu(dg_un + 1, du_un + 1, n, c.write_y ? dy_ref + 1 : nullptr, &s_ref, nullptr));
    CHECK(q4x_swiglu(dg_al, du_al, n, c.write_y ? dy_vec : nullptr, &s_vec, nullptr));
    HIP_OK(hipDeviceSynchronize());

    std::vector<uint16_t> x1((size_t)rpad * c.cols), x2((size_t)rpad * c.cols);
    int32_t ov1 = 0, ov2 = 0;
    HIP_OK(hipMemcpy(x1.data(), dx_ref, x1.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(x2.data(), dx_vec, x2.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&ov1, do_ref, sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(&ov2, do_vec, sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK(ov1 == ov2 && ov1 == (c.trigger_ovf ? 1 : 0));
    CHECK(memcmp(x1.data(), x2.data(), x1.size() * sizeof(uint16_t)) == 0);
    if (c.write_y) {
      std::vector<float> y1(n), y2(n);
      HIP_OK(hipMemcpy(y1.data(), dy_ref + 1, n * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(y2.data(), dy_vec, n * sizeof(float), hipMemcpyDeviceToHost));
      for (uint64_t i = 0; i < n; i++) CHECK(fbits(y1[i]) == fbits(y2[i]));
    }
    HIP_OK(hipFree(dg_al)); HIP_OK(hipFree(du_al)); HIP_OK(hipFree(dg_un)); HIP_OK(hipFree(du_un));
    if (c.write_y) { HIP_OK(hipFree(dy_ref)); HIP_OK(hipFree(dy_vec)); }
    HIP_OK(hipFree(dx_ref)); HIP_OK(hipFree(dx_vec)); HIP_OK(hipFree(do_ref)); HIP_OK(hipFree(do_vec));
  }
  printf("  q4x_swiglu vectorized 2D (y==NULL/!=NULL, pad rows, overflow) 0-ULP parity ok\n");
}

// 17. 0.31.3 model-backed MC5 invariants: streamed MoE (mm_group_runs_swiglu) == resident MoE 0-ULP,
//     fused last-layer output_norm (kept==n) == non-fused (kept<n) 0-ULP, and max_tokens < block+1 draft cap.
static void test_mc5_model_invariants() {
  const char *home = getenv("HOME") ? getenv("HOME") : "";
  const std::string model = getenv("OSMOS_TEST_MC5")
                                ? getenv("OSMOS_TEST_MC5")
                                : std::string(home) + "/Models/minicpm5/q8_0/MiniCPM5-15B-A2.5B-Q8_0.gguf";
  const std::string draft = getenv("OSMOS_TEST_MC5_DSPARK")
                                ? getenv("OSMOS_TEST_MC5_DSPARK")
                                : std::string(home) + "/Models/minicpm5/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf";
  if (access(model.c_str(), R_OK) != 0) {
    printf("  mc5 model-backed checks skipped (no %s)\n", model.c_str());
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(model.c_str(), err);
  CHECK(g != nullptr);
  Mc5Weights *w = mc5_weights_create(g, err);
  CHECK(w != nullptr);

  // 17a. Resident (whole=true) vs Streamed (budget=1 forcing whole=false & mm_group_runs_swiglu) 0-ULP logits
  constexpr uint32_t kP = 20;
  const uint32_t V = (uint32_t)w->geo.n_vocab;
  int32_t prompt[kP];
  for (uint32_t i = 0; i < kP; i++) prompt[i] = (int32_t)(100 + i * 11);
  std::vector<float> res_read_log(V), res_dec_log(V), unfused_log(V);
  {
    Mc5Options o = {};
    o.max_ctx = 128, o.max_tokens = 32, o.logit_rows = 32, o.budget = FIT_BUDGET_NOW;
    Mc5Forward *f = mc5_forward_create(w, &o, err);
    CHECK(f && mc5_forward_whole(f));
    Mc5Seq *s = mc5_seq_create(f, err);
    CHECK(s != nullptr);
    // kept == n (exercises fused last-layer output_norm -> f->x16 / f->xn)
    CHECK(mc5_step_read(f, &s, &kP, 1, prompt, err));
    const float *lr = mc5_row_logits(f, kP - 1);
    CHECK(lr != nullptr);
    HIP_OK(hipMemcpy(res_read_log.data(), lr, (size_t)V * 4, hipMemcpyDeviceToHost));
    int32_t tok1 = -1;
    CHECK(mc5_greedy(f, kP - 1, 1, &tok1, err));
    const uint32_t one = 1;
    CHECK(mc5_step_runs(f, &s, &one, 1, &tok1, err));
    const float *ld = mc5_row_logits(f, 0);
    CHECK(ld != nullptr);
    HIP_OK(hipMemcpy(res_dec_log.data(), ld, (size_t)V * 4, hipMemcpyDeviceToHost));
    // Compare against kept < n (prompt_end = kP -> kept = 1 < n, non-fused head path) -> 0-ULP exact
    CHECK(mc5_seq_reset(s, err) && mc5_seq_prompt(s, kP));
    CHECK(mc5_step_read(f, &s, &kP, 1, prompt, err));
    const float *lu = mc5_row_logits(f, kP - 1);
    CHECK(lu != nullptr);
    HIP_OK(hipMemcpy(unfused_log.data(), lu, (size_t)V * 4, hipMemcpyDeviceToHost));
    CHECK(memcmp(res_read_log.data(), unfused_log.data(), (size_t)V * 4) == 0);
    mc5_seq_destroy(s);
    mc5_forward_destroy(f);
  }
  {
    Mc5Options o = {};
    o.max_ctx = 128, o.max_tokens = 32, o.logit_rows = 32, o.budget = 1;  // forces !whole streamed MoE
    Mc5Forward *f = mc5_forward_create(w, &o, err);
    CHECK(f && !mc5_forward_whole(f));
    Mc5Seq *s = mc5_seq_create(f, err);
    CHECK(s != nullptr);
    CHECK(mc5_step_read(f, &s, &kP, 1, prompt, err));
    std::vector<float> st_read_log(V), st_dec_log(V);
    const float *lr = mc5_row_logits(f, kP - 1);
    CHECK(lr != nullptr);
    HIP_OK(hipMemcpy(st_read_log.data(), lr, (size_t)V * 4, hipMemcpyDeviceToHost));
    CHECK(memcmp(res_read_log.data(), st_read_log.data(), (size_t)V * 4) == 0);
    int32_t tok1 = -1;
    CHECK(mc5_greedy(f, kP - 1, 1, &tok1, err));
    const uint32_t one = 1;
    CHECK(mc5_step_runs(f, &s, &one, 1, &tok1, err));
    const float *ld = mc5_row_logits(f, 0);
    CHECK(ld != nullptr);
    HIP_OK(hipMemcpy(st_dec_log.data(), ld, (size_t)V * 4, hipMemcpyDeviceToHost));
    CHECK(memcmp(res_dec_log.data(), st_dec_log.data(), (size_t)V * 4) == 0);
    mc5_seq_destroy(s);
    mc5_forward_destroy(f);
  }

  // 17b. max_tokens = 4 < block + 1 MUST cap DSpark drafts to max_tokens - 1 = 3
  if (access(draft.c_str(), R_OK) == 0) {
    Gguf *dg = gguf_create(draft.c_str(), err);
    CHECK(dg != nullptr);
    const Q4xDflashTarget tgt = {w->geo.n_embd, w->geo.n_vocab, w->geo.n_layers, 0, false, false};
    Q4xDflash *df = q4x_dflash_create_for(dg, &tgt, err);
    CHECK(df != nullptr && df->geo.block > 4);
    Mc5Options o = {};
    o.max_ctx = 64, o.max_tokens = 4, o.logit_rows = 4, o.budget = FIT_BUDGET_NOW, o.dspark = df, o.dspark_q8 = true;
    Mc5Forward *f = mc5_forward_create(w, &o, err);
    CHECK(f != nullptr);
    Mc5Seq *s = mc5_seq_create(f, err);
    CHECK(s != nullptr);
    const uint32_t len4 = 4;
    CHECK(mc5_step_read(f, &s, &len4, 1, prompt, err));
    CHECK(mc5_dspark_seed(f, s, 0, 4, err));
    int32_t dr[Q4X_DFLASH_BLOCK_MAX] = {};
    float cf[Q4X_DFLASH_BLOCK_MAX] = {};
    const int k = mc5_dspark_draft(f, s, prompt[4], (uint32_t)df->geo.block, 0.0f, 0.0f, dr, cf, err);
    CHECK(k >= 0 && k <= 3);
    mc5_seq_destroy(s);
    mc5_forward_destroy(f);
    q4x_dflash_destroy(df);
    gguf_destroy(dg);
  }
  // 17c. --int4 --int4-dense decode at n = 65 (> MC5_W4_SIDE_TOKENS = 64) MUST match 64 + 1 bit-for-bit (0-ULP)
  {
    constexpr uint32_t kN65 = 65u, kN64 = 64u, kOne = 1u;
    int32_t tok65[kN65];
    for (uint32_t i = 0; i < kN65; i++) tok65[i] = (int32_t)(100 + i * 7);
    Mc5Options o = {};
    o.max_ctx = 128, o.max_tokens = 80, o.logit_rows = 80, o.kv_tokens = 1024, o.budget = FIT_BUDGET_NOW;
    o.int4 = true, o.int4_dense = true;
    Mc5Forward *f = mc5_forward_create(w, &o, err);
    CHECK(f && mc5_forward_whole(f));
    Mc5Seq *sa = mc5_seq_create(f, err), *sb = mc5_seq_create(f, err);
    CHECK(sa && sb);
    CHECK(mc5_step_runs(f, &sa, &kN65, 1, tok65, err));
    std::vector<float> log65(V), log64_1(V);
    const float *la = mc5_row_logits(f, kN65 - 1);
    CHECK(la != nullptr);
    HIP_OK(hipMemcpy(log65.data(), la, (size_t)V * 4, hipMemcpyDeviceToHost));
    CHECK(mc5_step_runs(f, &sb, &kN64, 1, tok65, err));
    CHECK(mc5_step_runs(f, &sb, &kOne, 1, tok65 + kN64, err));
    const float *lb = mc5_row_logits(f, 0);
    CHECK(lb != nullptr);
    HIP_OK(hipMemcpy(log64_1.data(), lb, (size_t)V * 4, hipMemcpyDeviceToHost));
    CHECK(memcmp(log65.data(), log64_1.data(), (size_t)V * 4) == 0);
    mc5_seq_destroy(sb);
    mc5_seq_destroy(sa);
    mc5_forward_destroy(f);
    printf("  mc5 --int4 --int4-dense decode n=65 == 64+1 (0-ULP) ok\n");
  }

  mc5_weights_destroy(w);
  gguf_destroy(g);
  printf("  mc5 model-backed invariants (streamed==resident 0-ULP, fused output_norm 0-ULP, small max_tokens cap) ok\n");
}

int main() {
  printf("[test_mc5_safety_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    printf("[test_mc5_safety_gpu] skipped: no GPU\n");
    return 77;
  }
  test_mc5_null_guards();
  test_q4x_kv_subnormal_and_guards();
  test_lane_subnormal_and_inf_lim();
  test_tiles_fault_and_kernel_guards();
  test_dflash_kernel_safety();
  test_mm_group_swiglu_parity();
  test_rms_add_rms_x16_q8_parity();
  test_gather_sum_add_rms_x16_parity();
  test_qk_kv_put_nonorm128_parity();
  test_expert_tiles_scatter_parity();
  test_attn_null_out_x16_parity();
  test_mm_wide_tokens_parity();
  test_df16_null_out_x16_parity();
  test_df_markov_pick_embed_parity();
  test_df_conf_dots_parity();
  test_swiglu_2d_vec_parity();
  test_mc5_model_invariants();
  printf("[test_mc5_safety_gpu] ALL PASS\n");
  return 0;
}
