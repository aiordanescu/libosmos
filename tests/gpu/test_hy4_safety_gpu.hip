// Self-contained fixture-free GPU safety & edge-case tests for Hy4 kernels (hy4.hip + attn_core_mla.h)
// and host forward NULL guards. Designed to fail on unpatched bugs before fixes land.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/hy4_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/hy4/forward.h"
#include "osmos/run/draft.h"
#include "../../src/hy4/hy4_impl.h"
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

// 1. P0 #1: hy4_ix_select_runs MUST reject need > score_floats without writing OOB (both n_runs == 1 and n_runs > 1)
static void test_ix_select_runs_score_bounds() {
  constexpr uint32_t H = 16, D = 128, P = 4, TOP = 4, MG = 16, NT = 4;
  float *dq, *dw, *dg, *dsc;
  int32_t *dp, *dsel, *dns;
  HIP_OK(hipMalloc(&dq, NT * H * D * sizeof(float)));
  HIP_OK(hipMalloc(&dw, NT * H * sizeof(float)));
  HIP_OK(hipMalloc(&dg, MG * D * sizeof(float)));
  HIP_OK(hipMalloc(&dp, NT * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dsel, NT * TOP * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dns, NT * sizeof(int32_t)));
  // Allocate canary scores buffer of 256 floats, pass score_floats = 8 (< NT * MG = 64)
  HIP_OK(hipMalloc(&dsc, 256 * sizeof(float)));
  HIP_OK(hipMemset(dq, 0, NT * H * D * sizeof(float)));
  HIP_OK(hipMemset(dw, 0, NT * H * sizeof(float)));
  HIP_OK(hipMemset(dg, 0, MG * D * sizeof(float)));
  std::vector<int32_t> hpos = {20, 24, 28, 32};
  HIP_OK(hipMemcpy(dp, hpos.data(), NT * sizeof(int32_t), hipMemcpyHostToDevice));
  std::vector<float> canary(256, 12345.0f);
  HIP_OK(hipMemcpy(dsc, canary.data(), 256 * sizeof(float), hipMemcpyHostToDevice));

  Hy4IxSelectRun r[2] = {
    {dq, dw, dg, dp, dsel, dns, NT, MG, nullptr, 0},
    {dq, dw, dg, dp, dsel, dns, NT, MG, nullptr, 0},
  };
  // n_runs == 1 with too-small score_floats MUST fail
  CHECK(!hy4_ix_select_runs(r, 1, H, D, P, TOP, dsc, 8, false, nullptr, nullptr));
  // n_runs == 2 with need > score_floats MUST fail (previously fell through to hy4_ix_select_paged OOB!)
  CHECK(!hy4_ix_select_runs(r, 2, H, D, P, TOP, dsc, 8, false, nullptr, nullptr));
  // read == true with need > score_floats MUST fail
  CHECK(!hy4_ix_select_runs(r, 1, H, D, P, TOP, dsc, 8, true, nullptr, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> got(256);
  HIP_OK(hipMemcpy(got.data(), dsc, 256 * sizeof(float), hipMemcpyDeviceToHost));
  for (int i = 0; i < 256; i++) CHECK(got[i] == 12345.0f);

  // P0 #3: dim % 4 != 0 MUST be refused in both paged and runs
  CHECK(!hy4_ix_select_paged(dq, dw, dg, 4, 34, P, TOP, dp, 1, MG, dsc, dsel, dns, false, nullptr, nullptr, 0, nullptr));
  CHECK(!hy4_ix_select_runs(r, 1, 4, 34, P, TOP, dsc, 256, false, nullptr, nullptr));

  HIP_OK(hipFree(dq)); HIP_OK(hipFree(dw)); HIP_OK(hipFree(dg)); HIP_OK(hipFree(dp));
  HIP_OK(hipFree(dsel)); HIP_OK(hipFree(dns)); HIP_OK(hipFree(dsc));
  printf("  ix_select_runs bounds & dim%%4 ok\n");
}

// 2. P0 #4 & #5: mla_kv_body alignment (odd latent/32) and subnormal / huge Q8_0 scaling
static void test_mla_kv_safety() {
  constexpr uint32_t LAT = 64, RD = 32, ROW = LAT + RD;
  float *dkva, *dnw, *dfr;
  int32_t *dp;
  uint8_t *dcache;
  const uint64_t rb = hy4_mla_row_bytes(LAT, RD, true);
  HIP_OK(hipMalloc(&dkva, 3 * ROW * sizeof(float)));
  HIP_OK(hipMalloc(&dnw, LAT * sizeof(float)));
  HIP_OK(hipMalloc(&dfr, (RD / 2) * sizeof(float)));
  HIP_OK(hipMalloc(&dp, 3 * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dcache, 3 * rb));

  // Odd latent/32 (latent=32) with q8=true MUST be rejected (rope_out would be 2-byte aligned!)
  CHECK(!hy4_mla_kv(dkva, dnw, 32, RD, 1e-5f, dfr, dp, 1, dcache, 0, true, nullptr));
  // Negative / NaN eps MUST be rejected
  CHECK(!hy4_mla_kv(dkva, dnw, LAT, RD, -1.0f, dfr, dp, 1, dcache, 0, true, nullptr));
  CHECK(!hy4_mla_kv(dkva, dnw, LAT, RD, NAN, dfr, dp, 1, dcache, 0, true, nullptr));

  // Subnormal amax in Q8_0 path: weight=1e-38f makes lat[i] subnormal (~1e-38f), so dd = amax/127 -> 1/dd = +inf!
  std::vector<float> hkva(3 * ROW, 0.0f);
  for (uint32_t i = 0; i < LAT; i++) {
    hkva[0 * ROW + i] = (i == 0) ? 1.0f : 0.0f;       // row 0: subnormal after tiny norm weight
    hkva[1 * ROW + i] = 0.0f;                          // row 1: exact zero
    hkva[2 * ROW + i] = (i == 0) ? 1.0f : -1.0f;      // row 2: normal values
  }
  for (uint32_t i = 0; i < RD; i++) {
    hkva[0 * ROW + LAT + i] = 0.5f;
    hkva[1 * ROW + LAT + i] = 0.25f;
    hkva[2 * ROW + LAT + i] = -0.25f;
  }
  std::vector<float> hnw(LAT, 1e-37f); // produces normed value ~ 8e-37 / 127 = subnormal dd where 1/dd overflows!
  std::vector<float> hfr(RD / 2, 0.01f);
  std::vector<int32_t> hpos = {0, 1, 2};
  HIP_OK(hipMemcpy(dkva, hkva.data(), hkva.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dnw, hnw.data(), hnw.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dfr, hfr.data(), hfr.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dp, hpos.data(), hpos.size() * sizeof(int32_t), hipMemcpyHostToDevice));

  CHECK(hy4_mla_kv(dkva, dnw, LAT, RD, 1e-5f, dfr, dp, 3, dcache, 0, true, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<uint8_t> hcache(3 * rb);
  HIP_OK(hipMemcpy(hcache.data(), dcache, hcache.size(), hipMemcpyDeviceToHost));
  // Check row 0 Q8_0 blocks: scale must be finite, and when dd underflows / 1/dd is non-finite, codes must be 0 (not garbage/127/-128 from inf*0=NaN)
  for (uint32_t bl = 0; bl < LAT / 32; bl++) {
    const uint8_t *blk = hcache.data() + bl * 34;
    uint16_t dbits;
    memcpy(&dbits, blk, 2);
    __half dh;
    memcpy(&dh, &dbits, 2);
    float df = __half2float(dh);
    CHECK(std::isfinite(df));
    // With nw = 1e-37f, lat[0] ~= 8e-37f, dd ~= 6.3e-39f which is subnormal -> 1/dd = +inf!
    // Every other element is 0.0f: buggy 0.0f * inf = NaN -> llrintf(NaN) = garbage (-128)!
    for (int j = 1; j < 32; j++) {
      int8_t code = (int8_t)blk[2 + j];
      CHECK(code == 0);
    }
  }

  // Negative pos[t] = -1 must be safely ignored (no OOB crash/write)
  int32_t neg_pos = -1;
  HIP_OK(hipMemcpy(dp, &neg_pos, sizeof(int32_t), hipMemcpyHostToDevice));
  CHECK(hy4_mla_kv(dkva, dnw, LAT, RD, 1e-5f, dfr, dp, 1, dcache, 3, true, nullptr));
  HIP_OK(hipDeviceSynchronize());

  HIP_OK(hipFree(dkva)); HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dfr));
  HIP_OK(hipFree(dp)); HIP_OK(hipFree(dcache));
  printf("  mla_kv alignment, subnormal Q8_0, and negative pos ok\n");
}

// 3. P0 #6: engram_update_kernel MUST propagate NaN instead of swallowing via fmaxf(NaN, 1e-6f)
static void test_engram_update_nan() {
  constexpr uint32_t HC = 4, D = 256, N = 2;
  float *dh, *dkv, *dkvb, *dg, *dhs, *dpg;
  HIP_OK(hipMalloc(&dh, N * HC * D * sizeof(float)));
  HIP_OK(hipMalloc(&dkv, N * (HC + 1) * D * sizeof(float)));
  HIP_OK(hipMalloc(&dkvb, (HC + 1) * D * sizeof(float)));
  HIP_OK(hipMalloc(&dg, HC * D * sizeof(float)));
  HIP_OK(hipMalloc(&dhs, HC * D * sizeof(float)));
  HIP_OK(hipMalloc(&dpg, D * sizeof(float)));

  std::vector<float> hh(N * HC * D, 0.5f);
  std::vector<float> hkv(N * (HC + 1) * D, 0.25f);
  std::vector<float> hkvb((HC + 1) * D, 0.1f);
  std::vector<float> hg(HC * D, 1.0f);
  std::vector<float> hhs(HC * D, 0.0f);
  std::vector<float> hpg(D, 1.0f);
  // Inject NaN into token 0 stream 1 key
  hkv[(0 * (HC + 1) + 1) * D + 7] = NAN;

  HIP_OK(hipMemcpy(dh, hh.data(), hh.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dkv, hkv.data(), hkv.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dkvb, hkvb.data(), hkvb.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dg, hg.data(), hg.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dhs, hhs.data(), hhs.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dpg, hpg.data(), hpg.size() * sizeof(float), hipMemcpyHostToDevice));

  CHECK(hy4_engram_update(dh, dkv, dkvb, dg, dhs, dpg, HC, D, N, nullptr));
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(hh.data(), dh, hh.size() * sizeof(float), hipMemcpyDeviceToHost));
  // Stream 1 of token 0 MUST be NaN (not finite ~0.50025 from swallowed NaN!)
  CHECK(std::isnan(hh[(0 * HC + 1) * D + 0]));
  // Stream 0 of token 0 and token 1 MUST stay finite
  CHECK(std::isfinite(hh[(0 * HC + 0) * D + 0]));
  CHECK(std::isfinite(hh[(1 * HC + 1) * D + 0]));

  HIP_OK(hipFree(dh)); HIP_OK(hipFree(dkv)); HIP_OK(hipFree(dkvb));
  HIP_OK(hipFree(dg)); HIP_OK(hipFree(dhs)); HIP_OK(hipFree(dpg));
  printf("  engram_update NaN propagation ok\n");
}

// 4. Direct synthetic unit tests for hy4_mla_qrope, hy4_gate_mul, hy4_scatter_f32, hy4_dfly_sel
static void test_qrope_gate_scatter_dfly_sel() {
  // hy4_mla_qrope CPU parity
  constexpr uint32_t H = 4, NOPE = 32, RD = 16, QK = NOPE + RD, LAT = 64, ROW = LAT + RD, N = 3;
  std::vector<float> hq(N * H * QK), hfr(RD / 2), hqa(N * H * ROW, 0.0f);
  std::vector<int32_t> hpos = {0, 5, 17};
  for (size_t i = 0; i < hq.size(); i++) hq[i] = detf((uint32_t)i + 1);
  for (uint32_t i = 0; i < RD / 2; i++) hfr[i] = powf(1e4f, -2.0f * (float)i / (float)RD);
  float *dq, *dfr, *dqa;
  int32_t *dp;
  HIP_OK(hipMalloc(&dq, hq.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dfr, hfr.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dqa, hqa.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dp, hpos.size() * sizeof(int32_t)));
  HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dfr, hfr.data(), hfr.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dp, hpos.data(), hpos.size() * sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemset(dqa, 0, hqa.size() * sizeof(float)));
  CHECK(hy4_mla_qrope(dq, H, QK, ROW, RD, dfr, dp, N, dqa, nullptr));
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(hqa.data(), dqa, hqa.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (uint32_t t = 0; t < N; t++) {
    for (uint32_t h = 0; h < H; h++) {
      for (uint32_t j = 0; j < RD / 2; j++) {
        float ang = (float)hpos[t] * hfr[j];
        float c = cosf(ang), s = sinf(ang);
        float a = hq[(t * H + h) * QK + NOPE + 2 * j];
        float b = hq[(t * H + h) * QK + NOPE + 2 * j + 1];
        float e0 = fmaf(a, c, -b * s), e1 = fmaf(a, s, b * c);
        float g0 = hqa[(t * H + h) * ROW + LAT + 2 * j];
        float g1 = hqa[(t * H + h) * ROW + LAT + 2 * j + 1];
        CHECK(fabsf(g0 - e0) <= 1e-6f && fabsf(g1 - e1) <= 1e-6f);
      }
    }
  }
  HIP_OK(hipFree(dq)); HIP_OK(hipFree(dfr)); HIP_OK(hipFree(dqa)); HIP_OK(hipFree(dp));

  // hy4_gate_mul CPU parity
  constexpr uint64_t GN = 1029;
  std::vector<float> hout(GN), hgt(GN);
  for (uint64_t i = 0; i < GN; i++) { hout[i] = detf((uint32_t)i + 100); hgt[i] = detf((uint32_t)i + 200) * 4.0f; }
  float *do_g, *dg_g;
  HIP_OK(hipMalloc(&do_g, GN * sizeof(float)));
  HIP_OK(hipMalloc(&dg_g, GN * sizeof(float)));
  HIP_OK(hipMemcpy(do_g, hout.data(), GN * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dg_g, hgt.data(), GN * sizeof(float), hipMemcpyHostToDevice));
  CHECK(hy4_gate_mul(do_g, dg_g, GN, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> got_g(GN);
  HIP_OK(hipMemcpy(got_g.data(), do_g, GN * sizeof(float), hipMemcpyDeviceToHost));
  for (uint64_t i = 0; i < GN; i++) {
    float expect = hout[i] * (1.0f / (1.0f + expf(-hgt[i])));
    CHECK(fabsf(got_g[i] - expect) <= 1e-6f);
  }
  HIP_OK(hipFree(do_g)); HIP_OK(hipFree(dg_g));

  // hy4_scatter_f32 negative index canary guard
  float *dst_buf, *src_buf;
  int32_t *where_buf;
  HIP_OK(hipMalloc(&dst_buf, 16 * sizeof(float)));
  HIP_OK(hipMalloc(&src_buf, 4 * sizeof(float)));
  HIP_OK(hipMalloc(&where_buf, 4 * sizeof(int32_t)));
  std::vector<float> dinit(16, 777.0f), sinit = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<int32_t> winit = {-1, 2, -4, 0};
  HIP_OK(hipMemcpy(dst_buf, dinit.data(), 16 * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(src_buf, sinit.data(), 4 * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(where_buf, winit.data(), 4 * sizeof(int32_t), hipMemcpyHostToDevice));
  // Pass dst_buf + 8 so negative where = -1/-4 would clobber dst_buf[4..7] if unguarded!
  CHECK(hy4_scatter_f32(dst_buf + 8, src_buf, where_buf, 4, nullptr));
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(dinit.data(), dst_buf, 16 * sizeof(float), hipMemcpyDeviceToHost));
  for (int i = 0; i < 8; i++) CHECK(dinit[i] == 777.0f);
  CHECK(dinit[8 + 0] == 4.0f && dinit[8 + 2] == 2.0f);
  HIP_OK(hipFree(dst_buf)); HIP_OK(hipFree(src_buf)); HIP_OK(hipFree(where_buf));

  // hy4_dfly_sel corrupted snap_n (< 0 and > cap) canary guard
  int32_t *dsnap, *dsnap_n, *dsel, *dns;
  HIP_OK(hipMalloc(&dsnap, 32 * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dsnap_n, sizeof(int32_t)));
  HIP_OK(hipMalloc(&dsel, 64 * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dns, 8 * sizeof(int32_t)));
  std::vector<int32_t> sc(64, 99999);
  HIP_OK(hipMemset(dsnap, 0, 32 * sizeof(int32_t)));
  HIP_OK(hipMemcpy(dsel, sc.data(), 64 * sizeof(int32_t), hipMemcpyHostToDevice));
  int32_t bad_n = 1000; // > cap=8!
  HIP_OK(hipMemcpy(dsnap_n, &bad_n, sizeof(int32_t), hipMemcpyHostToDevice));
  CHECK(hy4_dfly_sel(dsnap, dsnap_n, 10, 4, 4, 2, 8, dsel, dns, nullptr));
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(sc.data(), dsel, 64 * sizeof(int32_t), hipMemcpyDeviceToHost));
  for (int i = 16; i < 64; i++) CHECK(sc[i] == 99999); // nothing written past rows * cap = 16!
  bad_n = -5;
  HIP_OK(hipMemcpy(dsnap_n, &bad_n, sizeof(int32_t), hipMemcpyHostToDevice));
  CHECK(hy4_dfly_sel(dsnap, dsnap_n, 10, 4, 4, 2, 8, dsel, dns, nullptr));
  HIP_OK(hipDeviceSynchronize());
  int32_t hns[2];
  HIP_OK(hipMemcpy(hns, dns, 2 * sizeof(int32_t), hipMemcpyDeviceToHost));
  CHECK(hns[0] >= 0 && hns[0] <= 8 && hns[1] >= 0 && hns[1] <= 8);
  HIP_OK(hipFree(dsnap)); HIP_OK(hipFree(dsnap_n)); HIP_OK(hipFree(dsel)); HIP_OK(hipFree(dns));
  printf("  qrope, gate_mul, scatter_f32, dfly_sel guards ok\n");
}

// 5. iHC dim > 4096 fallback + multi-tile n_tok > 32 + bad eps refusal
static void test_hc_large_and_bounds() {
  constexpr uint32_t HC = 4, D = 4608, N = 36;
  float *dh, *dfn, *dsc, *db, *dnw, *dx, *dpost, *dscr, *dy;
  HIP_OK(hipMalloc(&dh, N * HC * D * sizeof(float)));
  HIP_OK(hipMalloc(&dfn, 2 * HC * HC * D * sizeof(float)));
  HIP_OK(hipMalloc(&dsc, 2 * sizeof(float)));
  HIP_OK(hipMalloc(&db, 2 * HC * sizeof(float)));
  HIP_OK(hipMalloc(&dnw, D * sizeof(float)));
  HIP_OK(hipMalloc(&dx, N * D * sizeof(float)));
  HIP_OK(hipMalloc(&dpost, N * HC * sizeof(float)));
  HIP_OK(hipMalloc(&dscr, hy4_hc_scratch(N) * sizeof(float)));
  HIP_OK(hipMalloc(&dy, N * D * sizeof(float)));
  HIP_OK(hipMemset(dh, 0, N * HC * D * sizeof(float)));
  HIP_OK(hipMemset(dfn, 0, 2 * HC * HC * D * sizeof(float)));
  HIP_OK(hipMemset(dsc, 0, 2 * sizeof(float)));
  HIP_OK(hipMemset(db, 0, 2 * HC * sizeof(float)));
  HIP_OK(hipMemset(dnw, 0, D * sizeof(float)));
  HIP_OK(hipMemset(dy, 0, N * D * sizeof(float)));

  // Negative / NaN eps refused
  CHECK(!hy4_hc_pre(dh, dfn, dsc, db, 2 * HC, HC, D, -1e-5f, 1e-6f, 2.0f, dnw, N, dx, dpost, dscr, nullptr));
  CHECK(!hy4_hc_pre(dh, dfn, dsc, db, 2 * HC, HC, D, 1e-5f, NAN, 2.0f, dnw, N, dx, dpost, dscr, nullptr));
  CHECK(!hy4_rms_hc_post(dh, dy, nullptr, dnw, -1e-5f, dpost, HC, D, N, nullptr));
  // Valid dim > 4096 & N = 36 > kHcTok(32)
  CHECK(hy4_hc_pre(dh, dfn, dsc, db, 2 * HC, HC, D, 1e-5f, 1e-6f, 2.0f, dnw, N, dx, dpost, dscr, nullptr));
  CHECK(hy4_rms_hc_post(dh, dy, nullptr, dnw, 1e-5f, dpost, HC, D, N, nullptr));
  HIP_OK(hipDeviceSynchronize());

  HIP_OK(hipFree(dh)); HIP_OK(hipFree(dfn)); HIP_OK(hipFree(dsc)); HIP_OK(hipFree(db));
  HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dx)); HIP_OK(hipFree(dpost)); HIP_OK(hipFree(dscr)); HIP_OK(hipFree(dy));
  printf("  hc_pre/rms_hc_post dim>4096 & bounds ok\n");
}

// 6. Indexer -0.0f tie canonicalization & mixed spread (own < top and own >= top in same launch)
static void test_ix_ties_and_mixed_spread() {
  constexpr uint32_t H = 16, D = 128, P = 4, TOP = 4, MG = 4200, NT = 4;
  float *dq, *dw, *dg, *dsc;
  int32_t *dp, *dsel, *dns;
  void *dspread;
  HIP_OK(hipMalloc(&dq, NT * H * D * sizeof(float)));
  HIP_OK(hipMalloc(&dw, NT * H * sizeof(float)));
  HIP_OK(hipMalloc(&dg, MG * D * sizeof(float)));
  HIP_OK(hipMalloc(&dp, NT * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dsel, NT * TOP * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dns, NT * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dsc, (size_t)NT * MG * sizeof(float)));
  HIP_OK(hipMalloc(&dspread, hy4_ix_spread_bytes()));

  // Token 0: pos=4 -> own=1 < TOP=4; Token 1: pos=16 -> own=4 == TOP; Token 2: pos=16792 -> own=4198 >= TOP;
  // Token 3: pos=8 -> own=2 < TOP
  std::vector<int32_t> hpos = {4, 16, 16792, 8};
  HIP_OK(hipMemcpy(dp, hpos.data(), NT * sizeof(int32_t), hipMemcpyHostToDevice));
  // All-zero q, w, g -> every score is 0.0f (all equal ties -> must pick lowest groups 0, 1, 2 + own!)
  HIP_OK(hipMemset(dq, 0, NT * H * D * sizeof(float)));
  HIP_OK(hipMemset(dw, 0, NT * H * sizeof(float)));
  HIP_OK(hipMemset(dg, 0, MG * D * sizeof(float)));

  CHECK(hy4_ix_select_paged(dq, dw, dg, H, D, P, TOP, dp, NT, MG, dsc, dsel, dns, false, dspread, nullptr, 0, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<int32_t> hsel(NT * TOP), hns(NT);
  HIP_OK(hipMemcpy(hsel.data(), dsel, hsel.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(hns.data(), dns, hns.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  CHECK(hns[0] == 2 && hsel[0] == 0 && hsel[1] == 1);
  CHECK(hns[1] == 4 && hsel[TOP + 0] == 0 && hsel[TOP + 1] == 1 && hsel[TOP + 2] == 2 && hsel[TOP + 3] == 4);
  CHECK(hns[2] == 4 && hsel[2 * TOP + 0] == 0 && hsel[2 * TOP + 1] == 1 && hsel[2 * TOP + 2] == 2 && hsel[2 * TOP + 3] == 4198);
  CHECK(hns[3] == 3 && hsel[3 * TOP + 0] == 0 && hsel[3 * TOP + 1] == 1 && hsel[3 * TOP + 2] == 2);

  // Also test negative w[0] = -1.0f on group 0 with q.g = 0 -> score could be -0.0f vs +0.0f on group 1!
  // With canonicalized order_key(-0.0f == +0.0f), lowest index 0 must still win over group 1..3.
  std::vector<float> hw(H, -1.0f);
  HIP_OK(hipMemcpy(dw, hw.data(), H * sizeof(float), hipMemcpyHostToDevice));
  int32_t p1 = 40; // own = 10 >= TOP=4
  HIP_OK(hipMemcpy(dp, &p1, sizeof(int32_t), hipMemcpyHostToDevice));
  CHECK(hy4_ix_select_paged(dq, dw, dg, H, D, P, TOP, dp, 1, 16, dsc, dsel, dns, false, nullptr, nullptr, 0, nullptr));
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(hsel.data(), dsel, TOP * sizeof(int32_t), hipMemcpyDeviceToHost));
  CHECK(hsel[0] == 0 && hsel[1] == 1 && hsel[2] == 2 && hsel[3] == 10);

  HIP_OK(hipFree(dq)); HIP_OK(hipFree(dw)); HIP_OK(hipFree(dg)); HIP_OK(hipFree(dp));
  HIP_OK(hipFree(dsel)); HIP_OK(hipFree(dns)); HIP_OK(hipFree(dsc)); HIP_OK(hipFree(dspread));
  printf("  ix_select ties & mixed spread ok\n");
}

// 7. *_runs chunking past 8 (<16> template) and past 16 (chunking loop): n_runs = 20
static void test_runs_chunking_20() {
  constexpr uint32_t S = 20, LAT = 64, RD = 32, ROW = LAT + RD, ID = 128;
  const uint64_t rb = hy4_mla_row_bytes(LAT, RD, true);
  float *dkva, *dnw, *dfr, *dsrc;
  int32_t *dp;
  uint8_t *dcache_ref, *dcache_got;
  float *drows_ref, *drows_got;
  HIP_OK(hipMalloc(&dkva, S * ROW * sizeof(float)));
  HIP_OK(hipMalloc(&dnw, LAT * sizeof(float)));
  HIP_OK(hipMalloc(&dfr, (RD / 2) * sizeof(float)));
  HIP_OK(hipMalloc(&dp, S * sizeof(int32_t)));
  HIP_OK(hipMalloc(&dcache_ref, S * 4 * rb));
  HIP_OK(hipMalloc(&dcache_got, S * 4 * rb));
  HIP_OK(hipMalloc(&dsrc, S * ID * sizeof(float)));
  HIP_OK(hipMalloc(&drows_ref, S * 4 * ID * sizeof(float)));
  HIP_OK(hipMalloc(&drows_got, S * 4 * ID * sizeof(float)));

  std::vector<float> hkva(S * ROW), hnw(LAT, 1.0f), hfr(RD / 2, 0.01f), hsrc(S * ID);
  std::vector<int32_t> hpos(S);
  for (size_t i = 0; i < hkva.size(); i++) hkva[i] = detf((uint32_t)i + 3);
  for (size_t i = 0; i < hsrc.size(); i++) hsrc[i] = detf((uint32_t)i + 99);
  for (uint32_t r = 0; r < S; r++) hpos[r] = (int32_t)(r % 4);
  HIP_OK(hipMemcpy(dkva, hkva.data(), hkva.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dnw, hnw.data(), hnw.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dfr, hfr.data(), hfr.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dp, hpos.data(), S * sizeof(int32_t), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dsrc, hsrc.data(), hsrc.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemset(dcache_ref, 0, S * 4 * rb));
  HIP_OK(hipMemset(dcache_got, 0, S * 4 * rb));
  HIP_OK(hipMemset(drows_ref, 0, S * 4 * ID * sizeof(float)));
  HIP_OK(hipMemset(drows_got, 0, S * 4 * ID * sizeof(float)));

  std::vector<Hy4KvRun> kruns(S);
  std::vector<Hy4RowsAtRun> rruns(S);
  for (uint32_t r = 0; r < S; r++) {
    CHECK(hy4_mla_kv(dkva + r * ROW, dnw, LAT, RD, 1e-5f, dfr, dp + r, 1, dcache_ref + r * 4 * rb, 4, true, nullptr));
    CHECK(hy4_rows_at(drows_ref + r * 4 * ID, dsrc + r * ID, dp + r, 1, ID, 4, nullptr));
    kruns[r] = {dkva + r * ROW, dp + r, dcache_got + r * 4 * rb, 1, nullptr, 0};
    rruns[r] = {drows_got + r * 4 * ID, dsrc + r * ID, dp + r, 1};
  }
  CHECK(hy4_mla_kv_runs(kruns.data(), S, dnw, LAT, RD, 1e-5f, dfr, 4, true, nullptr));
  CHECK(hy4_rows_at_runs(rruns.data(), S, ID, 4, nullptr));
  HIP_OK(hipDeviceSynchronize());

  std::vector<uint8_t> cref(S * 4 * rb), cgot(S * 4 * rb);
  HIP_OK(hipMemcpy(cref.data(), dcache_ref, cref.size(), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(cgot.data(), dcache_got, cgot.size(), hipMemcpyDeviceToHost));
  CHECK(memcmp(cref.data(), cgot.data(), cref.size()) == 0);

  std::vector<float> rref(S * 4 * ID), rgot(S * 4 * ID);
  HIP_OK(hipMemcpy(rref.data(), drows_ref, rref.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(rgot.data(), drows_got, rgot.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (size_t i = 0; i < rref.size(); i++) CHECK(fbits(rref[i]) == fbits(rgot[i]));

  HIP_OK(hipFree(dkva)); HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dfr)); HIP_OK(hipFree(dp));
  HIP_OK(hipFree(dcache_ref)); HIP_OK(hipFree(dcache_got));
  HIP_OK(hipFree(dsrc)); HIP_OK(hipFree(drows_ref)); HIP_OK(hipFree(drows_got));
  printf("  *_runs 20-run (<16> & chunking) parity ok\n");
}

// 8. attn_core_mla.h: unaligned o_lat/scratch refusal + all -INF tile NaN guard + keys.n == 0
static void test_attn_core_mla_safety() {
  AttnCoreDesc d = {};
  d.heads = 32;
  d.kv_heads = 1;
  d.dk = 576;
  d.dv = 512;
  d.k_rows = ATTN_ROWS_MLA_Q8;
  d.v_rows = ATTN_ROWS_MLA_Q8;
  d.window = 512;
  d.scaling = 1.0f / sqrtf(256.0f);
  d.sink = ATTN_SINK_HEAD;
  d.block = ATTN_BLOCK_HEADS;
  d.unit = 32;
  d.slots = 512;
  d.apart = true;
  d.max_tokens = 4;
  d.max_keys = 512;

  const uint64_t sb = attn_core_scratch(&d);
  void *dscr;
  HIP_OK(hipMalloc(&dscr, sb + 32));
  char err[OSMOS_ERR] = "";
  // Unaligned scratch MUST fail at attn_core_create
  AttnCore *bad = attn_core_create(&d, (char *)dscr + 4, sb, err);
  CHECK(!bad);

  AttnCore *core = attn_core_create(&d, dscr, sb, err);
  CHECK(core);
  float *dq, *dsink, *dout;
  uint8_t *dcache;
  int32_t *dpos;
  const uint64_t rb = hy4_mla_row_bytes(512, 64, true);
  HIP_OK(hipMalloc(&dq, 4 * 32 * 576 * sizeof(float)));
  HIP_OK(hipMalloc(&dsink, 32 * sizeof(float)));
  HIP_OK(hipMalloc(&dout, 4 * 32 * 512 * sizeof(float) + 32));
  HIP_OK(hipMalloc(&dcache, 512 * rb));
  HIP_OK(hipMalloc(&dpos, 4 * sizeof(int32_t)));
  HIP_OK(hipMemset(dq, 0, 4 * 32 * 576 * sizeof(float)));
  HIP_OK(hipMemset(dsink, 0, 32 * sizeof(float)));
  HIP_OK(hipMemset(dcache, 0, 512 * rb));
  int32_t pos0 = 0;
  HIP_OK(hipMemcpy(dpos, &pos0, sizeof(int32_t), hipMemcpyHostToDevice));

  // Unaligned out (not 16-byte aligned) MUST fail
  AttnStep step = {};
  step.q = dq;
  step.n_tok = 1;
  step.pos = dpos;
  step.sink = dsink;
  step.out = (float *)((char *)dout + 4);
  step.read = false;
  step.keys.k = dcache;
  step.keys.v = dcache;
  CHECK(!attn_core_run(core, &step, nullptr));

  // Valid aligned call with pos = 0 -> must produce finite output (no NaN!)
  step.out = dout;
  CHECK(attn_core_run(core, &step, nullptr));
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> hout(32 * 512);
  HIP_OK(hipMemcpy(hout.data(), dout, hout.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (float v : hout) CHECK(std::isfinite(v));

  attn_core_destroy(core);
  HIP_OK(hipFree(dscr)); HIP_OK(hipFree(dq)); HIP_OK(hipFree(dsink));
  HIP_OK(hipFree(dout)); HIP_OK(hipFree(dcache)); HIP_OK(hipFree(dpos));
  printf("  attn_core_mla alignment & finite ok\n");
}

// 9. Public NULL pointer guards on hy4_forward_tap / hy4_forward_probe
static void test_forward_null_guards() {
  hy4_forward_tap(nullptr, nullptr, nullptr);
  hy4_forward_probe(nullptr, nullptr, nullptr);
  printf("  hy4_forward_tap/probe NULL guards ok\n");
}

// 10. Wave B 0-ULP parity: rms_hc_post_dot + hc_pre_from_dot, mla_q/out wide tiles, ix_k_norm_put_runs,
//     dfly_snap_{sel,hid}_runs, and route_tok_scored_q8
static void test_wave_b_parity() {
  // 10a. hy4_rms_hc_post_dot + hy4_hc_pre_from_dot vs hy4_rms_hc_post + hy4_hc_pre (n=1, 8, 48; add NULL & non-NULL; rows=8 & 4)
  {
    constexpr uint32_t HC = 4, D = 512, MAXN = 48;
    float *dh_ref, *dh_got, *dx, *dadd, *dnw, *dpost_in, *dfn, *dsc, *db, *dnw2;
    float *dx_ref, *dx_got, *dp_ref, *dp_got, *dscr_ref, *dscr_got;
    HIP_OK(hipMalloc(&dh_ref, MAXN * HC * D * sizeof(float)));
    HIP_OK(hipMalloc(&dh_got, MAXN * HC * D * sizeof(float)));
    HIP_OK(hipMalloc(&dx, MAXN * D * sizeof(float)));
    HIP_OK(hipMalloc(&dadd, MAXN * D * sizeof(float)));
    HIP_OK(hipMalloc(&dnw, D * sizeof(float)));
    HIP_OK(hipMalloc(&dpost_in, MAXN * HC * sizeof(float)));
    HIP_OK(hipMalloc(&dfn, 2 * HC * HC * D * sizeof(float)));
    HIP_OK(hipMalloc(&dsc, 2 * sizeof(float)));
    HIP_OK(hipMalloc(&db, 2 * HC * sizeof(float)));
    HIP_OK(hipMalloc(&dnw2, D * sizeof(float)));
    HIP_OK(hipMalloc(&dx_ref, MAXN * D * sizeof(float)));
    HIP_OK(hipMalloc(&dx_got, MAXN * D * sizeof(float)));
    HIP_OK(hipMalloc(&dp_ref, MAXN * HC * sizeof(float)));
    HIP_OK(hipMalloc(&dp_got, MAXN * HC * sizeof(float)));
    HIP_OK(hipMalloc(&dscr_ref, hy4_hc_scratch(MAXN) * sizeof(float)));
    HIP_OK(hipMalloc(&dscr_got, hy4_hc_scratch(MAXN) * sizeof(float)));

    std::vector<float> hh(MAXN * HC * D), hx(MAXN * D), ha(MAXN * D), hnw(D), hpin(MAXN * HC);
    std::vector<float> hfn(2 * HC * HC * D), hsc = {0.3f, 0.7f}, hb(2 * HC), hnw2(D);
    for (size_t i = 0; i < hh.size(); i++) hh[i] = detf((uint32_t) i + 11);
    for (size_t i = 0; i < hx.size(); i++) hx[i] = detf((uint32_t) i + 23), ha[i] = detf((uint32_t) i + 37);
    for (size_t i = 0; i < hnw.size(); i++) hnw[i] = 1.0f + 0.1f * detf((uint32_t) i + 41), hnw2[i] = 1.0f + 0.1f * detf((uint32_t) i + 53);
    for (size_t i = 0; i < hpin.size(); i++) hpin[i] = 0.5f + 0.25f * detf((uint32_t) i + 61);
    for (size_t i = 0; i < hfn.size(); i++) hfn[i] = detf((uint32_t) i + 71) * 0.1f;
    for (size_t i = 0; i < hb.size(); i++) hb[i] = detf((uint32_t) i + 83);
    HIP_OK(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dadd, ha.data(), ha.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dnw, hnw.data(), hnw.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dpost_in, hpin.data(), hpin.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dfn, hfn.data(), hfn.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsc, hsc.data(), hsc.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(db, hb.data(), hb.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dnw2, hnw2.data(), hnw2.size() * sizeof(float), hipMemcpyHostToDevice));

    for (uint32_t nt : {1u, 8u, 48u}) {
      for (uint32_t rows : {2 * HC, HC}) {
        for (int with_add = 0; with_add <= 1; with_add++) {
          const float* ap = with_add ? dadd : nullptr;
          float* pr = rows == 2 * HC ? dp_ref : nullptr;
          float* pg = rows == 2 * HC ? dp_got : nullptr;
          HIP_OK(hipMemcpy(dh_ref, hh.data(), (size_t) nt * HC * D * sizeof(float), hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(dh_got, hh.data(), (size_t) nt * HC * D * sizeof(float), hipMemcpyHostToDevice));
          CHECK(hy4_rms_hc_post(dh_ref, dx, ap, dnw, 1e-5f, dpost_in, HC, D, nt, nullptr));
          CHECK(hy4_hc_pre(dh_ref, dfn, dsc, db, rows, HC, D, 1e-5f, 1e-6f, 2.0f, dnw2, nt, dx_ref, pr, dscr_ref, nullptr));
          CHECK(hy4_rms_hc_post_dot(dh_got, dx, ap, dnw, 1e-5f, dpost_in, HC, D, nt, dfn, rows, dscr_got, nullptr));
          CHECK(hy4_hc_pre_from_dot(dh_got, dsc, db, rows, HC, D, 1e-5f, 1e-6f, 2.0f, dnw2, nt, dx_got, pg, dscr_got, nullptr));
          HIP_OK(hipDeviceSynchronize());
          std::vector<float> a1(nt * HC * D), a2(nt * HC * D), b1(nt * D), b2(nt * D);
          HIP_OK(hipMemcpy(a1.data(), dh_ref, a1.size() * sizeof(float), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(a2.data(), dh_got, a2.size() * sizeof(float), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(b1.data(), dx_ref, b1.size() * sizeof(float), hipMemcpyDeviceToHost));
          HIP_OK(hipMemcpy(b2.data(), dx_got, b2.size() * sizeof(float), hipMemcpyDeviceToHost));
          for (size_t i = 0; i < a1.size(); i++) CHECK(fbits(a1[i]) == fbits(a2[i]));
          for (size_t i = 0; i < b1.size(); i++) CHECK(fbits(b1[i]) == fbits(b2[i]));
          if (rows == 2 * HC) {
            std::vector<float> p1(nt * HC), p2(nt * HC);
            HIP_OK(hipMemcpy(p1.data(), dp_ref, p1.size() * sizeof(float), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(p2.data(), dp_got, p2.size() * sizeof(float), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < p1.size(); i++) CHECK(fbits(p1[i]) == fbits(p2[i]));
          }
        }
      }
    }
    HIP_OK(hipFree(dh_ref)); HIP_OK(hipFree(dh_got)); HIP_OK(hipFree(dx)); HIP_OK(hipFree(dadd));
    HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dpost_in)); HIP_OK(hipFree(dfn)); HIP_OK(hipFree(dsc));
    HIP_OK(hipFree(db)); HIP_OK(hipFree(dnw2)); HIP_OK(hipFree(dx_ref)); HIP_OK(hipFree(dx_got));
    HIP_OK(hipFree(dp_ref)); HIP_OK(hipFree(dp_got)); HIP_OK(hipFree(dscr_ref)); HIP_OK(hipFree(dscr_got));
  }

  // 10b. hy4_mla_q & hy4_mla_out wide tiles (n=12, 16, 20, 24, 48) bit-exact with n=1 per token
  {
    constexpr uint32_t H = 4, NOPE = 64, LAT = 128, RD = 32, VD = 64, QK = NOPE + RD, ROW = LAT + RD, MAXN = 48;
    const size_t kb_bytes = (size_t) H * LAT * (NOPE / 32) * 34;
    const size_t vb_bytes = (size_t) H * VD * (LAT / 32) * 34;
    std::vector<uint8_t> hkb(kb_bytes), hvb(vb_bytes);
    for (size_t i = 0; i < kb_bytes; i++) hkb[i] = (uint8_t) ((i * 73 + 19) & 0xff);
    for (size_t i = 0; i < vb_bytes; i++) hvb[i] = (uint8_t) ((i * 59 + 11) & 0xff);
    // valid finite f16 scales in every Q8_0 block
    const uint16_t sc16 = 0x2c00;  // 0.0625
    for (size_t o = 0; o < kb_bytes; o += 34) memcpy(hkb.data() + o, &sc16, 2);
    for (size_t o = 0; o < vb_bytes; o += 34) memcpy(hvb.data() + o, &sc16, 2);
    std::vector<float> hq(MAXN * H * QK), hol(MAXN * H * LAT), hgt(MAXN * H * VD), hfr(RD / 2);
    std::vector<int32_t> hpos(MAXN);
    for (size_t i = 0; i < hq.size(); i++) hq[i] = detf((uint32_t) i + 5);
    for (size_t i = 0; i < hol.size(); i++) hol[i] = detf((uint32_t) i + 17);
    for (size_t i = 0; i < hgt.size(); i++) hgt[i] = detf((uint32_t) i + 29) * 3.0f;
    for (uint32_t i = 0; i < RD / 2; i++) hfr[i] = powf(1e4f, -2.0f * (float) i / (float) RD);
    for (uint32_t i = 0; i < MAXN; i++) hpos[i] = (int32_t) (i * 7 + 3);
    void *dkb, *dvb;
    float *dq, *dqa_ref, *dqa_got, *dol, *dgt, *dao_ref, *dao_got, *dfr;
    int32_t *dp;
    HIP_OK(hipMalloc(&dkb, kb_bytes)); HIP_OK(hipMalloc(&dvb, vb_bytes));
    HIP_OK(hipMalloc(&dq, hq.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dqa_ref, MAXN * H * ROW * sizeof(float)));
    HIP_OK(hipMalloc(&dqa_got, MAXN * H * ROW * sizeof(float)));
    HIP_OK(hipMalloc(&dol, hol.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dgt, hgt.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dao_ref, MAXN * H * VD * sizeof(float)));
    HIP_OK(hipMalloc(&dao_got, MAXN * H * VD * sizeof(float)));
    HIP_OK(hipMalloc(&dfr, hfr.size() * sizeof(float)));
    HIP_OK(hipMalloc(&dp, hpos.size() * sizeof(int32_t)));
    HIP_OK(hipMemcpy(dkb, hkb.data(), kb_bytes, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dvb, hvb.data(), vb_bytes, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dol, hol.data(), hol.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dgt, hgt.data(), hgt.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dfr, hfr.data(), hfr.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dp, hpos.data(), hpos.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    for (uint32_t t = 0; t < MAXN; t++) {
      CHECK(hy4_mla_q(dq + t * H * QK, dkb, H, NOPE, LAT, RD, dfr, dp + t, 1, dqa_ref + t * H * ROW, nullptr));
      CHECK(hy4_mla_out(dol + t * H * LAT, dvb, dgt + t * H * VD, H, LAT, VD, 1, dao_ref + t * H * VD, nullptr));
    }
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> qa_ref(MAXN * H * ROW), ao_ref(MAXN * H * VD);
    HIP_OK(hipMemcpy(qa_ref.data(), dqa_ref, qa_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ao_ref.data(), dao_ref, ao_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (uint32_t nt : {8u, 12u, 16u, 20u, 24u, 48u}) {
      CHECK(hy4_mla_q(dq, dkb, H, NOPE, LAT, RD, dfr, dp, nt, dqa_got, nullptr));
      CHECK(hy4_mla_out(dol, dvb, dgt, H, LAT, VD, nt, dao_got, nullptr));
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> qa_g(nt * H * ROW), ao_g(nt * H * VD);
      HIP_OK(hipMemcpy(qa_g.data(), dqa_got, qa_g.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(ao_g.data(), dao_got, ao_g.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (size_t i = 0; i < qa_g.size(); i++) CHECK(fbits(qa_ref[i]) == fbits(qa_g[i]));
      for (size_t i = 0; i < ao_g.size(); i++) CHECK(fbits(ao_ref[i]) == fbits(ao_g[i]));
    }
    HIP_OK(hipFree(dkb)); HIP_OK(hipFree(dvb)); HIP_OK(hipFree(dq));
    HIP_OK(hipFree(dqa_ref)); HIP_OK(hipFree(dqa_got)); HIP_OK(hipFree(dol));
    HIP_OK(hipFree(dgt)); HIP_OK(hipFree(dao_ref)); HIP_OK(hipFree(dao_got));
    HIP_OK(hipFree(dfr)); HIP_OK(hipFree(dp));
  }

  // 10c. hy4_ix_k_norm_put_runs vs ops_rms + hy4_rows_at_runs
  {
    constexpr uint32_t S = 4, T = 3, ID = 128, SLOTS = 16;
    float *dsrc, *dnw, *dtmp, *dref, *dgot;
    int32_t *dp;
    HIP_OK(hipMalloc(&dsrc, S * T * ID * sizeof(float)));
    HIP_OK(hipMalloc(&dnw, ID * sizeof(float)));
    HIP_OK(hipMalloc(&dtmp, S * T * ID * sizeof(float)));
    HIP_OK(hipMalloc(&dref, S * SLOTS * ID * sizeof(float)));
    HIP_OK(hipMalloc(&dgot, S * SLOTS * ID * sizeof(float)));
    HIP_OK(hipMalloc(&dp, S * T * sizeof(int32_t)));
    std::vector<float> hs(S * T * ID), hnw(ID);
    std::vector<int32_t> hp(S * T);
    for (size_t i = 0; i < hs.size(); i++) hs[i] = detf((uint32_t) i + 101);
    for (size_t i = 0; i < ID; i++) hnw[i] = 1.0f + 0.2f * detf((uint32_t) i + 202);
    for (uint32_t i = 0; i < S * T; i++) hp[i] = (int32_t) (i * 3 + 1);
    HIP_OK(hipMemcpy(dsrc, hs.data(), hs.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dnw, hnw.data(), hnw.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dp, hp.data(), hp.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(dref, 0, S * SLOTS * ID * sizeof(float)));
    HIP_OK(hipMemset(dgot, 0, S * SLOTS * ID * sizeof(float)));
    Hy4RowsAtRun rr_ref[S], rr_got[S];
    for (uint32_t r = 0; r < S; r++) {
      rr_ref[r] = {dref + r * SLOTS * ID, dtmp + r * T * ID, dp + r * T, T};
      rr_got[r] = {dgot + r * SLOTS * ID, dsrc + r * T * ID, dp + r * T, T};
    }
    CHECK(ops_rms(dsrc, ID, ID, dnw, 1e-5f, S * T, dtmp, ID, nullptr));
    CHECK(hy4_rows_at_runs(rr_ref, S, ID, SLOTS, nullptr));
    CHECK(hy4_ix_k_norm_put_runs(rr_got, S, dnw, ID, 1e-5f, SLOTS, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> r1(S * SLOTS * ID), r2(S * SLOTS * ID);
    HIP_OK(hipMemcpy(r1.data(), dref, r1.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(r2.data(), dgot, r2.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < r1.size(); i++) CHECK(fbits(r1[i]) == fbits(r2[i]));
    HIP_OK(hipFree(dsrc)); HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dtmp));
    HIP_OK(hipFree(dref)); HIP_OK(hipFree(dgot)); HIP_OK(hipFree(dp));
  }

  // 10d. route_tok_scored_q8 vs ops_router_scored + route_tok + q8_round
  {
    constexpr uint32_t N = 12, E = 512, K = 16, CH = 8, LAT = 1536, NK = N * K;
    float *dlog, *dbias, *drin, *dwtok, *dws_ref, *dws_got, *dxqd_ref, *dxqd_got;
    int32_t *didx, *dg_ref, *dg_got, *ds_ref, *ds_got, *dc_ref, *dc_got, *dxr_ref, *dxr_got, *dfault;
    int8_t *dxq_ref, *dxq_got;
    const void **dtab, **dw_ref, **dw_got;
    HIP_OK(hipMalloc(&dlog, N * E * sizeof(float)));
    HIP_OK(hipMalloc(&dbias, E * sizeof(float)));
    HIP_OK(hipMalloc(&drin, N * LAT * sizeof(float)));
    HIP_OK(hipMalloc(&didx, NK * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dwtok, NK * sizeof(float)));
    HIP_OK(hipMalloc(&dg_ref, NK * sizeof(int32_t))); HIP_OK(hipMalloc(&dg_got, NK * sizeof(int32_t)));
    HIP_OK(hipMalloc(&ds_ref, NK * sizeof(int32_t))); HIP_OK(hipMalloc(&ds_got, NK * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dws_ref, NK * sizeof(float))); HIP_OK(hipMalloc(&dws_got, NK * sizeof(float)));
    HIP_OK(hipMalloc(&dc_ref, NK * sizeof(int32_t))); HIP_OK(hipMalloc(&dc_got, NK * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dxr_ref, NK * sizeof(int32_t))); HIP_OK(hipMalloc(&dxr_got, NK * sizeof(int32_t)));
    HIP_OK(hipMalloc(&dw_ref, 3 * NK * sizeof(void*))); HIP_OK(hipMalloc(&dw_got, 3 * NK * sizeof(void*)));
    HIP_OK(hipMalloc(&dtab, 3 * E * sizeof(void*)));
    HIP_OK(hipMalloc(&dfault, sizeof(int32_t)));
    HIP_OK(hipMalloc(&dxq_ref, N * LAT)); HIP_OK(hipMalloc(&dxq_got, N * LAT));
    HIP_OK(hipMalloc(&dxqd_ref, N * (LAT / 32) * sizeof(float)));
    HIP_OK(hipMalloc(&dxqd_got, N * (LAT / 32) * sizeof(float)));
    std::vector<float> hlog(N * E), hbias(E), hrin(N * LAT);
    std::vector<const void*> htab(3 * E);
    for (size_t i = 0; i < hlog.size(); i++) hlog[i] = detf((uint32_t) i + 7) * 5.0f;
    for (size_t i = 0; i < E; i++) hbias[i] = detf((uint32_t) i + 99) * 0.5f;
    for (size_t i = 0; i < hrin.size(); i++) hrin[i] = detf((uint32_t) i + 303);
    for (size_t i = 0; i < 3 * E; i++) htab[i] = (const void*) (uintptr_t) (0x10000 + i * 64);
    HIP_OK(hipMemcpy(dlog, hlog.data(), hlog.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dbias, hbias.data(), hbias.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(drin, hrin.data(), hrin.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dtab, htab.data(), htab.size() * sizeof(void*), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(dfault, 0, sizeof(int32_t)));
    CHECK(ops_router_scored(dlog, dbias, E, K, 2.5f, OPS_SCORE_SIGMOID, N, didx, dwtok, nullptr));
    CHECK(route_tok(didx, dwtok, N, K, E, CH, dtab, dg_ref, ds_ref, dws_ref, dc_ref, dxr_ref, dw_ref, dfault, nullptr));
    CHECK(q8_round(drin, N, LAT, LAT, dxq_ref, dxqd_ref, nullptr));
    CHECK(route_tok_scored_q8(dlog, dbias, N, K, E, 2.5f, OPS_SCORE_SIGMOID, CH, dtab, nullptr, nullptr, dg_got, ds_got,
                              dws_got, dc_got, dxr_got, dw_got, dfault, nullptr, drin, LAT, dxq_got, dxqd_got, nullptr));
    HIP_OK(hipDeviceSynchronize());
    int32_t hf = 0;
    HIP_OK(hipMemcpy(&hf, dfault, sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK(hf == 0);
    std::vector<int32_t> i1(NK), i2(NK);
    std::vector<float> f1(NK), f2(NK);
    std::vector<int8_t> q1(N * LAT), q2(N * LAT);
    std::vector<float> d1(N * (LAT / 32)), d2(N * (LAT / 32));
    HIP_OK(hipMemcpy(i1.data(), dg_ref, NK * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(i2.data(), dg_got, NK * 4, hipMemcpyDeviceToHost));
    CHECK(i1 == i2);
    HIP_OK(hipMemcpy(i1.data(), ds_ref, NK * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(i2.data(), ds_got, NK * 4, hipMemcpyDeviceToHost));
    CHECK(i1 == i2);
    HIP_OK(hipMemcpy(f1.data(), dws_ref, NK * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(f2.data(), dws_got, NK * 4, hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < NK; i++) CHECK(fbits(f1[i]) == fbits(f2[i]));
    HIP_OK(hipMemcpy(q1.data(), dxq_ref, N * LAT, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(q2.data(), dxq_got, N * LAT, hipMemcpyDeviceToHost));
    CHECK(q1 == q2);
    HIP_OK(hipMemcpy(d1.data(), dxqd_ref, d1.size() * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(d2.data(), dxqd_got, d2.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < d1.size(); i++) CHECK(fbits(d1[i]) == fbits(d2[i]));
    HIP_OK(hipFree(dlog)); HIP_OK(hipFree(dbias)); HIP_OK(hipFree(drin)); HIP_OK(hipFree(didx));
    HIP_OK(hipFree(dwtok)); HIP_OK(hipFree(dg_ref)); HIP_OK(hipFree(dg_got)); HIP_OK(hipFree(ds_ref));
    HIP_OK(hipFree(ds_got)); HIP_OK(hipFree(dws_ref)); HIP_OK(hipFree(dws_got)); HIP_OK(hipFree(dc_ref));
    HIP_OK(hipFree(dc_got)); HIP_OK(hipFree(dxr_ref)); HIP_OK(hipFree(dxr_got)); HIP_OK(hipFree(dw_ref));
    HIP_OK(hipFree(dw_got)); HIP_OK(hipFree(dtab)); HIP_OK(hipFree(dfault)); HIP_OK(hipFree(dxq_ref));
    HIP_OK(hipFree(dxq_got)); HIP_OK(hipFree(dxqd_ref)); HIP_OK(hipFree(dxqd_got));
  }
  printf("  wave B fused 0-ULP parity (hc_post_dot, mla wide, ix_k_norm_put, route_scored_q8) ok\n");
}

// 11. Wave C & D 0-ULP parity: hc_pre_x16, gate_mul_x16, ops_gather_sum_x16, mla_out_x16, dfly_cat_rms, dfly_pick_fast
static void test_wave_cd_parity() {
  // 11a. hy4_hc_pre_x16 + hy4_gate_mul_x16 + ops_gather_sum_x16 vs unfused + mm_x16 (n=6 -> pad 16, n=24 -> pad 32)
  for (uint32_t nt : {6u, 24u}) {
    constexpr uint32_t HC = 4, D = 512, K = 8;
    const uint32_t pad = (nt + MM_TILE - 1) / MM_TILE * MM_TILE;
    const size_t x16_b = (size_t) pad * D * 2;
    float *dh, *dfn, *dsc, *db, *dnw, *dx, *dpost, *dscr, *dg, *dsrc, *dy;
    int32_t *didx, *dov_ref, *dov_got;
    void *dx16_ref, *dx16_got;
    HIP_OK(hipMalloc(&dh, nt * HC * D * 4));
    HIP_OK(hipMalloc(&dfn, 2 * HC * HC * D * 4));
    HIP_OK(hipMalloc(&dsc, 2 * 4));
    HIP_OK(hipMalloc(&db, 2 * HC * 4));
    HIP_OK(hipMalloc(&dnw, D * 4));
    HIP_OK(hipMalloc(&dx, nt * D * 4));
    HIP_OK(hipMalloc(&dpost, nt * HC * 4));
    HIP_OK(hipMalloc(&dscr, hy4_hc_scratch(nt) * 4));
    HIP_OK(hipMalloc(&dg, nt * D * 4));
    HIP_OK(hipMalloc(&dsrc, nt * K * D * 4));
    HIP_OK(hipMalloc(&dy, nt * D * 4));
    HIP_OK(hipMalloc(&didx, nt * K * 4));
    HIP_OK(hipMalloc(&dov_ref, 4));
    HIP_OK(hipMalloc(&dov_got, 4));
    HIP_OK(hipMalloc(&dx16_ref, x16_b));
    HIP_OK(hipMalloc(&dx16_got, x16_b));

    std::vector<float> hh(nt * HC * D), hfn(2 * HC * HC * D), hsc = {0.3f, 0.7f}, hb(2 * HC), hnw(D);
    std::vector<float> hg(nt * D), hsrc(nt * K * D);
    std::vector<int32_t> hidx(nt * K);
    for (size_t i = 0; i < hh.size(); i++) hh[i] = detf((uint32_t) i + 101);
    for (size_t i = 0; i < hfn.size(); i++) hfn[i] = detf((uint32_t) i + 203) * 0.1f;
    for (size_t i = 0; i < hb.size(); i++) hb[i] = detf((uint32_t) i + 307);
    for (size_t i = 0; i < hnw.size(); i++) hnw[i] = 1.0f + 0.1f * detf((uint32_t) i + 409);
    for (size_t i = 0; i < hg.size(); i++) hg[i] = detf((uint32_t) i + 521);
    for (size_t i = 0; i < hsrc.size(); i++) hsrc[i] = detf((uint32_t) i + 631);
    for (size_t i = 0; i < hidx.size(); i++) hidx[i] = (int32_t) ((i * 7 + 3) % (nt * K));
    HIP_OK(hipMemcpy(dh, hh.data(), hh.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dfn, hfn.data(), hfn.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsc, hsc.data(), 8, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(db, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dnw, hnw.data(), hnw.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dg, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dsrc, hsrc.data(), hsrc.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(didx, hidx.data(), hidx.size() * 4, hipMemcpyHostToDevice));

    // hc_pre_x16 vs hc_pre + mm_x16
    HIP_OK(hipMemset(dov_ref, 0, 4)); HIP_OK(hipMemset(dov_got, 0, 4));
    HIP_OK(hipMemset(dx16_ref, 0xaa, x16_b)); HIP_OK(hipMemset(dx16_got, 0x55, x16_b));
    CHECK(hy4_hc_pre(dh, dfn, dsc, db, 2 * HC, HC, D, 1e-5f, 1e-6f, 2.0f, dnw, nt, dx, dpost, dscr, nullptr));
    CHECK(mm_x16(dx, D, nt, D, dx16_ref, dov_ref, nullptr));
    CHECK(hy4_hc_pre_x16(dh, dfn, dsc, db, 2 * HC, HC, D, 1e-5f, 1e-6f, 2.0f, dnw, nt, nullptr, dpost, dscr, dx16_got, dov_got, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> b1(x16_b), b2(x16_b);
    HIP_OK(hipMemcpy(b1.data(), dx16_ref, x16_b, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b2.data(), dx16_got, x16_b, hipMemcpyDeviceToHost));
    CHECK(b1 == b2);

    // gate_mul_x16 vs gate_mul + mm_x16
    HIP_OK(hipMemset(dx16_ref, 0xaa, x16_b)); HIP_OK(hipMemset(dx16_got, 0x55, x16_b));
    HIP_OK(hipMemcpy(dy, dx, nt * D * 4, hipMemcpyDeviceToDevice));
    CHECK(hy4_gate_mul(dy, dg, (uint64_t) nt * D, nullptr));
    CHECK(mm_x16(dy, D, nt, D, dx16_ref, dov_ref, nullptr));
    CHECK(hy4_gate_mul_x16(dx, dg, D, nt, nullptr, dx16_got, dov_got, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(b1.data(), dx16_ref, x16_b, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b2.data(), dx16_got, x16_b, hipMemcpyDeviceToHost));
    CHECK(b1 == b2);

    // ops_gather_sum_x16 vs ops_gather_sum + mm_x16
    HIP_OK(hipMemset(dx16_ref, 0xaa, x16_b)); HIP_OK(hipMemset(dx16_got, 0x55, x16_b));
    CHECK(ops_gather_sum(dy, dsrc, didx, K, nt, D, nullptr));
    CHECK(mm_x16(dy, D, nt, D, dx16_ref, dov_ref, nullptr));
    CHECK(ops_gather_sum_x16(nullptr, dsrc, didx, K, nt, D, dx16_got, dov_got, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(b1.data(), dx16_ref, x16_b, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b2.data(), dx16_got, x16_b, hipMemcpyDeviceToHost));
    CHECK(b1 == b2);

    HIP_OK(hipFree(dh)); HIP_OK(hipFree(dfn)); HIP_OK(hipFree(dsc)); HIP_OK(hipFree(db));
    HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dx)); HIP_OK(hipFree(dpost)); HIP_OK(hipFree(dscr));
    HIP_OK(hipFree(dg)); HIP_OK(hipFree(dsrc)); HIP_OK(hipFree(dy)); HIP_OK(hipFree(didx));
    HIP_OK(hipFree(dov_ref)); HIP_OK(hipFree(dov_got)); HIP_OK(hipFree(dx16_ref)); HIP_OK(hipFree(dx16_got));
  }

  // 11b. hy4_mla_out_x16 vs hy4_mla_out + mm_x16 (n=1, 6, 24, 48)
  {
    constexpr uint32_t H = 4, LAT = 128, VD = 64, MAXN = 48;
    const size_t vb_b = (size_t) H * VD * (LAT / 32) * 34;
    std::vector<uint8_t> hvb(vb_b);
    for (size_t i = 0; i < vb_b; i++) hvb[i] = (uint8_t) ((i * 53 + 17) & 0xff);
    for (size_t bl = 0; bl < H * VD * (LAT / 32); bl++) {
      uint16_t d = __half_as_ushort(__float2half(0.05f));
      hvb[bl * 34] = (uint8_t) d; hvb[bl * 34 + 1] = (uint8_t) (d >> 8);
    }
    std::vector<float> hol(MAXN * H * LAT), hgt(MAXN * H * VD);
    for (size_t i = 0; i < hol.size(); i++) hol[i] = detf((uint32_t) i + 701);
    for (size_t i = 0; i < hgt.size(); i++) hgt[i] = detf((uint32_t) i + 809);
    uint8_t *dvb; float *dol, *dgt, *dao; int32_t *dov; void *dx16_ref, *dx16_got;
    HIP_OK(hipMalloc(&dvb, vb_b)); HIP_OK(hipMalloc(&dol, hol.size() * 4));
    HIP_OK(hipMalloc(&dgt, hgt.size() * 4)); HIP_OK(hipMalloc(&dao, hgt.size() * 4));
    HIP_OK(hipMalloc(&dov, 4));
    HIP_OK(hipMalloc(&dx16_ref, (size_t) MAXN * H * VD * 2));
    HIP_OK(hipMalloc(&dx16_got, (size_t) MAXN * H * VD * 2));
    HIP_OK(hipMemcpy(dvb, hvb.data(), vb_b, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dol, hol.data(), hol.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dgt, hgt.data(), hgt.size() * 4, hipMemcpyHostToDevice));
    for (uint32_t nt : {1u, 6u, 24u, 48u}) {
      const uint32_t pad = (nt + MM_TILE - 1) / MM_TILE * MM_TILE;
      const size_t x16_b = (size_t) pad * H * VD * 2;
      HIP_OK(hipMemset(dov, 0, 4));
      HIP_OK(hipMemset(dx16_ref, 0xaa, x16_b)); HIP_OK(hipMemset(dx16_got, 0x55, x16_b));
      CHECK(hy4_mla_out(dol, dvb, dgt, H, LAT, VD, nt, dao, nullptr));
      CHECK(mm_x16(dao, H * VD, nt, H * VD, dx16_ref, dov, nullptr));
      CHECK(hy4_mla_out_x16(dol, dvb, dgt, H, LAT, VD, nt, dx16_got, dov, nullptr));
      HIP_OK(hipDeviceSynchronize());
      std::vector<uint8_t> b1(x16_b), b2(x16_b);
      HIP_OK(hipMemcpy(b1.data(), dx16_ref, x16_b, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(b2.data(), dx16_got, x16_b, hipMemcpyDeviceToHost));
      CHECK(b1 == b2);
    }
    HIP_OK(hipFree(dvb)); HIP_OK(hipFree(dol)); HIP_OK(hipFree(dgt)); HIP_OK(hipFree(dao));
    HIP_OK(hipFree(dov)); HIP_OK(hipFree(dx16_ref)); HIP_OK(hipFree(dx16_got));
  }

  // 11c. hy4_dfly_cat_rms + 2-launch hy4_dfly_pick_fast parity
  {
    constexpr uint32_t LANES = 4, D = 512, STR = 6 * D;
    float *da, *db, *dwa, *dwb, *dcat_ref, *dcat_got;
    HIP_OK(hipMalloc(&da, LANES * STR * 4)); HIP_OK(hipMalloc(&db, LANES * D * 4));
    HIP_OK(hipMalloc(&dwa, D * 4)); HIP_OK(hipMalloc(&dwb, D * 4));
    HIP_OK(hipMalloc(&dcat_ref, LANES * 2 * D * 4)); HIP_OK(hipMalloc(&dcat_got, LANES * 2 * D * 4));
    std::vector<float> ha(LANES * STR), hb(LANES * D), hwa(D), hwb(D);
    for (size_t i = 0; i < ha.size(); i++) ha[i] = detf((uint32_t) i + 911);
    for (size_t i = 0; i < hb.size(); i++) hb[i] = detf((uint32_t) i + 977);
    for (size_t i = 0; i < D; i++) hwa[i] = 1.0f + 0.1f * detf((uint32_t) i + 1009), hwb[i] = 1.0f + 0.1f * detf((uint32_t) i + 1031);
    HIP_OK(hipMemcpy(da, ha.data(), ha.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(db, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dwa, hwa.data(), D * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dwb, hwb.data(), D * 4, hipMemcpyHostToDevice));
    const float* bptrs[LANES];
    for (uint32_t l = 0; l < LANES; l++) bptrs[l] = db + (size_t) l * D;
    CHECK(ops_rms(da, D, STR, dwa, 1e-5f, LANES, dcat_ref, 2 * D, nullptr));
    CHECK(ops_rms_ptrs(bptrs, LANES, D, dwb, 1e-5f, dcat_ref + D, 2 * D, nullptr));
    CHECK(hy4_dfly_cat_rms(da, STR, nullptr, nullptr, 0, bptrs, dwa, dwb, 1e-5f, D, LANES, dcat_got, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> c1(LANES * 2 * D), c2(LANES * 2 * D);
    HIP_OK(hipMemcpy(c1.data(), dcat_ref, c1.size() * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(c2.data(), dcat_got, c2.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < c1.size(); i++) CHECK(fbits(c1[i]) == fbits(c2[i]));
    HIP_OK(hipFree(da)); HIP_OK(hipFree(db)); HIP_OK(hipFree(dwa)); HIP_OK(hipFree(dwb));
    HIP_OK(hipFree(dcat_ref)); HIP_OK(hipFree(dcat_got));

    constexpr uint32_t V = 131072, ROWS = 4;
    std::vector<float> hlog((size_t) ROWS * V);
    for (size_t i = 0; i < hlog.size(); i++) hlog[i] = detf((uint32_t) i + 1237) * 8.0f;
    hlog[1 * V + 54321] = 18.0f;
    hlog[2 * V + 1000] = 15.0f; hlog[2 * V + 90000] = 15.0f;  // tie -> must pick lowest index 1000
    for (uint32_t i = 0; i < V; i++) hlog[3 * V + i] = -INFINITY;  // all -inf -> must emit id=-1, p=0.0f
    float *dlog, *dp1, *dp2; int32_t *di1, *di2; void *dscr;
    HIP_OK(hipMalloc(&dlog, hlog.size() * 4));
    HIP_OK(hipMalloc(&di1, ROWS * 4)); HIP_OK(hipMalloc(&di2, ROWS * 4));
    HIP_OK(hipMalloc(&dp1, ROWS * 4)); HIP_OK(hipMalloc(&dp2, ROWS * 4));
    HIP_OK(hipMalloc(&dscr, hy4_dfly_pick_scratch(ROWS)));
    HIP_OK(hipMemcpy(dlog, hlog.data(), hlog.size() * 4, hipMemcpyHostToDevice));
    CHECK(hy4_dfly_pick_many(dlog, V, ROWS, di1, dp1, nullptr));
    CHECK(hy4_dfly_pick_fast(dlog, V, ROWS, di2, dp2, dscr, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<int32_t> i1(ROWS), i2(ROWS); std::vector<float> p1(ROWS), p2(ROWS);
    HIP_OK(hipMemcpy(i1.data(), di1, ROWS * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(i2.data(), di2, ROWS * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(p1.data(), dp1, ROWS * 4, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(p2.data(), dp2, ROWS * 4, hipMemcpyDeviceToHost));
    CHECK(i1 == i2 && i2[2] == 1000 && i2[3] == -1 && p1[3] == 0.0f && p2[3] == 0.0f);
    for (uint32_t r = 0; r < 3; r++) CHECK(fabsf(p1[r] - p2[r]) <= 1e-6f);
    HIP_OK(hipFree(dlog)); HIP_OK(hipFree(di1)); HIP_OK(hipFree(di2));
    HIP_OK(hipFree(dp1)); HIP_OK(hipFree(dp2)); HIP_OK(hipFree(dscr));
  }
  printf("  wave C+D fused parity (hc_pre_x16, gate_mul_x16, gather_sum_x16, mla_out_x16, dfly_cat_rms, pick_fast) ok\n");
}

// 12. Commit 5 hardening: draft_accept upper bound, dfly_pick NaN/Inf fail-closed, hc LDS dim=9984 cap, mla_kv NaN/Inf
static void test_commit5_hardening() {
  // 12a. draft_accept rejects +Inf, NaN, >1.0f, and negative probabilities
  {
    float cum = 1.0f;
    CHECK(!draft_accept((float) INFINITY, 0.5f, 0.1f, &cum) && cum == 1.0f);
    CHECK(!draft_accept((float) NAN, 0.5f, 0.1f, &cum) && cum == 1.0f);
    CHECK(!draft_accept(1.0001f, 0.5f, 0.1f, &cum) && cum == 1.0f);
    CHECK(!draft_accept(-0.1f, 0.0f, 0.0f, &cum) && cum == 1.0f);
    CHECK(draft_accept(0.5f, 0.5f, 0.1f, &cum) && fabsf(cum - 0.5f) < 1e-6f);
  }

  // 12b. hy4_dfly_pick_many & hy4_dfly_pick_fast fail-closed on all-NaN, isolated partial-NaN, all -Inf, +Inf
  {
    constexpr uint32_t V = 131072, ROWS = 4;
    std::vector<float> hlog((size_t) ROWS * V, 0.0f);
    for (uint32_t i = 0; i < V; i++) hlog[0 * V + i] = NAN;         // row 0: all NaN
    for (uint32_t i = 0; i < V; i++) hlog[1 * V + i] = detf(i + 3); // row 1: isolated NaN in last split block
    hlog[1 * V + (V - 17)] = NAN;
    for (uint32_t i = 0; i < V; i++) hlog[2 * V + i] = -INFINITY;   // row 2: all -Inf
    for (uint32_t i = 0; i < V; i++) hlog[3 * V + i] = detf(i + 9); // row 3: single +Inf
    hlog[3 * V + 12345] = INFINITY;
    float *dlog, *dp1, *dp2;
    int32_t *di1, *di2;
    void *dscr;
    HIP_OK(hipMalloc(&dlog, hlog.size() * 4));
    HIP_OK(hipMalloc(&di1, ROWS * 4)); HIP_OK(hipMalloc(&di2, ROWS * 4));
    HIP_OK(hipMalloc(&dp1, ROWS * 4)); HIP_OK(hipMalloc(&dp2, ROWS * 4));
    HIP_OK(hipMalloc(&dscr, hy4_dfly_pick_scratch(ROWS)));
    HIP_OK(hipMemcpy(dlog, hlog.data(), hlog.size() * 4, hipMemcpyHostToDevice));
    CHECK(hy4_dfly_pick_many(dlog, V, ROWS, di1, dp1, nullptr));
    CHECK(hy4_dfly_pick_fast(dlog, V, ROWS, di2, dp2, dscr, nullptr));
    HIP_OK(hipDeviceSynchronize());
    int32_t i1[ROWS], i2[ROWS];
    float p1[ROWS], p2[ROWS];
    HIP_OK(hipMemcpy(i1, di1, sizeof i1, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(i2, di2, sizeof i2, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(p1, dp1, sizeof p1, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(p2, dp2, sizeof p2, hipMemcpyDeviceToHost));
    for (uint32_t r = 0; r < ROWS; r++) {
      CHECK(i1[r] == -1 && p1[r] == 0.0f);
      CHECK(i2[r] == -1 && p2[r] == 0.0f);
    }
    HIP_OK(hipFree(dlog)); HIP_OK(hipFree(di1)); HIP_OK(hipFree(di2));
    HIP_OK(hipFree(dp1)); HIP_OK(hipFree(dp2)); HIP_OK(hipFree(dscr));
  }

  // 12c. hc_pre & rms_hc_post_dot 48 KiB LDS cap including static rlds[rows+1][256]: dim=9984 ok, dim=10016 refused
  {
    constexpr uint32_t HC = 4, D_OK = 9984, D_BAD = 10016;
    float *dh, *dfn, *dsc, *db, *dnw, *dx, *dpost, *dscr;
    HIP_OK(hipMalloc(&dh, HC * D_BAD * 4));
    HIP_OK(hipMalloc(&dfn, 2 * HC * HC * D_BAD * 4));
    HIP_OK(hipMalloc(&dsc, 2 * 4));
    HIP_OK(hipMalloc(&db, 2 * HC * 4));
    HIP_OK(hipMalloc(&dnw, D_BAD * 4));
    HIP_OK(hipMalloc(&dx, D_BAD * 4));
    HIP_OK(hipMalloc(&dpost, HC * 4));
    HIP_OK(hipMalloc(&dscr, hy4_hc_scratch(1) * 4));
    HIP_OK(hipMemset(dh, 0, HC * D_BAD * 4));
    HIP_OK(hipMemset(dfn, 0, 2 * HC * HC * D_BAD * 4));
    HIP_OK(hipMemset(dsc, 0, 2 * 4));
    HIP_OK(hipMemset(db, 0, 2 * HC * 4));
    HIP_OK(hipMemset(dnw, 0, D_BAD * 4));
    HIP_OK(hipMemset(dx, 0, D_BAD * 4));
    HIP_OK(hipMemset(dpost, 0, HC * 4));
    CHECK(!hy4_hc_pre(dh, dfn, dsc, db, 2 * HC, HC, D_BAD, 1e-5f, 1e-6f, 2.0f, dnw, 1, dx, dpost, dscr, nullptr));
    CHECK(!hy4_rms_hc_post_dot(dh, dx, nullptr, dnw, 1e-5f, dpost, HC, D_BAD, 1, dfn, 2 * HC, dscr, nullptr));
    CHECK(hy4_hc_pre(dh, dfn, dsc, db, 2 * HC, HC, D_OK, 1e-5f, 1e-6f, 2.0f, dnw, 1, dx, dpost, dscr, nullptr));
    CHECK(hy4_rms_hc_post_dot(dh, dx, nullptr, dnw, 1e-5f, dpost, HC, D_OK, 1, dfn, 2 * HC, dscr, nullptr));
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipFree(dh)); HIP_OK(hipFree(dfn)); HIP_OK(hipFree(dsc)); HIP_OK(hipFree(db));
    HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dx)); HIP_OK(hipFree(dpost)); HIP_OK(hipFree(dscr));
  }

  // 12d. hy4_mla_kv(q8=true) NaN and +Inf block safety (q8_0_wave_store)
  {
    constexpr uint32_t LAT = 64, RD = 32, ROW = LAT + RD;
    const uint64_t rb = hy4_mla_row_bytes(LAT, RD, true);
    std::vector<float> hkva(2 * ROW, 0.5f), hnw(LAT, 1.0f), hfr(RD / 2, 0.01f);
    std::vector<int32_t> hpos = {0, 1};
    // Row 0: block 0 has single NaN -> NaN scale & 0 codes; Row 1: block 0 has +Inf -> +Inf scale & +127 code
    hkva[0 * ROW + 5] = NAN;
    hkva[1 * ROW + 3] = INFINITY;
    float *dkva, *dnw, *dfr;
    int32_t *dp;
    uint8_t *dcache;
    HIP_OK(hipMalloc(&dkva, hkva.size() * 4));
    HIP_OK(hipMalloc(&dnw, LAT * 4));
    HIP_OK(hipMalloc(&dfr, (RD / 2) * 4));
    HIP_OK(hipMalloc(&dp, 2 * 4));
    HIP_OK(hipMalloc(&dcache, 2 * rb));
    HIP_OK(hipMemcpy(dkva, hkva.data(), hkva.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dnw, hnw.data(), LAT * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dfr, hfr.data(), (RD / 2) * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dp, hpos.data(), 2 * 4, hipMemcpyHostToDevice));
    CHECK(hy4_mla_kv(dkva, dnw, LAT, RD, 1e-5f, dfr, dp, 2, dcache, 0, true, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint8_t> hcache(2 * rb);
    HIP_OK(hipMemcpy(hcache.data(), dcache, hcache.size(), hipMemcpyDeviceToHost));
    uint16_t d0bits = 0;
    memcpy(&d0bits, hcache.data(), 2);
    __half d0h;
    memcpy(&d0h, &d0bits, 2);
    CHECK(std::isnan(__half2float(d0h)));
    for (int j = 0; j < 32; j++) CHECK(hcache[2 + j] == 0);
    // Row 1 has +Inf in rms sum -> rsqrt(+Inf)=0 -> 0*+Inf=NaN -> NaN scale & 0 codes (no garbage UB)
    uint16_t d1bits = 0;
    memcpy(&d1bits, hcache.data() + rb, 2);
    __half d1h;
    memcpy(&d1h, &d1bits, 2);
    CHECK(std::isnan(__half2float(d1h)));
    for (int j = 0; j < 32; j++) CHECK(hcache[rb + 2 + j] == 0);
    HIP_OK(hipFree(dkva)); HIP_OK(hipFree(dnw)); HIP_OK(hipFree(dfr));
    HIP_OK(hipFree(dp)); HIP_OK(hipFree(dcache));
  }
  printf("  commit 5 hardening (draft_accept, dfly_pick NaN/Inf, hc LDS=9984, mla_kv NaN/Inf) ok\n");
}

// 13. P0-3: f->moe_dev must NOT alias moe_dec (xq/xqd/hq/hqd/gidx/cnt/xrow/wptr) in streamed Q8 decode
static void test_hy4_moe_dev_disjoint() {
  Hy4Weights w = {};
  Hy4Geometry *g = &w.geo;
  g->n_layers = 1;
  g->n_embd = 64;
  g->n_vocab = 64;
  g->hc = 4;
  g->q_lora = 32;
  g->kv_lora = 512;
  g->nope_dim = 128;
  g->rope_dim = 64;
  g->v_dim = 128;
  g->n_heads[0] = 4;
  g->sliding[0] = true;
  g->window = 64;
  g->ix_heads = 2;
  g->ix_dim = 32;
  g->ix_pool = 4;
  g->ix_topk = 8;
  g->n_dense = 0;
  g->n_experts = 1;
  g->n_used = 1;
  g->n_shexp = 1;
  g->ff_exp = 32;
  g->latent = 32;
  g->n_engram = 0;
  g->engram_ngram = 2;
  g->native_ctx = 64;

  Hy4Forward f = {};
  f.w = &w;
  f.max_ctx = 64;
  f.max_tokens = 1;
  f.x16_tokens = 1;
  f.logit_rows = 1;
  f.ring = 64 + 1;
  f.kring = 1;
  f.kv8 = true;
  f.whole = false;
  char err[OSMOS_ERR] = "";
  if (!hy4_bufs_make(&f, 64, err)) {
    fprintf(stderr, "  hy4_bufs_make failed: %s\n", err);
    CHECK(false);
  }
  const uintptr_t md0 = (uintptr_t)f.moe_dev;
  const uintptr_t md1 = md0 + f.moe_dev_cap;
  const uintptr_t hqd0 = (uintptr_t)f.hqd;
  const uintptr_t hqd1 = hqd0 + (1u + MV_MAX_TOKENS) * (32u / 32u) * 4u;
  const uintptr_t xq0 = (uintptr_t)f.xq;
  const uintptr_t wptr1 = (uintptr_t)f.wptr + 3u * 1u * sizeof(void *);
  CHECK(md1 <= xq0 || md0 >= wptr1);
  CHECK(md1 <= hqd0 || md0 >= hqd1);
  if (f.mla[0]) attn_core_destroy(f.mla[0]);
  kv_pool_destroy(f.kv_pool);
  gpu_bufs_free(&f.bufs);
  printf("  hy4 moe_dev disjoint from moe_dec (xq..wptr) ok\n");
}

int main() {
  printf("test_hy4_safety_gpu:\n");
  test_forward_null_guards();
  test_hy4_moe_dev_disjoint();
  test_ix_select_runs_score_bounds();
  test_mla_kv_safety();
  test_engram_update_nan();
  test_qrope_gate_scatter_dfly_sel();
  test_hc_large_and_bounds();
  test_ix_ties_and_mixed_spread();
  test_runs_chunking_20();
  test_attn_core_mla_safety();
  test_wave_b_parity();
  test_wave_cd_parity();
  test_commit5_hardening();
  printf("test_hy4_safety_gpu: ALL PASS\n");
  return 0;
}
