// Inkling-2 (ink2) boundary safety, kernel validation, overflow/NaN, and SCOPE.md regression tests.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/err.h"
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/ink2/forward.h"
#include "osmos/ink2/mtp.h"
#include "osmos/ink2/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"
#include "osmos/run/engine.h"
#include "../../src/ink2/ink2_impl.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

template <class T>
static T* dev_z(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc((void**) &p, n * sizeof(T) + 64) == hipSuccess);
  CHECK(hipMemset(p, 0, n * sizeof(T) + 64) == hipSuccess);
  return p;
}

static void check_null_api_guards() {
  char err[OSMOS_ERR] = "";
  CHECK(ink2_seq_position(nullptr) == -1);
  CHECK(ink2_forward_picks(nullptr) == nullptr);
  CHECK(!ink2_seq_save_to(nullptr, nullptr, nullptr, err));
  CHECK(!ink2_seq_load_from(nullptr, 0, nullptr, nullptr, err));
  CHECK(!ink2_seq_mark_save(nullptr, nullptr, 0, err));
  CHECK(!ink2_seq_mark_load(nullptr, nullptr, 0, err));
  int32_t z = 0;
  int cnt = 0;
  float cf = 0.0f;
  CHECK(!ink2_seq_seed_all(nullptr, nullptr, &z, &z, 1, err));
  CHECK(!ink2_seq_draft_all(nullptr, nullptr, &z, 1, 1, 0.0f, 0.0f, &z, &cf, 1, &cnt, err));
  std::printf("  NULL API guards: ok\n");
}

static void check_kernel_validations_and_edge_cases() {
  float* df = dev_z<float>(8192);
  int32_t* di = dev_z<int32_t>(512);
  uint16_t* du16 = dev_z<uint16_t>(8192);
  uint8_t* du8 = dev_z<uint8_t>(8192);

  // 1. ink2_attn: heads == 0 and non-finite scaling must be refused; all -INF sink+keys must produce finite 0.0f
  {
    Ink2Attn a = {0, 1, INK2_MAX_HEAD, 16, 16, 0, 0.088f};
    CHECK(!ink2_attn(&a, df, df, df, nullptr, 1, df, df, 1, df, df, nullptr));
    a.heads = 1;
    a.scaling = (float) INFINITY;
    CHECK(!ink2_attn(&a, df, df, df, nullptr, 1, df, df, 1, df, df, nullptr));
    a.scaling = (float) NAN;
    CHECK(!ink2_attn(&a, df, df, df, nullptr, 1, df, df, 1, df, df, nullptr));

    // All -INF sink and -INF key logits: must not produce NaN from (-inf - (-inf))
    a.scaling = 0.0883883476f;
    float *dq = dev_z<float>(128), *dr = dev_z<float>(16), *ds = dev_z<float>(1);
    float *dk = dev_z<float>(128), *dv = dev_z<float>(128), *drp = dev_z<float>(16 * 16), *dout = dev_z<float>(128);
    const float ninf = -(float) INFINITY;
    std::vector<float> rp(16 * 16, ninf), rel1(16, 1.0f), out(128, 99.0f);
    CHECK(hipMemcpy(ds, &ninf, 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(dr, rel1.data(), rel1.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(drp, rp.data(), rp.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ink2_attn(&a, dq, dr, ds, nullptr, 1, dk, dv, 1, drp, dout, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (float v : out) CHECK(std::isfinite(v) && v == 0.0f);
    for (void* p : {(void*) dq, (void*) dr, (void*) ds, (void*) dk, (void*) dv, (void*) drp, (void*) dout})
      CHECK(hipFree(p) == hipSuccess);
  }

  // 2. ink2_swiglu / _rows / _x16 + ops_softcap: +INF / NaN / <=0 caps refused; swiglu_x16 zeroes pad rows [slots, ceil16)
  {
    for (float bad : {0.0f, -1.0f, (float) INFINITY, (float) NAN}) {
      CHECK(!ink2_swiglu(df, df, 16, bad, 25.0f, 1, df, nullptr));
      CHECK(!ink2_swiglu(df, df, 16, 4.0f, bad, 1, df, nullptr));
      CHECK(!ink2_swiglu_rows(df, df, df, df, 16, bad, 25.0f, 1, df, nullptr));
      CHECK(!ink2_swiglu_x16(df, df, df, df, 16, bad, 25.0f, di, 16, du16, di, nullptr));
      CHECK(!ink2_swiglu_x16(df, df, df, df, 16, 4.0f, bad, di, 16, du16, di, nullptr));
      CHECK(!ops_softcap(df, 16, bad, nullptr));
    }
    // Non-multiple-of-16 slots: trailing pad rows [21, 32) in x16 must be zeroed (poisoned with 0x5A first)
    const uint32_t n = 32, slots = 21, pad = 32;
    std::vector<int32_t> idx(slots, -1);
    idx[0] = 0;
    int32_t *d_idx = dev_z<int32_t>(slots), *d_ov = dev_z<int32_t>(1);
    float *d_sg = dev_z<float>(1), *d_su = dev_z<float>(1);
    uint16_t* d_x16 = dev_z<uint16_t>((size_t) pad * n);
    CHECK(hipMemcpy(d_idx, idx.data(), slots * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemset(d_x16, 0x5A, (size_t) pad * n * 2) == hipSuccess);
    CHECK(ink2_swiglu_x16(df, df, d_sg, d_su, n, 4.0f, 25.0f, d_idx, slots, d_x16, d_ov, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint16_t> h_x16((size_t) pad * n);
    CHECK(hipMemcpy(h_x16.data(), d_x16, h_x16.size() * 2, hipMemcpyDeviceToHost) == hipSuccess);
    // In tiled x16 layout (16-row tiles of 16x16 frags), rows 21..31 live in tile 1, local rows 5..15
    const uint32_t frag = MM_TILE * MM_TILE;
    for (uint32_t t = slots; t < pad; t++) {
      const uint32_t tile = t / MM_TILE, rt = t % MM_TILE;
      for (uint32_t c = 0; c < n; c++) {
        const uint32_t ct = c / MM_TILE, cc = c % MM_TILE;
        const size_t pos = (size_t) tile * MM_TILE * n + (size_t) ct * frag + (size_t) rt * MM_TILE + cc;
        CHECK(h_x16[pos] == 0);
      }
    }
    for (void* p : {(void*) d_idx, (void*) d_ov, (void*) d_sg, (void*) d_su, (void*) d_x16})
      CHECK(hipFree(p) == hipSuccess);
  }

  // 3. ink2_attn_res: n_blocks == UINT32_MAX must not wrap; n_blocks == 0 and queries == 4 work
  {
    CHECK(!ink2_attn_res(df, 1, df, UINT32_MAX, UINT32_MAX, df, 1, 128, 1e-6f, 0.088f, df, nullptr, nullptr));
    float *dq = dev_z<float>(4 * 128), *dp = dev_z<float>(2 * 128), *dout = dev_z<float>(4 * 2 * 128);
    float* dscr = dev_z<float>(INK2_RES_SCRATCH);
    std::vector<float> hp(2 * 128, 2.0f), out1(4 * 2 * 128), out2(4 * 2 * 128);
    CHECK(hipMemcpy(dp, hp.data(), hp.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    // n_blocks == 0 (blocks == NULL), queries == 4: with 1 state, softmax weight = 1, output = RMSNorm(partial)
    CHECK(ink2_attn_res(dq, 4, nullptr, 0, 0, dp, 2, 128, 1e-6f, 1.0f / std::sqrt(128.0f), dout, nullptr, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out1.data(), dout, out1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(ink2_attn_res(dq, 4, nullptr, 0, 0, dp, 2, 128, 1e-6f, 1.0f / std::sqrt(128.0f), dout, dscr, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out2.data(), dout, out2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(out1.data(), out2.data(), out1.size() * 4) == 0);
    for (float v : out1) CHECK(std::fabs(v - 1.0f) < 1e-4f);
    // Fused attn_res_dots_fused_kernel (n_tok >= 4) 0-ULP parity vs unsplit attn_res_kernel across queries & blocks
    {
      const uint32_t dim = 512, max_b = 5, max_t = 16;
      std::vector<float> hq(4 * dim), hb((size_t) max_t * max_b * dim), hp2((size_t) max_t * dim);
      uint32_t s = 12345u;
      auto nxt = [&]() {
        s = s * 1664525u + 1013904223u;
        return ((int32_t) (s >> 8) - 0x800000) / 8388608.0f;
      };
      for (float& v : hq) v = nxt();
      for (float& v : hb) v = nxt();
      for (float& v : hp2) v = nxt();
      float *fq = dev_z<float>(hq.size()), *fb = dev_z<float>(hb.size()), *fp = dev_z<float>(hp2.size());
      float *fo1 = dev_z<float>(4 * max_t * dim), *fo2 = dev_z<float>(4 * max_t * dim);
      CHECK(hipMemcpy(fq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemcpy(fb, hb.data(), hb.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemcpy(fp, hp2.data(), hp2.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      for (uint32_t nt : {4u, 8u, 16u}) {
        for (uint32_t qs : {1u, 3u, 4u}) {
          for (uint32_t nb : {0u, 5u}) {
            const float* bp = nb ? fb : nullptr;
            CHECK(ink2_attn_res(fq, qs, bp, nb, max_b, fp, nt, dim, 1e-6f, 1.0f / std::sqrt((float) dim), fo1, nullptr,
                                nullptr));
            CHECK(ink2_attn_res(fq, qs, bp, nb, max_b, fp, nt, dim, 1e-6f, 1.0f / std::sqrt((float) dim), fo2, dscr,
                                nullptr));
            CHECK(hipDeviceSynchronize() == hipSuccess);
            const size_t cnt = (size_t) qs * nt * dim;
            std::vector<float> r1(cnt), r2(cnt);
            CHECK(hipMemcpy(r1.data(), fo1, cnt * 4, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(r2.data(), fo2, cnt * 4, hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(std::memcmp(r1.data(), r2.data(), cnt * 4) == 0);
          }
        }
      }
      for (void* p : {(void*) fq, (void*) fb, (void*) fp, (void*) fo1, (void*) fo2}) CHECK(hipFree(p) == hipSuccess);
    }
    for (void* p : {(void*) dq, (void*) dp, (void*) dout, (void*) dscr}) CHECK(hipFree(p) == hipSuccess);
  }

  // 4. ink2_moe_scales OOB ids/where safety + ink2_moe_prep fault & picks double-increment safety
  {
    const uint32_t E = 8, P = 4;
    int32_t *d_ids = dev_z<int32_t>(P), *d_where = dev_z<int32_t>(P);
    float *d_w = dev_z<float>(P), *d_scale = dev_z<float>(3 * E);
    float *d_sg = dev_z<float>(P), *d_su = dev_z<float>(P), *d_a = dev_z<float>(P);
    uint32_t* d_picks = dev_z<uint32_t>(E);
    const int32_t h_ids[4] = {0, -1, (int32_t) E, 2};
    const int32_t h_where[4] = {0, 1, 2, -1};
    const float h_w[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> h_scale(3 * E, 2.0f);
    CHECK(hipMemcpy(d_ids, h_ids, sizeof h_ids, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_where, h_where, sizeof h_where, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_w, h_w, sizeof h_w, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_scale, h_scale.data(), h_scale.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ink2_moe_scales(d_ids, d_w, d_where, d_scale, E, P, d_sg, d_su, d_a, d_picks, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint32_t> hp(E);
    CHECK(hipMemcpy(hp.data(), d_picks, E * 4, hipMemcpyDeviceToHost) == hipSuccess);
    // Only valid pick 0 (e=0, where=0) should be counted (pick 3 has where=-1, picks 1..2 have OOB ids)
    CHECK(hp[0] == 1 && hp[2] == 0);
    for (uint32_t e = 1; e < E; e++) CHECK(hp[e] == 0);
    for (void* p : {(void*) d_ids, (void*) d_where, (void*) d_w, (void*) d_scale, (void*) d_sg, (void*) d_su,
                    (void*) d_a, (void*) d_picks})
      CHECK(hipFree(p) == hipSuccess);
  }
  {
    // ink2_moe_prep: t.picks set alongside picks must NOT double-increment; NULL tab[0][e] fault must skip scale_pick
    const uint32_t E = 8, K = 2, n = 1, P = 2, C = 128, F = 128;
    Q4xExpertBounds bd{};
    q4x_expert_bounds(P, E, &bd);
    float *d_lg = dev_z<float>(E), *d_bias = dev_z<float>(E), *d_w = dev_z<float>(P);
    float *d_scale = dev_z<float>(3 * E), *d_sg = dev_z<float>(bd.slots), *d_su = dev_z<float>(bd.slots),
          *d_a = dev_z<float>(P);
    int32_t *d_idx = dev_z<int32_t>(P), *d_cnt = dev_z<int32_t>(bd.entries), *d_gidx = dev_z<int32_t>(bd.slots),
            *d_hidx = dev_z<int32_t>(bd.slots), *d_where = dev_z<int32_t>(P), *d_off = dev_z<int32_t>(3 * E),
            *d_fault = dev_z<int32_t>(1);
    uint32_t *d_xg = dev_z<uint32_t>(bd.entries), *d_yg = dev_z<uint32_t>(bd.entries),
             *d_xd = dev_z<uint32_t>(bd.entries), *d_yd = dev_z<uint32_t>(bd.entries), *d_picks = dev_z<uint32_t>(E);
    const void **d_tab0 = dev_z<const void*>(E), **d_ptr = dev_z<const void*>(3 * bd.entries);
    std::vector<const void*> h_tab(E);
    for (uint32_t e = 0; e < E; e++) h_tab[e] = (const void*) (uintptr_t) (0x10000 + 4096 * e);
    CHECK(hipMemcpy(d_tab0, h_tab.data(), E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
    Q4xExpertTiles t{};
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++) t.tab[j] = d_tab0, t.ptr[j] = d_ptr + (size_t) j * bd.entries;
    t.cnt = d_cnt, t.gidx = d_gidx, t.hidx = d_hidx, t.where = d_where, t.off = d_off;
    t.xg = d_xg, t.yg = d_yg, t.xd = d_xd, t.yd = d_yd, t.fault = d_fault, t.picks = d_picks;
    // Case A: t.picks == picks -> total increments across E must equal P (2), NOT 2*P (4)
    CHECK(ink2_moe_prep(d_lg, d_bias, E, K, 1.0f, n, d_idx, d_w, C, F, &t, d_scale, d_sg, d_su, d_a, d_picks, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint32_t> hp(E);
    CHECK(hipMemcpy(hp.data(), d_picks, E * 4, hipMemcpyDeviceToHost) == hipSuccess);
    uint32_t sum = 0;
    for (uint32_t v : hp) sum += v;
    CHECK(sum == P);
    // Case B: NULL tab entry triggers tiles_block fault -> picks must remain 0 and fault == 1
    CHECK(hipMemset(d_picks, 0, E * 4) == hipSuccess);
    CHECK(hipMemset(d_fault, 0, 4) == hipSuccess);
    std::fill(h_tab.begin(), h_tab.end(), nullptr);
    CHECK(hipMemcpy(d_tab0, h_tab.data(), E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ink2_moe_prep(d_lg, d_bias, E, K, 1.0f, n, d_idx, d_w, C, F, &t, d_scale, d_sg, d_su, d_a, d_picks, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    int32_t flt = 0;
    CHECK(hipMemcpy(&flt, d_fault, 4, hipMemcpyDeviceToHost) == hipSuccess && flt == 1);
    CHECK(hipMemcpy(hp.data(), d_picks, E * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t v : hp) CHECK(v == 0);
    for (void* p : {(void*) d_lg, (void*) d_bias, (void*) d_w, (void*) d_scale, (void*) d_sg, (void*) d_su, (void*) d_a,
                    (void*) d_idx, (void*) d_cnt, (void*) d_gidx, (void*) d_hidx, (void*) d_where, (void*) d_off,
                    (void*) d_fault, (void*) d_xg, (void*) d_yg, (void*) d_xd, (void*) d_yd, (void*) d_picks,
                    (void*) d_tab0, (void*) d_ptr})
      CHECK(hipFree(p) == hipSuccess);
  }

  // 5. MTP kernels: pack_hf steps==UINT32_MAX, kv_put pos0<0 & overflow, markov_pick +INF/strides/all-NaN, markov_in neg
  {
    CHECK(!ink2_mtp_pack_hf(df, df, 1, 4, UINT32_MAX, 128, df, nullptr, nullptr));
    CHECK(!ink2_mtp_kv_put(du16, 16, df, 1, 128, -1, nullptr));
    CHECK(!ink2_mtp_kv_put(du16, 16, df, 4, 128, INT32_MAX - 1, nullptr));
    CHECK(!ink2_mtp_kv_put_paged(du16, di, 16, df, 4, 128, INT32_MAX - 1, nullptr));

    float* dscr = dev_z<float>(ink2_mtp_pick_scratch() / 4 * 2);
    CHECK(!ink2_mtp_markov_pick_many(df, 64, df, 64, df, (float) INFINITY, 64, 1, dscr, di, 1, df, 1, nullptr));
    CHECK(!ink2_mtp_markov_pick_many(df, 64, df, 64, df, (float) NAN, 64, 1, dscr, di, 1, df, 1, nullptr));
    CHECK(!ink2_mtp_markov_pick_many(df, 64, df, 64, df, 30.0f, 64, 2, dscr, di, 0, df, 1, nullptr));
    CHECK(!ink2_mtp_markov_pick_many(df, 64, df, 64, df, 30.0f, 64, 2, dscr, di, 1, df, 0, nullptr));

    // All-NaN and isolated partial-NaN logits: MUST emit id == -1, p == 0.0f (never bogus token 0!)
    const uint32_t V = 16384, R = 256;
    std::vector<float> nans(V, (float) NAN);
    float *db = dev_z<float>(V), *dc = dev_z<float>(V), *dfb = dev_z<float>(V), *dp = dev_z<float>(1);
    int32_t* did = dev_z<int32_t>(1);
    CHECK(hipMemcpy(db, nans.data(), V * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ink2_mtp_markov_pick(db, dc, dfb, 30.0f, V, dscr, did, dp, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    int32_t got_id = 999;
    float got_p = 999.0f;
    CHECK(hipMemcpy(&got_id, did, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(&got_p, dp, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(got_id == -1 && got_p == 0.0f);
    // Partial NaN in last split block, all others finite -> MUST still emit id == -1, p == 0.0f
    std::fill(nans.begin(), nans.end(), 1.0f);
    nans[V - 7] = (float) NAN;
    CHECK(hipMemcpy(db, nans.data(), V * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ink2_mtp_markov_pick(db, dc, dfb, 30.0f, V, dscr, did, dp, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(&got_id, did, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(&got_p, dp, 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(got_id == -1 && got_p == 0.0f);

    // Paged-seed F16 overflow tracking in ink2_mtp_k_rms_rope_paged_runs (> 65504 in V sets overflow == 1)
    {
      const uint32_t KH = 2, KV = KH * INK2_MTP_HEAD, page = 64;
      float *dk = dev_z<float>(KV), *dv = dev_z<float>(KV), *dwk = dev_z<float>(INK2_MTP_HEAD);
      uint16_t *kp = dev_z<uint16_t>(page * KV), *vp = dev_z<uint16_t>(page * KV);
      int32_t *bt = dev_z<int32_t>(1), *dov = dev_z<int32_t>(1);
      std::vector<float> hk(KV, 1.0f), hv(KV, 1.0f), hwk(INK2_MTP_HEAD, 1.0f);
      hv[7] = 70000.0f;  // past f16 max (65504)
      CHECK(hipMemcpy(dk, hk.data(), KV * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemcpy(dv, hv.data(), KV * 4, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemcpy(dwk, hwk.data(), INK2_MTP_HEAD * 4, hipMemcpyHostToDevice) == hipSuccess);
      const Ink2MtpPagedRun rn = {kp, vp, bt, 0, 1, 0};
      CHECK(!ink2_mtp_k_rms_rope_paged_runs(&rn, 1, page, dk, dv, KH, KV, dwk, 1e-6f, 1e6f, nullptr, nullptr));
      CHECK(ink2_mtp_k_rms_rope_paged_runs(&rn, 1, page, dk, dv, KH, KV, dwk, 1e-6f, 1e6f, dov, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      int32_t hov = 0;
      CHECK(hipMemcpy(&hov, dov, 4, hipMemcpyDeviceToHost) == hipSuccess && hov == 1);
      for (void* p : {(void*) dk, (void*) dv, (void*) dwk, (void*) kp, (void*) vp, (void*) bt, (void*) dov})
        CHECK(hipFree(p) == hipSuccess);
    }

    // markov_in_many with negative prev (-1) must NOT fault and must zero the w1 half
    float *dstate = dev_z<float>(R), *dvec = dev_z<float>(2 * R);
    uint16_t* dw1 = dev_z<uint16_t>((size_t) V * R);
    const int32_t neg = -1;
    CHECK(hipMemcpy(did, &neg, 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemset(dvec, 0x5A, 2 * R * 4) == hipSuccess);
    CHECK(ink2_mtp_markov_in_many(dstate, dw1, did, 1, 1, R, dvec, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> hvec(2 * R);
    CHECK(hipMemcpy(hvec.data(), dvec, hvec.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t i = R; i < 2 * R; i++) CHECK(hvec[i] == 0.0f);

    for (void* p : {(void*) dscr, (void*) db, (void*) dc, (void*) dfb, (void*) dp, (void*) did, (void*) dstate,
                    (void*) dvec, (void*) dw1})
      CHECK(hipFree(p) == hipSuccess);
  }

  // 6. q8_experts Q8_ACT_INK2: bad gcap/ucap/sg refused BEFORE queueing q8_round onto stream
  {
    const void** wptr = dev_z<const void*>(3);
    int8_t* xq = dev_z<int8_t>(128);
    float* xqd = dev_z<float>(4);
    CHECK(hipMemset(xq, 0x5A, 128) == hipSuccess);
    std::vector<float> hx(128, 1.0f);
    CHECK(hipMemcpy(df, hx.data(), 128 * 4, hipMemcpyHostToDevice) == hipSuccess);
    Q8Experts e = {.act = Q8_ACT_INK2,
                   .gate_type = QTYPE_Q8_0,
                   .up_type = QTYPE_Q8_0,
                   .down_type = QTYPE_Q8_0,
                   .wg = wptr,
                   .wu = wptr + 1,
                   .wd = wptr + 2,
                   .cnt = di,
                   .xrow = di,
                   .xin = nullptr,
                   .n = 1,
                   .max_cnt = 1,
                   .max_entries = 0,
                   .h_cnt = nullptr,
                   .by_count = false,
                   .d = 128,
                   .ff = 128,
                   .x = df,
                   .x_rows = 1,
                   .xq = xq,
                   .xqd = xqd,
                   .scale = nullptr,
                   .win = nullptr,
                   .lim = 0.0f,
                   .sg = df,
                   .su = df,
                   .gcap = 0.0f,
                   .ucap = 25.0f,
                   .ga = nullptr,
                   .up = nullptr,
                   .h = df,
                   .h_rows = 1,
                   .hq = xq,
                   .hqd = xqd,
                   .y = df};
    for (float bad : {0.0f, -1.0f, (float) INFINITY, (float) NAN}) {
      e.gcap = bad, e.ucap = 25.0f;
      CHECK(!q8_experts(&e, nullptr));
      e.gcap = 4.0f, e.ucap = bad;
      CHECK(!q8_experts(&e, nullptr));
    }
    e.gcap = 4.0f, e.ucap = 25.0f, e.sg = nullptr;
    CHECK(!q8_experts(&e, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint8_t> got_xq(128);
    CHECK(hipMemcpy(got_xq.data(), xq, 128, hipMemcpyDeviceToHost) == hipSuccess);
    // Must be untouched 0x5A (proving q8_round was NOT queued before validation failed!)
    for (uint8_t b : got_xq) CHECK(b == 0x5A);
    CHECK(hipFree(wptr) == hipSuccess && hipFree(xq) == hipSuccess && hipFree(xqd) == hipSuccess);
  }

  // 7. ink2_to_kv5 / ink2_to_kv8: odd-aligned dst + subnormal amax (1/d overflow) + all-zero kv5
  {
    std::vector<float> row(INK2_MAX_HEAD, 0.0f);
    // Block 0: all zero; Block 1: subnormal tiny value where amax/15 != 0 but 1/d overflows to +inf
    row[32] = 1e-40f;
    // Block 2: normal values
    for (int i = 0; i < 32; i++) row[64 + i] = (float) (i - 16) * 0.25f;
    float* dx = dev_z<float>(INK2_MAX_HEAD);
    uint8_t *yk5 = dev_z<uint8_t>(INK2_KV5_RECORD + 16), *yk8 = dev_z<uint8_t>(INK2_KV8_RECORD + 16);
    CHECK(hipMemcpy(dx, row.data(), row.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    // Odd-aligned output pointer (yk5 + 1, yk8 + 1)
    CHECK(ink2_to_kv5(dx, 1, yk5 + 1, nullptr));
    CHECK(ink2_to_kv8(dx, 1, yk8 + 1, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint8_t> h5(INK2_KV5_RECORD), h8(INK2_KV8_RECORD);
    CHECK(hipMemcpy(h5.data(), yk5 + 1, h5.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h8.data(), yk8 + 1, h8.size(), hipMemcpyDeviceToHost) == hipSuccess);
    // Block 1 (subnormal 1e-40): must quantize cleanly to 0 (q+16 == 16 for kv5, 0 for kv8) and f16 scale == 0
    const int q5_sub = (h5[32 / 2] & 15) | ((h5[INK2_MAX_HEAD / 2 + 32 / 8] & 1) << 4);
    CHECK(q5_sub == 16);
    CHECK((int8_t) h8[32] == 0);
    // Block 0 (all-zero kv5): q+16 == 16 and f16 scale == 0
    const int q5_zero = (h5[0] & 15) | ((h5[INK2_MAX_HEAD / 2] & 1) << 4);
    CHECK(q5_zero == 16);
    uint16_t d0 = 0;
    std::memcpy(&d0, h5.data() + INK2_MAX_HEAD / 2 + INK2_MAX_HEAD / 8, 2);
    CHECK(d0 == 0);

    // Block 0 partial-NaN -> NaN f16 scale and zero signed codes (q5==16, q8==0); Block 1 +/-Inf -> +Inf scale & +/-15/+/-127
    std::fill(row.begin(), row.end(), 1.0f);
    row[5] = (float) NAN;
    row[32 + 2] = (float) INFINITY;
    row[32 + 3] = -(float) INFINITY;
    CHECK(hipMemcpy(dx, row.data(), row.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ink2_to_kv5(dx, 1, yk5, nullptr));
    CHECK(ink2_to_kv8(dx, 1, yk8, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(h5.data(), yk5, h5.size(), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(h8.data(), yk8, h8.size(), hipMemcpyDeviceToHost) == hipSuccess);
    uint16_t d5_0 = 0, d5_1 = 0, d8_0 = 0, d8_1 = 0;
    std::memcpy(&d5_0, h5.data() + INK2_MAX_HEAD / 2 + INK2_MAX_HEAD / 8 + 0, 2);
    std::memcpy(&d5_1, h5.data() + INK2_MAX_HEAD / 2 + INK2_MAX_HEAD / 8 + 2, 2);
    std::memcpy(&d8_0, h8.data() + INK2_MAX_HEAD + 0, 2);
    std::memcpy(&d8_1, h8.data() + INK2_MAX_HEAD + 2, 2);
    // f16 NaN has exp == 0x1f and mant != 0; +Inf is 0x7c00
    CHECK((d5_0 & 0x7c00u) == 0x7c00u && (d5_0 & 0x03ffu) != 0u);
    CHECK((d8_0 & 0x7c00u) == 0x7c00u && (d8_0 & 0x03ffu) != 0u);
    CHECK(d5_1 == 0x7c00u && d8_1 == 0x7c00u);
    for (int i = 0; i < 32; i++) {
      const int q5 = ((i & 1) ? (h5[i / 2] >> 4) : (h5[i / 2] & 15)) | (((h5[INK2_MAX_HEAD / 2 + i / 8] >> (i & 7)) & 1) << 4);
      CHECK(q5 == 16 && (int8_t) h8[i] == 0);
    }
    const int q5_pos = ((h5[(32 + 2) / 2] & 15)) | (((h5[INK2_MAX_HEAD / 2 + (32 + 2) / 8] >> 2) & 1) << 4);
    const int q5_neg = ((h5[(32 + 3) / 2] >> 4)) | (((h5[INK2_MAX_HEAD / 2 + (32 + 3) / 8] >> 3) & 1) << 4);
    CHECK(q5_pos == 31 && q5_neg == 1);
    CHECK((int8_t) h8[32 + 2] == 127 && (int8_t) h8[32 + 3] == -127);
    CHECK(hipFree(dx) == hipSuccess && hipFree(yk5) == hipSuccess && hipFree(yk8) == hipSuccess);
  }

  for (void* p : {(void*) df, (void*) di, (void*) du16, (void*) du8}) CHECK(hipFree(p) == hipSuccess);
  std::printf("  kernel validations, NaN/Inf, odd-align, subnormal, pad zeroing: ok\n");
}

static void check_model_backed() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  const std::string model_path =
      std::string(home) + "/Models/osmos/inkling-2-mini/Inkling-2-Mini-00001-of-00002.gguf";
  const std::string mtp_path = std::string(home) + "/Models/osmos/inkling-2-mini/ink2-mini-mtp-q8.gguf";
  if (access(model_path.c_str(), R_OK) || access(mtp_path.c_str(), R_OK)) {
    std::printf("  model-backed checks skipped (no Inkling-2-Mini)\n");
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf* gm = gguf_create(model_path.c_str(), err);
  CHECK(gm);
  Ink2Weights* w = ink2_weights_create(gm, err);
  CHECK(w);

  // max_ctx > INT32_MAX and max_tokens > MM_X16_ROWS_MAX refused
  {
    Ink2Options o{};
    o.max_ctx = (uint32_t) INT32_MAX + 1u, o.max_tokens = 32;
    osmos_clear(err);
    CHECK(!ink2_forward_create(w, &o, err) && err[0]);
    o.max_ctx = 512, o.max_tokens = MM_X16_ROWS_MAX + 1u;
    osmos_clear(err);
    CHECK(!ink2_forward_create(w, &o, err) && err[0]);
  }
  ink2_weights_destroy(w);
  gguf_destroy(gm);

  // Engine-level seq_draft_ready + batched seed_all/draft_all checks (MTP and DFlash2)
  const std::string df_path = std::string(home) + "/Models/inkling2-mini/osmos/ink2-mini-dflash2-q8.gguf";
  for (int mode = 0; mode < 2; mode++) {
    const std::string& dpath = mode == 0 ? mtp_path : df_path;
    if (access(dpath.c_str(), R_OK)) continue;
    OsmosFiles files = {model_path.c_str(), nullptr, nullptr, nullptr};
    osmos_clear(err);
    OsmosModel* m = osmos_open(&files, err);
    CHECK(m);
    OsmosOptions o{};
    o.max_ctx = 512, o.max_tokens = 128, o.kv_tokens = 2048, o.kv_q8 = true, o.drafter = dpath.c_str();
    osmos_clear(err);
    Osmos* e = osmos_create(m, &o, err);
    CHECK(e);
    OsmosSeq *s0 = oseq_create(e, err), *s1 = oseq_create(e, err), *s2 = oseq_create(e, err), *s3 = oseq_create(e, err);
    CHECK(s0 && s1 && s2 && s3);
    if (mode == 0) {
      // Unseeded sequence must NOT be draft-ready for MTP!
      CHECK(!oseq_draft_ready(s0));
    }
    // 32 repeated tokens/lane + model's greedy continuation so MTP & DFlash2 both draft full high-confidence blocks
    OsmosSeq* bseq[128];
    int32_t btok[128];
    OsmosSeq* lanes[4] = {s0, s1, s2, s3};
    for (int l = 0; l < 4; l++)
      for (int t = 0; t < 32; t++) bseq[l * 32 + t] = lanes[l], btok[l * 32 + t] = 1000 + l * 7;
    CHECK(osmos_batch(e, bseq, btok, 128, err));
    if (mode == 0) CHECK(!oseq_draft_ready(s0));
    int32_t ys4[4];
    for (int l = 0; l < 4; l++) CHECK(osmos_greedy(e, (uint32_t) (l * 32 + 31), 1, &ys4[l], err));
    // Duplicate sequence refusal in oseq_seed_all
    OsmosSeq* dup[2] = {s0, s0};
    const int32_t f_dup[2] = {0, 0}, t_dup[2] = {32, 32};
    osmos_clear(err);
    CHECK(!oseq_seed_all(dup, f_dup, t_dup, 2, err) && err[0]);
    // Inverted range refusal in oseq_seed_all
    const int32_t f_inv[1] = {32}, t_inv[1] = {2};
    osmos_clear(err);
    CHECK(!oseq_seed_all(&s0, f_inv, t_inv, 1, err) && err[0]);
    // Non-contiguous batched seed_all across 4 sequences (skipping s1's range to force non-contiguous tap gather!)
    const int32_t from4[4] = {0, 0, 2, 0}, to4[4] = {32, 0, 32, 24};
    CHECK(oseq_seed_all(lanes, from4, to4, 4, err));
    CHECK(oseq_seed(s1, 0, 32, err));
    // Seed remaining tokens for s3
    CHECK(oseq_seed(s3, 24, 32, err));
    // Duplicate sequence refusal in oseq_draft_all
    const int32_t ys2[2] = {ys4[0], ys4[1]};
    int32_t dr2[2][OSMOS_MAX_BLOCK];
    float cf2[2][OSMOS_MAX_BLOCK];
    int cnt2[2] = {0, 0};
    osmos_clear(err);
    CHECK(!oseq_draft_all(dup, ys2, 2, 0.0f, 0.0f, dr2, cf2, cnt2, err) && err[0]);
    // 4-lane concurrent draft_all == single-lane draft bit-for-bit (ids and confs)
    int32_t dr4[4][OSMOS_MAX_BLOCK], dr1[4][OSMOS_MAX_BLOCK];
    float cf4[4][OSMOS_MAX_BLOCK], cf1[4][OSMOS_MAX_BLOCK];
    int cnt4[4] = {}, cnt1[4] = {};
    CHECK(oseq_draft_all(lanes, ys4, 4, 0.0f, 0.0f, dr4, cf4, cnt4, err));
    for (int l = 0; l < 4; l++) {
      cnt1[l] = oseq_draft(lanes[l], ys4[l], 0.0f, 0.0f, dr1[l], cf1[l], err);
      if (cnt1[l] <= 0 || cnt4[l] != cnt1[l])
        std::fprintf(stderr, "  mode=%d lane=%d cnt4=%d cnt1=%d err=%s\n", mode, l, cnt4[l], cnt1[l], err);
      CHECK(cnt1[l] > 0 && cnt4[l] == cnt1[l]);
      for (int k = 0; k < cnt1[l]; k++) {
        CHECK(dr4[l][k] == dr1[l][k]);
        CHECK(std::memcmp(&cf4[l][k], &cf1[l][k], 4) == 0);
      }
    }
    if (mode == 0) {
      CHECK(oseq_draft_ready(s0));
      CHECK(oseq_rollback(s0, 1));
      CHECK(!oseq_draft_ready(s0));
    }
    for (OsmosSeq* s : lanes) oseq_destroy(s);
    osmos_destroy(e);
    osmos_close(m);
    std::printf("  model-backed %s 4-lane seed_all/draft_all == 1-lane 0-ULP + refusals: ok\n",
                mode == 0 ? "MTP" : "DFlash2");
  }
  std::printf("  model-backed ink2_forward bounds + oseq_draft_ready lifecycle: ok\n");
}

static void check_mtp_mixed_scratch() {
  // P1-6: mixed local (layer 0, df16) + global (layer 1, mtp) drafter scratch must size across ALL layers
  GgufTensor out_t = {};
  out_t.dims[1] = 1024;
  Ink2Weights w = {};
  w.output = &out_t;
  Ink2Mtp mtp = {};
  mtp.n_layers = 2;
  mtp.n_embd = 128;
  mtp.rank = 16;
  mtp.block = 6;
  mtp.n_heads = 8;
  mtp.n_kv_heads = 1;
  mtp.ff = 256;
  mtp.window = 1024;
  mtp.local[0] = true;
  mtp.local[1] = false;
  Ink2Forward f = {};
  f.w = &w;
  f.mtp = &mtp;
  f.max_ctx = 4096;
  f.max_tokens = 32;
  const AttnCoreDesc ad0 = ink2_mtp_desc(&f, 0, (uint32_t) mtp.block);
  const AttnCoreDesc ad1 = ink2_mtp_desc(&f, 1, (uint32_t) mtp.block);
  const uint64_t s0 = attn_core_scratch(&ad0), s1 = attn_core_scratch(&ad1);
  CHECK(s1 > s0);
  uint8_t dummy[16] = {};
  f.scratch = dummy;
  ink2_mtp_bind_scratch(&f);
  const uint64_t got_scr = (uint64_t) ((uint8_t*) f.md.f_rnn - (uint8_t*) f.md.scr);
  CHECK(got_scr >= (uint64_t) INK2_DRAFT_LANES * s1);
  std::printf("  P1-6 ink2 MTP mixed local/global scratch sizing: ok\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_ink2_safety_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_ink2_safety_gpu] skipped: no GPU\n");
    return 77;
  }
  check_null_api_guards();
  check_mtp_mixed_scratch();
  check_kernel_validations_and_edge_cases();
  check_model_backed();
  std::printf("[test_ink2_safety_gpu] ok\n");
  return 0;
}
