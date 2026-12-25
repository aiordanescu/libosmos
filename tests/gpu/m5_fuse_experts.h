#pragma once
#include "m5_fuse_scan.h"

// routed experts over real MXFP4 weights (a few matrices, many experts pointing at each), tables by the router
static void test_experts() {
  constexpr uint32_t E = Routed::E, K = Routed::K, LAT = Routed::LAT, NT = Routed::NT;
  constexpr uint32_t FF = 4096, D = 768, HV = 1536, MATS = 4, SH = 1024, S = 3;
  Dev<uint8_t> up(weights(QTYPE_MXFP4, (uint64_t) MATS * FF, LAT)), down(weights(QTYPE_MXFP4, (uint64_t) MATS * LAT, FF));
  Dev<uint8_t> bf(weights(QTYPE_BF16, D + 5, HV)), fp8(weights(QTYPE_MXFP8, D + 5, HV)), shw(weights(QTYPE_MXFP8, SH, D));
  Dev<float> xo(floats((size_t) NT * HV)), xs(floats((size_t) NT * D)), gamma(floats(D)), lg(floats(LAT));
  Dev<float> wl(floats(S)), rl(floats(S)), rd(floats(S)), extra(floats((size_t) NT * D));
  const auto R0 = floats((size_t) NT * S * D);
  RouterIn in[2] = {{false, false}, {true, false}};
  for (RouterIn& i : in) {
    std::vector<const void*> t(3 * E);
    for (uint32_t e = 0; e < E; e++) {
      t[e] = up.p + (e % MATS) * (up.n / MATS), t[E + e] = down.p + (e % MATS) * (down.n / MATS), t[2 * E + e] = up.p;
    }
    CHECK(hipMemcpy(i.tab.p, t.data(), t.size() * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
  }
  for (uint32_t nt = 1; nt <= NT; nt++)
    for (int v = 0; v < 4; v++) {
      const RouterIn& i = in[v & 1];
      const uint32_t nk = nt * K, chunk = q8_decode_chunk(nt), cap = route_tok_max_entries(nk, E, chunk);
      Routed r;
      i.apart(r, nt, OPS_SCORE_SIGMOID_LOGIT_BIAS);
      Dev<int8_t> hqa((size_t) nk * FF), hqb((size_t) nk * FF);
      Dev<float> hda((size_t) nk * FF / 32), hdb((size_t) nk * FF / 32);
      Dev<float> oa((size_t) nt * (D + 8)), ob((size_t) nt * (D + 8)), qa(8 * 8), qb(8 * 8);
      const uint32_t ty = v & 2 ? QTYPE_MXFP8 : QTYPE_BF16;
      const void* sw = v & 2 ? fp8.p : bf.p;
      const MvOut la[2] = {{oa.p, D, D + 8}, {qa.p, 5, 8}}, lb[2] = {{ob.p, D, D + 8}, {qb.p, 5, 8}};
      const MvSlab slab = {ty, HV, sw, xo.p, HV, 2, lb};
      const void* const* wup = r.wptr.p;
      CHECK(q8_group_crelu2_q8(QTYPE_MXFP4, wup, nullptr, r.cnt.p, r.xrow.p, r.gidx.p, nk, chunk, cap, true, FF, LAT,
                               r.xq.p, r.xqd.p, 1.7f, r.wsel.p, hqa.p, hda.p, nullptr));
      CHECK(mv_joint(ty, sw, HV, xo.p, HV, nt, la, 2, nullptr));
      const M5Experts eu = {QTYPE_MXFP4, wup, r.cnt.p, r.xrow.p, r.gidx.p, nk, chunk, cap, FF, LAT, r.xq.p, r.xqd.p};
      if (nt == NT && (v & 1)) {
        // verify deterministic cnt >= 5 coverage so the 2nd launch (many(e)) in up_slab & down_wide is exercised
        std::vector<int32_t> hcnt(nk);
        CHECK(hipMemcpy(hcnt.data(), r.cnt.p, nk * 4, hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hcnt[0] >= 5);
      }
      const bool takes = v & 2 ? nt >= 2 && nt <= 4 : nt <= 6;
      CHECK(m5_experts_up_slab_ok(&eu, &slab, nt) == takes);
      CHECK(m5_experts_up_slab(&eu, 1.7f, r.wsel.p, hqb.p, hdb.p, &slab, nt, nullptr) == takes);
      CHECK(hipDeviceSynchronize() == hipSuccess);
      if (takes) {
        same(hqa, hqb, "experts up: hq", nt), same(hda, hdb, "experts up: hqd", nt);
        same(oa, ob, "experts up: the slab", nt), same(qa, qb, "experts up: the slab's second", nt);
      }

      Dev<float> ya((size_t) nk * LAT), yb((size_t) nk * LAT), Ra(R0), Rb(R0), na((size_t) NT * D), nb((size_t) NT * D);
      const float* ex = v & 2 ? extra.p : nullptr;
      CHECK(q8_group_by_count(QTYPE_MXFP4, wup + nk, nullptr, r.cnt.p, r.xrow.p, nullptr, nk, chunk, cap, true, LAT, FF,
                              hqa.p, hda.p, ya.p, LAT, nullptr));
      CHECK(m5_wide_write_read_norm(Ra.p, xs.p, ex, wl.p, rl.p, 0.3f, rd.p, gamma.p, nullptr, nullptr, 1e-5f, nt, S, D,
                                    na.p, nullptr, nullptr, nullptr, nullptr));
      const M5Experts ed = {QTYPE_MXFP4, wup + nk, r.cnt.p, r.xrow.p, nullptr, nk, chunk, cap, LAT, FF, hqa.p, hda.p};
      const M5Wide w = {Rb.p, xs.p, ex, wl.p, rl.p, 0.3f, rd.p, gamma.p, 1e-5f, S, D, nb.p};
      CHECK(m5_experts_down_wide_ok(&ed, &w, nt) && m5_experts_down_wide(&ed, yb.p, LAT, &w, nt, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      same(ya, yb, "experts down: y", nt), same(Ra, Rb, "experts down: R", nt), same(na, nb, "experts down: norm", nt);

      Dev<float> sa((size_t) nt * SH), sb((size_t) nt * SH), ga((size_t) NT * LAT), gb((size_t) NT * LAT);
      CHECK(mv_strided_crelu2(QTYPE_MXFP8, shw.p, SH, D, xs.p, D, nt, 1.7f, sa.p, SH, nullptr));
      CHECK(m5_gather_sum_rms(ya.p, r.sidx.p, K, nt, LAT, lg.p, 1e-5f, ga.p, nullptr, nullptr));
      const M5Gather g = {ya.p, r.sidx.p, K, LAT, lg.p, 1e-5f, gb.p};
      CHECK(m5_crelu2_gather_ok(QTYPE_MXFP8, D, &g, nt));
      CHECK(m5_crelu2_gather(QTYPE_MXFP8, shw.p, SH, D, xs.p, D, nt, 1.7f, sb.p, SH, &g, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      same(sa, sb, "shared up", nt), same(ga, gb, "gather", nt);
      M5Experts bad = eu;
      bad.type = QTYPE_Q4_K;
      CHECK(!m5_experts_up_slab_ok(&bad, &slab, nt) && !m5_experts_down_wide_ok(&bad, &w, nt));
      CHECK(!m5_crelu2_gather_ok(QTYPE_BF16, D, &g, nt) && !m5_experts_up_slab_ok(&eu, &slab, 9));
    }
  // also verify IQ1_M and IQ2_XS expert types (nemochonk-nano-liberated-q1)
  for (uint32_t ety : {QTYPE_IQ1_M, QTYPE_IQ2_XS}) {
    Dev<uint8_t> eup(weights(ety, (uint64_t) MATS * FF, LAT)), edn(weights(ety, (uint64_t) MATS * LAT, FF));
    RouterIn ri(true, false);
    std::vector<const void*> t(3 * E);
    for (uint32_t e = 0; e < E; e++) {
      t[e] = eup.p + (e % MATS) * (eup.n / MATS), t[E + e] = edn.p + (e % MATS) * (edn.n / MATS), t[2 * E + e] = eup.p;
    }
    CHECK(hipMemcpy(ri.tab.p, t.data(), t.size() * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
    for (uint32_t nt : {1u, 4u, 8u}) {
      const uint32_t nk = nt * K, chunk = q8_decode_chunk(nt), cap = route_tok_max_entries(nk, E, chunk);
      Routed r;
      ri.apart(r, nt, OPS_SCORE_SIGMOID_LOGIT_BIAS);
      Dev<int8_t> hqa((size_t) nk * FF), hqb((size_t) nk * FF);
      Dev<float> hda((size_t) nk * FF / 32), hdb((size_t) nk * FF / 32);
      Dev<float> oa((size_t) nt * D), ob((size_t) nt * D);
      const MvOut la = {oa.p, D, D}, lb = {ob.p, D, D};
      const MvSlab slab = {QTYPE_BF16, HV, bf.p, xo.p, HV, 1, &lb};
      CHECK(q8_group_crelu2_q8(ety, r.wptr.p, nullptr, r.cnt.p, r.xrow.p, r.gidx.p, nk, chunk, cap, true, FF, LAT,
                               r.xq.p, r.xqd.p, 1.7f, r.wsel.p, hqa.p, hda.p, nullptr));
      CHECK(mv_joint(QTYPE_BF16, bf.p, HV, xo.p, HV, nt, &la, 1, nullptr));
      const M5Experts eu = {ety, r.wptr.p, r.cnt.p, r.xrow.p, r.gidx.p, nk, chunk, cap, FF, LAT, r.xq.p, r.xqd.p};
      if (nt <= 6u) {
        CHECK(m5_experts_up_slab_ok(&eu, &slab, nt) && m5_experts_up_slab(&eu, 1.7f, r.wsel.p, hqb.p, hdb.p, &slab, nt, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        same(hqa, hqb, "iq experts up: hq", nt), same(hda, hdb, "iq experts up: hqd", nt), same(oa, ob, "iq experts up: slab", nt);
      }
      Dev<float> ya((size_t) nk * LAT), yb((size_t) nk * LAT), Ra(R0), Rb(R0), na((size_t) NT * D), nb((size_t) NT * D);
      CHECK(q8_group_by_count(ety, r.wptr.p + nk, nullptr, r.cnt.p, r.xrow.p, nullptr, nk, chunk, cap, true, LAT, FF,
                              hqa.p, hda.p, ya.p, LAT, nullptr));
      CHECK(m5_wide_write_read_norm(Ra.p, xs.p, nullptr, wl.p, rl.p, 0.3f, rd.p, gamma.p, nullptr, nullptr, 1e-5f, nt, S, D,
                                    na.p, nullptr, nullptr, nullptr, nullptr));
      const M5Experts ed = {ety, r.wptr.p + nk, r.cnt.p, r.xrow.p, nullptr, nk, chunk, cap, LAT, FF, hqa.p, hda.p};
      const M5Wide w = {Rb.p, xs.p, nullptr, wl.p, rl.p, 0.3f, rd.p, gamma.p, 1e-5f, S, D, nb.p};
      CHECK(m5_experts_down_wide_ok(&ed, &w, nt) && m5_experts_down_wide(&ed, yb.p, LAT, &w, nt, nullptr));
      CHECK(hipDeviceSynchronize() == hipSuccess);
      same(ya, yb, "iq experts down: y", nt), same(Ra, Rb, "iq experts down: R", nt), same(na, nb, "iq experts down: norm", nt);
    }
  }
  printf("  m5_experts_up_slab / _down_wide (MXFP4/IQ1_M/IQ2_XS), m5_crelu2_gather: 1..8 rows: the separate bits\n");
}
