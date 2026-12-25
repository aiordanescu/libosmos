#pragma once
#include "m5_fuse_common.h"

// a decode's router state: two of them, one for each path
struct Routed {
  static constexpr uint32_t E = 512, K = 10, LAT = 768, NT = 8;
  Dev<int32_t> gidx, sidx, cnt, xrow, fault;
  Dev<float> wsel, xqd;
  Dev<const void*> wptr;
  Dev<uint32_t> picks;
  Dev<int8_t> xq;
  Routed()
      : gidx(NT * K), sidx(NT * K), cnt(NT * K), xrow(NT * K), fault(1), wsel(NT * K), xqd(NT * LAT / 32),
        wptr(3 * NT * K), picks(std::vector<uint32_t>(E, 7u)), xq(NT * LAT) {}
  void same_as(const Routed& o, const char* what, uint32_t nt) const {
    char b[128];
    const auto at = [&](const char* f) { return snprintf(b, sizeof b, "%s: %s", what, f), b; };
    same(fault, o.fault, at("fault"), nt), same(cnt, o.cnt, at("cnt"), nt), same(xrow, o.xrow, at("xrow"), nt);
    same(gidx, o.gidx, at("gidx"), nt), same(sidx, o.sidx, at("sidx"), nt), same(wsel, o.wsel, at("wsel"), nt);
    same(wptr, o.wptr, at("wptr"), nt), same(picks, o.picks, at("picks"), nt), same(xq, o.xq, at("xq"), nt);
    same(xqd, o.xqd, at("xqd"), nt);
  }
};

// a router's inputs: `shared` of the tokens' picks the same experts, ties among the logits, `bad` an expert without weights
struct RouterIn {
  std::vector<float> l;
  std::vector<const void*> t;
  Dev<float> logits, bias, x;
  Dev<const void*> tab;
  static std::vector<float> make_logits(bool shared) {
    auto v = floats((size_t) Routed::NT * Routed::E, -6.0f, 6.0f);
    for (uint32_t t = 0; t < Routed::NT; t++)
      for (uint32_t e = 0; e < Routed::E; e++) {
        float& f = v[t * Routed::E + e];
        if (shared && e % 37 == 3 && t % 3 != 2) f = 7.0f + (float) (e % 5);  // ties, and rows two tokens or more share
      }
    return v;
  }
  static std::vector<const void*> make_tab(bool bad) {
    std::vector<const void*> v(3 * Routed::E);
    for (size_t i = 0; i < v.size(); i++) v[i] = (const void*) (0x1000 + 64 * i);
    if (bad)
      for (uint32_t e = 0; e < Routed::E; e += 2) v[Routed::E + e] = nullptr;
    return v;
  }
  RouterIn(bool shared, bool bad)
      : logits(make_logits(shared)), bias(floats(Routed::E, -0.01f, 0.01f)),
        x(floats((size_t) Routed::NT * Routed::LAT)), tab(make_tab(bad)) {}
  M5RouteFew few(const Routed& r, uint32_t nt, OpsScore sc) const {
    return {logits.p, bias.p, nt, Routed::K, Routed::E, 1.3f, sc, tab.p, r.gidx.p, r.sidx.p, r.wsel.p, r.cnt.p, r.xrow.p,
            r.wptr.p, r.fault.p, r.picks.p, x.p, Routed::LAT, r.xq.p, r.xqd.p};
  }
  void apart(const Routed& r, uint32_t nt, OpsScore sc) const {
    CHECK(route_tok_scored_q8(logits.p, bias.p, nt, Routed::K, Routed::E, 1.3f, sc, q8_decode_chunk(nt), tab.p, nullptr,
                              nullptr, r.gidx.p, r.sidx.p, r.wsel.p, r.cnt.p, r.xrow.p, r.wptr.p, r.fault.p, r.picks.p,
                              x.p, Routed::LAT, r.xq.p, r.xqd.p, nullptr));
  }
};

static void test_scan() {
  constexpr uint32_t H = 24, K = 128, V = 64, P = 3, C = H * (K + P * K + P * V), SL = 9, NS = 4, NT = 8;
  Dev<float> conv_w(floats(C * 4, -0.5f, 0.5f)), a_log(floats(H, -1.0f, 1.0f)), dtb(floats(H)), nw(floats(H * V));
  const RouterIn in[3] = {{false, false}, {true, false}, {true, true}};
  struct State {
    std::vector<Dev<float>*> conv, ssm;
    std::vector<float*> pc, ps;
    Dev<float> qkv, dec, beta, o, og;
    State() : qkv(NT * C), dec(NT * H), beta(NT * H * P), o(NT * H * V), og(NT * H * V) {}
    ~State() {
      for (auto* d : conv) delete d;
      for (auto* d : ssm) delete d;
    }
  };
  int trial = 0;
  for (uint32_t nt = 1; nt <= NT; nt++)
    for (uint32_t ns = 1; ns <= NS && ns <= nt; ns++, trial++) {
      State a, b;
      std::vector<uint32_t> off(ns), len(ns, 1);
      for (uint32_t i = ns; i < nt; i++) len[rnd32() % ns]++;
      for (uint32_t s = 1; s < ns; s++) off[s] = off[s - 1] + len[s - 1];
      std::vector<int32_t> pos(ns);
      for (uint32_t s = 0; s < ns; s++) pos[s] = (trial + s) % 3 == 0 ? -1 : (int32_t) (rnd32() % 40);
      for (uint32_t s = 0; s < ns; s++) {
        const auto c0 = floats((size_t) SL * C * 3), s0 = floats((size_t) SL * H * V * K, -0.1f, 0.1f);
        for (State* q : {&a, &b}) {
          q->conv.push_back(new Dev<float>(c0)), q->ssm.push_back(new Dev<float>(s0));
          q->pc.push_back(q->conv.back()->p), q->ps.push_back(q->ssm.back()->p);
        }
      }
      Dev<uint32_t> d_off(off), d_len(len);
      Dev<int32_t> d_pos(pos);
      Dev<float*> pca(a.pc), psa(a.ps), pcb(b.pc), psb(b.ps);
      Dev<float> qkv_in(floats((size_t) nt * C)), z(floats((size_t) nt * H * V));
      const auto dec0 = floats(NT * H), beta0 = floats(NT * H * P);
      for (State* q : {&a, &b}) {
        CHECK(hipMemcpy(q->dec.p, dec0.data(), dec0.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(q->beta.p, beta0.data(), beta0.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
      }
      const M5GdpBatch ba = {ns, d_off.p, d_len.p, d_pos.p, SL, pca.p, psa.p, nt - ns + 1};
      M5GdpBatch bb = ba;
      bb.conv_states = pcb.p, bb.ssm_states = psb.p;
      CHECK(m5_gdp_conv_norm_gates(&ba, qkv_in.p, conv_w.p, C, 4, a.qkv.p, nullptr, a.dec.p, a.beta.p, a_log.p, dtb.p,
                                   -9.0f, H, K, V, P, nt, nullptr));
      CHECK(m5_gdp_recur(&ba, a.qkv.p, a.dec.p, a.beta.p, a_log.p, dtb.p, -9.0f, H, K, V, P, true, a.o.p, nullptr));
      CHECK(m5_gdp_o_gate_norm(a.o.p, z.p, nw.p, 1e-5f, nt, H, V, a.og.p, nullptr, nullptr));
      const M5GdpScan g = {qkv_in.p, conv_w.p, a_log.p, dtb.p, z.p, nw.p, b.qkv.p, b.dec.p, b.beta.p, b.o.p, b.og.p,
                           C, H, -9.0f, 1e-5f};
      CHECK(m5_gdp_scan_ok(nt, C, 4, H, K, V, P) && !m5_gdp_scan_ok(M5_SCAN_MAX_TOKENS + 1, C, 4, H, K, V, P));
      if (trial % 4 == 3) {
        CHECK(m5_gdp_scan(&bb, &g, nt, nullptr, nullptr));
      } else {
        const OpsScore sc = trial & 1 ? OPS_SCORE_SIGMOID : OPS_SCORE_SIGMOID_LOGIT_BIAS;
        Routed ra, rb;
        const RouterIn& i = in[trial % 4];
        const M5RouteFew few = i.few(rb, nt, sc);
        i.apart(ra, nt, sc);
        CHECK(m5_route_few_ok(&few) && m5_gdp_scan(&bb, &g, nt, &few, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        rb.same_as(ra, i.tab.bytes() == in[2].tab.bytes() ? "scan's router (fault)" : "scan's router", nt);
      }
      CHECK(hipDeviceSynchronize() == hipSuccess);
      same(a.qkv, b.qkv, "scan qkv", nt), same(a.dec, b.dec, "scan decay", nt), same(a.beta, b.beta, "scan beta", nt);
      same(a.o, b.o, "scan o", nt), same(a.og, b.og, "scan og", nt);
      for (uint32_t s = 0; s < ns; s++)
        same(*a.conv[s], *b.conv[s], "scan conv ring", nt), same(*a.ssm[s], *b.ssm[s], "scan ssm ring", nt);
    }
  // verify multi-stream verify batches > 8 tokens (nt = 12, 16, 20; router NULL) match separate launches bit-exact
  for (uint32_t nt : {12u, 16u, 20u}) {
    const uint32_t ns = nt == 12u ? 4u : 8u;
    std::vector<uint32_t> off(ns), len(ns, 1u);
    for (uint32_t i = ns; i < nt; i++) len[i % ns]++;
    for (uint32_t s = 1; s < ns; s++) off[s] = off[s - 1] + len[s - 1];
    std::vector<int32_t> pos(ns, 17);
    std::vector<Dev<float>*> ca, sa, cb, sb;
    std::vector<float*> pca_v, psa_v, pcb_v, psb_v;
    for (uint32_t s = 0; s < ns; s++) {
      const auto c0 = floats((size_t) SL * C * 3), s0 = floats((size_t) SL * H * V * K, -0.1f, 0.1f);
      ca.push_back(new Dev<float>(c0)); sa.push_back(new Dev<float>(s0));
      cb.push_back(new Dev<float>(c0)); sb.push_back(new Dev<float>(s0));
      pca_v.push_back(ca.back()->p); psa_v.push_back(sa.back()->p);
      pcb_v.push_back(cb.back()->p); psb_v.push_back(sb.back()->p);
    }
    Dev<uint32_t> d_off(off), d_len(len);
    Dev<int32_t> d_pos(pos);
    Dev<float*> pca(pca_v), psa(psa_v), pcb(pcb_v), psb(psb_v);
    Dev<float> qkv_in(floats((size_t) nt * C)), z(floats((size_t) nt * H * V));
    const auto dec0 = floats((size_t) nt * H), beta0 = floats((size_t) nt * H * P);
    Dev<float> qa(nt * C), da(dec0), ba_(beta0), oa(nt * H * V), oga(nt * H * V);
    Dev<float> qb(nt * C), db(dec0), bb_(beta0), ob(nt * H * V), ogb(nt * H * V);
    const M5GdpBatch mba = {ns, d_off.p, d_len.p, d_pos.p, SL, pca.p, psa.p, 4u};
    M5GdpBatch mbb = mba;
    mbb.conv_states = pcb.p, mbb.ssm_states = psb.p;
    CHECK(m5_gdp_conv_norm_gates(&mba, qkv_in.p, conv_w.p, C, 4, qa.p, nullptr, da.p, ba_.p, a_log.p, dtb.p, -9.0f, H, K, V, P, nt, nullptr));
    CHECK(m5_gdp_recur(&mba, qa.p, da.p, ba_.p, a_log.p, dtb.p, -9.0f, H, K, V, P, true, oa.p, nullptr));
    CHECK(m5_gdp_o_gate_norm(oa.p, z.p, nw.p, 1e-5f, nt, H, V, oga.p, nullptr, nullptr));
    const M5GdpScan g = {qkv_in.p, conv_w.p, a_log.p, dtb.p, z.p, nw.p, qb.p, db.p, bb_.p, ob.p, ogb.p, C, H, -9.0f, 1e-5f};
    CHECK(m5_gdp_scan_ok(nt, C, 4, H, K, V, P) && m5_gdp_scan(&mbb, &g, nt, nullptr, nullptr) && hipDeviceSynchronize() == hipSuccess);
    same(qa, qb, "scan wide qkv", nt), same(da, db, "scan wide decay", nt), same(ba_, bb_, "scan wide beta", nt);
    same(oa, ob, "scan wide o", nt), same(oga, ogb, "scan wide og", nt);
    for (uint32_t s = 0; s < ns; s++) {
      same(*ca[s], *cb[s], "scan wide conv", nt), same(*sa[s], *sb[s], "scan wide ssm", nt);
      delete ca[s]; delete sa[s]; delete cb[s]; delete sb[s];
    }
  }
  printf("  m5_gdp_scan: 1..8 rows (+ router) and 12..20 rows (verify): the separate launches' bits\n");
}
