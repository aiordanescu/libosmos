// Nano's sparse down against both dense launches on the same entries: experts of their own weights, unused table slots,
// tables cut short, an entry past max_cnt.
#include "m5_fuse_common.h"
#include "m5_down.h"
extern "C" {
#include "osmos/gpu/m5_down.h"
}

namespace {

constexpr uint32_t R = 768, F = 4096, B = F / 32, D = 3072, S = 3, stride = R + 8, kExperts = 2;

static void run(uint32_t n, const uint8_t* w, const uint8_t* planes) {
  const uint32_t nk = n + 2;
  std::vector<int32_t> cnt(nk), start(nk);
  cnt[0] = n, cnt[1] = 1, cnt[2] = 1;
  start[1] = n, start[2] = n + 1;
  Dev<int32_t> c(cnt), x(start);
  std::vector<const void*> t(nk);
  for (int i = 0; i < 3; i++) t[i] = w + i % kExperts * m5down::expert_bytes(R, F);
  Dev<const void*> dense(t);
  for (int i = 0; i < 3; i++) t[i] = planes + i % kExperts * m5down::expert_bytes(R, F);
  Dev<const void*> packed(t);
  Dev<float> u(floats(n * D)), extra(floats(n * D)), wr(floats(S)), ret(floats(S)), rd(floats(S)), g(floats(D));
  const auto init = floats(n * D * S);
  Dev<float> ra(init), rb(init), oa(n * D + 8), ob(n * D + 8), ya(nk * stride), yb(nk * stride);
  M5Wide a = {ra.p, u.p, nullptr, wr.p, ret.p, 0.3f, rd.p, g.p, 1e-5f, S, D, oa.p}, b = a;
  b.R = rb.p, b.out = ob.p;
  for (int mode = 0; mode < 5; mode++) {  // inputs all 0, none, most; not finite with all and with most 0
    std::vector<int8_t> q(nk * F);
    auto d = floats(nk * B, 0.01f, 0.2f);
    for (auto& v : q) {
      if (mode == 1) v = 1 + rnd32() % 127;
      if ((mode == 2 || mode == 4) && !(rnd32() % 7)) v = (int8_t) rnd32();
    }
    if (mode >= 3) d[0] = NAN, d[B + 1] = INFINITY, d[2 * B + 2] = -INFINITY;
    Dev<int8_t> h(q);
    Dev<float> hd(d);
    a.extra_u = b.extra_u = mode % 2 ? extra.p : nullptr;
    // the whole table; no bound given; the first two entries alone; entry 0 past max_cnt, which q8_group_by_count skips
    // (no launch of the engine has one, and the old merged launch would run it)
    for (int cut = 0; cut < (n > 1 ? 4 : 3); cut++)
      for (int wide = 0; wide <= (cut < 3 && n <= MV_MAX_TOKENS); wide++) {
        const uint32_t most = cut == 3 ? n - 1 : n, entries = cut == 1 ? 0 : cut == 2 ? 2 : nk;
        M5Experts e = {QTYPE_MXFP4, dense.p, c.p, x.p, nullptr, nk, most, entries, R, F, h.p, hd.p};
        ya.guard(), yb.guard();
        CHECK(wide ? m5_experts_down_wide(&e, ya.p, stride, &a, n, nullptr)
                   : q8_group_by_count(e.type, e.w, nullptr, e.cnt, e.xrow, nullptr, nk, most, entries, true, R, F, h.p,
                                       hd.p, ya.p, stride, nullptr));
        e.w = packed.p;
        CHECK(m5_down_mv(&e, yb.p, stride, wide ? &b : nullptr, wide ? n : 0, nullptr));
        same(ya, yb, "down", n), same(ra, rb, "residual", n), same(oa, ob, "norm", n);
      }
  }
}
}  // namespace

int main() {
#if defined(__CUDACC__)
  return 77;
#endif
  int nd;
  if (hipGetDeviceCount(&nd) != hipSuccess || nd < 1) return 77;
  auto bytes = weights(QTYPE_MXFP4, kExperts * R, F);
  // One output row per exponent. Other rows stay near unity so overflow cannot hide summation errors.
  for (unsigned r = 0; r < 256; r++) bytes[r * B * m5down::kBytes] = (uint8_t) r;
  Dev<uint8_t> w(bytes), planes(bytes.size());
  for (uint32_t i = 0; i < kExperts; i++) {
    const uint64_t at = i * m5down::expert_bytes(R, F);
    CHECK(m5_down_pack(w.p + at, planes.p + at, R, F, nullptr));
  }
  for (uint32_t n = 1; n <= Q8_MAX_TOKENS; n++) run(n, w.p, planes.p);
  puts("test_m5_down_gpu: OK");
}
