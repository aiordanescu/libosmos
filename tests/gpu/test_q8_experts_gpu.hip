// q8_experts on route_tok's tables (osmos/gpu/q8.h, osmos/gpu/route.h): a step's routed experts three ways, each pick's
// output row byte for byte - exact (a launch of count 1, the rest in ranges up to max_cnt), by_count (a launch a range
// of counts at its most, over the entries capped by route_tok_max_entries) and each token alone (a step of one: no
// expert shared) - at 1 .. Q8_MAX_TOKENS and multi-chunk (24, 32) tokens, picks crowded onto hot experts, saturating
// route_tok_max_entries exactly (72 live entries at n=24), and uniform 4x64 (proving n/lo uses nk, not max_entries),
// at Hy4's (Q3_K / Q4_K), Qwen's (IQ3_XXS / IQ4_NL), Qwen4 GSQ-RCO's (IQ3_S), MiniCPM5's (Q8_0, and its Q4_K_M's
// Q4_K: the 16-lane fused gate / up beyond Q8_0) and DeepSeek's (IQ1_M, IQ2_XXS / IQ2_XS) shapes.
// random weights (their bits alone: the same computation the same bits, NaN or not).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

extern "C" {
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/mv.h"
#include "lane.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

template <class T>
static T* dev(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc((void**) &p, n * sizeof(T) + 256) == hipSuccess);
  CHECK(hipMemset(p, 0, n * sizeof(T) + 256) == hipSuccess);
  return p;
}

template <class T>
static std::vector<T> down(const T* p, size_t n) {
  std::vector<T> v(n);
  CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}

struct Shape {
  const char* name;
  uint32_t d, ff, gate_up, down_type;
  bool l16;  // gate / up's activations rounded in their own kernel at 16 lanes (q8_experts_round_fused, the lane's)
};

constexpr uint32_t kExperts = 64, kK = 8, kHot = 10, kMaxN = 32;

// a step's tables (route_tok) and its experts (q8_experts, by_count or exact, or split q8_experts_gu + q8_experts_dn):
// each pick's output row (sidx's)
static std::vector<float> run(const Shape& S, const void* const* tab, const std::vector<int32_t>& idx,
                              const std::vector<float>& w, const float* x, uint32_t n, bool by_count,
                              uint32_t max_entries = 0, bool fuse_h = false, bool host_counts = false,
                              int act = Q8_ACT_LANE, const float* d_sg = nullptr, const float* d_su = nullptr,
                              bool split_gu_dn = false) {
  const uint32_t nk = n * kK, chunk = q8_decode_chunk(n);
  int32_t *d_idx = dev<int32_t>(nk), *gidx = dev<int32_t>(nk), *sidx = dev<int32_t>(nk), *cnt = dev<int32_t>(nk),
          *xrow = dev<int32_t>(nk), *fault = dev<int32_t>(1);
  float *d_w = dev<float>(nk), *wsel = dev<float>(nk), *h = dev<float>((size_t) nk * S.ff), *y = dev<float>((size_t) nk * S.d),
        *xqd = dev<float>((size_t) n * S.d / 32), *hqd = dev<float>((size_t) nk * S.ff / 32);
  int8_t *xq = dev<int8_t>((size_t) n * S.d), *hq = dev<int8_t>((size_t) nk * S.ff);
  const void** wptr = dev<const void*>(3 * (size_t) nk);
  CHECK(hipMemcpy(d_idx, idx.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_w, w.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  Q8Experts e = {.act = act, .gate_type = S.gate_up, .up_type = S.gate_up, .down_type = S.down_type,
                       .wg = wptr, .wu = wptr + nk, .wd = wptr + 2 * nk, .cnt = cnt, .xrow = xrow, .xin = gidx,
                       .n = nk, .max_cnt = chunk, .max_entries = max_entries, .h_cnt = nullptr, .by_count = by_count,
                       .d = S.d, .ff = S.ff, .x = x, .x_rows = n, .xq = xq, .xqd = xqd,
                       .scale = act == Q8_ACT_LANE ? wsel : nullptr, .win = nullptr, .lim = 7.0f,
                       .sg = d_sg, .su = d_su, .gcap = 4.0f, .ucap = 25.0f,
                       .h = fuse_h ? nullptr : h, .h_rows = nk, .hq = hq, .hqd = hqd, .y = y};
  CHECK(route_tok(d_idx, d_w, n, kK, kExperts, chunk, tab, gidx, sidx, wsel, cnt, xrow, wptr, fault, nullptr));
  std::vector<int32_t> h_cnt;
  if (host_counts) {  // the counts on the host (a membrane's tables): a launch a run of one count, not exact
    CHECK(hipDeviceSynchronize() == hipSuccess);
    h_cnt = down(cnt, nk);
    e.h_cnt = h_cnt.data(), e.by_count = false;
  }
  if (split_gu_dn) {
    CHECK(q8_experts_gu(&e, nullptr));
    CHECK(q8_experts_dn(&e, nullptr));
  } else {
    CHECK(q8_experts(&e, nullptr));
  }
  if (act == Q8_ACT_LANE && by_count && max_entries == 0 && n == Q8_MAX_TOKENS) {
    Q8Experts bad = e;
    bad.max_cnt = Q8_MAX_TOKENS + 1;
    CHECK(!q8_experts(&bad, nullptr));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess && down(fault, 1)[0] == 0);
  const std::vector<int32_t> rows = down(sidx, nk);
  const std::vector<float> all = down(y, (size_t) nk * S.d);
  std::vector<float> out((size_t) nk * S.d);
  for (uint32_t m = 0; m < nk; m++)
    std::memcpy(out.data() + (size_t) m * S.d, all.data() + (size_t) rows[m] * S.d, S.d * 4);
  for (void* p : {(void*) d_idx, (void*) gidx, (void*) sidx, (void*) cnt, (void*) xrow, (void*) fault, (void*) d_w,
                  (void*) wsel, (void*) h, (void*) y, (void*) xqd, (void*) hqd, (void*) xq, (void*) hq, (void*) wptr})
    CHECK(hipFree(p) == hipSuccess);
  return out;
}

// Separate-launch reference for Q8_ACT_INK2: q8_round + q8_group_tok(gate) + q8_group_tok(up) + ink2_swiglu_rows +
// q8_round + q8_group_tok(down), proving Q8_ACT_INK2 gate_up/fused matches unfused ops bit-for-bit
static std::vector<float> run_ink2_ref(const Shape& S, const void* const* tab, const std::vector<int32_t>& idx,
                                       const std::vector<float>& w, const float* x, uint32_t n,
                                       const float* d_sg, const float* d_su) {
  const uint32_t nk = n * kK, chunk = q8_decode_chunk(n);
  int32_t *d_idx = dev<int32_t>(nk), *gidx = dev<int32_t>(nk), *sidx = dev<int32_t>(nk), *cnt = dev<int32_t>(nk),
          *xrow = dev<int32_t>(nk), *fault = dev<int32_t>(1);
  float *d_w = dev<float>(nk), *wsel = dev<float>(nk), *ga = dev<float>((size_t) nk * S.ff),
        *up = dev<float>((size_t) nk * S.ff), *h = dev<float>((size_t) nk * S.ff),
        *y = dev<float>((size_t) nk * S.d), *xqd = dev<float>((size_t) n * S.d / 32),
        *hqd = dev<float>((size_t) nk * S.ff / 32);
  int8_t *xq = dev<int8_t>((size_t) n * S.d), *hq = dev<int8_t>((size_t) nk * S.ff);
  const void** wptr = dev<const void*>(3 * (size_t) nk);
  CHECK(hipMemcpy(d_idx, idx.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_w, w.data(), nk * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(route_tok(d_idx, d_w, n, kK, kExperts, chunk, tab, gidx, sidx, wsel, cnt, xrow, wptr, fault, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  const std::vector<int32_t> h_cnt = down(cnt, nk);
  CHECK(q8_round(x, n, S.d, S.d, xq, xqd, nullptr));
  for (uint32_t a = 0, z; a < nk; a = z) {
    for (z = a + 1; z < nk && h_cnt[z] == h_cnt[a];) z++;
    if (h_cnt[a] <= 0) continue;
    CHECK(q8_group_tok(S.gate_up, wptr + a, cnt + a, xrow + a, gidx, z - a, (uint32_t) h_cnt[a], S.ff, S.d, xq, xqd, ga,
                       S.ff, nullptr));
    CHECK(q8_group_tok(S.gate_up, wptr + nk + a, cnt + a, xrow + a, gidx, z - a, (uint32_t) h_cnt[a], S.ff, S.d, xq,
                       xqd, up, S.ff, nullptr));
  }
  CHECK(ink2_swiglu_rows(ga, up, d_sg, d_su, S.ff, 4.0f, 25.0f, nk, h, nullptr));
  CHECK(q8_round(h, nk, S.ff, S.ff, hq, hqd, nullptr));
  for (uint32_t a = 0, z; a < nk; a = z) {
    for (z = a + 1; z < nk && h_cnt[z] == h_cnt[a];) z++;
    if (h_cnt[a] <= 0) continue;
    CHECK(q8_group_tok(S.down_type, wptr + 2 * nk + a, cnt + a, xrow + a, nullptr, z - a, (uint32_t) h_cnt[a], S.d,
                       S.ff, hq, hqd, y, S.d, nullptr));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess && down(fault, 1)[0] == 0);
  const std::vector<int32_t> rows = down(sidx, nk);
  const std::vector<float> all = down(y, (size_t) nk * S.d);
  std::vector<float> out((size_t) nk * S.d);
  for (uint32_t m = 0; m < nk; m++)
    std::memcpy(out.data() + (size_t) m * S.d, all.data() + (size_t) rows[m] * S.d, S.d * 4);
  for (void* p : {(void*) d_idx, (void*) gidx, (void*) sidx, (void*) cnt, (void*) xrow, (void*) fault, (void*) d_w,
                  (void*) wsel, (void*) ga, (void*) up, (void*) h, (void*) y, (void*) xqd, (void*) hqd, (void*) xq,
                  (void*) hq, (void*) wptr})
    CHECK(hipFree(p) == hipSuccess);
  return out;
}

// Fill weight buffer with valid non-NaN quant blocks so Ink2 softcap activations are finite and informative
static void fill_valid_weights(std::vector<uint8_t>& buf, uint32_t type, std::mt19937& rng) {
  const QTypeInfo* qi = qtype_info(type);
  CHECK(qi);
  for (auto& b : buf) b = (uint8_t) (rng() >> 24);
  const size_t nblk = buf.size() / qi->bytes;
  for (size_t i = 0; i < nblk; i++) {
    uint8_t* p = buf.data() + i * qi->bytes;
    if (type == QTYPE_NVFP4) {
      for (int s = 0; s < 4; s++) p[s] = (uint8_t) (0x20 + rng() % 0x20);
    } else {
      const uint16_t d = (uint16_t) (0x1C00 | (rng() & 0x3FF));
      std::memcpy(p, &d, 2);
    }
  }
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || !devs) return std::printf("[test_q8_experts_gpu] skipped: no GPU\n"), 77;
  const Shape shapes[] = {{"Hy4 (Q3_K / Q4_K)", 1536, 1536, QTYPE_Q3_K, QTYPE_Q4_K, true},
                          {"Hy4 INT4 (Q4_128 / Q4_128)", 1536, 1536, QTYPE_Q4_128, QTYPE_Q4_128, true},
                          {"Hy4 Evo (IQ4_XS / IQ4_XS)", 1536, 1024, QTYPE_IQ4_XS, QTYPE_IQ4_XS, true},
                          {"Qwen (IQ3_XXS / IQ4_NL)", 2560, 640, QTYPE_IQ3_XXS, QTYPE_IQ4_NL, true},
                          {"Qwen4 GSQ-RCO (IQ3_S / IQ3_S)", 2048, 512, QTYPE_IQ3_S, QTYPE_IQ3_S, true},
                          {"MC5 (Q8_0 / Q8_0)", 2048, 768, QTYPE_Q8_0, QTYPE_Q8_0, true},
                          {"MC5 Q4_K_M (Q4_K / Q4_K)", 2048, 512, QTYPE_Q4_K, QTYPE_Q4_K, true},
                          {"DS4 (IQ1_M / IQ1_M)", 5120, 512, QTYPE_IQ1_M, QTYPE_IQ1_M, true},
                          {"DS4 (IQ2_XXS / IQ2_XS)", 5120, 512, QTYPE_IQ2_XXS, QTYPE_IQ2_XS, true},
                          {"DS4 (IQ2_XS / Q2_K)", 5120, 512, QTYPE_IQ2_XS, QTYPE_Q2_K, true},
                          {"DSpark (MXFP4 / MXFP4)", 5120, 512, QTYPE_MXFP4, QTYPE_MXFP4, true}};
  const uint32_t ns[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 16, 24, 32};
  std::mt19937 rng(20261126);
  uint32_t steps = 0;
  for (const Shape& S : shapes) {
    CHECK(q8_takes(S.gate_up) && q8_takes(S.down_type));
    // fused at L=16 / L=32 for both Q8_ACT_LANE and Q8_ACT_INK2 across all fused quant types
    CHECK(q8_experts_round_fused(S.gate_up, S.gate_up, S.d, S.ff, Q8_ACT_LANE) == S.l16);
    CHECK(q8_experts_round_fused(S.gate_up, S.gate_up, S.d, S.ff, Q8_ACT_INK2) == S.l16);
    const QTypeInfo *gu = qtype_info(S.gate_up), *dn = qtype_info(S.down_type);
    const uint64_t gb = (uint64_t) S.d / gu->values * gu->bytes * S.ff, db = (uint64_t) S.ff / dn->values * dn->bytes * S.d;
    std::vector<uint8_t> hw(2 * gb + db);
    uint8_t* wts = dev<uint8_t>((2 * gb + db) * kExperts);
    for (uint32_t e = 0; e < kExperts; e++) {
      for (auto& b : hw) b = (uint8_t) (rng() >> 24);
      CHECK(hipMemcpy(wts + e * hw.size(), hw.data(), hw.size(), hipMemcpyHostToDevice) == hipSuccess);
    }
    std::vector<const void*> th(3 * kExperts);
    for (uint32_t e = 0; e < kExperts; e++) {
      const uint8_t* base = wts + e * hw.size();
      th[e] = base, th[kExperts + e] = base + gb, th[2 * kExperts + e] = base + 2 * gb;
    }
    const void** tab = dev<const void*>(th.size());
    CHECK(hipMemcpy(tab, th.data(), th.size() * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
    std::vector<float> hx((size_t) kMaxN * S.d);
    for (auto& v : hx) v = std::ldexp((float) ((int32_t) (rng() % 4001) - 2000), -10);
    float* x = dev<float>(hx.size());
    CHECK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    for (uint32_t n : ns)
      for (int rep = 0; rep < (n <= Q8_MAX_TOKENS ? 4 : 3); rep++, steps++) {
        // each token's kK distinct picks, most from the hot few (counts up to n), plus exact max_entries boundary cases
        std::vector<int32_t> idx(n * kK), pool(kExperts);
        std::vector<float> w(n * kK);
        for (uint32_t t = 0; t < n; t++) {
          std::iota(pool.begin(), pool.end(), 0);
          std::shuffle(pool.begin(), pool.begin() + kHot, rng);
          std::shuffle(pool.begin() + kHot, pool.end(), rng);
          const uint32_t hot = rep == 2 ? kK : kK / 2 + rng() % (kK / 2);  // (rep 2: every pick hot)
          for (uint32_t j = 0; j < kK; j++) idx[t * kK + j] = j < hot ? pool[j] : pool[kHot + j];
          if (rep == 3)  // every token the same kK experts: each a count of n, as many as a range's bound holds
            for (uint32_t j = 0; j < kK; j++) idx[t * kK + j] = (int32_t) (j * 7 % kExperts);
          if (n == 24 && rep == 1) {
            // exact route_tok_max_entries saturation: 8 experts x 17 picks (16 entries) + 56 experts x 1 pick = 72
            for (uint32_t j = 0; j < kK; j++)
              idx[t * kK + j] = t < 17 ? (int32_t) j : (int32_t) (8 + (t - 17) * kK + j);
          }
          if (n == 32 && rep == 1) {
            // 64 experts x 4 picks = 64 entries of count 4: exceeds max_entries/3 (25), proving n/lo uses nk (256/3=85)
            for (uint32_t j = 0; j < kK; j++) idx[t * kK + j] = (int32_t) ((t % 8) * kK + j);
          }
          for (uint32_t j = 0; j < kK; j++) w[t * kK + j] = std::ldexp((float) (rng() % 1024 + 1), -10);
        }
        const uint32_t cap = route_tok_max_entries(n * kK, kExperts, q8_decode_chunk(n));
        const std::vector<float> exact = run(S, tab, idx, w, x, n, false, 0);
        const std::vector<float> by = run(S, tab, idx, w, x, n, true, 0);
        const std::vector<float> capped = run(S, tab, idx, w, x, n, true, cap);
        CHECK(std::memcmp(exact.data(), by.data(), exact.size() * 4) == 0);
        CHECK(std::memcmp(exact.data(), capped.data(), exact.size() * 4) == 0);
        if (q8_experts_round_fused(S.gate_up, S.gate_up, S.d, S.ff, Q8_ACT_LANE) ||
            (LANE_Q8_LANES(S.d) == 32 && q8_decode_chunk(n) <= 2)) {
          const std::vector<float> fused = run(S, tab, idx, w, x, n, true, cap, true);
          CHECK(std::memcmp(exact.data(), fused.data(), exact.size() * 4) == 0);
          // the host's counts (h_cnt runs), the activations rounded in gate / up's kernel and through h
          const std::vector<float> runs_fused = run(S, tab, idx, w, x, n, false, 0, true, true);
          const std::vector<float> runs_h = run(S, tab, idx, w, x, n, false, 0, false, true);
          CHECK(std::memcmp(exact.data(), runs_fused.data(), exact.size() * 4) == 0);
          CHECK(std::memcmp(exact.data(), runs_h.data(), exact.size() * 4) == 0);
          if (rep == 0) {
            const std::vector<float> split_fused = run(S, tab, idx, w, x, n, false, 0, true, true, Q8_ACT_LANE, nullptr, nullptr, true);
            const std::vector<float> split_h = run(S, tab, idx, w, x, n, false, 0, false, true, Q8_ACT_LANE, nullptr, nullptr, true);
            CHECK(std::memcmp(exact.data(), split_fused.data(), exact.size() * 4) == 0);
            CHECK(std::memcmp(exact.data(), split_h.data(), exact.size() * 4) == 0);
          }
        }
        if (n <= Q8_MAX_TOKENS || rep == 1)
          for (uint32_t t = 0; t < n; t++) {  // each token alone: no expert shared, the same row
            const std::vector<int32_t> it(idx.begin() + t * kK, idx.begin() + (t + 1) * kK);
            const std::vector<float> iw(w.begin() + t * kK, w.begin() + (t + 1) * kK);
            const std::vector<float> one = run(S, tab, it, iw, x + (size_t) t * S.d, 1, true, 0);
            CHECK(std::memcmp(one.data(), capped.data() + (size_t) t * kK * S.d, one.size() * 4) == 0);
          }
      }
    std::printf("  %s: 1 .. %u tokens (chunk %u, max_entries cap), picks crowded on %u of %u experts - by_count's rows "
                "exact's and each token's alone, bit for bit\n", S.name, kMaxN, Q8_MAX_TOKENS, kHot, kExperts);
    CHECK(hipFree(tab) == hipSuccess && hipFree(wts) == hipSuccess && hipFree(x) == hipSuccess);
  }
  // Q8_ACT_INK2 execution across Ink2 Mini (L=16: NVFP4, Q2_0, Q8_0) and Ink2 Small (L=32: IQ1_S, Q8_0)
  const Shape ink2_shapes[] = {{"Ink2 Mini (NVFP4 / NVFP4)", 2304, 1152, QTYPE_NVFP4, QTYPE_NVFP4, true},
                               {"Ink2 Mini (Q2_0 / Q2_0)", 2304, 1152, QTYPE_Q2_0, QTYPE_Q2_0, true},
                               {"Ink2 Mini (Q8_0 / Q8_0)", 2304, 1152, QTYPE_Q8_0, QTYPE_Q8_0, true},
                               {"Ink2 Small (IQ1_S / IQ1_S)", 4608, 2304, QTYPE_IQ1_S, QTYPE_IQ1_S, true},
                               {"Ink2 Small (Q8_0 / Q8_0)", 4608, 2304, QTYPE_Q8_0, QTYPE_Q8_0, true}};
  const uint32_t ink2_ns[] = {1, 2, 4, 8, 16, 24};
  for (const Shape& S : ink2_shapes) {
    CHECK(q8_takes(S.gate_up) && q8_takes(S.down_type));
    CHECK(q8_experts_round_fused(S.gate_up, S.gate_up, S.d, S.ff, Q8_ACT_INK2) == S.l16);
    const QTypeInfo *gu = qtype_info(S.gate_up), *dn = qtype_info(S.down_type);
    const uint64_t gb = (uint64_t) S.d / gu->values * gu->bytes * S.ff, db = (uint64_t) S.ff / dn->values * dn->bytes * S.d;
    std::vector<uint8_t> hw_g(gb), hw_u(gb), hw_d(db);
    uint8_t* wts = dev<uint8_t>((2 * gb + db) * kExperts);
    for (uint32_t e = 0; e < kExperts; e++) {
      fill_valid_weights(hw_g, S.gate_up, rng);
      fill_valid_weights(hw_u, S.gate_up, rng);
      fill_valid_weights(hw_d, S.down_type, rng);
      uint8_t* base = wts + e * (2 * gb + db);
      CHECK(hipMemcpy(base, hw_g.data(), gb, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemcpy(base + gb, hw_u.data(), gb, hipMemcpyHostToDevice) == hipSuccess);
      CHECK(hipMemcpy(base + 2 * gb, hw_d.data(), db, hipMemcpyHostToDevice) == hipSuccess);
    }
    std::vector<const void*> th(3 * kExperts);
    for (uint32_t e = 0; e < kExperts; e++) {
      const uint8_t* base = wts + e * (2 * gb + db);
      th[e] = base, th[kExperts + e] = base + gb, th[2 * kExperts + e] = base + 2 * gb;
    }
    const void** tab = dev<const void*>(th.size());
    CHECK(hipMemcpy(tab, th.data(), th.size() * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
    std::vector<float> hx((size_t) kMaxN * S.d), hsg((size_t) kMaxN * kK), hsu((size_t) kMaxN * kK);
    for (auto& v : hx) v = std::ldexp((float) ((int32_t) (rng() % 4001) - 2000), -10);
    for (auto& v : hsg) v = 0.75f + std::ldexp((float) (rng() % 512), -10);
    for (auto& v : hsu) v = 0.75f + std::ldexp((float) (rng() % 512), -10);
    float *x = dev<float>(hx.size()), *d_sg = dev<float>(hsg.size()), *d_su = dev<float>(hsu.size());
    CHECK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_sg, hsg.data(), hsg.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(d_su, hsu.data(), hsu.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
    for (uint32_t n : ink2_ns) {
      std::vector<int32_t> idx(n * kK), pool(kExperts);
      std::vector<float> w(n * kK, 1.0f);
      for (uint32_t t = 0; t < n; t++) {
        std::iota(pool.begin(), pool.end(), 0);
        std::shuffle(pool.begin(), pool.begin() + kHot, rng);
        for (uint32_t j = 0; j < kK; j++) idx[t * kK + j] = pool[j];
      }
      const uint32_t cap = route_tok_max_entries(n * kK, kExperts, q8_decode_chunk(n));
      const std::vector<float> ref = run_ink2_ref(S, tab, idx, w, x, n, d_sg, d_su);
      const std::vector<float> exact = run(S, tab, idx, w, x, n, false, 0, false, false, Q8_ACT_INK2, d_sg, d_su);
      const std::vector<float> capped = run(S, tab, idx, w, x, n, true, cap, false, false, Q8_ACT_INK2, d_sg, d_su);
      CHECK(std::memcmp(ref.data(), exact.data(), ref.size() * 4) == 0);
      CHECK(std::memcmp(ref.data(), capped.data(), ref.size() * 4) == 0);
      if (q8_experts_round_fused(S.gate_up, S.gate_up, S.d, S.ff, Q8_ACT_INK2) ||
          (LANE_Q8_LANES(S.d) == 32 && q8_decode_chunk(n) <= 2)) {
        const std::vector<float> fused = run(S, tab, idx, w, x, n, true, cap, true, false, Q8_ACT_INK2, d_sg, d_su);
        const std::vector<float> runs_fused = run(S, tab, idx, w, x, n, false, 0, true, true, Q8_ACT_INK2, d_sg, d_su);
        CHECK(std::memcmp(ref.data(), fused.data(), ref.size() * 4) == 0);
        CHECK(std::memcmp(ref.data(), runs_fused.data(), ref.size() * 4) == 0);
      }
      steps++;
    }
    std::printf("  %s (Q8_ACT_INK2): 1 .. 24 tokens bit-exact vs unfused reference\n", S.name);
    CHECK(hipFree(tab) == hipSuccess && hipFree(wts) == hipSuccess && hipFree(x) == hipSuccess &&
          hipFree(d_sg) == hipSuccess && hipFree(d_su) == hipSuccess);
  }
  std::printf("[test_q8_experts_gpu] %u steps ok\n", steps);
  return 0;
}
