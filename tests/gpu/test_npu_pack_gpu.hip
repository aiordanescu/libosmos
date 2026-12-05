// the NPU's GPU side (kernels/npu_pack.hip) against host references written from npu_pack.h's contract: the A stream's
// bytes for random rows and the cases its rounding turns on (zeros, -0, subnormals, a mantissa that rounds to 128 -
// the exponent raised, -128, a block 32 binades wide, pad rows), parts of DeepSeek's kinds (gate + up's K 5120, the
// down's 2304) from f32, and Qwen's down's (K 640 in K halves) from f16 rows; and Qwen's part selection (its tables'
// whole 128-token entries, in order, their counts zeroed, each's weights, offsets, rows and slots). needs a GPU;
// skipped (77) without one.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "mm.h"  // kernels/: mm::x16_at, the experts' f16 layout

extern "C" {
#include "osmos/gpu/npu_pack.h"
#include "osmos/npu/npu.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

static uint32_t seed = 1017;
static uint32_t next() { return seed = seed * 1664525u + 1013904223u; }
static float uniform() { return (float) ((next() >> 8) & 0xFFFF) / 32768.0f - 1.0f; }

template <typename T>
static T* dev_of(const std::vector<T>& h) {
  T* d;
  CHECK(hipMalloc(&d, h.size() * sizeof(T) + 4) == hipSuccess &&
        hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}
template <typename T>
static std::vector<T> host_of(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }

// a block of 8 as the contract says: its largest biased exponent e, each value v * 2^(133 - e) rounded to nearest
// (ties to even); a rounding past 127 raises e by one and rounds again; clamped to [-128, 127]
static void block_ref(const float* v, uint8_t out[9]) {
  uint32_t e = 0;
  for (int j = 0; j < 8; j++) e = std::max(e, (bits(v[j]) >> 23) & 0xFF);
  long q[8];
  for (int round = 0; round < 2; round++) {
    bool carry = false;
    for (int j = 0; j < 8; j++) q[j] = std::lrint(std::ldexp((double) v[j], 133 - (int) e)), carry |= q[j] > 127;
    if (!carry) break;
    e++;
  }
  out[0] = (uint8_t) e;
  for (int j = 0; j < 8; j++) out[1 + j] = (uint8_t) (int8_t) std::min(127L, std::max(-128L, q[j]));
}

// part p's A stream, as npu_pack.h lays it: [K-step][64-row half][K half] pieces of 64 x 128, each 8 x 8 sub-tiles in
// raster order, a sub-tile's 8 rows of one block
static std::vector<uint8_t> pack_ref(const std::vector<float>& x, uint32_t K, const std::vector<int32_t>& tok, uint32_t parts,
                                     bool halves = false) {
  std::vector<uint8_t> a(parts * npu_a_bytes(K));
  const uint64_t piece = 64 * 128 * 9 / 8;
  for (uint32_t p = 0; p < parts; p++)
    for (uint32_t m = 0; m < NPU_TOKENS; m++)
      for (uint32_t kb = 0; kb < K / 8; kb++) {
        float v[8];
        const int32_t row = tok[p * NPU_TOKENS + m];
        for (int j = 0; j < 8; j++) v[j] = row < 0 ? 0.0f : x[(uint64_t) row * K + kb * 8 + j];
        const uint32_t s = kb / 32, kq = kb % 32 / 16, sx = kb % 16, h = m / 64, sy = m % 64 / 8, i = m % 8;
        const uint32_t pc = halves ? (kb / 16) * 2 + h : (s * 2 + h) * 2 + kq;
        block_ref(v, &a[p * npu_a_bytes(K) + pc * piece + ((sy * 16 + sx) * 8 + i) * 9]);
      }
  return a;
}

static void pack_case(uint32_t K, uint32_t rows, uint32_t parts) {
  std::vector<float> x((size_t) rows * K);
  for (auto& v : x) v = uniform() * std::ldexp(1.0f, (int) (next() % 40) - 20);
  // the cases the rounding turns on, in the first rows' first blocks
  const float cases[][8] = {
      {0, 0, 0, 0, 0, 0, 0, 0},                                 // a zero block
      {-0.0f, 0, 0, 0, 0, 0, 0, 1.0f},                          // -0
      {1e-40f, -2e-41f, 3e-39f, 0, 0, 0, 0, 0},                 // subnormals alone
      {1.9921875f, 1.0f, 0.5f, -1.0f, 0, 0, 0, 0},              // 1.9921875 * 2^6 = 127.5: ties to even, 128 - carry
      {1.9999f, 1.0f, 0, 0, 0, 0, 0, 0},                        // 1.9999 * 2^6 rounds to 128: carry
      {-1.0f, -0.5f, 0.25f, 0, 0, 0, 0, 0},                     // -128 (fits: no carry)
      {std::ldexp(1.0f, 20), std::ldexp(1.0f, -12), 1, 0, 0, 0, 0, 0},  // 32 binades wide: the small one to 0
      {2.5f / 64, 3.5f / 64, -2.5f / 64, -3.5f / 64, 1.0f, 0, 0, 0},    // ties to even at the block's scale
  };
  for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) std::memcpy(&x[c * 8], cases[c], sizeof cases[c]);
  std::vector<int32_t> tok(parts * NPU_TOKENS);
  for (uint32_t t = 0; t < tok.size(); t++) tok[t] = t % 7 == 6 ? -1 : (int32_t) (next() % rows);  // pad rows among them
  tok[0] = 0;
  float* dx = dev_of(x);
  int32_t* dt = dev_of(tok);
  uint8_t* da;
  CHECK(hipMalloc(&da, parts * npu_a_bytes(K)) == hipSuccess);
  CHECK(npu_pack_a(dx, K, dt, parts, da, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const std::vector<uint8_t> got = host_of(da, parts * npu_a_bytes(K)), want = pack_ref(x, K, tok, parts);
  size_t diff = 0;
  for (size_t i = 0; i < got.size(); i++) diff += got[i] != want[i];
  std::printf("pack K %u, %u parts: %zu of %zu bytes differ\n", K, parts, diff, got.size());
  CHECK(diff == 0);
  (void) hipFree(dx), (void) hipFree(dt), (void) hipFree(da);
}

// Qwen's down's input: the swiglu's x16 slots - mm's tiled f16 activations (mm::x16_at: 16 x 16 fragments, as WMMA
// reads them), not rows - packed in K halves, against the same reference, its values the f16's
static void pack16_case(uint32_t K, uint32_t rows, uint32_t parts) {
  std::vector<_Float16> x16((size_t) rows * K);
  std::vector<float> x((size_t) rows * K);
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t c = 0; c < K; c++) {
      const _Float16 v = (_Float16) (uniform() * 4);
      x16[mm::x16_at(r, c, K)] = v, x[(size_t) r * K + c] = (float) v;
    }
  std::vector<int32_t> slot(parts * NPU_TOKENS);
  for (uint32_t t = 0; t < slot.size(); t++) slot[t] = (int32_t) (next() % rows);
  _Float16* dx = dev_of(x16);
  int32_t* ds = dev_of(slot);
  uint8_t* da;
  CHECK(hipMalloc(&da, parts * npu_a_bytes(K)) == hipSuccess);
  CHECK(npu_pack_a_x16(dx, K, ds, parts, true, da, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const std::vector<uint8_t> got = host_of(da, parts * npu_a_bytes(K)), want = pack_ref(x, K, slot, parts, true);
  size_t diff = 0;
  for (size_t i = 0; i < got.size(); i++) diff += got[i] != want[i];
  std::printf("pack f16 K %u in halves, %u parts: %zu of %zu bytes differ\n", K, parts, diff, got.size());
  CHECK(diff == 0);
  (void) hipFree(dx), (void) hipFree(ds), (void) hipFree(da);
}

// Qwen's selection over a table of entries whose 128-token run is [first, first + count)
static void select_case(uint32_t want) {
  const uint32_t entries = 40, first = 25, count = 12, D = 64, ff = 32;
  std::vector<int32_t> cnt(entries, 16);
  const int32_t run[12] = {128, 90, 128, 128, 0, 128, 128, 64, 128, 1, 128, 128};  // whole: 25, 27, 28, 30, ..
  for (uint32_t i = 0; i < count; i++) cnt[first + i] = run[i];
  cnt[3] = 128;                                                                    // whole, but not in the run
  std::vector<uintptr_t> ptr(3 * entries);
  std::vector<uint32_t> xg(entries), yg(entries), xd(entries), yd(entries);
  for (uint32_t e = 0; e < entries; e++) {
    for (uint32_t k = 0; k < 3; k++) ptr[k * entries + e] = 0x1000 * (k + 1) + e;
    xg[e] = e * 128 * D, yg[e] = e * 128 * ff + 7, xd[e] = e * 128 * ff, yd[e] = e * 128 * D + 3;
  }
  std::vector<int32_t> gidx(entries * 128);
  for (size_t i = 0; i < gidx.size(); i++) gidx[i] = (int32_t) (i * 7 % 1000);
  int32_t *dc = dev_of(cnt), *dg = dev_of(gidx), *dt, *ds;
  uintptr_t* dp = dev_of(ptr);
  uint32_t *dxg = dev_of(xg), *dyg = dev_of(yg), *dxd = dev_of(xd), *dyd = dev_of(yd), *dn;
  NpuPart* dsel;
  CHECK(hipMalloc(&dt, want * 128 * 4) == hipSuccess && hipMalloc(&ds, want * 128 * 4) == hipSuccess &&
        hipMalloc(&dsel, NPU_SELECT_MAX * sizeof(NpuPart)) == hipSuccess && hipMalloc(&dn, 4) == hipSuccess);
  CHECK(npu_select_q4x(dc, first, count, want, (const void* const*) dp, entries, dxg, dyg, dxd, dyd, dg, D, ff, dsel, dn,
                       dt, ds, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const std::vector<int32_t> c2 = host_of(dc, entries), t2 = host_of(dt, want * 128), s2 = host_of(ds, want * 128);
  const std::vector<NpuPart> sel = host_of(dsel, want);
  const std::vector<uint32_t> n = host_of(dn, 1);
  const uint32_t whole[8] = {25, 27, 28, 30, 31, 33, 35, 36}, got = want < 8 ? want : 8;
  const uint32_t* taken = whole;
  CHECK(n[0] == got);
  for (uint32_t p = 0; p < got; p++) {
    const uint32_t e = taken[p];
    CHECK(c2[e] == 0 && (uintptr_t) sel[p].gate == 0x1000 + e && (uintptr_t) sel[p].up == 0x2000 + e &&
          (uintptr_t) sel[p].down == 0x3000 + e && sel[p].yg == yg[e] && sel[p].yd == yd[e]);
    for (uint32_t t = 0; t < 128; t++)
      CHECK(t2[p * 128 + t] == gidx[e * 128 + t] && s2[p * 128 + t] == (int32_t) (e * 128 + t));
  }
  for (uint32_t i = got * 128; i < want * 128; i++)  // the parts past those taken: zero rows
    CHECK(t2[i] == -1 && s2[i] == -1);
  for (uint32_t e = 0; e < entries; e++)  // every other entry's count as it was
    CHECK((e >= first && e < first + count && cnt[e] == 128 && e <= whole[got - 1]) ? c2[e] == 0 : c2[e] == cnt[e]);
  std::printf("select: the run's first %u whole entries (in order, %u wanted), their counts zeroed alone, the rest "
              "zero rows\n", got, want);
  (void) hipFree(dc), (void) hipFree(dg), (void) hipFree(dt), (void) hipFree(ds), (void) hipFree(dp), (void) hipFree(dsel);
  (void) hipFree(dxg), (void) hipFree(dyg), (void) hipFree(dxd), (void) hipFree(dyd), (void) hipFree(dn);
}

static void owns_case() {
  const uint32_t Es[] = {128, 512};
  const float shares[] = {0.0f, 0.05f, 0.10f, 0.15f, 0.25f, 0.50f, 0.75f, 1.0f};
  for (uint32_t E : Es) {
    for (float sh : shares) {
      const uint32_t k = npu_expert_count(E, sh);
      uint32_t got = 0;
      int32_t prev = -1;
      uint32_t max_gap = 0;
      for (uint32_t e = 0; e < E; e++) {
        if (npu_owns_expert(e, E, sh)) {
          got++;
          if (prev >= 0 && e - (uint32_t) prev > max_gap) max_gap = e - (uint32_t) prev;
          prev = (int32_t) e;
        }
      }
      CHECK(got == k);
      CHECK(!npu_owns_expert(E, E, sh) && !npu_owns_expert(E + 10, E, sh));
      if (k >= 2) CHECK(max_gap <= (E + k - 1) / k);
    }
  }
  std::printf("owns: static Bresenham expert assignment exact across E=128,512\n");
}

static void copy_tail_case(uint32_t cols, bool dual) {
  const uint32_t rows_list[] = {1, 7, 63, 127};
  const uint32_t n_cp = 4, dst_rows = 400;
  const uint32_t dst_off[4] = {3, 40, 120, 260};
  const float sentinel = -777.5f;
  std::vector<float> s0((size_t) n_cp * NPU_TOKENS * cols), s1(s0.size());
  for (size_t i = 0; i < s0.size(); i++) s0[i] = uniform() * 5.0f, s1[i] = uniform() * 5.0f;
  std::vector<float> d0((size_t) dst_rows * cols, sentinel), d1((size_t) dst_rows * cols, sentinel);
  float *ds0 = dev_of(s0), *ds1 = dev_of(s1), *dd0 = dev_of(d0), *dd1 = dev_of(d1);
  std::vector<NpuTailCopy> cp(n_cp);
  for (uint32_t i = 0; i < n_cp; i++) {
    cp[i] = NpuTailCopy{ds0 + (size_t) i * NPU_TOKENS * cols,
                        dual ? ds1 + (size_t) i * NPU_TOKENS * cols : nullptr,
                        dd0 + (size_t) dst_off[i] * cols,
                        dual ? dd1 + (size_t) dst_off[i] * cols : nullptr,
                        rows_list[i]};
  }
  NpuTailCopy* dcp = dev_of(cp);
  CHECK(npu_copy_tail(dcp, n_cp, cols, nullptr) && hipDeviceSynchronize() == hipSuccess);
  std::vector<float> g0 = host_of(dd0, d0.size()), g1 = host_of(dd1, d1.size());
  std::vector<float> want0 = d0, want1 = d1;
  for (uint32_t i = 0; i < n_cp; i++) {
    std::memcpy(&want0[(size_t) dst_off[i] * cols], &s0[(size_t) i * NPU_TOKENS * cols], (size_t) rows_list[i] * cols * 4);
    if (dual)
      std::memcpy(&want1[(size_t) dst_off[i] * cols], &s1[(size_t) i * NPU_TOKENS * cols], (size_t) rows_list[i] * cols * 4);
  }
  for (size_t i = 0; i < g0.size(); i++) CHECK(bits(g0[i]) == bits(want0[i]) && bits(g1[i]) == bits(want1[i]));
  std::printf("copy_tail cols=%u dual=%d: exact rows copied, sentinels untouched\n", cols, (int) dual);
  (void) hipFree(ds0), (void) hipFree(ds1), (void) hipFree(dd0), (void) hipFree(dd1), (void) hipFree(dcp);
}

static void select_static_case() {
  // Simulate Q4x expert tables across all 4 runs (counts 1..128), with empty experts and multi-part experts
  const uint32_t n_exp = 64, D = 64, ff = 32, pad_parts = 32;
  const float share = 0.25f;
  const uint32_t k = npu_expert_count(n_exp, share);
  std::vector<uint32_t> e_cnt(n_exp, 0);
  for (uint32_t e = 0; e < n_exp; e++) {
    if (e % 7 == 0) e_cnt[e] = 0;         // empty expert (off[e] == off[e+1])
    else if (e % 5 == 0) e_cnt[e] = 275;  // 2 full 128 + 1 partial 19
    else if (e % 3 == 0) e_cnt[e] = 128;  // 1 exact full 128
    else e_cnt[e] = 1 + (e * 17) % 127;   // 1 partial < 128
  }
  std::vector<int32_t> off(3 * n_exp, 0);
  uint32_t total_rows = 0, total_slots = 0;
  for (uint32_t e = 0; e < n_exp; e++) {
    off[e] = (int32_t) total_rows;
    off[n_exp + e] = (int32_t) total_slots;
    off[2 * n_exp + e] = (int32_t) e_cnt[e];
    total_rows += e_cnt[e];
    total_slots += (e_cnt[e] + 15) / 16 * 16;
  }
  struct EntryInfo { uint32_t exp, c, row0, slot0; };
  std::vector<EntryInfo> all;
  for (uint32_t e = 0; e < n_exp; e++) {
    for (uint32_t o = 0; o < e_cnt[e]; o += NPU_TOKENS) {
      const uint32_t c = std::min(NPU_TOKENS, e_cnt[e] - o);
      all.push_back({e, c, (uint32_t) off[e] + o, (uint32_t) off[n_exp + e] + o});
    }
  }
  // Add a few empty entries (cnt == 0), as q4x_expert_tiles leaves unused run slots zeroed
  const uint32_t entries = (uint32_t) all.size() + 10;
  std::vector<int32_t> cnt(entries, 0);
  std::vector<uintptr_t> ptr(3 * entries, 0);
  std::vector<uint32_t> xg(entries, 0), yg(entries, 0), xd(entries, 0), yd(entries, 0);
  for (size_t en = 0; en < all.size(); en++) {
    cnt[en] = (int32_t) all[en].c;
    xg[en] = all[en].slot0 * D;
    yg[en] = all[en].row0 * ff;
    xd[en] = all[en].slot0 * ff;
    yd[en] = all[en].row0 * D;
    for (uint32_t t = 0; t < 3; t++) ptr[t * entries + en] = 0x10000 * (t + 1) + all[en].exp;
  }
  std::vector<int32_t> gidx(total_slots, -1);
  for (uint32_t s = 0; s < total_slots; s++) gidx[s] = (int32_t) ((s * 13 + 5) % 4096);
  int32_t *dc = dev_of(cnt), *doff = dev_of(off), *dg = dev_of(gidx), *dt, *ds;
  uintptr_t* dp = dev_of(ptr);
  uint32_t *dxg = dev_of(xg), *dyg = dev_of(yg), *dxd = dev_of(xd), *dyd = dev_of(yd), *dn;
  NpuPart* dsel;
  CHECK(hipMalloc(&dt, NPU_SELECT_MAX * 128 * 4) == hipSuccess && hipMalloc(&ds, NPU_SELECT_MAX * 128 * 4) == hipSuccess &&
        hipMalloc(&dsel, NPU_SELECT_MAX * sizeof(NpuPart)) == hipSuccess && hipMalloc(&dn, 4) == hipSuccess);
  CHECK(npu_select_q4x_static(dc, entries, doff, n_exp, k, pad_parts, NPU_SELECT_MAX, (const void* const*) dp, dxg, dyg,
                              dxd, dyd, dg, D, ff, dsel, dn, dt, ds, nullptr) &&
        hipDeviceSynchronize() == hipSuccess);
  const std::vector<uint32_t> n = host_of(dn, 1);
  const uint32_t fill_to = std::max(n[0], pad_parts);
  const std::vector<int32_t> c2 = host_of(dc, entries), t2 = host_of(dt, fill_to * 128), s2 = host_of(ds, fill_to * 128);
  const std::vector<NpuPart> sel = host_of(dsel, n[0]);
  std::vector<uint32_t> want_en;
  for (size_t en = 0; en < all.size(); en++)
    if (npu_owns_expert(all[en].exp, n_exp, share)) want_en.push_back((uint32_t) en);
  CHECK(n[0] == want_en.size() && n[0] > 0);
  uint32_t partial_cnt = 0;
  for (uint32_t p = 0; p < n[0]; p++) {
    const uint32_t en = want_en[p];
    const auto& info = all[en];
    if (info.c < NPU_TOKENS) partial_cnt++;
    CHECK(c2[en] == 0);
    CHECK((uintptr_t) sel[p].gate == 0x10000 + info.exp && (uintptr_t) sel[p].up == 0x20000 + info.exp &&
          (uintptr_t) sel[p].down == 0x30000 + info.exp);
    CHECK(sel[p].yg == yg[en] && sel[p].yd == yd[en] && sel[p].valid == info.c);
    for (uint32_t t = 0; t < NPU_TOKENS; t++) {
      if (t < info.c)
        CHECK(t2[p * NPU_TOKENS + t] == gidx[info.slot0 + t] && s2[p * NPU_TOKENS + t] == (int32_t) (info.slot0 + t));
      else
        CHECK(t2[p * NPU_TOKENS + t] == -1 && s2[p * NPU_TOKENS + t] == -1);
    }
  }
  CHECK(partial_cnt > 0);
  for (uint32_t i = n[0] * NPU_TOKENS; i < fill_to * NPU_TOKENS; i++) CHECK(t2[i] == -1 && s2[i] == -1);
  for (size_t en = 0; en < all.size(); en++)
    if (!npu_owns_expert(all[en].exp, n_exp, share)) CHECK(c2[en] == cnt[en]);
  std::printf("select_static: %u parts (%u partial) selected across %u experts, non-NPU untouched, padding exact\n", n[0],
              partial_cnt, n_exp);
  (void) hipFree(dc), (void) hipFree(doff), (void) hipFree(dg), (void) hipFree(dt), (void) hipFree(ds);
  (void) hipFree(dp), (void) hipFree(dxg), (void) hipFree(dyg), (void) hipFree(dxd), (void) hipFree(dyd);
  (void) hipFree(dsel), (void) hipFree(dn);
}

static void pack_dense_case(uint32_t n, uint32_t K, uint32_t m_tile) {
  std::vector<float> x((size_t) n * K);
  for (auto& v : x) v = uniform() * std::ldexp(1.0f, (int) (next() % 20) - 10);
  const uint32_t m_pad = ((n + 255u) / 256u) * 256u;
  const uint64_t out_bytes = (uint64_t) m_pad * K * 9u / 8u;
  float* dx = dev_of(x);
  uint8_t* da = nullptr;
  CHECK(hipMalloc(&da, out_bytes) == hipSuccess);
  CHECK(npu_pack_a_dense(dx, n, K, m_tile, da, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const std::vector<uint8_t> got = host_of(da, out_bytes);
  std::vector<uint8_t> want(out_bytes, 0);
  const uint32_t nb = K / 8u, halves = 256u / m_tile;
  const uint64_t slice_bytes = (uint64_t) 256u * K * 9u / 8u;
  const uint64_t piece_bytes = (uint64_t) m_tile * 128u * 9u / 8u;
  for (uint32_t m = 0; m < m_pad; m++)
    for (uint32_t kb = 0; kb < nb; kb++) {
      float v[8];
      for (int j = 0; j < 8; j++) v[j] = m < n ? x[(size_t) m * K + kb * 8u + j] : 0.0f;
      const uint32_t slice = m / 256u, mr = m % 256u;
      const uint32_t ch = mr / m_tile, mc = mr % m_tile;
      const uint32_t z = mc / 8u, r = mc % 8u;
      const uint32_t step = kb / 16u, i = kb % 16u;
      const uint64_t piece = (uint64_t) step * halves + ch;
      block_ref(v, &want[slice * slice_bytes + piece * piece_bytes + ((z * 16u + i) * 8u + r) * 9u]);
    }
  size_t diff = 0;
  for (size_t i = 0; i < got.size(); i++) diff += got[i] != want[i];
  std::printf("pack_dense n=%u K=%u m_tile=%u: %zu of %zu bytes differ\n", n, K, m_tile, diff, got.size());
  CHECK(diff == 0);
  (void) hipFree(dx), (void) hipFree(da);
}

static void pack_inf_clamp_case() {
  // Inf / max-finite values whose carry would increment biased exponent past 255 must saturate at 255 (never wrap to 0).
  const uint32_t K = 256;
  std::vector<float> x(K, 0.0f);
  x[0] = INFINITY;
  x[8] = 3.402823466e+38f;  // FLT_MAX (biased exp 254, mantissa 1.9999999 -> carry to 255, must NOT wrap)
  std::vector<int32_t> tok(NPU_TOKENS, -1);
  tok[0] = 0;
  float* dx = dev_of(x);
  int32_t* dt = dev_of(tok);
  uint8_t* da = nullptr;
  CHECK(hipMalloc(&da, npu_a_bytes(K)) == hipSuccess);
  CHECK(npu_pack_a(dx, K, dt, 1, da, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const std::vector<uint8_t> got = host_of(da, npu_a_bytes(K));
  // kb=0 -> piece=0, sy=0, sx=0, i=0 -> offset 0; kb=1 -> sx=1, i=0 -> offset 8*9 = 72
  CHECK(got[0] == 255 && got[8 * 9] == 255);
  uint8_t* dd = nullptr;
  const uint64_t dbytes = (uint64_t) 256 * K * 9 / 8;
  CHECK(hipMalloc(&dd, dbytes) == hipSuccess);
  CHECK(npu_pack_a_dense(dx, 1, K, 16, dd, nullptr) && hipDeviceSynchronize() == hipSuccess);
  const std::vector<uint8_t> dgot = host_of(dd, dbytes);
  // m=0, kb=0 -> offset 0; m=0, kb=1 -> i=1, r=0 -> offset 8*9 = 72
  CHECK(dgot[0] == 255 && dgot[8 * 9] == 255);
  std::printf("pack_inf_clamp: Inf/FLT_MAX exponent saturates at 255 (no wrap to 0)\n");
  (void) hipFree(dx), (void) hipFree(dt), (void) hipFree(da), (void) hipFree(dd);
}

int main() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n == 0) return std::printf("no GPU: skipped\n"), 77;
  owns_case();
  pack_case(5120, 300, 3);  // gate + up's input
  pack_case(2304, 300, 2);  // the down's
  pack16_case(640, 304, 2);  // whole 16-row tiles, as the slots are  // Qwen's down's, in K halves
  pack_dense_case(300, 2048, 16);  // LFM3 dense Q8_0 (1 full 256 + 44 partial padded!)
  pack_dense_case(256, 2048, 32);  // exact 1 slice
  pack_inf_clamp_case();
  copy_tail_case(640, true);
  copy_tail_case(2560, false);
  copy_tail_case(13, true);
  select_case(3);
  select_case(10);  // more wanted than whole: 8 taken, 2 parts of zero rows
  select_static_case();
  CHECK(!npu_pack_a(nullptr, 5000, nullptr, 1, nullptr, nullptr));     // a K not whole K-steps
  CHECK(!npu_pack_a_x16(nullptr, 600, nullptr, 1, true, nullptr, nullptr));
  CHECK(!npu_select_q4x(nullptr, 0, 0, NPU_SELECT_MAX + 1, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1,
                        nullptr, nullptr, nullptr, nullptr, nullptr));  // more parts than the most
  CHECK(!npu_select_q4x_static(nullptr, 1, nullptr, 1, 1, 1, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1,
                               1, nullptr, nullptr, nullptr, nullptr, nullptr));
  std::printf("ok\n");
  return 0;
}
