// mm_group_swiglu on a prompt's experts (hip_q4x_moe.c's fused gate + up + SwiGLU) against the split path it replaces:
// mm_x16_rows (the slots' x gathered), mm_group_tile_runs_pair (gate, up: F32), q4x_swiglu_rows (silu(g) u into the
// slots' f16) - the same xe16 bits, every slot of every entry (both buffers filled with other garbage first: a slot
// the fused path leaves unwritten fails), and the same overflow flag. Each expert format a prompt's experts come in
// (Q8_0, the K-quants, IQ4_XS / IQ4_NL, the IQ codebooks: GSQ-RCO's IQ3_S / IQ3_XXS / IQ2_*, IQ1_S), random weights
// with finite block scales, Qwen4-35B-A3B's experts' shape (512 x 2048) and Qwen3.8-Flash-Next's (640 x 2560), the
// q4x tables' four tile runs (1-16 .. 65-128 tokens an entry; an expert past 128 split in parts). Then values past
// f16 (an activation, a product): the flag set by both, the same bits. Mutations, each caught: gate and up swapped, a
// slot's token moved, the clamp switched on (lim 1). OSMOS_TEST_TIME=1: a 2,048-token step's tables (8 picks of 256
// experts), the split path and the fused one timed. Needs a GPU; skipped (77) without one.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

constexpr uint32_t kRuns = 4;  // q4x's Q4X_TILE_RUNS: 16, 32, 64, 128 tokens an entry at most
constexpr uint32_t kPart = MM_TILE << (kRuns - 1);

template <class T>
static T* dev(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc(&p, n * sizeof(T) + 64) == hipSuccess);
  return p;
}
template <class T>
static void up(T* d, const std::vector<T>& h) {
  CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
}
template <class T>
static std::vector<T> down(const T* d, size_t n) {
  std::vector<T> h(n);
  CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return h;
}

static uint16_t f16_bits(float v) {
  const _Float16 h = (_Float16) v;
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

// a block's f16 scale fields set finite (lo .. hi, either sign; the K-quants' dmin too; IQ1_M's spread over the top
// nibbles of its four scale words), the rest random: the decodes' every path, values a model's
static void fill_blocks(uint32_t type, uint8_t* p, uint64_t blocks, uint32_t bytes, std::mt19937& rng, float lo,
                        float hi) {
  std::uniform_real_distribution<float> sd(lo, hi);
  for (uint64_t i = 0; i < (uint64_t) blocks * bytes; i++) p[i] = (uint8_t) rng();
  for (uint64_t b = 0; b < blocks; b++) {
    uint8_t* q = p + b * bytes;
    const uint16_t d = f16_bits((rng() & 1 ? -1.0f : 1.0f) * sd(rng));
    if (type == QTYPE_IQ1_M) {
      uint16_t sc[4];
      std::memcpy(sc, q + 48, 8);
      for (int j = 0; j < 4; j++) sc[j] = (uint16_t) ((sc[j] & 0x0FFF) | ((d >> (4 * j)) & 0xF) << 12);
      std::memcpy(q + 48, sc, 8);
    } else {
      std::memcpy(q, &d, 2);
      if (type == QTYPE_Q4_K || type == QTYPE_Q5_K) {
        const uint16_t m = f16_bits(sd(rng));
        std::memcpy(q + 2, &m, 2);
      }
    }
  }
}

// q4x_expert_tiles' tables from a step's picks (ids: n tokens x k experts): an expert's picks in parts of kPart, each
// an entry of the run its count takes, the runs' entries in turn (experts ascending in each); an expert's slots whole
// tiles (padded: gidx / hidx -1), its picks' places in order (hidx: a slot's place, the F32 rows' row)
struct Tables {
  std::vector<int32_t> cnt, gidx, hidx;
  std::vector<uint32_t> xg, yg;
  std::vector<const void*> pg, pu;
  uint32_t first[kRuns] = {}, count[kRuns] = {}, slots = 0, entries = 0, max_cnt = 0;
};
static uint32_t run_of(uint32_t c) { return c <= MM_TILE ? 0 : c <= 2 * MM_TILE ? 1 : c <= 4 * MM_TILE ? 2 : 3; }
static Tables tables(const std::vector<uint32_t>& ids, uint32_t k, uint32_t E, const uint8_t* wg, const uint8_t* wu,
                     uint64_t ebytes, uint32_t D, uint32_t ff) {
  Tables t;
  std::vector<std::vector<uint32_t>> tok(E);
  for (uint32_t i = 0; i < ids.size(); i++) tok[ids[i]].push_back(i / k);
  struct Ent {
    uint32_t e, c, slot, place;
  };
  std::vector<Ent> by_run[kRuns];
  uint32_t slot = 0, place = 0;
  for (uint32_t e = 0; e < E; e++) {
    const uint32_t c = (uint32_t) tok[e].size();
    for (uint32_t off = 0; off < c; off += kPart) {
      const uint32_t m = std::min(kPart, c - off);
      by_run[run_of(m)].push_back({e, m, slot + off, place + off});
    }
    const uint32_t c16 = (c + MM_TILE - 1) / MM_TILE * MM_TILE;
    for (uint32_t j = 0; j < c16; j++) {
      t.gidx.push_back(j < c ? (int32_t) tok[e][j] : -1);
      t.hidx.push_back(j < c ? (int32_t) (place + j) : -1);
    }
    slot += c16, place += c;
  }
  t.slots = slot;
  for (uint32_t r = 0; r < kRuns; r++) {
    t.first[r] = (uint32_t) t.cnt.size(), t.count[r] = (uint32_t) by_run[r].size();
    for (const Ent& x : by_run[r]) {
      t.cnt.push_back((int32_t) x.c), t.xg.push_back(x.slot * D), t.yg.push_back(x.place * ff);
      t.pg.push_back(wg + x.e * ebytes), t.pu.push_back(wu + x.e * ebytes);
      t.max_cnt = std::max(t.max_cnt, x.c);
    }
  }
  t.entries = (uint32_t) t.cnt.size();
  return t;
}

// the tables on the device, and the two paths over them
struct Dev {
  int32_t *cnt, *gidx, *hidx;
  uint32_t *xg, *yg;
  const void **pg, **pu;
};
static Dev put(const Tables& t) {
  Dev d{dev<int32_t>(t.entries), dev<int32_t>(t.slots), dev<int32_t>(t.slots), dev<uint32_t>(t.entries),
        dev<uint32_t>(t.entries), dev<const void*>(t.entries), dev<const void*>(t.entries)};
  up(d.cnt, t.cnt), up(d.gidx, t.gidx), up(d.hidx, t.hidx), up(d.xg, t.xg), up(d.yg, t.yg), up(d.pg, t.pg),
      up(d.pu, t.pu);
  return d;
}
static void drop(Dev& d) {
  for (void* p : {(void*) d.cnt, (void*) d.gidx, (void*) d.hidx, (void*) d.xg, (void*) d.yg, (void*) d.pg,
                  (void*) d.pu})
    CHECK(hipFree(p) == hipSuccess);
}

struct Bufs {
  float *ga, *up;
  _Float16 *xe_in, *xtok;
  _Float16 *ref, *got;
  int32_t *ovf_ref, *ovf_got;
};

// hip_q4x_moe.c's split path (pair_gu, before this change)
static bool split(uint32_t type, const Tables& t, const Dev& d, const float* x, uint32_t limit, uint32_t D,
                  uint32_t ff, Bufs& b) {
  return mm_x16_rows(x, D, d.gidx, t.slots, D, b.xe_in, b.ovf_ref, nullptr) &&
         mm_group_tile_runs_pair(type, d.pg, d.pu, d.cnt, t.first, t.count, kRuns, limit, ff, D, b.xe_in, d.xg,
                                 b.ga, b.up, d.yg, nullptr) &&
         q4x_swiglu_rows(b.ga, b.up, ff, d.hidx, t.slots, b.ref, b.ovf_ref, nullptr);
}
// and its fused one: the tokens' f16 once, gate + up + SwiGLU a run (x read through gidx)
static bool fused(uint32_t type, const Tables& t, const Dev& d, const float* x, uint32_t n, uint32_t limit, uint32_t D,
                  uint32_t ff, Bufs& b, const void** pg, const void** pu, const int32_t* gidx, float lim) {
  return mm_x16_whole(x, D, n, D, b.xtok, b.ovf_got, nullptr) &&
         mm_group_tile_runs_swiglu(type, pg, pu, d.cnt, t.first, t.count, kRuns, limit, ff, D, b.xtok, d.xg, gidx,
                                   nullptr, d.yg, lim, b.got, b.ovf_got, nullptr);
}

struct Type {
  uint32_t id;
  const char* name;
};
static const Type kTypes[] = {{QTYPE_Q8_0, "Q8_0"},     {QTYPE_Q4_K, "Q4_K"},       {QTYPE_Q5_K, "Q5_K"},
                              {QTYPE_IQ4_XS, "IQ4_XS"}, {QTYPE_IQ4_NL, "IQ4_NL"},   {QTYPE_IQ3_XXS, "IQ3_XXS"},
                              {QTYPE_IQ3_S, "IQ3_S"},   {QTYPE_IQ2_XXS, "IQ2_XXS"}, {QTYPE_IQ2_XS, "IQ2_XS"},
                              {QTYPE_IQ2_S, "IQ2_S"},   {QTYPE_IQ1_S, "IQ1_S"}};

// one format at one shape: the picks of n tokens (k each, of E experts: counts across all four runs, one expert past
// a part), the two paths' bits; then the overflows and the mutations
static void one(const Type& ty, uint32_t ff, uint32_t D, std::mt19937& rng) {
  const QTypeInfo* qi = qtype_info(ty.id);
  CHECK(qi && mm_group_swiglu_ok(ty.id, ff, D));
  CHECK(!mm_group_swiglu_ok(ty.id, ff + MM_TILE, D));  // rows not whole gemm tiles
  constexpr uint32_t E = 12, k = 4, n = 300;
  const uint64_t ebytes = (uint64_t) ff * (D / qi->values) * qi->bytes;
  std::vector<uint8_t> wh(2 * E * ebytes), wbig(2 * E * ebytes);
  // the K-quants' and IQ4_XS's 6-bit sub-scales multiply theirs by up to 63: their block scales that much smaller
  const float sub = ty.id == QTYPE_Q4_K || ty.id == QTYPE_Q5_K || ty.id == QTYPE_IQ4_XS ? 1.0f / 64 : 1.0f;
  fill_blocks(ty.id, wh.data(), 2 * E * ebytes / qi->bytes, qi->bytes, rng, sub / 2048, sub / 256);
  fill_blocks(ty.id, wbig.data(), 2 * E * ebytes / qi->bytes, qi->bytes, rng, 64.0f, 256.0f);  // products past f16
  uint8_t* w = dev<uint8_t>(wh.size());
  up(w, wh);
  // picks: expert e takes a share giving counts 1 .. ~300 (each token k distinct experts)
  static const uint32_t kWeight[E] = {1, 3, 8, 14, 20, 30, 45, 60, 90, 130, 200, 400};
  std::discrete_distribution<uint32_t> pick(std::begin(kWeight), std::end(kWeight));
  Tables t;
  do {  // (drawn again until every run has an entry)
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < n; i++) {
      std::vector<uint32_t> mine;
      while (mine.size() < k) {
        const uint32_t e = pick(rng);
        if (std::find(mine.begin(), mine.end(), e) == mine.end()) mine.push_back(e);
      }
      ids.insert(ids.end(), mine.begin(), mine.end());
    }
    t = tables(ids, k, E, w, w + E * ebytes, ebytes, D, ff);
  } while (!(t.count[0] && t.count[1] && t.count[2] && t.count[3]));
  Dev d = put(t);
  std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
  std::vector<float> xh((size_t) n * D);
  for (float& v : xh) v = ud(rng);
  float* x = dev<float>(xh.size());
  up(x, xh);
  const size_t xe = (size_t) t.slots * ff;
  Bufs b{dev<float>((size_t) n * k * ff), dev<float>((size_t) n * k * ff), dev<_Float16>((size_t) t.slots * D),
         dev<_Float16>((size_t) (n + MM_TILE) * D), dev<_Float16>(xe), dev<_Float16>(xe),
         dev<int32_t>(1), dev<int32_t>(1)};
  auto go = [&](const float* xx, const void** pg, const void** pu, const int32_t* gidx, float lim, int32_t* fr,
                int32_t* fg) {
    CHECK(hipMemset(b.ref, 0xA5, xe * 2) == hipSuccess && hipMemset(b.got, 0x5A, xe * 2) == hipSuccess &&
          hipMemset(b.ovf_ref, 0, 4) == hipSuccess && hipMemset(b.ovf_got, 0, 4) == hipSuccess);
    CHECK(split(ty.id, t, d, xx, 4096, D, ff, b));
    CHECK(fused(ty.id, t, d, xx, n, 4096, D, ff, b, pg, pu, gidx, lim));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    *fr = down(b.ovf_ref, 1)[0], *fg = down(b.ovf_got, 1)[0];
    const std::vector<_Float16> r = down(b.ref, xe), g = down(b.got, xe);
    const bool same = std::memcmp(r.data(), g.data(), xe * 2) == 0;
    if (!same && std::getenv("OSMOS_TEST_VERBOSE")) {  // where (a look, not a check)
      size_t bad = 0, first = xe;
      for (size_t i = 0; i < xe; i++)
        if (std::memcmp(&r[i], &g[i], 2)) bad++, first = std::min(first, i);
      std::printf("    %zu of %zu halves differ, the first at %zu (slot tile %zu): %g vs %g\n", bad, xe, first,
                  first / ((size_t) MM_TILE * ff), (double) (float) r[first], (double) (float) g[first]);
    }
    return same;
  };
  int32_t fr, fg;
  CHECK(go(x, d.pg, d.pu, d.gidx, INFINITY, &fr, &fg) && fr == fg);
  const bool sane = fr == 0;  // (a type's random blocks may reach past f16 already: then flagged alike)
  // an activation past f16: both flag it, the same bits (the value as f16's inf in either's x16)
  std::vector<float> xo = xh;
  xo[(size_t) 7 * D + 100] = 1e6f;
  float* xbad = dev<float>(xo.size());
  up(xbad, xo);
  CHECK(go(xbad, d.pg, d.pu, d.gidx, INFINITY, &fr, &fg) && fr == 1 && fg == 1);
  // products past f16 (big block scales): the SwiGLU's f16 flagged by both, the same bits
  up(w, wbig);
  CHECK(go(x, d.pg, d.pu, d.gidx, INFINITY, &fr, &fg) && fr == 1 && fg == 1);
  up(w, wh);
  // mutations: each changes the fused bits, so the comparison would see it
  int caught = 0;
  caught += !go(x, d.pu, d.pg, d.gidx, INFINITY, &fr, &fg);  // gate and up swapped
  std::vector<int32_t> gm = t.gidx;
  for (auto& v : gm)
    if (v >= 0) {
      v = (v + 1) % (int32_t) n;  // the first real slot's token moved
      break;
    }
  int32_t* dgm = dev<int32_t>(gm.size());
  up(dgm, gm);
  caught += !go(x, d.pg, d.pu, dgm, INFINITY, &fr, &fg);
  caught += !go(x, d.pg, d.pu, d.gidx, 1.0f, &fr, &fg);  // the clamp on (lim 1: |g|, |u| past it in places)
  CHECK(caught == 3);
  std::printf("  %-7s %4u x %4u: %u entries (runs %u/%u/%u/%u, most %u tokens), %u slots: the split path's bits, "
              "overflows flagged alike%s; 3 of 3 mutations caught\n",
              ty.name, ff, D, t.entries, t.count[0], t.count[1], t.count[2], t.count[3], t.max_cnt, t.slots,
              sane ? "" : " (the plain case past f16 too)");
  for (void* p : {(void*) w, (void*) x, (void*) xbad, (void*) dgm, (void*) b.ga, (void*) b.up, (void*) b.xe_in,
                  (void*) b.xtok, (void*) b.ref, (void*) b.got, (void*) b.ovf_ref, (void*) b.ovf_got})
    CHECK(hipFree(p) == hipSuccess);
  drop(d);
}

// a 2,048-token step's experts (k 8 of 256, a skewed share), the split path's three steps against the fused path's two
static void timed(const Type& ty, uint32_t ff, uint32_t D, std::mt19937& rng) {
  const QTypeInfo* qi = qtype_info(ty.id);
  constexpr uint32_t E = 256, k = 8, n = 2048;
  const uint64_t ebytes = (uint64_t) ff * (D / qi->values) * qi->bytes;
  std::vector<uint8_t> wh(2 * E * ebytes);
  fill_blocks(ty.id, wh.data(), 2 * E * ebytes / qi->bytes, qi->bytes, rng, 1.0f / 2048, 1.0f / 256);
  uint8_t* w = dev<uint8_t>(wh.size());
  up(w, wh);
  std::vector<double> share(E);
  for (uint32_t e = 0; e < E; e++) share[e] = 1.0 / (1.0 + 0.05 * e);
  std::discrete_distribution<uint32_t> pick(share.begin(), share.end());
  std::vector<uint32_t> ids;
  for (uint32_t i = 0; i < n; i++) {
    std::vector<uint32_t> mine;
    while (mine.size() < k) {
      const uint32_t e = pick(rng);
      if (std::find(mine.begin(), mine.end(), e) == mine.end()) mine.push_back(e);
    }
    ids.insert(ids.end(), mine.begin(), mine.end());
  }
  const Tables t = tables(ids, k, E, w, w + E * ebytes, ebytes, D, ff);
  Dev d = put(t);
  std::vector<float> xh((size_t) n * D);
  std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
  for (float& v : xh) v = ud(rng);
  float* x = dev<float>(xh.size());
  up(x, xh);
  const size_t xe = (size_t) t.slots * ff;
  Bufs b{dev<float>((size_t) n * k * ff), dev<float>((size_t) n * k * ff), dev<_Float16>((size_t) t.slots * D),
         dev<_Float16>((size_t) (n + MM_TILE) * D), dev<_Float16>(xe), dev<_Float16>(xe),
         dev<int32_t>(1), dev<int32_t>(1)};
  CHECK(hipMemset(b.ovf_ref, 0, 4) == hipSuccess && hipMemset(b.ovf_got, 0, 4) == hipSuccess);
  hipEvent_t e0, e1;
  CHECK(hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess);
  float ms[2] = {};
  constexpr int kReps = 10;
  for (int path = 0; path < 2; path++) {
    for (int r = -2; r < kReps; r++) {
      if (r == 0) CHECK(hipEventRecord(e0, nullptr) == hipSuccess);
      CHECK(path == 0 ? split(ty.id, t, d, x, n, D, ff, b)
                      : fused(ty.id, t, d, x, n, n, D, ff, b, d.pg, d.pu, d.gidx, INFINITY));
    }
    CHECK(hipEventRecord(e1, nullptr) == hipSuccess && hipEventSynchronize(e1) == hipSuccess);
    CHECK(hipEventElapsedTime(&ms[path], e0, e1) == hipSuccess);
  }
  const std::vector<_Float16> r = down(b.ref, xe), g = down(b.got, xe);
  CHECK(std::memcmp(r.data(), g.data(), xe * 2) == 0);
  std::printf("  timed %-7s %4u x %4u, 2,048 tokens x 8 of 256 (%u entries, runs %u/%u/%u/%u): split %.3f ms, "
              "fused %.3f ms (%.2fx); the same bits\n",
              ty.name, ff, D, t.entries, t.count[0], t.count[1], t.count[2], t.count[3], ms[0] / kReps, ms[1] / kReps,
              ms[0] / ms[1]);
  for (void* p : {(void*) w, (void*) x, (void*) b.ga, (void*) b.up, (void*) b.xe_in, (void*) b.xtok, (void*) b.ref,
                  (void*) b.got, (void*) b.ovf_ref, (void*) b.ovf_got})
    CHECK(hipFree(p) == hipSuccess);
  drop(d);
}

int main() {
  std::printf("[test_mm_swiglu_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
    std::printf("[test_mm_swiglu_gpu] skipped: no GPU\n");
    return 77;
  }
  CHECK(!mm_group_swiglu_ok(QTYPE_Q6_K, 512, 2048) && !mm_group_swiglu_ok(QTYPE_BF16, 512, 2048) &&
        !mm_group_swiglu_ok(QTYPE_FP8_128, 512, 2048) && !mm_group_swiglu_ok(QTYPE_IQ1_M, 512, 2048) &&
        !mm_group_swiglu_ok(QTYPE_Q8_0, 512, 320));
  std::printf("  refusals: Q6_K, BF16, FP8_128 (no fused tiles), IQ1_M (fused: slower), Q8_0 at 320 columns (Odd's "
              "shape)\n");
  std::mt19937 rng(20261211);
  for (const Type& ty : kTypes) {
    one(ty, 512, 2048, rng);
    one(ty, 640, 2560, rng);
  }
  if (const char* tm = std::getenv("OSMOS_TEST_TIME"); tm && *tm == '1')
    for (const Type& ty : kTypes) timed(ty, 512, 2048, rng);
  std::printf("[test_mm_swiglu_gpu] ok\n");
  return 0;
}
